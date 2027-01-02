// Shared infrastructure: the exported model file, device weights, scratch, cuBLAS.
#pragma once
#include "kshard.h"
#include <atomic>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include "pair16.h"
#include "scratch_release.h"
#include <cerrno>
#include <charconv>
#include <stdexcept>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <unistd.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <array>
#include <map>
#include <deque>
#include <tuple>
#include <sstream>
#include <thread>
#include <mutex>
#include "bf16x2.cuh"
#ifndef LF_STRUCTURAL_FAST
#define LF_STRUCTURAL_FAST 1
#endif
// LF_TLS: thread_local in a binary that runs several folds on threads of one process (af2's --multi, which
// defines it before including this), nothing anywhere else - AF3's helper threads read these as the process's
#ifndef LF_TLS
#define LF_TLS
#endif
// LF_HACC_SM89: under --approx, GeForce Blackwell's FP16-summing pair transitions and FP8 attention on Ada too (rdk, #264 and
// #265, after R's #160-#162). On since FoldBench passed them on an L40S; --define=LF_HACC_SM89=0
#ifndef LF_HACC_SM89
#define LF_HACC_SM89 1
#endif
#include <condition_variable>
#include <string>
#include <type_traits>
#include <vector>
#include "matrixjson.cuh"
#include "../../cpp/featurise/weights_dir.h"   // --weights=, and its old spellings rewritten

#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT
// Kernel parts (compiled from dev/host_cut.py with explicit instantiations only) export no host code using CK/CB;
// fixing file/line here keeps line insertions in headers from perturbing every unrelated shard's preprocessed text.
#define LF_CK_FILE "a kernel part"
#define LF_CK_LINE 0
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), LF_CK_FILE, LF_CK_LINE); lfExit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS %d at %s:%d\n", (int)s_, LF_CK_FILE, LF_CK_LINE); lfExit(1); } } while (0)
#elif defined(LF_DEVICE_CUT) && LF_DEVICE_CUT
// Incremental/fastcc empty-device drivers (dev/device_cut.py): identify failures by function and call expression
// instead of __FILE__:__LINE__, so line shifts inside kernel bodies and temporary .jobs.*/dcut paths leave host drivers identical.
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s in %s: %s\n", cudaGetErrorString(e_), __func__, #x); lfExit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS %d in %s: %s\n", (int)s_, __func__, #x); lfExit(1); } } while (0)
#else
#define LF_CK_FILE __FILE__
#define LF_CK_LINE __LINE__
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), LF_CK_FILE, LF_CK_LINE); lfExit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS %d at %s:%d\n", (int)s_, LF_CK_FILE, LF_CK_LINE); lfExit(1); } } while (0)
#endif

using half = __half;
inline LF_TLS cublasHandle_t H;
inline LF_TLS cudaStream_t STREAM = cudaStreamPerThread;
// process-wide, NOT thread_local: af2's --multi folds several models on threads of one process, and a device-wide
// synchronisation (cudaDeviceSynchronize, cudaFree, cudaMalloc) on one thread while another captures a graph breaks
// the capture ("operation not permitted when stream is capturing"). A capture holds this; so does every such call
inline std::recursive_mutex CAPTURE_MU;
inline cudaError_t lfFree(void* p) { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaFree(p); }
inline cudaError_t lfDeviceSynchronize() { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaDeviceSynchronize(); }
template <class T> inline cudaError_t lfMalloc(T** p, size_t n) { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaMalloc(p, n); }
template <class T> inline cudaError_t lfMallocHost(T** p, size_t n) { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaMallocHost(p, n); }
inline cudaError_t lfHostAlloc(void** p, size_t n, unsigned int flags) { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaHostAlloc(p, n, flags); }
inline cudaError_t lfFreeHost(void* p) { std::lock_guard<std::recursive_mutex> l(CAPTURE_MU); return cudaFreeHost(p); }
// ...and each thread's job log: serveJobs points a job's output at its log by dup2 on the process's stdout and stderr,
// which threads cannot share; under --multi it sets lfio::log instead, and the AF2 build reads stdout, stderr and
// printf through it (af2/src/af2.cu). Elsewhere nothing reads it
#ifndef LF_LOG_DECLARED
namespace lfio { inline thread_local FILE* log = nullptr; inline LF_TLS bool perThread = false; }
#endif
// 🔴 A FATAL ERROR ENDS THE PROCESS WITH _exit, AND A SERVED JOB'S .done SAYS SO FIRST. exit() runs the static
// destructors and the CUDA runtime's teardown while other threads - a background weight upload, the frame tap, --multi's
// folds - still run and hold their locks, and it can hang there: a Mol-1 server on a GH200 printed "out of device memory"
// for its second job and then neither exited nor answered for two hours, its client waiting on a .done nobody wrote.
// lfExit flushes the job's log, writes the job's .done with the code (serveJobs sets lfdone::path for the job it runs),
// and _exits - so a client sees a failed job at once, and served.py the process gone. The job's log is also copied to the
// process's own stderr (lfdone::console): cf-ef2 --batch's client is a thread of this process, and ends with it.
namespace lfdone { inline LF_TLS std::string path, log; inline LF_TLS int console = -1; inline thread_local bool failThrows = false; }
[[noreturn]] inline void lfExit(int code) {
  fflush(stdout); fflush(stderr);
  if (!lfdone::path.empty()) {
    std::string tmp = lfdone::path + ".tmp";
    if (FILE* f = fopen(tmp.c_str(), "w")) {
      const bool ok = fprintf(f, "%d\n", code) > 0;       // (a full disk: an empty .done read as 0, a success)
      if (fclose(f) == 0 && ok) rename(tmp.c_str(), lfdone::path.c_str()); else unlink(tmp.c_str());
    }
  }
  if (lfdone::console >= 0) {
    std::ifstream log(lfdone::log);
    for (std::string line; std::getline(log, line);) dprintf(lfdone::console, "%s\n", line.c_str());
  }
  _exit(code);
}

// A served job can throw while recording. End its capture on the original
// stream before callers synchronize or release storage during unwinding.
template <class Body>
inline cudaGraph_t lfCaptureJobGraph(cudaStream_t stream, Body body) {
  cudaGraph_t graph = nullptr;
  CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    body();
  } catch (...) {
    const cudaError_t rc = cudaStreamEndCapture(stream, &graph);
    if (rc == cudaSuccess) {
      if (graph) CK(cudaGraphDestroy(graph));
    } else if (rc == cudaErrorStreamCaptureInvalidated || rc == cudaErrorStreamCaptureUnjoined) {
      (void)cudaGetLastError();    // interrupted recordings can leave a fork unjoined
    } else CK(rc);
    throw;
  }
  CK(cudaStreamEndCapture(stream, &graph));
  return graph;
}

// Recoverable per-job failure: inside --serve (lfdone::path set), throw so the server cleans up the
// job, writes its .done with `code`, and stays up for the next job; in a cold run, print and exit.
struct JobFailure : std::runtime_error {
  int code;
  JobFailure(const std::string& msg, int c = 1) : std::runtime_error(msg), code(c) {}
};
[[noreturn]] inline void lfFailJob(const std::string& msg, int code = 1) {
  if (lfdone::failThrows || !lfdone::path.empty()) throw JobFailure(msg, code);
  fprintf(stderr, "%s\n", msg.c_str());
  lfExit(code);
}
#include "side_stream.h"

// a file a fold writes its results to, or a sentence naming it and the job's end (colabfold-cuda#6: an unchecked fopen
// crashed the process when --out named a folder that did not exist)
inline FILE* openOut(const std::string& path, const char* mode) {
  FILE* f = fopen(path.c_str(), mode);
  if (!f) lfFailJob("Error: cannot write " + path + ": " + strerror(errno));
  return f;
}
// ...and closed: a write that failed on the way (a full disk, a quota) stops the job by name, where it left a truncated
// file behind and the job reported success
inline void closeOut(FILE* f, const std::string& path) {
  const bool bad = ferror(f) != 0;
  if (fclose(f) != 0 || bad) lfFailJob("Error: cannot write " + path + ": " + strerror(errno));
}
// one written file's bytes under a second name, by the kernel; false where it cannot (the caller writes that file itself, and
// says what is wrong with it)
inline bool copyWhole(const std::string& from, const std::string& to) {
  struct stat a, b;
  const int in = open(from.c_str(), O_RDONLY | O_CLOEXEC);
  if (in < 0) return false;
  bool ok = fstat(in, &a) == 0 && S_ISREG(a.st_mode) &&
            (stat(to.c_str(), &b) != 0 || (S_ISREG(b.st_mode) && !(a.st_dev == b.st_dev && a.st_ino == b.st_ino)));
  const int fd = ok ? open(to.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666) : -1;
  ok = fd >= 0;
  for (off_t left = ok ? a.st_size : 0; ok && left > 0;) {
    const ssize_t n = copy_file_range(in, nullptr, fd, nullptr, (size_t)left, 0);
    ok = n > 0; left -= ok ? n : 0;
  }
  if (fd >= 0 && close(fd) != 0) ok = false;
  close(in);
  return ok;
}
// ---------------------------------------------------------------- process settings
// What a command line fixes for the whole process: taken OUT of argv by processSettings(), the first statement of every
// port's main - before --gpus forks the ranks (each inherits them) and before anything reads one - and read through
// proc() after it, never at static initialisation (a namespace-scope initialiser runs before main and would see the
// defaults). Nothing changes them afterwards.
struct ProcessSettings {
  bool noFp8 = false;            // --no-fp8: no FP8 form on any card (fp8Tensor() false)
  bool fp8Asked = false;         // --fp8: the 8-bit mode by name (an Ampere card runs 16-bit unless asked)
  bool hopper8 = false;          // cf-af3, cf-af2, cf-ef2: a Hopper card folds in 8-bit unless --no-fp8 (LF_HOPPER_FP8_DEFAULT)
  bool mem = false;              // --mem: device memory in use at each phase, and the largest scratch buffers
  bool f32 = false;              // --f32 (left in argv for the port's parser): the float32 reference arm - no FP8 form
  int approx = 0;                // --approx[=1|2]: the software approximations a fold may take (approxAllowed(): 0, none)
  bool spatt = false;            // --spatt: the approximations may include sparse pair attention (sparseAllowed())
};
inline ProcessSettings& processSettingsHeld() { static ProcessSettings s; return s; }   // (processSettings() alone sets it)
inline const ProcessSettings& proc() { return processSettingsHeld(); }
// Both taken out of argv (argc and argv rewritten), whichever port's command line it is. fp8ByDefault false: a port
// whose FP8 forms are off unless asked for (BioEmu2: its FP8 is the trunk's, which every sample of a job is conditioned
// on, so its error moves the whole ensemble - issue #19), and --fp8 asks; --no-fp8 is then the default, still accepted.
// Every other port leaves --fp8 in argv, where its parser refuses it by name.
// The weights flags' old spellings (--bundle=, --int8=, --fold-bundle=, --esmc-bundle=, --esm-bundle=) are rewritten to
// --weights=, --esmc-weights= and --esm-weights= here too, so no port's parser lists them (cpp/featurise/weights_dir.h).
// One precision path a port: --fast named it, and is dropped with a note. The float32 path the gates and oracles
// test against is --f32, which no --help lists: a reference, not a mode to fold in. --exact, its old name, is an alias
// (rewritten to --f32 here, so no port's parser lists it). Taken here for the command line, and by jobPrecisionFlag
// for a served job's.
inline void noteFastRetired() {
  static bool said = false;
  if (!said) fprintf(stderr, "--fast is retired (it named the default, the one precision path) and is ignored\n");
  said = true;
}
// --approx, --approx=<0|1|2>: the level it names, else -1. 0 is the default - no software approximation of a function or
// an algorithm (fast-math and the 16-bit activations are the precision path, not an approximation); 1 opts in to those
// that passed their own gate, 2 to the experimental ones as well (and everything 1 takes). Orthogonal to --no-fp8,
// refused with --f32 (the reference has none). A process's level, fixed at its start like --no-fp8: an approximation
// may pick its kernels or lay out its weights by it, so a served job asks for the server's level or is refused.
inline int approxFlagLevel(const char* f) {
  if (!strcmp(f, "--approx")) return 1;
  if (strncmp(f, "--approx=", 9) || !f[9] || f[10] || f[9] < '0' || f[9] > '2') return -1;
  return f[9] - '0';
}
inline bool isApproxFlag(const char* f) { return !strcmp(f, "--approx") || !strncmp(f, "--approx=", 9); }
// --spatt: a permission, not a level. Beside --approx=2 a fold may take sparse pair attention where its model, card and length have it;
// without it every head reads every key. It raises neither the level nor the precision, and is refused below level 2.
// (WARP's flag, one meaning on every card. Up to batch 48 --approx itself was that permission.)
inline bool fp8Tensor();
inline bool fp8Asked90();
LF_ONCE_O int ccOf();
// 🔴 A JOB'S --no-fp8, --fp8 AND --mem: the process's own flags, which a client (--server=) used to take out of its
// OWN argv (processSettings) and so never sent - `cf-af3 --server=<dir> --no-fp8` folded with FP8 and said nothing
// (reported by Anthropic). A client sends them now and the server answers here: taken where the server already folds
// that way, refused by name where it does not (a job cannot switch it: the server's kernels and weights are chosen for
// it), and --mem, a whole process's report, is the server's.
inline int jobProcessFlag(const std::string& f) {
  if (f == "--no-fp8") {
    if (fp8Tensor() || proc().fp8Asked || fp8Asked90()) { fprintf(stderr, "--no-fp8: this server folds with FP8 forms on this card - start one with --no-fp8 for this fold\n"); return -1; }
    return 1;      // (the server's own --no-fp8, its --f32, or a card with no FP8 form: the fold it would be anyway)
  }
  if (f == "--fp8") {      // (an Ampere card folds in 8-bit where its server was started with --fp8; the FP8 cards unless --no-fp8)
    if (proc().fp8Asked || fp8Asked90()) return 1;
    if (proc().noFp8 || ccOf() == 90 || (ccOf() >= 80 && ccOf() < 89)) { fprintf(stderr, "--fp8: this server folds without the 8-bit mode - start one with --fp8 for this fold\n"); return -1; }
    return 1;
  }
  if (f == "--mem") { fprintf(stderr, "--mem: a report of the whole server's device memory - start the server with --mem\n"); return -1; }
  return 0;
}
// A served job's precision flag, against its server's path (f32: started with --f32; --approx: the level it was
// started at): 0 not one, 1 taken (it changes nothing), -1 refused (said why). A job cannot switch the path: the
// weights and every buffer are laid out for it.
LF_ONCE_O int jobPrecisionFlag(const std::string& f, bool f32)
#if LF_BODY_O
{
  // Check the server's precision before the per-card FP8 default or a
  // redundant --fp8 on its command line can answer for an FP32 server.
  if (f32 && f == "--fp8") {
    fprintf(stderr, "--fp8: this server runs in --f32 mode. Start one with --fp8 and without --f32 for this fold\n");
    return -1;
  }
  if (f32 && f == "--no-fp8") return 1;
  if (int p = jobProcessFlag(f)) return p;
  if (f == "--fast") { noteFastRetired(); return 1; }
  if (isApproxFlag(f.c_str())) {
    int lv = approxFlagLevel(f.c_str());
    if (lv < 0) { fprintf(stderr, "%s: --approx takes a level, 0, 1 or 2\n", f.c_str()); return -1; }
    if (lv != processSettingsHeld().approx) {
      fprintf(stderr, "%s: this server folds at --approx=%d - start one with %s for this fold\n", f.c_str(),
              processSettingsHeld().approx, f.c_str());
      return -1;
    }
    return 1;
  }
  if (f == "--spatt") {
    if (!processSettingsHeld().spatt) { fprintf(stderr, "--spatt: this server folds with dense attention - start one with --spatt for this fold\n"); return -1; }
    return 1;
  }
  if (f != "--f32" && f != "--exact") return 0;   // (--exact: --f32's old name)
  if (!f32) { fprintf(stderr, "--f32: this server folds on the default path - start one with --f32 for this fold\n"); return -1; }
  return 1;
}
#else
;
#endif
// The Hopper kernels' spelling of the --approx level (approxAllowed, below): allowApprox, a software approximation or a GEMM summing
// in f16; allowLegacyApprox, those a port has always run - the AF2 and ESMFold2 builds', whose kernels predate the flag
#include "hacc.h"
namespace lfmath {
inline bool MANAGED = false;                        // (cf-af3 sets it: every approximation of its asks for --approx)
inline bool allowApprox() { return processSettingsHeld().approx > 0; }
inline bool allowLegacyApprox() { return !MANAGED || allowApprox(); }
}
namespace fl90 {
#ifndef LF_F16_C16_SM89
#define LF_F16_C16_SM89 0    // 1: allow CUBLAS_COMPUTE_16F in gemm16Lt on sm_89 with gemm16NonFiniteH16K overflow scan + PV_HACC_OFF retry (keeps diffI8K active)
#endif
#if LF_F16_C16_SM89
inline LF_TLS bool (*gemm16C16Ok)() = nullptr;
inline LF_TLS unsigned* (*gemm16OvfDev)() = nullptr;
inline LF_TLS void (*gemm16MarkUsed)() = nullptr;
#endif
}
#ifndef LF_HOPPER_FP8_DEFAULT
#define LF_HOPPER_FP8_DEFAULT 1    // 0: a Hopper card folds in 16-bit unless --fp8, as before
#endif
LF_ONCE_O void processSettings(int& argc, char** argv, bool fp8ByDefault = true, bool hopper8 = false)
#if LF_BODY_O
{
  lf::canonicalWeightsArgs(argc, argv);
  ProcessSettings& s = processSettingsHeld();
  s.noFp8 = !fp8ByDefault;
  s.hopper8 = LF_HOPPER_FP8_DEFAULT && hopper8;
  // a client (--server=<dir>) folds nothing itself: the process's flags are its job's, left in argv to be sent to the
  // server, which takes or refuses each (jobProcessFlag)
  bool client = false;
  for (int i = 1; i < argc; ++i) client |= !strncmp(argv[i], "--server=", 9);
  int kept = 1;
  for (int i = 1; i < argc; ++i) {
    if (client && (!strcmp(argv[i], "--no-fp8") || !strcmp(argv[i], "--fp8") || !strcmp(argv[i], "--mem") || !strcmp(argv[i], "--spatt") || isApproxFlag(argv[i]))) argv[kept++] = argv[i];
    else if (!strcmp(argv[i], "--no-fp8")) { s.noFp8 = true; s.fp8Asked = false; }
    else if (!strcmp(argv[i], "--fp8")) { s.noFp8 = false; s.fp8Asked = true; }
    else if (!strcmp(argv[i], "--mem")) s.mem = true;
    else if (!strcmp(argv[i], "--spatt")) s.spatt = true;
    else if (!strcmp(argv[i], "--fast")) noteFastRetired();
    else if (!strcmp(argv[i], "--f32")) { s.f32 = true; argv[kept++] = argv[i]; }
    else if (!strcmp(argv[i], "--exact")) { s.f32 = true; argv[kept++] = const_cast<char*>("--f32"); }   // (--f32's old name)
    else if (isApproxFlag(argv[i])) {
      s.approx = approxFlagLevel(argv[i]);
      if (s.approx < 0) { fprintf(stderr, "%s: --approx takes a level, 0, 1 or 2\n", argv[i]); exit(2); }
    }
    else argv[kept++] = argv[i];
  }
  if (s.f32 && s.approx > 0) { fprintf(stderr, "--approx=%d with --f32: the float32 reference takes no approximation\n", s.approx); exit(2); }
  if (s.spatt && s.approx < 2) { fprintf(stderr, "--spatt needs --approx=2: it allows the sparse attention of that level\n"); exit(2); }
  argc = kept;
  argv[argc] = nullptr;
}
#else
;
#endif
// May a fold take an approximation of this level (1: one that passed its own gate, 2: an experimental one)?
inline bool approxAllowed(int level) { return proc().approx >= level; }
// May it leave attention keys out (--approx=2 --spatt)?
inline bool sparseAllowed() { return proc().spatt && proc().approx >= 2; }
// The named scratch comes from one stream-ordered pool that keeps what it is given back (release threshold: never):
// a large input gives each stage's scratch back for the next, and a fresh cudaMalloc of a big buffer is not cheap
// here - 0.9 ms at 1 GB, 37 at 2, 145 at 4 - while the pool hands the same pages to the next stage's buffers, of
// any shape, in 0.01 ms (it reserves the most a stage asked for, not the sum). What it holds idle is free memory to
// every question asked of the card (deviceMemInfo), and a plain allocation refused while it holds some trims it
// and asks again (devMalloc).
inline cudaMemPool_t scratchPool() {
  static LF_TLS cudaMemPool_t pool = [] {
    cudaMemPoolProps props = {};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    CK(cudaGetDevice(&props.location.id));
    cudaMemPool_t p; CK(cudaMemPoolCreate(&p, &props));
    uint64_t never = ~0ull; CK(cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &never));
    return p;
  }();
  return pool;
}
// ...and a pool of its own for what outlives a stage (poolAllocT: the modules' weight caches made on first use, the
// recycled pair): cut from the scratch pool, each such buffer pinned the chunk it landed in among a stage's scratch, so
// that chunk could never be given back however much of it fell idle
inline cudaMemPool_t heldPool() {
  static LF_TLS cudaMemPool_t pool = [] {
    cudaMemPoolProps props = {};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    CK(cudaGetDevice(&props.location.id));
    cudaMemPool_t p; CK(cudaMemPoolCreate(&p, &props));
    uint64_t never = ~0ull; CK(cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &never));
    return p;
  }();
  return pool;
}
inline size_t poolIdle() {
  // (a pool may not be asked while a stream captures - a recycle pass asks roomFor as it is captured - so there the
  // last answer, which the eager pass it repeats was given)
  static LF_TLS size_t last = 0;
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return last;
  size_t idle = 0;
  for (cudaMemPool_t p : {scratchPool(), heldPool()}) {
    uint64_t reserved = 0, used = 0;
    CK(cudaMemPoolGetAttribute(p, cudaMemPoolAttrReservedMemCurrent, &reserved));
    CK(cudaMemPoolGetAttribute(p, cudaMemPoolAttrUsedMemCurrent, &used));
    idle += reserved > used ? reserved - used : 0;
  }
  return last = idle;
}
inline LF_TLS uint64_t MEM_GEN = 1;
// ---------------------------------------------------------------- scratch pages
// 🔴 A LARGE SCRATCH BUFFER ON A CARD SHORT OF ROOM IS PAGES, NOT ONE ALLOCATION. The pool keeps what it is given back
// in the pieces it was cut into: with live blocks among them, 5.2 GB of a pool's idle pages could not hold one 0.60 GB
// buffer (1,536 tokens with 11.3 GiB of a 40 GB A100 free); and from cudaMalloc each stage's buffers cost more than
// the fragments did (32.1 s against 25.9). Here physical memory is held in PAGE-sized pieces, and a buffer is a range
// of addresses with as many pieces mapped onto it as it needs: given back, its pieces are any later buffer's - nothing
// fragments, and reuse is a few mappings. The driver's calls come through the runtime's entry points (nothing links
// libcuda). Idle pieces count as free memory (deviceMemInfo) and are released when the card is asked for more.
namespace pages {
constexpr size_t PAGE = (size_t)32 << 20;
struct Calls {
  CUresult (*reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
  CUresult (*addrFree)(CUdeviceptr, size_t);
  CUresult (*create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
  CUresult (*release)(CUmemGenericAllocationHandle);
  CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
  CUresult (*unmap)(CUdeviceptr, size_t);
  CUresult (*access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
};
LF_ONCE_O const Calls& calls()
#if LF_BODY_O
{
  static const Calls c = [] {   // (process-wide and read-only: the driver's entry points, resolved once)
    Calls v{};
    auto get = [](const char* name, void** fn) {
      cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
      CK(cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &q));
#else
      CK(cudaGetDriverEntryPoint(name, fn, cudaEnableDefault, &q));
#endif
      if (q != cudaDriverEntryPointSuccess || !*fn) { fprintf(stderr, "the driver has no %s\n", name); lfExit(1); }
    };
    get("cuMemAddressReserve", (void**)&v.reserve); get("cuMemAddressFree", (void**)&v.addrFree);
    get("cuMemCreate", (void**)&v.create); get("cuMemRelease", (void**)&v.release);
    get("cuMemMap", (void**)&v.map); get("cuMemUnmap", (void**)&v.unmap); get("cuMemSetAccess", (void**)&v.access);
    return v;
  }();
  return c;
}
#else
;
#endif
// 🔴 A BUFFER GIVEN BACK STAYS MAPPED until its pages are wanted: a stage on the short-of-room paths gives its buffers
// back and the next pass asks for the same sizes again, and unmapped and mapped afresh each time the pages cost 10%
// of a fold (1,024 tokens with 10.5 GiB of an A100 free: 11.45 s against the pool's 10.36). Kept, a buffer of the same
// span comes back as it was; another size takes the idle pages first, then a kept buffer's (unmapped), then the card's
struct Buf { size_t span; std::vector<CUmemGenericAllocationHandle> held; bool kept = false; };
inline LF_TLS std::vector<CUmemGenericAllocationHandle> IDLE;     // pieces no buffer holds
inline LF_TLS std::map<void*, Buf> BUFS;
inline LF_TLS std::multimap<size_t, void*> KEPT;                   // given back, still mapped: span -> address
inline size_t idle() {
  size_t kept = 0; for (auto& [span, p] : KEPT) kept += span;
  return IDLE.size() * PAGE + kept;
}
LF_ONCE_O void unmapKept(std::multimap<size_t, void*>::iterator k)
#if LF_BODY_O
{
  auto it = BUFS.find(k->second);
  const Calls& c = calls();
  c.unmap((CUdeviceptr)k->second, it->second.span); c.addrFree((CUdeviceptr)k->second, it->second.span);
  for (auto h : it->second.held) IDLE.push_back(h);
  BUFS.erase(it); KEPT.erase(k);
}
#else
;
#endif
LF_ONCE_O void trim()
#if LF_BODY_O
{     // (every kept buffer unmapped, and the idle pieces back to the card)
  if (!KEPT.empty() || !IDLE.empty()) ++MEM_GEN;
  while (!KEPT.empty()) unmapKept(KEPT.begin());
  for (auto h : IDLE) calls().release(h);
  IDLE.clear();
}
#else
;
#endif
// 🔴 ...AND THE CARD ITSELF KEPT FREE BESIDE THEM: idle and kept pieces count as free memory (deviceMemInfo), so every
// size the fold chose saw them as room - but some of what a fold needs comes from the driver alone, never from these
// pieces: a kernel's code loaded on its first launch (CUDA loads modules lazily), and the runtime's own allocations.
// Protenix-2 at 4,160 tokens on a 40 GB A100 held 25.9 GB of idle pieces with 0.21 GB of the card free, and the first
// launch of its single track's kernels failed - "CUDA unknown error before stage single" (or "out of memory"), and
// only where the host ran ahead of the device: with every stage synchronised it folded (2026-12-01). So the card keeps
// CARD_FREE_KEPT free of them: given back to it after each synchronised release, and asked of it before a new piece
static constexpr size_t CARD_FREE_KEPT = (size_t)1 << 30;
inline size_t cardFree() { size_t f, t; CK(cudaMemGetInfo(&f, &t)); return f; }
// ...but not the same pieces over and over: where a stage's own buffers dip into the kept gigabyte, every block gave them
// back and its next buffers created them again - OpenBind-0 at 1,025 tokens in 6 GB, from the third fold of a process, 26
// pieces a triangle, the device idle for two thirds of a 17.3 s trunk. Once CHURNED pieces have been created again (some
// blocks: their kernels have been launched) the card keeps CARD_FREE_CHURNED only, until the stage ends (releaseScratch()).
// Idle pieces are free memory to every size chosen, so no size changes with it
static constexpr size_t CARD_FREE_CHURNED = (size_t)128 << 20;
static constexpr size_t CHURNED = 128;
inline LF_TLS size_t RELEASED = 0, RECREATED = 0;    // this stage's pieces given to the card and not created again; created again
LF_ONCE_O void releaseIdle(size_t want)
#if LF_BODY_O
{     // (idle pieces back to the card until it has `want` free)
  while (!IDLE.empty() && cardFree() < want) { calls().release(IDLE.back()); IDLE.pop_back(); ++MEM_GEN; ++RELEASED; }
}
#else
;
#endif
LF_ONCE_O void keepCardFree(bool stageEnd = false)
#if LF_BODY_O
{     // (the caller has waited for the device: nothing reads a kept buffer)
  if (stageEnd) RELEASED = RECREATED = 0;
  const size_t want = RECREATED >= CHURNED ? CARD_FREE_CHURNED : CARD_FREE_KEPT;
  if (cardFree() >= want) return;
  releaseIdle(want);
  while (cardFree() < want && !KEPT.empty()) { unmapKept(std::prev(KEPT.end())); releaseIdle(want); }
}
#else
;
#endif
inline void giveBack(void* p) {    // (the caller has waited for the device: nothing reads it)
  Buf& b = BUFS[p];
  b.kept = true; KEPT.emplace(b.span, p); ++MEM_GEN;
}
// `bytes` as pages, or cudaErrorMemoryAllocation with nothing kept
LF_ONCE_O cudaError_t take(void** p, size_t bytes)
#if LF_BODY_O
{
  const Calls& c = calls();
  const size_t n = (bytes + PAGE - 1) / PAGE, span = n * PAGE;
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  int dev; CK(cudaGetDevice(&dev)); prop.location.id = dev;
  auto same = KEPT.find(span);
  if (same != KEPT.end()) {     // (one of this span, still mapped)
    *p = same->second; BUFS[*p].kept = false; KEPT.erase(same); ++MEM_GEN;
    return cudaSuccess;
  }
  Buf b{span, {}};
  while (b.held.size() < n) {
    if (!IDLE.empty()) { b.held.push_back(IDLE.back()); IDLE.pop_back(); continue; }
    // (a new piece would leave the card short: a kept buffer's pieces first - nothing reads one, its caller waited)
    if (!KEPT.empty() && cardFree() < PAGE + CARD_FREE_KEPT) { unmapKept(std::prev(KEPT.end())); continue; }
    CUmemGenericAllocationHandle h;
    CUresult r = c.create(&h, PAGE, &prop, 0);
    if (r == CUDA_ERROR_OUT_OF_MEMORY && !KEPT.empty()) { unmapKept(std::prev(KEPT.end())); continue; }   // (the largest kept one's)
    if (r == CUDA_ERROR_OUT_OF_MEMORY) { CK(lfDeviceSynchronize()); CK(cudaMemPoolTrimTo(scratchPool(), 0)); CK(cudaMemPoolTrimTo(heldPool(), 0)); r = c.create(&h, PAGE, &prop, 0); }
    if (r != CUDA_SUCCESS) { for (auto k : b.held) IDLE.push_back(k); return cudaErrorMemoryAllocation; }
    b.held.push_back(h);
    if (RELEASED) { --RELEASED; ++RECREATED; }
  }
  CUdeviceptr base = 0;
  if (c.reserve(&base, span, PAGE, 0, 0) != CUDA_SUCCESS) { for (auto k : b.held) IDLE.push_back(k); return cudaErrorMemoryAllocation; }
  for (size_t i = 0; i < n; ++i)
    if (c.map(base + i * PAGE, PAGE, 0, b.held[i], 0) != CUDA_SUCCESS) { fprintf(stderr, "scratch pages: map failed\n"); lfExit(1); }
  CUmemAccessDesc a{}; a.location = prop.location; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (c.access(base, span, &a, 1) != CUDA_SUCCESS) { fprintf(stderr, "scratch pages: access failed\n"); lfExit(1); }
  *p = (void*)base; BUFS[*p] = std::move(b); ++MEM_GEN;
  return cudaSuccess;
}
#else
;
#endif
}  // namespace pages
// Buffers whose padding rows zeroOnce (diffusion.cuh) has zeroed, by address and size. An address names
// CONTENTS only until it is given back - the next buffer handed out there, in this job or the next one a
// resident server folds, holds whatever its last owner wrote - so a give-back forgets it.
inline LF_TLS std::map<void*, size_t> ZEROED;
// a scratch buffer given back, whichever way it was made
inline void scratchFree(void* p) {
  ZEROED.erase(p);
  if (pages::BUFS.count(p)) pages::giveBack(p); else { CK(cudaFreeAsync(p, STREAM)); ++MEM_GEN; }
}
// 🔴 inside a capture, the answer the eager pass last got: a captured pass must choose what its eager pass chose, and
// cudaMemGetInfo is the CARD's free memory, which another process moves between the two - a chunk sized larger in
// the capture than in the pass that sized its scratch killed the fold ("scratch slot.0 grows inside a graph
// capture", rosettafold3 beside three other folding processes, 2026-10-31; alone the same fold is clean)
// A --memory budget's reservation: the card's free memory beyond the budget, held as one allocation (memBudget)
inline LF_TLS size_t MEM_BALLAST = 0;
// ...and what is kept spare beside a whole form: a fixed amount where a port sets one (AF3), the card's fractions where
// it does not (AF2, ESMFold2) - an eighth of the card kept 5 GB spare on a 40 GB A100 and 12 on a 96 GB card, which at
// 256 tokens declined three whole forms of under 1 GB together with 4 GB free (1.03x that fold)
inline LF_TLS size_t MEM_RESERVE = 0;
// (the fraction counts only where MEM_RESERVE is 0: under AF3's families every caller's, foldFits' too, is the fixed amount)
inline size_t spareKept(size_t total, int fraction) { return MEM_RESERVE ? MEM_RESERVE : total / fraction; }
// 🔴 ON A GPU THAT SHARES THE HOST'S MEMORY (a DGX Spark's GB10: cudaDevAttrIntegrated) cudaMemGetInfo's free memory is
// Linux's MemFree, which leaves out the file cache the kernel gives back on demand - 52.9 GB "free" with 124 GB
// available, ~70 GB of it the cache of weight files read earlier. Every short-of-room rule then took its big-input path
// with the memory there: ESMFold2 at 1024 tokens folded its trunk in the blocked forms, without the FP8 kernels, 86.9 s
// where the whole forms are 38.5 (2026-11-15) - and by how much depended on what the cache happened to hold. There,
// free is MemAvailable (/proc/meminfo); 0 off such a device or where it cannot be read
inline size_t unifiedAvailable() {
  static const bool unified = [] {
    int d = 0, v = 0;
    return cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, d) == cudaSuccess && v != 0;
  }();
  if (!unified) return 0;
  FILE* m = fopen("/proc/meminfo", "r");
  if (!m) return 0;
  char line[256];
  unsigned long long kb = 0;
  while (fgets(line, sizeof line, m)) if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
  fclose(m);
  return (size_t)kb * 1024;
}
// Both reclaimable host memory and idle device pages count toward the same
// budgeted total. Credit idle pages only up to the room that remains.
inline constexpr size_t freeWithIdle(size_t driverFree, size_t available, size_t idle, size_t total) {
  const size_t free = std::min(total, std::max(driverFree, available));
  return free + std::min(idle, total - free);
}
LF_ONCE_O void deviceMemInfo(size_t* f, size_t* t)
#if LF_BODY_O
{
  static LF_TLS size_t lastF = 0, lastT = 0;
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone && lastT != 0) { *f = lastF; *t = lastT; return; }
  // ...and outside one the answer stands until this process allocates or frees (MEM_GEN, which every allocation path
  // bumps - roomFor already asked this way): the driver was asked 867 times in a 68-token fold's trunk, 15 ms of its
  // 119 ms, for an answer that had not changed. Another process's allocation is missed until our own next one, which
  // is the window a caller had anyway between asking and allocating
  static LF_TLS uint64_t lastGen = 0;
  if (lastT != 0 && lastGen == MEM_GEN) { *f = lastF; *t = lastT; return; }
  CK(cudaMemGetInfo(f, t));
  const size_t idle = poolIdle() + pages::idle();
  *t -= std::min(*t, MEM_BALLAST);
  *f = freeWithIdle(*f, unifiedAvailable(), idle, *t);
  lastF = *f; lastT = *t; lastGen = MEM_GEN;
}
#else
;
#endif
// 🔴 A BUDGET IS A SMALLER CARD, NOT A SMALLER ANSWER TO "HOW MUCH IS FREE". It was that answer: free memory capped at
// what the budget had left, which steered every choice the fold makes by asking, and limited nothing else - an
// allocation past the budget simply succeeded, so the pool never met the refusal that, on a real card, makes it give
// back its idle pages and retry. On a 97.8 GB GH200, 4,096 tokens under --memory=40 held 62.7 GB where a 40 GB A100
// folds them in 39.3, and the A100 itself under --memory=30 held 40.2 (2026-12-01); and with more held than budgeted,
// "free" (the pool's idle pages) outgrew the budgeted total and --mem printed 18446744073 GB in use. Now the memory
// beyond the budget is taken from the card at once, as one allocation nothing touches: the driver refuses past the
// budget, the fold takes the paths and the retries of a card that size, and the total it reports is that card's.
inline void memBudget(size_t bytes) {
  size_t f, t; CK(cudaMemGetInfo(&f, &t));
  if (f <= bytes) return;     // (the card already has no more free than the budget)
  void* p = nullptr;
  if (lfMalloc(&p, f - bytes) != cudaSuccess) { fprintf(stderr, "--memory: could not set aside %.2f GB beyond the budget\n", (f - bytes) / 1e9); lfExit(1); }
  MEM_BALLAST = f - bytes; ++MEM_GEN;
  fprintf(stderr, "--memory: %.2f GB of the card's %.2f GB free set aside, %.2f GB left for the fold\n", MEM_BALLAST / 1e9, f / 1e9, bytes / 1e9);
}
inline void trimPool() { ++MEM_GEN; CK(lfDeviceSynchronize()); CK(cudaMemPoolTrimTo(scratchPool(), 0)); CK(cudaMemPoolTrimTo(heldPool(), 0)); }
LF_ONCE_O cudaError_t devMallocBytes(void** p, size_t bytes)
#if LF_BODY_O
{
  ++MEM_GEN;
  cudaError_t e = lfMalloc(p, bytes);
  if (e == cudaErrorMemoryAllocation && (poolIdle() || pages::idle())) { cudaGetLastError(); trimPool(); pages::trim(); e = lfMalloc(p, bytes); }
  return e;
}
#else
;
#endif
template <class P> cudaError_t devMalloc(P** p, size_t bytes) { return devMallocBytes((void**)p, bytes); }
// ...and for a small buffer kept for the process (a kernel's packed weights, a scale, a counter), first made wherever its kernel first
// runs, which may be inside a graph capture: there nothing may wait for the device, so only what the pools can give back without one. From
// the plain cudaMalloc 16 MB was refused with 11 GB idle in the pools: OpenDDE at 2,199 tokens on an L40S, "out of memory"
// (the trunk is captured in the thread-local mode, in which an allocation or a wait on another stream is refused: "operation not
// permitted when stream is capturing". Inside this scope the thread's mode is relaxed; outside a capture it does nothing)
struct CaptureRelaxed {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed; bool on = false;
  CaptureRelaxed() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone; CK(cudaStreamIsCapturing(STREAM, &st));
    if ((on = st != cudaStreamCaptureStatusNone)) CK(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  ~CaptureRelaxed() { if (on) cudaThreadExchangeStreamCaptureMode(&mode); }
  CaptureRelaxed(const CaptureRelaxed&) = delete; CaptureRelaxed& operator=(const CaptureRelaxed&) = delete;
};
LF_ONCE_O cudaError_t keptMallocBytes(void** p, size_t bytes)
#if LF_BODY_O
{
  CaptureRelaxed scope;
  if (!scope.on) return devMallocBytes(p, bytes);
  ++MEM_GEN;
  cudaError_t e = lfMalloc(p, bytes);
  if (e == cudaErrorMemoryAllocation && (poolIdle() || pages::idle())) {
    cudaGetLastError(); CK(cudaMemPoolTrimTo(scratchPool(), 0)); CK(cudaMemPoolTrimTo(heldPool(), 0));
    for (auto h : pages::IDLE) pages::calls().release(h);
    pages::IDLE.clear();
    e = lfMalloc(p, bytes);
  }
  return e;
}
#else
;
#endif
template <class P> cudaError_t keptMalloc(P** p, size_t bytes) { return keptMallocBytes((void**)p, bytes); }

// ---------------------------------------------------------------- the exported model
struct Entry { char kind; size_t offset, length; double value; int seg; size_t devOffset = 0; int rec = -1; };

// ---------------------------------------------------------------- af3-any-model's blobs, read as they are
// A blob (<model>.<storage>.bin.zst: alphafold3.model.params' records, float32 / float16 / bfloat16 / int8 with its
// scales) loads straight into a Model: decompressed once into record-aligned shards beside it, its bytes go to the
// device and are decoded there into the float32 copy, so nothing is decoded on the host and no float32 file is
// ever written.
#ifndef LF_BREC_DEFINED
#define LF_BREC_DEFINED 1
struct BRec { int file; size_t byteOffset, scaleOffset, elements, dst, first = 0; int kind, block;
               size_t rows = 0; int rowBlocks = 0; };
#endif
// kind: 0 float32, 1 float16, 4 zeros (a map's `z`),
// 5 gathered (a map's `p` lines: parts of bundle tensors decoded into scratch, see GPart),
// 6 int8 as af3-any-model's blobs store it (a float32 scale per CHANNEL of the last axis, `block` of them, and per
//   BLOCK of rows: `rowBlocks` of the `rows`, ceil(rows / rowBlocks) rows each - its params.dequantise_int8),
// 7 bfloat16 (a blob's uint16 bit patterns),
// 8 a map's `c` line: literal values (byteOffset indexes Segment::consts) - stock AlphaFold 3's frozen Fourier
//   embedding, a constant of its source that DeepMind's af3.bin.zst does not carry;
// first: the element of the blob tensor this entry starts at (a map's slice of a stacked tensor)
// A map's `p` line: one PART of a gathered tensor - a grid of up to 6 axes walked over the destination
// (dst + sum i_k * dstStride_k) and one or two sources (srcOff + sum i_k * srcStride_k, into a bundle
// tensor decoded whole into scratch). op: 'v' the source, 'x' the product of two (one float32 multiply,
// as the page's loader folds a LayerNorm scale into a projection), 'i' the source as an int32 (a
// residue table the bundle stores as float32), 'o' one. What no part covers is zero.
struct GPart { int rec, op, rank, nsrc; size_t dims[6], dst; long long dstStride[6]; int src[2]; size_t srcOff[2]; long long srcStride[2][6]; };
struct GPartD { unsigned long long o0, n, dst, off[2], dims[6]; long long ds[6], ss[2][6]; int rank, op; };
// Each port's main driver owns the common non-template kernel stubs. Secondary units
// that use these inline launchers need only the declarations and the shared host state.
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void __launch_bounds__(256, 8)
bundleGatherK(const float* __restrict__ scratch, const GPartD* __restrict__ parts, float* __restrict__ out);
#else
__global__ void __launch_bounds__(256, 8)
bundleGatherK(const float* __restrict__ scratch, const GPartD* __restrict__ parts, float* __restrict__ out)
#if LF_OWN(0)
{
  __shared__ GPartD p;
  if (threadIdx.x == 0) p = parts[blockIdx.y];
  __syncthreads();
  for (unsigned long long o = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; o < p.n;
       o += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long r = p.o0 + o; long long d = (long long)p.dst, a = (long long)p.off[0], b = (long long)p.off[1];
    if (r <= 0xffffffffull) {
      uint32_t r32 = (uint32_t)r;
      for (int k = p.rank - 1; k >= 0; --k) {
        uint32_t dim = (uint32_t)p.dims[k];
        long long i = (long long)(r32 % dim); r32 /= dim;
        d += i * p.ds[k]; a += i * p.ss[0][k]; b += i * p.ss[1][k];
      }
    } else {
      for (int k = p.rank - 1; k >= 0; --k) {
        long long i = (long long)(r % p.dims[k]); r /= p.dims[k];
        d += i * p.ds[k]; a += i * p.ss[0][k]; b += i * p.ss[1][k];
      }
    }
    float v;
    if (p.op == 'o') v = 1.f;
    else if (p.op == 'x') v = __fmul_rn(__ldg(scratch + a), __ldg(scratch + b));
    else if (p.op == 'i') v = __int_as_float((int)__ldg(scratch + a));
    else v = __ldg(scratch + a);
    out[d] = v;
  }
}
#else
;
#endif
#endif
// A JSON value (enough of JSON for a config.json)
struct Json {
  enum T { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
  double num = 0; std::string str; std::vector<Json> arr; std::vector<std::pair<std::string, Json>> obj;
  const Json* get(const std::string& k) const { for (auto& [n, v] : obj) if (n == k) return &v; return nullptr; }
  [[noreturn]] static void fail(const char* msg) { fprintf(stderr, "JSON: %s\n", msg); lfExit(1); }
  static Json parse(const std::string& text) {
    size_t i = 0; Json v = value(text, i); ws(text, i);
    if (i != text.size()) fail("trailing garbage");
    return v;
  }
  static void ws(const std::string& s, size_t& i) { while (i < s.size() && isspace((unsigned char)s[i])) ++i; }
  static std::string string_(const std::string& s, size_t& i) {
    if (i >= s.size() || s[i] != '"') fail("expected string");
    std::string out; ++i;
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\') {
        ++i;
        if (i >= s.size()) fail("unterminated escape");
        char c = s[i++];
        if (c == 'n') out += '\n'; else if (c == 't') out += '\t';
        else if (c == 'u') { if (s.size() - i < 4) fail("truncated unicode escape"); out += '?'; i += 4; }
        else out += c;
      } else out += s[i++];
    }
    if (i >= s.size() || s[i] != '"') fail("unterminated string");
    ++i; return out;
  }
  static Json value(const std::string& s, size_t& i) {
    ws(s, i); Json v;
    if (i >= s.size()) fail("unexpected end");
    char c = s[i];
    if (c == '{') {
      v.t = OBJ; ++i; ws(s, i);
      if (i >= s.size()) fail("unexpected end");
      if (s[i] == '}') { ++i; return v; }
      for (;;) {
        ws(s, i); std::string k = string_(s, i); ws(s, i);
        if (i >= s.size() || s[i] != ':') fail("expected ':'");
        ++i;
        v.obj.push_back({k, value(s, i)}); ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i >= s.size() || s[i] != '}') fail("expected '}'");
        ++i; return v;
      }
    }
    if (c == '[') {
      v.t = ARR; ++i; ws(s, i);
      if (i >= s.size()) fail("unexpected end");
      if (s[i] == ']') { ++i; return v; }
      for (;;) {
        v.arr.push_back(value(s, i)); ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i >= s.size() || s[i] != ']') fail("expected ']'");
        ++i; return v;
      }
    }
    if (c == '"') { v.t = STR; v.str = string_(s, i); return v; }
    if (s.size() - i >= 4 && !strncmp(s.c_str() + i, "true", 4)) { v.t = BOOL; v.num = 1; i += 4; return v; }
    if (s.size() - i >= 5 && !strncmp(s.c_str() + i, "false", 5)) { v.t = BOOL; i += 5; return v; }
    if (s.size() - i >= 4 && !strncmp(s.c_str() + i, "null", 4)) { i += 4; return v; }
    char* end = nullptr; v.t = NUM; v.num = strtod(s.c_str() + i, &end);
    if (end == s.c_str() + i || !std::isfinite(v.num)) fail("invalid value");
    i = (size_t)(end - s.c_str()); return v;
  }
};
// the decode, one tensor of the shard a blockIdx.y
struct BDecode { unsigned long long src, dst, n, scale, first, rows; int kind, block, rowBlocks; };
__device__ __forceinline__ float bundleHalf(const unsigned char* __restrict__ p) {
  unsigned short h = (((uintptr_t)p & 1) == 0) ? __ldg(reinterpret_cast<const unsigned short*>(p))
                                               : (unsigned short)(__ldg(p) | (__ldg(p + 1) << 8));
  return __half2float(__ushort_as_half(h));
}
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void __launch_bounds__(256, 8)
bundleDecodeK(const unsigned char* __restrict__ raw, const BDecode* __restrict__ table, float* __restrict__ out);
#else
__global__ void __launch_bounds__(256, 8)
bundleDecodeK(const unsigned char* __restrict__ raw, const BDecode* __restrict__ table, float* __restrict__ out)
#if LF_OWN(0)
{
  __shared__ BDecode d;
  if (threadIdx.x == 0) d = table[blockIdx.y];
  __syncthreads();
  unsigned long long o0 = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (o0 >= d.n) return;
  uint32_t block32 = (uint32_t)d.block;
  int bshift = (block32 > 0 && (block32 & (block32 - 1)) == 0) ? (__ffs((int)block32) - 1) : -1;
  unsigned long long g6 = (d.kind == 6 && d.rowBlocks > 0) ? (d.rows + d.rowBlocks - 1) / d.rowBlocks : 1;
  uint32_t g6_32 = (uint32_t)g6;
  int kind = d.kind;
  unsigned long long src = d.src, dst = d.dst, n = d.n, scaleOff = d.scale, first = d.first;
  for (unsigned long long o = o0; o < n; o += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long i = first + o;     // the bundle tensor's element
    float v;
    if (kind == 4) { out[dst + o] = 0.f; continue; }
    if (kind == 0) { unsigned int w; memcpy(&w, raw + src + 4 * i, 4); v = __uint_as_float(w); }
    else if (kind == 1) v = bundleHalf(raw + src + 2 * i);
    else if (kind == 6) {          // (float32 times float32, as numpy multiplies them)
      unsigned long long row, col, rg;
      if (i <= 0xffffffffull) {
        uint32_t i32 = (uint32_t)i;
        uint32_t r32 = (bshift >= 0) ? (i32 >> bshift) : (i32 / block32);
        col = (bshift >= 0) ? (i32 & (block32 - 1)) : (i32 - r32 * block32);
        row = r32;
        rg = r32 / g6_32;
      } else {
        row = i / block32; col = i % block32; rg = row / g6;
      }
      unsigned int w; memcpy(&w, raw + scaleOff + 4 * (rg * block32 + col), 4);
      v = __fmul_rn((float)(signed char)__ldg(raw + src + i), __uint_as_float(w));
    } else {                         // 7: bfloat16
      unsigned int h = (unsigned int)(__ldg(raw + src + 2 * i) | (__ldg(raw + src + 2 * i + 1) << 8));
      v = __uint_as_float(h << 16);
    }
    out[dst + o] = v;
  }
}
#else
;
#endif
#endif
inline float hostHalf(const unsigned char* p) { __half_raw r; r.x = (unsigned short)(p[0] | (p[1] << 8)); return __half2float(__half(r)); }
// model.idx/model.bin pairs, mapped: the input's directory and (af2, ef2 --weights=DIR) the weights'
// On the device every tensor starts on 16 bytes (devOffset), wherever the file packed it: cuBLAS's
// vector-load kernels need it (align1 kernels otherwise, and a batched GEMM, which cannot see its
// pointers, faults). runs: the file's byte ranges and where each lands, in file order.
struct Run { size_t src, dst, bytes; };
// data: the file mapped, only once the host reads an entry (f()): a large file goes to the device by
// pread into pinned buffers - a mapping of the 2.9 GB ef2 weights cost ~300 ms of page faults to
// read and 275 ms more to tear down when the process exited, after its PDB was written
inline std::atomic<long> SEGMENTS_MADE{0};
struct Segment { const float* data; size_t bytes; float* device; std::map<std::string, void*> halfMirrors;
                 long id = ++SEGMENTS_MADE;           // (never given twice: a file's place in Model::segs is, to the next input's)
                 int fd = -1;
                 size_t deviceBytes = 0; std::vector<Run> runs;
                 bool bundle = false; bool compacted = false; std::string dir; std::vector<std::string> files; std::vector<BRec> recs;
                 std::map<int, std::vector<float>> hostCopies;     // a bundle tensor the host read, decoded
                 std::vector<BRec> srcRecs; size_t scratchElems = 0; std::vector<GPart> parts;   // (gathered tensors)
                 // RESIDENT int8 (loadBundle's residentPrefix): tensors kept on the device as their codes and scales,
                 // never decoded into the float32 copy - a model too large for it (ESM-C 6B: 25 GB as float32, 6.4 GB
                 // as codes; ESM2 3B: 11 and 2.7) - each with where its codes and scales land in `resident`
                 struct Res { BRec b; size_t codes, scales; };
                 std::vector<Res> residentRecs; unsigned char* resident = nullptr; size_t residentBytes = 0;
                 std::vector<std::vector<float>> consts;   // (a map's `c` lines, kind 8)
               };
// A float32 array as a NumPy .npy file (format 1.0: magic, header dict padded to 64 bytes, data)
inline FILE* openNpy(const std::string& path, const std::vector<size_t>& shape) {
  std::string dims;
  for (size_t k = 0; k < shape.size(); ++k) dims += std::to_string(shape[k]) + (shape.size() == 1 || k + 1 < shape.size() ? "," : "");
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
  size_t total = 10 + header.size() + 1;
  header += std::string((64 - total % 64) % 64, ' ') + "\n";
  FILE* f = openOut(path, "wb");
  const char magic[] = "\x93NUMPY\x01\x00";
  fwrite(magic, 1, 8, f);
  uint16_t len = (uint16_t)header.size(); fwrite(&len, 2, 1, f);
  fwrite(header.data(), 1, header.size(), f);
  return f;
}
inline void closeNpy(FILE* f, const std::string& path) {
  bool failed = ferror(f);
  if (fclose(f) || failed) lfFailJob("cannot finish writing " + path);
}
inline void writeNpy(const std::string& path, const std::vector<float>& data, const std::vector<size_t>& shape) {
  FILE* f = openNpy(path, shape);
  fwrite(data.data(), sizeof(float), data.size(), f);
  closeNpy(f, path);
}
// Strip trailing .pdb / .cif extension to obtain the output prefix stem.
inline std::string outStem(const std::string& out) {
  return out.size() > 4 && (out.substr(out.size() - 4) == ".pdb" || out.substr(out.size() - 4) == ".cif")
    ? out.substr(0, out.size() - 4) : out;
}
// Double-buffered pinned host staging for O(1)-RAM overlapped disk I/O + PCIe DMA (.npy export and import).
struct NpyPinnedPair {
  void* ptr[2] = {nullptr, nullptr};
  bool pinned = false;
  cudaStream_t stream = nullptr;
  bool active = false;
  NpyPinnedPair() = default;
  NpyPinnedPair(const NpyPinnedPair&) = delete;
  NpyPinnedPair& operator=(const NpyPinnedPair&) = delete;
  NpyPinnedPair(NpyPinnedPair&&) = delete;
  NpyPinnedPair& operator=(NpyPinnedPair&&) = delete;
  bool alloc(size_t slotBytes, unsigned int flags, cudaStream_t s, int slots = 2) {
    stream = s;
    const int n = slots < 2 ? 1 : 2;
    if (lfHostAlloc(&ptr[0], slotBytes, flags) == cudaSuccess) {
      if (n == 1 || lfHostAlloc(&ptr[1], slotBytes, flags) == cudaSuccess) {
        pinned = true;
        return true;
      }
      cudaGetLastError();
      lfFreeHost(ptr[0]); ptr[0] = nullptr;
    } else {
      cudaGetLastError();
    }
    ptr[0] = malloc(slotBytes);
    ptr[1] = n == 2 ? malloc(slotBytes) : nullptr;
    if (!ptr[0] || (n == 2 && !ptr[1])) {
      free(ptr[0]); free(ptr[1]);
      ptr[0] = ptr[1] = nullptr;
      return false;
    }
    return true;
  }
  ~NpyPinnedPair() {
    if (active) cudaStreamSynchronize(stream);
    for (int i = 0; i < 2; ++i) {
      if (!ptr[i]) continue;
      if (pinned) lfFreeHost(ptr[i]); else free(ptr[i]);
      ptr[i] = nullptr;
    }
  }
};
struct NpyEventPair {
  cudaEvent_t ev[2] = {nullptr, nullptr};
  explicit NpyEventPair(int slots = 2) {
    const int n = slots < 2 ? 1 : 2;
    for (int i = 0; i < n; ++i) CK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
  }
  NpyEventPair(const NpyEventPair&) = delete;
  NpyEventPair& operator=(const NpyEventPair&) = delete;
  ~NpyEventPair() {
    for (int i = 0; i < 2; ++i) if (ev[i]) cudaEventDestroy(ev[i]);
  }
};
inline float npyToFloat(float v) { return v; }
inline float npyToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }
inline float npyToFloat(__half v) { return __half2float(v); }
// Stream a device tensor directly to a C-order float32 .npy file using double-buffered pinned host memory.
// Supports float32, __nv_bfloat16, or __half device storage (widening on host overlapped with D2H DMA and fwrite).
// An optional host transform sees complete last-dimension rows after the copy and before each write.
template <class SrcT = float>
inline void writeNpyFromDevice(const std::string& path, const void* devSrc, const std::vector<size_t>& shape,
                               cudaStream_t stream = STREAM,
                               void (*transform)(float*, size_t, size_t) = nullptr) {
  size_t total = 1;
  for (size_t d : shape) {
    if (d && total > SIZE_MAX / d) lfFailJob("shape overflow writing " + path);
    total *= d;
  }
  FILE* f = openNpy(path, shape);
  struct FileGuard { FILE* f; ~FileGuard() { if (f) fclose(f); } } fg{f};
  if (total == 0) { fg.f = nullptr; closeNpy(f, path); return; }
  constexpr size_t kChunk = 2u << 20;  // 2M elements/slot (16 MiB total for fp32, 8 MiB for bf16/fp16)
  const size_t width = transform && !shape.empty() ? shape.back() : 1;
  const size_t slotElems = std::min(total, std::max<size_t>(1, kChunk / width) * width);
  const int slots = total > slotElems ? 2 : 1;
  NpyPinnedPair stage;
  if (!stage.alloc(slotElems * sizeof(SrcT), cudaHostAllocDefault, stream, slots)) {
    lfFailJob("out of host memory writing " + path);
  }
  NpyEventPair ev(slots);
  std::vector<float> widened;
  if constexpr (!std::is_same_v<SrcT, float>) widened.resize(slotElems);
  const auto* src = reinterpret_cast<const SrcT*>(devSrc);
  size_t first = std::min(slotElems, total);
  stage.active = true;
  CK(cudaMemcpyAsync(stage.ptr[0], src, first * sizeof(SrcT), cudaMemcpyDeviceToHost, stream));
  CK(cudaEventRecord(ev.ev[0], stream));
  size_t offset = 0;
  int cur = 0;
  bool writeOk = true;
  while (offset < total) {
    const size_t want = std::min(slotElems, total - offset);
    const size_t nextOff = offset + want;
    const int nxt = cur ^ 1;
    if (nextOff < total) {
      const size_t nextWant = std::min(slotElems, total - nextOff);
      CK(cudaMemcpyAsync(stage.ptr[nxt], src + nextOff, nextWant * sizeof(SrcT), cudaMemcpyDeviceToHost, stream));
      CK(cudaEventRecord(ev.ev[nxt], stream));
    }
    CK(cudaEventSynchronize(ev.ev[cur]));
    float* data;
    if constexpr (std::is_same_v<SrcT, float>) {
      data = static_cast<float*>(stage.ptr[cur]);
    } else {
      const auto* h = reinterpret_cast<const SrcT*>(stage.ptr[cur]);
      for (size_t i = 0; i < want; ++i) widened[i] = npyToFloat(h[i]);
      data = widened.data();
    }
    if (transform) transform(data, want / width, width);
    const size_t written = fwrite(data, sizeof(float), want, f);
    if (written != want) { writeOk = false; break; }
    offset = nextOff;
    cur = nxt;
  }
  if (!writeOk) {
    cudaStreamSynchronize(stream);
    stage.active = false;
    fg.f = nullptr;
    fclose(f);
    lfFailJob("cannot finish writing " + path);
  }
  stage.active = false;
  fg.f = nullptr;
  closeNpy(f, path);
}
// Stream a C-order float32 .npy file directly into device memory using double-buffered pinned DMA.
LF_ONCE_O bool readNpyToDevice(const std::string& path, float* dst, const std::vector<size_t>& expectedShape,
                            cudaStream_t stream = STREAM)
#if LF_BODY_O
{
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
  struct FileGuard { FILE* f; ~FileGuard() { if (f) fclose(f); } } fg{f};
  unsigned char magic[8];
  if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "\x93NUMPY", 6) != 0) {
    fprintf(stderr, "%s: not a .npy file\n", path.c_str()); return false;
  }
  uint32_t headerLen = 0;
  if (magic[6] == 1 && magic[7] == 0) {
    uint16_t h16 = 0;
    if (fread(&h16, 2, 1, f) != 1) { fprintf(stderr, "%s: truncated header length\n", path.c_str()); return false; }
    headerLen = h16;
  } else if ((magic[6] == 2 || magic[6] == 3) && magic[7] == 0) {
    if (fread(&headerLen, 4, 1, f) != 1) { fprintf(stderr, "%s: truncated header length\n", path.c_str()); return false; }
  } else {
    fprintf(stderr, "%s: unsupported .npy version %u.%u\n", path.c_str(), (unsigned)magic[6], (unsigned)magic[7]);
    return false;
  }
  constexpr uint32_t kMaxHeader = 1u << 20;
  if (headerLen == 0 || headerLen > kMaxHeader) {
    fprintf(stderr, "%s: invalid .npy header length %u\n", path.c_str(), headerLen); return false;
  }
  std::string hdr(headerLen, '\0');
  if (fread(hdr.data(), 1, headerLen, f) != headerLen) {
    fprintf(stderr, "%s: truncated header\n", path.c_str()); return false;
  }
  // Structural Python dict parser for .npy header: {'descr': '<f4', 'fortran_order': False, 'shape': (...)}
  size_t pos = 0;
  auto skipWs = [&] { while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\t' || hdr[pos] == '\r' || hdr[pos] == '\n')) ++pos; };
  auto parseStr = [&](std::string& out) -> bool {
    skipWs();
    if (pos >= hdr.size() || (hdr[pos] != '\'' && hdr[pos] != '"')) return false;
    char q = hdr[pos++];
    out.clear();
    while (pos < hdr.size() && hdr[pos] != q) {
      if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
      out.push_back(hdr[pos++]);
    }
    if (pos >= hdr.size() || hdr[pos] != q) return false;
    ++pos;
    return true;
  };
  skipWs();
  if (pos >= hdr.size() || hdr[pos++] != '{') {
    fprintf(stderr, "%s: malformed .npy header\n", path.c_str()); return false;
  }
  bool seenDescr = false, seenOrder = false, seenShape = false;
  std::string descr;
  bool fortranOrder = true;
  std::vector<size_t> got;
  for (;;) {
    skipWs();
    if (pos < hdr.size() && hdr[pos] == '}') { ++pos; break; }
    std::string key;
    if (!parseStr(key)) { fprintf(stderr, "%s: malformed .npy header key\n", path.c_str()); return false; }
    skipWs();
    if (pos >= hdr.size() || hdr[pos++] != ':') { fprintf(stderr, "%s: malformed .npy header\n", path.c_str()); return false; }
    skipWs();
    if (key == "descr") {
      if (seenDescr || !parseStr(descr)) { fprintf(stderr, "%s: invalid descr in .npy header\n", path.c_str()); return false; }
      seenDescr = true;
    } else if (key == "fortran_order") {
      if (seenOrder) { fprintf(stderr, "%s: duplicate fortran_order in .npy header\n", path.c_str()); return false; }
      if (hdr.compare(pos, 5, "False") == 0) { fortranOrder = false; pos += 5; }
      else if (hdr.compare(pos, 4, "True") == 0) { fortranOrder = true; pos += 4; }
      else { fprintf(stderr, "%s: invalid fortran_order in .npy header\n", path.c_str()); return false; }
      seenOrder = true;
    } else if (key == "shape") {
      if (seenShape || pos >= hdr.size() || hdr[pos++] != '(') {
        fprintf(stderr, "%s: invalid shape in .npy header\n", path.c_str()); return false;
      }
      got.clear();
      for (;;) {
        skipWs();
        if (pos < hdr.size() && hdr[pos] == ')') { ++pos; break; }
        if (pos >= hdr.size() || hdr[pos] < '0' || hdr[pos] > '9') {
          fprintf(stderr, "%s: invalid shape tuple\n", path.c_str()); return false;
        }
        errno = 0;
        char* end = nullptr;
        unsigned long long d = strtoull(hdr.c_str() + pos, &end, 10);
        if (errno == ERANGE || end == hdr.c_str() + pos || static_cast<unsigned long long>(static_cast<size_t>(d)) != d) {
          fprintf(stderr, "%s: shape dimension overflow\n", path.c_str()); return false;
        }
        got.push_back((size_t)d);
        pos = (size_t)(end - hdr.c_str());
        skipWs();
        if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
        if (pos < hdr.size() && hdr[pos] == ')') { ++pos; break; }
        fprintf(stderr, "%s: invalid shape tuple\n", path.c_str()); return false;
      }
      seenShape = true;
    } else {
      fprintf(stderr, "%s: unexpected key '%s' in .npy header\n", path.c_str(), key.c_str()); return false;
    }
    skipWs();
    if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
    if (pos < hdr.size() && hdr[pos] == '}') { ++pos; break; }
    fprintf(stderr, "%s: malformed .npy header\n", path.c_str()); return false;
  }
  skipWs();
  if (pos != hdr.size() || !seenDescr || !seenOrder || !seenShape) {
    fprintf(stderr, "%s: incomplete or malformed .npy header\n", path.c_str()); return false;
  }
  if (descr != "<f4" && descr != "=f4") {
    fprintf(stderr, "%s: expected float32 (<f4) .npy, got descr '%s'\n", path.c_str(), descr.c_str());
    return false;
  }
  if (fortranOrder) {
    fprintf(stderr, "%s: expected C-order (fortran_order: False) .npy\n", path.c_str()); return false;
  }
  if (got != expectedShape) {
    auto fmt = [](const std::vector<size_t>& v) {
      std::string r = "(";
      for (size_t i = 0; i < v.size(); ++i) r += (i ? ", " : "") + std::to_string(v[i]);
      return r + ")";
    };
    fprintf(stderr, "%s: shape mismatch, got %s expected %s\n", path.c_str(), fmt(got).c_str(), fmt(expectedShape).c_str());
    return false;
  }
  size_t total = 1;
  for (size_t d : expectedShape) {
    if (d && total > SIZE_MAX / d) { fprintf(stderr, "%s: shape overflow\n", path.c_str()); return false; }
    total *= d;
  }
  if (total == 0) {
    if (fgetc(f) != EOF) { fprintf(stderr, "%s: unexpected trailing bytes after 0 floats\n", path.c_str()); return false; }
    return true;
  }
  constexpr size_t kChunk = 2u << 20;  // 2M floats/slot = 16 MiB total double-buffered pinned host RAM
  const size_t slotElems = std::min(total, kChunk);
  const int slots = total > slotElems ? 2 : 1;
  NpyPinnedPair stage;
  if (!stage.alloc(slotElems * sizeof(float), cudaHostAllocDefault, stream, slots)) {
    fprintf(stderr, "%s: out of host memory\n", path.c_str()); return false;
  }
  NpyEventPair ev(slots);
  bool used[2] = {false, false};
  size_t offset = 0;
  int slot = 0;
  bool readOk = true;
  stage.active = true;
  while (offset < total) {
    if (used[slot]) CK(cudaEventSynchronize(ev.ev[slot]));
    const size_t want = std::min(slotElems, total - offset);
    const size_t gotN = fread(stage.ptr[slot], sizeof(float), want, f);
    if (gotN != want) {
      fprintf(stderr, "%s: truncated data (read %zu of %zu floats)\n", path.c_str(), offset + gotN, total);
      readOk = false;
      break;
    }
    CK(cudaMemcpyAsync(dst + offset, stage.ptr[slot], want * sizeof(float), cudaMemcpyHostToDevice, stream));
    CK(cudaEventRecord(ev.ev[slot], stream));
    used[slot] = true;
    offset += want;
    slot ^= 1;
  }
  for (int i = 0; i < 2; ++i) if (used[i]) CK(cudaEventSynchronize(ev.ev[i]));
  stage.active = false;
  if (!readOk) return false;
  if (fgetc(f) != EOF) {
    fprintf(stderr, "%s: unexpected trailing bytes after %zu floats\n", path.c_str(), total);
    return false;
  }
  return true;
}
#else
;
#endif
#include "weightcache.h"
// a resident int8 tensor on the device (a blob's, kind 6): its codes, and float32 scales per channel of the last axis
// (`block` of them) and per block of rows (`rowBlocks` of the `rows`)
struct ResidentInt8 { const signed char* codes; size_t elements; int block;
                      const float* scales32 = nullptr; size_t rows = 0; int rowBlocks = 0; };
// a resident record's scales, in bytes (its codes are one a element)
inline size_t residentScaleBytes(const BRec& b) { return 4 * (size_t)b.rowBlocks * b.block; }
struct Model {
  std::map<std::string, Entry> index;
  std::map<std::string, int> textMeta;    // text-only metadata keys per segment, for duplicate detection
  std::set<std::string> hostOnly;         // entries a file's device copy leaves out (read with f() alone)
  std::deque<Segment> segs;          // (a deque: an upload thread holds a reference while another file loads)
  // Optional derived resident-weight caches. Notify before resident names/storage can be reused;
  // ordinary input unloads do not invalidate a resident tower.
  std::vector<std::function<void()>> residentForgetHooks;

  // AF2's exporter writes its model name as text. Every other metadata key
  // must be numeric so a bad job can be rejected before a required meta() read.
  enum class MetaKind { Number, Text, Invalid };
  static MetaKind readMeta(std::istream& in, const std::string& name, double& value) {
    std::string raw, extra;
    if (!(in >> raw)) return MetaKind::Invalid;
    const MetaKind text = name == "meta/model" ? MetaKind::Text : MetaKind::Invalid;
    if (in >> extra) return text;
    const size_t pos = (raw[0] == '+' || raw[0] == '-') ? 1 : 0;
    if (pos + 1 < raw.size() && raw[pos] == '0' && (raw[pos + 1] == 'x' || raw[pos + 1] == 'X'))
      return text;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(raw.c_str(), &end);
    if (end != raw.c_str() + raw.size()) return text;
    // A rounded, nonzero subnormal is still a usable value.
    if (!std::isfinite(v) || (errno == ERANGE && v == 0.0)) return MetaKind::Invalid;
    value = v;
    return MetaKind::Number;
  }

  LF_ONCE_O bool tryLoad(const std::string& dir, std::string& err)
#if LF_BODY_O
  {
    std::ifstream idx(dir + "/model.idx");
    if (!idx) { err = "no " + dir + "/model.idx"; return false; }
    const int seg = (int)segs.size();
    auto rollback = [&](int fd, const std::string& msg) {
      if (fd >= 0) close(fd);
      for (auto it = index.begin(); it != index.end();) {
        if (it->second.seg == seg) it = index.erase(it);
        else ++it;
      }
      for (auto it = textMeta.begin(); it != textMeta.end();) {
        if (it->second == seg) it = textMeta.erase(it);
        else ++it;
      }
      err = msg;
      return false;
    };
    std::string line;
    while (std::getline(idx, line)) {
      if (line.empty()) continue;
      std::istringstream in(line); char kind = 0; std::string name;
      if (!(in >> kind >> name)) return rollback(-1, "malformed line in " + dir + "/model.idx");
      Entry e{kind, 0, 0, 0, seg};
      if (kind == 'm') {
        if (index.count(name) || textMeta.count(name)) return rollback(-1, name + " is in two model directories");
        const auto type = readMeta(in, name, e.value);
        if (type == MetaKind::Invalid)
          return rollback(-1, "malformed metadata line for " + name + " in " + dir + "/model.idx");
        if (type == MetaKind::Text) { textMeta[name] = seg; continue; }
      } else {
        if (!(in >> e.offset >> e.length))
          return rollback(-1, "malformed tensor line for " + name + " in " + dir + "/model.idx");
        if (index.count(name) || textMeta.count(name)) return rollback(-1, name + " is in two model directories");
      }
      index[name] = e;
    }
    // neither read nor mapped yet (a 1.4 GB read into a host vector was 1.7 s of every run)
    int fd = open((dir + "/model.bin").c_str(), O_RDONLY);
    if (fd < 0) return rollback(-1, "no " + dir + "/model.bin");
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) return rollback(fd, "cannot stat " + dir + "/model.bin");
    size_t bytes = (size_t)st.st_size;
    Segment sg{nullptr, bytes, nullptr};
    sg.fd = fd;
    const size_t maxWords = bytes / 4;
    std::vector<Entry*> ts;
    for (auto& [name, e] : index) if (e.seg == seg && e.kind != 'm') {
      if (e.length > maxWords || e.offset > maxWords - e.length)
        return rollback(fd, dir + "/model.bin is shorter than its index");
      if (hostOnly.count(name)) { e.devOffset = DROPPED; continue; }      // (read on the host alone: no device copy)
      ts.push_back(&e);
    }
    std::sort(ts.begin(), ts.end(), [](const Entry* a, const Entry* b) {
      return a->offset < b->offset || (a->offset == b->offset && a->length > b->length);
    });
    size_t at = 0, end = 0;          // a tensor sharing (or overlapping) the last one's range keeps its place in it
    for (Entry* e : ts) {
      if (!sg.runs.empty() && e->offset < end) {
        const Run& r = sg.runs.back();
        e->devOffset = (r.dst + (e->offset * 4 - r.src)) / 4;
        if (e->offset + e->length > end) return rollback(fd, dir + "/model.bin: overlapping tensors");
        continue;
      }
      if (at > SIZE_MAX - 3) return rollback(fd, dir + "/model.bin index overflow");
      at = (at + 3) / 4 * 4;
      if (e->length > SIZE_MAX / 4 || at > SIZE_MAX / 4 - e->length)
        return rollback(fd, dir + "/model.bin device size overflow");
      e->devOffset = at;
      sg.runs.push_back({e->offset * 4, at * 4, e->length * 4});
      at += e->length; end = e->offset + e->length;
      if (end > maxWords) return rollback(fd, dir + "/model.bin is shorter than its index");
    }
    sg.deviceBytes = at * 4;
    segs.push_back(sg);
    return true;
  }
#else
  ;
#endif
  void load(const std::string& dir) {
    std::string err;
    if (!tryLoad(dir, err)) { fprintf(stderr, "%s\n", err.c_str()); lfExit(1); }
  }
  // af3-any-model's blob in `dir` (and a companion <model>.lm.npz beside it) under `prefix/`: every record as
  // `prefix/<scope>/<name>` with its rank and dims (`#r`, `#k`).
  // With `lines` (the port's WEIGHT WALK - cpp/featurise/af3_weights.h for the AF3 lineage, af2_weights.h for
  // AlphaFold 2 - handed the blob's tensor names and shapes), the entries are the walk's instead: each `b` line a
  // slice of a blob tensor under the port's own name, each `z` zeros, `p` derived (ones, a scale folded into a
  // projection, a strided view), `c` literal values (`I` integer ones), each `m` metadata as it is.
  // residentPrefix: int8 tensors under it stay int8 on the device (residentInt8), decoded a GEMM at a time.
  using WeightLines = std::function<std::vector<std::string>(const std::map<std::string, std::vector<long long>>& shapes)>;
  LF_ONCE_O void loadBundle(const std::string& dir, const std::string& prefix, const WeightLines& lines = nullptr,
                  const std::string& residentPrefix = "")
#if LF_BODY_O
  {
    const bool map = (bool)lines;
    std::string blob = findBlob(dir);
    int seg = (int)segs.size();
    Segment sg{nullptr, 0, nullptr}; sg.bundle = true; sg.dir = dir;
    auto addMeta = [&](const std::string& name, double v) {
      if (textMeta.count(name)) { fprintf(stderr, "%s is in two model directories\n", name.c_str()); lfExit(1); }
      auto it = index.find(name);
      if (it != index.end()) {
        if (it->second.kind != 'm' || it->second.value != v) { fprintf(stderr, "%s is in two bundles, differently\n", name.c_str()); lfExit(1); }
        return;
      }
      Entry e{'m', 0, 0, v, seg}; index[name] = e;
    };
    std::map<std::string, BRec> byName;      // (walk mode) every blob tensor, by its record name
    std::map<std::string, std::vector<long long>> shapeOf;   // ...and its shape, for the walk
    size_t at = 0;
    auto bundleEntries = [&] {
      std::vector<WeightCacheRecord> cachedRecs;
      sg.files = blobShards(blob, &cachedRecs);
      if (std::string npz = findNpz(dir); !npz.empty())
        for (auto& f : npzShards(npz, &cachedRecs, (int)sg.files.size())) sg.files.push_back(std::move(f));
      return blobRecordsFromCache(sg.files, cachedRecs, map);
    };
    // Drop the raw headers before building the model index and the entries before the walk.
    for (auto& [name, b, shape] : bundleEntries()) {
      size_t n = b.elements;
      if (map) { byName[name] = b; shapeOf[name] = std::vector<long long>(shape.begin(), shape.end()); continue; }
      std::string key = prefix + "/" + name;
      if (index.count(key) || textMeta.count(key)) { fprintf(stderr, "%s is in two model directories\n", key.c_str()); lfExit(1); }
      if (!residentPrefix.empty() && b.kind == 6 && !name.compare(0, residentPrefix.size(), residentPrefix)) {
        auto align = [](size_t v) { return (v + 255) / 256 * 256; };
        Segment::Res r{b, align(sg.residentBytes), 0};
        r.scales = align(r.codes + n); sg.residentBytes = r.scales + residentScaleBytes(b);
        Entry e{'q', 0, n, 0, seg}; e.rec = (int)sg.residentRecs.size();
        index[key] = e; sg.residentRecs.push_back(r);
        addMeta(key + "#r", (double)shape.size());
        for (size_t k = 0; k < shape.size(); ++k) addMeta(key + "#" + std::to_string(k), shape[k]);
        continue;
      }
      at = (at + 3) / 4 * 4;
      Entry e{'t', 0, n, 0, seg}; e.devOffset = at; e.rec = (int)sg.recs.size(); b.dst = at; at += n;
      index[key] = e;
      sg.recs.push_back(b);
      addMeta(key + "#r", (double)shape.size());
      for (size_t k = 0; k < shape.size(); ++k) addMeta(key + "#" + std::to_string(k), shape[k]);
    }
    if (map) {
      std::vector<std::string> walked;
      try { walked = lines(shapeOf); }
      catch (const std::exception& e) { fprintf(stderr, "%s: %s\n", dir.c_str(), e.what()); lfExit(1); }
      std::string joined;
      for (auto& l : walked) joined += l + "\n";
      std::istringstream mf(joined);
      const std::string mapName = "the weight walk";
      std::string line; std::map<std::string, int> srcIndex;
      while (std::getline(mf, line)) {
        std::istringstream in(line); char kind; std::string name;
        if (!(in >> kind >> name)) { fprintf(stderr, "%s: malformed line\n", mapName.c_str()); lfExit(1); }
        if (kind == 'm') {
          double v = 0;
          const auto type = readMeta(in, name, v);
          if (type == MetaKind::Invalid) {
            fprintf(stderr, "%s: malformed metadata line for %s\n", mapName.c_str(), name.c_str()); lfExit(1);
          }
          if (type == MetaKind::Text) {
            if (index.count(name) || textMeta.count(name)) {
              fprintf(stderr, "%s is in two model directories\n", name.c_str()); lfExit(1);
            }
            textMeta[name] = seg;
          } else addMeta(name, v);
          continue;
        }
        BRec b{};
        size_t n;
        if (kind == 'b') {
          std::string source; size_t first; in >> source >> first >> n;
          auto it = byName.find(source);
          if (it == byName.end() || first + n > it->second.elements) {
            fprintf(stderr, "%s: %s does not hold [%zu, %zu) of %s (another release of the blob?)\n", mapName.c_str(),
                    dir.c_str(), first, first + n, source.c_str());
            lfExit(1);
          }
          b = it->second; b.first = first;
        } else if (kind == 'z') { in >> n; b.kind = 4; b.file = -1; }
        else if (kind == 'c') {
          in >> n; std::vector<float> v(n);
          for (size_t k = 0; k < n && in; ++k) in >> v[k];
          if (in.fail()) { fprintf(stderr, "%s: a malformed c line for %s\n", mapName.c_str(), name.c_str()); lfExit(1); }
          b.kind = 8; b.file = -1; b.byteOffset = sg.consts.size(); sg.consts.push_back(std::move(v));
        }
        else if (kind == 'I') {      // (int32 literals, kept as their bits: read through Idev, as an `i` view is)
          in >> n; std::vector<float> v(n);
          for (size_t k = 0; k < n && in; ++k) { long long x; in >> x; int32_t i = (int32_t)x; memcpy(&v[k], &i, 4); }
          if (in.fail()) { fprintf(stderr, "%s: a malformed I line for %s\n", mapName.c_str(), name.c_str()); lfExit(1); }
          b.kind = 8; b.file = -1; b.byteOffset = sg.consts.size(); sg.consts.push_back(std::move(v));
        }
        else if (kind == 'p') {
          GPart g{}; char op; in >> n >> op >> g.rank;
          g.op = op; g.nsrc = op == 'o' ? 0 : op == 'x' ? 2 : 1;
          bool okLine = (op == 'v' || op == 'x' || op == 'i' || op == 'o') && g.rank >= 1 && g.rank <= 6;
          size_t count = 1;
          for (int k = 0; okLine && k < g.rank; ++k) { in >> g.dims[k]; count *= g.dims[k]; }
          long long lo = 0, hi = 0;
          if (okLine) in >> g.dst;
          for (int k = 0; okLine && k < g.rank; ++k) { in >> g.dstStride[k]; (g.dstStride[k] < 0 ? lo : hi) += g.dstStride[k] * (long long)(g.dims[k] - 1); }
          okLine = okLine && (long long)g.dst + lo >= 0 && (long long)g.dst + hi < (long long)n && count > 0;
          for (int q = 0; okLine && q < g.nsrc; ++q) {
            std::string source; in >> source >> g.srcOff[q];
            auto it = byName.find(source);
            long long slo = 0, shi = 0;
            for (int k = 0; k < g.rank; ++k) { in >> g.srcStride[q][k]; (g.srcStride[q][k] < 0 ? slo : shi) += g.srcStride[q][k] * (long long)(g.dims[k] - 1); }
            if (it == byName.end() || (long long)g.srcOff[q] + slo < 0 || (long long)g.srcOff[q] + shi >= (long long)it->second.elements) {
              fprintf(stderr, "%s: %s does not hold that view of %s (another release of the blob?)\n", mapName.c_str(), dir.c_str(), source.c_str());
              lfExit(1);
            }
            if (!srcIndex.count(source)) {
              BRec r = it->second; sg.scratchElems = (sg.scratchElems + 3) / 4 * 4; r.dst = sg.scratchElems; sg.scratchElems += r.elements;
              srcIndex[source] = (int)sg.srcRecs.size();
              sg.srcRecs.push_back(r);
            }
            g.src[q] = srcIndex[source];
          }
          if (!okLine || in.fail()) { fprintf(stderr, "%s: a malformed p line for %s\n", mapName.c_str(), name.c_str()); lfExit(1); }
          auto it = index.find(name);
          if (it != index.end()) {
            if (it->second.seg != seg || it->second.rec < 0 || sg.recs[it->second.rec].kind != 5 || it->second.length != n) {
              fprintf(stderr, "%s: %s is a p tensor and something else\n", mapName.c_str(), name.c_str()); lfExit(1);
            }
            g.rec = it->second.rec; sg.parts.push_back(g); continue;
          }
          b.kind = 5; b.file = -1; g.rec = (int)sg.recs.size(); sg.parts.push_back(g);
        }
        else { fprintf(stderr, "%s: a line of kind %c\n", mapName.c_str(), kind); lfExit(1); }
        if (index.count(name) || textMeta.count(name)) { fprintf(stderr, "%s is in two model directories\n", name.c_str()); lfExit(1); }
        b.elements = n;
        at = (at + 3) / 4 * 4;
        Entry e{'t', 0, n, 0, seg}; e.devOffset = at; e.rec = (int)sg.recs.size(); b.dst = at; at += n;
        index[name] = e;
        sg.recs.push_back(b);
      }
    }
    sg.deviceBytes = at * 4;
    for (auto& f : sg.files) { struct stat st; if (stat(shardPath(sg, f).c_str(), &st)) { fprintf(stderr, "no %s\n", shardPath(sg, f).c_str()); lfExit(1); } sg.bytes += (size_t)st.st_size; }
    segs.push_back(sg);
  }
#else
  ;
#endif
  // a shard's path: absolute (a blob's shards, in its .raw directory), else relative to the segment's directory
  static std::string shardPath(const Segment& s, const std::string& f) { return f[0] == '/' ? f : s.dir + "/" + f; }
  static std::vector<unsigned char> readFile(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
    struct stat sb; fstat(fd, &sb);
    std::vector<unsigned char> v((size_t)sb.st_size + 2, 0);     // (+2: a packed code's second byte past the last group)
    for (size_t got = 0; got < (size_t)sb.st_size;) {
      ssize_t r = read(fd, v.data() + got, (size_t)sb.st_size - got);
      if (r <= 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
      got += (size_t)r;
    }
    close(fd);
    return v;
  }
  // a bundle onto the device: each shard's bytes up as they are (read into pinned memory, two buffers so
  // one shard is read while the last is copied and decoded), decoded there into the float32 copy
  LF_ONCE_O static bool bundleUp(Segment& s)
#if LF_BODY_O
  {
    size_t most = 0;
    std::vector<size_t> sizes;
    for (const auto& f : s.files) {
      struct stat sb;
      if (stat(shardPath(s, f).c_str(), &sb) != 0) return false;
      if (sb.st_size < 0 || (std::uintmax_t)sb.st_size > SIZE_MAX - 2) { errno = EFBIG; return false; }
      sizes.push_back((size_t)sb.st_size + 2);
      most = std::max(most, sizes.back());
    }
    // each shard read through a small ring of pinned pieces, kept for the process, into its device buffer:
    // pinning costs ~0.8 ms a MB here, so the two shard-sized pinned buffers this used were 0.4 s to allocate
    // and 0.16 to free for 256 MB shards - more than the whole read (AF3's cold start 1.7 -> 1.25 s, Chai-1's
    // 2.8 -> 1.8) - and 16 MB of pieces cost ~13 ms once
    constexpr size_t PIECE = (size_t)4 << 20; constexpr int NP = 4;
    static LF_TLS unsigned char* ring[NP]; static LF_TLS cudaEvent_t freed[NP];
    static LF_TLS std::mutex ringMu; std::lock_guard<std::mutex> ringHeld(ringMu);   // (uploadAsync: a thread a segment)
    if (!ring[0]) {
      std::lock_guard<std::recursive_mutex> lock(CAPTURE_MU);
      for (int b = 0; b < NP; ++b) {
        if (cudaHostAlloc(&ring[b], PIECE, cudaHostAllocDefault) == cudaSuccess &&
            cudaEventCreateWithFlags(&freed[b], cudaEventDisableTiming) == cudaSuccess) continue;
        // ring[0] means all four host buffers and their events are usable.
        for (int j = 0; j <= b; ++j) {
          if (freed[j]) cudaEventDestroy(freed[j]);
          if (ring[j]) lfFreeHost(ring[j]);
          freed[j] = nullptr; ring[j] = nullptr;
        }
        return false;
      }
    }
    // Keep the host tables and the ring lock through the last copy, including on a short read.
    std::vector<std::vector<BDecode>> tables(2), scratchTables(2);
    std::vector<GPartD> pd;
    unsigned char* raw[2]{}; BDecode* dt[2]{}; cudaEvent_t done[2]{};
    float* scratch = nullptr; BDecode* sdt[2]{}; GPartD* pt = nullptr;
    const bool needResident = s.residentBytes && !s.resident;   // uploadAsync may already own it
    bool ok = false;
    cudaStream_t st;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
    auto cleanup = [&] {
      int saved = errno;
      if (!ok) {
        cudaStreamSynchronize(st);
        if (needResident && s.resident) { lfFree(s.resident); s.resident = nullptr; }
      }
      if (pt) lfFree(pt);
      if (scratch) lfFree(scratch);
      for (int k = 0; k < 2; ++k) {
        if (sdt[k]) lfFree(sdt[k]);
        if (raw[k]) lfFree(raw[k]);
        if (dt[k]) lfFree(dt[k]);
        if (done[k]) cudaEventDestroy(done[k]);
      }
      cudaStreamDestroy(st);
      errno = saved;
    };
    struct Guard { decltype(cleanup)& release; ~Guard() { release(); } } guard{cleanup};
    constexpr size_t BDECODE_CHUNK = 65536;
    size_t maxRecs = 0, maxSrcRecs = 0;
    for (const BRec& b : s.recs) maxRecs += std::max<size_t>(1, (b.elements + BDECODE_CHUNK - 1) / BDECODE_CHUNK);
    for (const BRec& b : s.srcRecs) maxSrcRecs += std::max<size_t>(1, (b.elements + BDECODE_CHUNK - 1) / BDECODE_CHUNK);
    for (int k = 0; k < 2; ++k)
      if (devMalloc(&raw[k], most) != cudaSuccess ||
          devMalloc(&dt[k], std::max<size_t>(maxRecs, 1) * sizeof(BDecode)) != cudaSuccess || cudaEventCreateWithFlags(&done[k], cudaEventDisableTiming) != cudaSuccess)
        return false;
    size_t piece = 0;                                        // pieces issued, over every shard
    if (needResident && devMalloc(&s.resident, s.residentBytes) != cudaSuccess) return false;
    if (s.scratchElems && devMalloc(&scratch, s.scratchElems * 4) != cudaSuccess) return false;
    for (int k = 0; k < 2 && !s.srcRecs.empty(); ++k) if (devMalloc(&sdt[k], std::max<size_t>(maxSrcRecs, 1) * sizeof(BDecode)) != cudaSuccess) return false;
    for (size_t fi = 0; fi < s.files.size(); ++fi) {
      int k = (int)(fi & 1);
      if (fi >= 2 && cudaEventSynchronize(done[k]) != cudaSuccess) return false;     // buffer k free again
      int fd = open(shardPath(s, s.files[fi]).c_str(), O_RDONLY);
      if (fd < 0) return false;
      size_t n = sizes[fi] - 2;
      for (size_t off = 0; off < n; off += PIECE, ++piece) {
        int b = (int)(piece % NP);
        if (piece >= NP && cudaEventSynchronize(freed[b]) != cudaSuccess) { close(fd); return false; }
        size_t len = std::min(PIECE, n - off), got = 0;
        while (got < len) {
          ssize_t r = read(fd, ring[b] + got, len - got);
          if (r < 0 && errno == EINTR) continue;
          if (r <= 0) { int e = r ? errno : EIO; close(fd); errno = e; return false; }
          got += (size_t)r;
        }
        if (cudaMemcpyAsync(raw[k] + off, ring[b], len, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaEventRecord(freed[b], st) != cudaSuccess) { close(fd); return false; }
      }
      close(fd);
      if (cudaMemsetAsync(raw[k] + n, 0, 2, st) != cudaSuccess) return false;   // (a packed code's second byte past the last group)
      for (const auto& r : s.residentRecs)    // the resident tensors' codes and scales, as they are
        if (r.b.file == (int)fi &&
            (cudaMemcpyAsync(s.resident + r.codes, raw[k] + r.b.byteOffset, r.b.elements, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
             cudaMemcpyAsync(s.resident + r.scales, raw[k] + r.b.scaleOffset, residentScaleBytes(r.b),
                             cudaMemcpyDeviceToDevice, st) != cudaSuccess)) return false;
      auto& table = tables[k]; table.clear();
      for (const BRec& b : s.recs)
        if (b.file == (int)fi || (b.kind == 4 && fi == 0))
          for (size_t off = 0; off < b.elements || (off == 0 && b.elements == 0); off += BDECODE_CHUNK) {
            size_t cnt = std::min<size_t>(BDECODE_CHUNK, b.elements - off);
            table.push_back({b.byteOffset, b.dst + off, cnt, b.scaleOffset, b.first + off, b.rows, b.kind, b.block, b.rowBlocks});
            if (b.elements == 0) break;
          }
      if (!table.empty()) {
        if (cudaMemcpyAsync(dt[k], table.data(), table.size() * sizeof(BDecode), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        for (size_t t0 = 0; t0 < table.size(); t0 += 65535)
          bundleDecodeK<<<dim3(16, (unsigned)std::min<size_t>(65535, table.size() - t0)), 256, 0, st>>>(raw[k], dt[k] + t0, s.device);
      }
      auto& stable = scratchTables[k]; stable.clear();     // (the sources of gathered tensors, whole, into scratch)
      for (const BRec& b : s.srcRecs)
        if (b.file == (int)fi)
          for (size_t off = 0; off < b.elements || (off == 0 && b.elements == 0); off += BDECODE_CHUNK) {
            size_t cnt = std::min<size_t>(BDECODE_CHUNK, b.elements - off);
            stable.push_back({b.byteOffset, b.dst + off, cnt, b.scaleOffset, b.first + off, b.rows, b.kind, b.block, b.rowBlocks});
            if (b.elements == 0) break;
          }
      if (!stable.empty()) {
        if (cudaMemcpyAsync(sdt[k], stable.data(), stable.size() * sizeof(BDecode), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        for (size_t t0 = 0; t0 < stable.size(); t0 += 65535)
          bundleDecodeK<<<dim3(16, (unsigned)std::min<size_t>(65535, stable.size() - t0)), 256, 0, st>>>(raw[k], sdt[k] + t0, scratch);
      }
      if (cudaEventRecord(done[k], st) != cudaSuccess) return false;
    }
    if (!s.parts.empty()) {
      for (const BRec& b : s.recs) if (b.kind == 5 && cudaMemsetAsync(s.device + b.dst, 0, b.elements * 4, st) != cudaSuccess) return false;
      constexpr size_t GATHER_CHUNK = 4096;
      for (const GPart& g : s.parts) {
        GPartD d{}; d.n = 1; d.rank = g.rank; d.op = g.op; d.dst = s.recs[g.rec].dst + g.dst;
        for (int k = 0; k < g.rank; ++k) { d.dims[k] = g.dims[k]; d.n *= g.dims[k]; d.ds[k] = g.dstStride[k]; }
        for (int q = 0; q < g.nsrc; ++q) {
          d.off[q] = s.srcRecs[g.src[q]].dst + g.srcOff[q];
          for (int k = 0; k < g.rank; ++k) d.ss[q][k] = g.srcStride[q][k];
        }
        for (unsigned long long off = 0; off < d.n; off += GATHER_CHUNK) {
          GPartD dc = d; dc.o0 = off; dc.n = std::min<unsigned long long>(GATHER_CHUNK, d.n - off);
          pd.push_back(dc);
        }
      }
      if (devMalloc(&pt, pd.size() * sizeof(GPartD)) != cudaSuccess ||
          cudaMemcpyAsync(pt, pd.data(), pd.size() * sizeof(GPartD), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
      for (size_t t0 = 0; t0 < pd.size(); t0 += 65535)
        bundleGatherK<<<dim3(1, (unsigned)std::min<size_t>(65535, pd.size() - t0)), 256, 0, st>>>(scratch, pt + t0, s.device);
    }
    for (const BRec& b : s.recs)            // a map's literal tensors, as they are
      if (b.kind == 8 && cudaMemcpyAsync(s.device + b.dst, s.consts[b.byteOffset].data(), b.elements * 4,
                                         cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    ok = cudaStreamSynchronize(st) == cudaSuccess && cudaGetLastError() == cudaSuccess;
    return ok;
  }
#else
  ;
#endif
  // a bundle tensor the host reads (a few small ones: ESM-C's mix weights), decoded as the device does
  LF_ONCE_O const float* hostTensor(const Segment& s, int rec) const
#if LF_BODY_O
  {
    Segment& m = const_cast<Segment&>(s);
    auto it = m.hostCopies.find(rec);
    if (it != m.hostCopies.end()) return it->second.data();
    const BRec& b = s.recs[rec];
    if (b.kind == 5) {
      std::vector<float> out(b.elements, 0.f);
      std::map<int, std::vector<float>> src;
      for (const GPart& g : s.parts) {
        if (g.rec != rec) continue;
        for (int q = 0; q < g.nsrc; ++q) if (!src.count(g.src[q])) src[g.src[q]] = decodeHost(s, s.srcRecs[g.src[q]]);
        size_t total = 1; for (int k = 0; k < g.rank; ++k) total *= g.dims[k];
        for (size_t o = 0; o < total; ++o) {
          size_t r = o; long long d = (long long)g.dst, a = (long long)g.srcOff[0], c = (long long)g.srcOff[1];
          for (int k = g.rank - 1; k >= 0; --k) {
            long long i = (long long)(r % g.dims[k]); r /= g.dims[k];
            d += i * g.dstStride[k]; a += i * g.srcStride[0][k]; c += i * g.srcStride[1][k];
          }
          float v;
          if (g.op == 'o') v = 1.f;
          else if (g.op == 'x') v = src[g.src[0]][a] * src[g.src[1]][c];
          else if (g.op == 'i') { int iv = (int)src[g.src[0]][a]; memcpy(&v, &iv, 4); }
          else v = src[g.src[0]][a];
          out[d] = v;
        }
      }
      return (m.hostCopies[rec] = std::move(out)).data();
    }
    return (m.hostCopies[rec] = decodeHost(s, s.recs[rec])).data();
  }
#else
  ;
#endif
  LF_ONCE_O static std::vector<float> decodeHost(const Segment& s, const BRec& b)
#if LF_BODY_O
  {
    std::vector<float> out(b.elements, 0.f);
    if (b.kind == 4) return out;
    if (b.kind == 8) return s.consts[b.byteOffset];
    if (b.kind == 0 || b.kind == 1) {
      size_t es = b.kind == 0 ? 4 : 2, nb = b.elements * es, off = b.byteOffset + b.first * es;
      std::string path = shardPath(s, s.files[b.file]);
      int fd = open(path.c_str(), O_RDONLY);
      if (fd < 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
      std::vector<unsigned char> raw(nb);
      for (size_t got = 0; got < nb;) {
        ssize_t r = pread(fd, raw.data() + got, nb - got, (off_t)(off + got));
        if (r <= 0) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
        got += (size_t)r;
      }
      close(fd);
      if (b.kind == 0) memcpy(out.data(), raw.data(), nb);
      else for (size_t o = 0; o < b.elements; ++o) out[o] = hostHalf(&raw[2 * o]);
      return out;
    }
    std::vector<unsigned char> raw = readFile(shardPath(s, s.files[b.file]));
    for (size_t o = 0; o < b.elements; ++o) {
      size_t i = b.first + o;
      if (b.kind == 0) memcpy(&out[o], &raw[b.byteOffset + 4 * i], 4);
      else if (b.kind == 1) out[o] = hostHalf(&raw[b.byteOffset + 2 * i]);
      else if (b.kind == 6) {
        size_t row = i / b.block, col = i % b.block, g = (b.rows + b.rowBlocks - 1) / b.rowBlocks;
        float sc; memcpy(&sc, &raw[b.scaleOffset + 4 * ((row / g) * b.block + col)], 4);
        volatile float p = (float)(signed char)raw[b.byteOffset + i] * sc;
        out[o] = p;
      } else {                       // 7: bfloat16
        unsigned int h = (unsigned int)(raw[b.byteOffset + 2 * i] | (raw[b.byteOffset + 2 * i + 1] << 8)) << 16;
        memcpy(&out[o], &h, 4);
      }
    }
    return out;
  }
#else
  ;
#endif
  // drop a directory's entries, its mapping and its device copy (one input of a batch, done);
  // returns the names it held so the caches keyed on them can be cleared too
  std::vector<std::string> unload(int seg) {
    std::vector<std::string> names;
    if (seg < 0) return names;
    for (size_t si = (size_t)seg; si < segs.size(); ++si) if (!segs[si].residentRecs.empty()) {
      waitUploads();
      for (auto& f : residentForgetHooks) f();
      break;
    }
    for (auto it = index.begin(); it != index.end();) {
      if (it->second.seg >= seg) { names.push_back(it->first); it = index.erase(it); }
      else ++it;
    }
    for (auto it = textMeta.begin(); it != textMeta.end();) {
      if (it->second >= seg) it = textMeta.erase(it);
      else ++it;
    }
    for (size_t si = (size_t)seg; si < segs.size(); ++si) {
      Segment& s = segs[si];
      if (s.device) { CK(lfDeviceSynchronize()); CK(lfFree(s.device)); s.device = nullptr; ++MEM_GEN; }
      if (s.resident) { CK(lfDeviceSynchronize()); CK(lfFree(s.resident)); s.resident = nullptr; ++MEM_GEN; }
      for (auto& [g, h] : s.halfMirrors) if (h) {
        CK(lfFree(h)); h = nullptr; ++MEM_GEN;
      }
      s.halfMirrors.clear();
      if (s.data) { munmap((void*)s.data, std::max<size_t>(s.bytes, 1)); s.data = nullptr; }
      if (s.fd >= 0) { close(s.fd); s.fd = -1; }
    }
    if ((size_t)seg < segs.size()) segs.resize((size_t)seg);
    return names;
  }
  // the whole directory's device copy now (af3 --wait-input does this while the input is exported)
  void upload(int seg) {
    for (auto& [name, e] : index) if (e.seg == seg && e.kind == 't') { dev(name); return; }
  }
  // ...or in the background: the device copy is allocated at once and filled by a thread, so kernels
  // can be launched against it meanwhile - a warm-up, whose answers are garbage until waitUploads()
  // (and whose derived weights must then be forgotten: forgetDerivedWeights())
  std::map<int, std::thread> pending;
  void uploadAsync(int seg) {
    Segment& s = segs[seg];
    if (s.device || pending.count(seg)) return;
    if (devMalloc(&s.device, std::max<size_t>(s.deviceBytes, 4)) != cudaSuccess) {
      fprintf(stderr, "cannot put a model.bin (%zu bytes) on the device: %s (errno %s)\n", s.bytes, cudaGetErrorString(cudaGetLastError()), strerror(errno)); lfExit(1);
    }
    // ...and its resident codes HERE, on this thread, not in the upload's: a warm-up running meanwhile must neither see
    // them as parked (it would unpark them - a second allocation racing the upload's) nor measure free memory without
    // them (shortPair's room is measured once, and was 6.4 GB too high under ESM-C 6B's tower)
    if (s.residentBytes && !s.resident && devMalloc(&s.resident, s.residentBytes) != cudaSuccess) {
      fprintf(stderr, "cannot put a model.bin's resident weights (%zu bytes) on the device\n", s.residentBytes); lfExit(1);
    }
    // (on this thread's device: a new thread's current device is device 0, so on a rank of several GPUs the decode
    // kernels ran on GPU 0 against another GPU's buffers - an illegal access on 4 and 8 real A100s, hidden on 2, where
    // the IPC mapping had enabled peer access between 0 and 1)
    int device = 0; CK(cudaGetDevice(&device));
    pending[seg] = std::thread([&s, device] {
      CK(cudaSetDevice(device));
      if (!copyUp(s)) { fprintf(stderr, "cannot put a model.bin (%zu bytes) on the device: %s (errno %s)\n", s.bytes, cudaGetErrorString(cudaGetLastError()), strerror(errno)); lfExit(1); }
    });
  }
  void waitUploads() { for (auto& [seg, th] : pending) th.join(); pending.clear(); }
  // the device copy rebuilt without the entries `drop` names - read from their f16 mirror from now on
  // (build it first); dev() of a dropped entry is an error. The caller forgets any pointer it cached.
  static constexpr size_t DROPPED = ~(size_t)0;
  size_t compact(int seg, const std::function<bool(const std::string&)>& drop, bool optional = false) {
    Segment& s = segs[seg];
    if (!s.device) { fprintf(stderr, "compact: the file is not on the device\n"); lfExit(1); }
    std::vector<std::pair<Entry*, std::string>> keep;
    for (auto& [name, e] : index) if (e.seg == seg && e.kind == 't' && e.devOffset != DROPPED) keep.push_back({&e, name});
    std::sort(keep.begin(), keep.end(), [](auto& a, auto& b) { return a.first->devOffset < b.first->devOffset; });
    size_t at = 0; std::vector<std::pair<Entry*, size_t>> moves; std::vector<Entry*> dropped;
    for (auto& [e, name] : keep) {
      if (drop(name)) { dropped.push_back(e); continue; }
      at = (at + 3) / 4 * 4;
      moves.emplace_back(e, at); at += e->length;
    }
    // The original and replacement overlap at startup. Keep the old layout
    // usable until the replacement is allocated and its copies have finished.
    if (optional && at >= s.deviceBytes / 4) return 0;
    float* fresh = nullptr;
    const cudaError_t status = devMalloc(&fresh, std::max<size_t>(at, 1) * 4);
    if (optional && status == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      if (proc().mem) fprintf(stderr, "  compact weights: no room for the replacement, keeping the original segment\n");
      return 0;
    }
    CK(status);
    for (auto [e, dest] : moves)
      CK(cudaMemcpyAsync(fresh + dest, s.device + e->devOffset, e->length * 4, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    CK(lfFree(s.device)); ++MEM_GEN;
    size_t freed = s.deviceBytes - at * 4;
    s.device = fresh; s.deviceBytes = at * 4;
    for (auto [e, dest] : moves) e->devOffset = dest;
    for (Entry* e : dropped) e->devOffset = DROPPED;
    if (!dropped.empty()) s.compacted = true;
    return freed;
  }
  // a file's bytes onto the device: from the mapping through small pinned buffers, three threads
  // copying each 8 MB piece while the last one's DMA runs - 77 against 170 ms for the 1.47 GB of
  // weights from pageable memory (the pinning costs 19 of it, a larger piece costs more)
  static const float* mapped(Segment& s) {
    if (!s.data) {
      void* p = mmap(nullptr, std::max<size_t>(s.bytes, 1), PROT_READ, MAP_PRIVATE, s.fd, 0);
      if (p == MAP_FAILED) { fprintf(stderr, "cannot map a model.bin (%zu bytes)\n", s.bytes); lfExit(1); }
      s.data = (const float*)p;
    }
    return s.data;
  }
  LF_ONCE_O static bool copyUp(Segment& s)
#if LF_BODY_O
  {
    if (s.bundle) return bundleUp(s);
    if (s.bytes < ((size_t)64 << 20)) {
      mapped(s);
      for (const Run& r : s.runs)
        if (cudaMemcpy((char*)s.device + r.dst, (const char*)s.data + r.src, r.bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
      return true;
    }
    const size_t CH = (size_t)8 << 20; const int NB = 3, THREADS = 3;
    struct CopyUpGuard {
      char* stage[NB] = {};
      cudaEvent_t ev[NB] = {};
      cudaStream_t st = nullptr;
      bool synced = false;
      ~CopyUpGuard() noexcept {
        if (st && !synced) (void)cudaStreamSynchronize(st);
        for (int b = 0; b < NB; ++b) {
          if (stage[b]) (void)lfFreeHost(stage[b]);
          if (ev[b]) (void)cudaEventDestroy(ev[b]);
        }
        if (st) (void)cudaStreamDestroy(st);
      }
    } g;
    char** stage = g.stage; cudaEvent_t* ev = g.ev;
    if (cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking) != cudaSuccess) return false;
    cudaStream_t st = g.st;
    for (int b = 0; b < NB; ++b)
      if (cudaHostAlloc(&stage[b], CH, cudaHostAllocDefault) != cudaSuccess ||
          cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming) != cudaSuccess) return false;
    const char* src = (const char*)s.data; char* dst = (char*)s.device;     // (src: only if already mapped)
    // (the readers take the file's number, not the segment: a [=] of a reference copies all it refers to, its runs too, for
    // every piece - while another thread may be adding to it)
    const int fd = s.fd; std::atomic<bool> readOk{true};
    size_t run = 0;
    for (size_t off = 0, i = 0; off < s.bytes; off += CH, ++i) {
      int b = (int)(i % NB);
      if (i >= (size_t)NB && cudaEventSynchronize(ev[b]) != cudaSuccess) return false;
      size_t n = std::min(CH, s.bytes - off), per = (n + THREADS - 1) / THREADS;
      auto readPart = [src, fd, base = stage[b], off, per, n, &readOk](int t) noexcept {
        const size_t lo = t * per;
        if (lo >= n) return;
        const size_t len = std::min(per, n - lo);
        if (src) { memcpy(base + lo, src + off + lo, len); return; }
        for (size_t got = 0; got < len;) {
          ssize_t r = pread(fd, base + lo + got, len - got, (off_t)(off + lo + got));
          if (r < 0 && errno == EINTR) continue;
          if (r <= 0) { readOk = false; return; }
          got += (size_t)r;
        }
      };
      // The caller fills part 0 and any part whose reader could not start.
      std::thread readers[THREADS - 1];
      int next = 1;
      for (; next < THREADS && next * per < n; ++next) {
        try { readers[next - 1] = std::thread(readPart, next); }
        catch (...) { break; }
      }
      readPart(0);
      for (; next < THREADS; ++next) readPart(next);
      for (auto& th : readers) if (th.joinable()) th.join();
      if (!readOk) return false;
      // every run's part inside this piece, to where it lands
      while (run < s.runs.size() && s.runs[run].src + s.runs[run].bytes <= off) ++run;
      for (size_t k = run; k < s.runs.size() && s.runs[k].src < off + n; ++k) {
        const Run& r = s.runs[k];
        size_t lo = std::max(r.src, off), hi = std::min(r.src + r.bytes, off + n);
        if (cudaMemcpyAsync(dst + r.dst + (lo - r.src), stage[b] + (lo - off), hi - lo, cudaMemcpyHostToDevice, st) != cudaSuccess)
          return false;
      }
      if (cudaEventRecord(ev[b], st) != cudaSuccess) return false;
    }
    bool ok = cudaStreamSynchronize(st) == cudaSuccess;
    g.synced = true;
    return ok;
  }
#else
  ;
#endif
  // the device copy of an entry: one allocation and one copy per file
  const float* dev(const std::string& k) {
    const Entry& e = at(k);
    Segment& s = segs[e.seg];
    if (!s.device) {
      if (devMalloc(&s.device, std::max<size_t>(s.deviceBytes, 4)) != cudaSuccess || !copyUp(s)) {
        fprintf(stderr, "cannot put a model.bin (%zu bytes) on the device: %s (errno %s)\n", s.bytes, cudaGetErrorString(cudaGetLastError()), strerror(errno)); lfExit(1);
      }
    }
    if (e.devOffset == DROPPED) { fprintf(stderr, "%s: its f32 device copy was dropped (read its f16 mirror)\n", k.c_str()); lfExit(1); }
    if (e.kind == 'q') { fprintf(stderr, "%s is resident int8: read it with residentInt8\n", k.c_str()); lfExit(1); }
    return s.device + e.devOffset;
  }
  // The resident codes off the device and back: a fold short of room parks a tower it has finished with (ESM-C 6B's
  // 6.4 GB, idle once the language model has run), and the next fold reads it back from its shards - the
  // same codes and scales bundleUp copied
  size_t parkResident() {
    for (const auto& s : segs) if (s.resident) {
      waitUploads();
      for (auto& f : residentForgetHooks) f();
      break;
    }
    size_t freed = 0;
    for (auto& s : segs) if (s.resident) { CK(lfFree(s.resident)); s.resident = nullptr; freed += s.residentBytes; ++MEM_GEN; }
    return freed;
  }
  bool residentParked() const { for (auto& s : segs) if (s.residentBytes && !s.resident) return true; return false; }
// Opt-in Chai-1 ESM2 3B resident int8 parking (adapts #523's pinned-ring unpark for segment-scoped recovery).
// Default OFF (--define=LF_PARK_ESM2=1 enables fit-only parking when live-ESM2 fit checks fail).
#ifndef LF_PARK_ESM2
#define LF_PARK_ESM2 0
#endif
#if LF_PARK_ESM2 < 0 || LF_PARK_ESM2 > 2
#error "LF_PARK_ESM2 must be 0 (off), 1 (fit-only), or 2 (proactive lever-flip)"
#endif
#if LF_PARK_ESM2
  size_t residentLiveBytes(int seg) const {
    return seg >= 0 && (size_t)seg < segs.size() && segs[seg].resident ? segs[seg].residentBytes : 0;
  }
  size_t residentParkedBytes(int seg) const {
    return seg >= 0 && (size_t)seg < segs.size() && segs[seg].residentBytes && !segs[seg].resident ? segs[seg].residentBytes : 0;
  }
  bool residentParked(int seg) const { return residentParkedBytes(seg) > 0; }
  size_t parkResidentSeg(int seg) {
    if (seg < 0 || (size_t)seg >= segs.size() || !segs[seg].resident) return 0;
    waitUploads();
    CK(cudaStreamSynchronize(STREAM));
    for (auto& f : residentForgetHooks) f();
    Segment& s = segs[seg];
    CK(lfFree(s.resident)); s.resident = nullptr; ++MEM_GEN;
    return s.residentBytes;
  }
  static bool isRecoverableCudaErr(cudaError_t ce) {
    return ce == cudaErrorMemoryAllocation || ce == cudaErrorInvalidValue ||
           ce == cudaErrorHostMemoryAlreadyRegistered || ce == cudaErrorHostMemoryNotRegistered;
  }
  bool unparkResidentSeg(int seg, std::string& err) {
    if (seg < 0 || (size_t)seg >= segs.size()) return true;
    Segment& s = segs[seg];
    if (!s.residentBytes || s.resident) return true;
    unsigned char* dst = nullptr;
    cudaError_t ce = devMalloc(&dst, s.residentBytes);
    if (ce != cudaSuccess) {
      err = std::string("devMalloc failed: ") + cudaGetErrorString(ce);
      if (isRecoverableCudaErr(ce)) cudaGetLastError();
      return false;
    }
    size_t most = 0;
    for (const auto& r : s.residentRecs) most = std::max(most, r.b.elements + residentScaleBytes(r.b));
    if (most == 0) { s.resident = dst; ++MEM_GEN; return true; }
    constexpr int NP = 4;
    const size_t piece = std::min<size_t>(4 << 20, (most + NP - 1) / NP);
    unsigned char* pin = nullptr;
    cudaEvent_t freed[NP]{};
    int fd = -1;
    bool ok = false;
    cudaError_t failCe = cudaSuccess;
    auto cleanup = [&] {
      if (fd >= 0) close(fd);
      (void)cudaStreamSynchronize(STREAM);
      for (auto ev : freed) if (ev) (void)cudaEventDestroy(ev);
      if (pin) (void)lfFreeHost(pin);
      if (!ok && dst) { (void)lfFree(dst); ++MEM_GEN; }
      if (!ok && failCe != cudaSuccess && isRecoverableCudaErr(failCe)) cudaGetLastError();
    };
    struct Guard { decltype(cleanup)& fn; ~Guard() { fn(); } } guard{cleanup};
    ce = lfHostAlloc((void**)&pin, NP * piece, cudaHostAllocDefault);
    if (ce != cudaSuccess) {
      failCe = ce;
      err = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(ce);
      return false;
    }
    for (auto& ev : freed) {
      ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
      if (ce != cudaSuccess) {
        failCe = ce;
        err = std::string("cudaEventCreateWithFlags failed: ") + cudaGetErrorString(ce);
        return false;
      }
    }
    int file = -1;
    size_t i = 0;
    auto upload = [&](size_t dstOff, size_t at, size_t n) -> bool {
      for (size_t off = 0; off < n; off += piece, ++i) {
        int b = (int)(i % NP);
        if (i >= NP) {
          ce = cudaEventSynchronize(freed[b]);
          if (ce != cudaSuccess) { failCe = ce; err = std::string("cudaEventSynchronize failed: ") + cudaGetErrorString(ce); return false; }
        }
        unsigned char* buf = pin + b * piece;
        size_t len = std::min(piece, n - off);
        for (size_t got = 0; got < len;) {
          ssize_t k = pread(fd, buf + got, len - got, (off_t)(at + off + got));
          if (k < 0 && errno == EINTR) continue;
          if (k <= 0) { err = "cannot read " + s.files[file]; return false; }
          got += (size_t)k;
        }
        ce = cudaMemcpyAsync(dst + dstOff + off, buf, len, cudaMemcpyHostToDevice, STREAM);
        if (ce != cudaSuccess) { failCe = ce; err = std::string("cudaMemcpyAsync failed: ") + cudaGetErrorString(ce); return false; }
        ce = cudaEventRecord(freed[b], STREAM);
        if (ce != cudaSuccess) { failCe = ce; err = std::string("cudaEventRecord failed: ") + cudaGetErrorString(ce); return false; }
      }
      return true;
    };
    for (const auto& r : s.residentRecs) {
      if (r.b.file != file) {
        if (fd >= 0) { close(fd); fd = -1; }
        file = r.b.file;
        auto path = shardPath(s, s.files[file]);
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + path + ": " + strerror(errno); return false; }
      }
      if (!upload(r.codes, r.b.byteOffset, r.b.elements)) return false;
      if (!upload(r.scales, r.b.scaleOffset, residentScaleBytes(r.b))) return false;
    }
    ce = cudaStreamSynchronize(STREAM);
    if (ce != cudaSuccess) { failCe = ce; err = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce); return false; }
    // Publish s.resident only after all transfers and synchronization succeed.
    s.resident = dst;
    ++MEM_GEN;
    ok = true;
    return true;
  }
#endif
  void unparkResident() {
    for (auto& s : segs) {
      if (!s.residentBytes || s.resident) continue;
      CK(devMalloc(&s.resident, s.residentBytes));
      size_t most = 0;
      for (const auto& r : s.residentRecs) most = std::max(most, r.b.elements + residentScaleBytes(r.b));
      // Overlap shard reads with the previous copies, as in bundleUp. Keep the old pin budget for small towers.
      constexpr int NP = 4;
      const size_t piece = std::min<size_t>(4 << 20, (most + NP - 1) / NP);
      unsigned char* pin; CK(cudaHostAlloc(&pin, NP * piece, cudaHostAllocDefault));
      cudaEvent_t freed[NP];
      for (auto& ev : freed) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
      int file = -1, fd = -1;
      size_t i = 0;
      auto upload = [&](size_t dst, size_t at, size_t n) {
        for (size_t off = 0; off < n; off += piece, ++i) {
          int b = (int)(i % NP);
          if (i >= NP) CK(cudaEventSynchronize(freed[b]));
          unsigned char* buf = pin + b * piece;
          size_t len = std::min(piece, n - off);
          for (size_t got = 0; got < len;) {
            ssize_t k = pread(fd, buf + got, len - got, (off_t)(at + off + got));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) { fprintf(stderr, "cannot read %s\n", s.files[file].c_str()); lfExit(1); }
            got += (size_t)k;
          }
          CK(cudaMemcpyAsync(s.resident + dst + off, buf, len, cudaMemcpyHostToDevice, STREAM));
          CK(cudaEventRecord(freed[b], STREAM));
        }
      };
      for (const auto& r : s.residentRecs) {
        if (r.b.file != file) {
          if (fd >= 0) close(fd);
          file = r.b.file;
          auto path = shardPath(s, s.files[file]);
          fd = open(path.c_str(), O_RDONLY);
          if (fd < 0) { fprintf(stderr, "cannot open %s: %s\n", path.c_str(), strerror(errno)); lfExit(1); }
        }
        upload(r.codes, r.b.byteOffset, r.b.elements);
        upload(r.scales, r.b.scaleOffset, residentScaleBytes(r.b));
      }
      if (fd >= 0) close(fd);
      CK(cudaStreamSynchronize(STREAM));
      for (auto ev : freed) CK(cudaEventDestroy(ev));
      CK(lfFreeHost(pin));
    }
  }
  bool isResident(const std::string& k) const { auto it = index.find(k); return it != index.end() && it->second.kind == 'q'; }
  ResidentInt8 residentInt8(const std::string& k) {
    const Entry& e = at(k);
    if (e.kind != 'q') { fprintf(stderr, "%s is not resident int8\n", k.c_str()); lfExit(1); }
    Segment& s = segs[e.seg];
    if (!s.device && (devMalloc(&s.device, std::max<size_t>(s.deviceBytes, 4)) != cudaSuccess || !copyUp(s))) {
      fprintf(stderr, "cannot put a model.bin (%zu bytes) on the device: %s (errno %s)\n", s.bytes, cudaGetErrorString(cudaGetLastError()), strerror(errno)); lfExit(1);
    }
    if (!s.resident) { fprintf(stderr, "%s: resident int8 weights are unavailable\n", k.c_str()); lfExit(1); }
    const auto& r = s.residentRecs[e.rec];
    return { (const signed char*)(s.resident + r.codes), r.b.elements, r.b.block,
             (const float*)(s.resident + r.scales), r.b.rows, r.b.rowBlocks };
  }
  bool has(const std::string& k) const { return index.count(k) > 0; }
  const Entry& at(const std::string& k) const {
    auto it = index.find(k);
    if (it == index.end()) lfFailStreamJob("model has no " + k);
    return it->second;
  }
  double meta(const std::string& k) const { return at(k).value; }
  double meta(const std::string& k, double fallback) const { return has(k) ? at(k).value : fallback; }
  // Job seeds and their count arrive as doubles. The exact upper bound is
  // exclusive: UINT64_MAX itself rounds up to 2^64 in double precision.
  uint64_t unsignedMeta(const std::string& k) const {
    auto it = index.find(k);
    if (it == index.end() || it->second.kind != 'm') lfFailJob("model.idx needs a scalar " + k);
    const double v = it->second.value;
    if (!(v >= 0 && v < 0x1p64) || std::floor(v) != v)
      lfFailJob("model.idx needs an unsigned 64-bit integer for " + k);
    return (uint64_t)v;
  }
  bool flag(const std::string& k) const { return has(k) && at(k).value != 0; }
  // (host reads may come from the fold's output thread too - af3.cu writes each sample's files beside the next
  // sample's confidence - so what they mutate, the host copies and a file's mapping, is guarded)
  mutable std::mutex hostMu;
  const float* f(const std::string& k) const {
    std::lock_guard<std::mutex> g(hostMu);
    const Entry& e = at(k);
    if (segs[e.seg].bundle) return hostTensor(segs[e.seg], e.rec);
    return mapped(const_cast<Segment&>(segs[e.seg])) + e.offset;
  }
  const int* i(const std::string& k) const { return (const int*)f(k); }
  size_t len(const std::string& k) const { return at(k).length; }
  // Device bytes of input segments (model.bin) indexed on the host but not yet uploaded by dev().
  // Drops to 0 once buildTargetFeat() triggers the first dev() call, preventing double-counting.
  size_t pendingInputBytes() const {
    size_t bytes = 0;
    for (const auto& s : segs) if (!s.bundle && !s.device && s.deviceBytes) bytes += s.deviceBytes;
    return bytes;
  }
};
inline LF_TLS Model M;

// ---------------------------------------------------------------- device memory
LF_ONCE_O void scratchReportOOM(const char* what, size_t bytes);
template <class T> T* dallocT(size_t n) {
  T* p;
  if (devMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) != cudaSuccess) { scratchReportOOM("a direct allocation", n * sizeof(T)); lfExit(1); }
  return p;
}
inline float* dalloc(size_t n) { return dallocT<float>(n); }
LF_ONCE_O void* poolAllocBytes(size_t bytes)
#if LF_BODY_O
{
  ++MEM_GEN;
  void* p;
  cudaError_t e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  if (e != cudaSuccess) { cudaGetLastError(); trimPool(); e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM); }
  if (e != cudaSuccess) { cudaGetLastError(); e = devMalloc(&p, bytes); }     // (a pool's refusal is not the card's: scratchNamed)
  if (e != cudaSuccess) { scratchReportOOM("a pool allocation", bytes); lfExit(1); }
  return p;
}
#else
;
#endif
template <class T> T* poolAllocT(size_t n) { return (T*)poolAllocBytes(std::max<size_t>(n, 1) * sizeof(T)); }
inline float* poolAlloc(size_t n) { return poolAllocT<float>(n); }
template <class T> T* upload(const T* h, size_t n) {
  T* p = dallocT<T>(n); CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
// Named scratch, kept for the process and grown when asked for more.
inline LF_TLS std::map<std::string, std::pair<void*, size_t>> SCRATCH;
// Every scratch buffer given back: between the trunk, the denoiser and the confidence head of a
// large input, so each phase has the whole card (every phase asks for its buffers again).
inline LF_TLS uint64_t SCRATCH_RELEASES = 0;   // bumped by every give-back: a buffer asked for again may come back at the SAME
                                        // address holding another stage's data, so "same pointer" is not "same contents"
inline void releaseScratch() {
  ++SCRATCH_RELEASES; ++MEM_GEN;
  CK(lfDeviceSynchronize());
  for (auto& [name, slot] : SCRATCH) { if (slot.first) scratchFree(slot.first); slot = {nullptr, 0}; }
  pages::keepCardFree(true);
}
// Each phase gets the card to itself: a stage's own scratch is given back when the stage is done, at every size. (It
// was only where the pair was over 128 MB - 512 tokens at 128 channels - so a 512-token fold held its trunk's scratch
// through the diffusion and peaked 2 GB above a 768-token one; given back always, warm folds at 68, 256 and 512 tokens
// are the same time within 0.3%: the scratch pool hands it out again.)
// The big-input paths are taken short of room. AF3 (SHORT_PAIR_TIMES, set by af3.cu): when SHORT_PAIR_TIMES times the f32 pair does not
// fit the room this process had at its first ask - free memory, held scratch counted, a 20th of the card spare,
// fixed then so a warm fold decides as a cold one does (and a second process holding memory moves it, which a card
// fraction did not). The ordinary paths peak at 16-18x the f32 pair, weights included (AF3 32.7 GB at 2000 tokens,
// a 2.05 GB pair; OpenDDE 16.5 GB at 765, 0.90 GB): 20 puts the line at ~1900 tokens for AF3 on 40 GB, ~1100 for
// OpenDDE. It was a 64th of the card, which sent AF3 down the big-input paths from 1118 tokens and OpenDDE from
// 646 with the card two-thirds empty - 55.2 against 31.8 s a fold at 2000 tokens, OpenDDE's trunk 17.8 against
// 12.8 s at 765. AF2 and ESMFold2 (0) keep the 64th until measured. Under it the trunk gives each stage's scratch
// back between stages, which costs the recycles their graph and a reallocation a pass.
inline LF_TLS double SHORT_PAIR_TIMES = 0;
// One GPU, a bf16 pair of 128 channels kept past the trunk (af3.cu): LF_SHORT_PAIR_FAST times the f32 pair (8; 0: 18 as for every
// other fold). The 18x was measured with the weights in the room and an f32 pair; since then the room is measured with the weights
// loaded, and the pair and the stacks' buffers are 16-bit or 8-bit. From WARP's e90c752c (AlphaFold 3's own dialect there).
// SHORT_PAIR_KEEP: held back beside it, kernel modules and graphs a fold makes after its room was measured - on every such fold,
// not a process's first alone, or a served job would take other paths than the same job folded cold.
#ifndef LF_SHORT_PAIR_FAST
#define LF_SHORT_PAIR_FAST 8
#endif
#ifndef LF_SHORT_PAIR_BOLTZ_POOL
#define LF_SHORT_PAIR_BOLTZ_POOL 0   // price only the alignment rows a Boltz-2 pass can read, with a 1,024-row floor
#endif
inline LF_TLS size_t SHORT_PAIR_KEEP = 0;
// (a buffer the caller has still to allocate, held back while it asks: AF2's extra alignment - af2.cu)
inline LF_TLS size_t SHORT_PAIR_COLD_KEEP = 0;
// (atoms past protein's ~8 a token: ~67 KB each that no lever gives back. The alignment's 64 channels a row: msaRows.
// Templates: their stack holds 2 to 2.5 pairs)
// (LF_SHORT_PAIR_FAST_256: the same for Protenix-2's pair of 256 channels; 0: 18)
#ifndef LF_SHORT_PAIR_FAST_256
#define LF_SHORT_PAIR_FAST_256 9
#endif
// (LF_SHORT_PAIR_LONG: that multiple counts room that does not grow with the pair, so above 1,400 tokens it is LF_SHORT_PAIR_LONG pairs
// and 3.02 GB. OpenBind-0 at 4,000 tokens on an 80 GB H100 took the low-memory paths with 38 GB never used. 0: the one multiple at every length)
#ifndef LF_SHORT_PAIR_LONG
#define LF_SHORT_PAIR_LONG 5
#endif
inline double shortPairTimesFor(bool qualifies, size_t n, size_t atoms, size_t msaRows, bool templates, int C = 128) {
  double least = C == 256 ? LF_SHORT_PAIR_FAST_256 : LF_SHORT_PAIR_FAST;
  if (!qualifies || !least || !n) return 18;
  if (LF_SHORT_PAIR_LONG && C == 128) least = std::min(least, LF_SHORT_PAIR_LONG + 3.02e9 / ((double)n * n * C * 4));
  const double pairBytes = (double)n * n * C * 4, extra = atoms > 8 * n ? (double)(atoms - 8 * n) * 67e3 : 0;
  return least + (templates ? 2.5 : 0) + (extra + (double)msaRows * n * 64 * 4) / pairBytes;
}
inline bool af3OwnDialect() {
  for (const char* f : { "groupedOuterProduct", "msaDoubleAddPair", "pairMixer", "protenixScores", "if2ProfileMsa",
                         "structuralTokens", "perAtomHeadsByRank" })
    if (M.flag(std::string("trunk.dialect.") + f)) return false;
  return true;
}
// several GPUs: the room every rank decides by, the least of theirs taken at one point of the fold (af3.cu) - each
// measuring its own at its own first ask, 10,127 tokens on 8 x A100 had rank 0 at 26.1 GB and the rest at 29.3, and a
// rank that alone takes the short-of-room paths (the trunk not captured, its exchange buffers given back - collective)
// leaves the others waiting at a meeting it never comes to
inline LF_TLS size_t SHORT_PAIR_ROOM = 0;
// ...and what the fold will make of its weights once it runs (the caches modules build on first use - af3's trunk.cuh,
// familyCacheBytes): not yet held when the room is measured, so taken off it here and kept back by the fit check
inline LF_TLS size_t FOLD_CACHE_BYTES = 0;
inline LF_TLS size_t DIRECT_DEN_W8_BYTES = 0;     // direct e4m3 diffusion packs in wpool, outside heldPool
inline LF_TLS size_t RESIDENT_CACHE_BYTES = 0;    // held pool growth and direct packs, measured before this input
inline LF_TLS uint64_t MODEL_SLAB_HELD_BYTES = 0;   // load-time weight slabs in heldPool, excluded from RESIDENT_CACHE_BYTES

namespace wide_ada_slab {
inline size_t alignUp256(size_t n) { return (n + 255u) & ~size_t(255); }

struct HeldSlab {
  uint8_t* ptr = nullptr;
  bool     fromPool = false;
  uint64_t poolBytes = 0;
};

// Allocates a 256B-aligned slab from heldPool() (falling back to keptMalloc() only on cudaErrorMemoryAllocation).
// Unexpected CUDA errors propagate via CK(e). Tracks heldPool growth in MODEL_SLAB_HELD_BYTES so af3.cu excludes
// weight slabs symmetrically from RESIDENT_CACHE_BYTES across --weights and bundled-weight jobs.
LF_ONCE_O bool allocHeldSlab(HeldSlab& out, size_t bytes)
#if LF_BODY_O
{
  out = {};
  if (!bytes) return true;
  if (capturingNow()) CK(cudaErrorStreamCaptureUnsupported);
  ++MEM_GEN;
  CK(cudaStreamSynchronize(STREAM));
  uint64_t u0 = 0, u1 = 0;
  CK(cudaMemPoolGetAttribute(heldPool(), cudaMemPoolAttrUsedMemCurrent, &u0));
  cudaError_t e = cudaMallocFromPoolAsync(&out.ptr, bytes, heldPool(), STREAM);
  if (e == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    trimPool();
    pages::trim();
    CK(cudaMemPoolGetAttribute(heldPool(), cudaMemPoolAttrUsedMemCurrent, &u0));
    e = cudaMallocFromPoolAsync(&out.ptr, bytes, heldPool(), STREAM);
  }
  if (e == cudaSuccess) {
    if ((((uintptr_t)out.ptr) & 255u) != 0) {
      CK(cudaFreeAsync(out.ptr, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      out = {};
      return false;
    }
    CK(cudaMemPoolGetAttribute(heldPool(), cudaMemPoolAttrUsedMemCurrent, &u1));
    out.fromPool = true;
    out.poolBytes = u1 > u0 ? u1 - u0 : 0;
    MODEL_SLAB_HELD_BYTES += out.poolBytes;
    return true;
  }
  if (e != cudaErrorMemoryAllocation) CK(e);
  cudaGetLastError();
  e = keptMalloc(&out.ptr, bytes);
  if (e == cudaSuccess) {
    if ((((uintptr_t)out.ptr) & 255u) != 0) {
      CK(lfDeviceSynchronize());
      CK(lfFree(out.ptr));
      out = {};
      return false;
    }
    out.fromPool = false;
    out.poolBytes = 0;
    return true;
  }
  if (e != cudaErrorMemoryAllocation) CK(e);
  cudaGetLastError();
  out = {};
  return false;
}
#else
;
#endif

// Strictly outside CUDA graph capture: never wrap lfDeviceSynchronize() in CaptureRelaxed (common.cuh forbids waits in capture).
inline bool freeHeldSlabOne(HeldSlab& s, bool trimAfter = false) {
  if (!s.ptr) return false;
  if (capturingNow()) CK(cudaErrorStreamCaptureUnsupported);
  const bool wasPool = s.fromPool;
  if (wasPool) {
    CK(cudaFreeAsync(s.ptr, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    MODEL_SLAB_HELD_BYTES = MODEL_SLAB_HELD_BYTES > s.poolBytes ? MODEL_SLAB_HELD_BYTES - s.poolBytes : 0;
    if (trimAfter) CK(cudaMemPoolTrimTo(heldPool(), 0));
  } else {
    CK(lfDeviceSynchronize());
    CK(lfFree(s.ptr));
  }
  s = {};
  ++MEM_GEN;
  return wasPool;
}

// Zero-allocation batched outside-capture release: queues all cudaFreeAsync() first, synchronizes once, frees direct
// slabs, optionally trims heldPool() (even when empty, e.g. on decline()), and bumps MEM_GEN once.
template <class VisitFn>
inline bool freeHeldSlabs(VisitFn&& visit, bool trimAfter = false) {
  if (capturingNow()) CK(cudaErrorStreamCaptureUnsupported);
  bool anyPool = false, anyDirect = false;
  visit([&](HeldSlab& s) {
    if (!s.ptr) return;
    if (s.fromPool) {
      CK(cudaFreeAsync(s.ptr, STREAM));
      MODEL_SLAB_HELD_BYTES = MODEL_SLAB_HELD_BYTES > s.poolBytes ? MODEL_SLAB_HELD_BYTES - s.poolBytes : 0;
      s = {};
      anyPool = true;
    } else {
      anyDirect = true;
    }
  });
  if (anyDirect) {
    CK(lfDeviceSynchronize());
    visit([&](HeldSlab& s) {
      if (s.ptr && !s.fromPool) {
        CK(lfFree(s.ptr));
        s = {};
      }
    });
  } else if (anyPool) {
    CK(cudaStreamSynchronize(STREAM));
  }
  if (trimAfter) {
    if (!anyDirect && !anyPool) CK(cudaStreamSynchronize(STREAM));
    CK(cudaMemPoolTrimTo(heldPool(), 0));
  }
  if (anyPool || anyDirect || trimAfter) ++MEM_GEN;
  return anyPool;
}

struct HeldSlabGuard {
  HeldSlab slab{};
  HeldSlabGuard() = default;
  ~HeldSlabGuard() { if (slab.ptr) freeHeldSlabOne(slab, false); }
  HeldSlabGuard(const HeldSlabGuard&) = delete;
  HeldSlabGuard& operator=(const HeldSlabGuard&) = delete;
  HeldSlab release() { HeldSlab s = slab; slab = {}; return s; }
};
}  // namespace wide_ada_slab
// ...and on the short-of-room paths, room kept beside an optional whole form for what the block must still allocate:
// its blocked triangle's b, a bf16 pair (set with SCRATCH_DIRECT, af3.cu). Granted against the spare alone, chai-1 at
// 1,408 tokens under a T4's 15 GB took its pair transition whole (1.48 GB) and the triangle's b then found 1.33 GB free
// for its 1.02 with the transition's still held - it ran out at 87% of the fit check's line (2026-12-01)
inline LF_TLS size_t LEVER_FLOOR = 0;
// ...and the share of the pair a rank holds (af3.cu: the GPU count while the pair is sharded, 1 otherwise): a rank's
// working set is its share's, so asked of the whole pair a 2,964-token fold on 4 x 48 GB took every short-of-room path
// (the triangle in rounds, the stacks' buffers given back each pass, no graph): 43.0 against 40.5 s
inline LF_TLS int SHORT_PAIR_SHARE = 1;
// what a process keeps after its first job whatever is forgotten (the second stream's workspace, code loaded on first use):
// a job alone measures its room before any of it is there, so a later job counts it as free too (af3.cu, foldsAlone)
inline LF_TLS size_t LASTING_BYTES = 0;
// Free memory already excludes weight caches kept by previous inputs.
inline size_t pendingCacheBytes() {
  return FOLD_CACHE_BYTES - std::min(FOLD_CACHE_BYTES, RESIDENT_CACHE_BYTES);
}
inline size_t addSignedSaturating(size_t base, int64_t delta) {
  if (delta >= 0) {
    const size_t add = (size_t)delta;
    return base > SIZE_MAX - add ? SIZE_MAX : base + add;
  }
  const size_t sub = (size_t)(-(delta + 1)) + 1;
  return base > sub ? base - sub : 0;
}
inline size_t shortPairRoomHere(int64_t extraFree = 0) {
  size_t f, t; deviceMemInfo(&f, &t);
  for (auto& [name, slot] : SCRATCH) f += slot.second;
  f += LASTING_BYTES;
  f = addSignedSaturating(f, extraFree);
  const size_t keep = spareKept(t, 20) + pendingCacheBytes() + SHORT_PAIR_KEEP + SHORT_PAIR_COLD_KEEP;
  return f > keep ? f - keep : 0;
}
// A shared slot can be larger than the operand that will reuse it. A sized
// request credits only that operand, now and in subsequent checks in the same phase.
struct ScratchUse {
  std::string name;
  size_t limit;
  ScratchUse(const char* n, size_t bytes = SIZE_MAX) : name(n), limit(bytes) {}
};
// (the memory levers' record: see lever, below)
struct LeverAsk {
  std::string phase;      // the phase that first asked
  // the fold's decision (lever): taken for up to `reserved` bytes, held under these scratch names
  bool decided = false, taken = false, sized = false;
  size_t reserved = 0;
  std::vector<ScratchUse> held;
};
inline LF_TLS std::map<std::string, LeverAsk> LEVERS;
inline LF_TLS const char* MEM_PHASE = "setup";
// the ordinary paths, or every short-of-room one (every site asks the one rule, so the sites that must agree do)
// (the room it measured, a fold's own: measured at the fold's first ask and forgotten at its start, never the process's -
// held for a process, a resident server's first job set the paths of every job after it: Mol-1's 9oeg after 9yrb
// measured 58.4 GB where 9oeg cold measures 73.3, took every short-of-room path, and folded pTM 0.5025 against 0.4711)
inline LF_TLS size_t SHORT_PAIR_OWN = 0;
LF_ONCE_O bool shortPair(size_t pairs, int C)
#if LF_BODY_O
{
  { static const bool forced = false; if (forced) return true; }     // (a test aid: every short-of-room path at any size)
  if (SHORT_PAIR_TIMES > 0) {
    size_t& own = SHORT_PAIR_OWN;
    if (!SHORT_PAIR_ROOM && !own) {
      own = std::max<size_t>(1, shortPairRoomHere());  // Zero marks a job that has not asked yet.
      if (SHORT_PAIR_KEEP) {           // (the narrower rule: the inputs not on the card yet, charged as the room is measured)
        const size_t pending = M.pendingInputBytes();
        own = own > pending ? own - pending : 1;
      }
      if (proc().mem) fprintf(stderr, "  memory room for the ordinary paths %.2f GB (a pair up to %.2f GB)\n",
                                           own / 1e9, own / 1e9 / SHORT_PAIR_TIMES);
    }
    const size_t room = SHORT_PAIR_ROOM ? SHORT_PAIR_ROOM : own;
    return (double)pairs / SHORT_PAIR_SHARE * C * 4 * SHORT_PAIR_TIMES > (double)room;
  }
  static const size_t card = [] { size_t f, t; deviceMemInfo(&f, &t); return t; }();   // (a --memory budget's card)
  return pairs * C * 4 > card / 64;
}
#else
;
#endif
// ...raised for a stage on a larger pair than the trunk's (OpenDDE's structural tokens), and put back after it
struct FloorFor {
  size_t was;
  FloorFor(size_t pairs, int C) : was(LEVER_FLOOR) { if (shortPair(pairs, C)) LEVER_FLOOR = std::max(LEVER_FLOOR, pairs * (size_t)C * 2); }
  ~FloorFor() { LEVER_FLOOR = was; }
};
// the scratch buffers named, given back (the next use allocates afresh): a name ending in '.' is a
// prefix ("tmpl."), any other is exact ("tri.a", which must not take "tri.abf" with it)
// (a buffer aliased to a shared slot - SHARED_SLOT, below - is held as "slot.<k>", and naming it frees its slot; but a
// slot handed out inside a graph capture is freed only when the release names EVERY buffer it holds: the others may be
// in the graph a later pass replays - AF2's stacks from pass 1 on, an illegal address)
inline LF_TLS std::map<std::string, int> SHARED_SLOT;                 // a buffer's name -> its slot
inline LF_TLS std::set<int> SLOT_CAPTURED;                           // slots handed out while a stream captured
inline std::string heldAs(const std::string& name) {
  auto it = SHARED_SLOT.find(name);
  return it == SHARED_SLOT.end() ? name : "slot." + std::to_string(it->second);
}
LF_ONCE_O void releaseScratch(std::initializer_list<const char*> names)
#if LF_BODY_O
{
  // (inside a capture nothing is given back: what it releases it could not make again - sizeScratchForCapture)
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  bool synced = false;
  const auto slots = scratchSlotsToRelease(names, SHARED_SLOT, SLOT_CAPTURED);
  for (auto& [name, slot] : SCRATCH) {
    if (!slot.first) continue;
    if (!scratchNameMatches(name, names) && !slots.count(name)) continue;
    if (!synced) { CK(lfDeviceSynchronize()); synced = true; ++SCRATCH_RELEASES; ++MEM_GEN; }
    scratchFree(slot.first); slot = {nullptr, 0};
  }
  if (synced) pages::keepCardFree();
}
#else
;
#endif
// Stream-ordered release for single-stream scratch (on STREAM only): frees cudaMallocFromPoolAsync buffers via
// cudaFreeAsync(p, STREAM) without stalling the host on lfDeviceSynchronize(), while preserving exact pool reuse and
// addresses. Falls back to synchronous releaseScratch() if any matching buffer is in pages::BUFS (SCRATCH_DIRECT).
inline void releaseScratchStream(std::initializer_list<const char*> names) {
  static const bool on = true;
  if (!on) { releaseScratch(names); return; }
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  const auto slots = scratchSlotsToRelease(names, SHARED_SLOT, SLOT_CAPTURED);
  for (auto& [name, slot] : SCRATCH) {
    if (pages::BUFS.empty()) break;     // No direct-page allocation can require a synchronous free.
    if (!slot.first) continue;
    if (!scratchNameMatches(name, names) && !slots.count(name)) continue;
    if (pages::BUFS.count(slot.first)) { releaseScratch(names); return; }
  }
  bool any = false;
  for (auto& [name, slot] : SCRATCH) {
    if (!slot.first) continue;
    if (!scratchNameMatches(name, names) && !slots.count(name)) continue;
    if (!any) { any = true; ++SCRATCH_RELEASES; ++MEM_GEN; }
    CK(cudaFreeAsync(slot.first, STREAM));
    slot = {nullptr, 0};
  }
}
// Whether `bytes` more would fit on the card now with an eighth of it to spare - for the memory levers that
// cost time (blocked contractions, recomputed biases), which only a short card should pay. Scratch held
// under any of `held` already counts toward it, since the whole form would reuse it.
inline LF_TLS std::map<std::pair<size_t, std::string>, bool> ROOM_ANSWERED;     // (a request -> the eager answer)
LF_ONCE_O bool roomFor(size_t bytes, std::initializer_list<ScratchUse> held = {})
#if LF_BODY_O
{
  std::pair<size_t, std::string> asked{bytes, held.size() ? held.begin()->name : ""};
  const void* seen[16]; int nSeen = 0;
  for (const auto& h : held) {
    auto it = SCRATCH.find(heldAs(h.name));
    if (it == SCRATCH.end()) continue;
    const void* ptr = &it->second;
    bool dup = false;
    for (int i = 0; i < nSeen; ++i) if (seen[i] == ptr) { dup = true; break; }
    if (dup) continue;
    if (nSeen < 16) seen[nSeen++] = ptr;
    bytes -= std::min(bytes, std::min(h.limit, it->second.second));
  }
  // 🔴 inside a capture: only what the eager pass already holds. The held scratch is subtracted above, so where the
  // eager pass (nothing held yet) answered "no room" and sized a chunk, the captured pass would see that chunk
  // subtracted, answer "room" and grow the buffer in the capture - rosettafold3 PPI folds beside other processes,
  // tr.wide exactly doubling ("scratch slot.0 grows inside a graph capture", 2026-10-31). A capture never sizes scratch
  // (scratchNamed), so a "no" here costs at most the chunked form, and a "yes" means every byte is already there
  // So a capture repeats the answer the same request got outside it (the eager pass it repeats), and a request never
  // made outside one is granted only from held scratch
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) {
    auto it = ROOM_ANSWERED.find(asked);
    return it != ROOM_ANSWERED.end() ? it->second : bytes == 0;
  }
  static LF_TLS size_t f = 0, t = 0;
  static LF_TLS uint64_t gen = 0;
  if (gen != MEM_GEN) { deviceMemInfo(&f, &t); gen = MEM_GEN; }
  // the sum is size_t: a request within `keep` of SIZE_MAX would wrap and read as room (mpfaWholeRowsFit
  // guards the same sum, mx8grid12host.cuh). Every caller that subtracts guards its own underflow today,
  // so this is the ceiling holding rather than a reachable path
  const size_t keep = spareKept(t, 8) + LEVER_FLOOR;
  const bool yes = bytes <= SIZE_MAX - keep && f > bytes + keep;
  if (proc().mem && !ROOM_ANSWERED.count(asked))
    fprintf(stderr, "  memory room %s %.3f GB: %s (%.2f GB free)\n", asked.second.c_str(), bytes / 1e9, yes ? "yes" : "no", f / 1e9);
  return ROOM_ANSWERED[asked] = yes;
}
#else
;
#endif
// ---------------------------------------------------------------- the fold's memory levers
// Every memory-for-speed choice a fold makes, by name: a whole form or its chunks (lever: roomFor's answer), a block or
// chunk sized by what is free (leverRows), the pair parked in host memory. A lever taken records the phase that asked
// and what it reserved, which every later ask in that phase counts (othersReserved)
// the whole form (true) or its chunks: `bytes` more on the card, what `held` already holds counted
// 🔴 ONE DECISION A FOLD, AGAINST WHAT THE PHASE'S OTHER WHOLE FORMS WILL HOLD. A whole form taken is the phase's
// until it ends: the bytes it reserved count against every later ask in the phase while its buffers are given back
// between stages (the short-of-room paths do), and a form declined stays declined - asked each time of what was free
// at that moment, 3,072 tokens on a 40 GB A100 took the grid attention's (24 GB), the triangle's (12) and the
// transition's (8.5) each alone, and then re-made them every block at the card's limit: 168 s, where any one of them
// declined was 116-119 (and on a 96 GB GH200, all three whole: 76 s)
LF_ONCE_O size_t othersReserved(const std::string& name)
#if LF_BODY_O
{
  size_t out = 0;
  for (auto& [k, l] : LEVERS) {
    if (k == name || !l.taken || l.held.empty() || l.phase != MEM_PHASE) continue;
    size_t live = 0;
    // Most plans have only a few operands. SCRATCH map entries have a stable
    // address throughout this scan, including when two names resolve to one slot.
    constexpr size_t localCapacity = 8;
    const void* local[localCapacity];
    size_t count = 0;
    std::set<const void*> large;
    for (auto& h : l.held) {
      auto it = SCRATCH.find(heldAs(h.name));
      if (it == SCRATCH.end()) continue;
      const void* slot = &it->second;
      if (l.held.size() <= localCapacity) {
        if (std::find(local, local + count, slot) != local + count) continue;
        local[count++] = slot;
      } else if (!large.insert(slot).second) continue;
      live += std::min(h.limit, it->second.second);
    }
    out += l.reserved > live ? l.reserved - live : 0;
  }
  return out;
}
#else
;
#endif
LF_ONCE_O bool lever(const char* name, size_t bytes, std::initializer_list<ScratchUse> held = {}, bool sized = false)
#if LF_BODY_O
{
  bool yes;
  LeverAsk& l = LEVERS[name];
  if (l.decided && (!l.taken || bytes <= l.reserved)) yes = l.taken;
  else yes = roomFor(bytes + othersReserved(name), held);
  if (proc().mem && !l.decided) fprintf(stderr, "  memory lever %s %.3f GB: %s\n", name, bytes / 1e9, yes ? "whole" : "chunks");
  if (!l.decided || yes) {
    l.decided = true; l.taken = yes;
    if (yes) {
      // A sized plan describes the complete allocation at the high-water mark.
      // Do not pool its credits with a different (e.g. fallback) layout.
      if (sized || l.sized) {
        if (bytes > l.reserved) { l.held.assign(held); l.sized = sized; }
      } else {
        // Repeated blocks can ask for the same layout. othersReserved credits only
        // the first occurrence; keep logical names distinct even if they share a slot today.
        for (const auto& h : held)
          if (std::none_of(l.held.begin(), l.held.end(), [&](const ScratchUse& old) { return old.name == h.name; }))
            l.held.push_back(h);
      }
      l.reserved = std::max(l.reserved, bytes);
    }
  }
  if (l.phase.empty()) l.phase = MEM_PHASE;
  return yes;
}
#else
;
#endif
inline bool leverForScratch(const char* name, std::initializer_list<ScratchUse> buffers) {
  size_t bytes = 0;
  for (const auto& h : buffers) {
    if (h.limit >= SIZE_MAX - bytes) return false;   // no unbounded entries in a sized request
    bytes += h.limit;
  }
  return lever(name, bytes, buffers, true);
}
// how many rows of `perRow` bytes (up to `most`) what is free allows, `keep` of the card left spare
inline size_t leverRows(const char* name, size_t perRow, size_t most, size_t keep, bool includeFloor = true) {
  size_t f, t; deviceMemInfo(&f, &t);
  const size_t taken = keep + othersReserved(name) + (includeFloor ? LEVER_FLOOR : 0); // (a chunk sized to the room leaves the block's b room: LEVER_FLOOR)
  const size_t spare = f > taken ? f - taken : 0;
  const size_t rows = std::min(spare / std::max<size_t>(perRow, 1), most);
  if (proc().mem) fprintf(stderr, "  memory rows %s: %zu of %zu\n", name, rows, most);
  return rows;
}
inline size_t cardBytes() { size_t f, t; deviceMemInfo(&f, &t); return t; }
// what holds the device when an allocation is refused: the largest scratch buffers, and the free memory
LF_ONCE_O void scratchReportOOM(const char* what, size_t bytes)
#if LF_BODY_O
{
  cudaGetLastError();
  size_t held = 0; for (auto& [k, v] : SCRATCH) held += v.second;
  size_t freeB, totalB; deviceMemInfo(&freeB, &totalB);
  fprintf(stderr, "out of device memory: %s wants %.2f GB; scratch holds %.2f GB, %.2f of %.2f GB free\n",
          what, bytes / 1e9, held / 1e9, freeB / 1e9, totalB / 1e9);
  std::vector<std::pair<size_t, std::string>> big;
  for (auto& [k, v] : SCRATCH) big.push_back({v.second, k});
  std::sort(big.rbegin(), big.rend());
  for (size_t i = 0; i < big.size() && i < 12; ++i) fprintf(stderr, "  %8.2f GB  %s\n", big[i].first / 1e9, big[i].second.c_str());
}
#else
;
#endif
// A pair-sized tensor PARKED in pinned host memory while nothing on the device reads it - the template
// stack's blocks and the diffusion sampler leave the trunk's pair alone - on a card short of room. One
// pinned buffer for the process, grown as needed; parking frees the device copy and unparking makes a new
// one (callers take the new pointer).
inline LF_TLS float* PARK_HOST = nullptr; inline LF_TLS size_t PARK_HAVE = 0;
// the trunk's pair kept in bf16 past the trunk (af3.cu, a card short of room): wherever it is - on the device or
// parked - its readers take bf16 rows, so the f32 pair (51 GB at 10,000 tokens) never exists
inline LF_TLS bool TRUNK_PAIR16 = false;
// ...and the pair handed to the diffusion's preparation (prepareDiffusion's pair16): the trunk's under TRUNK_PAIR16, or
// OpenDDE's structural pair, held in bf16 on the fast path (structural.cuh) - read by the conditioning a chunk at a time
inline LF_TLS bool DIFF_PAIR16 = false;
inline bool parkWorthIt(const char* name, size_t bytes) { return !lever(name, bytes); }   // (kept on the card: the lever's yes)
// A buffer that may be a pool's or the driver's, given back to whichever it came from. cudaFree takes a pool's too, but the pool then counts
// it as used for the rest of the process (cudaMemPoolAttrUsedMemCurrent), so its idle pages were missing from every "how much is
// free": OpenDDE at 2,199 tokens on a 48 GB L40S parked a 7.4 GB pair and had no more room for it
inline void freeEither(void* p) {
  CK(lfDeviceSynchronize());
  CK(cudaFreeAsync(p, STREAM)); CK(cudaStreamSynchronize(STREAM)); ++MEM_GEN;
}
inline void parkToHost(float*& dev, size_t bytes) {
  if (PARK_HAVE < bytes) {
    if (PARK_HOST) CK(lfFreeHost(PARK_HOST));
    if (lfMallocHost(&PARK_HOST, bytes) != cudaSuccess) {
      fprintf(stderr, "cannot pin %.2f GB of host memory to park the pair: this input needs more host RAM\n", bytes / 1e9);
      lfExit(1);
    }
    PARK_HAVE = bytes;
  }
  CK(cudaMemcpyAsync(PARK_HOST, dev, bytes, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  freeEither(dev); dev = nullptr;
}
inline void unparkFromHost(float*& dev, size_t bytes) {
  dev = dallocT<float>(bytes / 4);
  CK(cudaMemcpyAsync(dev, PARK_HOST, bytes, cudaMemcpyHostToDevice, STREAM));
}
#include <cuda_fp8.h>
// The kernels below hold no code: the host reads their attributes. One of each per file, or one for a driver whose files share it (kshard.h).
#if defined(LF_ZERO_PART) && LF_KSHARD == LF_ZERO_PART && (!defined(LF_KSHARD_HALF) || LF_KSHARD_HALF == 1)
#define LF_PROBE_FN __global__
#define LF_PROBE_BODY {}
#elif defined(LF_ZERO_PART)
#define LF_PROBE_FN __global__
#define LF_PROBE_BODY ;
#else
#define LF_PROBE_FN static __global__
#define LF_PROBE_BODY {}
#endif
LF_PROBE_FN void m8ProbeK() LF_PROBE_BODY     // (its attributes name the architecture this card's code was compiled for)
// The device's compute capability (major * 10 + minor), which every host-side choice of kernel family reads
LF_ONCE_O int ccOf()
#if LF_BODY_O
{
  static const int cc = [] {
    int d, ma, mi; CK(cudaGetDevice(&d));
    CK(cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d)); CK(cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d));
    // A program holding only a V100's code runs on a newer card from its PTX, but the kernels chosen there by the card
    // are empty in it: a 100-residue AlphaFold2 fold on an A100 came out at pLDDT 85 for 49, silently. Refused. (A T4's
    // and an A100's code do run on newer cards, and a V100's on a T4.)
    // A build for a newer card can fail at the probe itself. Keep the CUDA error
    // since the runtime can also surface an error from an earlier launch here.
    cudaFuncAttributes a;
    if (const cudaError_t e = cudaFuncGetAttributes(&a, m8ProbeK); e != cudaSuccess) {
      if (e == cudaErrorNoKernelImageForDevice || e == cudaErrorInvalidDeviceFunction) {
        (void)cudaGetLastError();
        std::string targets;
#if defined(__CUDA_ARCH_LIST__)
        // nvcc lists virtual architectures, not every SASS image or architecture suffix.
        for (int arch : {__CUDA_ARCH_LIST__})
          targets += (targets.empty() ? " (compiler targets compute_" : ", compute_") + std::to_string(arch / 10);
        if (!targets.empty()) targets += ")";
#endif
        fprintf(stderr, "Error: cannot load the CUDA probe on sm_%d%d%s: %s. "
                        "Check the build targets or rebuild here with --archs=\"%d%d\"\n",
                ma, mi, targets.c_str(), cudaGetErrorString(e), ma, mi);
        lfExit(1);
      }
      CK(e);
    }
    if (ma >= 8 && a.ptxVersion < 75) {
      fprintf(stderr, "Error: this program was built for a V100 (sm_70) alone and this card is sm_%d%d: build it again here, or with --archs=\"70 %d%d\"\n", ma, mi, ma, mi);
      lfExit(1);
    }
    return ma * 10 + mi;
  }();
  return cc;
}
#else
;
#endif
// A V100 (sm_70) and nothing newer: Volta's own m8n8k4 is what the LF_M8N8K4 device paths are written for, and the
// runtime dispatch beside them must say the same thing that macro says.  ccOf() is major * 10 + minor, so this is
// "< 7.5" - writing "< 750" here reads as "< 75.0" and is true on an A100 (80), a T4 (75) and an H100 (90) as well,
// which dispatches kernels whose bodies those architectures compile away and then reports success.  One name, one
// threshold: the compile-time macro and this predicate can then only disagree in the one place they are written.
// LF_M8N8K4 cannot be read here: it is 1 only for sub-75 DEVICE code, so in the host pass (this function) it is 0 on
// every card, and testing it directly would disable the m8 dispatch on the V100 too. What it stands for is asked the
// way a host can ask it instead: the probe kernel's ptxVersion, the architecture of the code actually loaded on this
// card (fp8Tensor's rule, twenty lines down). An image whose device pass was 75 or newer has no m8 body to dispatch
// into, whatever the card reports.
inline bool m8Runnable() {
  // (the loaded code alone decides, whatever the card: a Volta image runs as it is on a Turing card. A card test here
  // gave those kernels the other branch's shared memory and weight layout - CODEX. Newer cards: ccOf() refuses it)
  static const bool on = [] { cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, m8ProbeK)); return a.ptxVersion < 75; }();
  return on;
}

// The architecture of this program's code that the card runs (75, 80, 90, ...): a build for an older card alone runs on
// a newer one from its PTX, without the kernels compiled for newer cards only
inline int loadedArch() {
  static const int v = [] { cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, m8ProbeK)); return a.ptxVersion; }();
  return v;
}
// The card's generation - 7 for a T4's build on a newer card, whose kernels are compiled out of it: chosen by the card
// alone they ran empty, and their output was read unwritten (CODEX)
inline int ccMajor() {
  static const int v = loadedArch() < 80 ? std::min(ccOf() / 10, 7) : ccOf() / 10;
  return v;
}
LF_PROBE_FN void fp8ProbeK() LF_PROBE_BODY     // (its attributes name the architecture this card's code was compiled for)
// FP8 tensor instructions (Ada and Blackwell: compute capability 8.9 on, Hopper's 9.0 aside, below; an A100 has none). --no-fp8 keeps the 16-bit
// forms on such a card - FP8 is an approximation, and without it an L4's or an RTX's fold is an A100's. Every FP8 form
// in every port asks this (af2's emulated one asks proc().noFp8 and proc().f32 too)
inline bool fp8Tensor() {
  static const bool on = [] {
    // (--f32, the float32 reference arm: no FP8 form, whatever path asks - not only the 16-bit ones that call this today)
    if (proc().noFp8 || proc().f32 || __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1204) return false;     // (no FP8 mma before CUDA 12.4)
    // (not an older architecture's code run on this card - an A100's build on an L4 - where the FP8 kernels are empty)
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, fp8ProbeK));
    if (a.ptxVersion < 89) return false;
    // 🔴 NOT ON HOPPER (9.0): its FP8 throughput is wgmma's, and these forms are mma.sync (written for Ada and
    // Blackwell, 8.9 and 10/12). On a GH200 every port was slower with them (2026-12-01, a random 1,024-residue
    // chain, two rounds each, --no-fp8 the other arm): AF3-lineage OpenBind-0 5.95 -> 5.27 s a fold (flash8 1,024 ms
    // against flashGrid2R's 714, the e4m3 pair transition and triangle input 117 ms more, the e4m3 contraction's 43 ms
    // gain not enough), AF2 3.39 -> 2.77 s, ESMFold2's trunk 1.44 -> 1.41 s
    return ccOf() >= 89 && ccOf() != 90;
  }();
  return on;
}
// A Hopper card running code built for sm_90a. Any other build also starts on one, but its wgmma kernels are empty or trap.
// (The probe's launch bound tells the host which build it is, without a launch)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
LF_PROBE_FN void __launch_bounds__(32) hopperProbeK() LF_PROBE_BODY
#else
LF_PROBE_FN void hopperProbeK() LF_PROBE_BODY
#endif
inline bool hopperKernels() {
  // Like ccOf(), the image and device are fixed per process. Each rank selects its GPU after fork.
  static const bool on = [] {
    if (ccOf() != 90) return false;
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, hopperProbeK));
    return a.maxThreadsPerBlock == 32;
  }();
  return on;
}
// PROGRAMMATIC DEPENDENT LAUNCH (Hopper, opus-55-opt-h100): a kernel launched by pdlLaunch may start while the kernel before it
// on the stream drains; it must PDL_WAIT() before it touches any global memory an earlier kernel wrote or reads (and before any
// write an earlier kernel could still read). Its PDL_TRIGGER() lets the NEXT pdlLaunch'd kernel start - placed after the wait, so
// at most one kernel runs ahead. Both are no-ops in a kernel launched the ordinary way.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() do {} while (0)
#define PDL_TRIGGER() do {} while (0)
#endif
inline bool pdlOn() {
  static const bool on = ccOf() >= 90 && loadedArch() >= 90;      // (an older card's build has no wait in its kernels)
  return on;
}
// Cold first-pack PDL ordering guard (CUDA §4.5.2): any weight packer that runs on STREAM marks its stream pending;
// the next PDL launch on that stream clears it and launches ordinarily so pre-PDL_WAIT() TMA weight loads never race the packer.
// Tracking per-stream (main + side) prevents side-stream forks from losing or leaking pending pack ordering.
inline LF_TLS cudaStream_t PDL_PACK_STREAM[4] = { nullptr, nullptr, nullptr, nullptr };
inline LF_TLS bool PDL_PACK_PENDING[4] = { false, false, false, false };
inline void pdlClearPack() { for (int i = 0; i < 4; ++i) PDL_PACK_PENDING[i] = false; }
inline void pdlMarkPack() {
  for (int i = 0; i < 4; ++i) {
    if (PDL_PACK_PENDING[i] && PDL_PACK_STREAM[i] == STREAM) return;
  }
  for (int i = 0; i < 4; ++i) {
    if (!PDL_PACK_PENDING[i]) { PDL_PACK_STREAM[i] = STREAM; PDL_PACK_PENDING[i] = true; return; }
  }
  PDL_PACK_STREAM[0] = STREAM; PDL_PACK_PENDING[0] = true;
}
inline bool pdlUse() {
  if (!pdlOn()) return false;
  for (int i = 0; i < 4; ++i) {
    if (PDL_PACK_PENDING[i] && PDL_PACK_STREAM[i] == STREAM) {
      PDL_PACK_PENDING[i] = false;
      return false;
    }
  }
  return true;
}
// Instantiate g into *exec. When allowRefuse is true and instantiation returns cudaErrorMemoryAllocation,
// clears the thread-local CUDA runtime error (non-sticky), destroys g, nulls *exec, syncs stream (so prior async
// packers retire before eager pdlLaunch runs), clears stream's pending PDL flag, and returns false. Other errors abort via CK().
// Test-only builds with -DLF_TEST_GRAPH_OOM=1 may set LF_TEST_GRAPH_OOM=<1-based ord[,ord...]|all> (monotonic per-thread
// ordinal across refusable successes, including warm-up and earlier --serve jobs); default builds expose no env knob.
LF_ONCE_O bool lfInstantiateGraphOrRefuse(cudaGraphExec_t* exec, cudaGraph_t g, cudaStream_t stream,
                                       bool allowRefuse)
#if LF_BODY_O
{
  cudaError_t made = cudaGraphInstantiate(exec, g, 0);
  CK(cudaGraphDestroy(g));
#if defined(LF_TEST_GRAPH_OOM) && LF_TEST_GRAPH_OOM
  if (made == cudaSuccess && allowRefuse) {
    static LF_TLS int ord = 0;
    const int cur = ++ord;
    const char* spec = std::getenv("LF_TEST_GRAPH_OOM");
    if (spec && *spec) {
      bool hit = (std::string(spec) == "all");
      for (const char* p = spec; !hit && *p;) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p || v <= 0 || (*end != ',' && *end != '\0')) break;
        if (v == cur) hit = true;
        if (*end != ',') break;
        p = end + 1;
      }
      if (hit) {
        CK(cudaGraphExecDestroy(*exec));
        *exec = nullptr;
        made = cudaErrorMemoryAllocation;
      }
    }
  }
#endif
  if (allowRefuse && made == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();
    *exec = nullptr;
    CK(cudaStreamSynchronize(stream));
    for (int i = 0; i < 4; ++i)
      if (PDL_PACK_STREAM[i] == stream) PDL_PACK_PENDING[i] = false;
    return false;
  }
  CK(made);
  return true;
}
#else
;
#endif
template <class... KA, class... A>
inline void pdlLaunch(void (*k)(KA...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (!pdlUse()) { k<<<grid, block, smem, STREAM>>>(std::forward<A>(args)...); return; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = STREAM;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}
inline int trunkPdlMask() {
  static const int m = [] {
    if (!pdlOn()) return 0;
    return 62;
  }();
  return m;
}
template <int BIT, class... KA, class... A>
inline void trunkPdlLaunch(void (*k)(KA...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  if (trunkPdlMask() & (1 << BIT)) pdlLaunch(k, grid, block, smem, std::forward<A>(args)...);
  else k<<<grid, block, smem, STREAM>>>(std::forward<A>(args)...);
}
// --fp8 on an Ampere card (compute capability 8.0 to 8.8): its INT8 tensor instructions (mma.sync m16n8k32 s8, twice the f16 rate) where a
// kernel has that form. Asked for alone: the default stays 16-bit there
LF_PROBE_FN void int8ProbeK() LF_PROBE_BODY
inline bool INT8_HELD = false;      // (a model kept in 16-bit under --fp8: the full ESMFold2, whose row-split trunk takes the shared kernels)
inline bool int8Asked() {
  if (INT8_HELD) return false;
  static const bool on = [] {
    if (!proc().fp8Asked || proc().noFp8 || proc().f32 || ccOf() < 80 || ccOf() >= 89) return false;
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, int8ProbeK));
    return a.ptxVersion >= 80;        // (not a T4's build run on this card)
  }();
  return on;
}
// A Hopper card's triangle multiplication alone on e4m3 operands: the a and b planes written e4m3 by the f16-MMA input kernel (half
// their bytes) and contracted by cuBLASLt's FP8 GEMM - the one FP8 form that gained on a GH200 (fp8Tensor's note: the contraction 43 ms
// of a 1,024-residue fold ahead, flash8 and the e4m3 input and transition kernels behind). --no-fp8 turns it off as it does the rest
// the Hopper pair kernels' floor in tokens (a pair of h90Min() x h90Min() rows): the EXACT ones - flash90, gin90, gout90, trans90,
// lnh90, gin256 and the 256-channel transition. It was 192, measured only from above: on a GH200 the trunk at 96 / 128 / 160
// tokens is 48.8 / 54.9 / 77.4 ms at 192 and 44.4 / 47.5 / 66.1 at 64, level at 64 itself. (tin90 / tout90 - the triangle's e4m3
// planes, h90TriMin() - were held at 192 because the gate's glycan case read pLDDT 44.1 for 45.9 with them. That case is seed
// noise: over six seeds 44.0-47.1 as shipped, 43.4-46.5 with them, 42.8-47.2 in the EXACT arm, means 45.4 / 45.1 / 45.1. So they
// are at 64 too, the trunk 38.7 / 41.1 / 59.8 ms.)
inline int h90TriMin() { static const int m = 64; return m; }
inline int h90Min() { static const int m = 64; return m; }
#ifndef LF_CHAI_CONF16
#define LF_CHAI_CONF16 1
#endif
inline bool DENOISER16 = false;          // (Chai-1: below)
inline bool fp8Asked90() {               // (the process's answer, which a static may keep; fp8TriHopper()'s is the phase's)
  static const bool on = (proc().fp8Asked || proc().hopper8) && !proc().noFp8 && !proc().f32 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204 && hopperKernels();
  return on;
}
// The job's 8-bit mode, including card defaults. Keep the loaded-image checks
// and Ampere's explicit request in the backends. Individual phases can still
// run in 16 bits (including an overflow retry).
inline bool jobUses8Bit() {
  const int cc = ccOf();
  if (cc == 90) return fp8Asked90();
  if (cc >= 89) return fp8Tensor();
  return int8Asked();
}
// Diagnostic: the OpenBind-0 confidence head alone in 16 bits under --fp8 on Hopper.
// Keep fp8Asked90() process-wide. A server can change models, and a later seed
// in the same job goes back to the 8-bit trunk after confidence.
#ifndef LF_OB0_CONF16
#define LF_OB0_CONF16 0
#endif
#if LF_OB0_CONF16
inline LF_TLS bool OB0_CONF16_MODEL = false;
#endif
inline bool fp8Phase90() {
#if LF_OB0_CONF16
  if (OB0_CONF16_MODEL && MEM_PHASE[0] == 'c') return false;
#endif
  return fp8Asked90();
}
inline bool fp8TriHopper() {
  // (but Chai-1's confidence head: in 8-bit it read the same structures low, FoldBench's mean ranking score by 0.022 and pTM at
  // 400 and 600 tokens 0.708 and 0.543 where FP32 has 0.749 and 0.614; in 16-bit after the same trunk 0.751 and 0.616. No other
  // model's score moved that way)
  return fp8Phase90() && !(LF_CHAI_CONF16 && DENOISER16 && MEM_PHASE[0] == 'c');
}
// ...and in the denoiser, for every model but Chai-1: with its denoiser in 8-bit, FoldBench's mean DockQ fell by 0.014
// [-0.027, -0.002]; in 16-bit under the same 8-bit trunk it moved by -0.001 [-0.011, +0.009] (two seeds each), for 1.4-2.7%
// of the fold's time on an H100. Set once a model, before its first fold (af3.cu, beside setAdaMode).
inline bool fp8Denoiser() { return fp8TriHopper() && !DENOISER16; }
// A model FoldBench has passed on an RTX PRO 6000 with the block-scaled FP8 denoiser and outer product (mx8diff12, opmfused12): OpenBind-0,
// Boltz-2 and RosettaFold3. Set as DENOISER16 is
inline bool MXFP8_MODEL = false;
// ...and one it has passed with the wide pair track's (mx8wide12, mx8grid12, mx8triout12): IntelliFold-2, Chai-1, Protenix-2 and Mol-1.
// Not OpenDDE: its mean DockQ moved by -0.009 [-0.037, +0.009]
inline bool MXFP8_TRANS_MODEL = false;     // (mx8trans12.h: those that passed with it, by default)
inline bool MXFP8_WIDE_MODEL = false;
inline bool MXFP8_GOUT_MODEL = false;      // (mx8gout12.h: those of them that passed with it)
// (the models whose denoiser may run in INT8 on an A100 with --fp8: those FoldBench has passed. diffi8.cuh active())
inline bool DIFF_I8_MODEL = false;
// (when set, keep Q and K projections in exact FP16 and run V and G in INT8 IMMA, as Boltz-2 and OpenBind-0 do)
inline bool DIFF_I8_HYB_QK = false;
// (an RTX 40 or L40S in its default mode, each model with the one form FoldBench has passed for it: the INT8 denoiser, #803, or the FP8 one, #718)
inline bool DIFF_I8_ADA_MODEL = false, DIFF_E8_ADA_MODEL = false;
inline bool DIFF_E8LT_ADA_OFF = false;       // (diffE8Lt() off on an RTX 40 or L40S: OpenBind-0, LF_DIFF_E8_OB0_SM89)
inline bool DIFF_I8_ADA_APPROX = false;      // (...and under --approx too, where it is faster than the 16-bit sums: Boltz-2)
// (opt-in, 1: OpenBind-0 on an RTX 40 or L40S with the FP8 forms on and --approx takes the e4m3 query/key/value/gate projection - the
// norm's e4m3 rows and the cuBLASLt product, the projection LF_DIFF_E8_OB0_SM89=1 has - in some transformer blocks of a sampler step and
// keeps the default step's f16 one in the others, never both in a block, by a table of noise bands, each with the 24-bit mask of the
// blocks that stay f16 (bit b: block b). Compiled in (diffusion.cuh): blocks 7 and 8 where 8 A <= tHat < 1e9 A, all 24 blocks where
// 2 A <= tHat < 8 A, blocks 0, 7 and 8 where 0 <= tHat < 2 A. LF_E8P_PLAN="HI:LO@HEX[,HI:LO@HEX...]" replaces the table, `none` is no
// block at any step (e8plan.h: the spelling, and which band is a step's). It is read once a process; a value that is not a table
// fails the job of a call the plan is on for (lfFailJob) and no other: a call the plan is off for is never failed by it.
// A call the plan is on for says its table in one line on stderr. LF_E8P_TRACE=1, read on its own: a line a step there with tHat,
// the mask asked (f16=), the blocks that took the e4m3 projection (e8=) and how the step ran (graph=: eager, capture, replay or
// refused), and a line for a call of this model on this card that the plan is off for, with the tests that turned it off.
// diffE8Lt() stays off for the model, so nothing else of the job is asked: the out, up and down sums, the attention's bias and the
// room the job plans for them are the default job's, int8 sums where that has them and its 16-bit ones where it has not (--frames, a
// redone seed group). The plan permits the projection alone (e8pE8, diffusion.cuh) and only in a step of the host's sampler loop on
// one GPU, of a fold without a 16-bit schedule (LF_DIFF_LOW16_LEVEL: mixed, full or preparation-only), a call of 64 rows or more
// (tokens times samples, what the projection needs) that neither the speculative sampler (LF_SPEC_PICARD_DIFF) nor a Hopper's loop
// graph takes, and no level that asks a block the fold's memory plan did not count; any other call of the denoiser has the default
// job's projection in every block (the plan is off), by the default job's eligibility and fallback rules.
// A fold's memory plan counts one e4m3 pack (2.25 MiB) for each block the table can give that projection at a level of
// 0 <= tHat < 1e9 A, by the lookup's own precedence: a band the earlier ones hide adds none, a level in no band all 24, all-ones
// masks over the whole span none. That span is what is counted, not a cutoff of levels: a level of 1e9 A or more is in no band of
// the compiled table and asks all 24 blocks, two of them not counted, so the plan is off for that call; a table with a band there
// that asks nothing uncounted, or `none`, stays on. The count (49.5 MiB for the compiled table, 54 for `none`) is charged where the
// planner weighs the biases a fold keeps, less the packs already resident, before the sampler knows the call's rows, path or
// levels: the charge can precede the plan's being turned off by any of those. Near a memory limit it can change the biases a job
// keeps and whether the INT8 sums are admitted, hence where their 16-bit fallback is taken: the rules are the default job's, the
// arithmetic they select there need not be. Not measured there. A pack itself is made by the first projection that asks it, and
// only when the cache does not hold it.
// A step whose mask is not the step before's retires the step graph, as a mixed schedule does: it runs eagerly, and the next
// unchanged step attempts the capture where the step graphs are on and the stage timers off (a job without the graphs or with the
// timers runs every step eagerly). A call the plan is off for has no graph retired by the plan; a mixed schedule still retires its own.
// Blocks 7 and 8 are the two whose Q and K a Hopper keeps in 16 bits at the steps ending between 8.2 and 0.08 A (LF_DIFF_QK16_WIN,
// diffqk in diffusion.cuh); that window is between two forms of the Hopper projection, this table between the two an RTX 40 or L40S has.
// LF_E8P_PLAN=1e9:0.1@000180,0.1:0@ffffff is a comparison table after Hopper's blocks and levels (a hybrid: start as on `warp-hopper`,
// 16-bit tail as on `faster`), not the default: blocks 7 and 8 f16 to 0.1 A, all 24 below; 1,324 of a 200-step fold's 4,800 block-steps f16.
// Measured on an L40, 7fz0 (177 tokens) and 8aui (896), five samples, one seed: with LF_E8P_PLAN=1e9:0@ffffff the 19 files a fold
// writes are the default build's, byte for byte, and 8aui's with --frames too. Checked with the other denoiser switches at their defaults.
// 0: compiled out)
#ifndef LF_DIFF_E8PLAN_OB0_SM89
#define LF_DIFF_E8PLAN_OB0_SM89 0
#endif
#if LF_DIFF_E8PLAN_OB0_SM89 != 0 && LF_DIFF_E8PLAN_OB0_SM89 != 1
#error "LF_DIFF_E8PLAN_OB0_SM89 must be 0 or 1"
#endif
#if LF_DIFF_E8PLAN_OB0_SM89
inline bool E8P_MODEL = false;                   // (OpenBind-0: diffdrv::setupModel)
inline LF_TLS uint32_t E8P_F16 = 0xffffffu;      // (the blocks that keep the f16 projection: the running step's, all 24 outside a step of the plan's fold)
inline LF_TLS uint32_t E8P_RAN = 0;              // (bit b: block b took the e4m3 projection since the sampler cleared this; bit 24: the blocks ran on the host)
#endif
// bf16 MMAs: Ampere on, but not a T4's build run on a newer card, where they are compiled out
inline bool bf16Kernels() {
  static const bool on = [] { cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, fp8ProbeK)); return a.ptxVersion >= 80; }();
  return on;
}
// The pair attention's queries e4m3 out of the projection (fusedtriangle.cuh's GridQ8): compiled for sm_120 and sm_89 alone, so
// asked of the code this card runs. --define=LF_GRID_Q8=0: f16 queries
#ifndef LF_GRID_Q8
#define LF_GRID_Q8 1
#endif
// ...under --approx too (gridIn8hSm12K/gridInK, flash8hSm12K). -DLF_GRID_Q8H=0: f16 there
#ifndef LF_GRID_Q8H
#define LF_GRID_Q8H 1
#endif
#ifndef LF_GRID_Q8H_SM89
#define LF_GRID_Q8H_SM89 1
#endif
#ifndef LF_GRID_Q8_SM89
#define LF_GRID_Q8_SM89 1
#endif
#ifndef LF_GRID_Q8_SM121
#define LF_GRID_Q8_SM121 0
#endif
#include "grid_qg_pack.h"
#if LF_GRID_Q8 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_GRID_Q8_SM121 && __CUDA_ARCH__ == 1210) || (LF_GRID_Q8_SM89 && __CUDA_ARCH__ == 890))
#define LF_GRID_Q8_DEVICE 1
#else
#define LF_GRID_Q8_DEVICE 0
#endif
// A later GPU can JIT an older PTX image. Record which Q8 path was compiled
// in that image, including the distinction needed by LF_GRID_Q8H_SM89.
// Empty probes have no useful register count. The launch bound is the tag.
#if LF_GRID_Q8_DEVICE && __CUDA_ARCH__ == 890
LF_PROBE_FN void __launch_bounds__(32) gridQ8ProbeK() LF_PROBE_BODY
#elif LF_GRID_Q8_DEVICE && __CUDA_ARCH__ == 1210
LF_PROBE_FN void __launch_bounds__(96) gridQ8ProbeK() LF_PROBE_BODY
#elif LF_GRID_Q8_DEVICE
LF_PROBE_FN void __launch_bounds__(64) gridQ8ProbeK() LF_PROBE_BODY
#else
LF_PROBE_FN void __launch_bounds__(128) gridQ8ProbeK() LF_PROBE_BODY
#endif
inline int gridQ8Image() {
  static LF_TLS const int tag = [] {
    cudaFuncAttributes a{};
    CK(cudaFuncGetAttributes(&a, gridQ8ProbeK));
    return a.maxThreadsPerBlock;
  }();
  return tag;
}
inline bool gridQ8hBuilt() {
  return LF_GRID_Q8 && LF_GRID_Q8H && (gridQ8Image() == 64 ||
         (LF_GRID_Q8_SM89 && LF_GRID_Q8H_SM89 && gridQ8Image() == 32));
}
inline bool gridQ8Built() {
  return LF_GRID_Q8 && (gridQ8Image() == 64 ||
         (LF_GRID_Q8_SM121 && gridQ8Image() == 96) ||
         (LF_GRID_Q8_SM89 && gridQ8Image() == 32));
}

#ifndef LF_GRID_F32_APPROX_SM12
#define LF_GRID_F32_APPROX_SM12 1
#endif
#ifndef LF_GRID_F32_APPROX_SM89
#define LF_GRID_F32_APPROX_SM89 1
#endif
#ifndef LF_GRID_F32_APPROX_SM89_MAX_N
#define LF_GRID_F32_APPROX_SM89_MAX_N 767
#endif
// A live SM120 selector uses the companion grid path of its scored arm.
// Set only after both kernel images are checked. Cleared by the group guard.
inline LF_TLS int SEER_SM12_GRID_N = -1;
// Local choice for FP8 pair attention. Leave the job's approximation
// level alone for triangles, transitions, OPM and the denoiser.
// Use the full token count, including when processing a subset of rows.
// With at least 128 Ada SMs, the FP32 BFW path starts at 768 tokens.
inline bool gridFp8Approx(int pairC, int n) {
  return lfmath::allowApprox() && !(pairC == 128 &&
         ((LF_GRID_F32_APPROX_SM12 && ccOf() == 120 && n != SEER_SM12_GRID_N) ||
          (LF_GRID_F32_APPROX_SM89 && ccOf() == 89 && n <= LF_GRID_F32_APPROX_SM89_MAX_N)));
}
// The most each scratch buffer (a shared slot by its slot) has been asked for since the fold's trunk began - what a
// recycle pass captured after those passes must find already there (sizeScratchForCapture)
inline LF_TLS std::map<std::string, size_t> SCRATCH_ASKED;
inline LF_TLS bool SCRATCH_DIRECT = false;     // (AF3: a fold on its short-of-room paths - scratchNamed)
// (fatal false: a refusal returns null and leaves the slot empty, for a caller that can ask for less)
LF_ONCE_O void* scratchNamedBytes(const std::string& name, size_t n, size_t size, bool fatal)
#if LF_BODY_O
{     // (n elements of `size` bytes)
  { size_t& most = SCRATCH_ASKED[name]; most = std::max(most, std::max<size_t>(n, 1) * size); }
  auto& [p, have] = SCRATCH[name];
  if (have < n * size) {
    // (from the pool, stream-ordered - and freed only after the device is idle, as cudaFree was: the frame tap's
    // copies read scratch on a stream of their own. Never inside a capture, where a pool allocation would become
    // the graph's own; a recycle pass is captured once every buffer is sized)
    size_t bytes = std::max<size_t>(n, 1) * size;
    cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
    if (p && capturing != cudaStreamCaptureStatusNone) {     // (the pass before the capture should have sized it)
      std::string wanted;     // (a shared slot: the buffers it stands for)
      for (auto& [buf, k] : SHARED_SLOT) if (name == "slot." + std::to_string(k)) wanted += (wanted.empty() ? " (" : " ") + buf;
      if (!wanted.empty()) wanted += ")";
      fprintf(stderr, "scratch %s%s grows inside a graph capture (%zu -> %zu bytes): the pass before it did not size it\n",
              name.c_str(), wanted.c_str(), have, bytes);
      fflush(stderr); _exit(1);
    }
    if (p) { CK(lfDeviceSynchronize()); scratchFree(p); p = nullptr; }
    // (on a card short of room a large buffer comes from the card itself, not the pool: given back it is the card's
    // again whole, where the pool's idle pages lay among live blocks in pieces - 1,536 tokens with 11.3 GiB of an A100
    // free ran out at 0.60 GB with 5.2 GB of the pool idle)
    const bool direct = SCRATCH_DIRECT && bytes >= ((size_t)64 << 20);
    cudaError_t e = capturing != cudaStreamCaptureStatusNone ? lfMalloc(&p, bytes)
                  : direct ? pages::take(&p, bytes) : cudaMallocFromPoolAsync(&p, bytes, scratchPool(), STREAM);
    if (e != cudaSuccess && capturing == cudaStreamCaptureStatusNone) {     // (fragmented idle pages: trimmed, asked again)
      cudaGetLastError(); trimPool(); pages::trim();
      e = direct ? pages::take(&p, bytes) : cudaMallocFromPoolAsync(&p, bytes, scratchPool(), STREAM);
    }
    // ...and from the card itself where the pool still refuses: a pool's refusal is not the card's. rosettafold3 at 3,060
    // tokens, the template stack's transition: the pool (21.8 GB reserved, 16.1 used, its idle pages among live blocks)
    // would not grow by 4.79 GB with 18.3 GB of the card free - a cudaMalloc of it, or a fresh pool's, succeeded. (A
    // scratch buffer is given back with cudaFreeAsync, which frees a cudaMalloc'd one as well, as the capture's above.)
    if (e != cudaSuccess && capturing == cudaStreamCaptureStatusNone) { cudaGetLastError(); e = devMalloc(&p, bytes); }
    if (e != cudaSuccess && !fatal) { cudaGetLastError(); have = 0; return nullptr; }
    if (e != cudaSuccess) {
      size_t held = 0; for (auto& [k, v] : SCRATCH) held += v.second;
      size_t freeB, totalB; deviceMemInfo(&freeB, &totalB);
      std::string wanted;     // (a shared slot: the buffers it stands for)
      for (auto& [buf, k] : SHARED_SLOT) if (name == "slot." + std::to_string(k)) wanted += (wanted.empty() ? " (" : " ") + buf;
      if (!wanted.empty()) wanted += ")";
      fprintf(stderr, "out of device memory: scratch %s%s wants %.2f GB; scratch holds %.2f GB, %.2f of %.2f GB free, %.2f of "
              "it the pool's idle pages (%s)\n", name.c_str(), wanted.c_str(), n * size / 1e9, held / 1e9, freeB / 1e9,
              totalB / 1e9, poolIdle() / 1e9, cudaGetErrorString(e));
      std::vector<std::pair<size_t, std::string>> big;
      for (auto& [k, v] : SCRATCH) big.push_back({v.second, k});
      std::sort(big.rbegin(), big.rend());
      for (size_t i = 0; i < big.size() && i < 12; ++i) {
        std::string who;     // (a shared slot: the buffers it stands for)
        for (auto& [buf, k] : SHARED_SLOT) if (big[i].second == "slot." + std::to_string(k)) who += (who.empty() ? "  (" : " ") + buf;
        fprintf(stderr, "  %8.2f GB  %s%s\n", big[i].first / 1e9, big[i].second.c_str(), who.empty() ? "" : (who + ")").c_str());
      }
      lfExit(1);
    }
    have = n * size;
    ++MEM_GEN;
  }
  return p;
}
#else
;
#endif
template <class T> T* scratchNamed(const std::string& name, size_t n, bool fatal = true) {
  return (T*)scratchNamedBytes(name, n, sizeof(T), fatal);
}
// SHARED SCRATCH (bindcraft2's "donation", native/common.cuh there): the trunk's modules run one after another, so the
// large buffers of one (the triangle multiplication's) are dead while another (the triangle attention's) runs - yet each
// held its own, 14.7 GB of scratch at 1,500 tokens where the largest module wants ~5. A large buffer of a FAMILY below
// is aliased, once and for the process, to a shared slot ("slot.<k>", ordinary named scratch) that no other buffer of
// its family holds: buffers of one family never meet, buffers of two may share bytes. Small buffers stay private (the
// ones written once and relied on).
// 🔴 A NEW LARGE BUFFER IN A FAMILY IS A CLAIM ABOUT ITS LIFETIME, AND THE PROOF IS A SCRIBBLE: fill every slot at each
// change of family (but those of a family nested with either side) and require a fold bit-identical to the unshared
// build - also with every buffer over 64 KB shared, which stands in for a long fold. The instrument is a COMPILE-TIME
// switch of a test build, never of the shipped one (no environment variable, no flag): build.sh --define=
// LF_SCRATCH_PROOF=<mode>, and dev/scratch_proof.py builds the three and compares their folds, cold and served -
//   LF_SCRATCH_PROOF=0   the unshared control: no buffer takes a slot, whatever the port's families
//   LF_SCRATCH_PROOF=1   the scribble: every slot filled with LF_SCRIBBLE_PATTERN (0x5A) at each change of family
//   LF_SCRATCH_PROOF=2   the scribble with every buffer of a family over 64 KB shared (SHARED_MIN), a long fold's
//                        sharing on a short one
// (and -DLF_SCRIBBLE_LOG prints each buffer as it takes a slot, =2 each change of family too; -DLF_SCRATCH_PROOF_FAMILIES='"tri.,ftr."' shares only those
// families, scribbled at every other family's turn - the bisection that names a family whose claim fails). The bisection of the family list that found every rule below
// and in each port's main was 872a136's common.cuh; this is its instrument, its env knobs made defines.
// The families are each PORT's (its main sets them, none by default): AF2 and ESMFold2 compile this file and use the
// same prefixes with other lifetimes, so a port shares only what its own scribbled folds have proved.
inline LF_TLS std::vector<std::string> SHARED_FAMILIES;
// ...and (outer, inner): a family whose buffers stay live AROUND another's turns never shares a slot with it - AF3's
// template stack holds tmpl.* while its blocks run the triangle, attention and transition modules (a fold that moved)
inline LF_TLS std::vector<std::pair<std::string, std::string>> SHARED_NESTED;
inline bool nested(const std::string& a, const std::string& b) {
  for (auto& [o, i] : SHARED_NESTED) if ((a == o && b == i) || (a == i && b == o)) return true;
  return false;
}
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF == 2
inline const size_t SHARED_MIN = (size_t)64 << 10;   // (the stress build: a long fold's sharing on a short one)
#else
inline const size_t SHARED_MIN = (size_t)32 << 20;
#endif
inline LF_TLS std::vector<std::vector<std::string>> SLOT_FAMILIES;   // the families holding each slot
inline LF_TLS std::vector<size_t> SLOT_MOST;                         // the most each slot has been asked for
inline const char* sharedFamily(const std::string& name, size_t bytes) {
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF == 0
  (void)name; (void)bytes; return nullptr;            // (the unshared control build)
#endif
  if (name == "tri.fp8ws") return nullptr;            // (asked for while its operands are live, under any port's family: private)
  for (const std::string& f : SHARED_FAMILIES)
    if (!name.compare(0, f.size(), f)) return SHARED_SLOT.count(name) || bytes >= SHARED_MIN ? f.c_str() : nullptr;
  return nullptr;
}
LF_ONCE_O std::string sharedSlot(const std::string& name, const char* family, size_t bytes)
#if LF_BODY_O
{
  auto it = SHARED_SLOT.find(name);
  int k = -1;
  if (it != SHARED_SLOT.end()) k = it->second;
  else {
    if (SCRATCH.count(name)) releaseScratch({ name.c_str() });     // (private while it was small)
    // best fit: the smallest slot that holds it already, else the largest (grown the least), else a new one
    for (int j = 0; j < (int)SLOT_MOST.size(); ++j) {
      bool mine = false; for (auto& f : SLOT_FAMILIES[j]) if (f == family || nested(f, family)) mine = true;
      if (mine) continue;
      if (k < 0) { k = j; continue; }
      const bool fitsJ = SLOT_MOST[j] >= bytes, fitsK = SLOT_MOST[k] >= bytes;
      if (fitsJ != fitsK ? fitsJ : fitsJ ? SLOT_MOST[j] < SLOT_MOST[k] : SLOT_MOST[j] > SLOT_MOST[k]) k = j;
    }
    if (k < 0) { k = (int)SLOT_MOST.size(); SLOT_MOST.push_back(0); SLOT_FAMILIES.push_back({}); }
    SLOT_FAMILIES[k].push_back(family);
    SHARED_SLOT[name] = k;
    // Future scratch() requests for this name use the slot, including smaller ones during capture.
    SCRATCH_ASKED.erase(name);
#ifdef LF_SCRIBBLE_LOG
    fprintf(stderr, "slot.%d <- %s (%.1f MB)\n", k, name.c_str(), bytes / 1e6);   // (the proof build's: what took a slot)
#endif
  }
  SLOT_MOST[k] = std::max(SLOT_MOST[k], bytes);
  return "slot." + std::to_string(k);
}
#else
;
#endif
// the pad of C planes [Lp][Lp] past their L x L corner, zeroed at every use: a pad "written once" is another family's
// data as soon as its bytes are shared (AF2's 700-residue multimer folded wrong on one), and two strided memsets cost
// nothing beside the products they pad
inline void zeroPlanePad(half* x, int L, int Lp, int C) {
  if (Lp == L) return;
  const size_t e = sizeof(half);
  CK(cudaMemset2DAsync(x + L, (size_t)Lp * e, 0, (size_t)(Lp - L) * e, (size_t)C * Lp, STREAM));                // columns
  CK(cudaMemset2DAsync(x + (size_t)L * Lp, (size_t)Lp * Lp * e, 0, (size_t)(Lp - L) * Lp * e, (size_t)C, STREAM)); // rows
}
// 🔴 Before a recycle pass is captured: every buffer the last eager recycle pass asked for, held at the most it asked of
// it (SCRATCH_ASKED, cleared before that pass) - a capture can neither grow nor make one. Where a stage gives its
// buffers back mid-pass (the grid attention's chunks, on a card with room for the ordinary paths but not their whole
// forms) a shared slot was freed and re-grown smaller by the next family to take it, so the pass ended holding
// p16.tmp's slot at tr.wide's 1.5 MB chunk and the capture's first ask for 33.5 MB killed a 256-token fold with
// 5.8-7.7 GiB of a 40 GB A100 free, where 5.1 GiB (every big-input path) and 8.9 (the whole forms) both folded; and
// a private one given back inside the capture could not be made again. False where the card cannot hold them all at
// once: the passes run eagerly, giving back as they go
inline bool sizeScratchForCapture(bool (*allReady)(bool) = nullptr) {
  std::vector<std::pair<void*, size_t>*> restored;
  bool ok = true;
  for (auto& [name, most] : SCRATCH_ASKED) {
    auto it = SCRATCH.find(name);
    if (it != SCRATCH.end() && it->second.second >= most) continue;
    const bool wasEmpty = it == SCRATCH.end() || !it->second.first;
    if (!scratchNamed<char>(name, most, false)) { ok = false; break; }
    if (wasEmpty) restored.push_back(&SCRATCH.at(name));
  }
  // Every shard votes even after a local failure. If a peer cannot capture,
  // give back the previously empty slots on the ranks that could, too.
  if (allReady) ok = allReady(ok);
  if (!ok && !restored.empty()) {
    CK(lfDeviceSynchronize()); ++SCRATCH_RELEASES; ++MEM_GEN;
    for (auto* entry : restored) { scratchFree(entry->first); *entry = {nullptr, 0}; }
    pages::keepCardFree();
  }
  return ok;
}
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
#ifndef LF_SCRIBBLE_PATTERN
#define LF_SCRIBBLE_PATTERN 0x5A
#endif
inline LF_TLS const char* SCRIBBLE_LAST = nullptr;   // the family that last took a slot (one for every T)
// the scribble: at each change of family every slot is filled, but those of a family nested with either side (nested
// families interleave - AF2's multimer template and template attention each survive the other's turns). In a graph
// capture the fill is captured too, so a replayed pass scribbles where the eager one did
inline void scribbleSlots(const char* family, const std::string& name) {
  if (family == SCRIBBLE_LAST) return;
#if defined(LF_SCRIBBLE_LOG) && LF_SCRIBBLE_LOG >= 2
  fprintf(stderr, "switch %s -> %s at %s\n", SCRIBBLE_LAST ? SCRIBBLE_LAST : "-", family, name.c_str());
#else
  (void)name;
#endif
  for (auto& [k, v] : SCRATCH) {
    if (k.compare(0, 5, "slot.") || !v.first) continue;
    bool open = false;
    for (auto& f : SLOT_FAMILIES[atoi(k.c_str() + 5)]) if (nested(f, family) || (SCRIBBLE_LAST && nested(f, SCRIBBLE_LAST))) open = true;
    if (!open) CK(cudaMemsetAsync(v.first, LF_SCRIBBLE_PATTERN, v.second, STREAM));
  }
  SCRIBBLE_LAST = family;
}
#endif
// Every scratch buffer given back, and which names share a slot forgotten: the map is made in the order a process first asks for its large
// buffers, so a long job after a short one held its scratch otherwise than alone, and sized its chunks by another free figure (CODEX).
// Between jobs only: no graph may be left that names a buffer
inline void forgetScratch() {
  releaseScratch();
  SHARED_SLOT.clear(); SLOT_CAPTURED.clear(); SLOT_FAMILIES.clear(); SLOT_MOST.clear(); SCRATCH_ASKED.clear();
  SCRATCH_DIRECT = false;
}
// a prefix on every scratch name, the buffers private (no shared slot): work on a second stream beside the main one's
// (trunk.cuh's single track, merge review R51; ESMFold2's samples walked together, ef2/src/sampler.cuh's sampleMany -
// a slot's families take turns on ONE stream, and a buffer live on a second stream at the same time could be any of
// them). SCRATCH_TALLY, where set, is told every buffer asked for and its bytes
inline LF_TLS const char* SCRATCH_NS = nullptr;
inline LF_TLS std::map<std::string, size_t>* SCRATCH_TALLY = nullptr;
LF_ONCE_O void* scratchBytes(const std::string& name, size_t n, size_t size, bool fatal)
#if LF_BODY_O
{
  if (SCRATCH_NS) return scratchNamedBytes(SCRATCH_NS + name, n, size, fatal);
  if (SCRATCH_TALLY) { size_t& most = (*SCRATCH_TALLY)[name]; most = std::max(most, std::max<size_t>(n, 1) * size); }
  const char* family = sharedFamily(name, n * size);
  if (!family) return scratchNamedBytes(name, n, size, fatal);
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
  scribbleSlots(family, name);
#endif
#ifdef LF_SCRATCH_PROOF_FAMILIES
  // (the bisection: only these families share - and are scribbled at every other family's turn; the rest stay private)
  static const std::string proving = std::string(",") + LF_SCRATCH_PROOF_FAMILIES + ",";
  if (proving.find("," + std::string(family) + ",") == std::string::npos) return scratchNamedBytes(name, n, size, fatal);
#endif
  const std::string slot = sharedSlot(name, family, n * size);
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) SLOT_CAPTURED.insert(SHARED_SLOT[name]);
  return scratchNamedBytes(slot, n, size, fatal);
}
#else
;
#endif
template <class T> T* scratch(const std::string& name, size_t n, bool fatal = true) { return (T*)scratchBytes(name, n, sizeof(T), fatal); }

// The process's end once its outputs are written: flushed first. (std::exit, not _exit: _exit measured no
// faster - the time is the driver's release of the device, which --detach-output takes off a caller's
// clock - and it skipped the atexit reports.)
[[noreturn]] inline void finish(int rc) {
  fflush(stdout); fflush(stderr);
  std::exit(rc);
}
// --serve=DIR: the process stays up, its weights resident, folding each job dropped in DIR - a cold fold is
// mostly start-up (the CUDA context, the weight upload, the kernels' first launches) and this pays it once.
// A job is DIR/<id>.job, renamed into place: its first line the input's directory, then one flag a line;
// its output goes to <id>.log and its exit status to <id>.done (renamed into place). Jobs run in name
// order; one whose first line reads "quit" stops the server. `fold(input, flags)` returns the exit status.
LF_ONCE_O void serveJobs(const std::string& dir, const char* name,
                      const std::function<int(const std::string&, const std::vector<std::string>&)>& fold,
                      bool made = false)
#if LF_BODY_O
{     // (made: the directory exists already - this process's own --batch queue)
  printf("%s: serving %s\n", name, dir.c_str()); fflush(stdout);
  // (a --batch's queue is under /dev/shm, emptied when the user's last login session closes: said, where the answer's null file was a segfault)
  auto gone = [&] { fprintf(stderr, "%s: the job queue %s was removed; the structures already written are complete\n", name, dir.c_str()); lfExit(1); };
  bool seen = made;
  for (;;) {
    std::string id;
    DIR* d = opendir(dir.c_str());
    if (!d && seen && errno == ENOENT) gone();
    if (d) {
      seen = true;
      std::vector<std::string> jobs;
      while (dirent* e = readdir(d)) {
        std::string file = e->d_name;
        if (file.size() > 4 && file.substr(file.size() - 4) == ".job") jobs.push_back(file.substr(0, file.size() - 4));
      }
      closedir(d);
      if (!jobs.empty()) { std::sort(jobs.begin(), jobs.end()); id = jobs[0]; }
    }
    if (id.empty()) { usleep(2000); continue; }
    std::string base = dir + "/" + id;
    errno = 0;
    std::ifstream job(base + ".job");
    const int jobErr = job.is_open() ? 0 : errno;
    std::string input, line; std::getline(job, input);
    std::vector<std::string> flags; while (std::getline(job, line)) if (!line.empty()) flags.push_back(line);
    job.close();
    // a job is this server's once its file is removed: one left in place would be folded again and again, ahead of every other. (Gone
    // already: its client took it back, or another server has it.) A job that cannot be read or removed ends the server, by name
    const int takeErr = jobErr ? jobErr : unlink((base + ".job").c_str()) != 0 ? errno : 0;
    if (takeErr == ENOENT) continue;
    if (takeErr) {
      fprintf(stderr, "Error: cannot %s %s.job: %s\n", jobErr ? "read" : "remove", base.c_str(), strerror(takeErr));
      lfdone::path = base + ".done"; lfExit(1);
    }
    if (input == "quit") { printf("%s: stopped\n", name); return; }
    fflush(stdout); fflush(stderr);
    int code;
    // (a job whose log cannot be written is not folded: it would report success with nothing said)
    auto noLog = [&] { fprintf(stderr, "Error: cannot write %s.log: %s\n", base.c_str(), strerror(errno)); return 1; };
    lfdone::path = base + ".done";    // (a fatal error writes it: lfExit)
    SHORT_PAIR_OWN = 0;                // (every port: a job's own room, never its predecessor's - shortPair)
    ROOM_ANSWERED.clear();             // A capture may replay only this job's eager room checks.
    auto runFold = [&]() {
      try { return fold(input, flags); }
      catch (const JobFailure& e) { fprintf(stderr, "%s\n", e.what()); return e.code; }
      catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); return 1; }
    };
    if (lfio::perThread) {             // (--multi: this thread's lines to its job's log; the others' stay theirs)
      if (FILE* log = fopen((base + ".log").c_str(), "w")) {
        lfio::log = log;
        code = runFold();
        fclose(log); lfio::log = nullptr;
      } else code = noLog();
      CK(cudaStreamSynchronize(STREAM));    // (its own stream: a device-wide sync would wait on the other threads' folds)
    } else {
      const int log = open((base + ".log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (log < 0) code = noLog();
      else {
        int saved = dup(1), savedErr = dup(2);
        dup2(log, 1); dup2(log, 2); close(log);
        lfdone::log = base + ".log"; lfdone::console = savedErr;
        code = runFold();
        lfdone::console = -1;
        fflush(stdout); fflush(stderr); dup2(saved, 1); dup2(savedErr, 2); close(saved); close(savedErr);
      }
      CK(lfDeviceSynchronize());
    }
    lfdone::path.clear();
    FILE* df = fopen((base + ".done.tmp").c_str(), "w");
    if (!df && errno == ENOENT) gone();
    const bool wrote = df && fprintf(df, "%d\n", code) > 0;
    if (!(df && fclose(df) == 0 && wrote && rename((base + ".done.tmp").c_str(), (base + ".done").c_str()) == 0)) {
      fprintf(stderr, "Error: cannot write %s.done: %s\n", base.c_str(), strerror(errno)); lfExit(1);
    }
  }
}
#else
;
#endif
// --mem: device memory in use at a phase boundary, and the largest scratch buffers
inline void memReport(const char* at) {
  if (!proc().mem) return;
  cudaStreamCaptureStatus capturing;                 // (a recycle pass being captured: no sync there)
  CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  CK(lfDeviceSynchronize()); size_t fr, tot; deviceMemInfo(&fr, &tot);     // (the pool's idle pages not "in use")
  size_t held = 0; std::vector<std::pair<size_t, std::string>> big;
  for (auto& [k, v] : SCRATCH) { held += v.second; if (v.second) big.push_back({v.second, k}); }
  std::sort(big.rbegin(), big.rend());
  printf("  memory %-22s %6.2f GB in use, scratch %.2f:", at, (tot - fr) / 1e9, held / 1e9);
  for (size_t i = 0; i < big.size() && i < 6; ++i) printf(" %s %.2f", big[i].second.c_str(), big[i].first / 1e9);
  printf("\n");
}
// Shared memory a block may take: the device's opt-in limit (227 KB on an A100, 64 KB on a T4).
// A fused path that would need more asks fitsSmem() and takes its unfused path; smemAttr() refuses, naming the kernel, rather than
// letting a launch fail with "invalid argument".
inline size_t smemLimit() {
  static LF_TLS size_t limit = [] {
    int dev = 0, v = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return (size_t)v;
  }();
  return limit;
}
inline bool fitsSmem(size_t bytes) { return bytes <= smemLimit(); }
LF_ONCE_O void smemAttrPtr(const void* kernel, size_t bytes, const char* name)
#if LF_BODY_O
{
  if (!fitsSmem(bytes)) {
    fprintf(stderr, "%s wants %zu bytes of shared memory a block; this device allows %zu (a fused path missing its fitsSmem check)\n",
            name, bytes, smemLimit());
    fflush(stderr); _exit(1);    // (_exit: a background upload thread may still be running)
  }
  // 🔴 RAISED, NEVER LOWERED: the attribute is the KERNEL's, process-wide, and two launchers may share one instantiation
  // with different shared memory, each setting it once behind its own static flag - af2's lnQkvg64 and af3's
  // gridInRaw<64> both launch gridInK<64, 256, 8, float, 64>. Set to the last asker's, a warm-up without a template (the
  // extra stack's lnQkvg64 first) then a fold with one (the template stack's grid attention lowering it) left every
  // lnQkvg64 launch failing with "invalid argument", unchecked: the extra stack's q/k/v/gate all zeros, the MSA drifting
  // until block 3 overflowed f16 - pTM 0.0000 and a cuBLAS error on 5CAJ with a searched alignment and template through
  // the worker (whose server always warms), since 2f2d1eb2. The lock: --multi's threads share the attribute too
  static std::mutex SMEM_ATTR_MU;
  std::lock_guard<std::mutex> hold(SMEM_ATTR_MU);
  cudaFuncAttributes now{};
  CK(cudaFuncGetAttributes(&now, kernel));
  if ((size_t)now.maxDynamicSharedSizeBytes < bytes)
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}
#else
;
#endif
template <class K> void smemAttrNamed(K kernel, size_t bytes, const char* name) { smemAttrPtr((const void*)kernel, bytes, name); }
#define smemAttr(kernel, bytes) smemAttrNamed(kernel, (size_t)(bytes), #kernel)
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void toHalfK(const float* __restrict__ x, half* __restrict__ y, size_t n);
#else
__global__ void toHalfK(const float* __restrict__ x, half* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)y & 7) == 0)) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(x) + t);
      half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
      reinterpret_cast<uint2*>(y)[t] = u;
    }
    return;
  }
  if (t < n) y[t] = __float2half(x[t]);
}
#else
;
#endif
#endif
inline unsigned blocks(size_t n, int t = 256) { return (unsigned)((n + t - 1) / t); }

// Weights: device copies made on first use, f32 and (on request) f16.
// every weight derived from the device copies forgotten - f16 mirrors and copies, weights built on the
// device - after a warm-up that ran while a copy was still arriving (M.uploadAsync): they are rebuilt
// from the finished copy on their next use. A port's own caches of derived weights register here.
// (Not for af3 as it stands: TCACHE folds its conditioning weights once per process and keeps
// the names, and OpenDDE's structural.cuh registers VIEWS into a file's copy, which this would free.)
inline LF_TLS std::vector<std::function<void()>> FORGET_HOOKS;   // (each --multi thread's hooks clear its own caches)
namespace fl90 {
inline uint8_t* v8tScratch(size_t need) {
  static LF_TLS uint8_t* buf = nullptr;
  static LF_TLS size_t cap = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { if (buf) { CK(lfFree(buf)); buf = nullptr; cap = 0; ++MEM_GEN; } });
    hooked = true;
  }
  if (need > cap && !capturingNow()) {
    uint8_t* nb = nullptr;
    if (lfMalloc(&nb, need) == cudaSuccess) {
      if (buf) CK(lfFree(buf));
      buf = nb; cap = need; ++MEM_GEN;
    } else {
      cudaGetLastError();
    }
  }
  return need <= cap ? buf : nullptr;
}
}
// a test build (build.sh --define=LF_E8_SAT=1) counts the e4m3 bytes at the format's ceiling (+-448: 0x7E / 0xFE) of each
// site that calls e8Sat, on the device, and prints them at the end of a fold; the shipped binary has neither
#ifndef LF_E8_SAT
#define LF_E8_SAT 0
#endif
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void e8SatK(const uint8_t* __restrict__ p, size_t n, unsigned long long* __restrict__ out, size_t plane, size_t rowLen, size_t liveRows);
#else
__global__ void e8SatK(const uint8_t* __restrict__ p, size_t n, unsigned long long* __restrict__ out, size_t plane, size_t rowLen, size_t liveRows)
#if LF_OWN(0)
{
  unsigned long long c = 0, t = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    if (plane && (i % plane) / rowLen >= liveRows) continue;
    ++t; c += ((p[i] & 0x7Fu) == 0x7Eu);
  }
  if (c) atomicAdd(out, c);
  if (t) atomicAdd(out + 1, t);
}
#else
;
#endif
#endif
inline std::map<std::string, unsigned long long*>& e8SatSites() { static LF_TLS std::map<std::string, unsigned long long*> m; return m; }
inline bool e8SatOn() { return LF_E8_SAT; }
inline void e8Sat(const char* site, const void* p, size_t n, size_t plane = 0, size_t rowLen = 1, size_t liveRows = 0) {
  if (!e8SatOn() || !p || !n) return;
  unsigned long long*& d = e8SatSites()[site];
  if (!d) { CK(keptMalloc(&d, 16)); CK(cudaMemsetAsync(d, 0, 16, STREAM)); }
  e8SatK<<<(unsigned)std::min<size_t>((n + 255) / 256, 4096), 256, 0, STREAM>>>(reinterpret_cast<const uint8_t*>(p), n, d, plane, rowLen, liveRows);
}
inline void e8SatReport() {
  if (!e8SatOn()) return;
  CK(cudaStreamSynchronize(STREAM));
  for (auto& [site, d] : e8SatSites()) {
    unsigned long long v[2] = { 0, 0 };
    CK(cudaMemcpy(v, d, 16, cudaMemcpyDeviceToHost));
    fprintf(stderr, "e8sat %-44s %12llu of %14llu bytes at the ceiling (%.3g ppm)%s\n", site.c_str(), v[0], v[1], v[1] ? 1e6 * (double)v[0] / (double)v[1] : 0.0,
            v[0] ? "  <-- CLIPPED" : "");
    CK(cudaMemsetAsync(d, 0, 16, STREAM));
  }
}
// A packed s8 weight by name or Wout pointer, forgotten with the derived weights.
// A graph may be discarded without ever running its pack. Keep the address, but
// only reuse the contents after an eager enqueue on the reader's stream.
template <class Key, class Pack> inline const unsigned char* i8Packed(const Key& key, size_t bytes, Pack&& pack) {
  struct Entry { unsigned char* d = nullptr; bool eager = false; };
  static LF_TLS std::map<Key, Entry> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) if (v.d) CK(cudaFreeAsync(v.d, STREAM)); made.clear(); });
    hooked = true;
  }
  auto& entry = made[key];
  if (!entry.d) CK(keptMalloc(&entry.d, bytes));
  if (!entry.eager) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    pack(entry.d);
    CK(cudaGetLastError());
    entry.eager = cap == cudaStreamCaptureStatusNone;
  }
  return entry.d;
}
// (an SM that holds `blocksAnSm` blocks of `bytes` shared memory each: an A100's 164 KB, not an sm_86 card's 100)
inline bool smHolds(int blocksAnSm, size_t bytes) {
  static const int perSm = [] { int dev = 0, v = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev)); return v; }();
  return (size_t)perSm >= blocksAnSm * (bytes + 1024);
}
inline LF_TLS std::map<std::string, float*> WF;
inline LF_TLS std::map<std::string, half*> WH;
inline LF_TLS std::map<std::string, size_t> WLEN;
// a weight built on the device (the folded conditioning projections), under a name W() serves
inline void deviceWeight(const std::string& k, float* p, size_t n);
inline bool hasW(const std::string& k) { return M.has(k) || WLEN.count(k); }
inline size_t lenW(const std::string& k) {
  auto it = WLEN.find(k);
  return it != WLEN.end() && !M.has(k) ? it->second : M.len(k);
}
// A weight concatenated along its output columns (concatColumns): each part (C, width) row-major
// (in, out), or stored (width, C) if `transposed`; a part with no name is zero columns.
struct Part { std::string name; int width; bool transposed; };
// ...and how each was built, so its f32 copy can be given back once its f16 one exists (Wh) and built
// again, exactly, by a later W() - the fast path reads only the f16 one
inline LF_TLS std::map<std::string, std::pair<int, std::vector<Part>>> CONCAT;
inline LF_TLS std::vector<float*> CONCAT_FREE;
inline LF_TLS std::set<float*> CONCAT_POOL;
// the f32 copies Wh() queued, given back (one drain for all of them; at a phase boundary)
inline void releaseConcatCopies() {
  if (CONCAT_FREE.empty()) return;
  CK(lfDeviceSynchronize());
  for (float* p : CONCAT_FREE) CK(lfFree(p));
  CONCAT_FREE.clear(); ++MEM_GEN;
}
LF_ONCE_O void buildConcat(const std::string& key);
LF_ONCE_O const float* W(const std::string& k)
#if LF_BODY_O
{
  auto it = WF.find(k);
  if (it != WF.end()) return it->second;
  if (CONCAT.count(k)) { buildConcat(k); return WF[k]; }
  WLEN[k] = M.len(k);
  return WF[k] = const_cast<float*>(M.dev(k));
}
#else
;
#endif
inline void deviceWeight(const std::string& k, float* p, size_t n) { WF[k] = p; WLEN[k] = n; }
// ...or a name for a piece of a weight that something else owns: forgotten with the rest, never freed
inline LF_TLS std::set<std::string> WF_VIEW;
inline void viewWeight(const std::string& k, const float* p, size_t n) { deviceWeight(k, const_cast<float*>(p), n); WF_VIEW.insert(k); }
// The concatenation on the device from its copies of the parts. concatColumns returns `key`, under
// which W()/Wh() serve the (C, sum of widths) result.
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void transposeIntoK(const float* src, float* dst, int C, int width, size_t ld);
#else
__global__ void transposeIntoK(const float* src, float* dst, int C, int width, size_t ld)
#if LF_OWN(0)
{   // dst[c][o] = src[o][c]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * width) return;
  int c = (int)(t / width), o = (int)(t % width);
  dst[c * ld + o] = src[(size_t)o * C + c];
}
#else
;
#endif
#endif
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void transposeIntoHK(const half* src, half* dst, int C, int width, size_t ld);
#else
__global__ void transposeIntoHK(const half* src, half* dst, int C, int width, size_t ld)
#if LF_OWN(0)
{   // dst[c][o] = src[o][c]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * width) return;
  int c = (int)(t / width), o = (int)(t % width);
  dst[c * ld + o] = src[(size_t)o * C + c];
}
#else
;
#endif
#endif
template <class T>
struct ConcatSpec {
  const T* src[4];
  int off[4], width[4], tr[4];
  int np, C, total;
};
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void __launch_bounds__(256, 8)
concatRowsH8K(ConcatSpec<half> s, half* __restrict__ dst, int shift);
#else
__global__ void __launch_bounds__(256, 8)
concatRowsH8K(ConcatSpec<half> s, half* __restrict__ dst, int shift)
#if LF_OWN(0)
{
  unsigned tu = (unsigned)(s.total >> 3);
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= (size_t)s.C * tu) return;
  unsigned u = (unsigned)tid, c, o8;
  if (shift >= 0) { c = u >> shift; o8 = u & (tu - 1); }
  else if (tu == 192u) { c = u / 192u; o8 = u - c * 192u; }
  else if (tu == 576u) { c = u / 576u; o8 = u - c * 576u; }
  else { c = u / tu; o8 = u - c * tu; }
  int o = (int)(o8 << 3);
  const half* sp = s.src[0];
  int off = s.off[0], wid = s.width[0];
#pragma unroll
  for (int k = 1; k < 4; ++k) {
    if (k < s.np && o >= s.off[k]) {
      sp = s.src[k]; off = s.off[k]; wid = s.width[k];
    }
  }
  uint4 val = {0, 0, 0, 0};
  if (sp) {
    int w = o - off;
    val = *reinterpret_cast<const uint4*>(sp + (size_t)c * wid + w);
  }
  reinterpret_cast<uint4*>(dst)[tid] = val;
}
#else
;
#endif
#endif
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void __launch_bounds__(256, 8)
concatPad16HK(const half* __restrict__ src, half* __restrict__ dst, int C, int k);
#else
__global__ void __launch_bounds__(256, 8)
concatPad16HK(const half* __restrict__ src, half* __restrict__ dst, int C, int k)
#if LF_OWN(0)
{
  int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
  int c = tid >> 4, o = tid & 15;
  if (c >= C) return;
  dst[(size_t)c * 16 + o] = o < k ? src[(size_t)c * k + o] : half{};
}
#else
;
#endif
#endif
template <class T, bool TILE64 = false>
__global__ void __launch_bounds__(256, 6)
concatIntoK(ConcatSpec<T> s, T* __restrict__ dst)
#if LF_OWN(0)
{
  int tx = threadIdx.x, ty = threadIdx.y;
  if constexpr (std::is_same_v<T, half> && TILE64) {
    int o0 = (int)blockIdx.x * 64, c0 = (int)blockIdx.y * 64;
    const half* sp = s.src[0];
    int off = s.off[0], wid = s.width[0], tr = s.tr[0];
#pragma unroll
    for (int idx = 1; idx < 4; ++idx) {
      if (idx < s.np && o0 >= s.off[idx]) {
        sp = s.src[idx]; off = s.off[idx]; wid = s.width[idx]; tr = s.tr[idx];
      }
    }
    int w0 = o0 - off;
    if (tr) {
      __shared__ half2 tile[64][33];
      int c = c0 + 2 * tx;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        int ry = ty + m * 8;
        tile[ry][tx] = (c < s.C) ? *reinterpret_cast<const half2*>(sp + (size_t)(w0 + ry) * s.C + c)
                                 : __float2half2_rn(0.f);
      }
      __syncthreads();
      int o = o0 + 2 * tx;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        int cy = ty + m * 8, cRow = c0 + 2 * cy;
        if (cRow < s.C) {
          half2 v0 = tile[2 * tx][cy], v1 = tile[2 * tx + 1][cy];
          *reinterpret_cast<half2*>(dst + (size_t)cRow * s.total + o) =
            __halves2half2(__low2half(v0), __low2half(v1));
          *reinterpret_cast<half2*>(dst + (size_t)(cRow + 1) * s.total + o) =
            __halves2half2(__high2half(v0), __high2half(v1));
        }
      }
      return;
    } else {
      int o = o0 + 2 * tx, w = w0 + 2 * tx;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        int cRow = c0 + ty + m * 8;
        if (cRow < s.C) {
          *reinterpret_cast<half2*>(dst + (size_t)cRow * s.total + o) =
            *reinterpret_cast<const half2*>(sp + (size_t)cRow * wid + w);
        }
      }
      return;
    }
  }
  __shared__ T tile[32][33];
  int o0 = (int)blockIdx.x * 32, c0 = (int)blockIdx.y * 32;
  const T* fastSp = nullptr;
  int fastOff = 0;
#pragma unroll
  for (int idx = 0; idx < 4; ++idx) {
    if (idx < s.np && s.tr[idx] && s.src[idx] && o0 >= s.off[idx] && o0 + 32 <= s.off[idx] + s.width[idx]) {
      fastSp = s.src[idx]; fastOff = s.off[idx];
    }
  }
  if (fastSp) {
    int w0 = o0 - fastOff, c = c0 + tx;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      int ry = ty + m * 8, w = w0 + ry;
      tile[ry][tx] = (c < s.C) ? fastSp[(size_t)w * s.C + c] : T{};
    }
    __syncthreads();
    int o = o0 + tx;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      int ry = ty + m * 8, cRow = c0 + ry;
      if (cRow < s.C) dst[(size_t)cRow * s.total + o] = tile[tx][ry];
    }
    return;
  }
  int o = o0 + tx;
  if (o >= s.total) return;
  const T* sp = s.src[0];
  int off = s.off[0], wid = s.width[0], tr = s.tr[0];
#pragma unroll
  for (int k = 1; k < 4; ++k) {
    if (k < s.np && o >= s.off[k]) {
      sp = s.src[k]; off = s.off[k]; wid = s.width[k]; tr = s.tr[k];
    }
  }
  int w = o - off;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int c = c0 + ty + m * 8;
    if (c < s.C) {
      T val = T{};
      if (sp) val = tr ? sp[(size_t)w * s.C + c] : sp[(size_t)c * wid + w];
      dst[(size_t)c * s.total + o] = val;
    }
  }
}
#else
;
#endif
inline LF_TLS std::set<half*> WH_POOL;
LF_ONCE_T const half* Wh(const std::string& k);
LF_ONCE_O std::string concatColumns(const std::string& key, int C, const std::vector<Part>& parts)
#if LF_BODY_O
{
  if (!CONCAT.count(key)) {
    size_t total = 0; for (auto& p : parts) total += p.width;
    CONCAT.emplace(key, std::make_pair(C, parts));
    WLEN[key] = (size_t)C * total;
  }
  return key;
}
#else
;
#endif
LF_ONCE_O void buildConcat(const std::string& key)
#if LF_BODY_O
{
  const auto& [C, parts] = CONCAT.at(key);
  size_t total = 0; for (auto& p : parts) total += p.width;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  float* d = cap == cudaStreamCaptureStatusNone ? poolAlloc((size_t)C * total) : dalloc((size_t)C * total);
  if (cap == cudaStreamCaptureStatusNone) CONCAT_POOL.insert(d);
  if (parts.size() <= 4) {
    ConcatSpec<float> spec{};
    spec.np = (int)parts.size(); spec.C = C; spec.total = (int)total;
    int off = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& p = parts[i];
      spec.off[i] = off; spec.width[i] = p.width; spec.tr[i] = p.transposed ? 1 : 0;
      if (p.name.empty()) {
        spec.src[i] = nullptr;
      } else {
        if (lenW(p.name) != (size_t)C * p.width) {
          fprintf(stderr, "%s has %zu elements, not %d x %d\n", p.name.c_str(), lenW(p.name), C, p.width); lfExit(1);
        }
        spec.src[i] = W(p.name);
      }
      off += p.width;
    }
    concatIntoK<float><<<dim3((unsigned)((total + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(spec, d);
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& p = parts[i];
      if (!p.name.empty() && CONCAT.count(p.name)) {
        float* fp = const_cast<float*>(spec.src[i]);
        if (CONCAT_POOL.erase(fp)) CK(cudaFreeAsync(fp, STREAM));
        else CONCAT_FREE.push_back(fp);
        WF.erase(p.name);
      }
    }
    deviceWeight(key, d, (size_t)C * total);
    return;
  }
  size_t off = 0;
  for (auto& p : parts) {
    if (p.name.empty()) {
      CK(cudaMemset2DAsync(d + off, total * 4, 0, p.width * 4, C, STREAM));
    } else {
      if (lenW(p.name) != (size_t)C * p.width) {
        fprintf(stderr, "%s has %zu elements, not %d x %d\n", p.name.c_str(), lenW(p.name), C, p.width); lfExit(1);
      }
      const float* wp = W(p.name);
      if (p.transposed) transposeIntoK<<<blocks((size_t)C * p.width), 256, 0, STREAM>>>(wp, d + off, C, p.width, total);
      else CK(cudaMemcpy2DAsync(d + off, total * 4, wp, p.width * 4, p.width * 4, C, cudaMemcpyDeviceToDevice, STREAM));
      if (CONCAT.count(p.name)) {
        float* fp = const_cast<float*>(wp);
        if (CONCAT_POOL.erase(fp)) CK(cudaFreeAsync(fp, STREAM));
        else CONCAT_FREE.push_back(fp);
        WF.erase(p.name);
      }
    }
    off += p.width;
  }
  deviceWeight(key, d, (size_t)C * total);
}
#else
;
#endif
LF_ONCE_T half* buildConcatHalf(const std::string& key)
#if LF_BODY_T
{
  const auto& [C, parts] = CONCAT.at(key);
  size_t total = 0; for (auto& p : parts) total += p.width;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  half* d = cap == cudaStreamCaptureStatusNone ? poolAllocT<half>((size_t)C * total) : dallocT<half>((size_t)C * total);
  if (cap == cudaStreamCaptureStatusNone) WH_POOL.insert(d);
  if (parts.size() <= 4) {
    ConcatSpec<half> spec{};
    spec.np = (int)parts.size(); spec.C = C; spec.total = (int)total;
    int off = 0;
    bool anyTr = false, allVec8 = true, allVec64 = (C & 1) == 0;
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& p = parts[i];
      spec.off[i] = off; spec.width[i] = p.width; spec.tr[i] = p.transposed ? 1 : 0;
      if (p.transposed) anyTr = true;
      if (p.width & 7) allVec8 = false;
      if ((p.width & 63) || p.name.empty()) allVec64 = false;
      if (p.name.empty()) {
        spec.src[i] = nullptr;
      } else {
        if (lenW(p.name) != (size_t)C * p.width) {
          fprintf(stderr, "%s has %zu elements, not %d x %d\n", p.name.c_str(), lenW(p.name), C, p.width); lfExit(1);
        }
        spec.src[i] = Wh(p.name);
      }
      off += p.width;
    }
    if (!anyTr && parts.size() == 2 && total == 16 && spec.src[0] && !spec.src[1]) {
      concatPad16HK<<<blocks((size_t)C * 16), 256, 0, STREAM>>>(spec.src[0], d, C, spec.width[0]);
    } else if (!anyTr && allVec8) {
      int t8 = (int)(total >> 3), shift = (t8 & (t8 - 1)) == 0 ? __builtin_ctz(t8) : -1;
      concatRowsH8K<<<blocks((size_t)C * t8), 256, 0, STREAM>>>(spec, d, shift);
    } else if (allVec64) {
      concatIntoK<half, true><<<dim3((unsigned)(total / 64), (unsigned)((C + 63) / 64)), dim3(32, 8), 0, STREAM>>>(spec, d);
    } else {
      concatIntoK<half, false><<<dim3((unsigned)((total + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(spec, d);
    }
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& p = parts[i];
      if (!p.name.empty() && CONCAT.count(p.name)) {
        half* hp = const_cast<half*>(spec.src[i]);
        if (WH_POOL.erase(hp)) CK(cudaFreeAsync(hp, STREAM));
        else CK(lfFree(hp));
        WH.erase(p.name);
      }
    }
    WLEN[key] = (size_t)C * total;
    return WH[key] = d;
  }
  size_t off = 0;
  for (auto& p : parts) {
    if (p.name.empty()) {
      CK(cudaMemset2DAsync(d + off, total * 2, 0, p.width * 2, C, STREAM));
    } else {
      if (lenW(p.name) != (size_t)C * p.width) {
        fprintf(stderr, "%s has %zu elements, not %d x %d\n", p.name.c_str(), lenW(p.name), C, p.width); lfExit(1);
      }
      const half* wp = Wh(p.name);
      if (p.transposed) transposeIntoHK<<<blocks((size_t)C * p.width), 256, 0, STREAM>>>(wp, d + off, C, p.width, total);
      else CK(cudaMemcpy2DAsync(d + off, total * 2, wp, p.width * 2, p.width * 2, C, cudaMemcpyDeviceToDevice, STREAM));
      if (CONCAT.count(p.name)) {
        half* hp = const_cast<half*>(wp);
        if (WH_POOL.erase(hp)) CK(cudaFreeAsync(hp, STREAM));
        else CK(lfFree(hp));
        WH.erase(p.name);
      }
    }
    off += p.width;
  }
  WLEN[key] = (size_t)C * total;
  return WH[key] = d;
}
#else
;
#endif
inline LF_TLS std::set<std::string> WH_MIRROR;     // the f16 views into a file's mirror (freed with it)
inline LF_TLS std::set<std::string> WH_PERM;       // permanent pre-folded f16 weights kept across foldsAlone (freed on unload)
// a file's f16 copy, made once per GROUP - the first f16 read of any of its weights converts every
// float tensor of that group in ONE launch (it was ~800 allocations and conversions, one a weight, in
// the first fold); each tensor starts on 16 bytes, as its own allocation did, for the vector loads.
// A group is a name's first '/'-separated part ("" without one): ef2's file holds the folding
// bundle (f/) and ESM-C (c/), which reads only its f32 copy - mirroring it too was 1.2 GB never read
inline std::string halfGroup(const std::string& k) { size_t at = k.find('/'); return at == std::string::npos ? "" : k.substr(0, at); }
inline LF_TLS std::map<std::string, half*> WH_AT;
inline bool weightOnDevice(const std::string& name, const Entry& e) {
  return e.kind == 't' && (e.devOffset != Model::DROPPED || WH_AT.count(name) > 0);
}
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void __launch_bounds__(256, 8)
convertTableK(const float* __restrict__ src, half* __restrict__ dst, const size_t* __restrict__ from,
              const size_t* __restrict__ to, const size_t* __restrict__ len);
#else
__global__ void __launch_bounds__(256, 8)
convertTableK(const float* __restrict__ src, half* __restrict__ dst, const size_t* __restrict__ from,
              const size_t* __restrict__ to, const size_t* __restrict__ len)
#if LF_OWN(0)
{
  size_t e = blockIdx.y, n = __ldg(len + e), tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n4 = n >> 2;
  if (tid >= n4 && tid >= (n & 3)) return;
  const float* f = src + __ldg(from + e); half* h = dst + __ldg(to + e);
  size_t stride = (size_t)gridDim.x * blockDim.x;
  const float4* f4 = reinterpret_cast<const float4*>(f);
  uint2* h4 = reinterpret_cast<uint2*>(h);
  for (size_t i4 = tid; i4 < n4; i4 += stride) {
    float4 v = __ldg(f4 + i4);
    half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
    h4[i4] = u;
  }
  size_t base = n4 << 2;
  if (tid < (n & 3)) h[base + tid] = __float2half(__ldg(f + base + tid));
}
#else
;
#endif
#endif
LF_ONCE_O const half* segmentHalf(const std::string& k, const std::function<bool(const std::string&)>& skip = nullptr)
#if LF_BODY_O
{
  const Entry& e0 = M.at(k);
  Segment& s = M.segs[e0.seg];
  std::string group = halfGroup(k);
  void*& mirror = s.halfMirrors[group];
  if (!mirror) {
    M.dev(k);
    constexpr size_t CONV_CHUNK = 65536;
    std::vector<size_t> from, to, len, nameTo; std::vector<std::string> names; size_t total = 0;
    for (auto& [name, e] : M.index) {
      if (e.seg != e0.seg || e.kind != 't' || e.devOffset == Model::DROPPED || halfGroup(name) != group) continue;
      if (skip && skip(name)) continue;
      names.push_back(name); nameTo.push_back(total);
      for (size_t off = 0; off < e.length; off += CONV_CHUNK) {
        from.push_back(e.devOffset + off);
        to.push_back(total + off);
        len.push_back(std::min<size_t>(CONV_CHUNK, e.length - off));
      }
      total += (e.length + 7) / 8 * 8;
    }
    size_t n = from.size();
    std::vector<size_t> htab(n * 3);
    if (n) {
      memcpy(htab.data(), from.data(), n * sizeof(size_t));
      memcpy(htab.data() + n, to.data(), n * sizeof(size_t));
      memcpy(htab.data() + 2 * n, len.data(), n * sizeof(size_t));
    }
    CK(devMalloc(&mirror, std::max<size_t>(total, 1) * 2));
    size_t* table = poolAllocT<size_t>(n * 3);
    if (n) CK(cudaMemcpyAsync(table, htab.data(), n * 3 * sizeof(size_t), cudaMemcpyHostToDevice, STREAM));
    for (size_t first = 0; first < n; first += 65535) {
      unsigned count = (unsigned)std::min<size_t>(65535, n - first);
      convertTableK<<<dim3(8, count), 256, 0, STREAM>>>(s.device, (half*)mirror, table + first,
                                                       table + n + first, table + 2 * n + first);
    }
    CK(cudaGetLastError());
    CK(cudaFreeAsync(table, STREAM));
    for (size_t i = 0; i < names.size(); ++i) WH_AT[names[i]] = (half*)mirror + nameTo[i];
  }
  auto it = WH_AT.find(k);
  if (it == WH_AT.end()) { fprintf(stderr, "%s is not a float tensor of its file\n", k.c_str()); lfExit(1); }
  return it->second;
}
#else
;
#endif
inline void warmSegmentHalf(int seg, const std::function<bool(const std::string&)>& skip = nullptr) {
  for (auto& [name, e] : M.index)
    if (e.seg == seg && e.kind == 't' && e.devOffset != Model::DROPPED && halfGroup(name).empty() && !(skip && skip(name))) {
      segmentHalf(name, skip);
      return;
    }
}
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void toBf16WK(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n);
#else
__global__ void toBf16WK(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)in & 15) == 0) && (((uintptr_t)out & 7) == 0)) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(in) + t);
      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b);
      reinterpret_cast<uint2*>(out)[t] = u;
    }
    return;
  }
  if (t < n) out[t] = __float2bfloat16(in[t]);
}
#else
;
#endif
#endif
// a weight's bf16 copy (a GEMM whose operands and output are bf16: a product accumulated straight into a bf16 pair)
LF_ONCE_T const __nv_bfloat16* Wbf(const std::string& k)
#if LF_BODY_T
{
  // 🔴 A DERIVED WEIGHT, FORGOTTEN WITH THE OTHERS: ef2 warms up while its weights are still arriving, and its
  // bf16-pair trunk (every input past 80 tokens) reads each block's transition through this. Kept, a copy made from
  // a half-uploaded block was that block's for good - 1BRS through ESMFold2 at pLDDT 28.6 and 13.2 A where it is 94.1
  // and 0.58, and the 600M model's 5CAJ 90.7 -> 63.6, whenever the upload was slow (a cold page cache)
  static LF_TLS std::map<std::string, __nv_bfloat16*> cache;
  static LF_TLS std::set<__nv_bfloat16*> pooled;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [n, p] : cache) { if (pooled.erase(p)) CK(cudaFreeAsync(p, STREAM)); else CK(lfFree(p)); }
      cache.clear(); pooled.clear();
    });
    hooked = true;
  }
  auto it = cache.find(k);
  if (it != cache.end()) return it->second;
  const float* f = W(k); size_t n = lenW(k);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  __nv_bfloat16* b = cap == cudaStreamCaptureStatusNone ? poolAllocT<__nv_bfloat16>(n) : dallocT<__nv_bfloat16>(n);
  if (cap == cudaStreamCaptureStatusNone) pooled.insert(b);
  size_t nbf = ((n & 3) == 0 && (((uintptr_t)f & 15) == 0) && (((uintptr_t)b & 7) == 0)) ? (n >> 2) : n;
  toBf16WK<<<blocks(nbf), 256, 0, STREAM>>>(f, b, n);
  return cache[k] = b;
}
#else
;
#endif
// What the first Wh() of these names will allocate: segmentHalf() converts a file's whole group, not the one tensor (KITE, CODEX, #752)
inline size_t coldHalfBytes(const std::vector<std::string>& names) {
  std::map<std::pair<int, std::string>, bool> groups; std::map<int, bool> up; size_t bytes = 0;
  for (const auto& k : names) {
    if (WH.count(k) || WH_AT.count(k)) continue;
    if (M.has(k)) {
      const int seg = (int)M.at(k).seg;
      if (!M.segs[seg].device && !up.count(seg)) { up[seg] = true; bytes += M.segs[seg].deviceBytes; }      // (its file is not on the card yet: aozalevsky)
      groups[{seg, halfGroup(k)}] = true;
    } else bytes += lenW(k) * sizeof(half);
  }
  for (const auto& [name, e] : M.index)
    if (e.kind == 't' && groups.count({(int)e.seg, halfGroup(name)})) bytes += (e.length + 7) / 8 * 8 * sizeof(half) + (e.length + 65535) / 65536 * 3 * sizeof(size_t);
  return bytes;
}
LF_ONCE_T const half* Wh(const std::string& k)
#if LF_BODY_T
{
  auto it = WH.find(k);
  if (it != WH.end()) return it->second;
  if (M.has(k) && (!WF.count(k) || WF[k] == M.dev(k))) {     // a file's entry, not one built here
    WLEN[k] = M.len(k); WH_MIRROR.insert(k);
    return WH[k] = const_cast<half*>(segmentHalf(k));
  }
  if (!WF.count(k) && CONCAT.count(k)) return buildConcatHalf(k);
  const float* f = W(k); size_t n = WLEN[k];
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  half* h = cap == cudaStreamCaptureStatusNone ? poolAllocT<half>(n) : dallocT<half>(n);
  if (cap == cudaStreamCaptureStatusNone) WH_POOL.insert(h);
  size_t nh = ((n & 3) == 0 && (((uintptr_t)f & 15) == 0) && (((uintptr_t)h & 7) == 0)) ? (n >> 2) : n;
  toHalfK<<<blocks(nh), 256, 0, STREAM>>>(f, h, n);
  // a concatenation's f32 copy given back at the next phase boundary (buildConcat makes it again if
  // asked) - AF3's peak 7.06 -> 6.57 GB at 262 tokens. Queued, not freed here: a cudaFree drains the
  // device, and one per weight was 27 ms of a cold 464 ms trunk
  if (CONCAT.count(k)) {
    float* fp = const_cast<float*>(f);
    if (CONCAT_POOL.erase(fp)) CK(cudaFreeAsync(fp, STREAM));
    else CONCAT_FREE.push_back(fp);
    WF.erase(k);
  }
  return WH[k] = h;
}
#else
;
#endif
// The caller must materialize the replacements before dropping f32 inputs.
// ESM3 keeps these in Wbf, whose cache is itself cleared by FORGET_HOOKS.
inline size_t compactWeights(int seg, const std::function<bool(const std::string&)>& drop, bool optional = false) {
  size_t freed = M.compact(seg, drop, optional);
  if (optional && !freed) return 0;  // no relocation, cached addresses still refer to the original segment
  for (auto it = WF.begin(); it != WF.end();) {
    if (M.has(it->first) && M.at(it->first).seg == seg) it = WF.erase(it); else ++it;
  }
  return freed;
}
LF_ONCE_O void forgetDerivedWeights(bool keepCompactedMirrors = false)
#if LF_BODY_O
{
  ++MEM_GEN;
  CK(lfDeviceSynchronize());
  for (auto& f : FORGET_HOOKS) f();     // (first: a hook that owns a weight it named takes the name along, and it is not freed again below)
  for (const auto& k : WF_VIEW) { WF.erase(k); WLEN.erase(k); }
  WF_VIEW.clear();
  for (auto it = WH.begin(); it != WH.end();) {
    if (keepCompactedMirrors && WH_PERM.count(it->first)) { ++it; continue; }
    if (!WH_MIRROR.count(it->first)) {
      if (WH_POOL.erase(it->second)) CK(cudaFreeAsync(it->second, STREAM));
      else CK(lfFree(it->second));
    }
    it = WH.erase(it);
  }
  WH_MIRROR.clear();
  if (!keepCompactedMirrors) {
    WH_PERM.clear();
    WH_AT.clear(); WH_POOL.clear();
    for (auto& s : M.segs) { for (auto& [g, h] : s.halfMirrors) CK(lfFree(h)); s.halfMirrors.clear(); }
  } else {
    for (auto it = WH_AT.begin(); it != WH_AT.end();) {
      if (M.has(it->first) && M.segs[M.at(it->first).seg].compacted) ++it;
      else it = WH_AT.erase(it);
    }
    for (auto& s : M.segs) {
      if (s.compacted) continue;
      for (auto& [g, h] : s.halfMirrors) CK(lfFree(h));
      s.halfMirrors.clear();
    }
  }
  for (auto it = WF.begin(); it != WF.end();) {
    if (M.has(it->first) && it->second == M.dev(it->first)) { ++it; continue; }
    if (CONCAT_POOL.erase(it->second)) CK(cudaFreeAsync(it->second, STREAM));
    else CK(lfFree(it->second));
    WLEN.erase(it->first); it = WF.erase(it);
  }
}
#else
;
#endif
inline LF_TLS std::map<std::string, int*> IDEV;
inline const int* Idev(const std::string& k) {
  auto it = IDEV.find(k);
  if (it != IDEV.end()) return it->second;
  return IDEV[k] = (int*)M.dev(k);
}
inline LF_TLS bool INPUT_BRINGS_WEIGHTS = false;     // (cf-af3 without --weights, whatever else is open: --esm-weights)
// an unloaded input's device views and f16 copies, so the next input's fields are read afresh
inline void forgetEntries(const std::vector<std::string>& names) {
  for (auto& k : names) {
    auto h = WH.find(k);
    if (h != WH.end()) {
      if (!WH_MIRROR.erase(k)) { if (WH_POOL.erase(h->second)) CK(cudaFreeAsync(h->second, STREAM)); else lfFree(h->second); }
      WH.erase(h);
    }
    WF.erase(k); WLEN.erase(k); IDEV.erase(k); WH_AT.erase(k);
  }
  // an input that brought its own weights was the only file open: the packs made from them are kept by address, and the
  // next input's weights may be given the same one (CODEX). With --weights those stay, and so do their packs
  if (M.segs.empty() || INPUT_BRINGS_WEIGHTS) { forgetDerivedWeights(); CONCAT.clear(); WLEN.clear(); }     // (and how they were concatenated: the next model's widths differ)
}
inline const float* Fdev(const std::string& k) {     // non-weight float inputs (batch fields)
  return W(k);
}

// DEAD MODULES (Milot Mirdita's 53ceba95): a residual branch whose output projection (and the grid attention's bias) or
// transition2 is all zero adds exactly zero, and is not run - Mol-1's 77 single-track modules and most of its
// confidence head, the confidence heads' pair attentions and one block's triangles in Protenix-2, OpenDDE and Helico.
// Scanned when a file reaches the device (scanZeroWeights(seg): the weights at start-up, an input's directory after
// its load), and each answer is the segment's it was read from: a name another segment holds now (a server's next job,
// a batch's next input) is read afresh, never answered from a model before. The skip must leave every output byte
// as it was: zero, or so small (LF_DEAD_WEIGHT) that the update rounds away.
// Compile-time: build.sh --define=LF_DEAD_SKIP=0 runs every module (the control build).
#ifndef LF_DEAD_SKIP
#define LF_DEAD_SKIP 1
#endif
// Weight decay leaves some at 1e-33 instead: all 48 single attentions of Mol-1's trunk and 42 of the 48 transitions after them,
// 18 and 14 of Protenix-2's 48, 8 of OpenDDE's attentions, and most of the three confidence heads' pair attentions. A weight of
// at most 1e-25 on activations of 1e6 over a layer's 1,536 units sums to 2e-16, under half a unit in the last place of any f32
// residual over 3e-9: the module is computed and its output rounds away. (A residual smaller still would keep it, moved by 2e-16
// at the most; no fold's has been, and the files are the same. The --f32 reference skips exactly zero alone, as 0 here does.)
#ifndef LF_DEAD_WEIGHT
#define LF_DEAD_WEIGHT 1e-25f
#endif
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void weightNonZeroK(const float* __restrict__ w, size_t n, int* __restrict__ out, float most);
#else
__global__ void weightNonZeroK(const float* __restrict__ w, size_t n, int* __restrict__ out, float most)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride)
    if (!(fabsf(w[i]) <= most)) { *out = 1; return; }      // (a NaN is not zero)
}
#else
;
#endif
#endif
inline LF_TLS std::map<std::string, int> ZERO_WEIGHTS;     // a weight found all zero, and the segment it was read from
inline bool isZeroWeight(const std::string& name) {
  auto z = ZERO_WEIGHTS.find(name);
  if (z == ZERO_WEIGHTS.end()) return false;
  auto e = M.index.find(name);
  return e != M.index.end() && e->second.seg == z->second;
}
LF_ONCE_O void scanZeroWeights(int seg)
#if LF_BODY_O
{
#if LF_DEAD_SKIP
  for (auto it = ZERO_WEIGHTS.begin(); it != ZERO_WEIGHTS.end();) {     // (an unloaded segment's answers)
    auto e = M.index.find(it->first);
    if (e == M.index.end() || e->second.seg != it->second || it->second == seg) it = ZERO_WEIGHTS.erase(it); else ++it;
  }     // (and this segment's own: its number is given again to the next input's weights - CODEX)
  auto endsWith = [](const std::string& s, const char* suf) {
    size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
  };
  std::vector<std::string> cand;
  for (const auto& [name, e] : M.index) {
    if (e.seg != seg || e.kind != 't' || e.devOffset == Model::DROPPED || e.length == 0) continue;
    if (endsWith(name, ".outputProjection") || endsWith(name, ".outputProjectionBias") || endsWith(name, ".transition2"))
      cand.push_back(name);
  }
  if (cand.empty()) return;
  int* dFlags = nullptr;
  CK(keptMalloc(&dFlags, cand.size() * sizeof(int)));
  CK(cudaMemsetAsync(dFlags, 0, cand.size() * sizeof(int), STREAM));
  for (size_t idx = 0; idx < cand.size(); ++idx) {
    size_t n = M.at(cand[idx]).length;
    unsigned grid = (unsigned)std::min<size_t>((n + 255) / 256, 256);
    weightNonZeroK<<<grid, 256, 0, STREAM>>>(M.dev(cand[idx]), n, dFlags + idx, proc().f32 ? 0.f : (float)LF_DEAD_WEIGHT);
  }
  std::vector<int> hFlags(cand.size(), 0);
  CK(cudaMemcpyAsync(hFlags.data(), dFlags, cand.size() * sizeof(int), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  CK(cudaFree(dFlags));
  size_t found = 0;
  for (size_t idx = 0; idx < cand.size(); ++idx)
    if (!hFlags[idx]) { ZERO_WEIGHTS[cand[idx]] = seg; ++found; }
#ifdef LF_DEAD_SKIP_LOG
  fprintf(stderr, "dead-module scan: segment %d, %zu of %zu output weights all zero\n", seg, found, cand.size());
  for (size_t idx = 0; idx < cand.size(); ++idx) if (!hFlags[idx]) fprintf(stderr, "  zero: %s\n", cand[idx].c_str());
#endif
  (void)found;
#else
  (void)seg;
#endif
}
#else
;
#endif
inline bool isDeadTriangle(const std::string& pre) {
  if (!isZeroWeight(pre + ".outputProjection")) return false;      // (helixfold3's triangles have an output bias: alive with a zero matrix - CODEX)
  return !hasW(pre + ".outputProjectionBias") || isZeroWeight(pre + ".outputProjectionBias");
}
inline bool isDeadGridAttention(const std::string& pre) {
  if (!isZeroWeight(pre + ".outputProjection")) return false;
  return !hasW(pre + ".outputProjectionBias") || isZeroWeight(pre + ".outputProjectionBias");
}
inline bool isDeadTransition(const std::string& pre) {
  return isZeroWeight(pre + ".transition2");
}
// The trunk's last pair transition stays in 16-bit when the fold is in 8-bit. A few pair channels grow through the whole trunk
// (OpenDDE's channel 175: 76% of the pair's energy at the last block) and this one update takes them back out: 627 rms goes in, 49 comes out. An
// 8-bit float's 3 mantissa bits on the normalised input leave a few percent of the large term behind, and no later block repairs
// it. Error of the layer-normed pair that leaves the block, 8-bit against f32, on a real complex: 0.08 to 0.17 here, 0.012 or less
// in the other trunk blocks looked at - OpenBind-0, Mol-1, Protenix-2, OpenDDE. (AZ-CLAUDE's finding)
#ifndef LF_LAST_TRANS16
#define LF_LAST_TRANS16 1
#endif
inline bool lastTrunkTransition(const std::string& pre) {
  static const std::string head = "trunk.pairformerBlocks.";
  if (!LF_LAST_TRANS16 || pre.compare(0, head.size(), head) != 0) return false;
  const size_t dot = pre.find('.', head.size());
  if (dot == std::string::npos || dot == head.size() || pre.compare(dot, 15, ".pairTransition") != 0) return false;
  const int k = std::atoi(pre.c_str() + head.size());
  return !hasW(head + std::to_string(k + 1) + ".pairTransition.transition1");
}
inline bool isDeadSingleAttention(const std::string& B) {
  return isZeroWeight(B + ".singleAttention.outputProjection");
}

// ---------------------------------------------------------------- precision
// The activations' storage type is T throughout a stage: float for the precise path that
// is checked against AF3, half for the fast one. Residual streams stay f32 either way.
template <class T> constexpr cudaDataType cudaType() {
  return std::is_same_v<T, float> ? CUDA_R_32F : std::is_same_v<T, __nv_bfloat16> ? CUDA_R_16BF : CUDA_R_16F;
}
template <class T> __device__ __forceinline__ float toF(T v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat162float(v);
  else return __half2float(v);
}
template <class T> __device__ __forceinline__ T fromF(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16(v);
  else return __float2half(v);
}
// two adjacent elements of a 16-bit tensor as floats, bf16 or f16
template <class T> __device__ __forceinline__ float2 ld2f(const T* p) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  else return __half22float2(*reinterpret_cast<const half2*>(p));
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
// the sigmoid on one MUFU op (tanh.approx: |error| of the sigmoid <= ~2.5e-4) where exp and a reciprocal
// were two - only where that is below the noise already there: a result rounded to f16 straight after
// (its own step ~4.9e-4 relative), or the triangle output's gate, whose update comes off a bf16 product
// (~4e-3 relative). The transition, triangle-input and triangle-output kernels' sigmoids (ncu: 11-18% of
// their stall samples); a 5CAJ fold moves 0.006 A rms
__device__ __forceinline__ float sigmH(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750                     // (Volta: no tanh.approx)
  return 1.f / (1.f + __expf(-x));
#else
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
#endif
}

// The fast path's remaining f32 GEMMs (the conditioning, the atom blocks' aggregation and
// broadcast projections, ...) on the tensor cores in TF32 - a 10-bit mantissa, as f16 has
inline LF_TLS bool F32_TF32 = false;
// C (m x n) = alpha A B, or A B^T (tb), all f16 and column-major with f32 sums, on a cuBLASLt plan picked by its tile, on
// Blackwell's RTX cards. cuBLAS's own pick there (tile 15) is the slower one: on an RTX PRO 4000, tile 20, or 24 or 23 where 20
// is not offered, takes 10-34% less at the denoiser's shapes from 1,000 rows (384 -> 768 to 768 -> 3,072), and tile 24
// 29-36% less at the outer product's (level at worst). One split-K either way, so the same bytes. By a rule and never timed, as
// fp8GemmTN's; no workspace, so a graph captures it as it is. first: the tile tried first. false: another card, or no such
// offer - the caller's cuBLAS then. Off: --define=LF_F16_LT=0
#ifndef LF_F16_LT
#define LF_F16_LT 1
#endif
// ...and on Ada (#307, rdk), where it is asked for: 1 an RTX 4090 (128 SMs), where it is measured - OpenBind-0 --no-fp8, paired
// folds: -3.5, -3.6, -2.3% at 200, 400 and 1,000 tokens, all of it in the diffusion; 2 every sm_89 card, for a comparison without
// editing this line - a 142-SM RTX 6000 Ada is -3.8, -4.2, -2.0% there (NETOCE); 0 off, the default until paired scores decide.
// Not only 16-bit jobs: trunk.cuh's transposed outer product is a half path, so an 8-bit job's bytes move too.
#ifndef LF_F16_LT_SM89
#define LF_F16_LT_SM89 0
#endif
inline int gemm16Sms() { static const int s = [] { int d = 0, m = 0; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&m, cudaDevAttrMultiProcessorCount, d)); return m; }(); return s; }
inline bool f16LtAda() { return LF_F16_LT_SM89 && ccOf() == 89 && (LF_F16_LT_SM89 == 2 || gemm16Sms() == 128); }
// A small card's tiles for an m x n product, the cheapest first: the waves of blocks each fills on its SMs, times a wave's cost against
// tile 20's (128 x 128) - 23 and 24 (128 x 256, 256 x 128) 1.8, 18 (128 x 64) 0.64. On an RTX PRO 4000 (70 SMs) it names the fastest
// offer, or one within 3% of it, at 768 and 3,072 out and 208 to 7,008 rows
#ifndef LF_F16_TILES
#define LF_F16_TILES 1       // 0: gemm16First's 24 or 20 alone, from 1,000 rows
#endif
inline void gemm16Order(int m, int n, int (&want)[4]) {
  const auto cost = [&](int t) {
    const int tm = t == 24 ? 256 : 128, tn = t == 23 ? 256 : t == 18 ? 64 : 128, sms = gemm16Sms();
    const long long b = (long long)((m + tm - 1) / tm) * ((n + tn - 1) / tn);
    return (b + sms - 1) / sms * (t == 20 ? 100 : t == 18 ? 64 : 180);
  };
  int o[4] = {20, 24, 23, 18};
  std::stable_sort(o, o + 4, [&](int a, int b) { return cost(a) < cost(b); });
  std::copy(o, o + 4, want);
}
// The wide pair attention's f16 input projection (C -> 4C) on an L40S, where another tile beats cuBLAS's: 20 (128 x 128) at 320 channels, 5 to
// 12% less from 40,000 pairs up, and 24 (256 x 128) at 384 and 512 from 369,664, 5 to 15% less. 0: cuBLAS's. --define=LF_F16_WIDE89=0: off
#ifndef LF_F16_WIDE89
#define LF_F16_WIDE89 1
#endif
inline int f16Wide89(size_t rows, int in, int out) {
  if (!LF_F16_WIDE89 || out != 4 * in || rows < 40000 || rows > INT_MAX || ccOf() != 89 || gemm16Sms() < 140) return 0;
  return in == 320 ? 20 : (in == 384 || in == 512) && rows >= 369664 ? 24 : 0;
}
#if LF_F16_C16_SM89
__global__ void __launch_bounds__(256) gemm16NonFiniteH16K(const half* y, size_t n, unsigned* flag)
#if LF_OWN(0) && !defined(LF_COMMON_KERNEL_DECLS)
{
  const size_t t = (size_t)blockIdx.x * 256 + threadIdx.x, stride = (size_t)gridDim.x * 256;
  bool bad = false;
  if ((reinterpret_cast<uintptr_t>(y) & 15) == 0 && (n & 7) == 0) {
    const uint4* v = reinterpret_cast<const uint4*>(y);
    for (size_t i = t; i < n / 8; i += stride) {
      const uint4 u = v[i];
      bad |= __vcmpeq2(u.x & 0x7C007C00u, 0x7C007C00u) != 0 || __vcmpeq2(u.y & 0x7C007C00u, 0x7C007C00u) != 0 ||
             __vcmpeq2(u.z & 0x7C007C00u, 0x7C007C00u) != 0 || __vcmpeq2(u.w & 0x7C007C00u, 0x7C007C00u) != 0;
    }
  } else {
    const unsigned short* v = reinterpret_cast<const unsigned short*>(y);
    for (size_t i = t; i < n; i += stride) bad |= (v[i] & 0x7C00u) == 0x7C00u;
  }
  if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0) atomicExch(flag, 1u);
}
#else
;
#endif
#endif
LF_ONCE_O bool gemm16Lt(bool tb, int m, int n, int k, float alpha, const void* A, int lda, const void* B, int ldb, void* Cm, int ldc,
                     int first, cudaDataType ty = CUDA_R_16F, float beta = 0.f)
#if LF_BODY_O
{
  if (!LF_F16_LT || !(ccMajor() == 12 || f16LtAda() || (!tb && first && f16Wide89(n, k, m) == first))) return false;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; uint32_t al[4]; bool ok; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
#if LF_F16_C16_SM89
  static LF_TLS std::map<std::tuple<bool, bool, int, int, int, int, int, int, int, int>, Plan> plans;
  unsigned* ovf = nullptr;
  bool useC16 = ccOf() == 89 && ty == CUDA_R_16F && ldc == m && m > 0 && n > 0 &&
                fl90::gemm16C16Ok && fl90::gemm16C16Ok() && fl90::gemm16OvfDev;
  if (useC16) {
    ovf = fl90::gemm16OvfDev();
    if (!ovf) useC16 = false;
  }
  const auto key = std::make_tuple(tb, useC16, m, n, k, lda, ldb, ldc, first, (int)ty);
#else
  static LF_TLS std::map<std::tuple<bool, int, int, int, int, int, int, int, int>, Plan> plans;
  const auto key = std::make_tuple(tb, m, n, k, lda, ldb, ldc, first, (int)ty);
#endif
  auto it = plans.find(key);
  if (ccOf() == 89 && it == plans.end() && capturingNow()) return false;      // (no new handle or plan inside a capture)
  if (!lt) CB(cublasLtCreate(&lt));
  if (it == plans.end()) {
    Plan pl{};
#if LF_F16_C16_SM89
    CB(cublasLtMatmulDescCreate(&pl.op, useC16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F, useC16 ? CUDA_R_16F : CUDA_R_32F));
#else
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
#endif
    const cublasOperation_t opB = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
    CB(cublasLtMatrixLayoutCreate(&pl.a, ty, m, k, lda));
    CB(cublasLtMatrixLayoutCreate(&pl.b, ty, tb ? n : k, tb ? k : n, ldb));
    CB(cublasLtMatrixLayoutCreate(&pl.c, ty, m, n, ldc));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.a, pl.b, pl.c, pl.c, pref, 16, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
    CB(cublasLtMatmulPreferenceDestroy(pref));
    int wants[4] = {first, 20, 24, 23};
    if (!first) gemm16Order(m, n, wants);
    for (int want : wants)
      for (int i = 0; i < got && !pl.ok; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
        int tile = 0, splitk = 0; size_t sz;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS) continue;
        if (splitk == 1 && tile == want) { pl.algo = res[i].algo; pl.ok = true; }
      }
    if (pl.ok) {
      const cublasLtMatmulAlgoCapAttributes_t cap[4] = { CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
                                                         CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES };
      size_t sz;
      for (int i = 0; i < 4; ++i) CB(cublasLtMatmulAlgoCapGetAttribute(&pl.algo, cap[i], &pl.al[i], sizeof(uint32_t), &sz));
    } else {                 // (nothing offered: the entry alone is kept, one a shape)
      CB(cublasLtMatrixLayoutDestroy(pl.a)); CB(cublasLtMatrixLayoutDestroy(pl.b)); CB(cublasLtMatrixLayoutDestroy(pl.c));
      CB(cublasLtMatmulDescDestroy(pl.op)); pl = Plan{};
    }
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  if (!pl.ok) return false;
  // (a plan is one shape's and its pointers move: the outer product's second chunk of rows starts 64 bytes off a 256-byte line, KITE)
  const auto off = [](const void* p, uint32_t a) { return a > 1 && (uintptr_t)p % a != 0; };
  if (off(A, pl.al[0]) || off(B, pl.al[1]) || off(Cm, pl.al[2]) || off(Cm, pl.al[3])) return false;
#if LF_F16_C16_SM89
  if (useC16) {
    const __half ah = __float2half(alpha), bh = __float2half(beta);
    CB(cublasLtMatmul(lt, pl.op, &ah, A, pl.a, B, pl.b, &bh, Cm, pl.c, Cm, pl.c, &pl.algo, nullptr, 0, STREAM));
    const size_t nel = (size_t)m * (size_t)n;
    gemm16NonFiniteH16K<<<(unsigned)std::min<size_t>((nel + 2047) / 2048, 1024), 256, 0, STREAM>>>((const half*)Cm, nel, ovf);
    if (fl90::gemm16MarkUsed) fl90::gemm16MarkUsed();
  } else {
    CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.a, B, pl.b, &beta, Cm, pl.c, Cm, pl.c, &pl.algo, nullptr, 0, STREAM));
  }
#else
  CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.a, B, pl.b, &beta, Cm, pl.c, Cm, pl.c, &pl.algo, nullptr, 0, STREAM));
#endif
  return true;
}
#else
;
#endif
// The wide tracks' square bf16 projections (the pair attention's output) on a large RTX 50 or RTX PRO card, from 170,000 pairs: tile 24
// (256 x 128) where cuBLAS takes 64 x 64. An RTX PRO 6000 at 262,144 to 1,016,064 pairs: 320 channels 20 to 21% less, 256 6 to 7%; at 384 and
// more cuBLAS takes 24 itself, and under 170,000 it is not offered. --define=LF_BF16_LIN12=0: off
#ifndef LF_BF16_LIN12
#define LF_BF16_LIN12 1
#endif
inline bool bf16Lin24(size_t rows, int in, int out) {
  return LF_BF16_LIN12 && in == out && (out == 256 || out == 320) && rows >= 170000 && rows <= INT_MAX && ccOf() == 120 && gemm16Sms() >= 150;
}
// the projections that take a tile of cuBLASLt's. A small card (an RTX PRO 4000): every wide one from 1,000 rows. On an RTX PRO 6000 cuBLAS
// picks tile 23 or 24 by itself for most of those, and 20 is 2-12% behind it (OpenDDE's trunk +1.0%, its diffusion +4.0%): left are
// 768 -> 3,072 and 4,608 to 4,000 rows (-8 to -20%) and 384 -> 1,536 at 1,000 to 1,400 (-4 to -25%); every shape of five models timed
// ...and the atom transformer's (gemm16Atom), at 8,000 rows and more: tile 23 (or 20 where 23 is not offered) against cuBLAS's 15, on
// an RTX PRO 4000 at 8,000 to 60,000 rows: up to 19% less for 128 -> 512, 23% for 256 -> 128, 43% for 128 -> 128. To 128 columns it
// loses where a second wave of 128-row blocks is under 1/7 full or a third under 3/5 (up to +20% at 9,600 to 10,112 rows, +25% from
// 18,048 to about 23,300, on 70 SMs): those rows stay with cuBLAS
inline bool gemm16Atom(size_t rows, int in, int out) {
  if (rows < 8000 || rows > INT_MAX || gemm16Sms() >= 150) return false;
  if (in == 128 && out == 512) return true;
  if ((in != 128 && in != 256) || out != 128) return false;
  const size_t blocks = (rows + 127) / 128, sms = gemm16Sms(), last = blocks % sms;
  return blocks < sms || blocks > 3 * sms || last == 0 || (blocks < 2 * sms ? 7 * last >= sms : 5 * last > 3 * sms);
}
LF_ONCE_O bool gemm16LtLinear(size_t rows, int in, int out)
#if LF_BODY_O
{
  if (gemm16Atom(rows, in, out)) return true;
  const bool big = gemm16Sms() >= 150;
  // (one sample's rows, 200 to 999, a small card: 768 -> 3,072 takes 5 to 31% less, 384 -> 1,536 5 to 39%, 768 -> 768 7 to 25% from 400;
  // 1,536 in keeps cuBLAS's pick, which splits k at some of these and so has other last digits)
  if (LF_F16_TILES && !big && (ccOf() == 120 || f16LtAda()) && rows >= 200 && rows < 1000) return (out >= 1536 && (in == 384 || in == 768)) || (in == 768 && out == 768 && rows >= 400);
  if (rows < 1000 || rows > INT_MAX || in < 384 || out < 768) return false;
  return !big || (in == 768 && out >= 3072 && rows <= 4500) || (in == 384 && out == 1536 && rows <= 2000);
}
#else
;
#endif
// The tile linear() tries first: 24 (256 x 128) or 20 (128 x 128), by the waves each fills on this card. A wave of 24 takes about
// 1.8 of 20's, so a part-filled last wave decides. On an RTX PRO 4000 (70 SMs), 2,304 and 3,072 columns, 1,000 to 6,000 rows: 24
// takes up to 15% less where the rule picks it. It holds on an RTX PRO 6000 (188) for the seven
// shapes timed that gemm16LtLinear lets through: 24 at 3,904 rows, 20 at 2,000 and 4,000
// Nucleo's 768 -> 3,072 diffusion projection on an RTX 5090. Above 1,792 rows tile 20
// (128 x 128) starts a third wave (24 x 15 blocks on 170 SMs). Use tile 15 (64 x 64) to 1,984,
// then tile 18 (128 x 64) through 2,240. As before, f32 accumulation and no split K.
#ifndef LF_NUCLEO_TILES12
#define LF_NUCLEO_TILES12 1
#endif
inline int gemm16First(int m, int n) {
  const int sms = gemm16Sms();
  if (LF_NUCLEO_TILES12 && m == 3072 && n > 1792 && n <= 2240 && sms == 170 && ccOf() == 120 && M.flag("trunk.dialect.rnaPtm"))
    return n <= 1984 ? 15 : 18;
  const auto waves = [&](int tm) { const long long b = (long long)((m + tm - 1) / tm) * ((n + 127) / 128); return (b + sms - 1) / sms; };
  return 9 * waves(256) <= 5 * waves(128) ? 24 : 20;
}
// Row-major Y[rows x out] = X[rows x in] W + beta Y, W (in,out) or (out,in) if transposed.
// X and W in T (W's f16 copy for half); Y in TY; f32 accumulation always.
template <class T, class TY>
void linear(const T* X, TY* Y, size_t rows, int in, int out, const std::string& w,
            bool transposed = false, float beta = 0.f, float alpha = 1.f) {
  const float one = alpha;
  const void* Wp;
  if constexpr (std::is_same_v<T, float>) Wp = W(w);
  else if constexpr (std::is_same_v<T, __nv_bfloat16>) Wp = Wbf(w);
  else Wp = Wh(w);
  if (lenW(w) != (size_t)in * out) {
    fprintf(stderr, "%s has %zu elements, not %d x %d\n", w.c_str(), lenW(w), in, out); lfExit(1);
  }
  if constexpr (std::is_same_v<T, half> && std::is_same_v<TY, half>)
    if (!transposed && beta == 0.f && LF_F16_LT && (ccMajor() == 12 || f16LtAda()) && gemm16LtLinear(rows, in, out) &&
        gemm16Lt(false, out, (int)rows, in, alpha, (const half*)Wp, out, X, in, Y, out,
                 gemm16Atom(rows, in, out) ? 23 : LF_F16_TILES && gemm16Sms() < 150 && (ccOf() == 120 || f16LtAda()) ? 0 : gemm16First(out, (int)rows))) return;
  if constexpr (std::is_same_v<T, half> && std::is_same_v<TY, half>)
    if (const int t89 = transposed || beta != 0.f ? 0 : f16Wide89(rows, in, out);
        t89 && gemm16Lt(false, out, (int)rows, in, alpha, Wp, out, X, in, Y, out, t89)) return;
  if constexpr (std::is_same_v<T, __nv_bfloat16> && std::is_same_v<TY, __nv_bfloat16>)
    if (!transposed && bf16Lin24(rows, in, out) &&
        gemm16Lt(false, out, (int)rows, in, alpha, Wp, out, X, in, Y, out, 24, CUDA_R_16BF, beta)) return;
  bool tf32 = std::is_same_v<T, float> && F32_TF32;
  CB(cublasGemmEx(H, transposed ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, in, &one,
                  Wp, cudaType<T>(), transposed ? in : out, X, cudaType<T>(), in, &beta,
                  Y, cudaType<TY>(), out, tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
                  std::is_same_v<T, float> && !tf32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// linear() over `batch` blocks of `rows` rows, X and Y each at their own row stride and block stride (in
// elements): a transposed operand read or written in place - block b's row j at X + b * sx + j * ldx
template <class T, class TY>
void linearStrided(const T* X, size_t ldx, size_t sx, TY* Y, size_t ldy, size_t sy, int rows, int batch, int in,
                   int out, const std::string& w, float beta = 0.f) {
  static_assert(!std::is_same_v<T, float>, "the f16 path's");
  // (the blocks one after another in both: one product of all their rows, where that takes the better tile)
  if constexpr (std::is_same_v<T, __nv_bfloat16> && std::is_same_v<TY, __nv_bfloat16>)
    if (ldx == (size_t)in && ldy == (size_t)out && sx == (size_t)rows * in && sy == (size_t)rows * out && bf16Lin24((size_t)rows * batch, in, out)) {
      linear<T, TY>(X, Y, (size_t)rows * batch, in, out, w, false, beta);
      return;
    }
  const float one = 1.f;
  const void* Wp;
  if constexpr (std::is_same_v<T, __nv_bfloat16>) Wp = Wbf(w);
  else Wp = Wh(w);
  if (lenW(w) != (size_t)in * out) {
    fprintf(stderr, "%s has %zu elements, not %d x %d\n", w.c_str(), lenW(w), in, out); lfExit(1);
  }
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, out, rows, in, &one, Wp, cudaType<T>(), out, 0,
                                X, cudaType<T>(), (long long)ldx, (long long)sx, &beta, Y, cudaType<TY>(), (long long)ldy,
                                (long long)sy, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ---------------------------------------------------------------- checking and timing
inline double relRms(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) { double e = (double)a[i] - b[i]; num += e * e; den += (double)b[i] * b[i]; }
  return std::sqrt(num / std::max(den, 1e-300));
}
// The rotation taking `moving` (centred) onto `fixed` (centred) in the least-squares sense - Horn's
// quaternion method: the largest eigenvector of a symmetric 4x4 built from their covariance (Jacobi).
LF_ONCE_O void bestRotation(const std::vector<double>& moving, const std::vector<double>& fixed, double R[9])
#if LF_BODY_O
{
  double S[3][3] = {};
  for (size_t i = 0; i + 2 < moving.size(); i += 3)
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) S[a][b] += moving[i + a] * fixed[i + b];
  double N[4][4] = {
    {S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
    {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
    {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
    {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
  double V[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0; for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) off += N[p][q] * N[p][q];
    if (off < 1e-22) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(N[p][q]) < 1e-300) continue;
      double theta = (N[q][q] - N[p][p]) / (2 * N[p][q]);
      double t = (theta >= 0 ? 1 : -1) / (std::fabs(theta) + std::sqrt(theta * theta + 1)), c = 1 / std::sqrt(t * t + 1), sn = t * c;
      for (int k = 0; k < 4; ++k) { double a = N[k][p], b = N[k][q]; N[k][p] = c * a - sn * b; N[k][q] = sn * a + c * b; }
      for (int k = 0; k < 4; ++k) { double a = N[p][k], b = N[q][k]; N[p][k] = c * a - sn * b; N[q][k] = sn * a + c * b; }
      for (int k = 0; k < 4; ++k) { double a = V[k][p], b = V[k][q]; V[k][p] = c * a - sn * b; V[k][q] = sn * a + c * b; }
    }
  }
  int best = 0; for (int k = 1; k < 4; ++k) if (N[k][k] > N[best][best]) best = k;
  double w = V[0][best], x = V[1][best], y = V[2][best], z = V[3][best];
  double R0[9] = {w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z};
  for (int k = 0; k < 9; ++k) R[k] = R0[k];
}
#else
;
#endif

// ---------------------------------------------------------------- the asynchronous tap
// Device buffers handed to a host thread WITHOUT the fold's stream waiting for them: what streams a fold's
// intermediate results (sampler frames, each trunk pass's contact map, AF2's per-pass confidences) to the
// page. offer() snapshots the parts into a free slot on the fold's own stream (device-to-device, a few
// hundred KB at most, in stream order so the next step cannot overwrite them first) and records an event;
// a second stream - the copy engine - waits on it and copies the slot to pinned host memory; one host
// thread waits for THAT and calls the job's `done` with the host bytes, in the order offered.
// 🔴 THE SLOTS ARE RESERVED BEFORE A FOLD (reserve), because cudaMalloc synchronises the device and one
// allocated mid-fold would stall it - and kept between folds. With no free slot an offer is DROPPED: an
// intermediate result is a picture, and the fold never waits for one.
struct AsyncTap {
  struct Slot { char* dev = nullptr; char* host = nullptr; size_t cap = 0; cudaEvent_t ready{}, copied{}; bool busy = false; };
  struct Job {
    int slot;
    std::vector<size_t> offsets;
    std::function<void(const char*, const std::vector<size_t>&)> done;
    FILE* log = nullptr;
    bool failThrows = false;
  };
  std::vector<Slot> slots; cudaStream_t copy = nullptr;
  std::mutex mu; std::condition_variable cv; std::deque<Job> queue; bool stopping = false; int pending = 0;
  std::exception_ptr error;
  std::thread writer; int dropped = 0;
  // at least `count` slots of at least `bytes` each (allocating, so: before a fold). Only as many are grown as are asked
  // for: a served fold's 64 small coordinate slots each took the next one's whole contact map, 2 GB at 4,096 tokens (CODEX)
  void reserve(int count, size_t bytes) {
    bytes = (bytes + 255) / 256 * 256;         // (an offer rounds each part so)
    if (!copy) CK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
    if (!writer.joinable()) {
      int dev = 0; CK(cudaGetDevice(&dev));
      writer = std::thread([this, dev] { CK(cudaSetDevice(dev)); loop(); });
    }
    drain();
    slots.reserve(std::max(slots.size(), (size_t)std::max(count, 0)));
    int fit = 0; for (auto& sl : slots) fit += sl.cap >= bytes;
    for (auto& sl : slots) if (sl.cap < bytes && fit < count) {
      CK(lfFree(sl.dev)); CK(lfFreeHost(sl.host));
      CK(devMalloc(&sl.dev, bytes)); CK(lfMallocHost(&sl.host, bytes)); sl.cap = bytes; ++fit;
    }
    for (; fit < count; ++fit) {
      Slot sl; CK(devMalloc(&sl.dev, bytes)); CK(lfMallocHost(&sl.host, bytes)); sl.cap = bytes;
      CK(cudaEventCreateWithFlags(&sl.ready, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&sl.copied, cudaEventDisableTiming));
      slots.push_back(sl);
    }
  }
  static void propagateError(std::exception_ptr err) {
    if (!err) return;
    if (lfdone::failThrows || !lfdone::path.empty()) std::rethrow_exception(err);
    try { std::rethrow_exception(err); }
    catch (const JobFailure& e) { fprintf(stderr, "%s\n", e.what()); lfExit(e.code); }
    catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); lfExit(1); }
  }
  bool offer(const std::vector<std::pair<const void*, size_t>>& parts,
             std::function<void(const char*, const std::vector<size_t>&)> done) {
    {
      std::exception_ptr err;
      {
        std::unique_lock<std::mutex> lock(mu);
        if (error) {
          cv.wait(lock, [this] { return pending == 0; });
          err = error;
          error = nullptr;
        }
      }
      propagateError(err);
    }
    size_t total = 0; std::vector<size_t> offsets;
    for (auto& p : parts) { offsets.push_back(total); total += (p.second + 255) / 256 * 256; }
    int k = -1;
    { std::lock_guard<std::mutex> lock(mu);
      for (size_t j = 0; j < slots.size(); ++j) if (!slots[j].busy && slots[j].cap >= total) { k = (int)j; slots[j].busy = true; ++pending; break; } }
    if (k < 0) { ++dropped; return false; }
    Slot& sl = slots[k];
    // a throw before the worker has the job gives the slot back, or every later drain() would wait for it for good (CODEX)
    struct Rollback {
      AsyncTap& tap; int slot; bool live = true;
      ~Rollback() noexcept {
        if (!live) return;
        cudaStreamSynchronize(STREAM); cudaStreamSynchronize(tap.copy);
        { std::lock_guard<std::mutex> lock(tap.mu); tap.slots[slot].busy = false; --tap.pending; }
        tap.cv.notify_all();
      }
    } rollback{*this, k};
    for (size_t q = 0; q < parts.size(); ++q)
      CK(cudaMemcpyAsync(sl.dev + offsets[q], parts[q].first, parts[q].second, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaEventRecord(sl.ready, STREAM));
    CK(cudaStreamWaitEvent(copy, sl.ready, 0));
    CK(cudaMemcpyAsync(sl.host, sl.dev, total, cudaMemcpyDeviceToHost, copy));
    CK(cudaEventRecord(sl.copied, copy));
    const bool failThrows = lfdone::failThrows || !lfdone::path.empty();
    Job job{k, std::move(offsets), std::move(done), lfio::log, failThrows};                                            // (the offering thread's log)
    { std::lock_guard<std::mutex> lock(mu); queue.push_back(std::move(job)); rollback.live = false; }
    cv.notify_one();
    return true;
  }
  // the slots given back when they hold more than `keep` bytes (after a fold, drained): a serve process must not carry
  // one large fold's taps - 0.75 GB device and pinned host after 3000 residues and 20 recycles - into every job after
  // it, and small ones are kept because pinning costs ~0.8 ms a MB to redo
  void shrink(size_t keep = (size_t)64 << 20) {
    // The writer has stopped using the slots even if it failed. Release the
    // large buffers before reporting its error to the serving thread.
    std::exception_ptr err = waitForWrites();
    size_t held = 0; for (auto& sl : slots) held += sl.cap;
    if (held > keep) {
      for (auto& sl : slots) {
        CK(lfFree(sl.dev)); CK(lfFreeHost(sl.host)); CK(cudaEventDestroy(sl.ready)); CK(cudaEventDestroy(sl.copied));
      }
      slots.clear();
    }
    propagateError(err);
  }
  // every offered job handed over (the end of a fold, before its outputs are declared written)
  void drain() { propagateError(waitForWrites()); }
  std::exception_ptr waitForWrites() {
    std::exception_ptr err;
    {
      std::unique_lock<std::mutex> lock(mu);
      cv.wait(lock, [this] { return pending == 0; });
      err = error;
      error = nullptr;
    }
    return err;
  }
  void loop() {
    for (;;) {
      Job job;
      bool skip = false;
      { std::unique_lock<std::mutex> lock(mu); cv.wait(lock, [this] { return stopping || !queue.empty(); });
        if (queue.empty()) return;
        job = std::move(queue.front()); queue.pop_front();
        skip = (error != nullptr); }
      Slot& sl = slots[job.slot];
      std::exception_ptr caught;
      cudaError_t se = cudaEventSynchronize(sl.copied);       // (this thread waits; the fold does not. After an error too:
      if (!skip) {                                            // the slot is given back below, and its copy may still run)
        if (se != cudaSuccess) {
          caught = std::make_exception_ptr(JobFailure(std::string("AsyncTap CUDA error: ") + cudaGetErrorString(se)));
        } else {
          struct WorkerTlsGuard {
            ~WorkerTlsGuard() noexcept {
              lfio::log = nullptr;
              lfdone::failThrows = false;
            }
          } tlsGuard;
          lfio::log = job.log;                                // (its lines in the job's log: --multi's threads each have one)
          lfdone::failThrows = job.failThrows;
          try {
            job.done(sl.host, job.offsets);
          } catch (...) {
            caught = std::current_exception();
          }
        }
      }
      { std::lock_guard<std::mutex> lock(mu);
        if (caught && !error) error = caught;
        sl.busy = false; --pending; }
      cv.notify_all();
    }
  }
};
inline AsyncTap& TAP() { static LF_TLS AsyncTap* tap = new AsyncTap(); return *tap; }   // (never destroyed: its thread lives with the process)
// a probability or a distance as one byte a pair, on the device, before it is tapped: x / scale, clamped
#ifdef LF_COMMON_KERNEL_DECLS
__global__ void quantiseK(const float* in, unsigned char* out, size_t n, float scale);
#else
__global__ void quantiseK(const float* in, unsigned char* out, size_t n, float scale)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (unsigned char)fminf(255.f, fmaxf(0.f, rintf(in[i] / scale)));
}
#else
;
#endif
#endif
// a file written whole: a temporary renamed into place, so a reader never sees half of one
// --frames=<dir>: made where it is missing, its parents too (mkdir -p), as a fold's --out names a path the caller chose -
// or refused, said, where it cannot be (a missing directory was a segfault at the first frame: fopen's null written to)
inline bool framesDirReady(const std::string& dir) {
  for (size_t at = 1; at <= dir.size(); ++at)
    if (at == dir.size() || dir[at] == '/') mkdir(dir.substr(0, at).c_str(), 0755);
  struct stat st;
  if (stat(dir.c_str(), &st) || !S_ISDIR(st.st_mode)) {
    fprintf(stderr, "--frames=%s: not a directory, and one cannot be made there\n", dir.c_str());
    return false;
  }
  return true;
}
// a frame a page watches for, whole or not there at all: one that cannot be written is said and left out, and the fold goes on
inline bool writeWhole(const std::string& path, const void* data, size_t bytes) {
  const std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  bool ok = f && fwrite(data, 1, bytes, f) == bytes;
  int why = errno;
  if (f && fclose(f) != 0) { if (ok) why = errno; ok = false; }
  if (ok && rename(tmp.c_str(), path.c_str()) != 0) { why = errno; ok = false; }
  if (!ok) { fprintf(stderr, "cannot write %s: %s\n", path.c_str(), strerror(why)); if (f) unlink(tmp.c_str()); }
  return ok;
}
// a square matrix as the confidence files write it - rows "[a, b, ...]" joined by ",\n  ", two decimals (matrixjson.cuh: "%.2f"'s
// bytes) - in pieces to be written in order: from 128 a side the rows are formatted on up to eight threads, each its own piece
inline std::vector<std::string> matrixText2(const float* m, int L) {
  return matrixjson::renderParts(m, L, L >= 128 ? (int)std::min<unsigned>(8, std::max<unsigned>(1, std::thread::hardware_concurrency())) : 1);
}
inline void appendMatrix2(std::string& j, const float* m, int L) { for (const auto& piece : matrixText2(m, L)) j += piece; }
inline std::vector<float> download(const float* d, size_t n) {
  std::vector<float> h(n);
  // (one wait, not two: the copy runs behind the work already on STREAM, which is not always the thread's default stream)
  CK(cudaMemcpyAsync(h.data(), d, n * 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return h;
}
// Compare a device tensor against an exported oracle tensor, if that oracle exists.
inline void check(const char* label, const float* d, size_t n, const std::string& oracle) {
  if (!M.has(oracle)) return;                     // a plain fold carries no oracle: nothing to say
  if (M.len(oracle) != n) {
    printf("  %-24s LENGTH %zu against the oracle's %zu\n", label, n, M.len(oracle)); return;
  }
  auto h = download(d, n);
  printf("  %-24s relRMS %.3e\n", label, relRms(h.data(), M.f(oracle), n));
}
inline LF_TLS bool STAGES = false;
inline LF_TLS std::map<std::string, double> STAGE_MS;
inline void stage(const char* name) {
  static LF_TLS auto last = std::chrono::steady_clock::now();
  // a launch that never ran (too much shared memory, a bad grid) reports nothing by itself: ask at
  // every stage boundary, which costs no synchronisation (IntelliFold-2's centre norm was silently
  // skipped this way)
  cudaError_t launch = cudaGetLastError();
  if (launch != cudaSuccess) { fprintf(stderr, "CUDA %s before stage %s\n", cudaGetErrorString(launch), name ? name : "(start)"); lfExit(1); }
  if (!STAGES) return;
  CK(cudaStreamSynchronize(STREAM));
  auto now = std::chrono::steady_clock::now();
  if (name) STAGE_MS[name] += std::chrono::duration<double, std::milli>(now - last).count();
  last = now;
}
#if defined(LF_HOST_UNIT)
#if LF_BODY_T
#define LF_LIN_INST template
#else
#define LF_LIN_INST extern template
#endif
LF_LIN_INST void linear<half, half>(const half*, half*, size_t, int, int, const std::string&, bool, float, float);
LF_LIN_INST void linear<float, float>(const float*, float*, size_t, int, int, const std::string&, bool, float, float);
LF_LIN_INST void linear<half, float>(const half*, float*, size_t, int, int, const std::string&, bool, float, float);
LF_LIN_INST void linear<float, half>(const float*, half*, size_t, int, int, const std::string&, bool, float, float);
#undef LF_LIN_INST
#endif
#ifndef LF_COMMON_KERNEL_DECLS
#include "elementwise.cuh"    // the element-wise kernels every port shares
#endif
