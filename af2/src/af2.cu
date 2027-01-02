#ifndef LF_KSHARD
#define LF_KSHARD 0           // (af3/src/kshard.h: the heavy kernels compile in kshardN_tu.cu)
#endif
#if defined(__CUDA_ARCH__) && LF_KSHARD == 0
// Nothing for the device compiler: every kernel launched here stands in a part or in a *_tu.cu (LF_ZERO_PART, below).
#else
#define LF_ZERO_PART 6        // (af3/src/kshard.h: the kernels of part 0 compile in kshard6_tu.cu)
#define LF_AF2_EXTRA_PARTS 1  // (af3/src/kshard.h: kshard7_tu.cu & kshard8_tu.cu take gridInK, lnGemmK, and outLn90K)
// AlphaFold 2 in CUDA: af3-any-model's AF2 multimer graph (one graph for monomer and multimer
// checkpoints, as the reference runs them), from cpp/featurise/af2-featurise's features and
// dev/tools/af2/export_weights.py's weights.
//
//   af2 <input dir> --weights=<dir> [--out=fold.pdb] [--recycles=N]   (af3-any-model's alphafold2/<model>*.bin.zst)
//   af2 <input dir> --weights=<dir> [--oracle=<dir>] ...      (export_weights.py's: DeepMind's float32)
//
// With --oracle (af2/oracle.py's dump of the reference on this same input), pass 0 is checked
// against it stage by stage.
#include "../../af3/src/kshard.h"
// AF2 has pair C=128 (no wide Hopper pair C>=320) and head dims D in {16,32,64} (no D=48 token attention).
#ifndef LF_NO_WIDE90
#define LF_NO_WIDE90 1
#endif
#ifndef LF_NO_TOK48
#define LF_NO_TOK48 1
#endif
#define LF_TLS thread_local      // every mutable global a thread's own: --multi (see multiMain)
#define LF_ACC16 1                // the flash, grid output and transition kernels accumulate in f16 (af3/src/flash.cuh)
// ...and its output: stdout, stderr and printf through the thread's job log when --multi's serveJobs has set one
// (lfio::log, af3/src/common.cuh), the process's otherwise - every system header that names them first
#define LF_FLASH90_LINKED 1    // (af3's flash90*.cu units are linked in - build.sh - and flash90.cuh launches theirs)
#ifndef LF_AF2_PAIR_FUSE
#define LF_AF2_PAIR_FUSE 1     // (build.sh af2 --define=LF_AF2_PAIR_FUSE=0: unfused toutg90K + gin90K + goutg90K)
#endif
#ifndef LF_AF2_TOUT_TIN
#define LF_AF2_TOUT_TIN 1      // (build.sh af2 --define=LF_AF2_TOUT_TIN=0: unfused outgoing toutg90K + incoming tin90K)
#endif
#ifndef LF_AF2_TOUT_TIN8
#define LF_AF2_TOUT_TIN8 1     // (build.sh af2 --define=LF_AF2_TOUT_TIN8=0: 2-WG tin90 + unfused --fp8 outgoing tout/incoming tin)
#endif
#ifndef LF_AF2_TOUT_TIN8_E8
#define LF_AF2_TOUT_TIN8_E8 1  // (build.sh af2 --define=LF_AF2_TOUT_TIN8_E8=0: opt out of FP32-accum 3-WG toutgTin90K8 + pass-0 E4M3 outgoing prod at L>528 !edge; =2: expand fusion to L>=193, retain product threshold)
#endif
#ifndef LF_AF2_MULTI_VSMOOTH
#define LF_AF2_MULTI_VSMOOTH 0 // opt-in V-Smooth (deferVBias + V8T=2) for AF2 Multimer dense --fp8 (8a0/8a2)
#endif
#include "../../af3/src/tout90_af2.h"
#ifndef LF_AF2_SP
#define LF_AF2_SP 0
#endif
#define LF_PAIR90_TU_SPLIT 1   // (af3's tout90_tu.cu and gout90_tu.cu are linked in - build.sh)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cctype>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <thread>
#include <mutex>
#include <functional>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <array>
#include <deque>
#include <condition_variable>
#include <unistd.h>
#include <fcntl.h>
#include <dirent.h>
#include <sys/stat.h>
#define LF_LOG_DECLARED
namespace lfio {
inline thread_local FILE* log = nullptr; inline thread_local bool perThread = false;
inline FILE* processOut() { return stdout; }
inline FILE* processErr() { return stderr; }
}
#undef stdout
#undef stderr
#define stdout (::lfio::log ? ::lfio::log : ::lfio::processOut())
#define stderr (::lfio::log ? ::lfio::log : ::lfio::processErr())
#define printf(...) std::fprintf(stdout, __VA_ARGS__)
#include "../../cpp/featurise/af2_seed.h"
#include "../../cpp/featurise/standalone_api.h"
#include "../../cpp/featurise/run_flags.h"
#include <sys/stat.h>
#include <unistd.h>
#include <thread>
#include <cerrno>
#include "templates.cuh"
// The explicit lists for parts 1-5 & 7 need no further headers. Part 6 owns the remaining kernels.
// evoformer_driver_tu.cu (LF_AF2_EVO_HOST == 1) stops here after compiling evoformer.cuh and templates.cuh.
#if (!defined(LF_AF2_EVO_HOST) || !LF_AF2_EVO_HOST) && (!LF_KSHARD_EXPLICIT || LF_KSHARD == 0 || LF_KSHARD == LF_ZERO_PART)
// (AlphaFold 2 monomers with templates: the template pair stack runs in the first pass only; 0: in every pass)
#ifndef LF_AF2_TMPL_ONCE
#define LF_AF2_TMPL_ONCE 1
#endif
#ifdef AF2_DROPOUT_TEST
#include "dropout_test.cuh"
#endif
#include "../../cpp/featurise/ptm.h"   // (the pTM family's one definition: AF3's chain-level scores, every port's)
#include "structure.cuh"
#include "../../cpp/structure.h"
#include "../../af3/src/profile.cuh"
#include "../../cpp/featurise/af2_weights.h"   // the weight walk: af3-any-model's checkpoint read as published
#include "af2_pdb.h"
#include "af2_post.cuh"
// a chain's PDB letter, the page's (shared/af3/structure/pdb.js): upper case, lower case, then digits - it was 'A' + at
// most 25, so a 27th chain on wrote as Z beside the 26th and every reader merged them (45 copies of 6MRR: 26 chains)
inline char pdbChain(int k) {
  static const char CHAINS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const int m = k % 62;
  return CHAINS[m < 0 ? m + 62 : m];
}

static const char* RESTYPE3[21] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
                                   "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK"};
static const char* ATOM37[37] = {"N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2",
                                 "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1",
                                 "OE2", "CH2", "NH1", "NH2", "OH", "CZ", "CZ2", "CZ3", "NZ", "OXT"};

// mean over bins of softmax(logits) * centres, per row
static std::vector<float> expectation(const std::vector<float>& logits, size_t rows, int bins, const std::vector<float>& centres) {
  std::vector<float> out(rows);
  for (size_t r = 0; r < rows; ++r) {
    const float* l = logits.data() + r * bins;
    float mx = -INFINITY; for (int b = 0; b < bins; ++b) mx = std::max(mx, l[b]);
    double s = 0, e = 0;
    for (int b = 0; b < bins; ++b) { double p = std::exp(l[b] - mx); s += p; e += p * centres[b]; }
    out[r] = (float)(e / s);
  }
  return out;
}
// AF2's three per-pair reductions on the device, one warp a pair (each was a host pass over pairs x 64 logits with an exp
// per bin - with the logits' two 17 MB downloads, most of the 218 ms between a 261-residue fold's last pass and its
// result): the PAE expectation and the pair's TM term (confidence.compute_tm's, before its row means), and the distogram's
// P(< 8 A). Double accumulation in a warp-shuffle tree (2 bins a lane); the exp is the device's.
__global__ void paeTmPairsK(const float* logits, size_t pairs, float d0, float* pae, double* tm)
#if LF_OWN(0)
{
  size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (r >= pairs) return;
  const float* l = logits + r * 64;
  float l0 = l[lane], l1 = l[lane + 32], mx = fmaxf(l0, l1);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  double s = 0, e = 0, t = 0;
  for (int k = 0; k < 2; ++k) {
    int b = lane + k * 32;
    float c = b < 63 ? b * 0.5f + 0.25f : 62 * 0.5f + 0.25f + 0.5f;
    double p = expf((k ? l1 : l0) - mx);
    s += p; e += p * c; t += p / (1 + (c / d0) * (c / d0));
  }
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(~0u, s, o);
    e += __shfl_xor_sync(~0u, e, o);
    t += __shfl_xor_sync(~0u, t, o);
  }
  if (lane == 0) { pae[r] = (float)(e / s); tm[r] = t / s; }
}
#else
;
#endif
__global__ void contactPairsK(const float* logits, size_t pairs, float* out)
#if LF_OWN(0)
{
  size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (r >= pairs) return;
  const float* l = logits + r * 64;
  float l0 = l[lane], l1 = l[lane + 32], mx = fmaxf(l0, l1);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  double e0 = expf(l0 - mx), e1 = expf(l1 - mx);
  double s = e0 + e1, near = lane <= 18 ? e0 : 0.0;
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(~0u, s, o);
    near += __shfl_xor_sync(~0u, near, o);
  }
  if (lane == 0) out[r] = (float)(near / s);
}
#else
;
#endif
// Fused symmetriseK + contactPairsK over the upper triangle (i <= j), mirroring to (j, i) since
// dh[i,j] + dh[j,i] is bit-identical to dh[j,i] + dh[i,j]: eliminates head.dgram (256*L^2 bytes),
// the symmetriseK pass, and half of all contact softmax work.
__global__ void contactSymPairsK(const float* __restrict__ dh, int L, float* __restrict__ out)
#if LF_OWN(0)
{
  const int i = blockIdx.y;
  const int j = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (j >= L || j < i) return;
  const float* a = dh + ((size_t)i * L + j) * 64;
  const float* b = dh + ((size_t)j * L + i) * 64;
  float l0 = a[lane] + b[lane], l1 = a[lane + 32] + b[lane + 32], mx = fmaxf(l0, l1);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  double e0 = expf(l0 - mx), e1 = expf(l1 - mx);
  double s = e0 + e1, near = lane <= 18 ? e0 : 0.0;
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(~0u, s, o);
    near += __shfl_xor_sync(~0u, near, o);
  }
  if (lane == 0) {
    float v = (float)(near / s);
    out[(size_t)i * L + j] = v;
    if (i != j) out[(size_t)j * L + i] = v;
  }
}
#else
;
#endif
// AlphaFold 3's INTERFACE TM term (cpp/featurise/ptm.h), what the chain-level scores are reduced from - the page's
// AF2 reads the same (shared/heads/tm-score.js): each pair's softmax against 1 / (1 + c^2 / d0^2) at d0 of its chain
// pair's tokens (the chain's own on the diagonal, the two chains' summed off it). logits [rows, 64] the pairs r0 + r of
// the L x L; chainOf the dense chain index (ptm::Layout), d0s [nc][nc]
__global__ void tmInterfaceK(const float* logits, size_t rows, size_t r0, int L, const int* chainOf, int nc,
                             const float* d0s, double* out)
#if LF_OWN(0)
{
  size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const size_t p = r0 + r;
  const float d0 = d0s[chainOf[p / L] * nc + chainOf[p % L]];
  const float* l = logits + r * 64;
  float l0 = l[lane], l1 = l[lane + 32], mx = fmaxf(l0, l1);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  double s = 0, t = 0;
  for (int k = 0; k < 2; ++k) {
    int b = lane + k * 32;
    float c = b < 63 ? b * 0.5f + 0.25f : 62 * 0.5f + 0.25f + 0.5f;
    double e = expf((k ? l1 : l0) - mx);
    s += e; t += e / (1 + (c / d0) * (c / d0));
  }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); t += __shfl_xor_sync(~0u, t, o); }
  if (lane == 0) out[p] = t / s;
}
#else
;
#endif
// paeTmPairsK + tmInterfaceK in one warp-cooperative pass over the 64 PAE logits (one load, one max, one expf per bin),
// preserving exact arithmetic and warp-reduction order so PAE, global TM and interface TM stay bit-identical.
__global__ void paeTmInterfacePairsK(const float* __restrict__ logits, size_t rows, size_t r0, int L, float d0,
                                     const int* __restrict__ chainOf, int nc, const float* __restrict__ d0s,
                                     float* __restrict__ pae, double* __restrict__ tm, double* __restrict__ tmI)
#if LF_OWN(0)
{
  size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const size_t p = r0 + r;
  const float d0i = d0s[chainOf[p / L] * nc + chainOf[p % L]];
  const float* l = logits + r * 64;
  float l0 = l[lane], l1 = l[lane + 32], mx = fmaxf(l0, l1);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  double s = 0, e = 0, t = 0, ti = 0;
  for (int k = 0; k < 2; ++k) {
    int b = lane + k * 32;
    float c = b < 63 ? b * 0.5f + 0.25f : 62 * 0.5f + 0.25f + 0.5f;
    double w = expf((k ? l1 : l0) - mx);
    s += w;
    e += w * c;
    t += w / (1 + (c / d0) * (c / d0));
    ti += w / (1 + (c / d0i) * (c / d0i));
  }
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(~0u, s, o);
    e += __shfl_xor_sync(~0u, e, o);
    t += __shfl_xor_sync(~0u, t, o);
    ti += __shfl_xor_sync(~0u, ti, o);
  }
  if (lane == 0) { pae[r] = (float)(e / s); tm[r] = t / s; tmI[r] = ti / s; }
}
#else
;
#endif
// Per-row FP64 reductions of final tmT [b, L] -> rows [L, 2] (all, inter-chain) and tmI [b, L] -> out [L, nc]
// for row chunk [i0, i0 + b), eliminating 16*L^2 device VRAM, 16*L^2 D2H copies, and host O(L^2) scoring loops.
__global__ void tmFinalRowsAtK(const double* __restrict__ tm, const int* __restrict__ asym, double* __restrict__ rows, int L, int i0)
#if LF_OWN(0)
{
  const int il = blockIdx.x, i = i0 + il;
  const int ai = asym[i];
  __shared__ double s[2][256];
  double sum = 0, isum = 0;
  for (int j = threadIdx.x; j < L; j += blockDim.x) {
    double v = tm[(size_t)il * L + j];
    sum += v;
    if (ai != asym[j]) isum += v;
  }
  s[0][threadIdx.x] = sum; s[1][threadIdx.x] = isum;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) { s[0][threadIdx.x] += s[0][threadIdx.x + o]; s[1][threadIdx.x] += s[1][threadIdx.x + o]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { rows[2 * i] = s[0][0]; rows[2 * i + 1] = s[1][0]; }
}
#else
;
#endif
__global__ void tmFinalChainRowsAtK(const double* __restrict__ tmI, const int* __restrict__ chainOf, double* __restrict__ out,
                                    int L, int nc, int i0)
#if LF_OWN(0)
{
  // (eight chains a sweep over the row, each thread's own sums and then a fixed tree: the same bits every run, where
  // atomics into one shared slot a chain add in whatever order the threads arrive)
  const int il = blockIdx.x;
  __shared__ double sh[256];
  for (int k0 = 0; k0 < nc; k0 += 8) {
    double loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
      const int c = chainOf[j] - k0;
      if (c >= 0 && c < 8) loc[c] += tmI[(size_t)il * L + j];
    }
    for (int k = 0; k < 8 && k0 + k < nc; ++k) {
      sh[threadIdx.x] = loc[k];
      __syncthreads();
      for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
      }
      if (threadIdx.x == 0) out[(size_t)(i0 + il) * nc + k0 + k] = sh[0];
      __syncthreads();
    }
  }
}
#else
;
#endif
#ifndef LF_AF2_FUSE_PAE_TM
#define LF_AF2_FUSE_PAE_TM 1       // (build.sh af2 --define=LF_AF2_FUSE_PAE_TM=0: separate paeTmPairsK + tmInterfaceK)
#endif
#ifndef LF_AF2_FINAL_TM_GPU
#define LF_AF2_FINAL_TM_GPU 1      // (build.sh af2 --define=LF_AF2_FINAL_TM_GPU=0: download 16*L^2 tmT/tmI to host)
#endif
#ifndef LF_AF2_FUSE_SYM_CONTACT
#define LF_AF2_FUSE_SYM_CONTACT 1  // (build.sh af2 --define=LF_AF2_FUSE_SYM_CONTACT=0: separate symmetriseK + contactPairsK)
#endif
// the predicted TM-score from the per-pair terms: the best row's mean (over the other chains' columns for the interface)
static float tmFromTerms(const std::vector<double>& tm, int L, const std::vector<int>& asym, bool interface) {
  float best = 0;
  for (int i = 0; i < L; ++i) {
    double sum = 0, count = 0;
    for (int j = 0; j < L; ++j) {
      if (interface && asym[i] == asym[j]) continue;
      sum += tm[(size_t)i * L + j]; count += 1;
    }
    if (count > 0) best = std::max(best, (float)(sum / (count + 1e-8)));
  }
  return best;
}

// a synthetic input of the given shapes (what export_input.mjs writes, its values arbitrary), in
// /dev/shm, for --warm: folding it loads what the real input's fold will need while that is exported
static std::string writeWarmInput(int L, int N, int E, int T) {
  std::string dir = "/dev/shm/af2-warm-" + std::to_string(getpid()) + "-" + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()) % 1000000);
  if (mkdir(dir.c_str(), 0755) && errno != EEXIST) { fprintf(stderr, "cannot make %s\n", dir.c_str()); lfExit(1); }
  FILE* bin = openOut(dir + "/model.bin", "wb");
  std::string idx; size_t offset = 0;
  auto put = [&](char kind, const std::string& name, size_t n, float fv, bool cycle = false) {
    std::vector<uint32_t> v(n);
    for (size_t i = 0; i < n; ++i) {
      if (kind == 'i') { int x = cycle ? (int)(i % 20) : (int)fv; memcpy(&v[i], &x, 4); }
      else { float x = fv; memcpy(&v[i], &x, 4); }
    }
    fwrite(v.data(), 4, n, bin);
    idx += std::string(1, kind) + " " + name + " " + std::to_string(offset) + " " + std::to_string(n) + "\n";
    offset += n;
  };
  put('i', "aatype", L, 0, true);
  { std::vector<int> ri(L); for (int i = 0; i < L; ++i) ri[i] = i;
    fwrite(ri.data(), 4, L, bin); idx += "i residue_index " + std::to_string(offset) + " " + std::to_string(L) + "\n"; offset += L; }
  put('t', "seq_mask", L, 1);
  put('i', "asym_id", L, 0); put('i', "entity_id", L, 0); put('i', "sym_id", L, 0);
  put('t', "f0/msa_feat", (size_t)N * L * 49, 0); put('t', "f0/msa_mask", (size_t)N * L, 1);
  put('i', "f0/extra_msa", (size_t)E * L, 0); put('t', "f0/extra_has_deletion", (size_t)E * L, 0);
  put('t', "f0/extra_deletion_value", (size_t)E * L, 0); put('t', "f0/extra_msa_mask", (size_t)E * L, E > 1 ? 1 : 0);
  if (T > 0) {
    put('i', "t/aatype", (size_t)T * L, 0, true); put('t', "t/positions", (size_t)T * L * 37 * 3, 0);
    put('t', "t/mask", (size_t)T * L * 37, 1);
    idx += "m meta/templates " + std::to_string(T) + "\n";
  }
  idx += "m meta/tokens " + std::to_string(L) + "\nm meta/msa_rows " + std::to_string(N) + "\nm meta/extra_rows " +
         std::to_string(E) + "\nm meta/passes 1\n";
  fclose(bin);
  FILE* f = openOut(dir + "/model.idx", "w"); fputs(idx.c_str(), f); fclose(f);
  return dir;
}
// AlphaFold 3's confidence files beside the PDB, as af3 writes them (sampler.cuh) and the page's
// archive reads them: <stem>_confidences.json - atom_plddts in the PDB's atom order, the expected PAE
// (AF2's 64 bins, centres as paeTmPairsK's), contact_probs = P(Cb distance < 8 A) from the distogram
// where the weights carry its head (the page's multimer bundle does not), the token layout - and
// <stem>_summary_confidences.json (pTM, ipTM for a complex, mean pLDDT)
static inline std::vector<float> contactsChunked(const float* pair, int L);   // (below)
static inline void distogramChunked(const float* pair, int L, const std::string& path);   // (below)
static LF_TLS bool saveDistogram = false;   // --save-distogram: <stem>_distogram.npy, the head's probabilities, as cf-af3's
static int writeConfidences(const std::string& pdb, const float* pair, int L, const float* mask37, const std::vector<int>& aatype,
                     const std::vector<int>& asym, const std::vector<int>& ri, int firstAsym,
                     const std::vector<float>& plddt, const std::vector<float>& pae, float ptm, float iptm,
                     double mean, const ptm::Chains& cs, const ptm::Layout& chainLayout) {
  std::string stem = pdb.size() > 4 && (pdb.substr(pdb.size() - 4) == ".pdb" || cifPath(pdb)) ? pdb.substr(0, pdb.size() - 4) : pdb;
  size_t pairs = (size_t)L * L;
#if !LF_AF2_FAST_POST
  std::vector<float> centres(64);
  for (int b = 0; b < 63; ++b) centres[b] = b * (31.f / 62) + 31.f / 124;
  centres[63] = centres[62] + 31.f / 62;
#endif
  std::vector<float> contact;
  if (M.has("w/distogram_head/half_logits/weights") && AF2_TIGHT) {
    contact = contactsChunked(pair, L);
  } else if (M.has("w/distogram_head/half_logits/weights")) {
    float* dh = scratch<float>("head.dgramHalf", pairs * 64);
    linearB(pair, "distogram_head/half_logits", -1, dh, pairs, 128, 64);
    float* cp = scratch<float>("head.contactP", pairs);      // (bins 0..18 lie below 8 A: breaks 2.3125 + 0.3125 b)
    if (LF_AF2_FUSE_SYM_CONTACT) {
      contactSymPairsK<<<dim3((unsigned)((L + 7) / 8), (unsigned)L), 256, 0, STREAM>>>(dh, L, cp);
    } else {
      float* dg = scratch<float>("head.dgram", pairs * 64);
      symmetriseK<<<blocks(pairs * 64), 256, 0, STREAM>>>(dh, dg, L, 64);
      contactPairsK<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(dg, pairs, cp);
    }
    contact = download(cp, pairs);
  }
  if (saveDistogram) {   // the distogram head's probabilities (L x L x 64, softmax over the bins), as cf-af3 writes them
    if (!M.has("w/distogram_head/half_logits/weights")) { fprintf(stderr, "--save-distogram: this checkpoint has no distogram head\n"); return 1; }
    distogramChunked(pair, L, stem + "_distogram.npy");
  }
#if LF_AF2_FAST_POST
  af2_post::writeConfidenceFiles(
      pdb, stem, L, mask37, aatype.data(), asym.data(), ri.data(), firstAsym,
      plddt.data(), contact, pae, ptm, iptm, mean, cs, chainLayout, pdbChain,
      [](const std::string& path) { return openOut(path, "w"); },
      [](FILE* fp, const std::string& path) { closeOut(fp, path); });
#else
  auto chainId = [&](int i) { return cifPath(pdb) ? chainLabel(asym[i] - firstAsym + 1) : std::string(1, pdbChain(asym[i] - firstAsym)); };
  auto matrix = [&](FILE* f, const std::vector<float>& m) {
    std::string j; appendMatrix2(j, m.data(), L); fwrite(j.data(), 1, j.size(), f);
  };
  FILE* f = openOut(stem + "_confidences.json", "w");
  std::string chains, values;
  for (int i = 0; i < L; ++i) {
    int aa = std::min(std::max(aatype[i], 0), 20);
    for (int a = 0; a < 37; ++a) {
      if (mask37[aa * 37 + a] == 0) continue;
      char v[24]; snprintf(v, sizeof v, "%.2f", plddt[i]);
      chains += std::string(chains.empty() ? "\"" : ", \"") + chainId(i) + "\"";
      values += std::string(values.empty() ? "" : ", ") + v;
    }
  }
  fprintf(f, "{\"atom_chain_ids\": [%s],\n \"atom_plddts\": [%s],\n", chains.c_str(), values.c_str());
  if (!contact.empty()) { fprintf(f, " \"contact_probs\": "); matrix(f, contact); fprintf(f, ",\n"); }
  fprintf(f, " \"pae\": "); matrix(f, pae);
  fprintf(f, ",\n \"token_chain_ids\": [");
  for (int i = 0; i < L; ++i) fprintf(f, "%s\"%s\"", i ? ", " : "", chainId(i).c_str());
  fprintf(f, "],\n \"token_res_ids\": [");
  for (int i = 0; i < L; ++i) fprintf(f, "%s%d", i ? ", " : "", ri[i] + 1);
  fprintf(f, "]}\n");
  closeOut(f, stem + "_confidences.json");
  // the chain-level fields under AlphaFold 3's names and definitions (cpp/featurise/ptm.h), as af3 and ef2
  // write them and the page's AF2 archive does: chain_ptm, chain_iptm (a complex), chain_pair_iptm, chain_pair_pae_min
  // and chain_plddt, each in chain order
  const int nc = chainLayout.nc();
  auto num = [](FILE* g, double v) { if (std::isfinite(v)) fprintf(g, "%.4f", v); else fprintf(g, "null"); };
  auto list = [&](FILE* g, const char* key, const std::vector<double>& v) {
    fprintf(g, "\"%s\": [", key);
    for (int a = 0; a < (int)v.size(); ++a) { if (a) fprintf(g, ", "); num(g, v[a]); }
    fprintf(g, "], ");
  };
  auto square = [&](FILE* g, const char* key, const std::vector<double>& m) {
    fprintf(g, "\"%s\": [", key);
    for (int a = 0; a < nc; ++a) {
      fprintf(g, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(g, ", "); num(g, m[(size_t)a * nc + b]); }
      fprintf(g, "]");
    }
    fprintf(g, "], ");
  };
  std::vector<double> paeMin((size_t)nc * nc, INFINITY), chainPlddt(nc, 0), count(nc, 0);
  for (int i = 0; i < L; ++i) {
    chainPlddt[chainLayout.of[i]] += plddt[i]; count[chainLayout.of[i]] += 1;
    for (int j = 0; j < L; ++j) {
      double& m = paeMin[(size_t)chainLayout.of[i] * nc + chainLayout.of[j]];
      m = std::min(m, (double)pae[(size_t)i * L + j]);
    }
  }
  for (int a = 0; a < nc; ++a) chainPlddt[a] /= count[a];
  f = openOut(stem + "_summary_confidences.json", "w");
  fprintf(f, "{");
  list(f, "chain_ptm", cs.ptm);
  if (nc > 1) list(f, "chain_iptm", cs.iptm);
  square(f, "chain_pair_iptm", cs.pair);
  square(f, "chain_pair_pae_min", paeMin);
  list(f, "chain_plddt", chainPlddt);
  fprintf(f, "\"ptm\": %.4f, \"iptm\": %s, \"mean_plddt\": %.2f}\n", ptm,
          std::isfinite(iptm) ? std::to_string(iptm).c_str() : "null", mean);
  closeOut(f, stem + "_summary_confidences.json");
#endif
  return 0;
}

// --frames=DIR: each pass streamed as the page shows a local AF2 fold's - its structure (superposed onto
// the first pass's, pLDDT in the B factors), its pLDDT, pTM and ipTM, its PAE and contact map - through
// common.cuh's AsyncTap, so the fold does not wait for them: pass-PP-of-NN.pdb / .json, pae-PP-of-NN.u8
// (PAE / 0.125, a byte a pair), contacts-PP-of-NN.u8 (probability * 255; where the weights carry the
// distogram head)
static LF_TLS std::string FRAMES_DIR;
// a pair's expected PAE and its pTM term (confidence.compute_tm's), from its 64 logits - reduced on the
// device, because the logits are 64 floats a pair (17 MB a pass at 261 residues) and these are two
__global__ void paeTmK(const float* logits, size_t pairs, float d0, float* pae, float* tm)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (ij >= pairs) return;
  const float* l = logits + ij * 64;
  const float step = 31.f / 62;
  float l0 = l[lane], l1 = l[lane + 32], mx = fmaxf(l0, l1);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float s = 0, e = 0, t = 0;
  for (int k = 0; k < 2; ++k) {
    int b = lane + k * 32;
    float c = b < 63 ? b * step + step / 2 : 62 * step + step / 2 + step;
    float p = expf((k ? l1 : l0) - mx);
    s += p; e += p * c; t += p / (1 + (c / d0) * (c / d0));
  }
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(~0u, s, o);
    e += __shfl_xor_sync(~0u, e, o);
    t += __shfl_xor_sync(~0u, t, o);
  }
  if (lane == 0) { pae[ij] = e / s; tm[ij] = t / s; }
}
#else
;
#endif
#ifndef LF_AF2_TAP_OPT
#define LF_AF2_TAP_OPT 1           // (build.sh af2 --define=LF_AF2_TAP_OPT=0: full paeTmK + host O(L^2) tap TM)
#endif
// TM-only variant of paeTmK for tapPass when --frames is off (WARP #8071580364): skips the PAE expectation
// sum, shuffle, division and 4*L^2 paeF write. Bit-identical tm[ij] to paeTmK.
__global__ void tmOnlyK(const float* __restrict__ logits, size_t pairs, float d0, float* __restrict__ tm)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (ij >= pairs) return;
  const float* l = logits + ij * 64;
  const float step = 31.f / 62;
  float l0 = l[lane], l1 = l[lane + 32], mx = fmaxf(l0, l1);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float s = 0, t = 0;
  for (int k = 0; k < 2; ++k) {
    int b = lane + k * 32;
    float c = b < 63 ? b * step + step / 2 : 62 * step + step / 2 + step;
    float p = expf((k ? l1 : l0) - mx);
    s += p; t += p / (1 + (c / d0) * (c / d0));
  }
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(~0u, s, o);
    t += __shfl_xor_sync(~0u, t, o);
  }
  if (lane == 0) tm[ij] = t / s;
}
#else
;
#endif
// Per-row FP64 sums of tapPass's float tm[L, L] (KITE #8071595798): outputs [L, 2] = (all-column sum, inter-chain sum),
// cutting D2H transfer and pinned reservation from 4*L^2 to 16*L bytes. For L <= 8192 and finite TM terms in [2^-16, 2),
// every binary32 value is an exact multiple of 2^-39 and every partial sum < 2^14, so the FP64 tree sum is bit-exact.
__global__ void tmTapRowsK(const float* __restrict__ tm, const int* __restrict__ asym, double* __restrict__ rows, int L)
#if LF_OWN(0)
{
  const int i = blockIdx.x;
  const int ai = asym[i];
  __shared__ double s[2][256];
  double sum = 0, isum = 0;
  for (int j = threadIdx.x; j < L; j += blockDim.x) {
    double v = (double)tm[(size_t)i * L + j];
    sum += v;
    if (ai != asym[j]) isum += v;
  }
  s[0][threadIdx.x] = sum; s[1][threadIdx.x] = isum;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) { s[0][threadIdx.x] += s[0][threadIdx.x + o]; s[1][threadIdx.x] += s[1][threadIdx.x + o]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { rows[2 * i] = s[0][0]; rows[2 * i + 1] = s[1][0]; }
}
#else
;
#endif
// P(distance < 8 A) from the symmetrised distogram logits: bins 0..18 (breaks 2.3125 + 0.3125 b)
__global__ void contact8K(const float* logits, size_t pairs, float* out)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (ij >= pairs) return;
  const float* l = logits + ij * 64;
  float l0 = l[lane], l1 = l[lane + 32], mx = fmaxf(l0, l1);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float p0 = expf(l0 - mx), p1 = expf(l1 - mx);
  float s = p0 + p1, near = lane <= 18 ? p0 : 0.f;
  for (int o = 16; o; o >>= 1) {
    s += __shfl_xor_sync(~0u, s, o);
    near += __shfl_xor_sync(~0u, near, o);
  }
  if (lane == 0) out[ij] = near / s;
}
#else
;
#endif

// On a card short of room the pair heads never hold [pairs, 64] logits whole: the distogram's contact
// probabilities a block of rows at a time (a row's symmetrised logit is its own half plus the transposed
// pair's), and the PAE logits a chunk of pairs at a time into `onChunk`.
inline std::vector<float> contactsChunked(const float* pair, int L) {
  size_t pairs = (size_t)L * L;
  size_t R = std::max<size_t>(1, std::min<size_t>(L, AF2_CHUNK / ((size_t)L * 128)));
  float* rowsT = scratch<float>("head.rowsT", R * L * 128);
  float* a = scratch<float>("head.dgramHalf", R * L * 64); float* b = scratch<float>("head.dgramHalfT", R * L * 64);
  float* c = scratch<float>("head.contact", pairs);
  for (size_t r0 = 0; r0 < (size_t)L; r0 += R) {
    size_t r = std::min(R, (size_t)L - r0), rows = r * L;
    linearB(pair + r0 * L * 128, "distogram_head/half_logits", -1, a, rows, 128, 64);
    gatherColumnsK<<<blocks(rows * 128), 256, 0, STREAM>>>(pair, rowsT, L, 128, r0, r);
    linearB(rowsT, "distogram_head/half_logits", -1, b, rows, 128, 64);
    addK2<<<blocks(rows * 16), 256, 0, STREAM>>>(a, b, rows * 64);
    contact8K<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(a, rows, c + r0 * L);
  }
  std::vector<float> out = download(c, pairs);
  releaseScratch({ "head.rowsT", "head.dgramHalf", "head.dgramHalfT", "head.contact" });
  return out;
}
// --save-distogram: the distogram head's probabilities (L x L x 64, the softmax over the bins), written a block of rows at
// a time as contactsChunked computes them - the [pairs, 64] logits are never whole, on the device or on the host
inline void distogramChunked(const float* pair, int L, const std::string& path) {
  size_t R = std::max<size_t>(1, std::min<size_t>(L, AF2_CHUNK / ((size_t)L * 128)));
  float* rowsT = scratch<float>("head.rowsT", R * L * 128);
  float* a = scratch<float>("head.dgramHalf", R * L * 64); float* b = scratch<float>("head.dgramHalfT", R * L * 64);
  FILE* f = openNpy(path, {(size_t)L, (size_t)L, (size_t)64});
  for (size_t r0 = 0; r0 < (size_t)L; r0 += R) {
    size_t r = std::min(R, (size_t)L - r0), rows = r * L;
    linearB(pair + r0 * L * 128, "distogram_head/half_logits", -1, a, rows, 128, 64);
    gatherColumnsK<<<blocks(rows * 128), 256, 0, STREAM>>>(pair, rowsT, L, 128, r0, r);
    linearB(rowsT, "distogram_head/half_logits", -1, b, rows, 128, 64);
    addK2<<<blocks(rows * 16), 256, 0, STREAM>>>(a, b, rows * 64);     // (a row's half plus the transposed pair's)
    std::vector<float> p = download(a, rows * 64);
    for (size_t q = 0; q < rows; ++q) {   // (max-shifted, the sum in double: af3.cu's)
      float* v = p.data() + q * 64; float mx = v[0];
      for (int k = 1; k < 64; ++k) mx = std::max(mx, v[k]);
      double sum = 0; for (int k = 0; k < 64; ++k) { v[k] = std::exp(v[k] - mx); sum += v[k]; }
      for (int k = 0; k < 64; ++k) v[k] = (float)(v[k] / sum);
    }
    fwrite(p.data(), sizeof(float), p.size(), f);
  }
  closeNpy(f, path);
  releaseScratch({ "head.rowsT", "head.dgramHalf", "head.dgramHalfT" });
}
inline void paeChunked(const float* pair, int L, const std::function<void(const float*, size_t, size_t)>& onChunk) {
  size_t pairs = (size_t)L * L, per = std::max<size_t>(1, std::min(pairs, AF2_CHUNK / 64));
  float* lg = scratch<float>("head.paeChunk", per * 64);
  for (size_t r0 = 0; r0 < pairs; r0 += per) {
    size_t r = std::min(per, pairs - r0);
    linearB(pair + r0 * 128, "predicted_aligned_error_head/logits", -1, lg, r, 128, 64);
    onChunk(lg, r0, r);
  }
}
// --raw-confidences: beside the PDB, the confidences at full precision - <stem>_raw_confidences.json (pLDDT a
// residue, the expected PAE, pTM, ipTM) and <stem>_pae_logits.f32 (the PAE head's 64 logits a pair, L x L x 64) -
// which upstream's AF2 oracle reduces per chain and per chain pair (cpp/rfd4p/src/oracle.h)
static LF_TLS bool RAW_CONFIDENCES = false;

// --tolerance=<A>: the page's early stop (shared/af2/model/recycle-convergence.js, ColabFold's compute_tol) -
// after each pass from the second on, the RMS change of every C-alpha pair distance against the last pass,
// over the sequence mask; the fold stops when it is strictly below this. 0 runs every pass.
static LF_TLS bool saveEmbeddings = false, embeddingsOnly = false;
static LF_TLS double TOLERANCE = 0;
static double caPairChange(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& mask, int L) {
#if LF_AF2_FAST_POST
  return af2_post::caPairChange(a.data(), b.data(), mask.data(), L);
#else
  double sum = 0, weights = 0;
  for (int i = 0; i < L; ++i)
    for (int j = 0; j < L; ++j) {
      double w = (double)mask[i] * mask[j];
      if (w == 0) continue;
      double pa = 0, pb = 0;
      for (int x = 0; x < 3; ++x) {
        double da = a[((size_t)i * 37 + 1) * 3 + x] - a[((size_t)j * 37 + 1) * 3 + x];
        double db = b[((size_t)i * 37 + 1) * 3 + x] - b[((size_t)j * 37 + 1) * 3 + x];
        pa += da * da; pb += db * db;
      }
      double d = std::sqrt(pa) - std::sqrt(pb);
      sum += d * d * w; weights += w;
    }
  return std::sqrt(sum / weights + 1e-8);
#endif
}

// one input, already loaded: the passes, the heads and the PDB. warm: the embedder, ONE block of
// each stack, the structure module and the heads, nothing written - every kernel loaded, every
// cuBLASLt plan and scratch buffer made, at this input's shapes
// --relax: AlphaFold2's amber relax on the fold (omm/relax: run_alphafold.py's settings), written beside it as
// <stem>_relaxed.pdb - natively, on this GPU (omm/relax/relax_lib.cu)
namespace omm_relax { std::string relaxPdbText(const std::string& pdb, int maxOuter, int maxIterations, unsigned seed, std::string& summary); }
static LF_TLS bool RELAX = false;
// The repository's one rule for a float flag, cpp/featurise/run_flags.h: no sign, no
// whitespace, no hex, the whole string, finite, >= 0.  This read it with a bare strtod,
// which takes a C99 hex float - so --tolerance=0x5 was accepted and meant 5.0, and
// --tolerance=+1 was accepted, where every other port refuses both (colabfold-cuda #574).
// A mistyped 0.5 became a fold at a different tolerance instead of a refusal.
static bool parseTolerance(const char* s, double& out) {
  return lf::doubleFlag("--tolerance", s, out, 0.0);
}
struct DropoutOptions {
  bool enabled = false;
  long long seed = -1;    // prepared input's seed, else zero
  bool setSeed(const char* s) {
    if (lf::parseAf2DropoutSeed(s, seed)) return true;
    fprintf(stderr, "expected one --seed=N between 0 and 4294967295\n");
    return false;
  }
};

#if LF_AF2_MSA16_SP_ON
static inline cudaError_t releaseAf2Msa16SpBuf(bool syncBeforeFree) {
  auto& st = af2msa16sp::state();
  auto& mw = seer::metaDev16Wide();
  cudaError_t firstErr = cudaSuccess;
  auto keepErr = [&](cudaError_t e) { if (firstErr == cudaSuccess && e != cudaSuccess) firstErr = e; };
  if (st.ownsWideBuf && mw.bMax) {
    int prevDev = -1;
    const cudaError_t getDevErr = cudaGetDevice(&prevDev);
    bool switched = false;
    bool canFree = (getDevErr == cudaSuccess && (st.allocDev < 0 || prevDev == st.allocDev));
    if (!canFree && st.allocDev >= 0) {
      const cudaError_t setErr = cudaSetDevice(st.allocDev);
      if (setErr == cudaSuccess) {
        switched = (getDevErr == cudaSuccess && prevDev >= 0 && prevDev != st.allocDev);
        canFree = true;
      } else {
        keepErr(setErr);
      }
    } else {
      keepErr(getDevErr);
    }
    if (canFree) {
      if (syncBeforeFree) keepErr(lfDeviceSynchronize());
      keepErr(lfFree(mw.bMax));
      ++MEM_GEN;
    }
    if (switched) keepErr(cudaSetDevice(prevDev));
    mw = {};
  }
  if (st.ownsChainFloor) {
    seer::FL16_CHAIN_FLOOR_MASK = 0;
  }
  af2msa16sp::foldReset();
  return firstErr;
}
#endif
#if LF_AF2_MSA8_SP_ON
static inline cudaError_t releaseAf2Msa8SpBuf(bool syncBeforeFree) {
  auto& st = af2msa8sp::state();
  auto& mw = seer::metaWide();
  cudaError_t firstErr = cudaSuccess;
  auto keepErr = [&](cudaError_t e) { if (firstErr == cudaSuccess && e != cudaSuccess) firstErr = e; };
  if (st.ownsWideBuf && mw.bMax) {
    int prevDev = -1;
    const cudaError_t getDevErr = cudaGetDevice(&prevDev);
    bool switched = false;
    bool canFree = (getDevErr == cudaSuccess && (st.allocDev < 0 || prevDev == st.allocDev));
    if (!canFree && st.allocDev >= 0) {
      const cudaError_t setErr = cudaSetDevice(st.allocDev);
      if (setErr == cudaSuccess) {
        switched = (getDevErr == cudaSuccess && prevDev >= 0 && prevDev != st.allocDev);
        canFree = true;
      } else {
        keepErr(setErr);
      }
    } else {
      keepErr(getDevErr);
    }
    if (canFree) {
      if (syncBeforeFree) keepErr(lfDeviceSynchronize());
      keepErr(lfFree(mw.bMax));
      ++MEM_GEN;
    }
    if (switched) keepErr(cudaSetDevice(prevDev));
    mw = {};
  }
  seer::af2Msa8Mask = nullptr;
  seer::af2Msa8Ticket = nullptr;
  if (st.ownsChainFloor) {
    seer::FL16_CHAIN_FLOOR_MASK = 0;
  }
  af2msa8sp::foldReset();
  return firstErr;
}
#endif

static int foldInput(const std::string& oracle, const std::string& out, int recycles, bool profile, bool warm,
                     std::chrono::steady_clock::time_point t0, DropoutOptions dropout = {}) {
  Trunk t{};
  t.L = (int)M.meta("meta/tokens"); t.N = (int)M.meta("meta/msa_rows"); t.E = (int)M.meta("meta/extra_rows");
  t.opmFirst = M.flag("meta/opm_first");
  int templates = (int)M.meta("meta/templates", 0);
  bool multimer = M.flag("meta/multimer");
#ifndef LF_AF2_PV8T
#define LF_AF2_PV8T 0
#endif
  // The monomer models lose confidence on long repeat chains with e4m3 values in the pair attention: model_3_ptm at 600 to 1,000
  // residues, --fp8 --approx, eight seeds, mean pLDDT -7.4 against --fp8 [-10.2, -4.7]. Their values stay f16. The multimer
  // models did not lose there (+0.5), and were scored on 81 complexes with the form on.
  fl90::PV8T_REFUSED = !LF_AF2_PV8T && !multimer;
#if LF_AF2_MULTI_VSMOOTH
  fl90::VSMOOTH_MODEL_ON = multimer && !fl90::PV8T_REFUSED;
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
  fl90::AF2_SP_FN = nullptr;
  fl90::AF2_SP_CTX = nullptr;
  seer::af2SoftMask = seer::af2SoftTicket = nullptr;
  af2sp::clearFoldState();
#endif
  if (dropout.enabled && multimer) {
    fprintf(stderr, "--use-dropout is supported only for AF2 monomers\n");
    return 1;
  }
  if (!dropout.enabled && dropout.seed >= 0) {
    fprintf(stderr, "--seed on prepared features requires --use-dropout\n");
    return 1;
  }
  unsigned seed = 0;
  if (dropout.enabled) {
    double value = dropout.seed >= 0 ? dropout.seed : M.meta("meta/dropout_seed", 0);
    if (!(value >= 0 && value <= 4294967295. && std::floor(value) == value)) {
      fprintf(stderr, "invalid meta/dropout_seed in prepared input\n");
      return 1;
    }
    seed = (unsigned)value;
  }
  bool monomerTemplates = !multimer && templates > 0 && M.has("w/evoformer/template_embedding/attention/query_w");
  if (!multimer && templates > 0 && !monomerTemplates) {
    fprintf(stderr, "this checkpoint has no template embedder (models 3 to 5 are template-free): fold without --template\n");
    return 1;
  }
  // Template torsions become extra MSA rows when the checkpoint carries the single embedder.
  // The template pair stack uses its own masks even for a bundle with no single embedder.
  if ((multimer || monomerTemplates) && M.has("w/evoformer/template_single_embedding/weights")) t.T = templates;
  int passes = (int)M.meta("meta/passes");
  if (recycles >= 0) passes = std::min(passes, recycles + 1);
  float positionScale = (float)M.meta("meta/position_scale");
#ifndef LF_AF2_EXTRA_HALF_ALLOC
#define LF_AF2_EXTRA_HALF_ALLOC 1
#endif
  int L = t.L; size_t pairs = (size_t)L * L;
  auto extra16Base = [&](bool check, bool tightFlag, bool pair16) {
    return lfmath::allowApprox() && FAST && !check && !dropout.enabled && !tightFlag &&
           pair16 && extra90::on() && bf16Kernels() && t.E > 0 && L >= 64;
  };
  bool extraHalfCand = false;
  if (LF_AF2_EXTRA_DIRECT_BF16 && LF_AF2_EXTRA_HALF_ALLOC && extra16Base(!oracle.empty(), false, true)) {
    const int nPasses = warm ? 1 : passes;
    const size_t erows = (size_t)t.E * L;
    extraHalfCand = true;
    for (int p = 0; p < nPasses && extraHalfCand; ++p) {
      const std::string key = "f" + std::to_string(p) + "/extra_msa_mask";
      if (!M.has(key) || M.len(key) < erows) { extraHalfCand = false; break; }
      const float* h = M.f(key);
      bool all1 = true, all0 = true;
      for (size_t i = 0; i < erows; ++i) {
        if (h[i] != 1.f) all1 = false;
        if (h[i] != 0.f) all0 = false;
        if (!all1 && !all0) { extraHalfCand = false; break; }
      }
    }
  }
  t.msa = dalloc((size_t)(t.N + t.T) * L * 256);
  if (!extraHalfCand) t.extra = dalloc((size_t)t.E * L * 64);
  // (the pair in bf16 where every update takes it - evoformer.cuh, AF2_P16; not under an oracle, which reads it f32)
  {
    struct KeepGuard {
      size_t prev;
      KeepGuard(size_t add) : prev(SHORT_PAIR_COLD_KEEP) { SHORT_PAIR_COLD_KEEP += add; }
      ~KeepGuard() { SHORT_PAIR_COLD_KEEP = prev; }
    } keepExtra(extraHalfCand ? (size_t)t.E * L * 64 * sizeof(float) : 0);
    AF2_P16 = oracle.empty() && af2Pair16Ok(L);
  }
  if (extraHalfCand) {
    t.extraHalfAlloc = AF2_P16;
    t.extra = t.extraHalfAlloc ? reinterpret_cast<float*>(dallocT<__nv_bfloat16>((size_t)t.E * L * 64))
                               : dalloc((size_t)t.E * L * 64);
  }
  t.pair = AF2_P16 ? reinterpret_cast<float*>(dallocT<__nv_bfloat16>(pairs * 128)) : dalloc(pairs * 128);
  t.pairMask = dalloc(pairs);
  // on a card short of room the recycled pair is the pair itself, re-embedded in place (embed): no second
  // pair-sized tensor, and the first pass starts from a zeroed pair. No CUDA graph there either - a pass
  // takes seconds and frees what the next stage needs.
  const bool tight = shortPair(pairs, 128);
  AF2_TIGHT = tight;
  float* prevRow = dalloc((size_t)L * 256); float* prevPair = tight ? nullptr : dalloc(pairs * 128);
  float* prevPos = dalloc((size_t)L * 37 * 3);
  CK(cudaMemset(prevRow, 0, (size_t)L * 256 * 4)); CK(cudaMemset(tight ? t.pair : prevPair, 0, pairs * 128 * 4));
  CK(cudaMemset(prevPos, 0, (size_t)L * 37 * 3 * 4));
  float* single = dalloc((size_t)L * 384);
  cudaGraphExec_t graph = nullptr;
  // the fold's own buffers (scratch is kept for the next fold, by name): a served process folds many
  bool released = false;
  auto release = [&] {
    if (released) return;
    released = true;
    const bool unwinding = std::uncaught_exceptions() > 0;
    if (unwinding) cudaStreamSynchronize(STREAM);
    for (float** p : {&t.msa, &t.extra, &t.pair, &t.pairMask, &prevRow, &prevPair, &prevPos, &single}) {
      if (*p) {
        const cudaError_t e = lfFree(*p);
        *p = nullptr;
        if (!unwinding) CK(e);
      }
    }
    if (graph) {
      const cudaError_t e = cudaGraphExecDestroy(graph);
      graph = nullptr;
      if (!unwinding) CK(e);
    }
    extra90::EXTRA16 = false; t.extra16 = nullptr;
#if defined(LF_AF2_SP80) && LF_AF2_SP80
    af2sp80::foldReset();
#endif
    SLOT_CAPTURED.clear();      // (no graph holds them now: a later fold short of room may give them back)
    // (and the template pair stack's result, the one large buffer no other module's scratch shares: 1 GB at 1,000 residues with four
    // templates, which a served process would hold through every later fold, whether that one reads it or not)
    releaseScratchStream({ "tmplheld." });
  };
  struct ReleaseGuard {
    decltype(release)& fn;
    ~ReleaseGuard() { fn(); }
  } releaseGuard{release};
  // --frames: the pass tap (see FRAMES_DIR) - host copies of what a pass's PDB needs, taken once
  std::vector<int> hAatype, hRi, hAsym; int hFirstAsym = 0;
  std::vector<double> passReference; double passCentre[3] = {};
  // every pass of a real fold is tapped: its line of stats is printed as it lands (mean pLDDT, pTM, ipTM, and how
  // far the structure moved - caPairChange, the early stop's measure), and with --frames its files are written
  const bool tapPasses = !warm, writeFrames = !FRAMES_DIR.empty();
  const bool tapContacts = writeFrames && M.has("w/distogram_head/half_logits/weights");
  const bool tapGpuRows = LF_AF2_TAP_OPT && L <= 8192;
  const float* mask37 = M.f("c/atom37_mask");
  std::vector<float> passMask = warm ? std::vector<float>() : std::vector<float>(M.f("seq_mask"), M.f("seq_mask") + L);
  std::vector<int> hInterCount;
  auto lastPassPos = std::make_shared<std::vector<float>>();
  if (tapPasses) {
    hAatype.resize(L); hRi.resize(L); hAsym.resize(L);
    CK(cudaMemcpy(hAatype.data(), Idev("aatype"), L * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hRi.data(), Idev("residue_index"), L * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hAsym.data(), Idev("asym_id"), L * 4, cudaMemcpyDeviceToHost));
    hFirstAsym = *std::min_element(hAsym.begin(), hAsym.end());
    if (tapGpuRows) {
      ptm::Layout tl = ptm::layout(hAsym.data(), nullptr, L);
      hInterCount.resize(L);
      for (int i = 0; i < L; ++i) hInterCount[i] = L - tl.count[tl.of[i]];
    }
    const size_t tmTapBytes = tapGpuRows ? (size_t)L * 2 * 8 : pairs * 4;
    TAP().reserve(passes, (size_t)L * 37 * 3 * 4 + (size_t)L * 50 * 4 + tmTapBytes + (writeFrames ? pairs * 2 : 0) + 4 * 256);
    if (writeFrames || !LF_AF2_TAP_OPT) scratch<float>("tap.pae", pairs);
    scratch<float>("tap.tm", pairs);
    if (tapGpuRows) scratch<double>("tap.tmRows", (size_t)L * 2);
    for (int p = 0; p < passes; ++p) {
      std::string fp = "f" + std::to_string(p) + "/";
      M.f(fp + "msa_mask"); M.f(fp + "extra_msa_mask");
    }
  }
  if (!warm) printf("AF2 %s: %d residues, %d MSA rows, %d extra, %d passes (loaded in %.1f s)\n", M.flag("meta/multimer") ? "multimer" : "monomer",
         L, t.N, t.E, passes, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  int extraBlocks = warm ? 1 : (int)dimW("evoformer/extra_msa_stack/msa_transition/transition1/weights", 0);
  int mainBlocks = warm ? 1 : (int)dimW("evoformer/evoformer_iteration/msa_transition/transition1/weights", 0);
  af2drop::Masks extra{}, main{}, tmpl{};
  if (dropout.enabled) {
    extra.reserve("dropout.extra", L, 128, 64, extraBlocks);
    main.reserve("dropout.main", L, 128, 256, mainBlocks);
    if (monomerTemplates) tmpl.reserve("dropout.template", L, 64, 0, templates * monomerTemplateBlocks());
  }
  const bool tmplOnce = LF_AF2_TMPL_ONCE && monomerTemplates && !dropout.enabled && !tight;
  if (warm) passes = 1;
  StructureOut so{};
  float* plddtLogits = nullptr; float* paeLogits = nullptr;
  prof::Window trace;
  if (profile && !warm) { prof::init(); trace.start(); }
  auto tf = std::chrono::steady_clock::now();
  // everything after the embedder: the same launches on the same buffers every pass, so from pass 1
  // on it is captured once as a CUDA graph and replayed (a pass is ~6000 launches)
  auto rest = [&](bool check, int pass) {
    memReport("embedded");
    if (multimer) templateEmbedding(t.pair, t.pairMask, L, t.pairOnes);
    // (the monomer's template pair stack once a fold: pass 0 makes the representations, the passes after it and their graph
    // read them. Not under dropout, which draws the stack new masks every pass, nor on a card short of room)
    else if (monomerTemplates) templateEmbeddingMonomer(t.pair, t.pairMask, L, templates, t.pairOnes, tmpl, tmplOnce, tmplOnce && pass > 0);
    if (tight) releaseScratch({ "tmpl.", "mtmpl." });      // (the triangle, attention and transition buffers cannot reuse these slots)
    if (t.T > 0) {
      templateRows(L, t.T, multimer, t.msa + (size_t)t.N * L * 256, const_cast<float*>(t.msaMask) + (size_t)t.N * L);
      if (check && !multimer) {
        checkOracle("template torsion features", scratch<float>("trow.feat", 1), (size_t)t.T * L * 57, "o/tmpl/feat");
      }
    }
    if (check) {
      printf("pass 0 against the reference:\n");
      checkOracle("embed msa", t.msa, (size_t)t.N * L * 256, "o/embed/msa");
      checkOracle("embed pair", t.pair, pairs * 128, "o/embed/pair");
    }
#if LF_AF2_TOUT_TIN8_E8 || LF_AF2_TIN_PROD8
    const bool allowProd8 = ((LF_AF2_TOUT_TIN8_E8 && LF_AF2_TOUT_TIN8) || (LF_AF2_TIN_PROD8 && LF_AF2_PAIR_FUSE)) &&
                            !warm && !check && !dropout.enabled && hopperKernels() && fp8TriHopper() &&
                            approxAllowed(2) && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                            !AF2_TIGHT && AF2_P16;
    af2_prod8::STATE.beginPass(pass, allowProd8, L);
#endif
    // (with --approx alone: held in bf16 the default fold's output changes, and its time does not)
    extra90::EXTRA16 = extra16Base(check, AF2_TIGHT, AF2_P16) && !t.extraZeros && t.extraOnes;
    if (extra90::EXTRA16) {
      if (t.extra16Direct) {
        t.extra16 = t.extra;
      } else {
        const size_t en = (size_t)t.E * L * 64;
        t.extra16 = reinterpret_cast<float*>(scratch<__nv_bfloat16>("extra16", en));
        extra90::tu_f32ToBf16(t.extra, reinterpret_cast<__nv_bfloat16*>(t.extra16), en, STREAM);
      }
    }
    for (int b = 0; b < extraBlocks; ++b) {
      evoformerBlock(t, true, b, extra.block(b), b + 1 == extraBlocks);
      if (check && b == 0) checkOracle("extra block 0 pair", t.pair, pairs * 128, "o/extra1/pair");
    }
    extra90::EXTRA16 = false; t.extra16 = nullptr;
    if (check) checkOracle("extra stack pair", t.pair, pairs * 128, "o/extra/pair");
    memReport("extra stack");
    // the main stack's MSA in bf16 through its blocks (MSA16, evoformer.cuh)
    {
      std::string q = "evoformer/evoformer_iteration/msa_row_attention_with_pair_bias/attention/query_w";
      std::string qc = "evoformer/evoformer_iteration/msa_column_attention/attention/query_w";
      // (a part with no bf16 tensor core holds it in f16: MSA16_HALF, evoformer.cuh)
#ifdef MSA16_HALF_TEST
      MSA16_HALF = true;
#else
      MSA16_HALF = !bf16Kernels();
#endif
      MSA16 = FAST && !check && (t.msaOnes || MSA16_HALF || (!AF2_TIGHT && fitsSmem(oln::SMEM))) &&
              (MSA16_HALF || !flashRegStaged()) &&
              dimW(q, 2) * dimW(q, 3) == 256 && dimW(q, 3) == 32 && dimW(qc, 3) == 32;
      if (MSA16) {
        size_t n16 = (size_t)(t.N + t.T) * L * 256;
        t.msa16 = reinterpret_cast<float*>(scratch<__nv_bfloat16>("msa16", n16));
        if (MSA16_HALF) toHalfK<<<blocks(n16), 256, 0, STREAM>>>(t.msa, reinterpret_cast<half*>(t.msa16), n16);
        else toBf16FK<<<blocks(n16), 256, 0, STREAM>>>(t.msa, reinterpret_cast<__nv_bfloat16*>(t.msa16), n16);
      }
    }
    for (int b = 0; b < mainBlocks; ++b) {
      evoformerBlock(t, false, b, main.block(b), b + 1 == mainBlocks && !check);
      if (check && b == 0) {
        checkOracle("evoformer block 0 msa", t.msa, (size_t)t.N * L * 256, "o/evo1/msa");
        checkOracle("evoformer block 0 pair", t.pair, pairs * 128, "o/evo1/pair");
      }
    }
    if (MSA16) {
      size_t n16 = (size_t)L * 256;
      if (MSA16_HALF) msa16ToF32K<<<blocks(n16), 256, 0, STREAM>>>(reinterpret_cast<const half*>(t.msa16), t.msa, n16);
      else pairBf16ToF32K<<<blocks((n16 + 3) / 4), 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(t.msa16), t.msa, n16);
      MSA16 = false; t.msa16 = nullptr;
    }
    // a bf16 pair converted once into the recycled pair, which every reader after the stacks takes
#if LF_AF2_TOUT_TIN8_E8 || LF_AF2_TIN_PROD8
    af2_prod8::STATE.end();
#endif
    if (AF2_P16) pairBf16ToF32K<<<blocks((pairs * 128 + 3) / 4), 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(t.pair), prevPair, pairs * 128);
    const float* pairOut = AF2_P16 ? prevPair : t.pair;
    linearB(t.msa, "evoformer/single_activations", -1, single, L, 256, 384);
    if (check) {
      checkOracle("evoformer msa first row", t.msa, (size_t)L * 256, "o/full/msa_first_row");
      checkOracle("evoformer pair", t.pair, pairs * 128, "o/full/pair");
      checkOracle("single", single, (size_t)L * 384, "o/full/single");
    }
    // Recycled coordinates require the structure module on earlier passes.
    if (saveEmbeddings && !warm && pass + 1 == passes) {
      std::string stem = out.size() > 4 && (out.substr(out.size()-4) == ".pdb" || out.substr(out.size()-4) == ".cif")
        ? out.substr(0, out.size()-4) : out;
      writeNpy(stem + "_single_embeddings.npy", download(single, (size_t)L * 384), {(size_t)L, 384});
      writeNpy(stem + "_pair_embeddings.npy", download(pairOut, pairs * 128), {(size_t)L, (size_t)L, 128});
      if (embeddingsOnly) return;
    }
    memReport("evoformer"); so = structureModule(single, pairOut, L, positionScale);
    // (on a card short of room its pair-sized buffers given back - read by nothing past it, and the next pass's
    // triangle wants the room: 8.5 GB of point attention at 4,080 residues)
    if (AF2_TIGHT) releaseScratch({ "sm.attn", "sm.b2d", "sm.act2d", "sm.lnstats", "sm.lnc" });
    if (check) {
      checkOracle("structure act", so.act, (size_t)L * 384, "o/full/structure_act");
      checkOracle("angles", so.angles, (size_t)L * 14, "o/full/angles");
      checkOracle("atom14 positions", so.pos14, (size_t)L * 14 * 3, "o/full/final_atom14_positions");
      checkOracle("atom37 positions", so.pos37, (size_t)L * 37 * 3, "o/full/final_atom_positions");
    }
    {   // a multi-pass oracle (oracle.py --passes): every pass's pair and structure
      std::string o = "o/pass" + std::to_string(pass) + "/";
      if (!oracle.empty() && M.has(o + "final_atom_positions")) {
        printf("pass %d:\n", pass);
        checkOracle("pair", t.pair, pairs * 128, o + "pair");
        checkOracle("atom37 positions", so.pos37, (size_t)L * 37 * 3, o + "final_atom_positions");
      }
    }
    memReport("structure");
    // the recycled state: the evoformer's first MSA row and pair, the final atom37 positions
    CK(cudaMemcpyAsync(prevRow, t.msa, (size_t)L * 256 * 4, cudaMemcpyDeviceToDevice, STREAM));
    if (prevPair && !AF2_P16) CK(cudaMemcpyAsync(prevPair, t.pair, pairs * 128 * 4, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(prevPos, so.pos37, (size_t)L * 37 * 3 * 4, cudaMemcpyDeviceToDevice, STREAM));
    // heads, on this pass's representations
    const std::string PL = "predicted_lddt_head/";
    float* a = scratch<float>("head.a", (size_t)L * 384); float* h1 = scratch<float>("head.h1", (size_t)L * 128);
    float* h2 = scratch<float>("head.h2", (size_t)L * 128);
    plddtLogits = scratch<float>("head.plddt", (size_t)L * 50);
    layerNorm(so.act, a, L, 384, PL + "input_layer_norm");
    linearB(a, PL + "act_0", -1, h1, L, 384, 128, true);
    linearB(h1, PL + "act_1", -1, h2, L, 128, 128, true);
    linearB(h2, PL + "logits", -1, plddtLogits, L, 128, 50);
    if (!AF2_TIGHT) {
      paeLogits = scratch<float>("head.pae", pairs * 64);
      linearB(pairOut, "predicted_aligned_error_head/logits", -1, paeLogits, pairs, 128, 64);
    }
    if (check) {
      checkOracle("pLDDT logits", plddtLogits, (size_t)L * 50, "o/full/plddt_logits");
      if (!AF2_TIGHT) {
        checkOracle("PAE logits", paeLogits, pairs * 64, "o/full/pae_logits");
      } else {
        // Same check as checkOracle, but the tight path never holds the full PAE logits.
        const std::string key = "o/full/pae_logits";
        if (!M.has(key)) {
          printf("  %-28s (no oracle %s)\n", "PAE logits", key.c_str());
        } else if (M.len(key) != pairs * 64) {
          printf("  %-28s LENGTH %zu against the oracle's %zu\n", "PAE logits", pairs * 64, M.len(key));
        } else {
          const float* ref = M.f(key);
          double num = 0, den = 0;
          paeChunked(pairOut, L, [&](const float* logits, size_t r0, size_t rows) {
            auto h = download(logits, rows * 64);
            const float* b = ref + r0 * 64;
            for (size_t i = 0; i < h.size(); ++i) {
              double e = (double)h[i] - b[i];
              num += e * e;
              den += (double)b[i] * b[i];
            }
          });
          double r = std::sqrt(num / std::max(den, 1e-300));
          printf("  %-28s relRMS %.3e\n", "PAE logits", r);
        }
      }
      float* dh = scratch<float>("head.dgramHalf", pairs * 64); float* dg = scratch<float>("head.dgram", pairs * 64);
      linearB(t.pair, "distogram_head/half_logits", -1, dh, pairs, 128, 64);
      symmetriseK<<<blocks(pairs * 64), 256, 0, STREAM>>>(dh, dg, L, 64);
      checkOracle("distogram logits", dg, pairs * 64, "o/full/distogram_logits");
    }
  };
  // every pass after the first replays one graph of the pass's ~1,500-1,700 kernels: a replay closes the gaps between
  // launches, ~2 ms a pass at any length (A100: 68 residues 63.8 -> 57.7 ms over 4 passes, 261 301.5 -> 294.3). The
  // graph is captured right after pass 0 is LAUNCHED, while the GPU runs it - capturing is ~5 ms of host time and
  // instantiating ~2.3, which at pass 1 (the old place) sat on the critical path whenever anything waited on pass 0:
  // the early stop syncs after every pass, and the page's default (0.1 A) turns it on. The warm-up fold captures and
  // drops one graph, so a served process's first fold does not pay the driver's first instantiate (~7.6 ms).
  // A fold at a shape the process has not folded runs pass 0 slowly on the host (its scratch grows, synchronously), so
  // nothing hides a capture there: such a fold runs pass 1 too and captures while the GPU runs THAT, one replay fewer.
  // (Was: 8 passes and up, a capture at pass 1 measured against a cold fold.)
  bool graphs = !saveEmbeddings && oracle.empty() && (passes >= 2 || warm);
#ifdef AF2_DROPOUT_TEST
  if (getenv("AF2_TEST_NO_GRAPH")) graphs = false;
#endif
  // the kinds of mask a pass was recorded with: rest() leaves out what they make idle, so the first pass of another kind
  // retires the recording: that pass's own buffers may have grown, and the recorded pointers with them gone (CODEX)
  auto maskKinds = [&] { return (t.msaOnes ? 1 : 0) | (t.extraOnes ? 2 : 0) | (t.extraZeros ? 4 : 0); };
  int graphKinds = -1;
  static LF_TLS std::array<int, 6> lastShape{};
  const std::array<int, 6> shape{ t.L, t.N, t.E, t.T, templates, (int)multimer };
  // Direct inputs advance MEM_GEN on every fold. Only a scratch give-back since the last
  // completed job invalidates its warm shape. A failed job must never leave a warm hint.
  static LF_TLS uint64_t lastScratchReleases = 0;
  const int capturePass = warm || (shape == lastShape && SCRATCH_RELEASES == lastScratchReleases) ? 0 : 1;
  if (!warm) lastShape = {};
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
  const char* replayEndsIn = nullptr;   // (the proof build's: a replay ends in the family its capture did, and the host sees none of it -
#endif                                  // the heads' first buffer after it was a change of family, and the PAE logits were filled unread)
  auto capture = [&] {
#if LF_AF2_MSA16_SP_ON
    af2msa16sp::beginCapture();
#endif
#if LF_AF2_MSA8_SP_ON
    af2msa8sp::beginCapture();
#endif
#if LF_AF2_FLASH16_12 && LF_AF2_FLASH16_RR6_SM12
    (void)af2flash16::ensureReadyRr6();
#endif
    const auto prevCaptured = SLOT_CAPTURED;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
    const char* const prevScribble = SCRIBBLE_LAST;
#endif
    cudaGraph_t g;
    {
      std::lock_guard<std::recursive_mutex> held(CAPTURE_MU);     // (no other thread's device-wide sync mid-capture)
      g = lfCaptureJobGraph(STREAM, [&] {
        graphKinds = maskKinds();
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
        af2sp::DENSE_THIS_PASS = false;
#endif
        rest(false, 1);
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
        replayEndsIn = SCRIBBLE_LAST;
#endif
      });
    }
    if (!lfInstantiateGraphOrRefuse(&graph, g, STREAM, true)) {
#if LF_AF2_MSA16_SP_ON
      af2msa16sp::endCapture(false);
#endif
#if LF_AF2_MSA8_SP_ON
      af2msa8sp::endCapture(false);
#endif
      graphs = false;
      SLOT_CAPTURED = prevCaptured;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
      SCRIBBLE_LAST = prevScribble;
#endif
      // Invalidates AF2 bias-padding caches touched during the discarded capture; no memory moved so MEM_GEN is untouched.
      ++SCRATCH_RELEASES;
    }
#if LF_AF2_MSA16_SP_ON || LF_AF2_MSA8_SP_ON
    else {
#if LF_AF2_MSA16_SP_ON
      af2msa16sp::endCapture(true);
#endif
#if LF_AF2_MSA8_SP_ON
      af2msa8sp::endCapture(true);
#endif
    }
#endif
  };
  std::vector<float> previous37, seqMask;
  double converged = -1; int ran = passes;
  if (TOLERANCE > 0 && !warm) seqMask = std::vector<float>(M.f("seq_mask"), M.f("seq_mask") + L);
  auto tapPass = [&](int pass) {
    if (!tapPasses) return;
    float d0 = 1.24f * std::cbrt((float)std::max(L, 19) - 15.f) - 1.8f;
    float* paeF = (writeFrames || !LF_AF2_TAP_OPT) ? scratch<float>("tap.pae", pairs) : nullptr;
    float* tmF = scratch<float>("tap.tm", pairs);
    if (AF2_TIGHT) paeChunked(t.pair, L, [&](const float* lg, size_t r0, size_t r) {
      if (paeF) paeTmK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(lg, r, d0, paeF + r0, tmF + r0);
      else tmOnlyK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(lg, r, d0, tmF + r0);
    });
    else {
      if (paeF) paeTmK<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(paeLogits, pairs, d0, paeF, tmF);
      else tmOnlyK<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(paeLogits, pairs, d0, tmF);
    }
    std::vector<std::pair<const void*, size_t>> parts = {{so.pos37, (size_t)L * 37 * 3 * 4}, {plddtLogits, (size_t)L * 50 * 4}};
    if (tapGpuRows) {
      double* tmRowsD = scratch<double>("tap.tmRows", (size_t)L * 2);
      tmTapRowsK<<<L, 256, 0, STREAM>>>(tmF, Idev("asym_id"), tmRowsD, L);
      parts.push_back({tmRowsD, (size_t)L * 2 * 8});
    } else {
      parts.push_back({tmF, pairs * 4});
    }
    if (writeFrames) {
      unsigned char* pae8 = scratch<unsigned char>("tap.pae8", pairs);
      quantiseK<<<blocks(pairs), 256, 0, STREAM>>>(paeF, pae8, pairs, 0.125f);
      parts.push_back({pae8, pairs});
    }
    if (tapContacts && AF2_TIGHT) {
      std::vector<float> ch = contactsChunked(t.pair, L);
      float* cf = scratch<float>("tap.contact", pairs); unsigned char* c8 = scratch<unsigned char>("tap.contact8", pairs);
      CK(cudaMemcpyAsync(cf, ch.data(), pairs * 4, cudaMemcpyHostToDevice, STREAM));
      quantiseK<<<blocks(pairs), 256, 0, STREAM>>>(cf, c8, pairs, 1.f / 255);
      parts.push_back({c8, pairs});
    } else if (tapContacts) {
      float* dh = scratch<float>("head.dgramHalf", pairs * 64); float* dg = scratch<float>("head.dgram", pairs * 64);
      linearB(AF2_P16 ? prevPair : t.pair, "distogram_head/half_logits", -1, dh, pairs, 128, 64);
      symmetriseK<<<blocks(pairs * 64), 256, 0, STREAM>>>(dh, dg, L, 64);
      float* cf = scratch<float>("tap.contact", pairs); unsigned char* c8 = scratch<unsigned char>("tap.contact8", pairs);
      contact8K<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(dg, pairs, cf);
      quantiseK<<<blocks(pairs), 256, 0, STREAM>>>(cf, c8, pairs, 1.f / 255);
      parts.push_back({c8, pairs});
    }
    char tag[32]; snprintf(tag, sizeof tag, "%02d-of-%02d", pass, passes);
    std::string base = FRAMES_DIR + "/", id = tag;
    TAP().offer(parts, [&, base, id, mask37, pass](const char* host, const std::vector<size_t>& at) {
      const float* pos = (const float*)(host + at[0]); const float* pl = (const float*)(host + at[1]);
      std::vector<float> plddt(L);
      for (int i = 0; i < L; ++i) {
        const float* l = pl + i * 50; float mx = -INFINITY; for (int b = 0; b < 50; ++b) mx = std::max(mx, l[b]);
        double s = 0, e = 0; for (int b = 0; b < 50; ++b) { double p = std::exp(l[b] - mx); s += p; e += p * (b + 0.5) * 2; }
        plddt[i] = (float)(e / s);
      }
      double mean = 0; for (float v : plddt) mean += v / L;
      auto tmScore = [&](bool interface) {
        double best = 0;
        if (tapGpuRows) {
          const double* rows = (const double*)(host + at[2]);
          for (int i = 0; i < L; ++i) {
            double n = interface ? (double)hInterCount[i] : (double)L;
            if (n > 0) best = std::max(best, rows[2 * i + (interface ? 1 : 0)] / (n + 1e-8));
          }
          return best;
        }
        const float* tm = (const float*)(host + at[2]);
        for (int i = 0; i < L; ++i) {
          double sum = 0, n = 0;
          for (int j = 0; j < L; ++j) { if (interface && hAsym[i] == hAsym[j]) continue; sum += tm[(size_t)i * L + j]; n += 1; }
          if (n > 0) best = std::max(best, sum / (n + 1e-8));
        }
        return best;
      };
      bool chains = false; for (int i = 1; i < L; ++i) chains |= hAsym[i] != hAsym[0];
      double ptm = tmScore(false), iptm = chains ? tmScore(true) : -1;
      std::vector<float> now(pos, pos + (size_t)L * 37 * 3);
      char said[160];
      int n = snprintf(said, sizeof said, "  pass %d/%d: mean pLDDT %.2f  pTM %.4f", pass + 1, passes, mean, ptm);
      if (iptm >= 0) n += snprintf(said + n, sizeof said - n, "  ipTM %.4f", iptm);
      if (!lastPassPos->empty()) snprintf(said + n, sizeof said - n, "  moved %.2f A", caPairChange(*lastPassPos, now, passMask, L));
      printf("%s\n", said); fflush(stdout);
      *lastPassPos = std::move(now);
      if (!writeFrames) return;
      // the atoms, superposed onto the first pass's (the page aligns its passes to the first)
      std::vector<double> pts; std::vector<std::pair<int, int>> which;
      for (int i = 0; i < L; ++i) {
        int aa = std::min(std::max(hAatype[i], 0), 20);
        for (int a = 0; a < 37; ++a) if (mask37[aa * 37 + a] != 0) {
          which.push_back({i, a}); for (int d = 0; d < 3; ++d) pts.push_back(pos[((size_t)i * 37 + a) * 3 + d]);
        }
      }
      double c[3] = {}; size_t na = which.size();
      for (size_t k = 0; k < na; ++k) for (int d = 0; d < 3; ++d) c[d] += pts[k * 3 + d] / na;
      for (size_t k = 0; k < na; ++k) for (int d = 0; d < 3; ++d) pts[k * 3 + d] -= c[d];
      if (passReference.empty()) { passReference = pts; for (int d = 0; d < 3; ++d) passCentre[d] = c[d]; }
      double R[9]; bestRotation(pts, passReference, R);
      std::string out;
      out.reserve(na * 82 + 4);
      for (size_t k = 0; k < na; ++k) {
        int i = which[k].first, a = which[k].second, aa = std::min(std::max(hAatype[i], 0), 20);
        const double* p = &pts[k * 3]; double q[3];
        for (int d = 0; d < 3; ++d) q[d] = R[d * 3] * p[0] + R[d * 3 + 1] * p[1] + R[d * 3 + 2] * p[2] + passCentre[d];
        appendAf2PassPdbAtomLine(out, (int)k + 1, ATOM37[a], RESTYPE3[hAatype[i] > 19 ? 20 : aa],
                                 pdbChain(hAsym[i] - hFirstAsym), hRi[i] + 1, q[0], q[1], q[2], plddt[i]);
      }
      out += "END\n";
      bool whole = writeWhole(base + "pae-" + id + ".u8", host + at[3], pairs);
      if (at.size() > 4) whole = writeWhole(base + "contacts-" + id + ".u8", host + at[4], pairs) && whole;
      std::string js = "{\"meanPlddt\": " + std::to_string(mean) + ", \"ptm\": " + std::to_string(ptm)
                       + (iptm >= 0 ? ", \"iptm\": " + std::to_string(iptm) : std::string()) + ", \"plddt\": [";
      for (int i = 0; i < L; ++i) { char v[16]; snprintf(v, sizeof v, "%s%.2f", i ? ", " : "", plddt[i]); js += v; }
      js += "]}\n";
      whole = writeWhole(base + "pass-" + id + ".json", js.data(), js.size()) && whole;
      if (whole) writeWhole(base + "pass-" + id + ".pdb", out.data(), out.size());     // (last: the worker keys on it)
    });
  };
  auto settled = [&](int pass) {           // the early stop, after a pass has run
    if (TOLERANCE <= 0 || warm) return false;
    CK(cudaStreamSynchronize(STREAM));
    std::vector<float> now = download(so.pos37, (size_t)L * 37 * 3);
    bool stop = false;
    if (!previous37.empty()) {
      double change = caPairChange(previous37, now, seqMask, L);
      if (pass > 0 && change < TOLERANCE) { converged = change; ran = pass + 1; stop = true; }
    }
    previous37 = std::move(now);
    return stop;
  };
  // (Hopper: the triangle attention's P V in half accumulators can overflow - af3.cu, "A SEED GROUP WHOSE ATTENTION OVERFLOWED". The
  // kernels raise a flag, read here once the passes are done: raised, the fold runs again from its zero recycled state in f32
  // accumulators. An oracle, --frames and the embeddings, written as the passes run, take f32 accumulators from the start.)
  fl90::resetJobPvHacc();
  fl90::PV_HACC_HOLD = !oracle.empty() || writeFrames || saveEmbeddings;
#if LF_TC5_AF2_OPM && defined(LF_FLASH90_LINKED)
  tc5af2opm::prepareModel();
#endif
#if LF_AF2_OPM_ADA && defined(LF_FLASH90_LINKED)
  af2opm89::prepareModel();
#endif
#if LF_AF2_FLASH80
  if (flash80::on()) (void)fl90::pvOvfDev();
#endif
#if LF_AF2_MSA_SM8X
  (void)msa8x::on();
  (void)msa8x::onF8();
#endif
#if LF_AF2_ATTN89
  af2W8h::prepareModel();
#endif
  // A later pass can fail while earlier callbacks still borrow hAsym and the other host arrays.
  struct PassGuard {
    bool active;
    ~PassGuard() noexcept { if (active) try { TAP().shrink(); } catch (...) {} }
  } passGuard{tapPasses};
#if LF_AF2_SEER_ON || LF_AF2_SEER_SM12
  fl90::SPARSE_PASS = false;
  fl90::SEER_READY = false;
  seer::FL16_CHAIN_FLOOR_MASK = 0;
#endif
#if LF_AF2_SEER_ON
#if LF_AF2_SEER16_ON
  const bool seerAf216 = !fp8TriHopper() && sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() &&
      L >= std::max(LF_FL16_SEER_MIN_N, 961) && L <= seer::MAX_N16 &&
      fl90::kv16PackWillConsume(L, 4, 32);
#else
  constexpr bool seerAf216 = false;
#endif
#if LF_AF2_SEER8_ON
  const bool seerAf28 = fp8TriHopper() && sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() &&
      L >= std::max(LF_FL8_SEER_4K_MIN_N, 961) && L <= seer::MAX_N16 &&
      // LF_AF2_PV8T can select the packed V8 path for a monomer as well.
      (!fl90::PV8T_REFUSED ? fl90::pv8tWillConsume(L, 4, 32) : fl90::kv816PackWillConsume(L, 4, 32));
#else
  constexpr bool seerAf28 = false;
#endif
  const bool seerAf2Want = FAST && AF2_P16 && !AF2_TIGHT && hopperKernels() && !warm &&
      oracle.empty() && !writeFrames && !saveEmbeddings && !dropout.enabled &&
      TOLERANCE <= 0 && passes >= 2 && LF_AF2_PAIR_FUSE &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      M.has("asym_id") && M.len("asym_id") == (size_t)L &&
      (seerAf216 || seerAf28);
  const bool seerAf2Job = seerAf2Want && fl90::prepareSeer16(L, seerAf28);
#if LF_AF2_SEER8_ON
  seer::af2Mask8 = seerAf2Job && seerAf28 ? seer::metaDev16().spBuf64 : nullptr;
#endif
  // Match AF3's exclusive pass limit. A negative count keeps only the last
  // pass dense. A positive count may switch to dense earlier (KITE, #1673).
  const int sparseEnd = LF_FL_SP_PASSES < 0 ? passes - 1 : std::min(LF_FL_SP_PASSES, passes - 1);
  struct Af2SeerGuard {
    bool active;
    cudaGraphExec_t& graph;
    ~Af2SeerGuard() noexcept(false) {
      if (!active) return;
      const auto graphErr = graph ? cudaGraphExecDestroy(graph) : cudaSuccess;
      if (graph) { graph = nullptr; SLOT_CAPTURED.clear(); }
      const auto syncErr = lfDeviceSynchronize();
      auto& m = seer::metaDev16();
      const auto freeErr = lfFree(m.qMean);
      ++MEM_GEN;
      m = {};
#if LF_AF2_SEER8_ON
      seer::af2Mask8 = nullptr;
#endif
      fl90::SEER_READY = fl90::SPARSE_PASS = false;
      seer::FL16_CHAIN_FLOOR_MASK = 0;
      if (!std::uncaught_exceptions()) { CK(graphErr); CK(syncErr); CK(freeErr); }
    }
  } af2SeerGuard{seerAf2Job, graph};
#endif
#if LF_AF2_SEER_SM12
  BW_SELECTOR = {};
  const bool seerSm12Want = FAST && AF2_P16 && !AF2_TIGHT && (ccOf() == 120 || ccOf() == 121) &&
      fp8Attn() && sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() &&
      !warm && oracle.empty() && !writeFrames && !saveEmbeddings && !dropout.enabled &&
      TOLERANCE <= 0 && passes >= 2 &&
      L >= LF_FL8_SEER_4K_MIN_N && L <= seer::MAX_N16 &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      M.has("asym_id") && M.len("asym_id") == (size_t)L &&
      blackwellSelectorReady(ccOf());
  const bool seerSm12Job = seerSm12Want && fl90::prepareSeer16(L, false);
  const int sparseEndSm12 = LF_FL_SP_PASSES < 0 ? passes - 1 : std::min(LF_FL_SP_PASSES, passes - 1);
  if (seerSm12Job) {
    BW_SELECTOR = {};
    BW_SELECTOR.n = L;
    BW_SELECTOR.quantum = 4;
    BW_SELECTOR.tried = true;
    BW_SELECTOR.used = true;
  }
  struct Af2SeerSm12Guard {
    bool active;
    cudaGraphExec_t& graph;
    ~Af2SeerSm12Guard() noexcept(false) {
      if (!active) return;
      const auto graphErr = graph ? cudaGraphExecDestroy(graph) : cudaSuccess;
      if (graph) { graph = nullptr; SLOT_CAPTURED.clear(); }
      const auto syncErr = lfDeviceSynchronize();
      auto& m = seer::metaDev16();
      const auto freeErr = lfFree(m.qMean);
      ++MEM_GEN;
      m = {};
      BW_SELECTOR = {};
      fl90::SEER_READY = fl90::SPARSE_PASS = false;
      seer::FL16_CHAIN_FLOOR_MASK = 0;
      if (!std::uncaught_exceptions()) { CK(graphErr); CK(syncErr); CK(freeErr); }
    }
  } af2SeerSm12Guard{seerSm12Job, graph};
#endif
#if LF_AF2_SEER_ON || LF_AF2_SEER_SM12
  {
    bool seerAnyJob = false;
#if LF_AF2_SEER_ON
    seerAnyJob = seerAnyJob || seerAf2Job;
#endif
#if LF_AF2_SEER_SM12
    seerAnyJob = seerAnyJob || seerSm12Job;
#endif
    if (seerAnyJob) {
      const int* asym = M.i("asym_id");
      struct ChainTiles { uint64_t mask = 0; bool full = false; };
      std::map<int, ChainTiles> chains;
      for (int j0 = 0; j0 < L; j0 += 64) {
        const int j1 = std::min(L, j0 + 64);
        bool same = j1 == j0 + 64;
        for (int j = j0; j < j1; ++j) {
          chains[asym[j]].mask |= 1ull << (j0 / 64);
          if (asym[j] != asym[j0]) same = false;
        }
        if (same) chains[asym[j0]].full = true;
      }
      for (const auto& c : chains) {
        if (!c.second.full) seer::FL16_CHAIN_FLOOR_MASK |= c.second.mask;
      }
    }
  }
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
  const bool sp80FoldActive = af2sp80::foldBegin(af2sp80::FoldPolicy{
      ccOf(), L, FAST, AF2_P16, AF2_TIGHT, warm,
      !oracle.empty(), writeFrames, saveEmbeddings, dropout.enabled,
      TOLERANCE, passes, fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD,
      sparseAllowed() && approxAllowed(2) && lfmath::allowApprox()
  });
  if (sp80FoldActive) (void)fl90::pvOvfDev();
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
#if LF_AF2_SEER_ON
  af2sp::SEER16_ACTIVE = seerAf2Job;  // Give either existing AF2 selector first use of its mask.
#else
  af2sp::SEER16_ACTIVE = false;
#endif
  const bool spFoldWant = af2sp::computeFoldActive({
      af2sp::enabled(),
      FAST, AF2_P16, AF2_TIGHT, dropout.enabled,
      TOLERANCE, passes,
      sparseAllowed(), approxAllowed(2), lfmath::allowApprox(),
      hopperKernels(), warm,
      !oracle.empty(), writeFrames, saveEmbeddings,
      fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD,
      L, af2sp::minActiveN(), af2sp::maxN(),
      af2sp::SEER16_ACTIVE, fp8TriHopper(), af2sp::msaEnabled(), f8m::on()
  });
  const bool spFoldActive = spFoldWant && af2sp::sm90Ready();
  void* spWorkPtr = nullptr;
  if (spFoldActive) {
    const int msaTotalRows = t.N + t.T;
    const int spMsaRows = (af2sp::msaEnabled() && msaTotalRows > 0 && msaTotalRows <= af2sp::MAX_SP_N) ? msaTotalRows : 0;
    const int spMsaH = (spMsaRows > 0 && M.has("w/evoformer/evoformer_iteration/msa_row_attention_with_pair_bias/attention/query_w"))
        ? std::min(16, (int)dimW("evoformer/evoformer_iteration/msa_row_attention_with_pair_bias/attention/query_w", 2))
        : 4;
    const int spMaxH = std::max(4, spMsaH);
    const af2sp::WorkspaceLayout spLay = af2sp::computeWorkspaceLayout(L, spMsaRows, spMaxH);
    if (spLay.totalBytes == 0) {
      fprintf(stderr, "af2sp: invalid workspace layout (L=%d, msaRows=%d, maxH=%d)\n", L, spMsaRows, spMaxH);
      lfExit(1);
    }
    CK(devMalloc(&spWorkPtr, spLay.totalBytes + sizeof(uint32_t)));
    auto* spBase = static_cast<uint8_t*>(spWorkPtr);
    seer::af2SoftMask = reinterpret_cast<uint32_t*>(spBase + spLay.spBufOff);
    seer::af2SoftTicket = reinterpret_cast<uint32_t*>(spBase + spLay.totalBytes);
    af2sp::bindFoldWorkspace(spWorkPtr, spLay);
    af2sp::FOLD_ACTIVE = true;
    af2sp::DENSE_THIS_PASS = false;
  }
  struct Af2SpGuard {
    void*& work;
    cudaGraphExec_t& graph;
    ~Af2SpGuard() {
      fl90::AF2_SP_FN = nullptr;
      fl90::AF2_SP_CTX = nullptr;
      seer::af2SoftMask = seer::af2SoftTicket = nullptr;
      af2sp::clearFoldState();
      if (!work) return;
      const bool unwinding = std::uncaught_exceptions() > 0;
      if (graph) {
        const cudaError_t ge = cudaGraphExecDestroy(graph);
        graph = nullptr;
        SLOT_CAPTURED.clear();
        if (!unwinding) CK(ge);
      }
      if (unwinding) cudaStreamSynchronize(STREAM);
      else CK(cudaStreamSynchronize(STREAM));
      const cudaError_t fe = lfFree(work);
      work = nullptr;
      ++MEM_GEN;
      if (!unwinding) CK(fe);
    }
  } af2SpGuard{spWorkPtr, graph};
#endif
#if LF_AF2_MSA16_SP_ON
  {
    static LF_TLS bool msa16SpHooked = false;
    if (!msa16SpHooked) {
      FORGET_HOOKS.push_back([] {
        if (lfOutsideCapture(STREAM)) {
          (void)releaseAf2Msa16SpBuf(true);
        } else if (!af2msa16sp::state().ownsWideBuf) {
          af2msa16sp::foldReset();
        }
      });
      msa16SpHooked = true;
    }
  }
  af2msa16sp::foldReset();
  const int64_t msa16SpRows64 = (t.N >= 0 && t.T >= 0)
      ? (static_cast<int64_t>(t.N) + static_cast<int64_t>(t.T))
      : -1;
  const int msa16SpRows = (msa16SpRows64 >= 0 && msa16SpRows64 <= af2msa16sp::MAX_ROWS)
      ? static_cast<int>(msa16SpRows64)
      : 0;
  const bool msa16SpBf16 =
#ifdef MSA16_HALF_TEST
      false;
#else
      bf16Kernels();
#endif
  const af2msa16sp::FoldPolicy msa16SpPol{
      ccOf(), hopperKernels(), L, msa16SpRows,
      FAST, AF2_P16, msa16SpBf16, f8m::on() || fp8TriHopper(),
      AF2_TIGHT, warm, !oracle.empty(), writeFrames, saveEmbeddings, dropout.enabled,
      TOLERANCE, passes, fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD,
      sparseAllowed() && approxAllowed(2) && lfmath::allowApprox(),
      M.has("asym_id") && L > 0 && M.len("asym_id") == static_cast<size_t>(L),
      fl90::gated4x4VScale(L, af2msa16sp::HEADS, af2msa16sp::D_HEAD) != 1.f
  };
  bool msa16SpFoldActive = false;
  const int msa16SpEnd = af2msa16sp::sparsePassLimit(passes, LF_FL_SP_PASSES);
  if (af2msa16sp::envEnabled() && msa16SpEnd > 0 && af2msa16sp::foldPolicyAllowed(msa16SpPol)) {
    const auto bufLay = af2msa16sp::wideBufLayout(msa16SpRows, af2msa16sp::HEADS);
    auto& mw = seer::metaDev16Wide();
    int curDev = -1;
    const bool devOk = (cudaGetDevice(&curDev) == cudaSuccess) && curDev >= 0;
    const bool outsideCap = lfOutsideCapture(STREAM);
    const bool hasRoom = (outsideCap && bufLay.ok && bufLay.totalBytes > 0u && !mw.bMax)
        ? roomFor(bufLay.totalBytes) : false;
    if (devOk && af2msa16sp::allocPreconditionOk(!outsideCap, curDev, mw.bMax != nullptr,
                                                 msa16SpRows, af2msa16sp::HEADS, hasRoom)) {
      bool ownsFloor = true;
#if LF_AF2_SEER_ON
      ownsFloor = !seerAf2Job;
#endif
      const uint64_t localChainFloor = ownsFloor
          ? af2msa16sp::computeChainFloorMask(M.i("asym_id"), L)
          : 0ull;
      float* b = nullptr;
      ++MEM_GEN;
      const cudaError_t err = lfMalloc(&b, bufLay.totalBytes);
      if (err == cudaErrorMemoryAllocation) {
        if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
      } else {
        CK(err);
        if (b) {
          msa16SpFoldActive = af2msa16sp::foldBegin(msa16SpPol, true, curDev, bufLay.rg4, bufLay.heads, true, ownsFloor);
          if (msa16SpFoldActive) {
            mw = {};
            mw.bMax = b;
            mw.spBuf64 = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(b) + bufLay.spBufOffset);
            mw.maxRg4 = bufLay.rg4;
            mw.maxH = bufLay.heads;
            if (ownsFloor) seer::FL16_CHAIN_FLOOR_MASK = localChainFloor;
          } else {
            const cudaError_t fe = lfFree(b);
            ++MEM_GEN;
            CK(fe);
          }
        }
      }
    }
  }
  struct Af2Msa16SpGuard {
    bool active;
    cudaGraphExec_t& graph;
    ~Af2Msa16SpGuard() noexcept(false) {
      if (!active) return;
      const auto graphErr = graph ? cudaGraphExecDestroy(graph) : cudaSuccess;
      if (graph) { graph = nullptr; SLOT_CAPTURED.clear(); }
      const auto relErr = releaseAf2Msa16SpBuf(true);
      if (!std::uncaught_exceptions()) { CK(graphErr); CK(relErr); }
    }
  } af2Msa16SpGuard{msa16SpFoldActive, graph};
#endif
#if LF_AF2_MSA8_SP_ON
  {
    static LF_TLS bool msa8SpHooked = false;
    if (!msa8SpHooked) {
      FORGET_HOOKS.push_back([] {
        if (lfOutsideCapture(STREAM)) {
          (void)releaseAf2Msa8SpBuf(true);
        } else if (!af2msa8sp::state().ownsWideBuf) {
          af2msa8sp::foldReset();
        }
      });
      msa8SpHooked = true;
    }
  }
  af2msa8sp::foldReset();
  const int64_t msa8SpRows64 = (t.N >= 0 && t.T >= 0)
      ? (static_cast<int64_t>(t.N) + static_cast<int64_t>(t.T))
      : -1;
  const int msa8SpRows = (msa8SpRows64 >= 0 && msa8SpRows64 <= af2msa8sp::MAX_ROWS)
      ? static_cast<int>(msa8SpRows64)
      : 0;
  const bool msa8SpBf16 =
#ifdef MSA16_HALF_TEST
      false;
#else
      bf16Kernels();
#endif
  const float msa8SpVScale = fl90::gated4x4VScale(L, af2msa8sp::HEADS, af2msa8sp::D_HEAD);
  const bool msa8SpRowPackReady = (LF_AF2_ROWPACK != 0) && msa90::on() && msa90::haccOk() &&
      fl90::pv8ApproxOn() && fl90::approxExpAllowed() &&
      (msa8SpVScale > 0.f && msa8SpVScale <= 0.0625f) &&
      (msa8SpRows >= msa90::MIN_ROWS);
  const af2msa8sp::FoldPolicy msa8SpPol{
      ccOf(), hopperKernels(), L, msa8SpRows,
      FAST, AF2_P16, msa8SpBf16, f8m::on(), msa8SpRowPackReady,
      AF2_TIGHT, warm, !oracle.empty(), writeFrames, saveEmbeddings, dropout.enabled,
      TOLERANCE, passes, fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD,
      sparseAllowed() && approxAllowed(2) && lfmath::allowApprox(),
      M.has("asym_id") && L > 0 && M.len("asym_id") == static_cast<size_t>(L)
  };
  bool msa8SpFoldActive = false;
  af2msa8sp::WideBufLayout msa8SpBufLay{};
  const int msa8SpEnd = af2msa8sp::sparsePassLimit(passes, LF_FL_SP_PASSES);
  if (af2msa8sp::envEnabled() && msa8SpEnd > 0 && af2msa8sp::foldPolicyAllowed(msa8SpPol)) {
    const auto bufLay = af2msa8sp::wideBufLayout(msa8SpRows, af2msa8sp::HEADS);
    auto& mw = seer::metaWide();
    int curDev = -1;
    const bool devOk = (cudaGetDevice(&curDev) == cudaSuccess) && curDev >= 0;
    const bool outsideCap = lfOutsideCapture(STREAM);
    const bool alreadyAlloc = (mw.bMax != nullptr || mw.sp != nullptr || mw.n != 0);
    const bool hasRoom = (outsideCap && bufLay.ok && bufLay.totalBytes > 0u && !alreadyAlloc)
        ? roomFor(bufLay.totalBytes) : false;
    if (devOk && af2msa8sp::allocPreconditionOk(!outsideCap, curDev, alreadyAlloc,
                                                msa8SpRows, af2msa8sp::HEADS, hasRoom)) {
      bool ownsFloor = true;
#if LF_AF2_SEER_ON
      ownsFloor = ownsFloor && !seerAf2Job;
#endif
#if LF_AF2_MSA16_SP_ON
      ownsFloor = ownsFloor && !msa16SpFoldActive;
#endif
      const uint64_t localChainFloor = ownsFloor
          ? af2msa8sp::computeChainFloorMask(M.i("asym_id"), L)
          : 0ull;
      float* b = nullptr;
      ++MEM_GEN;
      const cudaError_t err = lfMalloc(&b, bufLay.totalBytes);
      if (err == cudaErrorMemoryAllocation) {
        if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
      } else {
        CK(err);
        if (b) {
          struct LocalBufGuard {
            float* ptr;
            ~LocalBufGuard() noexcept {
              if (ptr) {
                (void)lfFree(ptr);
                ++MEM_GEN;
              }
            }
          } localBufGuard{b};
          msa8SpFoldActive = af2msa8sp::foldBegin(msa8SpPol, true, curDev, bufLay.rg4, bufLay.heads, true, ownsFloor);
          if (msa8SpFoldActive) {
            mw = {};
            mw.bMax = b;
            mw.sp = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(b) + bufLay.spBufOffset);
            mw.n = L;
            mw.heads = af2msa8sp::HEADS;
            mw.msaHeads = af2msa8sp::HEADS;
            mw.maxRg4 = bufLay.rg4;
            mw.maxH = bufLay.heads;
            mw.ticket = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(b) + bufLay.ticketOffset);
            seer::af2Msa8Mask = mw.sp;
            seer::af2Msa8Ticket = mw.ticket;
            if (ownsFloor) seer::FL16_CHAIN_FLOOR_MASK = localChainFloor;
            msa8SpBufLay = bufLay;
            localBufGuard.ptr = nullptr;
          } else {
            localBufGuard.ptr = nullptr;
            const cudaError_t fe = lfFree(b);
            ++MEM_GEN;
            CK(fe);
          }
        }
      }
    }
  }
  struct Af2Msa8SpGuard {
    bool active;
    cudaGraphExec_t& graph;
    ~Af2Msa8SpGuard() noexcept(false) {
      if (!active) return;
      const auto graphErr = graph ? cudaGraphExecDestroy(graph) : cudaSuccess;
      if (graph) { graph = nullptr; SLOT_CAPTURED.clear(); }
      const auto relErr = releaseAf2Msa8SpBuf(true);
      if (!std::uncaught_exceptions()) { CK(graphErr); CK(relErr); }
    }
  } af2Msa8SpGuard{msa8SpFoldActive, graph};
#endif
  for (bool again = true; again;) {
  again = false;
  for (int pass = 0; pass < passes; ++pass) {
#if LF_AF2_SEER_ON || LF_AF2_SEER_SM12
#if LF_AF2_SEER_ON
    const bool wantSpAf2 = seerAf2Job && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && pass < sparseEnd;
#else
    constexpr bool wantSpAf2 = false;
#endif
#if LF_AF2_SEER_SM12
    const bool wantSpSm12 = seerSm12Job && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && pass < sparseEndSm12;
#else
    constexpr bool wantSpSm12 = false;
#endif
    const bool wantSp = wantSpAf2 || wantSpSm12;
    if (graph && fl90::SPARSE_PASS != wantSp) {
      CK(cudaGraphExecDestroy(graph)); graph = nullptr; SLOT_CAPTURED.clear();
    }
    fl90::SPARSE_PASS = wantSp;
    fl90::SEER_READY = false;
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
    const bool sp80DenseLast = sp80FoldActive && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
        af2sp80::denseLast() && passes >= 2 && pass + 1 == passes;
    const bool sp80PassActive = sp80FoldActive && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !sp80DenseLast;
    if (sp80FoldActive) {
      if (graph && af2sp80::isPassActive() != sp80PassActive) {
        CK(cudaGraphExecDestroy(graph)); graph = nullptr; SLOT_CAPTURED.clear();
      }
      af2sp80::setPassDense(!sp80PassActive);
    }
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
    const bool spDenseLast = af2sp::FOLD_ACTIVE && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                             af2sp::denseLastEnabled() && passes >= 2 && (pass == passes - 1);
    if (spDenseLast && graph) {
      CK(cudaGraphExecDestroy(graph)); graph = nullptr; SLOT_CAPTURED.clear();
    }
#endif
#if LF_AF2_MSA16_SP_ON
    const bool msa16SpPassActive = msa16SpFoldActive &&
        af2msa16sp::passEligible(pass, passes, LF_FL_SP_PASSES, fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD);
    if (msa16SpFoldActive) {
      if (af2msa16sp::isPassActive() != msa16SpPassActive) {
        if (graph) {
          CK(cudaGraphExecDestroy(graph)); graph = nullptr; SLOT_CAPTURED.clear();
        }
        af2msa16sp::clearCaptured();
      }
      af2msa16sp::setPassActive(msa16SpPassActive);
    }
#endif
#if LF_AF2_MSA8_SP_ON
    const bool msa8SpPassActive = msa8SpFoldActive &&
        af2msa8sp::passEligible(pass, passes, LF_FL_SP_PASSES, fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD);
    if (msa8SpFoldActive) {
      if (af2msa8sp::isPassActive() != msa8SpPassActive) {
        if (graph) {
          CK(cudaGraphExecDestroy(graph)); graph = nullptr; SLOT_CAPTURED.clear();
        }
        af2msa8sp::clearCaptured();
      }
      af2msa8sp::setPassActive(msa8SpPassActive);
    }
#endif
    bool check = pass == 0 && !oracle.empty();
    // The graph captures mask addresses, never RNG state. Refill on the
    // fold's stream before every pass, including each graph replay.
    extra.draw(seed, pass, af2drop::Extra);
    main.draw(seed, pass, af2drop::Main);
    tmpl.draw(seed, pass, af2drop::Template);
#ifdef AF2_DROPOUT_TEST
    if (dropout.enabled) af2drop::probe(out, pass, extra, main, tmpl);
#endif
    embed(t, pass, prevRow, prevPair, prevPos, extra16Base(check, AF2_TIGHT, AF2_P16));
    // (the embedding's own buffers, on a card short of room - not its two masks, which the stacks read)
    if (tight) releaseScratch({ "emb.dgram", "emb.dgl", "emb.prevln", "emb.rel", "emb.rell", "emb.tmp", "emb.extraFeat" });
    if (graphKinds >= 0 && maskKinds() != graphKinds) graphKinds = -2;     // (never equal again: every later pass is eager)
#if LF_AF2_SEER_ON || LF_AF2_SEER_SM12 || (defined(LF_AF2_SP80) && LF_AF2_SP80) || (defined(LF_AF2_SP_ON) && LF_AF2_SP_ON) || LF_AF2_MSA16_SP_ON || LF_AF2_MSA8_SP_ON
    if (!graphs || tight || pass <= capturePass || maskKinds() != graphKinds || !graph) {
#else
    if (!graphs || tight || pass <= capturePass || maskKinds() != graphKinds) {
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
      af2sp::DENSE_THIS_PASS = spDenseLast;
#endif
      rest(check, pass);
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
      af2sp::DENSE_THIS_PASS = false;
#endif
      if (embeddingsOnly && !warm && pass + 1 == passes) break;
#if LF_AF2_SEER_ON || LF_AF2_SEER_SM12 || (defined(LF_AF2_SP80) && LF_AF2_SP80) || (defined(LF_AF2_SP_ON) && LF_AF2_SP_ON) || LF_AF2_MSA16_SP_ON || LF_AF2_MSA8_SP_ON
      int graphEnd = std::max(passes, 2);
#if LF_AF2_SEER_ON
      if (wantSpAf2) graphEnd = std::min(graphEnd, sparseEnd);
#endif
#if LF_AF2_SEER_SM12
      if (wantSpSm12) graphEnd = std::min(graphEnd, sparseEndSm12);
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
      if (sp80PassActive && af2sp80::denseLast() && passes >= 2) graphEnd = std::min(graphEnd, passes - 1);
#endif
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
      if (af2sp::FOLD_ACTIVE && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && af2sp::denseLastEnabled() && passes >= 2)
        graphEnd = std::min(graphEnd, passes - 1);
#endif
#if LF_AF2_MSA16_SP_ON
      if (msa16SpPassActive) graphEnd = std::min(graphEnd, msa16SpEnd);
#endif
#if LF_AF2_MSA8_SP_ON
      if (msa8SpPassActive) graphEnd = std::min(graphEnd, msa8SpEnd);
#endif
      if (graphs && !tight && pass == capturePass && pass + 1 < graphEnd && !graph) capture();   // (while the GPU runs it)
#else
      if (graphs && !tight && pass == capturePass && pass + 1 < std::max(passes, 2) && !graph) capture();   // (while the GPU runs it)
#endif
      tapPass(pass);
      if (settled(pass)) break;
      continue;
    }
#ifdef AF2_DROPOUT_TEST
    printf("test: graph replay pass %d\n", pass);
#endif
    CK(cudaGraphLaunch(graph, STREAM));
#if LF_AF2_MSA16_SP_ON
    af2msa16sp::recordReplay();
#endif
#if LF_AF2_MSA8_SP_ON
    af2msa8sp::recordReplay();
#endif
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
    SCRIBBLE_LAST = replayEndsIn;
#endif
    tapPass(pass);
    if (settled(pass)) break;
  }
  CK(cudaStreamSynchronize(STREAM));
  if (fl90::pvOverflowed()) {
    // The retry reuses the slots reserved before the loop. Shrinking here
    // can leave no slot for any of the replacement pass summaries.
    if (tapPasses) TAP().drain();
    fprintf(stderr, "warning: the attention's half-precision accumulators overflowed; folding again with f32 accumulators\n");
    fl90::PV_HACC_OFF = again = true;
#if LF_AF2_SEER_ON
    fl90::SPARSE_PASS = false;
#if LF_FL_SP_SEER != 0
    fl90::SEER_READY = false;
#endif
#endif
#if LF_AF2_SEER_SM12
    fl90::SPARSE_PASS = false;
    fl90::SEER_READY = false;
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
    if (sp80FoldActive) af2sp80::setPassDense(true);
#endif
    if (graph) { CK(cudaGraphExecDestroy(graph)); graph = nullptr; SLOT_CAPTURED.clear(); }
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
    fl90::AF2_SP_FN = nullptr;
    fl90::AF2_SP_CTX = nullptr;
    af2sp::FOLD_ACTIVE = false;
    af2sp::DENSE_THIS_PASS = false;
#endif
#if LF_AF2_MSA16_SP_ON
    if (msa16SpFoldActive) af2msa16sp::resetCallsOnRetry();
#endif
#if LF_AF2_MSA8_SP_ON
    af2msa8sp::resetCallsOnRetry();
#endif
    CK(cudaMemset(prevRow, 0, (size_t)L * 256 * 4)); CK(cudaMemset(tight ? t.pair : prevPair, 0, pairs * 128 * 4));
    CK(cudaMemset(prevPos, 0, (size_t)L * 37 * 3 * 4));
    previous37.clear(); lastPassPos->clear(); converged = -1; ran = passes;
  }
  }
#if LF_AF2_MSA16_SP_ON
  if (!warm && af2msa16sp::envTraceEnabled()) {
    fprintf(stderr, "[AF2_MSA16_SP_TRACE] calls=%llu\n", (unsigned long long)af2msa16sp::executedCalls());
    fflush(stderr);
  }
#endif
#if LF_AF2_MSA8_SP_ON
  if (!warm && af2msa8sp::envTraceEnabled()) {
    af2msa8sp::SpBufSummary spSum{};
    const auto& mw = seer::metaWide();
    if (msa8SpFoldActive && msa8SpBufLay.ok && mw.sp && af2msa8sp::sparseCalls() > 0) {
      std::vector<uint8_t> hSp(msa8SpBufLay.spBufBytes);
      if (cudaMemcpy(hSp.data(), mw.sp, msa8SpBufLay.spBufBytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
        spSum = af2msa8sp::summarizeSpBuf(reinterpret_cast<const uint32_t*>(hSp.data()),
                                          msa8SpBufLay.spBufBytes, L, msa8SpRows, af2msa8sp::HEADS);
      } else {
        (void)cudaGetLastError();
      }
    }
    const int nTiles = af2msa8sp::tileCount(L);
    fprintf(stderr,
            "[AF2_MSA8_SP_TRACE] active=%d L=%d rows=%d tiles=%d skipB=%d sparse=%llu dense=%llu kept=%.2f/%d(%.1f%%) spDiag=%u tag=%u\n",
            msa8SpFoldActive ? 1 : 0, L, msa8SpRows, nTiles, af2msa8sp::skipBlocks(),
            (unsigned long long)af2msa8sp::sparseCalls(), (unsigned long long)af2msa8sp::denseCalls(),
            spSum.valid ? spSum.meanKept : 0.0, spSum.valid ? spSum.tiles : nTiles,
            spSum.valid ? spSum.keptPct : 0.0, spSum.spDiag, spSum.tag);
    fflush(stderr);
  }
#endif
  double foldMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
  if (tapPasses) TAP().shrink();   // (every pass's line and files out before the fold says it is done)
  passGuard.active = false;
  if (profile && !warm) trace.stop(30);
  if (embeddingsOnly && !warm) { release(); return 0; }
  if (warm) {
    if (!AF2_TIGHT && paeLogits) {
      float* tmF = scratch<float>("tap.tm", pairs);          // (the kernels and scratch tapPass will use)
      if (writeFrames || !LF_AF2_TAP_OPT) paeTmK<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(paeLogits, pairs, 5.f, scratch<float>("tap.pae", pairs), tmF);
      else tmOnlyK<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(paeLogits, pairs, 5.f, tmF);
      if (tapGpuRows) tmTapRowsK<<<L, 256, 0, STREAM>>>(tmF, Idev("asym_id"), scratch<double>("tap.tmRows", (size_t)L * 2), L);
    }
    warmStackWeights(t.extraZeros, multimer, monomerTemplates, t.msaOnes ? t.N + t.T : 0);
    release();
    // (its scratch is kept for the fold it warms - but not on a card short of room, whose stages give theirs back as
    // they go: kept, 21 GB of it sat beside a 4,080-residue multimer's own pair and its first triangle ran out)
    if (AF2_TIGHT) releaseScratch();
    return 0;
  }
  std::vector<float> pl = download(plddtLogits, (size_t)L * 50);
  std::vector<float> centres(50); for (int b = 0; b < 50; ++b) centres[b] = (b + 0.5f) * 2.f;
  std::vector<float> plddt = expectation(pl, L, 50, centres);
  std::vector<int> asym(L); CK(cudaMemcpy(asym.data(), Idev("asym_id"), L * 4, cudaMemcpyDeviceToHost));
  bool chains = false; for (int i = 1; i < L; ++i) chains |= asym[i] != asym[0];
  std::vector<float> pae;          // the expected PAE a pair
  float ptm, iptm;
  ptm::Chains chainScores;   // chain_ptm, chain_iptm, chain_pair_iptm: AF3's, off its interface term (every AF2 token a residue: every one an anchor)
  const ptm::Layout chainLayout = ptm::layout(asym.data(), nullptr, L);
  {
    float d0 = 1.24f * std::cbrt((float)std::max(L, 19) - 15.f) - 1.8f;
    float* pe = scratch<float>("head.paeE", pairs);
    const int nc = chainLayout.nc();
    std::vector<float> d0s((size_t)nc * nc);
    for (int a = 0; a < nc; ++a)
      for (int b = 0; b < nc; ++b) d0s[(size_t)a * nc + b] = (float)ptm::d0(a == b ? chainLayout.count[a] : chainLayout.count[a] + chainLayout.count[b]);
    int* chainOfD = scratch<int>("head.chainOf", L); float* d0sD = scratch<float>("head.chainD0", d0s.size());
    CK(cudaMemcpyAsync(chainOfD, chainLayout.of.data(), L * 4, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(d0sD, d0s.data(), d0s.size() * 4, cudaMemcpyHostToDevice, STREAM));
    const bool finalTmGpu = LF_AF2_FINAL_TM_GPU && LF_AF2_FUSE_PAE_TM;
    if (finalTmGpu) {
      const int rb = (int)std::max<size_t>(1, std::min<size_t>(L, AF2_CHUNK / ((size_t)L * 64)));
      const size_t per = (size_t)rb * L;
      double* ttC = scratch<double>("head.tmTChunk", per);
      double* tiC = scratch<double>("head.tmIChunk", per);
      double* tmRowsD = scratch<double>("head.tmRows", (size_t)L * 2);
      double* chainRowsD = scratch<double>("head.tmChainRows", (size_t)L * nc);
      float* lgC = AF2_TIGHT ? scratch<float>("head.paeChunk", per * 64) : nullptr;
      for (int i0 = 0; i0 < L; i0 += rb) {
        const int b = std::min(rb, L - i0);
        const size_t p0 = (size_t)i0 * L, n = (size_t)b * L;
        const float* lg = AF2_TIGHT ? lgC : paeLogits + p0 * 64;
        if (AF2_TIGHT) linearB(t.pair + p0 * 128, "predicted_aligned_error_head/logits", -1, lgC, n, 128, 64);
        paeTmInterfacePairsK<<<(unsigned)((n + 7) / 8), 256, 0, STREAM>>>(lg, n, p0, L, d0, chainOfD, nc, d0sD, pe + p0, ttC, tiC);
        tmFinalRowsAtK<<<(unsigned)b, 256, 0, STREAM>>>(ttC, Idev("asym_id"), tmRowsD, L, i0);
        tmFinalChainRowsAtK<<<(unsigned)b, 256, 0, STREAM>>>(tiC, chainOfD, chainRowsD, L, nc, i0);
      }
      if (AF2_TIGHT) releaseScratch({ "head.tmTChunk", "head.tmIChunk", "head.paeChunk" });
      pae = download(pe, pairs);
      std::vector<double> tmRows((size_t)L * 2), rows((size_t)L * nc);
      CK(cudaMemcpy(tmRows.data(), tmRowsD, tmRows.size() * 8, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(rows.data(), chainRowsD, rows.size() * 8, cudaMemcpyDeviceToHost));
      ptm = 0; iptm = chains ? 0.f : NAN;
      for (int i = 0; i < L; ++i) {
        ptm = std::max(ptm, (float)(tmRows[2 * i] / ((double)L + 1e-8)));
        if (chains) {
          double cnt = (double)(L - chainLayout.count[chainLayout.of[i]]);
          if (cnt > 0) iptm = std::max(iptm, (float)(tmRows[2 * i + 1] / (cnt + 1e-8)));
        }
      }
      chainScores = ptm::reduceRows(rows.data(), L, chainLayout, nullptr);
    } else {
      double* tt = scratch<double>("head.tmT", pairs);
      double* ti = scratch<double>("head.tmI", pairs);
      // (on a card short of room the last pass's logits a chunk at a time, each chunk's terms on the device too: they went
      // to the host whole and were softmaxed there, 4.9 s of 9GOC's 1,702-residue fold)
      if (AF2_TIGHT) paeChunked(t.pair, L, [&](const float* chunk, size_t r0, size_t r) {
        if (LF_AF2_FUSE_PAE_TM) {
          paeTmInterfacePairsK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(chunk, r, r0, L, d0, chainOfD, nc, d0sD, pe + r0, tt + r0, ti + r0);
        } else {
          paeTmPairsK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(chunk, r, d0, pe + r0, tt + r0);
          tmInterfaceK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(chunk, r, r0, L, chainOfD, nc, d0sD, ti);
        }
      });
      else {
        if (LF_AF2_FUSE_PAE_TM) {
          paeTmInterfacePairsK<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(paeLogits, pairs, 0, L, d0, chainOfD, nc, d0sD, pe, tt, ti);
        } else {
          paeTmPairsK<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(paeLogits, pairs, d0, pe, tt);
          tmInterfaceK<<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(paeLogits, pairs, 0, L, chainOfD, nc, d0sD, ti);
        }
      }
      pae = download(pe, pairs);
      std::vector<double> tm(pairs);
      CK(cudaMemcpy(tm.data(), tt, pairs * 8, cudaMemcpyDeviceToHost));
      ptm = tmFromTerms(tm, L, asym, false);
      iptm = chains ? tmFromTerms(tm, L, asym, true) : NAN;
      CK(cudaMemcpy(tm.data(), ti, pairs * 8, cudaMemcpyDeviceToHost));
      std::vector<double> rows((size_t)L * nc, 0.0);
      for (int i = 0; i < L; ++i)
        for (int j = 0; j < L; ++j) rows[(size_t)i * nc + chainLayout.of[j]] += tm[(size_t)i * L + j];
      chainScores = ptm::reduceRows(rows.data(), L, chainLayout, nullptr);
    }
  }
  const bool saveOutput = out != "/dev/null";
  if (saveOutput && RAW_CONFIDENCES) {
    if (AF2_TIGHT || paeLogits == nullptr) {
      fprintf(stderr, "--raw-confidences needs the PAE head's logits whole, which a card this short of room never holds\n");
      release();
      return 1;
    }
    const std::string stem = out.size() > 4 && (out.substr(out.size() - 4) == ".pdb" || cifPath(out)) ? out.substr(0, out.size() - 4) : out;
    {  // Release the 64 floats per pair before formatting the raw JSON.
      const std::vector<float> logits = download(paeLogits, pairs * 64);
      FILE* lf = openOut(stem + "_pae_logits.f32", "wb");
      fwrite(logits.data(), 4, logits.size(), lf);
      closeOut(lf, stem + "_pae_logits.f32");
    }
#if LF_AF2_FAST_POST
    af2_post::writeRawConfidencesFile(
        stem + "_raw_confidences.json", plddt.data(), L, pae.data(), pairs, ptm, iptm,
        [](const std::string& path) { return openOut(path, "w"); },
        [](FILE* fp, const std::string& path) { closeOut(fp, path); });
#else
    std::string j = "{\"plddt\": [";
    char b[48];
    for (int i = 0; i < L; ++i) { snprintf(b, sizeof b, "%s%.9g", i ? ", " : "", plddt[i]); j += b; }
    j += "], \"pae\": [";
    for (size_t k = 0; k < pairs; ++k) { snprintf(b, sizeof b, "%s%.9g", k ? ", " : "", pae[k]); j += b; }
    snprintf(b, sizeof b, "%.9g", ptm);
    j += "], \"ptm\": " + std::string(b) + ", \"iptm\": ";
    snprintf(b, sizeof b, "%.9g", iptm);
    j += (std::isfinite(iptm) ? std::string(b) : std::string("null")) + "}\n";
    FILE* jf = openOut(stem + "_raw_confidences.json", "w");
    fwrite(j.data(), 1, j.size(), jf);
    closeOut(jf, stem + "_raw_confidences.json");
#endif
  }
  double mean = 0; for (float v : plddt) mean += v; mean /= L;
  // the PDB
  std::vector<float> pos = download(so.pos37, (size_t)L * 37 * 3);
  std::vector<int> aatype(L), ri(L);
  CK(cudaMemcpy(aatype.data(), Idev("aatype"), L * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ri.data(), Idev("residue_index"), L * 4, cudaMemcpyDeviceToHost));
  int firstAsym = *std::min_element(asym.begin(), asym.end());
  const auto modelRi = ri;
  if (M.has("output_residue_index")) ri.assign(M.i("output_residue_index"), M.i("output_residue_index") + L);
  auto formatPdb = [&]() {
    return formatAf2Pdb(L, asym.data(), firstAsym, aatype.data(), ri.data(), mask37, pos.data(), plddt.data(),
                        ATOM37, RESTYPE3, pdbChain);
  };
  std::string pdbText;
  if (cifPath(out)) {
    std::vector<ScoreAtom> atoms;
    std::vector<float> bfactor((size_t)L * 37);
    std::vector<int> carbon(L, -1), nitrogen(L, -1);
    for (int i = 0; i < L; ++i) {
      int aa = std::min(std::max(aatype[i], 0), 20);
      for (int a = 0; a < 37; ++a) {
        if (mask37[aa * 37 + a] == 0) continue;
        ScoreAtom atom;
        atom.slot = (size_t)i * 37 + a;
        atom.chain = chainLabel(asym[i] - firstAsym + 1);
        atom.res = atom.comp = RESTYPE3[aatype[i] > 19 ? 20 : aa];
        atom.name = ATOM37[a]; atom.element = atom.name.substr(0, 1);
        atom.seq = ri[i] + 1; atom.icode = ' '; atom.het = false; atom.molecule = 1;
        if (atom.name == "C") carbon[i] = (int)atoms.size();
        if (atom.name == "N") nitrogen[i] = (int)atoms.size();
        atoms.push_back(atom); bfactor[atom.slot] = plddt[i];
      }
    }
    // Authored numbering can have arbitrary gaps. Preserve implicit peptide
    // topology explicitly in mmCIF, while real model-position gaps stay broken.
    std::vector<std::pair<size_t, size_t>> links;
    for (int i = 1; i < L; ++i)
      if (asym[i] == asym[i - 1] && modelRi[i] == modelRi[i - 1] + 1 && carbon[i - 1] >= 0 && nitrogen[i] >= 0)
        links.push_back({(size_t)carbon[i - 1], (size_t)nitrogen[i]});
    try { writeCif(out, pos, bfactor.data(), atoms, links); }   // (a file it cannot write: named, and the job ends - #6)
    catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
  } else if (saveOutput) {
    pdbText = formatPdb();
    FILE* f = openOut(out, "w");
    if (!f) { fprintf(stderr, "cannot write %s: %s\n", out.c_str(), strerror(errno)); return 1; }
    fwrite(pdbText.data(), 1, pdbText.size(), f);
    closeOut(f, out);
  }
  // (the last pass's pair as f32: the recycled copy where the pair itself is bf16)
  if (saveOutput &&
      writeConfidences(out, AF2_P16 ? prevPair : t.pair, L, mask37, aatype, asym, ri, firstAsym, plddt, pae, ptm, iptm, mean,
                       chainScores, chainLayout)) { release(); return 1; }
  // All GPU fold tensors have been downloaded/consumed; release per-fold buffers before --relax
  // so OpenMM Amber relaxation does not share VRAM with dead MSA/extra/pair/prevPair allocations.
  release();
  printf("mean pLDDT %.2f  pTM %.4f", mean, ptm);
  if (chains) printf("  ipTM %.4f", iptm);
  printf("  -> %s  (%d passes, %.1f ms)\n", out.c_str(), ran, foldMs);
  if (converged >= 0) printf("converged at %.2f A after %d passes\n", converged, ran);
  if (RELAX) {
    if (*std::max_element(aatype.begin(), aatype.end()) > 19) { fprintf(stderr, "Error: --relax takes the 20 standard residues: an X has no atoms\n"); release(); return 1; }
    const auto r0 = std::chrono::steady_clock::now();
    const std::string& text = pdbText.empty() ? (pdbText = formatPdb()) : pdbText;
    // (under the capture lock: the relax allocates, frees and captures graphs of its own, which would break another
    // --multi thread's capture)
    std::string summary, relaxed;
    try {
      std::lock_guard<std::recursive_mutex> l(CAPTURE_MU);
      relaxed = omm_relax::relaxPdbText(text, 3, 0, 0, summary);
    } catch (const std::exception& e) {
      fprintf(stderr, "Error: --relax failed: %s\n", e.what());
      release();
      return 1;
    }
    auto stripExt = [](const std::string& p) {
      std::string lo = p;
      for (char& c : lo) c = (char)tolower((unsigned char)c);
      if (lo.size() > 6 && lo.compare(lo.size() - 6, 6, ".mmcif") == 0) return p.substr(0, p.size() - 6);
      if (lo.size() > 4 && (lo.compare(lo.size() - 4, 4, ".pdb") == 0 || lo.compare(lo.size() - 4, 4, ".cif") == 0)) return p.substr(0, p.size() - 4);
      return p;
    };
    const std::string outRelaxed = saveOutput ? stripExt(out) + "_relaxed.pdb" : out;
    if (saveOutput) {
      FILE* rf = openOut(outRelaxed, "w");
      fwrite(relaxed.data(), 1, relaxed.size(), rf);
      closeOut(rf, outRelaxed);
    }
    printf("relaxed: %s  -> %s  (%.0f ms)\n", summary.c_str(), outRelaxed.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count());
  }
  release();
  // Sample after retiring per-job temporaries (including tmplheld.) so consecutive healthy
  // requests can still capture after pass 0. Two-pass cold folds need not have built a graph.
  if (!tight && graphs) {
    lastShape = shape;
    lastScratchReleases = SCRATCH_RELEASES;
  }
  return 0;
}

// --detach-output: on success the last line is "af2: done" and stdout closes, so a caller reading it to
// its end returns while the driver releases this process's device (0.16 s of exit)
static LF_TLS bool DETACH = false;
static LF_TLS bool IN_MULTI = false;     // a thread of --multi: serving ends by returning, not by ending the process
static int foldMain(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: af2 <input dir> --weights=<dir> [--oracle=<dir>] [--out=fold.pdb] [--recycles=N] [--use-dropout [--seed=N]]\n"); return 1; }
  DropoutOptions dropout;
  std::string weights, bundleDir, oracle, out = "fold.pdb", warmShape, serveDir; int recycles = -1; bool profile = false, waitInput = false, waitForever = false;
  // one precision path; --f32 is the float32 reference path the oracles hold to 1e-6, for the gates
  { bool ex = false;   // (--f32: the float32 reference path; processSettings turns --exact into it and drops --fast)
    for (int i = 2; i < argc; ++i) ex |= !strcmp(argv[i], "--f32");
    FAST = !ex; }
  for (int i = 2; i < argc; ++i) {
    if (!strncmp(argv[i], "--weights=", 10)) weights = argv[i] + 10;   // af3-any-model's checkpoint, or a float32 export
    else if (!strncmp(argv[i], "--oracle=", 9)) oracle = argv[i] + 9;
    else if (!strcmp(argv[i], "--save-embeddings")) saveEmbeddings = true;
    else if (!strcmp(argv[i], "--save-distogram")) saveDistogram = true;
    else if (!strcmp(argv[i], "--embeddings-only")) saveEmbeddings = embeddingsOnly = true;
    else if (!strncmp(argv[i], "--out=", 6)) out = argv[i] + 6;
    else if (!strncmp(argv[i], "--recycles=", 11)) { if (!lf::intFlag("--recycles", argv[i] + 11, recycles, 0, 1024)) return 1; }
    else if (!strcmp(argv[i], "--use-dropout")) dropout.enabled = true;
    else if (!strncmp(argv[i], "--seed=", 7)) { if (!dropout.setSeed(argv[i] + 7)) return 1; }
    else if (!strcmp(argv[i], "--profile")) profile = true;
    else if (!strcmp(argv[i], "--f32")) {}   // (above)
    else if (!strncmp(argv[i], "--tolerance=", 12)) { if (!parseTolerance(argv[i] + 12, TOLERANCE)) return 1; }
    else if (!strncmp(argv[i], "--frames=", 9)) FRAMES_DIR = argv[i] + 9;
    else if (!strcmp(argv[i], "--raw-confidences")) RAW_CONFIDENCES = true;
    else if (!strcmp(argv[i], "--relax")) RELAX = true;
    else if (!strcmp(argv[i], "--wait-input")) waitInput = true;     // start up while the input is still being exported
    else if (!strcmp(argv[i], "--wait-input=0")) waitInput = waitForever = true;   // ...with no timeout (the standalone mode: its own featuriser)
    else if (!strcmp(argv[i], "--detach-output")) DETACH = true;
    else if (!strncmp(argv[i], "--warm=", 7)) warmShape = argv[i] + 7;   // L,N,E,T: warm up at those shapes meanwhile
    else if (!strncmp(argv[i], "--serve=", 8)) serveDir = argv[i] + 8;   // stay up, folding each job dropped there
    else { fprintf(stderr, "Error: unknown flag %s (--help lists every flag)\n", argv[i]); return 1; }
  }
  if (weights.empty()) { fprintf(stderr, "--weights=<dir> is required\n"); return 1; }
  if (!lf::isFloat32ExportOrExit(weights)) { bundleDir = weights; weights.clear(); }
  if (saveEmbeddings && ((embeddingsOnly && RELAX) || TOLERANCE > 0 || !serveDir.empty() || !FRAMES_DIR.empty() || !oracle.empty() || out == "/dev/null")) {
    fprintf(stderr, "embedding export requires one local job with fixed passes and an output prefix\n");
    return 1;
  }
  if (embeddingsOnly && (saveDistogram || RAW_CONFIDENCES)) {
    fprintf(stderr, "Error: --embeddings-only stops before the heads: no --save-distogram or --raw-confidences with it\n");
    return 1;
  }
  if (!FRAMES_DIR.empty() && !framesDirReady(FRAMES_DIR)) return 1;
  auto t0 = std::chrono::steady_clock::now();
  if (!weights.empty()) M.load(weights);
  else                    // af3-any-model's alphafold2/<model>.bin.zst: DeepMind's checkpoint as published
    M.loadBundle(bundleDir, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
      lf::weights::Shapes S; S.shape = shapes;
      return lf::weights::af2BlobWeightLines(S);
    });
  if (dropout.enabled && M.flag("meta/multimer")) {
    fprintf(stderr, "--use-dropout is supported only for AF2 monomers\n");
    return 1;
  }
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  // short of room (shortPair) as AF3 decides it from Ampere on: when 18x the f32 pair does not fit the room this process
  // had at its first ask, where a 64th of the card sent a fold to the f32 pair and its blocked forms from ~1,700 residues
  // with the RTX PRO 6000 two-thirds empty - there 2,000 / 2,500 residues at 508 + 5,120 rows 25.8 / 41.6 -> 24.7 / 39.8 s
  // (peak 25.8 -> 26.4 and 32.5 -> 33.8 GB); on the A100 1,500 / 1,800 26.70 / 39.95 -> 26.19 / 39.09 s, 2,000 level (18x
  // past its room either way). The ordinary paths' peak measured 13.7x the f32 pair (22.8 GB at 1,800 with 5,120 extra
  // rows). A T4 keeps the 64th: its unfused kernels hold more, unmeasured under this rule
  if (ccMajor() >= 8) SHORT_PAIR_TIMES = 18;
  // --fast (every fold the standalone and the worker run): the modules' large scratch shared between them (af3/src/
  // common.cuh, SHARED SCRATCH), proved by scribbled folds bit-identical to the unshared build - 2,000 residues, a
  // 1,000:1,000 multimer, a 1,462-residue monomer and a 1,762-residue multimer with templates, and the shorter arms.
  // Those runs cover the families present at the time. For a new one, confirm it takes a slot with LF_SCRIBBLE_LOG=1.
  // Compare LF_SCRATCH_PROOF=1 and 2 and the shipping build against mode 0 on its paths, cold and served (dev/af2.md).
  // A family live around another's turns never shares with it, each pair a fold that moved: the template stacks (tmpl.,
  // mtmpl.) around everything their blocks run, the heads around the structure module's, row and column attention and
  // the attention bias around the attention kernel's. (The MSA masks, written once at the embedding and read by every
  // block, are mask.* and not shared.) The reference path (no --fast) shares nothing: unproved
  if (FAST) {
    SHARED_FAMILIES = { "sm.", "ftri.", "emb.", "tri.", "head.", "fatt.", "opm.", "gcol.", "fopm.", "tmpl.", "tatt.", "row.", "att.",
                        "fbias.", "col.", "mtmpl.", "tr.", "trib.", "ftatt.", "trow.", "fcol.", "fa.", "ftr.", "frow.", "p16.", "gaf.",
                        "tg.", "attn." };
    for (const char* outer : { "tmpl.", "mtmpl." })
      for (const char* inner : { "tatt.", "p16.", "fatt.", "ftri.", "trib.", "fbias.", "ftatt.", "ftr.", "tg.", "attn." }) SHARED_NESTED.push_back({ outer, inner });
    for (auto& p : std::vector<std::pair<std::string, std::string>>{ { "head.", "sm." }, { "fcol.", "fatt." }, { "frow.", "fatt." },
                                                                       { "fbias.", "fatt." }, { "frow.", "fbias." }, { "ftatt.", "fatt." },
                                                                       { "tatt.", "ftatt." }, { "ftatt.", "fbias." },
                                                                       { "tg.", "ftri." }, { "tg.", "ftriab." }, { "tg.", "fatt." }, { "tg.", "fbias." },
                                                                       { "attn.", "fatt." }, { "attn.", "fbias." }, { "attn.", "ftatt." },
                                                                       { "attn.", "frow." }, { "attn.", "fcol." }, { "attn.", "tg." } })
      SHARED_NESTED.push_back(p);
#if LF_AF2_PAIRFUSE80
    if (!fp8Tensor() && af2pf80::onToutGin()) {
      SHARED_FAMILIES.push_back("ftriab.");
      for (const char* outer : { "tmpl.", "mtmpl." }) SHARED_NESTED.push_back({ outer, "ftriab." });
      SHARED_NESTED.push_back({ "ftri.", "ftriab." });
      SHARED_NESTED.push_back({ "ftri.", "fatt." });
      SHARED_NESTED.push_back({ "ftri.", "fbias." });
    }
#endif
  }
  CB(cublasSetMathMode(H, FAST ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));   // float32 means float32 unless --fast
  M.upload(0);
#if LF_TC5_AF2_OPM && defined(LF_FLASH90_LINKED)
  tc5af2opm::prepareModel();
#endif
#if LF_AF2_OPM_ADA && defined(LF_FLASH90_LINKED)
  af2opm89::prepareModel();
#endif
#if LF_AF2_FLASH80
  if (flash80::on()) (void)fl90::pvOvfDev();
#endif
#if LF_AF2_MSA_SM8X
  (void)msa8x::on();
  (void)msa8x::onF8();
#endif
#if LF_AF2_ATTN89
  af2W8h::prepareModel();
#endif
  if (!warmShape.empty()) {
    int wl = 0, wn = 1, we = 1, wt = 0;
    if (sscanf(warmShape.c_str(), "%d,%d,%d,%d", &wl, &wn, &we, &wt) < 1 || wl < 1) { fprintf(stderr, "--warm=L,N,E,T\n"); return 1; }
    std::string dir = writeWarmInput(wl, std::max(wn, 1), std::max(we, 1), wt);
    int seg = (int)M.segs.size();
    M.load(dir);
    foldInput("", "", 0, false, true, t0);
    CK(cudaStreamSynchronize(STREAM));
    forgetEntries(M.unload(seg));
    std::string rm = "rm -rf '" + dir + "'"; if (system(rm.c_str())) {}
  }
  if (!serveDir.empty()) {
    // (the input argument is unused: each job names its own) - the job's flags, a fold's own settings as a cold fold
    // takes them: --out, --recycles, --tolerance, --use-dropout, --seed, --frames, --raw-confidences, --relax, --save-distogram, and the precision where it is the
    // server's. 🔴 ANY OTHER FLAG IS REFUSED BY NAME: this loop had no else, and a flag it did not know folded as
    // though it were not there
    const double tolerance0 = TOLERANCE; const bool raw0 = RAW_CONFIDENCES, relax0 = RELAX, distogram0 = saveDistogram;
    serveJobs(serveDir, "af2", [&](const std::string& input, const std::vector<std::string>& flags) {
      DropoutOptions jobDropout{dropout.enabled};
      std::string jobOut = "fold.pdb"; int jobRecycles = recycles; TOLERANCE = tolerance0; RAW_CONFIDENCES = raw0; RELAX = relax0; saveDistogram = distogram0; FRAMES_DIR.clear();
      for (auto& f : flags) {
        if (!f.compare(0, 6, "--out=")) jobOut = f.substr(6);
        else if (!f.compare(0, 11, "--recycles=")) { if (!lf::intFlag("--recycles", f.c_str() + 11, jobRecycles, 0, 1024)) return 1; }
        else if (!f.compare(0, 12, "--tolerance=")) { if (!parseTolerance(f.c_str() + 12, TOLERANCE)) return 1; }
        else if (!f.compare(0, 9, "--frames=")) FRAMES_DIR = f.substr(9);
        else if (f == "--use-dropout") jobDropout.enabled = true;
        else if (!f.compare(0, 7, "--seed=")) { if (!jobDropout.setSeed(f.c_str() + 7)) return 1; }
        else if (f == "--raw-confidences") RAW_CONFIDENCES = true;
        else if (f == "--relax") RELAX = true;
        else if (f == "--save-distogram") saveDistogram = true;
        else if (int p = jobPrecisionFlag(f, !FAST)) { if (p < 0) return 1; }   // (--f32 as the server's; common.cuh)
        else {
          fprintf(stderr, "%s: not a flag a served fold takes - a job sets the fold's own settings (--out, --recycles, "
                          "--tolerance, --use-dropout, --seed, --frames, --raw-confidences, --relax, --save-distogram); the rest are the server's, given when it starts\n", f.c_str());
          return 1;
        }
      }
      // A server seed is a default for stochastic jobs. A seed on the job itself still requires dropout.
      if (jobDropout.enabled && jobDropout.seed < 0) jobDropout.seed = dropout.seed;
      if (!FRAMES_DIR.empty() && !framesDirReady(FRAMES_DIR)) return 1;
      int seg = (int)M.segs.size();
      int code = 1;
      try {
        { std::string err; if (!M.tryLoad(input, err)) lfFailJob(err); }   // (a job's input it cannot read: the job ends and the server stays up - #196 wired writeCif, not this load)
        loadChainNames(input);   // (the job's chain ids, which the output files name chains by: structure.h)
        code = foldInput("", jobOut, jobRecycles, false, false, std::chrono::steady_clock::now(), jobDropout);
      } catch (const JobFailure& e) { fprintf(stderr, "%s\n", e.what()); code = e.code; }
      catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); code = 1; }
      CK(cudaStreamSynchronize(STREAM));
      if (code) {
        // Clear any pending device overflow before resetJobPvHacc forgets it.
        (void)fl90::pvOverflowed();
        fl90::resetJobPvHacc();
        fl90::PV_HACC_HOLD = false;
#if LF_AF2_MULTI_VSMOOTH
        fl90::VSMOOTH_MODEL_ON = false;
        fl90::V_CORR = nullptr;
#endif
        PAIR16 = AF2_P16 = MSA16 = false;
        fl90::GATE_OUT = {};
#if defined(LF_AF2_SP_ON) && LF_AF2_SP_ON
        fl90::AF2_SP_FN = nullptr;
        fl90::AF2_SP_CTX = nullptr;
        seer::af2SoftMask = seer::af2SoftTicket = nullptr;
        af2sp::clearFoldState();
#endif
        tout90::FUSE_GIN = {};
        gout90::FUSE_GIN = {};
        gout90::FUSE_TRANS = {};
#if LF_AF2_TOUT_TIN || LF_AF2_TOUT_TIN8
        tout90::FUSE_TIN16 = {};
#endif
#if LF_AF2_TOUT_TIN8_E8
        tout90::FUSE_TIN8 = {};
#endif
#if LF_AF2_TOUT_TIN8_E8 || LF_AF2_TIN_PROD8
        af2_prod8::STATE.end();
#endif
#if LF_AF2_PAIRFUSE80
        af2pf80::FUSE_TIN = {};
        af2pf80::FUSE_GIN = {};
        af2pf80::FUSE_GOUT_GIN = {};
        af2pf80::FUSE_TRANS = {};
#endif
#if LF_AF2_PAIR_ADA && defined(LF_FLASH90_LINKED)
        af2_pair_ada::FUSE_TIN = {};
        af2_pair_ada::FUSE_TRANS = {};
#endif
#if LF_AF2_GOUT_PAIRTR_SM12 && LF_AF2_GRID12 && LF_GATE_OUT_SM12 && LF_AF2_PAIRTR12
        af2gouttr12::FUSE_TRANS = {};
#endif
#if LF_AF2_GRID12 && LF_GATE_OUT_SM12
        go12::GATE_OUT12 = go12::GateOut12{};
        af2grid12::STATE = af2grid12::GateState{};
#endif
#if defined(LF_AF2_SP80) && LF_AF2_SP80
        af2sp80::foldReset();
#endif
#if LF_AF2_MSA16_SP_ON
        if (lfOutsideCapture(STREAM)) {
          (void)releaseAf2Msa16SpBuf(true);
        } else if (!af2msa16sp::state().ownsWideBuf) {
          af2msa16sp::foldReset();
        }
#endif
#if LF_AF2_MSA8_SP_ON
        if (lfOutsideCapture(STREAM)) {
          (void)releaseAf2Msa8SpBuf(true);
        } else if (!af2msa8sp::state().ownsWideBuf) {
          af2msa8sp::foldReset();
        }
#endif
        releaseScratch();
      }
      forgetEntries(M.unload(seg));
      return code;
    }, lf::standalone::OWN_QUEUE == serveDir);
    if (IN_MULTI) return 0;
    finish(0);
  }
  if (waitInput) {          // the exporter writes model.idx last, by a rename
    std::string idx = std::string(argv[1]) + "/model.idx", failed = std::string(argv[1]) + "/model.failed";
    for (int k = 0;; ++k) {
      const bool ended = waitForever && lf::standalone::inputMade();     // (asked first: standalone_api.h)
      if (access(idx.c_str(), R_OK) == 0) break;
      if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "af2: the input's export failed\n"); return 1; }
      if (ended) { fprintf(stderr, "af2: the input %s was removed before it was read\n", idx.c_str()); return 1; }
      if (k > 600000 && !waitForever) { fprintf(stderr, "no %s after ten minutes\n", idx.c_str()); return 1; }
      usleep(1000);
    }
  }
  M.load(argv[1]); loadChainNames(argv[1]);   // (the job's chain ids, which the output files name chains by: structure.h)
  if (!oracle.empty()) M.load(oracle);
  int rc = foldInput(oracle, out, recycles, profile, false, t0, dropout);
  if (DETACH && rc == 0) { printf("af2: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  return rc;
}

// `af2 --job=<job.json> --out=<pdb>` (any first argument that is a flag): the whole protocol in this one process -
// the weights fetched, the input featurised in-process while the device starts, the fold (cpp/featurise/standalone.h);
// `af2 <featurised dir> ...` and `af2 - --serve=<dir>` as before
// --multi <args> :: <args> :: ...: each group foldMain on a thread of its own, one process - its globals are thread_local,
// its stream cudaStreamPerThread, so the groups' kernels share the device as one context's streams (several models'
// servers whose short folds fill the card together, with no MPS)
static int multiMain(int argc, char** argv) {
  std::vector<std::vector<std::string>> groups(1);
  for (int i = 2; i < argc; ++i) { if (!strcmp(argv[i], "::")) groups.emplace_back(); else groups.back().push_back(argv[i]); }
  // CUPTI records every lane in the process, even if only one asked to be profiled.
  if (groups.size() > 1)
    for (const auto& group : groups)
      if (std::find(group.begin(), group.end(), "--profile") != group.end()) {
        fprintf(stderr, "af2: --profile needs a single lane, run it separately from --multi\n");
        return 1;
      }
  std::vector<std::thread> threads; std::vector<int> codes(groups.size(), 0);
  for (size_t g = 0; g < groups.size(); ++g)
    threads.emplace_back([&, g] {
      IN_MULTI = true; lfio::perThread = true;
      std::vector<char*> a{ argv[0] };
      for (auto& s : groups[g]) a.push_back(const_cast<char*>(s.c_str()));
      codes[g] = foldMain((int)a.size(), a.data());
      // (a lane that fails - before it serves, or out of its server - ends the process: its serve directory would
      // otherwise go unanswered while the others keep the process up, and a client wait on it for ever)
      if (codes[g]) { fprintf(stderr, "af2 --multi: lane %zu exited %d - ending every lane\n", g + 1, codes[g]); lfExit(codes[g]); }
    });
  for (auto& t : threads) t.join();
  for (int c : codes) if (c) finish(c);
  finish(0);
}
#if LF_KSHARD == 0
int main(int argc, char** argv) {
#ifdef AF2_DROPOUT_TEST
  if (argc == 2 && !strcmp(argv[1], "--test-dropout")) return af2drop::unitTest();
#endif
  lf::standalone::AF2_DROPOUT = true;
  processSettings(argc, argv, true, true);      // (the process's own flags, out of argv: common.cuh)
  if (argc > 1 && !strcmp(argv[1], "--multi")) return multiMain(argc, argv);
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) return lf::standalone::main("af2", argc, argv, foldMain);
  return foldMain(argc, argv);
}
#endif
#endif  // parts without explicit lists and the owners above
#endif  // (the device pass of the driver)
