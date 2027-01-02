#pragma once
#include <charconv>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

// 1: a fold's host work (its samples' scores and files) runs on threads that are started once and sleep between folds,
// and a confidences file's known half is written while its sample's head still runs (sampler.cuh). 0: a thread a task.
// The files are the same bytes either way. From opus-55-opt-h100 (its host tail; the overlap SanggeunParrk's #316).
#ifndef LF_HOST_TAIL
#define LF_HOST_TAIL 1
#endif

// 1: rows are written eight (AVX-512F) or four (AVX2) values at a time where the machine has them, asked at run time. 0: one
// at a time. The text is the same bytes either way.
#ifndef LF_MATRIXJSON_SIMD
#define LF_MATRIXJSON_SIMD 1
#endif

#if LF_MATRIXJSON_SIMD && defined(__x86_64__) && !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13 && !defined(_AMXTILEINTRIN_H_INCLUDED)
#define _AMXTILEINTRIN_H_INCLUDED 1  // nvcc 12.x does not know GCC 13+ AMX builtins; nothing here uses AMX
#endif
#include <immintrin.h>
#define LF_MATRIXJSON_X86 1
#else
#define LF_MATRIXJSON_X86 0
#endif

#if LF_MATRIXJSON_X86 && ((defined(__clang__) && __clang_major__ >= 10) || (!defined(__clang__) && __GNUC__ >= 9))
#define LF_MATRIXJSON_X86_AVX512 1
#else
#define LF_MATRIXJSON_X86_AVX512 0
#endif

// (attributes stay behind macros: dev/host_cut.py keeps a function whole when its head spells one out. optimize comes before
// target: after it, GCC 13 at -O1 forgets the target and refuses the intrinsics. No noinline: a compiler does not inline a
// function into one without its target anyway, and GCC warns of it on the inline declarations host_cut.py leaves)
#if defined(__GNUC__) && !defined(__clang__)
#define LF_MATRIXJSON_O3 __attribute__((optimize("O3")))
#define LF_MATRIXJSON_AVX2_ATTR __attribute__((optimize("O3"), target("avx2")))
#define LF_MATRIXJSON_AVX512_ATTR __attribute__((optimize("O3"), target("avx512f")))
#elif defined(__clang__)
#define LF_MATRIXJSON_O3
#define LF_MATRIXJSON_AVX2_ATTR __attribute__((target("avx2")))
#define LF_MATRIXJSON_AVX512_ATTR __attribute__((target("avx512f")))
#else
#define LF_MATRIXJSON_O3
#define LF_MATRIXJSON_AVX2_ATTR
#define LF_MATRIXJSON_AVX512_ATTR
#endif

// The confidence files use fixed two-place decimals. Store the separator
// with each field so every common value needs one seven-byte copy.
namespace matrixjson {
struct Fields {
  char text[10000][8]{};
  Fields() {
    for (int i = 0; i < 10000; ++i) {
      auto p = text[i];
      p[0] = '0' + i / 1000; p[1] = '0' + i / 100 % 10; p[2] = '.';
      p[3] = '0' + i / 10 % 10; p[4] = '0' + i % 10; p[5] = ','; p[6] = ' ';
    }
  }
};

inline const Fields& fieldsTable() {
  static const Fields fields;
  return fields;
}

LF_MATRIXJSON_O3
inline char* appendField(char* out, float v, const Fields& fields) {
  if (v >= 0 && v < 99.99f && !std::signbit(v)) {
    // Scaling binary32 by 100 is exact in binary64. Round half to
    // even as in to_chars, including exactly representable ties.
    double x = (double)v * 100;
    unsigned q = (unsigned)(x + 0.5);
    q -= (q - x == 0.5) & (q & 1);
    unsigned skip = q < 1000;
    std::memcpy(out, fields.text[q] + skip, 7);
    return out + 7 - skip;
  }
  if (!std::isfinite(v)) {
    std::memcpy(out, "null, ", 6);
    return out + 6;
  }
  out = std::to_chars(out, out + 64, v, std::chars_format::fixed, 2).ptr;
  *out++ = ','; *out++ = ' ';
  return out;
}

namespace detail {

// Fields with its text moved to the front of the word: "d.dd, " (6 bytes) below 1000, "dd.dd, " (7) from there, zeros after.
// One eight-byte copy a value, from an offset that does not depend on it.
struct FastFields {
  alignas(64) uint64_t word[10000]{};
  FastFields() noexcept {
    for (unsigned i = 0; i < 10000u; ++i) {
      char text[8] = {};
      char* p = text;
      if (i >= 1000u) *p++ = (char)('0' + i / 1000u);
      *p++ = (char)('0' + i / 100u % 10u);
      *p++ = '.';
      *p++ = (char)('0' + i / 10u % 10u);
      *p++ = (char)('0' + i % 10u);
      *p++ = ',';
      *p++ = ' ';
      std::memcpy(&word[i], text, 8);
    }
  }
};

inline const FastFields& fastFieldsTable() noexcept {
  static const FastFields fields;
  return fields;
}

enum class SimdLevel : int { Scalar = 0, Avx2 = 1, Avx512 = 2 };

inline SimdLevel detectSimdLevel() noexcept {
#if LF_MATRIXJSON_X86_AVX512
  if (__builtin_cpu_supports("avx512f")) return SimdLevel::Avx512;
#endif
#if LF_MATRIXJSON_X86
  if (__builtin_cpu_supports("avx2")) return SimdLevel::Avx2;
#endif
  return SimdLevel::Scalar;
}

inline SimdLevel activeSimdLevel() noexcept {
  static const SimdLevel level = detectSimdLevel();
  return level;
}

// The row writers below share their rules. A value takes the table when its bits are below 99.99f's as an integer (so it is
// not negative, -0, infinite or NaN), else appendField. The buffer is flushed only BEFORE a value or a group is written -
// so the last ", " is always still in it to be dropped - and with room for the longest text that may follow: 66 bytes a
// value. That holds for the values left after the last group too: a group of long values may end near the buffer's end.
LF_MATRIXJSON_O3
inline void appendRowSpanScalar(std::string& json, const float* row, int n) {
  if (n <= 0) return;
  const FastFields& ff = fastFieldsTable();
  const Fields& fields = fieldsTable();
  char buf[8192];
  char* out = buf;
  for (int k = 0; k < n; ++k) {
    if (out - buf > (int)sizeof(buf) - 72) { json.append(buf, out); out = buf; }
    const float v = row[k];
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    if (__builtin_expect(bits < 0x42c7fae1u, 1)) {
      const double x = (double)v * 100.0;      // (exact, and rounded half to even: appendField)
      uint32_t q = (uint32_t)(x + 0.5);
      q -= (uint32_t)(q - x == 0.5) & (q & 1u);
      std::memcpy(out, &ff.word[q], 8);
      out += 7u - (uint32_t)(q < 1000u);
    } else {
      out = appendField(out, v, fields);
    }
  }
  json.append(buf, out - 2);
}

#if LF_MATRIXJSON_X86
LF_MATRIXJSON_AVX2_ATTR
inline void appendRowSpanAvx2(std::string& json, const float* row, int n) {
  if (n <= 0) return;
  const FastFields& ff = fastFieldsTable();
  const Fields& fields = fieldsTable();
  const __m128i vNeg1 = _mm_set1_epi32(-1);
  const __m128i vLim = _mm_set1_epi32(0x42c7fae1);      // 99.99f
  const __m256d v100 = _mm256_set1_pd(100.0);
  char buf[8192];
  char* out = buf;
  int k = 0;
  for (; k + 4 <= n; k += 4) {
    if (out - buf > (int)sizeof(buf) - 280) { json.append(buf, out); out = buf; }
    const __m128i vs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + k));
    const __m128i ok = _mm_and_si128(_mm_cmpgt_epi32(vs, vNeg1), _mm_cmpgt_epi32(vLim, vs));
    if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(ok)) == 0xF, 1)) {
      const __m256d xd = _mm256_mul_pd(_mm256_cvtps_pd(_mm_castsi128_ps(vs)), v100);
      const __m128i qi = _mm256_cvtpd_epi32(_mm256_round_pd(xd, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      alignas(16) uint32_t qs[4];
      _mm_store_si128(reinterpret_cast<__m128i*>(qs), qi);
      for (int m = 0; m < 4; ++m) {
        const uint32_t q = qs[m];
        std::memcpy(out, &ff.word[q], 8);
        out += 7u - (uint32_t)(q < 1000u);
      }
    } else {
      for (int m = 0; m < 4; ++m) out = appendField(out, row[k + m], fields);
    }
  }
  for (; k < n; ++k) {
    if (out - buf > (int)sizeof(buf) - 72) { json.append(buf, out); out = buf; }
    out = appendField(out, row[k], fields);
  }
  json.append(buf, out - 2);
}
#endif

#if LF_MATRIXJSON_X86_AVX512
LF_MATRIXJSON_AVX512_ATTR
inline void appendRowSpanAvx512(std::string& json, const float* row, int n) {
  if (n <= 0) return;
  const FastFields& ff = fastFieldsTable();
  const Fields& fields = fieldsTable();
  const __m256i vNeg1 = _mm256_set1_epi32(-1);
  const __m256i vLim = _mm256_set1_epi32(0x42c7fae1);      // 99.99f
  const __m512d v100 = _mm512_set1_pd(100.0);
  char buf[8192];
  char* out = buf;
  int k = 0;
  for (; k + 8 <= n; k += 8) {
    if (out - buf > (int)sizeof(buf) - 544) { json.append(buf, out); out = buf; }
    const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
    const __m256i ok = _mm256_and_si256(_mm256_cmpgt_epi32(vs, vNeg1), _mm256_cmpgt_epi32(vLim, vs));
    if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(ok)) == 0xFF, 1)) {
      const __m512d xd = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_castsi256_ps(vs)), v100);
      const __m256i qi = _mm512_cvtpd_epi32(_mm512_roundscale_pd(xd, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      alignas(32) uint32_t qs[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(qs), qi);
      for (int m = 0; m < 8; ++m) {
        const uint32_t q = qs[m];
        std::memcpy(out, &ff.word[q], 8);
        out += 7u - (uint32_t)(q < 1000u);
      }
    } else {
      for (int m = 0; m < 8; ++m) out = appendField(out, row[k + m], fields);
    }
  }
  for (; k < n; ++k) {
    if (out - buf > (int)sizeof(buf) - 72) { json.append(buf, out); out = buf; }
    out = appendField(out, row[k], fields);
  }
  json.append(buf, out - 2);
}
#endif

// (a level the machine does not have is brought down to the one it has)
inline void appendRowWithLevel(std::string& json, const float* row, int n, SimdLevel req) {
  const SimdLevel level = std::min(req, activeSimdLevel());
#if LF_MATRIXJSON_X86_AVX512
  if (level == SimdLevel::Avx512) { appendRowSpanAvx512(json, row, n); return; }
#endif
#if LF_MATRIXJSON_X86
  if (level == SimdLevel::Avx2) { appendRowSpanAvx2(json, row, n); return; }
#endif
  (void)level;
  appendRowSpanScalar(json, row, n);
}

inline void appendRowsWithLevel(std::string& json, const float* values, int n, int i0, int i1, SimdLevel req) {
  for (int i = i0; i < i1; ++i) {
    json += i ? ",\n  [" : "[";
    if (n > 0) appendRowWithLevel(json, values + (size_t)i * n, n, req);
    json += ']';
  }
}

}  // namespace detail

// one row's values, ", "-separated (no brackets)
inline void appendRow(std::string& json, const float* row, int n) {
  detail::appendRowWithLevel(json, row, n, detail::activeSimdLevel());
}
inline void appendRows(std::string& json, const float* values, int n, int i0, int i1) {
  detail::appendRowsWithLevel(json, values, n, i0, i1, detail::activeSimdLevel());
}
inline void append(std::string& json, const std::vector<float>& values, int n) {
  json += '[';
  appendRows(json, values.data(), n, 0, n);
  json += ']';
}
// append's text in pieces, to be written in order: the rows rendered by ranges on several threads (the last sample's
// confidence file is on the fold's clock, and 1,400 tokens' PAE is ~2M numbers). Each row is rendered exactly as append
// renders it, so the pieces together are the same bytes
// (how many threads a host loop over `work` items is cut across: one a `grain`, at most 8 and half the machine's.
// AF3_HOST_PAR=0: one)
inline int hostThreads(size_t work, size_t grain) {
  if (grain == 0) return 1;
  static const bool on = true;
  static const size_t cap = (size_t)std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2));
  return on ? (int)std::max<size_t>(1, std::min(cap, work / grain)) : 1;
}
// A thread's start is ~100 us in this process, and a fold's last host work - on its clock - started ten to forty of them.
// These are woken instead. A task is queued only when a sleeping worker is left for it; else a new worker starts with it, and
// past CAP the caller runs it itself - so a task that waits for another never waits for a worker. Host work only: no launch,
// no scratch<>() (a task may wait for an event)
struct HostPool {
  std::mutex m;
  std::condition_variable cv;
  std::deque<std::function<void()>> q;
  int idle = 0, threads = 0;
  static constexpr int CAP = 64;
  void loop() {
    std::unique_lock<std::mutex> lk(m);
    for (;;) {
      ++idle;
      cv.wait(lk, [&] { return !q.empty(); });
      --idle;
      std::function<void()> f = std::move(q.front());
      q.pop_front();
      lk.unlock();
      f();
      f = nullptr;
      lk.lock();
    }
  }
  // true: a worker has f. false: none is free and no more may start - the caller runs it
  bool give(const std::function<void()>& f) {
    std::unique_lock<std::mutex> lk(m);
    if (idle > (int)q.size()) { q.push_back(f); lk.unlock(); cv.notify_one(); return true; }
    if (threads >= CAP) return false;
    ++threads;
    lk.unlock();
    try { std::thread([this, g = std::function<void()>(f)]() mutable { g(); g = nullptr; loop(); }).detach(); }
    catch (...) { std::lock_guard<std::mutex> g(m); --threads; return false; }
    return true;
  }
};
// (never destroyed: its workers sleep on it. One a PROCESS: a fork()ed child - multigpu.cuh's ranks - has a copy of the
// parent's pool and none of its threads; it starts its own on first use and never touches the copy, whose mutex may have
// been held at the fork)
inline HostPool& hostPool() {
  struct Owned { HostPool pool; long pid = 0; };
  static std::atomic<Owned*> cur{nullptr};
  const long me = (long)getpid();
  Owned* o = cur.load(std::memory_order_acquire);
  for (;;) {
    if (o && o->pid == me) return o->pool;
    Owned* fresh = new Owned;
    fresh->pid = me;
    if (cur.compare_exchange_strong(o, fresh, std::memory_order_acq_rel)) return fresh->pool;
    delete fresh;        // (another thread of this process was first: o is its pool now)
  }
}
// a pool task's future that waits for it when it goes, as std::async's does: a scope left by an exception still waits for the
// tasks that read its locals (declare it after them; .share() gives that up)
template <class R>
struct Task : std::future<R> {
  Task() = default;
  Task(std::future<R>&& f) noexcept : std::future<R>(std::move(f)) {}
  Task(Task&&) = default;
  Task& operator=(Task&& o) { if (this != &o) { join(); std::future<R>::operator=(std::move(o)); } return *this; }
  ~Task() { join(); }
  void join() { if (this->valid()) this->wait(); }
};
// std::async(std::launch::async, f) on a worker
template <class F>
inline auto spawn(F&& f) -> Task<decltype(f())> {
#if LF_HOST_TAIL
  using R = decltype(f());
  auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
  std::function<void()> run = [task] { (*task)(); };      // (what f throws is kept for get(). Made BEFORE done, which would
  Task<R> done(task->get_future());                       //  wait for ever if making it threw)
  bool given = false;
  try { given = hostPool().give(run); } catch (...) {}
  if (!given) run();
  return done;
#else
  return std::async(std::launch::async, std::forward<F>(f));
#endif
}
// fn(k, i0, i1) over [0, n) cut into `parts` ranges, all done when this returns: taken one at a time by the caller and up to
// parts - 1 workers, whoever is first. What a range throws is rethrown here, after every range taken has ended
template <class Fn>
inline void forRanges(int n, int parts, Fn&& fn) {
  parts = std::max(1, std::min(parts, std::max(n, 1)));
#if LF_HOST_TAIL
  if (parts == 1) { fn(0, 0, n); return; }
  struct Job { std::atomic<int> next{0}, left{0}; std::mutex m; std::condition_variable cv; std::exception_ptr err; };
  auto job = std::make_shared<Job>();
  job->left.store(parts);
  auto* fp = &fn;
  std::function<void()> work = [job, fp, n, parts] {
    for (;;) {
      const int k = job->next.fetch_add(1);
      if (k >= parts) return;
      try { (*fp)(k, (int)((long long)n * k / parts), (int)((long long)n * (k + 1) / parts)); }
      catch (...) { std::lock_guard<std::mutex> g(job->m); if (!job->err) job->err = std::current_exception(); }
      if (job->left.fetch_sub(1) == 1) { std::lock_guard<std::mutex> g(job->m); job->cv.notify_all(); }
    }
  };
  try { for (int k = 1; k < parts; ++k) if (!hostPool().give(work)) break; } catch (...) {}   // (no worker: the caller takes the ranges)
  work();
  { std::unique_lock<std::mutex> lk(job->m); job->cv.wait(lk, [&] { return job->left.load() == 0; }); }
  if (job->err) std::rethrow_exception(job->err);
#else
  std::mutex m;
  std::exception_ptr err;
  auto run = [&](int k) {
    try { fn(k, (int)((long long)n * k / parts), (int)((long long)n * (k + 1) / parts)); }
    catch (...) { std::lock_guard<std::mutex> g(m); if (!err) err = std::current_exception(); }
  };
  {
    // Join before reading err, also if starting a later thread fails.
    struct Joined {
      std::vector<std::thread> th;
      ~Joined() { for (auto& t : th) t.join(); }
    } workers;
    workers.th.reserve(parts - 1);
    for (int k = 1; k < parts; ++k) workers.th.emplace_back(run, k);
    run(0);
  }
  if (err) std::rethrow_exception(err);
#endif
}
inline std::vector<std::string> renderParts(const float* values, int n, int parts) {
  if (n <= 0) return {"[]"};
  parts = std::max(1, std::min(parts, std::max(n, 1)));
  std::vector<std::string> piece(parts);
  forRanges(n, parts, [&](int k, int i0, int i1) {
    // Row brackets replace the final ", ". Allow four bytes per row separator and two outer brackets.
    piece[k].reserve((size_t)(i1 - i0) * ((size_t)n * 7 + 4) + 2);
    if (k == 0) piece[k] += '[';
    appendRows(piece[k], values, n, i0, i1);
    if (k == parts - 1) piece[k] += ']';
  });
  return piece;
}
}  // namespace matrixjson
