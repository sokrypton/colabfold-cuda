// The summary confidences' host arithmetic (sampler_io.cuh): the per-chain reductions over the n x n matrices and the
// JSON text, over plain arrays - nothing here knows a model, a bundle or a device. Every number and every byte is the
// scalar loops' it replaces (af3/test_sampler_io_perf_parity.cpp holds them, in four rounding modes).
#pragma once

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "matrixjson.cuh"
#include "../../cpp/featurise/ptm.h"

// 0: sampler_io.cuh's own scalar loops, and the kernels here without AVX2
#ifndef LF_AF3_SAMPLER_IO_FAST
#define LF_AF3_SAMPLER_IO_FAST 1
#endif

// (the guard is on __CUDA_ARCH__, not __CUDACC__: nvcc's host pass is the build that runs)
#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13 && !defined(_AMXTILEINTRIN_H_INCLUDED)
#define _AMXTILEINTRIN_H_INCLUDED 1  // nvcc 12.x does not know GCC 13+ AMX builtins; nothing here uses AMX
#endif
#include <immintrin.h>
#define LF_SAMPLER_IO_X86_SIMD LF_AF3_SAMPLER_IO_FAST
#else
#define LF_SAMPLER_IO_X86_SIMD 0
#endif

// (macros, never spelled out in a head: dev/host_cut.py leaves a function whole whose head says __attribute__)
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDA_ARCH__)
#define LF_SAMPLER_IO_O3 __attribute__((optimize("O3")))
#define LF_SAMPLER_IO_AVX2_ATTR __attribute__((optimize("O3"), target("avx2"), noinline))
#elif defined(__clang__) && !defined(__CUDA_ARCH__)
#define LF_SAMPLER_IO_O3
#define LF_SAMPLER_IO_AVX2_ATTR __attribute__((target("avx2"), noinline))
#else
#define LF_SAMPLER_IO_O3
#define LF_SAMPLER_IO_AVX2_ATTR
#endif

namespace sampler_io_host {

enum class SimdLevel { Scalar = 0, Avx2 = 1 };

inline SimdLevel activeSimdLevel() noexcept {
#if LF_SAMPLER_IO_X86_SIMD
  static const SimdLevel level = __builtin_cpu_supports("avx2") ? SimdLevel::Avx2 : SimdLevel::Scalar;
  return level;
#else
  return SimdLevel::Scalar;
#endif
}
// what was asked for, as far as this machine has it
inline SimdLevel clampSimdLevel(SimdLevel req) noexcept {
  return req == SimdLevel::Avx2 ? activeSimdLevel() : SimdLevel::Scalar;
}
// how many ranges n rows are cut into: what was asked for, or else `own`, as forRanges cuts them
inline int partsFor(int n, int partsOverride, int own) {
  return std::max(1, std::min(partsOverride > 0 ? partsOverride : own, std::max(n, 1)));
}
// a thread for every million pairs: below that, waking a worker costs more than it takes off these kernels (1,024 tokens'
// contacts on a Ryzen 9 3900X: 0.13 ms on one thread, 0.32 ms on four)
inline int pairThreads(int n) {
  return matrixjson::hostThreads((size_t)n * n, (size_t)1 << 20);
}
// a part's [nc][nc] floats, and a cache line or more between two parts'
inline size_t paddedStride(int nc) {
  return ((size_t)nc * nc + 15) / 16 * 16 + 16;
}

// a run of tokens of one chain; mono: their residue indices never fall
struct Span { int chain, beg, end; bool mono; };
inline std::vector<Span> buildSpans(const int* of, int n, int nc, const int* res) {
  std::vector<Span> spans;
  for (int j = 0; j < n;) {
    const int c = of[j];
    int end = j + 1;
    bool mono = res != nullptr;
    for (; end < n && of[end] == c; ++end) mono = mono && res[end - 1] <= res[end];
    if (c >= 0 && c < nc) spans.push_back({c, j, end, mono});
    j = end;
  }
  return spans;
}

// each token's index among chainIds - std::find's, so the first of equals, and chainIds.size() where it is absent
inline std::vector<int> mapAsymToChain(const int* asym, int n, const std::vector<int>& chainIds) {
  const int nc = (int)chainIds.size();
  std::vector<int> at((size_t)std::max(n, 0), nc);
  if (n <= 0 || nc == 0) return at;
  const auto ends = std::minmax_element(chainIds.begin(), chainIds.end());
  const int64_t lo = *ends.first, range = (int64_t)*ends.second - lo + 1;
  const bool dense = range <= (int64_t)nc * 4 + 1024;
  std::vector<int> table;
  std::unordered_map<int, int> sparse;
  if (dense) {
    table.assign((size_t)range, nc);
    for (int c = nc - 1; c >= 0; --c) table[(size_t)(chainIds[c] - lo)] = c;
  } else {
    for (int c = 0; c < nc; ++c) sparse.emplace(chainIds[c], c);
  }
  for (int i = 0; i < n; ++i) {
    if (i > 0 && asym[i] == asym[i - 1]) { at[i] = at[i - 1]; continue; }
    if (dense) {
      const int64_t q = (int64_t)asym[i] - lo;
      if (q >= 0 && q < range) at[i] = table[(size_t)q];
    } else {
      const auto it = sparse.find(asym[i]);
      if (it != sparse.end()) at[i] = it->second;
    }
  }
  return at;
}

// The span reductions. acc is never NaN and a NaN in p never replaces it; of equal values the first one seen stays, which
// only a zero's sign can tell.
LF_SAMPLER_IO_O3 inline float minSpanScalar(const float* p, int len, float acc) noexcept {
  for (int j = 0; j < len; ++j) acc = p[j] < acc ? p[j] : acc;
  return acc;
}
LF_SAMPLER_IO_O3 inline float maxSpanScalar(const float* p, int len, float acc) noexcept {
  for (int j = 0; j < len; ++j) acc = p[j] > acc ? p[j] : acc;
  return acc;
}

#if LF_SAMPLER_IO_X86_SIMD
// (the pragma beside the attribute: in a build below -O2, nvcc's among them, GCC refuses the intrinsics in a function
// that has the target from its attribute alone and an optimize level of its own)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2")
#endif
// (min_ps and max_ps return their SECOND operand for a NaN and for a tie: the row's value is the first)
LF_SAMPLER_IO_AVX2_ATTR inline float minSpanAvx2(const float* p, int len, float acc) noexcept {
  __m256 a0 = _mm256_set1_ps(acc);
  int j = 0;
  if (len >= 32) {
    __m256 a1 = a0, a2 = a0, a3 = a0;
    for (; j + 32 <= len; j += 32) {
      a0 = _mm256_min_ps(_mm256_loadu_ps(p + j), a0);
      a1 = _mm256_min_ps(_mm256_loadu_ps(p + j + 8), a1);
      a2 = _mm256_min_ps(_mm256_loadu_ps(p + j + 16), a2);
      a3 = _mm256_min_ps(_mm256_loadu_ps(p + j + 24), a3);
    }
    a0 = _mm256_min_ps(_mm256_min_ps(a0, a1), _mm256_min_ps(a2, a3));
  }
  for (; j + 8 <= len; j += 8) a0 = _mm256_min_ps(_mm256_loadu_ps(p + j), a0);
  __m128 h = _mm_min_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
  h = _mm_min_ps(h, _mm_movehl_ps(h, h));
  h = _mm_min_ss(h, _mm_shuffle_ps(h, h, 1));
  float m = _mm_cvtss_f32(h);
  for (; j < len; ++j) m = p[j] < m ? p[j] : m;
  if (m != 0.0f) return m;
  return acc == 0.0f ? acc : minSpanScalar(p, len, acc);     // (which zero came first)
}
LF_SAMPLER_IO_AVX2_ATTR inline float maxSpanAvx2(const float* p, int len, float acc) noexcept {
  __m256 a0 = _mm256_set1_ps(acc);
  int j = 0;
  if (len >= 32) {
    __m256 a1 = a0, a2 = a0, a3 = a0;
    for (; j + 32 <= len; j += 32) {
      a0 = _mm256_max_ps(_mm256_loadu_ps(p + j), a0);
      a1 = _mm256_max_ps(_mm256_loadu_ps(p + j + 8), a1);
      a2 = _mm256_max_ps(_mm256_loadu_ps(p + j + 16), a2);
      a3 = _mm256_max_ps(_mm256_loadu_ps(p + j + 24), a3);
    }
    a0 = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
  }
  for (; j + 8 <= len; j += 8) a0 = _mm256_max_ps(_mm256_loadu_ps(p + j), a0);
  __m128 h = _mm_max_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
  h = _mm_max_ps(h, _mm_movehl_ps(h, h));
  h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
  float m = _mm_cvtss_f32(h);
  for (; j < len; ++j) m = p[j] > m ? p[j] : m;
  if (m != 0.0f) return m;
  return acc == 0.0f ? acc : maxSpanScalar(p, len, acc);
}

// 8 and 4 rows at a time over [0, len), each row's additions in its own left-to-right order (ptm.h's kernels, which it
// compiles out under nvcc)
LF_SAMPLER_IO_AVX2_ATTR inline void accumSpan8Avx2(const float* const p[8], int len, double acc[8]) noexcept {
  __m256d a0 = _mm256_loadu_pd(acc), a1 = _mm256_loadu_pd(acc + 4);
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    const __m128 r0 = _mm_loadu_ps(p[0] + j), r1 = _mm_loadu_ps(p[1] + j);
    const __m128 r2 = _mm_loadu_ps(p[2] + j), r3 = _mm_loadu_ps(p[3] + j);
    const __m128 t0 = _mm_unpacklo_ps(r0, r1), t1 = _mm_unpackhi_ps(r0, r1);
    const __m128 t2 = _mm_unpacklo_ps(r2, r3), t3 = _mm_unpackhi_ps(r2, r3);
    const __m128 q0 = _mm_loadu_ps(p[4] + j), q1 = _mm_loadu_ps(p[5] + j);
    const __m128 q2 = _mm_loadu_ps(p[6] + j), q3 = _mm_loadu_ps(p[7] + j);
    const __m128 u0 = _mm_unpacklo_ps(q0, q1), u1 = _mm_unpackhi_ps(q0, q1);
    const __m128 u2 = _mm_unpacklo_ps(q2, q3), u3 = _mm_unpackhi_ps(q2, q3);
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movelh_ps(t0, t2)));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_movelh_ps(u0, u2)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movehl_ps(t2, t0)));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_movehl_ps(u2, u0)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movelh_ps(t1, t3)));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_movelh_ps(u1, u3)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movehl_ps(t3, t1)));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_movehl_ps(u3, u1)));
  }
  _mm256_storeu_pd(acc, a0);
  _mm256_storeu_pd(acc + 4, a1);
  for (; j < len; ++j) {
    for (int k = 0; k < 8; ++k) acc[k] += (double)p[k][j];
  }
}
LF_SAMPLER_IO_AVX2_ATTR inline void accumSpan4Avx2(const float* const p[4], int len, double acc[4]) noexcept {
  __m256d a0 = _mm256_loadu_pd(acc);
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    const __m128 r0 = _mm_loadu_ps(p[0] + j), r1 = _mm_loadu_ps(p[1] + j);
    const __m128 r2 = _mm_loadu_ps(p[2] + j), r3 = _mm_loadu_ps(p[3] + j);
    const __m128 t0 = _mm_unpacklo_ps(r0, r1), t1 = _mm_unpackhi_ps(r0, r1);
    const __m128 t2 = _mm_unpacklo_ps(r2, r3), t3 = _mm_unpackhi_ps(r2, r3);
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movelh_ps(t0, t2)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movehl_ps(t2, t0)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movelh_ps(t1, t3)));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_movehl_ps(t3, t1)));
  }
  _mm256_storeu_pd(acc, a0);
  for (; j < len; ++j) {
    for (int k = 0; k < 4; ++k) acc[k] += (double)p[k][j];
  }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif  // LF_SAMPLER_IO_X86_SIMD

inline float minSpan(const float* p, int len, float acc, SimdLevel level) noexcept {
#if LF_SAMPLER_IO_X86_SIMD
  if (level == SimdLevel::Avx2 && len >= 8) return minSpanAvx2(p, len, acc);
#else
  (void)level;
#endif
  return minSpanScalar(p, len, acc);
}
inline float maxSpan(const float* p, int len, float acc, SimdLevel level) noexcept {
#if LF_SAMPLER_IO_X86_SIMD
  if (level == SimdLevel::Avx2 && len >= 8) return maxSpanAvx2(p, len, acc);
#else
  (void)level;
#endif
  return maxSpanScalar(p, len, acc);
}

// the minimum PAE over ordered pairs [nc][nc], row in one chain and column in the other (at: mapAsymToChain's; only a
// token with a frame has a row), infinity where a pair has none
inline std::vector<double> computePaeMin(const float* pae, int n, int nc, const int* at, const char* frame,
                                         int partsOverride = 0, SimdLevel req = activeSimdLevel()) {
  if (nc <= 0) return {};
  const size_t cells = (size_t)nc * nc;
  std::vector<double> mn(cells, INFINITY);
  if (n <= 0) return mn;
  const SimdLevel level = clampSimdLevel(req);
  const std::vector<Span> spans = buildSpans(at, n, nc, nullptr);
  const int parts = partsFor(n, partsOverride, matrixjson::hostThreads((size_t)n, 256));
  // With many short chains the per-part matrices and their merge can exceed the input itself.
  // Above a quarter of the input, assign complete output rows. Prepending backwards preserves
  // the order of input rows, including the sign of the first zero in disjoint runs of one chain.
  if (cells > (size_t)n * n / (4 * (size_t)parts)) {
    std::vector<int> first(nc, -1), next(n);
    for (int i = n - 1; i >= 0; --i) {
      if (!frame[i] || at[i] < 0 || at[i] >= nc) continue;
      next[i] = first[at[i]];
      first[at[i]] = i;
    }
    matrixjson::forRanges(nc, std::min(nc, parts), [&](int, int a0, int a1) {
      std::vector<float> rowMin(nc);
      for (int a = a0; a < a1; ++a) {
        if (first[a] < 0) continue;
        std::fill(rowMin.begin(), rowMin.end(), INFINITY);
        for (int i = first[a]; i >= 0; i = next[i]) {
          const float* row = pae + (size_t)i * n;
          for (const Span& s : spans)
            rowMin[s.chain] = minSpan(row + s.beg, s.end - s.beg, rowMin[s.chain], level);
        }
        std::copy(rowMin.begin(), rowMin.end(), mn.data() + (size_t)a * nc);
      }
    });
    return mn;
  }
  const size_t stride = paddedStride(nc);
  std::vector<float> part((size_t)parts * stride, INFINITY);
  matrixjson::forRanges(n, parts, [&](int k, int i0, int i1) {
    float* const own = part.data() + (size_t)k * stride;
    for (int i = i0; i < i1; ++i) {
      if (!frame[i] || at[i] >= nc) continue;
      const float* row = pae + (size_t)i * n;
      float* to = own + (size_t)at[i] * nc;
      for (const Span& s : spans) to[s.chain] = minSpan(row + s.beg, s.end - s.beg, to[s.chain], level);
    }
  });
  for (int k = 0; k < parts; ++k) {
    const float* p = part.data() + (size_t)k * stride;
    for (size_t q = 0; q < cells; ++q) mn[q] = std::min(mn[q], (double)p[q]);
  }
  return mn;
}

// one anchor row of computeMaxContact: the pairs (i, j > i), into mx [nc][nc] both ways round
LF_SAMPLER_IO_O3 inline void maxContactRow(const float* row, int i, int a, int nc, const std::vector<Span>& spans, size_t first,
                                           const int* res, float* mx, SimdLevel level) noexcept {
  const int64_t lo = (int64_t)res[i] - 6, hi = (int64_t)res[i] + 6;
  for (size_t s = first; s < spans.size(); ++s) {
    const Span& sp = spans[s];
    const int beg = std::max(sp.beg, i + 1), end = sp.end, b = sp.chain;
    if (beg >= end) continue;
    float m = mx[(size_t)a * nc + b];
    if (a != b) {
      m = maxSpan(row + beg, end - beg, m, level);
    } else if (sp.mono) {                       // (the sequence neighbours are one stretch of it)
      const int* const r = res + beg; const int* const e = res + end;
      const int near0 = (int)(std::lower_bound(r, e, lo, [](int x, int64_t v) { return (int64_t)x < v; }) - res);
      const int near1 = (int)(std::upper_bound(res + near0, e, hi, [](int64_t v, int x) { return v < (int64_t)x; }) - res);
      m = maxSpan(row + beg, near0 - beg, m, level);
      m = maxSpan(row + near1, end - near1, m, level);
    } else {
      for (int j = beg; j < end; ++j) {
        if (res[j] >= lo && res[j] <= hi) continue;
        m = row[j] > m ? row[j] : m;
      }
    }
    mx[(size_t)a * nc + b] = mx[(size_t)b * nc + a] = m;
  }
}
// the strongest predicted contact within and between chains [nc][nc], sequence neighbours out, -1 where a pair has none
inline std::vector<double> computeMaxContact(const float* contact, int n, const ptm::Layout& L, const int* res,
                                             int partsOverride = 0, SimdLevel req = activeSimdLevel()) {
  const int nc = L.nc();
  const size_t cells = (size_t)nc * nc;
  std::vector<double> mx(cells, -1.0);
  if (n <= 1 || nc <= 0) return mx;
  const SimdLevel level = clampSimdLevel(req);
  const std::vector<Span> spans = buildSpans(L.of.data(), n, nc, res);
  int parts = partsFor(n, partsOverride, pairThreads(n));
  if (partsOverride <= 0 && cells * (size_t)parts > (size_t)n * n) parts = 1;      // (the parts' own matrices would be the work)
  // ranges of rows with as many pairs each: a row has n - 1 - i of them
  std::vector<int> cut((size_t)parts + 1, n);
  const int64_t total = (int64_t)n * (n - 1) / 2;
  int64_t before = 0;
  cut[0] = 0;
  for (int i = 0, k = 1; i < n && k < parts; before += n - 1 - i, ++i) {
    while (k < parts && before * parts >= total * k) cut[k++] = i;
  }
  const size_t stride = paddedStride(nc);
  std::vector<float> part((size_t)parts * stride, -1.0f);
  matrixjson::forRanges(parts, parts, [&](int, int k0, int k1) {
    for (int k = k0; k < k1; ++k) {
      float* const own = part.data() + (size_t)k * stride;
      size_t first = 0;                         // (the first run that ends past the row's own token)
      for (int i = cut[k]; i < cut[k + 1]; ++i) {
        if (L.of[i] < 0) continue;
        while (first < spans.size() && spans[first].end <= i + 1) ++first;
        maxContactRow(contact + (size_t)i * n, i, L.of[i], nc, spans, first, res, own, level);
      }
    }
  });
  for (int k = 0; k < parts; ++k) {
    const float* p = part.data() + (size_t)k * stride;
    for (size_t q = 0; q < cells; ++q) if ((double)p[q] > mx[q]) mx[q] = (double)p[q];
  }
  return mx;
}

// each live row of the TM term summed per chain, [n][nc], every sum in j order: what ptm::reduceRows takes
inline std::vector<double> computeTmRowSums(const float* tmTerm, int n, const ptm::Layout& L,
                                            int partsOverride = 0, SimdLevel req = activeSimdLevel()) {
  const int nc = L.nc();
  if (n <= 0 || nc <= 0) return {};
  std::vector<double> rows((size_t)n * nc, 0.0);
  const SimdLevel level = clampSimdLevel(req);
  const std::vector<Span> spans = buildSpans(L.of.data(), n, nc, nullptr);
  std::vector<int> live;
  live.reserve((size_t)n);
  for (int i = 0; i < n; ++i) if (L.of[i] >= 0) live.push_back(i);
  matrixjson::forRanges((int)live.size(), partsFor(n, partsOverride, pairThreads(n)), [&](int, int i0, int i1) {
    int at = i0;
#if LF_SAMPLER_IO_X86_SIMD
    while (level == SimdLevel::Avx2 && i1 - at >= 4) {
      const int batch = i1 - at >= 8 ? 8 : 4;
      const float* p[8];
      double acc[8];
      for (const Span& s : spans) {
        for (int k = 0; k < batch; ++k) {
          p[k] = tmTerm + (size_t)live[at + k] * n + s.beg;
          acc[k] = rows[(size_t)live[at + k] * nc + s.chain];
        }
        if (batch == 8) accumSpan8Avx2(p, s.end - s.beg, acc);
        else accumSpan4Avx2(p, s.end - s.beg, acc);
        for (int k = 0; k < batch; ++k) rows[(size_t)live[at + k] * nc + s.chain] = acc[k];
      }
      at += batch;
    }
#else
    (void)level;
#endif
    for (; at < i1; ++at) {
      const float* row = tmTerm + (size_t)live[at] * n;
      double* to = rows.data() + (size_t)live[at] * nc;
      for (const Span& s : spans) {
        double acc = to[s.chain];
        for (int j = s.beg; j < s.end; ++j) acc += (double)row[j];
        to[s.chain] = acc;
      }
    }
  });
  return rows;
}

// the mean atom pLDDT per chain over the structure's atoms (order: their slots, `dense` a token), NaN for a chain of none
inline std::vector<double> computeChainPlddt(const std::vector<size_t>& order, int n, int dense, const float* plddt,
                                             const int* asym, const std::vector<int>& chainIds, const int* at) {
  const size_t nc = chainIds.size();
  std::vector<double> sum(nc, 0.0), cnt(nc, 0.0);
  size_t first = 0, a = nc;                     // (the last atom's token: its first slot and its chain)
  bool known = false;
  for (const size_t slot : order) {
    if (!known || slot - first >= (size_t)dense) {
      const size_t tok = slot / (size_t)dense;
      first = tok * (size_t)dense;
      known = true;
      a = tok < (size_t)n ? (size_t)at[tok]
                          : (size_t)(std::find(chainIds.begin(), chainIds.end(), asym[tok]) - chainIds.begin());
    }
    if (a < nc) { sum[a] += plddt[slot]; cnt[a] += 1; }
  }
  for (size_t c = 0; c < nc; ++c) sum[c] = cnt[c] ? sum[c] / cnt[c] : NAN;
  return sum;
}

// printf's "%.2f". nearest: the rounding mode is to nearest - printf follows the mode, the table does not. What lies by a tie
// is left to printf too, which rounds the binary value's exact decimal
inline void appendFixed2(std::string& out, double v, bool nearest) {
  if (nearest && std::isfinite(v) && std::fabs(v) < 99.99) {
    const double scaled = std::fabs(v) * 100.0, whole = std::floor(scaled), rem = scaled - whole;
    if (std::fabs(rem - 0.5) > 1e-5) {
      const unsigned q = (unsigned)whole + (rem > 0.5 ? 1u : 0u), skip = q < 1000u ? 1u : 0u;
      if (std::signbit(v)) out += '-';
      out.append(matrixjson::fieldsTable().text[q] + skip, 5 - skip);
      return;
    }
  }
  char buf[352];                                // (the largest double has 309 digits before its point)
  const int len = std::snprintf(buf, sizeof buf, "%.2f", v);
  if (len > 0) out.append(buf, std::min((size_t)len, sizeof buf - 1));
}
inline void appendNumber(std::string& out, double v, bool nearest) {
  if (std::isfinite(v)) appendFixed2(out, v, nearest);
  else out += "null";
}
inline void appendList(std::string& out, const char* name, const double* v, int nc, bool nearest) {
  out += "  \""; out += name; out += "\": [";
  for (int a = 0; a < nc; ++a) { if (a) out += ", "; appendNumber(out, v[a], nearest); }
  out += "],\n";
}
// (negativeIsNull: max_contact's -1, a pair of chains with no contact to report)
inline void appendMatrix(std::string& out, const char* name, const double* v, int nc, bool negativeIsNull, bool nearest) {
  out += "  \""; out += name; out += "\": [";
  for (int a = 0; a < nc; ++a) {
    out += a ? ", [" : "[";
    for (int b = 0; b < nc; ++b) {
      const double x = v[(size_t)a * nc + b];
      if (b) out += ", ";
      appendNumber(out, negativeIsNull && x < 0 ? NAN : x, nearest);
    }
    out += ']';
  }
  out += "],\n";
}
inline void appendScalar(std::string& out, const char* name, double v, bool nearest) {
  out += "  \""; out += name; out += "\": ";
  appendFixed2(out, v, nearest);                // (a number that is not finite as printf writes it, not null)
}

// <stem>_summary_confidences.json's text. chainLabels: the chains' names, made by the caller - chainNames() is a thread's own
inline std::string buildSummaryJson(int nc, const std::vector<std::string>& chainLabels, bool hasTm, const ptm::Chains& cs,
                                    bool hasContact, const std::vector<double>& maxContact,
                                    const std::vector<double>& chainPlddt, const std::vector<double>& paeMin,
                                    double ptm, double iptm, double ranking, double meanPlddt,
                                    bool hasClash, double fractionDisordered, double ptmRna) {
  if (nc < 0) nc = 0;
  const bool nearest = std::fegetround() == FE_TONEAREST;
  std::string out;
  out.reserve((size_t)nc * nc * 24 + (size_t)nc * 48 + 768);
  out += "{\n  \"chain_ids\": [";
  for (int a = 0; a < nc; ++a) { out += a ? ", \"" : "\""; out += chainLabels[a]; out += '"'; }
  out += "],\n";
  if (hasTm) appendMatrix(out, "chain_pair_iptm", cs.pair.data(), nc, false, nearest);
  if (hasContact) appendMatrix(out, "chain_pair_max_contact", maxContact.data(), nc, true, nearest);
  appendList(out, "chain_plddt", chainPlddt.data(), nc, nearest);
  if (hasTm) {
    appendList(out, "chain_ptm", cs.ptm.data(), nc, nearest);
    if (nc > 1) appendList(out, "chain_iptm", cs.iptm.data(), nc, nearest);
  }
  appendMatrix(out, "chain_pair_pae_min", paeMin.data(), nc, false, nearest);
  if (std::isfinite(iptm)) { appendScalar(out, "iptm", iptm, nearest); out += ",\n"; }
  appendScalar(out, "ptm", ptm, nearest); out += ",\n";
  appendScalar(out, "ranking_score", ranking, nearest); out += ",\n";
  if (std::isfinite(ptmRna)) { appendScalar(out, "ptm_rna", ptmRna, nearest); out += ",\n"; }
  appendScalar(out, "fraction_disordered", fractionDisordered, nearest); out += ",\n";
  out += hasClash ? "  \"has_clash\": 1.0,\n" : "  \"has_clash\": 0.0,\n";
  appendScalar(out, "mean_plddt", meanPlddt, nearest);
  out += "\n}\n";
  return out;
}

}  // namespace sampler_io_host
