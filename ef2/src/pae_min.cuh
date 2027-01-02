#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// Self-contained on purpose: tests/ef2_pae_min_test.cpp compiles it with -Ief2/src alone.
// LF_EF2_FAST_POST=0 (ef2_post.cuh) leaves the scalar loop alone here too.
#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__)) && \
    !(defined(LF_EF2_FAST_POST) && !LF_EF2_FAST_POST)
#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13 && !defined(_AMXTILEINTRIN_H_INCLUDED)
#define _AMXTILEINTRIN_H_INCLUDED 1  // nvcc 12.x does not know GCC 13+ AMX builtins; nothing here uses AMX
#endif
#include <immintrin.h>
#define LF_EF2_POST_X86 1
#else
#define LF_EF2_POST_X86 0
#endif

// Macros, not attributes in the heads: dev/host_cut.py keeps the body of a head that spells one out.
// optimize stands before target: in a -O1 build GCC 13 forgets a target that an optimize follows.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDA_ARCH__)
#define LF_EF2_POST_O3 __attribute__((optimize("O3")))
#define LF_EF2_POST_AVX2_ATTR __attribute__((optimize("O3"), target("avx2")))
#elif defined(__clang__) && !defined(__CUDA_ARCH__)
#define LF_EF2_POST_O3
#define LF_EF2_POST_AVX2_ATTR __attribute__((target("avx2")))
#else
#define LF_EF2_POST_O3
#define LF_EF2_POST_AVX2_ATTR
#endif

namespace ef2_output {
// The one definition of the minimum: a NaN never replaces m, and of two equal zeros the first one's sign stays.
inline float runMinScalar(float m, const float* row, int start, int end) {
  for (int j = start; j < end; ++j) m = row[j] < m ? row[j] : m;
  return m;
}

// Where each run of one chain ends.
inline std::vector<int> chainRunEnds(const std::vector<int>& chain, int n) {
  std::vector<int> ends;
  for (int j = 1; j <= n; ++j)
    if (j == n || chain[j] != chain[j - 1]) ends.push_back(j);
  return ends;
}

inline bool haveAvx2() {
#if LF_EF2_POST_X86
  static const bool have = __builtin_cpu_supports("avx2");
  return have;
#else
  return false;
#endif
}

#if LF_EF2_POST_X86
// Rows [i0, i1) by runs, eight columns at a time. min_ps(row, acc) is row < acc ? row : acc in each lane, so a NaN keeps acc.
// Lanes lose the order of equal zeros and nothing else: a minimum of zero is read again in order.
LF_EF2_POST_AVX2_ATTR inline void chainPairPaeMinRunsAvx2(const float* pae, int n, int nc, const int* chain, const char* frame,
                                                          const std::vector<int>& ends, int i0, int i1, double* result) {
  for (int i = i0; i < i1; ++i) {
    if (!frame[i]) continue;
    const float* row = pae + (size_t)i * n;
    double* dst = result + (size_t)chain[i] * nc;
    int start = 0;
    for (const int end : ends) {
      double& cell = dst[chain[start]];
      const float before = (float)cell;
      if (end - start < 8) {
        cell = runMinScalar(before, row, start, end);
        start = end;
        continue;
      }
      __m256 acc = _mm256_set1_ps(before);
      int j = start;
      if (end - start >= 32) {
        __m256 b = acc, c = acc, d = acc;
        for (; j + 32 <= end; j += 32) {
          acc = _mm256_min_ps(_mm256_loadu_ps(row + j), acc);
          b = _mm256_min_ps(_mm256_loadu_ps(row + j + 8), b);
          c = _mm256_min_ps(_mm256_loadu_ps(row + j + 16), c);
          d = _mm256_min_ps(_mm256_loadu_ps(row + j + 24), d);
        }
        acc = _mm256_min_ps(_mm256_min_ps(acc, b), _mm256_min_ps(c, d));
      }
      for (; j + 8 <= end; j += 8) acc = _mm256_min_ps(_mm256_loadu_ps(row + j), acc);
      if (j < end) acc = _mm256_min_ps(_mm256_loadu_ps(row + end - 8), acc);      // (the last eight again: a minimum may see a value twice)
      __m128 half = _mm_min_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
      half = _mm_min_ps(half, _mm_movehl_ps(half, half));
      half = _mm_min_ss(half, _mm_shuffle_ps(half, half, 1));
      float m = _mm_cvtss_f32(half);
      if (m == 0.0f) m = runMinScalar(before, row, start, end);
      cell = m;
      start = end;
    }
  }
}
#endif

// Rows [i0, i1) folded into result (nc x nc, INFINITY before the first row). ends: chainRunEnds of the whole chain.
LF_EF2_POST_O3 inline void chainPairPaeMinRange(const float* pae, int n, int nc, const int* chain, const char* frame,
                                                const std::vector<int>& ends, int i0, int i1, double* result, bool useAvx2) {
  if (n <= 0 || nc <= 0) return;
  // A chain can occur in multiple runs. Only the row token needs a frame.
  // For fragmented layouts direct indexing is cheaper than walking short runs.
  const bool fragmented = ends.size() * 4 > (size_t)n;
#if LF_EF2_POST_X86
  if (useAvx2 && !fragmented) {
    chainPairPaeMinRunsAvx2(pae, n, nc, chain, frame, ends, i0, i1, result);
    return;
  }
#else
  (void)useAvx2;
#endif
  for (int i = i0; i < i1; ++i) {
    if (!frame[i]) continue;
    const float* row = pae + (size_t)i * n;
    double* dst = result + (size_t)chain[i] * nc;
    if (fragmented) {
      for (int j = 0; j < n; ++j) {
        double& cell = dst[chain[j]];
        cell = std::min(cell, (double)row[j]);
      }
      continue;
    }
    int start = 0;
    for (const int end : ends) {
      double& cell = dst[chain[start]];
      cell = runMinScalar((float)cell, row, start, end);
      start = end;
    }
  }
}

inline std::vector<double> chainPairPaeMin(const float* pae, int n, int nc,
                                          const std::vector<int>& chain, const std::vector<char>& frame) {
  if (nc <= 0) return {};
  std::vector<double> result((size_t)nc * nc, INFINITY);
  if (n <= 0) return result;
  chainPairPaeMinRange(pae, n, nc, chain.data(), frame.data(), chainRunEnds(chain, n), 0, n, result.data(), haveAvx2());
  return result;
}
}  // namespace ef2_output
