// The EF2 executable compiles these launchers once. Single-file consumers keep them inline.
#pragma once
#include "../../af3/src/denoisegemm90.cuh"
#if defined(LF_EF2_GEMM90_TU)
#include "ef2gemm90.h"
#define EF2_GEMM90_API
#else
#define EF2_GEMM90_API inline
#endif

namespace ef2gemm90 {
#if !defined(LF_DENOISEGEMM90_PART) || LF_DENOISEGEMM90_PART == 1
EF2_GEMM90_API bool useF16Qkv(int M, int K, int N) {
  return dgemm90::useF16Qkv(M, K, N);
}
EF2_GEMM90_API void runF16Qkv(const half* x, const half* km, half* y, int M) {
  dgemm90::runF16Qkv(x, km, y, M);
}
// q|k|v|g Ct tiles that keep every row strip in one wave past the forms before them, where those took a second wave or
// larger tiles (LF_EF2_RAGGED1W, diffusion.cuh, asks). 1: 3 x 144 (144 rows by 192 columns, 16 a strip) past the 1,008 rows
// runF16Qkv's table gives them, to 1,152 rows on 132 SMs, where 1,009 to 1,024 rows took 2 x 256 and the rows past 1,024
// ZeroY192's 192 x 192. 2 and 3: 4 x 144 and 4 x 160 (256 columns, 12 a strip) past the 1,536 rows where ZeroY192 turns to
// 192 x 256 tiles (108 CTAs at 1,537 rows): to 1,584 and 1,760 rows (1,585 to 1,600 rows: 10 x 12 = 120 CTAs), on 132 SMs or
// more. 0: none. Sums in f32, as the forms before
EF2_GEMM90_API int qkvOneWave(int M, int K, int N) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (!(dgemm90::stageMask() & 4) || K != 768 || N != 3072) return 0;
  if (M > 1008 && (M + 143) / 144 * 16 <= sms) return 1;
  if (sms < 132 || M <= 1536) return 0;
  if ((M + 143) / 144 * 12 <= sms) return 2;
  if ((M + 159) / 160 * 12 <= sms) return 3;
  return 0;
}
EF2_GEMM90_API void runQkvOneWave(const half* x, const half* km, half* y, int M, int form) {
  if (form == 1)      dgemm90::launchF16Ct<3, 144, 5, 1, false, 768>(x, km, y, M, 3072, 768, 1.f, false);      // (f32 sums)
  else if (form == 2) dgemm90::launchF16Ct<4, 144, 4, 1, false, 768>(x, km, y, M, 3072, 768, 1.f, false);
  else                dgemm90::launchF16Ct<4, 160, 4, 1, false, 768>(x, km, y, M, 3072, 768, 1.f, false);
}
EF2_GEMM90_API bool useF16Out(int M, int K, int N) {
  return dgemm90::useF16Out(M, K, N);
}
EF2_GEMM90_API void runF16Out(const half* x, const half* km, half* y, int M) {
  dgemm90::runF16Out(x, km, y, M);
}
EF2_GEMM90_API void project(const half* x, const half* km, half* y, int M, int N, int K) {
  if (K == 1536 && M > 1216 && M <= 1368) dgemm90::launchF16Ct<1, 152, 8, 1, false, 1536>(x, km, y, M, N, K, 1.f, false);
  else if (K == 1536 && M > 2160 && M <= 2736) dgemm90::launchF16Ct<2, 144, 6, 1, false, 1536>(x, km, y, M, N, K, 1.f, false);
  else dgemm90::launchF16ZeroY192Out(x, km, y, M, N, K, 1.f, false);
}
#endif
#if !defined(LF_DENOISEGEMM90_PART) || LF_DENOISEGEMM90_PART == 2
EF2_GEMM90_API void launchF16ZeroY192(const half* x, const half* km, half* y, int M, int N, int K) {
  dgemm90::launchF16ZeroY192(x, km, y, M, N, K);
}
#endif
}  // namespace ef2gemm90
#undef EF2_GEMM90_API
