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
// The 3 x 144 q|k|v|g tiles (144 rows by 192 columns: 16 a row strip) while they fill one wave, past the 1,008 rows
// runF16Qkv's table gives them: to 1,152 rows on 132 SMs, where the 1,009 to 1,024 rows took 2 x 256 and the rows past
// 1,024 the ZeroY192 form (tokQkvg90). LF_EF2_RAGGED1W (diffusion.cuh) asks
EF2_GEMM90_API bool qkv144OneWave(int M, int K, int N) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return (dgemm90::stageMask() & 4) && K == 768 && N == 3072 && M > 1008 && (M + 143) / 144 * (N / 192) <= sms;
}
EF2_GEMM90_API void runQkv144(const half* x, const half* km, half* y, int M) {
  dgemm90::launchF16Ct<3, 144, 5, 1, false, 768>(x, km, y, M, 3072, 768, 1.f, (dgemm90::dgemm16HaccMask() & 1) != 0);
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
