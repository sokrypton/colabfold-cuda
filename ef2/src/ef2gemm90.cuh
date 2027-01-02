// The EF2 executable compiles these launchers once. Single-file consumers keep them inline.
#pragma once
#include "../../af3/src/denoisegemm90.cuh"
#if !defined(LF_DENOISEGEMM90_PART) || LF_DENOISEGEMM90_PART == 2
#include "../../af3/src/zy8out90.cuh"
#endif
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
#ifndef LF_EF2_ZY16_QKV
#define LF_EF2_ZY16_QKV 1   // (1-wave zy8::qkv16K up to M=2112 on >=128 SMs: -2.61% sampler at 200, -0.24% at 400, 0-byte exact)
#endif
#ifndef LF_EF2_ZY16_OUT
#define LF_EF2_ZY16_OUT 9   // (bit 0: M<=1024 [-2.55% at 200], bit 3: 5761..6336 [-0.68% at 1200]; matches AF3 LF_ZY16_OUT90=9, 0-byte exact)
#endif
EF2_GEMM90_API bool qkv16Takes(int M, int K, int N, const half* out) {
  if (!LF_EF2_ZY16_QKV || !hopperKernels() || N != 3072 || K != 768 || ((uintptr_t)out & 15) || M < 64) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return sms >= 128 && ((M + 191) / 192) * 12 <= sms;
}
EF2_GEMM90_API void runQkv16(const half* x, const half* wPerm, half* out, int M) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  zy8::runQkv16<false>(x, wPerm, out, M, sms);
}
EF2_GEMM90_API bool out16Takes(int M, int K, int N, const half* out) {
  if (!LF_EF2_ZY16_OUT || !hopperKernels() || N != 768 || (K != 768 && K != 1536) || ((uintptr_t)out & 15) || M < 64) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 128) return false;
  if ((M + 63) / 64 * 8 <= sms) return (LF_EF2_ZY16_OUT & 1) != 0;
  if ((M + 127) / 128 * 8 <= sms) return M > 1536 && (LF_EF2_ZY16_OUT & 2) != 0;
  if (M <= 3168) return false;
  if ((M + 127) / 128 * 4 <= sms) return (LF_EF2_ZY16_OUT & 4) != 0;
  return M > 5760 && (M + 191) / 192 * 4 <= sms && (LF_EF2_ZY16_OUT & 8) != 0;
}
EF2_GEMM90_API void runOut16(const half* x, const half* wPerm, half* out, int M, int K) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (K == 1536) zy8::runOut16<false, 1536>(x, wPerm, out, M, sms);
  else           zy8::runOut16<false, 768>(x, wPerm, out, M, sms);
}
#endif
}  // namespace ef2gemm90
#undef EF2_GEMM90_API
