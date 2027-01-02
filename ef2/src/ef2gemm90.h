// Keep shape checks separate from launches. The caller packs weights only on a hit.
#pragma once
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda_fp16.h>

namespace ef2gemm90 {
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN && !defined(LF_EF2_GEMM90_TU)
inline bool useF16Qkv(int, int, int) { return false; }
inline void runF16Qkv(const half*, const half*, half*, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline bool useF16Out(int, int, int) { return false; }
inline void runF16Out(const half*, const half*, half*, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void launchF16ZeroY192(const half*, const half*, half*, int, int, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void project(const half*, const half*, half*, int, int, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline bool qkv16Takes(int, int, int, const half*) { return false; }
inline void runQkv16(const half*, const half*, half*, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline bool out16Takes(int, int, int, const half*) { return false; }
inline void runOut16(const half*, const half*, half*, int, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
bool useF16Qkv(int M, int K, int N);
void runF16Qkv(const half* x, const half* km, half* y, int M);
bool useF16Out(int M, int K, int N);
void runF16Out(const half* x, const half* km, half* y, int M);
void launchF16ZeroY192(const half* x, const half* km, half* y, int M, int N, int K);
void project(const half* x, const half* km, half* y, int M, int N, int K);
bool qkv16Takes(int M, int K, int N, const half* out);
void runQkv16(const half* x, const half* wPerm, half* out, int M);
bool out16Takes(int M, int K, int N, const half* out);
void runOut16(const half* x, const half* wPerm, half* out, int M, int K);
#endif
}  // namespace ef2gemm90
