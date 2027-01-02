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
inline int qkvOneWave(int, int, int) { return 0; }
inline void runQkvOneWave(const half*, const half*, half*, int, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline bool useF16Out(int, int, int) { return false; }
inline void runF16Out(const half*, const half*, half*, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void launchF16ZeroY192(const half*, const half*, half*, int, int, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void project(const half*, const half*, half*, int, int, int) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
bool useF16Qkv(int M, int K, int N);
void runF16Qkv(const half* x, const half* km, half* y, int M);
int qkvOneWave(int M, int K, int N);
void runQkvOneWave(const half* x, const half* km, half* y, int M, int form);
bool useF16Out(int M, int K, int N);
void runF16Out(const half* x, const half* km, half* y, int M);
void launchF16ZeroY192(const half* x, const half* km, half* y, int M, int N, int K);
void project(const half* x, const half* km, half* y, int M, int N, int K);
#endif
}  // namespace ef2gemm90
