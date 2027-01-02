#pragma once
#include "host_once.h"
// A numbered worker compiles a subset of the shared kernel bodies. Other parts see declarations.
// With LF_KSHARD undefined, a standalone consumer sees all the guarded bodies.
// LF_ZERO_PART moves ordinary owner-0 kernels to a worker, typically part 6. AF3 keeps LF_DT_OFF,
// its writers and the LF_OWN_DIFF readers together in kshard7_tu.cu. OFold has its own selector.
// See dev/compile-split.md for the driver and worker map.

#ifdef LF_KSHARD
#ifdef LF_ZERO_PART
#define LF_OWN(n) (LF_KSHARD == ((n) == 0 ? LF_ZERO_PART : (n)))
#else
#define LF_OWN(n) (LF_KSHARD == (n))
#endif
// LF_OWN2(n, m): part n, but part m where the driver has more files (LF_MORE_PARTS: ef2.cu, with parts 7 and 8), for the largest families.
#ifdef LF_MORE_PARTS
#define LF_OWN2(n, m) (LF_KSHARD == (m))
#else
#define LF_OWN2(n, m) LF_OWN(n)
#endif
// LF_OWN_AF3(n, m): part n, but part m in AF3 (LF_AF3_EXTRA_PARTS: kshard11_tu.cu and kshard12_tu.cu).
#ifdef LF_AF3_EXTRA_PARTS
#define LF_OWN_AF3(n, m) (LF_KSHARD == (m))
#else
#define LF_OWN_AF3(n, m) LF_OWN(n)
#endif
// LF_OWN3(n, m_ef2, m_af3): part m_ef2 in ESMFold2, part m_af3 in AF3, part n elsewhere.
#if defined(LF_MORE_PARTS)
#define LF_OWN3(n, m_ef2, m_af3) (LF_KSHARD == (m_ef2))
#elif defined(LF_AF3_EXTRA_PARTS)
#define LF_OWN3(n, m_ef2, m_af3) (LF_KSHARD == (m_af3))
#else
#define LF_OWN3(n, m_ef2, m_af3) LF_OWN(n)
#endif
// LF_OWN_AF2(n, m): part n, but part m in AF2 (LF_AF2_EXTRA_PARTS: af2/src/kshard7_tu.cu & kshard8_tu.cu).
// LF_OWN_AF2_GRID: gridInK's owner in AF2 — part 7, plus part 8 when LF_KSHARD_EXPLICIT is 1 (splits 60 forms across 7 & 8).
#ifdef LF_AF2_EXTRA_PARTS
#define LF_OWN_AF2(n, m) (LF_KSHARD == (m))
#define LF_OWN_AF2_GRID (LF_KSHARD == 7 || (LF_KSHARD_EXPLICIT && LF_KSHARD == 8))
#else
#define LF_OWN_AF2(n, m) LF_OWN(n)
#define LF_OWN_AF2_GRID LF_OWN(2)
#endif
#else
#define LF_OWN(n) 1
#define LF_OWN2(n, m) 1
#define LF_OWN_AF3(n, m) 1
#define LF_OWN3(n, m_ef2, m_af3) 1
#define LF_OWN_AF2(n, m) 1
#define LF_OWN_AF2_GRID 1
#endif
// WHICH CARDS' CODE A KERNEL STANDS IN. Every card's program is built from the same kernels, so one for a Hopper card also
// compiled the kernels that an Ampere card alone is given: a third of the shared parts. A kernel that the host never picks on the
// card being compiled for says so in its first line, `if constexpr (LF_NEVER_...) LF_TRAP`, and the rest of its body is dropped. It
// traps: were it picked after all, the job stops, where an empty body would leave its output unwritten. A rule here must follow from
// the host's own test, named beside it. (An older card's code may run on a newer card, so an arch BELOW a card is no proof for it;
// sm_90a's code runs on compute capability 9.0 alone.)
#define LF_TRAP { __trap(); return; }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800 || __CUDA_ARCH__ >= 890)
#define LF_NEVER_INT8 1       // int8Asked(): compute capability 8.0 to 8.8, and code of sm_80 or newer
#else
#define LF_NEVER_INT8 0
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800 || defined(__CUDA_ARCH_FEAT_SM90_ALL))
#define LF_NEVER_80UP_BUT_90 1      // bf16Kernels() && !hopperKernels(), and every test that asks for cards 8.0 on by name without 9.0
#else
#define LF_NEVER_80UP_BUT_90 0
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 890 || defined(__CUDA_ARCH_FEAT_SM90_ALL))
#define LF_NEVER_FP8_TENSOR 1       // fp8Tensor(): ptxVersion >= 89, compute capability 8.9 on, not 9.0
#else
#define LF_NEVER_FP8_TENSOR 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define LF_NEVER_PRE_AMPERE 1       // ccMajor() < 8 (!bf16Tensor(), !bf16Mma(), gridInRaw() T4 MT=2)
#else
#define LF_NEVER_PRE_AMPERE 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 800
#define LF_NEVER_ONLY_80 1          // ccOf() == 80 && bf16Kernels(): ptxVersion >= 80, compute capability 8.0 alone
#else
#define LF_NEVER_ONLY_80 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 890
#define LF_NEVER_ONLY_89 1          // ccOf() == 89 && (ptxVersion >= 89 / fp8Tensor()): compute capability 8.9 alone
#else
#define LF_NEVER_ONLY_89 0
#endif
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_ON_SM90A 1               // sm_90a code runs on compute capability 9.0 alone (227 KB/SM, ccOf() == 90)
#else
#define LF_ON_SM90A 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define LF_NEVER_CC8 1              // ccMajor() == 8 (sm_80..sm_89 alone; __CUDA_ARCH__ >= 900 only runs on ccMajor() >= 9)
#else
#define LF_NEVER_CC8 0
#endif
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_NEVER_ONLY_90A 1         // hopperKernels(): sm_90a alone (0 on host pass and sm_90a device pass)
#else
#define LF_NEVER_ONLY_90A 0
#endif
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_ON_SM100A 1              // sm_100a code runs on compute capability 10.0 alone (ccOf() == 100)
#else
#define LF_ON_SM100A 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define LF_NEVER_80UP 1             // ptxVersion >= 80 / bf16Kernels() (never runs on sm_70/sm_75)
#else
#define LF_NEVER_80UP 0
#endif
#ifdef LF_DIFF_OWNER
#define LF_OWN_DIFF (LF_DIFF_OWNER)
#elif defined(LF_KSHARD)
#define LF_OWN_DIFF LF_OWN(0)             // (programs whose driver never writes LF_DT_OFF: with part 0's kernels, LF_ZERO_PART)
#else
#define LF_OWN_DIFF 1
#endif
// Standalone diffusion kernels that never read or write LF_DT_OFF (compiled in AF3's kshard10_tu.cu).
#ifdef LF_DIFF_TC_OWNER
#define LF_OWN_DIFF_TC (LF_DIFF_TC_OWNER)
#else
#define LF_OWN_DIFF_TC LF_OWN_DIFF
#endif
#if defined(LF_KSHARD_HALF) && LF_KSHARD_HALF == 2
#define LF_KSHARD_HALF1 0
#else
#define LF_KSHARD_HALF1 1
#endif
#if LF_OWN(0) && LF_KSHARD_HALF1
#define LF_PROBE {}   // (an empty kernel's body)
#else
#define LF_PROBE ;
#endif
// A program's first launch from a source file loads that file's code (~10 ms each). The driver asks for the parts' code on
// a thread while the weights are read: lfShardLoad<1>() ... <5>(), one empty kernel in each. LF_KSHARD_PRELOAD=0: at first use
#ifndef LF_KSHARD_PRELOAD
#define LF_KSHARD_PRELOAD 1
#endif
#ifdef LF_KSHARD
template <int N> void lfShardLoad();
template <> void lfShardLoad<1>(); template <> void lfShardLoad<2>(); template <> void lfShardLoad<3>();
template <> void lfShardLoad<4>(); template <> void lfShardLoad<5>();
#ifdef LF_ZERO_PART
template <> void lfShardLoad<LF_ZERO_PART>();
#endif
inline void lfShardLoadAll() {
#ifdef LF_ZERO_PART
  lfShardLoad<LF_ZERO_PART>();
#endif
  lfShardLoad<1>(); lfShardLoad<2>(); lfShardLoad<3>(); lfShardLoad<4>(); lfShardLoad<5>();
}
#if LF_KSHARD > 0 && !(defined(LF_DIFF_OWNER) && LF_DIFF_OWNER) && !(defined(LF_AF3_EXTRA_PARTS) && LF_KSHARD > 6) && !(defined(LF_AF2_EXTRA_PARTS) && LF_KSHARD > 6)
#if defined(LF_KSHARD_HALF) && LF_KSHARD_HALF == 2
static __global__ void kshardTouchH2K() {}
template <int N> void lfShardLoadH2();
template <> void lfShardLoadH2<LF_KSHARD>() {
  cudaFuncAttributes a;
  if (cudaFuncGetAttributes(&a, kshardTouchH2K) != cudaSuccess) (void)cudaGetLastError();
}
#else
#if defined(LF_KSHARD_HALF) && LF_KSHARD_HALF == 1
template <int N> void lfShardLoadH2();
template <> void lfShardLoadH2<LF_KSHARD>();
#endif
static __global__ void kshardTouchK() {}
template <> void lfShardLoad<LF_KSHARD>() {
  cudaFuncAttributes a;
  if (cudaFuncGetAttributes(&a, kshardTouchK) != cudaSuccess) (void)cudaGetLastError();   // (the launch itself will report it)
#if defined(LF_KSHARD_HALF) && LF_KSHARD_HALF == 1
  lfShardLoadH2<LF_KSHARD>();
#endif
}
#endif
#endif
#endif
#ifdef LF_KSHARD   // defaults that stand inside a kernel's body and are read outside it too
#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif
#ifndef LF_FL_DIVFREE
#define LF_FL_DIVFREE 1
#endif
#ifndef LF_TC5_NOSPILL
#define LF_TC5_NOSPILL 1
#endif
#ifndef LF_HOPPER_NO_SERIAL_WAITS2
#define LF_HOPPER_NO_SERIAL_WAITS2 0
#endif
#ifndef LF_GOUT_RECIP
#define LF_GOUT_RECIP 1
#endif
#ifndef LF_TOK_5S_B8_PRE
#define LF_TOK_5S_B8_PRE 0
#endif
#ifndef LF_TRI90_UNROLL_WGMMA
#define LF_TRI90_UNROLL_WGMMA 1
#endif
#endif
