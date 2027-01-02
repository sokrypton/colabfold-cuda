// 16-bit bit-exact fused outgoing triangle output + incoming triangle input on Hopper (sm_90a).
// Built in ef2/src/trioutin16_tu.cu, guarded by LF_EF2_OUTIN16 (default 1) and LF_EF2_MAIN_TU.
// --define=LF_EF2_OUTIN16=0 reverts to standalone triOutG90K<0> + incoming triIn90K.
#pragma once
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#ifndef LF_EF2_OUTIN16
#define LF_EF2_OUTIN16 1
#endif
// ESMFold2 Hopper 16-bit, --approx=2 only. Phase-1 BF16 statistics
// change reduction order. Bit 0: transition + residual preload. Bit 1: incoming.
#ifndef LF_EF2_P1_STATS
#define LF_EF2_P1_STATS 0
#endif
#if LF_EF2_P1_STATS < 0 || LF_EF2_P1_STATS > 3
#error "LF_EF2_P1_STATS must be 0 (off), 1 (transition), 2 (incoming), or 3 (both)"
#endif
#ifndef LF_EF2_OUTIN16_MINL
#if defined(LF_EF2_MAIN_TU)
#define LF_EF2_OUTIN16_MINL 192
#else
#define LF_EF2_OUTIN16_MINL 350
#endif
#endif
#ifndef LF_OI16_BF16
#if defined(LF_EF2_MAIN_TU) || defined(LF_OI16_EF2_TU)
#define LF_OI16_BF16 1
#else
#define LF_OI16_BF16 0
#endif
#endif
#ifndef LF_TRANS256_HACC
#define LF_TRANS256_HACC 1   // (Protenix-2 in 16 bits with --approx, the model scored with it: TRANS256_MODEL)
#endif
#ifndef LF_EF2_HACC
#define LF_EF2_HACC 0      // 16a2 f16-accum WGMMA (triOutTrans90F16K + triOutIn90F16K)
#endif

#if LF_EF2_HACC != 0 && LF_EF2_HACC != 1
#error "LF_EF2_HACC must be 0 or 1"
#endif

namespace tri90 {
// Owned by the caller's weight pool. The launch consumes these addresses
// synchronously when it constructs the kernel arguments.
struct OI16Packed {
  const __nv_bfloat16 *out, *in;
  const uint2* norm;
};
#if LF_EF2_OUTIN16 && defined(LF_EF2_MAIN_TU)
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void tu_triOutIn16Launch(const __nv_bfloat16*, float*, __nv_bfloat16*,
                                const half*, const half*,
                                const float*, const float*, const float*, const float*,
                                const float*, const float*,
                                int, int, int, cudaStream_t, int, const OI16Packed*) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#if LF_EF2_HACC
inline void tu_triOutIn16LaunchHacc(const __nv_bfloat16*, float*, __nv_bfloat16*,
                                    const half*, const half*,
                                    const float*, const float*, const float*, const float*,
                                    const float*, const float*,
                                    int, int, int, cudaStream_t, unsigned*) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#endif
#else
void tu_triOutIn16Launch(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                         const half* wOut, const half* wIn,
                         const float* gi, const float* bi, const float* go, const float* bo,
                         const float* gin, const float* bin,
                         int L, int Lp, int sms, cudaStream_t s, int live, const OI16Packed* packed);
#if LF_EF2_HACC
void tu_triOutIn16LaunchHacc(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                             const half* wOut, const half* wIn,
                             const float* gi, const float* bi, const float* go, const float* bo,
                             const float* gin, const float* bin,
                             int L, int Lp, int sms, cudaStream_t s, unsigned* ovf);
#endif
#endif
#endif
#if LF_TRANS256_HACC
inline bool TRANS256_MODEL = false;      // set by cf-af3 for the models that passed with it (Chai-1 has 256 channels too and is not scored)
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void tu_launchTrans256Hacc(int, const CUtensorMap&, const CUtensorMap&,
                                  const CUtensorMap&, const void*, const float*,
                                  const float*, long long, int, unsigned*, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
void tu_launchTrans256Hacc(int TI, const CUtensorMap& tm_w1, const CUtensorMap& tm_w2,
                           const CUtensorMap& tm_o, const void* x, const float* gamma,
                           const float* beta, long long P, int sms, unsigned* ovf, cudaStream_t s);
#endif
#endif
}  // namespace tri90
