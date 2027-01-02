// af2flash16_12.h - D=32 FP16-accum attention for cf-af2.
// Isolated translation unit (af2flash16_12_tu.cu) so af2.cu's SASS is untouched when
// compiled with -DLF_AF2_FLASH16_12=0. BQ=128, BK=48, XOR-swizzled bias (LDB=48).
// #692 reported 0 ULP against stock BK48 on SM12. Device byte equality on
// SM89 and SM86 still needs verification.
#pragma once
#ifndef LF_AF2_FLASH16_12
#define LF_AF2_FLASH16_12 1
#endif
#ifndef LF_AF2_FLASH16_RR4_SM12
#define LF_AF2_FLASH16_RR4_SM12 0
#endif
#if LF_AF2_FLASH16_RR4_SM12 < 0 || LF_AF2_FLASH16_RR4_SM12 > 1
#error "LF_AF2_FLASH16_RR4_SM12 must be 0 or 1"
#endif
#ifndef LF_AF2_FLASH16_RR6_SM12
// Preserve explicit RR4-only builds and the original RR6=0/1 controls.
// Only the automatic choice is limited to SM120 devices with 170 or 188 SMs.
#define LF_AF2_FLASH16_RR6_SM12 (!LF_AF2_FLASH16_RR4_SM12)
namespace af2flash16 { constexpr bool RR6_AUTO = true; }
#else
namespace af2flash16 { constexpr bool RR6_AUTO = false; }
#endif
#if LF_AF2_FLASH16_RR6_SM12 != 0 && LF_AF2_FLASH16_RR6_SM12 != 1
#error "LF_AF2_FLASH16_RR6_SM12 must be 0 or 1"
#endif

#if LF_AF2_FLASH16_12
// Native --no-fp8 trial. 0 off, 1 Ada, 2 Ampere sm_86, 3 both.
#ifndef LF_AF2_FLASH16_8X
#define LF_AF2_FLASH16_8X 0
#endif
#if LF_AF2_FLASH16_8X < 0 || LF_AF2_FLASH16_8X > 3
#error "LF_AF2_FLASH16_8X must be 0, 1, 2 or 3"
#endif
#define AF2FL16_8X_ARCH(arch) (((arch) == 890 && (LF_AF2_FLASH16_8X & 1)) || \
                              ((arch) == 860 && (LF_AF2_FLASH16_8X & 2)))

#include "../../af3/src/omitted_unit.h"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace af2flash16 {

constexpr int D = 32;
constexpr int WARPS = 4;
constexpr int MT = 2;
constexpr int BK = 48;
constexpr int BQ = 16 * MT * WARPS;  // 128 queries/CTA

// Biased path (NB=false): RR=2 rows/CTA, swizzled LDB=48 bias, 2 CTAs/SM (16 warps/SM).
constexpr int RR_BIAS = 2;
constexpr size_t STAGE_BIAS = (size_t)RR_BIAS * 2 * BK * D * 2 + (size_t)BQ * BK * 2;
constexpr size_t SMEM_BIAS = 2 * STAGE_BIAS;  // 49,152 B
#if LF_AF2_FLASH16_RR4_SM12
constexpr int RR_BIAS_4 = 4;
constexpr int MIN_N_RR4 = 800;
constexpr size_t STAGE_BIAS_4 = (size_t)RR_BIAS_4 * 2 * BK * D * 2 + (size_t)BQ * BK * 2;
constexpr size_t SMEM_BIAS_4 = 2 * STAGE_BIAS_4;  // 73,728 B (72 KB -> 1 CTA/SM = 16 warps/SM)
#endif
#if LF_AF2_FLASH16_RR6_SM12
constexpr int WARPS_RR6 = 2;
constexpr int MT_RR6 = 4;
constexpr int RR_BIAS_6 = 6;
// RTX PRO 6000 Server: both PTM and multimer lost ~0.1% at 800 and
// gained at 833. Preserve the 800 floor for explicit RR6 comparisons.
constexpr int MIN_N_RR6 = RR6_AUTO ? 833 : 800;
constexpr size_t STAGE_BIAS_6 = (size_t)RR_BIAS_6 * 2 * BK * D * 2 + (size_t)BQ * BK * 2;
constexpr size_t SMEM_BIAS_6 = 2 * STAGE_BIAS_6;  // 98,304 B (96 KB -> 1 CTA/SM = 12 warps/SM)
#endif

// Bias-free MSA column path (NB=true): RR=1 row/CTA, 4 CTAs/SM (16 warps/SM).
constexpr int RR_NOBIAS = 1;
constexpr size_t STAGE_NOBIAS = (size_t)RR_NOBIAS * 2 * BK * D * 2;
constexpr size_t SMEM_NOBIAS = 2 * STAGE_NOBIAS;  // 12,288 B

#if !defined(LF_BUILD_NO_SM8X_120)
// Check the loaded image and configure dynamic shared memory outside stream capture.
bool ready(int cc);

void launchBiasHalf(bool nogate, const half* qkvg, const half* bias, int biasStride,
                    half* out, int n, int heads, float scale, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, cudaStream_t stream);

void launchBiasBf16(const half* qkvg, const half* bias, int biasStride,
                    __nv_bfloat16* out, int n, int heads, float scale, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, cudaStream_t stream);

void launchNoBiasBf16(const half* qkvg, __nv_bfloat16* out, int n, int heads, float scale, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, cudaStream_t stream);

void launchNoBiasHalf(const half* qkvg, half* out, int n, int heads, float scale, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, cudaStream_t stream);

#if LF_AF2_FLASH16_RR4_SM12
bool readyRr4(int cc);
void launchBiasHalfRr4(bool nogate, const half* qkvg, const half* bias, int biasStride,
                       half* out, int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream);
void launchBiasBf16Rr4(const half* qkvg, const half* bias, int biasStride,
                       __nv_bfloat16* out, int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream);
#endif

#if LF_AF2_FLASH16_RR6_SM12
bool readyRr6(int cc);
void launchBiasHalfRr6(bool nogate, const half* qkvg, const half* bias, int biasStride,
                       half* out, int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream);
void launchBiasBf16Rr6(const half* qkvg, const half* bias, int biasStride,
                       __nv_bfloat16* out, int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream);
#endif
#else
inline bool ready(int) { return false; }
inline void launchBiasHalf(bool, const half*, const half*, int, half*, int, int, float, size_t,
                           size_t, size_t, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchBiasHalf"); }
inline void launchBiasBf16(const half*, const half*, int, __nv_bfloat16*, int, int, float, size_t,
                           size_t, size_t, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchBiasBf16"); }
inline void launchNoBiasBf16(const half*, __nv_bfloat16*, int, int, float, size_t,
                             size_t, size_t, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchNoBiasBf16"); }
inline void launchNoBiasHalf(const half*, half*, int, int, float, size_t,
                             size_t, size_t, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchNoBiasHalf"); }
#if LF_AF2_FLASH16_RR4_SM12
inline bool readyRr4(int) { return false; }
inline void launchBiasHalfRr4(bool, const half*, const half*, int, half*, int, int, float, size_t,
                              size_t, size_t, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchBiasHalfRr4"); }
inline void launchBiasBf16Rr4(const half*, const half*, int, __nv_bfloat16*, int, int, float, size_t,
                              size_t, size_t, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchBiasBf16Rr4"); }
#endif
#if LF_AF2_FLASH16_RR6_SM12
inline bool readyRr6(int) { return false; }
inline void launchBiasHalfRr6(bool, const half*, const half*, int, half*, int, int, float, size_t,
                              size_t, size_t, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchBiasHalfRr6"); }
inline void launchBiasBf16Rr6(const half*, const half*, int, __nv_bfloat16*, int, int, float, size_t,
                              size_t, size_t, size_t, size_t, int, cudaStream_t) { lfOmittedUnit("launchBiasBf16Rr6"); }
#endif
#endif

}  // namespace af2flash16
#endif
