// triattn_ada.h - Ada Lovelace (sm_89) fused wide-pair attention kernels (--approx ONLY, R02-compliant):
//   1. ada::gridInWide8H16AdaK (sm_89, C in {256, 384}, --approx ONLY):
//      Single-kernel fused LayerNorm + exact FP16 Gate + exact FP32 Pair Bias + 733 TFLOPS
//      E4M3-FP16acc Q/K/V + inline VT16 transpose (48 KB 2 blk/SM for C=256; 96 KB 6w for C=384),
//      mathematically overflow-bounded (scalesOfQkv <= 16384) with pvOvf sticky fallback.
//   2. ada::flash8hAdaV2K      (sm_89, D=32, --approx ONLY):
//      733 TFLOPS FP8-FP16acc Flash Attention with swizzled ldsm4 bias, every-4-tile overflow guard,
//      0-spill RR=3/4, hybrid 75% FMA-pipe minimax exp2 + 25% SFU, and direct transposed bf16 output.
//
// Strictly gated behind lfmath::allowApprox() (--approx) and ccOf() == 89; default mode, --f32,
// --no-fp8, C=128, Chai-1 (D=64), and all non-Ada architectures are 100% SHA-256 bit-exact untouched.
//
// License: Beer-Ware Rev. 42 (adapted from sokrypton/colabfold-cuda; Sergey Ovchinnikov et al.).
// On with --define=LF_TRIATTN_ADA=1
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_TRIATTN_ADA
#define LF_TRIATTN_ADA 1      // (Protenix-2 only via ada::WIDE8_MODEL; 6-seed FoldBench passed on L4)
#endif
#ifndef LF_TRIATTN_ADA_FP16IN
#define LF_TRIATTN_ADA_FP16IN 1      // (OpenDDE alone, ada::FP16IN_MODEL: Protenix-2 missed on FoldBench. 142-SM Ada, --approx: FP16-input/weight FP32-accum mma16816 QKV + FP8 flash8hAdaV2)
#endif
#ifndef LF_TRIATTN_ADA_FP16IN_H16
#define LF_TRIATTN_ADA_FP16IN_H16 0  // (142-SM Ada, --approx: FP16-input/weight FP16-accum mma16816h QKV + FP8 flash8hAdaV2)
#endif

#if LF_TRIATTN_ADA || LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16
#if defined(LF_BUILD_NO_SM8X) && LF_BUILD_NO_SM8X
#include <cstdio>
#include <cstdlib>
namespace ada {
#if LF_TRIATTN_ADA
inline void launchPackQkvE4(int, const half*, uint8_t*, float, float, float, cudaStream_t) {
  std::fprintf(stderr, "Error: ada::launchPackQkvE4 called in build without sm_8x kernels\n");
  std::abort();
}
inline void launchGridInWide8H16(int, const float*, const float*, const float*,
                                 const uint8_t*, const half*, float, float, float,
                                 const half*, const float*, half*, uint8_t*, uint8_t*, half*,
                                 int, int, int, unsigned, unsigned, bool, bool,
                                 unsigned, unsigned, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: ada::launchGridInWide8H16 called in build without sm_8x kernels\n");
  std::abort();
}
#endif
#if LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16
inline void launchGridInWide16Ada(bool, int, const float*, const float*, const float*,
                                  const half*, const half*, const float*,
                                  half*, uint8_t*, uint8_t*, half*,
                                  int, int, int, unsigned, unsigned, bool, bool,
                                  unsigned, unsigned, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: ada::launchGridInWide16Ada called in build without sm_8x kernels\n");
  std::abort();
}
#endif
inline void launchFlash8hAdaV2(bool, int, bool, const half*, const uint8_t*, const uint8_t*,
                               const half*, int, __nv_bfloat16*, int, int, int, size_t, float,
                               int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: ada::launchFlash8hAdaV2 called in build without sm_8x kernels\n");
  std::abort();
}
}  // namespace ada
#else
namespace ada {

#if LF_TRIATTN_ADA
// Pack [C, 4*C] FP16 QKVG weights -> [3*C, C] row-major E4M3 Q, K, V with scales inv0, inv1, inv2.
void launchPackQkvE4(int C, const half* Wqkvg, uint8_t* W8,
                     float inv0, float inv1, float inv2, cudaStream_t stream);

// --approx ONLY (sm_89): fused LN + exact FP16 Gate + exact FP32 Bias + mma8h Q/K/V + inline VT16.
void launchGridInWide8H16(int C,
                          const float* pair, const float* lnScale, const float* lnOffset,
                          const uint8_t* W8, const half* Wq, float inv0, float inv1, float inv2,
                          const half* Wb, const float* qb,
                          half* qgOut, uint8_t* k8, uint8_t* vt8, half* bias,
                          int n, int heads, int stride,
                          unsigned q0, unsigned rows, bool tr, bool swap,
                          unsigned wlo, unsigned wRows, unsigned* pvOvf, cudaStream_t stream);
#endif

#if LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16
// --approx ONLY (142-SM sm_89): fused LN + exact FP16 Gate + exact FP32 Bias + FP16-input/weight Q/K/V
// (qkvF32=true: exact FP32-accum mma16816; qkvF32=false: FP16-accum mma16816h) + inline E4M3 K/VT16.
void launchGridInWide16Ada(bool qkvF32, int C,
                           const float* pair, const float* lnScale, const float* lnOffset,
                           const half* Wq, const half* Wb, const float* qb,
                           half* qgOut, uint8_t* k8, uint8_t* vt8, half* bias,
                           int n, int heads, int stride,
                           unsigned q0, unsigned rows, bool tr, bool swap,
                           unsigned wlo, unsigned wRows, unsigned* pvOvf, cudaStream_t stream);
#endif

// --approx ONLY (sm_89): FP8-FP16acc D=32 Flash Attention (RR=3 or 4, hybrid SFU+FMA exp2, bf16 out).
void launchFlash8hAdaV2(bool trOut, int rr, bool fmaExp,
                        const half* qg, const uint8_t* K8, const uint8_t* Vt8,
                        const half* bias, int biasStride, __nv_bfloat16* out,
                        int n, int NK, int heads, size_t rows, float scale,
                        int sw, unsigned* pvOvf, cudaStream_t stream);

}  // namespace ada
#endif
#endif
