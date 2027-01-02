// opmin90.h - Default-OFF Hopper sm_90a WGMMA fused OPM input kernel (separate TU opmin90_tu.cu).
// Fuses LayerNorm<128, bf16> + 128->64 projection + mask + FP8/FP16 output split with exact FP16 rounding.
#pragma once

#ifndef LF_EF2_OPMIN90
#define LF_EF2_OPMIN90 0
#endif
#if LF_EF2_OPMIN90 != 0 && LF_EF2_OPMIN90 != 1
#error "LF_EF2_OPMIN90 must be 0 or 1"
#endif

#if LF_EF2_OPMIN90
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace opmin90 {
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline bool available(cudaStream_t) { return false; }
inline bool packW(const float*, half*, cudaStream_t) { return false; }
inline bool launchE8(const __nv_bfloat16*, const float*, const float*, const float*,
                     const half*, uint8_t*, uint8_t*, int, int, float, cudaStream_t) { return false; }
inline bool launchF16(const __nv_bfloat16*, const float*, const float*, const float*,
                      const half*, half*, half*, int, int, float, cudaStream_t) { return false; }
#else
bool available(cudaStream_t stream);
bool packW(const float* W, half* Wsw, cudaStream_t stream);
bool launchE8(const __nv_bfloat16* m, const float* gamma, const float* beta, const float* mask,
              const half* Wsw, uint8_t* a, uint8_t* b, int S, int T, float opmSc, cudaStream_t stream);
bool launchF16(const __nv_bfloat16* m, const float* gamma, const float* beta, const float* mask,
               const half* Wsw, half* a, half* b, int S, int T, float opmSc, cudaStream_t stream);
#endif
}  // namespace opmin90
#endif
