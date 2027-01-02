// ESMFold2's work around its trunk blocks, once a pass, on Hopper (pass90_tu.cu): what the unit offers ef2.cu.
#pragma once
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
#include <cstdio>
#include <cstdlib>
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#ifndef LF_EF2_PWA90_BM384
#define LF_EF2_PWA90_BM384 0
#endif
#if LF_EF2_PWA90_BM384 != 0 && LF_EF2_PWA90_BM384 != 1
#error "LF_EF2_PWA90_BM384 must be 0 or 1"
#endif
namespace pass90 {
struct Weights { const float *scale, *offset; const half *v, *g, *out; };       // the LayerNorm's; the three projections, packed
#if LF_EF2_PWA90_BM384
inline bool wide(int) { return false; }      // all active kernels (ResV16_K<2,2>, ResV16WsK<128,4>, Stream16WsBm384K) use 128-row tmW
#else
inline bool wide(int n) { const int k = (n + 63) / 64; return k > 5 && k <= 10; }      // tmW's boxes: 256 rows, else 128 (msapwa90.cuh)
#endif
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BUILD_NO_H90_ATTN
inline void pack(const float*, const float*, const float*, half*, half*, half*, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void run(__nv_bfloat16*, const Weights&, const CUtensorMap&, const CUtensorMap&, half*, half*, half*,
                int, int, int, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void packProjection(const half*, half*, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void recycle(const __nv_bfloat16*, const __nv_bfloat16*, const float*, const float*, const half*, const float*,
                    __nv_bfloat16*, size_t, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void recycle(const __nv_bfloat16*, const float*, const float*, const float*, const half*, const float*,
                    __nv_bfloat16*, size_t, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void dropoutScaled(const float*, __nv_bfloat16*, size_t, float, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
inline void dropout(const __nv_bfloat16*, __nv_bfloat16*, size_t, float, uint64_t, uint64_t, cudaStream_t) { std::fprintf(stderr, "%s requires an sm_90a image\n", __func__); std::exit(1); }
#else
void pack(const float* value, const float* gate, const float* output, half* v, half* g, half* out, cudaStream_t s);   // [128][128] each
// rows [S][n][128] of m averaged over the pair weights tmW's planes hold and added back: v, sig, out are [S][n][128] of scratch (v to nPad)
void run(__nv_bfloat16* m, const Weights& w, const CUtensorMap& tmW, const CUtensorMap& tmV, half* v, half* sig, half* out,
         int S, int n, int nPad, cudaStream_t s);
// The recycle's step over pairs [rows][256], z bf16: z = decay * z + projection(LayerNorm(lm + zInit)); W the projection packed by packProjection
void packProjection(const half* w, half* packed, cudaStream_t s);        // [256 in][256 out]
void recycle(const __nv_bfloat16* lm, const __nv_bfloat16* zInit, const float* scale, const float* offset, const half* W, const float* decay,
             __nv_bfloat16* z, size_t rows, cudaStream_t s);
void recycle(const __nv_bfloat16* lm, const float* zInit, const float* scale, const float* offset, const half* W, const float* decay,
             __nv_bfloat16* z, size_t rows, cudaStream_t s);
// in / (1 - p) as bf16, once a fold; and a pass's dropout of it (n a multiple of 256)
void dropoutScaled(const float* in, __nv_bfloat16* out, size_t n, float p, cudaStream_t s);
void dropout(const __nv_bfloat16* scaled, __nv_bfloat16* out, size_t n, float p, uint64_t seed, uint64_t stream, cudaStream_t s);
#endif
}  // namespace pass90
