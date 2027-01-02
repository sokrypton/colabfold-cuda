// sparsegrid80_s32.h - CuBeans-evolved sm_86 4-CTA/SM Wide Sparse Grid Attention & Fast Selector.
//
// Standalone translation unit (sparsegrid80_s32_tu.cu), gated strictly behind compile-time
// LF_SPARSE_GRID80_WIDE_S32 (default 0: compiled out, 0-byte diff when off).
// Bean v0.5.3 spec: af3/src/bean/sg80_wide_s32.bean
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(LF_BUILD_NO_SPARSEGRID80) && LF_BUILD_NO_SPARSEGRID80
#include <cstdio>
#include <cstdlib>
#endif

namespace sparsegrid80_s32 {

#if defined(LF_BUILD_NO_SPARSEGRID80) && LF_BUILD_NO_SPARSEGRID80
inline bool ready(int, int, int, int) { return false; }
inline bool useS32Flash() { return false; }
inline void launchPoolQk(const half*, float*, float*, float*, float*,
                         int, int, int, int, int, int, cudaStream_t) {
  std::fprintf(stderr, "Error: sparsegrid80_s32::launchPoolQk called in build without sm_8x kernels\n");
  std::abort();
}
inline bool launchTopK(const float*, const float*, const float*, const float*,
                       const float*, const float*, const float*, int32_t*,
                       int, int, int, int, int, float, cudaStream_t) { return false; }
inline bool launchFlashHalf(const half*, const half*, int, const int32_t*, half*,
                            int, int, float, size_t, size_t, size_t, size_t, size_t,
                            int, int, unsigned*, cudaStream_t) { return false; }
inline bool launchFlashBf16(const half*, const half*, int, const int32_t*, __nv_bfloat16*,
                            int, int, float, size_t, size_t, size_t, size_t, size_t,
                            int, int, unsigned*, cudaStream_t) { return false; }
#else
// Check kernel images and shared memory on SM80, SM86 and optionally SM89. Cache the current device.
// Must be called outside any CUDA Graph capture (invoked by sparsegrid80::wideReady()).
bool ready(int cc, int nkKeep, int nkLong, int hybExp);

// Returns true iff the calling thread's current device is sm_86 with s32 ready (capture-safe).
bool useS32Flash();

void launchPoolQk(
    const half* qkvg,
    float* q_mean_out, float* q_rad_out,
    float* k_mean_out, float* k_rad_out,
    int B, int N, int heads, int nqBlk, int nkBlk, int G,
    cudaStream_t stream);

bool launchTopK(
    const float* Q_blk, const float* q_rad,
    const float* K_blk, const float* k_rad,
    const float* b_lse, const float* b_mean, const float* b_pmass,
    int32_t* BlkIdx,
    int heads, int nqBlk, int nkBlk, int G, int nkKeep, float scale,
    cudaStream_t stream);

bool launchFlashHalf(
    const half* qkvg, const half* bias, int biasStride,
    const int32_t* BlkIdx, half* out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    int nkKeep, int hybExp, unsigned* pvOvf, cudaStream_t stream);

bool launchFlashBf16(
    const half* qkvg, const half* bias, int biasStride,
    const int32_t* BlkIdx, __nv_bfloat16* out,
    int n, int heads, float scale,
    size_t rowsTotal, size_t rowStride, size_t posStride,
    size_t outRowStride, size_t outPosStride,
    int nkKeep, int hybExp, unsigned* pvOvf, cudaStream_t stream);
#endif

}  // namespace sparsegrid80_s32
