// ef2trans12_bm128.h - Blackwell (sm_120a / sm_121a) BM=128 single-pass
// zero-scratch C=256 SwiGLU pair transition for cf-ef2 (full ESMFold2 and ESMFold2-Fast).
//
// Default ON on 188-SM class (LF_EF2_TRANS12_BM128=1, MIN_SMS=180); opt-out -DLF_EF2_TRANS12_BM128=0: compiles an empty TU with zero symbols, zero getenv(),
// and zero SASS diff. When compiled with -DLF_EF2_TRANS12_BM128=1 -DLF_EF2_TRANS12_BM128_TEST_ENV=1,
// runtime env LF_EF2_TRANS12_BM128=0 restores the stock path.
#pragma once

#ifndef LF_EF2_TRANS12_BM128
#define LF_EF2_TRANS12_BM128 1
#endif
#if LF_EF2_TRANS12_BM128 != 0 && LF_EF2_TRANS12_BM128 != 1
#error "LF_EF2_TRANS12_BM128 must be 0 or 1"
#endif

// 1: read LF_EF2_TRANS12_BM128 environment kill-switch (A/B testing); 0: zero getenv() calls.
#ifndef LF_EF2_TRANS12_BM128_TEST_ENV
#define LF_EF2_TRANS12_BM128_TEST_ENV 0
#endif
#if LF_EF2_TRANS12_BM128_TEST_ENV != 0 && LF_EF2_TRANS12_BM128_TEST_ENV != 1
#error "LF_EF2_TRANS12_BM128_TEST_ENV must be 0 or 1"
#endif

// Default SM floor targets the 188-SM RTX PRO 6000 class; override to test smaller Blackwell SKUs.
#ifndef LF_EF2_TRANS12_BM128_MIN_SMS
#define LF_EF2_TRANS12_BM128_MIN_SMS 180
#endif
#if LF_EF2_TRANS12_BM128_MIN_SMS < 0
#error "LF_EF2_TRANS12_BM128_MIN_SMS must be >= 0"
#endif

// Minimum row count for BM=128 (1 CTA/SM, 8 warps): >=16384 rows guarantees >=128 CTAs (L>=128).
#ifndef LF_EF2_TRANS12_BM128_MIN_ROWS
#define LF_EF2_TRANS12_BM128_MIN_ROWS 16384
#endif
#if LF_EF2_TRANS12_BM128_MIN_ROWS < 128
#error "LF_EF2_TRANS12_BM128_MIN_ROWS must be >= 128"
#endif

#if LF_EF2_TRANS12_BM128
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace ef2tr12bm128 {

constexpr int C_WIDTH = 256;
constexpr int BM = 128;
// 3 * 16,384 (W TMA ring: 2x128x64 per stage) + 4 * 128 * 64 (sX) + 128 * 64 (sH) + 48 (6 mbarriers) + 512 (512B align)
constexpr size_t SMEM = 90672;

#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
inline bool ready(cudaStream_t = nullptr) { return false; }
inline bool encodeTmaPair(const __nv_fp8_e4m3*, const __nv_fp8_e4m3*, int, CUtensorMap&, CUtensorMap&) { return false; }
inline bool launchExact(const CUtensorMap&, const CUtensorMap&, float, float,
                        __nv_bfloat16*, const float*, const float*,
                        size_t, int, cudaStream_t) { return false; }
inline bool launchFast(const CUtensorMap&, const CUtensorMap&, float, float,
                       __nv_bfloat16*, const float*, const float*,
                       size_t, int, unsigned*, cudaStream_t) { return false; }
#else
bool ready(cudaStream_t stream = nullptr);

// Encodes SWIZZLE_64B 2D TMA descriptors directly over trunk.cuh's existing w1q [I/64*128][256]
// and w8 [256][I] E4M3 buffers (zero extra device memory, zero libcuda.so link).
bool encodeTmaPair(const __nv_fp8_e4m3* w1, const __nv_fp8_e4m3* w2, int I,
                   CUtensorMap& tmW1, CUtensorMap& tmW2);

// Single-pass replacement for tf8::transitionUpF8K<__nv_bfloat16, false> + fp8GemmTN (CUDA_R_16BF, beta=1):
// 0-BYTE exact where cuBLASLt uses the same K-reduction order (e.g. L=247), FP8/BF16 reduction rounding at larger P.
bool launchExact(const CUtensorMap& tmW1, const CUtensorMap& tmW2,
                 float invS1, float invS2,
                 __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                 size_t rows, int I, cudaStream_t stream);

// 0-BYTE exact to ESMFold2-Fast's ef2tr12::ef2Trans1PE8_64_8WK (with identical non-finite *ovf traps).
bool launchFast(const CUtensorMap& tmW1, const CUtensorMap& tmW2,
                float invS1, float invS2,
                __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                size_t rows, int I, unsigned* ovf, cudaStream_t stream);
#endif

}  // namespace ef2tr12bm128
#endif
