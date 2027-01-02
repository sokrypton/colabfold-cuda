// ef2mx8.h - Standalone Blackwell 0-BYTE MXFP8 unit-scale (kind::mxf8f6f4)
// acceleration for cf-ef2 (Cycle 015 M3):
//   1) mx8Tri12K: unit-scale (0x7F7F7F7Fu) triContractTN replacement for np > 512
//   2) triIn8K256Mxu: unit-scale (0x7F7F) copy of f8t::triIn8K256<4,2,1,3,PT,false>
//   3) transitionUpF8MxuK: unit-scale (0x7F7F) copy of tf8::transitionUpF8K<__nv_bfloat16,false>
//   4) ef2Trans1PE8_64_8WMxuK: unit-scale (0x7F7F) copy of ef2tr12::ef2Trans1PE8_64_8WK (6B ESMFold2-Fast)
//
// LF_EF2_MX8_SM12=1 selects the 170-SM GeForce RTX 5090 by default.
// OR the extension bits to add devices. They have no effect without the master switch.
#pragma once
#ifndef LF_EF2_MX8_SM12
#define LF_EF2_MX8_SM12 1
#endif
// 1 = sm_121a (GB10), 2 = other sm_120a GeForce, 4 = non-GeForce sm_120a.
#ifndef LF_EF2_MX8_SM12_EXT
#define LF_EF2_MX8_SM12_EXT 2
#endif
#if LF_EF2_MX8_SM12_EXT < 0 || LF_EF2_MX8_SM12_EXT > 7
#error "LF_EF2_MX8_SM12_EXT must be in 0..7"
#endif
#ifndef LF_EF2_MX8TRI12_TAIL
#define LF_EF2_MX8TRI12_TAIL 1
#endif
#if LF_EF2_MX8_SM12
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace ef2mx8 {
constexpr int READY_48K = 1 << 0;
constexpr int READY_72K = 1 << 1;
constexpr int READY_TRIIN = 1 << 2;
constexpr int READY_TRANS = 1 << 3;
constexpr int READY_EF2TR12 = 1 << 4;

// Device eligibility only. initMask also checks the native image and shared memory.
// Cached per device outside CUDA graph capture.
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
inline bool geforce12() { return false; }
inline int initMask(cudaStream_t = nullptr) { return 0; }
inline void warm(cudaStream_t = nullptr) { /* warm-up only */ }
inline int triPadLp(int L, cudaStream_t = nullptr) { return (L + 15) / 16 * 16; }
inline bool launchTriContract(int, int, size_t, int, size_t, int, float,
                              const void*, const void*, __nv_bfloat16*, cudaStream_t) { return false; }
inline bool launchTriIn8_256(bool, const float*, const float*,
                             const float*, const float*,
                             const __nv_fp8_e4m3*, float,
                             __nv_fp8_e4m3*, __nv_fp8_e4m3*, __nv_fp8_e4m3*,
                             int, int, size_t,
                             int, int, int, size_t, bool, int, int,
                             cudaStream_t) { return false; }
inline bool launchTransitionUpF8(const float*, const float*, const float*,
                                 const __nv_fp8_e4m3*, float,
                                 __nv_fp8_e4m3*, size_t, int,
                                 cudaStream_t) { return false; }
inline bool launchEf2Trans1P(const CUtensorMap&, const CUtensorMap&,
                             float, float,
                             __nv_bfloat16*, const float*, const float*,
                             size_t, int, unsigned*, cudaStream_t) { return false; }
#else
bool geforce12();
int initMask(cudaStream_t stream = nullptr);
void warm(cudaStream_t stream = nullptr);

// Returns 64-aligned Lp with READY_48K for 640 <= L <= 65472 (avoids ldA % 64 != 0 thrash cliff
// in mx8Tri12K while keeping np == ld == Lp and 0-BYTE exactness); else (L + 15) / 16 * 16.
int triPadLp(int L, cudaStream_t stream = nullptr);

// Unit-scale MXFP8 triContractTN (matches col-major fp8GemmTN for np > 512).
bool launchTriContract(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                       const void* a, const void* b, __nv_bfloat16* p, cudaStream_t stream);

// Unit-scale MXFP8 triIn8K256<4,2,1,3,PT,false> (0-BYTE exact to f8t::triIn8K256 TILES4).
bool launchTriIn8_256(bool pairBf16, const float* pair, const float* mask,
                      const float* lnScale, const float* lnOffset,
                      const __nv_fp8_e4m3* Wt8, float alpha,
                      __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, __nv_fp8_e4m3* t2,
                      int n, int np, size_t cs,
                      int ri0, int rJ, int rj0, size_t rsize, bool rT, int rab0, int rab1,
                      cudaStream_t stream);

// Unit-scale MXFP8 transitionUpF8K<__nv_bfloat16,false> (0-BYTE exact to tf8::transitionUpF8K).
bool launchTransitionUpF8(const float* x, const float* lnScale, const float* lnOffset,
                          const __nv_fp8_e4m3* W1f8, float invS,
                          __nv_fp8_e4m3* gated, size_t rows, int I,
                          cudaStream_t stream);

// Unit-scale MXFP8 ef2Trans1PE8_64_8WK (0-BYTE exact to ef2tr12::ef2Trans1PE8_64_8WK, 6B ESMFold2-Fast #1 kernel).
bool launchEf2Trans1P(const CUtensorMap& tmW1, const CUtensorMap& tmW2,
                      float invS1, float invS2,
                      __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                      size_t rows, int I, unsigned* ovf, cudaStream_t stream);
#endif
}  // namespace ef2mx8
#endif
