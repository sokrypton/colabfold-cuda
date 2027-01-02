// af2flash8_12.h - Blackwell and opt-in Ada 2-CTA/SM RR=4 FP32-accum FP8 pair attention for AlphaFold 2 (cf-af2).
// Separate translation unit (af2flash8_12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_FLASH8_12=0 restores stock SASS bit-exact.
//   - WARPS=2, MT=2, RR=4 (BQ=64, BK=64, D=32, 256 threads/CTA, 49,152 B SMEM -> 2 CTAs/SM = 16 warps/SM).
//   - Hoisted unpredicated cp.async loads, swizzled bank-conflict-free Bs[64][64], single-pass HMAX2 SPEC check,
//     on-the-fly E4M3 P packing (<=128 regs, 0 B stack/spills), and swizzled half epilogue.
//   - 0-ULP bit-exact to stock flash8<2, 64, 2, 3, SPEC=true, NOGATE=true> (Q8=true, vtDone=true).
// Set -DLF_AF2_FLASH8_12=0 for 0-diff opt-out.
#pragma once
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
#include <cstdio>
#include <cstdlib>
#endif
#ifndef LF_AF2_FLASH8_12
#define LF_AF2_FLASH8_12 1
#endif
#ifndef LF_AF2_FLASH8_128_SM12
#define LF_AF2_FLASH8_128_SM12 0
#endif
#if LF_AF2_FLASH8_128_SM12 < 0 || LF_AF2_FLASH8_128_SM12 > 1
#error "LF_AF2_FLASH8_128_SM12 must be 0 or 1"
#endif
#ifndef LF_AF2_FLASH8_RR6_SM12
// The automatic path is limited to 170-SM and 188-SM SM120 by readyRR6. Keep
// the older 128-row override and explicit RR6=0/1 builds working as before.
#define LF_AF2_FLASH8_RR6_SM12 (!LF_AF2_FLASH8_128_SM12)
namespace af2flash8 { constexpr bool RR6_AUTO = true; }
#else
namespace af2flash8 { constexpr bool RR6_AUTO = false; }
#endif
#if LF_AF2_FLASH8_RR6_SM12 != 0 && LF_AF2_FLASH8_RR6_SM12 != 1
#error "LF_AF2_FLASH8_RR6_SM12 must be 0 or 1"
#endif
#if !(defined(LF_AF2_FLASH8_12_NO_CUDA_HEADERS) && LF_AF2_FLASH8_12_NO_CUDA_HEADERS)
#include "af2grid12.h"  // shared Ada switch and kernel attribute checks
#include <cuda_fp16.h>
#endif
#include <climits>
#include <cstddef>
#include <cstdint>

namespace af2flash8 {
constexpr int D_HEAD  = 32;
constexpr int BQ      = 64;
constexpr int BK      = 64;
constexpr int RR      = 4;
constexpr size_t SMEM = (size_t)2 * (BQ * BK * 2 + RR * (BK * D_HEAD + D_HEAD * BK));  // 49,152 B (2 CTAs/SM in 100 KB)
#if LF_AF2_FLASH8_128_SM12
constexpr int BQ_128      = 128;
constexpr int MIN_N_128   = 800;
constexpr size_t SMEM_128 = (size_t)2 * (BQ_128 * BK * 2 + RR * (BK * D_HEAD + D_HEAD * BK));  // 65,536 B (1 CTA/SM = 16 warps/SM)
#endif
#if LF_AF2_FLASH8_RR6_SM12
constexpr int BQ_RR6      = 128;
constexpr int RR_RR6      = 6;
constexpr int WARPS_RR6   = 2;
constexpr int MT_RR6      = 4;
// At 800-832, 7 x 128 pads an extra 64 queries versus 13 x 64.
// Keep the measured 800 floor for explicit trials (including PTM).
constexpr int MIN_N_RR6   = RR6_AUTO ? 833 : 800;
constexpr size_t SMEM_RR6 = (size_t)2 * (BQ_RR6 * BK * 2 + RR_RR6 * (BK * D_HEAD + D_HEAD * BK));  // 81,920 B (1 CTA/SM = 12 warps/SM)
#endif

#if LF_AF2_FLASH8_12
struct LaunchGrid {
  unsigned x = 0;
  unsigned y = 0;
};

struct RunDims {
  int nk = 0;
  int sw = 0;
};

constexpr size_t maxValidRows(int heads, int rr = RR) {
  return (heads > 0 && rr > 0) ? (65535u / (size_t)heads) * (size_t)rr : 0u;
}

// Use the selected tile height for the grid. The dispatch gate still requires a valid RR=4 fallback.
constexpr bool computeGrid(int n, int heads, size_t rows, int bq, LaunchGrid& out, int rr = RR) {
  if (n <= 0 || rows == 0 || heads <= 0 || bq <= 0 || rr <= 0) return false;
  const size_t maxRows = maxValidRows(heads, rr);
  if (rows > maxRows) return false;
  const uint64_t gx = ((uint64_t)n + (uint64_t)bq - 1u) / (uint64_t)bq;
  const size_t gy = ((rows - 1u) / (size_t)rr + 1u) * (size_t)heads;
  out.x = (unsigned)gx;
  out.y = (unsigned)gy;
  return true;
}

// Pure host arithmetic bounds check for run(): guards grid.y size_t wraparound and signed int NK overflow.
constexpr bool validateRunDims(int n, int heads, size_t rows, int stride, RunDims& out) {
  if (n < 256 || heads != 4 || rows == 0 || stride < n || (stride & 7) != 0) return false;
  const size_t maxRows = maxValidRows(heads);
  if (rows > maxRows) return false;
  const uint64_t nk64 = (((uint64_t)n + 63u) / 64u) * 64u;
  if (nk64 > (uint64_t)INT_MAX) return false;
  out.nk = (int)nk64;
  out.sw = (n >= 3500) ? 4 : 0;
  return true;
}
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
inline bool ready(int cc) { return false; }
inline void launch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_89 or sm_120a/sm_121a image\n", __func__); std::exit(1); }
#if LF_AF2_FLASH8_128_SM12
inline bool ready128(int cc) { (void)cc; return false; }
inline void launch128(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1); }
#endif
#if LF_AF2_FLASH8_RR6_SM12
inline bool readyRR6(int cc) { (void)cc; return false; }
inline void launchRR6(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1); }
#endif
#else
bool ready(int cc);
void launch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream);
#if LF_AF2_FLASH8_128_SM12
bool ready128(int cc);
void launch128(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream);
#endif
#if LF_AF2_FLASH8_RR6_SM12
bool readyRR6(int cc);
void launchRR6(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream);
#endif
#endif
#endif
}  // namespace af2flash8
