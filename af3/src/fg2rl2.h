// fg2rl2.h - Ada (sm_89, n >= 512), GeForce Blackwell (sm_120, at least 256 CTAs), and opt-in Ampere (sm_80 n >= 768, sm_86 n >= 512) L2-tiled 32-wide FP16-accum grid attention.
// Separate translation unit (fg2rl2_tu.cu); LF_FG2R_L2_SM12=0, LF_FG2R_L2_SM89=0, LF_FG2R_L2_SM80=0, and LF_FG2R_L2_SM86=0 must all be set to compile it out.
// Uses standard sm_80+ mma.sync.f16.f16 + cp.async + ldmatrix (no sm_120a PTX required).
// Not launched on sm_121 (on a GB10 only mode 2 was timed, and it gained nothing).
//
// Scope control:
//   Set all four LF_FG2R_L2_SMxx switches to zero to compile out the TU.
//   LF_FG2R_L2_SM86 uses the three-stage layout only. SM12 mode 2 keeps the previous sm_86 path.
//   -DLF_FG2R_L2_SM12=1 : 128x2 BK=32 swizzled Bias, 2 CTAs/SM (32 KB SMEM, 8wx2=16w/SM, 0 spills, -23.6% @ L=1400 / -17.6% @ L=400)
//   -DLF_FG2R_L2_SM12=2 : 192x2 BK=48, 1 CTA/SM (66 KB SMEM, 12w, 0 spills, -13.1% @ L=1400 / -2.9% @ L=400, 0-ulp SHA-256 bit-exact!)
#pragma once
#include "wide_f8_sm12.h"
// #2507, eight dense BF16 heads at 256-1024 tokens. 0 keeps the old order,
// 1 tries heads first on all Ada cards, 2 selects only 128-SM Ada (RTX 4090).
#ifndef LF_GRID_HEADS_ADA
#define LF_GRID_HEADS_ADA 2
#endif
#if LF_GRID_HEADS_ADA < 0 || LF_GRID_HEADS_ADA > 2
#error "LF_GRID_HEADS_ADA must be 0, 1 or 2"
#endif
#if LF_GRID_HEADS_ADA == 2
#include <cuda_runtime.h>
#include <cstddef>
#endif
namespace fg2rl2 {
// A negative sw already means heads first. Reserve -2 for the eight-head
// specialization in auto mode. Preserve explicit swizzles, including -1.
constexpr int ADA_HEADS_SW = LF_GRID_HEADS_ADA == 2 ? -2 : 0;
#if LF_GRID_HEADS_ADA == 2
inline int adaHeadOrder(int sw, int heads, size_t posStride) {
  if (sw != 0 || heads != 8 || posStride != 1024) return sw;
  // A process may use both a 4090 and an L40S. Cache only the current ordinal.
  static thread_local int last = -1;
  static thread_local bool use = false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return sw;
  if (dev != last) {
    int sms = 0, major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return sw;
    if (sms == 128 &&
        (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
         cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)) return sw;
    use = sms == 128 && major == 8 && minor == 9;
    last = dev;
  }
  return use ? ADA_HEADS_SW : sw;
}
#endif
}  // namespace fg2rl2
#ifndef LF_FG2R_L2_SM12
#define LF_FG2R_L2_SM12 1
#endif
// (sm_12x mode 1: 3-stage unrolled ring, hoisted integer offsets, peeled first/last tiles,
// cached hn and exact round-down FP16 SPEC thresholds, 0 B spills; --define=LF_FG2RL2_ST3_SM12=0 restores stock 2-stage)
#ifndef LF_FG2RL2_ST3_SM12
#define LF_FG2RL2_ST3_SM12 1
#endif
// Opt-in 1-CTA/SM RR=4 3-stage (512 threads = 16 warps/SM, 72 KB SMEM -> +24 KB L1 vs 2x48 KB, 0 B spills, 0-ULP bit-exact):
// halves Bias reads (8 KB shared across 4 rows vs 2) and cuts cp.async issue count 4 -> 3/thread (1 K + 1 V + 1 B).
#ifndef LF_FG2RL2_RR4_SM12
#define LF_FG2RL2_RR4_SM12 0
#endif
#ifndef LF_MOL1_F8L128_SM12
#define LF_MOL1_F8L128_SM12 0
#endif
#if LF_MOL1_F8L128_SM12 != 0 && LF_MOL1_F8L128_SM12 != 1
#error "LF_MOL1_F8L128_SM12 must be 0 or 1"
#endif
#ifndef LF_FG2RL2_RR4_MIN_N
#define LF_FG2RL2_RR4_MIN_N 900
#endif
#ifndef LF_FG2RL2_ST3_SM89
#define LF_FG2RL2_ST3_SM89 1
#endif
// (Ada, 512 tokens and up: on with LF_FA2_A16_SM89)
#ifndef LF_FG2R_L2_SM89
#define LF_FG2R_L2_SM89 1
#endif
// Opt-in Ampere sm_80 3-stage 48 KB L2-tiled D=32 grid attention (0=off default, 1=sm_80).
#ifndef LF_FG2R_L2_SM80
#define LF_FG2R_L2_SM80 0
#endif
#if LF_FG2R_L2_SM80 != 0 && LF_FG2R_L2_SM80 != 1
#error "LF_FG2R_L2_SM80 must be 0 or 1"
#endif
#ifndef LF_FG2R_L2_SM80_MIN_N
#define LF_FG2R_L2_SM80_MIN_N 768
#endif
#if LF_FG2R_L2_SM80_MIN_N < 0
#error "LF_FG2R_L2_SM80_MIN_N must be >= 0"
#endif
// Opt-in Ampere sm_86 3-stage 48 KB L2-tiled D=32 grid attention (0=off default, 1=sm_86).
// Dense level 2, 84-SM Ampere, eight bits. Bit 0: OpenBind-0. Bit 1: Mol-1.
// Explicit LF_FG2R_L2_SM86=0 or 1 keeps the previous manual behavior.
#ifndef LF_FG2R_L2_SM86_MODELS
#define LF_FG2R_L2_SM86_MODELS 0
#endif
#if LF_FG2R_L2_SM86_MODELS < 0 || LF_FG2R_L2_SM86_MODELS > 3
#error "LF_FG2R_L2_SM86_MODELS must be 0..3"
#endif
#ifndef LF_FG2R_L2_SM86
#define LF_FG2R_L2_SM86 (LF_FG2R_L2_SM86_MODELS != 0)
#define LF_FG2R_L2_SM86_AUTO LF_FG2R_L2_SM86
#else
#define LF_FG2R_L2_SM86_AUTO 0
#endif
#if LF_FG2R_L2_SM86 != 0 && LF_FG2R_L2_SM86 != 1
#error "LF_FG2R_L2_SM86 must be 0 or 1"
#endif
#ifndef LF_FG2R_L2_SM86_MIN_N
#define LF_FG2R_L2_SM86_MIN_N 512
#endif
#if LF_FG2R_L2_SM86_MIN_N < 0
#error "LF_FG2R_L2_SM86_MIN_N must be >= 0"
#endif
#ifndef LF_SEER_SM89
#define LF_SEER_SM89 0
#endif
#ifndef LF_SEER_SM89_WIDE
#define LF_SEER_SM89_WIDE 0
#endif
#if LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "deadqk.h"
#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
#include <cstdio>
#include <cstdlib>
#endif

namespace fg2rl2 {
constexpr int WARPS = (LF_FG2R_L2_SM12 == 2) ? 6 : 4;
constexpr int MT = 2;
constexpr int BK = (LF_FG2R_L2_SM12 == 2) ? 48 : 32;
constexpr int RR = 2;
constexpr int MINB = (LF_FG2R_L2_SM12 == 2) ? 1 : 2;                 // mode 1: 2 CTAs/SM (48 KB x 2 = 96 KB, 16w/SM)
constexpr bool SWZ_BIAS = (LF_FG2R_L2_SM12 != 2);
constexpr int BQ = 16 * MT * WARPS;                                  // 128 (mode 1) or 192 (mode 2) queries/CTA
constexpr int LDB = SWZ_BIAS ? BK : (BK + 8);
constexpr size_t STAGE = (size_t)RR * 2 * BK * 32 * 2 + (size_t)BQ * LDB * 2;
constexpr bool ST3_SM12 = (LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_ST3_SM12);
constexpr bool ST3_SM89 = (LF_FG2R_L2_SM12 != 2 && LF_FG2R_L2_SM89 && LF_FG2RL2_ST3_SM89);
constexpr bool ST3_SM80 = (LF_FG2R_L2_SM12 != 2 && LF_FG2R_L2_SM80 != 0);
constexpr bool ST3_SM86 = (LF_FG2R_L2_SM12 != 2 && LF_FG2R_L2_SM86 != 0);
constexpr size_t SMEM = (ST3_SM12 || ST3_SM89 || ST3_SM80 || ST3_SM86) ? (3 * STAGE) : (2 * STAGE);

#if defined(LF_BUILD_NO_SM8X_120) && LF_BUILD_NO_SM8X_120
inline bool ready(int) { return false; }
inline void launchHalf(bool, const half*, const half*, int, half*,
                       int, int, float, const float*, size_t,
                       size_t, size_t, size_t, size_t,
                       int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchHalf called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchBf16(const half*, const half*, int, __nv_bfloat16*,
                       int, int, float, const float*, size_t,
                       size_t, size_t, size_t, size_t,
                       int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchBf16 called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#if LF_DEAD_QK_HEADS
inline void launchHalfLive(bool, const half*, const half*, int, half*,
                           int, int, int, float, const float*, size_t,
                           size_t, size_t, size_t, size_t,
                           int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchHalfLive called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchBf16Live(const half*, const half*, int, __nv_bfloat16*,
                           int, int, int, float, const float*, size_t,
                           size_t, size_t, size_t, size_t,
                           int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchBf16Live called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#endif
#if LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
constexpr int RR4 = 4;
constexpr size_t STAGE_RR4 = (size_t)RR4 * 2 * BK * 32 * 2 + (size_t)BQ * LDB * 2;
constexpr size_t SMEM_RR4 = 3 * STAGE_RR4;
static_assert(SMEM_RR4 == 73728 && SMEM_RR4 + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");
static_assert((size_t)WARPS * RR4 * 16 * 64 <= SMEM_RR4, "epilogue Os fits stages");
inline bool readyRR4() { return false; }
inline void launchHalfRR4(bool, const half*, const half*, int, half*,
                          int, int, float, const float*, size_t,
                          size_t, size_t, size_t, size_t,
                          int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchHalfRR4 called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchBf16RR4(const half*, const half*, int, __nv_bfloat16*,
                          int, int, float, const float*, size_t,
                          size_t, size_t, size_t, size_t,
                          int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchBf16RR4 called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#if LF_DEAD_QK_HEADS
inline void launchHalfRR4Live(bool, const half*, const half*, int, half*,
                              int, int, int, float, const float*, size_t,
                              size_t, size_t, size_t, size_t,
                              int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchHalfRR4Live called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchBf16RR4Live(const half*, const half*, int, __nv_bfloat16*,
                              int, int, int, float, const float*, size_t,
                              size_t, size_t, size_t, size_t,
                              int, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchBf16RR4Live called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#endif
#if LF_MOL1_F8L128_SM12 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
inline bool readyF8RR4(cudaStream_t) { return false; }
inline bool launchBf16F8RR4(const half*, const uint8_t*, const uint8_t*, const uint8_t*,
                            const half*, int, __nv_bfloat16*, int, int, int,
                            size_t, int, size_t, size_t, unsigned*, cudaStream_t) { return false; }
#endif
#endif
#if LF_SEER_SM89 && LF_SEER_SM89_WIDE && LF_FG2R_L2_SM89
inline bool readySparse(int) { return false; }
inline void launchHalfSparse(bool, const half*, const half*, int, half*,
                             int, int, float, const float*, size_t,
                             size_t, size_t, size_t, size_t,
                             int, unsigned*, const uint64_t*, int, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchHalfSparse called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
inline void launchBf16Sparse(const half*, const half*, int, __nv_bfloat16*,
                             int, int, float, const float*, size_t,
                             size_t, size_t, size_t, size_t,
                             int, unsigned*, const uint64_t*, int, cudaStream_t) {
  std::fprintf(stderr, "Error: fg2rl2::launchBf16Sparse called in build without sm_8x/sm_120 kernels\n");
  std::abort();
}
#endif
#else

// Returns true iff native device code is present (ptxVersion == 80 && binaryVersion == 80 on sm_80, ptxVersion == 86 && binaryVersion == 86 on sm_86, ptxVersion == 89 on sm_89, >= 120 on sm_12x) and dynamic SMEM is configured
// for all 3 instantiations (<half, false>, <half, true>, <__nv_bfloat16, false>). Called once outside capture.
bool ready(int cc);

// If pvOvf is non-null, epilogue sets *pvOvf = 1u on non-normal-positive lsum or post-RNE overflow/Inf/NaN on live rows.
// Pass pvOvf = nullptr under PV_HACC_HOLD so --save-embeddings and --embeddings-only execute the identical kernel.
void launchHalf(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream);

void launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream);
#if LF_DEAD_QK_HEADS
void launchHalfLive(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                    int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, unsigned* pvOvf, cudaStream_t stream);

void launchBf16Live(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                    int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, unsigned* pvOvf, cudaStream_t stream);
#endif
#if LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
constexpr int RR4 = 4;
constexpr size_t STAGE_RR4 = (size_t)RR4 * 2 * BK * 32 * 2 + (size_t)BQ * LDB * 2;  // 24,576 B
constexpr size_t SMEM_RR4 = 3 * STAGE_RR4;                                           // 73,728 B (1 CTA/SM)
static_assert(SMEM_RR4 == 73728 && SMEM_RR4 + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");
static_assert((size_t)WARPS * RR4 * 16 * 64 <= SMEM_RR4, "epilogue Os fits stages");

bool readyRR4();

void launchHalfRR4(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* pvOvf, cudaStream_t stream);

void launchBf16RR4(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* pvOvf, cudaStream_t stream);
#if LF_DEAD_QK_HEADS
void launchHalfRR4Live(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                       int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* pvOvf, cudaStream_t stream);

void launchBf16RR4Live(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                       int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* pvOvf, cudaStream_t stream);
#endif
#if LF_MOL1_F8L128_SM12 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
bool readyF8RR4(cudaStream_t stream);
bool launchBf16F8RR4(const half* g16, const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8,
                     const half* bias, int biasStride, __nv_bfloat16* out, int n, int NK, int heads,
                     size_t rows, int sw, size_t outRowStride, size_t outPosStride,
                     unsigned* pvOvf, cudaStream_t stream);
#endif
#endif
#if LF_SEER_SM89 && LF_SEER_SM89_WIDE && LF_FG2R_L2_SM89
bool readySparse(int cc);
void launchHalfSparse(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                      int n, int heads, float scale, const float* qBias, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, unsigned* pvOvf, const uint64_t* itemMask, int T64, cudaStream_t stream);
void launchBf16Sparse(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                      int n, int heads, float scale, const float* qBias, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, unsigned* pvOvf, const uint64_t* itemMask, int T64, cudaStream_t stream);
#endif
#endif
}  // namespace fg2rl2
#endif
