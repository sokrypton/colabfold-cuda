// triin8_12.h - Blackwell (sm_120a / sm_121a) row-stationary single-pass MXFP8 Triangle Input
// for RFD4-Proteina (C=384, H=256; FP16 a, b, t2 outputs, centered FP32 LayerNorm prologue).
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_RFD4P_TRIIN8
#define LF_RFD4P_TRIIN8 0
#endif
#ifndef LF_RFD4P_TRIIN8_MX8_96
#define LF_RFD4P_TRIIN8_MX8_96 0
#endif
#if LF_RFD4P_TRIIN8_MX8_96 < 0 || LF_RFD4P_TRIIN8_MX8_96 > 1
#error "LF_RFD4P_TRIIN8_MX8_96 must be 0 or 1"
#endif
#ifndef LF_RFD4P_PAIRTR_3C_SM12
#define LF_RFD4P_PAIRTR_3C_SM12 0
#endif
#ifndef LF_RFD4P_T2_U8_SM12
#define LF_RFD4P_T2_U8_SM12 0
#endif
#ifndef LF_RFD4P_CONTR_FP8_SM12
#define LF_RFD4P_CONTR_FP8_SM12 0
#endif
#ifndef LF_RFD4P_TRIIN8_NVF4_SM12
#define LF_RFD4P_TRIIN8_NVF4_SM12 0
#endif
#if LF_RFD4P_TRIIN8_NVF4_SM12
#include <cublasLt.h>
#endif
#if LF_RFD4P_TRIIN8_NVF4_SM12 < 0 || LF_RFD4P_TRIIN8_NVF4_SM12 > 1
#error "LF_RFD4P_TRIIN8_NVF4_SM12 must be 0 or 1"
#endif
#if LF_RFD4P_TRIIN8_NVF4_SM12 && (!LF_RFD4P_TRIIN8 || !LF_RFD4P_T2_U8_SM12 || !LF_RFD4P_CONTR_FP8_SM12)
#error "LF_RFD4P_TRIIN8_NVF4_SM12 requires LF_RFD4P_TRIIN8=1, LF_RFD4P_T2_U8_SM12=1, and LF_RFD4P_CONTR_FP8_SM12>0"
#endif

namespace rfd4p {
namespace triin8_12 {

inline constexpr int C_DIM = 384;
inline constexpr int H_DIM = 256;
inline constexpr int NK64 = C_DIM / 64;          // 6
inline constexpr int NAB_T = (4 * H_DIM) / 128;  // 8 tiles of [Wp(16), Wg(16)] x 4 warps
inline constexpr int NT2_T = C_DIM / 128;        // 3 tiles of linear_g
inline constexpr int NTOT_T = NAB_T + NT2_T;     // 11
inline constexpr int W_ROWS = NTOT_T * 128;      // 1,408

// BM=192, BN=128, 3x4 warps (384 thr), ST=3, 1 CTA/SM on sm_120a (101,376 B cap)
inline constexpr int BM = 192;
inline constexpr int BN = 128;
inline constexpr int ST = 3;
inline constexpr size_t B_BYTES = (size_t)BN * 64u;             // 8,192 B
inline constexpr size_t X_BYTES = (size_t)NK64 * BM * 64u;      // 73,728 B
inline constexpr size_t SMEM_BYTES = 512u + ST * B_BYTES + X_BYTES + (size_t)(2 * ST) * 8u; // 98,864 B

// Minimum padded pair count for BM=192 1-CTA/SM path (avoids underfilling 170 SMs at n=128).
inline constexpr size_t MIN_PAIRS = 32768u;

struct PackedW {
  uint8_t* w8 = nullptr;     // [1408, 384] E4M3
  uint16_t* sfW = nullptr;   // [11, 6, 128] packed UE8M0 (2 x uint8 per 64-K block)
  CUtensorMap tmW{};
#if LF_RFD4P_TRIIN8_NVF4_SM12
  uint8_t* wNvf4 = nullptr;  // packed NVFP4 E2M1 fragments + UE4M3 scales (304,128 B)
#endif
};

#if LF_RFD4P_TRIIN8_NVF4_SM12
// BM=64, BN=128, 4 warps (128 thr), 4 CTAs/SM (23,296 B <= 25,600 B cap on sm_120a)
inline constexpr int N_BM = 64;
inline constexpr size_t N_WFRAG_BYTES = (size_t)NTOT_T * NK64 * 4u * 64u * 16u;       // 270,336 B
inline constexpr size_t N_SFW_BYTES   = (size_t)NTOT_T * NK64 * BN * sizeof(uint32_t); // 33,792 B
inline constexpr size_t N_NVF4_W_BYTES = N_WFRAG_BYTES + N_SFW_BYTES;                 // 304,128 B
inline constexpr int N_SAB_CH_STRIDE = 72;                                             // 144 B (16B aligned)
inline constexpr size_t N_SMEM = (size_t)N_BM * (C_DIM / 2) + (size_t)NK64 * N_BM * sizeof(uint32_t);
inline constexpr size_t N_SMEM_SAB = N_SMEM + (size_t)(4 * 4 * 4 * N_SAB_CH_STRIDE) * sizeof(half) + 256u; // 23,296 B
#endif

// Runtime probe: validates sm_120a/121a SASS via 32-thread launch-bound probe, resolves TMA encoder,
// raises dynamic SMEM & sets MaxShared carveout. Safe on plain compute_120 PTX / non-Blackwell GPUs.
// When capturing=true, returns cached probe state only and declines if unprimed.
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
inline bool ready(bool = false) { return false; }
inline bool packWeights(const float*, const float*, const float*, const float*, const float*,
                        const float*, const float*, bool,
                        uint8_t*, uint16_t*, PackedW&, cudaStream_t) { return false; }
inline bool launch(const half*, const float*, const PackedW&,
                   half*, half*, half*,
                   size_t, size_t, const float2*, const float*, const float*,
                   unsigned, unsigned, cudaStream_t) { return false; }
#if LF_RFD4P_TRIIN8_NVF4_SM12
inline bool readyNvf4(bool = false) { return false; }
inline bool launchNvf4U8(const half*, const float*, const PackedW&,
                         uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                         size_t, size_t, const float2*, const float*, const float*,
                         unsigned, unsigned, int, int, float, bool, cudaStream_t) { return false; }
#endif
#else
bool ready(bool capturing = false);

// Packs [ap, ag, bp, bg, gl] FP32 weights + optional raw LN (g, b) into MXFP8 + TMA map on `stream`.
// Non-finite elements poison UE8M0 scale with 0xFF (NaN) instead of exiting.
bool packWeights(const float* ap, const float* ag, const float* bp, const float* bg, const float* gl,
                 const float* lnW, const float* lnB, bool raw,
                 uint8_t* w8, uint16_t* sfW, PackedW& out, cudaStream_t stream);

// Launches row-stationary single-pass MXFP8 triIn producing FP16 planes a[H][cs], b[H][cs], t2[pp][C].
bool launch(const half* X, const float* mask, const PackedW& pw,
            half* a, half* b, half* t2,
            size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
            unsigned gn, unsigned gnp, cudaStream_t stream);

#if LF_RFD4P_CONTR_FP8_SM12
bool launchF8(const half* X, const float* mask, const PackedW& pw,
              uint8_t* a8, uint8_t* b8, half* t2,
              size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
              unsigned gn, unsigned gnp, float abScale, bool transposeAB, cudaStream_t stream);
#endif
#if LF_RFD4P_T2_U8_SM12
bool launchF8U8(const half* X, const float* mask, const PackedW& pw,
                uint8_t* a8, uint8_t* b8, uint8_t* t2u8,
                size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
                unsigned gn, unsigned gnp, float abScale, bool transposeAB, cudaStream_t stream);
bool launchH16U8(const half* X, const float* mask, const PackedW& pw,
                 half* a, half* b, uint8_t* t2u8,
                 size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
                 unsigned gn, unsigned gnp, cudaStream_t stream);
#endif
#if LF_RFD4P_TRIIN8_NVF4_SM12
bool readyNvf4(bool capturing = false);
bool launchNvf4U8(const half* X, const float* mask, const PackedW& pw,
                  uint8_t* a4, uint8_t* sfA, uint8_t* b4, uint8_t* sfB, uint8_t* t2u8,
                  size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
                  unsigned gn, unsigned gnp, int nc, int kPad, float abScale, bool transposeAB, cudaStream_t stream);
#endif
#endif

#if LF_RFD4P_PAIRTR_3C_SM12
bool pt3c_launch(const uint8_t* norm8, half* z, const float2* st3, const float* lnW, const float* lnB,
                 const uint8_t* w1, const uint8_t* w2, const void* b1, const void* b2,
                 const float* pairMask, float s1, float s2, float hScale, size_t rows, int P, int H,
                 bool inlineLn, bool capturing, cudaStream_t stream);
void pt3c_clear_maps(int dev = -1);
#endif
}  // namespace triin8_12
}  // namespace rfd4p
