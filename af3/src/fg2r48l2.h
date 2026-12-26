// fg2r48l2.h - GeForce/Workstation Blackwell (sm_120 / sm_121, Ada sm_89-ready) 2-CTA/SM 42 KB
// 48-wide token diffusion attention (all AF3-family models: OpenDDE, Chai-1, Protenix-2, Mol-1,
// IntelliFold-2, OpenBind-0, Boltz-2, RF3; both uint8_t E4M3 x2 and half outputs).
// Separate translation unit (fg2r48l2_tu.cu) so af3.cu stays minimal and -DLF_FG2R48_L2_SM12=0
// restores stock SASS 100% bit-exact. Pure sm_80+/sm_89+ mma.sync + cp.async + ldmatrix (ZERO TMA).
//
// Scope control:
//   -DLF_FG2R48_L2_SM12=0 : compiled out (0 SASS diff vs stock)
//   -DLF_FG2R48_L2_SM12=1 : (default) exact FP32 P*V (R1_F32_48) in default/--no-fp8 on sm_120/sm_121
//                           and on sm_120 >176 SMs (PRO 6000) & sm_121 under --approx; 2x HMMA.F16 P*V
//                           (R1_A16_48) under --approx on sm_120 <=176 SMs (RTX 5090)
//   -DLF_FG2R48_L2_SM12=2 : exact FP32 P*V (R1_F32_48) everywhere (including --approx)
//   -DLF_FG2R48_L2_SM12=3 : enable R1_A16_48 under --approx on all sm_120 (including >176 SMs)
#pragma once
#ifndef LF_FG2R48_L2_SM12
#define LF_FG2R48_L2_SM12 1
#endif
#ifndef LF_FG2R48_L2_SM89
#define LF_FG2R48_L2_SM89 1
#endif
#if LF_FG2R48_L2_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace fg2r48l2 {
constexpr int D = 48;
constexpr int WARPS = 4;
constexpr int MT = 2;
constexpr int BQ = 16 * MT * WARPS;                                // 128 queries/CTA
constexpr int BK = 48;
constexpr int MINB = 2;                                            // 2 CTAs/SM = 8 warps/SM in 100 KB SMEM
constexpr size_t KV_BYTES = (size_t)BK * D * 2;                    // 4,608 B per matrix (K or V, zero pad)
constexpr size_t STAGE = 2 * KV_BYTES + (size_t)BQ * BK * 2;       // 21,504 B
constexpr size_t SMEM = 2 * STAGE;                                 // 43,008 B (42.0 KB)

// Returns true iff native sm_120/sm_121 device code is present (ptxVersion >= 120) and dynamic SMEM is
// configured for all 4 instantiations ({F32, A16} x {uint8_t, half}). Call once outside CUDA graph capture.
bool ready(int cc);

void launchOut8(bool useA16, const half* qkvg, const half* bias, int biasStride, uint8_t* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream);

void launchHalf(bool useA16, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream);
}  // namespace fg2r48l2
#endif
