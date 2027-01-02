// widegemm80.cuh - Cross-architecture (sm_80+) exact wide-pair tiled-GEMM engine (C in {320, 384, 448, 512}).
//
// Included by triingemm.cuh after tgMain<C> so every wide GEMM reuses the 4-warp 128x128 (64x64/warp,
// 4.00 MMAs/ldmatrix, 48 KB SMEM -> 2 CTAs/SM across sm_80/86/89/100/120) exact FP16-weight / F32-accum pipeline:
//   1. Pair transition widening (transUpGemm80K + lnRowsVecK):
//      - C in {320, 448} (Mol-1): enabled on all non-Hopper sm_80+ cards (replaces 7-bit-BF16 glu80::up with
//        exact 10-bit FP16 W1, 2-pass FP32 16B-vectorized LayerNorm, 4.00 MMAs/ldsm, and 16B uint4 SwiGLU stores).
//      - C in {384, 512} (OpenDDE-v2, IntelliFold-2): 384 on sm_86, 512 on sm_86 and sm_120 (useTransition has the measurements; the baseline
//        transitionUpK runs 1 CTA/SM or falls back to NC=16), leaving 164 KB sm_80 on transitionUpK<C,8,32,1>.
//   2. Vectorized 16B LayerNorm (lnPlaneRectK) for padded planes (C=448 triInGemm) and RectMap blocks.
//   3. Blocked one-operand triangle input (triInBlockedGemm80K) for C in {320, 384, 448, 512}:
//      - Packs 64 channels/tile of b-only or a-only (halving a/b tensor-core FLOPs vs triIn256K), respects live::planes
//        (K <= C, skipping dead planes end-to-end), uses chunk-sized LN scratch (0 B extra VRAM), and writes 16B a/b/t2.
//
// Compile-time opt-out: --define=LF_WIDEGEMM80=0 restores the exact upstream baseline across all touched files.
#pragma once
#include "kshard.h"

#ifndef LF_WIDEGEMM80
#define LF_WIDEGEMM80 1
#endif
// Opt-in 0-ULP SwiGLU epilogue SMEM elimination for transUpGemm80K (Mol-1 C=320/448, non-Hopper sm_80+):
// packs the self-inverse 32-element bijection pi(i) = 8*((i>>1)&3) + 2*(i>>3) + (i&1) inside packTransUpW1K
// so each thread's (j=0..3, e=0..1) fragment lands as 8 contiguous elements (direct 16 B uint4 store),
// removing the 16 KiB SMEM staging writes/reads, 7 __syncwarp()s, and post-tgMain __syncthreads().
#ifndef LF_WIDEGEMM80_PERM
#define LF_WIDEGEMM80_PERM 0
#endif
#if LF_WIDEGEMM80_PERM < 0 || LF_WIDEGEMM80_PERM > 1
#error "LF_WIDEGEMM80_PERM must be 0 or 1"
#endif
// GeForce Blackwell (sm_120 / sm_121): 2x-rate f16-accum m16n8k16 down-projection for wide pair transition
// (all C in {320, 448, 512} with (I & 63) == 0, --approx only; --define=LF_TRANSDOWN_H16_SM12=0 restores base).
#ifndef LF_TRANSDOWN_H16_SM12
#define LF_TRANSDOWN_H16_SM12 1      // (FoldBench: Mol-1 and OpenDDE pass)
#endif
// Unlock 2x-rate f16-accum transition2 (transDownGemm80K) at C=384 (OpenDDE trunk I=1536 & refiner I=768)
// on Blackwell sm_120 / sm_121 under --approx (--define=LF_TRANSDOWN_H16_C384_SM12=1; 0 restores base).
#ifndef LF_TRANSDOWN_H16_C384_SM12
#define LF_TRANSDOWN_H16_C384_SM12 0
#endif
// Opt-in 2x-rate f16-accum up-projection (transUpGemm80K<C, half, true> via tgMainH16) inside
// launchTransUpDownH16Chunk when LF_TG_H16_SM12 is enabled (0 restores exact f32-accum up-projection).
#ifndef LF_TRANSUP_H16_SM12
#define LF_TRANSUP_H16_SM12 0
#endif
// GeForce Blackwell (sm_120 / sm_121): 2x-rate f16-accum m16n8k16 QKV/gate input projection for wide gridAttention
// with inline register Inf/NaN guard (0 extra DRAM reads, --approx only; --define=LF_GRIDIN_H16_SM12=0 restores base).
#ifndef LF_GRIDIN_H16_SM12
#define LF_GRIDIN_H16_SM12 1      // (FoldBench: Mol-1 and OpenDDE pass; Chai-1 and Protenix-2, 256 channels, do not: from 320 only)
#endif
#if LF_WIDEGEMM80 && (LF_TRANSDOWN_H16_SM12 || LF_GRIDIN_H16_SM12) && defined(LF_AF3_MAIN_TU)
namespace f8a { inline unsigned* pvHaccAcquire(); }
#endif

namespace widegemm80 {

// Exact 2-pass FP32 LayerNorm -> FP16 with 16-byte uint4 loads and stores for C in {320, 384, 448, 512}
// (N8 = C / 8 in {40, 48, 56, 64} <= 64, so each warp lane holds at most 2 uint4 vectors in registers).
// Sets inv = 0 on exact constant rows (q == 0 && isfinite(mean)) for 0 NaN/Inf even at +-3000x spikes.
template <int C, class PT>
__global__ void __launch_bounds__(256, 4)
lnRowsVecK(const PT* __restrict__ x, half* __restrict__ out, size_t rows,
           const float* __restrict__ sc, const float* __restrict__ of)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) return;
#endif
  static_assert(sizeof(PT) == 2 && (C % 8) == 0 && (C / 8) <= 64, "16-bit pair, C multiple of 8 <= 512");
  const size_t row = (size_t)blockIdx.x * 8 + (size_t)(threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  if (row >= rows) return;
  constexpr int N8 = C / 8;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * (size_t)C);
  uint4* yr = reinterpret_cast<uint4*>(out + row * (size_t)C);
  float v0[8], v1[8];
  float s = 0.f;
  auto unpack8 = [](uint4 u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = ld2f(reinterpret_cast<const PT*>(&w[i]));
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
      ss += f.x + f.y;
    }
    return ss;
  };
  if (l < N8) s += unpack8(xr[l], v0);
  if constexpr (N8 > 32) { if (l + 32 < N8) s += unpack8(xr[l + 32], v1); }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = __fdiv_rn(s, (float)C);
  float q = 0.f;
  if (l < N8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; q += d * d; }
  }
  if constexpr (N8 > 32) {
    if (l + 32 < N8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; q += d * d; }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  const float inv = (q == 0.f && isfinite(mean)) ? 0.f : rsqrtf(q / (float)C + 1e-5f);
  auto store8 = [&](int idx8, const float (&v)[8]) {
    const int c = idx8 * 8;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c));
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
    uint4 out4; half2* oh = reinterpret_cast<half2*>(&out4);
    oh[0] = __floats2half2_rn(fmaf((v[0] - mean) * inv, s0.x, o0.x), fmaf((v[1] - mean) * inv, s0.y, o0.y));
    oh[1] = __floats2half2_rn(fmaf((v[2] - mean) * inv, s0.z, o0.z), fmaf((v[3] - mean) * inv, s0.w, o0.w));
    oh[2] = __floats2half2_rn(fmaf((v[4] - mean) * inv, s1.x, o1.x), fmaf((v[5] - mean) * inv, s1.y, o1.y));
    oh[3] = __floats2half2_rn(fmaf((v[6] - mean) * inv, s1.z, o1.z), fmaf((v[7] - mean) * inv, s1.w, o1.w));
    yr[idx8] = out4;
  };
  if (l < N8) store8(l, v0);
  if constexpr (N8 > 32) { if (l + 32 < N8) store8(l + 32, v1); }
}
#else
;
#endif

// Exact 2-pass FP32 LayerNorm -> FP16 over a padded plane slice or RectMap rectangle (16B uint4 loads & stores).
// Computes rows q in [qBase, qBase + cnt) of the padded grid (Jr = rmJ ? rmJ : np), writing to out[0 .. cnt)[C].
// Padding rows (i >= n || j >= n) receive LN(0) = offset, matching lnPlaneK and triIn256K byte-for-byte.
template <int C, class PT, bool TR>
__global__ void __launch_bounds__(256, 4)
lnPlaneRectK(const PT* __restrict__ pair, half* __restrict__ out, int n, int np,
             const float* __restrict__ sc, const float* __restrict__ of,
             size_t qBase, size_t cnt, int rmI0, int rmJ, int rmJ0)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) return;
#endif
  static_assert(sizeof(PT) == 2 && (C % 8) == 0 && (C / 8) <= 64, "16-bit pair, C multiple of 8 <= 512");
  const size_t loc = (size_t)blockIdx.x * 8 + (size_t)(threadIdx.x >> 5);
  const int l = threadIdx.x & 31;
  if (loc >= cnt) return;
  const size_t q = qBase + loc;
  const unsigned Jr = rmJ ? (unsigned)rmJ : (unsigned)np;
  const unsigned u = (unsigned)q, iq = u / Jr, jq = u - iq * Jr;
  unsigned ii = (unsigned)rmI0 + iq, jj = (unsigned)rmJ0 + jq;
  if constexpr (TR) { const unsigned tmp = ii; ii = jj; jj = tmp; }
  const bool real = (ii < (unsigned)n && jj < (unsigned)n);
  constexpr int N8 = C / 8;
  uint4* yr = reinterpret_cast<uint4*>(out + loc * (size_t)C);
  if (!real) {
    auto storeOf8 = [&](int idx8) {
      const int c = idx8 * 8;
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
      uint4 out4; half2* oh = reinterpret_cast<half2*>(&out4);
      oh[0] = __floats2half2_rn(o0.x, o0.y); oh[1] = __floats2half2_rn(o0.z, o0.w);
      oh[2] = __floats2half2_rn(o1.x, o1.y); oh[3] = __floats2half2_rn(o1.z, o1.w);
      yr[idx8] = out4;
    };
    if (l < N8) storeOf8(l);
    if constexpr (N8 > 32) { if (l + 32 < N8) storeOf8(l + 32); }
    return;
  }
  const size_t pr = (size_t)ii * (size_t)n + (size_t)jj;
  const uint4* xr = reinterpret_cast<const uint4*>(pair + pr * (size_t)C);
  float v0[8], v1[8];
  float s = 0.f;
  auto unpack8 = [](uint4 u4, float (&v)[8]) {
    const uint32_t w[4] = {u4.x, u4.y, u4.z, u4.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = ld2f(reinterpret_cast<const PT*>(&w[i]));
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
      ss += f.x + f.y;
    }
    return ss;
  };
  if (l < N8) s += unpack8(xr[l], v0);
  if constexpr (N8 > 32) { if (l + 32 < N8) s += unpack8(xr[l + 32], v1); }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = __fdiv_rn(s, (float)C);
  float qd = 0.f;
  if (l < N8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
  }
  if constexpr (N8 > 32) {
    if (l + 32 < N8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(0xffffffffu, qd, o);
  const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd / (float)C + 1e-5f);
  auto store8 = [&](int idx8, const float (&v)[8]) {
    const int c = idx8 * 8;
    const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c));
    const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
    uint4 out4; half2* oh = reinterpret_cast<half2*>(&out4);
    oh[0] = __floats2half2_rn(fmaf((v[0] - mean) * inv, s0.x, o0.x), fmaf((v[1] - mean) * inv, s0.y, o0.y));
    oh[1] = __floats2half2_rn(fmaf((v[2] - mean) * inv, s0.z, o0.z), fmaf((v[3] - mean) * inv, s0.w, o0.w));
    oh[2] = __floats2half2_rn(fmaf((v[4] - mean) * inv, s1.x, o1.x), fmaf((v[5] - mean) * inv, s1.y, o1.y));
    oh[3] = __floats2half2_rn(fmaf((v[6] - mean) * inv, s1.z, o1.z), fmaf((v[7] - mean) * inv, s1.w, o1.w));
    yr[idx8] = out4;
  };
  if (l < N8) store8(l, v0);
  if constexpr (N8 > 32) { if (l + 32 < N8) store8(l + 32, v1); }
}
#else
;
#endif

// Pack exact FP16 W1 [C, 2I] into [I/64][C][128] tiles for transUpGemm80K:
//   seg 0 (cl 0..31):  W1a[:, t*64 + 0..31]
//   seg 1 (cl 32..63): W1b[:, t*64 + 0..31]
//   seg 2 (cl 64..95): W1a[:, t*64 + 32..63]
//   seg 3 (cl 96..127):W1b[:, t*64 + 32..63]
__global__ void __launch_bounds__(256)
packTransUpW1K(const half* __restrict__ W1, int C, int I, half* __restrict__ out)
#if LF_OWN(4)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int nT = I >> 6;
  if (e >= (size_t)nT * (size_t)C * 128) return;
  const int cl = (int)(e & 127);
  const size_t rest = e >> 7;
  const int k = (int)(rest % (size_t)C), t = (int)(rest / (size_t)C);
  const int seg = cl >> 5, i = cl & 31;
#if LF_WIDEGEMM80_PERM
  const int ip = 8 * ((i >> 1) & 3) + 2 * (i >> 3) + (i & 1);
  const int col = ((seg & 1) ? I : 0) + t * 64 + (seg >> 1) * 32 + ip;
#else
  const int col = ((seg & 1) ? I : 0) + t * 64 + (seg >> 1) * 32 + i;
#endif
  out[e] = W1[(size_t)k * (size_t)(2 * I) + (size_t)col];
}
#else
;
#endif

// 4-warp 128x128 (64x64/warp, 4.00 MMAs/ldsm4, 48 KB SMEM -> 2 CTAs/SM) exact FP16-weight SwiGLU widening.
template <int C, class OT, bool HACC = false>
__global__ void __launch_bounds__(128)
transUpGemm80K(const half* __restrict__ X, const half* __restrict__ Wg, OT* __restrict__ out, size_t rows, int I,
               unsigned* pvOvf = nullptr)
#if LF_OWN(5)
{
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (eligibleCard())
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return;
#endif
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if !LF_WIDEGEMM80_PERM
  const int g = lane >> 2, tig = lane & 3;
#endif
  const int wm = warp & 1, wn = warp >> 1;
  const int nT = I >> 6;
  const int t = (gridDim.y > 1) ? (int)blockIdx.x : (int)(blockIdx.x % (unsigned)nT);
  const size_t row0 = ((gridDim.y > 1) ? (size_t)blockIdx.y : (size_t)(blockIdx.x / (unsigned)nT)) * 128;
  const half* Wt = Wg + (size_t)t * (size_t)C * 128;
  using AccT = std::conditional_t<HACC, uint32_t, float>;
  AccT acc[4][8][HACC ? 2 : 4] = {};
  if constexpr (HACC) {
#if LF_TG_H16_SM12
    tgMainH16<C>(X, Wt, row0, rows, smem, acc);
    tgReportH16Ovf(acc, lane, pvOvf);
#else
    (void)pvOvf;
#endif
  } else {
    (void)pvOvf;
    tgMain<C>(X, Wt, row0, rows, smem, acc);
  }
#if !LF_WIDEGEMM80_PERM
  __syncthreads();
  constexpr int LDO = 40;  // 4 warps * 16 rows * 40 * 2 B = 5,120 B << 48 KB
  OT* Os = reinterpret_cast<OT*>(smem) + (size_t)warp * 16 * LDO;
#endif
  const int c0 = t * 64 + wn * 32;
  const int c8 = (lane & 3) * 8;
  const int rL = lane >> 2;  // 0..7
  [[maybe_unused]] uint32_t ovf = 0u;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#if LF_WIDEGEMM80_PERM
    uint32_t o0u[4], o1u[4];
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a0, a1, a2, a3, b0, b1, b2, b3;
      if constexpr (HACC) {
        const float2 fa0 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j][0]));
        const float2 fa1 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j][1]));
        const float2 fb0 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j + 4][0]));
        const float2 fb1 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j + 4][1]));
        a0 = fa0.x; a1 = fa0.y; a2 = fa1.x; a3 = fa1.y;
        b0 = fb0.x; b1 = fb0.y; b2 = fb1.x; b3 = fb1.y;
      } else {
        const float* pa = acc[mi][j];
        const float* pb = acc[mi][j + 4];
        a0 = pa[0]; a1 = pa[1]; a2 = pa[2]; a3 = pa[3];
        b0 = pb[0]; b1 = pb[1]; b2 = pb[2]; b3 = pb[3];
      }
      const float v0 = a0 * sigmH(a0) * b0;
      const float v1 = a1 * sigmH(a1) * b1;
      const float v2 = a2 * sigmH(a2) * b2;
      const float v3 = a3 * sigmH(a3) * b3;
#if LF_WIDEGEMM80_PERM
      if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
        const __nv_bfloat162 bh0 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 bh1 = __floats2bfloat162_rn(v2, v3);
        o0u[j] = *reinterpret_cast<const uint32_t*>(&bh0);
        o1u[j] = *reinterpret_cast<const uint32_t*>(&bh1);
      } else {
        const half2 h0 = __floats2half2_rn(v0, v1);
        const half2 h1 = __floats2half2_rn(v2, v3);
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&h0);
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&h1);
        if constexpr (LF_WIDEGEMM80 && LF_TRANSDOWN_H16_SM12 && !LF_PAIR_FP16) {
          ovf |= ((u0 & 0x7C00u) == 0x7C00u) | ((u0 & 0x7C000000u) == 0x7C000000u) |
                 ((u1 & 0x7C00u) == 0x7C00u) | ((u1 & 0x7C000000u) == 0x7C000000u);
        }
        o0u[j] = u0;
        o1u[j] = u1;
      }
#else
      const int col = j * 8 + tig * 2;
      if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
        *reinterpret_cast<__nv_bfloat162*>(Os + g * LDO + col)       = __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162*>(Os + (g + 8) * LDO + col) = __floats2bfloat162_rn(v2, v3);
      } else {
        const half2 h0 = __floats2half2_rn(v0, v1);
        const half2 h1 = __floats2half2_rn(v2, v3);
        if constexpr (LF_WIDEGEMM80 && LF_TRANSDOWN_H16_SM12 && !LF_PAIR_FP16) {
          const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&h0);
          const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&h1);
          ovf |= ((u0 & 0x7C00u) == 0x7C00u) | ((u0 & 0x7C000000u) == 0x7C000000u) |
                 ((u1 & 0x7C00u) == 0x7C00u) | ((u1 & 0x7C000000u) == 0x7C000000u);
        }
        *reinterpret_cast<half2*>(Os + g * LDO + col)       = h0;
        *reinterpret_cast<half2*>(Os + (g + 8) * LDO + col) = h1;
      }
#endif
    }
#if LF_WIDEGEMM80_PERM
    const size_t r0 = row0 + (size_t)(wm * 64 + mi * 16 + rL);
    if (r0 < rows)
      *reinterpret_cast<uint4*>(out + r0 * (size_t)I + c0 + c8) = make_uint4(o0u[0], o0u[1], o0u[2], o0u[3]);
    if (r0 + 8 < rows)
      *reinterpret_cast<uint4*>(out + (r0 + 8) * (size_t)I + c0 + c8) = make_uint4(o1u[0], o1u[1], o1u[2], o1u[3]);
#else
    __syncwarp();
    const size_t r0 = row0 + (size_t)(wm * 64 + mi * 16 + rL);
    if (r0 < rows)
      *reinterpret_cast<uint4*>(out + r0 * (size_t)I + c0 + c8) = *reinterpret_cast<const uint4*>(Os + rL * LDO + c8);
    if (r0 + 8 < rows)
      *reinterpret_cast<uint4*>(out + (r0 + 8) * (size_t)I + c0 + c8) = *reinterpret_cast<const uint4*>(Os + (rL + 8) * LDO + c8);
    if (mi < 3) __syncwarp();
#endif
  }
  if constexpr (LF_WIDEGEMM80 && LF_TRANSDOWN_H16_SM12 && !LF_PAIR_FP16 && std::is_same_v<OT, half>) {
    if (__any_sync(0xFFFFFFFFu, ovf != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
  } else {
    (void)pvOvf;
  }
}
#else
;
#endif

#if LF_WIDEGEMM80 && (LF_TRANSDOWN_H16_SM12 || LF_GRIDIN_H16_SM12) && defined(LF_AF3_MAIN_TU)
// Pack exact FP16 row-major W [K, N] into [nT][K][128] tiles (zero-padded past N) for 2x-rate H16 GEMMs.
__global__ void __launch_bounds__(256)
packRowMajorH16K(const half* __restrict__ W, int K, int N, half* __restrict__ out)
#if LF_OWN(4)
{
  const int nT = (N + 127) >> 7;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)nT * (size_t)K * 128) return;
  const int cl = (int)(e & 127);
  const size_t rest = e >> 7;
  const int k = (int)(rest % (size_t)K), t = (int)(rest / (size_t)K);
  const int col = t * 128 + cl;
  out[e] = (col < N) ? W[(size_t)k * (size_t)N + (size_t)col] : __float2half(0.f);
}
#else
;
#endif

// Shared 4-warp 128x128 2x-rate f16-accum mainloop (runtime K multiple of 32) + warp-convergent IEEE-754 Inf/NaN guard.
__device__ __forceinline__ void h16MainLoop(const half* __restrict__ X, const half* __restrict__ Wt,
                                            size_t row0, size_t rows, int K, unsigned char* smem,
                                            uint32_t (&accH)[4][8][2], unsigned* pvOvf) {
  const int KC = K >> 5;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * TG_STAGE); };
  auto Bs = [&](int s) { return As(s) + 128 * 32; };
  const int tid = threadIdx.x, l4 = lane >> 4, ar = wm * 64 + (lane & 15), kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int aBase = ar * 32 + ((l4 ^ ((ar >> 1) & 3)) << 3);
  const int bBase = kl * 128 + wn * 64 + ((l4 ^ (lane & 7)) << 3);
  const int dA = tgA(tid >> 2, (tid & 3) * 8), dB = tgB(tid >> 4, (tid & 15) * 8);
  const half* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t q = row0 + (size_t)(tid >> 2) + (size_t)(32 * i);
    okA[i] = q < rows;
    sA[i] = X + (okA[i] ? q : 0) * (size_t)K + (tid & 3) * 8;
  }
  const half* sB = Wt + (size_t)(tid >> 4) * 128 + (tid & 15) * 8;
  auto issue = [&](int kc) {
    if (kc < KC) {
      half *A = As(kc % TG_STAGES), *B = Bs(kc % TG_STAGES);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(A + dA + i * 1024, sA[i] + (size_t)kc * 32, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(B + dB + i * 1024, sB + (size_t)kc * 4096 + i * 1024, true);
    }
    cpCommit();
  };
#pragma unroll
  for (int s0 = 0; s0 < TG_STAGES - 1; ++s0) issue(s0);
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int kc, int ks) {
    const half *A = As(kc % TG_STAGES), *B = Bs(kc % TG_STAGES);
    const half* a0 = A + (aBase ^ (ks * 16));
    const half* b0 = B + ks * 2048;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm4(af[buf][mi], a0 + mi * 512);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) ldsm4t(bf[buf][nj], b0 + (bBase ^ (nj * 16)));
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        mma16816h(accH[mi][2 * nj], af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        mma16816h(accH[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  cpWait<TG_STAGES - 2>();
  __syncthreads();
  issue(TG_STAGES - 1);
  load(0, 0, 0);
#pragma unroll 3
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc, 1);
    mmas(0);
    if (kc + 1 < KC) {
      cpWait<TG_STAGES - 2>();
      __syncthreads();
      issue(kc + TG_STAGES);
      load(0, kc + 1, 0);
    }
    mmas(1);
  }
  cpWait<0>();
  uint32_t ovf = 0u;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t u0 = accH[mi][j][0], u1 = accH[mi][j][1];
      ovf |= ((u0 & 0x7C00u) == 0x7C00u) | ((u0 & 0x7C000000u) == 0x7C000000u) |
             ((u1 & 0x7C00u) == 0x7C00u) | ((u1 & 0x7C000000u) == 0x7C000000u);
    }
  if (__any_sync(0xFFFFFFFFu, ovf != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
}

#if LF_TRANSDOWN_H16_SM12
// 4-warp 128x128 2x-rate f16-accum transition2 down-projection (runtime I multiple of 64 -> C multiple of 8) + BF16 residual add.
__global__ void __launch_bounds__(128)
transDownGemm80K(const half* __restrict__ X, const half* __restrict__ Wd, __nv_bfloat16* __restrict__ dst,
                 size_t rows, int I, int C, unsigned* pvOvf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  (void)X; (void)Wd; (void)dst; (void)rows; (void)I; (void)C; (void)pvOvf;
  return;
#else
  const int nT = (C + 127) >> 7;
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int t = (gridDim.y > 1) ? (int)blockIdx.x : (int)(blockIdx.x % (unsigned)nT);
  const size_t row0 = ((gridDim.y > 1) ? (size_t)blockIdx.y : (size_t)(blockIdx.x / (unsigned)nT)) * 128;
  const half* Wt = Wd + (size_t)t * (size_t)I * 128;
  uint32_t accH[4][8][2] = {};
  h16MainLoop(X, Wt, row0, rows, I, smem, accH, pvOvf);
  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= C) return;
  constexpr int LDO = 72;  // 4 warps * 16 rows * 72 * 2 B = 9,216 B << 48 KB
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = accH[mi][j][0];
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = accH[mi][j][1];
    }
    __syncwarp();
    if (cBase + c8 < C) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const size_t r = row0 + (size_t)(wm * 64 + mi * 16 + rr);
        if (r < rows) {
          __nv_bfloat16* dp = dst + r * (size_t)C + cBase + c8;
          const uint4 hv = *reinterpret_cast<const uint4*>(Os + rr * LDO + c8);
          const uint4 pv = *reinterpret_cast<const uint4*>(dp);
          const half2* hp = reinterpret_cast<const half2*>(&hv);
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&pv);
          uint4 out4;
          __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 hf = __half22float2(hp[e]);
            const float2 bfv = __bfloat1622float2(bp[e]);
            op[e] = __floats2bfloat162_rn(bfv.x + hf.x, bfv.y + hf.y);
          }
          *reinterpret_cast<uint4*>(dp) = out4;
        }
      }
    }
    if (mi < 3) __syncwarp();
  }
#endif
}
#else
;
#endif
#endif

#if LF_GRIDIN_H16_SM12
// 4-warp 128x128 2x-rate f16-accum gridAttention QKV/gate input projection (runtime K%32==0 -> N%8==0) with inline ovf guard.
__global__ void __launch_bounds__(128)
gridInGemm80K(const half* __restrict__ X, const half* __restrict__ Wd, half* __restrict__ Y,
              size_t rows, int K, int N, unsigned* pvOvf)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  (void)X; (void)Wd; (void)Y; (void)rows; (void)K; (void)N; (void)pvOvf;
  return;
#else
  const int nT = (N + 127) >> 7;
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int t = (gridDim.y > 1) ? (int)blockIdx.x : (int)(blockIdx.x % (unsigned)nT);
  const size_t row0 = ((gridDim.y > 1) ? (size_t)blockIdx.y : (size_t)(blockIdx.x / (unsigned)nT)) * 128;
  const half* Wt = Wd + (size_t)t * (size_t)K * 128;
  uint32_t accH[4][8][2] = {};
  h16MainLoop(X, Wt, row0, rows, K, smem, accH, pvOvf);
  __syncthreads();
  const int cBase = t * 128 + wn * 64;
  if (cBase >= N) return;
  constexpr int LDO = 72;  // 4 warps * 16 rows * 72 * 2 B = 9,216 B << 48 KB
  half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
  const int c8 = (lane & 7) * 8, rL = lane >> 3;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = accH[mi][j][0];
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = accH[mi][j][1];
    }
    __syncwarp();
    if (cBase + c8 < N) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int rr = k * 4 + rL;
        const size_t r = row0 + (size_t)(wm * 64 + mi * 16 + rr);
        if (r < rows)
          *reinterpret_cast<uint4*>(Y + r * (size_t)N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + rr * LDO + c8);
      }
    }
    if (mi < 3) __syncwarp();
  }
#endif
}
#else
;
#endif
#endif
#endif

// Pack exact FP16 Wp [C, 2C], Wgate [C, 2C], Wgl [C, C] for blocked one-operand triangle input:
//   [0 .. nAb1)            : side-1 (b) tiles, 64 ch/tile (seg 0/1 = wn0 proj/gate, seg 2/3 = wn1 proj/gate)
//   [nAb1 .. 2*nAb1)       : side-0 (a) tiles, 64 ch/tile (2.0x fewer a/b FLOPs than dual triIn256K)
//   [2*nAb1 .. 2*nAb1+nT2) : t2 tiles (128 cols/tile, zero-padded past C)
__global__ void __launch_bounds__(256)
packBlockedGemmK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wgl,
                 int C, half* __restrict__ out)
#if LF_OWN(4)
{
  const int nAb1 = C >> 6, nT2 = (C + 127) >> 7, nT = 2 * nAb1 + nT2;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)nT * (size_t)C * 128) return;
  const int cl = (int)(e & 127);
  const size_t rest = e >> 7;
  const int k = (int)(rest % (size_t)C), t = (int)(rest / (size_t)C);
  half v;
  if (t < 2 * nAb1) {
    const int side = (t < nAb1) ? 1 : 0;
    const int tb = (t < nAb1) ? t : (t - nAb1);
    const int seg = cl >> 5, i = cl & 31;
    const int ch = tb * 64 + (seg >> 1) * 32 + i;
    v = ((seg & 1) ? Wgate : Wp)[(size_t)k * (size_t)(2 * C) + (size_t)(2 * ch + side)];
  } else {
    const int col = (t - 2 * nAb1) * 128 + cl;
    v = (col < C) ? Wgl[(size_t)k * (size_t)C + (size_t)col] : __float2half(0.f);
  }
  out[e] = v;
}
#else
;
#endif

// Blocked one-operand 4-warp 128x128 triangle input kernel (reuses tgMain<C> at 48 KB SMEM, 2 CTAs/SM).
// X holds cnt pre-normalized rows corresponding to padded indices [qBase, qBase + cnt).
// Respects live::planes (liveAb1 = K >> 6 <= fullAb1 = C >> 6): computes only live channels [0 .. K)
// into dst[ch * planeCs + qBase + loc], and (for ti >= liveAb1) maps t = fullAb1 + (ti - liveAb1) to
// read t2 tiles and write 16B coalesced t2 rows at t2[t2Row(q) * C + col].
template <int C, class TA, bool TR, bool HACC = false>
__global__ void __launch_bounds__(128)
triInBlockedGemm80K(const half* __restrict__ X, const float* __restrict__ mask, const half* __restrict__ Wg,
                    TA* __restrict__ dst, half* __restrict__ t2,
                    int n, int np, int fullAb1, int liveAb1, int nT, size_t planeCs,
                    size_t qBase, size_t cnt, int rmI0, int rmJ, int rmJ0, size_t rmSize,
                    unsigned* pvOvf = nullptr)
#if LF_OWN_AF3(4, 1)
{
  if constexpr (LF_NEVER_80UP_BUT_90 || (HACC && LF_NEVER_TG_H16)) LF_TRAP      // (eligibleCard(); tgH16Acquire())
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  if constexpr (sizeof(TA) == 1) return;
#endif
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int ti = (gridDim.y > 1) ? (int)blockIdx.x : (int)(blockIdx.x % (unsigned)nT);
  const int t = (ti < liveAb1) ? ti : (fullAb1 + (ti - liveAb1));
  const size_t row0 = ((gridDim.y > 1) ? (size_t)blockIdx.y : (size_t)(blockIdx.x / (unsigned)nT)) * 128;
  const half* Wt = Wg + (size_t)t * (size_t)C * 128;
  const unsigned Jr = rmJ ? (unsigned)rmJ : (unsigned)np;
  const size_t pp = rmJ ? rmSize : (size_t)np * (size_t)np;

  float msk[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const size_t loc = row0 + (size_t)(wm * 64 + mi * 16 + g + h * 8);
      float v = 0.f;
      if (ti < liveAb1 && loc < cnt) {
        const unsigned u = (unsigned)(qBase + loc), iq = u / Jr, jq = u - iq * Jr;
        unsigned ii = (unsigned)rmI0 + iq, jj = (unsigned)rmJ0 + jq;
        if constexpr (TR) { const unsigned tmp = ii; ii = jj; jj = tmp; }
        if (ii < (unsigned)n && jj < (unsigned)n) v = mask ? __ldg(mask + (size_t)ii * (size_t)n + (size_t)jj) : 1.f;
      }
      msk[mi][h] = v;
    }
  using AccT = std::conditional_t<HACC, uint32_t, float>;
  AccT acc[4][8][HACC ? 2 : 4] = {};
  if constexpr (HACC) {
#if LF_TG_H16_SM12
    tgMainH16<C>(X, Wt, row0, cnt, smem, acc);
    tgReportH16Ovf(acc, lane, pvOvf);
#else
    (void)pvOvf;
#endif
  } else {
    (void)pvOvf;
    tgMain<C>(X, Wt, row0, cnt, smem, acc);
  }
  __syncthreads();
  if (ti < liveAb1) {
    // One operand: 32 channels/warp x 64 rows/warp staged channel-major -> 16B coalesced stores.
    // 4 warps * 32 ch * LDT * sizeof(TA): LDT=72 (bf16: 18,432 B), LDT=80 (e4m3: 10,240 B) << 48 KB.
    constexpr int LDT = (sizeof(TA) == 1) ? 80 : 72;
    constexpr int VEC = 16 / (int)sizeof(TA);  // 8 (bf16) or 16 (e4m3)
    TA* To = reinterpret_cast<TA*>(smem) + (size_t)warp * 32 * LDT;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int r0 = mi * 16 + g;
      const float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch0 = j * 8 + tig * 2;
        float p0, p1, p2, p3, q0, q1, q2, q3;
        if constexpr (HACC) {
          const float2 fp0 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j][0]));
          const float2 fp1 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j][1]));
          const float2 fq0 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j + 4][0]));
          const float2 fq1 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j + 4][1]));
          p0 = fp0.x; p1 = fp0.y; p2 = fp1.x; p3 = fp1.y;
          q0 = fq0.x; q1 = fq0.y; q2 = fq1.x; q3 = fq1.y;
        } else {
          const float* p = acc[mi][j];
          const float* q = acc[mi][j + 4];
          p0 = p[0]; p1 = p[1]; p2 = p[2]; p3 = p[3];
          q0 = q[0]; q1 = q[1]; q2 = q[2]; q3 = q[3];
        }
        To[ch0 * LDT + r0]           = TA(p0 * sigmH(q0) * m0);
        To[(ch0 + 1) * LDT + r0]     = TA(p1 * sigmH(q1) * m0);
        To[ch0 * LDT + r0 + 8]       = TA(p2 * sigmH(q2) * m1);
        To[(ch0 + 1) * LDT + r0 + 8] = TA(p3 * sigmH(q3) * m1);
      }
    }
    __syncwarp();
    constexpr int RCH = 64 / VEC;        // 8 (bf16) or 4 (e4m3)
    constexpr int IT = (32 * RCH) / 32;  // 8 (bf16) or 4 (e4m3)
    const int chBase = ti * 64 + wn * 32;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
      const int idx = lane + 32 * it;
      const int ch = idx / RCH, rOff = (idx % RCH) * VEC;
      const size_t loc = row0 + (size_t)(wm * 64 + rOff);
      const size_t qRow = qBase + loc;
      const size_t at = (size_t)(chBase + ch) * planeCs + qRow;
      if (loc + VEC <= cnt && ((qRow * sizeof(TA)) & 15) == 0) {
        *reinterpret_cast<uint4*>(dst + at) = *reinterpret_cast<const uint4*>(To + ch * LDT + rOff);
      } else if (loc < cnt) {
        for (int e = 0; e < VEC && loc + (size_t)e < cnt; ++e) dst[at + (size_t)e] = To[ch * LDT + rOff + e];
      }
    }
  } else {
    const int cBase = (ti - liveAb1) * 128 + wn * 64;
    if (!t2 || cBase >= C) return;
    constexpr int LDO = 72;  // 4 warps * 16 rows * 72 * 2 B = 9,216 B << 48 KB
    half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
    const int c8 = (lane & 7) * 8, rL = lane >> 3;
    auto t2At = [&](size_t q) -> size_t {
      if constexpr (!TR) return q;
      const unsigned u = (unsigned)q, iq = u / Jr;
      return (size_t)(u - iq * Jr) * (pp / (size_t)Jr) + (size_t)iq;
    };
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = j * 8 + tig * 2;
        if constexpr (HACC) {
          *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = acc[mi][j][0];
          *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = acc[mi][j][1];
        } else {
          *reinterpret_cast<half2*>(Os + g * LDO + col)       = __floats2half2_rn(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<half2*>(Os + (g + 8) * LDO + col) = __floats2half2_rn(acc[mi][j][2], acc[mi][j][3]);
        }
      }
      __syncwarp();
      if (cBase + c8 < C) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int rr = k * 4 + rL;
          const size_t loc = row0 + (size_t)(wm * 64 + mi * 16 + rr);
          if (loc < cnt)
            *reinterpret_cast<uint4*>(t2 + t2At(qBase + loc) * (size_t)C + cBase + c8) =
                *reinterpret_cast<const uint4*>(Os + rr * LDO + c8);
        }
      }
      if (mi < 3) __syncwarp();
    }
  }
}
#else
;
#endif

#ifndef LF_WIDEGEMM80_HOST_ONLY_TEST
inline bool eligibleCard() {
#if LF_WIDEGEMM80
  static const bool ok = [] {
    return bf16Kernels() && ccMajor() >= 8 && !hopperKernels() && fitsSmem(triInGemmSmem());
  }();
  return ok;
#else
  return false;
#endif
}

inline bool useTransition(int C, int I, size_t rows) {
#if LF_WIDEGEMM80
  if (!PAIR16 || !eligibleCard() || (I & 63) != 0 || rows < 16384) return false;
  if (C == 320 || C == 448) return true;
  // (measured a card: at 384 channels -5% of OpenDDE's trunk on an A10G, +1% on an L40S, level on an RTX PRO 6000; at 512 -0.2 to
  // -1.3% on the RTX PRO 6000 and +0.5 to +0.9% on the L40S)
#if LF_TRANSDOWN_H16_SM12 && LF_TRANSDOWN_H16_C384_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
  if (C == 384 && (ccOf() == 120 || ccOf() == 121) && lfmath::allowApprox() && haccAllowed() &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) {
    return true;
  }
#endif
  if (C == 384) return ccOf() == 86;
  if (C == 512) return smemLimit() < 131072 && ccOf() != 89;
  return false;
#else
  (void)C; (void)I; (void)rows;
  return false;
#endif
}

inline const half* transUpWeights(const half* W1, int C, int I) {
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(W1, C, I);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const size_t nel = (size_t)(I >> 6) * (size_t)C * 128;
  half* w = poolAllocT<half>(nel);
  packTransUpW1K<<<blocks(nel), 256, 0, STREAM>>>(W1, C, I, w);
  pdlMarkPack();
  return cache[key] = w;
}

#if LF_WIDEGEMM80 && (LF_TRANSDOWN_H16_SM12 || LF_GRIDIN_H16_SM12) && defined(LF_AF3_MAIN_TU)
inline const half* packedH16Weights(const half* W, int K, int N) {
  static LF_TLS std::map<std::tuple<const half*, int, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(W, K, N);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  const int nT = (N + 127) >> 7;
  const size_t nel = (size_t)nT * (size_t)K * 128;
  half* w = poolAllocT<half>(nel);
  packRowMajorH16K<<<blocks(nel), 256, 0, STREAM>>>(W, K, N, w);
  pdlMarkPack();
  return cache[key] = w;
}

template <auto Fn>
inline bool h16KernReady() {
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, Fn) != cudaSuccess) { cudaGetLastError(); ready = 0; }
    else if (a.ptxVersion >= 80) { smemAttr(Fn, (int)triInGemmSmem()); ready = 1; }
    else ready = 0;
  }
  return ready == 1;
}

#if LF_TRANSDOWN_H16_SM12
#if !LF_PAIR_FP16
inline constexpr bool TRANS_UP_H16 = (LF_TRANSUP_H16_SM12 && LF_TG_H16_SM12);
#endif

template <int C>
inline bool launchTransUpDownH16Chunk(const float* xRow, float* dstRow, const float* sc, const float* of,
                                      const half* Wg, const half* Wd, half* xLn, P16* gated, size_t r, int I,
                                      unsigned* ovf) {
#if LF_PAIR_FP16
  (void)xRow; (void)dstRow; (void)sc; (void)of; (void)Wg; (void)Wd; (void)xLn; (void)gated; (void)r; (void)I; (void)ovf;
  return false;
#else
  constexpr size_t smem = triInGemmSmem();
  const unsigned lnBlk = (unsigned)((r + 7) / 8);
  lnRowsVecK<C, __nv_bfloat16><<<lnBlk, 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(xRow), xLn, r, sc, of);
  half* gatedH = reinterpret_cast<half*>(gated);
  const int nTup = I >> 6;
  const size_t rowTiles = (r + 127) / 128;
  const dim3 gridUp = (rowTiles <= 65535) ? dim3((unsigned)nTup, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * (size_t)nTup), 1u);
  transUpGemm80K<C, half, TRANS_UP_H16><<<gridUp, 128, smem, STREAM>>>(xLn, Wg, gatedH, r, I, ovf);
  const int nTdn = (C + 127) >> 7;
  const dim3 gridDn = (rowTiles <= 65535) ? dim3((unsigned)nTdn, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * (size_t)nTdn), 1u);
  transDownGemm80K<<<gridDn, 128, smem, STREAM>>>(gatedH, Wd, reinterpret_cast<__nv_bfloat16*>(dstRow), r, I, C, ovf);
  return true;
#endif
}
#endif

#if LF_GRIDIN_H16_SM12
inline bool tryGridInH16(const half* X, half* Y, size_t rows, int K, int N, const half* W) {
  if ((ccOf() != 120 && ccOf() != 121 && !(LF_WIDE_H16_SM89 && ccOf() == 89)) || !lfmath::allowApprox() || !haccAllowed() ||
      fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (rows < 16384 || K < 320 || (K & 31) != 0 || N < 64 || (N & 7) != 0) return false;
  if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(Y)) & 15) != 0) return false;
  const int nT = (N + 127) >> 7;
  const size_t rowTiles = (rows + 127) / 128;
  if (nT > 65535 || (rowTiles > 65535 && rowTiles * (size_t)nT > (size_t)INT_MAX)) return false;
  if (!fitsSmem(triInGemmSmem()) || !h16KernReady<gridInGemm80K>()) return false;
  const half* Wd = packedH16Weights(W, K, N);
  if (!Wd) return false;
  unsigned* ovf = f8a::pvHaccAcquire();
  if (!ovf) return false;
  constexpr size_t smem = triInGemmSmem();
  const dim3 grid = (rowTiles <= 65535) ? dim3((unsigned)nT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * (size_t)nT), 1u);
  gridInGemm80K<<<grid, 128, smem, STREAM>>>(X, Wd, Y, rows, K, N, ovf);
  return true;
}
#endif
#endif

inline const half* blockedWeights(const half* Wp, const half* Wgate, const half* Wgl, int C) {
  static LF_TLS std::map<std::tuple<const half*, const half*, const half*, int>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(cudaFreeAsync(kv.second, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(Wp, Wgate, Wgl, C);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const int nT = 2 * (C >> 6) + ((C + 127) >> 7);
  const size_t nel = (size_t)nT * (size_t)C * 128;
  half* w = poolAllocT<half>(nel);
  packBlockedGemmK<<<blocks(nel), 256, 0, STREAM>>>(Wp, Wgate, Wgl, C, w);
  pdlMarkPack();
  return cache[key] = w;
}

template <int C>
inline void launchTransUpChunk(const float* xRow, const float* sc, const float* of, const half* Wg,
                               half* xLn, P16* gated, size_t r, int I) {
  constexpr size_t smem = triInGemmSmem();
  const unsigned lnBlk = (unsigned)((r + 7) / 8);
#if LF_PAIR_FP16
  lnRowsVecK<C, half><<<lnBlk, 256, 0, STREAM>>>(reinterpret_cast<const half*>(xRow), xLn, r, sc, of);
#else
  lnRowsVecK<C, __nv_bfloat16><<<lnBlk, 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(xRow), xLn, r, sc, of);
#endif
  const int nT = I >> 6;
  const size_t rowTiles = (r + 127) / 128;
  const dim3 grid = (rowTiles <= 65535) ? dim3((unsigned)nT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * (size_t)nT), 1u);
#if LF_TG_H16_SM12 && defined(LF_AF3_MAIN_TU)
#if LF_PAIR_FP16
  if (unsigned* ovf = tgH16Acquire<transUpGemm80K<C, half, true>>()) {
    static LF_TLS bool attrH = false;
    if (!attrH) { smemAttr((transUpGemm80K<C, half, true>), (int)smem); attrH = true; }
    transUpGemm80K<C, half, true><<<grid, 128, smem, STREAM>>>(xLn, Wg, gated, r, I, ovf);
    return;
  }
#else
  if (unsigned* ovf = tgH16Acquire<transUpGemm80K<C, __nv_bfloat16, true>>()) {
    static LF_TLS bool attrH = false;
    if (!attrH) { smemAttr((transUpGemm80K<C, __nv_bfloat16, true>), (int)smem); attrH = true; }
    transUpGemm80K<C, __nv_bfloat16, true><<<grid, 128, smem, STREAM>>>(xLn, Wg, gated, r, I, ovf);
    return;
  }
#endif
#endif
  static LF_TLS bool attr = false;
#if LF_PAIR_FP16
  if (!attr) { smemAttr((transUpGemm80K<C, half>), (int)smem); attr = true; }
  transUpGemm80K<C, half><<<grid, 128, smem, STREAM>>>(xLn, Wg, gated, r, I);
#else
  if (!attr) { smemAttr((transUpGemm80K<C, __nv_bfloat16>), (int)smem); attr = true; }
  transUpGemm80K<C, __nv_bfloat16><<<grid, 128, smem, STREAM>>>(xLn, Wg, gated, r, I);
#endif
}

// (runTransition, which slices the pair as this port does: pairtrack.cuh - af2 includes this file too)
template <int C, bool TR>
inline void launchLnPlane(const float* pair, half* out, int n, int np, const float* sc, const float* of,
                          size_t qBase, size_t cnt, int rmI0, int rmJ, int rmJ0) {
  const unsigned nb = (unsigned)((cnt + 7) / 8);
#if LF_PAIR_FP16
  lnPlaneRectK<C, half, TR><<<nb, 256, 0, STREAM>>>(reinterpret_cast<const half*>(pair), out, n, np, sc, of, qBase, cnt, rmI0, rmJ, rmJ0);
#else
  lnPlaneRectK<C, __nv_bfloat16, TR><<<nb, 256, 0, STREAM>>>(reinterpret_cast<const __nv_bfloat16*>(pair), out, n, np, sc, of, qBase, cnt, rmI0, rmJ, rmJ0);
#endif
}

template <class TA>
inline bool canRunBlocked(int C, int K) {
#if LF_WIDEGEMM80
  if (!PAIR16 || !eligibleCard()) return false;
  if (C != 320 && C != 384 && C != 448 && C != 512) return false;
  if (K <= 0 || K > C || (K & 63) != 0) return false;
  if constexpr (sizeof(TA) == 1) { if (!fp8Tensor()) return false; }
  return true;
#else
  (void)C; (void)K; return false;
#endif
}

template <int C, class TA, bool TR>
inline void launchBlocked(const float* pair, const float* mask, const float* sc, const float* of,
                          const half* Wt, half* xLn, TA* dst, half* t2,
                          int n, int np, int fullAb1, int liveAb1, int nT, size_t planeCs,
                          size_t qBase, size_t cnt, int rmI0, int rmJ, int rmJ0, size_t rmSize) {
  constexpr size_t smem = triInGemmSmem();
  launchLnPlane<C, TR>(pair, xLn, n, np, sc, of, qBase, cnt, rmI0, rmJ, rmJ0);
  const size_t rowTiles = (cnt + 127) / 128;
  const dim3 grid = (rowTiles <= 65535) ? dim3((unsigned)nT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * (size_t)nT), 1u);
#if LF_TG_H16_SM12 && defined(LF_AF3_MAIN_TU)
  if (unsigned* ovf = tgH16Acquire<triInBlockedGemm80K<C, TA, TR, true>>()) {
    static LF_TLS bool attrH = false;
    if (!attrH) { smemAttr((triInBlockedGemm80K<C, TA, TR, true>), (int)smem); attrH = true; }
    triInBlockedGemm80K<C, TA, TR, true><<<grid, 128, smem, STREAM>>>(
        xLn, mask, Wt, dst, t2, n, np, fullAb1, liveAb1, nT, planeCs, qBase, cnt, rmI0, rmJ, rmJ0, rmSize, ovf);
    return;
  }
#endif
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((triInBlockedGemm80K<C, TA, TR>), (int)smem); attr = true; }
  triInBlockedGemm80K<C, TA, TR><<<grid, 128, smem, STREAM>>>(
      xLn, mask, Wt, dst, t2, n, np, fullAb1, liveAb1, nT, planeCs, qBase, cnt, rmI0, rmJ, rmJ0, rmSize);
}

// Compute whole b operand (K live planes) in chunks of <= chunkRows (aligned to 16 so uint4 stores are 16B-aligned).
template <int C, class TA>
inline void runBlockedB(const float* pair, const float* mask, const float* sc, const float* of,
                        const half* wBlk, half* xLn, size_t chunkRows, TA* b, int n, int np, size_t cs, bool tr, int K = C) {
  const int fullAb1 = C >> 6, liveAb1 = K >> 6;
  const size_t step = (chunkRows >= cs) ? cs : ((chunkRows >= 128) ? (chunkRows / 128 * 128) : (chunkRows >= 16 ? (chunkRows / 16 * 16) : std::max<size_t>(1, chunkRows)));
  for (size_t q0 = 0; q0 < cs; q0 += step) {
    const size_t cnt = std::min(step, cs - q0);
    if (tr) launchBlocked<C, TA, true>(pair, mask, sc, of, wBlk, xLn, b, nullptr, n, np, fullAb1, liveAb1, liveAb1, cs, q0, cnt, 0, 0, 0, 0);
    else    launchBlocked<C, TA, false>(pair, mask, sc, of, wBlk, xLn, b, nullptr, n, np, fullAb1, liveAb1, liveAb1, cs, q0, cnt, 0, 0, 0, 0);
  }
}

// Compute a (K live planes) and t2 (all C channels) for a RectMap block, reusing prod as chunked xLn (<= xLnRows).
template <int C, class TA>
inline void runBlockedAT2(const float* pair, const float* mask, const float* sc, const float* of,
                          const half* wBlk, half* xLn, size_t xLnRows, TA* a, half* t2, int n, int np, bool tr,
                          int rmI0, int rmJ, int rmJ0, size_t rmSize, int K = C) {
  const int fullAb1 = C >> 6, liveAb1 = K >> 6, nT2 = (C + 127) >> 7;
  const half* wAT2 = wBlk + (size_t)fullAb1 * (size_t)C * 128;
  const size_t step = (xLnRows >= rmSize) ? rmSize : ((xLnRows >= 128) ? (xLnRows / 128 * 128) : (xLnRows >= 16 ? (xLnRows / 16 * 16) : std::max<size_t>(1, xLnRows)));
  for (size_t q0 = 0; q0 < rmSize; q0 += step) {
    const size_t cnt = std::min(step, rmSize - q0);
    if (tr) launchBlocked<C, TA, true>(pair, mask, sc, of, wAT2, xLn, a, t2, n, np, fullAb1, liveAb1, liveAb1 + nT2, rmSize, q0, cnt, rmI0, rmJ, rmJ0, rmSize);
    else    launchBlocked<C, TA, false>(pair, mask, sc, of, wAT2, xLn, a, t2, n, np, fullAb1, liveAb1, liveAb1 + nT2, rmSize, q0, cnt, rmI0, rmJ, rmJ0, rmSize);
  }
}
#endif  // LF_WIDEGEMM80_HOST_ONLY_TEST

}  // namespace widegemm80
