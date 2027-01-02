// atom80.cuh - fused cross-architecture (sm_80+, non-Hopper/non-B200) atom-block QKV, FFN & Attention kernels on mma.sync:
//   1. atomQkvLn80K<PRE_NORMED, RAW, CHAINED>: coalesced 8-warp AdaLN (unchained or chained, with optional deferred
//      residual/mask fold) + double-buffered 4-matrix [Wq, Wg, Wk, Wv] GEMM in 42 KB SMEM (S=1 / general fallback).
//   2. atomFfnLn80K<UP, HAS_TR2, NO_RES, RAW, SACT>: general 8-warp Transition2 + AdaLN + SwiGLU FFN + epilogue.
//   3. Ampere (80 <= cc < 89) W10 NS=5 Full-Stack Super-Kernels (320 th = 5 samples x 2 N-warps, M=80 = 5 samples x 16 atoms):
//      - atomQkvW10K<CHAINED, START_SRC>: fuses EncoderStart (1) or DecoderBroadcastSkip (2) + 5x-shared exact-f32
//        AdaLN (unchained or chained) + 4-matrix QKV GEMM into 1 kernel (44.5 KB SMEM, 0 B spills on sm_80).
//      - atomFfnW10K<SACT, UP, FUSE_QKV, CHAINED>: fuses Transition2 + 5x-shared exact-f32 AdaLN + SwiGLU FFN
//        (NC=32 for !UP, 2-stage NC=16 3-branch up-gated SwiGLU for Boltz-2 UP when LF_ATOM80_BOLTZ_W10=1) +
//        exact-f32 residual/postMask/act16Out epilogue + optional next-block AdaLN (unchained/chained) + 4-matrix
//        QKV GEMM into 1 super-kernel (48 KB !SACT, 80 KB SACT = 2 CTAs/SM on A100/A30 eliminating intermediate
//        act HBM traffic; 0 B spills on sm_80). Exact f32 residual & conditioning (no --approx needed).
//   4. Ampere (80 <= cc < 89) atomAtt80_2H_K<PACKED_IDS>: 2-head 128-th (4-warp) MMA atom attention with full
//      128B-line cp.async K/V loads across adjacent head pairs, async gate staging, and coalesced 16B uint4 output
//      stores (32 KB SMEM -> 5 blk/SM on A100/A30; 0 B spills on sm_80).
//   All new v2 paths (W10 super-kernels, 2-Head CTA attention, chained AdaLN QKV) are gated to Ampere
//   (80 <= cc < 89); the W10 super-kernels, unchained, also run on an sm_120 under 114 SMs (LF_ATOM80_S5_SM12).
//   Toggleable via -DLF_ATOM80=0 (master) or -DLF_ATOM80_S5=0 / -DLF_ATOM80_S5_SM12=0 / -DLF_ATOM80_ATT2H=0 / -DLF_ATOM80_CHAINED=0.
#pragma once
#include "kshard.h"
#include <map>
#include <set>
#include <tuple>
#include <type_traits>
#include "tc5atom.h"

#ifndef LF_ATOM80
#define LF_ATOM80 1
#endif
#ifndef LF_ATOM80_SAMPLE_LOADS
#define LF_ATOM80_SAMPLE_LOADS 1
#endif
// Extra targets for conditioning reuse in the fused W10 FFN epilogue only.
// Values 1, 2, 4, 8, 16 select sm_86, 87, 89 (with LF_ATOM80_SM89), 120a, 121a.
#ifndef LF_ATOM80_SAMPLE_LOADS_EXT
#define LF_ATOM80_SAMPLE_LOADS_EXT 0
#endif
#if (LF_ATOM80_SAMPLE_LOADS_EXT) < 0 || (LF_ATOM80_SAMPLE_LOADS_EXT) > 31
#error "LF_ATOM80_SAMPLE_LOADS_EXT must be a mask in 0..31"
#endif
// Check the value seen by the preprocessor, which treats unknown names as zero.
static_assert(
    !std::is_same_v<std::remove_cv_t<decltype((LF_ATOM80_SAMPLE_LOADS_EXT))>, bool> &&
    (LF_ATOM80_SAMPLE_LOADS_EXT) >= 0 && (LF_ATOM80_SAMPLE_LOADS_EXT) <= 31 &&
    (LF_ATOM80_SAMPLE_LOADS_EXT) == (
#if (LF_ATOM80_SAMPLE_LOADS_EXT) & 1
      1 +
#endif
#if (LF_ATOM80_SAMPLE_LOADS_EXT) & 2
      2 +
#endif
#if (LF_ATOM80_SAMPLE_LOADS_EXT) & 4
      4 +
#endif
#if (LF_ATOM80_SAMPLE_LOADS_EXT) & 8
      8 +
#endif
#if (LF_ATOM80_SAMPLE_LOADS_EXT) & 16
      16 +
#endif
      0),
    "LF_ATOM80_SAMPLE_LOADS_EXT must be a mask in 0..31");
#ifndef LF_ATOM80_S5
#define LF_ATOM80_S5 1
#endif
// (the sm_120 of an RTX PRO 4000 or an RTX 50 too)
#define LF_ATOM80_S5_ARCH ((__CUDA_ARCH__ >= 800 && (__CUDA_ARCH__ < 890 || (LF_ATOM80_SM89 && __CUDA_ARCH__ == 890))) || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#ifndef LF_ATOM80_ATT2H
#define LF_ATOM80_ATT2H 1
#endif
#ifndef LF_ATOM80_CHAINED
#define LF_ATOM80_CHAINED 1
#endif
#ifndef LF_ATOM80_SM89
#define LF_ATOM80_SM89 1
#endif
#ifndef LF_ATOM80_ATT2H_SM12
#define LF_ATOM80_ATT2H_SM12 1
#endif
#ifndef LF_ATOM80_FFN_ADALN2R_SM12
#define LF_ATOM80_FFN_ADALN2R_SM12 1
#endif
// Boltz-2 up-gated (UP=true) exact 16-bit W10 super-kernel on Ampere (sm_80..sm_88).
// Default 0 until timed and scored alone. 1: sm_80 (A100/A30), Boltz-2 --fp8. 2 (or _ALL=1) opts in sm_86/sm_87 & all models.
#ifndef LF_ATOM80_BOLTZ_W10
#define LF_ATOM80_BOLTZ_W10 0
#endif
#ifndef LF_ATOM80_BOLTZ_W10_ALL
#define LF_ATOM80_BOLTZ_W10_ALL 0
#endif

namespace atom80 {

static constexpr int QKV80_SMEM = 32768 + 8 * 16 * 40 * 2; // 43,008 B (42.0 KB)
static constexpr int QKV_W10_SMEM = 32768 + 10 * 16 * 40 * 2; // 45,568 B (44.5 KB)
static constexpr float ATOM80_LOG2E = 1.4426950408889634074f;

template <bool SACT>
__host__ __device__ constexpr int ffnW10Smem() { return SACT ? 81920 : 49152; }

template <bool UP, bool HAS_TR2, bool NO_RES, bool SACT>
__host__ __device__ constexpr int ffn80Smem() {
  constexpr int prefix = (SACT && !NO_RES) ? 32768 : ((NO_RES && HAS_TR2) ? 16384 : 0);
  constexpr int stages = UP ? 32768 : 49152;
  constexpr int epilog = 8 * 16 * 68 * 4; // 34,816 B
  constexpr int work = stages > epilog ? stages : epilog;
  return prefix + work;
}

__device__ __forceinline__ int xSw128(int r, int c) {
  return r * 128 + (c ^ ((r & 7) << 3));
}
__device__ __forceinline__ int f32Sw64(int r, int c) {
  return r * 64 + (c ^ ((r & 7) << 2));
}
__device__ __forceinline__ int freshTid() {
  int r;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r));
  return r;
}
__device__ __forceinline__ int freshBid() {
  int r;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void loadCond16_320(float* __restrict__ sCond, const float* __restrict__ src, int q0, int q1, int tid) {
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = it * 320 + tid;
    if (idx < 512) {
      const int r = idx >> 5, c4 = (idx & 31) << 2;
      const int qr = q0 + r;
      cpAsync16(sCond + idx * 4, src + (size_t)(qr < q1 ? qr : 0) * 128 + c4, qr < q1);
    }
  }
  cpCommit();
}
__device__ __forceinline__ float4 u2f4(uint2 u) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ uint2 f4u2(float a, float b, float c, float d) {
  const __half2 h0 = __floats2half2_rn(a, b), h1 = __floats2half2_rn(c, d);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}
__device__ __forceinline__ float4 ld4h(const half* p) {
  return u2f4(__ldg(reinterpret_cast<const uint2*>(p)));
}
template <bool RAW>
__device__ __forceinline__ float adaEps() { return RAW ? 0.1f : 1e-5f; }

// Pack W_q, W_g, W_k, W_v [128 K][128 N] -> [8 chunks][2 sides][128 K][32 N]
// ch=0..3: side 0 = Wq[:, ch*32..+31], side 1 = Wk[:, ch*32..+31]
// ch=4..7: side 0 = Wg[:, (ch-4)*32..+31], side 1 = Wv[:, (ch-4)*32..+31]
__global__ void packAtomQkv80K(const half* __restrict__ wq, const half* __restrict__ wg,
                               const half* __restrict__ wk, const half* __restrict__ wv,
                               half* __restrict__ out)
#if LF_OWN(4)
{
  const size_t e8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e8 >= 8192) return;
  const int ch = (int)(e8 >> 10);
  const int loc = (int)(e8 & 1023);
  const int side = loc >> 9;
  const int rem = loc & 511;
  const int k = rem >> 2;
  const int c = (rem & 3) * 8;
  const int part = ch >> 2;
  const int col = ((ch & 3) << 5) + c;
  const half* src = (side == 0) ? (part == 0 ? wq : wg) : (part == 0 ? wk : wv);
  reinterpret_cast<uint4*>(out)[e8] = *reinterpret_cast<const uint4*>(src + (size_t)k * 128 + col);
}
#else
;
#endif

template <bool PRE_NORMED, bool RAW, bool CHAINED = false>
__global__ void __launch_bounds__(256, fitBlocks(3, QKV80_SMEM))
atomQkvLn80K(float* __restrict__ act, const half* __restrict__ prevY, const float* __restrict__ prevGate,
             const half* __restrict__ prevAtt, const float* __restrict__ prevAttGate,
             const float* __restrict__ prevMask,
             const float* __restrict__ qScale, const float* __restrict__ qShift,
             const float* __restrict__ kScale, const float* __restrict__ kShift,
             const half* __restrict__ xqIn, const half* __restrict__ xkIn,
             const half* __restrict__ wQkv,
             half* __restrict__ qg, half* __restrict__ kv,
             int A, int q1)
#if LF_OWN_AF3(2, 5)
{
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (useQkvLn(): onThisCard())
  extern __shared__ __align__(16) uint8_t smem[];
  half* sXq = reinterpret_cast<half*>(smem);
  half* sXk = sXq + 64 * 128;
  half* sOutAll = reinterpret_cast<half*>(smem + 32768);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int row0 = (int)blockIdx.x * 64;
  const int c4 = lane << 2;

  // Phase 1: 8 warps x 8 rows/warp (1 warp per row, coalesced float4 / uint2)
  PDL_WAIT();
  PDL_TRIGGER();
  if constexpr (PRE_NORMED) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int srow = warp * 8 + i;
      const int row = row0 + srow;
      uint2 uq = make_uint2(0u, 0u), uk = make_uint2(0u, 0u);
      if (row < A) {
        uq = __ldg(reinterpret_cast<const uint2*>(xqIn + (size_t)row * 128 + c4));
        uk = __ldg(reinterpret_cast<const uint2*>(xkIn + (size_t)row * 128 + c4));
      }
      *reinterpret_cast<uint2*>(sXq + xSw128(srow, c4)) = uq;
      *reinterpret_cast<uint2*>(sXk + xSw128(srow, c4)) = uk;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int srow = warp * 8 + i;
      const int row = row0 + srow;
      uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
      if (row < A) {
        const int pr = (row < q1) ? row : (int)((unsigned)row % (unsigned)q1);
        float4 v = *reinterpret_cast<const float4*>(act + (size_t)row * 128 + c4);
        if (prevAtt) {
          const float4 ya = ld4h(prevAtt + (size_t)row * 128 + c4);
          const float4 ga = __ldg(reinterpret_cast<const float4*>(prevAttGate + (size_t)pr * 128 + c4));
          v.x += ya.x * ga.x; v.y += ya.y * ga.y; v.z += ya.z * ga.z; v.w += ya.w * ga.w;
        }
        if (prevY) {
          const float4 yy = ld4h(prevY + (size_t)row * 128 + c4);
          const float4 gy = __ldg(reinterpret_cast<const float4*>(prevGate + (size_t)pr * 128 + c4));
          v.x += yy.x * gy.x; v.y += yy.y * gy.y; v.z += yy.z * gy.z; v.w += yy.w * gy.w;
        }
        if (prevAtt || prevY) {
          if (prevMask) {
            const float m = __ldg(prevMask + pr);
            v.x *= m; v.y *= m; v.z *= m; v.w *= m;
          }
          *reinterpret_cast<float4*>(act + (size_t)row * 128 + c4) = v;
        }
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
        const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
        const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
        const float4 qs = __ldg(reinterpret_cast<const float4*>(qScale + (size_t)pr * 128 + c4));
        const float4 qh = __ldg(reinterpret_cast<const float4*>(qShift + (size_t)pr * 128 + c4));
        const float q0v = qs.x * n0 + qh.x, q1v = qs.y * n1 + qh.y, q2v = qs.z * n2 + qh.z, q3v = qs.w * n3 + qh.w;
        hq = f4u2(q0v, q1v, q2v, q3v);
        const float4 ks = __ldg(reinterpret_cast<const float4*>(kScale + (size_t)pr * 128 + c4));
        const float4 kh = __ldg(reinterpret_cast<const float4*>(kShift + (size_t)pr * 128 + c4));
        if constexpr (CHAINED) {
          float s2 = (q0v + q1v) + (q2v + q3v);
#pragma unroll
          for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(~0u, s2, o);
          const float m2 = s2 * (1.f / 128.f);
          const float e0 = q0v - m2, e1 = q1v - m2, e2 = q2v - m2, e3 = q3v - m2;
          float v2 = (e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3);
#pragma unroll
          for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
          const float inv2 = rsqrtf(v2 * (1.f / 128.f) + adaEps<RAW>());
          hk = f4u2(ks.x * (e0 * inv2) + kh.x, ks.y * (e1 * inv2) + kh.y, ks.z * (e2 * inv2) + kh.z, ks.w * (e3 * inv2) + kh.w);
        } else {
          hk = f4u2(ks.x * n0 + kh.x, ks.y * n1 + kh.y, ks.z * n2 + kh.z, ks.w * n3 + kh.w);
        }
      }
      *reinterpret_cast<uint2*>(sXq + xSw128(srow, c4)) = hq;
      *reinterpret_cast<uint2*>(sXk + xSw128(srow, c4)) = hk;
    }
  }
  __syncthreads();

  // Phase 2: Load each warp's 16x128 A-fragments into registers, freeing all 32 KB of sXq+sXk.
  const int side = warp >> 2;
  const int mw = warp & 3;
  const half* myX = side ? sXk : sXq;
  uint32_t xa[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    ldsm4(xa[ks], myX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
  }
  __syncthreads();

  // Phase 3: Double-buffered GEMM over 8 chunks of 32 output columns (sW[2][2][128*32] overlaid on smem[0..32KB)).
  auto sW = [&](int st, int sd) -> half* { return reinterpret_cast<half*>(smem) + (st * 2 + sd) * (128 * 32); };
  auto issue = [&](int ch, int st) {
    const half* srcBase = wQkv + (size_t)ch * 8192;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 256 + tid;
      const int sd = idx >> 9, rem = idx & 511;
      const int k = rem >> 2, c = (rem & 3) * 8;
      cpAsync16(sW(st, sd) + stageSw<32>(k, c), srcBase + (size_t)idx * 8, true);
    }
    cpCommit();
  };

  issue(0, 0);
  issue(1, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
  half* myOut = sOutAll + warp * 16 * 40;
  half* dstBase = side ? kv : qg;
  const int rl0 = lane >> 2;
  const int col8 = (lane & 3) * 8;

#pragma unroll 1
  for (int ch = 0; ch < 8; ++ch) {
    const int st = ch & 1;
    if (ch < 7) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    const half* wSide = sW(st, side);
    float acc[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t kb[4];
      ldsm4t(kb, wSide + stageSw<32>(ks * 16 + kl, cl8));
      mma16816(acc[0], xa[ks], kb[0], kb[1]);
      mma16816(acc[1], xa[ks], kb[2], kb[3]);
      ldsm4t(kb, wSide + stageSw<32>(ks * 16 + kl, 16 + cl8));
      mma16816(acc[2], xa[ks], kb[0], kb[1]);
      mma16816(acc[3], xa[ks], kb[2], kb[3]);
    }
    if (ch + 2 < 8) {
      __syncthreads();
      issue(ch + 2, st);
    }
    // Coalesced 64-byte uint4 store through per-warp 16x40 half staging buffer (80 B/row, 16B aligned, 0 bank conflicts).
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c2 = nt * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOut + g * 40 + c2)       = pack2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<uint32_t*>(myOut + (g + 8) * 40 + c2) = pack2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    const int outOff = ch * 32 + col8;
    const int rA = row0 + mw * 16 + rl0;
    const int rB = rA + 8;
    if (rA < A) *reinterpret_cast<uint4*>(dstBase + (size_t)rA * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + rl0 * 40 + col8);
    if (rB < A) *reinterpret_cast<uint4*>(dstBase + (size_t)rB * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + (rl0 + 8) * 40 + col8);
    __syncwarp();
  }
}
#else
;
#endif

template <bool UP, bool HAS_TR2, bool NO_RES, bool RAW, bool SACT>
__global__ void __launch_bounds__(256, fitBlocks(2, ffn80Smem<UP, HAS_TR2, NO_RES, SACT>()))
atomFfnLn80K(float* __restrict__ act, const half* __restrict__ y,
             const float* __restrict__ gate, const float* __restrict__ scale, const float* __restrict__ shift,
             const half* __restrict__ wTr2, const half* __restrict__ w1t, const half* __restrict__ w2,
             half* __restrict__ out, half* __restrict__ attOut,
             const float* __restrict__ tg, const float* __restrict__ postMask,
             half* __restrict__ act16Out,
             int A, int q1, int I, int roundOut)
#if LF_OWN_AF3(2, 5)
{
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (onThisCard())
  static_assert(!(SACT && NO_RES), "SACT only for !NO_RES");
  constexpr int NC = UP ? 16 : 32;
  constexpr int WORK_OFF = SACT ? 32768 : ((NO_RES && HAS_TR2) ? 16384 : 0);
  constexpr int STG_B = UP ? 16384 : 24576;

  extern __shared__ __align__(16) uint8_t smem[];
  float* sAct = SACT ? reinterpret_cast<float*>(smem) : nullptr;
  uint8_t* work = smem + WORK_OFF;
  half* sX = reinterpret_cast<half*>(work);
  half* sAtt = (NO_RES && HAS_TR2) ? reinterpret_cast<half*>(smem) : (sX + 64 * 128);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int mw = warp >> 1, nw = warp & 1;
  const int row0 = (int)blockIdx.x * 64;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
  const int c4 = lane << 2;

  PDL_WAIT();
  PDL_TRIGGER();

  // Phase 1 (optional): Transition2 = y [64, 128] @ wTr2 [128, 128] -> sAtt [64, 128]
  if constexpr (HAS_TR2) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int piece = it * 256 + tid;
      const int r = piece >> 4, c = (piece & 15) * 8, row = row0 + r;
      cpAsync16(sX + xSw128(r, c), y + (size_t)(row < A ? row : 0) * 128 + c, row < A);
    }
    cpCommit();
    cpWait<0>();
    __syncthreads();
    uint32_t ga[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      ldsm4(ga[ks], sX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
    }
    __syncthreads();

    half* sW0 = reinterpret_cast<half*>(work);
    half* sW1 = sW0 + 64 * 128;
    auto loadTr2 = [&](half* dst, int kBase) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int k = idx >> 4, c = (idx & 15) * 8;
        cpAsync16(dst + w2Sw<128>(k, c), wTr2 + (size_t)(kBase + k) * 128 + c, true);
      }
      cpCommit();
    };
    loadTr2(sW0, 0);
    loadTr2(sW1, 64);

    float att[8][4] = {};
    const int nCol = nw * 64;
    cpWait<1>();
    __syncthreads();
    {
      uint32_t wb[2][4];
      ldsm4t(wb[0], sW0 + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int cur = step & 1, ks = step >> 2, e2 = step & 3;
        if (step + 1 < 16) {
          const int nks = (step + 1) >> 2, ne2 = (step + 1) & 3;
          ldsm4t(wb[cur ^ 1], sW0 + w2Sw<128>(nks * 16 + kl, nCol + ne2 * 16 + cl8));
        }
        mma16816(att[2 * e2],     ga[ks], wb[cur][0], wb[cur][1]);
        mma16816(att[2 * e2 + 1], ga[ks], wb[cur][2], wb[cur][3]);
      }
    }
    cpWait<0>();
    __syncthreads();
    {
      uint32_t wb[2][4];
      ldsm4t(wb[0], sW1 + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int cur = step & 1, ks = 4 + (step >> 2), e2 = step & 3;
        if (step + 1 < 16) {
          const int nks = (step + 1) >> 2, ne2 = (step + 1) & 3;
          ldsm4t(wb[cur ^ 1], sW1 + w2Sw<128>(nks * 16 + kl, nCol + ne2 * 16 + cl8));
        }
        mma16816(att[2 * e2],     ga[ks], wb[cur][0], wb[cur][1]);
        mma16816(att[2 * e2 + 1], ga[ks], wb[cur][2], wb[cur][3]);
      }
    }
    __syncthreads();
    const int rA = mw * 16 + g, rB = rA + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int c2 = nCol + et * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(sAtt + xSw128(rA, c2)) = pack2(att[et][0], att[et][1]);
      *reinterpret_cast<uint32_t*>(sAtt + xSw128(rB, c2)) = pack2(att[et][2], att[et][3]);
    }
    __syncthreads();
  }

  // Phase 2: gatedAddAdaLn (8 warps x 8 rows/warp, 1 warp/row coalesced float4) -> tn in sX
#if LF_ATOM80_FFN_ADALN2R_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  {
    const int rStart = row0 + warp * 8;
    int pr0 = (rStart < A) ? ((rStart < q1) ? rStart : (int)((unsigned)rStart % (unsigned)q1)) : 0;
    auto doRow = [&](bool ok, int srow, int row, float4 v, uint2 ayG, float4 gv, float4 sc, float4 sh) -> uint2 {
      if (!ok) return make_uint2(0u, 0u);
      if constexpr (NO_RES) {
        if constexpr (HAS_TR2) {
          if (attOut) *reinterpret_cast<uint2*>(attOut + (size_t)row * 128 + c4) = *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4));
        }
      } else {
        const uint2 ay = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4)) : ayG;
        const float4 dv = u2f4(ay);
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if constexpr (SACT) {
          *reinterpret_cast<float4*>(sAct + (size_t)srow * 128 + c4) = v;
        } else {
          *reinterpret_cast<float4*>(act + (size_t)row * 128 + c4) = v;
        }
      }
      float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 128.f);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
      return f4u2(sc.x * (d0 * inv) + sh.x, sc.y * (d1 * inv) + sh.y, sc.z * (d2 * inv) + sh.z, sc.w * (d3 * inv) + sh.w);
    };
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const int srow0 = warp * 8 + bi * 2, srow1 = srow0 + 1;
      const int rowA = row0 + srow0, rowB = row0 + srow1;
      const int prA = pr0; if (++pr0 >= q1) pr0 = 0;
      const int prB = pr0; if (++pr0 >= q1) pr0 = 0;
      const bool okA = rowA < A, okB = rowB < A;
      float4 vA{}, vB{}, gvA{}, gvB{}, scA{}, scB{}, shA{}, shB{};
      uint2 ayA{}, ayB{};
      if (okA) {
        vA = *reinterpret_cast<const float4*>(act + (size_t)rowA * 128 + c4);
        if constexpr (!NO_RES) {
          if constexpr (!HAS_TR2) ayA = __ldg(reinterpret_cast<const uint2*>(y + (size_t)rowA * 128 + c4));
          gvA = __ldg(reinterpret_cast<const float4*>(gate + (size_t)prA * 128 + c4));
        }
        scA = __ldg(reinterpret_cast<const float4*>(scale + (size_t)prA * 128 + c4));
        shA = __ldg(reinterpret_cast<const float4*>(shift + (size_t)prA * 128 + c4));
      }
      if (okB) {
        vB = *reinterpret_cast<const float4*>(act + (size_t)rowB * 128 + c4);
        if constexpr (!NO_RES) {
          if constexpr (!HAS_TR2) ayB = __ldg(reinterpret_cast<const uint2*>(y + (size_t)rowB * 128 + c4));
          gvB = __ldg(reinterpret_cast<const float4*>(gate + (size_t)prB * 128 + c4));
        }
        scB = __ldg(reinterpret_cast<const float4*>(scale + (size_t)prB * 128 + c4));
        shB = __ldg(reinterpret_cast<const float4*>(shift + (size_t)prB * 128 + c4));
      }
      *reinterpret_cast<uint2*>(sX + xSw128(srow0, c4)) = doRow(okA, srow0, rowA, vA, ayA, gvA, scA, shA);
      *reinterpret_cast<uint2*>(sX + xSw128(srow1, c4)) = doRow(okB, srow1, rowB, vB, ayB, gvB, scB, shB);
    }
  }
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int srow = warp * 8 + i;
    const int row = row0 + srow;
    uint2 htn = make_uint2(0u, 0u);
    if (row < A) {
      const int pr = (row < q1) ? row : (int)((unsigned)row % (unsigned)q1);
      float4 v = *reinterpret_cast<const float4*>(act + (size_t)row * 128 + c4);
      if constexpr (NO_RES) {
        if constexpr (HAS_TR2) {
          if (attOut) *reinterpret_cast<uint2*>(attOut + (size_t)row * 128 + c4) = *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4));
        }
      } else {
        const uint2 ay = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c4))
                                 : __ldg(reinterpret_cast<const uint2*>(y + (size_t)row * 128 + c4));
        const float4 dv = u2f4(ay);
        const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + (size_t)pr * 128 + c4));
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if constexpr (SACT) {
          *reinterpret_cast<float4*>(sAct + (size_t)srow * 128 + c4) = v;
        } else {
          *reinterpret_cast<float4*>(act + (size_t)row * 128 + c4) = v;
        }
      }
      float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 128.f);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      const float inv = rsqrtf(qv * (1.f / 128.f) + adaEps<RAW>());
      const float4 sc = __ldg(reinterpret_cast<const float4*>(scale + (size_t)pr * 128 + c4));
      const float4 sh = __ldg(reinterpret_cast<const float4*>(shift + (size_t)pr * 128 + c4));
      htn = f4u2(sc.x * (d0 * inv) + sh.x, sc.y * (d1 * inv) + sh.y, sc.z * (d2 * inv) + sh.z, sc.w * (d3 * inv) + sh.w);
    }
    *reinterpret_cast<uint2*>(sX + xSw128(srow, c4)) = htn;
  }
#endif
  __syncthreads();

  // Load tn into registers xa[8][4] -> frees all of work[]
  uint32_t xa[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    ldsm4(xa[ks], sX + xSw128(mw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
  }
  __syncthreads();

  // Phase 3: Double-buffered FFN (Up + SwiGLU + sExch + Down) overlaid on work[]
  auto W1a = [&](int st) -> half* { return reinterpret_cast<half*>(work + st * STG_B); };
  auto W1b = [&](int st) -> half* { return W1a(st) + 128 * NC; };
  auto W1u = [&](int st) -> half* { return W1b(st) + 128 * NC; };
  auto W2s = [&](int st) -> half* { return W1b(st) + (UP ? 2 : 1) * 128 * NC; };

  const int chunks = I / NC;
  auto issue = [&](int j, int st) {
    half *a = W1a(st), *b = W1b(st), *u = W1u(st), *w2p = W2s(st);
    const size_t base1 = (size_t)j * 128 * NC;
    const size_t base2 = (size_t)j * NC * 128;
    if constexpr (UP) {
      const int k1 = tid >> 1, c1 = (tid & 1) * 8;
      const int sw1 = stageSw<16>(k1, c1);
      const size_t so = (size_t)tid * 8;
      cpAsync16(a + sw1, w1t + base1 + so, true);
      cpAsync16(b + sw1, w1t + (size_t)128 * I + base1 + so, true);
      cpAsync16(u + sw1, w1t + (size_t)2 * 128 * I + base1 + so, true);
      const int k2 = tid >> 4, c2 = (tid & 15) * 8;
      cpAsync16(w2p + w2Sw<128>(k2, c2), w2 + base2 + so, true);
    } else {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int idx = q * 256 + tid;
        const size_t so = (size_t)idx * 8;
        const int k1 = idx >> 2, c1 = (idx & 3) * 8;
        const int sw1 = stageSw<32>(k1, c1);
        cpAsync16(a + sw1, w1t + base1 + so, true);
        cpAsync16(b + sw1, w1t + (size_t)128 * I + base1 + so, true);
        const int k2 = idx >> 4, c2 = (idx & 15) * 8;
        cpAsync16(w2p + w2Sw<128>(k2, c2), w2 + base2 + so, true);
      }
    }
    cpCommit();
  };

  issue(0, 0);
  if (chunks > 1) issue(1, 1);

  float acc[8][4] = {};
  const int nCol = nw * 64;

  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    if (j + 1 < chunks) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    half *a = W1a(st), *b = W1b(st), *u = W1u(st), *w2p = W2s(st);

    if constexpr (UP) {
      float ha[4] = {}, hb[4] = {}, hu[4] = {};
      uint32_t fa[2][4], fb[2][4], fu[2][4];
      ldsm4t(fa[0], a + stageSw<16>(kl, cl8));
      ldsm4t(fb[0], b + stageSw<16>(kl, cl8));
      ldsm4t(fu[0], u + stageSw<16>(kl, cl8));
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < 8) {
          ldsm4t(fa[cur ^ 1], a + stageSw<16>((ks + 1) * 16 + kl, cl8));
          ldsm4t(fb[cur ^ 1], b + stageSw<16>((ks + 1) * 16 + kl, cl8));
          ldsm4t(fu[cur ^ 1], u + stageSw<16>((ks + 1) * 16 + kl, cl8));
        }
        const uint32_t fa0 = nw ? fa[cur][2] : fa[cur][0], fa1 = nw ? fa[cur][3] : fa[cur][1];
        const uint32_t fb0 = nw ? fb[cur][2] : fb[cur][0], fb1 = nw ? fb[cur][3] : fb[cur][1];
        const uint32_t fu0 = nw ? fu[cur][2] : fu[cur][0], fu1 = nw ? fu[cur][3] : fu[cur][1];
        mma16816(ha, xa[ks], fa0, fa1);
        mma16816(hb, xa[ks], fb0, fb1);
        mma16816(hu, xa[ks], fu0, fu1);
      }
      auto gt = [&](int e) { const float v = ha[e]; return v * sigmH(v) * hb[e] * hu[e]; };
      const uint32_t p0 = pack2(gt(0), gt(1)), p1 = pack2(gt(2), gt(3));
      __syncthreads();
      uint32_t* exch = reinterpret_cast<uint32_t*>(a);
      exch[((mw * 2 + nw) * 2 + 0) * 32 + lane] = p0;
      exch[((mw * 2 + nw) * 2 + 1) * 32 + lane] = p1;
      __syncthreads();
      uint32_t pa[4];
      pa[0] = (nw == 0) ? p0 : exch[((mw * 2 + 0) * 2 + 0) * 32 + lane];
      pa[1] = (nw == 0) ? p1 : exch[((mw * 2 + 0) * 2 + 1) * 32 + lane];
      pa[2] = (nw == 1) ? p0 : exch[((mw * 2 + 1) * 2 + 0) * 32 + lane];
      pa[3] = (nw == 1) ? p1 : exch[((mw * 2 + 1) * 2 + 1) * 32 + lane];
      uint32_t vb[2][4];
      ldsm4t(vb[0], w2p + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        const int cur = e2 & 1;
        if (e2 + 1 < 4) ldsm4t(vb[cur ^ 1], w2p + w2Sw<128>(kl, nCol + (e2 + 1) * 16 + cl8));
        mma16816(acc[2 * e2],     pa, vb[cur][0], vb[cur][1]);
        mma16816(acc[2 * e2 + 1], pa, vb[cur][2], vb[cur][3]);
      }
    } else {
      float ha[2][4] = {}, hb[2][4] = {};
      uint32_t fa[2][4], fb[2][4];
      const int upCol = nw * 16;
      ldsm4t(fa[0], a + stageSw<32>(kl, upCol + cl8));
      ldsm4t(fb[0], b + stageSw<32>(kl, upCol + cl8));
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < 8) {
          ldsm4t(fa[cur ^ 1], a + stageSw<32>((ks + 1) * 16 + kl, upCol + cl8));
          ldsm4t(fb[cur ^ 1], b + stageSw<32>((ks + 1) * 16 + kl, upCol + cl8));
        }
        mma16816(ha[0], xa[ks], fa[cur][0], fa[cur][1]);
        mma16816(ha[1], xa[ks], fa[cur][2], fa[cur][3]);
        mma16816(hb[0], xa[ks], fb[cur][0], fb[cur][1]);
        mma16816(hb[1], xa[ks], fb[cur][2], fb[cur][3]);
      }
      auto gt = [&](int nt, int e) { const float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; };
      const uint32_t pm[4] = { pack2(gt(0, 0), gt(0, 1)), pack2(gt(0, 2), gt(0, 3)),
                               pack2(gt(1, 0), gt(1, 1)), pack2(gt(1, 2), gt(1, 3)) };
      __syncthreads();
      uint32_t* exch = reinterpret_cast<uint32_t*>(a);
#pragma unroll
      for (int r = 0; r < 4; ++r) exch[((mw * 2 + nw) * 4 + r) * 32 + lane] = pm[r];
      __syncthreads();
      uint32_t pa0[4], pa1[4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        pa0[r] = (nw == 0) ? pm[r] : exch[((mw * 2 + 0) * 4 + r) * 32 + lane];
        pa1[r] = (nw == 1) ? pm[r] : exch[((mw * 2 + 1) * 4 + r) * 32 + lane];
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], w2p + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int cur = step & 1, t = step >> 2, e2 = step & 3;
        if (step + 1 < 8) {
          const int nt = (step + 1) >> 2, ne2 = (step + 1) & 3;
          ldsm4t(vb[cur ^ 1], w2p + w2Sw<128>(nt * 16 + kl, nCol + ne2 * 16 + cl8));
        }
        const uint32_t* pa = (t == 0) ? pa0 : pa1;
        mma16816(acc[2 * e2],     pa, vb[cur][0], vb[cur][1]);
        mma16816(acc[2 * e2 + 1], pa, vb[cur][2], vb[cur][3]);
      }
    }
    if (j + 2 < chunks) {
      __syncthreads();
      issue(j + 2, st);
    }
  }

  // Phase 4: Coalesced epilogue through Ys [8 warps][16 x 68 floats] = 34,816 B overlaid on work[]
  __syncthreads();
  float* Yw = reinterpret_cast<float*>(work) + warp * 16 * 68;
#pragma unroll
  for (int et = 0; et < 8; ++et) {
    const int c8 = et * 8 + tig * 2;
    *reinterpret_cast<float2*>(Yw + g * 68 + c8)       = make_float2(acc[et][0], acc[et][1]);
    *reinterpret_cast<float2*>(Yw + (g + 8) * 68 + c8) = make_float2(acc[et][2], acc[et][3]);
  }
  __syncwarp();
  const int rl0 = lane >> 4;
  const int cl = (lane & 15) * 4;
  const int c = nCol + cl;
#if LF_ATOM80_FFN_ADALN2R_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  if (out) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = rl0 + i * 2;
      const int row = row0 + mw * 16 + lr;
      if (row >= A) continue;
      const float4 a4 = *reinterpret_cast<const float4*>(Yw + lr * 68 + cl);
      *reinterpret_cast<uint2*>(out + (size_t)row * 128 + c) = f4u2(a4.x, a4.y, a4.z, a4.w);
    }
  } else {
    const int rStart = row0 + mw * 16 + rl0;
    int pr0 = (rStart < A) ? ((rStart < q1) ? rStart : (int)((unsigned)rStart % (unsigned)q1)) : 0;
    auto step2 = [&](int& pr) {
      if (q1 == 1) pr = 0;
      else { pr += 2; if (pr >= q1) pr -= q1; }
    };
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const int lrA = rl0 + bi * 4, lrB = lrA + 2;
      const int srowA = mw * 16 + lrA, srowB = srowA + 2;
      const int rowA = row0 + srowA, rowB = row0 + srowB;
      const int prA = pr0; step2(pr0);
      const int prB = pr0; step2(pr0);
      const bool okA = rowA < A, okB = rowB < A;
      float4 xvA{}, xvB{}, tgvA{}, tgvB{}, gvA{}, gvB{};
      uint2 ayA{}, ayB{};
      float pmA = 1.f, pmB = 1.f;
      if (okA) {
        if constexpr (SACT) xvA = *reinterpret_cast<const float4*>(sAct + (size_t)srowA * 128 + c);
        else                xvA = *reinterpret_cast<const float4*>(act + (size_t)rowA * 128 + c);
        if constexpr (NO_RES) {
          gvA = __ldg(reinterpret_cast<const float4*>(gate + (size_t)prA * 128 + c));
          ayA = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srowA, c))
                        : __ldg(reinterpret_cast<const uint2*>(y + (size_t)rowA * 128 + c));
        }
        tgvA = __ldg(reinterpret_cast<const float4*>(tg + (size_t)prA * 128 + c));
        if (postMask) pmA = __ldg(postMask + prA);
      }
      if (okB) {
        if constexpr (SACT) xvB = *reinterpret_cast<const float4*>(sAct + (size_t)srowB * 128 + c);
        else                xvB = *reinterpret_cast<const float4*>(act + (size_t)rowB * 128 + c);
        if constexpr (NO_RES) {
          gvB = __ldg(reinterpret_cast<const float4*>(gate + (size_t)prB * 128 + c));
          ayB = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srowB, c))
                        : __ldg(reinterpret_cast<const uint2*>(y + (size_t)rowB * 128 + c));
        }
        tgvB = __ldg(reinterpret_cast<const float4*>(tg + (size_t)prB * 128 + c));
        if (postMask) pmB = __ldg(postMask + prB);
      }
      auto finishRow = [&](bool ok, int lr, int row, float4 xv, float4 tgv, float4 gv, uint2 ay, float pm) {
        if (!ok) return;
        float4 a4 = *reinterpret_cast<const float4*>(Yw + lr * 68 + cl);
        if constexpr (NO_RES) {
          const float4 av = u2f4(ay);
          xv.x += av.x * gv.x; xv.y += av.y * gv.y; xv.z += av.z * gv.z; xv.w += av.w * gv.w;
        }
        if (roundOut) a4 = u2f4(f4u2(a4.x, a4.y, a4.z, a4.w));
        xv.x += a4.x * tgv.x; xv.y += a4.y * tgv.y; xv.z += a4.z * tgv.z; xv.w += a4.w * tgv.w;
        if (postMask) { xv.x *= pm; xv.y *= pm; xv.z *= pm; xv.w *= pm; }
        *reinterpret_cast<float4*>(act + (size_t)row * 128 + c) = xv;
        if (act16Out) *reinterpret_cast<uint2*>(act16Out + (size_t)row * 128 + c) = f4u2(xv.x, xv.y, xv.z, xv.w);
      };
      finishRow(okA, lrA, rowA, xvA, tgvA, gvA, ayA, pmA);
      finishRow(okB, lrB, rowB, xvB, tgvB, gvB, ayB, pmB);
    }
  }
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int lr = rl0 + i * 2;
    const int srow = mw * 16 + lr;
    const int row = row0 + srow;
    if (row >= A) continue;
    float4 a4 = *reinterpret_cast<const float4*>(Yw + lr * 68 + cl);
    if (out) {
      *reinterpret_cast<uint2*>(out + (size_t)row * 128 + c) = f4u2(a4.x, a4.y, a4.z, a4.w);
    } else {
      const int pr = (row < q1) ? row : (int)((unsigned)row % (unsigned)q1);
      float4 xv;
      if constexpr (SACT) {
        xv = *reinterpret_cast<const float4*>(sAct + (size_t)srow * 128 + c);
      } else {
        xv = *reinterpret_cast<const float4*>(act + (size_t)row * 128 + c);
      }
      if constexpr (NO_RES) {
        const float4 gv = __ldg(reinterpret_cast<const float4*>(gate + (size_t)pr * 128 + c));
        const uint2 ay = HAS_TR2 ? *reinterpret_cast<const uint2*>(sAtt + xSw128(srow, c))
                                 : __ldg(reinterpret_cast<const uint2*>(y + (size_t)row * 128 + c));
        const float4 av = u2f4(ay);
        xv.x += av.x * gv.x; xv.y += av.y * gv.y; xv.z += av.z * gv.z; xv.w += av.w * gv.w;
      }
      const float4 tgv = __ldg(reinterpret_cast<const float4*>(tg + (size_t)pr * 128 + c));
      if (roundOut) {
        a4 = u2f4(f4u2(a4.x, a4.y, a4.z, a4.w));
      }
      xv.x += a4.x * tgv.x; xv.y += a4.y * tgv.y; xv.z += a4.z * tgv.z; xv.w += a4.w * tgv.w;
      if (postMask) {
        const float m = __ldg(postMask + pr);
        xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
      }
      *reinterpret_cast<float4*>(act + (size_t)row * 128 + c) = xv;
      if (act16Out) {
        *reinterpret_cast<uint2*>(act16Out + (size_t)row * 128 + c) = f4u2(xv.x, xv.y, xv.z, xv.w);
      }
    }
  }
#endif
}
#else
;
#endif

#include "atomfew12.cuh"
struct QkvW10Args {
  float* act;
  const float *qScale, *qShift, *kScale, *kShift;
  const half* wQkv;
  half *qg, *kv;
  const float *stQ, *stX;
  const int* stIdx;
  const float *stGm, *stQm, *stWp;
  size_t stN;
  int q1, stDense;
};

#if LF_ATOM80_SAMPLE_LOADS && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
#define LF_ATOM80_SAMPLE_DEVICE 1
#else
#define LF_ATOM80_SAMPLE_DEVICE 0
#endif
#if (LF_ATOM80_SAMPLE_LOADS) && defined(__CUDA_ARCH__) && LF_OWN(5) && LF_ATOM80_S5_ARCH && \
    ((__CUDA_ARCH__ == 860  && ((LF_ATOM80_SAMPLE_LOADS_EXT) & 1)) || \
     (__CUDA_ARCH__ == 870  && ((LF_ATOM80_SAMPLE_LOADS_EXT) & 2)) || \
     (__CUDA_ARCH__ == 890  && ((LF_ATOM80_SAMPLE_LOADS_EXT) & 4)) || \
     (__CUDA_ARCH__ == 1200 && ((LF_ATOM80_SAMPLE_LOADS_EXT) & 8)) || \
     (__CUDA_ARCH__ == 1210 && ((LF_ATOM80_SAMPLE_LOADS_EXT) & 16)))
#define LF_ATOM80_FFN_SAMPLE_DEVICE 1
#else
#define LF_ATOM80_FFN_SAMPLE_DEVICE LF_ATOM80_SAMPLE_DEVICE
#endif
#if LF_ATOM80_FFN_SAMPLE_DEVICE
// During normalization, keep a query's conditioning in registers
// across samples. Each warp handles eight rows and writes the usual sample-major layout.
struct SampleCond {
  float4 qs, qh, ks, kh, tg;
};
template <bool GATE, class Row>
__device__ __forceinline__ void sampleRows(int warp, int q0, int q1, int c4,
    const float* qScale, const float* qShift, const float* kScale, const float* kShift, const float* tg, Row row) {
  auto group = [&](int lr, int start, int count) {
    const int qr = q0 + lr;
    SampleCond v{};
    if (qr < q1) {
      const size_t i = (size_t)qr * 128 + c4;
      v.qs = __ldg(reinterpret_cast<const float4*>(qScale + i));
      v.qh = __ldg(reinterpret_cast<const float4*>(qShift + i));
      v.ks = __ldg(reinterpret_cast<const float4*>(kScale + i));
      v.kh = __ldg(reinterpret_cast<const float4*>(kShift + i));
      if constexpr (GATE) v.tg = __ldg(reinterpret_cast<const float4*>(tg + i));
    }
#pragma unroll
    for (int s = 0; s < count; ++s) row(lr, start + s, v);
  };
  if (warp < 8) {
    group(warp, 0, 5);
    group(warp + 8, 0, 3);
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) group(8 + (warp - 8) * 4 + i, 3, 2);
  }
}
#endif

// W10 NS=5 Start+QKV kernel (320 threads = 5 samples x 2 sides, M=80 = 5 samples x 16 atoms):
//   START_SRC == 0: read existing act
//   START_SRC == 1: fuse encoderStart (act = stQ + (pos[ai] @ stWp) * stQm) + AdaLN + QKV
//   START_SRC == 2: fuse broadcastSkip (act = (proj[ai/dense] + skip) * stQm) + AdaLN + QKV
template <bool CHAINED, int START_SRC>
__global__ void __launch_bounds__(320, fitBlocks(2, QKV_W10_SMEM))
atomQkvW10K(const QkvW10Args p)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && LF_ATOM80_S5_ARCH
  extern __shared__ __align__(16) uint8_t smem[];
  half* sXq = reinterpret_cast<half*>(smem);
  half* sXk = sXq + 80 * 128; // 40,960 B total for sXq + sXk

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sw = warp >> 1, nw = warp & 1;
  const int q0 = (int)blockIdx.x * 16;
  const int c4 = lane << 2;
  const int baseRow = sw * p.q1 + q0;

  float4 wp0 = make_float4(0.f, 0.f, 0.f, 0.f), wp1 = wp0, wp2 = wp0;
  if constexpr (START_SRC == 1) {
    wp0 = __ldg(reinterpret_cast<const float4*>(p.stWp + c4));
    wp1 = __ldg(reinterpret_cast<const float4*>(p.stWp + 128 + c4));
    wp2 = __ldg(reinterpret_cast<const float4*>(p.stWp + 256 + c4));
  }
  PDL_WAIT();
  PDL_TRIGGER();

  // Phase 1: 10 warps x 8 rows/warp -> exact f32 act + f16 sXq/sXk (5x L1-shared conditioning across 5 samples)
#if LF_ATOM80_SAMPLE_DEVICE
  sampleRows<false>(warp, q0, p.q1, c4, p.qScale, p.qShift, p.kScale, p.kShift, nullptr,
                    [&](int lr, int sw, const SampleCond& cond) {
    const int baseRow = sw * p.q1 + q0;
#else
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int lr = nw * 8 + i;
#endif
    const int qr = q0 + lr;
    uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
    if (qr < p.q1) {
      const int row = baseRow + lr;
      float4 v;
      if constexpr (START_SRC == 0) {
        v = *reinterpret_cast<const float4*>(p.act + (size_t)row * 128 + c4);
      } else if constexpr (START_SRC == 1) {
        const float gm = __ldg(p.stGm + qr);
        const float qm = __ldg(p.stQm + qr);
        const float4 qs0 = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)qr * 128 + c4));
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm != 0.f) {
          const int ai = __ldg(p.stIdx + qr);
          const float* pp = p.stX + ((size_t)ai + (size_t)sw * p.stN) * 3;
          const float p0 = __ldg(pp), p1 = __ldg(pp + 1), p2 = __ldg(pp + 2);
          u.x = fmaf(p0, wp0.x, fmaf(p1, wp1.x, p2 * wp2.x));
          u.y = fmaf(p0, wp0.y, fmaf(p1, wp1.y, p2 * wp2.y));
          u.z = fmaf(p0, wp0.z, fmaf(p1, wp1.z, p2 * wp2.z));
          u.w = fmaf(p0, wp0.w, fmaf(p1, wp1.w, p2 * wp2.w));
        }
        v = make_float4(fmaf(u.x, qm, qs0.x), fmaf(u.y, qm, qs0.y), fmaf(u.z, qm, qs0.z), fmaf(u.w, qm, qs0.w));
        *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = v;
      } else {
        const float gm = __ldg(p.stGm + qr);
        const float qm = __ldg(p.stQm + qr);
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm != 0.f) {
          const int raw = __ldg(p.stIdx + qr);
          const int tok = (p.stDense == 24) ? (int)((unsigned)raw / 24u) : (int)((unsigned)raw / (unsigned)p.stDense);
          u = __ldg(reinterpret_cast<const float4*>(p.stX + ((size_t)tok + (size_t)sw * p.stN) * 128 + c4));
        }
        const float4 sk = __ldg(reinterpret_cast<const float4*>(p.stQ + (size_t)row * 128 + c4));
        v = make_float4((u.x + sk.x) * qm, (u.y + sk.y) * qm, (u.z + sk.z) * qm, (u.w + sk.w) * qm);
        *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = v;
      }
#if __CUDA_ARCH__ >= 1200      // encoderStart2DK's and broadcastSkip2DK's one-pass LayerNorm, to the bit
      float sum = (v.x + v.y) + (v.z + v.w);
      float ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#pragma unroll
      for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); ss += __shfl_xor_sync(~0u, ss, o); }
      const float mean = sum * (1.f / 128.f);
      const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + 1e-5f), mi = -mean * inv;
      const float n0 = fmaf(v.x, inv, mi), n1 = fmaf(v.y, inv, mi), n2 = fmaf(v.z, inv, mi), n3 = fmaf(v.w, inv, mi);
#else
      float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 128.f);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      const float inv = rsqrtf(qv * (1.f / 128.f) + 1e-5f);
      const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
#endif
#if LF_ATOM80_SAMPLE_DEVICE
      const float4 qs = cond.qs, qh = cond.qh, ks = cond.ks, kh = cond.kh;
#else
      const float4 qs = __ldg(reinterpret_cast<const float4*>(p.qScale + (size_t)qr * 128 + c4));
      const float4 qh = __ldg(reinterpret_cast<const float4*>(p.qShift + (size_t)qr * 128 + c4));
#endif
      const float q0v = qs.x * n0 + qh.x, q1v = qs.y * n1 + qh.y, q2v = qs.z * n2 + qh.z, q3v = qs.w * n3 + qh.w;
      hq = f4u2(q0v, q1v, q2v, q3v);
#if !LF_ATOM80_SAMPLE_DEVICE
      const float4 ks = __ldg(reinterpret_cast<const float4*>(p.kScale + (size_t)qr * 128 + c4));
      const float4 kh = __ldg(reinterpret_cast<const float4*>(p.kShift + (size_t)qr * 128 + c4));
#endif
      if constexpr (CHAINED) {
        float s2 = (q0v + q1v) + (q2v + q3v);
#pragma unroll
        for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(~0u, s2, o);
        const float m2 = s2 * (1.f / 128.f);
        const float e0 = q0v - m2, e1 = q1v - m2, e2 = q2v - m2, e3 = q3v - m2;
        float v2 = (e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3);
#pragma unroll
        for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
        const float inv2 = rsqrtf(v2 * (1.f / 128.f) + 1e-5f);
        hk = f4u2(ks.x * (e0 * inv2) + kh.x, ks.y * (e1 * inv2) + kh.y, ks.z * (e2 * inv2) + kh.z, ks.w * (e3 * inv2) + kh.w);
      } else {
        hk = f4u2(ks.x * n0 + kh.x, ks.y * n1 + kh.y, ks.z * n2 + kh.z, ks.w * n3 + kh.w);
      }
    }
    *reinterpret_cast<uint2*>(sXq + xSw128(sw * 16 + lr, c4)) = hq;
    *reinterpret_cast<uint2*>(sXk + xSw128(sw * 16 + lr, c4)) = hk;
#if LF_ATOM80_SAMPLE_DEVICE
  });
#else
  }
#endif
  __syncthreads();

  // Phase 2: Load each warp's 16x128 A-fragments (nw=0 -> QG from sXq, nw=1 -> KV from sXk)
  const half* myX = nw ? sXk : sXq;
  uint32_t xa[8][4];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    ldsm4(xa[ks], myX + xSw128(sw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
  }
  __syncthreads();

  // Phase 3: Double-buffered 4-matrix QKV GEMM over 8 chunks of 32 output columns
  auto sW = [&](int st, int sd) -> half* { return reinterpret_cast<half*>(smem) + (st * 2 + sd) * (128 * 32); };
  half* myOut = reinterpret_cast<half*>(smem + 32768) + warp * 16 * 40;
  auto issue = [&](int ch, int st) {
    const half* srcBase = p.wQkv + (size_t)ch * 8192;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = it * 320 + tid;
      if (idx < 1024) cpAsync16(sW(st, idx >> 9) + stageSw<32>((idx & 511) >> 2, (idx & 3) * 8), srcBase + (size_t)idx * 8, true);
    }
    cpCommit();
  };
  issue(0, 0);
  issue(1, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
  half* dstBase = nw ? p.kv : p.qg;
  const int rl0 = lane >> 2, col8 = (lane & 3) * 8;
#pragma unroll 1
  for (int ch = 0; ch < 8; ++ch) {
    const int st = ch & 1;
    if (ch < 7) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    const half* wSide = sW(st, nw);
    float acc[4][4] = {};
    uint32_t kb[2][4];
    ldsm4t(kb[0], wSide + stageSw<32>(kl, cl8));
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      ldsm4t(kb[1], wSide + stageSw<32>(ks * 16 + kl, 16 + cl8));
      mma16816(acc[0], xa[ks], kb[0][0], kb[0][1]);
      mma16816(acc[1], xa[ks], kb[0][2], kb[0][3]);
      if (ks + 1 < 8) ldsm4t(kb[0], wSide + stageSw<32>((ks + 1) * 16 + kl, cl8));
      mma16816(acc[2], xa[ks], kb[1][0], kb[1][1]);
      mma16816(acc[3], xa[ks], kb[1][2], kb[1][3]);
    }
    if (ch + 2 < 8) { __syncthreads(); issue(ch + 2, st); }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c2 = nt * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(myOut + g * 40 + c2)       = pack2(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<uint32_t*>(myOut + (g + 8) * 40 + c2) = pack2(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    const int outOff = ch * 32 + col8;
    const int qrA = q0 + rl0, qrB = qrA + 8;
    if (qrA < p.q1) *reinterpret_cast<uint4*>(dstBase + (size_t)(baseRow + rl0) * 256 + outOff)     = *reinterpret_cast<const uint4*>(myOut + rl0 * 40 + col8);
    if (qrB < p.q1) *reinterpret_cast<uint4*>(dstBase + (size_t)(baseRow + rl0 + 8) * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + (rl0 + 8) * 40 + col8);
    __syncwarp();
  }
#else
  (void)p;
#endif
}
#else
;
#endif

struct FqW10Args {
  float* act;
  const half* y;
  const float *gate, *scale, *shift;
  const half *wTr2, *w1t, *w2;
  const float *tg, *postMask;
  half* act16Out;
  const float *nextQScale, *nextQShift, *nextKScale, *nextKShift;
  const half* nextWQkv;
  half *qg, *kv;
  int q1, I, roundOut;
};

// W10 NS=5 FFN (+ optional fused next-block QKV) super-kernel:
//   320 threads = 5 samples x 2 N-warps (M=80 = 5 samples x 16 atoms).
//   !SACT (48 KB): 2-stage NC=32 -> 2 CTAs/SM (20 warps/SM) on 100 KB cards.
//    SACT (80 KB): 40 KB sAct + 32 KB 2-stage W1 + 8 KB W2 -> 2 CTAs/SM (20 warps/SM) on A100/A30 with 0 act HBM round-trip.
//   0 B stack / 0 B spills on sm_80, 8 bytes of stack on sm_120 (freshTid/freshBid prevents ptxas live-range hoisting across Phase 3).
template <bool SACT, bool UP, bool FUSE_QKV, bool CHAINED>
__global__ void __launch_bounds__(320, fitBlocks(2, ffnW10Smem<SACT>()))
atomFfnW10K(const FqW10Args p)
#if LF_OWN(5)
{
#if defined(__CUDA_ARCH__) && LF_ATOM80_S5_ARCH
  if constexpr (UP && (__CUDA_ARCH__ < 800 || __CUDA_ARCH__ >= 890)) {
    (void)p;
    return;
  } else {
  constexpr int SACT_B = SACT ? 40960 : 0;
  extern __shared__ __align__(16) uint8_t smem[];

  PDL_WAIT();
  PDL_TRIGGER();

  // Phase 1: Transition2 (y @ wTr2 -> sBuf)
  {
    const int tid = freshTid(), q0 = freshBid() * 16;
    const int warp = tid >> 5, lane = tid & 31, sw = warp >> 1, nw = warp & 1;
    uint8_t* work = smem + SACT_B;
    half* sBuf = reinterpret_cast<half*>(work);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int piece = it * 320 + tid;
      const int sr = piece >> 4, c = (piece & 15) * 8;
      const int sIdx = sr >> 4, lr = sr & 15, qr = q0 + lr;
      cpAsync16(sBuf + xSw128(sr, c), p.y + (size_t)(qr < p.q1 ? (sIdx * p.q1 + qr) : 0) * 128 + c, qr < p.q1);
    }
    cpCommit(); cpWait<0>(); __syncthreads();
    uint32_t ga[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) ldsm4(ga[ks], sBuf + xSw128(sw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
    __syncthreads();
    half* sW0 = reinterpret_cast<half*>(work);
    half* sW1 = sW0 + 64 * 128;
    auto loadTr2Half = [&](half* dst, int kBase) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = it * 320 + tid;
        if (idx < 1024) cpAsync16(dst + w2Sw<128>(idx >> 4, (idx & 15) * 8), p.wTr2 + (size_t)(kBase + (idx >> 4)) * 128 + (idx & 15) * 8, true);
      }
      cpCommit();
    };
    loadTr2Half(sW0, 0); loadTr2Half(sW1, 64);
    float att[8][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8, nCol = nw * 64;
    cpWait<1>(); __syncthreads();
    {
      uint32_t wb[2][4];
      ldsm4t(wb[0], sW0 + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int cur = step & 1, ks = step >> 2, e2 = step & 3;
        if (step + 1 < 16) ldsm4t(wb[cur ^ 1], sW0 + w2Sw<128>(((step + 1) >> 2) * 16 + kl, nCol + ((step + 1) & 3) * 16 + cl8));
        mma16816(att[2 * e2], ga[ks], wb[cur][0], wb[cur][1]);
        mma16816(att[2 * e2 + 1], ga[ks], wb[cur][2], wb[cur][3]);
      }
    }
    cpWait<0>(); __syncthreads();
    {
      uint32_t wb[2][4];
      ldsm4t(wb[0], sW1 + w2Sw<128>(kl, nCol + cl8));
#pragma unroll
      for (int step = 0; step < 16; ++step) {
        const int cur = step & 1, ks = 4 + (step >> 2), e2 = step & 3;
        if (step + 1 < 16) ldsm4t(wb[cur ^ 1], sW1 + w2Sw<128>(((step + 1) >> 2) * 16 + kl, nCol + ((step + 1) & 3) * 16 + cl8));
        mma16816(att[2 * e2], ga[ks], wb[cur][0], wb[cur][1]);
        mma16816(att[2 * e2 + 1], ga[ks], wb[cur][2], wb[cur][3]);
      }
    }
    __syncthreads();
    const int g = lane >> 2, tig = lane & 3, rA = sw * 16 + g, rB = rA + 8;
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int c2 = nCol + et * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(sBuf + xSw128(rA, c2)) = pack2(att[et][0], att[et][1]);
      *reinterpret_cast<uint32_t*>(sBuf + xSw128(rB, c2)) = pack2(att[et][2], att[et][3]);
    }
    __syncthreads();
  }

  // Phase 2: 5x-shared SMEM conditioning + exact f32 gatedAddAdaLn -> sBuf
  {
    const int tid = freshTid(), q0 = freshBid() * 16;
    const int warp = tid >> 5, lane = tid & 31, sw = warp >> 1, nw = warp & 1;
    const int c4 = lane << 2, baseRow = sw * p.q1 + q0;
    float* sAct = SACT ? reinterpret_cast<float*>(smem) : nullptr;
    uint8_t* work = smem + SACT_B;
    half* sBuf = reinterpret_cast<half*>(work);
    float* sGate  = reinterpret_cast<float*>(work + 20480);
    float* sScale = sGate + 16 * 128;
    float* sShift = SACT ? nullptr : (sScale + 16 * 128);
    loadCond16_320(sGate, p.gate, q0, p.q1, tid);
    loadCond16_320(sScale, p.scale, q0, p.q1, tid);
    if constexpr (!SACT) loadCond16_320(sShift, p.shift, q0, p.q1, tid);
    cpWait<0>(); __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = nw * 8 + i, qr = q0 + lr;
      uint2 htn = make_uint2(0u, 0u);
      if (qr < p.q1) {
        const int row = baseRow + lr;
        float4 v = *reinterpret_cast<const float4*>(p.act + (size_t)row * 128 + c4);
        const float4 dv = u2f4(*reinterpret_cast<const uint2*>(sBuf + xSw128(sw * 16 + lr, c4)));
        const float4 gv = *reinterpret_cast<const float4*>(sGate + lr * 128 + c4);
        v.x += dv.x * gv.x; v.y += dv.y * gv.y; v.z += dv.z * gv.z; v.w += dv.w * gv.w;
        if constexpr (SACT) *reinterpret_cast<float4*>(sAct + (size_t)(sw * 16 + lr) * 128 + c4) = v;
        else *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = v;
        float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
        const float inv = rsqrtf(qv * (1.f / 128.f) + 1e-5f);
        const float4 sc = *reinterpret_cast<const float4*>(sScale + lr * 128 + c4);
        const float4 sh = SACT ? __ldg(reinterpret_cast<const float4*>(p.shift + (size_t)qr * 128 + c4))
                               : *reinterpret_cast<const float4*>(sShift + lr * 128 + c4);
        htn = f4u2(sc.x * (d0 * inv) + sh.x, sc.y * (d1 * inv) + sh.y, sc.z * (d2 * inv) + sh.z, sc.w * (d3 * inv) + sh.w);
      }
      *reinterpret_cast<uint2*>(sBuf + xSw128(sw * 16 + lr, c4)) = htn;
    }
    __syncthreads();
  }

  // Phase 3: NC=32 Up + SwiGLU + Partner Exchange + Down
  float acc[8][4] = {};
  {
    const int tid = freshTid();
    const int warp = tid >> 5, lane = tid & 31, sw = warp >> 1, nw = warp & 1;
    uint8_t* work = smem + SACT_B;
    half* sBuf = reinterpret_cast<half*>(work);
    uint32_t xa[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) ldsm4(xa[ks], sBuf + xSw128(sw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
    __syncthreads();

    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
    const int nCol = nw * 64;

    if constexpr (UP) {
      // Boltz-2 UP=true: 2-stage NC=16 (W1a 4KB + W1b 4KB + W1u 4KB + W2 4KB = 16 KB/stage x 2 = 32 KB <= 40 KB work).
      constexpr int STG_B = 16384;
      const int chunks = p.I >> 4;
      auto W1a = [&](int st) -> half* { return reinterpret_cast<half*>(work + st * STG_B); };
      auto W1b = [&](int st) -> half* { return W1a(st) + 128 * 16; };
      auto W1u = [&](int st) -> half* { return W1b(st) + 128 * 16; };
      auto W2s = [&](int st) -> half* { return W1u(st) + 128 * 16; };
      auto issueUp = [&](int j, int st) {
        half *a = W1a(st), *b = W1b(st), *u = W1u(st), *w2p = W2s(st);
        const size_t base1 = (size_t)j * 128 * 16, base2 = (size_t)j * 16 * 128;
        if (tid < 256) {
          const size_t so = (size_t)tid * 8;
          const int sw1 = stageSw<16>(tid >> 1, (tid & 1) * 8);
          cpAsync16(a + sw1, p.w1t + base1 + so, true);
          cpAsync16(b + sw1, p.w1t + (size_t)128 * p.I + base1 + so, true);
          cpAsync16(u + sw1, p.w1t + (size_t)2 * 128 * p.I + base1 + so, true);
          cpAsync16(w2p + w2Sw<128>(tid >> 4, (tid & 15) * 8), p.w2 + base2 + so, true);
        }
        cpCommit();
      };
      issueUp(0, 0);
      if (chunks > 1) issueUp(1, 1);
#pragma unroll 1
      for (int j = 0; j < chunks; ++j) {
        const int st = j & 1;
        if (j + 1 < chunks) cpWait<1>(); else cpWait<0>();
        __syncthreads();
        half *a = W1a(st), *b = W1b(st), *u = W1u(st), *w2p = W2s(st);
        float ha[4] = {}, hb[4] = {}, hu[4] = {};
        uint32_t f[4];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int off = stageSw<16>(ks * 16 + kl, cl8);
          ldsm4t(f, a + off);
          mma16816(ha, xa[ks], nw ? f[2] : f[0], nw ? f[3] : f[1]);
          ldsm4t(f, b + off);
          mma16816(hb, xa[ks], nw ? f[2] : f[0], nw ? f[3] : f[1]);
          ldsm4t(f, u + off);
          mma16816(hu, xa[ks], nw ? f[2] : f[0], nw ? f[3] : f[1]);
        }
        auto gt = [&](int e) { const float v = ha[e]; return v * sigmH(v) * hb[e] * hu[e]; };
        const uint32_t p0 = pack2(gt(0), gt(1)), p1 = pack2(gt(2), gt(3));
        __syncthreads();
        uint32_t* exch = reinterpret_cast<uint32_t*>(a);
        exch[((sw * 2 + nw) * 2 + 0) * 32 + lane] = p0;
        exch[((sw * 2 + nw) * 2 + 1) * 32 + lane] = p1;
        __syncthreads();
        uint32_t pa[4];
        pa[0] = (nw == 0) ? p0 : exch[((sw * 2 + 0) * 2 + 0) * 32 + lane];
        pa[1] = (nw == 0) ? p1 : exch[((sw * 2 + 0) * 2 + 1) * 32 + lane];
        pa[2] = (nw == 1) ? p0 : exch[((sw * 2 + 1) * 2 + 0) * 32 + lane];
        pa[3] = (nw == 1) ? p1 : exch[((sw * 2 + 1) * 2 + 1) * 32 + lane];
        uint32_t vb[4];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
          ldsm4t(vb, w2p + w2Sw<128>(kl, nCol + e2 * 16 + cl8));
          mma16816(acc[2 * e2],     pa, vb[0], vb[1]);
          mma16816(acc[2 * e2 + 1], pa, vb[2], vb[3]);
        }
        if (j + 2 < chunks) { __syncthreads(); issueUp(j + 2, st); }
      }
    } else {
    const int upCol = nw * 16;
    const int chunks = p.I >> 5;

    auto computeUp = [&](half* a, half* b, uint32_t (&pm)[4]) {
      float ha[2][4] = {}, hb[2][4] = {};
      uint32_t f[4];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        ldsm4t(f, a + stageSw<32>(ks * 16 + kl, upCol + cl8));
        mma16816(ha[0], xa[ks], f[0], f[1]);
        mma16816(ha[1], xa[ks], f[2], f[3]);
        ldsm4t(f, b + stageSw<32>(ks * 16 + kl, upCol + cl8));
        mma16816(hb[0], xa[ks], f[0], f[1]);
        mma16816(hb[1], xa[ks], f[2], f[3]);
      }
      auto gt = [&](int nt, int e) { const float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; };
      pm[0] = pack2(gt(0, 0), gt(0, 1)); pm[1] = pack2(gt(0, 2), gt(0, 3));
      pm[2] = pack2(gt(1, 0), gt(1, 1)); pm[3] = pack2(gt(1, 2), gt(1, 3));
    };

    auto computeDown = [&](half* w2p, uint32_t* exch, const uint32_t (&pm)[4]) {
      uint32_t vb[4];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        uint32_t pa[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) pa[r] = (nw == t) ? pm[r] : exch[((sw * 2 + t) * 4 + r) * 32 + lane];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) {
          ldsm4t(vb, w2p + w2Sw<128>(t * 16 + kl, nCol + e2 * 16 + cl8));
          mma16816(acc[2 * e2],     pa, vb[0], vb[1]);
          mma16816(acc[2 * e2 + 1], pa, vb[2], vb[3]);
        }
      }
    };

    if constexpr (!SACT) {
      constexpr int STG_B = 24576;
      auto W1a = [&](int st) -> half* { return reinterpret_cast<half*>(work + st * STG_B); };
      auto W1b = [&](int st) -> half* { return W1a(st) + 128 * 32; };
      auto W2s = [&](int st) -> half* { return W1b(st) + 128 * 32; };
      auto issue = [&](int j, int st) {
        half *a = W1a(st), *b = W1b(st), *w2p = W2s(st);
        const size_t base1 = (size_t)j * 128 * 32, base2 = (size_t)j * 32 * 128;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int idx = q * 320 + tid;
          if (idx < 512) {
            const size_t so = (size_t)idx * 8;
            const int sw1 = stageSw<32>(idx >> 2, (idx & 3) * 8);
            cpAsync16(a + sw1, p.w1t + base1 + so, true);
            cpAsync16(b + sw1, p.w1t + (size_t)128 * p.I + base1 + so, true);
            cpAsync16(w2p + w2Sw<128>(idx >> 4, (idx & 15) * 8), p.w2 + base2 + so, true);
          }
        }
        cpCommit();
      };
      issue(0, 0);
      if (chunks > 1) issue(1, 1);
#pragma unroll 1
      for (int j = 0; j < chunks; ++j) {
        const int st = j & 1;
        if (j + 1 < chunks) cpWait<1>(); else cpWait<0>();
        __syncthreads();
        half *a = W1a(st), *b = W1b(st), *w2p = W2s(st);
        uint32_t pm[4];
        computeUp(a, b, pm);
        __syncthreads();
        uint32_t* exch = reinterpret_cast<uint32_t*>(a);
#pragma unroll
        for (int r = 0; r < 4; ++r) exch[((sw * 2 + nw) * 4 + r) * 32 + lane] = pm[r];
        __syncthreads();
        computeDown(w2p, exch, pm);
        if (j + 2 < chunks) { __syncthreads(); issue(j + 2, st); }
      }
    } else {
      // SACT=1: 2-stage W1 (32 KB) + 1-stage W2 (8 KB) = 40 KB work + 40 KB sAct = 80 KB (2 blk/SM on A100/A30)
      auto W1a = [&](int st) -> half* { return reinterpret_cast<half*>(work + st * 16384); };
      auto W1b = [&](int st) -> half* { return W1a(st) + 128 * 32; };
      half* sW2 = reinterpret_cast<half*>(work + 32768);
      auto issueW1 = [&](int j, int st) {
        half *a = W1a(st), *b = W1b(st);
        const size_t base1 = (size_t)j * 128 * 32;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int idx = q * 320 + tid;
          if (idx < 512) {
            const size_t so = (size_t)idx * 8;
            const int sw1 = stageSw<32>(idx >> 2, (idx & 3) * 8);
            cpAsync16(a + sw1, p.w1t + base1 + so, true);
            cpAsync16(b + sw1, p.w1t + (size_t)128 * p.I + base1 + so, true);
          }
        }
        cpCommit();
      };
      auto issueW2 = [&](int j) {
        const size_t base2 = (size_t)j * 32 * 128;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int idx = q * 320 + tid;
          if (idx < 512) cpAsync16(sW2 + w2Sw<128>(idx >> 4, (idx & 15) * 8), p.w2 + base2 + (size_t)idx * 8, true);
        }
        cpCommit();
      };
      issueW1(0, 0);
      issueW2(0);
#pragma unroll 1
      for (int j = 0; j < chunks; ++j) {
        const int st = j & 1;
        cpWait<1>(); __syncthreads();
        half *a = W1a(st), *b = W1b(st);
        uint32_t pm[4];
        computeUp(a, b, pm);
        __syncthreads();
        uint32_t* exch = reinterpret_cast<uint32_t*>(a);
#pragma unroll
        for (int r = 0; r < 4; ++r) exch[((sw * 2 + nw) * 4 + r) * 32 + lane] = pm[r];
        cpWait<0>(); __syncthreads();
        if (j + 1 < chunks) issueW1(j + 1, st ^ 1);
        computeDown(sW2, exch, pm);
        if (j + 1 < chunks) { __syncthreads(); issueW2(j + 1); }
      }
    }
    }
  }

  // Phase 4 (+ optional Phase 5 fused next-block AdaLN + 4-matrix QKV GEMM)
  __syncthreads();
  const int tid = freshTid(), q0 = freshBid() * 16;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int sw = warp >> 1, nw = warp & 1;
  const int baseRow = sw * p.q1 + q0, nCol = nw * 64;
  float* sAct = SACT ? reinterpret_cast<float*>(smem) : nullptr;
  uint8_t* work = smem + SACT_B;

  if constexpr (!FUSE_QKV) {
    float* sTg = SACT ? nullptr : reinterpret_cast<float*>(work);
    float* Yw = reinterpret_cast<float*>(SACT ? work : (work + 8192)) + warp * 16 * 64;
    if constexpr (!SACT) { loadCond16_320(sTg, p.tg, q0, p.q1, tid); cpWait<0>(); __syncthreads(); }
#pragma unroll
    for (int et = 0; et < 8; ++et) {
      const int c2 = et * 8 + tig * 2;
      *reinterpret_cast<float2*>(Yw + f32Sw64(g, c2))     = make_float2(acc[et][0], acc[et][1]);
      *reinterpret_cast<float2*>(Yw + f32Sw64(g + 8, c2)) = make_float2(acc[et][2], acc[et][3]);
    }
    __syncwarp();
    const int rl0 = lane >> 4, cl = (lane & 15) * 4, c = nCol + cl;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = rl0 + i * 2, qr = q0 + lr;
      if (qr >= p.q1) continue;
      const int row = baseRow + lr;
      float4 a4 = *reinterpret_cast<const float4*>(Yw + f32Sw64(lr, cl));
      if (p.roundOut) a4 = u2f4(f4u2(a4.x, a4.y, a4.z, a4.w));
      float4 xv = SACT ? *reinterpret_cast<const float4*>(sAct + (size_t)(sw * 16 + lr) * 128 + c)
                       : *reinterpret_cast<const float4*>(p.act + (size_t)row * 128 + c);
      const float4 tgv = SACT ? __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)qr * 128 + c))
                              : *reinterpret_cast<const float4*>(sTg + lr * 128 + c);
      xv.x += a4.x * tgv.x; xv.y += a4.y * tgv.y; xv.z += a4.z * tgv.z; xv.w += a4.w * tgv.w;
      if (p.postMask) {
        const float m = __ldg(p.postMask + qr);
        xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
      }
      *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c) = xv;
      if (p.act16Out) *reinterpret_cast<uint2*>(p.act16Out + (size_t)row * 128 + c) = f4u2(xv.x, xv.y, xv.z, xv.w);
    }
  } else {
    half* sFfnH = reinterpret_cast<half*>(work);
    half* sXk   = sFfnH + 80 * 128;
    float* sTg  = SACT ? nullptr : reinterpret_cast<float*>(work + 40960);
    if constexpr (!SACT) loadCond16_320(sTg, p.tg, q0, p.q1, tid);
    {
      const int rA = sw * 16 + g, rB = rA + 8;
#pragma unroll
      for (int et = 0; et < 8; ++et) {
        const int c2 = nCol + et * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(sFfnH + xSw128(rA, c2)) = pack2(acc[et][0], acc[et][1]);
        *reinterpret_cast<uint32_t*>(sFfnH + xSw128(rB, c2)) = pack2(acc[et][2], acc[et][3]);
      }
    }
    if constexpr (!SACT) cpWait<0>();
    __syncthreads();
    const int c4 = lane << 2;
#if LF_ATOM80_FFN_SAMPLE_DEVICE
    sampleRows<SACT>(warp, q0, p.q1, c4, p.nextQScale, p.nextQShift, p.nextKScale, p.nextKShift, p.tg,
                     [&](int lr, int sw, const SampleCond& cond) {
      const int baseRow = sw * p.q1 + q0, qr = q0 + lr;
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = nw * 8 + i, qr = q0 + lr;
#endif
      uint2 hq = make_uint2(0u, 0u), hk = make_uint2(0u, 0u);
      if (qr < p.q1) {
        const int row = baseRow + lr;
        float4 xv = SACT ? *reinterpret_cast<const float4*>(sAct + (size_t)(sw * 16 + lr) * 128 + c4)
                         : *reinterpret_cast<const float4*>(p.act + (size_t)row * 128 + c4);
        const float4 a4 = u2f4(*reinterpret_cast<const uint2*>(sFfnH + xSw128(sw * 16 + lr, c4)));
#if LF_ATOM80_FFN_SAMPLE_DEVICE
        const float4 tgv = SACT ? cond.tg : *reinterpret_cast<const float4*>(sTg + lr * 128 + c4);
#else
        const float4 tgv = SACT ? __ldg(reinterpret_cast<const float4*>(p.tg + (size_t)qr * 128 + c4))
                                : *reinterpret_cast<const float4*>(sTg + lr * 128 + c4);
#endif
        xv.x += a4.x * tgv.x; xv.y += a4.y * tgv.y; xv.z += a4.z * tgv.z; xv.w += a4.w * tgv.w;
        if (p.postMask) {
          const float m = __ldg(p.postMask + qr);
          xv.x *= m; xv.y *= m; xv.z *= m; xv.w *= m;
        }
        *reinterpret_cast<float4*>(p.act + (size_t)row * 128 + c4) = xv;
        float sum = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 128.f);
        const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
        float qv = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
        const float inv = rsqrtf(qv * (1.f / 128.f) + 1e-5f);
        const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
#if LF_ATOM80_FFN_SAMPLE_DEVICE
        const float4 qs = cond.qs, qh = cond.qh, ks = cond.ks, kh = cond.kh;
#else
        const float4 qs = __ldg(reinterpret_cast<const float4*>(p.nextQScale + (size_t)qr * 128 + c4));
        const float4 qh = __ldg(reinterpret_cast<const float4*>(p.nextQShift + (size_t)qr * 128 + c4));
#endif
        const float q0v = qs.x * n0 + qh.x, q1v = qs.y * n1 + qh.y, q2v = qs.z * n2 + qh.z, q3v = qs.w * n3 + qh.w;
        hq = f4u2(q0v, q1v, q2v, q3v);
#if !LF_ATOM80_FFN_SAMPLE_DEVICE
        const float4 ks = __ldg(reinterpret_cast<const float4*>(p.nextKScale + (size_t)qr * 128 + c4));
        const float4 kh = __ldg(reinterpret_cast<const float4*>(p.nextKShift + (size_t)qr * 128 + c4));
#endif
        if constexpr (CHAINED) {
          float s2 = (q0v + q1v) + (q2v + q3v);
#pragma unroll
          for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(~0u, s2, o);
          const float m2 = s2 * (1.f / 128.f);
          const float e0 = q0v - m2, e1 = q1v - m2, e2 = q2v - m2, e3 = q3v - m2;
          float v2 = (e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3);
#pragma unroll
          for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
          const float inv2 = rsqrtf(v2 * (1.f / 128.f) + 1e-5f);
          hk = f4u2(ks.x * (e0 * inv2) + kh.x, ks.y * (e1 * inv2) + kh.y, ks.z * (e2 * inv2) + kh.z, ks.w * (e3 * inv2) + kh.w);
        } else {
          hk = f4u2(ks.x * n0 + kh.x, ks.y * n1 + kh.y, ks.z * n2 + kh.z, ks.w * n3 + kh.w);
        }
      }
      *reinterpret_cast<uint2*>(sFfnH + xSw128(sw * 16 + lr, c4)) = hq;
      *reinterpret_cast<uint2*>(sXk   + xSw128(sw * 16 + lr, c4)) = hk;
#if LF_ATOM80_FFN_SAMPLE_DEVICE
    });
#else
    }
#endif
    __syncthreads();
    const half* myX = nw ? sXk : sFfnH;
    uint32_t xq[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) ldsm4(xq[ks], myX + xSw128(sw * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3)));
    __syncthreads();
    auto sW = [&](int st, int sd) -> half* { return reinterpret_cast<half*>(smem) + (st * 2 + sd) * (128 * 32); };
    half* myOut = reinterpret_cast<half*>(smem + 32768) + warp * 16 * 40;
    auto issueQkv = [&](int ch, int st) {
      const half* srcBase = p.nextWQkv + (size_t)ch * 8192;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = it * 320 + tid;
        if (idx < 1024) cpAsync16(sW(st, idx >> 9) + stageSw<32>((idx & 511) >> 2, (idx & 3) * 8), srcBase + (size_t)idx * 8, true);
      }
      cpCommit();
    };
    issueQkv(0, 0); issueQkv(1, 1);
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
    half* dstBase = nw ? p.kv : p.qg;
    const int rl0 = lane >> 2, col8 = (lane & 3) * 8;
#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) {
      const int st = ch & 1;
      if (ch < 7) cpWait<1>(); else cpWait<0>();
      __syncthreads();
      const half* wSide = sW(st, nw);
      float oq[4][4] = {};
      uint32_t kb[2][4];
      ldsm4t(kb[0], wSide + stageSw<32>(kl, cl8));
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        ldsm4t(kb[1], wSide + stageSw<32>(ks * 16 + kl, 16 + cl8));
        mma16816(oq[0], xq[ks], kb[0][0], kb[0][1]); mma16816(oq[1], xq[ks], kb[0][2], kb[0][3]);
        if (ks + 1 < 8) ldsm4t(kb[0], wSide + stageSw<32>((ks + 1) * 16 + kl, cl8));
        mma16816(oq[2], xq[ks], kb[1][0], kb[1][1]); mma16816(oq[3], xq[ks], kb[1][2], kb[1][3]);
      }
      if (ch + 2 < 8) { __syncthreads(); issueQkv(ch + 2, st); }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c2 = nt * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(myOut + g * 40 + c2)       = pack2(oq[nt][0], oq[nt][1]);
        *reinterpret_cast<uint32_t*>(myOut + (g + 8) * 40 + c2) = pack2(oq[nt][2], oq[nt][3]);
      }
      __syncwarp();
      const int outOff = ch * 32 + col8;
      const int qrA = q0 + rl0, qrB = qrA + 8;
      if (qrA < p.q1) *reinterpret_cast<uint4*>(dstBase + (size_t)(baseRow + rl0) * 256 + outOff)     = *reinterpret_cast<const uint4*>(myOut + rl0 * 40 + col8);
      if (qrB < p.q1) *reinterpret_cast<uint4*>(dstBase + (size_t)(baseRow + rl0 + 8) * 256 + outOff) = *reinterpret_cast<const uint4*>(myOut + (rl0 + 8) * 40 + col8);
      __syncwarp();
    }
  }
  }
#else
  (void)p;
#endif
}
#else
;
#endif

#undef LF_ATOM80_FFN_SAMPLE_DEVICE
#undef LF_ATOM80_SAMPLE_DEVICE

// 2-Head CTA AtomAttention on sm_80+ (128 th = 4 warps = 2 adjacent heads x 2 query halves, 32 KB SMEM):
//   - Full 128B cache-line cp.async K/V loads spanning both adjacent heads (h0, h0+1) simultaneously
//   - Half-rate packedIds / q2kIdx loads per CTA
//   - Async 16B gate staging + coalesced 16B uint4 output stores through dead SMEM (0 B stack/spills sm_75..sm_120)
template <bool PACKED_IDS>
__global__ void __launch_bounds__(128, fitBlocks(5, 32768))
atomAtt80_2H_K(const half* __restrict__ qg, const float* __restrict__ qBias,
               const half* __restrict__ kvAtomAll, const int* __restrict__ q2kIdx, const float* __restrict__ q2kMask,
               size_t q1, const half* __restrict__ pairLogitsH, half* __restrict__ out,
               int heads, float scale, int subsets, float outScale,
               const uint16_t* __restrict__ packedIds)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && (__CUDA_ARCH__ < 890 || (LF_ATOM80_SM89 && __CUDA_ARCH__ == 890) || (LF_ATOM80_ATT2H_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)))
  constexpr int D = 32, KEYS = 128, HALF_K = 64, LD = 32;
  __shared__ __align__(16) half Ks[2][KEYS * LD]; // 16 KB
  __shared__ __align__(16) half Vs[2][KEYS * LD]; // 16 KB

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int lh = warp >> 1, lw = warp & 1;

  const int hp = (int)blockIdx.x;
  const unsigned subu = (unsigned)subsets;
  const unsigned sample = (unsigned)blockIdx.y;
  const unsigned ss = subu - 1u - (unsigned)blockIdx.z;
  const int h0 = hp * 2, h = h0 + lh;
  const int s = (int)(sample * subu + ss);

  const int rowOff = tid >> 3;       // 0..15
  const int col8   = (tid & 7) * 8;  // 0..56 (cols 0..31 -> h0, 32..63 -> h0+1)
  const int kHead  = col8 >> 5;      // 0 or 1
  const int kCol   = col8 & 31;      // 0, 8, 16, 24

  int kIdx[8];
  bool ok[8];
  if constexpr (PACKED_IDS) {
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(packedIds) + (size_t)ss * 16 + rowOff);
    const unsigned ws[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned v = (ws[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
      ok[i] = (v & 0x8000u) != 0u;
      kIdx[i] = (int)(v & 0x7fffu);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int key = i * 16 + rowOff;
      const size_t gk = (size_t)ss * KEYS + key;
      const int idx = __ldg(q2kIdx + gk);
      const float mask = __ldg(q2kMask + gk);
      ok[i] = (mask != 0.f && idx >= 0);
      kIdx[i] = ok[i] ? idx : 0;
    }
  }

  const uint2* pl2 = reinterpret_cast<const uint2*>(pairLogitsH) + (((size_t)ss * heads + h) * 32 + lw * 16) * 32 + lane;
  uint2 b2 = __ldca(pl2);

  PDL_WAIT();
  PDL_TRIGGER();

  const int Wd = heads * D, W2 = 2 * Wd;
  const size_t sampOff = (size_t)sample * q1;
  const half* kvBase = kvAtomAll + sampOff * (unsigned)W2 + h0 * D + col8;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int key = i * 16 + rowOff;
    const int cs = kCol ^ (((key >> 1) & 3) * 8);
    const half* src = kvBase + (size_t)(unsigned)kIdx[i] * (unsigned)W2;
    cpAsync16(Ks[kHead] + key * LD + cs, src, ok[i]);
    cpAsync16(Vs[kHead] + key * LD + cs, src + Wd, ok[i]);
  }
  cpCommit();
#pragma unroll
  for (int i = 4; i < 8; ++i) {
    const int key = i * 16 + rowOff;
    const int cs = kCol ^ (((key >> 1) & 3) * 8);
    const half* src = kvBase + (size_t)(unsigned)kIdx[i] * (unsigned)W2;
    cpAsync16(Ks[kHead] + key * LD + cs, src, ok[i]);
    cpAsync16(Vs[kHead] + key * LD + cs, src + Wd, ok[i]);
  }
  cpCommit();

  const int r0 = lw * 16 + g;
  const uint32_t i0 = (uint32_t)s * 32u + (uint32_t)r0;
  const float qs = scale * ATOM80_LOG2E;
  auto toH2 = [](uint32_t u) -> __half2 { __half2 r; memcpy(&r, &u, 4); return r; };
  uint32_t qa[2][4];
  {
    auto q2 = [&](uint32_t row, int e, float2 qb) -> uint32_t {
      float2 f = __half22float2(__ldg(reinterpret_cast<const half2*>(qg + (size_t)row * W2 + h * D + e)));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int e = ks * 16 + tig * 2;
      const float2 qb0 = qBias ? __ldg(reinterpret_cast<const float2*>(qBias + h * D + e)) : make_float2(0.f, 0.f);
      const float2 qb1 = qBias ? __ldg(reinterpret_cast<const float2*>(qBias + h * D + e + 8)) : make_float2(0.f, 0.f);
      qa[ks][0] = q2(i0, e, qb0); qa[ks][1] = q2(i0 + 8u, e, qb0); qa[ks][2] = q2(i0, e + 8, qb1); qa[ks][3] = q2(i0 + 8u, e + 8, qb1);
    }
  }

  auto ex2_h2 = [](uint32_t x) -> uint32_t {
    uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
  };
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float o[4][4] = {};
  half* myKs = Ks[lh];
  half* myVs = Vs[lh];

  cpWait<1>(); __syncthreads();
  {
    float sv[8][4];
    uint32_t kb[4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      ldsm4(kb, myKs + (nt * 8 + (lane & 7)) * LD + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8);
      const float2 f0 = __half22float2(toH2(b2.x)), f1 = __half22float2(toH2(b2.y));
      sv[nt][0] = f0.x; sv[nt][1] = f0.y; sv[nt][2] = f1.x; sv[nt][3] = f1.y;
      b2 = __ldg(pl2 + (nt + 1) * 32);
      mma16816(sv[nt], qa[0], kb[0], kb[1]);
      mma16816(sv[nt], qa[1], kb[2], kb[3]);
      m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
      m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
    uint32_t vb[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[4];
      pa[0] = ex2_h2(pack2(sv[2 * t][0] - m0, sv[2 * t][1] - m0));
      pa[1] = ex2_h2(pack2(sv[2 * t][2] - m1, sv[2 * t][3] - m1));
      pa[2] = ex2_h2(pack2(sv[2 * t + 1][0] - m0, sv[2 * t + 1][1] - m0));
      pa[3] = ex2_h2(pack2(sv[2 * t + 1][2] - m1, sv[2 * t + 1][3] - m1));
      const float2 f0 = __half22float2(__hadd2(toH2(pa[0]), toH2(pa[2])));
      const float2 f1 = __half22float2(__hadd2(toH2(pa[1]), toH2(pa[3])));
      l0 += f0.x + f0.y; l1 += f1.x + f1.y;
      ldsm4t(vb, myVs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ ((lane >> 1) & 3)) * 8);
      mma16816(o[0], pa, vb[0], vb[1]); mma16816(o[1], pa, vb[2], vb[3]);
      ldsm4t(vb, myVs + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ ((lane >> 1) & 3)) * 8);
      mma16816(o[2], pa, vb[0], vb[1]); mma16816(o[3], pa, vb[2], vb[3]);
    }
  }
  cpWait<0>(); __syncthreads();
  {
    const int t2 = freshTid(), w2 = t2 >> 5, l2 = t2 & 31, g2 = l2 >> 2, tig2 = l2 & 3;
    const int lh2 = w2 >> 1, lw2 = w2 & 1;
    const int h2 = (int)blockIdx.x * 2 + lh2;
    const uint32_t i2 = (uint32_t)s * 32u + (uint32_t)(lw2 * 16 + g2);
    half* gw = Vs[lh2] + lw2 * 512 + g2 * 32 + (tig2 ^ ((g2 >> 1) & 3)) * 8;
    const half* gs = qg + (size_t)i2 * W2 + Wd + h2 * D + tig2 * 8;
    cpAsync16(gw, gs, true);
    cpAsync16(gw + 256, gs + 8 * W2, true);
    cpCommit();
  }
  {
    float sv[8][4];
    float m0_1 = -1e30f, m1_1 = -1e30f;
    uint32_t kb[4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      ldsm4(kb, myKs + (HALF_K + nt * 8 + (lane & 7)) * LD + ((lane >> 3) ^ ((lane >> 1) & 3)) * 8);
      const float2 f0 = __half22float2(toH2(b2.x)), f1 = __half22float2(toH2(b2.y));
      sv[nt][0] = f0.x; sv[nt][1] = f0.y; sv[nt][2] = f1.x; sv[nt][3] = f1.y;
      if (nt + 1 < 8) b2 = __ldg(pl2 + (8 + nt + 1) * 32);
      mma16816(sv[nt], qa[0], kb[0], kb[1]);
      mma16816(sv[nt], qa[1], kb[2], kb[3]);
      m0_1 = fmaxf(m0_1, fmaxf(sv[nt][0], sv[nt][1]));
      m1_1 = fmaxf(m1_1, fmaxf(sv[nt][2], sv[nt][3]));
    }
    m0_1 = fmaxf(m0_1, __shfl_xor_sync(~0u, m0_1, 1)); m0_1 = fmaxf(m0_1, __shfl_xor_sync(~0u, m0_1, 2));
    m1_1 = fmaxf(m1_1, __shfl_xor_sync(~0u, m1_1, 1)); m1_1 = fmaxf(m1_1, __shfl_xor_sync(~0u, m1_1, 2));
    const float m0_new = fmaxf(m0, m0_1), m1_new = fmaxf(m1, m1_1);
    const float alpha0 = exp2f(m0 - m0_new), alpha1 = exp2f(m1 - m1_new);
    l0 *= alpha0; l1 *= alpha1;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[et][0] *= alpha0; o[et][1] *= alpha0; o[et][2] *= alpha1; o[et][3] *= alpha1;
    }
    uint32_t vb[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[4];
      pa[0] = ex2_h2(pack2(sv[2 * t][0] - m0_new, sv[2 * t][1] - m0_new));
      pa[1] = ex2_h2(pack2(sv[2 * t][2] - m1_new, sv[2 * t][3] - m1_new));
      pa[2] = ex2_h2(pack2(sv[2 * t + 1][0] - m0_new, sv[2 * t + 1][1] - m0_new));
      pa[3] = ex2_h2(pack2(sv[2 * t + 1][2] - m1_new, sv[2 * t + 1][3] - m1_new));
      const float2 f0 = __half22float2(__hadd2(toH2(pa[0]), toH2(pa[2])));
      const float2 f1 = __half22float2(__hadd2(toH2(pa[1]), toH2(pa[3])));
      l0 += f0.x + f0.y; l1 += f1.x + f1.y;
      ldsm4t(vb, myVs + (HALF_K + t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((lane >> 4) ^ ((lane >> 1) & 3)) * 8);
      mma16816(o[0], pa, vb[0], vb[1]); mma16816(o[1], pa, vb[2], vb[3]);
      ldsm4t(vb, myVs + (HALF_K + t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LD + ((2 + (lane >> 4)) ^ ((lane >> 1) & 3)) * 8);
      mma16816(o[2], pa, vb[0], vb[1]); mma16816(o[3], pa, vb[2], vb[3]);
    }
  }
  cpWait<0>(); __syncwarp();
  const int t3 = freshTid(), w3 = t3 >> 5, l3 = t3 & 31, g3 = l3 >> 2, tig3 = l3 & 3;
  const int lh3 = w3 >> 1, lw3 = w3 & 1;
  const int h3 = (int)blockIdx.x * 2 + lh3;
  const uint32_t i3 = (uint32_t)s * 32u + (uint32_t)(lw3 * 16 + g3);
  uint32_t gg0[4], gg1[4];
  {
    half* gr = Vs[lh3] + lw3 * 512 + (l3 & 7) * 32 + ((l3 >> 3) ^ ((l3 >> 1) & 3)) * 8;
    ldsm4(gg0, gr); ldsm4(gg1, gr + 256);
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  const float inv0 = fdividef(outScale, l0), inv1 = fdividef(outScale, l1);
  auto sg2 = [](uint32_t u) -> uint32_t {
    uint32_t hh, t, r;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hh) : "r"(u), "r"(0x38003800u));
    asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(hh));
    asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(r) : "r"(t), "r"(0x38003800u));
    return r;
  };
  half* sOut = Ks[lh3] + lw3 * 16 * 40;
#pragma unroll
  for (int et = 0; et < 4; ++et) {
    uint32_t r0, r1;
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r0) : "r"(pack2(o[et][0] * inv0, o[et][1] * inv0)), "r"(sg2(gg0[et])));
    asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r1) : "r"(pack2(o[et][2] * inv1, o[et][3] * inv1)), "r"(sg2(gg1[et])));
    const int c2 = et * 8 + tig3 * 2;
    *reinterpret_cast<uint32_t*>(sOut + g3 * 40 + c2)       = r0;
    *reinterpret_cast<uint32_t*>(sOut + (g3 + 8) * 40 + c2) = r1;
  }
  __syncwarp();
  *reinterpret_cast<uint4*>(out + (size_t)i3 * Wd + (unsigned)h3 * D + tig3 * 8)       = *reinterpret_cast<const uint4*>(sOut + g3 * 40 + tig3 * 8);
  *reinterpret_cast<uint4*>(out + (size_t)(i3 + 8u) * Wd + (unsigned)h3 * D + tig3 * 8) = *reinterpret_cast<const uint4*>(sOut + (g3 + 8) * 40 + tig3 * 8);
#else
  (void)qg; (void)qBias; (void)kvAtomAll; (void)q2kIdx; (void)q2kMask; (void)q1;
  (void)pairLogitsH; (void)out; (void)heads; (void)scale; (void)subsets; (void)outScale; (void)packedIds;
#endif
}
#else
;
#endif

// The cards these are for: sm_80 and up without Hopper's own kernels, and not a B200. Warm, 400 and 1,000 tokens, five models, the
// diffusion with them: A100 -1.0 to -3.4%, L40S -1.8 to -4.9%, RTX PRO 6000 -2.4 to -4.4%, B200 +0.1 to +5.0% (its atom kernels
// before them were fused already). Every card as far from --f32 with them as without.
inline bool onThisCard() { return !hopperKernels() && bf16Kernels() && ccMajor() >= 8 && ccMajor() != 10; }
// Strict Ampere gate (sm_80..sm_87): keeps T4 (sm_75), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120) untouched.
inline bool legacyAmpere() { const int cc = ccOf(); return !hopperKernels() && bf16Kernels() && ((cc >= 80 && cc < 89) || (LF_ATOM80_SM89 && cc == 89)); }

// atom.cuh also asks onAmpere() for permission to use chained QKV.
// Keep the two mma.sync-only callers below on the strict card test.
inline bool onAmpere() {
#if defined(LF_AF3_MAIN_TU) && (LF_TC5_ATOM & 1)
  if (ccOf() == 100) return tc5atom::ready(tc5atom::Qkv);
#endif
  return legacyAmpere();
}

inline bool useAggr16() {
#if !LF_ATOM80
  return false;
#else
  return onThisCard();
#endif
}

inline bool useQkvLn(int C, int Wd, size_t A, size_t q1, bool preNormed) {
#if !LF_ATOM80
  (void)C; (void)Wd; (void)A; (void)q1; (void)preNormed;
  return false;
#else
#if defined(LF_AF3_MAIN_TU) && (LF_TC5_ATOM & 1)
  if (ccOf() == 100) return Wd == 128 && tc5atom::shape(C, A, q1) && tc5atom::ready(tc5atom::Qkv);
#endif
  if (!onThisCard()) return false;
  return C == 128 && Wd == 128 && q1 > 0 && (preNormed ? A >= 4096 : A >= 64) && fitsSmem(QKV80_SMEM);
#endif
}

inline bool useFfnLn(int C, int I, size_t A, size_t q1, bool up, bool hasTr2, bool noRes) {
#if !LF_ATOM80
  (void)C; (void)I; (void)A; (void)q1; (void)up; (void)hasTr2; (void)noRes;
  return false;
#else
#if defined(LF_AF3_MAIN_TU) && (LF_TC5_ATOM & 2)
  if (ccOf() == 100)
    return I == 256 && !(noRes && up) && tc5atom::shape(C, A, q1) &&
           tc5atom::ready(up ? tc5atom::FfnUp : tc5atom::Ffn, hasTr2);
#endif
  if (!onThisCard()) return false;
  if (C != 128 || q1 == 0 || A < 64) return false;
  const int nc = up ? 16 : 32;
  if (I < nc || (I % nc) != 0) return false;
  const int needSmem = noRes
      ? (hasTr2 ? (up ? ffn80Smem<true, true, true, false>() : ffn80Smem<false, true, true, false>())
                : (up ? ffn80Smem<true, false, true, false>() : ffn80Smem<false, false, true, false>()))
      : (up ? ffn80Smem<true, true, false, false>() : ffn80Smem<false, true, false, false>());
  return fitsSmem((size_t)needSmem);
#endif
}

LF_ONCE_H const half* packQkvW(const half* wq, const half* wg, const half* wk, const half* wv, bool& fresh)
#if LF_BODY_H
{
  static LF_TLS std::map<std::tuple<const half*, const half*, const half*, const half*>, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) CK(lfFree(kv.second));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(wq, wg, wk, wv);
  auto it = cache.find(key);
  if (it != cache.end()) { fresh = false; return it->second; }
  fresh = true;
  half* pw = nullptr;
  CK(keptMalloc(&pw, (size_t)4 * 128 * 128 * sizeof(half)));
  if (capturingNow()) {
    CaptureRelaxed scope;
    // A first pack during capture cannot rely on an eager step having prepared a cuBLAS handle.
    static LF_TLS cudaStream_t s = nullptr;
    if (!s) CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    packAtomQkv80K<<<32, 256, 0, s>>>(wq, wg, wk, wv, pw);
    CK(cudaStreamSynchronize(s));
  } else {
    packAtomQkv80K<<<32, 256, 0, STREAM>>>(wq, wg, wk, wv, pw);
    if (pdlOn()) pdlMarkPack();
  }
  return cache[key] = pw;
}
#else
;
#endif

template <bool PRE_NORMED, bool RAW, bool CHAINED>
inline void launchQkvLn(float* act, const half* prevY, const float* prevGate,
                        const half* prevAtt, const float* prevAttGate, const float* prevMask,
                        const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                        const half* xqIn, const half* xkIn, const half* wQkv, half* qg, half* kv,
                        int A, int q1, bool fresh) {
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((atomQkvLn80K<PRE_NORMED, RAW, CHAINED>), QKV80_SMEM);
    attr = true;
  }
  const unsigned nb = (unsigned)((A + 63) / 64);
  if (!fresh && pdlOn()) {
    pdlLaunch(atomQkvLn80K<PRE_NORMED, RAW, CHAINED>, dim3(nb), dim3(256), (size_t)QKV80_SMEM,
              act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
              qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1);
  } else {
    atomQkvLn80K<PRE_NORMED, RAW, CHAINED><<<nb, 256, QKV80_SMEM, STREAM>>>(
        act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
        qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1);
  }
}

LF_ONCE_H void runQkvLn(float* act, const half* prevY, const float* prevGate, const float* prevMask,
                     const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                     const half* xqIn, const half* xkIn, half* qg, half* kv,
                     const half* wq, const half* wg, const half* wk, const half* wv,
                     int A, int q1, bool preNormed, bool raw,
                     const half* prevAtt = nullptr, const float* prevAttGate = nullptr, bool chained = false)
#if LF_BODY_H
{
#if defined(LF_AF3_MAIN_TU) && (LF_TC5_ATOM & 1)
  if (ccOf() == 100) {  // admitted by useQkvLn
    tc5atom::QkvArgs p{act, prevY, prevAtt, prevGate, prevAttGate, prevMask, qScale, qShift, kScale, kShift,
                       xqIn, xkIn, qg, kv, A, q1, preNormed, raw, chained};
    tc5atom::launchQkv(p, tc5atom::square(wq), tc5atom::square(wg), tc5atom::square(wk), tc5atom::square(wv), STREAM);
    return;
  }
#endif
  bool fresh = false;
  const half* wQkv = packQkvW(wq, wg, wk, wv, fresh);
  if (preNormed) {
    launchQkvLn<true, false, false>(act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
                                    qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1, fresh);
  } else if (chained) {
    if (raw) launchQkvLn<false, true, true>(act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
                                            qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1, fresh);
    else     launchQkvLn<false, false, true>(act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
                                             qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1, fresh);
  } else if (raw) {
    launchQkvLn<false, true, false>(act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
                                    qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1, fresh);
  } else {
    launchQkvLn<false, false, false>(act, prevY, prevGate, prevAtt, prevAttGate, prevMask,
                                     qScale, qShift, kScale, kShift, xqIn, xkIn, wQkv, qg, kv, A, q1, fresh);
  }
}
#else
;
#endif

// An sm_120 under 114 SMs takes the start and feed-forward super-kernels as well. --define=LF_ATOM80_S5_SM12=0: as before
#ifndef LF_ATOM80_S5_SM12
#define LF_ATOM80_S5_SM12 1
#endif
inline bool sm12Ready() {
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, atomQkvW10K<false, 1>) != cudaSuccess) { cudaGetLastError(); ready = 0; }
    else ready = (a.ptxVersion == 120 || a.ptxVersion == 121) ? 1 : 0;
  }
  return ready == 1;
}
inline bool smallSm120() { return LF_ATOM80_S5_SM12 && onThisCard() && sm12Ready() && tri90::smCount() < 114; }
inline bool bigSm120Fq(size_t q1) {
  return LF_ATOM80_S5_SM12 && onThisCard() && sm12Ready() && tri90::smCount() >= 114 && ((q1 + 15) / 16) * 2 >= (size_t)gemm16Sms() * 3;
}
LF_ONCE_H bool useFq80(size_t q1)
#if LF_BODY_H
{
#if !LF_ATOM80 || !LF_ATOM80_S5
  (void)q1;
  return false;
#else
  return ((legacyAmpere() && (ccOf() != 89 || ((q1 + 15) / 16) >= (size_t)gemm16Sms())) || smallSm120() || bigSm120Fq(q1)) && q1 >= 16 && fitsSmem((size_t)ffnW10Smem<false>());
#endif
}
#else
;
#endif

inline LF_TLS bool BOLTZ_W10_MODEL_ON = false;  // set at model load in af3.cu (default: sm_80 boltz2 --fp8)

inline bool boltzW10Ready() {
#if !LF_ATOM80 || !LF_ATOM80_S5 || !LF_ATOM80_BOLTZ_W10
  return false;
#else
  if (!BOLTZ_W10_MODEL_ON) return false;
  const int cc = ccOf();
  if (hopperKernels() || !bf16Kernels() || cc < 80 || cc >= 89) return false;
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, atomFfnW10K<false, true, true, false>) != cudaSuccess) {
      cudaGetLastError();
      ready = 0;
    } else {
      ready = (a.ptxVersion >= 80 && a.ptxVersion < 89) ? 1 : 0;
    }
  }
  return ready == 1;
#endif
}

template <bool CHAINED, int START_SRC>
inline void launchStartQkvW10(const QkvW10Args& p, bool fresh) {
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((atomQkvW10K<CHAINED, START_SRC>), QKV_W10_SMEM);
    attr = true;
  }
  const unsigned nb = (unsigned)((p.q1 + 15) / 16);
  if (!fresh && pdlOn()) {
    pdlLaunch(atomQkvW10K<CHAINED, START_SRC>, dim3(nb), dim3(320), (size_t)QKV_W10_SMEM, p);
  } else {
    atomQkvW10K<CHAINED, START_SRC><<<nb, 320, QKV_W10_SMEM, STREAM>>>(p);
  }
}

inline void runStartQkv80(int src, float* act,
                          const float* qScale, const float* qShift, const float* kScale, const float* kShift,
                          half* qg, half* kv,
                          const half* wq, const half* wg, const half* wk, const half* wv,
                          const float* stQ, const float* stX, const int* stIdx,
                          const float* stGm, const float* stQm, const float* stWp,
                          int q1, size_t stN, int stDense, bool chained) {
  bool fresh = false;
  const half* wQkv = packQkvW(wq, wg, wk, wv, fresh);
  QkvW10Args p{act, qScale, qShift, kScale, kShift, wQkv, qg, kv, stQ, stX, stIdx, stGm, stQm, stWp, stN, q1, stDense};
  if (src == 0) {
    if (chained) launchStartQkvW10<true, 1>(p, fresh);
    else         launchStartQkvW10<false, 1>(p, fresh);
  } else {
    if (chained) launchStartQkvW10<true, 2>(p, fresh);
    else         launchStartQkvW10<false, 2>(p, fresh);
  }
}

template <bool SACT, bool UP, bool FUSE_QKV, bool CHAINED>
inline void launchFfnW10(const FqW10Args& p, bool fresh) {
  constexpr int SM = ffnW10Smem<SACT>();
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((atomFfnW10K<SACT, UP, FUSE_QKV, CHAINED>), SM);
    attr = true;
  }
  const unsigned nb = (unsigned)((p.q1 + 15) / 16);
  if (!fresh && pdlOn()) {
    pdlLaunch(atomFfnW10K<SACT, UP, FUSE_QKV, CHAINED>, dim3(nb), dim3(320), (size_t)SM, p);
  } else {
    atomFfnW10K<SACT, UP, FUSE_QKV, CHAINED><<<nb, 320, SM, STREAM>>>(p);
  }
}

LF_ONCE_H const half* packFfnW1Cached(const half* w1, int I, bool up, bool& fresh)
#if LF_BODY_H
{
  static LF_TLS std::set<std::pair<const half*, bool>> seenW1;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { seenW1.clear(); });
    hooked = true;
  }
  const bool f = seenW1.insert({w1, up}).second;
  const half* w1t = up ? upW1Tiles(w1, 128, I, 16) : transitionW1Tiles<false>(w1, 128, I, 32);
  if (f && pdlOn()) pdlMarkPack();
  fresh = fresh || f;
  return w1t;
}
#else
;
#endif

inline void runFfnQkv80(float* act, const half* y,
                        const float* gate, const float* scale, const float* shift,
                        const half* wTr2, const half* w1, const half* w2,
                        const float* tg, const float* postMask,
                        const float* nextQScale, const float* nextQShift,
                        const float* nextKScale, const float* nextKShift,
                        const half* nWq, const half* nWg, const half* nWk, const half* nWv,
                        half* qg, half* kv, int q1, int I, bool nextChained, bool up = false) {
  bool fresh = false;
  const half* w1t = packFfnW1Cached(w1, I, up, fresh);
  bool qFresh = false;
  const half* wQkv = packQkvW(nWq, nWg, nWk, nWv, qFresh);
  fresh = fresh || qFresh;
  FqW10Args p{act, y, gate, scale, shift, wTr2, w1t, w2, tg, postMask, nullptr,
              nextQScale, nextQShift, nextKScale, nextKShift, wQkv, qg, kv, q1, I, 1};
  // Two SACT CTAs need 2 * (80 KiB + 1 KiB) = 165,888 B per SM. The 100 KiB parts
  // (sm_86/89/120/121) take !SACT. Here FUSE_QKV is true, so either SACT variant
  // can use sampleRows when the device schedule is enabled.
  const bool useSact = smHolds(2, (size_t)ffnW10Smem<true>());
#if LF_ATOM80_BOLTZ_W10
  if (up) {
    if (useSact) {
      if (nextChained) launchFfnW10<true,  true, true, true >(p, fresh);
      else             launchFfnW10<true,  true, true, false>(p, fresh);
    } else {
      if (nextChained) launchFfnW10<false, true, true, true >(p, fresh);
      else             launchFfnW10<false, true, true, false>(p, fresh);
    }
    return;
  }
#else
  (void)up;
#endif
  if (useSact) {
    if (nextChained) launchFfnW10<true,  false, true, true >(p, fresh);
    else             launchFfnW10<true,  false, true, false>(p, fresh);
  } else {
    if (nextChained) launchFfnW10<false, false, true, true >(p, fresh);
    else             launchFfnW10<false, false, true, false>(p, fresh);
  }
}

inline void runFfnLast80(float* act, const half* y,
                         const float* gate, const float* scale, const float* shift,
                         const half* wTr2, const half* w1, const half* w2,
                         const float* tg, const float* postMask, half* act16Out,
                         int q1, int I, bool roundOut, bool up = false) {
  bool fresh = false;
  const half* w1t = packFfnW1Cached(w1, I, up, fresh);
  FqW10Args p{act, y, gate, scale, shift, wTr2, w1t, w2, tg, postMask, act16Out,
              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, q1, I, roundOut ? 1 : 0};
  // Same 165,888 B budget for two SACT CTAs. This last FFN has FUSE_QKV=false,
  // so neither SACT variant runs the next block's sampleRows schedule.
  const bool useSact = smHolds(2, (size_t)ffnW10Smem<true>());
#if LF_ATOM80_BOLTZ_W10
  if (up) {
    if (useSact) launchFfnW10<true,  true,  false, false>(p, fresh);
    else         launchFfnW10<false, true,  false, false>(p, fresh);
    return;
  }
#else
  (void)up;
#endif
  if (useSact) launchFfnW10<true,  false, false, false>(p, fresh);
  else         launchFfnW10<false, false, false, false>(p, fresh);
}

inline bool useAtt2H80(int heads, int subs) {
#if !LF_ATOM80 || !LF_ATOM80_ATT2H
  (void)heads; (void)subs;
  return false;
#else
  if (heads < 2 || (heads & 1) != 0 || subs <= 0) return false;
  if (legacyAmpere()) return ccOf() != 89 || subs >= 64;
  return LF_ATOM80_ATT2H_SM12 && onThisCard() && sm12Ready() && subs >= 128;
#endif
}

inline void runAtt2H80(const half* qg, const float* qBias, const half* kvAtomAll,
                       const int* q2kIdx, const float* q2kMask, size_t q1,
                       const half* plH, half* out, int heads, float scale, int subs, int ns,
                       float outScale, const uint16_t* packedIds, bool usePdl) {
  const dim3 grid((unsigned)(heads >> 1), (unsigned)ns, (unsigned)subs);
  if (packedIds) {
    if (usePdl) pdlLaunch(atomAtt80_2H_K<true>, grid, dim3(128), (size_t)0,
                          qg, qBias, kvAtomAll, q2kIdx, q2kMask, q1, plH, out, heads, scale, subs, outScale, packedIds);
    else atomAtt80_2H_K<true><<<grid, 128, 0, STREAM>>>(
                          qg, qBias, kvAtomAll, q2kIdx, q2kMask, q1, plH, out, heads, scale, subs, outScale, packedIds);
  } else {
    if (usePdl) pdlLaunch(atomAtt80_2H_K<false>, grid, dim3(128), (size_t)0,
                          qg, qBias, kvAtomAll, q2kIdx, q2kMask, q1, plH, out, heads, scale, subs, outScale, packedIds);
    else atomAtt80_2H_K<false><<<grid, 128, 0, STREAM>>>(
                          qg, qBias, kvAtomAll, q2kIdx, q2kMask, q1, plH, out, heads, scale, subs, outScale, packedIds);
  }
}

template <bool UP, bool HAS_TR2, bool NO_RES, bool RAW, bool SACT>
inline void launchFfnLn(float* act, const half* y, const float* gate, const float* scale, const float* shift,
                        const half* wTr2, const half* w1t, const half* w2,
                        half* out, half* attOut, const float* tg, const float* postMask, half* act16Out,
                        int A, int q1, int I, int roundOut, bool fresh) {
  constexpr int SM = ffn80Smem<UP, HAS_TR2, NO_RES, SACT>();
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr((atomFfnLn80K<UP, HAS_TR2, NO_RES, RAW, SACT>), SM);
    attr = true;
  }
  const unsigned nb = (unsigned)((A + 63) / 64);
  if (!fresh && pdlOn()) {
    pdlLaunch(atomFfnLn80K<UP, HAS_TR2, NO_RES, RAW, SACT>, dim3(nb), dim3(256), (size_t)SM,
              act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, roundOut);
  } else {
    atomFfnLn80K<UP, HAS_TR2, NO_RES, RAW, SACT><<<nb, 256, SM, STREAM>>>(
        act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, roundOut);
  }
}

LF_ONCE_H void runFfnLn(float* act, const half* y, const float* gate, const float* scale, const float* shift,
                     half* out, const half* wTr2, const half* w1, const half* w2,
                     const float* tg, const float* postMask,
                     int A, int q1, int I, bool up, bool noRes, bool raw,
                     half* attOut = nullptr, bool roundOut = false, half* act16Out = nullptr)
#if LF_BODY_H
{
#if defined(LF_AF3_MAIN_TU) && (LF_TC5_ATOM & 2)
  if (ccOf() == 100) {  // admitted by useFfnLn
    tc5atom::FfnArgs p{act, y, gate, scale, shift, tg, postMask, out, attOut, act16Out,
                       A, q1, wTr2 != nullptr, noRes, raw, roundOut};
    tc5atom::launchFfn(p, wTr2 ? tc5atom::square(wTr2) : CUtensorMap{},
                       tc5atom::weight(tc5atom::cache.wide[up], w1, up ? 768 : 512, 128),
                       tc5atom::weight(tc5atom::cache.down, w2, 128, 256), up, STREAM);
    return;
  }
#endif
  static LF_TLS std::set<const half*> seenW1;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { seenW1.clear(); });
    hooked = true;
  }
  const bool fresh = seenW1.insert(w1).second;
  const half* w1t = up ? upW1Tiles(w1, 128, I, 16) : transitionW1Tiles<false>(w1, 128, I, 32);
  if (fresh && pdlOn()) pdlMarkPack();
  const bool hasTr2 = wTr2 != nullptr;
  const int ro = roundOut ? 1 : 0;

#if LF_ATOM_FEW12
// Small Ada (sm_89, <114 SMs, e.g. RTX 4070 Ti SUPER 66 SMs): reuse #733's one-block-per-SM atomFfnFew12K<2|4>
// when few atoms leave SMs empty (bit-exact match to atomFfnLn80K). Off: --define=LF_ATOM_FEW12_SM89=0
#ifndef LF_ATOM_FEW12_SM89
#define LF_ATOM_FEW12_SM89 1
#endif
  // an sm_120 or sm_89 under 114 SMs, atoms that leave SMs empty: atomfew12.cuh, one block an SM
  if (!up && hasTr2 && !noRes && !raw && !out && !attOut &&
      ((ccOf() == 120 && smallSm120()) || (LF_ATOM_FEW12_SM89 && ccOf() == 89 && tri90::smCount() < 114))) {
    const int sms = tri90::smCount();
    if (A <= 32 * sms && fitsSmem((size_t)few12Smem<2>())) { launchFfnFew12<2>(act, y, gate, scale, shift, wTr2, w1t, w2, tg, postMask, act16Out, A, q1, I, ro); return; }
    if (A <= 64 * sms && fitsSmem((size_t)few12Smem<4>())) { launchFfnFew12<4>(act, y, gate, scale, shift, wTr2, w1t, w2, tg, postMask, act16Out, A, q1, I, ro); return; }
  }
#endif
  if (noRes) {
    // NO_RES path (Chai-1 / RF3): SACT unused; UP always false here (guarded by caller)
    if (hasTr2) {
      if (raw) launchFfnLn<false, true, true, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      else     launchFfnLn<false, true, true, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
    } else {
      if (raw) launchFfnLn<false, false, true, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      else     launchFfnLn<false, false, true, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
    }
    return;
  }

  // Standard residual path: enable SACT when 2 CTAs/SM still fit (A100/A30 164 KB, B200 228 KB) and out == nullptr
  const bool useSact = (out == nullptr) && smHolds(2, (size_t)(up ? ffn80Smem<true, true, false, true>() : ffn80Smem<false, true, false, true>()));
  if (up) {
    if (hasTr2) {
      if (useSact) {
        if (raw) launchFfnLn<true, true, false, true, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<true, true, false, false, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      } else {
        if (raw) launchFfnLn<true, true, false, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<true, true, false, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      }
    } else {
      if (useSact) {
        if (raw) launchFfnLn<true, false, false, true, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<true, false, false, false, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      } else {
        if (raw) launchFfnLn<true, false, false, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<true, false, false, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      }
    }
  } else {
    if (hasTr2) {
      if (useSact) {
        if (raw) launchFfnLn<false, true, false, true, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<false, true, false, false, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      } else {
        if (raw) launchFfnLn<false, true, false, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<false, true, false, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      }
    } else {
      if (useSact) {
        if (raw) launchFfnLn<false, false, false, true, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<false, false, false, false, true>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      } else {
        if (raw) launchFfnLn<false, false, false, true, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
        else     launchFfnLn<false, false, false, false, false>(act, y, gate, scale, shift, wTr2, w1t, w2, out, attOut, tg, postMask, act16Out, A, q1, I, ro, fresh);
      }
    }
  }
}
#else
;
#endif

}  // namespace atom80
