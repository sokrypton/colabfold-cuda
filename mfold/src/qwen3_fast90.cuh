// Opt-in Hopper (sm_90a) BF16 WGMMA GQA4 attention and warp-per-head QK-norm/RoPE/KV-stash
// for MarinFold's LF_MFOLD_FAST=1 (--approx) engine (gated by LF_MFOLD_FAST_90, default 0).
#pragma once

#if LF_MFOLD_FAST && LF_MFOLD_FAST_90

#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

namespace mfold_fast {
namespace fast90 {

constexpr size_t ATTN_BF16_SMEM = 48ULL * 1024ULL;

__global__ void bf16Attn90ProbeK(int* out) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  *out = 1;
#else
  *out = 0;
#endif
}

// 0-ULP bit-identical warp-per-head QK RMSNorm + RoPE + KV stash for D == 64 (BF16).
// Launches 1 block (256 threads = 8 warps) per sequence row (48x fewer CTAs than qkNormRopeStashBf16K).
// Preserves the exact two-warp reduction tree of blockDim.x=64 qkNormRopeStashBf16K (s0=0..31, s1=32..63).
__global__ void qkNormRopeStashWarpD64Bf16K(bf16* __restrict__ qkv, bf16* __restrict__ K, bf16* __restrict__ V,
                                            const float* __restrict__ qScale, const float* __restrict__ kScale,
                                            const float2* __restrict__ cosSin, int rowsTotal, int cacheRows,
                                            int heads, int kvHeads, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 64;
  const int r = (int)blockIdx.x;
  if (r >= rowsTotal) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int totalHeads = heads + 2 * kvHeads;
  const int stride = totalHeads * D;
  const int kStride = kvHeads * D;
  const int posRow = r % cacheRows;
  const float2 cs = cosSin[(size_t)posRow * 32 + lane];
  bf16* rowQkv = qkv + (size_t)r * stride;
  bf16* rowK = K + (size_t)r * kStride;
  bf16* rowV = V + (size_t)r * kStride;

  for (int h = warp; h < totalHeads; h += 8) {
    if (h >= heads + kvHeads) {
      int vh = h - (heads + kvHeads);
      const uint32_t* src = reinterpret_cast<const uint32_t*>(rowQkv + (size_t)h * D);
      uint32_t* dst = reinterpret_cast<uint32_t*>(rowV + (size_t)vh * D);
      dst[lane] = src[lane];
    } else {
      bool isQ = h < heads;
      const float* scale = isQ ? qScale : kScale;
      bf16* p = rowQkv + (size_t)h * D;
      float v0 = __bfloat162float(p[lane]);
      float v1 = __bfloat162float(p[lane + 32]);
      float s0 = v0 * v0;
      float s1 = v1 * v1;
      #pragma unroll
      for (int o = 16; o; o >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, o);
        s1 += __shfl_down_sync(0xffffffffu, s1, o);
      }
      float inv = (lane == 0) ? rsqrtf((s0 + s1) / 64.f + eps) : 0.f;
      inv = __shfl_sync(0xffffffffu, inv, 0);
      float a = v0 * inv * scale[lane];
      float b = v1 * inv * scale[lane + 32];
      float o0 = fmaf(-b, cs.y, a * cs.x);
      float o1 = fmaf(a, cs.y, b * cs.x);
      if (isQ) {
        p[lane] = __float2bfloat16_rn(o0);
        p[lane + 32] = __float2bfloat16_rn(o1);
      } else {
        int kh = h - heads;
        bf16* dst = rowK + (size_t)kh * D;
        dst[lane] = __float2bfloat16_rn(o0);
        dst[lane + 32] = __float2bfloat16_rn(o1);
      }
    }
  }
#else
  (void)qkv; (void)K; (void)V; (void)qScale; (void)kScale; (void)cosSin;
  (void)rowsTotal; (void)cacheRows; (void)heads; (void)kvHeads; (void)eps;
#endif
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t descSw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) |
         ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgWait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ float ex2Fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t packBf16x2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

template <int SD> __device__ __forceinline__ void wgmmaBf16SS_N64(float (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, 0, 0;\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
          "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
          "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
        : "l"(da), "l"(db));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db));
  }
}

__device__ __forceinline__ void wgmmaBf16RS_N64_T(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
#endif

// Hopper sm_90a BF16 WGMMA GQA4 Attention:
// 2 warpgroups (256 threads, BM_ROWS=32 = 128 query vectors), BN=64, 48 KiB SMEM (2 CTAs/SM),
// double-buffered cp.async K & V, zero V transpose (tnspB=1), zero smP (RS-mode P@V), LPT scheduling.
__global__ void __launch_bounds__(256, 2)
flashGqa4TreeBf16Wgmma90K(const bf16* __restrict__ qkv, const bf16* __restrict__ K, const bf16* __restrict__ V,
                          bf16* __restrict__ out, int qRowOff, int qRows, int cacheRows, int P,
                          int heads, int kvHeads, int qStride, float scale) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int D = 64, GROUP = 4, BM_ROWS = 32, BN = 64;
  constexpr float LOG2E = 1.4426950408889634f;
  const float scaleLog2 = scale * LOG2E;
  extern __shared__ __align__(1024) uint8_t dynSmem[];
  const uint32_t smQ  = su32(dynSmem);
  const uint32_t smK0 = smQ  + 16384u;
  const uint32_t smV0 = smK0 + 8192u;
  const uint32_t smK1 = smV0 + 8192u;
  const uint32_t smV1 = smK1 + 8192u;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, tig = lane & 3;
  const int kh = blockIdx.x, b = blockIdx.z;
  const int nBlocks = (qRows + BM_ROWS - 1) / BM_ROWS;
  const int row0 = (nBlocks - 1 - (int)blockIdx.y) * BM_ROWS;
  const int kStride = kvHeads * D;

  const int ctaRowsEnd = min(qRows, row0 + BM_ROWS);
  const int minAbs = qRowOff + row0;
  const int maxAbs = qRowOff + max(0, ctaRowsEnd - 1);
  const int minLim = min(P, minAbs + 1);
  const int maxLim = (row0 < qRows) ? min(P, maxAbs + 1) : 0;

  const bf16* Kb = K + (size_t)b * cacheRows * kStride + (size_t)kh * D;
  const bf16* Vb = V + (size_t)b * cacheRows * kStride + (size_t)kh * D;
  const bf16* Qb = qkv + (size_t)b * cacheRows * qStride + (size_t)qRowOff * qStride + (size_t)kh * GROUP * D;
  bf16* Ob = out + (size_t)b * qRows * heads * D + (size_t)kh * GROUP * D;

  {
    const int qVec0 = tid >> 3, c8 = tid & 7;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int qv = qVec0 + it * 32;
      int qWg = qv >> 6, qRowInWg = qv & 63;
      int rl = row0 + (qv >> 2), gh = qv & 3;
      int sc8 = c8 ^ (qRowInWg & 7);
      uint32_t dst = smQ + (uint32_t)(qWg * 8192 + (qRowInWg * 8 + sc8) * 16);
      const bf16* src = Qb + (size_t)(rl < qRows ? rl : 0) * qStride + (size_t)gh * D + (c8 << 3);
      cpAsync16(dst, src, rl < qRows);
    }
    cpCommit();
  }

  auto issueKV = [&](int k0, uint32_t dstK, uint32_t dstV) {
    const int kr0 = tid >> 3, c8 = tid & 7;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int kr = kr0 + it * 32;
      int sc8 = c8 ^ (kr & 7);
      uint32_t off = (uint32_t)((kr * 8 + sc8) * 16);
      bool ok = (k0 + kr) < maxLim;
      size_t gOff = (size_t)(ok ? (k0 + kr) : 0) * kStride + (c8 << 3);
      cpAsync16(dstK + off, Kb + gOff, ok);
      cpAsync16(dstV + off, Vb + gOff, ok);
    }
    cpCommit();
  };

  const int tiles = (maxLim + BN - 1) / BN;
  if (tiles > 0) issueKV(0, smK0, smV0);

  const int rA_qv = wg * 64 + warp * 16 + g, rB_qv = rA_qv + 8;
  const int rlA = row0 + (rA_qv >> 2), rlB = row0 + (rB_qv >> 2);
  const int absA = qRowOff + rlA, absB = qRowOff + rlB;
  const int limA = (rlA < qRows) ? (absA < P ? absA + 1 : P) : 0;
  const int limB = (rlB < qRows) ? (absB < P ? absB + 1 : P) : 0;
  const int ownA = (rlA < qRows && absA >= P) ? absA : -1;
  const int ownB = (rlB < qRows && absB >= P) ? absB : -1;

  float o[32];
  #pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;

  const uint64_t daQ = descSw128(smQ + (uint32_t)(wg * 8192));
  cpWait<0>();
  __syncthreads();

  for (int t = 0; t < tiles; ++t) {
    const int k0 = t * BN;
    const uint32_t curK = (t & 1) ? smK1 : smK0;
    const uint32_t curV = (t & 1) ? smV1 : smV0;
    const uint32_t nxtK = (t & 1) ? smK0 : smK1;
    const uint32_t nxtV = (t & 1) ? smV0 : smV1;
    const uint64_t dbK = descSw128(curK);
    const uint64_t dbV = descSw128(curV);

    if (t + 1 < tiles) issueKV((t + 1) * BN, nxtK, nxtV);

    float s[32];
    wgFence();
    wgmmaBf16SS_N64<0>(s, daQ,     dbK);
    wgmmaBf16SS_N64<1>(s, daQ + 2, dbK + 2);
    wgmmaBf16SS_N64<1>(s, daQ + 4, dbK + 4);
    wgmmaBf16SS_N64<1>(s, daQ + 6, dbK + 6);
    wgCommit();
    wgWait<0>();

    uint32_t p[16];
    if (k0 + BN <= minLim) {
      float mxA = fmaxf(s[0], s[1]), mxB = fmaxf(s[2], s[3]);
      #pragma unroll
      for (int j = 1; j < 8; ++j) {
        mxA = fmaxf(mxA, fmaxf(s[4 * j + 0], s[4 * j + 1]));
        mxB = fmaxf(mxB, fmaxf(s[4 * j + 2], s[4 * j + 3]));
      }
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
      mxA *= scaleLog2; mxB *= scaleLog2;
      float mNewA = fmaxf(mA, mxA), mNewB = fmaxf(mB, mxB);
      if (__any_sync(0xffffffffu, mNewA != mA || mNewB != mB)) {
        float cA = (mNewA != mA && mNewA != -INFINITY) ? ex2Fast(mA - mNewA) : 1.f;
        float cB = (mNewB != mB && mNewB != -INFINITY) ? ex2Fast(mB - mNewB) : 1.f;
        lA *= cA; lB *= cB; mA = mNewA; mB = mNewB;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          o[4 * j + 0] *= cA; o[4 * j + 1] *= cA;
          o[4 * j + 2] *= cB; o[4 * j + 3] *= cB;
        }
      }
      float sA = 0.f, sB = 0.f;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int j0 = ks * 2, j1 = ks * 2 + 1;
        float e00 = ex2Fast(fmaf(s[4 * j0 + 0], scaleLog2, -mA));
        float e01 = ex2Fast(fmaf(s[4 * j0 + 1], scaleLog2, -mA));
        float e02 = ex2Fast(fmaf(s[4 * j0 + 2], scaleLog2, -mB));
        float e03 = ex2Fast(fmaf(s[4 * j0 + 3], scaleLog2, -mB));
        float e10 = ex2Fast(fmaf(s[4 * j1 + 0], scaleLog2, -mA));
        float e11 = ex2Fast(fmaf(s[4 * j1 + 1], scaleLog2, -mA));
        float e12 = ex2Fast(fmaf(s[4 * j1 + 2], scaleLog2, -mB));
        float e13 = ex2Fast(fmaf(s[4 * j1 + 3], scaleLog2, -mB));
        sA += e00 + e01 + e10 + e11;
        sB += e02 + e03 + e12 + e13;
        p[ks * 4 + 0] = packBf16x2(e00, e01);
        p[ks * 4 + 1] = packBf16x2(e02, e03);
        p[ks * 4 + 2] = packBf16x2(e10, e11);
        p[ks * 4 + 3] = packBf16x2(e12, e13);
      }
      sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
      sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
      lA += sA; lB += sB;
    } else {
      float mxA = -INFINITY, mxB = -INFINITY;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int c0 = k0 + j * 8 + tig * 2, c1 = c0 + 1;
        s[4 * j + 0] = (c0 < limA) ? (s[4 * j + 0] * scaleLog2) : -INFINITY;
        s[4 * j + 1] = (c1 < limA) ? (s[4 * j + 1] * scaleLog2) : -INFINITY;
        s[4 * j + 2] = (c0 < limB) ? (s[4 * j + 2] * scaleLog2) : -INFINITY;
        s[4 * j + 3] = (c1 < limB) ? (s[4 * j + 3] * scaleLog2) : -INFINITY;
        mxA = fmaxf(mxA, fmaxf(s[4 * j + 0], s[4 * j + 1]));
        mxB = fmaxf(mxB, fmaxf(s[4 * j + 2], s[4 * j + 3]));
      }
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
      float mNewA = fmaxf(mA, mxA), mNewB = fmaxf(mB, mxB);
      float cA = (mNewA == -INFINITY) ? 1.f : ex2Fast(mA - mNewA);
      float cB = (mNewB == -INFINITY) ? 1.f : ex2Fast(mB - mNewB);
      lA *= cA; lB *= cB; mA = mNewA; mB = mNewB;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j + 0] *= cA; o[4 * j + 1] *= cA;
        o[4 * j + 2] *= cB; o[4 * j + 3] *= cB;
      }
      float sA = 0.f, sB = 0.f;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        int j0 = ks * 2, j1 = ks * 2 + 1;
        float e00 = (s[4 * j0 + 0] == -INFINITY) ? 0.f : ex2Fast(s[4 * j0 + 0] - mA);
        float e01 = (s[4 * j0 + 1] == -INFINITY) ? 0.f : ex2Fast(s[4 * j0 + 1] - mA);
        float e02 = (s[4 * j0 + 2] == -INFINITY) ? 0.f : ex2Fast(s[4 * j0 + 2] - mB);
        float e03 = (s[4 * j0 + 3] == -INFINITY) ? 0.f : ex2Fast(s[4 * j0 + 3] - mB);
        float e10 = (s[4 * j1 + 0] == -INFINITY) ? 0.f : ex2Fast(s[4 * j1 + 0] - mA);
        float e11 = (s[4 * j1 + 1] == -INFINITY) ? 0.f : ex2Fast(s[4 * j1 + 1] - mA);
        float e12 = (s[4 * j1 + 2] == -INFINITY) ? 0.f : ex2Fast(s[4 * j1 + 2] - mB);
        float e13 = (s[4 * j1 + 3] == -INFINITY) ? 0.f : ex2Fast(s[4 * j1 + 3] - mB);
        sA += e00 + e01 + e10 + e11;
        sB += e02 + e03 + e12 + e13;
        p[ks * 4 + 0] = packBf16x2(e00, e01);
        p[ks * 4 + 1] = packBf16x2(e02, e03);
        p[ks * 4 + 2] = packBf16x2(e10, e11);
        p[ks * 4 + 3] = packBf16x2(e12, e13);
      }
      sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
      sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
      lA += sA; lB += sB;
    }

    wgFence();
    wgmmaBf16RS_N64_T(o, p[0],  p[1],  p[2],  p[3],  dbV);
    wgmmaBf16RS_N64_T(o, p[4],  p[5],  p[6],  p[7],  dbV + 128);
    wgmmaBf16RS_N64_T(o, p[8],  p[9],  p[10], p[11], dbV + 256);
    wgmmaBf16RS_N64_T(o, p[12], p[13], p[14], p[15], dbV + 384);
    wgCommit();
    wgWait<0>();
    if (t + 1 < tiles) cpWait<0>();
    __syncthreads();
  }

  // Private `own` key step with unconditional full-warp reduction (uniform 0xffffffffu mask).
  {
    float dotA = 0.f;
    if (ownA >= 0) {
      const bf16* ko = Kb + (size_t)ownA * kStride;
      const int lrA = warp * 16 + g;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        int sc8 = (col >> 3) ^ (lrA & 7);
        const bf16* qp = reinterpret_cast<const bf16*>(dynSmem + wg * 8192 + (lrA * 8 + sc8) * 16 + (col & 7) * 2);
        dotA = fmaf(__bfloat162float(qp[0]), __bfloat162float(ko[col]), dotA);
        dotA = fmaf(__bfloat162float(qp[1]), __bfloat162float(ko[col + 1]), dotA);
      }
    }
    dotA += __shfl_xor_sync(0xffffffffu, dotA, 1);
    dotA += __shfl_xor_sync(0xffffffffu, dotA, 2);
    if (ownA >= 0) {
      const bf16* vo = Vb + (size_t)ownA * kStride;
      float sc = dotA * scaleLog2, mNew = fmaxf(mA, sc);
      float corr = (mNew == -INFINITY) ? 1.f : ex2Fast(mA - mNew);
      float ew = (sc == -INFINITY) ? 0.f : ex2Fast(sc - mNew);
      lA = lA * corr + ew; mA = mNew;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        o[4 * j + 0] = fmaf(o[4 * j + 0], corr, ew * __bfloat162float(vo[col]));
        o[4 * j + 1] = fmaf(o[4 * j + 1], corr, ew * __bfloat162float(vo[col + 1]));
      }
    }

    float dotB = 0.f;
    if (ownB >= 0) {
      const bf16* ko = Kb + (size_t)ownB * kStride;
      const int lrB = warp * 16 + g + 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        int sc8 = (col >> 3) ^ (lrB & 7);
        const bf16* qp = reinterpret_cast<const bf16*>(dynSmem + wg * 8192 + (lrB * 8 + sc8) * 16 + (col & 7) * 2);
        dotB = fmaf(__bfloat162float(qp[0]), __bfloat162float(ko[col]), dotB);
        dotB = fmaf(__bfloat162float(qp[1]), __bfloat162float(ko[col + 1]), dotB);
      }
    }
    dotB += __shfl_xor_sync(0xffffffffu, dotB, 1);
    dotB += __shfl_xor_sync(0xffffffffu, dotB, 2);
    if (ownB >= 0) {
      const bf16* vo = Vb + (size_t)ownB * kStride;
      float sc = dotB * scaleLog2, mNew = fmaxf(mB, sc);
      float corr = (mNew == -INFINITY) ? 1.f : ex2Fast(mB - mNew);
      float ew = (sc == -INFINITY) ? 0.f : ex2Fast(sc - mNew);
      lB = lB * corr + ew; mB = mNew;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        o[4 * j + 2] = fmaf(o[4 * j + 2], corr, ew * __bfloat162float(vo[col]));
        o[4 * j + 3] = fmaf(o[4 * j + 3], corr, ew * __bfloat162float(vo[col + 1]));
      }
    }
  }

  float invLA = (lA == 0.f) ? 0.f : (1.f / lA), invLB = (lB == 0.f) ? 0.f : (1.f / lB);
  const int ghA = rA_qv & 3, ghB = rB_qv & 3;
  if (rlA < qRows) {
    bf16* dst = Ob + (size_t)rlA * heads * D + (size_t)ghA * D + tig * 2;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      *reinterpret_cast<uint32_t*>(dst + j * 8) = packBf16x2(o[4 * j + 0] * invLA, o[4 * j + 1] * invLA);
  }
  if (rlB < qRows) {
    bf16* dst = Ob + (size_t)rlB * heads * D + (size_t)ghB * D + tig * 2;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      *reinterpret_cast<uint32_t*>(dst + j * 8) = packBf16x2(o[4 * j + 2] * invLB, o[4 * j + 3] * invLB);
  }
#else
  (void)qkv; (void)K; (void)V; (void)out; (void)qRowOff; (void)qRows;
  (void)cacheRows; (void)P; (void)heads; (void)kvHeads; (void)qStride; (void)scale;
#endif
}

inline bool available() {
  static LF_TLS bool probed = false, ok = false;
  if (probed) return ok;
  probed = true;
  if (ccOf() != 90 || !fitsSmem(ATTN_BF16_SMEM)) return false;
  int* dOk = nullptr;
  if (devMalloc(&dOk, sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  int hOk = 0;
  bf16Attn90ProbeK<<<1, 1, 0, STREAM>>>(dOk);
  cudaError_t e1 = cudaMemcpyAsync(&hOk, dOk, sizeof(int), cudaMemcpyDeviceToHost, STREAM);
  cudaError_t e2 = cudaStreamSynchronize(STREAM);
  (void)lfFree(dOk);
  if (e1 != cudaSuccess || e2 != cudaSuccess || hOk != 1) { (void)cudaGetLastError(); return false; }
  if (cudaFuncSetAttribute(flashGqa4TreeBf16Wgmma90K, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           (int)ATTN_BF16_SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  ok = true;
  return true;
}

inline bool tryAttn(const bf16* qkv, const bf16* K, const bf16* V, bf16* out,
                    int qRowOff, int qRows, int cacheRows, int P, int B,
                    int heads, int kvHeads, int D, int qStride, float scale) {
  if (qRows <= 0 || B <= 0 || D != 64 || heads != 4 * kvHeads || !available()) return false;
  const int kStride = kvHeads * D;
  if (((qStride | kStride) & 7) != 0) return false;
  if ((((uintptr_t)qkv | (uintptr_t)K | (uintptr_t)V | (uintptr_t)out) & 15u) != 0) return false;
  dim3 gr((unsigned)kvHeads, (unsigned)((qRows + 31) / 32), (unsigned)B);
  flashGqa4TreeBf16Wgmma90K<<<gr, 256, ATTN_BF16_SMEM, STREAM>>>(
      qkv, K, V, out, qRowOff, qRows, cacheRows, P, heads, kvHeads, qStride, scale);
  return true;
}

inline bool tryQkNormRopeStash(bf16* qkv, bf16* K, bf16* V, const float* qScale, const float* kScale,
                               const float2* cosSin, int rowsTotal, int cacheRows,
                               int heads, int kvHeads, int D, float eps) {
  if (rowsTotal <= 0 || D != 64) return false;
  if ((((uintptr_t)qkv | (uintptr_t)K | (uintptr_t)V) & 3u) != 0) return false;
  qkNormRopeStashWarpD64Bf16K<<<(unsigned)rowsTotal, 256, 0, STREAM>>>(
      qkv, K, V, qScale, kScale, cosSin, rowsTotal, cacheRows, heads, kvHeads, eps);
  return true;
}

}  // namespace fast90
}  // namespace mfold_fast

#endif  // LF_MFOLD_FAST && LF_MFOLD_FAST_90
