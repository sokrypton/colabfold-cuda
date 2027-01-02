// af2flash16_12_tu.cu - D=32 FP16-accum attention for cf-af2.
// AF2FL16_DEV guards both the device helpers and the kernel body.
#include "af2flash16_12.h"
#if LF_AF2_FLASH16_12
#include <algorithm>
#include <cmath>
#include <type_traits>

#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif

namespace af2flash16 {

static_assert(SMEM_BIAS <= 101376 && 2 * (SMEM_BIAS + 1024) <= 101376,
              "biased RR=2 config must fit 2 CTAs/SM in 99 KB max dynamic SMEM");
static_assert(SMEM_NOBIAS <= 101376 && 4 * (SMEM_NOBIAS + 1024) <= 101376,
              "bias-free RR=1 config must fit 4 CTAs/SM in 99 KB max dynamic SMEM");
static_assert((size_t)WARPS * RR_BIAS * 16 * MT * (D + 8) * 2 <= SMEM_BIAS,
              "biased output staging must fit in SMEM_BIAS");
static_assert((size_t)WARPS * RR_NOBIAS * 16 * MT * (D + 8) * 2 <= SMEM_NOBIAS,
              "bias-free output staging must fit in SMEM_NOBIAS");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210 || AF2FL16_8X_ARCH(__CUDA_ARCH__))
#define AF2FL16_DEV 1
#else
#define AF2FL16_DEV 0
#endif

#if AF2FL16_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;
constexpr float SPEC_RISE = LF_SPEC_RISE16;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ int fa2Kv32(int row, int col) {
  return row * 32 + (((col >> 3) ^ ((row >> 1) & 3)) << 3);
}
// Bank-conflict-free zero-padding swizzle for BK=48 (6 16-byte chunks/row, stride 24 banks/row).
// Within each 8-thread ldmatrix phase (rows 0..7 or 8..15), XORing c8 with ((row >> 2) & 1)
// maps rows 0..3 and 4..7 onto disjoint 4-bank groups so all 32 banks are hit once.
__device__ __forceinline__ int bSwz48(int row, int c8) {
  return (c8 ^ ((row >> 2) & 1)) * 8;
}
#endif

template <bool NB, class OT, bool NOGATE>
__global__ void __launch_bounds__(WARPS * (NB ? RR_NOBIAS : RR_BIAS) * 32, NB ? 4 : 2)
af2Flash16_12K(const half* qkvg, const half* bias, int biasStride, OT* out,
               int n, int heads, float scale, uint32_t rowsTotal,
               size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw) {
#if AF2FL16_DEV
  constexpr int RR = NB ? RR_NOBIAS : RR_BIAS;
  constexpr int NT = WARPS * RR * 32;
  constexpr int NTR = WARPS * 32;
  constexpr uint32_t KV_BYTES = (uint32_t)(RR * 2 * BK * D * 2);
  constexpr uint32_t STAGE = (uint32_t)(NB ? STAGE_NOBIAS : STAGE_BIAS);
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);

  const int rg = RR == 1 ? 0 : ((int)threadIdx.x >= NTR ? 1 : 0);
  const int tr = RR == 1 ? (int)threadIdx.x : ((int)threadIdx.x - rg * NTR);
  const int warp = tr >> 5;
  const int lane = (int)threadIdx.x & 31;

  const uint32_t perHead = (rowsTotal + (uint32_t)(RR - 1)) / (uint32_t)RR;
  uint32_t b, qt;
  if (sw > 0) {
    const uint32_t nq = gridDim.x;
    const uint32_t L = blockIdx.y * nq + blockIdx.x;
    const uint32_t perHeadBlocks = perHead * nq;
    const uint32_t r = L % perHeadBlocks;
    const uint32_t swU = (uint32_t)sw;
    const uint32_t group = r / (swU * nq);
    const uint32_t within = r % (swU * nq);
    const uint32_t left = perHead - group * swU;
    const uint32_t gsz = left < swU ? left : swU;
    b = (L / perHeadBlocks) * perHead + group * swU + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    const uint32_t hU = (uint32_t)heads;
    b = (blockIdx.y % hU) * perHead + blockIdx.y / hU;
    qt = blockIdx.x;
  } else {
    b = blockIdx.y;
    qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  uint32_t rl = (b % perHead) * (uint32_t)RR + (uint32_t)rg;
  const bool live = RR == 1 || rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const uint32_t hLive = ((uint32_t)h << 1) | (uint32_t)(live ? 1 : 0);
  const int q0 = (int)qt * BQ;

  constexpr int KV_CHUNKS = BK * (D / 8);          // 192
  constexpr int KV_PER = (KV_CHUNKS + NTR - 1) / NTR;  // 2
  constexpr int B_CHUNKS = NB ? 0 : (BQ * (BK / 8));   // 768
  constexpr int B_PER = NB ? 0 : ((B_CHUNKS + NT - 1) / NT);  // 3

  auto issue = [&](int j0, int st) {
    const int Wd = heads * D;
    const int rgI = RR == 1 ? 0 : ((int)threadIdx.x >= NTR ? 1 : 0);
    const int trI = RR == 1 ? (int)threadIdx.x : ((int)threadIdx.x - rgI * NTR);
    int q0i = q0, hi = (int)(hLive >> 1);
    uint32_t rli = rl;
    asm volatile("" : "+r"(q0i), "+r"(rli), "+r"(hi));
    const half* base = qkvg + (size_t)rli * rowStride + hi * D;
    const half* biasHead = NB ? nullptr : (bias + (size_t)hi * (size_t)n * (size_t)biasStride);
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
    const uint32_t K = stBase + (uint32_t)(rgI * 2 * BK * D * 2);
    const uint32_t V = K + (uint32_t)(BK * D * 2);
    const uint32_t B = stBase + KV_BYTES;
    const bool last = j0 + BK > n;
    if (!last) {
#pragma unroll 1
      for (int k = 0; k < KV_PER; ++k) {
        const int u = k * NTR + trI;
        if (KV_CHUNKS % NTR == 0 || u < KV_CHUNKS) {
          const int jj = u >> 2, c = (u & 3) * 8;
          const uint32_t off = (uint32_t)(fa2Kv32(jj, c) * 2);
          const half* p = base + (size_t)(j0 + jj) * posStride + Wd + c;
          cpAsync16(K + off, p, true);
          cpAsync16(V + off, p + Wd, true);
        }
      }
      if constexpr (!NB) {
#pragma unroll 1
        for (int k = 0; k < B_PER; ++k) {
          const int u = k * NT + (int)threadIdx.x;
          if (B_CHUNKS % NT == 0 || u < B_CHUNKS) {
            const int qi = u / (BK / 8), c8 = u % (BK / 8), c = c8 * 8, i = q0i + qi;
            const bool rowOk = i < n;
            const uint32_t off = (uint32_t)((qi * BK + bSwz48(qi, c8)) * 2);
            const half* bp = biasHead + (size_t)(rowOk ? i : 0) * (size_t)biasStride + (j0 + c);
            cpAsync16(B + off, rowOk ? bp : biasHead, rowOk);
          }
        }
      }
      cpCommit();
      return;
    }
#pragma unroll 1
    for (int k = 0; k < KV_PER; ++k) {
      const int u = k * NTR + trI;
      if (KV_CHUNKS % NTR != 0 && u >= KV_CHUNKS) continue;
      const int jj = u >> 2, c = (u & 3) * 8;
      const bool ok = j0 + jj < n;
      const uint32_t off = (uint32_t)(fa2Kv32(jj, c) * 2);
      const half* p = ok ? (base + (size_t)(j0 + jj) * posStride + Wd + c) : base;
      cpAsync16(K + off, p, ok);
      cpAsync16(V + off, p + Wd, ok);
    }
    if constexpr (!NB) {
#pragma unroll 1
      for (int k = 0; k < B_PER; ++k) {
        const int u = k * NT + (int)threadIdx.x;
        if (B_CHUNKS % NT != 0 && u >= B_CHUNKS) continue;
        const int qi = u / (BK / 8), c8 = u % (BK / 8), c = c8 * 8, i = q0i + qi;
        const bool ok = i < n && j0 + c < n;
        const uint32_t off = (uint32_t)((qi * BK + bSwz48(qi, c8)) * 2);
        const half* bp = ok ? (biasHead + (size_t)i * (size_t)biasStride + (j0 + c)) : biasHead;
        cpAsync16(B + off, bp, ok);
      }
    }
    cpCommit();
  };
  issue(0, 0);

  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    const half* qBase = qkvg + (size_t)rl * rowStride + h * D;
    const half2 v = *reinterpret_cast<const half2*>(qBase + (size_t)i * posStride + e);
    const float2 f = __half22float2(v);
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  const int g0 = lane >> 2, tig0 = lane & 3;
  auto ib0 = [&](int mt) { return q0 + warp * 16 * MT + mt * 16 + g0; };
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int e = ks * 16 + tig0 * 2;
      qa[mt][ks][0] = q2(ib0(mt), e);
      qa[mt][ks][1] = q2(ib0(mt) + 8, e);
      qa[mt][ks][2] = q2(ib0(mt), e + 8);
      qa[mt][ks][3] = q2(ib0(mt) + 8, e + 8);
    }
  }

  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;

  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    const int rgL = RR == 1 ? 0 : ((int)threadIdx.x >= NTR ? 1 : 0);
    const int warpL = ((int)threadIdx.x - rgL * NTR) >> 5;
    if (q0 + warpL * 16 * MT < n) {
      const int laneL = (int)threadIdx.x & 31;
      const uint32_t stBase = sb + (uint32_t)st * STAGE;
      uint32_t sh[MT][BK / 8][2];
      if constexpr (!NB) {
        const uint32_t B = stBase + KV_BYTES;
        const int bRowL = ((laneL >> 3) & 1) * 8 + (laneL & 7);
        const int bCAdd = laneL >> 4;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int qr = warpL * 16 * MT + mt * 16 + bRowL;
#pragma unroll
          for (int nt = 0; nt < BK / 8; nt += 2) {
            uint32_t r4[4];
            ldsm4(r4, B + (uint32_t)((qr * BK + bSwz48(bRowL, nt + bCAdd)) * 2));
            sh[mt][nt][0] = r4[0];
            sh[mt][nt][1] = r4[1];
            sh[mt][nt + 1][0] = r4[2];
            sh[mt][nt + 1][1] = r4[3];
          }
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) { sh[mt][nt][0] = 0u; sh[mt][nt][1] = 0u; }
      }
      if (tile == tiles - 1) {
        const int tigL = laneL & 3;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jg = tile * BK + nt * 8 + tigL * 2;
            if (jg >= n) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
            }
            if (jg + 1 >= n) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
            }
          }
      }
      {
        const uint32_t K = stBase + (uint32_t)(rgL * 2 * BK * D * 2);
        uint32_t kb[4];
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          ldsm4(kb, K + (uint32_t)(fa2Kv32(nt * 8 + (laneL & 7), (laneL >> 3) * 8) * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(sh[mt][nt], qa[mt][0], kb[0], kb[1]);
            mma16816h(sh[mt][nt], qa[mt][1], kb[2], kb[3]);
          }
        }
      }
      float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) {
          x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
          x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
        }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
        t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          over |= t0_[mt] > mx[mt][0] + SPEC_RISE || t1_[mt] > mx[mt][1] + SPEC_RISE;
        full = __any_sync(~0u, over);
      }
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          if (tile == 0) {
            mx[mt][0] = __half2float(__float2half(t0));
            mx[mt][1] = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
            const float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0;
            mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
              o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
            }
            lsum0[mt] *= c0;
            lsum2[mt] *= c1;
          }
        }
      }
      const uint32_t V = stBase + (uint32_t)((rgL * 2 + 1) * BK * D * 2);
      uint32_t vb[4];
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const __half2 hn0 = __float2half2_rn(mx[mt][0] + 8.f);
          const __half2 hn1 = __float2half2_rn(mx[mt][1] + 8.f);
          sh[mt][2 * t][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn0)));
          sh[mt][2 * t][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn1)));
          sh[mt][2 * t + 1][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn0)));
          sh[mt][2 * t + 1][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn1)));
          const uint32_t p4[4] = { sh[mt][2 * t][0], sh[mt][2 * t][1], sh[mt][2 * t + 1][0], sh[mt][2 * t + 1][1] };
          mma16816_lsum(lsum0[mt], lsum2[mt], p4, ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          ldsm4t(vb, V + (uint32_t)(fa2Kv32(t * 16 + ((laneL >> 3) & 1) * 8 + (laneL & 7), (et + (laneL >> 4)) * 8) * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint32_t p4[4] = { sh[mt][2 * t][0], sh[mt][2 * t][1], sh[mt][2 * t + 1][0], sh[mt][2 * t + 1][1] };
            mma16816h(o[mt][et], p4, vb[0], vb[1]);
            mma16816h(o[mt][et + 1], p4, vb[2], vb[3]);
          }
        }
      }
    }
  }

  // Wait for every warp to leave the stage loop, then reuse smem for coalesced row staging.
  // Keep epilogue gate address calculation out of the main loop's live register set.
  __syncthreads();
  int q0Epi = q0, hEpi = (int)(hLive >> 1);
  uint32_t rlEpi = rl;
  const bool liveEpi = (hLive & 1u) != 0u;
  asm volatile("" : "+r"(q0Epi), "+r"(rlEpi), "+r"(hEpi));
  const int rgE = RR == 1 ? 0 : ((int)threadIdx.x >= NTR ? 1 : 0);
  const int warpE = ((int)threadIdx.x - rgE * NTR) >> 5;
  const int laneE = (int)threadIdx.x & 31, gE = laneE >> 2, tigE = laneE & 3;
  half* Ys = reinterpret_cast<half*>(smem) + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int i0 = q0Epi + warpE * 16 * MT + mt * 16 + gE, i1 = i0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tigE * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0]));
      const float2 f1 = __half22float2(asH2(o[mt][et][1]));
      if constexpr (NOGATE) {
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE) * (D + 8) + e) = cv(f0.x * inv0, f0.y * inv0);
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE + 8) * (D + 8) + e) = cv(f1.x * inv1, f1.y * inv1);
      } else {
        const int Wd = heads * D;
        const half* gBase = qkvg + (size_t)rlEpi * rowStride + hEpi * D + 3 * Wd;
        const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(gBase + (size_t)i0 * posStride + e) : half2{};
        const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(gBase + (size_t)i1 * posStride + e) : half2{};
        const float2 a = __half22float2(ga), b2 = __half22float2(gb);
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE) * (D + 8) + e) = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE + 8) * (D + 8) + e) = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 16 * MT; r0 += 8) {
    const int r = r0 + (laneE >> 2), c = (laneE & 3) * 8;
    const int i = q0Epi + warpE * 16 * MT + r;
    if (liveEpi && i < n) {
      OT* to = out + (size_t)rlEpi * outRowStride + (size_t)i * outPosStride + hEpi * D + c;
      *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

template <bool NB, class OT, bool NOGATE>
static void runChunked(const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream) {
  constexpr int RR = NB ? RR_NOBIAS : RR_BIAS;
  constexpr int BYTES = (int)(NB ? SMEM_NOBIAS : SMEM_BIAS);
  const size_t per = (size_t)(65535 / heads) * (size_t)RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    const dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((r + (size_t)(RR - 1)) / (size_t)RR) * (size_t)heads));
    af2Flash16_12K<NB, OT, NOGATE><<<grid, 32 * WARPS * RR, BYTES, stream>>>(
        qkvg + at * rowStride, bias, biasStride, out + at * outRowStride,
        n, heads, scale, (uint32_t)r, rowStride, posStride, outRowStride, outPosStride, sw);
  }
}

bool ready(int cc) {
  cudaFuncAttributes attr{};
  const bool sm12 = cc == 120 || cc == 121;
  // Check the switch in this TU too. An older PTX image can JIT to the right
  // binary version with an empty body, or a lower minor's cubin can load directly.
  if (!sm12 && !AF2FL16_8X_ARCH(cc * 10)) return false;
  const auto err = cudaFuncGetAttributes(&attr, af2Flash16_12K<false, half, false>);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.numRegs <= 4) return false;
  if (sm12) {
    if (attr.ptxVersion < 120) return false;
  } else if (attr.binaryVersion != cc || attr.ptxVersion < cc) return false;
  if (cudaFuncSetAttribute(af2Flash16_12K<false, half, false>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BIAS) != cudaSuccess) return false;
  if (cudaFuncSetAttribute(af2Flash16_12K<false, half, true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BIAS) != cudaSuccess) return false;
  if (cudaFuncSetAttribute(af2Flash16_12K<false, __nv_bfloat16, false>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BIAS) != cudaSuccess) return false;
  if (cudaFuncSetAttribute(af2Flash16_12K<true, __nv_bfloat16, false>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_NOBIAS) != cudaSuccess) return false;
  if (cudaFuncSetAttribute(af2Flash16_12K<true, half, false>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_NOBIAS) != cudaSuccess) return false;
  return true;
}

void launchBiasHalf(bool nogate, const half* qkvg, const half* bias, int biasStride,
                    half* out, int n, int heads, float scale, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, cudaStream_t stream) {
  if (nogate)
    runChunked<false, half, true>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
  else
    runChunked<false, half, false>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
}

void launchBiasBf16(const half* qkvg, const half* bias, int biasStride,
                    __nv_bfloat16* out, int n, int heads, float scale, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, cudaStream_t stream) {
  runChunked<false, __nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
}

void launchNoBiasBf16(const half* qkvg, __nv_bfloat16* out, int n, int heads, float scale, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, cudaStream_t stream) {
  runChunked<true, __nv_bfloat16, false>(qkvg, nullptr, 0, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
}

void launchNoBiasHalf(const half* qkvg, half* out, int n, int heads, float scale, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, cudaStream_t stream) {
  runChunked<true, half, false>(qkvg, nullptr, 0, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
}


#if LF_AF2_FLASH16_RR4_SM12
static_assert(SMEM_BIAS_4 <= 101376, "RR=4 config must fit 1 CTA/SM in 99 KB max dynamic SMEM");
static_assert((size_t)WARPS * RR_BIAS_4 * 16 * MT * (D + 8) * 2 <= SMEM_BIAS_4, "RR=4 output staging must fit");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
static __global__ void __launch_bounds__(32) af2Flash16Rr4ProbeK() {}
#else
static __global__ void af2Flash16Rr4ProbeK() {}
#endif
template <class OT, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR_BIAS_4 * 32, 1)
af2Flash16_12Rr4K(const half* qkvg, const half* bias, int biasStride, OT* out,
               int n, int heads, float scale, uint32_t rowsTotal,
               size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  constexpr bool NB = false;
  constexpr int RR = RR_BIAS_4;
  constexpr int NT = WARPS * RR * 32;
  constexpr int NTR = WARPS * 32;
  constexpr uint32_t KV_BYTES = (uint32_t)(RR * 2 * BK * D * 2);
  constexpr uint32_t STAGE = (uint32_t)STAGE_BIAS_4;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);

  const int rg = (int)threadIdx.x >> 7;
  const int tr = RR == 1 ? (int)threadIdx.x : ((int)threadIdx.x - rg * NTR);
  const int warp = tr >> 5;
  const int lane = (int)threadIdx.x & 31;

  const uint32_t perHead = (rowsTotal + (uint32_t)(RR - 1)) / (uint32_t)RR;
  uint32_t b, qt;
  if (sw > 0) {
    const uint32_t nq = gridDim.x;
    const uint32_t L = blockIdx.y * nq + blockIdx.x;
    const uint32_t perHeadBlocks = perHead * nq;
    const uint32_t r = L % perHeadBlocks;
    const uint32_t swU = (uint32_t)sw;
    const uint32_t group = r / (swU * nq);
    const uint32_t within = r % (swU * nq);
    const uint32_t left = perHead - group * swU;
    const uint32_t gsz = left < swU ? left : swU;
    b = (L / perHeadBlocks) * perHead + group * swU + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    const uint32_t hU = (uint32_t)heads;
    b = (blockIdx.y % hU) * perHead + blockIdx.y / hU;
    qt = blockIdx.x;
  } else {
    b = blockIdx.y;
    qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  uint32_t rl = (b % perHead) * (uint32_t)RR + (uint32_t)rg;
  const bool live = RR == 1 || rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const uint32_t hLive = ((uint32_t)h << 1) | (uint32_t)(live ? 1 : 0);
  const int q0 = (int)qt * BQ;

  constexpr int KV_CHUNKS = BK * (D / 8);          // 192
  constexpr int KV_PER = (KV_CHUNKS + NTR - 1) / NTR;  // 2
  constexpr int B_CHUNKS = NB ? 0 : (BQ * (BK / 8));   // 768
  constexpr int B_PER = NB ? 0 : ((B_CHUNKS + NT - 1) / NT);  // 3

  auto issue = [&](int j0, int st) {
    const int Wd = heads * D;
    const int rgI = (int)threadIdx.x >> 7;
    const int trI = RR == 1 ? (int)threadIdx.x : ((int)threadIdx.x - rgI * NTR);
    int q0i = q0, hi = (int)(hLive >> 1);
    uint32_t rli = rl;
    asm volatile("" : "+r"(q0i), "+r"(rli), "+r"(hi));
    const half* base = qkvg + (size_t)rli * rowStride + hi * D;
    const half* biasHead = NB ? nullptr : (bias + (size_t)hi * (size_t)n * (size_t)biasStride);
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
    const uint32_t K = stBase + (uint32_t)(rgI * 2 * BK * D * 2);
    const uint32_t V = K + (uint32_t)(BK * D * 2);
    const uint32_t B = stBase + KV_BYTES;
    const bool last = j0 + BK > n;
    if (!last) {
#pragma unroll 1
      for (int k = 0; k < KV_PER; ++k) {
        const int u = k * NTR + trI;
        if (KV_CHUNKS % NTR == 0 || u < KV_CHUNKS) {
          const int jj = u >> 2, c = (u & 3) * 8;
          const uint32_t off = (uint32_t)(fa2Kv32(jj, c) * 2);
          const half* p = base + (size_t)(j0 + jj) * posStride + Wd + c;
          cpAsync16(K + off, p, true);
          cpAsync16(V + off, p + Wd, true);
        }
      }
      if constexpr (!NB) {
#pragma unroll 1
        for (int k = 0; k < B_PER; ++k) {
          const int u = k * NT + (int)threadIdx.x;
          if (B_CHUNKS % NT == 0 || u < B_CHUNKS) {
            const int qi = u / (BK / 8), c8 = u % (BK / 8), c = c8 * 8, i = q0i + qi;
            const bool rowOk = i < n;
            const uint32_t off = (uint32_t)((qi * BK + bSwz48(qi, c8)) * 2);
            const half* bp = biasHead + (size_t)(rowOk ? i : 0) * (size_t)biasStride + (j0 + c);
            cpAsync16(B + off, rowOk ? bp : biasHead, rowOk);
          }
        }
      }
      cpCommit();
      return;
    }
#pragma unroll 1
    for (int k = 0; k < KV_PER; ++k) {
      const int u = k * NTR + trI;
      if (KV_CHUNKS % NTR != 0 && u >= KV_CHUNKS) continue;
      const int jj = u >> 2, c = (u & 3) * 8;
      const bool ok = j0 + jj < n;
      const uint32_t off = (uint32_t)(fa2Kv32(jj, c) * 2);
      const half* p = ok ? (base + (size_t)(j0 + jj) * posStride + Wd + c) : base;
      cpAsync16(K + off, p, ok);
      cpAsync16(V + off, p + Wd, ok);
    }
    if constexpr (!NB) {
#pragma unroll 1
      for (int k = 0; k < B_PER; ++k) {
        const int u = k * NT + (int)threadIdx.x;
        if (B_CHUNKS % NT != 0 && u >= B_CHUNKS) continue;
        const int qi = u / (BK / 8), c8 = u % (BK / 8), c = c8 * 8, i = q0i + qi;
        const bool ok = i < n && j0 + c < n;
        const uint32_t off = (uint32_t)((qi * BK + bSwz48(qi, c8)) * 2);
        const half* bp = ok ? (biasHead + (size_t)i * (size_t)biasStride + (j0 + c)) : biasHead;
        cpAsync16(B + off, bp, ok);
      }
    }
    cpCommit();
  };
  issue(0, 0);

  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    const half* qBase = qkvg + (size_t)rl * rowStride + h * D;
    const half2 v = *reinterpret_cast<const half2*>(qBase + (size_t)i * posStride + e);
    const float2 f = __half22float2(v);
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  const int g0 = lane >> 2, tig0 = lane & 3;
  auto ib0 = [&](int mt) { return q0 + warp * 16 * MT + mt * 16 + g0; };
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int e = ks * 16 + tig0 * 2;
      qa[mt][ks][0] = q2(ib0(mt), e);
      qa[mt][ks][1] = q2(ib0(mt) + 8, e);
      qa[mt][ks][2] = q2(ib0(mt), e + 8);
      qa[mt][ks][3] = q2(ib0(mt) + 8, e + 8);
    }
  }

  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;

  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    const int rgL = (int)threadIdx.x >> 7;
    const int warpL = ((int)threadIdx.x - rgL * NTR) >> 5;
    if (q0 + warpL * 16 * MT < n) {
      const int laneL = (int)threadIdx.x & 31;
      const uint32_t stBase = sb + (uint32_t)st * STAGE;
      uint32_t sh[MT][BK / 8][2];
      if constexpr (!NB) {
        const uint32_t B = stBase + KV_BYTES;
        const int bRowL = ((laneL >> 3) & 1) * 8 + (laneL & 7);
        const int bCAdd = laneL >> 4;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int qr = warpL * 16 * MT + mt * 16 + bRowL;
#pragma unroll
          for (int nt = 0; nt < BK / 8; nt += 2) {
            uint32_t r4[4];
            ldsm4(r4, B + (uint32_t)((qr * BK + bSwz48(bRowL, nt + bCAdd)) * 2));
            sh[mt][nt][0] = r4[0];
            sh[mt][nt][1] = r4[1];
            sh[mt][nt + 1][0] = r4[2];
            sh[mt][nt + 1][1] = r4[3];
          }
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) { sh[mt][nt][0] = 0u; sh[mt][nt][1] = 0u; }
      }
      if (tile == tiles - 1) {
        const int tigL = laneL & 3;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jg = tile * BK + nt * 8 + tigL * 2;
            if (jg >= n) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
            }
            if (jg + 1 >= n) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
            }
          }
      }
      {
        const uint32_t K = stBase + (uint32_t)(rgL * 2 * BK * D * 2);
        uint32_t kb[4];
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          ldsm4(kb, K + (uint32_t)(fa2Kv32(nt * 8 + (laneL & 7), (laneL >> 3) * 8) * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(sh[mt][nt], qa[mt][0], kb[0], kb[1]);
            mma16816h(sh[mt][nt], qa[mt][1], kb[2], kb[3]);
          }
        }
      }
      float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) {
          x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
          x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
        }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
        t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          over |= t0_[mt] > mx[mt][0] + SPEC_RISE || t1_[mt] > mx[mt][1] + SPEC_RISE;
        full = __any_sync(~0u, over);
      }
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          if (tile == 0) {
            mx[mt][0] = __half2float(__float2half(t0));
            mx[mt][1] = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
            const float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0;
            mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
              o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
            }
            lsum0[mt] *= c0;
            lsum2[mt] *= c1;
          }
        }
      }
      const uint32_t V = stBase + (uint32_t)((rgL * 2 + 1) * BK * D * 2);
      uint32_t vb[4];
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const __half2 hn0 = __float2half2_rn(mx[mt][0] + 8.f);
          const __half2 hn1 = __float2half2_rn(mx[mt][1] + 8.f);
          sh[mt][2 * t][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn0)));
          sh[mt][2 * t][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn1)));
          sh[mt][2 * t + 1][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn0)));
          sh[mt][2 * t + 1][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn1)));
          const uint32_t p4[4] = { sh[mt][2 * t][0], sh[mt][2 * t][1], sh[mt][2 * t + 1][0], sh[mt][2 * t + 1][1] };
          mma16816_lsum(lsum0[mt], lsum2[mt], p4, ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          ldsm4t(vb, V + (uint32_t)(fa2Kv32(t * 16 + ((laneL >> 3) & 1) * 8 + (laneL & 7), (et + (laneL >> 4)) * 8) * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint32_t p4[4] = { sh[mt][2 * t][0], sh[mt][2 * t][1], sh[mt][2 * t + 1][0], sh[mt][2 * t + 1][1] };
            mma16816h(o[mt][et], p4, vb[0], vb[1]);
            mma16816h(o[mt][et + 1], p4, vb[2], vb[3]);
          }
        }
      }
    }
  }

  // Wait for every warp to leave the stage loop, then reuse smem for coalesced row staging.
  // Keep epilogue gate address calculation out of the main loop's live register set.
  __syncthreads();
  int q0Epi = q0, hEpi = (int)(hLive >> 1);
  uint32_t rlEpi = rl;
  const bool liveEpi = (hLive & 1u) != 0u;
  asm volatile("" : "+r"(q0Epi), "+r"(rlEpi), "+r"(hEpi));
  const int rgE = (int)threadIdx.x >> 7;
  const int warpE = ((int)threadIdx.x - rgE * NTR) >> 5;
  const int laneE = (int)threadIdx.x & 31, gE = laneE >> 2, tigE = laneE & 3;
  half* Ys = reinterpret_cast<half*>(smem) + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int i0 = q0Epi + warpE * 16 * MT + mt * 16 + gE, i1 = i0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tigE * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0]));
      const float2 f1 = __half22float2(asH2(o[mt][et][1]));
      if constexpr (NOGATE) {
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE) * (D + 8) + e) = cv(f0.x * inv0, f0.y * inv0);
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE + 8) * (D + 8) + e) = cv(f1.x * inv1, f1.y * inv1);
      } else {
        const int Wd = heads * D;
        const half* gBase = qkvg + (size_t)rlEpi * rowStride + hEpi * D + 3 * Wd;
        const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(gBase + (size_t)i0 * posStride + e) : half2{};
        const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(gBase + (size_t)i1 * posStride + e) : half2{};
        const float2 a = __half22float2(ga), b2 = __half22float2(gb);
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE) * (D + 8) + e) = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE + 8) * (D + 8) + e) = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 16 * MT; r0 += 8) {
    const int r = r0 + (laneE >> 2), c = (laneE & 3) * 8;
    const int i = q0Epi + warpE * 16 * MT + r;
    if (liveEpi && i < n) {
      OT* to = out + (size_t)rlEpi * outRowStride + (size_t)i * outPosStride + hEpi * D + c;
      *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

template <class OT, bool NOGATE>
static void launchImplRr4(const half* qkvg, const half* bias, int biasStride, OT* out,
                          int n, int heads, float scale, size_t rows,
                          size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                          int sw, cudaStream_t stream) {
  if (n <= 0 || heads <= 0 || heads > 65535 || rows == 0) return;
  const size_t per = (size_t)(65535 / heads) * (size_t)RR_BIAS_4;
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    const size_t r = std::min(per, rows - r0);
    const dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((r + (size_t)(RR_BIAS_4 - 1)) / (size_t)RR_BIAS_4) * (size_t)heads));
    af2Flash16_12Rr4K<OT, NOGATE><<<grid, 32 * WARPS * RR_BIAS_4, SMEM_BIAS_4, stream>>>(
        qkvg + r0 * rowStride, bias, biasStride, out + r0 * outRowStride,
        n, heads, scale, (uint32_t)r, rowStride, posStride, outRowStride, outPosStride, sw);
  }
}

struct RelaxedCaptureGuardRr4 {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuardRr4() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuardRr4() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

bool readyRr4(int cc) {
  if (cc != 120 && cc != 121) return false;
  RelaxedCaptureGuardRr4 guard;
  if (!guard.active) return false;
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int devCc = major * 10 + minor;
  if (devCc != 120 && devCc != 121) return false;
  if ((size_t)maxSmem < SMEM_BIAS_4) return false;
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, af2Flash16Rr4ProbeK) != cudaSuccess || pa.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(af2Flash16_12Rr4K<half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BIAS_4) != cudaSuccess ||
      cudaFuncSetAttribute(af2Flash16_12Rr4K<half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BIAS_4) != cudaSuccess ||
      cudaFuncSetAttribute(af2Flash16_12Rr4K<__nv_bfloat16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BIAS_4) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launchBiasHalfRr4(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                       int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream) {
  if (nogate) launchImplRr4<half, true>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
  else        launchImplRr4<half, false>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
}

void launchBiasBf16Rr4(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                       int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream) {
  launchImplRr4<__nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
}
#endif

#if LF_AF2_FLASH16_RR6_SM12
static_assert(16 * MT_RR6 * WARPS_RR6 == BQ, "RR=6 MT=4 WARPS=2 must keep BQ=128");
static_assert(SMEM_BIAS_6 <= 101376, "RR=6 config must fit 1 CTA/SM in 99 KB max dynamic SMEM");
static_assert((size_t)WARPS_RR6 * RR_BIAS_6 * 16 * MT_RR6 * (D + 8) * 2 <= SMEM_BIAS_6,
              "RR=6 output staging must fit in SMEM_BIAS_6");

// 0-ULP 1-CTA/SM RR=6, WARPS=2, MT=4 biased FP16-accum attention for sm_120.
// Shares each BK=48 pair-bias tile across 6 rows (3x fewer bias reads than stock RR=2)
// and processes 64 Q-rows per warp in two 32-row register-reusing halves (mg=0,2)
// with a __syncwarp() separator so sh[2][6][2] stays 0-spill inside 168 regs/thread.
template <class OT, bool NOGATE>
__global__ void __launch_bounds__(WARPS_RR6 * RR_BIAS_6 * 32, 1)
af2Flash16_12Rr6K(const half* qkvg, const half* bias, int biasStride, OT* out,
                  int n, int heads, float scale, uint32_t rowsTotal,
                  size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
  constexpr int RR = RR_BIAS_6;
  constexpr int NT = WARPS_RR6 * RR * 32;  // 384
  constexpr int NTR = WARPS_RR6 * 32;      // 64
  constexpr uint32_t KV_BYTES = (uint32_t)(RR * 2 * BK * D * 2);
  constexpr uint32_t STAGE = (uint32_t)STAGE_BIAS_6;
  constexpr uint32_t EIGHT_H2 = 0x48004800u;  // __half2(8.f, 8.f)
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);

  const int tid = (int)threadIdx.x;
  const int rgC = tid >> 6;          // 0..5
  const int warpC = (tid >> 5) & 1;  // 0..1

  const uint32_t perHead = (rowsTotal + (uint32_t)(RR - 1)) / (uint32_t)RR;
  uint32_t b, qt;
  if (sw > 0) {
    const uint32_t nq = gridDim.x;
    const uint32_t L = blockIdx.y * nq + blockIdx.x;
    const uint32_t perHeadBlocks = perHead * nq;
    const uint32_t r = L % perHeadBlocks;
    const uint32_t swU = (uint32_t)sw;
    const uint32_t group = r / (swU * nq);
    const uint32_t within = r % (swU * nq);
    const uint32_t left = perHead - group * swU;
    const uint32_t gsz = left < swU ? left : swU;
    b = (L / perHeadBlocks) * perHead + group * swU + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    const uint32_t hU = (uint32_t)heads;
    b = (blockIdx.y % hU) * perHead + blockIdx.y / hU;
    qt = blockIdx.x;
  } else {
    b = blockIdx.y;
    qt = blockIdx.x;
  }
  const int hC = (int)(b / perHead);
  uint32_t rlC = (b % perHead) * (uint32_t)RR + (uint32_t)rgC;
  const bool liveC = rlC < rowsTotal;
  if (!liveC) rlC = rowsTotal - 1;
  const uint32_t hLive = ((uint32_t)hC << 1) | (uint32_t)(liveC ? 1 : 0);
  const int q0C = (int)qt * BQ;

  constexpr int KV_CHUNKS = BK * (D / 8);          // 192 = 3 * 64 exact
  constexpr int KV_PER = KV_CHUNKS / NTR;          // 3
  constexpr int B_CHUNKS = BQ * (BK / 8);          // 768 = 2 * 384 exact
  constexpr int B_PER = B_CHUNKS / NT;             // 2

  auto issue = [&](int j0, int st) {
    const int trI = (int)threadIdx.x & 63;
    const int rgI = (int)threadIdx.x >> 6;
    int q0i = q0C, hi = (int)(hLive >> 1);
    uint32_t rli = rlC;
    asm volatile("" : "+r"(q0i), "+r"(rli), "+r"(hi));
    const int Wd = heads * D;
    const half* base = qkvg + (size_t)rli * rowStride + hi * D;
    const half* biasHead = bias + (size_t)hi * (size_t)n * (size_t)biasStride;
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
    const uint32_t K = stBase + (uint32_t)(rgI * 2 * BK * D * 2);
    const uint32_t V = K + (uint32_t)(BK * D * 2);
    const uint32_t B = stBase + KV_BYTES;
    const bool last = j0 + BK > n;
    if (!last) {
#pragma unroll 1
      for (int k = 0; k < KV_PER; ++k) {
        const int u = k * NTR + trI;
        const int jj = u >> 2, c = (u & 3) * 8;
        const uint32_t off = (uint32_t)(fa2Kv32(jj, c) * 2);
        const half* p = base + (size_t)(j0 + jj) * posStride + Wd + c;
        cpAsync16(K + off, p, true);
        cpAsync16(V + off, p + Wd, true);
      }
#pragma unroll 1
      for (int k = 0; k < B_PER; ++k) {
        const int u = k * NT + (int)threadIdx.x;
        const int qi = u / (BK / 8), c8 = u % (BK / 8), c = c8 * 8, i = q0i + qi;
        const bool rowOk = i < n;
        const uint32_t off = (uint32_t)((qi * BK + bSwz48(qi, c8)) * 2);
        const half* bp = biasHead + (size_t)(rowOk ? i : 0) * (size_t)biasStride + (j0 + c);
        cpAsync16(B + off, rowOk ? bp : biasHead, rowOk);
      }
      cpCommit();
      return;
    }
#pragma unroll 1
    for (int k = 0; k < KV_PER; ++k) {
      const int u = k * NTR + trI;
      const int jj = u >> 2, c = (u & 3) * 8;
      const bool ok = j0 + jj < n;
      const uint32_t off = (uint32_t)(fa2Kv32(jj, c) * 2);
      const half* p = ok ? (base + (size_t)(j0 + jj) * posStride + Wd + c) : base;
      cpAsync16(K + off, p, ok);
      cpAsync16(V + off, p + Wd, ok);
    }
#pragma unroll 1
    for (int k = 0; k < B_PER; ++k) {
      const int u = k * NT + (int)threadIdx.x;
      const int qi = u / (BK / 8), c8 = u % (BK / 8), c = c8 * 8, i = q0i + qi;
      const bool ok = i < n && j0 + c < n;
      const uint32_t off = (uint32_t)((qi * BK + bSwz48(qi, c8)) * 2);
      const half* bp = ok ? (biasHead + (size_t)i * (size_t)biasStride + (j0 + c)) : biasHead;
      cpAsync16(B + off, bp, ok);
    }
    cpCommit();
  };
  issue(0, 0);

  uint32_t qa[MT_RR6][2][4];
  {
    const int lane = tid & 31, g0 = lane >> 2, tig0 = lane & 3;
    const half* qBase = qkvg + (size_t)rlC * rowStride + hC * D;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v = *reinterpret_cast<const half2*>(qBase + (size_t)i * posStride + e);
      const float2 f = __half22float2(v);
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT_RR6; ++mt) {
      const int ib = q0C + warpC * 64 + mt * 16 + g0;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig0 * 2;
        qa[mt][ks][0] = q2(ib, e);
        qa[mt][ks][1] = q2(ib + 8, e);
        qa[mt][ks][2] = q2(ib, e + 8);
        qa[mt][ks][3] = q2(ib + 8, e + 8);
      }
    }
  }

  uint32_t o[MT_RR6][4][2] = {};
  uint32_t mxh[MT_RR6] = { 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u };
  float lsum0[MT_RR6] = {}, lsum2[MT_RR6] = {};
  const int tiles = (n + BK - 1) / BK;

  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    const int tidL = (int)threadIdx.x;
    const int rgL = tidL >> 6;
    const int warpL = (tidL >> 5) & 1;
    if (q0C + warpL * 64 < n) {
      const int laneL = tidL & 31;
      const uint32_t stBase = sb + (uint32_t)st * STAGE;
      const uint32_t K = stBase + (uint32_t)(rgL * 2 * BK * D * 2);
      const uint32_t V = K + (uint32_t)(BK * D * 2);
      const uint32_t B = stBase + KV_BYTES;
      const int bRowL = ((laneL >> 3) & 1) * 8 + (laneL & 7);
      const int bCAdd = laneL >> 4;

      auto doHalf = [&](auto mgTag) {
        constexpr int mg = decltype(mgTag)::value;
        uint32_t sh[2][BK / 8][2];
#pragma unroll
        for (int d = 0; d < 2; ++d) {
          const int qr = warpL * 64 + (mg + d) * 16 + bRowL;
#pragma unroll
          for (int nt = 0; nt < BK / 8; nt += 2) {
            uint32_t r4[4];
            ldsm4(r4, B + (uint32_t)((qr * BK + bSwz48(bRowL, nt + bCAdd)) * 2));
            sh[d][nt][0] = r4[0];
            sh[d][nt][1] = r4[1];
            sh[d][nt + 1][0] = r4[2];
            sh[d][nt + 1][1] = r4[3];
          }
        }
        if (tile == tiles - 1) {
          const int tigL = laneL & 3;
#pragma unroll
          for (int d = 0; d < 2; ++d)
#pragma unroll
            for (int nt = 0; nt < BK / 8; ++nt) {
              const int jg = tile * BK + nt * 8 + tigL * 2;
              if (jg >= n) {
                sh[d][nt][0] = (sh[d][nt][0] & 0xFFFF0000u) | 0xFC00u;
                sh[d][nt][1] = (sh[d][nt][1] & 0xFFFF0000u) | 0xFC00u;
              }
              if (jg + 1 >= n) {
                sh[d][nt][0] = (sh[d][nt][0] & 0xFFFFu) | 0xFC000000u;
                sh[d][nt][1] = (sh[d][nt][1] & 0xFFFFu) | 0xFC000000u;
              }
            }
        }
        uint32_t kb[4];
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          ldsm4(kb, K + (uint32_t)(fa2Kv32(nt * 8 + (laneL & 7), (laneL >> 3) * 8) * 2));
#pragma unroll
          for (int d = 0; d < 2; ++d) {
            mma16816h(sh[d][nt], qa[mg + d][0], kb[0], kb[1]);
            mma16816h(sh[d][nt], qa[mg + d][1], kb[2], kb[3]);
          }
        }
        float t0_[2], t1_[2];
        bool over = false;
#pragma unroll
        for (int d = 0; d < 2; ++d) {
          __half2 x0 = asH2(sh[d][0][0]), x1 = asH2(sh[d][0][1]);
#pragma unroll
          for (int nt = 1; nt < BK / 8; ++nt) {
            x0 = __hmax2(x0, asH2(sh[d][nt][0]));
            x1 = __hmax2(x1, asH2(sh[d][nt][1]));
          }
          t0_[d] = fmaxf(__low2float(x0), __high2float(x0));
          t1_[d] = fmaxf(__low2float(x1), __high2float(x1));
          const float2 mf = __half22float2(asH2(mxh[mg + d]));
          over |= (t0_[d] > mf.x + SPEC_RISE) || (t1_[d] > mf.y + SPEC_RISE);
        }
        if (tile == 0 || __any_sync(~0u, over)) {
#pragma unroll
          for (int d = 0; d < 2; ++d) {
            const int mt = mg + d;
            float t0 = t0_[d], t1 = t1_[d];
            t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
            t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
            t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
            t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
            if (tile == 0) {
              mxh[mt] = asU32(__floats2half2_rn(t0, t1));
            } else {
              const float2 mf = __half22float2(asH2(mxh[mt]));
              const __half2 nh = __floats2half2_rn(fmaxf(mf.x, t0), fmaxf(mf.y, t1));
              const float2 nf = __half22float2(nh);
              const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
              mxh[mt] = asU32(nh);
              const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
              for (int et = 0; et < 4; ++et) {
                o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
                o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
              }
              lsum0[mt] *= c0;
              lsum2[mt] *= c1;
            }
          }
        }
        uint32_t vb[4];
#pragma unroll
        for (int t = 0; t < BK / 16; ++t) {
#pragma unroll
          for (int d = 0; d < 2; ++d) {
            const int mt = mg + d;
            const __half2 mh = __hadd2(asH2(mxh[mt]), asH2(EIGHT_H2));
            const __half2 hn0 = __low2half2(mh), hn1 = __high2half2(mh);
            sh[d][2 * t][0] = ex2h2(asU32(__hsub2(asH2(sh[d][2 * t][0]), hn0)));
            sh[d][2 * t][1] = ex2h2(asU32(__hsub2(asH2(sh[d][2 * t][1]), hn1)));
            sh[d][2 * t + 1][0] = ex2h2(asU32(__hsub2(asH2(sh[d][2 * t + 1][0]), hn0)));
            sh[d][2 * t + 1][1] = ex2h2(asU32(__hsub2(asH2(sh[d][2 * t + 1][1]), hn1)));
            const uint32_t p4[4] = { sh[d][2 * t][0], sh[d][2 * t][1], sh[d][2 * t + 1][0], sh[d][2 * t + 1][1] };
            mma16816_lsum(lsum0[mt], lsum2[mt], p4, ONES_H2, ONES_H2);
          }
#pragma unroll
          for (int et = 0; et < 4; et += 2) {
            ldsm4t(vb, V + (uint32_t)(fa2Kv32(t * 16 + ((laneL >> 3) & 1) * 8 + (laneL & 7), (et + (laneL >> 4)) * 8) * 2));
#pragma unroll
            for (int d = 0; d < 2; ++d) {
              const int mt = mg + d;
              const uint32_t p4[4] = { sh[d][2 * t][0], sh[d][2 * t][1], sh[d][2 * t + 1][0], sh[d][2 * t + 1][1] };
              mma16816h(o[mt][et], p4, vb[0], vb[1]);
              mma16816h(o[mt][et + 1], p4, vb[2], vb[3]);
            }
          }
        }
      };
      doHalf(std::integral_constant<int, 0>{});
      __syncwarp();
      doHalf(std::integral_constant<int, 2>{});
    }
  }

  __syncthreads();
  int q0Epi = q0C, hEpi = (int)(hLive >> 1);
  uint32_t rlEpi = rlC;
  const bool liveEpi = (hLive & 1u) != 0u;
  asm volatile("" : "+r"(q0Epi), "+r"(rlEpi), "+r"(hEpi));
  const int warpE = ((int)threadIdx.x >> 5) & 1;
  const int laneE = (int)threadIdx.x & 31, gE = laneE >> 2, tigE = laneE & 3;
  half* Ys = reinterpret_cast<half*>(smem) + (size_t)(threadIdx.x >> 5) * (16 * MT_RR6) * (D + 8);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
#pragma unroll
  for (int mt = 0; mt < MT_RR6; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int i0 = q0Epi + warpE * 64 + mt * 16 + gE, i1 = i0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tigE * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0]));
      const float2 f1 = __half22float2(asH2(o[mt][et][1]));
      if constexpr (NOGATE) {
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE) * (D + 8) + e) = cv(f0.x * inv0, f0.y * inv0);
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE + 8) * (D + 8) + e) = cv(f1.x * inv1, f1.y * inv1);
      } else {
        const int Wd = heads * D;
        const half* gBase = qkvg + (size_t)rlEpi * rowStride + hEpi * D + 3 * Wd;
        const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(gBase + (size_t)i0 * posStride + e) : half2{};
        const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(gBase + (size_t)i1 * posStride + e) : half2{};
        const float2 a = __half22float2(ga), b2 = __half22float2(gb);
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE) * (D + 8) + e) = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + gE + 8) * (D + 8) + e) = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 16 * MT_RR6; r0 += 8) {
    const int r = r0 + (laneE >> 2), c = (laneE & 3) * 8;
    const int i = q0Epi + warpE * 64 + r;
    if (liveEpi && i < n) {
      OT* to = out + (size_t)rlEpi * outRowStride + (size_t)i * outPosStride + hEpi * D + c;
      *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

template <class OT, bool NOGATE>
static void launchImplRr6(const half* qkvg, const half* bias, int biasStride, OT* out,
                          int n, int heads, float scale, size_t rows,
                          size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                          int sw, cudaStream_t stream) {
  if (n <= 0 || heads <= 0 || heads > 65535 || rows == 0) return;
  const size_t per = (size_t)(65535 / heads) * (size_t)RR_BIAS_6;
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    const size_t r = std::min(per, rows - r0);
    const dim3 grid((unsigned)((n + BQ - 1) / BQ),
                    (unsigned)(((r + (size_t)(RR_BIAS_6 - 1)) / (size_t)RR_BIAS_6) * (size_t)heads));
    af2Flash16_12Rr6K<OT, NOGATE><<<grid, 32 * WARPS_RR6 * RR_BIAS_6, SMEM_BIAS_6, stream>>>(
        qkvg + r0 * rowStride, bias, biasStride, out + r0 * outRowStride,
        n, heads, scale, (uint32_t)r, rowStride, posStride, outRowStride, outPosStride, sw);
  }
}

struct RelaxedCaptureGuardRr6 {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuardRr6() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuardRr6() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

template <class Fn>
static bool prepRr6Kernel(Fn fn) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.numRegs <= 4 || attr.binaryVersion != 120 || attr.ptxVersion < 120) return false;
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BIAS_6) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool readyRr6(int cc) {
  if (cc != 120) return false;
  RelaxedCaptureGuardRr6 guard;
  if (!guard.active) return false;
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (major * 10 + minor != 120) return false;
  if ((size_t)maxSmem < SMEM_BIAS_6) return false;
  if constexpr (RR6_AUTO) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (sms != 188 && sms != 170) return false;
  }
  if (!prepRr6Kernel(af2Flash16_12Rr6K<half, false>) ||
      !prepRr6Kernel(af2Flash16_12Rr6K<half, true>) ||
      !prepRr6Kernel(af2Flash16_12Rr6K<__nv_bfloat16, false>)) {
    return false;
  }
  return true;
}

void launchBiasHalfRr6(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                       int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream) {
  if (nogate) launchImplRr6<half, true>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
  else        launchImplRr6<half, false>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
}

void launchBiasBf16Rr6(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                       int n, int heads, float scale, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream) {
  launchImplRr6<__nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, sw, stream);
}
#endif

}  // namespace af2flash16
#endif
