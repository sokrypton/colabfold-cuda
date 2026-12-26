// fg2r48l2_tu.cu - GeForce/Workstation Blackwell (sm_120 / sm_121, Ada sm_89-ready) 2-CTA/SM 42 KB
// 48-wide token diffusion attention (uint8_t E4M3 x2 and half outputs; exact FP32 and 2x HMMA.F16 P*V).
// Guarded strictly by #if LF_FG2R48_L2_SM12 (empty TU when 0) and device body guarded by sm_89/sm_120/sm_121
// so multi-arch builds (sm_75,80,86,89,90a,100a,120,120a,121,121a) stay 100% clean with zero TMA and zero spills.
#include "fg2r48l2.h"
#if LF_FG2R48_L2_SM12
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace fg2r48l2 {
static_assert(SMEM <= 49152 && (size_t)MINB * (SMEM + 1024) <= 101376, "2 CTAs/SM in 100 KB SMEM");
static_assert((size_t)WARPS * 16 * 96 <= SMEM, "swizzled epilogue fits stages");

#if defined(__CUDA_ARCH__) && ((LF_FG2R48_L2_SM89 && __CUDA_ARCH__ == 890) || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define FG2R48L2_DEV 1
#else
#define FG2R48L2_DEV 0
#endif

#if FG2R48L2_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;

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

__device__ __forceinline__ void ldsm2(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return (uint32_t)r;
}
__device__ __forceinline__ uint2 e4m3Pack8(const uint4 h) {
  return make_uint2(e4m3x2(h.x) | (e4m3x2(h.y) << 16), e4m3x2(h.z) | (e4m3x2(h.w) << 16));
}

// Zero-pad bank-conflict-free 6-chunk (96 B/row = 24 banks/row) XOR swizzle for D=48 K/V, BK=48 Bias, and epilogue Os
__device__ __forceinline__ uint32_t kv48ByteOff(int row, int c8) {
  return (uint32_t)(row * 96 + ((c8 ^ ((row >> 2) & 1)) << 4));
}
#endif

// =================================================================================================
// 2-CTA/SM 42 KB D=48 Token Diffusion Attention Kernel (zero-pad XOR swizzle, running-pointer issue,
// zero-idle-lane coalesced epilogue, exact FP32 or 2x HMMA.F16 P*V w/ Sterbenz split & pvOvf guard).
// NOTE: No __restrict__ on pointer arguments (KITE #8085172259 alias-safety discipline).
// =================================================================================================
template <class OT, bool A16>
__global__ void __launch_bounds__(WARPS * 32, MINB)
fg2r48K(const half* qkvg, const half* bias, int biasStride, OT* out,
        int n, int heads, float scale, const float* qBias, size_t rowsTotal, unsigned* pvOvf) {
#if FG2R48L2_DEV
  constexpr int NT = WARPS * 32;
  constexpr bool OUT8 = std::is_same_v<OT, uint8_t>;
  constexpr int KV_CHUNKS = BK * 6;
  constexpr int B_CHUNKS = BQ * 6;
  constexpr int KV_PER = (KV_CHUNKS + NT - 1) / NT;
  constexpr int B_PER = B_CHUNKS / NT;
  static_assert(B_CHUNKS % NT == 0, "exact 6 bias chunks/thread");

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  const unsigned b = blockIdx.y, qt = blockIdx.x;
  const int h = (int)(b / (unsigned)rowsTotal);
  const size_t rl = (size_t)(b % (unsigned)rowsTotal);

  const size_t Wd = (size_t)heads * D, W4 = 4 * Wd;
  const half* base = qkvg + rl * (size_t)n * W4 + (size_t)h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * (size_t)n * (size_t)biasStride;

  // Precomputed running pointers (zero u/6 integer div or 64-bit mul inside tile loop)
  const half* kvCur[KV_PER]; uint32_t kvOff[KV_PER]; int kvJ[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    const int u = k * NT + tid;
    const bool valid = u < KV_CHUNKS;
    const int jj = valid ? (u / 6) : 0, c8 = valid ? (u - jj * 6) : 0;
    kvJ[k] = valid ? jj : (1 << 30);
    kvOff[k] = valid ? kv48ByteOff(jj, c8) : 0u;
    kvCur[k] = base + (size_t)jj * W4 + Wd + c8 * 8;
  }
  const half* bCur[B_PER]; uint32_t bOff[B_PER]; int bC[B_PER]; bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    const int u = k * NT + tid;
    const int qi = u / 6, c8 = u - qi * 6, i = q0 + qi;
    bRow[k] = i < n;
    bC[k] = c8 * 8;
    bOff[k] = kv48ByteOff(qi, c8);
    bCur[k] = biasHead + (size_t)(bRow[k] ? i : 0) * (size_t)biasStride + c8 * 8;
  }
  const size_t kvStep = (size_t)BK * W4;
  constexpr uint32_t B_ST_OFF = (uint32_t)(2 * KV_BYTES);

  auto issue = [&](int j0, int st) {
    const uint32_t K = sb + (uint32_t)(st * STAGE);
    const uint32_t V = K + (uint32_t)KV_BYTES;
    const uint32_t B = K + B_ST_OFF;
    if (j0 + BK <= n) {
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if (kvJ[k] < (1 << 30)) {
          cpAsync16(K + kvOff[k], kvCur[k], true);
          cpAsync16(V + kvOff[k], kvCur[k] + Wd, true);
        }
        kvCur[k] += kvStep;
      }
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        cpAsync16(B + bOff[k], bRow[k] ? bCur[k] : biasHead, bRow[k]);
        bCur[k] += BK;
      }
      cpCommit();
      return;
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      if (kvJ[k] >= (1 << 30)) continue;
      const bool ok = j0 + kvJ[k] < n;
      cpAsync16(K + kvOff[k], ok ? kvCur[k] : base, ok);
      cpAsync16(V + kvOff[k], (ok ? kvCur[k] : base) + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = bRow[k] && (j0 + bC[k] < n);
      cpAsync16(B + bOff[k], ok ? bCur[k] : biasHead, ok);
    }
    cpCommit();
  };
  issue(0, 0);

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][3][4];
  {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * W4 + e);
      float2 f = __half22float2(v);
      if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  using OA = std::conditional_t<A16, uint32_t, float>;
  OA o[MT][6][A16 ? 2 : 4] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  uint32_t bad = 0u;

  const int tiles = (n + BK - 1) / BK;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7), bCAdd = lane >> 4;
  const int kLane7 = lane & 7, kLaneC = lane >> 3, kLaneC2 = (lane >> 3) & 1;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7), vCAdd = lane >> 4;

  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    if (warpLive) {
      const uint32_t K = sb + (uint32_t)(st * STAGE);
      const uint32_t V = K + (uint32_t)KV_BYTES;
      const uint32_t B = K + B_ST_OFF;

      uint32_t sh[MT][6][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int qr = warp * 16 * MT + mt * 16 + bRowL;
#pragma unroll
        for (int nt = 0; nt < 6; nt += 2) {
          uint32_t r4[4];
          ldsm4(r4, B + kv48ByteOff(qr, nt + bCAdd));
          sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
          sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
        }
      }
      if (tile == tiles - 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 6; ++nt) {
            const int jg = tile * BK + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      uint32_t kb4[2][4];
      ldsm4(kb4[0], K + kv48ByteOff(kLane7, kLaneC));
#pragma unroll
      for (int nt = 0; nt < 6; ++nt) {
        const int cur = nt & 1;
        uint32_t kb2[2];
        ldsm2(kb2, K + kv48ByteOff(nt * 8 + kLane7, 4 + kLaneC2));
        if (nt + 1 < 6) ldsm4(kb4[cur ^ 1], K + kv48ByteOff((nt + 1) * 8 + kLane7, kLaneC));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb4[cur][0], kb4[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb4[cur][2], kb4[cur][3]);
          mma16816h(sh[mt][nt], qa[mt][2], kb2[0], kb2[1]);
        }
      }

      constexpr float SPEC_RISE = A16 ? 4.f : 8.f;
      [[maybe_unused]] constexpr float P_BIAS = A16 ? 8.f : 0.f;
      float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 6; ++nt) {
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
        for (int mt = 0; mt < MT; ++mt) over |= (t0_[mt] > mx[mt][0] + SPEC_RISE) || (t1_[mt] > mx[mt][1] + SPEC_RISE);
        full = __any_sync(0xFFFFFFFFu, over);
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], V + kv48ByteOff(vRowL, vCAdd));
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(0xFFFFFFFFu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xFFFFFFFFu, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 2));
          if ((i0 < n && !isfinite(t0) && t0 != -INFINITY) || (i1 < n && !isfinite(t1) && t1 != -INFINITY)) bad = 1u;
          if (tile == 0) {
            mx[mt][0] = fmaxf(t0, -65504.f);
            mx[mt][1] = fmaxf(t1, -65504.f);
          } else {
            const float n0 = fmaxf(mx[mt][0], t0), n1 = fmaxf(mx[mt][1], t1);
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            if constexpr (A16) {
              const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
              for (int et = 0; et < 6; ++et) {
                o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
                o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
              }
            } else {
#pragma unroll
              for (int et = 0; et < 6; ++et) {
                o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1;
              }
            }
            lsum0[mt] *= c0; lsum2[mt] *= c1;
          }
        }
      }

      __half2 hi0[MT], hi1[MT];
      [[maybe_unused]] __half2 lo0[MT], lo1[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if constexpr (A16) {
          const float m0 = mx[mt][0] + P_BIAS, m1 = mx[mt][1] + P_BIAS;
          const __half h0 = __float2half_rn(fminf(fmaxf(m0, -65504.f), 65504.f));
          const __half h1 = __float2half_rn(fminf(fmaxf(m1, -65504.f), 65504.f));
          hi0[mt] = __half2half2(h0); hi1[mt] = __half2half2(h1);
          lo0[mt] = __float2half2_rn(m0 - __half2float(h0));
          lo1[mt] = __float2half2_rn(m1 - __half2float(h1));
        } else {
          hi0[mt] = __float2half2_rn(mx[mt][0]);
          hi1[mt] = __float2half2_rn(mx[mt][1]);
        }
      }

#pragma unroll
      for (int t = 0; t < 3; ++t) {
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          if constexpr (A16) {
            pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]), hi0[mt]), lo0[mt])));
            pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]), hi1[mt]), lo1[mt])));
            pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hi0[mt]), lo0[mt])));
            pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hi1[mt]), lo1[mt])));
          } else {
            pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hi0[mt])));
            pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hi1[mt])));
            pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hi0[mt])));
            pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hi1[mt])));
          }
          mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < 6; et += 2) {
          const int cur = (t * 3 + (et >> 1)) & 1;
          if (et + 2 < 6) ldsm4t(vb[cur ^ 1], V + kv48ByteOff(t * 16 + vRowL, et + 2 + vCAdd));
          else if (t + 1 < 3) ldsm4t(vb[cur ^ 1], V + kv48ByteOff((t + 1) * 16 + vRowL, vCAdd));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if constexpr (A16) {
              mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
              mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
            } else {
              mma16816(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
              mma16816(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
            }
          }
        }
      }

      if constexpr (A16) {
        if (tile + 1 < tiles) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t om0 = o[mt][0][0] & 0x7FFF7FFFu, om1 = o[mt][0][1] & 0x7FFF7FFFu;
#pragma unroll
            for (int et = 1; et < 6; ++et) {
              om0 = asU32(__hmax2(asH2(om0), asH2(o[mt][et][0] & 0x7FFF7FFFu)));
              om1 = asU32(__hmax2(asH2(om1), asH2(o[mt][et][1] & 0x7FFF7FFFu)));
            }
            const bool hiO0 = ((om0 & 0x7FFFu) > 0x7000u) | ((om0 >> 16) > 0x7000u);
            const bool hiO1 = ((om1 & 0x7FFFu) > 0x7000u) | ((om1 >> 16) > 0x7000u);
            if (__any_sync(0xFFFFFFFFu, hiO0 || hiO1)) {
              uint32_t f0 = hiO0 ? 1u : 0u, f1 = hiO1 ? 1u : 0u;
              f0 |= __shfl_xor_sync(0xFFFFFFFFu, f0, 1); f0 |= __shfl_xor_sync(0xFFFFFFFFu, f0, 2);
              f1 |= __shfl_xor_sync(0xFFFFFFFFu, f1, 1); f1 |= __shfl_xor_sync(0xFFFFFFFFu, f1, 2);
              if (f0) {
                mx[mt][0] += 2.f; lsum0[mt] *= 0.25f;
                const __half2 q = __float2half2_rn(0.25f);
#pragma unroll
                for (int et = 0; et < 6; ++et) o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), q));
              }
              if (f1) {
                mx[mt][1] += 2.f; lsum2[mt] *= 0.25f;
                const __half2 q = __float2half2_rn(0.25f);
#pragma unroll
                for (int et = 0; et < 6; ++et) o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), q));
              }
            }
          }
        }
      }
    }
  }

  __syncthreads();
  if (!warpLive) return;
  uint8_t* Os = smem + (size_t)warp * (16 * 96);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum0[mt]), lu1 = __float_as_uint(lsum2[mt]);
    if (i0 < n) bad |= ((lu0 & 0x7F800000u) == 0x7F800000u) | ((lu0 & 0x7FFFFFFFu) == 0u);
    if (i1 < n) bad |= ((lu1 & 0x7F800000u) == 0x7F800000u) | ((lu1 & 0x7FFFFFFFu) == 0u);
    const float inv0 = (OUT8 ? 2.f : 1.f) / lsum0[mt], inv1 = (OUT8 ? 2.f : 1.f) / lsum2[mt];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      float o0, o1, o2, o3;
      if constexpr (A16) {
        const uint32_t u0 = o[mt][et][0], u1 = o[mt][et][1];
        if (i0 < n) bad |= ((u0 & 0x7C00u) == 0x7C00u) | ((u0 & 0x7C000000u) == 0x7C000000u);
        if (i1 < n) bad |= ((u1 & 0x7C00u) == 0x7C00u) | ((u1 & 0x7C000000u) == 0x7C000000u);
        const float2 f0 = __half22float2(asH2(u0)), f1 = __half22float2(asH2(u1));
        o0 = f0.x; o1 = f0.y; o2 = f1.x; o3 = f1.y;
      } else {
        o0 = o[mt][et][0]; o1 = o[mt][et][1]; o2 = o[mt][et][2]; o3 = o[mt][et][3];
        if (i0 < n && (!isfinite(o0) || !isfinite(o1))) bad = 1u;
        if (i1 < n && (!isfinite(o2) || !isfinite(o3))) bad = 1u;
      }
      const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * W4 + 3 * Wd + e) : half2{};
      const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * W4 + 3 * Wd + e) : half2{};
      const float2 a = __half22float2(ga), b2 = __half22float2(gb);
      const half2 h0 = __floats2half2_rn(o0 * inv0 * sigm(a.x), o1 * inv0 * sigm(a.y));
      const half2 h1 = __floats2half2_rn(o2 * inv1 * sigm(b2.x), o3 * inv1 * sigm(b2.y));
      const uint32_t hu0 = asU32(h0), hu1 = asU32(h1);
      if constexpr (OUT8) {
        // OUT8 saturates finite |2*o/lsum| > 448 (incl. FP16 +-Inf) to +-448 like stock flashGrid2R;
        // still trap any NaN introduced by gate ga/gb (o/lsum Inf/NaN already caught above).
        if (i0 < n) bad |= ((hu0 & 0x7FFFu) > 0x7C00u) | (((hu0 >> 16) & 0x7FFFu) > 0x7C00u);
        if (i1 < n) bad |= ((hu1 & 0x7FFFu) > 0x7C00u) | (((hu1 >> 16) & 0x7FFFu) > 0x7C00u);
      } else {
        // OUT16 (half): KITE #8087201237 post-cast exponent mask catches both rounding-to-Inf ties & gate NaN.
        if (i0 < n) bad |= ((hu0 & 0x7C00u) == 0x7C00u) | ((hu0 & 0x7C000000u) == 0x7C000000u);
        if (i1 < n) bad |= ((hu1 & 0x7C00u) == 0x7C00u) | ((hu1 & 0x7C000000u) == 0x7C000000u);
      }
      *reinterpret_cast<half2*>(Os + kv48ByteOff(g, et) + tig * 4) = h0;
      *reinterpret_cast<half2*>(Os + kv48ByteOff(g + 8, et) + tig * 4) = h1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 6; u += 32) {
      const int r = u / 6, c8 = u - r * 6, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      OT* to = out + (rl * (size_t)n + (size_t)i) * Wd + (size_t)h * D + c8 * 8;
      const uint4 y = *reinterpret_cast<const uint4*>(Os + kv48ByteOff(r, c8));
      if constexpr (OUT8) *reinterpret_cast<uint2*>(to) = e4m3Pack8(y);
      else *reinterpret_cast<uint4*>(to) = y;
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads;
  (void)scale; (void)qBias; (void)rowsTotal; (void)pvOvf;
#endif
}

bool ready(int cc) {
  auto okArch = [&](const cudaFuncAttributes& x) {
    return cc == 89 ? (LF_FG2R48_L2_SM89 && x.ptxVersion == 89) : (x.ptxVersion >= 120);
  };
  cudaFuncAttributes a{}, b{}, c{}, d{};
  if (cudaFuncGetAttributes(&a, fg2r48K<uint8_t, false>) != cudaSuccess || !okArch(a) ||
      cudaFuncGetAttributes(&b, fg2r48K<uint8_t, true>) != cudaSuccess || !okArch(b) ||
      cudaFuncGetAttributes(&c, fg2r48K<half, false>) != cudaSuccess || !okArch(c) ||
      cudaFuncGetAttributes(&d, fg2r48K<half, true>) != cudaSuccess || !okArch(d)) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fg2r48K<uint8_t, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r48K<uint8_t, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r48K<half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(fg2r48K<half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

template <class OT>
static void launchImpl(bool useA16, const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       unsigned* pvOvf, cudaStream_t stream) {
  if (n <= 0 || heads <= 0 || rows == 0) return;
  const size_t Wd = (size_t)heads * D;
  const size_t rowStride = (size_t)n * 4 * Wd;
  const size_t outRowStride = (size_t)n * Wd;
  const size_t per = std::max<size_t>(1, (size_t)(65535 / heads));
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(r * (size_t)heads));
    if (useA16)
      fg2r48K<OT, true><<<grid, 32 * WARPS, SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride,
          n, heads, scale, qBias, r, pvOvf);
    else
      fg2r48K<OT, false><<<grid, 32 * WARPS, SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride,
          n, heads, scale, qBias, r, pvOvf);
  }
}

void launchOut8(bool useA16, const half* qkvg, const half* bias, int biasStride, uint8_t* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream) {
  launchImpl<uint8_t>(useA16, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, pvOvf, stream);
}

void launchHalf(bool useA16, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                unsigned* pvOvf, cudaStream_t stream) {
  launchImpl<half>(useA16, qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, pvOvf, stream);
}
}  // namespace fg2r48l2
#endif
