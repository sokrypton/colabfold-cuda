// ef2trans12_bm128_tu.cu - Separate TU for Blackwell (sm_120a / sm_121a)
// BM=128 single-pass zero-scratch C=256 SwiGLU pair transition for cf-ef2.
//
// Design:
//   - BM=128, 8 warps (4x2, MT=2 -> 32 rows/warp), 1 CTA/SM, 253 regs, 0 B stack / 0 B spills.
//   - 3-stage 16 KiB TMA weight ring (2x 128x64 SWIZZLE_64B per stage: 2 stages W1 + 1 stage W2 = 3 syncs/chunk).
//   - 90,672 B SMEM (3*16384 W + 32768 sX + 8192 sH + 48 mbarriers + 512 align <= 99 KiB opt-in).
//   - Unity-scale kind::mxf8f6f4 (0x7F7F7F7Fu): full 1.0x FP8->FP32 rate on all sm_120a/sm_121a cards.
//   - FAST_MODE=false: replaces tf8::transitionUpF8K + cuBLASLt fp8GemmTN (no ftr.g8 scratch; 0-BYTE where cuBLASLt matches K-reduction order, FP8/BF16 rounding at larger P).
//   - FAST_MODE=true : 0-BYTE exact to ESMFold2-Fast's ef2tr12::ef2Trans1PE8_64_8WK (with identical *ovf traps).
#include "ef2trans12_bm128.h"
#if !(defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120) && LF_EF2_TRANS12_BM128
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#if LF_EF2_TRANS12_BM128_TEST_ENV
#include <cstdlib>
#endif
#include <cstring>
#include <mutex>

namespace ef2tr12bm128 {
namespace {

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

constexpr int C = C_WIDTH;
constexpr int NW = 8, MT = 2, RM = 16 * MT;
constexpr int KC = 4, NST = 3, W_STG = 128 * 128, TILES_PER_CH = 3;
constexpr size_t OFF_W   = 0;
constexpr size_t OFF_SX  = (size_t)NST * W_STG;                   // 49,152
constexpr size_t OFF_SH  = OFF_SX + (size_t)KC * BM * 64;         // 81,920
constexpr size_t OFF_BAR = (OFF_SH + (size_t)BM * 64 + 15u) & ~size_t(15);  // 90,112
static_assert(OFF_BAR + (size_t)2 * NST * 8 + 512 == SMEM, "SMEM layout mismatch");
static_assert(OFF_W == 0 && RM == 32 && TILES_PER_CH == 3 && W_STG == 2 * 8192, "tile geometry");
static_assert(SMEM <= 101376, "BM=128 single-pass SMEM exceeds sm_120 99 KiB opt-in limit");

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define LF_EF2_TR12BM128_DEV 1
#else
#define LF_EF2_TR12BM128_DEV 0
#endif

__global__ void __launch_bounds__(32) ef2Tr12Bm128ProbeK(int* out) {
#if LF_EF2_TR12BM128_DEV
  __shared__ int s[512];
  s[threadIdx.x & 511] = (int)threadIdx.x;
  __syncthreads();
  if (out) *out = s[threadIdx.x & 511];
#else
  (void)out;
#endif
}

#if LF_EF2_TR12BM128_DEV
__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mx8Unit(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t unit) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
}
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ float siluT(float x) {
  return x * sigmH(x);
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  const __nv_fp8x2_e4m3 v(make_float2(a, b));
  return (uint32_t)v.__x;
}
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ uint32_t f8x4ViaHalf(float a, float b, float c, float d) {
  const half2 h0 = __floats2half2_rn(a, b), h1 = __floats2half2_rn(c, d);
  const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
  const __nv_fp8x2_e4m3 lo(f0), hi(f1);
  return (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
}
#endif

template <bool FAST_MODE>
__global__ void __launch_bounds__(NW * 32, 1)
ef2Trans1PBm128K(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
                 float invS1, float invS2,
                 B16* pair, const float* lnScale, const float* lnOffset,
                 size_t rows, int I, unsigned* ovf) {
#if LF_EF2_TR12BM128_DEV
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t sW_u = sbase + (uint32_t)OFF_W;
  const uint32_t sX_u = sbase + (uint32_t)OFF_SX;
  const uint32_t sH_u = sbase + (uint32_t)OFF_SH;
  const uint32_t bars = sbase + (uint32_t)OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int nch = I / 64, totalTiles = nch * TILES_PER_CH;
  const uint32_t unit = 0x7F7F7F7Fu;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTile = [&](int tileIdx, int s) {
    const int j = tileIdx / TILES_PER_CH, sub = tileIdx - j * TILES_PER_CH;
    const uint32_t d = sW_u + (uint32_t)(s * W_STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    if (sub == 0) {
      tma2(d,        &tmW1, fb, 0,   j * 128);
      tma2(d + 8192, &tmW1, fb, 64,  j * 128);
    } else if (sub == 1) {
      tma2(d,        &tmW1, fb, 128, j * 128);
      tma2(d + 8192, &tmW1, fb, 192, j * 128);
    } else {
      tma2(d,        &tmW2, fb, j * 64, 0);
      tma2(d + 8192, &tmW2, fb, j * 64, 128);
    }
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if (s < totalTiles) issueTile(s, s);
    }
  }

  bool bad = false;
  {
    constexpr int RPW = BM / NW;  // 16 rows/warp
    const float4 scA = __ldg(reinterpret_cast<const float4*>(lnScale  + lane * 8));
    const float4 scB = __ldg(reinterpret_cast<const float4*>(lnScale  + lane * 8 + 4));
    const float4 ofA = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8));
    const float4 ofB = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8 + 4));
    const float sc[8] = { scA.x, scA.y, scA.z, scA.w, scB.x, scB.y, scB.z, scB.w };
    const float of[8] = { ofA.x, ofA.y, ofA.z, ofA.w, ofB.x, ofB.y, ofB.z, ofB.w };
    const int kc = lane >> 3, sub8 = lane & 7, ch16 = sub8 >> 1;
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v[8], sum = 0.f;
      bool nfIn = false;
      if (liveRow) {
        const uint4 u = reinterpret_cast<const uint4*>(pair + gr * (size_t)C)[lane];
        const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const B162*>(&w[i]));
          v[2 * i] = f.x; v[2 * i + 1] = f.y;
          if constexpr (FAST_MODE) {
            nfIn |= !(isfinite(f.x) && isfinite(f.y));
            sum += f.x + f.y;
          }
        }
        if constexpr (!FAST_MODE) {
#pragma unroll
          for (int k = 0; k < 8; ++k) sum += v[k];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.f;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = FAST_MODE ? (sum * (1.f / 256.f)) : (sum / 256.f);
      float qd = 0.f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float d = v[i] - mean;
          qd = FAST_MODE ? fmaf(d, d, qd) : (qd + d * d);
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const bool badStat = FAST_MODE && liveRow && (nfIn || !isfinite(mean) || !isfinite(qd));
      const float inv = FAST_MODE ? rsqrtf(qd * (1.f / 256.f) + 1e-5f) : rsqrtf(qd / 256.f + 1e-5f);
      float y[8];
      bool nfY = badStat;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          y[i] = FAST_MODE ? fmaf((v[i] - mean) * inv, sc[i], of[i]) : ((v[i] - mean) * inv * sc[i] + of[i]);
          if constexpr (FAST_MODE) nfY |= !isfinite(y[i]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = 0.f;
      }
      if constexpr (FAST_MODE) {
        if (__any_sync(~0u, nfY)) {
          if (lane == 0 && ovf) atomicExch(ovf, 1u);
        }
      }
      const uint32_t qlo = liveRow ? (FAST_MODE ? e4x4(y[0], y[1], y[2], y[3]) : f8x4ViaHalf(y[0], y[1], y[2], y[3])) : 0u;
      const uint32_t qhi = liveRow ? (FAST_MODE ? e4x4(y[4], y[5], y[6], y[7]) : f8x4ViaHalf(y[4], y[5], y[6], y[7])) : 0u;
      const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
      *reinterpret_cast<uint2*>(sg + OFF_SX + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);
    }
  }
  __syncthreads();

  float acc[MT][16][4] = {};
  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * RM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  const int colOff0 = ((t & 1) << 3) | ((t & 2) << 1);
  int tileIdx = 0;
  auto stepWaitPrefetch = [&](int& sOut, uint32_t& phOut) {
    if (tid == 0 && tileIdx >= 1 && tileIdx - 1 + NST < totalTiles) {
      const int ps = (tileIdx - 1) % NST;
      mb_wait(bars + 8 * (NST + ps), (uint32_t)(((tileIdx - 1) / NST) & 1));
      issueTile(tileIdx - 1 + NST, ps);
    }
    __syncwarp();
    sOut = tileIdx % NST;
    phOut = (uint32_t)((tileIdx / NST) & 1);
    mb_wait(bars + 8 * sOut, phOut);
  };
  auto stepRelease = [&](int s) {
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (NST + s));
    ++tileIdx;
  };
  auto pairBar = [&]() {
    if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
    else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
    else if (wm == 2) asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
    else              asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
  };

  for (int j = 0; j < nch; ++j) {
    float ha[MT][4][4] = {}, hb[MT][4][4] = {};
    for (int big = 0; big < 2; ++big) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wBase = sW_u + (uint32_t)(s * W_STG);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kc = big * 2 + sub;
        const uint32_t wT = wBase + (uint32_t)(sub * 8192);
        const uint32_t xT = sX_u + (uint32_t)(kc * BM * 64);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t aReg[MT][4], b0[4], b1[4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[mt], xT + offA(mt, kk));
          ldsm4(b0, wT + offB(wn * 64 + 0,  kk));
          ldsm4(b1, wT + offB(wn * 64 + 16, kk));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mx8Unit(ha[mt][0], aReg[mt], b0[0], b0[1], unit);
            mx8Unit(ha[mt][1], aReg[mt], b0[2], b0[3], unit);
            mx8Unit(ha[mt][2], aReg[mt], b1[0], b1[1], unit);
            mx8Unit(ha[mt][3], aReg[mt], b1[2], b1[3], unit);
          }
          ldsm4(b0, wT + offB(wn * 64 + 32, kk));
          ldsm4(b1, wT + offB(wn * 64 + 48, kk));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mx8Unit(hb[mt][0], aReg[mt], b0[0], b0[1], unit);
            mx8Unit(hb[mt][1], aReg[mt], b0[2], b0[3], unit);
            mx8Unit(hb[mt][2], aReg[mt], b1[0], b1[1], unit);
            mx8Unit(hb[mt][3], aReg[mt], b1[2], b1[3], unit);
          }
        }
      }
      stepRelease(s);
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int rl0 = wm * RM + mt * 16 + g, rl1 = rl0 + 8;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        auto gate = [&](int e) {
          const float va = ha[mt][k][e] * invS1, vb = hb[mt][k][e] * invS1;
          return FAST_MODE ? (siluT(va) * vb) : (va * sigmH(va) * vb);
        };
        const float v0 = gate(0), v1 = gate(1), v2 = gate(2), v3 = gate(3);
        ha[mt][k][0] = v0; ha[mt][k][1] = v1; ha[mt][k][2] = v2; ha[mt][k][3] = v3;
        if constexpr (FAST_MODE) {
          nfLo |= !(isfinite(v0) && isfinite(v1));
          nfHi |= !(isfinite(v2) && isfinite(v3));
        }
      }
      if constexpr (FAST_MODE) {
        if (__any_sync(~0u, ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi))) {
          if (lane == 0 && ovf) atomicExch(ovf, 1u);
        }
      }
      auto storeHRow = [&](int rl, int sub) {
        const uint32_t q0 = e4x2(ha[mt][0][sub], ha[mt][0][sub + 1]);
        const uint32_t q1 = e4x2(ha[mt][1][sub], ha[mt][1][sub + 1]);
        const uint32_t q2 = e4x2(ha[mt][2][sub], ha[mt][2][sub + 1]);
        const uint32_t q3 = e4x2(ha[mt][3][sub], ha[mt][3][sub + 1]);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sg + OFF_SH + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sg + OFF_SH + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, 0);
      storeHRow(rl1, 2);
    }
    pairBar();
    uint32_t hReg[MT][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      ldsm4(hReg[mt][0], sH_u + offA(mt, 0));
      ldsm4(hReg[mt][1], sH_u + offA(mt, 1));
    }
    pairBar();

    {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wBase = sW_u + (uint32_t)(s * W_STG);
#pragma unroll
      for (int wt = 0; wt < 2; ++wt) {
        const uint32_t wT = wBase + (uint32_t)(wt * 8192);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int nt0 = wt * 8 + 2 * p;
          uint32_t b0[4], b1[4];
          ldsm4(b0, wT + offB(wn * 64 + p * 16, 0));
          ldsm4(b1, wT + offB(wn * 64 + p * 16, 1));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mx8Unit(acc[mt][nt0],     hReg[mt][0], b0[0], b0[1], unit);
            mx8Unit(acc[mt][nt0 + 1], hReg[mt][0], b0[2], b0[3], unit);
            mx8Unit(acc[mt][nt0],     hReg[mt][1], b1[0], b1[1], unit);
            mx8Unit(acc[mt][nt0 + 1], hReg[mt][1], b1[2], b1[3], unit);
          }
        }
      }
      stepRelease(s);
    }
  }
  __syncthreads();

  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int wt = 0; wt < 2; ++wt) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int ntBase = wt * 8 + q * 4, colBase = wt * 128 + wn * 64 + q * 32;
#pragma unroll
        for (int e8 = 0; e8 < 4; ++e8) {
          const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
          if constexpr (FAST_MODE) {
            *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[mt][ntBase + e8][0] * invS2, acc[mt][ntBase + e8][1] * invS2);
            *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[mt][ntBase + e8][2] * invS2, acc[mt][ntBase + e8][3] * invS2);
          } else {
            *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[mt][ntBase + e8][0], acc[mt][ntBase + e8][1]);
            *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[mt][ntBase + e8][2], acc[mt][ntBase + e8][3]);
          }
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4, clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
          const size_t row = row0 + (size_t)(wm * RM + mt * 16 + rl);
          if (row < rows) {
            const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
            uint2* dp = reinterpret_cast<uint2*>(pair + row * (size_t)C + colBase + cl);
            const uint2 cur = *dp;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.y));
            float v0, v1, v2, v3;
            if constexpr (FAST_MODE) {
              v0 = f0.x + a4.x; v1 = f0.y + a4.y; v2 = f1.x + a4.z; v3 = f1.y + a4.w;
              bad |= !(isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3));
            } else {
              // Non-FMA mul+add matches cuBLASLt sm89_xmma BF16 epilogue to 0 ULP.
              v0 = __fadd_rn(__fmul_rn(invS2, a4.x), f0.x);
              v1 = __fadd_rn(__fmul_rn(invS2, a4.y), f0.y);
              v2 = __fadd_rn(__fmul_rn(invS2, a4.z), f1.x);
              v3 = __fadd_rn(__fmul_rn(invS2, a4.w), f1.y);
            }
            const B162 o0 = __floats2bfloat162_rn(v0, v1), o1 = __floats2bfloat162_rn(v2, v3);
            uint2 out2;
            memcpy(&out2.x, &o0, 4);
            memcpy(&out2.y, &o1, 4);
            *dp = out2;
            if constexpr (FAST_MODE) {
              bad |= (((((out2.x & 0x7f807f80u) + 0x00800080u) | ((out2.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u) != 0);
            }
          }
        }
        __syncwarp();
      }
    }
  }
  if constexpr (FAST_MODE) {
    if (__any_sync(~0u, bad)) {
      if (lane == 0 && ovf) atomicExch(ovf, 1u);
    }
  }
#else
  (void)tmW1; (void)tmW2; (void)invS1; (void)invS2;
  (void)pair; (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
#endif
}

using TmaEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* sym = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    const cudaError_t err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st);
    if (err == cudaSuccess && st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    if (err != cudaSuccess && cudaPeekAtLastError() == err) (void)cudaGetLastError();
#endif
    return nullptr;
  }();
  return fn;
}

bool envEnabled() {
#if LF_EF2_TRANS12_BM128_TEST_ENV
  static const bool on = [] {
    const char* v = std::getenv("LF_EF2_TRANS12_BM128");
    return !v || std::strcmp(v, "1") == 0;
  }();
  return on;
#else
  return true;
#endif
}

bool rangesOverlap(const void* a, size_t aBytes, const void* b, size_t bBytes) {
  if (!a || !b || aBytes == 0 || bBytes == 0) return false;
  const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
  const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
  if (aBytes > UINTPTR_MAX - ua || bBytes > UINTPTR_MAX - ub) return true;
  return ua < ub + bBytes && ub < ua + aBytes;
}

bool probeOk(cudaError_t err) {
  if (err == cudaSuccess) return true;
  if ((err == cudaErrorInvalidDeviceFunction || err == cudaErrorNoKernelImageForDevice ||
       err == cudaErrorInvalidValue || err == cudaErrorNotSupported) &&
      cudaPeekAtLastError() == err) {
    (void)cudaGetLastError();
  }
  return false;
}

bool outsideCapture(cudaStream_t stream) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone;
}

static std::atomic<int> sInit[64]{};
static std::mutex sMu;

bool initDevice(cudaStream_t stream) {
  if (!envEnabled()) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  int st = sInit[dev].load(std::memory_order_acquire);
  if (st != 0) return st > 0;
  if (!outsideCapture(stream)) return false;
  std::lock_guard<std::mutex> lock(sMu);
  st = sInit[dev].load(std::memory_order_acquire);
  if (st != 0) return st > 0;

  int ok = -1;
  int maj = 0, min = 0, sms = 0, optin = 0;
  if (probeOk(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev)) &&
      probeOk(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev)) &&
      probeOk(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)) &&
      probeOk(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) &&
      maj == 12 && (min == 0 || min == 1) &&
      sms >= LF_EF2_TRANS12_BM128_MIN_SMS &&
      optin >= (int)SMEM &&
      resolveTmaEncoder() != nullptr) {
    const int cc = maj * 10 + min;
    cudaFuncAttributes pa{}, ea{}, fa{};
    if (probeOk(cudaFuncGetAttributes(&pa, ef2Tr12Bm128ProbeK)) &&
        pa.maxThreadsPerBlock == 32 && pa.ptxVersion == cc && pa.binaryVersion == cc &&
        pa.sharedSizeBytes >= 2048 && pa.numRegs > 4 &&
        probeOk(cudaFuncGetAttributes(&ea, ef2Trans1PBm128K<false>)) &&
        probeOk(cudaFuncGetAttributes(&fa, ef2Trans1PBm128K<true>)) &&
        ea.ptxVersion == cc && ea.binaryVersion == cc && ea.localSizeBytes == 0 &&
        fa.ptxVersion == cc && fa.binaryVersion == cc && fa.localSizeBytes == 0 &&
        probeOk(cudaFuncSetAttribute(ef2Trans1PBm128K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)) &&
        probeOk(cudaFuncSetAttribute(ef2Trans1PBm128K<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM))) {
      ok = 1;
    }
  }
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  sInit[dev].store(ok, std::memory_order_release);
  return ok > 0;
}

bool encode2dSwizzle64(void* ptr, uint64_t width, uint64_t height, CUtensorMap& out) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn || !ptr || (((uintptr_t)ptr) & 15u) != 0 || width < 64 || (width & 15u) != 0 || height < 128) return false;
  cuuint64_t gdim[2] = { width, height };
  cuuint64_t gstr[1] = { width };
  cuuint32_t bdim[2] = { 64u, 128u };
  cuuint32_t estr[2] = { 1u, 1u };
  return fn(&out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, ptr, gdim, gstr, bdim, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

}  // namespace

bool ready(cudaStream_t stream) {
  return initDevice(stream);
}

bool encodeTmaPair(const __nv_fp8_e4m3* w1, const __nv_fp8_e4m3* w2, int I,
                   CUtensorMap& tmW1, CUtensorMap& tmW2) {
  if (!w1 || !w2 || I < 64 || (I & 63) != 0) return false;
  const uint64_t w1Rows = (uint64_t)(I / 64) * 128u;
  const size_t w1Bytes = (size_t)w1Rows * (size_t)C;
  const size_t w2Bytes = (size_t)C * (size_t)I;
  if (rangesOverlap(w1, w1Bytes, w2, w2Bytes)) return false;
  return encode2dSwizzle64(const_cast<__nv_fp8_e4m3*>(w1), (uint64_t)C, w1Rows, tmW1) &&
         encode2dSwizzle64(const_cast<__nv_fp8_e4m3*>(w2), (uint64_t)I, (uint64_t)C, tmW2);
}

bool launchExact(const CUtensorMap& tmW1, const CUtensorMap& tmW2,
                 float invS1, float invS2,
                 __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                 size_t rows, int I, cudaStream_t stream) {
  if (!initDevice(stream)) return false;
  if (!pair || !lnScale || !lnOffset || rows < (size_t)LF_EF2_TRANS12_BM128_MIN_ROWS || I < 64 || (I & 63) != 0) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15u) != 0) return false;
  if (rows > SIZE_MAX / ((size_t)C * sizeof(__nv_bfloat16))) return false;
  const size_t pairBytes = rows * (size_t)C * sizeof(__nv_bfloat16);
  const size_t lnBytes = (size_t)C * sizeof(float);
  if (rangesOverlap(pair, pairBytes, lnScale, lnBytes) ||
      rangesOverlap(pair, pairBytes, lnOffset, lnBytes)) return false;
  const size_t grid = (rows + (size_t)BM - 1u) / (size_t)BM;
  if (grid == 0 || grid > 0xFFFFFFFFull) return false;
  ef2Trans1PBm128K<false><<<(unsigned)grid, NW * 32, SMEM, stream>>>(
      tmW1, tmW2, invS1, invS2, pair, lnScale, lnOffset, rows, I, nullptr);
  return true;
}

bool launchFast(const CUtensorMap& tmW1, const CUtensorMap& tmW2,
                float invS1, float invS2,
                __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                size_t rows, int I, unsigned* ovf, cudaStream_t stream) {
  if (!initDevice(stream)) return false;
  if (!pair || !lnScale || !lnOffset || rows < (size_t)LF_EF2_TRANS12_BM128_MIN_ROWS || I < 64 || (I & 63) != 0) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset) & 15u) != 0) return false;
  if (rows > SIZE_MAX / ((size_t)C * sizeof(__nv_bfloat16))) return false;
  const size_t pairBytes = rows * (size_t)C * sizeof(__nv_bfloat16);
  const size_t lnBytes = (size_t)C * sizeof(float);
  if (rangesOverlap(pair, pairBytes, lnScale, lnBytes) ||
      rangesOverlap(pair, pairBytes, lnOffset, lnBytes) ||
      (ovf && rangesOverlap(pair, pairBytes, ovf, sizeof(unsigned)))) return false;
  const size_t grid = (rows + (size_t)BM - 1u) / (size_t)BM;
  if (grid == 0 || grid > 0xFFFFFFFFull) return false;
  ef2Trans1PBm128K<true><<<(unsigned)grid, NW * 32, SMEM, stream>>>(
      tmW1, tmW2, invS1, invS2, pair, lnScale, lnOffset, rows, I, ovf);
  return true;
}

}  // namespace ef2tr12bm128
#endif
