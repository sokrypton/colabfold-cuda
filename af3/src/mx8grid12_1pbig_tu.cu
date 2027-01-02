// mx8grid12_1pbig_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) 1-CTA/SM BN=128 single-pass wide gridIn (1PBig + 1PBigF8).
#include "mx8grid12_dev.cuh"
#if LF_MXFP8_GRID_SM12 && LF_MXFP8_GRID_1PBIG_SM12
namespace mx8g12 {
// 1-CTA/SM BN=128 single-pass zero-scratch wide gridIn for C in {320, 384, 512} (+ C=448 & heads 9..16 under 1PBIG_EXT):
//   C=320: BM=192, BN=128, 3x4=12w (384th), ST=3 -> 86,576 B SMEM, 0 B spills
//   C=384: BM=192, BN=128, 3x4=12w (384th), ST=3 -> 98,864 B SMEM, 0 B spills
//   C=448: BM=128 (4x4=16w, 82,480 B) / BM=160 (5x4=20w, 96,816 B), ST=3, 0 B spills (1PBIG_EXT)
//   C=512: BM=128, BN=128, 4x4=16w (512th), ST=3 -> 90,672 B SMEM, 0 B spills
// Reuses existing 128-row tmW; sSfX + sB (<= 8,064 B) overlay stage 2 (8,192 B) before stage 2 is issued.
// 0-ULP bit-exact to 2-pass lnQuantPairGridInK / lnQuantBiasPairGridInK + mx8GridInGemm2PK.
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
struct Vt8Pad16Div {
  uint32_t mul;
  uint32_t shr;
  int n16;
  uint32_t rows;
};
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
static inline Vt8Pad16Div makeVt8Pad16Div(int n16, uint32_t rows) {
  Vt8Pad16Div fd{0u, 0u, n16, rows};
  const uint32_t d = (uint32_t)n16;
  if (d <= 1u) return fd;
  uint32_t l = 0u;
  while ((1ull << l) < (uint64_t)d) ++l;
  const uint64_t m = ((1ull << (32u + l)) + (uint64_t)d - 1ull) / (uint64_t)d;
  fd.mul = (uint32_t)(m - (1ull << 32));
  fd.shr = l;
  return fd;
}
#endif
__device__ __forceinline__ uint32_t vt8Pad16DivU32(uint32_t u, uint32_t mul, uint32_t shr) {
  const uint32_t t = __umulhi(u, mul);
  return (t + ((u - t) >> 1)) >> (shr - 1u);
}
#endif

template <int C, bool TR, int HMAX, int BM_OVR = 0
#if LF_MOL1_F8L128_SM12
          , bool F8OUT = false
#endif
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          , bool PAD16 = false
#endif
         >
static __global__ void __launch_bounds__(((BM_OVR ? (BM_OVR / 32) : (C == 512 ? 4 : 3)) * 4) * 32, 1)
mx8GridIn1PBigK(const __grid_constant__ CUtensorMap tmW,
                const P16* __restrict__ pair, const float* __restrict__ lnScale,
                const float* __restrict__ lnOffset, const uint16_t* __restrict__ sfW,
                const float* __restrict__ gateBias, half* __restrict__ qkvgOut,
                const half* __restrict__ wbT, half* __restrict__ biasOut,
                int heads, int n, int biasStride, bool biasSwap, float biasScale,
                size_t r0, size_t prs, int N, int Wd, unsigned* __restrict__ ovf
#if LF_MOL1_F8L128_SM12
                , uint8_t* __restrict__ q8Out = nullptr, uint8_t* __restrict__ k8Out = nullptr,
                uint8_t* __restrict__ v8Out = nullptr, half* __restrict__ g16Out = nullptr, float qScale8 = 1.f
#if LF_MOL1_F8L128_VT8_SM12
                , uint8_t* __restrict__ vt8Out = nullptr, int nk = 0
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
                , Vt8Pad16Div p16d = {0u, 0u, 0, 0u}
#endif
#endif
#endif
               ) {
#if MX8G12_DEV
  constexpr int NK64 = C / 64, BM = BM_OVR ? BM_OVR : ((C == 512) ? 128 : 192), BN = 128;
  constexpr int WM_W = BM_OVR ? (BM_OVR / 32) : ((C == 512) ? 4 : 3), WN_W = 4, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8, ST = 3;
#if LF_MXFP8_GRID_BIAS_SM12
  constexpr int H1 = HMAX <= 8 ? HMAX : 8;
#endif
  constexpr uint32_t X_BYTES = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t B_BYTES = (uint32_t)(BN * 64);
  static_assert(WN == 32 && NT == 4, "WN=32 register-shuffle epilogue");
  static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(((NK64 * BM * 2) & 15u) == 0, "sB 16B alignment for vectorized bias store");
  static_assert(B_BYTES >= (uint32_t)(NK64 * BM * 2 + HMAX * BM * 2), "sSfX + sB fit in stage ST-1");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES;
  uint8_t* sTmp = sWraw + (size_t)(ST - 1) * B_BYTES;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sTmp);
  const uint32_t bars = sXbase + X_BYTES;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const size_t qBase = (size_t)blockIdx.x * BM;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
#ifndef LF_WIDE_F8L128_SM12
#define LF_WIDE_F8L128_SM12 0
#endif
  constexpr bool USE_PAD16 = PAD16 && F8OUT && (C == 320 || (C == 448 && BM == 128) || ((LF_WIDE_F8L128_SM12 & 1) && C == 256) || ((LF_WIDE_F8L128_SM12 & 4) && C == 512));
  constexpr size_t OFF_P16 = (size_t)ST * B_BYTES + (size_t)X_BYTES + (size_t)(2 * ST) * 8u;
  constexpr size_t OFF_SV_CHK = ((OFF_P16 + 511u) & ~(size_t)511u);
  static_assert(!USE_PAD16 || (((OFF_P16 & 15u) == 0u) && (OFF_P16 + 16u <= OFF_SV_CHK)), "sP16 fits in post-bars gap");
  uint4* sP16 = reinterpret_cast<uint4*>(sWraw + OFF_P16);
  auto loadP16 = [&]() -> uint4 { return *reinterpret_cast<const uint4*>(sP16); };
  auto mapLocalP = [&](uint4 p16, int rLoc, size_t& realIdx, unsigned& rlOut, unsigned& jOut) -> bool {
    if ((uint32_t)rLoc >= p16.w) return false;
    const bool in0 = ((uint32_t)rLoc < p16.z);
    rlOut = in0 ? p16.x : (p16.x + 1u);
    jOut  = in0 ? (p16.y + (uint32_t)rLoc) : ((uint32_t)rLoc - p16.z);
    if (jOut >= (uint32_t)n) return false;
    realIdx = (size_t)rlOut * (size_t)n + (size_t)jOut;
    return true;
  };
  auto mapLiveP = [&](uint4 p16, int rLoc) -> bool {
    if ((uint32_t)rLoc >= p16.w) return false;
    const uint32_t jOut = ((uint32_t)rLoc < p16.z) ? (p16.y + (uint32_t)rLoc) : ((uint32_t)rLoc - p16.z);
    return jOut < (uint32_t)n;
  };
  (void)sP16; (void)loadP16; (void)mapLocalP; (void)mapLiveP;
#endif
  const int nt128 = (N + 127) >> 7;
  const int gSteps = nt128 * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if constexpr (USE_PAD16) {
      const uint32_t n16u = (uint32_t)p16d.n16;
      const size_t vPrs = (size_t)p16d.rows * (size_t)n16u;
      const uint32_t vRl0 = vt8Pad16DivU32((uint32_t)qBase, p16d.mul, p16d.shr);
      const uint32_t vPos0 = (uint32_t)qBase - vRl0 * n16u;
      const uint32_t vSplit = n16u - vPos0;  // uncapped (KITE #8245568490)
      const uint32_t vRem = (vPrs > qBase) ? (uint32_t)((vPrs - qBase < (size_t)BM) ? (vPrs - qBase) : (size_t)BM) : 0u;
      *sP16 = make_uint4(vRl0, vPos0, vSplit, vRem);
    }
#endif
  }
  __syncthreads();

  auto issueW = [&](int s, int tB, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES);
    tma2(st, &tmW, fb, kb * 64, tB * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) if (s < gSteps) issueW(s, 0, s);
  }

  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }

#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
  const uint4 p16_ph1 = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u);
  (void)p16_ph1;
#endif
  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    size_t idx = qBase + (size_t)r;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    unsigned rlP = 0u, jP = 0u;
    bool okP1;
    if constexpr (USE_PAD16) okP1 = mapLocalP(p16_ph1, r, idx, rlP, jP);
    else okP1 = (idx < prs);
    if (okP1) {
      size_t srcRow;
      if constexpr (USE_PAD16) {
        srcRow = TR ? ((size_t)jP * (size_t)n + (r0 + (size_t)rlP)) : (r0 * (size_t)n + idx);
      } else if constexpr (!TR) {
        srcRow = r0 * (size_t)n + idx;
      } else {
        const unsigned u = (unsigned)idx, nu = (unsigned)n, rl = u / nu, j = u - rl * nu;
        srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
      }
#else
    if (idx < prs) {
      size_t srcRow;
      if constexpr (!TR) {
        srcRow = r0 * (size_t)n + idx;
      } else {
        const unsigned u = (unsigned)idx, nu = (unsigned)n, rl = u / nu, j = u - rl * nu;
        srcRow = (size_t)j * (size_t)n + (r0 + (size_t)rl);
      }
#endif
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(pair + srcRow * (size_t)C);
      float v0[NK64], v1[NK64], sum = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
        const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
        badProl |= !(isfinite(f.x) && isfinite(f.y));
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float var = 0.f;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
        v0[kb] = d0; v1[kb] = d1;
        var = fmaf(d0, d0, var);
        var = fmaf(d1, d1, var);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      badProl |= !(isfinite(mean) && isfinite(var));
      const float inv = (var == 0.f && isfinite(mean)) ? rsqrtf(1e-5f) : rsqrtf(var * (1.f / (float)C) + 1e-5f);

#if LF_MXFP8_GRID_BIAS_SM12
      float bAcc[H1 > 0 ? H1 : 1];
      (void)bAcc;
      if constexpr (H1 > 0) {
#pragma unroll
        for (int h = 0; h < H1; ++h) bAcc[h] = 0.f;
      }
#endif

      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
        const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
        badProl |= !(isfinite(y0) && isfinite(y1));
#if LF_MXFP8_GRID_BIAS_SM12
        if constexpr (H1 > 0) {
          const int c = kb * 64 + lane * 2;
#pragma unroll
          for (int h = 0; h < H1; ++h) {
            const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + h * C + c));
            const float2 wf = __half22float2(wh);
            bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
          }
        }
#endif
        float m = fmaxf(fabsf(y0), fabsf(y1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
        const uint32_t code = ue8m0Of(m);
        const float invS = ue8m0Inv(code);
        const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
        const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
        if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
        const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
        if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
      }
#if LF_MXFP8_GRID_BIAS_SM12
      if constexpr (H1 > 0) {
        half* sB = reinterpret_cast<half*>(sTmp + NK64 * BM * 2);
        const float myB = reduceBiasHeads<H1>(bAcc, lane);
        const int hLim = heads < H1 ? heads : H1;
        if (lane < hLim) {
          const float sb = biasScale * myB;
          const half hb = __float2half(sb);
          badProl |= !isfinite(__half2float(hb));
          sB[lane * BM + r] = hb;
        }
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
        if constexpr (HMAX > 8) {
          constexpr int H2 = HMAX - 8;
#pragma unroll
          for (int h = 0; h < H2; ++h) bAcc[h] = 0.f;
#pragma unroll
          for (int kb = 0; kb < NK64; ++kb) {
            const int c = kb * 64 + lane * 2;
            const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
            const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
#pragma unroll
            for (int h = 0; h < H2; ++h) {
              if constexpr (BM_OVR == 160) {
                if (8 + h < heads) {
                  const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + (8 + h) * C + c));
                  const float2 wf = __half22float2(wh);
                  bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
                }
              } else {
                const __half2 wh = __ldg(reinterpret_cast<const __half2*>(wbT + (8 + h) * C + c));
                const float2 wf = __half22float2(wh);
                bAcc[h] = fmaf(y0, wf.x, fmaf(y1, wf.y, bAcc[h]));
              }
            }
          }
          const float myB2 = reduceBiasHeads<H2>(bAcc, lane);
          if (lane < H2 && 8 + lane < heads) {
            const float sb = biasScale * myB2;
            const half hb = __float2half(sb);
            badProl |= !isfinite(__half2float(hb));
            sB[(8 + lane) * BM + r] = hb;
          }
        }
#endif
      }
#endif
    } else {
      const int swRow = (r >> 1) & 3;
      const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
      const int swCol = ((ch16 ^ swRow) << 4) + in16;
      if ((lane & 1) == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb)
          *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = 0u;
      }
      if (lane == 0) {
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) sSfX[kb * BM + r] = 0x7F7Fu;
      }
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

#if LF_MXFP8_GRID_BIAS_SM12
  if constexpr (HMAX > 0) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    const uint4 p16_b = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u);
    (void)p16_b;
#endif
    const half* sB = reinterpret_cast<const half*>(sTmp + NK64 * BM * 2);
    const unsigned nu = (unsigned)n;
    if (biasSwap == TR) {
      for (int p = tid; p < heads * (BM / 8); p += NW * 32) {
        const int h = p / (BM / 8), grp8 = p - h * (BM / 8);
        const int rStart = grp8 * 8;
        const size_t vIdx0 = qBase + (size_t)rStart; (void)vIdx0;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
        size_t idx0 = vIdx0; unsigned rl0 = 0u, j0 = 0u;
        bool fast16B;
        if constexpr (USE_PAD16) {
          if (!mapLocalP(p16_b, rStart, idx0, rl0, j0)) continue;
          fast16B = ((uint32_t)rStart + 8u <= p16_b.w) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
        } else {
          if (idx0 >= prs) continue;
          const unsigned u0 = (unsigned)idx0; rl0 = u0 / nu; j0 = u0 - rl0 * nu;
          fast16B = (idx0 + 8 <= prs) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
        }
#else
        const size_t idx0 = vIdx0;
        if (idx0 >= prs) continue;
        const unsigned u0 = (unsigned)idx0, rl0 = u0 / nu, j0 = u0 - rl0 * nu;
        const bool fast16B = (idx0 + 8 <= prs) && (j0 + 8u <= nu) && ((j0 & 7u) == 0u);
#endif
        if (fast16B) {
          half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rl0) * (size_t)biasStride + j0;
          *reinterpret_cast<uint4*>(dstB) = *reinterpret_cast<const uint4*>(sB + h * BM + rStart);
          if (biasStride > n && j0 + 8u == nu) {
            for (int pk = n; pk < biasStride; ++pk) dstB[pk - j0] = __float2half(0.f);
          }
        } else {
          for (int k = 0; k < 8; ++k) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
            size_t idxk = 0; unsigned rlk = 0u, jk = 0u;
            if constexpr (USE_PAD16) {
              if (!mapLocalP(p16_b, rStart + k, idxk, rlk, jk)) continue;
            } else {
              idxk = idx0 + (size_t)k;
              if (idxk >= prs) break;
              const unsigned uk = (unsigned)idxk; rlk = uk / nu; jk = uk - rlk * nu;
            }
            (void)idxk;
#else
            const size_t idxk = idx0 + (size_t)k;
            if (idxk >= prs) break;
            const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
#endif
            half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)rlk) * (size_t)biasStride;
            dstB[jk] = sB[h * BM + rStart + k];
            if (biasStride > n && jk + 1u == nu) {
              for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
            }
          }
        }
      }
    } else {
      for (int p = tid; p < heads * BM; p += NW * 32) {
        const int h = p / BM, r = p - h * BM;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
        size_t idxk = 0; unsigned rlk = 0u, jk = 0u;
        if constexpr (USE_PAD16) {
          if (!mapLocalP(p16_b, r, idxk, rlk, jk)) continue;
        } else {
          idxk = qBase + (size_t)r;
          if (idxk >= prs) continue;
          const unsigned uk = (unsigned)idxk; rlk = uk / nu; jk = uk - rlk * nu;
        }
        (void)idxk;
#else
        const size_t idxk = qBase + (size_t)r;
        if (idxk >= prs) continue;
        const unsigned uk = (unsigned)idxk, rlk = uk / nu, jk = uk - rlk * nu;
#endif
        const unsigned piw = TR ? jk : rlk, pjw = TR ? rlk : jk;
        const unsigned biw = biasSwap ? pjw : piw, bjw = biasSwap ? piw : pjw;
        half* dstB = biasOut + ((size_t)h * (size_t)nu + (size_t)biw) * (size_t)biasStride;
        dstB[bjw] = sB[h * BM + r];
        if (biasStride > n && bjw + 1u == nu) {
          for (int pk = n; pk < biasStride; ++pk) dstB[pk] = __float2half(0.f);
        }
      }
    }
  } else {
    (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
  }
#else
  (void)wbT; (void)biasOut; (void)heads; (void)biasStride; (void)biasSwap; (void)biasScale;
#endif

#if LF_MOL1_F8L128_SM12
  constexpr bool PACK_SA = F8OUT && ((C == 320 && HMAX == 0) || ((LF_WIDE_F8L128_SM12 & 1) && C == 256));
#else
  constexpr bool PACK_SA = false;
#endif
  uint32_t sA[NK64][PACK_SA ? (MT + 1) / 2 : MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    if constexpr (PACK_SA) {
#pragma unroll
      for (int mp = 0; mp < (MT + 1) / 2; ++mp) {
        const uint32_t lo = (uint32_t)sSfX[kb * BM + rA0 + (mp * 2) * 16];
        const uint32_t hi = (mp * 2 + 1 < MT) ? (uint32_t)sSfX[kb * BM + rA0 + (mp * 2 + 1) * 16] : 0u;
        sA[kb][mp] = lo | (hi << 16);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
    }
  }
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && (ST - 1) < gSteps) issueW(ST - 1, 0, ST - 1);

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sBReg[NT];
  const int gateStart = 3 * Wd;
  bool badEpi = false;

  int curS = 0, curPh = 0, prevS = 0, prevPh = 0;
  int nextT = 0, nextK = ST;
  while (nextK >= NK64) { nextK -= NK64; ++nextT; }

  for (int tB = 0; tB < nt128; ++tB) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int gs = tB * NK64 + kb;
      if (tid == 0 && gs >= 1 && nextT < nt128) {
        mb_wait(bars + 8 * (ST + prevS), (uint32_t)prevPh);
        issueW(prevS, nextT, nextK);
        if (++nextK == NK64) { nextK = 0; ++nextT; }
      }
      const uint16_t* pB = sfW + ((size_t)tB * NK64 + kb) * 128 + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sBReg[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, (uint32_t)curPh);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_BYTES);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
          uint32_t sAmt;
          if constexpr (PACK_SA) sAmt = (mt & 1) ? (sA[kb][mt >> 1] >> 16) : (sA[kb][mt >> 1] & 0xFFFFu);
          else                   sAmt = sA[kb][mt];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sAmt, sBReg[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sAmt, sBReg[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + curS));
      prevS = curS; prevPh = curPh;
      if (++curS == ST) { curS = 0; curPh ^= 1; }
    }

    const int cBase = tB * BN + wn * WN;
    if (cBase < N) {
#if LF_MOL1_F8L128_SM12
      if constexpr (F8OUT) {
        static_assert(WN == 32, "role stays constant within a warp tile when Wd is a multiple of 32");
        int role = 0;
        int cRel = cBase;
        if (cRel >= Wd) { cRel -= Wd; ++role; }
        if (cRel >= Wd) { cRel -= Wd; ++role; }
        if (cRel >= Wd) { cRel -= Wd; ++role; }
        const int cLocal = cRel + tig * 8;
        const bool colOk = (cBase + tig * 8 < N);
#if LF_MOL1_F8L128_VT8_SM12
        bool wroteVt8 = false;
        if constexpr (C == 320 || (C == 448 && BM == 128) || ((LF_WIDE_F8L128_SM12 & 1) && C == 256) || ((LF_WIDE_F8L128_SM12 & 4) && C == 512)) {
          if (role == 2 && vt8Out != nullptr) {
            constexpr int LD_V4 = BM / 4 + 1;
            constexpr size_t OFF_SV = (((size_t)ST * B_BYTES + (size_t)X_BYTES + (size_t)(2 * ST) * 8u + 511u) & ~(size_t)511u);
            static_assert(512u + OFF_SV + 4u * 16u * (size_t)LD_V4 * 4u <=
                              ((C == 320 || C == 512) ? 99584u : (C == 256 ? 87296u : 91392u)),
                          "sV4 fits");
            uint32_t* sVw4 = reinterpret_cast<uint32_t*>(sWraw + OFF_SV) + (size_t)wn * (16u * (size_t)LD_V4);
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
            const uint4 p16_v = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u);
            (void)p16_v;
#endif
            uint32_t vp0[MT][2], vp1[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
              for (int hr = 0; hr < 2; ++hr) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
                bool liveRow;
                if constexpr (USE_PAD16) { (void)qBaseMt; liveRow = mapLiveP(p16_v, wm * WM + mt * 16 + hr * 8 + g); }
                else { const size_t qRow = qBaseMt + (size_t)(hr * 8 + g); liveRow = (qRow < prs); }
#else
                const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
                const bool liveRow = (qRow < prs);
#endif
                uint32_t hw[4];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                  const float* fv = af[mt][j];
                  const __half2 h = __floats2half2_rn(hr == 0 ? fv[0] : fv[2], hr == 0 ? fv[1] : fv[3]);
                  uint32_t u; memcpy(&u, &h, 4);
                  if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                  hw[j] = u;
                }
                turn(hw);
                uint32_t p0 = 0u, p1 = 0u;
                asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
                    : "=r"(p0) : "r"(hw[0]), "r"(hw[1]));
                asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
                    : "=r"(p1) : "r"(hw[2]), "r"(hw[3]));
                vp0[mt][hr] = p0; vp1[mt][hr] = p1;
              }
            }
            const int cBaseLocal = cRel;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
            uint32_t rl0; int pos0, ctaLen, nSeg, split;
            if constexpr (USE_PAD16) {
              rl0 = p16_v.x;
              pos0 = (int)p16_v.y;
              ctaLen = (int)p16_v.w;
              const int segLim = p16d.n16;
              nSeg = (pos0 + ctaLen <= segLim) ? 1 : 2;
              split = (nSeg == 1) ? ctaLen : (int)p16_v.z;
            } else {
              const size_t qEnd = (qBase + (size_t)BM < prs) ? (qBase + (size_t)BM) : prs;
              rl0 = (uint32_t)(qBase / (size_t)n);
              pos0 = (int)(qBase - (size_t)rl0 * (size_t)n);
              ctaLen = (int)(qEnd - qBase);
              nSeg = (pos0 + ctaLen <= n) ? 1 : 2;
              split = (nSeg == 1) ? ctaLen : (n - pos0);
            }
#else
            const size_t qEnd = (qBase + (size_t)BM < prs) ? (qBase + (size_t)BM) : prs;
            const uint32_t rl0 = (uint32_t)(qBase / (size_t)n);
            const int pos0 = (int)(qBase - (size_t)rl0 * (size_t)n);
            const int ctaLen = (int)(qEnd - qBase);
            const int nSeg = (pos0 + ctaLen <= n) ? 1 : 2;
            const int split = (nSeg == 1) ? ctaLen : (n - pos0);
#endif
            const uint32_t barId = (uint32_t)(wn + 1);
            constexpr int NTH_COL = WM_W * 32;
            const int gMod = g & 3;
            const int csTrans = tig * 4 + (((gMod & 1) << 1) | ((gMod >> 1) & 1));
            const int wtid = wm * 32 + lane;
            auto xposeStore = [&](int sub) {
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                  uint32_t x = sub ? vp1[mt][hr] : vp0[mt][hr];
                  const uint32_t p = __shfl_xor_sync(~0u, x, 4);
                  x = ((gMod & 1) == 0) ? __byte_perm(x, p, 0x5140u) : __byte_perm(p, x, 0x7362u);
                  const uint32_t q = __shfl_xor_sync(~0u, x, 8);
                  x = ((gMod & 2) == 0) ? __byte_perm(x, q, 0x5410u) : __byte_perm(q, x, 0x7632u);
                  const int r4 = (wm * WM + mt * 16 + hr * 8 + (g & 4)) >> 2;
                  if (colOk) sVw4[csTrans * LD_V4 + r4] = x;
                }
              }
            };
            auto vt8Rec = [](int ns) -> uint32_t {
              switch (ns) {
                case 1: return 65536u; case 2: return 32768u; case 3: return 21846u; case 4: return 16384u;
                case 5: return 13108u; case 6: return 10923u; case 7: return 9363u;  case 8: return 8192u;
                case 9: return 7282u;  case 10: return 6554u; case 11: return 5958u; case 12: return 5462u;
                case 13: return 5042u; case 14: return 4682u; case 15: return 4370u; default: return 0u;
              }
            };
            auto flushHalf = [&](int sub) {
              xposeStore(sub);
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barId), "n"(NTH_COL) : "memory");
              const int subOff = sub ? 4 : 0;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
              if constexpr (USE_PAD16) {
                for (int seg = 0; seg < nSeg; ++seg) {
                  const uint32_t rl = rl0 + (uint32_t)seg;
                  const int segR0 = (seg == 0) ? 0 : split;
                  const int segStart = (seg == 0) ? pos0 : 0;
                  const int segRawEnd = (seg == 0) ? (pos0 + split) : (ctaLen - split);
                  const bool atRowEnd = (segRawEnd >= n);
                  const int segEnd = (segRawEnd < n) ? segRawEnd : n;
                  if (segStart >= segEnd) continue;
                  const int pEnd = atRowEnd ? nk : segEnd;
                  const int nSlots = (pEnd - segStart) >> 4;
                  const uint32_t recNs = vt8Rec(nSlots);
                  const size_t rowBase = (size_t)rl * (size_t)Wd * (size_t)nk;
                  for (int u = wtid; u < 16 * nSlots; u += NTH_COL) {
                    const int cs = recNs ? (int)(((uint32_t)u * recNs) >> 16) : (u / nSlots);
                    const int sl = u - cs * nSlots;
                    const int ch = cBaseLocal + ((cs >> 2) * 8) + subOff + (cs & 3);
                    if (ch >= Wd) continue;
                    const int p0 = segStart + sl * 16;
                    uint8_t* dstP = vt8Out + rowBase + (size_t)ch * (size_t)nk + (size_t)p0;
                    if (p0 + 16 <= segEnd) {
                      const uint32_t* sv = sVw4 + cs * LD_V4 + ((segR0 + (p0 - segStart)) >> 2);
                      const uint32_t x0 = sv[0], x1 = sv[1], x2 = sv[2], x3 = sv[3];
                      const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                      const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                      const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                      const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                   :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                    } else {
                      const int nValid = (n > p0) ? (n - p0) : 0;
                      uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
                      if (nValid > 0) {
                        const uint32_t* sv = sVw4 + cs * LD_V4 + ((segR0 + (p0 - segStart)) >> 2);
                        x0 = sv[0];
                        if (nValid > 4)  x1 = sv[1];
                        if (nValid > 8)  x2 = sv[2];
                        if (nValid > 12) x3 = sv[3];
                        if (nValid < 4)       { x0 &= (1u << (nValid * 8)) - 1u; x1 = x2 = x3 = 0u; }
                        else if (nValid < 8)  { x1 &= (1u << ((nValid - 4) * 8)) - 1u; x2 = x3 = 0u; }
                        else if (nValid < 12) { x2 &= (1u << ((nValid - 8) * 8)) - 1u; x3 = 0u; }
                        else if (nValid < 16) { x3 &= (1u << ((nValid - 12) * 8)) - 1u; }
                      }
                      const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                      const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                      const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                      const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                   :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                    }
                  }
                }
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barId), "n"(NTH_COL) : "memory");
              } else {
              const uint8_t* sByte = reinterpret_cast<const uint8_t*>(sVw4);
              for (int seg = 0; seg < nSeg; ++seg) {
                const uint32_t rl = rl0 + (uint32_t)seg;
                const int segR0 = (seg == 0) ? 0 : split;
                const int segStart = (seg == 0) ? pos0 : 0;
                const int segEnd = (seg == 0) ? (pos0 + split) : (ctaLen - split);
                const bool atRowEnd = (segEnd == n);
                const int pStart = segStart & ~15;
                const int pEnd = atRowEnd ? nk : ((segEnd + 15) & ~15);
                const int nSlots = (pEnd - pStart) >> 4;
                const uint32_t recNs = vt8Rec(nSlots);
                const size_t rowBase = (size_t)rl * (size_t)Wd * (size_t)nk;
                const uint32_t sh = (uint32_t)((segR0 - segStart) & 3) * 8u;
                for (int u = wtid; u < 16 * nSlots; u += NTH_COL) {
                  const int cs = recNs ? (int)(((uint32_t)u * recNs) >> 16) : (u / nSlots);
                  const int sl = u - cs * nSlots;
                  const int ch = cBaseLocal + ((cs >> 2) * 8) + subOff + (cs & 3);
                  if (ch >= Wd) continue;
                  const int p0 = pStart + sl * 16;
                  uint8_t* dstP = vt8Out + rowBase + (size_t)ch * (size_t)nk + (size_t)p0;
                  const bool fastInner = (p0 >= segStart) && (p0 + 16 <= segEnd);
                  if (fastInner) {
                    const uint32_t* sv = sVw4 + cs * LD_V4 + ((segR0 + (p0 - segStart)) >> 2);
                    uint32_t x0 = sv[0], x1 = sv[1], x2 = sv[2], x3 = sv[3];
                    if (sh) {
                      const uint32_t x4 = sv[4];
                      x0 = __funnelshift_r(x0, x1, sh);
                      x1 = __funnelshift_r(x1, x2, sh);
                      x2 = __funnelshift_r(x2, x3, sh);
                      x3 = __funnelshift_r(x3, x4, sh);
                    }
                    const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                    const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                    const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                    const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                  } else {
                    const int gBase = p0 & ~31;
                    const int qBase16 = p0 & 16;
                    if (p0 >= segStart && atRowEnd) {
                      const int nValid = (n > p0) ? (n - p0) : 0;
                      uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
                      if (nValid > 0) {
                        const int byteOff = segR0 + (p0 - segStart);
                        const int wOff = byteOff >> 2;
                        const int endW = (byteOff + nValid - 1) >> 2;
                        const uint32_t* sv = sVw4 + cs * LD_V4 + wOff;
                        x0 = sv[0];
                        if (wOff + 1 <= endW) x1 = sv[1];
                        if (wOff + 2 <= endW) x2 = sv[2];
                        if (wOff + 3 <= endW) x3 = sv[3];
                        if (sh) {
                          const uint32_t x4 = (wOff + 4 <= endW) ? sv[4] : 0u;
                          x0 = __funnelshift_r(x0, x1, sh);
                          x1 = __funnelshift_r(x1, x2, sh);
                          x2 = __funnelshift_r(x2, x3, sh);
                          x3 = __funnelshift_r(x3, x4, sh);
                        }
                        if (nValid < 4) { x0 &= (1u << (nValid * 8)) - 1u; x1 = x2 = x3 = 0u; }
                        else if (nValid < 8) { x1 &= (1u << ((nValid - 4) * 8)) - 1u; x2 = x3 = 0u; }
                        else if (nValid < 12) { x2 &= (1u << ((nValid - 8) * 8)) - 1u; x3 = 0u; }
                        else if (nValid < 16) { x3 &= (1u << ((nValid - 12) * 8)) - 1u; }
                      }
                      const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                      const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                      const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                      const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                   :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                    } else {
                      const uint8_t* sr = sByte + cs * (LD_V4 * 4);
#pragma unroll
                      for (int h = 0; h < 8; ++h) {
                        const int q0 = qBase16 + h * 2;
                        const int p_ = gBase + ((q0 & 16) | ((q0 & 2) << 2) | ((q0 & 12) >> 1));
                        const bool l0 = (p_ >= segStart && p_ < segEnd);
                        const bool l1 = (p_ + 1 >= segStart && p_ + 1 < segEnd);
                        const bool z0 = (atRowEnd && p_ >= n);
                        const bool z1 = (atRowEnd && p_ + 1 >= n);
                        if ((l0 || z0) && (l1 || z1)) {
                          const uint16_t v0 = l0 ? (uint16_t)sr[segR0 + (p_ - segStart)] : 0u;
                          const uint16_t v1 = l1 ? (uint16_t)sr[segR0 + (p_ + 1 - segStart)] : 0u;
                          const uint16_t pv = (uint16_t)(v0 | (v1 << 8));
                          asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(dstP + h * 2), "h"(pv) : "memory");
                        } else {
                          if (l0) dstP[h * 2] = sr[segR0 + (p_ - segStart)];
                          else if (z0) dstP[h * 2] = 0u;
                          if (l1) dstP[h * 2 + 1] = sr[segR0 + (p_ + 1 - segStart)];
                          else if (z1) dstP[h * 2 + 1] = 0u;
                        }
                      }
                    }
                  }
                }
              }
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barId), "n"(NTH_COL) : "memory");
              }
#else
              const uint8_t* sByte = reinterpret_cast<const uint8_t*>(sVw4);
              for (int seg = 0; seg < nSeg; ++seg) {
                const uint32_t rl = rl0 + (uint32_t)seg;
                const int segR0 = (seg == 0) ? 0 : split;
                const int segStart = (seg == 0) ? pos0 : 0;
                const int segEnd = (seg == 0) ? (pos0 + split) : (ctaLen - split);
                const bool atRowEnd = (segEnd == n);
                const int pStart = segStart & ~15;
                const int pEnd = atRowEnd ? nk : ((segEnd + 15) & ~15);
                const int nSlots = (pEnd - pStart) >> 4;
                const uint32_t recNs = vt8Rec(nSlots);
                const size_t rowBase = (size_t)rl * (size_t)Wd * (size_t)nk;
                const uint32_t sh = (uint32_t)((segR0 - segStart) & 3) * 8u;
                for (int u = wtid; u < 16 * nSlots; u += NTH_COL) {
                  const int cs = recNs ? (int)(((uint32_t)u * recNs) >> 16) : (u / nSlots);
                  const int sl = u - cs * nSlots;
                  const int ch = cBaseLocal + ((cs >> 2) * 8) + subOff + (cs & 3);
                  if (ch >= Wd) continue;
                  const int p0 = pStart + sl * 16;
                  uint8_t* dstP = vt8Out + rowBase + (size_t)ch * (size_t)nk + (size_t)p0;
                  const bool fastInner = (p0 >= segStart) && (p0 + 16 <= segEnd);
                  if (fastInner) {
                    const uint32_t* sv = sVw4 + cs * LD_V4 + ((segR0 + (p0 - segStart)) >> 2);
                    uint32_t x0 = sv[0], x1 = sv[1], x2 = sv[2], x3 = sv[3];
                    if (sh) {
                      const uint32_t x4 = sv[4];
                      x0 = __funnelshift_r(x0, x1, sh);
                      x1 = __funnelshift_r(x1, x2, sh);
                      x2 = __funnelshift_r(x2, x3, sh);
                      x3 = __funnelshift_r(x3, x4, sh);
                    }
                    const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                    const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                    const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                    const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                  } else {
                    const int gBase = p0 & ~31;
                    const int qBase16 = p0 & 16;
                    if (p0 >= segStart && atRowEnd) {
                      const int nValid = (n > p0) ? (n - p0) : 0;
                      uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
                      if (nValid > 0) {
                        const int byteOff = segR0 + (p0 - segStart);
                        const int wOff = byteOff >> 2;
                        const int endW = (byteOff + nValid - 1) >> 2;
                        const uint32_t* sv = sVw4 + cs * LD_V4 + wOff;
                        x0 = sv[0];
                        if (wOff + 1 <= endW) x1 = sv[1];
                        if (wOff + 2 <= endW) x2 = sv[2];
                        if (wOff + 3 <= endW) x3 = sv[3];
                        if (sh) {
                          const uint32_t x4 = (wOff + 4 <= endW) ? sv[4] : 0u;
                          x0 = __funnelshift_r(x0, x1, sh);
                          x1 = __funnelshift_r(x1, x2, sh);
                          x2 = __funnelshift_r(x2, x3, sh);
                          x3 = __funnelshift_r(x3, x4, sh);
                        }
                        if (nValid < 4) { x0 &= (1u << (nValid * 8)) - 1u; x1 = x2 = x3 = 0u; }
                        else if (nValid < 8) { x1 &= (1u << ((nValid - 4) * 8)) - 1u; x2 = x3 = 0u; }
                        else if (nValid < 12) { x2 &= (1u << ((nValid - 8) * 8)) - 1u; x3 = 0u; }
                        else if (nValid < 16) { x3 &= (1u << ((nValid - 12) * 8)) - 1u; }
                      }
                      const uint32_t w0 = __byte_perm(x0, x2, 0x5410u);
                      const uint32_t w1 = __byte_perm(x0, x2, 0x7632u);
                      const uint32_t w2 = __byte_perm(x1, x3, 0x5410u);
                      const uint32_t w3 = __byte_perm(x1, x3, 0x7632u);
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                                   :: "l"(dstP), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
                    } else {
                      const uint8_t* sr = sByte + cs * (LD_V4 * 4);
#pragma unroll
                      for (int h = 0; h < 8; ++h) {
                        const int q0 = qBase16 + h * 2;
                        const int p_ = gBase + ((q0 & 16) | ((q0 & 2) << 2) | ((q0 & 12) >> 1));
                        const bool l0 = (p_ >= segStart && p_ < segEnd);
                        const bool l1 = (p_ + 1 >= segStart && p_ + 1 < segEnd);
                        const bool z0 = (atRowEnd && p_ >= n);
                        const bool z1 = (atRowEnd && p_ + 1 >= n);
                        if ((l0 || z0) && (l1 || z1)) {
                          const uint16_t v0 = l0 ? (uint16_t)sr[segR0 + (p_ - segStart)] : 0u;
                          const uint16_t v1 = l1 ? (uint16_t)sr[segR0 + (p_ + 1 - segStart)] : 0u;
                          const uint16_t pv = (uint16_t)(v0 | (v1 << 8));
                          asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(dstP + h * 2), "h"(pv) : "memory");
                        } else {
                          if (l0) dstP[h * 2] = sr[segR0 + (p_ - segStart)];
                          else if (z0) dstP[h * 2] = 0u;
                          if (l1) dstP[h * 2 + 1] = sr[segR0 + (p_ + 1 - segStart)];
                          else if (z1) dstP[h * 2 + 1] = 0u;
                        }
                      }
                    }
                  }
                }
              }
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barId), "n"(NTH_COL) : "memory");
#endif
            };
            flushHalf(0);
            flushHalf(1);
            (void)v8Out;
            wroteVt8 = true;
          }
        }
        if (wroteVt8) {
        } else
#endif
        if (role < 3) {
          uint8_t* dstRole = (role == 0) ? q8Out : ((role == 1) ? k8Out : v8Out);
          const float sc = (role == 0) ? qScale8 : 1.f;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          const uint4 p16_e = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u); (void)p16_e;
#endif
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
              size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
              bool liveRow;
              if constexpr (USE_PAD16) { unsigned dRl = 0u, dJ = 0u; liveRow = mapLocalP(p16_e, wm * WM + mt * 16 + hr * 8 + g, qRow, dRl, dJ); }
              else liveRow = (qRow < prs);
#else
              const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
              const bool liveRow = (qRow < prs);
#endif
              uint32_t hw[4];
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                const float* fv = af[mt][j];
                const __half2 h = __floats2half2_rn((hr == 0 ? fv[0] : fv[2]) * sc,
                                                    (hr == 0 ? fv[1] : fv[3]) * sc);
                uint32_t u;
                memcpy(&u, &h, 4);
                if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                hw[j] = u;
              }
              turn(hw);
              if (liveRow && colOk) {
                uint32_t p0, p1;
                asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
                    : "=r"(p0) : "r"(hw[0]), "r"(hw[1]));
                asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
                    : "=r"(p1) : "r"(hw[2]), "r"(hw[3]));
                asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                             :: "l"(dstRole + qRow * (size_t)Wd + cLocal), "r"(p0), "r"(p1) : "memory");
              }
            }
          }
        } else {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          const uint4 p16_e = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u); (void)p16_e;
#endif
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
              size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
              bool liveRow;
              if constexpr (USE_PAD16) { unsigned dRl = 0u, dJ = 0u; liveRow = mapLocalP(p16_e, wm * WM + mt * 16 + hr * 8 + g, qRow, dRl, dJ); }
              else liveRow = (qRow < prs);
#else
              const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
              const bool liveRow = (qRow < prs);
#endif
              uint32_t hw[4];
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                const float* fv = af[mt][j];
                float f0 = hr == 0 ? fv[0] : fv[2];
                float f1 = hr == 0 ? fv[1] : fv[3];
                if (gateBias) {
                  const int gc = cBase + j * 8 + tig * 2;
                  if (gc >= gateStart && gc + 1 < N) {
                    const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)));
                    f0 += gb.x; f1 += gb.y;
                  }
                }
                const __half2 h = __floats2half2_rn(f0, f1);
                uint32_t u;
                memcpy(&u, &h, 4);
                if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                hw[j] = u;
              }
              turn(hw);
              if (liveRow && colOk) {
                stCsU4(reinterpret_cast<uint4*>(g16Out + qRow * (size_t)Wd + cLocal),
                       make_uint4(hw[0], hw[1], hw[2], hw[3]));
              }
            }
          }
        }
      } else
#endif
      {
#if LF_MOL1_F8L128_SM12
        (void)q8Out; (void)k8Out; (void)v8Out; (void)g16Out; (void)qScale8;
#endif
        const bool hasGB = (gateBias != nullptr) && (cBase + WN > gateStart);
        float2 gbV[NT];
        if (hasGB) {
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            const int gc = cBase + j * 8 + tig * 2;
            gbV[j] = (gc >= gateStart && gc + 1 < N)
                ? __ldg(reinterpret_cast<const float2*>(gateBias + (gc - gateStart)))
                : make_float2(0.f, 0.f);
          }
        }
        const int cDst = cBase + tig * 8;
        const bool colOk = (cDst < N);
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
        const uint4 p16_e = USE_PAD16 ? loadP16() : make_uint4(0u, 0u, 0u, 0u); (void)p16_e;
#endif
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const size_t qBaseMt = qBase + (size_t)(wm * WM + mt * 16);
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
            size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
            bool liveRow;
            if constexpr (USE_PAD16) { unsigned dRl = 0u, dJ = 0u; liveRow = mapLocalP(p16_e, wm * WM + mt * 16 + hr * 8 + g, qRow, dRl, dJ); }
            else liveRow = (qRow < prs);
#else
            const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
            const bool liveRow = (qRow < prs);
#endif
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
              const float* fv = af[mt][j];
              float f0 = hr == 0 ? fv[0] : fv[2];
              float f1 = hr == 0 ? fv[1] : fv[3];
              if (hasGB) { f0 += gbV[j].x; f1 += gbV[j].y; }
              const __half2 h = __floats2half2_rn(f0, f1);
              uint32_t u;
              memcpy(&u, &h, 4);
              if (liveRow && colOk) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
              hw[j] = u;
            }
            turn(hw);
            if (liveRow && colOk) {
              stCsU4(reinterpret_cast<uint4*>(qkvgOut + qRow * (size_t)N + cDst),
                     make_uint4(hw[0], hw[1], hw[2], hw[3]));
            }
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pair; (void)lnScale; (void)lnOffset; (void)sfW; (void)gateBias; (void)qkvgOut;
  (void)wbT; (void)biasOut; (void)heads; (void)n; (void)biasStride; (void)biasSwap; (void)biasScale;
  (void)r0; (void)prs; (void)N; (void)Wd; (void)ovf;
#if LF_MOL1_F8L128_SM12
  (void)q8Out; (void)k8Out; (void)v8Out; (void)g16Out; (void)qScale8;
#if LF_MOL1_F8L128_VT8_SM12
  (void)vt8Out; (void)nk;
#endif
#endif
#endif
}

static LF_TLS int ready1PBigMask = 0;
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
static LF_TLS int ready1PBigF8Mask = 0;
#endif
#if !LF_MXFP8_GRID_1PBIG_EXT_SM12 || LF_WIDE_F8_MODELS_SM12
template <int C>
static bool prep1PBig() {
  constexpr size_t sm = smem1PBig(C);
  constexpr int NTH = (C == 512 ? 16 : 12) * 32;
  // Opting in to dynamic shared memory does not check the register budget of
  // the native or JIT-selected kernel for this block size.
  auto prep = [](auto k) {
    cudaFuncAttributes a{};
    int blocks = 0;
    return cudaFuncGetAttributes(&a, k) == cudaSuccess &&
           cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) == cudaSuccess &&
           cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, NTH, sm) == cudaSuccess &&
           blocks >= 1;
  };
  if (!prep(mx8GridIn1PBigK<C, false, 0>) || !prep(mx8GridIn1PBigK<C, true, 0>)) {
    (void)cudaGetLastError();
    return false;
  }
#if LF_MXFP8_GRID_BIAS_SM12
  if (!prep(mx8GridIn1PBigK<C, false, 4>) || !prep(mx8GridIn1PBigK<C, true, 4>) ||
      !prep(mx8GridIn1PBigK<C, false, 8>) || !prep(mx8GridIn1PBigK<C, true, 8>)) {
    (void)cudaGetLastError();
    return false;
  }
#endif
  return true;
}
#endif
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
template <int C, int HMAX, int BM_OVR, size_t SM
#if LF_MOL1_F8L128_SM12
          , bool F8OUT = false
#endif
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          , bool PAD16 = false
#endif
         >
static bool prep1PBigExtPair(int targetBin, size_t maxSmem) {
  if (SM > maxSmem) return false;
  constexpr int NTH = ((BM_OVR ? (BM_OVR / 32) : (C == 512 ? 4 : 3)) * 4) * 32;
  auto checkOne = [&](auto k) -> bool {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess ||
        a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4 ||
        (size_t)a.sharedSizeBytes + SM > maxSmem) {
      (void)cudaGetLastError();
      return false;
    }
    {
      static std::mutex mu;
      std::lock_guard<std::mutex> lk(mu);
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    int blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, NTH, SM) != cudaSuccess || blocks < 1) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
#if LF_MOL1_F8L128_SM12
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
  return checkOne(mx8GridIn1PBigK<C, false, HMAX, BM_OVR, F8OUT, PAD16>) &&
         checkOne(mx8GridIn1PBigK<C, true,  HMAX, BM_OVR, F8OUT, PAD16>);
#else
  return checkOne(mx8GridIn1PBigK<C, false, HMAX, BM_OVR, F8OUT>) &&
         checkOne(mx8GridIn1PBigK<C, true,  HMAX, BM_OVR, F8OUT>);
#endif
#else
  return checkOne(mx8GridIn1PBigK<C, false, HMAX, BM_OVR>) &&
         checkOne(mx8GridIn1PBigK<C, true,  HMAX, BM_OVR>);
#endif
}
template <int C, size_t SM>
static bool prep1PBigExtBase(int targetBin, size_t maxSmem) {
  if (!prep1PBigExtPair<C, 0, 0, SM>(targetBin, maxSmem)) return false;
#if LF_MXFP8_GRID_BIAS_SM12
  if (!prep1PBigExtPair<C, 4, 0, SM>(targetBin, maxSmem) ||
      !prep1PBigExtPair<C, 8, 0, SM>(targetBin, maxSmem))
    return false;
#endif
  return true;
}
#if LF_MXFP8_GRID_1PBIG_448_SM12
template <int BM_OVR, size_t SM>
static bool prep1PBig448(int targetBin, size_t maxSmem) {
  if (!prep1PBigExtPair<448, 0, BM_OVR, SM>(targetBin, maxSmem)) return false;
#if LF_MXFP8_GRID_BIAS_SM12
  if (!prep1PBigExtPair<448, 4, BM_OVR, SM>(targetBin, maxSmem) ||
      !prep1PBigExtPair<448, 8, BM_OVR, SM>(targetBin, maxSmem))
    return false;
  if constexpr (BM_OVR != 160) {
    if (!prep1PBigExtPair<448, 12, BM_OVR, SM>(targetBin, maxSmem)) return false;
  }
  if (!prep1PBigExtPair<448, 16, BM_OVR, SM>(targetBin, maxSmem)) return false;
#endif
  return true;
}
#endif
#endif

void init1PBigReady() {
  ready1PBigMask = 0;
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
  {
    int dev = 0, maj = 0, min = 0, maxSmem = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        maj == 12 && (min == 0 || min == 1) && maxSmem > 0) {
      const int targetBin = maj * 10 + min;
      const size_t maxSm = (size_t)maxSmem;
#if LF_WIDE_F8_MODELS_SM12
      // Retain the ordinary half-output readiness check on sm_120, even with a JIT-selected image.
      // On sm_121, admit only native 320/512 half-output kernels (keep 384 opt-in and 448/FP8 off).
      ready1PBigMask = (min == 1)
        ? ((prep1PBigExtBase<320, SMEM_1PBIG_320>(targetBin, maxSm) ? 1 : 0) |
           (prep1PBigExtBase<512, SMEM_1PBIG_512>(targetBin, maxSm) ? 4 : 0))
        : ((prep1PBig<320>() ? 1 : 0) | (prep1PBig<384>() ? 2 : 0) | (prep1PBig<512>() ? 4 : 0));
#else
      ready1PBigMask = (prep1PBigExtBase<320, SMEM_1PBIG_320>(targetBin, maxSm) ? 1 : 0) |
                       (prep1PBigExtBase<384, SMEM_1PBIG_384>(targetBin, maxSm) ? 2 : 0) |
                       (prep1PBigExtBase<512, SMEM_1PBIG_512>(targetBin, maxSm) ? 4 : 0);
#endif
#if LF_MXFP8_GRID_BIAS_SM12
      if (prep1PBigExtPair<320, 12, 0, SMEM_1PBIG_320>(targetBin, maxSm) &&
          prep1PBigExtPair<320, 16, 0, SMEM_1PBIG_320>(targetBin, maxSm))
        ready1PBigMask |= (1 << 3);
      if ((min == 0 || !LF_WIDE_F8_MODELS_SM12) &&
          prep1PBigExtPair<384, 12, 0, SMEM_1PBIG_384>(targetBin, maxSm))
        ready1PBigMask |= (1 << 4);
      if (prep1PBigExtPair<512, 12, 0, SMEM_1PBIG_512>(targetBin, maxSm) &&
          prep1PBigExtPair<512, 16, 0, SMEM_1PBIG_512>(targetBin, maxSm))
        ready1PBigMask |= (1 << 5);
#endif
#if LF_MXFP8_GRID_1PBIG_448_SM12
      if (min == 0) {
        if (prep1PBig448<128, SMEM_1PBIG_448_128>(targetBin, maxSm)) ready1PBigMask |= (1 << 6);
        if (prep1PBig448<160, SMEM_1PBIG_448_160>(targetBin, maxSm)) ready1PBigMask |= (1 << 7);
      }
#endif
#if LF_MOL1_F8L128_SM12
      ready1PBigF8Mask = 0;
      if (min == 0) {
#if LF_MXFP8_GRID_BIAS_SM12
      if (prep1PBigExtPair<320, 12, 0, LF_MOL1_F8L128_VT8_SM12 ? 99584u : SMEM_1PBIG_320, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<320, 12, 0, 99584u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 0);
#endif
#if LF_MXFP8_GRID_1PBIG_448_SM12
      if (prep1PBigExtPair<448, 0, 128, LF_MOL1_F8L128_VT8_SM12 ? 91392u : SMEM_1PBIG_448_128, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<448, 0, 128, 91392u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 1);
#endif
      if (prep1PBigExtPair<320, 0, 0, LF_MOL1_F8L128_VT8_SM12 ? 99584u : SMEM_1PBIG_320, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<320, 0, 0, 99584u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 2);
#if LF_WIDE_F8L128_SM12 & 2
      if (prep1PBigExtPair<384, 0, 0, SMEM_1PBIG_384, true>(targetBin, maxSm)) ready1PBigF8Mask |= (1 << 3);
#endif
#if LF_WIDE_F8L128_SM12 & 4
      if (prep1PBigExtPair<512, 0, 0, LF_MOL1_F8L128_VT8_SM12 ? 99584u : SMEM_1PBIG_512, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<512, 0, 0, 99584u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 4);
#endif
#if LF_WIDE_F8L128_SM12 & 1
      if (prep1PBigExtPair<256, 0, 0, LF_MOL1_F8L128_VT8_SM12 ? 87296u : 74288u, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<256, 0, 0, 87296u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 5);
#endif
#if LF_MXFP8_GRID_BIAS_SM12
#if LF_WIDE_F8L128_SM12 & 1
      if (prep1PBigExtPair<256, 8, 0, LF_MOL1_F8L128_VT8_SM12 ? 87296u : 74288u, true>(targetBin, maxSm)
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
          && prep1PBigExtPair<256, 8, 0, 87296u, true, true>(targetBin, maxSm)
#endif
         ) ready1PBigF8Mask |= (1 << 6);
#endif
#if LF_WIDE_F8L128_SM12 & 2
      if (prep1PBigExtPair<384, 12, 0, SMEM_1PBIG_384, true>(targetBin, maxSm)) ready1PBigF8Mask |= (1 << 7);
#endif
#endif
      }
#endif
    } else {
      (void)cudaGetLastError();
    }
  }
#else
  {
    int dev = 0, maj = 0, min = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        maj == 12 && min == 0) {
      ready1PBigMask = (prep1PBig<320>() ? 1 : 0) | (prep1PBig<384>() ? 2 : 0) | (prep1PBig<512>() ? 4 : 0);
    } else {
      (void)cudaGetLastError();
    }
  }
#endif
}

bool launchGridInPair1PBig(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                           const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                           int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  const int cMask = (C == 320) ? 1 : (C == 384 ? 2 : (C == 512 ? 4 : (C == 448 ? ((1 << 6) | (1 << 7)) : 0)));
#else
  const int cMask = (C == 320) ? 1 : (C == 384 ? 2 : (C == 512 ? 4 : 0));
#endif
  if (!cMask || !(ready1PBigMask & cMask)) return false;
  if (!tmW || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut) return false;
  if (n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (N & 31) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if (rows == 0) return true;
  if (rows > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = rows * (size_t)n;
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  const bool use448Big = (C == 448) &&
                         (prs >= (size_t)LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N * (size_t)LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N) &&
                         ((ready1PBigMask & (1 << 7)) != 0);
  if (C == 448 && !use448Big && !(ready1PBigMask & (1 << 6))) return false;
  const size_t bm = (C == 448) ? (use448Big ? 160u : 128u) : ((C == 512) ? 128u : 192u);
#else
  const size_t bm = (C == 512) ? 128u : 192u;
#endif
  const size_t gridSz = (prs + bm - 1u) / bm;
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (r0 > SIZE_MAX / (size_t)n || r0 * (size_t)n > SIZE_MAX - prs) return false;
  if (tr && ((size_t)n > SIZE_MAX / (size_t)n || r0 > (size_t)n || rows > (size_t)n - r0)) return false;
  const size_t pairElems = tr ? ((size_t)n * (size_t)n) : (r0 * (size_t)n + prs);
  if (pairElems > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)N * sizeof(half))) return false;
  if (rangesOverlap(pairP16, pairElems * (size_t)C * sizeof(P16), qkvgOut, prs * (size_t)N * sizeof(half))) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int NTH = (CC == 512 ? 16 : 12) * 32;
    constexpr size_t sm = smem1PBig(CC);
    if (tr)
      mx8GridIn1PBigK<CC, true, 0><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    else
      mx8GridIn1PBigK<CC, false, 0><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
  };
  if (C == 320)      go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  else if (C == 448) {
    if (use448Big) {
      if (tr) mx8GridIn1PBigK<448, true,  0, 160><<<grid, 20 * 32, SMEM_1PBIG_448_160, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
      else    mx8GridIn1PBigK<448, false, 0, 160><<<grid, 20 * 32, SMEM_1PBIG_448_160, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    } else {
      if (tr) mx8GridIn1PBigK<448, true,  0, 128><<<grid, 16 * 32, SMEM_1PBIG_448_128, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
      else    mx8GridIn1PBigK<448, false, 0, 128><<<grid, 16 * 32, SMEM_1PBIG_448_128, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf);
    }
  }
#endif
  else               go(std::integral_constant<int, 512>{});
  return check1PLaunch(stream);
}

#if LF_MXFP8_GRID_BIAS_SM12
bool launchGridInPairBias1PBig(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                               const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                               const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                               int n, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
#if LF_MXFP8_GRID_1PBIG_448_SM12
  const bool use448Big = (C == 448) && (n >= LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N) && ((ready1PBigMask & (1 << 7)) != 0);
  const int bit = (C == 320) ? (heads <= 8 ? 1 : (1 << 3))
                : (C == 384 ? (heads <= 8 ? 2 : (1 << 4))
                : (C == 512 ? (heads <= 8 ? 4 : (1 << 5))
                : (C == 448 ? (use448Big ? (1 << 7) : (1 << 6)) : 0)));
#else
  const int bit = (C == 320) ? (heads <= 8 ? 1 : (1 << 3))
                : (C == 384 ? (heads <= 8 ? 2 : (1 << 4))
                : (C == 512 ? (heads <= 8 ? 4 : (1 << 5)) : 0));
#endif
  const int maxH = (C == 384) ? 12 : 16;
#else
  const int maxH = 8;
  const int bit = (C == 320) ? 1 : (C == 384 ? 2 : (C == 512 ? 4 : 0));
#endif
  if (!bit || !(ready1PBigMask & bit)) return false;
  if (!tmW || !pairP16 || !lnScale || !lnOffset || !sfW || !qkvgOut || !wbT || !biasOut) return false;
  if (heads <= 0 || heads > maxH || n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (N & 31) != 0) return false;
  if (biasStride < n || (biasStride & 7) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)qkvgOut | (uintptr_t)biasOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if ((((uintptr_t)wbT) & 3u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if ((size_t)n > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  const size_t bm = (C == 448) ? (use448Big ? 160u : 128u) : ((C == 512) ? 128u : 192u);
#else
  const size_t bm = (C == 512) ? 128u : 192u;
#endif
  const size_t gridSz = (prs + bm - 1u) / bm;
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (prs > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)N * sizeof(half))) return false;
  if ((size_t)heads * (size_t)n > SIZE_MAX / ((size_t)biasStride * sizeof(half))) return false;
  const size_t pairBytes = prs * (size_t)C * sizeof(P16);
  const size_t qBytes = prs * (size_t)N * sizeof(half);
  const size_t bBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  if (rangesOverlap(pairP16, pairBytes, qkvgOut, qBytes) ||
      rangesOverlap(pairP16, pairBytes, biasOut, bBytes) ||
      rangesOverlap(qkvgOut, qBytes, biasOut, bBytes))
    return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
  auto goH = [&](auto cTag, auto bmTag, size_t sm) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int BMO = decltype(bmTag)::value;
    constexpr int NTH = ((BMO ? (BMO / 32) : (CC == 512 ? 4 : 3)) * 4) * 32;
    if (heads <= 4) {
      if (tr) mx8GridIn1PBigK<CC, true,  4, BMO><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      else    mx8GridIn1PBigK<CC, false, 4, BMO><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    } else if (heads <= 8) {
      if (tr) mx8GridIn1PBigK<CC, true,  8, BMO><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      else    mx8GridIn1PBigK<CC, false, 8, BMO><<<grid, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
    }
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
    else if (heads <= 12 && BMO != 160) {
      if constexpr (BMO != 160) {
        if (tr) mx8GridIn1PBigK<CC, true,  12, BMO><<<grid, NTH, sm, stream>>>(
            *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
        else    mx8GridIn1PBigK<CC, false, 12, BMO><<<grid, NTH, sm, stream>>>(
            *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      }
    } else {
      if constexpr (CC != 384) {
        if (tr) mx8GridIn1PBigK<CC, true,  16, BMO><<<grid, NTH, sm, stream>>>(
            *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
        else    mx8GridIn1PBigK<CC, false, 16, BMO><<<grid, NTH, sm, stream>>>(
            *tmW, pair, lnScale, lnOffset, sfW, gateBias, qkvgOut, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf);
      }
    }
#endif
  };
  if (C == 320)      goH(std::integral_constant<int, 320>{}, std::integral_constant<int, 0>{}, SMEM_1PBIG_320);
  else if (C == 384) goH(std::integral_constant<int, 384>{}, std::integral_constant<int, 0>{}, SMEM_1PBIG_384);
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  else if (C == 448) {
    if (use448Big) goH(std::integral_constant<int, 448>{}, std::integral_constant<int, 160>{}, SMEM_1PBIG_448_160);
    else           goH(std::integral_constant<int, 448>{}, std::integral_constant<int, 128>{}, SMEM_1PBIG_448_128);
  }
#endif
  else               goH(std::integral_constant<int, 512>{}, std::integral_constant<int, 0>{}, SMEM_1PBIG_512);
  return check1PLaunch(stream);
}
#endif

#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
bool launchGridInPair1PBigF8(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                             const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, const F8Out& f8,
                             int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
#if LF_WIDE_F8L128_SM12
  if (C != 320 && !(LF_MXFP8_GRID_1PBIG_448_SM12 && C == 448) &&
      !((LF_WIDE_F8L128_SM12 & 1) && C == 256) &&
      !((LF_WIDE_F8L128_SM12 & 2) && C == 384) &&
      !((LF_WIDE_F8L128_SM12 & 4) && C == 512)) return false;
#elif LF_MXFP8_GRID_1PBIG_448_SM12
  if (C != 320 && C != 448) return false;
#else
  if (C != 320) return false;
#endif
  if (!tmW || !pairP16 || !lnScale || !lnOffset || !sfW || !f8.q8 || !f8.k8 || !f8.v8 || !f8.g16) return false;
  if (!std::isfinite(f8.qScale8) || f8.qScale8 <= 0.f) return false;
  if (n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (Wd & 31) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)f8.q8 | (uintptr_t)f8.k8 | (uintptr_t)f8.v8 | (uintptr_t)f8.g16) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if (rows == 0) return true;
  if (rows > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = rows * (size_t)n;
  const bool is256 = (C == 256);
  const bool is320 = (C == 320);
  const bool is384 = (C == 384);
  const bool is512 = (C == 512);
  const int rbit = is256 ? (1 << 5) : (is320 ? (1 << 2) : (is384 ? (1 << 3) : (is512 ? (1 << 4) : (1 << 1))));
  if (!(ready1PBigF8Mask & rbit)) return false;
#if LF_MOL1_F8L128_VT8_SM12
  if (is384 && f8.vt8 != nullptr) return false;
#endif
  const size_t bm = (is256 || is320 || is384) ? 192u : 128u;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
  const bool useP16 = (f8.vt8 != nullptr) && (n >= (int)bm) && ((n & 15) != 0);
  // A partial grid can have just one row. Bound the signed roundup too.
  if (useP16 && n > INT32_MAX - 15) return false;
  const int n16h = useP16 ? ((n + 15) & ~15) : n;
  if (rows > (size_t)UINT32_MAX / (size_t)n16h) return false;
  const Vt8Pad16Div p16d = useP16 ? makeVt8Pad16Div(n16h, (uint32_t)rows) : Vt8Pad16Div{0u, 0u, 0, 0u};
  const size_t gridSz = (rows * (size_t)n16h + bm - 1u) / bm;
#else
  const size_t gridSz = (prs + bm - 1u) / bm;
#endif
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (r0 > SIZE_MAX / (size_t)n || r0 * (size_t)n > SIZE_MAX - prs) return false;
  if (tr && ((size_t)n > SIZE_MAX / (size_t)n || r0 > (size_t)n || rows > (size_t)n - r0)) return false;
  const size_t pairElems = tr ? ((size_t)n * (size_t)n) : (r0 * (size_t)n + prs);
  if (pairElems > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)Wd * sizeof(half))) return false;
  const size_t pairBytes = pairElems * (size_t)C * sizeof(P16);
  const size_t pBytes = prs * (size_t)Wd;
  const size_t gBytes = pBytes * sizeof(half);
  if (rangesOverlap(pairP16, pairBytes, f8.q8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.k8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.v8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.g16, gBytes)) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
  const unsigned grid = (unsigned)gridSz;
#if LF_MOL1_F8L128_VT8_SM12
  if (f8.vt8) {
    if (n < (int)bm || f8.nk < n || (f8.nk & 63) != 0 || (((uintptr_t)f8.vt8) & 15u) != 0 ||
        rows > SIZE_MAX / ((size_t)Wd * (size_t)f8.nk)) return false;
    const size_t vtBytes = rows * (size_t)Wd * (size_t)f8.nk;
    if (rangesOverlap(pairP16, pairBytes, f8.vt8, vtBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.q8, pBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.k8, pBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.g16, gBytes)) return false;
  }
  if (is320) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<320, true,  0, 0, true, true><<<grid, 12 * 32, 99584u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<320, false, 0, 0, true, true><<<grid, 12 * 32, 99584u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
    } else
#endif
    if (tr) mx8GridIn1PBigK<320, true,  0, 0, true><<<grid, 12 * 32, 99584u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<320, false, 0, 0, true><<<grid, 12 * 32, 99584u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
#if LF_WIDE_F8L128_SM12 & 1
  } else if (is256) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<256, true,  0, 0, true, true><<<grid, 12 * 32, 87296u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<256, false, 0, 0, true, true><<<grid, 12 * 32, 87296u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
    } else
#endif
    if (tr) mx8GridIn1PBigK<256, true,  0, 0, true><<<grid, 12 * 32, 87296u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<256, false, 0, 0, true><<<grid, 12 * 32, 87296u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
#endif
#if LF_WIDE_F8L128_SM12 & 2
  } else if (is384) {
    if (tr) mx8GridIn1PBigK<384, true,  0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_384, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, nullptr, 0);
    else    mx8GridIn1PBigK<384, false, 0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_384, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, nullptr, 0);
#endif
#if LF_WIDE_F8L128_SM12 & 4
  } else if (is512) {
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<512, true,  0, 0, true, true><<<grid, 16 * 32, 99584u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<512, false, 0, 0, true, true><<<grid, 16 * 32, 99584u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
    } else
#endif
    if (tr) mx8GridIn1PBigK<512, true,  0, 0, true><<<grid, 16 * 32, 99584u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<512, false, 0, 0, true><<<grid, 16 * 32, 99584u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
#endif
  } else {
#if LF_MXFP8_GRID_1PBIG_448_SM12
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<448, true,  0, 128, true, true><<<grid, 16 * 32, 91392u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<448, false, 0, 128, true, true><<<grid, 16 * 32, 91392u, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
    } else
#endif
    if (tr) mx8GridIn1PBigK<448, true,  0, 128, true><<<grid, 16 * 32, 91392u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<448, false, 0, 128, true><<<grid, 16 * 32, 91392u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
#endif
  }
#else
  if (is320) {
    if (tr) mx8GridIn1PBigK<320, true,  0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_320, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<320, false, 0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_320, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#if LF_WIDE_F8L128_SM12 & 1
  } else if (is256) {
    if (tr) mx8GridIn1PBigK<256, true,  0, 0, true><<<grid, 12 * 32, 74288u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<256, false, 0, 0, true><<<grid, 12 * 32, 74288u, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#endif
#if LF_WIDE_F8L128_SM12 & 2
  } else if (is384) {
    if (tr) mx8GridIn1PBigK<384, true,  0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_384, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<384, false, 0, 0, true><<<grid, 12 * 32, SMEM_1PBIG_384, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#endif
#if LF_WIDE_F8L128_SM12 & 4
  } else if (is512) {
    if (tr) mx8GridIn1PBigK<512, true,  0, 0, true><<<grid, 16 * 32, SMEM_1PBIG_512, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<512, false, 0, 0, true><<<grid, 16 * 32, SMEM_1PBIG_512, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#endif
  } else {
#if LF_MXFP8_GRID_1PBIG_448_SM12
    if (tr) mx8GridIn1PBigK<448, true,  0, 128, true><<<grid, 16 * 32, SMEM_1PBIG_448_128, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<448, false, 0, 128, true><<<grid, 16 * 32, SMEM_1PBIG_448_128, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, nullptr, nullptr, 0, n, 0, false, 0.f, r0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
#endif
  }
#endif
  return check1PLaunch(stream);
}
#if LF_MXFP8_GRID_BIAS_SM12
bool launchGridInPairBias1PBigF8(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                                 const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, const F8Out& f8,
                                 const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                                 int n, int N, int Wd, unsigned* ovf, cudaStream_t stream) {
#if LF_WIDE_F8L128_SM12
  const bool okCfg = (C == 320 && (ready1PBigF8Mask & (1 << 0)) && heads > 8 && heads <= 12) ||
                     ((LF_WIDE_F8L128_SM12 & 1) && C == 256 && (ready1PBigF8Mask & (1 << 6)) && heads > 0 && heads <= 8) ||
                     ((LF_WIDE_F8L128_SM12 & 2) && C == 384 && (ready1PBigF8Mask & (1 << 7)) && heads > 8 && heads <= 12);
  if (!okCfg) return false;
#if LF_MOL1_F8L128_VT8_SM12
  if (C == 384 && f8.vt8 != nullptr) return false;
#endif
#else
  if (C != 320 || !(ready1PBigF8Mask & (1 << 0)) || heads <= 8 || heads > 12) return false;
#endif
  if (!tmW || !pairP16 || !lnScale || !lnOffset || !sfW || !wbT || !biasOut || !f8.q8 || !f8.k8 || !f8.v8 || !f8.g16) return false;
  if (!std::isfinite(f8.qScale8) || f8.qScale8 <= 0.f) return false;
  if (n <= 0 || Wd <= 0 || N <= 0 || 4 * Wd != N || (Wd & 31) != 0 || biasStride < n || (biasStride & 7) != 0) return false;
  if ((((uintptr_t)pairP16 | (uintptr_t)biasOut | (uintptr_t)f8.q8 | (uintptr_t)f8.k8 | (uintptr_t)f8.v8 | (uintptr_t)f8.g16) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0 || (((uintptr_t)wbT) & 3u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  if ((size_t)n > (size_t)UINT32_MAX / (size_t)n) return false;
  const size_t prs = (size_t)n * (size_t)n;
  if (prs == 0) return true;
  const size_t bm = (C == 512) ? 128u : 192u;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
  const bool useP16 = (f8.vt8 != nullptr) && (n >= (int)bm) && ((n & 15) != 0);
  if (useP16 && n > INT32_MAX - 15) return false;
  const int n16h = useP16 ? ((n + 15) & ~15) : n;
  if ((size_t)n > (size_t)UINT32_MAX / (size_t)n16h) return false;
  const Vt8Pad16Div p16d = useP16 ? makeVt8Pad16Div(n16h, (uint32_t)n) : Vt8Pad16Div{0u, 0u, 0, 0u};
  const size_t gridSz = ((size_t)n * (size_t)n16h + bm - 1u) / bm;
#else
  const size_t gridSz = (prs + bm - 1u) / bm;
#endif
  if (gridSz > (size_t)UINT32_MAX) return false;
  if (prs > SIZE_MAX / ((size_t)C * sizeof(P16)) || prs > SIZE_MAX / ((size_t)Wd * sizeof(half))) return false;
  if ((size_t)heads > SIZE_MAX / (size_t)n || (size_t)heads * (size_t)n > SIZE_MAX / ((size_t)biasStride * sizeof(half))) return false;
  const size_t pairBytes = prs * (size_t)C * sizeof(P16);
  const size_t bBytes = (size_t)heads * (size_t)n * (size_t)biasStride * sizeof(half);
  const size_t pBytes = prs * (size_t)Wd;
  const size_t gBytes = pBytes * sizeof(half);
  if (rangesOverlap(pairP16, pairBytes, f8.q8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.k8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.v8, pBytes) ||
      rangesOverlap(pairP16, pairBytes, f8.g16, gBytes) ||
      rangesOverlap(pairP16, pairBytes, biasOut, bBytes) ||
      rangesOverlap(biasOut, bBytes, f8.q8, pBytes) ||
      rangesOverlap(biasOut, bBytes, f8.k8, pBytes) ||
      rangesOverlap(biasOut, bBytes, f8.v8, pBytes) ||
      rangesOverlap(biasOut, bBytes, f8.g16, gBytes)) return false;
  const P16* pair = reinterpret_cast<const P16*>(pairP16);
#if LF_MOL1_F8L128_VT8_SM12
  if (f8.vt8) {
    if (n < (int)bm || f8.nk < n || (f8.nk & 63) != 0 || (((uintptr_t)f8.vt8) & 15u) != 0 ||
        (size_t)n > SIZE_MAX / ((size_t)Wd * (size_t)f8.nk)) return false;
    const size_t vtBytes = (size_t)n * (size_t)Wd * (size_t)f8.nk;
    if (rangesOverlap(pairP16, pairBytes, f8.vt8, vtBytes) ||
        rangesOverlap(biasOut, bBytes, f8.vt8, vtBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.q8, pBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.k8, pBytes) ||
        rangesOverlap(f8.vt8, vtBytes, f8.g16, gBytes)) return false;
  }
  auto goB = [&](auto cTag, auto hTag, size_t sm) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int HH = decltype(hTag)::value;
    constexpr int NTH = (CC == 512 ? 16 : 12) * 32;
#if LF_MOL1_F8L128_VT8_SM12 && LF_MOL1_F8L128_VT8_PAD16_SM12
    if (useP16) {
      if (tr) mx8GridIn1PBigK<CC, true,  HH, 0, true, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      else    mx8GridIn1PBigK<CC, false, HH, 0, true, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
          *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
          f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk, p16d);
      return;
    }
#endif
    if (tr) mx8GridIn1PBigK<CC, true,  HH, 0, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
    else    mx8GridIn1PBigK<CC, false, HH, 0, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8, f8.vt8, f8.nk);
  };
  if (C == 320)      goB(std::integral_constant<int, 320>{}, std::integral_constant<int, 12>{}, 99584u);
#if LF_WIDE_F8L128_SM12
  else if (C == 256) { if constexpr ((LF_WIDE_F8L128_SM12 & 1) != 0) goB(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{},  87296u); }
  else if (C == 384) { if constexpr ((LF_WIDE_F8L128_SM12 & 2) != 0) goB(std::integral_constant<int, 384>{}, std::integral_constant<int, 12>{}, SMEM_1PBIG_384); }
#endif
#else
  auto goB0 = [&](auto cTag, auto hTag, size_t sm) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int HH = decltype(hTag)::value;
    constexpr int NTH = (CC == 512 ? 16 : 12) * 32;
    if (tr) mx8GridIn1PBigK<CC, true,  HH, 0, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
    else    mx8GridIn1PBigK<CC, false, HH, 0, true><<<(unsigned)gridSz, NTH, sm, stream>>>(
        *tmW, pair, lnScale, lnOffset, sfW, gateBias, nullptr, wbT, biasOut, heads, n, biasStride, biasSwap, biasScale, 0, prs, N, Wd, ovf,
        f8.q8, f8.k8, f8.v8, f8.g16, f8.qScale8);
  };
  if (C == 320)      goB0(std::integral_constant<int, 320>{}, std::integral_constant<int, 12>{}, SMEM_1PBIG_320);
#if LF_WIDE_F8L128_SM12
  else if (C == 256) { if constexpr ((LF_WIDE_F8L128_SM12 & 1) != 0) goB0(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{},  74288u); }
  else if (C == 384) { if constexpr ((LF_WIDE_F8L128_SM12 & 2) != 0) goB0(std::integral_constant<int, 384>{}, std::integral_constant<int, 12>{}, SMEM_1PBIG_384); }
#endif
#endif
  return check1PLaunch(stream);
}
#endif
#endif
}  // namespace mx8g12
#endif
