// flash8_ada_tu.cu - Ada (sm_89) & Blackwell (sm_120 / sm_121) 0-ULP bit-exact Blocked-Floyd-Warshall FP8 pair attention.
// Guarded strictly by #if LF_FLASH8_ADA_BFW || LF_FLASH8H_BFW_SM12 (empty TU when both 0) and device bodies guarded by
// target arch so multi-arch builds (sm_75,80,86,89,90a,100a,120a,121a) and CUDA 12.4 stay 100% clean.
#include "flash8_ada.h"
#if LF_FLASH8_ADA_BFW || LF_FLASH8H_BFW_SM12
#include <cmath>

namespace flash8_ada {

#if LF_FLASH8_ADA_BFW && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
#define F8_ADA_DEV 1
#else
#define F8_ADA_DEV 0
#endif

#if LF_FLASH8H_BFW_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define F8H_SM12_DEV 1
#else
#define F8H_SM12_DEV 0
#endif

#if F8_ADA_DEV || F8H_SM12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16A(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4A(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8h_lsum(uint32_t& lhPacked, const uint32_t* a) {
  uint32_t c0 = __byte_perm(lhPacked, lhPacked, 0x1010u);
  uint32_t c1 = __byte_perm(lhPacked, lhPacked, 0x3232u);
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c0), "+r"(c1) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(0x38383838u), "r"(0x38383838u));
  lhPacked = __byte_perm(c0, c1, 0x5410u);
}
#if F8_ADA_DEV
__device__ __forceinline__ void mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
#endif
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u)); return r; }
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2)); return r; }
#if F8H_SM12_DEV || (F8_ADA_DEV && (LF_FLASH8H_ADA_OPT >= 1 || LF_FLASH8_ADA_BFW_H16_80))
__device__ __forceinline__ void cp16Full(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint32_t e4m3x4(uint32_t lo, uint32_t hi) {
  uint32_t r;
  asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}"
      : "=r"(r) : "r"(lo), "r"(hi));
  return r;
}
#endif
__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t asU32(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ uint32_t mulU(uint32_t a, uint32_t b2) { return asU32(__hmul2(asH2(a), asH2(b2))); }
__device__ __forceinline__ uint32_t maxU(uint32_t a, uint32_t b2) { return asU32(__hmax2(asH2(a), asH2(b2))); }

__device__ __forceinline__ void swizzleBlock(int sw, size_t perHead, unsigned& b, unsigned& qt) {
  b = blockIdx.y; qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq), left = ph - group * (unsigned)sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * (unsigned)sw + within % gsz;
    qt = within / gsz;
  }
}
#endif

#if LF_FLASH8_ADA_BFW
// ============================================================================
// 1. FP32-PV Blocked-FW (default --fp8): BQ=128, WARPS=2, MT=4, RR=6, SUB_M=1
//    80 KB SMEM (384t, 168r, 0 B spills), 0-ULP bit-exact to stock flash8.
// ============================================================================
template <bool SPEC, bool NOGATE>
__global__ void __launch_bounds__(384, 1)
flash8BfwFp32K(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
               const half* __restrict__ bias, int biasStride, half* __restrict__ out,
               int n, int NK, int heads, size_t rows, int sw
#if LF_GRID_QG_PACK
               , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
               , const float* __restrict__ vCorr = nullptr
#endif
               ) {
#if F8_ADA_DEV
  constexpr int WARPS = 2, MT = 4, RR = RR_FP32, D = 32, NT = 384, NTR = 64;
  constexpr uint32_t KT = BK * D, VT = D * BK;
  constexpr uint32_t STAGE = (uint32_t)(RR * (KT + VT) + BQ * BK * 2);
  constexpr int ES = D * 4 + 32, EW = 16 * ES;
  static_assert(2u * STAGE == SMEM_FP32 && (size_t)WARPS * RR * EW <= SMEM_FP32, "smem layout");
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, rg = tid / NTR, tr = tid % NTR;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned b, qt; swizzleBlock(sw, perHead, b, qt);
  const int h = (int)(b / (unsigned)perHead);
  size_t rl = (size_t)(b % (unsigned)perHead) * RR + rg;
  const bool live = rl < rows;
  if (!live) rl = rows - 1;
  const int W = heads * D, q0 = (int)qt * BQ;

  auto kOff = [](int r, int c) { return (uint32_t)(r * D + ((c ^ ((r >> 2) & 1)) << 4)); };
  auto vOff = [](int r, int c) { return (uint32_t)(r * BK + ((c ^ ((r >> 1) & 3)) << 4)); };
  auto bSwz = [](int r, int c8) { return (uint32_t)(((c8 ^ (r & 7)) << 4)); };

  const uint8_t* const kRow = K8 + (rl * n) * (size_t)W + h * D;
  const uint8_t* const vRow = Vt8 + ((rl * heads + h) * (size_t)D) * NK;
  const half* const biasH = bias + (size_t)h * n * biasStride;

  auto issue = [&](int j0, int st) {
    const uint32_t S = su(smem) + (uint32_t)st * STAGE;
    const uint32_t Ks = S + (uint32_t)rg * (KT + VT), Vs = Ks + KT, Bs = S + (uint32_t)RR * (KT + VT);
#pragma unroll 1
    for (int u = tr; u < BK * 2; u += NTR) {
      const int r = u >> 1, c = u & 1, key = j0 + r;
      cp16A(Ks + kOff(r, c), key < n ? kRow + (size_t)key * W + c * 16 : K8, key < n);
    }
#pragma unroll 1
    for (int u = tr; u < D * 4; u += NTR) {
      const int r = u >> 2, c = u & 3;
      cp16A(Vs + vOff(r, c), vRow + (size_t)r * NK + j0 + c * 16, true);
    }
#pragma unroll 1
    for (int u = tid; u < BQ * 8; u += NT) {
      const int qi = u >> 3, c8 = u & 7, i = q0 + qi, j = j0 + c8 * 8;
      const bool ok = i < n && j < n;
      cp16A(Bs + (uint32_t)(qi * 128) + bSwz(qi, c8), ok ? biasH + (size_t)i * biasStride + j : biasH, ok);
    }
    cpCommit();
  };
  issue(0, 0);

  uint32_t qa[MT][4];
  {
    auto q4 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
#if LF_GRID_QG_PACK
      const size_t qStride = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (rl * n + i) * qStride) + h * D + e);
#else
      return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (rl * n + i) * (size_t)(4 * W)) + h * D + e);
#endif
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g, e0 = tig * 4;
      qa[mt][0] = q4(i0, e0); qa[mt][1] = q4(i0 + 8, e0);
      qa[mt][2] = q4(i0, e0 + 16); qa[mt][3] = q4(i0 + 8, e0 + 16);
    }
  }
  // Store mx as packed __half2 (4 regs instead of 8 floats): exact 0-ULP identity because stock flash8 rounds mx to half.
  float o[MT][4][4] = {}, lsum[MT][2] = {};
  uint32_t mxH[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxH[mt] = 0xFC00FC00u; // {-INF, -INF} in f16x2
  const int tiles = (n + BK - 1) / BK;

  for (int tile = 0; tile < tiles; ++tile) {
    const bool last = (tile + 1 == tiles);
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (!last) issue((tile + 1) * BK, st ^ 1);
    asm volatile("" ::: "memory");
    const uint32_t S = su(smem) + (uint32_t)st * STAGE;
    uint32_t tidL;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    const int lnL = (int)(tidL & 31u), rgL = (int)(tidL >> 6), wpL = (int)((tidL >> 5) & 1u);
    const int tigL = lnL & 3, qm = lnL >> 3, bRowL = ((lnL >> 3) & 1) * 8 + (lnL & 7), bCAdd = lnL >> 4;
    const uint32_t Ks = S + (uint32_t)rgL * (KT + VT);
    const uint32_t Vs = Ks + KT;
    const uint32_t Bs = S + (uint32_t)RR * (KT + VT);

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      if (mt > 0) asm volatile("" ::: "memory");
      uint32_t sh[8][2];
      const int qi = wpL * 16 * MT + mt * 16 + bRowL;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4], kb[4];
        ldsm4A(r4, Bs + (uint32_t)(qi * 128) + bSwz(qi, nt + bCAdd));
        const int key = nt * 8 + (qm >> 1) * 8 + (lnL & 7);
        ldsm4A(kb, Ks + kOff(key, qm & 1));
        sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
        mma8h(sh[nt], qa[mt], kb[0], kb[1]);
        mma8h(sh[nt + 1], qa[mt], kb[2], kb[3]);
      }
      if (last) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = tile * BK + nt * 8 + tigL * 2;
          if (jg >= n) { sh[nt][0] = 0xFC00FC00u; sh[nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) { sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u; sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
      }

      __half2 x0 = asH2(sh[0][0]), x1 = asH2(sh[0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[nt][0])); x1 = __hmax2(x1, asH2(sh[nt][1])); }
      float t0 = fmaxf(__low2float(x0), __high2float(x0)), t1 = fmaxf(__low2float(x1), __high2float(x1));
      const float2 omx = __half22float2(asH2(mxH[mt]));
      __half2 hn0, hn1;
      bool doFull = true;
      if constexpr (SPEC) {
        const bool over = (t0 > omx.x + 0.5f) || (t1 > omx.y + 0.5f);
        doFull = __any_sync(0xFFFFFFFFu, over);
        if (!doFull) {
          hn0 = __float2half2_rn(omx.x - 8.f);
          hn1 = __float2half2_rn(omx.y - 8.f);
        }
      }
      if (doFull) {
        t0 = fmaxf(t0, __shfl_xor_sync(0xFFFFFFFFu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xFFFFFFFFu, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xFFFFFFFFu, t1, 2));
        const float n0 = __half2float(__float2half(fmaxf(omx.x, t0)));
        const float n1 = __half2float(__float2half(fmaxf(omx.y, t1)));
        if (tile == 0 || !__all_sync(0xFFFFFFFFu, omx.x == n0 && omx.y == n1)) {
          const float c0 = exp2f(omx.x - n0), c1 = exp2f(omx.y - n1);
          mxH[mt] = asU32(__floats2half2_rn(n0, n1));
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          lsum[mt][0] *= c0; lsum[mt][1] *= c1;
        }
        hn0 = __float2half2_rn(n0 - 8.f); hn1 = __float2half2_rn(n1 - 8.f);
      }

#pragma unroll
      for (int tk = 0; tk < 2; ++tk) {
        auto e = [&](int nt, int hr) {
          const __half2 d = __hsub2(asH2(sh[nt][hr]), hr ? hn1 : hn0);
          return e4m3x2(ex2h2(asU32(d)));
        };
        uint32_t pa[4];
        pa[0] = e(4 * tk, 0)     | (e(4 * tk + 1, 0) << 16);
        pa[1] = e(4 * tk, 1)     | (e(4 * tk + 1, 1) << 16);
        pa[2] = e(4 * tk + 2, 0) | (e(4 * tk + 3, 0) << 16);
        pa[3] = e(4 * tk + 2, 1) | (e(4 * tk + 3, 1) << 16);
        mma8f_lsum(lsum[mt][0], lsum[mt][1], pa, 0x38383838u, 0x38383838u);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          uint32_t vb[4];
          const int dim = et * 8 + (qm >> 1) * 8 + (lnL & 7);
          ldsm4A(vb, Vs + vOff(dim, tk * 2 + (qm & 1)));
          mma8f(o[mt][et], pa, vb[0], vb[1]);
          mma8f(o[mt][et + 1], pa, vb[2], vb[3]);
        }
      }
      asm volatile("" : "+f"(lsum[mt][0]), "+f"(o[mt][0][0]), "+f"(o[mt][3][3]) :: "memory");
    }
  }

  __syncthreads();
  uint32_t tidE;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidE));
  const int laneE = (int)(tidE & 31u), rgE = (int)(tidE >> 6), warpE = (int)((tidE >> 5) & 1u);
  const int gE = laneE >> 2, tigE = laneE & 3, WE = heads * D;
  unsigned perHeadE = (unsigned)((rows + RR - 1) / RR);
  asm volatile("" : "+r"(perHeadE));
  unsigned be, qte; swizzleBlock(sw, perHeadE, be, qte);
  const int he = (int)(be / perHeadE), q0e = (int)qte * BQ;
  const size_t rle = (size_t)(be % perHeadE) * RR + rgE;
  const bool liveE = rle < rows;
#if LF_GRID_QG_PACK
  const size_t qStrideE = qgPack ? (size_t)(3 * WE / 2) : (size_t)(4 * WE);
  const size_t gOffE = qgPack ? (size_t)(WE / 2) : (size_t)(3 * WE);
#else
  const size_t qStrideE = (size_t)(4 * WE);
  const size_t gOffE = (size_t)(3 * WE);
#endif
  const half* const base = qkvg + (rle * n) * qStrideE + he * D;
  uint8_t* const Es = smem + (size_t)(tidE >> 5) * EW;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float l0 = lsum[mt][0], l1 = lsum[mt][1];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tigE * 2;
#if LF_VSMOOTH_SM89
      const float2 vc = vCorr ? __ldg(reinterpret_cast<const float2*>(vCorr + he * 32 + e)) : make_float2(0.f, 0.f);
      *reinterpret_cast<float2*>(Es + gE * ES + e * 4) = make_float2(o[mt][et][0] / l0 + vc.x, o[mt][et][1] / l0 + vc.y);
      *reinterpret_cast<float2*>(Es + (gE + 8) * ES + e * 4) = make_float2(o[mt][et][2] / l1 + vc.x, o[mt][et][3] / l1 + vc.y);
#else
      *reinterpret_cast<float2*>(Es + gE * ES + e * 4) = make_float2(o[mt][et][0] / l0, o[mt][et][1] / l0);
      *reinterpret_cast<float2*>(Es + (gE + 8) * ES + e * 4) = make_float2(o[mt][et][2] / l1, o[mt][et][3] / l1);
#endif
    }
    __syncwarp();
#pragma unroll
    for (int u = laneE; u < 64; u += 32) {
      const int r = u >> 2, e = (u & 3) * 8, i = q0e + warpE * 16 * MT + mt * 16 + r;
      if (!liveE || i >= n) continue;
      const float4* const v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
      const float4 v0 = v[0], v1 = v[1];
      if constexpr (NOGATE) {
        auto pk = [](float x, float y) -> uint32_t { const half2 z = __floats2half2_rn(x, y); return *reinterpret_cast<const uint32_t*>(&z); };
        *reinterpret_cast<uint4*>(out + (rle * n + i) * (size_t)WE + he * D + e) =
            make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w), pk(v1.x, v1.y), pk(v1.z, v1.w));
      } else {
        const uint4 gt = *reinterpret_cast<const uint4*>(base + (size_t)i * qStrideE + gOffE + e);
        auto gated = [](float x, float y, uint32_t f) -> uint32_t {
          const float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
          const half2 z = __floats2half2_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
          return *reinterpret_cast<const uint32_t*>(&z);
        };
        *reinterpret_cast<uint4*>(out + (rle * n + i) * (size_t)WE + he * D + e) =
            make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw;
#if LF_GRID_QG_PACK
  (void)qgPack;
#endif
#if LF_VSMOOTH_SM89
  (void)vCorr;
#endif
#endif
}
#endif

// ============================================================================
// 2. FP16-PV Blocked-FW (--fp8 --approx): BQ=128, WARPS=2, MT=4, RR=8, SUB_M=1
//    96 KB SMEM (512t = 16 warps/SM, 128r, 0 B spills), cuts BOTH K+V & Bias 2.0x.
//    100% 0-ULP bit-exact to stock flash8hSm12K<2, 2, 4, 2, Q8, NOGATE>.
// ============================================================================
#if F8_ADA_DEV
template <bool Q8, bool NOGATE, bool OPT = (LF_FLASH8H_ADA_OPT != 0)>
__device__ __forceinline__ void
flash8hBfwBody(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
               const half* __restrict__ bias, int biasStride, half* __restrict__ out,
               int n, int NK, int heads, size_t rows, float scale, int sw, unsigned* __restrict__ pvOvf
#if LF_GRID_QG_PACK
               , bool qgPack
#endif
#if LF_VSMOOTH_SM89
               , const float* __restrict__ vCorr
#endif
               ) {
  (void)scale;
  constexpr int WARPS = 2, MT = 4, RR = RR_H16, D = 32, NT = 8;
  constexpr uint32_t SB = (uint32_t)(BQ * BK * 2 + 2 * RR * BK * 32);
  static_assert(2u * SB == SMEM_H16 && (size_t)(WARPS * RR) * 1024 <= SMEM_H16, "smem layout");
  extern __shared__ __align__(16) uint8_t f8hSm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const int rr = warp >> 1, wq = warp & 1, W = heads * D;
  const unsigned perHead = (unsigned)((rows + RR - 1) / RR);
  unsigned b, qt; swizzleBlock(sw, perHead, b, qt);
  const int h = (int)(b / perHead), q0 = (int)qt * BQ;
  const unsigned row0 = (b % perHead) * RR;
  const half* const biasH = bias + (size_t)h * n * biasStride;

  auto hRow = [&](unsigned x) -> size_t { return (size_t)(row0 + x) < rows ? (size_t)(row0 + x) : rows - 1; };
  // Keep row-base pointers 100% WARP-UNIFORM (UR regs -> 0 R-regs!)
  const int wgrp = warp >> 2;
  const uint8_t* const kRow0 = K8 + (hRow((unsigned)wgrp) * n) * (size_t)W + h * 32;
  const uint8_t* const kRow1 = K8 + (hRow((unsigned)(wgrp + 4)) * n) * (size_t)W + h * 32;
  const uint8_t* const vRow0 = Vt8 + (hRow((unsigned)wgrp) * W + h * 32) * (size_t)NK;
  const uint8_t* const vRow1 = Vt8 + (hRow((unsigned)(wgrp + 4)) * W + h * 32) * (size_t)NK;

#if LF_FLASH8H_ADA_OPT == 0
  auto load = [&](int j0, uint32_t S) {
    const int br0 = tid >> 3, bc = (tid & 7) * 8;
    const uint32_t bd0 = (uint32_t)(br0 * 128 + (((tid & 7) ^ (br0 & 7)) << 4));
    const bool bOk = (j0 + bc < n);
    const bool q0ok = (q0 + br0 < n) && bOk, q1ok = (q0 + br0 + 64 < n) && bOk;
    const half* const bp = biasH + (size_t)(q0 + br0) * biasStride + bc + j0;
    cp16A(S + bd0, q0ok ? bp : biasH, q0ok);
    cp16A(S + bd0 + (uint32_t)(64 * 128), q1ok ? bp + (size_t)64 * biasStride : biasH, q1ok);

    const int kc = tid & 1, kr = (tid >> 1) & 63, kx = warp >> 2;
    const int vc = tid & 3, vr = (tid >> 2) & 31;
    const uint32_t kd0 = (uint32_t)(BQ * 128 + kx * 2048 + kr * 32 + ((kc ^ ((kr >> 2) & 1)) << 4));
    const uint32_t vd0 = (uint32_t)(BQ * 128 + RR * 2048 + kx * 2048 + vr * 64 + ((vc ^ ((vr >> 1) & 3)) << 4));
    const bool kOk = (j0 + kr < n);
    const uint32_t kOffB = (uint32_t)(j0 + kr) * (uint32_t)W + (uint32_t)(kc * 16);
    const uint32_t vOffB = (uint32_t)vr * (uint32_t)NK + (uint32_t)(j0 + vc * 16);
    cp16A(S + kd0, kOk ? kRow0 + kOffB : K8, kOk);
    cp16A(S + kd0 + (uint32_t)(4 * 2048), kOk ? kRow1 + kOffB : K8, kOk);
    cp16A(S + vd0, vRow0 + vOffB, true);
    cp16A(S + vd0 + (uint32_t)(4 * 2048), vRow1 + vOffB, true);
    cpCommit();
  };
#endif
#if LF_FLASH8H_ADA_OPT >= 1 || LF_FLASH8_ADA_BFW_H16_80
  auto loadFull = [&](int j0, uint32_t S) {
    const int br0 = tid >> 3, bc = (tid & 7) * 8;
    const uint32_t bd0 = (uint32_t)(br0 * 128 + (((tid & 7) ^ (br0 & 7)) << 4));
    const bool q0ok = (q0 + br0 < n), q1ok = (q0 + br0 + 64 < n);
    const half* const bp = biasH + (size_t)(q0 + br0) * biasStride + bc + j0;
    cp16A(S + bd0, q0ok ? bp : biasH, q0ok);
    if (q0 + 64 < n) cp16A(S + bd0 + (uint32_t)(64 * 128), q1ok ? bp + (size_t)64 * biasStride : biasH, q1ok);

    const int kc = tid & 1, kr = (tid >> 1) & 63, kx = warp >> 2;
    const int vc = tid & 3, vr = (tid >> 2) & 31;
    const uint32_t kd0 = (uint32_t)(BQ * 128 + kx * 2048 + kr * 32 + ((kc ^ ((kr >> 2) & 1)) << 4));
    const uint32_t vd0 = (uint32_t)(BQ * 128 + RR * 2048 + kx * 2048 + vr * 64 + ((vc ^ ((vr >> 1) & 3)) << 4));
    const uint32_t kOffB = (uint32_t)(j0 + kr) * (uint32_t)W + (uint32_t)(kc * 16);
    const uint32_t vOffB = (uint32_t)vr * (uint32_t)NK + (uint32_t)(j0 + vc * 16);
    cp16Full(S + kd0, kRow0 + kOffB);
    cp16Full(S + kd0 + (uint32_t)(4 * 2048), kRow1 + kOffB);
    cp16Full(S + vd0, vRow0 + vOffB);
    cp16Full(S + vd0 + (uint32_t)(4 * 2048), vRow1 + vOffB);
    cpCommit();
  };
  auto loadLast = [&](int j0, uint32_t S) {
    const int br0 = tid >> 3, bc = (tid & 7) * 8;
    const uint32_t bd0 = (uint32_t)(br0 * 128 + (((tid & 7) ^ (br0 & 7)) << 4));
    const bool bOk = (j0 + bc < n);
    const bool q0ok = (q0 + br0 < n) && bOk, q1ok = (q0 + br0 + 64 < n) && bOk;
    const half* const bp = biasH + (size_t)(q0 + br0) * biasStride + bc + j0;
    cp16A(S + bd0, q0ok ? bp : biasH, q0ok);
    if (q0 + 64 < n) cp16A(S + bd0 + (uint32_t)(64 * 128), q1ok ? bp + (size_t)64 * biasStride : biasH, q1ok);

    const int kc = tid & 1, kr = (tid >> 1) & 63, kx = warp >> 2;
    const int vc = tid & 3, vr = (tid >> 2) & 31;
    const uint32_t kd0 = (uint32_t)(BQ * 128 + kx * 2048 + kr * 32 + ((kc ^ ((kr >> 2) & 1)) << 4));
    const uint32_t vd0 = (uint32_t)(BQ * 128 + RR * 2048 + kx * 2048 + vr * 64 + ((vc ^ ((vr >> 1) & 3)) << 4));
    const bool kOk = (j0 + kr < n);
    const uint32_t kOffB = (uint32_t)(j0 + kr) * (uint32_t)W + (uint32_t)(kc * 16);
    const uint32_t vOffB = (uint32_t)vr * (uint32_t)NK + (uint32_t)(j0 + vc * 16);
    cp16A(S + kd0, kOk ? kRow0 + kOffB : K8, kOk);
    cp16A(S + kd0 + (uint32_t)(4 * 2048), kOk ? kRow1 + kOffB : K8, kOk);
    cp16Full(S + vd0, vRow0 + vOffB);
    cp16Full(S + vd0 + (uint32_t)(4 * 2048), vRow1 + vOffB);
    cpCommit();
  };
#endif
  if constexpr (!OPT) {
#if LF_FLASH8H_ADA_OPT == 0
    load(0, su(f8hSm));
#endif
#if LF_FLASH8H_ADA_OPT >= 1 || LF_FLASH8_ADA_BFW_H16_80
    (void)loadFull; (void)loadLast;
#endif
  } else {
#if LF_FLASH8H_ADA_OPT == 0
    (void)load;
#endif
#if LF_FLASH8H_ADA_OPT >= 1 || LF_FLASH8_ADA_BFW_H16_80
    if (BK <= n) loadFull(0, su(f8hSm)); else loadLast(0, su(f8hSm));
#endif
  }

  uint32_t qa[MT][4], o[MT][4][2], lh[MT];
  __half2 mx[MT];
  {
    const size_t row = hRow((unsigned)rr);
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
#if LF_GRID_QG_PACK
      const size_t qStride = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (row * n + qi) * qStride) + h * 32 + e);
#else
      return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (row * n + qi) * (size_t)(4 * W)) + h * 32 + e);
#endif
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t); qa[m][1] = q4(qb + 8, 4 * t); qa[m][2] = q4(qb, 16 + 4 * t); qa[m][3] = q4(qb + 8, 16 + 4 * t);
      lh[m] = 0u; mx[m] = asH2(0xF800F800u);
#pragma unroll
      for (int d = 0; d < 4; ++d) o[m][d][0] = o[m][d][1] = 0u;
    }
  }

  if constexpr (!OPT) {
#if LF_FLASH8H_ADA_OPT == 0
  for (int j0 = 0; j0 < n; j0 += BK) {
    const bool last = (j0 + BK >= n);
    const uint32_t st = (uint32_t)((j0 >> 6) & 1);
    const uint32_t S = su(f8hSm) + st * SB;
    cpWait<0>(); __syncthreads();
    if (!last) load(j0 + BK, su(f8hSm) + (st ^ 1u) * SB);
    asm volatile("" ::: "memory");
    if (q0 + wq * 64 >= n) continue;

    const uint32_t kLane = (uint32_t)((((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4));
    const uint32_t bRowOff = (uint32_t)((wq * 64 + l7 + ((lane >> 3) & 1) * 8) * 128);
    const uint32_t Ks = S + (uint32_t)(BQ * 128 + rr * 2048) + kLane;
    const uint32_t Vs = S + (uint32_t)(BQ * 128 + (RR + rr) * 2048);

#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m > 0) asm volatile("" ::: "memory");
      uint32_t s[NT][2];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t kb[4];
        ldsm4A(kb, Ks + (uint32_t)(np * 512));
        const uint32_t bSw = (uint32_t)(((np * 2 + (lane >> 4)) ^ l7) << 4);
        uint32_t r4[4];
        ldsm4A(r4, S + bRowOff + (uint32_t)(m * 2048) + bSw);
        s[np * 2][0] = r4[0];     s[np * 2][1] = r4[1];
        s[np * 2 + 1][0] = r4[2]; s[np * 2 + 1][1] = r4[3];
        mma8h(s[np * 2], qa[m], kb[0], kb[1]);
        mma8h(s[np * 2 + 1], qa[m], kb[2], kb[3]);
      }
      if (last) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            if (kk >= n) s[nt][r] = 0xFC00FC00u;
            else if (kk + 1 >= n) s[nt][r] = (s[nt][r] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
      {
        uint32_t a = s[0][0], b2 = s[0][1];
#pragma unroll
        for (int nt = 1; nt < NT; ++nt) { a = maxU(a, s[nt][0]); b2 = maxU(b2, s[nt][1]); }
        uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
        const bool need = (j0 == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
        if (__any_sync(0xFFFFFFFFu, need)) {
          bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
          bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
          const __half2 nm = __hmax2(mx[m], asH2(bm));
          const uint32_t sc = (j0 == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
          mx[m] = nm;
          lh[m] = mulU(lh[m], sc);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
      auto exp2E4 = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
        return e4m3x2(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp))))) |
               (e4m3x2(ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp))))) << 16);
      };
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
        uint32_t pa[4];
#pragma unroll
        for (int x = 0; x < 4; ++x)
          pa[x] = exp2E4(s[kt * 4 + (x & 2)][x & 1], s[kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
        mma8h_lsum(lh[m], pa);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int r = et * 8 + (mi >> 1) * 8 + l7, c = kt * 2 + (mi & 1);
          uint32_t vb[4];
          ldsm4A(vb, Vs + (uint32_t)(r * BK + ((c ^ ((r >> 1) & 3)) << 4)));
          mma8h(o[m][et], pa, vb[0], vb[1]);
          mma8h(o[m][et + 1], pa, vb[2], vb[3]);
        }
      }
      if (!last) {
        uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
        for (int d = 1; d < 4; ++d) { om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu); om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu); }
        const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
        const uint32_t kf = asU32(__hmax2(__hgt2(asH2(lh[m]), asH2(0x60006000u)), __hgt2(asH2(om), asH2(0x70007000u))));
        if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
          uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
          kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
          mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
          const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
          lh[m] = mulU(lh[m], sc);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
      asm volatile("" : "+r"(lh[m]), "+r"(o[m][0][0]), "+r"(o[m][3][1]) :: "memory");
    }
  }
#endif
  } else {
#if LF_FLASH8H_ADA_OPT >= 1 || LF_FLASH8_ADA_BFW_H16_80
  auto doMaxRescale = [&](int m, int j0, uint32_t (&s)[NT][2]) {
    uint32_t a = s[0][0], b2 = s[0][1];
#pragma unroll
    for (int nt = 1; nt < NT; ++nt) { a = maxU(a, s[nt][0]); b2 = maxU(b2, s[nt][1]); }
    uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
    const bool need = (j0 == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
    if (__any_sync(0xFFFFFFFFu, need)) {
      bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
      bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
      const __half2 nm = __hmax2(mx[m], asH2(bm));
      const uint32_t sc = (j0 == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
      mx[m] = nm;
      lh[m] = mulU(lh[m], sc);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
        for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
      }
    }
  };
  auto doOvf1 = [&](int m) {
    uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
    for (int d = 1; d < 4; ++d) { om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu); om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu); }
    const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
    const uint32_t kf = asU32(__hmax2(__hgt2(asH2(lh[m]), asH2(0x60006000u)), __hgt2(asH2(om), asH2(0x70007000u))));
    if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
      uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
      kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
      mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
      const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
      lh[m] = mulU(lh[m], sc);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
        for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
      }
    }
  };
  auto exp2E4x4 = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
    return e4m3x4(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp)))),
                  ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp)))));
  };
  auto runTile = [&](int j0, auto lastTag) {
    constexpr bool LAST = decltype(lastTag)::value;
    const uint32_t st = (uint32_t)((j0 >> 6) & 1);
    const uint32_t S = su(f8hSm) + st * SB;
    cpWait<0>(); __syncthreads();
    if constexpr (!LAST) {
      const uint32_t nxtS = su(f8hSm) + (st ^ 1u) * SB;
      if (j0 + 2 * BK <= n) loadFull(j0 + BK, nxtS);
      else                  loadLast(j0 + BK, nxtS);
    }
    asm volatile("" ::: "memory");
    if (q0 + wq * 64 >= n) return;

    const int liveK = n - j0;
    const uint32_t kLane = (uint32_t)((((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4));
    const uint32_t bRowOff = (uint32_t)((wq * 64 + l7 + ((lane >> 3) & 1) * 8) * 128);
    const uint32_t Ks = S + (uint32_t)(BQ * 128 + rr * 2048) + kLane;
    const uint32_t Vs = S + (uint32_t)(BQ * 128 + (RR + rr) * 2048);

#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m > 0) asm volatile("" ::: "memory");
      uint32_t s[NT][2];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const uint32_t bSw = (uint32_t)(((np * 2 + (lane >> 4)) ^ l7) << 4);
        uint32_t r4[4];
        ldsm4A(r4, S + bRowOff + (uint32_t)(m * 2048) + bSw);
        s[np * 2][0] = r4[0]; s[np * 2][1] = r4[1];
        s[np * 2 + 1][0] = r4[2]; s[np * 2 + 1][1] = r4[3];
      }
      uint32_t kbCur[4];
      if constexpr (!LAST) {
        ldsm4A(kbCur, Ks);
      }
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        if constexpr (LAST) {
          if (np * 16 >= liveK) {
            s[np * 2][0] = s[np * 2][1] = s[np * 2 + 1][0] = s[np * 2 + 1][1] = 0xFC00FC00u;
            continue;
          }
          ldsm4A(kbCur, Ks + (uint32_t)(np * 512));
          mma8h(s[np * 2], qa[m], kbCur[0], kbCur[1]);
          if ((np * 2 + 1) * 8 >= liveK) s[np * 2 + 1][0] = s[np * 2 + 1][1] = 0xFC00FC00u;
          else mma8h(s[np * 2 + 1], qa[m], kbCur[2], kbCur[3]);
        } else {
          uint32_t kbNxt[4];
          if (np + 1 < 4) ldsm4A(kbNxt, Ks + (uint32_t)((np + 1) * 512));
          mma8h(s[np * 2], qa[m], kbCur[0], kbCur[1]);
          mma8h(s[np * 2 + 1], qa[m], kbCur[2], kbCur[3]);
          if (np + 1 < 4) { kbCur[0] = kbNxt[0]; kbCur[1] = kbNxt[1]; kbCur[2] = kbNxt[2]; kbCur[3] = kbNxt[3]; }
        }
      }
      if constexpr (LAST) {
        if (liveK < BK) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              if (kk >= n) s[nt][r] = 0xFC00FC00u;
              else if (kk + 1 >= n) s[nt][r] = (s[nt][r] & 0xFFFFu) | 0xFC000000u;
            }
          }
        }
      }
      doMaxRescale(m, j0, s);
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        if constexpr (LAST) {
          if (kt * 32 >= liveK) continue;
        }
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
        uint32_t pa[4];
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          if constexpr (LAST) {
            pa[x] = ((kt * 4 + (x & 2)) * 8 >= liveK)
                        ? 0u
                        : exp2E4x4(s[kt * 4 + (x & 2)][x & 1], s[kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
          } else {
            pa[x] = exp2E4x4(s[kt * 4 + (x & 2)][x & 1], s[kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
          }
        }
        uint32_t vb0[4], vb1[4];
        const int r0v = (mi >> 1) * 8 + l7, cV = kt * 2 + (mi & 1);
        const int r1v = 16 + r0v;
        ldsm4A(vb0, Vs + (uint32_t)(r0v * BK + ((cV ^ ((r0v >> 1) & 3)) << 4)));
        mma8h_lsum(lh[m], pa);
        ldsm4A(vb1, Vs + (uint32_t)(r1v * BK + ((cV ^ ((r1v >> 1) & 3)) << 4)));
        mma8h(o[m][0], pa, vb0[0], vb0[1]);
        mma8h(o[m][1], pa, vb0[2], vb0[3]);
        mma8h(o[m][2], pa, vb1[0], vb1[1]);
        mma8h(o[m][3], pa, vb1[2], vb1[3]);
      }
      if constexpr (!LAST) {
        doOvf1(m);
      }
      asm volatile("" : "+r"(lh[m]), "+r"(o[m][0][0]), "+r"(o[m][3][1]) :: "memory");
    }
  };
  {
    int j0 = 0;
    for (; j0 + BK < n; j0 += BK) runTile(j0, std::false_type{});
    runTile(j0, std::true_type{});
  }
#endif
  }

  __syncthreads();
  uint32_t tidE;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidE));
  const int laneE = (int)(tidE & 31u), warpE = (int)(tidE >> 5);
  const int gE = laneE >> 2, tE = laneE & 3, rrE = warpE >> 1, wqE = warpE & 1, WE = heads * D;
  unsigned perHeadE = (unsigned)((rows + RR - 1) / RR);
  asm volatile("" : "+r"(perHeadE));
  unsigned be, qte; swizzleBlock(sw, perHeadE, be, qte);
  const int he = (int)(be / perHeadE), q0e = (int)qte * BQ;
  const size_t row = (size_t)(be % perHeadE) * RR + rrE;
  if (row >= rows || q0e + wqE * 64 >= n) return;
  uint8_t* const Os = f8hSm + (size_t)warpE * 1024;
  auto gate = [&](uint32_t v, uint32_t gt) -> uint32_t {
    const float2 a = __half22float2(asH2(v)), f = __half22float2(asH2(gt));
    return asU32(__floats2half2_rn(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y))));
  };
  uint32_t bad = 0u;
#if LF_VSMOOTH_SM89
  float2 vc[4] = {};
  if (vCorr) {
#pragma unroll
    for (int d = 0; d < 4; ++d)
      vc[d] = __ldg(reinterpret_cast<const float2*>(vCorr + he * 32 + d * 8 + tE * 2));
  }
#endif
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float2 lf = __half22float2(asH2(lh[m]));
    const float inv0 = ((lh[m] & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / lf.x);
    const float inv1 = ((lh[m] & 0x7C000000u) == 0x7C000000u) ? __int_as_float(0x7FC00000) : (1.f / lf.y);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const float2 ov0 = __half22float2(asH2(o[m][d][0]));
      const float2 ov1 = __half22float2(asH2(o[m][d][1]));
#if LF_VSMOOTH_SM89
      *reinterpret_cast<uint32_t*>(Os + gE * 64 + d * 16 + tE * 4) =
          asU32(__floats2half2_rn(fmaf(ov0.x, inv0, vc[d].x), fmaf(ov0.y, inv0, vc[d].y)));
      *reinterpret_cast<uint32_t*>(Os + (gE + 8) * 64 + d * 16 + tE * 4) =
          asU32(__floats2half2_rn(fmaf(ov1.x, inv1, vc[d].x), fmaf(ov1.y, inv1, vc[d].y)));
#else
      *reinterpret_cast<uint32_t*>(Os + gE * 64 + d * 16 + tE * 4) = asU32(__floats2half2_rn(ov0.x * inv0, ov0.y * inv0));
      *reinterpret_cast<uint32_t*>(Os + (gE + 8) * 64 + d * 16 + tE * 4) = asU32(__floats2half2_rn(ov1.x * inv1, ov1.y * inv1));
#endif
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = laneE + 32 * i, rw = idx >> 2, c = idx & 3, q = q0e + (wqE * MT + m) * 16 + rw;
      if (q < n) {
        uint4 v = *reinterpret_cast<const uint4*>(Os + rw * 64 + c * 16);
        bad |= ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) | ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
               ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) | ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
        if constexpr (!NOGATE) {
#if LF_GRID_QG_PACK
          const size_t qStrideE = (Q8 && qgPack) ? (size_t)(3 * WE / 2) : (size_t)(4 * WE);
          const size_t gOffE = (Q8 && qgPack) ? (size_t)(WE / 2) : (size_t)(3 * WE);
          const uint4 gt = *reinterpret_cast<const uint4*>(qkvg + ((row * n + q) * qStrideE) + gOffE + he * 32 + c * 8);
#else
          const uint4 gt = *reinterpret_cast<const uint4*>(qkvg + ((row * n + q) * (size_t)(4 * WE)) + 3 * WE + he * 32 + c * 8);
#endif
          v.x = gate(v.x, gt.x); v.y = gate(v.y, gt.y); v.z = gate(v.z, gt.z); v.w = gate(v.w, gt.w);
        }
        *reinterpret_cast<uint4*>(out + ((row * n + q) * (size_t)WE) + he * 32 + c * 8) = v;
      }
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && laneE == 0 && pvOvf) atomicExch(pvOvf, 1u);
}
#endif

#if F8H_SM12_DEV
template <bool Q8, bool NOGATE>
__device__ __forceinline__ void
flash8hBfwSm12Body(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                   const half* __restrict__ bias, int biasStride, half* __restrict__ out,
                   int n, int NK, int heads, size_t rows, float scale, int sw, unsigned* __restrict__ pvOvf
#if LF_GRID_QG_PACK
                   , bool qgPack
#endif
#if LF_VSMOOTH_SM89
                   , const float* __restrict__ vCorr
#endif
                   ) {
  constexpr int WARPS = 2, MT = 4, RR = RR_H16, D = 32, NT = 8;
  constexpr uint32_t SB = (uint32_t)(BQ * BK * 2 + 2 * RR * BK * 32);
  static_assert(2u * SB == SMEM_H16 && (size_t)(WARPS * RR) * 1024 <= SMEM_H16, "smem layout");
  extern __shared__ __align__(16) uint8_t f8hSm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const int rr = warp >> 1, wq = warp & 1, W = heads * D;
  const unsigned perHead = (unsigned)((rows + RR - 1) / RR);
  unsigned b, qt; swizzleBlock(sw, perHead, b, qt);
  const int h = (int)(b / perHead), q0 = (int)qt * BQ;
  const unsigned row0 = (b % perHead) * RR;
  const half* const biasH = bias + (size_t)h * n * biasStride;

  auto hRow = [&](unsigned x) -> size_t { return (size_t)(row0 + x) < rows ? (size_t)(row0 + x) : rows - 1; };
  // Keep row-base pointers 100% WARP-UNIFORM (UR regs -> 0 R-regs!)
  const int wgrp = warp >> 2;
  const uint8_t* const kRow0 = K8 + (hRow((unsigned)wgrp) * n) * (size_t)W + h * 32;
  const uint8_t* const kRow1 = K8 + (hRow((unsigned)(wgrp + 4)) * n) * (size_t)W + h * 32;
  const uint8_t* const vRow0 = Vt8 + (hRow((unsigned)wgrp) * W + h * 32) * (size_t)NK;
  const uint8_t* const vRow1 = Vt8 + (hRow((unsigned)(wgrp + 4)) * W + h * 32) * (size_t)NK;

  auto loadFull = [&](int j0, uint32_t S) {
    const int br0 = tid >> 3, bc = (tid & 7) * 8;
    const uint32_t bd0 = (uint32_t)(br0 * 128 + (((tid & 7) ^ (br0 & 7)) << 4));
    const bool q0ok = (q0 + br0 < n), q1ok = (q0 + br0 + 64 < n);
    const half* const bp = biasH + (size_t)(q0 + br0) * biasStride + bc + j0;
    cp16A(S + bd0, q0ok ? bp : biasH, q0ok);
    if (q0 + 64 < n) cp16A(S + bd0 + (uint32_t)(64 * 128), q1ok ? bp + (size_t)64 * biasStride : biasH, q1ok);

    const int kc = tid & 1, kr = (tid >> 1) & 63, kx = warp >> 2;
    const int vc = tid & 3, vr = (tid >> 2) & 31;
    const uint32_t kd0 = (uint32_t)(BQ * 128 + kx * 2048 + kr * 32 + ((kc ^ ((kr >> 2) & 1)) << 4));
    const uint32_t vd0 = (uint32_t)(BQ * 128 + RR * 2048 + kx * 2048 + vr * 64 + ((vc ^ ((vr >> 1) & 3)) << 4));
    const uint32_t kOffB = (uint32_t)(j0 + kr) * (uint32_t)W + (uint32_t)(kc * 16);
    const uint32_t vOffB = (uint32_t)vr * (uint32_t)NK + (uint32_t)(j0 + vc * 16);
    cp16Full(S + kd0, kRow0 + kOffB);
    cp16Full(S + kd0 + (uint32_t)(4 * 2048), kRow1 + kOffB);
    cp16Full(S + vd0, vRow0 + vOffB);
    cp16Full(S + vd0 + (uint32_t)(4 * 2048), vRow1 + vOffB);
    cpCommit();
  };
  auto loadLast = [&](int j0, uint32_t S) {
    const int br0 = tid >> 3, bc = (tid & 7) * 8;
    const uint32_t bd0 = (uint32_t)(br0 * 128 + (((tid & 7) ^ (br0 & 7)) << 4));
    const bool bOk = (j0 + bc < n);
    const bool q0ok = (q0 + br0 < n) && bOk, q1ok = (q0 + br0 + 64 < n) && bOk;
    const half* const bp = biasH + (size_t)(q0 + br0) * biasStride + bc + j0;
    cp16A(S + bd0, q0ok ? bp : biasH, q0ok);
    if (q0 + 64 < n) cp16A(S + bd0 + (uint32_t)(64 * 128), q1ok ? bp + (size_t)64 * biasStride : biasH, q1ok);

    const int kc = tid & 1, kr = (tid >> 1) & 63, kx = warp >> 2;
    const int vc = tid & 3, vr = (tid >> 2) & 31;
    const uint32_t kd0 = (uint32_t)(BQ * 128 + kx * 2048 + kr * 32 + ((kc ^ ((kr >> 2) & 1)) << 4));
    const uint32_t vd0 = (uint32_t)(BQ * 128 + RR * 2048 + kx * 2048 + vr * 64 + ((vc ^ ((vr >> 1) & 3)) << 4));
    const bool kOk = (j0 + kr < n);
    const uint32_t kOffB = (uint32_t)(j0 + kr) * (uint32_t)W + (uint32_t)(kc * 16);
    const uint32_t vOffB = (uint32_t)vr * (uint32_t)NK + (uint32_t)(j0 + vc * 16);
    cp16A(S + kd0, kOk ? kRow0 + kOffB : K8, kOk);
    cp16A(S + kd0 + (uint32_t)(4 * 2048), kOk ? kRow1 + kOffB : K8, kOk);
    cp16Full(S + vd0, vRow0 + vOffB);
    cp16Full(S + vd0 + (uint32_t)(4 * 2048), vRow1 + vOffB);
    cpCommit();
  };
  if (BK <= n) loadFull(0, su(f8hSm)); else loadLast(0, su(f8hSm));

  uint32_t qa[MT][4], o[MT][4][2], lh[MT];
  __half2 mx[MT];
  {
    const size_t row = hRow((unsigned)rr);
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
      if constexpr (Q8) {
        (void)scale;
#if LF_GRID_QG_PACK
        const size_t qStride = qgPack ? (size_t)(3 * W / 2) : (size_t)(4 * W);
        return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (row * n + qi) * qStride) + h * 32 + e);
#else
        return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (row * n + qi) * (size_t)(4 * W)) + h * 32 + e);
#endif
      } else {
#if LF_GRID_QG_PACK
        (void)qgPack;
#endif
        constexpr float LOG2E_F = 1.4426950408889634f;
        const float qs = scale * LOG2E_F;
        const uint2 w2 = *reinterpret_cast<const uint2*>(qkvg + ((row * n + qi) * (size_t)(4 * W)) + h * 32 + e);
        const float2 a = __half22float2(asH2(w2.x));
        const float2 c = __half22float2(asH2(w2.y));
        const __half2 lo = __floats2half2_rn(a.x * qs, a.y * qs);
        const __half2 hi = __floats2half2_rn(c.x * qs, c.y * qs);
        return e4m3x4(asU32(lo), asU32(hi));
      }
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t); qa[m][1] = q4(qb + 8, 4 * t); qa[m][2] = q4(qb, 16 + 4 * t); qa[m][3] = q4(qb + 8, 16 + 4 * t);
      lh[m] = 0u; mx[m] = asH2(0xF800F800u);
#pragma unroll
      for (int d = 0; d < 4; ++d) o[m][d][0] = o[m][d][1] = 0u;
    }
  }

  auto runTile = [&](int j0, auto lastTag) {
    constexpr bool LAST = decltype(lastTag)::value;
    const uint32_t st = (uint32_t)((j0 >> 6) & 1);
    const uint32_t S = su(f8hSm) + st * SB;
    cpWait<0>(); __syncthreads();
    if constexpr (!LAST) {
      const uint32_t nxtS = su(f8hSm) + (st ^ 1u) * SB;
      if (j0 + 2 * BK <= n) loadFull(j0 + BK, nxtS);
      else                  loadLast(j0 + BK, nxtS);
    }
    asm volatile("" ::: "memory");
    if (q0 + wq * 64 >= n) return;

    const int liveK = n - j0;
    const uint32_t kLane = (uint32_t)((((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4));
    const uint32_t bRowOff = (uint32_t)((wq * 64 + l7 + ((lane >> 3) & 1) * 8) * 128);
    const uint32_t Ks = S + (uint32_t)(BQ * 128 + rr * 2048) + kLane;
    const uint32_t Vs = S + (uint32_t)(BQ * 128 + (RR + rr) * 2048);

#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m > 0) asm volatile("" ::: "memory");
      uint32_t s[NT][2];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        if constexpr (LAST) {
          if (np * 16 >= liveK) {
            s[np * 2][0] = s[np * 2][1] = 0xFC00FC00u;
            s[np * 2 + 1][0] = s[np * 2 + 1][1] = 0xFC00FC00u;
            continue;
          }
        }
        uint32_t kb[4], r4[4];
        ldsm4A(kb, Ks + (uint32_t)(np * 512));
        const uint32_t bSw = (uint32_t)(((np * 2 + (lane >> 4)) ^ l7) << 4);
        ldsm4A(r4, S + bRowOff + (uint32_t)(m * 2048) + bSw);
        s[np * 2][0] = r4[0]; s[np * 2][1] = r4[1];
        mma8h(s[np * 2], qa[m], kb[0], kb[1]);
        if constexpr (LAST) {
          if ((np * 2 + 1) * 8 >= liveK) {
            s[np * 2 + 1][0] = s[np * 2 + 1][1] = 0xFC00FC00u;
          } else {
            s[np * 2 + 1][0] = r4[2]; s[np * 2 + 1][1] = r4[3];
            mma8h(s[np * 2 + 1], qa[m], kb[2], kb[3]);
          }
        } else {
          s[np * 2 + 1][0] = r4[2]; s[np * 2 + 1][1] = r4[3];
          mma8h(s[np * 2 + 1], qa[m], kb[2], kb[3]);
        }
      }
      if constexpr (LAST) {
        if (liveK < BK) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              if (kk >= n) s[nt][r] = 0xFC00FC00u;
              else if (kk + 1 >= n) s[nt][r] = (s[nt][r] & 0xFFFFu) | 0xFC000000u;
            }
          }
        }
      }
      {
        uint32_t a = s[0][0], b2 = s[0][1];
#pragma unroll
        for (int nt = 1; nt < NT; ++nt) { a = maxU(a, s[nt][0]); b2 = maxU(b2, s[nt][1]); }
        uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
        const bool need = (j0 == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
        if (__any_sync(0xFFFFFFFFu, need)) {
          bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
          bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
          const __half2 nm = __hmax2(mx[m], asH2(bm));
          const uint32_t sc = (j0 == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
          mx[m] = nm;
          lh[m] = mulU(lh[m], sc);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
      auto exp2E4 = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
        return e4m3x4(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp)))),
                      ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp)))));
      };
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        if constexpr (LAST) {
          if (kt * 32 >= liveK) continue;
        }
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
        uint32_t pa[4];
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          if constexpr (LAST) {
            pa[x] = ((kt * 4 + (x & 2)) * 8 >= liveK)
                        ? 0u
                        : exp2E4(s[kt * 4 + (x & 2)][x & 1], s[kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
          } else {
            pa[x] = exp2E4(s[kt * 4 + (x & 2)][x & 1], s[kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
          }
        }
        mma8h_lsum(lh[m], pa);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int r = et * 8 + (mi >> 1) * 8 + l7, c = kt * 2 + (mi & 1);
          uint32_t vb[4];
          ldsm4A(vb, Vs + (uint32_t)(r * BK + ((c ^ ((r >> 1) & 3)) << 4)));
          mma8h(o[m][et], pa, vb[0], vb[1]);
          mma8h(o[m][et + 1], pa, vb[2], vb[3]);
        }
      }
      if constexpr (!LAST) {
        uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
        for (int d = 1; d < 4; ++d) { om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu); om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu); }
        const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
        const uint32_t kf = asU32(__hmax2(__hgt2(asH2(lh[m]), asH2(0x60006000u)), __hgt2(asH2(om), asH2(0x70007000u))));
        if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
          uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
          kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
          mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
          const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
          lh[m] = mulU(lh[m], sc);
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
      asm volatile("" : "+r"(lh[m]), "+r"(o[m][0][0]), "+r"(o[m][3][1]) :: "memory");
    }
  };
  {
    int j0 = 0;
    for (; j0 + BK < n; j0 += BK) runTile(j0, std::false_type{});
    runTile(j0, std::true_type{});
  }

  __syncthreads();
  asm volatile("" : "+r"(n));
  if constexpr (!NOGATE) { asm volatile("" : "+l"(qkvg), "+r"(heads)); }
  uint32_t tidE;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidE));
  const int laneE = (int)(tidE & 31u), warpE = (int)(tidE >> 5);
  const int gE = laneE >> 2, tE = laneE & 3, rrE = warpE >> 1, wqE = warpE & 1, WE = heads * D;
  unsigned perHeadE = (unsigned)((rows + RR - 1) / RR);
  asm volatile("" : "+r"(perHeadE));
  unsigned be, qte; swizzleBlock(sw, perHeadE, be, qte);
  const int he = (int)(be / perHeadE), q0e = (int)qte * BQ;
  const size_t row = (size_t)(be % perHeadE) * RR + rrE;
  if (row >= rows || q0e + wqE * 64 >= n) return;
  uint8_t* const Os = f8hSm + (size_t)warpE * 1024;
  const int oSwz = (gE >> 1) & 3;
  auto gate = [&](uint32_t v, uint32_t gt) -> uint32_t {
    const float2 a = __half22float2(asH2(v)), f = __half22float2(asH2(gt));
    return asU32(__floats2half2_rn(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y))));
  };
  uint32_t bad = 0u;
#if LF_VSMOOTH_SM89
  float2 vc[4] = {};
  if (vCorr) {
#pragma unroll
    for (int d = 0; d < 4; ++d)
      vc[d] = __ldg(reinterpret_cast<const float2*>(vCorr + he * 32 + d * 8 + tE * 2));
  }
#endif
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    const float2 lf = __half22float2(asH2(lh[m]));
    const float inv0 = ((lh[m] & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / lf.x);
    const float inv1 = ((lh[m] & 0x7C000000u) == 0x7C000000u) ? __int_as_float(0x7FC00000) : (1.f / lf.y);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const float2 ov0 = __half22float2(asH2(o[m][d][0]));
      const float2 ov1 = __half22float2(asH2(o[m][d][1]));
      const int dOff = ((d ^ oSwz) << 4) + tE * 4;
#if LF_VSMOOTH_SM89
      *reinterpret_cast<uint32_t*>(Os + gE * 64 + dOff) =
          asU32(__floats2half2_rn(fmaf(ov0.x, inv0, vc[d].x), fmaf(ov0.y, inv0, vc[d].y)));
      *reinterpret_cast<uint32_t*>(Os + (gE + 8) * 64 + dOff) =
          asU32(__floats2half2_rn(fmaf(ov1.x, inv1, vc[d].x), fmaf(ov1.y, inv1, vc[d].y)));
#else
      *reinterpret_cast<uint32_t*>(Os + gE * 64 + dOff) = asU32(__floats2half2_rn(ov0.x * inv0, ov0.y * inv0));
      *reinterpret_cast<uint32_t*>(Os + (gE + 8) * 64 + dOff) = asU32(__floats2half2_rn(ov1.x * inv1, ov1.y * inv1));
#endif
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = laneE + 32 * i, rw = idx >> 2, c = idx & 3, q = q0e + (wqE * MT + m) * 16 + rw;
      if (q < n) {
        uint4 v = *reinterpret_cast<const uint4*>(Os + rw * 64 + ((c ^ oSwz) << 4));
        bad |= ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) | ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
               ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) | ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
        if constexpr (!NOGATE) {
#if LF_GRID_QG_PACK
          const size_t qStrideE = (Q8 && qgPack) ? (size_t)(3 * WE / 2) : (size_t)(4 * WE);
          const size_t gOffE = (Q8 && qgPack) ? (size_t)(WE / 2) : (size_t)(3 * WE);
          const uint4 gt = *reinterpret_cast<const uint4*>(qkvg + ((row * n + q) * qStrideE) + gOffE + he * 32 + c * 8);
#else
          const uint4 gt = *reinterpret_cast<const uint4*>(qkvg + ((row * n + q) * (size_t)(4 * WE)) + 3 * WE + he * 32 + c * 8);
#endif
          v.x = gate(v.x, gt.x); v.y = gate(v.y, gt.y); v.z = gate(v.z, gt.z); v.w = gate(v.w, gt.w);
        }
        *reinterpret_cast<uint4*>(out + ((row * n + q) * (size_t)WE) + he * 32 + c * 8) = v;
      }
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && laneE == 0 && pvOvf) atomicExch(pvOvf, 1u);
}
#endif

#if LF_FLASH8_ADA_BFW
template <bool NOGATE>
__global__ void __launch_bounds__(512, 1)
flash8hBfwK(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
            const half* __restrict__ bias, int biasStride, half* __restrict__ out,
            int n, int NK, int heads, size_t rows, int sw, unsigned* __restrict__ pvOvf
#if LF_GRID_QG_PACK
            , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
            , const float* __restrict__ vCorr = nullptr
#endif
            ) {
#if F8_ADA_DEV
  flash8hBfwBody<true, NOGATE>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, 0.f, sw, pvOvf
#if LF_GRID_QG_PACK
      , qgPack
#endif
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)pvOvf;
#if LF_GRID_QG_PACK
  (void)qgPack;
#endif
#if LF_VSMOOTH_SM89
  (void)vCorr;
#endif
#endif
}

#if LF_FLASH8_ADA_BFW_H16_80 && !LF_FLASH8H_ADA_OPT
template <bool NOGATE>
__global__ void __launch_bounds__(512, 1)
flash8hBfwOptK(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
               const half* __restrict__ bias, int biasStride, half* __restrict__ out,
               int n, int NK, int heads, size_t rows, int sw, unsigned* __restrict__ pvOvf
#if LF_GRID_QG_PACK
               , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
               , const float* __restrict__ vCorr = nullptr
#endif
               ) {
#if F8_ADA_DEV
  flash8hBfwBody<true, NOGATE, true>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, 0.f, sw, pvOvf
#if LF_GRID_QG_PACK
      , qgPack
#endif
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)pvOvf;
#if LF_GRID_QG_PACK
  (void)qgPack;
#endif
#if LF_VSMOOTH_SM89
  (void)vCorr;
#endif
#endif
}

bool readyH16Opt() {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
  int dev = 0, maj = 0, min = 0, sms = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 8 || min != 9 || sms != 80 || (size_t)maxSmem < SMEM_H16) return false;
  const auto one = [](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (a.binaryVersion == 89 && a.ptxVersion >= 89 && a.numRegs > 4 &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_H16) == cudaSuccess)
      return true;
    (void)cudaGetLastError();
    return false;
  };
  return one(flash8hBfwOptK<false>) && one(flash8hBfwOptK<true>);
#else
  return false;
#endif
}
#endif

bool readyFp32() {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
  const auto one = [](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (a.binaryVersion == 89 && a.ptxVersion >= 89 && a.numRegs > 4 &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_FP32) == cudaSuccess)
      return true;
    (void)cudaGetLastError();
    return false;
  };
  return one(flash8BfwFp32K<false, false>) && one(flash8BfwFp32K<true, false>) &&
         one(flash8BfwFp32K<false, true>)  && one(flash8BfwFp32K<true, true>);
#else
  return false;
#endif
}

bool readyH16() {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
  const auto one = [](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (a.binaryVersion == 89 && a.ptxVersion >= 89 && a.numRegs > 4 &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_H16) == cudaSuccess)
      return true;
    (void)cudaGetLastError();
    return false;
  };
  return one(flash8hBfwK<false>) && one(flash8hBfwK<true>);
#else
  return false;
#endif
}

void launchFp32(bool spec, bool nogate,
                const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
                half* out, int n, int NK, int heads, size_t rows, int sw, cudaStream_t stream
#if LF_GRID_QG_PACK
                , bool qgPack
#endif
#if LF_VSMOOTH_SM89
                , const float* vCorr
#endif
                ) {
  dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((rows + RR_FP32 - 1) / RR_FP32) * (size_t)heads));
#if LF_GRID_QG_PACK
  if (!nogate) {
    if (spec) flash8BfwFp32K<true,  false><<<grid, 384, SMEM_FP32, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    else      flash8BfwFp32K<false, false><<<grid, 384, SMEM_FP32, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
  } else {
    if (spec) flash8BfwFp32K<true,  true><<<grid, 384, SMEM_FP32, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    else      flash8BfwFp32K<false, true><<<grid, 384, SMEM_FP32, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, qgPack
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
  }
#else
  if (!nogate) {
    if (spec) flash8BfwFp32K<true,  false><<<grid, 384, SMEM_FP32, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    else      flash8BfwFp32K<false, false><<<grid, 384, SMEM_FP32, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
  } else {
    if (spec) flash8BfwFp32K<true,  true><<<grid, 384, SMEM_FP32, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    else      flash8BfwFp32K<false, true><<<grid, 384, SMEM_FP32, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
  }
#endif
}

void launchH16(bool nogate,
               const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
               half* out, int n, int NK, int heads, size_t rows, int sw, unsigned* pvOvf, cudaStream_t stream
#if LF_GRID_QG_PACK
               , bool qgPack
#endif
#if LF_VSMOOTH_SM89
               , const float* vCorr
#endif
               ) {
  dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((rows + RR_H16 - 1) / RR_H16) * (size_t)heads));
#if LF_GRID_QG_PACK
  if (nogate) flash8hBfwK<true> <<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf, qgPack
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
  else        flash8hBfwK<false><<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf, qgPack
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
#else
  if (nogate) flash8hBfwK<true> <<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
  else        flash8hBfwK<false><<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
#endif
}
#if LF_FLASH8_ADA_BFW_H16_80 && !LF_FLASH8H_ADA_OPT
void launchH16Opt(bool nogate,
                  const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
                  half* out, int n, int NK, int heads, size_t rows, int sw, unsigned* pvOvf, cudaStream_t stream
#if LF_GRID_QG_PACK
                  , bool qgPack
#endif
#if LF_VSMOOTH_SM89
                  , const float* vCorr
#endif
                  ) {
  dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((rows + RR_H16 - 1) / RR_H16) * (size_t)heads));
#if LF_GRID_QG_PACK
  if (nogate) flash8hBfwOptK<true> <<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf, qgPack
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
  else        flash8hBfwOptK<false><<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf, qgPack
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
#else
  if (nogate) flash8hBfwOptK<true> <<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
  else        flash8hBfwOptK<false><<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
#endif
}
#endif
#endif

#if LF_FLASH8H_BFW_SM12
template <bool Q8, bool NOGATE>
__global__ void __launch_bounds__(512, 1)
flash8hBfwSm12K(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                const half* __restrict__ bias, int biasStride, half* __restrict__ out,
                int n, int NK, int heads, size_t rows, float scale, int sw, unsigned* __restrict__ pvOvf
#if LF_GRID_QG_PACK
                , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
                , const float* __restrict__ vCorr = nullptr
#endif
                ) {
#if F8H_SM12_DEV
  flash8hBfwSm12Body<Q8, NOGATE>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, sw, pvOvf
#if LF_GRID_QG_PACK
      , qgPack
#endif
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)scale; (void)sw; (void)pvOvf;
#if LF_GRID_QG_PACK
  (void)qgPack;
#endif
#if LF_VSMOOTH_SM89
  (void)vCorr;
#endif
#endif
}

bool readyH16Sm12() {
#if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208
  const auto one = [](auto k) {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if ((a.binaryVersion == 120 || a.binaryVersion == 121) && a.ptxVersion >= 120 && a.numRegs > 4 &&
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_H16) == cudaSuccess)
      return true;
    (void)cudaGetLastError();
    return false;
  };
  return one(flash8hBfwSm12K<false, false>) && one(flash8hBfwSm12K<false, true>) &&
         one(flash8hBfwSm12K<true,  false>) && one(flash8hBfwSm12K<true,  true>);
#else
  return false;
#endif
}

void launchH16Sm12(bool q8, bool nogate,
                   const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
                   half* out, int n, int NK, int heads, size_t rows, float scale, int sw, unsigned* pvOvf,
                   cudaStream_t stream
#if LF_GRID_QG_PACK
                   , bool qgPack
#endif
#if LF_VSMOOTH_SM89
                   , const float* vCorr
#endif
                   ) {
  dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((rows + RR_H16 - 1) / RR_H16) * (size_t)heads));
  auto go = [&](auto k) {
#if LF_GRID_QG_PACK
    k<<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, sw, pvOvf, qgPack
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
#else
    k<<<grid, 512, SMEM_H16, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, sw, pvOvf
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
#endif
  };
  if (q8) {
    if (nogate) go(flash8hBfwSm12K<true,  true>);
    else        go(flash8hBfwSm12K<true,  false>);
  } else {
    if (nogate) go(flash8hBfwSm12K<false, true>);
    else        go(flash8hBfwSm12K<false, false>);
  }
}
#endif

}  // namespace flash8_ada
#endif
