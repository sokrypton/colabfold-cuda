#pragma once
#include "bilin_qk16_flags.h"
#ifndef LF_FL16_4X4_TH
#define LF_FL16_4X4_TH 7.f
#endif
#ifndef LF_FL16_4X4_UNIFIED
#define LF_FL16_4X4_UNIFIED 1
#endif
// Opt-in packed halfword validity checks for the unified 64-key terminal.
#ifndef LF_FL16_PACKED_TAIL_MASK
#define LF_FL16_PACKED_TAIL_MASK 0
#endif
#include "vsmooth_wide.h"
// Separate translation unit for Hopper 4-row x 4-query (4x4) PV_HACC triangle attention kernels.
#include <cuda_fp16.h>
#include <cstdint>
static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
#include "flash90_kern.cuh"
#include "flash90_long.h"
#include "q16bytes.h"
#include "wide_kv16_pack_flags.h"
// 8-bit 4x4: a last block of 16 or 32 keys takes the form for 32, one of 48 or 64 that for 64 (V8T==2, and V8T==0 with --approx).
#include "fl8_4x4_unified.h"
#ifndef LF_FL16_LEAN
#define LF_FL16_LEAN 1   // (C409 port: lean E4M3 write-out in writeOut4x4 p.out8 path, 0-ULP byte-identical & identical pvOvf verdict; 0 = off, 1 = on)
#endif
#if LF_FL16_LEAN != 0 && LF_FL16_LEAN != 1
#error "LF_FL16_LEAN must be 0 or 1"
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>

namespace fl90 {

#ifndef LF_FL16_SEER_GROUPS
#define LF_FL16_SEER_GROUPS 0
#endif
#ifndef LF_FL_SEER_WIDE_JOINT
#define LF_FL_SEER_WIDE_JOINT 1
#endif
#if LF_FL_SEER_JOINT || LF_FL_SEER_WIDE_JOINT
// Joint per-item 64-bit tile masks (TAG=5), sharing the 64-word stride of spBuf64.
// Quads 0..15 start at 4*i; triples 16..25 start at tiles-3-off (covering normal,
// PAIR8=2, and SplitTail); PAIR8 shared 8-row pair lives at slot 26 (already combined
// across both 4-row halves with row-diagonal pins folded in). Consumer reads one word.
struct JointGroups {
  static constexpr unsigned TAG = 5u;
  static constexpr int TRIP = 16, PAIR = TRIP + 10;
  __device__ static __forceinline__ int index(int tiles, int q, bool trip, bool pair) {
    return pair ? PAIR : (trip ? TRIP + tiles - 3 - q : (q >> 2));
  }
  __device__ static __forceinline__ int start(int tiles, int i) {
    return i == PAIR ? tiles - 2 : (i >= TRIP ? tiles - 3 - (i - TRIP) : 4 * i);
  }
};
#endif
#if LF_FL16_SEER_WIDE && LF_FL16_SEER_GROUPS
// D32 gated selector only. Keep the same 64-word stride. One warp writes
// all possible query groups once, before the host chooses the launch shape.
// Quads always start at 4*i. Triples start 3, 5, 6, 9 or 12 tiles from
// the end (including SplitTail). PAIR8 uses the last two on two row groups.
struct Wide16Groups {
  static constexpr unsigned TAG = 4;
  static constexpr int TRIP = 16, PAIR = TRIP + 10;
  __device__ static __forceinline__ int index(int tiles, int q, bool trip, bool pair) {
    return pair ? PAIR : (trip ? TRIP + tiles - 3 - q : (q >> 2));
  }
  __device__ static __forceinline__ int start(int tiles, int i) {
    return i == PAIR ? tiles - 2 : (i >= TRIP ? tiles - 3 - (i - TRIP) : 4 * i);
  }
};
#endif

// 0 and 1 build only E4M3 or E5M2. In mode 2 the host selects by model. E5M2 bypasses LF_FL8_4X4_TAILS.
#ifndef LF_FL8_PV8_E5
#define LF_FL8_PV8_E5 2
#endif

#if LF_FL90
FL90_DEVI void mmaOL_H4(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#ifndef LF_FL8_4X4_TAILS
#define LF_FL8_4X4_TAILS 0
#endif
template <bool E5>
FL90_DEVI uint32_t foldBpv8(uint32_t c) {
  if constexpr (E5) {
    // E5M2 PV8 (WARP #1103d): A=32 (32 - 4c) * 2^-24 at thOff=12.5; d=0 -> 0x20 (2^-7), d=12.5 -> 0x52 (48).
    uint32_t b;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80048004u), "r"(0x00200020u));
    return b;
  } else {
    // In units of 2^-24, use the half exponent bias instead of the e4m3
    // bias when packing via half. Both encode the same weight at d = 0.
    constexpr uint32_t bias = LF_FL8_4X4_TAILS ? 0x00800080u : 0x00400040u;
    uint32_t b;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(c), "r"(0x80088008u), "r"(bias));
    return b;
  }
}
template <bool E5>
FL90_DEVI uint32_t pv8Code(uint32_t s, uint32_t b) {
  constexpr uint32_t m = E5 ? 0x00040004u : 0x00080008u;
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(m), "r"(b));
  return r;
}
template <bool E5>
FL90_DEVI uint32_t packPV8(uint32_t a, uint32_t b) {
  if constexpr (LF_FL8_4X4_TAILS && !E5) {
    // d = score - center. The low byte of each lane is max(0, rn(128 + 8*d)).
    // Shift the three mantissa bits into half position, then let cvt round
    // subnormals (d = -8, -9, -10 give 4, 2, 1). Normal bytes are unchanged.
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"((a & 0x00ff00ffu) << 7));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"((b & 0x00ff00ffu) << 7));
    return uint32_t(lo) | (uint32_t(hi) << 16);
  } else {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(a), "r"(b));
    return r;
  }
}
template <bool E5>
FL90_DEVI void mmaOL_H8(uint32_t (&l)[2], uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  if constexpr (E5) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e5m2.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                   "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  } else {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k32.f16.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1;\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                   "+r"(l[0]), "+r"(l[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
}
#endif

template <class K>
static void setSmemOnce4(K kernel, bool& ready, size_t bytes) {
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4: cudaFuncSetAttribute(%zu) failed: %s\n", bytes, cudaGetErrorString(e)); exit(1); }
    ready = true;
  }
}

#ifndef LF_FL_FASTDIV
#define LF_FL_FASTDIV 1
#endif

struct BalSched {
  int on = 0, P = 0, E = 0, d = 1, L = 1, dPow2 = 0, HA = 0, HB = 0, totS = 0, kvFirst = 1;
  uint32_t* ticket = nullptr;   // (GENIE: when set, the 8-bit 4x4 kernel claims flat items by atomic ticket)
#if LF_FL_FASTDIV
  uint32_t mL = 0, sL = 0, mD = 0, sD = 0, mH8 = 0, sH8 = 0, mQ = 0, sQ = 0, mT = 0, sT = 0;
#endif
};

#ifndef LF_FL_PAIR8_R1
#define LF_FL_PAIR8_R1 1
#endif
#ifndef LF_FL16_HP
#define LF_FL16_HP 1
#endif
#ifndef LF_FL_DIVFREE
#define LF_FL_DIVFREE 1
#endif
#ifndef LF_FL8_4X4_OPT
#define LF_FL8_4X4_OPT 1
#endif
// The host selects the pair-only kernel and its extern template with this switch too.
#ifndef LF_FL8_EPILOGUE_OPT
#define LF_FL8_EPILOGUE_OPT 1
#endif
#ifndef LF_FL16_4X4_OPT
#define LF_FL16_4X4_OPT 1
#endif
#ifndef LF_FL16_P6
#define LF_FL16_P6 0
#endif
#ifndef LF_FL16_P6_TH
#define LF_FL16_P6_TH 11  // Threshold headroom (octaves) when LF_FL16_P6 != 0; 11 keeps 13-octave bottom tail (matching WARP #1071) at 512.0 ceiling.
#endif

struct FastDiv {
  uint32_t m = 0, s = 0;
  static inline FastDiv make(int d) {
    if (d <= 1) return {0u, 0u};
    const uint32_t ud = (uint32_t)d;
    const uint32_t sh = (uint32_t)(32 - __builtin_clz(ud - 1u));
    const uint64_t num = (1ull << (32u + sh)) + (uint64_t)(ud - 1u);
    return {(uint32_t)(num / ud - (1ull << 32)), sh};
  }
  __device__ __forceinline__ int div(int x) const {
    return (int)(((uint32_t)x + __umulhi((uint32_t)x, m)) >> s);
  }
  __device__ __forceinline__ int rem(int x, int d) const {
    return x - div(x) * d;
  }
};

struct SplitTail {
  int on = 0, K = 0, qHeavy = 0, X = 0, S = 0, unsplitQ = 0, qtp = 0, groups = 0, kvFirst = 1, headPair = 0;
#if LF_FL_FASTDIV
  int rotMode = 0;
  FastDiv fdG{}, fdQ{}, fdQRem{}, fdH{}, fdRg4{}, fdRg8{}, fdPerSg{};
#endif
};

static inline SplitTail computeSplitTail(int n, int rows, int heads, int G) {
  SplitTail st{};
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 16 || (qt1 & 3) != 0 || G <= 0) return st;
  const int qtp = qt1 >> 2, rg4 = (rows + 3) >> 2, groups = rg4 * heads;
  const int items = groups * qtp;
  const int K = items / G, r = items % G;
  if (r <= 0 || 2 * r > G) return st;
  const int j = (4 * r + G - 1) / G;  // 1 (r <= G/4) or 2 (G/4 < r <= G/2)
  const int S = (j == 1) ? (3 * r) : r;
  const int X = r + S;
  const int qHeavy = K + j - 3;
  if (X > G || S > groups || qHeavy < 0) return st;
  st.on = 1; st.K = K; st.qHeavy = qHeavy; st.X = X; st.S = S;
  st.unsplitQ = (groups - S) * qtp; st.qtp = qtp; st.groups = groups;
  return st;
}

static inline int gcdHost(int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }

static inline BalSched computeBalSchedGS(int items, int G, int h, int s) {
  static thread_local std::map<std::tuple<int, int, int, int>, BalSched> cache;
  auto key = std::make_tuple(items, G, h, s);
  auto itC = cache.find(key);
  if (itC != cache.end()) return itC->second;
  BalSched bs{};
  const int q = h + s;
  constexpr int w = 3;
  if (h <= 0 || s <= 0 || G <= 0 || items <= G) return cache[key] = bs;
  const int K = items / G, E = items % G;
  if (E <= 0) return cache[key] = bs;
  const int totW = (items / q) * (w * q + h);
  const int W = totW / G, R = totW % G;
  const int Hmin = W - w * (K + 1) + (R >= E ? 1 : 0);
  const int Smin = (w + 1) * K - W - (R > E ? 1 : 0);
  if (Hmin < 0 || Smin < 0) return cache[key] = bs;
  const int cycles = std::min(Hmin / h, Smin / s);
  const int P = q * cycles;
  const int d = gcdHost(G, q);
  const int L = q / d;
  const int rot = (d == 1) ? 0 : (gcdHost(G + 1, q) == 1) ? 1 : (gcdHost(G + 3, q) == 1) ? 3 : 5;
  int oldMax = 0;
  for (int c = 0; c < G; ++c) {
    int ld = 0;
    for (int k = 0;; ++k) {
      const int b = (rot == 0) ? c : ((c + k * rot) % G);
      const int it = b + k * G;
      if (it >= items) break;
      ld += w + ((it % q) < h ? 1 : 0);
    }
    if (ld > oldMax) oldMax = ld;
  }
  const int optMax = W + (R > 0 ? 1 : 0);
  if (oldMax <= optMax) return cache[key] = bs;
  const int J = K - P;
  const int U = W - (w * q + h) * cycles;
  bs.on = 1; bs.P = P; bs.E = E; bs.d = d; bs.L = L; bs.dPow2 = ((d & (d - 1)) == 0) ? 1 : 0;
  bs.HA = (U - w * (J + 1)) * E + std::min(E, R);
  bs.HB = (U - w * J) * (G - E) + std::max(0, R - E);
  bs.totS = items - P * G - bs.HA - bs.HB;
  return cache[key] = bs;
}

static inline BalSched computeBalSched(int n, int items, int G) {
  const int qTiles = (n + BQ - 1) / BQ;
  const int s = (4 - (qTiles & 3)) & 3;
  const int h = (qTiles - 3 * s) / 4;
  return computeBalSchedGS(items, G, h, s);
}

template <class K>
static void launchPdl4(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, cudaStream_t stream, bool usePdl) {
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p);
  }
}

#if LF_FL_FASTDIV
static inline void fillFastDivs(SplitTail& st, const Params& p, int G, bool pairedPeriod = false) {
  const int qt1 = (p.n + BQ - 1) / BQ;
  const int nTrip = (4 - (qt1 & 3)) & 3;
  const int nQuad = (qt1 - 3 * nTrip) >> 2;
  const int qtp = nQuad + nTrip;
  const int rg4 = (p.rows + 3) >> 2;
  const int rg8 = (p.rows + 7) >> 3;
  const int qFullP8 = (qt1 >= 2) ? ((qt1 - 2) >> 2) : 0;
  const int perRowP8 = qFullP8 + (((qt1 & 3) == 1) ? 1 : 0);
  const int perSgP8 = 2 * perRowP8 + 1;
  const int period = pairedPeriod ? 2 * qtp : qtp;
  st.rotMode = (nTrip == 0 || G <= 1 || gcdHost(G, period) == 1) ? 0
             // On odd grids the three odd offsets all share a factor of two with 2*qtp.
             : (pairedPeriod && (G & 1)) ? (gcdHost(G + 2, period) == 1 ? 2 : 4)
             : (gcdHost(G + 1, period) == 1) ? 1
             : (gcdHost(G + 3, period) == 1) ? 3 : 5;
  st.fdG     = FastDiv::make(G > 0 ? G : 1);
  st.fdQ     = FastDiv::make(qtp > 0 ? qtp : 1);
  st.fdQRem  = FastDiv::make(qtp > 3 ? (qtp - 3) : 1);
  st.fdH     = FastDiv::make(p.heads > 0 ? p.heads : 1);
  st.fdRg4   = FastDiv::make(rg4 > 0 ? rg4 : 1);
  st.fdRg8   = FastDiv::make(rg8 > 0 ? rg8 : 1);
  st.fdPerSg = FastDiv::make(perSgP8 > 0 ? perSgP8 : 1);
}
static inline void fillBalDivs(BalSched& b, const Params& p) {
  if (!b.on) return;
  const int qt1 = (p.n + BQ - 1) / BQ;
  const int nTrip = (4 - (qt1 & 3)) & 3;
  const int nQuad = (qt1 - 3 * nTrip) >> 2;
  const int qFullP8 = (qt1 >= 2) ? ((qt1 - 2) >> 2) : 0;
  auto fL  = FastDiv::make(b.L > 0 ? b.L : 1);
  auto fD  = FastDiv::make(b.d > 0 ? b.d : 1);
  auto fH8 = FastDiv::make(2 * qFullP8 + 1);
  auto fQ  = FastDiv::make(nQuad > 0 ? nQuad : 1);
  auto fT  = FastDiv::make(nTrip > 0 ? nTrip : 1);
  b.mL = fL.m; b.sL = fL.s; b.mD = fD.m; b.sD = fD.s;
  b.mH8 = fH8.m; b.sH8 = fH8.s; b.mQ = fQ.m; b.sQ = fQ.s; b.mT = fT.m; b.sT = fT.s;
}
#endif

template <class K>
static void launchPdl4Split(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, SplitTail st, cudaStream_t stream, bool usePdl,
                            bool pairedPeriod = false) {
#if LF_FL_FASTDIV
  fillFastDivs(st, p, (int)grid.x, pairedPeriod);
#else
  (void)pairedPeriod;
#endif
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p, st);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p, st);
  }
}

template <class K>
static void launchPdl4Bal(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, BalSched bal, SplitTail st, cudaStream_t stream, bool usePdl) {
#if LF_FL_FASTDIV
  fillFastDivs(st, p, (int)grid.x);
  fillBalDivs(bal, p);
#endif
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, p, bal, st);
    if (e != cudaSuccess) { fprintf(stderr, "flash90_4x4: cudaLaunchKernelEx failed: %s\n", cudaGetErrorString(e)); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p, bal, st);
  }
}

FL90_DEVI uint32_t expCarry2_4(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }

struct PVAcc4x4 {
  uint32_t o[8] = {}, l[2] = {};
#if LF_FL90
  FL90_DEVI uint32_t sideMax(const uint32_t* r, int side) const {
    return h2MaxNanAbs(h2MaxNanAbs(h2MaxNanAbs(r[0], r[1]), h2MaxNanAbs(r[2], r[3])), l[side]);
  }
#endif
  FL90_DEVI void scaleH2(uint32_t c0u, uint32_t c1u) {
    const __half2 c0h = asH2(c0u), c1h = asH2(c1u);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      o[2 * et]     = asU32(__hmul2(asH2(o[2 * et]), c0h));
      o[2 * et + 1] = asU32(__hmul2(asH2(o[2 * et + 1]), c1h));
    }
    l[0] = asU32(__hmul2(asH2(l[0]), c0h));
    l[1] = asU32(__hmul2(asH2(l[1]), c1h));
  }
  FL90_DEVI void scale(float c0, float c1) {
    scaleH2(asU32(__float2half2_rn(c0)), asU32(__float2half2_rn(c1)));
  }
#if LF_FL90
  FL90_DEVI void fence() { fenceR(o); fenceR(l); }
  FL90_DEVI void mma(const uint32_t* a, uint64_t b) { mmaOL_H4(l, o, a, b); }
#else
  FL90_DEVI void fence() {}
#endif
  FL90_DEVI float inv(int side, float num = 1.f) const { return num / __low2float(asH2(side ? l[1] : l[0])); }
  FL90_DEVI uint32_t packOut(int et, int side, float iv) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fv.x * iv, fv.y * iv));
  }
  FL90_DEVI uint32_t packOutSub(int et, int side, float iv, float vSub) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fmaf(fv.x, iv, -vSub), fmaf(fv.y, iv, -vSub)));
  }
#if LF_FL90
  FL90_DEVI uint16_t packOutE8(int et, int side, float iv) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    uint16_t e;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e) : "f"(fv.x * iv), "f"(fv.y * iv));
    return e;
  }
  FL90_DEVI uint16_t packOutSubE8(int et, int side, float iv, float vSub) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    uint16_t e;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e) : "f"(fmaf(fv.x, iv, -vSub)), "f"(fmaf(fv.y, iv, -vSub)));
    return e;
  }
#endif
  FL90_DEVI uint32_t packOutAdd(int et, int side, float iv, float2 vc) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    return asU32(__floats2half2_rn(fmaf(fv.x, iv, vc.x), fmaf(fv.y, iv, vc.y)));
  }
#if LF_FL90
  FL90_DEVI uint16_t packOutAddE8(int et, int side, float iv, float2 vc) const {
    const float2 fv = __half22float2(asH2(o[2 * et + side]));
    uint16_t e;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e) : "f"(fmaf(fv.x, iv, vc.x)), "f"(fmaf(fv.y, iv, vc.y)));
    return e;
  }
#endif
};

#if LF_FL90
template <int P_SH = 4>
FL90_DEVI uint32_t ex2h2FoldA64_4(uint32_t s, uint32_t b) {
  static_assert(P_SH == 4 || P_SH == 6 || P_SH == 8 || P_SH == 9, "ex2h2FoldA64_4 P_SH");
  constexpr uint32_t M = (P_SH == 9) ? 0x00020002u : (P_SH == 8) ? 0x00040004u : (P_SH == 6) ? 0x00100010u : 0x00400040u;
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(M), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, %2;" : "=r"(q) : "r"(r), "n"(P_SH));
  return q;
}
// Tuned FP16x2 cubic exp2 on HFMA2+ALU pipes to offload saturated SFU in 16d/8d:
// maxUlp=1, gt1=0, 95.3% IEEE-exact across [-21.0, +8.5] (vs 62.4% exact, maxUlp=1 for hw ex2.approx.f16x2),
// exact 0x0000 at -inf, maxAbsErr 2.5e-7 on subnormals < -21.0, 0 cross-lane errors on all 50,242 valid inputs.
FL90_DEVI uint32_t ex2h2MidExact(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-22.0f));
  const __half2 magic = __float2half2_rn(1046.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.05541992188f), __float2half2_rn(0.2408447266f));
  p = __hfma2(f, p, __float2half2_rn(0.6928710938f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(__hmul2(asH2(asU32(p) + (asU32(z) << 10) - 0x3D903C00u), __float2half2_rn(0.0078125f)));
}
template <int N, int STG, bool BIAS_T = false>
FL90_DEVI void loadBias4x4(int tq, int s, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3, uint32_t (&S)[16]) {
  const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
  uint32_t r4[4];
  auto ld = [&](uint32_t a) { if constexpr (BIAS_T) ldsm4x_t(r4, a); else ldsm4x(r4, a); };
  ld(bBase0 + bStg); S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
  if constexpr (N >= 32) { ld(bBase1 + bStg); S[4] = r4[0]; S[5] = r4[1]; S[6] = r4[2]; S[7] = r4[3]; }
  if constexpr (N >= 48) { ld(bBase2 + bStg); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3]; }
  if constexpr (N >= 64) { ld(bBase3 + bStg); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
}
template <int N, bool IS_FIRST, bool APPROX, int FENCE_MODE = 0, int PRE_TQ = 0, int STG = 0, bool BIAS_T = false, int P_SH = 4>
FL90_DEVI void softmaxPV_4x4_vd(int s, uint64_t vdLast,
                                uint32_t (&S)[16], PVAcc4x4& acc, __half2& peaks, __half2& threshold,
                                uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo,
                                uint32_t (&nextS)[16], uint32_t bBase0 = 0u, uint32_t bBase1 = 0u, uint32_t bBase2 = 0u, uint32_t bBase3 = 0u,
                                int preTq = PRE_TQ) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
  }
  if constexpr (APPROX) {
    constexpr float TH_OFF = (P_SH > 4) ? (float)LF_FL16_P6_TH : LF_FL16_4X4_TH;
    constexpr uint32_t NEG_M = (P_SH == 9) ? 0x80028002u : (P_SH == 8) ? 0x80048004u : (P_SH == 6) ? 0x80108010u : 0x80408040u;
    constexpr uint32_t ADD_TH = (P_SH == 9) ? 0x00300030u : (P_SH == 8) ? 0x00600060u : (P_SH == 6) ? 0x01800180u : 0x06000600u;
    if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      both = __hadd2(__halves2half2(hceil(__low2half(both)), hceil(__high2half(both))), __float2half2_rn(TH_OFF));
      if constexpr (!IS_FIRST) both = __hmax2_nan(both, threshold);
      const uint32_t bU = asU32(both), lo = bU & 0xffffu, hi = bU >> 16;
      if ((lo & 0x7fffu) > 0x67e8u && lo != 0xfc00u) ovfMask |= ovfBitLo;
      if ((hi & 0x7fffu) > 0x67e8u && hi != 0xfc00u) ovfMask |= (ovfBitLo << 1);
      if constexpr (!IS_FIRST) {
        const uint32_t oldU = asU32(threshold);
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(threshold, both))), "r"(0x00200020u), "r"(0x03200320u));
        asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(sc) : "r"(sc));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(sc) : "r"(sc), "r"(0x14001400u));
        if ((oldU & 0xffffu) == 0xfc00u) sc &= 0xffff0000u;
        if ((oldU >> 16) == 0xfc00u)     sc &= 0x0000ffffu;
        acc.scaleH2(asU32(__low2half2(asH2(sc))), asU32(__high2half2(asH2(sc))));
      }
      threshold = both;
      uint32_t nb;
      asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(nb) : "r"(bU), "r"(NEG_M), "r"(ADD_TH));
      if (lo == 0xfc00u) nb &= 0xffff0000u;
      if (hi == 0xfc00u) nb &= 0x0000ffffu;
      bFold = nb;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
    const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
    if constexpr (PRE_TQ > 0) {
      loadBias4x4<N, STG, BIAS_T>(preTq, s, bBase0, bBase1, bBase2, bBase3, nextS);
    }
    acc.fence();
    if constexpr (FENCE_MODE == 1) {
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        S[4 * kk + 0] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
      }
      wgFence();
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
      }
    } else if constexpr (FENCE_MODE == 2) {
#pragma unroll
      for (int kk = 0; kk < N / 16; kk += 2) {
        S[4 * kk + 0] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        if (kk + 1 < N / 16) {
          const int k1 = kk + 1;
          S[4 * k1 + 0] = ex2h2FoldA64_4<P_SH>(S[4 * k1 + 0], b0);
          S[4 * k1 + 2] = ex2h2FoldA64_4<P_SH>(S[4 * k1 + 2], b0);
          S[4 * k1 + 1] = ex2h2FoldA64_4<P_SH>(S[4 * k1 + 1], b1);
          S[4 * k1 + 3] = ex2h2FoldA64_4<P_SH>(S[4 * k1 + 3], b1);
          asm volatile("" : "+r"(S[4 * k1 + 0]), "+r"(S[4 * k1 + 1]), "+r"(S[4 * k1 + 2]), "+r"(S[4 * k1 + 3]) :: "memory");
        }
        wgFence();
        acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
        if (kk + 1 < N / 16) {
          acc.mma(S + 4 * (kk + 1), vdLast + (uint64_t)(N / 16 - 2 - kk) * 0x003fffc0ull);
        }
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < N / 16; ++kk) {
        S[4 * kk + 0] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 0], b0);
        S[4 * kk + 2] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 2], b0);
        S[4 * kk + 1] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 1], b1);
        S[4 * kk + 3] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 3], b1);
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
      }
    }
    wgCommit();
    return;
  }
  const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
  if (IS_FIRST || __any_sync(~0u, over)) {
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
    both = __hmax2(both, peaks);
    const float2 nf = __half22float2(both);
    if constexpr (!IS_FIRST) {
      const float2 of = __half22float2(peaks);
      acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
    }
    threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
    peaks = both;
  }
  const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
  if constexpr (PRE_TQ > 0) {
    loadBias4x4<N, STG, BIAS_T>(preTq, s, bBase0, bBase1, bBase2, bBase3, nextS);
  }
  acc.fence();
  if constexpr (FENCE_MODE == 2) {
#pragma unroll
    for (int kk = 0; kk < N / 16; kk += 2) {
      auto doK = [&](int k) __attribute__((always_inline)) {
        const uint32_t d0 = asU32(__hsub2(asH2(S[4 * k + 0]), p0));
        const uint32_t d1 = asU32(__hsub2(asH2(S[4 * k + 1]), p1));
        const uint32_t d2 = asU32(__hsub2(asH2(S[4 * k + 2]), p0));
        const uint32_t d3 = asU32(__hsub2(asH2(S[4 * k + 3]), p1));
        S[4 * k + 0] = ex2h2(d0);
        S[4 * k + 2] = ex2h2MidExact(d2);
        S[4 * k + 1] = (k != 0) ? ex2h2MidExact(d1) : ex2h2(d1);
        S[4 * k + 3] = ex2h2(d3);
        asm volatile("" : "+r"(S[4 * k + 0]), "+r"(S[4 * k + 1]), "+r"(S[4 * k + 2]), "+r"(S[4 * k + 3]) :: "memory");
      };
      doK(kk);
      if (kk + 1 < N / 16) doK(kk + 1);
      wgFence();
      acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
      if (kk + 1 < N / 16) acc.mma(S + 4 * (kk + 1), vdLast + (uint64_t)(N / 16 - 2 - kk) * 0x003fffc0ull);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
      const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
      const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
      const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
      S[4 * kk + 0] = ex2h2(d0);
      S[4 * kk + 2] = ex2h2MidExact(d2);
      S[4 * kk + 1] = (kk != 0) ? ex2h2MidExact(d1) : ex2h2(d1);
      S[4 * kk + 3] = ex2h2(d3);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    }
    wgFence();
#pragma unroll
    for (int kk = 0; kk < N / 16; ++kk) {
      acc.mma(S + 4 * kk, vdLast + (uint64_t)(N / 16 - 1 - kk) * 0x003fffc0ull);
    }
  }
  wgCommit();
}
template <int N, bool IS_FIRST, bool APPROX, bool ONE_FENCE = false, int PRE_TQ = 0, int STG = 0, bool BIAS_T = false, int P_SH = 4>
FL90_DEVI void softmaxPV_4x4(int s, uint32_t startBaseS, uint32_t startStepS,
                             uint32_t (&S)[16], PVAcc4x4& acc, __half2& peaks, __half2& threshold,
                             uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo,
                             uint32_t (&nextS)[16], uint32_t bBase0 = 0u, uint32_t bBase1 = 0u, uint32_t bBase2 = 0u, uint32_t bBase3 = 0u,
                             int preTq = PRE_TQ) {
  const uint32_t startLast = startBaseS + (uint32_t)s * startStepS + (uint32_t)(N / 16 - 1) * (64u - (64u << 16));
  const uint64_t vdLast = ((2ull << 62) | (32ull << 32)) | (uint64_t)startLast;
  softmaxPV_4x4_vd<N, IS_FIRST, APPROX, ONE_FENCE, PRE_TQ, STG, BIAS_T, P_SH>(
      s, vdLast, S, acc, peaks, threshold, bFold, ovfMask, ovfBitLo, nextS, bBase0, bBase1, bBase2, bBase3, preTq);
}

#ifndef LF_FL8_RESC_H2
#define LF_FL8_RESC_H2 0
#endif

// Shared by the three softmax paths. The two output bits always name
// adjacent rows, starting at ovfBitLo (1, 4, 16 or 64).
template <bool E5>
FL90_DEVI __half2 pv8Ceil4x4(__half2 both, uint32_t& ovfMask, uint32_t ovfBitLo) {
  constexpr float kMaxC = E5 ? 2034.f : 2038.f;
#if LF_FL8_RESC_H2
  // Unordered above catches both NaN signs. -Inf is the masked-row sentinel.
  const uint32_t bad = __hgtu2_mask(both, __float2half2_rn(kMaxC)) |
      (__hlt2_mask(both, __float2half2_rn(-1024.f)) & __hgt2_mask(both, __float2half2_rn(-INFINITY)));
  ovfMask |= (bad & ovfBitLo) | ((bad >> 16) & (ovfBitLo << 1));
  if (!__hneu2_mask(both, both)) {
    // In [1024,2048) half values are integers. Increment only the odd
    // ones. 2047 -> 2048 is 0x67ff -> 0x6800, so lanes cannot carry.
    // Larger positive finite halves are already even.
    const uint32_t tag = asU32(both) & 0xfc01fc01u;  // sign, exponent, low bit
    const uint32_t inc = __heq2_mask(asH2(tag), asH2(0x64016401u)) & 0x00010001u;
    return asH2(asU32(h2ceil(both)) + inc);
  }
  // Keep the original float conversion for NaN payloads in either lane.
#endif
  const float2 nf = __half22float2(both);
#if !LF_FL8_RESC_H2
  if ((nf.x != -INFINITY) && !(nf.x >= -1024.f && nf.x <= kMaxC)) ovfMask |= ovfBitLo;
  if ((nf.y != -INFINITY) && !(nf.y >= -1024.f && nf.y <= kMaxC)) ovfMask |= (ovfBitLo << 1);
#endif
  return __floats2half2_rn((nf.x <= 1024.f) ? ceilf(nf.x) : (2.f * ceilf(0.5f * nf.x)),
                           (nf.y <= 1024.f) ? ceilf(nf.y) : (2.f * ceilf(0.5f * nf.y)));
}

template <bool E5, int N, bool IS_FIRST, bool PACK = false, int PRE_TQ = 0, int STG = 0, bool NO_COMMIT = false, bool BIAS_T = false>
FL90_DEVI void softmaxPV8_4x4(uint32_t (&S)[16], PVAcc4x4& acc, __half2& threshold,
                              uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint64_t vd0,
                              uint32_t (&nextS)[16], int curS = 0,
                              uint32_t bBase0 = 0, uint32_t bBase1 = 0, uint32_t bBase2 = 0, uint32_t bBase3 = 0) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    constexpr float kTh = E5 ? 12.f : 5.f;
    const __half2 kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) {
      cOld = h2floor(__hsub2(threshold, __float2half2_rn(kTh)));
      both = __hmax2_nan(both, cOld);
    }
    const __half2 cNew = pv8Ceil4x4<E5>(both, ovfMask, ovfBitLo);
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    const __half2 thK = __hadd2(cNew, __float2half2_rn(kTh));
    threshold = __hfma2(__hlt2(thK, __float2half2_rn(1024.f)), __float2half2_rn(0.5f), thK);
    bFold = foldBpv8<E5>(asU32(__hmax2(cNew, kLow)));
  }
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
  if constexpr (PRE_TQ > 0) {
    loadBias4x4<N, STG, BIAS_T>(PRE_TQ, curS, bBase0, bBase1, bBase2, bBase3, nextS);
  }
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<E5>(S[i], (i & 1) ? b1 : b0);
  {
    uint32_t w[8];
    w[0] = packPV8<E5>(S[0], S[2]); w[1] = packPV8<E5>(S[1], S[3]);
    w[2] = (N >= 32) ? packPV8<E5>(S[4], S[6]) : 0u; w[3] = (N >= 32) ? packPV8<E5>(S[5], S[7]) : 0u;
    w[4] = (N >= 48) ? packPV8<E5>(S[8], S[10]) : 0u; w[5] = (N >= 48) ? packPV8<E5>(S[9], S[11]) : 0u;
    w[6] = (N >= 64) ? packPV8<E5>(S[12], S[14]) : 0u; w[7] = (N >= 64) ? packPV8<E5>(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
  fenceR(S);
  if constexpr (NO_COMMIT) fenceR(nextS);
  wgFence();
  mmaOL_H8<E5>(acc.l, acc.o, S, vd0);
  if constexpr (N >= 48) mmaOL_H8<E5>(acc.l, acc.o, S + 4, vd0 + 2ull);
  if constexpr (!NO_COMMIT) wgCommit();
}

// WARP #1253. A key pair straddling n keeps the low half. Avoid a data
// dependent branch between the mixed QK/PV operations of sparse LAST=64.
FL90_DEVI void selectTail8(uint32_t& a, uint32_t& b, int j, int n) {
  const uint32_t mask = ((0u - (uint32_t)(j >= n)) & 0x0000ffffu) |
                        ((0u - (uint32_t)(j + 1 >= n)) & 0xffff0000u);
  a = (a & ~mask) | (0xfc00fc00u & mask);
  b = (b & ~mask) | (0xfc00fc00u & mask);
}
FL90_DEVI void maskTail64(int t, int n, int tig, uint32_t (&B)[16]) {
#if LF_FL16_PACKED_TAIL_MASK
  const int live = min(BK, max(0, n - t * BK));
  // A byte reaches 128 exactly when its key column is outside the live prefix.
  const uint32_t start = (128u + 2u * (uint32_t)tig - (uint32_t)live) * 0x01010101u;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    // Add column offsets 0, 1, 8 and 9 in separate bytes. No sum exceeds 191.
    // PRMT repeats each sign into the two bytes of its FP16 halfword.
    const uint32_t edges = start + 0x09080100u + 0x10101010u * (uint32_t)k;
    uint32_t first, second;
    asm("prmt.b32 %0, %1, %1, 0x9988;" : "=r"(first) : "r"(edges));
    asm("prmt.b32 %0, %1, %1, 0xbbaa;" : "=r"(second) : "r"(edges));
    B[4 * k]     = (B[4 * k]     & ~first)  | (0xfc00fc00u & first);
    B[4 * k + 1] = (B[4 * k + 1] & ~first)  | (0xfc00fc00u & first);
    B[4 * k + 2] = (B[4 * k + 2] & ~second) | (0xfc00fc00u & second);
    B[4 * k + 3] = (B[4 * k + 3] & ~second) | (0xfc00fc00u & second);
  }
#else
  const int baseJ = t * BK + 2 * tig;
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    selectTail8(B[2 * nb], B[2 * nb + 1], baseJ + nb * 8, n);
  }
#endif
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false, bool MASK64 = false, bool MASK32 = false>
FL90_DEVI void loadBiasMaskXor4x4(int t, int tq, int s, int n, int tig, uint32_t bBase0, uint32_t (&B)[16]) {
  const uint32_t b0 = bBase0 + (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
  uint32_t r4[4];
  if constexpr (BIAS_T) {
    ldsm4x_t(r4, b0); B[0] = r4[0]; B[1] = r4[1]; B[2] = r4[2]; B[3] = r4[3];
    if constexpr (N >= 32) { ldsm4x_t(r4, b0 + 2048u); B[4] = r4[0]; B[5] = r4[1]; B[6] = r4[2]; B[7] = r4[3]; }
    if constexpr (N >= 48) { ldsm4x_t(r4, b0 + 4096u); B[8] = r4[0]; B[9] = r4[1]; B[10] = r4[2]; B[11] = r4[3]; }
    if constexpr (N >= 64) { ldsm4x_t(r4, b0 + 6144u); B[12] = r4[0]; B[13] = r4[1]; B[14] = r4[2]; B[15] = r4[3]; }
  } else {
    ldsm4x(r4, b0); B[0] = r4[0]; B[1] = r4[1]; B[2] = r4[2]; B[3] = r4[3];
    if constexpr (N >= 32) { uint32_t a; asm volatile("xor.b32 %0, %1, 32;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[4] = r4[0]; B[5] = r4[1]; B[6] = r4[2]; B[7] = r4[3]; }
    if constexpr (N >= 48) { uint32_t a; asm volatile("xor.b32 %0, %1, 64;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[8] = r4[0]; B[9] = r4[1]; B[10] = r4[2]; B[11] = r4[3]; }
    if constexpr (N >= 64) { uint32_t a; asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); B[12] = r4[0]; B[13] = r4[1]; B[14] = r4[2]; B[15] = r4[3]; }
  }
  if constexpr (IS_LAST) {
    if constexpr (MASK64) {
      maskTail64(t, n, tig, B);
    } else if constexpr (MASK32 && (N == 32 || N == 64)) {
      const int baseJ = t * BK + 2 * tig;
#pragma unroll
      for (int nb = N / 8 - 4; nb < N / 8; ++nb) {
        selectTail8(B[2 * nb], B[2 * nb + 1], baseJ + nb * 8, n);
      }
    } else {
      const int baseJ = t * BK + 2 * tig;
#pragma unroll
      for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
        const int j = baseJ + nb * 8;
        if (j + 1 >= n) {
          if (j >= n) { B[2 * nb] = 0xfc00fc00u; B[2 * nb + 1] = 0xfc00fc00u; }
          else { B[2 * nb] = (B[2 * nb] & 0xffffu) | 0xfc000000u; B[2 * nb + 1] = (B[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
        }
      }
    }
  }
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false, bool SELECT_TAIL = false, bool MASK64 = false, bool MASK32 = false>
FL90_DEVI void loadBiasMask4x4(int t, int tq, int s, int n, int tig,
                               uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                               uint32_t (&B)[16]) {
  loadBias4x4<N, STG, BIAS_T>(tq, s, bBase0, bBase1, bBase2, bBase3, B);
  if constexpr (IS_LAST) {
    if constexpr (MASK64) {
      maskTail64(t, n, tig, B);
    } else if constexpr (MASK32 && (N == 32 || N == 64)) {
      const int baseJ = t * BK + 2 * tig;
#pragma unroll
      for (int nb = N / 8 - 4; nb < N / 8; ++nb) {
        selectTail8(B[2 * nb], B[2 * nb + 1], baseJ + nb * 8, n);
      }
    } else {
      const int baseJ = t * BK + 2 * tig;
#pragma unroll
      for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
        const int j = baseJ + nb * 8;
        if constexpr (SELECT_TAIL && N == 64) {
          selectTail8(B[2 * nb], B[2 * nb + 1], j, n);
        } else if (j + 1 >= n) {
          if (j >= n) { B[2 * nb] = 0xfc00fc00u; B[2 * nb + 1] = 0xfc00fc00u; }
          else { B[2 * nb] = (B[2 * nb] & 0xffffu) | 0xfc000000u; B[2 * nb + 1] = (B[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
        }
      }
    }
  }
}

template <int N>
FL90_DEVI void copyBias4x4(const uint32_t (&B)[16], uint32_t (&S)[16]) {
#pragma unroll
  for (int i = 0; i < N / 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(B[i]));
}

#if LF_BILINEAR_QK_D16
template <int N, int STG, int DQK = 32>
#else
template <int N, int STG>
#endif
FL90_DEVI void issueQK16_4x4(int s, uint32_t kdRowLo, uint32_t qRowAddr, uint32_t (&S)[16]) {
#if !LF_BILINEAR_QK_D16
  constexpr int DQK = 32;
#endif
  fenceR(S); wgFence();
  constexpr uint64_t KD_HI = (DQK == 16)
      ? (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62))
      : (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62));
  const uint32_t kdLo = kdRowLo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
  const uint64_t qa0 = (DQK == 16) ? desc32(qRowAddr) : desc64(qRowAddr);
  if constexpr (DQK == 16) {
    if constexpr (N == 16)      { mmaSTail_SS(S, qa0, kd0); }
    else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); }
    else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); }
    else                        { mmaS_SS(S, qa0, kd0); }
  } else {
    const uint64_t kd1 = kd0 + 2ull, qa1 = qa0 + 2ull;
    if constexpr (N == 16)      { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
    else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
    else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0);   mmaS48_SS(S, qa1, kd1); }
    else                        { mmaS_SS(S, qa0, kd0);     mmaS_SS(S, qa1, kd1); }
  }
  wgCommit();
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false, bool MASK32 = false>
FL90_DEVI void loadBiasLo8_4x4(int t, int tq, int s, int n, int tig,
                               uint32_t bBase0, uint32_t bBase1, uint32_t (&B8)[8]) {
  const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
  uint32_t r4[4];
  auto ld = [&](uint32_t a) { if constexpr (BIAS_T) ldsm4x_t(r4, a); else ldsm4x(r4, a); };
  ld(bBase0 + bStg); B8[0] = r4[0]; B8[1] = r4[1]; B8[2] = r4[2]; B8[3] = r4[3];
  if constexpr (N >= 32) { ld(bBase1 + bStg); B8[4] = r4[0]; B8[5] = r4[1]; B8[6] = r4[2]; B8[7] = r4[3]; }
  if constexpr (IS_LAST && N <= 32) {
    const int baseJ = t * BK + 2 * tig;
    if constexpr (MASK32 && N == 32) {
#pragma unroll
      for (int nb = 0; nb < 4; ++nb) {
        selectTail8(B8[2 * nb], B8[2 * nb + 1], baseJ + nb * 8, n);
      }
    } else {
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { B8[2 * nb] = 0xfc00fc00u; B8[2 * nb + 1] = 0xfc00fc00u; }
        else { B8[2 * nb] = (B8[2 * nb] & 0xffffu) | 0xfc000000u; B8[2 * nb + 1] = (B8[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
    }
  }
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false, bool SELECT_TAIL = false, bool MASK32 = false>
FL90_DEVI void loadBiasHi8_4x4(int t, int tq, int s, int n, int tig,
                               uint32_t bBase2, uint32_t bBase3, uint32_t (&S)[16]) {
  if constexpr (N >= 48) {
    const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
    uint32_t r4[4];
    auto ld = [&](uint32_t a) { if constexpr (BIAS_T) ldsm4x_t(r4, a); else ldsm4x(r4, a); };
    ld(bBase2 + bStg); S[8] = r4[0]; S[9] = r4[1]; S[10] = r4[2]; S[11] = r4[3];
    if constexpr (N >= 64) { ld(bBase3 + bStg); S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3]; }
    if constexpr (IS_LAST) {
      const int baseJ = t * BK + 2 * tig;
      if constexpr (MASK32 && N == 64) {
#pragma unroll
        for (int nb = 4; nb < 8; ++nb) {
          selectTail8(S[2 * nb], S[2 * nb + 1], baseJ + nb * 8, n);
        }
      } else {
#pragma unroll
      for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
        const int j = baseJ + nb * 8;
        if constexpr (SELECT_TAIL && N == 64) {
          selectTail8(S[2 * nb], S[2 * nb + 1], j, n);
        } else if (j + 1 >= n) {
          if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
          else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
        }
      }
      }
    }
  }
}

template <int N>
FL90_DEVI void copyBiasLo8_4x4(const uint32_t (&B8)[8], uint32_t (&S)[16]) {
  constexpr int NL = (N < 32) ? (N / 4) : 8;
#pragma unroll
  for (int i = 0; i < NL; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(B8[i]));
}

template <int N, bool IS_LAST, int STG, bool BIAS_T = false, bool SELECT_TAIL = false, bool MASK32 = false>
FL90_DEVI void seedBiasHi8_4x4(int t, int tq, int s, int n, int tig,
                               uint32_t bBase2, uint32_t bBase3,
                               const uint32_t (&B8)[8], uint32_t (&S)[16]) {
  copyBiasLo8_4x4<N>(B8, S);
  loadBiasHi8_4x4<N, IS_LAST, STG, BIAS_T, SELECT_TAIL, MASK32>(t, tq, s, n, tig, bBase2, bBase3, S);
}

template <bool E5, int N, bool IS_FIRST, bool CLAST, bool PACK, int STG, bool NO_COMMIT, bool BIAS_T = false, bool USE_B8 = true, bool SELECT_TAIL = false, bool MASK32 = false>
FL90_DEVI void softmaxPV8_4x4_qwg(int t, int tq, int curS, int n, int tig,
                                  uint32_t bBase2, uint32_t bBase3, const uint32_t (&B8)[8],
                                  uint32_t (&S)[16], PVAcc4x4& acc, __half2& threshold,
                                  uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint64_t vd0,
                                  uint32_t (&nextS)[16], uint32_t bBase0 = 0u, uint32_t bBase1 = 0u) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    constexpr float kTh = E5 ? 12.f : 5.f;
    const __half2 kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) {
      cOld = h2floor(__hsub2(threshold, __float2half2_rn(kTh)));
      both = __hmax2_nan(both, cOld);
    }
    const __half2 cNew = pv8Ceil4x4<E5>(both, ovfMask, ovfBitLo);
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    const __half2 thK = __hadd2(cNew, __float2half2_rn(kTh));
    threshold = __hfma2(__hlt2(thK, __float2half2_rn(1024.f)), __float2half2_rn(0.5f), thK);
    bFold = foldBpv8<E5>(asU32(__hmax2(cNew, kLow)));
  }
#if LF_FL8_4X4_OPT
  if constexpr (NO_COMMIT) {
    if constexpr (USE_B8) {
      loadBiasHi8_4x4<N, CLAST, STG, BIAS_T, SELECT_TAIL, MASK32>(t, tq, curS, n, tig, bBase2, bBase3, nextS);
    } else {
      loadBiasMask4x4<N, CLAST, STG, BIAS_T, SELECT_TAIL, false, MASK32>(t, tq, curS, n, tig, bBase0, bBase1, bBase2, bBase3, nextS);
    }
    __syncwarp();
    fenceR(S);
  }
#endif
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<E5>(S[i], (i & 1) ? b1 : b0);
  {
    uint32_t w[8];
    w[0] = packPV8<E5>(S[0], S[2]); w[1] = packPV8<E5>(S[1], S[3]);
    w[2] = (N >= 32) ? packPV8<E5>(S[4], S[6]) : 0u; w[3] = (N >= 32) ? packPV8<E5>(S[5], S[7]) : 0u;
    w[4] = (N >= 48) ? packPV8<E5>(S[8], S[10]) : 0u; w[5] = (N >= 48) ? packPV8<E5>(S[9], S[11]) : 0u;
    w[6] = (N >= 64) ? packPV8<E5>(S[12], S[14]) : 0u; w[7] = (N >= 64) ? packPV8<E5>(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
  if constexpr (NO_COMMIT) {
#if LF_FL8_4X4_OPT
    if constexpr (USE_B8) copyBiasLo8_4x4<N>(B8, nextS);
#else
    seedBiasHi8_4x4<N, CLAST, STG, BIAS_T, SELECT_TAIL, MASK32>(t, tq, curS, n, tig, bBase2, bBase3, B8, nextS);
#endif
    fenceR(S);
    fenceR(nextS);
    wgFence();
    mmaOL_H8<E5>(acc.l, acc.o, S, vd0);
    if constexpr (N >= 48) mmaOL_H8<E5>(acc.l, acc.o, S + 4, vd0 + 2ull);
  } else {
    fenceR(S);
    wgFence();
    mmaOL_H8<E5>(acc.l, acc.o, S, vd0);
    if constexpr (N >= 48) mmaOL_H8<E5>(acc.l, acc.o, S + 4, vd0 + 2ull);
    wgCommit();
    seedBiasHi8_4x4<N, CLAST, STG, BIAS_T, SELECT_TAIL, MASK32>(t, tq, curS, n, tig, bBase2, bBase3, B8, nextS);
  }
}

template <bool E5, int N, int NW, bool IS_FIRST, bool NLAST, bool PACK, int STG, bool BIAS_T = false, bool SELECT_TAIL = false, bool MASK32 = false>
FL90_DEVI void softmaxPV8_4x4_qwg_next(int tNext, int tq, int nxtS, uint32_t nxtPh, uint64_t* full,
                                       int n, int tig, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                                       uint32_t (&B8)[8], uint32_t (&S)[16], PVAcc4x4& acc, __half2& threshold,
                                       uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint64_t vd0,
                                       uint32_t (&nextS)[16]) {
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    x0 = __hmax2_nan(x0, asH2(S[2 * nb]));
    x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1]));
  }
  if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
    __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
    both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
    constexpr float kTh = E5 ? 12.f : 5.f;
    const __half2 kLow = __float2half2_rn(-1025.f);
    __half2 cOld = kLow;
    if constexpr (!IS_FIRST) {
      cOld = h2floor(__hsub2(threshold, __float2half2_rn(kTh)));
      both = __hmax2_nan(both, cOld);
    }
    const __half2 cNew = pv8Ceil4x4<E5>(both, ovfMask, ovfBitLo);
    if constexpr (!IS_FIRST) {
      uint32_t sc;
      asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
          : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
      asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
      const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
      acc.scaleH2(asU32(__low2half2(sch)), asU32(__high2half2(sch)));
    }
    const __half2 thK = __hadd2(cNew, __float2half2_rn(kTh));
    threshold = __hfma2(__hlt2(thK, __float2half2_rn(1024.f)), __float2half2_rn(0.5f), thK);
    bFold = foldBpv8<E5>(asU32(__hmax2(cNew, kLow)));
  }
  barWait(full + nxtS, nxtPh);
  loadBiasLo8_4x4<NW, NLAST, STG, BIAS_T, MASK32>(tNext, tq, nxtS, n, tig, bBase0, bBase1, B8);
#if LF_FL8_4X4_OPT
  loadBiasHi8_4x4<NW, NLAST, STG, BIAS_T, SELECT_TAIL, MASK32>(tNext, tq, nxtS, n, tig, bBase2, bBase3, nextS);
  __syncwarp();
  fenceR(S);
#else
  seedBiasHi8_4x4<NW, NLAST, STG, BIAS_T, SELECT_TAIL, MASK32>(tNext, tq, nxtS, n, tig, bBase2, bBase3, B8, nextS);
#endif
  const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
  const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
  acc.fence();
#pragma unroll
  for (int i = 0; i < 2 * (N / 8); ++i) S[i] = pv8Code<E5>(S[i], (i & 1) ? b1 : b0);
  {
    uint32_t w[8];
    w[0] = packPV8<E5>(S[0], S[2]); w[1] = packPV8<E5>(S[1], S[3]);
    w[2] = (N >= 32) ? packPV8<E5>(S[4], S[6]) : 0u; w[3] = (N >= 32) ? packPV8<E5>(S[5], S[7]) : 0u;
    w[4] = (N >= 48) ? packPV8<E5>(S[8], S[10]) : 0u; w[5] = (N >= 48) ? packPV8<E5>(S[9], S[11]) : 0u;
    w[6] = (N >= 64) ? packPV8<E5>(S[12], S[14]) : 0u; w[7] = (N >= 64) ? packPV8<E5>(S[13], S[15]) : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = w[i];
  }
#if LF_FL8_4X4_OPT
  copyBiasLo8_4x4<NW>(B8, nextS);
#endif
  fenceR(S);
  fenceR(nextS);
  wgFence();
  mmaOL_H8<E5>(acc.l, acc.o, S, vd0);
  if constexpr (N >= 48) mmaOL_H8<E5>(acc.l, acc.o, S + 4, vd0 + 2ull);
}

template <int N, int STG, bool NO_FENCE = false>
FL90_DEVI void issueQK8_4x4(int s, uint32_t kdRowLo, uint32_t qRowAddr, uint32_t (&S)[16]) {
  if constexpr (!NO_FENCE) { fenceR(S); wgFence(); }
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t kd = KD32_HI | (uint64_t)(kdRowLo + (uint32_t)s * (STG >> 4));
  const uint64_t qa = desc32(qRowAddr);
  if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
  else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
  else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
  else mmaS8_SS(S, qa, kd);
  wgCommit();
}

#if LF_BILINEAR_QK_D16
template <bool IS_FIRST, bool APPROX, int STG, bool BIAS_T = false, int P_SH = 4, int DQK = 32>
#else
template <bool IS_FIRST, bool APPROX, int STG, bool BIAS_T = false, int P_SH = 4>
#endif
FL90_DEVI void softmaxPV16_T1F(int tIdx, int s, int n, int tig, uint32_t bBase0,
                               uint64_t vdLast, uint32_t kdRowLo, uint32_t qBAddr,
                               uint32_t (&S)[16], uint32_t (&C)[16], PVAcc4x4& accPrev, PVAcc4x4& acc,
                               __half2& peaks, __half2& threshold, uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo) {
  constexpr int N = 64;
  __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
  for (int nb = 1; nb < N / 8; ++nb) {
    if constexpr (APPROX) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
    else                  { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
  }
  if constexpr (APPROX) {
    constexpr float TH_OFF = (P_SH > 4) ? (float)LF_FL16_P6_TH : LF_FL16_4X4_TH;
    constexpr uint32_t NEG_M = (P_SH == 9) ? 0x80028002u : (P_SH == 8) ? 0x80048004u : (P_SH == 6) ? 0x80108010u : 0x80408040u;
    constexpr uint32_t ADD_TH = (P_SH == 9) ? 0x00300030u : (P_SH == 8) ? 0x00600060u : (P_SH == 6) ? 0x01800180u : 0x06000600u;
    if (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      both = __hadd2(__halves2half2(hceil(__low2half(both)), hceil(__high2half(both))), __float2half2_rn(TH_OFF));
      if constexpr (!IS_FIRST) both = __hmax2_nan(both, threshold);
      const uint32_t bU = asU32(both), lo = bU & 0xffffu, hi = bU >> 16;
      if ((lo & 0x7fffu) > 0x67e8u && lo != 0xfc00u) ovfMask |= ovfBitLo;
      if ((hi & 0x7fffu) > 0x67e8u && hi != 0xfc00u) ovfMask |= (ovfBitLo << 1);
      if constexpr (!IS_FIRST) {
        const uint32_t oldU = asU32(threshold);
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(threshold, both))), "r"(0x00200020u), "r"(0x03200320u));
        asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(sc) : "r"(sc));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(sc) : "r"(sc), "r"(0x14001400u));
        if ((oldU & 0xffffu) == 0xfc00u) sc &= 0xffff0000u;
        if ((oldU >> 16) == 0xfc00u)     sc &= 0x0000ffffu;
        acc.scaleH2(asU32(__low2half2(asH2(sc))), asU32(__high2half2(asH2(sc))));
      }
      threshold = both;
      uint32_t nb;
      asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(nb) : "r"(bU), "r"(NEG_M), "r"(ADD_TH));
      if (lo == 0xfc00u) nb &= 0xffff0000u;
      if (hi == 0xfc00u) nb &= 0x0000ffffu;
      bFold = nb;
    }
    wgWait0(); fenceR(C); accPrev.fence();
    loadBiasMaskXor4x4<64, false, STG, BIAS_T>(tIdx, 1, s, n, tig, bBase0, C);
    const uint32_t b0 = asU32(__low2half2(asH2(bFold)));
    const uint32_t b1 = asU32(__high2half2(asH2(bFold)));
    acc.fence();
    auto doKA = [&](int kk) __attribute__((always_inline)) {
      S[4 * kk + 0] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 0], b0);
      S[4 * kk + 2] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 2], b0);
      S[4 * kk + 1] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 1], b1);
      S[4 * kk + 3] = ex2h2FoldA64_4<P_SH>(S[4 * kk + 3], b1);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    };
    doKA(0); doKA(1);
    wgFence();
    acc.mma(S + 0, vdLast + 3ull * 0x003fffc0ull);
    acc.mma(S + 4, vdLast + 2ull * 0x003fffc0ull);
    doKA(2); doKA(3);
  } else {
    const uint32_t over = __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold));
    if (IS_FIRST || __any_sync(~0u, over)) {
      __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
      both = __hmax2(both, peaks);
      const float2 nf = __half22float2(both);
      if constexpr (!IS_FIRST) {
        const float2 of = __half22float2(peaks);
        acc.scale(exp2f(of.x - nf.x), exp2f(of.y - nf.y));
      }
      threshold = __halves2half2(__float2half_rd(nf.x + 8.5f), __float2half_rd(nf.y + 8.5f));
      peaks = both;
    }
    wgWait0(); fenceR(C); accPrev.fence();
    loadBiasMaskXor4x4<64, false, STG, BIAS_T>(tIdx, 1, s, n, tig, bBase0, C);
    const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
    acc.fence();
    auto doKE = [&](int kk) __attribute__((always_inline)) {
      const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
      const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
      const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
      const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
      S[4 * kk + 0] = ex2h2(d0);
      S[4 * kk + 2] = ex2h2MidExact(d2);
      S[4 * kk + 1] = (kk != 0) ? ex2h2MidExact(d1) : ex2h2(d1);
      S[4 * kk + 3] = ex2h2(d3);
      asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
    };
    doKE(0); doKE(1);
    wgFence();
    acc.mma(S + 0, vdLast + 3ull * 0x003fffc0ull);
    acc.mma(S + 4, vdLast + 2ull * 0x003fffc0ull);
    doKE(2); doKE(3);
  }
  fenceR(C); wgFence();
  acc.mma(S + 8,  vdLast + 1ull * 0x003fffc0ull);
  acc.mma(S + 12, vdLast);
#if !LF_BILINEAR_QK_D16
  constexpr int DQK = 32;
#endif
  constexpr uint64_t KD_HI = (DQK == 16)
      ? (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62))
      : (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62));
  const uint32_t kdLo = kdRowLo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
  const uint64_t qa0 = (DQK == 16) ? desc32(qBAddr) : desc64(qBAddr);
  if constexpr (DQK == 16) {
    mmaS_SS(C, qa0, kd0);
  } else {
    const uint64_t kd1 = kd0 + 2ull, qa1 = qa0 + 2ull;
    mmaS_SS(C, qa0, kd0); mmaS_SS(C, qa1, kd1);
  }
  wgCommit();
}

#if LF_BILINEAR_QK_D16
template <int N, bool IS_LAST, int STG, bool BIAS_PRE = false, bool BIAS_T = false, int DQK = 32, bool MASK64 = false>
#else
template <int N, bool IS_LAST, int STG, bool BIAS_PRE = false, bool BIAS_T = false, bool MASK64 = false>
#endif
FL90_DEVI void loadQK16_4x4(int tq, int t, int s, uint32_t ph, int n, int tig,
                            uint64_t* full, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                            uint32_t kd0Lo, uint64_t qa0, uint64_t qa1, uint32_t (&S)[16]) {
  if constexpr (!BIAS_PRE) {
    if (tq == 0) barWait(full + s, ph);
    loadBias4x4<N, STG, BIAS_T>(tq, s, bBase0, bBase1, bBase2, bBase3, S);
  }
  if constexpr (IS_LAST) {
    if constexpr (MASK64) {
      maskTail64(t, n, tig, S);
    } else {
      const int baseJ = t * BK + 2 * tig;
#pragma unroll
      for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
        const int j = baseJ + nb * 8;
        if (j + 1 >= n) {
          if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
          else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
        }
      }
    }
  }
#if !LF_BILINEAR_QK_D16
  constexpr int DQK = 32;
#endif
  fenceR(S); wgFence();
  constexpr uint64_t KD_HI = (DQK == 16)
      ? (((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62))
      : (((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62));
  const uint32_t kdLo = kd0Lo + (uint32_t)s * (STG >> 4);
  const uint64_t kd0 = KD_HI | (uint64_t)kdLo;
  if constexpr (DQK == 16) {
    (void)qa1;
    if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); }
    else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); }
    else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); }
    else { mmaS_SS(S, qa0, kd0); }
  } else {
    const uint64_t kd1 = kd0 + 2ull;
    if constexpr (N == 16) { mmaSTail_SS(S, qa0, kd0); mmaSTail_SS(S, qa1, kd1); }
    else if constexpr (N == 32) { mmaSHalf_SS(S, qa0, kd0); mmaSHalf_SS(S, qa1, kd1); }
    else if constexpr (N == 48) { mmaS48_SS(S, qa0, kd0); mmaS48_SS(S, qa1, kd1); }
    else { mmaS_SS(S, qa0, kd0); mmaS_SS(S, qa1, kd1); }
  }
  wgCommit();
}

template <int N, bool IS_LAST, int STG, bool SKIP_BIAS = false, bool NO_FENCE = false, bool BIAS_T = false, bool MASK32 = false>
FL90_DEVI void loadQK8_4x4(int tq, int t, int s, uint32_t ph, int n, int tig,
                           uint64_t* full, uint32_t bBase0, uint32_t bBase1, uint32_t bBase2, uint32_t bBase3,
                           uint32_t kd0Lo, uint64_t qa, uint32_t (&S)[16]) {
  if constexpr (!SKIP_BIAS) {
    if (tq == 0) barWait(full + s, ph);
    loadBias4x4<N, STG, BIAS_T>(tq, s, bBase0, bBase1, bBase2, bBase3, S);
  }
  if constexpr (IS_LAST) {
    const int baseJ = t * BK + 2 * tig;
    if constexpr (MASK32 && (N == 32 || N == 64)) {
#pragma unroll
      for (int nb = N / 8 - 4; nb < N / 8; ++nb) {
        selectTail8(S[2 * nb], S[2 * nb + 1], baseJ + nb * 8, n);
      }
    } else {
#pragma unroll
    for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
      const int j = baseJ + nb * 8;
      if (j + 1 >= n) {
        if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
        else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
      }
    }
    }
  }
  if constexpr (!NO_FENCE) { fenceR(S); wgFence(); }
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
  if constexpr (N == 16) mmaS8Tail_SS(S, qa, kd);
  else if constexpr (N == 32) mmaS8Half_SS(S, qa, kd);
  else if constexpr (N == 48) mmaS8_48_SS(S, qa, kd);
  else mmaS8_SS(S, qa, kd);
  wgCommit();
}

// Four lanes' 2-byte pairs of four 8-element groups to one group a lane, and back (a transpose is its own inverse).
FL90_DEVI uint2 lanes4x4(int tig, uint32_t w0, uint32_t w1) {
  const uint32_t r = __shfl_xor_sync(0xffffffffu, (tig & 2) ? w0 : w1, 2);
  const uint32_t a = (tig & 2) ? r : w0, b = (tig & 2) ? w1 : r;
  const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? ((a & 0xffffu) | (b << 16)) : ((a >> 16) | (b & 0xffff0000u)), 1);
  return (tig & 1) ? make_uint2((s & 0xffffu) | (a & 0xffff0000u), (s >> 16) | (b & 0xffff0000u))
                   : make_uint2((a & 0xffffu) | (s << 16), (b & 0xffffu) | (s & 0xffff0000u));
}
#if defined(LF_FL8_4X4_HOT) && LF_FL8_GATE_L2
// Transpose four groups of four 16-bit words across four adjacent lanes.
// Transpose lane bit 1, then use three selectors for lane bit 0. The same
// permutation serves both the incoming gate and the outgoing gated bytes.
FL90_DEVI uint2 lanesGated4x4(int tig, uint32_t w0, uint32_t w1) {
  const bool hi = (tig & 2) != 0, odd = (tig & 1) != 0;
  const uint32_t r = __shfl_xor_sync(~0u, hi ? w0 : w1, 2);
  const uint32_t a = hi ? r : w0, b = hi ? w1 : r;
  const uint32_t t = __byte_perm(a, b, odd ? 0x5410 : 0x7632);
  const uint32_t x = __shfl_xor_sync(~0u, t, 1);
  return make_uint2(__byte_perm(a, x, odd ? 0x3254 : 0x5410),
                    __byte_perm(b, x, odd ? 0x3276 : 0x7610));
}
#endif
// (the same for 4-byte pairs)
FL90_DEVI void lanes4x4w(int tig, uint32_t (&r)[4]) {
  const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1), s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
  const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01, q0 = (tig & 1) ? s23 : r[2], q1 = (tig & 1) ? r[3] : s23;
  const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0, 2), u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1, 2);
  if (tig & 2) { r[0] = u0; r[1] = u1; r[2] = q0; r[3] = q1; } else { r[0] = p0; r[1] = p1; r[2] = u0; r[3] = u1; }
}
FL90_DEVI float gateF(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); }
FL90_DEVI float gate16(float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); }
#ifndef LF_E8_UNPACK_MOV
#define LF_E8_UNPACK_MOV 1
#endif
FL90_DEVI float2 e4x2f(uint32_t u16) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
  return __half22float2(asH2(h2));
}
FL90_DEVI float2 e4x2fWord(uint32_t w, bool hi) {
  uint32_t h2;
#if LF_E8_UNPACK_MOV
  if (hi) asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(h2) : "r"(w));
  else    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(h2) : "r"(w));
#else
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)(hi ? (w >> 16) : (w & 0xffffu))));
#endif
  return __half22float2(asH2(h2));
}

#ifndef LF_FL8_GPRE
#define LF_FL8_GPRE 1
#endif
#ifndef LF_FL16_GPRE
#define LF_FL16_GPRE 1
#endif
#ifndef LF_FL8_VCORR_PRE
#define LF_FL8_VCORR_PRE 1
#endif
// The gate words of one writeOut4x4 call (GATED == 1, or GATED == 2 with E4M3 p.qBytes), loaded ahead so an item's
// loads are all in flight before its first store: p.out and p.gate8 may alias as far as the compiler knows, so
// otherwise every load waits behind the previous store.
struct GPre4x4 { uint2 w[2]; };
#if LF_WIDE_KV16_PACK
template <bool VSUB, int GATED, bool KV_PACK = false>
#else
template <bool VSUB, int GATED>
#endif
FL90_DEVI GPre4x4 gatePre4x4(const Params& p, int row0, int wg, int h, int qOff, int warp, int g, int tig) {
  GPre4x4 r{};
  if constexpr (GATED == 1 && LF_FL8_GPRE) {
    const bool live = row0 + wg < p.rows;
    const size_t W8 = (size_t)p.heads * 32;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int i = qOff + warp * 16 + side * 8 + g;
      r.w[side] = make_uint2(0u, 0u);
      if (live && i < p.n) r.w[side] = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * (VSUB ? 2 : 8) * W8 + (VSUB ? 1 : 6) * W8 + h * 32 + tig * 8);
    }
  } else if constexpr (GATED == 2 && LF_FL16_GPRE && LF_Q16_BYTES != 0 && VSUB) {
    if (p.qBytes) {
      const bool live = row0 + wg < p.rows;
      const size_t W2 = (size_t)p.heads * 32;
#if LF_WIDE_KV16_PACK
      if constexpr (KV_PACK) {
        const size_t gStride = p.pv8tPack ? (2 * W2) : (8 * W2);
        const size_t gOff = p.pv8tPack ? W2 : (6 * W2);
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int i = qOff + warp * 16 + side * 8 + g;
          r.w[side] = make_uint2(0u, 0u);
          if (live && i < p.n) {
            r.w[side] = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * gStride + gOff + h * 32 + tig * 8);
          }
        }
      } else {
#pragma unroll
        for (int side = 0; side < 2; ++side) {
          const int i = qOff + warp * 16 + side * 8 + g;
          r.w[side] = make_uint2(0u, 0u);
          if (live && i < p.n) {
            r.w[side] = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * 8 * W2 + 6 * W2 + h * 32 + tig * 8);
          }
        }
      }
#else
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int i = qOff + warp * 16 + side * 8 + g;
        r.w[side] = make_uint2(0u, 0u);
        if (live && i < p.n) {
          r.w[side] = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * 8 * W2 + 6 * W2 + h * 32 + tig * 8);
        }
      }
#endif
    }
  }
  return r;
}
// V-Smooth p.vCorr is a read-only [heads, 32] vector invariant across both sides and all 3-4 writeOut4x4 calls of an
// item; loading it once via __ldg avoids 24-32 redundant LDG.64s serialized behind p.out stores.
struct VCorr4x4 { float2 v[4]; };
template <bool VSUB>
FL90_DEVI VCorr4x4 vcorrPre4x4(const Params& p, int h, int tig) {
  VCorr4x4 r{};
  if constexpr (VSUB && LF_FL8_VCORR_PRE) {
    if (p.vCorr) {
      const float* vc = p.vCorr + h * 32 + 2 * tig;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        r.v[et] = __ldg(reinterpret_cast<const float2*>(vc + 8 * et));
      }
    }
#if LF_FL8_EPILOGUE_OPT
    else {
      const float vs = -p.vShift;
#pragma unroll
      for (int et = 0; et < 4; ++et) r.v[et] = make_float2(vs, vs);
    }
#endif
  }
  return r;
}
#if LF_BILINEAR_QK_D16
#if LF_WIDE_KV16_PACK
template <bool APPROX, bool VSUB = false, bool GATHER_E8 = false, int GATED = 0, bool PIN_OVF = false, bool HAS_GLUT = false, int DQK = 32, bool KV_PACK = false>   // (GATED: 1 e4m3 out and gates, 2 bf16 out and f16 gates)
#else
template <bool APPROX, bool VSUB = false, bool GATHER_E8 = false, int GATED = 0, bool PIN_OVF = false, bool HAS_GLUT = false, int DQK = 32>   // (GATED: 1 e4m3 out and gates, 2 bf16 out and f16 gates)
#endif
#else
#if LF_WIDE_KV16_PACK
template <bool APPROX, bool VSUB = false, bool GATHER_E8 = false, int GATED = 0, bool PIN_OVF = false, bool HAS_GLUT = false, bool KV_PACK = false>   // (GATED: 1 e4m3 out and gates, 2 bf16 out and f16 gates)
#else
template <bool APPROX, bool VSUB = false, bool GATHER_E8 = false, int GATED = 0, bool PIN_OVF = false, bool HAS_GLUT = false>   // (GATED: 1 e4m3 out and gates, 2 bf16 out and f16 gates)
#endif
#endif
FL90_DEVI void writeOut4x4(const Params& p, int row0, int wg, int h, int qOff,
                           int warp, int g, int tig, const PVAcc4x4& acc, uint32_t ovfMask, uint32_t ovfBitLo,
                           const float* gateLut = nullptr, const GPre4x4* gp = nullptr, const VCorr4x4* vcPre = nullptr
#if LF_FL8_EPILOGUE_OPT
                           , uint32_t* badAccum = nullptr
#endif
                           ) {
  const bool live = row0 + wg < p.rows;
#if LF_FL8_LONG_DIAG
  // Only the ungated packed 8-bit path. Its launcher always obtains
  // p.pvOvf from pvOvfDev(). The reductions include only live outputs.
  if constexpr (APPROX && VSUB && GATED == 0) {
    if (p.n > 2048 && p.n <= 4096 && p.heads == 4 && p.pv8t && p.pv8tPack && p.pvOvf) {
      unsigned num = 0, den = 0;
      auto absMax = [](unsigned h) { return max(h & 0x7fffu, (h >> 16) & 0x7fffu); };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        if (live && qOff + warp * 16 + side * 8 + g < p.n) {
          den = max(den, absMax(acc.l[side]));
#pragma unroll
          for (int et = 0; et < 4; ++et) num = max(num, absMax(acc.o[2 * et + side]));
        }
      }
      num = __reduce_max_sync(~0u, num);
      den = __reduce_max_sync(~0u, den);
      if ((threadIdx.x & 31u) == 0u) {
        unsigned* bins = p.pvOvf + 2 + 2 * (blockIdx.x % LONG_PV_BINS);
        atomicMax(bins, num);
        atomicMax(bins + 1, den);
        if (blockIdx.x == 0 && threadIdx.x == 0) atomicMax(p.pvOvf + 1, (unsigned)p.n);
      }
    }
  }
#endif
  const float inv0 = acc.inv(0, 1.f), inv1 = acc.inv(1, 1.f);
  uint32_t bad = 0u;
#if defined(LF_FL16_4X4_TU) && LF_O16_BYTES != 0 && LF_FL16_LEAN
  if constexpr (APPROX && GATED == 0 && !GATHER_E8) {
    if (p.out8) {
      const size_t oPsL = p.outPosStride;
      const int byteOff = ((tig >> 1) << 3) + ((tig & 1) << 4);
      const size_t oOffL = (size_t)(row0 + wg) * p.outRowStride
                         + (size_t)(qOff + warp * 16 + g) * oPsL + h * 32 + byteOff;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        const bool ok = live && i < p.n;
        uint32_t e0, e1, e2, e3;
        if constexpr (VSUB) {
          e0 = acc.packOutSubE8(0, side, inv, p.vShift);
          e1 = acc.packOutSubE8(1, side, inv, p.vShift);
          e2 = acc.packOutSubE8(2, side, inv, p.vShift);
          e3 = acc.packOutSubE8(3, side, inv, p.vShift);
        } else {
          e0 = acc.packOutE8(0, side, inv);
          e1 = acc.packOutE8(1, side, inv);
          e2 = acc.packOutE8(2, side, inv);
          e3 = acc.packOutE8(3, side, inv);
        }
        const uint32_t w0 = e0 | (e1 << 16), w1 = e2 | (e3 << 16);
        const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
        const uint2 out2 = (tig & 1) ? make_uint2(s, w1) : make_uint2(w0, s);
        const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
        uint32_t bd = expCarry2_4(acc.sideMax(ao, side));
        if (((acc.l[side] & 0x7fffu) == 0u) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) { bd |= 0x80008000u; }
        if constexpr (PIN_OVF) { bd |= (ovfMask & 0x80008000u); }
        if (ok) *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (oOffL + (side ? (size_t)8 * oPsL : (size_t)0))) = out2;
        bad |= ok ? bd : 0u;
      }
#if LF_FL8_EPILOGUE_OPT
      if (badAccum) { *badAccum |= bad; }
      else if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
#else
      if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
#endif
      return;
    }
  }
#endif
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const float inv = side ? inv1 : inv0;
    const int i = qOff + warp * 16 + side * 8 + g;
    if constexpr (GATED == 2) {
      const bool on = live && i < p.n;
      const size_t W2 = (size_t)p.heads * 32;
      uint32_t r[4];
      if constexpr (LF_Q16_BYTES != 0 && APPROX) {
        if (p.qBytes) {
          uint2 gw = make_uint2(0u, 0u);
          if (LF_FL16_GPRE && gp) {
            gw = gp->w[side];
          } else if (on) {
#if LF_WIDE_KV16_PACK
            if constexpr (KV_PACK) {
              const size_t gStride = p.pv8tPack ? (2 * W2) : (8 * W2);
              const size_t gOff = p.pv8tPack ? W2 : (6 * W2);
              gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * gStride + gOff + h * 32 + tig * 8);
            } else {
              gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * 8 * W2 + 6 * W2 + h * 32 + tig * 8);
            }
#else
            gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * 8 * W2 + 6 * W2 + h * 32 + tig * 8);
#endif
          }
          gw = lanes4x4(tig, gw.x, gw.y);
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float2 fv = __half22float2(asH2(acc.o[2 * et + side]));
            const uint32_t gh = (et & 2) ? gw.y : gw.x;
            float g0, g1;
            if constexpr (HAS_GLUT) {
              const uint32_t u16 = (et & 1) ? (gh >> 16) : (gh & 0xffffu);
              g0 = gateLut[u16 & 0xffu];
              g1 = gateLut[u16 >> 8];
            } else {
              const float2 gv = e4x2fWord(gh, (et & 1) != 0);
              g0 = gate16(gv.x);
              g1 = gate16(gv.y);
            }
            const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * g0, fv.y * inv * g1);
            r[et] = *reinterpret_cast<const uint32_t*>(&b);
          }
        } else {
#if LF_BILINEAR_QK_D16
          constexpr size_t G_ROW_MUL = (DQK == 16) ? 3u : 4u;
          constexpr size_t G_OFF_MUL = (DQK == 16) ? 2u : 3u;
#else
          constexpr size_t G_ROW_MUL = 4u;
          constexpr size_t G_OFF_MUL = 3u;
#endif
          uint32_t gw[4] = {0u, 0u, 0u, 0u};
          if (on) {
            const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(p.gate8) + ((size_t)(row0 + wg) * p.n + i) * G_ROW_MUL * W2 + G_OFF_MUL * W2 + h * 32 + tig * 8);
            gw[0] = v.x; gw[1] = v.y; gw[2] = v.z; gw[3] = v.w;
          }
          lanes4x4w(tig, gw);
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            const float2 fv = __half22float2(asH2(acc.o[2 * et + side])), gv = __half22float2(asH2(gw[et]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gateF(gv.x), fv.y * inv * gateF(gv.y));
            r[et] = *reinterpret_cast<const uint32_t*>(&b);
          }
        }
      } else {
#if LF_BILINEAR_QK_D16
        constexpr size_t G_ROW_MUL = (DQK == 16) ? 3u : 4u;
        constexpr size_t G_OFF_MUL = (DQK == 16) ? 2u : 3u;
#else
        constexpr size_t G_ROW_MUL = 4u;
        constexpr size_t G_OFF_MUL = 3u;
#endif
        uint32_t gw[4] = {0u, 0u, 0u, 0u};
        if (on) {
          const uint4 v = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(p.gate8) + ((size_t)(row0 + wg) * p.n + i) * G_ROW_MUL * W2 + G_OFF_MUL * W2 + h * 32 + tig * 8);
          gw[0] = v.x; gw[1] = v.y; gw[2] = v.z; gw[3] = v.w;
        }
        lanes4x4w(tig, gw);
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          const float2 fv = __half22float2(asH2(acc.o[2 * et + side])), gv = __half22float2(asH2(gw[et]));
          const __nv_bfloat162 b = __floats2bfloat162_rn(fv.x * inv * gateF(gv.x), fv.y * inv * gateF(gv.y));
          r[et] = *reinterpret_cast<const uint32_t*>(&b);
        }
      }
      lanes4x4w(tig, r);
      if (on) {
        *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + tig * 8) = make_uint4(r[0], r[1], r[2], r[3]);
        const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
        bad |= expCarry2_4(acc.sideMax(ao, side));
        if (!isfinite(inv)) bad |= 0x80008000u;
        if constexpr (APPROX) {
          if (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo)) { bad |= 0x80008000u; }
        }
        if constexpr (PIN_OVF) bad |= (ovfMask & 0x80008000u);
      }
    } else if constexpr (GATED == 1) {
      // (e4m3 out in the elements' own order, through the gates: x16 e4m3 of the row's own query tile)
      const bool on = live && i < p.n;
      const size_t W8 = (size_t)p.heads * 32;
      uint2 gw = make_uint2(0u, 0u);
      if (LF_FL8_GPRE && gp) gw = gp->w[side];
      else if (on) gw = *reinterpret_cast<const uint2*>(p.gate8 + ((size_t)(row0 + wg) * p.n + i) * (VSUB ? 2 : 8) * W8 + (VSUB ? 1 : 6) * W8 + h * 32 + tig * 8);
#if defined(LF_FL8_4X4_HOT) && LF_FL8_GATE_L2
      gw = lanesGated4x4(tig, gw.x, gw.y);
#else
      gw = lanes4x4(tig, gw.x, gw.y);
#endif
      const float num = inv * p.e8Sc;
#if LF_VSMOOTH_WIDE
      const float cm = (inv > 0.f && isfinite(inv)) ? 1.f : 0.f;
#endif
      uint32_t e[4];
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const float2 fv = __half22float2(asH2(acc.o[2 * et + side]));
        const uint32_t gh = (et & 2) ? gw.y : gw.x;
        float g0, g1;
        if constexpr (HAS_GLUT) {
          const uint32_t u16 = (et & 1) ? (gh >> 16) : (gh & 0xffffu);
          g0 = gateLut[u16 & 0xffu];
          g1 = gateLut[(u16 >> 8) & 0xffu];
        } else {
          const float2 gv = e4x2fWord(gh, (et & 1) != 0);
          g0 = gate16(gv.x);
          g1 = gate16(gv.y);
        }
#if LF_VSMOOTH_WIDE
        float ox = fv.x * num, oy = fv.y * num;
        if constexpr (VSUB) {
          if (p.vCorr) {
            const float2 vc = (LF_FL8_VCORR_PRE && vcPre)
                ? vcPre->v[et]
                : (LF_FL8_VCORR_PRE
                    ? __ldg(reinterpret_cast<const float2*>(p.vCorr + h * 32 + 8 * et + 2 * tig))
                    : *reinterpret_cast<const float2*>(p.vCorr + h * 32 + 8 * et + 2 * tig));
            ox = fmaf(vc.x * cm, p.e8Sc, ox);
            oy = fmaf(vc.y * cm, p.e8Sc, oy);
          }
        }
        uint16_t q;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q) : "f"(ox * g0), "f"(oy * g1));
#else
        uint16_t q;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(q) : "f"(fv.x * num * g0), "f"(fv.y * num * g1));
#endif
        e[et] = q;
      }
#if defined(LF_FL8_4X4_HOT) && LF_FL8_GATE_L2
      const uint2 out2 = lanesGated4x4(tig, e[0] | (e[1] << 16), e[2] | (e[3] << 16));
#else
      const uint2 out2 = lanes4x4(tig, e[0] | (e[1] << 16), e[2] | (e[3] << 16));
#endif
      if (on) {
#ifndef LF_FL8_OUT_L2LAST
#define LF_FL8_OUT_L2LAST 0
#endif
        uint2* outPtr = reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                                 + (size_t)i * p.outPosStride + h * 32 + tig * 8);
#if LF_FL8_OUT_L2LAST && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        {
          uint64_t outPol;
          asm("createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 %0, 1.0;\n" : "=l"(outPol));
          asm volatile("st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n"
                       :: "l"(outPtr), "r"(out2.x), "r"(out2.y), "l"(outPol) : "memory");
        }
#else
        *outPtr = out2;
#endif
        const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
        bad |= expCarry2_4(acc.sideMax(ao, side));
        if (!isfinite(inv)) bad |= 0x80008000u;
        if constexpr (APPROX) {
          if (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo)) { bad |= 0x80008000u; }
        }
        if constexpr (PIN_OVF) bad |= (ovfMask & 0x80008000u);
      }
    } else if constexpr (GATHER_E8) {
      uint32_t e0, e1, e2, e3;
      if constexpr (VSUB) {
#if LF_FL8_EPILOGUE_OPT
        // The denominator adds nonnegative packed weights against positive constants.
        // sideMax includes l, so a nonfinite l or reciprocal flags the seed for replay.
        // On live rows that survive the checks, l is positive and finite and cm is one.
        if (APPROX && LF_FL8_VCORR_PRE && vcPre && badAccum) {
          e0 = acc.packOutAddE8(0, side, inv, vcPre->v[0]);
          e1 = acc.packOutAddE8(1, side, inv, vcPre->v[1]);
          e2 = acc.packOutAddE8(2, side, inv, vcPre->v[2]);
          e3 = acc.packOutAddE8(3, side, inv, vcPre->v[3]);
        } else
#endif
        if (p.vCorr) {
          const float cm = (inv > 0.f && isfinite(inv)) ? 1.f : 0.f;
          const float* vc = p.vCorr + h * 32 + 2 * tig;
          auto loadVc = [&](int et) -> float2 {
            const float2 v = (LF_FL8_VCORR_PRE && vcPre)
                ? vcPre->v[et]
                : (LF_FL8_VCORR_PRE
                    ? __ldg(reinterpret_cast<const float2*>(vc + 8 * et))
                    : *reinterpret_cast<const float2*>(vc + 8 * et));
            return make_float2(v.x * cm, v.y * cm);
          };
          e0 = acc.packOutAddE8(0, side, inv, loadVc(0));
          e1 = acc.packOutAddE8(1, side, inv, loadVc(1));
          e2 = acc.packOutAddE8(2, side, inv, loadVc(2));
          e3 = acc.packOutAddE8(3, side, inv, loadVc(3));
        } else {
          e0 = acc.packOutSubE8(0, side, inv, p.vShift);
          e1 = acc.packOutSubE8(1, side, inv, p.vShift);
          e2 = acc.packOutSubE8(2, side, inv, p.vShift);
          e3 = acc.packOutSubE8(3, side, inv, p.vShift);
        }
      } else {
        e0 = acc.packOutE8(0, side, inv);
        e1 = acc.packOutE8(1, side, inv);
        e2 = acc.packOutE8(2, side, inv);
        e3 = acc.packOutE8(3, side, inv);
      }
      const uint32_t w0 = e0 | (e1 << 16), w1 = e2 | (e3 << 16);
      const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
      if (live && i < p.n) {
        const uint2 out2 = (tig & 1) ? make_uint2(s, w1) : make_uint2(w0, s);
        const int byteOff = ((tig >> 1) << 3) + ((tig & 1) << 4);
        *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + byteOff) = out2;
        const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
        bad |= expCarry2_4(acc.sideMax(ao, side));
        if constexpr (APPROX) {
          if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) { bad |= 0x80008000u; }
        }
      }
    } else {
#if defined(LF_FL16_4X4_TU) && LF_O16_BYTES != 0 && !LF_FL16_LEAN
      if constexpr (APPROX) {
        if (p.out8) {
          uint32_t e0, e1, e2, e3;
          if constexpr (VSUB) {
            e0 = acc.packOutSubE8(0, side, inv, p.vShift);
            e1 = acc.packOutSubE8(1, side, inv, p.vShift);
            e2 = acc.packOutSubE8(2, side, inv, p.vShift);
            e3 = acc.packOutSubE8(3, side, inv, p.vShift);
          } else {
            e0 = acc.packOutE8(0, side, inv);
            e1 = acc.packOutE8(1, side, inv);
            e2 = acc.packOutE8(2, side, inv);
            e3 = acc.packOutE8(3, side, inv);
          }
          const uint32_t w0 = e0 | (e1 << 16), w1 = e2 | (e3 << 16);
          const uint32_t s = __shfl_xor_sync(0xffffffffu, (tig & 1) ? w0 : w1, 1);
          if (live && i < p.n) {
            const uint2 out2 = (tig & 1) ? make_uint2(s, w1) : make_uint2(w0, s);
            const int byteOff = ((tig >> 1) << 3) + ((tig & 1) << 4);
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * 32 + byteOff) = out2;
            const uint32_t ao[4] = { acc.o[side], acc.o[2 + side], acc.o[4 + side], acc.o[6 + side] };
            bad |= expCarry2_4(acc.sideMax(ao, side));
            if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) { bad |= 0x80008000u; }
            if constexpr (PIN_OVF) bad |= (ovfMask & 0x80008000u);
          }
          continue;
        }
      }
#endif
      uint32_t r[4];
#if LF_FL8_EPILOGUE_OPT
      if (VSUB && APPROX && LF_FL8_VCORR_PRE && vcPre && badAccum) {
#pragma unroll
        for (int et = 0; et < 4; ++et) r[et] = acc.packOutAdd(et, side, inv, vcPre->v[et]);
      } else
#endif
      {
#pragma unroll
        for (int et = 0; et < 4; ++et) {
          if constexpr (VSUB) {
            if (p.vCorr) {
              const float cm = (inv > 0.f && isfinite(inv)) ? 1.f : 0.f;
              const float2 v = (LF_FL8_VCORR_PRE && vcPre)
                  ? vcPre->v[et]
                  : (LF_FL8_VCORR_PRE
                      ? __ldg(reinterpret_cast<const float2*>(p.vCorr + h * 32 + 8 * et + 2 * tig))
                      : *reinterpret_cast<const float2*>(p.vCorr + h * 32 + 8 * et + 2 * tig));
              r[et] = acc.packOutAdd(et, side, inv, make_float2(v.x * cm, v.y * cm));
            } else {
              r[et] = acc.packOutSub(et, side, inv, p.vShift);
            }
          } else {
            r[et] = acc.packOut(et, side, inv);
          }
        }
      }
      const uint32_t s01 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
      const uint32_t s23 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[2] : r[3], 1);
      const uint32_t p0 = (tig & 1) ? s01 : r[0], p1 = (tig & 1) ? r[1] : s01;
      const uint32_t q0v = (tig & 1) ? s23 : r[2], q1v = (tig & 1) ? r[3] : s23;
      const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p0 : q0v, 2);
      const uint32_t u1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? p1 : q1v, 2);
      if (live && i < p.n) {
        const uint4 out4 = (tig & 2) ? make_uint4(u0, u1, q0v, q1v) : make_uint4(p0, p1, u0, u1);
        *reinterpret_cast<uint4*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                  + (size_t)i * p.outPosStride + h * 32 + tig * 8) = out4;
        bad |= expCarry2_4(acc.sideMax(r, side));
        if constexpr (APPROX) {
          if (!isfinite(inv) || (ovfMask & (side ? (ovfBitLo << 1) : ovfBitLo))) { bad |= 0x80008000u; }
        }
        if constexpr (PIN_OVF) bad |= (ovfMask & 0x80008000u);
      }
    }
  }
#if LF_FL8_EPILOGUE_OPT
  if (badAccum) { *badAccum |= bad; }
  else if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
#else
  if ((bad & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); }
#endif
}
#endif


}  // namespace fl90
