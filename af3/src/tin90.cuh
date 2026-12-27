// tin90.cuh - the triangle multiplication's input kernel on Hopper (sm_90a), triIn256K's contract (fused256.cuh) at 128 channels for a
// bf16 pair, e4m3 planes and an f16 gate: with x = LN(pair row), a[ch] = (x Wp[:, 2 ch]) sigmoid(x Wgate[:, 2 ch]) mask and b[ch]
// likewise from column 2 ch + 1, channel-major over the padded plane, and t2 = x Wg, [Lp Lp][C] - or, T, the pair and the mask read
// transposed and t2 written at the transposed row (the incoming direction in the outgoing layout).
// Persistent blocks of two warpgroups, each streaming 64-position tiles of one padded row through two stages of its own: the pair
// tile by TMA (a 3-d map: T's 64 pair rows are one box), into registers by ldmatrix as the A fragments, the LayerNorm taken there;
// the 640-column weight resident (K-major, 160 KB); five m64n128k16 products a tile - the projection and its gate twice, then the
// gating linear - the planes packed e4m3 and laid channel-major by stmatrix.trans, two tokens an element (the planes' tokens
// thereby permuted within each sixteen, a and b alike: the axis the contraction sums over), the gate staged f16, all three stored
// by TMA out of the stage the tile came in.
#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include "gin90.cuh"
#include <cuda_fp8.h>

#ifndef OPUS_PF_TMAPS
#define OPUS_PF_TMAPS
template <class... M> __device__ __forceinline__ void pfTmaps(const M*... m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const void* const ms[] = { static_cast<const void*>(m)... };
#pragma unroll
  for (const void* x : ms) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(x) : "memory"); }
#endif
}
#endif

namespace tin90 {
__device__ __forceinline__ uint32_t packB2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
constexpr int C = 128, KS = C / 16, R = 2, NTHR = R * 128, STG = 16384;
// (P16: the planes bf16 - the path without the 8-bit forms. A 64-channel block of a and b is then 16 KB, a whole stage: the
// first block is staged in the tile's own stage and the second in 16 KB a warpgroup of its own, PL_O)
template <bool GATE = true, int NST = 2, bool P16 = false, int RR = R, bool E8 = false> struct Lay {
  static constexpr int NB = GATE ? 5 : 4, WCH = NB * 128 * 128;      // (a 64-channel k-chunk of the weight: 80 KB with gate, 64 KB without)
  // (E8: the e4m3 weight is 64 KB whole - the 64 KB freed can hold a third tile stage a warpgroup)
  static constexpr int W_O = RR * NST * STG, GB_O = W_O + (E8 ? 65536 : 2 * WCH), BAR_O = GB_O + 2 * C * 4;
  static constexpr int PL_O = (BAR_O + (RR * NST + 1) * 8 + 1023) / 1024 * 1024, PL_B = P16 ? RR * STG : 0;
  static constexpr int SMEM = P16 ? PL_O + PL_B : BAR_O + (RR * NST + 1) * 8;
};
static_assert(Lay<false, 2, true>::SMEM <= 232448, "tin90 P16 shared memory");
static_assert(Lay<true, 2>::SMEM <= 232448 && Lay<false, 2>::SMEM <= 232448 && Lay<false, 3>::SMEM <= 232448, "tin90 shared memory");
static_assert(Lay<false, 2, false, 3>::SMEM <= 232448, "tin90 three-warpgroup shared memory");
static_assert(Lay<false, 3, false, 3, true>::SMEM <= 232448, "tin90 three-warpgroup E8 three-stage shared memory");

struct Params {
  CUtensorMap mp;            // the pair bf16 [L][L][C]: dims {C, L, L}, box {64, 64, 1} (T: {64, 1, 64}), 128B swizzle
  CUtensorMap ma, mb;        // the planes e4m3 [C][Lp][Lp]: dims {Lp, Lp, C}, box {64, 1, 64}
  CUtensorMap mt;            // the gate f16 [Lp][Lp][C]: dims {C, Lp, Lp}, box {64, 64, 1} (T: {64, 1, 64}), 128B swizzle (unused when !GATE)
  CUtensorMap mw;            // the weights K-major f16 [640 or 512 (n)][C (k)]: dims {C, 640|512, 1}, box {64, 128, 1}, 128B swizzle
  const float* gamma; const float* beta; const float* mask;
  const float* bias;         // (AlphaFold 2's: the projection's [2 C], the gate's [2 C], the gating linear's [C], in the weights' column order; or null)
  int L, Lp, tilesRow, tiles; bool T;
  bool pk = false;           // (opus: the 16-bit planes' gated product in packed bf16x2 - AF3_TIN_PK, default on)
  uint8_t ptrimBits = 0;     // (#1171: 16a2 PTRIM16 1-AND dropped-bit count 3..6; fits in existing padding)
  // (opus, LNH: the single track's pair logits of the block before - LN(pair) W_lnh, 16 heads, f32 head-major [16][stride] - off
  // this kernel's own normalised rows: the zero-sum fold's (z + 1/4) fragments against the lnh weight folded the same way, lnhPacked.
  // The three-warpgroup folded forms only; null: none)
  const uint4* lnhW = nullptr; float* lnhOut = nullptr; long long lnhStride = 0;
  int lnhHalf = 0;                     // (claude, AF3_ST_PLH: the logits stored f16, lnhOut then a half buffer, lnhStride in halves)
  int pdlTrig = 0;
  int rowShift = 0;
  int edgeRot = 0;
  int wLate = 0;
  uint32_t trMul = 0, trSh = 0;
};
inline void setTilesRow(Params& p, int tr) {
  p.tilesRow = tr;
  if (tr <= 1) { p.trMul = 0; p.trSh = 0; }
  else {
    const uint32_t s = (uint32_t)(31 - __builtin_clz((unsigned)(tr - 1)));
    p.trMul = (uint32_t)(((1ULL << (32 + s)) + (uint64_t)tr - 1ULL) / (uint64_t)tr);
    p.trSh = s;
  }
}

#if LF_GIN90
// (opus-55-opt-h100: each product's first k-step is tr90::mmaRS0, D = A B - the 128 accumulator-zeroing MOVs a tile a
// thread were 9% of the kernel's instructions, and under the power cap instructions are time)
// one m64n128 product of the fragments against weight rows 128 G .. (k-chunks WCH bytes apart)
template <int G, int WCH>
__device__ __forceinline__ void prod(float (&acc)[64], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS; using tr90::mmaRS0;
  mmaRS0<G * 16384>(acc, fa[0], lo, hi); mmaRS<G * 16384 + 32>(acc, fa[1], lo, hi); mmaRS<G * 16384 + 64>(acc, fa[2], lo, hi); mmaRS<G * 16384 + 96>(acc, fa[3], lo, hi);
  mmaRS<WCH + G * 16384>(acc, fa[4], lo, hi); mmaRS<WCH + G * 16384 + 32>(acc, fa[5], lo, hi);
  mmaRS<WCH + G * 16384 + 64>(acc, fa[6], lo, hi); mmaRS<WCH + G * 16384 + 96>(acc, fa[7], lo, hi);
}
template <int OFF>
__device__ __forceinline__ void mmaRS64_0(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
      "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
      "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
      "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int P, int WCH>
__device__ __forceinline__ void prod64(float (&acc)[32], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS64;
  mmaRS64_0<P * 8192>(acc, fa[0], lo, hi); mmaRS64<P * 8192 + 32>(acc, fa[1], lo, hi);
  mmaRS64<P * 8192 + 64>(acc, fa[2], lo, hi); mmaRS64<P * 8192 + 96>(acc, fa[3], lo, hi);
  mmaRS64<WCH + P * 8192>(acc, fa[4], lo, hi); mmaRS64<WCH + P * 8192 + 32>(acc, fa[5], lo, hi);
  mmaRS64<WCH + P * 8192 + 64>(acc, fa[6], lo, hi); mmaRS64<WCH + P * 8192 + 96>(acc, fa[7], lo, hi);
}
template <int OFF>
__device__ __forceinline__ void mmaRS64H_0(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1, 0;\n}\n"
    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
      "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
__device__ __forceinline__ void mmaRS64H(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1, 0;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
      "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int P, int WCH>
__device__ __forceinline__ void prod64H(uint32_t (&acc)[16], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS64H_0<P * 8192>(acc, fa[0], lo, hi); mmaRS64H<P * 8192 + 32>(acc, fa[1], lo, hi);
  mmaRS64H<P * 8192 + 64>(acc, fa[2], lo, hi); mmaRS64H<P * 8192 + 96>(acc, fa[3], lo, hi);
  mmaRS64H<WCH + P * 8192>(acc, fa[4], lo, hi); mmaRS64H<WCH + P * 8192 + 32>(acc, fa[5], lo, hi);
  mmaRS64H<WCH + P * 8192 + 64>(acc, fa[6], lo, hi); mmaRS64H<WCH + P * 8192 + 96>(acc, fa[7], lo, hi);
}
__device__ __forceinline__ void fenceR16(uint32_t (&d)[16]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
                    "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]));
}
// ---- (claude, E8 - AF3_TIN_E8, 8-bit --approx, the e4m3 HACC form only: the eight n64 products' weight in e4m3 at scale 1 (the folded
// weight's max stays far under 448; the zero-sum fold's rows as they are), m64n64k32 f16-accumulator WGMMAs - half the instructions of
// the k16 chains, same accumulators, same epilogue. The LayerNorm's (z + 1/4) go to e4m3 straight from f32 into the f16 fragments'
// slots and tinE8Frag joins fragments ks, ks + 1 into one k32 fragment, no shuffles: the weight's K is permuted to match at prep
// (gout90.cuh packE8K's order). With LNH the logits' mma.sync reads the f16 fragments first; they are converted after)
__device__ __forceinline__ uint32_t tinE8x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi)); return (uint32_t)r;
}
__device__ __forceinline__ uint32_t tinE8h2(uint32_t h2) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2)); return (uint32_t)r;
}
__device__ __forceinline__ void tinE8Frag(uint32_t (&a8)[4][4], const uint32_t (&a)[KS][4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a8[j][0] = a[2 * j][0] | (a[2 * j][2] << 16); a8[j][1] = a[2 * j][1] | (a[2 * j][3] << 16);
    a8[j][2] = a[2 * j + 1][0] | (a[2 * j + 1][2] << 16); a8[j][3] = a[2 * j + 1][1] | (a[2 * j + 1][3] << 16);
  }
}
template <int OFF, int SD>
__device__ __forceinline__ void mmaE8H(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int P>
__device__ __forceinline__ void prod64E8(uint32_t (&acc)[16], const uint32_t (&a8)[4][4], uint32_t lo, uint32_t hi) {
  mmaE8H<P * 8192, 0>(acc, a8[0], lo, hi); mmaE8H<P * 8192 + 32, 1>(acc, a8[1], lo, hi);
  mmaE8H<P * 8192 + 64, 1>(acc, a8[2], lo, hi); mmaE8H<P * 8192 + 96, 1>(acc, a8[3], lo, hi);
}

#endif

struct EdgeParams : Params {
  CUtensorMap aEdge, bEdge;
  uint8_t *a, *b;
  int body;
};
// (#727: the int8 planes of the s8 x s8 contraction: code = plane value x i8A / i8B of its channel, float[128] each)
struct ParamsI8 : Params {};   // (a tag; the two pointers travel in gamma and beta, which the folded forms never read: fields behind Params sit at different offsets on the host and on the device)
__device__ __forceinline__ bool isWideEdge(const Params&) { return false; }
__device__ __forceinline__ bool isWideEdge(const EdgeParams& p) { return !p.a; }

template <bool GATE = true, int NST = 2, class P = Params, bool P16 = false, int RR = R, bool SWZ = false, bool FOLD = false, bool N64PP = false, bool PK = true, bool HACC = false, bool F16OUT = false, bool HALF_G = false, bool E8 = false, bool PTRIM = false, bool LNTR = false, int I8T = 0>
__global__ void __launch_bounds__(RR * 128, 1) tin90K(const __grid_constant__ P p) {
#if LF_GIN90
  constexpr bool EDGE = std::is_same_v<P, EdgeParams>;
  constexpr bool I8 = std::is_same_v<P, ParamsI8>;
  static_assert(!I8 || E8, "tin90 int8 planes: the E8 HACC form only");
  static_assert(!E8 || (N64PP && FOLD && PK && HACC && !P16 && RR == 3 && !GATE), "tin90 E8: the 8-bit HACC form only");
  using namespace tr90;
  using LY = Lay<GATE, NST, P16 && RR != 3, RR, E8>;      // (three warpgroups: the 16-bit planes staged in the tile's stage alone)
  static_assert(!(P16 && GATE), "tin90 P16: the form without the gating linear");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem + LY::W_O;
  float* sG = reinterpret_cast<float*>(smem + LY::GB_O);
  float* sB = sG + tin90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + RR * NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if constexpr (!FOLD) {
    if (tid < tin90::C) { sG[tid] = p.gamma[tid]; sB[tid] = p.beta[tid]; }
  }
  if (tid == 0) {
    pfTmaps(&p.mp, &p.ma, &p.mb, &p.mw);
    if constexpr (GATE || EDGE) pfTmaps(&p.mt);
    if constexpr (EDGE) pfTmaps(&p.aEdge, &p.bEdge);
    for (int s = 0; s < RR * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (E8) {      // (the e4m3 weight [512][128 bytes]: two {128, 256} boxes, 64 KB)
      barExpect(wBar, 65536);
      tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 32768, &p.mw, wBar, 0, 256);
    } else {
    barExpect(wBar, 2 * LY::WCH);
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      if constexpr (!GATE) {
#pragma unroll
        for (int b = 0; b < 2; ++b) tma3(su(sW) + kc * LY::WCH + b * 32768, &p.mw, wBar, 64 * kc, 256 * b);
      } else {
#pragma unroll
        for (int b = 0; b < LY::NB; ++b) tma3(su(sW) + kc * LY::WCH + b * 16384, &p.mw, wBar, 64 * kc, 128 * b);
      }
    }
    }
  }
  // (Fable: outgoing's k=0 +1.1 us head is the 8 cold lnhW LDGs; hoist them ahead of tile setup and first tile wait)
  [[maybe_unused]] uint4 wln[2][4];
  if constexpr (FOLD && RR == 3) {
    if (p.lnhW) {
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint4* ptr = p.lnhW + ((nb * 8 + g) * 4 + q) * 4 + u;
          uint4 v;
          asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
          wln[nb][u] = v;
        }
      }
    }
  }
  __syncthreads();
  PDL_WAIT();
  if (p.pdlTrig == 1) PDL_TRIGGER();
  if constexpr (EDGE && !P16) {
    // At Lp=288/544 with 16-wide edge stores (AF3_TIN_WE=0), zero the trailing 16 columns.
    // With 32-wide edge stores (p.a == nullptr), TMA writes the full 32B sector in one shot.
    if (p.a) {
      const int pad = p.tilesRow * 64 + 16;
      if (pad < p.Lp) {
        for (int k = blockIdx.x * RR * 128 + tid; k < C * p.L; k += gridDim.x * RR * 128) {
          const int offset = ((k / C) + (k % C) * p.Lp) * p.Lp + pad;
          *reinterpret_cast<uint4*>(p.a + offset) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(p.b + offset) = make_uint4(0, 0, 0, 0);
        }
      }
    }
  }
  // (fable, even deal) A launch of at most two rounds (tiles <= 2 x stride: the 200-token class) starts warpgroup wg of block b at tile
  // b + wg * grid instead of b * RR + wg, so the tiles of the last round spread over all blocks: 650 tiles on 132 x 3 warpgroups run
  // 5 or 4 items a block instead of 6 and 3, and the launch waits for a 5-item block (max active cycles 21.7K -> 20.6K, -0.3 / -0.5 ms
  // a 200-token fold). Same tiles and arithmetic, only owners change; AF3_TIN_EROT=3 keeps the old deal. Longer launches keep the
  // block-major deal: at 400 its early-free SMs are worth more to the launches behind (even deal +2 ms there)
  const int stride = (int)gridDim.x * RR;
  const int first = (p.tiles <= 2 * stride && p.edgeRot != 3) ? (int)blockIdx.x + wg * (int)gridDim.x : (int)blockIdx.x * RR + wg;
  // (fable 12-20, leftover spread) A longer launch whose last round is at most half a tile a block keeps the block-major deal for its
  // full rounds and gives leftover tile j to warpgroup 0 of block j: 400 tokens 8-bit = 2,800 tiles = 7 x 396 + 28, so 28 blocks run
  // one warpgroup alone for one more tile instead of 10 blocks running a whole eighth round while 122 wait. Same tiles and arithmetic,
  // only owners change; every barrier in the tile loop is the warpgroup's own. GH200 warm trunk R10, bytes equal: 400 8a2 -1.2 ms
  // (n = 42), 600 -1.9 / -2.8 ms (8a2 / 16a2, n = 12), 640 0 / -2.7. Not with more leftover (800: 104 tiles, level to +0.2%), not
  // in edge launches (their rotation owns each worker's last tile). AF3_TIN_EROT=3 keeps the old deal
  const int qFull = p.tiles / stride, fLeft = p.tiles - qFull * stride;
  int bodyS = p.tiles;
  if constexpr (EDGE) { bodyS = p.body; }
  const bool spread = p.tiles > 2 * stride && p.edgeRot != 3 && fLeft > 0 && 2 * fLeft <= (int)gridDim.x && p.tiles == bodyS;
  const int nIter = spread ? qFull + ((wg == 0 && (int)blockIdx.x < fLeft) ? 1 : 0) : (first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0);
  auto tileOf = [&](int k) { return (spread && k == qFull) ? qFull * stride + (int)blockIdx.x : first + k * stride; };
  const bool issuer = wiw == 0 && lane == 0;
  const CUtensorMap *maEdge = &p.ma, *mbEdge = &p.mb;
  int body = p.tiles;
  if constexpr (EDGE) { maEdge = &p.aEdge; mbEdge = &p.bEdge; body = p.body; }
  const int edgeCnt = EDGE ? (p.tiles - body) : 0;
  const int remW = p.tiles % stride;
  const bool useErot = EDGE && p.edgeRot && p.tiles > stride && remW > 0 && edgeCnt > 0 && edgeCnt <= (stride - remW);
  const int erotLo = useErot ? (p.tiles - stride) : p.tiles;
  const int erotHi = erotLo + edgeCnt;
  auto mapBodyRow = [&](int iRaw) {
    if constexpr (P16) {
      if (iRaw < p.L) {
        const int r = iRaw + p.rowShift;
        return r >= p.L ? r - p.L : r;
      }
    }
    return iRaw;
  };
  auto divTilesRow = [&](int bt, int& iq, int& irem) {
    if (p.trMul) {
      iq = (int)(__umulhi((uint32_t)bt, p.trMul) >> p.trSh);
      irem = bt - iq * p.tilesRow;
    } else {
      iq = bt; irem = 0;
    }
  };
  auto issue = [&](int k) {
    const int t = tileOf(k), s = wg * NST + (k % NST);
    const bool tail = EDGE && (useErot ? (t >= erotLo && t < erotHi) : (t >= body));
    const int bt = (useErot && t >= erotHi) ? (t - edgeCnt) : t;
    int bq = 0, br = 0;
    if (!tail) divTilesRow(bt, bq, br);
    const int i = tail ? 4 * (useErot ? (t - erotLo) : (t - body)) : mapBodyRow(bq);
    const int j0 = tail ? p.tilesRow * 64 : br * 64;
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + sl * 8192), "l"(tail ? &p.mt : &p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.T && !tail ? i : j0), "r"(p.T && !tail ? j0 : i) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n" :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  // (#727) [128] words behind the barriers: a channel's two plane scales as f16 (A, B), halved; read behind PDL_WAIT, while the
  // first tiles are on their way
  [[maybe_unused]] uint32_t* sHs = reinterpret_cast<uint32_t*>(smem + LY::SMEM);
  if constexpr (I8) {
    if (tid < 128) sHs[tid] = packH((0.5f / 252.875f) * p.gamma[tid], (0.5f / 252.875f) * p.beta[tid]);
    __syncthreads();
  }
  if (p.wLate <= 0) barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
  auto step = [&](int k, auto tailTag) {
    constexpr bool tail = decltype(tailTag)::value;
    const int t = tileOf(k), s = wg * NST + (k % NST);
    const int bt = (useErot && t >= erotHi) ? (t - edgeCnt) : t;
    int bq = 0, br = 0;
    if constexpr (!tail) divTilesRow(bt, bq, br);
    const int i = tail ? 4 * (useErot ? (t - erotLo) : (t - body)) : mapBodyRow(bq);
    const int j0 = tail ? p.tilesRow * 64 : br * 64;
    const uint32_t st = su(smem) + s * STG;
    uint8_t* stp = smem + s * STG;
    // this thread's two positions and their masks (a position past the chain: 0)
    const int row = i + (tail ? wiw : 0);
    const int jA = j0 + (tail ? 0 : 16 * wiw) + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    if (!p.mask) {
      mA = (row < p.L && jA < p.L) ? 1.f : 0.f;
      mB = (row < p.L && jB < p.L) ? 1.f : 0.f;
    } else if (row < p.L) {
      if (jA < p.L) mA = p.mask[p.T ? (size_t)jA * p.L + row : (size_t)row * p.L + jA];
      if (jB < p.L) mB = p.mask[p.T ? (size_t)jB * p.L + row : (size_t)row * p.L + jB];
    }
    float accP[64], accG[64];          // (each product's first step overwrites them: mmaRS0)
    barWait(full + s, (k / NST) & 1);
    // ---- the pair tile ([64 positions][64 channels] twice, swizzled) into the A fragments, then the LayerNorm in registers
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(st + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = zs::lo(fa[ks][0]), a1 = zs::hi(fa[ks][0]), a2 = zs::lo(fa[ks][2]), a3 = zs::hi(fa[ks][2]);
        const float b0 = zs::lo(fa[ks][1]), b1 = zs::hi(fa[ks][1]), b2 = zs::lo(fa[ks][3]), b3 = zs::hi(fa[ks][3]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3);
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float meanA = sa * (1.f / tin90::C), meanB = sb * (1.f / tin90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-meanA, meanA, va * (1.f / tin90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-meanB, meanB, vb * (1.f / tin90::C)), 0.f) + 1e-5f);
      if constexpr (FOLD) {
        const float mArA = fmaf(-meanA, rA, 0.25f), mBrB = fmaf(-meanB, rB, 0.25f);
        if (E8 && !p.lnhW) {      // (E8: straight to e4m3; with LNH the f16 form below, converted after the logits)
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            fa[ks][0] = tinE8x2(fmaf(zs::lo(fa[ks][0]), rA, mArA), fmaf(zs::hi(fa[ks][0]), rA, mArA));
            fa[ks][1] = tinE8x2(fmaf(zs::lo(fa[ks][1]), rB, mBrB), fmaf(zs::hi(fa[ks][1]), rB, mBrB));
            fa[ks][2] = tinE8x2(fmaf(zs::lo(fa[ks][2]), rA, mArA), fmaf(zs::hi(fa[ks][2]), rA, mArA));
            fa[ks][3] = tinE8x2(fmaf(zs::lo(fa[ks][3]), rB, mBrB), fmaf(zs::hi(fa[ks][3]), rB, mBrB));
          }
        } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = lnQ16<LNTR>(packH(fmaf(zs::lo(fa[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(fa[ks][0]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
          fa[ks][1] = lnQ16<LNTR>(packH(fmaf(zs::lo(fa[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(fa[ks][1]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
          fa[ks][2] = lnQ16<LNTR>(packH(fmaf(zs::lo(fa[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA)), fmaf(zs::hi(fa[ks][2]), lnR<LNTR>(rA), lnM<LNTR>(mArA))));
          fa[ks][3] = lnQ16<LNTR>(packH(fmaf(zs::lo(fa[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB)), fmaf(zs::hi(fa[ks][3]), lnR<LNTR>(rB), lnM<LNTR>(mBrB))));
        }
        }
      } else {
      const float mArA = -meanA * rA, mBrB = -meanB * rB;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf(fmaf(zs::lo(fa[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(zs::hi(fa[ks][0]), rA, mArA), g0.y, c0.y));
        fa[ks][1] = packH(fmaf(fmaf(zs::lo(fa[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(zs::hi(fa[ks][1]), rB, mBrB), g0.y, c0.y));
        fa[ks][2] = packH(fmaf(fmaf(zs::lo(fa[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(zs::hi(fa[ks][2]), rA, mArA), g1.y, c1.y));
        fa[ks][3] = packH(fmaf(fmaf(zs::lo(fa[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(zs::hi(fa[ks][3]), rB, mBrB), g1.y, c1.y));
      }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (zs::lo(fa[ks][0]) + zs::hi(fa[ks][0])) + (zs::lo(fa[ks][2]) + zs::hi(fa[ks][2]));
        sb += (zs::lo(fa[ks][1]) + zs::hi(fa[ks][1])) + (zs::lo(fa[ks][3]) + zs::hi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float meanA = sa * (1.f / tin90::C), meanB = sb * (1.f / tin90::C);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = zs::lo(fa[ks][0]) - meanA; va = fmaf(d, d, va); d = zs::hi(fa[ks][0]) - meanA; va = fmaf(d, d, va);
        d = zs::lo(fa[ks][2]) - meanA; va = fmaf(d, d, va); d = zs::hi(fa[ks][2]) - meanA; va = fmaf(d, d, va);
        d = zs::lo(fa[ks][1]) - meanB; vb = fmaf(d, d, vb); d = zs::hi(fa[ks][1]) - meanB; vb = fmaf(d, d, vb);
        d = zs::lo(fa[ks][3]) - meanB; vb = fmaf(d, d, vb); d = zs::hi(fa[ks][3]) - meanB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tin90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tin90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf((zs::lo(fa[ks][0]) - meanA) * rA, g0.x, c0.x), fmaf((zs::hi(fa[ks][0]) - meanA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((zs::lo(fa[ks][1]) - meanB) * rB, g0.x, c0.x), fmaf((zs::hi(fa[ks][1]) - meanB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((zs::lo(fa[ks][2]) - meanA) * rA, g1.x, c1.x), fmaf((zs::hi(fa[ks][2]) - meanA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((zs::lo(fa[ks][3]) - meanB) * rB, g1.x, c1.x), fmaf((zs::hi(fa[ks][3]) - meanB) * rB, g1.y, c1.y));
      }
#endif
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // ---- the planes, 64 channels of a and of b a pass: the projection's 128 columns and their gates'
    auto planes = [&](int blk) {
      fenceF(accP); fenceF(accG);
      if constexpr (P16) {
        // bf16 planes: a 16-bit element is ONE token, so a channel's sixteen tokens of the warp are two matrices (rows g, then
        // rows g + 8) laid side by side - the tokens in their natural order. [64 channels][64 positions] bf16 a (8 KB), then b:
        // the first block in the tile's stage (its pair rows are in registers), the second in the warpgroup's own 16 KB -
        // whose last store must have been read before it is written again
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
        const uint32_t sP = blk ? su(smem) + (uint32_t)(LY::PL_O + wg * STG) : st;
        const uint32_t mrow = lane & 7, mch = mrow >> 1;
        const uint32_t hmA = packB2(0.5f * mA, 0.5f * mA), hmB = packB2(0.5f * mB, 0.5f * mB);
#pragma unroll
        for (int n4 = 0; n4 < 16; n4 += 4) {
          uint32_t pA[4], pB[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m;
            float2 bp = make_float2(0.f, 0.f), bg = bp;
            if (p.bias) { bp = __ldg(reinterpret_cast<const float2*>(p.bias + blk * 128 + 8 * nb + 2 * q)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + blk * 128 + 8 * nb + 2 * q)); }
            if (p.pk && !p.bias) {
              // (two elements an instruction: sigmoid(g) m = (m/2) tanh(g/2) + m/2, all bf16x2 - the planes are bf16)
              auto gate2 = [](float p0, float p1, float g0, float g1, uint32_t hm) {
                uint32_t t, r;
                asm("{\n .reg .b32 h;\n mul.rn.bf16x2 h, %1, %2;\n tanh.approx.bf16x2 %0, h;\n}\n" : "=r"(t) : "r"(packB2(g0, g1)), "r"(0x3F003F00u));
                asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packB2(p0, p1)), "r"(t));
                return r;
              };
              pA[m] = gate2(accP[4 * nb], accP[4 * nb + 1], accG[4 * nb], accG[4 * nb + 1], hmA);
              pB[m] = gate2(accP[4 * nb + 2], accP[4 * nb + 3], accG[4 * nb + 2], accG[4 * nb + 3], hmB);
            } else {
            pA[m] = packB2((accP[4 * nb] + bp.x) * sg(accG[4 * nb] + bg.x) * mA, (accP[4 * nb + 1] + bp.y) * sg(accG[4 * nb + 1] + bg.y) * mA);
            pB[m] = packB2((accP[4 * nb + 2] + bp.x) * sg(accG[4 * nb + 2] + bg.x) * mB, (accP[4 * nb + 3] + bp.y) * sg(accG[4 * nb + 3] + bg.y) * mB);
            }
          }
          const uint32_t ch = 4u * (uint32_t)(n4 + (lane >> 3)) + mch;
          const uint32_t sw = tail ? 0u : (ch & 7u);
          const uint32_t at = sP + ((mrow & 1) ? 8192u : 0u) + ch * 128u + (((2u * wiw) ^ sw) << 4);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at ^ 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(&p.ma, sP, j0, i, 64 * blk); store3(&p.mb, sP + 8192u, j0, i, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        return;
      }
      uint8_t* sA = stp + blk * 8192;      // [64 channels][64 positions] a, then b
      // a 16-bit element is one channel's two tokens (rows g and g + 8), so stmatrix.trans lays the warp's 16 tokens of a channel
      // down at once, in the order (0, 8, 1, 9, ...): the planes' token axis is the one the contraction sums over and a and b take
      // the same order, so the product is what it was. A matrix is one 8-column block - four a channels and their four b's - and
      // each of its rows goes where this lane says: row 2 t the a plane's channel, row 2 t + 1 the b plane's
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
#pragma unroll
      for (int n4 = 0; n4 < 16; n4 += 4) {
        uint32_t pk[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int nb = n4 + m;
          float2 bp = make_float2(0.f, 0.f), bg = bp;      // (this thread's two columns of the block: a's channel and b's)
          if (p.bias) { bp = __ldg(reinterpret_cast<const float2*>(p.bias + blk * 128 + 8 * nb + 2 * q)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + blk * 128 + 8 * nb + 2 * q)); }
          const __nv_fp8x2_e4m3 ea(make_float2((accP[4 * nb] + bp.x) * sg(accG[4 * nb] + bg.x) * mA, (accP[4 * nb + 2] + bp.x) * sg(accG[4 * nb + 2] + bg.x) * mB));
          const __nv_fp8x2_e4m3 eb(make_float2((accP[4 * nb + 1] + bp.y) * sg(accG[4 * nb + 1] + bg.y) * mA, (accP[4 * nb + 3] + bp.y) * sg(accG[4 * nb + 3] + bg.y) * mB));
          pk[m] = (uint32_t)(*reinterpret_cast<const uint16_t*>(&ea)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&eb)) << 16);
        }
        const uint32_t ch = 4u * (uint32_t)(n4 + (lane >> 3)) + mch;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(su(sA) + ((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
        store3(tail ? mbEdge : &p.mb, su(sA) + 4096, j0, i, 64 * blk);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    };
    if constexpr (RR == 3) {
      // (opus, three warpgroups: the weight's columns interleaved - piece G, one m64n128 product, is the projection's 64 columns
      // 64 G .. and their gates' (tinInterleave) - so ONE 64-float accumulator a thread, 168 registers, twelve warps an SM.
      // Each piece is 32 channels of a and of b; a 64-channel block of the planes is stored once its second piece is staged)
      static_assert(!GATE, "tin90 three warpgroups: the planes without the gating linear");
      auto planesIL = [&](auto gpc) {
        constexpr int Gp = decltype(gpc)::value, blk = Gp >> 1;
        fenceF(accP);
        if constexpr (P16) {
          // bf16 planes, both 64-channel blocks staged in the tile's own 16 KB: block 1's first piece waits for block 0's
          // store to have read it (P16's two-warpgroup form keeps a second 16 KB a warpgroup, which three cannot afford)
          if constexpr (Gp == 2) {
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
          }
          const uint32_t mrow = lane & 7, mch = mrow >> 1;
          const uint32_t hmA = packB2(0.5f * mA, 0.5f * mA), hmB = packB2(0.5f * mB, 0.5f * mB);
#pragma unroll
          for (int n4 = 0; n4 < 8; n4 += 4) {
            uint32_t pA[4], pB[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int nb = n4 + m, ng = nb + 8;
              float2 bp = make_float2(0.f, 0.f), bg = bp;
              if constexpr (!FOLD) if (p.bias) {
                const int cb = blk * 128 + 8 * (8 * (Gp & 1) + nb) + 2 * q;
                bp = __ldg(reinterpret_cast<const float2*>(p.bias + cb)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + cb));
              }
              if (p.pk && (FOLD || !p.bias)) {
                auto gate2 = [](float p0, float p1, float g0, float g1, uint32_t hm) {
                  uint32_t t, r;
                  asm("{\n .reg .b32 h;\n mul.rn.bf16x2 h, %1, %2;\n tanh.approx.bf16x2 %0, h;\n}\n" : "=r"(t) : "r"(packB2(g0, g1)), "r"(0x3F003F00u));
                  asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
                  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packB2(p0, p1)), "r"(t));
                  return r;
                };
                pA[m] = gate2(accP[4 * nb], accP[4 * nb + 1], accP[4 * ng], accP[4 * ng + 1], hmA);
                pB[m] = gate2(accP[4 * nb + 2], accP[4 * nb + 3], accP[4 * ng + 2], accP[4 * ng + 3], hmB);
              } else {
                pA[m] = packB2((accP[4 * nb] + bp.x) * sg(accP[4 * ng] + bg.x) * mA, (accP[4 * nb + 1] + bp.y) * sg(accP[4 * ng + 1] + bg.y) * mA);
                pB[m] = packB2((accP[4 * nb + 2] + bp.x) * sg(accP[4 * ng + 2] + bg.x) * mB, (accP[4 * nb + 3] + bp.y) * sg(accP[4 * ng + 3] + bg.y) * mB);
              }
            }
            const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
            const uint32_t sw = tail ? 0u : (ch & 7u);
            const uint32_t at = st + ((mrow & 1) ? 8192u : 0u) + ch * 128u + (((2u * wiw) ^ sw) << 4);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at ^ 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
          }
          if constexpr ((Gp & 1) != 0) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              store3(tail ? maEdge : &p.ma, st, j0, i, 64 * blk);
              store3(tail ? mbEdge : &p.mb, st + 8192u, j0, i, 64 * blk);
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          }
          return;
        }
        bool wideEdge = false;
        if constexpr (EDGE && tail && !P16) {
          wideEdge = isWideEdge(p);
          if (wideEdge) {
            if constexpr (Gp == 0) {
              const int tidW = (wiw << 5) | lane;
#pragma unroll
              for (int u = 0; u < 4; ++u)
                *reinterpret_cast<uint4*>(stp + ((u * 128 + tidW) << 5) + 16) = make_uint4(0, 0, 0, 0);
            } else if constexpr (Gp == 2) {
              if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              barSync(1 + wg);
            }
          }
        }
        uint8_t* sA = wideEdge ? stp : (stp + blk * 8192);
        const uint32_t mrow = lane & 7, mch = mrow >> 1;
        const uint32_t hmAB = packH(0.5f * mA, 0.5f * mB);
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
        if (FOLD || !p.bias) {
#pragma unroll
          for (int n4 = 0; n4 < 8; n4 += 4) {
            uint32_t pk[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int nb = n4 + m, ng = nb + 8;
              auto gateE8 = [](float p0, float p1, float g0, float g1, uint32_t hm) -> uint16_t {
                uint32_t h, t, r;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(packH(g0, g1)), "r"(0x38003800u));
                asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
                asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packH(p0, p1)), "r"(t));
                uint16_t e;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
                return e;
              };
              const uint16_t ea = gateE8(accP[4 * nb], accP[4 * nb + 2], accP[4 * ng], accP[4 * ng + 2], hmAB);
              const int nbb = SWZ ? (nb ^ 1) : nb, ngb = SWZ ? (ng ^ 1) : ng;
              const uint16_t eb = gateE8(accP[4 * nbb + 1], accP[4 * nbb + 3], accP[4 * ngb + 1], accP[4 * ngb + 3], hmAB);
              pk[m] = (uint32_t)ea | ((uint32_t)eb << 16);
            }
            if constexpr (SWZ) {
              const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
              const uint32_t at = wideEdge
                  ? (((mrow & 1) ? 8192u : 0u) + 128u * ch + 32u * wiw + 4096u * (uint32_t)(Gp & 1) + 512u * (uint32_t)n4)
                  : (((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4);
              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
            } else {
              const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
              const uint32_t at = wideEdge
                  ? (((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw)
                  : (((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw);
              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
            }
          }
        } else
#endif
        {
#pragma unroll
          for (int n4 = 0; n4 < 8; n4 += 4) {
            uint32_t pk[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int nb = n4 + m, ng = nb + 8;
              float2 bp = make_float2(0.f, 0.f), bg = bp;
              if (p.bias) {
                const int cb = blk * 128 + 8 * (8 * (Gp & 1) + nb) + 2 * q;
                bp = __ldg(reinterpret_cast<const float2*>(p.bias + cb)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + cb));
              }
              const __nv_fp8x2_e4m3 ea(make_float2((accP[4 * nb] + bp.x) * sg(accP[4 * ng] + bg.x) * mA, (accP[4 * nb + 2] + bp.x) * sg(accP[4 * ng + 2] + bg.x) * mB));
              const __nv_fp8x2_e4m3 eb(make_float2((accP[4 * nb + 1] + bp.y) * sg(accP[4 * ng + 1] + bg.y) * mA, (accP[4 * nb + 3] + bp.y) * sg(accP[4 * ng + 3] + bg.y) * mB));
              pk[m] = (uint32_t)(*reinterpret_cast<const uint16_t*>(&ea)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&eb)) << 16);
            }
            const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
            const uint32_t colW = SWZ ? (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) : wiw;
            const uint32_t at = wideEdge
                ? (((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw)
                : (((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * colW);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          }
        }
        if constexpr ((Gp & 1) != 0) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
            store3(tail ? mbEdge : &p.mb, su(sA) + (wideEdge ? 8192u : 4096u), j0, i, 64 * blk);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
      };
      auto lnhLogits = [&]() {
      if constexpr (FOLD) {
        if (p.lnhW) {
          // the pair logits: per warp, its 16 rows by mma.sync m16n8k16 - whose A fragment is the warpgroup product's, fa as it
          // is - two n8 blocks of heads; each thread's B words (wln, in lnhPacked's order) loaded once a kernel
          float la[2][4];
#pragma unroll
          for (int nb = 0; nb < 2; ++nb) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(wln[nb]);
            la[nb][0] = la[nb][1] = la[nb][2] = la[nb][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < KS; ++ks)
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                           : "+f"(la[nb][0]), "+f"(la[nb][1]), "+f"(la[nb][2]), "+f"(la[nb][3])
                           : "r"(fa[ks][0]), "r"(fa[ks][1]), "r"(fa[ks][2]), "r"(fa[ks][3]), "r"(w[2 * ks]), "r"(w[2 * ks + 1]));
          }
          if (row < p.L) {
            const size_t posA = p.T ? (size_t)jA * p.L + row : (size_t)row * p.L + jA;
            const size_t posB = p.T ? (size_t)jB * p.L + row : (size_t)row * p.L + jB;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
              if (p.lnhHalf) {
                half* o = reinterpret_cast<half*>(p.lnhOut) + (size_t)(8 * nb + 2 * q) * (size_t)p.lnhStride;
                if (jA < p.L) { o[posA] = __float2half_rn(la[nb][0]); o[(size_t)p.lnhStride + posA] = __float2half_rn(la[nb][1]); }
                if (jB < p.L) { o[posB] = __float2half_rn(la[nb][2]); o[(size_t)p.lnhStride + posB] = __float2half_rn(la[nb][3]); }
              } else {
              float* o = p.lnhOut + (size_t)(8 * nb + 2 * q) * (size_t)p.lnhStride;
              if (jA < p.L) { o[posA] = la[nb][0]; o[(size_t)p.lnhStride + posA] = la[nb][1]; }
              if (jB < p.L) { o[posB] = la[nb][2]; o[(size_t)p.lnhStride + posB] = la[nb][3]; }
              }
            }
          }
        }
      }
      };
      // (LNH: the logits first - mma.sync on fa may not run while a wgmma reading fa is in flight - their stores left to drain)
      lnhLogits();
      if (k == 0 && p.wLate > 0) barWait(wBar, 0);
    // (claude #730: dithered rounding. dK[m] = d - 126.4375 in both halves (A plane, B plane), d uniform in [-.5, .5], drawn once a step
    //  for the four channel groups: ten bits read as the half 1024 + r, one FMA; the mean of d is 0 after the half rounding)
    uint32_t dK[4] = {0u, 0u, 0u, 0u};
      if constexpr (N64PP && FOLD && PK && HACC) {
        auto planes64H = [&](auto pcTag, uint32_t (&acc)[16]) {
          constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
          fenceR16(acc);
          if constexpr (P16) {
          if constexpr (pc == 4) {
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + wg);
          }
          const uint32_t mrow = lane & 7, mch = mrow >> 1;
          const uint8_t ptB = (PTRIM && !F16OUT) ? (uint8_t)(p.ptrimBits & 7u) : (uint8_t)0u;
          const uint32_t ptFx = (PTRIM && !F16OUT) ? pTrim16FxC(p.ptrimBits) : 0u;   // (#1181)
          const float ptSc = (ptB == 6u) ? 1.1815f : (ptB == 5u) ? 1.0904f : (ptB == 4u) ? 1.045f : (ptB == 3u) ? 1.022f : 1.f;
          const uint32_t hmA = packH(0.5f * ptSc * mA, 0.5f * ptSc * mA), hmB = packH(0.5f * ptSc * mB, 0.5f * ptSc * mB);
          uint32_t pA[4], pB[4];
          auto gate2H = [](uint32_t p2, uint32_t g2, uint32_t hm, uint32_t fx) {
            uint32_t h, t, r;
            if constexpr (HALF_G) h = g2;
            else asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g2), "r"(0x38003800u));
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
            if (fx) {
              asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p2), "r"(t), "r"(fx));
              asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(fx));
            } else {
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(t));
            }
            if constexpr (F16OUT) return r;
            r = trimOverflow16<PTRIM>(p2, r);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&r));
            return packB2(f.x, f.y);
          };
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = m, ng = m + 4;
            pA[m] = gate2H(acc[2 * nb],     acc[2 * ng],     hmA, ptFx);
            pB[m] = gate2H(acc[2 * nb + 1], acc[2 * ng + 1], hmB, ptFx);
            if constexpr (PTRIM && !F16OUT) {
              // (#1171: 1-op magnitude truncation; nonfinites stay nonfinite, LN_c absorbs any common gain)
              const uint32_t ptMask = (ptB == 6u) ? 0xffc0ffc0u : (ptB == 5u) ? 0xffe0ffe0u : (ptB == 4u) ? 0xfff0fff0u : 0xfff8fff8u;
              pA[m] &= ptMask;
              pB[m] &= ptMask;
            }
          }
          // (#1155: the odd rows of a stored 8 x 8 piece go to the neighbour piece's place - its data are m ^ 1's - so that the
          //  eight rows of a store lie on eight bank groups; rows 2 t and 2 t + 1 shared one before. Same bytes at the same addresses.
          //  The edge tile's box is not swizzled: there all eight rows shared one, and the odd rows change places with the B columns)
          if constexpr (tail) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const uint32_t a0 = pA[m], b0 = pB[m];
              pA[m] = __byte_perm(a0, b0, 0x7610u); pB[m] = __byte_perm(b0, a0, 0x7610u);
            }
          } else {
#pragma unroll
            for (int m = 0; m < 4; m += 2) {
              const uint32_t a0 = pA[m], a1 = pA[m + 1], b0 = pB[m], b1 = pB[m + 1];
              pA[m] = __byte_perm(a0, a1, 0x7610u); pA[m + 1] = __byte_perm(a1, a0, 0x7610u);
              pB[m] = __byte_perm(b0, b1, 0x7610u); pB[m + 1] = __byte_perm(b1, b0, 0x7610u);
            }
          }
          const uint32_t ch = (4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch) ^ (tail ? 0u : 4u * (mrow & 1));
          const uint32_t sw = tail ? (mrow & 1) : (ch & 7u);
          const uint32_t at = st + ((mrow & 1) ? 8192u : 0u) + ch * 128u + (((2u * wiw) ^ sw) << 4);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at ^ 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
          if constexpr (pc == 3 || pc == 7) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              store3(tail ? maEdge : &p.ma, st, j0, i, 64 * blk);
              store3(tail ? mbEdge : &p.mb, st + 8192u, j0, i, 64 * blk);
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          }
          } else {
            // 8-bit E8 HACC path: Wgate pre-scaled by 0.5f in packed4iFolded64<true> (zero 0.5 HMUL2, zero F2FP!)
            uint8_t* sA = stp + blk * 8192;
            const uint32_t mrow = lane & 7, mch = mrow >> 1;
            const uint32_t hmA = packH(0.5f * mA, 0.5f * mA), hmB = packH(0.5f * mB, 0.5f * mB);
            uint32_t wAB[4];
            auto gateE8H = [](uint32_t p2, uint32_t g2, uint32_t hm) -> uint16_t {
              uint32_t t, r;
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(g2));
              asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(p2), "r"(t));
              uint16_t e;
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
              return e;
            };
            // (#727, as toutgTin90K8H<3>: clamp, back to code units plus the offset dc (#730), then + 1536, where an f16 step is 1)
            auto gateI8H = [](uint32_t p2, uint32_t g2, uint32_t hs, uint32_t dc) -> uint32_t {
              uint32_t t, r;
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(g2));
              asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hs));
              asm("fma.rn.sat.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p2), "r"(t), "r"(0x38003800u));      // .5 + code / 252.875, clamped
              if constexpr (I8T > 0) {
                constexpr uint32_t kSL = I8T == 2 ? 0x5bc05bc0u : (I8T == 3 ? 0x5b805b80u : 0x5b005b00u);
                asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(r), "r"(kSL), "r"(dc));
              } else {
                asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(r), "r"(0x5be75be7u), "r"(dc));              // code + d, fine near zero
                asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(r), "r"(0x66006600u));                          // 1536 + rounded: the low byte
              }
              return r;
            };
            if constexpr (I8) {
#pragma unroll
              for (int m = 0; m < 4; ++m) {
                const uint32_t hs = sHs[16 * pc + 4 * m + q];
                const uint32_t rA = gateI8H(acc[2 * m],     acc[2 * (m + 4)], hs, dK[m]);
                const uint32_t rB = gateI8H(acc[2 * m + 1], acc[2 * (m + 4) + 1], hs, dK[m ^ 1]);
                wAB[m] = (I8T > 0) ? (__byte_perm(rA, rB, 0x6420u) & (I8T == 2 ? 0xfcfcfcfcu : (I8T == 3 ? 0xf8f8f8f8u : 0xf0f0f0f0u))) : __byte_perm(rA, rB, 0x6420u);
              }
            } else {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const uint16_t eA = gateE8H(acc[2 * m],     acc[2 * (m + 4)],     hmA);
              const uint16_t eB = gateE8H(acc[2 * m + 1], acc[2 * (m + 4) + 1], hmB);
              wAB[m] = (uint32_t)eA | ((uint32_t)eB << 16);
            }
            }
            uint32_t pk[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const int mb = SWZ ? (m ^ 1) : m;
              pk[m] = __byte_perm(wAB[m], wAB[mb], 0x7520u);
            }
            if constexpr (SWZ) {
              const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
              const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
            } else {
              const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
              const uint32_t at = ((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
            }
            if constexpr (pc == 3 || pc == 7) {
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + wg);
              if (issuer) {
                store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
                store3(tail ? mbEdge : &p.mb, su(sA) + 4096u, j0, i, 64 * blk);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
            }
          }
        };
        uint32_t accAH[16], accBH[16];
        if constexpr (E8) {
          if (p.lnhW) {
#pragma unroll
            for (int ks = 0; ks < KS; ++ks)
#pragma unroll
              for (int r = 0; r < 4; ++r) fa[ks][r] = tinE8h2(fa[ks][r]);
          }
          uint32_t fa8[4][4];
          tinE8Frag(fa8, fa);
          if constexpr (I8) {      // (the mask is 0 or 1: on the operand's two rows, before the products)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              fa8[jj][0] = mA > 0.f ? fa8[jj][0] : 0u; fa8[jj][2] = mA > 0.f ? fa8[jj][2] : 0u;
              fa8[jj][1] = mB > 0.f ? fa8[jj][1] : 0u; fa8[jj][3] = mB > 0.f ? fa8[jj][3] : 0u;
            }
      // (the seed: position, lane - so A and B rows differ - and the row's own codes, so the offsets change from pass to pass)
      uint32_t dS = ((uint32_t)i * 0x9E3779B1u) ^ ((uint32_t)jA * 0x85EBCA77u) ^ ((uint32_t)lane * 0xC2B2AE3Du);
      dS ^= (fa8[0][0] ^ fa8[2][1]) * 0x27D4EB2Fu;
      dS ^= dS >> 15; dS *= 0x2C1B3C6Du; dS ^= dS >> 12; dS *= 0x297A2D39u; dS ^= dS >> 15;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if constexpr (I8T > 0) {
          constexpr uint32_t kNM = I8T == 2 ? 0x00030003u : (I8T == 3 ? 0x00070007u : 0x000f000fu);
          constexpr uint32_t kBS = I8T == 2 ? 0x65846584u : (I8T == 3 ? 0x65886588u : 0x65906590u);
          dK[m] = ((dS >> (4 * m)) & kNM) | kBS;
        } else {
          const uint32_t u = ((dS * (0x9E3779B1u + 0x3C6EF372u * (uint32_t)m)) & 0x03ff03ffu) | 0x64006400u;
          asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(dK[m]) : "r"(u), "r"(0x142b142bu), "r"(0xd800d800u));
        }
      }
          }
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);
          wgFence(); prod64E8<0>(accAH, fa8, wlo, whi); wgCommit();
          wgFence(); prod64E8<1>(accBH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 0>{}, accAH);
          wgFence(); prod64E8<2>(accAH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 1>{}, accBH);
          wgFence(); prod64E8<3>(accBH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 2>{}, accAH);
          wgFence(); prod64E8<4>(accAH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 3>{}, accBH);
          wgFence(); prod64E8<5>(accBH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 4>{}, accAH);
          wgFence(); prod64E8<6>(accAH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 5>{}, accBH);
          wgFence(); prod64E8<7>(accBH, fa8, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 6>{}, accAH);
          wgWait0();
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) fenceR4(fa8[jj]);      // (live to the last product's retirement: ptxas's RS reuse)
          planes64H(std::integral_constant<int, 7>{}, accBH);
        } else {
        wgFence(); prod64H<0, LY::WCH>(accAH, fa, wlo, whi); wgCommit();
        wgFence(); prod64H<1, LY::WCH>(accBH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 0>{}, accAH);
        wgFence(); prod64H<2, LY::WCH>(accAH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 1>{}, accBH);
        wgFence(); prod64H<3, LY::WCH>(accBH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 2>{}, accAH);
        wgFence(); prod64H<4, LY::WCH>(accAH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 3>{}, accBH);
        wgFence(); prod64H<5, LY::WCH>(accBH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 4>{}, accAH);
        wgFence(); prod64H<6, LY::WCH>(accAH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 5>{}, accBH);
        wgFence(); prod64H<7, LY::WCH>(accBH, fa, wlo, whi); wgCommit(); wgWait1(); planes64H(std::integral_constant<int, 6>{}, accAH);
        wgWait0(); planes64H(std::integral_constant<int, 7>{}, accBH);
        }
      } else if constexpr (N64PP && FOLD) {
        auto planes64 = [&](auto pcTag, float (&acc)[32]) {
          constexpr int pc = decltype(pcTag)::value, Gp = pc >> 1, n4 = (pc & 1) * 4, blk = pc >> 2;
          fenceF(acc);
          if constexpr (P16) {
            if constexpr (pc == 4) {
              if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              barSync(1 + wg);
            }
            const uint32_t mrow = lane & 7, mch = mrow >> 1;
            const uint32_t hmA = packB2(0.5f * mA, 0.5f * mA), hmB = packB2(0.5f * mB, 0.5f * mB);
            uint32_t pA[4], pB[4];
            if constexpr (PK) {
              auto gate2 = [](float p0, float p1, float g0, float g1, uint32_t hm) {
                uint32_t t, r;
                asm("{\n .reg .b32 h;\n mul.rn.bf16x2 h, %1, %2;\n tanh.approx.bf16x2 %0, h;\n}\n" : "=r"(t) : "r"(packB2(g0, g1)), "r"(0x3F003F00u));
                asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
                asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packB2(p0, p1)), "r"(t));
                return r;
              };
#pragma unroll
              for (int m = 0; m < 4; ++m) {
                const int nb = m, ng = m + 4;
                pA[m] = gate2(acc[4 * nb], acc[4 * nb + 1], acc[4 * ng], acc[4 * ng + 1], hmA);
                pB[m] = gate2(acc[4 * nb + 2], acc[4 * nb + 3], acc[4 * ng + 2], acc[4 * ng + 3], hmB);
              }
            } else {
#pragma unroll
              for (int m = 0; m < 4; ++m) {
                const int nb = m, ng = m + 4;
                pA[m] = packB2(acc[4 * nb] * sg(acc[4 * ng]) * mA, acc[4 * nb + 1] * sg(acc[4 * ng + 1]) * mA);
                pB[m] = packB2(acc[4 * nb + 2] * sg(acc[4 * ng + 2]) * mB, acc[4 * nb + 3] * sg(acc[4 * ng + 3]) * mB);
              }
            }
            const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
            const uint32_t sw = tail ? 0u : (ch & 7u);
            const uint32_t at = st + ((mrow & 1) ? 8192u : 0u) + ch * 128u + (((2u * wiw) ^ sw) << 4);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(at ^ 16u), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
            if constexpr (pc == 3 || pc == 7) {
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + wg);
              if (issuer) {
                store3(tail ? maEdge : &p.ma, st, j0, i, 64 * blk);
                store3(tail ? mbEdge : &p.mb, st + 8192u, j0, i, 64 * blk);
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
            }
            return;
          }
          bool wideEdge = false;
          if constexpr (EDGE && tail && !P16) {
            wideEdge = isWideEdge(p);
            if (wideEdge) {
              if constexpr (pc == 0) {
                const int tidW = (wiw << 5) | lane;
#pragma unroll
                for (int u = 0; u < 4; ++u)
                  *reinterpret_cast<uint4*>(stp + ((u * 128 + tidW) << 5) + 16) = make_uint4(0, 0, 0, 0);
              } else if constexpr (pc == 4) {
                if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                barSync(1 + wg);
              }
            }
          }
          uint8_t* sA = wideEdge ? stp : (stp + blk * 8192);
          const uint32_t mrow = lane & 7, mch = mrow >> 1;
          const uint32_t hmAB = packH(0.5f * mA, 0.5f * mB);
          uint32_t pk[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = m, ng = m + 4;
            auto gateE8 = [](float p0, float p1, float g0, float g1, uint32_t hm) -> uint16_t {
              uint32_t h, t, r;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(packH(g0, g1)), "r"(0x38003800u));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
              asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packH(p0, p1)), "r"(t));
              uint16_t e;
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
              return e;
            };
            const uint16_t ea = gateE8(acc[4 * nb], acc[4 * nb + 2], acc[4 * ng], acc[4 * ng + 2], hmAB);
            const int nbb = SWZ ? (nb ^ 1) : nb, ngb = SWZ ? (ng ^ 1) : ng;
            const uint16_t eb = gateE8(acc[4 * nbb + 1], acc[4 * nbb + 3], acc[4 * ngb + 1], acc[4 * ngb + 3], hmAB);
            pk[m] = (uint32_t)ea | ((uint32_t)eb << 16);
          }
          if constexpr (SWZ) {
            const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
            const uint32_t at = wideEdge
                ? (((mrow & 1) ? 8192u : 0u) + 128u * ch + 32u * wiw + 4096u * (uint32_t)(Gp & 1) + 512u * (uint32_t)n4)
                : (((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (tail ? 0u : ((ch >> 1) & 3u))) + 2048u * (uint32_t)(Gp & 1) + 256u * (uint32_t)n4);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          } else {
            const uint32_t ch = 4u * (uint32_t)(8 * (Gp & 1) + n4 + (lane >> 3)) + mch;
            const uint32_t at = wideEdge
                ? (((mrow & 1) ? 8192u : 0u) + ch * 128u + 32u * wiw)
                : (((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(su(sA) + at), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
          }
          if constexpr (pc == 3 || pc == 7) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              store3(tail ? maEdge : &p.ma, su(sA), j0, i, 64 * blk);
              store3(tail ? mbEdge : &p.mb, su(sA) + (wideEdge ? 8192u : 4096u), j0, i, 64 * blk);
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          }
        };
        float accA[32], accB[32];
        wgFence(); prod64<0, LY::WCH>(accA, fa, wlo, whi); wgCommit();
        wgFence(); prod64<1, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 0>{}, accA);
        wgFence(); prod64<2, LY::WCH>(accA, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 1>{}, accB);
        wgFence(); prod64<3, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 2>{}, accA);
        wgFence(); prod64<4, LY::WCH>(accA, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 3>{}, accB);
        wgFence(); prod64<5, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 4>{}, accA);
        wgFence(); prod64<6, LY::WCH>(accA, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 5>{}, accB);
        wgFence(); prod64<7, LY::WCH>(accB, fa, wlo, whi); wgCommit(); wgWait1(); planes64(std::integral_constant<int, 6>{}, accA);
        wgWait0(); planes64(std::integral_constant<int, 7>{}, accB);
      } else {
      wgFence(); prod<0, LY::WCH>(accP, fa, wlo, whi); wgCommit(); wgWait0(); planesIL(std::integral_constant<int, 0>{});
      wgFence(); prod<1, LY::WCH>(accP, fa, wlo, whi); wgCommit(); wgWait0(); planesIL(std::integral_constant<int, 1>{});
      wgFence(); prod<2, LY::WCH>(accP, fa, wlo, whi); wgCommit(); wgWait0(); planesIL(std::integral_constant<int, 2>{});
      wgFence(); prod<3, LY::WCH>(accP, fa, wlo, whi); wgCommit(); wgWait0(); planesIL(std::integral_constant<int, 3>{});
      }
    } else {
    if (k == 0 && p.wLate > 0) barWait(wBar, 0);
    wgFence();
    prod<0, LY::WCH>(accP, fa, wlo, whi); prod<2, LY::WCH>(accG, fa, wlo, whi);
    wgCommit();
    wgWait0();
    planes(0);
    wgFence();
    prod<1, LY::WCH>(accP, fa, wlo, whi); prod<3, LY::WCH>(accG, fa, wlo, whi);
    wgCommit();
    wgWait0();
    planes(1);
    }
    if constexpr (GATE) {
      // ---- the gating linear, raw (the output kernel takes its sigmoid), staged f16 in the stage once the planes' stores have read it
      wgFence();
      prod<4, LY::WCH>(accP, fa, wlo, whi);
      wgCommit();
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      wgWait0();
      fenceF(accP);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      barSync(1 + wg);
      {
        const uint32_t rl = 16 * wiw + g;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
          float2 bl = make_float2(0.f, 0.f);
          if (p.bias) bl = __ldg(reinterpret_cast<const float2*>(p.bias + 512 + 8 * nb + 2 * q));
          *reinterpret_cast<uint32_t*>(stp + off) = packH(accP[4 * nb] + bl.x, accP[4 * nb + 1] + bl.y);
          *reinterpret_cast<uint32_t*>(stp + off + 1024) = packH(accP[4 * nb + 2] + bl.x, accP[4 * nb + 3] + bl.y);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) store3(&p.mt, st + sl * 8192, 64 * sl, p.T ? i : j0, p.T ? j0 : i);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (k + NST < nIter) {                 // (the stage's next tile once the gate's store has read it)
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issue(k + NST);
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      if (issuer && k + NST < nIter) {         // (the stage's next tile once the planes' stores have read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  };
  // Each worker handles at most one 4x16 tile. Keep its indexing out of the full-tile loop.
  int nFull = nIter;
  if constexpr (EDGE) {
    if (useErot) nFull = (first >= remW && first < remW + edgeCnt) ? (nIter - 1) : nIter;
    else nFull = first < body ? (body - first + stride - 1) / stride : 0;
  }
  for (int k = 0; k < nFull; ++k) step(k, std::false_type{});
  if constexpr (EDGE) if (nFull < nIter) step(nFull, std::true_type{});
  if (p.pdlTrig == 2) PDL_TRIGGER();
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

// the three weights K-major in one buffer, [640][C]: the projection's 2 C columns, the gate's, the gating linear's C - made once
inline const half* packed(const half* Wp, const half* Wgate, const half* Wg) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wp);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)640 * C * 2));
  CK(cudaMemcpyAsync(d, ptc::kMajor(Wp, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(d + (size_t)256 * C, ptc::kMajor(Wgate, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(d + (size_t)512 * C, ptc::kMajor(Wg, C, C), (size_t)128 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  return made[Wp] = d;
}
// ...the projection and gate alone, [512][C] K-major (when the output kernel computes the gate: tout90::runGated)
inline const half* packed4(const half* Wp, const half* Wgate) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wp);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)512 * C * 2));
  CK(cudaMemcpyAsync(d, ptc::kMajor(Wp, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(d + (size_t)256 * C, ptc::kMajor(Wgate, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  return made[Wp] = d;
}
// Zero-sum LayerNorm weight fold: since sum_k z_k = 0 for z = (x - mean)*rstd, choosing c = 0.25 and
// W'[k, n] = gamma[k]*W[k, n] + (4 * sum_j(beta[j]*W[j, n]) - sum_j(gamma[j]*W[j, n])) / C yields
// (z + 0.25) @ W' == (z * gamma + beta) @ W identically without output bias or per-channel affine reads.
__global__ void foldZeroSum4iK(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                               const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst) {
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const int G = n >> 7, isGate = (n >> 6) & 1, r64 = n & 63;
  const float w = __half2float((isGate ? Wgate : Wp)[(size_t)k * 256 + (size_t)(64 * G + r64)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  dst[(size_t)n * C + k] = __float2half_rn(a + delta);
}
inline const half* packed4iFolded(const half* Wp, const half* Wgate, const float* g, const float* b) {
  struct Key {
    const half *wp, *wg; const float *g, *b; int rnd;   // (rnd: wRound16(16), in the key)
    bool operator<(const Key& o) const { return std::tie(wp, wg, g, b, rnd) < std::tie(o.wp, o.wg, o.g, o.b, o.rnd); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const int rnd = wRound16(16);
  const Key key{ Wp, Wgate, g, b, rnd };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)512 * C * 2));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packMark();
    foldZeroSum4iK<<<512, C, 0, STREAM>>>(Wp, Wgate, g, b, d);
    if (rnd) wRoundInPlaceK<<<(512 * C + 255) / 256, 256, 0, STREAM>>>(d, (size_t)512 * C, rnd);
  }
  else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreate(&side));
    foldZeroSum4iK<<<512, C, 0, side>>>(Wp, Wgate, g, b, d);
    if (rnd) wRoundInPlaceK<<<(512 * C + 255) / 256, 256, 0, side>>>(d, (size_t)512 * C, rnd);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}
template <bool HALF_G = false>
__global__ void foldZeroSum4i64K(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                                 const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst) {
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const int P = n >> 6, isGate = (n >> 5) & 1, r32 = n & 31;
  const float w = __half2float((isGate ? Wgate : Wp)[(size_t)k * 256 + (size_t)(32 * P + r32)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  dst[(size_t)n * C + k] = __float2half_rn(((HALF_G && isGate) ? 0.5f : 1.f) * (a + delta));
}
template <bool HALF_G = false>
inline const half* packed4iFolded64(const half* Wp, const half* Wgate, const float* g, const float* b) {
  struct Key {
    const half *wp, *wg; const float *g, *b; int rnd;   // (rnd: wRound16(16), in the key)
    bool operator<(const Key& o) const { return std::tie(wp, wg, g, b, rnd) < std::tie(o.wp, o.wg, o.g, o.b, o.rnd); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const int rnd = wRound16(16);
  const Key key{ Wp, Wgate, g, b, rnd };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)512 * C * 2));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packMark();
    foldZeroSum4i64K<HALF_G><<<512, C, 0, STREAM>>>(Wp, Wgate, g, b, d);
    if (rnd) wRoundInPlaceK<<<(512 * C + 255) / 256, 256, 0, STREAM>>>(d, (size_t)512 * C, rnd);
  }
  else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreate(&side));
    foldZeroSum4i64K<HALF_G><<<512, C, 0, side>>>(Wp, Wgate, g, b, d);
    if (rnd) wRoundInPlaceK<<<(512 * C + 255) / 256, 256, 0, side>>>(d, (size_t)512 * C, rnd);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = d;
}
// ...interleaved for the three-warpgroup form (opus): piece G, rows 128 G .., the projection's rows 64 G .. then the gate's 256 + 64 G ..
inline const half* packed4i(const half* Wp, const half* Wgate) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wp);
  if (it != made.end()) return it->second;
  const half* src = packed4(Wp, Wgate);
  half* d; CK(cudaMalloc(&d, (size_t)512 * C * 2));
  for (int G = 0; G < 4; ++G) {
    CK(cudaMemcpyAsync(d + (size_t)128 * G * C, src + (size_t)64 * G * C, (size_t)64 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(d + (size_t)(128 * G + 64) * C, src + (size_t)(256 + 64 * G) * C, (size_t)64 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  }
  return made[Wp] = d;
}
// ...from AlphaFold 2's layout: the projection and the gate as ONE [C][4 C] (a and b interleaved already: af2/src/fast.cuh's
// interleaveTriK) and the gating linear's [C][C]
__global__ void packConcatK(const half* __restrict__ wpg, const half* __restrict__ Wg, half* __restrict__ out) {
  const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 640u * C) return;
  const unsigned n = e / C, k = e - n * C;
  out[e] = n < 512u ? wpg[(size_t)k * 512 + n] : Wg[(size_t)k * C + (n - 512u)];
}
inline const half* packedConcat(const half* wpg, const half* Wg) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(wpg);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)640 * C * 2));
  packMark();
  packConcatK<<<(640 * C + 255) / 256, 256, 0, STREAM>>>(wpg, Wg, d);
  return made[wpg] = d;
}
// ---- LNH (opus): the single track's pair logits fused into the next block's first tin90K (see trunk.cuh, scheduleSingleTrack)
// the lnh weight W [C][16] (row-major, k by n) zero-sum folded as foldZeroSum4iK, (z + 1/4) W' == LN(x) W, and laid out for
// mma.sync m16n8k16's B fragment: thread (nb, g, q)'s sixteen words - k-step ks, then its two k halves - contiguous
__global__ void lnhFoldK(const half* __restrict__ W, const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst) {
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const float w = __half2float(W[(size_t)k * 16 + n]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  const int nb = n >> 3, gg = n & 7, ks = k >> 4, kk = k & 15, hf = kk >> 3, qq = (kk & 7) >> 1, e = kk & 1;
  dst[(size_t)((((nb * 8 + gg) * 4 + qq) * 8 + ks) * 2 + hf) * 2 + e] = __float2half_rn(a + delta);
}
inline const uint4* lnhPacked(const half* W, const float* g, const float* b) {
  struct Key {
    const half* w; const float *g, *b;
    bool operator<(const Key& o) const { return std::tie(w, g, b) < std::tie(o.w, o.g, o.b); }
  };
  static LF_TLS std::map<Key, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const Key key{ W, g, b };
  auto it = made.find(key);
  if (it != made.end()) return reinterpret_cast<const uint4*>(it->second);
  // (made in the eager pass - the trunk asks for it there - since a capture cannot allocate: asked first inside one, none)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return nullptr;
  half* d; CK(cudaMalloc(&d, (size_t)16 * C * 2));
  packMark();
  lnhFoldK<<<16, C, 0, STREAM>>>(W, g, b, d);
  return reinterpret_cast<const uint4*>(made[key] = d);
}
// the pending logits, armed by the trunk at a block's end: the next tin90 call (the next block's first update, which reads the same
// pair) takes them in its kernel and then calls fork() (the single track's rest, on the second stream); a call that cannot - not
// a folded three-warpgroup form - runs standalone() (lnh90K, then the fork) before anything of its own
struct LnhFuse {
  bool want = false;
  const half* W = nullptr; const float *g = nullptr, *b = nullptr;
  float* out = nullptr; size_t stride = 0;
  bool half = false;                   // (claude, AF3_ST_PLH: out holds f16 logits, stride in halves)
  std::function<void()> fork, standalone;
};
inline LF_TLS LnhFuse LNH;
// (claude/fable/chatgpt #312, the single track's late fork: the rest of the single track - its attention and transition on the
// second stream - forks by default right after the next block's first tin90K, which makes its pair logits; that put it beside
// the OUTGOING triangle's contraction + toutGin. Held until after the INCOMING triangle's contraction (arm 5, before its output
// kernel) it sits beside the incoming triangle instead. SXM ABBA (arm 5 vs 0, trunk ms): 8a 600 -3.0, 800 -1.5, 1000 -4.0,
// 1200 -6.4, 1400 -22.3; 16a 600 -9.8, 800 -32.9, 1000 -29.5, 1200 -16.3, 1400 +1.2; 8p 1000 -5.5, 1400 -2.9; 16p 1000 -22.8,
// 1400 -28.1 (GH200 #2 agrees: arm 5 wins every cell 600..1400 in 8a and 16a, loses at 400). Same launches, same arithmetic,
// same bytes - host-side graph order only. A path that never reaches the incoming contraction still forks: at the next pair
// update (row attention on), at the next scheduleSingleTrack and at the trunk's end. AF3_ST_LATE: 5 (default) | 6 (after the
// incoming tin90K, before its contraction) | 1..4 (before the k-th pair update: incoming triangle, row attention, column
// attention, transition) | 0 (fork at once, as before); held only for token counts in [AF3_ST_LATE_MINN, AF3_ST_LATE_MAXN],
// default [545, any])
inline LF_TLS std::function<void()> ST_LATE_FN;
inline LF_TLS int ST_LATE_K = 0;      // (the arm of the fork now held)
inline int stLateEnv() { static const int v = getenv("AF3_ST_LATE") ? atoi(getenv("AF3_ST_LATE")) : 5; return v; }
inline int stLateFor(int n, bool fp8, bool lag) {
  static const bool hasMin = getenv("AF3_ST_LATE_MINN") != nullptr;
  static const bool hasMax = getenv("AF3_ST_LATE_MAXN") != nullptr;
  static const bool hasEnv = getenv("AF3_ST_LATE") != nullptr;
  static const int minN = hasMin ? atoi(getenv("AF3_ST_LATE_MINN")) : 545;
  static const int maxN = hasMax ? atoi(getenv("AF3_ST_LATE_MAXN")) : 1 << 30;
  // (@Danialgharaie: 8-bit QT7 (385..448) arm 6 forks after incoming tin90K; preserves 16-bit and all explicit env overrides)
  if (!hasEnv && !hasMin && !hasMax && fp8 && n >= 385 && n <= 448) return 6;
  if (n < minN || n > maxN) return 0;
  if (hasEnv) return stLateEnv();
  // (@Danialgharaie: QT10 arm 2 forks before row attention; @tlpinney PR #331: 16-bit extends arm 2 to 700..832 when lag is active)
  return ((n >= 577 && n <= 640) || (!fp8 && lag && n >= 700 && n <= 832)) ? 2 : 5;
}
inline void stLateFlush() { if (ST_LATE_FN) { auto f = std::move(ST_LATE_FN); ST_LATE_FN = nullptr; ST_LATE_K = 0; f(); } }
// (in time: 0 1 6 5 2 3 4)
inline void stLateAt(int k) { const int e = ST_LATE_K; if (e > 0 && (k >= e || (e >= 5 && k >= 2))) stLateFlush(); }
inline void stLateIs(int k) { if (ST_LATE_K == k) stLateFlush(); }
inline void lnhStandalone() { auto f = std::move(LNH.standalone); LNH = {}; f(); }
// at the top of run / run16: whether this call takes the logits (then they are set in p and fork() follows the launch)
inline bool lnhTake(bool fuses, Params& p) {
  if (!LNH.want) return false;
  const uint4* w = fuses ? lnhPacked(LNH.W, LNH.g, LNH.b) : nullptr;
  if (!w) { lnhStandalone(); return false; }
  p.lnhW = w; p.lnhOut = LNH.out; p.lnhStride = (long long)LNH.stride; p.lnhHalf = LNH.half ? 1 : 0;
  return true;
}
struct LnhForkAfter {
  bool on;
  ~LnhForkAfter() { if (on) { auto f = std::move(LNH.fork); LNH = {}; f(); } }
};

// The bf16-plane form (the path without the 8-bit forms: --no-fp8, where this card's fold fell back to triIn256K): the planes in
// the OUTGOING layout for either direction, as the e4m3 form's (T: the pair read transposed) - the contraction then sums over the
// contiguous index alone, so the padding rows, zeroed once and never run, are never summed. The gate is tout90::runGated's.
// TIN90_P16=0 for triIn256K
inline bool run16(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                  __nv_bfloat16* a, __nv_bfloat16* b, int L, int Lp, bool T, bool wantHalf = false, bool* wroteHalf = nullptr) {
  if (wroteHalf) *wroteHalf = false;
  static const bool on = hopperKernels() && !(getenv("TIN90_P16") && !atoi(getenv("TIN90_P16")));
  static const bool tin3_ = !(getenv("AF3_TIN3") && !atoi(getenv("AF3_TIN3")));
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
  static const bool tinFoldEnv_ = !(getenv("AF3_TIN_FOLD") && !atoi(getenv("AF3_TIN_FOLD")));
#else
  constexpr bool tinFoldEnv_ = false;
#endif
  const bool launches = on && pair16 && L >= h90TriMin() && Lp % 16 == 0;
  Params p;
  const LnhForkAfter lnhAfter{ lnhTake(launches && tin3_ && tinFoldEnv_, p) };
  if (!launches) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  // (opus: three warpgroups on the interleaved weight, as run's e4m3 form; AF3_TIN3=0: two)
  static const bool tin3 = !(getenv("AF3_TIN3") && !atoi(getenv("AF3_TIN3")));
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
  static const bool tinFoldEnv = !(getenv("AF3_TIN_FOLD") && !atoi(getenv("AF3_TIN_FOLD")));
#else
  constexpr bool tinFoldEnv = false;
#endif
  const bool tinFold = tin3 && tinFoldEnv;
  static const bool tinN64ppEnv = !(getenv("AF3_TIN_N64PP") && !atoi(getenv("AF3_TIN_N64PP")));
  const bool tinN64pp = tinFold && tinN64ppEnv;
  static const bool pk = !(getenv("AF3_TIN_PK") && !atoi(getenv("AF3_TIN_PK")));
  const bool directHalf = wantHalf && tinN64pp && pk;
  const CUtensorMapDataType planeDt = directHalf ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(planeDt, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mb = tc5a::map3(planeDt, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mt = p.ma;
  static const int tinHaccEnv = getenv("AF3_TIN_HACC") ? atoi(getenv("AF3_TIN_HACC")) : 2;
  const bool useHalfG16 = (tinHaccEnv >= 2) && tinN64pp && pk;
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                    tinN64pp ? (useHalfG16 ? packed4iFolded64<true>(Wp, Wgate, lnScale, lnOffset) : packed4iFolded64(Wp, Wgate, lnScale, lnOffset))
                             : (tinFold ? packed4iFolded(Wp, Wgate, lnScale, lnOffset) : (tin3 ? packed4i(Wp, Wgate) : packed4(Wp, Wgate))),
                    { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 }, { 64, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = nullptr; p.L = L; p.Lp = Lp; setTilesRow(p, (Lp + 63) / 64); p.tiles = Lp * p.tilesRow; p.T = T;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  constexpr int SM = Lay<false, 2, true>::SMEM;
  if (!attr) { smemAttrNamed((tin90K<false, 2, Params, true>), (size_t)SM, "tin90::tin90K<false,2,P16>"); attr = true; }
  if (L < Lp) {                              // (the padding rows are not tiles: zeroed once a buffer, as run's)
    static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)a, (const void*)b, L, Lp)).second) {
      CK(cudaMemsetAsync(a, 0, plane * C * 2, STREAM)); CK(cudaMemsetAsync(b, 0, plane * C * 2, STREAM));
    }
    p.tiles = L * p.tilesRow;
  }
  p.pk = pk;
  p.ptrimBits = pTrim16Bits(L);
  static const int trig = getenv("AF3_TIN_TRIG") ? atoi(getenv("AF3_TIN_TRIG")) : 0;
  p.pdlTrig = trig;
  static const int shiftEnv = getenv("AF3_TIN_SHIFT") ? atoi(getenv("AF3_TIN_SHIFT")) : -1;
  p.rowShift = (shiftEnv >= 0) ? (L > 0 ? shiftEnv % L : 0) : ((L >= 257 && L <= 272) ? 64 : 0);
  static const int erotEnv = getenv("AF3_TIN_EROT") ? atoi(getenv("AF3_TIN_EROT")) : 1;
  p.edgeRot = erotEnv;
  static const int wLateEnv = getenv("AF3_TIN_WLATE") ? atoi(getenv("AF3_TIN_WLATE")) : 1;
  p.wLate = wLateEnv;
  if (tin3) {
    constexpr int SM3 = Lay<false, 2, false, 3>::SMEM;
    static const bool tinEdge16 = !(getenv("AF3_TIN16_EDGE") && !atoi(getenv("AF3_TIN16_EDGE")));
    const int rem = L & 63;
    const int eTiles = L * (L / 64) + (L + 3) / 4;
    const int eGrid = std::min((eTiles + 2) / 3, sms);
    if (tinEdge16 && L >= 129 && rem >= 1 && rem <= 16 && Lp == (L / 64) * 64 + 16 && (L + 3) / 4 <= 3 * eGrid) {
      EdgeParams e{};
      static_cast<Params&>(e) = p;
      e.a = nullptr; e.b = nullptr;
      setTilesRow(e, L / 64);
      e.body = L * e.tilesRow;
      e.tiles = eTiles;
      const uint64_t fast = C * 2, slow = fast * L;
      e.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {C, (uint64_t)L, (uint64_t)L},
                         {T ? slow : fast, T ? fast : slow}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
      auto edgeMap = [&](__nv_bfloat16* v) {
        return tc5a::map3(planeDt, v, {(uint64_t)Lp, (uint64_t)Lp, C},
                           {(uint64_t)Lp * 2, plane * 2}, {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
      };
      e.aEdge = edgeMap(a); e.bEdge = edgeMap(b);
      if (tinN64pp) {
        if (directHalf && useHalfG16) {
          static LF_TLS bool attr3ef64f16g = false;
          if (!attr3ef64f16g) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, true, true>), (size_t)SM3, "tin90K<edge,P16,hacc,f16,hg>"); attr3ef64f16g = true; }
          trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, true, true>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
          if (wroteHalf) *wroteHalf = true;
        } else if (directHalf) {
          static LF_TLS bool attr3ef64f16 = false;
          if (!attr3ef64f16) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, true>), (size_t)SM3, "tin90K<edge,P16,3wg,fold,n64pp,pk,hacc,f16>"); attr3ef64f16 = true; }
          trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, true>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
          if (wroteHalf) *wroteHalf = true;
        } else if (pk && useHalfG16) {
          if (pTrim16On(L)) {
            if (lnTrim16On(L)) {
              static LF_TLS bool attr3ef64hgPL = false;
              if (!attr3ef64hgPL) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, false, true, false, true, true>), (size_t)SM3, "tin90K<edge,P16,hacc,hg,PTRIM,LNTR>"); attr3ef64hgPL = true; }
              trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, false, true, false, true, true>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
            } else {
            static LF_TLS bool attr3ef64hgP = false;
            if (!attr3ef64hgP) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, false, true, false, true>), (size_t)SM3, "tin90K<edge,P16,hacc,hg,PTRIM>"); attr3ef64hgP = true; }
            trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, false, true, false, true>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
            }
          } else {
            static LF_TLS bool attr3ef64hg = false;
            if (!attr3ef64hg) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, false, true>), (size_t)SM3, "tin90K<edge,P16,hacc,hg>"); attr3ef64hg = true; }
            trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, false, true>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
          }
        } else if (pk && tinHaccEnv > 0) {
          static LF_TLS bool attr3ef64h = false;
          if (!attr3ef64h) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, false>), (size_t)SM3, "tin90K<edge,P16,3wg,fold,n64pp,pk,hacc>"); attr3ef64h = true; }
          trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true, true, true, true, false>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
        } else if (pk) {
          static LF_TLS bool attr3ef64 = false;
          if (!attr3ef64) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true, true, true>), (size_t)SM3, "tin90K<edge,P16,3wg,fold,n64pp,pk>"); attr3ef64 = true; }
          trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true, true, true>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
        } else {
          static LF_TLS bool attr3ef64_0 = false;
          if (!attr3ef64_0) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true, true, false>), (size_t)SM3, "tin90K<edge,P16,3wg,fold,n64pp,nopk>"); attr3ef64_0 = true; }
          trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true, true, false>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
        }
        return true;
      }
      if (tinFold) {
        static LF_TLS bool attr3ef = false;
        if (!attr3ef) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3, false, true>), (size_t)SM3, "tin90K<edge,P16,3wg,fold>"); attr3ef = true; }
        trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3, false, true>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
        return true;
      }
      static LF_TLS bool attr3e = false;
      if (!attr3e) { smemAttrNamed((tin90K<false, 2, EdgeParams, true, 3>), (size_t)SM3, "tin90K<edge,P16,3wg>"); attr3e = true; }
      trunkPdlLaunch<0>(tin90K<false, 2, EdgeParams, true, 3>, dim3((unsigned)eGrid), dim3(384), (size_t)SM3, e);
      return true;
    }
    if (tinN64pp) {
      if (directHalf && useHalfG16) {
        static LF_TLS bool attr3f64f16g = false;
        if (!attr3f64f16g) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true, true, true, true, true, true>), (size_t)SM3, "tin90K<P16,hacc,f16,hg>"); attr3f64f16g = true; }
        trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true, true, true, true, true, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
        if (wroteHalf) *wroteHalf = true;
      } else if (directHalf) {
        static LF_TLS bool attr3f64f16 = false;
        if (!attr3f64f16) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true, true, true, true, true>), (size_t)SM3, "tin90K<P16,3wg,fold,n64pp,pk,hacc,f16>"); attr3f64f16 = true; }
        trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true, true, true, true, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
        if (wroteHalf) *wroteHalf = true;
      } else if (pk && useHalfG16) {
        if (pTrim16On(L)) {
          if (lnTrim16On(L)) {
            static LF_TLS bool attr3f64hgPL = false;
            if (!attr3f64hgPL) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true, true, true, true, false, true, false, true, true>), (size_t)SM3, "tin90K<P16,hacc,hg,PTRIM,LNTR>"); attr3f64hgPL = true; }
            trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true, true, true, true, false, true, false, true, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
          } else {
          static LF_TLS bool attr3f64hgP = false;
          if (!attr3f64hgP) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true, true, true, true, false, true, false, true>), (size_t)SM3, "tin90K<P16,hacc,hg,PTRIM>"); attr3f64hgP = true; }
          trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true, true, true, true, false, true, false, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
          }
        } else {
          static LF_TLS bool attr3f64hg = false;
          if (!attr3f64hg) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true, true, true, true, false, true>), (size_t)SM3, "tin90K<P16,hacc,hg>"); attr3f64hg = true; }
          trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true, true, true, true, false, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
        }
      } else if (pk && tinHaccEnv > 0) {
        static LF_TLS bool attr3f64h = false;
        if (!attr3f64h) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true, true, true, true, false>), (size_t)SM3, "tin90K<P16,3wg,fold,n64pp,pk,hacc>"); attr3f64h = true; }
        trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true, true, true, true, false>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
      } else if (pk) {
        static LF_TLS bool attr3f64 = false;
        if (!attr3f64) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true, true, true>), (size_t)SM3, "tin90K<P16,3wg,fold,n64pp,pk>"); attr3f64 = true; }
        trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true, true, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
      } else {
        static LF_TLS bool attr3f64_0 = false;
        if (!attr3f64_0) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true, true, false>), (size_t)SM3, "tin90K<P16,3wg,fold,n64pp,nopk>"); attr3f64_0 = true; }
        trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true, true, false>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
      }
      return true;
    }
    if (tinFold) {
      static LF_TLS bool attr3f = false;
      if (!attr3f) { smemAttrNamed((tin90K<false, 2, Params, true, 3, false, true>), (size_t)SM3, "tin90K<P16,3wg,fold>"); attr3f = true; }
      trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3, false, true>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
      return true;
    }
    static LF_TLS bool attr3 = false;
    if (!attr3) { smemAttrNamed((tin90K<false, 2, Params, true, 3>), (size_t)SM3, "tin90K<P16,3wg>"); attr3 = true; }
    trunkPdlLaunch<0>(tin90K<false, 2, Params, true, 3>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
    return true;
  }
  trunkPdlLaunch<0>(tin90K<false, 2, Params, true>, dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SM, p);
  return true;
}
// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, planes padded to 16 (the FP8 contraction's)
// (t2 == nullptr skips the gating linear so tout90::runGated computes it; packedW: [640][C] if t2 else [512][C]; bias: Params' bias)
// (claude, E8: the folded 8-bit HACC weight [512][128] f16 -> e4m3 at scale 1 (|w| far under 448; satfinite regardless), its K in
// packE8K's order: slot k <- channel (k & ~15) + 8 ((k & 3) >> 1) + 2 ((k >> 2) & 3) + (k & 1). Made once a folded weight, as
// packed4iFolded64 makes that: on the stream, or a side stream and a wait inside a capture)
__global__ void tinPackE8K(const half* __restrict__ w, uint8_t* __restrict__ out, int trim = 0) {
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  out[(size_t)n * C + k] = e4m3TrimBits(__half2float(w[(size_t)n * C + ch]), trim);
}
// (v5 helpers, host and device: an e4m3 value's index in increasing order, -126..126 (the codes' magnitude, signed; -0 = +0))
__host__ __device__ __forceinline__ int tinE8Idx(__nv_fp8_e4m3 e) { const int c = (int)e.__x; return (c & 0x80) ? -(c & 0x7F) : (c & 0x7F); }
__host__ __device__ __forceinline__ double tinE8Val(int i) {
  const int m = i < 0 ? -i : i, ex = m >> 3, f = m & 7;
  const double v = ex ? ldexp(1.0 + f * 0.125, ex - 7) : f * 0.001953125;
  return i < 0 ? -v : v;
}
__host__ __device__ __forceinline__ uint8_t tinE8Code(int i) { return (uint8_t)(i < 0 ? (0x80 | -i) : i); }
// from round-to-nearest, single steps to the neighbouring code that lower J = 128/127 |d|^2 + (1/16 - 1/127) (sum d)^2, the best first
__host__ __device__ inline void tinE8Greedy(int* ti, const double* wv, double* dl, double& S, int trim = 0) {
  const double kD = 128.0 / 127.0, kS = 1.0 / 16 - 1.0 / 127;
  const int step = 1 << trim, top = 126 & ~(step - 1);
  for (int it = 0; it < 4 * 128; ++it) {
    double best = 0; int bi = -1, bt = 0;
    const int dir = S > 0 ? -step : step;
    for (int k = 0; k < 128; ++k) {
      const int t2 = ti[k] + dir;
      if (t2 < -top || t2 > top) continue;
      const double d2 = tinE8Val(t2) - wv[k];
      const double dJ = kD * (d2 * d2 - dl[k] * dl[k]) + kS * ((S - dl[k] + d2) * (S - dl[k] + d2) - S * S);
      if (dJ < best) { best = dJ; bi = k; bt = t2; }
    }
    if (bi < 0) break;
    const double d2 = tinE8Val(bt) - wv[bi];
    S += d2 - dl[bi]; dl[bi] = d2; ti[bi] = bt;
  }
}
// (v5c: the same greedy a WARP a row - lane l holds k = l, l + 32, l + 64, l + 96 in registers; each step's best is the
// smallest (dJ, k), the serial loop's first strict minimum; S summed in k order as there: the host reference's bytes, ChatGPT
// 09:56 - the thread-a-row form cost ~95 ms of a cold 400-token fold over 112 weights)
__global__ void __launch_bounds__(256) tinPackE8CompWK(const half* __restrict__ w, uint8_t* __restrict__ out, int trim = 0) {   // (<<<64, 256>>>)
  const int lane = threadIdx.x & 31, n = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const double kD = 128.0 / 127.0, kS = 1.0 / 16 - 1.0 / 127;
  const int step = 1 << trim, top = 126 & ~(step - 1);
  int ti[4]; double wv[4], dl[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wv[j] = __half2float(w[(size_t)n * 128 + lane + 32 * j]);
    const uint8_t u = e4m3TrimBits((float)wv[j], trim);
    ti[j] = (u & 0x80) ? -(int)(u & 0x7F) : (int)(u & 0x7F);
    dl[j] = tinE8Val(ti[j]) - wv[j];
  }
  double S = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    for (int l = 0; l < 32; ++l) S += __shfl_sync(0xffffffffu, dl[j], l);
  for (int it = 0; it < 4 * 128; ++it) {
    const int dir = S > 0 ? -step : step;
    double best = 0; int bk = 1 << 30;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t2 = ti[j] + dir;
      if (t2 < -top || t2 > top) continue;
      const double d2 = tinE8Val(t2) - wv[j];
      const double dJ = kD * (d2 * d2 - dl[j] * dl[j]) + kS * ((S - dl[j] + d2) * (S - dl[j] + d2) - S * S);
      if (dJ < best) { best = dJ; bk = lane + 32 * j; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const double ob = __shfl_xor_sync(0xffffffffu, best, o); const int ok = __shfl_xor_sync(0xffffffffu, bk, o);
      if (ob < best || (ob == best && ok < bk)) { best = ob; bk = ok; }
    }
    if (bk == (1 << 30)) break;
    double nS = 0;
    if ((bk & 31) == lane) {
      const int j = bk >> 5;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) if (jj == j) {
        const int bt = ti[jj] + dir; const double d2 = tinE8Val(bt) - wv[jj];
        nS = S + (d2 - dl[jj]); dl[jj] = d2; ti[jj] = bt;
      }
    }
    S = __shfl_sync(0xffffffffu, nS, bk & 31);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int k = lane + 32 * j, ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    const int v0 = __shfl_sync(0xffffffffu, ti[0], ch & 31), v1 = __shfl_sync(0xffffffffu, ti[1], ch & 31);
    const int v2 = __shfl_sync(0xffffffffu, ti[2], ch & 31), v3 = __shfl_sync(0xffffffffu, ti[3], ch & 31);
    const int t = (ch >> 5) == 0 ? v0 : (ch >> 5) == 1 ? v1 : (ch >> 5) == 2 ? v2 : v3;
    out[(size_t)n * 128 + k] = tinE8Code(t);
  }
}
__global__ void tinPackE8CompK(const half* __restrict__ w, uint8_t* __restrict__ out, int trim = 0) {   // (<<<4, 128>>>: a thread a row, once a weight)
  const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  int ti[128]; double wv[128], dl[128], S = 0;
  for (int k = 0; k < 128; ++k) { wv[k] = __half2float(w[(size_t)n * 128 + k]); const uint8_t u = e4m3TrimBits((float)wv[k], trim); ti[k] = (u & 0x80) ? -(int)(u & 0x7F) : (int)(u & 0x7F); dl[k] = tinE8Val(ti[k]) - wv[k]; S += dl[k]; }
  tinE8Greedy(ti, wv, dl, S, trim);
  for (int k = 0; k < 128; ++k) {
    const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    out[(size_t)n * 128 + k] = tinE8Code(ti[ch]);
  }
}
inline const uint8_t* tinE8Weight(const half* w) {
  const int tr = covTrim("tin.", COV_BLOCK, C, w8TrimE8(8));
  static LF_TLS std::map<std::pair<const half*, int>, uint8_t*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  const auto key = std::make_pair(w, tr + (covHas("tin.", COV_BLOCK, C) ? 8 : 0));
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap != cudaStreamCaptureStatusNone) return nullptr;     // (a first sight inside a capture: this call stays f16, nothing made)
  uint8_t* d; CK(cudaMalloc(&d, (size_t)512 * C));
  CovTmp cvT; w = covRound(cvT, "tin.", COV_BLOCK, w, 1, C, C, 512, 1.f, tr, STREAM);
  // (v5, ChatGPT #289: the kernel's operand is z + 1/4 with mean(z) = 0, |z|^2 ~ 128, so a row's rounding error d adds z.d + (1/4) sum d:
  // the second term is the SAME at every position - a bias. At pack time, from round-to-nearest, each row greedily takes the
  // neighbouring e4m3 code that lowers J = 128/127 |d|^2 + (1/16 - 1/127) (sum d)^2 - the error's mean square for that operand -
  // until none does. No runtime change; AF3_TIN_E8_COMP=0: plain round-to-nearest, v3's bytes)
  static const bool comp = !(getenv("AF3_TIN_E8_COMP") && !atoi(getenv("AF3_TIN_E8_COMP")));
  if (!comp) {
    packMark();
    tinPackE8K<<<512, C, 0, STREAM>>>(w, d, tr);
    return made[key] = d;
  }
  static const bool packThread = getenv("AF3_TIN_E8_PACKT") && atoi(getenv("AF3_TIN_E8_PACKT"));
  packMark();
  if (packThread) tinPackE8CompK<<<512 / 128, 128, 0, STREAM>>>(w, d, tr);
  else tinPackE8CompWK<<<512 / 8, 256, 0, STREAM>>>(w, d, tr);
  if (getenv("AF3_DIAG_TINW5CMP")) {   // (DIAG: the device pack against the host reference greedy, byte for byte)
    std::vector<half> hw((size_t)512 * C); std::vector<uint8_t> dev((size_t)512 * C);
    CK(cudaMemcpyAsync(hw.data(), w, hw.size() * 2, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(dev.data(), d, dev.size(), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    long diff = 0; double b0 = 0, b1 = 0;
    for (int n = 0; n < 512; ++n) {
      int ti[C]; double wv[C], dl[C], S = 0;
      for (int k = 0; k < C; ++k) {
        wv[k] = __half2float(hw[(size_t)n * C + k]);
        __nv_fp8_e4m3 e;
        e.__x = e4m3TrimBits((float)wv[k], tr);
        ti[k] = tinE8Idx(e); dl[k] = tinE8Val(ti[k]) - wv[k]; S += dl[k];
      }
      b0 += S * S;
      tinE8Greedy(ti, wv, dl, S, tr);
      b1 += S * S;
      for (int k = 0; k < C; ++k) { const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1); diff += dev[(size_t)n * C + k] != tinE8Code(ti[ch]); }
    }
    fprintf(stderr, "TINW5 %p rms(sum d) before %.4g after %.4g | device vs host bytes differing %ld\n", (const void*)w, sqrt(b0 / 512), sqrt(b1 / 512), diff);
  }
  return made[key] = d;
}
// (claude q274, 2026-12-20) The edge form at 513..528 tokens (8-bit incoming fusion declined, outgoing edge tiles): off at level 2,
// where the fused toutgTin90K8 path and the whole-row tiles were 4% of the 8a2 trunk faster (GH200, C157 + the stream gates,
// single-sequence crops, R2 S1, 2-pass trunk, ABBA x2: 516 186.3 -> 178.6, 524 189.3 -> 181.2, 528 191.1 -> 182.9 ms, under
// AF3_TIN_FAST=0, which also cleared p.pk). AF3_TIN_EDGE513=1 / 0 forces it either way; plain and --approx=1 keep it
inline bool edge513() {
  static const int env = getenv("AF3_TIN_EDGE513") ? atoi(getenv("AF3_TIN_EDGE513")) : -1;
  return env >= 0 ? env != 0 : !lfmath::allowApprox2();
}
struct I8Out { const float *a = nullptr, *b = nullptr; bool ran = false, able = false; };      // (the caller arms a and b; ran: this launch wrote int8; able (fable): this launch came through the path that holds the int8 instance)
inline LF_TLS I8Out I8OUT;
inline bool tinE8On() {     // (8-bit --approx; AF3_TIN_E8=0 off; a group run again after a half-accumulator overflow runs without)
  static const bool env = !getenv("AF3_TIN_E8") || atoi(getenv("AF3_TIN_E8")) != 0;
  return env && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
}
inline bool run(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                const half* Wg, uint8_t* a, uint8_t* b, half* t2, int L, int Lp, bool T, const half* packedW = nullptr, const float* bias = nullptr) {
  static const bool hopper = hopperKernels();
  static const bool tin3e = !(getenv("AF3_TIN3") && !atoi(getenv("AF3_TIN3")));
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
  static const bool foldE = !(getenv("AF3_TIN_FOLD") && !atoi(getenv("AF3_TIN_FOLD")));
#else
  constexpr bool foldE = false;
#endif
  const bool launches = hopper && pair16 && L >= h90TriMin() && Lp % 16 == 0;
  Params p;
  const LnhForkAfter lnhAfter{ lnhTake(launches && !t2 && !packedW && !bias && tin3e && foldE, p) };
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 16) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  static const bool tin3env = !(getenv("AF3_TIN3") && !atoi(getenv("AF3_TIN3")));
  static const bool tinSwzEnv = !(getenv("AF3_TIN_SWZ") && !atoi(getenv("AF3_TIN_SWZ")));
#if !defined(AF3_TIN_FAST) || AF3_TIN_FAST
  static const bool tinFoldEnv = !(getenv("AF3_TIN_FOLD") && !atoi(getenv("AF3_TIN_FOLD")));
#else
  constexpr bool tinFoldEnv = false;
#endif
  const bool tin3 = !t2 && tin3env && !packedW;
  static const int trig = getenv("AF3_TIN_TRIG") ? atoi(getenv("AF3_TIN_TRIG")) : 0;
  p.pdlTrig = trig;
  const bool tinSwz = tin3 && tinSwzEnv;
  const bool tinFold = tin3 && tinFoldEnv && !bias;
  const auto abSw = tinSwz ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, abSw);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, abSw);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = bias; p.L = L; p.Lp = Lp; setTilesRow(p, (Lp + 63) / 64); p.tiles = Lp * p.tilesRow; p.T = T;
  static const bool tinFast = !(getenv("AF3_TIN_FAST") && !atoi(getenv("AF3_TIN_FAST")));
  p.pk = tinFast;
  static const int erotEnv8 = getenv("AF3_TIN_EROT") ? atoi(getenv("AF3_TIN_EROT")) : 1;
  p.edgeRot = erotEnv8;
  static const int wLateEnv8 = getenv("AF3_TIN_WLATE") ? atoi(getenv("AF3_TIN_WLATE")) : 1;
  p.wLate = wLateEnv8;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (t2) {
    p.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, (uint64_t)Lp, (uint64_t)Lp }, { (uint64_t)C * 2, (uint64_t)Lp * C * 2 },
                      T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, packedW ? packedW : packed(Wp, Wgate, Wg), { (uint64_t)C, 640, 1 }, { (uint64_t)C * 2, (uint64_t)640 * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    static LF_TLS bool attr = false;
    constexpr int SM = Lay<true, 2>::SMEM;
    if (!attr) { smemAttrNamed((tin90K<true, 2>), (size_t)SM, "tin90::tin90K"); attr = true; }
    tin90K<true, 2><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SM, STREAM>>>(p);
  } else {
    // (opus: three warpgroups on the interleaved weight, tin90K<..., 3> - twelve warps an SM for eight, the kernel latency-bound
    // (61% of cycles no eligible warp). A GH200 at 261 tokens, 8-bit, trunk 284.1 -> 280.0 ms, identical output. AF3_TIN3=0: two)
    static const bool skipRows = !(getenv("AF3_TIN_ROWS") && !atoi(getenv("AF3_TIN_ROWS")));
    static const bool tin8HaccEnv = !(getenv("AF3_TIN8_HACC") && !atoi(getenv("AF3_TIN8_HACC")));
    // (claude, E8: at 193-207 tokens the E8 HACC form takes the edge form's place when E8 is on - 200 8a -0.40%, GH200 2026-12-18;
    // AF3_TIN_E8_EDGE=1 keeps the f16 edge form there. 257-268 / 513-528 are unmeasured and keep the edge form)
    static const bool e8Edge = getenv("AF3_TIN_E8_EDGE") && atoi(getenv("AF3_TIN_E8_EDGE")) != 0;
    // (claude 12-19, after Fable's 200 census: the E8 HACC form itself with the four-row edge tiles at 193-207, 800 -> 650 tiles at
    //  200 = two waves of three warpgroups instead of 2 + 8 tiles; the same arithmetic a position. GH200 R10 8a2 200, 3 ABBA rounds,
    //  bytes equal: tin90K 8.92 -> 7.33 ms a fold, trunk 119.9 -> 118.6. AF3_TIN_E8EH=0: the whole-row form)
    static const bool e8EhEnv = !(getenv("AF3_TIN_E8EH") && !atoi(getenv("AF3_TIN_E8EH")));
    const bool e8EH = e8EhEnv && !e8Edge && skipRows && sms >= 114 && L < Lp && Lp <= (L / 64) * 64 + 32 && L >= 193 && L <= 207 &&
        tin8HaccEnv && tin3 && tinSwz && tinFold && !packedW && tinE8On();
    const bool useEdge8 = e8EH || (skipRows && sms >= 114 && L < Lp && Lp <= (L / 64) * 64 + 32 &&
        ((L >= 193 && L <= 207) || (L >= 257 && L <= 268) || (tinFast && edge513() && L >= 513 && L <= 528)) &&
        !(L <= 207 && !e8Edge && tin8HaccEnv && tin3 && tinSwz && tinFold && !packedW && tinE8On()));
    const bool useTin8Hacc = tin8HaccEnv && tin3 && tinSwz && tinFold && !packedW && (!useEdge8 || e8EH);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
                      packedW ? packedW : (useTin8Hacc ? packed4iFolded64<true>(Wp, Wgate, lnScale, lnOffset) : (tinFold ? packed4iFolded(Wp, Wgate, lnScale, lnOffset) : (tin3 ? packed4i(Wp, Wgate) : packed4(Wp, Wgate)))),
                      { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 }, { 64, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const uint8_t* w8 = useTin8Hacc && tinE8On() ? tinE8Weight(packed4iFolded64<true>(Wp, Wgate, lnScale, lnOffset)) : nullptr;
    const bool useE8 = w8 != nullptr;
    if (useE8)
      p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, { (uint64_t)C, 512, 1 },
                        { (uint64_t)C, (uint64_t)512 * C }, { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    static LF_TLS bool attr = false;
    constexpr int SM = Lay<false, 3>::SMEM;
    if (!attr) { smemAttrNamed((tin90K<false, 3>), (size_t)SM, "tin90::tin90K<false,3>"); attr = true; }
    // (the planes' padding ROWS are not tiles, as in ESMFold2's triIn90W8K: a job's first call zeroes a and b and the tiles of
    // rows past L are not run - at 261 tokens 1,360 tiles are 1,305, six waves of two a block over the SMs are five.
    // AF3_TIN_ROWS=0 runs them as before)
    if (skipRows && L < Lp) {
      static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;   // (per thread, as run16's: AF2 --multi workers)
      static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
      (void)hookZ;
      if (zeroed.insert(std::make_tuple((const void*)a, (const void*)b, L, Lp)).second) {
        CK(cudaMemsetAsync(a, 0, plane * C, STREAM)); CK(cudaMemsetAsync(b, 0, plane * C, STREAM));
      }
      // (claude) nor the padding COLUMN tiles past the last one holding a real column: a plane whose rows were widened for
      // alignment (pairtrack.cuh's trianglePlaneSize, 8-bit 800 -> 896 and 1200 -> 1280) keeps them zero from the memset above,
      // and its contraction reads only the first (n + 15) / 16 * 16 columns. GH200 8b, ABBA 2 x 2 x 2, the same bytes: 1200
      // 7171.8 / 7173.9 -> 7153.2 / 7149.6 ms; with the 896 plane, 800 3087.8 / 3085.4 -> 3077.0 / 3075.4. AF3_TIN_LCOLS=0: as before
      static const bool lcols = !(getenv("AF3_TIN_LCOLS") && !atoi(getenv("AF3_TIN_LCOLS")));
      if (lcols && (L + 63) / 64 < p.tilesRow && Lp - (L / 64) * 64 > 32) setTilesRow(p, (L + 63) / 64);
      p.tiles = L * p.tilesRow;
    }
    // Pack the final 1..16 positions of four rows into one 64-position tile.
    // These lengths save a wave at 228 workers. With no gate, mt is available
    // for the input map, whose strides put the short dimension first.
    if (useEdge8 && (!e8EH || useE8)) {   // (ChatGPT: if the e4m3 weight is not ready yet, the whole-row E8EH map is N64-packed: take the HACC path below)
      EdgeParams e{};
      static_cast<Params&>(e) = p;
      static const bool tinWideEdge = !(getenv("AF3_TIN_WE") && !atoi(getenv("AF3_TIN_WE")));
      const bool wideE = tin3 && tinWideEdge && Lp == (L / 64) * 64 + 32;
      e.a = wideE ? nullptr : a; e.b = wideE ? nullptr : b;
      setTilesRow(e, L / 64);
      e.body = L * e.tilesRow;
      e.tiles = e.body + (L + 3) / 4;
      const uint64_t fast = C * 2, slow = fast * L;
      e.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {C, (uint64_t)L, (uint64_t)L},
                         {T ? slow : fast, T ? fast : slow}, {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
      auto edgeMap = [&](uint8_t* v) {
        return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, v, {(uint64_t)Lp, (uint64_t)(wideE ? L : Lp), C},
                           {(uint64_t)Lp, plane}, {wideE ? 32u : 16u, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
      };
      e.aEdge = edgeMap(a); e.bEdge = edgeMap(b);
      static LF_TLS bool attrE = false;
      if (!attrE) { smemAttrNamed((tin90K<false, 3, EdgeParams>), (size_t)SM, "tin90K<edge>"); attrE = true; }
      if (e8EH && useE8) {
        constexpr int SMEE = Lay<false, 2, false, 3, true>::SMEM;
        auto k = tin90K<false, 2, EdgeParams, false, 3, true, true, true, true, true, false, false, true>;
        static LF_TLS bool readyEE = false;
        if (!readyEE) { smemAttrNamed(k, (size_t)SMEE, "tin90K<edge,3wg,e8,hacc>"); readyEE = true; }
        trunkPdlLaunch<0>(k, dim3((unsigned)std::min((e.tiles + 2) / 3, sms)), dim3(384), (size_t)SMEE, e);
        return true;
      }
      if (tin3) {
        constexpr int SM3 = Lay<false, 2, false, 3>::SMEM;
        auto goE = [&](auto swzTag, auto foldTag) {
          auto k = tin90K<false, 2, EdgeParams, false, 3, decltype(swzTag)::value, decltype(foldTag)::value>;
          static LF_TLS bool ready = false;
          if (!ready) { smemAttrNamed(k, (size_t)SM3, "tin90K<edge,3wg>"); ready = true; }
          trunkPdlLaunch<0>(k, dim3((unsigned)std::min((e.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, e);
        };
        if (tinSwz && tinFold) goE(std::true_type{}, std::true_type{});
        else if (tinSwz)       goE(std::true_type{}, std::false_type{});
        else if (tinFold)      goE(std::false_type{}, std::true_type{});
        else                   goE(std::false_type{}, std::false_type{});
        return true;
      }
      trunkPdlLaunch<0>(tin90K<false, 3, EdgeParams>, dim3((unsigned)sms), dim3(NTHR), (size_t)SM, e);
      return true;
    }
    if (tin3) {
      constexpr int SM3 = Lay<false, 2, false, 3>::SMEM;
      if (useE8) {
        // (AF3_TIN_E8_NST=3: three tile stages a warpgroup in the 64 KB the e4m3 weight frees; 2: as the f16 form)
        static const int e8nst = getenv("AF3_TIN_E8_NST") ? atoi(getenv("AF3_TIN_E8_NST")) : 2;
        const unsigned grid = (unsigned)std::min((p.tiles + 2) / 3, sms);
        if (e8nst == 3) {
          constexpr int SME3 = Lay<false, 3, false, 3, true>::SMEM;
          static LF_TLS bool readyE83 = false;
          if (!readyE83) { smemAttrNamed((tin90K<false, 3, Params, false, 3, true, true, true, true, true, false, false, true>), (size_t)SME3, "tin90K<3wg,e8,hacc,nst3>"); readyE83 = true; }
          trunkPdlLaunch<0>(tin90K<false, 3, Params, false, 3, true, true, true, true, true, false, false, true>, dim3(grid), dim3(384), (size_t)SME3, p);
          return true;
        }
        I8OUT.able = lfmath::allowApprox2() && !fl90::PV_HACC_HOLD;
        if (I8OUT.a && I8OUT.b && lfmath::allowApprox2() && !fl90::PV_HACC_HOLD) {      // (#727; otherwise e4m3 as before and I8OUT.ran stays false)
          constexpr int SMI = Lay<false, 2, false, 3, true>::SMEM + 512;
          static_assert(SMI <= 232448, "tin90 int8 planes shared memory");
          ParamsI8 pi{};
          static_cast<Params&>(pi) = p; pi.gamma = I8OUT.a; pi.beta = I8OUT.b;
          auto k0 = tin90K<false, 2, ParamsI8, false, 3, true, true, true, true, true, false, false, true, false, false, 0>;
          auto k2 = tin90K<false, 2, ParamsI8, false, 3, true, true, true, true, true, false, false, true, false, false, 2>;
          auto k3 = tin90K<false, 2, ParamsI8, false, 3, true, true, true, true, true, false, false, true, false, false, 3>;
          auto k4 = tin90K<false, 2, ParamsI8, false, 3, true, true, true, true, true, false, false, true, false, false, 4>;
          static LF_TLS bool readyI8 = false;
          if (!readyI8) {
            smemAttrNamed(k0, (size_t)SMI, "tin90K<3wg,e8,hacc,i8>");
            smemAttrNamed(k2, (size_t)SMI, "tin90K<3wg,e8,hacc,i8,T2>");
            smemAttrNamed(k3, (size_t)SMI, "tin90K<3wg,e8,hacc,i8,T3>");
            smemAttrNamed(k4, (size_t)SMI, "tin90K<3wg,e8,hacc,i8,T4>");
            readyI8 = true;
          }
          const int i8t = i8TrimMode();
          if      (i8t == 4) trunkPdlLaunch<0>(k4, dim3(grid), dim3(384), (size_t)SMI, pi);
          else if (i8t == 3) trunkPdlLaunch<0>(k3, dim3(grid), dim3(384), (size_t)SMI, pi);
          else if (i8t == 2) trunkPdlLaunch<0>(k2, dim3(grid), dim3(384), (size_t)SMI, pi);
          else               trunkPdlLaunch<0>(k0, dim3(grid), dim3(384), (size_t)SMI, pi);
          I8OUT.ran = true;
          return true;
        }
        constexpr int SME = Lay<false, 2, false, 3, true>::SMEM;
        static LF_TLS bool readyE8 = false;
        if (!readyE8) { smemAttrNamed((tin90K<false, 2, Params, false, 3, true, true, true, true, true, false, false, true>), (size_t)SME, "tin90K<3wg,e8,hacc>"); readyE8 = true; }
        trunkPdlLaunch<0>(tin90K<false, 2, Params, false, 3, true, true, true, true, true, false, false, true>, dim3(grid), dim3(384), (size_t)SME, p);
        return true;
      }
      if (useTin8Hacc) {
        static LF_TLS bool readyH8 = false;
        if (!readyH8) { smemAttrNamed((tin90K<false, 2, Params, false, 3, true, true, true, true, true, false>), (size_t)SM3, "tin90K<3wg,e8,hacc>"); readyH8 = true; }
        trunkPdlLaunch<0>(tin90K<false, 2, Params, false, 3, true, true, true, true, true, false>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
        return true;
      }
      auto goB = [&](auto swzTag, auto foldTag) {
        auto k = tin90K<false, 2, Params, false, 3, decltype(swzTag)::value, decltype(foldTag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { smemAttrNamed(k, (size_t)SM3, "tin90K<3wg>"); ready = true; }
        trunkPdlLaunch<0>(k, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)SM3, p);
      };
      if (tinSwz && tinFold) goB(std::true_type{}, std::true_type{});
      else if (tinSwz)       goB(std::true_type{}, std::false_type{});
      else if (tinFold)      goB(std::false_type{}, std::true_type{});
      else                   goB(std::false_type{}, std::false_type{});
      return true;
    }
    trunkPdlLaunch<0>(tin90K<false, 3>, dim3((unsigned)std::min((p.tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SM, p);
  }
  return true;
}
}  // namespace tin90
