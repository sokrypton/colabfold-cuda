// triin90.cuh - ESMFold2's triangle input kernel on Hopper (sm_90a), for an H100/H200 in place of triIn256K (af3/src/fused256.cuh), with its
// contract: the pair (bf16, the fused trunk's PAIR16, or f32) LayerNormed, the a and b projections gated and masked into the channel-major
// bf16 planes the contraction reads (a = sigmoid(x Wag) (x Wap) mask, b likewise), and the output gate's raw projection x Wog into t2,
// [Lp][Lp][C] f16 rows. Persistent CTAs of three warpgroups: one producer issuing TMA (the 128-token pair tile, then a 4-slot ring of the
// weight blocks), two consumers of 64 tokens each (LayerNorm into f16 A fragments in registers, wgmma m64n64k16 against the weight block in
// shared memory, the epilogue staged by stmatrix and stored by TMA). 20 weight blocks of 64 outputs: 16 for the a/b planes (32 gates, then
// the 32 projections they gate), 4 for t2. The design follows biohub's esm 3.5.1 "fast" Hopper kernels (opt_core's trimul_native K1).
#pragma once
#include "../../af3/src/kshard.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <utility>
#include "trioutin16.h"

// the weights by name: ESMFold2's own accessors, or - where af3/src/pairtrack.cuh includes these kernels for its family's
// 256-channel models (Protenix-2, Chai-1, IntelliFold-2) - that build's, defined before the include (the names after the
// block's prefix are the same in both; warp-eval's 367ba66f)
#ifndef TRI90_F
#define TRI90_F(n) F(n)
#define TRI90_FH(n) Fh(n)
#endif
namespace tri90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TRI90 1
#else
#define LF_TRI90 0
#endif

constexpr int CZ = 256, KS = CZ / 16;                    // channels; k-steps of 16
constexpr int BI = 2, BJ = 64, BMT = BI * BJ;            // a tile: 2 pair rows x 64 tokens (each consumer warpgroup one row's 64)
constexpr int NCWG = 2, NTHR = 128 * (NCWG + 1);         // consumer warpgroups; threads (+ the producer warpgroup)
constexpr int PROD_REGS = 40, CONS_REGS = 232;           // setmaxnreg split of 384 x 168 registers
constexpr int CHUNK_BYTES = BMT * 128;                   // the tile in chunks of [128 tokens][128 bytes] (64 bf16 or 32 f32 channels), swizzled rows
constexpr int NKC = CZ / 64;                             // weight k-chunks of [64 n][64 k] f16 (8 KB) a block
// the weight ring: a bf16 tile (64 KB) leaves room for whole-block slots and two blocks in flight (block b + 1's MMAs under block b's
// epilogue); an f32 tile (128 KB) takes half-block slots and one block at a time
template <bool ZF32> struct Ring {
  static constexpr int SKCH = ZF32 ? 2 : 4, SPB = NKC / SKCH, NSLOT = 4, SLOT = SKCH * 8192, BYTES = NSLOT * SLOT;
  static constexpr bool TWO = SPB == 1;
};
constexpr int NSLOT = 4;
constexpr int NAB = 2 * CZ / 32, NG = CZ / 64, NBLK = NAB + NG;   // 16 a/b blocks (32 plane channels each), 4 gate blocks (64 t2 channels)
template <bool ZF32> struct Tile { static constexpr int CH = ZF32 ? 32 : 64, NKCA = CZ / CH, BYTES = NKCA * CHUNK_BYTES; };
constexpr int STAGE_WG = 16384;                          // a consumer warpgroup's two staging buffers of 8 KB (a/b: [32 ch][64 tok]; t2: [64 tok][64 ch])
constexpr int SMEM_STAGE = NCWG * STAGE_WG, SMEM_GB = 2 * CZ * 4;
constexpr int NBAR = 2 + 2 * NSLOT + 1, SMEM_BAR = 128;
template <bool ZF32> constexpr int smemOf() { return Tile<ZF32>::BYTES + Ring<ZF32>::BYTES + SMEM_STAGE + SMEM_GB + SMEM_BAR; }
static_assert(smemOf<true>() <= 232448 && smemOf<false>() <= 232448, "shared memory over sm_90's 227 KB");
static_assert(NBAR * 8 <= SMEM_BAR, "barriers");

struct Params {
  CUtensorMap tm_z;      // pair bf16 | f32 [n (i)][n (j)][CZ]: dims {CZ, n, n}, box {64 | 32, BJ, BI}, SW128, out of bounds -> 0
  CUtensorMap tm_w;      // packed weights f16 [NBLK * 64 (n)][CZ (k)]: dims {CZ, NBLK * 64, 1}, box {64, 64, 1}, SW128
  CUtensorMap tm_ab;     // planes bf16 [2 CZ (ch)][np (i)][np (j)]: dims {np, np, 2 CZ}, box {64, 1, 32}, SW128
  CUtensorMap tm_t2;     // t2 f16 [np (i)][np (j)][CZ]: dims {CZ, np, np}, box {64, 64, 1}, SW128
  const float* mask;     // [n][n] f32 or null
  const float* gamma; const float* beta;
  int nr, nc, tiles_j, num_tiles;   // the pair as nr rows of nc tokens (n x n, or flat: n * n / 64 rows of 64 - host's grid())
  float inv;                         // W8: 1 / (lnScale x the weights' scale)
  int mt;                            // the pair read transposed (the incoming direction's planes): the mask then at [j][i]
  float eps;
  float lnScale;                     // W8 input LayerNorm E4M3 scale (default 16.f)
  int half0;                         // tileAt's
  int liveK;                         // W8: the planes of a (and of b) the contraction reads, a multiple of 64 (CZ: all); the rest are not made
};

#define T90_DEVI __device__ __forceinline__
// The tiles of an n x n pair. The last wave over the SMs is often less than half full: its tiles then run as two each, a consumer
// warpgroup's 64 positions apiece on an SM of its own (the other warpgroup only keeps the barriers, the `idle` lines of each kernel).
// The columns past the last whole 64 are one tile every 8 rows (1-16 of them) or every 4 (17-32), not a tile every 2 mostly on padding.
//   half0  the first launch index that is half a tile (0: none);  eh  an edge tile's rows, 8 | 4 (0: no edge), its columns 128 / eh
struct TileAt { int i0, j0; bool edge; };
T90_DEVI TileAt tileAt(int k, int half0, int tiles_j, int body = 0, int eh = 0) {
  int side = 0;
  if (half0 && k >= half0) { const int h = k - half0; k = half0 + (h >> 1); side = h & 1; }
  if (eh && k >= body) return { (k - body) * eh + side * (eh >> 1), tiles_j * BJ, true };
  return { (k / tiles_j) * BI + side, (k % tiles_j) * BJ, false };
}
#ifndef LF_TRI90_WAVES
#define LF_TRI90_WAVES 1      // off (whole tiles, and an edge of 1-16 columns alone): --define=LF_TRI90_WAVES=0
#endif
#ifndef LF_TRIIN90_INTERIOR_MASK
#define LF_TRIIN90_INTERIOR_MASK 1  // (triIn90K: bit-exact interior vA&&vB path skips *mA/*mB FFMAs when !HAS_MASK)
#endif
#ifndef LF_EF2_LN_EXACT
#define LF_EF2_LN_EXACT 1  // bit-exact LN: pre-scaled float4 sGB (LDS.128) + 3-shuffle ln_regs8_p8_fast
#endif
#if LF_EF2_LN_EXACT != 0 && LF_EF2_LN_EXACT != 1
#error "LF_EF2_LN_EXACT must be 0 or 1"
#endif
#ifndef LF_TRI16_BF16
#define LF_TRI16_BF16 1             // --approx=2 native bf16x2 LN + wgmma.f32.bf16.bf16 in 16-bit triIn90K<edge> + triOutTrans90F16K
#endif
#ifndef LF_TRIIN16_L2H
#define LF_TRIIN16_L2H 1            // L2 evict_first on streaming pair/ab + evict_last(0.5) on reused weights in triIn90K<edge>
#endif
// FAST_LN of the trunk's fused e4m3 kernels: 0 the two-step form, 1 single-pass fp32, 2 single-pass on packed bf16x2 / f16x2 with the statistics in
// eight-term 16-bit chains summed in fp32. 2 moves last digits of e4m3 operands, so the host takes it with --approx=2 only (lnPacked)
#ifndef LF_EF2_LN_PACKED
#define LF_EF2_LN_PACKED 1
#endif
#if LF_EF2_LN_PACKED != 0 && LF_EF2_LN_PACKED != 1
#error "LF_EF2_LN_PACKED must be 0 or 1"
#endif
// the last wave of `tiles` in halves where that is one wave still; returns the launches, half0 set
inline int halveLast(int tiles, int sms, int& half0) {
  half0 = 0;
  const int full = tiles / sms * sms, rest = tiles - full;
  if (!LF_TRI90_WAVES || !full || !rest || 2 * rest > sms) return tiles;
  half0 = full;
  return full + 2 * rest;
}
inline float wavesOf(int tiles, int sms) { const int r = tiles % sms; return tiles / sms + (!r ? 0.f : LF_TRI90_WAVES && tiles > sms && 2 * r <= sms ? .62f : 1.f); }
// the right edge's tile rows for n tokens in planes np wide (0: no such edge)
inline int edgeRows(int n, int np) {
  const int rem = n & 63, base = n / BJ * BJ;
  if (n <= 192 || !rem) return 0;
  if (rem <= 16 && np >= base + 16) return 8;
  return LF_TRI90_WAVES && rem > 16 && rem <= 32 && np >= base + 32 ? 4 : 0;
}
#if LF_TRI90
T90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
T90_DEVI void stsm_x4_t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
T90_DEVI void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
T90_DEVI float2 lds64f(uint32_t a) { float2 v; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v; }
#if LF_EF2_LN_EXACT
T90_DEVI float4 lds128f(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v; }
#endif
T90_DEVI uint32_t bf2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
T90_DEVI uint32_t hf2(float lo, float hi) { const __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&h); }
T90_DEVI uint32_t fmabf2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
T90_DEVI uint32_t fmahf2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
// one pair of channels of the prepared table: {gamma, gamma', scale beta, scale beta'}; packed in .x (gamma) and .y (beta) for the packed forms
template <int M> T90_DEVI float4 ln_gb(float g0, float g1, float c0, float c1, bool half = false) {
  if constexpr (M == 2)
    return half ? make_float4(__uint_as_float(hf2(g0, g1)), __uint_as_float(hf2(c0, c1)), 0.f, 0.f)
                : make_float4(__uint_as_float(bf2(g0, g1)), __uint_as_float(bf2(c0, c1)), 0.f, 0.f);
  else return make_float4(g0, g1, c0, c1);
}
T90_DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float rsqrtf_(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float tanhf_(float x) { float y; asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
// sigmoid(g) = (1 + tanh(g / 2)) / 2: one MUFU operation where 1 / (1 + 2^(-g log2 e)) takes two (ex2, rcp) - the special-function unit is
// these kernels' most-sampled stall after the tensor pipe; tanh.approx's ~2^-11 relative error is below the f16/bf16 rounding every
// sigmoid here is followed by
T90_DEVI float sigm(float g) { return fmaf(0.5f, tanhf_(0.5f * g), 0.5f); }
T90_DEVI uint32_t pack_bf16(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
T90_DEVI uint32_t t90_fmabf2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
T90_DEVI uint32_t t90_addbf2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
T90_DEVI uint2 t90_lds_u2(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
T90_DEVI uint64_t t90_evict_first() { uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol)); return pol; }
T90_DEVI uint64_t t90_evict_last05() { uint64_t pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 0.5;\n" : "=l"(pol)); return pol; }
T90_DEVI void t90_tma3_h(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
T90_DEVI void t90_tma3s_h(const CUtensorMap* m, const void* src, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
T90_DEVI uint32_t pack_h2(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
T90_DEVI uint32_t pack_e4m3x4(float a0, float b0, float a1, float b1) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b0), "f"(a0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(b1), "f"(a1));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
T90_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory"); }
T90_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
T90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
T90_DEVI void mbar_arrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(smem_u32(b)) : "memory"); }
T90_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
T90_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
}
T90_DEVI void tma_load_3d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
T90_DEVI void tma_store_3d(const CUtensorMap* m, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
T90_DEVI void tma_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
T90_DEVI void tma_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
T90_DEVI void tma_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory"); }
T90_DEVI void tma_wait_read2() { asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory"); }
T90_DEVI void tma_wait_all() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
T90_DEVI void prefetch_map(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> T90_DEVI void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
template <int N> T90_DEVI void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
T90_DEVI void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
T90_DEVI uint64_t smem_desc(uint32_t a) {        // K-major, 128B swizzle: leading byte offset 16 (unused), stride 1024 (8 rows of 128 B)
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
T90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
T90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
T90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
T90_DEVI void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
T90_DEVI void wgmma_wait2() { asm volatile("wgmma.wait_group.sync.aligned 2;\n" ::: "memory"); }
T90_DEVI void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
T90_DEVI void fence_reg(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
template <int N> T90_DEVI void fence_regs(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) fence_reg(a[i]);
}
template <int N> T90_DEVI void fence_regs(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) fence_reg(a[i]);
}
// D[64x256 f32] (+)= A[64x16 f16, registers] B[16x256 f16, smem descriptor]
T90_DEVI void wgmma_rs_n256(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// D[64x64 f32] (+)= A[64x16 f16, registers] B[16x64 f16, smem descriptor]
T90_DEVI void wgmma_rs_n64d(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// D[64x64 f32] (+)= A[64x16 f16, smem descriptor] B[16x64 f16, smem descriptor]
T90_DEVI void wgmma_ss_n64(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}

template <int OFF, int SD = 1>
T90_DEVI void mma64r(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
// the same with e4m3 operands, 32 k a step: A's registers hold rows g and g + 8, four k a register
template <int OFF, int SD = 1>
T90_DEVI void mma64r8(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int... Is>
T90_DEVI void chain8_(float (&acc)[32], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma64r8<(Is >> 2) * 8192 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain8(float (&acc)[32], const uint32_t (&f)[KS / 2][4], uint64_t desc) {
  chain8_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS / 2>{});
}
template <int OFF>
T90_DEVI void mma256r(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF, int SD = 1>
T90_DEVI void mma128f(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int... I>
T90_DEVI void chain128f(float (&acc)[64], const uint32_t (&f)[KS][4], uint64_t d, std::integer_sequence<int, I...>) {
  (mma128f<(I >> 2) * 16384 + (I & 3) * 32, I ? 1 : 0>(acc, f[I], (uint32_t)d, (uint32_t)(d >> 32)), ...);
}
#if LF_TRI16_BF16 || (defined(LF_TRI90_KERNELS_ONLY) && defined(LF_OI16_BF16) && LF_OI16_BF16)
template <int OFF, int SD = 1>
T90_DEVI void mma64r_bf(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int K0, int... Is>
T90_DEVI void chain64_bf_(float (&acc)[32], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma64r_bf<(Is >> 2) * 8192 + (Is & 3) * 32, (K0 == 0 && Is == 0) ? 0 : 1>(acc, f[K0 + Is], lo, hi), ...);
}
template <int K0, int N> T90_DEVI void chain64_bf(float (&acc)[32], const uint32_t (&f)[KS][4], uint64_t desc) {
  chain64_bf_<K0>(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, N>{});
}
template <int OFF, int SD = 1>
T90_DEVI void mma128bf(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int... I>
T90_DEVI void chain128bf(float (&acc)[64], const uint32_t (&f)[KS][4], uint64_t d, std::integer_sequence<int, I...>) {
  (mma128bf<(I >> 2) * 16384 + (I & 3) * 32, I ? 1 : 0>(acc, f[I], (uint32_t)d, (uint32_t)(d >> 32)), ...);
}
template <int OFF, int SD = 1>
T90_DEVI void mma256r_bf_sd(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71]), "=f"(d[72]), "=f"(d[73]), "=f"(d[74]), "=f"(d[75]), "=f"(d[76]), "=f"(d[77]), "=f"(d[78]), "=f"(d[79]), "=f"(d[80]), "=f"(d[81]), "=f"(d[82]), "=f"(d[83]), "=f"(d[84]), "=f"(d[85]), "=f"(d[86]), "=f"(d[87]), "=f"(d[88]), "=f"(d[89]), "=f"(d[90]), "=f"(d[91]), "=f"(d[92]), "=f"(d[93]), "=f"(d[94]), "=f"(d[95]), "=f"(d[96]), "=f"(d[97]), "=f"(d[98]), "=f"(d[99]), "=f"(d[100]), "=f"(d[101]), "=f"(d[102]), "=f"(d[103]), "=f"(d[104]), "=f"(d[105]), "=f"(d[106]), "=f"(d[107]), "=f"(d[108]), "=f"(d[109]), "=f"(d[110]), "=f"(d[111]), "=f"(d[112]), "=f"(d[113]), "=f"(d[114]), "=f"(d[115]), "=f"(d[116]), "=f"(d[117]), "=f"(d[118]), "=f"(d[119]), "=f"(d[120]), "=f"(d[121]), "=f"(d[122]), "=f"(d[123]), "=f"(d[124]), "=f"(d[125]), "=f"(d[126]), "=f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
#endif
// ...with e4m3 operands, 32 k a step (A's registers as mma64r8's)
// Each 128-column half uses the same K stride as the full 256-column weight tile.
template <int OFF, int SD = 1>
T90_DEVI void mma128r8(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int... Is>
T90_DEVI void chain128_8_(float (&acc)[64], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma128r8<(Is >> 2) * 32768 + (Is & 3) * 32, (Is == 0) ? 0 : 1>(acc, f[Is], lo, hi), ...);
}
template <int... Is>
T90_DEVI void chain128_8_16k_(float (&acc)[64], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma128r8<(Is >> 2) * 16384 + (Is & 3) * 32, (Is == 0) ? 0 : 1>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain128_8_16k(float (&acc)[64], const uint32_t (&f)[KS / 2][4], uint64_t desc) {
  chain128_8_16k_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS / 2>{});
}

template <int OFF, int SD = 1>
T90_DEVI void mma256r8(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
    "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, %135, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "n"(SD));
}
template <int... Is>
T90_DEVI void chain256_8_(float (&acc)[128], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma256r8<(Is >> 2) * 32768 + (Is & 3) * 32, (Is == 0) ? 0 : 1>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain256_8(float (&acc)[128], const uint32_t (&f)[KS / 2][4], uint64_t desc) {
  chain256_8_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS / 2>{});
}
// K-major rows of 64 bytes under the 64B swizzle
T90_DEVI uint64_t smem_desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
template <int OFFA, int OFFB, int SD = 1>
T90_DEVI void mma64s(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}

// a K chain over one shared-memory block of [n][64 k] chunks 8 KB apart: k-step ks at chunk ks / 4, 32 bytes a k-step inside its rows
template <int K0, int... Is>
T90_DEVI void chain64_(float (&acc)[32], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma64r<(Is >> 2) * 8192 + (Is & 3) * 32, (K0 == 0 && Is == 0) ? 0 : 1>(acc, f[K0 + Is], lo, hi), ...);
}
template <int K0, int N> T90_DEVI void chain64(float (&acc)[32], const uint32_t (&f)[KS][4], uint64_t desc) {
  chain64_<K0>(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, N>{});
}

#if LF_EF2_HACC
T90_DEVI float2 h2f2(uint32_t u) { return __half22float2(*reinterpret_cast<const __half2*>(&u)); }

template <int OFF, int SD = 1>
T90_DEVI void mma64rH(uint32_t (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int K0, int... Is>
T90_DEVI void chain64H_(uint32_t (&acc)[16], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma64rH<(Is >> 2) * 8192 + (Is & 3) * 32, (K0 == 0 && Is == 0) ? 0 : 1>(acc, f[K0 + Is], lo, hi), ...);
}
template <int K0, int N> T90_DEVI void chain64H(uint32_t (&acc)[16], const uint32_t (&f)[KS][4], uint64_t desc) {
  chain64H_<K0>(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, N>{});
}

template <int OFF, int SD = 1>
T90_DEVI void mma128fH(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]), "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int... I>
T90_DEVI void chain128fH(uint32_t (&acc)[32], const uint32_t (&f)[KS][4], uint64_t d, std::integer_sequence<int, I...>) {
  (mma128fH<(I >> 2) * 16384 + (I & 3) * 32, I ? 1 : 0>(acc, f[I], (uint32_t)d, (uint32_t)(d >> 32)), ...);
}

template <int OFF, int SD = 1>
T90_DEVI void mma256rH_sd(uint32_t (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]), "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31]), "=r"(d[32]), "=r"(d[33]), "=r"(d[34]), "=r"(d[35]), "=r"(d[36]), "=r"(d[37]), "=r"(d[38]), "=r"(d[39]), "=r"(d[40]), "=r"(d[41]), "=r"(d[42]), "=r"(d[43]), "=r"(d[44]), "=r"(d[45]), "=r"(d[46]), "=r"(d[47]), "=r"(d[48]), "=r"(d[49]), "=r"(d[50]), "=r"(d[51]), "=r"(d[52]), "=r"(d[53]), "=r"(d[54]), "=r"(d[55]), "=r"(d[56]), "=r"(d[57]), "=r"(d[58]), "=r"(d[59]), "=r"(d[60]), "=r"(d[61]), "=r"(d[62]), "=r"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]), "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]), "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]), "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]), "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]), "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
#endif

T90_DEVI uint32_t swz128(uint32_t row, uint32_t col_byte) { return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u)); }
T90_DEVI uint32_t swz64(uint32_t row, uint32_t col_byte) { return row * 64u + (col_byte ^ (((row >> 1) & 3u) << 4)); }
T90_DEVI float quad_sum(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); return v; }

T90_DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
T90_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
T90_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
// this warp's 16 rows of the bf16 tile as the m64k256 A fragment (k = 16 ks + 2 q (+1) (+8); [0] row A, [1] row B, [2] A + 8 k, [3] B + 8 k),
// then the LayerNorm in registers (fp32 statistics, two passes, centred variance), the output rounded once to f16 in place
T90_DEVI void ln_regs(uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps);
T90_DEVI void ln_frag(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* sG, const float* sB, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  ln_regs(fa, sG, sB, lane, eps);
}
#if LF_TRI16_BF16
T90_DEVI void ln_regs_bf_smem(uint32_t (&fa)[KS][4], uint32_t sGB_u, int lane, float eps) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f, sa2 = 0.f, sb2 = 0.f;
#pragma unroll
  for (int c = 0; c < KS / 4; ++c) {
    uint32_t a1 = 0u, a2 = 0u, b1 = 0u, b2 = 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t* u = fa[4 * c + e];
      a1 = t90_addbf2(a1, u[0]); a2 = t90_fmabf2(u[0], u[0], a2);
      a1 = t90_addbf2(a1, u[2]); a2 = t90_fmabf2(u[2], u[2], a2);
      b1 = t90_addbf2(b1, u[1]); b2 = t90_fmabf2(u[1], u[1], b2);
      b1 = t90_addbf2(b1, u[3]); b2 = t90_fmabf2(u[3], u[3], b2);
    }
    sa  += bflo(a1) + bfhi(a1); sb  += bflo(b1) + bfhi(b1);
    sa2 += bflo(a2) + bfhi(a2); sb2 += bflo(b2) + bfhi(b2);
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  const float rA = rsqrtf_(fmaxf(0.f, quad_sum(sa2) * (1.f / CZ) - mA * mA) + eps);
  const float rB = rsqrtf_(fmaxf(0.f, quad_sum(sb2) * (1.f / CZ) - mB * mB) + eps);
  const uint32_t rA2 = pack_bf16(rA, rA), nA2 = pack_bf16(-mA * rA, -mA * rA);
  const uint32_t rB2 = pack_bf16(rB, rB), nB2 = pack_bf16(-mB * rB, -mB * rB);
  const uint32_t offq = (uint32_t)(q * 8);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const uint32_t off = (uint32_t)(ks * 64) + offq;
    const uint2 p0 = t90_lds_u2(sGB_u + off);
    const uint2 p1 = t90_lds_u2(sGB_u + off + 32u);
    fa[ks][0] = t90_fmabf2(t90_fmabf2(fa[ks][0], rA2, nA2), p0.x, p0.y);
    fa[ks][1] = t90_fmabf2(t90_fmabf2(fa[ks][1], rB2, nB2), p0.x, p0.y);
    fa[ks][2] = t90_fmabf2(t90_fmabf2(fa[ks][2], rA2, nA2), p1.x, p1.y);
    fa[ks][3] = t90_fmabf2(t90_fmabf2(fa[ks][3], rB2, nB2), p1.x, p1.y);
  }
}
T90_DEVI void ln_frag_bf_smem(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, uint32_t sGB_u, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  ln_regs_bf_smem(fa, sGB_u, lane, eps);
}
#endif
// the LayerNorm of a bf16 A fragment already in registers (pair90.cuh's output kernel takes its fragments by ldmatrix.trans)
T90_DEVI void ln_regs(uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}
// the LayerNorm of a bf16 A fragment in registers, out as e4m3 at x16 in the m64k32 fragment's registers: a register is four k of
// one row, and this thread's eight values of a 32-k step - k = 2 q, 2 q + 1 and those + 8, + 16, + 24 - go to it in that order. So
// the hardware's k position 16 h + 4 t + j holds channel 16 h + 8 (j >> 1) + 2 t + (j & 1) of the step: W8's k axis is packed in
// the same order (pack8K), and a dot product does not care
T90_DEVI void ln_regs8(uint32_t (&fe)[KS / 2][4], const uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps, float actScale = 16.f) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = actScale * rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = actScale * rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
  auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    const uint32_t a = e2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, actScale * c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, actScale * c0.y)) |
                       (e2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, actScale * c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, actScale * c1.y)) << 16);
    const uint32_t b = e2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, actScale * c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, actScale * c0.y)) |
                       (e2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, actScale * c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, actScale * c1.y)) << 16);
    fe[ks >> 1][(ks & 1) * 2] = a; fe[ks >> 1][(ks & 1) * 2 + 1] = b;
  }
}
// LayerNorm of 256 e4m3 channels loaded by 8x ldsm_x4_t from [64 ch][64 tok] SWIZZLE_64B (or edge SWIZZLE_NONE).
// Input fe[k][mat] holds ch = 32*k + 8*mat + 2*q + {0,1}, bytes (0,2)=tok 2*g, bytes (1,3)=tok 2*g+1.
// Converted in-place to wgmma m64n*k32 e4m3 fragment order: tok g (slots 0,2) and tok g+8 (slots 1,3).
T90_DEVI void ln_regs8_p8(uint32_t (&fe)[KS / 2][4], const float* sG, const float* sB, int lane, float epsX, float actScale = 16.f) {
  const int g = lane >> 2, q = lane & 3;
  auto e4f2 = [](uint32_t u16) -> float2 {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
  };
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int k = 0; k < KS / 2; ++k) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint32_t u = fe[k][m];
      const float2 a = e4f2(__byte_perm(u, 0u, 0x0020u));
      const float2 b = e4f2(__byte_perm(u, 0u, 0x0031u));
      sa += a.x + a.y; sb += b.x + b.y;
    }
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int k = 0; k < KS / 2; ++k) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint32_t u = fe[k][m];
      const float2 a = e4f2(__byte_perm(u, 0u, 0x0020u));
      const float2 b = e4f2(__byte_perm(u, 0u, 0x0031u));
      float d;
      d = a.x - mA; va = fmaf(d, d, va); d = a.y - mA; va = fmaf(d, d, va);
      d = b.x - mB; vb = fmaf(d, d, vb); d = b.y - mB; vb = fmaf(d, d, vb);
    }
  }
  const float rA = actScale * rsqrtf_(quad_sum(va) * (1.f / CZ) + epsX);
  const float rB = actScale * rsqrtf_(quad_sum(vb) * (1.f / CZ) + epsX);
  auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
  const int srcA = ((g >> 1) << 2) | q;
  const int srcB = srcA + 16;
#pragma unroll
  for (int k = 0; k < KS / 2; ++k) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k0 = 32 * k + 16 * h + 2 * q;
      const float2 g0 = lds64f(smem_u32(sG) + 4u * k0),       c0 = lds64f(smem_u32(sB) + 4u * k0);
      const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
      const uint32_t u0 = fe[k][2 * h], u1 = fe[k][2 * h + 1];
      const float2 a0 = e4f2(__byte_perm(u0, 0u, 0x0020u)), a1 = e4f2(__byte_perm(u1, 0u, 0x0020u));
      const float2 b0 = e4f2(__byte_perm(u0, 0u, 0x0031u)), b1 = e4f2(__byte_perm(u1, 0u, 0x0031u));
      const uint32_t ev = e2(fmaf((a0.x - mA) * rA, g0.x, actScale * c0.x), fmaf((a0.y - mA) * rA, g0.y, actScale * c0.y)) |
                         (e2(fmaf((a1.x - mA) * rA, g1.x, actScale * c1.x), fmaf((a1.y - mA) * rA, g1.y, actScale * c1.y)) << 16);
      const uint32_t od = e2(fmaf((b0.x - mB) * rB, g0.x, actScale * c0.x), fmaf((b0.y - mB) * rB, g0.y, actScale * c0.y)) |
                         (e2(fmaf((b1.x - mB) * rB, g1.x, actScale * c1.x), fmaf((b1.y - mB) * rB, g1.y, actScale * c1.y)) << 16);
      const uint32_t sAe = __shfl_sync(0xffffffffu, ev, srcA), sAo = __shfl_sync(0xffffffffu, od, srcA);
      const uint32_t sBe = __shfl_sync(0xffffffffu, ev, srcB), sBo = __shfl_sync(0xffffffffu, od, srcB);
      fe[k][2 * h]     = (g & 1) ? sAo : sAe;
      fe[k][2 * h + 1] = (g & 1) ? sBo : sBe;
    }
  }
}
T90_DEVI uint32_t cvt_e4m3x2_f32_i(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(a), "f"(b));
  return (uint32_t)r;
}
// Single-pass E[x^2]-m^2 LayerNorm + direct PTX cvt.rn.satfinite.e4m3x2.f32 (eliminates second pass over 64 regs + f16 intermediate).
template <int M> T90_DEVI void ln_regs8_fast(uint32_t (&fe)[KS / 2][4], const uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps, float actScale = 16.f) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f, sa2 = 0.f, sb2 = 0.f;
  if constexpr (M == 2) {
#pragma unroll
  for (int c = 0; c < KS / 4; ++c) {
    uint32_t a1 = 0u, a2 = 0u, b1 = 0u, b2 = 0u; const uint32_t one = 0x3f803f80u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t* u = fa[4 * c + e];
      a1 = fmabf2(u[0], one, a1); a2 = fmabf2(u[0], u[0], a2); a1 = fmabf2(u[2], one, a1); a2 = fmabf2(u[2], u[2], a2);
      b1 = fmabf2(u[1], one, b1); b2 = fmabf2(u[1], u[1], b2); b1 = fmabf2(u[3], one, b1); b2 = fmabf2(u[3], u[3], b2);
    }
    sa += bflo(a1) + bfhi(a1); sa2 += bflo(a2) + bfhi(a2); sb += bflo(b1) + bfhi(b1); sb2 += bflo(b2) + bfhi(b2);
  }
  } else {
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
    const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
    sa += (a0 + a1) + (a2 + a3);
    sa2 = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, sa2))));
    sb += (b0 + b1) + (b2 + b3);
    sb2 = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, sb2))));
  }
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  const float rA = actScale * rsqrtf_(fmaxf(0.f, quad_sum(sa2) * (1.f / CZ) - mA * mA) + eps);
  const float rB = actScale * rsqrtf_(fmaxf(0.f, quad_sum(sb2) * (1.f / CZ) - mB * mB) + eps);
  const uint32_t rA2 = bf2(rA, rA), nA2 = bf2(-mA * rA, -mA * rA), rB2 = bf2(rB, rB), nB2 = bf2(-mB * rB, -mB * rB);   // (M == 2's alone)
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    uint32_t a, b;
    if constexpr (M == 2) {
    (void)sB;
    const float2 p0 = lds64f(smem_u32(sG) + 8u * k0), p1 = lds64f(smem_u32(sG) + 8u * (k0 + 8));
    auto nb = [](uint32_t x, uint32_t r, uint32_t n, float2 gb) {
      const uint32_t y = fmabf2(fmabf2(x, r, n), __float_as_uint(gb.x), __float_as_uint(gb.y));
      return cvt_e4m3x2_f32_i(bflo(y), bfhi(y));
    };
    a = nb(fa[ks][0], rA2, nA2, p0) | (nb(fa[ks][2], rA2, nA2, p1) << 16);
    b = nb(fa[ks][1], rB2, nB2, p0) | (nb(fa[ks][3], rB2, nB2, p1) << 16);
    } else {
#if LF_EF2_LN_EXACT
    (void)sB;
    const float4 p0 = lds128f(smem_u32(sG) + 8u * k0);
    const float4 p1 = lds128f(smem_u32(sG) + 8u * (k0 + 8));
    a = cvt_e4m3x2_f32_i(fmaf((bflo(fa[ks][0]) - mA) * rA, p0.x, p0.z), fmaf((bfhi(fa[ks][0]) - mA) * rA, p0.y, p0.w)) |
                       (cvt_e4m3x2_f32_i(fmaf((bflo(fa[ks][2]) - mA) * rA, p1.x, p1.z), fmaf((bfhi(fa[ks][2]) - mA) * rA, p1.y, p1.w)) << 16);
    b = cvt_e4m3x2_f32_i(fmaf((bflo(fa[ks][1]) - mB) * rB, p0.x, p0.z), fmaf((bfhi(fa[ks][1]) - mB) * rB, p0.y, p0.w)) |
                       (cvt_e4m3x2_f32_i(fmaf((bflo(fa[ks][3]) - mB) * rB, p1.x, p1.z), fmaf((bfhi(fa[ks][3]) - mB) * rB, p1.y, p1.w)) << 16);
#else
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    a = cvt_e4m3x2_f32_i(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, actScale * c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, actScale * c0.y)) |
                       (cvt_e4m3x2_f32_i(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, actScale * c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, actScale * c1.y)) << 16);
    b = cvt_e4m3x2_f32_i(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, actScale * c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, actScale * c0.y)) |
                       (cvt_e4m3x2_f32_i(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, actScale * c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, actScale * c1.y)) << 16);
#endif
    }
    fe[ks >> 1][(ks & 1) * 2] = a; fe[ks >> 1][(ks & 1) * 2 + 1] = b;
  }
}
template <int M> T90_DEVI void ln_regs8_p8_fast(uint32_t (&fe)[KS / 2][4], const float* sG, const float* sB, int lane, float epsX, float actScale = 16.f) {
  const int g = lane >> 2, q = lane & 3;
  auto e4f2 = [](uint32_t u16) -> float2 {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)u16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
  };
  float sa = 0.f, sb = 0.f, sa2 = 0.f, sb2 = 0.f;
  if constexpr (M == 2) {
  auto dec = [](uint32_t u, uint32_t sel) { uint32_t x; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(x) : "h"((uint16_t)__byte_perm(u, 0u, sel))); return x; };
#pragma unroll
  for (int c = 0; c < KS / 4; ++c) {                       // (squares of x / 8: 448 squared is above fp16)
    uint32_t a1 = 0u, a2 = 0u, b1 = 0u, b2 = 0u; const uint32_t one = 0x3c003c00u, e8 = 0x30003000u;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t u = fe[2 * c + (e >> 2)][e & 3], x = dec(u, 0x0020u), y = dec(u, 0x0031u);
      const uint32_t xs = fmahf2(x, e8, 0u), ys = fmahf2(y, e8, 0u);
      a1 = fmahf2(x, one, a1); a2 = fmahf2(xs, xs, a2); b1 = fmahf2(y, one, b1); b2 = fmahf2(ys, ys, b2);
    }
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&a1)), p2 = __half22float2(*reinterpret_cast<const __half2*>(&a2));
    const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&b1)), q2 = __half22float2(*reinterpret_cast<const __half2*>(&b2));
    sa += p1.x + p1.y; sa2 = fmaf(64.f, p2.x + p2.y, sa2); sb += q1.x + q1.y; sb2 = fmaf(64.f, q2.x + q2.y, sb2);
  }
  } else {
#pragma unroll
  for (int k = 0; k < KS / 2; ++k) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const uint32_t u = fe[k][m];
      const float2 a = e4f2(__byte_perm(u, 0u, 0x0020u));
      const float2 b = e4f2(__byte_perm(u, 0u, 0x0031u));
      sa += a.x + a.y; sa2 = fmaf(a.x, a.x, fmaf(a.y, a.y, sa2));
      sb += b.x + b.y; sb2 = fmaf(b.x, b.x, fmaf(b.y, b.y, sb2));
    }
  }
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  const float rA = actScale * rsqrtf_(fmaxf(0.f, quad_sum(sa2) * (1.f / CZ) - mA * mA) + epsX);
  const float rB = actScale * rsqrtf_(fmaxf(0.f, quad_sum(sb2) * (1.f / CZ) - mB * mB) + epsX);
  // (M == 2's alone)
  const float cA = fminf(rA, 6e4f), cB = fminf(rB, 6e4f);
  const float oA = fminf(fmaxf(-mA * cA, -6e4f), 6e4f), oB = fminf(fmaxf(-mB * cB, -6e4f), 6e4f);
  const uint32_t rA2 = hf2(cA, cA), nA2 = hf2(oA, oA), rB2 = hf2(cB, cB), nB2 = hf2(oB, oB);
#if LF_EF2_LN_EXACT
  (void)sB;
  const int dst3 = ((g >> 1) << 2) | ((g & 1) << 4) | q;
  const bool loHalf = lane < 16;
#else
  const int srcA = ((g >> 1) << 2) | q, srcB = srcA + 16;
#endif
#pragma unroll
  for (int k = 0; k < KS / 2; ++k) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k0 = 32 * k + 16 * h + 2 * q;
#if !LF_EF2_LN_EXACT
      const float2 g0 = lds64f(smem_u32(sG) + 4u * k0),       c0 = lds64f(smem_u32(sB) + 4u * k0);
      const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
#endif
      const uint32_t u0 = fe[k][2 * h], u1 = fe[k][2 * h + 1];
      const float2 a0 = e4f2(__byte_perm(u0, 0u, 0x0020u)), a1 = e4f2(__byte_perm(u1, 0u, 0x0020u));
      const float2 b0 = e4f2(__byte_perm(u0, 0u, 0x0031u)), b1 = e4f2(__byte_perm(u1, 0u, 0x0031u));
#if LF_EF2_LN_EXACT
      uint32_t ev, od;
      if constexpr (M == 2) {
      const float2 p0 = lds64f(smem_u32(sG) + 8u * k0), p1 = lds64f(smem_u32(sG) + 8u * (k0 + 8));
      auto nh = [&](uint32_t u, uint32_t sel, uint32_t r, uint32_t n, float2 gb) {
        uint32_t x; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(x) : "h"((uint16_t)__byte_perm(u, 0u, sel)));
        uint16_t e; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(fmahf2(fmahf2(x, r, n), __float_as_uint(gb.x), __float_as_uint(gb.y))));
        return (uint32_t)e;
      };
      ev = nh(u0, 0x0020u, rA2, nA2, p0) | (nh(u1, 0x0020u, rA2, nA2, p1) << 16);
      od = nh(u0, 0x0031u, rB2, nB2, p0) | (nh(u1, 0x0031u, rB2, nB2, p1) << 16);
      } else {
      const float4 p0 = lds128f(smem_u32(sG) + 8u * k0);
      const float4 p1 = lds128f(smem_u32(sG) + 8u * (k0 + 8));
      ev = cvt_e4m3x2_f32_i(fmaf((a0.x - mA) * rA, p0.x, p0.z), fmaf((a0.y - mA) * rA, p0.y, p0.w)) |
                         (cvt_e4m3x2_f32_i(fmaf((a1.x - mA) * rA, p1.x, p1.z), fmaf((a1.y - mA) * rA, p1.y, p1.w)) << 16);
      od = cvt_e4m3x2_f32_i(fmaf((b0.x - mB) * rB, p0.x, p0.z), fmaf((b0.y - mB) * rB, p0.y, p0.w)) |
                         (cvt_e4m3x2_f32_i(fmaf((b1.x - mB) * rB, p1.x, p1.z), fmaf((b1.y - mB) * rB, p1.y, p1.w)) << 16);
      }
      const uint32_t peer = __shfl_xor_sync(0xffffffffu, loHalf ? od : ev, 16);
      fe[k][2 * h]     = __shfl_sync(0xffffffffu, loHalf ? ev : peer, dst3);
      fe[k][2 * h + 1] = __shfl_sync(0xffffffffu, loHalf ? peer : od, dst3);
#else
      const uint32_t ev = cvt_e4m3x2_f32_i(fmaf((a0.x - mA) * rA, g0.x, actScale * c0.x), fmaf((a0.y - mA) * rA, g0.y, actScale * c0.y)) |
                         (cvt_e4m3x2_f32_i(fmaf((a1.x - mA) * rA, g1.x, actScale * c1.x), fmaf((a1.y - mA) * rA, g1.y, actScale * c1.y)) << 16);
      const uint32_t od = cvt_e4m3x2_f32_i(fmaf((b0.x - mB) * rB, g0.x, actScale * c0.x), fmaf((b0.y - mB) * rB, g0.y, actScale * c0.y)) |
                         (cvt_e4m3x2_f32_i(fmaf((b1.x - mB) * rB, g1.x, actScale * c1.x), fmaf((b1.y - mB) * rB, g1.y, actScale * c1.y)) << 16);
      const uint32_t sAe = __shfl_sync(0xffffffffu, ev, srcA), sAo = __shfl_sync(0xffffffffu, od, srcA);
      const uint32_t sBe = __shfl_sync(0xffffffffu, ev, srcB), sBo = __shfl_sync(0xffffffffu, od, srcB);
      fe[k][2 * h]     = (g & 1) ? sAo : sAe;
      fe[k][2 * h + 1] = (g & 1) ? sBo : sBe;
#endif
    }
  }
}
// the same LayerNorm for an f32 tile: statistics and normalisation read the f32 values from shared memory (chunk ks / 2, byte column
// ((ks & 1) 16 + 2 q (+8)) 4), only the output rounded to f16 into the fragment
T90_DEVI void ln_rows32(uint32_t (&fa)[KS][4], uint32_t sA, int rowA, int rowB, const float* sG, const float* sB, int lane, float eps) {
  const int q = lane & 3;
  auto addr = [&](int row, int ks, int hi8) -> uint32_t {
    return sA + (uint32_t)(ks >> 1) * (uint32_t)CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 1) * 16 + 2 * q + 8 * hi8) * 4));
  };
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    sa += (a0.x + a0.y) + (a1.x + a1.y); sb += (b0.x + b0.y) + (b1.x + b1.y);
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    float d;
    d = a0.x - mA; va = fmaf(d, d, va); d = a0.y - mA; va = fmaf(d, d, va); d = a1.x - mA; va = fmaf(d, d, va); d = a1.y - mA; va = fmaf(d, d, va);
    d = b0.x - mB; vb = fmaf(d, d, vb); d = b0.y - mB; vb = fmaf(d, d, vb); d = b1.x - mB; vb = fmaf(d, d, vb); d = b1.y - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    fa[ks][0] = pack_h2(fmaf((a0.x - mA) * rA, g0.x, c0.x), fmaf((a0.y - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((b0.x - mB) * rB, g0.x, c0.x), fmaf((b0.y - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((a1.x - mA) * rA, g1.x, c1.x), fmaf((a1.y - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((b1.x - mB) * rB, g1.x, c1.x), fmaf((b1.y - mB) * rB, g1.y, c1.y));
  }
}
#endif

// The right edge has 16 columns. Eight short rows share one 128-position tile.
// tm_t2 (unused without a gate) describes the 8x16 input, tm_edge its 4x16 stores per consumer.
struct InEdgeParams : Params {
  CUtensorMap tm_edge;
  uint8_t* abPtr;
  int body_tiles, pr, pld, edgePad, eh;
};

// GATE: the four t2 blocks too (else the gated output kernel computes the gate itself, pair90.cuh's triOutG90K)
template <bool HAS_MASK, bool ZF32, bool GATE, class P = Params, bool BF16 = false>
__global__ void __launch_bounds__(NTHR, 1) triIn90K(const __grid_constant__ P p)
#if LF_OWN(4)
{
  constexpr bool EDGE = std::is_same_v<P, InEdgeParams>;
#if LF_TRI90
  // At the narrow BF16 edge the 64 KiB input tile doubles as a third weight slot (H100A 3314c85).
  static_assert(!EDGE || !(HAS_MASK || ZF32 || GATE));
  constexpr int NSLOT = EDGE ? 3 : tri90::NSLOT;
  using TL = Tile<ZF32>;
  constexpr int SMEM_A = TL::BYTES, NKCA = TL::NKCA, CHUNK_CH = TL::CH;
  using RG = Ring<ZF32>;
  constexpr int SKCH = RG::SKCH, SPB = RG::SPB, SLOT_BYTES = RG::SLOT, SMEM_W = RG::BYTES;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sW = EDGE ? smem : smem + SMEM_A;
  uint8_t* sStage = smem + SMEM_A + SMEM_W;
  float* sG = reinterpret_cast<float*>(sStage + SMEM_STAGE);
  float* sBt = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sG) + SMEM_GB);
  uint64_t *aFull = bars, *aEmpty = bars + 1, *wFull = bars + 2, *wEmpty = bars + 2 + NSLOT, *go = bars + 2 + 2 * NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
#if LF_TRI16_BF16
  if constexpr (EDGE && BF16) {
    uint2* sGB = reinterpret_cast<uint2*>(sG);
    if (tid < CZ / 2) sGB[tid] = make_uint2(pack_bf16(p.gamma[2 * tid], p.gamma[2 * tid + 1]), pack_bf16(p.beta[2 * tid], p.beta[2 * tid + 1]));
  } else {
    for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sBt[i] = p.beta[i]; }
  }
#else
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sBt[i] = p.beta[i]; }
#endif
  if (tid == 0) {
    mbar_init(aFull, 1); mbar_init(aEmpty, 4 * NCWG);
    for (int s = 0; s < NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    mbar_init(go, 1);
    fence_barrier_init();
    prefetch_map(&p.tm_z); prefetch_map(&p.tm_w); prefetch_map(&p.tm_ab); prefetch_map(&p.tm_t2);
  }
  __syncthreads();

  if (wg == 0) {                          // ---- the producer: the pair tile, then the weight ring (the same 40 slot loads every tile, L2-resident)
    setmaxnreg_dec<PROD_REGS>();
#if LF_TRIIN16_L2H
    const uint64_t polF = t90_evict_first(), polL = t90_evict_last05();
#endif
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(EDGE ? wEmpty : aEmpty, (it - 1) & 1);
        TileAt at;
        if constexpr (EDGE) at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh); else at = tileAt(tile, 0, p.tiles_j);
        const bool tail = EDGE && at.edge;
        const int i0 = at.i0, j0 = at.j0;
        auto* ready = EDGE ? wFull : aFull;
        mbar_expect(ready, SMEM_A);
#pragma unroll
        for (int kc = 0; kc < NKCA; ++kc) {
#if LF_TRIIN16_L2H
          if constexpr (EDGE) t90_tma3_h(sA + kc * CHUNK_BYTES, tail ? &p.tm_t2 : &p.tm_z, ready, kc * CHUNK_CH, j0, i0, polF);
          else tma_load_3d(sA + kc * CHUNK_BYTES, tail ? &p.tm_t2 : &p.tm_z, ready, kc * CHUNK_CH, j0, i0);
#else
          tma_load_3d(sA + kc * CHUNK_BYTES, tail ? &p.tm_t2 : &p.tm_z, ready, kc * CHUNK_CH, j0, i0);
#endif
        }
        if constexpr (EDGE) {
          for (unsigned b = 0; b < 8; ++b) {
            const unsigned j = 9 * it + b + 1, slot = j % 3, round = j / 3;
            if (round) mbar_wait(wEmpty + slot, (round - 1) & 1);
            mbar_expect(wFull + slot, 65536);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
#if LF_TRIIN16_L2H
              t90_tma3_h(sW + slot * 65536 + kk * 16384, &p.tm_w, wFull + slot, 64 * kk, 128 * b, 0, polL);
#else
              tma_load_3d(sW + slot * 65536 + kk * 16384, &p.tm_w, wFull + slot, 64 * kk, 128 * b, 0);
#endif
          }
        }
      }
    } else if (!EDGE && warp == 1 && lane == 0) {
      constexpr int NB = GATE ? NBLK : NAB;
      const uint32_t perTile = NB * SPB, total = (uint32_t)nIter * perTile;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % NSLOT; const uint32_t u = w / NSLOT;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        mbar_expect(wFull + s, SLOT_BYTES);
        const int hb = w % perTile, b = hb / SPB, h = hb % SPB;
#pragma unroll
        for (int kk = 0; kk < SKCH; ++kk) tma_load_3d(sW + s * SLOT_BYTES + kk * 8192, &p.tm_w, wFull + s, (h * SKCH + kk) * 64, 64 * b, 0);
      }
    }
    __syncwarp();
    return;
  }

  // ---- the consumers: warpgroup cw takes the tile's pair row i0 + cw, tokens j0 .. j0 + 63
  setmaxnreg_inc<CONS_REGS>();
  const int cw = wg - 1, wiw = warp & 3;
  const uint32_t sA_u = smem_u32(sA), sW_u = smem_u32(sW), stage_u = smem_u32(sStage) + (uint32_t)(cw * STAGE_WG);
  const int rho0 = 64 * cw + 16 * wiw, rowA = rho0 + (lane >> 2), rowB = rowA + 8;
  // the a/b staging buffer is [32 channels][64 tokens] bf16 (128-byte rows, swizzled): the accumulators' (token, channel) pairs go in
  // transposed by stmatrix.trans - this lane addresses row r8 of 8x8 matrix mi, i.e. channel 8 (mi / 2) + r8 (+16 for the second
  // store), tokens of granule 2 wiw + mi % 2
  const int idx = lane >> 3, rr = lane & 7, chRow = 8 * (idx >> 1) + rr, tokGran = 2 * wiw + (idx & 1);
  const uint32_t sts0 = swz128((uint32_t)chRow, (uint32_t)tokGran * 16), sts1 = swz128((uint32_t)chRow + 16, (uint32_t)tokGran * 16);
  // t2 staging, plain stmatrix ([64 tok][64 ch] f16 rows of 128 B): matrix idx = (row half idx & 1, column granule pair idx >> 1)
  const int tRow = 16 * wiw + 8 * (idx & 1) + rr;
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
#if LF_TRIIN16_L2H
  const uint64_t polF_c = t90_evict_first();
#endif
  uint32_t w = 0, stIdx = 0;
  if (!EDGE && cw == 1 && nIter > 0) mbar_wait(go, 0);   // warpgroup 1 starts a block behind: the two warpgroups' MMA bursts and epilogues interleave
  const bool idle = EDGE && cw && p.half0 && nIter && (int)blockIdx.x + (nIter - 1) * (int)gridDim.x >= p.half0;      // (a last tile that is warpgroup 0's alone)
  const int mine = nIter - (idle ? 1 : 0);
  for (int t = 0; t < mine; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    TileAt at;
    int width = BJ, below = 1;
    const CUtensorMap* dst = &p.tm_ab;
    if constexpr (EDGE) {
      at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
      if (at.edge) { dst = &p.tm_edge; width = 128 / p.eh; below = p.eh / 2; }
    } else at = tileAt(tile, 0, p.tiles_j);
    const bool tail = EDGE && at.edge;
    const int i0 = at.i0, j0 = at.j0;
    const int iA = i0 + rowA / width, jA = j0 + rowA % width, iB = i0 + rowB / width, jB = j0 + rowB % width;
    const bool vA = iA < p.nr && jA < p.nc, vB = iB < p.nr && jB < p.nc;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    if (HAS_MASK) {
      if (vA) mA = __ldg(p.mask + (p.mt ? (size_t)jA * p.nc + iA : (size_t)iA * p.nc + jA));
      if (vB) mB = __ldg(p.mask + (p.mt ? (size_t)jB * p.nc + iB : (size_t)iB * p.nc + jB));
    }
    const int iw = i0 + below * cw, jw = j0;
    // Edge map folds each 64-token row into four consecutive 16-token rows (or two of 32).
    const uint32_t store0 = tail ? chRow * 128 + tokGran * 16 : sts0;
    const uint32_t store1 = tail ? store0 + 2048 : sts1;
    mbar_wait(EDGE ? wFull : aFull, t & 1);
    if constexpr (EDGE) ++w;
    uint32_t fa[KS][4];
    if constexpr (ZF32) { ln_rows32(fa, sA_u, rowA, rowB, sG, sBt, lane, p.eps); }
#if LF_TRI16_BF16
    else if constexpr (EDGE && BF16) { ln_frag_bf_smem(fa, sA_u, rho0, smem_u32(sG), lane, p.eps); }
#endif
    else { ln_frag(fa, sA_u, rho0, sG, sBt, lane, p.eps); }
    fence_proxy_async();                  // the generic-proxy reads above before the producer's TMA refill of the tile
    __syncwarp();
    if (lane == 0) mbar_arrive(EDGE ? wEmpty : aEmpty);
    constexpr int NB = GATE ? NBLK : NAB;
    // a block's MMAs: its slots waited for in turn, the K chain committed a slot at a time
    auto issue = [&](float (&acc)[32], uint32_t wi) {
      const int s0 = wi % NSLOT; mbar_wait(wFull + s0, (wi / NSLOT) & 1);
      wgmma_fence();
      if constexpr (SPB == 1) {
        chain64<0, 16>(acc, fa, smem_desc(sW_u + s0 * SLOT_BYTES));
        wgmma_commit();
      } else {
        chain64<0, 8>(acc, fa, smem_desc(sW_u + s0 * SLOT_BYTES));
        wgmma_commit();
        const int s1 = (wi + 1) % NSLOT; mbar_wait(wFull + s1, ((wi + 1) / NSLOT) & 1);
        wgmma_fence();
        chain64<8, 8>(acc, fa, smem_desc(sW_u + s1 * SLOT_BYTES));
        wgmma_commit();
      }
    };
    auto release = [&](uint32_t wi) {
#pragma unroll
      for (int j = 0; j < SPB; ++j) { __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + (wi + j) % NSLOT); }
    };
    auto epilogue = [&](float (&acc)[32], int b) {
      fence_regs(acc);
      // warpgroup 1 starts once warpgroup 0 has retired two blocks (one with one block in flight); measured at 1,410 MHz, 2,000 tokens:
      // after one block 1,038 ms, two 1,023, three 1,029
      if (!EDGE && cw == 0 && t == 0 && b == (RG::TWO ? 1 : 0) && elect) mbar_arrive(go);
      const int buf = EDGE ? ((b >> 1) & 1) : (b & 1);
      const uint32_t sbuf = stage_u + (uint32_t)(buf * 8192 + (EDGE ? (b & 1) * 4096 : 0));
      uint8_t* sbufp = sStage + cw * STAGE_WG + buf * 8192;
      if (b < NAB) {                      // plane channels 32 b .. 32 b + 31: columns 0-31 the gates, 32-63 the projections
        uint32_t pk[4][2];
#if LF_TRIIN90_INTERIOR_MASK
        if constexpr (!HAS_MASK) {
          if (vA && vB) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              pk[q][0] = pack_bf16(__fmul_rn(sigm(acc[4 * q + 0]), acc[4 * (q + 4) + 0]), __fmul_rn(sigm(acc[4 * q + 1]), acc[4 * (q + 4) + 1]));
              pk[q][1] = pack_bf16(__fmul_rn(sigm(acc[4 * q + 2]), acc[4 * (q + 4) + 2]), __fmul_rn(sigm(acc[4 * q + 3]), acc[4 * (q + 4) + 3]));
            }
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              float a0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 0]), acc[4 * (q + 4) + 0]), mA), a1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 1]), acc[4 * (q + 4) + 1]), mA);
              float b0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 2]), acc[4 * (q + 4) + 2]), mB), b1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 3]), acc[4 * (q + 4) + 3]), mB);
              pk[q][0] = pack_bf16(a0, a1); pk[q][1] = pack_bf16(b0, b1);
            }
          }
        } else {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float a0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 0]), acc[4 * (q + 4) + 0]), mA), a1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 1]), acc[4 * (q + 4) + 1]), mA);
            float b0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 2]), acc[4 * (q + 4) + 2]), mB), b1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 3]), acc[4 * (q + 4) + 3]), mB);
            // (a token past the chain: mA, mB are 0 there, and its LayerNormed zeros project to finite values)
            pk[q][0] = pack_bf16(a0, a1); pk[q][1] = pack_bf16(b0, b1);
          }
        }
#else
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float a0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 0]), acc[4 * (q + 4) + 0]), mA), a1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 1]), acc[4 * (q + 4) + 1]), mA);
          float b0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 2]), acc[4 * (q + 4) + 2]), mB), b1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 3]), acc[4 * (q + 4) + 3]), mB);
          // (a token past the chain: mA, mB are 0 there, and its LayerNormed zeros project to finite values)
          pk[q][0] = pack_bf16(a0, a1); pk[q][1] = pack_bf16(b0, b1);
        }
#endif
        stsm_x4_t(sbuf + store0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
        stsm_x4_t(sbuf + store1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
        if (EDGE && !(b & 1)) return;   // store both 32-channel halves together
        fence_proxy_async();
        if (elect) tma_wait_read0();      // the store two blocks back has read this buffer (waited a block ago: normally done)
        named_bar_sync(bar, 128);
        if (elect) {
#if LF_TRIIN16_L2H
          if constexpr (EDGE) t90_tma3s_h(dst, sbufp, jw, iw, 32 * (EDGE ? b - 1 : b), polF_c);
          else tma_store_3d(dst, sbufp, jw, iw, 32 * (EDGE ? b - 1 : b));
#else
          tma_store_3d(dst, sbufp, jw, iw, 32 * (EDGE ? b - 1 : b));
#endif
          tma_commit();
        }
      } else {                            // t2 channels 64 g .. 64 g + 63, raw (the output kernel takes their sigmoid)
        const int g = b - NAB;
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) { hA[c] = pack_h2(acc[4 * c + 0], acc[4 * c + 1]); hB[c] = pack_h2(acc[4 * c + 2], acc[4 * c + 3]); }
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {  // matrices: (rows 0-7, granule 2 c2), (rows 8-15, 2 c2), (rows 0-7, 2 c2 + 1), (rows 8-15, 2 c2 + 1)
          const uint32_t gran = (uint32_t)(2 * c2 + (idx >> 1));
          stsm_x4(sbuf + (uint32_t)tRow * 128 + ((gran ^ (uint32_t)(tRow & 7)) << 4), hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        if (elect) {
          tma_wait_read0();               // (two buffers: the store two blocks back must have read this one before it is written again)
        }
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_t2, sbufp, 64 * g, jw, iw); tma_commit(); }
      }
    };
#ifndef LF_TRI90_UNROLL_WGMMA
#define LF_TRI90_UNROLL_WGMMA 1
#endif
    if constexpr (EDGE) {
      auto project = [&](float (&acc)[64], uint32_t wi) {
        mbar_wait(wFull + wi % 3, (wi / 3) & 1);
        wgmma_fence();
#if LF_TRI16_BF16
        if constexpr (BF16) { chain128bf(acc, fa, smem_desc(sW_u + (wi % 3) * 65536), std::make_integer_sequence<int, 16>{}); }
        else                { chain128f(acc, fa, smem_desc(sW_u + (wi % 3) * 65536), std::make_integer_sequence<int, 16>{}); }
#else
        chain128f(acc, fa, smem_desc(sW_u + (wi % 3) * 65536), std::make_integer_sequence<int, 16>{});
#endif
        wgmma_commit();
      };
      auto retire = [&](float (&acc)[64], int b) {
        fence_regs(acc);
        release(w++);
        float lo[32], hi[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) { lo[i] = acc[i]; hi[i] = acc[32 + i]; }
        epilogue(lo, b);
        epilogue(hi, b + 1);
      };
      float ac[64], bc[64];
      project(ac, w);
#if LF_TRI90_UNROLL_WGMMA
#pragma unroll
#else
#pragma unroll 1
#endif
      for (int b = 0; b < NAB; b += 4) {
        project(bc, w + 1);
        wgmma_wait1(); retire(ac, b);
        if (b + 4 < NAB) { project(ac, w + 1); wgmma_wait1(); } else wgmma_wait0();
        retire(bc, b + 2);
      }
    } else if constexpr (RG::TWO) {              // two blocks in flight: block b + 1 issued before block b's epilogue
      float acc0[32], acc1[32];
      issue(acc0, w);
      auto step2 = [&](int b) {
        issue(acc1, w + 1);
        wgmma_wait1(); release(w); epilogue(acc0, b);
        if (b + 2 < NB) { issue(acc0, w + 2); wgmma_wait1(); } else wgmma_wait0();
        release(w + 1); epilogue(acc1, b + 1);
        w += 2;
      };
      if constexpr (LF_TRI90_UNROLL_WGMMA) {
#pragma unroll
        for (int b = 0; b < NB; b += 2) step2(b);
      } else {
#pragma unroll 1
        for (int b = 0; b < NB; b += 2) step2(b);
      }
    } else {
      float acc[32];
#pragma unroll 1
      for (int b = 0; b < NB; ++b, w += SPB) { issue(acc, w); wgmma_wait0(); release(w); epilogue(acc, b); }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  }
  if constexpr (EDGE) if (idle) {
#pragma unroll 1
    for (int b = 0; b < 9; ++b, ++w) { mbar_wait(wFull + w % 3, (w / 3) & 1); __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + w % 3); }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();          // built without sm_90a (build.sh compiles an H100 as sm_90a): never launched there
#endif
}
#else
;
#endif

// Wide m64n256k32 W8 input kernel (bf16 pair -> e4m3 planes, no t2): 4 weight blocks of [256 n][256 k] (64 KB, 2-slot ring),
// one accumulator in flight (zero C7514/C7517, zero register spills), 4 x 4 KB SWIZZLE_64B staging buffers per consumer warpgroup.
constexpr int smemW8() {
  return Tile<false>::BYTES + 2 * (256 * CZ) + NCWG * 4 * 4096 + SMEM_GB + SMEM_BAR;
}
static_assert(smemW8() <= 232448, "triIn90W8K shared memory over sm_90's 227 KB");

// CUT: only p.liveK planes are made. (A form of its own: a run-time count of weight blocks costs the kernel a quarter where all planes live)
template <bool HAS_MASK, class P = Params, bool SPLIT = false, int FAST_LN = 0, bool CUT = false>
__global__ void __launch_bounds__(NTHR, 1) triIn90W8K(const __grid_constant__ P p)
#if LF_OWN(4)
{
#if LF_TRI90
  constexpr bool EDGE = std::is_same_v<P, InEdgeParams>;
  constexpr int SMEM_A = Tile<false>::BYTES, NKCA = Tile<false>::NKCA, CHUNK_CH = Tile<false>::CH;
  constexpr int BN = 256, NB = (NAB * 64) / BN, WSLOT = 2, SLOT = BN * CZ, KCHUNK = BN * 128, STG_SLOTS = 4, STG_WG = STG_SLOTS * 4096;
  // (block b makes plane channels 128 b .. +127, a's below CZ and b's above: the live ones are a's first ka blocks and b's first ka;
  // a block's second 64 are dead when liveK ends inside it)
  const int ka = CUT ? (p.liveK + 127) / 128 : NB / 2, NBL = CUT ? 2 * ka : NB;
  auto blockOf = [&](int i) { return !CUT || i < ka ? i : NB / 2 + (i - ka); };
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sW = sA + SMEM_A;
  uint8_t* sStage = sW + WSLOT * SLOT;
  float* sG = reinterpret_cast<float*>(sStage + NCWG * STG_WG);
  float* sBt = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sG) + SMEM_GB);
  uint64_t *aFull = bars, *aEmpty = bars + 1, *wFull = bars + 2, *wEmpty = bars + 2 + WSLOT, *go = bars + 2 + 2 * WSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
#if LF_EF2_LN_EXACT
  if constexpr (FAST_LN != 0) {
    if (tid < CZ / 2) reinterpret_cast<float4*>(sG)[tid] = ln_gb<FAST_LN>(p.gamma[2 * tid], p.gamma[2 * tid + 1], p.lnScale * p.beta[2 * tid], p.lnScale * p.beta[2 * tid + 1]);
  } else {
    for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sBt[i] = p.beta[i]; }
  }
#else
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sBt[i] = p.beta[i]; }
#endif
  if (tid == 0) {
    mbar_init(aFull, 1); mbar_init(aEmpty, 4 * NCWG);
    for (int s = 0; s < WSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    mbar_init(go, 1);
    fence_barrier_init();
    prefetch_map(&p.tm_z); prefetch_map(&p.tm_w); prefetch_map(&p.tm_ab);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<PROD_REGS>();
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(aEmpty, (it - 1) & 1);
        TileAt at;
        if constexpr (EDGE) at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh); else at = tileAt(tile, p.half0, p.tiles_j);
        const bool tail = EDGE && at.edge;
        const int i0 = at.i0, j0 = at.j0;
        mbar_expect(aFull, SMEM_A);
#pragma unroll
        for (int kc = 0; kc < NKCA; ++kc) tma_load_3d(sA + kc * CHUNK_BYTES, tail ? &p.tm_t2 : &p.tm_z, aFull, kc * CHUNK_CH, j0, i0);
      }
    } else if (warp == 1 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NBL;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w & 1; const uint32_t u = w >> 1;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        mbar_expect(wFull + s, SLOT);
        const int b = CUT ? blockOf((int)(w % (uint32_t)NBL)) : (int)(w & (NB - 1));
        tma_load_3d(sW + s * SLOT,          &p.tm_w, wFull + s, 0,   BN * b, 0);
        tma_load_3d(sW + s * SLOT + KCHUNK, &p.tm_w, wFull + s, 128, BN * b, 0);
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<CONS_REGS>();
  const int cw = wg - 1, wiw = warp & 3;
  const uint32_t sA_u = smem_u32(sA), sW_u = smem_u32(sW), stage_u = smem_u32(sStage) + (uint32_t)(cw * STG_WG);
  const int rho0 = 64 * cw + 16 * wiw, rowA = rho0 + (lane >> 2), rowB = rowA + 8;
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  // 64B swizzle for 64-byte plane rows: 4 granules of 16 B, granule wiw XORed with (row >> 1) & 3
  const uint32_t stOff = (uint32_t)lane * 64u + (((uint32_t)wiw ^ (((uint32_t)lane >> 1) & 3u)) << 4);
  uint32_t w = 0, stIdx = 0;
  if (cw == 1 && nIter > 0) mbar_wait(go, 0);
  auto step = [&](int t, bool tail) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    int ew = BJ, below = 1;                  // a row's columns in the tile; warpgroup 1's rows below warpgroup 0's
    const CUtensorMap* dst = &p.tm_ab;
    TileAt at;
    if constexpr (EDGE) {
      at = tileAt(tile, p.half0, p.tiles_j, p.body_tiles, p.eh);
      if (tail) { dst = &p.tm_edge; ew = 128 / p.eh; below = p.eh / 2; }
    } else at = tileAt(tile, p.half0, p.tiles_j);
    const int i0 = at.i0, j0 = at.j0;
    const int iA = i0 + rowA / ew, jA = j0 + rowA % ew, iB = iA, jB = jA + 8;
    const bool vA = iA < p.nr && jA < p.nc, vB = iB < p.nr && jB < p.nc;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    if constexpr (HAS_MASK) {
      if (vA) mA = __ldg(p.mask + (p.mt ? (size_t)jA * p.nc + iA : (size_t)iA * p.nc + jA));
      if (vB) mB = __ldg(p.mask + (p.mt ? (size_t)jB * p.nc + iB : (size_t)iB * p.nc + jB));
    }
    const int iw = i0 + below * cw, jw = j0;
    mbar_wait(aFull, t & 1);
    uint32_t fe[KS / 2][4];
    {
      uint32_t fa[KS][4];
      const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm_x4(fa[ks], sA_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
      // Pair tile is now in registers; release sA so the next tile's TMA load overlaps LayerNorm (H100A 6356b41).
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(aEmpty);
      if constexpr (FAST_LN != 0) { ln_regs8_fast<FAST_LN>(fe, fa, sG, sBt, lane, p.eps, p.lnScale); }
      else { ln_regs8(fe, fa, sG, sBt, lane, p.eps, p.lnScale); }
    }
    const float invA = HAS_MASK ? p.inv : (p.inv * mA), invB = HAS_MASK ? p.inv : (p.inv * mB);

    // Two 128-column groups let the first half run its gate and store while the second half is still on the tensor cores (H100A 22c5c59).
    float blocks[SPLIT ? 2 : 1][SPLIT ? 64 : 128];
#pragma unroll 1
    for (int bi = 0; bi < NBL; ++bi, ++w) {
      const int b = blockOf(bi);
      const bool h1 = !CUT || ((128 * b + 64) & (CZ - 1)) < p.liveK;
      const int s0 = w & 1; mbar_wait(wFull + s0, (w >> 1) & 1);
#pragma unroll
      for (int h = 0; h < (SPLIT ? 2 : 1); ++h) {
        if (h == 1 && !h1) break;
        const auto desc = smem_desc(sW_u + s0 * SLOT + h * 16384);
        if constexpr (!SPLIT) { fence_regs(blocks[h]); }
        wgmma_fence();
        if constexpr (SPLIT) {
          chain128_8_(blocks[h], fe, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS / 2>{});
        } else {
          chain256_8(blocks[h], fe, desc);
        }
        wgmma_commit();
      }
#pragma unroll
      for (int h = 0; h < 2; ++h, ++stIdx) {
        if (h == 1 && !h1) break;
        if constexpr (SPLIT) {
          if (h == 0 && h1) { wgmma_wait1(); }
          else {
            wgmma_wait0();
            __syncwarp(); if (lane == 0) { mbar_arrive(wEmpty + s0); }
            if (cw == 0 && t == 0 && b == 0 && elect) { mbar_arrive(go); }
          }
        } else {
          if (h == 0) {
            wgmma_wait0();
            __syncwarp(); if (lane == 0) { mbar_arrive(wEmpty + s0); }
            if (cw == 0 && t == 0 && b == 0 && elect) { mbar_arrive(go); }
          }
        }
        auto& acc = blocks[SPLIT ? h : 0];
        if (SPLIT || h == 0) { fence_regs(acc); }
        const uint32_t offS = (uint32_t)((stIdx & 3u) * 4096u);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int sb = 2 * h + k, base = 32 * (SPLIT ? k : sb);
          uint32_t pk[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            // p.inv is a power of two (pack8K below). Fold it into the sigmoid's argument
            // and result so the projection needs no separate rescale. The unmasked path's
            // padding contributes a zero scale, and a general mask still applies last.
            const float hi = 0.5f * p.inv, ha = 0.5f * invA, hb = 0.5f * invB;
            const float gA0 = fmaf(tanhf_(acc[base + 4 * q + 0] * hi), ha, ha), gA1 = fmaf(tanhf_(acc[base + 4 * q + 1] * hi), ha, ha);
            const float gB0 = fmaf(tanhf_(acc[base + 4 * q + 2] * hi), hb, hb), gB1 = fmaf(tanhf_(acc[base + 4 * q + 3] * hi), hb, hb);
            const float pA0 = acc[base + 4 * (q + 4) + 0], pA1 = acc[base + 4 * (q + 4) + 1];
            const float pB0 = acc[base + 4 * (q + 4) + 2], pB1 = acc[base + 4 * (q + 4) + 3];
            float a0 = __fmul_rn(gA0, pA0), a1 = __fmul_rn(gA1, pA1);
            float b0 = __fmul_rn(gB0, pB0), b1 = __fmul_rn(gB1, pB1);
            if constexpr (HAS_MASK) { a0 = __fmul_rn(a0, mA); a1 = __fmul_rn(a1, mA); b0 = __fmul_rn(b0, mB); b1 = __fmul_rn(b1, mB); }
            pk[q] = pack_e4m3x4(a0, b0, a1, b1);
          }
          stsm_x4_t(stage_u + offS + (uint32_t)(k * 2048) + (tail ? (uint32_t)lane * 64u + 16u * wiw : stOff), pk[0], pk[1], pk[2], pk[3]);
        }
        fence_proxy_async();
        if (elect) { tma_wait_read2(); }
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(dst, sStage + cw * STG_WG + offS, jw, iw, 128 * b + 64 * h); tma_commit(); }
        if constexpr (EDGE) {
          if (tail && p.edgePad) {
            const int ch0 = 128 * b + 64 * h, t128 = (wiw << 5) | lane;
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              const int idx = t128 + u * 128, r = idx & 3, ch = ch0 + (idx >> 2), row = iw + r;
              if (row < p.nr) {
                *reinterpret_cast<uint4*>(p.abPtr + ((size_t)ch * (size_t)p.pr + (size_t)row) * (size_t)p.pld + (size_t)(jw + 16)) = z4;
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS / 2; ++ks) fence_regs(fe[ks]);
  };
  // Edge tiles come last: keep the two store layouts out of the hot loop.
  const bool idle = cw && p.half0 && nIter && (int)blockIdx.x + (nIter - 1) * (int)gridDim.x >= p.half0;      // (a last tile that is warpgroup 0's alone)
  const int mine = nIter - (idle ? 1 : 0);
  int full = mine;
  if constexpr (EDGE) {
    const int body = p.half0 && p.half0 < p.body_tiles ? 2 * p.body_tiles - p.half0 : p.body_tiles;
    full = min(mine, max(0, (body - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x));
  }
  for (int t = 0; t < full; ++t) step(t, false);
  if constexpr (EDGE) for (int t = full; t < mine; ++t) step(t, true);
  if (idle) {
#pragma unroll 1
    for (int b = 0; b < NBL; ++b, ++w) {
      mbar_wait(wFull + (w & 1), (w >> 1) & 1);
      __syncwarp();
      if (lane == 0) mbar_arrive(wEmpty + (w & 1));
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

#ifndef LF_TRI90_KERNELS_ONLY      // (trioutin16_tu.cu takes the kernels/device helpers alone)
// the weights packed for the kernel: [NBLK * 64 (n)][CZ (k)] f16, k contiguous. Block b < 16: rows 0-31 plane channels 32 b .. +31's gates,
// rows 32-63 their projections (plane channel ch < CZ is a's ch, else b's ch - CZ; Wpg's columns are the projection then the gate, a and b
// interleaved: column 2 c + {0 a, 1 b}). Block 16 + g: the gating linear's (Wg) output channels 64 g .. +63.
// (Wp, Wgate: the projection's and the gate's [CZ (k)][2 CZ] - two weights where it took their columns concatenated, the same
// values: the AlphaFold 3 family's build has no such concatenation)
__global__ void packK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wg, half* __restrict__ out)
#if LF_OWN(5)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)NBLK * 64 * CZ) return;
  const int k = (int)(e % CZ), n = (int)(e / CZ);
  half v;
  if (n < NAB * 64) {
    const int b = n / 64, r = n % 64, ch = 32 * b + (r & 31), ab = ch >= CZ, c = ch & (CZ - 1);
    v = (r < 32 ? Wgate : Wp)[(size_t)k * 2 * CZ + 2 * c + ab];
  } else {
    v = Wg[(size_t)k * CZ + (n - NAB * 64)];
  }
  out[e] = v;
}
#else
;
#endif

// the a/b blocks e4m3 at `scale`, each row's k in the order ln_regs8 lays a fragment's: position 16 h + 4 t + j of a 32-k step holds
// channel 16 h + 8 (j >> 1) + 2 t + (j & 1)
__global__ void pack8K(const half* __restrict__ packed, uint8_t* __restrict__ out, float scale, size_t n)
#if LF_OWN(0)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int pos = (int)(e % CZ), step = pos >> 5, w = pos & 31, hh = w >> 4, t = (w >> 2) & 3, j = w & 3;
  const int k = 32 * step + 16 * hh + 8 * (j >> 1) + 2 * t + (j & 1);
  const __nv_fp8_e4m3 v(__half2float(packed[e - pos + k]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
#else
;
#endif
__global__ void t90H2BfK(const half* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n)
#if LF_OWN(0)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e < n) dst[e] = __float2bfloat16(__half2float(src[e]));
}
#else
;
#endif
// the largest |w| of a weight, on the device (four bytes come back where the whole weight did, to a host loop over it: an e4m3
// packing a block of a cold fold's first pass)
__global__ void absMaxHK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out)
#if LF_OWN(0)
{
  float m = 0.f;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) m = fmaxf(m, fabsf(__half2float(w[e])));
  if (m > 0.f) atomicMax(out, __float_as_uint(m));       // (non-negative floats order as their bits)
}
#else
;
#endif
inline float absMaxH(const half* w, size_t n) {
  static LF_TLS unsigned* d = nullptr;
  if (!d) CK(keptMalloc(&d, 4));
  CK(cudaMemsetAsync(d, 0, 4, STREAM));
  absMaxHK<<<(unsigned)std::min<size_t>((n + 255) / 256, 1024), 256, 0, STREAM>>>(w, n, d);
  unsigned bits = 0;
  CK(cudaMemcpyAsync(&bits, d, 4, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  float f; memcpy(&f, &bits, 4);
  return f;
}
// ---------------------------------------------------------------- host
// The token grid the kernels tile, 2 rows x 64 tokens at a time: the pair as n rows of n with its planes as np rows of np - or, where n is a
// multiple of 8 (the planes then unpadded: np == n, n * n a multiple of 64), both as n * n / 64 rows of 64, the same memory viewed flat, so a
// tile never holds a row's padding (2,000 tokens: 31 tiles and a quarter a row - 2.3% of every tile's work on padding otherwise)
struct Grid { uint64_t nr, nc, pr, pc; };      // the pair's rows x columns, the planes'
inline Grid grid(int n, int np) {
  if (np == n && (n % 8) == 0) { const uint64_t r = (uint64_t)n * n / 64; return {r, 64, r, 64}; }
  return {(uint64_t)n, (uint64_t)n, (uint64_t)np, (uint64_t)np};
}
inline const float* ONES_MASK = nullptr;   // the trunk's all-ones pair mask (trunk.cuh foldingTrunk): a mask the kernel need not read
// map3 with the L2 promotion chosen (the pair tiles: 128 B, as each tile is read once)
inline CUtensorMap map3p(CUtensorMapDataType t, const void* p, std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                         std::array<uint32_t, 3> box, CUtensorMapSwizzle sw, CUtensorMapL2promotion l2) {
  CUtensorMap m;
  const cuuint32_t es[3] = {1, 1, 1};
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(p), dims.data(), strides.data(), box.data(), es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "cuTensorMapEncodeTiled failed (%d)\n", (int)r); lfExit(1); }
  return m;
}
// From 64 tokens on a compute capability 9.0 card (an H100, H200, GH200); the pair bf16 (PAIR16: the fused trunk's, ef2Pair16) or f32.
// 🔴 It was "from 256", a floor nobody had measured below, and it kept the commonest sizes off these kernels: on a GH200 the trunk
// at 96 / 128 / 160 / 192 / 224 / 248 residues was 23.5 / 25.5 / 42.6 / 62.7 / 69.7 / 84.4 ms and is 10.4 / 10.9 / 18.9 / 26.7 /
// 29.0 / 35.3 (2.2-2.4x; under ~80 tokens the fused bf16 trunk is not taken at all - fused256MinTokens - and nothing changes)
inline bool use(int L) {
  static const bool hopper = hopperKernels();
  return hopper && L >= 64;
}
// The bf16 planes' right edge (tileAt's eh), where it saves a wave of tiles. (rows: the plane rows written, np unless the caller reads fewer)
inline int narrowBf16(int n, int np, int sms = 114, int rows = 0) {
  const int eh = np > n ? edgeRows(n, np) : 0, past = np & 63;
  if (!eh || !(past == 0 || past == 128 / eh)) return 0;
  const int fullTiles = (((rows ? rows : np) + 1) / 2) * ((np + 63) / 64);
  const int edgeTiles = ((n + 7) / 8 * 4) * (n / 64) + (n + 7) / 8 * 8 / eh;
  return wavesOf(edgeTiles, sms) < wavesOf(fullTiles, sms) ? eh : 0;
}
// ab: a's CZ planes then b's (each np * np, channel-major bf16); t2: [np * np][CZ] f16. The contraction reads up to n rounded to 8. The BF16 edge kernel leaves any rows beyond that untouched.
// transpose: the pair read with its token axes swapped (the planes then hold a[k][i] at [i][k]: the incoming direction contracts in the
// outgoing one's form, cuBLAS's faster of the two - esm's trimul_native does the same); square grid only, and no t2 (it would be transposed)
// f8: the planes e4m3 (`ab` bytes; a bf16 pair and no t2), and a transposed read then on the square grid whatever n is
LF_ONCE_H half* getTriInW16(const std::string& Tn)
#if LF_BODY_H
{
  static LF_TLS std::map<std::string, half*> packed;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  half*& wp = packed[Tn];
  if (!wp) {
    wp = wpool<half>((size_t)NBLK * 64 * CZ);
    const size_t e = (size_t)NBLK * 64 * CZ;
    packK<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(TRI90_FH(Tn + "projection"), TRI90_FH(Tn + "gate"), TRI90_FH(Tn + "gatingLinear"), wp);
  }
  return wp;
}
#else
;
#endif
#ifdef LF_EF2_BUILD
inline bool lnPacked() { return LF_EF2_LN_EXACT && LF_EF2_LN_PACKED && lfmath::allowApprox(); }
#endif
inline std::pair<uint8_t*, float>& getTriInW8(const std::string& Tn) {
  static LF_TLS std::map<std::string, std::pair<uint8_t*, float>> packed8;
  static LF_TLS const bool hook8 = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
  (void)hook8;
  auto& w8 = packed8[Tn];
  if (!w8.first) {
    const half* wp = getTriInW16(Tn);
    const size_t e = (size_t)NAB * 64 * CZ;
    const float mx = absMaxH(wp, e);
    const float scale = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
    w8.first = wpool<uint8_t>(e); w8.second = scale;
    pack8K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(wp, w8.first, scale, e);
  }
  return w8;
}
inline const __nv_bfloat16* getCachedBF16(const half* wp, size_t e) {
  static LF_TLS std::map<const half*, __nv_bfloat16*> cache;
  static LF_TLS const bool hookB = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hookB;
  auto it = cache.find(wp);
  if (it != cache.end()) return it->second;
  __nv_bfloat16* dst = wpool<__nv_bfloat16>(e);
  t90H2BfK<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(wp, dst, e);
  cache.emplace(wp, dst);
  return dst;
}
inline std::set<std::tuple<const void*, int, int, int>>& zeroedPlanes() {
  static LF_TLS std::set<std::tuple<const void*, int, int, int>> zeroed;
  static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
  (void)hookZ;
  return zeroed;
}
inline void invalidateZeroPlane() { zeroedPlanes().clear(); }
inline void zeroPlaneOnce(void* ab, int n, int np, int ld = 0) {
  const int pld = ld > 0 ? ld : np;
  if (zeroedPlanes().insert(std::make_tuple((const void*)ab, n, np, pld)).second)
    CK(cudaMemsetAsync(ab, 0, (size_t)2 * CZ * (size_t)np * (size_t)pld, STREAM));
}
LF_ONCE_H void triIn(const float* pair, const float* mask, const std::string& Tn, void* ab, half* t2, int n, int np, bool transpose = false, bool f8 = false, int ld = 0, float lnScale = 16.f, int rows = 0, int live = 0)
#if LF_BODY_H
{
  if (transpose && (t2 || (!f8 && grid(n, np).nc == 64))) { fprintf(stderr, "triin90: a transposed read takes the square grid and no t2\n"); lfExit(1); }
  if (f8 && (t2 || !PAIR16)) { fprintf(stderr, "triin90: e4m3 planes take a bf16 pair and no t2\n"); lfExit(1); }
  half* wp = getTriInW16(Tn);
  // (f8: the products e4m3 too - the blocks without the gating linear's, at the largest power-of-two scale that keeps them in range)
  std::pair<uint8_t*, float>* w8 = f8 ? &getTriInW8(Tn) : nullptr;
  using tc5a::map3;
  const bool customLd = f8 && ld > np;
  const Grid gd = ((f8 && transpose) || customLd) ? Grid{(uint64_t)n, (uint64_t)n, (uint64_t)np, (uint64_t)np} : grid(n, np);
  const uint64_t pld = customLd ? (uint64_t)ld : gd.pc;
  Params p;
  p.half0 = 0;
  p.liveK = (f8 && live > 0 && live < CZ && live % 64 == 0) ? live : CZ;
  const bool z16 = PAIR16;
  const uint64_t es = z16 ? 2 : 4;
  const uint64_t sFast = transpose ? gd.nc * CZ * es : (uint64_t)CZ * es, sSlow = transpose ? (uint64_t)CZ * es : gd.nc * CZ * es;
  p.tm_z = map3p(z16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {sFast, sSlow},
                 {(uint32_t)(128 / es), BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  if (f8) p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8->first, {(uint64_t)CZ, (uint64_t)NAB * 64, 1}, {(uint64_t)CZ, (uint64_t)NAB * 64 * CZ},
                        {128, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  else p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp, {(uint64_t)CZ, (uint64_t)NBLK * 64, 1}, {(uint64_t)CZ * 2, (uint64_t)NBLK * 64 * CZ * 2},
                {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv = w8 ? 1.f / (lnScale * w8->second) : 1.f;
  p.lnScale = lnScale;
  if (f8) p.tm_ab = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ab, {pld, gd.pr, (uint64_t)2 * CZ}, {pld, pld * gd.pr}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
  else p.tm_ab = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {gd.pc, gd.pr, (uint64_t)2 * CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 32}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_t2 = p.tm_ab;       // (with no t2 it is only prefetched, and driver 535 refuses to encode a null address)
  if (t2) p.tm_t2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, {(uint64_t)CZ, gd.pc, gd.pr}, {(uint64_t)CZ * 2, gd.pc * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mask = mask; p.mt = transpose; p.gamma = TRI90_F(Tn + "leftNormInputScale"); p.beta = TRI90_F(Tn + "leftNormInputOffset");
  p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.tiles_j = (int)((gd.pc + BJ - 1) / BJ); p.num_tiles = (int)((gd.pr + BI - 1) / BI) * p.tiles_j; p.eps = 1e-5f;
  // (rows: a 16-bit product over the first `rows` rows and columns of its planes reads no further, so those tiles are not run)
  if (rows && !f8 && gd.nc == (uint64_t)n) p.num_tiles = (int)std::min<uint64_t>((rows + BI - 1) / BI, (gd.pr + BI - 1) / BI) * p.tiles_j;
  // (the FP8 planes' padding ROWS are not tiles: a job's first call zeroes the planes, and no call then runs the tiles whose
  // rows are all past n - it is whole waves of tiles over the SMs that cost, and at 261 residues those 25 tiles of 680 are
  // the sixth wave)
  if (f8 && (gd.nr < gd.pr || customLd)) {
    zeroPlaneOnce(ab, n, np, (int)pld);
    p.num_tiles = (int)((gd.nr + BI - 1) / BI) * p.tiles_j;
  }
  int dev = -1;
  CK(cudaGetDevice(&dev));
  static thread_local int lastDev = -1;
  static thread_local int sms = 0;
  if (lastDev != dev) {
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    lastDev = dev;
  }
  // H100 PCIe: a 16-column right edge saves a wave at 193–207 and 257–268; everywhere else
  // on BF16 ungated unmasked pairs we still use the 3-slot 128-col wide kernel with body-only tiles.
  if (!f8 && z16 && !mask && !t2) {
    const int eh = sms >= 114 ? narrowBf16(n, np, sms, rows) : 0;
    const bool useEdge = eh != 0;
    InEdgeParams e{};
    static_cast<Params&>(e) = p;
    if (useEdge) {
      e.tiles_j = n / BJ;
      e.body_tiles = ((n + 7) / 8 * 4) * e.tiles_j;
      e.eh = eh;
      e.num_tiles = e.body_tiles + (n + 7) / 8 * 8 / eh;
      e.tm_t2 = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {CZ, gd.nc, gd.nr}, {sFast, sSlow},
                      {64, (uint32_t)(128 / eh), (uint32_t)eh}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    } else {
      e.body_tiles = p.num_tiles;
      e.tm_t2 = p.tm_z;
    }
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
    const bool useBf16 = approxAllowed(2);
#else
    const bool useBf16 = false;
#endif
    if (useBf16) {
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
      e.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, getCachedBF16(wp, (size_t)NAB * 64 * CZ), {CZ, NAB * 64, 1}, {CZ * 2, NAB * 64 * CZ * 2},
                    {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#endif
    } else {
      e.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp, {CZ, NAB * 64, 1}, {CZ * 2, NAB * 64 * CZ * 2},
                    {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    e.tm_ab = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {gd.pc, gd.pr, 2 * CZ}, {gd.pc * 2, gd.pc * gd.pr * 2},
                   {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    e.tm_edge = useEdge
      ? map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {gd.pc, gd.pr, 2 * CZ}, {gd.pc * 2, gd.pc * gd.pr * 2},
             {(uint32_t)(128 / eh), (uint32_t)eh / 2, 64}, CU_TENSOR_MAP_SWIZZLE_NONE)
      : e.tm_ab;
    e.num_tiles = halveLast(e.num_tiles, sms, e.half0);
    if (useBf16) {
#if LF_TRI16_BF16 && defined(LF_EF2_MAIN_TU)
      static thread_local std::set<int> attrDevsB;
      if (!attrDevsB.count(dev)) {
        smemAttrNamed((triIn90K<false, false, false, InEdgeParams, true>), smemOf<false>(), "tri90::triIn90K<edge,bf16>");
        attrDevsB.insert(dev);
      }
      triIn90K<false, false, false, InEdgeParams, true><<<(unsigned)std::min(e.num_tiles, sms), NTHR, smemOf<false>(), STREAM>>>(e);
#endif
    } else {
      static thread_local std::set<int> attrDevs;
      if (!attrDevs.count(dev)) {
        smemAttrNamed((triIn90K<false, false, false, InEdgeParams, false>), smemOf<false>(), "tri90::triIn90K<edge>");
        attrDevs.insert(dev);
      }
      triIn90K<false, false, false, InEdgeParams, false><<<(unsigned)std::min(e.num_tiles, sms), NTHR, smemOf<false>(), STREAM>>>(e);
    }
    return;
  }
  // In af3, tri.ab90f8 aliases grid.qkvg via SHARED_SLOT between blocks. When np == (n/64)*64+32
  // (e.g. 288 at 261, 544 at 522), edge tiles zero the trailing 16 columns [jw+16, jw+32) inline.
#ifdef LF_EF2_BUILD
  constexpr bool fastLn = true;
  const bool edgeNpOk = true;
  const int edgePad = 0;
#else
  constexpr bool fastLn = false;
  // At n <= 320 (e.g. 261 -> np=288), packing the 16-col right edge saves a full wave; at larger n (522), the narrower edge box is flat/slower.
  const bool edgeNpOk = (n & 63) > 16 || np == (n / BJ) * BJ + 16 || (n <= 320 && np == (n / BJ) * BJ + 32);
  const int edgePad = (n & 63) <= 16 && np == (n / BJ) * BJ + 32 ? 16 : 0;
#endif
  const int eh = edgeNpOk ? edgeRows(n, np) : 0;
  if (f8 && !mask && sms >= 114 && eh && (n + 7) / 8 <= sms) {
    const int eBody = ((n + 1) / 2) * (n / BJ), eTiles = eBody + (n + eh - 1) / eh;
    if (wavesOf(eTiles, sms) < wavesOf(p.num_tiles, sms)) {
      InEdgeParams e{};
      static_cast<Params&>(e) = p;
      e.tiles_j = n / BJ;
      e.body_tiles = eBody; e.eh = eh;
      e.num_tiles = halveLast(eTiles, sms, e.half0);
      e.abPtr = reinterpret_cast<uint8_t*>(ab);
      e.pr = (int)gd.pr;
      e.pld = (int)pld;
      e.edgePad = edgePad;
      e.tm_t2 = map3p(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {CZ, gd.nc, gd.nr}, {sFast, sSlow},
                      {64, (uint32_t)(128 / eh), (uint32_t)eh}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
      e.tm_edge = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ab, {pld, gd.pr, 2 * CZ}, {pld, pld * gd.pr},
                       {(uint32_t)(128 / eh), (uint32_t)eh / 2, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
      auto launchEdge = [&](auto k) {
        static thread_local std::set<std::pair<int, const void*>> attrs;
        const auto key = std::make_pair(dev, (const void*)k);
        if (!attrs.count(key)) {
          smemAttrNamed(k, smemW8(), "tri90::triIn90W8K<edge>");
          attrs.insert(key);
        }
        k<<<sms, NTHR, smemW8(), STREAM>>>(e);
      };
#ifndef LF_EF2_BUILD       // (ESMFold2 reads all its planes)
      if (p.liveK < CZ) {
        if (n >= 300) launchEdge(triIn90W8K<false, InEdgeParams, true, fastLn, true>); else launchEdge(triIn90W8K<false, InEdgeParams, false, fastLn, true>);
        return;
      }
#endif
#ifdef LF_EF2_BUILD
      if (lnPacked()) { if (n >= 300) launchEdge(triIn90W8K<false, InEdgeParams, true, 2>); else launchEdge(triIn90W8K<false, InEdgeParams, false, 2>); return; }
#endif
      if (n >= 300) launchEdge(triIn90W8K<false, InEdgeParams, true, fastLn>); else launchEdge(triIn90W8K<false, InEdgeParams, false, fastLn>);
      return;
    }
  }
  if (f8) p.num_tiles = halveLast(p.num_tiles, sms, p.half0);
  const unsigned grid = (unsigned)std::min(p.num_tiles, sms);
  auto launch = [&](auto kernel, int smem) {
    static thread_local std::set<std::pair<int, const void*>> attrs;
    const auto key = std::make_pair(dev, (const void*)kernel);
    if (!attrs.count(key)) {
      smemAttrNamed(kernel, (size_t)smem, "tri90::triIn90K");
      attrs.insert(key);
    }
    kernel<<<grid, NTHR, smem, STREAM>>>(p);
  };
  const bool gate = t2 != nullptr;
#define T90_LAUNCH(M, Z, G) launch(triIn90K<M, Z, G>, smemOf<Z>())
#ifndef LF_TRIIN90_SPLIT_132
#define LF_TRIIN90_SPLIT_132 1
#endif
  const bool split = f8 && !mask && (LF_TRIIN90_SPLIT_132 ? sms >= 114 : sms == 114) && n >= 300;
#ifndef LF_EF2_BUILD
  if (f8 && p.liveK < CZ) {
    if (split)     launch(triIn90W8K<false, Params, true, fastLn, true>, smemW8());
    else if (mask) launch(triIn90W8K<true, Params, false, fastLn, true>, smemW8());
    else           launch(triIn90W8K<false, Params, false, fastLn, true>, smemW8());
    return;
  }
#endif
#ifdef LF_EF2_BUILD
  if (f8 && !mask && lnPacked()) { if (split) launch(triIn90W8K<false, Params, true, 2>, smemW8()); else launch(triIn90W8K<false, Params, false, 2>, smemW8()); return; }
#endif
  if (f8) {
    if (split)     launch(triIn90W8K<false, Params, true, fastLn>, smemW8());
    else if (mask) launch(triIn90W8K<true, Params, false, fastLn>, smemW8());
    else           launch(triIn90W8K<false, Params, false, fastLn>, smemW8());
  }
  else if (z16) {
    // (a bf16 pair without a mask took the edge kernel above, and no caller asks for the gate of a bf16 pair here)
    if (gate || !mask) { fprintf(stderr, "triin90: no 16-bit form with gate=%d mask=%d\n", (int)gate, (int)(mask != nullptr)); lfExit(1); }
    T90_LAUNCH(true, false, false);
  } else {
    if (gate) {
#ifdef LF_EF2_BUILD
      if (mask) T90_LAUNCH(true, true, true); else T90_LAUNCH(false, true, true);
#else
      fprintf(stderr, "triin90: the gate is ESMFold2's alone\n"); lfExit(1);
#endif
    }
    else { if (mask) T90_LAUNCH(true, true, false); else T90_LAUNCH(false, true, false); }
  }
#undef T90_LAUNCH
}
#else
;
#endif
#endif
}  // namespace tri90
