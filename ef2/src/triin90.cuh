// triin90.cuh - ESMFold2's triangle input kernel on Hopper (sm_90a), for an H100/H200 in place of triIn256K (af3/src/fused256.cuh), with its
// contract: the pair (bf16, the fused trunk's PAIR16, or f32) LayerNormed, the a and b projections gated and masked into the channel-major
// bf16 planes the contraction reads (a = sigmoid(x Wag) (x Wap) mask, b likewise), and the output gate's raw projection x Wog into t2,
// [Lp][Lp][C] f16 rows. Persistent CTAs of three warpgroups: one producer issuing TMA (the 128-token pair tile, then a 4-slot ring of the
// weight blocks), two consumers of 64 tokens each (LayerNorm into f16 A fragments in registers, wgmma m64n64k16 against the weight block in
// shared memory, the epilogue staged by stmatrix and stored by TMA). 20 weight blocks of 64 outputs: 16 for the a/b planes (32 gates, then
// the 32 projections they gate), 4 for t2. The design follows biohub's esm 3.5.1 "fast" Hopper kernels (opt_core's trimul_native K1).
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <utility>

// the weights by name: ESMFold2's own accessors, or - where af3/src/pairtrack.cuh includes these kernels for its family's 256-channel
// models - that build's, defined before the include (the names after the block's prefix are the same in both)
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
// the same ring for e4m3 weights (W8): a block is [64 n][256 k] bytes - two 8 KB chunks of 128 k - so a slot holds a whole block
struct Ring8 { static constexpr int SKCH = 2, SPB = 1, NSLOT = 4, SLOT = 16384, BYTES = NSLOT * SLOT; static constexpr bool TWO = true; };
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
  float inv;                         // W8: 1 / (16 x the weights' scale)
  const float* cinv;                 // I8: the s8 weights' inverse scale an output row, [NAB * 64]
  int mt;                            // the pair read transposed (the incoming direction's planes): the mask then at [j][i]
  float eps;
};

#define T90_DEVI __device__ __forceinline__
#if LF_TRI90
T90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
T90_DEVI void stsm_x4_t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
T90_DEVI void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
T90_DEVI float2 lds64f(uint32_t a) { float2 v; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v; }
T90_DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float rsqrtf_(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float tanhf_(float x) { float y; asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
// sigmoid(g) = (1 + tanh(g / 2)) / 2: one MUFU operation where 1 / (1 + 2^(-g log2 e)) takes two (ex2, rcp) - the special-function unit is
// these kernels' most-sampled stall after the tensor pipe; tanh.approx's ~2^-11 relative error is below the f16/bf16 rounding every
// sigmoid here is followed by
T90_DEVI float sigm(float g) { return fmaf(0.5f, tanhf_(0.5f * g), 0.5f); }
T90_DEVI uint32_t pack_bf16(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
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
T90_DEVI void tma_wait_all() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
T90_DEVI void prefetch_map(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> T90_DEVI void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> T90_DEVI void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
T90_DEVI void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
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

template <int OFF>
T90_DEVI void mma64r(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// the same with e4m3 operands, 32 k a step: A's registers hold rows g and g + 8, four k a register
template <int OFF>
T90_DEVI void mma64r8(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int... Is>
T90_DEVI void chain8_(float (&acc)[32], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma64r8<(Is >> 2) * 8192 + (Is & 3) * 32>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain8(float (&acc)[32], const uint32_t (&f)[KS / 2][4], uint64_t desc) {
  chain8_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS / 2>{});
}
// ...and with s8 operands into s32 (I8). 🔴 Only in a kernel with NO floating-point products: a warpgroup that alternates s8 and
// f16/e4m3 wgmma pays ~0.6 us a switch (test: the transition's slice, s8 chains alone 19.6 ms as e4m3's, with its f16 down
// projection 43.7 against e4m3's 25.4) - which is why the transition is not s8 on this card and this kernel can be
template <int OFF>
T90_DEVI void mma64r8i(int (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]),
      "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int... Is>
T90_DEVI void chain8i_(int (&acc)[32], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma64r8i<(Is >> 2) * 8192 + (Is & 3) * 32>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain8i(int (&acc)[32], const uint32_t (&f)[KS / 2][4], uint64_t desc) {
  chain8i_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS / 2>{});
}
template <int N> T90_DEVI void fence_regs(int (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
// an s8 product's sum as a float with no conversion instruction: |n| <= 256 x 127^2 < 2^22, so n + 2^22 is a 23-bit mantissa under
// the exponent of 2^23 - exact
T90_DEVI float i2f(int n) { return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f; }
template <int OFF>
T90_DEVI void mma256r(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// ...with e4m3 operands, 32 k a step (A's registers as mma64r8's)
template <int OFF, int SD = 1>
T90_DEVI void mma256r8(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
    "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, %135, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "n"(SD));
}
template <int OFF, int SD = 1>
T90_DEVI void mma256r8i(int (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
    "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, %135;\n}\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]), "+r"(d[32]), "+r"(d[33]), "+r"(d[34]), "+r"(d[35]), "+r"(d[36]), "+r"(d[37]), "+r"(d[38]), "+r"(d[39]), "+r"(d[40]), "+r"(d[41]), "+r"(d[42]), "+r"(d[43]), "+r"(d[44]), "+r"(d[45]), "+r"(d[46]), "+r"(d[47]), "+r"(d[48]), "+r"(d[49]), "+r"(d[50]), "+r"(d[51]), "+r"(d[52]), "+r"(d[53]), "+r"(d[54]), "+r"(d[55]), "+r"(d[56]), "+r"(d[57]), "+r"(d[58]), "+r"(d[59]), "+r"(d[60]), "+r"(d[61]), "+r"(d[62]), "+r"(d[63]), "+r"(d[64]), "+r"(d[65]), "+r"(d[66]), "+r"(d[67]), "+r"(d[68]), "+r"(d[69]), "+r"(d[70]), "+r"(d[71]), "+r"(d[72]), "+r"(d[73]), "+r"(d[74]), "+r"(d[75]), "+r"(d[76]), "+r"(d[77]), "+r"(d[78]), "+r"(d[79]), "+r"(d[80]), "+r"(d[81]), "+r"(d[82]), "+r"(d[83]), "+r"(d[84]), "+r"(d[85]), "+r"(d[86]), "+r"(d[87]), "+r"(d[88]), "+r"(d[89]), "+r"(d[90]), "+r"(d[91]), "+r"(d[92]), "+r"(d[93]), "+r"(d[94]), "+r"(d[95]), "+r"(d[96]), "+r"(d[97]), "+r"(d[98]), "+r"(d[99]), "+r"(d[100]), "+r"(d[101]), "+r"(d[102]), "+r"(d[103]), "+r"(d[104]), "+r"(d[105]), "+r"(d[106]), "+r"(d[107]), "+r"(d[108]), "+r"(d[109]), "+r"(d[110]), "+r"(d[111]), "+r"(d[112]), "+r"(d[113]), "+r"(d[114]), "+r"(d[115]), "+r"(d[116]), "+r"(d[117]), "+r"(d[118]), "+r"(d[119]), "+r"(d[120]), "+r"(d[121]), "+r"(d[122]), "+r"(d[123]), "+r"(d[124]), "+r"(d[125]), "+r"(d[126]), "+r"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4), "n"(SD));
}
template <int... Is>
T90_DEVI void chain256_8_(float (&acc)[128], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma256r8<(Is >> 2) * 32768 + (Is & 3) * 32, (Is == 0) ? 0 : 1>(acc, f[Is], lo, hi), ...);
}
template <int... Is>
T90_DEVI void chain256_8i_(int (&acc)[128], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma256r8i<(Is >> 2) * 32768 + (Is & 3) * 32, (Is == 0) ? 0 : 1>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain256_8(float (&acc)[128], const uint32_t (&f)[KS / 2][4], uint64_t desc) {
  chain256_8_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS / 2>{});
}
T90_DEVI void chain256_8i(int (&acc)[128], const uint32_t (&f)[KS / 2][4], uint64_t desc) {
  chain256_8i_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS / 2>{});
}
// K-major rows of 64 bytes under the 64B swizzle
T90_DEVI uint64_t smem_desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
template <int OFFA, int OFFB>
T90_DEVI void mma64s(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
    "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}

// a K chain over one shared-memory block of [n][64 k] chunks 8 KB apart: k-step ks at chunk ks / 4, 32 bytes a k-step inside its rows
template <int K0, int... Is>
T90_DEVI void chain64_(float (&acc)[32], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma64r<(Is >> 2) * 8192 + (Is & 3) * 32>(acc, f[K0 + Is], lo, hi), ...);
}
template <int K0, int N> T90_DEVI void chain64(float (&acc)[32], const uint32_t (&f)[KS][4], uint64_t desc) {
  chain64_<K0>(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, N>{});
}
T90_DEVI uint32_t swz128(uint32_t row, uint32_t col_byte) { return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u)); }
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
T90_DEVI void ln_regs8(uint32_t (&fe)[KS / 2][4], const uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps) {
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
  const float rA = 16.f * rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = 16.f * rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
  auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    // (the offset times 16 with the rest: x16 is the fragment's scale)
    const uint32_t a = e2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, 16.f * c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, 16.f * c0.y)) |
                       (e2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, 16.f * c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, 16.f * c1.y)) << 16);
    const uint32_t b = e2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, 16.f * c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, 16.f * c0.y)) |
                       (e2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, 16.f * c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, 16.f * c1.y)) << 16);
    fe[ks >> 1][(ks & 1) * 2] = a; fe[ks >> 1][(ks & 1) * 2 + 1] = b;
  }
}
// ...out as s8 at the ROW's own scale, 127 / its largest |x| (the A100 branch's scheme: a uniform step where e4m3 has three mantissa
// bits), in ln_regs8's k order; riA, riB: the two rows' inverse scales. Two passes over the row - its largest value, then its bytes -
// each recomputing the LayerNorm from the raw fragments rather than holding 128 floats
T90_DEVI void ln_regs8i(uint32_t (&fe)[KS / 2][4], const uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps, float& riA, float& riB) {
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
  float xa = 0.f, xb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    xa = fmaxf(fmaxf(xa, fabsf(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x))), fmaxf(fabsf(fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y)),
               fmaxf(fabsf(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x)), fabsf(fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y)))));
    xb = fmaxf(fmaxf(xb, fabsf(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x))), fmaxf(fabsf(fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y)),
               fmaxf(fabsf(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x)), fabsf(fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y)))));
  }
  xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 1)); xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 2));
  xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 1)); xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 2));
  const float scA = xa > 0.f ? 127.f / xa : 0.f, scB = xb > 0.f ? 127.f / xb : 0.f;
  riA = xa * (1.f / 127.f); riB = xb * (1.f / 127.f);
  // (round(v) to s8 with no conversion instruction: v + 1.5 x 2^23 has an ulp of one, so its low mantissa byte is round(v); and the
  // row's scale folded into the LayerNorm - ((x - m) r sc) g + (c sc + 1.5 x 2^23), two multiply-adds a value)
  const float tA = rA * scA, tB = rB * scB;
  auto b8 = [](float x, float t, float g, float c, float sc) { return __float_as_uint(fmaf(x * t, g, fmaf(c, sc, 12582912.f))) & 255u; };
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    const uint32_t a = b8(bflo(fa[ks][0]) - mA, tA, g0.x, c0.x, scA) | (b8(bfhi(fa[ks][0]) - mA, tA, g0.y, c0.y, scA) << 8) |
                       (b8(bflo(fa[ks][2]) - mA, tA, g1.x, c1.x, scA) << 16) | (b8(bfhi(fa[ks][2]) - mA, tA, g1.y, c1.y, scA) << 24);
    const uint32_t b = b8(bflo(fa[ks][1]) - mB, tB, g0.x, c0.x, scB) | (b8(bfhi(fa[ks][1]) - mB, tB, g0.y, c0.y, scB) << 8) |
                       (b8(bflo(fa[ks][3]) - mB, tB, g1.x, c1.x, scB) << 16) | (b8(bfhi(fa[ks][3]) - mB, tB, g1.y, c1.y, scB) << 24);
    fe[ks >> 1][(ks & 1) * 2] = a; fe[ks >> 1][(ks & 1) * 2 + 1] = b;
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

// GATE: the four t2 blocks too (else the gated output kernel computes the gate itself, pair90.cuh's triOutG90K)
// PF8: the planes e4m3 (a byte an element, for the FP8 contraction) where they were bf16
// W8: the products themselves on e4m3 operands (the LayerNorm'd rows at x16, the weights at a power-of-two scale, p.inv undoing both):
// twice the tensor cores' rate, the approximation the FP8 cards' input kernel makes (fp8tri.cu)
// I8 (in W8's layout): those operands s8 - the row at its own scale, a weight row at its own - and the products s32
template <bool HAS_MASK, bool ZF32, bool GATE, bool PF8 = false, bool W8 = false, bool I8 = false>
__global__ void __launch_bounds__(NTHR, 1) triIn90K(const __grid_constant__ Params p) {
#if LF_TRI90
  using TL = Tile<ZF32>;
  constexpr int SMEM_A = TL::BYTES, NKCA = TL::NKCA, CHUNK_CH = TL::CH;
  using RG = std::conditional_t<W8, Ring8, Ring<ZF32>>;
  constexpr int SKCH = RG::SKCH, SPB = RG::SPB, SLOT_BYTES = RG::SLOT, SMEM_W = RG::BYTES;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sW = smem + SMEM_A;
  uint8_t* sStage = sW + SMEM_W;
  float* sG = reinterpret_cast<float*>(sStage + SMEM_STAGE);
  float* sBt = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sG) + SMEM_GB);
  uint64_t *aFull = bars, *aEmpty = bars + 1, *wFull = bars + 2, *wEmpty = bars + 2 + NSLOT, *go = bars + 2 + 2 * NSLOT;
  float* sCinv = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(bars) + SMEM_BAR);     // (I8: 4 KB of what the e4m3 ring leaves of smemOf())
  using ACC = std::conditional_t<I8, int, float>;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sBt[i] = p.beta[i]; }
  if constexpr (I8) { for (int i = tid; i < NAB * 64; i += NTHR) sCinv[i] = p.cinv[i]; }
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
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(aEmpty, (it - 1) & 1);
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        mbar_expect(aFull, SMEM_A);
#pragma unroll
        for (int kc = 0; kc < NKCA; ++kc) tma_load_3d(sA + kc * CHUNK_BYTES, &p.tm_z, aFull, kc * CHUNK_CH, j0, i0);
      }
    } else if (warp == 1 && lane == 0) {
      constexpr int NB = GATE ? NBLK : NAB;
      const uint32_t perTile = NB * SPB, total = (uint32_t)nIter * perTile;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % NSLOT; const uint32_t u = w / NSLOT;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        mbar_expect(wFull + s, SLOT_BYTES);
        const int hb = w % perTile, b = hb / SPB, h = hb % SPB;
#pragma unroll
        for (int kk = 0; kk < SKCH; ++kk) tma_load_3d(sW + s * SLOT_BYTES + kk * 8192, &p.tm_w, wFull + s, (h * SKCH + kk) * (W8 ? 128 : 64), 64 * b, 0);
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
  uint32_t w = 0;
  if (cw == 1 && nIter > 0) mbar_wait(go, 0);   // warpgroup 1 starts a block behind: the two warpgroups' MMA bursts and epilogues interleave
  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
    const int iA = i0 + rowA / BJ, jA = j0 + rowA % BJ, iB = i0 + rowB / BJ, jB = j0 + rowB % BJ;
    const bool vA = iA < p.nr && jA < p.nc, vB = iB < p.nr && jB < p.nc;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    if (HAS_MASK) {
      if (vA) mA = __ldg(p.mask + (p.mt ? (size_t)jA * p.nc + iA : (size_t)iA * p.nc + jA));
      if (vB) mB = __ldg(p.mask + (p.mt ? (size_t)jB * p.nc + iB : (size_t)iB * p.nc + jB));
    }
    const int iw = i0 + cw, jw = j0;
    mbar_wait(aFull, t & 1);
    uint32_t fa[KS][4];
    uint32_t fe[KS / 2][4];
    float riA = 0.f, riB = 0.f;           // (I8: this thread's two rows' inverse scales)
    if constexpr (W8) {                   // (the raw bf16 fragments, then their LayerNorm out as e4m3)
      const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm_x4(fa[ks], sA_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
      if constexpr (I8) ln_regs8i(fe, fa, sG, sBt, lane, p.eps, riA, riB); else ln_regs8(fe, fa, sG, sBt, lane, p.eps);
    } else if constexpr (ZF32) ln_rows32(fa, sA_u, rowA, rowB, sG, sBt, lane, p.eps);
    else ln_frag(fa, sA_u, rho0, sG, sBt, lane, p.eps);
    fence_proxy_async();                  // the generic-proxy reads above before the producer's TMA refill of the tile
    __syncwarp();
    if (lane == 0) mbar_arrive(aEmpty);
    constexpr int NB = GATE ? NBLK : NAB;
    // a block's MMAs: its slots waited for in turn, the K chain committed a slot at a time
    auto issue = [&](ACC (&acc)[32], uint32_t wi) {
#pragma unroll
      for (int i = 0; i < 32; ++i) acc[i] = 0;
      fence_regs(acc);
      const int s0 = wi % NSLOT; mbar_wait(wFull + s0, (wi / NSLOT) & 1);
      wgmma_fence();
      if constexpr (I8) {
        chain8i(acc, fe, smem_desc(sW_u + s0 * SLOT_BYTES));
        wgmma_commit();
      } else if constexpr (W8) {
        chain8(acc, fe, smem_desc(sW_u + s0 * SLOT_BYTES));
        wgmma_commit();
      } else if constexpr (SPB == 1) {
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
    auto epilogue = [&](ACC (&accIn)[32], int b) {
      fence_regs(accIn);
      float acc[32];
      if constexpr (I8) {                 // (element 4 c + j: row A (j < 2) or B, output 8 c + 2 (lane & 3) + (j & 1) of the block)
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const float2 ci = lds64f(smem_u32(sCinv) + 4u * (uint32_t)(64 * b + 8 * c + 2 * (lane & 3)));
          acc[4 * c + 0] = i2f(accIn[4 * c + 0]) * (riA * ci.x); acc[4 * c + 1] = i2f(accIn[4 * c + 1]) * (riA * ci.y);
          acc[4 * c + 2] = i2f(accIn[4 * c + 2]) * (riB * ci.x); acc[4 * c + 3] = i2f(accIn[4 * c + 3]) * (riB * ci.y);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = W8 ? accIn[i] * p.inv : accIn[i];
      }
      // warpgroup 1 starts once warpgroup 0 has retired two blocks (one with one block in flight); measured at 1,410 MHz, 2,000 tokens:
      // after one block 1,038 ms, two 1,023, three 1,029
      if (cw == 0 && t == 0 && b == (RG::TWO ? 1 : 0) && elect) mbar_arrive(go);
      const uint32_t sbuf = stage_u + (uint32_t)((b & 1) * 8192);
      uint8_t* sbufp = sStage + cw * STAGE_WG + (b & 1) * 8192;
      if (b < NAB) {                      // plane channels 32 b .. 32 b + 31: columns 0-31 the gates, 32-63 the projections
        uint32_t pk[4][2];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float a0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 0]), acc[4 * (q + 4) + 0]), mA), a1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 1]), acc[4 * (q + 4) + 1]), mA);
          float b0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 2]), acc[4 * (q + 4) + 2]), mB), b1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 3]), acc[4 * (q + 4) + 3]), mB);
          // (a token past the chain: mA, mB are 0 there, and its LayerNormed zeros project to finite values)
          if constexpr (PF8) {
            // e4m3: a 16-bit element is one channel's two tokens, rows A and A + 8 - so stmatrix.trans lays this warp's 16 tokens of 8
            // channels a matrix, in the order (0, 8, 1, 9, ...). The planes' token axis is the one the contraction sums over, and
            // a and b take the same order: the product is what it was
            const __nv_fp8x2_e4m3 e0(make_float2(a0, b0)), e1(make_float2(a1, b1));
            pk[q][0] = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
          } else {
            pk[q][0] = pack_bf16(a0, a1); pk[q][1] = pack_bf16(b0, b1);
          }
        }
        if constexpr (PF8) {            // (matrix lane >> 3 is channels 8 (lane >> 3) .., a 64-byte row a channel)
          stsm_x4_t(sbuf + (uint32_t)lane * 64u + 16u * wiw, pk[0][0], pk[1][0], pk[2][0], pk[3][0]);
        } else {
          stsm_x4_t(sbuf + sts0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
          stsm_x4_t(sbuf + sts1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
        }
        fence_proxy_async();
        if (elect) tma_wait_read0();      // the store two blocks back has read this buffer (waited a block ago: normally done)
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_ab, sbufp, jw, iw, 32 * b); tma_commit(); }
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
        if (elect) tma_wait_read0();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_t2, sbufp, 64 * g, jw, iw); tma_commit(); }
      }
    };
    if constexpr (RG::TWO) {              // two blocks in flight: block b + 1 issued before block b's epilogue
      ACC acc0[32], acc1[32];
      issue(acc0, w);
#pragma unroll 1
      for (int b = 0; b < NB; b += 2, w += 2) {
        issue(acc1, w + 1);
        wgmma_wait1(); release(w); epilogue(acc0, b);
        if (b + 2 < NB) { issue(acc0, w + 2); wgmma_wait1(); } else wgmma_wait0();
        release(w + 1); epilogue(acc1, b + 1);
      }
    } else {
      ACC acc[32];
#pragma unroll 1
      for (int b = 0; b < NB; ++b, w += SPB) { issue(acc, w); wgmma_wait0(); release(w); epilogue(acc, b); }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
#pragma unroll
    for (int ks = 0; ks < KS / 2; ++ks) fence_regs(fe[ks]);
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();          // built without sm_90a (build.sh compiles an H100 as sm_90a): never launched there
#endif
}

// Wide m64n256k32 W8/I8 input kernel (bf16 pair -> e4m3 planes, no t2): 4 weight blocks of [256 n][256 k] (64 KB, 2-slot ring),
// one accumulator in flight (zero C7514/C7517, zero register spills), 2 x 4 KB SWIZZLE_64B staging buffers per consumer warpgroup.
template <bool I8> constexpr int smemW8() {
  return Tile<false>::BYTES + 2 * (256 * CZ) + NCWG * 2 * 4096 + SMEM_GB + SMEM_BAR + (I8 ? NAB * 64 * 4 : 0);
}
static_assert(smemW8<true>() <= 232448 && smemW8<false>() <= 232448, "triIn90W8K shared memory over sm_90's 227 KB");

template <bool HAS_MASK, bool I8>
__global__ void __launch_bounds__(NTHR, 1) triIn90W8K(const __grid_constant__ Params p) {
#if LF_TRI90
  constexpr int SMEM_A = Tile<false>::BYTES, NKCA = Tile<false>::NKCA, CHUNK_CH = Tile<false>::CH;
  constexpr int BN = 256, NB = (NAB * 64) / BN, WSLOT = 2, SLOT = BN * CZ, KCHUNK = BN * 128, STG_WG = 2 * 4096;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sW = sA + SMEM_A;
  uint8_t* sStage = sW + WSLOT * SLOT;
  float* sG = reinterpret_cast<float*>(sStage + NCWG * STG_WG);
  float* sBt = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sG) + SMEM_GB);
  uint64_t *aFull = bars, *aEmpty = bars + 1, *wFull = bars + 2, *wEmpty = bars + 2 + WSLOT, *go = bars + 2 + 2 * WSLOT;
  float* sCinv = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(bars) + SMEM_BAR);
  using ACC = std::conditional_t<I8, int, float>;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sBt[i] = p.beta[i]; }
  if constexpr (I8) { for (int i = tid; i < NAB * 64; i += NTHR) sCinv[i] = p.cinv[i]; }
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
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        mbar_expect(aFull, SMEM_A);
#pragma unroll
        for (int kc = 0; kc < NKCA; ++kc) tma_load_3d(sA + kc * CHUNK_BYTES, &p.tm_z, aFull, kc * CHUNK_CH, j0, i0);
      }
    } else if (warp == 1 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NB;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w & 1; const uint32_t u = w >> 1;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        mbar_expect(wFull + s, SLOT);
        const int b = w & (NB - 1);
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
  uint32_t w = 0;
  if (cw == 1 && nIter > 0) mbar_wait(go, 0);
  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
    const int iA = i0 + rowA / BJ, jA = j0 + rowA % BJ, iB = i0 + rowB / BJ, jB = j0 + rowB % BJ;
    const bool vA = iA < p.nr && jA < p.nc, vB = iB < p.nr && jB < p.nc;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    if constexpr (HAS_MASK) {
      if (vA) mA = __ldg(p.mask + (p.mt ? (size_t)jA * p.nc + iA : (size_t)iA * p.nc + jA));
      if (vB) mB = __ldg(p.mask + (p.mt ? (size_t)jB * p.nc + iB : (size_t)iB * p.nc + jB));
    }
    const int iw = i0 + cw, jw = j0;
    mbar_wait(aFull, t & 1);
    uint32_t fe[KS / 2][4];
    float riA = 0.f, riB = 0.f;
    {
      uint32_t fa[KS][4];
      const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) ldsm_x4(fa[ks], sA_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
      if constexpr (I8) { ln_regs8i(fe, fa, sG, sBt, lane, p.eps, riA, riB); }
      else { ln_regs8(fe, fa, sG, sBt, lane, p.eps); }
    }
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) mbar_arrive(aEmpty);
    const float riAm = HAS_MASK ? riA : (riA * mA), riBm = HAS_MASK ? riB : (riB * mB);
    const float invA = HAS_MASK ? p.inv : (p.inv * mA), invB = HAS_MASK ? p.inv : (p.inv * mB);

    ACC acc[128];
#pragma unroll 1
    for (int b = 0; b < NB; ++b, ++w) {
      const int s0 = w & 1; mbar_wait(wFull + s0, (w >> 1) & 1);
      fence_regs(acc);
      wgmma_fence();
      if constexpr (I8) { chain256_8i(acc, fe, smem_desc(sW_u + s0 * SLOT)); }
      else { chain256_8(acc, fe, smem_desc(sW_u + s0 * SLOT)); }
      wgmma_commit();
      wgmma_wait0();
      __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + s0);
      fence_regs(acc);
      if (cw == 0 && t == 0 && b == 0 && elect) mbar_arrive(go);

#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t offS = (uint32_t)(h * 4096);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int sb = 2 * h + k, b64 = 4 * b + sb, base = 32 * sb;
          uint32_t pk[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float gA0, gA1, gB0, gB1, pA0, pA1, pB0, pB1;
            if constexpr (I8) {
              const float2 ciG = lds64f(smem_u32(sCinv) + 4u * (uint32_t)(64 * b64 + 8 * q + 2 * (lane & 3)));
              const float2 ciP = lds64f(smem_u32(sCinv) + 4u * (uint32_t)(64 * b64 + 8 * (q + 4) + 2 * (lane & 3)));
              gA0 = i2f(acc[base + 4 * q + 0]) * (riA * ciG.x); gA1 = i2f(acc[base + 4 * q + 1]) * (riA * ciG.y);
              gB0 = i2f(acc[base + 4 * q + 2]) * (riB * ciG.x); gB1 = i2f(acc[base + 4 * q + 3]) * (riB * ciG.y);
              pA0 = i2f(acc[base + 4 * (q + 4) + 0]) * (riAm * ciP.x); pA1 = i2f(acc[base + 4 * (q + 4) + 1]) * (riAm * ciP.y);
              pB0 = i2f(acc[base + 4 * (q + 4) + 2]) * (riBm * ciP.x); pB1 = i2f(acc[base + 4 * (q + 4) + 3]) * (riBm * ciP.y);
            } else {
              gA0 = acc[base + 4 * q + 0] * p.inv; gA1 = acc[base + 4 * q + 1] * p.inv;
              gB0 = acc[base + 4 * q + 2] * p.inv; gB1 = acc[base + 4 * q + 3] * p.inv;
              pA0 = acc[base + 4 * (q + 4) + 0] * invA; pA1 = acc[base + 4 * (q + 4) + 1] * invA;
              pB0 = acc[base + 4 * (q + 4) + 2] * invB; pB1 = acc[base + 4 * (q + 4) + 3] * invB;
            }
            float a0 = __fmul_rn(sigm(gA0), pA0), a1 = __fmul_rn(sigm(gA1), pA1);
            float b0 = __fmul_rn(sigm(gB0), pB0), b1 = __fmul_rn(sigm(gB1), pB1);
            if constexpr (HAS_MASK) { a0 = __fmul_rn(a0, mA); a1 = __fmul_rn(a1, mA); b0 = __fmul_rn(b0, mB); b1 = __fmul_rn(b1, mB); }
            pk[q] = pack_e4m3x4(a0, b0, a1, b1);
          }
          stsm_x4_t(stage_u + offS + (uint32_t)(k * 2048) + stOff, pk[0], pk[1], pk[2], pk[3]);
        }
        fence_proxy_async();
        if (elect) tma_wait_read0();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_ab, sStage + cw * STG_WG + offS, jw, iw, 128 * b + 64 * h); tma_commit(); }
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS / 2; ++ks) fence_regs(fe[ks]);
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// the weights packed for the kernel: [NBLK * 64 (n)][CZ (k)] f16, k contiguous. Block b < 16: rows 0-31 plane channels 32 b .. +31's gates,
// rows 32-63 their projections (plane channel ch < CZ is a's ch, else b's ch - CZ; Wpg's columns are the projection then the gate, a and b
// interleaved: column 2 c + {0 a, 1 b}). Block 16 + g: the gating linear's (Wg) output channels 64 g .. +63.
// (Wp, Wgate: the projection's and the gate's [CZ (k)][2 CZ] - two weights where it took their columns concatenated, so the
// AlphaFold 3 family's 256-channel models, whose build has no such concatenation, pack the same way)
__global__ void packK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wg, half* __restrict__ out) {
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

// the a/b blocks s8, a weight row at its own scale (127 / its largest |w|), its k in pack8K's order, and the inverse scales: a warp a row
__global__ void pack8sK(const half* __restrict__ packed, uint8_t* __restrict__ out, float* __restrict__ inv, int rows) {
  const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  float v[8], m = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int pos = 8 * lane + e, step = pos >> 5, w = pos & 31, hh = w >> 4, t = (w >> 2) & 3, j = w & 3;
    v[e] = __half2float(packed[(size_t)row * CZ + 32 * step + 16 * hh + 8 * (j >> 1) + 2 * t + (j & 1)]);
    m = fmaxf(m, fabsf(v[e]));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float sc = m > 0.f ? 127.f / m : 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) out[(size_t)row * CZ + 8 * lane + e] = (uint8_t)(int8_t)__float2int_rn(v[e] * sc);
  if (lane == 0) inv[row] = m * (1.f / 127.f);
}
// the same blocks e4m3 at `scale`, each row's k in the order ln_regs8 lays a fragment's: position 16 h + 4 t + j of a 32-k step holds
// channel 16 h + 8 (j >> 1) + 2 t + (j & 1)
__global__ void pack8K(const half* __restrict__ packed, uint8_t* __restrict__ out, float scale, size_t n) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int pos = (int)(e % CZ), step = pos >> 5, w = pos & 31, hh = w >> 4, t = (w >> 2) & 3, j = w & 3;
  const int k = 32 * step + 16 * hh + 8 * (j >> 1) + 2 * t + (j & 1);
  const __nv_fp8_e4m3 v(__half2float(packed[e - pos + k]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
// the largest |w| of a weight, on the device (four bytes come back where the whole weight did, to a host loop over it: an e4m3
// packing a block of a cold fold's first pass)
__global__ void absMaxHK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  float m = 0.f;
  for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) m = fmaxf(m, fabsf(__half2float(w[e])));
  if (m > 0.f) atomicMax(out, __float_as_uint(m));       // (non-negative floats order as their bits)
}
inline float absMaxH(const half* w, size_t n) {
  static LF_TLS unsigned* d = nullptr;
  if (!d) CK(cudaMalloc(&d, 4));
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
// ab: a's CZ planes then b's (each np * np, channel-major bf16); t2: [np * np][CZ] f16. Every plane row is written, the pad with zeros.
// transpose: the pair read with its token axes swapped (the planes then hold a[k][i] at [i][k]: the incoming direction contracts in the
// outgoing one's form, cuBLAS's faster of the two - esm's trimul_native does the same); square grid only, and no t2 (it would be transposed)
// f8: the planes e4m3 (`ab` bytes; a bf16 pair and no t2), and a transposed read then on the square grid whatever n is
inline void triIn(const float* pair, const float* mask, const std::string& Tn, void* ab, half* t2, int n, int np, bool transpose = false, bool f8 = false) {
  if (transpose && (t2 || (!f8 && grid(n, np).nc == 64))) { fprintf(stderr, "triin90: a transposed read takes the square grid and no t2\n"); lfExit(1); }
  if (f8 && (t2 || !PAIR16)) { fprintf(stderr, "triin90: e4m3 planes take a bf16 pair and no t2\n"); lfExit(1); }
  static std::map<std::string, half*> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  half*& wp = packed[Tn];
  if (!wp) {
    wp = wpool<half>((size_t)NBLK * 64 * CZ);
    const size_t e = (size_t)NBLK * 64 * CZ;
    packK<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(TRI90_FH(Tn + "projection"), TRI90_FH(Tn + "gate"), TRI90_FH(Tn + "gatingLinear"), wp);
  }
  // (the e4m3 form is the default again: EF2_TRI_I8=1 is the s8 one. On targets that fold - 5CAJ over six seeds, the real
  // barnase-barstar pair 1BRS A:D over four, the gate's cases - e4m3 costs 0.07-0.46 of pLDDT against the exact arm (5CAJ 0.36,
  // A:D 0.07 below s8, 1qys 0.22, 6mrr-gol-sep3 0.46) at an unmoved RMSD, and the trunk is 9-12% faster to 512 residues (11.3 ->
  // 9.9 ms at 128, 36.9 -> 33.9 at 256, 144.6 -> 131.8 at 512, 608.6 -> 584.2 at 1,024). s8 had been the default for one day on
  // the evidence of two barnase chains folded as a pair (1BRS A:B, pLDDT 77: not a complex, and not a case that works) - a
  // fold that fails anyway is not what a default is chosen on: dev/ef2.md)
  static const bool i8 = getenv("EF2_TRI_I8") && atoi(getenv("EF2_TRI_I8"));
  // (f8 && !i8: the products e4m3 too - the blocks without the gating linear's, at the largest power-of-two scale that keeps them in range)
  static std::map<std::string, std::pair<uint8_t*, float>> packed8;
  static const bool hook8 = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
  (void)hook8;
  std::pair<uint8_t*, float>* w8 = nullptr;
  if (f8 && !i8) {
    w8 = &packed8[Tn];
    if (!w8->first) {
      const size_t e = (size_t)NAB * 64 * CZ;
      const float mx = absMaxH(wp, e);
      const float scale = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
      w8->first = wpool<uint8_t>(e); w8->second = scale;
      pack8K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(wp, w8->first, scale, e);
    }
  }
  static std::map<std::string, std::pair<uint8_t*, float*>> packed8s;
  static const bool hook8s = (FORGET_HOOKS.push_back([] { packed8s.clear(); }), true);
  (void)hook8s;
  std::pair<uint8_t*, float*>* w8s = nullptr;
  if (f8 && i8) {
    w8s = &packed8s[Tn];
    if (!w8s->first) {
      w8s->first = wpool<uint8_t>((size_t)NAB * 64 * CZ); w8s->second = wpool<float>((size_t)NAB * 64);
      pack8sK<<<(unsigned)((NAB * 64 + 7) / 8), 256, 0, STREAM>>>(wp, w8s->first, w8s->second, NAB * 64);
    }
  }
  using tc5a::map3;
  const Grid gd = f8 && transpose ? Grid{(uint64_t)n, (uint64_t)n, (uint64_t)np, (uint64_t)np} : grid(n, np);
  Params p;
  p.cinv = w8s ? w8s->second : nullptr;
  const bool z16 = PAIR16;
  const uint64_t es = z16 ? 2 : 4;
  const uint64_t sFast = transpose ? gd.nc * CZ * es : (uint64_t)CZ * es, sSlow = transpose ? (uint64_t)CZ * es : gd.nc * CZ * es;
  p.tm_z = map3p(z16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, pair, {(uint64_t)CZ, gd.nc, gd.nr}, {sFast, sSlow},
                 {(uint32_t)(128 / es), BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  if (f8) p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8s ? w8s->first : w8->first, {(uint64_t)CZ, (uint64_t)NAB * 64, 1}, {(uint64_t)CZ, (uint64_t)NAB * 64 * CZ},
                        {128, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  else p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp, {(uint64_t)CZ, (uint64_t)NBLK * 64, 1}, {(uint64_t)CZ * 2, (uint64_t)NBLK * 64 * CZ * 2},
                {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.inv = w8 ? 1.f / (16.f * w8->second) : 1.f;
  if (f8) p.tm_ab = map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, ab, {gd.pc, gd.pr, (uint64_t)2 * CZ}, {gd.pc, gd.pc * gd.pr}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
  else p.tm_ab = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {gd.pc, gd.pr, (uint64_t)2 * CZ}, {gd.pc * 2, gd.pc * gd.pr * 2}, {64, 1, 32}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_t2 = p.tm_ab;       // (with no t2 it is only prefetched, and driver 535 refuses to encode a null address)
  if (t2) p.tm_t2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, {(uint64_t)CZ, gd.pc, gd.pr}, {(uint64_t)CZ * 2, gd.pc * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mask = mask; p.mt = transpose; p.gamma = TRI90_F(Tn + "leftNormInputScale"); p.beta = TRI90_F(Tn + "leftNormInputOffset");
  p.nr = (int)gd.nr; p.nc = (int)gd.nc; p.tiles_j = (int)((gd.pc + BJ - 1) / BJ); p.num_tiles = (int)((gd.pr + BI - 1) / BI) * p.tiles_j; p.eps = 1e-5f;
  // (the FP8 planes' padding ROWS are not tiles: a job's first call zeroes the planes, and no call then runs the tiles whose
  // rows are all past n - it is whole waves of tiles over the SMs that cost, and at 261 residues those 25 tiles of 680 are
  // the sixth wave. EF2_TRI_ROWS=0 runs them as before)
  static const bool skipRows = !(getenv("EF2_TRI_ROWS") && !atoi(getenv("EF2_TRI_ROWS")));
  if (f8 && skipRows && gd.nr < gd.pr) {
    static std::set<std::tuple<const void*, int, int>> zeroed;
    static const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)ab, n, np)).second) CK(cudaMemsetAsync(ab, 0, (size_t)2 * CZ * gd.pr * gd.pc, STREAM));
    p.num_tiles = (int)((gd.nr + BI - 1) / BI) * p.tiles_j;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned grid = (unsigned)std::min(p.num_tiles, sms);
  auto launch = [&](auto kernel, int smem) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)smem, "tri90::triIn90K");
    kernel<<<grid, NTHR, smem, STREAM>>>(p);
  };
  const bool gate = t2 != nullptr;
#define T90_LAUNCH(M, Z, G) launch(triIn90K<M, Z, G>, smemOf<Z>())
  if (f8 && w8s) { if (mask) launch(triIn90W8K<true, true>, smemW8<true>()); else launch(triIn90W8K<false, true>, smemW8<true>()); }
  else if (f8) { if (mask) launch(triIn90W8K<true, false>, smemW8<false>()); else launch(triIn90W8K<false, false>, smemW8<false>()); }
  else if (z16) {
    if (gate) { if (mask) T90_LAUNCH(true, false, true); else T90_LAUNCH(false, false, true); }
    else { if (mask) T90_LAUNCH(true, false, false); else T90_LAUNCH(false, false, false); }
  } else {
    if (gate) { if (mask) T90_LAUNCH(true, true, true); else T90_LAUNCH(false, true, true); }
    else { if (mask) T90_LAUNCH(true, true, false); else T90_LAUNCH(false, true, false); }
  }
#undef T90_LAUNCH
}
}  // namespace tri90
