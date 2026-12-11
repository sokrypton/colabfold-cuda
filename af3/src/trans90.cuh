// trans90.cuh - the pair transition on Hopper (sm_90a), AF3's form at 128 channels for a bf16 pair:
//   x += W2 (silu(LN(x) W1a) * (LN(x) W1b)), hidden 512
// in one kernel, in place of fusedTransitionK (fusedtransition.cuh): persistent blocks of three warpgroups - one streaming the weight
// slices by TMA through a ring, two of 64 rows each. A 128-row tile is LayerNormed into a shared f16 tile (the K-major A operand; the
// raw rows kept beside it for the residual); per 64-wide slice of the hidden layer the two up-projections are wgmma products with
// both operands in shared memory, silu * gate is formed in registers - which ARE the next product's A fragments - and the down
// projection accumulates over the slices in registers (m64n128k16): the [rows, 512] hidden activation never leaves the multiprocessor.
// The form is ESMFold2's transIn90K (ef2/src/pair90.cuh, 256 channels and 1,024 hidden) at this model's widths.
// On a GH200 against fusedTransitionK (test_trans90, ms a call): 261^2 rows 0.075 / 0.108, 512^2 0.211 / 0.361, 1,024^2 0.780 / 1.370,
// the update's relRMS from a float64 reference the same 2.1e-2 (the bf16 pair's rounding). The staged rows' 16-byte pieces are swizzled
// by the row: laid 256 B apart unswizzled, a quad's eight rows shared a bank and the residual cost 0.025 ms of the 512^2 call.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <utility>

namespace tr90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TR90 1
#else
#define LF_TR90 0
#endif
constexpr int C = 128, I = 512, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
constexpr int SLOT = 16384, NSLOT = 5, NTHR = 384;
constexpr int X_B = BM * C * 2;                               // the f16 tile, two slabs of [128 rows][64 channels]: 32 KB; the raw tile the same
constexpr int SMEM = 2 * X_B + NSLOT * SLOT + 2 * C * 4 + 2 * NSLOT * 8 + 1024;
static_assert(SMEM <= 232448, "trans90 shared memory");

struct Params {
  CUtensorMap m1;            // W1 K-major f16 [2I (n)][C (k)]: dims {C, 2I, 1}, box {64, 64, 1}, 128B swizzle - or (W8) e4m3
                             // [I / 64 slices][64 a rows, 64 b rows][C (k)]: dims {C, 2I, 1}, box {128, 128, 1}
  CUtensorMap mx;            // the pair bf16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, 128B swizzle (the finished rows' store)
  CUtensorMap m2;            // W2 K-major f16 [C (n)][I (k)]: dims {I, C, 1}, box {64, 128, 1}, 128B swizzle
  __nv_bfloat16* x; const float* gamma; const float* beta;
  long long rows; int tiles; float eps;
  float inv;                 // W8: 1 / (16 x W1's scale)
  const float* b1; const float* b2;   // (MODE 2: the two biases)
};

#define TR90_DEVI __device__ __forceinline__
#if LF_TR90
TR90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TR90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
TR90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
TR90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TR90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TR90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
TR90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
TR90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
TR90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
TR90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
TR90_DEVI void barSync(int id) { __syncwarp(); asm volatile("bar.sync %0, 128;\n" :: "r"(id) : "memory"); }
template <int N> TR90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
TR90_DEVI void fenceR4(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
// K-major rows of 128 bytes under the 128B swizzle, 8-row groups 1,024 B apart
TR90_DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// D[64 x 64 f32] += A[64 x 16] B[16 x 64], both shared-memory descriptors given as (lo, hi) and an immediate byte offset each (one
// 64-bit descriptor a k-step cost ESMFold2's kernel 22%)
template <int OFFA, int OFFB>
TR90_DEVI void mmaSS(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
    "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
// D[64 x 128 f32] += A[64 x 16, registers] B[16 x 128, descriptor (lo, hi) + offset]
template <int OFF>
TR90_DEVI void mmaRS(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// D[64 x 128 f32] += A[64 x 32] B[32 x 128], e4m3, both shared-memory descriptors (lo, hi) and an immediate byte offset
template <int OFF>
TR90_DEVI void mmaSS8(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %68;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFF >> 4));
}
// a 128-deep chain: A this warpgroup's rows of the tile (slabs 16 KB apart), B a [64 n][128 k] slice (chunks 8 KB apart)
template <int... Is>
TR90_DEVI void chain_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mmaSS<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32>(acc, alo, ahi, blo, bhi), ...);
}
TR90_DEVI void chain(float (&acc)[32], uint64_t da, uint64_t db) {
  chain_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
TR90_DEVI uint32_t swz(uint32_t row, uint32_t colByte) { return row * 128u + ((((colByte >> 4) ^ (row & 7u)) << 4) | (colByte & 15u)); }
TR90_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
TR90_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TR90_DEVI uint32_t packH(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TR90_DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// silu(a) = a (1 + tanh(a / 2)) / 2: one special-function operation
TR90_DEVI float silu(float a) { float t; asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * a)); return a * fmaf(0.5f, t, 0.5f); }
#endif

// W8: the up-projections on e4m3 operands - the LayerNorm'd rows at x16 (a 128-byte row: one slab), W1 at a power-of-two scale, a
// slice's 64 a rows and 64 b rows one m64n128k32 product - at twice the tensor cores' rate; the down projection stays f16. The
// approximation the FP8 cards' transition makes (fp8kern.cuh's pairTransition8K)
// MODE 2: AlphaFold 2's transition - ONE up-projection of I columns, a bias and a ReLU where the others have a's SiLU times b, and
// a bias on the way out (p.b1 [I], p.b2 [C], read where they lie)
template <int MODE>
__global__ void __launch_bounds__(NTHR, 1) trans90K(const __grid_constant__ Params p) {
#if LF_TR90
  constexpr bool W8 = MODE == 1, RELU = MODE == 2;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sX = smem;                 // [2 slabs][128 rows][128 B] f16, swizzled rows
  uint8_t* sR = smem + X_B;           // [2 slabs][128 rows][128 B], swizzled as sX: the raw bf16 rows, then x + update
  uint8_t* sW = sR + X_B;
  float* sG = reinterpret_cast<float*>(sW + NSLOT * SLOT);
  float* sB = sG + C;
  uint64_t* wFull = reinterpret_cast<uint64_t*>(sB + C);
  uint64_t* wEmpty = wFull + NSLOT;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < C; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {                      // ---- the weights: W1a_j, W1b_j, W2_j for every slice of every tile
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (tid == 0) {
      constexpr int PER = (W8 || RELU) ? 2 : 3;
      const uint32_t total = (uint32_t)nIter * NHC * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % NSLOT; const uint32_t u = w / NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        barExpect(wFull + s, SLOT);
        const int j = (w / PER) % NHC, h = w % PER;
        const uint32_t dst = su(sW) + s * SLOT;
        if constexpr (W8) {
          if (h == 0) tma3(dst, &p.m1, wFull + s, 0, 128 * j);
          else tma3(dst, &p.m2, wFull + s, BH * j, 0);
        } else if constexpr (RELU) {
          if (h == 0) { tma3(dst, &p.m1, wFull + s, 0, BH * j); tma3(dst + 8192, &p.m1, wFull + s, 64, BH * j); }
          else tma3(dst, &p.m2, wFull + s, BH * j, 0);
        } else {
          if (h < 2) { tma3(dst, &p.m1, wFull + s, 0, h * I + BH * j); tma3(dst + 8192, &p.m1, wFull + s, 64, h * I + BH * j); }
          else tma3(dst, &p.m2, wFull + s, BH * j, 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = wg - 1, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sXu = su(sX), sWu = su(sW);
  const uint64_t dxa = desc(sXu + (uint32_t)(cw * 8192));
  const int l16 = lane & 15, half_ = lane >> 4;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * l16 + e]; bt[e] = sB[8 * l16 + e]; }
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * BM;
    // the next tile's rows into L2 now, so their LayerNorm (a tile from now) reads L2 rather than DRAM
    if (cw == 0 && wiw == 0 && lane == 0) {
      const long long nrow0 = row0 + (long long)gridDim.x * BM;
      if (nrow0 < p.rows) {
        const long long rows = (p.rows - nrow0) < BM ? (p.rows - nrow0) : BM;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p.x + nrow0 * C), "r"((uint32_t)(rows * C * 2)) : "memory");
      }
    }
    // ---- LayerNorm of this warp's 16 rows, two a pass (a half-warp a row, 8 channels a lane), every row's load in flight at once
    {
      uint4 raw[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const long long row = row0 + 64 * cw + 16 * wiw + 2 * u + half_;
        raw[u] = row < p.rows ? *reinterpret_cast<const uint4*>(p.x + row * C + 8 * l16) : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint4 x = raw[u];
        float v[8] = {bflo(x.x), bfhi(x.x), bflo(x.y), bfhi(x.y), bflo(x.z), bfhi(x.z), bflo(x.w), bfhi(x.w)};
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) s += v[e];
#pragma unroll
        for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mean = s * (1.f / C);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float r = rsqrtf(ss * (1.f / C) + p.eps);
        const uint32_t trow = 64 * cw + 16 * wiw + 2 * u + half_;      // channels 8 l16 .. +7: slab l16 / 8, 16-byte piece l16 % 8
        if constexpr (W8) {              // (e4m3 at x16: this lane's 8 channels are 8 bytes of the row's 128)
          const float r16 = 16.f * r;
          auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
          uint2 h8;
          h8.x = e2(fmaf((v[0] - mean) * r16, gm[0], 16.f * bt[0]), fmaf((v[1] - mean) * r16, gm[1], 16.f * bt[1])) |
                 (e2(fmaf((v[2] - mean) * r16, gm[2], 16.f * bt[2]), fmaf((v[3] - mean) * r16, gm[3], 16.f * bt[3])) << 16);
          h8.y = e2(fmaf((v[4] - mean) * r16, gm[4], 16.f * bt[4]), fmaf((v[5] - mean) * r16, gm[5], 16.f * bt[5])) |
                 (e2(fmaf((v[6] - mean) * r16, gm[6], 16.f * bt[6]), fmaf((v[7] - mean) * r16, gm[7], 16.f * bt[7])) << 16);
          *reinterpret_cast<uint2*>(sX + swz(trow, (uint32_t)((l16 >> 1) * 16)) + (l16 & 1) * 8) = h8;
        } else {
        uint4 h;
        h.x = packH(fmaf((v[0] - mean) * r, gm[0], bt[0]), fmaf((v[1] - mean) * r, gm[1], bt[1]));
        h.y = packH(fmaf((v[2] - mean) * r, gm[2], bt[2]), fmaf((v[3] - mean) * r, gm[3], bt[3]));
        h.z = packH(fmaf((v[4] - mean) * r, gm[4], bt[4]), fmaf((v[5] - mean) * r, gm[5], bt[5]));
        h.w = packH(fmaf((v[6] - mean) * r, gm[6], bt[6]), fmaf((v[7] - mean) * r, gm[7], bt[7]));
        *reinterpret_cast<uint4*>(sX + (l16 >> 3) * 16384 + swz(trow, (uint32_t)((l16 & 7) * 16))) = h;
        }
        *reinterpret_cast<uint4*>(sR + (l16 >> 3) * 16384 + swz(trow, (uint32_t)((l16 & 7) * 16))) = x;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // the tile's writes before the wgmma's reads of them
    barSync(1 + cw);
    float out[64], a[32], b[32];
#pragma unroll
    for (int e = 0; e < 64; ++e) out[e] = 0.f;           // (every accumulator defined before the pipeline, never inside it: ptxas
    fenceF(out);                                          //  serialises every wgmma of a kernel that does)
    if constexpr (W8) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % NSLOT, s2 = (w + 1) % NSLOT;
        float ab[64];
#pragma unroll
        for (int e = 0; e < 64; ++e) ab[e] = 0.f;
        fenceF(ab);
        barWait(wFull + s1, (w / NSLOT) & 1);
        wgFence();
        {
          const uint64_t d1 = desc(sWu + s1 * SLOT);
          const uint32_t alo = (uint32_t)dxa, ahi = (uint32_t)(dxa >> 32), blo = (uint32_t)d1, bhi = (uint32_t)(d1 >> 32);
          mmaSS8<0>(ab, alo, ahi, blo, bhi); mmaSS8<32>(ab, alo, ahi, blo, bhi); mmaSS8<64>(ab, alo, ahi, blo, bhi); mmaSS8<96>(ab, alo, ahi, blo, bhi);
        }
        wgCommit();
        wgWait0();                                          // the slice's a and b retired (and the previous slice's down projection)
        fenceF(ab);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % NSLOT); }
        // silu * gate as the m64k64 A fragment (columns 8 nb + 2 q of the product are a's, those + 64 b's)
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          auto hv = [&](int c, int e) { return silu(ab[4 * c + e] * p.inv) * (ab[4 * (c + 8) + e] * p.inv); };
          hf[s][0] = packH(hv(c0, 0), hv(c0, 1)); hf[s][1] = packH(hv(c0, 2), hv(c0, 3));
          hf[s][2] = packH(hv(c1, 0), hv(c1, 1)); hf[s][3] = packH(hv(c1, 2), hv(c1, 3));
        }
        barWait(wFull + s2, ((w + 1) / NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s2 * SLOT);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          mmaRS<0>(out, hf[0], lo, hi); mmaRS<32>(out, hf[1], lo, hi); mmaRS<64>(out, hf[2], lo, hi); mmaRS<96>(out, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else if constexpr (RELU) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % NSLOT, s2 = (w + 1) % NSLOT;
#pragma unroll
        for (int e = 0; e < 32; ++e) a[e] = 0.f;
        fenceF(a);
        barWait(wFull + s1, (w / NSLOT) & 1);
        wgFence();
        chain(a, dxa, desc(sWu + s1 * SLOT));
        wgCommit();
        wgWait0();                                          // the slice's hidden rows retired (and the previous slice's down projection)
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % NSLOT); }
        // relu(a + b1) as the m64k64 A fragment (element 4 c + e: row g or g + 8, hidden column 8 c + 2 q + (e & 1) of the slice)
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + BH * j + 8 * c0 + 2 * q)), u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + BH * j + 8 * c1 + 2 * q));
          hf[s][0] = packH(fmaxf(a[4 * c0 + 0] + u0.x, 0.f), fmaxf(a[4 * c0 + 1] + u0.y, 0.f));
          hf[s][1] = packH(fmaxf(a[4 * c0 + 2] + u0.x, 0.f), fmaxf(a[4 * c0 + 3] + u0.y, 0.f));
          hf[s][2] = packH(fmaxf(a[4 * c1 + 0] + u1.x, 0.f), fmaxf(a[4 * c1 + 1] + u1.y, 0.f));
          hf[s][3] = packH(fmaxf(a[4 * c1 + 2] + u1.x, 0.f), fmaxf(a[4 * c1 + 3] + u1.y, 0.f));
        }
        barWait(wFull + s2, ((w + 1) / NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s2 * SLOT);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          mmaRS<0>(out, hf[0], lo, hi); mmaRS<32>(out, hf[1], lo, hi); mmaRS<64>(out, hf[2], lo, hi); mmaRS<96>(out, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else {
#pragma unroll 1
    for (int j = 0; j < NHC; ++j, w += 3) {
      const int s1 = w % NSLOT, s2 = (w + 1) % NSLOT, s3 = (w + 2) % NSLOT;
#pragma unroll
      for (int e = 0; e < 32; ++e) { a[e] = 0.f; b[e] = 0.f; }
      fenceF(a); fenceF(b);
      barWait(wFull + s1, (w / NSLOT) & 1);
      wgFence();
      chain(a, dxa, desc(sWu + s1 * SLOT));
      wgCommit();                                         // (a's chain its own group: silu(a) runs under b's)
      barWait(wFull + s2, ((w + 1) / NSLOT) & 1);
      wgFence();
      chain(b, dxa, desc(sWu + s2 * SLOT));
      wgCommit();
      wgWait1();                                          // a retired (and the previous slice's down projection before it)
      fenceF(a);
      __syncwarp();
      if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % NSLOT); }
      float sl[32];
#pragma unroll
      for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
      wgWait0();
      fenceF(b);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + s2);
      // silu * gate as the m64k64 A fragment: k-step s holds hidden columns 16 s .. 16 s + 15 of the slice
      uint32_t hf[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        hf[s][0] = packH(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
        hf[s][1] = packH(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
        hf[s][2] = packH(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
        hf[s][3] = packH(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
      }
      barWait(wFull + s3, ((w + 2) / NSLOT) & 1);
      wgFence();
      {
        const uint64_t d3 = desc(sWu + s3 * SLOT);
        const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
        mmaRS<0>(out, hf[0], lo, hi); mmaRS<32>(out, hf[1], lo, hi); mmaRS<64>(out, hf[2], lo, hi); mmaRS<96>(out, hf[3], lo, hi);
      }
      wgCommit();
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
    }
    }
    wgWait0();
    fenceF(out);
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % NSLOT);
    // ---- the residual into the raw rows in shared memory (this thread rows g and g + 8, columns 8 nb + 2 q and one more; the rows'
    //      16-byte pieces swizzled as TMA's 128B mode has them, so the 4-byte updates spread over every bank), then this
    //      warpgroup's 64 finished rows stored by TMA, a 64-channel half a store
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t trow = 64 * cw + 16 * wiw + g;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sR + (nb >> 3) * 16384 + swz(trow, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      float2 b2 = make_float2(0.f, 0.f);
      if constexpr (RELU) b2 = __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * q));
      *r0 = packB(bflo(x0) + (out[4 * nb] + b2.x), bfhi(x0) + (out[4 * nb + 1] + b2.y));
      *r1 = packB(bflo(x1) + (out[4 * nb + 2] + b2.x), bfhi(x1) + (out[4 * nb + 3] + b2.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (wiw == 0 && lane == 0) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mx), "r"(su(sR) + (uint32_t)(sl * 16384 + cw * 8192)), "r"(64 * sl), "r"((int)(row0 + 64 * cw)), "r"(0) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");     // (read before the next tile's rows are laid over them)
    }
    barSync(1 + cw);
  }
  if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// where it runs: a compute capability 9.0 card in a build that holds the kernel, a bf16 pair at AF3's widths, enough rows to fill
// the persistent blocks
inline bool use(bool pair16, size_t rows, int Cin, int Iin) {
  static const bool hopper = hopperKernels();
  return hopper && pair16 && Cin == C && Iin == I && rows >= (size_t)h90Min() * h90Min();
}
// W1 for the e4m3 up-projection: [I / 64 slices][64 a rows, then their 64 b rows][C (k)], at the largest power-of-two scale that keeps
// it in range - made once a weight
__global__ void packW1e4K(const half* __restrict__ w1t, uint8_t* __restrict__ out, float scale) {      // w1t: K-major [2I][C]
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 2 * I * C) return;
  const int k = e % C, r = (e / C) % 128, j = e / (C * 128);
  const __nv_fp8_e4m3 v(__half2float(w1t[(size_t)(r < 64 ? j * 64 + r : I + j * 64 + (r - 64)) * C + k]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
inline std::pair<const uint8_t*, float> w1e4(const half* W1) {
  static LF_TLS std::map<const half*, std::pair<uint8_t*, float>> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v.first, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(W1);
  if (it != made.end()) return { it->second.first, it->second.second };
  const half* w1t = ptc::kMajor(W1, C, 2 * I);
  std::vector<half> h((size_t)2 * I * C);
  CK(cudaMemcpyAsync(h.data(), w1t, h.size() * 2, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  float mx = 0.f; for (half v : h) mx = std::max(mx, fabsf(__half2float(v)));
  const float scale = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
  uint8_t* d; CK(cudaMalloc(&d, (size_t)2 * I * C));
  packW1e4K<<<(2 * I * C + 255) / 256, 256, 0, STREAM>>>(w1t, d, scale);
  made[W1] = { d, scale };
  return { d, scale };
}
// fusedTransitionRaw's AF3 form (C 128, I 512, SwiGLU, no biases) for a bf16 pair: true where it ran.
// (Tried and not taken: a slice's a and b as ONE m64n128 product, W1 packed for it - 0.235 against 0.210 ms a call at 512^2 rows, 0.883
// against 0.780 at 1,024^2. Two chains let silu(a) run under b's; one product waits for both.)
// f8: the up-projections e4m3 - test_trans90's arm, NOT the fold's: on a GH200 0.181 against 0.211 ms a call at 512^2 rows and 0.668
// against 0.781 at 1,024^2 (6 and 23 ms of those folds, 0.8%), for an update 5.8e-2 from a float64 reference where the f16 form's
// is 2.1e-2 - too little for what it costs at this width (ESMFold2's 256-channel input kernel takes the same trade for 9% of its trunk)
inline bool run(bool pair16, float* x, size_t rows, int Cin, int Iin, const float* lnScale, const float* lnOffset, const half* W1, const half* W2,
                bool f8 = false) {
  if (!use(pair16, rows, Cin, Iin)) return false;
  const bool w8 = f8;
  Params p;
  if (w8) {
    const auto w = w1e4(W1);
    p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w.first, { (uint64_t)C, (uint64_t)2 * I, 1 }, { (uint64_t)C, (uint64_t)2 * I * C }, { 128, 128, 1 },
                      CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv = 1.f / (16.f * w.second);
  } else {
    p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W1, C, 2 * I), { (uint64_t)C, (uint64_t)2 * I, 1 }, { (uint64_t)C * 2, (uint64_t)2 * I * C * 2 },
                      { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv = 1.f;
  }
  p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W2, I, C), { (uint64_t)I, (uint64_t)C, 1 }, { (uint64_t)I * 2, (uint64_t)C * I * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = reinterpret_cast<__nv_bfloat16*>(x); p.gamma = lnScale; p.beta = lnOffset;
  p.rows = (long long)rows; p.tiles = (int)((rows + BM - 1) / BM); p.eps = 1e-5f;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  auto launch = [&](auto kern, bool& attr) {
    if (!attr) { smemAttrNamed(kern, (size_t)SMEM, "tr90::trans90K"); attr = true; }
    kern<<<(unsigned)std::min(p.tiles, sms), NTHR, SMEM, STREAM>>>(p);
  };
  static LF_TLS bool attr8 = false, attr16 = false;
  if (w8) launch(trans90K<1>, attr8); else launch(trans90K<0>, attr16);
  return true;
}
// AlphaFold 2's: x += relu(LN(x) W1 + b1) W2 + b2, W1 [C][I] and W2 [I][C] f16 row-major
inline bool runRelu(bool pair16, float* x, size_t rows, int Cin, int Iin, const float* lnScale, const float* lnOffset, const half* W1, const half* W2,
                    const float* b1, const float* b2) {
  if (!use(pair16, rows, Cin, Iin) || !b1 || !b2) return false;
  Params p;
  p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W1, C, I), { (uint64_t)C, (uint64_t)I, 1 }, { (uint64_t)C * 2, (uint64_t)I * C * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W2, I, C), { (uint64_t)I, (uint64_t)C, 1 }, { (uint64_t)I * 2, (uint64_t)C * I * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = reinterpret_cast<__nv_bfloat16*>(x); p.gamma = lnScale; p.beta = lnOffset; p.inv = 1.f; p.b1 = b1; p.b2 = b2;
  p.rows = (long long)rows; p.tiles = (int)((rows + BM - 1) / BM); p.eps = 1e-5f;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((trans90K<2>), (size_t)SMEM, "tr90::trans90K"); attr = true; }
  trans90K<2><<<(unsigned)std::min(p.tiles, sms), NTHR, SMEM, STREAM>>>(p);
  return true;
}
}  // namespace tr90
