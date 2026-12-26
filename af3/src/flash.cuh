// Grid attention kernels. q, k, v and the gate come from one fused projection,
// [rows of the chunk][query or key position][4W] with W = heads * D, roles in that order.
// Output: the gated attention [row][position][W] in T.
//
//   flashGridHalf<D, WARPS>   f16 tensor cores (mma.sync m16n8k16), FlashAttention-2: S, P and O
//                             in registers, cp.async double-buffered K/V/bias tiles, ldmatrix
//                             (.trans for V), scores in the log2 domain (Q carries
//                             scale*log2e, the bias log2e).
//   flashGridF32<D>           the precise path: one thread a query, f32 throughout.
#pragma once
#include "common.cuh"
#include <cstdint>
#include "fg2rl2.h"
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89) && defined(LF_AF3_MAIN_TU)
template <class OT, bool NOGATE = false>
inline bool flashGrid2RL2Sm12Try(const half* qkvg, const half* bias, int stride, OT* out,
                                 int n, int heads, size_t rows, float scale, const float* qBias,
                                 size_t rs, size_t ps, size_t ors, size_t ops, int sw) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) return false;
  else {
    const int cc = ccOf();
    if (!((LF_FG2R_L2_SM12 && cc == 120) || (LF_FG2R_L2_SM89 && cc == 89)) || rows == 0 || n <= 0 || heads <= 0 || !bias || !qkvg || !out) return false;
    // Locked RTX 4090 (--no-fp8): L=400 -0.26%, L=600 +1.94%, L=800 +4.41%, L=1000 +4.65%, L=1400 +5.72%
    if (cc == 89 && n < 512) return false;
    const size_t blks = (size_t)((n + fg2rl2::BQ - 1) / fg2rl2::BQ) * ((rows + fg2rl2::RR - 1) / fg2rl2::RR) * (size_t)heads;
    if (blks < 256) return false;
    if ((stride & 7) != 0 || ((rs | ps | ors | ops) & 7) != 0) return false;
    if (((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) return false;
    if (!fitsSmem(fg2rl2::SMEM)) return false;
    static LF_TLS int state = -1;
    if (state < 0) {
      if (capturingNow()) return false;
      state = fg2rl2::ready(cc) ? 1 : 0;
    }
    if (!state) return false;
    if constexpr (std::is_same_v<OT, half>)
      fg2rl2::launchHalf(NOGATE, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, STREAM);
    else
      fg2rl2::launchBf16(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, STREAM);
    return true;
  }
}
#endif

constexpr float LOG2E = 1.4426950408889634f;
// every token real (the batch's sequence mask all ones), so attention masks are all ones too and
// the flash kernels can skip them; set from the batch
inline LF_TLS bool MASK_ALL_ONES = false;
#ifndef LF_GATE_OUT_SM12
#define LF_GATE_OUT_SM12 1
#endif
#ifndef LF_GATE_OUT_SM89
#define LF_GATE_OUT_SM89 0
#endif
#if LF_GATE_OUT_SM12
// GATE_OUT on GeForce Blackwell (sm_120 / sm_121), Hopper's fl90::GATE_OUT contract on these kernels: the caller arms `want`
// for a chunk (gridAttention, pairtrack.cuh); gridInK then writes no gate quarter and says so (`in`, leaving what the gate is
// made of); flash8, flash8hSm12K or flashGrid2R then read no gate and leave O ungated (`att`); and gridOutGK
// (fusedtriangle.cuh) makes the gate from the pair rows it already reads for the residual and applies it ahead of the output
// product (`out`). A kernel without the form leaves its flag down, and the caller checks the chain is whole.
// -DLF_GATE_OUT_SM12=0: none of it compiled
namespace go12 {
struct GateOut12 {
  bool want = false, in = false, att = false, out = false;
  const half* Wq = nullptr;                                     // the fused q/k/v/gate weight [C][4C], the gate's columns from 3C
  const float* gamma = nullptr; const float* beta = nullptr;    // the attention's input LayerNorm
  const float* qb = nullptr;                                    // the gate's bias (gatingQueryBias), or none
};
inline LF_TLS GateOut12 GATE_OUT12;
inline bool on() { return ccOf() == 120 || ccOf() == 121 || (LF_GATE_OUT_SM89 && ccOf() == 89); }
}
#endif

// Turing (sm_75, a T4) has no m16n8k16 and no cp.async: there the MMA is two m16n8k8 over the same
// fragments (a0 a1 / b0 the first eight k, a2 a3 / b1 the second - the accumulation order the k16
// instruction uses), and a copy is a 16-byte load and shared store (the kernels' barriers already
// order it: commit and wait become nothing)
// Volta (sm_70, a V100) has neither m16n8k8 nor ldmatrix: the m16n8k8 below is computed from the operand fragments by
// warp shuffles (each thread gathers its two rows of A from its own quad and its two columns of B from the quads that
// hold them, f32 sums) - the same fragments and results as the instruction, without the tensor cores. Not inlined:
// a call each, where inlined into the unrolled kernels the device code grew ~50x and cicc ran past 35 minutes
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
__device__ __noinline__ void mma1688Emu(float* acc, uint32_t a0, uint32_t a1, uint32_t b) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint32_t ar0 = __shfl_sync(~0u, a0, g * 4 + s), ar1 = __shfl_sync(~0u, a1, g * 4 + s);
    uint32_t bc0 = __shfl_sync(~0u, b, (2 * t) * 4 + s), bc1 = __shfl_sync(~0u, b, (2 * t + 1) * 4 + s);
    float2 x0 = __half22float2(*reinterpret_cast<__half2*>(&ar0)), x1 = __half22float2(*reinterpret_cast<__half2*>(&ar1));
    float2 y0 = __half22float2(*reinterpret_cast<__half2*>(&bc0)), y1 = __half22float2(*reinterpret_cast<__half2*>(&bc1));
    acc[0] = fmaf(x0.x, y0.x, fmaf(x0.y, y0.y, acc[0])); acc[1] = fmaf(x0.x, y1.x, fmaf(x0.y, y1.y, acc[1]));
    acc[2] = fmaf(x1.x, y0.x, fmaf(x1.y, y0.y, acc[2])); acc[3] = fmaf(x1.x, y1.x, fmaf(x1.y, y1.y, acc[3]));
  }
}
__device__ __noinline__ void mma1688hEmu(uint32_t* d, uint32_t a0, uint32_t a1, uint32_t b) {
  float2 r0 = __half22float2(*reinterpret_cast<__half2*>(&d[0])), r1 = __half22float2(*reinterpret_cast<__half2*>(&d[1]));
  float acc[4] = {r0.x, r0.y, r1.x, r1.y};
  mma1688Emu(acc, a0, a1, b);
  __half2 h0 = __floats2half2_rn(acc[0], acc[1]), h1 = __floats2half2_rn(acc[2], acc[3]);
  d[0] = *reinterpret_cast<uint32_t*>(&h0); d[1] = *reinterpret_cast<uint32_t*>(&h1);
}
#endif
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ < 750
  mma1688Emu(d, a[0], a[1], b0); mma1688Emu(d, a[2], a[3], b1);
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
// row sums only (column 0 of m16n8k16): columns 1..7 are identical when B is all ones, so d1 and d3 need not live across tiles
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float d1, d3;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  float d[4] = {d0, 0.f, d2, 0.f};
  mma16816(d, a, b0, b1);
  d0 = d[0]; d2 = d[2];
#endif
}
// the same with an f16 accumulator (two half2 registers: row g, row g + 8) - flashGrid2R's scores
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ < 750
  mma1688hEmu(d, a[0], a[1], b0); mma1688hEmu(d, a[2], a[3], b1);
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
// m16n8k8 with an f16 accumulator (an 8-wide head's Q K^T)
__device__ __forceinline__ void mma1688h(uint32_t* d, uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  mma1688hEmu(d, a0, a1, b);
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(a1), "r"(b));
#endif
}
__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
// every one of these carries a "memory" clobber: without it the compiler takes cp.async, the group wait and
// ldmatrix for instructions that touch no memory and may schedule an ldmatrix ahead of the wait or the
// barrier that makes the tile it reads complete - a race that a neighbouring plain shared load had been
// pinning in place (found when a form of the grid kernel without its bias loads came out nondeterministic)
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
// sm_75 has no cp.async: cpAsync16 there is a load and a store, so a kernel "prefetching" its next stage
// blocks on it right where it meant to overlap. A kernel that cares loads the next stage into registers
// before its compute (RegStage::load) and stores it into the idle stage after (store) - LF_REG_STAGES
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define LF_REG_STAGES 1
#else
#define LF_REG_STAGES 0
#endif
// LF_SM_SMEM: the shared memory one SM holds on the architecture this pass compiles for (CUDA's table of compute
// capabilities); 0 in the host pass, which does not read __launch_bounds__
#if !defined(__CUDA_ARCH__)
#define LF_SM_SMEM 0
#elif __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 870
#define LF_SM_SMEM (164 << 10)
#elif __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030
#define LF_SM_SMEM (228 << 10)
#elif __CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 720
#define LF_SM_SMEM (96 << 10)
#elif __CUDA_ARCH__ == 750
#define LF_SM_SMEM (64 << 10)
#else                                                    // 86, 89, 120, 121
#define LF_SM_SMEM (100 << 10)
#endif
// a __launch_bounds__ minimum of `want` blocks an SM, no more than shared memory seats at `smem` bytes a block (and the
// 1 KB the driver reserves a block). A minimum the SM cannot seat buys no occupancy and still caps the registers at
// 64 K / (want x threads): on the RTX PRO 6000's 100 KB, triIn256K's four at 34.8 KB a block (two seat) held it to 128
// registers with 8-24 bytes spilled - 1,145 us a launch at 988 tokens against 1,105 without.
constexpr int fitBlocks(int want, size_t smem) {
  const int seated = LF_SM_SMEM ? (int)((size_t)LF_SM_SMEM / (smem + 1024)) : want;
  return seated < 1 ? 1 : seated < want ? seated : want;
}
template <int N> struct RegStage {
  uint4 v[N];
  __device__ __forceinline__ void load(int i, const void* src) { v[i] = *reinterpret_cast<const uint4*>(src); }
  __device__ __forceinline__ void store(int i, void* dst) const { *reinterpret_cast<uint4*>(dst) = v[i]; }
};
__device__ __forceinline__ void cpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void cpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
__device__ __noinline__ void ldsm2Emu(uint32_t* r, uint32_t a) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    uint32_t row = __shfl_sync(~0u, a, 8 * m + (lane >> 2)) + (lane & 3) * 4;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r[m]) : "r"(row) : "memory");
  }
}
__device__ __noinline__ void ldsm4Emu(uint32_t* r, uint32_t a) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint32_t row = __shfl_sync(~0u, a, 8 * m + (lane >> 2)) + (lane & 3) * 4;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r[m]) : "r"(row) : "memory");
  }
}
__device__ __noinline__ void ldsm4tEmu(uint32_t* r, uint32_t a) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint32_t r0 = __shfl_sync(~0u, a, 8 * m + 2 * (lane & 3)) + (lane >> 2) * 2;
    uint32_t r1 = __shfl_sync(~0u, a, 8 * m + 2 * (lane & 3) + 1) + (lane >> 2) * 2;
    unsigned short lo, hi;
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(lo) : "r"(r0) : "memory");
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(hi) : "r"(r1) : "memory");
    r[m] = (uint32_t)lo | ((uint32_t)hi << 16);
  }
}
#endif
// (Volta: the rows' addresses shuffled from the lanes that name them, then 32-bit shared loads - or, transposed, two
// 16-bit loads from consecutive rows - giving each thread the registers ldmatrix gives it)
__device__ __forceinline__ void ldsm2(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  ldsm2Emu(r, a);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  ldsm4Emu(r, a);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  ldsm4tEmu(r, a);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#endif
}

constexpr int FA_BK = 64;
template <int D> __host__ __device__ constexpr int fa2Ldk() { return D == 32 || D == 8 ? D : D + 8; }
template <int D> __device__ __forceinline__ int fa2Kv(int r, int c) {
  if constexpr (D == 32) return r * D + (c ^ (((r >> 1) & 3) << 3));
  else if constexpr (D == 8) return r * 8 + c;
  else return r * (D + 8) + c;
}
template <int D, int WARPS, int BK = FA_BK, bool KEYMASK = true> __host__ __device__ constexpr size_t faStage() {
  return (size_t)2 * BK * fa2Ldk<D>() * 2 + (size_t)(16 * WARPS) * (BK + 8) * 2 + (KEYMASK ? BK * 4 : 0);
}

// eight f16 as eight e4m3, saturating (an FP8 card's device code only: elsewhere no caller launches the form)
__device__ inline uint2 e4m3Pack8(const uint4 h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  auto e2 = [](uint32_t x) -> uint32_t {
    __half2_raw r; r.x = (unsigned short)(x & 0xFFFFu); r.y = (unsigned short)(x >> 16);
    return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
  };
  return make_uint2(e2(h.x) | (e2(h.y) << 16), e2(h.z) | (e2(h.w) << 16));
#else
  return make_uint2(0u, 0u);
#endif
}

// mask[r * n + j] (rows) or mask[j * n + r] (columns): the KEY's mask, the pair mask
// transposed for the column direction; -1e9 where it is zero. MASKED false: every key is real
// (a protein with no padding - the mask is all ones), so no mask is loaded or added and only the
// last tile masks the keys past n (3-7% of this kernel).
// (two exponentials in f16 - ONE PTX instruction, TWO SFU ones on sm_80: MUFU.EX2.F16 on each half)
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750                     // (Volta: no f16 ex2 - two f32 ones)
  float2 v = __half22float2(*reinterpret_cast<__half2*>(&x));
  __half2 h = __floats2half2_rn(exp2f(v.x), exp2f(v.y));
  return *reinterpret_cast<uint32_t*>(&h);
#else
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
#endif
}
constexpr uint32_t ONES_H2 = 0x3C003C00u;      // half2(1, 1)
// REG: the next key tile staged in REGISTERS while this one is computed, then stored into the one shared
// buffer - for a device without cp.async (a T4), where the double buffer's "async" copies are synchronous
// loads that stall the warp before every tile, and its two stages (39 KB at D 32) let one block an SM fit
// in a T4's 64 KB. The same arithmetic in the same order: the output is identical.
// STRIDED: rows and positions at arbitrary strides (elements) - an attention ACROSS a tensor's leading axis
// (an MSA's columns, the triangle's ending node) read where the tensor lies rather than from a transposed
// copy; af2 runs it. Without it the addressing is the dense [rows][positions][4W] layout's, in the
// same 32-bit arithmetic as always (the strides would cost registers the dense form has none to spare).
template <int D, int WARPS, bool MASKED = true, int BK = FA_BK, bool REG = false,
          int MINB = (D == 48 && WARPS == 4 && BK == 48 && !REG) ? 4 : 1, bool STRIDED = false, bool OUT8 = false>
__global__ void __launch_bounds__(WARPS * 32, MINB) flashGridHalf(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, const float* __restrict__ mask, half* __restrict__ out, int n, int heads, size_t r0, bool tr, float scale,
    const float* qBias, size_t rowStride = 0, size_t posStride = 0, size_t outRowStride = 0, size_t outPosStride = 0,
    int qlo = 0, int qhi = 0, int biasRows = 0) {
  // [qlo, qhi): the queries this launch computes (qhi 0: all n) - several GPUs, each its own query rows; biasRows: the
  // rows a head's bias plane holds (0: n), its first being query qlo's
  constexpr int BQ = 16 * WARPS, LDK = fa2Ldk<D>(), LDB = BK + 8, NT = WARPS * 32;
  static_assert(BK % 16 == 0, "a key tile is whole k16 steps of the PV product");
  constexpr size_t STAGE = faStage<D, WARPS, BK, MASKED || STRIDED || D != 48 || WARPS != 8>();      // (8 warps: tokWide12's, no room for a mask it does not read)
  extern __shared__ __align__(16) unsigned char smem[];
  auto Kst = [&](int s) { return (half*)(smem + s * STAGE); };
  auto Vst = [&](int s) { return Kst(s) + BK * LDK; };
  auto Bst = [&](int s) { return Vst(s) + BK * LDK; };
  auto Mst = [&](int s) { return (float*)(Bst(s) + BQ * LDB); };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  // the head is the SLOWEST index: CTAs run in roughly linear order, so all rows of one head pass
  // before the next head starts and the pair bias they share is one head's (n x n f16) rather than
  // every head's - at 2088 tokens all four heads' bias is 35 MB against a 40 MB L2
  const size_t rowsHere = gridDim.y / heads;
  size_t b = blockIdx.y; int h = (int)(b / rowsHere); size_t rl = b % rowsHere, r = r0 + rl;
  const int Wd = heads * D, W4 = 4 * Wd;
  // a position's offset in q, k, v and the gate, and an output row's
  auto pos = [&](auto i) { if constexpr (STRIDED) return (size_t)i * posStride; else return i * W4; };
  auto outAt = [&](int i) -> size_t {
    if constexpr (STRIDED) return rl * outRowStride + (size_t)i * outPosStride + h * D;
    else return (rl * n + i) * Wd + h * D;
  };
  const half* base = qkvg + (STRIDED ? rl * rowStride : rl * (size_t)n * W4) + h * D;
  const int QN = qhi ? qhi : n;
  int q0 = qlo + blockIdx.x * BQ;
  const bool warpLive = q0 + warp * 16 < QN;
  // the loads, with compile-time trip counts and 32-bit offsets: written as a strided loop from
  // threadIdx.x the compiler could not unroll it, and the per-tile index arithmetic was ~800
  // integer instructions a thread against 36 tensor-core MMAs
  constexpr int KV_CHUNKS = BK * (D / 8), B_CHUNKS = BQ * (BK / 8);
  static_assert(B_CHUNKS % NT == 0, "a bias tile is a whole number of chunks a thread");
  const half* biasHead = bias + (size_t)h * (biasRows ? biasRows : n) * biasStride - (size_t)qlo * biasStride;
  // per-thread running pointers, advanced by a constant each tile (the bounds matter only on the
  // last tile, which the `last` flag takes through the checked path)
  constexpr int KV_PER = (KV_CHUNKS + NT - 1) / NT, B_PER = B_CHUNKS / NT;
  const half* kvCur[KV_PER]; int kvMeta[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    int u = k * NT + threadIdx.x, jj = u / (D / 8), c = (u % (D / 8)) * 8;
    int kj = (KV_CHUNKS % NT == 0 || u < KV_CHUNKS) ? jj : 0x7FFF;
    kvMeta[k] = fa2Kv<D>(jj, c) | (kj << 16);
    kvCur[k] = base + pos(jj) + Wd + c;
  }
  const half* bCur[B_PER]; int bMeta[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    int u = k * NT + threadIdx.x, qi = u / (BK / 8), c = (u % (BK / 8)) * 8, i = q0 + qi;
    bMeta[k] = (qi * LDB + c) | ((i < QN ? c : 0x7FFF) << 16);
    bCur[k] = biasHead + (size_t)(i < QN ? i : qlo) * biasStride + c;
  }
  const size_t kvStep = pos(BK);
  auto issue = [&](int j0, int st) {
    half *K = Kst(st), *V = Vst(st), *B = Bst(st);
    bool last = j0 + BK > n;
    if (!last) {
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if (k + 1 < KV_PER || KV_CHUNKS % NT == 0 || (kvMeta[k] >> 16) < 0x7FFF) {
          cpAsync16(K + (kvMeta[k] & 0xFFFF), kvCur[k], true);
          cpAsync16(V + (kvMeta[k] & 0xFFFF), kvCur[k] + Wd, true);
        }
        kvCur[k] += kvStep;
      }
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        cpAsync16(B + (bMeta[k] & 0xFFFF), bCur[k], (bMeta[k] >> 16) < 0x7FFF);
        bCur[k] += BK;
      }
      if (MASKED && threadIdx.x < BK) {
        int j = j0 + threadIdx.x;
        Mst(st)[threadIdx.x] = mask[tr ? ((size_t)j * n + r) : (r * n + j)] > 0 ? 0.f : -1e9f;
      }
      cpCommit();
      return;
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      int kj = kvMeta[k] >> 16, koff = kvMeta[k] & 0xFFFF;
      if (kj >= 0x7FFF) continue;
      bool ok = j0 + kj < n;
      const half* src = ok ? kvCur[k] : base;
      cpAsync16(K + koff, src, ok);
      cpAsync16(V + koff, src + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      int bc = bMeta[k] >> 16, boff = bMeta[k] & 0xFFFF;
      bool ok = bc < 0x7FFF && j0 + bc < n;
      cpAsync16(B + boff, ok ? bCur[k] : bias, ok);
    }
    if (MASKED && threadIdx.x < BK) {
      int j = j0 + threadIdx.x;
      Mst(st)[threadIdx.x] = j < n ? (mask[tr ? ((size_t)j * n + r) : (r * n + j)] > 0 ? 0.f : -1e9f)
                                   : -INFINITY;
    }
    cpCommit();
  };
  constexpr bool GATE_SM = !REG && D % 16 == 0;
  auto issueGate = [&](int st) {
    if (warpLive) {
      half* G = Kst(st) + warp * 16 * LDK;
      constexpr int PER = D / 8, G_PER = D / 16;
#pragma unroll
      for (int k = 0; k < G_PER; ++k) {
        int u = k * 32 + lane, rq = u / PER, c = (u % PER) * 8, i = q0 + warp * 16 + rq;
        bool ok = i < QN;
        cpAsync16(G + rq * LDK + c, ok ? base + (STRIDED ? pos(i) : (size_t)i * W4) + 3 * Wd + c : base, ok);
      }
    }
    cpCommit();
  };
  // ...REG's halves of `issue`: the loads into registers, and the registers into the one stage
  uint4 kr[REG ? KV_PER : 1][2], brg[REG ? B_PER : 1]; float mr = 0.f;
  auto loadR = [&](int j0) {
    if constexpr (REG) {
      bool last = j0 + BK > n;
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        int kj = kvMeta[k] >> 16;
        if (kj >= 0x7FFF) { if (!last) kvCur[k] += kvStep; continue; }
        bool ok = !last || j0 + kj < n;
        const half* src = ok ? kvCur[k] : base;
        kr[k][0] = ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
        kr[k][1] = ok ? *reinterpret_cast<const uint4*>(src + Wd) : make_uint4(0, 0, 0, 0);
        if (!last) kvCur[k] += kvStep;
      }
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        int bc = bMeta[k] >> 16;
        bool ok = bc < 0x7FFF && (!last || j0 + bc < n);
        brg[k] = ok ? *reinterpret_cast<const uint4*>(bCur[k]) : make_uint4(0, 0, 0, 0);
        if (!last) bCur[k] += BK;
      }
      if (MASKED && threadIdx.x < BK) {
        int j = j0 + threadIdx.x;
        mr = j < n ? (mask[tr ? ((size_t)j * n + r) : (r * n + j)] > 0 ? 0.f : -1e9f) : -INFINITY;
      }
    }
  };
  auto storeR = [&]() {
    if constexpr (REG) {
      half *K = Kst(0), *V = Vst(0), *B = Bst(0);
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if ((kvMeta[k] >> 16) >= 0x7FFF) continue;
        *reinterpret_cast<uint4*>(K + (kvMeta[k] & 0xFFFF)) = kr[k][0];
        *reinterpret_cast<uint4*>(V + (kvMeta[k] & 0xFFFF)) = kr[k][1];
      }
#pragma unroll
      for (int k = 0; k < B_PER; ++k) *reinterpret_cast<uint4*>(B + (bMeta[k] & 0xFFFF)) = brg[k];
      if (MASKED && threadIdx.x < BK) Mst(0)[threadIdx.x] = mr;
    }
  };
  int tiles = (n + BK - 1) / BK;
  if constexpr (REG) { loadR(0); storeR(); __syncthreads(); if (tiles > 1) loadR(BK); }
  else issue(0, 0);
  int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= QN) return 0u;
    half2 v = *reinterpret_cast<const half2*>(base + (STRIDED ? pos(i) : (size_t)i * W4) + e);
    float2 f = __half22float2(v);
    if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }   // the query's bias, folded in here
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  uint32_t qa[D / 16][4];
#pragma unroll
  for (int ks = 0; ks < D / 16; ++ks) {
    int e = ks * 16 + tig * 2;
    qa[ks][0] = q2(i0, e); qa[ks][1] = q2(i1, e); qa[ks][2] = q2(i0, e + 8); qa[ks][3] = q2(i1, e + 8);
  }
  float o[D / 8][4] = {};
  float m0 = -INFINITY, m1 = -INFINITY, lsum0 = 0.f, lsum2 = 0.f;
  for (int tile = 0; tile < tiles; ++tile) {
    int st = REG ? 0 : tile & 1;
    if constexpr (!REG) {
      cpWait<0>();
      __syncthreads();
      if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
      else if constexpr (GATE_SM) issueGate(st ^ 1);
    }
    if (warpLive) {
      const half *K = Kst(st), *V = Vst(st), *B = Bst(st); const float* Ms = Mst(st);
      const half* rowp = B + (warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDB + (lane >> 4) * 8;
      // S starts from the bias (and the key mask), and the tensor cores accumulate Q.K onto it
      float sv[BK / 8][4];
#pragma unroll
      for (int nt = 0; nt < BK / 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, rowp + nt * 8);
        if constexpr (D == 48) {
          uint32_t kb0[4], kb1[4], kb2[4];
          ldsm4(kb0, K + (nt * 8 + (lane & 7)) * LDK + (lane >> 3) * 8);
          ldsm4(kb1, K + ((nt + 1) * 8 + (lane & 7)) * LDK + (lane >> 3) * 8);
          ldsm4(kb2, K + ((nt + (lane >> 4)) * 8 + (lane & 7)) * LDK + 32 + ((lane >> 3) & 1) * 8);
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            int jj = (nt + s) * 8 + tig * 2;
            float2 u = __half22float2(asH2(r4[2 * s])), v = __half22float2(asH2(r4[2 * s + 1]));
            if (MASKED) {
              float ma = Ms[jj], mb = Ms[jj + 1];
              u.x += ma; u.y += mb; v.x += ma; v.y += mb;
            } else if (tile == tiles - 1) {
              int jg = tile * BK + jj;
              if (jg >= n) { u.x = v.x = -INFINITY; }
              if (jg + 1 >= n) { u.y = v.y = -INFINITY; }
            }
            sv[nt + s][0] = u.x; sv[nt + s][1] = u.y; sv[nt + s][2] = v.x; sv[nt + s][3] = v.y;
          }
          mma16816(sv[nt], qa[0], kb0[0], kb0[1]);
          mma16816(sv[nt], qa[1], kb0[2], kb0[3]);
          mma16816(sv[nt + 1], qa[0], kb1[0], kb1[1]);
          mma16816(sv[nt + 1], qa[1], kb1[2], kb1[3]);
          mma16816(sv[nt], qa[2], kb2[0], kb2[1]);
          mma16816(sv[nt + 1], qa[2], kb2[2], kb2[3]);
        } else {
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            int jj = (nt + s) * 8 + tig * 2;
            float2 u = __half22float2(asH2(r4[2 * s])), v = __half22float2(asH2(r4[2 * s + 1]));
            if (MASKED) {
              float ma = Ms[jj], mb = Ms[jj + 1];
              u.x += ma; u.y += mb; v.x += ma; v.y += mb;
            } else if (tile == tiles - 1) {
              int jg = tile * BK + jj;
              if (jg >= n) { u.x = v.x = -INFINITY; }
              if (jg + 1 >= n) { u.y = v.y = -INFINITY; }
            }
            sv[nt + s][0] = u.x; sv[nt + s][1] = u.y; sv[nt + s][2] = v.x; sv[nt + s][3] = v.y;
          }
#pragma unroll
          for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int k2 = 0; k2 < D / 32 + (D % 32 ? 1 : 0); ++k2) {
              if constexpr (D % 32 != 0) {
                if (k2 * 2 + 1 >= D / 16) {
                  uint32_t kb[2];
                  ldsm2(kb, K + fa2Kv<D>((nt + s) * 8 + (lane & 7), k2 * 32 + ((lane >> 3) & 1) * 8));
                  mma16816(sv[nt + s], qa[k2 * 2], kb[0], kb[1]);
                  continue;
                }
              }
              uint32_t kb[4];
              ldsm4(kb, K + fa2Kv<D>((nt + s) * 8 + (lane & 7), k2 * 32 + (lane >> 3) * 8));
              mma16816(sv[nt + s], qa[k2 * 2], kb[0], kb[1]);
              if (k2 * 2 + 1 < D / 16) mma16816(sv[nt + s], qa[k2 * 2 + 1], kb[2], kb[3]);
            }
          }
        }
      }
      // the row maxima as a tree, not a 16-deep chain of dependent max instructions
      float r0m[BK / 8], r1m[BK / 8];
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) { r0m[nt] = fmaxf(sv[nt][0], sv[nt][1]); r1m[nt] = fmaxf(sv[nt][2], sv[nt][3]); }
      // (folding the ends together, so a tile of 6 n8 columns reduces as well as one of 8)
#pragma unroll
      for (int cnt = BK / 8; cnt > 1; cnt = (cnt + 1) / 2) {
#pragma unroll
        for (int nt = 0; nt < cnt / 2; ++nt) { r0m[nt] = fmaxf(r0m[nt], r0m[cnt - 1 - nt]); r1m[nt] = fmaxf(r1m[nt], r1m[cnt - 1 - nt]); }
      }
      float t0 = r0m[0], t1 = r1m[0];
      t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
      t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
      uint32_t vb[2][4];
      ldsm4t(vb[0], V + fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
      float n0, n1;
      if (tile == 0) {
        n0 = t0; n1 = t1;
        m0 = n0; m1 = n1;
      } else {
        n0 = fmaxf(m0, t0); n1 = fmaxf(m1, t1);
        float c0 = exp2f(m0 - n0), c1 = exp2f(m1 - n1);
        m0 = n0; m1 = n1;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) { o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1; }
        lsum0 *= c0; lsum2 *= c1;
      }
      // P = 2^(S - max), two at a time in f16 (ex2.approx.f16x2: the result is already the packed A
      // fragment the PV product reads, so no pack - but NOT half the SFU work, as this said: on sm_80 it
      // is two scalar MUFU.EX2.F16 in the SASS, 48 a warp's 48-key tile beside its 54 HMMA, each ~8 pipe
      // cycles, so the SFU is as busy as the tensor pipe, ~40% each; dev/af2.md, the SASS
      // experiment); its row sums on the tensor cores (P . ones), accumulated in f32 like O
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
        uint32_t pa[4] = { ex2h2(pack2(sv[2 * t][0] - n0, sv[2 * t][1] - n0)), ex2h2(pack2(sv[2 * t][2] - n1, sv[2 * t][3] - n1)),
                           ex2h2(pack2(sv[2 * t + 1][0] - n0, sv[2 * t + 1][1] - n0)),
                           ex2h2(pack2(sv[2 * t + 1][2] - n1, sv[2 * t + 1][3] - n1)) };
        mma16816_lsum(lsum0, lsum2, pa, ONES_H2, ONES_H2);
#pragma unroll
        for (int et = 0; et < D / 8; et += 2) {
          const int cur = (t * (D / 16) + (et >> 1)) & 1;
          if (et + 2 < D / 8) ldsm4t(vb[cur ^ 1], V + fa2Kv<D>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8));
          else if (t + 1 < BK / 16) ldsm4t(vb[cur ^ 1], V + fa2Kv<D>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
          mma16816(o[et], pa, vb[cur][0], vb[cur][1]);
          mma16816(o[et + 1], pa, vb[cur][2], vb[cur][3]);
        }
      }
    }
    // (REG: tile+1, loaded while this one computed, into the stage every warp has finished reading; then
    // tile+2's loads issued, to land while tile+1 computes)
    if constexpr (REG) {
      __syncthreads();
      if (tile + 1 < tiles) { storeR(); __syncthreads(); if (tile + 2 < tiles) loadR((tile + 2) * BK); }
    }
  }
  if (!warpLive) return;
  static_assert(!OUT8 || GATE_SM, "OUT8 requires GATE_SM");
  const float inv0 = (OUT8 ? 2.f : 1.f) / lsum0, inv1 = (OUT8 ? 2.f : 1.f) / lsum2;
  if constexpr (GATE_SM) {
    cpWait<0>();
    __syncwarp();
    half* G = Kst(tiles & 1) + warp * 16 * LDK;
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      float2 a = __half22float2(*reinterpret_cast<const half2*>(G + g * LDK + e));
      float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (g + 8) * LDK + e));
      *reinterpret_cast<half2*>(G + g * LDK + e) = __floats2half2_rn(o[et][0] * inv0 * sigm(a.x), o[et][1] * inv0 * sigm(a.y));
      *reinterpret_cast<half2*>(G + (g + 8) * LDK + e) = __floats2half2_rn(o[et][2] * inv1 * sigm(b2.x), o[et][3] * inv1 * sigm(b2.y));
    }
    __syncwarp();
    constexpr int PER = D / 8, G_PER = D / 16;
#pragma unroll
    for (int k = 0; k < G_PER; ++k) {
      int u = k * 32 + lane, rq = u / PER, c = (u % PER) * 8, i = q0 + warp * 16 + rq;
      if (i < QN) {
        if constexpr (OUT8) {
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + outAt(i) + c) = e4m3Pack8(*reinterpret_cast<const uint4*>(G + rq * LDK + c));
        } else {
          *reinterpret_cast<uint4*>(out + outAt(i) + c) = *reinterpret_cast<const uint4*>(G + rq * LDK + c);
        }
      }
    }
    return;
  } else {
    // gates read first and stored as pairs: with a store between every load the compiler
    // cannot reorder (out may alias qkvg) and the epilogue was 24 serial round trips, 10 us
    half2 ga[D / 8], gb[D / 8];
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      ga[et] = i0 < QN ? *reinterpret_cast<const half2*>(base + (STRIDED ? pos(i0) : (size_t)i0 * W4) + 3 * Wd + e) : half2{};
      gb[et] = i1 < QN ? *reinterpret_cast<const half2*>(base + (STRIDED ? pos(i1) : (size_t)i1 * W4) + 3 * Wd + e) : half2{};
    }
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      float2 a = __half22float2(ga[et]), b2 = __half22float2(gb[et]);
      if (i0 < QN) *reinterpret_cast<half2*>(out + outAt(i0) + e) =
          __floats2half2_rn(o[et][0] * inv0 * sigm(a.x), o[et][1] * inv0 * sigm(a.y));
      if (i1 < QN) *reinterpret_cast<half2*>(out + outAt(i1) + e) =
          __floats2half2_rn(o[et][2] * inv1 * sigm(b2.x), o[et][3] * inv1 * sigm(b2.y));
    }
  }
}

// The same attention for few blocks (a token transformer: one row, 16 heads, a few hundred
// tokens - 80 blocks of 64 queries on 108 SMs). A block is 16 queries and KS warps, each warp
// streaming every KS-th key tile through its own double buffer, merged at the end
// (flash-decoding's split over keys, inside a block).
constexpr int FS_BK = 32;
template <int D> __host__ __device__ constexpr size_t fsStage() {
  return (size_t)2 * FS_BK * (D + 8) * 2 + (size_t)16 * (FS_BK + 8) * 2 + FS_BK * 4;
}
template <int D, int KS, bool MASKED = true>
__global__ void __launch_bounds__(KS * 32, (D == 48 && KS == 4) ? 2 : 1) flashSplitHalf(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, const float* __restrict__ mask, half* __restrict__ out, int n, int heads, size_t r0, bool tr, float scale,
    const float* qBias) {
  constexpr int BK = FS_BK, LDK = D + 8, LDB = BK + 8, LDO = D + 4;
  constexpr size_t STAGE = fsStage<D>();
  extern __shared__ __align__(16) unsigned char smem[];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* mine = smem + (size_t)warp * 2 * STAGE;
  auto Kst = [&](int s) { return (half*)(mine + s * STAGE); };
  auto Vst = [&](int s) { return Kst(s) + BK * LDK; };
  auto Bst = [&](int s) { return Vst(s) + BK * LDK; };
  auto Mst = [&](int s) { return (float*)(Bst(s) + 16 * LDB); };
  size_t b = blockIdx.y; int h = (int)(b % heads); size_t rl = b / heads, r = r0 + rl;
  const int Wd = heads * D, W4 = 4 * Wd;
  const half* base = qkvg + rl * (size_t)n * W4 + h * D;
  int q0 = blockIdx.x * 16;
  constexpr int KV_CHUNKS = BK * (D / 8), KV_PER = (KV_CHUNKS + 31) / 32, B_PER = (16 * (BK / 8)) / 32;
  int kvBase[KV_PER], kvOff[KV_PER], kvJ[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    int u = k * 32 + lane, jj = u / (D / 8), c = (u % (D / 8)) * 8;
    kvJ[k] = (KV_CHUNKS % 32 == 0 || u < KV_CHUNKS) ? jj : 1 << 30;
    kvOff[k] = jj * LDK + c;
    kvBase[k] = jj * W4 + Wd + c;
  }
  const half* biasHead = bias + (size_t)h * n * biasStride;
  int bBase[B_PER], bOff[B_PER], bC[B_PER]; bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    int u = k * 32 + lane, qi = u / (BK / 8), c = (u % (BK / 8)) * 8, i = q0 + qi;
    bRow[k] = i < n; bC[k] = c; bOff[k] = qi * LDB + c;
    bBase[k] = (i < n ? i : 0) * biasStride + c;
  }
  auto issue = [&](int j0, int st) {
    half *K = Kst(st), *V = Vst(st), *B = Bst(st);
    bool last = j0 + BK > n;
    if (!last) {
      const half* kvp = base + j0 * W4;
      const half* bp = biasHead + j0;
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if (k + 1 < KV_PER || KV_CHUNKS % 32 == 0 || kvJ[k] < (1 << 30)) {
          const half* src = kvp + kvBase[k];
          cpAsync16(K + kvOff[k], src, true);
          cpAsync16(V + kvOff[k], src + Wd, true);
        }
      }
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        cpAsync16(B + bOff[k], bp + bBase[k], bRow[k]);
      }
      if constexpr (MASKED) {
        int j = j0 + lane;
        Mst(st)[lane] = mask[tr ? ((size_t)j * n + r) : (r * n + j)] > 0 ? 0.f : -1e9f;
      }
      cpCommit();
      return;
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      if (kvJ[k] >= (1 << 30)) continue;
      bool ok = j0 + kvJ[k] < n;
      const half* src = base + (ok ? kvBase[k] + j0 * W4 : Wd);
      cpAsync16(K + kvOff[k], src, ok);
      cpAsync16(V + kvOff[k], src + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      bool ok = bRow[k] && j0 + bC[k] < n;
      cpAsync16(B + bOff[k], biasHead + (ok ? bBase[k] + j0 : 0), ok);
    }
    if constexpr (MASKED) {
      int j = j0 + lane;
      Mst(st)[lane] = j < n ? (mask[tr ? ((size_t)j * n + r) : (r * n + j)] > 0 ? 0.f : -1e9f) : -INFINITY;
    }
    cpCommit();
  };
  int tiles = (n + BK - 1) / BK;
  if (warp < tiles) issue(warp * BK, 0);
  int i0 = q0 + g, i1 = i0 + 8;
  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * W4 + e));
    if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  uint32_t qa[D / 16][4];
  if (warp < tiles) {
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
      int e = ks * 16 + tig * 2;
      qa[ks][0] = q2(i0, e); qa[ks][1] = q2(i1, e); qa[ks][2] = q2(i0, e + 8); qa[ks][3] = q2(i1, e + 8);
    }
  }
  float o[D / 8][4] = {};
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  for (int tile = warp, it = 0; tile < tiles; tile += KS, ++it) {
    int st = it & 1;
    cpWait<0>();
    __syncwarp();
    if (tile + KS < tiles) issue((tile + KS) * BK, st ^ 1);
    const half *K = Kst(st), *V = Vst(st), *B = Bst(st); const float* Ms = Mst(st);
    const half* rowp = B + ((lane & 7) + ((lane >> 3) & 1) * 8) * LDB + (lane >> 4) * 8;
    float sv[BK / 8][4];
#pragma unroll
    for (int nt = 0; nt < BK / 8; nt += 2) {
      uint32_t r4[4];
      ldsm4(r4, rowp + nt * 8);
      if constexpr (D == 48) {
        uint32_t kb0[4], kb1[4], kb2[4];
        ldsm4(kb0, K + (nt * 8 + (lane & 7)) * LDK + (lane >> 3) * 8);
        ldsm4(kb1, K + ((nt + 1) * 8 + (lane & 7)) * LDK + (lane >> 3) * 8);
        ldsm4(kb2, K + ((nt + (lane >> 4)) * 8 + (lane & 7)) * LDK + 32 + ((lane >> 3) & 1) * 8);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          int jj = (nt + s) * 8 + tig * 2;
          float2 u = __half22float2(asH2(r4[2 * s])), v = __half22float2(asH2(r4[2 * s + 1]));
          if constexpr (MASKED) {
            float m0j = Ms[jj], m1j = Ms[jj + 1];
            u.x += m0j; u.y += m1j; v.x += m0j; v.y += m1j;
          } else if (tile == tiles - 1) {
            int jg = tile * BK + jj;
            if (jg >= n) u.x = v.x = -INFINITY;
            if (jg + 1 >= n) u.y = v.y = -INFINITY;
          }
          sv[nt + s][0] = u.x; sv[nt + s][1] = u.y; sv[nt + s][2] = v.x; sv[nt + s][3] = v.y;
        }
        mma16816(sv[nt], qa[0], kb0[0], kb0[1]);
        mma16816(sv[nt], qa[1], kb0[2], kb0[3]);
        mma16816(sv[nt + 1], qa[0], kb1[0], kb1[1]);
        mma16816(sv[nt + 1], qa[1], kb1[2], kb1[3]);
        mma16816(sv[nt], qa[2], kb2[0], kb2[1]);
        mma16816(sv[nt + 1], qa[2], kb2[2], kb2[3]);
      } else {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          int jj = (nt + s) * 8 + tig * 2;
          float2 u = __half22float2(asH2(r4[2 * s])), v = __half22float2(asH2(r4[2 * s + 1]));
          if constexpr (MASKED) {
            float m0j = Ms[jj], m1j = Ms[jj + 1];
            u.x += m0j; u.y += m1j; v.x += m0j; v.y += m1j;
          } else if (tile == tiles - 1) {
            int jg = tile * BK + jj;
            if (jg >= n) u.x = v.x = -INFINITY;
            if (jg + 1 >= n) u.y = v.y = -INFINITY;
          }
          sv[nt + s][0] = u.x; sv[nt + s][1] = u.y; sv[nt + s][2] = v.x; sv[nt + s][3] = v.y;
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int k2 = 0; k2 < D / 32 + (D % 32 ? 1 : 0); ++k2) {
            if constexpr (D % 32 != 0) {
              if (k2 * 2 + 1 >= D / 16) {
                uint32_t kb[2];
                ldsm2(kb, K + ((nt + s) * 8 + (lane & 7)) * LDK + k2 * 32 + ((lane >> 3) & 1) * 8);
                mma16816(sv[nt + s], qa[k2 * 2], kb[0], kb[1]);
                continue;
              }
            }
            uint32_t kb[4];
            ldsm4(kb, K + ((nt + s) * 8 + (lane & 7)) * LDK + k2 * 32 + (lane >> 3) * 8);
            mma16816(sv[nt + s], qa[k2 * 2], kb[0], kb[1]);
            if (k2 * 2 + 1 < D / 16) mma16816(sv[nt + s], qa[k2 * 2 + 1], kb[2], kb[3]);
          }
        }
      }
    }
    float t0 = fmaxf(fmaxf(fmaxf(sv[0][0], sv[0][1]), fmaxf(sv[1][0], sv[1][1])),
                     fmaxf(fmaxf(sv[2][0], sv[2][1]), fmaxf(sv[3][0], sv[3][1])));
    float t1 = fmaxf(fmaxf(fmaxf(sv[0][2], sv[0][3]), fmaxf(sv[1][2], sv[1][3])),
                     fmaxf(fmaxf(sv[2][2], sv[2][3]), fmaxf(sv[3][2], sv[3][3])));
    t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
    t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
    uint32_t vb[2][4];
    ldsm4t(vb[0], V + (((lane >> 3) & 1) * 8 + (lane & 7)) * LDK + (lane >> 4) * 8);
    float n0 = t0, n1 = t1;
    if (it > 0) {
      n0 = fmaxf(m0, t0); n1 = fmaxf(m1, t1);
      float c0 = exp2f(m0 - n0), c1 = exp2f(m1 - n1);
      l0 *= c0; l1 *= c1;
#pragma unroll
      for (int et = 0; et < D / 8; ++et) { o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1; }
    }
    m0 = n0; m1 = n1;
#pragma unroll
    for (int t = 0; t < BK / 16; ++t) {
      uint32_t pa[4] = { ex2h2(pack2(sv[2 * t][0] - n0, sv[2 * t][1] - n0)), ex2h2(pack2(sv[2 * t][2] - n1, sv[2 * t][3] - n1)),
                         ex2h2(pack2(sv[2 * t + 1][0] - n0, sv[2 * t + 1][1] - n0)),
                         ex2h2(pack2(sv[2 * t + 1][2] - n1, sv[2 * t + 1][3] - n1)) };
      mma16816_lsum(l0, l1, pa, ONES_H2, ONES_H2);
#pragma unroll
      for (int et = 0; et < D / 8; et += 2) {
        const int cur = (t * (D / 16) + (et >> 1)) & 1;
        if (et + 2 < D / 8) ldsm4t(vb[cur ^ 1], V + (t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDK + (et + 2 + (lane >> 4)) * 8);
        else if (t + 1 < BK / 16) ldsm4t(vb[cur ^ 1], V + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDK + (lane >> 4) * 8);
        mma16816(o[et], pa, vb[cur][0], vb[cur][1]);
        mma16816(o[et + 1], pa, vb[cur][2], vb[cur][3]);
      }
    }
  }
  __shared__ float Mx[KS * 16], Ls[KS * 16];
  if (tig == 0) { Mx[warp * 16 + g] = m0; Mx[warp * 16 + g + 8] = m1; Ls[warp * 16 + g] = l0; Ls[warp * 16 + g + 8] = l1; }
  if constexpr (KS == 4 && (D / 2) % 8 == 0) {
    constexpr int GPT2 = (D / 2) / 8;
    int row = threadIdx.x & 15, c0 = (threadIdx.x >> 4) * 2, i = q0 + row;
    half2 gate2[GPT2];
#pragma unroll
    for (int k = 0; k < GPT2; ++k) {
      int e = c0 + k * 16;
      gate2[k] = i < n ? *reinterpret_cast<const half2*>(base + (size_t)i * W4 + 3 * Wd + e) : half2{};
    }
    __syncwarp();
    float* myOs = (float*)mine;
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      float* row0 = myOs + g * LDO + e;
      *reinterpret_cast<float2*>(row0) = make_float2(o[et][0], o[et][1]);
      *reinterpret_cast<float2*>(row0 + 8 * LDO) = make_float2(o[et][2], o[et][3]);
    }
    __syncthreads();
    if (i >= n) return;
    float M = -INFINITY;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) M = fmaxf(M, Mx[ks * 16 + row]);
    float c[KS], L = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      c[ks] = exp2f(Mx[ks * 16 + row] - M);
      L += Ls[ks * 16 + row] * c[ks];
    }
    float invL = 1.f / L;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) c[ks] *= invL;
#pragma unroll
    for (int k = 0; k < GPT2; ++k) {
      int e = c0 + k * 16;
      float O0 = 0.f, O1 = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float* ksOs = (const float*)(smem + (size_t)ks * 2 * STAGE);
        float2 ov = *reinterpret_cast<const float2*>(ksOs + row * LDO + e);
        O0 += ov.x * c[ks]; O1 += ov.y * c[ks];
      }
      float2 gv = __half22float2(gate2[k]);
      *reinterpret_cast<half2*>(out + (rl * n + i) * Wd + h * D + e) =
          __floats2half2_rn(O0 * sigm(gv.x), O1 * sigm(gv.y));
    }
    return;
  }
  // merge the KS partial softmaxes: [ks][16 rows][LDO] outputs, [ks][16] maxima and sums
  __syncthreads();
  constexpr int D2 = D / 2, GPT2 = (16 * D2 + KS * 32 - 1) / (KS * 32);
  half2 gate2[GPT2];
#pragma unroll
  for (int k = 0; k < GPT2; ++k) {
    int t2 = threadIdx.x + k * KS * 32, row = t2 / D2, e = (t2 % D2) * 2, i = q0 + row;
    gate2[k] = t2 < 16 * D2 && i < n ? *reinterpret_cast<const half2*>(base + (size_t)i * W4 + 3 * Wd + e) : half2{};
  }
  float* Os = (float*)smem;
#pragma unroll
  for (int et = 0; et < D / 8; ++et) {
    int e = et * 8 + tig * 2;
    float* row0 = Os + ((size_t)warp * 16 + g) * LDO + e; float* row1 = row0 + 8 * LDO;
    *reinterpret_cast<float2*>(row0) = make_float2(o[et][0], o[et][1]);
    *reinterpret_cast<float2*>(row1) = make_float2(o[et][2], o[et][3]);
  }
  if (threadIdx.x < 16) {
    int row = threadIdx.x;
    float M = -INFINITY;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) M = fmaxf(M, Mx[ks * 16 + row]);
    float L = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      float c = exp2f(Mx[ks * 16 + row] - M);
      Mx[ks * 16 + row] = c;
      L += Ls[ks * 16 + row] * c;
    }
    Ls[row] = 1.f / L;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < GPT2; ++k) {
    int t2 = threadIdx.x + k * KS * 32, row = t2 / D2, e = (t2 % D2) * 2, i = q0 + row;
    if (t2 >= 16 * D2 || i >= n) continue;
    float invL = Ls[row], O0 = 0.f, O1 = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      float c = Mx[ks * 16 + row];
      float2 ov = *reinterpret_cast<const float2*>(Os + ((size_t)ks * 16 + row) * LDO + e);
      O0 += ov.x * c; O1 += ov.y * c;
    }
    float2 gv = __half22float2(gate2[k]);
    *reinterpret_cast<half2*>(out + (rl * n + i) * Wd + h * D + e) =
        __floats2half2_rn(O0 * invL * sigm(gv.x), O1 * invL * sigm(gv.y));
  }
}
template <int D, int KS>
void flashSplitHalfAt(const half* qkvg, const half* bias, int stride, const float* mask, half* out,
                      int n, int heads, size_t r0, size_t rows, bool tr, float scale, const float* qBias) {
  size_t smem = std::max((size_t)KS * 2 * fsStage<D>(), (size_t)KS * 16 * (D + 6) * 4);
  if (mask) {
    static LF_TLS bool done = false;
    if (!done) { smemAttr((flashSplitHalf<D, KS, true>), (int)smem); done = true; }
    flashSplitHalf<D, KS, true><<<dim3((n + 15) / 16, (unsigned)(rows * heads)), 32 * KS, smem, STREAM>>>(
      qkvg, bias, stride, mask, out, n, heads, r0, tr, scale, qBias);
  } else {
    static LF_TLS bool done = false;
    if (!done) { smemAttr((flashSplitHalf<D, KS, false>), (int)smem); done = true; }
    flashSplitHalf<D, KS, false><<<dim3((n + 15) / 16, (unsigned)(rows * heads)), 32 * KS, smem, STREAM>>>(
      qkvg, bias, stride, mask, out, n, heads, r0, tr, scale, qBias);
  }
}

// The precise path: one thread a query row, f32 throughout, key tiles of 64 in shared memory.
template <int D>
__global__ void flashGridF32(const float* __restrict__ qkvg, const float* __restrict__ bias, int biasStride,
                             const float* __restrict__ mask, float* __restrict__ out, int n, int heads, size_t r0, bool tr, float scale) {
  constexpr int BQ = 64, BK = 64;
  __shared__ float Ks[BK][D + 1], Vs[BK][D + 1], Ms[BK];
  size_t b = blockIdx.y; int h = (int)(b % heads); size_t rl = b / heads, r = r0 + rl;
  const int Wd = heads * D, W4 = 4 * Wd;
  const float* base = qkvg + rl * (size_t)n * W4 + h * D;
  int i = blockIdx.x * BQ + threadIdx.x;
  bool live = i < n;
  float q[D], o[D];
  for (int e = 0; e < D; ++e) { q[e] = live ? base[(size_t)i * W4 + e] * scale : 0.f; o[e] = 0.f; }
  float m = -INFINITY, l = 0.f;
  const float* brow = bias + ((size_t)h * n + (live ? i : 0)) * biasStride;
  for (int j0 = 0; j0 < n; j0 += BK) {
    __syncthreads();
    for (int t = threadIdx.x; t < BK * D; t += BQ) {
      int jj = t / D, e = t % D, j = j0 + jj;
      Ks[jj][e] = j < n ? base[(size_t)j * W4 + Wd + e] : 0.f;
      Vs[jj][e] = j < n ? base[(size_t)j * W4 + 2 * Wd + e] : 0.f;
    }
    if (threadIdx.x < BK) {
      int j = j0 + threadIdx.x;
      Ms[threadIdx.x] = j < n ? (!mask || mask[tr ? ((size_t)j * n + r) : (r * n + j)] > 0 ? 0.f : -1e9f) : -INFINITY;
    }
    __syncthreads();
    for (int jj = 0; jj < BK && j0 + jj < n; ++jj) {
      float dot = 0.f;
      for (int e = 0; e < D; ++e) dot += q[e] * Ks[jj][e];
      float v = dot + brow[j0 + jj] + Ms[jj];
      float mNew = fmaxf(m, v), c = expf(m - mNew), p = expf(v - mNew);
      l = l * c + p;
      for (int e = 0; e < D; ++e) o[e] = o[e] * c + p * Vs[jj][e];
      m = mNew;
    }
  }
  if (live) {
    const float* gp = base + (size_t)i * W4 + 3 * Wd;
    float* op = out + (rl * n + i) * Wd + h * D;
    for (int e = 0; e < D; ++e) op[e] = o[e] / l * (1.f / (1.f + expf(-gp[e])));
  }
}

__global__ void flashGridF32Generic(const float* __restrict__ qkvg, const float* __restrict__ bias, int biasStride,
                                    const float* __restrict__ mask, float* __restrict__ out, int n, int heads, int D,
                                    size_t r0, bool tr, float scale) {
  size_t b = blockIdx.y; int h = (int)(b % heads); size_t rl = b / heads, r = r0 + rl;
  const int Wd = heads * D, W4 = 4 * Wd;
  const float* base = qkvg + rl * (size_t)n * W4 + h * D;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float* qi = base + (size_t)i * W4;
  const float* brow = bias + ((size_t)h * n + i) * biasStride;
  float* op = out + (rl * n + i) * Wd + h * D;
  for (int e = 0; e < D; ++e) op[e] = 0.f;
  float m = -INFINITY, l = 0.f;
  for (int j = 0; j < n; ++j) {
    const float* kj = base + (size_t)j * W4 + Wd;
    const float* vj = kj + Wd;
    float dot = 0.f;
    for (int e = 0; e < D; ++e) dot += qi[e] * kj[e];
    float mj = (!mask || mask[tr ? ((size_t)j * n + r) : (r * n + j)] > 0 ? 0.f : -1e9f);
    float v = dot * scale + brow[j] + mj;
    float mNew = fmaxf(m, v), c = expf(m - mNew), p = expf(v - mNew);
    l = l * c + p;
    for (int e = 0; e < D; ++e) op[e] = op[e] * c + p * vj[e];
    m = mNew;
  }
  const float* gp = qi + 3 * Wd;
  for (int e = 0; e < D; ++e) op[e] = op[e] / l * (1.f / (1.f + expf(-gp[e])));
}

// TWO query tiles a warp (32 rows, BQ = 32 x WARPS), f16 scores, unmasked, dense rows, cp.async double-buffered:
// every K and V fragment a warp loads from shared memory feeds both tiles' MMAs. With heads 32 wide the one-tile
// kernel reads ~10 bytes of shared memory a score (K and V 8, the bias 2) against 64 multiply-adds - bound by
// that bandwidth (~240 cycles a block-tile for ~54 of tensor work); this halves the K/V part.
// RR: grid rows a block (WARPS warps each, the same head and queries): the bias tile, the same for every
// row, is read from L2 once for all RR of them - at RR 1 it is two thirds of the block's L2 traffic
// K and V rows: at D 32 unpadded 64-byte rows, each 16-byte chunk XOR-swizzled by (row >> 1) & 3, so the
// cp.async writes (two rows a 128-byte line) and the 8-row ldmatrix reads both hit distinct banks - the
// padded 80-byte rows were conflict-free to read and conflicting to write: --bench-grid 5.65 -> 5.24 ms at
// 1,044 tokens, 0.204 -> 0.191 at 300, bit-identical. Otherwise D + 8 as before. (The same swizzle on the
// bias tile - 128-byte rows, chunk ^ row & 7 - was measured 3.6% slower: wider rows, more address math.)
// At D 8 (AF2's extra stack) a row is one 16-byte chunk, unpadded: eight rows are 128 contiguous bytes, conflict-free
// LF_ACC16 (AF2's binary defines it): flashGrid2R's 32-wide forms accumulate P V in f16 - 16 fewer registers a thread,
// four blocks an SM where f32 accumulation held three - with P taken against the running maximum plus 8 (so P <= 1
// under the speculative softmax's stale maximum too, and the f16 sum stays in range); o / l is unchanged by the shift.
// gridOutK's and fusedTransitionK's output accumulators likewise (fusedtriangle.cuh, fusedtransition.cuh). Not AF3's:
// its grid attention walks thousands of keys, and an f16 accumulator's rounding grows with them
#ifndef LF_ACC16
#define LF_ACC16 0
#endif
template <int D, int WARPS, int BK, int MT = 2, int RR = 1> __host__ __device__ constexpr size_t fa2Stage() {
  return (size_t)RR * 2 * BK * fa2Ldk<D>() * 2 + (size_t)(16 * MT * WARPS) * (BK + 8) * 2;
}
// (4 warps a block - every shipped form - asks the compiler for three blocks an SM, which it reached anyway at 168 registers:
// its schedule moves, --bench-grid 1.20 -> 1.19 ms at 1,000 tokens, 4.60 -> 4.51 at 2,000, 40.1 -> 39.4 at 6,000, byte-
// identical; four blocks spill, 4-8% slower; 32-key tiles at four or five blocks an SM are 3% and 40% behind at 4,000)
// (and the 64-key 32-wide form keeps the three too, though at 168 registers two of its variants spill 24 bytes: dropping
// it to one block - 2f2d1eb2 - took AF3's triangle attention at 988 tokens 1,476 -> 1,788 ms, the trunk 4,710 -> 4,940,
// byte-identical either way; 494 tokens 1,708 -> 1,683 ms a fold with it back, nothing below that or in AF2/ESMFold2)
// NB: no bias at all (AF2's MSA column attention): the scores start at zero and no bias tile is loaded
// ONE: one stage, the next tile held in registers across the tile's compute and stored between two barriers -
// a T4's form (no cp.async; two stages are 39 KB, one block of 4 warps an SM there, one is three)
// (an FP8 part runs flash8 below instead, through the pair track: e4m3 MMAs, half of these)
// OT: the output's type - f16, or bf16 (af2's bf16 MSA, whose output projection then reads bf16), or uint8_t: e4m3 at x2, staged
// in f16 and packed at the store (flashGridHalf's OUT8, for the denoiser's FP8 output projection)
// A16: the f16 P V accumulators (LF_ACC16's, a form's own choice: AF3's pair attention takes them below ~1,800 tokens)
// GeForce Blackwell (sm_120 RTX 5090 / sm_121 GB10, 100 KB SMEM/SM): clamp launch_bounds via fitBlocks so A16's
// 4-block request does not cap registers at 128 on 2-block-SMEM cards (188 regs, 0 spills at BK=48; 149 regs, 0 spills,
// 3 blk/SM at BK=32). 0: off (bit-exact base); 1: BK=48 A16 (2 blk/SM); 2: BK=32 A16 (3 blk/SM).
#ifndef LF_FA2_A16_SM12
#define LF_FA2_A16_SM12 1
#endif
// Ada (sm_89): on since FoldBench passed it on an L40S together with LF_OPM8_SM89 and LF_GRID_IN_H16_SM89 (FASTER.md). 1: BK=48, and
// BK=32 on a card of up to 70 SMs (QWEN3's RTX 4500 Ada, 60 SMs: -1.84% at 800 tokens, -1.53% at 1,400); 2: BK=32 on every one; 0: off
#ifndef LF_FA2_A16_SM89
#define LF_FA2_A16_SM89 1
#endif
template <int D, int WARPS, int BK, int MT, int RR, bool ONE, bool A16>
constexpr int fa2LaunchMinBlocks() {
  constexpr int want = (!ONE && WARPS * RR == 4 && D == 8 && BK <= 64) ? 4
      : (A16 && !ONE && WARPS * RR == 4 && D == 32 && BK == 48 && MT == 2) ? 4
      : (!ONE && WARPS * RR == 4 && WARPS * MT <= 4 && (BK <= 48 || (BK == 64 && D <= 32)) && (D <= 32 || (D == 64 && MT == 1))) ? 3 : 1;
#if (LF_FA2_A16_SM89 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890) || (LF_FA2_A16_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210))
  if constexpr (A16 && !ONE && D == 32 && WARPS == 2 && RR == 2 && MT == 2 && (BK == 48 || BK == 32)) {
    constexpr size_t stBytes = (ONE ? 1 : 2) * fa2Stage<D, WARPS, BK, MT, RR>();
    constexpr size_t ysBytes = (size_t)WARPS * RR * 16 * MT * (D + 8) * 2;
    return fitBlocks(want, stBytes > ysBytes ? stBytes : ysBytes);
  }
#endif
  return want;
}
#if (LF_FA2_A16_SM89 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890) || (LF_FA2_A16_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210))
static_assert(fa2LaunchMinBlocks<32, 2, 48, 2, 2, false, true>() == 2, "sm_89/sm_12x BK=48 A16 seats 2 blocks/SM");
static_assert(fa2LaunchMinBlocks<32, 2, 32, 2, 2, false, true>() == 3, "sm_89/sm_12x BK=32 A16 seats 3 blocks/SM");
static_assert(fa2LaunchMinBlocks<8, 2, 64, 2, 2, false, true>() == 4, "sm_89/sm_12x AF2 D=8 BK=64 keeps 4");
static_assert(fa2LaunchMinBlocks<32, 2, 64, 2, 2, false, true>() == 3, "sm_12x AF2 D=32 BK=64 keeps 3");
#endif
#if LF_GATE_OUT_SM12
// (NOGATE: go12's form - the gate quarter neither read nor applied, O / l written ungated)
template <int D, int WARPS, int BK, int MT = 2, int RR = 1, bool NB = false, bool ONE = false, class OT = half, bool SPEC = false, bool A16 = (bool)LF_ACC16,
          bool NOGATE = false>
#else
template <int D, int WARPS, int BK, int MT = 2, int RR = 1, bool NB = false, bool ONE = false, class OT = half, bool SPEC = false, bool A16 = (bool)LF_ACC16>
#endif
__global__ void __launch_bounds__(WARPS * RR * 32, fa2LaunchMinBlocks<D, WARPS, BK, MT, RR, ONE, A16>()) flashGrid2R(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, OT* __restrict__ out, int n, int heads, float scale, const float* qBias, size_t rowsTotal,
    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw) {
  // strides in elements: a grid row's qkvg, a position's within it, and the output's - the dense layout is
  // (n * 4W, 4W, n * W, W); AF2's attention ACROSS a tensor's leading axis passes its own
  constexpr int BQ = 16 * MT * WARPS, LDK = fa2Ldk<D>(), LDB = BK + 8, NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr size_t STAGE = fa2Stage<D, WARPS, BK, MT, RR>();
  constexpr bool OUT8 = std::is_same_v<OT, uint8_t>;
  extern __shared__ __align__(16) unsigned char smem[];
  // the thread's row of the block's RR (constants at RR 1: a runtime offset in every address costs 18%)
  const int rg = RR == 1 ? 0 : (int)threadIdx.x / NTR, tr = RR == 1 ? (int)threadIdx.x : (int)threadIdx.x % NTR;
  auto Kst = [&](int s) { return (half*)(smem + s * STAGE) + rg * 2 * BK * LDK; };
  auto Vst = [&](int s) { return Kst(s) + BK * LDK; };
  auto Bst = [&](int s) { return (half*)(smem + s * STAGE) + RR * 2 * BK * LDK; };
  int warp = tr >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t rowsHere = rowsTotal, perHead = (rowsHere + RR - 1) / RR;
  // sw > 0: the blocks of one head walk sw row groups across each query tile before the next tile, so the resident
  // blocks share a bias tile (n x 64 halves, re-read from HBM by every row group once a head's bias outgrows L2) as
  // well as their rows' K and V; 0: the query tiles of one row group, then the next (K/V shared, bias not)
  size_t b, qt;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, perHeadBlocks = perHead * nq;
    const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / perHeadBlocks) * perHead + group * sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    // the heads of one row group back to back (the head the fast index): a row's q, k, v and gate interleave the heads
    // in each position's record, so a head's 64-byte pieces are half of the 128-byte lines it pulls - the next head's
    // blocks find the other halves in L2
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads; qt = blockIdx.x;
  } else { b = blockIdx.y; qt = blockIdx.x; }
  int h = (int)(b / perHead); size_t rl = (b % perHead) * RR + rg;
  const bool live = RR == 1 || rl < rowsHere;                        // a last block's spare row computes, stores nothing
  if (!live) rl = rowsHere - 1;
  const int Wd = heads * D, W4 = 4 * Wd;
  const half* base = qkvg + rl * rowStride + h * D;
  int q0 = (int)qt * BQ;
  constexpr int KV_CHUNKS = BK * (D / 8), B_CHUNKS = BQ * (BK / 8);
  const half* biasHead = bias + (size_t)h * n * biasStride;
  constexpr int KV_PER = (KV_CHUNKS + NTR - 1) / NTR, B_PER = (B_CHUNKS + NT - 1) / NT;
  const half* kvSrc[KV_PER]; int kvOff[KV_PER], kvJ[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    int u = k * NTR + tr, jj = u / (D / 8), c = (u % (D / 8)) * 8;
    kvJ[k] = (KV_CHUNKS % NTR == 0 || u < KV_CHUNKS) ? jj : 1 << 30;
    kvOff[k] = fa2Kv<D>(jj, c);
    kvSrc[k] = base + (size_t)jj * posStride + Wd + c;
  }
  const half* bSrc[B_PER]; int bOff[B_PER], bC[B_PER]; bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    int u = k * NT + threadIdx.x, qi = u / (BK / 8), c = (u % (BK / 8)) * 8, i = q0 + qi;
    bool valid = B_CHUNKS % NT == 0 || u < B_CHUNKS;
    bRow[k] = valid && i < n; bC[k] = valid ? c : 1 << 30; bOff[k] = valid ? qi * LDB + c : 0;
    bSrc[k] = biasHead + (size_t)(bRow[k] ? i : 0) * biasStride + c;
  }
  // a whole tile's issue walks running pointers, a key tile on each call: the bounds and the 64-bit offsets
  // are the last tile's alone (they were ~70 of a tile's ~430 instructions a warp, for its 9 copies) -
  // 2274 -> 2211 ms of AF3's grid attention at 1,044 tokens, byte-identical
  const half* kvCur[KV_PER]; const half* bCur[B_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) kvCur[k] = kvSrc[k];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) bCur[k] = bSrc[k];
  const size_t kvStep = (size_t)BK * posStride;
  auto issue = [&](int j0, int st) {
    half *K = Kst(st), *V = Vst(st), *B = Bst(st);
    bool last = j0 + BK > n;
    if (!last) {
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if (KV_CHUNKS % NTR == 0 || kvJ[k] < (1 << 30)) {
          cpAsync16(K + kvOff[k], kvCur[k], true);
          cpAsync16(V + kvOff[k], kvCur[k] + Wd, true);
        }
        kvCur[k] += kvStep;
      }
      if constexpr (!NB) {
#pragma unroll
        for (int k = 0; k < B_PER; ++k) {
          if (B_CHUNKS % NT == 0 || bC[k] < (1 << 30)) cpAsync16(B + bOff[k], bRow[k] ? bCur[k] : biasHead, bRow[k]);
          bCur[k] += BK;
        }
      }
      cpCommit();
      return;
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      if (kvJ[k] >= (1 << 30)) continue;
      bool ok = j0 + kvJ[k] < n;
      cpAsync16(K + kvOff[k], ok ? kvCur[k] : base, ok);
      cpAsync16(V + kvOff[k], (ok ? kvCur[k] : base) + Wd, ok);
    }
    if constexpr (!NB) {   // (braced: an unbraced if constexpr over a #pragma'd loop lost the commit below)
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        if (B_CHUNKS % NT != 0 && bC[k] >= (1 << 30)) continue;
        bool ok = bRow[k] && j0 + bC[k] < n;
        cpAsync16(B + bOff[k], ok ? bCur[k] : biasHead, ok);
      }
    }
    cpCommit();
  };
  // the first key tile's copies in flight before the queries' loads, which they overlap (they were taken after them, and
  // each block's start waited on both in turn - at 261 tokens, five key tiles a block, a tenth of its stall samples)
  if constexpr (!ONE) issue(0, 0);
  // the gate's rows (this row group's BQ queries, D halves each) copied into the stage the last tile leaves idle, past the
  // output's staging, under that tile's compute - the epilogue read them from global memory after the loop and waited
  constexpr size_t YS_BYTES = (size_t)WARPS * RR * 16 * MT * (D + 8) * 2, G_OFF = (YS_BYTES + 127) / 128 * 128;
  // (only where it measured faster: the 8-wide heads (the extra stack, 68 -> 63 ms of a 261-residue fold) and the
  // bias-free column attention (294 -> 290 at 600); the 64-key 32-wide forms already sit at the register cap and
  // spilled more with the copy loop - the MSA row attention 366 -> 396 ms at 600)
  constexpr bool GATE_SM = !ONE && G_OFF + (size_t)RR * BQ * D * 2 <= STAGE && D % 8 == 0 && (D <= 16 || NB);
  auto issueGate = [&](int s) {
    half* G = (half*)(smem + (size_t)s * STAGE + G_OFF) + (size_t)rg * BQ * D;
    constexpr int CH = BQ * (D / 8);
#pragma unroll
    for (int k = 0; k < (CH + NTR - 1) / NTR; ++k) {
      const int u = k * NTR + tr;
      if (CH % NTR != 0 && u >= CH) break;
      const int qi = u / (D / 8), c = (u % (D / 8)) * 8, i = q0 + qi;
      cpAsync16(G + qi * D + c, i < n ? base + (size_t)i * posStride + 3 * Wd + c : base, i < n);
    }
    cpCommit();
  };
  // ONE's halves of `issue`: its loads into registers (the same pieces, the same running pointers, the same zeros
  // past the end), and the registers into the stage
  uint4 rkv[ONE ? KV_PER : 1][2], rb[ONE && B_PER > 0 ? B_PER : 1];
  auto loadR = [&](int j0) {
    if constexpr (ONE) {
      const uint4 z = make_uint4(0, 0, 0, 0);
      bool last = j0 + BK > n;
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if (!(KV_CHUNKS % NTR == 0 || kvJ[k] < (1 << 30))) { if (!last) kvCur[k] += kvStep; continue; }
        bool ok = !last || j0 + kvJ[k] < n;
        rkv[k][0] = ok ? *reinterpret_cast<const uint4*>(kvCur[k]) : z;
        rkv[k][1] = ok ? *reinterpret_cast<const uint4*>(kvCur[k] + Wd) : z;
        if (!last) kvCur[k] += kvStep;
      }
      if constexpr (!NB) {
#pragma unroll
        for (int k = 0; k < B_PER; ++k) {
          bool ok = last ? bRow[k] && j0 + bC[k] < n : bRow[k];
          rb[k] = ok ? *reinterpret_cast<const uint4*>(bCur[k]) : z;
          if (!last) bCur[k] += BK;
        }
      }
    }
  };
  auto storeR = [&]() {
    if constexpr (ONE) {
      half *K = Kst(0), *V = Vst(0), *B = Bst(0);
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if (!(KV_CHUNKS % NTR == 0 || kvJ[k] < (1 << 30))) continue;
        *reinterpret_cast<uint4*>(K + kvOff[k]) = rkv[k][0];
        *reinterpret_cast<uint4*>(V + kvOff[k]) = rkv[k][1];
      }
      if constexpr (!NB) {
#pragma unroll
        for (int k = 0; k < B_PER; ++k) *reinterpret_cast<uint4*>(B + bOff[k]) = rb[k];
      }
    }
  };
  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e);
    float2 f = __half22float2(v);
    if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  auto ib = [&](int mt) { return q0 + warp * 16 * MT + mt * 16 + g; };
  const bool warpLive = q0 + warp * 16 * MT < n;
  // D 8: one m16n8k8 A fragment a tile (rows g and g + 8, k 2 tig and one more) in qa[mt][0][0..1]
  static_assert(D != 8 || BK % 32 == 0, "an 8-wide head's K and V are read four key tiles an ldmatrix");
  uint32_t qa[MT][(D + 15) / 16][4];
  if constexpr (D == 8) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { qa[mt][0][0] = q2(ib(mt), tig * 2); qa[mt][0][1] = q2(ib(mt) + 8, tig * 2); }
  } else {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(ib(mt), e); qa[mt][ks][1] = q2(ib(mt) + 8, e);
        qa[mt][ks][2] = q2(ib(mt), e + 8); qa[mt][ks][3] = q2(ib(mt) + 8, e + 8);
      }
    }
  }
  constexpr bool ACC16 = A16 && D == 32 && !ONE;
  using OA = std::conditional_t<ACC16, uint32_t, float>;
  OA o[MT][D / 8][ACC16 ? 2 : 4] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  int tiles = (n + BK - 1) / BK;
  if constexpr (ONE) { loadR(0); storeR(); }
  for (int tile = 0; tile < tiles; ++tile) {
    int st = ONE ? 0 : tile & 1;
    if constexpr (ONE) {
      if (tile + 1 < tiles) loadR((tile + 1) * BK);
      __syncthreads();
    } else {
      cpWait<0>();
      __syncthreads();
      if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
      else if constexpr (GATE_SM) issueGate(st ^ 1);
    }
    // a warp whose query rows all lie past n (the last query tile's padding: at 261 tokens one warp-tile in ten) takes
    // the loads and the barriers and nothing else - warp-uniform, so a live warp's arithmetic is the same
    if (warpLive) {
    const half *K = Kst(st), *V = Vst(st), *B = Bst(st);
    uint32_t sh[MT][BK / 8][2];
    // the bias tile straight into the score accumulators' layout by ldmatrix - an 8x8 matrix's thread t holds row t / 4,
    // columns 2 (t % 4) and one more, which is an m16n8 accumulator's - four of them (two key tiles of 8, rows g and
    // g + 8) an instruction, where 32-bit loads took one a pair (24 a warp a tile against 6): --bench-grid 17.80 -> 17.45
    // ms at 4,000 tokens (256 rows), the fold's grid attention -1.1% at 2,964 tokens and +0.7% at 988; byte-identical
    static_assert(BK % 16 == 0, "key tiles in pairs of 8");
    if constexpr (!NB) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const half* rowp = B + (warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDB + (lane >> 4) * 8;
#pragma unroll
        for (int nt = 0; nt < BK / 8; nt += 2) {
          uint32_t r4[4];
          ldsm4(r4, rowp + nt * 8);
          sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
        }
      }
    }
    uint32_t kb[2][4];
    if constexpr (D == 32 || D == 64) ldsm4(kb[0], K + fa2Kv<D>(lane & 7, (lane >> 3) * 8));
    else if constexpr (D == 16) ldsm4(kb[0], K + fa2Kv<D>((lane >> 4) * 8 + (lane & 7), ((lane >> 3) & 1) * 8));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        int jj = nt * 8 + tig * 2;
        if constexpr (NB) { sh[mt][nt][0] = 0u; sh[mt][nt][1] = 0u; }
        if (tile == tiles - 1) {
          int jg = tile * BK + jj;
          if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
    }
    if constexpr (D == 8) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; nt += 4) {
        uint32_t kb8[4];                                   // four key tiles' B fragments (k 2 tig, key g)
        ldsm4(kb8, K + fa2Kv<D>((nt + (lane >> 3)) * 8 + (lane & 7), 0));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma1688h(sh[mt][nt + q], qa[mt][0][0], qa[mt][0][1], kb8[q]);
        }
      }
    }
    if constexpr (D == 32) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int cur = nt & 1;
        if (nt + 1 < BK / 8) ldsm4(kb[cur ^ 1], K + fa2Kv<D>((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }
    } else if constexpr (D == 16) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; nt += 2) {
        const int cur = (nt >> 1) & 1;
        if (nt + 2 < BK / 8) ldsm4(kb[cur ^ 1], K + fa2Kv<D>((nt + 2 + (lane >> 4)) * 8 + (lane & 7), ((lane >> 3) & 1) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt + 1], qa[mt][0], kb[cur][2], kb[cur][3]);
        }
      }
    } else if constexpr (D == 64) {
#pragma unroll
      for (int s = 0; s < (BK / 8) * 2; ++s) {
        const int cur = s & 1, nt = s >> 1, k2 = s & 1;
        if (s + 1 < (BK / 8) * 2) {
          const int nnt = (s + 1) >> 1, nk2 = (s + 1) & 1;
          ldsm4(kb[cur ^ 1], K + fa2Kv<D>(nnt * 8 + (lane & 7), nk2 * 32 + (lane >> 3) * 8));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][2 * k2], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][2 * k2 + 1], kb[cur][2], kb[cur][3]);
        }
      }
    } else if constexpr (D != 8) {
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
#pragma unroll
        for (int k2 = 0; k2 < D / 32 + (D % 32 ? 1 : 0); ++k2) {
          if constexpr (D % 32 != 0) {
            if (k2 * 2 + 1 >= D / 16) {
              uint32_t kb2[2];
              ldsm2(kb2, K + fa2Kv<D>(nt * 8 + (lane & 7), k2 * 32 + ((lane >> 3) & 1) * 8));
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) mma16816h(sh[mt][nt], qa[mt][k2 * 2], kb2[0], kb2[1]);
              continue;
            }
          }
          uint32_t kb4[4];
          ldsm4(kb4, K + fa2Kv<D>(nt * 8 + (lane & 7), k2 * 32 + (lane >> 3) * 8));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(sh[mt][nt], qa[mt][k2 * 2], kb4[0], kb4[1]);
            if (k2 * 2 + 1 < D / 16) mma16816h(sh[mt][nt], qa[mt][k2 * 2 + 1], kb4[2], kb4[3]);
          }
        }
      }
    }
    // (skipping the rescale when no row of the warp moved its max - a vote, each factor then exactly 1 - is
    // byte-identical and slower: 2211 -> 2251 ms of AF3's grid attention at 1,044 tokens, 111 -> 123 ms of
    // AF2's MSA column attention)
    // SPEC (speculative softmax, BioIR's ClaudeKit kernel's idea): a tile whose every row stays within 2^8 of the warp's
    // running maximum keeps it - its P exponentiated against the stale maximum (at most 2^8, an f16), the cross-lane
    // maximum, the two rescale exponentials and the O and l rescale skipped; any row past it takes the full step for
    // the warp (the first tile always). o / l is the same softmax whichever reference P was taken against
    // 🔴 The f16 accumulators (ACC16) take P against the maximum + 8 - 2^-8 at most - so that n keys of |V| sum within f16's
    // 65,504; a maximum kept stale gives that back. At a rise of 8 P reached 1, and 2,064 keys of V = 32 overflowed to inf,
    // silently (WARP's probe). They keep it for a rise of 4 (P <= 1/16; n |V| up to a million), +0.1-0.3% of an A100's trunk
    // over 8 (2: +0.2-0.7%); past that sum the accumulators are ~10% off by rounding alone, with or without SPEC
#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif
    constexpr float SPEC_RISE = ACC16 ? LF_SPEC_RISE16 : 8.f;
    __half2 hn[MT][2];
    float t0_[MT], t1_[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
    }
    bool full = true;
    if constexpr (SPEC) {
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) over |= t0_[mt] > mx[mt][0] + SPEC_RISE || t1_[mt] > mx[mt][1] + SPEC_RISE;
        full = __any_sync(~0u, over);
        if (!full) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(mx[mt][1] + (ACC16 ? 8.f : 0.f)); }
        }
      }
    }
    uint32_t v8[4], vb[2][4];
    if constexpr (D != 8) ldsm4t(vb[0], V + fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
    if (full) {
  #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (tile == 0) {
          float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
          mx[mt][0] = n0; mx[mt][1] = n1;
          hn[mt][0] = __float2half2_rn(n0 + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(n1 + (ACC16 ? 8.f : 0.f));
        } else {
          float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
          float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
          mx[mt][0] = n0; mx[mt][1] = n1;
          if constexpr (ACC16) {
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
  #pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
          } else {
  #pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          }
          lsum0[mt] *= c0; lsum2[mt] *= c1;
          hn[mt][0] = __float2half2_rn(n0 + (ACC16 ? 8.f : 0.f)); hn[mt][1] = __float2half2_rn(n1 + (ACC16 ? 8.f : 0.f));
        }
      }
    }
#pragma unroll
    for (int t = 0; t < BK / 16; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // (a quarter to all of these on the FMA pipe instead of the MUFU - 2^x as a cubic in f16, 2^round(x) laid into
        // the exponent; relRMS 3.5-4.0e-4 from the f32 reference against 3.3e-4 - was measured 1-14% SLOWER at 1,000
        // and 4,000 tokens: the MUFU is busy as often as the tensor pipe, but neither binds, and the cubic's nine
        // instructions a pair cost more issue than the MUFU's waits)
        pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
        pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
        pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
        pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
      }
      if constexpr (D == 8) {
        if (t % 2 == 0) ldsm4t(v8, V + fa2Kv<D>((t + (lane >> 4)) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), 0));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(o[mt][0], pa[mt], v8[(t % 2) * 2], v8[(t % 2) * 2 + 1]);
      }
#pragma unroll
      for (int et = 0; et < (D == 8 ? 0 : D / 8); et += 2) {
        const int cur = (t * (D / 16) + (et >> 1)) & 1;
        if (et + 2 < D / 8) ldsm4t(vb[cur ^ 1], V + fa2Kv<D>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8));
        else if (t + 1 < BK / 16) ldsm4t(vb[cur ^ 1], V + fa2Kv<D>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          if constexpr (ACC16) { mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]); mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]); }
          else { mma16816(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]); mma16816(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]); }
        }
      }
    }
    }
    if constexpr (ONE) {
      __syncthreads();                // every warp is done with the stage: the next tile goes in
      if (tile + 1 < tiles) storeR();
      __syncthreads();
    }
  }
#if LF_GATE_OUT_SM12
  static_assert(!NOGATE || !GATE_SM, "NOGATE: no gate rows copied into the stages");
  if constexpr (NOGATE) {
    if constexpr (!ONE) { __syncthreads(); }     // (as below without the gate's loads: every warp past the last tile before its stage takes the output)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        int e = et * 8 + tig * 2;
        float o0, o1, o2, o3;
        if constexpr (ACC16) {
          const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
          o0 = f0.x; o1 = f0.y; o2 = f1.x; o3 = f1.y;
        } else { o0 = o[mt][et][0]; o1 = o[mt][et][1]; o2 = o[mt][et][2]; o3 = o[mt][et][3]; }
        half* Ys = (half*)smem + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
        auto cv = [](float x, float y) {
          if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y); else return __floats2bfloat162_rn(x, y);
        };
        using OT2 = decltype(cv(0.f, 0.f));
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + g) * (D + 8) + e) = cv(o0 * inv0, o1 * inv0);
        *reinterpret_cast<OT2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = cv(o2 * inv1, o3 * inv1);
      }
    }
  } else {
#endif
  if constexpr (GATE_SM) { cpWait<0>(); __syncthreads(); }
  half2 ga[MT][D / 8], gb[MT][D / 8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = ib(mt), i1 = i0 + 8;
    if constexpr (GATE_SM) {
      const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE + G_OFF) + (size_t)rg * BQ * D;
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        int e = et * 8 + tig * 2;
        ga[mt][et] = *reinterpret_cast<const half2*>(G + (i0 - q0) * D + e);
        gb[mt][et] = *reinterpret_cast<const half2*>(G + (i1 - q0) * D + e);
      }
    } else {
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        int e = et * 8 + tig * 2;
        ga[mt][et] = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
        gb[mt][et] = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
      }
    }
  }
  if constexpr (!GATE_SM && !ONE) __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float inv0 = (OUT8 ? 2.f : 1.f) / lsum0[mt], inv1 = (OUT8 ? 2.f : 1.f) / lsum2[mt];
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      float2 a = __half22float2(ga[mt][et]), b2 = __half22float2(gb[mt][et]);
      float o0, o1, o2, o3;
      if constexpr (ACC16) {
        const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
        o0 = f0.x; o1 = f0.y; o2 = f1.x; o3 = f1.y;
      } else { o0 = o[mt][et][0]; o1 = o[mt][et][1]; o2 = o[mt][et][2]; o3 = o[mt][et][3]; }
      // staged in the warp's own slice of the (now idle) stage memory, written below as whole rows
      half* Ys = (half*)smem + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, half> || OUT8) return __floats2half2_rn(x, y); else return __floats2bfloat162_rn(x, y);
      };
      using OT2 = decltype(cv(0.f, 0.f));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g) * (D + 8) + e) =
          cv(o0 * inv0 * sigm(a.x), o1 * inv0 * sigm(a.y));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) =
          cv(o2 * inv1 * sigm(b2.x), o3 * inv1 * sigm(b2.y));
    }
  }
#if LF_GATE_OUT_SM12
  }
#endif
  // the warp's 16 MT rows of this head, 2 D bytes each, as 16-byte stores (D / 8 lanes a row) rather than
  // 4 bytes in each of 8 rows; every warp is past the loop's last barrier, so the stages are free
  static_assert((size_t)WARPS * RR * 16 * MT * (D + 8) * 2 <= 2 * STAGE, "the output staging fits in the stages");
  __syncwarp();
  {
    const half* Ys = (const half*)smem + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
    constexpr int PER = D / 8, ROWS_AT = 32 / PER;
#pragma unroll
    for (int r0 = 0; r0 < 16 * MT; r0 += ROWS_AT) {
      // (a width that does not divide the warp - 48: six lanes a row, five rows a step - leaves lanes 30 and 31 idle; they
      // stored the next warp's rows from its staging before that warp had written them, and past the last warp's)
      int r = r0 + lane / PER, c = (lane % PER) * 8;
      int i = q0 + warp * 16 * MT + r;
      if ((32 % PER == 0 || (lane < ROWS_AT * PER && r < 16 * MT)) && live && i < n) {
        OT* to = out + rl * outRowStride + (size_t)i * outPosStride + h * D + c;
        const uint4 y = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
        if constexpr (OUT8) *reinterpret_cast<uint2*>(to) = e4m3Pack8(y); else *reinterpret_cast<uint4*>(to) = y;
      }
    }
  }
}
// the unmasked, dense 32-wide grid attention through flashGrid2R (4 warps, 48-key tiles): --bench-grid on the
// A100 0.884 -> 0.753 ms at 500 tokens, 6.34 -> 5.02 at 1000 (80.7 -> 102 TFLOP/s), output relRMS 3.9e-4 from
// the f32-score kernel's. Three or four tiles a warp spill (0.95-1.0 ms at 500); eight warps of one tile with
// f16 scores reach 0.764.
// It runs as 2 warps x 2 grid rows a block (RR 2): 64-query tiles pad a row less than 128-query ones (1,044
// queries are 1,088 against 1,152) while the two rows share the bias tile, so K/V and bias traffic stay the
// 4-warp form's - 6.27 -> 5.87 ms at 1,044 tokens, 0.251 -> 0.215 at 300, level at 500 (512 either way);
// bit-identical to RR 1. Software-pipelining the loop (tile t+1's Q K^T beside tile t's softmax and P V,
// three stages of shared memory) was measured and is slower: bit-identical, but 6.29 -> 6.79 ms at 1,044
// tokens with 32-key tiles (the occupancy the 48-key form keeps with two stages), and 5.77 -> 7.58 at 48
// keys where the third stage costs a block an SM - three warps a scheduler already overlap one warp's
// softmax with another's MMAs.
// the blocks' order (flashGrid2R's sw): four row groups a query tile once a head's bias (n^2 halves) is past ~24 MB of
// L2 - --bench-grid at 256 rows 75.6 -> 72.3 ms at 8,000 tokens, 42.5 -> 40.3 at 6,000, level at 3,000 and ~1% behind
// at 1,000; byte-identical (the same blocks, another order)
// (three warps a block - 96 queries, K and V a third less L2 traffic a score, still 12 warps an SM - measured level at
// 6,000 tokens and 12% behind at 1,000: past the L2 (66% busy in Nsight Compute) the kernel is latency-bound at 168
// registers a thread, three blocks an SM; key tiles of 32, 64 or 80 are 2-5% behind 48 at 6,000 too)
// FA2_HEAD_FAST (AF2's binary, with LF_ACC16): the blocks' order below 3,500 tokens, flashGrid2R's sw < 0
#ifndef FA2_HEAD_FAST
#define FA2_HEAD_FAST LF_ACC16
#endif
inline int FA2_SW_SMALL = FA2_HEAD_FAST ? -1 : 0;      // (the blocks' order below 3,500 tokens)
// Zero-pad swizzled-bias 64-key Ampere (sm_80/sm_86/sm_87) grid attention for D=32, WARPS=2, BK>=48, MT=2, RR=2,
// !NB, !ONE, SPEC=true, A16=true, OT in {half, __nv_bfloat16}, non-null bias, 16 B aligned pointers, 8-half strides:
// - Runtime gate: bf16Kernels() && ccOf() >= 80 && ccOf() < 89 && n >= 384 && fitsSmem(49152)
//   (sm_89/sm_90/sm_100/sm_120 dispatch untouched; n >= 384 is the 2 * lcm(48, 64) boundary that avoids small-n
//   3-vs-4 CTA/SM occupancy loss on A30 while accelerating N=384, 512, 960, 1025+).
// - 48 KB double-buffered SMEM (2 x 24 KB, 0 B static SMEM): seats 3 CTAs/SM (12 warps/SM) on 164 KB sm_80
//   and 2 CTAs/SM (8 warps/SM) on 100 KB sm_86 via fitBlocks(3, 49152).
// - Zero-pad 128 B-aligned XOR-swizzled bias SMEM (LDB=64, 0 bank conflicts on cp.async & ldmatrix.x4).
// - Single-pointer cp.async issue + peeled last tile (no tail key-masking or gate branch in hot loop).
// - Coalesced uint4 Q prologue via idle Stage 1 SMEM when !qBias (FP16 scale * LOG2E; FP32 path when qBias != nullptr)
//   + last-tile overlapped cp.async gate prefetch.
// - Persistent half2 speculative softmax (LF_SPEC_RISE16) + per-tile HMMA.16816.F16 row-sum accumulated in FP32
//   across tiles + sigmH gate sigmoid.
// Opt-out: --define=LF_FLASH64_SM80=0 compiles this kernel out and restores the 48-key flashGrid2R path.
#ifndef LF_FLASH64_SM80
#define LF_FLASH64_SM80 1
#endif
#if LF_FLASH64_SM80
__device__ __forceinline__ void fa2Cp16u(uint32_t d, const void* s, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
#else
  (void)d; (void)s; (void)ok;
#endif
}
template <class OT = __nv_bfloat16>
__global__ void __launch_bounds__(128, fitBlocks(3, 49152))
flashGrid2R64K(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, OT* __restrict__ out, int n, int heads, float scale, const float* qBias, size_t rowsTotal,
    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, WARPS = 2, RR = 2, MT = 2, BK = 64, BQ = 64, LDK = 32, LDB = 64, NTR = 64;
  constexpr size_t STAGE = (size_t)RR * 2 * BK * LDK * 2 + (size_t)BQ * LDB * 2;
  static_assert(STAGE == 24576, "2-stage SMEM is exact 48 KB");
  static_assert((size_t)RR * BQ * D * 2 <= STAGE, "gate buffer fits in idle stage");
  static_assert((size_t)WARPS * RR * (16 * MT) * (D + 8) * 2 <= STAGE, "output staging fits in idle stage");
  extern __shared__ __align__(16) unsigned char smem[];
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  const int warp = tr >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rowsTotal + RR - 1) / RR;
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / ((unsigned)sw * nq), within = r % ((unsigned)sw * nq);
    const unsigned left = ph - group * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * (unsigned)sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    const unsigned ph = (unsigned)perHead;
    b = (blockIdx.y % (unsigned)heads) * ph + blockIdx.y / (unsigned)heads; qt = blockIdx.x;
  }
  const int h = (int)(b / (unsigned)perHead);
  size_t rl = (size_t)(b % (unsigned)perHead) * RR + rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t kvSm0 = smBase + (uint32_t)((rg * 2 * BK * LDK + fa2Kv<D>(kvRow0, kvCol0)) * 2);
  const int bQi0 = (int)threadIdx.x >> 3, bCol0 = ((int)threadIdx.x & 7) * 8;
  const uint32_t bSm0 = smBase + (uint32_t)((RR * 2 * BK * LDK + bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);
  const half* kvPtr0 = base + (size_t)kvRow0 * posStride + Wd + kvCol0;
  const half* bPtr0 = biasHead + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + bCol0;
  const size_t kvStep = (size_t)BK * posStride, kvStepK = (size_t)16 * posStride, bStepK = (size_t)16 * biasStride;

  auto issueFast = [&](int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const half* src = kvPtr0 + (size_t)k * kvStepK;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * 16 * 32 * 2);
      fa2Cp16u(dst, src, true);
      fa2Cp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, true);
    }
    kvPtr0 += kvStep;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = (q0 + bQi0 + k * 16) < n;
      fa2Cp16u(bSm0 + stOff + (uint32_t)(k * 16 * 64 * 2), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    bPtr0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = j0 + kvRow0 + k * 16 < n;
      const half* src = ok ? (kvPtr0 + (size_t)k * kvStepK) : base;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * 16 * 32 * 2);
      fa2Cp16u(dst, src, ok);
      fa2Cp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = ((q0 + bQi0 + k * 16) < n) && (j0 + bCol0 < n);
      fa2Cp16u(bSm0 + stOff + (uint32_t)(k * 16 * 64 * 2), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = smBase + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * 16, i = q0 + qr;
      const bool ok = i < n;
      fa2Cp16u(gBase + (uint32_t)((qr * D + kvCol0) * 2), ok ? (base + (size_t)i * posStride + 3 * Wd + kvCol0) : base, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) issueFast(0);
  else issueLast(0, 0);

  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][2][4];
  if (!qBias) {
    half* Qs = (half*)(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * 16, i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0) : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Qs + fa2Kv<D>(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + (lane & 15);
      ldsm4(qa[mt][0], Qs + fa2Kv<D>(qr, (lane >> 4) * 8));
      ldsm4(qa[mt][1], Qs + fa2Kv<D>(qr, 16 + (lane >> 4) * 8));
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  uint32_t o[MT][4][2] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT], hm[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = hm[mt][0] = hm[mt][1] = asH2(0xFBFFFBFFu);
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const half *K = (const half*)(smem + st * STAGE) + rg * 2 * BK * LDK;
    const half *V = K + BK * LDK;
    const half *B = (const half*)(smem + st * STAGE) + RR * 2 * BK * LDK;
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, B + brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    uint32_t kb[2][4];
    ldsm4(kb[0], K + fa2Kv<D>(lane & 7, (lane >> 3) * 8));
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 8) ldsm4(kb[cur ^ 1], K + fa2Kv<D>((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }
    uint32_t vb[2][4];
    ldsm4t(vb[0], V + fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
      bm[mt] = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)), asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgt2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
            o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
          }
          const float2 cf = __half22float2(asH2(sc2));
          lsum0[mt] *= cf.x; lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm;
        const uint32_t nmu = asU32(nm);
        hm[mt][0] = asH2(__byte_perm(nmu, nmu, 0x1010u));
        hm[mt][1] = asH2(__byte_perm(nmu, nmu, 0x3232u));
      }
    }

    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // Subtract mxh first, then 8: avoids FP16 rounding drift in half(mxh + 8) across ULP boundaries (e.g. 8188+8 -> 8192 vs 8192+8 -> 8200).
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     hm[mt][0]), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     hm[mt][1]), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hm[mt][0]), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm[mt][1]), h8)));
        mma16816h(lshTile[mt], pa[mt], ONES_H2, ONES_H2);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4) ldsm4t(vb[cur ^ 1], V + fa2Kv<D>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8));
        else if (t + 1 < 4) ldsm4t(vb[cur ^ 1], V + fa2Kv<D>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
          mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      lsum0[mt] += __low2float(asH2(lshTile[mt][0]));
      lsum2[mt] += __low2float(asH2(lshTile[mt][1]));
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) issueFast(st ^ 1);
    else issueLast((tile + 1) * BK, st ^ 1);
    if (warpLive) computeTile(st, tile == 0, false, 0);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) computeTile(st, last == 0, (tiles * BK > n), last * BK);
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(threadIdx.x >> 5) * (16 * MT) * (D + 8);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int r0 = warp * 16 * MT + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      const float y00 = f0.x * inv0 * sigmH(a.x), y01 = f0.y * inv0 * sigmH(a.y);
      const float y10 = f1.x * inv1 * sigmH(b2.x), y11 = f1.y * inv1 * sigmH(b2.y);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * (D + 8) + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * (D + 8) + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 16 * MT; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8;
    const int i = q0 + warp * 16 * MT + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
  __trap();
#endif
}
template <class OT>
inline bool flashGrid2R64Run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows,
                             float scale, const float* qBias, size_t rowStride = 0, size_t posStride = 0,
                             size_t outRowStride = 0, size_t outPosStride = 0) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  const int cc = ccOf();
  // (four heads: trunk -0.5 to -1.0% at 400 tokens, level at 600, +0.3% at 1,000 on an A100; Mol-1's eight -1.1, -0.6 and -0.4%)
  if (heads <= 4 && n > 640) return false;
  if (!bf16Kernels() || cc < 80 || cc >= 89 || !bias || n < 384 || heads <= 0 || rows == 0 || (stride % 8) != 0) return false;
  const size_t W = (size_t)heads * 32;
  if (!posStride) { rowStride = (size_t)n * 4 * W; posStride = 4 * W; outRowStride = (size_t)n * W; outPosStride = W; }
  if ((rowStride % 8) != 0 || (posStride % 8) != 0 || (outRowStride % 8) != 0 || (outPosStride % 8) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  constexpr int BYTES = 49152;
  if (!fitsSmem(BYTES)) return false;
  static LF_TLS bool attr = false;
  if (!attr) {
    if (capturingNow()) return false;
    if constexpr (std::is_same_v<OT, half>) smemAttr((flashGrid2R64K<half>), BYTES);
    else smemAttr((flashGrid2R64K<__nv_bfloat16>), BYTES);
    attr = true;
  }
  const size_t per = 65535 / heads * 2;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((n + 63) / 64, (unsigned)((r + 1) / 2 * heads));
    if constexpr (std::is_same_v<OT, half>) {
      flashGrid2R64K<half><<<grid, 128, BYTES, STREAM>>>(
        qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, n >= 3500 ? 4 : FA2_SW_SMALL);
    } else {
      flashGrid2R64K<__nv_bfloat16><<<grid, 128, BYTES, STREAM>>>(
        qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, n >= 3500 ? 4 : FA2_SW_SMALL);
    }
  }
  return true;
}
#endif
template <int D, int WARPS, int BK, int MT = 2, int RR = 1, bool NB = false, bool ONE = false, class OT = half, bool SPEC = false, bool A16 = (bool)LF_ACC16>
void flashGrid2RRun(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale,
                    const float* qBias, size_t rowStride = 0, size_t posStride = 0, size_t outRowStride = 0,
                    size_t outPosStride = 0) {
#if LF_FLASH64_SM80
  if constexpr (D == 32 && WARPS == 2 && BK >= 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
                (std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>)) {
    if (flashGrid2R64Run<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride))
      return;
  }
#endif
  constexpr int BQ = 16 * MT * WARPS;
  const size_t W = (size_t)heads * D;
  if (!posStride) { rowStride = (size_t)n * 4 * W; posStride = 4 * W; outRowStride = (size_t)n * W; outPosStride = W; }
  // (the output is staged in the stages' memory, and one stage (ONE) can be smaller than its tiles' staging - four
  // tiles a warp overflowed it, an illegal access)
  const int bytes = std::max((ONE ? 1 : 2) * (int)fa2Stage<D, WARPS, BK, MT, RR>(), WARPS * RR * 16 * MT * (D + 8) * 2);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((flashGrid2R<D, WARPS, BK, MT, RR, NB, ONE, OT, SPEC, A16>), bytes); attr = true; }
  const size_t per = 65535 / heads * RR;     // (rows a launch: grid.y stops at 65,535, which a deep AF2 alignment reaches)
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((n + BQ - 1) / BQ, (unsigned)((r + RR - 1) / RR * heads));
    flashGrid2R<D, WARPS, BK, MT, RR, NB, ONE, OT, SPEC, A16><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(
      qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
      rowStride, posStride, outRowStride, outPosStride, n >= 3500 ? 4 : FA2_SW_SMALL);
  }
}
// 64-key tiles for the dense 32-wide grid attention where an SM holds two of its blocks (an A100, a Hopper part): on
// the A100 4-7% faster than 48 at every length measured - 256 to 8,192 tokens, 0.145 against 0.156 ms at 256, 4.59 against
// 4.93 at 1,024, 69.7 against 73.4 at 8,192 (256 rows, --bench-grid) - where the note above had 48 ahead at 6,000 for an
// older kernel; a 100 KB-an-SM part (an A6000, an L4, an RTX PRO 6000) would hold one 64-key block where it holds two
// of 48. (BioIR's sm_80 triangle attention takes 64-key tiles.)
// ...and its speculative softmax (flashGrid2R's SPEC; BioIR's ClaudeKit kernel's idea): --bench-grid 9.72 -> 9.36 ms at
// 3,072 tokens, 38.5 -> 37.0 at 6,144 (256 rows); a whole trunk pass at 2,964 tokens its two grid stages 6.85 -> 6.69 s
// each; 5CAJ self-templated 0.005 A from the plain softmax. The 48-key form too (a 100 KB-an-SM card's - an A6000, or an
// L4 with FP8 off): on a Colab L4 17.4-17.9 against 19.1-19.3 ms at 2,048 tokens, level at 512 (three alternations each;
// 256 rows); on the A100 9.65 against 10.19 at 3,072
inline bool flash2RWideKeys() {
  static const bool v = [] {
    int dev, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    const size_t block = std::max(2 * fa2Stage<32, 2, 64, 2, 2>(), (size_t)2 * 2 * 16 * 2 * (32 + 8) * 2);
    return (size_t)perSm >= 2 * (block + 1024);            // (1 KB a block the driver reserves)
  }();
  return v;
}
// ...and for n keys: 64-key tiles unless 48-key ones pad n meaningfully less (a 64-key tile is ~2.4% cheaper a key where
// both fit exactly - 384, 768). On the A100, 48 against 64 (two rows a block, SPEC): the grid attention (rows = n)
// 0.182 / 0.191 ms at 261 tokens, 0.294 / 0.318 at 330, level at 600, 4.343 / 4.245 at 1,000; AF2's MSA row attention
// (512 rows, n keys) 0.280 / 0.293 at 261, 0.445 / 0.481 at 330, 0.928 / 0.999 at 600, 1.897 / 1.928 at 900, 1.193 / 1.134
// at 700 (64 there)
// (fable 129c74ce / e67eb7e) The f16 P V accumulators (A16) where an SM holds FOUR blocks of the 48-key form (an A100's 164 KB,
// an H100's 228 when it does not run flash90). On older 100 KB cards (sm_86/sm_89, or sm_120/sm_121 JIT'd from older PTX
// without fitBlocks clamping where minBlocks=4 squeezed registers to 128 and spilled 16 B, taking RTX PRO 6000 Protenix-2
// at 512 tokens 327 -> 435 ms) it keeps the f32 accumulators. On GeForce/Workstation Blackwell (cc 120 RTX 5090 / PRO 6000,
// cc 121 GB10) compiled natively (ptxVersion >= 120), fitBlocks relaxes A16 launch_bounds to 2 blk/SM (188 regs, 0 spills,
// BK=48) or 3 blk/SM (149 regs, 0 spills, BK=32). Attention-internal f16 accumulation (the precision policy's allowance).
// --define=LF_FA2_A16=0: never; --define=LF_FA2_A16_SM12=0: off on sm_12x
#ifndef LF_FA2_A16
#define LF_FA2_A16 1
#endif
inline bool flash2RA16() {
  static const bool on = [] {
    int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    const size_t block = std::max(2 * fa2Stage<32, 2, 48, 2, 2>(), (size_t)2 * 2 * 16 * 2 * (32 + 8) * 2);
    if (!LF_FA2_A16) return false;
    if ((size_t)perSm >= 4 * (block + 1024)) return true;
    if constexpr (LF_FA2_A16_SM89 != 0) {
      const int cc = ccOf();
      if (cc == 89) {
        // Require native sm_89 compilation target (ptxVersion == 89), not compute_80 JIT PTX without fitBlocks.
        cudaFuncAttributes attr;
        CK(cudaFuncGetAttributes(&attr, flashGrid2R<32, 2, 48, 2, 2, false, false, half, true, true>));
        return attr.ptxVersion == 89;
      }
    }
    if constexpr (LF_FA2_A16_SM12 != 0) {
      const int cc = ccOf();
      if (cc == 120 || cc == 121) {
        // Prove native sm_120/sm_121 device code with fitBlocks was compiled in (not sm_89/sm_90 PTX with minBlocks=4).
        cudaFuncAttributes attr;
        CK(cudaFuncGetAttributes(&attr, flashGrid2R<32, 2, 48, 2, 2, false, false, half, true, true>));
        return attr.ptxVersion >= 120;
      }
    }
    return false;
  }();
  return on;
}
// the 32-key form of it, by card (LF_FA2_A16_SM12's and LF_FA2_A16_SM89's notes)
constexpr bool FA2_BK32 = LF_FA2_A16_SM12 == 2 || LF_FA2_A16_SM89 != 0;
inline bool fa2Bk32() {
  static const bool on = [] {
    const int cc = ccOf();
    return (LF_FA2_A16_SM12 == 2 && (cc == 120 || cc == 121))
        || (cc == 89 && (LF_FA2_A16_SM89 == 2 || (LF_FA2_A16_SM89 == 1 && gemm16Sms() <= 70)));
  }();
  return on;
}
inline bool flash2RWideKeysFor(int n) {
  if (!flash2RWideKeys()) return false;
  const int p64 = (n + 63) / 64 * 64, p48 = (n + 47) / 48 * 48;
  return p64 <= 1.025 * p48;
}
// (32: the biased form's 32-key tiles, the bias-free form's 48 - Colab T4 --bench-grid, against 48 for both: biased
// 0.79 / 0.83 / 0.93 the time at 261 / 512 / 1,024 tokens, bias-free level. Four warps of one query tile each at 32
// keys measured the same; 16 keys, and two register-staged stages (one barrier a tile), won at one length and lost at
// another; the 64-key and off arms removed in 40aeaf6)
// a T4's (register-staged) unmasked 32-wide grid attention through flashGrid2R's one-stage form - two query tiles a
// warp at a register-staged kernel's footprint; false: not taken
// will flash2R1Strided take this device's unmasked 32-wide attention (so a caller may pass no bias at all)
inline bool flash2R1Takes() { return fitsSmem(fa2Stage<32, 2, 48, 2, 2>()); }
template <bool NB = false>
bool flash2R1Strided(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale,
                     const float* qBias, size_t rowStride = 0, size_t posStride = 0, size_t outRowStride = 0,
                     size_t outPosStride = 0) {
  constexpr int BK = NB ? 48 : 32;
  if (!fitsSmem(fa2Stage<32, 2, BK, 2, 2>())) return false;
  flashGrid2RRun<32, 2, BK, 2, 2, NB, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride);
  return true;
}
template <int D, int WARPS, bool MASKED, int BK = FA_BK, bool REG = false,
          int MINB = (D == 48 && WARPS == 4 && BK == 48 && !REG) ? 4 : 1> void setFlashSmem() {
  static LF_TLS bool done = false;
  if (!done) {
    smemAttr((flashGridHalf<D, WARPS, MASKED, BK, REG, MINB>), (int)((REG ? 1 : 2) * faStage<D, WARPS, BK>()));
    done = true;
  }
}
// FP8 (e4m3) grid attention where the card has FP8 tensor instructions (fp8Tensor): the unmasked, dense 32-wide form
// flashGrid2R takes, its Q K^T and P V in m16n8k32 e4m3 MMAs (half the f16 form's MMAs). Q is rounded to e4m3 as it is
// loaded (scale, log2(e) and a query bias folded in first; on small sm_120 cards by gridInK: GridQ8), K and V by the projection (gridInK's kv8) into K8 and V8
// [row][pos][W], V then by fp8VtK into Vt8 [row][W][NK] - transposed, since there is no 8-bit ldmatrix.trans, each 32-key
// group permuted (logical position p, r = p mod 16, t = r / 4, b = r mod 4, holds physical key 16 * (p / 16) + (b < 2 ?
// 2t + b : 6 + 2t + b)) so a thread's P accumulators are already an m16n8k32 A fragment, the keys padded to 64 with zeros. P = 2^(s - m + 8), in
// [0, 256] (e4m3's range used), rounded to e4m3; l summed from the rounded P by an MMA against ones, so it normalises
// what P V summed. Emulated on the A100 first (q, k, v and P rounded through e4m3: 5CAJ 0.016 A from the f16 fold);
// On Colab's RTX PRO 6000 (--bench-grid, 256 rows): 249 / 301 TFLOP/s at 1,000 / 4,000 tokens against flashGrid2R's
// 207 / 230, output relRMS 3.5e-2 from the f32-score reference (2R's 3.2e-4). In the fold the attention is 262 -> 208 ms
// of a 988-token trunk (+18 of fp8VtK) and 6.43 -> 4.88 s at 2,964 (+0.17): the trunk 750 -> 707 ms and 11.18 -> 9.82
// s; 5CAJ self-templated 0.171 -> 0.170 A, 1BRS 0.485 both, 1TIM 1.007 -> 1.006 (chunked, under the since-removed --big, the same),
// a single-sequence 68-mer 0.054 A from the f16 fold. 🔴 Its block asks for two an SM (__launch_bounds__ ..., 2): Q
// rounded to e4m3 in the kernel took it to 97 registers, ONE 12-warp block an SM, and 30% slower than the same kernel
// reading a pre-rounded Q at 80. (CUDA 12.8 on: the f16-accumulating e4m3 MMA)
#ifndef LF_FP8_ATTN
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define LF_FP8_ATTN 1
#else
#define LF_FP8_ATTN 0
#endif
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && LF_FP8_ATTN
#define LF_FP8_DEVICE 1
#else
#define LF_FP8_DEVICE 0
#endif
#if LF_FP8_DEVICE
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef LF_FLASH8_NOSPILL
#define LF_FLASH8_NOSPILL 1
#endif
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d1, d3;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {    // two f16 -> two e4m3 in the low 16 bits (lo, hi)
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
#endif
// Vt8 [row][W][NK] from V8 [row][pos][W] (both e4m3): a block a 64-key group of one row, the group staged transposed
// (rows of 65 bytes: a lane's sixteen dims land in eight banks) in that permuted order (above), padding zero
__global__ void __launch_bounds__(256) fp8VtK(const uint8_t* __restrict__ V8, uint8_t* __restrict__ Vt8, int n, int NK, int W) {
  constexpr int LD = 65;
  extern __shared__ __align__(16) unsigned char vs[];             // [W][LD]
  const size_t r = blockIdx.y; const int k0 = blockIdx.x * 64, W16 = W / 16;
  for (int u = threadIdx.x; u < 64 * W16; u += 256) {
    int lk = u / W16, c = (u % W16) * 16, pos = k0 + lk;
    uint4 v = pos < n ? *reinterpret_cast<const uint4*>(V8 + (r * n + pos) * (size_t)W + c) : make_uint4(0, 0, 0, 0);
    int g = lk & 31, p = (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
#pragma unroll
    for (int i = 0; i < 16; ++i) vs[(c + i) * LD + p] = b[i];
  }
  __syncthreads();
  for (int u = threadIdx.x; u < W * 4; u += 256) {
    int hd = u >> 2, p0 = (u & 3) * 16;
    uint32_t w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t x = 0;
#pragma unroll
      for (int b = 0; b < 4; ++b) x |= (uint32_t)vs[hd * LD + p0 + q * 4 + b] << (8 * b);
      w[q] = x;
    }
    *reinterpret_cast<uint4*>(Vt8 + (r * W + hd) * (size_t)NK + k0 + p0) = make_uint4(w[0], w[1], w[2], w[3]);
  }
}
// K8 and V8 (e4m3, [pair][W]) out of a projection's f16 q, k, v, gate ([pair][4W]): the wide pair's, whose projection is cuBLAS's
__global__ void packKv8K(const half* __restrict__ qkvg, uint8_t* __restrict__ K8, uint8_t* __restrict__ V8, size_t pairs, int W) {
#if LF_FP8_DEVICE
  const size_t u = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const int W8 = W / 8;      // (eight channels a thread, K and V)
  if (u >= pairs * W8) return;
  const size_t p = u / W8; const int c = (int)(u % W8) * 8;
  const half* s = qkvg + p * (4 * (size_t)W) + W + c;
  const uint4 k = *reinterpret_cast<const uint4*>(s), v = *reinterpret_cast<const uint4*>(s + W);
  *reinterpret_cast<uint2*>(K8 + p * W + c) = make_uint2(e4m3x2(k.x) | e4m3x2(k.y) << 16, e4m3x2(k.z) | e4m3x2(k.w) << 16);
  *reinterpret_cast<uint2*>(V8 + p * W + c) = make_uint2(e4m3x2(v.x) | e4m3x2(v.y) << 16, e4m3x2(v.z) | e4m3x2(v.w) << 16);
#endif
}
// flash8's one barrier a tile and staged 16-byte epilogue: sm_120 only (an L40S's trunk was 0.5-1% slower with the epilogue)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
#define F8_STAGED 1
#else
#define F8_STAGED 0
#endif
// flash8's last key tile apart from the loop, and its padding not computed (sm_120, where it was measured): the keys past n
// have a score of -inf and a P of zero whatever is multiplied, so their Q K^T products, exponentials and (a half of 32 keys
// that is all padding) P V products are left out - the same bytes - and the tiles before it test nothing.
// The kernel at 200, 400, 600, 800, 1,000, 1,200 and 1,400 tokens, rows = n: -7.6 / -6.3 / -5.6 / -5.2 / -4.2 / -1.7 / -1.7%
// (SPEC from 1,024). -DLF_F8_LAST=0: as before
#ifndef LF_F8_LAST
#define LF_F8_LAST 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && LF_F8_LAST
#define F8_LAST 1
#define F8_ISLAST last
#define F8_PAD(key) (last && (key) >= live)                         // (from this key on the tile is padding)
#else
#define F8_LAST 0
#define F8_ISLAST (tile == tiles - 1)
#define F8_PAD(key) false
#endif
// LF_F8_HEADC (sm_120, the form without SPEC): the head the fast index of the blocks, at compile time. The order itself is worth
// nothing here (as a run-time choice: -0.1 to -0.6%); with it the compiler schedules the tile loop in 325 instructions
// instead of 340 (the QMMAs' NOPs filled), which is the gain. The same bytes. -DLF_F8_HEADC=0: as before
#ifndef LF_F8_HEADC
#define LF_F8_HEADC 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && LF_F8_HEADC
#define F8_HEADC 1
#else
#define F8_HEADC 0
#endif
// LF_F8_HOIST (sm_120's flash8 of four warps and one tile, with LF_F8_LAST): what the tile loop spends beside its arithmetic.
// A thread copies one K chunk, one V chunk and one or two bias chunks a tile, so their stage offsets and first sources are made
// once and a tile adds its j0 (the issue 92 instructions -> about 40); the loop's tiles are never the last, so they issue
// without a test; and the form of 1,024 tokens and more issues after its running maximum, not at the barrier. The same copies,
// the same bytes; the loop 307 -> 249 instructions (328 -> 295 from 1,024 tokens), no spill in it. The kernel, rows = n:
// 200 -3.9%, 400 -4.5%, 1,000 -4.8%, 1,400 -4.1%. -DLF_F8_HOIST=0: as before
#ifndef LF_F8_HOIST
#define LF_F8_HOIST 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && LF_F8_HOIST && F8_LAST && F8_STAGED && LF_FLASH8_NOSPILL
#define F8_HOIST 1
#else
#define F8_HOIST 0
#endif
#if LF_GATE_OUT_SM12
template <int WARPS, int BK, int MT, int RR, bool SPEC = false, bool NOGATE = false>     // (NOGATE: go12's, O / l ungated)
#else
template <int WARPS, int BK, int MT, int RR, bool SPEC = false>
#endif
__global__ void __launch_bounds__(WARPS * RR * 32, 2) flash8(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8,
    const uint8_t* __restrict__ Vt8, const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK,
    int heads, size_t rows, float scale, const float* __restrict__ qBias, int sw, bool q8 = false) {   // q8: the queries are e4m3 already (GRID_Q8)
#if LF_FP8_DEVICE
  constexpr int D = 32, BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32, LDB = BK + 8;
  constexpr int KROW = D, VROW = BK;                                  // bytes: a key's row, a dim's row of the tile
  constexpr int KT = BK * KROW, VT = D * VROW;                        // a tile's K and V bytes, per grid row
  constexpr size_t STAGE = (size_t)RR * (KT + VT) + (size_t)BQ * LDB * 2;
  extern __shared__ __align__(16) unsigned char smem[];
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  const int warp = tr >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rows + RR - 1) / RR;
  // sw > 0: flashGrid2R's block order - one head's blocks walk sw row groups across each query tile, so the resident
  // blocks share a bias tile once a head's bias is past the L2 (205 MB a head at 10,127 tokens, the 6000's L2 128):
  // that fold's trunk pass 350 -> 296 s, byte-identical (--bench-grid at 8,000 tokens: sw 4 309 TFLOP/s against 0's 301)
  unsigned b = blockIdx.y, qt = blockIdx.x;                          // (32-bit: a block count fits, and 64-bit spilled)
#if F8_HEADC
  // (the heads of one row group back to back in the form under 1,024 tokens - see LF_F8_HEADC)
  if constexpr (!SPEC) b = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
#endif
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
  }
  const int h = (int)(b / (unsigned)perHead); size_t rl = (size_t)(b % (unsigned)perHead) * RR + rg;
  const bool live = rl < rows; if (!live) rl = rows - 1;
  const int W = heads * D;
  const int q0 = (int)qt * BQ;
  auto Kst = [&](int s) { return smem + s * STAGE + (size_t)rg * (KT + VT); };
  auto Vst = [&](int s) { return Kst(s) + KT; };
  auto Bst = [&](int s) { return (half*)(smem + s * STAGE + (size_t)RR * (KT + VT)); };
  // K rows 32 bytes: chunk c (0/1) of row r at c ^ ((r >> 2) & 1); V rows BK bytes: chunk c at c ^ ((r >> 1) & (BK/16 - 1))
  auto kOff = [](int r, int c) { return r * KROW + ((c ^ ((r >> 2) & 1)) << 4); };
  auto vOff = [](int r, int c) { return r * VROW + ((c ^ ((r >> 1) & (BK / 16 - 1))) << 4); };
  const uint8_t* kRow = K8 + (rl * n) * (size_t)W + h * D;              // + key * W
  const uint8_t* vRow = Vt8 + ((rl * heads + h) * (size_t)D) * NK;      // + dim * NK + key
#if !LF_FLASH8_NOSPILL
  const half* base = qkvg + (rl * n) * (size_t)(4 * W) + h * D;         // + pos * 4W: q, then (+3W) the gate
  const half* biasHead = bias + (size_t)h * n * biasStride;
#endif
#if F8_HOIST
  constexpr bool HOIST = WARPS == 4 && BK == 64 && MT == 1;                 // (see LF_F8_HOIST)
  const int hKr = tr >> 1, hKc = tr & 1, hVr = tr / (BK / 16), hVc = tr % (BK / 16);
  const int hQi = (int)threadIdx.x / (BK / 8), hBc = ((int)threadIdx.x % (BK / 8)) * 8;
  const uint32_t hKd = (uint32_t)((size_t)rg * (KT + VT) + kOff(hKr, hKc)), hVd = (uint32_t)((size_t)rg * (KT + VT) + KT + vOff(hVr, hVc));
  const uint32_t hBd = (uint32_t)((size_t)RR * (KT + VT) + (size_t)(hQi * LDB + hBc) * 2);
  const uint8_t* const hKp = kRow + (size_t)hKr * W + hKc * 16;       // + j0 * W
  const uint8_t* const hVp = vRow + (size_t)hVr * NK + hVc * 16;      // + j0
  const bool hB0 = q0 + hQi < n, hB1 = (int)threadIdx.x + NT < BQ * (BK / 8) && q0 + hQi + NT / (BK / 8) < n;
  const half* const hBp = bias + ((size_t)h * n + q0 + hQi) * biasStride + hBc;   // + j0 (+ NT / 8 rows for the second)
#else
  constexpr bool HOIST = false;
#endif
  auto issue = [&](int j0, int st) {
#if F8_HOIST
    if constexpr (HOIST) {
      static_assert(BK * 2 == NTR && D * (BK / 16) == NTR && BQ * (BK / 8) >= NT && BQ * (BK / 8) <= 2 * NT, "one K and one V chunk a thread, one or two of bias");
      uint8_t* S = smem + st * STAGE;
      const bool kOk = j0 + hKr < n, bOk = j0 + hBc < n;
      cpAsync16(S + hKd, kOk ? hKp + (size_t)j0 * W : kRow + hKc * 16, kOk);
      cpAsync16(S + hVd, hVp + j0, true);
      cpAsync16(S + hBd, hB0 && bOk ? hBp + j0 : bias, hB0 && bOk);
      if ((int)threadIdx.x + NT < BQ * (BK / 8))
        cpAsync16(S + hBd + (NT / (BK / 8)) * LDB * 2, hB1 && bOk ? hBp + (size_t)(NT / (BK / 8)) * biasStride + j0 : bias, hB1 && bOk);
      cpCommit();
      return;
    }
#endif
    uint8_t* Ks = Kst(st); uint8_t* Vs = Vst(st); half* Bs = Bst(st);
    for (int u = tr; u < BK * 2; u += NTR) {                          // K: BK rows x 2 chunks
      int r = u >> 1, c = u & 1, key = j0 + r;
      cpAsync16(Ks + kOff(r, c), kRow + (size_t)(key < n ? key : 0) * W + c * 16, key < n);
    }
    for (int u = tr; u < D * (BK / 16); u += NTR) {                   // V: D rows x BK/16 chunks (padding is zero)
      int r = u / (BK / 16), c = u % (BK / 16);
      cpAsync16(Vs + vOff(r, c), vRow + (size_t)r * NK + j0 + c * 16, true);
    }
#if LF_FLASH8_NOSPILL
#pragma unroll 1
    for (int u = threadIdx.x; u < BQ * (BK / 8); u += NT) {           // bias: BQ rows x BK/8 chunks (<=2 iters)
      int qi = u / (BK / 8), c = (u % (BK / 8)) * 8, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      cpAsync16(Bs + qi * LDB + c, ok ? bias + ((size_t)h * n + i) * biasStride + j0 + c : bias, ok);
    }
#else
    for (int u = threadIdx.x; u < BQ * (BK / 8); u += NT) {           // bias: BQ rows x BK/8 chunks
      int qi = u / (BK / 8), c = (u % (BK / 8)) * 8, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      cpAsync16(Bs + qi * LDB + c, ok ? biasHead + (size_t)i * biasStride + j0 + c : bias, ok);
    }
#endif
    cpCommit();
  };
  // Q fragments: a0 row g bytes 4tig.., a1 row g+8, a2 row g bytes 16+4tig.., a3 row g+8
  const float qs = scale * LOG2E;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
#if LF_GRID_Q8_DEVICE
    if (q8) return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (rl * n + i) * (size_t)(4 * W)) + h * D + e);
#endif
#if LF_FLASH8_NOSPILL
    const half* qBase = qkvg + (rl * n) * (size_t)(4 * W) + h * D;
    const half* p = qBase + (size_t)i * (4 * W) + e;
#else
    const half* p = base + (size_t)i * (4 * W) + e;
#endif
    float2 a = __half22float2(*reinterpret_cast<const half2*>(p)), c = __half22float2(*reinterpret_cast<const half2*>(p + 2));
    if (qBias) { a.x += qBias[h * D + e]; a.y += qBias[h * D + e + 1]; c.x += qBias[h * D + e + 2]; c.y += qBias[h * D + e + 3]; }
    half2 lo = __floats2half2_rn(a.x * qs, a.y * qs), hi = __floats2half2_rn(c.x * qs, c.y * qs);
    return e4m3x2(*reinterpret_cast<uint32_t*>(&lo)) | e4m3x2(*reinterpret_cast<uint32_t*>(&hi)) << 16;
  };
  uint32_t qa[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    qa[mt][0] = q4(i0, 4 * tig); qa[mt][1] = q4(i1, 4 * tig); qa[mt][2] = q4(i0, 16 + 4 * tig); qa[mt][3] = q4(i1, 16 + 4 * tig);
  }
#if LF_FLASH8_NOSPILL
  float o[MT][D / 8][4] = {}, lsum[MT][2] = {};
#else
  float o[MT][D / 8][4] = {}, lsum[MT][4] = {};
#endif
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  issue(0, 0);
#if F8_LAST
  auto body = [&](const int tile, const bool last) {
    const int live = n - tile * BK;                                    // (the last tile's real keys)
#else
  for (int tile = 0; tile < tiles; ++tile) {
#endif
    int st = tile & 1;
#if F8_STAGED
    // (one barrier a tile: past it every warp is done with the tile before, so its stage can take the next one)
    cpWait<0>();
    __syncthreads();
    if constexpr (!(HOIST && SPEC)) { if (HOIST ? !F8_ISLAST : tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1); }
#else
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); cpWait<1>(); } else cpWait<0>();
    __syncthreads();
#endif
    const uint8_t* Ks = Kst(st); const uint8_t* Vs = Vst(st); const half* Bs = Bst(st);
    uint32_t sh[MT][BK / 8][2];                                        // the scores, starting from the bias
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const half* rowp = Bs + (warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDB + (lane >> 4) * 8;
#pragma unroll
      for (int nt = 0; nt < BK / 8; nt += 2) {
        if (F8_PAD(nt * 8)) { sh[mt][nt][0] = sh[mt][nt][1] = sh[mt][nt + 1][0] = sh[mt][nt + 1][1] = 0xFC00FC00u; continue; }
        uint32_t r4[4]; ldsm4(r4, rowp + nt * 8);
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
      if (F8_ISLAST) {
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          int jg = tile * BK + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
    }
    // S += Q K^T: two 8-key tiles an ldmatrix (keys x 16-byte halves of their 32 dims)
#pragma unroll
    for (int nt = 0; nt < BK / 8; nt += 2) {
      uint32_t kb[4];
      int qm = lane >> 3, key = nt * 8 + (qm >> 1) * 8 + (lane & 7);
#if F8_LAST
      if (last && nt * 8 >= live) continue;                            // (padding: K is zero and the score -inf already)
      ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); if (!last || (nt + 1) * 8 < live) mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
#else
      ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
#endif
    }
    // the running max (rounded to f16, as the f16 kernel's), the rescale; P = 2^(s - (m - 8))
    // SPEC (flashGrid2R's speculative softmax): a tile whose rows stay within 0.5 of the warp's running maximum keeps it -
    // P then at most 2^8.5 = 362, inside e4m3's 448 (where the f16 kernel's P has room for 2^8 of slack, e4m3's has this)
    // (each 16-row tile decides for itself: a warp's shape, 4 warps of one tile or 2 of two, then leaves no trace in the output)
    __half2 hn[MT][2];
    bool full[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) full[mt] = true;
    if constexpr (SPEC) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = *reinterpret_cast<__half2*>(&sh[mt][0][0]), x1 = *reinterpret_cast<__half2*>(&sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, *reinterpret_cast<__half2*>(&sh[mt][nt][0])); x1 = __hmax2(x1, *reinterpret_cast<__half2*>(&sh[mt][nt][1])); }
        const bool over = fmaxf(__low2float(x0), __high2float(x0)) > mx[mt][0] + 0.5f || fmaxf(__low2float(x1), __high2float(x1)) > mx[mt][1] + 0.5f;
        full[mt] = __any_sync(~0u, over);
        if (!full[mt]) { hn[mt][0] = __float2half2_rn(mx[mt][0] - 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] - 8.f); }
      }
    }
    {
  #pragma unroll
      for (int mt = 0; mt < MT; ++mt) if (full[mt]) {
        __half2 x0 = *reinterpret_cast<__half2*>(&sh[mt][0][0]), x1 = *reinterpret_cast<__half2*>(&sh[mt][0][1]);
  #pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, *reinterpret_cast<__half2*>(&sh[mt][nt][0])); x1 = __hmax2(x1, *reinterpret_cast<__half2*>(&sh[mt][nt][1])); }
        float t0 = fmaxf(__low2float(x0), __high2float(x0)), t1 = fmaxf(__low2float(x1), __high2float(x1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
  #pragma unroll
        for (int et = 0; et < D / 8; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
#if LF_FLASH8_NOSPILL
        lsum[mt][0] *= c0; lsum[mt][1] *= c1;
#else
        lsum[mt][0] *= c0; lsum[mt][1] *= c0; lsum[mt][2] *= c1; lsum[mt][3] *= c1;
#endif
        hn[mt][0] = __float2half2_rn(n0 - 8.f); hn[mt][1] = __float2half2_rn(n1 - 8.f);
      }
    }
    if constexpr (HOIST && SPEC) { if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1); }   // (see LF_F8_HOIST)
    // O += P V, 32 keys an MMA
#if LF_FLASH8_NOSPILL
    uint32_t paAll[BK / 32][MT][4];
#pragma unroll
    for (int t = 0; t < BK / 32; ++t) {
      if (F8_PAD(t * 32)) continue;                 // (a half of padding: P is zero)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        auto e = [&](int nt, int hr) {
          if (F8_PAD(nt * 8)) return 0u;            // (2^-inf)
          __half2 d = __hsub2(*reinterpret_cast<__half2*>(&sh[mt][nt][hr]), hn[mt][hr]);
          return e4m3x2(ex2h2(*reinterpret_cast<uint32_t*>(&d)));
        };
        paAll[t][mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
        paAll[t][mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
        paAll[t][mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        paAll[t][mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
      }
    }
#pragma unroll
    for (int t = 0; t < BK / 32; ++t) {
      if (F8_PAD(t * 32)) continue;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma8f_lsum(lsum[mt][0], lsum[mt][1], paAll[t][mt], 0x38383838u, 0x38383838u);  // (e4m3 1.0 = 0x38)
      }
#pragma unroll
      for (int et = 0; et < D / 8; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        ldsm4(vb, Vs + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { mma8f(o[mt][et], paAll[t][mt], vb[0], vb[1]); mma8f(o[mt][et + 1], paAll[t][mt], vb[2], vb[3]); }
      }
    }
#else
#pragma unroll
    for (int t = 0; t < BK / 32; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        auto e = [&](int nt, int hr) {
          __half2 d = __hsub2(*reinterpret_cast<__half2*>(&sh[mt][nt][hr]), hn[mt][hr]);
          return e4m3x2(ex2h2(*reinterpret_cast<uint32_t*>(&d)));
        };
        pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        mma8f(lsum[mt], pa[mt], 0x38383838u, 0x38383838u);           // (e4m3 1.0 = 0x38)
      }
#pragma unroll
      for (int et = 0; et < D / 8; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        ldsm4(vb, Vs + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { mma8f(o[mt][et], pa[mt], vb[0], vb[1]); mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
      }
    }
#endif
#if !F8_STAGED
    __syncthreads();
#endif
#if F8_LAST
  };
  for (int tile = 0; tile < tiles - 1; ++tile) body(tile, false);
  body(tiles - 1, true);
#else
  }
#endif
#if LF_FLASH8_NOSPILL
  const half* base = qkvg + (rl * n) * (size_t)(4 * W) + h * D;
#endif
#if F8_STAGED
  __syncthreads();
  // out = O / l * sigmoid(gate): a warp stages its rows' O / l in the stages' memory (free after the last tile), then a
  // lane loads the gate and stores the output 16 bytes at a time - floats, so nothing is rounded twice
  constexpr int ES = D * 4 + 32, EW = 16 * ES;                         // (32 bytes of padding a row, against bank conflicts)
  static_assert((size_t)WARPS * RR * EW <= 2 * STAGE, "the staged rows fit the stages' memory");
  uint8_t* Es = smem + (size_t)(threadIdx.x >> 5) * EW;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float l0 = lsum[mt][0], l1 = lsum[mt][LF_FLASH8_NOSPILL ? 1 : 2];
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      *reinterpret_cast<float2*>(Es + g * ES + e * 4) = make_float2(o[mt][et][0] / l0, o[mt][et][1] / l0);
      *reinterpret_cast<float2*>(Es + (g + 8) * ES + e * 4) = make_float2(o[mt][et][2] / l1, o[mt][et][3] / l1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * (D / 8); u += 32) {
      const int r = u / (D / 8), e = u % (D / 8) * 8, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (!live || i >= n) continue;
      const float4* v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
#if LF_GATE_OUT_SM12
      if constexpr (NOGATE) {
        const float4 v0 = v[0], v1 = v[1];
        auto pk = [](float x, float y) -> uint32_t { half2 z = __floats2half2_rn(x, y); return *reinterpret_cast<uint32_t*>(&z); };
        *reinterpret_cast<uint4*>(out + (rl * n + i) * (size_t)W + h * D + e) =
          make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w), pk(v1.x, v1.y), pk(v1.z, v1.w));
        continue;
      }
#endif
      const uint4 gt = *reinterpret_cast<const uint4*>(base + (size_t)i * (4 * W) + 3 * W + e);
      auto gated = [](float x, float y, uint32_t f) -> uint32_t {
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
        half2 z = __floats2half2_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
        return *reinterpret_cast<uint32_t*>(&z);
      };
      const float4 v0 = v[0], v1 = v[1];
      *reinterpret_cast<uint4*>(out + (rl * n + i) * (size_t)W + h * D + e) =
        make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
    }
    __syncwarp();
  }
#else
  // out = O / l * sigmoid(gate)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
#if LF_FLASH8_NOSPILL
    float l0 = lsum[mt][0], l1 = lsum[mt][1];
#else
    float l0 = lsum[mt][0], l1 = lsum[mt][2];
#endif
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
#if LF_GATE_OUT_SM12
      if constexpr (NOGATE) {
        if (live && i0 < n)
          *reinterpret_cast<half2*>(out + (rl * n + i0) * (size_t)W + h * D + e) = __floats2half2_rn(o[mt][et][0] / l0, o[mt][et][1] / l0);
        if (live && i1 < n)
          *reinterpret_cast<half2*>(out + (rl * n + i1) * (size_t)W + h * D + e) = __floats2half2_rn(o[mt][et][2] / l1, o[mt][et][3] / l1);
        continue;
      }
#endif
      if (live && i0 < n) {
        float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i0 * (4 * W) + 3 * W + e));
        *reinterpret_cast<half2*>(out + (rl * n + i0) * (size_t)W + h * D + e) =
          __floats2half2_rn(o[mt][et][0] / l0 / (1.f + __expf(-a.x)), o[mt][et][1] / l0 / (1.f + __expf(-a.y)));
      }
      if (live && i1 < n) {
        float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i1 * (4 * W) + 3 * W + e));
        *reinterpret_cast<half2*>(out + (rl * n + i1) * (size_t)W + h * D + e) =
          __floats2half2_rn(o[mt][et][2] / l1 / (1.f + __expf(-a.x)), o[mt][et][3] / l1 / (1.f + __expf(-a.y)));
      }
    }
  }
#endif
#endif
}
// GeForce Blackwell (sm_120 RTX 5090 / sm_121 GB10): f16-accum P@V + lsum flash8 (--approx only).
// 2x64x2x4 (BQ=64, BK=64, RR=4, 48 KB -> 2 blk/SM = 16 warps/SM), 1 __syncthreads()/tile, direct swizzled bias LDS,
// persistent f16 lsum + active (lh > 512 || max|o| > 8192) rescale guard + epilogue fl90::pvOvfDev() sticky fallback,
// exact ex2.approx.f16x2 -> e4m3 (P_SHIFT=2), coalesced uint4 epilogue. --define=LF_FLASH8H_SM12=0 restores base bit-exact.
#ifndef LF_FLASH8H_SM12
#define LF_FLASH8H_SM12 1
#endif
// flash8hSm12K's last key tile apart from the loop, and its padding not computed (sm_89, sm_120), as flash8's
// (LF_F8_LAST): the same bytes. -DLF_F8H_LAST=0 / -DLF_F8H_LAST_SM89=0: as before
#ifndef LF_F8H_LAST
#define LF_F8H_LAST 1
#endif
#ifndef LF_F8H_LAST_SM89
#define LF_F8H_LAST_SM89 1
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_F8H_LAST_SM89 && __CUDA_ARCH__ == 890)) && LF_F8H_LAST
#define F8H_LAST 1
#define F8H_NEXT return
#else
#define F8H_LAST 0
#define F8H_NEXT continue
#endif
// LF_F8H_HOIST (sm_89, sm_120, flash8hSm12K with F8H_LAST): a thread issues two bias, two K and two V chunks a tile; their stage
// offsets and first sources are made once before the loop and a tile adds its j0, and the loop's tiles (never the last)
// issue without a test. The same copies, the same bytes. -DLF_F8H_HOIST=0 / -DLF_F8H_HOIST_SM89=0: as before
#ifndef LF_F8H_HOIST
#define LF_F8H_HOIST 1
#endif
#ifndef LF_F8H_HOIST_SM89
#define LF_F8H_HOIST_SM89 1
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_F8H_HOIST_SM89 && __CUDA_ARCH__ == 890)) && LF_F8H_HOIST && F8H_LAST
#define F8H_HOIST 1
#else
#define F8H_HOIST 0
#endif
#if LF_FLASH8H_SM12 && LF_FP8_ATTN
#if LF_GATE_OUT_SM12
template <int WARPS, int MT, int RR, int P_SHIFT_INT = 2, bool NOGATE = false>     // (NOGATE: go12's, O / l ungated)
#else
template <int WARPS, int MT, int RR, int P_SHIFT_INT = 2>
#endif
__global__ void __launch_bounds__(WARPS * RR * 32, 2) flash8hSm12K(const half* __restrict__ qkvg,
    const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8, const half* __restrict__ bias, int biasStride,
    half* __restrict__ out, int n, int NK, int heads, size_t rows, float scale, const float* __restrict__ qBias, int sw,
    unsigned* __restrict__ pvOvf) {
#if LF_FP8_DEVICE && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  constexpr int D = 32, BK = 64, T = WARPS * RR * 32, BQ = WARPS * MT * 16, NT = 8, C8 = 8, C16 = 4;
  constexpr int SB = BQ * BK * 2 + 2 * RR * BK * 32;
  static_assert(P_SHIFT_INT == 2 && 2 * SB == 49152 && (size_t)WARPS * RR * MT * 16 * 64 <= 2 * SB, "48 KB smem for 2 blk/SM");
  extern __shared__ __align__(16) uint8_t f8hSm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const int rr = warp / WARPS, wq = warp % WARPS, W = heads * D;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
  }
  const int h = (int)(b / (unsigned)perHead), q0 = (int)qt * BQ;
  const size_t row0 = (size_t)(b % (unsigned)perHead) * RR;
  const bool warpLive = q0 + wq * MT * 16 < n;
  auto asH2 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
  auto asU32 = [](__half2 x) -> uint32_t { return *reinterpret_cast<const uint32_t*>(&x); };
  auto mulU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmul2(asH2(a), asH2(b2))); };
  auto maxU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmax2(asH2(a), asH2(b2))); };

  // Pre-offset head bases before the loop to keep live register pressure <= 128 (0 spills, 2 blk/SM).
  const half* biasH = bias + (size_t)h * n * biasStride;
  const uint8_t* K8H = K8 + h * 32;
  const uint8_t* Vt8H = Vt8 + (size_t)(h * 32) * NK;

#if F8H_HOIST
  static_assert(BQ * C8 == 2 * T && RR * BK * 2 == 2 * T && RR * 32 * C16 == 2 * T && T % (2 * BK) == 0 && T % (C16 * 32) == 0, "two chunks of each a thread");
  const int hBr = tid / C8, hBc = (tid % C8) * 8, hKc = tid & 1, hKr = (tid >> 1) % BK, hKx = (tid >> 1) / BK, hVc = tid % C16, hVr = (tid / C16) % 32, hVx = tid / (C16 * 32);
  const uint32_t hBd = hBr * BK * 2 + (((tid % C8) ^ (hBr & 7)) << 4), hKd = BQ * BK * 2 + hKx * BK * 32 + hKr * 32 + ((hKc ^ ((hKr >> 2) & 1)) << 4);
  const uint32_t hVd = BQ * BK * 2 + RR * BK * 32 + hVx * 32 * BK + hVr * BK + ((hVc ^ ((hVr >> 1) & (C16 - 1))) << 4);
  auto hRow = [&](int x) { return row0 + x < rows ? row0 + x : rows - 1; };
  const bool hQ0 = q0 + hBr < n, hQ1 = q0 + hBr + T / C8 < n;
  const half* const hB0 = biasH + (size_t)(q0 + hBr) * biasStride + hBc;                       // + j0 (the second: + T / C8 rows)
  const uint8_t* const hK0 = K8H + (hRow(hKx) * n + hKr) * (size_t)W + hKc * 16;               // + j0 * W
  const uint8_t* const hK1 = K8H + (hRow(hKx + T / (2 * BK)) * n + hKr) * (size_t)W + hKc * 16;
  const uint8_t* const hV0 = Vt8H + (hRow(hVx) * W + hVr) * (size_t)NK + hVc * 16;             // + j0
  const uint8_t* const hV1 = Vt8H + (hRow(hVx + T / (C16 * 32)) * W + hVr) * (size_t)NK + hVc * 16;
#endif
  auto load = [&](int j0, uint8_t* S) {
#if F8H_HOIST
    { const bool bOk = j0 + hBc < n, kOk = j0 + hKr < n, vOk = j0 + hVc * 16 < NK;
      cpAsync16(S + hBd, hQ0 && bOk ? hB0 + j0 : biasH, hQ0 && bOk);
      cpAsync16(S + hBd + (T / C8) * BK * 2, hQ1 && bOk ? hB0 + (size_t)(T / C8) * biasStride + j0 : biasH, hQ1 && bOk);
      cpAsync16(S + hKd, kOk ? hK0 + (size_t)j0 * W : K8H, kOk);
      cpAsync16(S + hKd + (T / (2 * BK)) * BK * 32, kOk ? hK1 + (size_t)j0 * W : K8H, kOk);
      cpAsync16(S + hVd, vOk ? hV0 + j0 : Vt8H, vOk);
      cpAsync16(S + hVd + (T / (C16 * 32)) * 32 * BK, vOk ? hV1 + j0 : Vt8H, vOk);
      cpCommit(); return; }
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int i = tid; i < BQ * C8; i += T) {
      const int r = i / C8, c = i % C8, q = q0 + r;
      const bool ok = q < n && j0 + c * 8 < n;
      cpAsync16(S + r * BK * 2 + ((c ^ (r & 7)) << 4), ok ? biasH + (size_t)q * biasStride + j0 + c * 8 : biasH, ok);
    }
    uint8_t* Ks = S + BQ * BK * 2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int i = tid; i < RR * BK * 2; i += T) {
      const int c = i & 1, r = (i >> 1) % BK, x = (i >> 1) / BK;
      const size_t rx = row0 + x < rows ? row0 + x : rows - 1;
      const bool ok = j0 + r < n;
      cpAsync16(Ks + x * BK * 32 + r * 32 + ((c ^ ((r >> 2) & 1)) << 4),
                ok ? K8H + (rx * n + j0 + r) * (size_t)W + c * 16 : K8H, ok);
    }
    uint8_t* Vs = Ks + RR * BK * 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int i = tid; i < RR * 32 * C16; i += T) {
      const int c = i % C16, r = (i / C16) % 32, x = i / (C16 * 32);
      const size_t rx = row0 + x < rows ? row0 + x : rows - 1;
      uint8_t* d = Vs + x * 32 * BK + r * BK + ((c ^ ((r >> 1) & (C16 - 1))) << 4);
      const bool ok = j0 + c * 16 < NK;
      cpAsync16(d, ok ? Vt8H + (rx * W + r) * (size_t)NK + j0 + c * 16 : Vt8H, ok);
    }
    cpCommit();
  };
  load(0, f8hSm);

  uint32_t qa[MT][4], o[MT][4][2], lh[MT][2];
  __half2 mx[MT];
  {
    const size_t row = (row0 + rr < rows) ? (row0 + rr) : (rows - 1);
    const float qs = scale * LOG2E;
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
      const half* p = qkvg + ((row * n + qi) * (size_t)(4 * W)) + h * 32 + e;
      float2 a = __half22float2(*reinterpret_cast<const half2*>(p));
      float2 c = __half22float2(*reinterpret_cast<const half2*>(p + 2));
      if (qBias) {
        a.x += qBias[h * 32 + e];     a.y += qBias[h * 32 + e + 1];
        c.x += qBias[h * 32 + e + 2]; c.y += qBias[h * 32 + e + 3];
      }
      const __half2 lo = __floats2half2_rn(a.x * qs, a.y * qs), hi = __floats2half2_rn(c.x * qs, c.y * qs);
      return e4m3x2(asU32(lo)) | (e4m3x2(asU32(hi)) << 16);
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t);       qa[m][1] = q4(qb + 8, 4 * t);
      qa[m][2] = q4(qb, 16 + 4 * t);  qa[m][3] = q4(qb + 8, 16 + 4 * t);
      lh[m][0] = lh[m][1] = 0u;
      mx[m] = asH2(0xF800F800u);                                       // -32768.0h floor
#pragma unroll
      for (int d = 0; d < 4; ++d) o[m][d][0] = o[m][d][1] = 0u;
    }
  }

#if F8H_LAST
  auto body = [&](const int jb, const int j0, const bool last) {
#else
  for (int jb = 0, j0 = 0; j0 < n; ++jb, j0 += BK) {
    const bool last = j0 + BK >= n;
#endif
    const int liveK = n - j0;                                          // (the last tile's real keys)
    uint8_t* S = f8hSm + (jb & 1) * SB;
    cpWait<0>();
    __syncthreads();
    if (F8H_HOIST ? !last : j0 + BK < n) load(j0 + BK, f8hSm + ((jb + 1) & 1) * SB);
    if (!warpLive) F8H_NEXT;
    const uint8_t* Bs = S;
    const int kLane = (((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4);
    const uint8_t* Ks = S + BQ * BK * 2 + rr * BK * 32 + kLane;
    const uint8_t* Vs = S + BQ * BK * 2 + RR * BK * 32 + rr * 32 * BK;

    uint32_t s[MT][NT][2];
#pragma unroll
    for (int np = 0; np < NT / 2; ++np) {
      uint32_t kb[4];
      if (!(F8H_LAST && last && np * 16 >= liveK)) ldsm4(kb, Ks + np * 512);
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int nt = np * 2 + e;
          if (F8H_LAST && last && nt * 8 >= liveK) { s[m][nt][0] = s[m][nt][1] = 0xFC00FC00u; continue; }      // (padding)
          const uint8_t* bp = Bs + (wq * MT + m) * 16 * BK * 2 + ((nt ^ g) << 4) + t * 4;
          s[m][nt][0] = *reinterpret_cast<const uint32_t*>(bp + g * BK * 2);
          s[m][nt][1] = *reinterpret_cast<const uint32_t*>(bp + (g + 8) * BK * 2);
          mma8h(s[m][nt], qa[m], kb[e * 2], kb[e * 2 + 1]);
        }
    }
    if (j0 + BK > n) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            if (kk >= n) s[m][nt][r] = 0xFC00FC00u;
            else if (kk + 1 >= n) s[m][nt][r] = (s[m][nt][r] & 0xFFFFu) | 0xFC000000u;
          }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint32_t a = s[m][0][0], b2 = s[m][0][1];
#pragma unroll
      for (int nt = 1; nt < NT; ++nt) { a = maxU(a, s[m][nt][0]); b2 = maxU(b2, s[m][nt][1]); }
      uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
      const bool need = (jb == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
      if (__any_sync(0xFFFFFFFFu, need)) {
        bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
        bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
        // Keep mx=-32768 floor even on jb==0 so a fully masked first tile (-inf) yields exp2(-inf)=0, never NaN.
        const __half2 nm = __hmax2(mx[m], asH2(bm));
        const uint32_t sc = (jb == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
        mx[m] = nm;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
          lh[m][r] = mulU(lh[m][r], sr);
#pragma unroll
          for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
        }
      }
    }
    auto exp2E4 = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
      const uint32_t lo = e4m3x2(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp)))));
      const uint32_t hi = e4m3x2(ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp)))));
      return lo | (hi << 16);
    };
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      if (F8H_LAST && last && kt * 32 >= liveK) continue;              // (a half of padding: P is zero)
      uint32_t pa[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));        // P_SHIFT = 2.0h
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
#pragma unroll
        for (int x = 0; x < 4; ++x)
          pa[m][x] = F8H_LAST && last && (kt * 4 + (x & 2)) * 8 >= liveK ? 0u
                     : exp2E4(s[m][kt * 4 + (x & 2)][x & 1], s[m][kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
        mma8h(lh[m], pa[m], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int r = et * 8 + (mi >> 1) * 8 + l7, c = kt * 2 + (mi & 1);
        uint32_t vb[4];
        ldsm4(vb, Vs + r * BK + ((c ^ ((r >> 1) & (C16 - 1))) << 4));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma8h(o[m][et], pa[m], vb[0], vb[1]);
          mma8h(o[m][et + 1], pa[m], vb[2], vb[3]);
        }
      }
    }
    // Active post-tile FP16 overflow guard (after s & pa are dead -> 0 peak reg overhead): if lh > 512 or max|o| > 8192
    // on any lane of a row, uniformly shift mx += 2 and scale lh & o by 0.25x across all 4 lanes of that row.
    if (j0 + BK < n) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
        for (int d = 1; d < 4; ++d) {
          om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu);
          om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu);
        }
        const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
        const uint32_t kf = asU32(__hmax2(__hgt2(asH2(__byte_perm(lh[m][0], lh[m][1], 0x5410u)), asH2(0x60006000u)),
                                          __hgt2(asH2(om), asH2(0x70007000u))));
        if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
          uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
          kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
          mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
          const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
            lh[m][r] = mulU(lh[m][r], sr);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
    }
#if F8H_LAST
  };
  { int jb = 0, j0 = 0; for (; j0 + BK < n; ++jb, j0 += BK) body(jb, j0, false); body(jb, j0, true); }
#else
  }
#endif
  __syncthreads();
  const size_t row = row0 + rr;
  if (row >= rows || !warpLive) return;
  uint8_t* Os = f8hSm + (size_t)warp * (MT * 16 * 64);
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t lu = lh[m][r];
      const float inv = ((lu & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / __low2float(asH2(lu)));
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 ov = __half22float2(asH2(o[m][d][r]));
        *reinterpret_cast<uint32_t*>(Os + (m * 16 + g + r * 8) * 64 + d * 16 + t * 4) =
            asU32(__floats2half2_rn(ov.x * inv, ov.y * inv));
      }
    }
  __syncwarp();
  auto gate = [&](uint32_t v, uint32_t gt) -> uint32_t {
    const float2 a = __half22float2(asH2(v)), f = __half22float2(asH2(gt));
    return asU32(__floats2half2_rn(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y))));
  };
  uint32_t bad = 0u;
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {
    const int idx = lane + 32 * i, rw = idx >> 2, c = idx & 3, q = q0 + wq * MT * 16 + rw;
    if (q < n) {
      uint4 v = *reinterpret_cast<const uint4*>(Os + rw * 64 + c * 16);
      bad |= ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) |
             ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
             ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) |
             ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
#if LF_GATE_OUT_SM12
      if constexpr (!NOGATE) {
#endif
      const uint4 gt = *reinterpret_cast<const uint4*>(qkvg + ((row * n + q) * (size_t)(4 * W)) + 3 * W + h * 32 + c * 8);
      v.x = gate(v.x, gt.x); v.y = gate(v.y, gt.y); v.z = gate(v.z, gt.z); v.w = gate(v.w, gt.w);
#if LF_GATE_OUT_SM12
      } else { (void)gate; }
#endif
      *reinterpret_cast<uint4*>(out + ((row * n + q) * (size_t)W) + h * 32 + c * 8) = v;
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#endif
}
inline bool flash8hSm12Dispatch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int stride,
                                half* out, int n, int NK, int heads, size_t rows, float scale, const float* qBias,
                                int spec, bool tc);
#endif
#include "flash_tc5.cuh"
#ifndef LF_TC5_FP16
#define LF_TC5_FP16 1
#endif
#if LF_TC5_FP16 && defined(LF_AF3_MAIN_TU)
#include "tc5f16host.cuh"
#endif
// will flash8Run take this attention: an FP8 card, a binary whose flash8 was compiled for one (not an older
// architecture's PTX run by the driver, where the kernel is empty)
inline bool fp8Attn() {
  static const bool on = [] {
#if LF_FP8_ATTN
    if (!fp8Tensor()) return false;
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, flash8<4, 64, 1, 3>));
    return a.ptxVersion >= 89;
#else
    return false;
#endif
  }();
  return on;
}
// the wide pair's attention on 8-bit keys and values too (OpenDDE's 384 channels, Protenix-2's 256), where the B200's tensor cores
// take it (flash_tc5.cuh), under --approx, from WIDE_E8_MIN rows (OpenDDE's structural stage has more rows than tokens): B200, OpenDDE +2.3% of a fold at 400 tokens, -0.7% at 600, -3.3%
// at 800, -7.1% at 1,200; Protenix-2 -1.5%, -3.3% and -8.2%. FoldBench, 138 interfaces a model: OpenDDE +0.7 points, Protenix-2 +1.4.
// No other width: Mol-1 (320 and 448) lost 0.014 of its mean DockQ (p = 0.001).
// Not flash8 itself: on an L40S OpenDDE's trunk was 550 ms of 4,784 slower at 400 tokens and 210 of 36,529 at 1,000.
// (--define=LF_WIDE_E8=0: flashGrid2R in 16 bits, as the default mode; a Hopper card has its own - ginw90)
#ifndef LF_WIDE_E8
#define LF_WIDE_E8 1
#endif
constexpr int WIDE_E8_MIN = 600;
inline bool wideE8Attn(int n, int C) { return LF_WIDE_E8 && n >= WIDE_E8_MIN && (C == 384 || C == 256) && lfmath::allowApprox() && fp8Attn() && tc5a::ready(); }
// flash8's speculative softmax (flashGrid2R's SPEC) from 1,024 tokens: on a Colab L4 (--bench-grid, 256 rows) 20% slower
// at 512 (3.47 against 2.88 ms), 2.6% faster at 1,024 (20.70 / 21.26) and 3.2% at 2,048 (126.2 / 130.5); 6MRR, 5CAJ
// and 1TIM self-templated 0.014 A from the folds without it, every crystal RMSD within 0.006 A of its own.
// spec: 0 or 1 takes it off or on (--bench-grid's arms), -1 by the length
// the attention from qkvg's q and gate (f16, [row][pos][4W]) and K8, V8 (e4m3, [row][pos][W] - gridInK's kv8)
// (its geometry swept on Colab's RTX PRO 6000, --bench-grid at 1,000 / 2,000 tokens: 4 warps, one query tile, 3 rows
// 2.04 / 14.65 ms; 2 warps two tiles 3 rows 2.24 / 14.20, 4 warps 2 rows 2.18 / 15.74, 8 warps 2.33 / 19.44, 6 rows
// 7.62 / 67.6 - every geometry byte-identical. Kept)
// flash8's block as two warps of two tiles: 1 on Ada, 2 on GeForce Blackwell, 3 both, 0 neither (the bytes are the same).
// (An L40S keeps two of two: four of one is -0.4 to +0.3% at 400 and 600 tokens, +0.7% at 800 on one card and -0.6% on
// MAIZE's, +1.3% at 1,000 and +1.9% at 1,200.) An RTX 4500 Ada's 60 SMs want four warps
// of one tile at 800 and 1,000 tokens (trunk -2.8 and -2.0%) and not at 1,200 (+0.7%), so Ada cards of up to 70 SMs take that below
// 1,024, where the form without SPEC ends (QWEN3; the cutoff KITE's).
// With --approx on one GPU Ada runs flash8hSm12K instead, itself two warps of two tiles, and this is not asked (MAIZE)
#ifndef LF_FLASH8_2X2
#define LF_FLASH8_2X2 1
#endif
// The length from which flash8 takes its SPEC form. On an RTX 4500 Ada (60 SMs) SPEC from 600 tokens takes 0.4 to 1.2% off the trunk
// (0.7% of the fold at 1,000; QWEN3). Not scored against known structures below 1,024 yet: kept there.
#ifndef LF_FLASH8_SPEC_SM89
#define LF_FLASH8_SPEC_SM89 1024
#endif
inline bool flash8Spec(int spec, int n) { return spec > 0 || (spec < 0 && n >= (ccOf() == 89 ? LF_FLASH8_SPEC_SM89 : 1024)); }
#include "f8l2.h"
#if LF_FLASH8_L2_SM12 && defined(LF_AF3_MAIN_TU)
inline bool flash8L2Sm12Try(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int stride,
                            half* out, int n, int NK, int heads, size_t rows, float scale, const float* qBias,
                            bool useSpec, bool nogate, int sw) {
  if (ccOf() != 120 || rows == 0 || heads <= 0 || !bias || !qkvg || !K8 || !Vt8 || !out)
    return false;
  // BQ=128 vs stock BQ=64 adds +1/q64 idle half-tile work when q64=(n+63)/64 is odd, exceeding the ~4-5% L2 gain
  // below n=1536 (measured crossover: L=533 +16.4 ms, L=600 -3.3 ms, L=1400 -78.0 ms; 0-ulp bit-exact on both sides).
  const int q64 = (n + 63) >> 6;
  if (n < 768 || ((q64 & 1) && n < 1536)) return false;
  // (an RTX PRO 4000, 70 SMs: this form is level with the stock one, 0.0 / +0.1% of a fold at 1,000 / 1,400 tokens, and flash8 is
  // ahead of both with its last tile apart - LF_F8_LAST, the same bytes)
  if (LF_F8_LAST && gemm16Sms() < 150) return false;
  if ((stride & 7) != 0 || (NK & 63) != 0) return false;
  if (((uintptr_t)qkvg | (uintptr_t)K8 | (uintptr_t)Vt8 | (uintptr_t)bias | (uintptr_t)out) & 15) return false;
  if (((rows + f8l2::RR - 1) / f8l2::RR) * (size_t)heads > 65535) return false;
  if (!fitsSmem(f8l2::SMEM)) return false;
  static LF_TLS int state = -1;
  if (state < 0) {
    if (capturingNow()) return false;
    state = f8l2::ready() ? 1 : 0;
  }
  if (!state) return false;
  f8l2::launch(useSpec, nogate, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, STREAM);
  return true;
}
#endif
inline void flash8Run(const half* qkvg, const uint8_t* K8, const uint8_t* V8, const half* bias, int stride, half* out, int n,
                      int heads, size_t rows, float scale, const float* qBias, int spec = -1, bool vtDone = false,
                      bool tc = true, bool q8 = false) {
  // vtDone: V8 is flash8's transposed V already (gridInK's vt8), and fp8VtK is skipped; tc false: flash8 (mma.sync) where
  // tcgen05 would run (a B200), which --bench-grid and test_flash_tc5 compare it against
  constexpr int BK = 64, RR = 3, BQ = 64;
  const int W = heads * 32, NK = (n + 63) / 64 * 64;
  const uint8_t* Vt8 = V8;
  if (!vtDone) {
    uint8_t* vt = scratch<uint8_t>("attn.vt8", rows * (size_t)W * NK);
    static LF_TLS int vtAttr = 0;
    if (65 * W > vtAttr) { smemAttr(fp8VtK, 65 * W); vtAttr = 65 * W; }
    fp8VtK<<<dim3(NK / 64, (unsigned)rows), 256, 65 * W, STREAM>>>(V8, vt, n, NK, W);
    Vt8 = vt;
  }
  if (q8 && (qBias || lfmath::allowApprox() || (tc && tc5a::ready()))) { fprintf(stderr, "flash8: e4m3 queries with a query bias, under --approx or on tcgen05\n"); lfExit(1); }
  if (tc && tc5a::ready()) { tc5a::flashTcRun(qkvg, K8, Vt8, bias, stride, out, n, heads, rows, scale, qBias); return; }
#if LF_FLASH8H_SM12 && LF_FP8_ATTN
  if (flash8hSm12Dispatch(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, spec, tc)) return;
#endif
  const int bytes = 2 * (RR * (BK * 32 + 32 * BK) + BQ * (BK + 8) * 2);
  dim3 grid((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
  const int sw = n >= 3500 ? 4 : 0;      // (flashGrid2RRun's block order)
#if LF_FLASH8_L2_SM12 && defined(LF_AF3_MAIN_TU)
  {
    const bool useSpec = flash8Spec(spec, n);
#if LF_GATE_OUT_SM12
    const bool nogate = go12::GATE_OUT12.in;
#else
    const bool nogate = false;
#endif
    if (!q8 && flash8L2Sm12Try(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, useSpec, nogate, sw)) {
#if LF_GATE_OUT_SM12
      if (nogate) go12::GATE_OUT12.att = true;
#endif
      return;
    }
  }
#endif
  // the block's 64 rows as four warps of one tile, or two warps of two (MAIZE: an L40S's OpenBind-0 trunk -1.8% at 1,200
  // tokens, -3.3% at 2,000 and -3.1% at 4,000): the same bytes, each tile rescaling on its own rows' maxima alone
  auto go = [&](auto warps) {
    constexpr int WARPS = decltype(warps)::value, MT = 4 / WARPS;
    static_assert(16 * MT * WARPS == BQ);
#if LF_GATE_OUT_SM12
    if (go12::GATE_OUT12.in) {             // (go12: no gate quarter was written - the same kernel, ungated)
      if (flash8Spec(spec, n)) {
        static LF_TLS bool attrGS = false;
        if (!attrGS) { smemAttr((flash8<WARPS, BK, MT, RR, true, true>), bytes); attrGS = true; }
        flash8<WARPS, BK, MT, RR, true, true><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, q8);
      } else {
        static LF_TLS bool attrG = false;
        if (!attrG) { smemAttr((flash8<WARPS, BK, MT, RR, false, true>), bytes); attrG = true; }
        flash8<WARPS, BK, MT, RR, false, true><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, q8);
      }
      go12::GATE_OUT12.att = true;
      return;
    }
#endif
    if (flash8Spec(spec, n)) {
      static LF_TLS bool attrS = false;
      if (!attrS) { smemAttr((flash8<WARPS, BK, MT, RR, true>), bytes); attrS = true; }
      flash8<WARPS, BK, MT, RR, true><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, q8);
      return;
    }
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((flash8<WARPS, BK, MT, RR>), bytes); attr = true; }
    flash8<WARPS, BK, MT, RR><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, q8);
  };
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if ((LF_FLASH8_2X2 & 1 && ccOf() == 89 && (sms > 70 || n >= 1024)) || (LF_FLASH8_2X2 & 2 && (ccOf() == 120 || ccOf() == 121))) go(std::integral_constant<int, 2>{});
  else go(std::integral_constant<int, 4>{});
}
#include "flash90.cuh"
#ifndef LF_TC5_ATTN2
#define LF_TC5_ATTN2 1
#endif
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
#include "tc5attn2host.cuh"
#endif
#if LF_FLASH8H_SM12 && LF_FP8_ATTN
inline bool flash8hSm12Dispatch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int stride,
                                half* out, int n, int NK, int heads, size_t rows, float scale, const float* qBias,
                                int spec, bool tc) {
  if (!tc || spec >= 0 || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || !fp8Attn() ||
      (!(LF_HACC_SM89 && ccOf() == 89) && ccOf() != 120 && ccOf() != 121) || rows == 0 || n <= 0 || (stride % 8) != 0 || !bias ||
      (((uintptr_t)bias | (uintptr_t)qkvg | (uintptr_t)out | (uintptr_t)K8 | (uintptr_t)Vt8) & 15))
    return false;
  // (an RTX 4500 Ada, 60 SMs, 800 tokens: flash8 with four warps of one tile is 5.5% ahead of this kernel, the trunk -1.5%, QWEN3)
  if (ccOf() == 89 && gemm16Sms() <= 70 && n < 1024) return false;
  constexpr int W12 = 2, MT12 = 2, RR12 = 4, BQ12 = 16 * MT12 * W12;
  constexpr int B12 = 2 * (BQ12 * 64 * 2 + 2 * RR12 * 64 * 32);        // 48 KB -> 2 blk/SM (16 warps/SM)
  static LF_TLS int ptx12 = -1;
  static LF_TLS bool attr12 = false;
  static LF_TLS unsigned* ovf12 = nullptr;
  if (ptx12 < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    ptx12 = cudaFuncGetAttributes(&a, flash8hSm12K<W12, MT12, RR12>) == cudaSuccess ? a.ptxVersion : 0;
  }
  if ((ptx12 != 89 && ptx12 < 120) || !fitsSmem(B12)) return false;
  if (!attr12) {
    if (capturingNow()) return false;
    smemAttr((flash8hSm12K<W12, MT12, RR12>), B12);
#if LF_GATE_OUT_SM12
    smemAttr((flash8hSm12K<W12, MT12, RR12, 2, true>), B12);     // (go12's ungated form, beside it: the same footprint)
#endif
    attr12 = true;
  }
  if (!ovf12) {
    if (capturingNow()) return false;
    ovf12 = fl90::pvOvfDev();
    if (!ovf12) return false;
  }
  fl90::PV_HACC_USED = true;
  dim3 g12((n + BQ12 - 1) / BQ12, (unsigned)((rows + RR12 - 1) / RR12 * heads));
  const int sw12 = n >= 3500 ? 4 : 0;
#if LF_GATE_OUT_SM12
  if (go12::GATE_OUT12.in) {            // (go12: no gate quarter was written - the same kernel, ungated)
    flash8hSm12K<W12, MT12, RR12, 2, true><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
        qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12);
    go12::GATE_OUT12.att = true;
    return true;
  }
#endif
  flash8hSm12K<W12, MT12, RR12><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
      qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12);
  return true;
}
#endif
#include "tok90.cuh"
#include "diffattn80.cuh"
// the register-staged form (see flashGridHalf's REG) where the device has no cp.async - before Ampere, a T4
inline bool flashRegStaged() { return ccMajor() < 8; }
// several GPUs on a sharded pair (the diffusion transformer's token attention): this rank's queries [FLASH_QLO,
// FLASH_QHI), its bias planes FLASH_BIAS_ROWS rows from query FLASH_QLO; 0 - every query, the whole bias
inline LF_TLS int FLASH_QLO = 0, FLASH_QHI = 0, FLASH_BIAS_ROWS = 0;
template <int D, int WARPS, int BK = FA_BK, bool REG = false,
          int MINB = (D == 48 && WARPS == 4 && BK == 48 && !REG) ? 4 : 1>
void flashGridHalfRun(const half* qkvg, const half* bias, int stride, const float* mask, half* out,
                      int n, int heads, size_t r0, size_t rows, bool tr, float scale, const float* qBias) {
  if (const size_t per = 65535 / heads; rows > per) {     // (grid.y stops at 65,535, as in flashGrid2RRun)
    for (size_t at = 0; at < rows; at += per)
      flashGridHalfRun<D, WARPS, BK, REG, MINB>(qkvg + at * n * 4 * heads * D, bias, stride, mask, out + at * n * heads * D, n, heads,
                                                r0 + at, std::min(per, rows - at), tr, scale, qBias);
    return;
  }
  const int qn = FLASH_QHI ? FLASH_QHI - FLASH_QLO : n;
  dim3 grid((qn + 16 * WARPS - 1) / (16 * WARPS), (unsigned)(rows * heads));
  if (FLASH_QHI && (mask || (D == 32 && WARPS == 4 && BK == 48))) {
    fprintf(stderr, "flashGridHalfRun: a query range takes the unmasked 16/48/64-wide kernel only\n"); lfExit(1);
  }
  const int bytes = (REG ? 1 : 2) * faStage<D, WARPS, BK>();
  if (mask) {                    // a null mask: every key real (see MASKED)
    setFlashSmem<D, WARPS, true, BK, REG, MINB>();
    flashGridHalf<D, WARPS, true, BK, REG, MINB><<<grid, 32 * WARPS, bytes, STREAM>>>(
      qkvg, bias, stride, mask, out, n, heads, r0, tr, scale, qBias);
    return;
  }
  if constexpr (!REG && D == 32 && WARPS == 4 && BK == 48) {   // (the unmasked kernel reads no r0)
    if (fl90::use(n, rows)) {    // (a Hopper card: flash90.cuh, identical to the bit)
      fl90::run<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, (size_t)n * heads * D, (size_t)heads * D);
      return;
    }
#if LF_TC5_FP16 && defined(LF_AF3_MAIN_TU)
    if (!fl90::GATE_OUT.in && !FLASH_QHI && tc5f16::flashTc16Run(qkvg, bias, stride, out, n, heads, rows, scale, qBias)) return;
#endif
    if (fl90::GATE_OUT.in && fl90::GATE_OUT.vScale != 1.f) {
      fprintf(stderr, "flashGrid: scaled V (%g) reached non-flash90 fallback (n=%d, rows=%zu)\n", fl90::GATE_OUT.vScale, n, rows);
      lfExit(1);
    }
    // (AF3's family: the f16-accumulator form where an SM holds four of its blocks, or natively on sm_120/sm_121 - flashGrid2RDirect's note)
    if constexpr (!LF_ACC16) {
      if (flash2RA16()) {
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89) && defined(LF_AF3_MAIN_TU)
        {
          const size_t W = (size_t)heads * D;
          if (flashGrid2RL2Sm12Try<half, false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                                (size_t)n * 4 * W, 4 * W, (size_t)n * W, W, n >= 3500 ? 4 : FA2_SW_SMALL))
            return;
        }
#endif
        if constexpr (FA2_BK32) {
          if (fa2Bk32()) { flashGrid2RRun<D, 2, 32, 2, 2, false, false, half, true, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias); return; }
        }
        flashGrid2RRun<D, 2, 48, 2, 2, false, false, half, true, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias); return;
      }
    }
    if (flash2RWideKeysFor(n)) flashGrid2RRun<D, 2, 64, 2, 2, false, false, half, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    else flashGrid2RRun<D, 2, BK, 2, 2, false, false, half, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    return;
  }
  setFlashSmem<D, WARPS, false, BK, REG, MINB>();
  flashGridHalf<D, WARPS, false, BK, REG, MINB><<<grid, 32 * WARPS, bytes, STREAM>>>(
    qkvg, bias, stride, mask, out, n, heads, r0, tr, scale, qBias, 0, 0, 0, 0, FLASH_QLO, FLASH_QHI, FLASH_BIAS_ROWS);
}
// sm_120/sm_121 (GeForce Blackwell, 100 KB SMEM, 2x FP16-accum TC): lower flashGrid2R<48,4,48> crossover
// from 1280 to 640 for multi-sample diffusion (rows > 1), avoiding the +821 ms L=1000->1200 flashGridHalf cliff.
// Default-precision kernel already used for n >= 1280; --define=LF_TOK2R_SM12=0 restores baseline.
#ifndef LF_TOK2R_SM12
#define LF_TOK2R_SM12 640
#endif
// the same kernel with the e4m3 output of flashGridHalfOut8, from the same lengths. --define=LF_TOK2R_OUT8=0: flashGridHalf's alone
#ifndef LF_TOK2R_OUT8
#define LF_TOK2R_OUT8 1      // (alone, OpenBind-0 --approx on an RTX PRO 6000, six seeds, mean DockQ x 100: +0.04 [-0.10, +0.19])
#endif
// both on Ada too (rdk, #262: an RTX 4090's OpenBind-0 +1.9% under --approx, +0.8% by default). Its last digits change:
// on since FoldBench passed it on an L40S, --define=LF_TOK2R_SM89=0
#ifndef LF_TOK2R_SM89
#define LF_TOK2R_SM89 1
#endif
inline int tok2rMinFor(size_t rows) {
  return LF_TOK2R_SM12 > 0 && rows > 1 && (ccOf() == 120 || ccOf() == 121 || (LF_TOK2R_SM89 && ccOf() == 89)) ? LF_TOK2R_SM12 : 1280;
}
inline bool flashGrid2ROut8For(int n, size_t rows) {
  return LF_TOK2R_OUT8 && n >= tok2rMinFor(rows) && fitsSmem(2 * fa2Stage<48, 4, 48, 2, 1>());
}
inline bool flashGridHalfOut8Ready() {
  static const bool ok = [] {
    if (!fp8Tensor()) return false;
    cudaFuncAttributes a{};
    CK(cudaFuncGetAttributes(&a, flashGridHalf<48, 4, false, 48, false, 4, false, true>));
    return a.ptxVersion >= 89;
  }();
  return ok;
}
// sm_120 with fewer than 114 SMs: the denoiser's token attention in blocks of eight warps (128 queries) where they take fewer waves
// than four-warp ones. An SM's 100 KB seats two blocks of either, so eight warps a block are 16 an SM where there were 8, and K and V
// are copied once for 128 queries. The same bytes. On an RTX PRO 4000 (70 SMs), five samples: 200 tokens 26.9 -> 22.2 us a call,
// 400 86.9 -> 75.8, 600 167 -> 130; with as many waves it can lose (192 tokens +7%), as one sample does past 1,100 tokens (1,279:
// +5%): that limit is this card's, others under 114 SMs were not timed. (Samples sharing one block's bias tile were 3 to 13% behind this form: with their K and V one block fills the SM.)
// --define=LF_TOK_WIDE12=0: off
#ifndef LF_TOK_WIDE12
#define LF_TOK_WIDE12 1
#endif
template <bool OUT8>
bool tokWide12(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
#if LF_TOK_WIDE12
  constexpr int bytes = 2 * faStage<48, 8, 48, false>();
  static_assert(2 * (bytes + 1024) <= 100 << 10, "two blocks an SM");
  const size_t sms = gemm16Sms();
  if (ccOf() != 120 || sms >= 114 || n > 1100 || rows * heads > 65535) return false;
  auto waves = [&](int q) { return ((size_t)((n + q - 1) / q) * rows * heads + 2 * sms - 1) / (2 * sms); };
  if (waves(128) >= waves(64)) return false;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((flashGridHalf<48, 8, false, 48, false, 2, false, OUT8>), bytes); attr = true; }
  flashGridHalf<48, 8, false, 48, false, 2, false, OUT8><<<dim3((n + 127) / 128, (unsigned)(rows * heads)), 256, bytes, STREAM>>>(
    qkvg, bias, stride, nullptr, out, n, heads, 0, false, scale, qBias, 0, 0, 0, 0, 0, 0, 0);
  return true;
#else
  return false;
#endif
}
#include "fg2r48l2.h"
#if LF_FG2R48_L2_SM12 && defined(LF_AF3_MAIN_TU)
template <class OT>
inline bool flashGrid2R48L2Sm12Try(const half* qkvg, const half* bias, int stride, OT* out,
                                   int n, int heads, size_t rows, float scale, const float* qBias) {
  if constexpr (!std::is_same_v<OT, uint8_t> && !std::is_same_v<OT, half>) return false;
  else {
    const int cc = ccOf();
    if ((cc != 120 && cc != 121 && !(LF_FG2R48_L2_SM89 && cc == 89)) || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
    if (!qkvg || !bias || !out || n < 256 || heads <= 0 || heads > 65535 || rows == 0 || stride < n) return false;
    const size_t sms = (size_t)gemm16Sms();
    const size_t blks = (size_t)((n + fg2r48l2::BQ - 1) / fg2r48l2::BQ) * rows * (size_t)heads;
    if (blks < sms) return false;
    if ((stride & 7) != 0) return false;
    if (((uintptr_t)qkvg | (uintptr_t)bias) & 15u) return false;
    if constexpr (std::is_same_v<OT, uint8_t>) {
      if ((uintptr_t)out & 7u) return false;
    } else {
      if ((uintptr_t)out & 15u) return false;
    }
    if (qBias && ((uintptr_t)qBias & 3u)) return false;
    if (!fitsSmem(fg2r48l2::SMEM)) return false;
    static LF_TLS int state = -1;
    static LF_TLS unsigned* ovf = nullptr;
    if (state < 0) {
      if (capturingNow()) return false;
      state = fg2r48l2::ready(cc) ? 1 : 0;
    }
    if (!state) return false;
    if (!ovf) {
      if (capturingNow()) return false;
      ovf = fl90::pvOvfDev();
      if (!ovf) return false;
    }
    const bool useA16 = lfmath::allowApprox() &&
                        ((cc == 120 && ((LF_FG2R48_L2_SM12 == 1 && sms <= 176) || LF_FG2R48_L2_SM12 == 3)) ||
                         (LF_FG2R48_L2_SM89 && LF_HACC_SM89 && haccAllowed() && cc == 89 && sms <= 128 &&
                          (LF_FG2R48_L2_SM12 == 1 || LF_FG2R48_L2_SM12 == 3)));
    fl90::PV_HACC_USED = true;
    if constexpr (std::is_same_v<OT, uint8_t>)
      fg2r48l2::launchOut8(useA16, qkvg, bias, stride, out, n, heads, scale, qBias, rows, ovf, STREAM);
    else
      fg2r48l2::launchHalf(useA16, qkvg, bias, stride, out, n, heads, scale, qBias, rows, ovf, STREAM);
    return true;
  }
}
#endif
inline void flashGridHalfOut8(const half* qkvg, const half* bias, int stride, uint8_t* out8,
                              int n, int heads, size_t rows, float scale, const float* qBias) {
#if LF_FG2R48_L2_SM12 && defined(LF_AF3_MAIN_TU)
  if (flashGrid2R48L2Sm12Try<uint8_t>(qkvg, bias, stride, out8, n, heads, rows, scale, qBias)) return;
#endif
  if (flashGrid2ROut8For(n, rows)) {
    flashGrid2RRun<48, 4, 48, 2, 1, false, false, uint8_t, true>(qkvg, bias, stride, out8, n, heads, rows, scale, qBias);
    return;
  }
  if (tokWide12<true>(qkvg, bias, stride, reinterpret_cast<half*>(out8), n, heads, rows, scale, qBias)) return;
  constexpr int D = 48, WARPS = 4, BK = 48, MINB = 4;
  dim3 grid((n + 16 * WARPS - 1) / (16 * WARPS), (unsigned)(rows * heads));
  const int bytes = 2 * faStage<D, WARPS, BK>();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((flashGridHalf<D, WARPS, false, BK, false, MINB, false, true>), bytes); attr = true; }
  flashGridHalf<D, WARPS, false, BK, false, MINB, false, true><<<grid, 32 * WARPS, bytes, STREAM>>>(
    qkvg, bias, stride, nullptr, reinterpret_cast<half*>(out8), n, heads, 0, false, scale, qBias, 0, 0, 0, 0, 0, 0, 0);
}
template <int D, int WARPS, int BK = FA_BK>
void flashGridHalfAt(const half* qkvg, const half* bias, int stride, const float* mask, half* out,
                     int n, int heads, size_t r0, size_t rows, bool tr, float scale, const float* qBias) {
  if (flashRegStaged()) flashGridHalfRun<D, WARPS, BK, true>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
  else flashGridHalfRun<D, WARPS, BK, false>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
}
#if LF_GATE_OUT_SM12
// go12's 32-wide grid attention, ungated (flashGrid2R's NOGATE): flashGrid2RRun's launch, on the kernel flashGridHalfRun's
// unmasked 32-wide branch picks
template <int BK, bool SPEC, bool A16>
void flashGrid2RNoGateRun(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale,
                          const float* qBias) {
  constexpr int D = 32, WARPS = 2, MT = 2, RR = 2, BQ = 16 * MT * WARPS;
  const size_t W = (size_t)heads * D;
  const size_t rowStride = (size_t)n * 4 * W, posStride = 4 * W, outRowStride = (size_t)n * W, outPosStride = W;
  const int bytes = std::max(2 * (int)fa2Stage<D, WARPS, BK, MT, RR>(), WARPS * RR * 16 * MT * (D + 8) * 2);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((flashGrid2R<D, WARPS, BK, MT, RR, false, false, half, SPEC, A16, true>), bytes); attr = true; }
  const size_t per = 65535 / heads * RR;     // (rows a launch: grid.y stops at 65,535)
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((n + BQ - 1) / BQ, (unsigned)((r + RR - 1) / RR * heads));
    flashGrid2R<D, WARPS, BK, MT, RR, false, false, half, SPEC, A16, true><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(
      qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
      rowStride, posStride, outRowStride, outPosStride, n >= 3500 ? 4 : FA2_SW_SMALL);
  }
}
template <int D>
void flashGrid2RNoGate(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale,
                       const float* qBias) {
  static_assert(D == 32, "go12's attention is the 32-wide heads'");
  if constexpr (!LF_ACC16) {
    if (flash2RA16()) {
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89) && defined(LF_AF3_MAIN_TU)
      {
        const size_t W = (size_t)heads * D;
        if (flashGrid2RL2Sm12Try<half, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                             (size_t)n * 4 * W, 4 * W, (size_t)n * W, W, n >= 3500 ? 4 : FA2_SW_SMALL))
          return;
      }
#endif
      if constexpr (FA2_BK32) {
        if (fa2Bk32()) { flashGrid2RNoGateRun<32, true, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias); return; }
      }
      flashGrid2RNoGateRun<48, true, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias); return;
    }
  }
  if (flash2RWideKeysFor(n)) flashGrid2RNoGateRun<64, true, (bool)LF_ACC16>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  else flashGrid2RNoGateRun<48, true, (bool)LF_ACC16>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
}
#endif
#include "fg2r64l2.h"
#if LF_FG2R64_L2_SM12 && defined(LF_AF3_MAIN_TU)
namespace fg2r64l2 {
inline LF_TLS bool IN_CONF_HEAD = false;
struct Conf16Scope {
  bool was;
  Conf16Scope() : was(IN_CONF_HEAD) { IN_CONF_HEAD = true; }
  ~Conf16Scope() { IN_CONF_HEAD = was; }
};
}  // namespace fg2r64l2
template <class OT>
inline bool flashGrid2R64L2Sm12Try(const half* qkvg, const half* bias, int stride, OT* out,
                                   int n, int heads, size_t rows, float scale, const float* qBias,
                                   size_t rs, size_t ps, size_t ors, size_t ops, int sw) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) return false;
  else {
    const int cc = ccOf();
    if ((cc != 120 && cc != 121) || rows < 16 || n <= 0 || heads <= 0 || heads > 65535 || !bias || !qkvg || !out)
      return false;
    if (fg2r64l2::IN_CONF_HEAD || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
    const bool useE8 = fp8Attn();
    const bool useA16 = !useE8 && LF_FA2_A16;
    if (!useE8 && !useA16) return false;
    const int bq = useE8 ? fg2r64l2::E8_BQ : fg2r64l2::A16_BQ;
    const size_t blks = (size_t)((n + bq - 1) / bq) * ((rows + fg2r64l2::RR - 1) / fg2r64l2::RR) * (size_t)heads;
    if (blks < 128) return false;
    if ((stride & 7) != 0 || ((rs | ps | ors | ops) & 7) != 0) return false;
    if (((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) return false;
    if (!fitsSmem(useE8 ? fg2r64l2::E8_SMEM : fg2r64l2::A16_SMEM)) return false;
    static LF_TLS int state = -1;
    static LF_TLS unsigned* ovf = nullptr;
    if (state < 0) {
      if (capturingNow()) return false;
      state = fg2r64l2::ready() ? 1 : 0;
    }
    if (!state) return false;
    if (!ovf) {
      if (capturingNow()) return false;
      ovf = fl90::pvOvfDev();
      if (!ovf) return false;
    }
    fl90::PV_HACC_USED = true;
    if constexpr (std::is_same_v<OT, half>)
      fg2r64l2::launchHalf(useE8, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
    else
      fg2r64l2::launchBf16(useE8, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
    return true;
  }
}
#endif
template <int D>
void flashGridHalfLaunch(const half* qkvg, const half* bias, int stride, const float* mask, half* out,
                         int n, int heads, size_t r0, size_t rows, bool tr, float scale, const float* qBias = nullptr) {
#if LF_GATE_OUT_SM12
  if constexpr (D == 32) {
    if (go12::GATE_OUT12.in) {      // (go12: no gate quarter was written - the unmasked whole-row form, ungated; r0 and tr unread)
      if (mask || FLASH_QHI || flashRegStaged()) { fprintf(stderr, "flashGrid: go12's ungated attention takes the unmasked, whole 32-wide form only\n"); lfExit(1); }
      flashGrid2RNoGate<D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      go12::GATE_OUT12.att = true;
      return;
    }
  }
#endif
  // 4 warps (64 queries) a block across both the token transformer and the pair track's grid attention:
  // at D = 48, BK = 48 with __launch_bounds__(128, 4), 4 warps beat 8 warps at every size measured before sm_120 (tokWide12: there)
  // (256 tokens: 10.6 vs 13.5 us; 384: 13.4 vs 16.9 us; 256x5: 19.5 vs 26.6 us; 1024: 55.4 vs 78.4 us).
  // ...and a query range (several GPUs, the diffusion's tokens split: a rank's few hundred queries over every key) too:
  // a simulated rank of 8's 25 steps 89.6 -> 84.1 ms at 988 tokens, 161 -> 149 at 2,964 (2 warps 82.8 / 161, 1 warp
  // 85.9 / 175: narrower blocks each walk every key again)
  int warps = 4;
  // too few blocks to fill the device: split each 16 queries' keys over four warps instead.
  // Measured at 16 heads, D 48: 9.3 against 14.7 us at 68 tokens, 13.4/19.5 at 192, and worse
  // from 256 (22.8/21.5), where the merge outweighs the parallelism.
  // ...and ONE row only: with the samples as rows (--samples=5) the grid kernel has the blocks it
  // lacked, and the split loses at every size measured - 11.1 against 8.2 us at 68 tokens and five
  // rows, 27.0 against 13.4 at 150, 15.7 against 8.8 at 192 and two rows (a tie at 68 and two)
  if (FLASH_QHI && D == 32 && flashRegStaged()) {        // (flash2R1Strided below computes every query)
    fprintf(stderr, "flashGridHalfLaunch: a query range does not take the register-staged 32-wide form\n"); lfExit(1);
  }
  // a Hopper card, the denoiser's 48-wide heads, the grid unmasked and whole: tok90.cuh, the wgmma form (ahead of the split form too:
  // 4.8 us a call at 70 tokens and 5.4 at 192, where flashGridHalf is 6.8 and 8.0)
  if constexpr (D == 48) {
    if (!mask && !r0 && !FLASH_QHI && stride % 8 == 0 && tk90::use(n, rows)) { tk90::run(qkvg, bias, stride, out, n, heads, rows, scale, qBias); return; }
  }
  if (!FLASH_QHI && rows == 1 && n <= 192 && heads * ((n + 63) / 64) < 4 * 108 &&
      fitsSmem(4 * 2 * fsStage<D>() + 4 * 16 * 8)) {        // (the split's four warps' own buffers: 67 KB at D 48, past a T4's 64)
    flashSplitHalfAt<D, 4>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
    return;
  }
  // the denoiser's 48-wide heads in 48-key tiles: with 64 a 4-warp block takes 47.6 KB of shared
  // memory and three fit an SM where the registers allow four - 23.1 against 32.8 us at 261 tokens
  // and five samples, 44.0 against 45.9 at 400, level at 150 and one sample
  // ...up to ~1700 tokens, where the longer key loop's per-tile cost overtakes the occupancy (1536: 106.7
  // against 120.7 us; 1800: 162.3 against 154.0; 2088: 194 against 180)
  constexpr int BK = D == 48 ? 48 : FA_BK;
  // no more warps than the device's shared memory allows (a T4's 64 KB)
  if (!fitsSmem(2 * faStage<D, 4, BK>())) warps = 2;
  // (64-key tiles: their own shared memory checked - 66 KB double-buffered at 4 warps, past a 64 KB device)
  const int stages = flashRegStaged() ? 1 : 2;
  if constexpr (D == 48) {
    // a Hopper card (227 KB an SM: four of the 64-key blocks where an A100 holds three): 64-key tiles at every length - a GH200,
    // us a call against the 48-key form's, one sample: 256 tokens 10.9 / 11.8, 512 15.7 / 16.7, 1,024 32.3 / 36.6; five samples:
    // 256 15.6 / 17.3, 512 42.0 / 44.2 - and from ~4,000 token rows the registers held to four blocks an SM (1,024 x 5: 119.7
    // against 127.2, where the unheld form is 134.7)
    if (FA_BK == 64 && ccOf() == 90 && warps == 4 && stages == 2 && !FLASH_QHI) {
      if (rows * (size_t)n >= 4096) flashGridHalfRun<D, 4, 64, false, 4>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
      else flashGridHalfRun<D, 4, 64, false, 1>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
      return;
    }
#if LF_DIFF_ATTN80
    if (!mask && !FLASH_QHI && r0 == 0 && !tr &&
        diffattn80::tryRun(qkvg, bias, stride, out, n, heads, rows, scale, qBias)) return;
#endif
    // from ~1,300 tokens the denoiser's 48-wide heads through flashGrid2R's arithmetic (f16 scores seeded from the bias, the
    // speculative softmax, two query tiles a warp - the Hopper token attention's (tok90) ideas on mma.sync): boltz2, five
    // samples, the token attention's 4,800 calls 1,542 -> 1,477 ms at 1,348 tokens, 1,823 -> 1,656 at 1,490, 2,139 -> 1,952
    // at 1,591, 2,731 -> 2,540 at 1,838, 4,880 -> 4,369 at 2,455; behind below (944 -> 975 at 1,033, 317 -> 330 at 536,
    // 87 -> 102 at 228). Four warps of two tiles each: two-warp, 64-key, one-tile, two-row and non-speculative forms were slower
    const int tok2rMin = tok2rMinFor(rows);
#if LF_FG2R48_L2_SM12 && defined(LF_AF3_MAIN_TU)
    if (!mask && !FLASH_QHI && r0 == 0 && !tr && !flashRegStaged() && warps == 4 &&
        flashGrid2R48L2Sm12Try<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias)) return;
#endif
    if (n >= tok2rMin && !mask && !FLASH_QHI && r0 == 0 && !tr && !flashRegStaged() && warps == 4 &&
        fitsSmem(2 * fa2Stage<48, 4, 48, 2, 1>())) {
      flashGrid2RRun<48, 4, 48, 2, 1, false, false, half, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      return;
    }
    if (!mask && !FLASH_QHI && r0 == 0 && !tr && !flashRegStaged() && warps == 4 &&
        tokWide12<false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias)) return;
    // an A100 below 1,700 tokens (the A100 branch's 9b66c302 and d39dc470, after the RTX PRO 6000 agent's 09f1963 and c2201d8,
    // each counted for this card; not on others, where it was not measured):
    // - several samples: four warps a block are four blocks an SM on 48-key tiles; where five warps (80 queries, three an SM)
    //   take the call in fewer waves they are taken - 300 tokens x 5 samples, 400 blocks on 324 resident -> 320: AlphaFold 3's
    //   diffusion 1,034.9 -> 1,014.5 ms; where the waves are the same five warps lose (195 tokens +0.8%, 384 +0.9%) and are not
    // - 64-key tiles where they pad the keys no further than 48-key ones: AlphaFold 3's diffusion 607.0 -> 594.8 ms at 512
    //   tokens, 1,078.8 -> 1,059.5 at 1,024; Chai-1 405.2 -> 382.6 at 512; level to 261, behind at 450 (512 keys' work for 480),
    //   which the rule leaves on 48. Off: --define=LF_TOK_A100=0
#ifndef LF_TOK_A100
#define LF_TOK_A100 1
#endif
    if (LF_TOK_A100 && ccOf() == 80 && n < 1700 && warps == 4 && stages == 2 && !FLASH_QHI) {
      const bool bk64 = (n + 63) / 64 * 64 <= (n + 47) / 48 * 48 && fitsSmem(2 * faStage<D, 4, 64>());
      if (rows > 1 && fitsSmem(2 * faStage<D, 5, 48>())) {
        static const size_t sms = [] { int dev, v; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev)); return (size_t)v; }();
        auto waves = [&](int q, int perSm) { return ((size_t)((n + q - 1) / q) * rows * heads + perSm * sms - 1) / (perSm * sms); };
        if (waves(80, 3) < waves(64, bk64 ? 3 : 4)) { flashGridHalfRun<D, 5, 48, false, 3>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias); return; }
      }
      if (bk64) {
        if (rows * (size_t)n >= 4096) flashGridHalfRun<D, 4, 64, false, 4>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
        else flashGridHalfRun<D, 4, 64, false, 1>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
        return;
      }
    }
    if (n >= 1700 && warps == 4 && fitsSmem(stages * faStage<D, 4, FA_BK>())) {
      flashGridHalfAt<D, 4, FA_BK>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
      return;
    }
  }
  switch (warps) {
    case 4:
      // the pair track's 32-wide heads in 48-key tiles where cp.async double-buffers them: smaller stages, more
      // blocks an SM - --bench-grid on an A100 1.036 against 1.211 ms at 524 tokens, 7.23 against 7.80 at 1044,
      // level at 262; an L4 (99 KB a block) 0.566 against 0.747 at 262. A T4's register-staged form keeps 64
      // (48 is 1.45 against 1.22 ms there)
      // the template stack's 16-wide heads, unmasked (a pair track's rows): flashGrid2R's two tiles a warp and f16 scores,
      // as the 32-wide ones - --bench-grid16 0.737 -> 0.549 ms at 500 tokens, 41.8 -> 30.4 at 2,000, 61.5 -> 35.1 at
      // 6,000 (256 rows); output relRMS 3.7e-4 from the f32-score kernel's (the 32-wide form's was 3.9e-4)
      if constexpr (D == 16) {
        if (!flashRegStaged() && !mask && rows >= 32) {   // (unmasked, r0 and tr unread)
          if (fl90::use(n, rows)) {      // (a Hopper card: flash90.cuh at 16-wide heads - 0.282 against 0.429 ms a call at 512 tokens, 1.78 against 3.00 at 1,024)
            fl90::run<half, 16>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, (size_t)n * heads * D, (size_t)heads * D); break;
          }
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
          if (!FLASH_QHI && tc5attn2::flashTc16DirectRun<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, (size_t)n * heads * D, (size_t)heads * D)) break;
#endif
          flashGrid2RRun<16, 2, 48, 2, 2>(qkvg, bias, stride, out, n, heads, rows, scale, qBias); break;
        }
      }

      if constexpr (D == 32) {
        if (!flashRegStaged()) { flashGridHalfAt<D, 4, 48>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias); break; }
        if (!mask && flash2R1Strided(qkvg, bias, stride, out, n, heads, rows, scale, qBias)) break;
      }
      if constexpr (D == 64) {
        if (!flashRegStaged() && !mask && !FLASH_QHI && rows >= 64 && fl90::use(n, rows)) {
          fl90::run<half, 64>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, (size_t)n * heads * D, (size_t)heads * D); break;
        }
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
        if (!flashRegStaged() && !mask && !FLASH_QHI && tc5attn2::flashTc64DirectRun<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, (size_t)n * heads * D, (size_t)heads * D)) break;
#endif
#if LF_FG2R64_L2_SM12 && defined(LF_AF3_MAIN_TU)
        if (!flashRegStaged() && !mask && !FLASH_QHI) {
          const size_t W = (size_t)heads * 64;
          if (flashGrid2R64L2Sm12Try<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                           (size_t)n * 4 * W, 4 * W, (size_t)n * W, W, n >= 3500 ? 4 : FA2_SW_SMALL))
            break;
        }
#endif
        if (!flashRegStaged() && !mask && !FLASH_QHI && rows >= 16 && fitsSmem(2 * fa2Stage<64, 4, 48, 1, 1>())) {
          flashGrid2RRun<64, 4, 48, 1, 1>(qkvg, bias, stride, out, n, heads, rows, scale, qBias); break;
        }
      }
      flashGridHalfAt<D, 4, BK>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias); break;
    case 2:
      // (only the 48-wide form has a 2-warp build; every other width fits 4 warps on any supported card)
      if constexpr (D == 48) {
        flashGridHalfAt<D, 2, BK>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
        break;
      }
      fprintf(stderr, "flashGridHalfLaunch: %d-wide heads do not fit 4 warps' shared memory on this card\n", D);
      lfExit(1);
  }
}
// an 8-wide head unpadded (AF2's extra stack): flashGrid2R's D 8 form, where it takes the call - unmasked, cp.async
// (anywhere else the heads are padded to 16)
inline bool flashNarrow(const float* mask) { return !mask && !flashRegStaged(); }
// Unmasked, cp.async grid attention (D = 16, 32, 64) writing OT (half or bf16) directly, optionally transposed
// (trOut: output at [i, rl] instead of [rl, i] for column grid attention, eliminating the separate transpose/addGridK
// pass, the rowOut16/addHalfToBf16K pass, and the intermediate [pairs, C] f16 output buffer, so the output projection
// GEMM accumulates straight into the pair in one contiguous call: 5CAJ warm trunk on A100 protenix2 703.2 -> 678.2 ms,
// opendde 1234.8 -> 1202.3 ms, intellifold2 1892.2 -> 1843.4 ms; on Blackwell RTX PRO 6000 protenix2 461.1 -> 449.1 ms).
#ifndef LF_GRID_DIRECT
#define LF_GRID_DIRECT 1
#endif
// Minimum chunk rows for which flashGrid2RDirect takes an unmasked direct kernel on this device (SIZE_MAX if none).
inline size_t flashGrid2RDirectMinRows(int n, int heads, int D) {
  if (flashRegStaged() || FLASH_QHI) return SIZE_MAX;
  if (D == 16) {
    if (fitsSmem(2 * fa2Stage<16, 2, 48, 2, 2>())) return 32;
    return fl90::use(n, 64) ? 64 : SIZE_MAX;
  }
  if (D == 32) {
    if (fitsSmem(2 * fa2Stage<32, 2, 48, 2, 2>()))
      return (n <= 192 && heads * ((n + 63) / 64) < 4 * 108) ? 2 : 1;
    return fl90::use(n, 64) ? 64 : SIZE_MAX;
  }
  if (D == 64) {
    if (fitsSmem(2 * fa2Stage<64, 4, 48, 1, 1>()) || (n >= 768 && fitsSmem(2 * fa2Stage<64, 4, 32, 2, 1>()))) return 16;
    return fl90::use(n, 64) ? 64 : SIZE_MAX;
  }
  return SIZE_MAX;
}
template <class OT>
inline bool flashGrid2RDirect(const half* qkvg, const half* bias, int stride, const float* mask, OT* out,
                              int n, int heads, int D, size_t rows, float scale, bool trOut = false,
                              const float* qBias = nullptr) {
  if (mask || flashRegStaged() || FLASH_QHI) return false;
  if (rows == 1 && n <= 192 && heads * ((n + 63) / 64) < 4 * 108) return false;
  const size_t W = (size_t)heads * D;
  const size_t rs = (size_t)n * 4 * W, ps = 4 * W;
  const size_t ors = trOut ? W : (size_t)n * W, ops = trOut ? (LF_GRID_DIRECT ? rows * W : (size_t)n * W) : W;
  if (D == 16 && rows >= 32 && fl90::use(n, rows)) {      // (a Hopper card: flash90.cuh's 16-wide form)
    fl90::run<OT, 16>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
    return true;
  }
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
  if (D == 16 && tc5attn2::flashTc16DirectRun<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops)) return true;
#endif
  if (D == 16 && rows >= 32 && fitsSmem(2 * fa2Stage<16, 2, 48, 2, 2>())) {
    flashGrid2RRun<16, 2, 48, 2, 2, false, false, OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops);
    return true;
  }
  if (D == 32 && fl90::use(n, rows)) {      // a Hopper card: the same arithmetic on wgmma and TMA (flash90.cuh), identical to the bit
    fl90::run<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
    return true;
  }
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
  if (D == 32 && !fl90::GATE_OUT.in && tc5attn2::flashTc32DirectRun<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops)) return true;
#endif
  if (D == 32 && fitsSmem(2 * fa2Stage<32, 2, 48, 2, 2>())) {
    // AF3's family (no LF_ACC16): the 48-key form with f16 P V accumulators (A16), four blocks an SM where the 64-key f32 form held
    // three. On an A100 (n x n rows, the f32 form / this one, ms): 256 tokens 0.136 / 0.125, 512 0.692 / 0.621, 1,024 4.51 / 4.19,
    // 2,048 33.9 / 31.9, 4,096 (256 rows) 15.8 / 14.8; relRMS from a float64 reference 6.0e-4 / 1.8e-3 at 256 to 3.7e-3 at 4,096
    // (the accumulator's rounding grows with the keys). Its order stays the default: the heads back to back (sw < 0) loses at 2,048
    if constexpr (!LF_ACC16) {
      if (flash2RA16()) {
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89) && defined(LF_AF3_MAIN_TU)
        if (flashGrid2RL2Sm12Try<OT, false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                            rs, ps, ors, ops, n >= 3500 ? 4 : FA2_SW_SMALL))
          return true;
#endif
        if constexpr (FA2_BK32) {
          if (fa2Bk32()) {
            flashGrid2RRun<32, 2, 32, 2, 2, false, false, OT, true, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops);
            return true;
          }
        }
        flashGrid2RRun<32, 2, 48, 2, 2, false, false, OT, true, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops);
        return true;
      }
    }
    if (flash2RWideKeysFor(n))
      flashGrid2RRun<32, 2, 64, 2, 2, false, false, OT, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops);
    else
      flashGrid2RRun<32, 2, 48, 2, 2, false, false, OT, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops);
    return true;
  }
  // (a Hopper card: flash90.cuh's 64-wide form - chai-1's warm trunk on a GH200 174 -> 164 ms at 256 tokens, 749 -> 671 at 512,
  // 5CAJ 0.02 A from the fold beside it)
  if (D == 64 && rows >= 64 && fl90::use(n, rows)) {
    fl90::run<OT, 64>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
    return true;
  }
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
  if (D == 64 && tc5attn2::flashTc64DirectRun<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops)) return true;
#endif
#if LF_FG2R64_L2_SM12 && defined(LF_AF3_MAIN_TU)
  if (D == 64 && flashGrid2R64L2Sm12Try<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                           rs, ps, ors, ops, n >= 3500 ? 4 : FA2_SW_SMALL))
    return true;
#endif
  // (64 wide - Chai-1, IntelliFold-2: two query tiles a warp over 32-key tiles. Chai-1's trunk against <4, 48, 1, 1>: 378.1 ->
  // 375.9 ms at 256 tokens, 1452 -> 1427 at 512, 7227 -> 6944 at 1,024; <4, 48, 2, 1> 1440 and 7054, <4, 32, 1, 1> 1447 and
  // 7160, <2, 32, 2, 2> 1446 and 7066, <2, 48, 2, 2> 1451 and 7163; behind: <4, 64, 1, 1>, <4, 16, 2, 1>, <4, 48, 2, 2>,
  // <2, 48, 2, 1>, <4, 32, 3, 1> and <4, 32, 4, 1>)
  // ...from 768 tokens here: on this tree's A100, Chai-1's trunk 1,306.5 -> 1,313.1 ms at 439 tokens and level at 536, 70.3 ->
  // 68.3 s at 2,199; below it the one-tile 48-key form (with the speculative softmax, the A100 branch's b47fc932)
  if (D == 64 && rows >= 16 && n >= 768 && fitsSmem(2 * fa2Stage<64, 4, 32, 2, 1>())) {
    flashGrid2RRun<64, 4, 32, 2, 1, false, false, OT, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops);
    return true;
  }
  if (D == 64 && rows >= 16 && fitsSmem(2 * fa2Stage<64, 4, 48, 1, 1>())) {
    flashGrid2RRun<64, 4, 48, 1, 1, false, false, OT, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops);
    return true;
  }
  return false;
}
inline bool flashGridHalfSupported(int D, const float* mask) {
  return D == 16 || D == 32 || D == 48 || D == 64 || (D == 8 && flashNarrow(mask));
}
template <class T>
void flashGrid(const T* qkvg, const T* bias, int stride, const float* mask, T* out, int n, int heads,
               int D, size_t r0, size_t rows, bool tr, float scale, const float* qBias = nullptr) {
  if constexpr (std::is_same_v<T, half>) {
    if (D == 32) flashGridHalfLaunch<32>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
    // (the diffusion's token attention on a B200: flash_tc5.cuh's flashTcH - no mask, every query, rows from 0 - from 512
    // tokens, where it is measured faster: test_flash_tc5 h, 5 samples, 0.044 against 0.047 ms at 512, 0.084 / 0.112 at
    // 1,000, 0.242 / 0.458 at 2,048, 0.772 / 1.720 at 4,096; 0.025 / 0.022 at 256, its 96 work items short of the SMs)
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
    else if (D == 48 && !mask && !FLASH_QHI && r0 == 0 && !tr &&
             tc5attn2::flashTcH48Run(qkvg, bias, stride, out, n, heads, rows, scale, qBias)) {}
#endif
    else if (D == 48 && n >= 512 && !mask && !FLASH_QHI && r0 == 0 && !tr && tc5a::ready())
      tc5a::flashTcHRun(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    else if (D == 48) flashGridHalfLaunch<48>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
    else if (D == 16) flashGridHalfLaunch<16>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
    else if (D == 8 && flashNarrow(mask)) {
      // (the 32-wide form's geometry and its speculative softmax: at 1,000 residues and 5,120 rows 704 ms padded to 16,
      // 577 unpadded, 532 with SPEC; 32- 96- and 128-key tiles, four warps a block or four rows were level or slower)
      flashGrid2RRun<8, 2, 64, 2, 2, false, false, half, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    }
    else if (D == 64) flashGridHalfLaunch<64>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
    else { fprintf(stderr, "flashGrid: no f16 kernel for head width %d\n", D); lfExit(1); }
  } else {
    dim3 g((n + 63) / 64, (unsigned)(rows * heads));
    if (D == 32) flashGridF32<32><<<g, 64, 0, STREAM>>>(qkvg, bias, stride, mask, out, n, heads, r0, tr, scale);
    else if (D == 16) flashGridF32<16><<<g, 64, 0, STREAM>>>(qkvg, bias, stride, mask, out, n, heads, r0, tr, scale);
    else if (D == 24) flashGridF32<24><<<g, 64, 0, STREAM>>>(qkvg, bias, stride, mask, out, n, heads, r0, tr, scale);
    else if (D == 48) flashGridF32<48><<<g, 64, 0, STREAM>>>(qkvg, bias, stride, mask, out, n, heads, r0, tr, scale);
    else if (D == 64) flashGridF32<64><<<g, 64, 0, STREAM>>>(qkvg, bias, stride, mask, out, n, heads, r0, tr, scale);
    else if (D == 8) flashGridF32<8><<<g, 64, 0, STREAM>>>(qkvg, bias, stride, mask, out, n, heads, r0, tr, scale);
    else if (D > 0) flashGridF32Generic<<<g, 64, 0, STREAM>>>(qkvg, bias, stride, mask, out, n, heads, D, r0, tr, scale);
    else { fprintf(stderr, "flashGrid: invalid head width %d\n", D); lfExit(1); }
  }
}
