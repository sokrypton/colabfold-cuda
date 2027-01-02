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
#include "kshard.h"
#include "common.cuh"
#include "vsmooth_sm89.h"
#include "vsmooth_sm100.h"
#include <cstdint>
#include <type_traits>
#include "fg2rl2.h"
#if LF_SEER_SM89
#include "seer_sm89.h"
#endif
#if LF_CHERNOFF32_SEER && defined(LF_AF3_MAIN_TU)
#include "chernoff32_seer.h"
#endif
#include "fg2r86.h"
#include "fg2r86_qk16.h"
#include "f8l128.h"
#if defined(LF_AF3_MAIN_TU)
#include "diffnative48.h"
#include "trinative32.h"
#if LF_TRI_NATIVE32 == 2 || LF_DIFF_NATIVE48 == 2
inline LF_TLS bool VOLTA_R6_MODEL = false;
#endif
#endif
#if LF_F8L128_SM12 && defined(LF_AF3_MAIN_TU)
inline bool flash8L128Sm12Ready() {
  if (ccOf() != 120 || !fitsSmem(f8l128::SMEM)) return false;
  // Readiness is device-local. A cold device first seen during capture
  // cannot borrow the prepared kernels of a different ordinal.
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static LF_TLS int8_t state[64] = {};
  if (state[dev] == 0) {
    if (capturingNow()) return false;
    state[dev] = f8l128::ready() ? 1 : -1;
  }
  return state[dev] > 0;
}
#if LF_F8L128_RR4_SM12
inline bool flash8L128RR4Sm12Ready() {
  if (ccOf() != 120 || !fitsSmem(f8l128::SMEM_RR4)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static LF_TLS int8_t state[64] = {};
  if (state[dev] == 0) {
    if (capturingNow()) return false;
    state[dev] = f8l128::readyRR4() ? 1 : -1;
  }
  return state[dev] > 0;
}
inline void flash8L128RR4Sm12Warm() {
  if (!capturingNow()) (void)flash8L128RR4Sm12Ready();
}
#endif
#if LF_F8L128_RR6_SM12
inline int flash8L128RR6ActiveSms(int dev) {
  static std::atomic<int> sms[64] = {};
  int n = sms[dev].load(std::memory_order_acquire);
  if (n > 0) return n;
  if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
    (void)cudaGetLastError();
    return 0;
  }
  sms[dev].store(n, std::memory_order_release);
  return n;
}
// Warm-up has no launch grid. A real launch checks the grid and readiness on the same device.
inline bool flash8L128RR6Sm12Ready(size_t blocks = SIZE_MAX) {
  if (ccOf() != 120 || !fitsSmem(f8l128::SMEM_RR6)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  const int sms = flash8L128RR6ActiveSms(dev);
  if (sms <= 0 || blocks < (size_t)4 * (size_t)sms) return false;
  if (LF_F8L128_RR6_SM12 == 2 && sms != 170 && sms != 188) return false;
  static LF_TLS int8_t state[64] = {};
  if (state[dev] == 0) {
    if (capturingNow()) return false;
    state[dev] = f8l128::readyRR6() ? 1 : -1;
  }
  return state[dev] > 0;
}
inline void flash8L128RR6Sm12Warm() {
  if (!capturingNow()) (void)flash8L128RR6Sm12Ready();
}
#endif
inline bool flash8L128Sm12Try(bool lines, bool spec, bool nogate, const half* qkvg, const uint8_t* K8,
                              const uint8_t* Vt8, const half* bias, int stride, half* out, int n, int NK,
                              int heads, size_t rows, int sw, bool qgPack) {
  if (ccOf() != 120 || rows == 0 || n <= 0 || heads <= 0 || heads > 65535 || !qkvg || !K8 || !Vt8 || !bias || !out) return false;
  if ((stride & 7) != 0) return false;
  if (((uintptr_t)qkvg | (uintptr_t)K8 | (uintptr_t)Vt8 | (uintptr_t)bias | (uintptr_t)out) & 15) return false;
#if LF_F8L128_RR6_SM12
  if (n >= LF_F8L128_RR6_MIN_N) {
    const size_t blksRR6 = (size_t)((n + f8l128::BQ - 1) / f8l128::BQ) *
                           ((rows + f8l128::RR6 - 1) / f8l128::RR6) * (size_t)heads;
    if (flash8L128RR6Sm12Ready(blksRR6)) {
      if (lines) f8l128::launchLinesRR6(spec, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, STREAM);
      else       f8l128::launchGridRR6(spec, nogate, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, qgPack, STREAM);
      CK(cudaGetLastError());
      return true;
    }
  }
#endif
#if LF_F8L128_RR4_SM12
  if (n >= LF_F8L128_RR4_MIN_N) {
    const size_t blksRR4 = (size_t)((n + f8l128::BQ - 1) / f8l128::BQ) *
                           ((rows + f8l128::RR4 - 1) / f8l128::RR4) * (size_t)heads;
    if (blksRR4 >= (size_t)5 * (size_t)gemm16Sms() && flash8L128RR4Sm12Ready()) {
      if (lines) f8l128::launchLinesRR4(spec, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, STREAM);
      else       f8l128::launchGridRR4(spec, nogate, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, qgPack, STREAM);
      CK(cudaGetLastError());
      return true;
    }
  }
#endif
  // Require enough blocks for >=2.5 full 2-CTA waves so small n (e.g. L=200 on 188 SMs) never hits a wave tail.
  const size_t blks = (size_t)((n + f8l128::BQ - 1) / f8l128::BQ) * ((rows + f8l128::RR - 1) / f8l128::RR) * (size_t)heads;
  if (blks < (size_t)5 * (size_t)gemm16Sms()) return false;
  if (!flash8L128Sm12Ready()) return false;
  if (lines) f8l128::launchLines(spec, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, STREAM);
  else       f8l128::launchGrid(spec, nogate, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, qgPack, STREAM);
  return true;
}
#endif
#if LF_F8L128_SM89 && defined(LF_AF3_MAIN_TU)
inline bool flash8L128Sm89Ready() {
  if (ccOf() != 89 || !fitsSmem(f8l128::SMEM)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static LF_TLS int8_t state[64] = {};
  if (state[dev] == 0) {
    if (capturingNow()) return false;
    state[dev] = f8l128::readySm89() ? 1 : -1;
  }
  return state[dev] > 0;
}
inline bool flash8L128Sm89Try(bool lines, bool spec, bool nogate, const half* qkvg, const uint8_t* K8,
                              const uint8_t* Vt8, const half* bias, int stride, half* out, int n, int NK,
                              int heads, size_t rows, int sw, bool qgPack) {
  if (ccOf() != 89 || rows == 0 || n <= 0 || heads <= 0 || !qkvg || !K8 || !Vt8 || !bias || !out) return false;
  if ((stride & 7) != 0) return false;
  if (((uintptr_t)qkvg | (uintptr_t)K8 | (uintptr_t)Vt8 | (uintptr_t)bias | (uintptr_t)out) & 15) return false;
  const size_t blks = (size_t)((n + f8l128::BQ - 1) / f8l128::BQ) * ((rows + f8l128::RR - 1) / f8l128::RR) * (size_t)heads;
  if (blks < (size_t)5 * (size_t)gemm16Sms()) return false;
  if (!flash8L128Sm89Ready()) return false;
  if (lines) f8l128::launchLines(spec, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, STREAM);
  else       f8l128::launchGrid(spec, nogate, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, qgPack, STREAM);
  return true;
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
// hold them, f32 sums) - the same fragments and results as the instruction, without the tensor cores.
// BY VALUE, AND THAT IS THE WHOLE OF IT: the first form of this took the accumulator through a `float*` from a
// `__noinline__` function (kept a call each so the unrolled kernels' device code would not grow ~50x), which makes
// every caller's accumulator an address-taken local array - so on a V100 flashGrid2R's sv/o/qa were local memory,
// 304 bytes of the frame, and every MMA paid a load and a store round trip through it. Passing by value keeps the
// calls and still frees the registers. Not inlining is right too: inlined, this file's device code made cicc run
// 42 minutes and the launch bounds' register cap turned the frame into 976 bytes, for 11% on a 261-residue fold
// and a slower 68-residue one.
__device__ __forceinline__ __half2 emuH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t emuU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
// the helpers are one call each (the device code stays the size it was, and the build stays ~3 minutes) rather than
// inlined (the unrolled kernels grow enough to keep cicc busy for 20). Both keep the caller's arrays OUT of local
// memory - passing the accumulator by value is what does that, not inlining: measured on a flashGrid2R-shaped kernel,
// by value 0 bytes of stack frame and 4.0x the shipped form's throughput, inlined 0 bytes and 5.3x but at 228
// registers against 113.
#define LF_EMU __device__ __noinline__
LF_EMU float4 mma1688Emu(float4 c, uint32_t a0, uint32_t a1, uint32_t b) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float c0 = c.x, c1 = c.y, c2 = c.z, c3 = c.w;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint32_t ar0 = __shfl_sync(~0u, a0, g * 4 + s), ar1 = __shfl_sync(~0u, a1, g * 4 + s);
    uint32_t bc0 = __shfl_sync(~0u, b, (2 * t) * 4 + s), bc1 = __shfl_sync(~0u, b, (2 * t + 1) * 4 + s);
    float2 x0 = __half22float2(emuH2(ar0)), x1 = __half22float2(emuH2(ar1));
    float2 y0 = __half22float2(emuH2(bc0)), y1 = __half22float2(emuH2(bc1));
    c0 = fmaf(x0.x, y0.x, fmaf(x0.y, y0.y, c0)); c1 = fmaf(x0.x, y1.x, fmaf(x0.y, y1.y, c1));
    c2 = fmaf(x1.x, y0.x, fmaf(x1.y, y0.y, c2)); c3 = fmaf(x1.x, y1.x, fmaf(x1.y, y1.y, c3));
  }
  return make_float4(c0, c1, c2, c3);
}
LF_EMU uint2 mma1688hEmu(uint2 d, uint32_t a0, uint32_t a1, uint32_t b) {
  float2 r0 = __half22float2(emuH2(d.x)), r1 = __half22float2(emuH2(d.y));
  float4 r = mma1688Emu(make_float4(r0.x, r0.y, r1.x, r1.y), a0, a1, b);
  __half2 h0 = __floats2half2_rn(r.x, r.y), h1 = __floats2half2_rn(r.z, r.w);
  return make_uint2(emuU32(h0), emuU32(h1));
}
#endif
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ < 750
  float4 e = mma1688Emu(mma1688Emu(make_float4(d[0], d[1], d[2], d[3]), a[0], a[1], b0), a[2], a[3], b1);
  d[0] = e.x; d[1] = e.y; d[2] = e.z; d[3] = e.w;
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
  uint2 e = mma1688hEmu(mma1688hEmu(make_uint2(d[0], d[1]), a[0], a[1], b0), a[2], a[3], b1);
  d[0] = e.x; d[1] = e.y;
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
  uint2 e = mma1688hEmu(make_uint2(d[0], d[1]), a0, a1, b);
  d[0] = e.x; d[1] = e.y;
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
LF_EMU uint2 ldsm2Emu(uint32_t a) {
  const int lane = threadIdx.x & 31;
  uint32_t r[2];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    uint32_t row = __shfl_sync(~0u, a, 8 * m + (lane >> 2)) + (lane & 3) * 4;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r[m]) : "r"(row) : "memory");
  }
  return make_uint2(r[0], r[1]);
}
LF_EMU uint4 ldsm4Emu(uint32_t a) {
  const int lane = threadIdx.x & 31;
  uint32_t r[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint32_t row = __shfl_sync(~0u, a, 8 * m + (lane >> 2)) + (lane & 3) * 4;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r[m]) : "r"(row) : "memory");
  }
  return make_uint4(r[0], r[1], r[2], r[3]);
}
LF_EMU uint4 ldsm4tEmu(uint32_t a) {
  const int lane = threadIdx.x & 31;
  uint32_t r[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint32_t r0 = __shfl_sync(~0u, a, 8 * m + 2 * (lane & 3)) + (lane >> 2) * 2;
    uint32_t r1 = __shfl_sync(~0u, a, 8 * m + 2 * (lane & 3) + 1) + (lane >> 2) * 2;
    unsigned short lo, hi;
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(lo) : "r"(r0) : "memory");
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(hi) : "r"(r1) : "memory");
    r[m] = (uint32_t)lo | ((uint32_t)hi << 16);
  }
  return make_uint4(r[0], r[1], r[2], r[3]);
}
#endif
// (Volta: the rows' addresses shuffled from the lanes that name them, then 32-bit shared loads - or, transposed, two
// 16-bit loads from consecutive rows - giving each thread the registers ldmatrix gives it. By value for the same
// reason as the MMA above: as `__noinline__ (uint32_t* r, ...)` the caller's operand array was local memory)
__device__ __forceinline__ void ldsm2(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  uint2 v = ldsm2Emu(a); r[0] = v.x; r[1] = v.y;
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
#endif
}
// The bias tile, read straight into the accumulator layout instead of through ldmatrix. A bias stage is [row][LDB]
// with no XOR - it is padded, not swizzled - so the 8x8 matrix a lane needs is an address it can compute itself: four
// LDS.32, no shuffle. On Volta ldsm4 is 4 SHFL + 4 LDS, and a same-address, same-conflict bench put the shuffle at
// 38% of that read's cost (61.8-61.9% at two sizes), which is the whole of this
// substitution. Nothing else changes: the four words are already the halves the m16n8k8 accumulator holds, so there
// is no pack either.
//   matrix m occupies rows [rowBase + (m&1)*8, +8) and columns [colBase + (m>>1)*8, +8)
//   lane L holds row rowBase + (L>>2) + (m&1)*8, its bytes (L&3)*4 .. +3
template <int LDB>
__device__ __forceinline__ void bias4(uint32_t (&r4)[4], const half* B, int rowBase, int colBase) {
  // (c is a HALF offset: ldmatrix's byte offset (lane&3)*4 is two halves - the first form of this had 4, and the
  //  read-level probe caught it at 96 of 128 words wrong)
  const int lane = threadIdx.x & 31, q = lane >> 2, c = (lane & 3) * 2;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const half* a = B + (size_t)(rowBase + q + (m & 1) * 8) * LDB + colBase + (m >> 1) * 8 + c;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r4[m]) : "r"((uint32_t)__cvta_generic_to_shared(a)) : "memory");
  }
}

__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  uint4 v = ldsm4Emu(a); r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  uint4 v = ldsm4tEmu(a); r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#endif
}
// Volta's OWN tensor-core instruction. sm_70 has no m16n8k8 and no ldmatrix, but it has m8n8k4: one
// instruction computes 16 rows x 16 columns over 4 of k (four m8n8k4 operations, 1024 MACs) - the same
// work as one m16n8k8, on a 16-wide column tile instead of an 8-wide one. So a 16-key block of a 32-wide
// head is 8 instructions where the emulation spends 4 m16n8k8 = 8 x 80 on shuffles, converts and FMAs.
// The operands have to be in ITS layout (they are read straight out of the shared tiles in it, no
// ldmatrix), and D comes back on a 16x16 grid that m8Retile puts back into the m16n8k8 accumulators the
// rest of this file is written on:
//   A  Q[8*rb + (lane&3) + 4*hi][4*kb + {0,1}] and [4*kb + {2,3}]
//   B  K[8*cbc + (lane&3) + 4*hi][4*kb + {0,1}] and [4*kb + {2,3}]
//   D  the i'th is C[8*rb + (lane&1) + (i&2) + 4*hi][8*cbc + (i&4) + (lane&2) + (i&1)]
// (rb = (lane>>2)&1, cbc = ((lane>>2)>>1)&1, hi = lane>>4.) Both are checked against a CPU reference,
// max|err| 0, alone and against the emulation's own fragments.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define LF_M8N8K4 1
#else
#define LF_M8N8K4 0
#endif

// LF_FLASHGRID_M8: the m8 QK/PV path (the one D 16 and D 32 already take) extended to D 48 /
// D 64 - the head widths this tree builds and the profile still finds on the emulation. Off:
// every instantiation compiles exactly as before. dev/af3.md has the B-operand analysis.
#ifndef LF_FLASHGRID_M8
#define LF_FLASHGRID_M8 1
#endif
#if LF_M8N8K4
__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
// D's 16x16 grid onto the m16n8k8 accumulator of the 8-key column block cb (s0 = C[g][2t],
// s1 = C[g][2t+1], s2 = C[g+8][2t], s3 = C[g+8][2t+1]). Which register of D a thread needs is decided by
// the DESTINATION's g and t, so it must be picked from eight compile-time shuffles: a shuffle carrying
// the source lane's own choice hands back the wrong element (the first form of this missed 191 of 256).
__device__ __forceinline__ void m8Retile(const float (&d)[8], int cb, float (&s)[4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int L = (g & 1) | ((t & 1) << 1) | (cb << 3) | (((g >> 2) & 1) << 4);
  const int jb = (((g >> 1) & 1) << 1) | ((t >= 2) ? 4 : 0);
  float lo[8], hi[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { lo[i] = __shfl_sync(~0u, d[i], L); hi[i] = __shfl_sync(~0u, d[i], L | 4); }
  s[0] = jb == 0 ? lo[0] : jb == 2 ? lo[2] : jb == 4 ? lo[4] : lo[6];
  s[1] = jb == 0 ? lo[1] : jb == 2 ? lo[3] : jb == 4 ? lo[5] : lo[7];
  s[2] = jb == 0 ? hi[0] : jb == 2 ? hi[2] : jb == 4 ? hi[4] : hi[6];
  s[3] = jb == 0 ? hi[1] : jb == 2 ? hi[3] : jb == 4 ? hi[5] : hi[7];
}
#endif

constexpr int FA_BK = 64;
template <int D> __host__ __device__ constexpr int fa2Ldk() { return D == 32 || D == 8 ? D : D + 8; }
template <int D> __device__ __forceinline__ int fa2Kv(int r, int c) {
  if constexpr (D == 32) return r * D + (c ^ (((r >> 1) & 3) << 3));
  else if constexpr (D == 8) return r * 8 + c;
  else return r * (D + 8) + c;
}
// the channel a stage offset was swizzled FROM (fa2Kv's XOR undone), for the one writer that scatters by channel
// rather than copying a chunk: only D 32 swizzles its stage, at 16-byte granularity - the same 16 bytes a thread's
// eight channels occupy, so a chunk's eight channels come back as one XOR, not eight lookups.
template <int D> __device__ __forceinline__ int fa2KvC(int off, int r) {
  const int c = off - r * fa2Ldk<D>();
  if constexpr (D == 32) return c ^ (((r >> 1) & 3) << 3);
  else return c;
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
#ifndef LF_NO_FLASH_GRID
#define LF_NO_FLASH_GRID 0
#endif
#if LF_NO_FLASH_GRID != 0 && LF_NO_FLASH_GRID != 1
#error "LF_NO_FLASH_GRID must be 0 or 1"
#endif

constexpr uint32_t ONES_H2 = 0x3C003C00u;      // half2(1, 1)
#if !LF_NO_FLASH_GRID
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
    int qlo = 0, int qhi = 0, int biasRows = 0)
#if LF_OWN_AF3(4, 12)
{
  // flashGridHalfAt and flashStridedAt stage in registers only on ccMajor() < 8.
  // Only flashGridHalfLaunch asks for two warps at D48, if four warps do not fit.
  if constexpr (LF_NEVER_PRE_AMPERE && (REG || (!STRIDED && D == 48 && WARPS == 2 && BK == 48 &&
      2 * faStage<48, 4, 48>() <= 48 * 1024))) LF_TRAP
  // [qlo, qhi): the queries this launch computes (qhi 0: all n) - several GPUs, each its own query rows; biasRows: the
  // rows a head's bias plane holds (0: n), its first being query qlo's
  constexpr int BQ = 16 * WARPS, LDK = fa2Ldk<D>(), LDB = BK + 8, NT = WARPS * 32;
  // (D 48/64 take the m8 path only when LF_FLASHGRID_M8 asks for it, and only where that
  // instruction exists at all: on sm_75 and up LF_M8N8K4 is 0, the m8 blocks are preprocessed
  // out, and a true value here would stand D 48's own branch down for a generic QK it beats)
  constexpr bool FM8W = LF_M8N8K4 && LF_FLASHGRID_M8 && (D == 48 || D == 64);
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
#if LF_M8N8K4
  // a V100 (sm_70) at D 16 or 32: the PV product's B fragment wants four KEYS of one dim, so V is staged
  // transposed - [dim][key] with key contiguous, the 4-key group XOR the same one flashGrid2R's PV uses. sm_70 has
  // no cp.async, so the launched form is the register-staged one; this leaves every other arch untouched.
  constexpr bool VTM = REG && (D == 16 || D == 32 || FM8W);
  auto vtOffH = [](int dim, int key) { return dim * BK + ((((key >> 2) ^ ((dim >> 2) & 3)) << 2) | (key & 3)); };
#endif
  auto storeR = [&]() {
    if constexpr (REG) {
      half *K = Kst(0), *V = Vst(0), *B = Bst(0);
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if ((kvMeta[k] >> 16) >= 0x7FFF) continue;
        *reinterpret_cast<uint4*>(K + (kvMeta[k] & 0xFFFF)) = kr[k][0];
#if LF_M8N8K4
        if constexpr (VTM) {
          // eight channels of one key, scattered: eight 2-byte stores a chunk, and a tile is KV_PER chunks a
          // thread (one at D 16, two at D 32 - the same eight stores twice)
          const int key = (kvMeta[k] >> 16), c0 = fa2KvC<D>(kvMeta[k] & 0xFFFF, key);
          const half* s8 = reinterpret_cast<const half*>(&kr[k][1]);
#pragma unroll
          for (int i = 0; i < 8; ++i) V[vtOffH(c0 + i, key)] = s8[i];
        } else
#endif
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
#if LF_M8N8K4
  // a V100 (sm_70): Q on m8n8k4's own A grid - 2 registers a 4-k chunk, four of them covering 16 k. Which
  // register of which lane a thread needs is decided by the DESTINATION's row, so it must be picked from
  // compile-time shuffles: a shuffle carrying the source lane's own choice hands back the wrong element.
  // Q does not depend on the key block, so this happens once a launch. `qa` holds 16 k a group (its four
  // registers are the two rows' halves at e and e + 8), so a group is a `ks`, and 32 k is two of them.
  uint32_t qm8[(D == 16 || D == 32 || FM8W) ? D / 4 : 1][2] = {};
  if constexpr (D == 16 || D == 32 || FM8W) {
    const int mrb = (lane >> 2) & 1, Lb = ((lane & 3) << 2) | ((lane >> 4) << 4);
#pragma unroll
    for (int ks = 0; ks < D / 16; ++ks) {
      const uint32_t p4[4] = {qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kb = ks * 4 + j, r = (j >> 1) * 2, ta = (2 * j) & 3, tb = (ta + 1) & 3;
        uint32_t lo = __shfl_sync(~0u, p4[r], Lb | ta), hi = __shfl_sync(~0u, p4[r + 1], Lb | ta);
        qm8[kb][0] = mrb ? hi : lo;
        lo = __shfl_sync(~0u, p4[r], Lb | tb); hi = __shfl_sync(~0u, p4[r + 1], Lb | tb);
        qm8[kb][1] = mrb ? hi : lo;
      }
    }
  }
#endif
  float o[D / 8][4] = {};
#if LF_M8N8K4
  // the m8n8k4 grid - eight accumulators a 16-dim group, so D 32 is two of them - retiled into o once at the end
  float o8[VTM ? D / 16 : 1][8] = {};
  float sOwn = 0.f;                                          // P's row sum in f32, off the A fragments
#endif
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
#if LF_M8N8K4
        bias4<LDB>(r4, B, warp * 16, nt * 8);      // (a bias stage has no XOR: four LDS.32, no shuffle)
#else
        ldsm4(r4, rowp + nt * 8);
#endif
        if constexpr (D == 48 && !FM8W) {   // the m8 path, when on, owns this head width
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
#if LF_M8N8K4
          if constexpr (D == 16 || D == 32 || FM8W) {
            // m8n8k4 covers 16 queries x 16 keys over four of k, so D 16 is four of them and D 32 eight, all into
            // one accumulator; m8Retile then puts the 16x16 grid onto sv's two 8-key accumulators. The bias and the
            // last tile's mask are already in sv, in f32, so the product is ADDED to them - flashGrid2R's QK form,
            // and the same one arithmetic difference.
            const int bcol = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
            float d8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kb = 0; kb < D / 4; ++kb) {
              const uint2 bb = *reinterpret_cast<const uint2*>(K + fa2Kv<D>(nt * 8 + bcol, 4 * kb));
              mmaM8N8K4(d8, qm8[kb][0], qm8[kb][1], bb.x, bb.y);
            }
            float s4[4];
            m8Retile(d8, 0, s4);
#pragma unroll
            for (int i = 0; i < 4; ++i) sv[nt][i] += s4[i];
            m8Retile(d8, 1, s4);
#pragma unroll
            for (int i = 0; i < 4; ++i) sv[nt + 1][i] += s4[i];
          } else
#endif
          // (braced, as fusedtriangle.cuh:1686 says: an `else` that a #pragma'd loop follows directly is not what
          // this reads as - the brace stays in both preprocessor states, the `else` before the #endif)
          {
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
#if LF_M8N8K4
      // VTM's PV reads V straight out of the transposed stage (no ldmatrix either side), so this prefetch's result is
      // never used - a dead ldmatrix, which on Volta is 4 shuffles + 4 shared loads a key tile for nothing. (The other
      // two ldsm4t of this buffer sit inside the generic PV loop, which VTM discards.)
      if constexpr (!VTM) ldsm4t(vb[0], V + fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
#else
      ldsm4t(vb[0], V + fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
#endif
      float n0, n1;
      if (tile == 0) {
        n0 = t0; n1 = t1;
        m0 = n0; m1 = n1;
      } else {
        n0 = fmaxf(m0, t0); n1 = fmaxf(m1, t1);
        float c0 = exp2f(m0 - n0), c1 = exp2f(m1 - n1);
        m0 = n0; m1 = n1;
#if LF_M8N8K4
        if constexpr (VTM) {
          // the m8n8k4 accumulator's rows are 8 rb + (lane&1) + (i&2) + 4 hi: a lane's eight are two rows, r0 and
          // r0 + 2, where c0 / c1 belong to the m16n8k8 layout's rows g and g + 8. Each row's factor therefore comes
          // back from its own quad - both candidates shuffled unconditionally, the destination's rb selecting, as
          // flashGrid2R's PV does.
          const int rb2 = (lane >> 2) & 1, r0 = 8 * rb2 + (lane & 1) + 4 * (lane >> 4);
          const int q0 = 4 * (r0 & 7), q1 = 4 * ((r0 + 2) & 7);
          const float e0 = __shfl_sync(~0u, c0, q0), e1 = __shfl_sync(~0u, c1, q0);
          const float h0 = __shfl_sync(~0u, c0, q1), h1 = __shfl_sync(~0u, c1, q1);
          const float f0 = rb2 ? e1 : e0, f2 = rb2 ? h1 : h0;
          const int ra = 8 * rb2 + (lane & 3) + 4 * (lane >> 4), qa2 = 4 * (ra & 7);
          const float k0 = __shfl_sync(~0u, c0, qa2), k1 = __shfl_sync(~0u, c1, qa2);
          sOwn *= rb2 ? k1 : k0;
#pragma unroll
          for (int dg = 0; dg < D / 16; ++dg) { o8[dg][0] *= f0; o8[dg][1] *= f0; o8[dg][4] *= f0; o8[dg][5] *= f0;
                                               o8[dg][2] *= f2; o8[dg][3] *= f2; o8[dg][6] *= f2; o8[dg][7] *= f2; }
        } else
#endif
        {
#pragma unroll
          for (int et = 0; et < D / 8; ++et) { o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1; }
        }
        lsum0 *= c0; lsum2 *= c1;
      }
      // P = 2^(S - max), two at a time in f16 (ex2.approx.f16x2: the result is already the packed A
      // fragment the PV product reads, so no pack - but NOT half the SFU work, as this said: on sm_80 it
      // is two scalar MUFU.EX2.F16 in the SASS, 48 a warp's 48-key tile beside its 54 HMMA, each ~8 pipe
      // cycles, so the SFU is as busy as the tensor pipe, ~40% each; dev/af2.md, the SASS
      // experiment); its row sums on the tensor cores (P . ones), accumulated in f32 like O
#if LF_M8N8K4
      if constexpr (VTM) {
        // P V on Volta's own tensor core: 16 queries x 16 keys x 16 dims, four keys an instruction. A comes from the
        // scores' registers by shuffle, B out of the transposed V as one 8-byte read a fragment, and no ldmatrix
        // either side. The row sums fall out of the same A registers in f32, replacing the emulated ones-row MMA.
        const int rb2 = (lane >> 2) & 1, Lb = ((lane & 3) << 2) | ((lane >> 4) << 4);
        const int dcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
#pragma unroll
        for (int t = 0; t < BK / 16; ++t) {
          uint32_t pa[4] = { ex2h2(pack2(sv[2 * t][0] - n0, sv[2 * t][1] - n0)), ex2h2(pack2(sv[2 * t][2] - n1, sv[2 * t][3] - n1)),
                             ex2h2(pack2(sv[2 * t + 1][0] - n0, sv[2 * t + 1][1] - n0)),
                             ex2h2(pack2(sv[2 * t + 1][2] - n1, sv[2 * t + 1][3] - n1)) };
          float srow = 0.f;
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const int r = (kb >> 1) * 2, ta = (2 * kb) & 3, tb = (ta + 1) & 3;
            uint32_t lo = __shfl_sync(~0u, pa[r], Lb | ta), hi = __shfl_sync(~0u, pa[r + 1], Lb | ta);
            const uint32_t A0 = rb2 ? hi : lo;
            lo = __shfl_sync(~0u, pa[r], Lb | tb); hi = __shfl_sync(~0u, pa[r + 1], Lb | tb);
            const uint32_t A1 = rb2 ? hi : lo;
            const float2 x = __half22float2(asH2(A0)), y = __half22float2(asH2(A1));
            srow += (x.x + x.y) + (y.x + y.y);
            // D 32 is two 16-dim groups, each on its own accumulator; the row sum comes off A, which the second
            // group does not duplicate, so it is added once
#pragma unroll
            for (int dg = 0; dg < D / 16; ++dg) {
              const uint2 bb = *reinterpret_cast<const uint2*>(V + vtOffH(dcol + 16 * dg, 16 * t + 4 * kb));
              mmaM8N8K4(o8[dg], A0, A1, bb.x, bb.y);
            }
          }
          sOwn += srow;
        }
      } else
#endif
      // (braced like the QK stage above: this loop's #pragma must not be the first thing an `else` meets)
      {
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
    }
    // (REG: tile+1, loaded while this one computed, into the stage every warp has finished reading; then
    // tile+2's loads issued, to land while tile+1 computes)
    if constexpr (REG) {
      __syncthreads();
      if (tile + 1 < tiles) { storeR(); __syncthreads(); if (tile + 2 < tiles) loadR((tile + 2) * BK); }
    }
  }
  if (!warpLive) return;
#if LF_M8N8K4
  if constexpr (VTM) {
#pragma unroll
    for (int dg = 0; dg < D / 16; ++dg) {
      m8Retile(o8[dg], 0, o[2 * dg]);                        // dims 16 dg .. 16 dg + 7
      m8Retile(o8[dg], 1, o[2 * dg + 1]);                    // ... and 16 dg + 8 .. 16 dg + 15
    }
    lsum0 = __shfl_sync(~0u, sOwn, 16 * ((g >> 2) & 1) + (g & 3));
    lsum2 = __shfl_sync(~0u, sOwn, 16 * ((g >> 2) & 1) + 4 + (g & 3));
  }
#endif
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
#else
;
#endif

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
    const float* qBias)
#if LF_OWN(5)
{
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
#if LF_M8N8K4
  // a V100 at D 32: m8n8k4's PV B fragment wants four contiguous KEYS of one dim, so V is staged [dim][key] with the same
  // 4-key XOR flashGridHalf uses, and its copy cannot stay a 16-byte cp.async - eight channels of one key become eight
  // 2-byte stores. That is a plain store into the buffer the warp is not reading: every warp owns its own two stages.
  constexpr bool VTS = D == 32 || D == 48;
  auto vtOffS = [](int dim, int key) { return dim * BK + ((((key >> 2) ^ ((dim >> 2) & 3)) << 2) | (key & 3)); };
  auto putV = [&](half* V, int off, int key, const half* src, bool ok) {
    if constexpr (VTS) {
      const uint4 v4 = ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
      const half* s8 = reinterpret_cast<const half*>(&v4);
      const int c0 = off - key * LDK;
#pragma unroll
      for (int i = 0; i < 8; ++i) V[vtOffS(c0 + i, key)] = s8[i];
    } else {
      cpAsync16(V + off, src, ok);
    }
  };
#else
  auto putV = [&](half* V, int off, int key, const half* src, bool ok) { (void)key; cpAsync16(V + off, src, ok); };
#endif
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
          putV(V, kvOff[k], kvJ[k], src + Wd, true);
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
      putV(V, kvOff[k], kvJ[k], src + Wd, ok);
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
#if LF_M8N8K4
  // a V100 (sm_70): Q on m8n8k4's own A grid, as flashGridHalf builds it - a group of `qa` is 16 k, so 32 k is two of
  // them, and Q does not depend on the key tile, so this happens once a launch.
  uint32_t qm8[(D == 16 || D == 32 || D == 48) ? D / 4 : 1][2] = {};
  if constexpr (D == 16 || D == 32 || D == 48) {
    if (warp < tiles) {
      const int mrb = (lane >> 2) & 1, Lb = ((lane & 3) << 2) | ((lane >> 4) << 4);
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        const uint32_t p4[4] = {qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kb = ks * 4 + j, r = (j >> 1) * 2, ta = (2 * j) & 3, tb = (ta + 1) & 3;
          uint32_t lo = __shfl_sync(~0u, p4[r], Lb | ta), hi = __shfl_sync(~0u, p4[r + 1], Lb | ta);
          qm8[kb][0] = mrb ? hi : lo;
          lo = __shfl_sync(~0u, p4[r], Lb | tb); hi = __shfl_sync(~0u, p4[r + 1], Lb | tb);
          qm8[kb][1] = mrb ? hi : lo;
        }
      }
    }
  }
#endif
  float o[D / 8][4] = {};
#if LF_M8N8K4
  // (VTS and vtOffS are above, beside the staging they serve: the row sums come off the A fragments in f32 instead of an
  // emulated ones-MMA, and the m8n8k4 grid needs two accumulators - one instruction returns 16 dims, this head is 32)
  float o8[VTS ? D / 16 : 1][8] = {};
  float sOwn = 0.f;
#endif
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
      if constexpr (D == 48 && !LF_M8N8K4) {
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
#if LF_M8N8K4
        if constexpr (D == 48) {
          // Paired m8n8k4 QK (as flashGridHalf's): one 16-key chain at keys nt*8 .. nt*8+15 feeds both sv[nt] (retile
          // cb 0, keys nt*8+0..7) and sv[nt+1] (retile cb 1, keys nt*8+8..15). The per-8-key form started one chain at
          // nt*8 and one at (nt+1)*8 and kept only cb 0 each time: it computed the middle keys twice and, at the last
          // nt, read K rows 32..39 from the adjacent V stage only to discard cb 1. Every retained key reads the same
          // K rows in the same k order as before; only D=48 takes this path (D=16/32 keep their code and SASS).
          const int bcol = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
          float d8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int kb = 0; kb < D / 4; ++kb) {
            const uint2 bb = *reinterpret_cast<const uint2*>(K + (nt * 8 + bcol) * LDK + 4 * kb);
            mmaM8N8K4(d8, qm8[kb][0], qm8[kb][1], bb.x, bb.y);
          }
          float s4[4];
          m8Retile(d8, 0, s4);
#pragma unroll
          for (int i = 0; i < 4; ++i) sv[nt][i] += s4[i];
          m8Retile(d8, 1, s4);
#pragma unroll
          for (int i = 0; i < 4; ++i) sv[nt + 1][i] += s4[i];
        } else
#endif
        {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#if LF_M8N8K4
          if constexpr (D == 16 || D == 32) {
            // m8n8k4 covers 16 queries x 16 keys over four of k: D 16 is four instructions, D 32 eight, one accumulator;
            // m8Retile puts the 16x16 grid onto sv's two 8-key blocks. This stage has no XOR - LDK is D + 8, so a lane's
            // four contiguous k are 8-byte aligned - and the bias and the last tile's mask are already in sv in f32, so
            // the product is ADDED to them (the same one arithmetic difference as flashGridHalf's).
            const int bcol = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
            float d8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kb = 0; kb < D / 4; ++kb) {
              const uint2 bb = *reinterpret_cast<const uint2*>(K + ((nt + s) * 8 + bcol) * LDK + 4 * kb);
              mmaM8N8K4(d8, qm8[kb][0], qm8[kb][1], bb.x, bb.y);
            }
            float s4[4];
            m8Retile(d8, 0, s4);
#pragma unroll
            for (int i = 0; i < 4; ++i) sv[nt + s][i] += s4[i];
            continue;
          }
#endif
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
#if LF_M8N8K4
      if constexpr (VTS) {
        // the m8n8k4 accumulator's rows are 8 rb + (lane&1) + (i&2) + 4 hi: a lane's eight are two rows, rr0 and rr0 + 2,
        // where c0 / c1 belong to the m16n8k8 layout's rows g and g + 8 - so each row's factor comes back from its own
        // quad, both candidates shuffled and the destination's rb selecting, as flashGridHalf's PV does.
        const int rb2 = (lane >> 2) & 1, rr0 = 8 * rb2 + (lane & 1) + 4 * (lane >> 4);
        const int qa0 = 4 * (rr0 & 7), qa1 = 4 * ((rr0 + 2) & 7);
        const float e0 = __shfl_sync(~0u, c0, qa0), e1 = __shfl_sync(~0u, c1, qa0);
        const float h0 = __shfl_sync(~0u, c0, qa1), h1 = __shfl_sync(~0u, c1, qa1);
        const float f0 = rb2 ? e1 : e0, f2 = rb2 ? h1 : h0;
        const int ra = 8 * rb2 + (lane & 3) + 4 * (lane >> 4), qs = 4 * (ra & 7);
        const float ks0 = __shfl_sync(~0u, c0, qs), ks1 = __shfl_sync(~0u, c1, qs);
        sOwn *= rb2 ? ks1 : ks0;
#pragma unroll
        for (int dg = 0; dg < D / 16; ++dg) { o8[dg][0] *= f0; o8[dg][1] *= f0; o8[dg][4] *= f0; o8[dg][5] *= f0;
                                        o8[dg][2] *= f2; o8[dg][3] *= f2; o8[dg][6] *= f2; o8[dg][7] *= f2; }
      } else
#endif
      {
#pragma unroll
        for (int et = 0; et < D / 8; ++et) { o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1; }
      }
    }
    m0 = n0; m1 = n1;
#pragma unroll
    for (int t = 0; t < BK / 16; ++t) {
      uint32_t pa[4] = { ex2h2(pack2(sv[2 * t][0] - n0, sv[2 * t][1] - n0)), ex2h2(pack2(sv[2 * t][2] - n1, sv[2 * t][3] - n1)),
                         ex2h2(pack2(sv[2 * t + 1][0] - n0, sv[2 * t + 1][1] - n0)),
                         ex2h2(pack2(sv[2 * t + 1][2] - n1, sv[2 * t + 1][3] - n1)) };
#if LF_M8N8K4
      if constexpr (!VTS)
#endif
        mma16816_lsum(l0, l1, pa, ONES_H2, ONES_H2);
#if LF_M8N8K4
      if constexpr (VTS) {
        // read a fragment, and the row sums from the same A registers in f32 (so the ones-MMA above is not issued).
        const int rb2 = (lane >> 2) & 1, Lb = ((lane & 3) << 2) | ((lane >> 4) << 4);
        const int dcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
        float srow = 0.f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          const int rr = (kb >> 1) * 2, ta = (2 * kb) & 3, tb = (ta + 1) & 3;
          uint32_t lo = __shfl_sync(~0u, pa[rr], Lb | ta), hi = __shfl_sync(~0u, pa[rr + 1], Lb | ta);
          const uint32_t A0 = rb2 ? hi : lo;
          lo = __shfl_sync(~0u, pa[rr], Lb | tb); hi = __shfl_sync(~0u, pa[rr + 1], Lb | tb);
          const uint32_t A1 = rb2 ? hi : lo;
          const float2 x = __half22float2(asH2(A0)), y = __half22float2(asH2(A1));
          srow += (x.x + x.y) + (y.x + y.y);
#pragma unroll
          for (int dg = 0; dg < D / 16; ++dg) {
            const uint2 bb = *reinterpret_cast<const uint2*>(V + vtOffS(dcol + 16 * dg, 16 * t + 4 * kb));
            mmaM8N8K4(o8[dg], A0, A1, bb.x, bb.y);
          }
        }
        sOwn += srow;
      } else
#endif
      {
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
  }
#if LF_M8N8K4
  if constexpr (VTS) {
    // the m8n8k4 grid onto the m16n8k8 accumulators the merge below speaks, and the row sums from sOwn (the A fragments)
#pragma unroll
    for (int dg = 0; dg < D / 16; ++dg) {
      m8Retile(o8[dg], 0, o[2 * dg]);
      m8Retile(o8[dg], 1, o[2 * dg + 1]);
    }
    l0 = __shfl_sync(~0u, sOwn, 16 * ((g >> 2) & 1) + (g & 3));
    l1 = __shfl_sync(~0u, sOwn, 16 * ((g >> 2) & 1) + 4 + (g & 3));
  }
#endif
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
#else
;
#endif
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
                             const float* __restrict__ mask, float* __restrict__ out, int n, int heads, size_t r0, bool tr, float scale)
#if LF_OWN(1)
{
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
#else
;
#endif

__global__ void flashGridF32Generic(const float* __restrict__ qkvg, const float* __restrict__ bias, int biasStride,
                                    const float* __restrict__ mask, float* __restrict__ out, int n, int heads, int D,
                                    size_t r0, bool tr, float scale)
#if LF_OWN(0)
{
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
#else
;
#endif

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
#ifndef LF_FA2_A16
#define LF_FA2_A16 1
#endif
// Shared with flash2RA16(): four blocks including the driver reserve.
constexpr size_t FA2_A16_MIN_PER_SM = 4 * (1024 +
    std::max(2 * fa2Stage<32, 2, 48, 2, 2>(), (size_t)2 * 2 * 16 * 2 * (32 + 8) * 2));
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
#ifndef LF_GRID48_FIXED80
#define LF_GRID48_FIXED80 0
#endif
template <int D, int WARPS, int BK, int MT = 2, int RR = 1, bool NB = false, bool ONE = false, class OT = half, bool SPEC = false, bool A16 = (bool)LF_ACC16
#if LF_GATE_OUT_SM12
          , bool NOGATE = false  // (go12 reads no gate and writes O / l ungated)
#endif
#if LF_GRID48_FIXED80
          , bool GRID48 = false
#endif
          >
__global__ void __launch_bounds__(WARPS * RR * 32, fa2LaunchMinBlocks<D, WARPS, BK, MT, RR, ONE, A16>()) flashGrid2R(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, OT* __restrict__ out, int n, int heads, float scale, const float* qBias, size_t rowsTotal,
    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw)
#if LF_OWN(3)
{
#if defined(LF_AF3_MAIN_TU)
  // AF3's 32-wide grid. flashRegStaged() needs cc < 8.0, fa2Bk32() needs
  // 8.9 or 12.x and go12::on() needs 8.9 or 12.x. Keep the standalone probes.
  if constexpr (LF_ON_SM90A && D == 32 && WARPS == 2 && MT == 2 && RR == 2 && !NB) {
    if constexpr (ONE || (BK == 32 && SPEC && A16)) LF_TRAP
#if LF_GATE_OUT_SM12
    if constexpr (NOGATE) LF_TRAP
#endif
    // flash2RA16() fits four blocks and fg2rl2Retry() excludes cc 9.0.
    // LF_FA2_A16=0 still needs both f32 fallbacks on Hopper.
    if constexpr (SPEC && !A16 && (BK == 48 || BK == 64) && LF_FA2_A16 &&
                  FA2_A16_MIN_PER_SM <= 228 * 1024) LF_TRAP
  }
#endif
#if LF_GRID48_FIXED80
  if constexpr (GRID48) {
    static_assert(D == 32 && BK == 48 && WARPS == 2 && RR == 2 && MT == 2 && !NB && !ONE && SPEC && A16);
    heads = 4; qBias = nullptr; sw = 0; posStride = 512; rowStride = (size_t)n * 512;
    outPosStride = 128; outRowStride = (size_t)n * 128;
  }
#endif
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
  // Volta's PV (see the tile loop): the accumulators stay in the m8n8k4 layout across the whole key loop, whose
  // B fragment is four KEYS at one head dim - four rows of the V tile, not contiguous - so V is staged
  // transposed (V[dim][key]) for a 32-wide head, its four keys one 8-byte load. That takes exactly the bytes V's
  // own stage already takes there (D * BK halves, LDK being D): the key index carries an XOR swizzle instead of
  // padding, which lands the 16 dims a warp's B loads on 16 distinct bank pairs (bank 2 d + 2 (d >> 2) & 3).
  constexpr bool VT32 = D == 32 && LF_M8N8K4;
  auto vtOff = [](int dim, int key) { return dim * BK + ((((key >> 2) ^ ((dim >> 2) & 3)) << 2) | (key & 3)); };
  // eight dims of one key (the 16 bytes a V copy lands) into that layout; the halves arrive as four words so
  // that nothing takes the address of the registers they came in
  auto storeVT = [&](half* VT, int dim0, int key, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t u = q == 0 ? w0 : q == 1 ? w1 : q == 2 ? w2 : w3;
      const int dim = dim0 + 2 * q;
      VT[vtOff(dim, key)] = __ushort_as_half((unsigned short)(u & 0xFFFFu));
      VT[vtOff(dim + 1, key)] = __ushort_as_half((unsigned short)(u >> 16));
    }
  };
  const size_t rowsHere = rowsTotal, perHead = (rowsHere + RR - 1) / RR;
  // sw > 0: the blocks of one head walk sw row groups across each query tile before the next tile, so the resident
  // blocks share a bias tile (n x 64 halves, re-read from HBM by every row group once a head's bias outgrows L2) as
  // well as their rows' K and V; 0: the query tiles of one row group, then the next (K/V shared, bias not)
  size_t b, qt;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && LF_GRID_HEADS_ADA
  // Adjacent 32-wide heads share a cache line. Keep the original order
  // for partial head grids, other input strides and explicit swizzles.
  if (D == 32 && WARPS == 2 && BK == 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
      std::is_same_v<OT, __nv_bfloat16> && sw == fg2rl2::ADA_HEADS_SW && heads == 8 && n >= 256 && n < 512 &&
      gridDim.y == perHead * 8 && posStride == 1024) {
    b = (blockIdx.y & 7u) * perHead + (blockIdx.y >> 3);
    qt = blockIdx.x;
  } else
#endif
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
  const half* biasHead = NB ? nullptr : bias + (size_t)h * n * biasStride;
  constexpr int KV_PER = (KV_CHUNKS + NTR - 1) / NTR, B_PER = (B_CHUNKS + NT - 1) / NT;
  const half* kvSrc[KV_PER]; int kvOff[KV_PER], kvJ[KV_PER], kvC[VT32 ? KV_PER : 1];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    int u = k * NTR + tr, jj = u / (D / 8), c = (u % (D / 8)) * 8;
    kvJ[k] = (KV_CHUNKS % NTR == 0 || u < KV_CHUNKS) ? jj : 1 << 30;
    kvOff[k] = fa2Kv<D>(jj, c);
    if constexpr (VT32) kvC[k] = c;
    kvSrc[k] = base + (size_t)jj * posStride + Wd + c;
  }
  const half* bSrc[B_PER]; int bOff[B_PER], bC[B_PER]; bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    int u = k * NT + threadIdx.x, qi = u / (BK / 8), c = (u % (BK / 8)) * 8, i = q0 + qi;
    bool valid = B_CHUNKS % NT == 0 || u < B_CHUNKS;
    bRow[k] = valid && i < n; bC[k] = valid ? c : 1 << 30; bOff[k] = valid ? qi * LDB + c : 0;
    bSrc[k] = NB ? nullptr : biasHead + (size_t)(bRow[k] ? i : 0) * biasStride + c;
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
          if constexpr (VT32) {
            const uint4 w = *reinterpret_cast<const uint4*>(kvCur[k] + Wd);
            storeVT(V, kvC[k], kvJ[k], w.x, w.y, w.z, w.w);
          } else cpAsync16(V + kvOff[k], kvCur[k] + Wd, true);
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
      if constexpr (VT32) {
        uint4 w = ok ? *reinterpret_cast<const uint4*>(kvCur[k] + Wd) : make_uint4(0, 0, 0, 0);
        storeVT(V, kvC[k], kvJ[k], w.x, w.y, w.z, w.w);
      } else cpAsync16(V + kvOff[k], (ok ? kvCur[k] : base) + Wd, ok);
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
        if constexpr (VT32) storeVT(V, kvC[k], kvJ[k], rkv[k][1].x, rkv[k][1].y, rkv[k][1].z, rkv[k][1].w);
        else *reinterpret_cast<uint4*>(V + kvOff[k]) = rkv[k][1];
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
#if LF_M8N8K4
  // the same Q in the m8n8k4 A fragment's layout - one row a thread (8*rb + (lane&3) + 4*hi) and four of k
  // a register pair, so four registers a key-16 step where qa takes two. That is the price of Volta's
  // instruction, and the reason only the 32-wide heads take it here
  uint32_t qma[MT][D == 32 ? D / 4 : 1][2];
  if constexpr (D == 32) {
    const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int kb = 0; kb < D / 4; ++kb) {
        qma[mt][kb][0] = q2(q0 + warp * 16 * MT + mt * 16 + arow, 4 * kb);
        qma[mt][kb][1] = q2(q0 + warp * 16 * MT + mt * 16 + arow, 4 * kb + 2);
      }
  }
#endif
  if constexpr (D == 8) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { qa[mt][0][0] = q2(ib(mt), tig * 2); qa[mt][0][1] = q2(ib(mt) + 8, tig * 2); }
  } else if constexpr (D == 32 && LF_M8N8K4) {
    // (Q went to qma above: this layout is what the emulated m16n8k8 wants, and Volta's own instruction does
    // not read it)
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
  constexpr bool M8 = VT32 && !ACC16;      // (Volta's PV in the m8n8k4 accumulators, wherever P V is not in f16)
  using OA = std::conditional_t<ACC16, uint32_t, float>;
  OA o[MT][D / 8][ACC16 ? 2 : 4] = {};
  // Volta's PV keeps the output in the m8n8k4 accumulators instead (M8). They take the same registers: D 32
  // over two 16-wide column blocks, eight floats a lane each, the row a lane's eight all share decided by rb.
  float o8[M8 ? MT : 1][M8 ? D / 16 : 1][8] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
  // M8: the row sums in the A fragments' own layout (a lane's A row is 8 rb + (lane&3) + 4 hi, so it sums
  // its whole row), moved onto lsum0 / lsum2 - the m16n8k8 layout the epilogue reads - once a launch
  float sOwn[M8 ? MT : 1] = {};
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
#if LF_M8N8K4
          bias4<LDB>(r4, B, warp * 16 * MT + mt * 16, nt * 8);   // (row base as rowp: this kernel tiles MT rows a warp)
#else
          ldsm4(r4, rowp + nt * 8);
#endif
          sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
        }
      }
    }
    uint32_t kb[2][4];
    if constexpr (D == 64 || (D == 32 && !LF_M8N8K4)) ldsm4(kb[0], K + fa2Kv<D>(lane & 7, (lane >> 3) * 8));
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
#if LF_M8N8K4
      // a 16-key block at a time on Volta's own tensor core: eight m8n8k4 instructions cover D 32 (four of
      // k each) for the block, then m8Retile puts the 16x16 grid back onto sh's two 8-key accumulators.
      // The bias (and the last tile's mask, patched into sh above) is added here instead of being
      // accumulated through f16, which is the one arithmetic difference the port makes
      const int bcol = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
#pragma unroll
      for (int nt = 0; nt < BK / 8; nt += 2) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float d8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int kb = 0; kb < D / 4; ++kb) {
            const uint2 bb = *reinterpret_cast<const uint2*>(K + fa2Kv<D>(nt * 8 + bcol, 4 * kb));
            mmaM8N8K4(d8, qma[mt][kb][0], qma[mt][kb][1], bb.x, bb.y);
          }
          float s4[4];
          m8Retile(d8, 0, s4);
          float2 u = __half22float2(asH2(sh[mt][nt][0])), v = __half22float2(asH2(sh[mt][nt][1]));
          sh[mt][nt][0] = pack2(s4[0] + u.x, s4[1] + u.y);
          sh[mt][nt][1] = pack2(s4[2] + v.x, s4[3] + v.y);
          m8Retile(d8, 1, s4);
          u = __half22float2(asH2(sh[mt][nt + 1][0])); v = __half22float2(asH2(sh[mt][nt + 1][1]));
          sh[mt][nt + 1][0] = pack2(s4[0] + u.x, s4[1] + u.y);
          sh[mt][nt + 1][1] = pack2(s4[2] + v.x, s4[3] + v.y);
        }
      }
#else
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
#endif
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
    if constexpr (D != 8 && !M8) ldsm4t(vb[0], V + fa2Kv<D>(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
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
          } else if constexpr (M8) {
            // the m8n8k4 accumulator's rows are 8 rb + (lane&1) + (i&2) + 4 hi: all eight of a lane's are in the
            // same half (rb picks it), but they are two different rows - r0 and r0 + 2 - where c0 / c1 belong to
            // the m16n8k8 layout's rows g = lane>>2 and g + 8. So each row's factor comes back from its own quad,
            // both candidates shuffled unconditionally (a shuffle in a branch on rb, or an argument that read rb,
            // hands back the source lane's own choice) and the destination's rb selecting
            const int mrb = (lane >> 2) & 1, r0 = 8 * mrb + (lane & 1) + 4 * (lane >> 4);
            const int s0 = 4 * (r0 & 7), s1 = 4 * ((r0 + 2) & 7);
            const float e0 = __shfl_sync(~0u, c0, s0), e1 = __shfl_sync(~0u, c1, s0);
            const float g0 = __shfl_sync(~0u, c0, s1), g1 = __shfl_sync(~0u, c1, s1);
            const float f0 = mrb ? e1 : e0, f2 = mrb ? g1 : g0;
            const int ra = 8 * mrb + (lane & 3) + 4 * (lane >> 4), sa = 4 * (ra & 7);
            const float h0 = __shfl_sync(~0u, c0, sa), h1 = __shfl_sync(~0u, c1, sa);
            sOwn[mt] *= mrb ? h1 : h0;
#pragma unroll
            for (int e = 0; e < D / 16; ++e) {
              o8[mt][e][0] *= f0; o8[mt][e][1] *= f0; o8[mt][e][4] *= f0; o8[mt][e][5] *= f0;
              o8[mt][e][2] *= f2; o8[mt][e][3] *= f2; o8[mt][e][6] *= f2; o8[mt][e][7] *= f2;
            }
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
        if constexpr (!M8) mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
      }
      if constexpr (M8) {
        // P V on Volta's own tensor core: o8[mt][e] += P[16q][16k] V[16k][16d], four keys an instruction, the
        // two 16-wide column blocks of the 32-wide head the two accumulator sets. A comes from the scores'
        // registers by shuffle (P[row][key] lives on the lane g = row & 7, t = (key >> 1) & 3, in the register
        // index (row >= 8) of the 8-key block key / 8), B straight out of the transposed V: four keys of one dim
        // are one 8-byte load, no ldmatrix and no emulation either side. The row sums fall out of the same A
        // registers in f32, which replaces the emulated ones-row MMA the m16n8k8 layout needed.
        const int mrb = (lane >> 2) & 1, Lb = ((lane & 3) << 2) | ((lane >> 4) << 4);
        const int dcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
        float s[MT] = {};
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {             // keys 4 kb .. 4 kb + 3, a register pair each
          const int r = (kb >> 1) * 2;               // pa of that 8-key block, row g
          const int ta = (2 * kb) & 3, tb = (ta + 1) & 3;
          uint32_t A0[MT], A1[MT];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t lo = __shfl_sync(~0u, pa[mt][r], Lb | ta), hi = __shfl_sync(~0u, pa[mt][r + 1], Lb | ta);
            A0[mt] = mrb ? hi : lo;
            lo = __shfl_sync(~0u, pa[mt][r], Lb | tb); hi = __shfl_sync(~0u, pa[mt][r + 1], Lb | tb);
            A1[mt] = mrb ? hi : lo;
            const float2 x = __half22float2(asH2(A0[mt])), y = __half22float2(asH2(A1[mt]));
            s[mt] += (x.x + x.y) + (y.x + y.y);
          }
          // one V fragment feeds every mt: the columns a lane reads depend on the lane, not on the tile of queries
#pragma unroll
          for (int e = 0; e < D / 16; ++e) {
            const uint2 bb = *reinterpret_cast<const uint2*>(V + vtOff(16 * e + dcol, 16 * t + 4 * kb));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) mmaM8N8K4(o8[mt][e], A0[mt], A1[mt], bb.x, bb.y);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) sOwn[mt] += s[mt];
      } else {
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
    if constexpr (M8) {
      // Volta's eight 16x16 grids back onto the m16n8k8 accumulators this epilogue is written on - the D/8
      // 8-wide column blocks, once a launch rather than a tile (m8Retile is the map the QK phase verified) -
      // and the row sums back onto lsum0 / lsum2 (row g's on lane g * 4, row g + 8's on the lane whose A row
      // is g + 8)
      lsum0[mt] = __shfl_sync(~0u, sOwn[mt], 16 * ((g >> 2) & 1) + (g & 3));
      lsum2[mt] = __shfl_sync(~0u, sOwn[mt], 16 * ((g >> 2) & 1) + 4 + (g & 3));
#pragma unroll
      for (int e = 0; e < D / 16; ++e)
#pragma unroll
        for (int cb = 0; cb < 2; ++cb) m8Retile(o8[mt][e], cb, o[mt][2 * e + cb]);
    }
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
#else
;
#endif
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
    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw)
#if LF_OWN_AF3(0, 12)
{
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
#else
;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(32) fg2r64Sm80PlusProbeK() LF_PROBE
#else
__global__ void fg2r64Sm80PlusProbeK() LF_PROBE
#endif
template <class OT>
inline bool fg2r64Ready(int bytes) {
  static LF_TLS int state = 0;  // 0 unprobed, 1 ready, -1 unavailable
  if (state != 0) return state > 0;
  if (capturingNow() || !fitsSmem(bytes)) return false;
  cudaFuncAttributes pa{}, ka{};
  if (cudaFuncGetAttributes(&pa, (const void*)fg2r64Sm80PlusProbeK) != cudaSuccess ||
      cudaFuncGetAttributes(&ka, (const void*)flashGrid2R64K<OT>) != cudaSuccess) {
    (void)cudaGetLastError();
    state = -1;
    return false;
  }
  if (pa.maxThreadsPerBlock != 32 ||
      pa.ptxVersion < 80 || pa.binaryVersion < 80 ||
      ka.ptxVersion < 80 || ka.binaryVersion < 80) {
    state = -1;
    return false;
  }
  // Raised, never lowered, under a per-instantiation lock (matching smemAttrNamed).
  static std::mutex mu;
  std::lock_guard<std::mutex> hold(mu);
  if (cudaFuncGetAttributes(&ka, (const void*)flashGrid2R64K<OT>) != cudaSuccess) {
    (void)cudaGetLastError();
    state = -1;
    return false;
  }
  if (ka.maxDynamicSharedSizeBytes < bytes) {
    if (cudaFuncSetAttribute(flashGrid2R64K<OT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      state = -1;
      return false;
    }
  }
  state = 1;
  return true;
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
  if (!fg2r64Ready<OT>(BYTES)) return false;
  const int runHeads =
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
      deadqk::activeHeads(heads);
#else
      heads;
#endif
  const int swRun = n >= 3500 ? 4 : (runHeads < heads && FA2_SW_SMALL < 0 ? 0 : FA2_SW_SMALL);
  const size_t per = 65535 / runHeads * 2;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((n + 63) / 64, (unsigned)((r + 1) / 2 * runHeads));
    if constexpr (std::is_same_v<OT, half>) {
      flashGrid2R64K<half><<<grid, 128, BYTES, STREAM>>>(
        qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, swRun);
    } else {
      flashGrid2R64K<__nv_bfloat16><<<grid, 128, BYTES, STREAM>>>(
        qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, swRun);
    }
  }
  return true;
}
#endif
// Opt-in 40 KB (2 KV + 1 B) 4-CTA/SM Ampere (sm_80 only) 64-key grid attention for D=32, 0-ULP vs flashGrid2R64K:
// - Strict compile guard: LF_FG2R64_40K_SM80 (default 2, see the mode list below), __CUDA_ARCH__ == 800 device body, 0 B static SMEM.
// - Runtime gate: bf16Kernels() && ccOf() == 80 && bias != nullptr && n >= LF_FG2R64_40K_SM80_MIN_N (768) && fitsSmem(40960) (all heads > 0,
//   disjoint from D=64 paths and non-sm_80 architectures; sm_86/sm_87 stay on existing paths because 100 KB SMEM
//   cannot seat 4 CTAs/SM at 40,960 B).
// - SMEM layout (exact 40,960 B, 4 * (40,960 + 1,024) = 167,936 B == 164 KB on sm_80):
//     2 * KV_STAGE (32,768 B) + 1 * B_BYTES (8,192 B) = 40,960 B.
//   The single B buffer is read into registers sh[MT][8][2] before a mid-tile __syncthreads() that releases B for
//   next-tile cp.async prefetch while QK^T and PV run from sh and KV[st].
// - Register budget: <= 128 regs (4 CTAs/SM = 16 warps/SM) by recomputing hm0/hm1 from mxh[mt] inside the t loop;
//   0 in-loop spills (1 prologue-to-epilogue 4 B scalar spill -> 8 B local stack frame reported by ptxas).
// - cp.async hygiene: every !ok cp.async passes a valid 16 B-aligned in-bounds fallback (base or biasHead).
// 0 off, 1 all eligible heads, 2 only the stock 64-key path at n >= 768.
#ifndef LF_FG2R64_40K_SM80
#define LF_FG2R64_40K_SM80 2
#endif
#if LF_FG2R64_40K_SM80 < 0 || LF_FG2R64_40K_SM80 > 2
#error "LF_FG2R64_40K_SM80 must be 0, 1 or 2"
#endif
#ifndef LF_FG2R64_40K_SM80_MIN_N
#define LF_FG2R64_40K_SM80_MIN_N 768
#endif
// Thin last key tile (n % 64 != 0) in flashGrid2R64K_40k: 1 runs the variant of the kernel whose last tile computes only the 16-key groups that hold
// a key (0: the one that computes all four, as before).
#ifndef LF_FG2R64_TAIL
#define LF_FG2R64_TAIL 1
#endif
#if LF_FG2R64_TAIL < 0 || LF_FG2R64_TAIL > 1
#error "LF_FG2R64_TAIL must be 0 or 1"
#endif
#if LF_FG2R64_40K_SM80
__device__ __forceinline__ void fg2r64_40kCp16u(uint32_t d, const void* s, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
#else
  (void)d; (void)s; (void)ok;
#endif
}
template <class OT = __nv_bfloat16, int NGL = 4>      // NGL: the 16-key groups of the last key tile that hold a key (4: a full tile, or the original)
__global__ void __launch_bounds__(128, 4)
flashGrid2R64K_40k(const half* __restrict__ qkvg, const half* __restrict__ bias,
    int biasStride, OT* __restrict__ out, int n, int heads, float scale, const float* qBias, size_t rowsTotal,
    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw)
#if LF_OWN_AF3(0, 12)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
  constexpr int D = 32, WARPS = 2, RR = 2, MT = 2, BK = 64, BQ = 64, LDK = 32, LDB = 64, NTR = 64;
  constexpr size_t KV_STAGE = (size_t)RR * 2 * BK * LDK * 2;
  constexpr size_t B_BYTES  = (size_t)BQ * LDB * 2;
  constexpr size_t STAGE    = KV_STAGE;
  static_assert(2 * KV_STAGE + B_BYTES == 40960, "2KV+1B SMEM is exact 40 KB");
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
  const uint32_t bSm0 = smBase + (uint32_t)(2 * KV_STAGE) + (uint32_t)((bQi0 * 64 + (((bCol0 >> 3) ^ (bQi0 & 7)) << 3)) * 2);
  const half* kvPtr0 = base + (size_t)kvRow0 * posStride + Wd + kvCol0;
  const half* bPtr0 = biasHead + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + bCol0;
  const size_t kvStep = (size_t)BK * posStride, kvStepK = (size_t)16 * posStride, bStepK = (size_t)16 * biasStride;

  auto issueKVFast = [&](int st) {
    const uint32_t stOff = st ? (uint32_t)KV_STAGE : 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const half* src = kvPtr0 + (size_t)k * kvStepK;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * 16 * 32 * 2);
      fg2r64_40kCp16u(dst, src, true);
      fg2r64_40kCp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, true);
    }
    kvPtr0 += kvStep;
  };
  auto issueKVLast = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)KV_STAGE : 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = j0 + kvRow0 + k * 16 < n;
      const half* src = ok ? (kvPtr0 + (size_t)k * kvStepK) : base;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * 16 * 32 * 2);
      fg2r64_40kCp16u(dst, src, ok);
      fg2r64_40kCp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, ok);
    }
  };
  auto issueBFast = [&]() {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = (q0 + bQi0 + k * 16) < n;
      fg2r64_40kCp16u(bSm0 + (uint32_t)(k * 16 * 64 * 2), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    bPtr0 += BK;
  };
  auto issueBLast = [&](int j0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = ((q0 + bQi0 + k * 16) < n) && (j0 + bCol0 < n);
      fg2r64_40kCp16u(bSm0 + (uint32_t)(k * 16 * 64 * 2), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = smBase + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * 16, i = q0 + qr;
      const bool ok = i < n;
      fg2r64_40kCp16u(gBase + (uint32_t)((qr * D + kvCol0) * 2), ok ? (base + (size_t)i * posStride + 3 * Wd + kvCol0) : base, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) { issueKVFast(0); issueBFast(); } else { issueKVLast(0, 0); issueBLast(0); }
  cpCommit();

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
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFBFFFBFFu);
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);

  // ngc: how many of the tile's four 16-key groups this copy computes. The loop's copy takes all four (the original code); the last
  // tile's takes NGL, the groups that hold a key (a group of all-masked keys scores -inf, weighs 0 and adds 0)
  auto computeTile = [&](auto ngc, int st, bool isFirst, bool isLast, int j0, bool prefetchNext, bool nextFast) {
    constexpr int NG = decltype(ngc)::value, NT = 2 * NG;
    const half *K = (const half*)(smem + st * STAGE) + rg * 2 * BK * LDK;
    const half *V = K + BK * LDK;
    const half *B = (const half*)(smem + 2 * KV_STAGE);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, B + brow * 64 + (((nt + (lane >> 4)) ^ (brow & 7)) << 3));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    __syncthreads();
    if (prefetchNext) {
      if (nextFast) issueBFast();
      else issueBLast(j0 + BK);
      cpCommit();
    }
    if (!warpLive) return;
    uint32_t kb[2][4];
    ldsm4(kb[0], K + fa2Kv<D>(lane & 7, (lane >> 3) * 8));
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
          else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < NT) ldsm4(kb[cur ^ 1], K + fa2Kv<D>((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8));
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
      for (int nt = 1; nt < NT; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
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
      }
    }

    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < NG; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t nmu = asU32(mxh[mt]);
        const __half2 hm0 = asH2(__byte_perm(nmu, nmu, 0x1010u));
        const __half2 hm1 = asH2(__byte_perm(nmu, nmu, 0x3232u));
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     hm0), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     hm1), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), hm0), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), hm1), h8)));
        mma16816h(lshTile[mt], pa[mt], ONES_H2, ONES_H2);
        mma16816h(o[mt][0], pa[mt], vb[0][0], vb[0][1]);
        mma16816h(o[mt][1], pa[mt], vb[0][2], vb[0][3]);
      }
      ldsm4t(vb[0], V + fa2Kv<D>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (2 + (lane >> 4)) * 8));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(o[mt][2], pa[mt], vb[0][0], vb[0][1]);
        mma16816h(o[mt][3], pa[mt], vb[0][2], vb[0][3]);
      }
      if (t + 1 < NG) ldsm4t(vb[0], V + fa2Kv<D>((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      lsum0[mt] += __low2float(asH2(lshTile[mt][0]));
      lsum2[mt] += __low2float(asH2(lshTile[mt][1]));
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    const bool nextFast = (tile + 2 < tiles || (tiles * BK == n));
    cpWait<0>(); __syncthreads();
    if (nextFast) issueKVFast(st ^ 1);
    else issueKVLast((tile + 1) * BK, st ^ 1);
    cpCommit();
    computeTile(std::integral_constant<int, 4>{}, st, tile == 0, false, tile * BK, true, nextFast);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>(); __syncthreads();
    issueGate(st ^ 1);
    computeTile(std::integral_constant<int, NGL>{}, st, last == 0, (tiles * BK > n), last * BK, false, false);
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
#else
;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
__global__ void __launch_bounds__(32) fg2r64_40kSm80ProbeK() LF_PROBE
#else
__global__ void fg2r64_40kSm80ProbeK() LF_PROBE
#endif
template <class OT, int NGL = 4>
inline bool fg2r64_40kReady(int bytes) {
  static LF_TLS int state = 0;  // 0 unprobed, 1 ready, -1 unavailable
  if (state != 0) return state > 0;
  if (capturingNow() || !fitsSmem(bytes)) return false;
  cudaFuncAttributes pa{}, ka{};
  if (cudaFuncGetAttributes(&pa, (const void*)fg2r64_40kSm80ProbeK) != cudaSuccess ||
      cudaFuncGetAttributes(&ka, (const void*)flashGrid2R64K_40k<OT, NGL>) != cudaSuccess) {
    (void)cudaGetLastError();
    state = -1;
    return false;
  }
  if (pa.maxThreadsPerBlock != 32 ||
      pa.ptxVersion != 80 || pa.binaryVersion != 80 ||
      ka.ptxVersion != 80 || ka.binaryVersion != 80) {
    state = -1;
    return false;
  }
  // Raised, never lowered, under a per-instantiation lock (matching smemAttrNamed).
  static std::mutex mu;
  std::lock_guard<std::mutex> hold(mu);
  if (cudaFuncGetAttributes(&ka, (const void*)flashGrid2R64K_40k<OT, NGL>) != cudaSuccess) {
    (void)cudaGetLastError();
    state = -1;
    return false;
  }
  if (ka.maxDynamicSharedSizeBytes < bytes) {
    if (cudaFuncSetAttribute(flashGrid2R64K_40k<OT, NGL>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      state = -1;
      return false;
    }
  }
  state = 1;
  return true;
}
template <class OT>
inline bool flashGrid2R64_40kRun(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows,
                                 float scale, const float* qBias, size_t rowStride = 0, size_t posStride = 0,
                                 size_t outRowStride = 0, size_t outPosStride = 0) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  const int cc = ccOf();
  if (!bf16Kernels() || cc != 80 || !bias || n < LF_FG2R64_40K_SM80_MIN_N || stride < n || heads <= 0 || heads > 65535 || rows == 0 || (stride % 8) != 0) return false;
  const size_t W = (size_t)heads * 32;
  if (!posStride) { rowStride = (size_t)n * 4 * W; posStride = 4 * W; outRowStride = (size_t)n * W; outPosStride = W; }
  if ((rowStride % 8) != 0 || (posStride % 8) != 0 || (outRowStride % 8) != 0 || (outPosStride % 8) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  constexpr int BYTES = 40960;
  const int runHeads =
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
      deadqk::activeHeads(heads);
#else
      heads;
#endif
  const int swRun = n >= 3500 ? 4 : (runHeads < heads && FA2_SW_SMALL < 0 ? 0 : FA2_SW_SMALL);
  const size_t per = (size_t)(65535 / runHeads) * 2;
  auto go = [&](auto ngc) -> bool {
    constexpr int NG = decltype(ngc)::value;
    if (!fg2r64_40kReady<OT, NG>(BYTES)) return false;
    for (size_t at = 0; at < rows; at += per) {
      const size_t r = std::min(per, rows - at);
      dim3 grid((unsigned)((n + 63) / 64), (unsigned)((r + 1) / 2 * runHeads));
      flashGrid2R64K_40k<OT, NG><<<grid, 128, BYTES, STREAM>>>(
        qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, swRun);
    }
    return true;
  };
#if LF_FG2R64_TAIL
  // For a last tile with 1..64 keys, select 1..4 groups of 16. A new
  // specialization can decline during graph capture. Give the original
  // four-group kernel its usual chance before changing the attention path.
  const int ng = ((n - 1) % 64) / 16 + 1;
  if (ng == 1 && go(std::integral_constant<int, 1>{})) return true;
  if (ng == 2 && go(std::integral_constant<int, 2>{})) return true;
  if (ng == 3 && go(std::integral_constant<int, 3>{})) return true;
#endif
  return go(std::integral_constant<int, 4>{});
}
#endif
#include "flash80_v2.cuh"
#include "flash80_64k.cuh"
#include "certflash80_grid.cuh"
// #2336. Only mode 2 can extend the existing 64-key dispatch by model.
// 1 OpenBind-0, 2 Boltz-2, 4 RosettaFold3. A100 dense 16-bit, --approx=2.
// This changes the 48-key reduction order. Score each bit separately.
// R29, R30, R33. Limit the default to full 108-SM cards. An explicit mask keeps
// the original sm_80 comparison path, even if it equals the default.
#ifndef LF_FG2R64_40K_DENSE16
#define LF_FG2R64_40K_DENSE16 7
inline constexpr bool fg2r64Dense16Auto = true;
#else
inline constexpr bool fg2r64Dense16Auto = false;
#endif
#if LF_FG2R64_40K_DENSE16 < 0 || LF_FG2R64_40K_DENSE16 > 7
#error "LF_FG2R64_40K_DENSE16 must be a mask from 0 to 7"
#endif
// Independent control for explicit --fp8 on a full A100. Same model bits
// as DENSE16. Changes reduction order, so score this mode separately.
// On for OpenBind-0: R43, six seeds, folded by FALSIFY.
#ifndef LF_FG2R64_40K_DENSE8
#define LF_FG2R64_40K_DENSE8 1
#endif
#if LF_FG2R64_40K_DENSE8 < 0 || LF_FG2R64_40K_DENSE8 > 7
#error "LF_FG2R64_40K_DENSE8 must be a mask from 0 to 7"
#endif
#if (LF_FG2R64_40K_DENSE16 || LF_FG2R64_40K_DENSE8) && LF_FLASH64_SM80 && LF_FG2R64_40K_SM80 == 2 && !LF_FLASH80_64K
inline LF_TLS bool fg2r64DenseJob = false;
#endif
#include "crossqk_sm80.cuh"
template <int D, int WARPS, int BK, int MT = 2, int RR = 1, bool NB = false, bool ONE = false, class OT = half, bool SPEC = false, bool A16 = (bool)LF_ACC16>
void flashGrid2RRun(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale,
                    const float* qBias, size_t rowStride = 0, size_t posStride = 0, size_t outRowStride = 0,
                    size_t outPosStride = 0) {
#if LF_TRIATTN_CROSSQK_SM80
  if constexpr (D == 32 && WARPS == 2 && BK >= 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
                (std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>)) {
    if (crossqk_sm80::run32<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride))
      return;
  }
#endif
#if LF_CERTFLASH80_GRID
  if constexpr (D == 32 && WARPS == 2 && BK >= 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
                (std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>)) {
    if (certflash80_grid::run32<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride))
      return;
  }
#endif
#if LF_FG2R64_40K_SM80 == 1 && !LF_FLASH80_64K
  if constexpr (D == 32 && WARPS == 2 && BK >= 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
                (std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>)) {
    if (flashGrid2R64_40kRun<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride))
      return;
  }
#endif
#if LF_FLASH80_V2
  if constexpr (D == 32 && WARPS == 2 && BK >= 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
                (std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>)) {
    if (flash80v2::run32<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride))
      return;
  }
#endif
#if LF_FLASH80_64K
  if constexpr (D == 32 && WARPS == 2 && BK >= 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
                (std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>)) {
    if (flash80_64k::run32<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride))
      return;
  }
#endif
#if LF_FLASH64_SM80
  if constexpr (D == 32 && WARPS == 2 && BK >= 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
                (std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>)) {
#if LF_FG2R64_40K_SM80 == 2 && !LF_FLASH80_64K
#if LF_FG2R64_40K_DENSE16 || LF_FG2R64_40K_DENSE8
    // The short-grid kernel got first refusal. Leave BF16, 32-key tiles
    // and the existing >4-head path alone, including their fallbacks.
    if constexpr (BK == 48 && std::is_same_v<OT, half>) {
      if (fg2r64DenseJob && n >= 768 && heads <= 4 &&
          flashGrid2R64_40kRun<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride))
        return;
    }
#endif
    // At these lengths flashGrid2R64Run declines four heads and smaller.
    // Keep its 48 KiB requirement too. The 40 KiB runner checks the other
    // conditions and accepts only SM80, with the same 64-key reduction.
    if (heads > 4 && n >= 768 && ccOf() == 80 && fitsSmem(49152) &&
        flashGrid2R64_40kRun<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride))
      return;
#endif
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
  const int runHeads =
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
      deadqk::activeHeads(heads);
#else
      heads;
#endif
#if LF_GRID48_FIXED80 && defined(LF_AF3_MAIN_TU)
  if constexpr (D == 32 && WARPS == 2 && BK == 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 && std::is_same_v<OT, half>) {
    if (runHeads == heads && n >= 768 && n < 3500 && heads == 4 && !qBias && bias && stride >= n && stride % 8 == 0 &&
        posStride == 512 && rowStride == (size_t)n * 512 && outPosStride == 128 && outRowStride == (size_t)n * 128 &&
        rows && rows <= 32766 && ccOf() == 80 && !(((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15)) {
      dim3 grid((n + 63) / 64, (unsigned)((rows + 1) / 2 * 4));
      // A contiguous, four-head half grid fixes all four strides and the
      // position of the head. Leave the generic tile order and copies intact.
      flashGrid2R<32, 2, 48, 2, 2, false, false, half, true, true,
#if LF_GATE_OUT_SM12
                  false,
#endif
                  true><<<grid, 128, bytes, STREAM>>>(qkvg, bias, stride, out, n, heads, scale, qBias, rows,
                                                       rowStride, posStride, outRowStride, outPosStride, 0);
      return;
    }
  }
#endif
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((flashGrid2R<D, WARPS, BK, MT, RR, NB, ONE, OT, SPEC, A16>), bytes); attr = true; }
  int swRun = n >= 3500 ? 4 : (runHeads < heads && FA2_SW_SMALL < 0 ? 0 : FA2_SW_SMALL);
#if LF_GRID_HEADS_ADA == 2
  if constexpr (D == 32 && WARPS == 2 && BK == 48 && MT == 2 && RR == 2 && !NB && !ONE && SPEC && A16 &&
                std::is_same_v<OT, __nv_bfloat16>) {
    if (runHeads == heads && n >= 256 && n < 512) swRun = fg2rl2::adaHeadOrder(swRun, heads, posStride);
  }
#endif
  const size_t per = 65535 / runHeads * RR;     // (rows a launch: grid.y stops at 65,535, which a deep AF2 alignment reaches)
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((n + BQ - 1) / BQ, (unsigned)((r + RR - 1) / RR * runHeads));
    flashGrid2R<D, WARPS, BK, MT, RR, NB, ONE, OT, SPEC, A16><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(
      qkvg + at * rowStride, bias, stride, out + at * outRowStride, n, heads, scale, qBias, r,
      rowStride, posStride, outRowStride, outPosStride, swRun);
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
inline bool flash2RA16() {
  static const bool on = [] {
    int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    if (!LF_FA2_A16) return false;
    if ((size_t)perSm >= FA2_A16_MIN_PER_SM) return true;
    if constexpr (LF_FA2_A16_SM89 != 0) {
      const int cc = ccOf();
      if (cc == 89) {
        // Require native sm_89 compilation target (ptxVersion == 89), not compute_80 JIT PTX without fitBlocks.
        cudaFuncAttributes attr;
        CK(cudaFuncGetAttributes(&attr, flashGrid2R<32, 2, 48, 2, 2, false, false, half, true, true>));
        return attr.binaryVersion == 89 && attr.ptxVersion >= 89;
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
LF_ONCE_T bool flash2R1Strided(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale,
                     const float* qBias, size_t rowStride = 0, size_t posStride = 0, size_t outRowStride = 0,
                     size_t outPosStride = 0)
#if LF_BODY_T
{
  constexpr int BK = NB ? 48 : 32;
  if (!fitsSmem(fa2Stage<32, 2, BK, 2, 2>())) return false;
  flashGrid2RRun<32, 2, BK, 2, 2, NB, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rowStride, posStride, outRowStride, outPosStride);
  return true;
}
#else
;
#endif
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
// loaded (scale, log2(e) and a query bias folded in first; on sm_89 and small sm_120 cards by the projection: GridQ8), K and V by the projection (gridInK's kv8) into K8 and V8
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
#ifndef LF_SM12_MX8_UNIT_MMA
#define LF_SM12_MX8_UNIT_MMA 0
#endif
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if LF_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  asm volatile("{\n .reg .b32 s;\n mov.b32 s, 0x7F7F;\n "
               "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, s, {0,0}, s, {0,0};\n}"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#ifndef LF_FLASH8_NOSPILL
#define LF_FLASH8_NOSPILL 1
#endif
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d1, d3;
#if LF_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  asm volatile("{\n .reg .b32 s;\n mov.b32 s, 0x7F7F;\n "
               "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000}, s, {0,0}, s, {0,0};\n}"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {    // two f16 -> two e4m3 in the low 16 bits (lo, hi)
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
#endif
// Vt8 [row][W][NK] from V8 [row][pos][W] (both e4m3): a block a 64-key group of one row, the group staged transposed
// (rows of 65 bytes: a lane's sixteen dims land in eight banks) in that permuted order (above), padding zero
__global__ void __launch_bounds__(256) fp8VtK(const uint8_t* __restrict__ V8, uint8_t* __restrict__ Vt8, int n, int NK, int W)
#if LF_OWN(0)
{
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
#else
;
#endif
// K8 and V8 (e4m3, [pair][W]) out of a projection's f16 q, k, v, gate ([pair][4W]): the wide pair's, whose projection is cuBLAS's
__global__ void packKv8K(const half* __restrict__ qkvg, uint8_t* __restrict__ K8, uint8_t* __restrict__ V8, size_t pairs, int W)
#if LF_OWN(0)
{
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
#else
;
#endif
// On small Ada GPUs the non-SPEC 4x1 path also runs in --approx. Four prepacked heads fit
// 32-bit offsets below 1024 tokens. Make the head the low two bits of blockIdx.y so this
// form has no runtime division, and reuse the sm_120 copy schedule and final tile.
#ifndef LF_F8_SMALL_SM89
#define LF_F8_SMALL_SM89 1
#endif
// flash8's one barrier per tile and staged 16-byte epilogue are standard on sm_120.
// Keep the L40S on its original epilogue (the staged one slowed the trunk by 0.5-1%).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_GRID_Q8_SM121 && __CUDA_ARCH__ == 1210))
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_GRID_Q8_SM121 && __CUDA_ARCH__ == 1210)) && LF_F8_LAST
#define F8_LAST 1
#else
#define F8_LAST 0
#endif
#if LF_F8_SMALL_SM89 && LF_FP8_DEVICE && LF_GRID_Q8_DEVICE && __CUDA_ARCH__ == 890
#define F8_SMALL_DEVICE 1
#else
#define F8_SMALL_DEVICE 0
#endif
#if F8_LAST || F8_SMALL_DEVICE
#define F8_ISLAST last
#define F8_PAD(key) (TAIL && last && (key) >= live)
#else
#define F8_ISLAST (tile == tiles - 1)
#define F8_PAD(key) false
#endif
// LF_F8_HEADC (sm_120, the form without SPEC): the head the fast index of the blocks, at compile time. The order itself is worth
// nothing here (as a run-time choice: -0.1 to -0.6%); with it the compiler schedules the tile loop in 325 instructions
// instead of 340 (the QMMAs' NOPs filled), which is the gain. The same bytes. -DLF_F8_HEADC=0: as before
#ifndef LF_F8_HEADC
#define LF_F8_HEADC 1
#endif
// Extend LF_F8_HEADC to sm_121 for both Q formats when !SPEC and sw <= 0 (the swizzle takes priority).
#ifndef LF_F8_HEADC_SM121
#define LF_F8_HEADC_SM121 0
#endif
#if LF_F8_HEADC_SM121 != 0 && LF_F8_HEADC_SM121 != 1
#error "LF_F8_HEADC_SM121 must be 0 or 1"
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_F8_HEADC_SM121 && __CUDA_ARCH__ == 1210)) && LF_F8_HEADC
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_GRID_Q8_SM121 && __CUDA_ARCH__ == 1210)) && LF_F8_HOIST && F8_LAST && F8_STAGED && LF_FLASH8_NOSPILL
#define F8_HOIST 1
#else
#define F8_HOIST 0
#endif
// LF_GRID_LINES (sm_120 under 114 SMs, the default mode's 128-channel pair, from 96 tokens): gridInPK writes the queries, keys and
// values in the order flash8 reads them, so a tile is whole runs of memory: q [row][position][128], no longer at the head of 1,024
// bytes a position; k [row][head][key][32], no longer 32 bytes of every 128; v [row][head][64 keys][dim][64]. The same bytes out.
// With flash8Tail96, in the pair block (70 SMs at 145 W): this kernel 200 -9.7%, 400 -9.7%, 1,000 -7.3%, 1,400 -6.3%, gridInPK -2.2
// to -4.2%, the block -2.0 to -3.8%. -DLF_GRID_LINES=0: as before
#ifndef LF_GRID_LINES
#define LF_GRID_LINES 1
#endif
// (go12's ungated form alone has it, on flash8 as these make it. LF_FLASH8_NOSPILL has its default in the device pass alone)
#if !LF_GATE_OUT_SM12 || !LF_F8_HOIST || !LF_F8_LAST || (defined(LF_FLASH8_NOSPILL) && !LF_FLASH8_NOSPILL)
#undef LF_GRID_LINES
#define LF_GRID_LINES 0
#endif
#if LF_GRID_LINES && LF_FP8_DEVICE && LF_GRID_Q8_DEVICE && (__CUDA_ARCH__ == 1200 || (LF_GRID_Q8_SM121 && __CUDA_ARCH__ == 1210)) && F8_HOIST
#define F8_LINES_DEVICE 1
#else
#define F8_LINES_DEVICE 0
#endif
// one block: at(rg, h, qt, rl) gives its head, query tile (of 64) and the grid row of its row group rg
template <int WARPS, int BK, int MT, int RR, bool SPEC, bool NOGATE, bool LINES, bool SMALL = false, class At>
__device__ __forceinline__ void flash8Unit(const At& at, const half* __restrict__ qkvg, const uint8_t* __restrict__ K8,
    const uint8_t* __restrict__ Vt8, const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK,
    int heads, size_t rows, float scale, const float* __restrict__ qBias, bool q8
#if LF_GRID_QG_PACK
    , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
    , const float* __restrict__ vCorr = nullptr
#endif
    ) {
#if LF_FP8_DEVICE
  static_assert(!SMALL || (WARPS == 4 && BK == 64 && MT == 1 && RR == 3 && !SPEC && !NOGATE && !LINES));
  constexpr bool STAGED = F8_STAGED || SMALL;
#if F8_LAST || F8_SMALL_DEVICE
  constexpr bool TAIL = F8_LAST || SMALL;
#endif
  using Offset = std::conditional_t<SMALL, unsigned, size_t>;
  constexpr int D = 32, BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32, LDB = BK + 8;
  constexpr int KROW = D, VROW = BK;                                  // bytes: a key's row, a dim's row of the tile
  constexpr int KT = BK * KROW, VT = D * VROW;                        // a tile's K and V bytes, per grid row
  constexpr size_t STAGE = (size_t)RR * (KT + VT) + (size_t)BQ * LDB * 2;
  extern __shared__ __align__(16) unsigned char smem[];
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  const int warp = tr >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  int h; unsigned qt; Offset rl; at(rg, h, qt, rl);
  const bool live = rl < rows; if (!live) rl = rows - 1;
  const int W = heads * D;
  const int q0 = (int)qt * (WARPS == 6 ? 64 : BQ);
  auto Kst = [&](int s) { return smem + s * STAGE + (size_t)rg * (KT + VT); };
  auto Vst = [&](int s) { return Kst(s) + KT; };
  auto Bst = [&](int s) { return (half*)(smem + s * STAGE + (size_t)RR * (KT + VT)); };
  // K rows 32 bytes: chunk c (0/1) of row r at c ^ ((r >> 2) & 1); V rows BK bytes: chunk c at c ^ ((r >> 1) & (BK/16 - 1))
  auto kOff = [](int r, int c) { return r * KROW + ((c ^ ((r >> 2) & 1)) << 4); };
  auto vOff = [](int r, int c) { return r * VROW + ((c ^ ((r >> 1) & (BK / 16 - 1))) << 4); };
  const int kStep = LINES ? D : W, vStep = LINES ? D : 1;               // (from a key to the next: K's bytes, V's)
  const uint8_t* kRow = LINES ? K8 + ((rl * heads + h) * (size_t)D) * NK : K8 + (rl * n) * (Offset)W + h * D;   // + key * kStep
  const uint8_t* vRow = Vt8 + ((rl * heads + h) * (Offset)D) * NK;      // + dim * NK + key; LINES: + key tile * 64 D + dim * 64
#if !LF_FLASH8_NOSPILL
#if LF_GRID_QG_PACK
  const int qStrideInit = (q8 && qgPack) ? (3 * W / 2) : (4 * W);
  const half* base = qkvg + (rl * n) * (Offset)qStrideInit + h * D;
#else
  const half* base = qkvg + (rl * n) * (Offset)(4 * W) + h * D;         // + pos * 4W: q, then (+3W) the gate
#endif
  const half* biasHead = bias + (size_t)h * n * biasStride;
#endif
#if F8_HOIST || F8_SMALL_DEVICE
  constexpr bool HOIST = SMALL || (F8_HOIST && (WARPS == 4 || WARPS == 6) && BK == 64 && MT == 1);
  const int hT = WARPS == 4 ? tr : tr & (BK * 2 - 1);                       // (of six warps two copy bias alone)
  const int hKr = hT >> 1, hKc = hT & 1, hVr = hT / (BK / 16), hVc = hT % (BK / 16);
  const int hQi = (int)threadIdx.x / (BK / 8), hBc = ((int)threadIdx.x % (BK / 8)) * 8;
  const uint32_t hKd = (uint32_t)((size_t)rg * (KT + VT) + kOff(hKr, hKc)), hVd = (uint32_t)((size_t)rg * (KT + VT) + KT + vOff(hVr, hVc));
  const uint32_t hBd = (uint32_t)((size_t)RR * (KT + VT) + (size_t)(hQi * LDB + hBc) * 2);
  const uint8_t* const hKp = kRow + (size_t)hKr * kStep + hKc * 16;   // + j0 * kStep
  const uint8_t* const hVp = vRow + (Offset)hVr * (LINES ? BK : NK) + hVc * 16;      // + j0 * vStep
  const bool hB0 = q0 + hQi < n, hB1 = (int)threadIdx.x + NT < BQ * (BK / 8) && q0 + hQi + NT / (BK / 8) < n;
  const half* const hBp = bias + ((Offset)h * n + q0 + hQi) * biasStride + hBc;   // + j0 (+ NT / 8 rows for the second)
#else
  constexpr bool HOIST = false;
#endif
  auto issue = [&](int j0, int st) {
#if F8_HOIST || F8_SMALL_DEVICE
    if constexpr (HOIST) {
      static_assert(BK * 2 <= NTR && D * (BK / 16) == BK * 2 && BQ * (BK / 8) >= NT && BQ * (BK / 8) <= 2 * NT, "one K and one V chunk a thread, one or two of bias");
      uint8_t* S = smem + st * STAGE;
      const bool kOk = j0 + hKr < n, bOk = j0 + hBc < n;
      if (WARPS == 4 || tr < BK * 2) {
        cpAsync16(S + hKd, kOk ? hKp + (Offset)j0 * kStep : kRow + hKc * 16, kOk);
        cpAsync16(S + hVd, hVp + (Offset)j0 * vStep, true);
      }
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
    if constexpr (LINES) return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg) + (rl * n + i) * (size_t)W + h * D + e);
#if LF_GRID_QG_PACK
    if (q8) return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (rl * n + i) * (Offset)(qgPack ? (3 * W / 2) : (4 * W))) + h * D + e);
#else
    if (q8) return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (rl * n + i) * (Offset)(4 * W)) + h * D + e);
#endif
#endif
#if LF_FLASH8_NOSPILL
    const half* qBase = qkvg + (rl * n) * (Offset)(4 * W) + h * D;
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
#if F8_LAST || F8_SMALL_DEVICE
  auto body = [&](const int tile, const bool last) {
    const int live = n - tile * BK;                                    // (the last tile's real keys)
#else
  for (int tile = 0; tile < tiles; ++tile) {
#endif
    int st = tile & 1;
    if constexpr (STAGED) {
      // (one barrier a tile: past it every warp is done with the tile before, so its stage can take the next one)
      cpWait<0>();
      __syncthreads();
      if constexpr (!(HOIST && SPEC)) { if (HOIST ? !F8_ISLAST : tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1); }
    } else {
      if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); cpWait<1>(); } else cpWait<0>();
      __syncthreads();
    }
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
      if (F8_PAD(nt * 8)) continue;                            // (padding: K is zero and the score -inf already)
      ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); if (!F8_PAD((nt + 1) * 8)) mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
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
    if constexpr (!STAGED) __syncthreads();
#if F8_LAST || F8_SMALL_DEVICE
  };
  if constexpr (TAIL) {
    for (int tile = 0; tile < tiles - 1; ++tile) body(tile, false);
    body(tiles - 1, true);
  } else {
    for (int tile = 0; tile < tiles; ++tile) body(tile, tile == tiles - 1);
  }
#else
  }
#endif
#if LF_GRID_QG_PACK
  const int qStrideE = (q8 && qgPack) ? (3 * W / 2) : (4 * W);
  const int gOffE = (q8 && qgPack) ? (W / 2) : (3 * W);
#else
  const int qStrideE = 4 * W, gOffE = 3 * W;
#endif
#if LF_FLASH8_NOSPILL
  const half* base = qkvg + (rl * n) * (Offset)qStrideE + h * D;
#endif
  if constexpr (STAGED) {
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
#if LF_VSMOOTH_SM89
        float4 v0 = v[0], v1 = v[1];
        if (vCorr) {
          const float4* vc = reinterpret_cast<const float4*>(vCorr + h * D + e);
          const float4 c0 = __ldg(vc), c1 = __ldg(vc + 1);
          v0.x += c0.x; v0.y += c0.y; v0.z += c0.z; v0.w += c0.w;
          v1.x += c1.x; v1.y += c1.y; v1.z += c1.z; v1.w += c1.w;
        }
#if LF_GATE_OUT_SM12
        if constexpr (NOGATE) {
          auto pk = [](float x, float y) -> uint32_t { half2 z = __floats2half2_rn(x, y); return *reinterpret_cast<uint32_t*>(&z); };
          *reinterpret_cast<uint4*>(out + (rl * n + i) * (Offset)W + h * D + e) =
            make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w), pk(v1.x, v1.y), pk(v1.z, v1.w));
          continue;
        }
#endif
        const uint4 gt = *reinterpret_cast<const uint4*>(base + (Offset)i * qStrideE + gOffE + e);
        auto gated = [](float x, float y, uint32_t f) -> uint32_t {
          float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
          half2 z = __floats2half2_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
          return *reinterpret_cast<uint32_t*>(&z);
        };
        *reinterpret_cast<uint4*>(out + (rl * n + i) * (Offset)W + h * D + e) =
          make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
#else
#if LF_GATE_OUT_SM12
        if constexpr (NOGATE) {
          const float4 v0 = v[0], v1 = v[1];
          auto pk = [](float x, float y) -> uint32_t { half2 z = __floats2half2_rn(x, y); return *reinterpret_cast<uint32_t*>(&z); };
          *reinterpret_cast<uint4*>(out + (rl * n + i) * (Offset)W + h * D + e) =
            make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w), pk(v1.x, v1.y), pk(v1.z, v1.w));
          continue;
        }
#endif
        const uint4 gt = *reinterpret_cast<const uint4*>(base + (Offset)i * qStrideE + gOffE + e);
        auto gated = [](float x, float y, uint32_t f) -> uint32_t {
          float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
          half2 z = __floats2half2_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
          return *reinterpret_cast<uint32_t*>(&z);
        };
        const float4 v0 = v[0], v1 = v[1];
        *reinterpret_cast<uint4*>(out + (rl * n + i) * (Offset)W + h * D + e) =
          make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
#endif
      }
      __syncwarp();
    }
  } else {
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
#if LF_VSMOOTH_SM89
        const float2 vc = vCorr ? __ldg(reinterpret_cast<const float2*>(vCorr + h * D + e)) : make_float2(0.f, 0.f);
        const float r00 = o[mt][et][0] / l0 + vc.x, r01 = o[mt][et][1] / l0 + vc.y;
        const float r10 = o[mt][et][2] / l1 + vc.x, r11 = o[mt][et][3] / l1 + vc.y;
#if LF_GATE_OUT_SM12
        if constexpr (NOGATE) {
          if (live && i0 < n)
            *reinterpret_cast<half2*>(out + (rl * n + i0) * (size_t)W + h * D + e) = __floats2half2_rn(r00, r01);
          if (live && i1 < n)
            *reinterpret_cast<half2*>(out + (rl * n + i1) * (size_t)W + h * D + e) = __floats2half2_rn(r10, r11);
          continue;
        }
#endif
        if (live && i0 < n) {
          float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i0 * qStrideE + gOffE + e));
          *reinterpret_cast<half2*>(out + (rl * n + i0) * (size_t)W + h * D + e) =
            __floats2half2_rn(r00 / (1.f + __expf(-a.x)), r01 / (1.f + __expf(-a.y)));
        }
        if (live && i1 < n) {
          float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i1 * qStrideE + gOffE + e));
          *reinterpret_cast<half2*>(out + (rl * n + i1) * (size_t)W + h * D + e) =
            __floats2half2_rn(r10 / (1.f + __expf(-a.x)), r11 / (1.f + __expf(-a.y)));
        }
#else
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
          float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i0 * qStrideE + gOffE + e));
          *reinterpret_cast<half2*>(out + (rl * n + i0) * (size_t)W + h * D + e) =
            __floats2half2_rn(o[mt][et][0] / l0 / (1.f + __expf(-a.x)), o[mt][et][1] / l0 / (1.f + __expf(-a.y)));
        }
        if (live && i1 < n) {
          float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i1 * qStrideE + gOffE + e));
          *reinterpret_cast<half2*>(out + (rl * n + i1) * (size_t)W + h * D + e) =
            __floats2half2_rn(o[mt][et][2] / l1 / (1.f + __expf(-a.x)), o[mt][et][3] / l1 / (1.f + __expf(-a.y)));
        }
#endif
      }
    }
  }
#endif
}
#undef F8_PAD
#if LF_F8_SMALL_SM89
// The small Ada form uses interleaved Q and gate values, independent of Blackwell's LINES layouts.
__global__ void __launch_bounds__(384, 2) flash8Small89(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8,
    const uint8_t* __restrict__ Vt8, const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK, size_t rows
#if LF_GRID_QG_PACK
    , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
    , const float* __restrict__ vCorr = nullptr
#endif
    )
#if LF_OWN(0)
{
#if F8_SMALL_DEVICE
  auto at = [](int rg, int& h, unsigned& qt, unsigned& rl) {
    h = blockIdx.y & 3; qt = blockIdx.x; rl = (blockIdx.y >> 2) * 3 + rg;
  };
  flash8Unit<4, 64, 1, 3, false, false, false, true>(at, qkvg, K8, Vt8, bias, biasStride, out, n, NK, 4, rows, 0.f, nullptr, true
#if LF_GRID_QG_PACK
      , qgPack
#endif
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
#endif
}
#else
;
#endif
#endif
#if LF_GATE_OUT_SM12
template <int WARPS, int BK, int MT, int RR, bool SPEC = false, bool NOGATE = false, bool LINES = false>     // (NOGATE: go12's, O / l ungated)
#else
template <int WARPS, int BK, int MT, int RR, bool SPEC = false, bool LINES = false>
#endif
__global__ void __launch_bounds__(WARPS * RR * 32, 2) flash8(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8,
    const uint8_t* __restrict__ Vt8, const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK,
    int heads, size_t rows, float scale, const float* __restrict__ qBias, int sw, bool q8 = false
#if LF_GRID_QG_PACK
    , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
    , const float* __restrict__ vCorr = nullptr
#endif
    )
#if LF_OWN(2)
{   // q8: the queries are e4m3 already (GRID_Q8)
#if LF_FP8_DEVICE
  if constexpr (LF_NEVER_FP8_TENSOR) LF_TRAP      // (fp8Attn(): fp8Tensor() && ptxVersion >= 89)
  auto at = [&](int rg, int& h, unsigned& qt, size_t& rl) {
    const size_t perHead = (rows + RR - 1) / RR;
    // sw > 0: flashGrid2R's block order - one head's blocks walk sw row groups across each query tile, so the resident
    // blocks share a bias tile once a head's bias is past the L2 (205 MB a head at 10,127 tokens, the 6000's L2 128):
    // that fold's trunk pass 350 -> 296 s, byte-identical (--bench-grid at 8,000 tokens: sw 4 309 TFLOP/s against 0's 301)
    unsigned b = blockIdx.y; qt = blockIdx.x;                          // (32-bit: a block count fits, and 64-bit spilled)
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
    h = (int)(b / (unsigned)perHead); rl = (size_t)(b % (unsigned)perHead) * RR + rg;
  };
#if LF_GATE_OUT_SM12
  constexpr bool NG = NOGATE;
#else
  constexpr bool NG = false;
#endif
  if constexpr (!LINES || F8_LINES_DEVICE)
    flash8Unit<WARPS, BK, MT, RR, SPEC, NG, LINES>(at, qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, qBias, q8
#if LF_GRID_QG_PACK
        , qgPack
#endif
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
#endif
}
#else
;
#endif
#if LF_GRID_LINES
// n mod 64 of 1 to 32 leaves the last tile of 64 queries half empty or more: the last two tiles are then one of 96, two grid rows a
// block of the same twelve warps (without it 200 tokens gain 4.7%, not 11.2). Six grid rows go together, 2 x `full` blocks of 64 queries
// a head and three of 96, so what they share stays in the L2
template <bool SPEC>
__global__ void __launch_bounds__(384, 2) flash8Tail96(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8,
    const uint8_t* __restrict__ Vt8, const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK, int heads, size_t rows)
#if LF_OWN(0)
{
#if F8_LINES_DEVICE
  const unsigned full = (n + 63) / 64 - 2, main = 2 * heads * full, v = blockIdx.x % (main + 3 * heads);
  const size_t six = (size_t)(blockIdx.x / (main + 3 * heads)) * 6;
  if (v < main) {
    const unsigned w = v % (heads * full); const size_t r0 = six + v / (heads * full) * 3;
    auto at = [&](int rg, int& h, unsigned& qt, size_t& rl) { h = (int)(w / full); qt = w % full; rl = r0 + rg; };
    if (r0 < rows) flash8Unit<4, 64, 1, 3, SPEC, true, true>(at, qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, 0.f, nullptr, true);
  } else {
    const size_t r0 = six + (v - main) % 3 * 2;
    auto at = [&](int rg, int& h, unsigned& qt, size_t& rl) { h = (int)((v - main) / 3); qt = full; rl = r0 + rg; };
    if (r0 < rows) flash8Unit<6, 64, 1, 2, SPEC, true, true>(at, qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, 0.f, nullptr, true);
  }
#endif
}
#else
;
#endif
#endif
// GeForce Blackwell (sm_120 RTX 5090 / sm_121 GB10): f16-accum P@V + lsum flash8 (--approx only).
// 2x64x2x4 (BQ=64, BK=64, RR=4, 48 KB -> 2 blk/SM = 16 warps/SM), 1 __syncthreads()/tile, direct swizzled bias LDS,
// persistent f16 lsum + active (lh > 512 || max|o| > 8192) rescale guard + epilogue fl90::pvOvfDev() sticky fallback,
// exact ex2.approx.f16x2 -> e4m3 (P_SHIFT=2), coalesced uint4 epilogue. --define=LF_FLASH8H_SM12=0 restores base bit-exact.
#ifndef LF_FLASH8H_SM12
#define LF_FLASH8H_SM12 1
#endif
#include "seer_sm12.h"
// flash8hSm12K's last key tile apart from the loop, and its padding not computed (sm_89, sm_120), as flash8's
// (LF_F8_LAST): the same bytes. -DLF_F8H_LAST=0 / -DLF_F8H_LAST_SM89=0: as before
#ifndef LF_F8H_LAST
#define LF_F8H_LAST 1
#endif
#ifndef LF_F8H_LAST_SM89
#define LF_F8H_LAST_SM89 1
#endif
// Only the AF3 owner opts in on sm_121. Hoisting requires the split loop.
#ifndef LF_F8H_LAST_SM121
#define LF_F8H_LAST_SM121 0
#endif
#if (LF_F8H_LAST_SM121) != 0 && (LF_F8H_LAST_SM121) != 1
#error "LF_F8H_LAST_SM121 must be 0 or 1"
#endif
static_assert(!std::is_same_v<std::remove_cv_t<decltype((LF_F8H_LAST_SM121))>, bool> &&
              (LF_F8H_LAST_SM121) ==
#if (LF_F8H_LAST_SM121)
              1,
#else
              0,
#endif
              "LF_F8H_LAST_SM121 must be 0 or 1");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_F8H_LAST_SM89 && __CUDA_ARCH__ == 890) || \
                               (defined(LF_AF3_MAIN_TU) && LF_KSHARD == 5 && (LF_F8H_LAST_SM121) && __CUDA_ARCH__ == 1210)) && LF_F8H_LAST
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
#ifndef LF_F8H_HOIST_SM121
#define LF_F8H_HOIST_SM121 0
#endif
#if (LF_F8H_HOIST_SM121) != 0 && (LF_F8H_HOIST_SM121) != 1
#error "LF_F8H_HOIST_SM121 must be 0 or 1"
#endif
static_assert(!std::is_same_v<std::remove_cv_t<decltype((LF_F8H_HOIST_SM121))>, bool> &&
              (LF_F8H_HOIST_SM121) ==
#if (LF_F8H_HOIST_SM121)
              1,
#else
              0,
#endif
              "LF_F8H_HOIST_SM121 must be 0 or 1");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || (LF_F8H_HOIST_SM89 && __CUDA_ARCH__ == 890) || \
                               (defined(LF_AF3_MAIN_TU) && LF_KSHARD == 5 && (LF_F8H_HOIST_SM121) && __CUDA_ARCH__ == 1210)) && LF_F8H_HOIST && F8H_LAST
#define F8H_HOIST 1
#else
#define F8H_HOIST 0
#endif
#if LF_FLASH8H_SM12 && LF_FP8_ATTN
#if LF_GATE_OUT_SM12
template <int WARPS, int MT, int RR, int P_SHIFT_INT = 2, bool Q8 = false, bool NOGATE = false
#if LF_GRID_QG_PACK
          , bool QG_PACK = false
#endif
#if LF_FL8_SP_SEER_SM12 != 0
          , bool SPARSE = false
#endif
          >     // (NOGATE: go12's, O / l ungated)
#else
template <int WARPS, int MT, int RR, int P_SHIFT_INT = 2, bool Q8 = false
#if LF_GRID_QG_PACK
          , bool QG_PACK = false
#endif
#if LF_FL8_SP_SEER_SM12 != 0
          , bool SPARSE = false
#endif
          >
#endif
__global__ void __launch_bounds__(WARPS * RR * 32, 2) flash8hSm12K(const half* __restrict__ qkvg,
    const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8, const half* __restrict__ bias, int biasStride,
    half* __restrict__ out, int n, int NK, int heads, size_t rows, float scale, const float* __restrict__ qBias, int sw,
    unsigned* __restrict__ pvOvf
#if LF_VSMOOTH_SM89
    , const float* __restrict__ vCorr = nullptr
#endif
#if LF_FL8_SP_SEER_SM12 != 0
    , const uint32_t* __restrict__ spBuf = nullptr, int spRowBase = 0
#endif
    )
#if LF_OWN(5)
{   // Q8: the queries are e4m3 already (GRID_Q8)
#if LF_FP8_DEVICE && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  constexpr int D = 32, BK = 64, T = WARPS * RR * 32, BQ = WARPS * MT * 16, NT = 8, C8 = 8, C16 = 4;
  constexpr int SB = BQ * BK * 2 + 2 * RR * BK * 32;
  static_assert(P_SHIFT_INT == 2 && 2 * SB == 49152 && (size_t)WARPS * RR * MT * 16 * 64 <= 2 * SB, "48 KB smem for 2 blk/SM");
#if LF_GRID_QG_PACK
  static_assert(!QG_PACK || Q8, "LF_GRID_QG_PACK requires Q8");
#endif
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
#if __CUDA_ARCH__ == 1210
  // Inactive chunks select the head base in load(). Keep their initial pointers in range as well.
  const half* const hB0 = hQ0 && hBc < n ? biasH + (size_t)(q0 + hBr) * biasStride + hBc : biasH;
  const int hFirstK = hKr < n ? hKr : 0;
  const uint8_t* const hK0 = K8H + (hRow(hKx) * n + hFirstK) * (size_t)W + hKc * 16;
  const uint8_t* const hK1 = K8H + (hRow(hKx + T / (2 * BK)) * n + hFirstK) * (size_t)W + hKc * 16;
#else
  const half* const hB0 = biasH + (size_t)(q0 + hBr) * biasStride + hBc;                       // + j0 (the second: + T / C8 rows)
  const uint8_t* const hK0 = K8H + (hRow(hKx) * n + hKr) * (size_t)W + hKc * 16;               // + j0 * W
  const uint8_t* const hK1 = K8H + (hRow(hKx + T / (2 * BK)) * n + hKr) * (size_t)W + hKc * 16;
#endif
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
    }
#else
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
    // Limit live addresses when the split loop issues the two K copies without hoisting.
#if __CUDA_ARCH__ == 890 || (F8H_LAST && __CUDA_ARCH__ == 1210)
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
#endif
    cpCommit();
  };
#if LF_FL8_SP_SEER_SM12 != 0
  uint64_t spMask = 0ull;
  int curJ0 = 0;
  auto popNextJ0 = [&]() -> int {
    const int kt = __ffsll((long long)spMask) - 1;
    spMask &= spMask - 1ull;
    return kt * BK;
  };
  if constexpr (SPARSE) {
    static_assert(BQ == 64 && BK == 64 && RR == 4, "sparse flash8hSm12K matches #1190 4-row x 64-token tile geometry");
    const int nTiles = (n + BK - 1) / BK;
    const uint32_t spDiag = spBuf[1];
    const uint64_t* buf64 = reinterpret_cast<const uint64_t*>(spBuf + 16);
    const size_t gIdx = b % (unsigned)perHead;
    spMask = buf64[(gIdx * (size_t)heads + (size_t)h) * 64u + (size_t)qt];
    if (spDiag & 2u) {
      const int rt = (spRowBase + (int)row0) >> 6;
      if (rt < nTiles) spMask |= (1ull << rt);
      if (spDiag & 8u) {
        if (rt > 0) spMask |= (1ull << (rt - 1));
        if (rt + 1 < nTiles) spMask |= (1ull << (rt + 1));
      }
    }
    const uint64_t fullM = (nTiles >= 64) ? ~0ull : ((1ull << nTiles) - 1ull);
    spMask &= fullM;
    if (__popcll(spMask) < 3) spMask = (spMask | 7ull) & fullM;
    curJ0 = popNextJ0();
    load(curJ0, f8hSm);
  } else {
    (void)spBuf; (void)spRowBase; (void)popNextJ0;
    load(0, f8hSm);
  }
#else
  load(0, f8hSm);
#endif

  uint32_t qa[MT][4], o[MT][4][2], lh[MT][2];
  __half2 mx[MT];
  {
    const size_t row = (row0 + rr < rows) ? (row0 + rr) : (rows - 1);
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
#if LF_GRID_Q8_DEVICE && (__CUDA_ARCH__ == 1200 || (LF_GRID_Q8H_SM89 && __CUDA_ARCH__ == 890))
      if constexpr (Q8) {
        (void)scale; (void)qBias;
#if LF_GRID_QG_PACK
        const size_t qStride = QG_PACK ? (size_t)(3 * W / 2) : (size_t)(4 * W);
        return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (row * n + qi) * qStride) + h * 32 + e);
#else
        return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (row * n + qi) * (size_t)(4 * W)) + h * 32 + e);
#endif
      } else
#endif
      {
        const float qs = scale * LOG2E;
        const half* p = qkvg + ((row * n + qi) * (size_t)(4 * W)) + h * 32 + e;
        float2 a = __half22float2(*reinterpret_cast<const half2*>(p));
        float2 c = __half22float2(*reinterpret_cast<const half2*>(p + 2));
        if (qBias) {
          a.x += qBias[h * 32 + e];     a.y += qBias[h * 32 + e + 1];
          c.x += qBias[h * 32 + e + 2]; c.y += qBias[h * 32 + e + 3];
        }
        const __half2 lo = __floats2half2_rn(a.x * qs, a.y * qs), hi = __floats2half2_rn(c.x * qs, c.y * qs);
        return e4m3x2(asU32(lo)) | (e4m3x2(asU32(hi)) << 16);
      }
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
  auto body = [&](const int jb, const int j0, const bool last
#if LF_FL8_SP_SEER_SM12 != 0
                  , const int nextJ0 = 0
#endif
                  ) {
#else
#if LF_FL8_SP_SEER_SM12 != 0
  int nextJ0 = 0;
  for (int jb = 0, j0 = (SPARSE ? curJ0 : 0); SPARSE ? (j0 >= 0) : (j0 < n); ++jb, j0 = (SPARSE ? nextJ0 : j0 + BK)) {
    if constexpr (SPARSE) { nextJ0 = spMask ? popNextJ0() : -1; }
    else { nextJ0 = j0 + BK; }
    const bool last = SPARSE ? (nextJ0 < 0) : (j0 + BK >= n);
#else
  for (int jb = 0, j0 = 0; j0 < n; ++jb, j0 += BK) {
    const bool last = j0 + BK >= n;
#endif
#endif
    const int liveK = n - j0;                                          // (the last tile's real keys)
    uint8_t* S = f8hSm + (jb & 1) * SB;
    cpWait<0>();
    __syncthreads();
#if LF_FL8_SP_SEER_SM12 != 0
    if constexpr (SPARSE) {
      if (!last) load(nextJ0, f8hSm + ((jb + 1) & 1) * SB);
    } else {
      if (F8H_HOIST ? !last : j0 + BK < n) load(j0 + BK, f8hSm + ((jb + 1) & 1) * SB);
    }
#else
    if (F8H_HOIST ? !last : j0 + BK < n) load(j0 + BK, f8hSm + ((jb + 1) & 1) * SB);
#endif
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
#if F8H_LAST && __CUDA_ARCH__ == 1210
    // Sparse tiles are visited in increasing order too. Only the last can be partial.
    if (last && j0 + BK > n) {
#else
    if (j0 + BK > n) {
#endif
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
#if __CUDA_ARCH__ != 1210
      if (F8H_LAST && last && kt * 32 >= liveK) continue;              // (a half of padding: P is zero)
#endif
      // On sm_121 keep both reductions. Adding zero products can change the sign of a zero accumulator.
      uint32_t pa[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));        // P_SHIFT = 2.0h
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
#pragma unroll
        for (int x = 0; x < 4; ++x)
          pa[m][x] = __CUDA_ARCH__ != 1210 && F8H_LAST && last && (kt * 4 + (x & 2)) * 8 >= liveK ? 0u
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
#if LF_FL8_SP_SEER_SM12 != 0
    if (SPARSE ? !last : (j0 + BK < n)) {
#else
    if (j0 + BK < n) {
#endif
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
#if LF_FL8_SP_SEER_SM12 != 0
  if constexpr (SPARSE) {
    int jb = 0;
    while (spMask != 0ull) {
      const int nxt = popNextJ0();
      body(jb, curJ0, false, nxt);
      curJ0 = nxt;
      ++jb;
    }
    body(jb, curJ0, true, 0);
  } else {
    int jb = 0, j0 = 0;
    for (; j0 + BK < n; ++jb, j0 += BK) body(jb, j0, false);
    body(jb, j0, true);
  }
#else
  { int jb = 0, j0 = 0; for (; j0 + BK < n; ++jb, j0 += BK) body(jb, j0, false); body(jb, j0, true); }
#endif
#else
  }
#endif
  __syncthreads();
#if F8H_LAST && __CUDA_ARCH__ == 1210
  { // Recompute the epilogue indices so they need no registers across the split loop.
  int tidE;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidE));
  const int lane = tidE & 31, warp = tidE >> 5, g = lane >> 2, t = lane & 3;
  const int rr = warp / WARPS, wq = warp % WARPS;
#endif
  const size_t row = row0 + rr;
  if (row >= rows || !warpLive) return;
  uint8_t* Os = f8hSm + (size_t)warp * (MT * 16 * 64);
#if LF_VSMOOTH_SM89
  float2 vc[4] = {};
  if (vCorr) {
#pragma unroll
    for (int d = 0; d < 4; ++d)
      vc[d] = __ldg(reinterpret_cast<const float2*>(vCorr + h * 32 + d * 8 + t * 2));
  }
#endif
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t lu = lh[m][r];
      const float inv = ((lu & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / __low2float(asH2(lu)));
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 ov = __half22float2(asH2(o[m][d][r]));
#if LF_VSMOOTH_SM89
        *reinterpret_cast<uint32_t*>(Os + (m * 16 + g + r * 8) * 64 + d * 16 + t * 4) =
            asU32(__floats2half2_rn(fmaf(ov.x, inv, vc[d].x), fmaf(ov.y, inv, vc[d].y)));
#else
        *reinterpret_cast<uint32_t*>(Os + (m * 16 + g + r * 8) * 64 + d * 16 + t * 4) =
            asU32(__floats2half2_rn(ov.x * inv, ov.y * inv));
#endif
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
#if LF_GRID_QG_PACK
      const size_t qStrideE = (Q8 && QG_PACK) ? (size_t)(3 * W / 2) : (size_t)(4 * W);
      const size_t gOffE = (Q8 && QG_PACK) ? (size_t)(W / 2) : (size_t)(3 * W);
      const uint4 gt = *reinterpret_cast<const uint4*>(qkvg + ((row * n + q) * qStrideE) + gOffE + h * 32 + c * 8);
#else
      const uint4 gt = *reinterpret_cast<const uint4*>(qkvg + ((row * n + q) * (size_t)(4 * W)) + 3 * W + h * 32 + c * 8);
#endif
      v.x = gate(v.x, gt.x); v.y = gate(v.y, gt.y); v.z = gate(v.z, gt.z); v.w = gate(v.w, gt.w);
#if LF_GATE_OUT_SM12
      } else { (void)gate; }
#endif
      *reinterpret_cast<uint4*>(out + ((row * n + q) * (size_t)W) + h * 32 + c * 8) = v;
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#if F8H_LAST && __CUDA_ARCH__ == 1210
  }
#endif
#endif
}
#else
;
#endif
LF_ONCE_T bool flash8hSm12Dispatch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int stride,
                                half* out, int n, int NK, int heads, size_t rows, float scale, const float* qBias,
                                int spec, bool tc, bool q8 = false
#if LF_GRID_QG_PACK
                                , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
                                , const float* vCorr = nullptr
#endif
#if LF_FL8_SP_SEER_SM12 != 0
                                , int spRowBase = -1
#endif
                                );
#endif
#include "flash_tc5.cuh"
#if LF_FL8_SP_SEER_SM100 != 0
inline void flashTcDispatch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int stride,
                            half* out, int n, int heads, size_t rows, float scale, const float* qBias
#if LF_VSMOOTH_SM100
                            , const float* vCorr100 = nullptr
#endif
                            , int spRowBase = -1);
#endif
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
// OFF since flashTc32F16R3K (R) serves the 16-bit form: B200, --approx, trunk with it 3 to 4% faster at 600 tokens, 2% at 1,000, level from 1,200 (Protenix-2 and OpenDDE).
// (--define=LF_WIDE_E8=0: flashGrid2R in 16 bits, as the default mode; a Hopper card has its own - ginw90)
#ifndef LF_WIDE_E8
#define LF_WIDE_E8 0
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
#include "flash8_ada.h"
#if LF_F8_SMALL_SM89
inline bool flash8Small89Shape(int n, int heads, size_t rows, int stride) {
  return heads == 4 && n > 0 && n < 1024 && rows <= (size_t)n && stride >= n && stride <= 1024;
}
#endif
#if LF_FLASH8_ADA_BFW && defined(LF_AF3_MAIN_TU)
// One device query for both accumulation modes. Name checks exclude mobile
// and GeForce devices with the same SM counts. A capture cannot fill the cache.
enum class BfwAdaCard { Unknown, Other, L4, Workstation };
inline BfwAdaCard flash8AdaBfwCard() {
  static LF_TLS BfwAdaCard card = BfwAdaCard::Unknown;
  if (card == BfwAdaCard::Unknown) {
    if (capturingNow()) return BfwAdaCard::Other;
    int d = 0;
    cudaDeviceProp prop{};
    card = BfwAdaCard::Other;
    if (cudaGetDevice(&d) == cudaSuccess && cudaGetDeviceProperties(&prop, d) == cudaSuccess &&
        prop.major == 8 && prop.minor == 9) {
      if (prop.multiProcessorCount == 58 && prop.totalGlobalMem >= (20ull << 30) &&
          std::strstr(prop.name, "L4") != nullptr && std::strstr(prop.name, "L40") == nullptr)
        card = BfwAdaCard::L4;
#if LF_FLASH8_ADA_BFW_WS_FP32
      if (prop.multiProcessorCount >= 58 && prop.multiProcessorCount < 128 &&
          (!std::strcmp(prop.name, "NVIDIA RTX 4000 Ada Generation") ||
           !std::strcmp(prop.name, "NVIDIA RTX 4500 Ada Generation") ||
           !std::strcmp(prop.name, "NVIDIA RTX 5000 Ada Generation")))
        card = BfwAdaCard::Workstation;
#endif
    }
  }
  return card;
}
inline bool flash8AdaBfwIsL4() { return flash8AdaBfwCard() == BfwAdaCard::L4; }
inline bool flash8AdaBfwFp32Try(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int stride,
                                half* out, int n, int NK, int heads, size_t rows, const float* qBias,
                                bool useSpec, bool nogate, bool q8, int sw
#if LF_GRID_QG_PACK
                                , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
                                , const float* vCorr = nullptr
#endif
                                ) {
  const int sms = gemm16Sms();
  const bool smsOk = sms >= LF_FLASH8_ADA_BFW_SMS || (LF_FLASH8_ADA_BFW_L4 && flash8AdaBfwIsL4()) ||
                     (LF_FLASH8_ADA_BFW_WS_FP32 && flash8AdaBfwCard() == BfwAdaCard::Workstation) ||
                     (LF_FLASH8_ADA_BFW_LT128 && sms >= 58 && sms < 128);
  if (ccOf() != 89 || !smsOk || !q8 || qBias || rows == 0 || heads <= 0 || !bias || !qkvg || !K8 || !Vt8 || !out)
    return false;
#if (LF_FLASH8_ADA_BFW_LT128 || LF_FLASH8_ADA_BFW_WS_FP32) && LF_F8_SMALL_SM89
  // On 60-SM Ada, keep flash8Small89 below 1024. The L4 (58 SMs) and 66-SM cards gain from BFW here.
  if (sms == 60 && !useSpec && !nogate && flash8Small89Shape(n, heads, rows, stride)) return false;
#endif
  const int q64 = (n + 63) >> 6;
  const int minN = sms >= 128 ? 768 : LF_FLASH8_ADA_BFW_MIN_LT128;
  const int oddMin = sms >= 140 ? LF_FLASH8_ADA_BFW_ODD_140 : sms >= 128 ? LF_FLASH8_ADA_BFW_ODD_128 : LF_FLASH8_ADA_BFW_MIN_LT128;
  if (n < minN || ((q64 & 1) && n < oddMin)) return false;
  if ((stride & 7) != 0 || (NK & 63) != 0) return false;
  if (((uintptr_t)qkvg | (uintptr_t)K8 | (uintptr_t)Vt8 | (uintptr_t)bias | (uintptr_t)out) & 15) return false;
  if (((rows + flash8_ada::RR_FP32 - 1) / flash8_ada::RR_FP32) * (size_t)heads > 65535) return false;
  if (!fitsSmem(flash8_ada::SMEM_FP32)) return false;
  static LF_TLS int state = -1;
  if (state < 0) {
    if (capturingNow()) return false;
    state = flash8_ada::readyFp32() ? 1 : 0;
  }
  if (!state) return false;
  flash8_ada::launchFp32(useSpec, nogate, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, STREAM
#if LF_GRID_QG_PACK
      , qgPack
#endif
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
  return true;
}
#endif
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
LF_ONCE_T void flash8Run(const half* qkvg, const uint8_t* K8, const uint8_t* V8, const half* bias, int stride, half* out, int n,
                      int heads, size_t rows, float scale, const float* qBias, int spec = -1, bool vtDone = false,
                      bool tc = true, bool q8 = false
#if LF_GRID_QG_PACK
                      , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
                      , const float* vCorr = nullptr
#endif
#if LF_VSMOOTH_SM100
                      , const float* vCorr100 = nullptr
#endif
                      , bool allowHalfGrid = true
#if LF_FL8_SP_SEER_SM12 || LF_FL8_SP_SEER_SM100
                      , int spRowBase = -1
#endif
                      )
#if LF_BODY_T
{
  // vtDone: V8 is flash8's transposed V already (gridInK's vt8), and fp8VtK is skipped; tc false: flash8 (mma.sync) where
  // tcgen05 would run (a B200), which --bench-grid and test_flash_tc5 compare it against
  if (n < 64) tc = false;       // (flashTc faults on a B200 with fewer keys than its one 64-key tile)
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
#if LF_GRID_QG_PACK
  if (qgPack && (!q8 || qBias || (tc && tc5a::ready()))) { fprintf(stderr, "flash8: LF_GRID_QG_PACK requires q8 without query bias or tcgen05\n"); lfExit(1); }
#endif
  if (q8 && (qBias || (tc && tc5a::ready()))) { fprintf(stderr, "flash8: e4m3 queries with a query bias or on tcgen05\n"); lfExit(1); }
#if LF_FL8_SP_SEER_SM100 != 0
  if (tc && tc5a::ready()) {
    flashTcDispatch(qkvg, K8, Vt8, bias, stride, out, n, heads, rows, scale, qBias
#if LF_VSMOOTH_SM100
                    , vCorr100
#endif
                    , spRowBase);
    return;
  }
#else
  if (tc && tc5a::ready()) { tc5a::flashTcRun(qkvg, K8, Vt8, bias, stride, out, n, heads, rows, scale, qBias
#if LF_VSMOOTH_SM100
                                              , 3, vCorr100
#endif
                                              ); return; }
#endif
#if LF_FLASH8H_SM12 && LF_FP8_ATTN
  if (allowHalfGrid && flash8hSm12Dispatch(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, spec, tc, q8
#if LF_GRID_QG_PACK
      , qgPack
#endif
#if LF_VSMOOTH_SM89
      , vCorr
#endif
#if LF_FL8_SP_SEER_SM12 != 0
      , spRowBase
#endif
      )) return;
#endif
  const int bytes = 2 * (RR * (BK * 32 + 32 * BK) + BQ * (BK + 8) * 2);
  dim3 grid((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
  const int sw = n >= 3500 ? 4 : 0;      // (flashGrid2RRun's block order)
#if LF_F8L128_SM12 && defined(LF_AF3_MAIN_TU)
  {
    const bool useSpec = flash8Spec(spec, n);
#if LF_GATE_OUT_SM12
    const bool nogate = go12::GATE_OUT12.in;
#else
    const bool nogate = false;
#endif
#if LF_GRID_QG_PACK
    const bool pack = qgPack;
#else
    const bool pack = false;
#endif
#if LF_VSMOOTH_SM89
    const bool noVCorr = (vCorr == nullptr);
#else
    const bool noVCorr = true;
#endif
    if (q8 && !qBias && noVCorr &&
        flash8L128Sm12Try(false, useSpec, nogate, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, pack)) {
#if LF_GATE_OUT_SM12
      if (nogate) go12::GATE_OUT12.att = true;
#endif
      return;
    }
  }
#endif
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
#if LF_FLASH8_ADA_BFW && defined(LF_AF3_MAIN_TU)
  {
    const bool useSpec = flash8Spec(spec, n);
#if LF_GATE_OUT_SM12
    const bool nogate = go12::GATE_OUT12.in;
#else
    const bool nogate = false;
#endif
    if (flash8AdaBfwFp32Try(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, qBias, useSpec, nogate, q8, sw
#if LF_GRID_QG_PACK
        , qgPack
#endif
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        )) {
#if LF_GATE_OUT_SM12
      if (nogate) go12::GATE_OUT12.att = true;
#endif
      return;
    }
  }
#endif
#if LF_F8L128_SM89 && defined(LF_AF3_MAIN_TU)
  {
    const bool useSpec = flash8Spec(spec, n);
#if LF_GATE_OUT_SM12
    const bool nogate = go12::GATE_OUT12.in;
#else
    const bool nogate = false;
#endif
#if LF_GRID_QG_PACK
    const bool pack = qgPack;
#else
    const bool pack = false;
#endif
#if LF_VSMOOTH_SM89
    const bool noVCorr = (vCorr == nullptr);
#else
    const bool noVCorr = true;
#endif
    if (q8 && !qBias && noVCorr &&
        flash8L128Sm89Try(false, useSpec, nogate, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw, pack)) {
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
        flash8<WARPS, BK, MT, RR, true, true><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, q8
#if LF_GRID_QG_PACK
            , qgPack
#endif
#if LF_VSMOOTH_SM89
            , vCorr
#endif
            );
      } else {
        static LF_TLS bool attrG = false;
        if (!attrG) { smemAttr((flash8<WARPS, BK, MT, RR, false, true>), bytes); attrG = true; }
        flash8<WARPS, BK, MT, RR, false, true><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, q8
#if LF_GRID_QG_PACK
            , qgPack
#endif
#if LF_VSMOOTH_SM89
            , vCorr
#endif
            );
      }
      go12::GATE_OUT12.att = true;
      return;
    }
#endif
    if (flash8Spec(spec, n)) {
      static LF_TLS bool attrS = false;
      if (!attrS) { smemAttr((flash8<WARPS, BK, MT, RR, true>), bytes); attrS = true; }
      flash8<WARPS, BK, MT, RR, true><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, q8
#if LF_GRID_QG_PACK
          , qgPack
#endif
#if LF_VSMOOTH_SM89
          , vCorr
#endif
          );
      return;
    }
#if LF_F8_SMALL_SM89
    // Four 128-channel planes of n * rows half values, NK <= 1024, bias at most four padded squares.
    if constexpr (WARPS == 4) {
      if (q8 && flash8Small89Shape(n, heads, rows, stride) && ccOf() == 89 && gemm16Sms() <= 70) {
        static LF_TLS bool attrSmall = false;
        if (!attrSmall) { smemAttr(flash8Small89, bytes); attrSmall = true; }
        flash8Small89<<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, rows
#if LF_GRID_QG_PACK
            , qgPack
#endif
#if LF_VSMOOTH_SM89
            , vCorr
#endif
            );
        return;
      }
    }
#endif
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((flash8<WARPS, BK, MT, RR>), bytes); attr = true; }
    flash8<WARPS, BK, MT, RR><<<grid, 32 * WARPS * RR, bytes, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw, q8
#if LF_GRID_QG_PACK
        , qgPack
#endif
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
  };
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if ((LF_FLASH8_2X2 & 1 && ccOf() == 89 && (sms > 70 || n >= 1024)) || (LF_FLASH8_2X2 & 2 && (ccOf() == 120 || ccOf() == 121))) go(std::integral_constant<int, 2>{});
  else go(std::integral_constant<int, 4>{});
}
#else
;
#endif
#if LF_GRID_LINES
inline constexpr int F8_LINES_SMEM = 2 * (2 * 4096 + 96 * 72 * 2);      // (flash8Tail96's; the 64-query form's is a KB less)
// can flash8LinesRun take a projection's output in that order (asked by gp12::run before it writes one)
inline bool flash8LinesReady(int n, int heads) {
  if (heads != 4 || n < 64 || !fitsSmem(F8_LINES_SMEM)) return false;
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    CK(cudaFuncGetAttributes(&a, flash8Tail96<false>));
    ready = a.ptxVersion >= 120 && a.numRegs > 4;
    if (ready) {
      smemAttr(flash8Tail96<false>, F8_LINES_SMEM); smemAttr(flash8Tail96<true>, F8_LINES_SMEM);
      smemAttr((flash8<4, 64, 1, 3, false, true, true>), F8_LINES_SMEM); smemAttr((flash8<4, 64, 1, 3, true, true, true>), F8_LINES_SMEM);
    }
  }
  return ready != 0;
}
inline void flash8LinesRun(const half* q, const uint8_t* k, const uint8_t* v, const half* bias, int stride, half* out, int n, int heads, size_t rows) {
  const int nq = (n + 63) / 64, NK = nq * 64, last = n - (nq - 1) * 64, sw = n >= 3500 ? 4 : 0;   // (sw: flash8Run's block order)
#if LF_F8L128_SM12 && defined(LF_AF3_MAIN_TU)
  if (flash8L128Sm12Try(true, flash8Spec(-1, n), true, q, k, v, bias, stride, out, n, NK, heads, rows, sw, false)) {
    go12::GATE_OUT12.att = true;
    return;
  }
#endif
  auto go = [&](auto S) {
    constexpr bool SPEC = decltype(S)::value;
    if (nq >= 2 && last <= 32 && !sw)
      flash8Tail96<SPEC><<<(unsigned)((rows + 5) / 6 * heads * (2 * (nq - 2) + 3)), 384, F8_LINES_SMEM, STREAM>>>(q, k, v, bias, stride, out, n, NK, heads, rows);
    else flash8<4, 64, 1, 3, SPEC, true, true><<<dim3(nq, (unsigned)((rows + 2) / 3 * heads)), 384, F8_LINES_SMEM - 1024, STREAM>>>(
           q, k, v, bias, stride, out, n, NK, heads, rows, 0.f, nullptr, sw, true);
  };
  if (flash8Spec(-1, n)) go(std::true_type{}); else go(std::false_type{});
  go12::GATE_OUT12.att = true;
}
#endif
#include "flash90.cuh"
#ifndef LF_TC5_ATTN2
#define LF_TC5_ATTN2 1
#endif
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
#include "tc5attn2host.cuh"
#endif
#if (LF_FL8_SP_SEER_SM12 || LF_FL8_SP_SEER_SM100) && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && (defined(LF_AF3_MAIN_TU) || LF_AF2_SEER_SM12_TU)
// FP8 Blackwell, #1355 and #1359. The K view and the Q/K selector
// layout are identical. The tcgen05 consumer always uses half queries.
template <bool Q8>
__global__ void __launch_bounds__(128, 4) seerMeanQKBlackwellK(
    const half* __restrict__ qkvg, const uint8_t* __restrict__ K8,
    half* __restrict__ seerQ, half* __restrict__ seerK,
    int n, int rows, int tiles, float qs)
#if LF_OWN(0)
{
#if LF_FP8_DEVICE && (defined(__CUDA_ARCH__) && ((LF_FL8_SP_SEER_SM100 && __CUDA_ARCH__ == 1000) || \
    (LF_FL8_SP_SEER_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210))))
  const int t = (int)blockIdx.x, row = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = t * 64;
  const int tLen = min(64, n - j0);
  const size_t baseTok = (size_t)row * (size_t)n + (size_t)j0;
  const uint8_t* kBase = K8 + baseTok * 128u + (size_t)(lane * 4);
  float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;
  float sk0 = 0.f, sk1 = 0.f, sk2 = 0.f, sk3 = 0.f;
#if LF_FL_SEER_VARISO
  float qSq = 0.f, kSq = 0.f;
#endif
  if constexpr (Q8) {
    const uint8_t* qBase = reinterpret_cast<const uint8_t*>(qkvg + baseTok * 512u) + (size_t)(lane * 4);
#pragma unroll 4
    for (int j = warp; j < tLen; j += 4) {
      const uint32_t qw = *reinterpret_cast<const uint32_t*>(qBase + (size_t)j * 1024u);
      const uint32_t kw = *reinterpret_cast<const uint32_t*>(kBase + (size_t)j * 128u);
      float q0, q1, q2, q3, k0, k1, k2, k3;
      seer::unpackE4m3x4ToF(qw, q0, q1, q2, q3);
      seer::unpackE4m3x4ToF(kw, k0, k1, k2, k3);
      sq0 += q0; sq1 += q1; sq2 += q2; sq3 += q3;
      sk0 += k0; sk1 += k1; sk2 += k2; sk3 += k3;
#if LF_FL_SEER_VARISO
      qSq = fmaf(q0, q0, qSq); qSq = fmaf(q1, q1, qSq); qSq = fmaf(q2, q2, qSq); qSq = fmaf(q3, q3, qSq);
      kSq = fmaf(k0, k0, kSq); kSq = fmaf(k1, k1, kSq); kSq = fmaf(k2, k2, kSq); kSq = fmaf(k3, k3, kSq);
#endif
    }
  } else {
    const half* qBase = qkvg + baseTok * 512u + (size_t)(lane * 4);
#pragma unroll 4
    for (int j = warp; j < tLen; j += 4) {
      const uint2 qw = *reinterpret_cast<const uint2*>(qBase + (size_t)j * 512u);
      const uint32_t kw = *reinterpret_cast<const uint32_t*>(kBase + (size_t)j * 128u);
      const float2 qa = __half22float2(*reinterpret_cast<const half2*>(&qw.x));
      const float2 qb = __half22float2(*reinterpret_cast<const half2*>(&qw.y));
      float k0, k1, k2, k3;
      seer::unpackE4m3x4ToF(kw, k0, k1, k2, k3);
      sq0 += qa.x; sq1 += qa.y; sq2 += qb.x; sq3 += qb.y;
      sk0 += k0;   sk1 += k1;   sk2 += k2;   sk3 += k3;
#if LF_FL_SEER_VARISO
      qSq = fmaf(qa.x, qa.x, qSq); qSq = fmaf(qa.y, qa.y, qSq); qSq = fmaf(qb.x, qb.x, qSq); qSq = fmaf(qb.y, qb.y, qSq);
      kSq = fmaf(k0, k0, kSq); kSq = fmaf(k1, k1, kSq); kSq = fmaf(k2, k2, kSq); kSq = fmaf(k3, k3, kSq);
#endif
    }
  }
  __shared__ float4 sQ[4][32];
  __shared__ float4 sK[4][32];
#if LF_FL_SEER_VARISO
  __shared__ float sQSq[4][32];
  __shared__ float sKSq[4][32];
  sQSq[warp][lane] = qSq;
  sKSq[warp][lane] = kSq;
#endif
  sQ[warp][lane] = make_float4(sq0, sq1, sq2, sq3);
  sK[warp][lane] = make_float4(sk0, sk1, sk2, sk3);
  __syncthreads();
  const float invLen = 1.f / fmaxf((float)tLen, 1.f);
  const size_t outOff = ((size_t)row * (size_t)tiles + (size_t)t) * 128u + (size_t)(lane * 4);
  if (warp == 0) {
    const float4 a = sQ[0][lane], b = sQ[1][lane], c = sQ[2][lane], d = sQ[3][lane];
    const float sc = Q8 ? invLen : (qs * invLen);
    const half2 h01 = __floats2half2_rn((a.x + b.x + c.x + d.x) * sc, (a.y + b.y + c.y + d.y) * sc);
    const half2 h23 = __floats2half2_rn((a.z + b.z + c.z + d.z) * sc, (a.w + b.w + c.w + d.w) * sc);
    *reinterpret_cast<uint2*>(seerQ + outOff) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
  } else if (warp == 1) {
    const float4 a = sK[0][lane], b = sK[1][lane], c = sK[2][lane], d = sK[3][lane];
    const half2 h01 = __floats2half2_rn((a.x + b.x + c.x + d.x) * invLen, (a.y + b.y + c.y + d.y) * invLen);
    const half2 h23 = __floats2half2_rn((a.z + b.z + c.z + d.z) * invLen, (a.w + b.w + c.w + d.w) * invLen);
    *reinterpret_cast<uint2*>(seerK + outOff) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
  }
#if LF_FL_SEER_VARISO
  else if (warp == 2) {
    float v = sQSq[0][lane] + sQSq[1][lane] + sQSq[2][lane] + sQSq[3][lane];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); }
    if ((lane & 7) == 0) {
      const float sc2 = Q8 ? invLen : ((qs * qs) * invLen);
      float* sqOut = reinterpret_cast<float*>(seerQ + (size_t)n * (size_t)tiles * 128u);
      sqOut[((size_t)row * (size_t)tiles + (size_t)t) * 4u + (size_t)(lane >> 3)] = v * sc2;
    }
  } else if (warp == 3) {
    float v = sKSq[0][lane] + sKSq[1][lane] + sKSq[2][lane] + sKSq[3][lane];
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); }
    if ((lane & 7) == 0) {
      float* sqOut = reinterpret_cast<float*>(seerK + (size_t)n * (size_t)tiles * 128u);
      sqOut[((size_t)row * (size_t)tiles + (size_t)t) * 4u + (size_t)(lane >> 3)] = v * invLen;
    }
  }
#endif
#else
  (void)qkvg; (void)K8; (void)seerQ; (void)seerK; (void)n; (void)rows; (void)tiles; (void)qs;
#endif
}
#else
;
#endif

#include "gin8h12_flags.h"
struct BlackwellSelector {
  int n = 0, quantum = 0;
  bool tried = false, used = false, biasReady = false;
#if LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12
  bool wantFuse = false;
  float fuseQs = 0.f;
  const half* fusedQkvg = nullptr;
  const uint8_t* fusedK8 = nullptr;
  int fusedN = 0, fusedRows = 0;
  bool fusedQ8 = false;
  float fusedQs = 0.f;
  void clearFused() { fusedQkvg = nullptr; fusedK8 = nullptr; fusedN = 0; fusedRows = 0; fusedQ8 = false; fusedQs = 0.f; }
#endif
};
inline LF_TLS BlackwellSelector BW_SELECTOR;
#if LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12
struct BlackwellFuseScope {
  bool prevWant;
  float prevQs;
  BlackwellFuseScope(bool w, float qs) : prevWant(BW_SELECTOR.wantFuse), prevQs(BW_SELECTOR.fuseQs) {
    BW_SELECTOR.wantFuse = w;
    BW_SELECTOR.fuseQs = qs;
  }
  ~BlackwellFuseScope() {
    BW_SELECTOR.wantFuse = prevWant;
    BW_SELECTOR.fuseQs = prevQs;
  }
};
#endif

// The mean writer and the selector live in separate translation units.
// Verify both images before scheduling a sparse pass. A fatbin may carry
// e.g. Ada PTX usable by dense attention but with a stub mean writer.
inline bool blackwellSelectorReady(int cc) {
  cudaFuncAttributes a{}, b{};
  if (cudaFuncGetAttributes(&a, seerMeanQKBlackwellK<false>) != cudaSuccess ||
      (cc != 100 && cudaFuncGetAttributes(&b, seerMeanQKBlackwellK<true>) != cudaSuccess)) {
    (void)cudaGetLastError();
    return false;
  }
  auto live = [cc](const cudaFuncAttributes& f) {
    return f.numRegs > 4 && (cc == 100 ? f.ptxVersion == 100 : (f.ptxVersion == 120 || f.ptxVersion == 121));
  };
  return live(a) && (cc == 100 || live(b)) && seer::meanSelectorBlackwellReady(cc);
}

inline const uint32_t* blackwellMask(const half* qkvg, const uint8_t* K8, const half* bias,
                                    int n, int stride, int heads, size_t rows, float scale, bool q8,
                                    int row0, int quantum) {
  auto& job = BW_SELECTOR;
  if (row0 < 0 || job.n != n || job.quantum != quantum || row0 % quantum ||
      !qkvg || !K8 || !bias || heads != seer::SELECTOR_HEADS || !rows || (size_t)row0 + rows > (size_t)n ||
      stride < n || (stride & 7) || n < LF_FL8_SEER_4K_MIN_N || n > seer::MAX_N16 ||
      (n + 63) / 64 < 4 || (row0 && !job.biasReady)) return nullptr;
  // Only allocate once a consumer actually runs, never in graph capture.
  // Bias is shared by chunks within this attention, not between attentions.
  if (!job.tried) {
    if (capturingNow()) return nullptr;
    job.tried = true;
    job.used = fl90::prepareSeer16(n);
  }
  if (!job.used) return nullptr;
  auto& m = seer::metaDev16();
  const int tiles = (n + 63) / 64;
#if LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12
  const float qs = scale * LOG2E;
  const bool meanDone = (!LF_FL_SEER_VARISO && job.fusedQkvg == qkvg && job.fusedK8 == K8 && job.fusedN == n &&
                         job.fusedRows == (int)rows && job.fusedQ8 == q8 && job.fusedQs == qs);
  job.clearFused();
  if (!meanDone) {
    auto mean = q8 ? seerMeanQKBlackwellK<true> : seerMeanQKBlackwellK<false>;
    mean<<<dim3(tiles, (unsigned)rows), 128, 0, STREAM>>>(qkvg, K8, m.qMean, m.kMean, n, (int)rows, tiles, qs);
  }
#else
  auto mean = q8 ? seerMeanQKBlackwellK<true> : seerMeanQKBlackwellK<false>;
  mean<<<dim3(tiles, (unsigned)rows), 128, 0, STREAM>>>(qkvg, K8, m.qMean, m.kMean, n, (int)rows, tiles, scale * LOG2E);
#endif
  seer::launchMeanSelectorBlackwellTU(bias, n, (int)rows, stride, LF_FL8_SEER_4K_K, seer::FL16_CHAIN_FLOOR_MASK,
                                      row0 == 0, m.qMean, m.kMean, m.bMax, m.spBuf64, STREAM);
  job.biasReady = true;
  return m.spBuf64;
}
#endif
#if LF_FL8_SP_SEER_SM100
inline void flashTcDispatch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int stride,
                            half* out, int n, int heads, size_t rows, float scale, const float* qBias
#if LF_VSMOOTH_SM100
                            , const float* vCorr100
#endif
                            , int spRowBase) {
  const uint32_t* sp = nullptr;
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
  if (!qBias && spRowBase >= 0 && ccOf() == 100)
    sp = blackwellMask(qkvg, K8, bias, n, stride, heads, rows, scale, false, spRowBase, 12);
#endif
  tc5a::flashTcRun(qkvg, K8, Vt8, bias, stride, out, n, heads, rows, scale, qBias, 3
#if LF_VSMOOTH_SM100
                   , vCorr100
#endif
                   , sp, spRowBase);
}
#endif
#if LF_FLASH8H_SM12 && LF_FP8_ATTN
LF_ONCE_T bool flash8hSm12Dispatch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int stride,
                                half* out, int n, int NK, int heads, size_t rows, float scale, const float* qBias,
                                int spec, bool tc, bool q8
#if LF_GRID_QG_PACK
                                , bool qgPack
#endif
#if LF_VSMOOTH_SM89
                                , const float* vCorr
#endif
#if LF_FL8_SP_SEER_SM12 != 0
                                , int spRowBase
#endif
                                )
#if LF_BODY_T
{
  if (!tc || spec >= 0 || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || !fp8Attn() ||
      (!(LF_HACC_SM89 && ccOf() == 89) && ccOf() != 120 && ccOf() != 121) || rows == 0 || n <= 0 || (stride % 8) != 0 || !bias ||
      (((uintptr_t)bias | (uintptr_t)qkvg | (uintptr_t)out | (uintptr_t)K8 | (uintptr_t)Vt8) & 15))
    return false;
  // (an RTX 4500 Ada, 60 SMs, 800 tokens: flash8 with four warps of one tile is 5.5% ahead of this kernel, the trunk -1.5%, QWEN3)
  if (ccOf() == 89 && gemm16Sms() <= 70 && n < 1024
#if LF_SEER_SM89 && defined(LF_AF3_MAIN_TU)
      && !(q8 && !qBias && (heads & 3) == 0 && seer_sm89::canLaunch(n, heads, rows))
#endif
  ) return false;
  constexpr int W12 = 2, MT12 = 2, RR12 = 4, BQ12 = 16 * MT12 * W12;
  constexpr int B12 = 2 * (BQ12 * 64 * 2 + 2 * RR12 * 64 * 32);        // 48 KB -> 2 blk/SM (16 warps/SM)
  static LF_TLS int ready12 = -1;
  static LF_TLS bool attr12 = false;
  static LF_TLS unsigned* ovf12 = nullptr;
  if (ready12 < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    // The body is compiled for 89, 120 and 121 alone. Keep a live Ada
    // image JITed on Blackwell even if its reported PTX version is higher.
    ready12 = cudaFuncGetAttributes(&a, flash8hSm12K<W12, MT12, RR12>) == cudaSuccess &&
              a.ptxVersion >= 89 && a.numRegs > 4;
  }
  if (!ready12 || !fitsSmem(B12)) return false;
#if LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && (defined(LF_AF3_MAIN_TU) || LF_AF2_SEER_SM12_TU)
  auto sparseKernel = [](auto q, auto ungated) {
    return flash8hSm12K<W12, MT12, RR12, 2, decltype(q)::value
#if LF_GATE_OUT_SM12
                        , decltype(ungated)::value
#endif
#if LF_GRID_QG_PACK
                        , false
#endif
                        , true>;
  };
#endif
  if (!attr12) {
    if (capturingNow()) return false;
    smemAttr((flash8hSm12K<W12, MT12, RR12, 2, false>), B12);
    smemAttr((flash8hSm12K<W12, MT12, RR12, 2, true>), B12);
#if LF_GATE_OUT_SM12
    smemAttr((flash8hSm12K<W12, MT12, RR12, 2, false, true>), B12);     // (go12's ungated form, beside it: the same footprint)
    smemAttr((flash8hSm12K<W12, MT12, RR12, 2, true, true>), B12);
#if LF_GRID_QG_PACK
    if (ccOf() == 89) {
      smemAttr((flash8hSm12K<W12, MT12, RR12, 2, true, false, true>), B12);
      smemAttr((flash8hSm12K<W12, MT12, RR12, 2, true, true, true>), B12);
    }
#endif
#elif LF_GRID_QG_PACK
    if (ccOf() == 89) smemAttr((flash8hSm12K<W12, MT12, RR12, 2, true, true>), B12);
#endif
#if LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && (defined(LF_AF3_MAIN_TU) || LF_AF2_SEER_SM12_TU)
    if (ccOf() == 120 || ccOf() == 121) {
      smemAttr(sparseKernel(std::false_type{}, std::false_type{}), B12);
      smemAttr(sparseKernel(std::true_type{}, std::false_type{}), B12);
#if LF_GATE_OUT_SM12
      smemAttr(sparseKernel(std::false_type{}, std::true_type{}), B12);
      smemAttr(sparseKernel(std::true_type{}, std::true_type{}), B12);
#endif
    }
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
#if LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && (defined(LF_AF3_MAIN_TU) || LF_AF2_SEER_SM12_TU)
  if (spRowBase >= 0 && !qBias && (ccOf() == 120 || ccOf() == 121)
#if LF_GRID_QG_PACK
      && !qgPack
#endif
      ) {
    if (const auto* sp = blackwellMask(qkvg, K8, bias, n, stride, heads, rows, scale, q8, spRowBase, RR12)) {
      auto kernel = q8 ? sparseKernel(std::true_type{}, std::false_type{}) : sparseKernel(std::false_type{}, std::false_type{});
#if LF_GATE_OUT_SM12
      if (go12::GATE_OUT12.in) {
        kernel = q8 ? sparseKernel(std::true_type{}, std::true_type{}) : sparseKernel(std::false_type{}, std::true_type{});
        go12::GATE_OUT12.att = true;
      }
#endif
      kernel<<<g12, 32 * W12 * RR12, B12, STREAM>>>(qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale,
                                                   qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
                                                   , vCorr
#endif
                                                   , sp, spRowBase);
      return true;
    }
  }
#elif LF_FL8_SP_SEER_SM12
  (void)spRowBase;
#endif
#if LF_SEER_SM89 && defined(LF_AF3_MAIN_TU)
  if (ccOf() == 89 && q8 && !qBias && (heads & 3) == 0 && seer_sm89::canLaunch(n, heads, rows)) {
#if LF_GATE_OUT_SM12
    const bool ng = go12::GATE_OUT12.in;
#else
    const bool ng = false;
#endif
#if LF_GRID_QG_PACK
    const bool pk = qgPack;
#else
    const bool pk = false;
#endif
#if LF_VSMOOTH_SM89
    const float* vc = vCorr;
#else
    const float* vc = nullptr;
#endif
    seer_sm89::launchFlash8h(ng, pk, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw12, ovf12, vc, STREAM);
#if LF_GATE_OUT_SM12
    if (ng) go12::GATE_OUT12.att = true;
#endif
    return true;
  }
#endif
#if LF_FLASH8_ADA_BFW && defined(LF_AF3_MAIN_TU)
  const int bfwSmsH = gemm16Sms();
#if LF_FLASH8_ADA_BFW_H16_80
  const bool bfwH16Sms80 = bfwSmsH == 80;
#else
  constexpr bool bfwH16Sms80 = false;
#endif
  const bool bfwSmsHOk = bfwSmsH >= LF_FLASH8_ADA_BFW_SMS ||
                         (LF_FLASH8_ADA_BFW_L4 && flash8AdaBfwIsL4()) ||
                         bfwH16Sms80 ||
                         ((LF_FLASH8_ADA_BFW_LT128 || LF_FLASH8_ADA_BFW_H16_LT128) &&
                          bfwSmsH >= 58 && bfwSmsH < 128);
  if (ccOf() == 89 && bfwSmsHOk && q8 && !qBias && (NK & 63) == 0 && fitsSmem(flash8_ada::SMEM_H16)) {
    const int q64 = (n + 63) >> 6;
    const int minN = bfwSmsH >= 140 ? 768
                   : bfwSmsH >= 128 ? LF_FLASH8_ADA_BFW_H16_MIN_128
                   : bfwH16Sms80    ? LF_FLASH8_ADA_BFW_H16_MIN_80
                                    : LF_FLASH8_ADA_BFW_MIN_LT128;
    const int oddMin = bfwSmsH >= 140 ? LF_FLASH8_ADA_BFW_H16_ODD_140
                     : bfwSmsH >= 128 ? LF_FLASH8_ADA_BFW_H16_ODD_128
                     : bfwH16Sms80    ? LF_FLASH8_ADA_BFW_H16_ODD_80
                                      : LF_FLASH8_ADA_BFW_MIN_LT128;
    if (n >= minN && ((q64 & 1) == 0 || n >= oddMin) &&
        (((rows + flash8_ada::RR_H16 - 1) / flash8_ada::RR_H16) * (size_t)heads <= 65535)) {
#if LF_FLASH8_ADA_BFW_H16_80 && !LF_FLASH8H_ADA_OPT
      if (bfwH16Sms80) {
        static LF_TLS int stateHOpt = -1;
        if (stateHOpt < 0 && !capturingNow()) stateHOpt = flash8_ada::readyH16Opt() ? 1 : 0;
        if (stateHOpt == 1) {
#if LF_GATE_OUT_SM12
          const bool ng = go12::GATE_OUT12.in;
#else
          const bool ng = false;
#endif
          flash8_ada::launchH16Opt(ng, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw12, ovf12, STREAM
#if LF_GRID_QG_PACK
              , qgPack
#endif
#if LF_VSMOOTH_SM89
              , vCorr
#endif
              );
#if LF_GATE_OUT_SM12
          if (ng) go12::GATE_OUT12.att = true;
#endif
          return true;
        }
      } else {
#endif
      static LF_TLS int stateH = -1;
      if (stateH < 0 && !capturingNow()) stateH = flash8_ada::readyH16() ? 1 : 0;
      if (stateH == 1) {
#if LF_GATE_OUT_SM12
        const bool ng = go12::GATE_OUT12.in;
#else
        const bool ng = false;
#endif
        flash8_ada::launchH16(ng, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, sw12, ovf12, STREAM
#if LF_GRID_QG_PACK
            , qgPack
#endif
#if LF_VSMOOTH_SM89
            , vCorr
#endif
            );
#if LF_GATE_OUT_SM12
        if (ng) go12::GATE_OUT12.att = true;
#endif
        return true;
      }
#if LF_FLASH8_ADA_BFW_H16_80 && !LF_FLASH8H_ADA_OPT
      }
#endif
    }
  }
#endif
#if LF_FLASH8H_BFW_SM12 && (defined(LF_AF3_MAIN_TU) || LF_AF2_FLASH8H_BFW_SM12)
  if (((ccOf() == 120 && gemm16Sms() >= LF_FLASH8H_BFW_SM12_SMS) || (LF_FLASH8H_BFW_SM121 && ccOf() == 121)) &&
      !qBias && heads > 0 && (NK & 63) == 0 && fitsSmem(flash8_ada::SMEM_H16)) {
    const int q64 = (n + 63) >> 6;
    if (n >= LF_FLASH8H_BFW_SM12_MIN && ((q64 & 1) == 0 || n >= LF_FLASH8H_BFW_SM12_ODD) &&
        (((rows + flash8_ada::RR_H16 - 1) / flash8_ada::RR_H16) * (size_t)heads <= 65535)) {
      static LF_TLS int stateH12 = -1;
      if (stateH12 < 0 && !capturingNow()) stateH12 = flash8_ada::readyH16Sm12() ? 1 : 0;
      if (stateH12 == 1) {
#if LF_GATE_OUT_SM12
        const bool ng = go12::GATE_OUT12.in;
#else
        const bool ng = false;
#endif
        flash8_ada::launchH16Sm12(q8, ng, qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, sw12, ovf12, STREAM
#if LF_GRID_QG_PACK
            , qgPack
#endif
#if LF_VSMOOTH_SM89
            , vCorr
#endif
            );
#if LF_GATE_OUT_SM12
        if (ng) go12::GATE_OUT12.att = true;
#endif
        return true;
      }
    }
  }
#endif
#if LF_GATE_OUT_SM12
  if (go12::GATE_OUT12.in) {            // (go12: no gate quarter was written - the same kernel, ungated)
    if (q8) {
#if LF_GRID_QG_PACK
      if (qgPack) flash8hSm12K<W12, MT12, RR12, 2, true, true, true><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
          qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
          , vCorr
#endif
          );
      else flash8hSm12K<W12, MT12, RR12, 2, true, true, false><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
          qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
          , vCorr
#endif
          );
#else
      flash8hSm12K<W12, MT12, RR12, 2, true, true><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
          qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
          , vCorr
#endif
          );
#endif
    } else flash8hSm12K<W12, MT12, RR12, 2, false, true><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
        qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    go12::GATE_OUT12.att = true;
    return true;
  }
#endif
  if (q8) {
#if LF_GRID_QG_PACK
#if LF_GATE_OUT_SM12
    if (qgPack) flash8hSm12K<W12, MT12, RR12, 2, true, false, true><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
        qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    else flash8hSm12K<W12, MT12, RR12, 2, true, false, false><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
        qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
#else
    if (qgPack) flash8hSm12K<W12, MT12, RR12, 2, true, true><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
        qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    else flash8hSm12K<W12, MT12, RR12, 2, true, false><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
        qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
#endif
#else
    flash8hSm12K<W12, MT12, RR12, 2, true><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
        qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
#endif
  } else flash8hSm12K<W12, MT12, RR12, 2, false><<<g12, 32 * W12 * RR12, B12, STREAM>>>(
      qkvg, K8, Vt8, bias, stride, out, n, NK, heads, rows, scale, qBias, sw12, ovf12
#if LF_VSMOOTH_SM89
      , vCorr
#endif
      );
  return true;
}
#else
;
#endif
#endif
#ifndef LF_NO_TOK48
#define LF_NO_TOK48 0
#endif
#if LF_NO_TOK48 != 0 && LF_NO_TOK48 != 1
#error "LF_NO_TOK48 must be 0 or 1"
#endif
#if !LF_NO_TOK48
#include "tok90.cuh"
#include "diffattn80.cuh"
#else
// (diffattn80.cuh's switch, read below for 48-wide heads: off with its kernel)
#undef LF_DIFF_ATTN80
#define LF_DIFF_ATTN80 0
[[noreturn]] inline void unexpectedTok48(const char* what, int n, size_t rows) {
  fprintf(stderr, "tok48: unexpected %s launch (D=48, n=%d, rows=%zu) with LF_NO_TOK48=1. Rebuild with --define=LF_NO_TOK48=0\n",
          what, n, rows);
  lfExit(1);
}
namespace tk90 {
inline bool use(int n, size_t rows) {
  static const bool on = hopperKernels();
  return on && n >= 64 && rows * n < ((size_t)1 << 24);
}
inline void run(const half*, const half*, int, half*, int n, int, size_t rows, float, const float* = nullptr) {
  unexpectedTok48("tk90::run", n, rows);
}
}  // namespace tk90
namespace diffattn80 {
inline bool tryRun(const half*, const half*, int, half*, int n, int, size_t rows, float, const float* = nullptr) {
  unexpectedTok48("diffattn80::tryRun", n, rows);
}
}  // namespace diffattn80
#endif
// the register-staged form (see flashGridHalf's REG) where the device has no cp.async - before Ampere, a T4
inline bool flashRegStaged() { return ccMajor() < 8; }
// several GPUs on a sharded pair (the diffusion transformer's token attention): this rank's queries [FLASH_QLO,
// FLASH_QHI), its bias planes FLASH_BIAS_ROWS rows from query FLASH_QLO; 0 - every query, the whole bias
inline LF_TLS int FLASH_QLO = 0, FLASH_QHI = 0, FLASH_BIAS_ROWS = 0;
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86) && defined(LF_AF3_MAIN_TU)
#if LF_FG2R_L2_SM86_AUTO
inline LF_TLS bool fg2rl2Sm86Job = false;
#endif
// Use the same model decision for warmup, launch and overflow retry.
inline bool fg2rl2Sm86Ok(int cc) {
#if LF_FG2R_L2_SM86_AUTO
  if (!fg2rl2Sm86Job) return false;
#endif
  return fg2rl2::ST3_SM86 && cc == 86;
}
#endif
// Keep the first pass on its usual kernel. A retry must skip the regular
// A16 fallback too, even when another shape set the overflow flag.
inline bool fg2rl2Retry(int n) {
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86) && defined(LF_AF3_MAIN_TU)
  (void)n;
  if (fl90::PV_HACC_OFF) {
    const int cc = ccOf();
    return (LF_FG2R_L2_SM89 && cc == 89) || (LF_FG2R_L2_SM12 && (cc == 120 || cc == 121)) ||
           (LF_FG2R_L2_SM80 && cc == 80) || fg2rl2Sm86Ok(cc);
  }
#else
  (void)n;
#endif
  return false;
}
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86) && defined(LF_AF3_MAIN_TU)
inline LF_TLS int FG2RL2_STATE = -1;
inline bool fg2rl2Ready(int cc) {
  if (FG2RL2_STATE < 0) {
    if (capturingNow()) return false;
    FG2RL2_STATE = fg2rl2::ready(cc) ? 1 : 0;
  }
  return FG2RL2_STATE != 0;
}
#if LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
inline bool fg2rl2RR4Ready() {
#if LF_WIDE_F8_MODELS_SM12
  // Before the per-device cache: a previous eligible fold must not enable RR4 for this one.
  if (!mx8g12::jobF8Width) return false;
#endif
  if (ccOf() != 120 || !fitsSmem(fg2rl2::SMEM_RR4)) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  static LF_TLS int8_t state[64] = {};
  if (state[dev] == 0) {
    if (capturingNow()) return false;
    state[dev] = fg2rl2::readyRR4() ? 1 : -1;
  }
  return state[dev] > 0;
}
#endif
inline void fg2rl2Warm() {
  const int cc = ccOf();
  const bool sm86Ok = fg2rl2Sm86Ok(cc);
  if (!((LF_FG2R_L2_SM89 && cc == 89) || (LF_FG2R_L2_SM12 && cc == 120) || (LF_FG2R_L2_SM80 && cc == 80) || sm86Ok)) return;
  if (!capturingNow() && (flash2RA16() || (sm86Ok && LF_FA2_A16)) && fitsSmem(fg2rl2::SMEM) && fg2rl2Ready(cc)) {
    (void)fl90::pvOvfDev();
#if LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
    if (cc == 120) (void)fg2rl2RR4Ready();
#endif
  }
}
template <class OT, bool NOGATE = false>
bool flashGrid2RL2Sm12Try(const half* qkvg, const half* bias, int stride, OT* out,
                                 int n, int heads, size_t rows, float scale, const float* qBias,
                                 size_t rs, size_t ps, size_t ors, size_t ops, int sw) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) return false;
  else {
    const int cc = ccOf();
    const bool sm80Ok = (LF_FG2R_L2_SM80 && cc == 80);
    const bool sm86Ok = fg2rl2Sm86Ok(cc);
#if LF_CHERNOFF32_SEER && defined(LF_AF3_MAIN_TU)
    const bool ch32Ok = chernoff32_seer::canLaunch(n, heads, rows) && chernoff32_seer::supportedCc(cc) &&
                        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
                        (!qBias || ((uintptr_t)qBias & 3u) == 0);
#else
    constexpr bool ch32Ok = false;
#endif
    if (!((LF_FG2R_L2_SM12 && cc == 120) || (LF_FG2R_L2_SM89 && cc == 89) || sm80Ok || sm86Ok || ch32Ok) || rows == 0 || n <= 0 || heads <= 0 || heads > 65535 || stride < n || !bias || !qkvg || !out) return false;
    // Ada, sm_80 and sm_86 already gate on n; ch32Ok carries its own n >= MIN_N gate.
    if (!ch32Ok) {
      // Locked RTX 4090 (--no-fp8): L=400 -0.26%, L=600 +1.94%, L=800 +4.41%, L=1000 +4.65%, L=1400 +5.72%
      if (cc == 89 && n < 512) return false;
      if (sm80Ok && n < LF_FG2R_L2_SM80_MIN_N) return false;
      if (sm86Ok) {
        // Match the existing sm_86 caller contract. HOLD has no retry or
        // overflow slot, and cp.async / uint4 require aligned rows.
        if (n < LF_FG2R_L2_SM86_MIN_N || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
        if ((stride & 7) != 0 || ((rs | ps | ors | ops) & 7) != 0) return false;
        if (((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) return false;
        if (qBias && ((uintptr_t)qBias & 3u)) return false;
      }
      const size_t blks = (size_t)((n + fg2rl2::BQ - 1) / fg2rl2::BQ) * ((rows + fg2rl2::RR - 1) / fg2rl2::RR) * (size_t)heads;
      // Ada, sm_80 and sm_86 already gate on n. A short final chunk can fall below 256 CTAs
      // and switch kernels solely because the row budget changed.
      if (cc != 89 && !sm80Ok && !sm86Ok && blks < 256) return false;
    }
    if ((stride & 7) != 0 || ((rs | ps | ors | ops) & 7) != 0) return false;
    if (((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) return false;
#if LF_CHERNOFF32_SEER && defined(LF_AF3_MAIN_TU)
    if (ch32Ok && fitsSmem(chernoff32_seer::SMEM) && chernoff32_seer::ready(cc, capturingNow())) {
      unsigned* chOvf = fl90::pvOvfSlot();
      if (!chOvf && !capturingNow()) chOvf = fl90::pvOvfDev();
      if (chOvf) {
        fl90::PV_HACC_USED = true;
#if LF_DEAD_QK_HEADS
        const int runHeads = deadqk::activeHeads(heads);
#else
        const int runHeads = heads;
#endif
        bool chLaunched = false;
        if constexpr (std::is_same_v<OT, half>)
          chLaunched = chernoff32_seer::launchHalf(NOGATE, qkvg, bias, stride, out, n, heads, runHeads, scale, qBias,
                                                   rows, rs, ps, ors, ops, sw, chOvf, STREAM);
        else
          chLaunched = chernoff32_seer::launchBf16(qkvg, bias, stride, out, n, heads, runHeads, scale, qBias,
                                                   rows, rs, ps, ors, ops, sw, chOvf, STREAM);
        CK(cudaGetLastError());
        if (chLaunched) return true;
      }
    }
    if (!((LF_FG2R_L2_SM12 && cc == 120) || (LF_FG2R_L2_SM89 && cc == 89) || sm80Ok || sm86Ok)) return false;
    if (cc == 89 && n < 512) return false;
    if (sm80Ok && n < LF_FG2R_L2_SM80_MIN_N) return false;
    if (sm86Ok && (n < LF_FG2R_L2_SM86_MIN_N || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || (qBias && ((uintptr_t)qBias & 3u)))) return false;
    {
      const size_t blks = (size_t)((n + fg2rl2::BQ - 1) / fg2rl2::BQ) * ((rows + fg2rl2::RR - 1) / fg2rl2::RR) * (size_t)heads;
      if (cc != 89 && !sm80Ok && !sm86Ok && blks < 256) return false;
    }
#endif
#if LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
    const bool useRR4 = (cc == 120 && n >= LF_FG2RL2_RR4_MIN_N &&
                         ((size_t)((n + fg2rl2::BQ - 1) / fg2rl2::BQ) *
                          ((rows + fg2rl2::RR4 - 1) / fg2rl2::RR4) * (size_t)heads) >= (size_t)5 * (size_t)gemm16Sms() &&
                         fg2rl2RR4Ready());
    if (!useRR4 && (!fitsSmem(fg2rl2::SMEM) || !fg2rl2Ready(cc))) return false;
#else
    if (!fitsSmem(fg2rl2::SMEM) || !fg2rl2Ready(cc)) return false;
#endif
    unsigned* ovf = nullptr;
    if (!fl90::PV_HACC_HOLD) {
      ovf = fl90::pvOvfSlot();
      if (!ovf) {
        if (capturingNow()) return false;
        ovf = fl90::pvOvfDev();
      }
      fl90::PV_HACC_USED = true;
    }
#if LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
    if (useRR4) {
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
      const int runHeads = deadqk::activeHeads(heads);
      if (runHeads < heads) {
        if constexpr (std::is_same_v<OT, half>)
          fg2rl2::launchHalfRR4Live(NOGATE, qkvg, bias, stride, out, n, heads, runHeads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
        else
          fg2rl2::launchBf16RR4Live(qkvg, bias, stride, out, n, heads, runHeads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
        CK(cudaGetLastError());
        return true;
      }
#endif
      if constexpr (std::is_same_v<OT, half>)
        fg2rl2::launchHalfRR4(NOGATE, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
      else
        fg2rl2::launchBf16RR4(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
      CK(cudaGetLastError());
      return true;
    }
#endif
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
    {
      const int runHeads = deadqk::activeHeads(heads);
      if (runHeads < heads) {
        if constexpr (std::is_same_v<OT, half>)
          fg2rl2::launchHalfLive(NOGATE, qkvg, bias, stride, out, n, heads, runHeads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
        else
          fg2rl2::launchBf16Live(qkvg, bias, stride, out, n, heads, runHeads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
        CK(cudaGetLastError());
        return true;
      }
    }
#endif
#if LF_SEER_SM89 && LF_SEER_SM89_WIDE && LF_FG2R_L2_SM89 && defined(LF_AF3_MAIN_TU)
    if (cc == 89 && !qBias && seer_sm89::canLaunch(n, heads, rows)) {
      if (seer_sm89::meta().wideReady) {
        int T64 = 0;
        const uint64_t* mask = seer_sm89::buildMaskF16(qkvg, bias, stride, n, heads, rows, scale, qBias, rs, ps, STREAM, T64);
        if (mask) {
          if constexpr (std::is_same_v<OT, half>)
            fg2rl2::launchHalfSparse(NOGATE, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, mask, T64, STREAM);
          else
            fg2rl2::launchBf16Sparse(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, mask, T64, STREAM);
          CK(cudaGetLastError());
          return true;
        }
      }
    }
#endif
    if constexpr (std::is_same_v<OT, half>)
      fg2rl2::launchHalf(NOGATE, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
    else
      fg2rl2::launchBf16(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
    CK(cudaGetLastError());
    return true;
  }
}
#endif
#if LF_FG2R_SM86 && defined(LF_AF3_MAIN_TU)
template <class OT>
inline bool flashGrid2RSm86Try(const half* qkvg, const half* bias, int stride, OT* out,
                               int n, int heads, size_t rows, float scale, const float* qBias,
                               size_t rs, size_t ps, size_t ors, size_t ops, int sw) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) return false;
  else {
    if (ccOf() != 86 || rows == 0 || n <= 0 || heads <= 0 || heads > 65535 || stride < n || !bias || !qkvg || !out)
      return false;
    if ((stride & 7) != 0 || ((rs | ps | ors | ops) & 7) != 0) return false;
    if (((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) return false;
    if (qBias && ((uintptr_t)qBias & 3u)) return false;
    if (!fitsSmem(fg2r86::SMEM)) return false;
    if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || !fg2r86::ready(capturingNow())) return false;
    unsigned* const ovf = fl90::pvOvfDev();      // (allocated at the model's load: af3.cu)
    if (!ovf) return false;
    fl90::PV_HACC_USED = true;
#if LF_FG2R_QK16 && LF_FG2R_SM86 && !defined(LF_BUILD_NO_SM86) && !defined(LF_SCRATCH_PROOF)
    const auto& ws = fg2r86_qk16::work;
    if (ws.base && n == ws.n && heads == ws.heads && !SCRATCH_NS && !SCRATCH_TALLY && STREAM == ws.stream) {
      bool done;
      if constexpr (std::is_same_v<OT, half>)
        done = fg2r86_qk16::tryLaunchHalf(qkvg, bias, stride, out, n, heads, scale, qBias, rows,
                                           rs, ps, ors, ops, sw, ovf, STREAM, ws);
      else
        done = fg2r86_qk16::tryLaunchBf16(qkvg, bias, stride, out, n, heads, scale, qBias, rows,
                                           rs, ps, ors, ops, sw, ovf, STREAM, ws);
      if (done) { CK(cudaGetLastError()); return true; }
    }
#endif
#if LF_FG2R_PVSKIP
    if constexpr (std::is_same_v<OT, half>)
      fg2r86::launchHalf(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM, sparseAllowed());
    else
      fg2r86::launchBf16(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM, sparseAllowed());
#else
    if constexpr (std::is_same_v<OT, half>)
      fg2r86::launchHalf(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
    else
      fg2r86::launchBf16(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
#endif
    CK(cudaGetLastError());
    return true;
  }
}
#endif
template <int D, int WARPS, int BK = FA_BK, bool REG = false,
          int MINB = (D == 48 && WARPS == 4 && BK == 48 && !REG) ? 4 : 1>
LF_ONCE_T void flashGridHalfRun(const half* qkvg, const half* bias, int stride, const float* mask, half* out,
                      int n, int heads, size_t r0, size_t rows, bool tr, float scale, const float* qBias)
#if LF_BODY_T
{
  if (const size_t per = 65535 / heads; rows > per) {     // (grid.y stops at 65,535, as in flashGrid2RRun)
#if LF_ROWCOL8
    if (fl90::E8_BUF_ONLY) { fprintf(stderr, "flashGrid: e8BufOnly reached row-sliced fallback (n=%d, rows=%zu)\n", n, rows); lfExit(1); }
#endif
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
#if LF_ROWCOL8
    if (fl90::E8_BUF_ONLY) { fprintf(stderr, "flashGrid: e8BufOnly reached masked fallback (n=%d)\n", n); lfExit(1); }
#endif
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
#if LF_ROWCOL8
    if (fl90::E8_BUF_ONLY) {
      fprintf(stderr, "flashGrid: e8BufOnly reached non-flash90 fallback (n=%d, rows=%zu)\n", n, rows);
      lfExit(1);
    }
#endif
    if (fl90::GATE_OUT.in && fl90::GATE_OUT.vScale != 1.f) {
      fprintf(stderr, "flashGrid: scaled V (%g) reached non-flash90 fallback (n=%d, rows=%zu)\n", fl90::GATE_OUT.vScale, n, rows);
      lfExit(1);
    }
    // (AF3's family: the f16-accumulator form where an SM holds four of its blocks, or natively on sm_120/sm_121 - flashGrid2RDirect's note)
    if constexpr (!LF_ACC16) {
#if LF_FG2R_L2_SM86 && defined(LF_AF3_MAIN_TU)
      if (LF_FA2_A16 && fg2rl2Sm86Ok(ccOf()) && !fg2rl2Retry(n)) {
        const size_t W = (size_t)heads * D;
        if (flashGrid2RL2Sm12Try<half, false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                              (size_t)n * 4 * W, 4 * W, (size_t)n * W, W, n >= 3500 ? 4 : FA2_SW_SMALL))
          return;
      }
#endif
#if LF_FG2R_SM86 && defined(LF_AF3_MAIN_TU)
      if (LF_FA2_A16) {
        const size_t W = (size_t)heads * D;
        if (flashGrid2RSm86Try<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                     (size_t)n * 4 * W, 4 * W, (size_t)n * W, W, n >= 3500 ? 4 : FA2_SW_SMALL))
          return;
      }
#endif
      if (flash2RA16() && !fg2rl2Retry(n)) {
#if LF_TRIATTN_CROSSQK_SM80 && (LF_TRIATTN_CROSSQK_SM89 || LF_TRIATTN_CROSSQK_SM120)
        if constexpr (D == 32) {
          const size_t W = (size_t)heads * D;
          if (ccOf() != 80 && crossqk_sm80::run32<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                                        (size_t)n * 4 * W, 4 * W, (size_t)n * W, W))
            return;
        }
#endif
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86) && defined(LF_AF3_MAIN_TU)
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
#if LF_ROWCOL8
  if (fl90::E8_BUF_ONLY) { fprintf(stderr, "flashGrid: e8BufOnly reached flashGridHalf fallback (n=%d, D=%d)\n", n, D); lfExit(1); }
#endif
  setFlashSmem<D, WARPS, false, BK, REG, MINB>();
  flashGridHalf<D, WARPS, false, BK, REG, MINB><<<grid, 32 * WARPS, bytes, STREAM>>>(
    qkvg, bias, stride, mask, out, n, heads, r0, tr, scale, qBias, 0, 0, 0, 0, FLASH_QLO, FLASH_QHI, FLASH_BIAS_ROWS);
}
#else
;
#endif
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
#ifndef LF_TOK_WIDE12_HI_SM12
#define LF_TOK_WIDE12_HI_SM12 0
#endif
#if LF_TOK_WIDE12_HI_SM12 != 0 && LF_TOK_WIDE12_HI_SM12 != 1
#error "LF_TOK_WIDE12_HI_SM12 must be 0 or 1"
#endif
// One row and 16 heads on 188-SM Blackwell (OSYDEN #2073). Starting at 769 tokens
// raises the grid from 96 to 112 blocks. The 75% option admits 144 at 1,025.
#ifndef LF_TOK_WIDE12_PRO188_SM12
#define LF_TOK_WIDE12_PRO188_SM12 0
#endif
#if LF_TOK_WIDE12_PRO188_SM12 != 0 && LF_TOK_WIDE12_PRO188_SM12 != 1
#error "LF_TOK_WIDE12_PRO188_SM12 must be 0 or 1"
#endif
#ifndef LF_FG2R48_R1_SM12
#define LF_FG2R48_R1_SM12 0
#endif
#if LF_FG2R48_R1_SM12 != 0 && LF_FG2R48_R1_SM12 != 1
#error "LF_FG2R48_R1_SM12 must be 0 or 1"
#endif
#if !LF_NO_TOK48
#include "tokpack12.cuh"
template <bool OUT8>
bool tokWide12(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
#if LF_TOK_PACK12
  if (tokpack12::use<OUT8>(n, stride, rows * heads)) { tokpack12::launch<OUT8>(qkvg, bias, stride, out, n, heads, rows, scale, qBias); return true; }
#endif
#if LF_TOK_WIDE12
  constexpr int bytes = 2 * faStage<48, 8, 48, false>();
  static_assert(2 * (bytes + 1024) <= 100 << 10, "two blocks an SM");
  const size_t sms = gemm16Sms();
  // On Ada, widen short FP8 output tiles only when both halves of each block have queries.
  // With three 64-query tiles the last block can be half idle even if the grid takes fewer waves.
  const int cc = ccOf();
  const bool ada = cc == 89 && OUT8 && n < 256 && (n + 63) / 64 % 2 == 0;
  if (n > 1100 || rows * heads > 65535) return false;
  const bool hi12 = LF_TOK_WIDE12_HI_SM12 && cc == 120 && sms >= 114 && rows == 1 && n >= 768 &&
                    (size_t)((n + 127) / 128) * (size_t)heads * 4u >= sms * 3u;
  const bool pro188 = LF_TOK_WIDE12_PRO188_SM12 && cc == 120 && sms == 188 && rows == 1 && heads == 16 && n >= 769;
  const bool hiAny = hi12 || pro188;
  if (!ada && !hiAny && !((cc == 120 || cc == 121) && sms < 114)) return false;
  auto waves = [&](int q) { return ((size_t)((n + q - 1) / q) * rows * heads + 2 * sms - 1) / (2 * sms); };
  if (!hiAny && waves(128) >= waves(64)) return false;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((flashGridHalf<48, 8, false, 48, false, 2, false, OUT8>), bytes); attr = true; }
  flashGridHalf<48, 8, false, 48, false, 2, false, OUT8><<<dim3((n + 127) / 128, (unsigned)(rows * heads)), 256, bytes, STREAM>>>(
    qkvg, bias, stride, nullptr, out, n, heads, 0, false, scale, qBias, 0, 0, 0, 0, 0, 0, 0);
  return true;
#else
  return false;
#endif
}
#else
template <bool OUT8>
bool tokWide12(const half*, const half*, int, half*, int n, int, size_t rows, float, const float*) {
  unexpectedTok48("tokWide12", n, rows);
}
#endif
#include "fg2r48l2.h"
#if LF_FG2R48_L2_SM12 && defined(LF_AF3_MAIN_TU)
#if LF_CHAI_DIFF_SM12
inline LF_TLS int FG2R48_QKVONLY_READY = -1;
inline LF_TLS unsigned* FG2R48_QKVONLY_OVF = nullptr;
#if LF_TOK_PACK12
inline LF_TLS int FG2R48_QKVONLY_PACK = -1;
#endif
#endif
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
inline LF_TLS bool FG2R48_BIAS_E8 = false;
inline LF_TLS bool FG2R48_BIAS_E8_RAN = false;
inline LF_TLS int FG2R48_E8_READY = -1;
inline LF_TLS unsigned* FG2R48_E8_OVF = nullptr;
#if LF_TOK_PACK12
inline LF_TLS int FG2R48_E8_PACK = -1;
#endif
#endif
template <class OT, bool QKV_ONLY = false>
bool flashGrid2R48L2Sm12Try(const half* qkvg, const half* bias, int stride, OT* out,
                                   int n, int heads, size_t rows, float scale, const float* qBias
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
                                   , bool biasE8 = false
#endif
                                   ) {
  if constexpr ((!std::is_same_v<OT, uint8_t> && !std::is_same_v<OT, half>) ||
                (QKV_ONLY && (!LF_CHAI_DIFF_SM12 || !std::is_same_v<OT, half>))) {
    return false;
  } else {
    const int cc = ccOf();
#if LF_FG2R48_L2_SM8X && FG2R48L2_SM8X_HOST
    // Retain the FP32-score paths and their smaller stages below the two-tile crossover.
    const bool ampere = std::is_same_v<OT, half> &&
                        (((LF_FG2R48_L2_SM8X & 1) && (cc == 86 || cc == 87)) || ((LF_FG2R48_L2_SM8X & 2) && cc == 80)) &&
                        n >= tok2rMinFor(rows) && n <= INT32_MAX - (fg2r48l2::BQ - 1) &&
                        fitsSmem(2 * fa2Stage<48, 4, 48, 2, 1>());
    if ((!ampere && cc != 120 && cc != 121 && !(LF_FG2R48_L2_SM89 && !QKV_ONLY && cc == 89)) || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
#else
#line 5271
    if ((cc != 120 && cc != 121 && !(LF_FG2R48_L2_SM89 && !QKV_ONLY && cc == 89)) || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
#endif
#line 5272
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
    if (biasE8 && (QKV_ONLY || cc != 89)) return false;
#endif
    if (!qkvg || !bias || !out || n < 256 || n > INT32_MAX - (fg2r48l2::BQ - 1) || heads <= 0 || heads > 65535 || rows == 0 || stride < n) return false;
    const size_t sms = (size_t)gemm16Sms();
    const size_t blks = (size_t)((n + fg2r48l2::BQ - 1) / fg2r48l2::BQ) * rows * (size_t)heads;
    const bool r1Ok = LF_FG2R48_R1_SM12 && cc == 120 && sms > 0 && rows == 1 && n >= 700 && blks * 4u >= sms * 3u;
    if (!r1Ok && blks < sms) return false;
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
    if ((stride & (biasE8 ? 15 : 7)) != 0) return false;
#else
    if ((stride & 7) != 0) return false;
#endif
    if (((uintptr_t)qkvg | (uintptr_t)bias) & 15u) return false;
    if constexpr (std::is_same_v<OT, uint8_t>) {
      if ((uintptr_t)out & 7u) return false;
    } else {
      if ((uintptr_t)out & 15u) return false;
    }
    if (qBias && ((uintptr_t)qBias & 3u)) return false;
    if (!fitsSmem(fg2r48l2::SMEM)) return false;
#if LF_FG2R48_L2_SM8X && FG2R48L2_SM8X_HOST
    // Ampere uses eight warps, FP32 P*V and no packing, including under --approx.
    if constexpr (std::is_same_v<OT, half>) {
      if (ampere) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
        static LF_TLS int8_t state[64] = {};
        if (!state[dev]) {
          if (capturingNow()) return false;
#if LF_CHAI_DIFF_SM12
          const bool ok = QKV_ONLY ? fg2r48l2::readyQkvOnly(cc) : fg2r48l2::ready(cc);
#else
          const bool ok = fg2r48l2::ready(cc);
#endif
          state[dev] = ok ? 1 : -1;
        }
        if (state[dev] < 0) return false;
        // Like the FP32 two-tile fallback, this path owns no half-accumulator retry flag.
        fg2r48l2::launchHalfSm8x(QKV_ONLY, qkvg, bias, stride, out, n, heads, scale, qBias, rows, STREAM);
        return true;
      }
    }
#endif
#line 5292
    const bool useA16 = lfmath::allowApprox() &&
                        ((cc == 120 && ((LF_FG2R48_L2_SM12 == 1 && sms <= 176) || LF_FG2R48_L2_SM12 == 3)) ||
                         (LF_FG2R48_L2_SM89 && LF_HACC_SM89 && haccAllowed() && cc == 89 && sms <= 128 &&
                          (LF_FG2R48_L2_SM12 == 1 || LF_FG2R48_L2_SM12 == 3)));
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
    if (biasE8) {
      // Unified capture-safe readiness path (never gated by per-instantiation state/ovf statics).
      if (FG2R48_E8_READY < 0) {
        if (capturingNow()) return false;
        const bool rdy = fg2r48l2::readyE8(cc);
        if (rdy) FG2R48_E8_OVF = fl90::pvOvfDev();
        FG2R48_E8_READY = (rdy && FG2R48_E8_OVF != nullptr) ? 1 : 0;
#if LF_TOK_PACK12
        if (FG2R48_E8_READY > 0 && LF_TOK_PACK_SM89 && sms < 150)
          FG2R48_E8_PACK = fg2r48l2::readyPackE8(cc) ? 1 : 0;
#endif
      }
      if (FG2R48_E8_READY <= 0 || !FG2R48_E8_OVF) return false;
      fl90::PV_HACC_USED = true;
      const uint8_t* biasPtr8 = reinterpret_cast<const uint8_t*>(bias);
#if LF_TOK_PACK12
      const bool packCard = LF_TOK_PACK_SM89 && cc == 89 && sms < 150;
      if (packCard && FG2R48_E8_PACK < 0 && !capturingNow())
        FG2R48_E8_PACK = fg2r48l2::readyPackE8(cc) ? 1 : 0;
      const size_t pairs = rows * (size_t)heads, packed = fg2r48l2::packBlocks(n, pairs);
      // Keep existing A16 PACK wins on ties, but skip PACK when three ordinary E8 blocks per SM save a wave.
      const size_t packWaves = (packed + 2 * sms - 1) / (2 * sms);
      if (packCard && FG2R48_E8_PACK > 0 && packWaves < (blks + 2 * sms - 1) / (2 * sms) &&
          (!useA16 || packWaves <= (blks + 3 * sms - 1) / (3 * sms))) {
        fg2r48l2::launchPackE8<OT>(useA16, qkvg, biasPtr8, stride, out, n, heads, scale, qBias, rows, FG2R48_E8_OVF, STREAM);
        FG2R48_BIAS_E8_RAN = true;
        return true;
      }
#endif
      if constexpr (std::is_same_v<OT, uint8_t>) {
        fg2r48l2::launchOut8E8(useA16, qkvg, biasPtr8, stride, out, n, heads, scale, qBias, rows, FG2R48_E8_OVF, STREAM);
      } else {
        fg2r48l2::launchHalfE8(useA16, qkvg, biasPtr8, stride, out, n, heads, scale, qBias, rows, FG2R48_E8_OVF, STREAM);
      }
      FG2R48_BIAS_E8_RAN = true;
      return true;
    }
#endif
#if LF_CHAI_DIFF_SM12
    if constexpr (QKV_ONLY) {
      if (FG2R48_QKVONLY_READY < 0) {
        if (capturingNow()) return false;
        const bool rdy = fg2r48l2::readyQkvOnly(cc);
        if (rdy) FG2R48_QKVONLY_OVF = fl90::pvOvfDev();
        FG2R48_QKVONLY_READY = (rdy && FG2R48_QKVONLY_OVF != nullptr) ? 1 : 0;
      }
      if (FG2R48_QKVONLY_READY <= 0 || !FG2R48_QKVONLY_OVF) return false;
      fl90::PV_HACC_USED = true;
#if LF_TOK_PACK12
      const bool packCard = (cc == 120 && (sms < 114 || (LF_TOK_PACK12_HI_SM12 && sms >= 170))) || (cc == 121 && sms < 114);
      if (packCard && FG2R48_QKVONLY_PACK < 0 && !capturingNow())
        FG2R48_QKVONLY_PACK = fg2r48l2::readyPackQkvOnly(cc) ? 1 : 0;
      const size_t pairs = rows * (size_t)heads, packed = fg2r48l2::packBlocks(n, pairs);
      if (packCard && FG2R48_QKVONLY_PACK > 0 && (packed + 2 * sms - 1) / (2 * sms) < (blks + 2 * sms - 1) / (2 * sms)) {
        fg2r48l2::launchPackHalfQkvOnly(useA16, qkvg, bias, stride, out, n, heads, scale, qBias, rows, FG2R48_QKVONLY_OVF, STREAM);
        return true;
      }
#endif
      fg2r48l2::launchHalfQkvOnly(useA16, qkvg, bias, stride, out, n, heads, scale, qBias, rows, FG2R48_QKVONLY_OVF, STREAM);
      return true;
    }
#endif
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
    fl90::PV_HACC_USED = true;
#if LF_TOK_PACK12
    static LF_TLS int pack = -1;      // (the packed form where it takes fewer waves: tokpack12.cuh; two blocks an SM, both)
    const bool packCard = (cc == 120 && (sms < 114 || (LF_TOK_PACK12_HI_SM12 && sms >= 170))) || (cc == 121 && sms < 114) || (LF_TOK_PACK_SM89 && cc == 89 && sms < 150);
    if (packCard && pack < 0 && !capturingNow()) pack = fg2r48l2::readyPack(cc);
    const size_t pairs = rows * (size_t)heads, packed = fg2r48l2::packBlocks(n, pairs);
    if (packCard && pack > 0 && (packed + 2 * sms - 1) / (2 * sms) < (blks + 2 * sms - 1) / (2 * sms)) {
      fg2r48l2::launchPack<OT>(useA16, qkvg, bias, stride, out, n, heads, scale, qBias, rows, ovf, STREAM);
      return true;
    }
#endif
    if constexpr (std::is_same_v<OT, uint8_t>) {
      fg2r48l2::launchOut8(useA16, qkvg, bias, stride, out, n, heads, scale, qBias, rows, ovf, STREAM);
    } else {
      fg2r48l2::launchHalf(useA16, qkvg, bias, stride, out, n, heads, scale, qBias, rows, ovf, STREAM);
    }
    return true;
  }
}
#if LF_CHAI_DIFF_SM12
inline bool flashGrid2R48L2Sm12QkvOnlyReady(const half* qkv, const half* bias, int stride, const half* out,
                                            int n, int heads, size_t rows, const float* qBias) {
  const int cc = ccOf();
  if ((cc != 120 && cc != 121) || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!qkv || !bias || !out || n < 256 || heads <= 0 || heads > 65535 || rows == 0 || stride < n) return false;
  const size_t sms = (size_t)gemm16Sms();
  const size_t blks = (size_t)((n + fg2r48l2::BQ - 1) / fg2r48l2::BQ) * rows * (size_t)heads;
  if (blks < sms || (stride & 7) != 0) return false;
  if (((uintptr_t)qkv | (uintptr_t)bias | (uintptr_t)out) & 15u) return false;
  if (qBias && ((uintptr_t)qBias & 3u)) return false;
  if (!fitsSmem(fg2r48l2::SMEM)) return false;
  if (FG2R48_QKVONLY_READY < 0) {
    if (capturingNow()) return false;
    const bool rdy = fg2r48l2::readyQkvOnly(cc);
    if (rdy) FG2R48_QKVONLY_OVF = fl90::pvOvfDev();
    FG2R48_QKVONLY_READY = (rdy && FG2R48_QKVONLY_OVF != nullptr) ? 1 : 0;
  }
  if (FG2R48_QKVONLY_READY <= 0 || !FG2R48_QKVONLY_OVF) return false;
#if LF_TOK_PACK12
  const bool packCard = (cc == 120 && (sms < 114 || (LF_TOK_PACK12_HI_SM12 && sms >= 170))) || (cc == 121 && sms < 114);
  if (packCard && FG2R48_QKVONLY_PACK < 0 && !capturingNow())
    FG2R48_QKVONLY_PACK = fg2r48l2::readyPackQkvOnly(cc) ? 1 : 0;
#endif
  return true;
}
#endif
#endif
inline void flashGridHalfOut8(const half* qkvg, const half* bias, int stride, uint8_t* out8,
                              int n, int heads, size_t rows, float scale, const float* qBias
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM12 && LF_FG2R48_L2_SM89 && defined(LF_AF3_MAIN_TU)
                              , bool biasE8 = false
#endif
                              ) {
#if LF_NO_TOK48
  (void)qkvg; (void)bias; (void)stride; (void)out8; (void)heads; (void)scale; (void)qBias;
  unexpectedTok48("flashGridHalfOut8", n, rows);
#else
#if LF_FG2R48_L2_SM12 && defined(LF_AF3_MAIN_TU)
  if (flashGrid2R48L2Sm12Try<uint8_t>(qkvg, bias, stride, out8, n, heads, rows, scale, qBias
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
                                      , biasE8
#endif
                                      )) return;
#endif
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM12 && LF_FG2R48_L2_SM89 && defined(LF_AF3_MAIN_TU)
  if (biasE8) {
    fprintf(stderr, "flashGridHalfOut8: E4M3 bias was not consumed\n");
    lfExit(1);
  }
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
#endif
}
template <int D, int WARPS, int BK = FA_BK>
void flashGridHalfAt(const half* qkvg, const half* bias, int stride, const float* mask, half* out,
                     int n, int heads, size_t r0, size_t rows, bool tr, float scale, const float* qBias) {
  if (flashRegStaged()) {
    // __launch_bounds__ is architecture-agnostic: a bound added for Volta's m8 phase would cap an A100's registers
    // just the same, on a card where none of that phase runs. So the third block an SM is asked for only where the
    // m8 phase is actually taken (m8Runnable()), and every other card keeps the bound it shipped with. The one cost
    // is that both instantiations exist on every architecture; the bound-1 one is the only one reachable off Volta.
    if constexpr (D == 16) {
      if (m8Runnable()) flashGridHalfRun<D, WARPS, BK, true, 3>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
      else flashGridHalfRun<D, WARPS, BK, true, 1>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
    } else
      flashGridHalfRun<D, WARPS, BK, true>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
  }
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
    if (flash2RA16() && !fg2rl2Retry(n)) {
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86) && defined(LF_AF3_MAIN_TU)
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
#if LF_FG2R64_L2_SM12 == 1 || LF_FG2R64_L2_SM12 == 2
inline LF_TLS int JOB_HEADS = 0;
#endif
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
#if LF_FG2R64_L2_SM12 != 3
    if (!fg2r64l2::JOB_HEADS || heads != fg2r64l2::JOB_HEADS) return false;
#endif
#if LF_FG2R64_L2_SM12 == 1
    if (n < fg2r64l2::CHAI_MIN_TOKENS) return false;
#endif
    const int cc = ccOf();
    if ((cc != 120 && cc != 121) || rows < 16 || n <= 0 || heads <= 0 || heads > 65535 || !bias || !qkvg || !out)
      return false;
    if (fg2r64l2::IN_CONF_HEAD || !lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
    const bool useE8 = fp8Attn();
    // A request for 8-bit arithmetic can still load a binary without it.
    if (!useE8 && !(LF_FG2R64_L2_SM12 == 3 && LF_FA2_A16)) return false;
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
#include "fg2r64_ada.h"
#if LF_FG2R64_ADA && defined(LF_AF3_MAIN_TU)
namespace fg2r64_ada {
inline LF_TLS bool IN_CONF_HEAD = false;
inline LF_TLS unsigned* OVF_DEV = nullptr;
struct Conf16Scope {
  bool was;
  Conf16Scope() : was(IN_CONF_HEAD) { IN_CONF_HEAD = true; }
  ~Conf16Scope() { IN_CONF_HEAD = was; }
};
}  // namespace fg2r64_ada
template <class OT>
inline bool flashGrid2R64AdaTry(const half* qkvg, const half* bias, int stride, OT* out,
                                int n, int heads, size_t rows, float scale, const float* qBias,
                                size_t rs, size_t ps, size_t ors, size_t ops) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) return false;
  else {
#if LF_FG2R64_ADA_SM8X
    const int cc = ccOf();
    const bool ccOk = cc == 89 || ((LF_FG2R64_ADA_SM8X & 1) && (cc == 86 || cc == 87)) ||
                      ((LF_FG2R64_ADA_SM8X & 2) && cc == 80);
    if (!ccOk || rows < 16 || n <= 0 || heads <= 0 || heads > 65535 || stride < n || !bias || !qkvg || !out)
      return false;
#else
    if (ccOf() != 89 || rows < 16 || n <= 0 || heads <= 0 || heads > 65535 || stride < n || !bias || !qkvg || !out)
      return false;
#endif
#line 5520
    if ((stride & 7) != 0 || ((rs | ps | ors | ops) & 7) != 0) return false;
    if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) return false;
    if (qBias && (((uintptr_t)qBias & 3u) != 0)) return false;
    const bool cap = capturingNow();
    const int mask = fg2r64_ada::readyMask(cap);
    if (!mask) return false;
    if (!fg2r64_ada::OVF_DEV && !cap) fg2r64_ada::OVF_DEV = fl90::pvOvfDev();
    const bool approxOk = !fg2r64_ada::IN_CONF_HEAD && lfmath::allowApprox() &&
                          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && fg2r64_ada::OVF_DEV != nullptr;
    fg2r64_ada::Mode mode = fg2r64_ada::MODE_F32;
    unsigned* ovf = nullptr;
    if (LF_FG2R64_ADA_E8 && (mask & 4) && approxOk && fp8Attn() &&
        n >= LF_FG2R64_ADA_E8_MIN && fitsSmem(fg2r64_ada::E8_SMEM)) {
      mode = fg2r64_ada::MODE_E8;
      ovf = fg2r64_ada::OVF_DEV;
      fl90::PV_HACC_USED = true;
    } else if (LF_FG2R64_ADA_A16 && (mask & 2) && approxOk && LF_FA2_A16 && fitsSmem(fg2r64_ada::A16_SMEM)) {
      mode = fg2r64_ada::MODE_A16;
      ovf = fg2r64_ada::OVF_DEV;
      fl90::PV_HACC_USED = true;
    } else if ((mask & 1) && fitsSmem(fg2r64_ada::F32_SMEM)) {
      mode = fg2r64_ada::MODE_F32;
    } else {
      return false;
    }
    const int sw = (n >= 3500) ? 4 : ((n <= 700 && heads > 1) ? -1 : 0);
    if constexpr (std::is_same_v<OT, half>)
      fg2r64_ada::launchHalf(mode, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
    else
      fg2r64_ada::launchBf16(mode, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, ovf, STREAM);
    CK(cudaGetLastError());
    return true;
  }
}
#endif
#include "fg2r64_sm12.h"
#if LF_FG2R64_SM12 && defined(LF_AF3_MAIN_TU)
template <class OT>
inline bool flashGrid2R64Sm12Try(const half* qkvg, const half* bias, int stride, OT* out,
                                 int n, int heads, size_t rows, float scale, const float* qBias,
                                 size_t rs, size_t ps, size_t ors, size_t ops,
                                 bool spec, bool allowBk32) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) {
    return false;
  } else {
    const int cc = ccOf();
    size_t minRows = 16;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
    // The compact BK32 grid has one y block per (row, head). It must consume
    // even a single trailing row. A full-width reader would use the wrong pitch.
    if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
      if (fl90::QK32_COMPACT_WRITTEN) minRows = 1;
    }
#endif
    if ((cc != 120 && cc != 121) || rows < minRows || n <= 0 || heads <= 0 || heads > 65535 || stride < n || !bias || !qkvg || !out) {
      return false;
    }
    if ((stride & 7) != 0 || ((rs | ps | ors | ops) & 7) != 0) { return false; }
    if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) { return false; }
    if (qBias && (((uintptr_t)qBias & 3u) != 0)) { return false; }
    const size_t needSmem = (spec && allowBk32 && n >= fg2r64_sm12::BK32_MIN_N) ? fg2r64_sm12::BK32_SMEM : fg2r64_sm12::BK48_SMEM;
    if (!fitsSmem(needSmem) || !fg2r64_sm12::ready(capturingNow())) { return false; }
    const int sw = (n >= 3500) ? 4 : FA2_SW_SMALL;
    if constexpr (std::is_same_v<OT, half>) {
      fg2r64_sm12::launchHalf(spec, allowBk32, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, STREAM);
    } else {
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
      if (fl90::QK32_COMPACT_WRITTEN) {
        if (!allowBk32 || n < fg2r64_sm12::BK32_MIN_N || heads != 4 || rows * (size_t)heads > 65535u ||
            (((rs / 4u) * 3u | (ps / 4u) * 3u) & 7u) != 0)
          return false;
        fg2r64_sm12::launchBf16Qk32Compact(allowBk32, qkvg, bias, stride, out, n, heads, scale, qBias,
                                           rows, (rs / 4) * 3, (ps / 4) * 3, ors, ops, sw, STREAM);
      } else if (fl90::QK32_ATTN && allowBk32 && n >= fg2r64_sm12::BK32_MIN_N && rows * (size_t)heads <= 65535u) {
        fg2r64_sm12::launchBf16Qk32(allowBk32, qkvg, bias, stride, out, n, heads, scale, qBias,
                                    rows, rs, ps, ors, ops, sw, STREAM);
      } else {
        fg2r64_sm12::launchBf16(allowBk32, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, STREAM);
      }
#else
      fg2r64_sm12::launchBf16(allowBk32, qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, STREAM);
#endif
    }
    CK(cudaGetLastError());
    return true;
  }
}
#endif
#include "fg2r16_sm12.h"
#if LF_FG2R16_SM12 && defined(LF_AF3_MAIN_TU)
template <class OT>
inline bool flashGrid2R16Sm12Try(const half* qkvg, const half* bias, int stride, OT* out,
                                 int n, int heads, size_t rows, float scale, const float* qBias,
                                 size_t rs, size_t ps, size_t ors, size_t ops) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) {
    return false;
  } else {
    const int cc = ccOf();
    if ((cc != 120 && cc != 121) || rows < 32 || n <= 0 || heads <= 0 || heads > 65535 || stride < n || !bias || !qkvg || !out) {
      return false;
    }
    if ((stride & 7) != 0 || ((rs | ps | ors | ops) & 7u) != 0) { return false; }
    if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) { return false; }
    if (qBias && (((uintptr_t)qBias & 3u) != 0)) { return false; }
    const size_t needSmem = (n >= fg2r16_sm12::RR8_MIN_N && rows >= fg2r16_sm12::RR8_MIN_ROWS)
                            ? fg2r16_sm12::RR8_SMEM : fg2r16_sm12::RR4_SMEM;
    if (!fitsSmem(needSmem) || !fg2r16_sm12::ready(capturingNow())) { return false; }
    const int sw = (n >= 3500) ? 4 : FA2_SW_SMALL;
    bool launched = false;
    if constexpr (std::is_same_v<OT, half>) {
      launched = fg2r16_sm12::launchHalf(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, STREAM);
    } else {
      launched = fg2r16_sm12::launchBf16(qkvg, bias, stride, out, n, heads, scale, qBias, rows, rs, ps, ors, ops, sw, STREAM);
    }
    if (!launched) { return false; }
    CK(cudaGetLastError());
    return true;
  }
}
#endif
#include "flash_d16_sp.h"
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
namespace flash_d16_sp {
// Deterministic transactional pre-capture allocation of fixed bounded selector buffers (2.25 MiB total:
// bMax 256 KiB + spBuf 2.00 MiB for MAX_SLICE_ROWS=256 x MAX_HEADS=16).
// On OOM or unexpected capture-time missing buffers, rolls back any partial allocation and fails
// only the current job via lfFailJob() (never calling lfExit(1) or CK() directly, keeping --serve alive,
// and never silently flipping sparse <-> dense).
inline void prepareBuffers() {
  auto& st = STATE;
  if (!st.hooked) {
    FORGET_HOOKS.push_back([] {
      auto& s = STATE;
      if (float* p = s.bMax) { s.bMax = nullptr; CK(lfFree(p)); }
      if (uint32_t* p = s.spBuf) { s.spBuf = nullptr; CK(lfFree(p)); }
    });
    st.hooked = true;
  }
  prepareBuffersImpl<cudaError_t>(
      st, capturingNow(), cudaSuccess, cudaErrorMemoryAllocation,
      [](auto** p, size_t bytes) -> cudaError_t { return keptMalloc(p, bytes); },
      [](void* p) -> cudaError_t { return lfFree(p); },
      [](cudaError_t err) {
        if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
      },
      [](size_t totalBytes) {
        scratchReportOOM("flash_d16_sp.buf", totalBytes);
        lfFailJob("flash_d16_sp: out of device memory allocating selector buffers");
      },
      [](cudaError_t err, const char* msg) {
        if (err == cudaSuccess) {
          lfFailJob(msg);
        }
        lfFailJob(std::string(msg) + ": " + cudaGetErrorString(err));
      });
}
inline void checkLaunch(cudaError_t err, const char* stage) {
  if (err == cudaSuccess) return;
  if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
  lfFailJob(std::string("flash_d16_sp: ") + stage + " launch failed: " + cudaGetErrorString(err));
}
}  // namespace flash_d16_sp
inline bool flashGridD16SpEnvOk() {
  const auto& spPol = flash_d16_sp::policy();
  return flash_d16_sp::archSupported(ccOf()) &&
#if LF_FG2R64_L2_SM12 == 3
         // The two model-specific settings are dense only. Keep D16 sparse dispatch unchanged.
         !fg2r64l2::IN_CONF_HEAD &&
#endif
#if LF_FG2R64_ADA
         !fg2r64_ada::IN_CONF_HEAD &&
#endif
#if LF_TC5_ATTN2
         !tc5attn2::IN_CONF_HEAD &&
#endif
         sparseAllowed() && approxAllowed(2) && approxAllowed(spPol.approx) && lfmath::allowApprox() &&
         flash_d16_sp::STATE.passActive && flash_d16_sp::STATE.blockOk;
}
template <class OT>
inline bool flashGridD16SpTry(const half* qkvg, const half* bias, int stride, OT* out,
                              int n, int heads, size_t rows, float scale, const float* qBias,
                              size_t rs, size_t ps, size_t ors, size_t ops) {
  if constexpr (!std::is_same_v<OT, half> && !std::is_same_v<OT, __nv_bfloat16>) {
    return false;
  } else {
    if (!bias || !qkvg || !out || !flashGridD16SpEnvOk()) return false;
    const auto& spPol = flash_d16_sp::policy();
    if (!flash_d16_sp::callEligible(n, heads, 16, rows, stride, bias != nullptr, false, false, false, spPol)) {
      return false;
    }
    if (((rs | ps | ors | ops) & 7) != 0) return false;
    if (rs != (size_t)n * 4 * (size_t)heads * 16 || ps != (size_t)4 * (size_t)heads * 16) return false;
    if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) return false;
    if (qBias && (((uintptr_t)qBias & 3u) != 0)) return false;
    if (!fitsSmem(flash_d16_sp::SMEM_BYTES) || !flash_d16_sp::ready(capturingNow())) return false;
    if ((flash_d16_sp::STATE.row0 & (flash_d16_sp::RR - 1)) != 0) return false;
    flash_d16_sp::prepareBuffers();
    const int sw = (n >= 3500) ? 4 : FA2_SW_SMALL;
    const uint64_t* spMasks = reinterpret_cast<const uint64_t*>(
        flash_d16_sp::STATE.spBuf + flash_d16_sp::HEADER_U32);
    const char* consumerStage = std::is_same_v<OT, half> ? "flashGridD16SpK<half>" : "flashGridD16SpK<bf16>";
    return flash_d16_sp::runStagedLaunch<cudaError_t>(
        rows, flash_d16_sp::STATE.row0, cudaSuccess, consumerStage,
        [&]() -> cudaError_t {
          return flash_d16_sp::launchBiasMax(bias, stride, n, heads, flash_d16_sp::STATE.bMax, STREAM);
        },
        [&](size_t at, size_t r, int sliceRow0) -> cudaError_t {
          return flash_d16_sp::launchSelectMasks(
              qkvg + at * rs, flash_d16_sp::STATE.bMax, n, heads, (int)r, sliceRow0, scale, qBias,
              flash_d16_sp::STATE.chainFloor, spPol.massPct, spPol.minK,
              (uint32_t)spPol.diag, spPol.jStride, flash_d16_sp::STATE.spBuf, STREAM);
        },
        [&](size_t at, size_t r) -> cudaError_t {
          if constexpr (std::is_same_v<OT, half>) {
            return flash_d16_sp::launchHalfSp(qkvg + at * rs, bias, stride, out + at * ors, n, heads, scale, qBias,
                                              r, rs, ps, ors, ops, sw, spMasks, STREAM);
          } else {
            return flash_d16_sp::launchBf16Sp(qkvg + at * rs, bias, stride, out + at * ors, n, heads, scale, qBias,
                                              r, rs, ps, ors, ops, sw, spMasks, STREAM);
          }
        },
        [](cudaError_t err, const char* stage) {
          flash_d16_sp::checkLaunch(err, stage);
        });
  }
}
#endif
template <int D>
void flashGridHalfLaunch(const half* qkvg, const half* bias, int stride, const float* mask, half* out,
                         int n, int heads, size_t r0, size_t rows, bool tr, float scale, const float* qBias = nullptr) {
#if LF_NO_TOK48
  if constexpr (D == 48) { unexpectedTok48("flashGridHalfLaunch", n, rows); }
#endif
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
  // an sm_120 card under 114 SMs, one sample of up to 192 tokens: diffAttn48K, which takes 193 to 255 tokens below, ahead of
  // the split form. The two round differently, so these folds' files change, and the switch is off until FoldBench has
  // scored it. On: --define=LF_DIFF_ATTN48_ONE_SM12=1
#ifndef LF_DIFF_ATTN48_ONE_SM12
#define LF_DIFF_ATTN48_ONE_SM12 0
#endif
#if LF_DIFF_ATTN80
  if (LF_DIFF_ATTN48_ONE_SM12 && D == 48 && rows == 1 && n <= 192 && ccOf() == 120 && gemm16Sms() < 114 && !mask && !FLASH_QHI &&
      r0 == 0 && !tr && diffattn80::tryRun(qkvg, bias, stride, out, n, heads, rows, scale, qBias)) return;
#endif
  if (!FLASH_QHI && rows == 1 && n <= 192 && heads * ((n + 63) / 64) < 4 * 108 &&
      fitsSmem(4 * 2 * fsStage<D>() + 4 * 16 * 8)) {        // (the split's four warps' own buffers: 67 KB at D 48, past a T4's 64)
#if LF_ROWCOL8
    if (fl90::E8_BUF_ONLY) { fprintf(stderr, "flashGrid: e8BufOnly reached split fallback (n=%d)\n", n); lfExit(1); }
#endif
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
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM12 && LF_FG2R48_L2_SM89 && defined(LF_AF3_MAIN_TU)
        !FG2R48_BIAS_E8 &&
#endif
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
        flashGrid2R48L2Sm12Try<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
                                     , FG2R48_BIAS_E8
#endif
                                     )) return;
#endif
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM12 && LF_FG2R48_L2_SM89 && defined(LF_AF3_MAIN_TU)
    if (FG2R48_BIAS_E8) {
      // Never fall through to FP16 flashGrid2RRun / tokWide12 with a 1-byte E4M3 bias pointer.
      if (!FG2R48_BIAS_E8_RAN) {
        fprintf(stderr, "flashGridHalfLaunch<48>: FG2R48_BIAS_E8 was not consumed\n");
        lfExit(1);
      }
      return;
    }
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
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
        if (!flashRegStaged() && !mask && !FLASH_QHI) {
          const size_t W = (size_t)heads * 16;
          if (flashGridD16SpTry<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                      (size_t)n * 4 * W, 4 * W, (size_t)n * W, W)) {
            break;
          }
        }
#endif
        if (!flashRegStaged() && !mask && rows >= 32) {   // (unmasked, r0 and tr unread)
          if (fl90::use(n, rows)) {      // (a Hopper card: flash90.cuh at 16-wide heads - 0.282 against 0.429 ms a call at 512 tokens, 1.78 against 3.00 at 1,024)
            fl90::run<half, 16>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, (size_t)n * heads * D, (size_t)heads * D); break;
          }
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
          if (!FLASH_QHI && tc5attn2::flashTc16DirectRun<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, (size_t)n * heads * D, (size_t)heads * D)) break;
#endif
#if LF_FG2R16_SM12 && defined(LF_AF3_MAIN_TU)
          {
            const size_t W = (size_t)heads * 16;
            if (flashGrid2R16Sm12Try<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                           (size_t)n * 4 * W, 4 * W, (size_t)n * W, W)) {
              break;
            }
          }
#endif
          flashGrid2RRun<16, 2, 48, 2, 2>(qkvg, bias, stride, out, n, heads, rows, scale, qBias); break;
        }
      }

      if constexpr (D == 32) {
        if (!flashRegStaged()) { flashGridHalfAt<D, 4, 48>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias); break; }
#if LF_ROWCOL8
        if (fl90::E8_BUF_ONLY) { fprintf(stderr, "flashGrid: e8BufOnly reached reg-staged fallback (n=%d)\n", n); lfExit(1); }
#endif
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
#if LF_FG2R64_ADA && defined(LF_AF3_MAIN_TU)
        if (!flashRegStaged() && !mask && !FLASH_QHI) {
          const size_t W = (size_t)heads * 64;
          if (flashGrid2R64AdaTry<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                        (size_t)n * 4 * W, 4 * W, (size_t)n * W, W))
            break;
        }
#endif
#if LF_FG2R64_SM12 && defined(LF_AF3_MAIN_TU)
        if (!flashRegStaged() && !mask && !FLASH_QHI) {
          const size_t W = (size_t)heads * 64;
          if (flashGrid2R64Sm12Try<half>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                         (size_t)n * 4 * W, 4 * W, (size_t)n * W, W, false, false)) {
            break;
          }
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
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
    if (flashGridD16SpEnvOk() && fitsSmem(flash_d16_sp::SMEM_BYTES) &&
        flash_d16_sp::ready(capturingNow()) &&
        flash_d16_sp::callEligible(n, heads, 16, 1, (n + 7) & ~7, true, false, false, false)) {
      return 1;
    }
#endif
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
bool flashGrid2RDirect(const half* qkvg, const half* bias, int stride, const float* mask, OT* out,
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
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
  if (D == 16 && flashGridD16SpTry<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops)) {
    return true;
  }
#endif
#if LF_FG2R16_SM12 && defined(LF_AF3_MAIN_TU)
  if (D == 16 && flashGrid2R16Sm12Try<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops)) {
    return true;
  }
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
#if LF_FG2R_L2_SM86 && defined(LF_AF3_MAIN_TU)
      if (LF_FA2_A16 && fg2rl2Sm86Ok(ccOf()) && !fg2rl2Retry(n) &&
          flashGrid2RL2Sm12Try<OT, false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                          rs, ps, ors, ops, n >= 3500 ? 4 : FA2_SW_SMALL))
        return true;
#endif
#if LF_FG2R_SM86 && defined(LF_AF3_MAIN_TU)
      if (LF_FA2_A16 && flashGrid2RSm86Try<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                               rs, ps, ors, ops, n >= 3500 ? 4 : FA2_SW_SMALL))
        return true;
#endif
      if (flash2RA16() && !fg2rl2Retry(n)) {
#if LF_TRIATTN_CROSSQK_SM80 && (LF_TRIATTN_CROSSQK_SM89 || LF_TRIATTN_CROSSQK_SM120)
        if (ccOf() != 80 && crossqk_sm80::run32<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, rs, ps, ors, ops))
          return true;
#endif
#if (LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86) && defined(LF_AF3_MAIN_TU)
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
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
    if (fl90::QK32_COMPACT_WRITTEN) {
      return (D == 64) && flashGrid2R64Sm12Try<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                                   rs, ps, ors, ops, true, true);
    }
  }
#endif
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
#if LF_FG2R64_ADA && defined(LF_AF3_MAIN_TU)
  if (D == 64 && flashGrid2R64AdaTry<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                        rs, ps, ors, ops))
    return true;
#endif
#if LF_FG2R64_SM12 && defined(LF_AF3_MAIN_TU)
  if (D == 64 && flashGrid2R64Sm12Try<OT>(qkvg, bias, stride, out, n, heads, rows, scale, qBias,
                                          rs, ps, ors, ops, true, true)) {
    return true;
  }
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
#if defined(LF_AF3_MAIN_TU) && LF_TRI_NATIVE32
    if (D == 32 && !mask && !FLASH_QHI && !FLASH_QLO && !FLASH_BIAS_ROWS &&
        (rows >= 2 || n > 192) && ccOf() == 70 &&
#if LF_TRI_NATIVE32 == 2
        VOLTA_R6_MODEL &&
#endif
        trinative32::launch(qkvg, bias, stride, out, n, heads, rows, scale, qBias, STREAM)) {
      CK(cudaGetLastError());
    } else
#endif
    if (D == 32) flashGridHalfLaunch<32>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
    // (the diffusion's token attention on a B200: flash_tc5.cuh's flashTcH - no mask, every query, rows from 0 - from 512
    // tokens, where it is measured faster: test_flash_tc5 h, 5 samples, 0.044 against 0.047 ms at 512, 0.084 / 0.112 at
    // 1,000, 0.242 / 0.458 at 2,048, 0.772 / 1.720 at 4,096; 0.025 / 0.022 at 256, its 96 work items short of the SMs)
#if LF_NO_TOK48
    else if (D == 48) unexpectedTok48("flashGrid<half>", n, rows);
#else
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
    else if (D == 48 &&
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM12 && LF_FG2R48_L2_SM89 && defined(LF_AF3_MAIN_TU)
             !FG2R48_BIAS_E8 &&
#endif
             !mask && !FLASH_QHI && r0 == 0 && !tr &&
             tc5attn2::flashTcH48Run(qkvg, bias, stride, out, n, heads, rows, scale, qBias)) {}
#endif
    else if (D == 48 &&
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM12 && LF_FG2R48_L2_SM89 && defined(LF_AF3_MAIN_TU)
             !FG2R48_BIAS_E8 &&
#endif
             n >= 512 && !mask && !FLASH_QHI && r0 == 0 && !tr && tc5a::ready())
      tc5a::flashTcHRun(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
#if defined(LF_AF3_MAIN_TU) && LF_DIFF_NATIVE48
    else if (D == 48 && !mask && !FLASH_QHI && !FLASH_QLO && !FLASH_BIAS_ROWS && r0 == 0 && !tr &&
             ccOf() == 70 &&
#if LF_DIFF_NATIVE48 == 2
             VOLTA_R6_MODEL &&
#endif
             diffnative48::launch(qkvg, bias, stride, out, n, heads, rows, scale, qBias, STREAM)) {}
#endif
    else if (D == 48) flashGridHalfLaunch<48>(qkvg, bias, stride, mask, out, n, heads, r0, rows, tr, scale, qBias);
#endif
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
#if defined(LF_HOST_UNIT)
#if LF_BODY_T
#define LF_FL_INST template
#else
#define LF_FL_INST extern template
#endif
LF_FL_INST bool flashGrid2RL2Sm12Try<half, true>(const half*, const half*, int, half*, int, int, size_t, float, const float*, size_t, size_t, size_t, size_t, int);
LF_FL_INST bool flashGrid2RL2Sm12Try<half, false>(const half*, const half*, int, half*, int, int, size_t, float, const float*, size_t, size_t, size_t, size_t, int);
#if !LF_NO_TOK48
LF_FL_INST bool tokWide12<false>(const half*, const half*, int, half*, int, int, size_t, float, const float*);
LF_FL_INST bool tokWide12<true>(const half*, const half*, int, half*, int, int, size_t, float, const float*);
#endif
#if LF_DIFF_BIAS_E8_SM89 && LF_FG2R48_L2_SM89
LF_FL_INST bool flashGrid2R48L2Sm12Try<half, false>(const half*, const half*, int, half*, int, int, size_t, float, const float*, bool);
LF_FL_INST bool flashGrid2R48L2Sm12Try<half, true>(const half*, const half*, int, half*, int, int, size_t, float, const float*, bool);
#else
LF_FL_INST bool flashGrid2R48L2Sm12Try<half, false>(const half*, const half*, int, half*, int, int, size_t, float, const float*);
LF_FL_INST bool flashGrid2R48L2Sm12Try<half, true>(const half*, const half*, int, half*, int, int, size_t, float, const float*);
#endif
LF_FL_INST void flashGridHalfAt<16, 4, 64>(const half*, const half*, int, const float*, half*, int, int, size_t, size_t, bool, float, const float*);
LF_FL_INST void flashGridHalfAt<32, 4, 48>(const half*, const half*, int, const float*, half*, int, int, size_t, size_t, bool, float, const float*);
LF_FL_INST void flashGrid2RNoGate<32>(const half*, const half*, int, half*, int, int, size_t, float, const float*);
LF_FL_INST void flashGridHalfLaunch<16>(const half*, const half*, int, const float*, half*, int, int, size_t, size_t, bool, float, const float*);
LF_FL_INST void flashGridHalfLaunch<32>(const half*, const half*, int, const float*, half*, int, int, size_t, size_t, bool, float, const float*);
#if !LF_NO_TOK48
LF_FL_INST void flashGridHalfLaunch<48>(const half*, const half*, int, const float*, half*, int, int, size_t, size_t, bool, float, const float*);
#endif
LF_FL_INST void flashGridHalfLaunch<64>(const half*, const half*, int, const float*, half*, int, int, size_t, size_t, bool, float, const float*);
LF_FL_INST bool flashGrid2RDirect<half>(const half*, const half*, int, const float*, half*, int, int, int, size_t, float, bool, const float*);
LF_FL_INST void flashGrid<half>(const half*, const half*, int, const float*, half*, int, int, int, size_t, size_t, bool, float, const float*);
LF_FL_INST void flashGrid<float>(const float*, const float*, int, const float*, float*, int, int, int, size_t, size_t, bool, float, const float*);
#undef LF_FL_INST
#endif
#else  // LF_NO_FLASH_GRID
#ifndef LF_ACC16
#define LF_ACC16 0
#endif
#ifndef LF_GRID_LINES
#define LF_GRID_LINES 0
#endif
#ifndef LF_SM12_MX8_UNIT_MMA
#define LF_SM12_MX8_UNIT_MMA 0
#endif
#ifndef LF_TC5_FP16
#define LF_TC5_FP16 0
#endif
#include "flash90.cuh"
template <class T>
void flashGrid(const T*, const T*, int, const float*, T*, int n, int, int D, size_t, size_t rows, bool, float, const float* = nullptr) {
  fprintf(stderr, "flashGrid: unavailable with LF_NO_FLASH_GRID=1 (D=%d, n=%d, rows=%zu). Rebuild with --define=LF_NO_FLASH_GRID=0\n", D, n, rows);
  lfExit(1);
}
#endif  // !LF_NO_FLASH_GRID
