// ctr16pp.cuh - the 16-bit triangle contraction for planes of 193..208 rows on Hopper,
// a ping-pong form of tc16::contractRK (tc8_90.cuh, opus / fable):
//   p[c][r][s] = alpha sum_k x[c][r][k] y[c][s][k]   (x, y bf16 or f16 [C][ld][ld], K contiguous; p bf16; f32 accumulation)
// contractRK gives each of three consumer warpgroups a column slab of every 64-row block (96 | 96 | 16 columns at a 208 plane) and
// runs the products, the staging and the store of a block one after the other in every warpgroup, so the tensor cores idle
// through each block's epilogue, and K runs to 256 (its fourth k tile is 64 wide, 48 of them zeros past 208). Here:
//  - two consumer warpgroups each own WHOLE row blocks (m64n208, every column), warpgroup w the blocks w, w + 2: one's products
//    run while the other stages and stores - the epilogue is off the tensor cores' path;
//  - K stops at 208: three 64-wide k tiles under the 128B swizzle and a 16-wide one under the 32B (the products of the zero
//    columns 208..255 are no longer issued);
//  - b's plane is resident (208 rows: 86.5 KB), a comes through one ring of k tiles per warpgroup, a fourth warpgroup loading;
//  - each warpgroup stages its block's product swizzled (three 64-column boxes and one of 16) and TMA stores it under its next
//    block's products.
// Products: every output element is the same chain of k16 MMAs on the same operands as contractRK's, less the trailing
// all-zero k16 steps (an exact +0 each), so the same bytes (checked against tc16::contract with a standalone harness).
// In place (p == x) holds as in contractRK: a block's product is stored only after every k tile of that block's rows of x
// has been read, and the loader never asks for rows past the blocks still to come.
#pragma once
#include "tc8_90.cuh"

namespace ctrpp {
using namespace tc8;
#define CTR_DEVI __device__ __forceinline__
#include "ctr16pp_mma.inc"
constexpr int NB = 208;                        // the plane's rows / columns / K this form covers (193..208)
constexpr int KF = 3;                          // 64-wide k tiles; then one 16-wide
constexpr int KT = KF + 1;
constexpr int B_T = NB * 128, B_T4 = NB * 32;  // b: [208][64] under the 128B swizzle, [208][16] under the 32B
constexpr int B_ALL = KF * B_T + B_T4;         // 86,528 B
constexpr int A_T = 64 * 128;                  // one ring stage: a [64][64] (the 16-wide tile uses its first 2 KB)
constexpr int NST = 4;                         // ring stages per consumer warpgroup
constexpr int C_T = 64 * 64 * 2, C_T4 = 64 * 16 * 2, C_ALL = 3 * C_T + C_T4;   // one warpgroup's staged block, 26,624 B
constexpr int OFF_A = (B_ALL + 1023) & ~1023;  // 87,040: the ring under the 128B swizzle wants 1,024-byte stages
constexpr int OFF_C = OFF_A + 2 * NST * A_T;   // 152,576
constexpr int OFF_BAR = OFF_C + 2 * C_ALL;     // 205,824
constexpr int NBAR = 2 * 2 * NST + KT + 3;     // full / empty per stage per ring, b's tiles, b's release, the two turns
constexpr int SMEM = OFF_BAR + NBAR * 8 + 1024;
static_assert(SMEM <= 232448 && (B_T % 1024) == 0 && (C_T % 1024) == 0 && (OFF_C % 1024) == 0, "ctrpp shared memory");
struct Params { CUtensorMap ma, ma4, mb, mb4, mpA, mpC; int items, R, trig, order; float alpha; };
inline int ON = 1;                             // (--ctr-pp=0: tc16::contractRK as before)
inline bool applies(int ne, int ld) {
  return ne > 192 && ne <= NB && ld % 8 == 0 && ld >= ne && hopperKernels();
}
#if LF_TC8
template <bool H>
CTR_DEVI void consumer(const Params& p, uint8_t* smem, int w, int wiw, int g, int q, bool lead) {
  const uint32_t sB = su(smem), sA = su(smem + OFF_A) + (uint32_t)(w * NST * A_T);
  uint8_t* myC = smem + OFF_C + w * C_ALL;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* aFull = bars + w * 2 * NST;
  uint64_t* aEmpty = aFull + NST;
  uint64_t* bFull = bars + 4 * NST;
  uint64_t* bFree = bFull + KT;
  const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
  const int nItems = (p.items - bid + gridN - 1) / gridN;
  const float al = p.alpha;
  int slot = 0, lap = 0;
  uint64_t* turn = bFree + 1;     // (order: turn[w] completes when the other warpgroup's products of the block before are done)
  int j = 0;
  bool stored = false;
  for (int it = 0; it < nItems; ++it) {
    const int c = bid + it * gridN;
    bool first = true;
    for (int rb = w; rb < p.R; rb += 2) {
      float d[NB / 2];
      if (p.order) { if (w == 1) barWait(turn + 1, (uint32_t)(j & 1)); else if (j > 0) barWait(turn, (uint32_t)((j - 1) & 1)); }
#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        if (first) barWait(bFull + kt, (uint32_t)(it & 1));
        barWait(aFull + slot, (uint32_t)(lap & 1));
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint32_t a0 = sA + (uint32_t)(slot * A_T);
        if (kt < KF) {
          const uint32_t b0 = sB + (uint32_t)(kt * B_T);
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const uint64_t da = desc128(a0 + ks * 32), db = desc128(b0 + ks * 32);
            if constexpr (H) { if (kt == 0 && ks == 0) { m208aH(d, da, db); } else { m208bH(d, da, db); } }
            else { if (kt == 0 && ks == 0) { m208a(d, da, db); } else { m208b(d, da, db); } }
          }
        } else {
          const uint64_t da = desc32(a0), db = desc32(sB + (uint32_t)(KF * B_T));
          if constexpr (H) { m208bH(d, da, db); } else { m208b(d, da, db); }
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        // (the stage before this one is released once its products are done: one group in flight)
        if (kt >= 1) {
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          if (lead) barArrive(aEmpty + (slot == 0 ? NST - 1 : slot - 1));
        }
        slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      if (lead) barArrive(aEmpty + (slot == 0 ? NST - 1 : slot - 1));
      if (p.order && lead) barArrive(turn + (1 - w));
      ++j;
      first = false;
      const bool lastOfItem = rb + 2 >= p.R;
      if (lastOfItem && lead) barArrive(bFree);       // (this warpgroup is done with b's plane for the item)
      if (p.trig == 2 && lastOfItem && it + 1 == nItems) { PDL_TRIGGER(); }
#pragma unroll
      for (int i = 0; i < NB / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
      if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      // (stmatrix x4: lane L writes row (L & 7) of piece L >> 3 - pieces 0, 1 rows g, g + 8 of column group j, 2, 3 those of
      // j + 1. Groups 0..23 sit in three 64-column boxes under the 128B swizzle (16-byte chunk (j ^ r) & 7), groups 24, 25 in
      // the 16-column box under the 32B (chunk (j ^ (r >> 2)) & 1))
      {
        const int L = 4 * g + q, mi = L & 7, mj = L >> 4;
        const uint32_t row = (uint32_t)(16 * wiw + 8 * ((L >> 3) & 1) + mi);
        const uint32_t cBase = su(myC);
#pragma unroll
        for (int j = 0; j < NB / 8; j += 2) {
          const int jj = j + mj;
          uint32_t addr;
          if (j < 24) addr = cBase + (uint32_t)((jj >> 3) * C_T) + row * 128u + (uint32_t)(((jj & 7) ^ mi) << 4);
          else addr = cBase + (uint32_t)(3 * C_T) + row * 32u + (uint32_t)(((jj & 1) ^ (mi >> 2)) << 4);
          float v[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) v[e] = (al == 1.f) ? d[4 * j + e] : al * d[4 * j + e];
          const uint32_t r0 = packB(v[0], v[1]), r1 = packB(v[2], v[3]), r2 = packB(v[4], v[5]), r3 = packB(v[6], v[7]);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      if (lead) {
#pragma unroll
        for (int bx = 0; bx < 3; ++bx)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpA), "r"(su(myC) + (uint32_t)(bx * C_T)), "r"(64 * bx), "r"(rb * 64), "r"(c) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mpC), "r"(su(myC) + (uint32_t)(3 * C_T)), "r"(192), "r"(rb * 64), "r"(c) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
      stored = true;
    }
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#endif
template <bool H>
__global__ void __launch_bounds__(384, 1) contractPPK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.ma4, &p.mb, &p.mb4, &p.mpA, &p.mpC);
    for (int i = 0; i < 4 * NST; ++i) barInit(bars + i, 1);         // full: the loader's expect; empty: one warpgroup's arrive
    for (int i = 0; i < KT; ++i) barInit(bars + 4 * NST + i, 1);
    barInit(bars + 4 * NST + KT, 2);                                 // b released by both consumer warpgroups
    barInit(bars + 4 * NST + KT + 1, 1); barInit(bars + 4 * NST + KT + 2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      uint64_t* bFull = bars + 4 * NST;
      uint64_t* bFree = bFull + KT;
      const uint32_t sB = su(smem), sA0 = su(smem + OFF_A);
      const int bid = (int)blockIdx.x, gridN = (int)gridDim.x;
      const int nItems = (p.items - bid + gridN - 1) / gridN;
      int slot[2] = { 0, 0 }, lap[2] = { 0, 0 }, cnt[2] = { 0, 0 };
      for (int it = 0; it < nItems; ++it) {
        const int c = bid + it * gridN;
        if (it > 0) barWait(bFree, (uint32_t)((it - 1) & 1));      // (both warpgroups done with the item before's b)
        for (int pr = 0; 2 * pr < p.R; ++pr) {
          for (int kt = 0; kt < KT; ++kt) {
            if (pr == 0) {     // b's tile kt with the first a tiles kt
              barExpect(bFull + kt, (uint32_t)(kt < KF ? B_T : B_T4));
              if (kt < KF) tma3(sB + (uint32_t)(kt * B_T), &p.mb, bFull + kt, kt * 64, 0, c);
              else tma3(sB + (uint32_t)(KF * B_T), &p.mb4, bFull + kt, KF * 64, 0, c);
            }
            for (int w = 0; w < 2; ++w) {
              const int rb = 2 * pr + w;
              if (rb >= p.R) continue;
              uint64_t* aFull = bars + w * 2 * NST;
              uint64_t* aEmpty = aFull + NST;
              if (cnt[w] >= NST) barWait(aEmpty + slot[w], (uint32_t)((lap[w] - 1) & 1));
              const uint32_t dst = sA0 + (uint32_t)((w * NST + slot[w]) * A_T);
              barExpect(aFull + slot[w], (uint32_t)(kt < KF ? A_T : 64 * 32));
              if (kt < KF) tma3(dst, &p.ma, aFull + slot[w], kt * 64, rb * 64, c);
              else tma3(dst, &p.ma4, aFull + slot[w], KF * 64, rb * 64, c);
              ++cnt[w];
              slot[w] = (slot[w] + 1 == NST) ? 0 : slot[w] + 1; lap[w] += (slot[w] == 0);
            }
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const bool lead = (wiw == 0 && lane == 0);
  consumer<H>(p, smem, wg, wiw, lane >> 2, lane & 3, lead);
#endif
}
// P[r][s] = alpha sum_k x[r][k] y[s][k] per channel, 192 < ne <= 208, rows ld apart; false where it does not apply.
// half: x and y hold f16 (as tc16::contract's)
inline bool contract(int ne, int ld, size_t cs, int C, float alpha, const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p,
                     bool half, int trig, int order = 1) {
  if (!applies(ne, ld)) return false;
  Params q;
  const std::array<uint64_t, 3> dims = { (uint64_t)ne, (uint64_t)ne, (uint64_t)C };
  const std::array<uint64_t, 2> str = { (uint64_t)ld * 2, (uint64_t)cs * 2 };
  const CUtensorMapDataType t = half ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  q.ma = tc5a::map3(t, x, dims, str, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.ma4 = tc5a::map3(t, x, dims, str, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  q.mb = tc5a::map3(t, y, dims, str, { 64, (uint32_t)NB, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mb4 = tc5a::map3(t, y, dims, str, { 16, (uint32_t)NB, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  q.mpA = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mpC = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, p, dims, str, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  q.items = C; q.R = (ne + 63) / 64; q.trig = trig; q.order = order; q.alpha = alpha;
  static const int sms = [] { int dev = 0, n = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(contractPPK<false>, (size_t)SMEM, "ctrpp::contractPPK"); smemAttrNamed(contractPPK<true>, (size_t)SMEM, "ctrpp::contractPPK<half>"); attr = true; }
  const dim3 gr((unsigned)std::min(C, sms));
  if (half) pdlLaunch(contractPPK<true>, gr, dim3(384), (size_t)SMEM, q);
  else pdlLaunch(contractPPK<false>, gr, dim3(384), (size_t)SMEM, q);
  return true;
}
}  // namespace ctrpp
