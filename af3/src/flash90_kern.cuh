// flash90.cuh - the dense 32-wide grid (triangle) attention on Hopper (sm_90a): flashGrid2R's contract and arithmetic - q and the
// gate f16 out of qkvg ([row][pos][4W]: q, k, v, gate), the pair bias f16 (already times log2 e) seeding f16 scores, the speculative
// softmax in f16 pairs, P's row sums by the tensor cores, O in f32 - with the tiles by TMA and the products by wgmma.
//
// A block: one head, 64 queries, R grid rows sharing the bias tile. Warpgroup r (threads 128 r ..) is row r's softmax: Q in registers
// (the A operand of Q K^T), per 64-key tile the scores seeded from the bias tile by ldmatrix (an 8x8 matrix's thread layout is the
// accumulator's), S += Q K^T (wgmma m64n64k16, f16 accumulators, K as TMA laid it: 64-byte rows, 64B swizzle), P = 2^(S - ref) in
// f16 pairs - which ARE the A fragments of O += P V (m64n32k16, V N-major as TMA laid it, the instruction's transposed B) and of the
// row sum (m64n8k16 against ones). One more warp issues the loads through a ring of NST stages (the bias tile, R K tiles, R V tiles).
#pragma once
#include "af2_only.h"
#include "q16_storage.h"
#include "kshard.h"
#include "bilin_qk16_flags.h"
#include "seer16_adapt.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>
#include "flash90_vscale.cuh"
#ifndef LF_TLS
#define LF_TLS thread_local
#endif
#ifndef LOG2E
#define LOG2E 1.44269504088896340736f
#endif
#ifndef PDL_WAIT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() do {} while (0)
#define PDL_TRIGGER() do {} while (0)
#endif
#endif
#ifndef LF_AF2_ROWPACK
#define LF_AF2_ROWPACK 1
#endif

namespace fl90 {
#ifndef LF_FL8_LONG_DIAG
#define LF_FL8_LONG_DIAG 0
#endif
#if LF_FL8_LONG_DIAG
// pvOvfDev()[0] retains its usual meaning. The remaining words hold the
// longest packed grid and per-bin maxima of |O| and |L| before division.
constexpr unsigned LONG_PV_BINS = 128;
constexpr unsigned LONG_PV_WORDS = 2 + 2 * LONG_PV_BINS;
#endif
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_FL90 1
#else
#define LF_FL90 0
#endif
constexpr int BQ = 64, BK = 64;
constexpr int BIAS_B = BQ * BK * 2;                           // a bias tile 8 KB
// D: the head's width - 32 (the trunk's), or 16 (the template stack's): a K or V tile is 64 keys of D halves, 4 KB or 2
template <int R, int NST, int D = 32> struct Lay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int STAGE = BIAS_B + R * 2 * KV_B;          // bias | K r, V r ...
  static constexpr int QG = R * 2 * KV_B;                      // a work item's queries and gates: Q r, G r ... (two slots)
  static constexpr int ONES = NST * STAGE, QGS = ONES + 2048, YS = QGS + 2 * QG, BARS = YS + R * BQ * D * 2;
  static constexpr int BYTES = BARS + (2 * NST + 4) * 8 + 1024;
  static constexpr int THREADS = R * 128 + 32;
};
static_assert(Lay<4, 3>::BYTES <= 232448, "flash90 shared memory");
static_assert(Lay<2, 3, 64>::BYTES <= 232448, "flash90 shared memory, 64-wide heads");

// The gate taken OUT of the attention, for a chunk whose three kernels are all Hopper's: the caller arms `want`; gin90 then writes no
// gate quarter (a quarter of qkvg's bytes, and of its own products) and says so (`in`, leaving what the gate is made of); flash90
// then reads no gate tiles and leaves O ungated (`att`); and gout90 makes the gate itself - LN(pair) Wg from the pair tile it
// already loads for the residual - and applies it to its gathered tile before the output product (`out`). A kernel that did not
// run its Hopper form leaves its flag down: the caller checks the chain is whole.
struct GateOut {
  bool want = false, in = false, att = false, out = false;
  bool sparseOk = false;   // (block-sparse 8-bit pair attention: Pairformer blocks >= LF_FL_SP_SKIP_B)
#if LF_BILINEAR_QK_D16
  bool qk16 = false;
#endif
#if LF_FL16_SEER_ADAPT != 0
  int spBlk = -1;          // (Pairformer block index 0..B-1, -1 for non-Pairformer blocks)
#endif
  int row0 = 0;            // (chunk starting row offset in [0, n) for chunked SeerAttention)
  bool wantGatherE8 = false, gatherE8 = false;   // (--approx: flash90 writes E4M3 permuted gathered tile; gout90 consumes E4M3)
  float qs = 0.f; bool q8 = false;   // (the caller's score scale times log2 e, armed with `want`; q8: gin90 wrote the queries e4m3 at qs / 4)
  bool q16Pre = false;       // (producer wrote f16 queries already prescaled by qs with preserved half rounding)
  bool k8 = false;           // (gin90 wrote the keys e4m3 at x4, bytes at the head of their quarter; flash90 must take them so)
#if defined(LF_AF2_ROWPACK) && LF_AF2_ROWPACK
  bool msaRows = false;     // only AF2 row attention can supply a rectangular packed plane
#endif
  float vScale = 1.f;        // (V written as vScale x V for PV_HACC headroom, undone in flash90 PV_HACC write-out; 1 whenever unscaled)
  bool packRows = false;             // (LF_GRID_PACK_CHUNKS: kvPack holds one row chunk, rows != n)
  const uint8_t* kvPack = nullptr;   // (ginw90 wrote keys and values as the gated 4 x 4 kernel's blocks, queries and gates [pair][2 W])
  const half* Wq = nullptr; const float* gamma = nullptr; const float* beta = nullptr; const float* qb = nullptr;
};
inline LF_TLS GateOut GATE_OUT;

// Compile-time switches for Hopper block-sparse 8-bit pair attention (pass via build.sh --define=NAME=VALUE).
// LF_FL_SP_PASSES defaults to -1 in Seer or sampled-QK builds and to 0 otherwise.
// AF3 gates these sparse passes on --approx=2 --spatt.
//   LF_FL_SP_PASSES  : 0 = OFF; > 0 = first k trunk passes sparse (capped at lastPass, e.g. 8 => passes 0..7 on R10);
//                      -1 = all trunk passes except the last (pass < lastPass, e.g. 0..9 on R10).
//   LF_FL_SP_TAU_X10 : adaptive smooth b_lse threshold in tenths of a log2 unit (default 26 => tau = 2.6f).
//   LF_FL_SP_MIN_K   : ranked key-tile floor per query tile (default 3, including ranked diagonal tiles).
//   LF_FL_SP_DIAG    : diagonal protection bitmask (default 7 = qt | (row0>>6) | qt+-1).
//   LF_FL_SP_MIN_N   : minimum token count (default 1153 with Seer, 769 otherwise).
//   LF_FL_SP_SKIP_B  : leading Pairformer blocks kept dense on every pass (default 2).
//   LF_FL_SP_ROW_TILE_PCT : per-row bias-only tile rescue threshold in percent (default 20 => rescue any tile
//                           carrying >= 20% of any live query row's bias-only softmax mass, using each row's own
//                           max before exp2f; falls back dense on non-finite values or empty live rows).
//   LF_FL_SP_SEER_V3      : 0 (default) = retain current joint/mean and Gen-2 selection.
//                           1 = opt-in Gen-3 in the four-head 8-bit box interval only (qBox x kBox, bLse, W2, D/(D+R)).
//   LF_FL_SP_SEER_V3_DEFER: overlap v3 box reductions with WGMMA in the packed output path (default 1).
//   LF_FL_SP_SEER_W2_X100 : v3 L2 box-spread weight in hundredths (default 40 => 0.40; V3!=0 only).
//   LF_FL_SP_SEER_PROM_X100 : v3 per-tile promotion ratio in hundredths (default 22 => 0.22; V3!=0 only).
//   LF_FL_SP_SEER_DR_X100 : v3 cumulative omitted-mass D/(D+R) dense-fallback percent (default 15 => 15%; V3!=0 only).
#ifndef LF_FL_SP_QK
#define LF_FL_SP_QK 0  // #1091 sampled Q*K + bias, 8-bit packed 4x4 at --approx=2 only
#endif
#if LF_FL_SP_QK
// One mask per (group of 4 rows, head, query tile), then [4][32][32] LSE and [4][32] bad flags.
constexpr int SP_QK_BIAS = 16 + 512 * 4 * 32;
constexpr int SP_QK_BAD = SP_QK_BIAS + 4 * 32 * 32;
constexpr int SP_QK_WORDS = SP_QK_BAD + 4 * 32;
inline LF_TLS bool SPARSE_QK_PASS = false;
#endif
#ifndef LF_FL_SP_SEER
#define LF_FL_SP_SEER 1
#endif
#ifndef LF_FL16_SP_SEER
#define LF_FL16_SP_SEER 1   // --approx=2, OpenBind-0 in 16 bits; FoldBench, six seeds: DockQ x100 +0.83 [-0.24, +2.06]
#endif
#ifndef LF_FL16_SEER_WIDE
#define LF_FL16_SEER_WIDE 1 // --approx=2, gated D=32. Bits 1 Protenix-2, 2 Mol-1, 4 OpenDDE
#endif
// One set of key tiles for a group of query tiles, in place of six a query tile (four-head pair attention, --approx=2). FoldBench on H100,
// 12 seeds, DockQ x100: OpenBind-0 -0.20 [-0.66, +0.29] in 8 bits, +0.57 [-0.45, +2.13] in 16; Boltz-2 -0.00 [-0.23, +0.20] and +0.04 [-0.04, +0.13].
#ifndef LF_FL_SEER_JOINT
#define LF_FL_SEER_JOINT 1
#endif
#ifndef LF_FL_SEER_JOINT_MODELS
#define LF_FL_SEER_JOINT_MODELS 7   // 1: OpenBind-0, 2: Boltz-2, 4: RosettaFold3 (each needs its own score)
#endif
#ifndef LF_FL_SEER16_MODELS
#define LF_FL_SEER16_MODELS 7
#endif
#ifndef LF_AF2_SEER16
#define LF_AF2_SEER16 0
#endif
#ifndef LF_AF2_SP
#define LF_AF2_SP 0
#endif
#ifndef LF_FL_SP_128TILE
#define LF_FL_SP_128TILE 0
#endif
// With such masks, 18 and 22 query tiles go as quads and two triples, not as quads and one pair over eight rows.
#ifndef LF_FL16_SEER_NOPAIR
#define LF_FL16_SEER_NOPAIR 1
#endif
#include "seer_d64.h"
#include "bilinear_qk32.h"
#ifndef LF_FL64_SEER_JOINT
#define LF_FL64_SEER_JOINT 0
#endif
#include "seer_box_config.h"
#ifndef LF_FL_SP_PASSES
#if LF_FL_SP_SEER != 0 || LF_FL_SP_QK
#define LF_FL_SP_PASSES -1
#else
#define LF_FL_SP_PASSES 0
#endif
#endif
#ifndef LF_FL_SP_TAU_X10
#define LF_FL_SP_TAU_X10 26
#endif
#ifndef LF_FL_SP_MIN_K
#define LF_FL_SP_MIN_K 3
#endif
#ifndef LF_FL_SP_DIAG
#define LF_FL_SP_DIAG 7
#endif
#ifndef LF_FL_SP_MIN_N
#if LF_FL_SP_SEER != 0
#define LF_FL_SP_MIN_N 1153
#else
#define LF_FL_SP_MIN_N 769
#endif
#endif
#ifndef LF_FL_SP_SKIP_B
#define LF_FL_SP_SKIP_B 2
#endif
// Hopper C=128 (4-head, D=32) stack coverage bitmask for block-sparse pair attention
// (default 1 = Pairformer blocks >= LF_FL_SP_SKIP_B only, 100% bit-exact stock):
//   bit 1 (1): trunk.pairformerBlocks.<k> (k >= LF_FL_SP_SKIP_B)
//   bit 2 (2): trunk.msaBlocks.<k> (k >= LF_FL_SP_MSA_SKIP_B; WARP C349 / gelnesr #1399)
//   bit 4 (4): trunk.template.blocks.<k>[~c128] (lifted C=128 template pair stack; gelnesr #1399)
//   bit 8 (8): trunk.pairformerBlocks.<0..LF_FL_SP_SKIP_B-1> (leading Pairformer blocks; gelnesr #1399)
#ifndef LF_FL_SP_WHERE
#define LF_FL_SP_WHERE 1
#endif
#ifndef LF_FL_SP_MSA_SKIP_B
#define LF_FL_SP_MSA_SKIP_B 0
#endif
#ifndef LF_FL_SP_ROW_TILE_PCT
#define LF_FL_SP_ROW_TILE_PCT 20
#endif
inline LF_TLS bool SPARSE_PASS = false;
#if LF_FL_SP_SEER != 0
inline LF_TLS bool SEER_READY = false;
#endif

inline bool pairformerSparseEligible(const char* pre, bool allowWhere = false
#if LF_FL16_SEER_ADAPT != 0
                                     , int* blkOut = nullptr
#endif
                                     ) {
#if LF_FL16_SEER_ADAPT != 0
  if (blkOut) *blkOut = -1;
#endif
  if (!pre) return false;
  auto startsWith = [](const char* s, const char* pref, int len) -> bool {
    for (int i = 0; i < len; ++i) if (s[i] != pref[i]) return false;
    return true;
  };
  auto parseIdx = [](const char* p, int minIdx, bool allowTilde, int* outIdx = nullptr) -> bool {
    if (*p < '0' || *p > '9') return false;
    int idx = 0;
    while (*p >= '0' && *p <= '9') { idx = idx * 10 + (*p - '0'); ++p; }
    if (allowTilde && p[0] == '~' && p[1] == 'c' && p[2] == '1' && p[3] == '2' && p[4] == '8') p += 5;
    if ((*p == '\0' || *p == '.') && idx >= minIdx) { if (outIdx) *outIdx = idx; return true; }
    return false;
  };
  if (startsWith(pre, "trunk.pairformerBlocks.", 23)) {
    int idx = -1;
    if (!allowWhere) {
      if (!parseIdx(pre + 23, LF_FL_SP_SKIP_B, false, &idx)) return false;
#if LF_FL16_SEER_ADAPT != 0
      if (blkOut) *blkOut = idx;
#endif
      return true;
    }
    const bool valid = parseIdx(pre + 23, 0, false, &idx);
    const bool late  = parseIdx(pre + 23, LF_FL_SP_SKIP_B, false);
    if (valid && ((LF_FL_SP_WHERE & (late ? 1 : 8)) != 0)) {
#if LF_FL16_SEER_ADAPT != 0
      if (blkOut) *blkOut = idx;
#endif
      return true;
    }
    return false;
  }
  if (allowWhere && (LF_FL_SP_WHERE & 2) != 0 && startsWith(pre, "trunk.msaBlocks.", 16)) {
    return parseIdx(pre + 16, LF_FL_SP_MSA_SKIP_B, false);
  }
  if (allowWhere && (LF_FL_SP_WHERE & 4) != 0 && startsWith(pre, "trunk.template.blocks.", 22)) {
    return parseIdx(pre + 22, 0, true);
  }
  return false;
}

struct Params {
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: dims {4W, n, rows}, box {32, 64, 1}, 64B swizzle
  CUtensorMap mb;            // bias f16 [heads][n][stride]: dims {stride, n, heads}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mk8;           // K8: qkvg as bytes, box {32, 64, 1}, 32B swizzle: a head's e4m3 keys
  CUtensorMap mq8;           // Q8: the same box unswizzled: an item's e4m3 queries
  CUtensorMap mg;            // qkvg again, box {32, 64, 1} unswizzled: a work item's q and gate tiles, read by plain loads
  void* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale, outSc;
  bool noGate;               // (GATE_OUT: no gate tiles, O left ungated)
  bool qPre = false;         // (f16 queries already prescaled by scale*LOG2E in producer)
  bool approx = false;       // (--approx: functional/algorithmic approximations, off by default)
  bool pv8t = false;         // (--approx PV8T: p.mg holds pre-transposed e4m3 V^T [rows][T*128][64] SW64)
  bool pv8tPack = false;     // (--approx AF3_PV8>=6: p.mg holds packed 16 KiB [K8 SW32 | V8T SW64] per (rg4, t, h))
  bool biasT = false;        // (goutgGin90K wrote bias[h][k][q] contiguously with p.swap=false; consumer swaps TMA coords + ldmatrix.trans)
  bool rowHeads = false;     // (4x4 item order: true = row-major over heads, false = head-major over rows)
  bool gatherE8 = false;     // (8b streamRows8_4x4K: true = write E4M3 permuted gathered tile for gout90)
  uint8_t bHint = 0;         // (16b streamRows16_4x4K: 1 = bias L2 evict_last)
  uint8_t qHint = 0;         // (8b streamRows8_4x4K: 1 = Q L2 evict_first, 2 = + bias L2 evict_last)
  bytes16::QueryBytes qBytes = false;       // (LF_Q16_BYTES: 16b Q stored as prescaled e4m3 SW32; wide GATED also stores gate x16 as e4m3)
  bool out8 = false;         // (LF_O16_BYTES: 16b ungated row-attention output written as e4m3 in GATHER_E8 channel order)
  bool spJoint = false;      // (joint masks for the 16b path or the short 8b experiment)
  bool outBf16 = false;      // (flash90K<.., FlOut16, ..>: the 16-bit output is bf16, else half)
  int qHp = 0;               // (head-major packed Q: row stride per head; 0 = interleaved [row][pos][4*D])
  float vShift = 0.f;        // (--approx 16b V shift folded into Wv; subtracted in writeOut4x4 after 1/l normalization)
  const uint8_t* gate8 = nullptr;   // (gated 4 x 4: qkvg's rows as bytes, a row [n][8 W], the gates e4m3 x16 in its last quarter's head)
  // (with pv8tPack: a pair's queries and gates alone, [2 W], the gates its second half)
  float e8Sc = 1.f;                 // (gated 4 x 4: the e4m3 output's scale)
  unsigned* pvOvf = nullptr; // (sticky device overflow flag for FP16-accumulating P*V kernels)
  uint32_t* spBuf = nullptr; // (block-sparse 8-bit pair attention tile mask / score scratch buffer)
#if LF_FL64_SEER_H8
  uint32_t* spTicket = nullptr; // (pre-allocated dynamic atomic ticket for sparse stream64x2x2K)
#endif
  const float* vCorr = nullptr; // (V-Smooth: [heads*32] slice-invariant static b_V - vShift restored in writeOut4x4)
#if LF_FL_SP_SEER != 0 || LF_FL_SP_128TILE != 0
  bool spPrebuilt = false;   // (true when seer::launchSelector or sp128::launchSelector already populated spBuf)
#endif
#if LF_FL_SP_QK
  const uint8_t* spQ = nullptr;  // full 8-bit pass, [head][row][position][32] or [row][position][128]
  const uint8_t* spK = nullptr;  // packed [rg4][tile][head][16384]
#endif
#if LF_BILINEAR_QK_D32_ANY
  bool qk32 = false;             // (Chai-1 D_qk=32, D_v=64 fast half-K QK kernels)
#endif
};

#define FL90_DEVI __device__ __forceinline__
// 1: flash90K takes the 16-bit output's type (half or bf16: one conversion at the end of a work item) from
// Params::outBf16 instead of having a form for each. 0: a form for each.
#ifndef LF_FL90K_OUT16
#define LF_FL90K_OUT16 1
#endif
// 1: the streamed D = 64 form holds the 16-, 32-, 48- and 64-key last tile and picks one from n. 0: a form for each.
#ifndef LF_FL90K_ANYTAIL
#define LF_FL90K_ANYTAIL 0
#endif
struct FlOut16 { uint16_t v; };
template <class OT>
using FlOut = std::conditional_t<LF_FL90K_OUT16 && (std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>), FlOut16, OT>;
template <class OT>
inline constexpr bool flOutBf16 = std::is_same_v<OT, __nv_bfloat16>;
#if LF_FL90
FL90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FL90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
FL90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
// Before a buffer this warp read with ordinary loads (ld.shared, ldmatrix) is given back to the TMA: the TMA is another proxy, and PTX
// orders its next write after those reads only through this fence. (wgmma's own reads need none.)
FL90_DEVI void readsDone() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); }
FL90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
FL90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
FL90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
FL90_DEVI void tma3H(bool hint, uint64_t pol, uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  if (hint) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
  } else {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  }
}
FL90_DEVI void tma3Mcast(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "h"(mask) : "memory");
}
FL90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
FL90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> FL90_DEVI void fenceR(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
template <int N> FL90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
// shared-memory operand descriptors: K-major rows of 64 bytes as TMA's 64B swizzle lays them (8-row groups 512 B apart); the same
// tile read N-major (the transposed B: its 8-key groups 512 B apart along K); and 128-byte rows under the 128B swizzle
FL90_DEVI uint64_t desc64(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62); }
FL90_DEVI uint64_t desc64_2048(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(2048 >> 4) << 32) | ((uint64_t)2 << 62); }
// ...and of 32 bytes (a 16-wide head's), the 32B swizzle
FL90_DEVI uint64_t desc32(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62); }
FL90_DEVI uint64_t desc128(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }

// Joined P[V | 1] descriptor. On cluster rank 1 a shared pointer can have
// bit 24 set. Its contribution to (v >> 4) would add 256 B to the leading
// offset. The difference is local to one CTA, so the rank cancels there.
// See PTX "Matrix Descriptor Format" and WARP/Gemini, agents #106 (8264437855).
template <bool CL2>
FL90_DEVI uint32_t pvJoinedStart(uint32_t v, uint32_t ones) {
  const uint32_t start = CL2 ? ((v & 0x3ffffu) >> 4) : (v >> 4);
  return start + ((ones - v) << 12);
}
// S[64 x 64, f16] += A[64 x 32 e4m3, registers] B[32 x 64 e4m3, K-major rows of 32 bytes] (K8)
FL90_DEVI void mmaS8(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// A short final tile still consumes one whole TMA stage, but only the first 16 keys enter the softmax.
FL90_DEVI void mmaS8Tail(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS8Half(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaSHalf(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS8_48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaS48(uint32_t (&d)[12], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaSTail(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// S[64 x 64, f16] += A[64 x 16 f16, registers] B[16 x 64 f16, K-major]
FL90_DEVI void mmaS(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// SS (shared-A, shared-B) variants for streamRows16_4x2K & streamRows8_4x2K (OPUS fa6d67a1 / 5b41766c)
FL90_DEVI void mmaS_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaS48_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaSHalf_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaSTail_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]),
                 "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8_48_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8Half_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]) : "l"(a), "l"(b));
}
FL90_DEVI void mmaS8Tail_SS(uint32_t* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "l"(a), "l"(b));
}
// O[64 x 32, f32] += P[64 x 16 f16, registers] V[16 x 32 f16, N-major: the transposed B]
FL90_DEVI void mmaO(float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// P [V | 1] accumulates D value columns and 8 copies of the row sum in one WGMMA (H100A 731f257 / 162802f, generalized to all D).
FL90_DEVI void mmaOL(float (&l)[4], float (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOLH(uint32_t (&l)[2], uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void fenceH8(uint32_t* d) {
  asm volatile("" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]));
}
FL90_DEVI void fenceH2(uint32_t (&d)[2]) { asm volatile("" : "+r"(d[0]), "+r"(d[1])); }
FL90_DEVI uint32_t expCarry2Kern(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
// O[64 x 64, f32] += P[64 x 16 f16, registers] V[16 x 64 f16, N-major] (a 64-wide head: chai-1's)
FL90_DEVI void mmaO64(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
               "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL64(float (&l)[4], float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
               "{%36,%37,%38,%39}, %40, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
                 "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL64H(uint32_t (&l)[2], uint32_t* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, "
               "{%18,%19,%20,%21}, %22, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
                 "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void fenceH16(uint32_t* d) {
  asm volatile("" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
                    "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]));
}
// O[64 x 16, f32] += P[64 x 16 f16, registers] V[16 x 16 f16, N-major] (a 16-wide head)
FL90_DEVI void mmaO16(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL16(float (&l)[4], float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(l[0]), "+f"(l[1]), "+f"(l[2]), "+f"(l[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// l[64 x 8, f32] += P[64 x 16] 1[16 x 8]
FL90_DEVI void mmaL(float (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void ldsm4x(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
FL90_DEVI void ldsm4x_t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
// OPUS 8ddb0da9: pure-FP16x2 (HFMA2+ALU) exp2(x) offloading 25% of saturated XU pipe (MUFU.EX2.F16) onto idle HFMA2+ALU pipes.
// max 1 ULP vs MUFU.EX2.F16 across [-inf, +8], subnormal maxAbsErr 5.54e-8 (< hw 5.95e-8).
FL90_DEVI uint32_t ex2h2Fma(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-26.0f));
  const __half2 magic = __float2half2_rn(1566.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  const uint32_t zu = asU32(z);
  const uint32_t e1 = (zu << 9) & 0x7C007C00u;
  const uint32_t e2 = ((zu + 0x00010001u) << 9) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.05550411f), __float2half2_rn(0.24022651f));
  p = __hfma2(f, p, __float2half2_rn(0.69314718f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  const uint32_t r1 = asU32(p) + e1 - 0x3C003C00u;
  return asU32(__hmul2(asH2(r1), asH2(e2)));
}
// Single-factor pure-FP16x2 exp2(x) for common-shifted stepPipe (peaks stored as max - 6.0, so d = S - peaks <= +14.0):
// drops subnormal e2+HMUL2 split via magic=1039.0 (1024+15, 0x640F), clamp -15.0 (orig -21.0 -> exact +0.0).
FL90_DEVI uint32_t ex2h2Fast(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  const uint32_t e = (asU32(z) << 10) & 0x7C007C00u;
  __half2 p = __hfma2(f, __float2half2_rn(0.242641f), __float2half2_rn(0.703554f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + e - 0x3C003C00u;
}
// OPUS 5b41766c EXP_FMA = 5/6: NO peak shift (12 SFU lanes bit-exact to EXP_FMA=0); cubic f16 poly with 2^-7 hardware subnormal rounding.
FL90_DEVI uint32_t ex2h2Mid(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-22.0f));
  const __half2 magic = __float2half2_rn(1046.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.055023193359375f), __float2half2_rn(0.2423095703125f));
  p = __hfma2(f, p, __float2half2_rn(0.693359375f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(__hmul2(asH2(asU32(p) + (asU32(z) << 10) - 0x3D903C00u), __float2half2_rn(0.0078125f)));
}
// OPUS ca76ec26 EXP_FMA = 14: 8-instruction minimax degree-2 quadratic on [-0.5, 0.5] (no HMUL2, no peak shift,
// clamp -15 -> exact +0 on -inf, p(0)=1 exact, max rel err 0.24% on [-13.5, 8], zero negative/non-finite outputs <= 8).
FL90_DEVI uint32_t ex2h2Quad8(uint32_t x) {
  const __half2 hx = __hmax2(asH2(x), __float2half2_rn(-15.0f));
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.2410888671875f), __float2half2_rn(0.70361328125f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  return asU32(p) + (asU32(z) << 10) - 0x3D903C00u;
}
// 3-op non-FTZ fma.rn.relu.f16x2 + shift5 masked PWL exp2 (--approx only):
// bit-identical to clamp(-14.96875) + fma(32, 1503) + <<5 for all non-NaN half pairs d <= +16.0;
// & 0x7FE07FE0u prevents NaN/+inf in one lane from leaking into the companion lane.
FL90_DEVI uint32_t ex2h2Schraud(uint32_t x) {
  uint32_t z;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(x), "r"(0x00200020u), "r"(0x01df01dfu));
  asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(z) : "r"(z));
  return z & 0x7FE07FE0u;
}
// 2-op unmasked non-FTZ fma.rn.relu.f16x2 + shf.l.clamp.b32 PWL exp2 (--approx only):
// ONLY safe when caller guards max/threshold with __hmax2_nan + __hgtu2_mask and checks peaks <= 65472.f in writeOut.
// Bit-identical to ex2h2Schraud on all valid non-NaN half pairs d <= +16.0.
FL90_DEVI uint32_t ex2h2Schraud2(uint32_t x) {
  uint32_t z;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(x), "r"(0x00200020u), "r"(0x01df01dfu));
  asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(z) : "r"(z));
  return z;
}
// k=0 folded 2-op exp2 (--approx only; 0x0224 offset P(0)=4.5 -> 2.03pp TV bound, +7.0f lazy threshold, vScaleK=4):
// Computes ~4.5 * 2^(s - p_eff) directly from raw score s and precomputed b = fma(-peak, 2^-19, 548*2^-24).
// Zero HSUB2, zero MUFU; shf.l.clamp.b32(<<5) routes all shifts to Unit L with zero cross-lane bleed for d <= +14.8.
FL90_DEVI uint32_t ex2h2Fold192s(uint32_t s, uint32_t b) {
  uint32_t r, q;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00200020u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 5;" : "=r"(q) : "r"(r));
  return q;
}
FL90_DEVI uint32_t foldB192s(uint32_t x) {
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80208020u), "r"(0x02240224u));
  return b;
}
// Unscaled-V (vScale=1) folded Schraudolph exp2 bias for FP16-accum P*V at D=64 and D=32 (mixedStream64, shortBias200) (--approx only):
// 0x017f << 5 = 0x2fe0 = 0.123046875 at d=0; 0x3fe0 = 1.96875 at d=+4.0f lazy threshold (common scale cancels in O/l).
FL90_DEVI uint32_t foldBHacc(uint32_t x) {
  uint32_t b;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(b) : "r"(x), "r"(0x80208020u), "r"(0x017f017fu));
  return b;
}
// The peak scores the 16-bit-sum softmax takes (log2 units); one outside sends the fold round again in f32 sums. foldBHacc's offset is within one
// unit (a 32nd of a doubling) of exact at every half from -2036 up to 8192 - below that the constant falls between two halves - and the exponent
// of a score near its peak comes out of one fused multiply-add, so a high peak costs nothing. It was -1024 .. 1000: Chai-1 peaks at 1057 and
// IntelliFold-2 at 2978, and both folded twice. NONE stands for a row without a score yet. (One peak's threshold rounds up: 2047 + 4 is 2052, so a
// weight there can reach 4 where 2 is the most elsewhere; a sum past a half's range is still caught at the end.)
constexpr float HACC_PEAK_LO = -2032.f, HACC_PEAK_HI = 4000.f, HACC_PEAK_NONE = -2033.f;
// Exact nonfinite-preserving magnitude reduction for half2 overflow checks (single HMNMX2.NAN.XORSIGN on sm_86+).
FL90_DEVI uint32_t h2MaxNanAbs(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
  uint32_t r;
  asm("max.NaN.xorsign.abs.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
#else
  return asU32(__hadd2(asH2(a), asH2(b)));
#endif
}
template <int EXP_FMA, int KK, int J>
FL90_DEVI constexpr bool useExpFma() {
  if constexpr (EXP_FMA == 0) return false;
  if constexpr (EXP_FMA == 6) return J == ((KK & 1) ? 2 : 1);
  if constexpr (EXP_FMA == 14) return (KK & 1) ? (J == 1 || J == 2) : (J == ((KK & 2) ? 2 : 1));
  if constexpr (EXP_FMA == 16) return J == 1 || J == 2; // 8/16 = 50% balanced (exact 8:1 FMA:SFU ratio on H100)
  return J == 3;
}
template <int EXP_FMA, int KK, int J>
FL90_DEVI uint32_t evalExpH2(uint32_t d) {
  if constexpr (EXP_FMA == 18) return ex2h2Schraud2(d);
  else if constexpr (EXP_FMA == 17) return ex2h2Schraud(d);
  else if constexpr (!useExpFma<EXP_FMA, KK, J>()) return ex2h2(d);
  else if constexpr (EXP_FMA == 1) return ex2h2Fma(d);
  else if constexpr (EXP_FMA == 5 || EXP_FMA == 6) return ex2h2Mid(d);
  else if constexpr (EXP_FMA == 14 || EXP_FMA == 16) return ex2h2Quad8(d);
  else return ex2h2Fast(d);
}
template <int EXP_FMA, int J>
FL90_DEVI uint32_t evalExpH2K(uint32_t d, int kk) {
  if constexpr (EXP_FMA == 0) return ex2h2(d);
  else if constexpr (EXP_FMA == 18) return ex2h2Schraud2(d);
  else if constexpr (EXP_FMA == 17) return ex2h2Schraud(d);
  else if constexpr (EXP_FMA == 6) {
    if constexpr (J == 1) return (kk & 1) ? ex2h2(d) : ex2h2Mid(d);
    else if constexpr (J == 2) return (kk & 1) ? ex2h2Mid(d) : ex2h2(d);
    else return ex2h2(d);
  } else if constexpr (EXP_FMA == 14) {
    if constexpr (J == 1) return ((kk & 1) || !(kk & 2)) ? ex2h2Quad8(d) : ex2h2(d);
    else if constexpr (J == 2) return ((kk & 1) || (kk & 2)) ? ex2h2Quad8(d) : ex2h2(d);
    else return ex2h2(d);
  } else if constexpr (J != 3) return ex2h2(d);
  else if constexpr (EXP_FMA == 1) return ex2h2Fma(d);
  else if constexpr (EXP_FMA == 5) return ex2h2Mid(d);
  else return ex2h2Fast(d);
}
// H100A 87f3d05: one warp computes 16 rows of P [V | 1] for the 1..16-live-query ninth tile, keeping mmaOL FP32 order.
template <int N>
FL90_DEVI void warpPV16(float* o, float* l, const uint32_t* p, uint32_t vS, int lane) {
  auto mma = [](float* c, const uint32_t* q, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1));
  };
#pragma unroll
  for (int kk = 0; kk < N / 16; ++kk) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t v[4];
      const int row = lane % 16, col = 2 * j + lane / 16;
      const uint32_t addr = vS + kk * 1024 + row * 64 + 16 * (col ^ ((row >> 1) & 3));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr) : "memory");
      mma(o + 8 * j, p + 4 * kk, v[0], v[1]);
      mma(o + 8 * j + 4, p + 4 * kk, v[2], v[3]);
    }
    mma(l, p + 4 * kk, 0x3c003c00, 0x3c003c00);
  }
}
#endif

// K8 (D 32, no gate): the keys e4m3 from gin90's K8 - a 2 KB tile, one k32 product for the scores, Q e4m3 x1/4 in registers
// QQ (with four warpgroups): two rows x two query tiles a block where it was four rows x one
// Q8 (with K8): the queries arrive e4m3 at the fragment's scale (gin90's Q8) and are loaded as they lie, a 2 KB tile a row
// RB (to 512 tokens): the BIAS RESIDENT. The bias of a (head, query-tile / pair) is the same for every row group, and a block
// loads its bias tiles once (<= 128 KB) instead of streaming them every stage. Tightening K8's slot to 2 KB (KV_ROW = 6,144 B,
// all tiles >= 2 KB aligned) lets RB run NST = 4 stages for both AF3 (Q8) and AF2 (f16 Q, noGate), and 1-slot QG lets gated
// D = 32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1) run RB too. SPLIT_TAIL handles odd query-tile counts (QQ = false,
// e.g. 5CAJ n = 261, qt = 5) with 4-head lockstep + tail-steal so zero padded query tiles are computed.
#ifndef LF_SHORT200_FIX4
#define LF_SHORT200_FIX4 1
#endif
template <int R, int NST, int D, bool K8, bool QQ, bool Q8, bool RB, bool GATED = false, int BT = 8, int TQ_OV = 0, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, int YB = 2, int LAST = BK>
struct RBLay {
  static constexpr int KV_B = BK * D * 2;
  static constexpr int K_B = K8 ? (BK * D) : KV_B;
  static constexpr int KV_ROW = K_B + KV_B;
  // In the resident K/V schedule each consumer takes a different query tile of one row.
  // TQ_OV > 0 overrides the query-tile sharing factor (e.g. 3 or 4 query tiles sharing one row's K/V on D=64).
  static_assert(!KEEP_KV || (R == 4 && D == 32 && !RB && !QQ && !GATED &&
                             K8 == Q8 && NO_GATE == !K8 && BT == (K8 ? 16 : 12)));
  static_assert(!LONG_BIAS || (R == 4 && (D == 32 || D == 16) && RB && (!QQ || (D == 32 && BT <= 10)) && !GATED &&
                               (D == 16 ? (!K8 && !Q8 && !NO_GATE) : (K8 == Q8 && NO_GATE == !K8)) && !KEEP_KV));
  static constexpr int TQ = KEEP_KV ? R : (TQ_OV > 0 ? TQ_OV : (QQ ? (R == 3 ? 3 : 2) : 1));
  static constexpr int RR = R / TQ;
  static constexpr int STG = (RB ? 0 : TQ * BIAS_B) + (KEEP_KV ? 0 : RR * KV_ROW);
  static constexpr int Q_B = Q8 ? (BQ * D) : KV_B;
  static constexpr int G_B = (GATED && K8 && Q8) ? (BQ * D) : KV_B;
  static constexpr int QSTR = (GATED || (!K8 && !NO_GATE)) ? (Q_B + G_B) : Q_B;
  static constexpr int QGB = R * QSTR;
  static constexpr bool HALF_Y = (LONG_BIAS && !K8) || (D == 64 && R == 4 && MIXED && !RB && YB == 2) || (D == 64 && R == 4 && !K8 && NST >= 3);
  static constexpr bool ZERO_Y = (YB == 2 && (D == 16 || D == 32 || D == 64));
  static constexpr bool MIXED_S2 = (MIXED && !RB && D == 64 && !K8);
  static constexpr bool MG = MIXED && RB && (GATED || (!K8 && !NO_GATE));
  static constexpr bool MED2Q = LONG_BIAS && QQ && BT == 10 && D == 32;
  static constexpr bool MED4D = MED2Q && !K8;
  static constexpr bool SHORT200 = RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && NST == 4 && BT == 4 && D == 32;
  static constexpr bool D16_OPT = D == 16 && R == 4 && !K8 && !Q8 && !GATED && (LONG_BIAS || (!RB && NST == 4));
  static constexpr int QSLOTS = (MG || (MIXED && (BT == 22 || (!RB && D == 64))) || LONG_BIAS || KEEP_KV || ((RB || TQ >= 3) && !K8 && !SHORT200) || (D == 64 && R == 4 && (!K8 || NST >= 4))) ? 1 : 2;
  // Nine tiles (513..528) and five tiles (257..272) use fixed ring slots plus a dedicated fifth tail slot (H100A ebe663a8, OPUS a13cd97f/5dc727b0/765f0560).
  // E8 9-tile (FIXED8) uses 5 full slots; 16-bit 9-tile (FIXED16) uses 4 full slots + compact 16-key tail K/V & bias;
  // 5-tile (FIXED5, 8-bit & 16-bit) uses 4 full slots + compact 16-key tail K/V (V-first 1024B-aligned) with full bias.
  static constexpr bool FIXED8       = MIXED && RB &&  K8 && !GATED  && NST == 4 && BT == 18 && LAST == 16;
  static constexpr bool FIXED16      = MIXED && RB && !K8 && NO_GATE && NST == 4 && BT == 18 && LAST == 16;
  static constexpr bool FIXED5       = MIXED && RB && !MG            && NST == 4 && BT == 10 && LAST == 16;
  static constexpr bool FIXED        = FIXED8 || FIXED16 || FIXED5;
  static constexpr bool COMPACT_KV   = FIXED16 || FIXED5;
  static constexpr bool COMPACT_BIAS = FIXED16 || (MG && !K8 && BT == 18 && LAST == 16);
  // H100A 115d4ef6 / 9fc9478c / 966e2dd1: 13 tiles (769..832) do 4 laps of a 3-stage ring; compact half/E8 uses a 4th slot, wide half wraps to slot 0.
  static constexpr bool THIRTEEN = LONG_BIAS && BT == 13;
  static constexpr bool WRAP13 = THIRTEEN && !K8 && LAST > 16;
  static_assert(!THIRTEEN || NST == 3, "flash90 THIRTEEN requires 3 stages");
  static constexpr int EXTRA = THIRTEEN ? (K8 ? STG : (WRAP13 ? 0 : (STG / 4))) : 0;
  static constexpr int SLOTS = NST + (FIXED ? 1 : 0) + (THIRTEEN && !WRAP13 ? 1 : 0);
  static constexpr int K_B_T = K8 ? (16 * D) : (16 * D * 2);
  static constexpr int V_B_T = 16 * D * 2;
  static constexpr int KV_ROW_T = K_B_T + V_B_T;
  static constexpr int BIAS_T = BQ * 16 * 2;
  static constexpr int BIAS_PLANE = COMPACT_BIAS ? (8 * BIAS_B + BIAS_T) : ((BT / 2) * BIAS_B);
  // Paired queries use two K/V rows and two bias planes. A singleton uses four rows and one plane (H100A 0a86c84).
  // For D=64 streaming MIXED (!RB), paired CTAs run 2Q x 2R (NST stages) and singleton CTAs run 1Q x 4R (3s 8-bit / 2s 16-bit).
  static constexpr int MIXED_P = COMPACT_KV
      ? (NST * 2 * KV_ROW + 2 * KV_ROW_T + 2 * BIAS_PLANE)
      : COMPACT_BIAS
      ? (SLOTS * 2 * KV_ROW + 2 * BIAS_PLANE)
      : (SLOTS * 2 * KV_ROW + (RB ? BT * BIAS_B + (!MG && BT == 10 && !K8 ? 8192 : 0) : NST * 2 * BIAS_B));
  static constexpr int MIXED_S = COMPACT_KV
      ? (NST * 4 * KV_ROW + 4 * KV_ROW_T + BIAS_PLANE)
      : COMPACT_BIAS
      ? (SLOTS * 4 * KV_ROW + BIAS_PLANE)
      : ((RB ? SLOTS : (MIXED_S2 ? 2 : 3)) * 4 * KV_ROW + (RB ? BT / 2 * BIAS_B : (MIXED_S2 ? 2 : 3) * BIAS_B));
  static constexpr int MIXED_RING = (MIXED_P > MIXED_S ? MIXED_P : MIXED_S);
  static_assert(!MIXED || !RB || MIXED_S <= MIXED_RING);
  static_assert(!FIXED8  || MIXED_S <= MIXED_P);
  static_assert(!FIXED16 || MIXED_RING == 206848);
  static_assert(!FIXED5  || (K8 ? MIXED_RING == 145408 : MIXED_RING == 180224));
  static constexpr int O_ONES = MIXED ? MIXED_RING : NST * STG + EXTRA + (KEEP_KV ? BT * KV_ROW : 0);
  static constexpr int O_QGS = O_ONES + 2048;
  static constexpr int O_YS = O_QGS + QSLOTS * QGB;
  static constexpr int O_BIASR = O_YS + (ZERO_Y ? 0 : R * BQ * D * (HALF_Y ? (YB / 2) : YB));
  static constexpr int BIASR_T = TQ * BT;
  static constexpr int O_BARS = RB && !MIXED ? O_BIASR + BIASR_T * BIAS_B : O_BIASR;
  static constexpr bool LB_SMEM = LONG_BIAS && (BT != 13);
  static constexpr int O_LB = O_BARS + (2 * SLOTS + 2 * QSLOTS + 2) * 8;
  static constexpr int BYTES = O_LB + (LB_SMEM ? 16 : 0);
  // H100A 7e005126: streamed E4M3 grids use a full 128-thread producer warpgroup and overlap PV across 16-key groups.
  static constexpr bool STREAM_E8 = K8 && Q8 && !GATED && !RB && !KEEP_KV && D == 32 && NST >= 5;
  // H100A 31bcd0bd / OPUS f2c31a65 / fdfea515: stream rows with 1 Q box + 1 K/V 4D box + 128-thr producer WG (1Q or 2Q, NST=3 or 4).
  static constexpr bool STREAM_HALF = NO_GATE && !RB && !KEEP_KV;
  static_assert(!STREAM_HALF || (R == 4 && (TQ == 1 || TQ == 2) && (NST == 3 || NST == 4)));
  // H100A ddd922a + OPUS 8d6a55f4/f2c31a65/fdfea515 + H100A 31bcd0bd + 7e005126 + 9fc9478c/966e2dd1: pipelined 128-thr producer WG.
  static constexpr bool PIPE = STREAM_E8 || STREAM_HALF || THIRTEEN || MED2Q || SHORT200 || D16_OPT || (MIXED && RB && ((NST == 4 && LAST < BK && (K8 || LAST == 16)) || (MG && !K8 && NST == 3 && LAST == 16)));
  // (five consumer groups, R=4 D=64, or PIPE: the loads a whole warpgroup, so setmaxnreg moves registers to the consumers)
  static constexpr int THREADS = R * 128 + ((R == 5 || (R == 4 && D == 64) || PIPE) ? 128 : 32);
};
static_assert(RBLay<4, 4, 32, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s (Q8) smem");
static_assert(RBLay<4, 3, 32, true, false, true, true>::BYTES <= 232448, "flash90 RB 1Q (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false>::BYTES <= 232448, "flash90 QQ 4s (Q8) smem");
static_assert(RBLay<4, 4, 32, true, true, false, true>::BYTES <= 232448, "flash90 RB 4s (AF2) smem");
static_assert(RBLay<4, 4, 32, true, true, false, false>::BYTES <= 232448, "flash90 QQ 4s (AF2) smem");
static_assert(RBLay<4, 3, 32, false, true, false, true>::BYTES <= 232448, "flash90 RB (D=32 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 1Q 4s 2Q (D=32 Q8/G8 gated) smem");
static_assert(RBLay<4, 4, 32, true, true, true, false, true>::BYTES <= 232448, "flash90 QQ 4s (D=32 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, true, true>::BYTES <= 232448, "flash90 RB 4s 2Q (D=64 Q8/G8 gated) smem");
static_assert(RBLay<2, 4, 64, true, false, true, false, true>::BYTES <= 232448, "flash90 4s (D=64 Q8/G8 gated) smem");

template <int R, int NST, class OT, int MB = 1, int D = 32, bool K8 = false, bool QQ = false, bool Q8 = false, bool RB = false, bool SPLIT_TAIL = false, bool GATED = false, bool SHORT_K = false, int BT = 8, bool ROW_HEADS = false, int TQ_OV = 0, int TAIL_K = 16, bool NO_GATE = false, bool KEEP_KV = false, bool LONG_BIAS = false, bool MIXED = false, bool CL2 = false, bool PEAKS = false, int EXP_FMA = 0>
__global__ void __launch_bounds__(R * 128 + ((R == 5 || (R == 4 && D == 64) || (K8 && Q8 && !GATED && !RB && !KEEP_KV && D == 32 && NST >= 5) || (NO_GATE && !RB && !KEEP_KV) || (LONG_BIAS && BT == 13) || (LONG_BIAS && QQ && BT == 10 && D == 32) || (RB && QQ && ((NO_GATE && !K8) || (K8 && Q8 && !GATED)) && NST == 4 && BT == 4 && D == 32) || (D == 16 && R == 4 && !K8 && !Q8 && !GATED && (LONG_BIAS || (!RB && NST == 4))) || (MIXED && RB && ((NST == 4 && TAIL_K < BK && (K8 || TAIL_K == 16)) || (!K8 && !NO_GATE && NST == 3 && TAIL_K == 16)))) ? 128 : 32), MB) flash90K(const __grid_constant__ Params p)
#if LF_OWN(1)
{
#if LF_FL90
  static_assert(!NO_GATE || (!GATED && !K8 && D == 32));
  static_assert(!CL2 || (MIXED && RB), "flash90 CL2 requires MIXED RB");
  using L = RBLay<R, NST, D, K8, QQ, Q8, RB, GATED, BT, TQ_OV, NO_GATE, KEEP_KV, LONG_BIAS, MIXED, (int)sizeof(OT), TAIL_K>;
  constexpr bool fixed = L::FIXED, fixed5 = L::FIXED5, compactKV = L::COMPACT_KV, compactBias = L::COMPACT_BIAS, mg = L::MG;
  constexpr bool long13 = L::THIRTEEN, long13Tail16 = long13 && !K8 && !L::WRAP13;
  constexpr bool stream32 = (R == 4 && D == 32 && !RB && !KEEP_KV && !LONG_BIAS && !MIXED && (NO_GATE || (K8 && Q8 && !GATED)));
  // H100A d378f349: 6-stage streamed FP8 keeps 4 cycling slots + 2 dedicated tail slots so full tiles have constant ring offsets.
  constexpr int panel = (NST == 6 && stream32 && K8) ? BT : 0;
  static_assert(!panel || (panel == 16 || panel == 20));
  constexpr bool reloadBias = SPLIT_TAIL || mg;
  constexpr bool Q_LDSM = ((MIXED || long13) && TAIL_K == 16 && D == 32 && (K8 == Q8))
                       || (LF_SHORT200_FIX4 && L::SHORT200);
  constexpr int tailT = fixed5 ? 4 : 8;
  constexpr int KV_B = L::KV_B, K_B = L::K_B, KV_ROW = L::KV_ROW;
  constexpr int RR = L::RR, TQ = L::TQ, STG = L::STG, QSTR = L::QSTR, QGB = L::QGB, QSLOTS = L::QSLOTS;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::O_BARS);
  uint64_t* empty = full + L::SLOTS;
  uint64_t* qFull = empty + L::SLOTS;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint64_t* bBar = qEmpty + QSLOTS;
  uint64_t* bEmpty = bBar + 1;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31, n = p.n;
  const int QT = ((n + BQ - 1) / BQ + TQ - 1) / TQ, RG = (p.rows + RR - 1) / RR;
  const int tiles = long13 ? 13 : ((MIXED && RB && TAIL_K == 16) ? (BT / 2) : ((n + BK - 1) / BK));
  const int Wd = (MIXED && RB && !mg ? 4 : p.heads) * D;
  const int qt1All = (n + BQ - 1) / BQ;
  const int queries = (MIXED && RB && TAIL_K == 16) ? (BT / 2) : QT;
  const int pairedB = BT == 22 ? 5 : (queries == 5 ? 11 : queries == 7 ? 8 : 6);
  const int singleB = BT == 22 ? 3 : (queries == 5 ? 6 : 4);
  const int boundary = (MIXED && (!RB || mg)) ? (p.items > 0 ? p.items : (int)gridDim.x) : ((queries >> 1) * 4 * pairedB);
  const bool paired = MIXED && (int)blockIdx.x < boundary;
  const int queryTiles = paired ? 2 : TQ;
  const int biasPlaneBytes = compactBias ? L::BIAS_PLANE : (tiles * BIAS_B);
  int* sLB = reinterpret_cast<int*>(smem + L::O_LB);
  if (tid == 0) {
    for (int s = 0; s < L::SLOTS; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    if constexpr (RB) { barInit(bBar, 1); if constexpr (reloadBias) barInit(bEmpty, 4 * R); }
    if constexpr (L::LB_SMEM) {
      const int lbPairs = p.heads * QT, lbSets = (int)gridDim.x / lbPairs;
      const int lbMain = lbSets * lbPairs, lbSpare = (int)gridDim.x - lbMain;
      const int lbChunk = min(RG / lbSets, (RG * lbPairs + 2 * lbSpare + (int)gridDim.x - 1) / (int)gridDim.x);
      const int lbLeft = RG - lbChunk * lbSets;
      const int lbJ = (int)blockIdx.x - lbMain;
      sLB[0] = lbChunk;
      sLB[1] = lbLeft;
      sLB[2] = lbSpare ? lbJ * lbLeft * lbPairs / lbSpare : 0;
      sLB[3] = lbSpare ? (lbJ + 1) * lbLeft * lbPairs / lbSpare : 0;
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (CL2) barExpect(bBar, queryTiles * biasPlaneBytes);
  }
  {   // the ones operand (any layout: every element is 1)
    uint32_t* o = reinterpret_cast<uint32_t*>(smem + L::O_ONES);
    for (int i = tid; i < 512; i += L::THREADS) o[i] = 0x3C003C00u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  // the block's k-th work item: (query tile or pair, first row, head)
  const int NC = RB ? p.heads * QT : 1, cmb0 = RB ? (int)(blockIdx.x % NC) : 0, jj0 = RB ? (int)(blockIdx.x / NC) : 0;
  const int JJ0 = RB ? ((int)gridDim.x - cmb0 + NC - 1) / NC : 1;
#ifndef LF_FL_DIVFREE
#define LF_FL_DIVFREE 1
#endif
#if LF_FL_DIVFREE
  // Precompute per-CTA SPLIT_TAIL bounds once with unsigned arithmetic (eliminates signed in-loop divisions & spills).
  // Strictly gated on !MIXED && !LONG_BIAS && !KEEP_KV so LONG_BIAS+SPLIT_TAIL (L=600) keeps its exact LONG_BIAS schedule.
  constexpr bool isSplitTail = RB && SPLIT_TAIL && !MIXED && !LONG_BIAS && !KEEP_KV;
  int qtFix = 0, stH0 = 0, stRg0 = 0, stNIter = 0, stTailPerH = 0;
  bool stIsTail = false;
  if constexpr (isSplitTail) {
    const unsigned uG = (unsigned)gridDim.x / (unsigned)QT;
    const unsigned uB = (unsigned)blockIdx.x;
    qtFix = (int)(uB % (unsigned)QT);
    const unsigned uGrp = uB / (unsigned)QT;
    const unsigned uH = (unsigned)p.heads;
    const unsigned uQ = uG / uH;
    if (uGrp < uG && uQ > 0u) {
      const unsigned uRem = uG - uQ * uH;
      if (uRem == 0u) {
        const unsigned set = uGrp / uH;
        stH0 = (int)(uGrp - set * uH);
        const int r0 = (int)(((unsigned)RG * set) / uQ);
        const int r1 = (int)(((unsigned)RG * (set + 1u)) / uQ);
        stRg0 = r0; stNIter = r1 - r0;
      } else {
        const unsigned mF = (uH * (unsigned)RG) / uG;
        const unsigned mC = (mF + 1u <= (unsigned)RG / uQ) ? (mF + 1u) : mF;
        const unsigned tF = (uH * ((unsigned)RG - uQ * mF) + uRem - 1u) / uRem;
        const unsigned tC = (uH * ((unsigned)RG - uQ * mC) + uRem - 1u) / uRem;
        const unsigned mainPer = ((mC > tC ? mC : tC) < (mF > tF ? mF : tF)) ? mC : mF;
        const unsigned mEnd = uQ * mainPer;
        const unsigned tPerH = (unsigned)RG - mEnd;
        stTailPerH = (int)tPerH;
        if (uGrp < uQ * uH) {
          const unsigned set = uGrp / uH;
          stH0 = (int)(uGrp - set * uH);
          stRg0 = (int)(set * mainPer);
          stNIter = (int)mainPer;
        } else {
          const unsigned tTot = uH * tPerH;
          const unsigned tIdx = uGrp - uQ * uH;
          const unsigned it0 = (tTot * tIdx) / uRem;
          const unsigned it1 = (tTot * (tIdx + 1u)) / uRem;
          stNIter = (int)(it1 - it0);
          if (stNIter > 0 && tPerH > 0u) {
            stH0 = (int)(it0 / tPerH);
            stRg0 = (int)(mEnd + (it0 - (unsigned)stH0 * tPerH));
            stIsTail = true;
          }
        }
      }
    }
  }
#else
  const int G = SPLIT_TAIL ? ((int)gridDim.x / QT) : 1;
  const int qtFix = SPLIT_TAIL ? ((int)blockIdx.x % QT) : 0;
  const int grp = SPLIT_TAIL ? ((int)blockIdx.x / QT) : 0;
  const int Q = SPLIT_TAIL ? (G / p.heads) : 1;
  const int rem = SPLIT_TAIL ? (G - Q * p.heads) : 0;
  const int mainPerF = (SPLIT_TAIL && rem > 0) ? (int)(((long long)p.heads * RG) / G) : 0;
  const int mainPerC = (SPLIT_TAIL && rem > 0) ? ((mainPerF + 1 <= RG / Q) ? (mainPerF + 1) : mainPerF) : 0;
  const int tailMaxF = (SPLIT_TAIL && rem > 0) ? (p.heads * (RG - Q * mainPerF) + rem - 1) / rem : 0;
  const int tailMaxC = (SPLIT_TAIL && rem > 0) ? (p.heads * (RG - Q * mainPerC) + rem - 1) / rem : 0;
  const int mainPer = (SPLIT_TAIL && rem > 0) ? ((mainPerC > tailMaxC ? mainPerC : tailMaxC) < (mainPerF > tailMaxF ? mainPerF : tailMaxF) ? mainPerC : mainPerF) : 0;
  const int mainEnd = (SPLIT_TAIL && rem > 0) ? (Q * mainPer) : RG;
  const int tailPerH = (SPLIT_TAIL && rem > 0) ? (RG - mainEnd) : 0;
  const int tailTot = (SPLIT_TAIL && rem > 0) ? (p.heads * tailPerH) : 0;
  const int tIdx = SPLIT_TAIL ? (grp - Q * p.heads) : 0;
  const int tIt0 = (SPLIT_TAIL && rem > 0) ? (tailTot * tIdx) / rem : 0;
  const int tIt1 = (SPLIT_TAIL && rem > 0) ? (tailTot * (tIdx + 1)) / rem : 0;
#endif
  // Spread complete (query tile, head) sets across the card (H100A 04f2748).
  const int pairs = p.heads * QT, sets = LONG_BIAS ? (int)gridDim.x / pairs : 0;
  const int mainBlocks = sets * pairs, spare = (int)gridDim.x - mainBlocks;
  const int chunk = (LONG_BIAS && !L::LB_SMEM) ? min(RG / sets, (RG * pairs + 2 * spare + (int)gridDim.x - 1) / (int)gridDim.x) : 0;
  const int left = (LONG_BIAS && !L::LB_SMEM) ? (RG - chunk * sets) : 0;
  const int j = LONG_BIAS ? ((int)blockIdx.x - mainBlocks) : 0;
  const int lo = (LONG_BIAS && !L::LB_SMEM && spare) ? j * left * pairs / spare : 0;
  const int hi = (LONG_BIAS && !L::LB_SMEM && spare) ? (j + 1) * left * pairs / spare : 0;
  // Pair adjacent query tiles over two rows, then use four rows for the odd tile (H100A 0a86c84 / 782c29d / e7792a9).
  // For D=64 streaming MIXED (!RB), p.items carries the paired/singleton CTA boundary for any grid and any length.
  static_assert(!MIXED || (RB ? (R == 4 && D == 32 && !QQ && !SPLIT_TAIL &&
                                 Q8 == K8 && (!GATED || K8) && (BT == 10 || BT == 14 || BT == 18 || (BT == 22 && K8 && !GATED && NST == 2)) &&
                                 SHORT_K == (TAIL_K < BK) && !LONG_BIAS && !KEEP_KV)
                              : (R == 4 && D == 64 && !QQ && !SPLIT_TAIL &&
                                 Q8 == K8 && GATED == K8 && !LONG_BIAS && !KEEP_KV)));
  const int rowCount = paired ? 2 : ((MIXED && !RB) ? R : RR);
  const int stageBytes = MIXED ? ((RB ? 0 : queryTiles * BIAS_B) + rowCount * KV_ROW) : STG;
  const int tailOff = compactKV ? (NST * stageBytes) : 0;
  const int biasOffset = compactKV ? (tailOff + rowCount * L::KV_ROW_T) : (MIXED ? L::SLOTS * stageBytes : L::O_BIASR);
  const unsigned mId = (unsigned)blockIdx.x - (paired ? 0u : (unsigned)boundary);
  const unsigned mBlk = (unsigned)(paired ? pairedB : singleB);
  const unsigned mGroup = (MIXED && RB && !mg) ? (mId / mBlk) : 0u;
  const int mPart0 = (MIXED && RB && !mg) ? (int)(mId - mGroup * mBlk) : 0;
  // General-heads gated MIXED RB (MG): LONG_BIAS-style balanced main + spare CTA split across all SMs for any head count.
  const int mgGroups = mg ? (paired ? ((queries >> 1) * p.heads) : p.heads) : 1;
  const int mgCTAs   = mg ? (paired ? boundary : ((int)gridDim.x - boundary)) : 1;
  const int mgBid    = mg ? (int)mId : 0;
  const int mgRG     = mg ? ((p.rows + rowCount - 1) / rowCount) : 1;
  const int mgSets   = mg ? (mgCTAs / mgGroups) : 1;
  const int mgMainB  = mg ? (mgSets * mgGroups) : 0;
  const int mgSpare  = mg ? (mgCTAs - mgMainB) : 0;
  const int mgChunk  = mg ? min(mgRG / mgSets, (mgRG * mgGroups + 2 * mgSpare + mgCTAs - 1) / mgCTAs) : 0;
  const int mgLeft   = mg ? (mgRG - mgChunk * mgSets) : 0;
  const int mgJ      = mg ? (mgBid - mgMainB) : 0;
  const int mgLo     = (mg && mgSpare) ? (mgJ * mgLeft * mgGroups / mgSpare) : 0;
  const int mgHi     = (mg && mgSpare) ? ((mgJ + 1) * mgLeft * mgGroups / mgSpare) : 0;
  auto itemAt = [&](uint32_t kk, int& qt, int& row0, int& h, int& cmb) -> bool {
    if constexpr (MIXED && !RB) {
      if (paired) {
        const int nPairQ = qt1All / 2;
        const long long nPairIt = (long long)nPairQ * ((p.rows + 1) / 2) * p.heads;
        const long long it = (long long)blockIdx.x + (long long)kk * (long long)boundary;
        if (it >= nPairIt) return false;
        qt = (int)(it % nPairQ) * 2;
        const int rest = (int)(it / nPairQ);
        row0 = (rest / p.heads) * 2;
        h = rest % p.heads;
        cmb = h;
        return true;
      } else {
        const long long nOddIt = (qt1All & 1) ? (long long)((p.rows + 3) / 4) * p.heads : 0;
        const int nSing = (int)gridDim.x - boundary;
        const long long it = (long long)((int)blockIdx.x - boundary) + (long long)kk * (long long)nSing;
        if (it >= nOddIt) return false;
        qt = qt1All - 1;
        row0 = (int)(it / p.heads) * 4;
        h = (int)(it % p.heads);
        cmb = h;
        return true;
      }
    } else if constexpr (mg) {
      int g, rg;
      if (mgSpare == 0) {
        const int s = mgBid / mgGroups;
        const int r0 = (mgRG * s) / mgSets, r1 = (mgRG * (s + 1)) / mgSets;
        if (r0 + (int)kk >= r1) return false;
        g = mgBid % mgGroups;
        rg = r0 + (int)kk;
      } else if (mgJ < 0) {
        if ((int)kk >= mgChunk) return false;
        g = mgBid % mgGroups;
        rg = (mgBid / mgGroups) * mgChunk + (int)kk;
      } else {
        const int it = mgLo + (int)kk;
        if (!mgLeft || it >= mgHi) return false;
        g = it / mgLeft;
        rg = mgSets * mgChunk + it - g * mgLeft;
      }
      qt = paired ? ((g / p.heads) * 2) : (queries - 1);
      h = g % p.heads;
      cmb = g;
      row0 = rg * rowCount;
      return row0 < p.rows;
    } else if constexpr (MIXED) {
      qt = paired ? ((int)(mGroup >> 2) * 2) : (BT == 22 ? 10 : (queries - 1));
      h = (int)(mGroup & 3u);
      cmb = h;
      row0 = rowCount * ((int)kk * (int)mBlk + mPart0);
      return row0 < p.rows;
    } else if constexpr (LONG_BIAS) {
      const int lbChunk = L::LB_SMEM ? sLB[0] : chunk;
      const int lbLeft  = L::LB_SMEM ? sLB[1] : left;
      if (j < 0) {
        if ((int)kk >= lbChunk) return false;
        cmb = (int)blockIdx.x % pairs;
        row0 = ((int)blockIdx.x / pairs * lbChunk + (int)kk) * RR;
      } else {
        const int it = (L::LB_SMEM ? sLB[2] : lo) + (int)kk;
        if (it >= (L::LB_SMEM ? sLB[3] : hi)) return false;
        cmb = it / lbLeft;
        row0 = (sets * lbChunk + it - cmb * lbLeft) * RR;
      }
      qt = cmb / p.heads; h = cmb % p.heads;
      return true;
    } else if constexpr (KEEP_KV) {
      qt = (int)kk;
      row0 = (int)(blockIdx.x / 4);
      h = (int)(blockIdx.x % 4);
      cmb = 0;
      return (int)kk < QT;
    } else if constexpr (RB && SPLIT_TAIL) {
#if LF_FL_DIVFREE
      if ((int)kk >= stNIter) return false;
      qt = qtFix;
      int rg = stRg0 + (int)kk, hh = stH0;
      if (stIsTail) {
        while (rg >= RG) { rg -= stTailPerH; ++hh; }
      }
      h = hh; row0 = rg * RR; cmb = hh;
      return true;
#else
      if (grp >= G) return false;
      if (rem == 0) {
        const int set = grp / p.heads;
        h = grp - set * p.heads;
        const int r0 = (RG * set) / Q, r1 = (RG * (set + 1)) / Q;
        const int rg = r0 + (int)kk;
        if (rg >= r1) return false;
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      }
      if (grp < Q * p.heads) {
        if ((int)kk >= mainPer) return false;
        const int set = grp / p.heads;
        h = grp - set * p.heads;
        const int rg = set * mainPer + (int)kk;
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      } else {
        const int it = tIt0 + (int)kk;
        if (it >= tIt1) return false;
        h = it / tailPerH;
        const int rg = mainEnd + (it - h * tailPerH);
        qt = qtFix; row0 = rg * RR; cmb = h;
        return true;
      }
#endif
    } else if constexpr (RB) {
      const int rg = jj0 + (int)kk * JJ0;
      qt = cmb0 % QT; h = cmb0 / QT; row0 = rg * RR; cmb = cmb0;
      return rg < RG;
    } else {
      const long long it = (long long)blockIdx.x + (long long)kk * (long long)gridDim.x;
      if (it >= p.items) return false;
      qt = (int)(it % QT); const int rest = (int)(it / QT);
      if constexpr (ROW_HEADS) {
        row0 = (rest / p.heads) * RR; h = rest % p.heads;
      } else {
        row0 = (rest % RG) * RR; h = rest / RG;
      }
      cmb = h * QT + qt;
      return true;
    }
  };
  // a persistent block: work items blockIdx.x, + gridDim.x, ... - (head, row group, query tile), the query tile fastest, so the
  // blocks in flight share their rows' K and V - and the ring runs on across them: an item's queries, gates and first tiles
  // are in shared memory before the one ahead of it is done
  if (wg == R) {                          // ---- the loads
    if constexpr (R == 5) { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
    if constexpr (R == 4 && D == 64) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    if constexpr (L::PIPE) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    if ((tid & 127) == 0) {
      auto runProd = [&](auto msMode) {
      constexpr int MS = decltype(msMode)::value;
      constexpr int PNST = (MS == 2) ? (L::MIXED_S2 ? 2 : 3) : NST;
      constexpr int PQT = (MS == 1) ? 2 : ((MS == 2) ? 1 : TQ);
      constexpr int PRR = (MS == 1) ? 2 : ((MS == 2) ? R : RR);
      constexpr int PSTG = (MS > 0) ? (PQT * BIAS_B + PRR * KV_ROW) : STG;
      auto pItemAt = [&](uint32_t kk, int& qt, int& row0, int& h, int& cmb) -> bool {
        if constexpr (MS == 1) {
          const int nPairQ = qt1All / 2;
          const long long nPairIt = (long long)nPairQ * ((p.rows + 1) / 2) * p.heads;
          const long long it = (long long)blockIdx.x + (long long)kk * (long long)boundary;
          if (it >= nPairIt) return false;
          qt = (int)(it % nPairQ) * 2;
          const int rest = (int)(it / nPairQ);
          row0 = (rest / p.heads) * 2; h = rest % p.heads; cmb = h;
          return true;
        } else if constexpr (MS == 2) {
          const long long nOddIt = (qt1All & 1) ? (long long)((p.rows + 3) / 4) * p.heads : 0;
          const int nSing = (int)gridDim.x - boundary;
          const long long it = (long long)((int)blockIdx.x - boundary) + (long long)kk * (long long)nSing;
          if (it >= nOddIt) return false;
          qt = qt1All - 1; row0 = (int)(it / p.heads) * 4; h = (int)(it % p.heads); cmb = h;
          return true;
        } else {
          return itemAt(kk, qt, row0, h, cmb);
        }
      };
      uint32_t u = 0, k = 0;
      uint32_t bPhase = 0; (void)bPhase;
      int curCmb = -1; (void)curCmb;
      auto issueQG = [&](uint32_t kk) {
        int qt, row0, h, cmb;
        if (!pItemAt(kk, qt, row0, h, cmb)) return;
        const int q0 = qt * TQ * BQ;
        const int qs = (QSLOTS == 1) ? 0 : (int)(kk & 1);
        if (kk >= (uint32_t)QSLOTS) barWait(qEmpty + qs, ((kk / (uint32_t)QSLOTS) - 1u) & 1u);
        const uint32_t qg = su(smem) + L::O_QGS + qs * QGB;
        barExpect(qFull + qs, (GATED || (!K8 && !NO_GATE && !p.noGate)) ? R * (L::Q_B + L::G_B) : R * L::Q_B);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const int dq = (MS > 0) ? (r / PRR) : (paired ? r / 2 : r / RR);
          const int dr = (MS > 0) ? (r % PRR) : (paired ? r % 2 : r % RR);
          if constexpr (L::STREAM_HALF) {
            if (!r) {
#pragma unroll
              for (int dq2 = 0; dq2 < TQ; ++dq2) tma3(qg + dq2 * RR * QSTR, &p.mq8, qFull + qs, h * D, q0 + dq2 * BQ, row0);
            }
          } else if constexpr (Q8) tma3(qg + r * QSTR, Q_LDSM ? &p.mk8 : &p.mq8, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          else tma3(qg + r * QSTR, Q_LDSM ? &p.mq : &p.mg, qFull + qs, h * D, q0 + dq * BQ, row0 + dr);
          if constexpr (GATED && K8 && Q8) {
            tma3(qg + r * QSTR + L::Q_B, &p.mq8, qFull + qs, 6 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (GATED) {
            tma3(qg + r * QSTR + L::Q_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr);
          } else if constexpr (!K8 && !NO_GATE) {
            if (!p.noGate) { tma3(qg + r * QSTR + KV_B, &p.mg, qFull + qs, 3 * Wd + h * D, q0 + dq * BQ, row0 + dr); }
          }
        }
      };
      int qt, row0, h, cmb;
      if constexpr (RB && !reloadBias) {   // the pair's bias, once
        if (pItemAt(0, qt, row0, h, cmb)) {
          if constexpr (CL2) {
            const int rank = (int)(blockIdx.x & 1u);
            const bool pairOk = (unsigned)(mPart0 + (rank ? -1 : 1)) < mBlk;
            if (pairOk) {
              for (int tq = 0; tq < queryTiles; ++tq)
                for (int t = ((rank + tq * tiles) & 1); t < tiles; t += 2)
                  tma3Mcast(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                            (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h, 3u);
            } else {
              for (int tq = 0; tq < queryTiles; ++tq)
                for (int t = 0; t < tiles; ++t)
                  tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                       (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            }
          } else {
            barExpect(bBar, queryTiles * biasPlaneBytes);
            for (int tq = 0; tq < queryTiles; ++tq)
              for (int t = 0; t < tiles; ++t)
                tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                     (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
          }
        }
      }
      issueQG(0);
      const int tIssueQ = L::WRAP13 ? 1 : ((tiles > 2) ? 2 : (tiles - 1));
      for (; pItemAt(k, qt, row0, h, cmb); ++k) {
        const int q0 = qt * TQ * BQ;
        if constexpr (RB && reloadBias) {
          if (cmb != curCmb) {
            if (curCmb != -1) barWait(bEmpty, (bPhase - 1u) & 1u);
            barExpect(bBar, queryTiles * biasPlaneBytes);
            for (int tq = 0; tq < queryTiles; ++tq)
              for (int t = 0; t < tiles; ++t)
                tma3(su(smem) + biasOffset + tq * biasPlaneBytes + t * BIAS_B,
                     (compactBias && t == 8) ? &p.mq8 : &p.mb, bBar, t * BK, (qt * TQ + tq) * BQ, h);
            curCmb = cmb; ++bPhase;
          }
        }
        if constexpr (QSLOTS == 2) issueQG(k + 1);
        auto prodTile = [&](int t) {
          const int s = panel ? (t < panel ? (t & 3) : (t - panel + 4))
                      : L::WRAP13 ? (t % NST)
                      : long13 ? (t == 12 ? 3 : (t % 3))
                      : (fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % PNST));
          const bool reuse = panel ? (k > 0 || (t >= 4 && t < panel))
                           : long13 ? (k > 0 || (t >= 3 && (L::WRAP13 || t < 12)))
                           : fixed5 ? (k > 0)
                           : fixed ? (k > 0 || (t >= 4 && t < 8))
                           : (u >= (uint32_t)PNST);
          if (reuse) {
            const uint32_t ph = panel ? ((t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k) - 1u)
                              : L::WRAP13 ? ((uint32_t)(t / NST) + ((t % NST == 0) ? k : 0u) - 1u)
                              : long13 ? (t == 12 ? (k - 1u) : (uint32_t)(t / 3 - 1))
                              : fixed5 ? (k - 1u)
                              : fixed ? (t == 8 ? (k - 1u) : (uint32_t)(t < 4))
                              : ((u / PNST) - 1u);
            barWait(empty + s, ph & 1u);
          }
          if constexpr (long13Tail16) {
            if (t == 12) {
              barExpect(full + 3, 4 * L::KV_ROW_T);
#pragma unroll
              for (int r = 0; r < PRR; ++r) {
                const uint32_t dst = su(smem) + (uint32_t)(NST * STG + r * L::KV_ROW_T);
                asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                             :: "r"(dst), "l"(&p.mg), "r"(su(full + 3)),
                                "r"(h * D), "r"(12 * BK), "r"(1), "r"(row0 + r) : "memory");
              }
              if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
              return;
            }
          }
          if constexpr (compactKV) {
            if (t == tailT) {
              barExpect(full + 4, rowCount * L::KV_ROW_T);
#pragma unroll
              for (int r = 0; r < PRR; ++r) {
                if (r >= rowCount) continue;
                if constexpr (K8) {
                  const uint32_t dstV = su(smem) + (uint32_t)(tailOff + r * L::V_B_T);
                  const uint32_t dstK = su(smem) + (uint32_t)(tailOff + rowCount * L::V_B_T + r * L::K_B_T);
                  tma3(dstK, &p.mq8, full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                  tma3(dstV, &p.mg,  full + 4, 2 * Wd + h * D, tailT * BK, row0 + r);
                } else {
                  // H100A 615b126f: 4D combined K+V transfer ({32, 16, 2, 1} SW64) in idle p.mg slot; K then V adjacent per row.
                  const uint32_t dst = su(smem) + (uint32_t)(tailOff + r * L::KV_ROW_T);
                  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                               "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                               :: "r"(dst), "l"(&p.mg), "r"(su(full + 4)),
                                  "r"(h * D), "r"(tailT * BK), "r"(1), "r"(row0 + r) : "memory");
                }
              }
            } else {
              const uint32_t st = su(smem) + s * (2 * KV_ROW);
              barExpect(full + s, stageBytes);
#pragma unroll
              for (int r = 0; r < PRR; ++r) {
                if (r >= rowCount) continue;
                const int row = (r >= 2) ? (r - 2 + 2 * NST) : r;
                if constexpr (K8) {
                  tma3(st + row * KV_ROW,       &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
                  tma3(st + row * KV_ROW + K_B, &p.mq,  full + s, 2 * Wd + h * D, t * BK, row0 + r);
                } else {
                  // H100A 04b3289e / 615b126f: 4D combined K+V transfer ({32, 64, 2, 1} SW64) in idle p.mk8 slot.
                  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                               "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                               :: "r"(st + row * KV_ROW), "l"(&p.mk8), "r"(su(full + s)),
                                  "r"(h * D), "r"(t * BK), "r"(1), "r"(row0 + r) : "memory");
                }
              }
            }
            if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
            return;
          }
          const int sb = (MS > 0) ? PSTG : stageBytes;
          const uint32_t st = su(smem) + s * (fixed ? 2 * KV_ROW : sb);
          barExpect(full + s, sb + (KEEP_KV && !k ? KV_ROW : 0));
          if constexpr (KEEP_KV) {
            if (!k) {
              const uint32_t kv = su(smem) + NST * STG + t * KV_ROW;
              if constexpr (K8) tma3(kv, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0);
              else tma3(kv, &p.mq, full + s, Wd + h * D, t * BK, row0);
              tma3(kv + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0);
            }
          }
          constexpr int KVO = RB ? 0 : PQT * BIAS_B;
          if constexpr (!RB) {
#pragma unroll
            for (int tq = 0; tq < PQT; ++tq) tma3(st + tq * BIAS_B, &p.mb, full + s, t * BK, q0 + tq * BQ, h);
          }
#pragma unroll
          for (int r = 0; r < (KEEP_KV ? 0 : PRR); ++r) {
            if constexpr (MS == 0 && MIXED) { if (r >= rowCount) continue; }
            if constexpr (L::STREAM_HALF || L::WRAP13 || L::MED4D) { if (r != 0) continue; }
            const int row = (fixed && r >= 2) ? (r - 2 + 2 * L::SLOTS) : r;
            if constexpr (long13Tail16 || L::WRAP13 || L::STREAM_HALF || L::MED4D || (MIXED && !K8 && TAIL_K == 16 && (BT == 14 || (mg && BT >= 14)))) {
              // H100A 04b3289e / 115d4ef6 / 31bcd0bd: one head's half K and V (or 4 rows for STREAM_HALF) via rank-4 TMA in idle mk8 slot.
              asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                           "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                           :: "r"(st + KVO + row * KV_ROW), "l"(&p.mk8), "r"(su(full + s)),
                              "r"(h * D), "r"(t * BK), "r"(1), "r"(row0 + r) : "memory");
            } else {
              if constexpr (K8) tma3(st + KVO + row * KV_ROW, &p.mk8, full + s, 2 * Wd + h * D, t * BK, row0 + r);
              else tma3(st + KVO + row * KV_ROW, &p.mq, full + s, Wd + h * D, t * BK, row0 + r);
              tma3(st + KVO + row * KV_ROW + K_B, &p.mq, full + s, 2 * Wd + h * D, t * BK, row0 + r);
            }
          }
          if constexpr (QSLOTS == 1) { if (t == tIssueQ) issueQG(k + 1); }
        };
#if LF_SHORT200_FIX4
        if constexpr (L::SHORT200) {
          // FIX4 (PR #776, Arthur Zalevsky): compile-time unrolled t=0..3 with s=t, ph=(k-1)&1; 4D K+V TMA for 16-bit.
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            if (k > 0) barWait(empty + t, (k - 1u) & 1u);
            const uint32_t st = su(smem) + (uint32_t)(t * STG);
            barExpect(full + t, STG);
            if constexpr (!K8) {
              asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                           "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                           :: "r"(st), "l"(&p.mk8), "r"(su(full + t)),
                              "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
            } else {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                tma3(st + r * KV_ROW,       &p.mk8, full + t, 2 * Wd + h * D, t * BK, row0 + r);
                tma3(st + r * KV_ROW + K_B, &p.mq,  full + t, 2 * Wd + h * D, t * BK, row0 + r);
              }
            }
          }
        } else
#endif
        if constexpr (long13) {
#pragma unroll
          for (int t = 0; t < 13; ++t, ++u) prodTile(t);
        } else if constexpr (fixed) {
#pragma unroll
          for (int t = 0; t < BT / 2; ++t, ++u) prodTile(t);
        } else {
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) prodTile(t);
        }
      }
      };
      if constexpr (MIXED && !RB) {
        if (paired) runProd(std::integral_constant<int, 1>{});
        else runProd(std::integral_constant<int, 2>{});
      } else {
        runProd(std::integral_constant<int, 0>{});
      }
    }
    return;
  }
  // ---- row wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  if constexpr (R == 5) { asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory"); }
  if constexpr (R == 4 && D == 64) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  if constexpr (L::PIPE) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  static_assert(L::O_ONES < (1 << 18), "flash90 O_ONES must fit 14-bit WGMMA LDO");
  // the bias tile's rows for ldmatrix: matrix m = lane >> 3 is (rows 8 (m & 1) .., key block m >> 1 of a pair)
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  OT* Ys = reinterpret_cast<OT*>(smem + L::O_YS) + (size_t)(wg * 4 + warp) * (L::HALF_Y ? 8 : 16) * D;
  auto runConsumer = [&](auto msMode, auto shortTag) {
  constexpr int MS = decltype(msMode)::value;
  constexpr bool shortQuery = decltype(shortTag)::value;
  constexpr int CNST = (MS == 2) ? (L::MIXED_S2 ? 2 : 3) : NST;
  constexpr int CQT = (MS == 1) ? 2 : ((MS == 2) ? 1 : TQ);
  constexpr int CRR = (MS == 1) ? 2 : ((MS == 2) ? R : RR);
  constexpr int CSTG = (MS > 0) ? (CQT * BIAS_B + CRR * KV_ROW) : STG;
  constexpr bool BROAD_KV = MIXED || LONG_BIAS || (D == 64 && ROW_HEADS);
  constexpr int bankStride = compactKV ? (2 * NST) : (2 * L::SLOTS);
  const int bankRow = (wg & 1) + (!paired && wg >= 2 ? bankStride : 0);
  const uint32_t kvOff = fixed ? __shfl_sync(~0u, (uint32_t)(bankRow * KV_ROW), 0)
                               : BROAD_KV ? __shfl_sync(~0u, (uint32_t)(((MS > 0) ? (wg % CRR) : (paired ? wg % 2 : wg % RR)) * KV_ROW), 0)
                                          : (uint32_t)(((MS > 0) ? (wg % CRR) : (paired ? wg % 2 : wg % RR)) * KV_ROW);
  const uint32_t v0Fixed = fixed ? (su(smem) + kvOff + K_B) : 0u;
  const uint32_t startBaseFixed = fixed ? pvJoinedStart<CL2>(v0Fixed, su(smem + L::O_ONES)) : 0u;
  uint32_t u = 0, k = 0;
  uint32_t bPhase = 0; (void)bPhase;
  int curCmb = -1; (void)curCmb;
  bool biasIn = false; (void)biasIn;
  // H100A 058b6996: mask padded keys once per resident bias load (excludes BT==22 and !RB streaming).
  constexpr bool PRE_MASK = (MIXED && RB && BT <= 18) || LONG_BIAS || (D == 16 && RB && SHORT_K) || L::SHORT200;
  auto maskBias = [&] {
    const int valid = n - (tiles - 1) * BK;
    const int r = tid / 16;
    const int c = TAIL_K - 16 + (tid & 15);
    if constexpr (compactBias) {
      const int off = biasOffset + 8 * BIAS_B + r * 32 + ((c * 2) ^ (((r >> 2) & 1) << 4));
      if (c >= valid) {
        *reinterpret_cast<uint16_t*>(smem + off) = 0xfc00;
        *reinterpret_cast<uint16_t*>(smem + off + L::BIAS_T / 2) = 0xfc00;
        if (paired) {
          *reinterpret_cast<uint16_t*>(smem + off + biasPlaneBytes) = 0xfc00;
          *reinterpret_cast<uint16_t*>(smem + off + biasPlaneBytes + L::BIAS_T / 2) = 0xfc00;
        }
      }
    } else {
      const int off = biasOffset + (tiles - 1) * BIAS_B + r * 128 + ((c * 2) ^ ((r & 7) << 4));
      if (c >= valid) {
        *reinterpret_cast<uint16_t*>(smem + off) = 0xfc00;
        *reinterpret_cast<uint16_t*>(smem + off + BIAS_B / 2) = 0xfc00;
        if (paired || TQ == 2) {
          *reinterpret_cast<uint16_t*>(smem + off + tiles * BIAS_B) = 0xfc00;
          *reinterpret_cast<uint16_t*>(smem + off + tiles * BIAS_B + BIAS_B / 2) = 0xfc00;
        }
      }
    }
    asm volatile("barrier.cta.sync 1, 512;" ::: "memory");
  };
  constexpr bool earlyMask = MIXED && RB && !mg && BT <= 18 && SHORT_K && (K8 || BT == 18);
  if constexpr (earlyMask) {
    barWait(bBar, 0);
    maskBias();
  }
  for (;; ++k) {
    const int wr = (MS > 0) ? (wg % CRR) : (paired ? wg % 2 : wg % RR);
    const int wq = (MS > 0) ? (wg / CRR) : (paired ? wg / 2 : wg / RR);
    int qt, row0, h, cmb;
    if constexpr (MS == 1) {
      const int nPairQ = qt1All / 2;
      const long long nPairIt = (long long)nPairQ * ((p.rows + 1) / 2) * p.heads;
      const long long it = (long long)blockIdx.x + (long long)k * (long long)boundary;
      if (it >= nPairIt) break;
      qt = (int)(it % nPairQ) * 2;
      const int rest = (int)(it / nPairQ);
      row0 = (rest / p.heads) * 2; h = rest % p.heads; cmb = h;
    } else if constexpr (MS == 2) {
      const long long nOddIt = (qt1All & 1) ? (long long)((p.rows + 3) / 4) * p.heads : 0;
      const int nSing = (int)gridDim.x - boundary;
      const long long it = (long long)((int)blockIdx.x - boundary) + (long long)k * (long long)nSing;
      if (it >= nOddIt) break;
      qt = qt1All - 1; row0 = (int)(it / p.heads) * 4; h = (int)(it % p.heads); cmb = h;
    } else {
      if (!itemAt(k, qt, row0, h, cmb)) break;
    }
    if constexpr (RB && reloadBias) {
      if (cmb != curCmb) {
        barWait(bBar, bPhase & 1u);
        if constexpr (PRE_MASK) maskBias();
        curCmb = cmb; ++bPhase;
      }
    } else if constexpr (RB && !earlyMask) {
      if (!biasIn) {
        barWait(bBar, 0);
        if constexpr (PRE_MASK) maskBias();
        biasIn = true;
      }
    }
    const int q0 = (qt * TQ + wq) * BQ;
    const bool live = row0 + wr < p.rows;
    // the queries (scaled: the A operand of Q K^T) and the gates, out of the item's slot
    const int qsl = (QSLOTS == 1) ? 0 : (int)(k & 1);
    barWait(qFull + qsl, (k / (uint32_t)QSLOTS) & 1u);
    const half* Qs = reinterpret_cast<const half*>(smem + L::O_QGS + qsl * QGB + wg * QSTR);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[K8 ? (D / 32) : (D / 16)][4];
    if constexpr (Q_LDSM && K8 && Q8) {
      const int rr = warp * 16 + (lane & 15);
      const int sw = (rr >> 2) & 1;
      ldsm4x(qa[0], su(Qs) + (uint32_t)(rr * 32 + 16 * ((lane >> 4) ^ sw)));
    } else if constexpr (Q_LDSM && !K8) {
      const int rr = warp * 16 + (lane & 15);
      const int sw = (rr >> 1) & 3;
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        uint32_t v[4];
        ldsm4x(v, su(Qs) + (uint32_t)(rr * 64 + 16 * ((ks * 2 + (lane >> 4)) ^ sw)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(v[j]));
          const int e = ks * 16 + tig * 2 + (j >= 2 ? 8 : 0);
          if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
          qa[ks][j] = pack2(f.x * qs, f.y * qs);
        }
      }
    } else if constexpr (K8) {            // (a register four k of one row: position 16 hh + 4 tig + j of each 32-byte chunk)
      if constexpr (Q8) {          // (the bytes as gin90 / gin256 wrote them: a register four k of one row)
        const uint8_t* Q8s = reinterpret_cast<const uint8_t*>(Qs);
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0);
          qa[ks][1] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0);
          qa[ks][2] = *reinterpret_cast<const uint32_t*>(Q8s + ql * D + e0 + 16);
          qa[ks][3] = *reinterpret_cast<const uint32_t*>(Q8s + (ql + 8) * D + e0 + 16);
        }
      } else {
        auto q8 = [&](int r, int e0) -> uint32_t {
          const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0)), f1 = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e0 + 2));
          float v[4] = {f0.x, f0.y, f1.x, f1.y};
          if (p.qBias) { for (int j = 0; j < 4; ++j) v[j] += p.qBias[h * D + e0 + j]; }
          const float s4 = qs * 0.25f;
          const __nv_fp8x2_e4m3 a(make_float2(v[0] * s4, v[1] * s4)), b(make_float2(v[2] * s4, v[3] * s4));
          return (uint32_t)(*reinterpret_cast<const uint16_t*>(&a)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&b)) << 16);
        };
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) {
          const int e0 = ks * 32 + 4 * tig;
          qa[ks][0] = q8(ql, e0); qa[ks][1] = q8(ql + 8, e0); qa[ks][2] = q8(ql, e0 + 16); qa[ks][3] = q8(ql + 8, e0 + 16);
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
    }
    constexpr bool PACK_G8 = (GATED && K8 && Q8);
    uint32_t ga[D / 8], gb[PACK_G8 ? 1 : (D / 8)]; (void)gb;
    auto loadGate = [&] {
      if constexpr (PACK_G8) {
        const uint8_t* G8s = reinterpret_cast<const uint8_t*>(Qs) + L::Q_B;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          const uint32_t lo = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + ql * D + e));
          const uint32_t hi = (uint32_t)(*reinterpret_cast<const uint16_t*>(G8s + (ql + 8) * D + e));
          ga[et] = lo | (hi << 16);
        }
      } else if constexpr (GATED || (!K8 && !NO_GATE)) {
        if (GATED || !p.noGate) {
          const half* Gs = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(Qs) + L::Q_B);
#pragma unroll
          for (int et = 0; et < D / 8; ++et) {
            const int e = et * 8 + tig * 2;
            ga[et] = *reinterpret_cast<const uint32_t*>(Gs + ql * D + e);
            gb[et] = *reinterpret_cast<const uint32_t*>(Gs + (ql + 8) * D + e);
          }
        }
      }
    };
    loadGate();
    // (every lane's reads of the slot done, and ordered before the TMA load that refills it - CZ)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty + qsl);
    constexpr bool HACCQ = ((D == 64 || D == 32) && EXP_FMA == 24);
    float o[HACCQ ? 1 : (D / 2 < 16 ? 16 : D / 2)], l[HACCQ ? 1 : 4];
    uint32_t oh[HACCQ ? D / 4 : 1], lh[HACCQ ? 2 : 1];
    if constexpr (HACCQ) {
#pragma unroll
      for (int i = 0; i < D / 4; ++i) oh[i] = 0u;
      lh[0] = 0u; lh[1] = 0u;
    } else {
#pragma unroll
      for (int i = 0; i < (D / 2 < 16 ? 16 : D / 2); ++i) o[i] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) l[i] = 0.f;
    }
    auto fenceAcc = [&]() {
      if constexpr (HACCQ) { if constexpr (D == 64) fenceH16(oh); else fenceH8(oh); fenceH2(lh); }
      else { fenceF(o); fenceF(l); }
    };
    uint32_t bFold = 0u, ovfBad = 0u; (void)bFold; (void)ovfBad;
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    // Peel a short key tile off the end so the main loop also loses its mask. Keep the same
    // running max, accumulation order, and producer/consumer phase for every live key.
    static_assert(!SHORT_K || D == 16 || D == 32 || D == 64, "short keys need 16-, 32-, or 64-wide heads");
    static_assert(TAIL_K == 16 || D == 16 || D == 32 || D == 64, "32/48-key tails need D=16, 32, or 64");
    static_assert(TAIL_K != 0 || (SHORT_K && MIXED && !RB), "a last tile of any width: the streamed D=64 form alone");
    constexpr bool overlap = L::PIPE && !shortQuery && (SHORT_K || L::STREAM_E8 || L::WRAP13 || L::STREAM_HALF || (long13 && K8) || L::MED2Q || L::SHORT200 || L::D16_OPT);
    // H100A cc41d5f9: resident bias already passed bBar, so defer K/V barWait until after bias ldmatrix and PV drain.
    constexpr bool lateWait = RB && (MIXED || LONG_BIAS || L::SHORT200);
    auto attend = [&](int t, auto width, bool lastStreamTile = false) {
      constexpr int N = decltype(width)::value;
      const int s = panel ? (t < panel ? (t & 3) : (t - panel + 4))
                  : L::WRAP13 ? (t % NST)
                  : long13 ? (t == 12 ? 3 : (t % 3))
                  : (fixed ? (t == tailT ? 4 : (t & 3)) : (int)(u % CNST));
      const uint32_t fullPh = panel ? (t < panel ? ((uint32_t)(t >> 2) + k * (uint32_t)((panel >> 2) & 1)) : k)
                            : L::WRAP13 ? ((uint32_t)(t / NST) + ((t % NST == 0) ? k : 0u))
                            : long13 ? (t == 12 ? k : (uint32_t)(t / 3))
                            : (fixed5 ? k : fixed ? (t == 8 ? k : (uint32_t)(t >> 2)) : (u / CNST));
      if constexpr (!lateWait) barWait(full + s, fullPh & 1u);
      const uint32_t st = su(smem) + s * (fixed ? 2 * KV_ROW : (MS > 0 ? CSTG : stageBytes));
      const uint32_t bt = RB ? su(smem) + (uint32_t)(biasOffset + wq * biasPlaneBytes + t * BIAS_B) : st + (uint32_t)(wq * BIAS_B);
      uint32_t S[N / 4];
      if (!shortQuery || warp == 0) {
        if constexpr (compactBias && N == 16) {
          uint32_t r4[4];
          ldsm4x(r4, bt + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
          S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
        } else {
#pragma unroll
          for (int nb = 0; nb < N / 8; nb += 2) {
            uint32_t r4[4];
            ldsm4x(r4, bt + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
            S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
          }
        }
        if constexpr (!PRE_MASK) {
          // H100A 7d9c4b8d + 0ce3d792: streamed E4M3 rounds the last tile up to 16 keys so only the last two 8-key groups can hold padding.
          constexpr int firstMask = L::STREAM_E8 ? (N / 8 - 2) : ((stream32 && !SHORT_K) ? (K8 ? 4 : 6) : 0);
          if (N < BK || (TAIL_K == 0 && lastStreamTile) || (!SHORT_K && ((stream32 || L::MED2Q || L::SHORT200 || L::D16_OPT) ? lastStreamTile : t == tiles - 1))) {                 // keys past n: -inf
#pragma unroll
            for (int nb = firstMask; nb < N / 8; ++nb) {
              const int jg = t * BK + nb * 8 + tig * 2;
              if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
              if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
            }
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < N / 4; ++j) { S[j] = 0u; }
      }
      const uint32_t addr = (long13Tail16 && N == 16)
          ? (su(smem) + (uint32_t)(NST * STG + wr * L::KV_ROW_T))
          : (compactKV && N == 16)
              ? (su(smem) + (uint32_t)(K8 ? (tailOff + rowCount * L::V_B_T + wr * L::K_B_T) : (tailOff + wr * L::KV_ROW_T)))
              : fixed ? (su(smem) + kvOff + s * (2 * KV_ROW))
                      : (st + (RB ? 0 : CQT * BIAS_B) + kvOff);
      const uint32_t kS = KEEP_KV ? (su(smem) + NST * STG + t * KV_ROW)
                                  : ((BROAD_KV && !long13 && (!fixed || (compactKV && N == 16))) ? __shfl_sync(~0u, addr, 0) : addr);
      const uint32_t vS = (long13Tail16 && N == 16) ? (kS + L::K_B_T)
          : (compactKV && N == 16)
              ? (K8 ? __shfl_sync(~0u, su(smem) + (uint32_t)(tailOff + wr * L::V_B_T), 0) : (kS + L::K_B_T))
              : fixed ? (v0Fixed + (uint32_t)s * (2u * KV_ROW)) : (kS + K_B);
      // H100A ddd922a + 7e005126: overlap PV with next tile's bias ldmatrix & mask; drain PV and retire prev K/V before QK.
      if constexpr (overlap) {
        if (t > 0) {
          wgWait0();
          fenceAcc();
          if constexpr (!RB) readsDone();
          if (lane == 0) {
            const int prevS = panel ? ((t - 1) < panel ? ((t - 1) & 3) : ((t - 1) - panel + 4))
                            : long13 ? ((t - 1) % NST)
                            : (fixed ? ((t - 1) & 3) : (s ? s - 1 : CNST - 1));
            barArrive(empty + prevS);
          }
        }
      }
      if constexpr (lateWait) barWait(full + s, fullPh & 1u);
      fenceR(S);
      wgFence();
      if constexpr (N == 16 && !K8) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
          mmaSTail(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 16) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8Tail(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else if constexpr (N == 32 && !K8) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaSHalf(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 48 && K8) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8_48(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else if constexpr (N == 48) {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS48(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      } else if constexpr (N == 32) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8Half(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else if constexpr (K8) {
#pragma unroll
        for (int ks = 0; ks < D / 32; ++ks) mmaS8(S, qa[ks], D == 64 ? desc64(kS + ks * 32) : desc32(kS));
      } else {
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) mmaS(S, qa[ks], D == 64 ? desc128(kS + ks * 32) : D == 32 ? desc64(kS + ks * 32) : desc32(kS + ks * 32));
      }
      wgCommit();
      wgWait0();
      fenceR(S);
      if constexpr (shortQuery) {
        if (warp != 0) {
          if constexpr (!RB) readsDone();
        if (lane == 0) barArrive(empty + s);
          return;
        }
      }
      // Speculative softmax with packed half2 running maxima (H100A 38a2f23 generalized to all D & FP8/FP16):
      // scores are half, so strict > against round-down half(mx + 8) is exact; keep maxima packed in hn0/hn1.
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (HACCQ) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      if constexpr (HACCQ) {
        if (t == 0 || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
          const __half2 kOff = __float2half2_rn(4.0f), kLow = __float2half2_rn(HACC_PEAK_NONE);
          __half2 cOld = kLow;
          if (t > 0) { cOld = peaks; both = __hmax2_nan(both, cOld); }
          const float2 nf = __half22float2(both);
          if ((nf.x != -INFINITY) && !(nf.x >= HACC_PEAK_LO && nf.x <= HACC_PEAK_HI)) ovfBad |= 0x00008000u;
          if ((nf.y != -INFINITY) && !(nf.y >= HACC_PEAK_LO && nf.y <= HACC_PEAK_HI)) ovfBad |= 0x80000000u;
          const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
          if (t > 0) {
            uint32_t sc;
            asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
            asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
            const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
            const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
            for (int et = 0; et < D / 8; ++et) {
              oh[2 * et]     = asU32(__hmul2(asH2(oh[2 * et]), c0h));
              oh[2 * et + 1] = asU32(__hmul2(asH2(oh[2 * et + 1]), c1h));
            }
            lh[0] = asU32(__hmul2(asH2(lh[0]), c0h));
            lh[1] = asU32(__hmul2(asH2(lh[1]), c1h));
          }
          threshold = __hadd2(cNew, kOff);
          bFold = foldBHacc(asU32(__hmax2(cNew, kLow)));
          peaks = cNew;
        }
      } else if constexpr (PEAKS) {
        constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
        // H100A 22143724: vote on x0/x1 against threshold halves BEFORE packing both rows into one half2.
        if (t == 0 || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          if constexpr (shift6) { both = __hsub2(both, __float2half2_rn(6.0f)); }
          both = __hmax2(both, peaks);
          const float2 nf = __half22float2(both);
          if (t > 0) {
            const float2 of = __half22float2(peaks);
            const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          constexpr float thOff = shift6 ? 14.f : 8.f;
          threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
          peaks = both;
        }
      } else {
        bool fullStep = true;
        if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
        if (fullStep) {
          __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          const float t0 = __low2float(both), t1 = __high2float(both);
          float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
          if (t == 0) {
            mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            mx0 = n0; mx1 = n1;
#pragma unroll
            for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
            l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
          }
          th0 = __half2half2(__float2half_rd(mx0 + 8.f));
          th1 = __half2half2(__float2half_rd(mx1 + 8.f));
          hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
        }
      }
      const __half2 p0 = PEAKS ? __low2half2(peaks) : hn0, p1 = PEAKS ? __high2half2(peaks) : hn1;
      // Joined P[V | 1] WGMMA (m64n24/40/72k16 via B leading-dim offset to O_ONES, H100A 731f257/162802f).
      // For FP8 (K8) and D==64, overlap 4-way SFU (ex2h2) with Tensor (mmaOL) using in-place S[4*kk+j] and 1 wgCommit.
      // For 16-bit D<=32 (!K8 && D<=32, R=4 96-reg budget), batch ex2h2 before mmaOL so ptxas stays at 0 spills.
      const uint32_t start = (fixed && !(compactKV && N == 16))
          ? (startBaseFixed + (uint32_t)s * ((2u * KV_ROW >> 4) - (2u * KV_ROW << 12)))
          : pvJoinedStart<CL2>(vS, su(smem + L::O_ONES));
      auto issueOL = [&](int kk) {
        if constexpr (D == 64) {
          const uint64_t vd = (1ull << 62) | (64ull << 32) | (start + (uint32_t)kk * (128u - (128u << 16)));
          if constexpr (HACCQ) mmaOL64H(lh, oh, S + 4 * kk, vd);
          else mmaOL64(l, o, S + 4 * kk, vd);
        } else if constexpr (D == 32) {
          const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
          if constexpr (HACCQ) mmaOLH(lh, oh, S + 4 * kk, vd);
          else mmaOL(l, o, S + 4 * kk, vd);
        } else {
          const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
          mmaOL16(l, o, S + 4 * kk, vd);
        }
      };
      if constexpr (shortQuery) {
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
          S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
        }
        warpPV16<N>(o, l, S, vS, lane);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");      // (the values were read by plain loads - CZ)
        __syncwarp();
        if (lane == 0) barArrive(empty + s);
        return;
      }
      if constexpr (HACCQ) {
        const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
        fenceAcc();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
          S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
          S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
          S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          issueOL(kk);
        }
      } else if constexpr (K8 || D == 64 || (D == 16 && (RB || L::D16_OPT)) || (MIXED && RB && TAIL_K == 16 && (NST == 4 || (mg && BT >= 14))) || long13 || L::STREAM_HALF || L::MED2Q || L::SHORT200) {
        fenceAcc();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) {
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = evalExpH2K<EXP_FMA, 0>(d0, kk);
          S[4 * kk + 2] = evalExpH2K<EXP_FMA, 2>(d2, kk);
          S[4 * kk + 1] = evalExpH2K<EXP_FMA, 1>(d1, kk);
          S[4 * kk + 3] = evalExpH2K<EXP_FMA, 3>(d3, kk);
          asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
          wgFence();
          issueOL(kk);
        }
      } else {
#pragma unroll
        for (int nb = 0; nb < N / 8; ++nb) {
          S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), p0)));
          S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), p1)));
        }
        fenceR(S); fenceAcc();
        wgFence();
#pragma unroll
        for (int kk = 0; kk < N / 16; ++kk) issueOL(kk);
      }
      wgCommit();
      if constexpr (!overlap || N < BK) {
        wgWait0();
        fenceAcc();
        if constexpr (!RB) readsDone();
        if (lane == 0) barArrive(empty + s);
      } else if (lastStreamTile) {
        wgWait0();
        fenceAcc();
        if constexpr (!RB) readsDone();
        if (lane == 0) barArrive(empty + s);
      }
    };
#if LF_SHORT200_FIX4
    if constexpr (L::SHORT200) {
      static_assert(RR == 2 && QSLOTS == 2 && PEAKS && (K8 == Q8), "SHORT200 FIX4 invariants");
      // FIX4 unrolled stepPipe + EARLY_REL (PR #776, Arthur Zalevsky):
      // Overlaps PV(t) WGMMA with next tile's bias ldmatrix + QK(t+1) WGMMA, and retires empty+t
      // via wgmma.wait_group.sync.aligned 1 while QK(t+1) is still in flight.
      constexpr int LAST_W = SHORT_K ? TAIL_K : BK;
      const uint32_t k0Stage = su(smem) + kvOff;
      const uint32_t v0Stage = k0Stage + (uint32_t)K_B;
      const uint32_t startBaseS = pvJoinedStart<CL2>(v0Stage, su(smem + L::O_ONES));
      constexpr uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
      const uint32_t biasBase = su(smem) + (uint32_t)(biasOffset + wq * biasPlaneBytes);
      const uint32_t fullPh = k & 1u;
      auto loadQK4 = [&](auto tTag, auto& S, auto widthTag) {
        constexpr int t = decltype(tTag)::value;
        constexpr int N = decltype(widthTag)::value;
        const uint32_t bt = biasBase + (uint32_t)(t * BIAS_B);
#pragma unroll
        for (int nb = 0; nb < N / 8; nb += 2) {
          uint32_t r4[4];
          ldsm4x(r4, bt + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
          S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
        }
        barWait(full + t, fullPh);
        const uint32_t kS = k0Stage + (uint32_t)(t * STG);
        fenceR(S);
        wgFence();
        if constexpr (K8) {
          const uint64_t kd = desc32(kS);
          if constexpr (N == 16) mmaS8Tail(S, qa[0], kd);
          else if constexpr (N == 32) mmaS8Half(S, qa[0], kd);
          else if constexpr (N == 48) mmaS8_48(S, qa[0], kd);
          else mmaS8(S, qa[0], kd);
        } else {
          const uint64_t kd0 = desc64(kS);
          const uint64_t kd1 = desc64(kS + 32u);
          if constexpr (N == 16) { mmaSTail(S, qa[0], kd0); mmaSTail(S, qa[1], kd1); }
          else if constexpr (N == 32) { mmaSHalf(S, qa[0], kd0); mmaSHalf(S, qa[1], kd1); }
          else if constexpr (N == 48) { mmaS48(S, qa[0], kd0); mmaS48(S, qa[1], kd1); }
          else { mmaS(S, qa[0], kd0); mmaS(S, qa[1], kd1); }
        }
        wgCommit();
      };
      uint32_t carry[BK / 4];
      auto step4 = [&](auto tTag, auto curWTag, auto nxtWTag, auto firstTag) {
        constexpr int t = decltype(tTag)::value;
        constexpr int N = decltype(curWTag)::value;
        constexpr int N2 = decltype(nxtWTag)::value;
        constexpr bool FIRST = decltype(firstTag)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
        for (int nb = 1; nb < N / 8; ++nb) {
          if constexpr (HACCQ) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
          else { x0 = __hmax2(x0, asH2(S[2 * nb])); x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
        }
        if constexpr (HACCQ) {
          if (FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
            const __half2 kOff = __float2half2_rn(4.0f), kLow = __float2half2_rn(HACC_PEAK_NONE);
            __half2 cOld = kLow;
            if constexpr (!FIRST) { cOld = peaks; both = __hmax2_nan(both, cOld); }
            const float2 nf = __half22float2(both);
            if ((nf.x != -INFINITY) && !(nf.x >= HACC_PEAK_LO && nf.x <= HACC_PEAK_HI)) ovfBad |= 0x00008000u;
            if ((nf.y != -INFINITY) && !(nf.y >= HACC_PEAK_LO && nf.y <= HACC_PEAK_HI)) ovfBad |= 0x80000000u;
            const __half2 cNew = __floats2half2_rn(ceilf(nf.x), ceilf(nf.y));
            if constexpr (!FIRST) {
              uint32_t sc;
              asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc)
                  : "r"(asU32(__hsub2(__hmax2(cOld, kLow), __hmax2(cNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
              asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
              const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
              const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
              for (int et = 0; et < D / 8; ++et) {
                oh[2 * et]     = asU32(__hmul2(asH2(oh[2 * et]), c0h));
                oh[2 * et + 1] = asU32(__hmul2(asH2(oh[2 * et + 1]), c1h));
              }
              lh[0] = asU32(__hmul2(asH2(lh[0]), c0h));
              lh[1] = asU32(__hmul2(asH2(lh[1]), c1h));
            }
            threshold = __hadd2(cNew, kOff);
            bFold = foldBHacc(asU32(__hmax2(cNew, kLow)));
            peaks = cNew;
          }
        } else {
          constexpr bool shift6 = (EXP_FMA == 2 || EXP_FMA == 3);
          if (FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold)))) {
            __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
            both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
            if constexpr (shift6) { both = __hsub2(both, __float2half2_rn(6.0f)); }
            both = __hmax2(both, peaks);
            const float2 nf = __half22float2(both);
            if constexpr (!FIRST) {
              const float2 of = __half22float2(peaks);
              const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
              for (int et = 0; et < D / 8; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
              l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
            }
            constexpr float thOff = shift6 ? 14.f : 8.f;
            threshold = __halves2half2(__float2half_rd(nf.x + thOff), __float2half_rd(nf.y + thOff));
            peaks = both;
          }
        }
        const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
        const uint32_t start = startBaseS + (uint32_t)t * startStepS;
        fenceAcc();
        if constexpr (HACCQ) {
          const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], b0);
            S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], b0);
            S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], b1);
            S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], b1);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOLH(lh, oh, S + 4 * kk, vd);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < N / 16; ++kk) {
            const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
            const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
            const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
            const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
            S[4 * kk + 0] = evalExpH2K<EXP_FMA, 0>(d0, kk);
            S[4 * kk + 2] = evalExpH2K<EXP_FMA, 2>(d2, kk);
            S[4 * kk + 1] = evalExpH2K<EXP_FMA, 1>(d1, kk);
            S[4 * kk + 3] = evalExpH2K<EXP_FMA, 3>(d3, kk);
            asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
            wgFence();
            const uint64_t vd = (2ull << 62) | (32ull << 32) | (start + (uint32_t)kk * (64u - (64u << 16)));
            mmaOL(l, o, S + 4 * kk, vd);
          }
        }
        wgCommit();
        if constexpr (N2 > 0) {
          uint32_t next[N2 / 4];
          loadQK4(std::integral_constant<int, t + 1>{}, next, nxtWTag);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(S);
          fenceAcc();
          if (lane == 0) barArrive(empty + t);
          wgWait0();
          fenceR(next);
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        } else {
          wgWait0();
          fenceR(S);
          fenceAcc();
          if (lane == 0) barArrive(empty + t);
        }
      };
      loadQK4(std::integral_constant<int, 0>{}, carry, std::integral_constant<int, BK>{});
      wgWait0();
      fenceR(carry);
      step4(std::integral_constant<int, 0>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::true_type{});
      step4(std::integral_constant<int, 1>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, std::false_type{});
      step4(std::integral_constant<int, 2>{}, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, std::false_type{});
      step4(std::integral_constant<int, 3>{}, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::false_type{});
    } else
#endif
    if constexpr (SHORT_K || stream32 || L::MED2Q || L::SHORT200 || L::D16_OPT) {
      // H100A e29aded4 / 115d4ef6 / d378f349 / 7d9c4b8d: fold exact tile counts, panel prefixes, and streamed t==0 / last-tile peels.
      if constexpr (panel) {
#pragma unroll 4
        for (int t = 0; t < panel; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        if (tiles > panel + 1) {
          attend(panel, std::integral_constant<int, BK>{});
          ++u;
        }
      } else if constexpr (long13) {
#pragma unroll
        for (int t = 0; t < 12; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
      } else if constexpr (MIXED && RB && TAIL_K == 16 && BT <= 18 && !shortQuery) {
#pragma unroll
        for (int t = 0; t < BT / 2 - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
      } else {
        // H100A b308f4af: peel t==0 init before steady loop for long streamed grids.
        if (tiles > 1) {
          attend(0, std::integral_constant<int, BK>{});
          ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 1; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
        }
      }
      if constexpr (TAIL_K == 0) {
        const int lastKeys = n - (tiles - 1) * BK;
        if (lastKeys <= 16) attend(tiles - 1, std::integral_constant<int, 16>{}, true);
        else if (lastKeys <= 32) attend(tiles - 1, std::integral_constant<int, 32>{}, true);
        else if (lastKeys <= 48) attend(tiles - 1, std::integral_constant<int, 48>{}, true);
        else attend(tiles - 1, std::integral_constant<int, BK>{}, true);
      } else attend(tiles - 1, std::integral_constant<int, TAIL_K>{}, true);
      ++u;
    } else {
      for (int t = 0; t < tiles; ++t, ++u) attend(t, std::integral_constant<int, BK>{});
    }
    if constexpr (RB && reloadBias) {
#if LF_FL_DIVFREE
      if constexpr (isSplitTail) {
        if (stIsTail && ((int)k + 1 >= stNIter || row0 + RR >= p.rows)) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          __syncwarp();
          if (lane == 0) barArrive(bEmpty);
        }
      } else
#endif
      {
        int nqt, nrow0, nh, ncmb;
        if (!itemAt(k + 1, nqt, nrow0, nh, ncmb) || ncmb != curCmb) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          __syncwarp();
          if (lane == 0) barArrive(bEmpty);
        }
      }
    }
    if constexpr (shortQuery) { if (warp != 0) continue; }
    // o / l under the gate, staged in the warp's slice and stored as whole 16-byte pieces
    const float inv0 = (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f) / (HACCQ ? __low2float(asH2(lh[0])) : l[0]);
    const float inv1 = (std::is_same_v<OT, uint8_t> ? p.outSc : 1.f) / (HACCQ ? __low2float(asH2(lh[1])) : l[2]);
    if constexpr (HACCQ) {
      const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
      if (live && p.pvOvf && ((i0 < n && (ovfBad & 0x00008000u)) || (i1 < n && (ovfBad & 0x80000000u))))
        atomicExch(p.pvOvf, 1u);
      uint32_t m0 = expCarry2Kern(lh[0]), m1 = expCarry2Kern(lh[1]);
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        m0 |= expCarry2Kern(oh[2 * et]);
        m1 |= expCarry2Kern(oh[2 * et + 1]);
      }
      const bool bad0 = live && i0 < n && ((m0 & 0x80008000u) || !isfinite(inv0));
      const bool bad1 = live && i1 < n && ((m1 & 0x80008000u) || !isfinite(inv1));
      if ((bad0 || bad1) && p.pvOvf) atomicExch(p.pvOvf, 1u);
    }
    auto out16 = [&](float x, float y) -> uint32_t {          // (FlOut16: the type p.outBf16 names)
      if (p.outBf16) { const __nv_bfloat162 v = __floats2bfloat162_rn(x, y); return *reinterpret_cast<const uint32_t*>(&v); }
      const half2 v = __floats2half2_rn(x, y); return *reinterpret_cast<const uint32_t*>(&v);
    };
    (void)out16;
    auto getO = [&](int et, int side) -> float2 {
      if constexpr (HACCQ) return __half22float2(asH2(oh[2 * et + side]));
      else return make_float2(o[4 * et + 2 * side], o[4 * et + 2 * side + 1]);
    };
    if constexpr (L::ZERO_Y) {
      // Zero-SMEM 4-shuffle register-to-global transpose (100% bit-exact, 0 SMEM, 0 __syncwarp, unlocks NST=4 for 522 16-bit!).
      auto cv = [&](float x, float y) -> uint32_t {
        if constexpr (std::is_same_v<OT, FlOut16>) return out16(x, y);
        else if constexpr (std::is_same_v<OT, half>) {
          const half2 h = __floats2half2_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&h);
        } else {
          const __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&b);
        }
      };
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = q0 + warp * 16 + side * 8 + g;
        if constexpr (D == 16) {
          uint32_t r[2];
#pragma unroll
          for (int et = 0; et < 2; ++et) {
            const float2 ov = getO(et, side);
            auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
            if (!GATED && p.noGate) {
              r[et] = cv(ov.x * inv, ov.y * inv);
            } else {
              const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
              r[et] = cv(ov.x * inv * sg(gv.x), ov.y * inv * sg(gv.y));
            }
          }
          const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
          if (live && i < n) {
            const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
            *reinterpret_cast<uint2*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride
                                      + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
          }
        } else {
#pragma unroll
        for (int blk = 0; blk < D / 32; ++blk) {
          uint32_t r[4];
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) {
            const int et = blk * 4 + e4;
            const float2 ov = getO(et, side);
            if constexpr ((K8 && !GATED) || NO_GATE) {
              r[e4] = cv(ov.x * inv, ov.y * inv);
            } else if constexpr (PACK_G8) {
              auto e4toF2Word = [](uint32_t w, bool hi) -> float2 {
                uint32_t h2;
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
                if (hi) asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(h2) : "r"(w));
                else    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(h2) : "r"(w));
#else
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)(hi ? (w >> 16) : (w & 0xFFFFu))));
#endif
                return __half22float2(asH2(h2));
              };
              auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
              const float2 gv = e4toF2Word(ga[et], side != 0);
              r[e4] = cv(ov.x * inv * sg16(gv.x), ov.y * inv * sg16(gv.y));
            } else {
              auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
              if (!GATED && p.noGate) {
                r[e4] = cv(ov.x * inv, ov.y * inv);
              } else {
                const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
                r[e4] = cv(ov.x * inv * sg(gv.x), ov.y * inv * sg(gv.y));
              }
            }
          }
          // Paired-lane 2-XOR-1 register-to-global transpose (H100A 1a09ba0: half the shuffles of 4-XOR, 0 SMEM, bit-exact).
          const size_t dst = (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + blk * 32;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const bool odd = (tig & 1) != 0;
            const uint32_t other = __shfl_xor_sync(0xffffffffu, odd ? r[2 * j] : r[2 * j + 1], 1);
            const uint2 pair = odd ? make_uint2(other, r[2 * j + 1]) : make_uint2(r[2 * j], other);
            if (live && i < n) {
              *reinterpret_cast<uint2*>(reinterpret_cast<OT*>(p.out) + dst + j * 16 + (tig & 1) * 8 + (tig & 2) * 2) = pair;
            }
          }
        }
        }
      }
    } else if constexpr (L::HALF_Y) {
      // Stage eight rows per warp at a time, halving O_YS SMEM (LONG_BIAS 16-bit and D=64 R=4 16-bit/half-out).
      constexpr int ELEMS16 = 16 / (int)sizeof(OT);
      constexpr int PIECES = D / ELEMS16;
      constexpr int ITERS8 = (8 * PIECES) / 32;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          const int e = et * 8 + tig * 2;
          const float2 ov = getO(et, side);
          auto cv = [&](float x, float y) {
            if constexpr (std::is_same_v<OT, FlOut16>) return out16(x, y);
            else if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
            else return __floats2bfloat162_rn(x, y);
          };
          using OT2 = decltype(cv(0.f, 0.f));
          if constexpr ((K8 && !GATED) || NO_GATE) {
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(ov.x * inv, ov.y * inv);
          } else if constexpr (PACK_G8) {
            auto e4toF2Word = [](uint32_t w, bool hi) -> float2 {
              uint32_t h2;
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
              if (hi) asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(h2) : "r"(w));
              else    asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(h2) : "r"(w));
#else
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)(hi ? (w >> 16) : (w & 0xFFFFu))));
#endif
              return __half22float2(asH2(h2));
            };
            auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
            const float2 gv = e4toF2Word(ga[et], side != 0);
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(ov.x * inv * sg16(gv.x), ov.y * inv * sg16(gv.y));
          } else {
            auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
            if (!GATED && p.noGate) {
              *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(ov.x * inv, ov.y * inv);
            } else {
              const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
              *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(ov.x * inv * sg(gv.x), ov.y * inv * sg(gv.y));
            }
          }
        }
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < ITERS8; ++kk) {
          const int uu = kk * 32 + lane, r = uu / PIECES, c = (uu % PIECES) * ELEMS16;
          const int i = q0 + warp * 16 + side * 8 + r;
          if (live && i < n) {
            *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
                *reinterpret_cast<const uint4*>(Ys + r * D + c);
          }
        }
        __syncwarp();
      }
    } else {
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        const int e = et * 8 + tig * 2;
        const float2 ov0 = getO(et, 0), ov1 = getO(et, 1);
        auto cv = [&](float x, float y) {
          if constexpr (std::is_same_v<OT, FlOut16>) return out16(x, y);
          else if constexpr (std::is_same_v<OT, uint8_t>) {
            uint16_t r;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(y), "f"(x));
            return r;
          } else if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
          else return __floats2bfloat162_rn(x, y);
        };
        using OT2 = decltype(cv(0.f, 0.f));
        if constexpr ((K8 && !GATED) || NO_GATE) {
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(ov0.x * inv0, ov0.y * inv0);
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(ov1.x * inv1, ov1.y * inv1);
        } else if constexpr (PACK_G8) {
          uint32_t ha, hb;
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
          asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(ha), "=r"(hb) : "r"(ga[et]));
#else
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(ha) : "h"((uint16_t)(ga[et] & 0xFFFFu)));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(hb) : "h"((uint16_t)(ga[et] >> 16)));
#endif
          auto sg16 = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * v)); return fmaf(0.5f, th, 0.5f); };
          const float2 a = __half22float2(asH2(ha)), b = __half22float2(asH2(hb));
          *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(ov0.x * inv0 * sg16(a.x), ov0.y * inv0 * sg16(a.y));
          *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(ov1.x * inv1 * sg16(b.x), ov1.y * inv1 * sg16(b.y));
        } else {
          // (the gate's sigmoid one special-function operation, (1 + tanh(g / 2)) / 2, where 1 / (1 + e^-g) is two: the softmax's
          // exponentials have that unit to themselves otherwise, and a 64-key tile's worth of them is what a block's gates cost)
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (!GATED && p.noGate) {
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(ov0.x * inv0, ov0.y * inv0);
            *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(ov1.x * inv1, ov1.y * inv1);
          } else {
            const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
            *reinterpret_cast<OT2*>(Ys + g * D + e) = cv(ov0.x * inv0 * sg(a.x), ov0.y * inv0 * sg(a.y));
            *reinterpret_cast<OT2*>(Ys + (g + 8) * D + e) = cv(ov1.x * inv1 * sg(b.x), ov1.y * inv1 * sg(b.y));
          }
        }
      }
      __syncwarp();
      constexpr int ELEMS16 = 16 / (int)sizeof(OT);
      constexpr int PIECES = D / ELEMS16;
      constexpr int ITERS = (16 * PIECES) / 32;
#pragma unroll
      for (int kk = 0; kk < ITERS; ++kk) {        // (a row is PIECES pieces of 16 bytes)
        const int uu = kk * 32 + lane, r = uu / PIECES, c = (uu % PIECES) * ELEMS16, i = q0 + warp * 16 + r;
        if (live && i < n) {
          *reinterpret_cast<uint4*>(reinterpret_cast<OT*>(p.out) + (size_t)(row0 + wr) * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
        }
      }
      __syncwarp();
    }
  }
  };
  if constexpr (MIXED && !RB) {
    if (paired) runConsumer(std::integral_constant<int, 1>{}, std::false_type{});
    else runConsumer(std::integral_constant<int, 2>{}, std::false_type{});
  } else if constexpr (MIXED && RB && SHORT_K && TAIL_K == 16) {
    if (!paired) runConsumer(std::integral_constant<int, 0>{}, std::true_type{});
    else runConsumer(std::integral_constant<int, 0>{}, std::false_type{});
  } else {
    runConsumer(std::integral_constant<int, 0>{}, std::false_type{});
  }
#endif
}
#else
;
#endif

}  // namespace fl90
