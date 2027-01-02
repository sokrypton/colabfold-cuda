// sparsegrid80.h - Evolved O(N^2 K) block-sparse triangle ("grid") attention for Ampere/Ada (sm_80+).
//
// Opt-in ONLY under --approx (lfmath::allowApprox()); default --approx=0 is completely untouched.
// Separate translation unit (sparsegrid80_tu.cu) so af3.cu's SASS is untouched when compiled out.
// No runtime env knobs or dlopen: controlled strictly by compile-time --define switches.
//
// Algorithm (open-ended evolved selector + zero-copy Direct-QKVg Bean v0.5.3 Tensor Core kernel):
//   For each (row-group g of RB=8 rows, head h in 0..3, query block qb of QB=32 tokens), score every
//   key block kb of BK=8 tokens with:
//     score(kb) = (dot(Q_mean, K_norm_wmean) + 0.45 * r_q * r_k) * scale
//               + 1.0 * b_lse(B) + 3.0 * b_prob_mass(B; T=1.25) + 0.35 * relu(b_mean(B))
//   Select top K_KEEP/BK key blocks (ascending order), pack contiguous PairBias_sel[G, H, N, K_KEEP],
//   and run the zero-spill Bean v0.5.3 Tensor Core kernel (af3/src/bean/pf_tri_dqkvg_cbias_rb8_bk8.bean)
//   directly on gridIn128's [rows, N, 16, 32] QKVg buffer -> [rows, N, 4, 32] gated output.
//
// Early blocks (.blocks.0. .. .blocks.<SKIP_BLOCKS-1>.) remain dense on every pass and recycle
// (stateless check on module prefix; no cross-recycle skipping).
//
// Compile-time switches (pass via build.sh --define=NAME=VALUE):
//   LF_SPARSE_GRID80             : 1 (active under --approx, on the cards and models below) or 0 (compiled out)
//   LF_SPARSE_GRID80_FAST_SELECTOR : 0 restores the original pooling and key selection kernels
//   LF_SPARSE_GRID80_K           : kept keys per query block, multiple of 8 (default 128)
//   LF_SPARSE_GRID80_MIN_N       : minimum sequence length N to activate (default 600)
//   LF_SPARSE_GRID80_MIN_A100    : the same on an A100 (default 1100)
//   LF_SPARSE_GRID80_SM80        : 1 opts in sm_80 (A100/A30) under --approx for FoldBench-scored models only (OpenBind-0, Boltz-2; default 0)
//   LF_SPARSE_GRID80_MIN_SM80    : minimum sequence length N when LF_SPARSE_GRID80_SM80=1 (default 600)
//   LF_SPARSE_GRID80_SKIP_BLOCKS : leading blocks kept dense per pass/recycle (default 2)
//   LF_SPARSE_GRID80_OTHER       : 1 also takes A100, RTX 40 (16-bit when !f8) and every model of four heads of 32 (default 0: not scored)
//   LF_SPARSE_GRID80_ALL_SM80    : 0 (default: RTX 30, sm_86, alone),
//                                  1 (also allow Hopper/Blackwell >= sm_80 when !f8 && !GATE_OUT.in)
//   LF_SPARSE_GRID80_ANISO       : 0 (default: upstream bias-gather path),
//                                  1 (CuBeans-evolved Anisotropic Per-Channel (mean + 1.5*std) Envelope:
//                                     single-pass Q/K pooling with FP16-packed 64-dim envelope, drops isotropic
//                                     radii + b_pm softmax + 228 MB grid.sp.pbsel bias gather, direct-bias exp2f
//                                     TC attention with exact k < N partial-tail masking; 0 B spills, sm_80 & sm_86)
//   LF_SPARSE_GRID80_ANISO_STRIDE: row-sampling stride inside each RB=8 group (1 default: all 8 rows in 1 pass,
//                                  zero skipped single-token ligands/metals; 2 or 4 also valid)
//   LF_SPARSE_GRID80_WIDE_SM80   : 1 enables zero-PairBias_sel pure-16-bit Tensor Core sparse grid attention on
//                                  sm_80 (A100/A30) under --approx for H in [4..16], D=32 (both FP16 and BF16
//                                  pair/output, incl. OpenDDE structural.refine); default 1, for the models
//                                  that kept FoldBench alone (af3.cu: OpenBind-0, Boltz-2).
//   LF_SPARSE_GRID80_WIDE_MIN_N  : minimum N for LF_SPARSE_GRID80_WIDE_SM80 (default 600)
//   LF_SPARSE_GRID80_WIDE_K      : kept keys for wide kernel when N <= 1536, multiple of 64 in [64, 256] (default 128)
//   LF_SPARSE_GRID80_WIDE_K_LONG : kept keys for wide kernel when N > 1536 (e.g. 2x structural.refine),
//                                  multiple of 64 in [64, 256] (default 192)
//   LF_SPARSE_GRID80_WIDE_REUSE_BIAS: reuse private bias summaries across row chunks in one grid (default 0)
//   LF_SPARSE_GRID80_WIDE_VEC_STORE: emit 16-byte output stores in the fixed compute_80 kernel (default 0)
//   LF_SPARSE_GRID80_WIDE_HYB_EXP: HFMA2 minimax exp2 offload in wide kernel: 0=off, 1=25%, 2=50% (default 2)
//   LF_SPARSE_GRID80_WIDE_SM86   : 1 (default) opens the wide form on sm_86 too, the same kernel and choice as on sm_80
//   LF_SPARSE_GRID80_WIDE_SM89   : 1 (default) opens fixed K on Ada for Boltz-2 and RF3 with --no-fp8 --approx
//   LF_SPARSE_GRID80_WIDE_MIN_SM89: minimum N there (default 961: nothing gained at 600 and 800, scored from 961)
//   LF_SPARSE_GRID80_SBLK_REG    : 1 replaces __shared__ int sBlk[<=32] with 1 register/lane + __shfl_sync
//                                  in sparseFlash80K/sparseFlash80AdaptK (0 B static SMEM -> 4 CTAs/SM
//                                  on 164 KB sm_80 with 1 KB/CTA reserved). Default 1 for sm_80 code, 0 elsewhere.
//   LF_SPARSE_GRID80_WIDE_S32    : 1 enables CuBeans-evolved 4-lane register pooler (4.54x), 4-QB-tiled
//                                  warp-bsearch top-K (3.35x), and sm_86 20 KB 4-CTA/SM BK_SLAB=32
//                                  sparseFlash80S32K (1.30x vs 40 KB on 100 KB sm_86) for sm_80/sm_86
//                                  under --approx; 2 the top-K alone; 3 (default) pooler and top-K,
//                                  the 64-key attention kernel kept; 0 compiles it out
//   LF_SPARSE_GRID80_ADAPTIVE    : 1 enables Adaptive-K per-tile real-key budget (K in {128, 192, 256, dense})
//                                  with all-row anisotropic Q/K pooling + per-query normalized bias mass for
//                                  D=32 dense AF3 models not already on fixed K=128 (Protenix-2, Mol-1,
//                                  OpenDDE/-v2); OpenBind-0, Boltz-2, and RoseTTAFold-3 remain on fixed K=128
//                                  (default 0: compiled out, upstream fixed-K behavior unchanged)
//   LF_SPARSE_GRID80_ADAPT_TAU128   : uninflated cov_avg floor [0..1000] to stay at K=128 (default 700 -> 0.700)
//   LF_SPARSE_GRID80_ADAPT_TAU192   : uninflated cov_avg floor [0..1000] to stop at K=192 (default 800 -> 0.800)
//   LF_SPARSE_GRID80_ADAPT_TAU_DENSE: K=256 uninflated cov_avg floor below which tile promotes to DENSE (default 450 -> 0.450)
//   LF_SPARSE_GRID80_ADAPT_PEAK_GAP : max unselected single-query bias prob (0..1000] to bump K=128->192->256->DENSE (default 350 -> 0.350)
//   LF_SPARSE_GRID80_ADAPT_HIST     : 1 prints per-tier (K128/K192/K256/DENSE) CTA histogram at exit (default 0)
//   LF_SPARSE_GRID80_LONG           : 1 enables opt-in Ampere sm_80 BK=16 extension for D=32, H=4, N=4097..8192
//                                     in standalone TU sparsegrid80_long_tu.cu (default 0: empty TU, 0-byte diff)
//   LF_SPARSE_GRID80_LONG_ENV       : 1 allows runtime LF_SPARSE_GRID80_LONG env toggle (default 0: 0 std::getenv calls)
//   LF_SPARSE_GRID80_LONG_K         : kept keys for N=4097..8192 BK=16 fixed path, multiple of 64 in [64, 512] (default 256)
#pragma once
#ifndef LF_SPARSE_GRID80
#define LF_SPARSE_GRID80 1
#endif
#ifndef LF_SPARSE_GRID80_ANISO
#define LF_SPARSE_GRID80_ANISO 0
#endif
#ifndef LF_SPARSE_GRID80_QB16
#define LF_SPARSE_GRID80_QB16 0
#endif
#ifndef LF_SPARSE_GRID80_QB16_RB
#define LF_SPARSE_GRID80_QB16_RB 4
#endif
#ifndef LF_SPARSE_GRID80_QB16_K
#define LF_SPARSE_GRID80_QB16_K 64
#endif
#ifndef LF_SPARSE_GRID80_ANISO_STRIDE
#define LF_SPARSE_GRID80_ANISO_STRIDE 1
#endif
#ifndef LF_SPARSE_GRID80_OTHER
#define LF_SPARSE_GRID80_OTHER 0
#endif
#ifndef LF_SPARSE_GRID80_SM80
#define LF_SPARSE_GRID80_SM80 0
#endif
#ifndef LF_SPARSE_GRID80_K
#define LF_SPARSE_GRID80_K 128
#endif
#ifndef LF_SPARSE_GRID80_MIN_N
#define LF_SPARSE_GRID80_MIN_N 600
#endif
// (an A100's dense kernel holds longer: with the sparse one OpenBind-0's trunk +14, +5, -1, -11% at 600, 800, 1,000, 1,400
// tokens, Boltz-2's +10, +5, 0, -9%)
#ifndef LF_SPARSE_GRID80_MIN_A100
#define LF_SPARSE_GRID80_MIN_A100 1100
#endif
#ifndef LF_SPARSE_GRID80_MIN_SM80
#define LF_SPARSE_GRID80_MIN_SM80 600
#endif
#ifndef LF_SPARSE_GRID80_SKIP_BLOCKS
#define LF_SPARSE_GRID80_SKIP_BLOCKS 2
#endif
#ifndef LF_SPARSE_GRID80_ALL_SM80
#define LF_SPARSE_GRID80_ALL_SM80 0
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SM80
#define LF_SPARSE_GRID80_WIDE_SM80 1
#endif
#ifndef LF_SPARSE_GRID80_WIDE_MIN_N
#define LF_SPARSE_GRID80_WIDE_MIN_N 600
#endif
#ifndef LF_SPARSE_GRID80_WIDE_K
#define LF_SPARSE_GRID80_WIDE_K 128
#endif
#ifndef LF_SPARSE_GRID80_WIDE_K_LONG
#define LF_SPARSE_GRID80_WIDE_K_LONG 192
#endif
#ifndef LF_SPARSE_GRID80_WIDE_REUSE_BIAS
#define LF_SPARSE_GRID80_WIDE_REUSE_BIAS 0
#endif
#ifndef LF_SPARSE_GRID80_WIDE_VEC_STORE
#define LF_SPARSE_GRID80_WIDE_VEC_STORE 0
#endif
#ifndef LF_SPARSE_GRID80_WIDE_HYB_EXP
#define LF_SPARSE_GRID80_WIDE_HYB_EXP 2
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SM86
#define LF_SPARSE_GRID80_WIDE_SM86 1
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SM89
#define LF_SPARSE_GRID80_WIDE_SM89 1
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SM12
#define LF_SPARSE_GRID80_WIDE_SM12 1
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SM121
#define LF_SPARSE_GRID80_WIDE_SM121 0
#endif
#ifndef LF_SPARSE_GRID80_WIDE_MIN_SM89
#define LF_SPARSE_GRID80_WIDE_MIN_SM89 961
#endif
#ifndef LF_SPARSE_GRID80_WIDE_MIN_SM12
#define LF_SPARSE_GRID80_WIDE_MIN_SM12 600
#endif
// Every device helper and both translation units must agree on which images carry real kernels.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && \
    (__CUDA_ARCH__ < 890 || (LF_SPARSE_GRID80_WIDE_SM89 && __CUDA_ARCH__ == 890) || \
     (LF_SPARSE_GRID80_WIDE_SM12 && __CUDA_ARCH__ == 1200) || \
     (LF_SPARSE_GRID80_WIDE_SM121 && __CUDA_ARCH__ == 1210))
#define LF_SPARSE_GRID80_WIDE_DEV 1
#else
#define LF_SPARSE_GRID80_WIDE_DEV 0
#endif
// #1302 on sm_80/86. Mode 1 takes all supported stages. Mode 2
// changes only Top-K. Mode 3 adds the four-lane Q/K pool. Modes 2
// and 3 keep the 64-key attention kernel on both devices.
#ifndef LF_SPARSE_GRID80_WIDE_S32
#define LF_SPARSE_GRID80_WIDE_S32 3
#endif
// On compute_80, let each warp copy its gate tile and synchronize locally.
#ifndef LF_SPARSE_GRID80_WIDE_WARP_GATE
#define LF_SPARSE_GRID80_WIDE_WARP_GATE 0
#endif
#ifndef LF_SPARSE_GRID80_SBLK_REG
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
#define LF_SPARSE_GRID80_SBLK_REG 1
#else
#define LF_SPARSE_GRID80_SBLK_REG 0
#endif
#endif
#ifndef LF_SPARSE_GRID80_ADAPTIVE
#define LF_SPARSE_GRID80_ADAPTIVE 0
#endif
#ifndef LF_SPARSE_GRID80_ADAPT_SKIP_CONF
#define LF_SPARSE_GRID80_ADAPT_SKIP_CONF 0
#endif
#ifndef LF_SPARSE_GRID80_ADAPT_TAU128
#define LF_SPARSE_GRID80_ADAPT_TAU128 700
#endif
#ifndef LF_SPARSE_GRID80_ADAPT_TAU192
#define LF_SPARSE_GRID80_ADAPT_TAU192 800
#endif
#ifndef LF_SPARSE_GRID80_ADAPT_TAU_DENSE
#define LF_SPARSE_GRID80_ADAPT_TAU_DENSE 450
#endif
#ifndef LF_SPARSE_GRID80_ADAPT_PEAK_GAP
#define LF_SPARSE_GRID80_ADAPT_PEAK_GAP 350
#endif
#ifndef LF_SPARSE_GRID80_ADAPT_HIST
#define LF_SPARSE_GRID80_ADAPT_HIST 0
#endif
#ifndef LF_SPARSE_GRID80_LONG
#define LF_SPARSE_GRID80_LONG 0
#endif
#ifndef LF_SPARSE_GRID80_LONG_ENV
#define LF_SPARSE_GRID80_LONG_ENV 0
#endif
#ifndef LF_SPARSE_GRID80_LONG_K
#define LF_SPARSE_GRID80_LONG_K 256
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SAFE
#define LF_SPARSE_GRID80_WIDE_SAFE 0
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && LF_SPARSE_GRID80_WIDE_SAFE != 1
#error "LF_SPARSE_GRID80_WIDE_SAFE must be 0 or 1"
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SAFE_ENV
#define LF_SPARSE_GRID80_WIDE_SAFE_ENV 0
#endif
#if LF_SPARSE_GRID80_WIDE_SAFE_ENV != 0 && LF_SPARSE_GRID80_WIDE_SAFE_ENV != 1
#error "LF_SPARSE_GRID80_WIDE_SAFE_ENV must be 0 or 1"
#endif

#if LF_SPARSE_GRID80
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
#include "sg80_wide_safe.h"
#endif
#include "sparsegrid80_long_common.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <unistd.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sparsegrid80 {
#if LF_SPARSE_GRID80_QB16
constexpr int QB = 16;
constexpr int BK = 8;
constexpr int RB = LF_SPARSE_GRID80_QB16_RB;
constexpr int HEADS = 4;
constexpr int D_HEAD = 32;
constexpr int MAX_NK_BLK = 512;  // supports up to N = 4096 tokens
constexpr int K_KEEP = LF_SPARSE_GRID80_QB16_K;
constexpr int NK_KEEP = K_KEEP / BK;
constexpr size_t SMEM_BYTES = 8192;
#else
constexpr int QB = 32;
constexpr int BK = 8;
constexpr int RB = 8;
constexpr int HEADS = 4;
constexpr int D_HEAD = 32;
constexpr int MAX_NK_BLK = 512;  // supports up to N = 4096 tokens
constexpr int K_KEEP = LF_SPARSE_GRID80_K;
constexpr int NK_KEEP = K_KEEP / BK;
constexpr size_t SMEM_BYTES = 8192;
#endif
// WIDE always uses 32 queries and shares one list across eight rows.
constexpr int WIDE_QB = 32, WIDE_RB = 8;
constexpr int WIDE_K_KEEP = LF_SPARSE_GRID80_WIDE_K;
constexpr int WIDE_NK_KEEP = WIDE_K_KEEP / BK;
constexpr int WIDE_K_LONG = LF_SPARSE_GRID80_WIDE_K_LONG;
constexpr int WIDE_NK_LONG = WIDE_K_LONG / BK;
constexpr int WIDE_LONG_MIN_N = 1537;
constexpr int WIDE_ADAPT_K_MIN = 128;
constexpr int WIDE_ADAPT_K_MAX = 256;
constexpr int WIDE_ADAPT_MAX_NK = WIDE_ADAPT_K_MAX / BK;  // 32 blocks (4 slabs of 64 real keys; 0 = dense)
constexpr size_t WIDE_SMEM_BYTES = 40960;  // 2 x (16 KB K/V + 4 KB Bias) -> 4 CTAs/SM on 164 KB sm_80

static_assert(K_KEEP >= BK && (K_KEEP % BK) == 0 && NK_KEEP <= 128,
              "LF_SPARSE_GRID80_K must be a multiple of 8 in [8, 1024]");
static_assert(WIDE_K_KEEP >= 64 && WIDE_K_KEEP <= 256 && (WIDE_K_KEEP % 64) == 0,
              "LF_SPARSE_GRID80_WIDE_K must be 64, 128, 192, or 256");
static_assert(WIDE_K_LONG >= 64 && WIDE_K_LONG <= 256 && (WIDE_K_LONG % 64) == 0,
              "LF_SPARSE_GRID80_WIDE_K_LONG must be 64, 128, 192, or 256");
static_assert(LF_SPARSE_GRID80_ADAPT_TAU128 >= 0 && LF_SPARSE_GRID80_ADAPT_TAU128 <= 1000,
              "LF_SPARSE_GRID80_ADAPT_TAU128 must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_ADAPT_TAU192 >= 0 && LF_SPARSE_GRID80_ADAPT_TAU192 <= 1000,
              "LF_SPARSE_GRID80_ADAPT_TAU192 must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_ADAPT_TAU_DENSE >= 0 && LF_SPARSE_GRID80_ADAPT_TAU_DENSE <= 1000,
              "LF_SPARSE_GRID80_ADAPT_TAU_DENSE must be in [0, 1000]");
static_assert(LF_SPARSE_GRID80_ADAPT_PEAK_GAP > 0 && LF_SPARSE_GRID80_ADAPT_PEAK_GAP <= 1000,
              "LF_SPARSE_GRID80_ADAPT_PEAK_GAP must be in (0, 1000]");

inline constexpr int wideKKeep(int n) { return (n >= WIDE_LONG_MIN_N) ? WIDE_K_LONG : WIDE_K_KEEP; }
inline constexpr int wideNkKeep(int n) { return wideKKeep(n) / BK; }
inline constexpr bool wideFixedDevice(int cc) {
  return cc == 80 || (cc == 86 && (LF_SPARSE_GRID80_WIDE_SM86 || LF_SPARSE_GRID80_WIDE_S32 == 1)) ||
         (cc == 89 && LF_SPARSE_GRID80_WIDE_SM89) ||
         (cc == 120 && LF_SPARSE_GRID80_WIDE_SM12) ||
         (cc == 121 && LF_SPARSE_GRID80_WIDE_SM121);
}
inline constexpr bool wideImage(int sm) {
  return sm >= 80 && (sm < 89 || (sm == 89 && LF_SPARSE_GRID80_WIDE_SM89) ||
                      (sm == 120 && LF_SPARSE_GRID80_WIDE_SM12) ||
                      (sm == 121 && LF_SPARSE_GRID80_WIDE_SM121));
}
inline bool wideSelectorImage(const cudaFuncAttributes& a) {
  return a.ptxVersion >= 80 && a.numRegs > 4 && wideImage(a.binaryVersion > 0 ? a.binaryVersion : a.ptxVersion);
}

inline constexpr size_t align16(size_t bytes) { return (bytes + 15u) & ~size_t(15u); }

// True iff pre names one of the first LF_SPARSE_GRID80_SKIP_BLOCKS blocks of its stack ("trunk.pairformerBlocks.<k>.", "trunk.msaBlocks.<k>.",
// the confidence head's ".blocks.<k>."). It looked for ".blocks." alone, so no trunk block was ever kept dense (CODEX's finding).
// Stateless so every pass and recycle runs the exact same dense/sparse block schedule.
inline bool isEarlyBlock(const char* pre) {
  if constexpr (LF_SPARSE_GRID80_SKIP_BLOCKS <= 0) return false;
  if (!pre) return false;
  const char* p = std::strstr(pre, "locks.");
  if (!p) return false;
  p += 6;
  if (*p < '0' || *p > '9') return false;
  int idx = 0;
  while (*p >= '0' && *p <= '9') {
    idx = idx * 10 + (*p - '0');
    ++p;
  }
  return *p == '.' && idx < LF_SPARSE_GRID80_SKIP_BLOCKS;
}

// Set when the model loads, outside any capture (af3.cu): the model is one whose accuracy was scored with it (FoldBench, 150 targets, seeds
// 42-45, sm_86: OpenBind-0 and Boltz-2), --approx is on and the kernel is in the program. Asked at the first launch instead, a first ask inside
// a capture answered "no" and that pass ran dense.
inline bool ON = false;
inline bool WIDE_ON = false;
inline bool WIDE_ADAPT_ON = false;
#if LF_SPARSE_GRID80_LONG
inline bool WIDE_LONG_ON = false;
inline bool WIDE_LONG_ADAPT_ON = false;

inline bool wideLongAdaptActive() {
#if LF_SPARSE_GRID80_ADAPTIVE
  return WIDE_LONG_ADAPT_ON;
#else
  return false;
#endif
}

inline bool eligibleWideLong(int cc, int n, int heads, int d, size_t rows, const char* pre) {
#if LF_SPARSE_GRID80_WIDE_SM80
  return eligibleWideLongState(WIDE_LONG_ON, wideLongAdaptActive(),
                               LF_SPARSE_GRID80_ADAPT_SKIP_CONF != 0,
                               LF_SPARSE_GRID80_SKIP_BLOCKS,
                               cc, n, heads, d, rows, pre);
#else
  (void)cc; (void)n; (void)heads; (void)d; (void)rows; (void)pre;
  return false;
#endif
}
#endif

inline bool wideAdaptActive() {
#if LF_SPARSE_GRID80_ADAPTIVE
  return WIDE_ADAPT_ON;
#else
  return false;
#endif
}

inline int minTokens(int cc) {
  if (cc == 80) return LF_SPARSE_GRID80_SM80 ? LF_SPARSE_GRID80_MIN_SM80 : LF_SPARSE_GRID80_MIN_A100;
  return LF_SPARSE_GRID80_MIN_N;
}

inline bool eligible(int cc, int n, int heads, int d, size_t rows, const char* pre) {
  const bool archOk = LF_SPARSE_GRID80_ALL_SM80 ? (cc >= 80)
                    : (cc == 86 || (LF_SPARSE_GRID80_SM80 && cc == 80) || (LF_SPARSE_GRID80_OTHER && cc >= 80 && cc < 90));
  if (!ON || !archOk || heads != HEADS || d != D_HEAD || rows == 0) return false;
  if (n < minTokens(cc) || n <= K_KEEP + 64) return false;
  const int nkBlk = (n + BK - 1) / BK;
  if (nkBlk > MAX_NK_BLK || NK_KEEP >= nkBlk) return false;
  if (isEarlyBlock(pre)) return false;
  return true;
}

inline bool eligibleWide(int cc, int n, int heads, int d, size_t rows, const char* pre) {
#if LF_SPARSE_GRID80_WIDE_SM80
#if LF_SPARSE_GRID80_LONG
  if (n > LONG_SHORT_MAX_N) return eligibleWideLong(cc, n, heads, d, rows, pre);
#endif
  if (!WIDE_ON || !wideFixedDevice(cc) || heads < 4 || heads > 16 || d != D_HEAD || rows == 0) return false;
#if LF_SPARSE_GRID80_ADAPT_SKIP_CONF
  // The later confidence blocks also get past the early-block check. Keep their normal
  // attention in this experiment, at both the planner and the launch sites.
  if (wideAdaptActive() && pre &&
      (std::strncmp(pre, "confidence.", sizeof("confidence.") - 1) == 0 ||
       std::strncmp(pre, "ddeConfidence.", sizeof("ddeConfidence.") - 1) == 0)) return false;
#endif
  const int kKeep = wideAdaptActive() ? WIDE_ADAPT_K_MIN : wideKKeep(n);
  const int nkKeep = kKeep / BK;
  if (n < (cc == 89 ? LF_SPARSE_GRID80_WIDE_MIN_SM89 : ((cc == 120 || cc == 121) ? LF_SPARSE_GRID80_WIDE_MIN_SM12 : LF_SPARSE_GRID80_WIDE_MIN_N)) || n <= kKeep + 64) return false;
  const int nkBlk = (n + BK - 1) / BK;
  if (nkBlk > MAX_NK_BLK || nkKeep >= nkBlk) return false;
  if (isEarlyBlock(pre)) return false;
  return true;
#else
  (void)cc; (void)n; (void)heads; (void)d; (void)rows; (void)pre;
  return false;
#endif
}

inline MetaLayout layout(int n, size_t rows) {
  const size_t G = (rows + RB - 1) / RB;
  const size_t nqBlk = (size_t)(n + QB - 1) / QB;
  const size_t nkBlk = (size_t)(n + BK - 1) / BK;
  MetaLayout m{};
  size_t cur = 0;
#if LF_SPARSE_GRID80_QB16
  // Evolved QB=16, BK=8 direct-bias path: FP16 32-dim Q/K means + float max-radii + b_lse only (0 PairBias_sel!).
  m.offQblk  = cur; cur = align16(cur + G * HEADS * nqBlk * D_HEAD * sizeof(half));
  m.offQrad  = cur; cur = align16(cur + G * HEADS * nqBlk * sizeof(float));
  m.offKblk  = cur; cur = align16(cur + G * HEADS * nkBlk * D_HEAD * sizeof(half));
  m.offKrad  = cur; cur = align16(cur + G * HEADS * nkBlk * sizeof(float));
  m.offBlse  = cur; cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur;
  m.offBpm   = cur;
  m.offBidx  = cur; cur = align16(cur + G * HEADS * nqBlk * NK_KEEP * sizeof(int32_t));
#elif LF_SPARSE_GRID80_ANISO
  // FP16-packed 64-dim [mean[32], std[32]] = 128 B/blk (same footprint as 32 floats; drops q_rad, k_rad, b_pm!)
  m.offQblk  = cur; cur = align16(cur + G * HEADS * nqBlk * (2 * D_HEAD) * sizeof(half));
  m.offQrad  = cur;
  m.offKblk  = cur; cur = align16(cur + G * HEADS * nkBlk * (2 * D_HEAD) * sizeof(half));
  m.offKrad  = cur;
  m.offBlse  = cur; cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur; cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBpm   = cur;
  m.offBidx  = cur; cur = align16(cur + G * HEADS * nqBlk * NK_KEEP * sizeof(int32_t));
#else
  m.offQblk = cur;  cur = align16(cur + G * HEADS * nqBlk * D_HEAD * sizeof(float));
  m.offQrad = cur;  cur = align16(cur + G * HEADS * nqBlk * sizeof(float));
  m.offKblk = cur;  cur = align16(cur + G * HEADS * nkBlk * D_HEAD * sizeof(float));
  m.offKrad = cur;  cur = align16(cur + G * HEADS * nkBlk * sizeof(float));
  m.offBlse = cur;  cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur; cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBpm = cur;   cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBidx = cur;  cur = align16(cur + G * HEADS * nqBlk * NK_KEEP * sizeof(int32_t));
#endif
  m.totalBytes = cur;
  return m;
}

inline size_t metaBytes(int n, size_t rows) { return layout(n, rows).totalBytes; }

inline MetaLayout layoutWideFor(int n, size_t rows, int heads, int nkKeep) {
  const size_t G = (rows + WIDE_RB - 1) / WIDE_RB;
  const size_t H = (size_t)heads;
  const size_t nqBlk = (size_t)(n + WIDE_QB - 1) / WIDE_QB;
  const size_t nkBlk = (size_t)(n + BK - 1) / BK;
  MetaLayout m{};
  size_t cur = 0;
  m.offQblk = cur;  cur = align16(cur + G * H * nqBlk * D_HEAD * sizeof(float));
  m.offQrad = cur;  cur = align16(cur + G * H * nqBlk * sizeof(float));
  m.offKblk = cur;  cur = align16(cur + G * H * nkBlk * D_HEAD * sizeof(float));
  m.offKrad = cur;  cur = align16(cur + G * H * nkBlk * sizeof(float));
  m.offBlse = cur;  cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur; cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBpm = cur;   cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBidx = cur;  cur = align16(cur + G * H * nqBlk * (size_t)nkKeep * sizeof(int32_t));
  m.totalBytes = cur;
  return m;
}

#if LF_SPARSE_GRID80_ADAPTIVE
inline MetaLayout layoutWideAdapt(int n, size_t rows, int heads) {
  const size_t G = (rows + WIDE_RB - 1) / WIDE_RB;
  const size_t H = (size_t)heads;
  const size_t nqBlk = (size_t)(n + WIDE_QB - 1) / WIDE_QB;
  const size_t nkBlk = (size_t)(n + BK - 1) / BK;
  MetaLayout m{};
  size_t cur = 0;
  // Each Q/K block holds 32 half means, 32 half standard deviations and one
  // nonfinite flag at the corresponding radius offset. Counts of zero request
  // all real keys. Other counts index up to WIDE_ADAPT_MAX_NK real blocks.
  m.offQblk  = cur; cur = align16(cur + G * H * nqBlk * (2 * D_HEAD) * sizeof(half));
  m.offQrad  = cur; cur = align16(cur + G * H * nqBlk * sizeof(uint8_t));
  m.offKblk  = cur; cur = align16(cur + G * H * nkBlk * (2 * D_HEAD) * sizeof(half));
  m.offKrad  = cur; cur = align16(cur + G * H * nkBlk * sizeof(uint8_t));
  m.offBlse  = cur; cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur; cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBpm   = cur; cur = align16(cur + G * H * nqBlk * sizeof(uint8_t));
  m.offBidx  = cur; cur = align16(cur + G * H * nqBlk * (size_t)WIDE_ADAPT_MAX_NK * sizeof(int32_t));
  m.totalBytes = cur;
  return m;
}
#endif

inline MetaLayout layoutWide(int n, size_t rows, int heads) {
#if LF_SPARSE_GRID80_LONG
  if (n > LONG_SHORT_MAX_N) {
#if LF_SPARSE_GRID80_ADAPTIVE
    if (WIDE_LONG_ADAPT_ON) return layoutWideAdaptLong(n, rows, heads);
#endif
    return layoutWideLongFor(n, rows, heads, LONG_NK_KEEP);
  }
#endif
#if LF_SPARSE_GRID80_ADAPTIVE
  if (WIDE_ADAPT_ON) return layoutWideAdapt(n, rows, heads);
#endif
  return layoutWideFor(n, rows, heads, wideNkKeep(n));
}
inline size_t metaBytesWide(int n, size_t rows, int heads) { return layoutWide(n, rows, heads).totalBytes; }

inline size_t biasSelElements(int n, size_t rows) {
#if LF_SPARSE_GRID80_ANISO || LF_SPARSE_GRID80_QB16
  (void)n; (void)rows;
  return 0;
#else
  const size_t G = (rows + RB - 1) / RB;
  return G * HEADS * (size_t)n * (size_t)K_KEEP;
#endif
}
// what the two buffers take, for the room the caller plans with: fixedBytes once a chunk (the bias tables, and the last group
// of eight rows when it is not full), bytesPerRow for each of its rows (WARP: spread over 256 rows, the tables were 2.7 MB
// short for a chunk of 32 at 4,096 tokens)
inline size_t groupBytes(int n) { return metaBytes(n, RB) - metaBytes(n, 0) + biasSelElements(n, RB) * sizeof(half); }
inline size_t bytesPerRow(int n) { return (groupBytes(n) + RB - 1) / RB; }
inline size_t fixedBytes(int n) { return metaBytes(n, 0) + groupBytes(n); }

// Wide zero-PairBias_sel form: only metaBytesWide is allocated (no PairBias_sel buffer).
inline size_t groupBytesWide(int n, int heads) { return metaBytesWide(n, WIDE_RB, heads) - metaBytesWide(n, 0, heads); }
inline size_t bytesPerRowWide(int n, int heads) { return (groupBytesWide(n, heads) + WIDE_RB - 1) / WIDE_RB; }
inline size_t fixedBytesWide(int n, int heads) { return metaBytesWide(n, 0, heads) + groupBytesWide(n, heads); }

#if defined(LF_BUILD_NO_SPARSEGRID80) && LF_BUILD_NO_SPARSEGRID80
inline bool ready() { return false; }
inline bool wideReady() { return false; }
inline bool wideAdaptReady() { return false; }
#else
// True iff the compiled binary contains sm_80+ device code for the Bean kernel. Call outside capture.
bool ready();
// True iff the compiled binary contains sm_80 wide sparseFlash80K device code and SMEM attributes are set. Call outside capture.
bool wideReady();
// True iff the compiled binary contains sm_80..sm_88 Adaptive-K wide device code and SMEM attributes are set on the active device. Call outside capture.
bool wideAdaptReady();
#endif
#if LF_SPARSE_GRID80_LONG
#if defined(LF_BUILD_NO_SM8X) && LF_BUILD_NO_SM8X
inline bool wideLongReady() { return false; }
inline bool wideAdaptLongReady() { return false; }
#else
// True iff the compiled binary contains sm_80 BK=16 long (N=4097..8192) device code and SMEM attributes are set. Call outside capture.
bool wideLongReady();
// True iff the compiled binary contains sm_80 BK=16 Adaptive-K long device code and SMEM attributes are set. Call outside capture.
bool wideAdaptLongReady();
#endif
#endif

#ifndef LF_SPARSE_GRID80_RECALL
#define LF_SPARSE_GRID80_RECALL 0
#endif
#if LF_SPARSE_GRID80_RECALL
// Measurement only. The caller fills this in immediately before launch so the diagnostic can hold
// its projected gated delta against the destination this attention is about to add into. WARP and
// KITE both named the same thing: the ACTUAL destination, with into(pair) resolved at the caller,
// because under a parallel pair update the row pass accumulates into a different buffer than the
// column pass reads, and a pooled pair RMS cannot stand in for it.
struct RecallDest {
  float* pair;           // into(pair), resolved by the caller; bf16 storage when pair16
  const half* Wout;      // the output projection, [Wd][C] input-major (gridOutSK: Wout + k * C + c)
  const float* outBias;  // added once by the projection, not per head
  int n, C, r0;
  bool tr, pair16, on;
  bool sampled;   // set by launch: true only when this call recorded sampled positions
};
inline RecallDest RECALL_DEST{};
// Launched by the caller once the output projection has written, to check what it actually added
// against what the diagnostic predicted. Defined in the main TU alongside the kernels.
#if defined(LF_BUILD_NO_SPARSEGRID80) && LF_BUILD_NO_SPARSEGRID80
inline void recallCheck(float*, bool, int, int, int, bool, int, const float*, cudaStream_t) {
  std::fprintf(stderr, "Error: sparsegrid80::recallCheck called in build without sm_8x kernels\n");
  std::fflush(stderr);
  _exit(1);
}
#else
void recallCheck(float* dest, bool pair16, int n, int C, int r0, bool tr, int nqBlk,
                 const float* outBias, cudaStream_t stream);
#endif
#endif

#if defined(LF_BUILD_NO_SPARSEGRID80) && LF_BUILD_NO_SPARSEGRID80
inline void launch(const half*, const half*, int, half*,
                   int, size_t, float, void*, half*, unsigned*, cudaStream_t) {
  std::fprintf(stderr, "Error: sparsegrid80::launch called in build without sm_8x kernels\n");
  std::fflush(stderr);
  _exit(1);
}
#else
// Launch evolved selector + zero-copy Direct-QKVg Bean v0.5.3 sparse attention kernel.
void launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, size_t rows, float scale, void* metaBuf, half* biasSelBuf, unsigned* pvOvf, cudaStream_t stream);
#endif

// One grid invocation can carry the row-independent bias tables forward.
// Storage is set only when the caller can keep it live between launches.
struct WideBiasReuse {
  void* storage = nullptr;
  std::size_t capacity = 0;
  bool ready = false;

  constexpr std::size_t layoutRows(std::size_t rows) const {
    return capacity > rows ? capacity : rows;
  }

  constexpr void retain(void* next, std::size_t rows) {
    if (storage != next || capacity != rows) ready = false;
    storage = next;
    capacity = rows;
  }
};

#if defined(LF_BUILD_NO_SPARSEGRID80) && LF_BUILD_NO_SPARSEGRID80
inline bool launchWideF16(const half*, const half*, int, half*,
                          int, int, size_t, float, bool,
                          void*, unsigned*, cudaStream_t, const WideBiasReuse* = nullptr) {
  std::fprintf(stderr, "Error: sparsegrid80::launchWideF16 called in build without sm_8x kernels\n");
  std::fflush(stderr);
  _exit(1);
}
inline bool launchWideBf16(const half*, const half*, int, __nv_bfloat16*,
                           int, int, size_t, float, bool,
                           void*, unsigned*, cudaStream_t, const WideBiasReuse* = nullptr) {
  std::fprintf(stderr, "Error: sparsegrid80::launchWideBf16 called in build without sm_8x kernels\n");
  std::fflush(stderr);
  _exit(1);
}
#else
// Launch zero-PairBias_sel fused selector + pure-16-bit Tensor Core sparse attention kernel.
// Supports H in [4..16], D=32, both half and __nv_bfloat16 output, row or direct-transposed col output.
bool launchWideF16(const half* qkvg, const half* bias, int stride, half* out,
                   int n, int heads, size_t rows, float scale, bool trOut,
                   void* metaBuf, unsigned* pvOvf, cudaStream_t stream, const WideBiasReuse* reuse = nullptr);
bool launchWideBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                    int n, int heads, size_t rows, float scale, bool trOut,
                    void* metaBuf, unsigned* pvOvf, cudaStream_t stream, const WideBiasReuse* reuse = nullptr);
#endif
#if LF_SPARSE_GRID80_LONG
#if defined(LF_BUILD_NO_SM8X) && LF_BUILD_NO_SM8X
inline bool launchWideLongF16(const half*, const half*, int, half*,
                              int, int, size_t, float, bool,
                              void*, unsigned*, cudaStream_t, const WideBiasReuse* = nullptr) { return false; }
inline bool launchWideLongBf16(const half*, const half*, int, __nv_bfloat16*,
                               int, int, size_t, float, bool,
                               void*, unsigned*, cudaStream_t, const WideBiasReuse* = nullptr) { return false; }
#else
bool launchWideLongF16(const half* qkvg, const half* bias, int stride, half* out,
                       int n, int heads, size_t rows, float scale, bool trOut,
                       void* metaBuf, unsigned* pvOvf, cudaStream_t stream, const WideBiasReuse* reuse = nullptr);
bool launchWideLongBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                        int n, int heads, size_t rows, float scale, bool trOut,
                        void* metaBuf, unsigned* pvOvf, cudaStream_t stream, const WideBiasReuse* reuse = nullptr);
#endif
#endif

template <class OT>
inline bool launchWide(const half* qkvg, const half* bias, int stride, OT* out,
                       int n, int heads, size_t rows, float scale, bool trOut,
                       void* metaBuf, unsigned* pvOvf, cudaStream_t stream, const WideBiasReuse* reuse = nullptr) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
#if LF_SPARSE_GRID80_LONG
  if (n > LONG_SHORT_MAX_N) {
    if constexpr (std::is_same_v<OT, half>) {
      return launchWideLongF16(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream, reuse);
    } else {
      return launchWideLongBf16(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream, reuse);
    }
  }
#endif
  if constexpr (std::is_same_v<OT, half>) {
    return launchWideF16(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream, reuse);
  } else {
    return launchWideBf16(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream, reuse);
  }
}
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
inline MetaLayout layoutWideSafe(int n, size_t rows, int heads, int nkKeep) {
  const auto l = sg80_wide_safe::safeBufLayout(n, rows, heads, nkKeep);
  MetaLayout m{};
  m.offQblk  = l.offQenv;
  m.offQrad  = l.offQbad;
  m.offKblk  = l.offKenv;
  m.offKrad  = l.offKbad;
  m.offBlse  = l.offBqavg;
  m.offBmean = l.offBqmax;
  m.offBpm   = 0u;
  m.offBidx  = l.offBidx;
  m.totalBytes = l.totalBytes;
  return m;
}
inline size_t metaBytesWideSafe(int n, size_t rows, int heads, int nkKeep) {
  return layoutWideSafe(n, rows, heads, nkKeep).totalBytes;
}
inline size_t groupBytesWideSafe(int n, int heads, int nkKeep) {
  return metaBytesWideSafe(n, WIDE_RB, heads, nkKeep) - metaBytesWideSafe(n, 0, heads, nkKeep);
}
inline size_t bytesPerRowWideSafe(int n, int heads, int nkKeep) {
  return (groupBytesWideSafe(n, heads, nkKeep) + WIDE_RB - 1) / WIDE_RB;
}
inline size_t fixedBytesWideSafe(int n, int heads, int nkKeep) {
  return metaBytesWideSafe(n, 0, heads, nkKeep) + groupBytesWideSafe(n, heads, nkKeep);
}

#if defined(LF_BUILD_NO_SPARSEGRID80) && LF_BUILD_NO_SPARSEGRID80
inline bool wideSafeReady() { return false; }
inline bool launchWideSafeF16(const half*, const half*, int, half*,
                              int, int, size_t, float, bool,
                              int, const sg80_wide_safe::ChainFloorSpec&,
                              void*, unsigned*, cudaStream_t,
                              const WideBiasReuse* = nullptr) {
  std::fprintf(stderr, "Error: sparsegrid80::launchWideSafeF16 called in build without sm_8x kernels\n");
  std::fflush(stderr);
  _exit(1);
}
inline bool launchWideSafeBf16(const half*, const half*, int, __nv_bfloat16*,
                               int, int, size_t, float, bool,
                               int, const sg80_wide_safe::ChainFloorSpec&,
                               void*, unsigned*, cudaStream_t,
                               const WideBiasReuse* = nullptr) {
  std::fprintf(stderr, "Error: sparsegrid80::launchWideSafeBf16 called in build without sm_8x kernels\n");
  std::fflush(stderr);
  _exit(1);
}
#else
// True iff compiled binary has sm_80/sm_86 safe wide selector + sparseFlash80K device code
// and dynamic SMEM opt-in is configured on the active device. Call outside capture.
bool wideSafeReady();

bool launchWideSafeF16(const half* qkvg, const half* bias, int stride, half* out,
                       int n, int heads, size_t rows, float scale, bool trOut,
                       int nkKeep, const sg80_wide_safe::ChainFloorSpec& floor,
                       void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                       const WideBiasReuse* reuse = nullptr);
bool launchWideSafeBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                        int n, int heads, size_t rows, float scale, bool trOut,
                        int nkKeep, const sg80_wide_safe::ChainFloorSpec& floor,
                        void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                        const WideBiasReuse* reuse = nullptr);
#endif

template <class OT>
inline bool launchWideSafe(const half* qkvg, const half* bias, int stride, OT* out,
                           int n, int heads, size_t rows, float scale, bool trOut,
                           int nkKeep, const sg80_wide_safe::ChainFloorSpec& floor,
                           void* metaBuf, unsigned* pvOvf, cudaStream_t stream,
                           const WideBiasReuse* reuse = nullptr) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  if constexpr (std::is_same_v<OT, half>) {
    return launchWideSafeF16(qkvg, bias, stride, out, n, heads, rows, scale, trOut,
                             nkKeep, floor, metaBuf, pvOvf, stream, reuse);
  } else {
    return launchWideSafeBf16(qkvg, bias, stride, out, n, heads, rows, scale, trOut,
                              nkKeep, floor, metaBuf, pvOvf, stream, reuse);
  }
}
#endif
}  // namespace sparsegrid80
#endif
