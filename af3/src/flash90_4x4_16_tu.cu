// 16-bit Hopper 4x4 PV_HACC triangle attention kernels.
#define LF_FL16_4X4_TU 1
#include "flash90_4x4_common.cuh"
#include "trim16_mode.h"
#include "flash90_sp_128.h"
#if defined(LF_AF2_SP) && LF_AF2_SP && LF_FL_SP_SEER
#include "af2_soft_mask.h"
#endif

// 16-bit sparse attention: 1 reads an item's key-tile mask before the wait for its query slot, 2 also sends its first key tile
#ifndef LF_FL16_SEER_EARLY
#define LF_FL16_SEER_EARLY 0
#endif

// Use the shared halfword selector for the four-row pipeline's high bias reloads.
#ifndef LF_FL16_4P_RELOAD_SELECT
#define LF_FL16_4P_RELOAD_SELECT 0
#endif

// Opt-in 32-bit key-mask traversal for the ordinary combined sparse issuer.
#ifndef LF_FL16_SEER_WORD_CURSOR
#define LF_FL16_SEER_WORD_CURSOR 0
#endif

// Independent experiments for the wide gated sparse kernel only. The 16-bit
// bias is reused across row groups, unlike the row-specific Q/K/V streams.
#ifndef LF_FL16_SEER_BHINT
#define LF_FL16_SEER_BHINT 0
#endif
#ifndef LF_FL16_SEER_HEAD
#define LF_FL16_SEER_HEAD 0
#endif

// WARP #1256. Rotate complete groups of four quads when G fixes a CTA
// to the same quarter each wave. All producers and consumers use itemAt.
#ifndef LF_FL16_SEER_ROT4
#define LF_FL16_SEER_ROT4 2 // 0 off, 1 all sparse, 2 gated sparse only (R9)
#endif

// Wide sparse PAIR8: spread the doubled K/V tail over all CTAs.
#ifndef LF_FL16_SEER_ROT11
#define LF_FL16_SEER_ROT11 1
#endif
// Opt-in rotation for the static ungated 21- and 22-tile PAIR8 forms.
#ifndef LF_FL16_SEER_ROT11_UNGATED
#define LF_FL16_SEER_ROT11_UNGATED 0
#endif

// #1410 (sacdallago and s2-m): rotate heads independently of the query schedule.
#ifndef LF_FL16_SEER_ROT_H
#define LF_FL16_SEER_ROT_H 0
#endif

// Dense PAIR8 only. Rotate 11-item groups on grids divisible by 11.
#ifndef LF_FL16_DENSE_ROT11
#define LF_FL16_DENSE_ROT11 0
#endif
// KITE: spread the doubled tail of dense PAIR8 groups across adjacent CTAs.
// 0 disables it, 1 enables it, 2 also logs the first eligible host dispatch.
#ifndef LF_FL16_DENSE_SWAP3
#define LF_FL16_DENSE_SWAP3 0
#endif
#if LF_FL16_DENSE_SWAP3 < 0 || LF_FL16_DENSE_SWAP3 > 2
#error "LF_FL16_DENSE_SWAP3 must be in 0..2"
#endif
// WARP C367 (41b857bc), partial eight-row groups. Try the dense,
// four-head form with two query tiles left and separate row dimensions.
#ifndef LF_FL16_PAIR8_ROWS
#define LF_FL16_PAIR8_ROWS 0
#endif
// Extend the existing dense wide 4m+1 schedule beyond LAST=32. Each bit
// enables one more final key width (1: 16, 2: 48, 4: 64).
#ifndef LF_FL16_PAIR8_R1_WIDE
#define LF_FL16_PAIR8_R1_WIDE 7
#endif

// Sparse 16-bit dynamic atomic-ticket work stealing (matches 8-bit LF_FL_SP_DYN).
#ifndef LF_FL16_SP_DYN
#define LF_FL16_SP_DYN 1
#endif

namespace fl90 {

#ifndef LF_E8_UNPACK_MOV
#define LF_E8_UNPACK_MOV 1
#endif
#ifndef LF_FL16_4X4_4P
#define LF_FL16_4X4_4P 1
#endif
#ifndef LF_FLASH90_GATED_LUT
#define LF_FLASH90_GATED_LUT 1
#endif
#ifndef LF_FL16_PAIR8_LUT
#define LF_FL16_PAIR8_LUT 0
#endif

#if LF_BILINEAR_QK_D16
#define FL16_DQK_ARG , DQK
#else
#define FL16_DQK_ARG
#endif
#if LF_WIDE_KV16_PACK
#define FL16_KVPK_ARG , (GATED && QWG && !SPARSE)
#else
#define FL16_KVPK_ARG
#endif

#if LF_BILINEAR_QK_D16
template <bool IS_P8, bool APPROX, bool GATED, int DQK = 32>
#else
template <bool IS_P8, bool APPROX, bool GATED>
#endif
struct Fl16SmemCfg {
#if !LF_BILINEAR_QK_D16
  static constexpr int DQK = 32;
#endif
  static constexpr int D = 32, NST = 2, QSLOTS = 1;
  static constexpr int KV_ROW = BK * (DQK + D) * 2;
  static constexpr int KV0_OFF = IS_P8 ? (6 * BIAS_B) : (4 * BIAS_B);
  static constexpr int KV1_OFF = 2 * BIAS_B;
  static constexpr int STG = KV0_OFF + 4 * KV_ROW;
  static constexpr int Q_TILE = 4 * BQ * DQK * 2;
  static constexpr int Q_QUAD = 4 * Q_TILE;
  static constexpr int O_ONES = NST * STG;
  static constexpr int O_Q = O_ONES + 2048;
  static constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  static constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8 + ((LF_FL16_SP_SEER || LF_FL16_SEER_WIDE || LF_AF2_ONLY_ON || LF_FL_SP_128TILE) ? 16 : 0);
  // The transposed SW64 B operand of m64n40k16 holds 32 V columns, then
  // 8 columns of 1/outSc at O_ONES. The latter use 16 rows of 64 bytes.
  // Every K step advances V but reduces the leading offset by the same
  // amount. Its denominator always starts at O_ONES, including paired KV.
  static constexpr bool IN_ONES = IS_P8 && (LF_FL16_PAIR8_LUT != 0);
  static constexpr int O_GLUT = IN_ONES ? O_ONES + 1024 : ((TOTAL_B + 15) & ~15);
  static constexpr bool HAS_GATE_LUT = (LF_FLASH90_GATED_LUT != 0) && GATED && APPROX && (LF_Q16_BYTES != 0) && (O_GLUT + 1024 <= 232448);
  static constexpr bool SHARE_ONES = IN_ONES && HAS_GATE_LUT;
  static_assert(!SHARE_ONES || (D == 32 && BK == 64 && O_GLUT + 1024 == O_Q), "4x4 pair gate storage");
  static constexpr size_t SMEM_B = (size_t)((HAS_GATE_LUT && !IN_ONES) ? (O_GLUT + 1024) : TOTAL_B);
};

// X85/X120: 16-bit R=4 rows x TQ=4 query tiles (PV_HACC EF16, NST=2, QSLOTS=1, 198,704 B SMEM).
// When QWG=true, quads assign 1 query tile per consumer WG across 4 rows (4x fewer bias ldmatrix loads,
// 16-word S + 16-word held bias, interleaved ex2 + PV MMA), while triplets either drain wg==3 (USE_4P) or keep row-per-WG.
// WARP #1257. For two interleaved heads the combined sequence of query
// groups and head indices repeats every 2*qtp items. Keep the divisor qtp.
#ifndef LF_FL16_SEER_HP2
#define LF_FL16_SEER_HP2 0
#endif
#if LF_FL16_SP_DYN
template <class K>
static void launchPdl4Split16(K kernel, dim3 grid, dim3 block, size_t smem, const Params& p, SplitTail st, cudaStream_t stream, bool usePdl,
                              bool pairedPeriod = false, uint32_t* dynTicket = nullptr) {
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
    if (cudaLaunchKernelEx(&cfg, kernel, p, st, dynTicket) != cudaSuccess) { fprintf(stderr, "flash90_4x4_16: pdl launch failed\n"); exit(1); }
  } else {
    kernel<<<grid, block, smem, stream>>>(p, st, dynTicket);
  }
}
#endif
#if LF_BILINEAR_QK_D16
template <int LAST, bool APPROX, bool QWG = false, bool BS3 = false, bool BIAS_T = false, int PAIR8 = 0, bool GATED = false, bool RF3_TRIM = false, bool SPARSE = false, int SP_MODE = -1, int DQK = 32>
#else
template <int LAST, bool APPROX, bool QWG = false, bool BS3 = false, bool BIAS_T = false, int PAIR8 = 0, bool GATED = false, bool RF3_TRIM = false, bool SPARSE = false, int SP_MODE = -1>
#endif
#if LF_FL16_SP_DYN
__global__ void __launch_bounds__(640, 1) streamRows16_4x4K(const __grid_constant__ Params p, const __grid_constant__ SplitTail st, uint32_t* dynTicket) {
#else
__global__ void __launch_bounds__(640, 1) streamRows16_4x4K(const __grid_constant__ Params p, const __grid_constant__ SplitTail st) {
#endif
#if LF_FL90
#if LF_FL8_ONLY
  if constexpr (true) { __trap(); } else {
#endif
  constexpr bool IS_P8 = (PAIR8 > 0);
  constexpr bool rotateQuads = SPARSE && (LF_FL16_SEER_ROT4 == 1 || (GATED && LF_FL16_SEER_ROT4 == 2));
  static_assert(!IS_P8 || ((QWG && BS3) || (!APPROX && !QWG)), "PAIR8 requires (QWG+BS3 or !APPROX)");
#if LF_BILINEAR_QK_D16
  using Sm = Fl16SmemCfg<IS_P8, APPROX, GATED, DQK>;
#else
  constexpr int DQK = 32;
  using Sm = Fl16SmemCfg<IS_P8, APPROX, GATED>;
#endif
  constexpr int D = Sm::D, NST = Sm::NST, QSLOTS = Sm::QSLOTS;
  constexpr int KV_ROW = Sm::KV_ROW, KV0_OFF = Sm::KV0_OFF, KV1_OFF = Sm::KV1_OFF, STG = Sm::STG;
  constexpr int Q_TILE = Sm::Q_TILE, Q_QUAD = Sm::Q_QUAD;
  constexpr uint32_t Q_ROW_B = (uint32_t)(BQ * DQK * 2);
  constexpr uint32_t K_ROW_B = (uint32_t)(BK * DQK * 2);
  constexpr uint32_t V_ROW_B = (uint32_t)(BK * D * 2);
  constexpr uint32_t K_RSTEP_B = (DQK == 16) ? K_ROW_B : (uint32_t)KV_ROW;
  constexpr uint32_t V_OFF_B = (DQK == 16) ? (4u * K_ROW_B) : K_ROW_B;
  constexpr uint32_t V_RSTEP_B = (DQK == 16) ? V_ROW_B : (uint32_t)KV_ROW;
  constexpr uint32_t KD_RSTEP_C = K_RSTEP_B >> 4;
  constexpr uint64_t V_RPOS_C = (((uint64_t)(V_RSTEP_B >> 4)) << 16) - (uint64_t)(V_RSTEP_B >> 4);
  auto descQ = [](uint32_t addr) __attribute__((always_inline)) -> uint64_t {
    if constexpr (DQK == 16) { return desc32(addr); }
    else { return desc64(addr); }
  };
  constexpr int O_ONES = Sm::O_ONES, O_Q = Sm::O_Q, O_BARS = Sm::O_BARS, TOTAL_B = Sm::TOTAL_B;
  constexpr int O_GLUT = Sm::O_GLUT;
  constexpr bool HAS_GATE_LUT = Sm::HAS_GATE_LUT;
  static_assert(Sm::SMEM_B <= 232448, "streamRows16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(qEmpty + QSLOTS);
  const int tid = threadIdx.x, wg = LF_FL16_4X4_OPT ? __shfl_sync(~0u, tid >> 7, 0) : (tid >> 7), lane = tid & 31;
  const int n = p.n, heads = p.heads, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  const bool p8Rem1 = (PAIR8 == 2) && ((qt1 & 3) == 1);
  const int qFullP8 = p8Rem1 ? ((qt1 - 5) >> 2) : ((qt1 - 2) >> 2);
  const int perRowP8 = qFullP8 + (p8Rem1 ? 1 : 0);
  // Match the host item count and fdRg8. Keep all producer and consumer
  // warps on the same item sequence, even for an empty second half.
  const int perSgP8 = 2 * perRowP8 + 1, rg8 = (rg4 + (LF_FL16_PAIR8_ROWS != 0)) >> 1;
  const int totalItemsP8 = rg8 * heads * perSgP8;
  const bool use3w = (st.kvFirst == 3);
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, use3w ? 2 : 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outSc));
  if (tid < (Sm::SHARE_ONES ? 256 : 512)) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  if constexpr (HAS_GATE_LUT) {
    if (p.qBytes && tid < 256) {
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)tid));
      const float fv = __low2float(asH2(h2));
      float th;
      asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * fv));
      reinterpret_cast<float*>(smem + O_GLUT)[tid] = fmaf(0.5f, th, 0.5f);
    }
  }
  const float* gateLut = HAS_GATE_LUT ? reinterpret_cast<const float*>(smem + O_GLUT) : nullptr;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
#if !LF_FL_FASTDIV
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const bool pairedPeriod = LF_FL16_SEER_HP2 && SPARSE && p.rowHeads && heads == 4 && st.headPair;
  const int period = pairedPeriod ? 2 * qtp : qtp;
  const int rotMode = (IS_P8 || nTrip == 0 || gcdInt(G, period) == 1) ? 0
                    : (pairedPeriod && (G & 1)) ? (gcdInt(G + 2, period) == 1 ? 2 : 4)
                    : (gcdInt(G + 1, period) == 1) ? 1
                    : (gcdInt(G + 3, period) == 1) ? 3 : 5;
#endif
#if LF_FL16_SP_DYN
  int dynItem = 0;
  constexpr bool DYN_T = SPARSE && APPROX;
  const bool dynOn = DYN_T && !use3w && (dynTicket != nullptr);
#endif
  // For each row group this is a permutation of all heads. PAIR8 uses
  // the same group for its two four-row halves and its eight-row tail.
  auto rotateHead = [&](int h, int group) {
    if constexpr (LF_FL16_SEER_ROT_H && SPARSE && GATED) {
      if (p.rowHeads && heads > 4) {
#if LF_FL_FASTDIV
        h += st.fdH.rem(group, heads);
#else
        h += group % heads;
#endif
        if (h >= heads) h -= heads;
      }
    }
    return h;
  };
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip, bool& isPair) -> bool {
    if constexpr (IS_P8) {
#if LF_FL16_SP_DYN
      const int item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
#else
      const int item = (int)blockIdx.x + k * G;
#endif
      if (item >= totalItemsP8) return false;
      int sg, qi;
#if LF_FL_FASTDIV
      const int grp = st.fdPerSg.div(item);
      qi = item - grp * perSgP8;
      if (p.rowHeads) {
        if (heads == 4) { sg = grp >> 2; h = grp & 3; }
        else { sg = st.fdH.div(grp); h = grp - sg * heads; }
      } else {
        if (heads == 4) {
          const int hi = (grp >= 2 * rg8), r = grp - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; sg = r - lo * rg8;
        } else {
          h = st.fdRg8.div(grp); sg = grp - h * rg8;
        }
      }
#else
      if (p.rowHeads) {
        const int hp = heads * perSgP8;
        sg = item / hp; const int rem = item - sg * hp;
        h = rem / perSgP8; qi = rem - h * perSgP8;
      } else {
        const int sp = rg8 * perSgP8;
        h = item / sp; const int rem = item - h * sp;
        sg = rem / perSgP8; qi = rem - sg * perSgP8;
      }
#endif
#if LF_FL16_DENSE_SWAP3
      if constexpr (!SPARSE) {
        // PAIR8 excludes SPLIT. The host puts G/3 in the otherwise unused S.
        // Choose by group, never by wave k: a group can straddle two waves.
        if (st.S) {
#if LF_FL_FASTDIV
          const int r = st.fdG.rem(grp, G);
#else
          const int group = p.rowHeads ? sg * heads + h : h * rg8 + sg;
          const int r = group % G;
#endif
          const int last = perSgP8 - 1;
          const int other = last - (r >= st.S) - (r >= 2 * st.S);
          qi = qi == last ? other : (qi == other ? last : qi);
        }
      }
#endif
      h = rotateHead(h, sg);
      constexpr bool rotateUngated = SPARSE && APPROX && !GATED && LF_FL16_SEER_ROT11_UNGATED;
      if constexpr ((SPARSE && GATED && LF_FL16_SEER_ROT11 && PAIR8 == 1) ||
                    (!SPARSE && LF_FL16_DENSE_ROT11) || rotateUngated) {
        // These forms have ten ordinary items and one eight-row pair.
        // A grid divisible by 11 keeps each group in a single static wave,
        // including the short last wave, so its items share the same k.
        const bool rotateShape = rotateUngated ? (heads == 4 && qt1 == (PAIR8 == 2 ? 21 : 22)) : (qt1 == 22);
#if LF_FL16_SP_DYN
        const bool staticItems = rotateUngated ? (dynTicket == nullptr) : !dynOn;
#else
        const bool staticItems = true;
#endif
        if (staticItems && rotateShape && G % 11 == 0)
          qi = int((unsigned(qi) + unsigned(k)) % 11u);
      }
      if (qi < perRowP8) {
        isPair = false; isTrip = p8Rem1 && (qi == qFullP8); row0 = (sg << 3); q0 = (qi << 2) * BQ;
      } else if (qi < 2 * perRowP8) {
        const int lq = qi - perRowP8;
        isPair = false; isTrip = p8Rem1 && (lq == qFullP8); row0 = (sg << 3) + 4; q0 = (lq << 2) * BQ;
      } else {
        isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
      }
      return true;
    } else {
      if (SP_MODE == 1 || (SP_MODE < 0 && st.on)) {
      if constexpr (SP_MODE != 0) {
      isPair = false;
      const int c = (int)blockIdx.x;
      int grp, qTile0;
      auto splitDiv = [&](int qIdx) __attribute__((always_inline)) {
        if (qIdx < st.unsplitQ) {
#if LF_FL_FASTDIV
          grp = st.fdQ.div(qIdx); qTile0 = (qIdx - grp * st.qtp) * 4;
#else
          grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4;
#endif
        } else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
#if LF_FL_FASTDIV
          const int sg = st.fdQRem.div(rem);
#else
          const int sg = rem / qRem;
#endif
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
      };
#if LF_FL16_SP_DYN
      if (dynOn) {
        const int nQuads = st.unsplitQ + st.S * (st.qtp - 3);
        const int totalSplit = nQuads + 4 * st.S;
        if (dynItem >= totalSplit) { return false; }
        if (dynItem < nQuads) {
          splitDiv(dynItem);
          isTrip = false;
        } else {
          const int tIdx = dynItem - nQuads;
          grp = (st.groups - st.S) + (tIdx >> 2);
          qTile0 = 4 * (st.qtp - 3) + 3 * (tIdx & 3);
          isTrip = true;
        }
      } else
#endif
      if (k < st.qHeavy) {
        splitDiv(k * G + c);
        isTrip = false;
      } else if (c < st.X) {
        if (k > st.K) return false;
        const int tIdx = (k - st.qHeavy) * st.X + c;
        grp = (st.groups - st.S) + (tIdx >> 2);
        qTile0 = 4 * (st.qtp - 3) + 3 * (tIdx & 3);
        isTrip = true;
      } else {
        if (k >= st.K) return false;
        splitDiv(st.qHeavy * G + (k - st.qHeavy) * (G - st.X) + (c - st.X));
        isTrip = false;
      }
      if (p.rowHeads) {
#if LF_FL_FASTDIV
        if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
        else { const int rg = st.fdH.div(grp); h = grp - rg * heads; row0 = rg * 4; }
#else
        const int rg = grp / heads; h = grp - rg * heads; row0 = rg * 4;
#endif
      } else {
#if LF_FL_FASTDIV
        if (heads == 4) {
          const int hi = (grp >= 2 * rg4), r = grp - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = st.fdRg4.div(grp); const int rg = grp - h * rg4; row0 = rg * 4;
        }
#else
        h = grp / rg4; const int rg = grp - h * rg4; row0 = rg * 4;
#endif
      }
      if constexpr (rotateQuads) {
        // The last S groups each trade three quads for four triples.
        if (st.qtp == 4 && (G & 3) == 0 && grp < st.groups - st.S)
          qTile0 = (int)(((unsigned)qTile0 - (unsigned)row0) & 15u);
      }
      q0 = qTile0 * BQ;
      return true;
      }
      }
      if constexpr (SP_MODE != 1) {
      isPair = false;
#if LF_FL_FASTDIV
      const int b = (st.rotMode == 0) ? (int)blockIdx.x : st.fdG.rem((int)blockIdx.x + k * st.rotMode, G);
#else
      const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
#endif
#if LF_FL16_SP_DYN
      const int item = dynOn ? dynItem : (b + k * G);
#else
      const int item = b + k * G;
#endif
      if (item >= p.items) return false;
      int qi;
#if LF_FL_FASTDIV
      const int g = st.fdQ.div(item);
      qi = item - g * qtp;
      if (p.rowHeads) {
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else if (heads == 4) {
          row0 = (g >> 2) * 4; h = g & 3;
        } else {
          const int rg = st.fdH.div(g); h = g - rg * heads; row0 = rg * 4;
        }
      } else {
        if (heads == 4) {
          const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = st.fdRg4.div(g); const int rg = g - h * rg4; row0 = rg * 4;
        }
      }
#else
      if (p.rowHeads) {
        const int g = item / qtp;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else {
          const int rg = g / heads; h = g - rg * heads; row0 = rg * 4;
        }
      } else {
        const int hq = rg4 * qtp;
        h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
        qi = rem - rg * qtp; row0 = rg * 4;
      }
#endif
      h = rotateHead(h, row0 >> 2);
      if constexpr (rotateQuads) {
        if (qt1 == 16 && (G & 3) == 0)
          qi = (int)(((unsigned)qi - (unsigned)(row0 >> 2)) & 3u);
      }
      isTrip = (qi >= nQuad);
      q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
      return true;
      }
      return false;
    }
  };
  auto getItemMask = [&](int q0, int row0, int h, bool isTrip, bool isPair) -> uint64_t {
    if constexpr (!SPARSE) { return ~0ull; }
    const uint32_t* buf = p.spBuf;
    const int qt0 = q0 >> 6;
    const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
#if LF_FL_SP_SEER != 0 && (LF_FL16_SP_SEER != 0 || LF_FL16_SEER_WIDE != 0) && (LF_FL_SEER_JOINT || LF_FL_SEER_WIDE_JOINT)
    if constexpr (!GATED && LF_FL16_SP_SEER != 0 && LF_FL_SEER_JOINT) {
      if (buf && heads == 4 && tiles <= 64 && p.rows == n && (unsigned)row0 < (unsigned)p.rows &&
          (unsigned)h < 4u && (unsigned)qt0 < (unsigned)tiles && buf[0] == JointGroups::TAG &&
          buf[2] == (uint32_t)tiles && buf[3] == 4u) {
        const int idx = JointGroups::index(tiles, qt0, isTrip, (PAIR8 != 0) && isPair);
        const uint64_t* masks = reinterpret_cast<const uint64_t*>(buf + 16);
        uint64_t jm = ((unsigned)idx < 64u)
            ? masks[((((size_t)(row0 >> 2)) * 4u + (size_t)h) << 6) + (size_t)idx]
            : fullM;
        jm &= fullM;
        if (__popcll(jm) < 3) { jm = (jm | 7ull) & fullM; }
        return jm;
      }
    }
    if constexpr (GATED && LF_FL16_SEER_WIDE != 0 && LF_FL_SEER_WIDE_JOINT) {
      if (buf && heads <= 16 && tiles <= 64 && (unsigned)row0 < (unsigned)p.rows &&
          (unsigned)h < (unsigned)heads && (unsigned)qt0 < (unsigned)tiles && buf[0] == JointGroups::TAG &&
          buf[2] == (uint32_t)tiles && buf[3] == (uint32_t)heads && buf[5] == (uint32_t)p.rows) {
        const int idx = JointGroups::index(tiles, qt0, isTrip, (PAIR8 != 0) && isPair);
        const uint64_t* masks = reinterpret_cast<const uint64_t*>(buf + 16);
        uint64_t jm = ((unsigned)idx < 64u)
            ? masks[((((size_t)(row0 >> 2)) * (size_t)heads + (size_t)h) << 6) + (size_t)idx]
            : fullM;
        jm &= fullM;
        if (__popcll(jm) < 3) { jm = (jm | 7ull) & fullM; }
        return jm;
      }
    }
#endif
#if LF_FL16_SEER_WIDE && LF_FL16_SEER_GROUPS
    if constexpr (GATED) {
      using Groups = Wide16Groups;
      if (!buf || heads > 16 || tiles > 64 || (unsigned)row0 >= (unsigned)p.rows ||
          (unsigned)h >= (unsigned)heads || (unsigned)qt0 >= (unsigned)tiles ||
          buf[0] != Groups::TAG || buf[2] != (uint32_t)tiles || buf[3] != (uint32_t)heads ||
          buf[5] != (uint32_t)p.rows) return fullM;
      const int i = Groups::index(tiles, qt0, isTrip, isPair);
      const uint64_t* masks = reinterpret_cast<const uint64_t*>(buf + 16);
      const uint64_t* item = masks + (((row0 >> 2) * heads + h) << 6) + i;
      uint64_t m = *item;
      if constexpr (PAIR8 != 0) {
        if (isPair && row0 + 4 < p.rows) m |= item[heads * 64];
      }
      return m;
    }
#endif
#if LF_FL16_SEER_WIDE != 0
    if (!buf || heads > 16 || tiles > 64 || (unsigned)row0 >= (unsigned)p.rows ||
        (unsigned)h >= (unsigned)heads || (unsigned)qt0 >= (unsigned)tiles || buf[0] != 3u ||
        buf[2] != (uint32_t)tiles || buf[3] != (uint32_t)heads ||
        (buf[5] == 0u ? (p.rows != n) : (buf[5] != (uint32_t)p.rows))) return fullM;
    const uint32_t hStride = (uint32_t)heads;
    const int rBaseOff = (int)buf[4];
#else
    // This kernel only takes the four-head, 64-bit selector layout.
    if (!buf || heads != 4 || tiles > 64 || p.rows != n || (unsigned)row0 >= (unsigned)p.rows ||
        (unsigned)h >= 4u || (unsigned)qt0 >= (unsigned)tiles || buf[0] != 3u ||
        buf[2] != (uint32_t)tiles || buf[3] != 4u) return fullM;
    constexpr uint32_t hStride = 4u;
    constexpr int rBaseOff = 0;
#endif
    const uint32_t spDiag = buf[1];
    const int nq = (PAIR8 && isPair) ? 2 : (isTrip ? 3 : 4);
    uint64_t m = 0ull;
    const uint32_t g = (uint32_t)(row0 >> 2);
    const uint64_t* m64 = reinterpret_cast<const uint64_t*>(buf + 16);
    const uint64_t* base = m64 + (((g * hStride + (uint32_t)h) << 6) + (uint32_t)qt0);
    #pragma unroll 1
    for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= base[i];
    if constexpr (PAIR8 != 0) {
      if (isPair && row0 + 4 < p.rows) {
        #pragma unroll 1
        for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= base[hStride * 64u + i];
      }
    }
    if (spDiag & 2u) {
      const int rt = (rBaseOff + row0) >> 6;
      if (rt < tiles) m |= (1ull << rt);
      if (spDiag & 8u) { if (rt > 0) m |= (1ull << (rt - 1)); if (rt + 1 < tiles) m |= (1ull << (rt + 1)); }
#if LF_FL16_SEER_WIDE
      if constexpr (GATED) {
        // A chunk need not start on a tile boundary. At most two tiles
        // cover the four rows (eight for a paired item), including tails.
        const int lastRow = min(p.rows, row0 + ((PAIR8 && isPair) ? 8 : 4)) - 1;
        const int rtLast = (rBaseOff + lastRow) >> 6;
        if (rtLast < tiles) m |= (1ull << rtLast);
        if ((spDiag & 8u) && rtLast + 1 < tiles) m |= (1ull << (rtLast + 1));
      }
#endif
      if constexpr (PAIR8 != 0) {
        if (isPair) {
          const int rt2 = (rBaseOff + row0 + 4) >> 6;
          if (rt2 < tiles) m |= (1ull << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= (1ull << (rt2 - 1)); if (rt2 + 1 < tiles) m |= (1ull << (rt2 + 1)); }
        }
      }
    }
    m &= fullM;
    if (__popcll(m) < 3) m = (m | 7ull) & fullM;
    return m;
  };
#if LF_FL_SP_128TILE != 0
  auto getItemMask128 = [&](int q0, int row0, int h, bool isTrip, bool isPair) -> sp128::Mask128 {
    if constexpr (!SPARSE) { return sp128::Mask128{~0ull, ~0ull}; }
    const uint32_t* buf = p.spBuf;
    const int qt0 = q0 >> 6;
    if (tiles >= sp128::MIN_TILES && tiles <= sp128::MAX_TILES) {
      const int nq = (PAIR8 && isPair) ? 2 : (isTrip ? 3 : 4);
      return sp128::readConsumerMask(buf, n, p.rows, heads, tiles, qt0, qt1, nq, row0, h, PAIR8 && isPair);
    }
    return sp128::Mask128{getItemMask(q0, row0, h, isTrip, isPair), 0ull};
  };
#endif
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pTid = tid & 127;
    const bool hintB = p.bHint != 0 || (SPARSE && GATED && LF_FL16_SEER_BHINT);
    uint64_t polB = 0;
    if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
    auto tma3B = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
      tma3H(hintB, polB, dst, m, bar, c0, c1, c2);
    };
    if (use3w) {
      if (pTid == 0) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)(2 * BIAS_B) : (isTrip ? (uint32_t)(3 * BIAS_B) : (uint32_t)(4 * BIAS_B));
          auto issueB = [&](int t) {
            const int s = (int)(u & 1u);
            if (u >= NST) {
              barWait(empty + s, ((u >> 1) - 1u) & 1u);
              if constexpr (LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            const uint32_t stgAddr = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3B(d, &p.mb, full + s, qc, t * BK, h); else tma3B(d, &p.mb, full + s, t * BK, qc, h); };
            tmaB(stgAddr,              q0);
            tmaB(stgAddr + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(stgAddr + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(stgAddr + 3 * BIAS_B, q0 + 3 * BQ);
            }
            ++u;
          };
          if constexpr (SPARSE) {
#if LF_FL_SP_128TILE != 0
            sp128::Mask128 spRem = getItemMask128(q0, row0, h, isTrip, isPair);
            if ((p.n & 63) != 0) { sp128::setTileBit(spRem, tiles - 1); }
#pragma unroll 1
            while (spRem.lo) { const int t = __ffsll((long long)spRem.lo) - 1; spRem.lo &= spRem.lo - 1ull; issueB(t); }
#pragma unroll 1
            while (spRem.hi) { const int t = 64 + (__ffsll((long long)spRem.hi) - 1); spRem.hi &= spRem.hi - 1ull; issueB(t); }
#else
            uint64_t spRem = getItemMask(q0, row0, h, isTrip, isPair);
            if ((p.n & 63) != 0) { spRem |= (1ull << (tiles - 1)); }
#pragma unroll 1
            while (spRem) { const int t = __ffsll((long long)spRem) - 1; spRem &= spRem - 1ull; issueB(t); }
#endif
          } else {
#pragma unroll 1
            for (int t = 0; t < tiles; ++t) { issueB(t); }
          }
        }
      } else if (pTid == 32) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        constexpr uint32_t kv1Bytes = (uint32_t)(4 * KV_ROW);
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t kvBytes = isPair ? (2u * kv1Bytes) : kv1Bytes;
          auto issueK = [&](int t) {
            const int s = (int)(u & 1u);
            if (u >= NST) {
              barWait(empty + s, ((u >> 1) - 1u) & 1u);
              if constexpr (LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            const uint32_t stgAddr = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, kvBytes);
            auto tmaKv = [&](uint32_t dst, int rBase) {
              if constexpr (DQK == 16) {
                tma3(dst, &p.mk8, full + s, h * DQK, t * BK, rBase);
                tma3(dst + V_OFF_B, &p.mg, full + s, h * D, t * BK, rBase);
              } else if (p.pv8tPack) {
#if LF_WIDE_KV16_PACK
                if constexpr (GATED && QWG && !SPARSE) {
                  tma3(dst, &p.mk8, full + s, 0, (t * heads + h) * 256, rBase >> 2);
                } else {
                  tma3(dst, &p.mk8, full + s, 0, (t * 4 + h) * 256, rBase >> 2);
                }
#else
                tma3(dst, &p.mk8, full + s, 0, (t * 4 + h) * 256, rBase >> 2);
#endif
              } else {
                asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                             :: "r"(dst), "l"(&p.mk8), "r"(su(full + s)),
                                "r"(h * D), "r"(t * BK), "r"(1), "r"(rBase) : "memory");
              }
            };
            tmaKv(stgAddr + KV0_OFF, row0);
            if constexpr (PAIR8) { if (isPair) tmaKv(stgAddr + KV1_OFF, row0 + 4); }
            ++u;
          };
          if constexpr (SPARSE) {
#if LF_FL_SP_128TILE != 0
            sp128::Mask128 spRem = getItemMask128(q0, row0, h, isTrip, isPair);
            if ((p.n & 63) != 0) { sp128::setTileBit(spRem, tiles - 1); }
#pragma unroll 1
            while (spRem.lo) { const int t = __ffsll((long long)spRem.lo) - 1; spRem.lo &= spRem.lo - 1ull; issueK(t); }
#pragma unroll 1
            while (spRem.hi) { const int t = 64 + (__ffsll((long long)spRem.hi) - 1); spRem.hi &= spRem.hi - 1ull; issueK(t); }
#else
            uint64_t spRem = getItemMask(q0, row0, h, isTrip, isPair);
            if ((p.n & 63) != 0) { spRem |= (1ull << (tiles - 1)); }
#pragma unroll 1
            while (spRem) { const int t = __ffsll((long long)spRem) - 1; spRem &= spRem - 1ull; issueK(t); }
#endif
          } else {
#pragma unroll 1
            for (int t = 0; t < tiles; ++t) { issueK(t); }
          }
        }
      } else if (pTid == 64) {
        int q0, row0, h; bool isTrip, isPair;
        const bool qb = (LF_Q16_BYTES != 0) && APPROX && p.qBytes;
        const uint32_t qB = qb ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
        const uint32_t qDst = su(smem) + O_Q + (qb ? (uint32_t)(Q_TILE / 2) : 0u);
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          // (the mask read from memory before the wait for the free query slot, its count stored after it: WARP)
#if LF_FL_SP_128TILE != 0
          sp128::Mask128 spRem{};
          if constexpr (SPARSE && LF_FL16_SEER_EARLY != 0) {
            spRem = getItemMask128(q0, row0, h, isTrip, isPair);
            if ((p.n & 63) != 0) { sp128::setTileBit(spRem, tiles - 1); }
          }
          if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
          if constexpr (SPARSE) {
            if constexpr (LF_FL16_SEER_EARLY == 0) {
              spRem = getItemMask128(q0, row0, h, isTrip, isPair);
              if ((p.n & 63) != 0) { sp128::setTileBit(spRem, tiles - 1); }
            }
            *reinterpret_cast<volatile uint32_t*>(spMeta) = (uint32_t)(__popcll(spRem.lo) + __popcll(spRem.hi));
            __threadfence_block();
          }
#else
          uint64_t spRem = 0ull;
          if constexpr (SPARSE && LF_FL16_SEER_EARLY != 0) {
            spRem = getItemMask(q0, row0, h, isTrip, isPair);
            if ((p.n & 63) != 0) { spRem |= (1ull << (tiles - 1)); }
          }
          if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
          if constexpr (SPARSE) {
            if constexpr (LF_FL16_SEER_EARLY == 0) {
              spRem = getItemMask(q0, row0, h, isTrip, isPair);
              if ((p.n & 63) != 0) { spRem |= (1ull << (tiles - 1)); }
            }
            *reinterpret_cast<volatile uint32_t*>(spMeta) = (uint32_t)__popcll(spRem);
            __threadfence_block();
          }
#endif
          const int qC0 = p.qHp ? 0 : (h * DQK), qR0 = row0 + h * p.qHp;
          barExpect(qFull, isTrip ? (3u * qB) : (4u * qB));
          tma3(qDst,              &p.mq8, qFull, qC0, q0,          qR0);
          tma3(qDst + Q_TILE,     &p.mq8, qFull, qC0, q0 + BQ,     qR0);
          if constexpr (PAIR8) {
            if (isPair) {
              tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0,      qR0 + 4);
              tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
            } else {
              tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
              if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
            }
          } else {
            tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
          }
        }
      }
    } else if (pTid == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      const bool qb = (LF_Q16_BYTES != 0) && APPROX && p.qBytes;
      const uint32_t qB = qb ? (uint32_t)(Q_TILE / 2) : (uint32_t)Q_TILE;
      const uint32_t qDst = su(smem) + O_Q + (qb ? (uint32_t)(Q_TILE / 2) : 0u);
#if LF_FL16_SP_DYN
      auto prodNext = [&](int k) -> bool {
        if constexpr (DYN_T) {
          if (dynOn) {
            dynItem = (int)atomicAdd(dynTicket, 1u);
            if (itemAt(k, q0, row0, h, isTrip, isPair)) { return true; }
            if (k > 0) { barWait(qEmpty, (uint32_t)((k - 1) & 1)); }
            *reinterpret_cast<volatile uint32_t*>(spMeta + 1) = 0x7fffffffu;
            __threadfence_block();
            barExpect(qFull, 0u);
            return false;
          }
        }
        return itemAt(k, q0, row0, h, isTrip, isPair);
      };
      for (int k = 0; prodNext(k); ++k) {
#else
      for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
#endif
        const uint32_t stgBytes = IS_P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 8 * KV_ROW) : (uint32_t)((isTrip ? 3 : 4) * BIAS_B + 4 * KV_ROW))
                                        : (isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG);
        auto issueKV = [&](int t) {
          const int s = (int)(u & 1u);
          if (u >= NST) {
            barWait(empty + s, ((u >> 1) - 1u) & 1u);
            if constexpr (LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          }
          const uint32_t stgAddr = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          auto tmaKv = [&](uint32_t dst, int rBase) {
            if constexpr (DQK == 16) {
              tma3(dst, &p.mk8, full + s, h * DQK, t * BK, rBase);
              tma3(dst + V_OFF_B, &p.mg, full + s, h * D, t * BK, rBase);
            } else if (p.pv8tPack) {
#if LF_WIDE_KV16_PACK
              if constexpr (GATED && QWG && !SPARSE) {
                tma3(dst, &p.mk8, full + s, 0, (t * heads + h) * 256, rBase >> 2);
              } else {
                tma3(dst, &p.mk8, full + s, 0, (t * 4 + h) * 256, rBase >> 2);
              }
#else
              tma3(dst, &p.mk8, full + s, 0, (t * 4 + h) * 256, rBase >> 2);
#endif
            } else {
              asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                           "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                           :: "r"(dst), "l"(&p.mk8), "r"(su(full + s)),
                              "r"(h * D), "r"(t * BK), "r"(1), "r"(rBase) : "memory");
            }
          };
          tmaKv(stgAddr + KV0_OFF, row0);
          if constexpr (PAIR8) { if (isPair) tmaKv(stgAddr + KV1_OFF, row0 + 4); }
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3B(d, &p.mb, full + s, qc, t * BK, h); else tma3B(d, &p.mb, full + s, t * BK, qc, h); };
          tmaB(stgAddr,              q0);
          tmaB(stgAddr + BIAS_B,     q0 + BQ);
          if (!isPair) {
            tmaB(stgAddr + 2 * BIAS_B, q0 + 2 * BQ);
            if (!isTrip) tmaB(stgAddr + 3 * BIAS_B, q0 + 3 * BQ);
          }
          ++u;
        };
        const int tStart = (!SPARSE && k > 0 && st.kvFirst) ? 1 : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        // (as above; at 2 the item's first key tile also goes out before the wait, as in the dense form)
#if LF_FL_SP_128TILE != 0
        sp128::Mask128 spRem{};
        uint32_t spCount = 0;
        if constexpr (SPARSE && LF_FL16_SEER_EARLY != 0) {
          spRem = getItemMask128(q0, row0, h, isTrip, isPair);
          if ((p.n & 63) != 0) { sp128::setTileBit(spRem, tiles - 1); }
          spCount = (uint32_t)(__popcll(spRem.lo) + __popcll(spRem.hi));
          if constexpr (LF_FL16_SEER_EARLY >= 2) {
            if (k > 0 && st.kvFirst) {
              if (spRem.lo) { const int t = __ffsll((long long)spRem.lo) - 1; spRem.lo &= spRem.lo - 1ull; issueKV(t); }
              else if (spRem.hi) { const int t = 64 + (__ffsll((long long)spRem.hi) - 1); spRem.hi &= spRem.hi - 1ull; issueKV(t); }
            }
          }
        }
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        if constexpr (SPARSE) {
          if constexpr (LF_FL16_SEER_EARLY == 0) {
            spRem = getItemMask128(q0, row0, h, isTrip, isPair);
            if ((p.n & 63) != 0) { sp128::setTileBit(spRem, tiles - 1); }
            spCount = (uint32_t)(__popcll(spRem.lo) + __popcll(spRem.hi));
          }
          *reinterpret_cast<volatile uint32_t*>(spMeta) = spCount;
#if LF_FL16_SP_DYN
          if constexpr (DYN_T) {
            if (dynOn) { *reinterpret_cast<volatile uint32_t*>(spMeta + 1) = (uint32_t)dynItem; }
          }
#endif
          __threadfence_block();
        }
#else
        uint64_t spRem = 0ull;
        uint32_t spCount = 0;
        if constexpr (SPARSE && LF_FL16_SEER_EARLY != 0) {
          spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if ((p.n & 63) != 0) { spRem |= (1ull << (tiles - 1)); }
          spCount = (uint32_t)__popcll(spRem);
          if constexpr (LF_FL16_SEER_EARLY >= 2) {
            if (k > 0 && st.kvFirst) { const int t = __ffsll((long long)spRem) - 1; spRem &= spRem - 1ull; issueKV(t); }
          }
        }
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        if constexpr (SPARSE) {
          if constexpr (LF_FL16_SEER_EARLY == 0) {
            spRem = getItemMask(q0, row0, h, isTrip, isPair);
            if ((p.n & 63) != 0) { spRem |= (1ull << (tiles - 1)); }
            spCount = (uint32_t)__popcll(spRem);
          }
          *reinterpret_cast<volatile uint32_t*>(spMeta) = spCount;
#if LF_FL16_SP_DYN
          if constexpr (DYN_T) {
            if (dynOn) { *reinterpret_cast<volatile uint32_t*>(spMeta + 1) = (uint32_t)dynItem; }
          }
#endif
          __threadfence_block();
        }
#endif
        const int qC0 = p.qHp ? 0 : (h * DQK), qR0 = row0 + h * p.qHp;
        barExpect(qFull, isTrip ? (3u * qB) : (4u * qB));
        tma3(qDst,              &p.mq8, qFull, qC0, q0,          qR0);
        tma3(qDst + Q_TILE,     &p.mq8, qFull, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0,      qR0 + 4);
            tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3(qDst + 2 * Q_TILE, &p.mq8, qFull, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq8, qFull, qC0, q0 + 3 * BQ, qR0);
        }
        if constexpr (SPARSE) {
#if LF_FL_SP_128TILE != 0
          if constexpr (LF_FL16_SEER_WORD_CURSOR && !GATED && PAIR8 == 0) {
            const uint32_t words[4] = {
              (uint32_t)spRem.lo, (uint32_t)(spRem.lo >> 32),
              (uint32_t)spRem.hi, (uint32_t)(spRem.hi >> 32)
            };
            const int lastWord = words[3] ? 3 : (words[2] ? 2 : (words[1] ? 1 : 0));
#pragma unroll 1
            for (int word = 0; word <= lastWord; ++word) {
              const int base = word * 32;
              uint32_t rem = words[word];
#pragma unroll 1
              while (rem) {
                const int t = base + __ffs((int)rem) - 1;
                rem &= rem - 1u;
                issueKV(t);
              }
            }
          } else {
#pragma unroll 1
            while (spRem.lo) {
              const int t = __ffsll((long long)spRem.lo) - 1;
              spRem.lo &= spRem.lo - 1ull;
              issueKV(t);
            }
#pragma unroll 1
            while (spRem.hi) {
              const int t = 64 + (__ffsll((long long)spRem.hi) - 1);
              spRem.hi &= spRem.hi - 1ull;
              issueKV(t);
            }
          }
#else
          if constexpr (LF_FL16_SEER_WORD_CURSOR && !GATED && PAIR8 == 0) {
            const uint32_t high = (uint32_t)(spRem >> 32);
            const int lastWord = (high != 0u);
#pragma unroll 1
            for (int word = 0; word <= lastWord; ++word) {
              const int base = word * 32;
              uint32_t rem = word == 0 ? (uint32_t)spRem : high;
#pragma unroll 1
              while (rem) {
                const int t = base + __ffs((int)rem) - 1;
                rem &= rem - 1u;
                issueKV(t);
              }
            }
          } else {
#pragma unroll 1
            while (spRem) {
              const int t = __ffsll((long long)spRem) - 1;
              spRem &= spRem - 1ull;
              issueKV(t);
            }
          }
#endif
        } else {
#pragma unroll 1
          for (int t = tStart; t < tiles; ++t) {
            issueKV(t);
          }
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  constexpr int LAST_W = (LAST > 0) ? LAST : 64;
  constexpr bool MASK64 = (LAST == 0);
  const float qs = p.scale * LOG2E;
  const uint32_t smBase = su(smem);
  uint32_t bBase0, bBase1, bBase2, bBase3;
  if constexpr (BIAS_T) {
    const int trow = ((lane & 16) >> 1) + (lane & 7);
    const int tcol = warp * 2 + ((lane >> 3) & 1);
    bBase0 = smBase + ((uint32_t)trow * 128u + (((uint32_t)tcol ^ ((uint32_t)lane & 7u)) << 4));
    bBase1 = BS3 ? 0u : (bBase0 + 2048u);
    bBase2 = BS3 ? 0u : (bBase0 + 4096u);
    bBase3 = BS3 ? 0u : (bBase0 + 6144u);
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
    bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
    bBase1 = BS3 ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase2 = BS3 ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase3 = BS3 ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
  }
  const uint32_t q0Off = BS3 ? 0u : (O_Q + (uint32_t)wg * Q_ROW_B);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  uint32_t u = 0;
  int q0, row0, h; bool isTrip, isPair;
  constexpr bool USE_4P = (LF_FL16_4X4_4P != 0) && QWG && BS3 && APPROX;
  constexpr int P_SH = !APPROX ? 4 : RF3_TRIM ? 6 : (LF_FL16_P6 == 9) ? 9 : (LF_FL16_P6 == 8) ? 8 : (LF_FL16_P6 == 6 || LF_FL16_P6 == 1) ? 6 : 4;
#if LF_FL16_SP_DYN
  auto consNext = [&](int k) -> bool {
    if constexpr (DYN_T) {
      if (dynOn) {
        barWait(qFull, (uint32_t)(k & 1));
        dynItem = (int)(*reinterpret_cast<volatile uint32_t*>(spMeta + 1));
        if (dynItem == 0x7fffffff) { return false; }
      }
    }
    return itemAt(k, q0, row0, h, isTrip, isPair);
  };
  for (int k = 0; consNext(k); ++k) {
    if constexpr (DYN_T) {
      if (!dynOn) { barWait(qFull, (uint32_t)(k & 1)); }
    } else {
      barWait(qFull, (uint32_t)(k & 1));
    }
#else
  for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
#endif
    const int nAct = SPARSE ? (int)(*reinterpret_cast<volatile uint32_t*>(spMeta)) : tiles;
    if constexpr (USE_4P && PAIR8 != 1) {
      if (__shfl_sync(~0u, isTrip && wg == 3, 0)) {
        __syncwarp(); if (lane == 0) barArrive(qEmpty);
#pragma unroll 1
        for (int t = 0; t < nAct; ++t, ++u) {
          const int s = (int)(u & 1u); const uint32_t ph = (u >> 1) & 1u;
          barWait(full + s, ph);
          __syncwarp(); if (lane == 0) barArrive(empty + s);
        }
        continue;
      }
    }
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
      if constexpr (DQK == 16) {
        const uint32_t tidInWg = (uint32_t)(warp * 32 + lane);
        uint4* ptr = reinterpret_cast<uint4*>(smem + byteOff + tidInWg * 16u);
        uint4 v = *ptr;
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
        }
        *ptr = v;
      } else {
        half* qp = reinterpret_cast<half*>(smem + byteOff);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int r = warp * 16 + g + rr * 8;
          const int col = (tig ^ ((r >> 1) & 3)) * 8;
          uint4 v = *reinterpret_cast<const uint4*>(qp + r * D + tig * 8);
          uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(asH2(u4[j]));
            if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
            u4[j] = asU32(__floats2half2_rn(f.x * qs, f.y * qs));
          }
          *reinterpret_cast<uint4*>(qp + r * D + tig * 8) = v;
        }
      }
    };
    bool decodedQ8 = false;
    if constexpr (LF_Q16_BYTES != 0 && APPROX) {
      if (p.qBytes) {
        decodedQ8 = true;
        auto loadQ8Row4 = [&](uint32_t tileOff, int rowInTile, uint2 (&e)[2]) __attribute__((always_inline)) {
          const uint8_t* src = smem + tileOff + 8192u + (uint32_t)rowInTile * 2048u;
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 16 + g + rr * 8;
            const uint32_t off = (uint32_t)r * 32u + ((((uint32_t)tig >> 1) ^ (((uint32_t)r >> 2) & 1u)) << 4) + (((uint32_t)tig & 1u) << 3);
            e[rr] = *reinterpret_cast<const uint2*>(src + off);
          }
        };
        auto storeQ8Row4 = [&](uint32_t tileOff, int rowInTile, const uint2 (&e)[2]) __attribute__((always_inline)) {
          uint8_t* dst = smem + tileOff + (uint32_t)rowInTile * 4096u;
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int r = warp * 16 + g + rr * 8;
            const uint32_t off = (uint32_t)r * 64u + ((((uint32_t)tig) ^ (((uint32_t)r >> 1) & 3u)) << 4);
            uint32_t h0, h1, h2, h3;
#if LF_Q16_ROW_HI
            if (RF3_TRIM && !GATED && p.qBytes == bytes16::ROW_HI) {
              h0 = __byte_perm(0u, e[rr].x, 0x5040);
              h1 = __byte_perm(0u, e[rr].x, 0x7060);
              h2 = __byte_perm(0u, e[rr].y, 0x5040);
              h3 = __byte_perm(0u, e[rr].y, 0x7060);
            } else
#endif
            {
#if LF_E8_UNPACK_MOV
              asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h1) : "r"(e[rr].x));
              asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h2), "=r"(h3) : "r"(e[rr].y));
#else
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0) : "h"((uint16_t)(e[rr].x & 0xffffu)));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1) : "h"((uint16_t)(e[rr].x >> 16)));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)(e[rr].y & 0xffffu)));
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h3) : "h"((uint16_t)(e[rr].y >> 16)));
#endif
            }
            *reinterpret_cast<uint4*>(dst + off) = make_uint4(h0, h1, h2, h3);
          }
        };
        if constexpr (QWG) {
          if (!USE_4P && PAIR8 != 1 && isTrip) {
            uint2 e0[2], e1[2], e2[2];
            loadQ8Row4(O_Q,               wg, e0);
            loadQ8Row4(O_Q + Q_TILE,      wg, e1);
            loadQ8Row4(O_Q + 2u * Q_TILE, wg, e2);
            asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
            storeQ8Row4(O_Q,               wg, e0);
            storeQ8Row4(O_Q + Q_TILE,      wg, e1);
            storeQ8Row4(O_Q + 2u * Q_TILE, wg, e2);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
          } else {
            const uint32_t qWgOff = O_Q + (uint32_t)wg * Q_TILE;
            uint2 e0[2], e1[2], e2[2], e3[2];
            loadQ8Row4(qWgOff, 0, e0); storeQ8Row4(qWgOff, 0, e0);
            loadQ8Row4(qWgOff, 1, e1); storeQ8Row4(qWgOff, 1, e1);
            loadQ8Row4(qWgOff, 2, e2);
            loadQ8Row4(qWgOff, 3, e3);
            asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
            storeQ8Row4(qWgOff, 2, e2);
            storeQ8Row4(qWgOff, 3, e3);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
          }
        } else {
          uint2 e0[2], e1[2];
          loadQ8Row4(O_Q,               wg, e0);
          loadQ8Row4(O_Q + Q_TILE,      wg, e1);
          asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
          storeQ8Row4(O_Q,               wg, e0);
          storeQ8Row4(O_Q + Q_TILE,      wg, e1);
          loadQ8Row4(O_Q + 2u * Q_TILE, wg, e0);
          if (!isTrip) loadQ8Row4(O_Q + 3u * Q_TILE, wg, e1);
          asm volatile("barrier.cta.sync 5, 512;\n" ::: "memory");
          storeQ8Row4(O_Q + 2u * Q_TILE, wg, e0);
          if (!isTrip) storeQ8Row4(O_Q + 3u * Q_TILE, wg, e1);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
        }
      }
    }
    if (!decodedQ8 && !p.qPre) {
      if constexpr (QWG) {
        if (!USE_4P && PAIR8 != 1 && isTrip) {
          if constexpr (BS3) {
            const int wgU = __shfl_sync(~0u, wg, 0);
            const uint32_t tqA = (wgU < 2) ? 0u : 2u, rA0 = (uint32_t)((wgU & 1) * 2);
            scaleQTile(O_Q + tqA * Q_TILE + rA0 * Q_ROW_B);
            scaleQTile(O_Q + tqA * Q_TILE + (rA0 + 1u) * Q_ROW_B);
            scaleQTile(O_Q + Q_TILE + (uint32_t)wgU * Q_ROW_B);
          } else {
            scaleQTile(q0Off);
            scaleQTile(q0Off + Q_TILE);
            scaleQTile(q0Off + 2u * Q_TILE);
          }
        } else {
          const uint32_t qWgOff = O_Q + (uint32_t)wg * Q_TILE;
          scaleQTile(qWgOff);
          scaleQTile(qWgOff + Q_ROW_B);
          scaleQTile(qWgOff + 2u * Q_ROW_B);
          scaleQTile(qWgOff + 3u * Q_ROW_B);
        }
      } else {
        scaleQTile(q0Off);
        scaleQTile(q0Off + Q_TILE);
        scaleQTile(q0Off + 2u * Q_TILE);
        if (!isTrip) scaleQTile(q0Off + 3u * Q_TILE);
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    if (!USE_4P && PAIR8 != 1 && isTrip) {
      if constexpr (QWG && BS3) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * Q_ROW_B, 0);
        const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * Q_ROW_B, 0);
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)descQ(kBase0);
        constexpr uint32_t KD_RSTEP = KD_RSTEP_C;
        const uint32_t vBase3  = kBase0 + V_OFF_B + 3u * V_RSTEP_B;
        const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
        constexpr uint64_t V_RPOS = V_RPOS_C;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f), peaks2 = __float2half2_rn(-65504.f);
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_16_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + Q_ROW_B, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T, P_SH>(curS, vdTile3 + (uint64_t)(3 - rA0) * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          if constexpr (LF_FL16_4X4_OPT && CW == 64 && !(CLAST)) { \
            softmaxPV16_T1F<FIRST, APPROX, STG, BIAS_T, P_SH FL16_DQK_ARG>(T_IDX, curS, n, tig, bBase0, vdTile3 + (uint64_t)(2 - rA0) * V_RPOS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, biasA, carry, a0, a1, peaks1, thresh1, bFold1, ovfMask, 4u); \
          } else { \
            softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T, P_SH>(curS, vdTile3 + (uint64_t)(2 - rA0) * V_RPOS, biasA, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
            fenceR(carry); a0.fence(); \
            loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T, MASK64>(T_IDX, 1, curS, n, tig, bBase0, carry); \
            issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          } \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T, P_SH>(curS, vdTile3 + (uint64_t)(3 - wgU) * V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            if constexpr (LF_FL16_4X4_OPT && (APPROX || GATED)) { \
              wgWait0(); fenceR(carry); a2.fence(); \
              __syncwarp(); if (lane == 0) barArrive(empty + curS); \
              barWait(full + nxtS, nxtPh); \
              loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, MASK64>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            } else { \
              barWait(full + nxtS, nxtPh); \
              loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, MASK64>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
              wgWait0(); fenceR(carry); a2.fence(); \
              if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
              __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            } \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            if constexpr (LF_FL16_4X4_OPT) ovfMask |= (carry[CW / 4 - 1] & 0x80008000u); \
            if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_16_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < nAct - 2; ++t, ++u) {
          STEP3_16_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_16_BS(tiles - 2, false, 64, false, true, LAST_W, true); ++u;
        STEP3_16_BS(tiles - 1, false, LAST_W, true, false, LAST_W, true); ++u;
#undef STEP3_16_BS
        const GPre4x4 gpre0_0 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre0_1 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre0_2 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig);
        writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre0_0);
        writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre0_1);
        writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, (LF_FL16_4X4_OPT != 0), HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre0_2);
      } else {
      const uint32_t q0Addr = __shfl_sync(~0u, smBase + q0Off, 0);
      const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE;
      const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + wg * K_RSTEP_B), 0);
      const uint32_t v0Stage = (DQK == 16) ? __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + V_OFF_B + wg * V_RSTEP_B), 0) : (k0Stage + 4096u);
      const uint32_t kd0Lo = (uint32_t)descQ(k0Stage);
      const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
      const uint64_t qd0_0 = descQ(q0Addr), qd0_1 = qd0_0 + 2ull;
      const uint64_t qd1_0 = descQ(q1Addr), qd1_1 = qd1_0 + 2ull;
      const uint64_t qd2_0 = descQ(q2Addr), qd2_1 = qd2_0 + 2ull;
      PVAcc4x4 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
      loadQK16_4x4<64, false, STG, false, BIAS_T FL16_DQK_ARG>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry);
      wgWait0(); fenceR(carry);
#define STEP3_16(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 1, STG, BIAS_T, P_SH>(curS, startBaseS, startStepS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next, bBase0, bBase1, bBase2, bBase3); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T FL16_DQK_ARG, MASK64>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1_0, qd1_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 2, STG, BIAS_T, P_SH>(curS, startBaseS, startStepS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry, bBase0, bBase1, bBase2, bBase3); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T FL16_DQK_ARG, MASK64>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2_0, qd2_1, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 0, STG, BIAS_T, P_SH>(curS, startBaseS, startStepS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next); \
        if constexpr (HASNXT) { \
          int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
          loadQK16_4x4<NW, NLAST, STG, false, BIAS_T FL16_DQK_ARG, MASK64>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, next); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(next); \
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; } \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP3_16(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP3_16(t, false, 64, false, true, 64, false);
      }
      STEP3_16(tiles - 2, false, 64, false, true, LAST_W, true); ++u;
      STEP3_16(tiles - 1, false, LAST_W, true, false, LAST_W, true); ++u;
#undef STEP3_16
      const GPre4x4 gpre1_0 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, row0, wg, h, q0, warp, g, tig);
      const GPre4x4 gpre1_1 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, row0, wg, h, q0 + BQ, warp, g, tig);
      const GPre4x4 gpre1_2 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre1_0);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre1_1);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre1_2);
      }
    } else if constexpr (QWG) {
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int bSlot = (PAIR8 && isPair) ? (wgU & 1) : wgU;
      const uint32_t kvOff = (PAIR8 && isPair && wgU >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF;
      const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wgU * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)descQ(kBase0);
      constexpr uint32_t KD_RSTEP = KD_RSTEP_C;
      const uint32_t vBase3 = kBase0 + V_OFF_B + 3u * V_RSTEP_B;
      const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
      constexpr uint64_t V_RPOS = V_RPOS_C;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), peaks3 = __float2half2_rn(-65504.f);
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias[16], carry[16];
      int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
      barWait(full + curS, curPh);
      constexpr bool USE_PAIR_OV = !USE_4P && (LF_FL16_4X4_OPT ? true : ((PAIR8 == 1) && (LAST == 64)));
      constexpr bool USE_PAIR_G2 = !USE_4P && ((PAIR8 == 0 && (LAST == 48 || LAST == 32)) || (PAIR8 == 2));
      uint32_t hold[USE_4P ? 12 : 1];
      if constexpr (USE_4P) {
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, carry);
#pragma unroll
        for (int i = 0; i < 12; ++i) hold[i] = carry[i];
      } else if constexpr (USE_PAIR_OV || USE_PAIR_G2) {
        if constexpr (BS3) loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, carry);
        else               loadBiasMask4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bBase1, bBase2, bBase3, carry);
      } else {
        if constexpr (BS3) loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bias);
        else               loadBiasMask4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bBase1, bBase2, bBase3, bias);
        copyBias4x4<64>(bias, carry);
        issueQK16_4x4<64, STG FL16_DQK_ARG>(curS, kdBase0, qWgAddr, carry);
        wgWait0(); fenceR(carry);
      }
      auto biasTo4P = [&](int tIdx, int sIdx, uint32_t (&S)[16], auto lastTag) __attribute__((always_inline)) {
        constexpr bool LAST_ = decltype(lastTag)::value;
        uint32_t r4[4];
        const uint32_t b0 = bBase0 + (uint32_t)sIdx * STG + (uint32_t)bSlot * BIAS_B;
        if constexpr (BIAS_T) { ldsm4x_t(r4, b0 + 6144u); }
        else { uint32_t a; asm volatile("xor.b32 %0, %1, 96;" : "=r"(a) : "r"(b0)); ldsm4x(r4, a); }
#pragma unroll
        for (int i = 0; i < 12; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S[i]) : "r"(hold[i]));
        S[12] = r4[0]; S[13] = r4[1]; S[14] = r4[2]; S[15] = r4[3];
        if constexpr (LAST_) {
          const int baseJ = tIdx * BK + 2 * tig;
#pragma unroll
          for (int nb = 6; nb < 8; ++nb) {
            const int j = baseJ + nb * 8;
            if constexpr (LF_FL16_4P_RELOAD_SELECT != 0) {
              selectTail8(S[2 * nb], S[2 * nb + 1], j, n);
            } else if (j + 1 >= n) {
              if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
              else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
            }
          }
        }
      };
#define STEP4_16_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
        if constexpr (USE_4P) { \
          _Pragma("unroll") \
          for (int i = 12; i < 16; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(bias[i]) : "r"(carry[i])); \
          issueQK16_4x4<64, STG FL16_DQK_ARG>(curS, kdBase0, qWgAddr, carry); \
          _Pragma("unroll") \
          for (int i = 0; i < 12; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(bias[i]) : "r"(hold[i])); \
          issueQK16_4x4<64, STG FL16_DQK_ARG>(curS, kdBase0 + KD_RSTEP, qWgAddr + Q_ROW_B, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<64, FIRST, APPROX, 1, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + 3ull * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          softmaxPV_4x4_vd<64, FIRST, APPROX, 1, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + 2ull * V_RPOS, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          biasTo4P(T_IDX, curS, carry, std::integral_constant<bool, CLAST>{}); \
          issueQK16_4x4<64, STG FL16_DQK_ARG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 2u * Q_ROW_B, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); a1.fence(); \
          biasTo4P(T_IDX, curS, bias, std::integral_constant<bool, CLAST>{}); \
          issueQK16_4x4<64, STG FL16_DQK_ARG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 3u * Q_ROW_B, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<64, FIRST, APPROX, 1, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<64, FIRST, APPROX, 1, 0, STG, BIAS_T, P_SH>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            if constexpr ((NLAST) && (NW) < 64) { \
              _Pragma("unroll") \
              for (int ix = (NW) / 4; ix < 16; ++ix) carry[ix] = 0xfc00fc00u; \
            } \
            wgWait0(); fenceR(bias); a3.fence(); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            _Pragma("unroll") \
            for (int i = 0; i < 12; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(hold[i]) : "r"(carry[i])); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(bias); a3.fence(); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } else if constexpr (USE_PAIR_OV) { \
          copyBias4x4<CW>(carry, bias); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0,            qWgAddr,          carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + KD_RSTEP, qWgAddr + Q_ROW_B,  bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T, P_SH>(curS, vdTile3 + 3ull * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T, P_SH>(curS, vdTile3 + 2ull * V_RPOS, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          if constexpr (BS3) loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T, MASK64>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          else               loadBiasMask4x4<CW, CLAST, STG, BIAS_T, false, MASK64>(T_IDX, bSlot, curS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
          wgWait0(); fenceR(bias); a1.fence(); \
          copyBias4x4<CW>(carry, bias); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 2u * Q_ROW_B,  carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 3u * Q_ROW_B, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T, P_SH>(curS, vdTile3 + V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, (LF_FL16_4X4_OPT ? 2 : 1), 0, STG, BIAS_T, P_SH>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            if constexpr (LF_FL16_4X4_OPT && (APPROX || GATED)) { \
              wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
              __syncwarp(); if (lane == 0) barArrive(empty + curS); \
              barWait(full + nxtS, nxtPh); \
              if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
              else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T, false, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
            } else { \
              asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
              fenceR(carry); a2.fence(); \
              barWait(full + nxtS, nxtPh); \
              if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
              else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T, false, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
              wgWait0(); fenceR(bias); a3.fence(); \
              if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
              __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            } \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
            if constexpr (LF_FL16_4X4_OPT) ovfMask |= ((bias[CW / 4 - 1] | carry[CW / 4 - 1]) & 0x80008000u); \
            if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } else if constexpr (USE_PAIR_G2) { \
          copyBias4x4<CW>(carry, bias); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0,            qWgAddr,          carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + KD_RSTEP, qWgAddr + Q_ROW_B,  bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + 3ull * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + 2ull * V_RPOS, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          wgWait0(); fenceR(carry); a0.fence(); fenceR(bias); a1.fence(); \
          if constexpr (BS3) loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T, MASK64>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          else               loadBiasMask4x4<CW, CLAST, STG, BIAS_T, false, MASK64>(T_IDX, bSlot, curS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
          copyBias4x4<CW>(carry, bias); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 2u * Q_ROW_B,  carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 3u * Q_ROW_B, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(bias); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, 2, 0, STG, BIAS_T, P_SH>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          readsDone(); if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            barWait(full + nxtS, nxtPh); \
            if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T, false, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, carry); \
            curS = nxtS; curPh = nxtPh; \
          } \
        } else { \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, false, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + 3ull * V_RPOS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
          wgWait0(); fenceR(carry); a0.fence(); \
          copyBias4x4<CW>(bias, carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + KD_RSTEP, qWgAddr + Q_ROW_B, carry); \
          wgWait0(); fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, false, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + 2ull * V_RPOS, carry, a1, peaks1, thresh1, bFold1, ovfMask, 4u, bias); \
          wgWait0(); fenceR(carry); a1.fence(); \
          copyBias4x4<CW>(bias, carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 2u * Q_ROW_B, carry); \
          wgWait0(); fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, false, 0, STG, BIAS_T, P_SH>(curS, vdTile3 + V_RPOS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
          wgWait0(); fenceR(carry); a2.fence(); \
          copyBias4x4<CW>(bias, carry); \
          issueQK16_4x4<CW, STG FL16_DQK_ARG>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 3u * Q_ROW_B, carry); \
          wgWait0(); fenceR(carry); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
          softmaxPV_4x4_vd<CW, FIRST, APPROX, false, 0, STG, BIAS_T, P_SH>(curS, vdTile3, carry, a3, peaks3, thresh3, bFold3, ovfMask, 64u, bias); \
          if constexpr (HASNXT) { \
            int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
            if constexpr (NLAST) { \
              wgWait0(); fenceR(carry); a3.fence(); \
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
              barWait(full + nxtS, nxtPh); \
              if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bias); \
              else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T, false, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, bias); \
            } else { \
              barWait(full + nxtS, nxtPh); \
              if constexpr (BS3) loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bias); \
              else               loadBiasMask4x4<NW, NLAST, STG, BIAS_T, false, MASK64>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bBase2, bBase3, bias); \
              wgWait0(); fenceR(carry); a3.fence(); \
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            } \
            copyBias4x4<NW>(bias, carry); \
            issueQK16_4x4<NW, STG FL16_DQK_ARG>(nxtS, kdBase0, qWgAddr, carry); \
            wgWait0(); fenceR(carry); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a3.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } \
      } while (0)
      STEP4_16_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < nAct - 2; ++t, ++u) {
        STEP4_16_QWG(t, false, 64, false, true, 64, false);
      }
      STEP4_16_QWG(tiles - 2, false, 64, false, true, LAST_W, true); ++u;
      constexpr int CW_LAST = USE_4P ? 64 : LAST_W;
      STEP4_16_QWG(tiles - 1, false, CW_LAST, true, false, LAST_W, true); ++u;
#undef STEP4_16_QWG
      const int outRow0 = row0 + ((PAIR8 && isPair && wgU >= 2) ? 4 : 0);
      const int qOff = q0 + bSlot * BQ;
      const GPre4x4 gpre2_0 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, outRow0, 0, h, qOff, warp, g, tig);
      const GPre4x4 gpre2_1 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, outRow0, 1, h, qOff, warp, g, tig);
      const GPre4x4 gpre2_2 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, outRow0, 2, h, qOff, warp, g, tig);
      const GPre4x4 gpre2_3 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, outRow0, 3, h, qOff, warp, g, tig);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, outRow0, 0, h, qOff, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre2_0);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, outRow0, 1, h, qOff, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre2_1);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, outRow0, 2, h, qOff, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre2_2);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, (LF_FL16_4X4_OPT != 0), HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, outRow0, 3, h, qOff, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre2_3);
    } else {
      const uint32_t q0Addr = __shfl_sync(~0u, smBase + q0Off, 0);
      const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
      const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + wg * K_RSTEP_B), 0);
      const uint32_t v0Stage = (DQK == 16) ? __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + V_OFF_B + wg * V_RSTEP_B), 0) : (k0Stage + 4096u);
      const uint32_t kd0Lo = (uint32_t)descQ(k0Stage);
      const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
      const uint32_t k1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + wg * K_RSTEP_B), 0);
      const uint32_t v1Stage = (DQK == 16) ? __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + V_OFF_B + wg * V_RSTEP_B), 0) : (k1Stage + 4096u);
      const uint32_t kdLoB = (PAIR8 && isPair) ? (uint32_t)descQ(k1Stage) : kd0Lo;
      const uint32_t startBaseSB = (PAIR8 && isPair) ? __shfl_sync(~0u, (v1Stage >> 4) + ((su(smem + O_ONES) - v1Stage) << 12), 0) : startBaseS;
      const int tq2 = (PAIR8 && isPair) ? 0 : 2;
      const int tq3 = (PAIR8 && isPair) ? 1 : 3;
      const uint64_t qd0_0 = descQ(q0Addr), qd0_1 = qd0_0 + 2ull;
      const uint64_t qd1_0 = descQ(q1Addr), qd1_1 = qd1_0 + 2ull;
      const uint64_t qd2_0 = descQ(q2Addr), qd2_1 = qd2_0 + 2ull;
      const uint64_t qd3_0 = descQ(q3Addr), qd3_1 = qd3_0 + 2ull;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u & 1u); uint32_t curPh = (u >> 1) & 1u;
      loadQK16_4x4<64, false, STG, false, BIAS_T FL16_DQK_ARG>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry);
      wgWait0(); fenceR(carry);
#define STEP4_16(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 1, STG, BIAS_T, P_SH>(curS, startBaseS, startStepS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next, bBase0, bBase1, bBase2, bBase3, 1); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T FL16_DQK_ARG, MASK64>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1_0, qd1_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 2, STG, BIAS_T, P_SH>(curS, startBaseS, startStepS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry, bBase0, bBase1, bBase2, bBase3, tq2); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T FL16_DQK_ARG, MASK64>(tq2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd2_0, qd2_1, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 3, STG, BIAS_T, P_SH>(curS, startBaseSB, startStepS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next, bBase0, bBase1, bBase2, bBase3, tq3); \
        loadQK16_4x4<CW, CLAST, STG, true, BIAS_T FL16_DQK_ARG, MASK64>(tq3, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd3_0, qd3_1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty); } \
        softmaxPV_4x4<CW, FIRST, APPROX, true, 0, STG, BIAS_T, P_SH>(curS, startBaseSB, startStepS, next, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
        if constexpr (HASNXT) { \
          int nxtS = curS ^ 1; uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0); \
          loadQK16_4x4<NW, NLAST, STG, false, BIAS_T FL16_DQK_ARG, MASK64>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0_0, qd0_1, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          if constexpr (!LF_FL16_4X4_OPT) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_16(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_16(t, false, 64, false, true, 64, false);
      }
      STEP4_16(tiles - 2, false, 64, false, true, LAST_W, true); ++u;
      STEP4_16(tiles - 1, false, LAST_W, true, false, LAST_W, true); ++u;
#undef STEP4_16
      const int rowB = (PAIR8 && isPair) ? (row0 + 4) : row0;
      const int q2Out = (PAIR8 && isPair) ? q0 : (q0 + 2 * BQ);
      const int q3Out = (PAIR8 && isPair) ? (q0 + BQ) : (q0 + 3 * BQ);
      const GPre4x4 gpre3_0 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, row0, wg, h, q0, warp, g, tig);
      const GPre4x4 gpre3_1 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, row0, wg, h, q0 + BQ, warp, g, tig);
      const GPre4x4 gpre3_2 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, rowB, wg, h, q2Out, warp, g, tig);
      const GPre4x4 gpre3_3 = gatePre4x4<APPROX, GATED ? 2 : 0 FL16_KVPK_ARG>(p, rowB, wg, h, q3Out, warp, g, tig);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre3_0);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre3_1);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, rowB, wg, h, q2Out, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre3_2);
      writeOut4x4<APPROX, APPROX, false, GATED ? 2 : 0, false, HAS_GATE_LUT FL16_DQK_ARG FL16_KVPK_ARG>(p, rowB, wg, h, q3Out, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre3_3);
    }
  }
#if LF_FL8_ONLY
  }
#endif
#endif
}


// A form of streamRows16_4x4K named by a type: fl16HotK<F16x4<...>>() is its kernel. The forms folds launch by default are
// instantiated in flash90_4x4_16_hot_tu.cu alone (flash90_4x4_16_hot.h); every other form stays in the unit that reaches it.
template <int LAST, bool APPROX, bool QWG = false, bool BS3 = false, bool BIAS_T = false, int PAIR8 = 0, bool GATED = false, bool RF3_TRIM = false, int SP_MODE = -1>
struct F16x4 {
#if LF_FL16_SP_DYN
  using T = void (*)(Params, SplitTail, uint32_t*);
#else
  using T = void (*)(Params, SplitTail);
#endif
  static T k() { return streamRows16_4x4K<LAST, APPROX, QWG, BS3, BIAS_T, PAIR8, GATED, RF3_TRIM, false, SP_MODE>; }
};
template <class F> typename F::T fl16HotK() { return F::k(); }
#include "flash90_4x4_16_hot.h"
#if !defined(LF_FL16_4X4_HOT)
#define FL16_HOT_EXTERN(...) extern template F16x4<__VA_ARGS__>::T fl16HotK<F16x4<__VA_ARGS__>>();
FL16_4X4_HOT_LIST(FL16_HOT_EXTERN)
#endif
#if LF_FL16_SP_DYN
#if defined(FL16_4X4_LAST) || defined(FL16_4X4_QK16)
uint32_t* fl16TicketDev4x4(cudaStream_t stream);
#else
// Bound to the first (device, stream) seen on this host thread outside graph capture.
// Capture before first alloc, a different device/stream on this thread, or cudaMalloc failure
// returns nullptr and falls back cleanly to the bit-identical static schedule.
uint32_t* fl16TicketDev4x4(cudaStream_t stream) {
  static LF_TLS uint32_t* d = nullptr;
  static LF_TLS int dDev = -1;
  static LF_TLS cudaStream_t dStream = nullptr;
  // A failed earlier launch must reach the caller's CUDA check. Only a
  // matching OOM from this optional allocation belongs to the fallback.
  if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return nullptr;
  if (!d) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
    uint32_t* fresh = nullptr;
    const cudaError_t err = cudaMalloc(&fresh, 256);
    if (err != cudaSuccess) {
      if (err == cudaErrorMemoryAllocation && cudaPeekAtLastError() == err) (void)cudaGetLastError();
      return nullptr;
    }
    d = fresh;
    dDev = dev;
    dStream = stream;
  } else if (dev != dDev || stream != dStream) {
    return nullptr;
  }
  return d;
}
#endif
#endif

#if LF_FL16_SP_DYN
#define launchPdl4Split launchPdl4Split16
#endif
void run16_4x4L16(const Params&, int, cudaStream_t, bool);
void run16_4x4L32(const Params&, int, cudaStream_t, bool);
void run16_4x4L32B(const Params&, int, cudaStream_t, bool);
void run16_4x4L48(const Params&, int, cudaStream_t, bool);
void run16_4x4L64(const Params&, int, cudaStream_t, bool);
void run16_4x4GatedApprox(const Params&, int, int, cudaStream_t, bool);
void run16_4x4GatedExact(const Params&, int, int, cudaStream_t, bool);
template <int LAST, bool GATED, int APPROX_MODE = 0, int SPARSE_MODE = 0, int QWG_MODE = 0>
static void run16_4x4(Params p, int sms, cudaStream_t stream, bool usePdl) {
  constexpr bool DROP_NOQWG = (QWG_MODE == 1) && (LF_FL16_4X4_OPT != 0);
  static const bool fl192s = true;
  static const int flSplit16Env = -1;
  const bool flSplit16 = (flSplit16Env >= 0) ? (flSplit16Env != 0) : (sms >= 132);
  static const int fl16KvFirst = 1;
  static const int fl16_3w = (sms >= 132 ? 1 : 0);
  const bool useApprox = p.approx && fl192s && p.outSc >= 16.f;
  if (p.qBytes && (!LF_Q16_BYTES || !useApprox)) {
    fprintf(stderr, "flash90_4x4: p.qBytes requires LF_Q16_BYTES && useApprox (n=%d, outSc=%g)\n", p.n, p.outSc);
    exit(1);
  }
  if (p.out8 && (!LF_O16_BYTES || !useApprox || GATED)) {
    fprintf(stderr, "flash90_4x4: p.out8 requires LF_O16_BYTES && useApprox && !GATED (n=%d, outSc=%g)\n", p.n, p.outSc);
    exit(1);
  }
  const int grid = std::min(p.items, sms);
  SplitTail st = flSplit16 ? computeSplitTail(p.n, p.rows, p.heads, grid) : SplitTail{};
  st.kvFirst = (fl16_3w >= 2 || (fl16_3w == 1 && useApprox)) ? 3 : fl16KvFirst;
  constexpr int fl16Qwg = -1;
  constexpr int fl16Qwg16 = 1;
  constexpr int fl16Qwg16G2 = 1;
  constexpr int fl16QwgMinN = 577;
  constexpr int fl16Bs3 = 1;
  constexpr int fl16Pair8 = 1;
  constexpr int fl4x4Pdl = -1;
  const bool pdlUse = usePdl && (fl4x4Pdl >= 0 ? (fl4x4Pdl != 0) : (p.n < 385));
  const bool useQwg = useApprox && (fl16Qwg >= 0 ? (fl16Qwg != 0) : (p.n >= fl16QwgMinN));
  const bool useBs3 = useQwg && (fl16Bs3 != 0);
#if LF_WIDE_KV16_PACK
  if (GATED && p.pv8tPack && (!useQwg || !useBs3 || p.spBuf)) {
    fprintf(stderr, "flash90_4x4: gated p.pv8tPack requires dense QWG/BS3 (n=%d, outSc=%g, sp=%d)\n",
            p.n, p.outSc, (int)(p.spBuf != nullptr));
    exit(1);
  }
#endif
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
  // For each eight rows, pair the last two query tiles and reuse their
  // bias. The two four-row groups each keep one triple. Only PAIR8=2
  // handles that triple. Leave mask unions and non-approximate paths alone.
  const int lastRaw = (p.n - 1) % BK + 1;
  const int lastB = (LAST > 0) ? LAST : ((lastRaw <= 16) ? 16 : (lastRaw <= 32) ? 32 : (lastRaw <= 48) ? 48 : 64);
  const int r1Bit = (lastB == 16) ? 1 : (lastB == 48) ? 2 : (lastB == 64) ? 4 : 0;
  const bool extraR1 = GATED && LF_FL16_4X4_OPT && ((LF_FL16_PAIR8_R1_WIDE & r1Bit) != 0);
  const bool r1Width = (lastB == 32) || (extraR1 && useBs3 && !p.spBuf && p.rows == p.n);
  const bool p8Rem1 = (LF_FL_PAIR8_R1 != 0) && r1Width && ((qt1 & 3) == 1) && qt1 >= 9 &&
                      (useBs3 || (!useApprox && (fl16Qwg16 > 0) && (fl16Bs3 != 0)));
  // LF_FL16_SEER_NOPAIR 1: with a mask, 18 and 22 query tiles go as quads and two triples, not as quads and one pair over eight rows.
  // (the pair takes the union of eight rows' key tiles, and its form is the slow one when tiles are left out)
  const bool maskNoPair = (LF_FL16_SEER_NOPAIR != 0) && p.spBuf != nullptr && useBs3 && (qt1 & 3) == 2 && (GATED || p.spJoint);
  // With a final group of 1..4 rows the second group of four has no
  // output. mq8 has exactly p.rows rows (no stacked heads), mk8 exactly
  // rg4 groups. TMA fills the missing rows and writeOut4x4 checks live.
  // Do not change sparse grouping or the union of any two masks.
  const bool raggedP8 = LF_FL16_PAIR8_ROWS && p8Rem2 && useBs3 && !GATED && p.heads == 4 &&
                        p.rows == p.n && p.n <= 2048 && !p.spBuf && p.pv8tPack && !p.qHp && !p.qBytes && !p.out8;
  const bool usePair8Shape = (fl16Pair8 > 0) && !maskNoPair && !st.on && (p8Rem2 || p8Rem1) && rg4 >= 2 &&
                             ((rg4 & 1) == 0 || raggedP8);
  const bool usePair8 = usePair8Shape && (useBs3 || (!useApprox && ((LF_FL16_4X4_OPT ? (qt1 >= 10) : (qt1 >= 14)) || p8Rem1)));
  st.headPair = ((LF_FL16_HP != 0) && !st.on && !usePair8 && p.n >= 769) ? 1 : 0;
  const bool use16dQwgP8 = !useApprox && (fl16Qwg16 > 0) && (fl16Bs3 != 0) && (LF_FL16_4X4_OPT ? true : (lastB == 64 || lastB == 32)) && usePair8;
  const bool use16dQwgG2 = !useApprox && (fl16Qwg16G2 > 0) && (fl16Bs3 != 0) && (LF_FL16_4X4_OPT ? true : (!st.on && (lastB == 48 || lastB == 32))) && !usePair8 && (p.n >= fl16QwgMinN);
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int totalItemsP8 = ((rg4 + (LF_FL16_PAIR8_ROWS != 0)) >> 1) * p.heads * (2 * perRowP8 + 1);
  const int gridP8 = usePair8 ? std::min(totalItemsP8, sms) : grid;
#if LF_FL16_DENSE_SWAP3
  // With gcd(P,G)=3 the last item always lands on the same residue mod 3.
  // Every G/3 groups visit the entire residue class once. Swap the last
  // slot with its left neighbour or the one before that on passes 2 and 3.
  // All three slots are in the same wave, even on a partial last wave.
  if (usePair8 && p8Rem2 && !p.spBuf && gridP8 > 0) {
    const int period = 2 * perRowP8 + 1;
    if (gcdHost(period, gridP8) == 3 && totalItemsP8 / period > gridP8 / 3)
      st.S = gridP8 / 3;
  }
#endif
  // (DANIAL: at 1,345 to 1,408 tokens the paired form is faster head by head than row by row: OpenBind-0 -1.1%, Boltz-2 -0.9% of the
  // trunk at 1,400, same bytes; level or slower at 600 to 1,200, in the unpaired and the 8-bit form, and without --approx)
#ifndef LF_FL16_HEADMAJOR_22
#define LF_FL16_HEADMAJOR_22 1
#endif
  if (LF_FL16_HEADMAJOR_22 && p.rowHeads && usePair8 && qt1 == 22 && p.heads == 4 && p.approx) {
    p.rowHeads = false;
  }
  auto go = [&](auto apTag, auto trimTag, auto btTag) {
    constexpr bool RF3 = decltype(trimTag)::value;
    constexpr bool AP = decltype(apTag)::value;
    constexpr bool BT = decltype(btTag)::value;
    constexpr size_t SMEM = Fl16SmemCfg<false, AP, GATED>::SMEM_B;
    constexpr size_t SMEM_P8 = Fl16SmemCfg<true, AP, GATED>::SMEM_B;
#if LF_FL16_DENSE_SWAP3 == 2
    if (usePair8 && !st.on && st.S) {
      static thread_local bool logged = false;
      if (!logged) {
        fprintf(stderr, "flash90_4x4: dense swap3 n=%d rows=%d heads=%d last=%d rh=%d approx=%d gated=%d P=%d G=%d\n",
                p.n, p.rows, p.heads, LAST, (int)p.rowHeads, (int)AP, (int)GATED, 2 * perRowP8 + 1, gridP8);
        logged = true;
      }
    }
#endif
    if constexpr (AP) {
      if (useBs3) {
        if constexpr (QWG_MODE == 2) {
          fprintf(stderr, "flash90_4x4: QWG launch reached !QWG-only unit (n=%d)\n", p.n);
          exit(1);
        } else {
#if (LF_FL_SP_SEER != 0 && (LF_FL16_SP_SEER != 0 || LF_FL16_SEER_WIDE != 0)) || (LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0)
        // #1140 supplies a final SPARSE=true parameter. These opt-in kernels
        // stay in the matching LAST unit. F16x4 keeps the dense default.
#if LF_FL_SP_128TILE != 0
        if constexpr ((SPARSE_MODE != 1) && ((!GATED && (LF_FL16_SP_SEER != 0 || LF_FL_SP_PASSES != 0)) ||
                      (GATED && !RF3 && (LF_FL16_SEER_WIDE != 0 || LF_FL_SP_PASSES != 0)))) {
#else
        if constexpr ((SPARSE_MODE != 1) && ((!GATED && LF_FL16_SP_SEER != 0) || (GATED && LF_FL16_SEER_WIDE != 0 && !RF3))) {
#endif
          if (p.spBuf) {
            Params pSp = p;
            if constexpr (GATED && LF_FL16_SEER_HEAD) pSp.rowHeads = false;
            auto launchSp = [&](auto k, int g, size_t sm, bool& ready, bool pairedPeriod = false) {
              setSmemOnce4(k, ready, sm);
#if LF_FL16_SP_DYN
              SplitTail stSp = st;
              uint32_t* tk = nullptr;
              if (!pdlUse) {
#if defined(LF_AF2_SP) && LF_AF2_SP && LF_FL_SP_SEER
                if (p.spBuf == seer::af2SoftMask) { tk = seer::af2SoftTicket; stSp.kvFirst = 0; }
                else
#endif
                if ((tk = fl16TicketDev4x4(stream)) != nullptr) {
                  if (cudaMemsetAsync(tk, 0, sizeof(uint32_t), stream) != cudaSuccess) {
                    tk = nullptr;
                  } else {
                    stSp.kvFirst = 0;
                  }
                }
              }
              launchPdl4Split16(k, dim3((unsigned)g), dim3(640), sm, pSp, stSp, stream, pdlUse, pairedPeriod, tk);
#else
              launchPdl4Split(k, dim3((unsigned)g), dim3(640), sm, pSp, st, stream, pdlUse, pairedPeriod);
#endif
            };
            // Change only the sparse item order. Keep all tensor maps and the dense control fixed.
            if (!st.on && usePair8) {
              if constexpr (LAST == 0 || LAST == 32) {
                if (lastB == 32 && p8Rem1) {
                  auto k = streamRows16_4x4K<LAST, true, true, true, BT, 2, GATED, RF3, true>;
                  static thread_local bool ready = false;
                  launchSp(k, gridP8, SMEM_P8, ready);
                  return;
                }
              }
              // With LF_FL16_SEER_NOPAIR!=0, maskNoPair disables p8Rem2 (PAIR8=1) unconditionally
              // for GATED and whenever p.spJoint is set (all default AF3 16b Seer models under SEER_JOINT).
              constexpr bool CAN_SP_P8_1 = (LF_FL16_SEER_NOPAIR == 0) ||
                  (!GATED && ((LF_AF2_SEER16 != 0) || (LF_AF2_SP != 0) || (LF_FL_SP_128TILE != 0) || (LF_FL_SEER_JOINT == 0) || ((LF_FL_SEER16_MODELS & ~LF_FL_SEER_JOINT_MODELS) != 0)));
              if constexpr (CAN_SP_P8_1) {
                auto k = streamRows16_4x4K<LAST, true, true, true, BT, 1, GATED, RF3, true>;
                static thread_local bool ready = false;
                launchSp(k, gridP8, SMEM_P8, ready);
              } else {
                fprintf(stderr, "flash90_4x4: unreachable 16b sparse PAIR8=1 (n=%d, gated=%d, spJoint=%d)\n",
                        p.n, (int)GATED, (int)p.spJoint);
                exit(1);
              }
              return;
            }
            auto k = streamRows16_4x4K<LAST, true, true, true, BT, 0, GATED, RF3, true>;
            static thread_local bool ready = false;
            const bool pairedPeriod = !GATED && LF_FL16_SEER_HP2 && pSp.rowHeads && p.heads == 4 && st.headPair;
            launchSp(k, grid, SMEM, ready, pairedPeriod);
            return;
          }
        }
#endif
        if constexpr (SPARSE_MODE == 2) {
          fprintf(stderr, "flash90_4x4: dense launch reached sparse-only unit (n=%d)\n", p.n);
          exit(1);
        } else {
        if (!st.on && usePair8) {
#if LF_FL16_4X4_OPT
          if constexpr (LAST == 0 || LAST == 32 || (GATED && LF_FL16_PAIR8_R1_WIDE != 0)) {
            if ((lastB == 32 || extraR1) && p8Rem1) {
              auto k = fl16HotK<F16x4<LAST, true, true, true, BT, 2, GATED, RF3>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM_P8);
              launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
              return;
            }
          }
          auto k = fl16HotK<F16x4<LAST, true, true, true, BT, 1, GATED, RF3>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM_P8);
          launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
          return;
#else
          if constexpr (LAST == 0) {
            if (lastB == 32) {
              auto k = fl16HotK<F16x4<LAST, true, true, true, BT, 2, GATED, RF3>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM_P8);
              launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
              return;
            }
            auto k = fl16HotK<F16x4<LAST, true, true, true, BT, 1, GATED, RF3>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM_P8);
            launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
            return;
          } else {
            constexpr int P8_M = (LAST == 32) ? 2 : 1;
            auto k = fl16HotK<F16x4<LAST, true, true, true, BT, P8_M, GATED, RF3>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM_P8);
            launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
            return;
          }
#endif
        }
        if constexpr (GATED && (LAST == 0 || LAST != 64)) {
          if (st.on) {
            auto k = fl16HotK<F16x4<LAST, true, true, true, BT, 0, true, RF3, 1>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM);
            launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
            return;
          }
          auto k = fl16HotK<F16x4<LAST, true, true, true, BT, 0, true, RF3, 0>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM);
          launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
          return;
        } else {
          auto k = fl16HotK<F16x4<LAST, true, true, true, BT, 0, GATED, RF3>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM);
          launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
          return;
        }
        }
        }
      }
      if constexpr (SPARSE_MODE == 2 || QWG_MODE == 1) {
        fprintf(stderr, "flash90_4x4: !useBs3 launch reached QWG/sparse-only unit (n=%d)\n", p.n);
        exit(1);
      } else if constexpr (!BT) {
        // When LF_FL16_4X2_BS covers 449..576 (and LF_AF2_SP=0, since Seer16 starts at 961 and sp128 at 4097),
        // launchStreamRows16_4x2BsTU catches every ungated call with n < fl16QwgMinN (577), so !QWG is unreachable.
        constexpr bool UNGATED_4X2_NOQWG =
            !GATED && (LF_FL16_4X2_BS != 0) && (LF_FL16_4X2_MIN_N <= 449) &&
            (LF_FL16_4X2_MAX_N >= 576) && (LF_AF2_SP == 0) &&
            (fl16Qwg != 0) && (fl16Bs3 != 0) && (fl16QwgMinN <= 577);
        if constexpr (UNGATED_4X2_NOQWG) {
          fprintf(stderr, "flash90_4x4: unreachable ungated 16b approx !QWG (n=%d, last=%d)\n", p.n, LAST);
          exit(1);
        } else {
        // With BS3 enabled, useQwg implies useBs3 and that branch already
        // returned. Avoid instantiating the unreachable QWG-only kernels.
        if constexpr (!fl16Bs3) {
          if (useQwg) {
            auto k = fl16HotK<F16x4<LAST, true, true, false, false, 0, GATED, RF3>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SMEM);
            launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
            return;
          }
        }
        // computeSplitTail (qt1>=16 => n>=961) guarantees p.n >= fl16QwgMinN (577),
        // so useQwg and useBs3 are always true when st.on.
        constexpr bool NEVER_SPLIT_NOBS3 = (fl16Qwg != 0) && (fl16Bs3 != 0) && (fl16QwgMinN <= 961);
        if (!st.on || !NEVER_SPLIT_NOBS3) {
          auto k = fl16HotK<F16x4<LAST, true, false, false, false, 0, GATED, RF3, NEVER_SPLIT_NOBS3 ? 0 : -1>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM);
          launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
          return;
        }
        fprintf(stderr, "flash90_4x4: unreachable 16b !useBs3 (n=%d)\n", p.n);
        exit(1);
        }
      }
    } else {
      if constexpr (QWG_MODE != 2 && (LF_FL16_4X4_OPT || LAST == 0 || LAST == 64 || LAST == 32)) {
        if (!st.on && use16dQwgP8) {
#if LF_FL16_4X4_OPT
          if constexpr (LAST == 32) {
            if (p8Rem1) {
              auto k = fl16HotK<F16x4<LAST, false, true, true, BT, 2, GATED>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM_P8);
              launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
              return;
            }
          }
          auto k = fl16HotK<F16x4<LAST, false, true, true, BT, 1, GATED>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM_P8);
          launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
          return;
#else
          constexpr int P8_M = (LAST == 32) ? 2 : 1;
          auto k = fl16HotK<F16x4<LAST, false, true, true, BT, P8_M, GATED>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM_P8);
          launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
          return;
#endif
        }
      }
      if constexpr (QWG_MODE != 2 && (LF_FL16_4X4_OPT || LAST == 0 || LAST == 48 || LAST == 32)) {
        if (use16dQwgG2) {
          auto k = fl16HotK<F16x4<LAST, false, true, true, BT, 0, GATED>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM);
          launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
          return;
        }
      }
      // When LF_FL16_4X2_BS covers 449..576, launchStreamRows16_4x2BsTU catches every ungated call with n < 577,
      // and use16dQwgP8 / use16dQwgG2 catch every n >= 577 under LF_FL16_4X4_OPT.
      constexpr bool UNGATED_4X2_EXACT_NOQWG =
          !GATED && (LF_FL16_4X2_BS != 0) && (LF_FL16_4X2_MIN_N <= 449) &&
          (LF_FL16_4X2_MAX_N >= 576) && (LF_AF2_SP == 0) &&
          (LF_FL16_4X4_OPT != 0) && (fl16Qwg16 > 0) && (fl16Qwg16G2 > 0) &&
          (fl16Bs3 != 0) && (fl16QwgMinN <= 577);
      if constexpr (DROP_NOQWG || UNGATED_4X2_EXACT_NOQWG) {
        fprintf(stderr, "flash90_4x4: unreachable 16b exact !QWG (n=%d, gated=%d, last=%d)\n", p.n, (int)GATED, LAST);
        exit(1);
      } else {
      // (with LF_FL16_4X4_OPT use16dQwgP8 is usePair8 here, and that branch has returned)
      if constexpr (!(LF_FL16_4X4_OPT && fl16Qwg16 > 0 && fl16Bs3 != 0)) {
        if (!st.on && usePair8) {
          auto k = fl16HotK<F16x4<LAST, false, false, false, BT, 1, GATED>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM_P8);
          launchPdl4Split(k, dim3((unsigned)gridP8), dim3(640), SMEM_P8, p, st, stream, pdlUse);
          return;
        }
      }
      // With LF_FL16_4X4_OPT, use16dQwgG2 catches all p.n >= fl16QwgMinN (577): st.on (n>=961),
      // and any BT=true (kv16Pack requires n >= LF_STREAM_PACK_MIN = 577) have already returned above.
      constexpr bool ALWAYS_G2 = LF_FL16_4X4_OPT && fl16Qwg16G2 > 0 && fl16Bs3 != 0 && fl16QwgMinN <= 961;
      if constexpr (!BT || !(LF_FL16_4X4_OPT && fl16Qwg16G2 > 0 && fl16Bs3 != 0 && LF_STREAM_PACK_MIN >= fl16QwgMinN)) {
        if (!ALWAYS_G2 || !st.on) {
          auto k = fl16HotK<F16x4<LAST, false, false, false, BT, 0, GATED, false, ALWAYS_G2 ? 0 : -1>>();
          static thread_local bool ready = false;
          setSmemOnce4(k, ready, SMEM);
          launchPdl4Split(k, dim3((unsigned)grid), dim3(640), SMEM, p, st, stream, pdlUse);
          return;
        }
      }
      fprintf(stderr, "flash90_4x4: unreachable 16d plain fallback (n=%d, bt=%d)\n", p.n, (int)BT);
      exit(1);
      }
    }
  };
  auto goSp = [&](auto apTag, auto trimTag) {
    if constexpr (GATED) {        // (its writer lays the bias one way)
      go(apTag, trimTag, std::false_type{});
    } else {
      constexpr bool AP = decltype(apTag)::value;
      const bool bt = p.biasT && (!AP || useBs3);
      if (bt) go(apTag, trimTag, std::true_type{});
      else    go(apTag, trimTag, std::false_type{});
    }
  };
  if (useApprox) {
    if constexpr (APPROX_MODE != 2) {
      // trim16::rf3 is only set for 4-head ungated models (rosettafold3, openbind0), never gated (>4 heads).
      if constexpr (!GATED) {
        trim16::dispatch([&](auto trimTag) {
          goSp(std::true_type{}, trimTag);
        });
      } else {
        goSp(std::true_type{}, std::false_type{});
      }
    } else {
      fprintf(stderr, "flash90_4x4: an approximate launch reached the unit without its kernels\n"); exit(1);
    }
  } else {
    if constexpr (APPROX_MODE != 1) {
      goSp(std::false_type{}, std::false_type{});
    } else {
      fprintf(stderr, "flash90_4x4: an exact launch reached the unit without its kernels\n"); exit(1);
    }
  }
}

// Each LAST slice is a unit of its own (flash90_4x4_16_l*_tu.cu include this file with FL16_4X4_LAST
// set), so the four slices compile in parallel instead of forming a serial tail.
#define FL16_4X4_UNIT(L, FN) \
  void FN(const Params& p, int sms, cudaStream_t s, bool pdl) { \
    run16_4x4<L, false>(p, sms, s, pdl); \
  }
#if defined(FL16_4X4_QK16)
template <int LAST>
static void run16_4x4Qk16(Params p, int sms, bool useRh, cudaStream_t stream, bool usePdl) {
  p.rowHeads = useRh;
  static const bool fl192s = true;
  const bool flSplit16 = (sms >= 132);
  const int fl16_3w = (sms >= 132 ? 1 : 0);
  const bool useApprox = p.approx && fl192s && p.outSc >= 16.f;
  const int grid = std::min(p.items, sms);
  SplitTail st = flSplit16 ? computeSplitTail(p.n, p.rows, p.heads, grid) : SplitTail{};
  st.kvFirst = (fl16_3w == 1 && useApprox) ? 3 : 1;
  const bool pdlUse = usePdl && (p.n < 385);
  const bool useQwg = useApprox && (p.n >= 577);
  const bool useBs3 = useQwg;
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
  const bool p8Rem1 = (LF_FL_PAIR8_R1 != 0) && (LAST == 32) && ((qt1 & 3) == 1) && qt1 >= 9;
  const bool usePair8Shape = !st.on && (p8Rem2 || p8Rem1) && rg4 >= 2 && ((rg4 & 1) == 0);
  const bool usePair8 = usePair8Shape && (useBs3 || (!useApprox && ((LF_FL16_4X4_OPT ? (qt1 >= 10) : (qt1 >= 14)) || p8Rem1)));
  st.headPair = ((LF_FL16_HP != 0) && !st.on && !usePair8 && p.n >= 769) ? 1 : 0;
  const bool use16dQwgG2 = !useApprox && (LF_FL16_4X4_OPT ? true : (!st.on && (LAST == 48 || LAST == 32))) && !usePair8 && (p.n >= 577);
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int totalItemsP8 = ((rg4 + (LF_FL16_PAIR8_ROWS != 0)) >> 1) * p.heads * (2 * perRowP8 + 1);
  const int gridP8 = usePair8 ? std::min(totalItemsP8, sms) : grid;

  // As in the regular slices, row order and tail splitting are runtime fields.
  // The packed path only runs without a split. It always uses QWG for AP.
  auto launch = [&](auto apTag, auto qwgTag, auto pairTag) {
    constexpr bool AP = decltype(apTag)::value, QWG = decltype(qwgTag)::value;
    constexpr int P8 = decltype(pairTag)::value;
    constexpr size_t SMEM = Fl16SmemCfg<(P8 != 0), AP, true, 16>::SMEM_B;
    auto k = streamRows16_4x4K<LAST, AP, QWG, QWG, false, P8, true, false, false, -1, 16>;
    static thread_local bool ready = false;
    setSmemOnce4(k, ready, SMEM);
    launchPdl4Split(k, dim3((unsigned)(P8 ? gridP8 : grid)), dim3(640), SMEM, p, st, stream, pdlUse);
  };
  auto go = [&](auto apTag) {
    constexpr bool AP = decltype(apTag)::value;
    if (usePair8) {
      if constexpr (!AP && !LF_FL16_4X4_OPT && LAST != 64 && LAST != 32) {
        launch(apTag, std::false_type{}, std::integral_constant<int, 1>{});
        return;
      } else {
        if constexpr (LAST == 32) {
          if (p8Rem1) {
            launch(apTag, std::true_type{}, std::integral_constant<int, 2>{});
            return;
          }
        }
        launch(apTag, std::true_type{}, std::integral_constant<int, 1>{});
        return;
      }
    }
    if (AP ? useBs3 : use16dQwgG2) launch(apTag, std::true_type{}, std::integral_constant<int, 0>{});
    else launch(apTag, std::false_type{}, std::integral_constant<int, 0>{});
  };
  if (useApprox) go(std::true_type{});
  else go(std::false_type{});
}

void launchStreamRows16_4x4Qk16TU(const Params& p, int sms, int last, bool rowHeads,
                                  cudaStream_t stream, bool usePdl) {
  if (last <= 16)      { run16_4x4Qk16<16>(p, sms, rowHeads, stream, usePdl); }
  else if (last <= 32) { run16_4x4Qk16<32>(p, sms, rowHeads, stream, usePdl); }
  else if (last <= 48) { run16_4x4Qk16<48>(p, sms, rowHeads, stream, usePdl); }
  else                 { run16_4x4Qk16<64>(p, sms, rowHeads, stream, usePdl); }
}
#elif defined(LF_FL16_4X4_HOT)
// (the hot unit holds forms only: no entry point)
#elif defined(LF_FL16_4X4_GATED)
#if LF_FL16_4X4_GATED == 1
void run16_4x4GatedApprox(const Params& p, int sms, int last, cudaStream_t s, bool pdl) {
#if LF_FL16_4X4_UNIFIED
  if (p.n >= 577) {
    run16_4x4<0, true, 1, 0, 1>(p, sms, s, pdl);
  } else if (last <= 16) {
    run16_4x4<16, true, 1, 1, 2>(p, sms, s, pdl);
  } else if (last <= 32) {
    run16_4x4<32, true, 1, 1, 2>(p, sms, s, pdl);
  } else if (last <= 48) {
    run16_4x4<48, true, 1, 1, 2>(p, sms, s, pdl);
  } else {
    run16_4x4<64, true, 1, 1, 2>(p, sms, s, pdl);
  }
#else
  if (last <= 16)      run16_4x4<16, true, 1>(p, sms, s, pdl);
  else if (last <= 32) run16_4x4<32, true, 1>(p, sms, s, pdl);
  else if (last <= 48) run16_4x4<48, true, 1>(p, sms, s, pdl);
  else                 run16_4x4<64, true, 1>(p, sms, s, pdl);
#endif
}
#elif LF_FL16_4X4_GATED == 2
void run16_4x4GatedExact(const Params& p, int sms, int last, cudaStream_t s, bool pdl) {
#if LF_FL16_4X4_UNIFIED
  if (p.n >= 577) {
    const int lastRaw = (p.n - 1) % BK + 1;
    if (lastRaw <= 16)      run16_4x4<16, true, 2, 1, 1>(p, sms, s, pdl);
    else if (lastRaw <= 32) run16_4x4<32, true, 2, 1, 1>(p, sms, s, pdl);
    else                    run16_4x4<0, true, 2, 1, 1>(p, sms, s, pdl);
  } else if (last <= 16) {
    run16_4x4<16, true, 2, 1, 2>(p, sms, s, pdl);
  } else if (last <= 32) {
    run16_4x4<32, true, 2, 1, 2>(p, sms, s, pdl);
  } else if (last <= 48) {
    run16_4x4<48, true, 2, 1, 2>(p, sms, s, pdl);
  } else {
    run16_4x4<64, true, 2, 1, 2>(p, sms, s, pdl);
  }
#else
  if (last <= 16)      run16_4x4<16, true, 2>(p, sms, s, pdl);
  else if (last <= 32) run16_4x4<32, true, 2>(p, sms, s, pdl);
  else if (last <= 48) run16_4x4<48, true, 2>(p, sms, s, pdl);
  else                 run16_4x4<64, true, 2>(p, sms, s, pdl);
#endif
}
#else
#error "unsupported LF_FL16_4X4_GATED"
#endif
#elif defined(FL16_4X4_LAST)
#if LF_FL16_4X4_UNIFIED
#if FL16_4X4_LAST == 32
#if defined(FL16_4X4_L32_PART) && FL16_4X4_L32_PART == 2
void run16_4x4L32B(const Params& p, int sms, cudaStream_t s, bool pdl) {
  if (p.n >= 577) {
    const int lastRaw = (p.n - 1) % BK + 1;
    if (lastRaw <= 16) run16_4x4<16, false, 2, 1, 1>(p, sms, s, pdl);
    else               run16_4x4<32, false, 2, 1, 1>(p, sms, s, pdl);
  } else {
    run16_4x4<32, false, 2, 1, 2>(p, sms, s, pdl);
  }
}
#elif defined(FL16_4X4_L32_PART) && FL16_4X4_L32_PART == 1
void run16_4x4L32(const Params& p, int sms, cudaStream_t s, bool pdl) {
  if (p.n >= 577)   run16_4x4<0, false, 1, 2, 1>(p, sms, s, pdl);
  else              run16_4x4<32, false, 1, 1, 2>(p, sms, s, pdl);
}
#else
void run16_4x4L32(const Params& p, int sms, cudaStream_t s, bool pdl) {
  const bool useApprox = p.approx && p.outSc >= 16.f;
  if (useApprox) {
    if (p.n >= 577)   run16_4x4<0, false, 1, 2, 1>(p, sms, s, pdl);
    else              run16_4x4<32, false, 1, 1, 2>(p, sms, s, pdl);
  } else if (p.n >= 577) {
    const int lastRaw = (p.n - 1) % BK + 1;
    if (lastRaw <= 16) run16_4x4<16, false, 2, 1, 1>(p, sms, s, pdl);
    else               run16_4x4<32, false, 2, 1, 1>(p, sms, s, pdl);
  } else {
    run16_4x4<32, false, 2, 1, 2>(p, sms, s, pdl);
  }
}
#endif
#elif FL16_4X4_LAST == 48
void run16_4x4L48(const Params& p, int sms, cudaStream_t s, bool pdl) {
  run16_4x4<48, false, 0, 1, 2>(p, sms, s, pdl);
}
#elif FL16_4X4_LAST == 64
void run16_4x4L64(const Params& p, int sms, cudaStream_t s, bool pdl) {
  const bool useApprox = p.approx && p.outSc >= 16.f;
  if (!useApprox && p.n >= 577) {
    run16_4x4<0, false, 2, 1, 1>(p, sms, s, pdl);
  } else {
    run16_4x4<64, false, 0, 1, 2>(p, sms, s, pdl);
  }
}
#else
#error "unsupported FL16_4X4_LAST"
#endif
#else
#if FL16_4X4_LAST == 32
#if defined(FL16_4X4_L32_PART) && FL16_4X4_L32_PART == 2
void run16_4x4L32B(const Params& p, int sms, cudaStream_t s, bool pdl) {
  run16_4x4<32, false, 2>(p, sms, s, pdl);
}
#elif defined(FL16_4X4_L32_PART) && FL16_4X4_L32_PART == 1
void run16_4x4L32(const Params& p, int sms, cudaStream_t s, bool pdl) {
  if (!(p.approx && p.outSc >= 16.f)) run16_4x4L32B(p, sms, s, pdl);
  else run16_4x4<32, false, 1>(p, sms, s, pdl);
}
#else
FL16_4X4_UNIT(32, run16_4x4L32)
#endif
#elif FL16_4X4_LAST == 48
FL16_4X4_UNIT(48, run16_4x4L48)
#elif FL16_4X4_LAST == 64
FL16_4X4_UNIT(64, run16_4x4L64)
#else
#error "unsupported FL16_4X4_LAST"
#endif
#endif
#elif defined(LF_BUILD_NO_FL90_TAILS) && LF_BUILD_NO_FL90_TAILS
// No sm_90a image in this build. Fail visibly on an unexpected dispatch.
void launchStreamRows16_4x4TU(const Params&, int, int, bool, int, int, cudaStream_t, bool) {
  fprintf(stderr, "flash90_4x4: 16-bit Hopper attention requires an sm_90a build\n");
  exit(1);
}
#else
static_assert(BK == 64, "the l64 unit instantiates LAST = BK");
#if LF_FL16_4X4_UNIFIED
void run16_4x4L16(const Params& p, int sms, cudaStream_t s, bool pdl) {
  if (p.approx && p.outSc >= 16.f && p.n >= 577) run16_4x4<0, false, 1, 1, 1>(p, sms, s, pdl);
  else                                           run16_4x4<16, false, 0, 1, 2>(p, sms, s, pdl);
}
#else
FL16_4X4_UNIT(16, run16_4x4L16)
#endif

void launchStreamRows16_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                              int peakShift, cudaStream_t stream, bool usePdl) {
  (void)mode; (void)peakShift;
  Params pr = p;
  pr.rowHeads = rowHeads;
  const bool useApprox = pr.approx && pr.outSc >= 16.f;
  if (pr.gate8) {
    if (useApprox) run16_4x4GatedApprox(pr, sms, last, stream, usePdl);
    else           run16_4x4GatedExact(pr, sms, last, stream, usePdl);
    return;
  }
#if LF_FL16_4X4_UNIFIED
  if (useApprox) {
    if (pr.n >= 577) {
      if (pr.spBuf) { run16_4x4L32(pr, sms, stream, usePdl); }
      else          { run16_4x4L16(pr, sms, stream, usePdl); }
    } else {
      if (last <= 16)      { run16_4x4L16(pr, sms, stream, usePdl); }
      else if (last <= 32) { run16_4x4L32(pr, sms, stream, usePdl); }
      else if (last <= 48) { run16_4x4L48(pr, sms, stream, usePdl); }
      else                 { run16_4x4L64(pr, sms, stream, usePdl); }
    }
  } else {
    if (pr.n >= 577) {
      if (last <= 32) { run16_4x4L32B(pr, sms, stream, usePdl); }
      else            { run16_4x4L64(pr, sms, stream, usePdl); }
    } else {
      if (last <= 16)      { run16_4x4L16(pr, sms, stream, usePdl); }
      else if (last <= 32) { run16_4x4L32B(pr, sms, stream, usePdl); }
      else if (last <= 48) { run16_4x4L48(pr, sms, stream, usePdl); }
      else                 { run16_4x4L64(pr, sms, stream, usePdl); }
    }
  }
#else
  if (last <= 16)      run16_4x4L16(pr, sms, stream, usePdl);
  else if (last <= 32) run16_4x4L32(pr, sms, stream, usePdl);
  else if (last <= 48) run16_4x4L48(pr, sms, stream, usePdl);
  else                 run16_4x4L64(pr, sms, stream, usePdl);
#endif
}
#endif


#if LF_FL16_SP_DYN
#undef launchPdl4Split
#endif
}  // namespace fl90
