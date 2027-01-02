// ginw90.cuh - Hopper (sm_90a) wide-pair grid-attention input projection (NQ = 4*C).
// Pair widths include OpenDDE (384), OpenDDE-v2 and IntelliFold-2 (512). The caller supplies the head count.
// Fuses bf16 LayerNorm (row or transposed column) + e4m3 wgmma Q/K/V/G projection + gate bias + pair bias layout
// into one persistent TMA+wgmma kernel, optionally writing K8/Q8/G8 directly into flash90's gated e4m3 path.
// Controls: AF3_GINW90=0 disables; AF3_GINW90_Q8=0 writes f16 Q/K/V/G instead of e4m3 Q/K/G + f16 V.
#pragma once
#include "h90_api.h"
#include "toutw16_384.h"
#include "kshard.h"
#include "bilin_qk16_flags.h"
#include "chai_gin256_flags.h"
#include "wide_kv16_pack_flags.h"
#ifndef LF_MOL1_SHORT320
#define LF_MOL1_SHORT320 0   // Mol-1 narrow trunk, Hopper 16-bit 193..256 only (ginw90_short320.cuh)
#endif
#if !defined(LF_GINW3)
#define LF_GINW3 1                       // (ginw90many.cuh; 0: ginw90K256 at every size)
#endif
#ifndef LF_GINW16_RS             // (here, above the LF_GINW90_TU guard: ginw90_tu.cu and the main unit must agree)
#define LF_GINW16_RS 1             // 384-ch 16-bit RS-WGMMA input projection in ginw90pp.cuh; 0: ginw90F16TurnK / ginw90F16K256
#endif
#ifndef LF_GINW16_RS320          // (here, above the LF_GINW90_TU guard: ginw90pp.cuh reads it in ginw90_tu.cu as well as in the main unit)
#define LF_GINW16_RS320 1          // 320 channels (Mol-1) in 16 bits without --approx: ginw90pp.cuh's input projection; 0: ginw90F16TurnK
#endif
#ifndef LF_GINW16_RS320_HACC
#define LF_GINW16_RS320_HACC 1     // 320 channels (Mol-1) in 16 bits with --approx (HACC): RS-WGMMA + CL2 multicast; 0: ginw90F16K256
#endif
#ifndef LF_GINW90_KEEP_F16_NOHACC
#define LF_GINW90_KEEP_F16_NOHACC 0 // 1 for standalone af3/test_ginw90pp.cu; af3 sends !hacc to launchF16TurnTU/RS128
#endif
#ifndef LF_P2_GIN256_HACC
#define LF_P2_GIN256_HACC 1        // Protenix-2 16-bit C=256 RS-WGMMA FP16-accum + pvOvf + Q16_BYTES_256 (ginw90pp.cuh)
#endif
#ifndef LF_WIDE90_PRUNE_DEAD
#define LF_WIDE90_PRUNE_DEAD 1
#endif
#if LF_WIDE90_PRUNE_DEAD != 0 && LF_WIDE90_PRUNE_DEAD != 1
#error "LF_WIDE90_PRUNE_DEAD must be 0 or 1"
#endif
#if LF_P2_GIN256_HACC != 0 && LF_P2_GIN256_HACC != 1
#error "LF_P2_GIN256_HACC must be 0 or 1"
#endif
#ifndef LF_P2_GIN256_QBYTES
#define LF_P2_GIN256_QBYTES 1      // 1: 1-byte E4M3 Q/G when LF_P2_GIN256_HACC=1; 0: HACC-only ablation
#endif
#if LF_P2_GIN256_QBYTES != 0 && LF_P2_GIN256_QBYTES != 1
#error "LF_P2_GIN256_QBYTES must be 0 or 1"
#endif
#define LF_GIN256_HACC_ANY (LF_P2_GIN256_HACC || LF_CHAI_GIN256_HACC)
#ifndef LF_GOUT16_GIN_WIDE
#define LF_GOUT16_GIN_WIDE 0       // 16-bit Row-Out -> Col-In ginw90F16RS128K bridge (C=320/384, credit Allen Goodman 0x00b1)
#endif
#ifndef LF_TOUTW16_GIN16
#define LF_TOUTW16_GIN16 1         // 16-bit incoming TriIn -> Row-Attn fusion (C=320, Hopper)
#endif
#ifndef LF_GOUTW_GIN90
#define LF_GOUTW_GIN90 1
#endif
#ifndef LF_GOUTW_LN90
// Column output, BF16 residual and the next transition's LayerNorm.
#define LF_GOUTW_LN90 1
#endif
#ifndef LF_GOUTW_LN90_MIN
#define LF_GOUTW_LN90_MIN 321
#endif
#ifndef LF_QK_BALANCE
#define LF_QK_BALANCE 0
#endif
#ifndef LF_GINW90_FAST
#define LF_GINW90_FAST 1
#endif
// Mol-1 FP8 pair-bias residual in spare columns. 1 selects C=320,
// 2 selects C=448, 3 selects both. The default leaves all paths alone.
#ifndef LF_GINW90_BIAS_RES
#define LF_GINW90_BIAS_RES 0
#endif
#if LF_GINW90_BIAS_RES
static_assert(LF_GINW90_BIAS_RES > 0 && LF_GINW90_BIAS_RES <= 3, "LF_GINW90_BIAS_RES: expected 0..3");
#endif
#ifndef LF_GINW90_W40K
#define LF_GINW90_W40K 1
#endif
#ifndef LF_W40K_384
#define LF_W40K_384 0
#endif
#ifndef LF_GINW90_W40K_ROW
#define LF_GINW90_W40K_ROW 1
#endif
#ifndef LF_GINW90_ROW3
#define LF_GINW90_ROW3 0
#endif
#ifndef LF_GINW90_COL_WRES
#define LF_GINW90_COL_WRES 1
#endif
// Opt in to the compact two-consumer C320 row join. ROW3 has its
// own three-consumer implementation for the same dispatch conditions.
#ifndef LF_GINW90_ROW2_COMPACT
#define LF_GINW90_ROW2_COMPACT 0
#endif
#if LF_GINW90_ROW2_COMPACT && LF_GINW90_ROW3
#error "Choose either LF_GINW90_ROW2_COMPACT or LF_GINW90_ROW3"
#endif
#if LF_GINW90_ROW2_COMPACT && !(LF_GINW90_W40K && LF_GINW90_W40K_ROW && LF_GINW90_COL_WRES && LF_GOUTW_LN90 && LF_GOUTW_GIN90)
#error "Compact two-group row projection requires the 320-channel row and column packing paths"
#endif
#ifndef LF_TOUTW90_GIN8
#define LF_TOUTW90_GIN8 1
#endif
#ifndef LF_PAIR_BRIDGE_256
#define LF_PAIR_BRIDGE_256 1   // C=256 Row->Col PairRow90 bridge (3-WG, 100% bit-exact)
#endif
#include "vsmooth_wide.h"
#include "tu_common.cuh"
#include "ginmoments.cuh"

#ifndef LF_GRID_PACK_CHUNKS
#define LF_GRID_PACK_CHUNKS 2
#endif
namespace ginw90 {
// Whether a row chunk of the grid pass may pack its own keys and values: the one check pairtrack's gate and run()'s
// producer both take. Only ginw90ManyK stores a chunk at its offset (launchE4_256TU's packed reader drops q0), with the
// W40K weights. wRows: the chunk's pair rows that store Q/G/K/V (a first chunk launches more rows, for the bias).
inline bool packChunkTakes(int C, size_t wRows) {
#if LF_GRID_PACK_CHUNKS && LF_GINW3 && LF_GINW90_W40K && defined(LF_AF3_MAIN_TU)
  return C == 320 || (LF_GRID_PACK_CHUNKS >= 2 && C == 448 && LF_GINW90_FAST && wRows >= (size_t)700 * 700);
#else
  (void)C; (void)wRows; return false;
#endif
}
// The moment reader (WARP, issue 5 #8106710556). At a width whose LF_GIN_MOMENTS_<C> is on, the
// COLUMN-direction ginw90ManyK takes the LayerNorm moments the row-direction goutw90K already
// wrote instead of re-deriving them. With LF_GIN_MOMENTS_DEBUG=1, LF_GIN_VERIFY=1 additionally
// keeps the reduction, uses it, and compares the two (see ginmoments.cuh).
// Per width, compile-time, shared with the producer (ginmoments.cuh).
inline bool ginReaderOn(int C) { return ginmoments::at(C); }
#if LF_GIN_MOMENTS_DEBUG
inline bool ginVerifyRequested() { static const bool v = getenv("LF_GIN_VERIFY") && atoi(getenv("LF_GIN_VERIFY")) != 0; return v; }
#else
inline bool ginVerifyRequested() { return false; }
#endif
// Fault injection for VERIFY (KITE, issue 5 #8112777578), debug only: LF_GIN_SWAP_ROW=1 makes the
// comparison read the ADJACENT pair element's moments instead of its own. A correct predicate must
// trip on it; the old 1% moment check did not, because two neighbouring rows agree to 0.4% on the
// sum of squares while their variances differ by all of themselves.
#if LF_GIN_MOMENTS_DEBUG
inline bool ginSwapRowRequested() { static const bool v = getenv("LF_GIN_SWAP_ROW") && atoi(getenv("LF_GIN_SWAP_ROW")) != 0; return v; }
#else
inline bool ginSwapRowRequested() { return false; }
#endif
// "Not asked for" and "asked for and unavailable" must not be the same answer (KITE, issue 5
// #8111857578). Returning null for both let a VERIFY run whose counter failed to allocate fall
// through to the plain reader arm in launchE4_ManyTU: an unverified run that still prints zero
// mismatches, because nothing ever compared. Asking and failing is fatal instead.
inline unsigned long long* ginVerifyBuf() {
  if (!ginVerifyRequested()) return nullptr;
  if (!lf_stats::VCNT) {
    // [0] rows compared, [1] moment mismatches, [2] nonfinite moments, [3] worst normalised
    // channel difference as a float bit pattern
    if (cudaMalloc(&lf_stats::VCNT, 4 * sizeof(unsigned long long)) != cudaSuccess) {
      cudaGetLastError(); lf_stats::VCNT = nullptr; return nullptr;   // asked for and unavailable; the caller must stop
    }
    cudaMemset(lf_stats::VCNT, 0, 4 * sizeof(unsigned long long));
    lf_stats::armDump();   // rows compared is reported beside the producer counts
  }
  return lf_stats::VCNT;
}
#ifndef LF_GINW90_V_STMATRIX
#define LF_GINW90_V_STMATRIX 1
#endif
#ifndef LF_GIN_KTAIL
#define LF_GIN_KTAIL 1
#endif

constexpr int BM = 128, BN = 128, BK = 128;
constexpr int NCWG = 2, NTHR = 128 * (NCWG + 1);
constexpr int NSLOT = 6, SLOT_BYTES = BN * BK;          // 6 x 16 KB = 96 KB weight ring
constexpr int STG_BUF = 8192, STG_N = 3;                // 3-deep 8 KB staging ring per compute WG (48 KB total)
constexpr int STAGE_BYTES = NCWG * STG_N * STG_BUF;
constexpr int MAX_HEADS = 16;

template <int C> __host__ __device__ constexpr int smemBytes() {
  constexpr int CP = (C + 127) & ~127;
  return BM * CP + NSLOT * SLOT_BYTES + STAGE_BYTES + 2 * C * 4 + 256;
}
static_assert(smemBytes<320>() <= 232448 && smemBytes<384>() <= 232448 &&
              smemBytes<448>() <= 232448 && smemBytes<512>() <= 232448, "ginw90 shared memory");

#include "q16bytes.h"
#if LF_GOUTW_GIN90
struct RowInput {
  const uint8_t *x = nullptr, *w = nullptr;
  float alpha = 0.f;
};
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
struct ToutInput {
  CUtensorMap mprod, mt2, mp, mwOut;
  const float* tGamma = nullptr;
  const float* tBeta = nullptr;
  const unsigned* tMxBits = nullptr;
  float tScA = 16.f;
  int tSlabs = 0;
  void (*flush)(cudaStream_t) = nullptr;
};
#endif
struct Params {
#if LF_GOUTW_GIN90 || LF_GOUTW_LN90
  CUtensorMap rowX, rowW;
  float rowAlpha;
#endif
  CUtensorMap tm_w;
  CUtensorMap tm_o;
  CUtensorMap tm_o8;
  CUtensorMap tm_wb;
  const __nv_bfloat16* pair;
  const float* gamma;
  const float* beta;
  const float* qb;
  half* bias;
  const unsigned* mxQBits;
  const unsigned* mxBBits;
  float qScaleLog2e;
  float vs = 1.f;            // (V written as vs x V: flash90's 16-bit sums of the gated 4 x 4 kernel)
  size_t q0, rows, wRows;
  int n, heads, stride, tiles;
  bool tr, swap;
#if LF_GINW90_BIAS_RES
  bool biasRes = false;
#endif
  unsigned pr0 = 0, prHi = 0, packRows = 0;   // (PACK: first pair row launched, end of the rows that store Q/G/K/V, rows launched)
  CUtensorMap tm_vt;           // (PACK: the values' halves of the blocks, as words [block][4][512], a 4 KB box: two heads)
  uint8_t* kvPack = nullptr;
#if LF_VSMOOTH_WIDE
  const float* vBias = nullptr;
#endif
  float q8s = 0.f;             // (LF_Q16_BYTES: ginw90F16K256 with f16 sums stores the queries times this, and the gates times 16, as e4m3, tm_vt, in the 8-bit mode's places)
  // The LayerNorm moments the producing gout wrote, in pair-element order. null = reduce here.
  const float2* statsIn = nullptr;
  bool statsSwap = false;               // VERIFY fault injection only (LF_GIN_SWAP_ROW)
  unsigned long long* vcnt = nullptr;   // VERIFY arm only (LF_GIN_VERIFY)
#if LF_GINW90_W40K
  const uint8_t* w40k = nullptr;
#endif
#if LF_GINW90_COL_WRES && LF_GOUTW_LN90
  CUtensorMap rowX64;
  const uint8_t* colWres = nullptr;
#endif
#if LF_GIN256_HACC_ANY
  unsigned* pvOvf = nullptr;
#endif
};
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
struct ParamsToutGin {
  Params g;
  CUtensorMap mprod;
  CUtensorMap mt2;
  CUtensorMap mp;
  CUtensorMap mwOut;
  const float* tGamma;
  const float* tBeta;
  const unsigned* tMxBits;
  float tScA;
  int tSlabs;
};
#endif
#if LF_GOUT16_GIN_WIDE
struct RowInput16 {
  const __nv_bfloat16* g16 = nullptr;
  const half* wout = nullptr;
  __nv_bfloat16* pairDst = nullptr;
};
struct ParamsRow16 {
  Params g;
  CUtensorMap tm_wout;
  const __nv_bfloat16* g16;
  __nv_bfloat16* pairDst;
  unsigned* pvOvf;
};
#endif

#if LF_GINW90_BIAS_RES
__host__ __device__ constexpr bool biasResShape(int c, int heads) {
  return ((LF_GINW90_BIAS_RES & 1) && c == 320 && heads == 10) ||
         ((LF_GINW90_BIAS_RES & 2) && c == 448 && heads == 14);
}
#endif

#if !defined(LF_AF3_MAIN_TU)
#define GW90_DEVI __device__ __forceinline__
#if LF_GINW90_BIAS_RES
// Each lane holds heads 2*q + {0,1} and the same two heads +8.
// Restore only the first pair when its second pair is entirely padding.
// Do this after the WGMMA wait and register fence, before invB and rounding.
template <int C, int N>
GW90_DEVI void restoreBias(const Params& p, float (&acc)[N], int q) {
  static_assert(N >= 8);
  if constexpr ((C == 320 && (LF_GINW90_BIAS_RES & 1)) || (C == 448 && (LF_GINW90_BIAS_RES & 2))) {
    if (p.biasRes && 2 * q + 8 >= p.heads) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = __fmaf_rn(acc[i + 4], 0.0625f, acc[i]);
    }
  }
}
#endif
GW90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
GW90_DEVI uint32_t swz128(uint32_t r, uint32_t cb) { return r * 128u + (cb ^ ((r & 7u) << 4)); }
GW90_DEVI uint64_t smem_desc128(uint32_t s) { return ((uint64_t)(s >> 4) & 0x3fffULL) | (64ULL << 32) | (1ULL << 62); }
#if LF_GINW90_W40K
GW90_DEVI uint32_t swz64(uint32_t r, uint32_t cb) { return r * 64u + ((cb & ~15u) ^ (((r >> 1) & 3u) << 4)) + (cb & 15u); }
GW90_DEVI uint64_t smem_desc64(uint32_t s) { return ((uint64_t)(s >> 4) & 0x3fffULL) | (32ULL << 32) | (2ULL << 62); }
#endif
GW90_DEVI float bflo(uint32_t u) { return __uint_as_float(u << 16); }
GW90_DEVI float bfhi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
GW90_DEVI uint32_t pack_h2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
GW90_DEVI float scaleOf(const unsigned* bits) {
  const unsigned b = __ldg(bits);
  if (b >= 0x7F800000u) return __uint_as_float(0x7FC00000u);
  return b != 0u ? exp2f(floorf(log2f(448.f / __uint_as_float(b)))) : 1.f;
}
GW90_DEVI float2 lds64f(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
GW90_DEVI uint32_t cvt_e4x2(float a, float b) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(e) : "f"(b), "f"(a));
  return (uint32_t)e;
}
GW90_DEVI void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt) : "memory"); }
GW90_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
GW90_DEVI void mbar_expect(uint64_t* b, uint32_t nb) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(nb) : "memory"); }
GW90_DEVI void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory"); }
GW90_DEVI void mbar_wait(uint64_t* b, uint32_t ph) {
  uint32_t a = smem_u32(b);
  asm volatile("{\n.reg .pred p;\nL_WAIT:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1, 10000000;\n@!p bra L_WAIT;\n}\n" :: "r"(a), "r"(ph) : "memory");
}
// (barrier.cta, not bar.sync: bar.sync is the .aligned form, which PTX allows only when every thread of the block runs it)
GW90_DEVI void named_bar_sync(int id, int cnt) { asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(cnt) : "memory"); }
GW90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
GW90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
GW90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
GW90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
GW90_DEVI void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> GW90_DEVI void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
template <int N> GW90_DEVI void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
GW90_DEVI void prefetch_map(const CUtensorMap* tm) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(tm)); }
GW90_DEVI void tma_load_3d(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(tm), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
GW90_DEVI void tma_store_3d(const CUtensorMap* tm, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(tm), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
GW90_DEVI void tma_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
GW90_DEVI void tma_wait_read1() { asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory"); }
GW90_DEVI void tma_wait_all() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
GW90_DEVI void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// PACK V needs keys 0,1,8,9,2,3,10,11,... in each 16B vector. Map physical
// accumulator rows g and g+8 to one such pair. Reverse odd pairs so Q/K/G
// still span all eight bank groups. Q/K/G and bias use the logical row.
GW90_DEVI int packRow(int r) {
  return (r & ~9) | ((r & 1) << 3) | ((r ^ (r >> 3)) & 1);
}
// Inverse of packRow for staging the normalized input.
GW90_DEVI int packSlot(int r) {
  return (r & ~9) | ((r >> 3) & 1) | (((r << 3) ^ r) & 8);
}
template <bool VBIAS>
GW90_DEVI uint32_t packV(const float* a, float scale, int g, const Params& p, int col) {
  uint32_t lo, hi;
#if LF_VSMOOTH_WIDE
  if constexpr (VBIAS) {
    const float2 bv = __ldg(reinterpret_cast<const float2*>(p.vBias + col));
    lo = cvt_e4x2(fmaf(a[0], scale, -bv.x), fmaf(a[1], scale, -bv.y));
    hi = cvt_e4x2(fmaf(a[2], scale, -bv.x), fmaf(a[3], scale, -bv.y));
  } else
#endif
  {
    lo = cvt_e4x2(a[0] * scale, a[1] * scale);
    hi = cvt_e4x2(a[2] * scale, a[3] * scale);
  }
#if LF_GINW90_V_STMATRIX
  // [A0,A1,B0,B1] -> [A0,B0,A1,B1] (B first on odd g).
  return __byte_perm(lo | (hi << 16), 0u, (g & 1) ? 0x1302u : 0x3120u);
#else
  return lo | (hi << 16);
#endif
}
#if LF_GINW90_V_STMATRIX
GW90_DEVI void storeV(uint32_t sb, int wiw, int lane, const uint32_t* v) {
  // Address lane 8*j + d selects channel 8*j + d in each 32-channel head.
  const uint32_t at = sb + lane * 64u + ((wiw ^ ((lane >> 1) & 3)) << 4);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t* x = v + 4 * h;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(at + h * 2048u), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]) : "memory");
  }
}
#endif
GW90_DEVI void bulk_store(uint64_t d, uint32_t s, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" :: "l"(d), "r"(s), "r"(bytes) : "memory");
}
template <int N> GW90_DEVI void fence_regs(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}

template <int OA, int OB, int SD>
GW90_DEVI void mma128s8(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, %70, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4), "n"(SD));
}
template <int FIRST>
GW90_DEVI void chunk128s8(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma128s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma128s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma256s8(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
        "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
        "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
        "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
        "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk256s8(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
// (the K tail of a C % 128 == 64 width - Mol-1's 320 and 448: sX's upper 64 channels of the last slab are stored as zeros
//  and the W boxes past C are TMA zero fill, so offsets 64 and 96 add exact zeros; skipped - KITE)
GW90_DEVI void chunk256s8Half(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256s8<0,  0,  1>(acc, alo, ahi, blo, bhi);
  mma256s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma16s8(float (&d)[8], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk16s8(float (&acc)[8], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma16s8<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma16s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma16s8<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma16s8<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
#if LF_GINW90_W40K
GW90_DEVI void chunk16s8Half(float (&acc)[8], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma16s8<0,  0, 1>(acc, alo, ahi, blo, bhi);
  mma16s8<32, 32, 1>(acc, alo, ahi, blo, bhi);
}
#endif
template <int OA, int OB, int SD>
GW90_DEVI void mma128f16(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk128f16(float (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128f16<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma128f16<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma128f16<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma128f16<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma256f16(float (&d)[128], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
        "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
        "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
        "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
        "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
        "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
        "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
        "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
        "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %128, %132;\nadd.u32 lb, %130, %133;\n"
      "mov.b64 da, {la, %129};\nmov.b64 db, {lb, %131};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
      "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
      "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
      "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
      "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
        "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
        "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
        "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
        "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
        "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
        "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
        "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
        "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk256f16(float (&acc)[128], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256f16<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256f16<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256f16<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256f16<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
template <int OA, int OB, int SD>
GW90_DEVI void mma256f16h(uint32_t (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
        "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
        "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
        "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
        "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
        "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
        "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk256f16h(uint32_t (&acc)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma256f16h<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma256f16h<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma256f16h<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma256f16h<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
GW90_DEVI void fence_regs_u64(uint32_t (&d)[64]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
    "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
    "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
    "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
    "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
    "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
    "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
    "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63]) :: "memory");
}
template <int OA, int OB, int SD>
GW90_DEVI void mma16f16(float (&d)[8], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
      "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OA >> 4), "n"(OB >> 4));
  }
}
template <int FIRST>
GW90_DEVI void chunk16f16(float (&acc)[8], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma16f16<0,  0,  FIRST ? 0 : 1>(acc, alo, ahi, blo, bhi);
  mma16f16<32, 32, 1>(acc, alo, ahi, blo, bhi);
  mma16f16<64, 64, 1>(acc, alo, ahi, blo, bhi);
  mma16f16<96, 96, 1>(acc, alo, ahi, blo, bhi);
}
#endif

template <int C, bool K8Q8>
__global__ void __launch_bounds__(NTHR, 1) ginw90K(const __grid_constant__ Params p)
#if LF_OWN(5)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int CP = (C + 127) & ~127;  // 384 (320/384) or 512 (448/512)
  constexpr int KC = CP / 128;          // 3 or 4
  constexpr int Q_NB = CP / 128;        // 3 or 4 blocks per Q/K/V/G section
  constexpr int NB = 4 * Q_NB;          // 12 or 16
  constexpr int E_PER_LANE = C / 32;    // 10, 12, 14, or 16
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                     // 48/64 KB: KC slabs of [128 rows][128 ch] e4m3
  uint8_t* sW = sX + BM * CP;                             // 6 x 16 KB = 96 KB weight ring
  uint8_t* sStage = sW + NSLOT * SLOT_BYTES;              // 2 x 3 x 8 KB = 48 KB staging ring
  float* sG = reinterpret_cast<float*>(sStage + STAGE_BYTES);
  float* sB = sG + C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + C);
  uint64_t *wFull = bars, *wEmpty = bars + NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < C; i += NTHR) { sG[i] = 16.f * p.gamma[i]; sB[i] = 16.f * p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (K8Q8) prefetch_map(&p.tm_o8);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSLOT; const uint32_t u = w / NSLOT;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            mbar_expect(wFull + s, SLOT_BYTES);
            tma_load_3d(sW + s * SLOT_BYTES, &p.tm_w, wFull + s, 128 * kc, 128 * b, 0);
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const float scQ = scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
  const float invQ = inv * (p.qScaleLog2e * (LF_QK_BALANCE ? 2.0f : 0.25f)), invK = inv * (LF_QK_BALANCE ? 0.5f : 4.f), invG = inv * 16.f;
  const float invB = p.bias ? (1.4426950408889634f / (16.f * scaleOf(p.mxBBits))) : 0.f;
  uint32_t w = 0, eb = 0, ordStep = 0;

  float gm[E_PER_LANE], bt[E_PER_LANE];
  if constexpr (C == 512) {
    const uint32_t c0 = (uint32_t)(lane << 3), c1 = 256u + c0;
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const float2 g0 = lds64f(smem_u32(sG) + 4u * (c0 + e)), b0 = lds64f(smem_u32(sB) + 4u * (c0 + e));
      const float2 g1 = lds64f(smem_u32(sG) + 4u * (c1 + e)), b1 = lds64f(smem_u32(sB) + 4u * (c1 + e));
      gm[e] = g0.x; gm[e + 1] = g0.y; bt[e] = b0.x; bt[e + 1] = b0.y;
      gm[8 + e] = g1.x; gm[9 + e] = g1.y; bt[8 + e] = b1.x; bt[9 + e] = b1.y;
    }
  } else if constexpr (C == 320 || C == 448) {
    constexpr int NSL64 = C / 64;
#pragma unroll
    for (int sl = 0; sl < NSL64; ++sl) {
      const uint32_t ch = (uint32_t)(sl * 64 + lane * 2);
      const float2 g0 = lds64f(smem_u32(sG) + 4u * ch), b0 = lds64f(smem_u32(sB) + 4u * ch);
      gm[2 * sl + 0] = g0.x; gm[2 * sl + 1] = g0.y;
      bt[2 * sl + 0] = b0.x; bt[2 * sl + 1] = b0.y;
    }
  } else {
#pragma unroll
    for (int sl = 0; sl < 3; ++sl) {
      const uint32_t ch = (uint32_t)(sl * 128 + lane * 4);
      const float2 g0 = lds64f(smem_u32(sG) + 4u * (ch + 0)), b0 = lds64f(smem_u32(sB) + 4u * (ch + 0));
      const float2 g1 = lds64f(smem_u32(sG) + 4u * (ch + 2)), b1 = lds64f(smem_u32(sB) + 4u * (ch + 2));
      gm[4 * sl + 0] = g0.x; gm[4 * sl + 1] = g0.y; bt[4 * sl + 0] = b0.x; bt[4 * sl + 1] = b0.y;
      gm[4 * sl + 2] = g1.x; gm[4 * sl + 3] = g1.y; bt[4 * sl + 2] = b1.x; bt[4 * sl + 3] = b1.y;
    }
  }

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 4-row batched LayerNorm into swizzled e4m3 sX (x16)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][E_PER_LANE], s[4], ss[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const size_t qq = base + u4 + k;
          size_t src = p.q0 + qq;
          if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
          const bool ok = qq < p.rows;
          const __nv_bfloat16* rp = p.pair + src * C;
          if constexpr (C == 512) {
            const uint4 x0 = ok ? __ldg(reinterpret_cast<const uint4*>(rp + (lane << 3))) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = ok ? __ldg(reinterpret_cast<const uint4*>(rp + 256 + (lane << 3))) : make_uint4(0u, 0u, 0u, 0u);
            v[k][0] = bflo(x0.x); v[k][1] = bfhi(x0.x); v[k][2] = bflo(x0.y); v[k][3] = bfhi(x0.y);
            v[k][4] = bflo(x0.z); v[k][5] = bfhi(x0.z); v[k][6] = bflo(x0.w); v[k][7] = bfhi(x0.w);
            v[k][8] = bflo(x1.x); v[k][9] = bfhi(x1.x); v[k][10] = bflo(x1.y); v[k][11] = bfhi(x1.y);
            v[k][12] = bflo(x1.z); v[k][13] = bfhi(x1.z); v[k][14] = bflo(x1.w); v[k][15] = bfhi(x1.w);
          } else if constexpr (C == 320 || C == 448) {
            constexpr int NSL64 = C / 64;
#pragma unroll
            for (int sl = 0; sl < NSL64; ++sl) {
              const uint32_t u = ok ? __ldg(reinterpret_cast<const uint32_t*>(rp + sl * 64 + (lane << 1))) : 0u;
              v[k][2 * sl] = bflo(u); v[k][2 * sl + 1] = bfhi(u);
            }
          } else {
            const uint2 x0 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + (lane << 2))) : make_uint2(0u, 0u);
            const uint2 x1 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + 128 + (lane << 2))) : make_uint2(0u, 0u);
            const uint2 x2 = ok ? __ldg(reinterpret_cast<const uint2*>(rp + 256 + (lane << 2))) : make_uint2(0u, 0u);
            v[k][0] = bflo(x0.x); v[k][1] = bfhi(x0.x); v[k][2] = bflo(x0.y); v[k][3] = bfhi(x0.y);
            v[k][4] = bflo(x1.x); v[k][5] = bfhi(x1.x); v[k][6] = bflo(x1.y); v[k][7] = bfhi(x1.y);
            v[k][8] = bflo(x2.x); v[k][9] = bfhi(x2.x); v[k][10] = bflo(x2.y); v[k][11] = bfhi(x2.y);
          }
          s[k] = 0.f; ss[k] = 0.f;
#pragma unroll
          for (int e = 0; e < E_PER_LANE; ++e) { s[k] += v[k][e]; ss[k] = fmaf(v[k][e], v[k][e], ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
            ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
          }
        }
        float r[4], nmr[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float mean = s[k] * (1.f / C);
          r[k] = rsqrtf(fmaxf(ss[k] * (1.f / C) - mean * mean, 0.f) + 1e-5f);
          nmr[k] = -mean * r[k];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + k);
          if constexpr (C == 512) {
            const uint32_t slab0 = (uint32_t)(lane >> 4), cb = (uint32_t)((lane & 15) * 8);
            const uint32_t w0 = cvt_e4x2(fmaf(fmaf(v[k][0], r[k], nmr[k]), gm[0], bt[0]), fmaf(fmaf(v[k][1], r[k], nmr[k]), gm[1], bt[1])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][2], r[k], nmr[k]), gm[2], bt[2]), fmaf(fmaf(v[k][3], r[k], nmr[k]), gm[3], bt[3])) << 16);
            const uint32_t w1 = cvt_e4x2(fmaf(fmaf(v[k][4], r[k], nmr[k]), gm[4], bt[4]), fmaf(fmaf(v[k][5], r[k], nmr[k]), gm[5], bt[5])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][6], r[k], nmr[k]), gm[6], bt[6]), fmaf(fmaf(v[k][7], r[k], nmr[k]), gm[7], bt[7])) << 16);
            const uint32_t w2 = cvt_e4x2(fmaf(fmaf(v[k][8], r[k], nmr[k]), gm[8], bt[8]), fmaf(fmaf(v[k][9], r[k], nmr[k]), gm[9], bt[9])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][10], r[k], nmr[k]), gm[10], bt[10]), fmaf(fmaf(v[k][11], r[k], nmr[k]), gm[11], bt[11])) << 16);
            const uint32_t w3 = cvt_e4x2(fmaf(fmaf(v[k][12], r[k], nmr[k]), gm[12], bt[12]), fmaf(fmaf(v[k][13], r[k], nmr[k]), gm[13], bt[13])) |
                                (cvt_e4x2(fmaf(fmaf(v[k][14], r[k], nmr[k]), gm[14], bt[14]), fmaf(fmaf(v[k][15], r[k], nmr[k]), gm[15], bt[15])) << 16);
            const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + slab0 * 16384u + off), "r"(w0), "r"(w1) : "memory");
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(sX_u + (slab0 + 2u) * 16384u + off), "r"(w2), "r"(w3) : "memory");
          } else if constexpr (C == 320 || C == 448) {
            constexpr int NSL64 = C / 64;
#pragma unroll
            for (int sl = 0; sl < NSL64; ++sl) {
              const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
              const uint32_t cb = h64 * 64u + (uint32_t)(lane << 1);
              const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
              const uint16_t e2 = (uint16_t)cvt_e4x2(
                  fmaf(fmaf(v[k][2 * sl + 0], r[k], nmr[k]), gm[2 * sl + 0], bt[2 * sl + 0]),
                  fmaf(fmaf(v[k][2 * sl + 1], r[k], nmr[k]), gm[2 * sl + 1], bt[2 * sl + 1]));
              asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(sX_u + s128 * 16384u + off), "h"(e2) : "memory");
            }
            {
              const uint32_t cb = 64u + (uint32_t)(lane << 1);
              const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
              asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(sX_u + (uint32_t)(KC - 1) * 16384u + off), "h"((uint16_t)0) : "memory");
            }
          } else {
            const uint32_t cb = (uint32_t)(lane * 4);
            const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
#pragma unroll
            for (int sl = 0; sl < 3; ++sl) {
              const uint32_t wv =
                  cvt_e4x2(fmaf(fmaf(v[k][4 * sl + 0], r[k], nmr[k]), gm[4 * sl + 0], bt[4 * sl + 0]),
                           fmaf(fmaf(v[k][4 * sl + 1], r[k], nmr[k]), gm[4 * sl + 1], bt[4 * sl + 1])) |
                  (cvt_e4x2(fmaf(fmaf(v[k][4 * sl + 2], r[k], nmr[k]), gm[4 * sl + 2], bt[4 * sl + 2]),
                            fmaf(fmaf(v[k][4 * sl + 3], r[k], nmr[k]), gm[4 * sl + 3], bt[4 * sl + 3])) << 16);
              asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(wv) : "memory");
            }
          }
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne = [&](float (&a)[64]) {
      const int s0 = w % NSLOT;
      mbar_wait(wFull + s0, (w / NSLOT) & 1);
      wgmma_fence();
      chunk128s8<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT_BYTES)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSLOT, ps = (w - 1) % NSLOT;
        mbar_wait(wFull + s, (w / NSLOT) & 1);
        wgmma_fence();
        chunk128s8<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT_BYTES)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSLOT); }
    };

    auto epilogue8 = [&](float (&acc)[64], int b, int kind) {
      fence_regs(acc);
      uint8_t* sbuf = sStage + (cw * STG_N + (eb % STG_N)) * STG_BUF;
      ++eb;
      const uint32_t sb_u = smem_u32(sbuf);
      const float sc = (kind == 0) ? invQ : (kind == 1 ? invK : invG);
      const int gateOff = 128 * (b - 3 * Q_NB);
      uint32_t pA[8], pB[8];
#pragma unroll
      for (int c = 0; c < 16; c += 2) {
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
        if (kind == 2 && p.qb) {
          const int gCol = gateOff + 8 * c + 4 * q;
          if (gCol < C) {
            const float4 bv = *reinterpret_cast<const float4*>(p.qb + gCol);
            b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
          }
        }
        const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * c], sc, b0), fmaf(acc[4 * c + 1], sc, b1));
        const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * c + 2], sc, b0), fmaf(acc[4 * c + 3], sc, b1));
        const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (c + 1)], sc, b2), fmaf(acc[4 * (c + 1) + 1], sc, b3));
        const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (c + 1) + 2], sc, b2), fmaf(acc[4 * (c + 1) + 3], sc, b3));
        pA[c >> 1] = eA0 | (eA1 << 16);
        pB[c >> 1] = eB0 | (eB1 << 16);
      }
      // gridByteColumn placed both pairs on the lane that stores them (H100A 081b0ca).
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) {
        const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
        stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                pA[2 * c2], pB[2 * c2], pA[2 * c2 + 1], pB[2 * c2 + 1]);
      }
      fence_proxy_async();
      if (elect) tma_wait_read1();
      named_bar_sync(bar, 128);
      const int col8 = (kind == 0) ? (128 * b) : (kind == 1 ? (2 * C + 128 * (b - Q_NB)) : (6 * C + 128 * (b - 3 * Q_NB)));
      if (elect) { tma_store_3d(&p.tm_o8, sbuf, col8, (int)wg0, 0); tma_commit(); }
    };

    auto epilogue16 = [&](float (&acc)[64], int b, bool checkGate) {
      fence_regs(acc);
      const int sec = b / Q_NB, locB = b - sec * Q_NB;
      const bool gate = checkGate && p.qb && sec == 3;
      const int gateOff = 128 * locB;
      const int outCol0 = sec * C + 128 * locB;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (128 * locB + 64 * h >= C) break;
        uint8_t* sbuf = sStage + (cw * STG_N + (eb % STG_N)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = *reinterpret_cast<const float2*>(p.qb + gateOff + 8 * cc + 2 * q);
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(fmaf(acc[4 * cc], inv, b0), fmaf(acc[4 * cc + 1], inv, b1));
          hB[c] = pack_h2(fmaf(acc[4 * cc + 2], inv, b0), fmaf(acc[4 * cc + 3], inv, b1));
        }
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        if (elect) { tma_wait_read1(); }
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, outCol0 + 64 * h, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias = [&](float (&acc)[64]) {
      fence_regs(acc);
#if LF_GINW90_BIAS_RES
      restoreBias<C>(p, acc, q);
#endif
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    float acc[64];
    if (row0 < p.wRows) {
      if constexpr (K8Q8) {
#pragma unroll 1
        for (int b = 0; b < Q_NB; ++b) { runOne(acc); epilogue8(acc, b, 0); }
#pragma unroll 1
        for (int b = Q_NB; b < 2 * Q_NB; ++b) { runOne(acc); epilogue8(acc, b, 1); }
#pragma unroll 1
        for (int b = 2 * Q_NB; b < 3 * Q_NB; ++b) { runOne(acc); epilogue16(acc, b, false); }
#pragma unroll 1
        for (int b = 3 * Q_NB; b < NB; ++b) { runOne(acc); epilogue8(acc, b, 2); }
      } else {
#pragma unroll 1
        for (int b = 0; b < NB; ++b) { runOne(acc); epilogue16(acc, b, true); }
      }
    }
    if (p.bias) { runOne(acc); storeBias(acc); }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

constexpr int SLOT8_256 = 256 * 128; // 32 KB per 256x128 e4m3 weight slot
constexpr int NSL8_256 = 4, STGN8_256 = 2;
template <int C> __host__ __device__ constexpr int smemBytes8_256() {
  constexpr int CP = (C + 127) & ~127;
  return BM * CP + NSL8_256 * SLOT8_256 + NCWG * STGN8_256 * STG_BUF + 256;
}
static_assert(smemBytes8_256<320>() <= 232448 && smemBytes8_256<384>() <= 232448 &&
              smemBytes8_256<448>() <= 232448 && smemBytes8_256<512>() <= 232448, "ginw90 e8 256 shared memory");

// 8-bit Hopper WGMMA (m64n256k32.f32.e4m3.e4m3 + m64n16k32 bias, zero section padding, 8-lane LDG.128/STS.64 LN).
// PACK (--approx, the gated 4 x 4 attention): a tile is 64 keys of one row, not 64 pairs in line. Keys and values go to the attention's own
// 16 KB blocks, [row / 4][key tile][head]: four rows' e4m3 keys x4, then their e4m3 values / 16, transposed. Queries and gates: [pair][2 C] e4m3.
template <int C, bool K8Q8, bool PP = false, bool PACK = false, bool VBIAS = false>
__global__ void __launch_bounds__(NTHR, 1) ginw90K256(const __grid_constant__ Params p)
#if LF_OWN2(2, 8)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr bool V_STM = PACK && LF_GINW90_V_STMATRIX;
  constexpr int CP = (C + 127) & ~127;
  constexpr int KC = CP / 128;          // 3 or 4 slabs of [128][128] e4m3 (16 KB each)
  constexpr int NSL64 = C / 64;         // 5, 6, 7, or 8
  constexpr int NB = (4 * C) / 256;     // 5, 6, 7, or 8 exact 256-col blocks (zero padding!)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 48/64 KB
  uint8_t* sW = sX + BM * CP;                               // 4 x 32 KB = 128 KB
  uint8_t* sStage = sW + NSL8_256 * SLOT8_256;              // 2 x 2 x 8 KB = 32 KB
  uint64_t* bars = reinterpret_cast<uint64_t*>(sStage + NCWG * STGN8_256 * STG_BUF);
  uint64_t *wFull = bars, *wEmpty = bars + NSL8_256, *order = wEmpty + NSL8_256;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL8_256; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    if constexpr (PP) { mbar_init(order + 0, 1); mbar_init(order + 1, 1); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if constexpr (K8Q8) { prefetch_map(&p.tm_o8); }
    if (p.bias) { prefetch_map(&p.tm_wb); }
    if constexpr (PACK) { prefetch_map(&p.tm_vt); }
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      if constexpr (PP) { mbar_arrive(order + 0); }
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
          const bool isB = (b == NB);
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL8_256; const uint32_t u = w / NSL8_256;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            if (isB) {
              mbar_expect(wFull + s, 2048u);
              tma_load_3d(sW + s * SLOT8_256, &p.tm_wb, wFull + s, 128 * kc, 0, 0);
            } else {
              mbar_expect(wFull + s, SLOT8_256);
              tma_load_3d(sW + s * SLOT8_256, &p.tm_w, wFull + s, 128 * kc, 256 * b, 0);
            }
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  const float scQ = scaleOf(p.mxQBits), inv = 1.f / (16.f * scQ);
  const float invQ = inv * (p.qScaleLog2e * (LF_QK_BALANCE ? 2.0f : 0.25f)), invK = inv * (LF_QK_BALANCE ? 0.5f : 4.f), invG = inv * 16.f;
  const float invV = PACK ? inv * 0.0625f : K8Q8 ? inv * p.vs : inv;   // (with 8-bit Q, K and G this store writes V alone)
  const float invB = p.bias ? (1.4426950408889634f / (16.f * scaleOf(p.mxBBits))) : 0.f;
  uint32_t w = 0, eb = 0, ordStep = 0;

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    const unsigned KT = (n + 63u) / 64u, wt = (unsigned)(wg0 >> 6), prow = PACK ? wt / KT : 0u, kt = PACK ? wt - prow * KT : 0u;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 8-lane/row LDG.128 -> STS.64 fused bf16->e4m3 LayerNorm (4 rows/warp in parallel, zero STS.16!)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        bool ok = qq < p.rows;
        // Rows four apart use opposite bank halves in each 16-lane STS.64.
        const int key = 4 * sg + u4 / 4;
        if constexpr (PACK) {
          const unsigned tok = V_STM ? kt * 64u + 16u * wiw + key : kt * 64u + 16u * wiw + u4 + sg;
          ok = tok < n && prow < n;
          src = p.tr ? (size_t)tok * n + prow : (size_t)prow * n + tok;
        } else if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const __nv_bfloat16* rp = p.pair + src * C;
        float v[NSL64][8];
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const uint4 x = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
          v[sl][0] = bflo(x.x); v[sl][1] = bfhi(x.x);
          v[sl][2] = bflo(x.y); v[sl][3] = bfhi(x.y);
          v[sl][4] = bflo(x.z); v[sl][5] = bfhi(x.z);
          v[sl][6] = bflo(x.w); v[sl][7] = bfhi(x.w);
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[sl][e]; ss = fmaf(v[sl][e], v[sl][e], ss); }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = V_STM ? 64 * cw + 16 * wiw + packSlot(key) : 64 * cw + 16 * wiw + u4 + sg;
#pragma unroll
        for (int sl = 0; sl < NSL64; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint32_t w0 = cvt_e4x2(fmaf(fmaf(v[sl][0], r, nmr), g0.x, b0.x) * 16.f, fmaf(fmaf(v[sl][1], r, nmr), g0.y, b0.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(v[sl][2], r, nmr), g0.z, b0.z) * 16.f, fmaf(fmaf(v[sl][3], r, nmr), g0.w, b0.w) * 16.f) << 16);
          const uint32_t w1 = cvt_e4x2(fmaf(fmaf(v[sl][4], r, nmr), g1.x, b1.x) * 16.f, fmaf(fmaf(v[sl][5], r, nmr), g1.y, b1.y) * 16.f) |
                              (cvt_e4x2(fmaf(fmaf(v[sl][6], r, nmr), g1.z, b1.z) * 16.f, fmaf(fmaf(v[sl][7], r, nmr), g1.w, b1.w) * 16.f) << 16);
          const uint32_t s128 = (uint32_t)(sl >> 1), h64 = (uint32_t)(sl & 1);
          const uint32_t cb = h64 * 64u + (uint32_t)(slane << 3);
          const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + s128 * 16384u + off), "r"(w0), "r"(w1) : "memory");
        }
        if constexpr (C == 320 || C == 448) {
          const uint32_t cbz = 64u + (uint32_t)(slane << 3);
          const uint32_t offz = swz128(trow, cbz & ~15u) + (cbz & 15u);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sX_u + (uint32_t)(KC - 1) * 16384u + offz), "r"(0u), "r"(0u) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne256 = [&](float (&a)[128]) {
      if constexpr (PP) { mbar_wait(order + cw, ordStep & 1); }
      const int s0 = w % NSL8_256;
      mbar_wait(wFull + s0, (w / NSL8_256) & 1);
      wgmma_fence();
      chunk256s8<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT8_256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL8_256, ps = (w - 1) % NSL8_256;
        mbar_wait(wFull + s, (w / NSL8_256) & 1);
        wgmma_fence();
        if (LF_GIN_KTAIL && (C % 128) == 64 && kc == KC - 1)
          chunk256s8Half(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT8_256)));
        else
          chunk256s8<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT8_256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL8_256); }
      if constexpr (PP) { if (elect) { mbar_arrive(order + (1 - cw)); } ++ordStep; }
    };

    auto runBias16 = [&](float (&a)[8]) {
      if constexpr (PP) { mbar_wait(order + cw, ordStep & 1); }
      const int s0 = w % NSL8_256;
      mbar_wait(wFull + s0, (w / NSL8_256) & 1);
      wgmma_fence();
      chunk16s8<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT8_256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL8_256, ps = (w - 1) % NSL8_256;
        mbar_wait(wFull + s, (w / NSL8_256) & 1);
        wgmma_fence();
        chunk16s8<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT8_256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL8_256); }
      if constexpr (PP) { if (elect) { mbar_arrive(order + (1 - cw)); } ++ordStep; }
    };

    auto epilogue256 = [&](float (&acc)[128], int b) {
      fence_regs(acc);
      const int mtx = lane >> 3;
      const int srow = V_STM ? 16 * wiw + packRow(lane & 15) : 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw128 = (uint32_t)(srow & 7);
      const uint32_t sw64  = (uint32_t)((srow >> 1) & 3);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int col0 = 256 * b + 64 * h;
        const int sec = col0 / C, loc0 = col0 - sec * C;
        uint8_t* sbuf = sStage + (cw * STGN8_256 + (eb % STGN8_256)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        if constexpr (K8Q8) {
          if (sec != 2) {
            const float sc = (sec == 0) ? invQ : (sec == 1 ? invK : invG);
            const bool gate = (sec == 3) && (p.qb != nullptr);
            uint32_t pA[4], pB[4];
#pragma unroll
            for (int c = 0; c < 8; c += 2) {
              const int cc = 8 * h + c;
              float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
              if (gate) {
                const float4 bv = __ldg(reinterpret_cast<const float4*>(p.qb + loc0 + 8 * c + 4 * q));
                b0 = bv.x * 16.f; b1 = bv.y * 16.f; b2 = bv.z * 16.f; b3 = bv.w * 16.f;
              }
              const uint32_t eA0 = cvt_e4x2(fmaf(acc[4 * cc], sc, b0), fmaf(acc[4 * cc + 1], sc, b1));
              const uint32_t eB0 = cvt_e4x2(fmaf(acc[4 * cc + 2], sc, b0), fmaf(acc[4 * cc + 3], sc, b1));
              const uint32_t eA1 = cvt_e4x2(fmaf(acc[4 * (cc + 1)], sc, b2), fmaf(acc[4 * (cc + 1) + 1], sc, b3));
              const uint32_t eB1 = cvt_e4x2(fmaf(acc[4 * (cc + 1) + 2], sc, b2), fmaf(acc[4 * (cc + 1) + 3], sc, b3));
              pA[c >> 1] = eA0 | (eA1 << 16);
              pB[c >> 1] = eB0 | (eB1 << 16);
            }
            if (elect) { tma_wait_read1(); }
            named_bar_sync(bar, 128);
#pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
              const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
              const uint32_t at = PACK && sec == 1 ? (uint32_t)c2 * 2048u + (uint32_t)srow * 32u + (((uint32_t)(mtx >> 1) ^ (((uint32_t)srow >> 2) & 1u)) << 4)
                                                   : (uint32_t)srow * 64u + ((gran ^ sw64) << 4);
              stsm_x4(sb_u + at,
                      pA[2 * c2], pB[2 * c2], pA[2 * c2 + 1], pB[2 * c2 + 1]);
            }
            fence_proxy_async();
            named_bar_sync(bar, 128);
            if constexpr (PACK) {
              if (elect) {
                if (sec != 1) tma_store_3d(&p.tm_o8, sbuf, (sec == 0 ? 0 : C) + loc0, (int)(kt * 64u), (int)prow);
                else if (prow < n) {
                  const uint64_t d = (uint64_t)(p.kvPack + (((size_t)(prow >> 2) * KT + kt) * p.heads + (loc0 >> 5)) * 16384u + (prow & 3u) * 2048u);
                  bulk_store(d, sb_u, 2048u); bulk_store(d + 16384u, sb_u + 2048u, 2048u);
                }
                tma_commit();
              }
              continue;
            }
            const int col8 = (sec == 0) ? loc0 : (sec == 1 ? (2 * C + loc0) : (6 * C + loc0));
            if (elect) { tma_store_3d(&p.tm_o8, sbuf, col8, (int)wg0, 0); tma_commit(); }
            continue;
          }
        }
        if constexpr (PACK) {       // (a head's 32 channels x 64 keys of e4m3, 2 KB, 64 B swizzled, one head after the other; the keys in the order a
          // register fragment of 8-bit weights holds them - 0 1 8 9 2 3 10 11 ... of each 16 - as goutgGin90K writes its own)
          uint32_t v8[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * h + c;
            v8[c] = packV<VBIAS>(acc + 4 * cc, invV, g, p, loc0 + 8 * c + 2 * q);
          }
          if (elect) { tma_wait_read1(); }
          named_bar_sync(bar, 128);
#if LF_GINW90_V_STMATRIX
          storeV(sb_u, wiw, lane, v8);
#else
          const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, v8[c], 4);
            const uint32_t u = (g & 1) ? __byte_perm(o, v8[c], 0x7351u) : __byte_perm(v8[c], o, 0x6240u);
            const uint32_t chan = (uint32_t)(8 * (c & 3) + 2 * q + (g & 1));
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sb_u + (uint32_t)(c >> 2) * 2048u + chan * 64u + (kOff ^ (((chan >> 1) & 3u) << 4))), "r"(u) : "memory");
          }
#endif
          fence_proxy_async();
          named_bar_sync(bar, 128);
          if (elect) {
            tma_store_3d(&p.tm_vt, sbuf, (int)((prow & 3u) * 128u), 0, (int)(((prow >> 2) * KT + kt) * (unsigned)p.heads) + (loc0 >> 5));
            tma_commit();
          }
          continue;
        }
        const bool gate = !K8Q8 && (sec == 3) && (p.qb != nullptr);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + loc0 + 8 * c + 2 * q));
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(fmaf(acc[4 * cc], invV, b0), fmaf(acc[4 * cc + 1], invV, b1));
          hB[c] = pack_h2(fmaf(acc[4 * cc + 2], invV, b0), fmaf(acc[4 * cc + 3], invV, b1));
        }
        if (elect) { tma_wait_read1(); }
        named_bar_sync(bar, 128);
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw128) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias16 = [&](float (&acc)[8]) {
      fence_regs(acc);
#if LF_GINW90_BIAS_RES
      restoreBias<C>(p, acc, q);
#endif
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        unsigned qa, qb_;
        if constexpr (PACK) {
          qa = prow;
          qb_ = V_STM ? kt * 64u + 16u * wiw + packRow(g + 8 * rr) : kt * 64u + 16u * wiw + g + 8u * rr;
          if (qb_ >= n || qa >= n) { continue; }
        } else {
          if (row >= p.rows) { continue; }
          const unsigned Q = (unsigned)(p.q0 + row); qa = Q / n; qb_ = Q - qa * n;
        }
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(invB * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    if (row0 < p.wRows) {
      float acc[128];
#pragma unroll 1
      for (int b = 0; b < NB; ++b) { runOne256(acc); epilogue256(acc, b); }
    }
    if (p.bias) {
      float accB[8];
      runBias16(accB);
      storeBias16(accB);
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

template <int C> __host__ __device__ constexpr int nslot16() { return C <= 384 ? 4 : 3; }
template <int C> __host__ __device__ constexpr int smemBytes16() {
  return BM * C * 2 + nslot16<C>() * SLOT_BYTES + STAGE_BYTES + 256;
}
static_assert(smemBytes16<320>() <= 232448 && smemBytes16<384>() <= 232448 &&
              smemBytes16<448>() <= 232448 && smemBytes16<512>() <= 232448, "ginw90 f16 shared memory");

// Pure 16-bit Hopper WGMMA (m64n128k16.f32.f16.f16, zero 8-bit ops) for wide-pair grid attention (--no-fp8).
template <int C>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16K(const __grid_constant__ Params p)
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int CP = (C + 127) & ~127;
  constexpr int KC = C / 64;             // 5, 6, 7, or 8 slabs of 128 x 64 half (16 KB each)
  constexpr int Q_NB = CP / 128;         // 3 or 4 blocks per Q/K/V/G section
  constexpr int NB = 4 * Q_NB;           // 12 or 16
  constexpr int NSL = nslot16<C>();
  constexpr int E_PER_LANE = 2 * KC;     // 10, 12, 14, or 16
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 80/96/112/128 KB: KC slabs of [128][64] half
  uint8_t* sW = sX + BM * C * 2;                            // NSL x 16 KB weight ring
  uint8_t* sStage = sW + NSL * SLOT_BYTES;                  // 2 x 3 x 8 KB = 48 KB staging ring
  uint64_t* bars = reinterpret_cast<uint64_t*>(sStage + STAGE_BYTES);
  uint64_t *wFull = bars, *wEmpty = bars + NSL;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
  }
  __syncthreads();

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            mbar_expect(wFull + s, SLOT_BYTES);
            tma_load_3d(sW + s * SLOT_BYTES, &p.tm_w, wFull + s, 64 * kc, 128 * b, 0);
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  uint32_t w = 0, eb = 0;

  float gm[E_PER_LANE], bt[E_PER_LANE];
#pragma unroll
  for (int sl = 0; sl < KC; ++sl) {
    const int ch = sl * 64 + (lane << 1);
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gamma + ch));
    const float2 b0 = __ldg(reinterpret_cast<const float2*>(p.beta + ch));
    gm[2 * sl + 0] = g0.x; gm[2 * sl + 1] = g0.y;
    bt[2 * sl + 0] = b0.x; bt[2 * sl + 1] = b0.y;
  }

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 2-row batched LayerNorm into swizzled f16 sX (0 spills across C=320/384/448)
    {
      const size_t base = wg0 + 16 * wiw;
      const uint32_t cb = (uint32_t)(lane << 2);
#pragma unroll
      for (int u2 = 0; u2 < 16; u2 += 2) {
        float v[2][E_PER_LANE], s[2], ss[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const size_t qq = base + u2 + k;
          size_t src = p.q0 + qq;
          if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
          const bool ok = qq < p.rows;
          const __nv_bfloat16* rp = p.pair + src * C;
#pragma unroll
          for (int sl = 0; sl < KC; ++sl) {
            const uint32_t u = ok ? __ldg(reinterpret_cast<const uint32_t*>(rp + sl * 64 + (lane << 1))) : 0u;
            v[k][2 * sl + 0] = bflo(u); v[k][2 * sl + 1] = bfhi(u);
          }
          s[k] = 0.f; ss[k] = 0.f;
#pragma unroll
          for (int e = 0; e < E_PER_LANE; ++e) { s[k] += v[k][e]; ss[k] = fmaf(v[k][e], v[k][e], ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            s[k] += __shfl_xor_sync(0xffffffffu, s[k], o);
            ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
          }
        }
        float r[2], nmr[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const float mean = s[k] * (1.f / C);
          r[k] = rsqrtf(fmaxf(ss[k] * (1.f / C) - mean * mean, 0.f) + 1e-5f);
          nmr[k] = -mean * r[k];
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u2 + k);
          const uint32_t off = swz128(trow, cb & ~15u) + (cb & 15u);
#pragma unroll
          for (int sl = 0; sl < KC; ++sl) {
            const uint32_t h2 = pack_h2(
                fmaf(fmaf(v[k][2 * sl + 0], r[k], nmr[k]), gm[2 * sl + 0], bt[2 * sl + 0]),
                fmaf(fmaf(v[k][2 * sl + 1], r[k], nmr[k]), gm[2 * sl + 1], bt[2 * sl + 1]));
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(h2) : "memory");
          }
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne = [&](float (&a)[64]) {
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk128f16<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT_BYTES)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk128f16<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT_BYTES)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto epilogue16 = [&](float (&acc)[64], int b) {
      fence_regs(acc);
      const int sec = b / Q_NB, locB = b - sec * Q_NB;
      const bool gate = p.qb && sec == 3;
      const int gateOff = 128 * locB;
      const int outCol0 = sec * C + 128 * locB;
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (128 * locB + 64 * h >= C) { break; }
        uint8_t* sbuf = sStage + (cw * STG_N + (eb % STG_N)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = *reinterpret_cast<const float2*>(p.qb + gateOff + 8 * cc + 2 * q);
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(acc[4 * cc] + b0, acc[4 * cc + 1] + b1);
          hB[c] = pack_h2(acc[4 * cc + 2] + b0, acc[4 * cc + 3] + b1);
        }
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        if (elect) { tma_wait_read1(); }
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, outCol0 + 64 * h, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias = [&](float (&acc)[64]) {
      fence_regs(acc);
      constexpr float L2E = 1.4426950408889634f;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    float acc[64];
    if (row0 < p.wRows) {
#pragma unroll 1
      for (int b = 0; b < NB; ++b) { runOne(acc); epilogue16(acc, b); }
    }
    if (p.bias) { runOne(acc); storeBias(acc); }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}
#else
;
#endif

constexpr int SLOT256 = 256 * 64 * 2; // 32 KB per 256x64 f16 weight slot
template <int C> __host__ __device__ constexpr int nslot16_256() { return C == 320 ? 4 : C <= 448 ? 3 : 2; }      // (320: a fourth weight slot is worth more than the second store buffer, -11%)
template <int C> __host__ __device__ constexpr int stgn16_256()  { return C == 448 || C == 320 ? 1 : 2; }
template <int C> __host__ __device__ constexpr int smemBytes16_256() {
  return BM * C * 2 + nslot16_256<C>() * SLOT256 + NCWG * stgn16_256<C>() * STG_BUF + 256;
}
static_assert(smemBytes16_256<320>() <= 232448 && smemBytes16_256<384>() <= 232448 &&
              smemBytes16_256<448>() <= 232448 && smemBytes16_256<512>() <= 232448, "ginw90 f16 256 shared memory");

// Pure 16-bit Hopper WGMMA (m64n256k16.f32/f16.f16.f16 + m64n16k16 bias, zero section padding, 8-lane LDG.128/STS.128 LN).
#if LF_MOL1_SHORT320
constexpr int SHORT320_LN_SMEM = BM * 320 * 2 + nslot16_256<320>() * 2048 + 256;
template <int C, bool HACC = false, bool STAGE_X = false>
__global__ void __launch_bounds__(NTHR, STAGE_X ? 2 : 1) ginw90F16K256(const __grid_constant__ Params p)
#else
template <int C, bool HACC = false>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16K256(const __grid_constant__ Params p)
#endif
#if LF_OWN2(4, 1)
{
#if !LF_MOL1_SHORT320
  [[maybe_unused]] constexpr bool STAGE_X = false;
#endif
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int KC = C / 64;             // 5, 6, 7, or 8 slabs of 128 x 64 half (16 KB each)
  constexpr int NB = (4 * C) / 256;      // 5, 6, 7, or 8 exact 256-col blocks (zero padding!)
  constexpr int NSL = nslot16_256<C>();
  constexpr int STGN = stgn16_256<C>();
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;                                       // 80/96/112/128 KB: KC slabs of [128][64] half
  uint8_t* sW = sX + BM * C * 2;                            // NSL slots for weights
  constexpr int biasPitch = STAGE_X ? 2048 : SLOT256;
  uint8_t* sStage = sW + NSL * biasPitch;                    // No QKV store ring in the LN + bias pass
  uint64_t* bars = reinterpret_cast<uint64_t*>(sStage + (STAGE_X ? 0 : NCWG * STGN * STG_BUF));
  uint64_t *wFull = bars, *wEmpty = bars + NSL;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();

  if (wg == 0) {
    if constexpr (!STAGE_X) setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = !STAGE_X && row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b) {
          const bool isB = (b == NB);
#pragma unroll
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            if (isB) {
              mbar_expect(wFull + s, 2048u);
              tma_load_3d(sW + s * biasPitch, &p.tm_o8, wFull + s, 64 * kc, 0, 0);
            } else {
              mbar_expect(wFull + s, SLOT256);
              tma_load_3d(sW + s * SLOT256, &p.tm_w, wFull + s, 64 * kc, 256 * b, 0);
            }
          }
        }
      }
    }
    __syncwarp();
    return;
  }

  if constexpr (!STAGE_X) setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  uint32_t w = 0, eb = 0;

  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(bar, 128);

    // ---- 8-lane/row LDG.128 -> STS.128 fused bf16 LayerNorm (4 rows/warp in parallel)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const bool ok = qq < p.rows;
        const __nv_bfloat16* rp = p.pair + src * C;
        float v[KC][8];
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint4 x = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
          v[sl][0] = bflo(x.x); v[sl][1] = bfhi(x.x);
          v[sl][2] = bflo(x.y); v[sl][3] = bfhi(x.y);
          v[sl][4] = bflo(x.z); v[sl][5] = bfhi(x.z);
          v[sl][6] = bflo(x.w); v[sl][7] = bfhi(x.w);
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[sl][e]; ss = fmaf(v[sl][e], v[sl][e], ss); }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint32_t h0 = pack_h2(fmaf(fmaf(v[sl][0], r, nmr), g0.x, b0.x), fmaf(fmaf(v[sl][1], r, nmr), g0.y, b0.y));
          const uint32_t h1 = pack_h2(fmaf(fmaf(v[sl][2], r, nmr), g0.z, b0.z), fmaf(fmaf(v[sl][3], r, nmr), g0.w, b0.w));
          const uint32_t h2 = pack_h2(fmaf(fmaf(v[sl][4], r, nmr), g1.x, b1.x), fmaf(fmaf(v[sl][5], r, nmr), g1.y, b1.y));
          const uint32_t h3 = pack_h2(fmaf(fmaf(v[sl][6], r, nmr), g1.z, b1.z), fmaf(fmaf(v[sl][7], r, nmr), g1.w, b1.w));
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    auto runOne256 = [&](float (&a)[128]) {
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk256f16<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk256f16<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto runBias16 = [&](float (&a)[8]) {
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk16f16<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * biasPitch)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk16f16<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * biasPitch)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto epilogue256 = [&](float (&acc)[128], int b) {
      fence_regs(acc);
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int col0 = 256 * b + 64 * h;
        const bool gate = (p.qb != nullptr) && (col0 >= 3 * C);
        const int gateOff = col0 - 3 * C;
        const float m = (col0 >= 2 * C && col0 < 3 * C) ? p.vs : 1.f;
        uint8_t* sbuf = sStage + (cw * STGN + (eb % STGN)) * STG_BUF;
        ++eb;
        const uint32_t sb_u = smem_u32(sbuf);
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const int cc = 8 * h + c;
          float b0 = 0.f, b1 = 0.f;
          if (gate) {
            const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + 8 * c + 2 * q));
            b0 = bv.x; b1 = bv.y;
          }
          hA[c] = pack_h2(fmaf(acc[4 * cc], m, b0), fmaf(acc[4 * cc + 1], m, b1));
          hB[c] = pack_h2(fmaf(acc[4 * cc + 2], m, b0), fmaf(acc[4 * cc + 3], m, b1));
        }
        if (elect) {
          if constexpr (STGN == 1) { tma_wait_all(); }
          else { tma_wait_read1(); }
        }
        named_bar_sync(bar, 128);
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                  hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)wg0, 0); tma_commit(); }
      }
    };

    auto storeBias16 = [&](float (&acc)[8]) {
      fence_regs(acc);
      constexpr float L2E = 1.4426950408889634f;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = wg0 + 16 * wiw + g + 8 * rr;
        if (row >= p.rows) { continue; }
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
        const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * c + 2 * q + e;
            if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * acc[4 * c + 2 * rr + e]); }
          }
        }
      }
    };

    auto runOne256H = [&](uint32_t (&a)[64]) {
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk256f16h<1>(a, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT256)));
      wgmma_commit();
      ++w;
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk256f16h<0>(a, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT256)));
        wgmma_commit();
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

    auto epilogue256H_q = [&](uint32_t (&accH)[64], int b, int h) {
      const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
      const uint32_t sw = (uint32_t)(srow & 7);
      const int col0 = 256 * b + 64 * h;
      const bool gate = (p.qb != nullptr) && (col0 >= 3 * C);
      const int gateOff = col0 - 3 * C;
      const uint32_t vsH = (p.vs != 1.f && col0 >= 2 * C && col0 < 3 * C) ? pack_h2(p.vs, p.vs) : 0u;
      uint8_t* sbuf = sStage + (cw * STGN + (eb % STGN)) * STG_BUF;
      ++eb;
      const uint32_t sb_u = smem_u32(sbuf);
      uint32_t hA[8], hB[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int cc = 8 * h + c;
        if (gate) {
#if LF_Q16_BYTES
          const int gc = p.q8s != 0.f ? 16 * (c >> 1) + 4 * q + 2 * (c & 1) : 8 * c + 2 * q;      // (packTransposeF16K's order)
#else
          const int gc = 8 * c + 2 * q;
#endif
          const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + gc));
          const uint32_t b2 = pack_h2(bv.x, bv.y);
          asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(hA[c]) : "r"(accH[2 * cc]),     "r"(b2));
          asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(hB[c]) : "r"(accH[2 * cc + 1]), "r"(b2));
        } else {
          hA[c] = accH[2 * cc];
          hB[c] = accH[2 * cc + 1];
          if (vsH != 0u) { asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(hA[c]) : "r"(vsH)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(hB[c]) : "r"(vsH)); }
        }
      }
      if (elect) {
        if constexpr (STGN == 1) { tma_wait_all(); }
        else { tma_wait_read1(); }
      }
      named_bar_sync(bar, 128);
#if LF_Q16_BYTES
      if (p.q8s != 0.f && (col0 < C || col0 >= 3 * C)) {      // (64 columns x 64 rows of e4m3, 64 B swizzled, as ginw90K256's epilogue stores them)
        const float s8 = col0 < C ? p.q8s : 16.f; const uint32_t qs = pack_h2(s8, s8), sw64 = (uint32_t)((srow >> 1) & 3);
        auto e4 = [&](uint32_t a, uint32_t b_) -> uint32_t {
          uint16_t u, v;
          asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(a) : "r"(qs)); asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(b_) : "r"(qs));
          asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(u) : "r"(a)); asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(v) : "r"(b_));
          return (uint32_t)u | ((uint32_t)v << 16);
        };
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
          stsm_x4(sb_u + (uint32_t)srow * 64u + ((gran ^ sw64) << 4), e4(hA[4 * c2], hA[4 * c2 + 1]), e4(hB[4 * c2], hB[4 * c2 + 1]),
                  e4(hA[4 * c2 + 2], hA[4 * c2 + 3]), e4(hB[4 * c2 + 2], hB[4 * c2 + 3]));
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_vt, sbuf, col0 < C ? col0 : col0 + 3 * C, (int)wg0, 0); tma_commit(); }
        return;
      }
#endif
#pragma unroll
      for (int c2 = 0; c2 < 4; ++c2) {
        const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
        stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4),
                hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)wg0, 0); tma_commit(); }
    };

    auto epilogue256H = [&](uint32_t (&accH)[64], int b) {
      fence_regs_u64(accH);
#pragma unroll
      for (int h = 0; h < 4; ++h) { epilogue256H_q(accH, b, h); }
    };

#ifndef LF_HOPPER_NO_SERIAL_WAITS2
#define LF_HOPPER_NO_SERIAL_WAITS2 0
#endif
    // Overlap all 4 epilogue quarters of prev behind kc = 0..3 of cur's m64n256k16 WGMMAs (0 runtime array indexing -> 0 spill, 0 C7514).
#if LF_HOPPER_NO_SERIAL_WAITS2
    auto runOverlap256H = [&](uint32_t (&cur)[64], uint32_t (&prev)[64], int prevB) __attribute__((always_inline)) {
#else
    auto runOverlap256H = [&](uint32_t (&cur)[64], uint32_t (&prev)[64], int prevB) {
#endif
      fence_regs_u64(prev);
      const int s0 = w % NSL;
      mbar_wait(wFull + s0, (w / NSL) & 1);
      wgmma_fence();
      chunk256f16h<1>(cur, smem_desc128(sX_u + (uint32_t)(cw * 8192)), smem_desc128(sW_u + (uint32_t)(s0 * SLOT256)));
      wgmma_commit();
      ++w;
      epilogue256H_q(prev, prevB, 0);
#pragma unroll
      for (int kc = 1; kc < KC; ++kc, ++w) {
        const int s = w % NSL, ps = (w - 1) % NSL;
        mbar_wait(wFull + s, (w / NSL) & 1);
        wgmma_fence();
        chunk256f16h<0>(cur, smem_desc128(sX_u + (uint32_t)(kc * 16384 + cw * 8192)), smem_desc128(sW_u + (uint32_t)(s * SLOT256)));
        wgmma_commit();
        if (kc < 4) { epilogue256H_q(prev, prevB, kc); }
        wgmma_wait1();
        __syncwarp();
        if (lane == 0) { mbar_arrive(wEmpty + ps); }
      }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w - 1) % NSL); }
    };

#if LF_MOL1_SHORT320
    if constexpr (STAGE_X) {
      // The producer only issues 2 KiB bias panels in this pass. Publish the
      // identical rounded LN panel in attention order, including for columns.
      // One consumer WG owns each half of sX until both readers have finished.
      static_assert(C == 320 && HACC);
      if (elect) {
#pragma unroll
        for (int kc = 0; kc < KC; ++kc)
          tma_store_3d(&p.tm_o, sX + kc * 16384 + cw * 8192, kc * 64, (int)wg0, 0);
        tma_commit();
      }
      float accB[8];
      runBias16(accB);
      storeBias16(accB);
      if (elect) tma_wait_all();   // t>0 starts with the WG rendezvous
      continue;
    }
#endif
    if (!STAGE_X && row0 < p.wRows) {
      if constexpr (HACC) {
        uint32_t accH0[64], accH1[64];
        runOne256H(accH0);
        if constexpr (NB == 5) {
          runOverlap256H(accH1, accH0, 0);
          runOverlap256H(accH0, accH1, 1);
          runOverlap256H(accH1, accH0, 2);
          runOverlap256H(accH0, accH1, 3);
          epilogue256H(accH0, 4);
        } else if constexpr (NB == 6) {
          runOverlap256H(accH1, accH0, 0);
          runOverlap256H(accH0, accH1, 1);
          runOverlap256H(accH1, accH0, 2);
          runOverlap256H(accH0, accH1, 3);
          runOverlap256H(accH1, accH0, 4);
          epilogue256H(accH1, 5);
        } else if constexpr (NB == 7) {
          runOverlap256H(accH1, accH0, 0);
          runOverlap256H(accH0, accH1, 1);
          runOverlap256H(accH1, accH0, 2);
          runOverlap256H(accH0, accH1, 3);
          runOverlap256H(accH1, accH0, 4);
          runOverlap256H(accH0, accH1, 5);
          epilogue256H(accH0, 6);
        } else {
          runOverlap256H(accH1, accH0, 0);
          runOverlap256H(accH0, accH1, 1);
          runOverlap256H(accH1, accH0, 2);
          runOverlap256H(accH0, accH1, 3);
          runOverlap256H(accH1, accH0, 4);
          runOverlap256H(accH0, accH1, 5);
          runOverlap256H(accH1, accH0, 6);
          epilogue256H(accH1, 7);
        }
      } else {
        float acc[128];
#pragma unroll 1
        for (int b = 0; b < NB; ++b) { runOne256(acc); epilogue256(acc, b); }
      }
    }
    if (p.bias) {
      float accB[8];
      runBias16(accB);
      storeBias16(accB);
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

#if !defined(LF_GINW90_MANY_TU)
__global__ void packTransposeF16K(const half* __restrict__ src, half* __restrict__ dst, int C, int N, int secPad = 0)
#if LF_OWN(3)
{
  const int dstRows = secPad > 0 ? (4 * secPad) : N;
  const size_t tot = (size_t)dstRows * C;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(idx / C), k = (int)(idx - (size_t)n * C);
    int col = n;
    if (secPad < 0) {      // (LF_Q16_BYTES: queries and gates in the order a register fragment of halves needs to store rows of bytes)
      if (n < C || n >= 3 * C) col = (n & ~15) + 4 * ((n >> 1) & 3) + 2 * ((n >> 3) & 1) + (n & 1);
    } else if (secPad) {
      const int sec = n / secPad, loc = n - sec * secPad;
      if (loc >= C) { dst[idx] = __float2half(0.f); continue; }
      col = sec * C + loc;
    }
    dst[idx] = src[(size_t)k * N + col];
  }
}
#else
;
#endif

__global__ void absMaxK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out)
#if LF_OWN(3)
{
  unsigned m = 0u;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const unsigned a = __float_as_uint(__half2float(w[i])) & 0x7FFFFFFFu;
    if (a > m) m = a;
  }
  for (int o = 16; o; o >>= 1) {
    const unsigned v = __shfl_xor_sync(0xffffffffu, m, o);
    if (v > m) m = v;
  }
  if ((threadIdx.x & 31) == 0 && m != 0u) atomicMax(out, m > 0x7F800000u ? 0x7FC00000u : m);
}
#else
;
#endif

__global__ void packTransposeE4K(const half* __restrict__ src, uint8_t* __restrict__ dst, int C, int N, const unsigned* __restrict__ mxBits, bool bytes = false, int secPad = 0)
#if LF_OWN(3)
{
  const float sc = scaleOf(mxBits);
  const int dstRows = secPad ? (4 * secPad) : N;
  const size_t tot = (size_t)dstRows * C;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(idx / C), k = (int)(idx - (size_t)n * C);
    int col = n;
    if (secPad) {
      const int sec = n / secPad, loc = n - sec * secPad;
      if (loc >= C) { dst[idx] = 0; continue; }
      const int pLoc = (bytes && sec != 2) ? ((loc & ~15) + 2 * (loc & 6) + ((loc & 8) >> 2) + (loc & 1)) : loc;
      col = sec * C + pLoc;
    } else if (bytes) {
      col = (n >= N / 2 && n < 3 * N / 4) ? n : ((n & ~15) + 2 * (n & 6) + ((n & 8) >> 2) + (n & 1));
    }
    __nv_fp8_e4m3 e(__half2float(src[(size_t)k * N + col]) * sc);
    dst[idx] = e.__x;
#if LF_GINW90_BIAS_RES
    // Only the bias call has no section padding and 10 or 14 rows.
    // Both pack caches reserve >=16 rows. Fill independent of the job
    // permission so the same packed weights are usable in every mode.
    if (!secPad && !bytes && biasResShape(C, N) && n < 8 && n + 8 >= N) {
      const float scaled = __half2float(src[(size_t)k * N + col]) * sc;
      const __nv_fp8_e4m3 residual((scaled - static_cast<float>(e)) * 16.f);
      dst[idx + (size_t)8 * C] = residual.__x;
    }
#endif
  }
}
#else
;
#endif

#if LF_GINW90_W40K
// Pre-swizzle [NQ][C] (C % 128 == 64) into contiguous [NB][128 * C] blocks:
// K_FULL x 16 KiB SWIZZLE_128B slabs + 1 x 8 KiB SWIZZLE_64B tail slab (40 KiB at C=320, 56 KiB at C=448),
// plus [16][C] bias block (K_FULL x 2 KiB SWIZZLE_128B + 1 KiB SWIZZLE_64B) for 1-op cp.async.bulk loads.
__global__ void packSwz40KK(const uint8_t* __restrict__ w8, uint8_t* __restrict__ w40k, int C, int NQ)
#if LF_OWN(3)
{
  const size_t tot = (size_t)NQ * C;
  const int kFull = C >> 7;
  const size_t blkBytes = (size_t)128 * C;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += (size_t)gridDim.x * blockDim.x) {
    const int n = (int)(idx / C), k = (int)(idx - (size_t)n * C);
    const int b = n >> 7, r = n & 127, kc = k >> 7;
    uint32_t off;
    if (kc < kFull) {
      const uint32_t kl = (uint32_t)(k & 127);
      off = (uint32_t)(kc * 16384) + (uint32_t)r * 128u + ((kl & ~15u) ^ (((uint32_t)r & 7u) << 4)) + (kl & 15u);
    } else {
      const uint32_t kl = (uint32_t)(k & 63);
      off = (uint32_t)(kFull * 16384) + (uint32_t)r * 64u + ((kl & ~15u) ^ ((((uint32_t)r >> 1) & 3u) << 4)) + (kl & 15u);
    }
    w40k[(size_t)b * blkBytes + off] = w8[idx];
  }
}
#else
;
#endif

__global__ void packSwz40KBiasK(const uint8_t* __restrict__ w8b, uint8_t* __restrict__ w40kb, int C)
#if LF_OWN(3)
{
  const int tot = 16 * C;
  const int kFull = C >> 7;
  for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < tot; idx += (int)(gridDim.x * blockDim.x)) {
    const int r = idx / C, k = idx - r * C, kc = k >> 7;
    uint32_t off;
    if (kc < kFull) {
      const uint32_t kl = (uint32_t)(k & 127);
      off = (uint32_t)(kc * 2048) + (uint32_t)r * 128u + ((kl & ~15u) ^ (((uint32_t)r & 7u) << 4)) + (kl & 15u);
    } else {
      const uint32_t kl = (uint32_t)(k & 63);
      off = (uint32_t)(kFull * 2048) + (uint32_t)r * 64u + ((kl & ~15u) ^ ((((uint32_t)r >> 1) & 3u) << 4)) + (kl & 15u);
    }
    w40kb[off] = w8b[idx];
  }
}
#else
;
#endif
#endif
#if LF_GINW90_COL_WRES && LF_GOUTW_LN90
// Pre-swizzle [320][320] column-out E4M3 weight into 100 KiB contiguous resident SMEM layout:
// b=0 (n=0..127): 40 KiB (2x16K SW128 + 8K SW64)
// b=1 (n=128..255): 40 KiB (2x16K SW128 + 8K SW64)
// b=2 (n=256..319): 20 KiB (2x8K SW128 + 4K SW64)
__global__ void packSwzColWres320K(const uint8_t* __restrict__ w8, uint8_t* __restrict__ wOut)
#if LF_OWN(3)
{
  constexpr int C = 320, TOT = C * C;
  for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < TOT; idx += (int)(gridDim.x * blockDim.x)) {
    const int n = idx / C, k = idx - n * C;
    const int b = n >> 7, r = n & 127, kc = k >> 7;
    const bool tailB = (b == 2);
    const uint32_t bBase = (uint32_t)(b * 40960);
    const uint32_t slab128 = tailB ? 8192u : 16384u;
    uint32_t off;
    if (kc < 2) {
      const uint32_t kl = (uint32_t)(k & 127);
      off = (uint32_t)kc * slab128 + (uint32_t)r * 128u + ((kl & ~15u) ^ (((uint32_t)r & 7u) << 4)) + (kl & 15u);
    } else {
      const uint32_t kl = (uint32_t)(k & 63);
      off = 2u * slab128 + (uint32_t)r * 64u + ((kl & ~15u) ^ ((((uint32_t)r >> 1) & 3u) << 4)) + (kl & 15u);
    }
    wOut[bBase + off] = w8[idx];
  }
}
#else
;
#endif
#endif
#endif  // !defined(LF_GINW90_MANY_TU)

// Select once per launch. The ordinary PACK kernels use the same multiply as
// a build without V-Smooth and never read vBias. Each tag owns its smem setup.
// Only Mol-1's 320 and 448 channels carry the constant part of V, and OpenDDE's 384 with LF_VSMOOTH_WIDE_PLUS
// (af3.cu, VSMOOTH_WIDE_MODEL_ON): the other widths have no such kernel, and stop if one is asked for.
template <int C>
constexpr bool packVBias() {
#if LF_VSMOOTH_WIDE >= 3
  return C == 320 || C == 448 || (LF_VSMOOTH_WIDE_PLUS && C == 384);
#else
  return LF_VSMOOTH_WIDE != 0;
#endif
}
template <int C, class Launch>
inline void dispatchPackV(const Params& p, Launch launch) {
  if constexpr (packVBias<C>()) {
    if (p.vBias) return launch(std::true_type{});
  } else if (p.vBias) {
    fprintf(stderr, "ginw90: no kernel takes V's constant part at %d channels\n", C);
    exit(1);
  }
  launch(std::false_type{});
}

#if !defined(LF_GINW90_MANY_TU)
#if defined(LF_GINW90_TU)
#define GW90_API
#else
#define GW90_API inline
#endif

GW90_API void launchPackF16TU(const half* Wq, const half* Wb, half* w16, int C, int NQ, int heads, int secPad, size_t eQ, cudaStream_t stream) {
  const size_t eB = (size_t)heads * C;
  packTransposeF16K<<<std::min<unsigned>(512u, (unsigned)((eQ + 255) / 256)), 256, 0, stream>>>(Wq, w16, C, NQ, secPad);
  packTransposeF16K<<<std::min<unsigned>(64u, (unsigned)((eB + 255) / 256)), 256, 0, stream>>>(Wb, w16 + eQ, C, heads, 0);
}

GW90_API void launchPackE4TU(const half* Wq, const half* Wb, uint8_t* w8, unsigned* mx, int C, int NQ, int heads, int secPad, size_t eQ, size_t eQp, bool k8q8, cudaStream_t stream) {
  const size_t eB = (size_t)heads * C;
  absMaxK<<<std::min<unsigned>(256u, (unsigned)((eQ + 255) / 256)), 256, 0, stream>>>(Wq, eQ, mx);
  absMaxK<<<std::min<unsigned>(64u, (unsigned)((eB + 255) / 256)), 256, 0, stream>>>(Wb, eB, mx + 1);
  packTransposeE4K<<<std::min<unsigned>(512u, (unsigned)((eQp + 255) / 256)), 256, 0, stream>>>(Wq, w8, C, NQ, mx, k8q8, secPad);
  packTransposeE4K<<<std::min<unsigned>(64u, (unsigned)((eB + 255) / 256)), 256, 0, stream>>>(Wb, w8 + eQp, C, heads, mx + 1, false, 0);
}
#if LF_GINW90_W40K
GW90_API void launchPackW40KTU(const uint8_t* w8, uint8_t* w40k, int C, int NQ, cudaStream_t stream) {
  const size_t eQ = (size_t)NQ * C;
  packSwz40KK<<<std::min<unsigned>(512u, (unsigned)((eQ + 255) / 256)), 256, 0, stream>>>(w8, w40k, C, NQ);
  packSwz40KBiasK<<<std::min<unsigned>(64u, (unsigned)((16 * C + 255) / 256)), 256, 0, stream>>>(w8 + eQ, w40k + eQ, C);
}
#endif
#if LF_GINW90_COL_WRES && LF_GOUTW_LN90
GW90_API void launchPackColWres320TU(const uint8_t* w8, uint8_t* wOut, cudaStream_t stream) {
  packSwzColWres320K<<<256u, 256, 0, stream>>>(w8, wOut);
}
#endif

GW90_API void launchF16_256TU(int C, unsigned grid, bool hacc, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int sm = smemBytes16_256<CC>();
    if (hacc) {
      constexpr bool keepHacc = (CC == 448 || CC == 512) ||
                                (CC == 384 && (LF_GINW16_RS == 0)) ||
                                (CC == 320 && (LF_GINW16_RS == 0 || LF_GINW16_RS320 == 0 || LF_GINW16_RS320_HACC == 0));
      if constexpr (keepHacc) {
        static LF_TLS bool ah = false;
        lf_tu::setSmemOnce((ginw90F16K256<CC, true>), ah, (size_t)sm, "ginw90::ginw90F16K256<C,H>");
        ginw90F16K256<CC, true><<<grid, NTHR, sm, stream>>>(p);
      } else {
        fprintf(stderr, "ginw90::launchF16_256TU: C=%d hacc=1 handled by RS128\n", CC);
        exit(1);
      }
    } else {
      if constexpr (LF_GINW90_KEEP_F16_NOHACC != 0) {
        static LF_TLS bool a = false;
        lf_tu::setSmemOnce((ginw90F16K256<CC, false>), a, (size_t)sm, "ginw90::ginw90F16K256<C>");
        ginw90F16K256<CC, false><<<grid, NTHR, sm, stream>>>(p);
      } else {
        fprintf(stderr, "ginw90::launchF16_256TU: hacc=0 disabled (handled by Turn/RS128)\n");
        exit(1);
      }
    }
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}

GW90_API void launchF16_128TU(int C, unsigned grid, const Params& p, cudaStream_t stream) {
  (void)C; (void)grid; (void)p; (void)stream;
  fprintf(stderr, "ginw90::launchF16_128TU: disabled (mode16==1 removed)\n");
  exit(1);
}

GW90_API void launchE4_256TU(int C, unsigned grid, bool k8q8, bool pp, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    constexpr int sm = smemBytes8_256<CC>();
    // (run() sends 8-bit queries and keys to ginw90ManyK at every size up to 320 channels)
    constexpr bool K8 = !(LF_GINW3 && CC <= 320);
    if constexpr (!K8) {
      if (p.kvPack || k8q8) {
        fprintf(stderr, "ginw90::launchE4_256TU: C=%d with 8-bit queries and keys is ginw90ManyK's\n", CC);
        exit(1);
      }
    }
    if (p.kvPack) {
      if constexpr (K8)
      dispatchPackV<CC>(p, [&](auto tag) {
        constexpr bool VBIAS = decltype(tag)::value;
        static LF_TLS bool ak = false;
        lf_tu::setSmemOnce((ginw90K256<CC, true, true, true, VBIAS>), ak, (size_t)sm, "ginw90::ginw90K256<C,1,PP,PACK>");
        ginw90K256<CC, true, true, true, VBIAS><<<grid, NTHR, sm, stream>>>(p);
      });
    } else if (k8q8) {
      if constexpr (K8) {
      if (!pp) {
        fprintf(stderr, "ginw90::launchE4_256TU: pp=false disabled\n");
        exit(1);
      }
      static LF_TLS bool ap = false;
      lf_tu::setSmemOnce((ginw90K256<CC, true, true>), ap, (size_t)sm, "ginw90::ginw90K256<C,1,PP>");
      ginw90K256<CC, true, true><<<grid, NTHR, sm, stream>>>(p);
      }
    } else {
      static LF_TLS bool a = false;
      lf_tu::setSmemOnce((ginw90K256<CC, false, false>), a, (size_t)sm, "ginw90::ginw90K256<C,0>");
      ginw90K256<CC, false, false><<<grid, NTHR, sm, stream>>>(p);
    }
  };
  if (C == 256) go(std::integral_constant<int, 256>{});      // (Protenix-2's packed keys and values; the 16-bit launchers have no 256)
  else if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}

GW90_API void launchE4_128TU(int C, unsigned grid, bool k8q8, const Params& p, cudaStream_t stream) {
  (void)C; (void)grid; (void)k8q8; (void)p; (void)stream;
  fprintf(stderr, "ginw90::launchE4_128TU: disabled (mode8==1 removed)\n");
  exit(1);
}
#undef GW90_API
#endif  // !defined(LF_GINW90_MANY_TU)
#else
LF_H90_LAUNCH(void launchPackF16TU(const half* Wq, const half* Wb, half* w16, int C, int NQ, int heads, int secPad, size_t eQ, cudaStream_t stream));
LF_H90_LAUNCH(void launchPackE4TU(const half* Wq, const half* Wb, uint8_t* w8, unsigned* mx, int C, int NQ, int heads, int secPad, size_t eQ, size_t eQp, bool k8q8, cudaStream_t stream));
#if LF_GINW90_W40K
LF_H90_LAUNCH(void launchPackW40KTU(const uint8_t* w8, uint8_t* w40k, int C, int NQ, cudaStream_t stream));
#endif
#if LF_GINW90_COL_WRES && LF_GOUTW_LN90
LF_H90_LAUNCH(void launchPackColWres320TU(const uint8_t* w8, uint8_t* wOut, cudaStream_t stream));
#endif
LF_H90_LAUNCH(void launchF16_256TU(int C, unsigned grid, bool hacc, const Params& p, cudaStream_t stream));
LF_H90_LAUNCH(void launchF16TurnTU(int C, unsigned grid, const Params& p, cudaStream_t stream));      // (ginw90pp.cuh)
LF_H90_LAUNCH(cudaError_t launchF16RS128TU(int C, bool hacc, int sms, const Params& p, cudaStream_t stream)); // (ginw90pp.cuh)
#if LF_GOUT16_GIN_WIDE
LF_H90_LAUNCH(void launchPackWoutRow16TU(const half* Wout, half* outWout, int C, cudaStream_t stream));
LF_H90_LAUNCH(cudaError_t launchF16RS128RowTU(int C, int sms, const ParamsRow16& p, cudaStream_t stream));
#endif
#if LF_BILINEAR_QK_D16
LF_H90_LAUNCH(cudaError_t launchF16RS128TU_QK16(int C, bool hacc, int sms, const Params& p, cudaStream_t stream));
#endif
LF_H90_LAUNCH(void launchE4_ManyTU(int C, unsigned grid, bool pack, const Params& p, cudaStream_t stream));          // (ginw90many.cuh)
#if LF_GOUTW_LN90
LF_H90_LAUNCH(void launchE4_ColumnTU(int C, unsigned grid, const Params& p, cudaStream_t stream));
#endif
#if LF_GOUTW_GIN90
LF_H90_LAUNCH(void launchE4_RowTU(int C, unsigned grid, const Params& p, cudaStream_t stream));
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
LF_H90_LAUNCH(void launchE4_ToutGinTU(int C, unsigned grid, const ParamsToutGin& ptg, cudaStream_t stream));
#endif
LF_H90_LAUNCH(void launchF16_128TU(int C, unsigned grid, const Params& p, cudaStream_t stream));
LF_H90_LAUNCH(void launchE4_256TU(int C, unsigned grid, bool k8q8, bool pp, const Params& p, cudaStream_t stream));
LF_H90_LAUNCH(void launchE4_128TU(int C, unsigned grid, bool k8q8, const Params& p, cudaStream_t stream));
#endif

#if LF_MOL1_SHORT320
struct Short320 {
  void* out = nullptr;
  float scale = 0;
  bool trOut = false, done = false;
};
LF_H90_TRY(bool launchShort320TU(Params p, unsigned grid, const half* w16, half* x,
                      const Short320& to, cudaStream_t stream, bool capturing));
#endif

#if !defined(LF_GINW90_TU)
#if LF_GINW90_COL_WRES && LF_GOUTW_LN90
inline const uint8_t* getColWres320(const uint8_t* w8) {
  static LF_TLS std::map<const uint8_t*, uint8_t*> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  auto it = cache.find(w8);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  uint8_t* dst = wpool<uint8_t>(320u * 320u);
  launchPackColWres320TU(w8, dst, STREAM);
  cache.emplace(w8, dst);
  return dst;
}
#endif

#if !defined(LF_GINW3_384_WAVE)
#define LF_GINW3_384_WAVE 1              // (384-ch wave-parity gate below 400*400; 0: keep 400*400 cutoff)
#endif
struct PackedW {
  uint8_t* w8 = nullptr;
  unsigned* mx = nullptr; // [0] = mxQ, [1] = mxB
#if LF_GINW90_W40K
  uint8_t* w40k = nullptr;
#endif
};

inline int mode16() {
  static const int m = [] {
    if (fp8Asked90() || !hopperKernels()) return 0;
    return 2;
  }();
  return m;
}

#if LF_GINW90_BIAS_RES
inline LF_TLS bool BIAS_RES_MODEL = false;
#endif
#if LF_P2_GIN256_HACC
inline LF_TLS bool P2_HACC256_MODEL = false;
#endif
#if LF_WIDE_KV16_PACK
inline LF_TLS bool KV16_WRITTEN = false;
#endif
#if LF_CHAI_GIN256_HACC
inline LF_TLS bool CHAI_HACC256_MODEL = false;
#endif
#if LF_GIN256_HACC_ANY
inline bool p2Hacc256Ok(int C, int NQ, int heads) {
#if defined(LF_AF3_MAIN_TU)
  bool ok = false;
#if LF_P2_GIN256_HACC
  ok = ok || (heads == 8 && P2_HACC256_MODEL);
#endif
#if LF_CHAI_GIN256_HACC
  ok = ok || (heads == 4 && CHAI_HACC256_MODEL);
#endif
  return C == 256 && NQ == 4 * C && ok && !fp8TriHopper() && mode16() == 2 &&
         approxAllowed(2) && lfmath::allowApprox() && fl90::trunkHacc16() && (fl90::pvOvfSlot() != nullptr || !capturingNow());
#else
  (void)C; (void)NQ; (void)heads;
  return false;
#endif
}
#endif
inline bool use(int C, int NQ, size_t rows, int heads) {
  const bool on8 = fp8TriHopper();        // (asked each call: Chai-1's confidence head is in 16-bit under --fp8, and run() takes no 16-bit C = 256)
  const int m16 = mode16();
  const bool ok8 = on8 && (C == 256 || C == 320 || C == 384 || C == 448 || C == 512);
#if LF_GIN256_HACC_ANY
  const bool ok16 = (!on8 && m16 == 2 && (C == 320 || C == 384 || C == 448 || C == 512)) ||
                    p2Hacc256Ok(C, NQ, heads);
#else
  const bool ok16 = !on8 && m16 == 2 && (C == 320 || C == 384 || C == 448 || C == 512);
#endif
  return (ok8 || ok16) && PAIR16 && (NQ == 4 * C || (LF_BILINEAR_QK_D16 && !on8 && m16 >= 2 && (C == 320 || C == 384) && NQ == 3 * C)) &&
         rows >= (size_t)h90Min() * h90Min() && heads > 0 && heads <= MAX_HEADS && !(rows >> 32);
}

#if LF_GOUT16_GIN_WIDE && defined(LF_AF3_MAIN_TU)
inline half* getPackedWoutRow16(const half* wout, int C, bool okAlloc) {
  static LF_TLS std::map<const half*, half*> woutRow16Cache;
  static LF_TLS bool woutRow16Hooked = false;
  if (!woutRow16Hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : woutRow16Cache) {
        if (kv.second) CK(cudaFreeAsync(kv.second, STREAM));
      }
      woutRow16Cache.clear();
    });
    woutRow16Hooked = true;
  }
  auto it = woutRow16Cache.find(wout);
  if (it != woutRow16Cache.end()) return it->second;
  if (!okAlloc) return nullptr;
  const int nPad = ((C + 127) / 128) * 128;
  half* pwOut = poolAllocT<half>((size_t)nPad * C);
  launchPackWoutRow16TU(wout, pwOut, C, STREAM);
  pdlMarkPack();
  woutRow16Cache[wout] = pwOut;
  return pwOut;
}
#endif
}  // namespace ginw90
#if LF_TOUTW16_GIN16 && !defined(LF_GINW90_TU)
#include "toutgin16_90.cuh"
#endif
namespace ginw90 {
inline bool run(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, int C, int NQ,
                const float* gateBias, half* out, int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias,
                int heads, int stride, bool swap, size_t whi, float qScaleLog2e = 0.f, float vs = 1.f, uint8_t* kvPack = nullptr, float q8s = 0.f, const float* vBias16 = nullptr
#if LF_MOL1_SHORT320 && defined(LF_AF3_MAIN_TU)
                , Short320* sh = nullptr
#endif
#if LF_GOUTW_GIN90
                , const RowInput* fromRow = nullptr
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
                , const ToutInput* fromTout = nullptr
#endif
#if LF_GOUT16_GIN_WIDE
                , const RowInput16* fromRow16 = nullptr
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
                , const DeferTout16* fromTout16 = nullptr
#endif
                ) {
  auto flushTout16 = [&] {
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
    if (fromTout16 && fromTout16->done && fromTout16->flush) fromTout16->flush(STREAM);
#endif
  };
  auto flushTout = [&] {
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
    if (fromTout && fromTout->flush) fromTout->flush(STREAM);
#endif
    flushTout16();
  };
#if LF_WIDE_KV16_PACK
  KV16_WRITTEN = false;
#endif
#if LF_GIN256_HACC_ANY
  if ((C != 320 && C != 384 && C != 448 && C != 512 && !(C == 256 && (fp8TriHopper() || p2Hacc256Ok(C, NQ, heads)))) ||
      (NQ != 4 * C && !(LF_BILINEAR_QK_D16 && !fp8TriHopper() && mode16() >= 2 && (C == 320 || C == 384) && NQ == 3 * C)) ||
      heads <= 0 || heads > MAX_HEADS || ((q0 + rows) >> 32)) { flushTout(); return false; }
#else
  if ((C != 320 && C != 384 && C != 448 && C != 512 && !(C == 256 && fp8TriHopper())) || (NQ != 4 * C && !(LF_BILINEAR_QK_D16 && !fp8TriHopper() && mode16() >= 2 && (C == 320 || C == 384) && NQ == 3 * C)) || heads <= 0 || heads > MAX_HEADS || ((q0 + rows) >> 32)) { flushTout(); return false; }
#endif
  const size_t wRows = whi < rows ? whi : rows;
  if (vs != 1.f && (fp8TriHopper() ? !(qScaleLog2e > 0.f) : mode16() < 2)) { fprintf(stderr, "ginw90: scaled V asked of a writer without it\n"); lfExit(1); }
  if (!fp8TriHopper()) {
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
    if (fromTout && fromTout->flush) fromTout->flush(STREAM);
#endif
    if (mode16() != 2) { flushTout16(); return false; }
    static LF_TLS std::map<std::pair<const half*, const half*>, half*> packed256[2];      // ([1]: for queries stored as bytes)
      static LF_TLS const bool hook256 = (FORGET_HOOKS.push_back([] { packed256[0].clear(); packed256[1].clear(); }), true);
      (void)hook256;
#if LF_BILINEAR_QK_D16
      const bool qk16 = (NQ == 3 * C) && (C == 320 || C == 384);
      const int nqPack = qk16 ? ((NQ + 127) / 128 * 128) : NQ;
#else
      constexpr bool qk16 = false;
      const int nqPack = NQ;
#endif
      half*& w16 = packed256[q8s != 0.f][{Wq, Wb}];
      const size_t eQ = (size_t)nqPack * C, eB = (size_t)heads * C;
      if (!w16) {
        w16 = wpool<half>(eQ + (size_t)16 * C);
        CK(cudaMemsetAsync(w16 + (size_t)NQ * C, 0, (eQ - (size_t)NQ * C + (size_t)16 * C) * sizeof(half), STREAM));
        launchPackF16TU(Wq, Wb, w16, C, NQ, heads, q8s != 0.f ? -1 : 0, eQ, STREAM);
      }
      Params p{};
      p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)nqPack, 1},
                          {(uint64_t)C * 2, (uint64_t)nqPack * C * 2}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.tm_o8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16 + eQ, {(uint64_t)C, 16ULL, 1},
                           {(uint64_t)C * 2, (uint64_t)16 * C * 2}, {64, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1},
                          {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
      p.pair = reinterpret_cast<const __nv_bfloat16*>(pair);
      p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
      p.q0 = q0; p.rows = rows; p.wRows = wRows;
      p.n = n; p.heads = heads; p.stride = stride;
      p.tiles = (int)((rows + BM - 1) / BM);
      p.tr = tr; p.swap = swap; p.vs = vs;
      const unsigned grid = (unsigned)std::min(p.tiles, tri90::smCount());
      static const bool hacc = haccAllowed();
#if LF_Q16_BYTES
      if (q8s != 0.f) {
        if (!hacc) { fprintf(stderr, "ginw90: queries as bytes asked of the 32-bit sums\n"); lfExit(1); }
        p.q8s = q8s;
        p.tm_vt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * NQ), wRows, 1}, {(uint64_t)(2 * NQ), wRows * 2 * NQ}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      }
#endif
#if LF_WIDE_KV16_PACK && defined(LF_AF3_MAIN_TU)
      const bool pack16 = (kvPack != nullptr) && (q8s != 0.f) && !qk16 &&
                          (C == 256 || C == 320 || C == 384) &&
                          (q0 == 0) && (rows == (size_t)n * n) && (wRows == rows) && (heads * 32 == C);
      if (kvPack && !pack16) {
        fprintf(stderr, "ginw90: 16-bit packed KV asked for unsupported shape (C=%d heads=%d q8s=%g)\n", C, heads, q8s);
        lfExit(1);
      }
      if (pack16) {
        const uint32_t kt = (uint32_t)((n + 63) / 64);
        const uint32_t rg4 = (uint32_t)((n + 3) / 4);
        p.kvPack = kvPack;
        p.tiles = (int)(rg4 * kt * 2u);
        p.pr0 = (unsigned)(((1ULL << 31) + (uint64_t)kt - 1ULL) / (uint64_t)kt);
        p.prHi = (unsigned)kt;
        p.packRows = (unsigned)(rg4 * 4u * kt);
        p.tm_vt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out,
                             {(uint64_t)(2 * C), (uint64_t)n, (uint64_t)n},
                             {(uint64_t)(2 * C), (uint64_t)n * (uint64_t)(2 * C)},
                             {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      }
#endif
#if defined(LF_AF3_MAIN_TU)
#if LF_GOUT16_GIN_WIDE
      if (fromRow16 && fromRow16->g16) {
        unsigned* pvOvf = tr90::wideHaccFlag();
        half* pwOut = fromRow16->wout ? getPackedWoutRow16(fromRow16->wout, C, !capturingNow()) : nullptr;
        if (!hacc || fp8Asked90() || !approxAllowed(2) || !fl90::trunkHacc16() ||
            mg::WORLD != 1 || (C != 320 && C != 384) || !tr || q0 != 0 ||
            kvPack || vBias16 || !pvOvf || !pwOut) {
          fprintf(stderr, "ginw90: row16 bridge refused a deferred row projection\n");
          lfExit(1);
        }
        const int nPad = ((C + 127) / 128) * 128;
        p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)NQ, 1},
                            {(uint64_t)C * 2, (uint64_t)NQ * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        ParamsRow16 pr{};
        pr.g = p;
        pr.tm_wout = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, pwOut, {(uint64_t)C, (uint64_t)nPad, 1},
                                {(uint64_t)C * 2, (uint64_t)nPad * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        pr.g16 = fromRow16->g16;
        pr.pairDst = fromRow16->pairDst;
        pr.pvOvf = pvOvf;
        CK(launchF16RS128RowTU(C, tri90::smCount(), pr, STREAM));
        return true;
      }
#endif
#if LF_TOUTW16_GIN16
#if LF_BILINEAR_QK_D16
      if (fromTout16 && fromTout16->done && !qk16) {
#else
      if (fromTout16 && fromTout16->done) {
#endif
        if (!hacc || fp8Asked90() || !approxAllowed(2) || !fl90::trunkHacc16() ||
            mg::WORLD != 1 || (C != 320 && !((LF_TOUTW16_384 & 2) && C == 384)) || tr || q0 != 0 ||
            rows != (size_t)n * n || wRows != rows ||
#if LF_WIDE_KV16_PACK
            (kvPack && !(pack16 && C == 320)) ||
#else
            kvPack ||
#endif
            vBias16 || !fromTout16->pvOvf) {
          if (fromTout16->flush) fromTout16->flush(STREAM);
        } else {
          p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)NQ, 1},
                              {(uint64_t)C * 2, (uint64_t)NQ * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, (uint64_t)n, (uint64_t)n},
                              {(uint64_t)NQ * 2, (uint64_t)n * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#if LF_Q16_BYTES
          if (q8s != 0.f
#if LF_WIDE_KV16_PACK
              && !pack16
#endif
             ) {
            p.tm_vt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * NQ), (uint64_t)n, (uint64_t)n},
                                 {(uint64_t)(2 * NQ), (uint64_t)n * 2 * NQ}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
          }
#endif
          const uint64_t plane = (uint64_t)fromTout16->Lp * (uint64_t)fromTout16->Lp;
          ParamsTout16 pt{};
          pt.g = p;
          pt.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, fromTout16->prod,
                                {(uint64_t)n, (uint64_t)n, (uint64_t)fromTout16->productsOut},
                                {(uint64_t)fromTout16->Lp * 2, plane * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.mwOut = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fromTout16->wOutKMajor,
                                {(uint64_t)C, (uint64_t)C, 1},
                                {(uint64_t)C * 2, (uint64_t)C * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
          pt.gammaOut = fromTout16->gammaOut;
          pt.betaOut = fromTout16->betaOut;
          pt.pairOut = reinterpret_cast<__nv_bfloat16*>(fromTout16->pair);
          pt.t2Out = reinterpret_cast<const uint8_t*>(fromTout16->t2);
          pt.pvOvf = fromTout16->pvOvf;
          pt.Lp = fromTout16->Lp;
          pt.slabsOut = fromTout16->Kout / 64;
          pt.tilesRow = (n + 63) / 64;
#if LF_WIDE_KV16_PACK
          pt.totalTiles = (pack16 ? ((n + 3) & ~3) : n) * pt.tilesRow;
#else
          pt.totalTiles = n * pt.tilesRow;
#endif
          CK(launchF16ToutGinTU(C, tri90::smCount(), pt, STREAM));
#if LF_WIDE_KV16_PACK
          if (pack16) KV16_WRITTEN = true;
#endif
          return true;
        }
      }
#endif
#if LF_MOL1_SHORT320
      if (sh && sh->out && hacc && C == 320 && heads == 10 && q0 == 0 && wRows == rows &&
          rows == (size_t)n * n && bias && !gateBias && !kvPack && !vBias16 && vs == 1.f && q8s == 0.f &&
          launchShort320TU(p, grid, w16, out, *sh, STREAM, capturingNow())) {
        sh->done = true;
        return true;
      }
#endif
#if LF_BILINEAR_QK_D16
      if (qk16) {
        flushTout16();
        p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)nqPack, 1},
                            {(uint64_t)C * 2, (uint64_t)nqPack * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        CK(launchF16RS128TU_QK16(C, hacc, tri90::smCount(), p, STREAM));
        return true;
      }
#endif
#if LF_GIN256_HACC_ANY && defined(LF_AF3_MAIN_TU)
      if (C == 256) {
        p.pvOvf = tr90::wideHaccFlag();
        if (!hacc || !p.pvOvf) { flushTout(); return false; }
        p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)NQ, 1},
                            {(uint64_t)C * 2, (uint64_t)NQ * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        CK(launchF16RS128TU(C, true, tri90::smCount(), p, STREAM));
#if LF_WIDE_KV16_PACK
        if (pack16) KV16_WRITTEN = true;
#endif
        return true;
      }
#endif
#if LF_GINW16_RS
      if (C == 384 || (LF_GINW16_RS320 && C == 320 && (!hacc || LF_GINW16_RS320_HACC))) {
        p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)NQ, 1},
                            {(uint64_t)C * 2, (uint64_t)NQ * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        CK(launchF16RS128TU(C, hacc, tri90::smCount(), p, STREAM));
#if LF_WIDE_KV16_PACK && defined(LF_AF3_MAIN_TU)
        if (pack16) KV16_WRITTEN = true;
#endif
        return true;
      }
#endif
#if LF_WIDE_KV16_PACK && defined(LF_AF3_MAIN_TU)
      if (pack16) {
        fprintf(stderr, "ginw90: 16-bit packed KV fell through without RS128 kernel (C=%d hacc=%d)\n", C, (int)hacc);
        lfExit(1);
      }
#endif
      // 32-bit sums: the warpgroups take 128-column blocks in turns. (512 channels under --approx too: ptxas runs the products of
      // ginw90F16K256<512, true> one at a time, C7520, five times this kernel's time)
      if (!hacc || (C == 512 && q8s == 0.f)) {
        p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, {(uint64_t)C, (uint64_t)NQ, 1},
                            {(uint64_t)C * 2, (uint64_t)NQ * C * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        launchF16TurnTU(C, grid, p, STREAM);
        return true;
      }
#endif
      launchF16_256TU(C, grid, hacc, p, STREAM);
      return true;
  }
  flushTout16();                     // (fromTout: the kernel below that takes it writes the triangle itself)
  static LF_TLS std::map<std::pair<const half*, const half*>, PackedW> packed256[2];
    static LF_TLS const bool hook256 = (FORGET_HOOKS.push_back([] { packed256[0].clear(); packed256[1].clear(); }), true);
    (void)hook256;
    const bool k8q8 = qScaleLog2e > 0.f;
    auto& pw = packed256[k8q8][{Wq, Wb}];
    const size_t eQ = (size_t)NQ * C;
    if (!pw.w8) {
      pw.w8 = wpool<uint8_t>(eQ + (size_t)16 * C);
      pw.mx = wpool<unsigned>(2);
      CK(cudaMemsetAsync(pw.mx, 0, 2 * sizeof(unsigned), STREAM));
      CK(cudaMemsetAsync(pw.w8 + eQ, 0, (size_t)16 * C, STREAM));
      launchPackE4TU(Wq, Wb, pw.w8, pw.mx, C, NQ, heads, C, eQ, eQ, k8q8, STREAM);
    }
    Params p{};
    p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pw.w8, {(uint64_t)C, (uint64_t)NQ, 1},
                        {(uint64_t)C, (uint64_t)NQ * C}, {128, 256, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_wb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pw.w8 + eQ, {(uint64_t)C, 16ULL, 1},
                         {(uint64_t)C, (uint64_t)16 * C}, {128, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, {(uint64_t)NQ, wRows, 1},
                        {(uint64_t)NQ * 2, wRows * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    if (k8q8) {
      p.tm_o8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * NQ), wRows, 1},
                           {(uint64_t)(2 * NQ), wRows * 2 * NQ}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    }
    p.pair = reinterpret_cast<const __nv_bfloat16*>(pair);
    p.gamma = lnScale; p.beta = lnOffset; p.qb = gateBias; p.bias = bias;
#if LF_GINW90_BIAS_RES
    p.biasRes = bias && BIAS_RES_MODEL && biasResShape(C, heads);
#endif
    p.mxQBits = pw.mx; p.mxBBits = pw.mx + 1; p.qScaleLog2e = qScaleLog2e; p.vs = vs;
    p.q0 = q0; p.rows = rows; p.wRows = wRows;
    p.n = n; p.heads = heads; p.stride = stride;
    p.tiles = (int)((rows + BM - 1) / BM);
    p.tr = tr; p.swap = swap;
    if (kvPack) {
      const size_t KT = ((size_t)n + 63) / 64, N = (size_t)n;
      // A row chunk (LF_GRID_PACK_CHUNKS): rows [q0/N, +rows/N) launched, the first wRows/N of them storing Q/G/K/V relative
      // to the chunk. The first chunk launches every row for the bias.
      const bool chunk = q0 || rows != N * N || wRows != rows;
      size_t pr0 = 0, Rl = N, Rq = N;
      if (chunk) {
        const size_t wq = wRows;
        bool fused = false;
#if LF_GOUTW_GIN90
        fused = fused || fromRow;
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
        fused = fused || fromTout;
#endif
        if (!packChunkTakes(C, wq) || q0 % N || rows % N || wq % N || ((q0 / N) & 3) || fused) {
          fprintf(stderr, "ginw90: packed keys and values asked for an unsupported part of the pair\n"); lfExit(1);
        }
        pr0 = q0 / N; Rl = rows / N; Rq = wq / N;
      }
      if (!k8q8 || heads * 32 != C) { fprintf(stderr, "ginw90: packed keys and values asked for a part of the pair\n"); lfExit(1); }
      p.kvPack = kvPack;
#if LF_VSMOOTH_WIDE
      p.vBias = vBias16;
#endif
      p.tiles = (int)((Rl * KT + 1) / 2); p.wRows = chunk ? Rq * KT * 64 : (size_t)p.tiles * BM;
      p.pr0 = (unsigned)pr0; p.prHi = (unsigned)(pr0 + Rq); p.packRows = (unsigned)Rl;
      p.tm_o8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, {(uint64_t)(2 * C), N, Rq}, {(uint64_t)(2 * C), N * 2 * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
      p.tm_vt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, kvPack + 8192, {512, 4, (uint64_t)((Rq + 3) / 4) * KT * heads}, {2048, 16384}, {128, 4, 2}, CU_TENSOR_MAP_SWIZZLE_NONE);
    }
    const int sms = tri90::smCount();
    const unsigned grid = (unsigned)std::min(p.tiles, sms);
#if LF_GINW3 && defined(LF_AF3_MAIN_TU)
    // three consumer warpgroups where they were as fast or faster on an H100 SXM: at every length to 320 channels, from
    // 400 tokens at 384 (plus shorter sizes where 3-WG uses no more 64-row slabs per SM than 2-WG: 3*w3 <= 2*w2), from
    // 700 above (448 channels at 400: +5%)
    const int t64 = kvPack ? (int)p.packRows * ((n + 63) / 64) : (int)((rows + 63) / 64);      // (its warpgroups take 64 rows each: three a tile)
    const int t3 = (t64 + 2) / 3;
    const bool wave384 = LF_GINW3_384_WAVE && C == 384 && t64 > 0 && p.tiles > 0 &&
                         3 * ((t3 + sms - 1) / sms) <= 2 * ((p.tiles + sms - 1) / sms);
    if (k8q8 && (wave384 || rows >= (C <= 320 ? (size_t)0 : C == 384 ? (size_t)400 * 400 : (size_t)700 * 700))) {
      p.tm_w = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, pw.w8, {(uint64_t)C, (uint64_t)NQ, 1},
                          {(uint64_t)C, (uint64_t)NQ * C}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#if LF_GINW90_W40K
      auto useW40K = [&] {
        if (!pw.w40k && !capturingNow()) {
          pw.w40k = wpool<uint8_t>(eQ + (size_t)16 * C);
          launchPackW40KTU(pw.w8, pw.w40k, C, NQ, STREAM);
        }
        p.w40k = pw.w40k;
      };
#endif
#if LF_GOUTW_GIN90
      if (fromRow) {
        // PACK writes Q/G through tm_o8, so the unused tm_o can address
        // the BF16 pair. Its second coordinate is fixed along a column.
        const uint64_t z = (uint64_t)C, m = (uint64_t)n;
        constexpr auto sw = CU_TENSOR_MAP_SWIZZLE_128B;
        p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {z, m, m}, {2*z, 2*z*m}, {64, 1, 64}, sw);
        p.rowX = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, fromRow->x, {z, m, m}, {z, z*m}, {128, 1, 64}, sw);
        p.rowW = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, fromRow->w, {z, z, 1}, {z, z*z}, {128, 128, 1}, sw);
        p.rowAlpha = fromRow->alpha;
#if LF_GINW90_W40K && LF_GINW90_W40K_ROW
        if (C == 320 && kvPack) {
          useW40K();
#if (LF_GINW90_ROW3 || LF_GINW90_ROW2_COMPACT) && LF_GINW90_COL_WRES && LF_GOUTW_LN90
          if (p.w40k && n >= 600) {
            p.colWres = getColWres320(fromRow->w);
            if (p.colWres) {
              p.rowX64 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, fromRow->x, {z, m, m}, {z, z*m}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_64B);
            }
          }
#endif
        }
#endif
        lf_stats::ARMED = false; lf_stats::ARMED_N = 0;
#if LF_PAIR_BRIDGE_256
        const unsigned rowGrid = (C == 256) ? (unsigned)std::min(t3, sms) : grid;
        launchE4_RowTU(C, rowGrid, p, STREAM);
#else
        launchE4_RowTU(C, grid, p, STREAM);
#endif
        return true;
      }
#endif
      // Only the COLUMN direction has a producer ahead of it: pairtrack runs pairAttention1 (row,
      // tr=false) and then pairAttention2 (column, tr=true), so the row gout's output is exactly
      // what the column gin normalises. The row gin is fed by the triangle update and has no
      // moments to read. ARMED is the producer's whole-plane verdict for THIS pass, so the width
      // and n must match what it armed; it is cleared on every pass, so one whose producer never
      // ran cannot inherit a previous pass's true.
      p.statsIn = (ginReaderOn(C) && tr && lf_stats::SINK && lf_stats::ARMED &&
                   lf_stats::ARMED_N == (int)n) ? lf_stats::SINK : nullptr;
      // Cleared on BOTH directions, not only after a read. The row-direction consumer runs
      // before the row-direction producer, so clearing here makes the latch exactly one
      // producer/consumer pair long: a column pass reads only what the row producer of its own
      // block armed, even when that producer is bypassed and never reaches its own clear
      // (PLUMB, issue 5 #8111879949).
      lf_stats::ARMED = false; lf_stats::ARMED_N = 0;
      p.statsSwap = p.statsIn && ginSwapRowRequested();
      p.vcnt = p.statsIn ? ginVerifyBuf() : nullptr;
      // Asked for and unavailable is NOT the same as not asked for. Without this the launcher
      // below would pick the plain reader arm on a null counter and the run would still report
      // "mismatches 0", having compared nothing (KITE, issue 5 #8111857578). Stop instead.
      if (p.statsIn && !p.vcnt && ginVerifyRequested()) {
        fprintf(stderr, "ginw90: LF_GIN_VERIFY=1 but the compare counter could not be allocated; refusing to run the unverified arm\n");
        lfExit(1);
      }
#if LF_GINW90_W40K
      if (kvPack && (C == 320 || (C == 448 && LF_GINW90_FAST) || (LF_W40K_384 && C == 384))) useW40K();
      // The first chunk launches n rows for bias. Only [pr0, prHi) is stored.
      if (kvPack && (p.pr0 != 0 || p.prHi != (unsigned)n || p.packRows != (unsigned)n) && !p.w40k) {
        fprintf(stderr, "ginw90: packed row chunk without the W40K weights\n"); lfExit(1);
      }
#if LF_WIDE90_PRUNE_DEAD
      if (kvPack && (C == 320 || (C == 448 && LF_GINW90_FAST)) && !p.w40k) {
        flushTout();
        launchE4_256TU(C, grid, k8q8, true, p, STREAM);
        return true;
      }
#endif
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
      if (fromTout && C == 320 && kvPack && p.w40k && !tr && !p.statsIn) {
        ParamsToutGin ptg{};
        ptg.g = p;
        ptg.mprod = fromTout->mprod;
        ptg.mt2 = fromTout->mt2;
        ptg.mp = fromTout->mp;
        ptg.mwOut = fromTout->mwOut;
        ptg.tGamma = fromTout->tGamma;
        ptg.tBeta = fromTout->tBeta;
        ptg.tMxBits = fromTout->tMxBits;
        ptg.tScA = fromTout->tScA;
        ptg.tSlabs = fromTout->tSlabs;
        launchE4_ToutGinTU(C, (unsigned)std::min(t3, sms), ptg, STREAM);
        return true;
      }
#endif
      flushTout();
      launchE4_ManyTU(C, (unsigned)std::min(t3, sms), kvPack != nullptr, p, STREAM);
      return true;
    }
#endif
    flushTout();
    launchE4_256TU(C, grid, k8q8, true, p, STREAM);
    return true;
}
#endif

} // namespace ginw90
