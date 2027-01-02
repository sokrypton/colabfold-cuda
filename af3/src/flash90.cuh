#pragma once
#include "kshard.h"
#include "vsmooth_wide.h"
#include "vsmooth_b2_rf3.h"
#include "fg2r64_sm12_flags.h"
#include "flash90_kern.cuh"
#include "seer_meta.cuh"
#include "flash90_sp_128.h"
#include "q16bytes.h"
#if LF_Q16_ROW_HI
#include "trim16_mode.h"
#endif
#include "wide_kv16_pack_flags.h"
#include "chai_gin256_flags.h"
#include "hacc.h"
#include "flash90_long.h"

namespace fl90 {

// Sticky overflow guard for FP16-accumulating P*V kernels (both flash90_long and tok90_2x2K).
// Uses a 4-byte device allocation (works identically in split-TU and single-unit builds, zero symbol pinning).
inline LF_TLS bool PV_HACC_OFF = false;
inline LF_TLS bool PV_HACC_HOLD = false;
#ifndef LF_AF2_SP
#define LF_AF2_SP 0
#endif
#if LF_AF2_SP != 0 && LF_FL_SP_SEER != 0
using Af2SpHookFn = uint32_t* (*)(
    void* ctx,
    const void* qPtr, const void* kPtr, const half* bias, int stride, bool biasT,
    int n, int r, int heads,
    bool is8, bool pv8t, bool pv8tPack, bool qPacked, bool qCompact,
    int kT, int kvRg4, int qHp, float qkScale, int itemKind,
    int nr, int stag, cudaStream_t stream, bool pdlUse);
inline LF_TLS Af2SpHookFn AF2_SP_FN = nullptr;
inline LF_TLS void*       AF2_SP_CTX = nullptr;
#endif
// The 16-bit trunk selects both its packed inputs and its kernels per pass. OFF can change on a retry.
inline bool trunkHacc16() { return haccAllowed() && !PV_HACC_OFF && !PV_HACC_HOLD; }
inline LF_TLS bool PV_HACC_USED = false;
inline LF_TLS bool PV8_APPROX = false;
#if LF_FL_SP_128TILE != 0
inline LF_TLS bool SP128_ALLOWED = false;
#endif
// The pair attention's values stored as e4m3 (PV8T, --fp8 --approx, from 577 tokens) refused for a whole program: cf-af2 sets it.
inline LF_TLS bool PV8T_REFUSED = false;
inline LF_TLS bool SEER_JOINT_MODEL = false;  // Set for each model: LF_FL_SEER_JOINT_MODELS. (Not in flash90_kern.cuh: LF_TLS differs in the kernel units.)
#if LF_FL16_SEER_ADAPT != 0
inline LF_TLS int SP_PASS = 0;
inline LF_TLS int SP_NBLKS = 48;
#endif
#if LF_BILINEAR_QK_D32_ANY
inline LF_TLS bool QK32_ATTN = false;
#if LF_CHAI_QK32_SM12
inline LF_TLS bool QK32_COMPACT_WRITTEN = false;
#endif
#endif
#ifndef LF_ROWCOL8
#define LF_ROWCOL8 1
#endif
#if LF_ROWCOL8
inline LF_TLS bool E8_BUF_ONLY = false;      // (LF_ROWCOL8: out buffer is E8-sized (1 B/elem); fail loud before any half writer)
#endif
inline LF_TLS bool PV8_E5_MODEL = false;     // Set for each model, including changes in a long-lived process.
inline LF_TLS int PV8_E5_FROM = 0;           // ...and the token count it starts at (Mol-1: slower below)
#if LF_P2_PV8_E5
inline LF_TLS bool PV8_E5_P2_DENSE = false;
#endif
#ifndef LF_P2_BHINT16
#define LF_P2_BHINT16 0
#endif
#if LF_P2_BHINT16
static_assert(LF_P2_BHINT16 == 1, "LF_P2_BHINT16 must be 0 or 1");
inline LF_TLS bool P2_BHINT16_MODEL = false;
#endif
// The half-precision sums refused for a model whose folds overflow them as a rule: af3.cu sets it.
inline bool PV_HACC_REFUSED = false;
#if LF_FL64_SEER_H8
inline LF_TLS cudaError_t D64_LAST_ERR = cudaSuccess;
inline LF_TLS const char* D64_LAST_WHERE = nullptr;
#endif
inline unsigned*& pvOvfSlot() {
  static LF_TLS unsigned* d = nullptr;
  return d;
}
// Allocation helpers differ in the standalone kernel units. The slots have one identity across units.
static inline unsigned* pvOvfDev() {
  unsigned*& d = pvOvfSlot();
#if LF_FL8_LONG_DIAG
  constexpr size_t bytes = LONG_PV_WORDS * sizeof(unsigned);
#else
  constexpr size_t bytes = sizeof(unsigned);
#endif
  if (!d) {
#if !defined(LF_FLASH90_TU)
    // In --multi no other worker may start capture between the allocation and the initial clear.
    std::lock_guard<std::recursive_mutex> held(CAPTURE_MU);
    CK(keptMalloc(&d, bytes));
    CaptureRelaxed scope;
    if (scope.on) {
      // Initialize once outside the graph. A captured clear would erase earlier overflow on replay.
      cudaStream_t init = nullptr;
      CK(cudaStreamCreateWithFlags(&init, cudaStreamNonBlocking));
      CK(cudaMemsetAsync(d, 0, bytes, init));
      CK(cudaStreamSynchronize(init));
      CK(cudaStreamDestroy(init));
    } else CK(cudaMemset(d, 0, bytes));
#else
    CK(cudaMalloc(&d, bytes));
    CK(cudaMemset(d, 0, bytes));
#endif
  }
  return d;
}
#if LF_FL_SP_PASSES != 0
inline uint32_t*& spBufSlot() {
  static LF_TLS uint32_t* d = nullptr;
  return d;
}
static inline uint32_t* spBufDev() {
  uint32_t*& d = spBufSlot();
#if LF_FL_SP_SEER != 0
  // Deterministic pre-capture scratch: [16 u32 header][itemMask[rg4 * heads * 32]] (1,048,640 B for N <= 2048, H <= 16).
  constexpr size_t bytes = seer::SP_BUF_BYTES;
#if LF_FL_SP_QK
  static_assert(seer::SP_BUF_BYTES >= SP_QK_WORDS * sizeof(uint32_t), "QK selector scratch");
#endif
#elif LF_FL_SP_QK
  constexpr size_t bytes = SP_QK_WORDS * sizeof(uint32_t);
#else
  // Deterministic pre-capture scratch: [16 u32 header][qtMaskG[H * 32]] (2,112 B at H=16; 64 KiB fixed).
  constexpr size_t bytes = (size_t)65536;
#endif
  if (!d) {
#if !defined(LF_FLASH90_TU)
    CK(keptMalloc(&d, bytes));
#else
    CK(cudaMalloc(&d, bytes));
#endif
  }
  return d;
}
#endif
// Internal linkage: approxExpAllowed()/pv8ApproxOn() read TU-local gApprox under LF_FLASH90_TU and lfmath::allow*Approx() in main TUs.
// Keeping them and every plan helper that calls them static inline prevents COMDAT ODR collisions across link orders.
static inline bool approxExpAllowed() {
#if defined(LF_FLASH90_TU)
  return approxOn() && !PV_HACC_OFF && !PV_HACC_HOLD;
#else
  return lfmath::allowLegacyApprox() && !PV_HACC_OFF && !PV_HACC_HOLD;
#endif
}
// Single source of truth for PV_HACC + 4x3 + power-of-two V-scaling (2^-k, default k=5 -> 1/32):
// shared by V-producers (pvHaccVScale) and flash90::runR() dispatch so producer and consumer cannot drift.
struct PvHaccPlan {
  int mode = 0;        // 0=FP32 PV, 1=HACC+EF14, 2=HACC+EF16
  bool use4x3 = false; // true iff 4x3 or 4x4 runs (requires mode==1||2)
  bool use4x4 = false; // true iff 4x4 runs (requires use4x3 && qt1>=9)
  bool useKeepKV = false; // true iff keepKVHaccK runs (resident K+V + PV_HACC + Schraudolph)
  int vScaleK = 0;     // 0=unscaled, >0 => V written as 2^-vScaleK and undone by p.outSc = 2^vScaleK
  float vScale() const { return vScaleK > 0 ? ldexpf(1.f, -vScaleK) : 1.f; }
};
static inline bool pv8ApproxOn() {
#if defined(LF_FLASH90_TU)
  return PV8_APPROX;
#else
  return lfmath::allowApprox();
#endif
}
#if LF_FL_SP_128TILE != 0
static inline bool sp128Allowed() {
#if LF_FL_SP_PASSES == 0
  return false;
#elif defined(LF_FLASH90_TU)
  return SP128_ALLOWED && pv8ApproxOn() && sp128::sp128Enabled();
#elif defined(LF_AF3_MAIN_TU)
  return sparseAllowed() && approxAllowed(2) && lfmath::allowApprox() && sp128::sp128Enabled();
#else
  return false;
#endif
}
#endif
#ifndef LF_FL_LONG_VSCALE
#define LF_FL_LONG_VSCALE 1
#endif
// V is written as 2^-LF_PV_VSCALE_K (WARP: V / 256 with 9.5 of headroom, LF_FL16_4X4_TH, before the running sums are rescaled)
#ifndef LF_PV_VSCALE_K
#define LF_PV_VSCALE_K 5
#endif
static inline int pvHaccVScaleK(int n = 0, int heads = 4, bool fp8Qk = false) {
  static const int kEnv = LF_PV_VSCALE_K;
  int k = kEnv > 0 ? (kEnv > 8 ? 8 : kEnv) : 0;
  if (LF_FL_LONG_VSCALE && k > 0 && n > 2048 && n <= 4096 && pv8ApproxOn()) {
    const int floorK = ((LF_FL_LONG_HEADROOM & 1) && heads == 4 && longPvRoom(n)) ? 7 : 6;
    k = k < floorK ? floorK : k;
  } else if (LF_FL_LONG_VSCALE && (LF_FL_LONG_HEADROOM & 4) && k > 0 && fp8Qk && heads == 4 && longPvRoom(n)) {
    // Plain Q8/K8 keeps V in half. The producer and output inverse share this plan.
    k = k < 7 ? 7 : k;
  }
#if LF_FL_SP_128TILE != 0
  if (LF_FL_LONG_VSCALE && k > 0 && sp128::configuredN(n) && sp128Allowed()) {
    k = k < 7 ? 7 : k;
  }
#endif
  return k;
}
// Hopper, --fp8 --approx, 2049..4096. Try the full grid independently
// of the KV format. V8T normally uses V/16, so its headroom needs its own check.
#ifndef LF_FL8_LONG_CHAIN
#define LF_FL8_LONG_CHAIN 3   // 1 chain only, 2 also pack K8/V16, 3 prefer packed K8/V8T
#endif
static inline bool longChain8(int n) {
  return LF_FL8_LONG_CHAIN > 0 && n > 2048 && n <= 4096 && pv8ApproxOn() &&
         !PV_HACC_OFF && !PV_HACC_HOLD && pvHaccVScaleK(n) >= 6;
}
// Hopper, --no-fp8 --approx, 2049..4096: 16-bit twin of longChain8.
#ifndef LF_FL16_LONG_CHAIN
#define LF_FL16_LONG_CHAIN 1
#endif
static inline bool longChain16(int n) {
  return LF_FL16_LONG_CHAIN > 0 && n > 2048 && n <= 4096 && pv8ApproxOn() &&
         !PV_HACC_OFF && !PV_HACC_HOLD && pvHaccVScaleK(n) >= 6;
}
inline int pv8Level() {
  static const int v = 6;
  return v;
}
inline bool fl8_4x4_400On() {
  static const int v = 1;
  return v != 0;
}
// The pair attention's streamed kernels (4 x 2, 4 x 3, 4 x 4) by length: one rule for the plan, its writers and the dispatch.
// Their windows were the benchmark lengths' (577..640 and 769 up in 8-bit, 577..704 and 769 up in 16-bit), and the lengths between ran
// kernels that hold a head's keys whole (WARP's s8NewRange / s16StreamLo, C158 on, found the same). H100, OpenBind-0's trunk over 11 passes:
//   8-bit, --approx  450..512 -16 to -22%, 528..576 -24 to -27%, 642..768 -26 to -32% (its 4 x 4 form on V^T; 385..448 ran it already)
//   8-bit            450..512 -1 to -6%, 528..576 -8 to -11%, 642..768 -10 to -14%. Below 449: level
//   16-bit           450..512 -5 to -7%, 528..576 -8 to -10%, 720..768 -7 to -10%; 321..448 (4 x 2) -1 to -3% with the same atoms
constexpr int STREAM_MIN8 = 449, STREAM_MIN16 = 321;
constexpr int STREAM_4X4_QT = 8;       // (the 4 x 4 form from this many query tiles: 449 tokens)
#ifndef LF_STREAM_PACK_MIN
#define LF_STREAM_PACK_MIN 577         // (K and V packed four rows a box by the kernels before, from this length)
#endif
#ifndef LF_KEEPKV_TAIL
#define LF_KEEPKV_TAIL 1
#endif
#ifndef LF_STREAM16_288_APPROX
#define LF_STREAM16_288_APPROX 0
#endif
inline bool stream8(int n) { return n >= STREAM_MIN8; }
static inline bool stream16(int n) {
  return n >= STREAM_MIN16 || (LF_STREAM16_288_APPROX && n >= 288 && approxExpAllowed() && pv8ApproxOn());
}
static inline PvHaccPlan pvHaccPlan(int n, int heads, int D, bool k8, bool q8) {
  PvHaccPlan pl{};
  if (D != 32 || heads != 4 || PV_HACC_OFF || PV_HACC_HOLD) return pl;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 114) return pl;
  static const bool s600_4x2 = true;
  static const int fl4x3Env = -1;
  static const bool long4x3On = true;
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 4) return pl;
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU) || defined(LF_TOUT90_TU) || defined(LF_GOUT90_TU)
  static const int keepKvHaccEnv = 1;
  static const int keepKvMinN = 321;
  static const int keepKvMaxN16 = 448;
  static const int keepKvMaxN8 = 448;
  if (keepKvHaccEnv != 0 && (!k8 || q8)) {
    static const bool fl192s400 = true;
    if (k8 && q8 && approxExpAllowed() && fl8_4x4_400On() && fl192s400 && pv8Level() >= 6 && n >= 385 && n <= 448) {
      const int vk = pvHaccVScaleK(n);
      if (vk > 0) {
        pl.mode = 2;
        pl.use4x3 = true;
        pl.use4x4 = true;
        pl.vScaleK = vk;
        return pl;
      }
    }
    const int maxN = k8 ? keepKvMaxN8 : keepKvMaxN16;
    if (n >= keepKvMinN && n <= maxN && (!(k8 ? stream8(n) : stream16(n)) || (!k8 && LF_KEEPKV_TAIL && n >= 385 && n <= 400))) {
      pl.mode = 2;
      pl.useKeepKV = true;
      pl.vScaleK = pvHaccVScaleK(n);
      return pl;
    }
  }
#endif
  if (!k8) {
    if (!stream16(n)) return pl;
    if (sms == 114 && n >= 769 && n <= 784) return pl; // long13Half path
    static const bool lbOn = false;
    if (lbOn && n >= 769 && n <= 832) return pl;       // balancedQueries path
    static const int s16_4x2Env = 1;
    if (s16_4x2Env == 0) return pl;
    const int mode4x3 = 2;
    static const int fl4x3MinQt = 13;
    static const int fl4x4Env = 1;
    static const int fl4x4MinQt = STREAM_4X4_QT;
    const bool want4x4 = (fl4x4Env > 0) && qt1 >= fl4x4MinQt && (fl4x4Env >= 2 || n <= 1400 || long4x3On);
    const bool want4x3 = want4x4 || (fl4x3Env > 0) || (fl4x3Env < 0 && qt1 >= fl4x3MinQt && (n <= 1400 || long4x3On));
    if (want4x3 && (mode4x3 == 1 || mode4x3 == 2)) {
      pl.mode = (fl4x3Env > 0) ? fl4x3Env : mode4x3;
      pl.use4x3 = true;
      pl.vScaleK = pvHaccVScaleK(n);
      pl.use4x4 = want4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
      return pl;
    }
    static const int flHaccEnv16 = 1;
    const bool flHacc = (n <= 2047) && (flHaccEnv16 != 0);
    const int s16Ef = flHacc ? 16 : 14;
    if (flHacc && (s16Ef == 16 || s16Ef == 14)) {
      pl.mode = (s16Ef == 14) ? 1 : 2;
      pl.vScaleK = pvHaccVScaleK(n);
    }
    return pl;
  } else {
    if (!q8) return pl;
    if (!stream8(n)) return pl;
    static const bool s8_4x2Env = true;
    if (!s8_4x2Env) return pl;
    const int mode4x3 = 2;
    static const int fl8_4x4Env = 1;
    static const int fl8_4x4MinQt = STREAM_4X4_QT;
    const bool want8_4x4 = (fl8_4x4Env > 0) && qt1 >= fl8_4x4MinQt && (fl8_4x4Env >= 2 || n <= 1400 || long4x3On);
    const bool want4x3 = want8_4x4 || (fl4x3Env > 0) || (fl4x3Env < 0 && n >= 961 && (n <= 1400 || long4x3On));
    if (want4x3 && (mode4x3 == 1 || mode4x3 == 2)) {
      pl.mode = (fl4x3Env > 0) ? fl4x3Env : mode4x3;
      pl.use4x3 = true;
      pl.vScaleK = pvHaccVScaleK(n, heads, true);
      pl.use4x4 = want8_4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
      return pl;
    }
    static const int flHaccEnv8 = -1;
    const bool flHacc = (n <= 2047) && (flHaccEnv8 >= 0 ? (flHaccEnv8 != 0) : (n > 640));
    const int s8Ef = flHacc ? 16 : 14;
    if (flHacc && (s8Ef == 16 || s8Ef == 14)) {
      pl.mode = (s8Ef == 14) ? 1 : 2;
      pl.vScaleK = pvHaccVScaleK(n, heads, true);
    }
    return pl;
  }
}
inline LF_TLS const uint8_t* V8T_BUF = nullptr;
inline LF_TLS int V8T_L = 0, V8T_T = 0;
inline LF_TLS bool V8T_PACK = false;
inline LF_TLS const uint8_t* KV16_BUF = nullptr;
inline LF_TLS int KV16_L = 0, KV16_T = 0;
inline LF_TLS bool BIAS_T = false;
inline LF_TLS float V_SHIFT = 0.f;
inline LF_TLS const float* V_CORR = nullptr;
// V's constant part, the normalisation offset times V's weight, left out of the e4m3 V and added back to the output in FP32 (#901)
#ifndef LF_VSMOOTH_V8T
#define LF_VSMOOTH_V8T 2      // 1: where --approx already packs V in 8 bits; 2: --fp8 alone packs it too
#endif
inline LF_TLS bool VSMOOTH_MODEL_ON = false;      // (the models whose FoldBench score it was tested on: af3.cu)
static inline bool vsmoothV8tOn() { return VSMOOTH_MODEL_ON && (LF_VSMOOTH_V8T >= 2 || (LF_VSMOOTH_V8T == 1 && pv8ApproxOn())); }
inline LF_TLS bool VSMOOTH_WIDE_MODEL_ON = false;      // (as VSMOOTH_MODEL_ON, for the wide pair models)
static inline bool vsmoothWideOn() {
  if (LF_VSMOOTH_WIDE >= 3) return VSMOOTH_WIDE_MODEL_ON && !pv8ApproxOn();
  return LF_VSMOOTH_WIDE == 2 || (LF_VSMOOTH_WIDE == 1 && pv8ApproxOn());
}
inline LF_TLS bool Q_PACKED = false;
inline LF_TLS bytes16::QueryBytes Q_BYTES = false;      // (q16bytes.h)
#ifndef LF_FL8_QPACKED_961
#define LF_FL8_QPACKED_961 1
#endif
#ifndef LF_FL8_QPACKED_ODD
#define LF_FL8_QPACKED_ODD 0
#endif
static inline bool qPackedOn(int n) {
  const int lo = (LF_FL8_QPACKED_961 && pv8ApproxOn()) ? 961 : 1152;
  if (n < lo || n > 4096) return false;
  if (n & 7) {
#if LF_FL8_QPACKED_ODD && defined(LF_AF3_MAIN_TU) && !defined(LF_FLASH90_TU)
    // Both Q8 writers store [head][row][query][32] without row padding.
    // Extra rows in the last four-row load can cross heads. writeOut4x4
    // excludes them from stores and overflow. Keep --spatt jobs unchanged.
    if (n > 1408 || proc().approx != 2 || sparseAllowed() || SPARSE_PASS) return false;
    return (((n + 63) / 64) & 3) != 1 && (n & 63) > 32;
#else
    return false;
#endif
  }
  if (LF_FL8_QPACKED_961 && n < 1152) {
    const int qt1 = (n + 63) / 64;
    if ((qt1 & 3) == 1) return false;
    const int rem = n & 63;
    if (rem != 0 && rem <= 32) return false;
  }
  return true;
}
#ifndef LF_FL16_QPACKED_576
#define LF_FL16_QPACKED_576 1
#endif
static inline bool q16PackedOn(int n) {
  const int lo = (LF_FL16_QPACKED_576 && pv8ApproxOn()) ? 576 : 1345;
  return lo > 0 && n >= lo && n <= 4096 && (n & 7) == 0;
}
inline int qHintMode() { static const int v = 1; return v; }
inline int qOrderMode() { static const int v = 1; return v; }
inline int bHintMode() { static const int v = 1; return v; }
// AF3_PV8: 0 off, 3 row PV8T, 4 row+col PV8T, 5 row+col PV8T + skip FP16 V stores, 6 (default) packed 16 KiB K8+V8T single-TMA.
static inline bool kv16PackWillConsume(int n, int heads, int D) {
  static const bool on = true;
  if (!on || PV_HACC_OFF || PV_HACC_HOLD) return false;
  if (D != 32 || heads != 4 || n < LF_STREAM_PACK_MIN || (n > 2048 && !longChain16(n))) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, false, false);
  return pl.use4x3 && pl.use4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
}
static inline bool pv8tWillConsume(int n, int heads, int D) {
  if (PV8T_REFUSED) return false;
  const bool ap = pv8ApproxOn() || vsmoothV8tOn();
  if (pv8Level() < 3 || !ap || PV_HACC_OFF || PV_HACC_HOLD) return false;
  const int minN = fl8_4x4_400On() ? 385 : 577;
  if (D != 32 || heads != 4 || n < minN || (n > 2048 && !(LF_FL8_LONG_CHAIN >= 3 && longChain8(n)))) return false;
  static const bool fl192s = true;
  if (!fl192s) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, true, true);
  return pl.use4x3 && pl.use4x4 && pl.mode == 2 && pl.vScaleK > 0;
}
static inline bool kv816PackWillConsume(int n, int heads, int D) {
  static const bool on = true;
  if (!on || PV_HACC_OFF || PV_HACC_HOLD) return false;
  if (D != 32 || heads != 4 || n < LF_STREAM_PACK_MIN || (n > 2048 && !(LF_FL8_LONG_CHAIN >= 2 && longChain8(n)))) return false;
  if (pv8tWillConsume(n, heads, D)) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, true, true);
  return pl.use4x3 && pl.use4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
}
// The gated 8-bit attentions' 4 x 4 kernel (Mol-1, OpenDDE: more than four heads): the V scale its writer must use, 1 where flash90K runs.
static inline float gated4x4VScale(int n, int heads, int D) {
#ifndef LF_GATED_4X4
#define LF_GATED_4X4 1
#endif
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  // (H100: -3 to -7% of a fold at 600 tokens, -7 to -13% at 1,000. OpenDDE's trunk --fp8 --approx -4.5% at 330, -6% at 400, -10% at
  // 448, -17% at 512, --no-fp8 --approx -4, -2, -5, -9%; without --approx +1% at 400 and 448, -9% at 480; behind flash90K at 257 and below.)
  // Never under 321: the kernel takes its query tiles in fours and threes, and five of them (257 to 320 tokens) are neither - rows went
  // unwritten there, and no two folds agreed.
  // (FoldBench, two seeds, three models, from 321 against from 513: share of acceptable +0.12 points [0.00, +0.38] in 8 bits, -0.12
  // [-0.38, 0.00] in 16)
#ifndef LF_GATED_4X4_LO_APPROX
#define LF_GATED_4X4_LO_APPROX 321
#endif
#ifndef LF_GATED_4X4_LO
#define LF_GATED_4X4_LO 449
#endif
  constexpr int LO_APPROX = LF_GATED_4X4_LO_APPROX, LO = LF_GATED_4X4_LO;
  static_assert(LO_APPROX > 5 * BQ && LO > 5 * BQ, "streamRows4x4: one, two or five query tiles have no split into fours and threes");
  const int lo = pv8ApproxOn() ? LO_APPROX : LO;
  if (!LF_GATED_4X4 || D != 32 || heads <= 4 || sms < 114 || n < lo || PV_HACC_OFF || PV_HACC_HOLD) return 1.f;
  // From 2,048 to 4,096 tokens under --approx: values at 2^-6, as the four-headed models' kernel has them there (twice the keys, the same
  // room in a 16-bit sum). OpenDDE's refiner works on two tokens a residue, so this is its last four blocks from 1,025 residues.
#ifndef LF_GATED_4X4_LONG
#define LF_GATED_4X4_LONG 1
#endif
  if (LF_GATED_4X4_LONG && n >= 2048 && n <= 4096 && pvHaccVScaleK(std::max(n, 2049), heads) == 6) return ldexpf(1.f, -6);
#if LF_FL_SP_128TILE != 0
  if (LF_GATED_4X4_LONG && sp128::configuredN(n) && sp128Allowed()) {
    const int vk = pvHaccVScaleK(n, heads);
    if (vk >= 6) return ldexpf(1.f, -vk);
  }
#endif
  if (n > 2047 || pvHaccVScaleK(n, heads) != 5) return 1.f;
  return ldexpf(1.f, -5);
}
// 64-wide heads under --fp8 --approx (Chai-1): whether flash90_d64v8_tu.cu's kernel folds them, so that gin256 packs its keys and
// transposed e4m3 values for it. Asked once, by the writer; the attention follows GATE_OUT.kvPack.
// On: Chai-1 on FoldBench, 150 complexes, six seeds, against the default mode: mean DockQ +0.43 x100 [-0.52, +1.85], share of
// acceptable interfaces +0.85 points [-0.64, +2.86] (FASTER.md). The f16 form below stays off: its share was not held (-0.72 [-2.26, +0.68]).
#ifndef LF_FLASH64_V8T
#define LF_FLASH64_V8T 1
#endif
#ifndef LF_FLASH64_V8T_MIN
#define LF_FLASH64_V8T_MIN 577    // (H100 trunk: +4.0% at 200 tokens, +1.6% at 400, -2.0% at 600, -3.3% at 800)
#endif
// ...and under --approx alone, its f16 form: the scale gin256F16 writes the values at for it, 1 where flash90K runs
#ifndef LF_FLASH64_4X2
#define LF_FLASH64_4X2 0
#endif
// Same-arithmetic Hopper 2Q x 2R overlapped D=64 attention (Chai-1, all 4 modes: 16b, 16b+ap, 8b, 8b+ap; unscaled FP16 V,
// RS-mode Q, wait_group 1 QK/PV overlap, TMA-prefetched gate, coalesced uint4 stores). Off with LF_FL64_2X2=0.
// (outside the kernel units too: af3.cu asks both before it plans sparse passes)
#ifndef LF_FLASH64_PVHACC
#define LF_FLASH64_PVHACC 1
#endif
#ifndef LF_FL64_2X2
#define LF_FL64_2X2 1
#endif
#ifndef LF_FL64_2X2_ROT
#define LF_FL64_2X2_ROT 1
#endif
#if LF_AF2_ONLY_ON
#if LF_FL64_SEER_H8
inline cudaError_t launchStream64x2x2TU(const Params&, bool, bool, int, cudaStream_t, bool) {
  fprintf(stderr, "fl90: D=64 2x2 attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
#else
inline void launchStream64x2x2TU(const Params&, bool, bool, int, cudaStream_t, bool) {
  fprintf(stderr, "fl90: D=64 2x2 attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
#endif
#elif LF_FL64_SEER_H8
cudaError_t launchStream64x2x2TU(const Params& p, bool f8, bool haccq, int sms, cudaStream_t stream, bool usePdl);
#else
void launchStream64x2x2TU(const Params& p, bool f8, bool haccq, int sms, cudaStream_t stream, bool usePdl);
#endif
static inline float pvHaccVScale(int n, int heads, int D, bool k8, bool q8) {
  return pvHaccPlan(n, heads, D, k8, q8).vScale();
}
static inline bool q16ShortWillConsume(int n, int heads, int D) {
#if !defined(LF_BUILD_NO_H90_ATTN) && LF_Q8O8_16_FULL && LF_KEEPKV_TAIL && (defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU) || defined(LF_TOUT90_TU) || defined(LF_GOUT90_TU))
  if (n < 385 || n > 400 || D != 32 || heads != 4) return false;
  if (!bytes16::FULL || !bytes16::active() || !approxExpAllowed() || PV_HACC_OFF || PV_HACC_HOLD) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms != 132) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, false, false);
  return pl.useKeepKV && pl.vScaleK >= 4 && q6FoldBytesReadyTU(STREAM);
#else
  (void)n; (void)heads; (void)D;
  return false;
#endif
}
static inline bool q16PreWant(int n, int heads, int D, bool k8) {
  static const bool on = true;
  if (!on || k8 || D != 32 || heads != 4) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, false, false);
  return pl.use4x4 && pl.mode == 2 && (pl.vScaleK > 0 || n <= 1400);
}
static inline void checkPvHaccScale(float outSc, int n) {
  const int vsk = pvHaccVScaleK(n);
  if (vsk > 0 && GATE_OUT.in && outSc == 1.f) {
    fprintf(stderr, "flash90: PV_HACC ran on unscaled V while AF3_FL_PV_VSCALE_K=%d (n=%d)\n", vsk, n);
    lfExit(1);
  }
}
// Exact CTA item count for Hopper 4x3 / 4x2 pair attention at n > 1400 (0 if ineligible).
static inline int rowItems(int n, int rows, int heads, bool k8, bool q8) {
  if (heads != 4 || rows <= 0 || n <= 1400) return 0;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 114) return 0;
  if (!k8) {
    static const int s16_4x2Env = 1;
    if (s16_4x2Env == 0) return 0;
  } else {
    static const bool s8_4x2Env = true;
    if (!q8 || !s8_4x2Env) return 0;
  }
  const int qt1 = (n + BQ - 1) / BQ;
  if (qt1 < 4) return 0;
  const PvHaccPlan pl = pvHaccPlan(n, heads, 32, k8, q8);
  const int qtp = pl.use4x4 ? ((qt1 + 3) / 4) : (pl.use4x3 ? ((qt1 + 2) / 3) : ((qt1 + 1) / 2));
  return ((rows + 3) / 4) * heads * qtp;
}


// (the H100A agent's shortened last key tile - 1 to 16 live keys on m64n16k32 - where it was measured: its H100 PCIe's 114 SMs,
// and a GH200's 132. AF3_FLASH_TAIL=0 / 1 forces it off / on)
static inline bool shortTail(int sms) {
  static const int forced = -1;
  return forced >= 0 ? forced != 0 : (sms == 114 || sms == 132);
}
#if defined(LF_FLASH90_TU)
[[noreturn]] void failLong4xDomain(const char* name, int n, int rows, int heads);
#elif defined(LF_FLASH90_LINKED)
#if LF_OWN(0) && LF_KSHARD_HALF1
[[noreturn]] void failLong4xDomain(const char* name, int n, int rows, int heads) {
  const std::string msg = std::string("flash90: ") + name + " item-index domain overflow (n=" +
                          std::to_string(n) + ", rows=" + std::to_string(rows) + ", heads=" + std::to_string(heads) + ")";
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(STREAM, &st) != cudaSuccess || st != cudaStreamCaptureStatusNone) {
    fprintf(stderr, "%s\n", msg.c_str());
    lfExit(1);
  }
  lfFailJob(msg);
}
#else
[[noreturn]] void failLong4xDomain(const char* name, int n, int rows, int heads);
#endif
#endif
#if LF_FL_SP_128TILE != 0
#if defined(LF_FLASH90_TU)
[[noreturn]] void failSp128Launch(cudaError_t err, const char* stage);
#elif defined(LF_FLASH90_LINKED)
#if LF_OWN(0) && LF_KSHARD_HALF1
[[noreturn]] void failSp128Launch(cudaError_t err, const char* stage) {
  if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
  lfFailJob(std::string("flash90 sp128: ") + (stage ? stage : "launch") + " failed: " + cudaGetErrorString(err));
}
#else
[[noreturn]] void failSp128Launch(cudaError_t err, const char* stage);
#endif
#else
[[noreturn]] inline void failSp128Launch(cudaError_t err, const char* stage) {
  if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
  lfFailJob(std::string("flash90 sp128: ") + (stage ? stage : "launch") + " failed: " + cudaGetErrorString(err));
}
#endif
#endif

#ifndef LF_NO_FLASH90
#define LF_NO_FLASH90 0
#endif
#if LF_NO_FLASH90 != 0 && LF_NO_FLASH90 != 1
#error "LF_NO_FLASH90 must be 0 or 1"
#endif

#if (defined(LF_BUILD_NO_H90_ATTN) && defined(LF_FLASH90_LINKED)) || \
    (defined(LF_EF2_MAIN_TU) && LF_EF2_ONLY && !defined(LF_FLASH90_TU) && !defined(LF_FLASH90_LINKED)) || \
    (LF_NO_FLASH90 && !defined(LF_FLASH90_TU) && !defined(LF_FLASH90_LINKED))
// No grid attention in ESMFold2's trunk or MSA. The denoiser passes at most five rows
// (sampler.cuh, sampleBatch), below use()'s 64. Keep the separate D=48 tok90 kernels.
// ESM-C's D=64, even for many chains, uses flashGrid2RRun on Hopper: esmcFlash2R()
// asks for 41,984 bytes, less than the fallback's 55,808. Keep the entry points loud.
[[noreturn]] inline void unexpectedFlash90Grid(int d, int n, size_t rows) {
#if defined(LF_BUILD_NO_H90_ATTN)
  fprintf(stderr, "flash90: Hopper grid requested without an sm_90a image (D=%d, n=%d, rows=%zu)\n", d, n, rows);
#elif LF_NO_FLASH90
  fprintf(stderr, "flash90: unexpected flash90 grid (D=%d, n=%d, rows=%zu) with LF_NO_FLASH90=1. Rebuild with --define=LF_NO_FLASH90=0\n", d, n, rows);
#else
  fprintf(stderr, "cf-ef2: unexpected flash90 grid (D=%d, n=%d, rows=%zu). Rebuild with --define=LF_EF2_ONLY=0\n", d, n, rows);
#endif
  lfExit(1);
}
template <class OT, int D = 32>
inline void run(const half*, const half*, int, OT*, int n, int, size_t rows, float, const float*, size_t, size_t) {
  unexpectedFlash90Grid(D, n, rows);
}
template <class OT>
inline void runStrided(const half*, const half*, int, OT*, int n, int, size_t rows, float, size_t, size_t, size_t, size_t) {
  unexpectedFlash90Grid(32, n, rows);
}
template <int D>
inline void runGated8(const half*, const half*, int, uint8_t*, int n, int, size_t rows, float, size_t, size_t, float) {
  unexpectedFlash90Grid(D, n, rows);
}
#elif !defined(LF_FLASH90_LINKED)
// Above the resident bias limit (833..1400 tokens on 114 SMs, H100A 82bbbee / d378f349), share one streamed
// bias tile over four rows with 16- or 32-key tail trimming and optional 6-stage panel prefix.
template <bool GATED, int LAST, int PREFIX = 0>
inline void streamRows8(const Params& p, int sms) {
  constexpr int stages = PREFIX ? 6 : (GATED ? 4 : 5);
  constexpr int cap = PREFIX ? PREFIX : 8;
  static_assert(!PREFIX || !GATED);
  using OT = std::conditional_t<GATED, uint8_t, half>;
  using Layout = RBLay<4, stages, 32, true, false, true, false, GATED, cap, 0, false, false, false, false, (int)sizeof(OT)>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamRows8 smem");
  constexpr bool usePeaks = (!GATED && (LAST == 32 || LAST == 48));
  auto kernel = flash90K<4, stages, FlOut<OT>, 1, 32, true, false, true, false, false, GATED, LAST < BK, cap, false, 0, LAST, false, false, false, false, false, usePeaks, 0>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
// Pair adjacent query tiles over two rows and give four rows to the singleton odd tile (H100A 0a86c84 / ddd922a; OPUS 777ded7 CL2).
template <bool E8, int TILES, int LAST = 16>
inline void mixedQueries(const Params& p) {
  constexpr bool fits4 = TILES != 11 && RBLay<4, 4, 32, E8, false, E8, true, false, 2 * TILES, 0, !E8, false, false, true, 2, LAST>::BYTES <= 232448;
  constexpr int stages = TILES == 11 ? 2 : (fits4 ? 4 : 3);
  using Layout = RBLay<4, stages, 32, E8, false, E8, true, false, 2 * TILES, 0, !E8, false, false, true, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 mixedQueries smem");
  auto kernel = flash90K<4, stages, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, 0, LAST, !E8, false, false, true, false>;
  if constexpr (stages == 4) {
    const int expFmaRun = approxExpAllowed() ? 2 : 0;
    auto launchCl2 = [&](auto peaksTag, auto expTag) -> bool {
      constexpr bool usePeaks = decltype(peaksTag)::value;
      constexpr int expFma = decltype(expTag)::value;
      auto kCl2 = flash90K<4, stages, half, 1, 32, E8, false, E8, true, false, false, LAST < BK, 2 * TILES, false, 0, LAST, !E8, false, false, true, true, usePeaks, expFma>;
      static LF_TLS int cl2Ok = -1;
      if (cl2Ok < 0) {
        int dev = 0, clSup = 0; CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&clSup, cudaDevAttrClusterLaunch, dev));
        cl2Ok = 0;
        if (clSup) {
          CK(cudaFuncSetAttribute(kCl2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
          cudaLaunchConfig_t ocfg{};
          ocfg.gridDim = dim3(112u); ocfg.blockDim = dim3(Layout::THREADS);
          ocfg.dynamicSmemBytes = Layout::BYTES; ocfg.stream = STREAM;
          cudaLaunchAttribute oa[1]{};
          oa[0].id = cudaLaunchAttributeClusterDimension;
          oa[0].val.clusterDim.x = 2; oa[0].val.clusterDim.y = 1; oa[0].val.clusterDim.z = 1;
          ocfg.attrs = oa; ocfg.numAttrs = 1;
          int active = 0;
          if (cudaOccupancyMaxActiveClusters(&active, kCl2, &ocfg) == cudaSuccess && active >= 56)
            cl2Ok = 1;
        }
      }
      if (cl2Ok != 1) return false;
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(112u); cfg.blockDim = dim3(Layout::THREADS);
      cfg.dynamicSmemBytes = Layout::BYTES; cfg.stream = STREAM;
      cudaLaunchAttribute at[2]{};
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
      at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at[1].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = at;
      cfg.numAttrs = (trunkPdlMask() & (1 << 3)) ? 2 : 1;
      CK(cudaLaunchKernelEx(&cfg, kCl2, p));
      return true;
    };
    auto dispatchExp = [&](auto peaksTag) -> bool {
      if constexpr (decltype(peaksTag)::value) {
        if (expFmaRun >= 2) return launchCl2(peaksTag, std::integral_constant<int, 2>{});
      }
      return launchCl2(peaksTag, std::integral_constant<int, 0>{});
    };
    if constexpr ((TILES >= 7 || TILES == 5) && LAST == 16) {
      if (dispatchExp(std::true_type{})) return;
    } else {
      if (launchCl2(std::false_type{}, std::integral_constant<int, 0>{})) return;
    }
  }
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3(112u), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
template <bool E8, class OT, int TILES>
inline bool mixedQueriesGated(const Params& p, int sms) {
  constexpr int NST = (E8 || TILES < 9) ? 4 : 3;
  constexpr bool PEAKS = (TILES >= 7);
  using Layout = RBLay<4, NST, 32, E8, false, E8, true, E8, 2 * TILES, 0, false, false, false, true, (int)sizeof(OT), 16>;
  static_assert(Layout::BYTES <= 232448, "flash90 mixedQueriesGated smem");
  const int pairGroups = (TILES >> 1) * p.heads;
  const int singGroups = p.heads;
  if (pairGroups + singGroups > sms) return false;
  const int rg2 = (p.rows + 1) / 2, rg4 = (p.rows + 3) / 4;
  const long long nP = (long long)pairGroups * rg2;
  const long long nS = (long long)singGroups * rg4;
  const int pairedCTAs = std::max(pairGroups, std::min(sms - singGroups,
      (int)((sms * nP * 100 + (nP * 100 + nS * 115) / 2) / (nP * 100 + nS * 115))));
  const int singCTAs = sms - pairedCTAs;
  if (rg2 < pairedCTAs / pairGroups || rg4 < singCTAs / singGroups) return false;
  Params q = p;
  q.items = pairedCTAs;
  auto kernel = flash90K<4, NST, FlOut<OT>, 1, 32, E8, false, E8, true, false, E8, true, 2 * TILES, false, 0, 16, false, false, false, true, false, PEAKS, 0>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, q);
  return true;
}
template <bool E8>
inline void oddQueries(const Params& p, int tiles) {
  const int last = (p.n - 1) % BK + 1;
  if (last > 48) mixedQueries<E8, 9, BK>(p);
  else if (last > 32) mixedQueries<E8, 9, 48>(p);
  else if (last > 16) mixedQueries<E8, 9, 32>(p);
  else if (tiles == 5) mixedQueries<E8, 5>(p);
  else {
    // oddQueries<false> sits under !(n <= 576 && stream16(n)) (n >= 321), so tiles in {7, 9} is unreachable;
    // oddQueries<true> sits under !(n <= 576 && stream8(n)) (n >= 449), so tiles == 9 is unreachable.
    if constexpr (E8) {
      if (tiles == 7) { mixedQueries<true, 7>(p); return; }
      fprintf(stderr, "flash90: unreachable oddQueries<true> (n=%d, tiles=%d)\n", p.n, tiles);
      lfExit(1);
    } else {
      fprintf(stderr, "flash90: unreachable oddQueries<false> (n=%d, tiles=%d)\n", p.n, tiles);
      lfExit(1);
    }
  }
}
// Resident bias for 769..832 (13 half tiles) and 833..896 (14 E4M3 tiles) on 114 SMs (H100A 04f2748 / 115d4ef6).
template <bool E8, int LAST, int TILES = E8 ? 14 : 13>
inline void longBias(const Params& p, int sms) {
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, TILES, 0, !E8, false, true, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 longBias smem");
  constexpr bool usePeaks = (TILES == 13 && LAST == 16);
  static const int expFmaEnv = 2;
  const int expFmaRun = approxExpAllowed() ? expFmaEnv : 0;
  auto goLong = [&](auto expTag) {
    constexpr int expFma = decltype(expTag)::value;
    auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, LAST < BK, TILES, false, 0, LAST, !E8, false, true, false, false, usePeaks, expFma>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if constexpr (usePeaks) {
    if (expFmaRun >= 2) goLong(std::integral_constant<int, 2>{});
    else if (expFmaRun == 1) goLong(std::integral_constant<int, 1>{});
    else goLong(std::integral_constant<int, 0>{});
  } else {
    goLong(std::integral_constant<int, 0>{});
  }
}
// OPUS f2c31a65 / ca76ec26: 2Q resident bias for 577..640 (10 tiles, L=600) in 16-bit (NST=3, MED4D) & 8-bit (NST=4).
template <bool E8, int LAST>
inline void medBias2Q(const Params& p, int sms) {
  constexpr int NST_M = E8 ? 4 : 3;
  static const int s16Ef = 14;
  static const int s8Ef  = 14;
  const int ef = approxExpAllowed() ? (E8 ? s8Ef : s16Ef) : 0;
  auto go = [&](auto efTag) {
    constexpr int EF = decltype(efTag)::value;
    using Layout = RBLay<4, NST_M, 32, E8, true, E8, true, false, 10, 0, !E8, false, true, false, 2, LAST>;
    static_assert(Layout::BYTES <= 232448, "flash90 medBias2Q smem");
    auto kernel = flash90K<4, NST_M, half, 1, 32, E8, true, E8, true, true, false, LAST < BK, 10, false, 0, LAST, !E8, false, true, false, false, true, EF>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)sms), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if (ef == 14) go(std::integral_constant<int, 14>{});
  else if (ef == 6) go(std::integral_constant<int, 6>{});
  else go(std::integral_constant<int, 0>{});
}
// 2Q resident bias for 193..256 (4 tiles, L=200): 16-bit (NO_GATE) & 8-bit (K8/Q8), NST=4, QSLOTS=2, PIPE, PEAKS, PRE_MASK, PDL.
#ifndef LF_SHORT200_HACC
#define LF_SHORT200_HACC 1
#endif
template <bool E8, int LAST>
inline void shortBias200(const Params& p, unsigned blocks) {
  using Layout = RBLay<4, 4, 32, E8, true, E8, true, false, 4, 0, !E8, false, false, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 shortBias200 smem");
  Params q = p;
#ifdef LF_D32_PVOVF
  q.pvOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
  if (q.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { q.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
  auto go = [&](auto efTag) {
    auto kernel = flash90K<4, 4, half, 1, 32, E8, true, E8, true, false, false, LAST < BK, 4, false, 0, LAST, !E8, false, false, false, false, true, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, q);
  };
  if (LF_SHORT200_HACC && q.approx && q.pvOvf) { go(std::integral_constant<int, 24>{}); return; }
  if constexpr (!E8) {
    if (q.approx) {
#if LF_SHORT200_HACC
      // Unreachable: tu_run32 and the single-TU path always supply non-null pvOvf when q.approx is true
      // (runStrided forbids GATE_OUT.in and cannot reach shortBias200).
      fprintf(stderr, "flash90: unreachable shortBias200 approx without pvOvf (n=%d)\n", q.n);
      lfExit(1);
#else
      go(std::integral_constant<int, 17>{});
      return;
#endif
    }
  }
  go(std::integral_constant<int, 0>{});
}
// OPUS ca76ec26 / 30143ced: Template-stack D=16 R=4 rows x TQ=2 query tiles (4D grouped K+V TMA, register Q/G, NST=4, QSLOTS=2, 198,752 B, EF14).
template <int LAST, int EXP_FMA = 0>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x2K(const __grid_constant__ Params p)
#if LF_OWN(2)
{
#if LF_FL90
  constexpr int D = 16, NST = 4, QSLOTS = 2;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 2 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_PAIR = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_PAIR;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_D16_4x2K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    for (int s = 0; s < QSLOTS; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto itemAt = [&](int k, int& q0, int& row0, int& h) -> bool {
    const int item = (int)blockIdx.x + k * (int)gridDim.x;
    if (item >= p.items) return false;
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    q0 = (rem - h * qtp) * (2 * BQ);
    row0 = rg * 4;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      auto issueQ = [&](int kk) {
        int q0, row0, h;
        if (!itemAt(kk, q0, row0, h)) return;
        const int qs = kk & 1;
        if (kk >= QSLOTS) barWait(qEmpty + qs, ((uint32_t)(kk >> 1) - 1u) & 1u);
        const uint32_t dst = su(smem) + O_Q + (uint32_t)qs * Q_PAIR;
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
        barExpect(qFull + qs, Q_PAIR);
        tma3(dst + 0 * Q_TILE, &p.mq8, qFull + qs, h * D,          q0, row0);
        tma3(dst + 1 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q0, row0);
        tma3(dst + 2 * Q_TILE, &p.mq8, qFull + qs, h * D,          q1, row0);
        tma3(dst + 3 * Q_TILE, &p.mq8, qFull + qs, 3 * Wd + h * D, q1, row0);
      };
      issueQ(0);
      uint32_t u = 0;
      int q0, row0, h;
      for (int k = 0; itemAt(k, q0, row0, h); ++k) {
        issueQ(k + 1);
        const int q1 = (q0 + BQ < n) ? (q0 + BQ) : q0;
#pragma unroll 1
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = (int)(u & 3u);
          if (u >= NST) barWait(empty + s, ((u >> 2) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, STG);
          tma3(st,          &p.mb, full + s, t * BK, q0, h);
          tma3(st + BIAS_B, &p.mb, full + s, t * BK, q1, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 2 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(2 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  uint32_t u = 0;
  int q0, row0, h;
  for (int k = 0; itemAt(k, q0, row0, h); ++k) {
    const int qSlot = k & 1;
    barWait(qFull + qSlot, (uint32_t)(k >> 1) & 1u);
    const uint32_t qSlotOff = O_Q + (uint32_t)qSlot * Q_PAIR + (uint32_t)wg * 2048u;
    const half* Q0s = reinterpret_cast<const half*>(smem + qSlotOff + 0 * Q_TILE);
    const half* G0s = reinterpret_cast<const half*>(smem + qSlotOff + 1 * Q_TILE);
    const half* Q1s = reinterpret_cast<const half*>(smem + qSlotOff + 2 * Q_TILE);
    const half* G1s = reinterpret_cast<const half*>(smem + qSlotOff + 3 * Q_TILE);
    auto q2 = [&](const half* Qp, int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qp + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa0[4], qa1[4], ga0[2], gb0[2], ga1[2], gb1[2];
    qa0[0] = q2(Q0s, ql, qe);     qa0[1] = q2(Q0s, ql + 8, qe);
    qa0[2] = q2(Q0s, ql, qe + 8); qa0[3] = q2(Q0s, ql + 8, qe + 8);
    qa1[0] = q2(Q1s, ql, qe);     qa1[1] = q2(Q1s, ql + 8, qe);
    qa1[2] = q2(Q1s, ql, qe + 8); qa1[3] = q2(Q1s, ql + 8, qe + 8);
    if (!p.noGate) {
#pragma unroll
      for (int et = 0; et < 2; ++et) {
        const int e = et * 8 + qe;
        ga0[et] = *reinterpret_cast<const uint32_t*>(G0s + ql * D + e);
        gb0[et] = *reinterpret_cast<const uint32_t*>(G0s + (ql + 8) * D + e);
        ga1[et] = *reinterpret_cast<const uint32_t*>(G1s + ql * D + e);
        gb1[et] = *reinterpret_cast<const uint32_t*>(G1s + (ql + 8) * D + e);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty + qSlot);
    float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {};
    __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
    __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
    uint32_t bFold0 = 0u, bFold1 = 0u;
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      const uint32_t* qa = tq == 0 ? qa0 : qa1;
      if constexpr (N == 16) mmaSTail(reinterpret_cast<uint32_t(&)[4]>(S), qa, kd);
      else if constexpr (N == 32) mmaSHalf(reinterpret_cast<uint32_t(&)[8]>(S), qa, kd);
      else if constexpr (N == 48) mmaS48(reinterpret_cast<uint32_t(&)[12]>(S), qa, kd);
      else mmaS(S, qa, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], float (&o)[8], float (&l)[4],
                         __half2& peaks, __half2& threshold, uint32_t& bFold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      constexpr bool FOLD2 = (EXP_FMA == 19);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (FOLD2) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else                 { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      const bool trig = FOLD2
          ? (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold))))
          : (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold))));
      if (trig) {
        __half2 both = FOLD2 ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                             : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = FOLD2 ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = FOLD2 ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = FOLD2 ? __hmax2_nan(both, peaks) : __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (FOLD2) {
          if (!(nf.x <= 65472.f && nf.y <= 65472.f) && p.pvOvf) atomicExch(p.pvOvf, 1u);
        }
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        }
        constexpr float TH = FOLD2 ? 7.f : 8.f;
        threshold = __halves2half2(__float2half_rd(nf.x + TH), __float2half_rd(nf.y + TH));
        peaks = both;
        if constexpr (FOLD2) bFold = foldB192s(asU32(peaks));
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t bf0 = FOLD2 ? __byte_perm(bFold, bFold, 0x1010) : 0u;
      const uint32_t bf1 = FOLD2 ? __byte_perm(bFold, bFold, 0x3232) : 0u;
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceF(o); fenceF(l);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        if constexpr (FOLD2) {
          S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], bf0);
          S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], bf0);
          S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], bf1);
          S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], bf1);
        } else {
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
          S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
          S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
          S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        }
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16(l, o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    uint32_t carry[16], next[16];
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    int curS = (int)(u & 3u);
    uint32_t curPh = (u >> 2) & 1u;
    loadQK_Q(0, 0, curS, curPh, carry, W64, std::false_type{});
    wgWait0();
    fenceR(carry);
    auto runStep = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
      softmaxPV(curS, carry, o0, l0, peaks0, thresh0, bFold0, firstTag, curW);
      loadQK_Q(1, t, curS, curPh, next, curW, curLast);
      wgWait0();
      fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
      softmaxPV(curS, next, o1, l1, peaks1, thresh1, bFold1, firstTag, curW);
      if constexpr (decltype(hasNext)::value) {
        const int nxtS = (curS + 1) & 3;
        const uint32_t nxtPh = curPh ^ (uint32_t)(nxtS == 0);
        loadQK_Q(0, t + 1, nxtS, nxtPh, carry, nxtW, nxtLast);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fenceR(next); fenceF(o1); fenceF(l1);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
        wgWait0();
        fenceR(carry);
        curS = nxtS; curPh = nxtPh;
      } else {
        wgWait0();
        fenceR(next); fenceF(o1); fenceF(l1);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
      }
    };
    runStep(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    ++u;
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t, ++u)
      runStep(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
    runStep(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{});
    ++u;
    runStep(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{});
    ++u;
    const bool live = row0 + wg < p.rows;
    auto writeOut = [&](int qOff, const float (&o)[8], const float (&l)[4], const uint32_t (&ga)[2], const uint32_t (&gb)[2]) {
      const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const int pos = 4 * et + 2 * side;
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(o[pos] * inv, o[pos + 1] * inv));
          } else {
            const float2 gv = __half22float2(asH2(side ? gb[et] : ga[et]));
            r[et] = asU32(__floats2half2_rn(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y)));
          }
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
    };
    writeOut(q0,      o0, l0, ga0, gb0);
    writeOut(q0 + BQ, o1, l1, ga1, gb1);
  }
#endif
}
#else
;
#endif
template <int LAST, int EXP_FMA = 0>
__global__ void __launch_bounds__(640, 1) streamRows16_D16_4x4K(const __grid_constant__ Params p)
#if LF_OWN2(4, 8)
{
#if LF_FL90
  constexpr int D = 16, NST = 3;
  constexpr int KV_ROW = BK * D * 4;
  constexpr int STG = 4 * BIAS_B + 4 * KV_ROW;
  constexpr int Q_TILE = 4 * BQ * D * 2;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_G = O_Q + Q_QUAD;
  constexpr int O_BARS = O_G + Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2) * 8;
  static_assert(TOTAL_B <= 232448, "streamRows16_D16_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK;
  const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp, nTrip = qtp - nQuad;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = 0x3c003c00u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int G = (int)gridDim.x;
  const int rotMode = (nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip) -> bool {
    const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
    const int item = b + k * G;
    if (item >= p.items) return false;
    const int rg = item / (heads * qtp), rem = item - rg * (heads * qtp);
    h = rem / qtp;
    const int qi = rem - h * qtp;
    row0 = rg * 4;
    isTrip = (qi >= nQuad);
    q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
    return true;
  };
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip;
      const uint32_t qDst = su(smem) + O_Q, gDst = su(smem) + O_G;
      for (int k = 0; itemAt(k, q0, row0, h, isTrip); ++k) {
        const uint32_t stgBytes = isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG;
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) barWait(empty + s, ((u / NST) - 1u) & 1u);
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          tma3(st,              &p.mb, full + s, t * BK, q0,          h);
          tma3(st + BIAS_B,     &p.mb, full + s, t * BK, q0 + BQ,     h);
          tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, q0 + 2 * BQ, h);
          if (!isTrip) tma3(st + 3 * BIAS_B, &p.mb, full + s, t * BK, q0 + 3 * BQ, h);
          asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
                       :: "r"(st + 4 * BIAS_B), "l"(&p.mk8), "r"(su(full + s)),
                          "r"(h * D), "r"(t * BK), "r"(1), "r"(row0) : "memory");
          ++u;
        };
        const int tStart = (k > 0) ? 1 : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        if (k > 0) barWait(qEmpty, (uint32_t)((k - 1) & 1));
        const uint32_t qCnt = isTrip ? 3u : 4u;
        barExpect(qFull, qCnt * (uint32_t)Q_TILE * (p.noGate ? 1u : 2u));
        tma3(qDst,              &p.mq, qFull, h * D, q0,          row0);
        tma3(qDst + Q_TILE,     &p.mq, qFull, h * D, q0 + BQ,     row0);
        tma3(qDst + 2 * Q_TILE, &p.mq, qFull, h * D, q0 + 2 * BQ, row0);
        if (!isTrip) tma3(qDst + 3 * Q_TILE, &p.mq, qFull, h * D, q0 + 3 * BQ, row0);
        if (!p.noGate) {
          tma3(gDst,              &p.mg, qFull, 3 * Wd + h * D, q0,          row0);
          tma3(gDst + Q_TILE,     &p.mg, qFull, 3 * Wd + h * D, q0 + BQ,     row0);
          tma3(gDst + 2 * Q_TILE, &p.mg, qFull, 3 * Wd + h * D, q0 + 2 * BQ, row0);
          if (!isTrip) tma3(gDst + 3 * Q_TILE, &p.mg, qFull, 3 * Wd + h * D, q0 + 3 * BQ, row0);
        }
#pragma unroll 1
        for (int t = tStart; t < tiles; ++t) issueKV(t);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ql = warp * 16 + g, qe = tig * 2;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
  const uint32_t smBase = su(smem);
  const uint32_t bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase1 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase2 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t bBase3 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
  const uint32_t q0Off = O_Q + (uint32_t)wg * 2048u;
  const uint32_t g0Off = O_G + (uint32_t)wg * 2048u;
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + q0Off, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
  const uint64_t qd0 = desc32(q0Addr), qd1 = desc32(q1Addr), qd2 = desc32(q2Addr), qd3 = desc32(q3Addr);
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(4 * BIAS_B + wg * KV_ROW), 0);
  const uint32_t v0Stage = k0Stage + 2048u;
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  constexpr uint64_t KD32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  uint32_t u = 0;
  int q0, row0, h; bool isTrip;
  for (int k = 0; itemAt(k, q0, row0, h, isTrip); ++k) {
    barWait(qFull, (uint32_t)(k & 1));
    auto scaleQTile = [&](uint32_t byteOff) __attribute__((always_inline)) {
      const int tidWg = tid & 127, r = tidWg >> 1, c16 = tidWg & 1;
      const int col = (c16 ^ ((r >> 2) & 1)) * 8;
      uint4 v = reinterpret_cast<const uint4*>(smem + byteOff)[tidWg];
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (p.qBias) { f.x += p.qBias[h * D + col + 2 * j]; f.y += p.qBias[h * D + col + 2 * j + 1]; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      reinterpret_cast<uint4*>(smem + byteOff)[tidWg] = v;
    };
    scaleQTile(q0Off);
    scaleQTile(q0Off + Q_TILE);
    scaleQTile(q0Off + 2u * Q_TILE);
    if (!isTrip) scaleQTile(q0Off + 3u * Q_TILE);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    auto loadQK_Q = [&](int tq, int t, int s, uint32_t ph, uint64_t qd, uint32_t (&S)[16], auto widthTag, auto lastTag) {
      constexpr int N = decltype(widthTag)::value;
      constexpr bool IS_LAST = decltype(lastTag)::value;
      if (tq == 0) barWait(full + s, ph);
      const uint32_t bStg = (uint32_t)s * STG + (uint32_t)tq * BIAS_B;
      auto loadB = [&](int off, uint32_t addr) {
        uint32_t r4[4]; ldsm4x(r4, addr);
        S[off] = r4[0]; S[off + 1] = r4[1]; S[off + 2] = r4[2]; S[off + 3] = r4[3];
      };
      loadB(0, bBase0 + bStg);
      if constexpr (N >= 32) loadB(4, bBase1 + bStg);
      if constexpr (N >= 48) loadB(8, bBase2 + bStg);
      if constexpr (N >= 64) loadB(12, bBase3 + bStg);
      if constexpr (IS_LAST) {
        const int baseJ = t * BK + 2 * tig;
#pragma unroll
        for (int nb = N / 8 - 2; nb < N / 8; ++nb) {
          const int j = baseJ + nb * 8;
          if (j + 1 >= n) {
            if (j >= n) { S[2 * nb] = 0xfc00fc00u; S[2 * nb + 1] = 0xfc00fc00u; }
            else { S[2 * nb] = (S[2 * nb] & 0xffffu) | 0xfc000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xffffu) | 0xfc000000u; }
          }
        }
      }
      fenceR(S); wgFence();
      const uint64_t kd = KD32_HI | (uint64_t)(kd0Lo + (uint32_t)s * (STG >> 4));
      if constexpr (N == 16) mmaSTail_SS(S, qd, kd);
      else if constexpr (N == 32) mmaSHalf_SS(S, qd, kd);
      else if constexpr (N == 48) mmaS48_SS(S, qd, kd);
      else mmaS_SS(S, qd, kd);
      wgCommit();
    };
    auto softmaxPV = [&](int s, uint32_t (&S)[16], float (&o)[8], float (&l)[4],
                         __half2& peaks, __half2& threshold, uint32_t& bFold, auto firstTag, auto widthTag) {
      constexpr bool IS_FIRST = decltype(firstTag)::value;
      constexpr int N = decltype(widthTag)::value;
      constexpr bool FOLD2 = (EXP_FMA == 19);
      __half2 x0 = asH2(S[0]), x1 = asH2(S[1]);
#pragma unroll
      for (int nb = 1; nb < N / 8; ++nb) {
        if constexpr (FOLD2) { x0 = __hmax2_nan(x0, asH2(S[2 * nb])); x1 = __hmax2_nan(x1, asH2(S[2 * nb + 1])); }
        else                 { x0 = __hmax2(x0, asH2(S[2 * nb]));     x1 = __hmax2(x1, asH2(S[2 * nb + 1])); }
      }
      const bool trig = FOLD2
          ? (IS_FIRST || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold))))
          : (IS_FIRST || __any_sync(~0u, __hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold))));
      if (trig) {
        __half2 both = FOLD2 ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1))
                             : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = FOLD2 ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = FOLD2 ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        both = FOLD2 ? __hmax2_nan(both, peaks) : __hmax2(both, peaks);
        const float2 nf = __half22float2(both);
        if constexpr (FOLD2) {
          if (!(nf.x <= 65472.f && nf.y <= 65472.f) && p.pvOvf) atomicExch(p.pvOvf, 1u);
        }
        if constexpr (!IS_FIRST) {
          const float2 of = __half22float2(peaks);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
#pragma unroll
          for (int et = 0; et < 2; ++et) { o[4 * et] *= c0; o[4 * et + 1] *= c0; o[4 * et + 2] *= c1; o[4 * et + 3] *= c1; }
          l[0] *= c0; l[1] *= c0; l[2] *= c1; l[3] *= c1;
        }
        constexpr float TH = FOLD2 ? 7.f : 8.f;
        threshold = __halves2half2(__float2half_rd(nf.x + TH), __float2half_rd(nf.y + TH));
        peaks = both;
        if constexpr (FOLD2) bFold = foldB192s(asU32(peaks));
      }
      const __half2 p0 = __low2half2(peaks), p1 = __high2half2(peaks);
      const uint32_t bf0 = FOLD2 ? __byte_perm(bFold, bFold, 0x1010) : 0u;
      const uint32_t bf1 = FOLD2 ? __byte_perm(bFold, bFold, 0x3232) : 0u;
      const uint32_t start = startBaseS + (uint32_t)s * startStepS;
      fenceF(o); fenceF(l);
      auto doKk = [&](auto kkTag) {
        constexpr int kk = decltype(kkTag)::value;
        if constexpr (FOLD2) {
          S[4 * kk + 0] = ex2h2Fold192s(S[4 * kk + 0], bf0);
          S[4 * kk + 2] = ex2h2Fold192s(S[4 * kk + 2], bf0);
          S[4 * kk + 1] = ex2h2Fold192s(S[4 * kk + 1], bf1);
          S[4 * kk + 3] = ex2h2Fold192s(S[4 * kk + 3], bf1);
        } else {
          const uint32_t d0 = asU32(__hsub2(asH2(S[4 * kk + 0]), p0));
          const uint32_t d1 = asU32(__hsub2(asH2(S[4 * kk + 1]), p1));
          const uint32_t d2 = asU32(__hsub2(asH2(S[4 * kk + 2]), p0));
          const uint32_t d3 = asU32(__hsub2(asH2(S[4 * kk + 3]), p1));
          S[4 * kk + 0] = evalExpH2<EXP_FMA, kk, 0>(d0);
          S[4 * kk + 2] = evalExpH2<EXP_FMA, kk, 2>(d2);
          S[4 * kk + 1] = evalExpH2<EXP_FMA, kk, 1>(d1);
          S[4 * kk + 3] = evalExpH2<EXP_FMA, kk, 3>(d3);
        }
        asm volatile("" : "+r"(S[4 * kk + 0]), "+r"(S[4 * kk + 1]), "+r"(S[4 * kk + 2]), "+r"(S[4 * kk + 3]) :: "memory");
        wgFence();
        const uint64_t vd = (3ull << 62) | (16ull << 32) | (start + (uint32_t)kk * (32u - (32u << 16)));
        mmaOL16(l, o, S + 4 * kk, vd);
      };
      doKk(std::integral_constant<int, 0>{});
      if constexpr (N >= 32) doKk(std::integral_constant<int, 1>{});
      if constexpr (N >= 48) doKk(std::integral_constant<int, 2>{});
      if constexpr (N >= 64) doKk(std::integral_constant<int, 3>{});
      wgCommit();
    };
    const bool live = row0 + wg < p.rows;
    auto writeOut = [&](int qOff, int tq, const float (&o)[8], const float (&l)[4]) {
      const half* Gs = reinterpret_cast<const half*>(smem + g0Off + (uint32_t)tq * Q_TILE);
      const float inv0 = 1.f / l[0], inv1 = 1.f / l[2];
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const float inv = side ? inv1 : inv0;
        const int i = qOff + warp * 16 + side * 8 + g;
        uint32_t r[2];
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          const int pos = 4 * et + 2 * side;
          auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
          if (p.noGate) {
            r[et] = asU32(__floats2half2_rn(o[pos] * inv, o[pos + 1] * inv));
          } else {
            const uint32_t g2 = *reinterpret_cast<const uint32_t*>(Gs + (ql + side * 8) * D + et * 8 + qe);
            const float2 gv = __half22float2(asH2(g2));
            r[et] = asU32(__floats2half2_rn(o[pos] * inv * sg(gv.x), o[pos + 1] * inv * sg(gv.y)));
          }
        }
        const uint32_t ex = __shfl_xor_sync(0xffffffffu, (tig & 1) ? r[0] : r[1], 1);
        if (live && i < n) {
          const uint2 out2 = (tig & 1) ? make_uint2(ex, r[1]) : make_uint2(r[0], ex);
          *reinterpret_cast<uint2*>(reinterpret_cast<half*>(p.out) + (size_t)(row0 + wg) * p.outRowStride
                                    + (size_t)i * p.outPosStride + h * D + 4 * (tig >> 1) + 8 * (tig & 1)) = out2;
        }
      }
    };
    constexpr auto W64 = std::integral_constant<int, 64>{};
    constexpr auto WL  = std::integral_constant<int, LAST>{};
    if (isTrip) {
      float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {}, o2[8] = {}, l2[4] = {};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, qd0, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto step3 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, o0, l0, peaks0, thresh0, bFold0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, qd1, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
        softmaxPV(curS, next, o1, l1, peaks1, thresh1, bFold1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, qd2, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); fenceF(o1); fenceF(l1);
        softmaxPV(curS, carry, o2, l2, peaks2, thresh2, bFold2, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, qd0, next, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(carry); fenceF(o2); fenceF(l2);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(next);
          for (int i = 0; i < 16; ++i) carry[i] = next[i];
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(carry); fenceF(o2); fenceF(l2);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
        }
      };
      step3(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        step3(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      step3(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      step3(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0,          0, o0, l0);
      writeOut(q0 + BQ,     1, o1, l1);
      writeOut(q0 + 2 * BQ, 2, o2, l2);
    } else {
      float o0[8] = {}, l0[4] = {}, o1[8] = {}, l1[4] = {}, o2[8] = {}, l2[4] = {}, o3[8] = {}, l3[4] = {};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK_Q(0, 0, curS, curPh, qd0, carry, W64, std::false_type{});
      wgWait0(); fenceR(carry);
      auto step4 = [&](int t, auto firstTag, auto curW, auto curLast, auto hasNext, auto nxtW, auto nxtLast) {
        softmaxPV(curS, carry, o0, l0, peaks0, thresh0, bFold0, firstTag, curW);
        loadQK_Q(1, t, curS, curPh, qd1, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); fenceF(o0); fenceF(l0);
        softmaxPV(curS, next, o1, l1, peaks1, thresh1, bFold1, firstTag, curW);
        loadQK_Q(2, t, curS, curPh, qd2, carry, curW, curLast);
        wgWait0(); fenceR(next); fenceR(carry); fenceF(o1); fenceF(l1);
        softmaxPV(curS, carry, o2, l2, peaks2, thresh2, bFold2, firstTag, curW);
        loadQK_Q(3, t, curS, curPh, qd3, next, curW, curLast);
        wgWait0(); fenceR(carry); fenceR(next); fenceF(o2); fenceF(l2);
        softmaxPV(curS, next, o3, l3, peaks3, thresh3, bFold3, firstTag, curW);
        if constexpr (decltype(hasNext)::value) {
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; }
          loadQK_Q(0, t + 1, nxtS, nxtPh, qd0, carry, nxtW, nxtLast);
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
          fenceR(next); fenceF(o3); fenceF(l3);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
          wgWait0(); fenceR(carry);
          curS = nxtS; curPh = nxtPh;
        } else {
          wgWait0(); fenceR(next); fenceF(o3); fenceF(l3);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS);
        }
      };
      step4(0, std::true_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{}); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u)
        step4(t, std::false_type{}, W64, std::false_type{}, std::true_type{}, W64, std::false_type{});
      step4(tiles - 2, std::false_type{}, W64, std::false_type{}, std::true_type{}, WL, std::true_type{}); ++u;
      step4(tiles - 1, std::false_type{}, WL, std::true_type{}, std::false_type{}, WL, std::true_type{}); ++u;
      writeOut(q0,          0, o0, l0);
      writeOut(q0 + BQ,     1, o1, l1);
      writeOut(q0 + 2 * BQ, 2, o2, l2);
      writeOut(q0 + 3 * BQ, 3, o3, l3);
    }
    // (the rows just written are what the copy engine stores next: a shared-memory write is not ordered before an async one
    //  without this fence)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}
#else
;
#endif
template <int LAST>
inline void streamRows16_D16_4x4(const Params& p, int sms) {
  Params p2 = p;
#ifdef LF_D16_PVOVF
  p2.pvOvf = d16PvOvf();
#elif !defined(LF_FLASH90_TU)
  if (p2.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { p2.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
  static const int d16EfEnv = -1;
  static const bool d16EfShort = false;
  const bool allowD16Approx = p2.approx && (p2.n >= 577 || d16EfShort);
  const int d16Ef = allowD16Approx ? (d16EfEnv >= 0 ? d16EfEnv : (p2.pvOvf ? 19 : 17)) : 0;
  constexpr size_t SMEM = 215104;
  auto go = [&](auto efTag) {
    auto kernel = streamRows16_D16_4x4K<LAST, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p2.items, sms)), dim3(640), SMEM, p2);
  };
  if (d16Ef == 19 && p2.pvOvf) go(std::integral_constant<int, 19>{});
  else if (d16Ef == 17 || d16Ef == 19) {
    // Unreachable: both tu_run16 and the single-TU path always supply non-null pvOvf when p2.approx is true.
    fprintf(stderr, "flash90: unreachable streamRows16_D16_4x4 approx without pvOvf (n=%d, ef=%d)\n", p2.n, d16Ef);
    lfExit(1);
  }
  else             go(std::integral_constant<int, 0>{});
}
template <int LAST>
inline void streamRows16_D16_4x2(const Params& p, int sms) {
  Params p2 = p;
#ifdef LF_D16_PVOVF
  p2.pvOvf = d16PvOvf();
#elif !defined(LF_FLASH90_TU)
  if (p2.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { p2.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
  const bool allowD16Approx = p2.approx && (p2.n >= 577);
  if (allowD16Approx) {
    // Unreachable: D=16 dispatch routes qt >= 9 (n >= 513) to streamRows16_D16_4x4, so 4x2 only sees n <= 512.
    fprintf(stderr, "flash90: unreachable streamRows16_D16_4x2 approx (n=%d)\n", p2.n);
    lfExit(1);
  }
  constexpr size_t SMEM = 198752;
  auto kernel = streamRows16_D16_4x2K<LAST, 0>;
  static LF_TLS bool ready = false;
  if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM)); ready = true; }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p2.items, sms)), dim3(640), SMEM, p2);
}
// At ten query tiles, keep the 110-block grid and its original
// K/V staging. Trim the last product to 32 or 48 live columns (H100A 86af215).
template <bool E8, int LAST>
inline void tenTiles(const Params& p, int sms) {
  constexpr int cap = E8 ? 13 : 10;
  using Layout = RBLay<4, 3, 32, E8, false, E8, true, false, cap, !E8>;
  static_assert(Layout::BYTES <= 232448, "flash90 tenTiles smem");
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, true, true, false, true, cap, false, E8, LAST, !E8>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)(sms / 10 * 10)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}

// Balance complete (query, head) sets and split the remaining rows (H100A 86af215).
template <bool E8>
inline void balancedQueries(const Params& p, int sms) {
  const int last = (p.n - 1) % BK + 1;
  if constexpr (E8) {
    if (p.n > 784 && p.n <= 13 * BK) {
      if (last <= 32) longBias<true, 32, 13>(p, sms);
      else if (last <= 48) longBias<true, 48, 13>(p, sms);
      else longBias<true, BK, 13>(p, sms);
      return;
    }
  }
  if (p.n >= 769 && p.n <= 784) longBias<E8, 16, 13>(p, sms);
  else if (last <= 16) longBias<E8, 16>(p, sms);
  else if (last <= 32) longBias<E8, 32>(p, sms);
  else if (last <= 48) longBias<E8, 48>(p, sms);
  else longBias<E8, BK>(p, sms);
}

// D=64 four-warpgroup streaming (setmaxnreg 32/112): paired CTAs run 2Q x 2R (4s 8-bit / 3s 16-bit) and
// singleton CTAs cover an odd final query tile as 1Q x 4R (3s 8-bit / 2s 16-bit) in one launch, zero wasted QTs.
template <bool E8, class OT, int LAST>
inline void mixedStream64(const Params& p, int sms) {
  constexpr int NST = E8 ? 4 : 3;
  using Layout = RBLay<4, NST, 64, E8, false, E8, false, E8, 8, 0, false, false, false, true, (int)sizeof(OT)>;
  static_assert(Layout::BYTES <= 232448, "flash90 D=64 mixedStream64 smem");
  Params q = p;
#ifdef LF_D16_PVOVF
  q.pvOvf = d16PvOvf();
#elif !defined(LF_FLASH90_TU)
  if (q.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { q.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
  const int qt1 = (q.n + BQ - 1) / BQ;
  const int nPQ = qt1 / 2, rg2 = (q.rows + 1) / 2, rg4 = (q.rows + 3) / 4;
  const long long nP = (long long)nPQ * rg2 * q.heads;
  const long long nO = (qt1 & 1) ? (long long)rg4 * q.heads : 0;
  const int blocks = (int)std::min<long long>(nP + nO, sms);
  constexpr int oddPct = E8 ? 100 : 115;
  q.items = (nO == 0) ? blocks
                      : std::max(1, std::min(blocks - 1, (int)((blocks * nP * 100 + (nP * 100 + nO * oddPct) / 2) / (nP * 100 + nO * oddPct))));
  auto go = [&](auto pkTag, auto efTag) {
    auto kernel = flash90K<4, NST, FlOut<OT>, 1, 64, E8, false, E8, false, false, E8, LAST < BK, 8, false, 0, LAST, false, false, false, true, false,
                           decltype(pkTag)::value, decltype(efTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, q);
  };
  if constexpr (((std::is_same_v<OT, __nv_bfloat16> || std::is_same_v<OT, half>) && !E8) || (std::is_same_v<OT, uint8_t> && E8)) {
    if (LF_FLASH64_PVHACC && q.approx && q.pvOvf) { go(std::true_type{}, std::integral_constant<int, 24>{}); return; }
  }
  go(std::false_type{}, std::integral_constant<int, 0>{});
}

template <bool E8, class OT>
inline void launchMixedStream64(const Params& p, int sms) {
  const int last = (p.n - 1) % BK + 1;
  if constexpr (LF_FL90K_ANYTAIL) mixedStream64<E8, OT, 0>(p, sms);
  else if (last <= 16) mixedStream64<E8, OT, 16>(p, sms);
  else if (last <= 32) mixedStream64<E8, OT, 32>(p, sms);
  else if (last <= 48) mixedStream64<E8, OT, 48>(p, sms);
  else mixedStream64<E8, OT, BK>(p, sms);
}

// Four query tiles per round. Keep the keys and values from the first
// round in shared memory and stream only the bias for later rounds (H100A 37ba35e).
template <bool E8, int LAST>
inline void keepKV(const Params& p) {
  constexpr int tiles = E8 ? 16 : 12;
  using Layout = RBLay<4, 3, 32, E8, false, E8, false, false, tiles, 0, !E8, true>;
  static_assert(Layout::BYTES <= 232448, "flash90 keepKV smem");
  auto kernel = flash90K<4, 3, half, 1, 32, E8, false, E8, false, false, false, LAST < BK, tiles, false, 0, LAST, !E8, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)(4 * p.rows)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
// H100A 8d9bb074: two adjacent query tiles share K/V over two rows on streamed E4M3 (18/20/22 tiles, 0 B spill).
template <int TILES, int LAST>
inline void streamPair8(const Params& p, int sms) {
  constexpr int stages = (TILES == 20) ? 5 : 6;
  constexpr int cap = (TILES == 20) ? 8 : (TILES - 2);
  using Layout = RBLay<4, stages, 32, true, true, true, false, false, cap, 0, false, false, false, false, 2, LAST>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamPair8 smem");
  auto kernel = flash90K<4, stages, half, 1, 32, true, true, true, false, false, false, LAST < BK, cap, false, 0, LAST, false, false, false, false, false, true>;
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
    ready = true;
  }
  trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
}
template <int TILES>
inline void streamPairGrid8(const Params& p, int sms) {
  static_assert(TILES % 2 == 0 && TILES >= 18 && TILES <= 22);
  const int last = p.n - (TILES - 1) * BK;
  if (last <= 16) streamPair8<TILES, 16>(p, sms);
  else if (last <= 32) streamPair8<TILES, 32>(p, sms);
  else if (last <= 48) streamPair8<TILES, 48>(p, sms);
  else streamPair8<TILES, BK>(p, sms);
}

// The output projection owns the gate. Removing its shared memory
// reservation from both query buffers makes room for a fourth stage (H100A 663f837).
template <int LAST>
inline void streamRows16(const Params& p, int sms) {
  using Layout = RBLay<4, 4, 32, false, false, false, false, false, 8, 0, true>;
  static_assert(Layout::BYTES <= 232448, "flash90 streamRows16 smem");
  static const bool s16Peaks = true;
  auto go = [&](auto pkTag) {
    constexpr bool PK = decltype(pkTag)::value;
    auto kernel = flash90K<4, 4, half, 1, 32, false, false, false, false, false, false, LAST < BK, 8, false, 0, LAST, true, false, false, false, false, PK>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
      ready = true;
    }
    trunkPdlLaunch<3>(kernel, dim3((unsigned)std::min(p.items, sms)), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
  };
  if (s16Peaks) go(std::true_type{});
  else          go(std::false_type{});
}
// LF_FL_SEER_L2, a bit mask: what the level-2 cache fetches beside the lines asked for. A sparse call skips the neighbours it would
// have fetched. 1: a sparse call's bias tiles alone at up to 1,024 tokens (from 1,025 they always are). 2: the 8-bit wide models'
// queries alone in a sparse call. 4: the same in their dense calls. 8: the 16-bit wide models' queries alone in dense calls.
#ifndef LF_FL_SEER_L2
#define LF_FL_SEER_L2 0
#endif
inline CUtensorMapL2promotion l2pEnum(int v) {
  return (v <= 0) ? CU_TENSOR_MAP_L2_PROMOTION_NONE
       : (v == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
       : (v == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                  : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}
inline CUtensorMap map3L2p(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                           std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                           CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "flash90 map3L2p failed (%d)\n", (int)r); lfExit(1); }
  return m;
}
template <int R, int NST, class OT, int MB = 1, int D = 32>
void runR(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
          size_t ors, size_t ops, size_t irs = 0, size_t ips = 0) {
  const uint8_t* v8tBuf = V8T_BUF; const int v8tL = V8T_L, v8tT = V8T_T; const bool v8tPack = V8T_PACK;
  const uint8_t* kv16Buf = KV16_BUF; const int kv16L = KV16_L, kv16T = KV16_T;
  const bool biasT = BIAS_T;
  const float vShift = V_SHIFT;
  const float* vCorr = V_CORR;
  const bool qPacked = Q_PACKED;
  const auto qBytes = Q_BYTES;
  V8T_BUF = nullptr; V8T_PACK = false; KV16_BUF = nullptr; BIAS_T = false; V_SHIFT = 0.f; V_CORR = nullptr; Q_PACKED = false; Q_BYTES = false;
#if LF_FL_SP_SEER != 0
  const bool seerReady = SEER_READY;
  SEER_READY = false;
#endif
#if LF_BILINEAR_QK_D32 != 0
  const bool qk32Attn = QK32_ATTN;
#endif
#if LF_BILINEAR_QK_D32_ANY
  QK32_ATTN = false;
#endif
  using L = RBLay<R, NST, D, false, false, false, false>;
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((flash90K<R, NST, FlOut<OT>, MB, D>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); attr = true; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const long perEnv = -1L;
  const bool canSlice = (D == 32 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half> &&
                         sms >= 114 && heads == 4 && rows == (size_t)n && GATE_OUT.in);
  const bool slice8 = canSlice && GATE_OUT.k8 && GATE_OUT.q8;
  const bool slice16 = canSlice && !GATE_OUT.k8;
  bool will4x3Rh = false;
  if ((slice8 || slice16) && n >= 769 && n <= 1400 && !PV_HACC_OFF && !PV_HACC_HOLD) {
    static const int fl4x3EnvA = -1;
    if (slice16) {
      static const bool s16_4x2A = true;
      static const int s16RhA = -1;
      static const int fl4x3MinQtA = 13;
      const int m16 = 2;
      const bool u4x3 = s16_4x2A && fl4x3EnvA != 0 && (fl4x3EnvA > 0 || ((n + BQ - 1) / BQ) >= fl4x3MinQtA) && (m16 == 1 || m16 == 2);
      will4x3Rh = u4x3 && (s16RhA > 0 || (s16RhA < 0 && (sms >= 132 || n <= 1280)));
    } else if (n >= 961) {
      static const bool s8_4x2A = true;
      static const int s8RhA = -1;
      const int m8 = 2;
      const bool u4x3 = s8_4x2A && fl4x3EnvA != 0 && (m8 == 1 || m8 == 2);
      will4x3Rh = u4x3 && (s8RhA < 0 || s8RhA != 0);
    }
  }
  const size_t autoPer = will4x3Rh ? ((size_t)1 << 20)
                       : (slice8 && n >= 960 && n <= 1200) ? (size_t)256
                       : (slice8 && n > 1200 && n <= 1400) ? (size_t)360
                       : ((size_t)1 << 20);
  const size_t rawPer = perEnv > 0 ? (size_t)perEnv : (perEnv == 0 ? ((size_t)1 << 20) : autoPer);
  const size_t per = (rawPer < rows && (rawPer & 3) && ((v8tBuf && v8tPack) || kv16Buf)) ? ((size_t)1 << 20) : rawPer;
  const size_t posS = ips ? ips : 4 * W;
  const size_t rowS = irs ? irs : (size_t)n * 4 * W;
#if LF_ROWCOL8
  if (E8_BUF_ONLY &&
      !(D == 32 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half> &&
        GATE_OUT.in && GATE_OUT.k8 && GATE_OUT.q8 && rows == (size_t)n &&
        (per >= rows || (per & 3) == 0))) {
    fprintf(stderr, "flash90: e8BufOnly reached unsupported run config (n=%d, D=%d, heads=%d, rows=%zu, per=%zu)\n",
            n, D, heads, rows, per);
    lfExit(1);
  }
#endif
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
#if (LF_FLASH90_NOGATE_SHORT || LF_FLASH90_NOGATE_MED) && (defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU))
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1 && std::is_same_v<OT, half>) {
      const bool ngApprox = approxExpAllowed();
      const bool ngShort = LF_FLASH90_NOGATE_SHORT && n >= 129 && n <= 192 && (!GATE_OUT.k8 || ngApprox);
      const bool ngMed   = LF_FLASH90_NOGATE_MED   && n >= 257 && n <= 320;
      if ((ngShort || ngMed) && GATE_OUT.in && (!GATE_OUT.k8 || GATE_OUT.q8) && sms >= 114 && !irs &&
          posS == 4 * W && rowS == (size_t)n * posS && !qBias && !GATE_OUT.kvPack &&
          GATE_OUT.vScale == 1.f && !GATE_OUT.q16Pre && !qBytes) {
        if (GATE_OUT.k8 && GATE_OUT.q8 && fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
          fprintf(stderr, "flash90: e4m3 queries written for another scale or under a query bias\n"); lfExit(1);
        }
#if defined(LF_FLASH90_TU)
        const bool ngPdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#else
        const bool ngPdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
#endif
        unsigned* ngOvf = nullptr;
#ifdef LF_D32_PVOVF
        ngOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
        if (ngApprox && !PV_HACC_OFF && !PV_HACC_HOLD) { ngOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
#if LF_ROWCOL8
        if (E8_BUF_ONLY) {
          fprintf(stderr, "flash90: e8BufOnly reached nogate short/med fallback (n=%d)\n", n);
          lfExit(1);
        }
#endif
        const bool launched = ngShort
            ? launchShortNogate32TU(GATE_OUT.k8, ngApprox && ngOvf != nullptr, qkvg + at * rowS, bias, stride,
                                    out + at * ors, n, heads, r, scale, ors, ops, ngOvf, sms, STREAM, ngPdl3)
            : launchMedNogate32TU(GATE_OUT.k8, ngApprox && ngOvf != nullptr, qkvg + at * rowS, bias, stride,
                                  out + at * ors, n, heads, r, scale, ors, ops, ngOvf, sms, STREAM, ngPdl3);
        if (launched) {
          GATE_OUT.att = true;
          continue;
        }
      }
    }
#endif
    Params p;
    p.outBf16 = flOutBf16<OT>;
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)posS * 2, (uint64_t)rowS * 2 };
    static const int flQL2pEnv = -1;
    static const int flBL2pEnv = -1;
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : D == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                   { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B,
                   l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : (n > 1024 ? 0 : 3)));
#if LF_ROWCOL8
    p.out = E8_BUF_ONLY ? static_cast<void*>(reinterpret_cast<uint8_t*>(out) + at * ors) : static_cast<void*>(out + at * ors);
#else
    p.out = out + at * ors;
#endif
    p.qBias = qBias; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = 1.f;
    p.noGate = false;
    p.approx = approxExpAllowed();
    if constexpr (D == 32 && std::is_same_v<OT, half>) { if (GATE_OUT.in) { p.noGate = true; GATE_OUT.att = true; } }
    const float vScale = (D == 32 && std::is_same_v<OT, half> && GATE_OUT.in) ? GATE_OUT.vScale : 1.f;
    struct VScaleGuard {
      float vs; bool ok = false; int n;
      ~VScaleGuard() { if (vs != 1.f && !ok) { fprintf(stderr, "flash90: scaled V (%g) reached non-PV_HACC consumer (n=%d)\n", vs, n); lfExit(1); } }
    } vsg{vScale, false, n};
    const bool qPreIn = (D == 32 && std::is_same_v<OT, half> && GATE_OUT.in && !GATE_OUT.k8 && GATE_OUT.q16Pre);
    struct QPreGuard {
      bool on; bool ok = false; int n;
      ~QPreGuard() { if (on && !ok) { fprintf(stderr, "flash90: prescaled f16 Q reached unhandled consumer (n=%d)\n", n); lfExit(1); } }
    } qpg{qPreIn, false, n};
    struct QBytesGuard {
      bool on; bool ok = false; int n;
      ~QBytesGuard() { if (on && !ok) { fprintf(stderr, "flash90: e4m3 16b Q reached unhandled consumer (n=%d)\n", n); lfExit(1); } }
    } qbg{qBytes != 0, false, n};
#if LF_ROWCOL8
    auto failE8Buf = [&](const char* where) {
      if (E8_BUF_ONLY) {
        fprintf(stderr, "flash90: e8BufOnly reached non-E8 writer %s (n=%d)\n", where, n);
        lfExit(1);
      }
    };
#endif
    auto armQPre = [&]() {
      if (qPreIn) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
          fprintf(stderr, "flash90: prescaled f16 Q scale/bias mismatch (n=%d)\n", n); lfExit(1);
        }
        p.qPre = true; qpg.ok = true;
      }
    };
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1) {
      static const bool rb = true;
      const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
      const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
      if constexpr (std::is_same_v<OT, half>) {
        static const bool mixedOn = true;
        const bool mixed = mixedOn && rb && sms == 114 && heads == 4 && r == (size_t)n &&
                           (qt1 == 5 || qt1 == 7 || qt1 == 9);
        const bool long13Half = sms == 114 && heads == 4 && n >= 769 && n <= 784;
        const cuuint64_t shape[] = {W, (cuuint64_t)n, 4, r};
        const cuuint64_t pitch[] = {(cuuint64_t)posS * 2, 2 * W, (cuuint64_t)rowS * 2};
        auto kv4 = [&](CUtensorMap& map, cuuint32_t height, cuuint32_t depth = 1,
                       CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
          const cuuint32_t box[] = {32, height, 2, depth}, step[] = {1, 1, 1, 1};
          const CUresult rc = tc5a::encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
              const_cast<half*>(qkvg + at * rowS), shape, pitch, box, step,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
              l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
          if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
        };
#if defined(LF_FLASH90_TU)
        const bool usePdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#else
        const bool usePdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
#endif
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
        if (sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4) {
          const PvHaccPlan plKv16 = pvHaccPlan(n, heads, D, false, false);
          if (plKv16.useKeepKV) {
            const int last = (n - 1) % BK + 1;
            const auto kvL2 = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : 3);
            p.mq = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, {32, 64, 1},
                           CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                           { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 },
                           CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
            kv4(p.mk8, BK, 1, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            p.outSc = 1.f / vScale; vsg.ok = true;
            checkPvHaccScale(p.outSc, p.n);
            p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
#ifndef LF_KEEPKV_TAIL
#define LF_KEEPKV_TAIL 1
#endif
#ifndef LF_Q6FOLD_TMA4
#define LF_Q6FOLD_TMA4 1
#endif
            if (LF_KEEPKV_TAIL && n >= 385 && n <= 400) {
              const CUtensorMap mTBias = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                  { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                  { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 16, 1 },
                  CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
              CUtensorMap mTQ{};
#if LF_Q8O8_16_FULL
              if (bytes16::FULL && qBytes && sms == 132 && p.approx && p.outSc >= 16.f) {
                armQPre();
                const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
                const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
                mTQ = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * rowS,
                    dims8, strides8, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * rowS,
                    dims8, strides8, { 32, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                const cuuint32_t boxK4[] = { 32u, (cuuint32_t)BK, 2u, 2u };
                const cuuint32_t step4[] = { 1u, 1u, 1u, 1u };
                const CUresult rK = tc5a::encoder()(&p.mq8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                    const_cast<half*>(qkvg + at * rowS), shape, pitch, boxK4, step4,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                if (rK == CUDA_SUCCESS) p.bHint = 1;
                p.qBytes = true;
                qbg.ok = true;
              } else
#endif
              {
              mTQ = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS,
                  dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
              if (LF_Q6FOLD_TMA4) {
                // WARP 39a8d5b0 #943: 4D TMA maps for flash90K_q6Fold K+V (16 KB in 1 tma4) and Q (8 KB in 2 tma4s)
                // stored in unused 16-bit Params slots p.mq8 (K+V) and p.mg (Q); p.bHint=1 signals validity.
                const cuuint32_t boxK4[] = { 32u, (cuuint32_t)BK, 2u, 2u };
                const cuuint32_t boxQ4[] = { 32u, (cuuint32_t)BQ, 1u, 2u };
                const cuuint32_t step4[] = { 1u, 1u, 1u, 1u };
                const CUresult rK = tc5a::encoder()(&p.mq8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                    const_cast<half*>(qkvg + at * rowS), shape, pitch, boxK4, step4,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                const CUresult rQ = tc5a::encoder()(&p.mg, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                    const_cast<half*>(qkvg + at * rowS), shape, pitch, boxQ4, step4,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
                if (rK == CUDA_SUCCESS && rQ == CUDA_SUCCESS) p.bHint = 1;
              }
              }
#if LF_Q8O8_16_FULL
              if (bytes16::FULL && sms == 132 && GATE_OUT.wantGatherE8 && p.approx && p.outSc >= 16.f && (rows == (size_t)n) &&
                  (at == 0 ? (per >= rows || (per & 3) == 0) : GATE_OUT.gatherE8)) {
                p.out = reinterpret_cast<uint8_t*>(out) + at * ors;
                p.out8 = true;
                GATE_OUT.gatherE8 = true;
              }
#endif
              launchKeepKVHaccTailTU(p, mTBias, mTQ, sms, STREAM, usePdl3);
            } else {
              launchKeepKVHaccTU(p, sms, false, last, STREAM, usePdl3);
            }
            continue;
          }
        }
#endif
        if ((mixed || long13Half) && p.noGate && !GATE_OUT.k8 && !(n <= 576 && stream16(n))) {
          if ((n - 1) % BK < 16) {
            // H100A 04b3289e / 615b126f / 115d4ef6: 4D combined K+V transfer ({32, height, 2, 1} SW64) in idle mk8 (full) and mg (16-key tail).
            kv4(p.mk8, BK);
            if (long13Half || qt1 == 5 || qt1 == 9) kv4(p.mg, 16);
            if (!long13Half && qt1 == 9) {
              p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                 { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
            }
          }
          if (long13Half) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
            launchBalancedQueriesTU(p, sms, false, STREAM, usePdl3);
#else
            balancedQueries<false>(p, sms);
#endif
          }
          else oddQueries<false>(p, qt1);
          continue;
        }
        static const bool s200Qq = true;
        if (s200Qq && rb && sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && n >= 193 && n <= 256 && nc <= sms && rg2 >= 1) {
          const int last = (n - 1) % BK + 1;
          const unsigned blocks = (unsigned)std::min((long long)nc * rg2, (long long)sms);
#if LF_SHORT200_FIX4
          kv4(p.mk8, BK, 2, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
#endif
          if (last <= 16) shortBias200<false, 16>(p, blocks);
          else if (last <= 32) shortBias200<false, 32>(p, blocks);
          else if (last <= 48) shortBias200<false, 48>(p, blocks);
          else shortBias200<false, BK>(p, blocks);
          continue;
        }
        static constexpr bool s600_4x2 = true;
        static constexpr bool sOddSolo = true;
        static constexpr bool medQq = true;
        if constexpr (!s600_4x2 && medQq) {
          if (rb && sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && n >= 577 && n <= 640 && r >= 16 &&
              (sms % 20 != 0 || rg2 % (sms / 20) == 0)) {
            const int last = (n - 1) % BK + 1;
            kv4(p.mk8, BK, 2, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            if (last <= 16) medBias2Q<false, 16>(p, sms);
            else if (last <= 32) medBias2Q<false, 32>(p, sms);
            else if (last <= 48) medBias2Q<false, 48>(p, sms);
            else medBias2Q<false, BK>(p, sms);
            continue;
          }
        }
        if constexpr (!s600_4x2) {
          if (rb && sms == 114 && p.noGate && heads == 4 && r == (size_t)n &&
              n >= 593 && n <= 624 && !GATE_OUT.k8) {
            if (n <= 608) tenTiles<false, 32>(p, sms);
            else tenTiles<false, 48>(p, sms);
            continue;
          }
        }
        if (sms >= 114 && p.noGate && !GATE_OUT.k8 && heads == 4 && stream16(n)) {
          const int last = (n - 1) % BK + 1;
          static constexpr bool lbOn = false;
          if constexpr (lbOn) {
            if (n >= 769 && n <= 832) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
              static constexpr int lbL2p = 1;
              kv4(p.mk8, BK, 4, lbL2p == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
              launchBalancedQueriesTU(p, sms, false, STREAM, usePdl3);
#else
              balancedQueries<false>(p, sms);
#endif
              continue;
            }
          }
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
          // OPUS f2c31a65 / fdfea515 / fa6d67a1: 4x2 SS-WGMMA (AF3_FL_S16_4X2) vs rolled 0-spill 2Q, ROW_HEADS (n<=1280), L2_64B/NONE.
          static const int s16QqEnv = 1;
          static const int s16_4x2Env = 1;
          static const int s16RhEnv = -1;
          static const int s16L2Env = -1;
          static const int s16NstEnv = 0;
          const bool use4x2 = (s16_4x2Env != 0) && qt1 >= 4;
          const bool useQq = !use4x2 && (s16QqEnv != 0) && qt1 >= 16 && ((qt1 & 1) == 0);
          const PvHaccPlan pl16 = pvHaccPlan(n, heads, D, false, false);
          const bool use4x3_16 = use4x2 && pl16.use4x3;
          const bool rowHeads = (s16RhEnv >= 0) ? (s16RhEnv != 0) : ((use4x3_16 && sms >= 132 && n <= 1400) || n <= 1280);
          const int nst = (s16NstEnv == 3 || s16NstEnv == 4) ? s16NstEnv : (useQq ? 4 : 3);
#ifndef LF_FL16_HP
#define LF_FL16_HP 1
#endif
#ifndef LF_FL_PAIR8_R1
#define LF_FL_PAIR8_R1 1
#endif
          const bool hp16Q = (LF_FL16_HP != 0) && rowHeads && n >= 769 && (qt1 & 3) != 2 &&
                             !((LF_FL_PAIR8_R1 != 0) && (qt1 & 3) == 1 && last <= 32);
          const CUtensorMapL2promotion l2p = l2pEnum(s16L2Env >= 0 ? s16L2Env : (rowHeads ? 3 : 1));
          const CUtensorMapL2promotion qL2pS16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : (hp16Q ? 2 : (rowHeads ? 3 : 0)));
          if (use4x2) p.items = qtp * rg4 * heads;
          else if (useQq) p.items = qtp * rg2 * heads;
          const cuuint32_t rr4 = (use4x2 || !useQq) ? 4u : 2u;
          kv4(p.mk8, BK, rr4, l2p);
          p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS,
                          dims, strides, {32, 64, rr4},
                          use4x2 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE, qL2pS16);
          if (use4x2) {
            if (use4x3_16) {
              p.outSc = 1.f / vScale; vsg.ok = true;
              checkPvHaccScale(p.outSc, p.n);
              p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
              const int pShift = (pl16.vScaleK > 0) ? 0 : (n > 1400 ? 3 : 0);
              if (pl16.use4x4 && pl16.mode == 2 && pShift == 0) {
                armQPre();
                if (kv16Buf && kv16L == n && rows == (size_t)n && (at & 3) == 0 && kv16PackWillConsume(n, heads, D)) {
                  const size_t rg4Slice = (r + 3) >> 2;
                  if (qBytes) {
#if LF_Q16_ROW_HI
                    if (qBytes == bytes16::ROW_HI && (!trim16::rf3 || !p.approx || p.outSc < 16.f ||
                                                      p.heads != 4 || n <= LF_FL16_4X2_MAX_N)) {
                      fprintf(stderr, "flash90: unexpected high-byte query reader (n=%d)\n", n);
                      lfExit(1);
                    }
#if LF_Q16_ROW_HI == 2
                    if (qBytes == bytes16::ROW_HI) {
                      static thread_local bool seen = false;
                      if (!seen) {
                        fprintf(stderr, "flash90: high-byte row Q reached 4x4 reader (n=%d)\n", n);
                        seen = true;
                      }
                    }
#endif
#endif
                    if (!p.qPre) { fprintf(stderr, "flash90: Q_BYTES requires prescaled Q (n=%d)\n", n); lfExit(1); }
                    const auto qL2Pk16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 32u,
                                    { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 32, (uint64_t)n * 32u },
                                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2Pk16);
                    p.qHp = n;
                    p.qBytes = qBytes;
                    qbg.ok = true;
                  } else if (qPacked) {
                    const auto qL2Pk16 = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * (size_t)n * 32u,
                                    { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 64, (uint64_t)n * 64u },
                                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2Pk16);
                    p.qHp = n;
                  } else {
                    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * (size_t)n * 128u,
                                    { 128, (uint64_t)n, r }, { 256, (uint64_t)n * 256u },
                                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2pS16);
                  }
                  p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv16Buf + (at >> 2) * (size_t)kv16T * 131072u,
                                  { 128, (uint64_t)kv16T * 1024, (uint64_t)rg4Slice }, { 128, (uint64_t)kv16T * 131072 },
                                  { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, l2p);
                  p.pv8tPack = true;
                  p.biasT = biasT;
                  p.vShift = vShift;
                }
                if (vShift != 0.f && p.vShift == 0.f) {
                  fprintf(stderr, "flash90: unconsumed V_SHIFT=%g (n=%d)\n", vShift, n); lfExit(1);
                }
                if (qPacked && p.qHp == 0) {
                  fprintf(stderr, "flash90: unconsumed 16b Q_PACKED (n=%d)\n", n); lfExit(1);
                }
                const int qtp4 = (qt1 + 3) / 4;
                p.items = qtp4 * rg4 * heads;
#if LF_O16_BYTES
                const bool doGatherE8_16 = GATE_OUT.wantGatherE8 && p.approx && p.outSc >= 16.f &&
                                           (rows == (size_t)n) &&
                                           (at == 0 ? (per >= rows || (per & 3) == 0) : GATE_OUT.gatherE8);
                if (doGatherE8_16) {
                  p.out = reinterpret_cast<uint8_t*>(out) + at * ors;
                  p.out8 = true;
                  GATE_OUT.gatherE8 = true;
                }
#endif
                const int bh = bHintMode();
                p.bHint = (uint8_t)((bh >= 2 || (bh == 1 && p.approx && n >= 768)) ? 1 : 0);
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0
                if (SPARSE_PASS && seerReady && GATE_OUT.sparseOk && p.approx && p.pv8tPack && p.outSc >= 16.f &&
                    !PV_HACC_OFF && !PV_HACC_HOLD && p.rows == p.n && !qBias && !p.gate8 &&
#if LF_FL_SEER_JOINT
#if LF_FL16_SEER_ADAPT != 0
                    (SEER_JOINT_MODEL ? [&]() { int fP = LF_FL16_SEER_JOINT_F, tP = LF_FL16_SEER_JOINT_T; seer::adapt16JointFT(GATE_OUT.spBlk, SP_PASS, SP_NBLKS, fP, tP); return seer::launchJointMeanSelector(bias, p.biasT, p.n, stride, p.heads, false, STREAM, LF_FL16_SEER_MIN_N, fP, tP); }() :
                     seer::launchMeanSelector(bias, p.biasT, p.n, stride, p.heads, STREAM, LF_FL16_SEER_MIN_N, seer::adapt16TopK(GATE_OUT.spBlk, SP_PASS, SP_NBLKS)))) {
#else
                    (SEER_JOINT_MODEL ? seer::launchJointMeanSelector(bias, p.biasT, p.n, stride, p.heads, false, STREAM) :
                     seer::launchMeanSelector(bias, p.biasT, p.n, stride, p.heads, STREAM))) {
#endif
#else
#if LF_FL16_SEER_ADAPT != 0
                    seer::launchMeanSelector(bias, p.biasT, p.n, stride, p.heads, STREAM, LF_FL16_SEER_MIN_N, seer::adapt16TopK(GATE_OUT.spBlk, SP_PASS, SP_NBLKS))) {
#else
                    seer::launchMeanSelector(bias, p.biasT, p.n, stride, p.heads, STREAM)) {
#endif
#endif
                  p.spBuf = seer::metaDev16().spBuf64;
                  p.spPrebuilt = true;
                  p.spJoint = SEER_JOINT_MODEL;
                  if ((LF_FL_SEER_L2 & 1) && n <= 1024)
                    p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                 { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2pEnum(0));
                }
#endif
#if LF_AF2_SP != 0 && LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0
                if (!p.spBuf && AF2_SP_FN && p.approx && !PV_HACC_OFF && !PV_HACC_HOLD && !qBias && !p.qBytes &&
                    p.outSc >= 16.f && !p.gate8 && !GATE_OUT.k8 && !GATE_OUT.q8 && p.rows <= p.n && (at & 7) == 0) {
                  const bool qCompact16 = (kv16Buf && p.pv8tPack && !qPacked);
                  const void* qPtr16 = p.pv8tPack
                      ? (qPacked ? static_cast<const void*>(qkvg + at * (size_t)n * 32u)
                                 : static_cast<const void*>(qkvg + at * (size_t)n * 128u))
                      : static_cast<const void*>(qkvg + at * rowS);
                  const void* kPtr16 = p.pv8tPack
                      ? static_cast<const void*>(kv16Buf + (at >> 2) * (size_t)kv16T * 131072u)
                      : static_cast<const void*>(qkvg + at * rowS);
                  const int kT16 = p.pv8tPack ? kv16T : 0;
                  const float qkScale16 = p.qPre ? 1.0f : (scale * LOG2E);
                  if (uint32_t* spAf2 = AF2_SP_FN(
                          AF2_SP_CTX, qPtr16, kPtr16, bias, stride, p.biasT,
                          p.n, p.rows, p.heads, false, false, p.pv8tPack, p.qHp != 0, qCompact16,
                          kT16, rg4, p.qHp, qkScale16, 1, 2, 0, STREAM, usePdl3)) {
                    CK(cudaGetLastError());
                    CK(cudaMemsetAsync(seer::af2SoftTicket, 0, sizeof(uint32_t), STREAM));
                    p.spBuf = spAf2;
                    p.spPrebuilt = true;
                  }
                }
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0
                if (!p.spBuf && SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.outSc >= 16.f &&
                    !PV_HACC_OFF && !PV_HACC_HOLD && !qBias && !p.gate8 && !p.pv8tPack &&
                    posS == 4 * W && rowS == (size_t)n * 4 * W &&
                    p.n >= sp128::MIN_N && p.n <= sp128::MAX_N && p.heads == 4 && sp128Allowed()) {
                  if (GATE_OUT.row0 == 0 && at == 0) { sp128::meta().resetBias(); }
                  if (sp128::launchSelector(qkvg + at * rowS, nullptr, bias, p.biasT, p.n, (int)r,
                                            GATE_OUT.row0 + (int)at, stride, p.heads, sp128::IN_F16,
                                            0, scale * LOG2E, STREAM, failSp128Launch)) {
                    p.spBuf = sp128::meta().spBuf;
                    p.spPrebuilt = true;
                  }
                }
#endif
#if LF_FL16_4X2_BS
#if ((LF_FL_SP_PASSES != 0 || LF_AF2_SP != 0) && LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0) || (LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0)
                if (p.spBuf || !launchStreamRows16_4x2BsTU(p, sms, last, rowHeads, STREAM, usePdl3))
#else
                if (!launchStreamRows16_4x2BsTU(p, sms, last, rowHeads, STREAM, usePdl3))
#endif
#endif
                  launchStreamRows16_4x4TU(p, sms, last, rowHeads, pl16.mode, pShift, STREAM, usePdl3);
              } else {
                const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
                const int qtp3 = (qt1 - 2 * nPair) / 3 + nPair;
                p.items = qtp3 * rg4 * heads;
                if (!launchStreamRows16_4x3TU(p, sms, last, rowHeads, pl16.mode, pShift, STREAM, usePdl3))
                  failLong4xDomain("streamRows16_4x3", p.n, p.rows, p.heads);
              }
            } else {
              if (pl16.mode == 1 || pl16.mode == 2) {
                p.outSc = 1.f / vScale; vsg.ok = true;
                checkPvHaccScale(p.outSc, p.n);
                p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
              } else if (vScale != 1.f) {
                fprintf(stderr, "flash90: scaled V reached FP32 16b 4x2 kernel (n=%d)\n", p.n); lfExit(1);
              }
              if (!launchStreamRows16_4x2TU(p, sms, last, rowHeads, sOddSolo && ((qt1 & 1) != 0), pl16.mode, STREAM, usePdl3))
                failLong4xDomain("streamRows16_4x2", p.n, p.rows, p.heads);
            }
          }
          else launchStreamRows16TU(p, sms, last, useQq, rowHeads, nst, STREAM, usePdl3);
#else
          kv4(p.mk8, BK, 4);
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W,
                             dims, strides, {32, 64, 4}, CU_TENSOR_MAP_SWIZZLE_NONE);
          if (last <= 16) streamRows16<16>(p, sms);
          else if (last <= 32) streamRows16<32>(p, sms);
          else if (last <= 48) streamRows16<48>(p, sms);
          else streamRows16<BK>(p, sms);
#endif
          continue;
        }
        if (p.noGate && GATE_OUT.k8) {       // (the keys e4m3: their bytes at the head of the k quarter)
          const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
          const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
          p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          if (GATE_OUT.q8) {             // (the queries e4m3 at this scale over four: no bias, and the scale gin90 was told)
            if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
            if (sms >= 114 && heads == 4) {
              const PvHaccPlan plKv8 = pvHaccPlan(n, heads, D, true, true);
              if (plKv8.useKeepKV) {
#if LF_ROWCOL8
                failE8Buf("keepKV8");
#endif
                const int last = (n - 1) % BK + 1;
                const auto bL2 = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : 3);
                p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                p.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
                p.outSc = 1.f / vScale; vsg.ok = true;
                checkPvHaccScale(p.outSc, p.n);
                p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
                if (LF_FL400_Q6FOLD_E8_OK && LF_KEEPKV_TAIL && sms == 132 && !p.approx && n >= 385 && n <= 400 && p.outSc >= 16.f) {
                  const CUtensorMap mTBias = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias,
                      { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 16, 1 },
                      CU_TENSOR_MAP_SWIZZLE_128B, bL2);
                  const CUtensorMap mTQ = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W,
                      dims8, strides8, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
                  launchKeepKVHaccTail8TU(p, mTBias, mTQ, sms, STREAM, usePdl3);
                } else {
                  launchKeepKVHaccTU(p, sms, true, last, STREAM, usePdl3);
                }
                continue;
              }
            }
#endif
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
            if (mixed && !(fl8_4x4_400On() && p.approx && n >= 385 && n <= 448) && !(n <= 576 && stream8(n))) {
#if LF_ROWCOL8
              failE8Buf("oddQueries8");
#endif
              if (qt1 == 5 && (n - 1) % BK < 16) {
                // OPUS 765f0560 FIXED5 (K8 && Q8): MIXED Q uses p.mk8, so reuse unused p.mq8 (tail K {32,16,1} SW32) and p.mg (tail V {32,16,1} SW64).
                p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
                p.mg  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { (uint32_t)D, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
              }
              oddQueries<true>(p, qt1);
              continue;
            }
            static const int s200_8Env = 1;
            if (s200_8Env > 0 && rb && sms >= 114 && heads == 4 && n >= 193 && n <= 256 && nc <= sms && rg2 >= 1) {
#if LF_ROWCOL8
              failE8Buf("shortBias200_8");
#endif
              const int last = (n - 1) % BK + 1;
              const unsigned blocks = (unsigned)std::min((long long)nc * rg2, (long long)sms);
#if LF_SHORT200_FIX4
              p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 },
                              CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
              p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { 32, 64, 1 },
                              CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
#endif
              if (last <= 16) shortBias200<true, 16>(p, blocks);
              else if (last <= 32) shortBias200<true, 32>(p, blocks);
              else if (last <= 48) shortBias200<true, 48>(p, blocks);
              else shortBias200<true, BK>(p, blocks);
              continue;
            }
            if (rb && n <= 512 && !(fl8_4x4_400On() && p.approx && n >= 385 && n <= 448) && !stream8(n)) {
              // Measured on H100 PCIe. Both schedules use the same TMA boxes for a short final
              // key tile. Keep a separate dynamic shared-memory attribute for each specialization.
              auto resident = [&](auto paired, unsigned blocks) {
                constexpr bool two = decltype(paired)::value;
                constexpr int stages = two ? 4 : 3;
                using Layout = RBLay<4, stages, 32, true, two, true, true>;
                auto launch = [&](auto shortKeys) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  auto kernel = flash90K<4, stages, FlOut<OT>, 1, 32, true, two, true, true, !two, false, tail>;
                  static LF_TLS bool ready = false;
                  if (!ready) {
                    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
                    ready = true;
                  }
                  trunkPdlLaunch<3>(kernel, dim3(blocks), dim3(Layout::THREADS), (size_t)Layout::BYTES, p);
                };
                if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launch(std::true_type{});
                else launch(std::false_type{});
              };
              // odd query-tile counts (e.g. 261 -> qt=5): 1Q RB eliminates the 20% padded tile (SPLIT_TAIL balances SMs)
              const int g1 = std::min(heads * rg4, sms / qt1);
              if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
#if LF_ROWCOL8
                failE8Buf("resident1Q_8");
#endif
                resident(std::false_type{}, (unsigned)(g1 * qt1));
                continue;
              }
              if (nc <= sms && rg2 >= 1) {
#if LF_ROWCOL8
                failE8Buf("resident2Q_8");
#endif
                resident(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
                continue;
              }
            }
            // OPUS f2c31a65 / ca76ec26: 8-bit 2Q medBias (577..640, BT=10, NST=4, EF14).
            static constexpr bool med8On = true;
            if constexpr (!s600_4x2 && med8On) {
              if (rb && sms >= 114 && heads == 4 && n >= 577 && n <= 640 && r >= 16 && (sms % 20 != 0 || rg2 % (sms / 20) == 0)) {
#if LF_ROWCOL8
                failE8Buf("medBias2Q_8");
#endif
                const int last = (n - 1) % BK + 1;
                if (last <= 16) medBias2Q<true, 16>(p, sms);
                else if (last <= 32) medBias2Q<true, 32>(p, sms);
                else if (last <= 48) medBias2Q<true, 48>(p, sms);
                else medBias2Q<true, BK>(p, sms);
                continue;
              }
            }
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
            // OPUS 5b41766c / ca76ec26 / 85fa174e: 8-bit R=4 x TQ=2 (5.0 KiB/unit, NST=4, single k32 SS-WGMMA, EF14, ODD_SOLO) for 577..640 & 769..1400.
            static const bool s8_4x2Env = true;
            static const int  s8RhEnv   = -1;
            static const int  s8L2pEnv  = -1;
            if (s8_4x2Env && sms >= 114 && heads == 4 &&
                (stream8(n) ||
                 (fl8_4x4_400On() && p.approx && n >= 385 && n <= 448)) && qt1 >= 4) {
              const int last = (n - 1) % BK + 1;
              const PvHaccPlan pl8 = pvHaccPlan(n, heads, D, true, true);
              const bool use4x3_8 = pl8.use4x3;
              const bool useRh8 = (s8RhEnv >= 0) ? (s8RhEnv != 0) : ((use4x3_8 && n <= 1400) || n <= 1280);
              const auto kvL2 = l2pEnum(s8L2pEnv >= 0 ? s8L2pEnv : (useRh8 ? 3 : 1));
              const auto qL2  = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : (useRh8 ? 3 : 0));
              const auto bL2  = l2pEnum(flBL2pEnv >= 0 ? flBL2pEnv : (n > 1024 ? 0 : 3));
              p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, kvL2);
              p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,   qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
              p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims,  strides,  { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
              p.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                              { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
              if (use4x3_8) {
                p.outSc = 1.f / vScale; vsg.ok = true;
                checkPvHaccScale(p.outSc, p.n);
                p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
                const int pShift = (pl8.vScaleK > 0) ? 0 : (n > 1400 ? 3 : 0);
                if (pl8.use4x4 && pl8.mode == 2 && pShift == 0) {
                  if (v8tBuf && v8tL == n && rows == (size_t)n && pv8tWillConsume(n, heads, D)) {
                    if (v8tPack && (at & 3) == 0) {
                      const size_t rg4Slice = (r + 3) >> 2;
                      if (qPacked) {
                        const auto qL2Pk = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                        p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                        reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 32u,
                                        { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 32, (uint64_t)n * 32u },
                                        { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2Pk);
                        p.qHp = n;
                        p.qHint = (uint8_t)qHintMode();
                      } else {
                        p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                        reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 128u,
                                        { 128, (uint64_t)n, r }, { 128, (uint64_t)n * 128u },
                                        { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
                      }
                      p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, v8tBuf + (at >> 2) * (size_t)v8tT * 65536u,
                                     { 128, (uint64_t)v8tT * 512, (uint64_t)rg4Slice }, { 128, (uint64_t)v8tT * 65536 },
                                     { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
                      p.pv8t = true;
                      p.pv8tPack = true;
                      p.biasT = biasT;
                      p.vShift = vShift;
                      p.vCorr = vCorr;
                    } else if (!v8tPack) {
                      p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, v8tBuf + at * (size_t)v8tT * 8192u,
                                     { 64, (uint64_t)v8tT * 128, (uint64_t)r }, { 64, (uint64_t)v8tT * 8192 },
                                     { 64, 32, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
                      p.pv8t = true;
                    }
                  } else if (kv16Buf && kv16L == n && rows == (size_t)n && (at & 3) == 0 && kv816PackWillConsume(n, heads, D)) {
                    const size_t rg4Slice = (r + 3) >> 2;
                    if (qPacked) {
                      const auto qL2Pk = l2pEnum(flQL2pEnv >= 0 ? flQL2pEnv : 0);
                      p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                      reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 32u,
                                      { 32, (uint64_t)n, (uint64_t)3 * n + r }, { 32, (uint64_t)n * 32u },
                                      { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2Pk);
                      p.qHp = n;
                      p.qHint = (uint8_t)qHintMode();
                    } else {
                      p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                      reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 128u,
                                      { 128, (uint64_t)n, r }, { 128, (uint64_t)n * 128u },
                                      { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
                    }
                    p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv16Buf + (at >> 2) * (size_t)kv16T * 98304u,
                                   { 128, (uint64_t)kv16T * 768, (uint64_t)rg4Slice }, { 128, (uint64_t)kv16T * 98304 },
                                   { 128, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
                    p.pv8t = false;
                    p.pv8tPack = true;
                    p.biasT = biasT;
                  }
                  if (vShift != 0.f && p.vShift == 0.f) {
                    fprintf(stderr, "flash90: unconsumed 8b V_SHIFT=%g (n=%d)\n", vShift, n); lfExit(1);
                  }
                  if (qPacked && p.qHp == 0) {
                    fprintf(stderr, "flash90: unconsumed 8b Q_PACKED (n=%d)\n", n); lfExit(1);
                  }
                  const int qtp4 = (qt1 + 3) / 4;
                  p.items = qtp4 * rg4 * heads;
                  static const int fl8_1f_g = 1;
                  const bool doGatherE8 = GATE_OUT.wantGatherE8 && (p.approx || vsmoothV8tOn()) && p.pv8t && p.pv8tPack && p.outSc >= 16.f &&
                                          (rows == (size_t)n) && (fl8_1f_g != 0) &&
                                          (at == 0 ? (per >= rows || (per & 3) == 0) : GATE_OUT.gatherE8);
                  if (doGatherE8) {
                    p.out = reinterpret_cast<uint8_t*>(out) + at * ors;
                    GATE_OUT.gatherE8 = true;
                  }
#if LF_ROWCOL8
                  else failE8Buf("streamRows8_4x4_half");
#endif
                  const bool useRh8Run = (p.qHp > 0 && qOrderMode() != 0 && s8RhEnv < 0) ? false : useRh8;
#if LF_FL_SP_PASSES != 0
#if LF_FL_SP_QK
                  if (SPARSE_QK_PASS && GATE_OUT.sparseOk && p.approx && p.pv8t && p.pv8tPack && p.outSc >= 16.f &&
                      at == 0 && p.rows == p.n && p.n >= 769 && p.n <= 2048 && p.heads == 4 && !qBias &&
                      v8tBuf && v8tT == (p.n + BK - 1) / BK) {
                    p.spQ = reinterpret_cast<const uint8_t*>(qkvg);
                    p.spK = v8tBuf;
                    p.spBuf = spBufDev();
                  }
#endif
#if LF_FL_SP_SEER != 0
#if LF_FL8_SP_SEER_4K != 0
                  uint32_t* meanMask = seer::metaDev16().spBuf64;
                  if (SPARSE_PASS && seerReady && meanMask) {
                    // These producers wrote means, never #956's key boxes.
                    // A rejected selector must leave this launch dense.
                    p.spBuf = nullptr;
                    p.spPrebuilt = false;
                    if (GATE_OUT.sparseOk && p.approx && (p.pv8t || (LF_AF2_SEER8_ON && seer::af2V16(PV8T_REFUSED))) && p.pv8tPack && p.outSc >= 16.f &&
                        p.rows == p.n && p.n >= seer::mean8MinN(p.n) && p.n <= seer::MAX_N16 && p.heads == 4 &&
                        !qBias && ((p.n + BQ - 1) / BQ) >= 4 && ((p.n + BQ - 1) / BQ) <= seer::MAX_TILES16 &&
#if LF_FL_SEER_JOINT
                        (SEER_JOINT_MODEL ? seer::launchJointMeanSelector(bias, p.biasT, p.n, stride, p.heads, true, STREAM, seer::mean8MinN(p.n)) :
#else
                        (
#endif
                         seer::launchMeanSelector(bias, p.biasT, p.n, stride, p.heads, STREAM, LF_FL8_SEER_4K_MIN_N, LF_FL8_SEER_4K_K))) {
                      p.spBuf = meanMask;
                      p.spPrebuilt = true;
#if LF_FL8_SEER_SHORT
                      p.spJoint = SEER_JOINT_MODEL && seer::short8Band(p.n);
#endif
                    }
                  } else
#endif
                  if (SPARSE_PASS && seerReady && GATE_OUT.sparseOk && p.approx && p.pv8t && p.pv8tPack && p.outSc >= 16.f &&
                      p.rows == p.n && p.n >= LF_FL_SP_MIN_N && p.n <= seer::MAX_N && p.heads == 4 &&
                      !qBias && ((p.n + BQ - 1) / BQ) >= 4 && ((p.n + BQ - 1) / BQ) <= 32) {
                    uint32_t* sp = spBufDev();
                    seer::launchSelector(bias, p.biasT, p.n, stride, p.heads, sp, STREAM);
                    p.spBuf = sp;
                    p.spPrebuilt = true;
                  } else if (SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.pv8t && p.pv8tPack && p.outSc >= 16.f &&
                      p.rows == p.n && p.n >= LF_FL_SP_MIN_N && p.heads <= 16 &&
                      ((p.n + BQ - 1) / BQ) >= 4 && ((p.n + BQ - 1) / BQ) <= 32) {
#if LF_FL8_SP_SEER_4K != 0
                    // The bias-only selector overwrites the format tag and
                    // the mask in this stream. Avoid cudaMalloc in capture.
                    static_assert(seer::SP_BUF64_BYTES >= seer::SP_BUF_BYTES);
                    p.spBuf = meanMask ? meanMask : spBufDev();
#else
                    p.spBuf = spBufDev();
#endif
                  }
#else
                  if (SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.pv8t && p.pv8tPack && p.outSc >= 16.f &&
                      p.rows == p.n && p.n >= LF_FL_SP_MIN_N && p.heads <= 16 &&
                      ((p.n + BQ - 1) / BQ) >= 4 && ((p.n + BQ - 1) / BQ) <= 32) {
                    p.spBuf = spBufDev();
                  }
#endif
#if LF_FL_SP_128TILE != 0
                  if (!p.spBuf && SPARSE_PASS && GATE_OUT.sparseOk && p.approx && !p.pv8t && !p.pv8tPack &&
                      p.outSc >= 16.f && !PV_HACC_OFF && !PV_HACC_HOLD && !qBias && !p.gate8 && !irs &&
                      p.n >= sp128::MIN_N && p.n <= sp128::MAX_N && p.heads == 4 && sp128Allowed()) {
                    if (GATE_OUT.row0 == 0 && at == 0) { sp128::meta().resetBias(); }
                    if (sp128::launchSelector(qkvg + at * n * 4 * W, nullptr, bias, p.biasT, p.n, (int)r,
                                              GATE_OUT.row0 + (int)at, stride, p.heads, sp128::IN_K8Q8,
                                              0, sp128::QK_LOGIT_CORR, STREAM, failSp128Launch)) {
                      p.spBuf = sp128::meta().spBuf;
                      p.spPrebuilt = true;
                    }
                  }
#endif
#endif
#if LF_AF2_SEER8_ON
                  if (p.spBuf && p.spBuf == seer::af2Mask8) {
                    CK(cudaMemsetAsync(seer::af2Ticket8(), 0, sizeof(uint32_t), STREAM));
                  }
#endif
#if LF_AF2_SP != 0 && LF_FL_SP_SEER != 0
                  if (!p.spBuf && AF2_SP_FN && p.approx && !PV_HACC_OFF && !PV_HACC_HOLD && !qBias &&
                      p.outSc >= 16.f && p.rows <= p.n && !(p.pv8t && !p.pv8tPack) && (at & 7) == 0) {
                    const bool qCompact8 = (p.pv8tPack && !qPacked);
                    const void* qPtr8 = p.pv8tPack
                        ? (qPacked ? static_cast<const void*>(reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 32u)
                                   : static_cast<const void*>(reinterpret_cast<const uint8_t*>(qkvg) + at * (size_t)n * 128u))
                        : static_cast<const void*>(qkvg + at * rowS);
                    const void* kPtr8 = p.pv8tPack
                        ? (p.pv8t
                            ? static_cast<const void*>(v8tBuf + (at >> 2) * (size_t)v8tT * 65536u)
                            : static_cast<const void*>(kv16Buf + (at >> 2) * (size_t)kv16T * 98304u))
                        : static_cast<const void*>(qkvg + at * rowS);
                    const int kT8 = p.pv8tPack ? (p.pv8t ? v8tT : kv16T) : 0;
                    if (uint32_t* spAf2 = AF2_SP_FN(
                            AF2_SP_CTX, qPtr8, kPtr8, bias, stride, p.biasT,
                            p.n, p.rows, p.heads, true, p.pv8t, p.pv8tPack, p.qHp != 0, qCompact8,
                            kT8, rg4, p.qHp, 1.0f, 1, 2, 0, STREAM, usePdl3)) {
                      CK(cudaGetLastError());
                      CK(cudaMemsetAsync(seer::af2SoftTicket, 0, sizeof(uint32_t), STREAM));
                      p.spBuf = spAf2;
                      p.spPrebuilt = true;
                    }
                  }
#endif
                  if ((LF_FL_SEER_L2 & 1) && p.spBuf && n <= 1024)
                    p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                 { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2pEnum(0));
                  launchStreamRows8_4x4TU(p, sms, last, useRh8Run, doGatherE8 ? 10 : pl8.mode, pShift, STREAM, usePdl3, PV8_E5_MODEL && p.n >= PV8_E5_FROM);
                } else {
#if LF_ROWCOL8
                  failE8Buf("streamRows8_4x3");
#endif
                  const int nPair = (qt1 % 3 == 0) ? 0 : (qt1 % 3 == 2) ? 1 : 2;
                  const int qtp3 = (qt1 - 2 * nPair) / 3 + nPair;
                  p.items = qtp3 * rg4 * heads;
                  if (!launchStreamRows8_4x3TU(p, sms, last, useRh8, pl8.mode, pShift, STREAM, usePdl3))
                    failLong4xDomain("streamRows8_4x3", p.n, p.rows, p.heads);
                }
              } else {
#if LF_ROWCOL8
                failE8Buf("streamRows8_4x2");
#endif
                p.items = qtp * rg4 * heads;
                if (pl8.mode == 1 || pl8.mode == 2) {
                  p.outSc = 1.f / vScale; vsg.ok = true;
                  checkPvHaccScale(p.outSc, p.n);
                  p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
                } else if (vScale != 1.f) {
                  fprintf(stderr, "flash90: scaled V reached FP32 8b 4x2 kernel (n=%d)\n", p.n); lfExit(1);
                }
                if (!launchStreamRows8_4x2TU(p, sms, last, useRh8, sOddSolo && ((qt1 & 1) != 0), pl8.mode, STREAM, usePdl3))
                  failLong4xDomain("streamRows8_4x2", p.n, p.rows, p.heads);
              }
              continue;
            }
#endif
#if LF_ROWCOL8
            failE8Buf("post_stream8");
#endif
            // Resident bias past 512 tokens to 832 (GH200 a46c225 / H100A 72d8ae5; AF3_FL_RBL=0 off)
            static const bool rbLong = true;
            if (rb && rbLong && n > 512 && n <= 13 * BK) {
              if (sms == 114 && heads == 4 && r == (size_t)n && n >= 593 && n <= 624) {
                // Unreachable: s8_4x2Env is fixed true and stream8(n) (n >= 449) already continued above.
                fprintf(stderr, "flash90: unreachable tenTiles<true> (n=%d)\n", n);
                lfExit(1);
              }
              if (sms == 114 && heads == 4 && n >= 721 && r >= 96) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
                launchBalancedQueriesTU(p, sms, true, STREAM, usePdl3);
#else
                balancedQueries<true>(p, sms);
#endif
                continue;
              }
              const int g1 = std::min(heads * rg4, sms / qt1);
              if (g1 >= heads && heads * rg4 >= g1) {
                using LL = RBLay<4, 3, 32, true, false, true, true, false, 13>;
                static_assert(LL::BYTES <= 232448, "flash90 RB long smem");
                auto launch = [&](auto shortKeys) {
                  constexpr bool tail = decltype(shortKeys)::value;
                  auto kernel = flash90K<4, 3, FlOut<OT>, 1, 32, true, false, true, true, true, false, tail, 13>;
                  static LF_TLS bool ready = false;
                  if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
                  kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
                };
                if (shortTail(sms) && (n - 1) % BK < 16) launch(std::true_type{});
                else launch(std::false_type{});
                continue;
              }
            }
            if (sms == 114 && heads == 4 && n > 13 * BK && n <= 1400) {
              const int last = (n - 1) % BK + 1;
              if (n >= 833 && n <= 896) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
                launchBalancedQueriesTU(p, sms, true, STREAM, usePdl3);
#else
                if (last <= 16) longBias<true, 16>(p, sms);
                else if (last <= 32) longBias<true, 32>(p, sms);
                else longBias<true, BK>(p, sms);
#endif
                continue;
              }
              if (n >= 961 && n <= 1024) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
                launchKeepKVTU(p, true, last, STREAM, usePdl3);
#else
                if (last <= 16) keepKV<true, 16>(p);
                else if (last <= 32) keepKV<true, 32>(p);
                else keepKV<true, BK>(p);
#endif
                continue;
              }
              static const bool pair8On = true;
              const bool useQq8 = pair8On && (qt1 == 18 || qt1 == 20 || (qt1 == 22 && last <= 48));
              const int prefix8 = (qt1 == 17 || qt1 == 18) ? 16 : ((qt1 == 21 || qt1 == 22) ? 20 : 0);
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
              static const bool s8Rh = true;
              if (useQq8) p.items = qtp * rg2 * heads;
              launchStreamRows8TU(p, sms, last, prefix8, useQq8, s8Rh, STREAM, usePdl3);
#else
              if (useQq8) {
                p.items = qtp * rg2 * heads;
                if (qt1 == 18) streamPairGrid8<18>(p, sms);
                else if (qt1 == 20) streamPairGrid8<20>(p, sms);
                else streamPairGrid8<22>(p, sms);
                continue;
              }
              auto stream8 = [&](auto prefix) {
                constexpr int full = decltype(prefix)::value;
                if (last <= 16) streamRows8<false, 16, full>(p, sms);
                else if (last <= 32) streamRows8<false, 32, full>(p, sms);
                else if (last <= 48) streamRows8<false, 48, full>(p, sms);
                else streamRows8<false, BK, full>(p, sms);
              };
              if (prefix8 == 16) stream8(std::integral_constant<int, 16>{});
              else if (prefix8 == 20) stream8(std::integral_constant<int, 20>{});
              else stream8(std::integral_constant<int, 0>{});
#endif
              continue;
            }
            // n > 512 (or AF3_FL_RB=0): 2 rows x 2 qt, 4 stages, ROW_HEADS=true + shortTail (bit-exact)
            p.items = qtp * rg2 * heads;
            using LS = RBLay<4, 4, 32, true, true, true, false>;
            auto launchS = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 4, FlOut<OT>, 1, 32, true, true, true, false, false, false, tail, 8, true>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LS::BYTES)); ready = true; }
              kernel<<<(unsigned)std::min(p.items, sms), LS::THREADS, LS::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launchS(std::true_type{});
            else launchS(std::false_type{});
            continue;
          }
          // K8 with f16 queries (AF2, or AF3_Q8=0): RB 4-stage to 512 tokens at even query-tile counts, else 2 rows x 2 qt 4-stage
          if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
            using LA = RBLay<4, 4, 32, true, true, false, true>;
            static LF_TLS bool attrRBA = false;
            if (!attrRBA) { CK(cudaFuncSetAttribute((flash90K<4, 4, FlOut<OT>, 1, 32, true, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA::BYTES)); attrRBA = true; }
            flash90K<4, 4, FlOut<OT>, 1, 32, true, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LA::THREADS, LA::BYTES, STREAM>>>(p);
            continue;
          }
          p.items = qtp * rg2 * heads;
          using LA4 = RBLay<4, 4, 32, true, true, false, false>;
          static LF_TLS bool attr8S = false;
          if (!attr8S) { CK(cudaFuncSetAttribute((flash90K<4, 4, FlOut<OT>, 1, 32, true, true, false, false, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LA4::BYTES)); attr8S = true; }
          flash90K<4, 4, FlOut<OT>, 1, 32, true, true, false, false, false><<<(unsigned)std::min(p.items, sms), LA4::THREADS, LA4::BYTES, STREAM>>>(p);
          continue;
        }
      }
      // Gated Q8/K8/G8 D=32 models (Protenix-2 / IntelliFold-2 / OpenDDE / Mol-1 from gin256K<8, true>, both half and bf16 out)
      // In standalone cf-af2 (LF_AF2_ONLY=1), every gated E8 caller dispatches through runGated8<32> (uint8_t output).
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
#if LF_AF2_ONLY_ON
        fprintf(stderr, "flash90: gated E8 non-u8 D=32 attention unavailable in LF_AF2_ONLY (rebuild with LF_AF2_ONLY=0)\n");
        lfExit(1);
#else
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
#if LF_FLASH90_GATED_SHORT && (defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU))
        if (rb && sms >= 114 && n >= 129 && n <= 256 && !irs && posS == 4 * W && rowS == (size_t)n * posS && !GATE_OUT.kvPack) {
#if defined(LF_FLASH90_TU)
          const bool sgPdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#else
          const bool sgPdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
#endif
          const int okind = std::is_same_v<OT, half> ? 1 : (std::is_same_v<OT, __nv_bfloat16> ? 2 : 0);
#if LF_FLASH90_GATED_HACC
          unsigned* sgOvf = nullptr;
#ifdef LF_D32_PVOVF
          sgOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
          if (p.approx && pv8ApproxOn() && !PV_HACC_OFF && !PV_HACC_HOLD) sgOvf = pvOvfDev();
#endif
          if (p.approx && pv8ApproxOn() && sgOvf != nullptr) {
#if !defined(LF_D32_PVOVF) && !defined(LF_FLASH90_TU)
            PV_HACC_USED = true;
#endif
            if (launchShortGated32HaccTU(true, okind, qkvg + at * rowS, bias, stride, out + at * ors,
                                         n, heads, r, scale, ors, ops, 1.f, sgOvf, sms, STREAM, sgPdl3)) continue;
          }
#endif
          if (launchShortGated32TU(true, okind, qkvg + at * rowS, bias, stride, out + at * ors,
                                   n, heads, r, scale, ors, ops, 1.f, sms, STREAM, sgPdl3)) continue;
        }
#endif
#if LF_FLASH90_GATED_MED && (defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU))
        if (rb && sms >= 114 && n >= 257 && n <= 512 && !irs && posS == 4 * W && rowS == (size_t)n * posS && !GATE_OUT.kvPack) {
#if defined(LF_FLASH90_TU)
          const bool mgPdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#else
          const bool mgPdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
#endif
          const int okind = std::is_same_v<OT, half> ? 1 : (std::is_same_v<OT, __nv_bfloat16> ? 2 : 0);
#if LF_FLASH90_GATED_HACC
          unsigned* mgOvf = nullptr;
#ifdef LF_D32_PVOVF
          mgOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
          if (p.approx && pv8ApproxOn() && !PV_HACC_OFF && !PV_HACC_HOLD) mgOvf = pvOvfDev();
#endif
          if (p.approx && pv8ApproxOn() && mgOvf != nullptr) {
#if !defined(LF_D32_PVOVF) && !defined(LF_FLASH90_TU)
            PV_HACC_USED = true;
#endif
            if (launchMedGated32HaccTU(true, okind, qkvg + at * rowS, bias, stride, out + at * ors,
                                       n, heads, r, scale, ors, ops, 1.f, mgOvf, sms, STREAM, mgPdl3)) continue;
          }
#endif
          if (launchMedGated32TU(true, okind, qkvg + at * rowS, bias, stride, out + at * ors,
                                 n, heads, r, scale, ors, ops, 1.f, sms, STREAM, mgPdl3)) continue;
        }
#endif
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        static const bool mixedGOn = true;
        if (mixedGOn && rb && sms >= 114 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
          const bool ok = (qt1 == 5) ? mixedQueriesGated<true, OT, 5>(p, sms)
                        : (qt1 == 7) ? mixedQueriesGated<true, OT, 7>(p, sms)
                                     : mixedQueriesGated<true, OT, 9>(p, sms);
          if (ok) continue;
        }
        if (rb && n <= 512) {
          auto residentG = [&](auto paired, unsigned blocks) {
            constexpr bool two = decltype(paired)::value;
            using Layout = RBLay<4, 4, 32, true, two, true, true, true>;
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 4, FlOut<OT>, 1, 32, true, two, true, true, !two, true, tail>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
              kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launch(std::true_type{});
            else launch(std::false_type{});
          };
          const int g1 = std::min(heads * rg4, sms / qt1);
          if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
            residentG(std::false_type{}, (unsigned)(g1 * qt1));
            continue;
          }
          if (nc <= sms && rg2 >= 1) {
            residentG(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
            continue;
          }
        }
        static const bool rbLongG = true;
        if (rb && rbLongG && n > 512 && n <= 13 * BK) {
          const int g1 = std::min(heads * rg4, sms / qt1);
          if (g1 >= heads && heads * rg4 >= g1) {
            using LLG = RBLay<4, 3, 32, true, false, true, true, true, 13>;
            static_assert(LLG::BYTES <= 232448, "flash90 RB long gated smem");
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<4, 3, FlOut<OT>, 1, 32, true, false, true, true, true, true, tail, 13>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LLG::BYTES)); ready = true; }
              kernel<<<(unsigned)(g1 * qt1), LLG::THREADS, LLG::BYTES, STREAM>>>(p);
            };
            if (shortTail(sms) && (n - 1) % BK < 16) launch(std::true_type{});
            else launch(std::false_type{});
            continue;
          }
        }
        p.items = qtp * rg2 * heads;
        using LGS = RBLay<4, 4, 32, true, true, true, false, true>;
        auto launchGS = [&](auto shortKeys) {
          constexpr bool tail = decltype(shortKeys)::value;
          auto kernel = flash90K<4, 4, FlOut<OT>, 1, 32, true, true, true, false, false, true, tail, 8, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
          kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
        };
        if (shortTail(sms) && n >= 128 && (n - 1) % BK < 16) launchGS(std::true_type{});
        else launchGS(std::false_type{});
        continue;
#endif
      }
      // Gated f16 D=32 models (OpenDDE / Mol-1 / Protenix-2 / IntelliFold-2, both half and bf16 out):
      // general-heads MIXED RB at odd query-tile counts (qt1 = 5, 7, 9) with 16-key tail, else resident bias to 512 at even qt1.
      if constexpr (!std::is_same_v<OT, uint8_t>) {
#if LF_FLASH90_GATED_SHORT && (defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU))
        if (rb && sms >= 114 && !p.noGate && !GATE_OUT.k8 && !qBias && !qPreIn && !qBytes &&
            n >= 129 && n <= 256 && !irs && posS == 4 * W && rowS == (size_t)n * posS && !GATE_OUT.kvPack) {
#if defined(LF_FLASH90_TU)
          const bool sgPdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#else
          const bool sgPdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
#endif
          const int okind = std::is_same_v<OT, half> ? 1 : 2;
#if LF_FLASH90_GATED_HACC
          unsigned* sgOvf = nullptr;
#ifdef LF_D32_PVOVF
          sgOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
          if (p.approx && pv8ApproxOn() && !PV_HACC_OFF && !PV_HACC_HOLD) sgOvf = pvOvfDev();
#endif
          if (p.approx && pv8ApproxOn() && sgOvf != nullptr) {
#if !defined(LF_D32_PVOVF) && !defined(LF_FLASH90_TU)
            PV_HACC_USED = true;
#endif
            if (launchShortGated32HaccTU(false, okind, qkvg + at * rowS, bias, stride, out + at * ors,
                                         n, heads, r, scale, ors, ops, 1.f, sgOvf, sms, STREAM, sgPdl3)) continue;
          }
#endif
          if (launchShortGated32TU(false, okind, qkvg + at * rowS, bias, stride, out + at * ors,
                                   n, heads, r, scale, ors, ops, 1.f, sms, STREAM, sgPdl3)) continue;
        }
#endif
#if LF_FLASH90_GATED_MED && (defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU))
        if (rb && sms >= 114 && !p.noGate && !GATE_OUT.k8 && !qBias && !qPreIn && !qBytes &&
            n >= 257 && n <= 512 && !irs && posS == 4 * W && rowS == (size_t)n * posS && !GATE_OUT.kvPack) {
#if defined(LF_FLASH90_TU)
          const bool mgPdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#else
          const bool mgPdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
#endif
          const int okind = std::is_same_v<OT, half> ? 1 : 2;
#if LF_FLASH90_GATED_HACC
          unsigned* mgOvf = nullptr;
#ifdef LF_D32_PVOVF
          mgOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
          if (p.approx && pv8ApproxOn() && !PV_HACC_OFF && !PV_HACC_HOLD) mgOvf = pvOvfDev();
#endif
          if (p.approx && pv8ApproxOn() && mgOvf != nullptr) {
#if !defined(LF_D32_PVOVF) && !defined(LF_FLASH90_TU)
            PV_HACC_USED = true;
#endif
            if (launchMedGated32HaccTU(false, okind, qkvg + at * rowS, bias, stride, out + at * ors,
                                       n, heads, r, scale, ors, ops, 1.f, mgOvf, sms, STREAM, mgPdl3)) continue;
          }
#endif
          if (launchMedGated32TU(false, okind, qkvg + at * rowS, bias, stride, out + at * ors,
                                 n, heads, r, scale, ors, ops, 1.f, sms, STREAM, mgPdl3)) continue;
        }
#endif
        static const bool mixedGOn16 = true;
        if (mixedGOn16 && rb && sms >= 114 && !p.noGate && !GATE_OUT.k8 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
          if (qt1 >= 7) {
            const cuuint64_t shape[] = {(uint64_t)W, (uint64_t)n, 4, r};
            const cuuint64_t pitch[] = {(uint64_t)posS * 2, (uint64_t)W * 2, (uint64_t)rowS * 2};
            const cuuint32_t box[] = {32, BK, 2, 1}, step[] = {1, 1, 1, 1};
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * rowS), shape, pitch, box, step,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 MG K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
          }
          if (qt1 == 9) {
            p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                               { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
          }
          const bool ok = (qt1 == 5) ? mixedQueriesGated<false, OT, 5>(p, sms)
                        : (qt1 == 7) ? mixedQueriesGated<false, OT, 7>(p, sms)
                                     : mixedQueriesGated<false, OT, 9>(p, sms);
          if (ok) continue;
        }
      }
      if (rb && n <= 512 && nc <= sms && rg2 >= 1 && (qt1 & 1) == 0) {
        using LP = RBLay<4, 3, 32, false, true, false, true>;
        static LF_TLS bool attrRBP = false;
        if (!attrRBP) { CK(cudaFuncSetAttribute((flash90K<4, 3, FlOut<OT>, 1, 32, false, true, false, true, false>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LP::BYTES)); attrRBP = true; }
        flash90K<4, 3, FlOut<OT>, 1, 32, false, true, false, true, false><<<(unsigned)std::min((long long)nc * rg2, (long long)sms), LP::THREADS, LP::BYTES, STREAM>>>(p);
        continue;
      }
    }
    if constexpr (D == 64 && R == 2 && NST == 3 && MB == 1) {
      static const bool rb = true;
      static const bool m64 = true;
      const int qt1 = (n + BQ - 1) / BQ, rg2 = (int)((r + 1) / 2);
      if (!p.noGate && GATE_OUT.k8 && GATE_OUT.q8) {
        if (qBias || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) { fprintf(stderr, "flash90: gated D=64 e4m3 queries written for another scale or under a query bias\n"); lfExit(1); }
        GATE_OUT.att = true;
        const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
        const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
        p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
          launchMixedStream64<true, OT>(p, sms);
          continue;
        }
        const bool useShort = shortTail(sms) && n >= 128 && (n - 1) % BK < 16;
        // Legacy group64 (3Q/2x2) removed: m64 is fixed true above and fl90::use requires rows >= 64 (per = 1<<20),
        // so any hypothetical r < 4 falls cleanly through to L64R / L64S below.
        if (rb && n <= 512) {
          const int g1 = std::min(heads * rg2, sms / qt1);
          if (g1 >= heads && heads * rg2 >= g1) {
            using L64R = RBLay<2, 4, 64, true, false, true, true, true>;
            auto launch = [&](auto shortKeys) {
              constexpr bool tail = decltype(shortKeys)::value;
              auto kernel = flash90K<2, 4, FlOut<OT>, 1, 64, true, false, true, true, true, true, tail>;
              static LF_TLS bool ready = false;
              if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
              kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
            };
            if (useShort) launch(std::true_type{}); else launch(std::false_type{});
            continue;
          }
        }
        using L64S = RBLay<2, 4, 64, true, false, true, false, true>;
        static LF_TLS bool attr64S = false;
        if (!attr64S) { CK(cudaFuncSetAttribute((flash90K<2, 4, FlOut<OT>, 1, 64, true, false, true, false, false, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); attr64S = true; }
        flash90K<2, 4, FlOut<OT>, 1, 64, true, false, true, false, false, true><<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
        continue;
      }
      if (GATE_OUT.vScale != 1.f) {                // (gin256F16 wrote the values scaled: d64f16VScale)
        if (!std::is_same_v<OT, __nv_bfloat16> || heads != 4 || p.noGate || qBias || posS != 4 * W) { fprintf(stderr, "flash90: scaled V for 64-wide heads reached another output\n"); lfExit(1); }
        GATE_OUT.att = true;
        p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, { (uint64_t)4 * W, (uint64_t)n, r }, { (uint64_t)4 * W * 2, (uint64_t)rowS * 2 },
                          { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.gate8 = reinterpret_cast<const uint8_t*>(qkvg + at * rowS);
        p.outSc = 1.f / GATE_OUT.vScale;
#if defined(LF_D16_PVOVF)
        p.pvOvf = d16PvOvf();
#else
        p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
#endif
        launchStream64x4x2TU(p, false, sms, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
        continue;
      }
      // D=64 FP16 (--no-fp8 Chai-1): 2Q x 2R overlapped streaming with RS-Q, separate O_Q/O_G & L2_NONE on K/V (LF_FL64_2X2=0 for mixedStream64).
      if constexpr (std::is_same_v<OT, __nv_bfloat16>) {
        if (LF_FL64_2X2 && !p.noGate && !qBias && posS == 4 * W && sms >= 114 && qt1 >= 3 && (int)r >= 4) {
          Params q = p;
#if LF_BILINEAR_QK_D32 != 0
          if (qk32Attn) {
            const size_t rowS3 = (size_t)n * 3 * W;
            q.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS3, { (uint64_t)3 * W, (uint64_t)n, r },
                            { (uint64_t)3 * W * 2, (uint64_t)rowS3 * 2 }, { 32, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_64B,
                            CU_TENSOR_MAP_L2_PROMOTION_NONE);
            q.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS3, { (uint64_t)3 * W, (uint64_t)n, r },
                            { (uint64_t)3 * W * 2, (uint64_t)rowS3 * 2 }, { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_NONE);
            q.mg  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS3, { (uint64_t)3 * W, (uint64_t)n, r },
                            { (uint64_t)3 * W * 2, (uint64_t)rowS3 * 2 }, { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_NONE,
                            CU_TENSOR_MAP_L2_PROMOTION_NONE);
            q.qk32 = true;
          } else
#endif
          {
            q.mq = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, { (uint64_t)4 * W, (uint64_t)n, r },
                           { (uint64_t)4 * W * 2, (uint64_t)rowS * 2 }, { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_NONE);
            if (!LF_CHAI_GIN256_QBYTES || !qBytes) {
              q.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, { (uint64_t)4 * W, (uint64_t)n, r },
                             { (uint64_t)4 * W * 2, (uint64_t)rowS * 2 }, { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_NONE,
                             CU_TENSOR_MAP_L2_PROMOTION_NONE);
            }
          }
          q.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                         { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B,
                         n <= 1024 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE);
#ifdef LF_D16_PVOVF
          q.pvOvf = d16PvOvf();
#elif !defined(LF_FLASH90_TU)
          if (q.approx && !PV_HACC_OFF && !PV_HACC_HOLD) { q.pvOvf = pvOvfDev(); PV_HACC_USED = true; }
#endif
          const bool haccq = LF_FLASH64_PVHACC && q.approx && q.pvOvf != nullptr;
#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES
          if (qBytes) {
#if LF_BILINEAR_QK_D32 != 0
            if (qk32Attn) { fprintf(stderr, "flash90: D=64 Q_BYTES incompatible with QK32 (n=%d)\n", n); lfExit(1); }
#endif
            if (!haccq) { fprintf(stderr, "flash90: D=64 Q_BYTES requires HACC 2x2 (n=%d, r=%zu)\n", n, r); lfExit(1); }
            q.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * rowS, { (uint64_t)8 * W, (uint64_t)n, r }, { (uint64_t)8 * W, (uint64_t)rowS * 2 }, { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
            q.mg  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * rowS, { (uint64_t)8 * W, (uint64_t)n, r }, { (uint64_t)8 * W, (uint64_t)rowS * 2 }, { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE);
            q.qPre = true; q.qBytes = true; qbg.ok = true;
          }
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL64_SEER != 0
#if LF_FL64_SEER_H8
          const bool d64SeerOk = (heads == 4 && haccq) || (heads == 8 && (haccq || (PV_HACC_REFUSED && !PV_HACC_HOLD)));
          if (d64SeerOk && SPARSE_PASS && GATE_OUT.sparseOk && rowS == (size_t)n * 4 * W) {
            cudaError_t spErr = cudaSuccess;
            const bool spBuilt =
#if LF_BILINEAR_QK_D32 != 0
                seer::launchD64MeanSelector(qkvg + at * (q.qk32 ? (size_t)n * 3 * W : rowS), bias, n, (int)r, GATE_OUT.row0 + (int)at,
                                            stride, heads, false, q.qPre ? 1.f : (scale * LOG2E), STREAM,
                                            LF_FL64_SEER_MIN_N, LF_FL64_SEER_K, q.qk32, &spErr);
#else
                seer::launchD64MeanSelector(qkvg + at * rowS, bias, n, (int)r, GATE_OUT.row0 + (int)at,
                                            stride, heads, false, q.qPre ? 1.f : (scale * LOG2E), STREAM,
                                            LF_FL64_SEER_MIN_N, LF_FL64_SEER_K, &spErr);
#endif
            if (spErr != cudaSuccess) {
              D64_LAST_ERR = spErr;
              D64_LAST_WHERE = "launchD64MeanSelector(16b)";
              return;
            }
            if (spBuilt) {
              q.spBuf = seer::metaDevD64().spBuf64;
              q.spPrebuilt = true;
              q.spTicket = seer_d64::dynTicketEnabled() ? seer::metaDevD64().spTicket : nullptr;
            }
          }
#else
          if (haccq && SPARSE_PASS && GATE_OUT.sparseOk && heads == 4 &&
              rowS == (size_t)n * 4 * W &&
#if LF_BILINEAR_QK_D32 != 0
              seer::launchD64MeanSelector(qkvg + at * (q.qk32 ? (size_t)n * 3 * W : rowS), bias, n, (int)r, GATE_OUT.row0 + (int)at,
                                          stride, heads, false, q.qPre ? 1.f : (scale * LOG2E), STREAM,
                                          LF_FL64_SEER_MIN_N, LF_FL64_SEER_K, q.qk32)
#else
              seer::launchD64MeanSelector(qkvg + at * rowS, bias, n, (int)r, GATE_OUT.row0 + (int)at,
                                          stride, heads, false, q.qPre ? 1.f : (scale * LOG2E), STREAM)
#endif
              ) {
            q.spBuf = seer::metaDevD64().spBuf64;
            q.spPrebuilt = true;
          }
#endif
#endif
#if LF_FL64_SEER_H8
          {
            const cudaError_t kErr = launchStream64x2x2TU(q, false, haccq, sms, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
            if (kErr != cudaSuccess) {
              D64_LAST_ERR = kErr;
              D64_LAST_WHERE = "launchStream64x2x2TU(16b)";
              return;
            }
          }
#else
          launchStream64x2x2TU(q, false, haccq, sms, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
#endif
          continue;
        }
      }
      // D=64 FP16 (--no-fp8 Chai-1): four-warpgroup streaming 2Q x 2R + odd 1Q x 4R (legacy group64 removed; r < 4 falls through to flash90K<2,3>).
      if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
        launchMixedStream64<false, OT>(p, sms);
        continue;
      }
    }
    // (opus-55-opt-h100 ce54290) 16-bit D=32 resident bias at R=5 where 5 key tiles hold the bias (<= 320 tokens):
    // 21 warps/SM for 17 via setmaxnreg producer group (24 / 88 regs). AF3_FL_R5=0 for the 4-group form.
    if constexpr (D == 32 && R == 4 && NST == 3 && MB == 1 && !std::is_same_v<OT, uint8_t>) {
      static const bool r5 = true;
      static const bool rb5 = true;
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + 4) / 5), sms / qt);
      if (r5 && rb5 && sms == 114 && r >= 64 && n >= 193 && qt <= 5 && groups >= heads) {
        p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + 4) / 5) * heads);
        auto launch = [&](auto tail) {
          using Layout = RBLay<5, 3, 32, false, false, false, true, false, 5>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 five-group shared memory");
          auto kernel = flash90K<5, 3, FlOut<OT>, 1, 32, false, false, false, true, true, false, decltype(tail)::value, 5>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)(groups * qt), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if ((n - 1) % BK < 16) launch(std::true_type{});
        else launch(std::false_type{});
        continue;
      }
    }
    if constexpr (D == 32 && R * D == 128 && NST == 3 && MB == 1) {
      // H100A 9f03227: pin up to 10 FP16 bias tiles for odd D=32 query counts.
      // (D=64 with sms >= 114, r >= 64, n >= 193 is unconditionally caught by launchMixedStream64 above.)
      constexpr bool resident = true;
      constexpr int capacity = 10;
      static const bool rb = true;
      const int qt = (n + BK - 1) / BK;
      const int groups = std::min(heads * (int)((r + R - 1) / R), sms / qt);
      const bool shortKeys = (n - 1) % BK < 16;
      if (sms >= 114 && r >= 64 && n >= 193 && qt <= capacity &&
          (resident ? (rb && groups >= heads) : shortKeys)) {
        auto launch = [&](auto tail) {
          using Layout = RBLay<R, NST, D, false, false, false, resident, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 FP16 shared memory");
          auto kernel = flash90K<R, NST, FlOut<OT>, MB, D, false, false, false, resident, resident, false, decltype(tail)::value, capacity>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          const int blocks = resident ? groups * qt : std::min(p.items, sms);
          kernel<<<(unsigned)blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) launch(std::true_type{});
        else if constexpr (resident) launch(std::false_type{});
        continue;
      }
    }
    if constexpr (D == 16 && R == 4 && NST == 3 && MB == 1) {
      // Template-stack D=16 attention (OPUS fdfea515 / ca76ec26):
      // - qt >= 16 (or qt == 16): streamRows16_D16_4x2 (2Q x 4R, 4D K/V TMA, reg Q/G, NST=4, QSLOTS=2)
      // - 7 <= qt <= 16: LONG_BIAS BT=16 NST=4 with ZERO_Y, PIPE, PEAKS, 4 tail widths, PDL
      // - qt > 16 fallback: NST=4 streamed with ZERO_Y, PIPE, PEAKS, 4 tail widths, PDL
      // - qt <= 10 (n >= 128): resident bias BT=10 NST=4
      static const bool d16Opt = true;
      static const int d16_4x4 = 1;
      static const int d16_4x4MinQt = 9;
      static const int d16_4x2 = 2; // 0=off, 1=qt==16, 2=qt>=7
      static const bool d16Rb = true;
      static const bool rb16 = true;
      const int qt = (n + BK - 1) / BK;
      const int last = (n - 1) % BK + 1;
      if constexpr (std::is_same_v<OT, half>) {
        if (d16Opt && sms >= 114 && qt >= 7) {
          const int rg4 = (int)((r + 3) / 4);
          if (d16_4x4 && qt >= d16_4x4MinQt) {
            const int qtp4 = (qt + 3) / 4;
            p.items = heads * rg4 * qtp4;
            p.mq = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { 16u, 64u, 4u },
                           CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { 16u, 64u, 4u },
                           CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            const cuuint64_t shape4[] = { W, (cuuint64_t)n, 4u, r };
            const cuuint64_t pitch4[] = { (cuuint64_t)posS * 2, 2 * W, (cuuint64_t)rowS * 2 };
            const cuuint32_t box4[] = { 16u, (cuuint32_t)BK, 2u, 4u }, step4[] = { 1u, 1u, 1u, 1u };
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * rowS), shape4, pitch4, box4, step4,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 streamRows16_D16_4x4 4D K/V map failed (%d)\n", (int)rc); lfExit(1); }
            if (last <= 16)      streamRows16_D16_4x4<16>(p, sms);
            else if (last <= 32) streamRows16_D16_4x4<32>(p, sms);
            else if (last <= 48) streamRows16_D16_4x4<48>(p, sms);
            else                 streamRows16_D16_4x4<BK>(p, sms);
            continue;
          }
          if ((d16_4x2 == 1 && qt == 16) || (d16_4x2 >= 2 && qt >= 7)) {
            const int qtp16 = (qt + 1) / 2;
            p.items = heads * rg4 * qtp16;
            p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * rowS, dims, strides, { 16u, 64u, 4u },
                            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
            const cuuint64_t shape4[] = { W, (cuuint64_t)n, 4u, r };
            const cuuint64_t pitch4[] = { (cuuint64_t)posS * 2, 2 * W, (cuuint64_t)rowS * 2 };
            const cuuint32_t box4[] = { 16u, (cuuint32_t)BK, 2u, 4u }, step4[] = { 1u, 1u, 1u, 1u };
            const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4,
                const_cast<half*>(qkvg + at * rowS), shape4, pitch4, box4, step4,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_32B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 streamRows16_D16_4x2 4D K/V map failed (%d)\n", (int)rc); lfExit(1); }
            if (last <= 16)      streamRows16_D16_4x2<16>(p, sms);
            else if (last <= 32) streamRows16_D16_4x2<32>(p, sms);
            else if (last <= 48) streamRows16_D16_4x2<48>(p, sms);
            else                 streamRows16_D16_4x2<BK>(p, sms);
            continue;
          }
          // Unreachable: d16_4x2 is fixed at 2 and enclosing guard has qt >= 7.
          fprintf(stderr, "flash90: unreachable D=16 long fallback (n=%d, qt=%d)\n", n, qt);
          lfExit(1);
        }
      }
      constexpr int capacity = 10;
      const int groups = std::min(heads * (int)((r + 3) / 4), sms / qt);
      if (rb16 && d16Rb && sms >= 114 && n >= 128 && qt <= capacity && groups >= heads) {
        const bool shortKeys = (n - 1) % BK < 16;
        auto go = [&](auto tailTag) {
          constexpr bool tail = decltype(tailTag)::value;
          using Layout = RBLay<4, 4, 16, false, false, false, true, false, capacity>;
          static_assert(Layout::BYTES <= 232448, "flash90 D=16 RB shared memory");
          auto kernel = flash90K<4, 4, FlOut<OT>, 1, 16, false, false, false, true, true, false, tail, capacity, false, 0, 16, false, false, false, false, false, true>;
          static LF_TLS bool ready = false;
          if (!ready) {
            CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES));
            ready = true;
          }
          kernel<<<(unsigned)(groups * qt), Layout::THREADS, Layout::BYTES, STREAM>>>(p);
        };
        if (shortKeys) go(std::true_type{}); else go(std::false_type{});
        continue;
      }
    }
    flash90K<R, NST, FlOut<OT>, MB, D><<<(unsigned)std::min(p.items, sms * MB), L::THREADS, L::BYTES, STREAM>>>(p);
  }
}
// the shipped form: four rows a block, a ring of three, one block an SM - on a GH200, against flashGrid2R's 64-key form (ms a call,
// rows = tokens; 2,048 at 512 rows; test_flash90): 256 0.070 / 0.083, 384 0.179 / 0.205, 512 0.351 / 0.419, 768 0.983 / 1.202,
// 1,024 2.139 / 2.622, 2,048 3.840 / 5.247 - the outputs identical to the bit. (One to three rows a block and two to four blocks
// an SM were level or behind at every length: 512 0.367-0.391, 1,024 2.33-2.49; a ring of two at four rows 0.391 / 2.40.)
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
// Gated f16 Q, K, V and G at more than four heads (Mol-1, OpenDDE), V at GATE_OUT.vScale: the 4 x 4 kernel, bf16 out through the gates.
// Sparse gated attention. Bit 0 uses 64 B K/V promotion, bit 1 disables Q
// promotion, bit 2 selects head-major order, and bit 3 widens the trial to
// every row-major sparse call. Bit 4 limits the order change to 22 tiles.
// Mode 31 keeps mode 11's order at all other sizes. In particular SplitTail
// assigns its triples by group number, so reordering can change mask unions.
#ifndef LF_FL16_SEER_MAP22
#define LF_FL16_SEER_MAP22 11 // R9, only for a gated call with a prebuilt sparse mask
#endif
inline void runGated16(const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale, size_t ors, size_t ops) {
  const bool qBytes = Q_BYTES; Q_BYTES = false;
#if LF_BILINEAR_QK_D32_ANY
  QK32_ATTN = false;
#endif
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (stride % 8 || rows > (size_t)1 << 20) { fprintf(stderr, "flash90: gated 4 x 4: bias stride %d, %zu rows\n", stride, rows); lfExit(1); }
  GATE_OUT.att = true;
  const size_t W = (size_t)heads * 32;
  Params p{};
  if (qBytes) { p.qPre = true; p.qBytes = true; }
  p.out = out; p.outRowStride = ors; p.outPosStride = ops;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.outSc = 1.f / GATE_OUT.vScale; p.approx = approxExpAllowed();
  p.gate8 = reinterpret_cast<const uint8_t*>(qkvg);
  p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
  p.items = ((n + BQ - 1) / BQ + 3) / 4 * (int)((rows + 3) / 4) * heads;
#if LF_AF2_MSA16_SP_ON
  seer::metaDev16Wide().lastLaunchUsed = false;
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL16_SEER_WIDE != 0
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
  if (seer_wide_safe::STATE.active && !seer_wide_safe::STATE.is8Bit) {
    if (
#if LF_BILINEAR_QK_D16
        !GATE_OUT.qk16 &&
#endif
        SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.outSc >= 16.f &&
        !PV_HACC_OFF && !PV_HACC_HOLD && p.heads > 4 && p.heads <= seer::MAX_H &&
        seer::launchWide16SafeMeanSelector(qkvg, bias, p.n, (int)rows, GATE_OUT.row0, stride, p.heads,
                                           p.qBytes, p.qBytes ? 1.f : (scale * LOG2E), STREAM)) {
      p.spBuf = seer::metaDev16Wide().spBuf64;
      p.spPrebuilt = true;
      seer_wide_safe::recordSparse(seer_wide_safe::STATE.capturing);
    } else {
      seer_wide_safe::recordDense(seer_wide_safe::STATE.capturing);
    }
  } else
#endif
#if LF_BILINEAR_QK_D16
  if (!GATE_OUT.qk16 && SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.outSc >= 16.f &&
#else
  if (SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.outSc >= 16.f &&
#endif
      !PV_HACC_OFF && !PV_HACC_HOLD && p.heads > 4 && p.heads <= seer::MAX_H &&
      seer::launchWide16MeanSelector(qkvg, bias, p.n, (int)rows, GATE_OUT.row0, stride, p.heads,
                                     p.qBytes, p.qBytes ? 1.f : (scale * LOG2E), STREAM)) {
    p.spBuf = seer::metaDev16Wide().spBuf64;
    p.spPrebuilt = true;
#if LF_AF2_MSA16_SP_ON
    seer::metaDev16Wide().lastLaunchUsed = true;
#endif
  }
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0
  if (!p.spBuf && SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.outSc >= 16.f &&
      !PV_HACC_OFF && !PV_HACC_HOLD && p.heads > 4 && p.heads <= sp128::MAX_H &&
      p.n >= sp128::MIN_N && p.n <= sp128::MAX_N && sp128Allowed()) {
    if (GATE_OUT.row0 == 0) { sp128::meta().resetBias(); }
    const int lay16 = p.qBytes ? sp128::IN_Q8_F16 : sp128::IN_F16;
    if (sp128::launchSelector(qkvg, nullptr, bias, p.biasT, p.n, (int)rows, GATE_OUT.row0,
                              stride, p.heads, lay16, 0, p.qBytes ? 1.f : (scale * LOG2E), STREAM, failSp128Launch)) {
      p.spBuf = sp128::meta().spBuf;
      p.spPrebuilt = true;
    }
  }
#endif
  const bool rowDefault = (sms >= 132 && n <= 1400) || n <= 1280;
  int mode = 0;
#if LF_FL16_SEER_MAP22 && LF_FL_SP_PASSES && LF_FL_SP_SEER && LF_FL16_SEER_WIDE
  const bool at22 = (n + BK - 1) / BK == 22;
  if (p.spBuf && rowDefault && ((LF_FL16_SEER_MAP22 & 8) ||
      (heads == 8 && at22 && rows >= 5 && (((rows + 3) / 4) & 1) == 0))) {
    mode = LF_FL16_SEER_MAP22;
    if ((mode & 16) && !at22) mode &= ~4;
  }
#endif
  const bool rowHeads = rowDefault && !(mode & 4);
  const auto l2 = l2pEnum(rowDefault && !(mode & 1) ? 3 : 1);
  const bool sparseCall = p.spBuf != nullptr;
  const auto qL2 = l2pEnum(rowDefault && !(mode & 2) && !(!sparseCall && (LF_FL_SEER_L2 & 8)) ? 3 : 0);
#if LF_BILINEAR_QK_D16
  if (GATE_OUT.qk16) {
    const size_t Wq = (size_t)heads * 16, rowW = 3 * W;
    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, { (uint64_t)Wq, (uint64_t)n, rows },
                    { (uint64_t)rowW * 2, (uint64_t)n * rowW * 2 }, { 16, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
    p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + Wq, { (uint64_t)Wq, (uint64_t)n, rows },
                    { (uint64_t)rowW * 2, (uint64_t)n * rowW * 2 }, { 16, BK, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, l2);
    p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + W, { (uint64_t)W, (uint64_t)n, rows },
                   { (uint64_t)rowW * 2, (uint64_t)n * rowW * 2 }, { 32, BK, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, l2);
    p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads }, { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                   { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2pEnum(n > 1024 ? 0 : 3));
    launchStreamRows16_4x4Qk16TU(p, sms, (n - 1) % BK + 1, rowHeads, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
    return;
  }
#endif
#if LF_WIDE_KV16_PACK
  if (GATE_OUT.kvPack && qBytes && !sparseCall && p.approx && p.outSc >= 16.f && n >= LF_WIDE_KV16_PACK_MIN) {
    const int kvT = (n + BK - 1) / BK;
    const size_t rg4 = (rows + 3) / 4;
    p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.kvPack,
                    { 128, (uint64_t)kvT * (uint64_t)heads * 256u, (uint64_t)rg4 },
                    { 128, (uint64_t)kvT * (uint64_t)heads * 32768u },
                    { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, l2);
    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg),
                    { (uint64_t)(2 * W), (uint64_t)n, rows },
                    { (uint64_t)(2 * W), (uint64_t)n * (uint64_t)(2 * W) },
                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
    p.pv8tPack = true;
  } else {
    if (GATE_OUT.kvPack) {
      fprintf(stderr, "flash90: wide packed KV16 not consumed by runGated16 (qBytes=%d sparse=%d approx=%d outSc=%g n=%d)\n",
              (int)qBytes, (int)sparseCall, (int)p.approx, p.outSc, n);
      lfExit(1);
    }
#endif
  const cuuint64_t shape[] = {(uint64_t)W, (uint64_t)n, 4, rows}, pitch[] = {(uint64_t)4 * W * 2, (uint64_t)W * 2, (uint64_t)n * 4 * W * 2};
  const cuuint32_t box[] = {32, BK, 2, 4}, step[] = {1, 1, 1, 1};
  const CUresult rc = tc5a::encoder()(&p.mk8, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 4, const_cast<half*>(qkvg), shape, pitch, box, step,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) { fprintf(stderr, "flash90 gated K/V tensor map failed (%d)\n", (int)rc); lfExit(1); }
  if (qBytes) {
    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(qkvg), { (uint64_t)8 * W, (uint64_t)n, rows },
                    { (uint64_t)8 * W, (uint64_t)n * 8 * W }, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, qL2);
  } else {
    p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, { (uint64_t)4 * W, (uint64_t)n, rows }, { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 },
                    { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, qL2);
  }
#if LF_WIDE_KV16_PACK
  }
#endif
  p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads }, { (uint64_t)stride * 2, (uint64_t)n * stride * 2 },
                 { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2pEnum(n > 1024 || (sparseCall && (LF_FL_SEER_L2 & 1)) ? 0 : 3));
#if LF_P2_BHINT16
  // Different row groups read the same bias tiles. Leave the tensor map's promotion policy alone.
  p.bHint = P2_BHINT16_MODEL && p.approx && !sparseCall && heads == 8 && n >= 768 && n <= 1024;
#endif
  launchStreamRows16_4x4TU(p, sms, (n - 1) % BK + 1, rowHeads, 2, 0, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
}
#endif
template <class OT, int D = 32>
void runImpl(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
  if constexpr (D == 32 && std::is_same_v<OT, __nv_bfloat16>) {
    if (GATE_OUT.vScale != 1.f && !GATE_OUT.in && !GATE_OUT.k8) { runGated16(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops); return; }
  }
#endif
  // (64-wide heads - chai-1's: an 8 KB K or V tile, two rows a block)
  if constexpr (D == 64) runR<2, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
  else runR<4, 3, OT, 1, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
}

// Gated Q8/K8/G8 direct e4m3 output (for fp8GemmTN output projection on PAIR16 wide/256-channel models).
template <int D>
void runGated8Impl(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  static_assert(D == 32 || D == 64, "runGated8 expects D=32 or D=64");
  if (stride % 8) { fprintf(stderr, "flash90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  if (!GATE_OUT.k8 || !GATE_OUT.q8 || fabsf(scale * LOG2E - GATE_OUT.qs) > 1e-6f * GATE_OUT.qs) {
    fprintf(stderr, "flash90: runGated8 requires gated Q8/K8/G8 from gin256/ginw90\n"); lfExit(1);
  }
  GATE_OUT.att = true;
  const float* vCorr = V_CORR;
  V_CORR = nullptr;
#if LF_BILINEAR_QK_D32_ANY
  const bool qk32Attn = QK32_ATTN;
  QK32_ATTN = false;
#endif
  const size_t W = (size_t)heads * D;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool rb = true;
  constexpr int R = D == 64 ? 2 : 4;
  static const long perEnv8 = -1L;
  const size_t per = perEnv8 > 0 ? (size_t)perEnv8 : ((size_t)1 << 20);
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    Params p{};
    const std::array<uint64_t, 3> dims = { (uint64_t)4 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides = { (uint64_t)4 * W * 2, (uint64_t)n * 4 * W * 2 };
    p.mq = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                      { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    const std::array<uint64_t, 3> dims8 = { (uint64_t)8 * W, (uint64_t)n, r };
    const std::array<uint64_t, 2> strides8 = { (uint64_t)8 * W, (uint64_t)n * 8 * W };
    p.mk8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, D == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
    p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.out = out + at * ors; p.qBias = nullptr; p.outRowStride = ors; p.outPosStride = ops;
    p.n = n; p.heads = heads; p.rows = (int)r; p.scale = scale; p.outSc = outSc; p.noGate = false; p.approx = approxExpAllowed();
    p.items = (int)(((size_t)n + BQ - 1) / BQ * ((r + R - 1) / R) * heads);
    const int qt1 = (n + BQ - 1) / BQ, qtp = (qt1 + 1) / 2, nc = heads * qtp;
    const int rg2 = (int)((r + 1) / 2), rg4 = (int)((r + 3) / 4);
    const bool useShort = shortTail(sms) && n >= 128 && (n - 1) % BK < 16;
    if (GATE_OUT.vScale != 1.f && (D != 32 || GATE_OUT.vScale != gated4x4VScale(n, heads, D))) { fprintf(stderr, "flash90: scaled V reached the unscaled gated kernels (n=%d)\n", n); lfExit(1); }
    if constexpr (D == 32) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
      if (GATE_OUT.vScale != 1.f) {
        const bool useRh = n <= 1400;
        const auto l2 = l2pEnum(useRh ? 3 : 1), bL2 = l2pEnum(n > 1024 ? 0 : 3);
        p.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, l2);
        p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, l2pEnum(useRh ? 3 : 0));
        p.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_64B, l2);
        p.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
        p.outSc = 1.f / GATE_OUT.vScale; p.e8Sc = outSc;
        p.gate8 = reinterpret_cast<const uint8_t*>(qkvg + at * n * 4 * W);
        if (GATE_OUT.kvPack) {
          if (at || r != rows ||
#if defined(LF_AF2_ROWPACK) && LF_AF2_ROWPACK
              (r != (size_t)n && !(GATE_OUT.msaRows && heads == 8) && !GATE_OUT.packRows) ||
#else
              (r != (size_t)n && !GATE_OUT.packRows) ||
#endif
              !(p.approx || vsmoothWideOn())) { fprintf(stderr, "flash90: packed keys and values for a part of the rows\n"); lfExit(1); }
          p.vCorr = vCorr;
          const uint64_t KT = ((uint64_t)n + 63) / 64;
          p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg, { (uint64_t)2 * W, (uint64_t)n, r }, { (uint64_t)2 * W, (uint64_t)n * 2 * W }, { 32, 64, 4 },
                          CU_TENSOR_MAP_SWIZZLE_32B, l2pEnum(useRh ? 3 : 0));
          p.mg = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.kvPack, { 128, KT * heads * 128, (uint64_t)rg4 }, { 128, KT * heads * 16384 }, { 128, 128, 1 },
                         CU_TENSOR_MAP_SWIZZLE_NONE, l2);
          p.pv8t = p.pv8tPack = true;
        }
        p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
        p.items = ((qt1 + 3) / 4) * rg4 * heads;
#if LF_FL_SP_PASSES != 0
#if LF_AF2_MSA8_SP_ON && defined(LF_AF2_ROWPACK) && LF_AF2_ROWPACK
        const bool rectMsa8 = GATE_OUT.msaRows && heads == 8 && seer::metaWide().rectRows;
        const bool sparse = SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.pv8t && p.pv8tPack &&
                            p.outSc >= 16.f && (rectMsa8 || r == (size_t)n) && qt1 >= 4;
#else
        const bool sparse = SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.pv8t && p.pv8tPack &&
                            p.outSc >= 16.f && r == (size_t)n && qt1 >= 4;
#endif
#if LF_FL_SP_SEER != 0 && LF_FL8_SEER_WIDE
        // Avoid allocating #886's separate scratch before replacing it with
        // the wide masks. An unselected stack in a wide job stays dense.
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
        if (seer_wide_safe::STATE.active && seer_wide_safe::STATE.is8Bit) {
          auto& wide = seer::metaWide();
          p.spBuf = nullptr;
          if (sparse && qt1 <= seer::MAX_TILES16 && n == seer_wide_safe::STATE.n &&
              heads == seer_wide_safe::STATE.heads && wide.ready(n, heads)) {
            seer::launchWide8SafeSelectorTU(p.gate8, GATE_OUT.kvPack, bias, n, stride, heads,
                                            seer_wide_safe::STATE.chainFloor,
                                            wide.bMax, wide.sp, STREAM);
            p.spBuf = wide.sp;
            p.spPrebuilt = true;
            seer_wide_safe::recordSparse(seer_wide_safe::STATE.capturing);
          } else {
            seer_wide_safe::recordDense(seer_wide_safe::STATE.capturing);
          }
        } else
#endif
        if (auto& wide = seer::metaWide(); wide.n) {
          p.spBuf = nullptr;
#if LF_AF2_MSA8_SP_ON && defined(LF_AF2_ROWPACK) && LF_AF2_ROWPACK
          wide.lastLaunchUsed = false;
          if (rectMsa8) {
            if (sparse && n >= 385 && n <= 2047 && wide.n == n && stride >= n &&
                qt1 <= seer::MAX_TILES16 && r >= 1 && r <= (size_t)seer::MAX_RG4_16 * 4u &&
                rg4 >= 1 && rg4 <= wide.maxRg4 && wide.maxRg4 <= seer::MAX_RG4_16 &&
                heads <= wide.maxH && wide.maxH <= seer::MAX_H && wide.bMax && wide.sp) {
#if LF_FL8_SEER_WIDE_CHAINS
              seer::WideFloor msaFloor{};
              msaFloor.pinned = seer::FL16_CHAIN_FLOOR_MASK;
#endif
              seer::launchWideSelectorTU(p.gate8, GATE_OUT.kvPack, bias, n, stride, heads, LF_FL8_SEER_WIDE_K,
#if LF_FL8_SEER_WIDE_CHAINS
                                         msaFloor,
#else
                                         seer::FL16_CHAIN_FLOOR_MASK,
#endif
                                         wide.bMax, wide.sp, STREAM, (int)r, true);
              p.spBuf = wide.sp;
              p.spPrebuilt = true;
              wide.lastLaunchUsed = true;
            }
          } else if (sparse && r == (size_t)n && qt1 <= seer::MAX_TILES16 && wide.ready(n, heads)) {
            seer::launchWideSelectorTU(p.gate8, GATE_OUT.kvPack, bias, n, stride, heads, LF_FL8_SEER_WIDE_K,
#if LF_FL8_SEER_WIDE_CHAINS
                                       wide.floor,
#else
                                       seer::FL16_CHAIN_FLOOR_MASK,
#endif
                                       wide.bMax, wide.sp, STREAM);
            p.spBuf = wide.sp;
            p.spPrebuilt = true;
          }
#else
          if (sparse && qt1 <= seer::MAX_TILES16 && wide.ready(n, heads)) {
            seer::launchWideSelectorTU(p.gate8, GATE_OUT.kvPack, bias, n, stride, heads, LF_FL8_SEER_WIDE_K,
#if LF_FL8_SEER_WIDE_CHAINS
                                       wide.floor,
#else
                                       seer::FL16_CHAIN_FLOOR_MASK,
#endif
                                       wide.bMax, wide.sp, STREAM);
            p.spBuf = wide.sp;
            p.spPrebuilt = true;
          }
#endif
        } else
#endif
        {
          p.spBuf = (sparse && n >= LF_FL_SP_MIN_N && heads <= 16 && qt1 <= 32) ? spBufDev() : nullptr;
        }
#if LF_FL_SP_128TILE != 0
        if (!p.spBuf && SPARSE_PASS && GATE_OUT.sparseOk && p.approx && p.outSc >= 16.f &&
            !PV_HACC_OFF && !PV_HACC_HOLD && p.heads > 4 && p.heads <= sp128::MAX_H &&
            p.n >= sp128::MIN_N && p.n <= sp128::MAX_N && sp128Allowed() &&
            (!p.pv8tPack || GATE_OUT.kvPack)) {
          if (GATE_OUT.row0 == 0 && at == 0) { sp128::meta().resetBias(); }
          const int lay8 = p.pv8tPack ? sp128::IN_K8Q8_PACK : sp128::IN_K8Q8;
          if (sp128::launchSelector(reinterpret_cast<const half*>(p.gate8),
                                    p.pv8tPack ? GATE_OUT.kvPack : nullptr, bias, p.biasT,
                                    p.n, (int)r, GATE_OUT.row0 + (int)at, stride, p.heads, lay8,
                                    0, sp128::QK_LOGIT_CORR, STREAM, failSp128Launch)) {
            p.spBuf = sp128::meta().spBuf;
            p.spPrebuilt = true;
          }
        }
#endif
#endif
#if LF_AF2_SP != 0 && LF_FL_SP_SEER != 0
        if (!p.spBuf && AF2_SP_FN && p.approx && !PV_HACC_OFF && !PV_HACC_HOLD && p.outSc >= 16.f &&
            (at & 7) == 0 && !p.pv8t && !p.pv8tPack && GATE_OUT.k8 && GATE_OUT.q8) {
          if (uint32_t* spAf2 = AF2_SP_FN(
                  AF2_SP_CTX, qkvg + at * n * 4 * W, qkvg + at * n * 4 * W, bias, stride, p.biasT,
                  p.n, p.rows, p.heads, true, false, false, false, false,
                  0, rg4, 0, 1.0f, 1, 2, 0, STREAM, (trunkPdlMask() & (1 << 3)) != 0)) {
            CK(cudaGetLastError());
            CK(cudaMemsetAsync(seer::af2SoftTicket, 0, sizeof(uint32_t), STREAM));
            p.spBuf = spAf2;
            p.spPrebuilt = true;
          }
        }
#endif
        if ((LF_FL_SEER_L2 & 1) && p.spBuf && n <= 1024)
          p.mb = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                 { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, l2pEnum(0));
        if ((LF_FL_SEER_L2 & (p.spBuf ? 2 : 4)) && useRh) {
          if (GATE_OUT.kvPack)
            p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg, { (uint64_t)2 * W, (uint64_t)n, r }, { (uint64_t)2 * W, (uint64_t)n * 2 * W }, { 32, 64, 4 },
                            CU_TENSOR_MAP_SWIZZLE_32B, l2pEnum(0));
          else
            p.mq8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 32, 64, 4 }, CU_TENSOR_MAP_SWIZZLE_32B, l2pEnum(0));
        }
        bool pv8E5 = PV8_E5_MODEL && p.n >= PV8_E5_FROM;
#if LF_P2_PV8_E5
        // No mask, including prebuilt masks. The dispatcher also requires
        // packed values before it selects a gated E5 specialization.
        pv8E5 |= PV8_E5_P2_DENSE && p.approx && p.spBuf == nullptr;
#endif
        launchStreamRows8_4x4TU(p, sms, (n - 1) % BK + 1, useRh, 2, 0, STREAM, (trunkPdlMask() & (1 << 3)) != 0, pv8E5);
        continue;
      }
#if LF_FLASH90_GATED_SHORT
      if (rb && sms >= 114 && n >= 129 && n <= 256 && !GATE_OUT.kvPack) {
        const bool g8Pdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#if LF_FLASH90_GATED_HACC
        unsigned* sgOvf = nullptr;
#ifdef LF_D32_PVOVF
        sgOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
        if (p.approx && pv8ApproxOn() && !PV_HACC_OFF && !PV_HACC_HOLD) sgOvf = pvOvfDev();
#endif
        if (p.approx && pv8ApproxOn() && sgOvf != nullptr) {
#if !defined(LF_D32_PVOVF) && !defined(LF_FLASH90_TU)
          PV_HACC_USED = true;
#endif
          if (launchShortGated32HaccTU(true, 0, qkvg + at * n * 4 * W, bias, stride, out + at * ors,
                                       n, heads, r, scale, ors, ops, outSc, sgOvf, sms, STREAM, g8Pdl3))
            continue;
        }
#endif
        if (launchShortGated32TU(true, 0, qkvg + at * n * 4 * W, bias, stride, out + at * ors,
                                 n, heads, r, scale, ors, ops, outSc, sms, STREAM, g8Pdl3))
          continue;
      }
#endif
#if LF_FLASH90_GATED_MED
      if (rb && sms >= 114 && n >= 257 && n <= 512 && !GATE_OUT.kvPack) {
        const bool g8Pdl3 = (trunkPdlMask() & (1 << 3)) != 0;
#if LF_FLASH90_GATED_HACC
        unsigned* mgOvf = nullptr;
#ifdef LF_D32_PVOVF
        mgOvf = d32PvOvf();
#elif !defined(LF_FLASH90_TU)
        if (p.approx && pv8ApproxOn() && !PV_HACC_OFF && !PV_HACC_HOLD) mgOvf = pvOvfDev();
#endif
        if (p.approx && pv8ApproxOn() && mgOvf != nullptr) {
#if !defined(LF_D32_PVOVF) && !defined(LF_FLASH90_TU)
          PV_HACC_USED = true;
#endif
          if (launchMedGated32HaccTU(true, 0, qkvg + at * n * 4 * W, bias, stride, out + at * ors,
                                     n, heads, r, scale, ors, ops, outSc, mgOvf, sms, STREAM, g8Pdl3))
            continue;
        }
#endif
        if (launchMedGated32TU(true, 0, qkvg + at * n * 4 * W, bias, stride, out + at * ors,
                               n, heads, r, scale, ors, ops, outSc, sms, STREAM, g8Pdl3))
          continue;
      }
#endif
#endif
#if defined(LF_AF2_ROWPACK) && LF_AF2_ROWPACK
      if (GATE_OUT.kvPack) { fprintf(stderr, "flash90: packed keys and values reached the unscaled gated kernels (n=%d)\n", n); lfExit(1); }
#endif
      static const bool mixedGOn8 = true;
      if (mixedGOn8 && rb && sms >= 114 && (n - 1) % BK < 16 && (qt1 == 5 || qt1 == 7 || qt1 == 9)) {
        const bool ok = (qt1 == 5) ? mixedQueriesGated<true, uint8_t, 5>(p, sms)
                      : (qt1 == 7) ? mixedQueriesGated<true, uint8_t, 7>(p, sms)
                                   : mixedQueriesGated<true, uint8_t, 9>(p, sms);
        if (ok) continue;
      }
      if (rb && n <= 512) {
        auto residentG8 = [&](auto paired, unsigned blocks) {
          constexpr bool two = decltype(paired)::value;
          using Layout = RBLay<4, 4, 32, true, two, true, true, true, 8, 0, false, false, false, false, 1>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, two, true, true, !two, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Layout::BYTES)); ready = true; }
            kernel<<<blocks, Layout::THREADS, Layout::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
        };
        const int g1 = std::min(heads * rg4, sms / qt1);
        if ((qt1 & 1) && qt1 >= 3 && g1 >= heads && heads * rg4 >= g1) {
          residentG8(std::false_type{}, (unsigned)(g1 * qt1));
          continue;
        }
        if (nc <= sms && rg2 >= 1) {
          residentG8(std::true_type{}, (unsigned)std::min((long long)nc * rg2, (long long)sms));
          continue;
        }
      }
      static const bool rbLongG = true;
      if (rb && rbLongG && n > 512 && n <= 13 * BK) {
        const int g1 = std::min(heads * rg4, sms / qt1);
        if (g1 >= heads && heads * rg4 >= g1) {
          using LL = RBLay<4, 3, 32, true, false, true, true, true, 13, 0, false, false, false, false, 1>;
          static_assert(LL::BYTES <= 232448, "flash90 RB long gated smem");
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<4, 3, uint8_t, 1, 32, true, false, true, true, true, true, tail, 13>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LL::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), LL::THREADS, LL::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      if (sms == 114 && heads == 12 && n > 13 * BK && n <= 1400 && (n - 1) % BK / 16 == 1) {
        streamRows8<true, 32>(p, sms);
        continue;
      }
      p.items = qtp * rg2 * heads;
      using LGS = RBLay<4, 4, 32, true, true, true, false, true, 8, 0, false, false, false, false, 1>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<4, 4, uint8_t, 1, 32, true, true, true, false, false, true, tail, 8, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LGS::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), LGS::THREADS, LGS::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    } else {
      if (GATE_OUT.kvPack) {       // (gin256K<8,1,PACK>: a pair's queries and gate alone in qkvg, keys and values in blocks)
        if (at || r != rows || r != (size_t)n || heads != 4) { fprintf(stderr, "flash90: packed keys and values for a part of the rows\n"); lfExit(1); }
        const uint64_t KT = ((uint64_t)n + 63) / 64, rg2 = ((uint64_t)n + 1) / 2;
#if LF_BILINEAR_QK_D32_8 != 0
        if (qk32Attn) {
          const uint64_t qgS = (uint64_t)(3 * W / 2);
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg, { qgS, (uint64_t)n, r }, { qgS, (uint64_t)n * qgS },
                             { 32, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_32B);
          p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.kvPack, { 128, KT * heads * 96, rg2 }, { 128, KT * heads * 12288 },
                            { 128, 96, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        } else {
          p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg, { (uint64_t)2 * W, (uint64_t)n, r }, { (uint64_t)2 * W, (uint64_t)n * 2 * W },
                             { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_64B);
          p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.kvPack, { 128, KT * heads * 128, rg2 }, { 128, KT * heads * 16384 },
                            { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
        }
#else
        p.mq8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg, { (uint64_t)2 * W, (uint64_t)n, r }, { (uint64_t)2 * W, (uint64_t)n * 2 * W },
                           { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, GATE_OUT.kvPack, { 128, KT * heads * 128, rg2 }, { 128, KT * heads * 16384 },
                          { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
#endif
        p.gate8 = reinterpret_cast<const uint8_t*>(qkvg);
        p.e8Sc = outSc;
#if defined(LF_D16_PVOVF)
        p.pvOvf = d16PvOvf();
#else
        p.pvOvf = pvOvfDev(); PV_HACC_USED = true;
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL64_SEER8 != 0
#if LF_FL64_SEER_H8
        if (p.approx && SPARSE_PASS && GATE_OUT.sparseOk && heads == 4
#if LF_BILINEAR_QK_D32_8 != 0
            && !qk32Attn
#endif
        ) {
          cudaError_t spErr = cudaSuccess;
          const bool spBuilt = seer::launchD64Pack8JointSelector(
              reinterpret_cast<const uint8_t*>(qkvg), GATE_OUT.kvPack, bias, n, stride, heads,
              seer::QK_LOGIT_CORR, STREAM, LF_FL64_SEER8_MIN_N, &spErr);
          if (spErr != cudaSuccess) {
            D64_LAST_ERR = spErr;
            D64_LAST_WHERE = "launchD64Pack8JointSelector";
            return;
          }
          if (spBuilt) {
            p.spBuf = seer::metaDevD64().spBuf64;
            p.spPrebuilt = true;
          }
        }
#else
        if (p.approx && SPARSE_PASS && GATE_OUT.sparseOk && heads == 4 &&
#if LF_BILINEAR_QK_D32_8 != 0
            !qk32Attn &&
#endif
            seer::launchD64Pack8JointSelector(reinterpret_cast<const uint8_t*>(qkvg), GATE_OUT.kvPack,
                                              bias, n, stride, heads, seer::QK_LOGIT_CORR, STREAM)) {
          p.spBuf = seer::metaDevD64().spBuf64;
          p.spPrebuilt = true;
        }
#endif
#endif
#if LF_BILINEAR_QK_D32_ANY
        p.qk32 = qk32Attn;
#endif
        launchStream64x4x2TU(p, true, sms, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
        continue;
      }
      bool canHaccq2x2 = false;
      uint32_t* pvOvf2x2 = nullptr;
      if (LF_FL64_2X2 && !p.noGate && sms >= 114 && qt1 >= 7 && (int)r >= 4) {
#ifdef LF_D16_PVOVF
        pvOvf2x2 = d16PvOvf();
#elif !defined(LF_FLASH90_TU)
        if (p.approx && !PV_HACC_OFF && !PV_HACC_HOLD) pvOvf2x2 = pvOvfDev();
#endif
        canHaccq2x2 = LF_FLASH64_PVHACC && p.approx && pvOvf2x2 != nullptr;
      }
      if (LF_FL64_2X2 && !p.noGate && sms >= 114 && (qt1 >= 8 || (LF_FL64_2X2_ROT && qt1 == 7 && canHaccq2x2)) && (int)r >= 4) {
        Params q = p;
        q.mq  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg + at * n * 4 * W, dims, strides, { 64, 64, 2 },
                        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        q.mk8 = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 2 },
                        CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        q.mq8 = q.mk8;
        q.mg  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkvg + at * n * 4 * W, dims8, strides8, { 64, 64, 2 },
                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        q.mb  = map3L2p(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B,
                        n <= 1024 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE);
        q.pvOvf = pvOvf2x2;
#if !defined(LF_D16_PVOVF) && !defined(LF_FLASH90_TU)
        if (pvOvf2x2) PV_HACC_USED = true;
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL64_SEER != 0
#if LF_FL64_SEER_H8
        const bool d64SeerOk = (heads == 4 && canHaccq2x2) || (heads == 8 && (canHaccq2x2 || (PV_HACC_REFUSED && !PV_HACC_HOLD)));
        if (d64SeerOk && SPARSE_PASS && GATE_OUT.sparseOk) {
          cudaError_t spErr = cudaSuccess;
          const bool spBuilt = seer::launchD64MeanSelector(
              qkvg + at * n * 4 * W, bias, n, (int)r, GATE_OUT.row0 + (int)at,
              stride, heads, true, seer::QK_LOGIT_CORR, STREAM,
              LF_FL64_SEER_MIN_N, LF_FL64_SEER_K
#if LF_BILINEAR_QK_D32 != 0
              , false
#endif
              , &spErr);
          if (spErr != cudaSuccess) {
            D64_LAST_ERR = spErr;
            D64_LAST_WHERE = "launchD64MeanSelector(8b)";
            return;
          }
          if (spBuilt) {
            q.spBuf = seer::metaDevD64().spBuf64;
            q.spPrebuilt = true;
            q.spTicket = seer_d64::dynTicketEnabled() ? seer::metaDevD64().spTicket : nullptr;
          }
        }
#else
        if (canHaccq2x2 && SPARSE_PASS && GATE_OUT.sparseOk && heads == 4 &&
            seer::launchD64MeanSelector(qkvg + at * n * 4 * W, bias, n, (int)r, GATE_OUT.row0 + (int)at,
                                        stride, heads, true, seer::QK_LOGIT_CORR, STREAM)) {
          q.spBuf = seer::metaDevD64().spBuf64;
          q.spPrebuilt = true;
        }
#endif
#endif
#if LF_FL64_SEER_H8
        {
          const cudaError_t kErr = launchStream64x2x2TU(q, true, canHaccq2x2, sms, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
          if (kErr != cudaSuccess) {
            D64_LAST_ERR = kErr;
            D64_LAST_WHERE = "launchStream64x2x2TU(8b)";
            return;
          }
        }
#else
        launchStream64x2x2TU(q, true, canHaccq2x2, sms, STREAM, (trunkPdlMask() & (1 << 3)) != 0);
#endif
        continue;
      }
      static const bool m64 = true;
      if (sms >= 114 && m64 && qt1 >= 2 && (int)r >= 4) {
        launchMixedStream64<true, uint8_t>(p, sms);
        continue;
      }
      // Legacy group64 (3Q/2x2) removed: m64 is fixed true above and fl90::use requires rows >= 64 (per = 1<<20),
      // so any hypothetical r < 4 falls cleanly through to L64R / L64S below.
      if (rb && n <= 512) {
        const int g1 = std::min(heads * rg2, sms / qt1);
        if (g1 >= heads && heads * rg2 >= g1) {
          using L64R = RBLay<2, 4, 64, true, false, true, true, true, 8, 0, false, false, false, false, 1>;
          auto launch = [&](auto shortKeys) {
            constexpr bool tail = decltype(shortKeys)::value;
            auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, true, true, true, tail>;
            static LF_TLS bool ready = false;
            if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64R::BYTES)); ready = true; }
            kernel<<<(unsigned)(g1 * qt1), L64R::THREADS, L64R::BYTES, STREAM>>>(p);
          };
          if (useShort) launch(std::true_type{}); else launch(std::false_type{});
          continue;
        }
      }
      using L64S = RBLay<2, 4, 64, true, false, true, false, true, 8, 0, false, false, false, false, 1>;
      auto launchS = [&](auto shortKeys) {
        constexpr bool tail = decltype(shortKeys)::value;
        auto kernel = flash90K<2, 4, uint8_t, 1, 64, true, false, true, false, false, true, tail>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L64S::BYTES)); ready = true; }
        kernel<<<(unsigned)std::min(p.items, sms), L64S::THREADS, L64S::BYTES, STREAM>>>(p);
      };
      if (useShort) launchS(std::true_type{}); else launchS(std::false_type{});
    }
  }
}
#if !defined(LF_FLASH90_TU)
#if LF_FL64_SEER_H8
inline void checkD64LastErr() {
  if (D64_LAST_ERR != cudaSuccess) {
    const cudaError_t err = D64_LAST_ERR;
    const char* where = D64_LAST_WHERE ? D64_LAST_WHERE : "flash90_d64";
    D64_LAST_ERR = cudaSuccess;
    D64_LAST_WHERE = nullptr;
    (void)cudaGetLastError();
    lfFailJob(std::string("flash90: ") + where + " failed: " + cudaGetErrorString(err));
  }
}
#endif
template <class OT, int D = 32>
inline void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
#if LF_FL64_SEER_H8
  if constexpr (D == 64) { D64_LAST_ERR = cudaSuccess; D64_LAST_WHERE = nullptr; }
#endif
  runImpl<OT, D>(qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops);
#if LF_FL64_SEER_H8
  if constexpr (D == 64) { checkD64LastErr(); }
#endif
}
template <class OT>
inline void runStrided(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, size_t ors, size_t ops,
                       size_t irs, size_t ips) {
  runR<4, 3, OT, 1, 32>(qkvg, bias, stride, out, n, heads, rows, scale, nullptr, ors, ops, irs, ips);
}
template <int D>
inline void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
#if LF_FL64_SEER_H8
  if constexpr (D == 64) { D64_LAST_ERR = cudaSuccess; D64_LAST_WHERE = nullptr; }
#endif
  runGated8Impl<D>(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc);
#if LF_FL64_SEER_H8
  if constexpr (D == 64) { checkD64LastErr(); }
#endif
}
#endif
#else
#if LF_FL64_SEER_H8
inline void checkD64LastErr() {
  if (D64_LAST_ERR != cudaSuccess) {
    const cudaError_t err = D64_LAST_ERR;
    const char* where = D64_LAST_WHERE ? D64_LAST_WHERE : "flash90_d64";
    D64_LAST_ERR = cudaSuccess;
    D64_LAST_WHERE = nullptr;
    (void)cudaGetLastError();
    lfFailJob(std::string("flash90: ") + where + " failed: " + cudaGetErrorString(err));
  }
}
#endif
void tu_run32(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, size_t irs = 0, size_t ips = 0, unsigned* pvOvf = nullptr);
void tu_run16(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf = nullptr);
#if LF_AF2_ONLY_ON
inline void tu_run64(bool, const half*, const half*, int, void*, int, int, size_t, float,
                     const float*, size_t, size_t, cudaStream_t, bool, bool, unsigned* = nullptr) {
  fprintf(stderr, "fl90: D=64 attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
void tu_runGated8_32(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf = nullptr);
inline void tu_runGated8_64(const half*, const half*, int, uint8_t*, int, int, size_t, float,
                            size_t, size_t, float, cudaStream_t, bool, bool, unsigned* = nullptr) {
  fprintf(stderr, "fl90: D=64 gated attention unavailable in LF_AF2_ONLY\n");
  exit(1);
}
#else
void tu_run64(bool bf16Out, const half* qkvg, const half* bias, int stride, void* out, int n, int heads, size_t rows, float scale,
              const float* qBias, size_t ors, size_t ops, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf = nullptr);
void tu_runGated8_32(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf = nullptr);
void tu_runGated8_64(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
                     size_t ors, size_t ops, float outSc, cudaStream_t stream, bool usePdl3, bool approx, unsigned* pvOvf = nullptr);
#endif

template <class OT, int D = 32>
void run(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, const float* qBias,
         size_t ors, size_t ops) {
  constexpr bool bf16 = std::is_same_v<OT, __nv_bfloat16>;
  const bool usePdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
  const bool ap = approxExpAllowed();
#if !defined(LF_AF2_PAIR_FUSE) || LF_AF2_PAIR_FUSE
  PV8_APPROX = lfmath::allowApprox();
#else
  PV8_APPROX = ((!GATE_OUT.k8 && n >= 288 && n < STREAM_MIN16) || (LF_FLASH90_GATED_HACC && n >= 129 && n <= 512)) ? lfmath::allowApprox() : ap;
#endif
#if LF_FL_SP_128TILE != 0
  SP128_ALLOWED = sp128Allowed();
#endif
  if constexpr (D == 32) {
    unsigned* ovf = (ap && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvOvfDev() : nullptr;
    if (ovf && ((LF_FLASH90_NOGATE_SHORT && n >= 129 && n <= 192) || (n >= 193 && n <= 256) || (LF_FLASH90_NOGATE_MED && n >= 257 && n <= 320) || (LF_FLASH90_GATED_HACC && lfmath::allowApprox() && n >= 129 && n <= 512))) PV_HACC_USED = true;
    tu_run32(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3, ap, 0, 0, ovf);
  }
  else if constexpr (D == 16) {
    unsigned* ovf = (ap && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvOvfDev() : nullptr;
    if (ovf) PV_HACC_USED = true;
    tu_run16(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3, ap, ovf);
  } else {
    unsigned* ovf = (ap && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvOvfDev() : nullptr;
    if (ovf) PV_HACC_USED = true;
#if LF_FL64_SEER_H8
    D64_LAST_ERR = cudaSuccess; D64_LAST_WHERE = nullptr;
#endif
    tu_run64(bf16, qkvg, bias, stride, out, n, heads, rows, scale, qBias, ors, ops, STREAM, usePdl3, ap, ovf);
#if LF_FL64_SEER_H8
    checkD64LastErr();
#endif
  }
}

// ...rows and positions at strides of their own in the input too (AlphaFold 2's MSA columns: the [rows][positions] grid read down)
template <class OT>
void runStrided(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads, size_t rows, float scale, size_t ors, size_t ops,
                size_t irs, size_t ips) {
  const bool ap = approxExpAllowed();
#if !defined(LF_AF2_PAIR_FUSE) || LF_AF2_PAIR_FUSE
  PV8_APPROX = lfmath::allowApprox();
#else
  PV8_APPROX = ap;
#endif
#if LF_FL_SP_128TILE != 0
  SP128_ALLOWED = sp128Allowed();
#endif
  tu_run32(std::is_same_v<OT, __nv_bfloat16>, qkvg, bias, stride, out, n, heads, rows, scale, nullptr, ors, ops, STREAM,
           ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse(), ap, irs, ips);
}
template <int D>
void runGated8(const half* qkvg, const half* bias, int stride, uint8_t* out, int n, int heads, size_t rows, float scale,
               size_t ors, size_t ops, float outSc) {
  const bool usePdl3 = ((trunkPdlMask() & (1 << 3)) != 0) && pdlUse();
  const bool ap = approxExpAllowed();
#if !defined(LF_AF2_PAIR_FUSE) || LF_AF2_PAIR_FUSE
  PV8_APPROX = lfmath::allowApprox();
#else
  PV8_APPROX = (LF_FLASH90_GATED_HACC && n >= 129 && n <= 512) ? lfmath::allowApprox() : ap;
#endif
#if LF_FL_SP_128TILE != 0
  SP128_ALLOWED = sp128Allowed();
#endif
  if constexpr (D == 32) {
    unsigned* ovf = (LF_FLASH90_GATED_HACC && ap && lfmath::allowApprox() && !PV_HACC_OFF && !PV_HACC_HOLD && n >= 129 && n <= 512) ? pvOvfDev() : nullptr;
    if (ovf) PV_HACC_USED = true;
    tu_runGated8_32(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc, STREAM, usePdl3, ap, ovf);
  }
  else {
    unsigned* ovf = (ap && !PV_HACC_OFF && !PV_HACC_HOLD) ? pvOvfDev() : nullptr;
    if (ovf) PV_HACC_USED = true;
#if LF_FL64_SEER_H8
    D64_LAST_ERR = cudaSuccess; D64_LAST_WHERE = nullptr;
#endif
    tu_runGated8_64(qkvg, bias, stride, out, n, heads, rows, scale, ors, ops, outSc, STREAM, usePdl3, ap, ovf);
#if LF_FL64_SEER_H8
    checkD64LastErr();
#endif
  }
}
#endif
#if !defined(LF_FLASH90_TU)
// Host-only setup, overflow and dispatch helpers live after the LF_FLASH90_TU kernel
// launchers so edits here neither compile in flash90_d*_tu.cu nor shift their __LINE__.
#if LF_FL_SP_PASSES != 0
#if LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && (defined(LF_AF3_MAIN_TU) || (defined(LF_PAIR90_TU_SPLIT) && (LF_AF2_SEER_ON || LF_AF2_SEER_SM12)))
// The means are [n][ceil(n/64)][128], the selector scratch uses fixed strides.
// Allocate once before this trunk's first pass, never inside a captured graph.
inline bool prepareSeer16(int n, bool af2Eight = false) {
  auto& m = seer::metaDev16();
  if (capturingNow() || m.qMean || n < 1 || n > seer::MAX_N16) return false;
  const size_t blockElems = seer::meanMetaElems(n, (n + 63) / 64);
  constexpr size_t scores = (size_t)seer::SELECTOR_HEADS * seer::MAX_TILES16 * seer::MAX_TILES16;
  // The AF2 eight-bit opt-in reserves its ticket before graph capture. A busy
  // card must not silently change this selector into a dense pass.
  // Each live four-row group owns four heads of 64 mask words. Keep enough
  // space for the legacy fallback, and keep the AF2 ticket at its fixed offset.
  const size_t groups = (n + 3) / 4;
  const size_t maskBytes = 16 * sizeof(uint32_t) + groups * seer::SELECTOR_HEADS * seer::MAX_TILES16 * sizeof(uint64_t);
  const size_t tailBytes = af2Eight ? seer::SP_BUF64_BYTES + sizeof(uint32_t)
                                    : std::max(maskBytes, seer::SP_BUF_BYTES);
  const size_t bytes = 2 * blockElems * sizeof(half) + scores * sizeof(float) + tailBytes;
  if (!af2Eight && !roomFor(bytes)) return false;
  half* q = nullptr;
  ++MEM_GEN;
  const auto err = lfMalloc(&q, bytes);
  if (!af2Eight && err == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return false; }
  CK(err);
  auto* b = reinterpret_cast<float*>(q + 2 * blockElems);
  m = {q, q + blockElems, b, reinterpret_cast<uint32_t*>(b + scores)};
  return true;
}
#if LF_FL8_SEER_WIDE
inline bool prepareSeerWide(int n, int pairHeads, int msaHeads) {
  const int heads = std::max(pairHeads, msaHeads);
  auto& m = seer::metaWide();
  if (capturingNow() || m.sp || n < 1 || n > seer::MAX_N16 || heads < 1 || heads > seer::MAX_H) return false;
  const size_t scores = (size_t)heads * seer::MAX_TILES16 * seer::MAX_TILES16 * sizeof(float);
  const size_t bytes = scores + 64 + (size_t)((n + 3) / 4) * heads * seer::MAX_TILES16 * sizeof(uint64_t);
  if (!roomFor(bytes)) return false;
  float* b = nullptr;
  ++MEM_GEN;
  const auto err = lfMalloc(&b, bytes);
  if (err == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return false; }
  CK(err);
  // MetaWide::ready already consumed prepare. Preserve the job metadata.
  m.bMax = b;
  m.sp = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(b) + scores);
  return true;
}
inline void releaseSeerWide() {
  auto& m = seer::metaWide();
  if (m.sp) { CK(lfFree(m.bMax)); ++MEM_GEN; }
  m = {};
}
#endif
inline void releaseSeer16() {
#if LF_FL8_SEER_WIDE
  releaseSeerWide();
#endif
  auto& m = seer::metaDev16();
  if (m.qMean) { CK(lfFree(m.qMean)); ++MEM_GEN; m = {}; }
#if LF_FL16_SEER_WIDE != 0
  auto& mw = seer::metaDev16Wide();
  if (mw.bMax) { CK(lfFree(mw.bMax)); ++MEM_GEN; }
  mw = {};
#endif
#if LF_FL64_SEER != 0 || LF_FL64_SEER8 != 0
  auto& md = seer::metaDevD64();
  if (md.bMax) { CK(lfFree(md.bMax)); ++MEM_GEN; }
  md = {};
#endif
}
#if LF_FL16_SEER_WIDE != 0
inline bool prepareSeer16Wide(int n) {
  auto& m = seer::metaDev16Wide();
  if (capturingNow() || m.bMax || n < 1 || n > seer::MAX_N16) return false;
  const int maxRg4 = (n + 3) / 4;
  constexpr int maxH = seer::MAX_H;
  constexpr size_t scores = (size_t)maxH * seer::MAX_TILES16 * seer::MAX_TILES16;
  const size_t spBytes = 16u * sizeof(uint32_t) + (size_t)maxRg4 * maxH * seer::MAX_TILES16 * sizeof(uint64_t);
  const size_t bytes = scores * sizeof(float) + spBytes;
  if (!roomFor(bytes)) return false;
  float* b = nullptr;
  ++MEM_GEN;
  const auto err = lfMalloc(&b, bytes);
  if (err == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return false; }
  CK(err);
  m = {b, reinterpret_cast<uint32_t*>(b + scores), maxRg4, maxH};
  return true;
}
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON && defined(LF_AF3_MAIN_TU)
// Transactional pre-capture allocator for LF_FL_SEER_WIDE_SAFE: allocates into local
// output pointers without publishing to TLS (PLUMB PR #2085 exception-safety rule).
// Never consults free-VRAM heuristics (deterministic cold vs --serve); fails only the
// current job via lfFailJob on CUDA allocation failure or capture misuse.
inline void allocWideSafeBuf(int n, int heads, float*& outBMax, uint32_t*& outSp) {
  outBMax = nullptr;
  outSp = nullptr;
  if (capturingNow()) {
    lfFailJob("flash90 seer_wide_safe: cannot pre-allocate selector buffers during CUDA graph capture");
  }
  const auto lay = seer_wide_safe::wideBufLayout(n, heads);
  if (!lay.valid) {
    lfFailJob("flash90 seer_wide_safe: invalid dimensions (n=" + std::to_string(n) +
              ", heads=" + std::to_string(heads) + ")");
  }
  float* b = nullptr;
  ++MEM_GEN;
  const cudaError_t err = lfMalloc(&b, lay.totalBytes);
  if (err != cudaSuccess) {
    if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
    if (err == cudaErrorMemoryAllocation) scratchReportOOM("fl90.seer_wide_safe", lay.totalBytes);
    lfFailJob("flash90 seer_wide_safe: failed to allocate selector buffers (" +
              std::to_string(lay.totalBytes) + " B, n=" + std::to_string(n) +
              ", heads=" + std::to_string(heads) + "): " + std::string(cudaGetErrorString(err)));
  }
  outBMax = b;
  outSp = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(b) + lay.bMaxBytes);
}
#endif
#if LF_FL64_SEER != 0 || LF_FL64_SEER8 != 0
#if LF_FL64_SEER_H8 && defined(LF_AF3_MAIN_TU)
inline void prepareSeerD64Exact(int n, int heads, bool packedOnly) {
  auto& m = seer::metaDevD64();
  if (capturingNow()) {
    lfFailJob("flash90: cannot pre-allocate D=64 SeerAttention scratch during CUDA graph capture");
  }
  if (n < 1 || n > seer::MAX_N16 || !seer_d64::headsValid(heads)) {
    lfFailJob("flash90: invalid D=64 SeerAttention dimensions (n=" + std::to_string(n) +
              ", heads=" + std::to_string(heads) + ")");
  }
  if (m.bMax) {
    const cudaError_t ferr = lfFree(m.bMax);
    m = {};
    ++MEM_GEN;
    if (ferr != cudaSuccess) {
      (void)cudaGetLastError();
      lfFailJob("flash90: failed to release previous D=64 SeerAttention scratch: " +
                std::string(cudaGetErrorString(ferr)));
    }
  }
  const int maxRg4 = (n + 3) / 4;
  const size_t scores = seer_d64::bMaxElems(heads);
  const size_t bytes = seer_d64::metaTotalBytes(maxRg4, heads);
  float* b = nullptr;
  const cudaError_t err = lfMalloc(&b, bytes);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    lfFailJob("flash90: failed to allocate D=64 SeerAttention scratch (" +
              std::to_string(bytes) + " B, heads=" + std::to_string(heads) + "): " +
              std::string(cudaGetErrorString(err)));
  }
  ++MEM_GEN;
  m = {};
  m.bMax = b;
  m.spBuf64 = reinterpret_cast<uint32_t*>(b + scores);
  m.maxRg4 = maxRg4;
  m.maxH = heads;
  m.packedOnly = packedOnly;
  if (seer_d64::dynTicketEnabled())
    m.spTicket = reinterpret_cast<uint32_t*>(reinterpret_cast<unsigned char*>(b) +
                                             seer_d64::ticketOffset(maxRg4, heads));
}
#endif
inline bool prepareSeerD64(int n) {
  auto& m = seer::metaDevD64();
  if (capturingNow() || m.bMax || n < 1 || n > seer::MAX_N16) return false;
  const int maxRg4 = (n + 3) / 4;
  constexpr size_t scores = (size_t)seer::SELECTOR_HEADS * seer::MAX_TILES16 * seer::MAX_TILES16;
  const size_t spBytes = 16u * sizeof(uint32_t) + (size_t)maxRg4 * seer::SELECTOR_HEADS * seer::MAX_TILES16 * sizeof(uint64_t);
  const size_t bytes = scores * sizeof(float) + spBytes;
  if (!roomFor(bytes)) return false;
  float* b = nullptr;
  ++MEM_GEN;
  const auto err = lfMalloc(&b, bytes);
  if (err == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return false; }
  CK(err);
  // Keep the job's packedOnly policy across the lazy allocation.
  m.bMax = b;
  m.spBuf64 = reinterpret_cast<uint32_t*>(b + scores);
  m.maxRg4 = maxRg4;
#if LF_FL64_SEER_H8
  m.maxH = seer::SELECTOR_HEADS;
#endif
  return true;
}
#endif
#endif
#if LF_FL_SP_128TILE != 0 && defined(LF_AF3_MAIN_TU)
inline void releaseSp128() noexcept {
  auto& m = sp128::meta();
  if (float* p = m.bMean) {
    m.clearBufPtrs();
    const cudaError_t err = lfFree(p);
    if (err != cudaSuccess && cudaPeekAtLastError() == err) (void)cudaGetLastError();
    ++MEM_GEN;
  }
  m.resetJobFlags();
}
// Deterministic pre-capture allocation for sp128 selector scratch (~17-33 MiB at N=8192, H=4..8).
// Never checks free VRAM or swallows OOM to silently flip a lossy sparse run back to dense.
// On OOM or any allocation failure, clears the matching sticky error, reports OOM via
// scratchReportOOM("fl90.sp128", bytes), and fails ONLY the current job via lfFailJob() (--serve safe).
inline void prepareSp128(int n, int maxH) {
  static LF_TLS bool sp128Hooked = false;
  if (!sp128Hooked) {
    FORGET_HOOKS.push_back([] { releaseSp128(); });
    sp128Hooked = true;
  }
  auto& m = sp128::meta();
  (void)sp128::prepareSp128Impl<cudaError_t>(
      m, n, maxH, capturingNow(), cudaSuccess, cudaErrorMemoryAllocation,
      [](float** p, size_t bytes) -> cudaError_t {
        ++MEM_GEN;
        return lfMalloc(p, bytes);
      },
      [](void* p) -> cudaError_t {
        ++MEM_GEN;
        return lfFree(p);
      },
      [](cudaError_t err) {
        if (cudaPeekAtLastError() == err) (void)cudaGetLastError();
      },
      [](size_t bytes) {
        scratchReportOOM("fl90.sp128", bytes);
        lfFailJob("flash90 sp128: out of device memory allocating selector buffers");
      },
      [](cudaError_t err, const char* msg) {
        if (err == cudaSuccess) lfFailJob(msg);
        lfFailJob(std::string(msg) + ": " + cudaGetErrorString(err));
      });
}
#endif
#endif
inline bool pvOverflowed() {
  if (!PV_HACC_USED || PV_HACC_OFF) return false;
  unsigned v = 0u;
  CK(cudaStreamSynchronize(STREAM));
#if LF_FL8_LONG_DIAG
  unsigned sample[LONG_PV_WORDS];
  CK(cudaMemcpy(sample, pvOvfDev(), sizeof sample, cudaMemcpyDeviceToHost));
  v = sample[0];
  if (sample[1]) {
    unsigned num = 0, den = 0;
    for (unsigned i = 0; i < LONG_PV_BINS; ++i) {
      num = std::max(num, sample[2 + 2 * i]);
      den = std::max(den, sample[3 + 2 * i]);
    }
    auto unpack = [](unsigned h) {
      const int e = int(h >> 10);
      return e == 31 ? INFINITY : ldexpf(float((h & 1023u) + (e ? 1024u : 0u)), (e ? e : 1) - 25);
    };
    fprintf(stderr, "pv8_long_final max_n=%u num=%g den=%g num_frac=%g den_frac=%g ovf_any=%u\n",
            sample[1], unpack(num), unpack(den), unpack(num) / 65504.f, unpack(den) / 65504.f, v);
    CK(cudaMemset(pvOvfDev() + 1, 0, sizeof sample - sizeof(unsigned)));
  }
#else
  CK(cudaMemcpy(&v, pvOvfDev(), sizeof v, cudaMemcpyDeviceToHost));
#endif
  static LF_TLS int force = 0;
  if (force > 0) { --force; v = 1u; }
  if (v) { CK(cudaMemset(pvOvfDev(), 0, sizeof(unsigned))); }
  return v != 0u;
}
// Unconditionally clear *pvOvfDev() (and LF_FL8_LONG_DIAG tail bins) if allocated, regardless of PV_HACC_USED or PV_HACC_OFF.
inline void clearPvOvfDev() {
#if LF_FL8_LONG_DIAG
  if (unsigned* d = pvOvfSlot()) CK(cudaMemset(d, 0, LONG_PV_WORDS * sizeof(unsigned)));
#else
  if (unsigned* d = pvOvfSlot()) CK(cudaMemset(d, 0, sizeof(unsigned)));
#endif
}
inline void resetJobPvHacc() {
  PV_HACC_OFF = PV_HACC_REFUSED;
  PV_HACC_USED = false;
  SPARSE_PASS = false;
#if LF_FL_SP_QK
  SPARSE_QK_PASS = false;
#endif
#if LF_FL_SP_SEER != 0
  SEER_READY = false;
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
  seer_wide_safe::resetState();
#endif
#if LF_AF2_SP != 0
  AF2_SP_FN = nullptr;
  AF2_SP_CTX = nullptr;
#endif
#endif
#if LF_BILINEAR_QK_D32_ANY
  QK32_ATTN = false;
#endif
#if LF_FL_SP_128TILE != 0
  SP128_ALLOWED = false;
  sp128::meta().resetJobFlags();
#endif
}
#ifndef LF_FLASH64_V8T_LONG
#define LF_FLASH64_V8T_LONG 0  // Lift Chai-1 d64v8 past 2047 (up to 4094, 2^-5 V/ones + g256 perRow budget)
#endif
static inline bool d64v8Takes(int n, int heads) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return LF_FLASH64_V8T && heads == 4 && sms >= 114 && n >= LF_FLASH64_V8T_MIN && n <= (LF_FLASH64_V8T_LONG ? 4094 : 2047) && lfmath::allowApprox() && !PV_HACC_OFF && !PV_HACC_HOLD;
}
static inline float d64f16VScale(int n, int heads) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  // The kernel it replaces takes query tiles in pairs, so an odd number of them leaves half a pair idle; this one wins there and
  // nowhere else. H100, 24 lengths, the fold's GPU time: 17 tiles -2 to -3%, 19 -4%, 21 -1 to -3%, 23 -2%, 25 -6%; an even number
  // +0.2 to +2.4%, 15 tiles or fewer about even or behind, 29 +4%.
  const int qt = (n + 63) / 64;
  return LF_FLASH64_4X2 && heads == 4 && sms >= 114 && (qt & 1) && qt >= 17 && qt <= 25 && lfmath::allowApprox() && !PV_HACC_OFF && !PV_HACC_HOLD ? 0.03125f : 1.f;
}
// where it runs: a compute capability 9.0 card in a build that holds the kernels, and a grid big enough to fill the persistent
// blocks (at 70 tokens flashGrid2R's many small blocks are ahead: 13 against 15 us)
inline bool use(int n, size_t rows) { static const bool on = hopperKernels(); return on && n >= h90Min() && rows >= 64; }
#if LF_ROWCOL8
// True only when flash90::run is guaranteed to launch streamRows8_4x4 with doGatherE8 (mode 10, 1 B/elem output).
static inline bool rowCol8WillWriteE8(int n, int heads, int D, size_t rows) {
#if defined(LF_FLASH90_LINKED) || defined(LF_FLASH90_TU)
  if (rows != (size_t)n || D != 32 || heads != 4 || n < 385) return false;
  if (!use(n, rows) || !GATE_OUT.wantGatherE8 || !GATE_OUT.in || !GATE_OUT.k8 || !GATE_OUT.q8) return false;
  if (!(GATE_OUT.vScale > 0.f && (1.f / GATE_OUT.vScale) >= 16.f)) return false;
  if (!approxExpAllowed() || !pv8tWillConsume(n, heads, D)) return false;
  if (!V8T_BUF || V8T_L != n || !V8T_PACK) return false;
  if (!stream8(n) && !(fl8_4x4_400On() && n <= 448)) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (sms < 114 || (n + BQ - 1) / BQ < 4) return false;
  const PvHaccPlan pl = pvHaccPlan(n, heads, D, true, true);
  return !pl.useKeepKV && pl.use4x3 && pl.use4x4 && pl.mode == 2 && pl.vScaleK > 0;
#else
  (void)n; (void)heads; (void)D; (void)rows;
  return false;
#endif
}
#endif
#endif
}  // namespace fl90
