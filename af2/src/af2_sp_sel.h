#pragma once

#ifndef LF_AF2_SP
#define LF_AF2_SP 0
#endif
#ifndef LF_FL_SP_SEER
#define LF_FL_SP_SEER 1
#endif
#if LF_AF2_SP != 0 && LF_FL_SP_SEER != 0
#define LF_AF2_SP_ON 1
#else
#define LF_AF2_SP_ON 0
#endif

// Policy defaults (#54 faster-policy, fresh-only per-call selector)
#ifndef LF_AF2_SP_ENV
#define LF_AF2_SP_ENV 0        // 0: zero std::getenv() calls (compile-time active under LF_AF2_SP=1); 1: AF3_AF2_SP* runtime overrides
#endif
#ifndef LF_AF2_MSA_SP
#define LF_AF2_MSA_SP 1        // 1: Main MSA row attention sparse active alongside Pair TriAttn under LF_AF2_SP=1
#endif
#ifndef LF_AF2_SP_DENSE_LAST
#define LF_AF2_SP_DENSE_LAST 1 // 1: final pass runs eager dense when passes >= 2
#endif
#ifndef LF_AF2_SP_SKIP_B
#define LF_AF2_SP_SKIP_B 2     // skip first N main Evoformer blocks (0..N-1 stay dense)
#endif
#ifndef LF_AF2_SP_EXTRA
#define LF_AF2_SP_EXTRA 0      // 0: Extra MSA stack stays dense
#endif

// Per-mode selector tuning defaults (L <= 768 stays 100% dense; MIN_N = 769)
#ifndef LF_AF2_SP8_F
#define LF_AF2_SP8_F 70
#endif
#ifndef LF_AF2_SP8_T
#define LF_AF2_SP8_T 50
#endif
#ifndef LF_AF2_SP8_MIN_N
#define LF_AF2_SP8_MIN_N 769
#endif
#ifndef LF_AF2_SP16_F
#define LF_AF2_SP16_F 70
#endif
#ifndef LF_AF2_SP16_T
#define LF_AF2_SP16_T 40
#endif
#ifndef LF_AF2_SP16_MIN_N
#define LF_AF2_SP16_MIN_N 769
#endif
#ifndef LF_AF2_MSA_SP_F
#define LF_AF2_MSA_SP_F 75
#endif
#ifndef LF_AF2_MSA_SP_T
#define LF_AF2_MSA_SP_T 50
#endif
#ifndef LF_AF2_MSA_SP_MIN_N
#define LF_AF2_MSA_SP_MIN_N 769
#endif
#ifndef LF_AF2_SP_POOL
#define LF_AF2_SP_POOL 50
#endif
#ifndef LF_AF2_MSA_SP_POOL
#define LF_AF2_MSA_SP_POOL 0
#endif

#ifndef LF_TLS
#define LF_TLS thread_local
#endif

#if defined(__CUDACC__)
#define AF2SP_HD __host__ __device__ __forceinline__
#else
#define AF2SP_HD inline
#endif

#include <cstddef>
#include <cstdint>
#if LF_AF2_SP_ENV != 0
#include <cstdlib>
#endif
#include <string>
#if defined(__CUDACC__) || __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#else
struct af2sp_host_half { uint16_t raw; };
using half = af2sp_host_half;
struct CUstream_st;
using cudaStream_t = CUstream_st*;
#endif

namespace af2sp {

// Unified per-fold eligibility & per-pass state (set once in af2.cu, cleared on retry/exit).
inline LF_TLS bool FOLD_ACTIVE = false;
inline LF_TLS bool DENSE_THIS_PASS = false;
inline LF_TLS bool SEER16_ACTIVE = false;

inline bool foldActive() { return FOLD_ACTIVE && !DENSE_THIS_PASS; }

static constexpr int MAX_SP_N = 4096;        // matches seer::MAX_N16 / 64-tile bitmask limit
static constexpr int MIN_SP_TILES = 6;       // matches gated4x4VScale LO > 5 * BQ (4/3 tile split requires tiles >= 6)
static constexpr size_t CHUNK_ALIGN = 8u;    // matches af2SpSoftWgmmaK 8-row CTA (2x4-row pooling) & PAIR8
static constexpr size_t CHUNK_MIN_ROWS = 64u; // matches fl90::use(n, rows) >= 64 requirement

struct SpReq {
  bool isMsa = false;
  int L = 0;
  int rows = 0;
  int rowBase = 0;
  // Set only while visiting chunks of one immutable pair bias. -1 means unprepared.
  int* preparedBiasT = nullptr;
};

struct FoldEligibilityInput {
  bool spEnabled = false;
  bool fast = false;
  bool af2P16 = false;
  bool af2Tight = false;
  bool dropoutEnabled = false;
  double tolerance = 0.0;
  int passes = 0;
  bool sparseAllowed = false;
  bool approx2Allowed = false;
  bool allowApprox = false;
  bool hopper = false;
  bool warm = false;
  bool hasOracle = false;
  bool writeFrames = false;
  bool saveEmbeddings = false;
  bool pvHaccOff = false;
  bool pvHaccHold = false;
  int L = 0;
  int minActiveN = 0;
  int maxN = MAX_SP_N;
  bool seer16Active = false;
  bool fp8TriHopper = false;
  bool msaEnabled = false;
  bool f8mOn = false;
};

inline bool computeFoldActive(const FoldEligibilityInput& in) {
  if (in.L <= 0 || in.L > MAX_SP_N) { return false; }
  const int tiles = (in.L + 63) / 64;
  return in.spEnabled &&
         in.fast && in.af2P16 && !in.af2Tight && !in.dropoutEnabled &&
         in.tolerance <= 0.0 && in.passes >= 2 &&
         in.sparseAllowed && in.approx2Allowed && in.allowApprox &&
         in.hopper && !in.warm &&
         !in.hasOracle && !in.writeFrames && !in.saveEmbeddings &&
         !in.pvHaccOff && !in.pvHaccHold &&
         tiles >= MIN_SP_TILES && tiles <= 64 &&
         in.L >= in.minActiveN && in.L <= in.maxN && in.L <= MAX_SP_N &&
         (!in.seer16Active || in.fp8TriHopper || (in.msaEnabled && in.f8mOn));
}

struct WorkspaceLayout {
  size_t biasOff = 0;
  size_t biasBytes = 0;
  size_t maskOff = 0;
  size_t maskBytes = 0;
  size_t badOff = 0;
  size_t badBytes = 0;
  size_t spBufOff = 0;
  size_t spBufBytes = 0;
  size_t totalBytes = 0;
  int tiles = 0;
  int maxH = 0;
  int maxPairRows = 0;
  int maxMsaRows = 0;
};

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline WorkspaceLayout computeWorkspaceLayout(int L, int msaRows, int maxH) {
  WorkspaceLayout lay{};
  if (L <= 0 || L > MAX_SP_N || maxH < 1 || maxH > 16) {
    return lay;
  }
  const int tiles = (L + 63) / 64;
  if (tiles < MIN_SP_TILES || tiles > 64) {
    return lay;
  }
  const int clampedMsa = (msaRows > 0 && msaRows <= MAX_SP_N) ? msaRows : 0;
  const int nQc = (tiles > 32) ? 2 : 1;
  const size_t blk = (size_t)nQc * (size_t)maxH * (size_t)tiles;
  const size_t biasBytes = blk * 4u * 128u * 16u;
  const size_t maskBytes = blk * 128u * sizeof(uint32_t);
  const size_t badBytes  = 16u * sizeof(uint32_t);
  const size_t pairRg4   = (size_t)((L + 3) / 4);
  const size_t msaRg4    = (size_t)((clampedMsa + 3) / 4);
  const size_t pairH     = (maxH >= 4) ? 4u : (size_t)maxH;
  const size_t pairMaskEntries = pairRg4 * pairH * 64u;
  const size_t msaMaskEntries  = msaRg4 * (size_t)maxH * 64u;
  const size_t maxMaskEntries  = (msaMaskEntries > pairMaskEntries) ? msaMaskEntries : pairMaskEntries;
  const size_t spBufBytes = 16u * sizeof(uint32_t) + maxMaskEntries * sizeof(uint64_t);

  lay.tiles = tiles;
  lay.maxH = maxH;
  lay.maxPairRows = L;
  lay.maxMsaRows = clampedMsa;
  lay.biasOff = 0;
  lay.biasBytes = biasBytes;
  lay.maskOff = align256(lay.biasOff + lay.biasBytes);
  lay.maskBytes = maskBytes;
  lay.badOff = align256(lay.maskOff + lay.maskBytes);
  lay.badBytes = badBytes;
  lay.spBufOff = align256(lay.badOff + lay.badBytes);
  lay.spBufBytes = spBufBytes;
  lay.totalBytes = align256(lay.spBufOff + lay.spBufBytes);
  return lay;
}

// Optional narrow schedule for the Hopper sparse path. For example, at
// L=2048 the normal memory cap is 64 rows. All 32 chunks can be 64.
#ifndef LF_AF2_SP_CHUNK64
#define LF_AF2_SP_CHUNK64 0
#endif
#if LF_AF2_SP_CHUNK64 != 0 && LF_AF2_SP_CHUNK64 != 1
#error "LF_AF2_SP_CHUNK64 must be 0 or 1"
#endif
#if LF_AF2_SP_CHUNK64
inline size_t narrowTail(size_t rows, size_t cap) {
  // From 64 to 71 available rows, every non-final chunk must have exactly
  // 64 rows. Only the last may carry the remainder. Zero declines.
  if (rows <= cap || cap < CHUNK_MIN_ROWS || cap >= CHUNK_MIN_ROWS + CHUNK_ALIGN) return 0;
  const size_t tail = CHUNK_MIN_ROWS + rows % CHUNK_MIN_ROWS;
  return tail <= cap ? tail : 0;
}
#endif

// Align chunked triangleAttentionGrid row count so every chunk has >= 64 rows (fl90::use)
// and every non-final chunk is a multiple of 8 rows (af2SpSoftWgmmaK 8-row CTA alignment).
inline size_t alignChunkSize(size_t L, size_t rawR) {
  if (L <= CHUNK_MIN_ROWS || rawR >= L) { return L; }
#if LF_AF2_SP_CHUNK64
  if (const size_t tail = narrowTail(L, rawR)) { return tail; }
#endif
  const size_t last = CHUNK_MIN_ROWS + (L % CHUNK_ALIGN);
  if (L <= last + CHUNK_MIN_ROWS) { return L; }
  const size_t body = L - last;
  size_t r = (rawR / CHUNK_ALIGN) * CHUNK_ALIGN;
  if (r < CHUNK_MIN_ROWS + CHUNK_ALIGN) { r = CHUNK_MIN_ROWS + CHUNK_ALIGN; }
  if (r >= L) { return L; }
  while (r < L) {
    const size_t k = (body + r - 1u) / r;
    if (body >= CHUNK_MIN_ROWS * k) { break; }
    r += CHUNK_ALIGN;
  }
  return (r >= L) ? L : r;
}

inline size_t nextChunkRows(size_t remaining, size_t R) {
  if (R == 0u || remaining <= R) { return remaining; }
#if LF_AF2_SP_CHUNK64
  if (narrowTail(remaining, R)) { return CHUNK_MIN_ROWS; }
#endif
  const size_t last = CHUNK_MIN_ROWS + (remaining % CHUNK_ALIGN);
  if (remaining < last + CHUNK_MIN_ROWS) { return remaining; }
  const size_t body = remaining - last;
  const size_t k = (body - 1u) / R + 1u;
  if (k <= 1u) { return body; }
  const size_t reserve = (k - 1u > body / CHUNK_MIN_ROWS) ? body : CHUNK_MIN_ROWS * (k - 1u);
  const size_t maxTake = (body > reserve) ? (body - reserve) : CHUNK_MIN_ROWS;
  return (maxTake < R) ? maxTake : R;
}

// IEEE-754 FP16 / FP8-E4M3 bit-pattern classifiers shared by kernels & host unit tests.
AF2SP_HD bool isFp16NanOrPosInf(uint16_t u) {
  return ((u & 0x7fffu) > 0x7c00u) || (u == 0x7c00u);
}

AF2SP_HD bool isFp16NegInf(uint16_t u) {
  return u == 0xfc00u;
}

// SWAR: non-zero iff any of the 4 E4M3 bytes in w is NaN (0x7f or 0xff).
AF2SP_HD uint32_t hasE4m3NanU32(uint32_t w) {
  const uint32_t m = w & 0x7f7f7f7fu;
  return (m + 0x01010101u) & 0x80808080u;
}

// SWAR: non-zero iff either of the 2 FP16 lanes in w is NaN, +Inf, or -Inf (exp == 0x1f).
AF2SP_HD uint32_t hasFp16NonFinU32(uint32_t w) {
  const uint32_t e = w & 0x7c007c00u;
  return (e + 0x04000400u) & 0x80008000u;
}

using HookFn = uint32_t* (*)(
    void* ctx,
    const void* qPtr, const void* kPtr, const half* bias, int stride, bool biasT,
    int n, int r, int heads,
    bool is8, bool pv8t, bool pv8tPack, bool qPacked, bool qCompact,
    int kT, int kvRg4, int qHp, float qkScale, int itemKind,
    int nr, int stag, cudaStream_t stream, bool pdlUse);

inline int envInt2(const char* a, const char* b, int defVal) {
#if LF_AF2_SP_ENV != 0
  if (const char* v = std::getenv(a)) { return std::atoi(v); }
  if (b) {
    if (const char* v = std::getenv(b)) { return std::atoi(v); }
  }
#else
  (void)a;
  (void)b;
#endif
  return defVal;
}

inline int envInt3(const char* a, const char* b, const char* c, int defVal) {
#if LF_AF2_SP_ENV != 0
  if (const char* v = std::getenv(a)) { return std::atoi(v); }
  if (b) {
    if (const char* v = std::getenv(b)) { return std::atoi(v); }
  }
  if (c) {
    if (const char* v = std::getenv(c)) { return std::atoi(v); }
  }
#else
  (void)a;
  (void)b;
  (void)c;
#endif
  return defVal;
}

inline bool enabled() {
#if !LF_AF2_SP_ON
  return false;
#elif LF_AF2_SP_ENV != 0
  static const bool on = envInt2("AF3_AF2_SP", "LF_AF2_SP", (LF_AF2_SP >= 2) ? 1 : 0) > 0;
  return on;
#else
  return true;
#endif
}

inline bool msaEnabled() {
#if !LF_AF2_SP_ON
  return false;
#elif LF_AF2_SP_ENV != 0
  static const bool on = envInt2("AF3_AF2_MSA_SP", "LF_AF2_MSA_SP", (LF_AF2_SP >= 2 && LF_AF2_MSA_SP != 0) ? 1 : 0) > 0;
  return enabled() && on;
#else
  return (LF_AF2_MSA_SP != 0);
#endif
}

inline bool denseLastEnabled() {
#if !LF_AF2_SP_ON
  return false;
#elif LF_AF2_SP_ENV != 0
  static const bool on = envInt2("AF3_AF2_SP_DENSE_LAST", "LF_AF2_SP_DENSE_LAST", LF_AF2_SP_DENSE_LAST) > 0;
  return on;
#else
  return (LF_AF2_SP_DENSE_LAST > 0);
#endif
}

inline int minN(bool isMsa, bool is8) {
#if LF_AF2_SP_ENV != 0
  if (isMsa) {
    static const int v = envInt3("AF3_AF2_MSA_SP_MIN_N", "AF3_AF2_SP_MIN_N", nullptr, LF_AF2_MSA_SP_MIN_N);
    return v;
  }
  if (is8) {
    static const int v = envInt3("AF3_AF2_SP8_MIN_N", "AF3_AF2_SP_MIN_N", nullptr, LF_AF2_SP8_MIN_N);
    return v;
  }
  static const int v = envInt3("AF3_AF2_SP16_MIN_N", "AF3_AF2_SP_MIN_N", nullptr, LF_AF2_SP16_MIN_N);
  return v;
#else
  if (isMsa) { return LF_AF2_MSA_SP_MIN_N; }
  return is8 ? LF_AF2_SP8_MIN_N : LF_AF2_SP16_MIN_N;
#endif
}

inline int minActivePairN() {
  const int m8 = minN(false, true);
  const int m16 = minN(false, false);
  return (m8 < m16) ? m8 : m16;
}

inline int minActiveN() {
  int m = minActivePairN();
  if (msaEnabled()) {
    const int mm = minN(true, true);
    if (mm < m) { m = mm; }
  }
  return m;
}

inline int maxN() {
#if LF_AF2_SP_ENV != 0
  static const int v = envInt2("AF3_AF2_SP_MAX_N", nullptr, MAX_SP_N);
  return (v > MAX_SP_N) ? MAX_SP_N : v;
#else
  return MAX_SP_N;
#endif
}

inline int skipBlocks() {
#if LF_AF2_SP_ENV != 0
  static const int v = envInt2("AF3_AF2_SP_SKIP_B", "LF_AF2_SP_SKIP_B", LF_AF2_SP_SKIP_B);
  return (v < 0) ? 0 : v;
#else
  return (LF_AF2_SP_SKIP_B < 0) ? 0 : LF_AF2_SP_SKIP_B;
#endif
}

inline bool pairExtraEnabled() {
#if LF_AF2_SP_ENV != 0
  static const int v = envInt2("AF3_AF2_SP_EXTRA", "LF_AF2_SP_EXTRA", LF_AF2_SP_EXTRA);
  return v > 0;
#else
  return (LF_AF2_SP_EXTRA > 0);
#endif
}

inline bool pairEligible(const std::string& S, int blk, bool starting) {
  (void)starting;
  if (S.rfind("evoformer/evoformer_iteration/", 0) == 0) {
    return blk >= skipBlocks() && blk < 48;
  }
  if (S.rfind("evoformer/extra_msa_stack/", 0) == 0 && pairExtraEnabled()) {
    return blk >= 0 && blk < 4;
  }
  return false;
}

inline bool msaEligible(const std::string& S, int blk) {
  return S == "evoformer/evoformer_iteration/" && blk >= skipBlocks() && blk < 48;
}

#if LF_AF2_SP_ON
bool sm90Ready();
void bindFoldWorkspace(void* devPtr, const WorkspaceLayout& lay);
void clearFoldState();
uint32_t* spSelectHook(
    void* ctx,
    const void* qPtr, const void* kPtr, const half* bias, int stride, bool biasT,
    int n, int r, int heads,
    bool is8, bool pv8t, bool pv8tPack, bool qPacked, bool qCompact,
    int kT, int kvRg4, int qHp, float qkScale, int itemKind,
    int nr, int stag, cudaStream_t stream, bool pdlUse);
#else
inline bool sm90Ready() { return false; }
inline void bindFoldWorkspace(void*, const WorkspaceLayout&) {}
inline void clearFoldState() {
  FOLD_ACTIVE = false;
  DENSE_THIS_PASS = false;
  SEER16_ACTIVE = false;
}
inline uint32_t* spSelectHook(
    void*, const void*, const void*, const half*, int, bool,
    int, int, int, bool, bool, bool, bool, bool,
    int, int, int, float, int, int, int, cudaStream_t, bool) {
  return nullptr;
}
#endif

}  // namespace af2sp
