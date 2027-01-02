// seer_sm89.h - Opt-in Ada (sm_89) Seer-Mean64 block-sparse pair attention (--fp8 --approx=2, 900..4096t).
// Separate translation unit (seer_sm89_tu.cu); compiles to nothing when LF_SEER_SM89 == 0.
// The dispatch in af3.cu wants more than the switch and the token range: the default precision path
// (--fast is retired and ignored; the internal fast is set outside --f32), --spatt, approx level 2,
// at least one recycle, a 128-wide pair with fp8Attn() -- still required even in a build that
// includes LF_SEER_SM89_WIDE, whose alternative needs width 256 or 320 with a 32-wide head -- an
// unsharded job carrying batch.asymId, and early stopping disabled.
// A positive --recycle-tolerance turns this selector off, and other fast sparse paths with it. Before timing, check a
// profile for the launch: seer_sm89::flash8hSeerSm89K, and on a 128-SM RTX 4090 with LF_SEER_SM89_FUSE_GIN also
// seer_sm89::gridInP16SeerSm89K in place of emb12::queryK.
#pragma once
#ifndef LF_SEER_SM89
#define LF_SEER_SM89 0
#endif
#ifndef LF_SEER_SM89_MIN_N
#define LF_SEER_SM89_MIN_N 900
#endif
#ifndef LF_SEER_SM89_MAX_N
#define LF_SEER_SM89_MAX_N 4096
#endif
#if LF_SEER_SM89
static_assert(LF_SEER_SM89_MAX_N <= 4096, "seer_sm89 itemMask uses uint64_t (<= 64 tiles of 64 tokens)");
#endif
// Opt-in warp minimum for stable top-K ties on Ada.
#ifndef LF_SEER_SM89_MIN_REDUX
#define LF_SEER_SM89_MIN_REDUX 0
#endif
#ifndef LF_SEER_SM89_K
#define LF_SEER_SM89_K 6
#endif
#ifndef LF_SEER_SM89_DIAG
#define LF_SEER_SM89_DIAG 2  // 1 query tile, 2 row tiles. Add 4 or 8 for their respective neighbours.
#endif
#ifndef LF_SEER_SM89_WIDE
#define LF_SEER_SM89_WIDE 0
#endif
#ifndef LF_SEER_SM89_FUSE_GIN
#define LF_SEER_SM89_FUSE_GIN 0
#endif
#ifndef LF_SEER_SM89_SKIP_SAT
#define LF_SEER_SM89_SKIP_SAT 0
#endif
#if LF_SEER_SM89_SKIP_SAT < 0 || LF_SEER_SM89_SKIP_SAT > 1
#error "LF_SEER_SM89_SKIP_SAT must be 0 or 1"
#endif
#ifndef LF_TLS
#define LF_TLS
#endif

#if LF_SEER_SM89
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "h90_api.h"

namespace seer_sm89 {

struct MetaBuf {
  half*     qMean    = nullptr; // [maxN][maxT][maxW]
  half*     kMean    = nullptr; // [maxN][maxT][maxW]
  float*    bMax     = nullptr; // [maxH][maxT][maxT]
  uint64_t* itemMask = nullptr; // [maxRG4][maxH][maxT]
  int maxN = 0, maxT = 0, maxW = 0, maxH = 0, maxRG4 = 0;
  // Resolved once on this job's device before any graph capture.
  bool wideReady = false, ginReady = false;
  const half* bMaxBias = nullptr;
  int bMaxN = 0, bMaxH = 0, bMaxStride = 0;
  const half* fusedQkvg = nullptr;
  const uint8_t* fusedK8 = nullptr;
  int fusedN = 0;
  size_t fusedRows = 0;
};

inline MetaBuf& meta() {
  static LF_TLS MetaBuf m{};
  return m;
}

inline LF_TLS bool SPARSE_PASS = false;
inline LF_TLS bool ARMED = false;
inline LF_TLS int ROW_BASE = 0;
inline LF_TLS uint64_t CHAIN_FLOOR_MASK = 0ull;
inline LF_TLS bool FUSE_WANT = false;
inline LF_TLS float FUSE_SCALE = 0.f;

inline void clearBMax() {
  auto& m = meta();
  m.bMaxBias = nullptr;
  m.bMaxN = 0;
  m.bMaxH = 0;
  m.bMaxStride = 0;
}

inline bool maskSaturated(int n) {
  if (n <= 0) return false;
  const uint64_t T = ((uint64_t)n + 63u) / 64u;
  const uint64_t fullM = (T >= 64u) ? ~0ull : ((1ull << T) - 1ull);
  const uint64_t kWant = (uint64_t)(LF_SEER_SM89_K > 3 ? LF_SEER_SM89_K : 3);
  return ((CHAIN_FLOOR_MASK & fullM) == fullM) || (kWant >= T);
}

struct Scope {
  bool prevArmed;
  int prevRowBase;
  Scope(bool arm, int rowBase) : prevArmed(ARMED), prevRowBase(ROW_BASE) {
    if (rowBase == 0) clearBMax();
    ARMED = arm;
    ROW_BASE = rowBase;
  }
  ~Scope() {
    ARMED = prevArmed;
    ROW_BASE = prevRowBase;
  }
};

struct FuseScope {
  bool prevWant;
  float prevScale;
  FuseScope(bool w, float s) : prevWant(FUSE_WANT), prevScale(FUSE_SCALE) {
    FUSE_WANT = w;
    FUSE_SCALE = s;
  }
  ~FuseScope() {
    FUSE_WANT = prevWant;
    FUSE_SCALE = prevScale;
  }
};

inline void clearFused() {
  auto& m = meta();
  m.fusedQkvg = nullptr;
  m.fusedK8 = nullptr;
  m.fusedN = 0;
  m.fusedRows = 0;
}

inline bool align256Checked(size_t x, size_t& out) {
  if (x > (~(size_t)0) - 255u) return false;
  out = (x + 255u) & ~(size_t)255u;
  return true;
}

inline bool mulSizeChecked(size_t a, size_t b, size_t& out) {
  if (a != 0u && b > (~(size_t)0) / a) return false;
  out = a * b;
  return true;
}

inline bool addSizeChecked(size_t a, size_t b, size_t& out) {
  if (b > (~(size_t)0) - a) return false;
  out = a + b;
  return true;
}

struct MetaLayout {
  size_t qk = 0;
  size_t bm = 0;
  size_t mk = 0;
  size_t total = 0;
  int T = 0;
  int H = 0;
  int RG4 = 0;
  bool ok = false;
};

inline MetaLayout metaLayoutFor(int n, int C) {
  if (n <= 0 || n > LF_SEER_SM89_MAX_N || C < 32 || (C % 32) != 0) return {};
  const int T = (n + 63) / 64;
  const int H = C / 32;
  const int RG4 = (n + 3) / 4;
  size_t qkRaw = 0, bmRaw = 0, mkRaw = 0;
  size_t qk = 0, bm = 0, mk = 0, qk2 = 0, qk2Bm = 0, total = 0;
  if (!mulSizeChecked((size_t)n, (size_t)T, qkRaw) ||
      !mulSizeChecked(qkRaw, (size_t)C, qkRaw) ||
      !mulSizeChecked(qkRaw, sizeof(half), qkRaw) ||
      !align256Checked(qkRaw, qk)) return {};
  if (!mulSizeChecked((size_t)H, (size_t)T, bmRaw) ||
      !mulSizeChecked(bmRaw, (size_t)T, bmRaw) ||
      !mulSizeChecked(bmRaw, sizeof(float), bmRaw) ||
      !align256Checked(bmRaw, bm)) return {};
  if (!mulSizeChecked((size_t)RG4, (size_t)H, mkRaw) ||
      !mulSizeChecked(mkRaw, (size_t)T, mkRaw) ||
      !mulSizeChecked(mkRaw, sizeof(uint64_t), mkRaw) ||
      !align256Checked(mkRaw, mk)) return {};
  if (!addSizeChecked(qk, qk, qk2) ||
      !addSizeChecked(qk2, bm, qk2Bm) ||
      !addSizeChecked(qk2Bm, mk, total)) return {};
  return MetaLayout{qk, bm, mk, total, T, H, RG4, true};
}

inline size_t metaBytesFor(int n, int C) {
  const MetaLayout l = metaLayoutFor(n, C);
  return l.ok ? l.total : 0u;
}

inline void bindMeta(void* base, int n, int C) {
  auto& m = meta();
  const MetaLayout l = metaLayoutFor(n, C);
  if (!base || !l.ok) {
    m = MetaBuf{};
    return;
  }
  auto* p = static_cast<uint8_t*>(base);
  m.qMean    = reinterpret_cast<half*>(p);
  m.kMean    = reinterpret_cast<half*>(p + l.qk);
  m.bMax     = reinterpret_cast<float*>(p + 2u * l.qk);
  m.itemMask = reinterpret_cast<uint64_t*>(p + 2u * l.qk + l.bm);
  m.maxN = n; m.maxT = l.T; m.maxW = C; m.maxH = l.H; m.maxRG4 = l.RG4;
  m.bMaxBias = nullptr; m.bMaxN = 0; m.bMaxH = 0; m.bMaxStride = 0;
  m.fusedQkvg = nullptr; m.fusedK8 = nullptr; m.fusedN = 0; m.fusedRows = 0;
}

inline bool canLaunchShape(int n, int heads, size_t rows) {
  const auto& m = meta();
  return SPARSE_PASS && m.qMean != nullptr && m.kMean != nullptr &&
         m.bMax != nullptr && m.itemMask != nullptr &&
         m.maxN > 0 && m.maxN <= LF_SEER_SM89_MAX_N &&
         n >= LF_SEER_SM89_MIN_N && n <= m.maxN &&
         heads > 0 && heads <= m.maxH && heads <= m.maxW / 32 &&
         rows > 0 && rows <= (size_t)n && ((n + 63) / 64) >= 4;
}

inline bool canLaunch(int n, int heads, size_t rows) {
  return ARMED && canLaunchShape(n, heads, rows) && ROW_BASE >= 0 && ROW_BASE <= n - (int)rows;
}

LF_SM89_FALSE(bool ready());

LF_SM89_ACTION(void launchFlash8h(bool nogate, bool qgPack, const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                   const half* bias, int biasStride, half* out, int n, int NK, int heads, size_t rows,
                   int sw, unsigned* pvOvf, const float* vCorr, cudaStream_t stream));

#if defined(LF_BUILD_NO_SM89)
inline const uint64_t* buildMaskF16(const half*, const half*, int, int, int, size_t,
                                    float, const float*, size_t, size_t,
                                    cudaStream_t, int& outT64) {
  outT64 = 0;
  return nullptr;
}
#else
const uint64_t* buildMaskF16(const half* qkvg, const half* bias, int biasStride, int n, int heads, size_t rows,
                             float scale, const float* qBias, size_t rowStride, size_t posStride,
                             cudaStream_t stream, int& outT64);
#endif

#if LF_SEER_SM89_FUSE_GIN
LF_SM89_FALSE(bool readyGridInP16());
LF_SM89_ACTION(void launchGridInP16(bool h16, const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                     const half* Wq, half* out, uint8_t* k8, uint8_t* vt8,
                     int n, int row0, int rows, int wRows, bool tr,
                     const half* Wb, half* bias, int heads, int stride, bool swap, float q8s,
                     unsigned* pvOvf, const float* qb, bool qgPack, const float* vCorr,
                     cudaStream_t stream));

LF_SM89_FALSE(bool readyGridIn16());
LF_SM89_ACTION(void launchGridIn16(bool tr, const __nv_bfloat16* pair, const float* sc, const float* of,
                    const half* packedW, const float* gateBias, half* qkvgOut, half* bias,
                    int n, int stride, int heads, int Wd, bool swapBias,
                    int r0, int rows, float scale, cudaStream_t stream));
#endif

}  // namespace seer_sm89
#endif
