// mx8grid12host.cuh - host dispatcher, capture-safe per-weight cache, and L2-aware scratch management for mx8grid12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_GRID_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8grid12.h"
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
namespace mx8g12 {

struct Packed {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW{};
#if LF_MXFP8_GRID_1P256_SM12 || LF_MXFP8_GRID_1PWIDE_SM12
  CUtensorMap tmW64{};
  bool hasTmW64 = false;
#endif
  const half* wSrc = nullptr;
  int K = 0, N = 0;
};
#if LF_MPFA12_SM12
struct PackedGiNv4 {
  uint8_t* w4 = nullptr;
  uint32_t* sfW4 = nullptr;
  float* dScale = nullptr;
  unsigned* amax = nullptr;
  CUtensorMap tmW4{};
  const half* wSrc = nullptr;
};
inline const PackedGiNv4* packedWeightsGiNv4(const std::string& key, const half* W, unsigned* ovf) {
  auto freeE = [](PackedGiNv4& v) {
    if (v.w4) CK(lfFree(v.w4));
    if (v.sfW4) CK(lfFree(v.sfW4));
    if (v.dScale) CK(lfFree(v.dScale));
    if (v.amax) CK(lfFree(v.amax));
    v = {};
  };
  static LF_TLS std::map<std::string, PackedGiNv4> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([freeE] {
      for (auto& [k, v] : cache) freeE(v);
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == W) return &it->second;
  if (capturingNow()) return nullptr;
  if (!nv4GiReady(STREAM)) return nullptr;
  if (it != cache.end()) {
    freeE(it->second);
    cache.erase(it);
  }
  PackedGiNv4 e; e.wSrc = W;
  CK(keptMalloc(&e.w4, 2048u * 256u));
  CK(keptMalloc(&e.sfW4, 16u * 8u * 128u * sizeof(uint32_t)));
  CK(keptMalloc(&e.dScale, 4u * sizeof(float)));
  CK(keptMalloc(&e.amax, 4u * sizeof(unsigned)));
  const bool ok = packWeightsNv4(W, e.w4, e.sfW4, e.dScale, e.amax, ovf, STREAM) &&
                  encodeWeightMapNv4(&e.tmW4, e.w4);
  if (!ok) {
    freeE(e);
    return nullptr;
  }
  return &(cache[key] = e);
}
#endif

inline bool supportedK(int K) {
  return K == 256 || K == 320 || K == 384 || K == 448 || K == 512;
}

inline bool isConfPrefix(const std::string& pre) {
  return pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0;
}

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

LF_ONCE_P const Packed* packedWeights(const std::string& key, const half* W, int K, int N, unsigned* ovf, const half* hostQk = nullptr)
#if LF_BODY_P
{
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(lfFree(v.w8));
        if (v.sfW) CK(lfFree(v.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == W && it->second.K == K && it->second.N == N)
    return &it->second;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
  // A compact cache hit uses the source of the original projection as its identity.
  // Keep the existing full-width fallback on a compact miss during graph capture.
  if (hostQk && (K != 256 || N != 768 || !lfOutsideCapture(STREAM))) return nullptr;
#else
  (void)hostQk;
#endif
  if (it != cache.end()) {
    CaptureRelaxed scope;
    if (it->second.w8) CK(lfFree(it->second.w8));
    if (it->second.sfW) CK(lfFree(it->second.sfW));
    cache.erase(it);
  }
  const int nT = (N + 127) >> 7;
  const int nk64 = K >> 6;
  Packed p{};
  p.wSrc = W; p.K = K; p.N = N;
  CK(keptMalloc(&p.w8, (size_t)nT * 128 * (size_t)K));
  CK(keptMalloc(&p.sfW, (size_t)nT * (size_t)nk64 * 128 * sizeof(uint16_t)));
  if (!encodeWeightMap(&p.tmW, p.w8, K, N)) {
    CaptureRelaxed scope;
    CK(lfFree(p.w8));
    CK(lfFree(p.sfW));
    return nullptr;
  }
#if LF_MXFP8_GRID_1P256_SM12 || LF_MXFP8_GRID_1PWIDE_SM12
  const bool want1P =
#if LF_MXFP8_GRID_1P256_SM12
      (K == 256) ||
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
      (K == 320 || K == 384) ||
#endif
      false;
  if (want1P) p.hasTmW64 = encodeWeightMap64(&p.tmW64, p.w8, K, N);
#endif
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
    if (hostQk) {
      // Stage the half Q/K in the unused V/G tail of the 192 KiB destination.
      // The first kernel writes only the first 64 KiB. Same-stream order lets
      // the second overwrite the tail once the first has finished reading it.
      constexpr int qkBytes = 256 * 256;
      static_assert(qkBytes * (1 + sizeof(half)) == 256 * 768);
      auto* stage = reinterpret_cast<half*>(p.w8 + qkBytes);
      CK(cudaMemcpyAsync(stage, hostQk, qkBytes * sizeof(half), cudaMemcpyHostToDevice, STREAM));
      packWeights(stage, p.w8, p.sfW, 256, 256, ovf, STREAM);
      CK(cudaGetLastError());
      packWeightsQk32Vg(W, p.w8 + qkBytes, p.sfW + 256 * (256 / 64), ovf, STREAM);
    } else
#endif
    {
      packWeights(W, p.w8, p.sfW, K, N, ovf, STREAM);
    }
    CK(cudaGetLastError());
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWeights(W, p.w8, p.sfW, K, N, ovf, side);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}
#else
;
#endif

inline int chunkRows(size_t prs, int K, int N, bool isOut) {
  static LF_TLS int sms = 0;
  static LF_TLS size_t l2Bytes = 0;
  if (!sms) {
    int dev = 0, s = 0, l2 = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    sms = s > 0 ? s : 64;
    l2Bytes = l2 > 0 ? (size_t)l2 : (size_t)(24u * 1024u * 1024u);
  }
  const size_t budget = std::max<size_t>(4ull * 1024 * 1024, isOut ? l2Bytes / 6u : l2Bytes / 3u);
  const size_t nT = (size_t)((N + 127) / 128);
  const size_t waveTiles = std::max<size_t>(1, ((size_t)2 * (size_t)sms + nT - 1) / nT);
  const size_t maxTiles = std::max<size_t>(1, (budget / (size_t)K) / 128u);
  const size_t chunkTiles = (maxTiles >= waveTiles) ? (maxTiles / waveTiles) * waveTiles : maxTiles;
  const size_t ch = std::min<size_t>(std::max<size_t>(128, chunkTiles * 128u), 65536u);
  return (int)std::min<size_t>(prs, ch);
}

#if LF_MXFP8_GRID_1P256_SM12
// Require >= 1.5 full 2-CTA/SM waves so small grids (e.g. n=256 on 188 SMs) avoid a 2nd-wave tail vs 2-pass.
inline bool can1P256(size_t prs) {
  const int sms = gemm16Sms();
  return sms > 0 && ((prs + 127u) >> 7) >= (size_t)sms * 3u && fitsSmem(SMEM_1P256);
}
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
// 1-CTA/SM BN=128 single-pass wide gridIn for sm_120 (C in {320, 384, 512}, plus C=448 & sm_121 under 1PBIG_EXT):
// Require >= 3 full 1-CTA/SM waves so short 2-wave grids stay on 2-pass:
//   C=320, 384 (BM=192): n >= 329 on 188 SMs (ceil(329^2/192) = 564 == 3*188).
//   C=448, 512 (BM=128): n >= 269 on 188 SMs (ceil(269^2/128) = 566 >= 3*188).
inline bool can1PBig(size_t prs, int C, bool ignoreWave = false) {
#if LF_WIDE_F8_MODELS_SM12
  if (ccOf() == 121) {
    // Stock sm_121 enables only verified C=320/512 half-output 1PBig (keep 256, 384, 448, and FP8 off).
    if (ignoreWave || (C != 320 && C != 512)) return false;
  } else if (ccOf() != 120 || (C == 256 && C != jobF8Width)) {
    return false;
  }
#endif
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (ccOf() == 121 && (ignoreWave || C == 256 || C == 448)) return false;
#if LF_MXFP8_GRID_1PBIG_448_SM12
  if (C != 320 && C != 384 && C != 448 && C != 512 && !((LF_WIDE_F8L128_SM12 & 1) && ignoreWave && C == 256)) return false;
#else
  if (C != 320 && C != 384 && C != 512 && !((LF_WIDE_F8L128_SM12 & 1) && ignoreWave && C == 256)) return false;
#endif
#else
  if (ccOf() != 120) return false;
  if (C != 320 && C != 384 && C != 512) return false;
#endif
  const int sms = gemm16Sms();
  if (sms <= 0 || !fitsSmem(smem1PBig(C))) return false;
  if (ignoreWave) return true;
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  const size_t bm = (C == 448 || C == 512) ? 128u : 192u;
#else
  const size_t bm = (C == 512) ? 128u : 192u;
#endif
  return ((prs + bm - 1u) / bm) >= (size_t)sms * 3u;
}
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
// Require >= 2.5 full 2-CTA/SM waves (N <= 512, n >= 301 on 188 SMs) or >= 3.5 full waves (N > 512, n >= 356 on 188 SMs)
// so short grids stay on 2-pass (which splits across nT weight tiles) while medium/long grids take 0-scratch 1-pass.
inline bool can1PWide(size_t prs, int C, int N) {
  const int sms = gemm16Sms();
  const size_t minCtas = (size_t)sms * (N <= 512 ? 5u : 7u);
  return sms > 0 && ((prs + 95u) / 96u) >= minCtas && fitsSmem(smem1PWide(C));
}
#endif

#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
inline bool qk32CompactEligible(const std::string& pre, int n, size_t rows, int C, int Wd, int heads,
                                bool allowCompactCtx) {
  if (!allowCompactCtx || C != 256 || Wd != 256 || heads != 4) return false;
  if (n < fg2r64_sm12::BK32_MIN_N || !rows || rows > (size_t)n || (size_t)n * heads > 65535u) return false;
  const size_t psC = 768u, rsC = (size_t)n * 768u;
  if (((rsC | psC) & 31u) != 0) return false;
  if (!lfmath::allowApprox() || !approxAllowed(2)) return false;
  if (!fitsSmem(fg2r64_sm12::BK32_SMEM) || !fg2r64_sm12::ready(capturingNow())) return false;
  return live::CHAI_QK32.count(pre) != 0;
}
inline const Packed* packedQk32Compact(const std::string& pre, const half* Wqkvg, int C, int Wd, unsigned* ovf) {
  if (C != 256 || Wd != 256) return nullptr;
  const auto it = live::CHAI_QK32.find(pre);
  if (it == live::CHAI_QK32.end()) return nullptr;
  return packedWeights(pre + ".mx8gi12.qk32", Wqkvg, C, 3 * Wd, ovf, it->second.data());
}
#endif

inline bool canPairIn(const std::string& pre, const float* pair, int n, int C, int Wd, int heads, size_t pairs, bool allowQk32Compact = false) {
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (heads <= 0 || heads > 16 || n <= 0 || pairs < 16384 || pairs > (size_t)UINT32_MAX) return false;
  if (!pair || (((uintptr_t)pair) & 15u) != 0 || !fitsSmem(SMEM)) return false;
  if ((((uintptr_t)W(pre + ".actNormScale") | (uintptr_t)W(pre + ".actNormOffset")) & 7u) != 0) return false;
  if (hasW(pre + ".gatingQueryBias") && (((uintptr_t)W(pre + ".gatingQueryBias")) & 7u) != 0) return false;
  const std::string qk = qkvgWeight(pre, C, Wd, true);
  if (lenW(qk) != (size_t)C * (size_t)(4 * Wd)) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
#if LF_MPFA12_SM12
  if (C == 512 && Wd == 512 && heads == 8 && ccOf() == 120 && approxAllowed(2) && lfmath::allowApprox() &&
      mpfa12::MODEL_ON && !mpfa12::IN_CONF_HEAD && MASK_ALL_ONES && n <= 4096 &&
      mpfa12::ready(STREAM) && mpfa12::producerReady(STREAM)) {
    if (packedWeightsGiNv4(pre + ".mx8gi12.nv4", Wh(qk), ovf) != nullptr) return true;
  }
#endif
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
  if (qk32CompactEligible(pre, n, (size_t)n, C, Wd, heads, allowQk32Compact)) {
    if (packedQk32Compact(pre, Wh(qk), C, Wd, ovf) != nullptr) return true;
  }
#endif
  (void)allowQk32Compact;
  return packedWeights(pre + ".mx8gi12", Wh(qk), C, 4 * Wd, ovf) != nullptr;
}

LF_ONCE_P bool runGridInPair(const std::string& pre, const float* pair,
                          const float* lnScale, const float* lnOffset,
                          const half* Wqkvg, const float* gateBias, half* qkvgOut,
                          int n, size_t r0, size_t rows, int C, int Wd, bool tr
#if LF_MOL1_F8L128_SM12
                          , const F8Out* f8Opt = nullptr
#endif
                          , int heads = 0, bool allowQk32Compact = false, bool* outCompact768 = nullptr
                          )
#if LF_BODY_P
{
  const size_t prs = rows * (size_t)n;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (!pair || !lnScale || !lnOffset || !Wqkvg || !qkvgOut || prs == 0 || prs > (size_t)UINT32_MAX) return false;
  if ((((uintptr_t)pair | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  if (outCompact768) *outCompact768 = false;
  bool useC = false;
  const Packed* p = nullptr;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
  if (qk32CompactEligible(pre, n, rows, C, Wd, heads, allowQk32Compact)) {
    p = packedQk32Compact(pre, Wqkvg, C, Wd, ovf);
    useC = (p != nullptr);
  }
#endif
  (void)heads; (void)allowQk32Compact;
  if (!p) p = packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  if (!p) return false;

  const int N = useC ? (3 * Wd) : (4 * Wd);
#if LF_MOL1_F8L128_SM12
  // An FP8 request must never return success from a half-output producer.
  // A short final chunk still uses the same format as the first one.
  if (f8Opt) {
#if LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
    if (!can1PBig(prs, C, true)) return false;
    CK(cudaGetLastError());
    if (!launchGridInPair1PBigF8(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias,
                                 *f8Opt, n, r0, rows, N, Wd, ovf, STREAM)) return false;
    fl90::PV_HACC_USED = true;
    return true;
#else
    return false;
#endif
  }
#endif
#if LF_MXFP8_GRID_1P256_SM12
  // Pick one or two passes using the full job size for compact Q/K, even on a tail.
  if (C == 256 && p->hasTmW64 && can1P256(useC ? (size_t)n * n : prs)) {
    if (launchGridInPair1P256(tr, pair, lnScale, lnOffset, &p->tmW64, p->sfW, gateBias, qkvgOut,
                              n, r0, rows, N, Wd, ovf, STREAM)) {
      if (outCompact768) *outCompact768 = useC;
      fl90::PV_HACC_USED = true;
      return true;
    }
  }
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  if ((C == 320 || C == 384 || C == 448 || C == 512) && can1PBig(prs, C)) {
#else
  if ((C == 320 || C == 384 || C == 512) && can1PBig(prs, C)) {
#endif
    CK(cudaGetLastError());
    if (launchGridInPair1PBig(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                              n, r0, rows, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    CK(cudaGetLastError());
  }
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
  if ((C == 320 || C == 384) && p->hasTmW64 && can1PWide(prs, C, N)) {
    CK(cudaGetLastError());
    if (launchGridInPair1PWide(C, tr, pair, lnScale, lnOffset, &p->tmW64, p->sfW, gateBias, qkvgOut,
                               n, r0, rows, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    CK(cudaGetLastError());
  }
#endif
  const int rChunk = chunkRows(prs, C, N, false);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridInPair(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                                   x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, STREAM);
  if (ok) {
    if (outCompact768) *outCompact768 = useC;
    fl90::PV_HACC_USED = true;
  }
  return ok;
}
#else
;
#endif

inline bool runGridInAct(const std::string& pre, const half* act, const half* Wqkvg,
                         const float* gateBias, half* qkvgOut, size_t prs, int C, int Wd) {
  if (!MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (ccOf() == 121 && C < 320) return false;  // Gate-0 GB10: ACT C=256 is 0.93x (PairIn still wins 1.5x!)
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (!act || !Wqkvg || !qkvgOut || prs < 16384 || !fitsSmem(SMEM)) return false;
  if ((((uintptr_t)act | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  if (!p) return false;

  const int N = 4 * Wd;
  const int rChunk = chunkRows(prs, C, N, false);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridInAct(C, act, &p->tmW, p->sfW, gateBias, qkvgOut,
                                  x8, sfX, prs, N, Wd, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

inline bool runGridOutTrChunk(const std::string& pre, const P16* g16, const half* Wout,
                              float* pairRaw, int C, int Wd, int n, size_t r0, size_t rows) {
  const size_t prs = rows * (size_t)n;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || C <= 0 || (C % 64) != 0 || !supportedK(Wd)) return false;
  if (!g16 || !Wout || !pairRaw || n <= 0 || rows == 0 || rows > (size_t)n) return false;
  if (prs < 16384 || prs > (size_t)INT32_MAX || !fitsSmem(SMEM)) return false;
  if (lenW(pre + ".outputProjection") != (size_t)Wd * (size_t)C) return false;
  if ((((uintptr_t)g16 | (uintptr_t)pairRaw) & 15u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8go12", Wout, Wd, C, ovf);
  if (!p) return false;

  const int rChunk = chunkRows(prs, Wd, C, true);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)Wd);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(Wd >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridOutTrChunk(Wd, g16, &p->tmW, p->sfW, pairRaw, x8, sfX,
                                       C, n, r0, rows, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

#if LF_MXFP8_GRID_BIAS_SM12
struct PackedBias {
  half* wbT = nullptr;
  const half* wSrc = nullptr;
  int C = 0, heads = 0, hPad = 0;
};

inline const PackedBias* packedBiasWeights(const std::string& key, const half* Wb, int C, int heads, unsigned* ovf) {
  static LF_TLS std::map<std::string, PackedBias> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.wbT) CK(lfFree(v.wbT));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == Wb && it->second.C == C && it->second.heads == heads)
    return &it->second;
  if (it != cache.end()) {
    CaptureRelaxed scope;
    if (it->second.wbT) CK(lfFree(it->second.wbT));
    cache.erase(it);
  }
  const int hPad = heads <= 4 ? 4 : (heads <= 8 ? 8 : (heads <= 12 ? 12 : 16));
  PackedBias p{};
  p.wSrc = Wb; p.C = C; p.heads = heads; p.hPad = hPad;
  CK(keptMalloc(&p.wbT, (size_t)hPad * (size_t)C * sizeof(half)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packBiasWeights(Wb, p.wbT, C, heads, hPad, ovf, STREAM);
    CK(cudaGetLastError());
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packBiasWeights(Wb, p.wbT, C, heads, hPad, ovf, side);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

inline bool canFuseBias(const std::string& pre, int C, int heads, int n, int stride, const half* bias) {
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || heads <= 0 || heads > 16) return false;
  if (n <= 0 || stride < n || (stride & 7) != 0 || !bias || (((uintptr_t)bias) & 15u) != 0) return false;
  const std::string bp = pre + ".pairBiasProjection";
  if (!hasW(bp) || lenW(bp) != (size_t)C * (size_t)heads) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  return packedBiasWeights(pre + ".mx8gb12", Wh(bp), C, heads, ovf) != nullptr;
}

LF_ONCE_P bool runGridInPairBias(const std::string& pre, const float* pair,
                              const float* lnScale, const float* lnOffset,
                              const half* Wqkvg, const float* gateBias, half* qkvgOut,
                              const half* Wb, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                              int n, size_t rows, int C, int Wd, bool tr
#if LF_MOL1_F8L128_SM12
                              , const F8Out* f8Opt = nullptr
#endif
                              , bool allowQk32Compact = false, bool* outCompact768 = nullptr
                              )
#if LF_BODY_P
{
  const size_t prs = rows * (size_t)n;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (!pair || !lnScale || !lnOffset || !Wqkvg || !qkvgOut || !Wb || !biasOut) return false;
  if (heads <= 0 || heads > 16 || n <= 0 || biasStride < n || (biasStride & 7) != 0) return false;
  if (rows != (size_t)n || prs > (size_t)UINT32_MAX) return false;
  if ((((uintptr_t)pair | (uintptr_t)qkvgOut | (uintptr_t)biasOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  if (outCompact768) *outCompact768 = false;
  bool useC = false;
  const Packed* p = nullptr;
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
  if (qk32CompactEligible(pre, n, rows, C, Wd, heads, allowQk32Compact)) {
    p = packedQk32Compact(pre, Wqkvg, C, Wd, ovf);
    useC = (p != nullptr);
  }
#endif
  (void)allowQk32Compact;
  if (!p) p = packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  const PackedBias* pb = packedBiasWeights(pre + ".mx8gb12", Wb, C, heads, ovf);
  if (!p || !pb) return false;

  const int N = useC ? (3 * Wd) : (4 * Wd);
#if LF_MXFP8_GRID_1P256_SM12
  if (C == 256 && heads <= 8 && p->hasTmW64 && can1P256(prs)
#if LF_MOL1_F8L128_SM12
      && !f8Opt
#endif
     ) {
    if (launchGridInPairBias1P256(tr, pair, lnScale, lnOffset, &p->tmW64, p->sfW, gateBias, qkvgOut,
                                  pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                  n, N, Wd, ovf, STREAM)) {
      if (outCompact768) *outCompact768 = useC;
      fl90::PV_HACC_USED = true;
      return true;
    }
  }
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
  const bool extHeadOk =
#if LF_WIDE_F8_MODELS_SM12
      (ccOf() == 121) ? ((C == 320 || C == 512) && heads <= 16)
                      : (!jobF8Width ? (heads <= 8) : ((C == 384) ? (heads <= 12) : (heads <= 16)));
#else
      (ccOf() == 121) ? ((C == 320 || C == 512) ? (heads <= 16) : (C == 384 && heads <= 12))
                      : ((C == 384) ? (heads <= 12) : (heads <= 16));
#endif
#if LF_MXFP8_GRID_1PBIG_448_SM12
  const bool extLenOk = (heads <= 8) || (C == 448 || C == 512) || (n >= LF_MXFP8_GRID_1PBIG_H12_MIN_N);
  const bool wideF8Bias256 =
#if LF_MOL1_F8L128_SM12
      ((LF_WIDE_F8L128_SM12 & 1) && f8Opt && C == 256);
#else
      false;
#endif
  if ((C == 320 || C == 384 || C == 448 || C == 512 || wideF8Bias256) && extHeadOk && extLenOk && can1PBig(prs, C, wideF8Bias256)) {
#else
  const bool extLenOk = (heads <= 8) || (C == 512) || (n >= LF_MXFP8_GRID_1PBIG_H12_MIN_N);
  const bool wideF8Bias256 =
#if LF_MOL1_F8L128_SM12
      ((LF_WIDE_F8L128_SM12 & 1) && f8Opt && C == 256);
#else
      false;
#endif
  if ((C == 320 || C == 384 || C == 512 || wideF8Bias256) && extHeadOk && extLenOk && can1PBig(prs, C, wideF8Bias256)) {
#endif
#else
  if ((C == 320 || C == 384 || C == 512) && heads <= 8 && can1PBig(prs, C)) {
#endif
    CK(cudaGetLastError());
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_BIAS_SM12
    if (f8Opt && (C == 320 || ((LF_WIDE_F8L128_SM12 & 1) && C == 256) || ((LF_WIDE_F8L128_SM12 & 2) && C == 384)) &&
        launchGridInPairBias1PBigF8(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias,
                                    *f8Opt,
                                    pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                    n, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    if (f8Opt) return false;
#endif
    if (launchGridInPairBias1PBig(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                                  pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                  n, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    CK(cudaGetLastError());
  }
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
  if ((C == 320 || C == 384) && heads <= 8 && p->hasTmW64 && can1PWide(prs, C, N)) {
    CK(cudaGetLastError());
    if (launchGridInPairBias1PWide(C, tr, pair, lnScale, lnOffset, &p->tmW64, p->sfW, gateBias, qkvgOut,
                                   pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                   n, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    CK(cudaGetLastError());
  }
#endif
  const int rChunk = chunkRows(prs, C, N, false);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

#if LF_MOL1_F8L128_SM12
  if (f8Opt) return false;
#endif
  const bool ok = launchGridInPairBias(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                                       pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                       x8, sfX, n, N, Wd, rChunk, ovf, STREAM);
  if (ok) {
    if (outCompact768) *outCompact768 = useC;
    fl90::PV_HACC_USED = true;
  }
  return ok;
}
#else
;
#endif
#endif

#if LF_MPFA12_SM12
inline int mpfaRChunkFor(int n, int nPad, int C, int Wd) {
  const int N = 4 * Wd;
  const size_t prsPad = (size_t)n * (size_t)nPad;
  int rChunk = chunkRows(prsPad, C, N, false);
  const int maxMpfaCap = 65536;
  if (prsPad > (size_t)rChunk && prsPad <= (size_t)maxMpfaCap * 8) {
    const size_t nChunks = (prsPad + (size_t)maxMpfaCap - 1) / (size_t)maxMpfaCap;
    const size_t balanced = (((prsPad + nChunks - 1) / nChunks) + 127) & ~size_t(127);
    if (balanced <= (size_t)maxMpfaCap) rChunk = (int)balanced;
  }
  return (rChunk & ~127) > 0 ? (rChunk & ~127) : 128;
}
// Shared whole-pass VRAM budget for mpfaFuseBias, mpfaWhole, and grid.rows checks.
// Accounts for actual Q/K/V packed+scale bytes (32+4 + 32+4 + 64+2 = 138 B/row/head/pad),
// gate +128 pad, grid.gathered, grid.mx8* workspace, and NV4 workspace (when heads==8, Wd==512),
// capping held credit per allocation so extraKeep/LEVER_FLOOR never receive held credit.
struct MpfaHeldSlot {
  const char* name;
  size_t limit;
};
struct MpfaWholePlan {
  size_t totalBytes = 0;
  std::array<MpfaHeldSlot, 13> held{};
};
inline bool buildMpfaWholePlan(int n, int C, int Wd, int heads, MpfaWholePlan& out) {
  if (n <= 0 || n > 4096 || C <= 0 || Wd <= 0 || heads <= 0) return false;
  const int nPad = (n + 31) & ~31;
  const size_t prs = (size_t)n * (size_t)n;
  const size_t rhN = (size_t)n * (size_t)heads * (size_t)nPad;
  const int mpfaRc = mpfaRChunkFor(n, nPad, C, Wd);
  const int mpfaAp = (mpfaRc + 127) & ~127;
  const size_t qkBytes   = rhN * 32u;
  const size_t qksBytes  = rhN * 4u;
  const size_t vtBytes   = rhN * 64u;
  const size_t vsBytes   = rhN * 2u;
  const size_t gBytes    = (prs + 128u) * (size_t)Wd * sizeof(half);
  const size_t gathBytes = prs * (size_t)Wd * sizeof(half);
  const size_t x8Bytes   = (size_t)mpfaAp * (size_t)C;
  const size_t sfxBytes  = (size_t)(C >> 6) * (size_t)mpfaAp * sizeof(uint16_t);
  const bool needNv4 = (heads == 8 && (4 * Wd) == 2048);
  const size_t x4Bytes   = needNv4 ? (size_t)mpfaAp * 256u : 0u;
  const size_t sfx4Bytes = needNv4 ? 8u * (size_t)mpfaAp * sizeof(uint32_t) : 0u;
  const size_t inv4Bytes = needNv4 ? (size_t)mpfaAp * sizeof(float) : 0u;
  out.totalBytes = 2u * (qkBytes + qksBytes) + vtBytes + vsBytes + gBytes + gathBytes +
                   x8Bytes + sfxBytes + x4Bytes + sfx4Bytes + inv4Bytes;
  out.held = {{
    { "mpfa.q", qkBytes }, { "mpfa.qs", qksBytes },
    { "mpfa.k", qkBytes }, { "mpfa.ks", qksBytes },
    { "mpfa.vt", vtBytes }, { "mpfa.vs", vsBytes },
    { "mpfa.g", gBytes }, { "grid.gathered", gathBytes },
    { "grid.mx8x", x8Bytes }, { "grid.mx8sfx", sfxBytes },
    { "grid.nv4x", x4Bytes }, { "grid.nv4sfx", sfx4Bytes },
    { "grid.nv4invax", inv4Bytes }
  }};
  return true;
}
inline bool mpfaWholeFits(int n, int C, int Wd, int heads) {
  MpfaWholePlan p{};
  if (!buildMpfaWholePlan(n, C, Wd, heads, p)) return false;
  if (p.totalBytes > cardBytes() / 4) return false;
  return roomFor(p.totalBytes, {
    { p.held[0].name, p.held[0].limit }, { p.held[1].name, p.held[1].limit },
    { p.held[2].name, p.held[2].limit }, { p.held[3].name, p.held[3].limit },
    { p.held[4].name, p.held[4].limit }, { p.held[5].name, p.held[5].limit },
    { p.held[6].name, p.held[6].limit }, { p.held[7].name, p.held[7].limit },
    { p.held[8].name, p.held[8].limit }, { p.held[9].name, p.held[9].limit },
    { p.held[10].name, p.held[10].limit }, { p.held[11].name, p.held[11].limit },
    { p.held[12].name, p.held[12].limit }
  });
}
inline bool mpfaWholeRowsFit(int n, int C, int Wd, int heads, size_t extraKeep) {
  MpfaWholePlan p{};
  if (!buildMpfaWholePlan(n, C, Wd, heads, p)) return false;
  if (p.totalBytes > cardBytes() / 4) return false;
  if (extraKeep > SIZE_MAX - p.totalBytes) return false;
  size_t rem = p.totalBytes;
  const void* seen[16]; int nSeen = 0;
  for (const auto& h : p.held) {
    auto it = SCRATCH.find(heldAs(h.name));
    if (it == SCRATCH.end()) continue;
    const void* ptr = &it->second;
    bool dup = false;
    for (int i = 0; i < nSeen; ++i) if (seen[i] == ptr) { dup = true; break; }
    if (dup) continue;
    if (nSeen < 16) seen[nSeen++] = ptr;
    rem -= std::min(rem, std::min(h.limit, it->second.second));
  }
  const std::pair<size_t, std::string> asked{ p.totalBytes + extraKeep, "mpfa.rows" };
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cap != cudaStreamCaptureStatusNone) {
    auto it = ROOM_ANSWERED.find(asked);
    return it != ROOM_ANSWERED.end() ? it->second : (rem == 0);
  }
  if (extraKeep > SIZE_MAX - rem || LEVER_FLOOR > SIZE_MAX - (rem + extraKeep)) return false;
  const size_t taken = rem + extraKeep + LEVER_FLOOR;
  size_t f = 0, t = 0;
  deviceMemInfo(&f, &t);
  const bool yes = f > taken;
  if (proc().mem)
    fprintf(stderr, "  memory rows mpfa.rows: %s (rem=%.3f GB, keep=%.3f GB, floor=%.3f GB, free=%.2f GB)\n",
            yes ? "whole" : "chunk", rem / 1e9, extraKeep / 1e9, LEVER_FLOOR / 1e9, f / 1e9);
  return ROOM_ANSWERED[asked] = yes;
}
LF_ONCE_P bool runGridInPairMpfa(const std::string& pre, const float* pair,
                              const float* lnScale, const float* lnOffset,
                              const half* Wqkvg, const float* gateBias,
                              mpfa12::Buffers b, size_t r0, int C, int Wd, bool tr,
                              const half* Wb = nullptr, half* biasOut = nullptr,
                              int biasStride = 0, bool biasSwap = false, float biasScale = 1.f,
                              const uint8_t* preX8 = nullptr, const uint16_t* preSfX8 = nullptr,
                              const uint32_t* preSfX4 = nullptr, const float* preInvAX4 = nullptr,
                              cudaError_t* launchErr = nullptr)
#if LF_BODY_P
{
  if (launchErr) *launchErr = cudaSuccess;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || ccOf() != 120 || C != 512 || Wd != 512) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (!pair || !lnScale || !lnOffset || !Wqkvg) return false;
  if ((((uintptr_t)pair) & 15u) != 0 || (((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  if (!mpfa12::producerReady(STREAM)) return false;
#if LF_MXFP8_GRID_BIAS_SM12
  if (Wb && biasOut) {
    const PackedBias* pb = packedBiasWeights(pre + ".mx8gb12", Wb, C, b.heads, ovf);
    if (!pb) return false;
    b.biasWbT = pb->wbT; b.biasOut = biasOut; b.biasStride = biasStride;
    b.biasSwap = biasSwap; b.biasScale = biasScale;
  }
#endif
  const int N = 4 * Wd;
  const size_t prsPad = b.rows * (size_t)b.nPad;
  const int rChunk = mpfaRChunkFor(b.n, b.nPad, C, Wd);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C, false);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad, false);
  if (!x8 || !sfX || (((uintptr_t)x8) & 15u) != 0) return false;
  int nv4Mask = 0xF;
  const PackedGiNv4* pn = nullptr;
  uint8_t* x4 = nullptr; uint32_t* sfX4 = nullptr; float* invAX4 = nullptr;
  if (b.heads == 8 && b.useFp4 && b.useRht && N == 2048) {
    pn = packedWeightsGiNv4(pre + ".mx8gi12.nv4", Wqkvg, ovf);
    if (pn) {
      x4 = scratch<uint8_t>("grid.nv4x", (size_t)allocPad * 256u, false);
      sfX4 = scratch<uint32_t>("grid.nv4sfx", 8u * (size_t)allocPad, false);
      invAX4 = scratch<float>("grid.nv4invax", (size_t)allocPad, false);
      if (!x4 || !sfX4 || !invAX4 || (((uintptr_t)x4) & 15u) != 0) { pn = nullptr; nv4Mask = 0; }
    } else {
      nv4Mask = 0;
    }
  } else {
    nv4Mask = 0;
  }
  // Skip packing the ~104 MB MXFP8 weight cache when NVFP4 covers all 4 projections.
  const Packed* p = (nv4Mask == 0xF && pn) ? nullptr : packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  if ((nv4Mask != 0xF || !pn) && !p) return false;
  const bool ok = mpfa12::launchGridInPairMpfa(tr, pair, lnScale, lnOffset, p ? &p->tmW : nullptr, p ? p->sfW : nullptr, gateBias,
                                               b, x8, sfX, r0, rChunk, ovf, STREAM, preX8, preSfX8,
                                               pn ? &pn->tmW4 : nullptr, pn ? pn->sfW4 : nullptr,
                                               pn ? pn->dScale : nullptr, x4, sfX4, invAX4,
                                               nv4Mask, preSfX4, preInvAX4, launchErr);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}
#else
;
#endif
#endif

}  // namespace mx8g12
#endif
