// triattn_ada_host.cuh - R02-compliant host dispatch and capture-safe overflow-bounded
// E4M3 weight packing for Ada Lovelace (sm_89) wide-pair attention (--approx ONLY).
//
// License: Beer-Ware Rev. 42 (adapted from sokrypton/colabfold-cuda; Sergey Ovchinnikov et al.).
// On with --define=LF_TRIATTN_ADA=1
#pragma once
#include "triattn_ada.h"
#if LF_TRIATTN_ADA || LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16
#if LF_TRIATTN_ADA
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#endif

namespace ada {

#if LF_TRIATTN_ADA
struct PackedQkvE4 {
  uint8_t* w8 = nullptr;
  float inv[3] = {1.f, 1.f, 1.f};
  bool ok = false;
};

template <int C>
inline bool computeSafeQkvScales(const half* WqkvgDev, const float* lnScaleDev, const float* lnOffsetDev,
                                 float invOut[3]) {
  constexpr size_t NW = (size_t)C * (size_t)(4 * C);
  std::vector<uint16_t> wh(NW);
  std::vector<float> gs(C), bo(C);
  {
    CaptureRelaxed scope;
    CK(cudaMemcpy(wh.data(), WqkvgDev, NW * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gs.data(), lnScaleDev, (size_t)C * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bo.data(), lnOffsetDev, (size_t)C * sizeof(float), cudaMemcpyDeviceToHost));
  }
  double xL2 = 0.0;
  for (int k = 0; k < C; ++k) {
    const double s = std::fabs((double)gs[k]);
    const double b = std::fabs((double)bo[k]);
    xL2 += (std::sqrt((double)C) * s + b) * (std::sqrt((double)C) * s + b);
  }
  const double xMax = std::min(448.0, std::sqrt(xL2) + 1e-6);
  const double safeCeiling = 16384.0;
  for (int q = 0; q < 3; ++q) {
    double maxAbs = 0.0, maxColL2 = 0.0;
    for (int col = 0; col < C; ++col) {
      double colL2 = 0.0;
      for (int k = 0; k < C; ++k) {
        const half h = *reinterpret_cast<const half*>(&wh[(size_t)k * (4 * C) + (size_t)q * C + col]);
        const float fw = __half2float(h);
        if (!std::isfinite(fw)) return false;
        const double af = std::fabs((double)fw);
        if (af > maxAbs) maxAbs = af;
        colL2 += (double)fw * (double)fw;
      }
      if (colL2 > maxColL2) maxColL2 = colL2;
    }
    const double sQuant = (maxAbs > 0.0) ? (maxAbs / 448.0) : 1.0;
    const double prodBound = xMax * std::sqrt(maxColL2);
    const double sSafe = (prodBound > safeCeiling) ? (prodBound / safeCeiling) : 0.0;
    const double sc = std::max(sQuant, sSafe);
    invOut[q] = (sc > 0.0) ? (float)sc : 1.f;
  }
  return true;
}

template <class Fn>
inline void runPackSafe(Fn fn) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    fn(STREAM);
  } else {
    ::CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    fn(side);
    CK(cudaStreamSynchronize(side));
  }
}

template <int C>
inline const PackedQkvE4* getPackedQkvE4(const std::string& key, const half* Wqkvg,
                                         const float* lnScale, const float* lnOffset) {
  static LF_TLS std::map<std::string, PackedQkvE4> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w8) CK(cudaFreeAsync(kv.second.w8, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end()) return it->second.ok ? &it->second : nullptr;
  PackedQkvE4 entry;
  if (!computeSafeQkvScales<C>(Wqkvg, lnScale, lnOffset, entry.inv)) {
    cache[key] = entry;
    return nullptr;
  }
  CK(keptMalloc(&entry.w8, (size_t)3 * C * C));
  runPackSafe([&](cudaStream_t st) {
    launchPackQkvE4(C, Wqkvg, entry.w8, entry.inv[0], entry.inv[1], entry.inv[2], st);
  });
  entry.ok = true;
  cache[key] = entry;
  return &cache[key];
}
#endif

inline int pickFlash8hRR(int n, int heads, size_t rows) {
  const int kTiles = (n + 63) / 64;
  if (kTiles <= 4) return 4;
  const size_t blks4 = (size_t)((n + 63) / 64) * ((rows + 3) / 4) * (size_t)heads;
  const size_t sms = (size_t)gemm16Sms();
  if (blks4 >= 2 * sms && (kTiles >= 13 || rows >= 256)) return 4;
  return 3;
}

#if LF_TRIATTN_ADA
inline bool WIDE8_MODEL = false;      // (af3.cu, at model load: Protenix-2 only; 6-seed FoldBench passed on L4)
inline bool tryGridInWide8H16(bool pair16, int C, int Wd, int D, int heads, int n, size_t pairs,
                              bool rawBias, bool maskAllOnes, bool hasOutBias,
                              bool residualUntransposed, bool splitting, bool gridJoin) {
  if (!WIDE8_MODEL || ccOf() != 89 || !pair16) return false;
  if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1208) return false;      // (empty kernels below CUDA 12.8: triattn_ada_tu.cu)
  if (!lfmath::allowApprox() || !fp8Attn() || !haccAllowed()) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (rawBias || !maskAllOnes || hasOutBias || residualUntransposed || splitting || gridJoin) return false;
  if ((C != 256 && C != 384) || Wd != C || D != 32 || heads * 32 != C) return false;
  if (n < 128 || pairs > (size_t)UINT32_MAX) return false;      // (an L40S at 65 tokens: 8 to 13% slower)
  if (shortPair(pairs, C)) return false;
  const size_t nk = ((size_t)n + 63) / 64 * 64;
  const size_t need = pairs * (2 * (size_t)C * 2 + (size_t)C) + (size_t)n * (size_t)C * nk + pairs * (size_t)C * 2;
  if (need > cardBytes() / 3) return false;
  return fitsSmem(C == 256 ? 49152 : 98304);
}
#endif

#if LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16
inline bool FP16IN_MODEL = false;      // (af3.cu, at the model's load: OpenDDE, scored on #648 flash8hAdaV2)
#if LF_TRIATTN_ADA_F32
inline bool F32_READY = false;         // Protenix-2 with all four attention kernels configured at model load
#endif
// Strictly gated on 142-SM Ada (L40/L40S) before any buffer allocation (negative control: 128-SM sm_89 takes baseline).
inline bool tryGridInWide16Ada(bool pair16, int C, int Wd, int D, int heads, int n, size_t pairs,
                               bool rawBias, bool maskAllOnes, bool hasOutBias,
                               bool residualUntransposed, bool splitting, bool gridJoin,
                               int sms = gemm16Sms()) {
#if LF_TRIATTN_ADA_F32
  const bool modelOk = FP16IN_MODEL || (F32_READY && C == 256);
#else
  const bool modelOk = FP16IN_MODEL;
#endif
  if (!modelOk || ccOf() != 89 || sms != 142 || !pair16) return false;
  if (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1208) return false;      // (the attention's kernel is empty there: triattn_ada_tu.cu)
  if (!lfmath::allowApprox() || !fp8Attn() || !haccAllowed()) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (rawBias || !maskAllOnes || hasOutBias || residualUntransposed || splitting || gridJoin) return false;
  if ((C != 256 && C != 384) || Wd != C || D != 32 || heads * 32 != C) return false;
  if (n < 128 || pairs > (size_t)UINT32_MAX) return false;
  if (shortPair(pairs, C)) return false;
  const size_t nk = ((size_t)n + 63) / 64 * 64;
  const size_t need = pairs * (2 * (size_t)C * 2 + (size_t)C) + (size_t)n * (size_t)C * nk + pairs * (size_t)C * 2;
  if (need > cardBytes() / 3) return false;
  size_t needSmem = (C == 256) ? 49152 : 98304;
#if LF_TRIATTN_ADA_F32
  if (F32_READY && n >= ada_f32::BQ_LONG_MIN_N && needSmem < ada_f32::SMEM_LONG) needSmem = ada_f32::SMEM_LONG;
#endif
  return fitsSmem(needSmem);
}
#endif

}  // namespace ada
#endif
