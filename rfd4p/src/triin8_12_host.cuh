// triin8_12_host.cuh - Host cache & dispatcher for LF_RFD4P_TRIIN8 (included inside rfd4p/src/triin.cuh).
#pragma once
#include "triin8_12.h"
#if LF_RFD4P_TRIIN8
#include <mutex>
#include <utility>

namespace rfd4p {

inline bool triIn8_12Enabled() {
  return !proc().noFp8 && !proc().f32 && fp8Tensor();
}

inline const triin8_12::PackedW* triIn8_12Weights(int dev, const std::string& pre, bool capturing) {
  static std::mutex cacheMu;
  static std::map<std::pair<int, std::string>, triin8_12::PackedW> cache;
  static cudaStream_t packSide[64]{};
  static bool hooked = false;
  std::lock_guard<std::mutex> lk(cacheMu);
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      std::lock_guard<std::mutex> flk(cacheMu);
      int prevDev = -1;
      const bool havePrev = (cudaGetDevice(&prevDev) == cudaSuccess);
      if (!havePrev) (void)cudaGetLastError();
      int curDev = prevDev;
      bool changed = false;
      auto setOwner = [&](int d) -> bool {
        if (d == curDev) return true;
        if (cudaSetDevice(d) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        curDev = d;
        return true;
      };
      for (auto& [k, v] : cache) {
        if (!setOwner(k.first)) continue;
        if (v.w8) CK(lfFree(v.w8));
        if (v.sfW) CK(lfFree(v.sfW));
#if LF_RFD4P_TRIIN8_NVF4_SM12
        if (v.wNvf4) CK(lfFree(v.wNvf4));
#endif
        changed = true;
      }
      cache.clear();
      for (int d = 0; d < 64; ++d) {
        if (!packSide[d]) continue;
        if (!setOwner(d)) continue;
        if (cudaStreamDestroy(packSide[d]) != cudaSuccess) (void)cudaGetLastError();
        packSide[d] = nullptr;
      }
      if (havePrev && curDev != prevDev) {
        if (cudaSetDevice(prevDev) != cudaSuccess) (void)cudaGetLastError();
      }
      if (changed) ++MEM_GEN;
    });
    hooked = true;
  }
  const auto key = std::make_pair(dev, pre);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  auto chk = [&](const std::string& name, size_t want) -> const float* {
    const std::string k = "w/" + pre + name;
    if (!hasW(k) || lenW(k) != want) return nullptr;
    return W(k);
  };
  constexpr size_t HC = (size_t)triin8_12::H_DIM * (size_t)triin8_12::C_DIM;
  constexpr size_t CC = (size_t)triin8_12::C_DIM * (size_t)triin8_12::C_DIM;
  const float* ap = chk(".linear_a_p.weight", HC);
  const float* ag = chk(".linear_a_g.weight", HC);
  const float* bp = chk(".linear_b_p.weight", HC);
  const float* bg = chk(".linear_b_g.weight", HC);
  const float* gl = chk(".linear_g.weight", CC);
  if (!ap || !ag || !bp || !bg || !gl) return nullptr;

  triin8_12::PackedW pw{};
  const size_t w8Bytes = (size_t)triin8_12::W_ROWS * (size_t)triin8_12::C_DIM;
  const size_t sfBytes = (size_t)triin8_12::NTOT_T * triin8_12::NK64 * triin8_12::BN * sizeof(uint16_t);
  auto allocPair = [&]() -> bool {
    if (keptMalloc(&pw.w8, w8Bytes) != cudaSuccess || !pw.w8) { (void)cudaGetLastError(); return false; }
    ++MEM_GEN;
    if (keptMalloc(&pw.sfW, sfBytes) != cudaSuccess || !pw.sfW) {
      (void)cudaGetLastError();
      CK(lfFree(pw.w8));
      ++MEM_GEN;
      return false;
    }
    ++MEM_GEN;
#if LF_RFD4P_TRIIN8_NVF4_SM12 && defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13)
    if (triin8_12::readyNvf4(capturing)) {
      if (keptMalloc(&pw.wNvf4, triin8_12::N_NVF4_W_BYTES) != cudaSuccess || !pw.wNvf4) {
        (void)cudaGetLastError();
        pw.wNvf4 = nullptr;
      } else {
        ++MEM_GEN;
      }
    }
#endif
    return true;
  };
  auto freePw = [&]() {
    CK(lfFree(pw.w8));
    CK(lfFree(pw.sfW));
#if LF_RFD4P_TRIIN8_NVF4_SM12
    if (pw.wNvf4) { CK(lfFree(pw.wNvf4)); pw.wNvf4 = nullptr; }
#endif
    ++MEM_GEN;
  };
  if (capturing) {
    CaptureRelaxed scope;
    if (!packSide[dev] && cudaStreamCreateWithFlags(&packSide[dev], cudaStreamNonBlocking) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    if (!allocPair()) return nullptr;
    if (!triin8_12::packWeights(ap, ag, bp, bg, gl, nullptr, nullptr, false, pw.w8, pw.sfW, pw, packSide[dev])) {
      freePw();
      return nullptr;
    }
    if (cudaStreamSynchronize(packSide[dev]) != cudaSuccess) {
      (void)cudaGetLastError();
      if (cudaStreamSynchronize(packSide[dev]) != cudaSuccess) (void)cudaGetLastError();
      freePw();
      return nullptr;
    }
  } else {
    if (!allocPair()) return nullptr;
    if (!triin8_12::packWeights(ap, ag, bp, bg, gl, nullptr, nullptr, false, pw.w8, pw.sfW, pw, STREAM)) {
      freePw();
      return nullptr;
    }
  }
  return &cache.emplace(key, pw).first->second;
}

inline bool triIn8_12Run(const half* X, const float* mask, const std::string& pre,
                         half* a, half* b, half* t2, size_t pp, size_t cs, int C, int H,
                         const float2* stats, unsigned gn, unsigned gnp) {
  if (!triIn8_12Enabled() || C != triin8_12::C_DIM || H != triin8_12::H_DIM) return false;
  if (pp < triin8_12::MIN_PAIRS || cs < pp || (cs & 7u) != 0u) return false;
  if ((((uintptr_t)X | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15u) != 0u) return false;
  if (stats && (((uintptr_t)stats) & 7u) != 0u) return false;
  int dev = -1;
  const cudaError_t devErr = cudaGetDevice(&dev);
  if (devErr != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev < 0 || dev >= 64) return false;
  const bool capturing = capturingNow();
  if (!triin8_12::ready(capturing)) return false;
  const bool raw = (stats != nullptr);
  const std::string wKey = "w/" + pre + ".layer_norm_in.weight";
  if (raw && (!hasW(wKey) || lenW(wKey) != (size_t)triin8_12::C_DIM)) return false;
  const float* lnW = raw ? W(wKey) : nullptr;
  const std::string bKey = "w/" + pre + ".layer_norm_in.bias";
  const bool hasB = raw && hasW(bKey);
  if (hasB && lenW(bKey) != (size_t)triin8_12::C_DIM) return false;
  const float* lnB = hasB ? W(bKey) : nullptr;
  const triin8_12::PackedW* pw = triIn8_12Weights(dev, pre, capturing);
  if (!pw) return false;
  return triin8_12::launch(X, mask, *pw, a, b, t2, pp, cs, stats, lnW, lnB, gn, gnp, STREAM);
}

#if LF_RFD4P_CONTR_FP8_SM12
inline bool triIn8_12RunF8(const half* X, const float* mask, const std::string& pre,
                           uint8_t* a8, uint8_t* b8, half* t2, size_t pp, size_t cs, int C, int H,
                           const float2* stats, unsigned gn, unsigned gnp,
                           float abScale, bool transposeAB) {
  if (!triIn8_12Enabled() || C != triin8_12::C_DIM || H != triin8_12::H_DIM) return false;
  if (pp < triin8_12::MIN_PAIRS || cs < pp || (cs & 15u) != 0u) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if ((((uintptr_t)X | (uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2) & 15u) != 0u) return false;
  if (stats && (((uintptr_t)stats) & 7u) != 0u) return false;
  int dev = -1;
  const cudaError_t devErr = cudaGetDevice(&dev);
  if (devErr != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev < 0 || dev >= 64) return false;
  const bool capturing = capturingNow();
  if (!triin8_12::ready(capturing)) return false;
  const bool raw = (stats != nullptr);
  const std::string wKey = "w/" + pre + ".layer_norm_in.weight";
  if (raw && (!hasW(wKey) || lenW(wKey) != (size_t)triin8_12::C_DIM)) return false;
  const float* lnW = raw ? W(wKey) : nullptr;
  const std::string bKey = "w/" + pre + ".layer_norm_in.bias";
  const bool hasB = raw && hasW(bKey);
  if (hasB && lenW(bKey) != (size_t)triin8_12::C_DIM) return false;
  const float* lnB = hasB ? W(bKey) : nullptr;
  const triin8_12::PackedW* pw = triIn8_12Weights(dev, pre, capturing);
  if (!pw) return false;
  return triin8_12::launchF8(X, mask, *pw, a8, b8, t2, pp, cs, stats, lnW, lnB, gn, gnp, abScale, transposeAB, STREAM);
}
#endif

#if LF_RFD4P_T2_U8_SM12
inline bool triIn8_12RunF8U8(const half* X, const float* mask, const std::string& pre,
                             uint8_t* a8, uint8_t* b8, uint8_t* t2u8, size_t pp, size_t cs, int C, int H,
                             const float2* stats, unsigned gn, unsigned gnp,
                             float abScale, bool transposeAB) {
  if (!triIn8_12Enabled() || C != triin8_12::C_DIM || H != triin8_12::H_DIM) return false;
  if (pp < triin8_12::MIN_PAIRS || cs < pp || (cs & 15u) != 0u) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if ((((uintptr_t)X | (uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2u8) & 15u) != 0u) return false;
  if (stats && (((uintptr_t)stats) & 7u) != 0u) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  const bool capturing = capturingNow();
  if (!triin8_12::ready(capturing)) return false;
  const bool raw = (stats != nullptr);
  const std::string wKey = "w/" + pre + ".layer_norm_in.weight";
  if (raw && (!hasW(wKey) || lenW(wKey) != (size_t)triin8_12::C_DIM)) return false;
  const float* lnW = raw ? W(wKey) : nullptr;
  const std::string bKey = "w/" + pre + ".layer_norm_in.bias";
  const bool hasB = raw && hasW(bKey);
  if (hasB && lenW(bKey) != (size_t)triin8_12::C_DIM) return false;
  const float* lnB = hasB ? W(bKey) : nullptr;
  const triin8_12::PackedW* pw = triIn8_12Weights(dev, pre, capturing);
  if (!pw) return false;
  return triin8_12::launchF8U8(X, mask, *pw, a8, b8, t2u8, pp, cs, stats, lnW, lnB, gn, gnp, abScale, transposeAB, STREAM);
}
inline bool triIn8_12RunH16U8(const half* X, const float* mask, const std::string& pre,
                              half* a, half* b, uint8_t* t2u8, size_t pp, size_t cs, int C, int H,
                              const float2* stats, unsigned gn, unsigned gnp) {
  if (!triIn8_12Enabled() || C != triin8_12::C_DIM || H != triin8_12::H_DIM) return false;
  if (pp < triin8_12::MIN_PAIRS || cs < pp || (cs & 7u) != 0u) return false;
  if ((((uintptr_t)X | (uintptr_t)a | (uintptr_t)b | (uintptr_t)t2u8) & 15u) != 0u) return false;
  if (stats && (((uintptr_t)stats) & 7u) != 0u) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  const bool capturing = capturingNow();
  if (!triin8_12::ready(capturing)) return false;
  const bool raw = (stats != nullptr);
  const std::string wKey = "w/" + pre + ".layer_norm_in.weight";
  if (raw && (!hasW(wKey) || lenW(wKey) != (size_t)triin8_12::C_DIM)) return false;
  const float* lnW = raw ? W(wKey) : nullptr;
  const std::string bKey = "w/" + pre + ".layer_norm_in.bias";
  const bool hasB = raw && hasW(bKey);
  if (hasB && lenW(bKey) != (size_t)triin8_12::C_DIM) return false;
  const float* lnB = hasB ? W(bKey) : nullptr;
  const triin8_12::PackedW* pw = triIn8_12Weights(dev, pre, capturing);
  if (!pw) return false;
  return triin8_12::launchH16U8(X, mask, *pw, a, b, t2u8, pp, cs, stats, lnW, lnB, gn, gnp, STREAM);
}
#if LF_RFD4P_TRIIN8_NVF4_SM12
inline bool triIn8_12RunNvf4U8(const half* X, const float* mask, const std::string& pre,
                               uint8_t* a4, uint8_t* sfA, uint8_t* b4, uint8_t* sfB, uint8_t* t2u8,
                               size_t pp, size_t cs, int C, int H, const float2* stats,
                               unsigned gn, unsigned gnp, int nc, int kPad, float abScale, bool transposeAB) {
  if (!triIn8_12Enabled() || C != triin8_12::C_DIM || H != triin8_12::H_DIM) return false;
  if (pp < triin8_12::MIN_PAIRS || cs < pp || (cs & 15u) != 0u || (nc & 15) != 0 || (kPad & 63) != 0 || kPad < nc) return false;
  if (transposeAB && (gn == 0u || gnp < gn)) return false;
  if ((((uintptr_t)X | (uintptr_t)a4 | (uintptr_t)sfA | (uintptr_t)b4 | (uintptr_t)sfB | (uintptr_t)t2u8) & 15u) != 0u) return false;
  if (stats && (((uintptr_t)stats) & 7u) != 0u) return false;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  const bool capturing = capturingNow();
  if (!triin8_12::readyNvf4(capturing)) return false;
  const bool raw = (stats != nullptr);
  const std::string wKey = "w/" + pre + ".layer_norm_in.weight";
  if (raw && (!hasW(wKey) || lenW(wKey) != (size_t)triin8_12::C_DIM)) return false;
  const float* lnW = raw ? W(wKey) : nullptr;
  const std::string bKey = "w/" + pre + ".layer_norm_in.bias";
  const bool hasB = raw && hasW(bKey);
  if (hasB && lenW(bKey) != (size_t)triin8_12::C_DIM) return false;
  const float* lnB = hasB ? W(bKey) : nullptr;
  const triin8_12::PackedW* pw = triIn8_12Weights(dev, pre, capturing);
  if (!pw || !pw->wNvf4) return false;
  return triin8_12::launchNvf4U8(X, mask, *pw, a4, sfA, b4, sfB, t2u8, pp, cs, stats, lnW, lnB, gn, gnp, nc, kPad, abScale, transposeAB, STREAM);
}
#endif
#endif
}  // namespace rfd4p
#endif
