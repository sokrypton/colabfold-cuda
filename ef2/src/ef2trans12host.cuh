// ef2trans12host.cuh - Host dispatcher & weight cache for Blackwell cf-ef2 single-pass C=256 SwiGLU pair transition.
// Included inside ef2/src/trunk.cuh when LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU).
#pragma once
#include "ef2trans12.h"
#if LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)

namespace ef2tr12 {

inline cudaStream_t packSideStream() {
  static LF_TLS cudaStream_t s = nullptr;
  if (!s) {
    CaptureRelaxed scope;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  }
  return s;
}

inline cudaEvent_t packSyncEvent() {
  static LF_TLS cudaEvent_t ev = nullptr;
  if (!ev) {
    CaptureRelaxed scope;
    CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  }
  return ev;
}

inline bool ensureReady() {
  static LF_TLS int st = -1;
  if (st < 0) {
    if (capturingNow()) return false;
    st = ready() ? 1 : 0;
  }
  return st == 1;
}

inline LF_TLS bool OVF_OFF = false;
inline LF_TLS bool OVF_HOLD = false;
inline LF_TLS bool OVF_USED = false;

inline unsigned*& ovfSlot() {
  static LF_TLS unsigned* d = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (d) { CK(lfFree(d)); d = nullptr; }
    });
    hooked = true;
  }
  return d;
}

inline unsigned* ovfDev() {
  unsigned*& d = ovfSlot();
  if (!d) {
    if (capturingNow()) return nullptr;
    if (keptMalloc(&d, sizeof(unsigned)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
  return d;
}

// Opt-in for Ada (sm_89: RTX 4090, L40S, L40, L4) FP16-accum E4M3 MMAs under --approx
// (FP8 is default-on on sm_89 unless --no-fp8/--f32 is passed; triIn8HalfK256 + transitionUpF8HalfK
// with ef2peak overflow detection and automatic FP32 rerun).
// Default-off pending sm_89 FoldBench validation; enable with --define=LF_EF2_H16_SM89=1.
#ifndef LF_EF2_H16_SM89
#define LF_EF2_H16_SM89 0
#endif

// OVF_HOLD excludes the fused transition on the full model. The older E4M3
// kernels can still report to the same rerun. OVF_OFF disables all three.
inline unsigned* halfSumsOvf() {
  const int cc = ccOf();
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  const bool ada = (LF_EF2_H16_SM89 != 0) && (cc == 89) && fp8Tensor();
#else
  const bool ada = false;
#endif
  if (OVF_OFF || (cc != 120 && !ada) || !lfmath::allowApprox()) return nullptr;
  unsigned* d = ovfDev();
  if (d) OVF_USED = true;
  return d;
}

inline void resetJobOvf() {
  OVF_OFF = false;
  OVF_HOLD = false;
  OVF_USED = false;
  if (unsigned* d = ovfSlot()) {
    if (!capturingNow()) CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
}

inline bool overflowed() {
  if (!OVF_USED || OVF_OFF || capturingNow()) return false;
  unsigned v = 0u;
  if (unsigned* d = ovfSlot()) {
    CK(cudaMemcpyAsync(&v, d, sizeof(v), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (v) CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
  OVF_USED = false;
  return v != 0u;
}

inline const PackedW* cachedWeights(const std::string& Tn, int I, unsigned* ovf) {
  struct CacheEntry { PackedW pw; bool ok = false; };
  static LF_TLS std::map<std::string, CacheEntry> cache;
  static LF_TLS uint32_t* dTmp3 = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.pw.w1) CK(lfFree(kv.second.pw.w1));
        if (kv.second.pw.w2) CK(lfFree(kv.second.pw.w2));
      }
      cache.clear();
      if (dTmp3) { CK(lfFree(dTmp3)); dTmp3 = nullptr; }
    });
    hooked = true;
  }
  auto it = cache.find(Tn);
  if (it != cache.end()) return (it->second.ok && it->second.pw.I == I) ? &it->second.pw : nullptr;
  if (capturingNow()) return nullptr;

  const half* dW1 = Fh(Tn + "transition1");
  const half* dW2 = Fh(Tn + "transition2");
  if (!dW1 || !dW2) return nullptr;

  if (!dTmp3 && keptMalloc(&dTmp3, 3 * sizeof(uint32_t)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  const size_t nch = (size_t)(I / 64);
  const size_t b1 = nch * 128 * C_WIDTH;
  const size_t b2 = (size_t)C_WIDTH * I;
  uint8_t *w1Dst = nullptr, *w2Dst = nullptr;
  if (keptMalloc(&w1Dst, b1) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  if (keptMalloc(&w2Dst, b2) != cudaSuccess) { cudaGetLastError(); CK(lfFree(w1Dst)); return nullptr; }

  // Ensure lazy Fh() conversions on STREAM finish before packSide reads dW1/dW2.
  cudaStream_t pStream = packSideStream();
  cudaEvent_t ev = packSyncEvent();
  CK(cudaEventRecord(ev, STREAM));
  CK(cudaStreamWaitEvent(pStream, ev, 0));

  PackedW pw{};
  bool ok = false;
  {
    CaptureRelaxed scope;
    ok = packWeights(dW1, dW2, I, w1Dst, w2Dst, pw, ovf, pStream, dTmp3);
  }
  if (!ok) {
    OVF_USED = true;  // preserve sticky overflow report if packWeights tripped *ovf
    CK(lfFree(w1Dst));
    CK(lfFree(w2Dst));
    cache[Tn] = CacheEntry{PackedW{}, false};
    return nullptr;
  }
  cache[Tn] = CacheEntry{pw, true};
  return &cache[Tn].pw;
}

inline bool run(float* pair, size_t P, int C, int I, const std::string& Tn) {
  if (OVF_OFF || OVF_HOLD || ccMajor() != 12 || !PAIR16 || !fp8Tensor()) return false;
  if (C != C_WIDTH || I < 64 || (I & 63) != 0 || P == 0 || !pair) return false;
  const float* lnS = F(Tn + "inputLayerNormScale");
  const float* lnO = F(Tn + "inputLayerNormOffset");
  if (!lnS || !lnO) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnS | (uintptr_t)lnO) & 15) != 0) return false;
  if (!fitsSmem(SMEM) || !ensureReady()) return false;
  unsigned* ovf = ovfDev();
  if (!ovf) return false;
  const PackedW* pw = cachedWeights(Tn, I, ovf);
  if (!pw) return false;
  OVF_USED = true;
  launch(*pw, reinterpret_cast<__nv_bfloat16*>(pair), lnS, lnO, P, ovf, STREAM);
  return true;
}

}  // namespace ef2tr12
#endif
