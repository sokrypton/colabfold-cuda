#pragma once
#include "common.cuh"
#include "cyclic_policy.h"

// Persistent per-thread device cache for Boltz-2 cyclic period; survives unprefixed releaseScratch()
// between trunk, diffusion, and confidence, and is reset at every job boundary.
inline LF_TLS float* BOLTZ2_CYCLIC_DEV = nullptr;
inline LF_TLS size_t BOLTZ2_CYCLIC_CAP = 0;
inline LF_TLS bool BOLTZ2_CYCLIC_READY = false;
inline LF_TLS bool BOLTZ2_CYCLIC_ACTIVE = false;

inline void resetBoltz2CyclicPeriod() {
  BOLTZ2_CYCLIC_READY = false;
  BOLTZ2_CYCLIC_ACTIVE = false;
}

inline void freeBoltz2CyclicPeriod() {
  if (BOLTZ2_CYCLIC_DEV) {
    CK(lfFree(BOLTZ2_CYCLIC_DEV));
    BOLTZ2_CYCLIC_DEV = nullptr;
  }
  BOLTZ2_CYCLIC_CAP = 0;
  BOLTZ2_CYCLIC_READY = false;
  BOLTZ2_CYCLIC_ACTIVE = false;
}

inline const float* boltz2CyclicPeriod() {
  if (!M.flag("trunk.dialect.targetFeatAtomOnly")) return nullptr;
  if (BOLTZ2_CYCLIC_READY) return BOLTZ2_CYCLIC_ACTIVE ? BOLTZ2_CYCLIC_DEV : nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { freeBoltz2CyclicPeriod(); });
    hooked = true;
  }
  BOLTZ2_CYCLIC_ACTIVE = false;
  const int tokens = (int)M.meta("batch.tokens", 0);
  if (tokens <= 0) { BOLTZ2_CYCLIC_READY = true; return nullptr; }
  const size_t n = (size_t)tokens;
  const int* asym = M.has("batch.features.asymId") && M.len("batch.features.asymId") >= n ? M.i("batch.features.asymId") : nullptr;
  const int* res = M.has("batch.features.residueIndex") && M.len("batch.features.residueIndex") >= n ? M.i("batch.features.residueIndex") : nullptr;
  const int* lig = M.has("batch.isLigand") && M.len("batch.isLigand") >= n ? M.i("batch.isLigand") : nullptr;
  const float* bonds = M.has("batch.bondMatrix") && M.len("batch.bondMatrix") == n * n ? M.f("batch.bondMatrix") : nullptr;
  const int* explicitCyc = M.has("batch.features.cyclicPeriod") && M.len("batch.features.cyclicPeriod") >= n ? M.i("batch.features.cyclicPeriod") : nullptr;
  std::vector<float> period = af3::resolveBoltz2CyclicPeriod(tokens, asym, res, lig, bonds, explicitCyc,
                                                              M.has("batch.affinityBinder"));
  if (!af3::hasPositiveCyclicPeriod(period)) { BOLTZ2_CYCLIC_READY = true; return nullptr; }
  if (n > BOLTZ2_CYCLIC_CAP) {
    if (BOLTZ2_CYCLIC_DEV) CK(lfFree(BOLTZ2_CYCLIC_DEV));
    BOLTZ2_CYCLIC_DEV = nullptr;
    BOLTZ2_CYCLIC_CAP = 0;
    BOLTZ2_CYCLIC_DEV = dalloc(n);
    BOLTZ2_CYCLIC_CAP = n;
  }
  CK(cudaMemcpyAsync(BOLTZ2_CYCLIC_DEV, period.data(), n * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  BOLTZ2_CYCLIC_READY = true;
  BOLTZ2_CYCLIC_ACTIVE = true;
  return BOLTZ2_CYCLIC_DEV;
}
