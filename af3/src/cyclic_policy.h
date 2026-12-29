#pragma once
#include <algorithm>
#include <cstddef>
#include <unordered_map>
#include <vector>

namespace af3 {

// Boltz-2 cyclic polymer period (jwohlwend/boltz featurizerv2.py:1030-1062):
// for each non-ligand chain with > 2 distinct residues, any intra-chain bond between its first
// (min residueIndex) and last (max residueIndex) residue marks the chain cyclic.
// Wrap in the same coordinates as dRes, including gaps in model numbering.
// Combined elementwise with any explicit per-token cyclic period via max(explicit, inferred).
// A cropped batch carries the full-chain period (absent for all-linear input).
// Its first and last visible residues need not be the chain ends.
inline std::vector<float> resolveBoltz2CyclicPeriod(int tokens, const int* asymId, const int* residueIndex,
                                                    const int* isLigand, const float* bondMatrix,
                                                    const int* explicitCyclicPeriod, bool affinityCrop = false) {
  std::vector<float> period(tokens > 0 ? (size_t)tokens : 0, 0.f);
  if (tokens <= 0) return period;
  if (explicitCyclicPeriod) {
    for (int t = 0; t < tokens; ++t) {
      if (explicitCyclicPeriod[t] > 0) period[(size_t)t] = (float)explicitCyclicPeriod[t];
    }
  }
  if (affinityCrop || !bondMatrix || !asymId || !residueIndex) return period;

  struct ChainInfo {
    bool hasLigand = false;
    std::vector<int> tokens;
    std::vector<int> residues;
  };
  std::unordered_map<int, ChainInfo> chains;
  for (int t = 0; t < tokens; ++t) {
    ChainInfo& c = chains[asymId[t]];
    if (isLigand && isLigand[t] != 0) {
      c.hasLigand = true;
      continue;
    }
    c.tokens.push_back(t);
    c.residues.push_back(residueIndex[t]);
  }

  for (auto& kv : chains) {
    ChainInfo& c = kv.second;
    if (c.hasLigand || c.residues.empty()) continue;
    std::sort(c.residues.begin(), c.residues.end());
    c.residues.erase(std::unique(c.residues.begin(), c.residues.end()), c.residues.end());
    if (c.residues.size() <= 2) continue;
    const int minRes = c.residues.front();
    const int maxRes = c.residues.back();

    std::vector<int> firstTokens, lastTokens;
    for (int t : c.tokens) {
      if (residueIndex[t] == minRes) firstTokens.push_back(t);
      else if (residueIndex[t] == maxRes) lastTokens.push_back(t);
    }
    bool cyclic = false;
    for (int a : firstTokens) {
      for (int b : lastTokens) {
        if (bondMatrix[(size_t)a * (size_t)tokens + (size_t)b] > 0.f ||
            bondMatrix[(size_t)b * (size_t)tokens + (size_t)a] > 0.f) {
          cyclic = true;
          break;
        }
      }
      if (cyclic) break;
    }
    if (!cyclic) continue;
    const float p = (float)((long long)maxRes - minRes + 1);
    for (int t : c.tokens) {
      if (p > period[(size_t)t]) period[(size_t)t] = p;
    }
  }
  return period;
}

inline bool hasPositiveCyclicPeriod(const std::vector<float>& period) {
  for (float p : period) {
    if (p > 0.f) return true;
  }
  return false;
}

}  // namespace af3

#ifdef __CUDACC__
__device__ __forceinline__ int wrapBoltz2Cyclic(int dRes, float p) {
  if (!(p > 0.f)) return dRes;
  float q = __fdiv_rn((float)dRes, p);
  return (int)((float)dRes - p * rintf(q));
}
#endif
