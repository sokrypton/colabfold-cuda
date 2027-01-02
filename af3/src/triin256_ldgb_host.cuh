// Host cache, capture-safe refusal scope, and dispatcher for triin256_ldgb_tu.cu.
// Included inside pairtrack.cuh after wideTriInWarps / TRIIN_TWO_TILES are visible.
#pragma once
#include "triin256_ldgb.h"

#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)

namespace triin256_ldgb {

struct Entry {
  uint4* d = nullptr;
  bool eager = false;
};

struct HostState {
  std::map<std::string, Entry> cache;
  std::vector<uint4*> chunks;
  size_t used = 0;
  size_t have = 0;
  bool hooked = false;
  bool captureMiss = false;
  int ready[2][2][2]{};
};

inline HostState& hostState() {
  static LF_TLS HostState st;
  if (!st.hooked) {
    FORGET_HOOKS.push_back([] {
      HostState& s = hostState();
      for (uint4* p : s.chunks) CK(cudaFreeAsync(p, STREAM));
      s.chunks.clear();
      s.cache.clear();
      s.used = s.have = 0;
      s.captureMiss = false;
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
          for (int c = 0; c < 2; ++c)
            s.ready[a][b][c] = 0;
    });
    st.hooked = true;
  }
  return st;
}

struct CaptureMissScope {
  CaptureMissScope() noexcept { hostState().captureMiss = false; }
  ~CaptureMissScope() noexcept { hostState().captureMiss = false; }
};

inline bool hadCaptureMiss() { return hostState().captureMiss; }

inline const half* findWhWarm(const std::string& k) {
  auto it = WH.find(k);
  return it != WH.end() ? it->second : nullptr;
}

inline bool archEligible() {
  const int cc = ccOf();
  return cc == 80 || cc == 86 || cc == 89 || cc == 120;
}

inline bool capSafeWh(const std::string& pre) {
  return !capturingNow() || (findWhWarm(pre + ".projection") &&
                             findWhWarm(pre + ".gate") &&
                             findWhWarm(pre + ".gatingLinear"));
}

inline bool allowVecOnCard() {
  return wideTriInWarps(256) == TRIIN_TWO_TILES;
}

inline bool ensureReadyFor(bool taE4m3, bool pairBf16, bool allowVec) {
  if (!archEligible()) return false;
  HostState& st = hostState();
  int& slot = st.ready[taE4m3 ? 1 : 0][pairBf16 ? 1 : 0][allowVec ? 1 : 0];
  if (slot == 0) {
    if (capturingNow()) return false;
    slot = probeReady(taE4m3, pairBf16, allowVec) ? 1 : -1;
  }
  return slot == 1;
}

inline void ensureReady() {
  if (capturingNow() || !archEligible()) return;
  const bool av = allowVecOnCard();
  for (int ta = 0; ta < 2; ++ta) {
    for (int bf = 0; bf < 2; ++bf) {
      (void)ensureReadyFor(ta != 0, bf != 0, av);
    }
  }
}

template <class TA>
inline bool run(const std::string& pre, const float* pair, const float* mask,
                const float* lnScale, const float* lnOffset,
                TA* a, TA* b, half* t2, int n, int np, size_t cs, RectMap rm, int C) {
  if (C != 256 || !archEligible()) return false;
#if LF_PAIR_FP16
  if (PAIR16) return false;
#endif
  constexpr bool taE4m3 = std::is_same_v<TA, __nv_fp8_e4m3>;
  const bool allowVec = allowVecOnCard();
  const bool cap = capturingNow();
  HostState& st = hostState();
  if (!cap) {
    if (!ensureReadyFor(taE4m3, PAIR16, allowVec)) return false;
  }
  auto it = st.cache.find(pre);
  if (cap) {
    if (it != st.cache.end() && it->second.d && it->second.eager &&
        st.ready[taE4m3 ? 1 : 0][PAIR16 ? 1 : 0][allowVec ? 1 : 0] == 1) {
      Rect256 r{rm.i0, rm.J, rm.j0, rm.size, rm.T, rm.ab0, rm.ab1};
      CK(launchTriIn256LdgB(taE4m3, PAIR16, allowVec, pair, mask, lnScale, lnOffset,
                            it->second.d, a, b, t2, n, np, cs, r, STREAM));
      return true;
    }
    const half* wp = findWhWarm(pre + ".projection");
    if (wp && findTriInTilesWarm(wp, 16)) return false;
    st.captureMiss = true;
    return true;
  }
  if (it == st.cache.end() || !it->second.d) {
    half* tmpWt = scratch<half>("ldgb.wt16", triInTileHalves(256));
    const size_t n8 = (size_t)5 * 256 * 256 / 8;
    tileTriIn3K<<<(unsigned)((n8 + 255) / 256), 256, 0, STREAM>>>(
        Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), 256, 16, tmpWt);
    constexpr size_t CHUNK_U4 = (size_t)1 << 20;  // 16 MiB (25 entries/chunk)
    if (st.used + WFRAG_UINT4 > st.have) {
      st.have = std::max<size_t>(WFRAG_UINT4, CHUNK_U4);
      st.chunks.push_back(poolAllocT<uint4>(st.have));
      st.used = 0;
    }
    uint4* out = st.chunks.back() + st.used;
    st.used += WFRAG_UINT4;
    launchPackTriIn256LdgB(tmpWt, out, STREAM);
    it = st.cache.emplace(pre, Entry{out, true}).first;
  }
  Rect256 r{rm.i0, rm.J, rm.j0, rm.size, rm.T, rm.ab0, rm.ab1};
  CK(launchTriIn256LdgB(taE4m3, PAIR16, allowVec, pair, mask, lnScale, lnOffset,
                        it->second.d, a, b, t2, n, np, cs, r, STREAM));
  return true;
}

}  // namespace triin256_ldgb

#endif  // LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
