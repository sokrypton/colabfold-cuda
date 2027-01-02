// Standalone CPU regression for non-finite and extreme finite coordinate handling in af3/src/scoresfast.cuh.
// g++ -std=c++17 -O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -pthread af3/scoresfast_nonfinite_test.cpp -o /tmp/scoresfast_nonfinite_test && /tmp/scoresfast_nonfinite_test
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

// Minimal definitions matching cpp/structure.h and cpp/af3/src/scores.cuh so this test runs standalone on CPU.
struct ScoreAtom {
  size_t slot = 0;
  std::string chain, res, name, element, comp;
  int seq = 0;
  char icode = ' ';
  bool het = false;
  int molecule = 1;
};
struct Residue {
  std::vector<size_t> atoms;
  char aa = 'A';
  std::string key;
};
struct ScoreChain {
  std::string id;
  std::vector<Residue> residues;
  bool protein = true;
  bool polymer = true;
};
struct FoldAtoms {
  std::vector<ScoreAtom> atoms;
  std::vector<ScoreChain> chains;
};
struct StructureScores {
  bool clash;
  double disordered;
};
inline bool protenixScores() { return false; }
inline bool rf3Scores() { return false; }
inline bool chaiScores() { return false; }
inline bool hf3Scores() { return false; }
inline bool hasClashChainPairs(const std::vector<ScoreAtom>&, const std::vector<ScoreChain>&, const float*,
                               bool = false, int = 1) {
  return false;
}
inline std::vector<double> windowedRasa(const std::vector<int>& acc, const ScoreChain&) {
  std::vector<double> out(acc.size(), 0.0);
  for (size_t i = 0; i < acc.size(); ++i) out[i] = std::min(1.0, (double)acc[i] / 106.0);
  return out;
}

#include "src/scoresfast.cuh"

// Direct all-pairs reference implementations for finite structures (matching cpp/af3/src/scores.cuh).
static bool refHasClash(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (const auto& r : chains[c].residues)
      for (size_t i : r.atoms) {
        const ScoreAtom& a = atoms[i];
        pts.push_back({scoresfast::pdbRoundFast(x[a.slot * 3]), scoresfast::pdbRoundFast(x[a.slot * 3 + 1]),
                       scoresfast::pdbRoundFast(x[a.slot * 3 + 2]), (int)c, a.seq});
      }
  }
  const double R2 = (double)1.1f * 1.1f;
  std::vector<char> clash(pts.size(), 0);
  for (size_t i = 0; i < pts.size(); ++i) {
    for (size_t j = 0; j < pts.size(); ++j) {
      const double ex = (double)pts[i].x - pts[j].x;
      const double ey = (double)pts[i].y - pts[j].y;
      const double ez = (double)pts[i].z - pts[j].z;
      if (!(ex * ex + ey * ey + ez * ez <= R2)) continue;
      if (std::abs((int64_t)pts[i].seq - (int64_t)pts[j].seq) > 1 || pts[i].chain != pts[j].chain) {
        clash[i] = 1;
        break;
      }
    }
  }
  std::map<int, std::pair<size_t, size_t>> perChain;
  for (size_t i = 0; i < pts.size(); ++i) {
    auto& v = perChain[pts[i].chain];
    v.first++;
    v.second += clash[i];
  }
  for (const auto& kv : perChain)
    if (kv.second.second > 100 || (double)kv.second.second / kv.second.first > 0.5) return true;
  return false;
}

static std::vector<int> refDsspAccessibility(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain,
                                             const float* x) {
  static const scoresfast::DotsTable D;
  const float kWater = 1.4f;
  struct A { float x, y, z, r; int res; };
  std::vector<A> pts;
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      const float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
      pts.push_back({scoresfast::pdbRoundFast(x[a.slot * 3]), scoresfast::pdbRoundFast(x[a.slot * 3 + 1]),
                     scoresfast::pdbRoundFast(x[a.slot * 3 + 2]), r, (int)ri});
    }
  std::vector<float> acc(chain.residues.size(), 0.f);
  for (size_t i = 0; i < pts.size(); ++i) {
    const A& a = pts[i];
    std::vector<scoresfast::DsspCand> cands;
    for (size_t j = 0; j < pts.size(); ++j) {
      const A& b = pts[j];
      const float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z;
      const float d2 = ex * ex + ey * ey + ez * ez;
      float test = (a.r + kWater) + (b.r + kWater);
      test *= test;
      if (d2 < test && d2 > 0.0001f)
        cands.push_back({ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2});
    }
    const float radius = a.r + kWater;
    int freeCnt = 0;
    for (int k = 0; k < 401; ++k) {
      const float px = D.x[k] * radius, py = D.y[k] * radius, pz = D.z[k] * radius;
      int ok = 1;
      for (const auto& c : cands) {
        const float ex = px - c.x, ey = py - c.y, ez = pz - c.z;
        if (!(c.r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
      }
      freeCnt += ok;
    }
    acc[a.res] += D.wSum[freeCnt] * radius * radius;
  }
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

static void addResidue(std::vector<ScoreAtom>& atoms, ScoreChain& chain, int seq, const std::vector<std::string>& names) {
  Residue res;
  res.aa = 'A';
  res.key = std::to_string(seq) + " ALA";
  for (const auto& nm : names) {
    ScoreAtom a;
    a.slot = atoms.size();
    a.chain = chain.id;
    a.res = "ALA";
    a.comp = "ALA";
    a.name = nm;
    a.element = nm.substr(0, 1);
    a.seq = seq;
    res.atoms.push_back(atoms.size());
    atoms.push_back(a);
  }
  chain.residues.push_back(res);
}

int main() {
  int failures = 0;
  const float nanv = std::numeric_limits<float>::quiet_NaN();
  const float infv = std::numeric_limits<float>::infinity();

  // 1. Non-finite (NaN / +Inf / -Inf) atoms across chains must NOT trigger UBSan or false-positive clashes.
  {
    std::vector<ScoreAtom> atoms;
    ScoreChain cA{"A", {}, true, true};
    ScoreChain cB{"B", {}, true, true};
    addResidue(atoms, cA, 1, {"CA"});
    addResidue(atoms, cB, 1, {"CA"});
    std::vector<ScoreChain> chains = {cA, cB};

    const std::vector<float> xNan = {nanv, nanv, nanv,  nanv, nanv, nanv};
    if (scoresfast::hasClashFast(atoms, chains, xNan.data())) {
      std::fprintf(stderr, "FAIL hasClashFast_nan: reported false-positive clash on NaN atoms\n");
      ++failures;
    }

    const std::vector<float> xInf = {infv, 0.f, 0.f,  -infv, 0.f, 0.f};
    if (scoresfast::hasClashFast(atoms, chains, xInf.data())) {
      std::fprintf(stderr, "FAIL hasClashFast_inf: reported false-positive clash on +/-Inf atoms\n");
      ++failures;
    }

    const std::vector<float> xSameInf = {infv, infv, infv,  infv, infv, infv};
    if (scoresfast::hasClashFast(atoms, chains, xSameInf.data())) {
      std::fprintf(stderr, "FAIL hasClashFast_same_inf: reported false-positive clash on +Inf/+Inf atoms\n");
      ++failures;
    }
  }

  // 2. Extreme finite coordinates (|v| >= LONG_MAX * R) must NOT trigger float-cast-overflow or cx +/- 1 UB,
  //    while still detecting real clashes at extreme finite coordinates and rejecting far-apart pairs.
  {
    std::vector<ScoreAtom> atoms;
    ScoreChain cA{"A", {}, true, true};
    ScoreChain cB{"B", {}, true, true};
    addResidue(atoms, cA, 1, {"CA"});
    addResidue(atoms, cB, 1, {"CA"});
    std::vector<ScoreChain> chains = {cA, cB};

    const std::vector<float> xFar = {1e20f, 0.f, 0.f,  -1e20f, 0.f, 0.f};
    if (scoresfast::hasClashFast(atoms, chains, xFar.data())) {
      std::fprintf(stderr, "FAIL hasClashFast_extreme_far: reported false clash\n");
      ++failures;
    }

    const std::vector<float> xCoinc = {1e20f, 1e20f, 1e20f,  1e20f, 1e20f, 1e20f};
    if (!scoresfast::hasClashFast(atoms, chains, xCoinc.data())) {
      std::fprintf(stderr, "FAIL hasClashFast_extreme_coincident: missed true clash at 1e20\n");
      ++failures;
    }
  }

  // 3. dsspAccessibilityFast with NaN, +/-Inf, and extreme finite coordinates must not trigger UB;
  //    finite residues in the same chain must match the exact reference accessibility.
  {
    std::vector<ScoreAtom> atoms;
    ScoreChain chain{"A", {}, true, true};
    addResidue(atoms, chain, 1, {"N", "CA", "C", "O"});
    addResidue(atoms, chain, 2, {"CA"});
    addResidue(atoms, chain, 3, {"CA"});
    addResidue(atoms, chain, 4, {"CA"});

    // Residue 1 finite helix-like geometry, residue 2 NaN, residue 3 +Inf, residue 4 extreme finite 1e20.
    const std::vector<float> x = {
        0.0f, 0.0f, 0.0f,
        1.458f, 0.0f, 0.0f,
        2.009f, 1.420f, 0.0f,
        1.251f, 2.390f, 0.0f,
        nanv, 0.0f, 0.0f,
        infv, -infv, 0.0f,
        1e20f, -1e20f, 1e20f,
    };
    const auto acc = scoresfast::dsspAccessibilityFast(atoms, chain, x.data(), 2);
    // Compute reference for just residue 1 and isolated CA (residue 4).
    ScoreChain cRes1{"A", {chain.residues[0]}, true, true};
    const auto refRes1 = refDsspAccessibility(atoms, cRes1, x.data());
    ScoreChain cRes4{"A", {chain.residues[3]}, true, true};
    const std::vector<float> xIso = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                                     0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const auto refIso = refDsspAccessibility(atoms, cRes4, xIso.data());
    if (acc.size() != 4 || acc[0] != refRes1[0] || acc[1] != 0 || acc[2] != 0 || acc[3] != refIso[0]) {
      std::fprintf(stderr, "FAIL dssp_nonfinite: got {%d,%d,%d,%d}, want {%d,0,0,%d}\n",
                   acc.size() > 0 ? acc[0] : -1, acc.size() > 1 ? acc[1] : -1,
                   acc.size() > 2 ? acc[2] : -1, acc.size() > 3 ? acc[3] : -1,
                   refRes1[0], refIso[0]);
      ++failures;
    }
  }

  // 4. Exact finite parity against all-pairs reference for hasClashFast and dsspAccessibilityFast.
  {
    std::vector<ScoreAtom> atoms;
    ScoreChain cA{"A", {}, true, true};
    ScoreChain cB{"B", {}, true, true};
    for (int r = 1; r <= 6; ++r) addResidue(atoms, cA, r, {"N", "CA", "C", "O", "CB"});
    for (int r = 1; r <= 6; ++r) addResidue(atoms, cB, r, {"N", "CA", "C", "O", "CB"});
    std::vector<ScoreChain> chains = {cA, cB};

    std::vector<float> x(atoms.size() * 3, 0.f);
    for (size_t i = 0; i < atoms.size(); ++i) {
      const int chainIdx = i < 30 ? 0 : 1;
      const int local = (int)(i % 30);
      const int res = local / 5;
      const int at = local % 5;
      x[i * 3 + 0] = res * 3.8f + at * 1.15f;
      x[i * 3 + 1] = chainIdx * 10.0f + (at % 2) * 1.2f;
      x[i * 3 + 2] = (res % 3) * 0.9f + (at == 4 ? 1.5f : 0.0f);
    }

    const bool gotClash = scoresfast::hasClashFast(atoms, chains, x.data());
    const bool wantClash = refHasClash(atoms, chains, x.data());
    if (gotClash != wantClash || gotClash) {
      std::fprintf(stderr, "FAIL parity_no_clash: got=%d want=%d\n", (int)gotClash, (int)wantClash);
      ++failures;
    }

    const auto gotDssp1 = scoresfast::dsspAccessibilityFast(atoms, cA, x.data(), 1);
    const auto gotDssp4 = scoresfast::dsspAccessibilityFast(atoms, cA, x.data(), 4);
    const auto wantDssp = refDsspAccessibility(atoms, cA, x.data());
    if (gotDssp1 != wantDssp || gotDssp4 != wantDssp) {
      std::fprintf(stderr, "FAIL parity_dssp: mismatch vs all-pairs reference\n");
      ++failures;
    }

    // Move chain B right onto chain A so >50% atoms clash.
    for (size_t i = 30; i < 60; ++i) x[i * 3 + 1] -= 9.5f;
    const bool gotClash2 = scoresfast::hasClashFast(atoms, chains, x.data());
    const bool wantClash2 = refHasClash(atoms, chains, x.data());
    if (gotClash2 != wantClash2 || !gotClash2) {
      std::fprintf(stderr, "FAIL parity_with_clash: got=%d want=%d\n", (int)gotClash2, (int)wantClash2);
      ++failures;
    }
  }

  if (failures) return 1;
  std::puts("PASS scoresfast_nonfinite_test");
  return 0;
}
