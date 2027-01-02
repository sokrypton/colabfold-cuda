// af3/src/scoresfast.cuh against the linked-cell code it replaces (namespace ref: that code as it was): the same clash answer
// and the same accessibility of every residue, in every rounding mode, and with --bench their times.
// g++ -std=c++17 -O3 -ffp-contract=off -frounding-math -Wall -Wextra -Werror -pthread -I. -Iaf3/src af3/test_scoresfast_perf_parity.cpp -o /tmp/test_scoresfast && /tmp/test_scoresfast --bench
#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

// What scoresfast.cuh takes from cpp/structure.h and cpp/af3/src/scores.cuh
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

#include "scoresfast.cuh"

// The reference rounds a product before it is added, also where the test is built with -mfma.
#if defined(__GNUC__) && !defined(__clang__)
#define REF_FN __attribute__((optimize("O3", "fp-contract=off"), noinline))
#else
#define REF_FN __attribute__((noinline))
#endif

namespace ref {
using scoresfast::cellCoord;
using scoresfast::cellKey64;
using scoresfast::DotsTable;
using scoresfast::DsspAtom;
using scoresfast::DsspCand;
using scoresfast::hashKey64;
using scoresfast::pdbRoundFast;

REF_FN bool hasClashFast(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  pts.reserve(atoms.size());
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (auto& r : chains[c].residues) for (size_t i : r.atoms) {
      const ScoreAtom& a = atoms[i];
      pts.push_back({ pdbRoundFast(x[a.slot * 3]), pdbRoundFast(x[a.slot * 3 + 1]), pdbRoundFast(x[a.slot * 3 + 2]),
                      (int)c, a.seq });
    }
  }
  const int n = (int)pts.size();
  if (!n) return false;
  const float R = 1.1f;
  const double R2 = (double)R * R;
  auto finitePt = [](const P& p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); };
  auto cell = [&](float v) { return cellCoord(v, R); };
  int hSize = 1;
  while (hSize < n * 2) hSize <<= 1;
  const uint32_t hMask = (uint32_t)(hSize - 1);
  std::vector<uint64_t> cellKey(hSize, ~0ULL);
  std::vector<int> head(hSize, -1), next(n, -1);
  for (int i = 0; i < n; ++i) {
    if (!finitePt(pts[i])) continue;
    const uint64_t k = cellKey64(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z));
    uint32_t h = hashKey64(k) & hMask;
    while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
    if (cellKey[h] == ~0ULL) cellKey[h] = k;
    next[i] = head[h];
    head[h] = i;
  }
  std::vector<char> clash(n, 0);
  for (int i = 0; i < n; ++i) {
    const P& pi = pts[i];
    if (!finitePt(pi)) continue;
    const int64_t cx = cell(pi.x), cy = cell(pi.y), cz = cell(pi.z);
    for (int64_t dx = -1; dx <= 1 && !clash[i]; ++dx)
      for (int64_t dy = -1; dy <= 1 && !clash[i]; ++dy)
        for (int64_t dz = -1; dz <= 1 && !clash[i]; ++dz) {
          const uint64_t k = cellKey64(cx + dx, cy + dy, cz + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          for (int j = head[h]; j != -1; j = next[j]) {
            const P& pj = pts[j];
            const double ex = (double)pi.x - pj.x, ey = (double)pi.y - pj.y, ez = (double)pi.z - pj.z;
            double xx = ex * ex, yy = ey * ey, zz = ez * ez;
            AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
            const double d2 = (xx + yy) + zz;
            if (!(d2 <= R2)) continue;
            if (std::abs((int64_t)pi.seq - (int64_t)pj.seq) > 1 || pi.chain != pj.chain) { clash[i] = 1; break; }
          }
        }
  }
  std::map<int, std::pair<size_t, size_t>> perChain;
  for (int i = 0; i < n; ++i) { auto& v = perChain[pts[i].chain]; v.first++; v.second += clash[i]; }
  for (auto& [c, v] : perChain)
    if (v.second > 100 || (double)v.second / v.first > 0.5) return true;
  return false;
}

REF_FN void dsspRange(const DsspAtom* pts, const uint64_t* cellKey, const int* head, const int* next,
                      uint32_t hMask, float cellW, int lo, int hi, float* surface) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  static const DotsTable D;
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
  static const int simdMode = [] {
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
  }();
#endif
  const float kWater = 1.4f;
  auto finiteAtom = [](const DsspAtom& a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); };
  auto cell = [&](float v) { return cellCoord(v, cellW); };
  std::vector<DsspCand> cands;
  cands.reserve(64);
  for (int i = lo; i < hi; ++i) {
    const DsspAtom& a = pts[i];
    if (!finiteAtom(a)) {
      surface[i] = 0.f;
      continue;
    }
    cands.clear();
    const int64_t cx = cell(a.x), cy = cell(a.y), cz = cell(a.z);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const uint64_t k = cellKey64(cx + dx, cy + dy, cz + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          for (int j = head[h]; j != -1; j = next[j]) {
            const DsspAtom& b = pts[j];
            const float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z;
            float xx = ex * ex, yy = ey * ey, zz = ez * ez;
            AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
            const float d2 = (xx + yy) + zz;
            float test = (a.r + kWater) + (b.r + kWater);
            test *= test;
            if (d2 < test && d2 > 0.0001f)
              cands.push_back({ ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2 });
          }
        }
    std::sort(cands.begin(), cands.end(), [](const DsspCand& p, const DsspCand& q) { return p.d < q.d; });
    const float radius = a.r + kWater;
    const int nc = (int)cands.size();
    int freeCnt = 0;
    if (nc == 0) {
      freeCnt = 401;
    } else {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
      if (simdMode == 2) {
        freeCnt = scoresfast::dsspFreeAvx512(D, cands.data(), nc, radius);
      } else if (simdMode == 1) {
        freeCnt = scoresfast::dsspFreeAvx2(D, cands.data(), nc, radius);
      } else
#endif
      {
        for (int k = 0; k < 401; ++k) {
          const float px = D.x[k] * radius, py = D.y[k] * radius, pz = D.z[k] * radius;
          int ok = 1;
          for (int c = 0; c < nc; ++c) {
            const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
            if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
          }
          freeCnt += ok;
        }
      }
    }
    surface[i] = D.wSum[freeCnt] * radius * radius;
  }
}

REF_FN std::vector<int> dsspAccessibilityFast(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain,
                                              const float* x, int maxThreads) {
  const float kWater = 1.4f;
  std::vector<DsspAtom> pts;
  pts.reserve(chain.residues.size() * 9);
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
      pts.push_back({ pdbRoundFast(x[a.slot * 3]), pdbRoundFast(x[a.slot * 3 + 1]), pdbRoundFast(x[a.slot * 3 + 2]),
                      r, (int)ri });
    }
  const int n = (int)pts.size();
  const float cellW = 2 * (1.87f + kWater);
  auto finiteAtom = [](const DsspAtom& a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); };
  auto cell = [&](float v) { return cellCoord(v, cellW); };
  int hSize = 1;
  while (hSize < n * 2) hSize <<= 1;
  const uint32_t hMask = (uint32_t)(hSize - 1);
  std::vector<uint64_t> cellKey(hSize, ~0ULL);
  std::vector<int> head(hSize, -1), next(n, -1);
  for (int i = 0; i < n; ++i) {
    if (!finiteAtom(pts[i])) continue;
    const uint64_t k = cellKey64(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z));
    uint32_t h = hashKey64(k) & hMask;
    while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
    if (cellKey[h] == ~0ULL) cellKey[h] = k;
    next[i] = head[h];
    head[h] = i;
  }
  std::vector<float> surface(n, 0.f);
  int nt = std::max(1, std::min(maxThreads, n / 256 + 1));
  if (nt <= 1 || n < 512) {
    dsspRange(pts.data(), cellKey.data(), head.data(), next.data(), hMask, cellW, 0, n, surface.data());
  } else {
    matrixjson::forRanges(n, nt, [&](int, int lo, int hi) {
      dsspRange(pts.data(), cellKey.data(), head.data(), next.data(), hMask, cellW, lo, hi, surface.data());
    });
  }
  std::vector<float> acc(chain.residues.size(), 0.f);
  for (int i = 0; i < n; ++i) acc[pts[i].res] += surface[i];
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}
}  // namespace ref

static int failures = 0;
static long checks = 0;
static const int kModes[4] = { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO };
static const char* const kModeName[4] = { "nearest", "down", "up", "zero" };

static void fail(const char* what, int mode, long at) {
  if (++failures <= 20) std::fprintf(stderr, "FAIL %s (rounding %s, case %ld)\n", what, kModeName[mode], at);
}

static void expect(bool ok, const char* what, long at = 0) {
  ++checks;
  if (!ok) fail(what, 0, at);
}

struct Sys {
  std::vector<ScoreAtom> atoms;
  std::vector<ScoreChain> chains;
  std::vector<float> x;
  ScoreChain& chain(bool polymer = true) {
    chains.emplace_back();
    chains.back().id = std::string(1, (char)('A' + chains.size() % 26));
    chains.back().polymer = polymer;
    return chains.back();
  }
  void residue() { chains.back().residues.emplace_back(); }
  void atom(float a, float b, float c, int seq, const char* name = "CA") {
    if (chains.back().residues.empty()) residue();
    ScoreAtom s;
    s.slot = atoms.size();
    s.name = name;
    s.element = std::string(name, 1);
    s.seq = seq;
    chains.back().residues.back().atoms.push_back(atoms.size());
    atoms.push_back(s);
    x.insert(x.end(), { a, b, c });
  }
};

// The answer to nearest. The coordinates are in a buffer of exactly their size, so that a sanitizer sees a read past them.
static bool sameClash(const Sys& s, const char* what, long at = 0) {
  const std::unique_ptr<float[]> x(new float[s.x.size()]);
  std::copy(s.x.begin(), s.x.end(), x.get());
  bool nearest = false;
  for (int m = 0; m < 4; ++m) {
    std::fesetround(kModes[m]);
    const bool want = ref::hasClashFast(s.atoms, s.chains, x.get());
    const bool got = scoresfast::hasClashFast(s.atoms, s.chains, x.get());
    std::fesetround(FE_TONEAREST);
    ++checks;
    if (got != want) fail(what, m, at);
    if (!m) nearest = got;
  }
  return nearest;
}

static std::vector<int> sameDssp(const Sys& s, const char* what, long at = 0) {
  const std::unique_ptr<float[]> x(new float[s.x.size()]);
  std::copy(s.x.begin(), s.x.end(), x.get());
  std::vector<int> nearest;
  for (const ScoreChain& c : s.chains) {
    for (int m = 0; m < 4; ++m) {
      std::fesetround(kModes[m]);
      const std::vector<int> want = ref::dsspAccessibilityFast(s.atoms, c, x.get(), 1);
      const std::vector<int> got = scoresfast::dsspAccessibilityFast(s.atoms, c, x.get(), 1);
      std::fesetround(FE_TONEAREST);
      ++checks;
      if (got != want) fail(what, m, at);
      if (!m) {
        nearest = got;
        ++checks;
        if (scoresfast::dsspAccessibilityFast(s.atoms, c, x.get(), 4) != want) fail(what, m, at);
      }
    }
  }
  return nearest;
}

static uint32_t bitsOf(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return b;
}

static void testRounding() {
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> v = { 0.f, -0.f, inf, -inf, nan, -nan, FLT_MAX, -FLT_MAX, 1e20f, -1e20f, FLT_MIN, -FLT_MIN, FLT_TRUE_MIN,
                           -FLT_TRUE_MIN, 1e-40f, 1.1e15f, -1.1e15f, 1.1e14f, 2147483648.f, -2147483648.f, 2.3622e9f, -2.3622e9f,
                           2.36223201e9f, -2.36223201e9f, 1.1f, -1.1f, 6.54f, 2306867.25f, -2306867.25f };
  for (int k = -4000; k <= 4000; ++k) {
    v.push_back((float)((k + 0.5) / 1000.0));
    v.push_back((float)(k / 1000.0));
    v.push_back(k * 0.0625f);                  // (1000 / 16 = 62.5: a tie in double as well)
    v.push_back(k * 1.1f);
  }
  std::mt19937 rng(1);
  for (int k = 0; k < 200000; ++k) {
    const uint32_t b = rng();
    float f;
    std::memcpy(&f, &b, 4);
    v.push_back(f);
  }
  const float widths[2] = { 1.1f, 2 * (1.87f + 1.4f) };
  auto one = [&](const float* in, size_t n, float w, int m, long at) {
    const std::unique_ptr<float[]> a(new float[n]);
    const std::unique_ptr<int64_t[]> c(new int64_t[n]);
    std::copy(in, in + n, a.get());
    std::fesetround(kModes[m]);
    scoresfast::roundCells(a.get(), c.get(), n, w);
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
      const float r = scoresfast::pdbRoundFast(in[i]);
      const int64_t want = std::isfinite(r) ? scoresfast::cellCoord(r, w) : 0;
      ok = ok && (std::isnan(r) ? std::isnan(a[i]) : bitsOf(r) == bitsOf(a[i])) && c[i] == want;
    }
    std::fesetround(FE_TONEAREST);
    ++checks;
    if (!ok) fail("rounding", m, at);
  };
  for (int m = 0; m < 4; ++m)
    for (float w : widths) {
      one(v.data(), v.size(), w, m, -1);
      for (size_t n = 0; n < 13; ++n) for (size_t at = 0; at < 24; ++at) one(v.data() + at, n, w, m, (long)(n * 100 + at));
    }
}

static void testScreens() {
  std::mt19937 rng(2);
  // the sphere screen against its loop, the same candidates bit for bit in the same order
  for (int t = 0; t < 400; ++t) {
    const int n = (int)(rng() % 60);
    const std::unique_ptr<float[]> b(new float[n ? n * 4 : 1]);
    std::uniform_real_distribution<float> u(-7.f, 7.f);
    for (int i = 0; i < n * 3; ++i) b[i] = t % 3 ? u(rng) : std::round(u(rng));
    for (int i = n * 3; i < n * 4; ++i) b[i] = rng() % 2 ? 1.87f : 1.4f;
    const float *bx = b.get(), *by = bx + n, *bz = by + n, *br = bz + n;
    std::vector<scoresfast::CellSpan> span;
    size_t room = 0;
    for (int at = 0; at < n;) {
      const int e = std::min(n, at + (int)(rng() % 20));
      if (rng() % 4) { span.push_back({ at, e }); room += e - at; }
      at = e + (int)(rng() % 2);
    }
    const scoresfast::DsspAtom a = { n ? bx[0] : 0.f, n ? by[0] : 0.f, n ? bz[0] : 0.f, 1.76f, 0 };
    std::vector<scoresfast::DsspCand> p(room), q(room);
    for (int m = 0; m < 4; ++m) {
      std::fesetround(kModes[m]);
      const int np = scoresfast::dsspScreen(bx, by, bz, br, span.data(), (int)span.size(), a, p.data());
      int nq = np;
#if LF_SCORES_SOA_AVX2
      if (scoresfast::scoresAvx2()) nq = scoresfast::dsspScreenAvx2(bx, by, bz, br, span.data(), (int)span.size(), a, q.data());
      else
#endif
      { q = p; }
      std::fesetround(FE_TONEAREST);
      ++checks;
      if (np != nq || (np && std::memcmp(p.data(), q.data(), np * sizeof(p[0])))) fail("sphere screen", m, t);
    }
  }
#if LF_SCORES_SOA_AVX2
  if (!scoresfast::scoresAvx2()) return;
  // the pair screen at R2 and a step to either side of it, and a hit just past the end which it must not report
  const double R = (double)1.1f, R2 = R * R;
  const double d[6] = { R, std::nextafter(R, 0.0), std::nextafter(R, 2.0), (double)std::nextafterf(1.1f, 0.f), (double)std::nextafterf(1.1f, 2.f), 9.0 };
  for (int n = 1; n < 12; ++n)
    for (int k = 0; k < 6 * 3; ++k)
      for (int place = 0; place < n; ++place) {
        std::vector<double> b[3];
        for (auto& v : b) v.assign(n + 1, 50.0);
        for (auto& v : b) v[0] = 0.0;
        for (int i = 1; i <= n; ++i) if (i == place + 1) for (int z = 0; z < 3; ++z) b[z][i] = z == k / 6 ? d[k % 6] : 0.0;
        for (int end = 1; end <= n + 1; ++end) {
          int q = 1, found = -1;
          while (q + 4 <= end) {
            int bits = 0;
            q = scoresfast::clashScreenAvx2(b[0].data(), b[1].data(), b[2].data(), 0, q, end, R2, &bits);
            for (; bits; bits &= bits - 1) found = q - 4 + __builtin_ctz((unsigned)bits);
          }
          const bool in = place + 1 < q && d[k % 6] * d[k % 6] <= R2;
          expect(q <= end && q + 4 > end && found == (in ? place + 1 : -1), "pair screen", n * 1000 + k * 20 + place);
        }
      }
#endif
}

static void testClash() {
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  {
    Sys s;
    expect(!sameClash(s, "no chains"), "no chains is no clash");
    s.chain();
    expect(!sameClash(s, "an empty chain"), "an empty chain is no clash");
    s.chain(false).residues.resize(2);
    for (int i = 0; i < 6; ++i) s.atom(0.f, 0.f, 0.f, i * 5);
    expect(!sameClash(s, "a ligand's atoms"), "a chain that is no polymer is not counted");
    s.chain();
    s.atom(0.f, 0.f, 0.f, 1);
    expect(!sameClash(s, "one atom"), "one atom is no clash");
    s.chain();
    s.chain();
    s.atom(0.5f, 0.f, 0.f, 1);
    expect(sameClash(s, "two chains"), "two chains' atoms at 0.5 A clash");
  }
  // sequence distance, one chain and two
  for (int chains = 1; chains <= 2; ++chains)
    for (int d = -3; d <= 3; ++d) {
      Sys s;
      s.chain();
      s.atom(0.f, 0.f, 0.f, 10);
      if (chains == 2) s.chain();
      s.atom(1.f, 0.f, 0.f, 10 + d);
      expect(sameClash(s, "sequence distance", d) == (chains == 2 || std::abs(d) > 1), "sequence distance's answer", d);
    }
  {
    Sys s;
    s.chain();
    s.atom(0.f, 0.f, 0.f, std::numeric_limits<int>::min());
    s.atom(0.f, 0.f, 0.f, std::numeric_limits<int>::max());
    expect(sameClash(s, "sequence extremes"), "sequence extremes' answer");
  }
  // 1.1 A apart as nearly as three decimals come, all over the grid and along every axis: both answers must occur
  long yes = 0, no = 0;
  for (int k = -3000; k < 3000; ++k)
    for (int axis = 0; axis < 4; ++axis) {
      Sys s;
      const float a = k * 0.011f + (k % 7) * 30.f;
      float p[3] = { a, -a, a * 0.5f }, q[3] = { p[0], p[1], p[2] };
      if (axis < 3) q[axis] = p[axis] + (k % 2 ? 1.1f : -1.1f);
      else { q[0] += 0.66f; q[1] += k % 2 ? 0.88f : -0.88f; }
      s.chain();
      s.atom(p[0], p[1], p[2], 1);
      s.chain();
      s.atom(q[0], q[1], q[2], 1);
      (sameClash(s, "1.1 A apart", k) ? yes : no)++;
    }
  expect(yes > 1000 && no > 1000, "1.1 A: both answers");
  {
    Sys s;
    s.chain();
    s.atom(0.f, 0.f, 0.f, 1);
    s.chain();
    s.atom(1.1f, 0.f, 0.f, 1);
    expect(sameClash(s, "1.1 A exactly"), "d2 == R2 is a clash");
  }
  // half of a chain is not more than half; an atom without a place counts in the whole
  for (int clashing = 0; clashing <= 6; ++clashing)
    for (int lost = 0; lost < 3; ++lost) {
      Sys s;
      s.chain();
      for (int i = 0; i < 6; ++i) s.atom(i * 10.f, 0.f, 0.f, i);
      for (int i = 0; i < lost; ++i) s.atom(i ? inf : nan, 0.f, 0.f, 20 + i);
      s.chain();
      for (int i = 0; i < 40; ++i) s.atom(i < clashing ? i * 10.f + 0.5f : 1000.f + i * 10.f, 0.f, 0.f, i);
      expect(sameClash(s, "a half", clashing) == (clashing * 2 > 6 + lost), "a half's answer", clashing * 10 + lost);
    }
  // the hundred and first
  for (int clashing = 99; clashing <= 102; ++clashing) {
    Sys s;
    for (int c = 0; c < 2; ++c) {
      s.chain();
      for (int i = 0; i < 700; ++i) s.atom((i % 30) * 5.f, (i / 30) * 5.f, c ? (i < clashing ? 0.9f : 200.f) : 0.f, i);
    }
    expect(sameClash(s, "the 101st", clashing) == (clashing > 100), "the 101st's answer", clashing);
  }
  // one atom against a cloud which has no clash of its own: the answer is that atom's. Cells of none to dozens of points.
  std::mt19937 rng(3);
  yes = no = 0;
  for (int t = 0; t < 6000; ++t) {
    const int n = 3 + (int)(rng() % 90);
    const float side = t % 4 == 0 ? 2.5f : t % 4 == 1 ? 4.f : t % 4 == 2 ? 7.f : 1.2f;
    std::uniform_real_distribution<float> u(-side, side);
    const float ox = (float)(rng() % 3) * 50.f - 50.f;
    Sys s;
    s.chain();
    s.atom(ox + (t % 4 == 3 ? 2.1f : u(rng)), u(rng), u(rng), 1);
    s.chain();
    for (int i = 0; i < n; ++i) s.atom(ox + u(rng), u(rng), u(rng), 5 + i % 2);
    (sameClash(s, "an atom in a cloud", t) ? yes : no)++;
  }
  expect(yes > 500 && no > 500, "an atom in a cloud: both answers");
  // clouds of several chains
  yes = no = 0;
  for (int t = 0; t < 1500; ++t) {
    const int nc = 1 + (int)(rng() % 4);
    const float side = 3.f + (float)(rng() % 12);
    std::uniform_real_distribution<float> u(-side, side);
    Sys s;
    for (int c = 0; c < nc; ++c) {
      s.chain(rng() % 8 != 0);
      const int n = (int)(rng() % 150);
      for (int i = 0; i < n; ++i) s.atom(u(rng), u(rng), u(rng), i / 5);
    }
    (sameClash(s, "a cloud of chains", t) ? yes : no)++;
  }
  expect(yes > 200 && no > 200, "a cloud of chains: both answers");
  // places that are none, places past every cell, and cells 2^21 apart, which have one key
  const float alias = 2097152.f * 1.1f;
  const float odd[] = { nan, inf, -inf, FLT_MAX, -FLT_MAX, 1e20f, -1e20f, 1.1e15f, -1.1e15f, 1.0999999e15f, 1e14f, -0.f, 0.f, 0.25f,
                        0.5f, alias, -alias, alias + 0.25f, alias + 1.25f, alias - 1.f, -alias - 1.f, alias * 2, alias / 2,
                        -alias / 2, alias / 2 - 0.25f, -alias / 2 + 0.25f, 1e-40f, 1.f };
  const int nOdd = (int)(sizeof odd / sizeof odd[0]);
  yes = no = 0;
  for (int i = 0; i < nOdd; ++i)
    for (int j = 0; j < nOdd; ++j)
      for (int axis = 0; axis < 4; ++axis) {
        Sys s;
        float p[3] = { 0.f, 0.f, 0.f }, q[3] = { 0.f, 0.f, 0.f };
        for (int z = 0; z < 3; ++z) if (axis == z || axis == 3) { p[z] = odd[i]; q[z] = odd[j]; }
        s.chain();
        s.atom(p[0], p[1], p[2], 1);
        s.chain();
        s.atom(q[0], q[1], q[2], 1);
        const bool got = sameClash(s, "odd places", i * 1000 + j * 10 + axis);
        if (i == j) expect(got == (bool)std::isfinite(odd[i]), "an odd place against itself", i);
        (got ? yes : no)++;
      }
  expect(yes > 50 && no > 50, "odd places: both answers");
  yes = no = 0;
  for (int t = 0; t < 3000; ++t) {
    Sys s;
    const unsigned steps = t % 3 == 0 ? 6 : t % 3 == 1 ? 14 : 40, rare = t % 2 ? 3 : 10;
    for (int c = 0; c < 3; ++c) {
      s.chain();
      const int n = 1 + (int)(rng() % 25);
      for (int i = 0; i < n; ++i) {
        float p[3];
        for (float& v : p) v = rng() % rare ? (float)(rng() % steps) * 0.25f : odd[rng() % nOdd];
        s.atom(p[0], p[1], p[2], (int)(rng() % 6));
      }
    }
    (sameClash(s, "a cloud of odd places", t) ? yes : no)++;
  }
  expect(yes > 200 && no > 200, "a cloud of odd places: both answers");
  // everything in one place
  {
    Sys s;
    s.chain();
    for (int i = 0; i < 1500; ++i) s.atom(0.f, 0.f, 0.f, i % 2);
    expect(!sameClash(s, "one place, neighbours"), "neighbours in one place are no clash");
    s.chain();
    for (int i = 0; i < 1500; ++i) s.atom(0.f, 0.f, 0.f, i);
    expect(sameClash(s, "one place"), "one place is a clash");
  }
}

// Helices of 28 residues, 11 A apart, eight heavy atoms a residue (backbone to an ideal helix's distances): about a
// protein's density
static Sys protein(int n, int chains, unsigned seed) {
  static const struct { const char* name; float r, deg, z; } A[8] = {
    { "N", 1.55f, -28.f, -0.9f }, { "CA", 2.3f, 0.f, 0.f }, { "C", 1.68f, 27.f, 1.1f }, { "O", 2.0f, 33.f, 2.3f },
    { "CB", 3.3f, -19.f, -0.6f }, { "CG", 4.4f, -10.f, -1.4f }, { "CD", 5.2f, -24.f, -0.6f }, { "CE", 6.3f, -15.f, -1.2f } };
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  const int residues = n / 8, helices = (residues + 27) / 28, per = (residues + chains - 1) / chains;
  const int layers = std::max(1, (int)std::lround(std::cbrt(helices * 11.0 * 11.0 / (45.0 * 45.0))));
  const int row = std::max(1, (int)std::ceil(std::sqrt((double)helices / layers)));
  Sys s;
  for (int r = 0; r < residues; ++r) {
    if (r % per == 0) s.chain();
    s.residue();
    const int h = r / 28;
    std::mt19937 own(seed * 1000 + h);
    const float turn = (float)(own() % 360), rise = (float)(own() % 100) * 0.015f;
    for (const auto& a : A) {
      const float ang = (turn + 100.f * (r % 28) + a.deg) * 0.017453293f;
      s.atom((h % row) * 11.f + a.r * std::cos(ang) + 0.1f * u(rng), (h / row % row) * 11.f + a.r * std::sin(ang) + 0.1f * u(rng),
             (h / (row * row)) * 48.f + rise + 1.5f * (r % 28) + a.z + 0.1f * u(rng), r % per + 1, a.name);
    }
  }
  return s;
}

static void testDssp() {
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  static const char* const names[6] = { "N", "CA", "C", "O", "CB", "H" };
  {
    Sys s;
    s.chain();
    expect(sameDssp(s, "an empty chain").empty(), "an empty chain has no residues");
    s.residue();
    s.residue();
    expect(sameDssp(s, "empty residues") == std::vector<int>(2, 0), "empty residues have no surface");
    s.atom(1.f, 2.f, 3.f, 1, "H");
    expect(sameDssp(s, "a hydrogen") == std::vector<int>(2, 0), "a hydrogen has no surface");
    s.atom(1.f, 2.f, 3.f, 1, "CA");
    expect(sameDssp(s, "one atom")[1] == 134, "one atom is all surface");
    s.atom(nan, 2.f, 3.f, 1, "CA");
    s.atom(1.f, inf, 3.f, 1, "CA");
    s.atom(1.f, 2.f, -inf, 1, "CA");
    expect(sameDssp(s, "atoms without a place")[1] == 134, "an atom without a place has no surface");
  }
  std::mt19937 rng(4);
  // a lattice: many candidates at one distance
  for (int t = 0; t < 12; ++t) {
    Sys s;
    s.chain();
    const float step = 1.5f + (float)(t % 6) * 0.5f;
    for (int i = 0; i < 7 * 7 * 7; ++i) {
      if (i % 5 == 0) s.residue();
      s.atom((i % 7) * step, (i / 7 % 7) * step, (i / 49) * step, i / 5, t < 6 ? "CA" : names[rng() % 6]);
    }
    sameDssp(s, "a lattice", t);
  }
  const float w = 2 * (1.87f + 1.4f), alias = 2097152.f * w;
  const float odd[] = { nan, inf, -inf, FLT_MAX, -FLT_MAX, 1e20f, -1e20f, 1e15f * w, -1e15f * w, alias, -alias, alias + 2.f, alias / 2,
                        -alias / 2, -0.f, 1e-40f, w, -w };
  const int nOdd = (int)(sizeof odd / sizeof odd[0]);
  for (int t = 0; t < 500; ++t) {
    Sys s;
    const int n = (int)(rng() % 120);
    const float side = 2.f + (float)(rng() % 10);
    std::uniform_real_distribution<float> u(-side, side);
    s.chain();
    for (int i = 0; i < n; ++i) {
      if (i % 6 == 0) s.residue();
      float p[3];
      for (float& v : p) v = t % 2 || rng() % 8 ? u(rng) : odd[rng() % nOdd];
      s.atom(p[0], p[1], p[2], i / 6, names[rng() % 6]);
    }
    sameDssp(s, t % 2 ? "a cloud" : "a cloud with odd places", t);
  }
  // enough atoms for several threads
  for (int n : { 504, 512, 1504, 3000 }) {
    Sys s = protein(n, 1, (unsigned)n);
    sameDssp(s, "a protein", n);
    sameClash(s, "a protein", n);
    for (size_t i = 0; i < s.x.size(); i += 97) s.x[i] = odd[i % nOdd];
    sameDssp(s, "a protein with odd places", n);
    sameClash(s, "a protein with odd places", n);
  }
  {
    FoldAtoms fa;
    Sys s = protein(2000, 2, 9);
    fa.atoms = s.atoms;
    fa.chains = s.chains;
    const StructureScores got = scoresfast::structureScoresFast(s.x, fa, 1, 1);
    std::vector<double> all = windowedRasa(ref::dsspAccessibilityFast(s.atoms, s.chains[0], s.x.data(), 1), s.chains[0]);
    const size_t first = all.size();
    all.resize(first + s.chains[1].residues.size());       // (one sequence: the first chain's surface stands for both)
    std::copy(all.begin(), all.begin() + (all.size() - first), all.begin() + first);
    size_t over = 0;
    for (double v : all) over += v > 0.581;
    expect(s.chains[0].residues.size() == s.chains[1].residues.size(), "two chains of one length");
    expect(got.clash == ref::hasClashFast(s.atoms, s.chains, s.x.data()), "the scores' clash");
    expect(got.disordered == (double)over / all.size(), "the scores' disorder");
  }
}

template <class F> static double timeOf(F&& f, int reps) {
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) f();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Seven rounds of old, new, new, old
template <class A, class B> static void abba(const char* what, int n, A&& before, B&& after, int reps) {
  before();
  after();
  std::vector<double> a, b, ratio;
  for (int round = 0; round < 7; ++round) {
    const double a0 = timeOf(before, reps), b0 = timeOf(after, reps), b1 = timeOf(after, reps), a1 = timeOf(before, reps);
    a.push_back((a0 + a1) / 2);
    b.push_back((b0 + b1) / 2);
    ratio.push_back((a0 + a1) / (b0 + b1));
  }
  std::printf("  %-28s n=%-6d before %9.1f us   after %9.1f us   %.2fx (rounds %.2f-%.2f)\n", what, n, median(a), median(b), median(ratio),
              *std::min_element(ratio.begin(), ratio.end()), *std::max_element(ratio.begin(), ratio.end()));
}

static void bench() {
  volatile long sink = 0;
  std::printf("seven rounds of before, after, after, before; medians\n");
  for (int n : { 1500, 5000, 12000 }) {
    const Sys s = protein(n, n < 12000 ? 2 : 6, 7), one = protein(n, 1, 7);
    const int atoms = (int)s.atoms.size();
    // (a clash would end the new code early: the time is of a structure that has to be looked through)
    expect(!sameClash(s, "the benchmark's complex", n), "the benchmark's complex has no clash", n);
    sameDssp(one, "the benchmark's chain", n);
    abba("hasClashFast", atoms, [&] { sink = sink + ref::hasClashFast(s.atoms, s.chains, s.x.data()); },
         [&] { sink = sink + scoresfast::hasClashFast(s.atoms, s.chains, s.x.data()); }, 300000 / n);
    for (int nt : { 1, 4 })
      abba(nt == 1 ? "dsspAccessibilityFast, 1 thr" : "dsspAccessibilityFast, 4 thr", atoms,
           [&] { sink = sink + ref::dsspAccessibilityFast(one.atoms, one.chains[0], one.x.data(), nt)[0]; },
           [&] { sink = sink + scoresfast::dsspAccessibilityFast(one.atoms, one.chains[0], one.x.data(), nt)[0]; }, 36000 / n);
  }
}

int main(int argc, char** argv) {
  // (each side's table of dots is made at its first call: to nearest, as in the program)
  {
    Sys s;
    s.chain();
    s.atom(0.f, 0.f, 0.f, 1);
    sameDssp(s, "the tables");
  }
  testRounding();
  testScreens();
  testClash();
  testDssp();
  if (argc > 1 && !std::strcmp(argv[1], "--bench")) bench();
  if (failures) {
    std::fprintf(stderr, "FAIL test_scoresfast_perf_parity: %d of %ld checks\n", failures, checks);
    return 1;
  }
  std::printf("PASS test_scoresfast_perf_parity: %ld checks (LF_SCORESFAST_SOA=%d, AVX2 %s)\n", checks, LF_SCORESFAST_SOA,
              scoresfast::scoresAvx2() ? "on" : "off");
  return 0;
}
