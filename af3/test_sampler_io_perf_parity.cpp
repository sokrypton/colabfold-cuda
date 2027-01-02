// af3/src/sampler_io_host.cuh against the scalar loops it replaces (copied here from af3/src/sampler_io.cuh), on the CPU:
//   g++ -std=c++17 -O3 -ffp-contract=off -frounding-math -Wall -Wextra -Werror -pthread -I. -Iaf3/src
//       af3/test_sampler_io_perf_parity.cpp -o /tmp/test_sampler_io && /tmp/test_sampler_io [--bench]
#include "sampler_io_host.cuh"

#include <cfenv>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace sio = sampler_io_host;
using sio::SimdLevel;

namespace {

long checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
  ++checks;
  if (ok) return;
  if (++failures <= 20) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}
bool sameBits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}
// The sums' comparison: bits, but any NaN for any NaN. Which operand's sign and payload an addition of two NaNs keeps is the
// compiler's choice of operand order, in the reference as well; the files print every NaN of a list as null
bool sameSums(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t q = 0; q < a.size(); ++q) {
    if (std::isnan(a[q]) && std::isnan(b[q])) continue;
    if (std::memcmp(&a[q], &b[q], sizeof(double)) != 0) return false;
  }
  return true;
}

// ---- the references: sampler_io.cuh's loops, with the batch's arrays as arguments ----

// (the difference in 64 bits: the same number wherever the original's int one is defined)
std::vector<double> refMaxContact(const float* contact, int n, const ptm::Layout& L, const int* res) {
  const int nc = L.nc();
  std::vector<double> mx((size_t)nc * nc, -1);
  for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
    int a = L.of[i], b = L.of[j];
    if (a < 0 || b < 0 || (a == b && std::abs((int64_t)res[i] - (int64_t)res[j]) <= 6)) continue;
    double v = contact[(size_t)i * n + j];
    if (v > mx[(size_t)a * nc + b]) mx[(size_t)a * nc + b] = mx[(size_t)b * nc + a] = v;
  }
  return mx;
}
std::vector<int> refAt(const int* asym, int n, const std::vector<int>& ids) {
  std::vector<int> at(n);
  for (int i = 0; i < n; ++i) at[i] = (int)(std::find(ids.begin(), ids.end(), asym[i]) - ids.begin());
  return at;
}
std::vector<double> refPaeMin(const float* pae, int n, const ptm::Layout& L, const int* asym, const std::vector<char>& frame, int parts) {
  const int nc = L.nc();
  std::vector<int> at = refAt(asym, n, L.ids), cut;
  for (int i = 1; i <= n; ++i) if (i == n || at[i] != at[i - 1]) cut.push_back(i);
  std::vector<std::vector<float>> part(parts, std::vector<float>((size_t)nc * nc, INFINITY));
  matrixjson::forRanges(n, parts, [&](int k, int i0, int i1) {
    for (int i = i0; i < i1; ++i) {
      if (!frame[i] || at[i] >= nc) continue;
      const float* row = pae + (size_t)i * n;
      for (size_t r = 0; r < cut.size(); ++r) {
        const int j0 = r ? cut[r - 1] : 0, b = at[j0];
        if (b >= nc) continue;
        float& to = part[k][(size_t)at[i] * nc + b];
        float m = to;
        for (int j = j0; j < cut[r]; ++j) m = row[j] < m ? row[j] : m;
        to = m;
      }
    }
  });
  std::vector<double> mn((size_t)nc * nc, INFINITY);
  for (auto& p : part) for (size_t q = 0; q < mn.size(); ++q) mn[q] = std::min(mn[q], (double)p[q]);
  return mn;
}
std::vector<double> refTmRows(const float* tmTerm, int n, const ptm::Layout& L, int parts) {
  const int nc = L.nc();
  std::vector<double> rows((size_t)n * nc, 0.0);
  matrixjson::forRanges(n, parts, [&](int, int i0, int i1) {
    for (int i = i0; i < i1; ++i) {
      if (L.of[i] < 0) continue;
      double* r = rows.data() + (size_t)i * nc;
      for (int j = 0; j < n; ++j) if (L.of[j] >= 0) r[L.of[j]] += tmTerm[(size_t)i * n + j];
    }
  });
  return rows;
}
std::vector<double> refChainPlddt(const std::vector<size_t>& order, int dense, const float* plddt, const int* asym,
                                  const std::vector<int>& chains) {
  const int nc = (int)chains.size();
  std::vector<double> sum(nc, 0), cnt(nc, 0), out;
  for (size_t k = 0; k < order.size(); ++k) {
    int a = (int)(std::find(chains.begin(), chains.end(), asym[order[k] / dense]) - chains.begin());
    float v = plddt[order[k]];
    if (a < nc) { sum[a] += v; cnt[a] += 1; }
  }
  for (int a = 0; a < nc; ++a) out.push_back(cnt[a] ? sum[a] / cnt[a] : NAN);
  return out;
}
struct Summary {
  int nc = 0;
  std::vector<std::string> labels;
  bool hasTm = true, hasContact = true;
  ptm::Chains cs;
  std::vector<double> mx, plddt, mn;
  double ptm = 0, iptm = 0, ranking = 0, meanPlddt = 0, disordered = 0, ptmRna = NAN;
  bool clash = false;
};
std::string refSummary(const Summary& s) {
  char* text = nullptr; size_t size = 0;
  FILE* f = open_memstream(&text, &size);
  if (!f) { std::perror("open_memstream"); std::exit(1); }
  const int nc = s.nc;
  const std::vector<double>& mx = s.mx;
  auto num = [](FILE* f, double v) { if (std::isfinite(v)) fprintf(f, "%.2f", v); else fprintf(f, "null"); };
  fprintf(f, "{\n  \"chain_ids\": [");
  for (int a = 0; a < nc; ++a) fprintf(f, "%s\"%s\"", a ? ", " : "", s.labels[a].c_str());
  fprintf(f, "],\n");
  if (s.hasTm) {
    fprintf(f, "  \"chain_pair_iptm\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) {
        if (b) fprintf(f, ", ");
        num(f, s.cs.pair[(size_t)a * nc + b]);
      }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  }
  if (s.hasContact) {
    fprintf(f, "  \"chain_pair_max_contact\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, mx[(size_t)a * nc + b] < 0 ? NAN : mx[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  }
  fprintf(f, "  \"chain_plddt\": [");
  for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, s.plddt[a]); }
  fprintf(f, "],\n");
  if (s.hasTm) {
    fprintf(f, "  \"chain_ptm\": [");
    for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, s.cs.ptm[a]); }
    fprintf(f, "],\n");
    if (nc > 1) {
      fprintf(f, "  \"chain_iptm\": [");
      for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, s.cs.iptm[a]); }
      fprintf(f, "],\n");
    }
  }
  fprintf(f, "  \"chain_pair_pae_min\": [");
  for (int a = 0; a < nc; ++a) {
    fprintf(f, "%s[", a ? ", " : "");
    for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, s.mn[(size_t)a * nc + b]); }
    fprintf(f, "]");
  }
  fprintf(f, "],\n");
  if (std::isfinite(s.iptm)) fprintf(f, "  \"iptm\": %.2f,\n", s.iptm);
  fprintf(f, "  \"ptm\": %.2f,\n  \"ranking_score\": %.2f,\n", s.ptm, s.ranking);
  if (std::isfinite(s.ptmRna)) fprintf(f, "  \"ptm_rna\": %.2f,\n", s.ptmRna);
  fprintf(f, "  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
          s.disordered, s.clash ? 1.0 : 0.0, s.meanPlddt);
  std::fclose(f);
  std::string out(text, size);
  std::free(text);
  return out;
}
std::string fastSummary(const Summary& s) {
  return sio::buildSummaryJson(s.nc, s.labels, s.hasTm, s.cs, s.hasContact, s.mx, s.plddt, s.mn, s.ptm, s.iptm, s.ranking,
                               s.meanPlddt, s.clash, s.disordered, s.ptmRna);
}

// ---- the cases ----

enum ChainKind { ONE, THREE_RUNS, FRAGMENTS, ALTERNATING, MANY, SPARSE_IDS, FALLING_IDS, DEAD_IDS, CHAIN_KINDS };
enum ResKind { RISING, PER_CHAIN, SHUFFLED, FLAT, EXTREME, RES_KINDS };
enum ValueKind { PLAIN, SPECIALS, ZEROS, NEGATIVE, ALL_NAN, VALUE_KINDS };

struct Case {
  int n = 0, extra = 3, dense = 4;              // (extra: tokens past n, for the slots outside the fold)
  std::vector<int> asym, res;
  std::vector<float> mask, m, plddt;
  std::vector<char> frame;
  std::vector<size_t> order;
  ptm::Layout L;
  std::vector<int> at;
  std::string name;
};
float value(std::mt19937& g, int kind) {
  const float u = (float)(g() % 1000003) / 1000003.f;
  if (kind == ZEROS) return g() % 2 ? 0.0f : -0.0f;
  if (kind == NEGATIVE) return -u * 3;
  if (kind == ALL_NAN) return NAN;
  if (kind == SPECIALS) {
    switch (g() % 12) {
      case 0: return NAN;
      case 1: return -0.0f;
      case 2: return 0.0f;
      case 3: if (g() % 8 == 0) return INFINITY; break;
      case 4: if (g() % 64 == 0) return -INFINITY; break;
      case 5: return 1e-42f;
      default: break;
    }
  }
  return u * 32;
}
Case makeCase(int n, int chains, int res, int values, bool holes, unsigned seed) {
  std::mt19937 g(seed);
  Case c;
  c.n = n;
  const int total = n + c.extra;
  for (int i = 0; i < total; ++i) {
    int a = 0;
    switch (chains) {
      case THREE_RUNS: a = std::min(2, i * 3 / std::max(n, 1)); break;
      case FRAGMENTS: a = (i / 11) % 3; break;
      case ALTERNATING: a = i % 4; break;
      case MANY: a = i / 3; break;
      case SPARSE_IDS: a = i < n / 2 ? 2000000000 : i % 5 ? 7 : 1000000; break;
      case FALLING_IDS: a = 90 - i * 4 / std::max(n, 1); break;
      case DEAD_IDS: a = i / 9 % 2 ? -1 : i / 20; break;
      default: break;
    }
    c.asym.push_back(a);
    int r = i;
    switch (res) {
      case PER_CHAIN: r = i && c.asym[i] == c.asym[i - 1] ? c.res[i - 1] + (int)(g() % 3) : 1; break;
      case SHUFFLED: r = (int)(g() % (unsigned)std::max(n, 1)); break;
      case FLAT: r = 5; break;
      case EXTREME: r = i % 3 == 0 ? INT_MIN + i : i % 3 == 1 ? INT_MAX - i : 0; break;
      default: break;
    }
    c.res.push_back(r);
    c.mask.push_back(holes && (g() % 5 == 0 || i == 1) ? 0.f : 1.f);
    c.frame.push_back(holes ? (char)(g() % 4 != 0) : (char)1);
  }
  c.m.resize((size_t)n * n);
  for (float& v : c.m) v = value(g, values);
  for (int s = 0; s < total * c.dense; ++s) {
    c.plddt.push_back(value(g, values) * 3);
    if (g() % 3) c.order.push_back((size_t)s);
  }
  for (size_t k = 1; k < c.order.size(); k += 7) std::swap(c.order[k], c.order[g() % c.order.size()]);
  c.L = ptm::layout(c.asym.data(), c.mask.data(), n);
  c.at = sio::mapAsymToChain(c.asym.data(), n, c.L.ids);
  c.name = "n=" + std::to_string(n) + " chains=" + std::to_string(chains) + " res=" + std::to_string(res) +
           " values=" + std::to_string(values) + " holes=" + std::to_string(holes) + " round=" + std::to_string(std::fegetround());
  return c;
}
const SimdLevel LEVELS[] = {SimdLevel::Scalar, SimdLevel::Avx2};

// wholePool: the sums too in several parts (the pool's threads round to nearest whatever this one does)
void checkCase(const Case& c, bool wholePool) {
  const int n = c.n, nc = c.L.nc();
  check(c.at == refAt(c.asym.data(), n, c.L.ids), "mapAsymToChain " + c.name);
  const auto mn = refPaeMin(c.m.data(), n, c.L, c.asym.data(), c.frame, 1);
  const auto mx = refMaxContact(c.m.data(), n, c.L, c.res.data());
  const auto tm = refTmRows(c.m.data(), n, c.L, 1);
  for (const SimdLevel level : LEVELS) {
    for (const int parts : {0, 1, 2, 3, 8}) {
      const std::string what = c.name + " parts=" + std::to_string(parts) + " level=" + std::to_string((int)level);
      check(sameBits(mn, sio::computePaeMin(c.m.data(), n, nc, c.at.data(), c.frame.data(), parts, level)), "computePaeMin " + what);
      check(sameBits(mx, sio::computeMaxContact(c.m.data(), n, c.L, c.res.data(), parts, level)), "computeMaxContact " + what);
      if (wholePool || parts == 1)
        check(sameSums(tm, sio::computeTmRowSums(c.m.data(), n, c.L, parts, level)), "computeTmRowSums " + what);
    }
  }
  const auto pl = refChainPlddt(c.order, c.dense, c.plddt.data(), c.asym.data(), c.L.ids);
  check(sameSums(pl, sio::computeChainPlddt(c.order, n, c.dense, c.plddt.data(), c.asym.data(), c.L.ids, c.at.data())),
        "computeChainPlddt " + c.name);
  // the writer's own sequence, to its text
  Summary s;
  s.nc = nc;
  for (int a = 0; a < nc; ++a) s.labels.push_back("C" + std::to_string(c.L.ids[a]));
  s.cs = ptm::reduceRows(tm.data(), n, c.L, c.frame.data());
  s.mx = mx; s.mn = mn; s.plddt = pl;
  s.ptm = 0.875; s.iptm = nc > 1 ? 0.5 : NAN; s.ranking = -0.125; s.meanPlddt = 71.3; s.disordered = 0.25;
  const std::string want = refSummary(s);
  if (wholePool) {
    s.cs = ptm::reduceRows(sio::computeTmRowSums(c.m.data(), n, c.L).data(), n, c.L, c.frame.data());
    s.mx = sio::computeMaxContact(c.m.data(), n, c.L, c.res.data());
    s.mn = sio::computePaeMin(c.m.data(), n, nc, c.at.data(), c.frame.data());
  }
  check(want == fastSummary(s), "summary " + c.name);
}

void testReductions(bool wholePool) {
  {
    // Many chain IDs in repeated runs, one chain with no frame and a column without a chain.
    constexpr int n = 129, nc = 71;
    std::vector<int> at(n);
    std::vector<char> valid(n, 1);
    std::vector<float> pae((size_t)n * n, INFINITY);
    for (int i = 0; i < n; ++i) at[i] = i % nc;
    at[n - 1] = nc;
    valid[70] = 0;
    for (int i = 0; i < n; ++i) {
      pae[(size_t)i * n + i] = 1.0f;
      pae[(size_t)i * n + 1] = NAN;
    }
    pae[2] = -0.0f;
    pae[(size_t)nc * n + 2] = +0.0f;
    std::vector<double> expected((size_t)nc * nc, INFINITY);
    for (int i = 0; i < n; ++i) if (valid[i] && at[i] < nc)
      for (int j = 0; j < n; ++j) if (at[j] < nc) {
        double& v = expected[(size_t)at[i] * nc + at[j]];
        v = std::min(v, (double)pae[(size_t)i * n + j]);
      }
    for (const SimdLevel level : LEVELS) for (int parts : {0, 1, 3, 8})
      check(sameBits(expected, sio::computePaeMin(pae.data(), n, nc, at.data(), valid.data(), parts, level)),
            "computePaeMin interleaved chains");
  }
  unsigned seed = 1;
  for (const int n : {0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 65, 257, 513})
    for (int chains = 0; chains < CHAIN_KINDS; ++chains)
      for (int res = 0; res < RES_KINDS; ++res)
        for (int values = 0; values < VALUE_KINDS; ++values) {
          ++seed;
          // (the large ones thinned: every chain kind still meets every residue kind and every value kind)
          if (n > 65 && (chains + res + values) % 5 != (n == 513 ? 0 : 2)) continue;
          if (!wholePool && n > 65 && chains % 3 != 1) continue;
          checkCase(makeCase(n, chains, res, values, seed % 2 == 0, seed), wholePool);
        }
  // every token masked; no token with a frame
  Case dead = makeCase(33, THREE_RUNS, RISING, PLAIN, false, 7);
  dead.mask.assign(dead.mask.size(), 0.f);
  dead.L = ptm::layout(dead.asym.data(), dead.mask.data(), dead.n);
  dead.at = sio::mapAsymToChain(dead.asym.data(), dead.n, dead.L.ids);
  check(dead.L.nc() == 0, "a fold of masked tokens has no chain");
  checkCase(dead, wholePool);
  Case frameless = makeCase(65, THREE_RUNS, RISING, PLAIN, false, 8);
  frameless.frame.assign(frameless.frame.size(), 0);
  checkCase(frameless, wholePool);
}

// which of two zeros came first, at every pair of places in a row that vectors, their reduction and the tail can hold
void testZeroOrder() {
  const int n = 47;
  const std::vector<int> asym(n, 0), res = [] { std::vector<int> r; for (int i = 0; i < 47; ++i) r.push_back(i * 10); return r; }();
  const std::vector<float> mask(n, 1.f);
  const std::vector<char> frame(n, 1);
  const ptm::Layout L = ptm::layout(asym.data(), mask.data(), n);
  const std::vector<int> at = sio::mapAsymToChain(asym.data(), n, L.ids);
  for (int p = 1; p < n; ++p) for (int q = p + 1; q < n; ++q) for (const float first : {0.0f, -0.0f}) {
    std::vector<float> lo((size_t)n * n, 4.f), hi((size_t)n * n, -0.5f);
    lo[p] = hi[p] = first; lo[q] = hi[q] = -first;
    lo[(size_t)n * 20 + 3] = -first; hi[(size_t)n * 20 + 30] = -first;
    const auto mn = refPaeMin(lo.data(), n, L, asym.data(), frame, 1);
    const auto mx = refMaxContact(hi.data(), n, L, res.data());
    check(mn[0] == 0 && std::signbit(mn[0]) == std::signbit(first) && mx[0] == 0 && std::signbit(mx[0]) == std::signbit(first),
          "the reference keeps the first zero");
    for (const SimdLevel level : LEVELS) for (const int parts : {1, 4}) {
      check(sameBits(mn, sio::computePaeMin(lo.data(), n, 1, at.data(), frame.data(), parts, level)), "a zero's sign in computePaeMin");
      check(sameBits(mx, sio::computeMaxContact(hi.data(), n, L, res.data(), parts, level)), "a zero's sign in computeMaxContact");
    }
  }
}

void testMap() {
  const std::vector<int> ids = {5, -3, 5, INT_MAX, INT_MIN, 9}, few = {4, 2, 4, 3};
  const std::vector<int> asym = {5, 5, -3, 0, 9, INT_MAX, INT_MIN, INT_MIN, 4, 3, 2, 1, 6, 4};
  const int n = (int)asym.size();
  check(sio::mapAsymToChain(asym.data(), n, ids) == refAt(asym.data(), n, ids), "mapAsymToChain far apart");
  check(sio::mapAsymToChain(asym.data(), n, few) == refAt(asym.data(), n, few), "mapAsymToChain repeated");
  check(sio::mapAsymToChain(asym.data(), n, {}) == std::vector<int>(n, 0), "mapAsymToChain no chains");
  check(sio::computePaeMin(nullptr, 0, -1, nullptr, nullptr).empty(), "computePaeMin negative nc");
  check(sio::computePaeMin(nullptr, 5, -2, nullptr, nullptr).empty(), "computePaeMin negative nc with positive n");
}

std::string printed(double v) {
  char b[400];
  std::snprintf(b, sizeof b, "%.2f", v);
  return b;
}
void testNumbers() {
  const bool nearest = std::fegetround() == FE_TONEAREST;
  auto one = [&](double v) {
    std::string raw, num;
    sio::appendFixed2(raw, v, nearest);
    sio::appendNumber(num, v, nearest);
    check(raw == printed(v), "appendFixed2 of " + printed(v) + ": " + raw);
    check(num == (std::isfinite(v) ? printed(v) : "null"), "appendNumber of " + printed(v) + ": " + num);
  };
  for (int k = -101000; k <= 101000; ++k) {       // (every third decimal, so every tie, and its neighbours)
    const double v = k / 1000.0;
    one(v); one(std::nextafter(v, -INFINITY)); one(std::nextafter(v, INFINITY)); one((double)(float)v);
  }
  for (const double v : {0.0, -0.0, -0.001, 0.005, -0.005, 99.985, 99.99, 99.995, 100.0, 0.125, 0.375, 1e-320, -1e-320, 1e15, 1e300,
                         1.7976931348623157e308, -1.7976931348623157e308, (double)NAN, -(double)NAN, (double)INFINITY, -(double)INFINITY}) one(v);
  std::mt19937_64 g(3);
  for (int k = 0; k < 200000; ++k) {
    one((double)(g() >> 11) * 0x1p-53 * 120 - 10);
    double any; const uint64_t bits = g();
    std::memcpy(&any, &bits, sizeof any);
    one(any);
  }
}
void testSummaries() {
  const double odd[] = {0.0, -0.0, -0.001, 0.005, 99.995, 100.0, 0.125, 12.345, NAN, INFINITY, -INFINITY, 1.7976931348623157e308, -1, 31.75};
  const size_t k = sizeof odd / sizeof *odd;
  for (const int nc : {0, 1, 2, 5}) for (int flags = 0; flags < 8; ++flags) for (size_t at = 0; at < k; ++at) {
    Summary s;
    s.nc = nc; s.hasTm = flags & 1; s.hasContact = flags & 2; s.clash = flags & 4;
    size_t q = at;
    auto fill = [&](std::vector<double>& v, int count) { for (int i = 0; i < count; ++i) v.push_back(odd[q++ % k]); };
    for (int a = 0; a < nc; ++a) s.labels.push_back(a % 2 ? "AA" + std::to_string(a) : std::string(1, (char)('A' + a)));
    if (s.hasTm) { fill(s.cs.pair, nc * nc); fill(s.cs.ptm, nc); fill(s.cs.iptm, nc); }
    if (s.hasContact) fill(s.mx, nc * nc);
    fill(s.plddt, nc); fill(s.mn, nc * nc);
    s.ptm = odd[at]; s.iptm = odd[(at + 1) % k]; s.ranking = odd[(at + 2) % k]; s.meanPlddt = odd[(at + 3) % k];
    s.disordered = odd[(at + 4) % k]; s.ptmRna = odd[(at + 5) % k];
    check(refSummary(s) == fastSummary(s), "summary of odd numbers, nc=" + std::to_string(nc) + " at=" + std::to_string(at));
  }
}

// ---- the benchmark: seven rounds of A B B A, each side's median ----

volatile double sink = 0;
double msOf(const std::function<double()>& f, int reps) {
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) sink = sink + f();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}
void abba(const char* name, int n, const std::function<double()>& a, const std::function<double()>& b) {
  msOf(a, 1); msOf(b, 1);
  const int ra = std::max(1, (int)(2 / std::max(msOf(a, 1), 1e-3))), rb = std::max(1, (int)(2 / std::max(msOf(b, 1), 1e-3)));
  std::vector<double> ta, tb;
  for (int round = 0; round < 7; ++round) {
    ta.push_back(msOf(a, ra)); tb.push_back(msOf(b, rb)); tb.push_back(msOf(b, rb)); ta.push_back(msOf(a, ra));
  }
  auto median = [](std::vector<double>& t) { std::sort(t.begin(), t.end()); return (t[t.size() / 2 - 1] + t[t.size() / 2]) / 2; };
  const double ma = median(ta), mb = median(tb);
  std::printf("%5d  %-22s %10.4f ms %10.4f ms %8.2fx\n", n, name, ma, mb, ma / mb);
}
void bench() {
  std::printf("    n  what                      reference          fast    ratio   (AVX2: %s, threads: %u)\n",
              sio::activeSimdLevel() == SimdLevel::Avx2 ? "yes" : "no", std::thread::hardware_concurrency());
  for (const int n : {512, 1024, 2048}) {
    Case c = makeCase(n, THREE_RUNS, PER_CHAIN, PLAIN, false, 11);
    c.dense = 24;
    c.plddt.assign((size_t)n * c.dense, 50.f);
    c.order.clear();
    for (size_t s = 0; s < c.plddt.size(); ++s) if (s % 3 == 0) c.order.push_back(s);
    const int nc = c.L.nc(), threads = matrixjson::hostThreads((size_t)n, 256);
    const float* m = c.m.data();
    for (const int parts : {1, 0}) {
      const int refParts = parts ? parts : threads;
      const std::string tag = parts ? " 1 thread" : " default";
      abba(("paeMin" + tag).c_str(), n, [&] { return refPaeMin(m, n, c.L, c.asym.data(), c.frame, refParts)[0]; }, [&] {
        const auto at = sio::mapAsymToChain(c.asym.data(), n, c.L.ids);
        return sio::computePaeMin(m, n, nc, at.data(), c.frame.data(), parts)[0];
      });
      abba(("maxContact" + tag).c_str(), n, [&] { return refMaxContact(m, n, c.L, c.res.data())[0]; },
           [&] { return sio::computeMaxContact(m, n, c.L, c.res.data(), parts)[0]; });
      abba(("tmRowSums" + tag).c_str(), n, [&] { return refTmRows(m, n, c.L, refParts)[0]; },
           [&] { return sio::computeTmRowSums(m, n, c.L, parts)[0]; });
    }
    abba("chainPlddt", n, [&] { return refChainPlddt(c.order, c.dense, c.plddt.data(), c.asym.data(), c.L.ids)[0]; },
         [&] { return sio::computeChainPlddt(c.order, n, c.dense, c.plddt.data(), c.asym.data(), c.L.ids, c.at.data())[0]; });
    Summary s;
    s.nc = nc; s.labels = {"A", "B", "C"};
    s.cs = ptm::reduceRows(refTmRows(m, n, c.L, 1).data(), n, c.L, c.frame.data());
    s.mx = refMaxContact(m, n, c.L, c.res.data());
    s.mn = refPaeMin(m, n, c.L, c.asym.data(), c.frame, 1);
    s.plddt.assign(nc, 71.25); s.ptm = s.iptm = s.ranking = 0.83; s.meanPlddt = 71.2;
    abba("summary text", n, [&] { return (double)refSummary(s).size(); }, [&] { return (double)fastSummary(s).size(); });
  }
}

}  // namespace

int main(int argc, char** argv) {
#if !LF_AF3_SAMPLER_IO_FAST
  check(sio::activeSimdLevel() == SimdLevel::Scalar, "LF_AF3_SAMPLER_IO_FAST=0 runs the scalar kernels");
#endif
  testMap();
  testReductions(true);
  testZeroOrder();
  for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
    if (std::fesetround(mode) != 0) { check(false, "fesetround"); continue; }
    testReductions(false);
    testNumbers();
    testSummaries();
  }
  std::fesetround(FE_TONEAREST);
  std::printf("sampler_io_host: %ld checks, %ld failed (SIMD level %d)\n", checks, failures, (int)sio::activeSimdLevel());
  if (failures) return 1;
  if (argc > 1 && !std::strcmp(argv[1], "--bench")) bench();
  return 0;
}
