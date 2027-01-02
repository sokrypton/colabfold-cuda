// ef2/src/ef2_post.cuh and pae_min.cuh against the scalar loops and the fprintf they replaced: the same bits, the same bytes.
// g++ -std=c++17 -O3 -ffp-contract=off -frounding-math -pthread -I. -Ief2/src -Iaf3/src ef2/test_post_perf_parity.cpp -o /tmp/ef2_post && /tmp/ef2_post [--bench]
#include "ef2/src/ef2_post.cuh"

#include <cfloat>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>

#define NOINLINE __attribute__((noinline))

static long checks = 0;
static void require(bool ok, const char* what, long a = 0, long b = 0, long c = 0) {
  ++checks;
  if (ok) return;
  std::fprintf(stderr, "FAIL %s (%ld, %ld, %ld)\n", what, a, b, c);
  std::exit(1);
}

// ---- what was replaced ----

NOINLINE static std::vector<double> oldPaeMin(const float* pae, int n, int nc, const std::vector<int>& chain, const std::vector<char>& frame) {
  std::vector<double> result((size_t)nc * nc, INFINITY);
  std::vector<int> ends;
  for (int j = 1; j <= n; ++j)
    if (j == n || chain[j] != chain[j - 1]) ends.push_back(j);
  for (int i = 0; i < n; ++i) {
    if (!frame[i]) continue;
    const float* row = pae + (size_t)i * n;
    double* dst = result.data() + (size_t)chain[i] * nc;
    if (ends.size() * 4 > (size_t)n) {
      for (int j = 0; j < n; ++j) {
        double& cell = dst[chain[j]];
        cell = std::min(cell, (double)row[j]);
      }
      continue;
    }
    int start = 0;
    for (int end : ends) {
      double& cell = dst[chain[start]];
      float m = (float)cell;
      for (int j = start; j < end; ++j) m = std::min(m, row[j]);
      cell = m;
      start = end;
    }
  }
  return result;
}

static void num(FILE* g, double v, int digits = 4) {
  if (std::isfinite(v)) std::fprintf(g, "%.*f", digits, v);
  else std::fputs("null", g);
}

struct Job {
  int T = 0, nc = 0;
  std::vector<float> plddtToken, plddtAtom, atomMask;
  std::vector<int> asym, res, number, chainOf, atomToken;
  std::vector<double> chainPtm, chainIptm, pair, paeMin;
  double ptm = 0, iptm = 0, meanPlddt = 0;
  bool chains() const { bool c = false; for (int t = 1; t < T; ++t) c |= asym[t] != asym[0]; return c; }
  int first() const { return asym.empty() ? 0 : *std::min_element(asym.begin(), asym.end()); }
};

static std::string label(int a) {       // (structure.h's positional labels; one long, as a job's own ids may be)
  if (a == 5) return "a_chain_id_longer_than_any_small_string_buffer";
  std::string s;
  for (; a > 0; a = (a - 1) / 26) s.insert(s.begin(), (char)('A' + (a - 1) % 26));
  return s;
}

NOINLINE static void oldTail(FILE* f, const Job& j) {
  const int first = j.first();
  std::fprintf(f, ",\n \"token_plddts\": [");
  for (int i = 0; i < j.T; ++i) {
    if (i) std::fputs(", ", f);
    num(f, 100.f * j.plddtToken[i], 2);
  }
  std::fprintf(f, "],\n \"token_chain_ids\": [");
  for (int i = 0; i < j.T; ++i) std::fprintf(f, "%s\"%s\"", i ? ", " : "", label(j.asym[i] - first + 1).c_str());
  std::fprintf(f, "],\n \"token_res_ids\": [");
  for (int i = 0; i < j.T; ++i) std::fprintf(f, "%s%d", i ? ", " : "", j.number.empty() ? j.res[i] + 1 : j.number[i]);
  std::fprintf(f, "]}\n");
}

NOINLINE static void oldSummary(FILE* f, const Job& j, const std::vector<double>& mn) {
  const int nc = j.nc;
  auto list = [&](FILE* g, const char* key, const std::vector<double>& v) {
    std::fprintf(g, "\"%s\": [", key);
    for (int a = 0; a < (int)v.size(); ++a) { if (a) std::fprintf(g, ", "); num(g, v[a]); }
    std::fprintf(g, "], ");
  };
  std::fprintf(f, "{");
  list(f, "chain_ptm", j.chainPtm);
  if (nc > 1) list(f, "chain_iptm", j.chainIptm);
  std::fprintf(f, "\"chain_pair_iptm\": [");
  for (int a = 0; a < nc; ++a) {
    std::fprintf(f, "%s[", a ? ", " : "");
    for (int b = 0; b < nc; ++b) { if (b) std::fprintf(f, ", "); num(f, j.pair[(size_t)a * nc + b]); }
    std::fprintf(f, "]");
  }
  std::fprintf(f, "], ");
  std::fprintf(f, "\"chain_pair_pae_min\": [");
  for (int a = 0; a < nc; ++a) {
    std::fprintf(f, "%s[", a ? ", " : "");
    for (int b = 0; b < nc; ++b) { if (b) std::fprintf(f, ", "); num(f, mn[(size_t)a * nc + b]); }
    std::fprintf(f, "]");
  }
  std::fprintf(f, "], ");
  if (j.atomToken.size() == j.plddtAtom.size()) {
    std::vector<double> sum(nc, 0), cnt(nc, 0), plddt(nc, NAN);
    for (size_t a = 0; a < j.atomToken.size(); ++a) {
      int c = j.chainOf[j.atomToken[a]];
      sum[c] += 100.0 * j.plddtAtom[a] * j.atomMask[a]; cnt[c] += j.atomMask[a];
    }
    for (int c = 0; c < nc; ++c) if (cnt[c] > 0) plddt[c] = sum[c] / cnt[c];
    list(f, "chain_plddt", plddt);
  }
  std::fputs("\"ptm\": ", f); num(f, j.ptm);
  std::fputs(", \"iptm\": ", f);
  if (j.chains()) num(f, j.iptm);
  else std::fputs("null", f);
  std::fputs(", \"mean_plddt\": ", f); num(f, 100 * j.meanPlddt, 2);
  std::fputs("}\n", f);
}

// ---- the same calls as writeConfidences ----

NOINLINE static std::string newTail(const Job& j) {
  return ef2_post::buildConfidencesTail(j.T, j.plddtToken, j.asym, j.first(), j.res, j.number, [](int a) { return label(a); });
}
NOINLINE static std::string newSummary(const Job& j, const std::vector<double>& mn) {
  const bool has = j.atomToken.size() == j.plddtAtom.size();
  std::vector<double> chainPlddt;
  if (has) chainPlddt = ef2_post::computeChainPlddt(j.atomToken, j.plddtAtom, j.atomMask, j.chainOf, j.nc);
  return ef2_post::buildSummaryJson({j.nc, j.chainPtm, j.chainIptm, j.pair, mn, has, chainPlddt, j.ptm, j.chains(), j.iptm, j.meanPlddt});
}

template <class Fn>
static std::string printed(Fn&& fn) {
  char* text = nullptr;
  size_t size = 0;
  FILE* f = open_memstream(&text, &size);
  require(f != nullptr, "open_memstream");
  fn(f);
  std::fclose(f);
  std::string s(text, size);
  std::free(text);
  return s;
}

// ---- the PAE minimum ----

static bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(double)));
}

static void checkMin(const std::vector<float>& pae, int n, int nc, const std::vector<int>& chain, const std::vector<char>& frame,
                     bool parallel = true) {
  std::vector<double> ref((size_t)nc * nc, INFINITY);
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
    double& m = ref[(size_t)chain[i] * nc + chain[j]];
    if (frame[i]) m = std::min(m, (double)pae[(size_t)i * n + j]);
  }
  require(same(ref, oldPaeMin(pae.data(), n, nc, chain, frame)), "the reference against the old loop", n, nc);
  require(same(ref, ef2_output::chainPairPaeMin(pae.data(), n, nc, chain, frame)), "chainPairPaeMin", n, nc);
  const std::vector<int> ends = ef2_output::chainRunEnds(chain, n);
  for (const bool avx2 : {false, ef2_output::haveAvx2()}) {
    std::vector<double> got((size_t)nc * nc, INFINITY);
    const int cut = n / 3;                          // (a second range goes on from the cells of the first)
    ef2_output::chainPairPaeMinRange(pae.data(), n, nc, chain.data(), frame.data(), ends, 0, cut, got.data(), avx2);
    ef2_output::chainPairPaeMinRange(pae.data(), n, nc, chain.data(), frame.data(), ends, cut, n, got.data(), avx2);
    require(same(ref, got), "chainPairPaeMinRange", n, nc, avx2);
  }
  if (!parallel) return;
  for (const int parts : {0, 1, 2, 3, 7, 8})
    require(same(ref, ef2_post::chainPairPaeMinParallel(pae.data(), n, nc, chain, frame, parts)), "chainPairPaeMinParallel", n, nc, parts);
}

static void testMin() {
  std::mt19937 rng(5);
  require(ef2_output::chainPairPaeMin(nullptr, 0, 0, {}, {}).empty(), "no chains");
  require(ef2_post::chainPairPaeMinParallel(nullptr, 300, 0, {}, {}).empty(), "no chains, parallel");
  require(ef2_output::chainPairPaeMin(nullptr, -1, 1, {}, {}).size() == 1, "negative n");
  require(ef2_post::computeChainPlddt({}, {}, {}, {}, -1).empty(), "negative nc chainPlddt");
  const float special[] = {NAN, -NAN, 0.f, -0.f, INFINITY, -INFINITY, 1e-45f, -1e-45f, FLT_MAX, 1.f};
  for (const int n : {0, 1, 3, 4, 7, 8, 9, 15, 16, 31, 32, 33, 40, 63, 64, 65, 257, 1000}) {
    std::vector<float> pae((size_t)n * n);
    std::vector<int> chain(n);
    std::vector<char> frame(n);
    for (int kind = 0; kind < 5; ++kind) {
      for (auto& x : pae) {
        const unsigned r = rng();
        if (kind == 0) x = (float)(r >> 8) / 524288.f;                                       // an ordinary PAE
        else if (kind == 1) x = r % 50 ? (float)(r >> 8) / 524288.f : special[rng() % 10];
        else if (kind == 2) x = r & 1 ? 0.f : -0.f;
        else if (kind == 3) x = r % 400 ? (r % 3 ? 2.f : NAN) : (r >> 20 & 1 ? 0.f : -0.f);  // rare zeros: the order is between rows
        else x = NAN;
      }
      for (const int run : {1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 100, 1 << 20}) {
        if (run > n && run != 1 << 20) continue;
        const int nc = run > n ? 1 : 3;
        for (int i = 0; i < n; ++i) chain[i] = (i / run) % nc;
        for (int f = 0; f < 3; ++f) {
          for (int i = 0; i < n; ++i) frame[i] = f == 0 ? 0 : f == 1 ? 1 : i % 7 != 4 && chain[i] != 1;
          checkMin(pae, n, nc, chain, frame);
        }
      }
    }
  }
  // Two zeros of opposite sign at every pair of columns, in one row: the first one's sign
  for (int n = 1; n <= 72; n += n < 40 ? 1 : 8) {
    std::vector<float> pae((size_t)n * n, 3.f);
    const std::vector<int> chain(n, 0);
    std::vector<char> frame(n, 0);
    frame[0] = 1;
    for (int p = 0; p < n; ++p) for (int q = p; q < n; ++q) for (const float z : {0.f, -0.f}) {
      pae[q] = -z; pae[p] = z;
      const auto got = ef2_output::chainPairPaeMin(pae.data(), n, 1, chain, frame);
      require(got[0] == 0 && std::signbit(got[0]) == std::signbit(z), "the first zero's sign", n, p, q);
      pae[p] = pae[q] = 3.f;
    }
  }
  // ... and in two rows, which may be two threads'
  const int n = 300;
  std::vector<float> pae((size_t)n * n, 3.f);
  const std::vector<int> chain(n, 0);
  const std::vector<char> frame(n, 1);
  for (int p = 0; p < n; p += 23) for (int q = p + 1; q < n; q += 31) for (const float z : {0.f, -0.f}) {
    float& a = pae[(size_t)p * n + 290]; float& b = pae[(size_t)q * n + 3];
    a = z; b = -z;
    for (const int parts : {0, 2, 5, 8}) {
      const auto got = ef2_post::chainPairPaeMinParallel(pae.data(), n, 1, chain, frame, parts);
      require(got[0] == 0 && std::signbit(got[0]) == std::signbit(z), "the first row's zero", p, q, parts);
    }
    a = b = 3.f;
  }
  // A chain a token: each part's table would outweigh its rows
  std::vector<int> own(n);
  for (int i = 0; i < n; ++i) own[i] = i;
  checkMin(pae, n, n, own, frame);
}

// ---- the numbers ----

NOINLINE static void checkNumber(double v) {
  for (const int digits : {2, 4}) {
    std::string got = "x";
    if (digits == 2) ef2_post::appendFixed2(got, v); else ef2_post::appendFixed4(got, v);
    char want[400] = "xnull";
    if (std::isfinite(v)) std::snprintf(want, sizeof want, "x%.*f", digits, v);
    ++checks;
    if (got != want) {
      std::fprintf(stderr, "FAIL %a to %d digits: %s, fprintf has %s\n", v, digits, got.c_str() + 1, want + 1);
      std::exit(1);
    }
  }
}

static const double kNumbers[] = {0., -0., 0.00001, -0.00001, 0.005, 0.015, 0.025, 0.00005, 0.00015, 0.00025, 0.125, 0.375, 0.5, 1.,
  0.03125, 0.99995, 0.999949999, 0.99999, 9.995, 99.99, 99.995, 99.99999, 100., 100.005, 1e5, 123456.78905, 999999.99, 999999.995,
  999999.99995, 1e6, 1000000.005, 4294967.295, 4294967.296, 1e7, 1e15, 1e22, 1e300, DBL_MAX, DBL_MIN, 4.9e-324, NAN, INFINITY};

static const int kModes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};

static void testNumbers() {
  std::mt19937_64 rng(9);
  std::vector<double> values;
  for (const double v : kNumbers) values.push_back(v);
  for (int k = 0; k < 4000; ++k) {                  // every half of the last place, and its neighbours
    for (const double unit : {200., 20000.}) {
      const double v = (2. * k + 1) / unit;
      values.insert(values.end(), {v, std::nextafter(v, 0.), std::nextafter(v, 1e9), (double)(float)v, v + 1e-9, v - 1e-9, v + 999000});
    }
  }
  for (int k = 0; k < 100000; ++k) {
    const double u = (double)(rng() >> 11) / 9007199254740992.;
    values.insert(values.end(), {u, 100 * u, (double)(100.f * (float)u), 1e5 + 9.9e6 * u, std::ldexp(u, (int)(rng() % 60) - 30)});
  }
  for (const int mode : kModes) {
    require(!std::fesetround(mode), "fesetround");
    for (const double v : values) { checkNumber(v); checkNumber(-v); }
    std::fesetround(FE_TONEAREST);
  }
  for (const int v : {0, 1, -1, 9, 10, -10, 99, 100, 12345, INT_MAX, INT_MIN, INT_MIN + 1}) {
    std::string got;
    ef2_post::appendInt(got, v);
    require(got == std::to_string(v), "appendInt", v);
  }
}

// ---- the files ----

static Job makeJob(std::mt19937& rng, int T, int nc, int run, bool odd) {
  Job j;
  j.T = T; j.nc = nc;
  const int nNumbers = (int)(sizeof kNumbers / sizeof *kNumbers);
  auto value = [&](double top) {
    if (odd && rng() % 3 == 0) { const double v = kNumbers[rng() % nNumbers]; return rng() & 1 ? v : -v; }
    return top * rng() / 4294967296.;
  };
  auto narrow = [](double v) { return std::isfinite(v) && std::fabs(v) > FLT_MAX ? FLT_MAX : (float)v; };
  for (int t = 0; t < T; ++t) {
    const int c = (t / run) % nc;
    j.chainOf.push_back(c);
    j.asym.push_back(c + 2);                        // (the first id is no special one)
    j.res.push_back(t % 977);
    j.plddtToken.push_back(odd && t % 11 == 0 ? 1.f : narrow(value(1)));
    for (int a = 0; a < 8; ++a) {
      j.atomToken.push_back(t);
      j.plddtAtom.push_back((float)(rng() / 4294967296.));
      j.atomMask.push_back(c == 1 && odd ? 0.f : rng() % 9 ? 1.f : 0.f);
    }
  }
  for (int a = 0; a < nc; ++a) { j.chainPtm.push_back(value(1)); j.chainIptm.push_back(value(1)); }
  for (int a = 0; a < nc * nc; ++a) { j.pair.push_back(value(1)); j.paeMin.push_back(value(32)); }
  j.ptm = value(1); j.iptm = value(1); j.meanPlddt = value(1);
  return j;
}

static void checkFiles(const Job& j) {
  for (const int mode : kModes) {
    require(!std::fesetround(mode), "fesetround");
    const std::string tailWant = printed([&](FILE* f) { oldTail(f, j); }), tail = newTail(j);
    const std::string summaryWant = printed([&](FILE* f) { oldSummary(f, j, j.paeMin); }), summary = newSummary(j, j.paeMin);
    std::fesetround(FE_TONEAREST);
    require(tail == tailWant, "buildConfidencesTail", j.T, j.nc, mode);
    require(summary == summaryWant, "buildSummaryJson", j.T, j.nc, mode);
  }
}

static void testFiles() {
  std::mt19937 rng(17);
  for (const bool odd : {false, true}) for (const int T : {1, 2, 7, 60, 403}) for (const int nc : {1, 2, 3, 30}) for (const int run : {1, 20, 200}) {
    Job j = makeJob(rng, T, nc, run, odd);
    checkFiles(j);
    for (int t = 0; t < T; ++t) j.number.push_back(t % 5 ? t + 101 : -t);
    j.plddtAtom.pop_back();                         // no chain_plddt
    checkFiles(j);
  }
  Job j = makeJob(rng, 40, 1, 20, false);           // one chain in the layout, two ids in asym: ipTM is printed
  j.asym.back() = -1;
  require(j.chains(), "two ids");
  checkFiles(j);
  for (const double v : kNumbers) {
    j = makeJob(rng, 9, 2, 5, false);
    j.ptm = v; j.iptm = -v; j.meanPlddt = v / 100;
    j.pair.assign(4, v); j.chainPtm.assign(2, -v);
    checkFiles(j);
  }
  const std::string none = newTail(Job());
  require(none == ",\n \"token_plddts\": [],\n \"token_chain_ids\": [],\n \"token_res_ids\": []}\n", "no tokens");
  require(newSummary(Job(), {}) == printed([](FILE* f) { oldSummary(f, Job(), {}); }), "no chains' summary");
}

// ---- the clock ----

template <class Fn>
static double microseconds(Fn&& fn) {
  const auto t0 = std::chrono::steady_clock::now();
  fn();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static void bench() {
  FILE* null = std::fopen("/dev/null", "w");
  require(null != nullptr, "/dev/null");
  std::mt19937 rng(3);
  std::printf("avx2 %d; median of 7 ABBA rounds, us\n%6s %7s %-10s %10s %10s %8s\n", (int)ef2_output::haveAvx2(), "T", "chains", "", "old", "new", "ratio");
  for (const int T : {400, 1000, 2000}) for (const int nc : {1, 4}) {
    const Job j = makeJob(rng, T, nc, (T + nc - 1) / nc, false);
    std::vector<float> pae((size_t)T * T);
    for (auto& x : pae) x = 0.25f + (float)(rng() >> 8) / 524288.f;
    const std::vector<char> frame(T, 1);
    std::vector<double> mn;
    auto oldMin = [&] { mn = oldPaeMin(pae.data(), T, nc, j.chainOf, frame); };
    auto oneMin = [&] { mn = ef2_output::chainPairPaeMin(pae.data(), T, nc, j.chainOf, frame); };
    auto newMin = [&] { mn = ef2_post::chainPairPaeMinParallel(pae.data(), T, nc, j.chainOf, frame); };
    auto oldT = [&] { oldTail(null, j); };
    auto newT = [&] { const std::string s = newTail(j); std::fwrite(s.data(), 1, s.size(), null); };
    auto oldS = [&] { oldSummary(null, j, mn); };
    auto newS = [&] { const std::string s = newSummary(j, mn); std::fwrite(s.data(), 1, s.size(), null); };
    auto row = [&](const char* name, auto&& a, auto&& b) {
      a(); b();
      std::vector<double> ta, tb;
      for (int round = 0; round < 7; ++round) {
        ta.push_back(microseconds(a)); tb.push_back(microseconds(b));
        tb.push_back(microseconds(b)); ta.push_back(microseconds(a));
      }
      const double x = median(ta), y = median(tb);
      std::printf("%6d %7d %-10s %10.1f %10.1f %7.1fx\n", T, nc, name, x, y, x / y);
    };
    row("min, one", oldMin, oneMin);
    row("min", oldMin, newMin);
    row("tail", oldT, newT);
    row("summary", oldS, newS);
    row("all", [&] { oldT(); oldMin(); oldS(); }, [&] { newT(); newMin(); newS(); });
  }
  std::fclose(null);
}

int main(int argc, char** argv) {
  testMin();
  testNumbers();
  testFiles();
  std::printf("PASS ef2 test_post_perf_parity: %ld checks, avx2 %d\n", checks, (int)ef2_output::haveAvx2());
  if (argc > 1 && !std::strcmp(argv[1], "--bench")) bench();
}
