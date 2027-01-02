// The text of ESMFold2's confidence files and the chain-pair PAE minimum across threads (confidence.cuh's writeConfidences).
// Host code only, so ef2/test_post_perf_parity.cpp compiles it with g++ and holds it to the fprintf it replaced, byte for byte.
#pragma once
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "pae_min.cuh"
#include "../../af3/src/matrixjson.cuh"

// 0: writeConfidences prints each number with fprintf, and the PAE minimum is one thread's scalar loop
#ifndef LF_EF2_FAST_POST
#define LF_EF2_FAST_POST 1
#endif

namespace ef2_post {

// ef2_output::chainPairPaeMin with its rows cut across the host pool. Each part owns consecutive rows and the parts are
// merged in row order, so of two equal zeros the first row's sign stays, as in one pass.
// partsOverride: 0 chooses by size, 1 is the single pass.
inline std::vector<double> chainPairPaeMinParallel(const float* pae, int n, int nc, const std::vector<int>& chain,
                                                   const std::vector<char>& frame, int partsOverride = 0) {
  if (n < 256 || nc <= 0 || partsOverride == 1) return ef2_output::chainPairPaeMin(pae, n, nc, chain, frame);
  const size_t cells = (size_t)nc * nc, work = (size_t)n * n;
  const std::vector<int> ends = ef2_output::chainRunEnds(chain, n);
  const bool avx2 = ef2_output::haveAvx2();
  int parts = partsOverride;
  if (parts <= 0) {
    // Waking the pool is ~100 us. With AVX2 1,000 tokens in few runs are 50 us in one pass, and 2,000, past the cache, 1,400 us;
    // the scalar loops take ~300 us for 1,000.
    const bool wide = avx2 && ends.size() * 4 <= (size_t)n;
    parts = matrixjson::hostThreads(work, (size_t)1 << (wide ? 20 : 18));
    parts = (int)std::min((size_t)parts, std::max<size_t>(1, work / (4 * cells)));   // (many chains: a part's table costs more than its rows)
  }
  parts = std::min(parts, n);
  if (parts <= 1) return ef2_output::chainPairPaeMin(pae, n, nc, chain, frame);
  const size_t stride = (cells + 15) / 8 * 8;      // (a cache line or more between two parts' cells)
  std::vector<double> part(stride * parts, INFINITY);
  matrixjson::forRanges(n, parts, [&](int k, int i0, int i1) {
    ef2_output::chainPairPaeMinRange(pae, n, nc, chain.data(), frame.data(), ends, i0, i1, part.data() + stride * k, avx2);
  });
  std::vector<double> out(part.begin(), part.begin() + (std::ptrdiff_t)cells);
  for (int k = 1; k < parts; ++k) {
    const double* p = part.data() + stride * k;
    for (size_t q = 0; q < cells; ++q) out[q] = std::min(out[q], p[q]);
  }
  return out;
}

inline char* writeUIntRev(char* p, uint64_t v) {
  do { *--p = (char)('0' + v % 10); v /= 10; } while (v);
  return p;
}

inline void appendInt(std::string& out, int v) {
  char buf[16];
  char* const end = buf + sizeof buf;
  char* p = writeUIntRev(end, v < 0 ? (uint64_t)(-(int64_t)v) : (uint64_t)v);
  if (v < 0) *--p = '-';
  out.append(p, (size_t)(end - p));
}

inline bool roundsToNearest() { return std::fegetround() == FE_TONEAREST; }

// fprintf's "%.2f" or "%.4f" (digits: 2 or 4), and null for what is not finite. The product with the scale is within 1e-6 of
// exact below 1e6, so away from a half the integer is the one fprintf rounds to. Near a half, from 1e6 up, and where
// nearest is false (the thread's rounding mode, which fprintf follows), snprintf prints it.
inline void appendFixed(std::string& out, double v, int digits, bool nearest) {
  if (!std::isfinite(v)) { out += "null"; return; }
  if (nearest && std::fabs(v) < 1e6) {
    const uint64_t unit = digits == 2 ? 100 : 10000;
    const double scaled = std::fabs(v) * (double)unit;
    const uint64_t whole = (uint64_t)scaled;
    const double rem = scaled - (double)whole;
    if (std::fabs(rem - 0.5) > 1e-5) {
      const uint64_t q = whole + (rem > 0.5 ? 1 : 0);
      char buf[32];
      char* const end = buf + sizeof buf;
      char* p = end;
      uint64_t frac = q % unit;
      for (int d = 0; d < digits; ++d) { *--p = (char)('0' + frac % 10); frac /= 10; }
      *--p = '.';
      p = writeUIntRev(p, q / unit);
      if (std::signbit(v)) *--p = '-';
      out.append(p, (size_t)(end - p));
      return;
    }
  }
  char buf[352];                                   // (the largest double has 309 digits before the point)
  const int len = std::snprintf(buf, sizeof buf, "%.*f", digits, v);
  if (len > 0) out.append(buf, std::min((size_t)len, sizeof buf - 1));
}
inline void appendFixed2(std::string& out, double v) { appendFixed(out, v, 2, roundsToNearest()); }
inline void appendFixed4(std::string& out, double v) { appendFixed(out, v, 4, roundsToNearest()); }

// <stem>_confidences.json after its matrices: token_plddts, token_chain_ids, token_res_ids and the closing brace.
// chainIdFn(asym - first + 1) is a chain's label, asked for once a chain. number: the residue numbers, or empty for res + 1.
template <class ChainIdFn>
inline std::string buildConfidencesTail(int n, const std::vector<float>& plddtToken, const std::vector<int>& asym, int first,
                                        const std::vector<int>& res, const std::vector<int>& number, ChainIdFn&& chainIdFn) {
  const bool nearest = roundsToNearest();
  std::string out;
  out.reserve((size_t)std::max(n, 0) * 24 + 128);
  out += ",\n \"token_plddts\": [";
  for (int i = 0; i < n; ++i) {
    if (i) out += ", ";
    appendFixed(out, 100.f * plddtToken[i], 2, nearest);
  }
  out += "],\n \"token_chain_ids\": [";
  std::unordered_map<int, std::string> labels;     // (quoted)
  const std::string* label = nullptr;
  for (int i = 0; i < n; ++i) {
    if (i) out += ", ";
    if (!i || asym[i] != asym[i - 1]) {
      std::string& s = labels[asym[i]];
      if (s.empty()) { s += '"'; s += std::string(chainIdFn(asym[i] - first + 1)).c_str(); s += '"'; }
      label = &s;
    }
    out += *label;
  }
  out += "],\n \"token_res_ids\": [";
  for (int i = 0; i < n; ++i) {
    if (i) out += ", ";
    appendInt(out, number.empty() ? res[i] + 1 : number[i]);
  }
  out += "]}\n";
  return out;
}

// A chain's mean atom pLDDT (0 to 100), NaN for one with no atom.
inline std::vector<double> computeChainPlddt(const std::vector<int>& atomToken, const std::vector<float>& plddtAtom,
                                             const std::vector<float>& atomMask, const std::vector<int>& chainOf, int nc) {
  if (nc <= 0) return {};
  std::vector<double> sum(nc, 0), cnt(nc, 0), plddt(nc, NAN);
  for (size_t a = 0; a < atomToken.size(); ++a) {
    const int c = chainOf[atomToken[a]];
    sum[c] += 100.0 * plddtAtom[a] * atomMask[a]; cnt[c] += atomMask[a];
  }
  for (int c = 0; c < nc; ++c) if (cnt[c] > 0) plddt[c] = sum[c] / cnt[c];
  return plddt;
}

struct Summary {
  int nc;
  const std::vector<double>&chainPtm, &chainIptm, &pairIptm, &pairPaeMin;
  bool hasChainPlddt;                              // false: no chain_plddt field
  const std::vector<double>& chainPlddt;
  double ptm;
  bool chains;                                     // false: one chain, whose ipTM is null
  double iptm, meanPlddt;
};

// The whole of <stem>_summary_confidences.json.
inline std::string buildSummaryJson(const Summary& s) {
  const bool nearest = roundsToNearest();
  const size_t nc = s.nc > 0 ? (size_t)s.nc : 0;
  std::string out;
  out.reserve((nc * nc * 2 + nc * 3) * 10 + 256);
  auto values = [&](const double* v, size_t n) {
    out += '[';
    for (size_t a = 0; a < n; ++a) { if (a) out += ", "; appendFixed(out, v[a], 4, nearest); }
    out += ']';
  };
  auto list = [&](const char* key, const std::vector<double>& v) { out += key; values(v.data(), v.size()); out += ", "; };
  auto square = [&](const char* key, const std::vector<double>& v) {
    out += key;
    out += '[';
    for (int a = 0; a < s.nc; ++a) { if (a) out += ", "; values(v.data() + (size_t)a * s.nc, (size_t)s.nc); }
    out += "], ";
  };
  out += '{';
  list("\"chain_ptm\": ", s.chainPtm);
  if (s.nc > 1) list("\"chain_iptm\": ", s.chainIptm);
  square("\"chain_pair_iptm\": ", s.pairIptm);
  square("\"chain_pair_pae_min\": ", s.pairPaeMin);
  if (s.hasChainPlddt) list("\"chain_plddt\": ", s.chainPlddt);
  out += "\"ptm\": ";
  appendFixed(out, s.ptm, 4, nearest);
  out += ", \"iptm\": ";
  if (s.chains) appendFixed(out, s.iptm, 4, nearest);
  else out += "null";
  out += ", \"mean_plddt\": ";
  appendFixed(out, 100.0 * s.meanPlddt, 2, nearest);
  out += "}\n";
  return out;
}

}  // namespace ef2_post
