// MSA Pairformer's input: an A3M read, filtered and subsampled to the model's depth, tokenised. Host C++, no CUDA.
//
// The reference (MSA_Pairformer.dataset.MSA) removes insertions (lowercase, '.', '*'), keeps the query first, then
// subsamples with hhfilter -id 90 -diff N -cov 70 -qid 30 -qsc -20 and greedily to N by the mean Hamming distance
// to the rows already chosen. Here filterRows adapts msa-tools' coverage and query identity filter
// (github.com/sokrypton/msa-tools) with inclusive thresholds. The greedy stage is the reference's own
// (msap.cu, greedyRows on the device).
#pragma once
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

struct Alignment {
  std::vector<std::string> rows;      // insertions removed, every row the query's length
  std::vector<int> chainBreaks;       // the residue each chain after the first starts at (an A3M's '#' header)
};
// the reference's tokens (aa2tok_d): 20 amino acids, X B Z U O, '-'; anything else reads as X
inline int msapToken(char c) {
  static const char* A = "ARNDCEQGHILKMFPSTWYVXBZUO-";
  const char* p = strchr(A, c);
  return p && c ? (int)(p - A) : 20;
}
inline Alignment readA3m(const std::string& path) {
  std::ifstream in(path);
  if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
  Alignment a; std::string line, cur; bool inRecord = false, sawHeader = false;
  std::vector<int> lens, cards;
  auto flush = [&]() {
    if (!inRecord) return;
    if (!a.rows.empty() && cur.size() != a.rows[0].size()) {
      fprintf(stderr, "%s: row %zu is %zu columns against the query's %zu\n", path.c_str(), a.rows.size(), cur.size(), a.rows[0].size());
      lfExit(1);
    }
    a.rows.push_back(cur); cur.clear();
  };
  while (std::getline(in, line)) {
    line.erase(std::remove(line.begin(), line.end(), '\0'), line.end());     // (MMseqs2 ends an alignment with a NUL)
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line[0] == '#') {               // ColabFold's paired header: "#len1,len2[\t ]card1,card2"
      if (a.rows.empty() && !inRecord && !sawHeader) {
        sawHeader = true;
        auto parsePosList = [](const char*& p, std::vector<int>& out) -> bool {
          out.clear();
          for (;;) {
            if (*p < '0' || *p > '9') return false;
            errno = 0;
            char* end = nullptr;
            long val = strtol(p, &end, 10);
            if (end == p || errno == ERANGE || val <= 0 || val > INT_MAX) return false;
            out.push_back((int)val);
            p = end;
            if (*p == ',') { ++p; continue; }
            return *p == '\0' || *p == ' ' || *p == '\t';
          }
        };
        const char* p = line.c_str() + 1;
        bool ok = parsePosList(p, lens);
        if (ok) {
          while (*p == ' ' || *p == '\t') ++p;
          if (*p) {
            ok = parsePosList(p, cards) && cards.size() == lens.size();
            while (ok && (*p == ' ' || *p == '\t')) ++p;
            if (*p) ok = false;
          }
        }
        if (!ok) { lens.clear(); cards.clear(); }
      }
      continue;
    }
    if (line[0] == '>') { flush(); inRecord = true; continue; }
    if (!inRecord) continue;
    for (char c : line)
      if (!(c >= 'a' && c <= 'z') && c != '.' && c != '*' && !std::isspace((unsigned char)c))
        cur.push_back((char)toupper((unsigned char)c));
  }
  flush();
  if (a.rows.empty() || a.rows[0].empty()) { fprintf(stderr, "%s holds no non-empty query sequence\n", path.c_str()); lfExit(1); }
  // Where each chain after the first starts. ColabFold's own rows hold every distinct chain once whatever the header's copies
  // say (msa_to_str); an alignment written out copy by copy is told by its length
  const size_t L = a.rows[0].size();
  if (!lens.empty()) {
    auto checkedAdd = [](size_t& acc, size_t v) {
      if (v > std::numeric_limits<size_t>::max() - acc) return false;
      acc += v;
      return true;
    };
    auto checkedMul = [](size_t x, size_t y, size_t& out) {
      if (x != 0 && y > std::numeric_limits<size_t>::max() / x) return false;
      out = x * y;
      return true;
    };
    size_t singleSum = 0, whole = 0;
    bool singleOk = true, wholeOk = !cards.empty();
    for (size_t i = 0; i < lens.size(); ++i) {
      const size_t len = (size_t)lens[i];
      singleOk = singleOk && checkedAdd(singleSum, len);
      if (wholeOk) {
        size_t prod = 0;
        wholeOk = checkedMul(len, (size_t)cards[i], prod) && checkedAdd(whole, prod);
      }
    }
    const bool copied = wholeOk && whole == L;
    const bool distinct = singleOk && singleSum == L;
    if (copied || distinct) {
      size_t at = 0;
      for (size_t i = 0; i < lens.size(); ++i) {
        const int reps = copied ? cards[i] : 1;
        for (int k = 0; k < reps; ++k) {
          if (at > 0 && at < L && at <= (size_t)INT_MAX) a.chainBreaks.push_back((int)at);
          at += (size_t)lens[i];
        }
      }
    }
  }
  return a;
}

// Borrow the decimal digits from argv or a literal for exact comparisons at the cutoff.
struct RowPercent {
  const char* text;
  int64_t whole = 0;
  const char* fraction;

  explicit RowPercent(const char* value) : text(value) {
    const char* start = *value == '+' ? value + 1 : value;
    const char* p = start;
    while (*p >= '0' && *p <= '9' && whole <= 100) whole = 10 * whole + (*p++ - '0');
    fraction = *p == '.' ? p + 1 : p;
    const size_t n = strspn(fraction, "0123456789");
    if ((p == start && !n) || fraction[n] || whole > 100 || (whole == 100 && strspn(fraction, "0") != n)) {
      fprintf(stderr, "--cov and --qid take decimal percentages from 0 to 100, got '%s'\n", value);
      lfExit(1);
    }
  }

  bool accepts(int count, int total) const {
    int64_t margin = 100LL * count - whole * total;
    // Extend the cross product one digit at a time. Only a margin in [0, total) can still change sign,
    // so the intermediate stays bounded even for a long decimal.
    for (const char* p = fraction; *p && margin >= 0 && margin < total; ++p)
      margin = 10 * margin - int64_t(*p - '0') * total;
    return margin >= 0;
  }
};

// The rows the greedy stage chooses from: coverage of the query's columns and identity to the query over the row's own
// residues (a query gap a difference), the query always first. The authors' notebook
// (MSA_Pairformer_with_MMseqs2.ipynb) defaults to 70 and 15, the README's example to 70 and 30. hhfilter's -id 90 and
// -diff are left out: measured with the reference model on 5CAJ, 1TIM and 5K9P (Cb contacts, top-L long range against
// the crystal) the reference's subsample reads 0.885 / 0.891 / 0.853 and this one with the greedy stage after it
// 0.858 / 0.895 / 0.813 before exact thresholding, where the alignment's first 512 rows read 0.724 / 0.781 / 0.240 - the
// greedy stage does the selecting, and a redundancy cut before it is quadratic in the depth (10,836 rows of 1TIM's
// 16,469 kept, 134 s in numpy)
inline std::vector<int> filterRows(const std::vector<std::string>& rows, RowPercent cov, RowPercent qid) {
  const int n = (int)rows.size(), L = (int)rows[0].size();
  const std::string& q = rows[0];
  std::vector<int> keep{0};
  for (int k = 1; k < n; ++k) {
    const std::string& s = rows[k];
    int nongap = 0, same = 0;
    for (int i = 0; i < L; ++i) {
      if (s[i] == '-') continue;
      ++nongap; same += s[i] == q[i];
    }
    if (!cov.accepts(nongap, L) || !qid.accepts(same, std::max(nongap, 1))) continue;
    keep.push_back(k);
  }
  return keep;
}
