// Standalone host parity test + 7-round interleaved ABBA benchmark for mfold/src/contacts_io.h:
//   - rankContactPairs (radix sort) against the std::sort it replaced: the same pairs in the same order.
//   - std::to_chars(general, 6) against snprintf("%.6g") on 10,000,000 random floats, ties and boundaries.
//   - writeContactsJson against the snprintf writer it replaced: the same bytes, in all four rounding modes.
//
// Build & run:
//   g++ -std=c++17 -O3 -ffp-contract=off -frounding-math -Wall -Wextra -Werror -pthread -I. -Imfold/src mfold/test_contacts_io_perf_parity.cpp -o /tmp/test_contacts_io && /tmp/test_contacts_io [--bench]
#include "contacts_io.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <pthread.h>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

// The ranking and the writer as they were before the radix sort and std::to_chars, verbatim.
namespace frozen {

inline bool isFiniteFloat(float v) {
  static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559,
                "IEEE-754 32-bit float required");
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

inline std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s) {
    switch (ch) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04X", (unsigned)ch);
          out += buf;
        } else {
          out += (char)ch;
        }
    }
  }
  return out;
}

namespace contacts_detail {

inline std::uint32_t contactScoreSortKey(float v) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u) return 0xffffffffu;
  if (bits == 0x80000000u) bits = 0u;  // canonicalize -0.0f to +0.0f
  if ((bits & 0x80000000u) == 0u) return 0x7f7fffffu - bits;
  return bits;
}

struct RankedEntry {
  std::uint32_t key;
  int i;
  int j;
};

inline bool rankedEntryBefore(const RankedEntry& a, const RankedEntry& b) noexcept {
  if (a.key != b.key) return a.key < b.key;
  if (a.i != b.i) return a.i < b.i;
  return a.j < b.j;
}

inline void appendUInt(std::string& out, std::uint64_t v) {
  char buf[24];
  char* end = buf + sizeof(buf);
  char* p = end;
  do {
    *--p = (char)('0' + (v % 10ULL));
    v /= 10ULL;
  } while (v != 0ULL);
  out.append(p, (std::size_t)(end - p));
}

}  // namespace contacts_detail

inline std::vector<std::pair<int, int>> rankContactPairs(const std::vector<float>& score, int L, int minSep, int top) {
  std::vector<std::pair<int, int>> pairs;
  if (L <= 0 || minSep < 1 || minSep >= L) return pairs;
  const std::size_t nRes = (std::size_t)L;
  if (nRes > std::numeric_limits<std::size_t>::max() / nRes || score.size() < nRes * nRes) return pairs;
  const std::size_t span = (std::size_t)(L - minSep);
  const std::size_t total = span * (span + 1) / 2;
  // For a full ranking, use the return vector as temporary (key, row-major pair).
  // Both indices fit in 15 bits at the program's 2,000-residue limit.
  if (L <= 32768 && (top <= 0 || (std::size_t)top >= total)) {
    pairs.reserve(total);
    for (int i = 0; i < L - minSep; ++i) {
      const float* row = score.data() + (std::size_t)i * nRes;
      for (int j = i + minSep; j < L; ++j) {
        const auto key = contacts_detail::contactScoreSortKey(row[j]);
        pairs.emplace_back((int)((std::int64_t)key - 2147483648LL), (i << 15) | j);
      }
    }
    std::sort(pairs.begin(), pairs.end());
    for (auto& p : pairs) p = {p.second >> 15, p.second & 32767};
    return pairs;
  }
  std::vector<contacts_detail::RankedEntry> entries;
  entries.reserve(total);
  for (int i = 0; i < L - minSep; ++i) {
    const float* row = score.data() + (std::size_t)i * nRes;
    for (int j = i + minSep; j < L; ++j) {
      entries.push_back({contacts_detail::contactScoreSortKey(row[j]), i, j});
    }
  }
  std::size_t outCount = entries.size();
  if (top > 0 && (std::size_t)top < entries.size()) {
    outCount = (std::size_t)top;
    std::nth_element(entries.begin(), entries.begin() + (std::ptrdiff_t)outCount, entries.end(),
                     contacts_detail::rankedEntryBefore);
    std::sort(entries.begin(), entries.begin() + (std::ptrdiff_t)outCount,
              contacts_detail::rankedEntryBefore);
  } else {
    std::sort(entries.begin(), entries.end(), contacts_detail::rankedEntryBefore);
  }
  pairs.reserve(outCount);
  for (std::size_t k = 0; k < outCount; ++k) {
    pairs.push_back({entries[k].i, entries[k].j});
  }
  return pairs;
}

// Returns false immediately on any stream write failure (leaving ferror(f) set).
inline bool writeContactsJson(FILE* f, const std::string& entryId, int L, int minSep, int ensemble,
                              const std::vector<std::pair<int, int>>& pairs, const std::vector<float>& score) {
  if (!f) throw std::invalid_argument("writeContactsJson: null FILE*");
  if (L < 0) throw std::invalid_argument("writeContactsJson: negative L");
  const std::size_t nRes = (std::size_t)L;
  if (!pairs.empty() && nRes > 0 && nRes > std::numeric_limits<std::size_t>::max() / nRes)
    throw std::out_of_range("writeContactsJson: L*L overflows size_t");
  for (const auto& p : pairs) {
    if (p.first < 0 || p.second < 0 || p.first >= L || p.second >= L ||
        (std::size_t)p.first * nRes + (std::size_t)p.second >= score.size())
      throw std::out_of_range("writeContactsJson: pair index out of bounds for L/score");
  }
  const std::string escaped = jsonEscape(entryId);
  constexpr std::size_t kFlushBytes = 65536;
  std::string buf;
  buf.reserve(std::min<std::size_t>(kFlushBytes + 1024, escaped.size() + 128 + pairs.size() * 24));
  auto flushBuf = [&]() -> bool {
    if (buf.empty()) return true;
    const std::size_t n = std::fwrite(buf.data(), 1, buf.size(), f);
    const bool ok = (n == buf.size());
    buf.clear();
    return ok;
  };

  {
    char hdr[160];
    buf += "{\"entry_id\": \"";
    buf += escaped;
    const int n = std::snprintf(hdr, sizeof hdr,
                                "\", \"n_residues\": %d, \"min_seq_separation\": %d, \"method\": \"pairwise\",\n"
                                " \"n_ensemble\": %d, \"pairs\": [",
                                L, minSep, ensemble);
    if (n < 0 || (std::size_t)n >= sizeof(hdr)) return false;
    buf.append(hdr, (std::size_t)n);
    if (buf.size() >= kFlushBytes && !flushBuf()) return false;
  }

  for (std::size_t k = 0; k < pairs.size(); ++k) {
    if (k) buf.append(", ", 2);
    buf.push_back('[');
    contacts_detail::appendUInt(buf, (std::uint64_t)pairs[k].first + 1ULL);
    buf.append(", ", 2);
    contacts_detail::appendUInt(buf, (std::uint64_t)pairs[k].second + 1ULL);
    buf.push_back(']');
    if (buf.size() >= kFlushBytes && !flushBuf()) return false;
  }

  buf.append("],\n \"score\": [", 14);
  if (buf.size() >= kFlushBytes && !flushBuf()) return false;

  for (std::size_t k = 0; k < pairs.size(); ++k) {
    if (k) buf.append(", ", 2);
    const float v = score[(std::size_t)pairs[k].first * nRes + (std::size_t)pairs[k].second];
    if (isFiniteFloat(v)) {
      char num[32];
      const int n = std::snprintf(num, sizeof num, "%.6g", (double)v);
      if (n < 0 || (std::size_t)n >= sizeof(num)) return false;
      buf.append(num, (std::size_t)n);
    } else {
      buf.append("null", 4);
    }
    if (buf.size() >= kFlushBytes && !flushBuf()) return false;
  }

  buf.append("]}\n", 3);
  if (!flushBuf()) return false;
  return std::ferror(f) == 0;
}

}  // namespace frozen

namespace {

using Pairs = std::vector<std::pair<int, int>>;

#define REQUIRE(cond, ...)                                     \
  do {                                                         \
    if (!(cond)) {                                             \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                       \
      std::fputc('\n', stderr);                                \
      std::exit(1);                                            \
    }                                                          \
  } while (0)

float fromBits(std::uint32_t b) {
  float v = 0.0f;
  std::memcpy(&v, &b, sizeof v);
  return v;
}

std::uint32_t toBits(float v) {
  std::uint32_t b = 0;
  std::memcpy(&b, &v, sizeof b);
  return b;
}

std::string readAll(FILE* f) {
  REQUIRE(std::fflush(f) == 0, "fflush");
  std::rewind(f);
  std::string out;
  std::vector<char> buf(1 << 16);
  for (std::size_t n; (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;) out.append(buf.data(), n);
  return out;
}

template <class Write>
std::string written(Write write, const std::string& id, int L, int minSep, int ensemble, const Pairs& pairs,
                    const std::vector<float>& score) {
  FILE* f = std::tmpfile();
  REQUIRE(f, "tmpfile");
  const bool ok = write(f, id, L, minSep, ensemble, pairs, score);
  REQUIRE(ok, "writeContactsJson returned false");
  std::string out = readAll(f);
  std::fclose(f);
  return out;
}

std::string requireSameJson(const std::string& id, int L, const Pairs& pairs, const std::vector<float>& score,
                            const char* what) {
  const std::string want = written(frozen::writeContactsJson, id, L, 6, 4, pairs, score);
  const std::string got = written(mfold::writeContactsJson, id, L, 6, 4, pairs, score);
  if (got != want) {
    std::size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    const std::size_t from = at < 20 ? 0 : at - 20;
    REQUIRE(false, "%s: %zu pairs: json differs at byte %zu (%zu against %zu)\n got: %s\nwant: %s", what, pairs.size(),
            at, got.size(), want.size(), got.substr(from, 60).c_str(), want.substr(from, 60).c_str());
  }
  return got;
}

// ---- ranking

struct Pattern {
  const char* name;
  std::function<float(std::mt19937&, std::size_t idx, std::size_t n)> at;
};

std::vector<Pattern> patterns() {
  std::vector<Pattern> ps = {
      {"all equal", [](std::mt19937&, std::size_t, std::size_t) { return 0.25f; }},
      {"+-0", [](std::mt19937& r, std::size_t, std::size_t) { return fromBits((r() & 1u) << 31); }},
      {"NaN payloads",
       [](std::mt19937& r, std::size_t, std::size_t) {
         const std::uint32_t x = r();
         return fromBits((x & 0x80000000u) | 0x7f800000u | ((x & 0x007fffffu) | 1u));
       }},
      {"extremes",
       [](std::mt19937& r, std::size_t, std::size_t) {
         // +-Inf, quiet and signalling NaN, +-FLT_MAX, +-FLT_MIN, +-0, +-1
         static const std::uint32_t b[] = {0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffc12345u, 0x7f7fffffu,
                                           0xff7fffffu, 0x00800000u, 0x80800000u, 0u,          0x80000000u, 0x3f800000u,
                                           0xbf800000u};
         return fromBits(b[r() % (sizeof b / sizeof *b)]);
       }},
      {"4 values", [](std::mt19937& r, std::size_t, std::size_t) { return (float)(r() % 4) * 0.25f; }},
      {"ascending", [](std::mt19937&, std::size_t i, std::size_t n) { return (float)i / (float)n; }},
      {"descending", [](std::mt19937&, std::size_t i, std::size_t n) { return (float)(n - i) / (float)n; }},
      {"uniform", [](std::mt19937& r, std::size_t, std::size_t) { return (float)(r() >> 8) * 0x1p-24f; }},
      {"random bits", [](std::mt19937& r, std::size_t, std::size_t) { return fromBits(r()); }},
  };
#ifndef __FAST_MATH__
  ps.push_back({"subnormals", [](std::mt19937& r, std::size_t, std::size_t) {
                  const std::uint32_t x = r();
                  return (x & 6u) ? fromBits((x & 0x80000000u) | ((x >> 3) % 5u))
                                  : (x & 1u ? std::numeric_limits<float>::denorm_min()
                                            : -std::numeric_limits<float>::denorm_min());
                }});
#endif
  // Keys that differ in some bytes only: one, two and three passes, so the sorted records end in either buffer.
  // (Negative scores, whose key is their bits.)
  ps.push_back({"byte 0", [](std::mt19937& r, std::size_t, std::size_t) { return fromBits(0xbf000000u | (r() & 0xffu)); }});
  ps.push_back({"byte 2", [](std::mt19937& r, std::size_t, std::size_t) { return fromBits(0xbf000000u | (r() & 0x7f0000u)); }});
  ps.push_back({"byte 3", [](std::mt19937& r, std::size_t, std::size_t) { return fromBits(0x80000012u | (r() & 0x3f000000u)); }});
  ps.push_back({"bytes 0, 1", [](std::mt19937& r, std::size_t, std::size_t) { return fromBits(0xbf000000u | (r() & 0xffffu)); }});
  ps.push_back({"bytes 1, 3", [](std::mt19937& r, std::size_t, std::size_t) { return fromBits(0x80000000u | (r() & 0x3f00ff00u)); }});
  ps.push_back({"bytes 0-2", [](std::mt19937& r, std::size_t, std::size_t) { return fromBits(0xbf000000u | (r() & 0x7fffffu)); }});
  return ps;
}

void testRank() {
  std::mt19937 rng(20270102);
  std::size_t cases = 0;
  // (22, 23 and 24 at minSep 1 are 231, 253 and 276 pairs: both sides of the std::sort crossover)
  for (int L : {0, 1, 2, 5, 6, 7, 8, 16, 22, 23, 24, 31, 32, 64, 128, 257, 513, 1000}) {
    for (const Pattern& p : patterns()) {
      const std::size_t n = (std::size_t)L * (std::size_t)L;
      std::vector<float> score(n);
      for (std::size_t k = 0; k < n; ++k) score[k] = p.at(rng, k, n);
      for (int minSep : std::set<int>{1, 6, L - 1, L}) {
        const Pairs full = frozen::rankContactPairs(score, L, minSep, 0);
        const int total = (int)full.size();
        REQUIRE(mfold::rankContactPairs(score, L, minSep, 0) == full, "rank %s L=%d minSep=%d top=0", p.name, L, minSep);
        ++cases;
        for (int top : std::set<int>{-1, 1, total / 2, total - 1, total, total + 1}) {
          if (L > 257 && top != total && top != total / 2) continue;
          const bool keepsAll = top <= 0 || top >= total;
          const Pairs got = mfold::rankContactPairs(score, L, minSep, top);
          REQUIRE(got == (keepsAll ? full : frozen::rankContactPairs(score, L, minSep, top)),
                  "rank %s L=%d minSep=%d top=%d", p.name, L, minSep, top);
          if (!keepsAll)
            REQUIRE(got == Pairs(full.begin(), full.begin() + top), "rank %s L=%d minSep=%d top=%d: not a prefix", p.name,
                    L, minSep, top);
          ++cases;
        }
      }
    }
  }
  std::printf("rankContactPairs: %zu rankings as std::sort's\n", cases);
}

// ---- std::to_chars against snprintf

void addNeighbours(std::vector<float>& v, float x, int ulps) {
  const std::uint32_t b = toBits(x);
  for (int d = -ulps; d <= ulps; ++d) {
    const float y = fromBits(b + (std::uint32_t)d);
    if (!mfold::isFiniteFloat(y)) continue;
#ifdef __FAST_MATH__
    if ((toBits(y) & 0x7f800000u) == 0u && (toBits(y) & 0x007fffffu) != 0u) continue;
#endif
    v.push_back(y);
    v.push_back(fromBits(toBits(y) ^ 0x80000000u));
  }
}

std::vector<float> boundaryFloats() {
  std::vector<float> v = {0.0f, fromBits(0x80000000u)};
  for (float x : {std::numeric_limits<float>::min(), std::numeric_limits<float>::max(), 999999.0f, 999999.4f, 999999.5f,
                  999999.6f, 1000000.0f, 0.0001f, 0.00009999995f, 0.5f, 1.0f, 99999.95f, 9.999995f, 0.9999995f, 0.1f,
                  123456.5f, 1234565.0f, 100000.5f, 16777216.0f})
    addNeighbours(v, x, 2);
  for (int e = -38; e <= 38; ++e) {
    char s[16];
    std::snprintf(s, sizeof s, "1e%d", e);
    addNeighbours(v, std::strtof(s, nullptr), 2);
  }
#ifndef __FAST_MATH__
  addNeighbours(v, std::numeric_limits<float>::denorm_min() * 3.0f, 2);
  for (int s = 0; s < 23; ++s) addNeighbours(v, fromBits(1u << s), 0);
#endif
  for (std::uint32_t e = 1; e < 255; ++e) addNeighbours(v, fromBits(e << 23), 1);  // powers of two
  return v;
}

void testToChars() {
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  REQUIRE(std::fegetround() == FE_TONEAREST, "the test starts in FE_TONEAREST");
  std::size_t longest = 0;
  const auto same = [&](float v) {
    char a[32], b[32];
    const auto r = std::to_chars(a, a + sizeof a, (double)v, std::chars_format::general, 6);
    const int n = std::snprintf(b, sizeof b, "%.6g", (double)v);
    REQUIRE(r.ec == std::errc() && n > 0 && r.ptr - a == n && std::memcmp(a, b, (std::size_t)n) == 0,
            "to_chars of 0x%08x is %.*s, snprintf's %s", toBits(v), (int)(r.ptr - a), a, b);
    longest = std::max(longest, (std::size_t)n);
  };
  const std::vector<float> edges = boundaryFloats();
  for (float v : edges) same(v);
  // Every tie at the sixth digit with a half after it, and the seven-digit integers that end in 5.
  for (int k = 100000; k < 1000000; ++k) same((float)k + 0.5f);
  for (int k = 1000005; k < 10000000; k += 10) same((float)k);
  std::mt19937_64 rng(1337);
  std::size_t n = 0;
  while (n < 10000000) {
    const std::uint64_t x = rng();
    for (std::uint32_t b : {(std::uint32_t)x, (std::uint32_t)(x >> 32)}) {
      const float v = fromBits(b);
      if (!mfold::isFiniteFloat(v)) continue;
      same(v);
      ++n;
    }
  }
  for (int k = 0; k < 1000000; ++k) same((float)(rng() >> 40) * 0x1p-24f);  // probabilities
  REQUIRE(longest == 12 && longest <= mfold::contacts_detail::kToCharsMax,
          "the longest score is %zu bytes (kToCharsMax=%zu)", longest, mfold::contacts_detail::kToCharsMax);
  std::printf("to_chars(general, 6): %zu random floats, 1900000 ties, %zu boundaries and 1000000 in [0, 1) as snprintf's\n",
              n, edges.size());
#else
  std::puts("to_chars(general, 6): not in this library, so the writer uses snprintf");
#endif
}

// ---- the writer

void testJsonInMode(const char* mode, std::string* fingerprint) {
  std::mt19937 rng(7);
  const int L = 1100;
  const std::size_t n = (std::size_t)L * (std::size_t)L;
  const std::vector<float> edges = boundaryFloats();
  std::vector<float> score(n);
  for (std::size_t k = 0; k < n; ++k) {
    switch (rng() % 4) {
      case 0: score[k] = fromBits(rng()); break;                            // (NaN and Inf too)
      case 1: score[k] = edges[rng() % edges.size()]; break;
      case 2: score[k] = (float)(100000 + rng() % 900000) + 0.5f; break;    // ties
      default: score[k] = (float)(rng() >> 8) * 0x1p-24f;
    }
  }
  // 32767 and 32768 are both sides of the threads' threshold; 300000 is two waves of them.
  for (std::size_t size : {0, 1, 2, 100, 4096, 4097, 5000, 32767, 32768, 50000, 300000}) {
    if (size == 300000 && std::fegetround() != FE_TONEAREST) continue;
    Pairs pairs(size);
    for (auto& p : pairs) p = {(int)(rng() % (unsigned)L), (int)(rng() % (unsigned)L)};
    const std::string s = requireSameJson("seq \"1\"\n\x01", L, pairs, score, mode);
    if (size == 5000) *fingerprint = s;
  }
}

void testJson() {
  std::string nearest;
  testJsonInMode("FE_TONEAREST", &nearest);
  int modes = 1;
#ifndef __FAST_MATH__
  const std::pair<int, const char*> others[] = {
      {FE_DOWNWARD, "FE_DOWNWARD"}, {FE_UPWARD, "FE_UPWARD"}, {FE_TOWARDZERO, "FE_TOWARDZERO"}};
  for (const auto& m : others) {
    REQUIRE(std::fesetround(m.first) == 0, "fesetround %s", m.second);
    std::string directed;
    testJsonInMode(m.second, &directed);
    REQUIRE(std::fegetround() == m.first, "the writer changed the rounding mode");
    REQUIRE(std::fesetround(FE_TONEAREST) == 0, "fesetround FE_TONEAREST");
    REQUIRE(directed != nearest, "%s writes what FE_TONEAREST does, so this test shows nothing", m.second);
    ++modes;
  }
#endif

  // Indices of one to seven digits, and the longest scores beside each other: the longest text a chunk can hold.
  for (int L : {9, 10, 99, 100, 1000000, 1200000}) {
    std::vector<float> score((std::size_t)L, -std::numeric_limits<float>::max());
    Pairs pairs(40000);
    for (std::size_t k = 0; k < pairs.size(); ++k) pairs[k] = {0, L - 1 - (int)(k % (std::size_t)std::min(L, 3))};
    requireSameJson("digits", L, pairs, score, "digits");
  }

  // The ranked pairs themselves, as the program writes them.
  const int L = 300;
  std::vector<float> score((std::size_t)L * (std::size_t)L);
  std::mt19937 rng(5);
  for (float& v : score) v = (float)(rng() >> 8) * 0x1p-24f;
  requireSameJson("ranked", L, mfold::rankContactPairs(score, L, 6, 0), score, "ranked");

  // A locale whose decimal point is a comma keeps snprintf's text.
  const std::string old = std::setlocale(LC_NUMERIC, nullptr);
  const char* comma = nullptr;
  for (const char* name : {"de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8", "fr_FR.utf8"})
    if (!comma && std::setlocale(LC_NUMERIC, name)) comma = name;
  if (comma) {
    REQUIRE(!mfold::contacts_detail::contactsUseToChars(), "to_chars in %s", comma);
    requireSameJson("locale", L, mfold::rankContactPairs(score, L, 6, 0), score, comma);
    std::setlocale(LC_NUMERIC, old.c_str());
  }
  std::printf("writeContactsJson: the same bytes in %d rounding mode%s%s\n", modes, modes == 1 ? "" : "s",
              comma ? " and a comma locale" : " (no comma locale is installed: not tested)");
}

template <class E, class Fn>
void requireThrows(Fn fn, const char* message) {
  try {
    fn();
  } catch (const E& e) {
    REQUIRE(std::strcmp(e.what(), message) == 0, "threw \"%s\", not \"%s\"", e.what(), message);
    return;
  }
  REQUIRE(false, "did not throw \"%s\"", message);
}

void testErrors() {
  const std::vector<float> s4 = {0.0f, 0.5f, 0.0f, 0.0f};
  const char* bounds = "writeContactsJson: pair index out of bounds for L/score";
  requireThrows<std::invalid_argument>([&] { mfold::writeContactsJson(nullptr, "x", 2, 1, 1, {}, s4); },
                                       "writeContactsJson: null FILE*");
  FILE* f = std::tmpfile();
  REQUIRE(f, "tmpfile");
  requireThrows<std::invalid_argument>([&] { mfold::writeContactsJson(f, "x", -1, 1, 1, {}, s4); },
                                       "writeContactsJson: negative L");
  const Pairs bad[] = {{{2, 0}}, {{0, 2}}, {{-1, 0}}, {{0, -1}}, {{0, 1}, {0, 2}}};
  for (const Pairs& p : bad)
    requireThrows<std::out_of_range>([&] { mfold::writeContactsJson(f, "x", 2, 1, 1, p, s4); }, bounds);
  requireThrows<std::out_of_range>([&] { mfold::writeContactsJson(f, "x", 0, 1, 1, {{0, 0}}, s4); }, bounds);
  requireThrows<std::out_of_range>([&] { mfold::writeContactsJson(f, "x", 10, 1, 1, {{1, 0}}, s4); }, bounds);
  Pairs late(50000, {0, 1});
  late.back() = {1, 2};
  requireThrows<std::out_of_range>([&] { mfold::writeContactsJson(f, "x", 2, 1, 1, late, s4); }, bounds);
  REQUIRE(std::ftell(f) == 0 && readAll(f).empty(), "a refused call wrote to the file");
  std::fclose(f);

  std::string controls;
  for (int c = 0; c < 256; ++c) controls.push_back((char)c);
  requireSameJson(controls, 2, {{0, 1}}, s4, "control characters");
  requireSameJson(std::string(200000, '"'), 2, {{0, 1}}, s4, "long entry id");

  for (std::size_t size : {1, 50000}) {
    const Pairs pairs(size, {0, 1});
    FILE* ro = std::fopen("/dev/null", "r");
    REQUIRE(ro, "fopen /dev/null");
    REQUIRE(!mfold::writeContactsJson(ro, "ro", 2, 1, 1, pairs, s4), "a read-only stream took %zu pairs", size);
    std::fclose(ro);
  }
  if (FILE* full = std::fopen("/dev/full", "w")) {  // the header fits stdio's buffer, so the list's write is the short one
    REQUIRE(!mfold::writeContactsJson(full, "full", 2, 1, 1, Pairs(50000, {0, 1}), s4), "a full device took 50000 pairs");
    std::fclose(full);
  }
  std::puts("writeContactsJson: refusals, escapes and failed writes");
}

// Chunks that throw, and threads that cannot be started.
void testThreads() {
  using mfold::contacts_detail::forChunks;
  for (std::size_t nThreads : {1, 2, 8}) {
    std::vector<int> ran(100, 0);
    forChunks(ran.size(), nThreads, [&](std::size_t c) { ++ran[c]; });
    REQUIRE(ran == std::vector<int>(100, 1), "%zu threads: a chunk ran twice or never", nThreads);
    requireThrows<std::runtime_error>(
        [&] { forChunks(100, nThreads, [](std::size_t) { throw std::runtime_error("chunk"); }); }, "chunk");
  }
#if defined(__GLIBC__)
  // A default stack no address space holds makes every pthread_create fail.
  pthread_attr_t was, huge;
  REQUIRE(pthread_getattr_default_np(&was) == 0, "pthread_getattr_default_np");
  REQUIRE(pthread_attr_init(&huge) == 0, "pthread_attr_init");
  REQUIRE(pthread_attr_setstacksize(&huge, (std::size_t)1 << 50) == 0, "pthread_attr_setstacksize");
  REQUIRE(pthread_setattr_default_np(&huge) == 0, "pthread_setattr_default_np");
  bool refused = false;
  try {
    std::thread([] {}).join();
  } catch (const std::system_error&) {
    refused = true;
  }
  REQUIRE(refused, "a thread started with a 2^50-byte stack");
  std::vector<int> ran(100, 0);
  forChunks(ran.size(), 8, [&](std::size_t c) { ++ran[c]; });
  REQUIRE(ran == std::vector<int>(100, 1), "no threads: a chunk ran twice or never");
  const std::vector<float> s4 = {0.0f, 0.5f, 0.0f, 0.0f};
  requireSameJson("no threads", 2, Pairs(50000, {0, 1}), s4, "no threads");
  REQUIRE(pthread_setattr_default_np(&was) == 0, "pthread_setattr_default_np");
  pthread_attr_destroy(&was);
  pthread_attr_destroy(&huge);
#endif
  std::puts("forChunks: every chunk once, a chunk's exception rethrown, and no thread needed");
}

// ---- benchmark

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <class A, class B>
void abba(const char* what, int L, std::size_t n, A a, B b) {
  const auto ms = [](auto& fn) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  a();
  b();
  std::vector<double> ta, tb;
  for (int round = 0; round < 7; ++round) {
    ta.push_back(ms(a));
    tb.push_back(ms(b));
    tb.push_back(ms(b));
    ta.push_back(ms(a));
  }
  // (the best of each beside its median: far apart, the machine was busy)
  const double ba = *std::min_element(ta.begin(), ta.end()), bb = *std::min_element(tb.begin(), tb.end());
  std::printf("BENCH %-18s L=%-5d %8zu pairs, 7 ABBA rounds: median %8.2f -> %7.2f ms (%.2fx), best %8.2f -> %7.2f ms (%.2fx)\n",
              what, L, n, median(ta), median(tb), median(ta) / median(tb), ba, bb, ba / bb);
}

void bench() {
  for (int L : {500, 1000, 2000}) {
    std::mt19937 rng(42);
    std::vector<float> score((std::size_t)L * (std::size_t)L);
    for (float& v : score) v = (float)(rng() >> 8) * 0x1p-24f;
    const Pairs pairs = frozen::rankContactPairs(score, L, 6, 0);
    REQUIRE(mfold::rankContactPairs(score, L, 6, 0) == pairs, "rank L=%d", L);
    requireSameJson("bench", L, pairs, score, "bench");
    std::size_t sink = 0;
    abba("rankContactPairs", L, pairs.size(), [&] { sink += frozen::rankContactPairs(score, L, 6, 0).size(); },
         [&] { sink += mfold::rankContactPairs(score, L, 6, 0).size(); });
    REQUIRE(sink == 30 * pairs.size(), "sizes");
    FILE* f = std::fopen("/dev/null", "w");
    REQUIRE(f, "fopen /dev/null");
    bool ok = true;
    abba("writeContactsJson", L, pairs.size(),
         [&] { ok = frozen::writeContactsJson(f, "bench", L, 6, 4, pairs, score) && ok; },
         [&] { ok = mfold::writeContactsJson(f, "bench", L, 6, 4, pairs, score) && ok; });
    REQUIRE(ok, "write to /dev/null");
    std::fclose(f);
  }
}

}  // namespace

int main(int argc, char** argv) {
  testRank();
  testToChars();
  testJson();
  testErrors();
  testThreads();
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench();
  std::puts("PASS test_contacts_io_perf_parity");
  return 0;
}
