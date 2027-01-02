// Standalone CPU parity test and benchmark of matrixjson.cuh's row writers: every level the machine has, against
// std::to_chars(fixed, 2) and against the one-value-at-a-time writer they replaced, in all four rounding modes.
//   g++ -std=c++17 -O3 -ffp-contract=off -frounding-math -Wall -Wextra -Werror -pthread -I. -Iaf3/src
//       af3/test_matrixjson_perf_parity.cpp -o /tmp/test_matrixjson && /tmp/test_matrixjson [--bench]
#include "src/matrixjson.cuh"

#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace mj = matrixjson;
using mj::detail::SimdLevel;

static int failures = 0;
static long long checks = 0;
static const char* modeName = "nearest";

static float fromBits(uint32_t bits) {
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}

// ---- references ----

static void refRow(std::string& j, const float* row, int n) {
  for (int k = 0; k < n; ++k) {
    if (k) j += ", ";
    if (!std::isfinite(row[k])) {
      j += "null";
    } else {
      char b[64];
      auto r = std::to_chars(b, b + sizeof b, row[k], std::chars_format::fixed, 2);
      j.append(b, r.ptr);
    }
  }
}

static std::string refRows(const float* values, int n, int i0, int i1) {
  std::string j;
  for (int i = i0; i < i1; ++i) {
    j += i ? ",\n  [" : "[";
    refRow(j, values + (size_t)i * n, n);
    j += ']';
  }
  return j;
}

// matrixjson::appendRows as it was before the row writers (the benchmark's A)
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3")))
#endif
static void legacyAppendRows(std::string& json, const float* values, int n, int i0, int i1) {
  const mj::Fields& fields = mj::fieldsTable();
  char buf[8192];
  for (int i = i0; i < i1; ++i) {
    json += i ? ",\n  [" : "[";
    char* out = buf;
    for (int k = 0; k < n; ++k) {
      if (out - buf > (int)sizeof(buf) - 66) { json.append(buf, out); out = buf; }
      out = mj::appendField(out, values[(size_t)i * n + k], fields);
    }
    if (out - buf >= 2) json.append(buf, out - 2);
    json += ']';
  }
}

static void expectEq(const std::string& label, const std::string& got, const std::string& want) {
  ++checks;
  if (got == want) return;
  if (++failures > 20) return;
  size_t at = 0;
  while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
  const size_t from = at < 20 ? 0 : at - 20;
  std::fprintf(stderr, "FAIL [%s] %s: %zu bytes, want %zu; at %zu got \"%s\", want \"%s\"\n", modeName, label.c_str(),
               got.size(), want.size(), at, got.substr(from, 60).c_str(), want.substr(from, 60).c_str());
}

static void expectTrue(const char* label, bool ok) {
  ++checks;
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL [%s] %s\n", modeName, label);
}

static const std::pair<const char*, SimdLevel> kLevels[] = {
    {"scalar", SimdLevel::Scalar}, {"avx2", SimdLevel::Avx2}, {"avx512", SimdLevel::Avx512}};

// ---- cases: inputs and expected text are made once, in round-to-nearest, and then written in each rounding mode ----

struct RowCase {
  std::string label;
  int n;
  std::unique_ptr<float[]> row;      // (exactly n floats on the heap: ASan sees a read past either end)
  std::string want;
};
struct MatrixCase {
  std::string label;
  int n;
  std::vector<float> values;
  std::string want;
};

static std::vector<RowCase> rowCases;
static std::vector<MatrixCase> matrixCases;

static void addRow(std::string label, const std::vector<float>& v) {
  RowCase c;
  c.label = std::move(label);
  c.n = (int)v.size();
  c.row.reset(new float[v.size()]);
  if (!v.empty()) std::memcpy(c.row.get(), v.data(), v.size() * sizeof(float));
  refRow(c.want, c.row.get(), c.n);
  rowCases.push_back(std::move(c));
}

static std::vector<float> edgeValues() {
  return {
      0.0f, -0.0f,
      fromBits(0x00000001u), fromBits(0x80000001u),      // +-FLT_TRUE_MIN
      FLT_MIN, -FLT_MIN,
      9.99f, 9.995f, std::nextafter(9.995f, 0.f), 10.0f,
      99.985f, std::nextafter(99.99f, 0.f), 99.99f, std::nextafter(99.99f, 100.f), 99.995f, 100.0f,
      -0.001f, -1.0f, FLT_MAX, -FLT_MAX,
      fromBits(0x7f800000u), fromBits(0xff800000u),      // +-INF
      fromBits(0x7fc00000u), fromBits(0xffc00000u),      // +-qNaN
      fromBits(0x7fa00000u), fromBits(0xffa00000u),      // +-sNaN
      fromBits(0x7fffffffu), fromBits(0xffffffffu),
  };
}

// every (i + 0.5) / 100 and the float on each side of it
static std::vector<float> halfWayValues() {
  std::vector<float> v;
  v.reserve(30000);
  for (int i = 0; i < 10000; ++i) {
    const float h = (float)((i + 0.5) / 100.0);
    v.push_back(h);
    v.push_back(std::nextafter(h, 0.f));
    v.push_back(std::nextafter(h, 101.f));
  }
  return v;
}

// a multiple of `width` table values whose text, separators included, is exactly `bytes` long
static std::vector<float> prefixOfBytes(int bytes, int width) {
  const int count = ((bytes + 6) / 7 + width - 1) / width * width;
  const int seven = bytes - 6 * count;
  std::vector<float> v((size_t)count, 1.25f);
  for (int k = 0; k < seven && k < count; ++k) v[(size_t)k] = 12.34f;
  return v;
}

static void makeCases() {
  std::mt19937 gen(620);
  std::uniform_real_distribution<float> pae(0.f, 32.f), wide(0.f, 110.f);
  const std::vector<float> edges = edgeValues();
  const std::vector<float> half = halfWayValues();
  const int sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 257, 511, 519, 522, 1044};

  for (int n : sizes) {
    const std::string at = " n=" + std::to_string(n);
    std::vector<float> v((size_t)n);
    for (auto& x : v) x = pae(gen);
    addRow("pae" + at, v);
    for (auto& x : v) x = wide(gen);
    addRow("0..110" + at, v);
    for (size_t k = 0; k < v.size(); ++k) v[k] = gen() % 8 ? pae(gen) : edges[gen() % edges.size()];
    addRow("pae and edges" + at, v);
    for (size_t k = 0; k < v.size(); ++k) v[k] = edges[k % edges.size()];
    addRow("edges" + at, v);

    std::vector<float> m((size_t)n * n);
    for (auto& x : m) x = gen() % 64 ? pae(gen) : edges[gen() % edges.size()];
    for (size_t k = 0; k < half.size() && m.size() >= half.size() + edges.size(); ++k) m[k] = half[k];
    for (size_t k = 0; k < edges.size() && m.size() >= half.size() + edges.size(); ++k) m[half.size() + k] = edges[k];
    std::string want = "[" + refRows(m.data(), n, 0, n) + "]";
    matrixCases.push_back({"matrix" + at, n, std::move(m), std::move(want)});
  }

  // each edge value in each place of a short row: every lane, and every place after the last group
  for (int n : {1, 3, 4, 7, 8, 11, 15, 17}) {
    for (size_t e = 0; e < edges.size(); ++e) {
      for (int k = 0; k < n; ++k) {
        std::vector<float> v((size_t)n, 12.5f);
        v[(size_t)k] = edges[e];
        addRow("edge " + std::to_string(e) + " at " + std::to_string(k) + " of " + std::to_string(n), v);
      }
    }
  }

  // rounding boundaries, at each offset into a group of eight
  for (int shift = 0; shift < 8; ++shift) {
    std::vector<float> v((size_t)shift, 0.5f);
    v.insert(v.end(), half.begin(), half.end());
    addRow("half-way shift " + std::to_string(shift), v);
  }
  // the table's whole range and then every kind of float, by bits
  {
    std::vector<float> v;
    for (uint32_t b = 0; b < 0x42c7fae1u; b += 8191u) v.push_back(fromBits(b));
    for (uint32_t b = 0x42c7fae1u - 4096u; b < 0x42c7fae1u + 4096u; ++b) v.push_back(fromBits(b));
    for (uint64_t b = 0; b < (1ull << 32); b += 65521u) v.push_back(fromBits((uint32_t)b));
    addRow("bit sweep", v);
  }

  // the longest text a float has (45 bytes with its separator), in rows that do not divide by four or eight
  for (int n : {511, 519, 523}) addRow("-FLT_MAX n=" + std::to_string(n), std::vector<float>((size_t)n, -FLT_MAX));
  // a last group of it that starts just below, at and above each flush threshold, then 3 or 7 more: without a flush in the
  // tail those run past the buffer
  for (int width : {4, 8}) {
    for (int bytes = 7600; bytes <= 8200; ++bytes) {
      const bool near = std::abs(bytes - (8192 - 544)) <= 8 || std::abs(bytes - (8192 - 280)) <= 8 || std::abs(bytes - (8192 - 72)) <= 8;
      if (!near && bytes % 7) continue;
      for (int longGroup : {0, 1}) {
        for (int tail : {3, 7}) {
          std::vector<float> v = prefixOfBytes(bytes, width);
          v.insert(v.end(), (size_t)(longGroup * width + tail), -FLT_MAX);
          addRow("tail " + std::to_string(tail) + " after " + std::to_string(bytes) + " bytes, groups of " + std::to_string(width) +
                     (longGroup ? ", long group" : ""), v);
        }
      }
    }
  }
}

// ---- checks ----

static void checkTables() {
  const auto& ff = mj::detail::fastFieldsTable();
  const auto& fields = mj::fieldsTable();
  bool same = true;
  for (int i = 0; i < 10000; ++i) {
    const int skip = i < 1000;
    char want[8] = {};
    std::memcpy(want, fields.text[i] + skip, (size_t)(7 - skip));
    same = same && std::memcmp(want, &ff.word[i], 8) == 0;
  }
  expectTrue("fastFieldsTable is fieldsTable, left-aligned", same);
  expectTrue("fastFieldsTable is aligned", (reinterpret_cast<uintptr_t>(ff.word) & 63u) == 0);
}

static void checkLevel() {
  const SimdLevel active = mj::detail::activeSimdLevel();
  SimdLevel want = SimdLevel::Scalar;
#if LF_MATRIXJSON_SIMD && defined(__x86_64__)
  if (__builtin_cpu_supports("avx2")) want = SimdLevel::Avx2;
#if LF_MATRIXJSON_X86_AVX512
  if (__builtin_cpu_supports("avx512f")) want = SimdLevel::Avx512;
#endif
#endif
  expectTrue("activeSimdLevel is the machine's", active == want);
  std::printf("level: %s (levels above it are asked for and brought down)\n", kLevels[(int)active].first);
}

// appendField may write 66 bytes and, for a table value, no more than seven
static void checkAppendFieldBound() {
  char b[80];
  for (float v : {0.0f, 1.25f, 12.34f, std::nextafter(99.99f, 0.f)}) {
    std::memset(b, '#', sizeof b);
    mj::appendField(b, v, mj::fieldsTable());
    expectTrue("appendField writes at most 7 bytes of a table value", b[7] == '#');
  }
  std::memset(b, '#', sizeof b);
  mj::appendField(b, -FLT_MAX, mj::fieldsTable());
  expectTrue("appendField writes at most 66 bytes", b[66] == '#');
}

static void checkRows() {
  for (const RowCase& c : rowCases) {
    for (const auto& level : kLevels) {
      std::string got = "x";
      mj::detail::appendRowWithLevel(got, c.row.get(), c.n, level.second);
      expectEq(c.label + " appendRow " + level.first, got, "x" + c.want);
    }
    std::string got = "{\"pae\": ";
    mj::appendRow(got, c.row.get(), c.n);
    expectEq(c.label + " appendRow", got, "{\"pae\": " + c.want);
    std::string rows;
    mj::appendRows(rows, c.row.get(), c.n, 0, 1);
    expectEq(c.label + " appendRows", rows, "[" + c.want + "]");
  }
}

static void checkMatrices() {
  for (const MatrixCase& c : matrixCases) {
    const int n = c.n;
    std::string got;
    mj::append(got, c.values, n);
    expectEq(c.label + " append", got, c.want);

    got = "[";
    legacyAppendRows(got, c.values.data(), n, 0, n);
    got += ']';
    expectEq(c.label + " before", got, c.want);

    for (const auto& level : kLevels) {
      got = "[";
      mj::detail::appendRowsWithLevel(got, c.values.data(), n, 0, n, level.second);
      got += ']';
      expectEq(c.label + " appendRows " + level.first, got, c.want);
    }
    for (int parts : {1, 2, 3, 8, n + 1}) {
      if (parts > 64) continue;
      std::string joined;
      for (const auto& p : mj::renderParts(c.values.data(), n, parts)) joined += p;
      expectEq(c.label + " renderParts " + std::to_string(parts), joined, n ? c.want : "[]");
    }
  }
}

// rows [i0, i1) with i0 > 0 open with the separator, after what the string already holds. The values are a heap block of
// exactly i1 rows
static void checkSlices(const std::vector<std::pair<std::vector<float>, std::string>>& slices, int n, int i0) {
  for (const auto& s : slices) {
    const int i1 = (int)(s.first.size() / (size_t)n);
    std::string got = "[[0.00]";
    mj::appendRows(got, s.first.data(), n, i0, i1);
    expectEq("appendRows slice n=" + std::to_string(n), got, "[[0.00]" + s.second);
    for (const auto& level : kLevels) {
      got = "[[0.00]";
      mj::detail::appendRowsWithLevel(got, s.first.data(), n, i0, i1, level.second);
      expectEq(std::string("appendRows slice ") + level.first, got, "[[0.00]" + s.second);
    }
  }
}

static void checkEmpty() {
  for (const auto& level : kLevels) {
    for (int n : {0, -1}) {
      std::string s = "[";
      mj::detail::appendRowWithLevel(s, nullptr, n, level.second);
      expectEq("empty row", s, "[");
      mj::detail::appendRowsWithLevel(s, nullptr, n, 0, 2, level.second);
      expectEq("empty rows", s, "[[],\n  []");
    }
  }
}

// ---- benchmark ----

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static void bench() {
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> pae(0.f, 32.f);
  std::printf("\nappendRows, one thread, 7 rounds of A B B A (A: one value at a time, as before), median ms\n");
  for (int n : {522, 1044, 1400}) {
    std::vector<float> m((size_t)n * n);
    for (auto& v : m) v = pae(gen);
    const std::string want = refRows(m.data(), n, 0, n);
    for (const auto& level : kLevels) {
      if (level.second > mj::detail::activeSimdLevel()) continue;
      std::string j;
      j.reserve(want.size());
      auto timed = [&](bool after) {
        j.clear();
        const auto t0 = std::chrono::steady_clock::now();
        if (after) mj::detail::appendRowsWithLevel(j, m.data(), n, 0, n, level.second);
        else legacyAppendRows(j, m.data(), n, 0, n);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        expectEq("bench", j, want);
        return ms;
      };
      timed(false);
      timed(true);
      std::vector<double> a, b;
      for (int round = 0; round < 7; ++round) {
        a.push_back(timed(false));
        b.push_back(timed(true));
        b.push_back(timed(true));
        a.push_back(timed(false));
      }
      std::printf("  n=%-5d %-7s %8.3f -> %8.3f  %.2fx\n", n, level.first, median(a), median(b), median(a) / median(b));
    }
  }
}

int main(int argc, char** argv) {
  const bool wantBench = argc > 1 && std::string(argv[1]) == "--bench";
  makeCases();

  const int n = 257, i0 = 3;
  std::vector<std::pair<std::vector<float>, std::string>> slices;
  for (int i1 : {3, 4, 9}) {
    std::vector<float> v((size_t)n * i1);
    for (size_t k = 0; k < v.size(); ++k) v[k] = k % 97 ? (float)(k % 9973) * 0.01f : -FLT_MAX;
    std::string want = refRows(v.data(), n, i0, i1);
    slices.emplace_back(std::move(v), std::move(want));
  }

  checkLevel();
  checkTables();
  const std::pair<const char*, int> modes[] = {
      {"nearest", FE_TONEAREST}, {"downward", FE_DOWNWARD}, {"upward", FE_UPWARD}, {"toward zero", FE_TOWARDZERO}};
  for (const auto& mode : modes) {
    modeName = mode.first;
    expectTrue("fesetround", std::fesetround(mode.second) == 0);
    checkAppendFieldBound();
    checkEmpty();
    checkRows();
    checkMatrices();
    checkSlices(slices, n, i0);
    expectTrue("the rounding mode is left as it was", std::fegetround() == mode.second);
  }
  std::fesetround(FE_TONEAREST);
  modeName = "nearest";

  if (wantBench) bench();
  if (failures) {
    std::fprintf(stderr, "FAIL test_matrixjson_perf_parity: %d of %lld checks\n", failures, checks);
    return 1;
  }
  std::printf("PASS test_matrixjson_perf_parity: %lld checks\n", checks);
  return 0;
}
