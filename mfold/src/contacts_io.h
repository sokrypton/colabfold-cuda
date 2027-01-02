#pragma once
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <charconv>
#include <clocale>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// 1: a full ranking is a radix sort, and contacts.json's scores are std::to_chars' (on several threads when there are
// many). 0: std::sort, and snprintf on the calling thread. The ranking and the file's bytes are the same either way.
#ifndef LF_MFOLD_CONTACTS_IO_FAST
#define LF_MFOLD_CONTACTS_IO_FAST 1
#endif

// The hot host loops keep -O3 when the file around them is compiled with less (build.sh: nvcc -O1).
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDA_ARCH__)
#define LF_MFOLD_CONTACTS_IO_O3 __attribute__((optimize("O3")))
#else
#define LF_MFOLD_CONTACTS_IO_O3
#endif

namespace mfold {

// Bitwise IEEE-754 finiteness test so host -ffast-math / -ffinite-math-only
// cannot fold away NaN/Inf detection.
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

// Order-preserving bitwise IEEE-754 key:
//   +FLT_MAX -> 0x00000000u, ..., +0.0f / -0.0f -> 0x7f7fffffu,
//   -subnorm -> 0x80000001u, ..., -FLT_MAX -> 0xff7fffffu,
//   all NaN / +/-Inf -> 0xffffffffu.
// Pure integer bit manipulation so host -ffast-math / -ffinite-math-only / FTZ
// cannot alter NaN, Inf, signed-zero, or subnormal ordering.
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

// Fewer pairs than this are left to std::sort, which needs no second buffer.
constexpr std::size_t kRadixMinPairs = 256;

// Every pair (i, j >= i + minSep), best score first, equal keys in row-major order: a stable LSD radix sort of
// (key, i << 15 | j) records, which are made in row-major order. `pairs` is the first buffer and one scratch the second;
// a byte that every key shares costs no pass, and no scratch when all four do. Needs L <= 32768 and total > 0.
LF_MFOLD_CONTACTS_IO_O3
inline void radixRankAllPairs(std::vector<std::pair<int, int>>& pairs, const float* score, int L, int minSep,
                              std::size_t total) {
  pairs.resize(total);
  std::pair<int, int>* src = pairs.data();
  std::size_t h[4][256] = {};
  std::size_t idx = 0;
  for (int i = 0; i < L - minSep; ++i) {
    const float* row = score + (std::size_t)i * (std::size_t)L;
    for (int j = i + minSep; j < L; ++j) {
      const std::uint32_t key = contactScoreSortKey(row[j]);
      src[idx].first = (int)key;
      src[idx].second = (i << 15) | j;
      ++idx;
      ++h[0][key & 0xffu];
      ++h[1][(key >> 8) & 0xffu];
      ++h[2][(key >> 16) & 0xffu];
      ++h[3][key >> 24];
    }
  }
  const std::uint32_t firstKey = static_cast<std::uint32_t>(src[0].first);
  std::vector<std::pair<int, int>> scratch;
  std::pair<int, int>* dst = nullptr;
  bool inScratch = false;
  for (int p = 0; p < 4; ++p) {
    const int shift = p * 8;
    std::size_t* at = h[p];
    if (at[(firstKey >> shift) & 0xffu] == total) continue;
    if (!dst) {
      scratch.resize(total);
      dst = scratch.data();
    }
    std::size_t sum = 0;
    for (int b = 0; b < 256; ++b) {
      const std::size_t n = at[b];
      at[b] = sum;
      sum += n;
    }
    for (std::size_t k = 0; k < total; ++k)
      dst[at[(static_cast<std::uint32_t>(src[k].first) >> shift) & 0xffu]++] = src[k];
    std::swap(src, dst);
    inScratch = !inScratch;
  }
  if (inScratch) pairs.swap(scratch);
  for (auto& p : pairs) p = {p.second >> 15, p.second & 32767};
}

// True when std::to_chars(general, 6) writes what snprintf("%.6g") would: round-to-nearest and a '.' decimal point.
inline bool contactsUseToChars() {
#if LF_MFOLD_CONTACTS_IO_FAST && defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
  if (std::fegetround() != FE_TONEAREST) return false;
  const std::lconv* lc = std::localeconv();
  return lc != nullptr && lc->decimal_point != nullptr && lc->decimal_point[0] == '.' && lc->decimal_point[1] == '\0';
#else
  return false;
#endif
}

inline std::size_t decimalDigits(std::uint32_t v) noexcept {
  std::size_t n = 1;
  while (v >= 10u) {
    v /= 10u;
    ++n;
  }
  return n;
}

LF_MFOLD_CONTACTS_IO_O3
inline char* putUInt(char* out, std::uint32_t v) noexcept {
  char buf[10];
  char* const end = buf + sizeof(buf);
  char* p = end;
  do {
    *--p = (char)('0' + v % 10u);
    v /= 10u;
  } while (v != 0u);
  while (p != end) *out++ = *p++;
  return out;
}

// pairs[k0, k1) as "[i, j]", 1-based, each but the file's first after ", ": at most 7 + 2 * decimalDigits(L) bytes a pair.
LF_MFOLD_CONTACTS_IO_O3
inline char* formatPairs(char* out, const std::pair<int, int>* pairs, std::size_t k0, std::size_t k1) noexcept {
  for (std::size_t k = k0; k < k1; ++k) {
    if (k) {
      *out++ = ',';
      *out++ = ' ';
    }
    *out++ = '[';
    out = putUInt(out, (std::uint32_t)pairs[k].first + 1u);
    *out++ = ',';
    *out++ = ' ';
    out = putUInt(out, (std::uint32_t)pairs[k].second + 1u);
    *out++ = ']';
  }
  return out;
}

// "%.6g" of a float is at most 12 bytes ("-3.40282e+38", "-0.000123456") with a '.'; 16 leaves headroom for any
// std::to_chars implementation, and snprintf's locale fallback keeps num's 31. ", " goes before either.
constexpr std::size_t kToCharsMax = 16;
constexpr std::size_t kSnprintfMax = 31;

// The scores of pairs[k0, k1) as "%.6g", or null when not finite. nullptr if one could not be formatted.
LF_MFOLD_CONTACTS_IO_O3
inline char* formatScores(char* out, const std::pair<int, int>* pairs, std::size_t k0, std::size_t k1,
                          const float* score, std::size_t nRes, bool useToChars) {
  (void)useToChars;
  for (std::size_t k = k0; k < k1; ++k) {
    if (k) {
      *out++ = ',';
      *out++ = ' ';
    }
    const float v = score[(std::size_t)pairs[k].first * nRes + (std::size_t)pairs[k].second];
    if (!isFiniteFloat(v)) {
      std::memcpy(out, "null", 4);
      out += 4;
      continue;
    }
#if LF_MFOLD_CONTACTS_IO_FAST && defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    if (useToChars) {
      const auto r = std::to_chars(out, out + kToCharsMax, (double)v, std::chars_format::general, 6);
      if (r.ec == std::errc()) {
        out = r.ptr;
        continue;
      }
      // Fallback if another standard library requires more scratch space than kToCharsMax.
      char num[kSnprintfMax + 1];
      const int n = std::snprintf(num, sizeof num, "%.6g", (double)v);
      if (n < 0 || (std::size_t)n > kToCharsMax) return nullptr;
      std::memcpy(out, num, (std::size_t)n);
      out += n;
      continue;
    }
#endif
    char num[kSnprintfMax + 1];
    const int n = std::snprintf(num, sizeof num, "%.6g", (double)v);
    if (n < 0 || (std::size_t)n >= sizeof(num)) return nullptr;
    std::memcpy(out, num, (std::size_t)n);
    out += n;
  }
  return out;
}

// fn(c) for every c < nChunks, on the caller and up to nThreads - 1 threads, all joined when this returns. A thread that
// cannot be started leaves its chunks to the others; what fn throws is rethrown here, after the join.
template <class Fn>
inline void forChunks(std::size_t nChunks, std::size_t nThreads, const Fn& fn) {
  std::atomic<std::size_t> next{0};
  std::mutex errMtx;
  std::exception_ptr err;
  auto drain = [&] {
    try {
      for (std::size_t c; (c = next.fetch_add(1)) < nChunks;) fn(c);
    } catch (...) {
      std::lock_guard<std::mutex> lk(errMtx);
      if (!err) err = std::current_exception();
    }
  };
  {
    struct Joined {
      std::vector<std::thread> th;
      ~Joined() {
        for (auto& t : th) t.join();
      }
    } workers;
    try {
      for (std::size_t t = 1; t < nThreads; ++t) workers.th.emplace_back(drain);
    } catch (...) {
    }
    drain();
  }
  if (err) std::rethrow_exception(err);
}

}  // namespace contacts_detail

// Strict weak ordering for MarinFold contact scores: finite scores descending,
// followed by non-finite (NaN/Inf) scores in stable original pair order.
inline bool contactScoreBefore(float a, float b) {
  return contacts_detail::contactScoreSortKey(a) < contacts_detail::contactScoreSortKey(b);
}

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
#if LF_MFOLD_CONTACTS_IO_FAST
    if (total >= contacts_detail::kRadixMinPairs) {
      contacts_detail::radixRankAllPairs(pairs, score.data(), L, minSep, total);
      return pairs;
    }
#endif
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
  const std::size_t count = pairs.size();
  const bool useToChars = contacts_detail::contactsUseToChars();

  // The lists are formatted a wave at a time into one buffer, each wave's chunks side by side in it and written in order:
  // 4,096 pairs on this thread, or 262,144 in 16 chunks over several (~4 MB at L = 2,000). snprintf's rounding mode and
  // locale are this thread's, so it never leaves it.
  constexpr std::size_t kMaxChunks = 16;
  std::size_t nThreads = 1;
  if (useToChars && count >= 32768)
    nThreads = std::min<std::size_t>(8, std::max<std::size_t>(1, std::thread::hardware_concurrency() / 2));
  const std::size_t chunkPairs = nThreads > 1 ? 16384 : 4096;
  const std::size_t wavePairs = nThreads > 1 ? kMaxChunks * chunkPairs : chunkPairs;
  const std::size_t maxPairText = 7 + 2 * contacts_detail::decimalDigits((std::uint32_t)L);
  const std::size_t maxScoreText = 2 + (useToChars ? contacts_detail::kToCharsMax : contacts_detail::kSnprintfMax);
  const std::size_t bufBytes = std::min(count, wavePairs) * std::max(maxPairText, maxScoreText);
  const std::unique_ptr<char[]> buf(new char[bufBytes + 1]);

  // format(out, k0, k1) writes the text of pairs [k0, k1), at most maxText bytes each, and returns its end
  const auto writeList = [&](std::size_t maxText, const auto& format) -> bool {
    constexpr std::size_t kFailed = std::numeric_limits<std::size_t>::max();
    std::size_t len[kMaxChunks];
    for (std::size_t w0 = 0; w0 < count; w0 += wavePairs) {
      const std::size_t w1 = std::min(count, w0 + wavePairs);
      const std::size_t nChunks = (w1 - w0 + chunkPairs - 1) / chunkPairs;
      const auto formatChunk = [&](std::size_t c) {
        char* const begin = buf.get() + c * chunkPairs * maxText;
        const std::size_t k0 = w0 + c * chunkPairs;
        const char* const end = format(begin, k0, std::min(w1, k0 + chunkPairs));
        len[c] = end ? (std::size_t)(end - begin) : kFailed;
      };
      if (nThreads > 1)
        contacts_detail::forChunks(nChunks, std::min(nThreads, nChunks), formatChunk);
      else
        formatChunk(0);
      for (std::size_t c = 0; c < nChunks; ++c) {
        if (len[c] == kFailed) return false;
        if (std::fwrite(buf.get() + c * chunkPairs * maxText, 1, len[c], f) != len[c]) return false;
      }
    }
    return true;
  };
  const auto writeText = [&](const char* s, std::size_t n) { return std::fwrite(s, 1, n, f) == n; };

  {
    char hdr[160];
    const int n = std::snprintf(hdr, sizeof hdr,
                                "\", \"n_residues\": %d, \"min_seq_separation\": %d, \"method\": \"pairwise\",\n"
                                " \"n_ensemble\": %d, \"pairs\": [",
                                L, minSep, ensemble);
    if (n < 0 || (std::size_t)n >= sizeof(hdr)) return false;
    const std::string head = "{\"entry_id\": \"" + escaped + std::string(hdr, (std::size_t)n);
    if (!writeText(head.data(), head.size())) return false;
  }
  if (!writeList(maxPairText, [&](char* out, std::size_t k0, std::size_t k1) {
        return contacts_detail::formatPairs(out, pairs.data(), k0, k1);
      }))
    return false;
  if (!writeText("],\n \"score\": [", 14)) return false;
  if (!writeList(maxScoreText, [&](char* out, std::size_t k0, std::size_t k1) {
        return contacts_detail::formatScores(out, pairs.data(), k0, k1, score.data(), nRes, useToChars);
      }))
    return false;
  if (!writeText("]}\n", 3)) return false;
  return std::ferror(f) == 0;
}

}  // namespace mfold
