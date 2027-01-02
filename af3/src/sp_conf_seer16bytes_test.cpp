// Regression tests for non-positive n handling and size_t overflow guards in
// seer16Elems() and seer16Bytes() in af3/src/sp_conf.h.
//
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all af3/src/sp_conf_seer16bytes_test.cpp -o /tmp/sp_conf_seer16bytes_test && /tmp/sp_conf_seer16bytes_test

#include "sp_conf.h"

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>

namespace {

int fail(const char* msg, size_t got = 0u) {
  std::fprintf(stderr, "FAIL sp_conf_seer16bytes_test: %s (got=%zu)\n", msg, got);
  return 1;
}

}  // namespace

int main() {
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  constexpr int kIntMax = std::numeric_limits<int>::max();
  constexpr int kIntMin = std::numeric_limits<int>::min();
  constexpr size_t kSpBuf64 = 16u * sizeof(uint32_t) + 1024u * 4u * 64u * sizeof(uint64_t);

  // The optional square-mean plane holds four floats per token and tile,
  // independently for Q and K. Check the start of K and the total allocation.
  for (int n : {900, 1024, 1025, 1400, 2049, 4096}) {
    const size_t cells = (size_t)n * ((n + 63) / 64);
    const size_t operandBytes = cells * (128 * sizeof(uint16_t) + 4 * sizeof(float));
    const size_t total = 2 * operandBytes + 4 * 64 * 64 * sizeof(float) + kSpBuf64;
    if (sp_conf::seer16Elems(n, 136) != operandBytes / sizeof(uint16_t) ||
        sp_conf::seer16Bytes(n, 4, 64, kSpBuf64, 136) != total) {
      return fail("VarIso confidence layout does not cover both operand planes");
    }
  }
  static_assert(sp_conf::seer16Elems(64, 0) == 0u);
  static_assert(sp_conf::seer16Elems(64, kMax) == 0u);
  static_assert(sp_conf::seer16Bytes(64, 4, 64, kSpBuf64, kMax) == 0u);

  // 1. Valid normal sizes preserve exact layout math.
  {
    if (const size_t v = sp_conf::seer16Elems(1); v != 128u) {
      return fail("seer16Elems(1) regressed", v);
    }
    if (const size_t v = sp_conf::seer16Bytes(1, 4u, 64u, kSpBuf64);
        v != 512u + 65536u + kSpBuf64) {
      return fail("seer16Bytes(1, ...) regressed", v);
    }
    if (const size_t v = sp_conf::seer16Bytes(900, 4u, 64u, kSpBuf64);
        v != 6912000u + 65536u + kSpBuf64) {
      return fail("seer16Bytes(900, ...) regressed", v);
    }
    if (const size_t v = sp_conf::seer16Bytes(4096, 4u, 64u, kSpBuf64);
        v != 134217728u + 65536u + kSpBuf64) {
      return fail("seer16Bytes(4096, ...) regressed", v);
    }
    if (const size_t v = sp_conf::seer16Bytes(64, 0u, 64u, 0u); v != 32768u) {
      return fail("seer16Bytes(64, 0, 64, 0) regressed", v);
    }
    // Exact SIZE_MAX boundary must still succeed without false overflow rejection.
    const size_t prefix900 = 6912000u + 65536u;
    if (const size_t v = sp_conf::seer16Bytes(900, 4u, 64u, kMax - prefix900); v != kMax) {
      return fail("seer16Bytes at exact SIZE_MAX boundary failed", v);
    }
    if (const size_t v = sp_conf::seer16Bytes(900, 4u, 64u, kMax - prefix900 + 1u); v != 0u) {
      return fail("seer16Bytes at SIZE_MAX + 1 wrapped", v);
    }
  }

  // 2. Non-positive n must return 0u from both seer16Elems and seer16Bytes.
  {
    constexpr size_t kZeroBytes = sp_conf::seer16Bytes(0, 4u, 64u, kSpBuf64);
    if (kZeroBytes != 0u) {
      return fail("seer16Bytes(0, 4, 64, kSpBuf64) did not return 0u", kZeroBytes);
    }
    for (int badN : {0, -1, -64, kIntMin}) {
      if (const size_t e = sp_conf::seer16Elems(badN); e != 0u) {
        return fail("seer16Elems(badN) did not return 0u", e);
      }
      if (const size_t b = sp_conf::seer16Bytes(badN, 4u, 64u, kSpBuf64); b != 0u) {
        return fail("seer16Bytes(badN, ...) did not return 0u", b);
      }
    }
  }

  // 3. Overflow in 4u * seer16Elems(n) (e.g. n = INT_MAX or n = 1518500250 on 64-bit).
  if (sizeof(size_t) == 8u) {
    const size_t expectedIntMaxElems =
        (size_t)kIntMax * (((size_t)kIntMax + 63u) / 64u) * 128u;
    if (const size_t e = sp_conf::seer16Elems(kIntMax); e != expectedIntMaxElems) {
      return fail("seer16Elems(INT_MAX) regressed on 64-bit", e);
    }
    // n = 2^30 fits: 4 * (2^30 * 2^24 * 128) = 2^63.
    const int nHalf = 1 << 30;
    const size_t expectedHalfBytes = size_t(1) << 63;
    if (const size_t b = sp_conf::seer16Bytes(nHalf, 0u, 0u, 0u); b != expectedHalfBytes) {
      return fail("seer16Bytes(2^30, 0, 0, 0) regressed", b);
    }
    // n = 1518500250 exceeds sqrt(2) * 2^30 so 4 * elems overflows uint64_t.
    if (const size_t b = sp_conf::seer16Bytes(1518500250, 0u, 0u, 0u); b != 0u) {
      return fail("seer16Bytes(1518500250, 0, 0, 0) wrapped on 4 * elems", b);
    }
    if (const size_t b = sp_conf::seer16Bytes(kIntMax, 0u, 0u, 0u); b != 0u) {
      return fail("seer16Bytes(INT_MAX, 0, 0, 0) wrapped on 4 * elems", b);
    }
    if (const size_t b = sp_conf::seer16Bytes(kIntMax, 4u, 64u, kSpBuf64); b != 0u) {
      return fail("seer16Bytes(INT_MAX, 4, 64, kSpBuf64) wrapped on 4 * elems", b);
    }

    // 4. Overflow in selectorHeads * maxTiles16 * maxTiles16 and scores * sizeof(float).
    if (const size_t b = sp_conf::seer16Bytes(64, 1u, size_t(1) << 32, 0u); b != 0u) {
      return fail("seer16Bytes wrapped on maxTiles16 * maxTiles16", b);
    }
    if (const size_t b = sp_conf::seer16Bytes(64, size_t(1) << 52, 64u, 0u); b != 0u) {
      return fail("seer16Bytes wrapped on selectorHeads * tileArea", b);
    }
    if (const size_t b = sp_conf::seer16Bytes(64, kMax, 2u, 0u); b != 0u) {
      return fail("seer16Bytes wrapped on selectorHeads * maxTiles16", b);
    }
    if (const size_t b = sp_conf::seer16Bytes(64, size_t(1) << 50, 64u, 0u); b != 0u) {
      return fail("seer16Bytes wrapped on scores * sizeof(float)", b);
    }

    // 5. Overflow in meanBytes + scoreBytes (2^63 + 2^63 wraps to 0 -> +64 = 64).
    if (const size_t b = sp_conf::seer16Bytes(nHalf, size_t(1) << 49, 64u, 64u); b != 0u) {
      return fail("seer16Bytes wrapped on meanBytes + scoreBytes", b);
    }
  }

  // 6. Overflow in (meanBytes + scoreBytes) + spBuf64Bytes.
  {
    const size_t prefix900 = 6912000u + 65536u;
    const size_t wrapSp = kMax - prefix900 + 64u;
    if (const size_t b = sp_conf::seer16Bytes(900, 4u, 64u, wrapSp); b != 0u) {
      return fail("seer16Bytes wrapped on + spBuf64Bytes", b);
    }
  }

  std::printf("PASS sp_conf_seer16bytes_test\n");
  return 0;
}
