// Standalone pure-CPU bounds, overflow, and caller-fallback regression tests for af3/src/tri_jlm0.cuh.
// Note: includes "tri_jlm0.cuh" unqualified, so pass -Iaf3/src from the repo root.
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Iaf3/src af3/test_tri_jlm0_bounds.cpp -o /tmp/test_tri_jlm0_bounds && /tmp/test_tri_jlm0_bounds
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

struct cudaStream_t_stub;
using cudaStream_t = cudaStream_t_stub*;
struct __nv_bfloat16 { uint16_t bits; };

namespace tri_jlm0 {
struct HostLaunchRecord {
  bool called = false;
  bool outgoing = false;
  int np = 0;
  int C = 0;
  int ms = 0;
  unsigned gridOutX = 0u;
  unsigned gridInX = 0u;
  const void* dU = nullptr;
  const void* dE = nullptr;
  const void* dNF = nullptr;
  const void* dDead = nullptr;
};

static HostLaunchRecord gLastLaunch;

inline void tri_jlm0_host_test_record(bool outgoing, int np, int C, int ms,
                                      unsigned gridOutX, unsigned gridInX,
                                      const void* dU, const void* dE,
                                      const void* dNF, const void* dDead) {
  gLastLaunch = HostLaunchRecord{true, outgoing, np, C, ms, gridOutX, gridInX, dU, dE, dNF, dDead};
}
}  // namespace tri_jlm0

#ifndef LF_TRI_JLM0
#define LF_TRI_JLM0 1
#endif
#define LF_TRI_JLM0_HOST_TEST 1
#include "tri_jlm0.cuh"

namespace {

int gFails = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    ++gFails;
  }
}
#define CHK(cond, msg) check((cond), (msg), __LINE__)

void testScratchBytes() {
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  // Negative, zero, and out-of-domain C > 128 must return 0 (never wrap to ~2^64 or under-allocate dDead).
  CHK(tri_jlm0::scratchBytes(-1, 64) == 0u, "scratchBytes(-1, 64) must be 0");
  CHK(tri_jlm0::scratchBytes(kMin, 64) == 0u, "scratchBytes(INT_MIN, 64) must be 0");
  CHK(tri_jlm0::scratchBytes(64, -1) == 0u, "scratchBytes(64, -1) must be 0");
  CHK(tri_jlm0::scratchBytes(64, kMin) == 0u, "scratchBytes(64, INT_MIN) must be 0");
  CHK(tri_jlm0::scratchBytes(-1, -1) == 0u, "scratchBytes(-1, -1) must be 0");
  CHK(tri_jlm0::scratchBytes(0, 64) == 0u, "scratchBytes(0, 64) must be 0");
  CHK(tri_jlm0::scratchBytes(64, 0) == 0u, "scratchBytes(64, 0) must be 0");
  CHK(tri_jlm0::scratchBytes(64, 129) == 0u, "scratchBytes(64, 129) must be 0");
  CHK(tri_jlm0::scratchBytes(64, 257) == 0u, "scratchBytes(64, 257) must be 0");
  CHK(tri_jlm0::scratchBytes(64, 512) == 0u, "scratchBytes(64, 512) must be 0");
  CHK(tri_jlm0::scratchBytes(64, kMax) == 0u, "scratchBytes(64, INT_MAX) must be 0");

  // Valid sizes preserve exact 256-byte aligned layout.
  const size_t expected256x128 =
      tri_jlm0::align256((size_t)128u * 8u * 256u * sizeof(float)) +
      tri_jlm0::align256((size_t)128u * sizeof(float)) +
      tri_jlm0::align256((size_t)128u * sizeof(unsigned)) +
      tri_jlm0::align256((size_t)128u * sizeof(uint8_t));
  CHK(tri_jlm0::scratchBytes(256, 128) == expected256x128, "scratchBytes(256, 128) mismatch");
  CHK(tri_jlm0::scratchBytes(1, 1) == 256u * 4u, "scratchBytes(1, 1) must be 1024");

  // align256Checked rejects near-SIZE_MAX wrap.
  size_t out = 123u;
  CHK(!tri_jlm0::align256Checked(std::numeric_limits<size_t>::max(), out),
      "align256Checked(SIZE_MAX) must reject wrap");
  CHK(!tri_jlm0::align256Checked(std::numeric_limits<size_t>::max() - 254u, out),
      "align256Checked(SIZE_MAX - 254) must reject wrap");
  CHK(tri_jlm0::align256Checked(std::numeric_limits<size_t>::max() - 255u, out) &&
      out == (std::numeric_limits<size_t>::max() & ~size_t(255u)),
      "align256Checked(SIZE_MAX - 255) must succeed");

  // Large valid np up to INT_MAX with C = 1 fits in 64-bit size_t without wrap.
  if (sizeof(size_t) >= 8) {
    const size_t big = tri_jlm0::scratchBytes(kMax, 1);
    const size_t expectedBig =
        tri_jlm0::align256(8u * (size_t)kMax * sizeof(float)) + 256u + 256u + 256u;
    CHK(big == expectedBig, "scratchBytes(INT_MAX, 1) exact 64-bit size mismatch");
  }
}

void testRunGuardsAndBounds() {
  constexpr int kMax = std::numeric_limits<int>::max();
  const __nv_bfloat16 dummyA{0};
  const __nv_bfloat16 dummyB{0};
  std::vector<unsigned char> ws(tri_jlm0::scratchBytes(64, 16), 0u);

  // Null pointer checks must return nullptr without performing null pointer arithmetic or launching.
  tri_jlm0::gLastLaunch = {};
  CHK(tri_jlm0::run(nullptr, true, 64, 16, nullptr, &dummyB, ws.data()) == nullptr,
      "run with null a must return nullptr");
  CHK(!tri_jlm0::gLastLaunch.called, "run with null a must not launch");

  tri_jlm0::gLastLaunch = {};
  CHK(tri_jlm0::run(nullptr, true, 64, 16, &dummyA, nullptr, ws.data()) == nullptr,
      "run with null b must return nullptr");
  CHK(!tri_jlm0::gLastLaunch.called, "run with null b must not launch");

  tri_jlm0::gLastLaunch = {};
  CHK(tri_jlm0::run(nullptr, true, 64, 16, &dummyA, &dummyB, nullptr) == nullptr,
      "run with null ws must return nullptr");
  CHK(!tri_jlm0::gLastLaunch.called, "run with null ws must not launch");

  // Invalid dimensions must return nullptr without launching.
  tri_jlm0::gLastLaunch = {};
  CHK(tri_jlm0::run(nullptr, true, 0, 16, &dummyA, &dummyB, ws.data()) == nullptr,
      "run with np=0 must return nullptr");
  CHK(tri_jlm0::run(nullptr, true, -8, 16, &dummyA, &dummyB, ws.data()) == nullptr,
      "run with np<0 must return nullptr");
  CHK(tri_jlm0::run(nullptr, true, 64, 0, &dummyA, &dummyB, ws.data()) == nullptr,
      "run with C=0 must return nullptr");
  CHK(tri_jlm0::run(nullptr, true, 64, -1, &dummyA, &dummyB, ws.data()) == nullptr,
      "run with C<0 must return nullptr");
  CHK(tri_jlm0::run(nullptr, true, 64, 129, &dummyA, &dummyB, ws.data()) == nullptr,
      "run with C>128 must return nullptr");
  CHK(!tri_jlm0::gLastLaunch.called, "invalid dimensions must not launch");

  // Valid call verifies exact workspace offsets and grid/ms dimensions.
  tri_jlm0::gLastLaunch = {};
  uint8_t* dead = tri_jlm0::run(nullptr, true, 64, 16, &dummyA, &dummyB, ws.data());
  const size_t offU = 0u;
  const size_t offE = offU + tri_jlm0::align256(16u * 8u * 64u * sizeof(float));
  const size_t offNF = offE + tri_jlm0::align256(16u * sizeof(float));
  const size_t offDead = offNF + tri_jlm0::align256(16u * sizeof(unsigned));
  CHK(tri_jlm0::gLastLaunch.called, "valid run must record launch");
  CHK(dead == ws.data() + offDead, "returned dDead pointer offset mismatch");
  CHK(tri_jlm0::gLastLaunch.dU == ws.data() + offU, "dU offset mismatch");
  CHK(tri_jlm0::gLastLaunch.dE == ws.data() + offE, "dE offset mismatch");
  CHK(tri_jlm0::gLastLaunch.dNF == ws.data() + offNF, "dNF offset mismatch");
  CHK(tri_jlm0::gLastLaunch.dDead == dead, "dDead pointer mismatch");
  CHK(tri_jlm0::gLastLaunch.ms == 8, "ms(64) must be 8");
  CHK(tri_jlm0::gLastLaunch.gridOutX == 1u, "gridOutX(64) must be 1");
  CHK(tri_jlm0::gLastLaunch.gridInX == 8u, "gridInX(64) must be 8");
  CHK(offDead + tri_jlm0::align256(16u * sizeof(uint8_t)) == tri_jlm0::scratchBytes(64, 16),
      "dDead tail must fit inside scratchBytes");

  // Near-INT_MAX np must compute ms, gridOutX, gridInX without signed int overflow UB.
  for (bool outgoing : {true, false}) {
    for (int bigNp : {kMax - 255, kMax - 7, kMax - 1, kMax}) {
      tri_jlm0::gLastLaunch = {};
      uint8_t* p = tri_jlm0::run(nullptr, outgoing, bigNp, 1, &dummyA, &dummyB, ws.data());
      CHK(p != nullptr && tri_jlm0::gLastLaunch.called, "near-INT_MAX np must succeed without UB");
      const int expectMs = (int)(((uint64_t)bigNp + 7ull) / 8ull);
      const unsigned expectOutX = (unsigned)(((uint64_t)bigNp + 255ull) / 256ull);
      const unsigned expectInX = (unsigned)(((uint64_t)bigNp + 7ull) / 8ull);
      CHK(tri_jlm0::gLastLaunch.ms == expectMs, "near-INT_MAX ms mismatch");
      CHK(tri_jlm0::gLastLaunch.gridOutX == expectOutX, "near-INT_MAX gridOutX mismatch");
      CHK(tri_jlm0::gLastLaunch.gridInX == expectInX, "near-INT_MAX gridInX mismatch");
    }
  }
}

void testCallerFallbackOnDecline() {
  // Mirrors af3/src/tricontract.cuh (#if LF_TRI_JLM0): when tri_jlm0::scratchBytes() declines
  // (e.g. C > 128), when bytes + jlBytes would wrap size_t, or when tri_jlm0::run() returns
  // nullptr, the caller keeps dDead == nullptr without advancing ws or reading stale scratch
  // bytes as a dead-channel mask, so the contraction runs the normal all-channel path.
  auto simulateJlCaller = [](size_t baseBytes, int np, int C,
                             const __nv_bfloat16* a, const __nv_bfloat16* b,
                             unsigned char* ws, __nv_bfloat16* outP,
                             size_t& usedJlBytes, unsigned char*& advancedWs,
                             const uint8_t*& outDead) {
    size_t bytes = baseBytes;
    size_t jlBytes = tri_jlm0::scratchBytes(np, C);
    if (jlBytes > std::numeric_limits<size_t>::max() - bytes) jlBytes = 0u;
    bytes += jlBytes;
    usedJlBytes = jlBytes;
    const uint8_t* dDead = nullptr;
    if (jlBytes > 0u) {
      unsigned char* jlWs = ws;
      ws += jlBytes;
      dDead = tri_jlm0::run(nullptr, true, np, C, a, b, jlWs);
    }
    advancedWs = ws;
    outDead = dDead;
    // Downstream contraction: dDead == nullptr computes all channels normally (0xCAFE);
    // non-null dDead applies dead-channel skipping (0x1234).
    outP->bits = (dDead == nullptr) ? 0xCAFEu : 0x1234u;
    return bytes;
  };

  const __nv_bfloat16 dummyA{0};
  const __nv_bfloat16 dummyB{0};
  std::vector<unsigned char> ws(tri_jlm0::scratchBytes(64, 16) + 256u, 0xAAu);

  // Case 1: C = 129 exceeds tri_jlm0's C <= 128 domain -> jlBytes == 0, no launch, dDead == nullptr.
  {
    tri_jlm0::gLastLaunch = {};
    __nv_bfloat16 outP{0xDEADu};
    size_t usedJl = 999u;
    unsigned char* advWs = nullptr;
    const uint8_t* dDead = reinterpret_cast<const uint8_t*>(0x1);
    const size_t total = simulateJlCaller(4096u, 64, 129, &dummyA, &dummyB, ws.data(),
                                          &outP, usedJl, advWs, dDead);
    CHK(total == 4096u && usedJl == 0u, "C=129 must disable JL without changing base bytes");
    CHK(advWs == ws.data(), "C=129 decline must not advance ws");
    CHK(dDead == nullptr && !tri_jlm0::gLastLaunch.called,
        "C=129 decline must leave dDead == nullptr and skip JL launch");
    CHK(outP.bits == 0xCAFEu, "C=129 decline must take normal all-channel contraction");
  }

  // Case 2: bytes + jlBytes would overflow size_t -> clamp jlBytes = 0, no wrap, dDead == nullptr.
  {
    tri_jlm0::gLastLaunch = {};
    __nv_bfloat16 outP{0xDEADu};
    size_t usedJl = 999u;
    unsigned char* advWs = nullptr;
    const uint8_t* dDead = reinterpret_cast<const uint8_t*>(0x1);
    const size_t hugeBase = std::numeric_limits<size_t>::max() - 128u;
    const size_t total = simulateJlCaller(hugeBase, 64, 16, &dummyA, &dummyB, ws.data(),
                                          &outP, usedJl, advWs, dDead);
    CHK(total == hugeBase && usedJl == 0u, "bytes+jlBytes overflow must disable JL without wrapping");
    CHK(advWs == ws.data() && dDead == nullptr && !tri_jlm0::gLastLaunch.called,
        "overflow decline must not launch JL or read stale scratch");
    CHK(outP.bits == 0xCAFEu, "overflow decline must take normal all-channel contraction");
  }

  // Case 3: jlBytes > 0 but run() declines (null input pointer) -> returns nullptr, normal path.
  {
    tri_jlm0::gLastLaunch = {};
    __nv_bfloat16 outP{0xDEADu};
    size_t usedJl = 0u;
    unsigned char* advWs = nullptr;
    const uint8_t* dDead = reinterpret_cast<const uint8_t*>(0x1);
    simulateJlCaller(4096u, 64, 16, nullptr, &dummyB, ws.data(),
                     &outP, usedJl, advWs, dDead);
    CHK(usedJl == tri_jlm0::scratchBytes(64, 16), "valid domain reserves jlBytes");
    CHK(dDead == nullptr && !tri_jlm0::gLastLaunch.called,
        "run() null-input decline must return nullptr without launching");
    CHK(outP.bits == 0xCAFEu, "run() decline must fall back to unpruned contraction");
  }

  // Case 4: valid call -> launches JL, returns non-null dDead inside ws.
  {
    tri_jlm0::gLastLaunch = {};
    __nv_bfloat16 outP{0xDEADu};
    size_t usedJl = 0u;
    unsigned char* advWs = nullptr;
    const uint8_t* dDead = nullptr;
    simulateJlCaller(4096u, 64, 16, &dummyA, &dummyB, ws.data(),
                     &outP, usedJl, advWs, dDead);
    CHK(tri_jlm0::gLastLaunch.called && dDead != nullptr, "valid call must launch JL");
    CHK(advWs == ws.data() + usedJl, "valid call must advance ws past JL slice");
    CHK(outP.bits == 0x1234u, "valid call passes dDead to pruned contraction");
  }
}

}  // namespace

int main() {
  testScratchBytes();
  testRunGuardsAndBounds();
  testCallerFallbackOnDecline();
  if (gFails != 0) {
    std::fprintf(stderr, "test_tri_jlm0_bounds: %d failure(s)\n", gFails);
    return 1;
  }
  std::printf("PASS test_tri_jlm0_bounds\n");
  return 0;
}
