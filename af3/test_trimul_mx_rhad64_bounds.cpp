// Standalone pure-CPU bounds and overflow regression tests for
// af3/src/trimul_mx_rhad64.cuh and af3/src/trimul_mx_rhad64_i4.cuh.
// Build & run (test with both default and -DLF_TRI_MX_M0=1 -DLF_TRI_MX_I4_M0=0):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Iaf3/src af3/test_trimul_mx_rhad64_bounds.cpp -o /tmp/test_trimul_mx_rhad64_bounds && /tmp/test_trimul_mx_rhad64_bounds
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

struct cudaStream_t_stub;
using cudaStream_t = cudaStream_t_stub*;
struct __nv_bfloat16 { uint16_t bits; };

struct HostRunChunk {
  bool outgoing = false;
  int np = 0;
  int C = 0;
  int c0 = 0;
  int cc = 0;
  int nPad = 0;
  int kPad = 0;
  int nk = 0;
  unsigned nTile = 0u;
  const void* dAq = nullptr;
  const void* dBq = nullptr;
  const void* dSA = nullptr;
  const void* dSB = nullptr;
};

namespace trimul_mx_rhad64 {
static std::vector<HostRunChunk> gI8Chunks;
inline void trimul_mx_rhad64_host_test_record(bool outgoing, int np, int C, int c0, int cc,
                                              int nPad, int kPad, int nk, unsigned nTile,
                                              const void* dAq, const void* dBq,
                                              const void* dSA, const void* dSB) {
  gI8Chunks.push_back(HostRunChunk{outgoing, np, C, c0, cc, nPad, kPad, nk, nTile, dAq, dBq, dSA, dSB});
}
}  // namespace trimul_mx_rhad64

namespace trimul_mx_rhad64_i4 {
static std::vector<HostRunChunk> gI4Chunks;
static int gI4ProbeCalls = 0;
inline void trimul_mx_rhad64_i4_host_test_probe(bool, int, int, uint8_t*) {
  ++gI4ProbeCalls;
}
inline void trimul_mx_rhad64_i4_host_test_record(bool outgoing, int np, int C, int c0, int cc,
                                                 int nPad, int kPad, int nk, unsigned nTile,
                                                 const void* dAq, const void* dBq,
                                                 const void* dSA, const void* dSB) {
  gI4Chunks.push_back(HostRunChunk{outgoing, np, C, c0, cc, nPad, kPad, nk, nTile, dAq, dBq, dSA, dSB});
}
}  // namespace trimul_mx_rhad64_i4

#define LF_TRI_MX_RHAD64_HOST_TEST 1
#define LF_TRI_MX_I4_HOST_TEST 1
#include "trimul_mx_rhad64.cuh"
#include "trimul_mx_rhad64_i4.cuh"

namespace {

int gFails = 0;

void check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    ++gFails;
  }
}
#define CHK(cond, msg) check((cond), (msg), __LINE__)

void testInt8Guards() {
  namespace t8 = trimul_mx_rhad64;
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  // chunkOf must clamp non-positive C to 0 (never return negative C).
  CHK(t8::chunkOf(0, 256) == 0, "i8 chunkOf(0, 256) must be 0");
  CHK(t8::chunkOf(-1, 256) == 0, "i8 chunkOf(-1, 256) must be 0");
  CHK(t8::chunkOf(kMin, 256) == 0, "i8 chunkOf(INT_MIN, 256) must be 0");
  CHK(t8::chunkOf(16, 256) == 16, "i8 chunkOf(16, 256) must be 16");
#if LF_TRI_MX_M0
  CHK(t8::chunkOf(128, 1024) == 128, "i8 M0 chunkOf(128, 1024) must be 128");
  CHK(t8::chunkOf(128, 2048) == 32, "i8 M0 chunkOf(128, 2048) must be 32");
#else
  CHK(t8::chunkOf(128, 1024) == 32, "i8 chunkOf(128, 1024) must be 32");
#endif

  // scratchBytes rejects non-positive np/C and overflows without UB or ~2^64 wrap.
  CHK(t8::scratchBytes(0, 128) == 0u, "i8 scratchBytes(0, 128) must be 0");
  CHK(t8::scratchBytes(-1, 128) == 0u, "i8 scratchBytes(-1, 128) must be 0");
  CHK(t8::scratchBytes(kMin, 128) == 0u, "i8 scratchBytes(INT_MIN, 128) must be 0");
  CHK(t8::scratchBytes(256, 0) == 0u, "i8 scratchBytes(256, 0) must be 0");
  CHK(t8::scratchBytes(256, -1) == 0u, "i8 scratchBytes(256, -1) must be 0");
  CHK(t8::scratchBytes(256, kMin) == 0u, "i8 scratchBytes(256, INT_MIN) must be 0");
  CHK(t8::scratchBytes(-1, -1) == 0u, "i8 scratchBytes(-1, -1) must be 0");

  // Near-INT_MAX np must not trigger signed int overflow UB in (np + 127) & ~127 or (np + 63) & ~63;
  // with C=32 (cc=32), 32 * 2^31 * 2^31 = 2^67 overflows 64-bit size_t in mulOverflow;
  // with C=2 and np=INT_MAX, qRaw=qAligned=2^63 survives mulOverflow and align256Checked,
  // then qAligned + qAligned = 2^64 wraps and must be caught by addOverflow.
  CHK(t8::scratchBytes(kMax, 32) == 0u, "i8 scratchBytes(INT_MAX, 32) must reject size_t overflow");
  CHK(t8::scratchBytes(kMax - 127, 32) == 0u, "i8 scratchBytes(INT_MAX - 127, 32) must reject size_t overflow");
  CHK(t8::scratchBytes(kMax - 1, 128) == 0u, "i8 scratchBytes(INT_MAX - 1, 128) must reject size_t overflow");
  CHK(t8::scratchBytes(kMax, 2) == 0u, "i8 scratchBytes(INT_MAX, 2) must reject addOverflow");
  CHK(t8::scratchBytes(kMax - 127, 3) == 0u, "i8 scratchBytes(INT_MAX - 127, 3) must reject addOverflow");

  // align256Checked rejects near-SIZE_MAX wrap and pins the 255u alignment margin.
  {
    size_t out = 123u;
    CHK(!t8::align256Checked(std::numeric_limits<size_t>::max(), out),
        "i8 align256Checked(SIZE_MAX) must reject wrap");
    CHK(!t8::align256Checked(std::numeric_limits<size_t>::max() - 254u, out),
        "i8 align256Checked(SIZE_MAX - 254) must reject wrap");
    CHK(t8::align256Checked(std::numeric_limits<size_t>::max() - 255u, out) &&
        out == (std::numeric_limits<size_t>::max() & ~size_t(255u)),
        "i8 align256Checked(SIZE_MAX - 255) must succeed");
  }
  if (sizeof(size_t) >= 8) {
    // C=1, np=INT_MAX: nPad=kPad=2^31, qRaw=2^62, 2*qAligned + 2*sAligned fits in 64-bit size_t.
    const size_t nPad = ((size_t)kMax + 127u) & ~size_t(127u);
    const size_t kPad = ((size_t)kMax + 63u) & ~size_t(63u);
    const size_t nk = (kPad + 127u) >> 7;
    const size_t expect =
        2u * t8::align256(nPad * kPad) + 2u * t8::align256(nk * nPad * sizeof(float))
#if LF_TRI_MX_M0
        + 256u + 256u * sizeof(float) + 256u
#endif
        ;
    CHK(t8::scratchBytes(kMax, 1) == expect, "i8 scratchBytes(INT_MAX, 1) exact 64-bit size mismatch");
  }

  // Exact valid scratchBytes check.
  {
    const size_t cc = (size_t)t8::chunkOf(128, 256);
    const size_t expect =
        2u * t8::align256(cc * 256u * 256u) + 2u * t8::align256(cc * 2u * 256u * sizeof(float))
#if LF_TRI_MX_M0
        + 256u + 256u * sizeof(float) + 256u
#endif
        ;
    CHK(t8::scratchBytes(256, 128) == expect, "i8 scratchBytes(256, 128) mismatch");
  }

  // run() guards: non-positive dims, null pointers, and overflowing np must return without launching.
  const __nv_bfloat16 a{0}, b{0};
  __nv_bfloat16 p{0};
  std::vector<unsigned char> ws(t8::scratchBytes(256, 40), 0u);

  t8::gI8Chunks.clear();
  t8::run(nullptr, true, 0, 40, 1.f, &a, &b, &p, ws.data());
  t8::run(nullptr, true, -1, 40, 1.f, &a, &b, &p, ws.data());
  t8::run(nullptr, true, 256, 0, 1.f, &a, &b, &p, ws.data());
  t8::run(nullptr, true, 256, -5, 1.f, &a, &b, &p, ws.data());
  t8::run(nullptr, true, 256, 40, 1.f, nullptr, &b, &p, ws.data());
  t8::run(nullptr, true, 256, 40, 1.f, &a, nullptr, &p, ws.data());
  t8::run(nullptr, true, 256, 40, 1.f, &a, &b, nullptr, ws.data());
  t8::run(nullptr, true, 256, 40, 1.f, &a, &b, &p, nullptr);
  t8::run(nullptr, true, kMax, 1, 1.f, &a, &b, &p, ws.data());
  t8::run(nullptr, true, kMax - 126, 1, 1.f, &a, &b, &p, ws.data());
  t8::run(nullptr, true, kMax - 127, 32, 1.f, &a, &b, &p, ws.data());
  CHK(t8::gI8Chunks.empty(), "i8 run must not launch on invalid dims, nulls, or overflowing np");

  // Valid run records exact chunks and workspace pointer offsets.
  t8::gI8Chunks.clear();
  t8::run(nullptr, true, 256, 40, 1.f, &a, &b, &p, ws.data());
#if LF_TRI_MX_M0
  CHK(t8::gI8Chunks.size() == 1u && t8::gI8Chunks[0].c0 == 0 && t8::gI8Chunks[0].cc == 40,
      "i8 M0 valid run must launch single 40-channel chunk");
#else
  CHK(t8::gI8Chunks.size() == 2u &&
      t8::gI8Chunks[0].c0 == 0 && t8::gI8Chunks[0].cc == 32 &&
      t8::gI8Chunks[1].c0 == 32 && t8::gI8Chunks[1].cc == 8,
      "i8 valid run must launch 32 + 8 channel chunks");
#endif
  CHK(t8::gI8Chunks[0].nPad == 256 && t8::gI8Chunks[0].kPad == 256 &&
      t8::gI8Chunks[0].nk == 2 && t8::gI8Chunks[0].nTile == 2u,
      "i8 valid run padding/tile mismatch");
  CHK(t8::gI8Chunks[0].dAq == ws.data(), "i8 dAq must start at ws");
}

void testInt4Guards() {
  namespace t4 = trimul_mx_rhad64_i4;
  constexpr int kMax = std::numeric_limits<int>::max();
  constexpr int kMin = std::numeric_limits<int>::min();

  // chunkOf must clamp non-positive C to 0.
  CHK(t4::chunkOf(0, 256) == 0, "i4 chunkOf(0, 256) must be 0");
  CHK(t4::chunkOf(-1, 256) == 0, "i4 chunkOf(-1, 256) must be 0");
  CHK(t4::chunkOf(kMin, 256) == 0, "i4 chunkOf(INT_MIN, 256) must be 0");
  CHK(t4::chunkOf(16, 256) == 16, "i4 chunkOf(16, 256) must be 16");
#if LF_TRI_MX_I4_M0
  CHK(t4::chunkOf(128, 1024) == 128, "i4 M0 chunkOf(128, 1024) must be 128");
  CHK(t4::chunkOf(128, 2048) == 32, "i4 M0 chunkOf(128, 2048) must be 32");
#else
  CHK(t4::chunkOf(128, 1024) == 32, "i4 chunkOf(128, 1024) must be 32");
#endif

  // scratchBytes rejects non-positive np/C and overflows without UB or ~2^64 wrap.
  CHK(t4::scratchBytes(0, 128) == 0u, "i4 scratchBytes(0, 128) must be 0");
  CHK(t4::scratchBytes(-1, 128) == 0u, "i4 scratchBytes(-1, 128) must be 0");
  CHK(t4::scratchBytes(kMin, 128) == 0u, "i4 scratchBytes(INT_MIN, 128) must be 0");
  CHK(t4::scratchBytes(256, 0) == 0u, "i4 scratchBytes(256, 0) must be 0");
  CHK(t4::scratchBytes(256, -1) == 0u, "i4 scratchBytes(256, -1) must be 0");
  CHK(t4::scratchBytes(256, kMin) == 0u, "i4 scratchBytes(256, INT_MIN) must be 0");
  CHK(t4::scratchBytes(-1, -1) == 0u, "i4 scratchBytes(-1, -1) must be 0");

  // Near-INT_MAX np must not trigger signed int overflow UB in (np + 127) & ~127 or (np + 255) & ~255;
  // with C=4 and np=INT_MAX, qRaw=4*2^31*2^30=2^63 survives mulOverflow and align256Checked,
  // then qAligned + qAligned = 2^64 wraps and must be caught by addOverflow.
  CHK(t4::scratchBytes(kMax, 32) == 0u, "i4 scratchBytes(INT_MAX, 32) must reject size_t overflow");
  CHK(t4::scratchBytes(kMax - 255, 32) == 0u, "i4 scratchBytes(INT_MAX - 255, 32) must reject size_t overflow");
  CHK(t4::scratchBytes(kMax - 1, 128) == 0u, "i4 scratchBytes(INT_MAX - 1, 128) must reject size_t overflow");
  CHK(t4::scratchBytes(kMax, 4) == 0u, "i4 scratchBytes(INT_MAX, 4) must reject addOverflow");
  CHK(t4::scratchBytes(kMax - 255, 5) == 0u, "i4 scratchBytes(INT_MAX - 255, 5) must reject addOverflow");

  // align256Checked rejects near-SIZE_MAX wrap and pins the 255u alignment margin.
  {
    size_t out = 123u;
    CHK(!t4::align256Checked(std::numeric_limits<size_t>::max(), out),
        "i4 align256Checked(SIZE_MAX) must reject wrap");
    CHK(!t4::align256Checked(std::numeric_limits<size_t>::max() - 254u, out),
        "i4 align256Checked(SIZE_MAX - 254) must reject wrap");
    CHK(t4::align256Checked(std::numeric_limits<size_t>::max() - 255u, out) &&
        out == (std::numeric_limits<size_t>::max() & ~size_t(255u)),
        "i4 align256Checked(SIZE_MAX - 255) must succeed");
  }
  if (sizeof(size_t) >= 8) {
    const size_t nPad = ((size_t)kMax + 127u) & ~size_t(127u);
    const size_t kPad = ((size_t)kMax + 255u) & ~size_t(255u);
    const size_t nk = kPad >> 8;
    const size_t expect =
        2u * t4::align256(nPad * (kPad >> 1)) + 2u * t4::align256(nk * nPad * sizeof(float))
#if LF_TRI_MX_I4_M0
        + 256u + 256u * sizeof(float) + 256u
#endif
        ;
    CHK(t4::scratchBytes(kMax, 1) == expect, "i4 scratchBytes(INT_MAX, 1) exact 64-bit size mismatch");
  }

  // Exact valid scratchBytes check.
  {
    const size_t cc = (size_t)t4::chunkOf(128, 256);
    const size_t expect =
        2u * t4::align256((cc * 256u * 256u) >> 1) + 2u * t4::align256(cc * 1u * 256u * sizeof(float))
#if LF_TRI_MX_I4_M0
        + 256u + 256u * sizeof(float) + 256u
#endif
        ;
    CHK(t4::scratchBytes(256, 128) == expect, "i4 scratchBytes(256, 128) mismatch");
  }

  // probeRho guards.
  const __nv_bfloat16 a{0}, b{0};
  uint8_t useI8 = 0;
  t4::gI4ProbeCalls = 0;
  t4::probeRho(nullptr, true, 0, 16, &a, &b, &useI8);
  t4::probeRho(nullptr, true, -1, 16, &a, &b, &useI8);
  t4::probeRho(nullptr, true, 256, 0, &a, &b, &useI8);
  t4::probeRho(nullptr, true, 256, -1, &a, &b, &useI8);
  t4::probeRho(nullptr, true, 256, 16, nullptr, &b, &useI8);
  t4::probeRho(nullptr, true, 256, 16, &a, nullptr, &useI8);
  t4::probeRho(nullptr, true, 256, 16, &a, &b, nullptr);
  CHK(t4::gI4ProbeCalls == 0, "i4 probeRho must not launch on invalid dims or nulls");
  t4::probeRho(nullptr, true, 256, 16, &a, &b, &useI8);
  CHK(t4::gI4ProbeCalls == 1, "i4 probeRho must launch on valid args");

  // run() guards: non-positive dims, null a/b/p/ws, overflowing np must not launch; null ovf IS allowed.
  __nv_bfloat16 p{0};
  unsigned ovf = 0u;
  std::vector<unsigned char> ws(t4::scratchBytes(256, 40), 0u);

  t4::gI4Chunks.clear();
  t4::run(nullptr, true, 0, 40, 1.f, &a, &b, &p, ws.data(), &ovf);
  t4::run(nullptr, true, -1, 40, 1.f, &a, &b, &p, ws.data(), &ovf);
  t4::run(nullptr, true, 256, 0, 1.f, &a, &b, &p, ws.data(), &ovf);
  t4::run(nullptr, true, 256, -5, 1.f, &a, &b, &p, ws.data(), &ovf);
  t4::run(nullptr, true, 256, 40, 1.f, nullptr, &b, &p, ws.data(), &ovf);
  t4::run(nullptr, true, 256, 40, 1.f, &a, nullptr, &p, ws.data(), &ovf);
  t4::run(nullptr, true, 256, 40, 1.f, &a, &b, nullptr, ws.data(), &ovf);
  t4::run(nullptr, true, 256, 40, 1.f, &a, &b, &p, nullptr, &ovf);
  t4::run(nullptr, true, kMax, 1, 1.f, &a, &b, &p, ws.data(), &ovf);
  t4::run(nullptr, true, kMax - 254, 1, 1.f, &a, &b, &p, ws.data(), &ovf);
  t4::run(nullptr, true, kMax - 255, 32, 1.f, &a, &b, &p, ws.data(), &ovf);
  CHK(t4::gI4Chunks.empty(), "i4 run must not launch on invalid dims, nulls, or overflowing np");

  // Valid run with null ovf succeeds (kernels guard `if (... && ovf)`).
  t4::gI4Chunks.clear();
  t4::run(nullptr, false, 256, 40, 1.f, &a, &b, &p, ws.data(), nullptr);
#if LF_TRI_MX_I4_M0
  CHK(t4::gI4Chunks.size() == 1u && t4::gI4Chunks[0].c0 == 0 && t4::gI4Chunks[0].cc == 40,
      "i4 M0 valid run must launch single 40-channel chunk");
#else
  CHK(t4::gI4Chunks.size() == 2u &&
      t4::gI4Chunks[0].c0 == 0 && t4::gI4Chunks[0].cc == 32 &&
      t4::gI4Chunks[1].c0 == 32 && t4::gI4Chunks[1].cc == 8,
      "i4 valid run must launch 32 + 8 channel chunks");
#endif
  CHK(t4::gI4Chunks[0].nPad == 256 && t4::gI4Chunks[0].kPad == 256 &&
      t4::gI4Chunks[0].nk == 1 && t4::gI4Chunks[0].nTile == 2u,
      "i4 valid run padding/tile mismatch");
  CHK(t4::gI4Chunks[0].dAq == ws.data(), "i4 dAq must start at ws");
}


void testCallerFallbackOnDecline() {
  // Caller-level contract (mirrors af3/src/tricontract.cuh):
  // If run() declines a product (returns false), the caller must NOT return early
  // with stale output buffer contents; it must fall through to the normal path.
  constexpr uint16_t kStale = 0xDEADu;
  constexpr uint16_t kFastOut = 0x1234u;
  constexpr uint16_t kFallbackOut = 0xCAFEu;

  const __nv_bfloat16 a{1}, b{2};
  unsigned ovf = 0u;

  auto dispatchI8 = [&](int np, int C, __nv_bfloat16* pOut, unsigned char* ws,
                        bool& usedFast, bool& usedFallback) {
    usedFast = false;
    usedFallback = false;
    const size_t mxBytes = trimul_mx_rhad64::scratchBytes(np, C);
    if (mxBytes > 0u && ws != nullptr &&
        trimul_mx_rhad64::run(nullptr, true, np, C, 1.0f, &a, &b, pOut, ws)) {
      pOut->bits = kFastOut;
      usedFast = true;
      return;
    }
    pOut->bits = kFallbackOut;
    usedFallback = true;
  };

  auto dispatchI4TwoStage = [&](int np, int C, __nv_bfloat16* pOut, unsigned char* ws,
                                uint8_t* useI8, bool forceStage2Decline,
                                bool& pvHaccUsed, bool& usedFallback) {
    pvHaccUsed = false;
    usedFallback = false;
    const size_t i4b = trimul_mx_rhad64_i4::scratchBytes(np, C);
    const size_t i8b = trimul_mx_rhad64::scratchBytes(np, C);
    if (i4b > 0u && i8b > 0u && ws != nullptr && useI8 != nullptr) {
      bool ran = false;
      if (trimul_mx_rhad64_i4::probeRho(nullptr, true, np, C, &a, &b, useI8)) {
        if (trimul_mx_rhad64_i4::run(nullptr, true, np, C, 1.0f, &a, &b, pOut, ws, &ovf)) {
          ran = trimul_mx_rhad64::run(nullptr, true, np, C, 1.0f, &a, &b,
                                      forceStage2Decline ? nullptr : pOut, ws);
        }
      }
      if (ran) {
        pOut->bits = kFastOut;
        pvHaccUsed = true;
        return;
      }
    }
    pOut->bits = kFallbackOut;
    usedFallback = true;
  };

  std::vector<unsigned char> ws(trimul_mx_rhad64::scratchBytes(256, 32), 0u);
  std::vector<unsigned char> wsI4(trimul_mx_rhad64_i4::scratchBytes(256, 32), 0u);
  std::vector<uint8_t> useI8(256, 0u);

  // Declined I8 (np = INT_MAX) falls back instead of leaving sentinel 0xDEAD.
  {
    __nv_bfloat16 p{kStale};
    bool fast = false, fb = false;
    trimul_mx_rhad64::gI8Chunks.clear();
    dispatchI8(std::numeric_limits<int>::max(), 1, &p, ws.data(), fast, fb);
    CHK(!fast && fb, "I8 caller must fall back when run() declines np=INT_MAX");
    CHK(p.bits == kFallbackOut, "I8 output buffer must not keep stale sentinel on decline");
    CHK(trimul_mx_rhad64::gI8Chunks.empty(), "declined I8 product must not launch kernels");
  }
  // Direct bool return checks on declined inputs.
  {
    __nv_bfloat16 p{kStale};
    bool fast = false, fb = false;
    CHK(!trimul_mx_rhad64::run(nullptr, true, 256, 32, 1.0f, &a, &b, nullptr, ws.data()),
        "I8 run() must return false on null p");
    CHK(!trimul_mx_rhad64_i4::run(nullptr, true, 256, 32, 1.0f, &a, &b, nullptr, wsI4.data(), &ovf),
        "I4 run() must return false on null p");
    CHK(!trimul_mx_rhad64_i4::probeRho(nullptr, true, 256, 32, &a, &b, nullptr),
        "I4 probeRho() must return false on null dUseI8");
    dispatchI8(256, 32, &p, nullptr, fast, fb);
    CHK(!fast && fb && p.bits == kFallbackOut, "I8 caller must fall back when ws is null");
  }
  // Valid I8 call returns true and skips fallback.
  {
    __nv_bfloat16 p{kStale};
    bool fast = false, fb = false;
    trimul_mx_rhad64::gI8Chunks.clear();
    dispatchI8(256, 32, &p, ws.data(), fast, fb);
    CHK(fast && !fb && p.bits == kFastOut, "I8 caller must accept valid fast-path product");
    CHK(trimul_mx_rhad64::gI8Chunks.size() == 1u, "valid I8 product must launch 1 chunk");
  }
  // Two-stage RHO dispatch: stage-1 or stage-2 decline falls back without setting PV_HACC_USED.
  {
    __nv_bfloat16 p{kStale};
    bool pv = false, fb = false;
    trimul_mx_rhad64_i4::gI4Chunks.clear();
    trimul_mx_rhad64::gI8Chunks.clear();
    dispatchI4TwoStage(256, 0, &p, ws.data(), useI8.data(), false, pv, fb);
    CHK(!pv && fb && p.bits == kFallbackOut, "two-stage caller must fall back when stage-1 declines");
    CHK(trimul_mx_rhad64_i4::gI4Chunks.empty() && trimul_mx_rhad64::gI8Chunks.empty(),
        "stage-1 decline must not launch any stage");
  }
  {
    __nv_bfloat16 p{kStale};
    bool pv = false, fb = false;
    trimul_mx_rhad64_i4::gI4Chunks.clear();
    trimul_mx_rhad64::gI8Chunks.clear();
    dispatchI4TwoStage(256, 32, &p, ws.data(), useI8.data(), true, pv, fb);
    CHK(!pv && fb && p.bits == kFallbackOut,
        "two-stage caller must NOT set PV_HACC_USED or return stale buffer when stage-2 declines");
  }
  {
    __nv_bfloat16 p{kStale};
    bool pv = false, fb = false;
    trimul_mx_rhad64_i4::gI4Chunks.clear();
    trimul_mx_rhad64::gI8Chunks.clear();
    dispatchI4TwoStage(256, 32, &p, ws.data(), useI8.data(), false, pv, fb);
    CHK(pv && !fb && p.bits == kFastOut,
        "two-stage caller must set PV_HACC_USED and skip fallback when both stages succeed");
  }
}

}  // namespace

int main() {
  testInt8Guards();
  testInt4Guards();
  testCallerFallbackOnDecline();
  if (gFails != 0) {
    std::fprintf(stderr, "test_trimul_mx_rhad64_bounds: %d failure(s)\n", gFails);
    return 1;
  }
  std::printf("PASS test_trimul_mx_rhad64_bounds\n");
  return 0;
}
