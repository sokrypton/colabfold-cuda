#pragma once
#include "q16_storage.h"
#include <stdint.h>
// 16-bit Q8/O8/COL_O8 at full range (L=385..400, >=577) for OpenBind-0 in dense --no-fp8 --approx=2 on Hopper, declining the
// last Pairformer trunk block. One-byte storage decoded to FP16 before every product. On since FoldBench round R49.
#ifndef LF_Q8O8_16_FULL
#define LF_Q8O8_16_FULL 1
#endif
#if LF_Q8O8_16_FULL != 0 && LF_Q8O8_16_FULL != 1
#error "LF_Q8O8_16_FULL must be 0 or 1"
#endif
// Low FP16 bits rounded away in the 16-bit triangle attention's keys, values and queries (Hopper, --no-fp8 --approx; NaN and Inf kept).
// 6, 8, 8 = the bits WARP keeps (#1170, there by truncation of shifted keys). Fewer switching bits: clock at the power limit
#ifndef LF_KTRIM16
#define LF_KTRIM16 4
#endif
#ifndef LF_VTRIM16
#define LF_VTRIM16 5
#endif
#ifndef LF_QTRIM16
#define LF_QTRIM16 0
#endif
namespace bytes16 {
template <bool RF3> struct RoundBits {
  static constexpr int k = RF3 ? 6 : LF_KTRIM16;
  static constexpr int v = RF3 ? 8 : LF_VTRIM16;
  static constexpr int q = RF3 ? 8 : LF_QTRIM16;
};
inline bool MODEL = false;      // (the loaded model stores these as bytes: all three of LF_Q16_BYTES, LF_O16_BYTES, LF_T2_BYTES16)
inline bool OWN = false;        // (the same as the model has it: MODEL is false for a fold whose 16-bit pair attention is sparse)
inline bool FULL = false;       // (OpenBind-0 opt-in when LF_Q8O8_16_FULL=1: gates last-block decline, 385..400 Q8/O8, and COL_O8)
inline thread_local bool LAST_BLOCK = false;   // (true on the last Pairformer block: declined by LF_Q8O8_16_FULL for FULL models)
inline bool active() { return MODEL && !(LF_Q8O8_16_FULL && FULL && LAST_BLOCK); }
inline bool colActive() { return (LF_Q8O8_16_FULL ? FULL : MODEL) && !(LF_Q8O8_16_FULL && FULL && LAST_BLOCK); }

#ifndef LF_RND16_HSET
#define LF_RND16_HSET 1
#endif
// Round the two FP16 magnitudes independently. Adding to signed words could round
// 0x7fff (NaN) to -0 or carry from 0xffff into its neighbor. Keep either lane
// unchanged if its rounded magnitude would reach infinity, including 0x7bff.
template <int Drop>
__device__ __forceinline__ uint32_t roundKV16x2(uint32_t u) {
  static_assert(Drop >= 0 && Drop <= 8);
  if constexpr (Drop == 0) return u;
  else {
  constexpr uint32_t one = 0x00010001u;
  constexpr uint32_t bias = ((1u << (Drop - 1)) - 1u) * one;
  constexpr uint32_t mask = ~(((1u << Drop) - 1u) * one);
#if LF_RND16_HSET && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // At the midpoint below 0x7c00 the retained bit is odd, so the tie rounds up.
  // The ordered comparison also excludes NaNs. Preserve their original payload.
  constexpr uint32_t limit = (0x7c00u - (1u << (Drop - 1))) * one;
  uint32_t ok;
  asm("{ .reg .b32 mag;\n"
      "  abs.f16x2 mag, %1;\n"
      "  set.lt.u32.f16x2 %0, mag, %2;\n}"
      : "=r"(ok) : "r"(u), "r"(limit));
  // Keep excluded lanes untouched by gating the addends on ok; a kept lane sums
  // to at most 0xfbff including sign, so low lane never carries into high lane.
  const uint32_t r = u + (ok & bias) + ((u >> Drop) & ok & one);
  uint32_t out;
  asm("lop3.b32 %0, %1, %2, %3, 0xb0;\n" : "=r"(out) : "r"(r), "r"(ok), "r"(mask));
  return out;
#else
  constexpr uint32_t sign = 0x80008000u;
  const uint32_t r = (u & ~sign) + bias + ((u >> Drop) & one);
  // At Drop=8 the largest lane is 0x7fff + 0x80 = 0x807f.
  // Adding 0x400 marks r >= 0x7c00 in bit 15 without carrying out of either lane.
  const uint32_t ok = ~(r + 0x04000400u) & sign;
  const uint32_t change = ok - (ok >> 15);  // 0x7fff for a finite result, 0 otherwise
  return (u & ~change) | (r & change & mask);
#endif
  }
}
}  // namespace bytes16

// 16-bit mode, --approx: the queries, already times the score scale and log2 e, STORED as e4m3 (saturating at 448) and read back as f16;
// every product stays 16-bit. The packed-by-head layout of the 8-bit mode's queries, in the first quarter of qkvg. The wide models'
// (ginw90F16K256, no KV16_BUF) stay by pair: of its 8 C bytes the queries are [0, C), the gates times 16 are [6 C, 7 C), e4m3 both; keys and
// values are f16 in [2 C, 6 C) as ever. For the models FoldBench has passed with it (bytes16::MODEL, set in af3.cu).
#ifndef LF_Q16_BYTES
#define LF_Q16_BYTES 1
#endif
// (the wide form at 256 channels, Protenix-2's: level to -0.5% of the trunk at 400 to 1,202 tokens on an H100, where Mol-1's gains 2.3%: not worth the rounding)
#ifndef LF_Q16_BYTES_256
#define LF_Q16_BYTES_256 0
#endif
// The same for the row attention's output O (128 channels, from the packed kernels' lengths on): written e4m3 in the 8-bit mode's order (each 16
// channels as 0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15; GATE_OUT.gatherE8), widened to f16 in goutgGin90K before its gate and product.
// 1: on (wants a writer in flash90); 2: a test, O written f16 and packed by a kernel of its own
#ifndef LF_O16_BYTES
#define LF_O16_BYTES 1
#endif

#ifndef LF_Q16_SPLIT
#define LF_Q16_SPLIT 1
#endif

namespace bytes16 {
// LOG2E / sqrt(32) followed by FP16 and then the existing 8-bit trim.
// The split is exact only after that final trim. Over every finite half x,
// R8(half(float(x) * scale)) == R8(half(x * A + half(x * B))) for each
// FP32 scale in [0x3e8293e0, 0x3e8293ff]. A = 0x33f8, B = 0x1e28.
// Keep explicit RN and subnormals for the product and the fused multiply-add.
// The high-byte store must see exactly the same split multiply and rounding.
__device__ __forceinline__ uint32_t splitQuery16(uint32_t v0) {
  uint32_t v;
  asm("{ .reg .b32 t;\n"
      "  mul.rn.f16x2 t, %1, %2;\n"
      "  fma.rn.f16x2 %0, %1, %3, t;\n}"
      : "=r"(v) : "r"(v0), "r"(0x1e281e28u), "r"(0x33f833f8u));
  return roundKV16x2<8>(v);
}

template <bool Eligible, class Acc>
__device__ __forceinline__ bool storeSplitQ16(const Acc& acc, float scale, uint32_t base,
                                             uint32_t qA, uint32_t qB) {
#if LF_Q16_SPLIT && defined(__CUDA_ARCH_FEAT_SM90_ALL)
  if constexpr (Eligible) {
    if ((__float_as_uint(scale) & ~31u) != 0x3e8293e0u) return false;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      uint32_t h[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        h[j] = splitQuery16(acc[4 * u + j]);
      }
      const uint32_t ptr = base + ((((u & 2) ? qB : qA) ^ ((u & 1) ? 32u : 0u)) + ((u & 4) ? 8192u : 0u));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(ptr), "r"(h[0]), "r"(h[1]), "r"(h[2]), "r"(h[3]) : "memory");
    }
    return true;
  }
#endif
  return false;
}
}  // namespace bytes16
