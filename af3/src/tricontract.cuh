// The triangle multiplication's bf16 contraction (af3's pair track and ESMFold2's 256-channel one)
#pragma once
#include "common.cuh"
#include "liveplanes.cuh"
#include "tc8_90.cuh"
#include "ctr16pp.cuh"
#include "ctr400s.cuh"
#include "fp8pair.h"
#include "tribean80.h"
#include "trihad64_i8.cuh"
#include "tri_jlm0.cuh"
#include "trimul_mx_rhad64.cuh"
#include "trimul_mx_rhad64_i4.cuh"
#include "trimul_pure32_i8.h"
#include "tri_quad.h"
#include "mx8tri12host.cuh"
#include "triprod8w_host.cuh"
#include "triprod16_sm12host.cuh"

#if LF_TRI_JLM0 && LF_TRI_JLM0_GRAM > 0 && defined(LF_AF3_MAIN_TU)
namespace tri_jlm0 {
// The Gram mask is consumed only on the I4 path. Keep the producer checks
// behind the same build, scratch and shape gates, without probing kernels here.
inline unsigned* producerOvfSlot(int np, size_t cs, int C) {
#if LF_TRI_MX_I4 && (LF_TRI_MX_I4_RHO_MILLI == 0 || LF_TRI_MX_RHAD64_I8)
  if (SCRATCH_NS || !approxAllowed(2) || !int8Asked() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD ||
      C > 128 || !trimul_mx_rhad64_i4::eligible(ccOf(), np, cs, C)) return nullptr;
#if LF_TRI_MX_I4_RHO_MILLI > 0
  if (!trimul_mx_rhad64::eligible(ccOf(), np, cs, C)) return nullptr;
#endif
  if (!capturingNow()) (void)fl90::pvOvfDev();
  unsigned* ovf = fl90::pvOvfSlot();
  if (ovf) fl90::PV_HACC_USED = true;
  return ovf;
#else
  (void)np; (void)cs; (void)C;
  return nullptr;
#endif
}
}  // namespace tri_jlm0
#endif

// The bf16 contraction, one np x np GEMM per channel. cuBLAS's default picks a 64x256 tile from
// np 152 to 392 (cuBLAS 12, A100), where a 128x128 tile is up to a quarter faster - 66.5 against
// 84.7 us at np 264 (261 tokens), 83 against 111 at 336, 31 against 39 at 200 - and level at 360
// and up, where the default takes it itself; below ~192 the default wins. So there, cuBLASLt with
// the heuristic list's first 128x128 candidate: a fixed rule, never a timing, so the choice (and
// the output) is the same every run.
// planAll (ESMFold2, whose single trunk pass has no CUDA graph to hide host time): a cached cuBLASLt plan
// at every np - cuBLASLt's own first candidate outside the 128x128 window - because cuBLAS's per-call
// choice for a bf16 batched GEMM cost ~60 us of host a call (ESMFold2 at 261 tokens: 11.5 ms of idle GPU)
// A bf16 batched GEMM (bf16 out, f32 accumulation), as cublasGemmStridedBatchedEx - but past 1e10 multiply-adds a
// channel with the algorithm cuBLASLt's heuristic picks for ONE channel's GEMM, run over the batch: there cuBLAS 12's
// batched heuristic (A100) turns to 64x64 tiles at 80-150 TFLOP/s, where the single-matrix pick (a 256x128 or 128x256
// tile, 15 stages) runs the whole batch at 260-277 - a 6,916-token fold's blocks (6928 x 872 x 6928, 128 channels) 135
// -> 39 ms, np 5000 whole 88 -> 29 ms per 32 channels, level at np 2976. A plan a shape, cached; the choice is
// cuBLASLt's own list, never a timing
// ...and where that one-channel plan starts, by card. The A10G (8.6) and the L40S (8.9) run cuBLAS's batched pick far below
// their peak from np ~1,200 and ~1,400, where the one-channel pick does not: an A10G at 128 channels np 1,200 8.50 -> 7.64 ms,
// 1,504 17.6 -> 13.2, 2,000 44.3 -> 31.5; an L40S np 1,408 4.87 -> 4.49 ms, 2,000 16.2 -> 11.6 (256 channels 33.7 -> 23.0),
// both arms the same at every np from 1,200 / 1,400 to 2,112, 128 and 256 channels (standalone, 2026-12-22). Below those it is
// mixed (an L40S's np 1,312 4.6% slower), and an A100 or H100 gains nothing at any np, so they keep 1e10.
// --define=LF_TC_ONE_CARD=0: 1e10 on every card
#ifndef LF_TC_ONE_CARD
#define LF_TC_ONE_CARD 1
#endif
inline double oneChannelFrom() {
  static const double from = [] {
    const int cc = ccOf();
    if (LF_TC_ONE_CARD && cc == 86) return 1.7e9;      // np 1,200 (1.73e9) on; 1,104 (1.35e9) off
    if (LF_TC_ONE_CARD && cc == 89) return 2.7e9;      // np 1,400 (2.74e9) on; 1,312 (2.26e9) off
    return 1e10;
  }();
  return from;
}
// ...and a small Blackwell card (an RTX PRO 4000, sm_120, 70 SMs): square planes of 152 to 1,408 take a tile by np. Below np 696 cuBLAS's
// batched pick there is mostly 32 x 32 and the batched offers hold nothing over 64 x 64, so the larger tiles come from one channel's. 128
// channels, both arms, us a call, cuBLAS / this: np 200 105, 145 / 73, 74; 400 577, 822 / 338, 327; 600 2,301, 2,788 / 1,207, 1,078; 1,008
// 4,575, 3,939 / 3,133, 3,037; 1,408 10,034, 9,983 / 7,689, 7,517. The table is that card's, not timed at another SM count. The bytes are
// cuBLAS's own but where np % 64 is 40 or 56 below 576 (last digits of a few hundred values a plane, both as far from float64's).
// --define=LF_TC_SM12_TILES=0: off
#ifndef LF_TC_SM12_TILES
#define LF_TC_SM12_TILES 1
#endif
// ...and an H100 or H200 of 132 SMs, more than 128 channels: cuBLAS's own pick for the 16-bit product is 6 to 37% behind the best offer at
// most sizes, and the rows' stride matters as much as the tile. M x M x M at 256 channels, us a call, cuBLAS on rows of M rounded to 16 /
// the best offer on rows rounded to 64: 400 121 / 99, 648 458 / 291, 800 591 / 461, 1,000 964 / 770, 1,200 1,555 / 1,342, 1,400 2,357 /
// 2,053; every M from 200 to 1,408 in 8s, the median of four rounds in both orders, 12.5% less on average. The pair's tile grid runs
// flat only over planes with no padding, though (triin90.cuh's Grid), which is worth more than the stride below about 900 tokens: `pad`
// says which. {tile on rows of 64, tile on rows of M, pad}, M = 200, 208 ... 1,408; tile 0: cuBLAS's pick.
// --define=LF_TRI16_LD=0: off; 2: pad wherever a plane is not already flat on rows of 64 (a control)
#ifndef LF_TRI16_LD
#define LF_TRI16_LD 1
#endif
struct Tri16At { short padded, flat; bool pad; short flatNT = 0; };
inline const Tri16At* tri16At(int m) {
  static const Tri16At T[] = {
      {330,211,0}, {331,412,0}, {332,217,0}, {220,333,0}, {223,223,0}, {226,20,0}, {20,229,0}, {15,15,0}, {323,178,0}, {323,235,0}, {239,184,0}, {239,151,0},
      {325,188,0}, {325,243,0}, {0,0,1}, {0,0,0}, {251,0,0}, {0,166,0}, {0,0,0}, {0,0,0}, {33,259,0}, {0,0,0}, {0,0,0}, {209,209,0},
      {330,211,0}, {330,333,0}, {331,217,0}, {331,333,0}, {333,184,0}, {333,333,0}, {333,0,1}, {334,334,0}, {0,224,0}, {28,0,0}, {0,23,0}, {0,195,0},
      {417,417,0}, {20,23,0}, {21,24,0}, {20,20,0}, {459,145,0}, {460,467,0}, {166,0,1}, {151,151,0}, {166,184,1}, {166,151,0}, {151,0,1}, {209,209,0},
      {407,423,0}, {29,29,0}, {407,423,0}, {30,29,0}, {29,197,1}, {30,29,0}, {29,0,1}, {29,29,0}, {197,197,0}, {197,197,0}, {197,197,0}, {197,197,0},
      {201,201,1}, {0,201,0}, {201,201,1}, {184,184,0}, {184,495,0}, {406,0,0}, {459,24,0}, {20,151,0}, {189,24,0}, {20,32,0}, {407,24,1}, {20,20,0},
      {29,29,1}, {30,0,0}, {29,197,1}, {30,30,0}, {197,197,1}, {197,419,0}, {197,197,1}, {197,197,0}, {406,406,1}, {184,421,0}, {184,356,1}, {184,184,0},
      {29,414,1}, {201,414,1}, {189,414,1}, {29,29,0}, {29,32,0}, {458,458,0}, {29,194,0}, {458,458,0}, {151,0,1}, {458,458,1}, {151,0,1}, {29,29,0},
      {197,24,0}, {184,500,0}, {197,230,0}, {197,197,0}, {184,23,1}, {184,23,1}, {201,0,1}, {20,20,0}, {201,0,0}, {201,470,0}, {201,201,1}, {201,201,0},
      {32,32,1}, {0,0,1}, {413,32,1}, {29,29,0}, {166,139,1}, {166,460,0}, {166,0,1}, {29,0,0}, {32,154,0}, {184,0,1}, {32,154,1}, {184,184,0},
      {201,0,0}, {197,0,0}, {0,0,1}, {201,201,0}, {201,0,1}, {201,0,1}, {201,0,1}, {201,201,0}, {409,417,0}, {409,201,0}, {0,0,0}, {0,0,0},
      {0,0,0}, {30,0,1}, {0,0,1}, {29,29,0}, {166,460,1}, {166,0,1}, {166,460,1}, {458,458,0}, {166,460,1}, {460,0,1}, {460,458,1}, {201,201,0},
      {415,415,1}, {409,409,0}, {201,0,1}, {201,201,1}, {409,0,1}, {409,416,1}, {201,416,1}, {201,201,0},
  };
  static_assert(sizeof(T) / sizeof(T[0]) == (1408 - 200) / 8 + 1);
  static const bool on = LF_TRI16_LD && ccOf() == 90 && gemm16Sms() >= 128;
#ifndef LF_TRI16_1209
#define LF_TRI16_1209 1
#endif
  if (on && m >= 200 && m <= 1408 && m % 8 == 0) {
    // cuBLASLt 12.9+ (CUDA 12.9) H100 80GB HBM3 overrides (31/152 entries verified >=2.0% faster on
    // TN+NT [pad==0] or TN [pad==1] in 5-round bidirectional median-of-5 sweep; same `pad` column so
    // tri16Ld is unchanged; m%64==0 entries set padded==flat matching bf16Tile()).
    static const Tri16At T1209[] = {
      {330,211,0}, {331,412,0}, {332,217,0}, {220,333,0}, {223,223,0}, {226,20,0}, {20,229,0}, {15,15,0}, {323,178,0}, {323,235,0}, {239,184,0}, {239,151,0},
      {325,188,0}, {325,243,0}, {0,0,1}, {0,0,0}, {251,0,0}, {0,166,0}, {0,0,0}, {0,0,0}, {33,259,0}, {0,0,0}, {0,0,0}, {209,209,0},
      {330,211,0}, {330,333,0}, {331,217,0}, {331,333,0}, {333,184,0}, {333,333,0}, {333,0,1}, {334,334,0}, {0,224,0}, {28,0,0}, {0,23,0}, {0,195,0},
      {417,417,0}, {20,23,0}, {21,24,0}, {19,19,0}, {459,145,0}, {460,467,0}, {32,0,1}, {151,151,0}, {32,184,1}, {166,151,0}, {151,0,1}, {32,32,0},
      {407,423,0}, {29,29,0}, {407,423,0}, {30,29,0}, {29,197,1}, {30,29,0}, {29,0,1}, {29,29,0}, {197,197,0}, {197,197,0}, {197,197,0}, {197,197,0},
      {201,201,1}, {0,201,0}, {201,201,1}, {184,184,0}, {184,24,0}, {406,0,0}, {459,24,0}, {20,151,0}, {189,24,0}, {20,32,0}, {407,24,1}, {32,32,0},
      {29,29,1}, {30,0,0}, {29,197,1}, {30,421,0}, {197,197,1}, {197,419,0}, {197,197,1}, {197,197,0}, {406,406,1}, {184,421,0}, {184,356,1}, {184,240,0},
      {201,414,1}, {201,414,1}, {189,414,1}, {165,165,0}, {29,32,0}, {458,465,0}, {29,194,0}, {458,458,0}, {151,0,1}, {458,458,1}, {151,0,1}, {29,29,0},
      {197,230,0}, {184,500,0}, {197,230,0}, {197,197,0}, {184,23,1}, {184,23,1}, {20,0,1}, {20,20,0}, {201,0,0}, {201,470,0}, {154,201,1}, {201,201,0},
      {32,32,1}, {0,0,1}, {413,32,1}, {209,209,0}, {166,139,1}, {166,194,0}, {166,0,1}, {29,0,0}, {32,154,0}, {184,0,1}, {32,154,1}, {184,184,0},
      {201,0,0}, {197,0,0}, {0,0,1}, {201,195,0}, {227,0,1}, {201,0,1}, {501,0,1}, {201,201,0}, {409,417,0}, {409,195,0}, {0,0,0}, {0,0,0},
      {0,248,0}, {30,0,1}, {0,0,1}, {29,29,0}, {460,460,1}, {460,0,1}, {460,460,1}, {458,209,0}, {460,460,1}, {460,0,1}, {460,458,1}, {209,209,0},
      {415,415,1}, {409,419,0}, {415,0,1}, {421,201,1}, {409,0,1}, {409,416,1}, {409,416,1}, {201,201,0},
    };
    static_assert(sizeof(T1209) / sizeof(T1209[0]) == sizeof(T) / sizeof(T[0]));
#ifndef LF_TRI16_1300
#define LF_TRI16_1300 1
#endif
    // cuBLASLt 13.x (CUDA 13.0+, verified at 130101) H100 80GB HBM3 table: full 152-size sweep
    // (exact ld*ld, ws=0, 16+16 offers, splitk==1) with independent flatNT column and calibrated
    // pad rule preserving T1209 pad=1 entries and upgrading pad=0->1 where 2*T_p beats T_f+N_f
    // past the measured (1.8% + edge-waste) pair-kernel stride overhead (disable: LF_TRI16_1300=0).
    static const Tri16At T1300[] = {
      {330,211,0,221}, {331,412,0,221}, {332,217,0,221}, {333,333,0,221}, {334,223,0,20}, {335,226,0,20}, {336,229,0,20}, {17,17,0,20},
      {323,178,0,458}, {323,235,0,458}, {239,184,0,458}, {239,151,0,340}, {325,188,0,194}, {243,243,0,194}, {193,193,1,194}, {193,193,0,347},
      {251,251,0,347}, {251,166,0,32}, {255,255,0,255}, {151,255,0,32}, {33,259,0,32}, {329,32,0,32}, {208,32,0,32}, {209,209,0,209},
      {330,266,1,220}, {330,330,1,220}, {332,214,1,220}, {331,333,0,220}, {333,184,0,414}, {333,333,0,414}, {334,220,1,414}, {334,334,0,24},
      {415,415,0,24}, {28,24,0,195}, {23,24,0,23}, {23,195,0,195}, {23,230,0,23}, {23,23,0,23}, {23,24,0,23}, {20,20,0,23},
      {459,145,1,209}, {166,467,1,209}, {166,32,1,209}, {151,151,0,458}, {166,184,1,421}, {166,151,0,209}, {151,185,1,209}, {209,209,0,116},
      {407,423,1,248}, {29,29,1,248}, {407,423,1,248}, {29,29,0,29}, {29,197,1,248}, {30,29,0,248}, {29,247,1,248}, {29,29,0,20},
      {197,197,1,221}, {197,197,1,221}, {197,197,1,221}, {197,197,0,414}, {201,201,1,24}, {201,201,0,23}, {201,201,1,24}, {184,184,0,31},
      {184,24,1,24}, {184,416,1,24}, {459,24,1,24}, {29,29,0,23}, {189,230,0,24}, {20,24,0,24}, {189,24,1,24}, {20,20,0,20},
      {29,197,1,421}, {29,29,1,421}, {29,29,1,421}, {29,421,1,421}, {197,197,1,421}, {236,236,0,240}, {197,197,1,421}, {197,197,0,248},
      {406,184,1,414}, {406,421,1,421}, {406,356,1,414}, {184,240,1,421}, {29,414,1,414}, {409,414,1,414}, {221,414,1,221}, {29,29,0,248},
      {29,32,1,195}, {458,209,1,465}, {29,194,1,195}, {151,458,0,209}, {29,194,1,195}, {151,209,1,209}, {151,194,1,195}, {29,29,0,209},
      {197,230,1,23}, {406,24,1,24}, {184,230,1,23}, {197,201,1,23}, {184,23,1,23}, {184,23,1,23}, {201,24,1,23}, {20,20,0,20},
      {201,162,1,32}, {201,470,1,154}, {201,201,1,32}, {201,201,1,32}, {32,32,1,194}, {419,236,1,421}, {413,32,1,194}, {209,209,0,209},
      {166,139,1,465}, {460,465,1,194}, {166,139,1,194}, {465,465,0,194}, {154,154,0,209}, {184,421,1,421}, {154,154,1,209}, {184,184,0,31},
      {201,224,1,248}, {197,227,1,248}, {408,23,1,24}, {201,502,1,195}, {201,227,1,24}, {201,227,1,502}, {201,501,1,24}, {201,201,0,24},
      {409,230,1,23}, {201,195,1,24}, {417,230,1,195}, {502,502,0,502}, {195,502,0,502}, {30,502,1,23}, {195,195,1,502}, {29,29,0,248},
      {460,460,1,209}, {166,209,1,209}, {460,460,1,209}, {458,209,1,209}, {166,460,1,209}, {166,467,1,209}, {166,460,1,209}, {209,209,0,209},
      {415,415,1,421}, {201,419,1,421}, {415,415,1,240}, {201,201,1,240}, {409,415,1,240}, {409,416,1,421}, {409,416,1,421}, {201,201,0,23},
    };
    static_assert(sizeof(T1300) / sizeof(T1300[0]) == sizeof(T) / sizeof(T[0]));
    static const bool v1300 = LF_TRI16_1300 && cublasLtGetVersion() >= 130000;
    static const bool v1209 = LF_TRI16_1209 && cublasLtGetVersion() >= 120900;
    return v1300 ? &T1300[(m - 200) / 8] : v1209 ? &T1209[(m - 200) / 8] : &T[(m - 200) / 8];
  }
  return nullptr;
}
// The row stride of a 256-channel 16-bit product's planes for n tokens (np: the stride without this rule)
inline int tri16Ld(int n, int np) {
  const int m = (n + 7) / 8 * 8;
  const Tri16At* t = tri16At(m);
  if (!t) return np;
  return n == m && !(LF_TRI16_LD == 2 ? n % 64 != 0 : t->pad) ? n : (n + 63) / 64 * 64;
}
// ...and a large RTX 50 or RTX PRO card (sm_120, timed on an RTX PRO 6000 of 188 SMs), square planes from 200: cuBLAS's own pick for the batch
// is a 32 x 32 tile up to 690 and a 64 x 64 one above, and the batch's offers hold better: cuBLASLt's 15 (64 x 64) below 696, 19 (64 x 256) above. 128 channels, A^T B and A B^T, ms a call, cuBLAS / this:
// 200 0.032, 0.047 / 0.024, 0.024; 400 0.18, 0.29 / 0.09, 0.09; 608 0.56, 0.82 / 0.29, 0.28; 800 0.63, 0.57 / 0.56, 0.56; 1,008 1.33, 1.14 /
// 0.93, 0.88; 1,408 at 256 channels 6.20, 5.92 / 4.77, 4.26. Every plane from 200 to 1,408 in 8s, the median of three rounds in both orders:
// 31% less on average for A^T B and 39% for A B^T, 1% behind the best offer. `nt`: A B^T. --define=LF_TC_BIG12_TILES=0: off
#ifndef LF_TC_BIG12_TILES
#define LF_TC_BIG12_TILES 1
#endif
#ifndef LF_B200_BF16_1209
#define LF_B200_BF16_1209 1
#endif
LF_ONCE_T int bf16TileBig(bool nt, int m, int batch = 0)
#if LF_BODY_T
{
  // B200 (sm_100, C<=128) cuBLASLt 12.9.x (verified at cublasLtGetVersion() == 120901, CUDA 12.9.86)
  // zero-workspace splitk=1 overrides (5-round bidirectional median-of-5, >=3.0% faster than default).
  if (LF_B200_BF16_1209 && ccOf() == 100 && batch > 0 && batch <= 128 && m >= 208 && m <= 1408 && m % 16 == 0) {
    static const bool v1209 = [] { const size_t v = cublasLtGetVersion(); return v >= 120900 && v < 130000; }();
    if (v1209) {
      static const short TN[][2] = {
          {208, 414}, {224, 221}, {240, 416}, {256, 20}, {288, 183}, {304, 29}, {336, 408}, {352, 409},
          {368, 32}, {400, 331}, {448, 29}, {464, 23}, {544, 32}, {592, 29}, {624, 29}, {656, 23},
          {688, 23}, {912, 23}, {928, 23}, {944, 23}, {1296, 32}, {1328, 32}, {1360, 416}, {1376, 23},
          {1408, 23},
      };
      static const short NT[][2] = {
          {208, 414}, {224, 414}, {240, 20}, {256, 20}, {272, 479}, {288, 479}, {304, 29}, {320, 194},
          {336, 20}, {352, 32}, {368, 32}, {384, 31}, {400, 333}, {416, 23}, {448, 23}, {480, 23},
          {528, 151}, {544, 151}, {560, 209}, {640, 248}, {832, 20}, {896, 32}, {912, 23}, {928, 23},
          {944, 23}, {960, 23}, {1040, 428}, {1056, 428}, {1344, 23}, {1360, 23}, {1376, 23}, {1392, 23},
          {1408, 23},
      };
      const auto find = [&](const auto& tbl) { for (const auto& e : tbl) if (e[0] == m) return (int)e[1]; return 0; };
      if (const int t = nt ? find(NT) : find(TN)) return t;
    }
  }
#ifndef LF_B200_BF16_C256_1209
#define LF_B200_BF16_C256_1209 1
#endif
  // B200 (sm_100, C=256) cuBLASLt 12.9.x (measured 120901, CUDA 12.9.86) zero-workspace splitk=1 overrides:
  // 5-round bidirectional median-of-5 sweep, >=2.0% faster than default offer 0 (NO_OFFER=0).
  // TN: 24/76 wins (24.456 -> 23.747 ms, -2.90%); NT: 14/76 wins (24.622 -> 24.157 ms, -1.89%).
  if (LF_B200_BF16_C256_1209 && ccOf() == 100 && batch >= 256 && m >= 208 && m <= 1408 && m % 16 == 0) {
    static const bool v1209 = [] { const size_t v = cublasLtGetVersion(); return v >= 120900 && v < 130000; }();
    if (v1209) {
      static const short TN256[][2] = {
          {224, 414}, {336, 408}, {400, 331}, {432, 23}, {464, 23}, {560, 151}, {576, 535}, {592, 29},
          {624, 29}, {656, 23}, {688, 23}, {784, 433}, {800, 194}, {912, 23}, {928, 23}, {944, 23},
          {1168, 416}, {1200, 416}, {1296, 32}, {1328, 32}, {1344, 32}, {1360, 419}, {1376, 201}, {1408, 201},
      };
      static const short NT256[][2] = {
          {272, 340}, {288, 340}, {528, 209}, {544, 32}, {640, 20}, {784, 465}, {832, 20}, {896, 32},
          {912, 23}, {928, 23}, {944, 23}, {960, 23}, {1040, 428}, {1056, 428},
      };
      const auto find = [&](const auto& tbl) { for (const auto& e : tbl) if (e[0] == m) return (int)e[1]; return 0; };
      if (const int t = nt ? find(NT256) : find(TN256)) return t;
    }
  }
  if (LF_TC_BIG12_TILES && ccOf() == 120 && gemm16Sms() >= 150 && m >= 200 && m <= 1408) {
    if (m < 696) return 15;
    // (an RTX 5090, 170 SMs, loses with 19 there: OpenBind-0's trunk +0.6% at 700 tokens, +2.5% at 800; -0.7% at 900, -2.0% at 1,000. R's timings)
    if (gemm16Sms() < 180 && m <= 880) return 0;
    if (m > 1152 && m <= 1240) return 20;
    return nt && m > 1344 ? 21 : 19;
  }
  // ...and a large sm_89 card (an L40S, 142 SMs), from 696, where cuBLAS's own pick turns to a 64 x 64 tile: a 128 x 64 one, a 128 x 128 where m is
  // an odd multiple of 8. 128 channels, A^T B and A B^T, ms a call: 800 1.38, 1.36 / 1.06, 0.98; 1,008 2.61, 2.47 / 1.90, 1.75; 1,200 4.03, 4.22 /
  // 3.23, 3.07; 1,408 6.72, 6.15 / 4.43, 4.60; 20 to 34% less at the multiples of 16 the planes have. QWEN3 found cuBLAS's pick behind on an
  // RTX 4500 Ada (60 SMs), where this table is not timed. --define=LF_TC_BIG89_TILES=0: off
#ifndef LF_TC_BIG89_TILES
#define LF_TC_BIG89_TILES 1
#endif
  // (to 1,392: from 1,408 on oneChannelFrom's plan is the faster one, 1 to 2% of a 1,400-token trunk on MAIZE's L40S)
  if (LF_TC_BIG89_TILES && ccOf() == 89 && gemm16Sms() >= 100 && m >= 696 && m < 1408) return m % 16 ? 20 : 18;
  return 0;
}
#else
;
#endif
// Small Ada (sm_89, <=72 SMs, e.g. RTX 4070 Ti SUPER 66 SMs / RTX 4070 Ti 60 SMs): cuBLASLt's default batched pick falls to 64x64 (tile 15)
// for square bf16 triangle contractions from np>=696, losing 1.15-2.55x across C=128/256 and both out_TN/inc_NT.
// By default m=1408 keeps the baseline oneChannelFrom() selection.
// Off: --define=LF_BF16_TRI_SM89_SMALL=0
#ifndef LF_BF16_TRI_SM89_SMALL
#define LF_BF16_TRI_SM89_SMALL 1
#endif
#ifndef LF_BF16_TRI_SM89_TN1408
#define LF_BF16_TRI_SM89_TN1408 0
#endif
#if LF_BF16_TRI_SM89_TN1408 != 0 && LF_BF16_TRI_SM89_TN1408 != 1
#error "LF_BF16_TRI_SM89_TN1408 must be 0 or 1"
#endif
#ifndef LF_BF16_TRI_SM89_TN1088
#define LF_BF16_TRI_SM89_TN1088 0
#endif
#if LF_BF16_TRI_SM89_TN1088 != 0 && LF_BF16_TRI_SM89_TN1088 != 1
#error "LF_BF16_TRI_SM89_TN1088 must be 0 or 1"
#endif
struct Bf16Sm89Pick { int tile, fallback; bool oneFirst; };
inline Bf16Sm89Pick bf16TileSm89Small(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, int batch) {
  if (!LF_BF16_TRI_SM89_SMALL || m != n || n != k || ccOf() != 89 || gemm16Sms() > 72) return {0, 0, false};
  if (m > 1088 && m < 1408) {
    // On 60 SMs, 128x128 wins for NT when the last 256-row tile is at most half full.
    if (ta == CUBLAS_OP_N && tb == CUBLAS_OP_T && batch == 128 && gemm16Sms() == 60 &&
        m % 16 == 0 && ((m + 127) / 128) % 2) return {20, 24, true};
    return {24, 20, true};
  }
  // On 60 SMs tile 20 also wins on the three 8-aligned planes immediately below 608.
  if (m >= (gemm16Sms() == 60 ? 584 : 608) && m <= 1088) return {20, 0, true};
  if (ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && m >= 304 && m <= 576) return {18, 0, false};
  return {0, 0, false};
}
// 80-SM consumer Ada (sm_89, timed on stock RTX 4080 SUPER, fmla32=1, CUDA 12.8.1; extends #576's small-Ada selector):
// Strictly scoped to measured gemm16Sms()==80, BF16 inputs/output (CUDA_R_16BF), C=128, !fp8Tensor(), !proc().f32,
// and lfmath::allowApprox() (tile-order change is non-byte-exact at 304/400/1000/1089).
// Default OFF (--define=LF_BF16_TRI_SM89_MID=1 enables).
#ifndef LF_BF16_TRI_SM89_MID
#define LF_BF16_TRI_SM89_MID 0
#endif
inline Bf16Sm89Pick bf16TileSm89Mid(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, int batch,
                                    cudaDataType abd, cudaDataType cd) {
  (void)ta; (void)tb;
  if (!LF_BF16_TRI_SM89_MID || !lfmath::allowApprox() || proc().f32 || fp8Tensor() ||
      abd != CUDA_R_16BF || cd != CUDA_R_16BF || m != n || n != k || (m & 15) != 0 || batch != 128 ||
      ccOf() != 89 || gemm16Sms() != 80)
    return {0, 0, false};
  if (m >= 304 && m <= 464) return {15, 0, false};
  if (m >= 528 && m <= 688 && ((m - 1) & 127) < 64) return {18, 0, false};
  if ((m >= 1008 && m <= 1168 && ((m - 1) & 127) >= 64) || m == 1408) return {20, 0, false};
  return {0, 0, false};
}
// Ampere sm_86 (<=72 SMs, e.g. RTX A4000 48 SMs): cuBLAS default batched pick stays on 64x128 (tile 17)
// across np=512..1408, losing 1.10-1.44x vs zero-workspace cuBLASLt tiles 20 (128x128) and 24 (256x128).
// An RTX 3090 (82 SMs) too, with the same table: OpenBind-0 --no-fp8 --approx, 1,000 tokens, 12 mirrored pairs,
// trunk -0.9%, fold -0.6%; 600 within noise. The other cards above 72 SMs (3080 Ti 80, A40 and 3090 Ti 84) are untimed.
// Off: --define=LF_BF16_TRI_SM86=0
#ifndef LF_BF16_TRI_SM86
#define LF_BF16_TRI_SM86 1
#endif
inline Bf16Sm89Pick bf16TileSm86(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k) {
  if (!LF_BF16_TRI_SM86 || m != n || n != k || ccOf() != 86 || (gemm16Sms() > 72 && gemm16Sms() != 82)) return {0, 0, false};
  // 82 SMs from 640: a plane whose last 128-row tile is at most half full (m % 128 in 1..64) goes faster in 64 x 64 tiles, any
  // other in 128 x 128, batched offers first. Every zero-workspace offer timed alone on an RTX 3090, planes 640-1,408 in steps of
  // 16, both directions: within 0.1% of the fastest pick this table can name, 6% under the 48-SM table below (11% at 800).
  if (gemm16Sms() == 82 && m >= 640 && m <= 1408) return {(m % 128) && m % 128 <= 64 ? 15 : 20, 0, false};
  if (m >= 992 && m <= 1408) return {24, 20, true};
  if (m >= 640 && m < 992) return {20, 0, false};
  if (m >= 512 && m < 640) return {20, 0, true};
  if (ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && m >= 192 && m <= 256) return {20, 0, true};
  return {0, 0, false};
}
// A plane under 640 tokens there is a multiple of 16 as well (from 640 it is on every card): the odd multiples of 8 take 20 to 45% longer than the
// next even one (584 0.37 ms, 592 0.29; 600 0.41, 608 0.29)
// On RTX 4090 and RTX 6000 Ada the same padding saves 2.0/3.1/3.9% and 1.1/2.5/2.0% respectively
// on whole 16-bit OpenBind-0 folds at 408/520/568 tokens. Keep the smaller planes (328 to 376 can be slower).
// 1: these two SM counts from 401 tokens. 2: every sm_89 from 257 for tuning. 0: off.
#ifndef LF_TRI_PAD16_SM89
#define LF_TRI_PAD16_SM89 1
#endif
// Two independent A30 experiments. Only AF3 asks for the extra padding.
// The 400-wide plan can also affect unpadded AF2 and ESMFold2 calls.
#ifndef LF_TRI_PAD16_SM80
#define LF_TRI_PAD16_SM80 0
#endif
#ifndef LF_TRI_WIN400_SM80
#define LF_TRI_WIN400_SM80 0
#endif
#if LF_TRI_PAD16_SM80 < 0 || LF_TRI_PAD16_SM80 > 1
#error "LF_TRI_PAD16_SM80 must be 0 or 1"
#endif
#if LF_TRI_WIN400_SM80 < 0 || LF_TRI_WIN400_SM80 > 1
#error "LF_TRI_WIN400_SM80 must be 0 or 1"
#endif
inline bool triWindow128(int np) {
  return (np >= 200 && np <= 352) || (LF_TRI_WIN400_SM80 && np == 400 && ccOf() == 80);
}
inline bool triPlane16(int n, bool af3Plane = false) {
  if (n >= 640 || (LF_TC_BIG12_TILES && n >= 200 && ccOf() == 120 && gemm16Sms() >= 150)) return true;
  if (af3Plane && LF_TRI_PAD16_SM80 && n >= 385 && ccOf() == 80) return true;
  if (!af3Plane || !LF_TRI_PAD16_SM89 || n <= (LF_TRI_PAD16_SM89 == 2 ? 256 : 400) || ccOf() != 89) return false;
  const int sms = gemm16Sms();
  return LF_TRI_PAD16_SM89 == 2 || sms == 128 || sms == 142;
}
inline int bf16Tile(int m, int n, int k, int ld = 0, int batch = 0, bool nt = false) {
  if (m == n && n == k) if (const int t = bf16TileBig(nt, m, batch)) return t;
  if (m == n && n == k && batch > 128) {
    if (const Tri16At* t = tri16At(m)) {
      const int tile = (nt && ld == m && t->flatNT) ? t->flatNT : ld == (m + 63) / 64 * 64 ? t->padded : ld == m ? t->flat : 0;
      if (tile) return tile;
    }
  }
  if (!LF_TC_SM12_TILES || m != n || n != k || m < 152 || m > 1408 || ccOf() != 120 || gemm16Sms() >= 150) return 0;
  return m > 1152 ? 23 : m > 608 ? 20 : m > 448 || (m > 336 && m % 16) ? 18 : 15;
}
// V100, fused 128-channel triangle. The operands and product use f16, the sum f32.
// Pair storage is independent (P16 in pair16.h). 1 selects the scored model/precision arms.
// 0 keeps bf16. 2 uses the experimental global scale for all models on sm_70.
#ifndef LF_TRI_F16_AB
#define LF_TRI_F16_AB 1
#endif
// LF_TRI_AB_SCALE_LOG2: the power of two the f16 arm divides the product by before writing it, so that a
// product of sums stays inside f16's range.  The centre norm's epsilon shrinks with the variance, i.e. by
// the square of that divisor, which is why both come from this one number.  0 disables the divisor - only
// for a forced-overflow test, not for running.
#ifndef LF_TRI_AB_SCALE_LOG2
#define LF_TRI_AB_SCALE_LOG2 5
#endif
static_assert(LF_TRI_AB_SCALE_LOG2 >= 0 && LF_TRI_AB_SCALE_LOG2 < 32, "triangle scale needs a valid unsigned shift");
// R14 used a separate scale on OpenBind-0. Preserve the old scale on
// Boltz-2 and RoseTTAFold3, and the forced-scale experiments in mode 2.
#ifndef LF_TRI_OB0_SM70
#define LF_TRI_OB0_SM70 1
#endif
// Native sm_75 only. Opt in separately until the two-warp output is timed
// and scored. The stock BF16 fit check remains unchanged on every card.
#ifndef LF_TRI_OB0_SM75
#define LF_TRI_OB0_SM75 0
#endif
#if LF_TRI_OB0_SM75 && LF_TRI_F16_AB == 1
inline LF_TLS bool TRI_F16_AB_T4 = false;
#endif
inline LF_TLS bool TRI_F16_AB_R14 = false;
inline LF_TLS bool TRI_F16_AB_MODEL = false;
inline bool triF16Ab() { return LF_TRI_F16_AB && TRI_F16_AB_MODEL && ccOf() == 70; }
// GENIE (#2306). Optional one-time search per square contraction plan, for SM90 with at least 128 SMs.
// BF16 only. A fresh process pays for the search, so leave it off by default.
#ifndef LF_TRI16_TUNE
#define LF_TRI16_TUNE 0
#endif
#if LF_BODY_T && LF_TRI16_TUNE
inline bool triTuneDevice() { return ccOf() == 90 && gemm16Sms() >= 128; }
// The timed pick (the tri16 tuner). run(i) enqueues one call of candidate i (-1: the incumbent) and says whether it ran.
// A burst (one warm-up, the least of two runs) finds the candidates 10% or more ahead of the incumbent; the best two of those must then
// stay 8% ahead in steady 150 ms windows, alternating with it after 300 ms of warm-up. A burst alone misjudges a tile the card's power
// limit slows: 16-bit tile 29 at 2,560 NT is 3.5% ahead in a burst and 46% behind in steady windows, and the fold agrees (+6.2%); the
// steady windows rank every case timed (1,232 to 2,560) as the fold does. So only a plan that is far behind is replaced - 16-bit
// 1,936 TN's first offer (tile 467) runs 42% behind cuBLAS's own pick. Returns the candidate to keep, or -1. Every call's result counts:
// a candidate that fails once, in its burst or its windows, is dropped; if the incumbent fails once, the selection stops and returns -1.
template <class Run> inline int tunedPick(int n, Run&& run, float* inc = nullptr, float* gain = nullptr) {
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  constexpr float FAIL = -1.f;
  auto burst = [&](int i) {
    float t = 1e30f;
    for (int r = 0; r < 3; ++r) {
      CK(cudaEventRecord(e0, STREAM));
      if (!run(i)) { CK(cudaStreamSynchronize(STREAM)); return FAIL; }
      CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
      float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
      if (r) t = std::min(t, ms);
    }
    return t;
  };
  auto window = [&](int i, float ms) {
    int calls = 0; float el = 0;
    CK(cudaEventRecord(e0, STREAM));
    while (el < ms) {
      if (!run(i) || !run(i)) { CK(cudaStreamSynchronize(STREAM)); return FAIL; }
      calls += 2;
      CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&el, e0, e1));
    }
    return el / calls;
  };
  int pick = -1; float best = 0.92f;
  const float b0 = burst(-1);
  bool stop = b0 == FAIL;
  std::vector<std::pair<float, int>> fast;
  for (int i = 0; i < n && !stop; ++i) { const float t = burst(i); if (t != FAIL && t < 0.9f * b0) fast.push_back({t, i}); }
  std::sort(fast.begin(), fast.end());
  if (!stop && !fast.empty()) {
    stop = window(-1, 300.f) == FAIL;
    for (size_t c = 0; c < fast.size() && c < 2 && !stop; ++c) {
      float a = 0, b = 0; bool dropped = false;
      for (int w = 0; w < 6 && !stop && !dropped; ++w) {
        const float t = window(w & 1 ? fast[c].second : -1, 150.f);
        if (t == FAIL) { if (w & 1) dropped = true; else stop = true; }
        else if (w >= 2) (w & 1 ? b : a) += t;
      }
      if (!stop && !dropped && b / a < best) { best = b / a; pick = fast[c].second; }
    }
  }
  if (stop) pick = -1;
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  if (inc) *inc = b0;
  if (gain) *gain = pick >= 0 ? best - 1.f : 0.f;
  return pick;
}
inline bool alignedFor(const uint32_t al[4], const void* A, const void* B, const void* Cm) {
  const auto on = [](const void* q, uint32_t a) { return !a || (uintptr_t)q % a == 0; };
  return on(A, al[0]) && on(B, al[1]) && on(Cm, al[2]) && on(Cm, al[3]);
}
// BF16 with more than 128 planes. Keep the original plan if the operands fail alignment.
// The triWindow128 restriction belongs only to the successful flat 128x128 plan.
// Equal bytes were observed on one H100 with cuBLASLt 13.0.2. Recheck other versions.
// A tuned 16-bit square plan (tune16Pick): kind 0, the plan as it was; 1, `algo`, run only where the operands meet `al`; 2, cuBLAS's own
// pick. The original plan is kept beside it for every other call.
struct Tune16 { cublasLtMatmulAlgo_t algo{}; uint32_t al[4] = {0, 0, 0, 0}; int8_t kind = 0; };
// The candidates for one shape: cuBLAS's own pick (unless it is the incumbent) and every unsplit, zero-workspace offer among cuBLASLt's
// first 16 that these operands can run. incumbent() and own() each enqueue one call and say whether it ran.
template <class Inc, class Own>
inline Tune16 tune16Pick(cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                         cublasLtMatrixLayout_t lc, const float* alpha, const void* A, const void* B, void* Cm, bool incIsOwn,
                         Inc&& incumbent, Own&& own, float* was, float* gain) {
  Tune16 t;
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = 0;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 16, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
  CB(cublasLtMatmulPreferenceDestroy(pref));
  const cublasLtMatmulAlgoCapAttributes_t tcap[4] = { CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
                                                      CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES };
  int ok[16], nok = 0; uint32_t al[16][4];
  for (int i = 0; i < got; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize) continue;
    uint32_t splitk = 1; size_t sz = 0; bool fits = true;
    if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS ||
        splitk > 1) continue;
    for (int j = 0; j < 4 && fits; ++j)
      fits = cublasLtMatmulAlgoCapGetAttribute(&res[i].algo, tcap[j], &al[nok][j], sizeof(uint32_t), &sz) == CUBLAS_STATUS_SUCCESS;
    if (fits && alignedFor(al[nok], A, B, Cm)) ok[nok++] = i;
  }
  std::vector<int> cand;     // -1: cuBLAS's own pick, else an ok[] index
  if (!incIsOwn) cand.push_back(-1);
  for (int c = 0; c < nok; ++c) cand.push_back(c);
  const float zero = 0.f;
  auto launch = [&](int c) {
    if (c == -1) return (bool)own();
    return cublasLtMatmul(lt, op, alpha, A, la, B, lb, &zero, Cm, lc, Cm, lc, &res[ok[c]].algo, nullptr, 0, STREAM) == CUBLAS_STATUS_SUCCESS;
  };
  const int w = tunedPick((int)cand.size(), [&](int i) { return i < 0 ? (bool)incumbent() : launch(cand[i]); }, was, gain);
  if (w >= 0 && cand[w] == -1) t.kind = 2;
  else if (w >= 0) { t.kind = 1; t.algo = res[ok[cand[w]]].algo; for (int j = 0; j < 4; ++j) t.al[j] = al[cand[w]][j]; }
  return t;
}
inline void tune16Log(const char* what, int m, int lda, int batch, const Tune16& t, float gain, const char* was, float ms) {
  if (!proc().mem) return;
  uint32_t tile = 0; size_t sz = 0;
  if (t.kind == 1) cublasLtMatmulAlgoConfigGetAttribute(&t.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
  fprintf(stderr, "  bf16 %s %d ld %d x%d: %s", what, m, lda, batch, t.kind == 1 ? "tile " : t.kind == 2 ? "cuBLAS's own" : "kept");
  if (t.kind == 1) fprintf(stderr, "%u", tile);
  fprintf(stderr, ", steady %+.1f%% (was %s, %.3f ms a call)\n", 100.f * gain, was, ms);
}
#endif
// `abd`/`cd` are the operands' and the product's element types.  Both default to bf16, so every existing
// caller is unchanged; they travel together because cuBLAS offers no f16-operand/bf16-product pair.
LF_ONCE_T void bf16Gemms(cublasOperation_t ta, cublasOperation_t tb, int m, int nn, int k, float alpha,
                      const void* A, int lda, long long sA, const void* B, int ldb, long long sB,
                      void* Cm, int ldc, long long sC, int batch,
                      cudaDataType abd = CUDA_R_16BF, cudaDataType cd = CUDA_R_16BF)
#if LF_BODY_T
{
  const float zero = 0.f;
  const Bf16Sm89Pick s89 = bf16TileSm89Small(ta, tb, m, nn, k, batch);
  const Bf16Sm89Pick m89 = s89.tile ? s89 : bf16TileSm89Mid(ta, tb, m, nn, k, batch, abd, cd);
  const Bf16Sm89Pick pick = m89.tile ? m89 : bf16TileSm86(ta, tb, m, nn, k);
  const int tile = pick.tile ? pick.tile : bf16Tile(m, nn, k, lda == ldb && ldb == ldc ? lda : 0, batch, ta == CUBLAS_OP_N);
  const bool lt16 = tile || (double)m * nn * k >= oneChannelFrom();
#if LF_TRI16_TUNE
  // (a plan made for the tuner alone holds cuBLAS's own pick until an offer beats it)
  const bool tune16 = m == nn && nn == k && batch > 128 && abd == CUDA_R_16BF && cd == CUDA_R_16BF && triTuneDevice();
#else
  const bool tune16 = false;
#endif
  if (lt16 || tune16) {
    struct Plan {
      cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc;
      cublasLtMatmulAlgo_t algo; uint32_t al[4]; bool ok;
#if LF_TRI16_TUNE
      bool tuned; Tune16 t;
#endif
#if LF_BF16_TRI_SM89_TN1408
      cublasLtMatmulAlgo_t tn24; uint32_t tnAl[4]; bool tnOk;
#endif
    };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    static LF_TLS std::map<std::tuple<int, int, int, int, int, int, int, int, long long, long long, long long, int, int, int>, Plan> plans;
    if (!lt) CB(cublasLtCreate(&lt));
    auto key = std::make_tuple((int)ta, (int)tb, m, nn, k, lda, ldb, ldc, sA, sB, sC, batch, (int)abd, (int)cd);
    auto it = plans.find(key);
    if (it == plans.end()) {
      Plan pl{};
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      auto layout = [&](int rows, int cols, int ld, long long stride, int count, cudaDataType dt) {
        cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, dt, rows, cols, ld));
        if (count > 1) {
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)));
          CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
        }
        return l;
      };
      const int ar = ta == CUBLAS_OP_N ? m : k, ac = ta == CUBLAS_OP_N ? k : m;
      const int br = tb == CUBLAS_OP_N ? k : nn, bc = tb == CUBLAS_OP_N ? nn : k;
      cublasLtMatrixLayout_t a1 = layout(ar, ac, lda, 0, 1, abd), b1 = layout(br, bc, ldb, 0, 1, abd), c1 = layout(m, nn, ldc, 0, 1, cd);
      pl.la = layout(ar, ac, lda, sA, batch, abd); pl.lb = layout(br, bc, ldb, sB, batch, abd); pl.lc = layout(m, nn, ldc, sC, batch, cd);
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: captured in a CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[32]; int got = 0, more = 0;
      // (64 x 64: the batch's offers. An error is no offer)
      if (tile && cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 16, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
      const int batched = got;
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, a1, b1, c1, c1, pref, tile ? 16 : 8, res + got, &more) != CUBLAS_STATUS_SUCCESS) more = 0;
      got += more;
      if (pick.tile) {
        auto tryRange = [&](int lo, int hi, int want) {
          for (int i = lo; i < hi && !pl.ok; ++i) {
            if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
            int t = 0, splitk = 1; size_t sz = 0;
            if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &sz) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS)
              continue;
            if (t != want || splitk > 1) continue;
            if (i < batched) {
              if (res[i].workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; }
            } else {
              cublasLtMatmulHeuristicResult_t chk;
              if (cublasLtMatmulAlgoCheck(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, &res[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                  chk.workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; }
            }
          }
        };
#if LF_BF16_TRI_SM89_TN1088
        // QWEN3, DAYLIT: an outgoing 1088 plane on 60-SM Ada. Only
        // promote a single-matrix offer checked for this batch, and keep
        // the ordinary tile 20 search in its original order on a miss.
        if (s89.tile == 20 && m == 1088 && batch == 128 && gemm16Sms() == 60 &&
            ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && abd == CUDA_R_16BF && cd == CUDA_R_16BF &&
            lda == m && ldb == m && ldc == m && sA == m * m && sB == sA && sC == sA) {
          tryRange(batched, got, 24);
          if (proc().mem)
            fprintf(stderr, "  bf16 TN 1088 batch 128: %s\n", pl.ok ? "tile 24 accepted" : "keep tile 20 search");
        }
#endif
        for (int want : {pick.tile, pick.fallback}) {
          if (!want || pl.ok) continue;
          if (pick.oneFirst) { tryRange(batched, got, want); if (!pl.ok) tryRange(0, batched, want); }
          else { tryRange(0, batched, want); if (!pl.ok) tryRange(batched, got, want); }
        }
      } else {
        for (int i = 0; i < got && !pl.ok; ++i) {
          cublasLtMatmulHeuristicResult_t chk;
          int t = 0, splitk = 1; size_t sz;
          if (tile && res[i].state == CUBLAS_STATUS_SUCCESS) {
            CB(cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &sz));
            CB(cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz));
          }
          // (an offer made for the batch needs no check, and on an H100 the check finds each one short of 4 bytes of workspace)
          if (i < batched && res[i].state == CUBLAS_STATUS_SUCCESS && t == tile && splitk <= 1 && res[i].workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; break; }
          if (res[i].state == CUBLAS_STATUS_SUCCESS && (!tile || (t == tile && splitk <= 1)) &&
              cublasLtMatmulAlgoCheck(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, &res[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
              chk.workspaceSize == 0) { pl.algo = res[i].algo; pl.ok = true; }
        }
      }
      const cublasLtMatmulAlgoCapAttributes_t cap[4] = { CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
                                                         CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES };
      size_t sz;
#if LF_BF16_TRI_SM89_TN1408
      // Keep the normal eight-offer query and its cached result intact. A sixteen-offer
      // list need not have the same prefix. Only promote a checked single-matrix 24.
      if (LF_BF16_TRI_SM89_SMALL && !tile && m == 1408 && nn == m && k == m && batch == 128 &&
          ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && abd == CUDA_R_16BF && cd == CUDA_R_16BF &&
          lda == m && ldb == m && ldc == m && sA == m * m && sB == sA && sC == sA &&
          ccOf() == 89 && gemm16Sms() == 60) {
        int count = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, a1, b1, c1, c1, pref, 16, res, &count) != CUBLAS_STATUS_SUCCESS) count = 0;
        for (int i = 0; i < count && !pl.tnOk; ++i) {
          if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
          const auto& algo = res[i].algo;
          int id = 0, split = 0;
          if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &id, sizeof(id), &sz) != CUBLAS_STATUS_SUCCESS ||
              sz != sizeof(id) || id != 24 ||
              cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &sz) != CUBLAS_STATUS_SUCCESS ||
              sz != sizeof(split) || split > 1) continue;
          cublasLtMatmulHeuristicResult_t chk{};
          if (cublasLtMatmulAlgoCheck(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, &algo, &chk) != CUBLAS_STATUS_SUCCESS ||
              chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize) continue;
          int j = 0;
          for (; j < 4; ++j) {
            if (cublasLtMatmulAlgoCapGetAttribute(&algo, cap[j], &pl.tnAl[j], sizeof(uint32_t), &sz) != CUBLAS_STATUS_SUCCESS ||
                sz != sizeof(uint32_t)) break;
          }
          if (j == 4) { pl.tn24 = algo; pl.tnOk = true; }
        }
        if (proc().mem)
          fprintf(stderr, "  bf16 TN 1408 batch 128: %s\n", pl.tnOk ? "tile 24 available" : "keep stock plan");
      }
#endif
      CB(cublasLtMatmulPreferenceDestroy(pref));
      cublasLtMatrixLayoutDestroy(a1); cublasLtMatrixLayoutDestroy(b1); cublasLtMatrixLayoutDestroy(c1);
      if (pl.ok) for (int i = 0; i < 4; ++i) CB(cublasLtMatmulAlgoCapGetAttribute(&pl.algo, cap[i], &pl.al[i], sizeof(uint32_t), &sz));
      if (tune16 && !lt16) pl.ok = false;
      const bool keepDesc = pl.ok || tune16
#if LF_BF16_TRI_SM89_TN1408
          || pl.tnOk
#endif
          ;
      if (!keepDesc) {
        CB(cublasLtMatrixLayoutDestroy(pl.la)); CB(cublasLtMatrixLayoutDestroy(pl.lb)); CB(cublasLtMatrixLayoutDestroy(pl.lc));
        CB(cublasLtMatmulDescDestroy(pl.op));
        pl.la = pl.lb = pl.lc = nullptr; pl.op = nullptr;
      }
      it = plans.emplace(key, pl).first;
    }
    const Plan& pl = it->second;
    const auto on = [](const void* p, uint32_t al) { return !al || (uintptr_t)p % al == 0; };
#if LF_TRI16_TUNE
    if (tune16 && !it->second.tuned && !capturingNow()) {
      Plan& pt = it->second; pt.tuned = true;
      const bool had = pt.ok && on(A, pt.al[0]) && on(B, pt.al[1]) && on(Cm, pt.al[2]) && on(Cm, pt.al[3]);   // (else cuBLAS's own pick ran)
      auto own = [&] { return cublasGemmStridedBatchedEx(H, ta, tb, m, nn, k, &alpha, A, abd, lda, sA, B, abd, ldb, sB, &zero, Cm, cd, ldc, sC,
                                                         batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS; };
      auto inc = [&] { return had ? cublasLtMatmul(lt, pt.op, &alpha, A, pt.la, B, pt.lb, &zero, Cm, pt.lc, Cm, pt.lc, &pt.algo, nullptr, 0,
                                                   STREAM) == CUBLAS_STATUS_SUCCESS : own(); };
      float was = 0, gain = 0;
      pt.t = tune16Pick(lt, pt.op, pt.la, pt.lb, pt.lc, &alpha, A, B, Cm, !had, inc, own, &was, &gain);
      tune16Log(ta == CUBLAS_OP_T ? "TN" : "NT", m, lda, batch, pt.t, gain, had ? "plan" : "cuBLAS's own", was);
    }
#endif
#if LF_BF16_TRI_SM89_TN1408
    if (pl.tnOk && on(A, pl.tnAl[0]) && on(B, pl.tnAl[1]) && on(Cm, pl.tnAl[2]) && on(Cm, pl.tnAl[3])) {
      CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &zero, Cm, pl.lc, Cm, pl.lc, &pl.tn24, nullptr, 0, STREAM));
      return;
    }
#endif
    bool usePlan = pl.ok;
#if LF_TRI16_TUNE
    if (pl.t.kind == 1 && alignedFor(pl.t.al, A, B, Cm)) {     // (the tuned plan; operands it cannot take run as before)
      CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &zero, Cm, pl.lc, Cm, pl.lc, &pl.t.algo, nullptr, 0, STREAM));
      return;
    }
    if (pl.t.kind == 2) usePlan = false;
#endif
    if (usePlan && on(A, pl.al[0]) && on(B, pl.al[1]) && on(Cm, pl.al[2]) && on(Cm, pl.al[3])) {     // (else cuBLAS's own pick, below)
      CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &zero, Cm, pl.lc, Cm, pl.lc, &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  CB(cublasGemmStridedBatchedEx(H, ta, tb, m, nn, k, &alpha, A, abd, lda, sA, B, abd, ldb, sB, &zero,
    Cm, cd, ldc, sC, batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#else
;
#endif
#ifndef LF_TRI_SXM_TILES
#define LF_TRI_SXM_TILES 1
#endif
#ifndef LF_TRI_LD_TILES
#define LF_TRI_LD_TILES 1
#endif
// The contraction in the OUTGOING layout for either direction (the incoming one's operands written transposed, RectMap's
// T): p[c][i][j] = sum_k a[c][i][k] b[c][j][k], the contracted index contiguous in both - the only layout an FP8 GEMM
// takes. fp8: a and b e4m3 (unscaled: the operands sit well inside its range - folds within 0.03 A of bf16's, emulated),
// through cuBLASLt into a bf16 product; else bf16 (bf16Gemms)
// C (m x n, bf16 or `ct`, column-major, ld ldc) = A^T B, A k x m (ld lda) and B k x n (ld ldb) e4m3 - the one layout
// (TN) an FP8 GEMM takes, batched over `batch` at the given strides; f32 accumulation. A plan a shape, cached
// The cuBLASLt plan fp8GemmTN takes: by its tile, from a table or a rule, never timed at run time (two processes timed one shape to two
// plans, and so to two outputs). 0, or a tile that is not among the offers: the heuristic's first offer.
//   Ada, Blackwell (sm_89, sm_120, sm_121): tile 20 everywhere. Every plane from 208 to 1,408 in steps of 16, 128 and 256 channels, bf16
//   and e4m3 products: an RTX PRO 6000's first offers are 21-27% off the best on average and tile 20 0.3% or less, an L40S's 6-11% and 0.4-2%.
//   H100, B200: no one tile, so the square planes whose first offer is 1% or more slower (the mean 7-10%, 816 on an H100 70%). The winner
//   hardly depends on the channels (320, 384 and 448 timed on the H100 too), so the idle planes of liveunits.cuh change nothing.
// Timed with cuBLASLt 12.8's 16 offers; a release that offers other tiles falls back to its own first.
LF_ONCE_T int lt8Tile(int m, int n, int k, int lda, bool e8, int batch = 0)
#if LF_BODY_T
{
  const int cc = ccOf();
  // ...but the denoiser's shapes (768 or 1,536 in, tokens x samples columns), on a small sm_120 card (an RTX PRO 4000, 70 SMs, the only
  // count timed): tile 18, 128 x 64, the same bytes. 768 -> 768 from 1,025 to 1,440 rows 17 to 24% less, 1,536 -> 768 1 to 7% from 704 and
  // 20 to 26% from 1,040, 768 -> 3,072 up to 5% at 736 to 1,024. 20 where 18 is not offered. --define=LF_LT8_DIFF_TILE=0: 20 everywhere
#ifndef LF_LT8_DIFF_TILE
#define LF_LT8_DIFF_TILE 1
#endif
  if (LF_LT8_DIFF_TILE && cc == 120 && !e8 && m != n && (k == 768 || k == 1536) && gemm16Sms() < 150 &&
      ((m == 768 && n >= (k == 768 ? 1025 : 704) && n <= 1440) || (m == 3072 && n >= 736 && n <= 1024))) return 18;
  // On 34-SM Ada (RTX 4060 Ti, sm_89, <= 48 SMs), tile 20 overrides cuBLASLt's faster offer on square bf16-output
  // FP8 triangle contractions (PRNG bidirectional median-of-3, batch=128, ws<=1MB, sk=1, 2535 MHz):
  // np=304: 15 (-3.6%), 400: 15 (-12.1%), 448: 15 (-2.6%), 496: 17 (-3.3%),
  // 704: 15 (-7.6%), 800: 15 (-4.2%), 1024: 13 (-10.7%), 1408: 15 (-7.5%).
  // Larger Ada GPUs (128/142 SMs) stay on tile 20.
  if (cc == 89 && gemm16Sms() <= 48 && !e8 && m == n && n == k) {
    switch (m) {
      case 304: case 400: case 448: case 704: case 800: case 1408: return 15;
      case 496: return 17;
      case 1024: return 13;
      default: break;
    }
  }
  if (cc != 90 && cc != 100) return 20;
  if (m != n || n != k) return 0;
  static const int sms = [] { int dev = 0, n = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  const bool sxm = LF_TRI_SXM_TILES && cc == 90 && sms >= 128;
  if (cc == 90 && m == 1200 && lda == 1280 && (e8 || sxm)) return 201;
  if (sxm) {
    if (m == 2048) return 201;
    if (m == 4096) return e8 ? 29 : 24;
  }
  // ...and more than 128 channels, where the tables below are 3% or more behind the best offer: {m, row stride, tile for a bf16 product, for an
  // e4m3 one; 0: the tables}. 256 channels, m 208 to 1,408 in 16s on rows of m and of m to 32 and 64, the median of four rounds in both
  // orders, the winner ahead in all four. 1,008 on rows of 1,024 (ESMFold2 --fp8 at 1,000 tokens): 514 -> 442 us. The same bytes.
  // --define=LF_TRI_W256_TILES=0: off
#ifndef LF_TRI_W256_TILES
#define LF_TRI_W256_TILES 1
#endif
  if (LF_TRI_W256_TILES && sxm && batch > 128) {
    static const short W[][4] = {
        {400, 448, 330, 0}, {464, 512, 0, 29}, {496, 512, 0, 23}, {656, 656, 197, 201}, {656, 704, 0, 201}, {672, 672, 197, 0}, {672, 704, 197, 0},
        {720, 768, 406, 0}, {736, 768, 29, 151}, {752, 768, 0, 151}, {784, 832, 29, 0}, {800, 832, 29, 30}, {816, 832, 0, 235}, {848, 864, 201, 0},
        {864, 864, 0, 240}, {864, 896, 0, 184}, {880, 896, 0, 165}, {896, 896, 29, 0}, {912, 928, 458, 151}, {928, 928, 458, 151}, {928, 960, 151, 151},
        {944, 960, 458, 151}, {960, 960, 0, 29}, {976, 992, 0, 201}, {992, 992, 201, 201}, {1008, 1024, 0, 406}, {1024, 1024, 29, 0}, {1040, 1056, 0, 201},
        {1040, 1088, 201, 201}, {1088, 1088, 184, 0}, {1104, 1120, 0, 166}, {1120, 1120, 0, 221}, {1120, 1152, 0, 30}, {1136, 1152, 406, 0}, {1152, 1152, 0, 184},
        {1168, 1168, 416, 0}, {1168, 1184, 0, 201}, {1168, 1216, 0, 201}, {1184, 1184, 201, 201}, {1184, 1216, 201, 201}, {1200, 1216, 201, 0}, {1232, 1248, 0, 201},
        {1248, 1248, 29, 0}, {1264, 1264, 0, 23}, {1264, 1280, 0, 29}, {1312, 1312, 0, 151}, {1312, 1344, 0, 151}, {1344, 1344, 197, 0}, {1360, 1376, 0, 409},
        {1360, 1408, 201, 201},
    };
    for (const auto& e : W) if (e[0] == m && e[1] == lda) { if (const int t = e[e8 ? 3 : 2]) return t; break; }
  }
  // ...and few planes at once: the wide models' layers with few live channels (Mol-1: 8 to 128 of 320) and the 128-channel models. {m, tile for
  // 17 to 48 planes, for 49 to 128; 0: the tables}, bf16 products on rows of m. m 208 to 1,408 in 16s at 8, 24, 72, 128 and 320 planes, every
  // offer timed in both orders on an H100 SXM; a size is here when the best offer was 4% ahead at 24 planes, or 2.5% over 72 and 128 together.
#ifndef LF_TRI_FEW_PLANES_TILES
#define LF_TRI_FEW_PLANES_TILES 0
#endif
  if (LF_TRI_FEW_PLANES_TILES && sxm && !e8 && lda == m && batch > 16 && batch <= 128) {
    static const short F[][3] = {
        {336, 165, 0}, {400, 183, 0}, {432, 183, 0}, {496, 24, 0}, {528, 456, 0}, {544, 209, 0}, {560, 151, 0}, {576, 209, 0}, {592, 423, 0},
        {624, 29, 0}, {656, 0, 197}, {672, 347, 0}, {688, 335, 0}, {720, 406, 24}, {752, 151, 0}, {768, 165, 20}, {800, 30, 0}, {816, 197, 0},
        {848, 201, 0}, {928, 29, 458}, {944, 458, 0}, {992, 201, 197}, {1088, 165, 184}, {1168, 0, 227}, {1184, 0, 201}, {1248, 30, 29},
        {1328, 166, 0}, {1344, 197, 197},
    };
    for (const auto& f : F) if (f[0] == m) { if (const int t = f[batch > 48 ? 2 : 1]) return t; break; }
  }
  // H100 (CUDA 12.8) (m, lda)-keyed FP8 tiles for widened planes (lda != m, C=128..448): stock H16/H8 were timed at lda == m
  // and lose 2..17% on widened strides (C263 / wide-C LF_TRI8_STRIDE / m=1200 ld=1216). Off: --define=LF_TRI_LD_TILES=0
  if (LF_TRI_LD_TILES && cc == 90 && lda != m) {
    static const short H16Ld[][3] = {
        {592, 640, 29}, {624, 640, 29}, {656, 672, 197}, {656, 704, 197}, {736, 768, 23}, {784, 832, 338},
        {816, 832, 338}, {848, 896, 406}, {864, 896, 184}, {912, 960, 458}, {944, 960, 29}, {976, 1024, 406},
        {992, 1024, 184}, {1008, 1024, 406}, {1104, 1120, 465}, {1104, 1152, 166}, {1120, 1152, 421}, {1136, 1152, 421},
        {1168, 1184, 416}, {1168, 1216, 201}, {1200, 1216, 227}, {1232, 1280, 201}, {1248, 1280, 29}, {1264, 1280, 29},
        {1328, 1344, 460}, {1392, 1408, 409},
    };
    static const short H8Ld[][3] = {
        {592, 608, 423}, {592, 640, 29}, {624, 640, 29}, {656, 672, 201}, {656, 704, 165}, {720, 768, 406},
        {848, 896, 406}, {864, 896, 240}, {912, 960, 151}, {944, 960, 458}, {976, 1024, 201}, {992, 1024, 201},
        {1104, 1152, 460}, {1136, 1152, 209}, {1200, 1216, 201}, {1232, 1248, 195}, {1232, 1280, 201},
        {1264, 1280, 195}, {1392, 1408, 409},
    };
    const auto findLd = [&](const auto& t) { for (const auto& e : t) if (e[0] == m && e[1] == lda) return (int)e[2]; return 0; };
    if (const int t = e8 ? findLd(H8Ld) : findLd(H16Ld)) return t;
  }
  static const short H16[][2] = {
      {272, 235}, {288, 151}, {304, 243}, {320, 29}, {336, 251}, {384, 28}, {400, 266}, {416, 184}, {432, 184}, {448, 29},
      {480, 30}, {496, 201}, {512, 20}, {528, 460}, {544, 151}, {576, 184}, {592, 243}, {608, 30}, {624, 412}, {640, 29},
      {656, 495}, {688, 201}, {736, 151}, {784, 29}, {800, 465}, {816, 419}, {832, 184}, {848, 421}, {864, 414}, {880, 409},
      {896, 165}, {912, 465}, {928, 195}, {944, 465}, {960, 29}, {976, 23}, {1008, 23}, {1024, 20}, {1056, 201}, {1104, 139},
      {1120, 465}, {1136, 154}, {1152, 184}, {1216, 201}, {1264, 502}, {1280, 184}, {1296, 460}, {1312, 458}, {1328, 467},
      {1360, 419}, {1376, 201}, {1392, 421},
  };
  static const short H8[][2] = {
      {208, 215}, {224, 221}, {240, 227}, {272, 235}, {288, 151}, {304, 243}, {320, 30}, {336, 251}, {352, 255}, {368, 28},
      {400, 268}, {416, 184}, {432, 184}, {448, 29}, {464, 276}, {480, 30}, {496, 201}, {528, 166}, {544, 151}, {592, 243},
      {608, 30}, {624, 215}, {640, 29}, {656, 495}, {672, 221}, {688, 201}, {720, 23}, {768, 29}, {784, 338}, {800, 421},
      {816, 236}, {832, 184}, {848, 240}, {864, 221}, {880, 221}, {896, 29}, {976, 23}, {1008, 23}, {1024, 201}, {1056, 201},
      {1072, 236}, {1136, 154}, {1168, 227}, {1200, 244}, {1216, 201}, {1232, 23}, {1264, 248}, {1280, 29}, {1360, 236},
      {1376, 201}, {1392, 240},
  };
  static const short B16[][2] = {
      {256, 20}, {272, 26}, {304, 243}, {336, 408}, {352, 409}, {368, 32}, {384, 32}, {432, 29}, {544, 458}, {576, 535}, {592, 423},
      {640, 29}, {656, 24}, {672, 414}, {688, 232}, {704, 209}, {720, 232}, {736, 23}, {768, 23}, {832, 570}, {864, 414},
      {880, 414}, {896, 32}, {928, 32}, {960, 32}, {992, 23}, {1024, 23}, {1104, 232}, {1136, 177}, {1184, 23}, {1216, 23},
      {1232, 513}, {1248, 23}, {1264, 502}, {1280, 23}, {1296, 472}, {1312, 232}, {1344, 32}, {1376, 421}, {1392, 443}, {1408, 201},
  };
  static const short B8[][2] = {
      {272, 235}, {304, 243}, {320, 29}, {352, 409}, {368, 32}, {384, 32}, {512, 23}, {544, 194}, {592, 423}, {640, 29}, {656, 24},
      {672, 414}, {704, 23}, {720, 232}, {736, 23}, {752, 24}, {768, 23}, {864, 414}, {880, 423}, {896, 32}, {928, 32}, {960, 32},
      {992, 23}, {1024, 23}, {1088, 32}, {1104, 232}, {1136, 177}, {1152, 32}, {1184, 23}, {1216, 23}, {1232, 24}, {1248, 23},
      {1264, 502}, {1280, 23}, {1312, 414}, {1344, 32}, {1360, 443}, {1376, 443}, {1392, 443}, {1408, 201},
  };
  const auto find = [&](const auto& t) { for (const auto& e : t) if (e[0] == m) return (int)e[1]; return 0; };
#ifndef LF_B200_LT8_C256_1209
#define LF_B200_LT8_C256_1209 1
#endif
  if (LF_B200_LT8_C256_1209 && cc == 100 && batch >= 256) {
    // cuBLASLt 12.9.x (measured 120901, CUDA 12.9.86) B200 C=256 FP8 overrides: ws=0, splitk=1,
    // 5-round bidirectional median-of-5 sweep, >=2.0% faster than default/B16/B8 pick.
    // B16_C256: 34/76 wins (16.439 -> 15.698 ms, -4.51%); B8_C256: 31/76 (14.732 -> 14.004 ms, -4.94%).
    static const bool v1209 = cublasLtGetVersion() >= 120900 && cublasLtGetVersion() < 130000;
    if (v1209) {
      static const short B16_C256_1209[][2] = {
          {224, 414}, {240, 416}, {272, 235}, {320, 29}, {400, 513}, {432, 513}, {496, 513}, {528, 477}, {608, 29}, {688, 24}, {704, 23}, {720, 24},
          {752, 24}, {784, 29}, {800, 29}, {832, 23}, {896, 24}, {960, 23}, {976, 513}, {1008, 513}, {1040, 412}, {1056, 32}, {1104, 24}, {1136, 185},
          {1168, 511}, {1200, 24}, {1232, 24}, {1264, 24}, {1296, 460}, {1312, 32}, {1328, 460}, {1360, 419}, {1376, 23}, {1408, 24},
      };
      static const short B8_C256_1209[][2] = {
          {224, 414}, {432, 513}, {496, 513}, {576, 535}, {608, 29}, {688, 24}, {720, 24}, {784, 433}, {800, 194}, {832, 23}, {896, 24}, {928, 23},
          {944, 194}, {960, 23}, {976, 513}, {1008, 513}, {1040, 215}, {1056, 428}, {1072, 477}, {1088, 31}, {1104, 139}, {1136, 24}, {1152, 31}, {1168, 24},
          {1200, 24}, {1264, 24}, {1296, 460}, {1312, 32}, {1360, 419}, {1392, 416}, {1408, 24},
      };
      if (const int t = e8 ? find(B8_C256_1209) : find(B16_C256_1209)) return t;
    }
  }
  return cc == 90 ? (e8 ? find(H8) : find(H16)) : (e8 ? find(B8) : find(B16));
}
#else
;
#endif
// On 132-SM Hopper with cuBLASLt 13.3.0, keep the 800 x 800 product and widen its row stride to 832.
// OpenBind-0 at 769..800 tokens rounds to this shape. Leave other library versions on their existing plans.
inline bool tri8Wide800(int m, int batch) {
  if (m != 800 || batch != 128 || !LF_TRI_LD_TILES || !LF_TRI_SXM_TILES) return false;
  static const bool on = ccOf() == 90 && gemm16Sms() == 132 && cublasLtGetVersion() == 130300;
  return on;
}
// The workspace of cuBLASLt's FP8 plans, held from the first eager product on whether that one wants it or not: a captured pass can
// take a plan its eager pass did not - the triangle's e4m3 product, whose scales the first pass finds - and cannot allocate. At 529
// to 544 tokens that plan alone wants one, while the eager product there is tc8's own kernel: every --fp8 --approx fold of a
// 128-channel model on Hopper stopped. So triContractTN asks for it too, before its kernels
constexpr size_t FP8LT_WS = 1 << 20;
// The eager hold is a preference. If no plan fits, the fallback can use the full limit.
constexpr size_t TRI_FP8_WS_LIMIT = 32u << 20;
static_assert(FP8LT_WS <= TRI_FP8_WS_LIMIT);
inline void fp8LtHold() { (void)scratch<unsigned char>("tri.fp8ws", FP8LT_WS); }
LF_ONCE_T void fp8GemmTN(int m, int n, int k, float alpha, const void* A, int lda, long long sA, const void* B, int ldb,
                      long long sB, void* Cm, int ldc, long long sC, int batch, cudaDataType ct = CUDA_R_16BF, float beta = 0.f,
                      bool fastAccum = true, float* amaxD = nullptr, const float* dScalePtr = nullptr)
#if LF_BODY_T
{
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS float* dScale1 = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, long long, int, long long, int, long long, int, int, bool, bool>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  const bool fp8Out = (ct == CUDA_R_8F_E4M3 || ct == CUDA_R_8F_E5M2);
  const bool useAmax = (amaxD != nullptr) && fp8Out;
  auto key = std::make_tuple(m, n, k, lda, sA, ldb, sB, ldc, sC, batch, (int)ct, fastAccum, useAmax);
  auto it = plans.find(key);
  if (it == plans.end()) {
    static const bool faOn = true;
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (faOn && fastAccum) {
      int8_t fa = 1;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)));
    }
    if (fp8Out) {
      const float* sPtr = dScalePtr ? dScalePtr : dScale1;
      if (!sPtr) {
        CK(keptMalloc(&dScale1, sizeof(float)));
        float one = 1.f;
        CK(cudaMemcpy(dScale1, &one, sizeof(float), cudaMemcpyHostToDevice));
        sPtr = dScale1;
      }
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sPtr, sizeof(sPtr)));
      if (useAmax) {
        CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amaxD, sizeof(amaxD)));
      }
    }
    auto layout = [&](cudaDataType t, int rows, int cols, int ld, long long stride) {
      cublasLtMatrixLayout_t l; CB(cublasLtMatrixLayoutCreate(&l, t, rows, cols, ld));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      return l;
    };
    pl.la = layout(CUDA_R_8F_E4M3, k, m, lda, sA); pl.lb = layout(CUDA_R_8F_E4M3, k, n, ldb, sB);
    pl.lc = layout(fp8Out ? CUDA_R_16BF : ct, m, n, ldc, sC);
    pl.ld = fp8Out ? layout(ct, m, n, ldc, sC) : pl.lc;
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    size_t wsLim = TRI_FP8_WS_LIMIT;     // (the offers ask for a few bytes; ws below is a scratch buffer)
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLim, sizeof(wsLim)));
    const cublasStatus_t query = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 16, res, &got);
    if (query != CUBLAS_STATUS_SUCCESS) got = 0;
    CB(cublasLtMatmulPreferenceDestroy(pref));
    const int first = lt8Tile(m, n, k, lda, fp8Out, batch);
    // Try 160 x 128 (e4m3) or 128 x 160 (bf16) first. Keep the old preference if that offer is ineligible.
    const bool wide = lda == 832 && ldb == lda && ldc == lda && n == m && k == m && tri8Wide800(m, batch) &&
                      sA == 832LL * 832 && sB == sA && sC == sA && fastAccum && (ct == CUDA_R_8F_E4M3 || ct == CUDA_R_16BF);
    int pick = -1;
    for (int want : {wide ? (fp8Out ? 30 : 29) : 0, first, first == 18 ? 20 : 0}) for (int i = 0; i < got && pick < 0; ++i) {
      uint32_t tile = 0, splitk = 1; size_t sz = 0;
      if (want && res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= FP8LT_WS &&
          cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
          tile == (uint32_t)want && splitk <= 1) pick = i;
    }
    for (int i = 0; i < got && pick < 0; ++i) if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= FP8LT_WS) pick = i;
    for (int i = 0; i < got && pick < 0; ++i) if (res[i].state == CUBLAS_STATUS_SUCCESS) pick = i;
    if (pick < 0) {
      // The same binary and shape can have different offers with a different runtime library.
      fprintf(stderr, "no cuBLASLt FP8 algorithm for %d x %d x %d "
                      "(cuBLASLt %zu, sm_%d, batch %d, ld %d/%d/%d, output %d, fast %d, amax %d, "
                      "workspace limit %zu, query %d, offers %d, first state %d)\n",
              m, n, k, cublasLtGetVersion(), ccOf(), batch, lda, ldb, ldc, (int)ct, (int)fastAccum, (int)useAmax,
              wsLim, (int)query, got, got > 0 ? (int)res[0].state : -1);
      lfExit(1);
    }
    pl.algo = res[pick].algo; pl.ws = res[pick].workspaceSize;
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  if (fp8Out) {
    const float* sPtr = dScalePtr ? dScalePtr : dScale1;
    if (!sPtr) {
      CK(keptMalloc(&dScale1, sizeof(float)));
      float one = 1.f;
      CK(cudaMemcpy(dScale1, &one, sizeof(float), cudaMemcpyHostToDevice));
      sPtr = dScale1;
    }
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sPtr, sizeof(sPtr)));
  }
  if (useAmax) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &amaxD, sizeof(amaxD)));
  if (!capturingNow()) fp8LtHold();
  void* ws = pl.ws ? scratch<unsigned char>("tri.fp8ws", std::max(pl.ws, FP8LT_WS)) : nullptr;
  const void* cPtr = (beta == 0.f) ? nullptr : Cm;
  CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, cPtr, pl.lc, Cm, pl.ld, &pl.algo, ws, pl.ws, STREAM));
}
#else
;
#endif
// Off-grid 16-bit BF16 triangle contraction cuBLASLt tile selection on Hopper (WARP #717 / #717c / #927; review CODEX):
// for off-grid widths in [592, 1408) (leaving benchmark grid widths untouched), avoids slow coop (custom & 4) and
// 64-strip tiles (ltStripTile) on mapped cuBLASLt versions (12.8.4 / 13.1.1), and prefers tile 201 (176x128_64x5)
// for 1008 < np < 1408 where offered. Zero-workspace splitk<=1 plans (byte-exact verified on H100).
// --define=LF_LT16_OFFGRID=0 disables.
#ifndef LF_LT16_OFFGRID
#define LF_LT16_OFFGRID 1
#endif
inline bool ltOffGridVer(size_t ltVer) { return ltVer == 120804 || ltVer == 130101; }
inline bool ltStripTile(size_t ltVer, uint32_t tile) {
#if defined(CUBLAS_VER_MAJOR) && ((CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR == 8) || (CUBLAS_VER_MAJOR == 13 && CUBLAS_VER_MINOR == 1))
  static_assert(CUBLASLT_MATMUL_TILE_272x64 == 235 && CUBLASLT_MATMUL_TILE_336x64 == 251 && CUBLASLT_MATMUL_TILE_352x64 == 255 &&
                CUBLASLT_MATMUL_TILE_64x224 == 333 && CUBLASLT_MATMUL_TILE_64x272 == 338 && CUBLASLT_MATMUL_TILE_64x64 == 15 &&
                CUBLASLT_MATMUL_TILE_128x160 == 29 && CUBLASLT_MATMUL_TILE_168x128 == 197 && CUBLASLT_MATMUL_TILE_176x128 == 201 &&
                CUBLASLT_MATMUL_TILE_144x128 == 184, "cublasLt.h: tile ids do not match strip table");
#endif
  static const uint16_t runs[][2] = {
    {15,15}, {17,19}, {21,22}, {25,27}, {116,124}, {134,134}, {143,143}, {157,157}, {164,164}, {170,170}, {178,178},
    {183,183}, {188,188}, {193,193}, {196,196}, {200,200}, {204,204}, {208,208}, {211,211}, {214,214}, {217,217},
    {220,220}, {223,223}, {226,226}, {229,229}, {233,233}, {235,235}, {237,237}, {239,239}, {241,241}, {243,243},
    {245,245}, {247,247}, {249,249}, {251,251}, {253,253}, {255,255}, {257,257}, {259,259}, {261,261}, {263,263},
    {265,311}, {317,392} };
  if (!ltOffGridVer(ltVer)) return false;
  for (const auto& r : runs) if (tile >= r[0] && tile <= r[1]) return true;
  return false;
}
inline bool ltBenchWidth(int m) { return m == 400 || m == 416 || m == 608 || m == 800 || m == 1008 || m == 1024 || m == 1200 || m == 1408; }
inline bool ltOffGridTile201(size_t ltVer, cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                             cublasLtMatrixLayout_t lc, cublasLtMatrixLayout_t ld, cublasLtMatmulAlgo_t* algo) {
  if (!ltOffGridVer(ltVer)) return false;
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = 0;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, ld, pref, 16, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
  CB(cublasLtMatmulPreferenceDestroy(pref));
  for (int i = 0; i < got; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
    int id = 0; uint32_t tile = 0, splitk = 0, custom = 0; size_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const bool ok =
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &s0) == CUBLAS_STATUS_SUCCESS && s0 == sizeof(id) &&
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &s1) == CUBLAS_STATUS_SUCCESS && s1 == sizeof(tile) &&
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &s2) == CUBLAS_STATUS_SUCCESS && s2 == sizeof(splitk) &&
        cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom, sizeof(custom), &s3) == CUBLAS_STATUS_SUCCESS && s3 == sizeof(custom);
    if (ok && id == 66 && tile == 201u && splitk <= 1 && !(custom & 4u)) { *algo = res[i].algo; return true; }
  }
  return false;
}
LF_ONCE_T bool ltFirstPlain(size_t ltVer, cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb,
                         cublasLtMatrixLayout_t lc, cublasLtMatrixLayout_t ld, int nReq, int m, cublasLtMatmulAlgo_t* algo)
#if LF_BODY_T
{
  if (ltBenchWidth(m) || m < 592 || nReq < 2 || nReq > 16 || !ltOffGridVer(ltVer)) return false;
  cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  size_t ws = 0;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, ld, pref, nReq, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
  CB(cublasLtMatmulPreferenceDestroy(pref));
  struct Cfg { bool ok; int id; uint32_t tile, splitk, custom; };
  auto read = [&](int i) {
    Cfg c{ false, 0, 0u, 0u, 0u }; size_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    c.ok = res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize == 0 &&
           cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &c.id, sizeof(c.id), &s0) == CUBLAS_STATUS_SUCCESS && s0 == sizeof(c.id) &&
           cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &c.tile, sizeof(c.tile), &s1) == CUBLAS_STATUS_SUCCESS && s1 == sizeof(c.tile) &&
           cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &c.splitk, sizeof(c.splitk), &s2) == CUBLAS_STATUS_SUCCESS && s2 == sizeof(c.splitk) &&
           cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c.custom, sizeof(c.custom), &s3) == CUBLAS_STATUS_SUCCESS && s3 == sizeof(c.custom);
    return c;
  };
  if (got <= 0) return false;
  const Cfg c0 = read(0);
  const bool leadCoop = c0.ok && (c0.custom & 4u), leadStrip = c0.ok && !leadCoop && ltStripTile(ltVer, c0.tile);
  if (!c0.ok || c0.splitk > 1 || c0.id != 66 || (!leadCoop && !leadStrip)) return false;
  int firstStrip = -1;
  bool readAll = true;
  for (int i = 1; i < got; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
    const Cfg c = read(i);
    if (!c.ok) { readAll = false; break; }
    if (c.splitk > 1 || c.id != c0.id) continue;
    if (c.custom & 4u) continue;
    if (ltStripTile(ltVer, c.tile)) { if (firstStrip < 0) firstStrip = i; continue; }
    *algo = res[i].algo;
    return true;
  }
  if (readAll && leadCoop && firstStrip > 0) { *algo = res[firstStrip].algo; return true; }
  return false;
}
#else
;
#endif
// H100 PCIe (CUDA 12.8) C=128 BF16 cuBLASLt tile table for square triangle contractions where Lt beats cublasGemmStridedBatchedEx
// (keeps StridedEx for C>=256 wide models and np=1408 where StridedEx wins on real activations). Deterministic zero-workspace splitk=1 plans.
LF_ONCE_T bool bf16ContractLt(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                           const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p)
#if LF_BODY_T
{
  static const bool on = true && hopperKernels();
  static const int sms = [] { int dev = 0, n = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  const bool sxm = LF_TRI_SXM_TILES && sms >= 128;
  if (!on || C != 128 || np <= 272 || ldA < np || ldC != ldA || csA != (size_t)ldA * ldA || csC != csA) return false;
  if (!sxm && (double)np * np * np >= 1e10) return false;
  static const int tileEnv = -1;
  // Real-fold ABBA verified on H100 PCIe 350W (sms<128) and H100 SXM 700W (sms>=128), gated on both (np, ldA):
  // PCIe: (400,400)->330, (608,608)->29, (800,832)->29 (-15.7ms vs 421), (1008,1024)->197, (1200,1216)->201, (2048,2048)->29.
  // SXM:  (400,400)->184 (-0.64..-0.86% trunk), (1008,1024)->184 (-0.10..-0.27%), (4096,4096)->24 (-255ms R=1).
  const int wantTile = tileEnv >= 0 ? tileEnv :
      (np == 400 && ldA == 400 ? (sxm ? 184 : 330) :
       np == 608 && ldA == 608 ? 29 :
       np == 800 && ldA == 832 ? 29 :
       np == 1008 && ldA == 1024 ? (sxm ? 184 : 197) :
       np == 1200 && ldA == 1216 ? 201 :
       np == 2048 && ldA == 2048 ? 29 :
       sxm && np == 4096 && ldA == 4096 ? 24 : 0);
  static const size_t ltVer = cublasLtGetVersion();
  // Exhaustively verified across all 46 off-grid np widths in [592, 1408) on cuBLASLt 12.8.4 (capped <1408 to avoid
  // >1408 regressions like 1856/2144); m=1072 (L=1057..1072) and m=1344 (=7*192, L=1329..1344) keep StridedEx on 12.8.4.
  const bool tryOffGrid = LF_LT16_OFFGRID && !wantTile && np >= 592 && np < 1408 && !ltBenchWidth(np) && ltOffGridVer(ltVer) &&
                          !(ltVer == 120804 && (np == 1072 || np == 1344));
  if (!wantTile && !tryOffGrid) return false;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool ok; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, size_t, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto it = plans.find({np, ldA, csA, C, wantTile});
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatrixLayoutCreate(&pl.l, CUDA_R_16BF, np, np, ldA));
    int batch = C; long long stride = (long long)csA;
    CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
    if (tryOffGrid) {
      if (np > 1008 && np != 1200)
        pl.ok = ltOffGridTile201(ltVer, lt, pl.op, pl.l, pl.l, pl.l, pl.l, &pl.algo);
      if (!pl.ok)
        pl.ok = ltFirstPlain(ltVer, lt, pl.op, pl.l, pl.l, pl.l, pl.l, 8, np, &pl.algo);
      if (!pl.ok) {
        CB(cublasLtMatrixLayoutDestroy(pl.l));
        CB(cublasLtMatmulDescDestroy(pl.op));
        pl.l = nullptr; pl.op = nullptr;
      }
    } else {
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
      const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.l, pl.l, pref, 16, res, &got);
      CB(cublasLtMatmulPreferenceDestroy(pref));
      if (hs == CUBLAS_STATUS_NOT_SUPPORTED) got = 0; else CB(hs);
      for (int i = 0; i < got && !pl.ok; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
        uint32_t tile = 0, splitk = 1; size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS &&
            tile == (uint32_t)wantTile &&
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
            splitk <= 1) { pl.algo = res[i].algo; pl.ok = true; }
      }
      if (!pl.ok) {
        CB(cublasLtMatrixLayoutDestroy(pl.l));
        CB(cublasLtMatmulDescDestroy(pl.op));
        pl.l = nullptr; pl.op = nullptr;
      }
    }
    it = plans.emplace(std::make_tuple(np, ldA, csA, C, wantTile), pl).first;
  }
  if (!it->second.ok) return false;
  const Plan& pl = it->second;
  const float zero = 0.f;
  CB(cublasLtMatmul(lt, pl.op, &alpha, b, pl.l, a, pl.l, &zero, p, pl.l, p, pl.l, &pl.algo, nullptr, 0, STREAM));
  return true;
}
#else
;
#endif
// A small sm_120 card (an RTX PRO 4000, 70 SMs, the only count timed), a plane under 496 (from there the planes are rounded to 32-byte
// rows, LF_TRI_ROW32, and cuBLASLt's product is level or 6-10% ahead): the e4m3 contraction on f8k::triProd8K - the same bytes. 128
// channels, between the kernels before and after it as the program runs them, every plane from 160 to 480 in 16s against cuBLASLt's
// tile 20: 6 to 35% less, and level at 384, which stays with cuBLASLt.
#if defined(LF_AF3_MAIN_TU)              // (fp8pair.cu, its kernel, is linked into cf-af3 only)
#ifndef LF_TRI8_PROD12_HI_SM12
#define LF_TRI8_PROD12_HI_SM12 1         // 1: enable triProd8K on high-SM sm_120 (sms >= 170) while working set C*np*np*4 <= L2
#endif
LF_ONCE_T bool triProd8Takes(int np, int ldA, size_t csA, int ldC, size_t csC, int C, const void* a, const void* b, const void* p)
#if LF_BODY_T
{
  const int cc = ccOf(), sms = gemm16Sms();
  const bool sm120Lo = (cc == 120 || cc == 121) && sms < 150 && np < 496 && np != 384;
  bool sm120Hi = false;
  if (LF_TRI8_PROD12_HI_SM12 && cc == 120 && sms >= 170 && C > 0 && np >= 16 && np <= 512) {
    static LF_TLS size_t l2Bytes = 0;
    if (!l2Bytes) {
      int dev = 0, sz = 0;
      if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&sz, cudaDevAttrL2CacheSize, dev) == cudaSuccess && sz > 0)
        l2Bytes = (size_t)sz;
      else
        l2Bytes = 64u << 20;
    }
    sm120Hi = (size_t)C * (size_t)np * (size_t)np * 4u <= l2Bytes;
  }
  const bool sm89Ok = LF_TRI8_PROD12_SM89 && cc == 89 && sms <= 72 && np <= 208;
  if (!LF_TRI8_PROD12 || (!sm120Lo && !sm120Hi && !sm89Ok)) return false;
  if (sm89Ok) {
    static LF_TLS int compiled = -1;
    if (compiled < 0) { CaptureRelaxed scope; compiled = f8a::triProd8Compiled() ? 1 : 0; }
    if (!compiled) return false;
  }
  return !(np & 15) && !(ldA & 15) && !(ldC & 15) && !(csA & 15) && !(csC & 7) &&
         ldA >= np && ldC >= np && !(((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) && fitsSmem(f8a::triProd8Smem());
}
#else
;
#endif
#endif
inline void triContractTN(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, bool fp8, int L = 0, int prodLim = -1) {
#if LF_MX8TRI_LIVE_SM12 || LF_TRI_LIVE_PROD_SM89
  const int batch = (prodLim >= 0 && prodLim < C) ? prodLim : C;
#else
  (void)prodLim;
  const int batch = C;
#endif
  if (!fp8) {
#if LF_MX8TRI_LIVE_SM12 || LF_TRI_LIVE_PROD_SM89
    if (batch <= 0) return;
#endif
    const auto* x = (const __nv_bfloat16*)a; const auto* y = (const __nv_bfloat16*)b;
    if (ctrpp::contract(np, ldA, csA, ldC, csC, batch, alpha, x, y, p)) return;
    if (tc16::contract(np, ldA, csA, ldC, csC, batch, alpha, x, y, p)) return;
    if (ctr4s::contract(np, ldA, csA, ldC, csC, batch, alpha, x, y, p)) return;
#if LF_TRIPROD16_SM12 && defined(LF_AF3_MAIN_TU)
    if (triprod16sm12::tryContractTN(np, ldA, csA, ldC, csC, batch, alpha, x, y, p, STREAM)) {
      CK(cudaGetLastError());
      return;
    }
#endif
    if (bf16ContractLt(np, ldA, csA, ldC, csC, batch, alpha, x, y, p)) return;
    bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, y, ldA, csA, x, ldA, csA, p, ldC, csC, batch);
    return;
  }
  if (!capturingNow()) fp8LtHold();
#if LF_MX8TRI_LIVE_SM12 || LF_TRI_LIVE_PROD_SM89
#if LF_MX8TRI12 && defined(LF_AF3_MAIN_TU)
  mx8tri12::warm();
#endif
  if (batch <= 0) return;
#endif
  if (tc8::contract(np, ldA, csA, ldC, csC, batch, alpha, a, b, p, L)) return;
#if LF_TRIPROD8_WIDE && defined(LF_AF3_MAIN_TU)
  // Only batch planes are initialized. Contract and store the full np even
  // when tc8 accepts a shorter logical L for a different consumer.
  if (triprod8w::tryLaunchBf16(np, ldA, csA, ldC, csC, np, np, batch, C, alpha, a, b, p, STREAM)) {
    CK(cudaGetLastError());
    return;
  }
#endif
#if LF_MX8TRI12 && defined(LF_AF3_MAIN_TU)
#if !(LF_MX8TRI_LIVE_SM12 || LF_TRI_LIVE_PROD_SM89)
  mx8tri12::warm();
#endif
  if (mx8tri12::launch(np, ldA, csA, ldC, csC, batch, alpha, a, b, p, STREAM)) {
    CK(cudaGetLastError());
    return;
  }
#endif
#if defined(LF_AF3_MAIN_TU)              // (fp8pair.cu, its kernel, is linked into cf-af3 only)
  if (triProd8Takes(np, ldA, csA, ldC, csC, C, a, b, p)) {
    CK(f8a::launchTriProd8((const __nv_fp8_e4m3*)a, (const __nv_fp8_e4m3*)b, p, np, ldA, csA, ldC, csC, batch, alpha, STREAM));
    return;
  }
#endif
  fp8GemmTN(np, np, np, alpha, b, ldA, (long long)csA, a, ldA, (long long)csA, p, ldC, (long long)csC, batch);
}
inline void triContractTN(int np, size_t cs, int C, float alpha, const void* a, const void* b, __nv_bfloat16* p, bool fp8, int L = 0, int prodLim = -1) {
  triContractTN(np, np, cs, np, cs, C, alpha, a, b, p, fp8, L, prodLim);
}
inline void triContractTN8(int np, int ld, size_t cs, int C, float alpha, const void* a, const void* b, uint8_t* p,
                           cudaDataType ct = CUDA_R_8F_E4M3, const float* dScalePtr = nullptr) {
  fp8GemmTN(np, np, np, alpha, b, ld, (long long)cs, a, ld, (long long)cs, p, ld, (long long)cs, C, ct, 0.f, true, nullptr, dScalePtr);
}
inline void triContractTN8(int np, size_t cs, int C, float alpha, const void* a, const void* b, uint8_t* p) {
  triContractTN8(np, np, cs, C, alpha, a, b, p);
}
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
// Pick a plan before omitting any input planes. Keep the padded heuristic query
// and check the result on the shorter batch. Recheck addresses on every use.
struct Live80Plan {
  cublasLtHandle_t lt;
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t l, lp;
  cublasLtMatmulAlgo_t algo;
  uint32_t al[4];
  bool ok;
};
LF_ONCE_T const Live80Plan* live80Plan(int np, bool outgoing, int C, int planBatch, size_t cs, cudaDataType abd, cudaDataType cd)
#if LF_BODY_T
{
  if (!(planBatch > C && C > 0 &&
        ((LF_TRI_LIVE_PROD_SM80 && ccOf() == 80) || (LF_TRI_LIVE_PROD_SM86 && ccOf() == 86)))) return nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return nullptr; }
  static LF_TLS cublasLtHandle_t lt80[64] = {};
  static LF_TLS std::map<std::tuple<int, int, bool, int, int, size_t, int, int>, Live80Plan> plans80;
  if (!lt80[dev]) {
    CaptureRelaxed scope;
    CB(cublasLtCreate(&lt80[dev]));
  }
  const auto key = std::make_tuple(dev, np, outgoing, C, planBatch, cs, (int)abd, (int)cd);
  auto it = plans80.find(key);
  if (it == plans80.end()) {
    CaptureRelaxed scope;
    Live80Plan pl{};
    pl.lt = lt80[dev];
    const bool win80 = triWindow128(np);
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    auto mkLay = [&](int batch, cudaDataType dt) {
      cublasLtMatrixLayout_t lay;
      CB(cublasLtMatrixLayoutCreate(&lay, dt, np, np, np));
      if (batch > 1) {
        long long stride = (long long)cs;
        CB(cublasLtMatrixLayoutSetAttribute(lay, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        CB(cublasLtMatrixLayoutSetAttribute(lay, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      }
      return lay;
    };
    pl.l = mkLay(C, abd);
    pl.lp = mkLay(C, cd);
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[32];
    int got = 0;
#if LF_TRI_LIVE_PROD_SM86
    // Preserve bf16TileSm86's zero-workspace tiles on <=72-SM and 82-SM sm_86 cards instead of falling
    // back to cuBLAS's default 64x128 batched offer, while still checking the shortened batch up front.
    const Bf16Sm89Pick pick86 = (!win80 && ccOf() == 86) ? bf16TileSm86(ta, tb, np, np, np) : Bf16Sm89Pick{0, 0, false};
    if (pick86.tile) {
      cublasLtMatrixLayout_t lq = mkLay(planBatch, abd), lqp = mkLay(planBatch, cd);
      cublasLtMatrixLayout_t l1 = mkLay(1, abd), l1p = mkLay(1, cd);
      int more = 0;
      if (cublasLtMatmulAlgoGetHeuristic(lt80[dev], pl.op, lq, lq, lqp, lqp, pref, 16, res, &got) != CUBLAS_STATUS_SUCCESS)
        got = 0;
      const int batched = got;
      if (cublasLtMatmulAlgoGetHeuristic(lt80[dev], pl.op, l1, l1, l1p, l1p, pref, 16, res + got, &more) != CUBLAS_STATUS_SUCCESS)
        more = 0;
      got += more;
      CB(cublasLtMatmulPreferenceDestroy(pref));
      cublasLtMatrixLayoutDestroy(lq);
      cublasLtMatrixLayoutDestroy(lqp);
      cublasLtMatrixLayoutDestroy(l1);
      cublasLtMatrixLayoutDestroy(l1p);
      auto tryRange = [&](int lo, int hi, int want) {
        for (int i = lo; i < hi && !pl.ok; ++i) {
          if (res[i].state != CUBLAS_STATUS_SUCCESS || (i < batched && res[i].workspaceSize != 0)) continue;
          int t = 0, splitk = 1;
          size_t sz = 0;
          if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &sz) != CUBLAS_STATUS_SUCCESS ||
              cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS)
            continue;
          if (t != want || splitk > 1) continue;
          cublasLtMatmulHeuristicResult_t chk{};
          if (cublasLtMatmulAlgoCheck(lt80[dev], pl.op, pl.l, pl.l, pl.lp, pl.lp, &res[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
              chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize == 0) {
            pl.algo = res[i].algo;
            pl.ok = true;
          }
        }
      };
      for (int want : {pick86.tile, pick86.fallback}) {
        if (!want || pl.ok) continue;
        if (pick86.oneFirst) { tryRange(batched, got, want); if (!pl.ok) tryRange(0, batched, want); }
        else { tryRange(0, batched, want); if (!pl.ok) tryRange(batched, got, want); }
      }
    } else
#endif
    {
      const int qBatch = (!win80 && (double)np * np * np >= oneChannelFrom()) ? 1 : planBatch;
      cublasLtMatrixLayout_t lq = mkLay(qBatch, abd), lqp = mkLay(qBatch, cd);
      if (cublasLtMatmulAlgoGetHeuristic(lt80[dev], pl.op, lq, lq, lqp, lqp, pref, 32, res, &got) != CUBLAS_STATUS_SUCCESS)
        got = 0;
      CB(cublasLtMatmulPreferenceDestroy(pref));
      for (int i = 0; i < got && !pl.ok; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
        int tile = 0, splitk = 1;
        size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS)
          continue;
        if (splitk > 1) continue;
        if (win80) {
          if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) != CUBLAS_STATUS_SUCCESS ||
              tile != CUBLASLT_MATMUL_TILE_128x128)
            continue;
        }
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(lt80[dev], pl.op, pl.l, pl.l, pl.lp, pl.lp, &res[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize == 0) {
          pl.algo = res[i].algo;
          pl.ok = true;
        }
      }
      cublasLtMatrixLayoutDestroy(lq);
      cublasLtMatrixLayoutDestroy(lqp);
    }
    if (pl.ok) {
      const cublasLtMatmulAlgoCapAttributes_t cap[4] = {
          CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
          CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES};
      size_t sz = 0;
      for (int i = 0; i < 4; ++i)
        CB(cublasLtMatmulAlgoCapGetAttribute(&pl.algo, cap[i], &pl.al[i], sizeof(uint32_t), &sz));
    } else {
      cublasLtMatrixLayoutDestroy(pl.l);
      cublasLtMatrixLayoutDestroy(pl.lp);
      cublasLtMatmulDescDestroy(pl.op);
      pl.l = nullptr; pl.lp = nullptr; pl.op = nullptr;
    }
    it = plans80.emplace(key, pl).first;
  }
  return it->second.ok ? &it->second : nullptr;
}
#else
;
#endif
LF_ONCE_T bool live80Aligned(const Live80Plan& pl, const void* lhs, const void* rhs, const void* p)
#if LF_BODY_T
{
  const auto on = [](const void* q, uint32_t al) { return !al || (uintptr_t)q % al == 0; };
  return on(lhs, pl.al[0]) && on(rhs, pl.al[1]) && on(p, pl.al[2]) && on(p, pl.al[3]);
}
#else
;
#endif
// true when the producer may skip planes [C, planBatch): the plan exists and the buffers suit it
LF_ONCE_T bool live80Usable(int np, bool outgoing, int C, int planBatch, size_t cs, cudaDataType abd, cudaDataType cd,
                            const void* a, const void* b, const void* p)
#if LF_BODY_T
{
  const Live80Plan* pl = live80Plan(np, outgoing, C, planBatch, cs, abd, cd);
  return pl && live80Aligned(*pl, outgoing ? b : a, outgoing ? a : b, p);
}
#else
;
#endif
#endif

LF_ONCE_T void triContractBf16(bool outgoing, int np, size_t cs, int C, float alpha, const void* a,
                            const void* b, void* p, bool planAll = false,
                            cudaDataType abd = CUDA_R_16BF, cudaDataType cd = CUDA_R_16BF,
                            int planBatch = 0
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
                            , bool abChecked = false
#endif
                            )
#if LF_BODY_T
{
  // The approximate dispatchers below are bf16-typed; off the bf16 arm they are skipped rather than
  // re-instantiated, and their own cc gates would exclude pre-Ampere anyway.
  const bool bf16ab = (abd == CUDA_R_16BF);
  const __nv_bfloat16* a16 = (const __nv_bfloat16*)a; const __nv_bfloat16* b16 = (const __nv_bfloat16*)b;
  __nv_bfloat16* p16 = (__nv_bfloat16*)p;
#if LF_TRI_QUAD && defined(LF_AF3_MAIN_TU)
  if (triquad::ST.passOn && !SCRATCH_NS && bf16ab && (cd == CUDA_R_16BF) && approxAllowed(2) &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      triquad::eligible(ccOf(), triquad::ST.nLive, np, cs, C)) {
    const size_t tqBytes = triquad::scratchBytes(np, triquad::ST.nLive, C);
    unsigned char* tqBuf = scratch<unsigned char>(triquad::workKey, tqBytes, false);
    if (tqBuf) {
      fl90::PV_HACC_USED = true;
      if (triquad::tryRun(STREAM, outgoing, np, cs, C, alpha, a16, b16, p16, tqBuf, tqBytes, fl90::pvOvfSlot())) {
        CK(cudaGetLastError());
        return;
      }
    }
  }
#endif
#if LF_TRI_PURE32_I8 && defined(LF_AF3_MAIN_TU)
  if (trimul_pure32_i8::foldOn && !SCRATCH_NS && bf16ab && (cd == CUDA_R_16BF) && lfmath::allowApprox() && int8Asked() &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && trimul_pure32_i8::eligible(ccOf(), np, cs, C)) {
    const size_t p32Bytes = trimul_pure32_i8::scratchBytes(np, C);
    unsigned char* p32Buf = scratch<unsigned char>(trimul_pure32_i8::workKey, p32Bytes);   // (trunkRoom has asked for it already)
    fl90::PV_HACC_USED = true;
    CK(trimul_pure32_i8::run(STREAM, outgoing, np, C, alpha, a16, b16, p16, p32Buf, fl90::pvOvfSlot()));
    return;
  }
#endif
#if LF_TRI_MX_I4 && defined(LF_AF3_MAIN_TU)
#if LF_TRI_MX_I4_RHO_MILLI > 0 && !LF_TRI_MX_RHAD64_I8
#if !defined(LF_KSHARD) || LF_KSHARD == 0
#warning "Gated LF_TRI_MX_I4 requires LF_TRI_MX_RHAD64_I8=1. Using the ordinary contraction."
#endif
#else
  // A positive threshold requires both kernels. If either one declines,
  // continue with the ordinary dispatch below. Only zero selects direct I4.
  if (bf16ab && cd == CUDA_R_16BF && !SCRATCH_NS && approxAllowed(2) && int8Asked() &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
#if LF_TRI_MX_I4_RHO_MILLI > 0
      trimul_mx_rhad64::eligible(ccOf(), np, cs, C) &&
#endif
      trimul_mx_rhad64_i4::eligible(ccOf(), np, cs, C)) {
    bool ready;
    {
      CaptureRelaxed scope;
      ready = trimul_mx_rhad64_i4::ready();
#if LF_TRI_MX_I4_RHO_MILLI > 0
      ready = ready && trimul_mx_rhad64::ready();
#endif
    }
    if (ready) {
      if (!capturingNow()) (void)fl90::pvOvfDev();
      if (unsigned* ovf = fl90::pvOvfSlot()) {
        size_t bytes = trimul_mx_rhad64_i4::scratchBytes(np, C);
#if LF_TRI_MX_I4_RHO_MILLI > 0
        bytes = 256u + std::max(bytes, trimul_mx_rhad64::scratchBytes(np, C));
#endif
#if LF_TRI_JLM0
        const size_t jlBytes = tri_jlm0::scratchBytes(np, C);
        bytes += jlBytes;
#endif
        if (leverForScratch("tri.mxi4", { {"tri.mxi4", bytes} })) {
          if (auto* ws = scratch<unsigned char>("tri.mxi4", bytes, false)) {
            fl90::PV_HACC_USED = true;
#if LF_TRI_JLM0
            unsigned char* jlWs = ws;
            ws += jlBytes;
#if LF_TRI_JLM0_GRAM > 0
            // Only skip channels when the current (a16, b16) producer checked BOTH stored bf16
            // writes against ovf; unknown coverage leaves dDead=nullptr so quant checks every channel.
            const uint8_t* dDead = abChecked ? tri_jlm0::run(STREAM, outgoing, np, C, a16, b16, jlWs) : nullptr;
#else
            const uint8_t* dDead = tri_jlm0::run(STREAM, outgoing, np, C, a16, b16, jlWs);
#endif
            CK(cudaGetLastError());
#endif
#if LF_TRI_MX_I4_RHO_MILLI > 0
            uint8_t* useI8 = ws;
            ws += 256u;
            trimul_mx_rhad64_i4::probeRho(STREAM, outgoing, np, C, a16, b16, useI8);
            CK(cudaGetLastError());
            trimul_mx_rhad64_i4::run(STREAM, outgoing, np, C, alpha, a16, b16, p16, ws, ovf, useI8
#if LF_TRI_JLM0
                , dDead
#endif
            );
            CK(cudaGetLastError());
            trimul_mx_rhad64::run(STREAM, outgoing, np, C, alpha, a16, b16, p16, ws, useI8
#if LF_TRI_JLM0
                , dDead
#endif
            );
#else
            trimul_mx_rhad64_i4::run(STREAM, outgoing, np, C, alpha, a16, b16, p16, ws, ovf
#if LF_TRI_JLM0
                , nullptr, dDead
#endif
            );
#endif
            CK(cudaGetLastError());
            return;
          }
        }
      }
    }
  }
#endif
#endif
#if LF_TRI_MX_RHAD64_I8 && defined(LF_AF3_MAIN_TU)
  if (bf16ab && lfmath::allowApprox() && int8Asked() && trimul_mx_rhad64::eligible(ccOf(), np, cs, C)) {
    static LF_TLS int mxReady = -1;
    if (mxReady < 0) {
      CaptureRelaxed scope;
      mxReady = trimul_mx_rhad64::ready() ? 1 : 0;
    }
    if (mxReady > 0) {
      const size_t mxBytes = trimul_mx_rhad64::scratchBytes(np, C);
      if (leverForScratch("tri.mxrhad64", { {"tri.mxrhad64", mxBytes} })) {
        unsigned char* mxBuf = scratch<unsigned char>("tri.mxrhad64", mxBytes);
        trimul_mx_rhad64::run(STREAM, outgoing, np, C, alpha, a16, b16, p16, mxBuf);
        return;
      }
    }
  }
#endif
#if LF_TRI_HAD64_I8 && defined(LF_AF3_MAIN_TU)
  if (bf16ab && lfmath::allowApprox() && int8Asked() && trihad64_i8::eligible(ccOf(), np, cs, C)) {
    const size_t hBytes = trihad64_i8::scratchBytes(np, C);
    if (leverForScratch("tri.had64i8", { {"tri.had64i8", hBytes} })) {
      unsigned char* hBuf = scratch<unsigned char>("tri.had64i8", hBytes);
      CB(trihad64_i8::run(H, STREAM, outgoing, np, C, alpha, a16, b16, p16, hBuf));
      return;
    }
  }
#endif
#if LF_TRI_BEAN80 && defined(LF_AF3_MAIN_TU)
  if (bf16ab && lfmath::allowApprox() && tribean80::eligible(ccOf(), np, cs, C, a16, b16, p16) && tribean80::ready()) {
    const size_t tbBytes = tribean80::scratchBytes(np, C);
    if (leverForScratch("tri.bean80", { {"tri.bean80", tbBytes} })) {
      unsigned char* tbBuf = scratch<unsigned char>("tri.bean80", tbBytes);
      tribean80::run(outgoing, np, C, alpha, a16, b16, p16, tbBuf, STREAM);
      return;
    }
  }
#endif
#if LF_TRIPROD16_SM12 && defined(LF_AF3_MAIN_TU)
  if (bf16ab && cd == CUDA_R_16BF &&
      triprod16sm12::tryContractBf16(outgoing, np, cs, C, alpha, a16, b16, p16, STREAM)) {
    CK(cudaGetLastError());
    return;
  }
#endif
  const float zero = 0.f;
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
  if (planBatch > C) {   // the producer shortened the batch only after live80Usable() said yes: no fall-through
    const Live80Plan* pl = planAll ? nullptr : live80Plan(np, outgoing, C, planBatch, cs, abd, cd);
    const void* lhs = outgoing ? b : a;
    const void* rhs = outgoing ? a : b;
    if (!pl || !live80Aligned(*pl, lhs, rhs, p)) {
      fprintf(stderr, "LF_TRI_LIVE_PROD_SM%d: no plan for %d of %d planes at np %d, after the producer chose them\n", ccOf(), C, planBatch, np);
      lfExit(1);
    }
    CB(cublasLtMatmul(pl->lt, pl->op, &alpha, lhs, pl->l, rhs, pl->l, &zero, p, pl->lp, p, pl->lp,
                      &pl->algo, nullptr, 0, STREAM));
    return;
  }
#else
  (void)planBatch;
#endif
  if (bf16TileBig(!outgoing, np, C) || (bf16Tile(np, np, np, np, C, !outgoing) && tri16At(np)) ||
      (LF_BF16_TRI_SM89_MID && np >= 304 && np <= 352 &&
       bf16TileSm89Mid(outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, outgoing ? CUBLAS_OP_N : CUBLAS_OP_T, np, np, np, C, abd, cd).tile)) {
    if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, b, np, cs, a, np, cs, p, np, cs, C, abd, cd);
    else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, alpha, a, np, cs, b, np, cs, p, np, cs, C, abd, cd);
    return;
  }
  const bool window = triWindow128(np);
  if (window || (planAll && (double)np * np * np < oneChannelFrom())) {
    struct Plan {
      cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l, lp; cublasLtMatmulAlgo_t algo; bool ok;
#if LF_TRI16_TUNE
      bool tuned; Tune16 t;
#endif
    };
    static LF_TLS cublasLtHandle_t lt = nullptr;
    // the plan holds the batch, its stride and the two element types: one layout served all four
    // descriptors while they were all bf16, and cannot express a product of another type
    static LF_TLS std::map<std::tuple<int, bool, int, size_t, int, int>, Plan> plans;
    if (!lt) {
      CaptureRelaxed scope;
      CB(cublasLtCreate(&lt));
    }
    auto it = plans.find({np, outgoing, C, cs, (int)abd, (int)cd});
    if (it == plans.end()) {
      CaptureRelaxed scope;
      // (the key needs no planAll: inside the window both take the 128x128 candidate, outside only planAll plans)
      Plan pl{}; 
      CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
      CB(cublasLtMatrixLayoutCreate(&pl.l, abd, np, np, np));
      CB(cublasLtMatrixLayoutCreate(&pl.lp, cd, np, np, np));
      int batch = C; long long stride = (long long)cs;
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(pl.l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      CB(cublasLtMatrixLayoutSetAttribute(pl.lp, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
      CB(cublasLtMatrixLayoutSetAttribute(pl.lp, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
      cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
      size_t ws = 0;     // no workspace: the plan is captured in the trunk's CUDA graph as it is
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      cublasLtMatmulHeuristicResult_t res[32]; int got = 0;
      CB(cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.l, pl.l, pl.lp, pl.lp, pref, 32, res, &got));
      CB(cublasLtMatmulPreferenceDestroy(pref));
      for (int i = 0; i < got && !pl.ok; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
        int tile = 0, splitk = 1; size_t sz;
        if ((window && cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) != CUBLAS_STATUS_SUCCESS) ||
            cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS) continue;
        if (splitk <= 1 && (!window || tile == CUBLASLT_MATMUL_TILE_128x128)) {
          pl.algo = res[i].algo; pl.ok = true;
        }
      }
      if (!pl.ok) {
        CB(cublasLtMatrixLayoutDestroy(pl.l)); CB(cublasLtMatrixLayoutDestroy(pl.lp));
        CB(cublasLtMatmulDescDestroy(pl.op));
        pl.l = pl.lp = nullptr; pl.op = nullptr;
      }
      it = plans.emplace(std::make_tuple(np, outgoing, C, cs, (int)abd, (int)cd), pl).first;
    }
    if (it->second.ok) {          // (a cuBLAS without that candidate keeps its own pick, below)
      Plan& pl = it->second;
#if LF_TRI16_TUNE
      // Outside the 128x128 window, a 16-bit plane of more than 128 channels: this plan (the original first valid offer among 32) is the
      // incumbent the candidates are timed against, and it stays the plan of every call the tuned one cannot take.
      const void* lhs = outgoing ? b : a;
      const void* rhs = outgoing ? a : b;
      const cublasOperation_t ta = outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, tb = outgoing ? CUBLAS_OP_N : CUBLAS_OP_T;
      auto own = [&] { return cublasGemmStridedBatchedEx(H, ta, tb, np, np, np, &alpha, lhs, abd, np, (long long)cs, rhs, abd, np, (long long)cs, &zero,
                                                         p, cd, np, (long long)cs, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS; };
      if (!window && !pl.tuned && C > 128 && abd == CUDA_R_16BF && cd == CUDA_R_16BF && triTuneDevice() && !capturingNow()) {
        pl.tuned = true;
        auto inc = [&] { return cublasLtMatmul(lt, pl.op, &alpha, lhs, pl.l, rhs, pl.l, &zero, p, pl.lp, p, pl.lp, &pl.algo, nullptr, 0, STREAM) ==
                                CUBLAS_STATUS_SUCCESS; };
        float was = 0, gain = 0;
        pl.t = tune16Pick(lt, pl.op, pl.l, pl.l, pl.lp, &alpha, lhs, rhs, p, false, inc, own, &was, &gain);
        tune16Log(outgoing ? "flat TN" : "flat NT", np, np, C, pl.t, gain, "plan", was);
      }
      if (pl.t.kind == 1 && alignedFor(pl.t.al, lhs, rhs, p)) {
        CB(cublasLtMatmul(lt, pl.op, &alpha, lhs, pl.l, rhs, pl.l, &zero, p, pl.lp, p, pl.lp, &pl.t.algo, nullptr, 0, STREAM));
        return;
      }
      if (pl.t.kind == 2) { CB(own() ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED); return; }
#endif
      CB(cublasLtMatmul(lt, pl.op, &alpha, outgoing ? b : a, pl.l, outgoing ? a : b, pl.l, &zero, p, pl.lp, p, pl.lp,
                        &pl.algo, nullptr, 0, STREAM));
      return;
    }
  }
  if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, alpha, b, np, cs, a, np, cs, p, np, cs, C, abd, cd);
  else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, alpha, a, np, cs, b, np, cs, p, np, cs, C, abd, cd);
}
#else
;
#endif


