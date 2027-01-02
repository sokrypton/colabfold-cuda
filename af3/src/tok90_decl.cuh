// tok90_decl.cuh - tok90's parameter blocks, layouts and kernel declarations. The bodies: tok90_kernels.cuh, compiled in tok90_tu.cu alone; the launchers: tok90.cuh
// tok90.cuh - the diffusion transformer's token attention (48-wide heads, a sample a batch row) on Hopper (sm_90a): flash90.cuh's
// arithmetic - f16 scores seeded from the pair bias, the speculative softmax in f16 pairs, P's row sums by the tensor cores, O in
// f32 under the gate - for a grid whose rows are few (the samples) where flash90's are many.
//
// A block: one sample, one head, R query tiles of 64 SHARING the K and V tiles (flash90's rows share the bias tile; here every
// warpgroup has a bias tile of its own). A 48-wide head splits as 32 + 16 channels (64B + 32B swizzles): 4 TMA loads per key tile
// instead of 6, Q K^T in three k-steps (two on desc64, one on desc32), P V in four m64n32k16 + four m64n16k16 (half the wgmmas),
// and the row sum l in f32 ALU registers overlapped with P V (no mmaL or ONES buffer), freeing SMEM for NST = 4 stages.
#pragma once
#include "flash90_dev.cuh"

namespace tk90 {
// a tok90 unit's own flag words (each unit has its own copy: kernels write them, the driver reads all of them through tokOvfWords)
struct TokWords { unsigned* ovf; unsigned* mask; int* mx; cudaError_t err; };   // err: the first failed symbol lookup, for the driver's CK
TokWords tokWords0();
TokWords tokWords1();
TokWords tokWords2();
TokWords tokWords3();
using namespace fl90;
constexpr int D = 48, PL = BK * 16 * 2, PL32 = BK * 32 * 2, KV_B = 3 * PL;  // 32-ch plane 4 KB + 16-ch plane 2 KB = 6 KB
template <int R, int NST, bool QKV = false, bool SINGLE = false> struct Lay {
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;                       // bias r ... | K (32+16) | V (32+16)
  static constexpr int QG = R * (QKV ? 1 : 2) * KV_B;                                   // an item's queries and gates: Q r, G r ... (96-byte rows, two slots)
  // One work item per block needs no next query buffer. Each warp
  // stages its result over its own 16 query rows after consuming Q.
  static_assert(!SINGLE || R == 1);
  static constexpr int QGS = NST * STAGE, YS = QGS + (SINGLE ? 0 : 2 * QG);
  static constexpr int BARS = YS + (SINGLE ? QG : R * BQ * D * 2);
  static constexpr int BYTES = BARS + (4 * NST + 4) * 8 + 1024;   // (opus: + the V halves' full/empty, splitRel)
  static constexpr int THREADS = R * 128 + 32;
};

struct Params {
  CUtensorMap mq32;          // qkvg f16 [rows][n][4W]: box {32, 64, 1}, 64B swizzle (channels 0..31 of K or V)
  CUtensorMap mq;            // qkvg f16 [rows][n][4W]: box {16, 64, 1}, 32B swizzle (channels 32..47 of K or V)
  CUtensorMap mb;            // bias f16 [heads][n][stride]: box {64, 64, 1}, 128B swizzle
  CUtensorMap mg;            // qkvg again, box {48, 64, 1} unswizzled: an item's q and gate tiles
  half* out; const float* qBias;
  size_t outRowStride, outPosStride;
  int n, heads, rows, items; float scale;
  float e8;                  // > 0: the output e4m3 at that scale, a byte an element (the FP8 output projection's operand)
  bool splitRel = false;     // (opus, with Gemini: a stage's bias + K and its V on barriers of their own - the bias and K of tile
                             // t + 2 asked for once Q K^T(t) has read them, not after P V(t). AF3_TOK_SPLIT=0 off)
  bool biasPre = false;      // (opus, after Gemini: the bias is no kernel's output this step - made before the steps - so a
                             // one-item block's first stages ask for their bias tiles before the programmatic wait)
  bool headOuter = false;    // (ChatGPT: [head][sample][qg] order keeps KV contiguous while shrinking bias reuse distance 16x at long n)
  bool pack = false;         // (ChatGPT Board #72/#73/#74: pack odd-QT tail into 4x1 (+2H for QT%4==1) items to drop a wave on 132 SMs)
  int packFirst = 0;         // (nReg % gridDim.x: O(1) per-CTA NST=3 selector)
  // Flat fields for 6WG/7WG (occupy the 576..640 hole on CUDA 13 alignas(128) and grow 576->640 on CUDA 12.8 alignas(64);
  // avoids GCC PR103681 ABI-17 derived-struct tail-padding disagreement between host g++<=11 and nvcc device EDG).
  const half* qkvg = nullptr;
  int perH = 0, c6 = 0, rem = 0;
  bool halfEpi = false;
  bool pairTail5s3q = false;  // dense 5s3q only, in the padding before s192D
  float s192D = 18.f;  // (#1095: S192 anchor in 16a2, 10.f RD default; 18.f RU when off / !16a2)
};
static_assert(offsetof(Params, qkvg) == 576 && sizeof(Params) == 640, "tk90::Params flat ABI");
struct R2TailParams : Params {
  CUtensorMap mq32T;         // qkvg f16 box {32, 16, 1}, 64B swizzle (1,024 B)
  CUtensorMap mqT;           // qkvg f16 box {16, 16, 1}, 32B swizzle (512 B)
  CUtensorMap mbT;           // bias f16 box {16, 64, 1}, 32B swizzle (2,048 B)
};
struct ParamsQg8 : Params {
  CUtensorMap mq8;           // (#1129: 16a2 diffusion E4M3 Q8 SW_NONE {48, 64, 1 or 5})
};
static_assert(offsetof(ParamsQg8, mq8) == 640, "tk90::ParamsQg8 flat ABI");
using SixWgParams = Params;
// ---- #1119b LayR4_128E8: 128-CTA 3-WG 1-wave L=200 (193..208) 8a2 E8+QK8+B8+G8+S192 with merged 80-key stage 2 ----
template <bool B8>
struct LayR4_128E8 {
  static constexpr int B_STR   = B8 ? 4096 : (BQ * BK * 2);   // 64x64 bias (u8 or f16)
  static constexpr int B_TSTR  = B8 ? 1024 : (BQ * 16 * 2);   // 64x16 tail bias (u8 or f16)
  static constexpr int B80_STR = B_STR + B_TSTR;              // 5,120 B (B8) or 10,240 B (B16)
  static constexpr int K_SZ    = 4096;                        // 64 rows x 64 B (SW64 e4m3 K)
  static constexpr int V_SZ    = 8192;                        // 64 rows x 128 B (SW128 f16 V + chunk-6 ONES)
  static constexpr int KV_SZ   = K_SZ + V_SZ;                 // 12,288 B
  static constexpr int K80_SZ  = 5120;                        // 80 rows x 64 B (SW64 e4m3 K)
  static constexpr int V80_SZ  = 10240;                       // 80 rows x 128 B (SW128 f16 V + chunk-6 ONES)
  static constexpr int KV80_SZ = K80_SZ + V80_SZ;             // 15,360 B
  static constexpr int STAGE   = B8 ? (B_STR + 2 * KV_SZ)     : (3 * B_STR + KV_SZ);      // 28,672 B (B8) or 36,864 B (B16)
  static constexpr int STAGE80 = B8 ? (B80_STR + 2 * KV80_SZ) : (3 * B80_STR + KV80_SZ);  // 35,840 B (B8) or 46,080 B (B16)
  static constexpr int QGS     = 2 * STAGE + STAGE80;         // 93,184 B (B8) or 119,808 B (B16)
  static constexpr int BARS    = QGS + 3 * KV_B;              // 111,616 B (B8) or 138,240 B (B16)
  static constexpr int BYTES   = BARS + 64;                   // 111,680 B (B8) or 138,304 B (B16)
  static constexpr int THREADS = 384;                         // 3 consumer WGs, 1 CTA/SM, 160 regs/t native
};
static_assert(LayR4_128E8<true>::BYTES <= 135168 && LayR4_128E8<false>::BYTES <= 167936, "tok90R4_128E8K smem");
static_assert(LayR4_128E8<true>::STAGE % 1024 == 0 && LayR4_128E8<false>::STAGE % 1024 == 0 &&
              LayR4_128E8<true>::STAGE80 % 1024 == 0 && LayR4_128E8<false>::STAGE80 % 1024 == 0 &&
              LayR4_128E8<true>::B80_STR % 1024 == 0 && LayR4_128E8<false>::B80_STR % 1024 == 0,
              "tok90R4_128E8K: SW64/SW128 K/V bases must be 1024-B aligned");
struct VtParams : Params {
  CUtensorMap mvt;           // [samples * heads][nT64 * 24][128 B] e4m3 V^T, unswizzled
  float vtScale = 0.f;
  float pv8Shift = 11.f;     // (#1044: 9.f under --approx=2, 11.f under --approx=1 or AF3_TOK_PV8_9=0)
  int qtEven = 0;
  int g8 = 0;                // (#815: 1 = p.mg is [samples][n][768] uint8_t round_even(255 * sigmoid(gate)))
};
template <int R, int NST, int MB, bool E8 = false, bool QKV = false, bool PIPE = false, bool SHORT_K = false>
__global__ void __launch_bounds__(R * 128 + 32, MB) tok90K(const __grid_constant__ Params p);

// Single-item R=2, MB=2 Hopper token attention (AF3_TOK_R2=1): two 64-query warpgroups share K+V TMA tiles
// (halving K/V L2 traffic vs R=1), splits Q (qFull+0) from G (qFull+1, overlapped behind the K-loop), skips
// all OOB r=1 TMA loads and exits wg=1 early when (qg0+1)*BQ >= n, aliases Ys onto dead Q SMEM, and swizzles
// query groups outermost when multi-wave (SWZ=1) so tail 1-WG blocks pack cleanly into the final wave.
template <int NST, bool TAIL_SLOT = false, bool W128 = false> struct LayR2S {
  static constexpr int R = 2;
  static constexpr int KVP = W128 ? (BK * 128) : KV_B;     // 8,192 B (SW128 48x64 box + 16B/row ONES) vs 6,144 B
  static constexpr int STAGE = R * BIAS_B + 2 * KVP;       // 32,768 B (W128) vs 28,672 B
  static constexpr int BIAS_T = BQ * 16 * 2;               // 2,048 B
  static constexpr int PL32_T = 16 * 32 * 2;               // 1,024 B
  static constexpr int PL_T   = 16 * 16 * 2;               //   512 B
  static constexpr int KV_T   = PL32_T + PL_T;             // 1,536 B
  static constexpr int KVP_T  = W128 ? (16 * 128) : KV_T;  // 2,048 B (SW128) vs 1,536 B
  static constexpr int TAIL_STAGE = TAIL_SLOT ? (R * BIAS_T + 2 * KVP_T) : 0; // 8,192 B (W128) vs 7,168 B
  static constexpr int TAIL_O = NST * STAGE;
  static constexpr int QG = R * KV_B;                      // Q then Gate then Ys reuse the same R*KV_B slab -> 2 CTAs fit carveout!
  static constexpr int QGS = TAIL_O + TAIL_STAGE;
  static constexpr int BARS = QGS + QG;
  static constexpr int BYTES = BARS + (2 * NST + (TAIL_SLOT ? 4 : 3)) * 8;
  static constexpr int THREADS = R * 128 + 32;
};
template <int NST, bool E8, bool SHORT_K, bool SWZ, class P = Params, int AP_MODE = 0>
__global__ void __launch_bounds__(2 * 128 + 32, 2) tok90R2SingleK(const __grid_constant__ P p);

// One-wave R=3, MB=2 Hopper token attention for 513..528 tokens (AF3_TOK_R3=1): all 3 WGs (384 threads)
// are live consumers with no dedicated producer warp, giving 16 * 5 * 3 = 240 CTAs <= 264 slots (1 wave on 132 SMs)
// and cutting K/V TMA traffic by 40% vs R=2 (400 CTAs, 2 waves). 80 regs, 0 spills, 92,192 B SMEM.
struct LayR3W {
  static constexpr int R = 3, NST = 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;      // 36,864 B
  static constexpr int BIAS_T = BQ * 16 * 2;               // 2,048 B
  static constexpr int PL32_T = 16 * 32 * 2;               // 1,024 B
  static constexpr int PL_T   = 16 * 16 * 2;               //   512 B
  static constexpr int KV_T   = PL32_T + PL_T;             // 1,536 B
  static constexpr int TAIL_BYTES = R * BIAS_T + 2 * KV_T; // 9,216 B (fits inside tile 6's dead bias [0,24576), disjoint from V6 [30720,36864))
  static constexpr int QG = R * KV_B;                      // 18,432 B (Q, then Gate, then Ys per-warp)
  static constexpr int QGS = NST * STAGE;                  // 73,728 B
  static constexpr int BARS = QGS + QG;                    // 92,160 B
  static constexpr int BYTES = BARS + 4 * 8;               // 92,192 B (x2 + 2 KB resv = 186,432 <= 200,704 B = 196 KiB carveout!)
  static constexpr int THREADS = R * 128;                  // 384
};

// 3-stage one-wave R=3, MB=2 layout (AF3_TOK_R3_N3=1, default on): parks Q in slot 2 [73728, 92160)
// (dead before QK0, immediately released for tile 2), and stages compact tile 8 [73728, 82944) + Gate/Ys
// [82944, 101376) side-by-side in slot 2 after PV5. 110,632 B x 2 + 2 KB <= 228 KiB carveout (still 2 CTAs/SM = 1 wave).
struct LayR3W3 {
  static constexpr int R = 3, NST = 3;
  static constexpr int STAGE = LayR3W::STAGE;              // 36,864 B
  static constexpr int BIAS_T = LayR3W::BIAS_T;            // 2,048 B
  static constexpr int PL32_T = LayR3W::PL32_T;            // 1,024 B
  static constexpr int PL_T   = LayR3W::PL_T;              //   512 B
  static constexpr int KV_T   = LayR3W::KV_T;              // 1,536 B
  static constexpr int TAIL_BYTES = LayR3W::TAIL_BYTES;    // 9,216 B
  static constexpr int QG = LayR3W::QG;                    // 18,432 B
  static constexpr int QGS = 2 * STAGE;                    // 73,728 B (Q in slot 2)
  static constexpr int GATE_OFF = 2 * STAGE + TAIL_BYTES;  // 82,944 B (Gate & Ys side-by-side with tile 8 in slot 2)
  static constexpr int ONES = NST * STAGE;                 // 110,592 B (512 B shared 1/256 ONES plane, disjoint from tiles/Gate)
  static constexpr int BARS = ONES + 512;                  // 111,104 B
  static constexpr int BYTES = BARS + 5 * 8;               // 111,144 B (x2 + 2 KB <= 228 KiB carveout, still 2 CTAs/SM = 1 wave)
  static constexpr int THREADS = R * 128;                  // 384
};
template <bool E8, class P = Params, bool N3 = false, int NTILES = 9, int AP_MODE = 0, bool QK8 = false>
__global__ void __launch_bounds__(384, 2) tok90R3OneWaveK(const __grid_constant__ P p);

struct LayR400_128 {
  static constexpr int K_SZ   = 8192;                     // 64 rows x 128 B (48-ch SW128 one-box K)
  static constexpr int V_SZ   = 8192;                     // 64 rows x 128 B (48-ch SW128 one-box V + chunk-6 1/256 ONES)
  static constexpr int KV_SZ  = K_SZ + V_SZ;              // 16,384 B
  static constexpr int STAGE  = 5 * BIAS_B + KV_SZ;       // 57,344 B (covers both 5 bias+1 KV and 3 bias+2 KV = 57,344 B)
  static constexpr int BIAS_T = BQ * 16 * 2;              //  2,048 B
  static constexpr int K_T    = 2048;                     // 16 rows x 128 B (SW128 tail K)
  static constexpr int V_T    = 2048;                     // 16 rows x 128 B (SW128 tail V + chunk-6 1/256 ONES)
  static constexpr int KV_T   = K_T + V_T;                //  4,096 B
  static constexpr int TAIL   = 5 * BIAS_T + KV_T;        // 14,336 B (covers 3*2048 + 2*4096 = 14,336 B)
  static constexpr int OFF_T  = 3 * STAGE;                // 172,032 B
  static constexpr int QGS    = OFF_T + TAIL;             // 186,368 B
  static constexpr int BARS   = QGS + 5 * KV_B;           // 217,088 B
  static constexpr int BYTES  = BARS + 64;                // 217,152 B <= 232,448 B
  static constexpr int THREADS = 640;                     // 5 consumer WGs, 1 CTA/SM, 96 regs/t native
};
static_assert(LayR400_128::BYTES <= 232448, "tok90R400_128ctaK smem");
static_assert(LayR400_128::STAGE % 1024 == 0 && LayR400_128::OFF_T % 1024 == 0 && LayR400_128::BIAS_T % 1024 == 0,
              "tok90R400_128ctaK: SW128 K/V bases must be 1024-B aligned");
__global__ void __launch_bounds__(LayR400_128::THREADS, 1) tok90R400_128ctaK(const __grid_constant__ R2TailParams p);

// 16a2 L=385..400 B8 (code-1 u8 pair bias -> FP16 register decode, 100% FP16 WGMMA)
struct LayR400_128B8 {
  static constexpr int B_STR  = 4096;                       // 64x64 u8 SW64 bias
  static constexpr int B_TSTR = 1024;                       // 64x16 u8 SW_NONE tail bias
  static constexpr int K_SZ   = 8192;
  static constexpr int V_SZ   = 8192;
  static constexpr int KV_SZ  = K_SZ + V_SZ;                // 16,384 B
  static constexpr int STAGE  = 3 * B_STR + 2 * KV_SZ;      // 45,056 B (1024-aligned!)
  static constexpr int K_T    = 2048;
  static constexpr int V_T    = 2048;
  static constexpr int KV_T   = K_T + V_T;                  //  4,096 B
  static constexpr int TAIL   = 3 * B_TSTR + 2 * KV_T;      // 11,264 B (1024-aligned!)
  static constexpr int OFF_T  = 3 * STAGE;                  // 135,168 B
  static constexpr int QGS    = OFF_T + TAIL;               // 146,432 B
  static constexpr int BARS   = QGS + 5 * KV_B;             // 177,152 B
  static constexpr int BYTES  = BARS + 64;                  // 177,216 B <= 232,448 B
  static constexpr int THREADS = 640;
};
static_assert(LayR400_128B8::BYTES <= 232448, "tok90R400_128ctaB8K smem");
static_assert(LayR400_128B8::STAGE % 1024 == 0 && LayR400_128B8::OFF_T % 1024 == 0 && LayR400_128B8::B_TSTR % 1024 == 0,
              "tok90R400_128ctaB8K: SW128 K/V bases must be 1024-B aligned");
__global__ void __launch_bounds__(LayR400_128B8::THREADS, 1) tok90R400_128ctaB8K(const __grid_constant__ R2TailParams p);

template <bool B8>
struct LayR400_128E8 {
  static constexpr int B_STR   = B8 ? 4096 : BIAS_B;          // 64x64 bias (u8 or f16)
  static constexpr int B_TSTR  = B8 ? 1024 : (BQ * 16 * 2);   // 64x16 tail bias (u8 or f16)
  static constexpr int B80_STR = B_STR + B_TSTR;              // 5,120 B (B8) or 10,240 B (B16)
  static constexpr int K_SZ    = 4096;                        // 64 rows x 64 B (SW64 e4m3 K)
  static constexpr int V_SZ    = 8192;                        // 64 rows x 128 B (SW128 f16 V + chunk-6 ONES)
  static constexpr int KV_SZ   = K_SZ + V_SZ;                 // 12,288 B
  static constexpr int STAGE   = 3 * B_STR + 2 * KV_SZ;       // 36,864 B (B8) or 49,152 B (B16)
  static constexpr int K80_SZ  = 5120;                        // 80 rows x 64 B (SW64 e4m3 K)
  static constexpr int V80_SZ  = 10240;                       // 80 rows x 128 B (SW128 f16 V + chunk-6 ONES)
  static constexpr int KV80_SZ = K80_SZ + V80_SZ;             // 15,360 B
  static constexpr int STAGE80 = 3 * B80_STR + 2 * KV80_SZ;   // 46,080 B (B8) or 61,440 B (B16)
  static constexpr int QGS     = 2 * STAGE + STAGE80;         // 119,808 B (B8) or 159,744 B (B16)
  static constexpr int BARS    = QGS + 5 * KV_B;              // 150,528 B (B8) or 190,464 B (B16)
  static constexpr int BYTES   = BARS + 64;                   // 150,592 B <= 164 KiB (B8) or 190,528 B <= 196 KiB (B16)
  static constexpr int THREADS = 640;                         // 5 consumer WGs, 1 CTA/SM, 96 regs/t native
};
static_assert(LayR400_128E8<true>::BYTES <= 167936 && LayR400_128E8<false>::BYTES <= 200704, "tok90R400_128E8K smem");
static_assert(LayR400_128E8<true>::STAGE % 1024 == 0 && LayR400_128E8<false>::STAGE % 1024 == 0 &&
              LayR400_128E8<true>::B80_STR % 1024 == 0 && LayR400_128E8<false>::B80_STR % 1024 == 0 &&
              LayR400_128E8<true>::K80_SZ % 1024 == 0 && LayR400_128E8<true>::V80_SZ % 1024 == 0,
              "tok90R400_128E8K: SW64/SW128 K/V bases must be 1024-B aligned");
template <bool B8, bool G8 = false>
__global__ void __launch_bounds__(LayR400_128E8<B8>::THREADS, 1) tok90R400_128E8K(const __grid_constant__ R2TailParams p);
template <bool E8, bool APPROX>
__global__ void __launch_bounds__(384, 2) tok90R3FullK(const __grid_constant__ Params p);

// 2-stage SW128 single-box layout for tok90R3FullW128K (V/256 + #192s + ONES in spare chunk 6 + overlapped PV/QK).
// 100,384 B x 2 + 2 KB <= 228 KiB carveout (2 CTAs/SM = 1 full wave on 132 SMs).
struct LayR3W_W128 {
  static constexpr int R = 3, NST = 2;
  static constexpr int KVP = BK * 128;                     // 8,192 B (SW128 48x64 box + 16B/row ONES in chunk 6)
  static constexpr int STAGE = R * BIAS_B + 2 * KVP;       // 40,960 B
  static constexpr int QGS = NST * STAGE;                  // 81,920 B (Q, then Gate overlapped behind K-loop, then Ys)
  static constexpr int QG = R * KV_B;                      // 18,432 B
  static constexpr int BARS = QGS + QG;                    // 100,352 B
  static constexpr int BYTES = BARS + 4 * 8;               // 100,384 B
  static constexpr int THREADS = R * 128;                  // 384
};
template <bool E8>
__global__ void __launch_bounds__(384, 2) tok90R3FullW128K(const __grid_constant__ Params p);

struct LayR4W {
  static constexpr int R = 4, THREADS = R * 128;
  static constexpr int PL32_T = 16 * 32 * 2, KV_T = 16 * D * 2, BIAS_T = BQ * 16 * 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;           // 45,056 B per full 64-key tile
  static constexpr int TAIL_STAGE = R * BIAS_T + 2 * KV_T;      // 11,264 B for compact 16-key tile 3
  static constexpr int OFF_T3 = 3 * STAGE;                      // 135,168 B
  static constexpr int QGS = OFF_T3 + TAIL_STAGE;               // 146,432 B: Q (4 * 6144 = 24,576 B)
  static constexpr int GGS = QGS + R * KV_B;                    // 171,008 B: G (4 * 6144 = 24,576 B, disjoint from Q!)
  static constexpr int ONES = GGS + R * KV_B;                   // 195,584 B: 512 B shared 1/256 ONES plane
  static constexpr int BARS = ONES + 512;                       // 196,096 B: 4 full + qFull + gFull = 6 bars
  static constexpr int BYTES = BARS + 64;                       // 196,160 B (191.6 KiB <= 196 KiB carveout)
};
template <bool E8, int AP_MODE = 0>
__global__ void __launch_bounds__(512, 1) tok90R4OneWaveK(const __grid_constant__ R2TailParams p);

// (Gemini C130) 128-CTA 3-WG Hybrid one-wave kernel for L=193..208 (heads=16, rows=5, sms>=128):
//   blk 0..4: share K/V of sample=blk across 3 WGs (q0, q1, q3);
//   blk 5,6:  share bias[q2] across 2 WGs (samples 0,1 and 2,3);
//   blk 7:    1 WG (q2, sample 4).
// 100% bit-exact WGMMA across all 4 modes (8p/16p/8a/16a), REG:70 STACK:0, -2.3 ms standalone at L=200!
// (fable 12-19, W = true: a K or V tile is ONE 96-B-wide TMA box under the 128-B swizzle instead of a 64-B box + a 32-B box.
//  A request costs its issuing thread ~140 ns whatever it carries, so this halves the K / V requests; the box lands with 128 B
//  reserved a row, 16-B chunk c of row r at chunk c ^ (r & 7), the two spare chunks untouched (patches/fable-tma96.cu), which is
//  the layout an SW128 descriptor reads: QK takes the three K slices at +0 / +2 / +4, and PV is ONE m64n48 wgmma instead of
//  n32 + n16. A tile then holds 8,192 B (tail 2,048 B) of shared memory for 6,144 (1,536) B of data.)
// (#1608, B8: the pair bias arrives as e4m3 bytes, a 64 x 64 tile in 4,096 B and the 64 x 16 tail in 1,024 B. A stage then
//  holds one bias tile and four K / V tiles (the two-sample blocks) or three bias tiles and two K / V tiles: 36,864 B.)
template <bool W = false, bool FT = false, bool B8 = false> struct LayR4_128T {   // (fable #824, FT: stage 3 is a full 64-key stage)
  static constexpr int BIAS_S = B8 ? BQ * BK : BIAS_B;           // a 64 x 64 bias tile: 8,192 B of f16; B8: 4,096 B
  static constexpr int BIAS_T = B8 ? BQ * 16 : BQ * 16 * 2;      // 2,048 B; B8: 1,024 B
  static constexpr int PL32_T = 16 * 32 * 2;                     // 1,024 B
  static constexpr int PL16_T = 16 * 16 * 2;                     //   512 B
  static constexpr int KV_T   = PL32_T + PL16_T;                 // 1,536 B of data in a tail K or V tile
  static constexpr int KVP    = W ? 64 * 128 : KV_B;             // shared memory a K or V tile holds: 8,192 / 6,144 B
  static constexpr int KVP_T  = W ? 16 * 128 : KV_T;             //                       the tail's: 2,048 / 1,536 B
  static constexpr int STAGE  = B8 ? BIAS_S + 4 * KVP : 3 * BIAS_B + 2 * KVP;   // 36,864 B (>= BIAS_B + 4*KV_B = 32,768 B); W: 40,960 B; W + B8: 36,864 B
  static constexpr int TAIL   = FT ? STAGE : (B8 ? BIAS_T + 4 * KVP_T : 3 * BIAS_T + 2 * KVP_T);   //  9,216 B (>= BIAS_T + 4*KV_T =  8,192 B); W: 10,240 B; W + B8: 9,216 B; FT: a full stage
  static constexpr int OFF_T3 = 3 * STAGE;                       // 110,592 B
  static constexpr int QGS    = OFF_T3 + TAIL;                   // 119,808 B
  static constexpr int GGS    = QGS + 3 * KV_B;                  // 138,240 B
  static constexpr int ONES   = GGS + 3 * KV_B;                  // 156,672 B
  static constexpr int BARS   = ONES + 512;                      // 157,184 B
  static constexpr int BYTES  = BARS + 6 * 8;                    // 157,232 B <= 232,448 B; W: 170,544 B
  static constexpr int THREADS = 384;
};
using LayR4_128 = LayR4_128T<false>;
static_assert(LayR4_128::BYTES <= 232448 && LayR4_128T<true>::BYTES <= 232448, "tok90R4_128ctaK smem");
static_assert(LayR4_128T<false, true>::BYTES <= 232448 && LayR4_128T<true, true>::BYTES <= 232448, "tok90R4_128ctaK full-tail smem");
static_assert(LayR4_128T<true, true>::QGS % 1024 == 0, "tok90R4_128ctaK full-tail: stage 3 ends on a 1,024-B boundary");
static_assert(LayR4_128T<true>::STAGE % 1024 == 0 && LayR4_128T<true>::OFF_T3 % 1024 == 0 && (3 * LayR4_128T<true>::BIAS_T) % 1024 == 0,
              "tok90R4_128ctaK: SW128 K / V tiles need 1,024-B aligned bases");
static_assert(LayR4_128T<true, false, true>::BYTES <= LayR4_128T<true>::BYTES && LayR4_128T<true, false, true>::STAGE % 1024 == 0 &&
              LayR4_128T<true, false, true>::OFF_T3 % 1024 == 0 && LayR4_128T<true, false, true>::BIAS_S % 1024 == 0 &&
              LayR4_128T<true, false, true>::BIAS_T % 1024 == 0 &&
              LayR4_128T<true, false, true>::STAGE >= 3 * LayR4_128T<true, false, true>::BIAS_S + 2 * LayR4_128T<true, false, true>::KVP,
              "tok90R4_128ctaK 8-bit bias form: stage layout");
// (AP_MODE: 0 plain softmax, 1 short exponent, 2 the level-2 path (S192 + ONES), 3 = 2 with the pair bias as e4m3 bytes (#1608))
template <bool E8, int AP_MODE = 0, bool W128 = false, bool T80 = false, bool FT = false>
__global__ void __launch_bounds__(LayR4_128::THREADS, 1) tok90R4_128ctaK(const __grid_constant__ R2TailParams p);
template <bool B8, bool G8 = false>
__global__ void __launch_bounds__(LayR4_128E8<B8>::THREADS, 1) tok90R4_128E8K(const __grid_constant__ R2TailParams p);
// the shipped forms, by test_tok90 on a GH200 (us a call over 24 back to back, against flashGridHalf's 64-key form; one sample):
// one query tile a block and two blocks an SM - 256 tokens 6.0 / 9.1, 384 7.5 / 11.7, 512 8.8 / 13.9, 768 13.8 / 23.8,
// 1,024 17.9 / 30.1 - and from 896 tokens, or past four work items an SM, two query tiles a block (1,024: 17.0; five samples at
// 512 27.2 / 39.3, at 1,024 77.2 / 118.7). Four tiles a block were behind at every length (1,024: 26.9), one block an SM of one
// tile level to 512 and behind from 768 (20.1). relRMS from an f32 reference 5.5e-4 against 3.7e-4: the scores are f16 here.
// 4-WG Multi-Sample Shared-Bias Token Attention (AF3_TOK_2X2=1):
// Pairs samples (0,1) and (2,3) in 2 samples x 2 query tiles (sharing both bias across samples AND K/V across 2 qt: -28.6% bytes),
// and runs sample 4 in 1 sample x 4 query tiles (sharing K/V 4-way: -21.4% bytes), all head-outer in one launch with 4 consumer WGs
// + 32-thr producer (544 thr -> 120 regs/thr, 4 stages x 44 KiB + 48 KiB QG/YS reuse = 225 KiB <= 227 KiB).
template <bool PIPE = false>
struct Lay2x2 {
  static constexpr int NST = 4;
  static constexpr int STAGE = 4 * BIAS_B + 2 * KV_B;          // 44 KiB (holds either 2 bias + 2 KV = 40 KiB, or 4 bias + 1 KV = 44 KiB)
  static constexpr int QG = 4 * 2 * KV_B;                      // 48 KiB (1 slot; reused for YS = 24 KiB after barrier.cta.sync 1, 512)
  static constexpr int QGS = NST * STAGE;
  static constexpr int ONES = QGS + QG;                        // 512 B shared 1/256 ONES plane (ChatGPT #282)
  static constexpr int BARS = ONES + 512;
  static constexpr int BYTES = BARS + (2 * NST + 2) * 8 + 1024;
  static constexpr int THREADS = PIPE ? (4 * 128 + 128) : (4 * 128 + 32); // 640 thr (32/112 setmaxnreg) for PIPE, 544 thr otherwise
};
static_assert(Lay2x2<false>::BYTES <= 232448, "tok90_2x2K shared memory");
static_assert(Lay2x2<true>::BYTES <= 232448, "tok90_2x2K PIPE shared memory");
template <bool E8 = false, int LAST_W = 64, bool PEAKS = true, bool DOKK = true, bool PIPE = false, bool EREL = false, bool PV_HACC = false, int AP_MODE = 0>
__global__ void __launch_bounds__(Lay2x2<PIPE>::THREADS, 1) tok90_2x2K(const __grid_constant__ Params p);

// 5-WG Multi-Sample Shared-Bias Token Attention (ChatGPT Board #75, AF3_TOK_5WG):
// Covers 5 samples x 2 consecutive query tiles in TWO CTAs (5 active WGs/CTA: 2x2 + 1 sample-4 query, 52 KiB/stage x 3 + 60 KiB QG = 216 KiB).
// Drops L=1000 320 -> 256 items (3 -> 2 waves on 132 SMs) and L=1400 448 -> 352 (4 -> 3 waves).
// Leaves gates in SMEM during attention loop (-12 live regs/thr) and reuses each WG's dead Q slot as 6 KiB Y scratch (40/88 setmaxnreg, 768 thr).
struct Lay5Wg {
  static constexpr int NST = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int K_OFF = 2 * BIAS_B;                     // 16 KiB
  static constexpr int V_OFF = K_OFF + 3 * PLANE128;           // 40 KiB
  static constexpr int STAGE = V_OFF + 3 * PLANE128;           // 64 KiB (65,536 B, 1024-aligned!)
  static_assert((STAGE & 1023) == 0, "Lay5Wg STAGE 1024-aligned");
  static constexpr int QONLY = 5 * KV_B;                       // 30 KiB (30,720 B): 5 WGs x Q only
  static constexpr int QGS = NST * STAGE;                      // 192 KiB (196,608 B)
  static constexpr int BARS = QGS + QONLY;                     // 227,328 B
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024; // 228,440 B <= 232,448 B
  static constexpr int THREADS = 5 * 128 + 128;                // 768 thr (6 WGs -> 80 regs/thr -> 40/88 setmaxnreg)
};
static_assert(Lay5Wg::BYTES <= 232448, "tok90_5wgK shared memory");
template <bool E8, int LAST_W, bool PV_HACC = false, int AP_MODE = 0, bool PIPE = false>
__global__ void __launch_bounds__(Lay5Wg::THREADS, 1) tok90_5wgK(const __grid_constant__ Params p);

// 6-WG Multi-Sample Shared-Bias Token Attention with SS-WGMMA Q-in-SMEM (ChatGPT #177, AF3_TOK_6WG):
// 7 WGs (896 thr -> 7 x 72 = 504 reg pool -> 24 producer + 6 x 80 consumers).
// Moves scaled Q into SMEM (SWIZZLE_64B + SWIZZLE_32B, SS-WGMMA for QK) and reads G via __ldg in epilogue,
// fitting full bit-exact FP32 PV accumulators in 80 regs with STACK:0 and 0 C75xx.
// Covers 6 query tiles in 5 CTAs (2x 2x3 + 3x 3x2, 0 dead), final 7 in 6 CTAs (1 dead), final 4 in 4 CTAs (4 dead).
// Drops N=1200 (QT=19) 384 -> 256 CTAs (3 -> 2 waves on 132 SMs, -19.3% staged bytes), plus -15..-31% CTAs & staged bytes at 600/800/1000/1400.
struct Lay6Wg {
  static constexpr int NST = 3;
  static constexpr int V_OFF = 36 * 1024;                      // 36 KiB front for Bias + K (3B+2K=36 or 2B+3K=34)
  static constexpr int PLANE128 = 8192;                        // 64 rows x 128 B SW128
  static constexpr int STAGE = V_OFF + 3 * PLANE128;           // 60 KiB (61,440 B, 1024-aligned!)
  static_assert((STAGE & 1023) == 0, "Lay6Wg STAGE 1024-aligned");
  static constexpr int QONLY = 6 * KV_B;                       // 36 KiB (36,864 B): 6 WGs x 6 KiB swizzled Q (reused as Ys)
  static constexpr int QGS = NST * STAGE;                      // 180 KiB (184,320 B)
  static constexpr int BARS = QGS + QONLY;                     // 221,184 B
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024; // 222,280 B <= 232,448 B
  static constexpr int THREADS = 6 * 128 + 128;                // 896 thr (24 prod + 6x80 cons)
};
static_assert(Lay6Wg::BYTES <= 232448, "tok90_6wgK shared memory");

struct Cfg6 { uint8_t is2x3, s0, s1, s2, q0, q1, q2, deadWg; };
template <bool E8, int LAST_W, bool PV_HACC = false, bool PIPE = false, int AP_MODE = 0, bool GTMA = true>
__global__ void __launch_bounds__(Lay6Wg::THREADS, 1) tok90_6wgK(const __grid_constant__ SixWgParams p);

// 7-WG Producerless 72-Reg SS-WGMMA Token Attention for N in [577, 640] (QT=10, ChatGPT #182a, AF3_TOK_7WG_600):
// 7 WGs x 72 regs = 504 <= 512 (no setmaxnreg, no dedicated producer WG). Distributed TMA across WGs with 2-stage
// lookahead (NST=3, 56 KiB/stage, 211 KiB SMEM). Non-persistent 128-CTA launch = 1 WAVE on >=128 SMs vs C99's 208 CTAs (2 waves).
struct WgRole7 { uint8_t active, row, qt, bIdx, sIdx, tmaKind, tmaSlot, tmaCoord; };

struct Lay7Wg {
  static constexpr int NST = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int STAGE = 60 * 1024;                        // 61,440 B (60 KiB, 1024-aligned!)
  static_assert((STAGE & 1023) == 0, "Lay7Wg STAGE 1024-aligned");
  static constexpr int QONLY = 7 * KV_B;                         // 42 KiB (43,008 B)
  static constexpr int QGS = NST * STAGE;                        // 180 KiB (184,320 B)
  static constexpr int BARS = QGS + QONLY;                       // 227,328 B
  static constexpr int BYTES = BARS + (2 * NST + 1) * 8 + 1024;  // 228,408 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (7 WGs x 72 regs = 504)
};
static_assert(Lay7Wg::BYTES <= 232448, "tok90_7wg600K shared memory");
template <bool E8, int LAST_W, bool PV_HACC = false, int AP_MODE = 0, bool GTMA = true, bool B8 = false>
__global__ void __launch_bounds__(Lay7Wg::THREADS, 1) tok90_7wg600K(const __grid_constant__ R2TailParams p);

// ---- Gemini PV8T token attention consumers (AF3_QKVG8=3, Fable e4m3 V^T layout, ChatGPT 21:12 NST=4 slab) ----
static constexpr int VT_RAW = 48 * 64;             // 3,072 B per (sample, head, 64-key tile)
static constexpr int VT_SLAB = 512 + VT_RAW;       // 3,584 B: 512 B permanent e4m3 ONES (0x20=0.125) + 3,072 B V^T

struct Lay6WgVT {
  static constexpr int NST = 4;
  static constexpr int FRONT = 36864;                            // 3B+2K (36 KiB) or 2B+3K (34 KiB) or 6G (36 KiB)
  static constexpr int STAGE = FRONT + 3 * VT_SLAB + 512;        // 48,128 B (1024-aligned for SWIZZLE_128B bias!)
  static_assert((STAGE & 1023) == 0, "Lay6WgVT STAGE must be 1024-aligned");
  static constexpr int QONLY = 6 * KV_B;                         // 36,864 B
  static constexpr int QGS = NST * STAGE;                        // 192,512 B
  static constexpr int BARS = QGS + QONLY;                       // 229,376 B
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024;  // 230,488 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (6 math WGs @ 80 regs + 1 TMA WG @ 24 regs)
};
static_assert(Lay6WgVT::BYTES <= 232448, "Lay6WgVT smem");
template <bool E8, int LAST_W, bool QK8 = false, bool PV8_E5 = false>
__global__ void __launch_bounds__(Lay6WgVT::THREADS, 1) tok90_6wg_pv8tK(const __grid_constant__ VtParams p);

struct Lay5WgVT {
  static constexpr int NST = 3;
  static constexpr int STAGE = 2 * BIAS_B + 3 * KV_B + 3 * VT_SLAB + 512; // 46,080 B (1024-aligned for SWIZZLE_128B bias!)
  static_assert((STAGE & 1023) == 0, "Lay5WgVT STAGE must be 1024-aligned");
  static constexpr int TX = 2 * BIAS_B + 3 * KV_B + 3 * VT_RAW;
  static constexpr int QG = 5 * 2 * KV_B;
  static constexpr int QGS = NST * STAGE;
  static constexpr int BARS = QGS + QG;
  static constexpr int BYTES = BARS + (2 * NST + 2) * 8 + 1024;
  static constexpr int THREADS = 6 * 128;                        // 768 thr (5 math WGs @ 88 regs + 1 TMA WG @ 40 regs)
};
static_assert(Lay5WgVT::BYTES <= 232448, "Lay5WgVT smem");
template <bool E8, int LAST_W, bool QK8 = false, bool PV8_E5 = false>
__global__ void __launch_bounds__(Lay5WgVT::THREADS, 1) tok90_5wg_pv8tK(const __grid_constant__ VtParams p);

// ---- Gemini PV8T L=600 (7wg600, QT==10, 128 CTAs) & L=400 (R3, NTILES=7, 240 CTAs = 2 CTAs/SM) ----
struct Lay7WgVT {
  static constexpr int NST = 3;
  static constexpr int FRONT = 4 * BIAS_B + 2 * KV_B;            // 45,056 B (covers both 4B+2K=45,056 & 2B+3K=34,816 across decodeRole600!)
  static constexpr int STAGE = 56320;                            // ceil1024(45,056 + 3*3,584 = 55,808) = 55 * 1024, 1024-aligned!
  static_assert((STAGE & 1023) == 0 && FRONT + 3 * VT_SLAB <= STAGE, "Lay7WgVT STAGE 1024-aligned & fits 3 VT slabs");
  static constexpr int QONLY = 7 * KV_B;                         // 43,008 B (42 * 1024)
  static constexpr int QGS = NST * STAGE;                        // 168,960 B
  static constexpr int BARS = QGS + QONLY;                       // 211,968 B
  static constexpr int BYTES = BARS + (2 * NST + 1) * 8 + 1024;  // 213,048 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (REG:72 STACK:0)
};
static_assert(Lay7WgVT::BYTES <= 232448, "Lay7WgVT smem");
__global__ void __launch_bounds__(32) tok90_spMaskK(const __grid_constant__ VtParams p, int forceLast);
template <int OPT>
__global__ void __launch_bounds__(256) tok90_spMaskOptK(const __grid_constant__ VtParams p, int forceLast);
template <bool E8, int LAST_W, bool QK8 = false, bool PV8_E5 = false, bool TOK_SP = false>
__global__ void __launch_bounds__(Lay7WgVT::THREADS, 1) tok90_7wg600_pv8tK(const __grid_constant__ VtParams p);

struct R3VtParams : R2TailParams {
  CUtensorMap mvt;
  float vtScale;
  float pv8Shift;
};

struct LayR3VT {
  static constexpr int R = 3, NST = 3, THREADS = R * 128;
  static constexpr int BIAS_T = LayR3W::BIAS_T, PL32_T = LayR3W::PL32_T, KV_T = LayR3W::KV_T;
  static constexpr int FRONT = R * BIAS_B + KV_B;                // 30,720 B (3 bias + 1 K)
  static constexpr int STAGE = 34816;                            // 34 * 1024 (1024-aligned! FRONT + VT_SLAB = 34,304 <= 34,816)
  static_assert((STAGE & 1023) == 0 && FRONT + VT_SLAB <= STAGE, "LayR3VT stage");
  static constexpr int QGS = 2 * STAGE;                          // Q in slot 2 (18,432 <= FRONT = 30,720 -> never touches ONES!)
  static constexpr int BARS = NST * STAGE;                       // 104,448 B
  static constexpr int BYTES = BARS + 64;                        // 104,512 B (x2 + 2 KB = 211 KiB <= 228 KiB -> 2 CTAs/SM!)
};
static_assert(LayR3VT::BYTES * 2 <= 232448, "LayR3VT 2 CTAs/SM");
template <bool E8>
__global__ void __launch_bounds__(384, 2) tok90R3_pv8tK(const __grid_constant__ R3VtParams p);

// Default-OFF 1-wave 128-CTA 5-WG L=400 QK8+VT8 consumer (AF3_TOK_R400_PV8T=1).
// Stage layout: [Biases | Ks | VT_SLABs] so SW64/SW128 Bias/K stay 1024-B aligned and SW_NONE VT_SLAB stays >=512-B aligned.
template <bool B8, bool G8>
struct LayR400_128E8Pv8t {
  static constexpr bool compact = B8 && G8;
  static constexpr int B_STR    = B8 ? 4096 : BIAS_B;
  static constexpr int B_TSTR   = B8 ? 1024 : (BQ * 16 * 2);
  static constexpr int B80_STR  = B_STR + B_TSTR;               // 5,120 B (B8) or 10,240 B (B16)
  static constexpr int K_SZ     = 4096;                         // 64 rows x 64 B (SW64 e4m3 K)
  static constexpr int K80_SZ   = 5120;                         // 80 rows x 64 B (SW64 e4m3 K)
  static constexpr int RAW_S    = compact ? (5 * B_STR + K_SZ + VT_SLAB) : (3 * B_STR + 2 * K_SZ + 2 * VT_SLAB);
  static constexpr int RAW_S80  = compact ? (5 * B80_STR + K80_SZ + 2 * VT_SLAB) : (3 * B80_STR + 2 * K80_SZ + 4 * VT_SLAB);
  static constexpr int STAGE    = (RAW_S + 1023) & ~1023;       // 28,672 (T,T), 27,648 (T,F), 39,936 (F,*)
  static constexpr int STAGE80  = (RAW_S80 + 1023) & ~1023;     // 37,888 (T,T), 39,936 (T,F), 55,296 (F,*)
  static constexpr int QGS      = 2 * STAGE + STAGE80;          // 95,232 B (B8) or 135,168 B (B16)
  static constexpr int BARS     = QGS + 5 * KV_B;               // 125,952 B (B8) or 165,888 B (B16)
  static constexpr int BYTES    = BARS + 64;                    // 126,016 B <= 132 KiB (B8) or 165,952 B <= 164 KiB (B16)
  static constexpr int THREADS  = 640;
  static_assert(BYTES <= (B8 ? 135168 : 167936), "tok90R400_128E8Pv8tK smem carveout bin");
  static_assert((STAGE & 1023) == 0 && (STAGE80 & 1023) == 0 && (B_STR & 1023) == 0 && (B80_STR & 1023) == 0 &&
                (K_SZ & 1023) == 0 && (K80_SZ & 1023) == 0 && (QGS & 1023) == 0,
                "tok90R400_128E8Pv8tK: SW64/SW128 bases must be 1024-B aligned");
  static_assert((VT_SLAB & 511) == 0, "tok90R400_128E8Pv8tK: VT_SLAB must be 512-B aligned");
  static_assert((compact ? (5 * B_STR + K_SZ + VT_SLAB) : (3 * B_STR + 2 * K_SZ + 2 * VT_SLAB)) <= STAGE, "STAGE nB=5/3");
  static_assert((compact ? (2 * B_STR + 2 * K_SZ + 2 * VT_SLAB) : (3 * B_STR + 2 * K_SZ + 2 * VT_SLAB)) <= STAGE, "STAGE nS=2");
  static_assert((compact ? (5 * B80_STR + K80_SZ + 2 * VT_SLAB) : (3 * B80_STR + 2 * K80_SZ + 4 * VT_SLAB)) <= STAGE80, "STAGE80 nB=5/3");
  static_assert((compact ? (2 * B80_STR + 2 * K80_SZ + 4 * VT_SLAB) : (3 * B80_STR + 2 * K80_SZ + 4 * VT_SLAB)) <= STAGE80, "STAGE80 nS=2");
};
template <bool B8, bool G8, bool PV8_E5>
__global__ void __launch_bounds__(640, 1) tok90R400_128E8Pv8tK(const __grid_constant__ R3VtParams p);

// ---- ChatGPT #354 SW128 {48,64,5} + untouched ONES holes + single m64n56k16 / m64n48k16 WGMMA! ----
struct Lay5s2q {
  static constexpr int NB = 3;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;                              // 64 rows x 128 B SW128
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 24,576 B (24 KiB, offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * PLANE128;                       // 40,960 B (40 KiB, 1024-aligned!)
  static constexpr int KV_TX = 5 * KV_B;                             // 30,720 B (30 KiB box bytes!)
  static constexpr int KV_OFF = BIAS_RING;                           // 24,576 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 147,456 B
  static constexpr int QONLY = 2 * KV_SLOT;                          // 81,920 B (Q0 + Q1, 40 KiB each!)
  static constexpr int BARS = Q_OFF + QONLY;                         // 229,376 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 230,520 B <= 232,448 B
  static constexpr int THREADS = 6 * 128;                            // 768 thr (5x88 + 1x40 = 61,440)
};
static_assert(Lay5s2q::BYTES <= 232448, "Lay5s2q #354 smem");

struct Lay5s2qB8 {
  static constexpr int NB = 6;                                       // 6x4 KiB = 24 KiB (DB for BS & C468!)
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int BIAS_RING = NB * 4096;                        // 24,576 B
  static constexpr int KV_SLOT = 5 * PLANE128;
  static constexpr int KV_TX = 5 * KV_B;
  static constexpr int KV_OFF = BIAS_RING;
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;
  static constexpr int QONLY = 2 * KV_SLOT;
  static constexpr int BARS = Q_OFF + QONLY;
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 230,568 B <= 232,448 B
  static constexpr int THREADS = 6 * 128;
};
static_assert(Lay5s2qB8::BYTES <= 232448, "Lay5s2qB8 smem");
template <bool E8, int LAST_W, bool PV_HACC = true, int AP_MODE = 2, bool B8 = false, bool QG8 = false>
__global__ void __launch_bounds__(Lay5s2q::THREADS, 1) tok90_5s2qK(const __grid_constant__ std::conditional_t<QG8, ParamsQg8, Params> p);

// ---- Gemini + ChatGPT #348 ALL-SS 5s3q_pv8tK (8a L=1400, QT==22, 128 CTAs = 1 FULL WAVE, -43.3% staged bytes!) ----
// Layout: 4 rolling SW128 bias slots (32 KiB) + 2 x 48 KiB KV+VT slots (96 KiB, 1024-aligned!) + 15 SS Q tiles (90 KiB) = 218 KiB <= 227 KiB!
// Zero Q registers -> 58 live regs <= 88 regs -> ZERO C7512, ZERO hot spills! GTMA in dead KV/bias slots!
template <bool QK8 = false>
struct Lay5s3qVT {
  static constexpr int NB = 4;
  static constexpr int NKV = QK8 ? 3 : 2;
  static constexpr int Q_B = QK8 ? 4096 : KV_B;
  static constexpr int BIAS_RING = NB * BIAS_B;                   // 32,768 B (offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * Q_B + 5 * VT_SLAB + 512;     // 49,152 B (f16) or 38,912 B (QK8), both 1024-aligned!
  static_assert((KV_SLOT & 1023) == 0, "Lay5s3qVT KV_SLOT 1024-aligned");
  static constexpr int KV_TX = 5 * Q_B + 5 * VT_RAW;              // 46,080 B (f16) or 35,840 B (QK8)
  static constexpr int KV_OFF = BIAS_RING;                        // 32,768 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;            // 131,072 B (f16) or 149,504 B (QK8)
  static constexpr int QONLY = 5 * 3 * Q_B;                       // 92,160 B (f16) or 61,440 B (QK8)
  static constexpr int BARS = Q_OFF + QONLY;                      // 223,232 B (f16) or 210,944 B (QK8)
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 4) * 8 + 1024; // <= 232,448 B
  static constexpr int THREADS = 6 * 128;                         // 768 thr (5x88 + 1x40 = 61,440)
};
static_assert(Lay5s3qVT<false>::BYTES <= 232448, "Lay5s3qVT<false> smem");
static_assert(Lay5s3qVT<true>::BYTES <= 232448, "Lay5s3qVT<true> smem");
template <bool E8, int LAST_W, bool W4 = false, bool QK8 = false, bool PV8_E5 = false, bool TOK_SP = false>
__global__ void __launch_bounds__(Lay5s3qVT<QK8>::THREADS, 1) tok90_5s3q_pv8tK(const __grid_constant__ VtParams p);

// ---- ChatGPT #354 226 KiB 3-KV-Slot SW128 + Compact SW32 Q + Single m64n56k16 ONES=true tok90_5s3qK (L=1400 16a, 100% bit-exact with C131!) ----
struct Lay5s3q {
  static constexpr int NB = 2;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;                              // 64 rows x 128 B SW128
  static constexpr int QCHUNK = 5 * 2048;                            // 10,240 B (5 planes x 16 cols SW32)
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 16,384 B (16 KiB, offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * PLANE128;                       // 40,960 B (40 KiB, 1024-aligned!)
  static constexpr int KV_TX = 5 * KV_B;                             // 30,720 B (30 KiB box bytes!)
  static constexpr int KV_OFF = BIAS_RING;                           // 16,384 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 139,264 B (136 KiB)
  static constexpr int QONLY = 9 * QCHUNK;                           // 92,160 B (90 KiB = 3 Qs x 3 SW32 chunks)
  static constexpr int BARS = Q_OFF + QONLY;                         // 231,424 B (226 KiB)
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 4) * 8 + 896; // 232,432 B <= 232,448 B!
  static constexpr int THREADS = 6 * 128;                            // 768 thr (5x88 + 1x40 = 61,440)
};
static_assert(Lay5s3q::BYTES <= 232448, "Lay5s3q #354 smem");

struct Lay5s3qB8 {
  static constexpr int NB = 4;                                       // 4x4 KiB = 16 KiB (DB B8!)
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int QCHUNK = 5 * 2048;
  static constexpr int BIAS_RING = NB * 4096;                        // 16,384 B
  static constexpr int KV_SLOT = 5 * PLANE128;
  static constexpr int KV_TX = 5 * KV_B;
  static constexpr int KV_OFF = BIAS_RING;
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;
  static constexpr int QONLY = 9 * QCHUNK;
  static constexpr int BARS = Q_OFF + QONLY;                         // 231,424 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 4) * 8 + 128; // 231,696 B <= 232,448 B (__align__(1024))
  static constexpr int THREADS = 6 * 128;
};
static_assert(Lay5s3qB8::BYTES <= 232448, "Lay5s3qB8 smem");
template <bool E8, int LAST_W, bool PV_HACC = true, int AP_MODE = 2, bool B8 = false, bool QG8 = false>
__global__ void __launch_bounds__(Lay5s3q::THREADS, 1) tok90_5s3qK(const __grid_constant__ Params p);

// ---- Gemini + ChatGPT #469v2 6wg2qK (L=1200 QT=19 16a2: 132 CTAs 1-wave, 6 consumer WGs x <=2 Q-blocks/WG, NKV=3 SW128 + 2-warp prod + DB B1!) ----
struct Params6Wg2q : Params {
  CUtensorMap mq1; // qkvg f16 box {48, 64, 1}, SW128 (for 4 spill CTAs' K/V)
};
struct Lay6Wg2q {
  static constexpr int NB = 4;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 32,768 B (offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * PLANE128;                       // 40,960 B (1024-aligned!)
  static constexpr int KV_TX = 5 * KV_B;                             // 30,720 B
  static constexpr int KV_OFF = BIAS_RING;                           // 32,768 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 155,648 B
  static constexpr int QONLY = 12 * KV_B;                            // 73,728 B (12 Q-tiles x 3 SW32 chunks)
  static constexpr int BARS = Q_OFF + QONLY;                         // 229,376 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 230,536 B <= 232,448 B!
  static constexpr int THREADS = 7 * 128;                            // 896 thr (6x80 + 1x24 = 504 regs!)
};
static_assert(Lay6Wg2q::BYTES <= 232448, "Lay6Wg2q #469v2 smem");

struct Lay6Wg2qB8 {
  static constexpr int NB = 6;                                       // 6x4 KiB = 24 KiB (full DB B8!)
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int BIAS_RING = NB * 4096;                        // 24,576 B (1024-aligned!)
  static constexpr int KV_SLOT = 5 * PLANE128;
  static constexpr int KV_TX = 5 * KV_B;
  static constexpr int KV_OFF = BIAS_RING;                           // 24,576 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 147,456 B
  static constexpr int QONLY = 12 * KV_B;                            // 73,728 B
  static constexpr int BARS = Q_OFF + QONLY;                         // 221,184 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 222,376 B <= 232,448 B!
  static constexpr int THREADS = 7 * 128;
};
static_assert(Lay6Wg2qB8::BYTES <= 232448, "Lay6Wg2qB8 smem");
template <int LAST_W, bool B8 = false, bool QG8 = false>
__global__ void __launch_bounds__(Lay6Wg2q::THREADS, 1) tok90_6wg2qK(const __grid_constant__ Params6Wg2q p);

// ---- Gemini + ChatGPT #469v2 6wg2q_pv8tK (L=1200 QT=19 8a2 QK8: 132 CTAs 1-wave, 6 consumer WGs x <=2 Q-blocks/WG, NB=6 DB bias!) ----
struct Lay6Wg2qVT {
  static constexpr int NB = 6;
  static constexpr int NKV = 3;
  static constexpr int Q_B = 4096;
  static constexpr int BIAS_RING = NB * BIAS_B;                      // 49,152 B (offset 0, 1024-aligned!)
  static constexpr int KV_SLOT = 5 * Q_B + 5 * VT_SLAB + 512;        // 38,912 B (1024-aligned!)
  static_assert((KV_SLOT & 1023) == 0, "Lay6Wg2qVT KV_SLOT 1024-aligned");
  static constexpr int KV_OFF = BIAS_RING;                           // 49,152 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;               // 165,888 B
  static constexpr int QONLY = 12 * Q_B;                             // 49,152 B
  static constexpr int BARS = Q_OFF + QONLY;                         // 215,040 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 3) * 8 + 1024; // 216,232 B <= 232,448 B!
  static constexpr int THREADS = 7 * 128;                            // 896 thr (6x80 + 1x24 = 504 regs!)
};
static_assert(Lay6Wg2qVT::BYTES <= 232448, "Lay6Wg2qVT #469v2 smem");
template <int LAST_W, bool PV8_E5 = false, bool TOK_SP = false>
__global__ void __launch_bounds__(Lay6Wg2qVT::THREADS, 1) tok90_6wg2q_pv8tK(const __grid_constant__ VtParams p);
}  // namespace tk90
