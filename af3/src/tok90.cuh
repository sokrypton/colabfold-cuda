// tok90.cuh - the diffusion transformer's token attention (48-wide heads, a sample a batch row) on Hopper (sm_90a): flash90.cuh's
// arithmetic - f16 scores seeded from the pair bias, the speculative softmax in f16 pairs, P's row sums by the tensor cores, O in
// f32 under the gate - for a grid whose rows are few (the samples) where flash90's are many.
//
// A block: one sample, one head, R query tiles of 64 SHARING the K and V tiles (flash90's rows share the bias tile; here every
// warpgroup has a bias tile of its own). A 48-wide head splits as 32 + 16 channels (64B + 32B swizzles): 4 TMA loads per key tile
// instead of 6, Q K^T in three k-steps (two on desc64, one on desc32), P V in four m64n32k16 + four m64n16k16 (half the wgmmas),
// and the row sum l in f32 ALU registers overlapped with P V (no mmaL or ONES buffer), freeing SMEM for NST = 4 stages.
#pragma once
#include "kshard.h"
#include "tok90_vt8.h"
#include <atomic>
#if !defined(LF_TOK90_TU)
#include "flash90.cuh"
#endif

// The last key tile of 64 is taken 32 or 64 keys wide (0: 16, 32, 48 or 64, twice the kernels to compile). The keys past the last
// token are masked and the producers load whole tiles either way, so the sums are the same.
// The split 2x2 pipeline only. 1 shares the two last widths, 2 also shares
// the output type through tok90_hot_tu.cu. LF_TOK_TAIL2=0 keeps all widths.
#ifndef LF_TOK_2X2_SHARED
#define LF_TOK_2X2_SHARED 2
#endif
// The ten-tile, seven-warpgroup form can use the same output flag as 2x2.
#ifndef LF_TOK_7WG_SHARED
#define LF_TOK_7WG_SHARED 1
#endif
#ifndef LF_TOK_TAIL2
#define LF_TOK_TAIL2 1
#endif
namespace tk90 {
// the first group of eight keys that may hold one past the last token
template <int KEYS> constexpr int TOK_MASK0 = LF_TOK_TAIL2 ? (KEYS > 32 ? KEYS / 8 - 4 : 0) : KEYS / 8 - 2;
template <class F> inline void tokTail(int last, F&& f) {
#if LF_TOK_TAIL2
  if (last <= 32) f(std::integral_constant<int, 32>{});
  else            f(std::integral_constant<int, 64>{});
#else
  if (last <= 16)      f(std::integral_constant<int, 16>{});
  else if (last <= 32) f(std::integral_constant<int, 32>{});
  else if (last <= 48) f(std::integral_constant<int, 48>{});
  else                 f(std::integral_constant<int, 64>{});
#endif
}
// Byte bias with short sums requires the V512 softmax. run2x2 uses wide sums if it is unavailable.
inline void tokBiasE8Exact(int n) {
  fprintf(stderr, "tok90: an 8-bit bias met short P V sums without the 8-bit softmax at n=%d\n", n); lfExit(1);
}
#ifndef LF_TOK_R400
#define LF_TOK_R400 1                    // (with --approx at 385 to 400 tokens: tok90r400.cuh, one block an SM)
#endif
#ifndef LF_TOK_5WG_ODD
#define LF_TOK_5WG_ODD 0
#endif
#ifndef LF_TOK_LONG_HACC
#define LF_TOK_LONG_HACC 1
#endif
#include "chai_qkv_nogate.h"
#if LF_CHAI_QKV_NOGATE
inline bool qkvNoGateTakes(int n, int heads, size_t rows, int sms, bool approx, bool allowHacc) {
  if (sms < 128 || rows != 5 || heads != 16 || n < 577) return false;
  const int maxN = (LF_TOK_LONG_HACC && approx) ? 4096 : 1400;
  if (!allowHacc || n > maxN) return false;
  const int QT = (n + 63) / 64, last = (n - 1) % 64 + 1;
  if (QT == 10) return true; // tok90_7wg600K (L=577..640)
  if (QT == 13 || QT == 14 || QT == 15 || QT == 16) return true; // tok90_5s2qK (L=769..1024)
  if (QT >= 19 && QT <= 22) {
    return (last >= 48) || (QT == 20 || QT == 21 || (QT == 22 && !approx)); // tok90_5s3qK (L=1153..1408)
  }
  if (QT > 22 && QT <= 64) {
    const int items5s3 = heads * ((QT + 2) / 3), waves5s3 = (items5s3 + sms - 1) / sms;
    return (items5s3 * 100 >= waves5s3 * sms * 88); // tok90_5s3qK long
  }
  return false;
}
#endif
#if defined(LF_AF3_MAIN_TU)
inline LF_TLS bool TOK90_BIASPRE = false;
inline LF_TLS float TOK90_E8 = 0.f;
inline LF_TLS bool TOK90_RAN = false;
inline LF_TLS bool TOK90_V512 = false;
inline LF_TLS const uint8_t* TOK90_VT8 = nullptr;
inline LF_TLS float TOK90_VT8_SCALE = 0.f;
inline LF_TLS bool TOK90_VT8_RAN = false;
inline LF_TLS const uint8_t* TOK90_QK8 = nullptr;
inline LF_TLS bool TOK90_BIAS_E8 = false;
void tu_run(bool qkv, const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows,
            float scale, const float* qBias, float e8, bool biasPre, bool allowHacc, unsigned* pvOvf,
            bool* ranOut, cudaStream_t stream, bool usePdl, bool approx, bool v512,
            const uint8_t* vt8, float vt8Scale, bool* vt8RanOut, const uint8_t* qk8 = nullptr, bool biasE8 = false
#if (defined(LF_DDE_R2_EDGE) && LF_DDE_R2_EDGE) || (defined(LF_DDE_R3_EDGE) && LF_DDE_R3_EDGE)
            , bool ddeEdge = false
#endif
            );
#ifndef LF_TOK_LONG_HACC
#define LF_TOK_LONG_HACC 1
#endif
#ifndef LF_TOK_RF3_HACC_MAX
#define LF_TOK_RF3_HACC_MAX 3072
#endif
static_assert(LF_TOK_RF3_HACC_MAX >= 1400 && LF_TOK_RF3_HACC_MAX <= 4096,
              "LF_TOK_RF3_HACC_MAX must be in [1400,4096]");
// Set once per model. A wide sum needs ordinary V, so apply the same
// length limit to the weight pack and the launch, including captured jobs.
inline LF_TLS int TOK90_LONG_MAX = 4096;
#if (defined(LF_DDE_R2_EDGE) && LF_DDE_R2_EDGE) || (defined(LF_DDE_R3_EDGE) && LF_DDE_R3_EDGE)
inline LF_TLS bool TOK90_DDE_EDGE = false;
#endif
inline int tokHaccMaxN() {
  return (LF_TOK_LONG_HACC && lfmath::allowApprox()) ? TOK90_LONG_MAX : 1400;
}
// 385-400 tokens with --approx on a card of 132 SMs or more: tok90r400.cuh's (without --approx run2x2, whose window is 385-448,
// is 2-3% quicker than the three-tile one-wave form)
inline bool tokR400Takes(int n, int rows, int heads) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return LF_TOK_R400 && sms >= 132 && rows == 5 && heads == 16 && n >= 385 && n <= 400 && lfmath::allowApprox();
}
inline bool vt8Takes(int n, int rows, int heads) {
  if (tokR400Takes(n, rows, heads)) return false;
  static const int minN = 193;
  const int maxN = tokHaccMaxN();
  const int QT = (n + 63) / 64, rem6 = QT % 6;
  if (n < 385 && !(n >= 193 && n <= 208 && minN <= 193)) return false;
  return rows == 5 && heads == 16 && n >= minN && n <= maxN && (QT > 22 || rem6 == 0 || rem6 == 1 || rem6 == 4);
}
inline bool tok6wgQt7(int sms) {
  static const bool on = true;
  static const int tok6wg = (sms >= 132 ? 2 : (sms >= 114 ? 3 : 0));
  return on && tok6wg > 0 && sms >= 114;
}
inline bool tokR4HaccOn(int sms) {
  static const bool r4 = true;
  static const bool ha = true;
  return r4 && ha && sms >= 114;
}
inline bool wantV512(int n, int heads, int D, size_t rows) {
#ifdef LF_EF2_BUILD
  (void)n; (void)heads; (void)D; (void)rows; return false;
#else
  static const bool on = true;
  static const bool tok2x2 = true;
  static const bool tokPvHacc = true;
  static const int tok2x2Pipe = 1;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int maxN = tokHaccMaxN();
  const bool nOk = (n >= 577 && n <= maxN) ||
                   (n >= 385 && n <= 448 && tok6wgQt7(sms)) ||
                   (n >= 193 && n <= 208 && tokR4HaccOn(sms));
  return on && tok2x2 && tokPvHacc && tok2x2Pipe >= 1 && hopperKernels() && sms >= 114 &&
         lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
         rows == 5 && heads == 16 && D == 48 && nOk;
#endif
}
template <bool QKV = false>
inline void run(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
#if defined(LF_BUILD_NO_H90_ATTN)
  fprintf(stderr, "tok90: Hopper attention requested without an sm_90a image (n=%d, rows=%zu)\n", n, rows);
  lfExit(1);
#else
#ifdef LF_EF2_BUILD
  const bool allowHacc = false;
#else
  const int maxN = tokHaccMaxN();
  const bool allowHacc = !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && n <= maxN;
#endif
  unsigned* ovf = nullptr;
  const bool approx = lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  if ((allowHacc && n >= 193) || approx) { ovf = fl90::pvOvfDev(); fl90::PV_HACC_USED = true; }
  tu_run(QKV, qkvg, bias, stride, out, n, heads, rows, scale, qBias, TOK90_E8, TOK90_BIASPRE, allowHacc, ovf, &TOK90_RAN, STREAM, pdlUse(), approx, TOK90_V512, TOK90_VT8, TOK90_VT8_SCALE, &TOK90_VT8_RAN, TOK90_QK8, TOK90_BIAS_E8
#if (defined(LF_DDE_R2_EDGE) && LF_DDE_R2_EDGE) || (defined(LF_DDE_R3_EDGE) && LF_DDE_R3_EDGE)
         , TOK90_DDE_EDGE
#endif
        );
#endif
}
inline bool use(int n, size_t rows) {
  static const bool on = hopperKernels();
  return on && n >= 64 && rows * n < ((size_t)1 << 24);
}
#else
#if !defined(LF_TOK90_TU)
// (the training programs' single-unit builds name these two in diffusion.cuh; the forms they choose live in cf-af3's token unit)
inline bool wantV512(int, int, int, size_t) { return false; }
inline bool vt8Takes(int, int, int) { return false; }
#endif
using namespace fl90;
constexpr int D = 48, PL = BK * 16 * 2, PL32 = BK * 32 * 2, KV_B = 3 * PL;  // 32-ch plane 4 KB + 16-ch plane 2 KB = 6 KB
constexpr int KV_B128 = BK * 64 * 2, KV_T128 = 16 * 64 * 2;                 // {48,64}/{48,16} SW128 SMEM footprint (8 KB / 2 KB; 6 KB / 1.5 KB TMA payload)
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
  CUtensorMap mq48;          // qkvg f16 [rows][n][4W]: box {48, 64, 1}, 128B swizzle (8 KiB SMEM, 6 KiB payload, cols 48..63 preserved)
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
  bool pack = false;         // pack odd-QT tail into 4x1 (+2H for QT%4==1) items
  int packFirst = 0;         // (nReg % gridDim.x: O(1) per-CTA NST=3 selector)
  // Flat fields for 6WG/7WG + split-TU pvOvf pointer (avoids GCC PR103681 ABI-17 derived-struct tail-padding mismatch).
  const half* qkvg = nullptr;
  int perH = 0, c6 = 0, rem = 0;
  bool approx = false;       // --approx: functional/algorithmic approximations (off by default)
#if LF_CHAI_QKV_NOGATE
  bool noGate = false;       // Chai-1 qkvOnly (3*Wd stride, literal zero gate -> exact sigmoid(0)=0.5)
#endif
#if (LF_TOK_2X2_SHARED == 2 || LF_TOK_7WG_SHARED) && LF_TOK_TAIL2
  bool outByte = false;   // host decision in the padding before pvOvf
#endif
  unsigned* pvOvf = nullptr;
};
static_assert(offsetof(Params, pvOvf) == 728, "tk90::Params overflow pointer");
static_assert(offsetof(Params, qkvg) == 704 && sizeof(Params) == 768, "tk90::Params flat ABI");
struct R2TailParams : Params {
  CUtensorMap mq32T;         // qkvg f16 box {32, 16, 1}, 64B swizzle (1,024 B)
  CUtensorMap mqT;           // qkvg f16 box {16, 16, 1}, 32B swizzle (512 B)
  CUtensorMap mq48T;         // qkvg f16 box {48, 16, 1}, 128B swizzle (2,048 B SMEM, 1,536 B payload)
  CUtensorMap mbT;           // bias f16 box {16, 64, 1}, 32B swizzle (2,048 B)
};
using SixWgParams = Params;
inline LF_TLS bool TOK90_BIASPRE = false;   // (set around a call by a caller whose bias is not rewritten in the step)
// (set around a call by the caller that wants e4m3 out; RAN says the kernel took it)
inline LF_TLS float TOK90_E8 = 0.f;
inline LF_TLS bool TOK90_RAN = false;
inline LF_TLS bool TOK90_BIAS_E8 = false;

static __device__ __forceinline__ void e4m3x4ToF16x2Pair(uint32_t u, uint32_t& loOut, uint32_t& hiOut) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm("{\n"
      "  .reg .b16 lo, hi;\n"
      "  mov.b32 {lo, hi}, %2;\n"
      "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
      "  cvt.rn.f16x2.e4m3x2 %1, hi;\n"
      "}\n"
      : "=r"(loOut), "=r"(hiOut) : "r"(u));
#else
  (void)u; loOut = 0u; hiOut = 0u;
#endif
}

#ifndef LF_TOK_BIAS_HOIST
#define LF_TOK_BIAS_HOIST 1
#endif
template <int KEYS, bool BIAS_E8>
static __device__ __forceinline__ void loadBiasKeys(uint32_t bS, int brow, int bkb, uint32_t* S) {
#if LF_FL90
  if constexpr (BIAS_E8) {
    const int sw = (brow >> 1) & 3;
    {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 64 + (((0 + bkb) ^ sw) << 4));
      e4m3x4ToF16x2Pair(r4[0], S[0], S[2]);
      e4m3x4ToF16x2Pair(r4[1], S[1], S[3]);
      if constexpr (KEYS >= 32) {
        e4m3x4ToF16x2Pair(r4[2], S[4], S[6]);
        e4m3x4ToF16x2Pair(r4[3], S[5], S[7]);
      }
    }
    if constexpr (KEYS >= 48) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 64 + (((2 + bkb) ^ sw) << 4));
      e4m3x4ToF16x2Pair(r4[0], S[8],  S[10]);
      e4m3x4ToF16x2Pair(r4[1], S[9],  S[11]);
      if constexpr (KEYS >= 64) {
        e4m3x4ToF16x2Pair(r4[2], S[12], S[14]);
        e4m3x4ToF16x2Pair(r4[3], S[13], S[15]);
      }
    }
  } else {
#pragma unroll
    for (int nb = 0; nb < KEYS / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
  }
#else
  (void)bS; (void)brow; (void)bkb; (void)S;
#endif
}
template <int KEYS>
static __device__ __forceinline__ void loadBiasKeysB8T(uint32_t a0, uint32_t a1, uint32_t* S) {
#if LF_FL90
  {
    uint32_t r4[4];
    ldsm4x(r4, a0);
    e4m3x4ToF16x2Pair(r4[0], S[0], S[2]);
    e4m3x4ToF16x2Pair(r4[1], S[1], S[3]);
    if constexpr (KEYS >= 32) {
      e4m3x4ToF16x2Pair(r4[2], S[4], S[6]);
      e4m3x4ToF16x2Pair(r4[3], S[5], S[7]);
    }
  }
  if constexpr (KEYS >= 48) {
    uint32_t r4[4];
    ldsm4x(r4, a1);
    e4m3x4ToF16x2Pair(r4[0], S[8],  S[10]);
    e4m3x4ToF16x2Pair(r4[1], S[9],  S[11]);
    if constexpr (KEYS >= 64) {
      e4m3x4ToF16x2Pair(r4[2], S[12], S[14]);
      e4m3x4ToF16x2Pair(r4[3], S[13], S[15]);
    }
  }
#else
  (void)a0; (void)a1; (void)S;
#endif
}
template <int KEYS>
static __device__ __forceinline__ void loadBiasKeysF16T(uint32_t bS, uint32_t bF0, uint32_t* S) {
#if LF_FL90
#pragma unroll
  for (int nb = 0; nb < KEYS / 8; nb += 2) {
    uint32_t r4[4];
    ldsm4x(r4, bS + (bF0 ^ (uint32_t)(nb << 4)));
    S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
  }
#else
  (void)bS; (void)bF0; (void)S;
#endif
}
inline LF_TLS bool TOK90_ALLOW_HACC = true;
inline LF_TLS bool TOK90_APPROX = false;
inline LF_TLS bool TOK90_V512 = false;
inline LF_TLS unsigned* TOK90_PVOVF = nullptr;
inline LF_TLS const uint8_t* TOK90_VT8 = nullptr;
inline LF_TLS float TOK90_VT8_SCALE = 0.f;
inline LF_TLS bool TOK90_VT8_RAN = false;
inline LF_TLS const uint8_t* TOK90_QK8 = nullptr;
inline bool tokApproxOn() {
#if defined(LF_TOK90_TU)
  return TOK90_APPROX;
#else
  return lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
}

inline bool tokApprox04f4() {
  static const bool on = true;
  return on && tokApproxOn();
}
inline unsigned* tokShortOvfPtr(bool useApprox) {
  if (!useApprox) return nullptr;
#if defined(LF_TOK90_TU)
  return TOK90_PVOVF;
#else
  fl90::PV_HACC_USED = true;
  return fl90::pvOvfDev();
#endif
}

// A specialization owns both the launch and the first shared-memory opt-in for its kernel.
// The stream and PDL flag are local to the dispatch unit. Pass both through to the owner.
#if defined(LF_TOK90_TU)
#include "tok90_hot.h"
#define TOK90_STREAM_PDL gStream, gPdl
#else
#define TOK90_STREAM_PDL cudaStream_t{}, false
#endif
template <class K, class P>
void tokLaunchForm(dim3 grid, dim3 block, size_t bytes, const P& p, cudaStream_t s, bool pdl) {
  static LF_TLS bool ready = false;
  if (!ready) {
    CK(cudaFuncSetAttribute(K::k(), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
    ready = true;
  }
#if defined(LF_TOK90_TU)
  lf_tu::launchPdl(K::k(), grid, block, bytes, s, pdl, p);
#else
  (void)s; (void)pdl;
  pdlLaunch(K::k(), grid, block, bytes, p);
#endif
}
#if defined(LF_TOK90_TU) && !defined(LF_TOK90_HOT_UNIT)
#define TOK90_HOT_DECLARE(LIST) LIST(TOK90_HOT_EXTERN)
#else
#define TOK90_HOT_DECLARE(LIST)
#endif

#if LF_FL90
FL90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
FL90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
FL90_DEVI uint32_t tokExpCarry2(uint32_t h2) { return (h2 & 0x7c007c00u) + 0x04000400u; }
template <bool APPROX>
FL90_DEVI __half2 tokMax2(__half2 a, __half2 b) {
  if constexpr (APPROX) return __hmax2_nan(a, b);
  else return __hmax2(a, b);
}
// ASTRA #207 2-op token exp2 for FP32 PV + matching FP32 row sum (d <= 8, unshifted running max):
// gain 29 cancels in o/l; max 7424, 4-term half2 partial <= 29696 < 65504; proven <1.762% TV over all 50,178 half d<=8.
FL90_DEVI uint32_t ex2h2Tok04f4(uint32_t d) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(d), "r"(0x00400040u), "r"(0x04f404f4u));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(r) : "r"(r));
  return r;
}
template <bool APPROX>
FL90_DEVI uint32_t tokShortExp(uint32_t d) {
  if constexpr (APPROX) return ex2h2Tok04f4(d);
  else                  return ex2h2(d);
}
template <bool APPROX>
FL90_DEVI void tokCheckApproxOvf(__half2 peaks, float l0, float l1, int i0, int i1, int n, unsigned* pvOvf) {
  if constexpr (APPROX) {
    const uint32_t pc = tokExpCarry2(asU32(peaks));
    const bool bad0 = (i0 < n) && ((pc & 0x00008000u) || !isfinite(l0) || !(l0 > 0.f));
    const bool bad1 = (i1 < n) && ((pc & 0x80000000u) || !isfinite(l1) || !(l1 > 0.f));
    if ((bad0 || bad1) && pvOvf) atomicExch(pvOvf, 1u);
  }
}
template <bool CHECK>
FL90_DEVI void tokCheckOutH2(uint32_t h0, uint32_t h1, int i0, int i1, int n, uint32_t& outBad) {
  if constexpr (CHECK) {
    if (i0 < n) outBad |= tokExpCarry2(h0);
    if (i1 < n) outBad |= tokExpCarry2(h1);
  }
}
template <bool CHECK>
FL90_DEVI void tokFlushOutH2(uint32_t outBad, unsigned* pvOvf) {
  if constexpr (CHECK) {
    if ((outBad & 0x80008000u) && pvOvf) atomicExch(pvOvf, 1u);
  }
}
template <int KEYS, bool APPROX, class SArr>
FL90_DEVI void tokRowMax(const SArr& S, __half2& x0, __half2& x1) {
  if constexpr (KEYS == 64) {
    const __half2 a0 = tokMax2<APPROX>(asH2(S[0]),  asH2(S[2])),  b0 = tokMax2<APPROX>(asH2(S[4]),  asH2(S[6]));
    const __half2 c0 = tokMax2<APPROX>(asH2(S[8]),  asH2(S[10])), d0 = tokMax2<APPROX>(asH2(S[12]), asH2(S[14]));
    x0 = tokMax2<APPROX>(tokMax2<APPROX>(a0, b0), tokMax2<APPROX>(c0, d0));
    const __half2 a1 = tokMax2<APPROX>(asH2(S[1]),  asH2(S[3])),  b1 = tokMax2<APPROX>(asH2(S[5]),  asH2(S[7]));
    const __half2 c1 = tokMax2<APPROX>(asH2(S[9]),  asH2(S[11])), d1 = tokMax2<APPROX>(asH2(S[13]), asH2(S[15]));
    x1 = tokMax2<APPROX>(tokMax2<APPROX>(a1, b1), tokMax2<APPROX>(c1, d1));
  } else if constexpr (KEYS == 48) {
    const __half2 a0 = tokMax2<APPROX>(asH2(S[0]), asH2(S[2])), b0 = tokMax2<APPROX>(asH2(S[4]), asH2(S[6]));
    const __half2 c0 = tokMax2<APPROX>(asH2(S[8]), asH2(S[10]));
    x0 = tokMax2<APPROX>(tokMax2<APPROX>(a0, b0), c0);
    const __half2 a1 = tokMax2<APPROX>(asH2(S[1]), asH2(S[3])), b1 = tokMax2<APPROX>(asH2(S[5]), asH2(S[7]));
    const __half2 c1 = tokMax2<APPROX>(asH2(S[9]), asH2(S[11]));
    x1 = tokMax2<APPROX>(tokMax2<APPROX>(a1, b1), c1);
  } else if constexpr (KEYS == 32) {
    x0 = tokMax2<APPROX>(tokMax2<APPROX>(asH2(S[0]), asH2(S[2])), tokMax2<APPROX>(asH2(S[4]), asH2(S[6])));
    x1 = tokMax2<APPROX>(tokMax2<APPROX>(asH2(S[1]), asH2(S[3])), tokMax2<APPROX>(asH2(S[5]), asH2(S[7])));
  } else {
    x0 = asH2(S[0]);
    x1 = asH2(S[1]);
#pragma unroll
    for (int nb = 1; nb < KEYS / 8; ++nb) {
      x0 = tokMax2<APPROX>(x0, asH2(S[2 * nb]));
      x1 = tokMax2<APPROX>(x1, asH2(S[2 * nb + 1]));
    }
  }
}
FL90_DEVI void mmaO_H(uint32_t (&d)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaO16_H(uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaOL16_H(uint32_t (&l)[2], uint32_t (&d)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5}, {%6,%7,%8,%9}, %10, 1, 1, 1, 1;\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI uint64_t desc128Tok(uint32_t a) {
  return ((uint64_t)1 << 62) | ((uint64_t)(1024 >> 4) << 32) | ((a >> 4) & 0x3fffu);
}
FL90_DEVI void mmaO56_H(uint32_t (&o0)[8], uint32_t (&o1)[4], uint32_t (&l)[2], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1, 1;\n"
               : "+r"(o0[0]), "+r"(o0[1]), "+r"(o0[2]), "+r"(o0[3]), "+r"(o0[4]), "+r"(o0[5]), "+r"(o0[6]), "+r"(o0[7]),
                 "+r"(o1[0]), "+r"(o1[1]), "+r"(o1[2]), "+r"(o1[3]), "+r"(l[0]), "+r"(l[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaO48_H(uint32_t (&o0)[8], uint32_t (&o1)[4], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 1;\n"
               : "+r"(o0[0]), "+r"(o0[1]), "+r"(o0[2]), "+r"(o0[3]), "+r"(o0[4]), "+r"(o0[5]), "+r"(o0[6]), "+r"(o0[7]),
                 "+r"(o1[0]), "+r"(o1[1]), "+r"(o1[2]), "+r"(o1[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI void mmaO48_F(float (&o0)[16], float (&o1)[8], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 1;\n"
               : "+f"(o0[0]), "+f"(o0[1]), "+f"(o0[2]), "+f"(o0[3]), "+f"(o0[4]), "+f"(o0[5]), "+f"(o0[6]), "+f"(o0[7]),
                 "+f"(o0[8]), "+f"(o0[9]), "+f"(o0[10]), "+f"(o0[11]), "+f"(o0[12]), "+f"(o0[13]), "+f"(o0[14]), "+f"(o0[15]),
                 "+f"(o1[0]), "+f"(o1[1]), "+f"(o1[2]), "+f"(o1[3]), "+f"(o1[4]), "+f"(o1[5]), "+f"(o1[6]), "+f"(o1[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
FL90_DEVI uint32_t tokDesc32Mat0(uint32_t v16Addr, uint32_t oOnesAddr) {
  return ((v16Addr >> 4) & 0x3fffu) + (((oOnesAddr - v16Addr) >> 4) << 16);
}
FL90_DEVI uint64_t tokDesc32MatStep(uint32_t baseMat0, uint32_t sD, int kk) {
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  const uint32_t d = sD + (uint32_t)(kk * 32);
  return D32_HI | (uint64_t)(baseMat0 + d - (d << 16));
}
FL90_DEVI void fenceH4(uint32_t (&d)[4]) {
  asm volatile("" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]));
}
FL90_DEVI void tokFenceH8(uint32_t (&d)[8]) {
  asm volatile("" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]));
}
// 2-op token exp2 for FP16 PV_HACC (--approx) paired with V/512 and *512 inverse:
// q(-4) = 29.25, q(+0.5) = 680 -> q*(V/512) has 6% more FP16 accum headroom than 3-op ex2h2Tok192a;
// last zero at d = -23.828 (-19.83 below max); exponential-only TV <1.975% (tight <1.815%) for <=1400-way
// rows with d <= +0.5 and >=1 entry d >= -4.5 at fixed d (excludes Wv/V rounding, rescale & accum effects).
FL90_DEVI uint32_t ex2h2Tok05f5(uint32_t d) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(d), "r"(0x00400040u), "r"(0x05f505f5u));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(r) : "r"(r));
  return r;
}
// Folded peak-subtracted 2-op token exp2 for FP16 PV_HACC (--approx):
// folds -m*2^-18 into the even intercept 0x05f4 (1524*2^-24, divisible by 4 -> exact in fp16 for
// integer m in [-104, +151]), eliminating 16 HADD2 (-peaks) per 64-key tile.
FL90_DEVI uint32_t ex2h2TokFold05f4(uint32_t s, uint32_t b) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(s), "r"(0x00400040u), "r"(b));
  asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(r) : "r"(r));
  return r;
}
template <bool APPROX>
FL90_DEVI uint32_t tokExp(uint32_t d) {
  if constexpr (APPROX) return ex2h2Tok05f5(d);
  else                  return ex2h2(d);
}
template <bool PV_HACC, bool APPROX>
FL90_DEVI uint32_t tokExpSub(uint32_t s, __half2 pH, uint32_t bH) {
  if constexpr (APPROX && PV_HACC) return ex2h2TokFold05f4(s, bH);
  else return tokExp<APPROX>(asU32(__hsub2(asH2(s), pH)));
}
template <bool PV_HACC, bool MAT_L = false> struct TokPvAcc {
  float o0[16], o1[8];
  FL90_DEVI void zero() {
#pragma unroll
    for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  }
  FL90_DEVI void fence() { fenceF(o0); fenceF(o1); }
  FL90_DEVI void scale(float c0, float c1) {
#pragma unroll
    for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
    for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
  }
  FL90_DEVI void mma(const uint32_t* z, uint64_t dv64, uint64_t dv32) { mmaO(o0, z, dv64); mmaO16(o1, z, dv32); }
  FL90_DEVI void mma128(const uint32_t* z, uint64_t dv128) { mmaO48_F(o0, o1, z, dv128); }
  template <bool APPROX = false> FL90_DEVI void checkOvf(unsigned*, int, int) const {}
  FL90_DEVI void extractL(float&, float&) const {}
  FL90_DEVI void load4(int et, float& a0, float& a1, float& b0, float& b1) const {
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    a0 = op[0]; a1 = op[1]; b0 = op[2]; b1 = op[3];
  }
};
template <bool MAT_L> struct TokPvAcc<true, MAT_L> {
  uint32_t o0[8], o1[4];
  uint32_t l[2];
  FL90_DEVI void zero() {
#pragma unroll
    for (int i = 0; i < 8; ++i) o0[i] = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) o1[i] = 0u;
    if constexpr (MAT_L) { l[0] = 0u; l[1] = 0u; }
  }
  FL90_DEVI void fence() {
    tokFenceH8(o0); fenceH4(o1);
    if constexpr (MAT_L) asm volatile("" : "+r"(l[0]), "+r"(l[1]));
  }
  FL90_DEVI void scaleH2(uint32_t c0u, uint32_t c1u) {
    const __half2 c0h = asH2(c0u), c1h = asH2(c1u);
#pragma unroll
    for (int et = 0; et < 4; ++et) { o0[2 * et] = asU32(__hmul2(asH2(o0[2 * et]), c0h)); o0[2 * et + 1] = asU32(__hmul2(asH2(o0[2 * et + 1]), c1h)); }
#pragma unroll
    for (int et = 0; et < 2; ++et) { o1[2 * et] = asU32(__hmul2(asH2(o1[2 * et]), c0h)); o1[2 * et + 1] = asU32(__hmul2(asH2(o1[2 * et + 1]), c1h)); }
    if constexpr (MAT_L) {
      l[0] = asU32(__hmul2(asH2(l[0]), c0h));
      l[1] = asU32(__hmul2(asH2(l[1]), c1h));
    }
  }
  FL90_DEVI void scale(float c0, float c1) {
    scaleH2(asU32(__float2half2_rn(c0)), asU32(__float2half2_rn(c1)));
  }
  FL90_DEVI void mma(const uint32_t* z, uint64_t dv64, uint64_t dv32) {
    mmaO_H(o0, z, dv64);
    if constexpr (MAT_L) mmaOL16_H(l, o1, z, dv32);
    else                 mmaO16_H(o1, z, dv32);
  }
  FL90_DEVI void mma128(const uint32_t* z, uint64_t dv128) {
    if constexpr (MAT_L) mmaO56_H(o0, o1, l, z, dv128);
    else                 mmaO48_H(o0, o1, z, dv128);
  }
  template <bool APPROX = false>
  FL90_DEVI void checkOvf(unsigned* pvOvf, int i0, int n) const {
    // 3-chain 4+4+4 HMNMX2.NAN |a|,|b| + VHMNMX.NAN |a|,|b|,acc (7 ops vs 36, bit-identical).
    auto leaf = [](uint32_t a, uint32_t b) __attribute__((always_inline)) { return __hmax2_nan(__habs2(asH2(a)), __habs2(asH2(b))); };
    auto step = [](__half2 acc, uint32_t a, uint32_t b) __attribute__((always_inline)) { return __hmax2_nan(__hmax2_nan(__habs2(asH2(a)), __habs2(asH2(b))), acc); };
    const __half2 m0 = step(leaf(o0[0], o0[1]), o0[2], o0[3]);
    const __half2 m1 = step(leaf(o0[4], o0[5]), o0[6], o0[7]);
    const __half2 m2 = step(leaf(o1[0], o1[1]), o1[2], o1[3]);
    __half2 fin = __hmax2_nan(__hmax2_nan(m0, m1), m2);
    if constexpr (MAT_L) fin = step(fin, l[0], l[1]);
    if ((tokExpCarry2(asU32(fin)) & 0x80008000u) && pvOvf && i0 < n) {
      // Each half2 holds two channels of one row. Only recheck the even
      // entries (row i0) if the flagged pair includes padding (row i0+8).
      if (i0 + 8 >= n) {
        __half2 live = step(leaf(o0[0], o0[2]), o0[4], o0[6]);
        live = step(live, o1[0], o1[2]);
        if constexpr (MAT_L) live = __hmax2_nan(live, __habs2(asH2(l[0])));
        if (!(tokExpCarry2(asU32(live)) & 0x80008000u)) return;
      }
      atomicExch(pvOvf, 1u);
    }
  }
  FL90_DEVI void extractL(float& l0, float& l1) const {
    l0 = __low2float(asH2(l[0]));
    l1 = __low2float(asH2(l[1]));
  }
  FL90_DEVI void load4(int et, float& a0, float& a1, float& b0, float& b1) const {
    const float2 p0 = __half22float2(asH2(et < 4 ? o0[2 * et]     : o1[2 * (et - 4)]));
    const float2 p1 = __half22float2(asH2(et < 4 ? o0[2 * et + 1] : o1[2 * (et - 4) + 1]));
    a0 = p0.x; a1 = p0.y; b0 = p1.x; b1 = p1.y;
  }
};
template <bool PV_HACC, int FIRST_M, bool APPROX = false, bool MAT_L = false>
FL90_DEVI void tokUpdatePeaks(const __half2& x0, const __half2& x1, __half2& peaks, __half2& threshold,
                              uint32_t& bFold, TokPvAcc<PV_HACC, MAT_L>& acc, float& l0, float& l1) {
  const uint32_t over = APPROX
      ? (__hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))
      : (__hgt2_mask(x0, __low2half2(threshold))  | __hgt2_mask(x1, __high2half2(threshold)));
  if (FIRST_M == 1 || __any_sync(~0u, over)) {
    __half2 both = APPROX ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1)) : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    both = APPROX ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)) : __hmax2(both, __shfl_xor_sync(~0u, both, 1));
    both = APPROX ? __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2)) : __hmax2(both, __shfl_xor_sync(~0u, both, 2));
    if constexpr (PV_HACC) {
      // Shift peaks by +4.f -> P_j = exp2(s_j - (m+4)) = 2^-4 * exp2(s_j - m) (6.6x FP16 accum headroom; 2^-4 cancels in o/l!)
      const float2 bf = __half22float2(both);
      const __half2 sh = __halves2half2(__float2half_rn(bf.x + 4.f), __float2half_rn(bf.y + 4.f));
      both = (FIRST_M == 1) ? sh : (APPROX ? __hmax2_nan(sh, peaks) : __hmax2(sh, peaks));
    } else {
      both = APPROX ? __hmax2_nan(both, peaks) : __hmax2(both, peaks);
    }
    const float2 nf = __half22float2(both);
    if constexpr (APPROX && PV_HACC) {
      constexpr float C_INT = 1524.f / 16777216.f;
      constexpr float C_M0  = 1524.f / 64.f;
      const __half2 bn = __halves2half2(__float2half_rn(fmaf(-nf.x, 1.f / 262144.f, C_INT)),
                                        __float2half_rn(fmaf(-nf.y, 1.f / 262144.f, C_INT)));
      const float2 bnf = __half22float2(bn);
      if constexpr (FIRST_M != 1) {
        const float2 bof = __half22float2(asH2(bFold));
        const float c0 = exp2f((bnf.x - bof.x) * 262144.f), c1 = exp2f((bnf.y - bof.y) * 262144.f);
        acc.scale(c0, c1);
        if constexpr (!MAT_L) { l0 *= c0; l1 *= c1; }
      }
      bFold = asU32(bn);
      const float me0 = fmaf(-bnf.x, 262144.f, C_M0), me1 = fmaf(-bnf.y, 262144.f, C_M0);
      threshold = __halves2half2(__float2half_rd(me0 + 0.5f), __float2half_rd(me1 + 0.5f));
      peaks = both;
    } else {
      if constexpr (FIRST_M != 1) {
        const float2 of = __half22float2(peaks);
        const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
        acc.scale(c0, c1);
        if constexpr (!MAT_L) { l0 *= c0; l1 *= c1; }
      }
      constexpr float thDelta = PV_HACC ? 0.5f : 8.f;
      threshold = __halves2half2(__float2half_rd(nf.x + thDelta), __float2half_rd(nf.y + thDelta));
      peaks = both;
    }
  }
}
#endif
// tiles of the token attention's k, v, gate and bias promoted into L2 128 bytes at a time up to 832 tokens (3: 256)
#ifndef LF_TOK_L2P
#define LF_TOK_L2P 2
#endif
inline CUtensorMapL2promotion tokL2pEnum(int v) {
  return (v <= 0) ? CU_TENSOR_MAP_L2_PROMOTION_NONE
       : (v == 1) ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B
       : (v == 2) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                  : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}
inline CUtensorMap tokMap3(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                           std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                           CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  CUtensorMap m;
  const cuuint32_t es[3] = { 1, 1, 1 };
  CUresult r = tc5a::encoder()(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "tok90 tokMap3 failed (%d)\n", (int)r); lfExit(1); }
  return m;
}
#ifndef LF_TOK_L2P_1024
#define LF_TOK_L2P_1024 1
#endif
inline bool tokFp8KvL2On(int n) {
  if (!LF_TOK_L2P_1024 || TOK90_E8 <= 0.f || !tokApproxOn() || !TOK90_QK8 || !TOK90_VT8 || n <= 896 || n > 1024) return false;
  static const int sms = [] { int dev = 0, s = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return sms >= 128;
}
inline CUtensorMapL2promotion tokKvL2p(int n) {
  static const int v = -1; // -1: LF_TOK_L2P for n<=832 or 897..1024 on FP8 K/V >=128-SM --approx (PR #253 / C270)
  return tokL2pEnum(v >= 0 ? v : ((n <= 832 || tokFp8KvL2On(n)) ? LF_TOK_L2P : 0));
}
inline CUtensorMapL2promotion tokBL2p(int n) {
  static const int v = -1; // -1: LF_TOK_L2P for n<=832 or 897..1024 on FP8 K/V >=128-SM --approx (PR #253 / C270)
  return tokL2pEnum(v >= 0 ? v : ((n <= 832 || tokFp8KvL2On(n)) ? LF_TOK_L2P : 0));
}

// (E8: the output e4m3 at p.e8 - a template parameter: tested at run time it cost every launch)
template <int R, int NST, int MB, bool E8 = false, bool QKV = false, bool PIPE = false, bool SHORT_K = false, bool BIAS_E8 = false>
__global__ void __launch_bounds__(R * 128 + 32, MB) tok90K(const __grid_constant__ Params p)
#if LF_OWN2(5, 1)
{
#if LF_FL90
  constexpr bool SINGLE = MB >= 3;
  using L = Lay<R, NST, QKV, SINGLE>;
  constexpr uint32_t BIAS_TX = BIAS_E8 ? 4096u : (uint32_t)BIAS_B;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);   // (opus: pointer arithmetic keeps it SHARED - through uintptr_t every plain access was a generic LD/ST)
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;
  uint64_t* fullV = qEmpty + 2;
  uint64_t* emptyV = fullV + NST;
  const bool spl = p.splitRel;
  constexpr uint32_t KBB = R * BIAS_TX + KV_B;     // (a stage's bias and K bytes; V is KV_B)
  constexpr uint32_t STG_TX = R * BIAS_TX + 2 * KV_B;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + R - 1) / R;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * R); }
    for (int s = 0; s < 2; ++s) { barInit(qFull + s, 1); barInit(qEmpty + s, 4 * R); }
    for (int s = 0; s < NST; ++s) { barInit(fullV + s, 1); barInit(emptyV + s, 4 * R); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const bool bPre = SINGLE && p.biasPre && (int)blockIdx.x < p.items;
  if (bPre && wg == R && lane == 0) {     // (the first stages' bias tiles: the whole stage's bytes expected now, K and V after the wait)
    const int qg0 = ((int)blockIdx.x % QGN) * R, rest0 = (int)blockIdx.x / QGN;
    const int h = p.headOuter ? (rest0 / p.rows) : (rest0 % p.heads);
    for (int t = 0; t < NST && t < tiles; ++t) {
      barExpect(full + t, spl ? KBB : STG_TX);
#pragma unroll
      for (int r = 0; r < R; ++r) tma3(su(smem) + t * L::STAGE + r * BIAS_B, &p.mb, full + t, t * BK, (qg0 + r) * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  // a persistent block: work items blockIdx.x, + gridDim.x, ... - (sample, head, query group), the query group fastest
  if (wg == R) {                          // ---- the loads
    if (lane == 0) {
      uint32_t u = 0, k = 0;
      auto issueQG = [&](int item, uint32_t kk) {
        const int qg0 = (item % QGN) * R, rest = item / QGN;
        const int h = p.headOuter ? (rest / p.rows) : (rest % p.heads);
        const int row = p.headOuter ? (rest % p.rows) : (rest / p.heads);
        if (kk >= 2) barWait(qEmpty + (kk & 1), ((kk >> 1) - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS + (kk & 1) * L::QG;
        barExpect(qFull + (kk & 1), L::QG);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          tma3(qg + r * (QKV ? 1 : 2) * KV_B, &p.mg, qFull + (kk & 1), h * D, (qg0 + r) * BQ, row);
          if constexpr (!QKV) tma3(qg + r * 2 * KV_B + KV_B, &p.mg, qFull + (kk & 1), 3 * Wd + h * D, (qg0 + r) * BQ, row);
        }
      };
      if ((int)blockIdx.x < p.items) issueQG(blockIdx.x, 0);
      for (int item = blockIdx.x; item < p.items; item += gridDim.x, ++k) {
        const int qg0 = (item % QGN) * R, rest = item / QGN;
        const int h = p.headOuter ? (rest / p.rows) : (rest % p.heads);
        const int row = p.headOuter ? (rest % p.rows) : (rest / p.heads);
        if (!SINGLE && item + (int)gridDim.x < p.items) issueQG(item + gridDim.x, k + 1);
        for (int t = 0; t < tiles; ++t, ++u) {
          const int s = u % NST;
          if (u >= NST) barWait(empty + s, ((u / NST) - 1) & 1);
          const uint32_t st = su(smem) + s * L::STAGE;
          if (!(bPre && u < (uint32_t)NST)) {
            barExpect(full + s, spl ? KBB : STG_TX);
#pragma unroll
            for (int r = 0; r < R; ++r) tma3(st + r * BIAS_B, &p.mb, full + s, t * BK, (qg0 + r) * BQ, h);
          }
          tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
          tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
          uint64_t* vb = full + s;
          if (spl) {
            if (u >= NST) barWait(emptyV + s, ((u / NST) - 1) & 1);
            barExpect(fullV + s, KV_B);
            vb = fullV + s;
          }
          tma3(st + R * BIAS_B + KV_B,        &p.mq32, vb, 2 * Wd + h * D,      t * BK, row);
          tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   vb, 2 * Wd + h * D + 32, t * BK, row);
        }
        if constexpr (SINGLE) break;
      }
    }
    return;
  }
  // ---- query tile wg's softmax: this thread rows g and g + 8 of the warp's 16 queries, columns 2 tig (+1) of each 8-key block
  if constexpr (PIPE) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  // Loop-invariant ldmatrix offsets and stage-0 K/V WGMMA descriptors (deletes per-step S2R/LOP3/IMAD/shift ops).
  const uint32_t bOff[4] = {
    (uint32_t)(brow * 128 + (((0 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((2 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((4 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((6 + bkb) ^ (brow & 7)) << 4)),
  };
  const uint32_t btBase0 = su(smem) + (uint32_t)(wg * BIAS_B);
  const uint32_t kBase0 = su(smem) + (uint32_t)(R * BIAS_B);
  const uint32_t vBase0 = kBase0 + (uint32_t)KV_B;
  const uint64_t kDesc0 = desc64(kBase0), kDesc1 = kDesc0 + 2ull, kDesc2 = desc32(kBase0 + PL32);
  const uint64_t vDesc0 = desc64(vBase0), vDesc1 = desc32(vBase0 + PL32);
  half* Ys = reinterpret_cast<half*>(smem + L::YS) + (size_t)(wg * 4 + warp) * 16 * D;
  uint32_t u = 0, k = 0;
  for (int item = blockIdx.x; item < p.items; item += gridDim.x, ++k) {
    const int qg0 = (item % QGN) * R, rest = item / QGN;
    const int h = p.headOuter ? (rest / p.rows) : (rest % p.heads);
    const int row = p.headOuter ? (rest % p.rows) : (rest / p.heads);
    const int q0 = (qg0 + wg) * BQ;
    barWait(qFull + (k & 1), (k >> 1) & 1);
    const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + (k & 1) * L::QG + wg * (QKV ? 1 : 2) * KV_B);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
    }
    uint32_t ga[6], gb[6];
    auto loadGate = [&] {
#pragma unroll
      for (int et = 0; et < 6; ++et) {
        const int e = et * 8 + tig * 2;
        ga[et] = QKV ? 0u : *reinterpret_cast<const uint32_t*>(Qs + BQ * D + ql * D + e);
        gb[et] = QKV ? 0u : *reinterpret_cast<const uint32_t*>(Qs + BQ * D + (ql + 8) * D + e);
      }
    };
    if constexpr (!SINGLE) loadGate();
    if (!SINGLE) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); } if (!SINGLE && lane == 0) barArrive(qEmpty + (k & 1));
    float o0[16], o1[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o1[i] = 0.f;
    float l0 = 0.f, l1 = 0.f;
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};

    auto loadAndQK = [&](auto& S, uint32_t st, int t) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      const uint32_t stRel = st - su(smem);
      const uint32_t bS = btBase0 + stRel;
      if constexpr (BIAS_E8) {
        loadBiasKeys<keys, true>(bS, brow, bkb, S);
      } else {
#pragma unroll
        for (int nb = 0; nb < keys / 8; nb += 2) {
          uint32_t r4[4];
          ldsm4x(r4, bS + bOff[nb >> 1]);
          S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
        }
      }
      if (keys < BK || (!SHORT_K && t == tiles - 1)) {                 // keys past n: -inf
#pragma unroll
        for (int nb = 0; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint64_t dStep = (uint64_t)(stRel >> 4);
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], kDesc0 + dStep);
        mmaSTail(S, qa[1], kDesc1 + dStep);
        mmaSTail(S, qa[2], kDesc2 + dStep);
      } else {
        mmaS(S, qa[0], kDesc0 + dStep);
        mmaS(S, qa[1], kDesc1 + dStep);
        mmaS(S, qa[2], kDesc2 + dStep);
      }
      wgCommit();
    };
    auto softmaxAndScale = [&](auto& S, int t) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      fenceR(S);
      __half2 x0, x1;
      tokRowMax<keys, false>(S, x0, x1);
      bool fullStep = true;
      if (t > 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
      if (fullStep) {
        __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
        both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
        const float t0 = __low2float(both), t1 = __high2float(both);
        float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
        if (t == 0) {
          mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
        } else {
          const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
          const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
          mx0 = n0; mx1 = n1;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
          for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
          l0 *= c0; l1 *= c1;
        }
        th0 = __half2half2(__float2half_rd(mx0 + 8.f));
        th1 = __half2half2(__float2half_rd(mx1 + 8.f));
        hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
      }
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        S[2 * nb] = ex2h2(asU32(__hsub2(asH2(S[2 * nb]), hn0)));
        S[2 * nb + 1] = ex2h2(asU32(__hsub2(asH2(S[2 * nb + 1]), hn1)));
      }
    };
    auto issuePVAndSumL = [&](auto& S, uint32_t st) {
      constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
      const uint64_t dStep = (uint64_t)((st - su(smem)) >> 4);
      float p0, p1;
      if constexpr (keys == 16) {
        // The three omitted 16-key groups have zero probability.
        const float2 a = __half22float2(__hadd2(asH2(S[0]), asH2(S[2])));
        const float2 b = __half22float2(__hadd2(asH2(S[1]), asH2(S[3])));
        p0 = a.x + a.y;
        p1 = b.x + b.y;
      } else {
        __half2 a0 = __hadd2(asH2(S[0]), asH2(S[2])), a1 = __hadd2(asH2(S[4]), asH2(S[6]));
        __half2 a2 = __hadd2(asH2(S[8]), asH2(S[10])), a3 = __hadd2(asH2(S[12]), asH2(S[14]));
        __half2 b0 = __hadd2(asH2(S[1]), asH2(S[3])), b1 = __hadd2(asH2(S[5]), asH2(S[7]));
        __half2 b2 = __hadd2(asH2(S[9]), asH2(S[11])), b3 = __hadd2(asH2(S[13]), asH2(S[15]));
        float2 fa0 = __half22float2(__hadd2(a0, a1)), fa1 = __half22float2(__hadd2(a2, a3));
        float2 fb0 = __half22float2(__hadd2(b0, b1)), fb1 = __half22float2(__hadd2(b2, b3));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y);
        p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      fenceR(S); fenceF(o0); fenceF(o1);
      wgFence();
      const uint64_t dv64 = vDesc0 + dStep, dv32 = vDesc1 + dStep;
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        mmaO(o0,   S + 4 * kk, dv64 + (uint64_t)(kk * 64));
        mmaO16(o1, S + 4 * kk, dv32 + (uint64_t)(kk * 32));
      }
      wgCommit();
      l0 += p0; l1 += p1;
    };

    const int fullTiles = tiles - int(SHORT_K);
    if constexpr (R == 1 || QKV || PIPE) {
      // Pipelined PV(t) + QK(t+1): overlaps tile t+1's bias ldmatrix + Q K^T with tile t's P V (zero C751x, zero spills)
      int sCur = u % NST;
      barWait(full + sCur, (u / NST) & 1);
      uint32_t stCur = su(smem) + sCur * L::STAGE;
      uint32_t Scur[16];
      loadAndQK(Scur, stCur, 0);
      wgWait0();
      if (spl) { readsDone(); if (lane == 0) barArrive(empty + sCur); }
      softmaxAndScale(Scur, 0);
      for (int t = 0; t < fullTiles; ++t, ++u) {
        if (spl) barWait(fullV + sCur, (u / NST) & 1);
        issuePVAndSumL(Scur, stCur);
        if (t + 1 < fullTiles) {
          const int sNxt = (u + 1) % NST;
          barWait(full + sNxt, ((u + 1) / NST) & 1);
          const uint32_t stNxt = su(smem) + sNxt * L::STAGE;
          uint32_t Snxt[16];
          loadAndQK(Snxt, stNxt, t + 1);
          wgWait1();
          fenceF(o0); fenceF(o1);
          if (!spl) readsDone();
          if (lane == 0) barArrive((spl ? emptyV : empty) + sCur);
          wgWait0();
          if (spl) { readsDone(); if (lane == 0) barArrive(empty + sNxt); }
          softmaxAndScale(Snxt, t + 1);
#pragma unroll
          for (int i = 0; i < 16; ++i) Scur[i] = Snxt[i];
          sCur = sNxt; stCur = stNxt;
        } else {
          wgWait0();
          fenceF(o0); fenceF(o1);
          if (!spl) readsDone();
          if (lane == 0) barArrive((spl ? emptyV : empty) + sCur);
        }
      }
    } else {
      for (int t = 0; t < fullTiles; ++t, ++u) {
        const int s = u % NST;
        barWait(full + s, (u / NST) & 1);
        const uint32_t st = su(smem) + s * L::STAGE;
        uint32_t S[16];
        loadAndQK(S, st, t);
        wgWait0();
        if (spl) { readsDone(); if (lane == 0) barArrive(empty + s); }
        softmaxAndScale(S, t);
        if (spl) barWait(fullV + s, (u / NST) & 1);
        issuePVAndSumL(S, st);
        wgWait0();
        fenceF(o0); fenceF(o1);
        if (!spl) readsDone();
          if (lane == 0) barArrive((spl ? emptyV : empty) + s);
      }
    }
    if constexpr (SHORT_K) {
      // Consume the same ring slot as a full tile. Only the first 16
      // columns reach the score, softmax, row sum and value products.
      const int s = u % NST;
      barWait(full + s, (u / NST) & 1);
      const uint32_t st = su(smem) + s * L::STAGE;
      uint32_t S[4];
      loadAndQK(S, st, fullTiles);
      wgWait0();
      if (spl) { readsDone(); if (lane == 0) barArrive(empty + s); }
      softmaxAndScale(S, fullTiles);
      if (spl) barWait(fullV + s, (u / NST) & 1);
      issuePVAndSumL(S, st);
      wgWait0();
      fenceF(o0); fenceF(o1);
      if (!spl) readsDone();
          if (lane == 0) barArrive((spl ? emptyV : empty) + s);
      ++u;
    }
    if constexpr (SINGLE) loadGate();
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
      auto sg = [](float v) { if constexpr (QKV) return 0.5f; float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {                    // (a row is three pieces of 16 bytes)
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {     // (a row is six pieces of 16 bytes)
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
    if constexpr (SINGLE) break;
  }
#endif
}
#else
;
#endif


#ifndef LF_TOK90_SINGLE_SW128
#define LF_TOK90_SINGLE_SW128 1
#endif

// Single-item R=1 SW128 Hopper token attention (LF_TOK90_SINGLE_SW128): targets low-batch diffusion
// (rows * heads * QT <= 2 * sms, e.g. --samples=1 at N=128/384/768). Preloads bias tiles and qBias
// before PDL_WAIT(), uses unified {48,64} SW128 K/V TMAs (2 loads vs 4) + m64n48k16 PV WGMMAs
// (4 vs 8), aliases Q/Gate/Ys in one 6 KiB slot with ldsm4x + XOR bank-conflict-free epilogue,
// overlaps ex2/sumL with PV and Gate/invL with the final PV, and keeps bit-exact FP order.
template <int NST> struct LayS1 {
  static_assert(NST >= 2, "tok90Single1K requires NST >= 2");
  static constexpr int STAGE = BIAS_B + 2 * KV_B128;       // 24,576 B (24 KiB, 1024B aligned)
  static constexpr int QGS = NST * STAGE;
  static constexpr int BARS = QGS + KV_B;                  // Q then Gate then Ys reuse one KV_B slab
  static constexpr int BYTES = BARS + (3 * NST + 3) * 8;   // 104,568 B (NST=4, MB=2; co-resides with DT_FORK SwiGLU)
  static constexpr int THREADS = 160;
};

template <int NST, int MB, bool E8, bool SHORT_K>
__global__ void __launch_bounds__(160, MB) tok90Single1K(const __grid_constant__ Params p)
#if LF_OWN2(0, 7)
{
#if LF_FL90
  using L = LayS1<NST>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* vFull = full + NST;
  uint64_t* empty = vFull + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int qg = (int)blockIdx.x, row = (int)blockIdx.y, h = (int)blockIdx.z;
  constexpr uint32_t bkBytes = (uint32_t)(BIAS_B + KV_B);
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  float2 qbb[6];
  if (wg == 0) {
#pragma unroll
    for (int i = 0; i < 6; ++i)
      qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq48));
#pragma unroll
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(vFull + s, 1); barInit(empty + s, 4); }
    barInit(qFull, 1); barInit(qFull + 1, 1); barInit(qEmpty, 4);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const bool bPre = p.biasPre;
  if (bPre && wg == 1 && lane == 0) {
    for (int t = 0; t < NST && t < tiles; ++t) {
      barExpect(full + t, bkBytes);
      tma3(su(smem) + t * L::STAGE, &p.mb, full + t, t * BK, qg * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (wg == 1) {
    if (lane == 0) {
      barExpect(qFull, (uint32_t)KV_B);
      tma3(su(smem) + L::QGS, &p.mg, qFull, h * D, qg * BQ, row);
      const int gateAt = tiles > NST ? (NST - 1) : (tiles - 1);
      for (int t = 0; t < tiles; ++t) {
        const int s = t % NST;
        if (t >= NST) barWait(empty + s, ((t / NST) - 1) & 1);
        const uint32_t st = su(smem) + s * L::STAGE;
        if (!(bPre && t < NST)) {
          barExpect(full + s, bkBytes);
          tma3(st, &p.mb, full + s, t * BK, qg * BQ, h);
        }
        tma3(st + BIAS_B, &p.mq48, full + s, Wd + h * D, t * BK, row);
        barExpect(vFull + s, (uint32_t)KV_B);
        tma3(st + BIAS_B + KV_B128, &p.mq48, vFull + s, 2 * Wd + h * D, t * BK, row);
        if (t == gateAt) {
          barWait(qEmpty, 0);
          barExpect(qFull + 1, (uint32_t)KV_B);
          tma3(su(smem) + L::QGS, &p.mg, qFull + 1, 3 * Wd + h * D, qg * BQ, row);
        }
      }
    }
    return;
  }
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const int q0 = qg * BQ;
  const uint32_t bOff[4] = {
    (uint32_t)(brow * 128 + (((0 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((2 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((4 + bkb) ^ (brow & 7)) << 4)),
    (uint32_t)(brow * 128 + (((6 + bkb) ^ (brow & 7)) << 4)),
  };
  const uint64_t kDesc0 = desc128Tok(su(smem) + (uint32_t)BIAS_B);
  const uint64_t vDesc0 = desc128Tok(su(smem) + (uint32_t)(BIAS_B + KV_B128));
  barWait(qFull, 0);
  const uint32_t qSu = su(smem) + (uint32_t)L::QGS;
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      float2 f = __half22float2(asH2(raw));
      if (p.qBias) { f.x += qb.x; f.y += qb.y; }
      return pack2(f.x * qs, f.y * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncwarp();
  if (lane == 0) barArrive(qEmpty);
  float o0[16], o1[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, st + bOff[nb >> 1]);
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if (keys < BK || (!SHORT_K && t == tiles - 1)) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk = kDesc0 + (uint64_t)((st - su(smem)) >> 4);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk); mmaSTail(S, qa[1], dk + 2ull); mmaSTail(S, qa[2], dk + 4ull);
    } else {
      mmaS(S, qa[0], dk); mmaS(S, qa[1], dk + 2ull); mmaS(S, qa[2], dk + 4ull);
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0, x1;
    tokRowMax<keys, false>(S, x0, x1);
    __half2 both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
    if (t == 0 || __any_sync(~0u, __hgt2_mask(both, asH2(threshold)))) {
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
      both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
      const float t0 = __low2float(both), t1 = __high2float(both);
      float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
      if (t == 0) {
        mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
      } else {
        const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
        const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
        mx0 = n0; mx1 = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
        for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
        l0 *= c0; l1 *= c1;
      }
      threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
      hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st, int sV, int phV) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    const uint64_t dv128 = vDesc0 + (uint64_t)((st - su(smem)) >> 4);
    __half2 a[keys / 16], b[keys / 16];
    fenceF(o0); fenceF(o1);
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        z[j] = ex2h2(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      if (kk == 0) barWait(vFull + sV, phV);
      wgFence();
      mmaO48_F(o0, o1, z, dv128 + (uint64_t)(kk * 128));
    }
    wgCommit();
    float p0, p1;
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };

  const int fullTiles = tiles - int(SHORT_K);
  int sCur = 0;
  barWait(full, 0);
  uint32_t stCur = su(smem);
  uint32_t Scur[16];
  loadAndQK(Scur, stCur, 0);
  wgWait0();
  softmaxAndScale(Scur, 0);
  for (int t = 0; t + 1 < fullTiles; ++t) {
    issuePVAndSumL(Scur, stCur, sCur, (t / NST) & 1);
    const int sNxt = (t + 1) % NST;
    barWait(full + sNxt, ((t + 1) / NST) & 1);
    const uint32_t stNxt = su(smem) + sNxt * L::STAGE;
    uint32_t Snxt[16];
    loadAndQK(Snxt, stNxt, t + 1);
    wgWait1();
    fenceF(o0); fenceF(o1);
    readsDone();
    if (lane == 0) barArrive(empty + sCur);
    wgWait0();
    softmaxAndScale(Snxt, t + 1);
#pragma unroll
    for (int i = 0; i < 16; ++i) Scur[i] = Snxt[i];
    sCur = sNxt; stCur = stNxt;
  }
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  auto prepEpi = [&]() {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    inv0 = (E8 ? p.e8 : 1.f) / l0; inv1 = (E8 ? p.e8 : 1.f) / l1;
    barWait(qFull + 1, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
  };
  issuePVAndSumL(Scur, stCur, sCur, ((fullTiles - 1) / NST) & 1);
  if constexpr (SHORT_K) {
    const int s = fullTiles % NST;
    barWait(full + s, (fullTiles / NST) & 1);
    const uint32_t st = su(smem) + s * L::STAGE;
    uint32_t S[4];
    loadAndQK(S, st, fullTiles);
    wgWait0();
    fenceF(o0); fenceF(o1);
    softmaxAndScale(S, fullTiles);
    issuePVAndSumL(S, st, s, (fullTiles / NST) & 1);
  }
  prepEpi();
  wgWait0();
  fenceF(o0); fenceF(o1);
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::QGS) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}
#else
;
#endif

template <int NST, int MB>
inline void runSingle1(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayS1<NST>;
  static_assert(L::BYTES * MB <= 232448, "tok90Single1 shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq48 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
  p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                   { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.scale = scale; p.e8 = TOK90_E8; TOK90_RAN = true;
  p.biasPre = TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ;
  const dim3 grid((unsigned)QT, (unsigned)rows, (unsigned)heads);
  static std::atomic<uint64_t> readyMask{0};
  int dev = 0; CK(cudaGetDevice(&dev));
  const uint64_t devBit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
  if (!devBit || !(readyMask.load(std::memory_order_relaxed) & devBit)) {
    CK(cudaFuncSetAttribute(tok90Single1K<NST, MB, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
    CK(cudaFuncSetAttribute(tok90Single1K<NST, MB, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
    CK(cudaFuncSetAttribute(tok90Single1K<NST, MB, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
    CK(cudaFuncSetAttribute(tok90Single1K<NST, MB, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
    readyMask.fetch_or(devBit, std::memory_order_relaxed);
  }
  auto launch = [&](auto e8Tag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    auto go = [&](auto tail) {
      auto kernel = tok90Single1K<NST, MB, E8, decltype(tail)::value>;
      pdlLaunch(kernel, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    if (n >= 128 && (n - 1) % BK < 16) go(std::true_type{});
    else go(std::false_type{});
  };
  if (p.e8 > 0.f) launch(std::true_type{});
  else launch(std::false_type{});
}

// Single-item R=2, MB=2 Hopper token attention (AF3_TOK_R2=1): two 64-query warpgroups share K+V TMA tiles
// (halving K/V L2 traffic vs R=1), splits Q (qFull+0) from G (qFull+1, overlapped behind the K-loop), skips
// all OOB r=1 TMA loads and exits wg=1 early when (qg0+1)*BQ >= n, aliases Ys onto dead Q SMEM, and swizzles
// query groups outermost when multi-wave (SWZ=1) so tail 1-WG blocks pack cleanly into the final wave.
template <int NST, bool TAIL_SLOT = false> struct LayR2S {
  static constexpr int R = 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B;
  static constexpr int BIAS_T = BQ * 16 * 2;               // 2,048 B
  static constexpr int PL32_T = 16 * 32 * 2;               // 1,024 B
  static constexpr int PL_T   = 16 * 16 * 2;               //   512 B
  static constexpr int KV_T   = PL32_T + PL_T;             // 1,536 B
  static constexpr int TAIL_STAGE = TAIL_SLOT ? (R * BIAS_T + 2 * KV_T) : 0; // 7,168 B (1024B aligned)
  static constexpr int TAIL_O = NST * STAGE;
  static constexpr int QG = R * KV_B;                      // Q then Gate then Ys reuse the same R*KV_B slab -> 2 CTAs fit 196 KiB carveout!
  static constexpr int QGS = TAIL_O + TAIL_STAGE;
  static constexpr int BARS = QGS + QG;
  static constexpr int BYTES = BARS + (2 * NST + (TAIL_SLOT ? 4 : 3)) * 8; // 76,864 B at NST=2 TAIL_SLOT=1 (x2 + 2KB <= 164 KiB!)
  static constexpr int THREADS = R * 128 + 32;
};

template <int NST, bool E8, bool SHORT_K, bool SWZ, class P = Params, bool APPROX = false>
__global__ void __launch_bounds__(2 * 128 + 32, 2) tok90R2SingleK(const __grid_constant__ P p)
#if LF_OWN(5)
{
#if LF_FL90
  constexpr bool TAIL_SLOT = std::is_same_v<P, R2TailParams>;
  static_assert(!TAIL_SLOT || SHORT_K, "tok90R2SingleK TAIL_SLOT requires SHORT_K");
  using L = LayR2S<NST, TAIL_SLOT>;
  constexpr int R = L::R;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 2;
  uint64_t* fullTail = qEmpty + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int qg0 = 2 * (int)(SWZ ? blockIdx.z : blockIdx.x);
  const int h   = (int)(SWZ ? blockIdx.x : blockIdx.y);
  const int row = (int)(SWZ ? blockIdx.y : blockIdx.z);
  const bool live1 = (qg0 + 1) * BQ < n;
  const int nWg = live1 ? 2 : 1;
  const uint32_t stageBytes = (uint32_t)(nWg * BIAS_B + 2 * KV_B);
  const uint32_t tailBytes = (uint32_t)(nWg * L::BIAS_T + 2 * L::KV_T);
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  float2 qbb[6];
  if (wg < R && !(wg == 1 && !live1)) {
#pragma unroll
    for (int i = 0; i < 6; ++i)
      qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq));
    if constexpr (TAIL_SLOT) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                   :: "l"(&p.mbT), "l"(&p.mq32T), "l"(&p.mqT));
    }
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 4 * nWg); }
    barInit(qFull, 1); barInit(qFull + 1, 1); barInit(qEmpty, 4 * nWg);
    if constexpr (TAIL_SLOT) barInit(fullTail, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int fullTiles = tiles - int(SHORT_K);
  const bool bPre = p.biasPre;
  if (bPre && wg == R && lane == 0) {
    for (int t = 0; t < NST && t < fullTiles; ++t) {
      barExpect(full + t, stageBytes);
      tma3(su(smem) + t * L::STAGE, &p.mb, full + t, t * BK, qg0 * BQ, h);
      if (live1) tma3(su(smem) + t * L::STAGE + BIAS_B, &p.mb, full + t, t * BK, (qg0 + 1) * BQ, h);
    }
    if constexpr (TAIL_SLOT) {
      const uint32_t stT = su(smem) + L::TAIL_O;
      barExpect(fullTail, tailBytes);
      tma3(stT, &p.mbT, fullTail, fullTiles * BK, qg0 * BQ, h);
      if (live1) tma3(stT + L::BIAS_T, &p.mbT, fullTail, fullTiles * BK, (qg0 + 1) * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (wg == R) {
    if (lane == 0) {
      barExpect(qFull, (uint32_t)(nWg * KV_B));
      tma3(su(smem) + L::QGS, &p.mg, qFull, h * D, qg0 * BQ, row);
      if (live1) tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, row);
      const int prodTiles = TAIL_SLOT ? fullTiles : tiles;
      const int gateAt = prodTiles > NST ? (NST - 1) : (prodTiles - 1);
      for (int t = 0; t < prodTiles; ++t) {
        const int s = t % NST;
        if (t >= NST) barWait(empty + s, ((t / NST) - 1) & 1);
        const uint32_t st = su(smem) + s * L::STAGE;
        if (!(bPre && t < NST)) {
          barExpect(full + s, stageBytes);
          tma3(st, &p.mb, full + s, t * BK, qg0 * BQ, h);
          if (live1) tma3(st + BIAS_B, &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
        }
        tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
        tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
        tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + s, 2 * Wd + h * D,      t * BK, row);
        tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + s, 2 * Wd + h * D + 32, t * BK, row);
        if (t == gateAt) {
          barWait(qEmpty, 0);
          barExpect(qFull + 1, (uint32_t)(nWg * KV_B));
          tma3(su(smem) + L::QGS, &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ, row);
          if (live1) tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
          if constexpr (TAIL_SLOT) {
            const uint32_t stT = su(smem) + L::TAIL_O;
            if (!bPre) {
              barExpect(fullTail, tailBytes);
              tma3(stT, &p.mbT, fullTail, fullTiles * BK, qg0 * BQ, h);
              if (live1) tma3(stT + L::BIAS_T, &p.mbT, fullTail, fullTiles * BK, (qg0 + 1) * BQ, h);
            }
            tma3(stT + R * L::BIAS_T,                      &p.mq32T, fullTail, Wd + h * D,          fullTiles * BK, row);
            tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   fullTail, Wd + h * D + 32,     fullTiles * BK, row);
            tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, fullTail, 2 * Wd + h * D,      fullTiles * BK, row);
            tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   fullTail, 2 * Wd + h * D + 32, fullTiles * BK, row);
          }
        }
      }
    }
    return;
  }
  if (wg == 1 && !live1) return;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const int q0 = (qg0 + wg) * BQ;
  barWait(qFull, 0);
  const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * KV_B);
  const uint32_t qSu = su(Qs);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncwarp();
  if (lane == 0) barArrive(qEmpty);
  float o0[16], o1[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = TAIL_SLOT && (keys == 16);
    const uint32_t bS = st + wg * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + R * (compactT ? L::BIAS_T : BIAS_B);
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if (keys < BK || (!SHORT_K && t == tiles - 1)) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + (compactT ? L::PL32_T : PL32)));
    } else {
      mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    const uint32_t over = APPROX ? __hgtu2_mask(both, asH2(threshold)) : __hgt2_mask(both, asH2(threshold));
    if (t == 0 || __any_sync(~0u, over)) {
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 1));
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 2));
      const float t0 = __low2float(both), t1 = __high2float(both);
      float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
      if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
      else {
        const float n0 = __half2float(__float2half(APPROX ? ((isnan(mx0) || isnan(t0)) ? NAN : fmaxf(mx0, t0)) : fmaxf(mx0, t0)));
        const float n1 = __half2float(__float2half(APPROX ? ((isnan(mx1) || isnan(t1)) ? NAN : fmaxf(mx1, t1)) : fmaxf(mx1, t1)));
        const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
        mx0 = n0; mx1 = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
        for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
        l0 *= c0; l1 *= c1;
      }
      threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
      hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = TAIL_SLOT && (keys == 16);
    const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? L::KV_T : KV_B);
    [[maybe_unused]] float p0, p1;
    [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + (compactT ? L::PL32_T : PL32));
    fenceF(o0); fenceF(o1);
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        z[j] = tokShortExp<APPROX>(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      mmaO(o0, z, dv64 + (uint64_t)(kk * 64));
      mmaO16(o1, z, dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };

  int sCur = 0;
  barWait(full, 0);
  uint32_t stCur = su(smem);
  uint32_t Scur[16];
  loadAndQK(Scur, stCur, 0);
  wgWait0();
  softmaxAndScale(Scur, 0);
  for (int t = 0; t + 1 < fullTiles; ++t) {
    issuePVAndSumL(Scur, stCur);
    const int sNxt = (t + 1) % NST;
    barWait(full + sNxt, ((t + 1) / NST) & 1);
    const uint32_t stNxt = su(smem) + sNxt * L::STAGE;
    uint32_t Snxt[16];
    loadAndQK(Snxt, stNxt, t + 1);
    wgWait1();
    fenceF(o0); fenceF(o1);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + sCur);
    wgWait0();
    softmaxAndScale(Snxt, t + 1);
#pragma unroll
    for (int i = 0; i < 16; ++i) Scur[i] = Snxt[i];
    sCur = sNxt; stCur = stNxt;
  }
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  auto prepEpi = [&]() {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    tokCheckApproxOvf<APPROX>(__lows2half2(hn0, hn1), l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n, p.pvOvf);
    inv0 = (E8 ? p.e8 : 1.f) / l0; inv1 = (E8 ? p.e8 : 1.f) / l1;
    barWait(qFull + 1, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
  };
  issuePVAndSumL(Scur, stCur);
  if constexpr (SHORT_K) {
    uint32_t st;
    if constexpr (TAIL_SLOT) {
      barWait(fullTail, 0);
      st = su(smem) + L::TAIL_O;
    } else {
      const int s = fullTiles % NST;
      barWait(full + s, (fullTiles / NST) & 1);
      st = su(smem) + s * L::STAGE;
    }
    uint32_t S[4];
    loadAndQK(S, st, fullTiles);
    wgWait0();
    fenceF(o0); fenceF(o1);
    softmaxAndScale(S, fullTiles);
    issuePVAndSumL(S, st);
    prepEpi();
    wgWait0();
    fenceF(o0); fenceF(o1);
  } else {
    prepEpi();
    wgWait0();
    fenceF(o0); fenceF(o1);
  }
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}
#else
;
#endif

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
  static constexpr int BARS = NST * STAGE;                 // 110,592 B
  static constexpr int BYTES = BARS + 5 * 8;               // 110,632 B
  static constexpr int THREADS = R * 128;                  // 384
};

template <bool E8, class P = Params, bool N3 = false, int NTILES = 9, bool APPROX = false>
__global__ void __launch_bounds__(384, 2) tok90R3OneWaveK(const __grid_constant__ P p)
#if LF_OWN(2)
{
#if LF_FL90
  constexpr bool TAIL_SLOT = std::is_same_v<P, R2TailParams>;
  static_assert(!N3 || TAIL_SLOT, "tok90R3OneWaveK N3 requires TAIL_SLOT");
  static_assert(NTILES == 9 || (NTILES == 7 && N3), "tok90R3OneWaveK NTILES=7 requires N3");
  using L = std::conditional_t<N3, LayR3W3, LayR3W>;
  constexpr int R = L::R, NST = L::NST, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + NST;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, row = (int)blockIdx.y;
  const int qg0 = (NTILES == 7) ? (blockIdx.z == 0 ? 0 : (blockIdx.z == 1 ? 3 : 5)) : (3 * (int)blockIdx.z);
  const int actWgs = (NTILES == 7 && blockIdx.z > 0) ? 2 : 3;
  const bool wgActive = (NTILES == 9) || (wg < actWgs);
  const int q0 = (qg0 + wg) * BQ;
  const bool bPre = p.biasPre;

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);

  const uint32_t stageTx = (uint32_t)(actWgs * BIAS_B + 2 * KV_B);
  auto issueTileS = [&](int t, int s, bool needBias) {
    const uint32_t st = su(smem) + s * L::STAGE;
    if (needBias) {
      barExpect(full + s, stageTx);
      tma3(st,          &p.mb, full + s, t * BK, qg0 * BQ,       h);
      tma3(st + BIAS_B, &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
      if (NTILES == 9 || actWgs == 3) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, (qg0 + 2) * BQ, h);
    }
    tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
    tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
    tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + s, 2 * Wd + h * D,      t * BK, row);
    tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + s, 2 * Wd + h * D + 32, t * BK, row);
  };
  auto issueTile = [&](int t, bool needBias) { issueTileS(t, t & 1, needBias); };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq));
    if constexpr (TAIL_SLOT) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                   :: "l"(&p.mbT), "l"(&p.mq32T), "l"(&p.mqT));
    }
    barInit(full, 1); barInit(full + 1, 1);
    if constexpr (N3) barInit(full + 2, 1);
    barInit(qFull, 1); barInit(qFull + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t st = su(smem) + t * L::STAGE;
        barExpect(full + t, stageTx);
        tma3(st,          &p.mb, full + t, t * BK, qg0 * BQ,       h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, (qg0 + 1) * BQ, h);
        if (NTILES == 9 || actWgs == 3) tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, (qg0 + 2) * BQ, h);
      }
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if constexpr (NTILES == 7) { if (!wgActive) return; }
  if (tid == 0) {
    barExpect(qFull, (uint32_t)(actWgs * KV_B));
    tma3(su(smem) + L::QGS,        &p.mg, qFull, h * D, qg0 * BQ,       row);
    tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, row);
    if (NTILES == 9 || actWgs == 3) tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull, h * D, (qg0 + 2) * BQ, row);
    issueTile(0, !bPre);
    issueTile(1, !bPre);
  }

  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if constexpr (N3) {
    if constexpr (NTILES == 7) { asm volatile("barrier.cta.sync 0, %0;\n" :: "r"(actWgs * 128) : "memory"); }
    else                       { __syncthreads(); }
    if (tid == 0) issueTileS(2, 2, true);
  }

  float o0[16], o1[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) o0[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o1[i] = 0.f;
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = TAIL_SLOT && (keys == 16);
    const uint32_t bS = st + wg * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + R * (compactT ? L::BIAS_T : BIAS_B);
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk64); mmaSTail(S, qa[1], dk64 + 2ull); mmaSTail(S, qa[2], desc32(kS + (compactT ? L::PL32_T : PL32)));
    } else {
      mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    fenceR(S);
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    const uint32_t over = APPROX ? __hgtu2_mask(both, asH2(threshold)) : __hgt2_mask(both, asH2(threshold));
    if (t == 0 || __any_sync(~0u, over)) {
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 1));
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 2));
      const float t0 = __low2float(both), t1 = __high2float(both);
      float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
      if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
      else {
        const float n0 = __half2float(__float2half(APPROX ? ((isnan(mx0) || isnan(t0)) ? NAN : fmaxf(mx0, t0)) : fmaxf(mx0, t0)));
        const float n1 = __half2float(__float2half(APPROX ? ((isnan(mx1) || isnan(t1)) ? NAN : fmaxf(mx1, t1)) : fmaxf(mx1, t1)));
        const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
        mx0 = n0; mx1 = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o0[4 * et] *= c0; o0[4 * et + 1] *= c0; o0[4 * et + 2] *= c1; o0[4 * et + 3] *= c1; }
#pragma unroll
        for (int et = 0; et < 2; ++et) { o1[4 * et] *= c0; o1[4 * et + 1] *= c0; o1[4 * et + 2] *= c1; o1[4 * et + 3] *= c1; }
        l0 *= c0; l1 *= c1;
      }
      threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
      hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
    }
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = TAIL_SLOT && (keys == 16);
    const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? L::KV_T : KV_B);
    [[maybe_unused]] float p0, p1;
    [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + (compactT ? L::PL32_T : PL32));
    fenceF(o0); fenceF(o1);
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        z[j] = tokShortExp<APPROX>(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      mmaO(o0, z, dv64 + (uint64_t)(kk * 64));
      mmaO16(o1, z, dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    if constexpr (keys == 16) {
      const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
      p0 = fa.x + fa.y; p1 = fb.x + fb.y;
    } else {
      float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
      float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
      p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
    }
    l0 += p0; l1 += p1;
  };

  barWait(full, 0);
  uint32_t Scur[16];
  loadAndQK(Scur, su(smem), 0);
  wgWait0();
  softmaxAndScale(Scur, 0);
  uint32_t stCur = su(smem);
  if constexpr (N3 && NTILES == 7) {
    int s = 0, ph = 0;
#pragma unroll 1
    for (int t = 0; t < 5; ++t) {
      issuePVAndSumL(Scur, stCur);
      wgWait0();
      fenceF(o0); fenceF(o1);
      if (t <= 3) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("barrier.cta.sync 0, %0;\n" :: "r"(actWgs * 128) : "memory");
        if (tid == 0) {
          if (t < 3) {
            issueTileS(t + 3, s, true);
          } else {
            // t == 3 (s == 0, ph == 1 done): slot 0 holds compact tile 6 [0, 9216) + Gate [9216, 27648) <= 36864, disjoint from slots 1 & 2!
            const uint32_t stT = su(smem);
            barExpect(full, (uint32_t)(actWgs * L::BIAS_T + 2 * L::KV_T));
            tma3(stT,              &p.mbT, full, 6 * BK, qg0 * BQ,       h);
            tma3(stT + L::BIAS_T,  &p.mbT, full, 6 * BK, (qg0 + 1) * BQ, h);
            if (actWgs == 3) tma3(stT + 2 * L::BIAS_T, &p.mbT, full, 6 * BK, (qg0 + 2) * BQ, h);
            tma3(stT + R * L::BIAS_T,                      &p.mq32T, full, Wd + h * D,        6 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   full, Wd + h * D + 32,   6 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, full, 2 * Wd + h * D,    6 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   full, 2 * Wd + h * D + 32, 6 * BK,       row);
            barExpect(qFull + 1, (uint32_t)(actWgs * KV_B));
            tma3(su(smem) + LayR3W3::TAIL_BYTES,        &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
            tma3(su(smem) + LayR3W3::TAIL_BYTES + KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
            if (actWgs == 3) tma3(su(smem) + LayR3W3::TAIL_BYTES + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
          }
        }
      }
      if (++s == 3) { s = 0; ph ^= 1; }
      barWait(full + s, ph);
      stCur = su(smem) + s * L::STAGE;
      loadAndQK(Scur, stCur, t + 1);
      wgWait0();
      softmaxAndScale(Scur, t + 1);
    }
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    fenceF(o0); fenceF(o1);
  } else if constexpr (N3) {
    int s = 0, ph = 0;
#pragma unroll 1
    for (int t = 0; t < 7; ++t) {
      issuePVAndSumL(Scur, stCur);
      wgWait0();
      fenceF(o0); fenceF(o1);
      if (t <= 5) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (tid == 0) {
          if (t < 5) {
            issueTileS(t + 3, s, true);
          } else {
            const uint32_t stT = su(smem) + 2 * L::STAGE;
            barExpect(full + 2, L::TAIL_BYTES);
            tma3(stT,                                      &p.mbT,   full + 2, 8 * BK,            qg0 * BQ,       h);
            tma3(stT + L::BIAS_T,                          &p.mbT,   full + 2, 8 * BK,            (qg0 + 1) * BQ, h);
            tma3(stT + 2 * L::BIAS_T,                      &p.mbT,   full + 2, 8 * BK,            (qg0 + 2) * BQ, h);
            tma3(stT + R * L::BIAS_T,                      &p.mq32T, full + 2, Wd + h * D,        8 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   full + 2, Wd + h * D + 32,   8 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, full + 2, 2 * Wd + h * D,    8 * BK,         row);
            tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   full + 2, 2 * Wd + h * D + 32, 8 * BK,       row);
            barExpect(qFull + 1, (uint32_t)(R * KV_B));
            tma3(su(smem) + LayR3W3::GATE_OFF,            &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
            tma3(su(smem) + LayR3W3::GATE_OFF + KV_B,     &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
            tma3(su(smem) + LayR3W3::GATE_OFF + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
          }
        }
      }
      if (++s == 3) { s = 0; ph ^= 1; }
      barWait(full + s, ph);
      stCur = su(smem) + s * L::STAGE;
      loadAndQK(Scur, stCur, t + 1);
      wgWait0();
      softmaxAndScale(Scur, t + 1);
    }
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    fenceF(o0); fenceF(o1);
  } else if constexpr (TAIL_SLOT) {
#pragma unroll 1
    for (int t = 0; t < 6; ++t) {
      issuePVAndSumL(Scur, stCur);
      wgWait0();
      fenceF(o0); fenceF(o1);
      __syncthreads();
      if (tid == 0) issueTile(t + 2, true);
      const int sNxt = (t + 1) & 1;
      barWait(full + sNxt, ((t + 1) >> 1) & 1);
      stCur = su(smem) + sNxt * L::STAGE;
      loadAndQK(Scur, stCur, t + 1);
      wgWait0();
      softmaxAndScale(Scur, t + 1);
    }
    // Tile 6 QK is done (bias [0,24576) dead) and Q is dead; compact tile 8 occupies only [0,9216),
    // completely disjoint from V6 [30720,36864), so issue both Gate and compact tile 8 BEFORE PV6!
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      barExpect(qFull + 1, (uint32_t)(R * KV_B));
      tma3(su(smem) + L::QGS,            &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
      tma3(su(smem) + L::QGS + KV_B,     &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
      tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
      const uint32_t stT = su(smem);
      barExpect(full, L::TAIL_BYTES);
      tma3(stT,                                      &p.mbT,   full, 8 * BK,            qg0 * BQ,       h);
      tma3(stT + L::BIAS_T,                          &p.mbT,   full, 8 * BK,            (qg0 + 1) * BQ, h);
      tma3(stT + 2 * L::BIAS_T,                      &p.mbT,   full, 8 * BK,            (qg0 + 2) * BQ, h);
      tma3(stT + R * L::BIAS_T,                      &p.mq32T, full, Wd + h * D,        8 * BK,         row);
      tma3(stT + R * L::BIAS_T + L::PL32_T,          &p.mqT,   full, Wd + h * D + 32,   8 * BK,         row);
      tma3(stT + R * L::BIAS_T + L::KV_T,            &p.mq32T, full, 2 * Wd + h * D,    8 * BK,         row);
      tma3(stT + R * L::BIAS_T + L::KV_T + L::PL32_T,&p.mqT,   full, 2 * Wd + h * D + 32, 8 * BK,       row);
    }
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    fenceF(o0); fenceF(o1);
    barWait(full + 1, 1);
    stCur = su(smem) + L::STAGE;
    loadAndQK(Scur, stCur, 7);
    wgWait0();
    softmaxAndScale(Scur, 7);
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    fenceF(o0); fenceF(o1);
  } else {
#pragma unroll 1
    for (int t = 0; t < 7; ++t) {
      issuePVAndSumL(Scur, stCur);
      wgWait0();
      fenceF(o0); fenceF(o1);
      __syncthreads();
      if (tid == 0) issueTile(t + 2, true);
      const int sNxt = (t + 1) & 1;
      barWait(full + sNxt, ((t + 1) >> 1) & 1);
      stCur = su(smem) + sNxt * L::STAGE;
      loadAndQK(Scur, stCur, t + 1);
      wgWait0();
      softmaxAndScale(Scur, t + 1);
    }
    if (tid == 0) {
      barExpect(qFull + 1, (uint32_t)(R * KV_B));
      tma3(su(smem) + L::QGS,            &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
      tma3(su(smem) + L::QGS + KV_B,     &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
      tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
    }
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    fenceF(o0); fenceF(o1);
  }
  constexpr int TAIL_T = NTILES - 1;
  constexpr int TAIL_SLOT_IDX = (N3 && NTILES == 9) ? 2 : 0;
  constexpr int GATE_OFF = (N3 && NTILES == 7) ? LayR3W3::TAIL_BYTES : (N3 ? LayR3W3::GATE_OFF : LayR3W::QGS);
  barWait(full + TAIL_SLOT_IDX, 0);
  const uint32_t gSu = su(smem) + (uint32_t)(GATE_OFF + wg * KV_B);
  uint32_t ga[6], gb[6];
  float inv0, inv1;
  {
    const uint32_t stT = su(smem) + (TAIL_SLOT_IDX * L::STAGE);
    uint32_t S[4];
    loadAndQK(S, stT, TAIL_T);
    wgWait0();
    softmaxAndScale(S, TAIL_T);
    issuePVAndSumL(S, stT);
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    tokCheckApproxOvf<APPROX>(__lows2half2(hn0, hn1), l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n, p.pvOvf);
    inv0 = (E8 ? p.e8 : 1.f) / l0; inv1 = (E8 ? p.e8 : 1.f) / l1;
    barWait(qFull + 1, 0);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      uint32_t r4[4];
      ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
      ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
    }
    wgWait0();
    fenceF(o0); fenceF(o1);
  }
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + GATE_OFF + wg * KV_B) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
    const float* op = et < 4 ? (o0 + 4 * et) : (o1 + 4 * (et - 4));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op[0] * inv0 * sg(a.x), op[1] * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op[2] * inv1 * sg(b.x), op[3] * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}
#else
;
#endif

#include "tok90r400.cuh"
template <bool E8> struct KR400 { static auto k() { return r400::tok90R400_128ctaK<E8>; } };
TOK90_HOT_DECLARE(TOK90_HOT_R400)
template <int NTILES = 9>
inline void runR3OneWave(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = tokApprox04f4(); TOK90_RAN = true;
  p.pvOvf = tokShortOvfPtr(p.approx);
  p.splitRel = false;
  static const bool biasPre = true;
  p.biasPre = biasPre && TOK90_BIASPRE;
  const dim3 grid((unsigned)heads, (unsigned)rows, 3u);
  // run() sends 385-400 to run2x2 unless the R400 form is selected.
  // The nine-tile path always uses the extra tail maps and three stages.
  static_assert(NTILES == 7 || NTILES == 9, "tok90: unexpected R3 tile count");
  R2TailParams pt{};
  static_cast<Params&>(pt) = p;
  pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
  if constexpr (NTILES == 7) {
    if (!LF_TOK_R400 || !TOK90_V512 || !p.approx || !p.pvOvf || n <= 384 || n > 400 || heads != 16 || rows != 5) {
      fprintf(stderr, "tok90: seven-tile R3 requires R400 and V at 1/512 at %d tokens\n", n);
      lfExit(1);
    }
    pt.mq48  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    pt.mq48T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    auto launch400 = [&](auto e8Tag) {
      tokLaunchForm<KR400<decltype(e8Tag)::value>>(dim3(16u, 8u, 1u), dim3(r400::LayR400_128::THREADS),
                                                   (size_t)r400::LayR400_128::BYTES, pt, TOK90_STREAM_PDL);
    };
    if (p.e8 > 0.f) launch400(std::true_type{}); else launch400(std::false_type{});
  } else {
    auto launchT = [&](auto e8Tag, auto apTag) {
      constexpr bool e8 = decltype(e8Tag)::value, ap = decltype(apTag)::value;
      using LT = LayR3W3;
      static_assert(LT::BYTES * 2 <= 232448, "tok90R3OneWave shared memory");
      auto k = tok90R3OneWaveK<e8, R2TailParams, true, NTILES, ap>;
      static LF_TLS bool readyT = false;
      if (!readyT) {
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT::BYTES));
        CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        readyT = true;
      }
      pdlLaunch(k, grid, dim3(LT::THREADS), (size_t)LT::BYTES, pt);
    };
    auto goT = [&](auto e8Tag) {
      if (p.approx) launchT(e8Tag, std::true_type{});
      else          launchT(e8Tag, std::false_type{});
    };
    if (p.e8 > 0.f) goT(std::true_type{});
    else            goT(std::false_type{});
  }
}

#ifndef LF_TOK_R3_FULL
#define LF_TOK_R3_FULL 1
#endif
#ifndef LF_TOK_R3_FULL9
#define LF_TOK_R3_FULL9 0
#endif
#if LF_TOK_R3_FULL9 < 0 || LF_TOK_R3_FULL9 > 1
#error LF_TOK_R3_FULL9 must be 0 or 1
#endif
// Three query tiles a block, 7 to 9 query tiles (385-576 tokens), the last tile's 64 keys whole and masked: LayR3W3's three stages, two
// blocks an SM, 240 blocks - one wave from 120 SMs, where tok90R2SingleK's 320 took two. Query groups 3+2+2, 3+3+2 or 3+3+3, so a block
// runs two or three consumer warpgroups. The gate loads into the stage freed at tiles - 3. (WARP's #817, 0b96854a: the same bytes as
// tok90R2SingleK at all 192 lengths)
template <bool E8, bool APPROX>
__global__ void __launch_bounds__(384, 2) tok90R3FullK(const __grid_constant__ Params p)
#if LF_OWN(3)
{
#if LF_FL90
  using L = LayR3W3;
  constexpr int R = L::R, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 3;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, row = (int)blockIdx.y, z = (int)blockIdx.z;
  const int tiles = (n + BK - 1) / BK;   // 7, 8, or 9
  const int qg0 = (tiles == 7) ? (z == 0 ? 0 : (z == 1 ? 3 : 5)) : (3 * z);
  const int actWgs = (tiles == 7) ? (z == 0 ? 3 : 2) : ((tiles == 8 && z == 2) ? 2 : 3);
  const int q0 = (qg0 + wg) * BQ;
  const bool bPre = p.biasPre;

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);

  const uint32_t stageTx = (uint32_t)(actWgs * BIAS_B + 2 * KV_B);
  auto issueTileS = [&](int t, int s, bool needBias) __attribute__((always_inline)) {
    const uint32_t st = su(smem) + s * L::STAGE;
    if (needBias) {
      barExpect(full + s, stageTx);
      tma3(st,          &p.mb, full + s, t * BK, qg0 * BQ,       h);
      tma3(st + BIAS_B, &p.mb, full + s, t * BK, (qg0 + 1) * BQ, h);
      if (actWgs == 3) tma3(st + 2 * BIAS_B, &p.mb, full + s, t * BK, (qg0 + 2) * BQ, h);
    }
    tma3(st + R * BIAS_B,               &p.mq32, full + s, Wd + h * D,          t * BK, row);
    tma3(st + R * BIAS_B + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, row);
    tma3(st + R * BIAS_B + KV_B,        &p.mq32, full + s, 2 * Wd + h * D,      t * BK, row);
    tma3(st + R * BIAS_B + KV_B + PL32, &p.mq,   full + s, 2 * Wd + h * D + 32, t * BK, row);
  };
  auto ctaSync = [&]() __attribute__((always_inline)) {
    asm volatile("barrier.cta.sync 0, %0;\n" :: "r"(actWgs * 128) : "memory");
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq32), "l"(&p.mq));
    barInit(full, 1); barInit(full + 1, 1); barInit(full + 2, 1);
    barInit(qFull, 1); barInit(qFull + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t st = su(smem) + t * L::STAGE;
        barExpect(full + t, stageTx);
        tma3(st,          &p.mb, full + t, t * BK, qg0 * BQ,       h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, (qg0 + 1) * BQ, h);
        if (actWgs == 3) tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, (qg0 + 2) * BQ, h);
      }
    }
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if (wg >= actWgs) return;
  if (tid == 0) {
    barExpect(qFull, (uint32_t)(actWgs * KV_B));
    tma3(su(smem) + L::QGS,        &p.mg, qFull, h * D, qg0 * BQ,       row);
    tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, row);
    if (actWgs == 3) tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull, h * D, (qg0 + 2) * BQ, row);
    issueTileS(0, 0, !bPre);
    issueTileS(1, 1, !bPre);
  }

  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  uint32_t qa[3][4];
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  ctaSync();
  if (tid == 0) issueTileS(2, 2, true);

  TokPvAcc<false, false> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0;
  uint32_t threshold = 0u;

  auto loadAndQK = [&](uint32_t (&S)[16], uint32_t st, int t, bool isLast) __attribute__((always_inline)) {
    const uint32_t bS = st + wg * BIAS_B;
    const uint32_t kS = st + R * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if (isLast) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n)     { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk64 = desc64(kS);
    mmaS(S, qa[0], dk64); mmaS(S, qa[1], dk64 + 2ull); mmaS(S, qa[2], desc32(kS + PL32));
    wgCommit();
  };
  auto softmaxAndScale = [&](uint32_t (&S)[16], int t) __attribute__((always_inline)) {
    fenceR(S);
    __half2 x0, x1;
    tokRowMax<64, APPROX>(S, x0, x1);
    __half2 both = tokMax2<APPROX>(__lows2half2(x0, x1), __highs2half2(x0, x1));
    if (t == 0 || __any_sync(~0u, APPROX ? __hgtu2_mask(both, asH2(threshold)) : __hgt2_mask(both, asH2(threshold)))) {
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 1));
      both = tokMax2<APPROX>(both, __shfl_xor_sync(~0u, both, 2));
      if constexpr (APPROX) {
        const __half2 prev = __lows2half2(hn0, hn1);
        const __half2 merged = (t == 0) ? both : tokMax2<true>(prev, both);
        const float2 nf = __half22float2(merged);
        if (t != 0) {
          const float2 of = __half22float2(prev);
          const float c0 = exp2f(of.x - nf.x), c1 = exp2f(of.y - nf.y);
          acc.scale(c0, c1);
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(nf.x + 8.f), __float2half_rd(nf.y + 8.f)));
        hn0 = __low2half2(merged); hn1 = __high2half2(merged);
      } else {
        const float t0 = __low2float(both), t1 = __high2float(both);
        float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
        if (t == 0) { mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1)); }
        else {
          const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
          const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
          mx0 = n0; mx1 = n1;
          acc.scale(c0, c1);
          l0 *= c0; l1 *= c1;
        }
        threshold = asU32(__halves2half2(__float2half_rd(mx0 + 8.f), __float2half_rd(mx1 + 8.f)));
        hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
      }
    }
  };
  auto issuePVAndSumL = [&](uint32_t (&S)[16], uint32_t st) __attribute__((always_inline)) {
    const uint32_t vS = st + R * BIAS_B + KV_B;
    __half2 a[4], b[4];
    const uint64_t dv64 = desc64(vS), dv32 = desc32(vS + PL32);
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        z[j] = tokShortExp<APPROX>(asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0)));
      a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
      b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      acc.mma(z, dv64 + (uint64_t)(kk * 64), dv32 + (uint64_t)(kk * 32));
    }
    wgCommit();
    const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
    const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
    l0 += (fa0.x + fa0.y) + (fa1.x + fa1.y);
    l1 += (fb0.x + fb0.y) + (fb1.x + fb1.y);
  };

  barWait(full, 0);
  uint32_t Scur[16];
  loadAndQK(Scur, su(smem), 0, false);
  wgWait0();
  softmaxAndScale(Scur, 0);
  uint32_t stCur = su(smem);
  int s = 0, ph = 0, gateSlot = 0;
#pragma unroll 1
  for (int t = 0; t < tiles - 1; ++t) {
    issuePVAndSumL(Scur, stCur);
    wgWait0();
    acc.fence();
    if (t + 3 < tiles) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      ctaSync();
      if (tid == 0) issueTileS(t + 3, s, true);
    } else if (t + 3 == tiles) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      ctaSync();
      gateSlot = s;
      if (tid == 0) {
        const uint32_t gDst = su(smem) + s * L::STAGE;
        barExpect(qFull + 1, (uint32_t)(actWgs * KV_B));
        tma3(gDst,          &p.mg, qFull + 1, 3 * Wd + h * D, qg0 * BQ,       row);
        tma3(gDst + KV_B,   &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 1) * BQ, row);
        if (actWgs == 3) tma3(gDst + 2 * KV_B, &p.mg, qFull + 1, 3 * Wd + h * D, (qg0 + 2) * BQ, row);
      }
    }
    if (++s == 3) { s = 0; ph ^= 1; }
    barWait(full + s, ph);
    stCur = su(smem) + s * L::STAGE;
    loadAndQK(Scur, stCur, t + 1, (t + 1 == tiles - 1));
    wgWait0();
    softmaxAndScale(Scur, t + 1);
  }
  issuePVAndSumL(Scur, stCur);
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  tokCheckApproxOvf<APPROX>(__lows2half2(hn0, hn1), l0, l1, q0 + warp * 16 + g, q0 + warp * 16 + g + 8, n, p.pvOvf);
  const float inv0 = (E8 ? p.e8 : 1.f) / l0, inv1 = (E8 ? p.e8 : 1.f) / l1;
  barWait(qFull + 1, 0);
  const uint32_t gSu = su(smem) + (uint32_t)(gateSlot * L::STAGE + wg * KV_B);
  uint32_t ga[6], gb[6];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
  }
  wgWait0();
  acc.fence();
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + gateSlot * L::STAGE + wg * KV_B) + (size_t)warp * 16 * D;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    }
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}
#else
;
#endif

#if !defined(LF_TOK90_SPLIT_VT8) && !defined(LF_TOK90_SPLIT_E8) && !defined(LF_TOK90_HOT_UNIT)
inline void runR3Full(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR3W3;
  static_assert(L::BYTES * 2 <= 232448, "tok90R3Full shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                   { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = tokApprox04f4(); TOK90_RAN = true;
  p.pvOvf = tokShortOvfPtr(p.approx);
  p.splitRel = false;
  p.biasPre = TOK90_BIASPRE;
#if defined(LF_DDE_R3_EDGE) && LF_DDE_R3_EDGE
  // The original 7, 8 and 9 tiles use three groups. The 33-tile case uses
  // eleven full groups. The device handles partial final query and key tiles.
  const unsigned groups = ((unsigned)n + 3 * BQ - 1) / (3 * BQ);
  const dim3 grid((unsigned)heads, (unsigned)rows, groups);
#else
  const dim3 grid((unsigned)heads, (unsigned)rows, 3u);
#endif
  const bool useApprox = p.approx;
  auto go = [&](auto e8Tag, auto apTag) {
    auto k = tok90R3FullK<decltype(e8Tag)::value, decltype(apTag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
      CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
      ready = true;
    }
    pdlLaunch(k, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
  };
  if (p.e8 > 0.f) {
    if (useApprox) go(std::true_type{},  std::true_type{});
    else           go(std::true_type{},  std::false_type{});
  } else {
    if (useApprox) go(std::false_type{}, std::true_type{});
    else           go(std::false_type{}, std::false_type{});
  }
}
#endif

struct LayR4W {
  static constexpr int R = 4, THREADS = R * 128;
  static constexpr int PL32_T = 16 * 32 * 2, KV_T = 16 * D * 2, BIAS_T = BQ * 16 * 2;
  static constexpr int STAGE = R * BIAS_B + 2 * KV_B128;        // 49,152 B SMEM per full 64-key tile (SW128 K+V)
  static constexpr int STAGE_TX = R * BIAS_B + 2 * KV_B;        // 45,056 B TMA payload bytes
  static constexpr int TAIL_STAGE = R * BIAS_T + 2 * KV_T128;   // 12,288 B SMEM for compact 16-key tile 3
  static constexpr int TAIL_STAGE_TX = R * BIAS_T + 2 * KV_T;   // 11,264 B TMA payload bytes
  static constexpr int OFF_T3 = 3 * STAGE;                      // 147,456 B
  static constexpr int QGS = OFF_T3 + TAIL_STAGE;               // 159,744 B: Q (4 * 6144 = 24,576 B)
  static constexpr int GGS = QGS + R * KV_B;                    // 184,320 B: G (4 * 6144 = 24,576 B, disjoint from Q!)
  static constexpr int BARS = GGS + R * KV_B;                   // 208,896 B: 4 full + qFull + gFull = 6 bars
  static constexpr int BYTES = BARS + 256;                      // 209,152 B <= 232,448 B
};

// 1-wave 4-WG token attention for 4-tile lengths (193..208, e.g. L=200): 80 CTAs = 1 CTA/SM on 132 SMs,
// half the K/V traffic vs R=2 (160 CTAs), all 4 tiles + Q + G resident simultaneously with zero mid-kernel
// __syncthreads() and full QK(t+1)/PV(t) pipelining (512 thr -> REG128 budget).
template <bool E8, bool PV_HACC = false, bool APPROX = false>
__global__ void __launch_bounds__(512, 1) tok90R4OneWaveK(const __grid_constant__ R2TailParams p)
#if LF_OWN(2)
{
#if LF_FL90
  using L = LayR4W;
  constexpr int R = L::R, Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 4;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n, h = (int)blockIdx.x, row = (int)blockIdx.y;
  const int q0 = wg * BQ;
  const bool bPre = p.biasPre;

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);

  auto issueFullKV = [&](int t, bool needBias) {
    const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
    if (needBias) {
      barExpect(full + t, (uint32_t)L::STAGE_TX);
      tma3(st,              &p.mb, full + t, t * BK, 0,      h);
      tma3(st + BIAS_B,     &p.mb, full + t, t * BK, BQ,     h);
      tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, 2 * BQ, h);
      tma3(st + 3 * BIAS_B, &p.mb, full + t, t * BK, 3 * BQ, h);
    }
    tma3(st + R * BIAS_B,           &p.mq48, full + t, Wd + h * D,     t * BK, row);
    tma3(st + R * BIAS_B + KV_B128, &p.mq48, full + t, 2 * Wd + h * D, t * BK, row);
  };
  auto issueTailKV = [&](bool needBias) {
    const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
    if (needBias) {
      barExpect(full + 3, (uint32_t)L::TAIL_STAGE_TX);
      tma3(stT,                 &p.mbT, full + 3, 3 * BK, 0,      h);
      tma3(stT + L::BIAS_T,     &p.mbT, full + 3, 3 * BK, BQ,     h);
      tma3(stT + 2 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 2 * BQ, h);
      tma3(stT + 3 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 3 * BQ, h);
    }
    tma3(stT + R * L::BIAS_T,           &p.mq48T, full + 3, Wd + h * D,     3 * BK, row);
    tma3(stT + R * L::BIAS_T + KV_T128, &p.mq48T, full + 3, 2 * Wd + h * D, 3 * BK, row);
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq48), "l"(&p.mbT), "l"(&p.mq48T));
#pragma unroll
    for (int t = 0; t < 4; ++t) barInit(full + t, 1);
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
        barExpect(full + t, (uint32_t)L::STAGE_TX);
        tma3(st,              &p.mb, full + t, t * BK, 0,      h);
        tma3(st + BIAS_B,     &p.mb, full + t, t * BK, BQ,     h);
        tma3(st + 2 * BIAS_B, &p.mb, full + t, t * BK, 2 * BQ, h);
        tma3(st + 3 * BIAS_B, &p.mb, full + t, t * BK, 3 * BQ, h);
      }
      const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
      barExpect(full + 3, (uint32_t)L::TAIL_STAGE_TX);
      tma3(stT,                 &p.mbT, full + 3, 3 * BK, 0,      h);
      tma3(stT + L::BIAS_T,     &p.mbT, full + 3, 3 * BK, BQ,     h);
      tma3(stT + 2 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 2 * BQ, h);
      tma3(stT + 3 * L::BIAS_T, &p.mbT, full + 3, 3 * BK, 3 * BQ, h);
    }
  }
  if constexpr (PV_HACC && APPROX) {
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      uint32_t* vp = reinterpret_cast<uint32_t*>(smem + t * L::STAGE + R * BIAS_B + KV_B128);
      for (int i = tid; i < KV_B128 / 4; i += L::THREADS) vp[i] = 0x18001800u;
    }
    uint32_t* vt = reinterpret_cast<uint32_t*>(smem + L::OFF_T3 + R * L::BIAS_T + KV_T128);
    for (int i = tid; i < KV_T128 / 4; i += L::THREADS) vt[i] = 0x18001800u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0) {
    barExpect(qFull, (uint32_t)(R * KV_B));
#pragma unroll
    for (int r = 0; r < 4; ++r)
      tma3(su(smem) + L::QGS + r * KV_B, &p.mg, qFull, h * D, r * BQ, row);
    issueFullKV(0, !bPre);
    issueFullKV(1, !bPre);
    issueFullKV(2, !bPre);
    issueTailKV(!bPre);
    barExpect(gFull, (uint32_t)(R * KV_B));
#pragma unroll
    for (int r = 0; r < 4; ++r)
      tma3(su(smem) + L::GGS + r * KV_B, &p.mg, gFull, 3 * Wd + h * D, r * BQ, row);
  }

  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }

  constexpr bool MAT_L = PV_HACC && APPROX;
  TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0x05f405f4u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t bS = st + wg * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + R * (compactT ? L::BIAS_T : BIAS_B);
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk = desc128Tok(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk); mmaSTail(S, qa[1], dk + 2ull); mmaSTail(S, qa[2], dk + 4ull);
    } else {
      mmaS(S, qa[0], dk); mmaS(S, qa[1], dk + 2ull); mmaS(S, qa[2], dk + 4ull);
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, auto firstTag) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr int FIRST_M = decltype(firstTag)::value;
    fenceR(S);
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t vS = st + R * (compactT ? L::BIAS_T : BIAS_B) + (compactT ? KV_T128 : KV_B128);
    [[maybe_unused]] float p0, p1;
    [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
    const uint64_t dv128 = desc128Tok(vS);
    const __half2 hn0 = __low2half2(peaks), hn1 = __high2half2(peaks);
    const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (APPROX && PV_HACC) {
          z[j] = ex2h2TokFold05f4(z[j], j & 1 ? bf1 : bf0);
        } else {
          const uint32_t d = asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0));
          z[j] = PV_HACC ? tokExp<APPROX>(d) : tokShortExp<APPROX>(d);
        }
      }
      if constexpr (!MAT_L) {
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      }
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      acc.mma128(z, dv128 + (uint64_t)(kk * 128));
    }
    wgCommit();
    if constexpr (!MAT_L) {
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else {
        float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    }
  };

  const uint32_t st0 = su(smem);
  const uint32_t st1 = st0 + (uint32_t)L::STAGE;
  const uint32_t st2 = st0 + (uint32_t)(2 * L::STAGE);
  const uint32_t st3 = st0 + (uint32_t)L::OFF_T3;

  // Tile 0 QK -> overlapped PV0 + QK1 -> overlapped PV1 + QK2 -> overlapped PV2 + QK3 -> PV3 + Gate load!
  uint32_t S0[16], S1[16];
  barWait(full + 0, 0);
  loadAndQK(S0, st0, 0);
  wgWait0();
  softmaxAndScale(S0, std::integral_constant<int, 1>{});

  issuePVAndSumL(S0, st0);
  barWait(full + 1, 0);
  loadAndQK(S1, st1, 1);
  wgWait0();
  acc.fence();
  softmaxAndScale(S1, std::integral_constant<int, 0>{});

  issuePVAndSumL(S1, st1);
  barWait(full + 2, 0);
  loadAndQK(S0, st2, 2);
  wgWait0();
  acc.fence();
  softmaxAndScale(S0, std::integral_constant<int, 0>{});

  issuePVAndSumL(S0, st2);
  barWait(full + 3, 0);
  uint32_t S3[4];
  loadAndQK(S3, st3, 3);
  wgWait0();
  acc.fence();
  softmaxAndScale(S3, std::integral_constant<int, 0>{});

  issuePVAndSumL(S3, st3);
  if constexpr (!MAT_L) {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  }
  barWait(gFull, 0);
  const uint32_t gSu = su(smem) + (uint32_t)(L::GGS + wg * KV_B);
  uint32_t ga[6], gb[6];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
  }
  wgWait0();
  acc.fence();
  const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
  acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
  if constexpr (MAT_L) acc.extractL(l0, l1);
  tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float outSc = (!MAT_L && APPROX && PV_HACC) ? (E8 ? p.e8 * 512.f : 512.f) : (E8 ? p.e8 : 1.f);
  const float inv0 = outSc / l0, inv1 = outSc / l1;
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::GGS + wg * KV_B) + (size_t)warp * 16 * D;
  uint32_t outBad = 0u;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = h1;
    }
  }
  tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}
#else
;
#endif

#ifndef LF_TOK_L112_FULL
#define LF_TOK_L112_FULL 1
#endif
// (FT: the fourth key tile whole, 209-256 tokens - WARP's #824. Its stage is 49,152 B like the others, which leaves no room for a gate
// beside the queries: the gate loads into the queries' place once every warp group has read them)
template <bool FT = false> struct LayL112T {
  static constexpr int R = 3, THREADS = R * 128;
  static constexpr int PL32_T = 16 * 32 * 2, KV_T = 16 * D * 2, BIAS_T = BQ * 16 * 2;
  static constexpr int STAGE = 2 * BIAS_B + 4 * KV_B128;        // 49,152 B SMEM (2 bias + 2 sample K/V SW128)
  static constexpr int STAGE_TX = 2 * BIAS_B + 4 * KV_B;        // 40,960 B TMA payload
  static constexpr int STAGE_2_TX = 2 * BIAS_B + 2 * KV_B;      // 28,672 B TMA payload (2-WG CTA b==6)
  static constexpr int TAIL_STAGE = FT ? STAGE : 2 * BIAS_T + 4 * KV_T128;   // 12,288 B SMEM
  static constexpr int TAIL_STAGE_TX = 2 * BIAS_T + 4 * KV_T;   // 10,240 B TMA payload
  static constexpr int TAIL_STAGE_2_TX = 2 * BIAS_T + 2 * KV_T; //  7,168 B TMA payload
  static constexpr int OFF_T3 = 3 * STAGE;                      // 147,456 B
  static constexpr int QGS = OFF_T3 + TAIL_STAGE;               // 159,744 B: Q (3 * 6144 = 18,432 B)
  static constexpr int GGS = FT ? QGS : QGS + R * KV_B;         // 178,176 B: G (3 * 6144 = 18,432 B)
  static constexpr int BARS = GGS + R * KV_B;                   // 196,608 B: 4 full + qFull + gFull = 6 bars
  static constexpr int BYTES = BARS + 256;                      // 196,864 B <= 232,448 B; FT: 215,296
};
using LayL112 = LayL112T<false>;

// 112-CTA L-shape 3-WG token attention for 4-tile lengths (193..208, e.g. L=200) with 5 samples x 16 heads:
// 7 CTAs/head x 16 heads = 112 CTAs (98.2% of 114 SMs, vs 80 CTAs in tok90R4OneWaveK).
// Six 3-WG L-shaped CTAs share both bias and K/V across (sA,qA), (sB,qA), (sA,qB); seventh 2-WG CTA covers (4,1),(4,2).
template <bool E8, bool PV_HACC = false, bool APPROX = false, bool FT = false>
__global__ void __launch_bounds__(384, 1) tok90L112K(const __grid_constant__ R2TailParams p)
#if LF_OWN(5)
{
#if LF_FL90
  using L = LayL112T<FT>;
  constexpr int Wd = 16 * D;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 4;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n;
  const int h = (int)blockIdx.x / 7, b = (int)blockIdx.x - h * 7;
  const bool isTwo = (b == 6);
  const int sA = (int)((0x04332200u >> (4 * b)) & 7u);
  const int sB = (int)((0x04441111u >> (4 * b)) & 7u);
  const int qA = (int)((0x01303120u >> (4 * b)) & 3u);
  const int qB = (int)((0x02212031u >> (4 * b)) & 3u);
  const int bSlot = (wg == 0) ? 0 : (wg == 2 ? 1 : (isTwo ? 1 : 0));
  const int kvSlot = (wg == 1 && !isTwo) ? 1 : 0;
  const int row = kvSlot ? sB : sA;
  const int q0 = (bSlot ? qB : qA) * BQ;
  const bool bPre = p.biasPre;

  float2 qbb[6];
#pragma unroll
  for (int i = 0; i < 6; ++i)
    qbb[i] = p.qBias ? __ldg(reinterpret_cast<const float2*>(p.qBias + h * D + tig * 2) + i * 4) : make_float2(0.f, 0.f);

  auto issueFullKV = [&](int t, bool needBias) {
    const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
    if (needBias) {
      barExpect(full + t, (uint32_t)(isTwo ? L::STAGE_2_TX : L::STAGE_TX));
      tma3(st,          &p.mb, full + t, t * BK, qA * BQ, h);
      tma3(st + BIAS_B, &p.mb, full + t, t * BK, qB * BQ, h);
    }
    const uint32_t kv0 = st + 2 * BIAS_B;
    tma3(kv0,           &p.mq48, full + t, Wd + h * D,     t * BK, sA);
    tma3(kv0 + KV_B128, &p.mq48, full + t, 2 * Wd + h * D, t * BK, sA);
    if (!isTwo) {
      const uint32_t kv1 = kv0 + 2 * KV_B128;
      tma3(kv1,           &p.mq48, full + t, Wd + h * D,     t * BK, sB);
      tma3(kv1 + KV_B128, &p.mq48, full + t, 2 * Wd + h * D, t * BK, sB);
    }
  };
  auto issueTailKV = [&](bool needBias) {
    if constexpr (FT) { issueFullKV(3, needBias); return; }      // (the maps clip at n: keys past it arrive as zeros, masked below)
    const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
    if (needBias) {
      barExpect(full + 3, (uint32_t)(isTwo ? L::TAIL_STAGE_2_TX : L::TAIL_STAGE_TX));
      tma3(stT,             &p.mbT, full + 3, 3 * BK, qA * BQ, h);
      tma3(stT + L::BIAS_T, &p.mbT, full + 3, 3 * BK, qB * BQ, h);
    }
    const uint32_t kv0 = stT + 2 * L::BIAS_T;
    tma3(kv0,           &p.mq48T, full + 3, Wd + h * D,     3 * BK, sA);
    tma3(kv0 + KV_T128, &p.mq48T, full + 3, 2 * Wd + h * D, 3 * BK, sA);
    if (!isTwo) {
      const uint32_t kv1 = kv0 + 2 * KV_T128;
      tma3(kv1,           &p.mq48T, full + 3, Wd + h * D,     3 * BK, sB);
      tma3(kv1 + KV_T128, &p.mq48T, full + 3, 2 * Wd + h * D, 3 * BK, sB);
    }
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mq48), "l"(&p.mbT), "l"(&p.mq48T));
#pragma unroll
    for (int t = 0; t < 4; ++t) barInit(full + t, 1);
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < (FT ? 4 : 3); ++t) {
        const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
        barExpect(full + t, (uint32_t)(isTwo ? L::STAGE_2_TX : L::STAGE_TX));
        tma3(st,          &p.mb, full + t, t * BK, qA * BQ, h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, qB * BQ, h);
      }
      if constexpr (!FT) {
        const uint32_t stT = su(smem) + (uint32_t)L::OFF_T3;
        barExpect(full + 3, (uint32_t)(isTwo ? L::TAIL_STAGE_2_TX : L::TAIL_STAGE_TX));
        tma3(stT,             &p.mbT, full + 3, 3 * BK, qA * BQ, h);
        tma3(stT + L::BIAS_T, &p.mbT, full + 3, 3 * BK, qB * BQ, h);
      }
    }
  }
  if constexpr (PV_HACC && APPROX) {
#pragma unroll
    for (int t = 0; t < (FT ? 4 : 3); ++t) {
      uint32_t* v0 = reinterpret_cast<uint32_t*>(smem + t * L::STAGE + 2 * BIAS_B + KV_B128);
      uint32_t* v1 = reinterpret_cast<uint32_t*>(smem + t * L::STAGE + 2 * BIAS_B + 3 * KV_B128);
      for (int i = tid; i < KV_B128 / 4; i += L::THREADS) { v0[i] = 0x18001800u; v1[i] = 0x18001800u; }
    }
    if constexpr (!FT) {
    uint32_t* vt0 = reinterpret_cast<uint32_t*>(smem + L::OFF_T3 + 2 * L::BIAS_T + KV_T128);
    uint32_t* vt1 = reinterpret_cast<uint32_t*>(smem + L::OFF_T3 + 2 * L::BIAS_T + 3 * KV_T128);
    for (int i = tid; i < KV_T128 / 4; i += L::THREADS) { vt0[i] = 0x18001800u; vt1[i] = 0x18001800u; }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  auto issueGate = [&]() {
    barExpect(gFull, (uint32_t)((isTwo ? 2 : 3) * KV_B));
    tma3(su(smem) + L::GGS, &p.mg, gFull, 3 * Wd + h * D, qA * BQ, sA);
    if (isTwo) {
      tma3(su(smem) + L::GGS + KV_B, &p.mg, gFull, 3 * Wd + h * D, qB * BQ, sA);
    } else {
      tma3(su(smem) + L::GGS + KV_B,     &p.mg, gFull, 3 * Wd + h * D, qA * BQ, sB);
      tma3(su(smem) + L::GGS + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, qB * BQ, sA);
    }
  };
  __syncthreads();
  if (isTwo && wg == 2) return;
  PDL_WAIT(); PDL_TRIGGER();
  if (tid == 0) {
    barExpect(qFull, (uint32_t)((isTwo ? 2 : 3) * KV_B));
    tma3(su(smem) + L::QGS, &p.mg, qFull, h * D, qA * BQ, sA);
    if (isTwo) {
      tma3(su(smem) + L::QGS + KV_B, &p.mg, qFull, h * D, qB * BQ, sA);
    } else {
      tma3(su(smem) + L::QGS + KV_B,     &p.mg, qFull, h * D, qA * BQ, sB);
      tma3(su(smem) + L::QGS + 2 * KV_B, &p.mg, qFull, h * D, qB * BQ, sA);
    }
    issueFullKV(0, !bPre);
    issueFullKV(1, !bPre);
    issueFullKV(2, !bPre);
    issueTailKV(!bPre);
    if constexpr (!FT) issueGate();
  }

  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  barWait(qFull, 0);
  const uint32_t qSu = su(smem) + (uint32_t)(L::QGS + wg * KV_B);
  uint32_t qa[3][4];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, qSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    const float2 qb0 = qbb[2 * ks], qb1 = qbb[2 * ks + 1];
    auto sc2 = [&](uint32_t raw, float2 qb) -> uint32_t {
      const float2 f = __half22float2(asH2(raw));
      return pack2((f.x + qb.x) * qs, (f.y + qb.y) * qs);
    };
    qa[ks][0] = sc2(r4[0], qb0); qa[ks][1] = sc2(r4[1], qb0);
    qa[ks][2] = sc2(r4[2], qb1); qa[ks][3] = sc2(r4[3], qb1);
  }

  if constexpr (FT) {      // (every warp group has its queries in registers: their place takes the gate)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 0, %0;\n" :: "r"(isTwo ? 256 : 384) : "memory");
    if (tid == 0) issueGate();
  }

  constexpr bool MAT_L = PV_HACC && APPROX;
  TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0x05f405f4u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t bS = st + (uint32_t)bSlot * (compactT ? L::BIAS_T : BIAS_B);
    const uint32_t kS = st + 2u * (compactT ? L::BIAS_T : BIAS_B) + (uint32_t)kvSlot * 2u * (compactT ? KV_T128 : KV_B128);
    if constexpr (compactT) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 32 + (((bkb ^ ((brow >> 2) & 1))) << 4));
      S[0] = r4[0]; S[1] = r4[1]; S[2] = r4[2]; S[3] = r4[3];
    } else {
#pragma unroll
      for (int nb = 0; nb < keys / 8; nb += 2) {
        uint32_t r4[4];
        ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
        S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
      }
    }
    if constexpr (keys < BK || FT) if (keys < BK || t == 3) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk = desc128Tok(kS);
    if constexpr (keys == 16) {
      mmaSTail(S, qa[0], dk); mmaSTail(S, qa[1], dk + 2ull); mmaSTail(S, qa[2], dk + 4ull);
    } else {
      mmaS(S, qa[0], dk); mmaS(S, qa[1], dk + 2ull); mmaS(S, qa[2], dk + 4ull);
    }
    wgCommit();
  };
  auto softmaxAndScale = [&](auto& S, auto firstTag) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr int FIRST_M = decltype(firstTag)::value;
    fenceR(S);
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
  };
  auto issuePVAndSumL = [&](auto& S, uint32_t st) {
    constexpr int keys = sizeof(S) / sizeof(uint32_t) * 4;
    constexpr bool compactT = (keys == 16);
    const uint32_t vS = st + 2u * (compactT ? L::BIAS_T : BIAS_B) + (uint32_t)(2 * kvSlot + 1) * (compactT ? KV_T128 : KV_B128);
    [[maybe_unused]] float p0, p1;
    [[maybe_unused]] __half2 a[keys / 16], b2[keys / 16];
    const uint64_t dv128 = desc128Tok(vS);
    const __half2 hn0 = __low2half2(peaks), hn1 = __high2half2(peaks);
    const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      auto z = S + kk * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if constexpr (APPROX && PV_HACC) {
          z[j] = ex2h2TokFold05f4(z[j], j & 1 ? bf1 : bf0);
        } else {
          const uint32_t d = asU32(__hsub2(asH2(z[j]), j & 1 ? hn1 : hn0));
          z[j] = PV_HACC ? tokExp<APPROX>(d) : tokShortExp<APPROX>(d);
        }
      }
      if constexpr (!MAT_L) {
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b2[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      }
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      acc.mma128(z, dv128 + (uint64_t)(kk * 128));
    }
    wgCommit();
    if constexpr (!MAT_L) {
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b2[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else {
        float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        float2 fb0 = __half22float2(__hadd2(b2[0], b2[1])), fb1 = __half22float2(__hadd2(b2[2], b2[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    }
  };

  const uint32_t st0 = su(smem);
  const uint32_t st1 = st0 + (uint32_t)L::STAGE;
  const uint32_t st2 = st0 + (uint32_t)(2 * L::STAGE);
  const uint32_t st3 = st0 + (uint32_t)L::OFF_T3;

  uint32_t S0[16], S1[16];
  barWait(full + 0, 0);
  loadAndQK(S0, st0, 0);
  wgWait0();
  softmaxAndScale(S0, std::integral_constant<int, 1>{});

  issuePVAndSumL(S0, st0);
  barWait(full + 1, 0);
  loadAndQK(S1, st1, 1);
  wgWait0();
  acc.fence();
  softmaxAndScale(S1, std::integral_constant<int, 0>{});

  issuePVAndSumL(S1, st1);
  barWait(full + 2, 0);
  loadAndQK(S0, st2, 2);
  wgWait0();
  acc.fence();
  softmaxAndScale(S0, std::integral_constant<int, 0>{});

  issuePVAndSumL(S0, st2);
  barWait(full + 3, 0);
  uint32_t S3[FT ? 16 : 4];
  loadAndQK(S3, st3, 3);
  wgWait0();
  acc.fence();
  softmaxAndScale(S3, std::integral_constant<int, 0>{});

  issuePVAndSumL(S3, st3);
  if constexpr (!MAT_L) {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  }
  barWait(gFull, 0);
  const uint32_t gSu = su(smem) + (uint32_t)(L::GGS + wg * KV_B);
  uint32_t ga[6], gb[6];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    uint32_t r4[4];
    ldsm4x(r4, gSu + (uint32_t)(brow * 96 + 32 * ks + 16 * bkb));
    ga[2 * ks] = r4[0]; gb[2 * ks] = r4[1]; ga[2 * ks + 1] = r4[2]; gb[2 * ks + 1] = r4[3];
  }
  wgWait0();
  acc.fence();
  const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
  acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
  if constexpr (MAT_L) acc.extractL(l0, l1);
  tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float outSc = (!MAT_L && APPROX && PV_HACC) ? (E8 ? p.e8 * 512.f : 512.f) : (E8 ? p.e8 : 1.f);
  const float inv0 = outSc / l0, inv1 = outSc / l1;
  __syncwarp();
  half* Ys = reinterpret_cast<half*>(smem + L::GGS + wg * KV_B) + (size_t)warp * 16 * D;
  uint32_t outBad = 0u;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(asH2(ga[et])), b2 = __half22float2(asH2(gb[et]));
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b2.x), op3 * inv1 * sg(b2.y));
    } else {
      const int ex = e ^ ((g & 4) << 1);
      const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b2.x), op3 * inv1 * sg(b2.y));
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + ex) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + ex) = h1;
    }
  }
  tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + (c ^ ((r & 4) << 1)));
    }
  }
#endif
}
#else
;
#endif

template <bool E8, bool HA, bool AP, bool FT> struct KL112 { static auto k() { return tok90L112K<E8, HA, AP, FT>; } };
TOK90_HOT_DECLARE(TOK90_HOT_L112)
#if !defined(LF_TOK90_SPLIT_VT8) && !defined(LF_TOK90_SPLIT_E8) && !defined(LF_TOK90_HOT_UNIT)
inline void runR4OneWave(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias, int sms) {
  // Only run()'s five-row, sixteen-head path (at least 114 SMs) calls this.
  // Use its SM count for the 112-block grid instead of caching a second one.
  if (rows != 5 || heads != 16 || sms < heads * 7) {
    fprintf(stderr, "tok90: no L112 form for rows=%zu heads=%d sms=%d\n", rows, heads, sms);
    lfExit(1);
  }
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  R2TailParams pt{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  pt.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  pt.mq    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  pt.mq48  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
  pt.mg    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  pt.mb    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  pt.mq48T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
  pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
  pt.out = out; pt.qBias = qBias; pt.outRowStride = (size_t)n * W; pt.outPosStride = W;
  pt.n = n; pt.heads = heads; pt.rows = (int)rows; pt.scale = scale; pt.e8 = TOK90_E8; pt.approx = tokApproxOn(); TOK90_RAN = true;
  static const bool tokPvHaccEnv = true;
  static const bool r4HaccEnv = true;
#if defined(LF_TOK90_TU)
  const bool usePvHacc = tokPvHaccEnv && r4HaccEnv && TOK90_ALLOW_HACC;
  pt.pvOvf = (usePvHacc || pt.approx) ? TOK90_PVOVF : nullptr;
#elif defined(LF_EF2_BUILD)
  const bool usePvHacc = false;
  pt.pvOvf = tokShortOvfPtr(pt.approx);
#else
  const bool usePvHacc = tokPvHaccEnv && r4HaccEnv && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  pt.pvOvf = tokShortOvfPtr(usePvHacc || pt.approx);
#endif
  pt.splitRel = false;
  static const bool biasPre = true;
  pt.biasPre = biasPre && TOK90_BIASPRE;
  auto go = [&](auto e8Tag, auto haTag, auto apTag) {
    constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haTag)::value, AP = decltype(apTag)::value;
    if (n > 208) {
      static_assert(LayL112T<true>::BYTES <= 232448, "tok90L112K shared memory, the last key tile whole");
      tokLaunchForm<KL112<E8, HA, AP, true>>(dim3((unsigned)(heads * 7), 1u, 1u), dim3(LayL112::THREADS),
                                             (size_t)LayL112T<true>::BYTES, pt, TOK90_STREAM_PDL);
      return;
    }
    static_assert(LayL112::BYTES <= 232448, "tok90L112K shared memory");
    tokLaunchForm<KL112<E8, HA, AP, false>>(dim3((unsigned)(heads * 7), 1u, 1u), dim3(LayL112::THREADS),
                                            (size_t)LayL112::BYTES, pt, TOK90_STREAM_PDL);
  };
  const bool useApH = usePvHacc && pt.approx && TOK90_V512;
  const bool useApF = !usePvHacc && tokApprox04f4();
  if (pt.e8 > 0.f) {
    if (useApH)         go(std::true_type{}, std::true_type{},  std::true_type{});
    else if (usePvHacc) go(std::true_type{}, std::true_type{},  std::false_type{});
    else if (useApF)    go(std::true_type{}, std::false_type{}, std::true_type{});
    else                go(std::true_type{}, std::false_type{}, std::false_type{});
  } else {
    if (useApH)         go(std::false_type{}, std::true_type{},  std::true_type{});
    else if (usePvHacc) go(std::false_type{}, std::true_type{},  std::false_type{});
    else if (useApF)    go(std::false_type{}, std::false_type{}, std::true_type{});
    else                go(std::false_type{}, std::false_type{}, std::false_type{});
  }
}
#endif

template <int NST, bool SWZ>
inline void runR2Single(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR2S<NST>;
  static_assert(L::BYTES * 2 <= 232448, "tok90R2Single shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = tokApprox04f4(); TOK90_RAN = true;
  p.pvOvf = tokShortOvfPtr(p.approx);
  p.splitRel = false;
  static const bool biasPre = true;
  p.biasPre = biasPre && TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + 1) / 2;
  p.items = (int)((size_t)QGN * heads * rows);
  const dim3 grid = SWZ ? dim3((unsigned)heads, (unsigned)rows, (unsigned)QGN)
                        : dim3((unsigned)QGN, (unsigned)heads, (unsigned)rows);
  auto launch = [&](auto e8Tag, auto apTag) {
    constexpr bool E8 = decltype(e8Tag)::value, AP = decltype(apTag)::value;
    auto go = [&](auto tail) {
      constexpr bool SK = decltype(tail)::value;
      if constexpr (NST == 2 && !SWZ && SK) {
        static constexpr bool r2t = true;
        if constexpr (r2t) {
          using LT = LayR2S<2, true>;
          static_assert(LT::BYTES * 2 <= 167936 - 2048, "tok90R2SingleK TAIL_SLOT fits 2 CTAs in 164 KiB");
          R2TailParams pt{};
          static_cast<Params&>(pt) = p;
          pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
          pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
          pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
          auto kt = tok90R2SingleK<NST, E8, true, SWZ, R2TailParams, AP>;
          static LF_TLS bool readyT = false;
          if (!readyT) { CK(cudaFuncSetAttribute(kt, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT::BYTES)); readyT = true; }
          pdlLaunch(kt, grid, dim3(LT::THREADS), (size_t)LT::BYTES, pt);
          return;
        }
      }
      if constexpr (!(NST == 2 && !SWZ && SK)) {
        auto kernel = tok90R2SingleK<NST, E8, SK, SWZ, Params, AP>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
        pdlLaunch(kernel, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
      }
    };
    if (n >= 128 && (n - 1) % BK < 16) go(std::true_type{});
    else go(std::false_type{});
  };
  auto goE8 = [&](auto e8Tag) {
    if (p.approx) launch(e8Tag, std::true_type{});
    else          launch(e8Tag, std::false_type{});
  };
  if constexpr (SWZ) {
    // run() picks two stages for E8, three for half. The unswizzled path uses both.
    static_assert(NST == 2 || NST == 3, "tok90: unexpected swizzled stage count");
    if ((p.e8 > 0.f) != (NST == 2)) {
      fprintf(stderr, "tok90: no swizzled R2 form for NST=%d e8=%g\n", NST, (double)p.e8);
      lfExit(1);
    }
    goE8(std::bool_constant<NST == 2>{});
  } else if (p.e8 > 0.f) goE8(std::true_type{});
  else                   goE8(std::false_type{});
}

template <int R, int NST, int MB, bool QKV = false>
void runR(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  if (TOK90_BIAS_E8) {
    fprintf(stderr, "tok90: E4M3 bias reached runR (n=%d qkv=%d)\n", n, (int)QKV);
    lfExit(1);
  }
  constexpr bool SINGLE = MB >= 3;
  using L = Lay<R, NST, QKV, SINGLE>;
  static_assert(L::BYTES * MB <= 232448, "tok90 shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  Params p;
  const uint64_t pitch = (QKV ? 3 : 4) * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb = TOK90_BIAS_E8
    ? tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
              { (uint64_t)stride, (uint64_t)n * stride }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n))
    : tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
              { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = tokApproxOn(); TOK90_RAN = true;
  // (GH200 261: 8-bit diffusion -2.0 ms, 16-bit +0.75 - the e4m3 form only by default; 2: both, 0: neither)
  static const int splitRel = 1;
  p.splitRel = splitRel >= 2 || (splitRel == 1 && TOK90_E8 > 0.f);
  static const bool biasPre = true;
  p.biasPre = biasPre && TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ;
  p.items = (int)((size_t)((QT + R - 1) / R) * heads * rows);
  const unsigned grid = SINGLE ? p.items : std::min(p.items, sms * MB);
  static const bool headOuter = true;
  p.headOuter = headOuter && !SINGLE && rows > 1;
  // (no PIPE form: run() hands five samples at 16 heads to runR3OneWave, runR3Full, runR2Single or run2x2 from 193 tokens on)
  auto launch = [&](auto e8Tag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    auto go = [&](auto tail) {
      auto kernel = tok90K<R, NST, MB, E8, QKV, false, decltype(tail)::value, false>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    if (sms >= 114 && n >= 128 && (n - 1) % BK < 16) go(std::true_type{});
    else go(std::false_type{});
  };
  if constexpr (!QKV && R == 1 && NST == 2 && MB == 4) {
    // In this band run() dispatches E8 to runR2Single before the fallback.
    if (p.e8 > 0.f) { fprintf(stderr, "tok90: E8 reached half-only R1 fallback at n=%d\n", n); lfExit(1); }
    launch(std::false_type{});
  } else if (p.e8 > 0.f) launch(std::true_type{});
  else                   launch(std::false_type{});
}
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
  static constexpr int STAGE = 4 * BIAS_B + 2 * KV_B128;       // 48 KiB SMEM (holds 2 bias+4 KV128 or 4 bias+2 KV128)
  static constexpr int Q_B = 4 * KV_B;                         // 24 KiB (Q, overwritten by G after qRead, then YS at epilogue)
  static constexpr int QGS = NST * STAGE;                      // 192 KiB (196,608 B)
  static constexpr int BARS = QGS + Q_B;                       // 216 KiB (221,184 B)
  static constexpr int BYTES = BARS + 256 + 1024;              // 222,464 B <= 232,448 B
  static constexpr int THREADS = PIPE ? (4 * 128 + 128) : (4 * 128 + 32); // 640 thr (32/112 setmaxnreg) for PIPE, 544 thr otherwise
};
static_assert(Lay2x2<false>::BYTES <= 232448, "tok90_2x2K shared memory");
static_assert(Lay2x2<true>::BYTES <= 232448, "tok90_2x2K PIPE shared memory");

template <bool E8 = false, int LAST_W = 64, bool PEAKS = true, bool DOKK = true, bool PIPE = false, bool EREL = false, bool PV_HACC = false, bool APPROX = false, bool BIAS_E8 = false>
__global__ void __launch_bounds__(Lay2x2<PIPE>::THREADS, 1) tok90_2x2K(const __grid_constant__ Params p)
#if LF_OWN2(2, 7)
{
#if LF_FL90
  using L = Lay2x2<PIPE>;
  constexpr int NST = L::NST;
  constexpr uint32_t BIAS_TX = BIAS_E8 ? 4096u : (uint32_t)BIAS_B;
  static_assert((LAST_W == 0 && PIPE && LF_TOK_TAIL2) || LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_2x2K LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qRead = qFull + 1;
  uint64_t* gFull = qRead + 1;
  uint64_t* qEmpty = gFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, QGN2 = (QT + 1) / 2, QGN4 = (QT + 3) / 4;
  const int QGP = QT / 2;
  const bool has2H = p.pack && ((QT & 3) == 1);
  const int QGQ = p.pack ? (has2H ? (QT / 4) : QGN4) : QGN4;
  const int regPerH = p.pack ? (2 * QGP + QGQ) : (2 * QGN2 + QGN4);
  const int nReg = p.pack ? (p.heads * regPerH) : p.items;
  int pd = (int)blockIdx.x - p.packFirst;
  if (pd < 0) pd += (int)gridDim.x;
  const bool uses4x1 = p.pack && pd < p.heads;
  const int nst = uses4x1 ? 2 : NST;
  const uint32_t stageB = uses4x1 ? (uint32_t)(BIAS_B + 8 * KV_B128) : (uint32_t)L::STAGE; // 72 KiB x 2 = 144 KiB <= 192 KiB
  const uint32_t stageD = stageB >> 4;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 2); barInit(empty + s, 16); }
    barInit(qFull, 1); barInit(qRead, 16); barInit(gFull, 1); barInit(qEmpty, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (PV_HACC && APPROX) {
    const int vFillB = uses4x1 ? (4 * KV_B128) : (2 * KV_B128);
    for (int s = 0; s < nst; ++s) {
      uint32_t* vp = reinterpret_cast<uint32_t*>(smem + (size_t)s * stageB);
      for (int i = tid; i < vFillB / 4; i += L::THREADS) vp[i] = 0x18001800u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();

  if (wg == 4) {
    if constexpr (PIPE) { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); }
    const int pTid = tid & 127;
    if (pTid == 0) {
        if (!p.biasPre) { PDL_WAIT(); }
        uint32_t u = 0, pph = 0, pStOff = 0;
        int ps = 0;
        auto advP = [&]() {
          ++u;
          if (++ps == nst) { ps = 0; pph ^= 1u; pStOff = 0u; }
          else pStOff += stageB;
        };
        for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x) {
          if (item < nReg) {
            const int h = item / regPerH, loc = item - h * regPerH;
            const int pairLim = p.pack ? (2 * QGP) : (2 * QGN2);
            const int qgn2 = p.pack ? QGP : QGN2;
            const bool isQuad = loc >= pairLim;
            if (!isQuad) {
              const int sp = loc / qgn2, qg0 = (loc - sp * qgn2) * 2;
              for (int t = 0; t < tiles; ++t) {
                if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
                const uint32_t st = su(smem) + pStOff;
                barExpect(full + ps, 2 * BIAS_TX);
                tma3(st + 4 * KV_B128,          &p.mb, full + ps, t * BK, (qg0 + 0) * BQ, h);
                tma3(st + 4 * KV_B128 + BIAS_B, &p.mb, full + ps, t * BK, (qg0 + 1) * BQ, h);
                advP();
              }
            } else {
              const int qg0 = (loc - pairLim) * 4;
              const uint32_t bBase = uses4x1 ? (4u * KV_B128) : (2u * KV_B128);
              for (int t = 0; t < tiles; ++t) {
                if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
                const uint32_t st = su(smem) + pStOff;
                barExpect(full + ps, 4 * BIAS_TX);
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + bBase + r * BIAS_B, &p.mb, full + ps, t * BK, (qg0 + r) * BQ, h);
                advP();
              }
            }
          } else if (item < nReg + p.heads) {
            const int h = item - nReg, qtLast = QT - 1;
            for (int t = 0; t < tiles; ++t) {
              if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
              const uint32_t st = su(smem) + pStOff;
              barExpect(full + ps, BIAS_TX);
              tma3(st + 8 * KV_B128, &p.mb, full + ps, t * BK, qtLast * BQ, h);
              advP();
            }
          } else {
            const int h0 = (item - nReg - p.heads) * 2, h1 = h0 + 1, qtLast = QT - 1;
            for (int t = 0; t < tiles; ++t) {
              if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
              const uint32_t st = su(smem) + pStOff;
              barExpect(full + ps, 2 * BIAS_TX);
              tma3(st + 4 * KV_B128,          &p.mb, full + ps, t * BK, qtLast * BQ, h0);
              tma3(st + 4 * KV_B128 + BIAS_B, &p.mb, full + ps, t * BK, qtLast * BQ, h1);
              advP();
            }
          }
        }
      } else if (pTid == 32) {
        PDL_WAIT(); PDL_TRIGGER();
        uint32_t u = 0, pph = 0, pStOff = 0;
        int ps = 0;
        auto advP = [&]() {
          ++u;
          if (++ps == nst) { ps = 0; pph ^= 1u; pStOff = 0u; }
          else pStOff += stageB;
        };
        for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x) {
          if (item < nReg) {
            const int h = item / regPerH, loc = item - h * regPerH;
            const int pairLim = p.pack ? (2 * QGP) : (2 * QGN2);
            const int qgn2 = p.pack ? QGP : QGN2;
            const bool isQuad = loc >= pairLim;
            if (!isQuad) {
              const int sp = loc / qgn2;
              const int r0 = sp * 2, r1 = r0 + 1;
              for (int t = 0; t < tiles; ++t) {
                if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
                const uint32_t st = su(smem) + pStOff;
                barExpect(full + ps, 4 * KV_B);
                tma3(st + 0 * KV_B128, &p.mq48, full + ps, 2 * Wd + h * D, t * BK, r0);
                tma3(st + 1 * KV_B128, &p.mq48, full + ps, 2 * Wd + h * D, t * BK, r1);
                tma3(st + 2 * KV_B128, &p.mq48, full + ps, Wd + h * D,     t * BK, r0);
                tma3(st + 3 * KV_B128, &p.mq48, full + ps, Wd + h * D,     t * BK, r1);
                advP();
              }
            } else {
              for (int t = 0; t < tiles; ++t) {
                if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
                const uint32_t st = su(smem) + pStOff;
                barExpect(full + ps, 2 * KV_B);
                tma3(st + 0 * KV_B128, &p.mq48, full + ps, 2 * Wd + h * D, t * BK, 4);
                tma3(st + 1 * KV_B128, &p.mq48, full + ps, Wd + h * D,     t * BK, 4);
                advP();
              }
            }
          } else if (item < nReg + p.heads) {
            const int h = item - nReg;
            for (int t = 0; t < tiles; ++t) {
              if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
              const uint32_t st = su(smem) + pStOff;
              barExpect(full + ps, 8 * KV_B);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                tma3(st + r * KV_B128,       &p.mq48, full + ps, 2 * Wd + h * D, t * BK, r);
                tma3(st + (4 + r) * KV_B128, &p.mq48, full + ps, Wd + h * D,     t * BK, r);
              }
              advP();
            }
          } else {
            const int h0 = (item - nReg - p.heads) * 2, h1 = h0 + 1;
            for (int t = 0; t < tiles; ++t) {
              if (u >= (uint32_t)nst) barWait(empty + ps, pph ^ 1u);
              const uint32_t st = su(smem) + pStOff;
              barExpect(full + ps, 4 * KV_B);
              tma3(st + 0 * KV_B128, &p.mq48, full + ps, 2 * Wd + h0 * D, t * BK, 4);
              tma3(st + 1 * KV_B128, &p.mq48, full + ps, 2 * Wd + h1 * D, t * BK, 4);
              tma3(st + 2 * KV_B128, &p.mq48, full + ps, Wd + h0 * D,     t * BK, 4);
              tma3(st + 3 * KV_B128, &p.mq48, full + ps, Wd + h1 * D,     t * BK, 4);
              advP();
            }
          }
        }
      } else if (pTid == 64) {
        PDL_WAIT();
        uint32_t k = 0;
        const uint32_t qg = su(smem) + L::QGS;
        for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
          if (k > 0) barWait(qEmpty, (k - 1) & 1);
          if (item < nReg) {
            const int h = item / regPerH, loc = item - h * regPerH;
            const int pairLim = p.pack ? (2 * QGP) : (2 * QGN2);
            const int qgn2 = p.pack ? QGP : QGN2;
            const bool isQuad = loc >= pairLim;
            barExpect(qFull, L::Q_B);
            if (!isQuad) {
              const int sp = loc / qgn2, qg0 = (loc - sp * qgn2) * 2;
              const int r0 = sp * 2, r1 = r0 + 1;
              tma3(qg + 0 * KV_B, &p.mg, qFull, h * D, (qg0 + 0) * BQ, r0);
              tma3(qg + 1 * KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, r0);
              tma3(qg + 2 * KV_B, &p.mg, qFull, h * D, (qg0 + 0) * BQ, r1);
              tma3(qg + 3 * KV_B, &p.mg, qFull, h * D, (qg0 + 1) * BQ, r1);
              barWait(qRead, k & 1);
              barExpect(gFull, L::Q_B);
              tma3(qg + 0 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qg0 + 0) * BQ, r0);
              tma3(qg + 1 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qg0 + 1) * BQ, r0);
              tma3(qg + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qg0 + 0) * BQ, r1);
              tma3(qg + 3 * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qg0 + 1) * BQ, r1);
            } else {
              const int qg0 = (loc - pairLim) * 4;
#pragma unroll
              for (int r = 0; r < 4; ++r) tma3(qg + r * KV_B, &p.mg, qFull, h * D, (qg0 + r) * BQ, 4);
              barWait(qRead, k & 1);
              barExpect(gFull, L::Q_B);
#pragma unroll
              for (int r = 0; r < 4; ++r) tma3(qg + r * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qg0 + r) * BQ, 4);
            }
          } else if (item < nReg + p.heads) {
            const int h = item - nReg, qtLast = QT - 1;
            barExpect(qFull, L::Q_B);
#pragma unroll
            for (int r = 0; r < 4; ++r) tma3(qg + r * KV_B, &p.mg, qFull, h * D, qtLast * BQ, r);
            barWait(qRead, k & 1);
            barExpect(gFull, L::Q_B);
#pragma unroll
            for (int r = 0; r < 4; ++r) tma3(qg + r * KV_B, &p.mg, gFull, 3 * Wd + h * D, qtLast * BQ, r);
          } else {
            const int h0 = (item - nReg - p.heads) * 2, h1 = h0 + 1, qtLast = QT - 1;
            barExpect(qFull, 2 * KV_B);
            tma3(qg + 0 * KV_B, &p.mg, qFull, h0 * D, qtLast * BQ, 4);
            tma3(qg + 1 * KV_B, &p.mg, qFull, h1 * D, qtLast * BQ, 4);
            barWait(qRead, k & 1);
            barExpect(gFull, 2 * KV_B);
            tma3(qg + 0 * KV_B, &p.mg, gFull, 3 * Wd + h0 * D, qtLast * BQ, 4);
            tma3(qg + 1 * KV_B, &p.mg, gFull, 3 * Wd + h1 * D, qtLast * BQ, 4);
          }
        }
      }
    return;
  }

  if constexpr (PIPE) { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }
  PDL_WAIT();
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  half* Ys = reinterpret_cast<half*>(smem + L::QGS) + (size_t)(wg * 4 + warp) * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) {
    if (++s == nst) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += stageB; sd += stageD; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const bool is4x1 = p.pack && item >= nReg && item < nReg + p.heads;
    const bool is2H  = p.pack && item >= nReg + p.heads;
    int h, row, qt;
    bool isQuad = false;
    if (!is4x1 && !is2H) {
      h = item / regPerH;
      const int loc = item - h * regPerH;
      const int pairLim = p.pack ? (2 * QGP) : (2 * QGN2);
      const int qgn2 = p.pack ? QGP : QGN2;
      isQuad = loc >= pairLim;
      const int sp = isQuad ? 0 : (loc / qgn2);
      row = isQuad ? 4 : (sp * 2 + (wg >> 1));
      qt = isQuad ? ((loc - pairLim) * 4 + wg) : ((loc - sp * qgn2) * 2 + (wg & 1));
    } else if (is4x1) {
      h = item - nReg; row = wg; qt = QT - 1;
    } else {
      h = (item - nReg - p.heads) * 2 + (wg & 1); row = 4; qt = QT - 1;
    }
    const int q0 = qt * BQ;
    const bool active = is2H ? (wg < 2) : (q0 < n);

    barWait(qFull, k & 1);
    const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * KV_B);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
    if (active) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
      }
    }
    __syncwarp();
    readsDone();
    if (lane == 0) barArrive(qRead);

    if (!active) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      }
      barWait(gFull, k & 1);
      asm volatile("barrier.cta.sync 1, 512;\n" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(qEmpty);
      continue;
    }

    const uint32_t bOffStage = is4x1 ? (uint32_t)(8 * KV_B128)
                             : is2H  ? (uint32_t)(4 * KV_B128 + wg * BIAS_B)
                                     : (isQuad ? (uint32_t)((uses4x1 ? 4 : 2) * KV_B128 + wg * BIAS_B)
                                               : (uint32_t)(4 * KV_B128 + (wg & 1) * BIAS_B));
    const uint32_t vOffStage = is4x1 ? (uint32_t)(wg * KV_B128)
                             : is2H  ? (uint32_t)(wg * KV_B128)
                                     : (isQuad ? 0u : (uint32_t)((wg >> 1) * KV_B128));
    const uint32_t kOffStage = is4x1 ? (uint32_t)((4 + wg) * KV_B128)
                             : is2H  ? (uint32_t)((2 + wg) * KV_B128)
                                     : (isQuad ? (uint32_t)KV_B128 : (uint32_t)((2 + (wg >> 1)) * KV_B128));
    const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0);
    const uint32_t v0Base = __shfl_sync(~0u, su(smem) + vOffStage, 0);
    constexpr bool MAT_L = PV_HACC && APPROX;
    const uint32_t kd128_0 = (uint32_t)desc128Tok(k0Base);
    const uint32_t vd128_0 = (uint32_t)desc128Tok(v0Base);
    constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
    TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
    float l0 = 0.f, l1 = 0.f;
    __half2 hn0 = __float2half2_rn(-INFINITY), hn1 = hn0, th0{}, th1{};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    uint32_t bFold = 0x05f405f4u;

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
      loadBiasKeys<keys, BIAS_E8>(bS, brow, bkb, S);
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = TOK_MASK0<keys>;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint32_t kLo = kd128_0 + sD;
      const uint64_t dk0 = D128_HI | (uint64_t)kLo, dk1 = D128_HI | (uint64_t)(kLo + 2u), dk2 = D128_HI | (uint64_t)(kLo + 4u);
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk0); mmaSTail(S, qa[1], dk1); mmaSTail(S, qa[2], dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf(S, qa[0], dk0); mmaSHalf(S, qa[1], dk1); mmaSHalf(S, qa[2], dk2);
      } else if constexpr (keys == 48) {
        mmaS48(S, qa[0], dk0); mmaS48(S, qa[1], dk1); mmaS48(S, qa[2], dk2);
      } else {
        mmaS(S, qa[0], dk0); mmaS(S, qa[1], dk1); mmaS(S, qa[2], dk2);
      }
      wgCommit();
    };
    auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      __half2 x0, x1;
      tokRowMax<keys, APPROX>(S, x0, x1);
      if constexpr (PEAKS) {
        tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
      } else {
        bool fullStep = true;
        if constexpr (FIRST_M == 0) fullStep = __any_sync(~0u, __hgt2_mask(x0, th0) | __hgt2_mask(x1, th1));
        if (fullStep) {
          __half2 both = APPROX ? __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1)) : __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 1));
          both = __hmax2(both, __shfl_xor_sync(~0u, both, 2));
          const float t0 = __low2float(both), t1 = __high2float(both);
          float mx0 = __low2float(hn0), mx1 = __low2float(hn1);
          if constexpr (FIRST_M == 1) {
            mx0 = __half2float(__float2half(t0)); mx1 = __half2float(__float2half(t1));
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx0, t0))), n1 = __half2float(__float2half(fmaxf(mx1, t1)));
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            mx0 = n0; mx1 = n1;
            acc.scale(c0, c1);
            l0 *= c0; l1 *= c1;
          }
          th0 = __half2half2(__float2half_rd(mx0 + 8.f));
          th1 = __half2half2(__float2half_rd(mx1 + 8.f));
          hn0 = __float2half2_rn(mx0); hn1 = __float2half2_rn(mx1);
        }
      }
      const __half2 p0h = PEAKS ? __low2half2(peaks) : hn0, p1h = PEAKS ? __high2half2(peaks) : hn1;
      const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v128Lo = vd128_0 + sD;
      [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
      acc.fence();
      if constexpr (APPROX && MAT_L) {
#pragma unroll
        for (int kk = 0; kk < keys / 16; ++kk) {
          uint32_t* z = S + 4 * kk;
          z[0] = tokExpSub<PV_HACC && PEAKS, APPROX>(z[0], p0h, bf0);
          z[1] = tokExpSub<PV_HACC && PEAKS, APPROX>(z[1], p1h, bf1);
          z[2] = tokExpSub<PV_HACC && PEAKS, APPROX>(z[2], p0h, bf0);
          z[3] = tokExpSub<PV_HACC && PEAKS, APPROX>(z[3], p1h, bf1);
          asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        }
        wgFence();
#pragma unroll
        for (int kk = 0; kk < keys / 16; ++kk) {
          acc.mma128(S + 4 * kk, D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128)));
        }
      } else {
#pragma unroll
        for (int kk = 0; kk < keys / 16; ++kk) {
          uint32_t* z = S + 4 * kk;
          z[0] = tokExpSub<PV_HACC && PEAKS, APPROX>(z[0], p0h, bf0);
          z[1] = tokExpSub<PV_HACC && PEAKS, APPROX>(z[1], p1h, bf1);
          z[2] = tokExpSub<PV_HACC && PEAKS, APPROX>(z[2], p0h, bf0);
          z[3] = tokExpSub<PV_HACC && PEAKS, APPROX>(z[3], p1h, bf1);
          if constexpr (!MAT_L) {
            a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
            b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
          }
          asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
          wgFence();
          acc.mma128(z, D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128)));
        }
      }
      wgCommit();
      if constexpr (!MAT_L) {
        float p0, p1;
        if constexpr (keys == 16) {
          const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
          p0 = fa.x + fa.y; p1 = fb.x + fb.y;
        } else if constexpr (keys == 32) {
          const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
          p0 = fa.x + fa.y; p1 = fb.x + fb.y;
        } else if constexpr (keys == 48) {
          const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
          const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
          p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
        } else {
          const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
          const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
          p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
        }
        l0 += p0; l1 += p1;
      }
    };

    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    if constexpr (PIPE) {
      uint32_t carry[BK / 4];
      auto stepPipe = [&](int t, auto curW, auto nxtW, auto firstTag, auto nxtLastTag) {
        constexpr int N = decltype(curW)::value, N2 = decltype(nxtW)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        uint64_t* const relBar = empty + cs;
        pvFromS(S, cSD, curW, firstTag);
        int ns = cs; uint32_t nph = cph, nStOff = cStOff, nSD = cSD;
        advC(ns, nph, nStOff, nSD);
        if constexpr (N2 > 0) {
          uint32_t next[N2 / 4];
          loadQK(t + 1, ns, nph, nStOff, nSD, next, nxtW, nxtLastTag);
          if constexpr (EREL) {
            wgWait1();
            fenceR(S); acc.fence();
            readsDone(); if (lane == 0) barArrive(relBar);
            wgWait0();
            fenceR(next);
          } else {
            wgWait0();
            fenceR(S); fenceR(next);
          }
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        } else {
          wgWait0();
          fenceR(S);
        }
        if constexpr (!EREL || N2 == 0) {
          acc.fence();
          readsDone(); if (lane == 0) barArrive(relBar);
        }
        cs = ns; cph = nph; cStOff = nStOff; cSD = nSD;
      };
      loadQK(0, cs, cph, cStOff, cSD, carry, std::integral_constant<int, BK>{}, L0);
      wgWait0();
      fenceR(carry);
      stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t)
        stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F0, L0);
      // Both steps must agree on the width of carry. As in tokTail, n % BK == 0 takes 64.
      auto finish = [&](auto width) {
        stepPipe(tiles - 2, std::integral_constant<int, BK>{}, width, F0, L1);
        stepPipe(tiles - 1, width, std::integral_constant<int, 0>{}, F0, L0);
      };
      if constexpr (LAST_W == 0) {
        if ((n - 1) % BK < 32) finish(std::integral_constant<int, 32>{});
        else                   finish(std::integral_constant<int, 64>{});
      } else finish(std::integral_constant<int, LAST_W>{});
    } else {
      auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) {
        constexpr int keys = decltype(keysTag)::value;
        uint64_t* const relBar = empty + cs;
        uint32_t S[keys / 4];
        loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
        wgWait0();
        fenceR(S);
        pvFromS(S, cSD, keysTag, firstTag);
        wgWait0();
        fenceR(S); acc.fence();
        readsDone(); if (lane == 0) barArrive(relBar);
        advC(cs, cph, cStOff, cSD);
      };
      doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
      doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);
    }

    const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
    acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
    if constexpr (MAT_L) {
      acc.extractL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
#if LF_TOK_2X2_SHARED == 2 && LF_TOK_TAIL2
    const bool out8 = LAST_W == 0 ? p.outByte : E8;
#else
    constexpr bool out8 = E8;
#endif
    const float outSc = (!MAT_L && APPROX && PV_HACC) ? (out8 ? p.e8 * 512.f : 512.f) : (out8 ? p.e8 : 1.f);
    const float inv0 = outSc / l0, inv1 = outSc / l1;
    barWait(gFull, k & 1);
    uint32_t ga[6], gb[6];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      ga[et] = *reinterpret_cast<const uint32_t*>(Qs + ql * D + e);
      gb[et] = *reinterpret_cast<const uint32_t*>(Qs + (ql + 8) * D + e);
    }
    asm volatile("barrier.cta.sync 1, 512;\n" ::: "memory");
    uint32_t outBad = 0u;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(asH2(ga[et])), b = __half22float2(asH2(gb[et]));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if (out8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
    }
    if (!out8) tokFlushOutH2<PV_HACC || APPROX>(outBad, p.pvOvf);
    __syncwarp();
    if (out8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}
#else
;
#endif

// 5-WG Multi-Sample Shared-Bias Token Attention (ChatGPT Board #75, AF3_TOK_5WG):
// Covers 5 samples x 2 consecutive query tiles in TWO CTAs (5 active WGs/CTA: 2x2 + 1 sample-4 query, 52 KiB/stage x 3 + 60 KiB QG = 216 KiB).
// Drops L=1000 320 -> 256 items (3 -> 2 waves on 132 SMs) and L=1400 448 -> 352 (4 -> 3 waves).
// Leaves gates in SMEM during attention loop (-12 live regs/thr) and reuses each WG's dead Q slot as 6 KiB Y scratch (40/88 setmaxnreg, 768 thr).
struct Lay5Wg {
  static constexpr int NST = 3;
  static constexpr int STAGE = 2 * BIAS_B + 6 * KV_B;          // 16 + 36 = 52 KiB (53,248 B)
  static constexpr int QG = 5 * 2 * KV_B;                      // 60 KiB (61,440 B): 5 WGs x (Q 6 KiB + G 6 KiB)
  static constexpr int QGS = NST * STAGE;                      // 156 KiB (159,744 B)
  static constexpr int BARS = QGS + QG;                        // 216 KiB (221,184 B)
  static constexpr int O_ONES = BARS + 256;                    // 512 B constant 1/512 plane for m64n24k16 (256B aligned)
  static constexpr int BYTES = O_ONES + 512 + 1024;            // 222,976 B <= 232,448 B
  static constexpr int THREADS = 5 * 128 + 128;                // 768 thr (6 WGs -> 80 regs/thr -> 40/88 setmaxnreg)
};
static_assert(Lay5Wg::BYTES <= 232448, "tok90_5wgK shared memory");

template <bool E8, int LAST_W, bool PV_HACC = false, bool APPROX = false, bool BIAS_E8 = false>
__global__ void __launch_bounds__(Lay5Wg::THREADS, 1) tok90_5wgK(const __grid_constant__ Params p)
#if LF_OWN2(3, 1)
{
#if LF_FL90
  using L = Lay5Wg;
  constexpr int NST = L::NST;
  constexpr uint32_t BIAS_TX = BIAS_E8 ? 4096u : (uint32_t)BIAS_B;
  constexpr uint32_t STAGE_TX = 2 * BIAS_TX + 6 * KV_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5wgK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int QTe = QT + (QT & 1);      // (an odd count: each head padded to pairs, the last pair's second tile past n; LF_TOK_5WG_ODD)
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 20); }
    barInit(qFull, 1); barInit(qEmpty, 20);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (PV_HACC && APPROX) {
    if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = 0x18001800u;
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0;
      int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = item / QTe, loc = item - h * QTe;
        const int qBase = (loc & ~1), hi = (loc & 1);
        const int r0 = hi * 2, r1 = r0 + 1;
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        barExpect(qFull, L::QG);
        tma3(qg + 0 * KV_B, &p.mg, qFull, h * D,          (qBase + 0) * BQ, r0);
        tma3(qg + 1 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 0) * BQ, r0);
        tma3(qg + 2 * KV_B, &p.mg, qFull, h * D,          (qBase + 1) * BQ, r0);
        tma3(qg + 3 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 1) * BQ, r0);
        tma3(qg + 4 * KV_B, &p.mg, qFull, h * D,          (qBase + 0) * BQ, r1);
        tma3(qg + 5 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 0) * BQ, r1);
        tma3(qg + 6 * KV_B, &p.mg, qFull, h * D,          (qBase + 1) * BQ, r1);
        tma3(qg + 7 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + 1) * BQ, r1);
        tma3(qg + 8 * KV_B, &p.mg, qFull, h * D,          (qBase + hi) * BQ, 4);
        tma3(qg + 9 * KV_B, &p.mg, qFull, 3 * Wd + h * D, (qBase + hi) * BQ, 4);
        for (int t = 0; t < tiles; ++t) {
          if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
          const uint32_t st = su(smem) + pStOff;
          barExpect(full + ps, STAGE_TX);
          tma3(st + 0 * BIAS_B,                    &p.mb,   full + ps, t * BK,          (qBase + 0) * BQ, h);
          tma3(st + 1 * BIAS_B,                    &p.mb,   full + ps, t * BK,          (qBase + 1) * BQ, h);
          tma3(st + 2 * BIAS_B + 0 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,           r0);
          tma3(st + 2 * BIAS_B + 0 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,           r0);
          tma3(st + 2 * BIAS_B + 1 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,           r0);
          tma3(st + 2 * BIAS_B + 1 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,           r0);
          tma3(st + 2 * BIAS_B + 2 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,           r1);
          tma3(st + 2 * BIAS_B + 2 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,           r1);
          tma3(st + 2 * BIAS_B + 3 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,           r1);
          tma3(st + 2 * BIAS_B + 3 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,           r1);
          tma3(st + 2 * BIAS_B + 4 * KV_B,         &p.mq32, full + ps, Wd + h * D,      t * BK,           4);
          tma3(st + 2 * BIAS_B + 4 * KV_B + PL32,  &p.mq,   full + ps, Wd + h * D + 32, t * BK,           4);
          tma3(st + 2 * BIAS_B + 5 * KV_B,         &p.mq32, full + ps, 2*Wd + h * D,    t * BK,           4);
          tma3(st + 2 * BIAS_B + 5 * KV_B + PL32,  &p.mq,   full + ps, 2*Wd + h * D+32, t * BK,           4);
          ++u;
          if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
          else pStOff += (uint32_t)L::STAGE;
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t kOffStage = (uint32_t)(2 * BIAS_B + (wg >> 1) * 2 * KV_B);
  const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0);
  const uint32_t v0Base = k0Base + KV_B;
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd64_0 = (uint32_t)desc64(v0Base), vd32_0 = (uint32_t)desc32(v0Base + PL32);
  const half* Qs = reinterpret_cast<const half*>(smem + L::QGS + wg * 2 * KV_B);
  const half* Gs = Qs + BQ * D;
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * 2 * KV_B) + (size_t)warp * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) {
    if (++s == NST) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += STAGE_B; sd += STAGE_D; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = item / QTe, loc = item - h * QTe;
    const int qBase = (loc & ~1), hi = (loc & 1);
    const int row = (wg < 4) ? (hi * 2 + (wg >> 1)) : 4;
    const int qt = qBase + ((wg < 4) ? (wg & 1) : hi);
    const int q0 = qt * BQ;
    const uint32_t bOffStage = (uint32_t)(((wg < 4) ? (wg & 1) : hi) * BIAS_B);

    barWait(qFull, k & 1);
    const int ql = warp * 16 + g;
    auto q2 = [&](int r, int e) -> uint32_t {
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Qs + r * D + e));
      if (p.qBias) { f.x += p.qBias[h * D + e]; f.y += p.qBias[h * D + e + 1]; }
      return pack2(f.x * qs, f.y * qs);
    };
    uint32_t qa[3][4];
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[ks][0] = q2(ql, e); qa[ks][1] = q2(ql + 8, e); qa[ks][2] = q2(ql, e + 8); qa[ks][3] = q2(ql + 8, e + 8);
    }
    __syncwarp();

    constexpr bool MAT_L = PV_HACC && APPROX;
    const uint32_t oOnesU = __shfl_sync(~0u, su(smem + L::O_ONES), 0);
    const uint32_t vd32Mat0 = MAT_L ? tokDesc32Mat0(v0Base + PL32, oOnesU) : 0u;
    TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
    float l0 = 0.f, l1 = 0.f;
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    uint32_t bFold = 0x05f405f4u;

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
      loadBiasKeys<keys, BIAS_E8>(bS, brow, bkb, S);
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = TOK_MASK0<keys>;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S);
      wgFence();
      const uint32_t k64Lo = kd64_0 + sD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
      if constexpr (keys == 16) {
        mmaSTail(S, qa[0], dk0); mmaSTail(S, qa[1], dk1); mmaSTail(S, qa[2], dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf(S, qa[0], dk0); mmaSHalf(S, qa[1], dk1); mmaSHalf(S, qa[2], dk2);
      } else if constexpr (keys == 48) {
        mmaS48(S, qa[0], dk0); mmaS48(S, qa[1], dk1); mmaS48(S, qa[2], dk2);
      } else {
        mmaS(S, qa[0], dk0); mmaS(S, qa[1], dk1); mmaS(S, qa[2], dk2);
      }
      wgCommit();
    };
    auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      __half2 x0, x1;
      tokRowMax<keys, APPROX>(S, x0, x1);
      tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
      const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
      const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v64Lo = vd64_0 + sD, v32Lo = vd32_0 + sD;
      [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
        z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
        z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
        z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
        if constexpr (!MAT_L) {
          a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
          b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
        }
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        const uint64_t dv32K = MAT_L ? tokDesc32MatStep(vd32Mat0, sD, kk) : (D32_HI | (uint64_t)(v32Lo + (uint32_t)(kk * 32)));
        acc.mma(z, D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64)), dv32K);
      }
      wgCommit();
      if constexpr (!MAT_L) {
        float p0, p1;
        if constexpr (keys == 16) {
          const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
          p0 = fa.x + fa.y; p1 = fb.x + fb.y;
        } else if constexpr (keys == 32) {
          const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
          p0 = fa.x + fa.y; p1 = fb.x + fb.y;
        } else if constexpr (keys == 48) {
          const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
          const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
          p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
        } else {
          const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
          const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
          p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
        }
        l0 += p0; l1 += p1;
      }
    };

    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) {
      constexpr int keys = decltype(keysTag)::value;
      uint64_t* const relBar = empty + cs;
      uint32_t S[keys / 4];
      loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
      wgWait0();
      fenceR(S);
      pvFromS(S, cSD, keysTag, firstTag);
      wgWait0();
      fenceR(S); acc.fence();
      readsDone(); if (lane == 0) barArrive(relBar);
      advC(cs, cph, cStOff, cSD);
    };
    doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
    doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);

    const int i0 = q0 + ql, i1 = i0 + 8;
    acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
    if constexpr (MAT_L) {
      acc.extractL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float outSc = (!MAT_L && APPROX && PV_HACC) ? (E8 ? p.e8 * 512.f : 512.f) : (E8 ? p.e8 : 1.f);
    const float inv0 = outSc / l0, inv1 = outSc / l1;
    uint32_t outBad = 0u;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
    }
    tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}
#else
;
#endif

// 6-WG Multi-Sample Shared-Bias Token Attention with SS-WGMMA Q-in-SMEM (ChatGPT #177, AF3_TOK_6WG):
// 7 WGs (896 thr -> 7 x 72 = 504 reg pool -> 24 producer + 6 x 80 consumers).
// Moves scaled Q into SMEM (SWIZZLE_64B + SWIZZLE_32B, SS-WGMMA for QK) and TMAs G into a retired stage (ASTRA #7828048271),
// fitting full bit-exact FP32 PV accumulators in 80 regs with STACK:0 and 0 C75xx.
// Covers 6 query tiles in 5 CTAs (2x 2x3 + 3x 3x2, 0 dead), final 7 in 6 CTAs (1 dead), final 4 in 4 CTAs (4 dead).
// Drops N=1200 (QT=19) 384 -> 256 CTAs (3 -> 2 waves on 132 SMs, -19.3% staged bytes), plus -15..-31% CTAs & staged bytes at 600/800/1000/1400.
struct Lay6Wg {
  static constexpr int NST = 3;
  static constexpr int V_OFF = 3 * KV_B128;                    // 24 KiB (0..24K: V0..V2 SW128, never overwritten by bias/K/G)
  static constexpr int STAGE = V_OFF + 6 * KV_B;               // 60 KiB (61,440 B): 24K V + 36K (max(3B+2K=36K, 2B+3K=34K, 6G=36K))
  static constexpr int QONLY = 6 * KV_B;                       // 36 KiB (36,864 B): 6 WGs x 6 KiB swizzled Q (reused as Ys)
  static constexpr int QGS = NST * STAGE;                      // 180 KiB (184,320 B)
  static constexpr int BARS = QGS + QONLY;                     // 216 KiB (221,184 B)
  static constexpr int BYTES = BARS + 256 + 1024;              // 222,464 B <= 232,448 B
  static constexpr int THREADS = 6 * 128 + 128;                // 896 thr (24 prod + 6x80 cons)
};
static_assert(Lay6Wg::BYTES <= 232448, "tok90_6wgK shared memory");

struct SixWgRectP : Params {
  CUtensorMap mb2, mb3, mk3_32_2, mk3_16_2, mv3_48_2, mk3_32_3, mk3_16_3, mv3_48_3;
  bool rect3 = false;
};

struct Cfg6 { uint8_t is2x3, s0, s1, s2, q0, q1, q2, deadWg; };
#if LF_FL90
FL90_DEVI void decodeCfg6(int loc, int c6, int rem, Cfg6& c, int& qBase, bool rect3 = false) {
  if (loc < c6) {
    const int blk = loc / 5, k = loc - blk * 5;
    qBase = blk * 6;
    if (k < 2) { const uint8_t q = (uint8_t)(k * 3); c = {1, 0,1,0, q,(uint8_t)(q+1),(uint8_t)(q+2), 6}; }
    else       { const uint8_t q = (uint8_t)((k - 2) * 2); c = {0, 2,3,4, q,(uint8_t)(q+1),0, 6}; }
  } else if (rem == 1) {
    const int k = loc - c6; qBase = (c6 / 5) * 6;
    if (rect3) {
      // WARP #7830655173 contiguous 6-rectangle cover of 5 samples x 7 query tiles (1 dead WG at (s2,q3))
      if      (k == 0) c = {1, 0,1,0, 0,1,2, 6};
      else if (k == 1) c = {0, 0,1,2, 3,4,0, 6};
      else if (k == 2) c = {0, 0,1,2, 5,6,0, 6};
      else if (k == 3) c = {0, 2,3,4, 0,1,0, 6};
      else if (k == 4) c = {0, 2,3,4, 2,3,0, 1};
      else             c = {1, 3,4,0, 4,5,6, 6};
    } else {
      const uint8_t p = (uint8_t)(k >> 1);
      if ((k & 1) == 0) {
        if (p == 0)      c = {1, 0,1,0, 0,1,6, 6};
        else if (p == 1) c = {1, 2,3,0, 2,3,6, 6};
        else             c = {1, 4,0,0, 4,5,6, 5};
      } else {
        if (p == 0)      c = {0, 2,3,4, 0,1,0, 6};
        else if (p == 1) c = {0, 0,1,4, 2,3,0, 6};
        else             c = {0, 1,2,3, 4,5,0, 6};
      }
    }
  } else {
    const int k = loc - c6; qBase = (c6 / 5) * 6;
    if (rect3) {
      // Contiguous 4-rectangle cover of 5 samples x 4 query tiles (k=3 has q=4,5 >= QT inactive)
      if      (k == 0) c = {0, 0,1,2, 0,1,0, 6};
      else if (k == 1) c = {0, 0,1,2, 2,3,0, 6};
      else if (k == 2) c = {1, 3,4,0, 0,1,2, 6};
      else             c = {1, 3,4,0, 3,4,5, 6};
    } else {
      const uint8_t q = (uint8_t)((k >> 1) * 2);
      if ((k & 1) == 0) c = {1, 0,1,0, q,(uint8_t)(q+1),4, 6};
      else              c = {0, 2,3,4, q,(uint8_t)(q+1),0, 6};
    }
  }
}
FL90_DEVI void tma4(uint32_t dst, const CUtensorMap* m, uint64_t* b, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(b)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
#endif

template <bool E8, int LAST_W, bool PV_HACC = false, bool PIPE = false, bool APPROX = false>
__global__ void __launch_bounds__(Lay6Wg::THREADS, 1) tok90_6wgK(const __grid_constant__ SixWgRectP p)
#if LF_OWN2(5, 1)
{
#if LF_FL90
  using L = Lay6Wg;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_6wgK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  uint64_t* gFull = qEmpty + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 24); }
    barInit(qFull, 1); barInit(qEmpty, 24); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (PV_HACC && APPROX) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      uint32_t* vp = reinterpret_cast<uint32_t*>(smem + s * L::STAGE);
      for (int i = tid; i < L::V_OFF / 4; i += L::THREADS) vp[i] = 0x18001800u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  if (p.biasPre && tid == 768 && (int)blockIdx.x < p.items) {
    const int h0 = (int)blockIdx.x / p.perH, loc0 = (int)blockIdx.x - h0 * p.perH;
    Cfg6 c0; int qBase0;
    decodeCfg6(loc0, p.c6, p.rem, c0, qBase0, p.rect3);
    const int q0 = qBase0 + c0.q0;
    barExpect(full + 0, c0.is2x3 ? (3 * BIAS_B + 4 * KV_B) : (2 * BIAS_B + 6 * KV_B));
    tma3(su(smem) + L::V_OFF, &p.mb, full + 0, 0, q0 * BQ, h0);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 6) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0;
      int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = item / p.perH, loc = item - h * p.perH;
        Cfg6 c; int qBase;
        decodeCfg6(loc, p.c6, p.rem, c, qBase, p.rect3);
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        barExpect(qFull, L::QONLY);
        auto ldQ = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          tma3(dst,        &p.mq32, qFull, h * D,      qt * BQ, s);
          tma3(dst + PL32, &p.mq,   qFull, h * D + 32, qt * BQ, s);
        };
        if (c.is2x3) {
          const int q0 = qBase + c.q0, q1 = qBase + c.q1, q2 = qBase + c.q2;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0); ldQ(qg + 2 * KV_B, q2, c.s0);
          ldQ(qg + 3 * KV_B, q0, c.s1); ldQ(qg + 4 * KV_B, q1, c.s1); ldQ(qg + 5 * KV_B, q2, c.s1);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            const bool pre0 = (u == 0u && p.biasPre);
            if (!pre0) barExpect(full + ps, 3 * BIAS_B + 4 * KV_B);
            if (p.rect3) {
              tma3(st,                                      &p.mv3_48_2, full + ps, 2 * Wd + h * D, t * BK,  c.s0);
              if (pre0) tma3(st + L::V_OFF + BIAS_B,        &p.mb2,      full + ps, t * BK,         q1 * BQ, h);
              else      tma3(st + L::V_OFF,                 &p.mb3,      full + ps, t * BK,         q0 * BQ, h);
              tma3(st + L::V_OFF + 3 * BIAS_B,              &p.mk3_32_2, full + ps, Wd + h * D,     t * BK,  c.s0);
              tma3(st + L::V_OFF + 3 * BIAS_B + 2 * PL32,   &p.mk3_16_2, full + ps, Wd + h * D + 32,t * BK,  c.s0);
            } else {
              tma3(st + 0 * KV_B128,                        &p.mq48, full + ps, 2 * Wd + h * D,  t * BK,  c.s0);
              tma3(st + 1 * KV_B128,                        &p.mq48, full + ps, 2 * Wd + h * D,  t * BK,  c.s1);
              if (!pre0) tma3(st + L::V_OFF + 0 * BIAS_B,   &p.mb,   full + ps, t * BK,          q0 * BQ, h);
              tma3(st + L::V_OFF + 1 * BIAS_B,              &p.mb,   full + ps, t * BK,          q1 * BQ, h);
              tma3(st + L::V_OFF + 2 * BIAS_B,              &p.mb,   full + ps, t * BK,          q2 * BQ, h);
              tma3(st + L::V_OFF + 3 * BIAS_B + 0 * KV_B,   &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s0);
              tma3(st + L::V_OFF + 3 * BIAS_B + 0 * KV_B + PL32, &p.mq, full + ps, Wd + h * D + 32, t * BK, c.s0);
              tma3(st + L::V_OFF + 3 * BIAS_B + 1 * KV_B,   &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s1);
              tma3(st + L::V_OFF + 3 * BIAS_B + 1 * KV_B + PL32, &p.mq, full + ps, Wd + h * D + 32, t * BK, c.s1);
            }
            ++u;
            if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
            else pStOff += (uint32_t)L::STAGE;
          }
        } else {
          const int q0 = qBase + c.q0, q1 = qBase + c.q1;
          ldQ(qg + 0 * KV_B, q0, c.s0); ldQ(qg + 1 * KV_B, q1, c.s0);
          ldQ(qg + 2 * KV_B, q0, c.s1); ldQ(qg + 3 * KV_B, q1, c.s1);
          ldQ(qg + 4 * KV_B, q0, c.s2); ldQ(qg + 5 * KV_B, q1, c.s2);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            const bool pre0 = (u == 0u && p.biasPre);
            if (!pre0) barExpect(full + ps, 2 * BIAS_B + 6 * KV_B);
            if (p.rect3) {
              tma3(st,                                      &p.mv3_48_3, full + ps, 2 * Wd + h * D, t * BK,  c.s0);
              if (pre0) tma3(st + L::V_OFF + BIAS_B,        &p.mb,       full + ps, t * BK,         q1 * BQ, h);
              else      tma3(st + L::V_OFF,                 &p.mb2,      full + ps, t * BK,         q0 * BQ, h);
              tma3(st + L::V_OFF + 2 * BIAS_B,              &p.mk3_32_3, full + ps, Wd + h * D,     t * BK,  c.s0);
              tma3(st + L::V_OFF + 2 * BIAS_B + 3 * PL32,   &p.mk3_16_3, full + ps, Wd + h * D + 32,t * BK,  c.s0);
            } else {
              tma3(st + 0 * KV_B128,                        &p.mq48, full + ps, 2 * Wd + h * D,  t * BK,  c.s0);
              tma3(st + 1 * KV_B128,                        &p.mq48, full + ps, 2 * Wd + h * D,  t * BK,  c.s1);
              tma3(st + 2 * KV_B128,                        &p.mq48, full + ps, 2 * Wd + h * D,  t * BK,  c.s2);
              if (!pre0) tma3(st + L::V_OFF + 0 * BIAS_B,   &p.mb,   full + ps, t * BK,          q0 * BQ, h);
              tma3(st + L::V_OFF + 1 * BIAS_B,              &p.mb,   full + ps, t * BK,          q1 * BQ, h);
              tma3(st + L::V_OFF + 2 * BIAS_B + 0 * KV_B,   &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s0);
              tma3(st + L::V_OFF + 2 * BIAS_B + 0 * KV_B + PL32, &p.mq, full + ps, Wd + h * D + 32, t * BK, c.s0);
              tma3(st + L::V_OFF + 2 * BIAS_B + 1 * KV_B,   &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s1);
              tma3(st + L::V_OFF + 2 * BIAS_B + 1 * KV_B + PL32, &p.mq, full + ps, Wd + h * D + 32, t * BK, c.s1);
              tma3(st + L::V_OFF + 2 * BIAS_B + 2 * KV_B,   &p.mq32, full + ps, Wd + h * D,      t * BK,  c.s2);
              tma3(st + L::V_OFF + 2 * BIAS_B + 2 * KV_B + PL32, &p.mq, full + ps, Wd + h * D + 32, t * BK, c.s2);
            }
            ++u;
            if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; }
            else pStOff += (uint32_t)L::STAGE;
          }
        }
        // Retired stage's upper 36 KiB (after V_OFF) holds G without touching prefilled V0..V2 SW128 cols 48..63.
        barWait(empty + ps, pph ^ 1u);
        barExpect(gFull, L::QONLY);
        const uint32_t gate = su(smem) + pStOff + L::V_OFF;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
          const int sample = c.is2x3 ? (i < 3 ? c.s0 : c.s1) : (i < 2 ? c.s0 : i < 4 ? c.s1 : c.s2);
          const int qt = c.is2x3 ? (i % 3 == 0 ? c.q0 : i % 3 == 1 ? c.q1 : c.q2) : (i % 2 ? c.q1 : c.q0);
          tma3(gate + i * KV_B, &p.mg, gFull, 3 * Wd + h * D, (qBase + qt) * BQ, sample);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  half* qp16 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B + PL32);
  half* Ys = qp32 + (size_t)warp * 16 * D;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) __attribute__((always_inline)) {
    if (++s == NST) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += STAGE_B; sd += STAGE_D; }
  };
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = item / p.perH, loc = item - h * p.perH;
    Cfg6 c; int qBase;
    decodeCfg6(loc, p.c6, p.rem, c, qBase, p.rect3);
    const int row = c.is2x3 ? ((wg < 3) ? c.s0 : c.s1) : ((wg < 2) ? c.s0 : ((wg < 4) ? c.s1 : c.s2));
    const int qt  = qBase + (c.is2x3 ? ((wg % 3 == 0) ? c.q0 : ((wg % 3 == 1) ? c.q1 : c.q2)) : ((wg & 1) ? c.q1 : c.q0));
    const int q0  = qt * BQ;
    const bool active = (wg != c.deadWg) && (qt < QT);
    const uint32_t bOffStage = (uint32_t)(L::V_OFF + (c.is2x3 ? (wg % 3) : (wg & 1)) * BIAS_B);
    const int sr = c.is2x3 ? (wg >= 3 ? 1 : 0) : (wg >> 1);
    const uint32_t vOffStage = (uint32_t)(sr * KV_B128);
    const uint32_t kBaseOff = (uint32_t)(L::V_OFF + (c.is2x3 ? 3 : 2) * BIAS_B);
    const uint32_t kOffStage = p.rect3 ? (kBaseOff + (uint32_t)(sr * PL32)) : (kBaseOff + (uint32_t)(sr * KV_B));
    constexpr uint32_t PL16 = KV_B - PL32;
    const uint32_t k16OffStage = p.rect3
        ? (kBaseOff + (uint32_t)((c.is2x3 ? 2 : 3) * PL32 + sr * PL16))
        : (kOffStage + PL32);

    barWait(qFull, k & 1);
    if (!active) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      }
      if (lane == 0) barArrive(qEmpty);
      continue;
    }

    const int ql = warp * 16 + g;
    const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int r = ql + rr * 8;
      const int col = (tig ^ ((r >> 1) & 3)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
    }
    {
      const int r = warp * 16 + (lane >> 1), ch = lane & 1;
      const int col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

    const uint32_t k0Base  = __shfl_sync(~0u, su(smem) + kOffStage, 0);
    const uint32_t v0Base  = __shfl_sync(~0u, su(smem) + vOffStage, 0);
    const uint32_t k16Base = __shfl_sync(~0u, su(smem) + k16OffStage, 0);
    constexpr bool MAT_L = PV_HACC && APPROX;
    const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k16Base);
    const uint32_t vd128_0 = (uint32_t)desc128Tok(v0Base);
    constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
    TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
    float l0 = 0.f, l1 = 0.f;
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
    uint32_t bFold = 0x05f405f4u;

    auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int LAST_M = decltype(lastTag)::value;
      barWait(full + s, ph);
      const uint32_t bS = su(smem) + stOff + bOffStage;
      loadBiasKeys<keys, false>(bS, brow, bkb, S);
      if constexpr (LAST_M == 1) {
        constexpr int firstMask = TOK_MASK0<keys>;
#pragma unroll
        for (int nb = firstMask; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S); wgFence();
      const uint32_t k64Lo = kd64_0 + sD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
      if constexpr (keys == 16) {
        mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2);
      } else if constexpr (keys == 32) {
        mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2);
      } else if constexpr (keys == 48) {
        mmaS48_SS(S, dq0, dk0); mmaS48_SS(S, dq1, dk1); mmaS48_SS(S, dq2, dk2);
      } else {
        mmaS_SS(S, dq0, dk0); mmaS_SS(S, dq1, dk1); mmaS_SS(S, dq2, dk2);
      }
      wgCommit();
    };
    auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      constexpr int FIRST_M = decltype(firstTag)::value;
      __half2 x0, x1;
      tokRowMax<keys, APPROX>(S, x0, x1);
      tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
      const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
      const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
      const uint32_t v128Lo = vd128_0 + sD;
      [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
      acc.fence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
        z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
        z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
        z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
        if constexpr (!MAT_L) {
          a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
          b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
        }
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        wgFence();
        acc.mma128(z, D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128)));
      }
      wgCommit();
      if constexpr (!MAT_L) {
        float p0, p1;
        if constexpr (keys == 16) {
          const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
          p0 = fa.x + fa.y; p1 = fb.x + fb.y;
        } else if constexpr (keys == 32) {
          const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
          p0 = fa.x + fa.y; p1 = fb.x + fb.y;
        } else if constexpr (keys == 48) {
          const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
          const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
          p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
        } else {
          const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
          const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
          p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
        }
        l0 += p0; l1 += p1;
      }
    };
    constexpr auto F1 = std::integral_constant<int, 1>{};
    constexpr auto F0 = std::integral_constant<int, 0>{};
    constexpr auto L1 = std::integral_constant<int, 1>{};
    constexpr auto L0 = std::integral_constant<int, 0>{};
    if constexpr (PIPE) {
      uint32_t carry[BK / 4];
      auto stepPipe = [&](int t, auto curW, auto nxtW, auto firstTag, auto nxtLastTag) __attribute__((always_inline)) {
        constexpr int N = decltype(curW)::value, N2 = decltype(nxtW)::value;
        uint32_t S[N / 4];
#pragma unroll
        for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
        uint64_t* const relBar = empty + cs;
        pvFromS(S, cSD, curW, firstTag);
        int ns = cs; uint32_t nph = cph, nStOff = cStOff, nSD = cSD; advC(ns, nph, nStOff, nSD);
        if constexpr (N2 > 0) {
          uint32_t next[N2 / 4];
          loadQK(t + 1, ns, nph, nStOff, nSD, next, nxtW, nxtLastTag);
          wgWait1(); fenceR(S); acc.fence();
          readsDone(); if (lane == 0) barArrive(relBar);
          wgWait0(); fenceR(next);
#pragma unroll
          for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
        } else {
          wgWait0(); fenceR(S); acc.fence();
          readsDone(); if (lane == 0) barArrive(relBar);
        }
        cs = ns; cph = nph; cStOff = nStOff; cSD = nSD;
      };
      loadQK(0, cs, cph, cStOff, cSD, carry, std::integral_constant<int, BK>{}, L0);
      wgWait0(); fenceR(carry);
      stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t) stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F0, L0);
      stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F0, L1);
      stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F0, L0);
    } else {
      auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
        constexpr int keys = decltype(keysTag)::value;
        uint32_t S[keys / 4];
        loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
        wgWait0(); fenceR(S);
        pvFromS(S, cSD, keysTag, firstTag);
        wgWait0(); fenceR(S); acc.fence();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
        advC(cs, cph, cStOff, cSD);
      };
      doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
      for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
      doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);
    }

    if constexpr (MAT_L) {
      acc.extractL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    const int i0 = q0 + ql, i1 = q0 + ql + 8;
    acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float outSc = (!MAT_L && APPROX && PV_HACC) ? (E8 ? p.e8 * 512.f : 512.f) : (E8 ? p.e8 : 1.f);
    const float inv0 = outSc / l0, inv1 = outSc / l1;
    barWait(gFull, k & 1);
    const half* gRow0 = reinterpret_cast<const half*>(smem + cStOff + L::V_OFF + wg * KV_B) + ql * D;
    const half* gRow1 = gRow0 + 8 * D;
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    uint32_t outBad = 0u;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(gRow0 + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(gRow1 + e));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
    }
    tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}
#else
;
#endif

// 7-WG Producerless 72-Reg SS-WGMMA Token Attention for N in [577, 640] (QT=10, ChatGPT #182a, AF3_TOK_7WG_600):
// 7 WGs x 72 regs = 504 <= 512 (no setmaxnreg, no dedicated producer WG). Distributed TMA across WGs with 2-stage
// lookahead (NST=3, 56 KiB/stage, 211 KiB SMEM). Non-persistent 128-CTA launch = 1 WAVE on >=128 SMs vs C99's 208 CTAs (2 waves).
struct WgRole7 { uint8_t active, row, qt, bIdx, sIdx, tmaKind, tmaSlot, tmaCoord; };
#if LF_FL90
FL90_DEVI void decodeRole600(int loc, int wg, WgRole7& rl, int& nBias) {
  if (loc == 0) {
    nBias = 4;
    const uint8_t r = (uint8_t)(wg >= 4), q = (uint8_t)(wg < 4 ? wg : wg - 4);
    const uint8_t tk = (uint8_t)(wg < 4 ? 1 : (wg < 6 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? (wg < 4 ? wg : wg - 4) : 0);
    rl = {1, r, q, q, r, tk, ts, ts};
  } else if (loc == 1) {
    nBias = 4;
    const uint8_t r = (uint8_t)(wg >= 3), q = (uint8_t)(wg < 3 ? wg + 4 : wg);
    const uint8_t tk = (uint8_t)(wg < 4 ? 1 : (wg < 6 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? (wg < 4 ? wg : wg - 4) : 0);
    const uint8_t tc = (uint8_t)(tk == 1 ? wg + 3 : (tk == 2 ? wg - 4 : 0));
    rl = {1, r, q, (uint8_t)(q - 3), r, tk, ts, tc};
  } else if (loc == 2) {
    nBias = 3;
    if (wg == 6) { rl = {0,0,0,0,0, 0,0,0}; return; }
    const uint8_t r = (uint8_t)(wg >= 3), b = (uint8_t)(wg < 3 ? wg : wg - 3);
    const uint8_t tk = (uint8_t)(wg < 3 ? 1 : (wg < 5 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk ? b : 0);
    const uint8_t tc = (uint8_t)(tk == 1 ? 7 + wg : (tk == 2 ? wg - 3 : 0));
    rl = {1, r, (uint8_t)(7 + b), b, r, tk, ts, tc};
  } else {
    nBias = 2;
    if (wg == 6) { rl = {0,0,0,0,0, 0,0,0}; return; }
    const uint8_t p2 = (uint8_t)((loc - 3) * 2), s = (uint8_t)(wg >> 1), b = (uint8_t)(wg & 1);
    const uint8_t tk = (uint8_t)(wg < 2 ? 1 : (wg < 5 ? 2 : 0));
    const uint8_t ts = (uint8_t)(tk == 1 ? wg : (tk == 2 ? wg - 2 : 0));
    const uint8_t tc = (uint8_t)(tk == 1 ? p2 + wg : (tk == 2 ? wg : 0));
    rl = {1, (uint8_t)(2 + s), (uint8_t)(p2 + b), b, s, tk, ts, tc};
  }
}
#endif

struct Lay7Wg {
  static constexpr int NST = 3;
  static constexpr int STAGE = 4 * BIAS_B + 4 * KV_B;           // 56 KiB (57,344 B)
  static constexpr int QONLY = 7 * KV_B;                        // 42 KiB (43,008 B)
  static constexpr int QGS = NST * STAGE;                       // 168 KiB
  static constexpr int BARS = QGS + QONLY;                      // 210 KiB
  static constexpr int O_ONES = BARS + 256;                     // 512 B constant 1/512 plane for m64n24k16 (256B aligned)
  static constexpr int BYTES = O_ONES + 512 + 1024;             // 216,832 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                       // 896 thr (7 WGs x 72 regs = 504)
};
static_assert(Lay7Wg::BYTES <= 232448, "tok90_7wg600K shared memory");

#ifndef LF_TOK_7WG_PRE
#define LF_TOK_7WG_PRE 1
#endif
#ifndef LF_TOK_7WG_B8_PRE
#define LF_TOK_7WG_B8_PRE 1
#endif
template <bool E8, int LAST_W, bool PV_HACC = false, bool APPROX = false, bool BIAS_E8 = false>
__global__ void __launch_bounds__(Lay7Wg::THREADS, 1) tok90_7wg600K(const __grid_constant__ SixWgParams p)
#if LF_OWN2(3, 8)
{
#if LF_FL90
  using L = Lay7Wg;
  constexpr int NST = L::NST;
  constexpr uint32_t BIAS_TX = BIAS_E8 ? 4096u : (uint32_t)BIAS_B;
  static_assert((LAST_W == 0 && LF_TOK_TAIL2) || LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_7wg600K LAST_W");
  static_assert((2 * NST + 7) * 8 <= (L::O_ONES - L::BARS), "tok90_7wg600K per-WG Q barrier room");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, warp = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3, n = p.n, tiles = 10, Wd = p.heads * D;
  const int item = (int)blockIdx.x;
  const int h = item >> 3, loc = item & 7;
  WgRole7 rl; int nBias;
  decodeRole600(loc, wg, rl, nBias);
  const uint32_t kvBaseOff = (uint32_t)(nBias * BIAS_B);
  const bool wgLead = ((tid & 127) == 0);
  const int actWgs = (loc < 2) ? 7 : 6; // loc 2..7 have wg6 inactive; exit right after PDL

  if (tid == 0) {
    if constexpr (LF_TOK_7WG_PRE != 0) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n"
                   :: "l"(&p.mb), "l"(&p.mq32), "l"(&p.mq));
    }
    for (int s = 0; s < NST; ++s) { barInit(full + s, actWgs); barInit(empty + s, 4 * actWgs); }
    if constexpr (LF_TOK_7WG_PRE != 0) {
      for (int w = 0; w < 7; ++w) barInit(qFull + w, 1);
    } else {
      barInit(qFull, actWgs);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (PV_HACC && APPROX) {
    if constexpr (LF_TOK_7WG_PRE != 0) {
      if (tid < 32) reinterpret_cast<uint4*>(smem + L::O_ONES)[tid] = make_uint4(0x18001800u, 0x18001800u, 0x18001800u, 0x18001800u);
    } else {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = 0x18001800u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  const bool bPre = (LF_TOK_7WG_PRE != 0) && p.biasPre;
  if constexpr (LF_TOK_7WG_PRE != 0) {
    if (bPre && rl.active && wgLead) {
      if (rl.tmaKind == 1) {
        barExpect(full + 0, BIAS_TX);
        tma3(su(smem) + rl.tmaSlot * BIAS_B, &p.mb, full + 0, 0, rl.tmaCoord * BQ, h);
      } else if (rl.tmaKind == 0) {
        barArrive(full + 0);
      }
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  if (!rl.active) return;

  auto issueStage = [&](int s, int t) __attribute__((always_inline)) {
    if (!wgLead) return;
    const bool preDone = bPre && (t == 0);
    const uint32_t st = su(smem) + (uint32_t)s * (uint32_t)L::STAGE;
    if (rl.tmaKind == 1) {
      if (preDone) return;
      barExpect(full + s, BIAS_TX);
      tma3(st + rl.tmaSlot * BIAS_B, &p.mb, full + s, t * BK, rl.tmaCoord * BQ, h);
    } else if (rl.tmaKind == 2) {
      barExpect(full + s, 2 * KV_B);
      const uint32_t dst = st + kvBaseOff + rl.tmaSlot * 2 * KV_B;
      tma3(dst,               &p.mq32, full + s, Wd + h * D,          t * BK, rl.tmaCoord);
      tma3(dst + PL32,        &p.mq,   full + s, Wd + h * D + 32,     t * BK, rl.tmaCoord);
      tma3(dst + KV_B,        &p.mq32, full + s, 2 * Wd + h * D,      t * BK, rl.tmaCoord);
      tma3(dst + KV_B + PL32, &p.mq,   full + s, 2 * Wd + h * D + 32, t * BK, rl.tmaCoord);
    } else {
      if (preDone) return;
      barArrive(full + s);
    }
  };

  uint64_t* const qbBar = (LF_TOK_7WG_PRE != 0) ? (qFull + wg) : qFull;
  if (wgLead) {
    if (rl.active) {
      const uint32_t qDst = su(smem) + L::QGS + wg * KV_B;
      barExpect(qbBar, KV_B);
      tma3(qDst,        &p.mq32, qbBar, h * D,      rl.qt * BQ, rl.row);
      tma3(qDst + PL32, &p.mq,   qbBar, h * D + 32, rl.qt * BQ, rl.row);
    } else {
      barArrive(qbBar);
    }
  }
  issueStage(0, 0);
  issueStage(1, 1);

  barWait(qbBar, 0);
  if (!rl.active) {
    int cs = 0; uint32_t cph = 0;
    for (int t = 0; t < tiles; ++t) {
      if (t + 2 < tiles) {
        int ns = (cs + 2) % NST;
        if (t >= 1) barWait(empty + ns, ((t + 2) / NST - 1) & 1);
        issueStage(ns, t + 2);
      }
      barWait(full + cs, cph);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
      if (++cs == NST) { cs = 0; cph ^= 1u; }
    }
    return;
  }

  const float qs = p.scale * LOG2E;
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
  half* qp16 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B + PL32);
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = ql + rr * 8, col = (tig ^ ((r >> 1) & 3)) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
    uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(asH2(u4[j]));
      if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
      u4[j] = pack2(f.x * qs, f.y * qs);
    }
    *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
  }
  {
    const int r = warp * 16 + (lane >> 1), ch = lane & 1, col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
    uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(asH2(u4[j]));
      if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
      u4[j] = pack2(f.x * qs, f.y * qs);
    }
    *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  const uint32_t bOffStage = (uint32_t)rl.bIdx * BIAS_B;
  const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kvBaseOff + (uint32_t)rl.sIdx * 2 * KV_B, 0), v0Base = k0Base + KV_B;
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd64_0 = (uint32_t)desc64(v0Base), vd32_0 = (uint32_t)desc32(v0Base + PL32);

  constexpr bool MAT_L = PV_HACC && APPROX;
  const uint32_t oOnesU = __shfl_sync(~0u, su(smem + L::O_ONES), 0);
  const uint32_t vd32Mat0 = MAT_L ? tokDesc32Mat0(v0Base + PL32, oOnesU) : 0u;
  TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0x05f405f4u;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0;
  constexpr bool PRE_B8 = (LF_TOK_7WG_B8_PRE != 0) && BIAS_E8;
#if LF_TOK_BIAS_HOIST
  uint32_t bA0 = 0u, bA1 = 0u, bF0 = 0u;
  if constexpr (BIAS_E8) {
    bA0 = su(smem) + bOffStage + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    bA1 = su(smem) + bOffStage + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0), "+r"(bA1));
  } else {
    bF0 = (uint32_t)(brow * 128 + ((bkb ^ (brow & 7)) << 4));
    asm volatile("" : "+r"(bF0));
  }
#else
  const uint32_t bRowOff0 = PRE_B8 ? (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4)) : 0u;
#endif
  uint32_t bRaw[4];
  auto loadRaw7 = [&](int s, uint32_t ph, uint32_t stOff) __attribute__((always_inline)) {
    barWait(full + s, ph);
#if LF_TOK_BIAS_HOIST
    ldsm4x(bRaw, bA0 + stOff);
#else
    ldsm4x(bRaw, su(smem) + stOff + bOffStage + bRowOff0);
#endif
  };

  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    constexpr int LAST_M = decltype(lastTag)::value;
    if (t + 2 < tiles) {
      int ns = cs + 2; if (ns >= NST) ns -= NST;
      if (t >= 1) barWait(empty + ns, ((t + 2) / NST - 1) & 1);
      issueStage(ns, t + 2);
    }
    uint32_t S[keys / 4];
    const uint32_t bS = su(smem) + cStOff + bOffStage;
    if constexpr (PRE_B8) {
      if constexpr (FIRST_M == 1) loadRaw7(cs, cph, cStOff);
      e4m3x4ToF16x2Pair(bRaw[0], S[0], S[2]);
      e4m3x4ToF16x2Pair(bRaw[1], S[1], S[3]);
      if constexpr (keys >= 32) {
        e4m3x4ToF16x2Pair(bRaw[2], S[4], S[6]);
        e4m3x4ToF16x2Pair(bRaw[3], S[5], S[7]);
      }
      if constexpr (keys >= 48) {
        uint32_t r4[4];
#if LF_TOK_BIAS_HOIST
        ldsm4x(r4, bA1 + cStOff);
#else
        ldsm4x(r4, bS + brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
#endif
        e4m3x4ToF16x2Pair(r4[0], S[8],  S[10]);
        e4m3x4ToF16x2Pair(r4[1], S[9],  S[11]);
        if constexpr (keys >= 64) {
          e4m3x4ToF16x2Pair(r4[2], S[12], S[14]);
          e4m3x4ToF16x2Pair(r4[3], S[13], S[15]);
        }
      }
    } else {
      barWait(full + cs, cph);
#if LF_TOK_BIAS_HOIST
      if constexpr (BIAS_E8) loadBiasKeysB8T<keys>(bA0 + cStOff, bA1 + cStOff, S);
      else loadBiasKeysF16T<keys>(bS, bF0, S);
#else
      loadBiasKeys<keys, BIAS_E8>(bS, brow, bkb, S);
#endif
    }
    if constexpr (LAST_M == 1) {
      constexpr int firstMask = TOK_MASK0<keys>;
#pragma unroll
      for (int nb = firstMask; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint32_t k64Lo = kd64_0 + cSD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + cSD);
    if constexpr (keys == 16) {
      mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2);
    } else if constexpr (keys == 32) {
      mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2);
    } else if constexpr (keys == 48) {
      mmaS48_SS(S, dq0, dk0); mmaS48_SS(S, dq1, dk1); mmaS48_SS(S, dq2, dk2);
    } else {
      mmaS_SS(S, dq0, dk0); mmaS_SS(S, dq1, dk1); mmaS_SS(S, dq2, dk2);
    }
    wgCommit(); wgWait0(); fenceR(S);
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
    const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
    const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
    const uint32_t v64Lo = vd64_0 + cSD, v32Lo = vd32_0 + cSD;
    [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
      z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
      z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
      z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
      if constexpr (!MAT_L) {
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      }
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      const uint64_t dv32K = MAT_L ? tokDesc32MatStep(vd32Mat0, cSD, kk) : (D32_HI | (uint64_t)(v32Lo + (uint32_t)(kk * 32)));
      acc.mma(z, D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64)), dv32K);
    }
    wgCommit();
    if constexpr (!MAT_L) {
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 32) {
        const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    }
    if constexpr (PRE_B8 && LAST_M == 0) {
      const int ns1 = (cs + 1 == NST) ? 0 : (cs + 1);
      const uint32_t ph1 = (cs + 1 == NST) ? (cph ^ 1u) : cph;
      const uint32_t stOff1 = (cs + 1 == NST) ? 0u : (cStOff + STAGE_B);
      loadRaw7(ns1, ph1, stOff1);
    }
    wgWait0(); fenceR(S); acc.fence();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
    if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
  };
  doStep(0, std::integral_constant<int, BK>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, BK>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  auto lastStep = [&](auto width) {
    doStep(tiles - 1, width, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
  };
  if constexpr (LAST_W == 0) {
    if ((n - 1) % BK < 32) lastStep(std::integral_constant<int, 32>{});
    else                   lastStep(std::integral_constant<int, 64>{});
  } else lastStep(std::integral_constant<int, LAST_W>{});

  if constexpr (MAT_L) {
    acc.extractL(l0, l1);
  } else {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  }
  const int q0 = rl.qt * BQ, i0 = q0 + ql, i1 = q0 + ql + 8;
  acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
  tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
#if LF_TOK_7WG_SHARED && LF_TOK_TAIL2
  const bool out8 = LAST_W == 0 ? p.outByte : E8;
#else
  constexpr bool out8 = E8;
#endif
  const float outSc = (!MAT_L && APPROX && PV_HACC) ? (out8 ? p.e8 * 512.f : 512.f) : (out8 ? p.e8 : 1.f);
  const float inv0 = outSc / l0, inv1 = outSc / l1;
  const size_t pitch = (size_t)4 * Wd;
  const half* gRow0 = p.qkvg + ((size_t)rl.row * n + (i0 < n ? i0 : n - 1)) * pitch + 3 * Wd + h * D;
  const half* gRow1 = p.qkvg + ((size_t)rl.row * n + (i1 < n ? i1 : n - 1)) * pitch + 3 * Wd + h * D;
  half* Ys = qp32 + (size_t)warp * 16 * D;
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  uint32_t outBad = 0u;
#if LF_CHAI_QKV_NOGATE
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    float g0x = 0.5f, g0y = 0.5f, g1x = 0.5f, g1y = 0.5f;
    if (!p.noGate) {
      const float2 a = __half22float2(__ldg(reinterpret_cast<const half2*>(gRow0 + e)));
      const float2 b = __half22float2(__ldg(reinterpret_cast<const half2*>(gRow1 + e)));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      g0x = sg(a.x); g0y = sg(a.y); g1x = sg(b.x); g1y = sg(b.y);
    }
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    if (out8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * g0x, op1 * inv0 * g0y);
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * g1x, op3 * inv1 * g1y);
      continue;
    }
    const half2 h0 = __floats2half2_rn(op0 * inv0 * g0x, op1 * inv0 * g0y);
    const half2 h1 = __floats2half2_rn(op2 * inv1 * g1x, op3 * inv1 * g1y);
    tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
    *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
  }
#else
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(__ldg(reinterpret_cast<const half2*>(gRow0 + e)));
    const float2 b = __half22float2(__ldg(reinterpret_cast<const half2*>(gRow1 + e)));
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if (out8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      continue;
    }
    const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
    const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
    *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
  }
#endif
  if (!out8) tokFlushOutH2<PV_HACC || APPROX>(outBad, p.pvOvf);
  __syncwarp();
  if (out8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)rl.row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
  }
#endif
}
#else
;
#endif


struct Lay7Wg60 {
  static constexpr int NST = 3;
  static constexpr int STAGE = 3 * BIAS_B + 3 * 2 * KV_B;       // 60 KiB (61,440 B): max(4B+4KV=56K, 3B+6KV=60K)
  static constexpr int QONLY = 7 * KV_B;                        // 42 KiB (43,008 B)
  static constexpr int QGS = NST * STAGE;                       // 180 KiB (184,320 B)
  static constexpr int BARS = QGS + QONLY;                      // 222 KiB (227,328 B)
  static constexpr int O_ONES = BARS + 256;                     // 512 B constant 1/512 plane for m64n24k16 (256B aligned)
  static constexpr int BYTES = O_ONES + 512 + 1024;             // 229,120 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                       // 896 thr (7 WGs x 72 regs = 504)
};
static_assert(Lay7Wg60::BYTES <= 232448, "tok90_7wgCoverK shared memory");

struct CtaTmpl7 {
  uint8_t actWgs, nBias;
  WgRole7 wg[7];
};

// Contiguous 7-WG cover templates: M7 (0..4, width 7), M5 (5..8, width 5), M8 (9..14, width 8).
// Covers QT=19 (M7+M7+M5 -> 14 CTAs/head = 224 CTAs = 2 waves on 114 SMs) and QT=22 (M7+M7+M8 -> 256 CTAs),
// plus QT=13 (M5+M8 -> 160 CTAs) and QT=16 (M8+M8 -> 192 CTAs).
__device__ __constant__ static const CtaTmpl7 kCover7[15] = {
  /*  0: M7[0] A=7 nB=4 nS=2 */ { 7, 4, { {1,0,0,0,0,1,0,0}, {1,0,1,1,0,1,1,1}, {1,0,2,2,0,1,2,2}, {1,0,3,3,0,1,3,3}, {1,1,0,0,1,2,0,0}, {1,1,1,1,1,2,1,1}, {1,1,2,2,1,0,0,0} } },
  /*  1: M7[1] A=7 nB=4 nS=2 */ { 7, 4, { {1,0,4,1,0,1,0,3}, {1,0,5,2,0,1,1,4}, {1,0,6,3,0,1,2,5}, {1,1,3,0,1,1,3,6}, {1,1,4,1,1,2,0,0}, {1,1,5,2,1,2,1,1}, {1,1,6,3,1,0,0,0} } },
  /*  2: M7[2] A=7 nB=3 nS=3 */ { 7, 3, { {1,2,0,0,0,1,0,0}, {1,2,1,1,0,1,1,1}, {1,2,2,2,0,1,2,2}, {1,3,0,0,1,2,0,2}, {1,3,1,1,1,2,1,3}, {1,4,0,0,2,2,2,4}, {1,4,1,1,2,0,0,0} } },
  /*  3: M7[3] A=7 nB=3 nS=3 */ { 7, 3, { {1,2,3,1,0,1,0,2}, {1,2,4,2,0,1,1,3}, {1,3,2,0,1,1,2,4}, {1,3,3,1,1,2,0,2}, {1,3,4,2,1,2,1,3}, {1,4,2,0,2,2,2,4}, {1,4,3,1,2,0,0,0} } },
  /*  4: M7[4] A=7 nB=3 nS=3 */ { 7, 3, { {1,2,5,1,0,1,0,4}, {1,2,6,2,0,1,1,5}, {1,3,5,1,1,1,2,6}, {1,3,6,2,1,2,0,2}, {1,4,4,0,2,2,1,3}, {1,4,5,1,2,2,2,4}, {1,4,6,2,2,0,0,0} } },
  /*  5: M5[0] A=7 nB=4 nS=2 */ { 7, 4, { {1,0,0,0,0,1,0,0}, {1,0,1,1,0,1,1,1}, {1,0,2,2,0,1,2,2}, {1,0,3,3,0,1,3,3}, {1,1,0,0,1,2,0,0}, {1,1,1,1,1,2,1,1}, {1,1,2,2,1,0,0,0} } },
  /*  6: M5[1] A=6 nB=3 nS=3 */ { 6, 3, { {1,0,4,2,0,1,0,2}, {1,1,3,1,1,1,1,3}, {1,1,4,2,1,1,2,4}, {1,2,2,0,2,2,0,0}, {1,2,3,1,2,2,1,1}, {1,2,4,2,2,2,2,2}, {0,0,0,0,0,0,0,0} } },
  /*  7: M5[2] A=6 nB=2 nS=3 */ { 6, 2, { {1,2,0,0,0,1,0,0}, {1,2,1,1,0,1,1,1}, {1,3,0,0,1,2,0,2}, {1,3,1,1,1,2,1,3}, {1,4,0,0,2,2,2,4}, {1,4,1,1,2,0,0,0}, {0,0,0,0,0,0,0,0} } },
  /*  8: M5[3] A=6 nB=3 nS=2 */ { 6, 3, { {1,3,2,0,0,1,0,2}, {1,3,3,1,0,1,1,3}, {1,3,4,2,0,1,2,4}, {1,4,2,0,1,2,0,3}, {1,4,3,1,1,2,1,4}, {1,4,4,2,1,0,0,0}, {0,0,0,0,0,0,0,0} } },
  /*  9: M8[0] A=6 nB=3 nS=2 */ { 6, 3, { {1,0,0,0,0,1,0,0}, {1,0,1,1,0,1,1,1}, {1,0,2,2,0,1,2,2}, {1,1,0,0,1,2,0,0}, {1,1,1,1,1,2,1,1}, {1,1,2,2,1,0,0,0}, {0,0,0,0,0,0,0,0} } },
  /* 10: M8[1] A=6 nB=3 nS=2 */ { 6, 3, { {1,0,3,0,0,1,0,3}, {1,0,4,1,0,1,1,4}, {1,0,5,2,0,1,2,5}, {1,1,3,0,1,2,0,0}, {1,1,4,1,1,2,1,1}, {1,1,5,2,1,0,0,0}, {0,0,0,0,0,0,0,0} } },
  /* 11: M8[2] A=7 nB=3 nS=3 */ { 7, 3, { {1,0,6,1,0,1,0,5}, {1,0,7,2,0,1,1,6}, {1,1,6,1,1,1,2,7}, {1,1,7,2,1,2,0,0}, {1,2,5,0,2,2,1,1}, {1,2,6,1,2,2,2,2}, {1,2,7,2,2,0,0,0} } },
  /* 12: M8[3] A=7 nB=3 nS=3 */ { 7, 3, { {1,2,0,0,0,1,0,0}, {1,2,1,1,0,1,1,1}, {1,2,2,2,0,1,2,2}, {1,3,0,0,1,2,0,2}, {1,3,1,1,1,2,1,3}, {1,4,0,0,2,2,2,4}, {1,4,1,1,2,0,0,0} } },
  /* 13: M8[4] A=7 nB=3 nS=3 */ { 7, 3, { {1,2,3,1,0,1,0,2}, {1,2,4,2,0,1,1,3}, {1,3,2,0,1,1,2,4}, {1,3,3,1,1,2,0,2}, {1,3,4,2,1,2,1,3}, {1,4,2,0,2,2,2,4}, {1,4,3,1,2,0,0,0} } },
  /* 14: M8[5] A=7 nB=4 nS=2 */ { 7, 4, { {1,3,5,1,0,1,0,4}, {1,3,6,2,0,1,1,5}, {1,3,7,3,0,1,2,6}, {1,4,4,0,1,1,3,7}, {1,4,5,1,1,2,0,3}, {1,4,6,2,1,2,1,4}, {1,4,7,3,1,0,0,0} } },
};
#if LF_FL90
FL90_DEVI void decodeCover7(int loc, int perH, int& tmpl, int& qBase) {
  if (perH == 14) {        // QT=19: M7 + M7 + M5
    if (loc < 5)       { tmpl = loc; qBase = 0; }
    else if (loc < 10) { tmpl = loc - 5; qBase = 7; }
    else               { tmpl = 5 + (loc - 10); qBase = 14; }
  } else if (perH == 16) { // QT=22: M7 + M7 + M8
    if (loc < 5)       { tmpl = loc; qBase = 0; }
    else if (loc < 10) { tmpl = loc - 5; qBase = 7; }
    else               { tmpl = 9 + (loc - 10); qBase = 14; }
  } else if (perH == 12) { // QT=16: M8 + M8
    if (loc < 6)       { tmpl = 9 + loc; qBase = 0; }
    else               { tmpl = 9 + (loc - 6); qBase = 8; }
  } else {                 // QT=13: M5 + M8 (perH == 10)
    if (loc < 4)       { tmpl = 5 + loc; qBase = 0; }
    else               { tmpl = 9 + (loc - 4); qBase = 5; }
  }
}
#endif

template <bool E8, int LAST_W, bool PV_HACC = false, bool PIPE = false, bool APPROX = false>
__global__ void __launch_bounds__(Lay7Wg60::THREADS, 1) tok90_7wgCoverK(const __grid_constant__ SixWgParams p)
#if LF_OWN(3)
{
#if LF_FL90
  using L = Lay7Wg60;
  constexpr int NST = L::NST;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_7wgCoverK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, warp = (tid >> 5) & 3;
  const int g = lane >> 2, tig = lane & 3, n = p.n, tiles = (n + BK - 1) / BK;
  const bool wgLead = ((tid & 127) == 0);
  uint32_t bOffStage, k0Base, v0Base;
  uint32_t tmaPack;
  {
    const int item = (int)blockIdx.x;
    const int h = item / p.perH, loc = item - h * p.perH;
    int tmpl, qBase;
    decodeCover7(loc, p.perH, tmpl, qBase);
    const int actWgs = (int)kCover7[tmpl].actWgs;
    const int nBias  = (int)kCover7[tmpl].nBias;
    const WgRole7 rl = kCover7[tmpl].wg[wg];
    if (tid == 0) {
      for (int s = 0; s < NST; ++s) { barInit(full + s, actWgs); barInit(empty + s, 4 * actWgs); }
      barInit(qFull, actWgs);
      barInit(gFull, actWgs);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if constexpr (PV_HACC && APPROX) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::O_ONES)[tid] = 0x18001800u;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();
    PDL_WAIT(); PDL_TRIGGER();
    if (!rl.active) return;

    const int qt = qBase + (int)rl.qt;
    const int tmaCoord = (rl.tmaKind == 1) ? (qBase + (int)rl.tmaCoord) : (int)rl.tmaCoord;
    tmaPack = (uint32_t)rl.tmaKind | ((uint32_t)rl.tmaSlot << 2) | ((uint32_t)tmaCoord << 4)
            | ((uint32_t)nBias << 10) | ((uint32_t)h << 13) | ((uint32_t)qt << 18) | ((uint32_t)rl.row << 24);
    bOffStage = (uint32_t)rl.bIdx * BIAS_B;
    k0Base = __shfl_sync(~0u, su(smem) + (uint32_t)(nBias * BIAS_B) + (uint32_t)rl.sIdx * 2 * KV_B, 0);
    v0Base = k0Base + KV_B;

    if (wgLead) {
      const uint32_t qDst = su(smem) + L::QGS + wg * KV_B;
      barExpect(qFull, KV_B);
      tma3(qDst,        &p.mq32, qFull, h * D,      qt * BQ, rl.row);
      tma3(qDst + PL32, &p.mq,   qFull, h * D + 32, qt * BQ, rl.row);
    }
  }

  auto issueStage = [&](int s, int t) __attribute__((always_inline)) {
    if (!wgLead) return;
    const uint32_t st = su(smem) + (uint32_t)s * (uint32_t)L::STAGE;
    const int tk = (int)(tmaPack & 3u), ts = (int)((tmaPack >> 2) & 3u);
    const int tc = (int)((tmaPack >> 4) & 63u), nB = (int)((tmaPack >> 10) & 7u), hh = (int)((tmaPack >> 13) & 31u);
    if (tk == 1) {
      barExpect(full + s, BIAS_B);
      tma3(st + (uint32_t)ts * BIAS_B, &p.mb, full + s, t * BK, tc * BQ, hh);
    } else if (tk == 2) {
      const int Wd = p.heads * D;
      barExpect(full + s, 2 * KV_B);
      const uint32_t dst = st + (uint32_t)nB * BIAS_B + (uint32_t)ts * 2 * KV_B;
      tma3(dst,               &p.mq32, full + s, Wd + hh * D,          t * BK, tc);
      tma3(dst + PL32,        &p.mq,   full + s, Wd + hh * D + 32,     t * BK, tc);
      tma3(dst + KV_B,        &p.mq32, full + s, 2 * Wd + hh * D,      t * BK, tc);
      tma3(dst + KV_B + PL32, &p.mq,   full + s, 2 * Wd + hh * D + 32, t * BK, tc);
    } else {
      barArrive(full + s);
    }
  };

  issueStage(0, 0);
  issueStage(1, 1);

  barWait(qFull, 0);
  {
    const float qs = p.scale * LOG2E;
    const int ql = warp * 16 + g, hh = (int)((tmaPack >> 13) & 31u);
    const float* qb = p.qBias ? (p.qBias + hh * D) : nullptr;
    half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B);
    half* qp16 = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B + PL32);
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int r = ql + rr * 8, col = (tig ^ ((r >> 1) & 3)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
    }
    {
      const int r = warp * 16 + (lane >> 1), ch = lane & 1, col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
      uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(asH2(u4[j]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
        u4[j] = pack2(f.x * qs, f.y * qs);
      }
      *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * KV_B, 0);
  const uint32_t dq64_0 = (uint32_t)desc64(qBaseU), dq32_0 = (uint32_t)desc32(qBaseU + PL32);
  const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
  const uint32_t vd64_0 = (uint32_t)desc64(v0Base), vd32_0 = (uint32_t)desc32(v0Base + PL32);

  // 7-WG producerless kernel runs at 72 regs/thr; m64n24k16 triggers ptxas C7512 serialization (+4 ms at L=1200).
  constexpr bool MAT_L = false;
  const uint32_t oOnesU = __shfl_sync(~0u, su(smem + L::O_ONES), 0);
  const uint32_t vd32Mat0 = MAT_L ? tokDesc32Mat0(v0Base + PL32, oOnesU) : 0u;
  TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0x05f405f4u;
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0;
  auto advC = [&](int& s, uint32_t& ph, uint32_t& so, uint32_t& sd) __attribute__((always_inline)) {
    if (++s == NST) { s = 0; ph ^= 1u; so = 0u; sd = 0u; }
    else { so += STAGE_B; sd += STAGE_D; }
  };
  auto loadQK = [&](int t, int s, uint32_t ph, uint32_t stOff, uint32_t sD, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int LAST_M = decltype(lastTag)::value;
    barWait(full + s, ph);
    const uint32_t bS = su(smem) + stOff + bOffStage;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (LAST_M == 1) {
      constexpr int firstMask = TOK_MASK0<keys>;
#pragma unroll
      for (int nb = firstMask; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dq0 = D64_HI | (uint64_t)dq64_0, dq1 = D64_HI | (uint64_t)(dq64_0 + 2u), dq2 = D32_HI | (uint64_t)dq32_0;
    const uint32_t k64Lo = kd64_0 + sD;
    const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
    const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + sD);
    if constexpr (keys == 16) {
      mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2);
    } else if constexpr (keys == 32) {
      mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2);
    } else if constexpr (keys == 48) {
      mmaS48_SS(S, dq0, dk0); mmaS48_SS(S, dq1, dk1); mmaS48_SS(S, dq2, dk2);
    } else {
      mmaS_SS(S, dq0, dk0); mmaS_SS(S, dq1, dk1); mmaS_SS(S, dq2, dk2);
    }
    wgCommit();
  };
  auto pvFromS = [&](auto& S, uint32_t sD, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    constexpr int FIRST_M = decltype(firstTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
    const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
    const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
    const uint32_t v64Lo = vd64_0 + sD, v32Lo = vd32_0 + sD;
    [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
      z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
      z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
      z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
      if constexpr (!MAT_L) {
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      }
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      const uint64_t dv32K = MAT_L ? tokDesc32MatStep(vd32Mat0, sD, kk) : (D32_HI | (uint64_t)(v32Lo + (uint32_t)(kk * 32)));
      acc.mma(z, D64_HI | (uint64_t)(v64Lo + (uint32_t)(kk * 64)), dv32K);
    }
    wgCommit();
    if constexpr (!MAT_L) {
      float p0, p1;
      if constexpr (keys == 16) {
        const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]);
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 32) {
        const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1]));
        p0 = fa.x + fa.y; p1 = fb.x + fb.y;
      } else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    }
  };
  constexpr auto F1 = std::integral_constant<int, 1>{};
  constexpr auto F0 = std::integral_constant<int, 0>{};
  constexpr auto L1 = std::integral_constant<int, 1>{};
  constexpr auto L0 = std::integral_constant<int, 0>{};
  if constexpr (PIPE) {
    // 1-tile-delayed refill of stage ps=(cs+2)%3 (released 1 full tile earlier -> 0-cycle empty wait, no inter-WG lockstep).
    issueStage(2, 2);
    uint32_t carry[BK / 4];
    auto stepPipe = [&](int t, auto curW, auto nxtW, auto firstTag, auto nxtLastTag, auto refTag) __attribute__((always_inline)) {
      constexpr int N = decltype(curW)::value, N2 = decltype(nxtW)::value, REF = decltype(refTag)::value;
      uint32_t S[N / 4];
#pragma unroll
      for (int i = 0; i < N / 4; ++i) S[i] = carry[i];
      pvFromS(S, cSD, curW, firstTag);
      if constexpr (REF != 0) {
        if (wgLead) {
          const int ps = (cs == 0) ? 2 : (cs - 1);
          barWait(empty + ps, (uint32_t)(((t - 1) / NST) & 1));
          if constexpr (REF == 1) {
            issueStage(ps, t + 2);
          } else {
            const int hh = (int)((tmaPack >> 13) & 31u), qt = (int)((tmaPack >> 18) & 63u), rw = (int)((tmaPack >> 24) & 7u);
            barExpect(gFull, KV_B);
            tma3(su(smem) + (uint32_t)ps * STAGE_B + wg * KV_B, &p.mg, gFull, 3 * p.heads * D + hh * D, qt * BQ, rw);
          }
        }
      }
      int ns = cs; uint32_t nph = cph, nStOff = cStOff, nSD = cSD; advC(ns, nph, nStOff, nSD);
      if constexpr (N2 > 0) {
        uint32_t next[N2 / 4];
        loadQK(t + 1, ns, nph, nStOff, nSD, next, nxtW, nxtLastTag);
        wgWait1(); fenceR(S); acc.fence();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
        wgWait0(); fenceR(next);
#pragma unroll
        for (int i = 0; i < N2 / 4; ++i) carry[i] = next[i];
      } else {
        wgWait0(); fenceR(S); acc.fence();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
      }
      cs = ns; cph = nph; cStOff = nStOff; cSD = nSD;
    };
    constexpr auto R0 = std::integral_constant<int, 0>{};
    constexpr auto R1 = std::integral_constant<int, 1>{};
    constexpr auto R2 = std::integral_constant<int, 2>{};
    loadQK(0, cs, cph, cStOff, cSD, carry, std::integral_constant<int, BK>{}, L0);
    wgWait0(); fenceR(carry);
    stepPipe(0, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F1, L0, R0);
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t) stepPipe(t, std::integral_constant<int, BK>{}, std::integral_constant<int, BK>{}, F0, L0, R1);
    stepPipe(tiles - 2, std::integral_constant<int, BK>{}, std::integral_constant<int, LAST_W>{}, F0, L1, R2);
    stepPipe(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, F0, L0, R0);
  } else {
    auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value;
      if (wgLead && t + 2 < tiles) {
        int ns = cs + 2; if (ns >= NST) ns -= NST;
        if (t >= 1) barWait(empty + ns, ((t + 2) / NST - 1) & 1);
        issueStage(ns, t + 2);
      }
      uint32_t S[keys / 4];
      loadQK(t, cs, cph, cStOff, cSD, S, keysTag, lastTag);
      wgWait0(); fenceR(S);
      pvFromS(S, cSD, keysTag, firstTag);
      wgWait0(); fenceR(S); acc.fence();
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
      if (wgLead && t == tiles - 3) {
        const int hh = (int)((tmaPack >> 13) & 31u), qt = (int)((tmaPack >> 18) & 63u), rw = (int)((tmaPack >> 24) & 7u);
        barWait(empty + cs, cph);
        barExpect(gFull, KV_B);
        tma3(su(smem) + cStOff + wg * KV_B, &p.mg, gFull, 3 * p.heads * D + hh * D, qt * BQ, rw);
      }
      advC(cs, cph, cStOff, cSD);
    };
    doStep(0, std::integral_constant<int, BK>{}, F1, L0);
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, BK>{}, F0, L0);
    doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, F0, L1);
  }

  if constexpr (MAT_L) {
    acc.extractL(l0, l1);
  } else {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  }
  const int hh = (int)((tmaPack >> 13) & 31u), qt = (int)((tmaPack >> 18) & 63u), rw = (int)((tmaPack >> 24) & 7u);
  const int ql = warp * 16 + g, q0 = qt * BQ, i0 = q0 + ql, i1 = q0 + ql + 8;
  acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
  tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float outSc = (!MAT_L && APPROX && PV_HACC) ? (E8 ? p.e8 * 512.f : 512.f) : (E8 ? p.e8 : 1.f);
  const float inv0 = outSc / l0, inv1 = outSc / l1;
  barWait(gFull, 0);
  const half* gRow0 = reinterpret_cast<const half*>(smem + cStOff + wg * KV_B) + ql * D;
  const half* gRow1 = gRow0 + 8 * D;
  half* Ys = reinterpret_cast<half*>(smem + L::QGS + wg * KV_B) + (size_t)warp * 16 * D;
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  uint32_t outBad = 0u;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(gRow0 + e));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(gRow1 + e));
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      continue;
    }
    const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
    const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
    *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
  }
  tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)rw * p.outRowStride + (size_t)i * p.outPosStride + hh * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = q0 + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)rw * p.outRowStride + (size_t)i * p.outPosStride + hh * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
  }
#endif
}
#else
;
#endif


// The two dispatch blocks in run2x2 below require usePvHacc. It is always false in the
// inline EF2 build. Keep these kernels in AF3 and the separate token translation unit.
#if defined(LF_TOK90_TU) || !defined(LF_EF2_BUILD)
// 5-sample x 2-Q-tile bias-stationary SW128 token attention (5 consumer WGs x 88 regs + 1 producer WG x 40 regs).
// Single {48,64,5} SW128 TMA boxes for Q/K/V, untouched [48,56) ONES holes (0x18001800 = 1/512) under APPROX=true,
// 5-sample x 1-Q-tile SW128 token attention (QT=7 -> 112 CTAs exact 1 wave on 114 SMs at L=400).
// 1 producer WG + 5 consumer WGs (1 sample per WG), NB=2 bias ring, NKV=4 K/V ring, full PV(t) + Bias/QK(t+1) overlap.
struct Lay5s1q {
  static constexpr int NB = 2;
  static constexpr int NKV = 4;
  static constexpr int PLANE128 = 8192;
  static constexpr int BIAS_RING = NB * BIAS_B;                          // 16,384 B (offset 0, 1024-aligned)
  static constexpr int KV_SLOT = 5 * PLANE128;                           // 40,960 B (1024-aligned)
  static constexpr int KV_TX = 5 * KV_B;                                 // 30,720 B
  static constexpr int KV_OFF = BIAS_RING;                               // 16,384 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;                   // 180,224 B
  static constexpr int QONLY = KV_SLOT;                                  // 40,960 B
  static constexpr int BARS = Q_OFF + QONLY;                             // 221,184 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 2) * 8 + 1024; // 222,320 B <= 232,448 B
  static constexpr int THREADS = 6 * 128;
};
static_assert(Lay5s1q::BYTES <= 232448, "Lay5s1q smem");

template <bool E8, int LAST_W, bool PV_HACC = true, bool APPROX = false>
__global__ void __launch_bounds__(Lay5s1q::THREADS, 1) tok90_5s1qK(const __grid_constant__ Params p)
#if LF_OWN(1)
{
#if LF_FL90
  static_assert(!APPROX || PV_HACC, "tok90_5s1qK APPROX requires PV_HACC");
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s1qK LAST_W");
  using L = Lay5s1q;
  constexpr int NB = L::NB, NKV = L::NKV;
  constexpr bool MAT_L = PV_HACC && APPROX;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* gFull   = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  if constexpr (MAT_L) {
    for (int idx = tid; idx < NKV * 5 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
      const int pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + L::KV_OFF + sp * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x18001800u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NB; ++s)  { barInit(bFull + s, 1);  barInit(bEmpty + s, 20); }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / QT, qt = item - h * QT;
  if (p.biasPre && tid == 640) {
    barExpect(bFull + 0, BIAS_B);
    tma3(su(smem) + 0u, &p.mb, bFull + 0, 0, qt * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      barExpect(qFull, L::KV_TX);
      tma3(su(smem) + L::Q_OFF, &p.mq32, qFull, h * D, qt * BQ, 0);
      uint32_t ku = 0, kph = 0, bph = 0;
      int ks = 0, bs = 0;
      auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + h * D, t * BK, 0);
        advK();
        if (t > 0 || !p.biasPre) {
          if (t >= NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt * BQ, h);
        }
        if (++bs == NB) { bs = 0; bph ^= 1u; }
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + h * D, t * BK, 0);
        advK();
      }
      if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
      barExpect(gFull, L::KV_TX);
      tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, gFull, 3 * Wd + h * D, qt * BQ, 0);
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const uint32_t kd0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + wg * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t qBaseU = smBase + (uint32_t)(L::Q_OFF + wg * L::PLANE128);
  const uint64_t dq0 = D128_HI | (uint64_t)((qBaseU >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  uint8_t* qp = smem + L::Q_OFF + wg * L::PLANE128;
  half* Ys = reinterpret_cast<half*>(qp + warp * 1536);

  barWait(qFull, 0);
  {
    const int ltid = tid & 127;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int sec = ltid + 128 * j;
      const int r = sec / 6, c = sec - r * 6;
      const int pChunk = c ^ (r & 7);
      uint4* ptr = reinterpret_cast<uint4*>(qp + r * 128 + (pChunk << 4));
      uint4 v = *ptr;
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(asH2(u4[k]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + c * 8 + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
        u4[k] = pack2(f.x * qs, f.y * qs);
      }
      *ptr = v;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), thresh{};
  uint32_t bFold = 0x05f405f4u;
  int cks = 0; uint32_t ckph = 0u;
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };

  auto loadBiasSlot = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + bs, bph);
    const uint32_t bS = smBase + (uint32_t)bs * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(bEmpty + bs);
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQKSlot = [&](uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t dk0 = D128_HI | (uint64_t)(kd0 + kSD);
    if constexpr (keys == 16)      { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq0 + 2ull, dk0 + 2ull); mmaSTail_SS(S, dq0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq0 + 2ull, dk0 + 2ull); mmaSHalf_SS(S, dq0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0);   mmaS48_SS(S, dq0 + 2ull, dk0 + 2ull);   mmaS48_SS(S, dq0 + 4ull, dk0 + 4ull); }
    else                           { mmaS_SS(S, dq0, dk0);     mmaS_SS(S, dq0 + 2ull, dk0 + 2ull);     mmaS_SS(S, dq0 + 4ull, dk0 + 4ull); }
    wgCommit();
  };
  auto doSoftPV = [&](uint32_t v128Lo, int vSlot, uint32_t vPh, auto& S, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, thresh, bFold, acc, l0, l1);
    const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
    const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
    [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
      z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
      z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
      z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
      if constexpr (!MAT_L) {
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      }
      if (kk == 0) barWait(kvFull + vSlot, vPh);
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      acc.mma128(z, D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128)));
    }
    wgCommit();
    if constexpr (!MAT_L) {
      float p0, p1;
      if constexpr (keys == 16) { const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
      else if constexpr (keys == 32) { const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1])); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
      else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    }
  };
  auto doOverlap = [&](int t, auto& Scur, auto& Snxt, auto curKeysTag, auto firstTag, auto nxtKeysTag, auto nxtLastTag) __attribute__((always_inline)) {
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const int kSlotN = cks; const uint32_t kPhN = ckph; advCK();
    const int bSlotN = (t + 1) & 1; const uint32_t bPhN = (uint32_t)(((t + 1) >> 1) & 1);
    doSoftPV(kd0 + (uint32_t)vSlot * KV_D, vSlot, vPh, Scur, curKeysTag, firstTag);
    loadBiasSlot(bSlotN, bPhN, t + 1, Snxt, nxtKeysTag, nxtLastTag);
    barWait(kvFull + kSlotN, kPhN);
    runQKSlot((uint32_t)kSlotN * KV_D, Snxt, nxtKeysTag);
    wgWait1(); fenceR(Scur); acc.fence();
    if (lane == 0) barArrive(kvEmpty + vSlot);
    wgWait0(); fenceR(Snxt);
    if (lane == 0) barArrive(kvEmpty + kSlotN);
  };
  auto doFinalPV = [&](auto& SL, auto lastKeysTag) __attribute__((always_inline)) {
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    doSoftPV(kd0 + (uint32_t)vSlot * KV_D, vSlot, vPh, SL, lastKeysTag, std::integral_constant<int, 0>{});
    wgWait0(); fenceR(SL); acc.fence();
    if (lane == 0) barArrive(kvEmpty + vSlot);
  };

  uint32_t S0[16], S1[16], SL[LAST_W / 4];
  {
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    loadBiasSlot(0, 0u, 0, S0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
    barWait(kvFull + kSlot, kPh);
    runQKSlot((uint32_t)kSlot * KV_D, S0, std::integral_constant<int, 64>{});
    wgWait0(); fenceR(S0);
    if (lane == 0) barArrive(kvEmpty + kSlot);
  }
  if (tiles == 2) {
    doOverlap(0, S0, SL, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 1>{});
  } else {
    doOverlap(0, S0, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
#pragma unroll
    for (int i = 0; i < 16; ++i) S0[i] = S1[i];
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t) {
      doOverlap(t, S0, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
#pragma unroll
      for (int i = 0; i < 16; ++i) S0[i] = S1[i];
    }
    doOverlap(tiles - 2, S0, SL, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 1>{});
  }
  doFinalPV(SL, std::integral_constant<int, LAST_W>{});

  const int gs = cks;
  barWait(gFull, 0);
  const half* Gs = reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs * L::KV_SLOT + wg * KV_B);
  const int qOff = qt * BQ;
  if constexpr (MAT_L) {
    acc.extractL(l0, l1);
  } else {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  }
  const int i0 = qOff + ql, i1 = i0 + 8;
  acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
  tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float invNum = E8 ? p.e8 : 1.f;
  const float inv0 = invNum / l0, inv1 = invNum / l1;
  uint32_t outBad = 0u;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      continue;
    }
    const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
    const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
    *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
  }
  tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)wg * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)wg * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
  }
#endif
}
#else
;
#endif

// Mixed 2-sample/3-bias (+ one 3-sample/2-bias) 112-CTA schedule for QT=7 (L=385..448, 35 (sample,qt) pairs/head).
// Cuts per-head K/V streams 35->15 (total 16b TMA payload 3752->2800 KiB incl Q/G) on the exact same 112 CTAs x 5 WGs.
// Table-free register decode (0 LDG, STACK=0, LOCAL=0):
//   blk 0: S={0,1,2}, B={0,6},   WGs [A0,B0,C0,A6,B6] -> Y=0x54210
//   blk 1: S={2,3},   B={1,2,3}, WGs [C1,C2,C3,D2,D3] -> Y=0x95840, r1Off=1
//   blk 2: S={1,2},   B={4,5,6}, WGs [B4,B5,C4,C5,C6] -> Y=0x95140, r1Off=0
//   blk 3: S={0,4},   B={3,4,5}, WGs [A3,A4,A5,E3,E4] -> Y=0x51840, r1Off=0 (stride-4 2-plane TMA!)
//   blk 4: S={0,1},   B={1,2,3}, WGs [A1,A2,B1,B2,B3] -> Y=0x95140, r1Off=0
//   blk 5: S={3,4},   B={4,5,6}, WGs [D4,D5,D6,E5,E6] -> Y=0x95840, r1Off=1
//   blk 6: S={3,4},   B={0,1,2}, WGs [D0,D1,E0,E1,E2] -> Y=0x95140, r1Off=0

struct M32Params : Params {
  CUtensorMap mb3;   // bias {64, 192, 1} SW128
  CUtensorMap mq2q;  // qkvg {48, 128, 1} SW128 (2 consecutive query tiles)
  CUtensorMap mq3q;  // qkvg {48, 192, 1} SW128 (3 consecutive query tiles)
  CUtensorMap mg2q;  // qkvg {48, 128, 1} unswizzled (2 consecutive gate tiles)
  CUtensorMap mg3q;  // qkvg {48, 192, 1} unswizzled (3 consecutive gate tiles)
  CUtensorMap mg3s;  // qkvg {48, 64, 3} unswizzled (3 consecutive sample gate tiles; pm.mg reused as {48, 64, 2})
};

struct Lay5sM32 {
  static constexpr int NB = 2;
  static constexpr int NKV = 4;
  static constexpr int PLANE128 = 8192;
  static constexpr int BIAS_SLOT = 3 * BIAS_B;                           // 24,576 B (1024-aligned)
  static constexpr int BIAS_RING = NB * BIAS_SLOT;                       // 49,152 B
  static constexpr int KV_SLOT = 3 * PLANE128;                           // 24,576 B (1024-aligned)
  static constexpr int KV_OFF = BIAS_RING;                               // 49,152 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;                   // 147,456 B
  static constexpr int QONLY = 5 * PLANE128;                             // 40,960 B
  static constexpr int G_OFF = Q_OFF + QONLY;                            // 188,416 B
  static constexpr int GONLY = 5 * KV_B;                                 // 30,720 B
  static constexpr int BARS = G_OFF + GONLY;                             // 219,136 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 2) * 8 + 1024; // 220,272 B <= 232,448 B
  static constexpr int THREADS = 6 * 128;
};
static_assert(Lay5sM32::BYTES <= 232448, "Lay5sM32 smem");

template <bool E8, int LAST_W, bool PV_HACC = true, bool APPROX = false>
__global__ void __launch_bounds__(Lay5sM32::THREADS, 1) tok90_m32K(const __grid_constant__ M32Params p)
#if LF_OWN(1)
{
#if LF_FL90
  static_assert(!APPROX || PV_HACC, "tok90_m32K APPROX requires PV_HACC");
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_m32K LAST_W");
  using L = Lay5sM32;
  constexpr int NB = L::NB, NKV = L::NKV;
  constexpr bool MAT_L = PV_HACC && APPROX;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* gFull   = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  if constexpr (MAT_L) {
    for (int idx = tid; idx < NKV * 3 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
      const int pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + L::KV_OFF + sp * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x18001800u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NB; ++s)  { barInit(bFull + s, 1);  barInit(bEmpty + s, 20); }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / 7, blkIdx = item - h * 7;
  const uint32_t sh = 4u * (uint32_t)blkIdx;
  const int nB = 3 - (blkIdx == 0);
  const int bQ0 = (int)((0x00413410u >> sh) & 7u);
  const int nS = 5 - nB, sContig = (blkIdx != 3);
  const int s0 = (int)((0x03300120u >> sh) & 3u);
  const int s1 = s0 + (blkIdx == 3 ? 4 : 1);
  const int r1Off = ((blkIdx & 3) == 1);
  const uint32_t my = (blkIdx == 0) ? 0x54210u : (blkIdx == 3) ? 0x51840u : ((blkIdx & 1) ? 0x95840u : 0x95140u);
  if (p.biasPre && tid == 640) {
    barExpect(bFull + 0, (uint32_t)nB * BIAS_B);
    if (nB == 3) {
      tma3(su(smem), &p.mb3, bFull + 0, 0, bQ0 * BQ, h);
    } else {
      tma3(su(smem),          &p.mb, bFull + 0, 0, 0,      h);
      tma3(su(smem) + BIAS_B, &p.mb, bFull + 0, 0, 6 * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t smU = su(smem);
      const uint32_t kvTx = (uint32_t)nS * KV_B;
      const uint32_t bTx  = (uint32_t)nB * BIAS_B;
      barExpect(qFull, 5u * KV_B);
      if (nS == 3) {
        tma3(smU + L::Q_OFF,                      &p.mq,   qFull, h * D, 0,      0);
        tma3(smU + L::Q_OFF + 3u * L::PLANE128,   &p.mq32, qFull, h * D, 6 * BQ, 0);
      } else if (blkIdx & 1) {
        tma3(smU + L::Q_OFF,                      &p.mq3q, qFull, h * D, bQ0 * BQ,           s0);
        tma3(smU + L::Q_OFF + 3u * L::PLANE128,   &p.mq2q, qFull, h * D, (bQ0 + r1Off) * BQ, s1);
      } else {
        tma3(smU + L::Q_OFF,                      &p.mq2q, qFull, h * D, bQ0 * BQ,           s0);
        tma3(smU + L::Q_OFF + 2u * L::PLANE128,   &p.mq3q, qFull, h * D, (bQ0 + r1Off) * BQ, s1);
      }
      auto issueKv = [&](uint32_t dst, uint64_t* bar, int colOff, int t) __attribute__((always_inline)) {
        if (nS == 3)      tma3(dst, &p.mq,   bar, colOff, t * BK, s0);
        else if (sContig) tma3(dst, &p.mq32, bar, colOff, t * BK, s0);
        else              tma3(dst, &p.mq48, bar, colOff, t * BK, 0);
      };
      uint32_t ku = 0, kph = 0, bph = 0;
      int ks = 0, bs = 0;
      auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, kvTx);
        issueKv(smU + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, kvFull + ks, Wd + h * D, t);
        advK();
        if (t > 0 || !p.biasPre) {
          if (t >= NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, bTx);
          const uint32_t bDst = smU + (uint32_t)bs * L::BIAS_SLOT;
          if (nB == 3) {
            tma3(bDst, &p.mb3, bFull + bs, t * BK, bQ0 * BQ, h);
          } else {
            tma3(bDst,          &p.mb, bFull + bs, t * BK, 0,      h);
            tma3(bDst + BIAS_B, &p.mb, bFull + bs, t * BK, 6 * BQ, h);
          }
        }
        if (++bs == NB) { bs = 0; bph ^= 1u; }
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, kvTx);
        issueKv(smU + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, kvFull + ks, 2 * Wd + h * D, t);
        advK();
      }
      barExpect(gFull, 5u * KV_B);
      if (nS == 3) {
        tma3(smU + L::G_OFF,                &p.mg3s, gFull, 3 * Wd + h * D, 0,      0);
        tma3(smU + L::G_OFF + 3u * KV_B,    &p.mg,   gFull, 3 * Wd + h * D, 6 * BQ, 0);
      } else if (blkIdx & 1) {
        tma3(smU + L::G_OFF,                &p.mg3q, gFull, 3 * Wd + h * D, bQ0 * BQ,           s0);
        tma3(smU + L::G_OFF + 3u * KV_B,    &p.mg2q, gFull, 3 * Wd + h * D, (bQ0 + r1Off) * BQ, s1);
      } else {
        tma3(smU + L::G_OFF,                &p.mg2q, gFull, 3 * Wd + h * D, bQ0 * BQ,           s0);
        tma3(smU + L::G_OFF + 2u * KV_B,    &p.mg3q, gFull, 3 * Wd + h * D, (bQ0 + r1Off) * BQ, s1);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t myW = (my >> (wg * 4)) & 15u;
  const int myS = (int)(myW & 3u), myB = (int)(myW >> 2);
  const int mySamp = s0 + (myS << (2 * (blkIdx == 3)));
  const int myQt = (nB == 2) ? (myB * 6) : (bQ0 + myB);
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const uint32_t kd0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + myS * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t bBaseMy = smBase + (uint32_t)myB * BIAS_B;
  const uint32_t qBaseU = smBase + (uint32_t)(L::Q_OFF + wg * L::PLANE128);
  const uint64_t dq0 = D128_HI | (uint64_t)((qBaseU >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  uint8_t* qp = smem + L::Q_OFF + wg * L::PLANE128;
  half* Ys = reinterpret_cast<half*>(qp + warp * 1536);

  barWait(qFull, 0);
  {
    const int ltid = tid & 127;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int sec = ltid + 128 * j;
      const int r = sec / 6, c = sec - r * 6;
      const int pChunk = c ^ (r & 7);
      uint4* ptr = reinterpret_cast<uint4*>(qp + r * 128 + (pChunk << 4));
      uint4 v = *ptr;
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(asH2(u4[k]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + c * 8 + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
        u4[k] = pack2(f.x * qs, f.y * qs);
      }
      *ptr = v;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  TokPvAcc<PV_HACC, MAT_L> acc; acc.zero();
  float l0 = 0.f, l1 = 0.f;
  __half2 peaks = __float2half2_rn(-INFINITY), thresh{};
  uint32_t bFold = 0x05f405f4u;
  int cks = 0; uint32_t ckph = 0u;
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };

  auto loadBiasSlot = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + bs, bph);
    const uint32_t bS = bBaseMy + (uint32_t)bs * L::BIAS_SLOT;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(bEmpty + bs);
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQKSlot = [&](uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t dk0 = D128_HI | (uint64_t)(kd0 + kSD);
    if constexpr (keys == 16)      { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq0 + 2ull, dk0 + 2ull); mmaSTail_SS(S, dq0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq0 + 2ull, dk0 + 2ull); mmaSHalf_SS(S, dq0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0);   mmaS48_SS(S, dq0 + 2ull, dk0 + 2ull);   mmaS48_SS(S, dq0 + 4ull, dk0 + 4ull); }
    else                           { mmaS_SS(S, dq0, dk0);     mmaS_SS(S, dq0 + 2ull, dk0 + 2ull);     mmaS_SS(S, dq0 + 4ull, dk0 + 4ull); }
    wgCommit();
  };
  auto doSoftPV = [&](uint32_t v128Lo, int vSlot, uint32_t vPh, auto& S, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, thresh, bFold, acc, l0, l1);
    const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
    const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
    [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
      z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
      z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
      z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
      if constexpr (!MAT_L) {
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      }
      if (kk == 0) barWait(kvFull + vSlot, vPh);
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      wgFence();
      acc.mma128(z, D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128)));
    }
    wgCommit();
    if constexpr (!MAT_L) {
      float p0, p1;
      if constexpr (keys == 16) { const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
      else if constexpr (keys == 32) { const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1])); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
      else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    }
  };
  auto doOverlap = [&](int t, auto& Scur, auto& Snxt, auto curKeysTag, auto firstTag, auto nxtKeysTag, auto nxtLastTag) __attribute__((always_inline)) {
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const int kSlotN = cks; const uint32_t kPhN = ckph; advCK();
    const int bSlotN = (t + 1) & 1; const uint32_t bPhN = (uint32_t)(((t + 1) >> 1) & 1);
    doSoftPV(kd0 + (uint32_t)vSlot * KV_D, vSlot, vPh, Scur, curKeysTag, firstTag);
    loadBiasSlot(bSlotN, bPhN, t + 1, Snxt, nxtKeysTag, nxtLastTag);
    barWait(kvFull + kSlotN, kPhN);
    runQKSlot((uint32_t)kSlotN * KV_D, Snxt, nxtKeysTag);
    wgWait1(); fenceR(Scur); acc.fence();
    if (lane == 0) barArrive(kvEmpty + vSlot);
    wgWait0(); fenceR(Snxt);
    if (lane == 0) barArrive(kvEmpty + kSlotN);
  };
  auto doFinalPV = [&](auto& SL, auto lastKeysTag) __attribute__((always_inline)) {
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    doSoftPV(kd0 + (uint32_t)vSlot * KV_D, vSlot, vPh, SL, lastKeysTag, std::integral_constant<int, 0>{});
    wgWait0(); fenceR(SL); acc.fence();
    if (lane == 0) barArrive(kvEmpty + vSlot);
  };

  uint32_t S0[16], S1[16], SL[LAST_W / 4];
  {
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    loadBiasSlot(0, 0u, 0, S0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
    barWait(kvFull + kSlot, kPh);
    runQKSlot((uint32_t)kSlot * KV_D, S0, std::integral_constant<int, 64>{});
    wgWait0(); fenceR(S0);
    if (lane == 0) barArrive(kvEmpty + kSlot);
  }
  doOverlap(0, S0, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
#pragma unroll
  for (int i = 0; i < 16; ++i) S0[i] = S1[i];
#pragma unroll 1
  for (int t = 1; t < tiles - 2; ++t) {
    doOverlap(t, S0, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
#pragma unroll
    for (int i = 0; i < 16; ++i) S0[i] = S1[i];
  }
  doOverlap(tiles - 2, S0, SL, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 1>{});
  doFinalPV(SL, std::integral_constant<int, LAST_W>{});

  barWait(gFull, 0);
  const half* Gs = reinterpret_cast<const half*>(smem + L::G_OFF + wg * KV_B);
  const int qOff = myQt * BQ;
  if constexpr (MAT_L) {
    acc.extractL(l0, l1);
  } else {
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  }
  const int i0 = qOff + ql, i1 = i0 + 8;
  acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
  tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float invNum = E8 ? p.e8 : 1.f;
  const float inv0 = invNum / l0, inv1 = invNum / l1;
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  uint32_t outBad = 0u;
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
    float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      continue;
    }
    const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
    const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
    tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
    *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
  }
  tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)mySamp * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)mySamp * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c);
    }
  }
#endif
}
#else
;
#endif

// 4 of 5 consumer WGs share one bias LDSM across 2 samples via non-coalescing mov.b32, full S0/S1 QK/PV pipelining.
struct Lay5s2q {
  static constexpr int NB = 2;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int BIAS_RING = NB * BIAS_B;                         // 16,384 B (offset 0, 1024-aligned)
  static constexpr int KV_SLOT = 5 * PLANE128;                          // 40,960 B (1024-aligned)
  static constexpr int KV_TX = 5 * KV_B;                                // 30,720 B
  static constexpr int KV_OFF = BIAS_RING;                              // 16,384 B
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;                  // 139,264 B
  static constexpr int QONLY = 2 * KV_SLOT;                             // 81,920 B (Q0 + Q1)
  static constexpr int BARS = Q_OFF + QONLY;                            // 221,184 B
  static constexpr int BYTES = BARS + (2 * 4 + 2 * NKV + 3) * 8 + 1024; // 222,344 B <= 232,448 B (room for NB_EFF=4 under BIAS_E8)
  static constexpr int THREADS = 6 * 128;
};
static_assert(Lay5s2q::BYTES <= 232448, "Lay5s2q smem");

#ifndef LF_TOK_5S2Q_POLB
#define LF_TOK_5S2Q_POLB 1
#endif
template <bool E8, int LAST_W, bool PV_HACC = true, bool APPROX = false, bool BIAS_E8 = false>
__global__ void __launch_bounds__(Lay5s2q::THREADS, 1) tok90_5s2qK(const __grid_constant__ Params p)
#if LF_OWN(1)
{
#if LF_FL90
  static_assert(!APPROX || PV_HACC, "tok90_5s2qK APPROX requires PV_HACC");
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s2qK LAST_W");
  constexpr bool USE_POLB = (LF_TOK_5S2Q_POLB != 0) && !E8;
  using L = Lay5s2q;
  constexpr int NB = BIAS_E8 ? 4 : L::NB, NKV = L::NKV;
  constexpr uint32_t BIAS_TX = BIAS_E8 ? 4096u : (uint32_t)BIAS_B;
  constexpr uint32_t BIAS_SLOT = BIAS_TX;
  constexpr bool MAT_L = PV_HACC && APPROX;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, qPairs = (QT + 1) / 2, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  if constexpr (MAT_L) {
    for (int idx = tid; idx < NKV * 5 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
      const int pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + L::KV_OFF + sp * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x18001800u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NB; ++s)  { barInit(bFull + s, 1);  barInit(bEmpty + s, 12); }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / qPairs, loc = item - h * qPairs;
  const int qt0 = loc * 2, qt1 = (qt0 + 1 < QT) ? (qt0 + 1) : qt0;
  const bool hasQ1 = (qt0 + 1 < QT);
  if (p.biasPre && tid == 640) {
    uint64_t polB = 0;
    if constexpr (USE_POLB) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polB));
    barExpect(bFull + 0, BIAS_TX);
    fl90::tma3H(USE_POLB, polB, su(smem) + 0u, &p.mb, bFull + 0, 0, qt0 * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint64_t polB = 0;
      if constexpr (USE_POLB) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polB));
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, 2 * L::KV_TX);
      tma3(qg,              &p.mq32, qFull, h * D, qt0 * BQ, 0);
      tma3(qg + L::KV_SLOT, &p.mq32, qFull, h * D, qt1 * BQ, 0);
      uint32_t ku = 0;
      int ks = 0; uint32_t kph = 0;
      auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + h * D, t * BK, 0);
        advK();
        if constexpr (BIAS_E8) {
          const int bBase = (t & 1) * 2;
          const uint32_t bWaitPh = ((uint32_t)(t - 2) >> 1) & 1u;
          if (t > 0 || !p.biasPre) {
            if (t >= 2) barWait(bEmpty + bBase + 0, bWaitPh);
            barExpect(bFull + bBase + 0, BIAS_TX);
            fl90::tma3H(USE_POLB, polB, su(smem) + (uint32_t)(bBase + 0) * BIAS_SLOT, &p.mb, bFull + bBase + 0, t * BK, qt0 * BQ, h);
          }
          if (t >= 2) barWait(bEmpty + bBase + 1, bWaitPh);
          barExpect(bFull + bBase + 1, BIAS_TX);
          fl90::tma3H(USE_POLB, polB, su(smem) + (uint32_t)(bBase + 1) * BIAS_SLOT, &p.mb, bFull + bBase + 1, t * BK, qt1 * BQ, h);
        } else {
          if (t > 0 || !p.biasPre) {
            if (t > 0) barWait(bEmpty + 0, (uint32_t)((t - 1) & 1));
            barExpect(bFull + 0, BIAS_TX);
            fl90::tma3H(USE_POLB, polB, su(smem) + 0u, &p.mb, bFull + 0, t * BK, qt0 * BQ, h);
          }
          if (t > 0) barWait(bEmpty + 1, (uint32_t)((t - 1) & 1));
          barExpect(bFull + 1, BIAS_TX);
          fl90::tma3H(USE_POLB, polB, su(smem) + (uint32_t)BIAS_B, &p.mb, bFull + 1, t * BK, qt1 * BQ, h);
        }
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + h * D, t * BK, 0);
        advK();
      }
#if LF_CHAI_QKV_NOGATE
      if (!p.noGate)
#endif
      {
        barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(g0Full, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, 0);
        advK();
        if (hasQ1) {
          barWait(kvEmpty + ks, kph ^ 1u);
          barExpect(g1Full, L::KV_TX);
          tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, 0);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
#if LF_TOK_BIAS_HOIST
  constexpr bool HOIST_F16 = !BIAS_E8 && APPROX;
  uint32_t bA0 = 0u, bA1 = 0u, bF0 = 0u;
  if constexpr (BIAS_E8) {
    bA0 = smBase + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    bA1 = smBase + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0), "+r"(bA1));
  } else if constexpr (HOIST_F16) {
    bF0 = (uint32_t)(brow * 128 + ((bkb ^ (brow & 7)) << 4));
    asm volatile("" : "+r"(bF0));
  }
#endif
  const int tqA = (wg == 2 || wg == 3) ? 1 : 0;
  const int tqB = (wg >= 2) ? 1 : 0;
  const int sA  = (wg == 4) ? 4 : ((wg & 1) ? 2 : 0);
  const int sB  = (wg == 4) ? 4 : (sA + 1);
  const bool sameQ = (wg < 4);
  const uint32_t kdA_0 = (uint32_t)(((smBase + (uint32_t)(L::KV_OFF + sA * L::PLANE128)) >> 4) & 0x3fffu);
  const uint32_t qABaseU = smBase + (uint32_t)(L::Q_OFF + tqA * L::KV_SLOT + sA * L::PLANE128);
  const uint32_t qBBaseU = smBase + (uint32_t)(L::Q_OFF + tqB * L::KV_SLOT + sB * L::PLANE128);
  const uint32_t qaLo = (qABaseU >> 4) & 0x3fffu;
  const uint32_t qbLo = (qBBaseU >> 4) & 0x3fffu;
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  {
    uint8_t* qp0 = smem + L::Q_OFF + wg * L::PLANE128;
    uint8_t* qp1 = qp0 + L::KV_SLOT;
    barWait(qFull, 0);
    auto scaleQ128 = [&](uint8_t* qp) __attribute__((always_inline)) {
      const int ltid = tid & 127;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int sec = ltid + 128 * j;
        const int r = sec / 6, c = sec - r * 6;
        const int pChunk = c ^ (r & 7);
        uint4* ptr = reinterpret_cast<uint4*>(qp + r * 128 + (pChunk << 4));
        uint4 v = *ptr;
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = __half22float2(asH2(u4[k]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + c * 8 + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
          u4[k] = pack2(f.x * qs, f.y * qs);
        }
        *ptr = v;
      }
    };
    scaleQ128(qp0);
    scaleQ128(qp1);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");

  TokPvAcc<PV_HACC, MAT_L> acc0, acc1; acc0.zero(); acc1.zero();
  float l0a = 0.f, l1a = 0.f, l0b = 0.f, l1b = 0.f;
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{};
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{};
  uint32_t bFold0 = 0x05f405f4u, bFold1 = 0x05f405f4u;
  int cks = 0; uint32_t ckph = 0u;
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };

#ifndef LF_TOK_5S_B8_PRE
#define LF_TOK_5S_B8_PRE 0
#endif
  constexpr bool PRE_B8 = (LF_TOK_5S_B8_PRE != 0) && BIAS_E8;
  uint32_t bRaw[4];
  auto loadRaw5s2 = [&](int bs, uint32_t bph) __attribute__((always_inline)) {
    barWait(bFull + bs, bph);
#if LF_TOK_BIAS_HOIST
    ldsm4x(bRaw, bA0 + (uint32_t)bs * BIAS_SLOT);
#else
    ldsm4x(bRaw, smBase + (uint32_t)bs * BIAS_SLOT + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4)));
#endif
  };
  auto loadBiasSlot = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag, bool relB, auto usePreTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    constexpr bool USE_PRE = decltype(usePreTag)::value && PRE_B8;
    if constexpr (USE_PRE) {
      e4m3x4ToF16x2Pair(bRaw[0], S[0], S[2]);
      e4m3x4ToF16x2Pair(bRaw[1], S[1], S[3]);
      if constexpr (keys >= 32) {
        e4m3x4ToF16x2Pair(bRaw[2], S[4], S[6]);
        e4m3x4ToF16x2Pair(bRaw[3], S[5], S[7]);
      }
      if constexpr (keys >= 48) {
        uint32_t r4[4];
#if LF_TOK_BIAS_HOIST
        ldsm4x(r4, bA1 + (uint32_t)bs * BIAS_SLOT);
#else
        ldsm4x(r4, smBase + (uint32_t)bs * BIAS_SLOT + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4)));
#endif
        e4m3x4ToF16x2Pair(r4[0], S[8],  S[10]);
        e4m3x4ToF16x2Pair(r4[1], S[9],  S[11]);
        if constexpr (keys >= 64) {
          e4m3x4ToF16x2Pair(r4[2], S[12], S[14]);
          e4m3x4ToF16x2Pair(r4[3], S[13], S[15]);
        }
      }
    } else {
      barWait(bFull + bs, bph);
#if LF_TOK_BIAS_HOIST
      const uint32_t bSlotOff = (uint32_t)bs * BIAS_SLOT;
      if constexpr (BIAS_E8) loadBiasKeysB8T<keys>(bA0 + bSlotOff, bA1 + bSlotOff, S);
      else if constexpr (HOIST_F16) loadBiasKeysF16T<keys>(smBase + bSlotOff, bF0, S);
      else loadBiasKeys<keys, false>(smBase + bSlotOff, brow, bkb, S);
#else
      const uint32_t bS = smBase + (uint32_t)bs * BIAS_SLOT;
      loadBiasKeys<keys, BIAS_E8>(bS, brow, bkb, S);
#endif
    }
    if (relB) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) barArrive(bEmpty + bs);
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQKSlot = [&](uint32_t qLo, uint32_t kdBase, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t qa0 = D128_HI | (uint64_t)qLo;
    const uint64_t dk0 = D128_HI | (uint64_t)(kdBase + kSD);
    if constexpr (keys == 16)      { mmaSTail_SS(S, qa0, dk0); mmaSTail_SS(S, qa0 + 2ull, dk0 + 2ull); mmaSTail_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 32) { mmaSHalf_SS(S, qa0, dk0); mmaSHalf_SS(S, qa0 + 2ull, dk0 + 2ull); mmaSHalf_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else if constexpr (keys == 48) { mmaS48_SS(S, qa0, dk0);   mmaS48_SS(S, qa0 + 2ull, dk0 + 2ull);   mmaS48_SS(S, qa0 + 4ull, dk0 + 4ull); }
    else                           { mmaS_SS(S, qa0, dk0);     mmaS_SS(S, qa0 + 2ull, dk0 + 2ull);     mmaS_SS(S, qa0 + 4ull, dk0 + 4ull); }
    wgCommit();
  };
  auto doSoftPV = [&](uint32_t v128Lo, auto& S, TokPvAcc<PV_HACC, MAT_L>& acc, __half2& peaks, __half2& threshold,
                      uint32_t& bFold, float& l0, float& l1, auto keysTag, auto firstTag, auto waitVTag,
                      int vSlotW, uint32_t vPhW) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    constexpr bool WAIT_V = decltype(waitVTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
    const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
    const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
    [[maybe_unused]] __half2 a[keys / 16], b[keys / 16];
    acc.fence();
#pragma unroll
    for (int kk = 0; kk < keys / 16; ++kk) {
      uint32_t* z = S + 4 * kk;
      z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
      z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
      z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
      z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
      if constexpr (!MAT_L) {
        a[kk] = __hadd2(asH2(z[0]), asH2(z[2]));
        b[kk] = __hadd2(asH2(z[1]), asH2(z[3]));
      }
      asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      if constexpr (WAIT_V) { if (kk == 0) barWait(kvFull + vSlotW, vPhW); }
      wgFence();
      acc.mma128(z, D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128)));
    }
    wgCommit();
    if constexpr (!MAT_L) {
      float p0, p1;
      if constexpr (keys == 16) { const float2 fa = __half22float2(a[0]), fb = __half22float2(b[0]); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
      else if constexpr (keys == 32) { const float2 fa = __half22float2(__hadd2(a[0], a[1])), fb = __half22float2(__hadd2(b[0], b[1])); p0 = fa.x + fa.y; p1 = fb.x + fb.y; }
      else if constexpr (keys == 48) {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(a[2]);
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(b[2]);
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      } else {
        const float2 fa0 = __half22float2(__hadd2(a[0], a[1])), fa1 = __half22float2(__hadd2(a[2], a[3]));
        const float2 fb0 = __half22float2(__hadd2(b[0], b[1])), fb1 = __half22float2(__hadd2(b[2], b[3]));
        p0 = (fa0.x + fa0.y) + (fa1.x + fa1.y); p1 = (fb0.x + fb0.y) + (fb1.x + fb1.y);
      }
      l0 += p0; l1 += p1;
    }
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const uint32_t kSD = (uint32_t)kSlot * KV_D, vSD = (uint32_t)vSlot * KV_D;
    const int bBase = BIAS_E8 ? ((t & 1) * 2) : 0;
    const uint32_t bph = BIAS_E8 ? (uint32_t)((t >> 1) & 1) : (uint32_t)(t & 1);
    const uint32_t kdB_0 = kdA_0 + (sameQ ? (uint32_t)(L::PLANE128 >> 4) : 0u);
    uint32_t S0[keys / 4], S1[keys / 4];
    if (sameQ) {
      loadBiasSlot(bBase + tqA, bph, t, S0, keysTag, lastTag, true, std::true_type{});
#pragma unroll
      for (int i = 0; i < keys / 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
      barWait(kvFull + kSlot, kPh);
      runQKSlot(qaLo, kdA_0, kSD, S0, keysTag);
      runQKSlot(qbLo, kdB_0, kSD, S1, keysTag);
    } else {
      loadBiasSlot(bBase + 0, bph, t, S0, keysTag, lastTag, true, std::true_type{});
      barWait(kvFull + kSlot, kPh);
      runQKSlot(qaLo, kdA_0, kSD, S0, keysTag);
      loadBiasSlot(bBase + 1, bph, t, S1, keysTag, lastTag, true, std::false_type{});
      runQKSlot(qbLo, kdB_0, kSD, S1, keysTag);
    }
    wgWait1(); fenceR(S0);
    doSoftPV(kdA_0 + vSD, S0, acc0, peaks0, thresh0, bFold0, l0a, l1a, keysTag, firstTag, std::true_type{}, vSlot, vPh);
    wgWait1(); fenceR(S1);
    if (lane == 0) barArrive(kvEmpty + kSlot);
    doSoftPV(kdB_0 + vSD, S1, acc1, peaks1, thresh1, bFold1, l0b, l1b, keysTag, firstTag, std::false_type{}, 0, 0u);
    if constexpr (PRE_B8 && decltype(lastTag)::value == 0) {
      const int bBaseNext = ((t + 1) & 1) * 2;
      const uint32_t bphNext = (uint32_t)(((t + 1) >> 1) & 1);
      loadRaw5s2(bBaseNext + tqA, bphNext);
    }
    wgWait0(); fenceR(S0); fenceR(S1); acc0.fence(); acc1.fence();
    if (lane == 0) barArrive(kvEmpty + vSlot);
  };

  if constexpr (PRE_B8) loadRaw5s2(tqA, 0u);
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  // Sync all 5 consumer WGs before reusing Q_OFF for Ys epilogue staging.
  asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
  half* Ys = reinterpret_cast<half*>(smem + L::Q_OFF + wg * L::PLANE128 + warp * 1536);
  auto writeOut = [&](int outRow, int qOff, const half* Gs, TokPvAcc<PV_HACC, MAT_L>& acc, __half2 peaks, float l0, float l1) __attribute__((always_inline)) {
    if constexpr (MAT_L) {
      acc.extractL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    const int i0 = qOff + ql, i1 = i0 + 8;
    acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float invNum = E8 ? p.e8 : 1.f;
    const float inv0 = invNum / l0, inv1 = invNum / l1;
    uint32_t outBad = 0u;
#if LF_CHAI_QKV_NOGATE
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      float g0x = 0.5f, g0y = 0.5f, g1x = 0.5f, g1y = 0.5f;
      if (!p.noGate) {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        g0x = sg(a.x); g0y = sg(a.y); g1x = sg(b.x); g1y = sg(b.y);
      }
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * g0x, op1 * inv0 * g0y);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * g1x, op3 * inv1 * g1y);
        continue;
      }
      const half2 h0 = __floats2half2_rn(op0 * inv0 * g0x, op1 * inv0 * g0y);
      const half2 h1 = __floats2half2_rn(op2 * inv1 * g1x, op3 * inv1 * g1y);
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
    }
#else
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
    }
#endif
    tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
  };
  const int gs0 = cks; advCK();
  const int gs1 = cks;
  if (tqA == 0) {
#if LF_CHAI_QKV_NOGATE
    if (!p.noGate) barWait(g0Full, 0);
#else
    barWait(g0Full, 0);
#endif
    writeOut(sA, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sA * KV_B), acc0, peaks0, l0a, l1a);
  } else if (hasQ1) {
#if LF_CHAI_QKV_NOGATE
    if (!p.noGate) barWait(g1Full, 0);
#else
    barWait(g1Full, 0);
#endif
    writeOut(sA, qt1 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + sA * KV_B), acc0, peaks0, l0a, l1a);
  }
  if (tqB == 0) {
    writeOut(sB, qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + sB * KV_B), acc1, peaks1, l0b, l1b);
  } else if (hasQ1) {
#if LF_CHAI_QKV_NOGATE
    if (tqA == 0 && !p.noGate) barWait(g1Full, 0);
#else
    if (tqA == 0) barWait(g1Full, 0);
#endif
    writeOut(sB, qt1 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + sB * KV_B), acc1, peaks1, l0b, l1b);
  }
#endif
}
#else
;
#endif

// 5-sample x 3-Q-tile SW128 KV + compact SW32 Q token attention (QT=16 -> 96 CTAs, QT=19 -> 112 CTAs, QT=22 -> 128 CTAs).
// WARP's 5s3q schedule. Bit 0 seeds both guaranteed query tiles before PDL.
// Bit 1 gives E4M3 bias four slots. No change to the register prefetch in LF_TOK_5S_B8_PRE.
#ifndef LF_TOK_5S3Q_RING
#define LF_TOK_5S3Q_RING 0
#endif
template <bool BIAS_E8 = false>
struct Lay5s3q_T {
  static constexpr int NB = BIAS_E8 ? ((LF_TOK_5S3Q_RING & 2) ? 4 : 3) : 2;
  static constexpr int NKV = 3;
  static constexpr int PLANE128 = 8192;
  static constexpr int QCHUNK = 5 * 2048;                               // 10,240 B (5 planes x 16 cols SW32)
  static constexpr int BIAS_SLOT = BIAS_E8 ? 4096 : BIAS_B;
  static constexpr int BIAS_RING = NB * BIAS_SLOT;                      // 16,384 B (f16) or 12,288/16,384 B (e4m3)
  static constexpr int KV_SLOT = 5 * PLANE128;                          // 40,960 B (1024-aligned)
  static constexpr int KV_TX = 5 * KV_B;                                // 30,720 B
  static constexpr int KV_OFF = BIAS_RING;                              // 1024-aligned
  static constexpr int Q_OFF = KV_OFF + NKV * KV_SLOT;
  static constexpr int QONLY = 9 * QCHUNK;                              // 92,160 B (3 Qs x 3 SW32 chunks)
  static constexpr int BARS = Q_OFF + QONLY;
  static constexpr int BYTES = BARS + (2 * NB + 2 * NKV + 4) * 8 + (NB == 4 ? 128 : 896); // <= 232,448 B
  static constexpr int THREADS = 6 * 128;
};
using Lay5s3q = Lay5s3q_T<false>;
static_assert(Lay5s3q_T<false>::BYTES <= 232448 && Lay5s3q_T<true>::BYTES <= 232448, "Lay5s3q smem");

#ifndef LF_TOK_5S3Q_CLEAN
#define LF_TOK_5S3Q_CLEAN 1
#endif
template <bool E8, int LAST_W, bool PV_HACC = true, bool APPROX = false, bool BIAS_E8 = false, bool SHORT_LAST = false>
__global__ void __launch_bounds__(Lay5s3q_T<BIAS_E8>::THREADS, 1) tok90_5s3qK(const __grid_constant__ Params p)
#if LF_OWN(1)
{
#if LF_FL90
  static_assert(!APPROX || PV_HACC, "tok90_5s3qK APPROX requires PV_HACC");
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s3qK LAST_W");
  using L = Lay5s3q_T<BIAS_E8>;
  constexpr int NB = L::NB, NKV = L::NKV;
  constexpr uint32_t BIAS_TX = (uint32_t)L::BIAS_SLOT;
  constexpr bool MAT_L = PV_HACC && APPROX;
#if LF_TOK_5S3Q_RING & 2
  // A fourth slot with the old 896-byte alignment reserve would exceed the limit by 16 bytes.
  extern __shared__ __align__(1024) uint8_t smem_raw_5s3q[];
  uint8_t* smem = smem_raw_5s3q;
#else
  extern __shared__ __align__(128) uint8_t smem_raw_5s3q[];
  uint8_t* smem = smem_raw_5s3q + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw_5s3q) & 1023u)) & 1023u);
#endif
  uint64_t* bFull   = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty  = bFull + NB;
  uint64_t* kvFull  = bEmpty + NB;
  uint64_t* kvEmpty = kvFull + NKV;
  uint64_t* qFull   = kvEmpty + NKV;
  uint64_t* g0Full  = qFull + 1;
  uint64_t* g1Full  = g0Full + 1;
  uint64_t* g2Full  = g1Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int nPair = (3 - (QT % 3)) % 3, nTri = (QT - 2 * nPair) / 3, perH = nTri + nPair;

  if constexpr (MAT_L) {
    for (int idx = tid; idx < NKV * 5 * 64 * 4; idx += L::THREADS) {
      const int u = idx & 3, r = (idx >> 2) & 63, sp = idx >> 8;
      const int pChunk = 6 ^ (r & 7);
      reinterpret_cast<uint32_t*>(smem + L::KV_OFF + sp * L::PLANE128 + r * 128 + (pChunk << 4))[u] = 0x18001800u;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if (tid == 0) {
    for (int s = 0; s < NB; ++s)  { barInit(bFull + s, 1);  barInit(bEmpty + s, 20); }
    for (int s = 0; s < NKV; ++s) { barInit(kvFull + s, 1); barInit(kvEmpty + s, 20); }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1); barInit(g2Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / perH, loc = item - h * perH;
  const bool isPair = (loc >= nTri);
  const int qt0 = isPair ? (nTri * 3 + (loc - nTri) * 2) : (loc * 3);
  const bool hasQ2 = !isPair;
  const int nq = hasQ2 ? 3 : 2;
  if (p.biasPre && tid == 640) {
    barExpect(bFull + 0, BIAS_TX);
    tma3(su(smem) + 0u, &p.mb, bFull + 0, 0, qt0 * BQ, h);
    if constexpr (LF_TOK_5S3Q_RING & 1) {
      barExpect(bFull + 1, BIAS_TX);
      tma3(su(smem) + BIAS_TX, &p.mb, bFull + 1, 0, (qt0 + 1) * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, (uint32_t)(nq * L::KV_TX));
      auto ldQ = [&](int tq, int qt) __attribute__((always_inline)) {
        const uint32_t dst = qg + (uint32_t)(3 * tq) * L::QCHUNK;
        tma3(dst + 0 * L::QCHUNK, &p.mq, qFull, h * D + 0,  qt * BQ, 0);
        tma3(dst + 1 * L::QCHUNK, &p.mq, qFull, h * D + 16, qt * BQ, 0);
        tma3(dst + 2 * L::QCHUNK, &p.mq, qFull, h * D + 32, qt * BQ, 0);
      };
      ldQ(0, qt0);
      ldQ(1, qt0 + 1);
      if (hasQ2) ldQ(2, qt0 + 2);

      uint32_t bu = 0, ku = 0;
      int pbs = 0; uint32_t pbph = 0;
      auto advPB = [&]() __attribute__((always_inline)) { ++bu; if (++pbs == NB) { pbs = 0; pbph ^= 1u; } };
      int ks = 0; uint32_t kph = 0;
      auto advK = [&]() __attribute__((always_inline)) { ++ku; if (++ks == NKV) { ks = 0; kph ^= 1u; } };
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, Wd + h * D, t * BK, 0);
        advK();
        {
          if (t > 0 || !p.biasPre) {
            if (bu >= (uint32_t)NB) barWait(bEmpty + pbs, pbph ^ 1u);
            barExpect(bFull + pbs, BIAS_TX);
            tma3(su(smem) + (uint32_t)pbs * BIAS_TX, &p.mb, bFull + pbs, t * BK, qt0 * BQ, h);
          }
          advPB();
        }
        {
          if (!(LF_TOK_5S3Q_RING & 1) || t > 0 || !p.biasPre) {
            if (bu >= (uint32_t)NB) barWait(bEmpty + pbs, pbph ^ 1u);
            barExpect(bFull + pbs, BIAS_TX);
            tma3(su(smem) + (uint32_t)pbs * BIAS_TX, &p.mb, bFull + pbs, t * BK, (qt0 + 1) * BQ, h);
          }
          advPB();
        }
        if (ku >= (uint32_t)NKV) barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(kvFull + ks, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mq32, kvFull + ks, 2 * Wd + h * D, t * BK, 0);
        advK();
        if (hasQ2) {
          if (bu >= (uint32_t)NB) barWait(bEmpty + pbs, pbph ^ 1u);
          barExpect(bFull + pbs, BIAS_TX);
          tma3(su(smem) + (uint32_t)pbs * BIAS_TX, &p.mb, bFull + pbs, t * BK, (qt0 + 2) * BQ, h);
          advPB();
        }
      }
      auto ldG = [&](int qt, uint64_t* gBar) __attribute__((always_inline)) {
        barWait(kvEmpty + ks, kph ^ 1u);
        barExpect(gBar, L::KV_TX);
        tma3(su(smem) + L::KV_OFF + (uint32_t)ks * L::KV_SLOT, &p.mg, gBar, 3 * Wd + h * D, qt * BQ, 0);
        advK();
      };
#if LF_CHAI_QKV_NOGATE
      if (!p.noGate)
#endif
      {
        ldG(qt0, g0Full);
        ldG(qt0 + 1, g1Full);
        if (hasQ2) ldG(qt0 + 2, g2Full);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D128_HI = ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
  constexpr uint64_t D32_HI  = ((uint64_t)(256 >> 4) << 32)  | ((uint64_t)3 << 62);
  constexpr uint32_t KV_D = (uint32_t)L::KV_SLOT >> 4;
  constexpr uint32_t QC_D = (uint32_t)L::QCHUNK >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const uint32_t kv0Base = smBase + (uint32_t)(L::KV_OFF + wg * L::PLANE128);
  const uint32_t kd128_0 = (uint32_t)((kv0Base >> 4) & 0x3fffu);
  const uint32_t q0BaseU = smBase + (uint32_t)(L::Q_OFF + wg * 2048);
  const uint32_t qd32_0 = (uint32_t)desc32(q0BaseU);
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;

  barWait(qFull, 0);
  auto scaleQ16 = [&](half* qp16, int colBase) __attribute__((always_inline)) {
    const int r = warp * 16 + (lane >> 1), ch = lane & 1;
    const int col = colBase + (ch ^ ((r >> 2) & 1)) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
    uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __half22float2(asH2(u4[j]));
      if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
      u4[j] = pack2(f.x * qs, f.y * qs);
    }
    *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
  };
  auto scaleQ3 = [&](int tq) __attribute__((always_inline)) {
    uint8_t* base = smem + L::Q_OFF + (3 * tq) * L::QCHUNK + wg * 2048;
    scaleQ16(reinterpret_cast<half*>(base + 0 * L::QCHUNK), 0);
    scaleQ16(reinterpret_cast<half*>(base + 1 * L::QCHUNK), 16);
    scaleQ16(reinterpret_cast<half*>(base + 2 * L::QCHUNK), 32);
  };
  scaleQ3(0);
  scaleQ3(1);
  if (hasQ2) scaleQ3(2);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");

  TokPvAcc<PV_HACC, MAT_L> acc0, acc1, acc2; acc0.zero(); acc1.zero(); acc2.zero();
  float l0_0 = 0.f, l1_0 = 0.f, l0_1 = 0.f, l1_1 = 0.f, l0_2 = 0.f, l1_2 = 0.f;
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0x05f405f4u;
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0x05f405f4u;
  __half2 peaks2 = __float2half2_rn(-INFINITY), thresh2{}; uint32_t bFold2 = 0x05f405f4u;
  int cbs = 0; uint32_t cbph = 0;
  int cks = 0; uint32_t ckph = 0;
  auto advCK = [&]() __attribute__((always_inline)) { if (++cks == NKV) { cks = 0; ckph ^= 1u; } };
  constexpr bool PRE_B8 = (LF_TOK_5S_B8_PRE != 0) && BIAS_E8;
#if LF_TOK_BIAS_HOIST
  uint32_t bA0 = 0u, bA1 = 0u;
  if constexpr (BIAS_E8) {
    bA0 = smBase + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    bA1 = smBase + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0), "+r"(bA1));
  }
#endif
  uint32_t bRaw[4];
  auto loadRaw5s3 = [&](int bs, uint32_t bph) __attribute__((always_inline)) {
    barWait(bFull + bs, bph);
#if LF_TOK_BIAS_HOIST
    ldsm4x(bRaw, bA0 + (uint32_t)bs * BIAS_TX);
#else
    ldsm4x(bRaw, smBase + (uint32_t)bs * BIAS_TX + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4)));
#endif
  };

  auto doQ = [&](int tq, int t, uint32_t kSD, uint32_t vSD, int ksWait, uint32_t kphWait, int ksRel, int vsWait, uint32_t vphWait,
                 TokPvAcc<PV_HACC, MAT_L>& acc, __half2& peaks, __half2& threshold, uint32_t& bFold,
                 float& l0, float& l1, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value, LAST_M = decltype(lastTag)::value;
    const int bs = cbs;
    [[maybe_unused]] const uint32_t bph = cbph;
    if (++cbs == NB) { cbs = 0; cbph ^= 1u; }
    uint32_t S[keys / 4];
    if constexpr (PRE_B8) {
      e4m3x4ToF16x2Pair(bRaw[0], S[0], S[2]);
      e4m3x4ToF16x2Pair(bRaw[1], S[1], S[3]);
      if constexpr (keys >= 32) {
        e4m3x4ToF16x2Pair(bRaw[2], S[4], S[6]);
        e4m3x4ToF16x2Pair(bRaw[3], S[5], S[7]);
      }
      if constexpr (keys >= 48) {
        uint32_t r4[4];
#if LF_TOK_BIAS_HOIST
        ldsm4x(r4, bA1 + (uint32_t)bs * BIAS_TX);
#else
        ldsm4x(r4, smBase + (uint32_t)bs * BIAS_TX + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4)));
#endif
        e4m3x4ToF16x2Pair(r4[0], S[8],  S[10]);
        e4m3x4ToF16x2Pair(r4[1], S[9],  S[11]);
        if constexpr (keys >= 64) {
          e4m3x4ToF16x2Pair(r4[2], S[12], S[14]);
          e4m3x4ToF16x2Pair(r4[3], S[13], S[15]);
        }
      }
    } else {
      barWait(bFull + bs, bph);
#if LF_TOK_BIAS_HOIST
      if constexpr (BIAS_E8) {
        const uint32_t bSlotOff = (uint32_t)bs * BIAS_TX;
        loadBiasKeysB8T<keys>(bA0 + bSlotOff, bA1 + bSlotOff, S);
      } else {
        const uint32_t bS = smBase + (uint32_t)bs * BIAS_TX;
        loadBiasKeys<keys, false>(bS, brow, bkb, S);
      }
#else
      const uint32_t bS = smBase + (uint32_t)bs * BIAS_TX;
      loadBiasKeys<keys, BIAS_E8>(bS, brow, bkb, S);
#endif
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(bEmpty + bs);
    if constexpr (LAST_M == 1 && !SHORT_LAST) {
#pragma unroll
      for (int nb = keys / 8 - 2; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    if (ksWait >= 0) barWait(kvFull + ksWait, kphWait);
    fenceR(S); wgFence();
    const uint64_t dk0 = D128_HI | (uint64_t)(kd128_0 + kSD);
    const uint32_t qStep = (uint32_t)(3 * tq) * QC_D;
    const uint64_t qd0 = D32_HI | (uint64_t)(qd32_0 + qStep);
    const uint64_t qd1 = D32_HI | (uint64_t)(qd32_0 + qStep + QC_D);
    const uint64_t qd2 = D32_HI | (uint64_t)(qd32_0 + qStep + 2u * QC_D);
    if constexpr (keys == 16)      { mmaSTail_SS(S, qd0, dk0); mmaSTail_SS(S, qd1, dk0 + 2ull); mmaSTail_SS(S, qd2, dk0 + 4ull); }
    else if constexpr (keys == 32) { mmaSHalf_SS(S, qd0, dk0); mmaSHalf_SS(S, qd1, dk0 + 2ull); mmaSHalf_SS(S, qd2, dk0 + 4ull); }
    else if constexpr (keys == 48) { mmaS48_SS(S, qd0, dk0);   mmaS48_SS(S, qd1, dk0 + 2ull);   mmaS48_SS(S, qd2, dk0 + 4ull); }
    else                           { mmaS_SS(S, qd0, dk0);     mmaS_SS(S, qd1, dk0 + 2ull);     mmaS_SS(S, qd2, dk0 + 4ull); }
    wgCommit(); wgWait0(); fenceR(S);
    if (ksRel >= 0 && lane == 0) barArrive(kvEmpty + ksRel);
    if constexpr (LAST_M == 1 && SHORT_LAST) {
      const int remLast = n - (tiles - 1) * BK - tig * 2;
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        if (nb * 8 >= remLast)          { S[2 * nb] = 0xFC00FC00u; S[2 * nb + 1] = 0xFC00FC00u; }
        else if (nb * 8 + 1 >= remLast) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    __half2 x0, x1;
    tokRowMax<keys, APPROX>(S, x0, x1);
    tokUpdatePeaks<PV_HACC, FIRST_M, APPROX, MAT_L>(x0, x1, peaks, threshold, bFold, acc, l0, l1);
    const __half2 p0h = __low2half2(peaks), p1h = __high2half2(peaks);
    const uint32_t bf0 = asU32(__low2half2(asH2(bFold))), bf1 = asU32(__high2half2(asH2(bFold)));
    const uint32_t v128Lo = kd128_0 + vSD;
    [[maybe_unused]] __half2 a01{}, a23{}, b01{}, b23{};
    acc.fence();
    if constexpr (LF_TOK_5S3Q_CLEAN && MAT_L && SHORT_LAST && BIAS_E8) {
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
        z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
        z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
        z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
      }
      if (vsWait >= 0) barWait(kvFull + vsWait, vphWait);
      wgFence();
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        acc.mma128(z, D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128)));
      }
      wgCommit();
    } else {
#pragma unroll
      for (int kk = 0; kk < keys / 16; ++kk) {
        uint32_t* z = S + 4 * kk;
        z[0] = tokExpSub<PV_HACC, APPROX>(z[0], p0h, bf0);
        z[1] = tokExpSub<PV_HACC, APPROX>(z[1], p1h, bf1);
        z[2] = tokExpSub<PV_HACC, APPROX>(z[2], p0h, bf0);
        z[3] = tokExpSub<PV_HACC, APPROX>(z[3], p1h, bf1);
        if constexpr (!MAT_L) {
          const __half2 ak = __hadd2(asH2(z[0]), asH2(z[2]));
          const __half2 bk = __hadd2(asH2(z[1]), asH2(z[3]));
          if (kk == 0)      { a01 = ak; b01 = bk; }
          else if (kk == 1) { a01 = __hadd2(a01, ak); b01 = __hadd2(b01, bk); }
          else if (kk == 2) { a23 = ak; b23 = bk; }
          else              { a23 = __hadd2(a23, ak); b23 = __hadd2(b23, bk); }
        }
        asm volatile("" : "+r"(z[0]), "+r"(z[1]), "+r"(z[2]), "+r"(z[3]) :: "memory");
        if (kk == 0 && vsWait >= 0) barWait(kvFull + vsWait, vphWait);
        wgFence();
        acc.mma128(z, D128_HI | (uint64_t)(v128Lo + (uint32_t)(kk * 128)));
      }
      wgCommit();
      if constexpr (!MAT_L) {
        const float2 fa0 = __half22float2(a01), fb0 = __half22float2(b01);
        float p0 = fa0.x + fa0.y, p1 = fb0.x + fb0.y;
        if constexpr (keys > 32) {
          const float2 fa1 = __half22float2(a23), fb1 = __half22float2(b23);
          p0 += fa1.x + fa1.y; p1 += fb1.x + fb1.y;
        }
        l0 += p0; l1 += p1;
      }
    }
    if constexpr (PRE_B8) {
      if (LAST_M == 0 || ksRel < 0) loadRaw5s3(cbs, cbph);
    }
    wgWait0(); fenceR(S); acc.fence();
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    const int kSlot = cks; const uint32_t kPh = ckph; advCK();
    const int vSlot = cks; const uint32_t vPh = ckph; advCK();
    const uint32_t kSD = (uint32_t)kSlot * KV_D, vSD = (uint32_t)vSlot * KV_D;
    doQ(0, t, kSD, vSD, kSlot, kPh, -1, vSlot, vPh, acc0, peaks0, thresh0, bFold0, l0_0, l1_0, keysTag, firstTag, lastTag);
    if constexpr (LF_TOK_5S3Q_CLEAN && MAT_L && SHORT_LAST && BIAS_E8) {
      doQ(1, t, kSD, vSD, -1, 0u, hasQ2 ? -1 : kSlot, -1, 0u, acc1, peaks1, thresh1, bFold1, l0_1, l1_1, keysTag, firstTag, lastTag);
      if (hasQ2)
        doQ(2, t, kSD, vSD, -1, 0u, kSlot, -1, 0u, acc2, peaks2, thresh2, bFold2, l0_2, l1_2, keysTag, firstTag, lastTag);
    } else {
      if (hasQ2) {
        doQ(1, t, kSD, vSD, -1, 0u, -1,    -1, 0u, acc1, peaks1, thresh1, bFold1, l0_1, l1_1, keysTag, firstTag, lastTag);
        doQ(2, t, kSD, vSD, -1, 0u, kSlot, -1, 0u, acc2, peaks2, thresh2, bFold2, l0_2, l1_2, keysTag, firstTag, lastTag);
      } else {
        doQ(1, t, kSD, vSD, -1, 0u, kSlot, -1, 0u, acc1, peaks1, thresh1, bFold1, l0_1, l1_1, keysTag, firstTag, lastTag);
      }
    }
    if (lane == 0) barArrive(kvEmpty + vSlot);
  };

  if constexpr (PRE_B8) loadRaw5s3(0, 0u);
  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  const int row = wg, ql = warp * 16 + g;
  half* Ys = reinterpret_cast<half*>(smem + L::Q_OFF + warp * L::QCHUNK + wg * 2048);
  auto writeOut = [&](int qOff, const half* Gs, TokPvAcc<PV_HACC, MAT_L>& acc, __half2 peaks, float l0, float l1) __attribute__((always_inline)) {
    if constexpr (MAT_L) {
      acc.extractL(l0, l1);
    } else {
      l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
      l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    }
    const int i0 = qOff + ql, i1 = i0 + 8;
    acc.template checkOvf<APPROX>(p.pvOvf, i0, n);
    tokCheckApproxOvf<APPROX>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float invNum = E8 ? p.e8 : 1.f;
    const float inv0 = invNum / l0, inv1 = invNum / l1;
    uint32_t outBad = 0u;
#if LF_CHAI_QKV_NOGATE
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      float g0x = 0.5f, g0y = 0.5f, g1x = 0.5f, g1y = 0.5f;
      if (!p.noGate) {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
        auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
        g0x = sg(a.x); g0y = sg(a.y); g1x = sg(b.x); g1y = sg(b.y);
      }
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * g0x, op1 * inv0 * g0y);
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * g1x, op3 * inv1 * g1y);
        continue;
      }
      const half2 h0 = __floats2half2_rn(op0 * inv0 * g0x, op1 * inv0 * g0y);
      const half2 h1 = __floats2half2_rn(op2 * inv1 * g1x, op3 * inv1 * g1y);
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
    }
#else
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      float op0, op1, op2, op3; acc.load4(et, op0, op1, op2, op3);
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
        continue;
      }
      const half2 h0 = __floats2half2_rn(op0 * inv0 * sg(a.x), op1 * inv0 * sg(a.y));
      const half2 h1 = __floats2half2_rn(op2 * inv1 * sg(b.x), op3 * inv1 * sg(b.y));
      tokCheckOutH2<PV_HACC || APPROX>(asU32(h0), asU32(h1), i0, i1, n, outBad);
      *reinterpret_cast<half2*>(Ys + g * D + e) = h0;
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = h1;
    }
#endif
    tokFlushOutH2<!E8 && (PV_HACC || APPROX)>(outBad, p.pvOvf);
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
  };
  const int gs0 = cks; advCK();
  const int gs1 = cks; advCK();
  const int gs2 = cks;
#if LF_CHAI_QKV_NOGATE
  if (!p.noGate) barWait(g0Full, 0);
#else
  barWait(g0Full, 0);
#endif
  writeOut(qt0 * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs0 * L::KV_SLOT + wg * KV_B), acc0, peaks0, l0_0, l1_0);
#if LF_CHAI_QKV_NOGATE
  if (!p.noGate) barWait(g1Full, 0);
#else
  barWait(g1Full, 0);
#endif
  writeOut((qt0 + 1) * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs1 * L::KV_SLOT + wg * KV_B), acc1, peaks1, l0_1, l1_1);
  if (hasQ2) {
#if LF_CHAI_QKV_NOGATE
    if (!p.noGate) barWait(g2Full, 0);
#else
    barWait(g2Full, 0);
#endif
    writeOut((qt0 + 2) * BQ, reinterpret_cast<const half*>(smem + L::KV_OFF + (uint32_t)gs2 * L::KV_SLOT + wg * KV_B), acc2, peaks2, l0_2, l1_2);
  }
#endif
}
#else
;
#endif

static constexpr int VT_RAW = 48 * 64;             // 3,072 B per (sample, head, 64-key tile)
static constexpr int VT_SLAB = 512 + VT_RAW;       // 3,584 B: 512 B permanent e4m3 ONES (0x20=0.125) + 3,072 B V^T
static constexpr int QK8_B = 64 * 64;              // 4,096 B per (sample, head, 64-row) E4M3 padded-64 Q or K tile
struct VtParams : Params {
  CUtensorMap mvt;
  CUtensorMap mqk8;
  float vtScale;
};
#if LF_FL90
FL90_DEVI void fenceR14(uint32_t (&d)[14]) {
  asm volatile("" : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                    "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]));
}
FL90_DEVI void mmaO56_E8(uint32_t (&d)[14], const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k32.f16.e4m3.e4m3 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, 1, 1, 1;\n"
               : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),
                 "+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13])
               : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
FL90_DEVI uint32_t ex2_e4m3_pack4(uint32_t sLo, uint32_t sHi, uint32_t b) {
  uint32_t r0, r1, out;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r0) : "r"(sLo), "r"(0x00080008u), "r"(b));
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(r1) : "r"(sHi), "r"(0x00080008u), "r"(b));
  asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(out) : "r"(r0), "r"(r1));
  return out;
}
#endif

template <bool QK8 = false>
struct Lay6WgVT_T {
  static constexpr int NST = 4;
  static constexpr int FRONT = 36864;                            // 3B+2K (36 KiB) or 2B+3K or 6G (36 KiB; keeps ONES untouched!)
  static constexpr int STAGE = FRONT + 3 * VT_SLAB + 512;        // 48,128 B (1024-aligned for SWIZZLE_128B bias)
  static_assert((STAGE & 1023) == 0, "Lay6WgVT STAGE must be 1024-aligned");
  static constexpr int QK_B = QK8 ? QK8_B : KV_B;
  static constexpr int QONLY = 6 * QK_B;                         // 36,864 B (FP16) or 24,576 B (QK8)
  static constexpr int QGS = NST * STAGE;                        // 192,512 B
  static constexpr int BARS = QGS + QONLY;                       // 229,376 B or 217,088 B
  static constexpr int BYTES = BARS + (2 * NST + 3) * 8 + 1024;  // <= 230,488 B <= 232,448 B
  static constexpr int THREADS = 7 * 128;                        // 896 thr (6 math WGs @ 80 regs + 1 TMA WG @ 24 regs)
};
using Lay6WgVT = Lay6WgVT_T<false>;
static_assert(Lay6WgVT_T<false>::BYTES <= 232448 && Lay6WgVT_T<true>::BYTES <= 232448, "Lay6WgVT smem");

template <bool E8, int LAST_W, bool QK8 = false, bool BIAS_E8 = false>
__global__ void __launch_bounds__(Lay6WgVT_T<QK8>::THREADS, 1) tok90_6wg_pv8tK(const __grid_constant__ VtParams p)
#if LF_OWN(1)
{
#if LF_FL90
  using L = Lay6WgVT_T<QK8>;
  constexpr int NST = L::NST;
  constexpr int QK_B = L::QK_B;
  constexpr uint32_t BIAS_TX = BIAS_E8 ? 4096u : (uint32_t)BIAS_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_6wg_pv8tK LAST_W");
  static_assert(!QK8 || E8, "QK8 requires E8");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* empty = full + NST;
  uint64_t* qFull = empty + NST;
  uint64_t* qEmpty = qFull + 1;
  uint64_t* gFull = qEmpty + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  for (int s = 0; s < NST; ++s) {
    for (int smp = 0; smp < 3; ++smp) {
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + s * L::STAGE + L::FRONT + smp * VT_SLAB)[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, 1); barInit(empty + s, 24); }
    barInit(qFull, 1); barInit(qEmpty, 24); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (p.biasPre && tid == 768 && (int)blockIdx.x < p.items) {
    const int h0 = (int)blockIdx.x / p.perH, loc0 = (int)blockIdx.x - h0 * p.perH;
    Cfg6 c0; int qBase0; decodeCfg6(loc0, p.c6, p.rem, c0, qBase0);
    const int q0 = qBase0 + c0.q0;
    barExpect(full + 0, c0.is2x3 ? (3 * BIAS_TX + 2 * QK_B + 2 * VT_RAW) : (2 * BIAS_TX + 3 * QK_B + 3 * VT_RAW));
    tma3(su(smem) + 0u, &p.mb, full + 0, 0, q0 * BQ, h0);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 6) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if ((tid & 127) == 0) {
      uint32_t u = 0, k = 0, pph = 0, pStOff = 0; int ps = 0;
      for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
        const int h = item / p.perH, loc = item - h * p.perH;
        Cfg6 c; int qBase; decodeCfg6(loc, p.c6, p.rem, c, qBase);
        if (k > 0) barWait(qEmpty, (k - 1) & 1);
        const uint32_t qg = su(smem) + L::QGS;
        barExpect(qFull, 6 * QK_B);
        auto ldQ = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          if constexpr (QK8) {
            tma3(dst, &p.mqk8, qFull, h * 64, qt * BQ, s);
          } else {
            tma3(dst, &p.mq32, qFull, h * D, qt * BQ, s);
            tma3(dst + PL32, &p.mq, qFull, h * D + 32, qt * BQ, s);
          }
        };
        auto ldK = [&](uint32_t dst, uint64_t* bar, int t, int s) __attribute__((always_inline)) {
          if constexpr (QK8) {
            tma3(dst, &p.mqk8, bar, 1024 + h * 64, t * BK, s);
          } else {
            tma3(dst, &p.mq32, bar, Wd + h * D, t * BK, s);
            tma3(dst + PL32, &p.mq, bar, Wd + h * D + 32, t * BK, s);
          }
        };
        auto ldG = [&](uint32_t dst, int qt, int s) __attribute__((always_inline)) {
          tma3(dst, &p.mg, gFull, 3 * Wd + h * D, qt * BQ, s);
        };
        if (c.is2x3) {
          const int q0 = qBase + c.q0, q1 = qBase + c.q1, q2 = qBase + c.q2;
          ldQ(qg + 0 * QK_B, q0, c.s0); ldQ(qg + 1 * QK_B, q1, c.s0); ldQ(qg + 2 * QK_B, q2, c.s0);
          ldQ(qg + 3 * QK_B, q0, c.s1); ldQ(qg + 4 * QK_B, q1, c.s1); ldQ(qg + 5 * QK_B, q2, c.s1);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            const bool pre0 = (u == 0u && p.biasPre);
            if (!pre0) barExpect(full + ps, 3 * BIAS_TX + 2 * QK_B + 2 * VT_RAW);
            if (!pre0) tma3(st + 0 * BIAS_B, &p.mb, full + ps, t * BK, q0 * BQ, h);
            tma3(st + 1 * BIAS_B, &p.mb, full + ps, t * BK, q1 * BQ, h);
            tma3(st + 2 * BIAS_B, &p.mb, full + ps, t * BK, q2 * BQ, h);
            ldK(st + 3 * BIAS_B + 0 * QK_B, full + ps, t, c.s0);
            ldK(st + 3 * BIAS_B + 1 * QK_B, full + ps, t, c.s1);
            const uint32_t vt = st + L::FRONT;
            tma3(vt + 0 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s0 * p.heads + h);
            tma3(vt + 1 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s1 * p.heads + h);
            ++u; if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; } else pStOff += (uint32_t)L::STAGE;
          }
          if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
          const uint32_t gst = su(smem) + pStOff;
          barExpect(gFull, 6 * KV_B);
          ldG(gst + 0 * KV_B, q0, c.s0); ldG(gst + 1 * KV_B, q1, c.s0); ldG(gst + 2 * KV_B, q2, c.s0);
          ldG(gst + 3 * KV_B, q0, c.s1); ldG(gst + 4 * KV_B, q1, c.s1); ldG(gst + 5 * KV_B, q2, c.s1);
        } else {
          const int q0 = qBase + c.q0, q1 = qBase + c.q1;
          ldQ(qg + 0 * QK_B, q0, c.s0); ldQ(qg + 1 * QK_B, q1, c.s0);
          ldQ(qg + 2 * QK_B, q0, c.s1); ldQ(qg + 3 * QK_B, q1, c.s1);
          ldQ(qg + 4 * QK_B, q0, c.s2); ldQ(qg + 5 * QK_B, q1, c.s2);
          for (int t = 0; t < tiles; ++t) {
            if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
            const uint32_t st = su(smem) + pStOff;
            const bool pre0 = (u == 0u && p.biasPre);
            if (!pre0) barExpect(full + ps, 2 * BIAS_TX + 3 * QK_B + 3 * VT_RAW);
            if (!pre0) tma3(st + 0 * BIAS_B, &p.mb, full + ps, t * BK, q0 * BQ, h);
            tma3(st + 1 * BIAS_B, &p.mb, full + ps, t * BK, q1 * BQ, h);
            ldK(st + 2 * BIAS_B + 0 * QK_B, full + ps, t, c.s0);
            ldK(st + 2 * BIAS_B + 1 * QK_B, full + ps, t, c.s1);
            ldK(st + 2 * BIAS_B + 2 * QK_B, full + ps, t, c.s2);
            const uint32_t vt = st + L::FRONT;
            tma3(vt + 0 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s0 * p.heads + h);
            tma3(vt + 1 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s1 * p.heads + h);
            tma3(vt + 2 * VT_SLAB + 512, &p.mvt, full + ps, 0, t * 24, c.s2 * p.heads + h);
            ++u; if (++ps == NST) { ps = 0; pph ^= 1u; pStOff = 0u; } else pStOff += (uint32_t)L::STAGE;
          }
          if (u >= (uint32_t)NST) barWait(empty + ps, pph ^ 1u);
          const uint32_t gst = su(smem) + pStOff;
          barExpect(gFull, 6 * KV_B);
          ldG(gst + 0 * KV_B, q0, c.s0); ldG(gst + 1 * KV_B, q1, c.s0);
          ldG(gst + 2 * KV_B, q0, c.s1); ldG(gst + 3 * KV_B, q1, c.s1);
          ldG(gst + 4 * KV_B, q0, c.s2); ldG(gst + 5 * KV_B, q1, c.s2);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI = ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t STAGE_B = (uint32_t)L::STAGE, STAGE_D = STAGE_B >> 4;
  const uint32_t qBaseU = __shfl_sync(~0u, su(smem) + L::QGS + wg * QK_B, 0);
  const uint64_t dq0 = desc64(qBaseU), dq1 = desc64(qBaseU) + 2ull, dq2 = desc32(qBaseU + PL32);
  half* qp32 = reinterpret_cast<half*>(smem + L::QGS + wg * QK_B);
  half* qp16 = qp32 + BK * 32;
  half* Ys = QK8 ? reinterpret_cast<half*>(smem + L::QGS + wg * QK_B + warp * 768) : (qp32 + (size_t)warp * 16 * D);
  int cs = 0; uint32_t cph = 0, cStOff = 0, cSD = 0, k = 0;
  for (int item = (int)blockIdx.x; item < p.items; item += (int)gridDim.x, ++k) {
    const int h = item / p.perH, loc = item - h * p.perH;
    Cfg6 c; int qBase; decodeCfg6(loc, p.c6, p.rem, c, qBase);
    const int vIdx = c.is2x3 ? (wg >= 3 ? 1 : 0) : (wg >> 1);
    const int row  = c.is2x3 ? ((wg < 3) ? c.s0 : c.s1) : ((wg < 2) ? c.s0 : ((wg < 4) ? c.s1 : c.s2));
    const int qt   = qBase + (c.is2x3 ? ((wg % 3 == 0) ? c.q0 : ((wg % 3 == 1) ? c.q1 : c.q2)) : ((wg & 1) ? c.q1 : c.q0));
    const int q0 = qt * BQ;
    const bool active = (wg != c.deadWg) && (qt < QT);
    const uint32_t bOffStage = (uint32_t)((c.is2x3 ? (wg % 3) : (wg & 1)) * BIAS_B);
    const uint32_t kOffStage = (uint32_t)((c.is2x3 ? 3 * BIAS_B : 2 * BIAS_B) + vIdx * QK_B);
    barWait(qFull, k & 1);
    if (!active) {
      for (int t = 0; t < tiles; ++t) {
        barWait(full + cs, cph); __syncwarp(); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
        if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
      }
      barWait(gFull, k & 1); __syncwarp(); if (lane == 0) barArrive(qEmpty);
      continue;
    }
    const int ql = warp * 16 + g;
    if constexpr (!QK8) {
      const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int r = ql + rr * 8, col = (tig ^ ((r >> 1) & 3)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp32 + r * 32 + tig * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp32 + r * 32 + tig * 8) = v;
      }
      {
        const int r = warp * 16 + (lane >> 1), ch = lane & 1, col = 32 + (ch ^ ((r >> 2) & 1)) * 8;
        uint4 v = *reinterpret_cast<const uint4*>(qp16 + r * 16 + ch * 8);
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 f = __half22float2(asH2(u4[j]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * j)); f.x += qbv.x; f.y += qbv.y; }
          u4[j] = pack2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(qp16 + r * 16 + ch * 8) = v;
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
    const uint32_t k0Base = __shfl_sync(~0u, su(smem) + kOffStage, 0);
    const uint32_t v0Base = __shfl_sync(~0u, su(smem) + L::FRONT + vIdx * VT_SLAB, 0);
    const uint32_t kd64_0 = (uint32_t)desc64(k0Base), kd32_0 = (uint32_t)desc32(k0Base + PL32);
    const uint32_t vd0    = (uint32_t)((v0Base >> 4) & 0x3fffu);
    uint32_t acc[14] = {0};
    __half2 peaks = __float2half2_rn(-INFINITY), threshold{}; uint32_t bFold = 0u;
    auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
      constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value, LAST_M = decltype(lastTag)::value;
      uint32_t S[keys / 4];
      barWait(full + cs, cph);
      const uint32_t bS = su(smem) + cStOff + bOffStage;
      loadBiasKeys<keys, BIAS_E8>(bS, brow, bkb, S);
      if constexpr (LAST_M == 1) {
#pragma unroll
        for (int nb = TOK_MASK0<keys>; nb < keys / 8; ++nb) {
          const int jg = t * BK + nb * 8 + tig * 2;
          if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
      fenceR(S); wgFence();
      const uint32_t k64Lo = kd64_0 + cSD;
      const uint64_t dk0 = D64_HI | (uint64_t)k64Lo, dk1 = D64_HI | (uint64_t)(k64Lo + 2u);
      if constexpr (QK8) {
        if constexpr (keys == 16)      { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq1, dk1); }
        else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq1, dk1); }
        else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0);  mmaS8_48_SS(S, dq1, dk1); }
        else                           { mmaS8_SS(S, dq0, dk0);     mmaS8_SS(S, dq1, dk1); }
      } else {
        const uint64_t dk2 = D32_HI | (uint64_t)(kd32_0 + cSD);
        if constexpr (keys == 16)      { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2); }
        else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2); }
        else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0);   mmaS48_SS(S, dq1, dk1);   mmaS48_SS(S, dq2, dk2); }
        else                           { mmaS_SS(S, dq0, dk0);     mmaS_SS(S, dq1, dk1);     mmaS_SS(S, dq2, dk2); }
      }
      wgCommit(); wgWait0(); fenceR(S);
      __half2 x0, x1;
      tokRowMax<keys, true>(S, x0, x1);
      if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
        __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
        both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
        const float2 sf = __half22float2(both);
        const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
        const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
        const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
        if constexpr (!FIRST_M) {
          uint32_t sc;
          asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
          asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
          const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
          const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
          for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
        }
        threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
        peaks = uNew;
      }
      const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
      uint32_t p8[8];
      p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
      if constexpr (keys >= 32) {
        p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1);
      } else { p8[2] = 0u; p8[3] = 0u; }
      if constexpr (keys == 64) {
        p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
        p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
      } else if constexpr (keys == 48) {
        p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
        p8[6] = 0u; p8[7] = 0u;
      } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
      fenceR14(acc); fenceR(p8); wgFence();
      const uint32_t vLo = vd0 + cSD;
      mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
      if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
      wgCommit(); wgWait0(); fenceR14(acc);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + cs);
      if (++cs == NST) { cs = 0; cph ^= 1u; cStOff = 0u; cSD = 0u; } else { cStOff += STAGE_B; cSD += STAGE_D; }
    };
    doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
    for (int t = 1; t < tiles - 1; ++t) doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

    const int i0 = q0 + ql, i1 = q0 + ql + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if ((((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
         ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) && p.pvOvf) {
      atomicExch(p.pvOvf, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
    barWait(gFull, k & 1);
    const half* Gs = reinterpret_cast<const half*>(smem + cStOff + (uint32_t)wg * KV_B);
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = q0 + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = q0 + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c0);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(qEmpty);
  }
#endif
}
#else
;
#endif

template <bool QK8 = false>
struct Lay5s1qVT_T {
  static constexpr int NB = 4;
  static constexpr int NK = 3;
  static constexpr int NV = 3;
  static constexpr int PLANE = QK8 ? QK8_B : 2048;
  static constexpr int QCHUNK = 5 * 64 * 16 * 2;                         // 10,240 B (FP16 only)
  static constexpr int BIAS_RING = NB * BIAS_B;                          // 32,768 B
  static constexpr int K_SLOT = QK8 ? (5 * QK8_B) : (3 * QCHUNK);        // 20,480 B (QK8) or 30,720 B (FP16)
  static constexpr int KV_TX = QK8 ? (5 * QK8_B) : (5 * KV_B);           // 20,480 B (QK8) or 30,720 B (FP16)
  static constexpr int G_TX = 5 * KV_B;                                  // 30,720 B
  static constexpr int V_SLOT = 5 * VT_SLAB + 512;                       // 18,432 B (1024-aligned)
  static_assert((V_SLOT & 1023) == 0, "Lay5s1qVT V_SLOT aligned");
  static constexpr int K_OFF = BIAS_RING;                                // 32,768 B
  static constexpr int V_OFF = K_OFF + NK * K_SLOT;
  static constexpr int Q_OFF = V_OFF + NV * V_SLOT;
  static constexpr int QONLY = K_SLOT;
  static constexpr int BARS = Q_OFF + QONLY;
  static constexpr int BYTES = BARS + (2 * NB + 2 * NK + 2 * NV + 2) * 8 + 1024;
  static constexpr int THREADS = 6 * 128;
};
using Lay5s1qVT = Lay5s1qVT_T<false>;
static_assert(Lay5s1qVT_T<false>::BYTES <= 232448 && Lay5s1qVT_T<true>::BYTES <= 232448, "Lay5s1qVT smem");

template <bool E8, int LAST_W, bool QK8 = false>
__global__ void __launch_bounds__(Lay5s1qVT_T<QK8>::THREADS, 1) tok90_5s1q_pv8tK(const __grid_constant__ VtParams p)
#if LF_OWN(1)
{
#if LF_FL90
  using L = Lay5s1qVT_T<QK8>;
  constexpr int NB = L::NB, NK = L::NK, NV = L::NV;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s1q_pv8tK LAST_W");
  static_assert(!QK8 || E8, "QK8 requires E8");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull  = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty = bFull + NB;
  uint64_t* kFull  = bEmpty + NB;
  uint64_t* kEmpty = kFull + NK;
  uint64_t* vFull  = kEmpty + NK;
  uint64_t* vEmpty = vFull + NV;
  uint64_t* qFull  = vEmpty + NV;
  uint64_t* gFull  = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  for (int s = 0; s < NV; ++s)
    for (int smp = 0; smp < 5; ++smp)
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::V_OFF + s * L::V_SLOT + smp * VT_SLAB)[tid] = 0x20202020u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 20); }
    for (int s = 0; s < NK; ++s) { barInit(kFull + s, 1); barInit(kEmpty + s, 20); }
    for (int s = 0; s < NV; ++s) { barInit(vFull + s, 1); barInit(vEmpty + s, 20); }
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / QT, qt = item - h * QT;
  if (p.biasPre && tid == 640) {
    barExpect(bFull + 0, BIAS_B);
    tma3(su(smem) + 0u, &p.mb, bFull + 0, 0, qt * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      barExpect(qFull, L::KV_TX);
      if constexpr (QK8) {
        tma3(su(smem) + L::Q_OFF, &p.mqk8, qFull, h * 64, qt * BQ, 0);
      } else {
        const uint32_t qg = su(smem) + L::Q_OFF;
        tma3(qg + 0 * L::QCHUNK, &p.mq, qFull, h * D + 0,  qt * BQ, 0);
        tma3(qg + 1 * L::QCHUNK, &p.mq, qFull, h * D + 16, qt * BQ, 0);
        tma3(qg + 2 * L::QCHUNK, &p.mq, qFull, h * D + 32, qt * BQ, 0);
      }
      int ks = 0, bs = 0, vs = 0; uint32_t kph = 0, bph = 0, vph = 0;
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (t >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(kFull + ks, L::KV_TX);
        const uint32_t kdst = su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT;
        if constexpr (QK8) {
          tma3(kdst, &p.mqk8, kFull + ks, 1024 + h * 64, t * BK, 0);
        } else {
          tma3(kdst + 0 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 0,  t * BK, 0);
          tma3(kdst + 1 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 16, t * BK, 0);
          tma3(kdst + 2 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 32, t * BK, 0);
        }
        if (++ks == NK) { ks = 0; kph ^= 1u; }
        if (t > 0 || !p.biasPre) {
          if (t >= NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_B);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt * BQ, h);
        }
        if (++bs == NB) { bs = 0; bph ^= 1u; }
        if (t >= NV) barWait(vEmpty + vs, vph ^ 1u);
        barExpect(vFull + vs, 5 * VT_RAW);
        const uint32_t vtBase = su(smem) + L::V_OFF + (uint32_t)vs * L::V_SLOT;
#pragma unroll
        for (int s = 0; s < 5; ++s)
          tma3(vtBase + (uint32_t)(s * VT_SLAB + 512), &p.mvt, vFull + vs, 0, t * 24, s * p.heads + h);
        if (++vs == NV) { vs = 0; vph ^= 1u; }
      }
      if constexpr (QK8) {
#pragma unroll
        for (int s = 0; s < NK; ++s) { if (tiles > s) barWait(kEmpty + s, ((tiles - 1 - s) / NK) & 1u); }
        barExpect(gFull, L::G_TX);
        tma3(su(smem) + L::K_OFF, &p.mg, gFull, 3 * Wd + h * D, qt * BQ, 0);
      } else {
        if (tiles >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(gFull, L::G_TX);
        tma3(su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT, &p.mg, gFull, 3 * Wd + h * D, qt * BQ, 0);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI  = ((uint64_t)(512 >> 4) << 32)  | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI  = ((uint64_t)(256 >> 4) << 32)  | ((uint64_t)3 << 62);
  constexpr uint64_t D_HI    = QK8 ? D64_HI : D32_HI;
  constexpr uint64_t DVT_HI  = (8ull << 16) | (32ull << 32);
  constexpr uint32_t K_D = (uint32_t)L::K_SLOT >> 4, V_D = (uint32_t)L::V_SLOT >> 4;
  constexpr uint32_t QC_D = (uint32_t)L::QCHUNK >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const uint32_t kd0 = (uint32_t)(((smBase + (uint32_t)(L::K_OFF + wg * L::PLANE)) >> 4) & 0x3fffu);
  const uint32_t vd0 = (uint32_t)(((smBase + (uint32_t)(L::V_OFF + wg * VT_SLAB)) >> 4) & 0x3fffu);
  const uint32_t qBaseU = smBase + (uint32_t)(L::Q_OFF + wg * L::PLANE);
  const uint64_t dq0 = D_HI | (uint64_t)((qBaseU >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  half* Ys = QK8 ? reinterpret_cast<half*>(smem + L::Q_OFF + wg * QK8_B + warp * 768)
                 : reinterpret_cast<half*>(smem + L::Q_OFF + (wg * 4 + warp) * 1536);

  barWait(qFull, 0);
  if constexpr (!QK8) {
    const int ltid = tid & 127;
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      uint8_t* qp = smem + L::Q_OFF + ch * L::QCHUNK + wg * 2048;
      const int r = ltid >> 1, c = ltid & 1;
      const int col = ch * 16 + (c ^ ((r >> 2) & 1)) * 8;
      uint4* ptr = reinterpret_cast<uint4*>(qp + r * 32 + c * 16);
      uint4 v = *ptr;
      uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(asH2(u4[k]));
        if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
        u4[k] = pack2(f.x * qs, f.y * qs);
      }
      *ptr = v;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }

  uint32_t acc[14] = {0};
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{}; uint32_t bFold = 0u;
  int cks = 0, cvs = 0; uint32_t ckph = 0u, cvph = 0u;

  auto loadBias = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + bs, bph);
    const uint32_t bS = smBase + (uint32_t)bs * BIAS_B;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(bEmpty + bs);
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = TOK_MASK0<keys>; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQK = [&](uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t dk0 = D_HI | (uint64_t)(kd0 + kSD);
    if constexpr (QK8) {
      if constexpr (keys == 16)      { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq0 + 2ull, dk0 + 2ull); }
      else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq0 + 2ull, dk0 + 2ull); }
      else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0);  mmaS8_48_SS(S, dq0 + 2ull, dk0 + 2ull); }
      else                           { mmaS8_SS(S, dq0, dk0);     mmaS8_SS(S, dq0 + 2ull, dk0 + 2ull); }
    } else {
      if constexpr (keys == 16)      { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq0 + QC_D, dk0 + QC_D); mmaSTail_SS(S, dq0 + 2u * QC_D, dk0 + 2u * QC_D); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq0 + QC_D, dk0 + QC_D); mmaSHalf_SS(S, dq0 + 2u * QC_D, dk0 + 2u * QC_D); }
      else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0);   mmaS48_SS(S, dq0 + QC_D, dk0 + QC_D);   mmaS48_SS(S, dq0 + 2u * QC_D, dk0 + 2u * QC_D); }
      else                           { mmaS_SS(S, dq0, dk0);     mmaS_SS(S, dq0 + QC_D, dk0 + QC_D);     mmaS_SS(S, dq0 + 2u * QC_D, dk0 + 2u * QC_D); }
    }
    wgCommit();
  };
  auto runPV8 = [&](uint32_t vSD, auto& S, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, true>(S, x0, x1);
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    uint32_t p8[8];
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    fenceR14(acc); fenceR(p8); wgFence();
    const uint32_t vLo = vd0 + vSD;
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit();
  };
  auto doOverlap = [&](int t, auto& Scur, auto& Snxt, auto curKeysTag, auto firstTag, auto nxtKeysTag, auto nxtLastTag) __attribute__((always_inline)) {
    const int vSlot = cvs; const uint32_t vPh = cvph; if (++cvs == NV) { cvs = 0; cvph ^= 1u; }
    const int kSlotN = cks; const uint32_t kPhN = ckph; if (++cks == NK) { cks = 0; ckph ^= 1u; }
    const int bSlotN = (t + 1) & 3; const uint32_t bPhN = (uint32_t)(((t + 1) >> 2) & 1);
    barWait(vFull + vSlot, vPh);
    runPV8((uint32_t)vSlot * V_D, Scur, curKeysTag, firstTag);
    loadBias(bSlotN, bPhN, t + 1, Snxt, nxtKeysTag, nxtLastTag);
    barWait(kFull + kSlotN, kPhN);
    runQK((uint32_t)kSlotN * K_D, Snxt, nxtKeysTag);
    wgWait1(); fenceR(Scur); fenceR14(acc);
    if (lane == 0) barArrive(vEmpty + vSlot);
    wgWait0(); fenceR(Snxt);
    if (lane == 0) barArrive(kEmpty + kSlotN);
  };
  auto doFinalPV = [&](auto& SL, auto lastKeysTag) __attribute__((always_inline)) {
    const int vSlot = cvs; const uint32_t vPh = cvph; if (++cvs == NV) { cvs = 0; cvph ^= 1u; }
    barWait(vFull + vSlot, vPh);
    runPV8((uint32_t)vSlot * V_D, SL, lastKeysTag, std::integral_constant<int, 0>{});
    wgWait0(); fenceR(SL); fenceR14(acc);
    if (lane == 0) barArrive(vEmpty + vSlot);
  };

  uint32_t S0[16], S1[16], SL[LAST_W / 4];
  {
    const int kSlot = cks; const uint32_t kPh = ckph; if (++cks == NK) { cks = 0; ckph ^= 1u; }
    loadBias(0, 0u, 0, S0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
    barWait(kFull + kSlot, kPh);
    runQK((uint32_t)kSlot * K_D, S0, std::integral_constant<int, 64>{});
    wgWait0(); fenceR(S0);
    if (lane == 0) barArrive(kEmpty + kSlot);
  }
  if (tiles == 2) {
    doOverlap(0, S0, SL, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 1>{});
  } else {
    doOverlap(0, S0, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
#pragma unroll
    for (int i = 0; i < 16; ++i) S0[i] = S1[i];
#pragma unroll 1
    for (int t = 1; t < tiles - 2; ++t) {
      doOverlap(t, S0, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
#pragma unroll
      for (int i = 0; i < 16; ++i) S0[i] = S1[i];
    }
    doOverlap(tiles - 2, S0, SL, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 1>{});
  }
  doFinalPV(SL, std::integral_constant<int, LAST_W>{});

  const int gs = cks;
  const int qOff = qt * BQ, i0 = qOff + ql, i1 = i0 + 8;
  uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
    ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
  }
  const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
  if ((((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
       ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) && p.pvOvf) {
    atomicExch(p.pvOvf, 1u);
  }
  tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
  const float inv0 = scV / l0, inv1 = scV / l1;
  barWait(gFull, 0);
  const half* Gs = QK8 ? reinterpret_cast<const half*>(smem + L::K_OFF + wg * KV_B)
                       : reinterpret_cast<const half*>(smem + L::K_OFF + (uint32_t)gs * L::K_SLOT + wg * KV_B);
  if constexpr (QK8) asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  else               asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
    const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
    const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    if constexpr (E8) {
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
      continue;
    }
    *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
    *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
  }
  __syncwarp();
  if constexpr (E8) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = qOff + warp * 16 + r;
      if (uu < 48 && i < n)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)wg * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
    }
  } else {
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      const int uu = kk * 32 + lane, r = uu / 6, c0 = (uu % 6) * 8, i = qOff + warp * 16 + r;
      if (i < n)
        *reinterpret_cast<uint4*>(p.out + (size_t)wg * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
            *reinterpret_cast<const uint4*>(Ys + r * D + c0);
    }
  }
#endif
}
#else
;
#endif

struct Lay5sM32VT {
  static constexpr int NB = 4;
  static constexpr int NK = 3;
  static constexpr int NV = 3;
  static constexpr int BIAS_SLOT = 3 * BIAS_B;                           // 24,576 B (1024-aligned)
  static constexpr int BIAS_RING = NB * BIAS_SLOT;                       // 98,304 B
  static constexpr int K_SLOT = 3 * QK8_B;                               // 12,288 B (1024-aligned)
  static constexpr int V_SLOT = 3 * VT_SLAB + 512;                       // 11,264 B (1024-aligned)
  static_assert((V_SLOT & 1023) == 0, "Lay5sM32VT V_SLOT aligned");
  static constexpr int K_OFF = BIAS_RING;                                // 98,304 B
  static constexpr int V_OFF = K_OFF + NK * K_SLOT;                      // 135,168 B
  static constexpr int Q_OFF = V_OFF + NV * V_SLOT;                      // 168,960 B
  static constexpr int QONLY = 5 * QK8_B;                                // 20,480 B
  static constexpr int G_OFF = Q_OFF + QONLY;                            // 189,440 B
  static constexpr int GONLY = 5 * KV_B;                                 // 30,720 B
  static constexpr int BARS = G_OFF + GONLY;                             // 220,160 B
  static constexpr int BYTES = BARS + (2 * NB + 2 * NK + 2 * NV + 2) * 8 + 1024; // 221,360 B <= 232,448 B
  static constexpr int THREADS = 6 * 128;
};
static_assert(Lay5sM32VT::BYTES <= 232448, "Lay5sM32VT smem");

struct M32VtParams : VtParams {
  CUtensorMap mqk2q; // QK8 {64, 128, 1} SW64 (2 consecutive query tiles)
  CUtensorMap mqk3q; // QK8 {64, 192, 1} SW64 (3 consecutive query tiles)
  CUtensorMap mg2q;  // qkvg {48, 128, 1} unswizzled
  CUtensorMap mg3q;  // qkvg {48, 192, 1} unswizzled
  CUtensorMap mg3s;  // qkvg {48, 64, 3} unswizzled (pm.mg reused as {48, 64, 2})
};

template <int LAST_W>
__global__ void __launch_bounds__(Lay5sM32VT::THREADS, 1) tok90_m32_pv8tK(const __grid_constant__ M32VtParams p)
#if LF_OWN(3)
{
#if LF_FL90
  using L = Lay5sM32VT;
  constexpr int NB = L::NB, NK = L::NK, NV = L::NV;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_m32_pv8tK LAST_W");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull  = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty = bFull + NB;
  uint64_t* kFull  = bEmpty + NB;
  uint64_t* kEmpty = kFull + NK;
  uint64_t* vFull  = kEmpty + NK;
  uint64_t* vEmpty = vFull + NV;
  uint64_t* qFull  = vEmpty + NV;
  uint64_t* gFull  = qFull + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  for (int s = 0; s < NV; ++s)
    for (int smp = 0; smp < 3; ++smp)
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::V_OFF + s * L::V_SLOT + smp * VT_SLAB)[tid] = 0x20202020u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 20); }
    for (int s = 0; s < NK; ++s) { barInit(kFull + s, 1); barInit(kEmpty + s, 20); }
    for (int s = 0; s < NV; ++s) { barInit(vFull + s, 1); barInit(vEmpty + s, 20); }
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / 7, blkIdx = item - h * 7;
  const uint32_t sh = 4u * (uint32_t)blkIdx;
  const int nB = 3 - (blkIdx == 0);
  const int bQ0 = (int)((0x00413410u >> sh) & 7u);
  const int nS = 5 - nB, sContig = (blkIdx != 3);
  const int s0 = (int)((0x03300120u >> sh) & 3u);
  const int s1 = s0 + (blkIdx == 3 ? 4 : 1);
  const int r1Off = ((blkIdx & 3) == 1);
  const uint32_t my = (blkIdx == 0) ? 0x54210u : (blkIdx == 3) ? 0x51840u : ((blkIdx & 1) ? 0x95840u : 0x95140u);
  if (p.biasPre && tid == 640) {
    barExpect(bFull + 0, (uint32_t)nB * BIAS_B);
    if (nB == 3) {
      tma3(su(smem), &p.mq48, bFull + 0, 0, bQ0 * BQ, h);
    } else {
      tma3(su(smem),          &p.mb, bFull + 0, 0, 0,      h);
      tma3(su(smem) + BIAS_B, &p.mb, bFull + 0, 0, 6 * BQ, h);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t smU = su(smem);
      const uint32_t kTx = (uint32_t)nS * QK8_B;
      const uint32_t vTx = (uint32_t)nS * VT_RAW;
      const uint32_t bTx = (uint32_t)nB * BIAS_B;
      barExpect(qFull, 5u * QK8_B);
      if (nS == 3) {
        tma3(smU + L::Q_OFF,              &p.mq,    qFull, h * 64, 0,      0);
        tma3(smU + L::Q_OFF + 3u * QK8_B, &p.mq32,  qFull, h * 64, 6 * BQ, 0);
      } else if (blkIdx & 1) {
        tma3(smU + L::Q_OFF,              &p.mqk3q, qFull, h * 64, bQ0 * BQ,           s0);
        tma3(smU + L::Q_OFF + 3u * QK8_B, &p.mqk2q, qFull, h * 64, (bQ0 + r1Off) * BQ, s1);
      } else {
        tma3(smU + L::Q_OFF,              &p.mqk2q, qFull, h * 64, bQ0 * BQ,           s0);
        tma3(smU + L::Q_OFF + 2u * QK8_B, &p.mqk3q, qFull, h * 64, (bQ0 + r1Off) * BQ, s1);
      }
      int ks = 0, bs = 0, vs = 0; uint32_t kph = 0, bph = 0, vph = 0;
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (t >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(kFull + ks, kTx);
        const uint32_t kdst = smU + L::K_OFF + (uint32_t)ks * L::K_SLOT;
        if (nS == 3)      tma3(kdst, &p.mq,   kFull + ks, 1024 + h * 64, t * BK, s0);
        else if (sContig) tma3(kdst, &p.mq32, kFull + ks, 1024 + h * 64, t * BK, s0);
        else              tma3(kdst, &p.mqk8, kFull + ks, 1024 + h * 64, t * BK, 0);
        if (++ks == NK) { ks = 0; kph ^= 1u; }
        if (t > 0 || !p.biasPre) {
          if (t >= NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, bTx);
          const uint32_t bDst = smU + (uint32_t)bs * L::BIAS_SLOT;
          if (nB == 3) {
            tma3(bDst, &p.mq48, bFull + bs, t * BK, bQ0 * BQ, h);
          } else {
            tma3(bDst,          &p.mb, bFull + bs, t * BK, 0,      h);
            tma3(bDst + BIAS_B, &p.mb, bFull + bs, t * BK, 6 * BQ, h);
          }
        }
        if (++bs == NB) { bs = 0; bph ^= 1u; }
        if (t >= NV) barWait(vEmpty + vs, vph ^ 1u);
        barExpect(vFull + vs, vTx);
        const uint32_t vtBase = smU + L::V_OFF + (uint32_t)vs * L::V_SLOT;
        tma3(vtBase + 512u,                     &p.mvt, vFull + vs, 0, t * 24, s0 * p.heads + h);
        tma3(vtBase + (uint32_t)VT_SLAB + 512u, &p.mvt, vFull + vs, 0, t * 24, s1 * p.heads + h);
        if (nS == 3)
          tma3(vtBase + 2u * (uint32_t)VT_SLAB + 512u, &p.mvt, vFull + vs, 0, t * 24, 2 * p.heads + h);
        if (++vs == NV) { vs = 0; vph ^= 1u; }
      }
      barExpect(gFull, 5u * KV_B);
      if (nS == 3) {
        tma3(smU + L::G_OFF,             &p.mg3s, gFull, 3 * Wd + h * D, 0,      0);
        tma3(smU + L::G_OFF + 3u * KV_B, &p.mg,   gFull, 3 * Wd + h * D, 6 * BQ, 0);
      } else if (blkIdx & 1) {
        tma3(smU + L::G_OFF,             &p.mg3q, gFull, 3 * Wd + h * D, bQ0 * BQ,           s0);
        tma3(smU + L::G_OFF + 3u * KV_B, &p.mg2q, gFull, 3 * Wd + h * D, (bQ0 + r1Off) * BQ, s1);
      } else {
        tma3(smU + L::G_OFF,             &p.mg2q, gFull, 3 * Wd + h * D, bQ0 * BQ,           s0);
        tma3(smU + L::G_OFF + 2u * KV_B, &p.mg3q, gFull, 3 * Wd + h * D, (bQ0 + r1Off) * BQ, s1);
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t myW = (my >> (wg * 4)) & 15u;
  const int myS = (int)(myW & 3u), myB = (int)(myW >> 2);
  const int mySamp = s0 + (myS << (2 * (blkIdx == 3)));
  const int myQt = (nB == 2) ? (myB * 6) : (bQ0 + myB);
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  constexpr uint32_t K_D = (uint32_t)L::K_SLOT >> 4, V_D = (uint32_t)L::V_SLOT >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  const uint32_t kd0 = (uint32_t)(((smBase + (uint32_t)(L::K_OFF + myS * QK8_B)) >> 4) & 0x3fffu);
  const uint32_t vd0 = (uint32_t)(((smBase + (uint32_t)(L::V_OFF + myS * VT_SLAB)) >> 4) & 0x3fffu);
  const uint32_t bBaseMy = smBase + (uint32_t)myB * BIAS_B;
  const uint32_t qBaseU = smBase + (uint32_t)(L::Q_OFF + wg * QK8_B);
  const uint64_t dq0 = D64_HI | (uint64_t)((qBaseU >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  half* Ys = reinterpret_cast<half*>(smem + L::Q_OFF + wg * QK8_B + warp * 768);

  barWait(qFull, 0);

  uint32_t acc[14] = {0};
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{}; uint32_t bFold = 0u;
  int cks = 0, cvs = 0; uint32_t ckph = 0u, cvph = 0u;

  auto loadBias = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + bs, bph);
    const uint32_t bS = bBaseMy + (uint32_t)bs * L::BIAS_SLOT;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4]; ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(bEmpty + bs);
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = TOK_MASK0<keys>; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQK = [&](uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t dk0 = D64_HI | (uint64_t)(kd0 + kSD);
    if constexpr (keys == 16)      { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq0 + 2ull, dk0 + 2ull); }
    else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq0 + 2ull, dk0 + 2ull); }
    else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0);  mmaS8_48_SS(S, dq0 + 2ull, dk0 + 2ull); }
    else                           { mmaS8_SS(S, dq0, dk0);     mmaS8_SS(S, dq0 + 2ull, dk0 + 2ull); }
    wgCommit();
  };
  auto runPV8 = [&](uint32_t vSD, auto& S, auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, true>(S, x0, x1);
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    uint32_t p8[8];
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    fenceR14(acc); fenceR(p8); wgFence();
    const uint32_t vLo = vd0 + vSD;
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit();
  };
  auto doOverlap = [&](int t, auto& Scur, auto& Snxt, auto curKeysTag, auto firstTag, auto nxtKeysTag, auto nxtLastTag) __attribute__((always_inline)) {
    const int vSlot = cvs; const uint32_t vPh = cvph; if (++cvs == NV) { cvs = 0; cvph ^= 1u; }
    const int kSlotN = cks; const uint32_t kPhN = ckph; if (++cks == NK) { cks = 0; ckph ^= 1u; }
    const int bSlotN = (t + 1) & 3; const uint32_t bPhN = (uint32_t)(((t + 1) >> 2) & 1);
    barWait(vFull + vSlot, vPh);
    runPV8((uint32_t)vSlot * V_D, Scur, curKeysTag, firstTag);
    loadBias(bSlotN, bPhN, t + 1, Snxt, nxtKeysTag, nxtLastTag);
    barWait(kFull + kSlotN, kPhN);
    runQK((uint32_t)kSlotN * K_D, Snxt, nxtKeysTag);
    wgWait1(); fenceR(Scur); fenceR14(acc);
    if (lane == 0) barArrive(vEmpty + vSlot);
    wgWait0(); fenceR(Snxt);
    if (lane == 0) barArrive(kEmpty + kSlotN);
  };
  auto doFinalPV = [&](auto& SL, auto lastKeysTag) __attribute__((always_inline)) {
    const int vSlot = cvs; const uint32_t vPh = cvph; if (++cvs == NV) { cvs = 0; cvph ^= 1u; }
    barWait(vFull + vSlot, vPh);
    runPV8((uint32_t)vSlot * V_D, SL, lastKeysTag, std::integral_constant<int, 0>{});
    wgWait0(); fenceR(SL); fenceR14(acc);
    if (lane == 0) barArrive(vEmpty + vSlot);
  };

  uint32_t S0[16], S1[16], SL[LAST_W / 4];
  {
    const int kSlot = cks; const uint32_t kPh = ckph; if (++cks == NK) { cks = 0; ckph ^= 1u; }
    loadBias(0, 0u, 0, S0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
    barWait(kFull + kSlot, kPh);
    runQK((uint32_t)kSlot * K_D, S0, std::integral_constant<int, 64>{});
    wgWait0(); fenceR(S0);
    if (lane == 0) barArrive(kEmpty + kSlot);
  }
  doOverlap(0, S0, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
#pragma unroll
  for (int i = 0; i < 16; ++i) S0[i] = S1[i];
#pragma unroll 1
  for (int t = 1; t < tiles - 2; ++t) {
    doOverlap(t, S0, S1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
#pragma unroll
    for (int i = 0; i < 16; ++i) S0[i] = S1[i];
  }
  doOverlap(tiles - 2, S0, SL, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 1>{});
  doFinalPV(SL, std::integral_constant<int, LAST_W>{});

  const int qOff = myQt * BQ, i0 = qOff + ql, i1 = i0 + 8;
  uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
    ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
  }
  const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
  if ((((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
       ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) && p.pvOvf) {
    atomicExch(p.pvOvf, 1u);
  }
  tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float scV = p.e8 * 0.125f * p.vtScale;
  const float inv0 = scV / l0, inv1 = scV / l1;
  barWait(gFull, 0);
  const half* Gs = reinterpret_cast<const half*>(smem + L::G_OFF + wg * KV_B);
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
    const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
    const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
    *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
  }
  __syncwarp();
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int uu = kk * 32 + lane, r = uu / 3, c0 = (uu % 3) * 16, i = qOff + warp * 16 + r;
    if (uu < 48 && i < n)
      *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)mySamp * p.outRowStride + (size_t)i * p.outPosStride + h * D + c0) =
          *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c0);
  }
#endif
}
#else
;
#endif

template <bool QK8 = false>
struct Lay5s2qVT_T {
  static constexpr int NB = 4;
  static constexpr int NK = 3;
  static constexpr int NV = QK8 ? 3 : 2;
  static constexpr int PLANE = QK8 ? QK8_B : 2048;
  static constexpr int QCHUNK = 5 * 64 * 16 * 2;                         // 10,240 B (FP16 only)
  static constexpr int BIAS_RING = NB * BIAS_B;                          // 32,768 B
  static constexpr int K_SLOT = QK8 ? (5 * QK8_B) : (3 * QCHUNK);        // 20,480 B (QK8) or 30,720 B (FP16)
  static constexpr int KV_TX = QK8 ? (5 * QK8_B) : (5 * KV_B);           // 20,480 B (QK8) or 30,720 B (FP16)
  static constexpr int G_TX = 5 * KV_B;                                  // 30,720 B
  static constexpr int V_SLOT = 5 * VT_SLAB + 512;                       // 18,432 B (1024-aligned)
  static_assert((V_SLOT & 1023) == 0, "Lay5s2qVT V_SLOT aligned");
  static constexpr int K_OFF = BIAS_RING;                                // 32,768 B
  static constexpr int V_OFF = K_OFF + NK * K_SLOT;
  static constexpr int Q_OFF = V_OFF + NV * V_SLOT;
  static constexpr int QONLY = 2 * K_SLOT;
  static constexpr int BARS = Q_OFF + QONLY;
  static constexpr int BYTES = BARS + (2 * NB + 2 * NK + 2 * NV + 3) * 8 + 1024;
  static constexpr int THREADS = 6 * 128;
};
using Lay5s2qVT = Lay5s2qVT_T<false>;
static_assert(Lay5s2qVT_T<false>::BYTES <= 232448 && Lay5s2qVT_T<true>::BYTES <= 232448, "Lay5s2qVT smem");

template <bool E8, int LAST_W, bool QK8 = false, bool BIAS_E8 = false>
__global__ void __launch_bounds__(Lay5s2qVT_T<QK8>::THREADS, 1) tok90_5s2q_pv8tK(const __grid_constant__ VtParams p)
#if LF_OWN(1)
{
#if LF_FL90
  using L = Lay5s2qVT_T<QK8>;
  constexpr int NB = L::NB, NK = L::NK, NV = L::NV;
  constexpr uint32_t BIAS_TX = BIAS_E8 ? 4096u : (uint32_t)BIAS_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s2q_pv8tK LAST_W");
  static_assert(!QK8 || E8, "QK8 requires E8");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint64_t* bFull  = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty = bFull + NB;
  uint64_t* kFull  = bEmpty + NB;
  uint64_t* kEmpty = kFull + NK;
  uint64_t* vFull  = kEmpty + NK;
  uint64_t* vEmpty = vFull + NV;
  uint64_t* qFull  = vEmpty + NV;
  uint64_t* g0Full = qFull + 1;
  uint64_t* g1Full = g0Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, qPairs = (QT + 1) / 2, tiles = (n + BK - 1) / BK, Wd = p.heads * D;

  for (int s = 0; s < NV; ++s)
    for (int smp = 0; smp < 5; ++smp)
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::V_OFF + s * L::V_SLOT + smp * VT_SLAB)[tid] = 0x20202020u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 12); }
    for (int s = 0; s < NK; ++s) { barInit(kFull + s, 1); barInit(kEmpty + s, 20); }
    for (int s = 0; s < NV; ++s) { barInit(vFull + s, 1); barInit(vEmpty + s, 20); }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / qPairs, loc = item - h * qPairs;
  const int qt0 = loc * 2, qt1 = (qt0 + 1 < QT) ? (qt0 + 1) : qt0;
  const bool hasQ1 = (qt0 + 1 < QT);
  if (p.biasPre && tid == 640) {
    barExpect(bFull + 0, BIAS_TX);
    tma3(su(smem) + 0u, &p.mb, bFull + 0, 0, qt0 * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, 2 * L::KV_TX);
      if constexpr (QK8) {
        tma3(qg,             &p.mqk8, qFull, h * 64, qt0 * BQ, 0);
        tma3(qg + L::K_SLOT, &p.mqk8, qFull, h * 64, qt1 * BQ, 0);
      } else {
        auto ldQ = [&](int tq, int qt) __attribute__((always_inline)) {
          const uint32_t dst = qg + (uint32_t)tq * L::K_SLOT;
          tma3(dst + 0 * L::QCHUNK, &p.mq, qFull, h * D + 0,  qt * BQ, 0);
          tma3(dst + 1 * L::QCHUNK, &p.mq, qFull, h * D + 16, qt * BQ, 0);
          tma3(dst + 2 * L::QCHUNK, &p.mq, qFull, h * D + 32, qt * BQ, 0);
        };
        ldQ(0, qt0); ldQ(1, qt1);
      }
      int ks = 0, vs = 0; uint32_t kph = 0, vph = 0;
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (t >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(kFull + ks, L::KV_TX);
        const uint32_t kdst = su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT;
        if constexpr (QK8) {
          tma3(kdst, &p.mqk8, kFull + ks, 1024 + h * 64, t * BK, 0);
        } else {
          tma3(kdst + 0 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 0,  t * BK, 0);
          tma3(kdst + 1 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 16, t * BK, 0);
          tma3(kdst + 2 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 32, t * BK, 0);
        }
        if (++ks == NK) { ks = 0; kph ^= 1u; }
        const int bBase = (t & 1) * 2;
        const uint32_t bWaitPh = ((uint32_t)(t - 2) >> 1) & 1u;
        if (t > 0 || !p.biasPre) {
          if (t >= 2) barWait(bEmpty + bBase + 0, bWaitPh);
          barExpect(bFull + bBase + 0, BIAS_TX);
          tma3(su(smem) + (uint32_t)(bBase + 0) * BIAS_B, &p.mb, bFull + bBase + 0, t * BK, qt0 * BQ, h);
        }
        if (t >= 2) barWait(bEmpty + bBase + 1, bWaitPh);
        barExpect(bFull + bBase + 1, BIAS_TX);
        tma3(su(smem) + (uint32_t)(bBase + 1) * BIAS_B, &p.mb, bFull + bBase + 1, t * BK, qt1 * BQ, h);
        if (t >= NV) barWait(vEmpty + vs, vph ^ 1u);
        barExpect(vFull + vs, 5 * VT_RAW);
        const uint32_t vtBase = su(smem) + L::V_OFF + (uint32_t)vs * L::V_SLOT;
#pragma unroll
        for (int s = 0; s < 5; ++s)
          tma3(vtBase + (uint32_t)(s * VT_SLAB + 512), &p.mvt, vFull + vs, 0, t * 24, s * p.heads + h);
        if (++vs == NV) { vs = 0; vph ^= 1u; }
      }
      if constexpr (QK8) {
#pragma unroll
        for (int s = 0; s < NK; ++s) { if (tiles > s) barWait(kEmpty + s, ((tiles - 1 - s) / NK) & 1u); }
        barExpect(g0Full, L::G_TX);
        tma3(su(smem) + L::K_OFF, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, 0);
        if (hasQ1) {
          barExpect(g1Full, L::G_TX);
          tma3(su(smem) + L::K_OFF + L::G_TX, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, 0);
        }
      } else {
        if (tiles >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(g0Full, L::G_TX);
        tma3(su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, 0);
        if (++ks == NK) { ks = 0; kph ^= 1u; }
        if (hasQ1) {
          if (tiles + 1 >= NK) barWait(kEmpty + ks, kph ^ 1u);
          barExpect(g1Full, L::G_TX);
          tma3(su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, 0);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI  = ((uint64_t)(512 >> 4) << 32)  | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI  = ((uint64_t)(256 >> 4) << 32)  | ((uint64_t)3 << 62);
  constexpr uint64_t D_HI    = QK8 ? D64_HI : D32_HI;
  constexpr uint64_t DVT_HI  = (8ull << 16) | (32ull << 32);
  constexpr uint32_t K_D = (uint32_t)L::K_SLOT >> 4, V_D = (uint32_t)L::V_SLOT >> 4;
  constexpr uint32_t QC_D = (uint32_t)L::QCHUNK >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
#if LF_TOK_BIAS_HOIST
  uint32_t bA0 = 0u, bA1 = 0u, bF0 = 0u;
  if constexpr (BIAS_E8) {
    bA0 = smBase + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    bA1 = smBase + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0), "+r"(bA1));
  } else {
    bF0 = (uint32_t)(brow * 128 + ((bkb ^ (brow & 7)) << 4));
    asm volatile("" : "+r"(bF0));
  }
#endif
  const int tqA = (wg == 2 || wg == 3) ? 1 : 0;
  const int tqB = (wg >= 2) ? 1 : 0;
  const int sA  = (wg == 4) ? 4 : ((wg & 1) ? 2 : 0);
  const int sB  = (wg == 4) ? 4 : (sA + 1);
  const bool sameQ = (wg < 4);
  const uint32_t kdA_0 = (uint32_t)(((smBase + (uint32_t)(L::K_OFF + sA * L::PLANE)) >> 4) & 0x3fffu);
  const uint32_t kdB_0 = (uint32_t)(((smBase + (uint32_t)(L::K_OFF + sB * L::PLANE)) >> 4) & 0x3fffu);
  const uint32_t vdA_0 = (uint32_t)(((smBase + (uint32_t)(L::V_OFF + sA * VT_SLAB)) >> 4) & 0x3fffu);
  const uint32_t vdB_0 = (uint32_t)(((smBase + (uint32_t)(L::V_OFF + sB * VT_SLAB)) >> 4) & 0x3fffu);
  const uint32_t qABaseU = smBase + (uint32_t)(L::Q_OFF + tqA * L::K_SLOT + sA * L::PLANE);
  const uint32_t qBBaseU = smBase + (uint32_t)(L::Q_OFF + tqB * L::K_SLOT + sB * L::PLANE);
  const uint64_t dqA_0 = D_HI | (uint64_t)((qABaseU >> 4) & 0x3fffu);
  const uint64_t dqB_0 = D_HI | (uint64_t)((qBBaseU >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  half* Ys = QK8 ? reinterpret_cast<half*>(smem + L::Q_OFF + wg * QK8_B + warp * 768)
                 : reinterpret_cast<half*>(smem + L::Q_OFF + warp * L::QCHUNK + wg * 2048);

  barWait(qFull, 0);
  if constexpr (!QK8) {
    auto scaleQ32 = [&](int tq) __attribute__((always_inline)) {
      const int ltid = tid & 127;
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        uint8_t* qp = smem + L::Q_OFF + tq * L::K_SLOT + ch * L::QCHUNK + wg * 2048;
        const int r = ltid >> 1, c = ltid & 1;
        const int col = ch * 16 + (c ^ ((r >> 2) & 1)) * 8;
        uint4* ptr = reinterpret_cast<uint4*>(qp + r * 32 + c * 16);
        uint4 v = *ptr;
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = __half22float2(asH2(u4[k]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
          u4[k] = pack2(f.x * qs, f.y * qs);
        }
        *ptr = v;
      }
    };
    scaleQ32(0); scaleQ32(1);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
  }

  uint32_t acc0[14] = {0}, acc1[14] = {0};
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u;
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
  int cks = 0, cvs = 0; uint32_t ckph = 0u, cvph = 0u;

  auto loadBiasSlot = [&](int bs, uint32_t bph, int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    barWait(bFull + bs, bph);
#if LF_TOK_BIAS_HOIST
    const uint32_t bSlotOff = (uint32_t)bs * BIAS_B;
    if constexpr (BIAS_E8) loadBiasKeysB8T<keys>(bA0 + bSlotOff, bA1 + bSlotOff, S);
    else loadBiasKeysF16T<keys>(smBase + bSlotOff, bF0, S);
#else
    const uint32_t bS = smBase + (uint32_t)bs * BIAS_B;
    loadBiasKeys<keys, BIAS_E8>(bS, brow, bkb, S);
#endif
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(bEmpty + bs);
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = TOK_MASK0<keys>; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQKSlot = [&](uint64_t qa0, uint32_t kdBase, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    const uint64_t dk0 = D_HI | (uint64_t)(kdBase + kSD);
    if constexpr (QK8) {
      if constexpr (keys == 16)      { mmaS8Tail_SS(S, qa0, dk0); mmaS8Tail_SS(S, qa0 + 2ull, dk0 + 2ull); }
      else if constexpr (keys == 32) { mmaS8Half_SS(S, qa0, dk0); mmaS8Half_SS(S, qa0 + 2ull, dk0 + 2ull); }
      else if constexpr (keys == 48) { mmaS8_48_SS(S, qa0, dk0);  mmaS8_48_SS(S, qa0 + 2ull, dk0 + 2ull); }
      else                           { mmaS8_SS(S, qa0, dk0);     mmaS8_SS(S, qa0 + 2ull, dk0 + 2ull); }
    } else {
      if constexpr (keys == 16)      { mmaSTail_SS(S, qa0, dk0); mmaSTail_SS(S, qa0 + QC_D, dk0 + QC_D); mmaSTail_SS(S, qa0 + 2u * QC_D, dk0 + 2u * QC_D); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, qa0, dk0); mmaSHalf_SS(S, qa0 + QC_D, dk0 + QC_D); mmaSHalf_SS(S, qa0 + 2u * QC_D, dk0 + 2u * QC_D); }
      else if constexpr (keys == 48) { mmaS48_SS(S, qa0, dk0);   mmaS48_SS(S, qa0 + QC_D, dk0 + QC_D);   mmaS48_SS(S, qa0 + 2u * QC_D, dk0 + 2u * QC_D); }
      else                           { mmaS_SS(S, qa0, dk0);     mmaS_SS(S, qa0 + QC_D, dk0 + QC_D);     mmaS_SS(S, qa0 + 2u * QC_D, dk0 + 2u * QC_D); }
    }
    wgCommit();
  };
  auto doSoftPV8 = [&](uint32_t vLo, auto& S, uint32_t (&acc)[14], __half2& peaks, __half2& threshold, uint32_t& bFold,
                       auto keysTag, auto firstTag, auto waitVTag, int vSlotW, uint32_t vPhW) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    constexpr bool WAIT_V = decltype(waitVTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, true>(S, x0, x1);
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    uint32_t p8[8];
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    if constexpr (WAIT_V) barWait(vFull + vSlotW, vPhW);
    fenceR14(acc); fenceR(p8); wgFence();
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit();
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int kSlot = cks; const uint32_t kPh = ckph; if (++cks == NK) { cks = 0; ckph ^= 1u; }
    const int vSlot = cvs; const uint32_t vPh = cvph; if (++cvs == NV) { cvs = 0; cvph ^= 1u; }
    const uint32_t kSD = (uint32_t)kSlot * K_D, vSD = (uint32_t)vSlot * V_D;
    const int bBase = (t & 1) * 2;
    const uint32_t bph = (uint32_t)((t >> 1) & 1);
    uint32_t S0[keys / 4], S1[keys / 4];
    if (sameQ) {
      loadBiasSlot(bBase + tqA, bph, t, S0, keysTag, lastTag);
#pragma unroll
      for (int i = 0; i < keys / 4; ++i) asm volatile("mov.b32 %0, %1;" : "=r"(S1[i]) : "r"(S0[i]));
      barWait(kFull + kSlot, kPh);
      runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
      runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
    } else {
      loadBiasSlot(bBase + 0, bph, t, S0, keysTag, lastTag);
      barWait(kFull + kSlot, kPh);
      runQKSlot(dqA_0, kdA_0, kSD, S0, keysTag);
      loadBiasSlot(bBase + 1, bph, t, S1, keysTag, lastTag);
      runQKSlot(dqB_0, kdB_0, kSD, S1, keysTag);
    }
    wgWait1(); fenceR(S0);
    doSoftPV8(vdA_0 + vSD, S0, acc0, peaks0, thresh0, bFold0, keysTag, firstTag, std::true_type{}, vSlot, vPh);
    wgWait1(); fenceR(S1);
    if (lane == 0) barArrive(kEmpty + kSlot);
    doSoftPV8(vdB_0 + vSD, S1, acc1, peaks1, thresh1, bFold1, keysTag, firstTag, std::false_type{}, 0, 0u);
    wgWait0(); fenceR(S0); fenceR(S1); fenceR14(acc0); fenceR14(acc1);
    if (lane == 0) barArrive(vEmpty + vSlot);
  };

  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync 1, 640;\n" ::: "memory");
  auto writeOut = [&](int outRow, int qOff, const half* Gs, uint32_t (&acc)[14], __half2 peaks) __attribute__((always_inline)) {
    const int i0 = qOff + ql, i1 = i0 + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if ((((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
         ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) && p.pvOvf) {
      atomicExch(p.pvOvf, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)outRow * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
  };
  const int gs0 = cks, gs1 = (cks + 1) % NK;
  const uint32_t g0Off = QK8 ? (uint32_t)L::K_OFF : (uint32_t)(L::K_OFF + gs0 * L::K_SLOT);
  const uint32_t g1Off = QK8 ? (uint32_t)(L::K_OFF + L::G_TX) : (uint32_t)(L::K_OFF + gs1 * L::K_SLOT);
  if (tqA == 0) {
    barWait(g0Full, 0);
    writeOut(sA, qt0 * BQ, reinterpret_cast<const half*>(smem + g0Off + sA * KV_B), acc0, peaks0);
  } else if (hasQ1) {
    barWait(g1Full, 0);
    writeOut(sA, qt1 * BQ, reinterpret_cast<const half*>(smem + g1Off + sA * KV_B), acc0, peaks0);
  }
  if (tqB == 0) {
    writeOut(sB, qt0 * BQ, reinterpret_cast<const half*>(smem + g0Off + sB * KV_B), acc1, peaks1);
  } else if (hasQ1) {
    if (tqA == 0) barWait(g1Full, 0);
    writeOut(sB, qt1 * BQ, reinterpret_cast<const half*>(smem + g1Off + sB * KV_B), acc1, peaks1);
  }
#endif
}
#else
;
#endif

template <bool QK8 = false>
struct Lay5s3qVT_T {
  static constexpr int NB = 4;
  static constexpr int NK = QK8 ? 3 : 2;
  static constexpr int NV = QK8 ? 3 : 2;
  static constexpr int PLANE = QK8 ? QK8_B : 2048;
  static constexpr int QCHUNK = 5 * 64 * 16 * 2;                         // 10,240 B (FP16 only)
  static constexpr int BIAS_RING = NB * BIAS_B;                          // 32,768 B
  static constexpr int K_SLOT = QK8 ? (5 * QK8_B) : (3 * QCHUNK);        // 20,480 B (QK8) or 30,720 B (FP16)
  static constexpr int KV_TX = QK8 ? (5 * QK8_B) : (5 * KV_B);           // 20,480 B (QK8) or 30,720 B (FP16)
  static constexpr int G_TX = 5 * KV_B;                                  // 30,720 B
  static constexpr int V_SLOT = 5 * VT_SLAB + 512;                       // 18,432 B (1024-aligned)
  static_assert((V_SLOT & 1023) == 0, "Lay5s3qVT V_SLOT aligned");
  static constexpr int K_OFF = BIAS_RING;                                // 32,768 B
  static constexpr int V_OFF = K_OFF + NK * K_SLOT;
  static constexpr int Q_OFF = V_OFF + NV * V_SLOT;
  static constexpr int QONLY = 3 * K_SLOT;
  static constexpr int BARS = Q_OFF + QONLY;
  static constexpr int BYTES = BARS + (2 * NB + 2 * NK + 2 * NV + 4) * 8 + 1024;
  static constexpr int THREADS = 6 * 128;
};
using Lay5s3qVT = Lay5s3qVT_T<false>;
static_assert(Lay5s3qVT_T<false>::BYTES <= 232448 && Lay5s3qVT_T<true>::BYTES <= 232448, "Lay5s3qVT smem");

template <bool E8, int LAST_W, bool QK8 = false, bool BIAS_E8 = false, bool SHORT_LAST = false>
__global__ void __launch_bounds__(Lay5s3qVT_T<QK8>::THREADS, 1) tok90_5s3q_pv8tK(const __grid_constant__ VtParams p)
#if LF_OWN(1)
{
#if LF_FL90
  using L = Lay5s3qVT_T<QK8>;
  constexpr int NB = L::NB, NK = L::NK, NV = L::NV;
  constexpr uint32_t BIAS_TX = BIAS_E8 ? 4096u : (uint32_t)BIAS_B;
  static_assert(LAST_W == 16 || LAST_W == 32 || LAST_W == 48 || LAST_W == 64, "tok90_5s3q_pv8tK LAST_W");
  static_assert(!QK8 || E8, "QK8 requires E8");
  extern __shared__ __align__(128) uint8_t smem_raw_5s3vt[];
  uint8_t* smem = smem_raw_5s3vt + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw_5s3vt) & 1023u)) & 1023u);
  uint64_t* bFull  = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* bEmpty = bFull + NB;
  uint64_t* kFull  = bEmpty + NB;
  uint64_t* kEmpty = kFull + NK;
  uint64_t* vFull  = kEmpty + NK;
  uint64_t* vEmpty = vFull + NV;
  uint64_t* qFull  = vEmpty + NV;
  uint64_t* g0Full = qFull + 1;
  uint64_t* g1Full = g0Full + 1;
  uint64_t* g2Full = g1Full + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), lane = tid & 31, n = p.n;
  const int QT = (n + BQ - 1) / BQ, tiles = (n + BK - 1) / BK, Wd = p.heads * D;
  const int nPair = (3 - (QT % 3)) % 3, nTri = (QT - 2 * nPair) / 3, perH = nTri + nPair;

  for (int s = 0; s < NV; ++s)
    for (int smp = 0; smp < 5; ++smp)
      if (tid < 128) reinterpret_cast<uint32_t*>(smem + L::V_OFF + s * L::V_SLOT + smp * VT_SLAB)[tid] = 0x20202020u;
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) {
    for (int s = 0; s < NB; ++s) { barInit(bFull + s, 1); barInit(bEmpty + s, 20); }
    for (int s = 0; s < NK; ++s) { barInit(kFull + s, 1); barInit(kEmpty + s, 20); }
    for (int s = 0; s < NV; ++s) { barInit(vFull + s, 1); barInit(vEmpty + s, 20); }
    barInit(qFull, 1); barInit(g0Full, 1); barInit(g1Full, 1); barInit(g2Full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int item = (int)blockIdx.x;
  if (item >= p.items) return;
  const int h = item / perH, loc = item - h * perH;
  const bool isPair = (loc >= nTri);
  const int qt0 = isPair ? (nTri * 3 + (loc - nTri) * 2) : (loc * 3);
  const int qt1 = qt0 + 1, qt2 = qt0 + 2;
  const bool hasQ2 = !isPair;
  const int nq = hasQ2 ? 3 : 2;
  if (p.biasPre && tid == 640) {
    barExpect(bFull + 0, BIAS_TX);
    tma3(su(smem) + 0u, &p.mb, bFull + 0, 0, qt0 * BQ, h);
  }
  PDL_WAIT(); PDL_TRIGGER();

  if (wg == 5) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if ((tid & 127) == 0) {
      const uint32_t qg = su(smem) + L::Q_OFF;
      barExpect(qFull, (uint32_t)(nq * L::KV_TX));
      auto ldQ = [&](int tq, int qt) __attribute__((always_inline)) {
        if constexpr (QK8) {
          tma3(qg + (uint32_t)tq * L::K_SLOT, &p.mqk8, qFull, h * 64, qt * BQ, 0);
        } else {
          const uint32_t dst = qg + (uint32_t)(3 * tq) * L::QCHUNK;
          tma3(dst + 0 * L::QCHUNK, &p.mq, qFull, h * D + 0,  qt * BQ, 0);
          tma3(dst + 1 * L::QCHUNK, &p.mq, qFull, h * D + 16, qt * BQ, 0);
          tma3(dst + 2 * L::QCHUNK, &p.mq, qFull, h * D + 32, qt * BQ, 0);
        }
      };
      ldQ(0, qt0); ldQ(1, qt1); if (hasQ2) ldQ(2, qt2);
      uint32_t bu = 0; int ks = 0, vs = 0; uint32_t kph = 0, vph = 0;
#pragma unroll 1
      for (int t = 0; t < tiles; ++t) {
        if (t >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(kFull + ks, L::KV_TX);
        const uint32_t kdst = su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT;
        if constexpr (QK8) {
          tma3(kdst, &p.mqk8, kFull + ks, 1024 + h * 64, t * BK, 0);
        } else {
          tma3(kdst + 0 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 0,  t * BK, 0);
          tma3(kdst + 1 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 16, t * BK, 0);
          tma3(kdst + 2 * L::QCHUNK, &p.mq, kFull + ks, Wd + h * D + 32, t * BK, 0);
        }
        if (++ks == NK) { ks = 0; kph ^= 1u; }
        {
          if (t > 0 || !p.biasPre) {
            const int bs = (int)(bu & 3u); const uint32_t bph = (bu >> 2) & 1u;
            if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
            barExpect(bFull + bs, BIAS_TX);
            tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt0 * BQ, h);
          }
          ++bu;
        }
        {
          const int bs = (int)(bu & 3u); const uint32_t bph = (bu >> 2) & 1u;
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_TX);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt1 * BQ, h);
          ++bu;
        }
        if (t >= NV) barWait(vEmpty + vs, vph ^ 1u);
        barExpect(vFull + vs, 5 * VT_RAW);
        const uint32_t vtBase = su(smem) + L::V_OFF + (uint32_t)vs * L::V_SLOT;
#pragma unroll
        for (int s = 0; s < 5; ++s)
          tma3(vtBase + (uint32_t)(s * VT_SLAB + 512), &p.mvt, vFull + vs, 0, t * 24, s * p.heads + h);
        if (++vs == NV) { vs = 0; vph ^= 1u; }
        if (hasQ2) {
          const int bs = (int)(bu & 3u); const uint32_t bph = (bu >> 2) & 1u;
          if (bu >= (uint32_t)NB) barWait(bEmpty + bs, bph ^ 1u);
          barExpect(bFull + bs, BIAS_TX);
          tma3(su(smem) + (uint32_t)bs * BIAS_B, &p.mb, bFull + bs, t * BK, qt2 * BQ, h);
          ++bu;
        }
      }
      if constexpr (QK8) {
#pragma unroll
        for (int s = 0; s < NK; ++s) { if (tiles > s) barWait(kEmpty + s, ((tiles - 1 - s) / NK) & 1u); }
        barExpect(g0Full, L::G_TX);
        tma3(su(smem) + L::K_OFF, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, 0);
        barExpect(g1Full, L::G_TX);
        tma3(su(smem) + L::K_OFF + L::G_TX, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, 0);
        if (hasQ2) {
#pragma unroll
          for (int s = 0; s < NV; ++s) { if (tiles > s) barWait(vEmpty + s, ((tiles - 1 - s) / NV) & 1u); }
          barExpect(g2Full, L::G_TX);
          tma3(su(smem) + L::V_OFF, &p.mg, g2Full, 3 * Wd + h * D, qt2 * BQ, 0);
        }
      } else {
        if (tiles >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(g0Full, L::G_TX);
        tma3(su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT, &p.mg, g0Full, 3 * Wd + h * D, qt0 * BQ, 0);
        if (++ks == NK) { ks = 0; kph ^= 1u; }
        if (tiles + 1 >= NK) barWait(kEmpty + ks, kph ^ 1u);
        barExpect(g1Full, L::G_TX);
        tma3(su(smem) + L::K_OFF + (uint32_t)ks * L::K_SLOT, &p.mg, g1Full, 3 * Wd + h * D, qt1 * BQ, 0);
        if (hasQ2) {
          if (tiles >= NV) barWait(vEmpty + vs, vph ^ 1u);
          if (tiles + 1 >= NV) barWait(vEmpty + (vs ^ 1), (vs == 1 ? (vph ^ 1u) : vph) ^ 1u);
          barExpect(g2Full, L::G_TX);
          tma3(su(smem) + L::V_OFF, &p.mg, g2Full, 3 * Wd + h * D, qt2 * BQ, 0);
        }
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 88;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const float qs = p.scale * LOG2E;
  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  constexpr uint64_t D64_HI  = ((uint64_t)(512 >> 4) << 32)  | ((uint64_t)2 << 62);
  constexpr uint64_t D32_HI  = ((uint64_t)(256 >> 4) << 32)  | ((uint64_t)3 << 62);
  constexpr uint64_t DVT_HI  = (8ull << 16) | (32ull << 32);
  constexpr uint32_t K_D = (uint32_t)L::K_SLOT >> 4, V_D = (uint32_t)L::V_SLOT >> 4;
  constexpr uint32_t QC_D = (uint32_t)L::QCHUNK >> 4;
  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
#if LF_TOK_BIAS_HOIST
  uint32_t bA0 = 0u, bA1 = 0u, bF0 = 0u;
  if constexpr (BIAS_E8) {
    bA0 = smBase + (uint32_t)(brow * 64 + ((bkb ^ ((brow >> 1) & 3)) << 4));
    bA1 = smBase + (uint32_t)(brow * 64 + (((2 + bkb) ^ ((brow >> 1) & 3)) << 4));
    asm volatile("" : "+r"(bA0), "+r"(bA1));
  } else {
    bF0 = (uint32_t)(brow * 128 + ((bkb ^ (brow & 7)) << 4));
    asm volatile("" : "+r"(bF0));
  }
#endif
  const uint32_t kd0 = (uint32_t)(((smBase + (uint32_t)(L::K_OFF + wg * L::PLANE)) >> 4) & 0x3fffu);
  const uint32_t vd0 = (uint32_t)(((smBase + (uint32_t)(L::V_OFF + wg * VT_SLAB)) >> 4) & 0x3fffu);
  const uint32_t q0BaseD = (uint32_t)(((smBase + (uint32_t)(L::Q_OFF + wg * L::PLANE)) >> 4) & 0x3fffu);
  const int ql = warp * 16 + g;
  const float* qb = p.qBias ? (p.qBias + h * D) : nullptr;
  half* Ys = QK8 ? reinterpret_cast<half*>(smem + L::Q_OFF + wg * QK8_B + warp * 768)
                 : reinterpret_cast<half*>(smem + L::Q_OFF + warp * L::QCHUNK + wg * 2048);

  barWait(qFull, 0);
  if constexpr (!QK8) {
    auto scaleQ32 = [&](int tq) __attribute__((always_inline)) {
      const int ltid = tid & 127;
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        uint8_t* qp = smem + L::Q_OFF + (3 * tq + ch) * L::QCHUNK + wg * 2048;
        const int r = ltid >> 1, c = ltid & 1;
        const int col = ch * 16 + (c ^ ((r >> 2) & 1)) * 8;
        uint4* ptr = reinterpret_cast<uint4*>(qp + r * 32 + c * 16);
        uint4 v = *ptr;
        uint32_t* u4 = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = __half22float2(asH2(u4[k]));
          if (qb) { float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + col + 2 * k)); f.x += qbv.x; f.y += qbv.y; }
          u4[k] = pack2(f.x * qs, f.y * qs);
        }
        *ptr = v;
      }
    };
    scaleQ32(0); scaleQ32(1); if (hasQ2) scaleQ32(2);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }

  uint32_t acc0[14] = {0}, acc1[14] = {0}, acc2[14] = {0};
  __half2 peaks0 = __float2half2_rn(-INFINITY), thresh0{}; uint32_t bFold0 = 0u;
  __half2 peaks1 = __float2half2_rn(-INFINITY), thresh1{}; uint32_t bFold1 = 0u;
  __half2 peaks2 = __float2half2_rn(-INFINITY), thresh2{}; uint32_t bFold2 = 0u;
  uint32_t cbu = 0u; int cks = 0, cvs = 0; uint32_t ckph = 0u, cvph = 0u;

  auto loadNextBias = [&](int t, auto& S, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    const int bs = (int)(cbu & 3u); const uint32_t bph = (cbu >> 2) & 1u; ++cbu;
    barWait(bFull + bs, bph);
#if LF_TOK_BIAS_HOIST
    const uint32_t bSlotOff = (uint32_t)bs * BIAS_B;
    if constexpr (BIAS_E8) loadBiasKeysB8T<keys>(bA0 + bSlotOff, bA1 + bSlotOff, S);
    else loadBiasKeysF16T<keys>(smBase + bSlotOff, bF0, S);
#else
    const uint32_t bS = smBase + (uint32_t)bs * BIAS_B;
    loadBiasKeys<keys, BIAS_E8>(bS, brow, bkb, S);
#endif
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(bEmpty + bs);
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = (SHORT_LAST ? 2 : keys / 8 - 2); nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
  };
  auto runQK32 = [&](int tq, uint32_t kSD, auto& S, auto keysTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    fenceR(S); wgFence();
    if constexpr (QK8) {
      const uint64_t dq0 = D64_HI | (uint64_t)(q0BaseD + (uint32_t)tq * K_D);
      const uint64_t dk0 = D64_HI | (uint64_t)(kd0 + kSD);
      if constexpr (keys == 16)      { mmaS8Tail_SS(S, dq0, dk0); mmaS8Tail_SS(S, dq0 + 2ull, dk0 + 2ull); }
      else if constexpr (keys == 32) { mmaS8Half_SS(S, dq0, dk0); mmaS8Half_SS(S, dq0 + 2ull, dk0 + 2ull); }
      else if constexpr (keys == 48) { mmaS8_48_SS(S, dq0, dk0);  mmaS8_48_SS(S, dq0 + 2ull, dk0 + 2ull); }
      else                           { mmaS8_SS(S, dq0, dk0);     mmaS8_SS(S, dq0 + 2ull, dk0 + 2ull); }
    } else {
      const uint32_t qd = q0BaseD + (uint32_t)(3 * tq) * QC_D;
      const uint32_t kd = kd0 + kSD;
      const uint64_t dq0 = D32_HI | (uint64_t)qd;
      const uint64_t dq1 = D32_HI | (uint64_t)(qd + QC_D);
      const uint64_t dq2 = D32_HI | (uint64_t)(qd + 2u * QC_D);
      const uint64_t dk0 = D32_HI | (uint64_t)kd;
      const uint64_t dk1 = D32_HI | (uint64_t)(kd + QC_D);
      const uint64_t dk2 = D32_HI | (uint64_t)(kd + 2u * QC_D);
      if constexpr (keys == 16)      { mmaSTail_SS(S, dq0, dk0); mmaSTail_SS(S, dq1, dk1); mmaSTail_SS(S, dq2, dk2); }
      else if constexpr (keys == 32) { mmaSHalf_SS(S, dq0, dk0); mmaSHalf_SS(S, dq1, dk1); mmaSHalf_SS(S, dq2, dk2); }
      else if constexpr (keys == 48) { mmaS48_SS(S, dq0, dk0);   mmaS48_SS(S, dq1, dk1);   mmaS48_SS(S, dq2, dk2); }
      else                           { mmaS_SS(S, dq0, dk0);     mmaS_SS(S, dq1, dk1);     mmaS_SS(S, dq2, dk2); }
    }
    wgCommit();
  };
  auto doSoftPV8 = [&](uint32_t vLo, auto& S, uint32_t (&acc)[14], __half2& peaks, __half2& threshold, uint32_t& bFold,
                       auto keysTag, auto firstTag, auto waitVTag, int vSlotW, uint32_t vPhW) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    constexpr bool WAIT_V = decltype(waitVTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, true>(S, x0, x1);
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    uint32_t p8[8];
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys >= 32) { p8[2] = ex2_e4m3_pack4(S[4], S[6], b0); p8[3] = ex2_e4m3_pack4(S[5], S[7], b1); }
    else { p8[2] = 0u; p8[3] = 0u; }
    if constexpr (keys == 64) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else if constexpr (keys == 48) {
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0); p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = 0u; p8[7] = 0u;
    } else { p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u; }
    if constexpr (WAIT_V) barWait(vFull + vSlotW, vPhW);
    fenceR14(acc); fenceR(p8); wgFence();
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit();
  };
  auto doStep = [&](int t, auto keysTag, auto firstTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value;
    const int kSlot = cks; const uint32_t kPh = ckph; if (++cks == NK) { cks = 0; ckph ^= 1u; }
    const int vSlot = cvs; const uint32_t vPh = cvph; if (++cvs == NV) { cvs = 0; cvph ^= 1u; }
    const uint32_t kSD = (uint32_t)kSlot * K_D, vSD = (uint32_t)vSlot * V_D;
    uint32_t S[keys / 4];
    loadNextBias(t, S, keysTag, lastTag);
    barWait(kFull + kSlot, kPh);
    runQK32(0, kSD, S, keysTag);
    wgWait0(); fenceR(S);
    doSoftPV8(vd0 + vSD, S, acc0, peaks0, thresh0, bFold0, keysTag, firstTag, std::true_type{}, vSlot, vPh);
    wgWait0(); fenceR14(acc0);

    loadNextBias(t, S, keysTag, lastTag);
    runQK32(1, kSD, S, keysTag);
    wgWait0(); fenceR(S);
    if (!hasQ2) { if (lane == 0) barArrive(kEmpty + kSlot); }
    doSoftPV8(vd0 + vSD, S, acc1, peaks1, thresh1, bFold1, keysTag, firstTag, std::false_type{}, 0, 0u);
    wgWait0(); fenceR14(acc1);

    if (hasQ2) {
      loadNextBias(t, S, keysTag, lastTag);
      runQK32(2, kSD, S, keysTag);
      wgWait0(); fenceR(S);
      if (lane == 0) barArrive(kEmpty + kSlot);
      doSoftPV8(vd0 + vSD, S, acc2, peaks2, thresh2, bFold2, keysTag, firstTag, std::false_type{}, 0, 0u);
      wgWait0(); fenceR14(acc2);
    }
    if (lane == 0) barArrive(vEmpty + vSlot);
  };

  doStep(0, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
  for (int t = 1; t < tiles - 1; ++t)
    doStep(t, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  doStep(tiles - 1, std::integral_constant<int, LAST_W>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});

  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  auto writeOut = [&](int qOff, const half* Gs, uint32_t (&acc)[14], __half2 peaks) __attribute__((always_inline)) {
    const int i0 = qOff + ql, i1 = i0 + 8;
    uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
    for (int j = 0; j < 7; ++j) {
      ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
      ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
    }
    const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
    if ((((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
         ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) && p.pvOvf) {
      atomicExch(p.pvOvf, 1u);
    }
    tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
    const float scV = (E8 ? p.e8 : 1.f) * 0.125f * p.vtScale;
    const float inv0 = scV / l0, inv1 = scV / l1;
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
      const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
      const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      if constexpr (E8) {
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + g * D + e) = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(Ys) + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
        continue;
      }
      *reinterpret_cast<half2*>(Ys + g * D + e) = __floats2half2_rn(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
      *reinterpret_cast<half2*>(Ys + (g + 8) * D + e) = __floats2half2_rn(p1.x * inv1 * sg(b.x), p1.y * inv1 * sg(b.y));
    }
    __syncwarp();
    if constexpr (E8) {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = qOff + warp * 16 + r;
        if (uu < 48 && i < n)
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)wg * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(Ys) + r * D + c);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const int uu = kk * 32 + lane, r = uu / 6, c = (uu % 6) * 8, i = qOff + warp * 16 + r;
        if (i < n)
          *reinterpret_cast<uint4*>(p.out + (size_t)wg * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
              *reinterpret_cast<const uint4*>(Ys + r * D + c);
      }
    }
    __syncwarp();
  };
  const int gs0 = cks, gs1 = (cks + 1) % NK;
  const uint32_t g0Off = QK8 ? (uint32_t)L::K_OFF : (uint32_t)(L::K_OFF + gs0 * L::K_SLOT);
  const uint32_t g1Off = QK8 ? (uint32_t)(L::K_OFF + L::G_TX) : (uint32_t)(L::K_OFF + gs1 * L::K_SLOT);
  barWait(g0Full, 0);
  writeOut(qt0 * BQ, reinterpret_cast<const half*>(smem + g0Off + wg * KV_B), acc0, peaks0);
  barWait(g1Full, 0);
  writeOut(qt1 * BQ, reinterpret_cast<const half*>(smem + g1Off + wg * KV_B), acc1, peaks1);
  if (hasQ2) {
    barWait(g2Full, 0);
    writeOut(qt2 * BQ, reinterpret_cast<const half*>(smem + L::V_OFF + wg * KV_B), acc2, peaks2);
  }
#endif
}
#else
;
#endif

struct LayL112Vt {
  static constexpr int R = 3, THREADS = R * 128;
  static constexpr int K8_TILE = 64 * 64;                           // 4,096 B (64x64 e4m3 SWIZZLE_64B)
  static constexpr int STAGE = 2 * BIAS_B + 2 * K8_TILE + 2 * VT_SLAB; // 31,744 B (1024B aligned)
  static constexpr int STAGE_TX = 2 * BIAS_B + 2 * K8_TILE + 2 * VT_RAW;   // 30,720 B
  static constexpr int STAGE_2_TX = 2 * BIAS_B + K8_TILE + VT_RAW;         // 23,552 B
  static constexpr int QGS = 4 * STAGE;                             // 126,976 B (3 * 4,096 = 12,288 B)
  static constexpr int GGS = QGS + 3 * K8_TILE;                     // 139,264 B (3 * 6,144 = 18,432 B)
  static constexpr int BARS = GGS + 3 * KV_B;                       // 157,696 B (4 full + qFull + gFull)
  static constexpr int BYTES = BARS + 256;                          // 157,952 B <= 232,448 B
};
static_assert(LayL112Vt::BYTES <= 232448, "tok90L112Qk8VtK smem");

// 112-CTA L-shape 3-WG QK8+PV8T token attention for 4-tile lengths (193..208, e.g. L=200):
// 7 CTAs/head x 16 heads = 112 CTAs (98.2% of 114 SMs), all 4 stages resident (154 KiB SMEM),
// pre-PDL bias preload, E4M3 Q/K (mmaS8_SS) + E4M3 V^T (mmaO56_E8), full PV(t)/QK(t+1) overlap.
#if !defined(LF_TOK90_TU) || defined(LF_TOK90_SPLIT_VT8)
__global__ void __launch_bounds__(LayL112Vt::THREADS, 1) tok90L112Qk8VtK(const __grid_constant__ VtParams p)
#if LF_OWN(0)
{
#if LF_FL90
  using L = LayL112Vt;
  constexpr int Wd = 16 * D;
  constexpr uint64_t D64_HI = ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
  constexpr uint64_t DVT_HI = (8ull << 16) | (32ull << 32);
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BARS);
  uint64_t* qFull = full + 4;
  uint64_t* gFull = qFull + 1;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int n = p.n;
  const int h = (int)blockIdx.x / 7, b = (int)blockIdx.x - h * 7;
  const bool isTwo = (b == 6);
  const int sA = (int)((0x04332200u >> (4 * b)) & 7u);
  const int sB = (int)((0x04441111u >> (4 * b)) & 7u);
  const int qA = (int)((0x01303120u >> (4 * b)) & 3u);
  const int qB = (int)((0x02212031u >> (4 * b)) & 3u);
  const int bSlot = (wg == 0) ? 0 : (wg == 2 ? 1 : (isTwo ? 1 : 0));
  const int kvSlot = (wg == 1 && !isTwo) ? 1 : 0;
  const int row = kvSlot ? sB : sA;
  const int q0 = (bSlot ? qB : qA) * BQ;
  const bool bPre = p.biasPre;

  if (tid < 128) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t* v0 = reinterpret_cast<uint32_t*>(smem + t * L::STAGE + 2 * BIAS_B + 2 * L::K8_TILE);
      uint32_t* v1 = reinterpret_cast<uint32_t*>(smem + t * L::STAGE + 2 * BIAS_B + 2 * L::K8_TILE + VT_SLAB);
      v0[tid] = 0x20202020u;
      v1[tid] = 0x20202020u;
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mb), "l"(&p.mg), "l"(&p.mqk8), "l"(&p.mvt));
#pragma unroll
    for (int t = 0; t < 4; ++t) barInit(full + t, 1);
    barInit(qFull, 1); barInit(gFull, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (bPre) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t st = su(smem) + (uint32_t)(t * L::STAGE);
        barExpect(full + t, (uint32_t)(isTwo ? L::STAGE_2_TX : L::STAGE_TX));
        tma3(st,          &p.mb, full + t, t * BK, qA * BQ, h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, qB * BQ, h);
      }
    }
  }
  __syncthreads();
  if (isTwo && wg == 2) return;
  PDL_WAIT(); PDL_TRIGGER();

  const uint32_t smBase = __shfl_sync(~0u, su(smem), 0);
  if (tid == 0) {
    barExpect(qFull, (uint32_t)((isTwo ? 2 : 3) * L::K8_TILE));
    tma3(smBase + L::QGS, &p.mqk8, qFull, h * 64, qA * BQ, sA);
    if (isTwo) {
      tma3(smBase + L::QGS + L::K8_TILE, &p.mqk8, qFull, h * 64, qB * BQ, sA);
    } else {
      tma3(smBase + L::QGS + L::K8_TILE,     &p.mqk8, qFull, h * 64, qA * BQ, sB);
      tma3(smBase + L::QGS + 2 * L::K8_TILE, &p.mqk8, qFull, h * 64, qB * BQ, sA);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint32_t st = smBase + (uint32_t)(t * L::STAGE);
      if (!bPre) {
        barExpect(full + t, (uint32_t)(isTwo ? L::STAGE_2_TX : L::STAGE_TX));
        tma3(st,          &p.mb, full + t, t * BK, qA * BQ, h);
        tma3(st + BIAS_B, &p.mb, full + t, t * BK, qB * BQ, h);
      }
      const uint32_t k0 = st + 2 * BIAS_B;
      const uint32_t v0 = k0 + 2 * L::K8_TILE;
      tma3(k0,       &p.mqk8, full + t, 1024 + h * 64, t * BK, sA);
      tma3(v0 + 512, &p.mvt,  full + t, 0, t * 24, sA * p.heads + h);
      if (!isTwo) {
        tma3(k0 + L::K8_TILE,       &p.mqk8, full + t, 1024 + h * 64, t * BK, sB);
        tma3(v0 + VT_SLAB + 512,    &p.mvt,  full + t, 0, t * 24, sB * p.heads + h);
      }
    }
    barExpect(gFull, (uint32_t)((isTwo ? 2 : 3) * KV_B));
    tma3(smBase + L::GGS, &p.mg, gFull, 3 * Wd + h * D, qA * BQ, sA);
    if (isTwo) {
      tma3(smBase + L::GGS + KV_B, &p.mg, gFull, 3 * Wd + h * D, qB * BQ, sA);
    } else {
      tma3(smBase + L::GGS + KV_B,     &p.mg, gFull, 3 * Wd + h * D, qA * BQ, sB);
      tma3(smBase + L::GGS + 2 * KV_B, &p.mg, gFull, 3 * Wd + h * D, qB * BQ, sA);
    }
  }

  const int brow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, bkb = lane >> 4;
  const int ql = warp * 16 + g;
  const uint64_t dq = D64_HI | (uint64_t)(((smBase + (uint32_t)(L::QGS + wg * L::K8_TILE)) >> 4) & 0x3fffu);
  uint32_t acc[14] = {0};
  __half2 peaks = __float2half2_rn(-INFINITY), threshold{};
  uint32_t bFold = 0u;

  auto loadAndQK = [&](auto& S, uint32_t st, int t, auto keysTag, auto lastTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, LAST_M = decltype(lastTag)::value;
    const uint32_t bS = st + (uint32_t)bSlot * BIAS_B;
    const uint32_t kS = st + 2u * BIAS_B + (uint32_t)kvSlot * L::K8_TILE;
#pragma unroll
    for (int nb = 0; nb < keys / 8; nb += 2) {
      uint32_t r4[4];
      ldsm4x(r4, bS + brow * 128 + ((((nb + bkb) ^ (brow & 7))) << 4));
      S[2 * nb] = r4[0]; S[2 * nb + 1] = r4[1]; S[2 * nb + 2] = r4[2]; S[2 * nb + 3] = r4[3];
    }
    if constexpr (LAST_M == 1) {
#pragma unroll
      for (int nb = 0; nb < keys / 8; ++nb) {
        const int jg = t * BK + nb * 8 + tig * 2;
        if (jg >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFF0000u) | 0xFC00u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFF0000u) | 0xFC00u; }
        if (jg + 1 >= n) { S[2 * nb] = (S[2 * nb] & 0xFFFFu) | 0xFC000000u; S[2 * nb + 1] = (S[2 * nb + 1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    fenceR(S); wgFence();
    const uint64_t dk = D64_HI | (uint64_t)((kS >> 4) & 0x3fffu);
    if constexpr (keys == 16) { mmaS8Tail_SS(S, dq, dk); mmaS8Tail_SS(S, dq + 2ull, dk + 2ull); }
    else                      { mmaS8_SS(S, dq, dk);     mmaS8_SS(S, dq + 2ull, dk + 2ull); }
    wgCommit();
  };

  auto doSoftPV8 = [&](uint32_t st, auto& S, uint32_t (&p8)[8], auto keysTag, auto firstTag) __attribute__((always_inline)) {
    constexpr int keys = decltype(keysTag)::value, FIRST_M = decltype(firstTag)::value;
    __half2 x0, x1;
    tokRowMax<keys, true>(S, x0, x1);
    if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, __low2half2(threshold)) | __hgtu2_mask(x1, __high2half2(threshold)))) {
      __half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));
      both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1)); both = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));
      const float2 sf = __half22float2(both);
      const __half2 uTile = __halves2half2(__float2half_ru(ceilf(sf.x) - 11.f), __float2half_ru(ceilf(sf.y) - 11.f));
      const __half2 uNew = FIRST_M ? uTile : __hmax2_nan(peaks, uTile);
      const float2 uf = __half22float2(uNew); const __half2 kLow = __float2half2_rn(-2048.f);
      if constexpr (!FIRST_M) {
        uint32_t sc;
        asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(sc) : "r"(asU32(__hsub2(__hmax2(peaks, kLow), __hmax2(uNew, kLow)))), "r"(0x00400040u), "r"(0x06400640u));
        asm("shf.l.clamp.b32 %0, 0, %1, 4;" : "=r"(sc) : "r"(sc));
        const __half2 sch = __hmul2(asH2(sc), asH2(0x14001400u));
        const __half2 c0h = __low2half2(sch), c1h = __high2half2(sch);
#pragma unroll
        for (int et = 0; et < 7; ++et) { acc[2 * et] = asU32(__hmul2(asH2(acc[2 * et]), c0h)); acc[2 * et + 1] = asU32(__hmul2(asH2(acc[2 * et + 1]), c1h)); }
      }
      threshold = __halves2half2(__float2half_rd(uf.x + 14.5f), __float2half_rd(uf.y + 14.5f));
      asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(bFold) : "r"(asU32(__hmax2(uNew, kLow))), "r"(0x80088008u));
      peaks = uNew;
    }
    const uint32_t b0 = asU32(__low2half2(asH2(bFold))), b1 = asU32(__high2half2(asH2(bFold)));
    p8[0] = ex2_e4m3_pack4(S[0], S[2], b0); p8[1] = ex2_e4m3_pack4(S[1], S[3], b1);
    if constexpr (keys == 64) {
      p8[2] = ex2_e4m3_pack4(S[4], S[6], b0);   p8[3] = ex2_e4m3_pack4(S[5], S[7], b1);
      p8[4] = ex2_e4m3_pack4(S[8], S[10], b0);  p8[5] = ex2_e4m3_pack4(S[9], S[11], b1);
      p8[6] = ex2_e4m3_pack4(S[12], S[14], b0); p8[7] = ex2_e4m3_pack4(S[13], S[15], b1);
    } else {
      p8[2] = 0u; p8[3] = 0u; p8[4] = 0u; p8[5] = 0u; p8[6] = 0u; p8[7] = 0u;
    }
    const uint32_t vLo = ((st + 2u * BIAS_B + 2u * L::K8_TILE + (uint32_t)kvSlot * VT_SLAB) >> 4) & 0x3fffu;
    fenceR14(acc); fenceR(p8); wgFence();
    mmaO56_E8(acc, p8 + 0, DVT_HI | (uint64_t)vLo);
    if constexpr (keys > 32) mmaO56_E8(acc, p8 + 4, DVT_HI | (uint64_t)(vLo + 16u));
    wgCommit();
  };

  const uint32_t st0 = smBase;
  const uint32_t st1 = st0 + (uint32_t)L::STAGE;
  const uint32_t st2 = st0 + (uint32_t)(2 * L::STAGE);
  const uint32_t st3 = st0 + (uint32_t)(3 * L::STAGE);
  uint32_t S0[16], S1[16], S3[4], p8[8];

  barWait(qFull, 0);
  barWait(full + 0, 0);
  loadAndQK(S0, st0, 0, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  wgWait0(); fenceR(S0);
  doSoftPV8(st0, S0, p8, std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{});

  barWait(full + 1, 0);
  loadAndQK(S1, st1, 1, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  wgWait0(); fenceR(p8); fenceR(S1); fenceR14(acc);
  doSoftPV8(st1, S1, p8, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 2, 0);
  loadAndQK(S0, st2, 2, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
  wgWait0(); fenceR(p8); fenceR(S0); fenceR14(acc);
  doSoftPV8(st2, S0, p8, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});

  barWait(full + 3, 0);
  loadAndQK(S3, st3, 3, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
  wgWait0(); fenceR(p8); fenceR(S3); fenceR14(acc);
  doSoftPV8(st3, S3, p8, std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});

  barWait(gFull, 0);
  wgWait0(); fenceR(p8); fenceR14(acc);

  const int i0 = q0 + ql, i1 = i0 + 8;
  uint32_t ovf0 = 0u, ovf1 = 0u;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    ovf0 |= ((acc[2 * j]     & 0x7c007c00u) + 0x04000400u);
    ovf1 |= ((acc[2 * j + 1] & 0x7c007c00u) + 0x04000400u);
  }
  const float l0 = __low2float(asH2(acc[0])), l1 = __low2float(asH2(acc[1]));
  if ((((i0 < n) && ((ovf0 & 0x80008000u) || !isfinite(l0) || l0 <= 0.f)) ||
       ((i1 < n) && ((ovf1 & 0x80008000u) || !isfinite(l1) || l1 <= 0.f))) && p.pvOvf) {
    atomicExch(p.pvOvf, 1u);
  }
  tokCheckApproxOvf<true>(peaks, l0, l1, i0, i1, n, p.pvOvf);
  const float scV = p.e8 * 0.125f * p.vtScale;
  const float inv0 = scV / l0, inv1 = scV / l1;
  const half* Gs = reinterpret_cast<const half*>(smem + L::GGS + wg * KV_B);
  uint8_t* Ys = smem + L::QGS + wg * L::K8_TILE + warp * 768;
  __syncwarp();
#pragma unroll
  for (int et = 0; et < 6; ++et) {
    const int e = et * 8 + tig * 2;
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(Gs + ql * D + e));
    const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(Gs + (ql + 8) * D + e));
    const float2 p0 = __half22float2(asH2(acc[2 + 2 * et]));
    const float2 p1 = __half22float2(asH2(acc[2 + 2 * et + 1]));
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
    *reinterpret_cast<uint16_t*>(Ys + g * D + e)       = pack_e4m3x2(p0.x * inv0 * sg(a.x), p0.y * inv0 * sg(a.y));
    *reinterpret_cast<uint16_t*>(Ys + (g + 8) * D + e) = pack_e4m3x2(p1.x * inv1 * sg(b2.x), p1.y * inv1 * sg(b2.y));
  }
  __syncwarp();
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int uu = kk * 32 + lane, r = uu / 3, c = (uu % 3) * 16, i = q0 + warp * 16 + r;
    if (uu < 48 && i < n)
      *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out) + (size_t)row * p.outRowStride + (size_t)i * p.outPosStride + h * D + c) =
          *reinterpret_cast<const uint4*>(Ys + r * D + c);
  }
#endif
}
#else
;
#endif
#endif
template <bool E8, int LW, bool AP> struct KM32 { static auto k() { return tok90_m32K<E8, LW, true, AP>; } };
template <bool E8, int LW, bool AP, bool BE8> struct K5s2q { static auto k() { return tok90_5s2qK<E8, LW, true, AP, BE8>; } };
template <bool E8, bool AP, bool BE8, bool SL> struct K5s3q { static auto k() { return tok90_5s3qK<E8, 64, true, AP, BE8, SL>; } };
template <bool E8, int LW, bool QK8, bool SL> struct K5s3qVt { static auto k() { return tok90_5s3q_pv8tK<E8, LW, QK8, false, SL>; } };
template <bool E8, int LW, bool QK8> struct K6wgVt { static auto k() { return tok90_6wg_pv8tK<E8, LW, QK8, false>; } };
TOK90_HOT_DECLARE(TOK90_HOT_VT8)
#endif
template <bool E8, int LW, bool HA, bool AP, bool BE8> struct K7wg600 { static auto k() { return tok90_7wg600K<E8, LW, HA, AP, BE8>; } };
#if LF_TOK_2X2_SHARED == 2 && LF_TOK_TAIL2
template <bool ER, bool HA, bool AP, bool BE8> struct K2x2 {
  static auto k() { return tok90_2x2K<false, 0, true, true, true, ER, HA, AP, BE8>; }
};
#endif
TOK90_HOT_DECLARE(TOK90_HOT_RUN2X2)

#ifndef LF_TOK90_HOT_UNIT

#if defined(LF_TOK90_TU) && !defined(LF_TOK90_SPLIT_VT8) && !defined(LF_TOK90_SPLIT_E8)
void tu_run2x2_vt8(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows,
                   float scale, const float* qBias, cudaStream_t stream, bool usePdl);
void tu_run2x2_e8(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows,
                  float scale, const float* qBias, cudaStream_t stream, bool usePdl);
#endif
// The lengths the e4m3-value forms take: one test, asked by tok90_tu.cu before it hands a call to tok90_vt8_tu.cu and there again.
static inline bool tokVt8Takes(int QT, size_t rows, int heads, int sms, bool hacc) {
  const int r = QT % 6;
  return !TOK90_BIAS_E8 && TOK90_VT8 && hacc && rows == 5 && heads == 16 && sms >= 114 && (QT > 22 || r == 0 || r == 1 || r == 4);
}
template <class F>
static inline void tok2x2DispatchE8(float e8, F&& f) {
#if defined(LF_TOK90_SPLIT_E8)
  (void)e8; f(std::true_type{});
#elif defined(LF_TOK90_TU) && !defined(LF_TOK90_SPLIT_VT8)
  (void)e8; f(std::false_type{});
#else
  if (e8 > 0.f) f(std::true_type{});
  else          f(std::false_type{});
#endif
}

#if LF_CHAI_QKV_NOGATE
template <bool QKV = false>
#endif
#if defined(LF_TOK90_TU)
static inline void run2x2(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
#else
inline void run2x2(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
#endif
  const size_t W = (size_t)heads * D;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int QT = (n + BQ - 1) / BQ, QGN2 = (QT + 1) / 2, QGN4 = (QT + 3) / 4;
  const int origItems = heads * (2 * QGN2 + QGN4);
  const int last = (n - 1) % BK + 1;
  static const bool tokPvHaccEnv = true;
  const int rem6Vt = QT % 6;
  const bool rem6Ok = (rem6Vt == 0 || rem6Vt == 1 || rem6Vt == 4);
  const int items5s3 = heads * ((QT + 2) / 3), waves5s3 = (items5s3 + sms - 1) / sms;
  const bool eff5s3Ok = (items5s3 * 100 >= waves5s3 * sms * 88);
#ifndef LF_TOK_LONG_HACC
#define LF_TOK_LONG_HACC 1
#endif
  const bool approxOn = tokApproxOn();
  const int maxHaccN = (LF_TOK_LONG_HACC && approxOn) ? 4096 : 1400;
  // A byte bias can survive a V512 opt-out (e.g. sequence RoPE). Use the wide-sum retry path there.
  const bool shortBiasOk = !TOK90_BIAS_E8 || (approxOn && TOK90_V512);
#if defined(LF_TOK90_TU)
  const bool usePvHacc = tokPvHaccEnv && n <= maxHaccN && shortBiasOk && TOK90_ALLOW_HACC;
#elif defined(LF_EF2_BUILD)
  const bool usePvHacc = false;
#else
  const bool usePvHacc = tokPvHaccEnv && n <= maxHaccN && shortBiasOk && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
#if defined(LF_TOK90_TU) && !defined(LF_TOK90_SPLIT_VT8) && !defined(LF_TOK90_SPLIT_E8)
  if (tokVt8Takes(QT, rows, heads, sms, usePvHacc && approxOn)) {
#if LF_TOK90_PV8T
    tu_run2x2_vt8(qkvg, bias, stride, out, n, heads, rows, scale, qBias, gStream, gPdl);
#else
    fprintf(stderr, "tok90: a VT8 caller requires --define=LF_TOK90_PV8T=1\n");
    lfExit(1);
#endif
    return;
  }
  if (TOK90_E8 > 0.f) {
    tu_run2x2_e8(qkvg, bias, stride, out, n, heads, rows, scale, qBias, gStream, gPdl);
    return;
  }
#endif
  Params p{};
#if LF_CHAI_QKV_NOGATE
  const uint64_t pitch = (QKV ? 3 : 4) * W;
  p.noGate = QKV;
#else
  const uint64_t pitch = 4 * W;
#endif
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  p.mq48 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
  p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb   = TOK90_BIAS_E8
    ? tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
              { (uint64_t)stride, (uint64_t)n * stride }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n))
    : tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
              { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.approx = approxOn; TOK90_RAN = true;
#if defined(LF_TOK90_TU)
  p.pvOvf = usePvHacc ? TOK90_PVOVF : nullptr;
#elif !defined(LF_EF2_BUILD)
  if (usePvHacc) { p.pvOvf = fl90::pvOvfDev(); fl90::PV_HACC_USED = true; }
#endif
#if (!defined(LF_TOK90_TU) && !defined(LF_EF2_BUILD)) || defined(LF_TOK90_SPLIT_VT8)
  if (tokVt8Takes(QT, rows, heads, sms, usePvHacc && p.approx)) {
    const int nT64 = (n + BK - 1) / BK;
    VtParams pv{};
    static_cast<Params&>(pv) = p;
    pv.mvt = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_VT8,
                     { 128ull, (uint64_t)nT64 * 24ull, (uint64_t)(rows * (size_t)heads) },
                     { 128ull, (uint64_t)nT64 * (uint64_t)VT_RAW },
                     { 128u, 24u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
    pv.vtScale = TOK90_VT8_SCALE;
    TOK90_VT8_RAN = true;
    const bool useQk8 = (TOK90_QK8 != nullptr) && (pv.e8 > 0.f);
    const std::array<uint64_t, 3> qk8Dims = { 2048ull, (uint64_t)n, rows };
    const std::array<uint64_t, 2> qk8Strides = { 2048ull, (uint64_t)n * 2048ull };
    static const int vt5s1 = 1;
    static const int vt5s2 = 1;
    static const int vt5s3 = 1;
    static const bool biasPreVt = true;
    static const bool biasPre5s = true;
    static const bool biasPre6w = true;
    static const bool l112VtEnv = true;
    if (l112VtEnv && QT == 4 && last <= 16 && useQk8 && pv.e8 > 0.f && (heads * 7 <= sms)) {
      pv.biasPre = biasPreVt && TOK90_BIASPRE;
      pv.mqk8 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
      static LF_TLS bool readyL112Vt = false;
      if (!readyL112Vt) {
        CK(cudaFuncSetAttribute(tok90L112Qk8VtK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayL112Vt::BYTES));
        readyL112Vt = true;
      }
      pdlLaunch(tok90L112Qk8VtK, dim3((unsigned)(heads * 7), 1u, 1u), dim3(LayL112Vt::THREADS), (size_t)LayL112Vt::BYTES, pv);
      return;
    }
    static const int tokM32Env = 1;
    if (tokM32Env > 0 && QT == 7 && useQk8 && pv.e8 > 0.f) {
      M32VtParams pm{};
      static_cast<VtParams&>(pm) = pv;
      const auto kvL2 = tokKvL2p(n), bL2 = tokBL2p(n);
      pm.biasPre = biasPreVt && biasPre5s && TOK90_BIASPRE;
      pm.items = heads * 7;
      pm.mqk8  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                         { qk8Dims[0], qk8Dims[1], 2ull }, { qk8Strides[0], 4ull * qk8Strides[1] },
                         { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
      pm.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
      pm.mq    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 64, 3 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
      pm.mq48  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                         { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
      pm.mqk2q = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
      pm.mqk3q = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
      pm.mg2q  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
      pm.mg3q  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
      pm.mg    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 2 },  CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
      pm.mg3s  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 3 },  CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
      auto go = [&](auto lwTag) {
        auto kernel = tok90_m32_pv8tK<decltype(lwTag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5sM32VT::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3((unsigned)pm.items), dim3(Lay5sM32VT::THREADS), (size_t)Lay5sM32VT::BYTES, pm);
      };
      tokTail(last, go);
      return;
    }
    if (vt5s1 && QT == 7) {
      pv.biasPre = biasPreVt && biasPre5s && TOK90_BIASPRE;
      pv.items = heads * QT;
      if (useQk8) pv.mqk8 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
      else        pv.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_32B,  tokKvL2p(n));
      pv.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      auto launch = [&](auto e8Tag, auto qk8Tag) {
        constexpr bool E8 = decltype(e8Tag)::value, QK8 = decltype(qk8Tag)::value;
        auto go = [&](auto lwTag) {
          auto kernel = tok90_5s1q_pv8tK<E8, decltype(lwTag)::value, QK8>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s1qVT_T<QK8>::BYTES)); ready = true; }
          pdlLaunch(kernel, dim3((unsigned)pv.items), dim3(Lay5s1qVT_T<QK8>::THREADS), (size_t)Lay5s1qVT_T<QK8>::BYTES, pv);
        };
        tokTail(last, go);
      };
      if (useQk8)          launch(std::true_type{}, std::true_type{});
      else if (pv.e8 > 0.f) launch(std::true_type{}, std::false_type{});
      else                 launch(std::false_type{}, std::false_type{});
      return;
    }
    if ((vt5s2 >= 1 && (QT == 10 || QT == 13)) || (vt5s2 >= 2 && QT >= 7 && QT <= 14)) {
      pv.biasPre = biasPreVt && biasPre5s && TOK90_BIASPRE;
      pv.items = heads * ((QT + 1) / 2);
      if (useQk8) pv.mqk8 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
      else        pv.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_32B,  tokKvL2p(n));
      pv.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      auto launch = [&](auto e8Tag, auto qk8Tag) {
        constexpr bool E8 = decltype(e8Tag)::value, QK8 = decltype(qk8Tag)::value;
        auto go = [&](auto lwTag) {
          auto kernel = tok90_5s2q_pv8tK<E8, decltype(lwTag)::value, QK8, false>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s2qVT_T<QK8>::BYTES)); ready = true; }
          pdlLaunch(kernel, dim3((unsigned)pv.items), dim3(Lay5s2qVT_T<QK8>::THREADS), (size_t)Lay5s2qVT_T<QK8>::BYTES, pv);
        };
        tokTail(last, go);
      };
      if (useQk8)          launch(std::true_type{}, std::true_type{});
      else if (pv.e8 > 0.f) launch(std::true_type{}, std::false_type{});
      else                 launch(std::false_type{}, std::false_type{});
      return;
    }
    if ((vt5s3 >= 1 && (QT == 19 || (QT > 22 && (!rem6Ok || eff5s3Ok)))) || (vt5s3 >= 2 && (QT == 16 || QT == 22))) {
      pv.biasPre = biasPreVt && biasPre5s && TOK90_BIASPRE;
      const int nPair = (3 - (QT % 3)) % 3, perH = (QT - 2 * nPair) / 3 + nPair;
      pv.items = heads * perH;
      if (useQk8) {
        pv.mqk8 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
      } else {
        pv.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_32B,  tokKvL2p(n));
      }
      pv.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      auto launch = [&](auto e8Tag, auto qk8Tag) {
        constexpr bool E8 = decltype(e8Tag)::value, QK8 = decltype(qk8Tag)::value;
        auto go = [&](auto lwTag, auto slTag) {
          tokLaunchForm<K5s3qVt<E8, decltype(lwTag)::value, QK8, decltype(slTag)::value>>(
              dim3((unsigned)pv.items), dim3(Lay5s3qVT_T<QK8>::THREADS), (size_t)Lay5s3qVT_T<QK8>::BYTES, pv, TOK90_STREAM_PDL);
        };
        if (last <= 16)      go(std::integral_constant<int, 16>{}, std::false_type{});
        else if (last <= 32) go(std::integral_constant<int, 48>{}, std::true_type{});
        else if (last <= 48) go(std::integral_constant<int, 48>{}, std::false_type{});
        else                 go(std::integral_constant<int, 64>{}, std::false_type{});
      };
      if (useQk8)          launch(std::true_type{}, std::true_type{});
      else if (pv.e8 > 0.f) launch(std::true_type{}, std::false_type{});
      else                 launch(std::false_type{}, std::false_type{});
      return;
    }
    const int n6 = (rem6Vt == 1) ? ((QT - 7) / 6) : (QT / 6);
    const int c6 = 5 * n6;
    const int perH = c6 + (rem6Vt == 1 ? 6 : (rem6Vt == 4 ? 4 : 0));
    const int items6 = heads * perH;
    pv.biasPre = biasPreVt && biasPre6w && TOK90_BIASPRE;
    pv.items = items6; pv.qkvg = qkvg; pv.perH = perH; pv.c6 = c6; pv.rem = rem6Vt;
    if (useQk8) pv.mqk8 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8, qk8Dims, qk8Strides, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
    const unsigned gridVt = (unsigned)std::min(items6, sms);
    auto launchVt = [&](auto e8Tag, auto qk8Tag) {
      constexpr bool E8 = decltype(e8Tag)::value, QK8 = decltype(qk8Tag)::value;
      auto goVt = [&](auto lwTag) {
        tokLaunchForm<K6wgVt<E8, decltype(lwTag)::value, QK8>>(
            dim3(gridVt), dim3(Lay6WgVT_T<QK8>::THREADS), (size_t)Lay6WgVT_T<QK8>::BYTES, pv, TOK90_STREAM_PDL);
      };
      tokTail(last, goVt);
    };
    if (useQk8)          launchVt(std::true_type{}, std::true_type{});
    else if (pv.e8 > 0.f) launchVt(std::true_type{}, std::false_type{});
    else                 launchVt(std::false_type{}, std::false_type{});
    return;
  }
#endif
#if defined(LF_TOK90_SPLIT_VT8)
  return;
#else
#if defined(LF_TOK90_TU) || !defined(LF_EF2_BUILD)
  static const int tok5s2qEnv = 1;
  static const int tok5s3qEnv = 1;
  if (usePvHacc && rows == 5 && heads == 16 && sms >= 114) {
    static const bool biasPreH = true;
    static const bool biasPre5sH = true;
    const bool useAp = p.approx && TOK90_V512;
    static const int tokM32Env = 1;
    if (tokM32Env > 0 && QT == 7) {
      M32Params pm{};
      static_cast<Params&>(pm) = p;
      const auto kvL2 = tokKvL2p(n), bL2 = tokBL2p(n);
      pm.biasPre = biasPreH && biasPre5sH && TOK90_BIASPRE;
      pm.items = heads * 7;
      pm.mq48 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg,
                        { dims[0], dims[1], 2ull }, { strides[0], 4ull * strides[1] },
                        { 48, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
      pm.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
      pm.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 3 }, CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
      pm.mb3  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
      pm.mq2q = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
      pm.mq3q = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
      pm.mg2q = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
      pm.mg3q = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
      pm.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 2 },  CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
      pm.mg3s = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 3 },  CU_TENSOR_MAP_SWIZZLE_NONE, kvL2);
      auto launchM32 = [&](auto e8Tag, auto apTag) {
        constexpr bool E8 = decltype(e8Tag)::value, AP = decltype(apTag)::value;
        auto go = [&](auto lwTag) {
          tokLaunchForm<KM32<E8, decltype(lwTag)::value, AP>>(dim3((unsigned)pm.items), dim3(Lay5sM32::THREADS),
                                                              (size_t)Lay5sM32::BYTES, pm, TOK90_STREAM_PDL);
        };
        tokTail(last, go);
      };
      tok2x2DispatchE8(p.e8, [&](auto e8Tag) {
        if (useAp) launchM32(e8Tag, std::true_type{}); else launchM32(e8Tag, std::false_type{});
      });
      return;
    }
#ifndef LF_TOK_5S_OFFGRID_132
#define LF_TOK_5S_OFFGRID_132 1
#endif
    const bool want5s2q = (tok5s2qEnv >= 2 && QT >= 7) ||
                          (tok5s2qEnv == 1 && (QT == 13 || (sms >= 128 && (QT == 16 || (LF_TOK_5S_OFFGRID_132 && (QT == 14 || QT == 15))))));
    if (want5s2q) {
      p.biasPre = biasPreH && biasPre5sH && TOK90_BIASPRE;
      const int qPairs = (QT + 1) / 2;
      p.items = heads * qPairs;
      p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      auto launch5s2 = [&](auto e8Tag, auto apTag) {
        constexpr bool E8 = decltype(e8Tag)::value, AP = decltype(apTag)::value;
        auto go = [&](auto lwTag, auto be8Tag) {
          constexpr bool BE8 = decltype(be8Tag)::value;
          tokLaunchForm<K5s2q<E8, decltype(lwTag)::value, AP, BE8>>(dim3((unsigned)p.items), dim3(Lay5s2q::THREADS),
                                                                    (size_t)Lay5s2q::BYTES, p, TOK90_STREAM_PDL);
        };
        auto goLw = [&](auto be8Tag) {
          if constexpr (AP) {
            go(std::integral_constant<int, 64>{}, be8Tag);
          } else {
            if (last <= 32)      go(std::integral_constant<int, 32>{}, be8Tag);
#if !LF_TOK_TAIL2
            else if (last <= 48) go(std::integral_constant<int, 48>{}, be8Tag);
#endif
            else                 go(std::integral_constant<int, 64>{}, be8Tag);
          }
        };
        if (TOK90_BIAS_E8) {
          if constexpr (AP) goLw(std::true_type{});
          else tokBiasE8Exact(n);
        } else goLw(std::false_type{});
      };
      tok2x2DispatchE8(p.e8, [&](auto e8Tag) {
        if (useAp) launch5s2(e8Tag, std::true_type{}); else launch5s2(e8Tag, std::false_type{});
      });
      return;
    }
#ifndef LF_TOK_5S3Q_EXACT
#define LF_TOK_5S3Q_EXACT 1
#endif
    const bool qt5s3qLong = (QT > 22 && QT <= 64) && eff5s3Ok;
    const bool qt5s3q = (QT == 19) || (LF_TOK_5S3Q_EXACT && sms >= 128 && QT >= 20 && QT <= 22) || qt5s3qLong;
    // On 132 SMs, allow last < 48 in tok90_5s3qK for QT=20,21 (all modes: -81ms/-31ms 6/6) and QT=22 (non---approx:
    // -13.6ms 6/6; keeping QT=22 --approx on 7wgCoverK preserves 100% SHA-256 bit-exactness). SHORT_LAST=false keeps
    // existing last >= 48 kernels (1200, 1400) completely untouched with 0 spills.
    // For QT in 23..64 (n in 1409..4096), dispatch 5s3qK only when its non-persistent wave efficiency is >= 88%
    // (avoiding wave-tail regressions vs persistent tok90_2x2K) and keep !useAp exact mode gated to sms >= 128.
    const bool shortLast5s3q = (last < 48);
    const bool lastOk5s3q = !shortLast5s3q || qt5s3qLong ||
                            (LF_TOK_5S_OFFGRID_132 && sms >= 128 && (QT == 20 || QT == 21 || (QT == 22 && !useAp)));
    const bool want5s3q = (useAp || (LF_TOK_5S3Q_EXACT && (QT <= 22 || sms >= 128))) && lastOk5s3q &&
                          ((tok5s3qEnv >= 2 && QT >= 10) || (tok5s3qEnv == 1 && qt5s3q));
    if (want5s3q) {
      p.biasPre = biasPreH && biasPre5sH && TOK90_BIASPRE;
      const int nPair = (3 - (QT % 3)) % 3, perH = (QT - 2 * nPair) / 3 + nPair;
      p.items = heads * perH;
      p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_32B,  tokKvL2p(n));
      p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      auto launch5s3 = [&](auto e8Tag, auto apTag) {
        constexpr bool E8 = decltype(e8Tag)::value, AP = decltype(apTag)::value;
        auto go = [&](auto be8Tag, auto slTag) {
          constexpr bool BE8 = decltype(be8Tag)::value, SL = decltype(slTag)::value;
          tokLaunchForm<K5s3q<E8, AP, BE8, SL>>(dim3((unsigned)p.items), dim3(Lay5s3q_T<BE8>::THREADS),
                                                (size_t)Lay5s3q_T<BE8>::BYTES, p, TOK90_STREAM_PDL);
        };
        if (TOK90_BIAS_E8) {
          if constexpr (!AP) tokBiasE8Exact(n);
          else if (shortLast5s3q) go(std::true_type{}, std::true_type{});
          else                    go(std::true_type{}, std::false_type{});
        } else {
          if (shortLast5s3q) go(std::false_type{}, std::true_type{});
          else               go(std::false_type{}, std::false_type{});
        }
      };
      tok2x2DispatchE8(p.e8, [&](auto e8Tag) {
        if (useAp) launch5s3(e8Tag, std::true_type{}); else launch5s3(e8Tag, std::false_type{});
      });
      return;
    }
  }
#endif
  static const int tok7wg600 = 1;
  if (!(TOK90_BIAS_E8 && !usePvHacc) && (tok7wg600 >= 2 || (tok7wg600 == 1 && sms >= 128)) && rows == 5 && heads == 16 && QT == 10) {
    SixWgParams p7{};
    static_cast<Params&>(p7) = p;
    p7.biasPre = (LF_TOK_7WG_PRE != 0) && TOK90_BIASPRE;
    p7.items = 128; p7.qkvg = qkvg;
    auto launch7 = [&](auto e8Tag, auto haccTag, auto apTag) {
      constexpr bool HA = decltype(haccTag)::value, AP = decltype(apTag)::value;
#if LF_TOK_7WG_SHARED && LF_TOK_TAIL2 && defined(LF_TOK90_TU)
      p7.outByte = decltype(e8Tag)::value;
      constexpr bool E8 = false;  // both callers use K7wg600<false, 0, ...>
#else
      constexpr bool E8 = decltype(e8Tag)::value;
#endif
      auto go7 = [&](auto lwTag, auto be8Tag) {
        constexpr int LW = decltype(lwTag)::value;
        constexpr bool BE8 = decltype(be8Tag)::value;
        tokLaunchForm<K7wg600<E8, LW, HA, AP, BE8>>(dim3(128u), dim3(Lay7Wg::THREADS), (size_t)Lay7Wg::BYTES, p7, TOK90_STREAM_PDL);
      };
      auto goLw = [&](auto be8Tag) {
#if LF_TOK_7WG_SHARED && LF_TOK_TAIL2 && defined(LF_TOK90_TU)
        go7(std::integral_constant<int, 0>{}, be8Tag);
#else
        tokTail(last, [&](auto lwTag) { go7(lwTag, be8Tag); });
#endif
      };
      if constexpr (HA) {
        if (TOK90_BIAS_E8) {
          if constexpr (AP) goLw(std::true_type{});
          else tokBiasE8Exact(n);
          return;
        }
      }
      goLw(std::false_type{});
    };
    const bool useAp = usePvHacc && p7.approx && TOK90_V512;
    tok2x2DispatchE8(p7.e8, [&](auto e8Tag) {
      if (useAp) launch7(e8Tag, std::true_type{}, std::true_type{});
      else if (usePvHacc) launch7(e8Tag, std::true_type{}, std::false_type{});
      else launch7(e8Tag, std::false_type{}, std::false_type{});
    });
    return;
  }
  // 7-WG producerless contiguous covers (QT=19 M7+M7+M5 -> 224 CTAs = 2 waves on 114 SMs; QT=22 M7+M7+M8 -> 256 CTAs).
  static const int tok7wgCov = 1;
  if (!TOK90_BIAS_E8 && tok7wgCov > 0 && rows == 5 && heads == 16 && (QT == 19 || QT == 22 || QT == 16 || QT == 13)) {
    const bool wantCov = (tok7wgCov >= 2) || (QT == 19 && sms >= 114) || (QT == 22 && sms >= 128);
    if (wantCov) {
      const int perH7 = (QT == 19) ? 14 : (QT == 22) ? 16 : (QT == 16) ? 12 : 10;
      SixWgParams p7{};
      static_cast<Params&>(p7) = p;
      p7.items = heads * perH7; p7.perH = perH7; p7.qkvg = qkvg;
      auto launch7c = [&](auto e8Tag, auto haccTag, auto apTag) {
        constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value, AP = decltype(apTag)::value;
        auto go7c = [&](auto lwTag) {
          constexpr int LW = decltype(lwTag)::value;
          auto kernel = tok90_7wgCoverK<E8, LW, HA, HA, AP>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay7Wg60::BYTES)); ready = true; }
          pdlLaunch(kernel, dim3((unsigned)p7.items), dim3(Lay7Wg60::THREADS), (size_t)Lay7Wg60::BYTES, p7);
        };
#if LF_TOK_TAIL2
        if (last <= 32)      go7c(std::integral_constant<int, 32>{});
        else if (last <= 48) go7c(std::integral_constant<int, 64>{});
#else
        if (last <= 16)      go7c(std::integral_constant<int, 16>{});
        else if (last <= 32) go7c(std::integral_constant<int, 32>{});
        else if (last <= 48) go7c(std::integral_constant<int, 48>{});
#endif
#if (defined(LF_TOK90_TU) || !defined(LF_EF2_BUILD)) && LF_TOK_5S3Q_EXACT
        // The earlier 5s3q arm takes every HA tail >= 48 at QT=19 (114+ SMs) and QT=22 (128+ SMs).
        else if constexpr (HA) {
          static_assert(tok7wgCov == 1 && tok5s3qEnv == 1, "recheck 7wgCover tails");
          fprintf(stderr, "tok90: unexpected 7wgCover half tail at n=%d\n", n);
          lfExit(1);
        }
#endif
        else                 go7c(std::integral_constant<int, 64>{});
      };
      const bool useAp = usePvHacc && p7.approx && TOK90_V512;
      tok2x2DispatchE8(p7.e8, [&](auto e8Tag) {
        if (useAp) launch7c(e8Tag, std::true_type{}, std::true_type{});
        else if (usePvHacc) launch7c(e8Tag, std::true_type{}, std::false_type{});
        else launch7c(e8Tag, std::false_type{}, std::false_type{});
      });
      return;
    }
  }
  static const bool tok5wg = true; // 0=off; auto-fires when 5-WG drops a wave (1000: 3->2, 1400: 4->3 on 132 SMs)
  // (LF_TOK_5WG_ODD) An odd count of query tiles where no 6-WG form applies (QT % 6 of 3 or 5: 897-960, 1,281-1,344 and 1,409-1,472
  // tokens) pads each head to an even count. The last pair's second tile lies past n: its Q, gate and bias rows load as zeros (TMA)
  // and every store is masked (i < n). 900 tokens x 5 on 132 SMs: 320 items of the 2 x 2 form (3 rounds) -> 256 (2)
  const int QT5 = QT + ((LF_TOK_5WG_ODD && (QT % 6 == 3 || QT % 6 == 5)) ? 1 : 0);
  const int items5 = heads * QT5;
  const bool use5wg = tok5wg && rows == 5 && (QT5 & 1) == 0 && QT >= 10 && ((items5 + sms - 1) / sms < (origItems + sms - 1) / sms);
  static const bool tokPack = true;
  const int QGP = QT / 2;
  const bool has2H = (QT & 3) == 1;
  const int QGQ = has2H ? (QT / 4) : QGN4;
  const int nReg = heads * (2 * QGP + QGQ);
  const int packedItems = nReg + heads + (has2H ? (heads / 2) : 0);
  const bool usePack = tokPack && rows == 5 && (QT & 1) == 1 && (heads & 1) == 0 && QT >= 5 &&
                       ((packedItems + sms - 1) / sms < (origItems + sms - 1) / sms);
  static const int tok6wg = (sms >= 132 ? 2 : (sms >= 114 ? 3 : 0)); // 0=off, 1=all, 2=any wave-drop, 3=wave-drop to <=2 waves (114-SM L=400/800/1000)
  static const bool tok6wg400 = true;
  const int rem6 = QT % 6;
  if (!TOK90_BIAS_E8 && tok6wg > 0 && rows == 5 && (QT >= 10 || (QT == 7 && tok6wg400)) && (rem6 == 0 || rem6 == 1 || rem6 == 4)) {
    const int n6 = (rem6 == 1) ? ((QT - 7) / 6) : (QT / 6);
    const int c6 = 5 * n6;
    const int perH = c6 + (rem6 == 1 ? 6 : (rem6 == 4 ? 4 : 0));
    const int items6 = heads * perH;
    int oldRounds = (origItems + sms - 1) / sms;
    if (use5wg)  oldRounds = std::min(oldRounds, (items5 + sms - 1) / sms);
    if (usePack) oldRounds = std::min(oldRounds, (packedItems + sms - 1) / sms);
    const int rounds6 = (items6 + sms - 1) / sms;
    const bool dropWave = rounds6 < oldRounds;
    if (tok6wg == 1 || (tok6wg == 2 && dropWave) || (tok6wg >= 3 && dropWave && rounds6 <= 2)) {
      static const int rect3Env = 1;
      const bool rect3On = (rect3Env >= 2) || (rect3Env == 1 && QT >= 10);
      SixWgRectP p6{};
      static_cast<Params&>(p6) = p;
      static const bool biasPre6H = true;
      static const bool biasPre6wH = true;
      p6.biasPre = biasPre6H && biasPre6wH && TOK90_BIASPRE;
      p6.items = items6; p6.qkvg = qkvg; p6.perH = perH; p6.c6 = c6; p6.rem = rem6;
      p6.rect3 = rect3On;
      if (rect3On) {
        const auto kvL2 = tokKvL2p(n), bL2 = tokBL2p(n);
        p6.mb2 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                         { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
        p6.mb3 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                         { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 192, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, bL2);
        p6.mk3_32_2 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
        p6.mk3_16_2 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_32B, kvL2);
        p6.mv3_48_2 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 2 }, CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
        p6.mk3_32_3 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 3 }, CU_TENSOR_MAP_SWIZZLE_64B, kvL2);
        p6.mk3_16_3 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 3 }, CU_TENSOR_MAP_SWIZZLE_32B, kvL2);
        p6.mv3_48_3 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 3 }, CU_TENSOR_MAP_SWIZZLE_128B, kvL2);
      }
      const unsigned grid6 = (unsigned)std::min(p6.items, sms);
      auto launch6 = [&](auto e8Tag, auto haccTag, auto apTag) {
        constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value, AP = decltype(apTag)::value;
        auto go6 = [&](auto lwTag) {
          constexpr int LW = decltype(lwTag)::value;
          auto kernel = tok90_6wgK<E8, LW, HA, HA, AP>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6Wg::BYTES)); ready = true; }
          pdlLaunch(kernel, dim3(grid6), dim3(Lay6Wg::THREADS), (size_t)Lay6Wg::BYTES, p6);
        };
        tokTail(last, go6);
      };
      const bool useAp = usePvHacc && p6.approx && TOK90_V512;
      tok2x2DispatchE8(p6.e8, [&](auto e8Tag) {
        if (useAp) launch6(e8Tag, std::true_type{}, std::true_type{});
        else if (usePvHacc) launch6(e8Tag, std::true_type{}, std::false_type{});
        else launch6(e8Tag, std::false_type{}, std::false_type{});
      });
      return;
    }
  }
  if (use5wg) {
    p.items = items5;
    const unsigned grid5 = (unsigned)std::min(p.items, sms);
    auto launch5 = [&](auto e8Tag, auto haccTag, auto apTag) {
      constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value, AP = decltype(apTag)::value;
      auto go5 = [&](auto lwTag, auto be8Tag) {
        constexpr int LW = decltype(lwTag)::value;
        constexpr bool BE8 = decltype(be8Tag)::value;
        auto kernel = tok90_5wgK<E8, LW, HA, AP, BE8>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5Wg::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(grid5), dim3(Lay5Wg::THREADS), (size_t)Lay5Wg::BYTES, p);
      };
      auto goLw = [&](auto be8Tag) {
        tokTail(last, [&](auto lwTag) { go5(lwTag, be8Tag); });
      };
      if (TOK90_BIAS_E8) {
        if constexpr (HA && !AP) tokBiasE8Exact(n);
        else goLw(std::true_type{});
      } else goLw(std::false_type{});
    };
    const bool useAp = usePvHacc && p.approx && TOK90_V512;
    tok2x2DispatchE8(p.e8, [&](auto e8Tag) {
      if (useAp) launch5(e8Tag, std::true_type{}, std::true_type{});
      else if (usePvHacc) launch5(e8Tag, std::true_type{}, std::false_type{});
      else launch5(e8Tag, std::false_type{}, std::false_type{});
    });
    return;
  }
  p.pack = usePack;
  p.items = p.pack ? packedItems : origItems;
  const unsigned grid = (unsigned)std::min(p.items, sms);
  p.packFirst = p.pack ? (nReg % (int)grid) : 0;
  static const bool tok2x2_3w = true;
  static const bool tok2x2_bpre = true;
  p.splitRel = tok2x2_3w;
  p.biasPre = tok2x2_bpre && TOK90_BIASPRE;
  static constexpr int tok2x2Pipe = 1; // 0=off, 1=pipe, 2=pipe+erel
  auto launch = [&](auto e8Tag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    auto go = [&](auto lwTag, auto pipeTag, auto erelTag, auto haccTag, auto apTag) {
      constexpr int LW = decltype(lwTag)::value;
      constexpr bool PP = decltype(pipeTag)::value, ER = decltype(erelTag)::value, HA = decltype(haccTag)::value, AP = decltype(apTag)::value;
      using L = Lay2x2<PP>;
      auto goBe8 = [&](auto be8Tag) {
        constexpr bool BE8 = decltype(be8Tag)::value;
#if LF_TOK_2X2_SHARED == 2 && LF_TOK_TAIL2 && defined(LF_TOK90_TU)
        if constexpr (LW == 0) {
          // Use the actual dispatch tag. Do not re-evaluate the scale under device FTZ.
          p.outByte = E8;
          tokLaunchForm<K2x2<ER, HA, AP, BE8>>(dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p, TOK90_STREAM_PDL);
        } else
#endif
        {
          auto kernel = tok90_2x2K<E8, LW, true, true, PP, ER, HA, AP, BE8>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
          pdlLaunch(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p);
        }
      };
      if constexpr (PP) {
        if (TOK90_BIAS_E8) {
          if constexpr (HA && !AP) tokBiasE8Exact(n);
          else goBe8(std::true_type{});
          return;
        }
      }
      goBe8(std::false_type{});
    };
    auto goPipe = [&](auto lwTag) {
      if constexpr (tok2x2Pipe >= 1) {
        if (usePvHacc && p.approx && TOK90_V512) { go(lwTag, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}); return; }
        if (usePvHacc) { go(lwTag, std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}); return; }
      }
      if constexpr (tok2x2Pipe >= 2) { go(lwTag, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{}); }
      else if constexpr (tok2x2Pipe == 1) { go(lwTag, std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}); }
      else { go(lwTag, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}); }
    };
#if LF_TOK_2X2_SHARED && LF_TOK_TAIL2 && defined(LF_TOK90_TU)
    if constexpr (tok2x2Pipe) goPipe(std::integral_constant<int, 0>{});
    else
#endif
    tokTail(last, goPipe);
  };
  tok2x2DispatchE8(p.e8, [&](auto e8Tag) { launch(e8Tag); });
#endif
}

#if !defined(LF_TOK90_SPLIT_VT8) && !defined(LF_TOK90_SPLIT_E8)
#if defined(LF_TOK90_TU)
template <bool QKV = false>
static inline void run(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
#else
template <bool QKV = false>
inline void run(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
#endif
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool tokR2 = true;
  static const bool tokR3 = true;
  static const bool tok2x2 = true;
  if constexpr (!QKV) {
    const int maxVtN = (LF_TOK_LONG_HACC && tokApproxOn()) ? 4096 : 1400;
    if (TOK90_VT8 && sms >= 114 && rows == 5 && heads == 16 && n >= 193 && n <= maxVtN)
      return run2x2(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    static const bool tok6wg400 = true;
    static const int tok6wg = (sms >= 132 ? 2 : (sms >= 114 ? 3 : 0));
    if (tok2x2 && sms >= 114 && rows == 5 && heads == 16 && (n >= 577 || (n >= ((LF_TOK_R400 && TOK90_V512 && sms >= 132) ? 401 : 385) && n <= 448 && tok6wg > 0 && tok6wg400)))
      return run2x2(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
#if LF_CHAI_QKV_NOGATE
  if constexpr (QKV) {
#if defined(LF_TOK90_TU)
    const bool allowH = TOK90_ALLOW_HACC;
#elif defined(LF_EF2_BUILD)
    const bool allowH = false;
#else
    const bool allowH = !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
    if (!TOK90_VT8 && TOK90_E8 == 0.f &&
        qkvNoGateTakes(n, heads, rows, sms, tokApproxOn(), allowH)) {
      return run2x2<true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    }
  }
#endif
  if (TOK90_BIAS_E8) {
    fprintf(stderr, "tok90: E4M3 bias reached FP16-only fallback (rows=%zu n=%d heads=%d qkv=%d)\n", rows, n, heads, (int)QKV);
    lfExit(1);
  }
  // Five samples at 16 heads give 80 items per query tile. With R=2, MB=2,
  // two query warpgroups share K+V TMA tiles (halving K/V L2 traffic), and
  // OOB tail warpgroups skip all TMAs and exit early.
  if (sms >= 114 && rows == 5 && heads == 16) {
    if constexpr (!QKV) {
      if (tokR3 && sms >= 132 && n >= 513 && n <= 528) {
#if LF_TOK_R3_FULL9
        // Diagnose the short ninth tile with the same masked 64-key path as 529-576.
        return runR3Full(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
#else
        return runR3OneWave<9>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
#endif
      }
      static const int tokR3_400 = 1;
      if (tokR3 && (tokR3_400 >= 2 || (tokR3_400 == 1 && sms >= 132)) && n >= 385 && n <= 400)
        return runR3OneWave<7>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      const int qt = (n + BQ - 1) / BQ;
      // (449-512 and 529-576. 513-528 is above; at 401-448 this form measured 2-4% slower in 16-bit than run2x2's, above)
      if (LF_TOK_R3_FULL && (qt == 8 || (qt == 9 && n > 528)) && 3 * heads * (int)rows <= sms * 2)
        return runR3Full(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      static const bool tokR4_200 = true;
      if (tokR4_200 && sms >= 114 && n >= 193 && n <= (LF_TOK_L112_FULL ? 256 : 208))
        return runR4OneWave(qkvg, bias, stride, out, n, heads, rows, scale, qBias, sms);
      if (tokR2 && n >= 193 && n <= 576) {
        const int items = ((n + BQ - 1) / BQ + 1) / 2 * heads * (int)rows;
        if (sms >= 132 || TOK90_E8 > 0.f || n > 384 || items <= sms * 2) {
          if (items <= sms * 2) return runR2Single<2, false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
          if (TOK90_E8 > 0.f)   return runR2Single<2, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
          return runR2Single<3, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
        }
      }
    }
    if (n >= 193 && n <= 384) return runR<1, 2, 4, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    if (n >= 513 && n <= 576) {
      if constexpr (QKV) return runR<1, 3, 3, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      // With tokR2 on, n > 384 alone suffices for runR2Single above.
      fprintf(stderr, "tok90: unexpected non-QKV R1 fallback at n=%d\n", n);
      lfExit(1);
    }
  }
#if LF_TOK90_SINGLE_SW128
  if constexpr (!QKV) {
    const int qt = (n + BQ - 1) / BQ;
    const size_t items = rows * (size_t)heads * (size_t)qt;
    if (sms >= 114 && !TOK90_BIAS_E8 && n <= 1024 && items <= (size_t)2 * sms) {
      return runSingle1<4, 2>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    }
  }
#endif
  if (n <= 1024 && rows * heads * ((n + BQ - 1) / BQ) <= (size_t)4 * sms) runR<1, 4, 2, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  else runR<2, 4, 1, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
}
#endif
#endif  // !LF_TOK90_HOT_UNIT
#undef TOK90_HOT_DECLARE
#undef TOK90_STREAM_PDL
// tok90 beats flashGridHalf at every tested shape on both GH200 and H100 PCIe (test_tok90 with run's <2,3,1>:
// on H100 PCIe 1,024x5 122.7 vs 164.6 us, 1,024x8 180.7 vs 260.6, 1,664x5 329.9 vs 414.0, 2,048x5 470.7 vs 605.5;
// hopper-sync's slower H100 numbers matched test_tok90's <1,3,1> default, which run() never dispatches)
inline bool use(int n, size_t rows) {
  static const bool on = hopperKernels();
  return on && n >= 64 && rows * n < ((size_t)1 << 24);
}
#endif
}  // namespace tk90
