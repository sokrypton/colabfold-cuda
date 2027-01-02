// tok90.cuh - tok90's launchers and host state (the driver's side)
#pragma once
#include "flash90.cuh"
#include "tok90_decl.cuh"
#ifndef LF_TOK90_TU_SPLIT          // a port without units of its own for these kernels compiles them here
namespace tk90 {
__device__ unsigned TOK_S192_OVF_MASK = 0u;
__device__ int TOK_S192_OVF_MAX = 0;
inline TokWords tokWordsHere() {
  void *a = nullptr, *b = nullptr; cudaError_t e = cudaGetSymbolAddress(&a, TOK_S192_OVF_MASK); if (!e) e = cudaGetSymbolAddress(&b, TOK_S192_OVF_MAX);
  return { nullptr, (unsigned*)a, (int*)b, e };
}
inline TokWords (*const TOK_UNITS[])() = { tokWordsHere };
}
#include "tok90_kernels.cuh"
#else
namespace tk90 {
inline TokWords (*const TOK_UNITS[])() = { tokWords0, tokWords1, tokWords2, tokWords3 };
}
#endif
namespace tk90 {
// the units' overflow words, for the driver's read at a seed group's end (fl90::pvOverflowed) and its resets
inline int tokOvfWords(unsigned** w, int cap) {
  int n = 0;
  for (auto f : TOK_UNITS) { const TokWords t = f(); CK(t.err); if (t.ovf) { if (n >= cap) { fprintf(stderr, "tokOvfWords: raise PV_MORE_MAX\n"); lfExit(1); } w[n++] = t.ovf; } }
  return n;
}
inline const bool TOK_WORDS_REG = (fl90::PV_MORE_WORDS = tokOvfWords, true);
// the diagnosis of a hit: every unit's mask (or) and largest score (max), then cleared
inline void tokOvfDiag(unsigned& mask, int& mx) {
  mask = 0u; mx = 0;
  for (auto f : TOK_UNITS) {
    const TokWords w = f(); CK(w.err); unsigned m = 0u; int x = 0; const unsigned z = 0u;
    CK(cudaMemcpy(&m, w.mask, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&x, w.mx, 4, cudaMemcpyDeviceToHost));
    mask |= m; mx = std::max(mx, x);
    if (m) { CK(cudaMemcpy(w.mask, &z, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w.mx, &z, 4, cudaMemcpyHostToDevice)); }
  }
}
}
// tok90.cuh - the diffusion transformer's token attention (48-wide heads, a sample a batch row) on Hopper (sm_90a): flash90.cuh's
// arithmetic - f16 scores seeded from the pair bias, the speculative softmax in f16 pairs, P's row sums by the tensor cores, O in
// f32 under the gate - for a grid whose rows are few (the samples) where flash90's are many.
//
// A block: one sample, one head, R query tiles of 64 SHARING the K and V tiles (flash90's rows share the bias tile; here every
// warpgroup has a bias tile of its own). A 48-wide head splits as 32 + 16 channels (64B + 32B swizzles): 4 TMA loads per key tile
// instead of 6, Q K^T in three k-steps (two on desc64, one on desc32), P V in four m64n32k16 + four m64n16k16 (half the wgmmas),
// and the row sum l in f32 ALU registers overlapped with P V (no mmaL or ONES buffer), freeing SMEM for NST = 4 stages.

namespace tk90 {
int tok5s3qW4Default();   // af3/src/tok90_defaults.cu (host-only, see there)
inline int tok5s3qEnv()    { static const int v = getenv("AF3_TOK_5S3Q") ? atoi(getenv("AF3_TOK_5S3Q")) : 1; return v; }
inline int tok5s3q800Env() { static const int v = getenv("AF3_TOK_5S3Q_800") ? atoi(getenv("AF3_TOK_5S3Q_800")) : 1; return v; }
inline int tok5s3qW4Env()  { static const int v = getenv("AF3_TOK_5S3Q_W4") ? atoi(getenv("AF3_TOK_5S3Q_W4")) : tok5s3qW4Default(); return v; }
inline int tok469Env()     { static const int v = getenv("AF3_TOK_469") ? atoi(getenv("AF3_TOK_469")) : 1; return v; }
inline bool tokG8Env()     { static const bool on = !(getenv("AF3_TOK_G8") && !atoi(getenv("AF3_TOK_G8"))); return on; }
inline LF_TLS bool TOK90_BIASPRE = false;   // (set around a call by a caller whose bias is not rewritten in the step)
// (set around a call by the caller that wants e4m3 out; RAN says the kernel took it)
inline LF_TLS float TOK90_E8 = 0.f;
inline LF_TLS bool TOK90_RAN = false;
// (fable + gemini, AF3_QKVG8=3: TOK90_VT8 holds e4m3 V^T tiles; TOK90_VT8_SCALE maps stored e4m3 -> true V incl. tokV256;
//  TOK90_VT8_RAN is set ONLY by the tok90_*_pv8tK launch that reads TOK90_VT8.)
inline LF_TLS const uint8_t* TOK90_VT8 = nullptr;
// (fable, AF3_QKVG8=6, for Gemini's e4m3 Q K^T consumer: this block's [row][2048] e4m3 Q / K - layout at dgemm90::MixP::qk8 -
//  with qBias and the logit scale already in. A launch that reads it sets TOK90_QK8_RAN; qkvg's f16 q / k columns are then
//  NOT written. Null: f16 q / k as before)
inline LF_TLS const uint8_t* TOK90_QK8 = nullptr;
inline LF_TLS bool TOK90_QK8_RAN = false;
inline LF_TLS float TOK90_VT8_SCALE = 0.f;
inline LF_TLS bool TOK90_VT8_RAN = false;
// (#790: level-2 8-bit code-1 row-max-relative pair bias [heads][n][stride8], 16-byte interleaved for SW64 ldsm4x)
inline LF_TLS const uint8_t* TOK90_BIAS8 = nullptr;
inline LF_TLS int TOK90_BIAS8_STRIDE = 0;
// (#815: level-2 1-byte u8 round_even(255 * sigmoid(gate)) [samples][n][768], read by tok90_{7wg600,6wg2q,5s3q}_pv8tK)
inline LF_TLS const uint8_t* TOK90_G8 = nullptr;
inline LF_TLS bool TOK90_G8_RAN = false;
// (#1129, credit @bio-rat: 16a2 diffusion read-once E4M3 Q at x4 [samples][n][768], paired with TOK90_G8)
inline LF_TLS const uint8_t* TOK90_Q8 = nullptr;
inline LF_TLS bool TOK90_Q8_RAN = false;
inline int tokDeviceSms();
// (fable: the five-sample one-wave token-attention forms extend from 1,408 (22 tiles) to 1,536 (24 tiles) via the general
//  three-query-tile form; 16-bit packed Q/gate stays <= 22 tiles (diffusion.cuh). Under --approx=2 only: plain modes and
//  --approx=1 keep 1,408 and their bytes (the level is asked on every call, never cached). AF3_TOK_MAXN=1408 restores the old
//  cap; 25 tiles and more need a second wave and are not measured, so the dial stops at 1,536.)
inline int tokMaxN() {
  static const int v = getenv("AF3_TOK_MAXN") ? std::min(2560, std::max(1408, atoi(getenv("AF3_TOK_MAXN")))) : 2560;
  return lfmath::allowApprox2() ? v : 1408;
}
inline int tok5s3qGenEnv() { static const int v = getenv("AF3_TOK_5S3Q_GEN") ? atoi(getenv("AF3_TOK_5S3Q_GEN")) : 1; return v; }
inline bool tok5s3qB8G8Env() { static const bool v = !(getenv("AF3_TOK_5S3Q_B8G8") && !atoi(getenv("AF3_TOK_5S3Q_B8G8"))); return v; }
inline bool tok5s3qLw32Env() { static const bool v = !(getenv("AF3_TOK_5S3Q_LW32") && !atoi(getenv("AF3_TOK_5S3Q_LW32"))); return v; }
inline bool tokG8ShortOn() { static const bool v = !(getenv("AF3_TOK_G8_SHORT") && !atoi(getenv("AF3_TOK_G8_SHORT"))); return tokG8Env() && v; }
inline bool tokR4E8On() {
  static const bool v = getenv("AF3_TOK_R4_E8") && atoi(getenv("AF3_TOK_R4_E8")) != 0 && !getenv("AF3_QKVG8_TILE");
  return v;
}
// (#1608: 193..256-token one-wave kernel with 8-bit bias plane, bitmask: 1=193..208, 2=209..256, 3=both (default ON), 0=off)
inline int tokR4B8Bits() { static const int v = getenv("AF3_TOK_R4_B8") ? atoi(getenv("AF3_TOK_R4_B8")) : 3; return v > 0 ? v : 0; }
inline bool tokR4B8On() { return (tokR4B8Bits() & 1) != 0; }
inline bool tokR4B8LongOn() { return (tokR4B8Bits() & 2) != 0; }
// Unified 1-wave 128-CTA tok90_7wg600[_pv8t]K extension for QT=5..9 (257..576, excl. 385..400).
// AF3_TOK_7WG_EXT: 0=off, 1=401..576 (QT 7..9), 2=257..384 + 401..576 (QT 5..9). Level-2 only.
inline int tok7wgExtEnv() { static const int v = getenv("AF3_TOK_7WG_EXT") ? atoi(getenv("AF3_TOK_7WG_EXT")) : 2; return v; }
// 16a2 128-CTA tok90_6wg2qK extension to QT=17,18 (1025..1152): 0=off, 1=QT17+18 B8+QG8, 2=QT17+18 plain, 3=QT18 B8+QG8, 4=QT18 plain
inline int tok6wg2q16ExtEnv() { static const int v = getenv("AF3_TOK_6WG2Q16_1718") ? atoi(getenv("AF3_TOK_6WG2Q16_1718")) : 1; return v; }
inline bool tok6wg2q16ExtTakes(int qt) {
  const int e = tok6wg2q16ExtEnv();
  if (e <= 0 || !lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (qt == 18) return true;
  if (qt == 17) return (e == 1 || e == 2);
  return false;
}
inline bool tok6wg2q16ExtUseB8(int qt) {
  const int e = tok6wg2q16ExtEnv();
  return tok6wg2q16ExtTakes(qt) && (e == 1 || e == 3);
}
inline bool tok2x2Env();
inline bool tok7wg600Env();
inline bool vt8_7wgOn();
inline bool tok7wgExtTakes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  const int ext = tok7wgExtEnv();
  if (ext <= 0 || !lfmath::allowApprox2() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (samples != 5 || heads != 16 || tokDeviceSms() < 128 || !tok7wg600Env() || !tok2x2Env()) return false;
  return (n >= 401 && n <= 576) || (ext >= 2 && n >= 257 && n <= 384);
#endif
}
inline bool tokB8Takes(int n, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)heads;
  return false;
#else
  if (heads == 16 && n >= 193 && n <= 208 && (tokR4E8On() || tokR4B8On()) && tokDeviceSms() >= 128) return true;
  if (heads == 16 && n >= 209 && n <= 256 && tokR4B8LongOn() && tokDeviceSms() >= 128) return true;
  if (tok7wgExtTakes(n, 5, heads) && vt8_7wgOn()) return true;
  if (heads != 16 || n < 385 || n > tokMaxN()) return false;
  const int qt = (n + BQ - 1) / BQ, last = n - (qt - 1) * BQ;
  if ((n <= 400) || qt == 10 || qt == 13 || qt == 16 || qt == 19 || qt == 22) return true;
  if (tok5s3qGenEnv() > 0 && tok5s3qB8G8Env() && tok5s3qEnv() > 0 && tokDeviceSms() >= 128 &&
      (qt == 11 || qt == 12 || qt == 14 || qt == 15 || qt == 17 || qt == 18 || qt == 20 || qt == 21 || qt >= 23)) {
    if (qt <= 15) return tok5s3qW4Env() > 0;
    return tok5s3qLw32Env() || !(last > 16 && last <= 32);
  }
  return false;
#endif
}
inline bool tok16B8Env() { static const bool v = !(getenv("AF3_TOK16_B8") && !atoi(getenv("AF3_TOK16_B8"))); return v; }
// (#1291: 16-bit level-2 twin of AF3_TOK_R4_B8, bitmask: 1=193..208, 2=209..256, 3=both (default ON), 0=off)
inline int tok16R4B8Bits() { static const int v = getenv("AF3_TOK16_B8_200") ? atoi(getenv("AF3_TOK16_B8_200")) : 3; return v > 0 ? v : 0; }
inline bool tok16R4B8On() { return (tok16R4B8Bits() & 1) != 0; }
inline bool tok16R4B8LongOn() { return (tok16R4B8Bits() & 2) != 0; }
inline bool tok16B8Takes(int n, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)heads;
  return false;
#else
  if (heads == 16 && n >= 193 && n <= 208 && tok16B8Env() && tok16R4B8On() && tokDeviceSms() >= 128) return true;
  if (heads == 16 && n >= 209 && n <= 256 && tok16B8Env() && tok16R4B8LongOn() && tokDeviceSms() >= 128) return true;
  if (tok16B8Env() && tok7wgExtTakes(n, 5, heads)) return true;
  if (!tok16B8Env() || heads != 16 || n < 385 || n > tokMaxN() || tokDeviceSms() < 128) return false;
  if (n <= 400) return true;
  const int qt = (n + BQ - 1) / BQ;
  if (qt == 10) return !(getenv("AF3_TOK_7WG_600") && !atoi(getenv("AF3_TOK_7WG_600")));
  if (qt >= 11 && qt <= 16) return true;
  if ((qt == 17 || qt == 18) && tok6wg2q16ExtUseB8(qt)) return true;
  if (qt == 19) return tokDeviceSms() >= 132;
  if (qt >= 20) return true;   // (to tokMaxN() above: 22 tiles, 24 under --approx=2)
  return false;
#endif
}
inline float tokPv8Shift() {
  static const bool on = !(getenv("AF3_TOK_PV8_9") && !atoi(getenv("AF3_TOK_PV8_9")));
  return (lfmath::allowApprox2() && on) ? 9.f : 11.f;
}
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
inline bool tokMap4(CUtensorMap& m, CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 4> dims,
                    std::array<uint64_t, 3> strides, std::array<uint32_t, 4> box,
                    CUtensorMapSwizzle sw, CUtensorMapL2promotion l2p) {
  const cuuint32_t es[4] = { 1, 1, 1, 1 };
  return tc5a::encoder()(&m, t, 4, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
inline bool tokFp8KvL2On(int n) {
  return TOK90_E8 > 0.f && lfmath::allowApprox2() && TOK90_QK8 != nullptr && TOK90_VT8 != nullptr
      && n > 896 && n <= 1024 && tokDeviceSms() >= 128;
}
inline CUtensorMapL2promotion tokKvL2p(int n) {
  static const int v = getenv("AF3_TOK_KV_L2P") ? atoi(getenv("AF3_TOK_KV_L2P")) : -1; // -1=auto (128B for n<=832, or 897..1024 on FP8 K/V >=128-SM --approx=2)
  return tokL2pEnum(v >= 0 ? v : ((n <= 832 || tokFp8KvL2On(n)) ? 2 : 0));
}
inline CUtensorMapL2promotion tokBL2p(int n) {
  static const int v = getenv("AF3_TOK_B_L2P") ? atoi(getenv("AF3_TOK_B_L2P")) : -1; // -1=auto (128B for n<=832, or 897..1024 on FP8 K/V >=128-SM --approx=2)
  return tokL2pEnum(v >= 0 ? v : ((n <= 832 || tokFp8KvL2On(n)) ? 2 : 0));
}
inline bool tokH2EpiOn() {
  static const bool on = !(getenv("AF3_TOK_H2EPI") && !atoi(getenv("AF3_TOK_H2EPI")));
  return on && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline bool useTokShortApprox() {
  static const bool envOn = !(getenv("AF3_TOK_192A_SHORT") && !atoi(getenv("AF3_TOK_192A_SHORT")));
  const bool on = envOn && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  if (on) fl90::PV_HACC_USED = true;
  return on;
}
inline LF_TLS bool TOK90_V256 = false;
inline int tokDeviceSms() {
  static LF_TLS int cachedDev = -1, cachedSms = 0;
  int dev = 0;
  CK(cudaGetDevice(&dev));
  if (dev != cachedDev) {
    CK(cudaDeviceGetAttribute(&cachedSms, cudaDevAttrMultiProcessorCount, dev));
    cachedDev = dev;
  }
  return cachedSms;
}
inline bool tok2x2Env()     { static const bool v = !(getenv("AF3_TOK_2X2") && !atoi(getenv("AF3_TOK_2X2"))); return v; }
inline bool tokR3Env()      { static const bool v = !(getenv("AF3_TOK_R3") && !atoi(getenv("AF3_TOK_R3"))); return v; }
inline bool tokR3_400Env()  { static const bool v = !(getenv("AF3_TOK_R3_400") && !atoi(getenv("AF3_TOK_R3_400"))); return v; }
inline bool tokR4_200Env()  { static const bool v = !(getenv("AF3_TOK_R4_200") && !atoi(getenv("AF3_TOK_R4_200"))); return v; }
inline bool tokPvHaccEnv()  { static const bool v = !(getenv("AF3_TOK_PV_HACC") && !atoi(getenv("AF3_TOK_PV_HACC"))); return v; }
inline bool tok192aEnv()    { static const bool v = !(getenv("AF3_TOK_192A") && !atoi(getenv("AF3_TOK_192A"))); return v; }
inline int  tok2x2PipeEnv() { static const int  v = getenv("AF3_TOK_2X2_PIPE") ? atoi(getenv("AF3_TOK_2X2_PIPE")) : 1; return v; }
inline bool tokUse2x2(int n, int heads, size_t rows, int sms) {
  return tok2x2Env() && sms >= 114 && rows == 5 && heads == 16 && (n >= 577 || tok7wgExtTakes(n, (int)rows, heads));
}
inline bool tokUseR3_400(int n, int heads, size_t rows, int sms) {
  return tokR3Env() && tokR3_400Env() && sms >= 132 && rows == 5 && heads == 16 && n >= 385 && n <= 400;
}
// (fable #824: the four-query-tile one-wave kernel also with a FULL last key tile. tok90R4_128ctaK<.., FT> keeps stage 3 as a
//  fourth 64-key stage (keys >= n masked, the tensor maps clip at n) where the compact form holds a 16-key tile, so the window
//  is no longer "193..208" but "four query tiles": 193..256. Same block deal: 128 blocks, one an SM, at most three warpgroups
//  a block, where the generic two-query form has four on its busiest SMs. Bytes equal to the generic kernel in the plain
//  modes and wherever the S192 route is off. The S192 + ONES + W128 route is enabled by default at --approx=2 for 209..256
//  (AF3_TOK_R4_FULL_S192=0 disables it and restores the level-1/plain path; plain and --approx level 1 stay byte-identical).
//  AF3_TOK_R4_FULL=0: off, 193..208 as before. The full-tail form exists only in the 128-block kernel, so the extension
//  requires AF3_TOK_R4_128 on (ChatGPT's review: the legacy 80-block body cannot cover a long tail).)
inline bool tokR4FullEnv()     { static const bool v = !(getenv("AF3_TOK_R4_FULL") && !atoi(getenv("AF3_TOK_R4_FULL"))); return v; }
inline bool tokR4FullS192Env() { static const bool v = !getenv("AF3_TOK_R4_FULL_S192") || atoi(getenv("AF3_TOK_R4_FULL_S192")) > 0; return v; }
inline bool tokR4_128Env()     { static const bool v = !(getenv("AF3_TOK_R4_128") && atoi(getenv("AF3_TOK_R4_128")) <= 0); return v; }
// (#1095 / #1119a: S192 anchor in 16a2, default ON in 8a2 R3 385..400 (AF3_TOK_S192_8A2=0 off), opt-in at L=200 R4)
inline float tokS192DVal(float e8, bool defaultOn8a2 = false) {
  static const int env8a2 = getenv("AF3_TOK_S192_8A2") ? atoi(getenv("AF3_TOK_S192_8A2")) : -1;
  const bool on8a2 = defaultOn8a2 ? (env8a2 != 0) : (env8a2 > 0);
  const bool ok = lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                  ((e8 == 0.f && !fp8TriHopper()) || (on8a2 && fp8TriHopper()));
  if (!ok) return 18.f;
  static const int d = getenv("AF3_TOK_S192_D") ? atoi(getenv("AF3_TOK_S192_D")) : 10;
  return (d == 12) ? 12.f : ((d == 18 || d == 0) ? 18.f : 10.f);
}
inline bool tokR4LongTail(int n) { return (n + 63) / 64 == 4 && n - 3 * 64 > 16; }   // four 64-key tiles, more than 16 keys in the last
inline bool tokUseR4_200(int n, int heads, size_t rows, int sms) {
  return tokR4_200Env() && sms >= 132 && rows == 5 && heads == 16 && (n + 63) / 64 == 4 &&
         (!tokR4LongTail(n) || (tokR4FullEnv() && tokR4_128Env()));
}
inline bool tokS192On() {
  static const bool on = !(getenv("AF3_TOK_S192") && !atoi(getenv("AF3_TOK_S192")));
  return on && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline bool tokS192ShortOn() {
  static const bool shortOn = !(getenv("AF3_TOK_S192_SHORT") && !atoi(getenv("AF3_TOK_S192_SHORT")));
  static const bool apShort = !(getenv("AF3_TOK_192A_SHORT") && !atoi(getenv("AF3_TOK_192A_SHORT")));
  return tokS192On() && shortOn && apShort && tokPvHaccEnv();
}
inline bool tokR2Env()      { static const bool v = !(getenv("AF3_TOK_R2") && !atoi(getenv("AF3_TOK_R2"))); return v; }
inline bool tokR2V256Env()  { static const bool v = !(getenv("AF3_TOK_R2_V256") && !atoi(getenv("AF3_TOK_R2_V256"))); return v; }
inline bool tokUseR2V256(int n, int heads, size_t rows, int sms) {
  if (!tokR2Env() || !tokR2V256Env() || sms < 114 || rows != 5 || heads != 16 || n < 257 || n > 384)
    return false;
  if (tokUse2x2(n, heads, rows, sms) || tokUseR4_200(n, heads, rows, sms) || tokUseR3_400(n, heads, rows, sms))
    return false;
  // Restrict to the validated single-wave (NST=2, SWZ=false) dispatch (e.g. 132-SM H100 SXM / GH200).
  const int items = ((n + BQ - 1) / BQ + 1) / 2 * heads * (int)rows;
  return items <= sms * 2;
}
inline int  tokR3FullEnv()     { static const int  v = getenv("AF3_TOK_R3_FULL") ? atoi(getenv("AF3_TOK_R3_FULL")) : 1; return v; }
inline bool tokR3FullV256Env() { static const bool v = !(getenv("AF3_TOK_R3FULL_V256") && !atoi(getenv("AF3_TOK_R3FULL_V256"))); return v; }
inline bool tokUseR3Full(int n, int heads, size_t rows, int sms) {
  if (!tokR3Env() || tokR3FullEnv() <= 0 || sms < 114 || rows != 5 || heads != 16) return false;
  if (tokUse2x2(n, heads, rows, sms) || tokUseR3_400(n, heads, rows, sms)) return false;
  if (sms >= 132 && n >= 513 && n <= 528) return false;
  const int qt = (n + BQ - 1) / BQ;
  const int last = n - (qt - 1) * BQ;
  return qt >= 7 && qt <= 9 && (last > 16 || qt == 8 || tokR3FullEnv() >= 2) &&
         ((qt + 2) / 3) * heads * (int)rows <= sms * 2;
}
// Single-owner predicate for V/256 pre-scaled qkvgWeightV256 <-> run2x2 / R4_200 / R3_400 / R2Single / R3Full AP_MODE == 2 (#192s + #230b ONES + W128).
inline bool tokV256Eligible(int n, int heads, size_t rows) {
#ifdef LF_EF2_BUILD
  (void)n; (void)heads; (void)rows;
  return false;
#else
  if (!hopperKernels() || !tokS192On()) return false;
  const int sms = tokDeviceSms();
  if (tokUse2x2(n, heads, rows, sms) && n <= tokMaxN())
    return tokPvHaccEnv() && tok192aEnv() && tok2x2PipeEnv() >= 1;
  if (tokUseR4_200(n, heads, rows, sms) || tokUseR3_400(n, heads, rows, sms))
    return tokS192ShortOn() && (!tokR4LongTail(n) || (tokR4FullS192Env() && lfmath::allowApprox2()));   // (#824: see tokR4FullEnv)
  if (tokUseR2V256(n, heads, rows, sms))
    return tokS192ShortOn() && lfmath::allowApprox2();
  if (tokR3FullV256Env() && tokUseR3Full(n, heads, rows, sms))
    return tokS192ShortOn() && lfmath::allowApprox2();
  return false;
#endif
}
// Single-owner eligibility for AF3_QKVG8=3 <-> tok90 PV8T consumers (ChatGPT 22:19 & 00:14 audits).
inline bool tok7wg600Env() {
  static const bool on = !(getenv("AF3_TOK_7WG_600") && !atoi(getenv("AF3_TOK_7WG_600")));
  return on;
}
inline bool vt8R3On() {
  static const bool on = !(getenv("AF3_TOK_R3_VT8") && !atoi(getenv("AF3_TOK_R3_VT8")));
  return on;
}
// AF3_TOK_R400_PV8T: unset = aligned default (n % 8 == 0 in 386..400, i.e. 392 and 400); 0 = off; 1 = all even in 386..400 (RDK replay).
inline int tokR400Pv8tMode() {
  static const int mode = getenv("AF3_TOK_R400_PV8T") ? (atoi(getenv("AF3_TOK_R400_PV8T")) != 0 ? 1 : 0) : 2;
  return mode;
}
inline bool tokR400Pv8tOn() {
  return tokR400Pv8tMode() != 0;
}
inline bool vt8_7wgOn() {
  static const bool on = !(getenv("AF3_TOK_7WG_VT8") && !atoi(getenv("AF3_TOK_7WG_VT8")));
  return on;
}
inline bool qk8R3On() {
  static const bool on = !(getenv("AF3_QK8_400") && !atoi(getenv("AF3_QK8_400")));
  return on;
}
inline bool qk8R3Takes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  if (!qk8R3On() || !hopperKernels()) return false;
  const int sms = tokDeviceSms();
  return tokUseR3_400(n, heads, (size_t)samples, sms) && tokS192ShortOn();
#endif
}
inline bool qk8R4Takes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  if (!tokR4E8On() || !hopperKernels()) return false;
  const int sms = tokDeviceSms();
  return n >= 193 && n <= 208 && samples == 5 && heads == 16 && sms >= 128 &&
         tokR4_200Env() && tokR4_128Env() && tokS192ShortOn() && useTokShortApprox();
#endif
}
inline bool vt8Takes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  if (samples != 5 || heads != 16 || n > tokMaxN()) return false;
  if (!hopperKernels() || !tokS192On()) return false;
  const int sms = tokDeviceSms();
  if (sms < 114) return false;
  static const bool vt8On = !(getenv("AF3_TOK_VT8") && !atoi(getenv("AF3_TOK_VT8")));
  if (!vt8On) return false;
  if (n >= 641)
    return tokUse2x2(n, heads, (size_t)samples, sms) && tokPvHaccEnv() && tok192aEnv() && tok2x2PipeEnv() >= 1;
  if ((n >= 577 && n <= 640) || tok7wgExtTakes(n, samples, heads))
    return vt8_7wgOn() && sms >= 128 && tok7wg600Env() && tokUse2x2(n, heads, (size_t)samples, sms) && tokPvHaccEnv() && tok192aEnv() && tok2x2PipeEnv() >= 1;
  if (n >= 385 && n <= 400 && (n % 16) == 0)
    return vt8R3On() && tokUseR3_400(n, heads, (size_t)samples, sms) && tokS192ShortOn();
  return false;
#endif
}
// Dedicated admission for tok90R400_128E8Pv8tK + split-halfword VT8 producer (default ON for aligned n % 8 == 0 in [386, 400], i.e. 392 and 400;
// AF3_TOK_R400_PV8T=1 enables all even n in [386, 400], =0 disables). Keeps stock vt8Takes (N % 16 == 0) untouched for the older producer.
inline bool r400Pv8tTakes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  const int pv8tMode = tokR400Pv8tMode();
  if (pv8tMode == 0 || !lfmath::allowApprox2()) return false;
  if (samples != 5 || heads != 16 || n < 386 || n > 400 || (n & 1) != 0) return false;
  if (pv8tMode == 2 && (n & 7) != 0) return false;
  if (!hopperKernels() || !tokS192On() || !vt8R3On()) return false;
  static const bool vt8On = !(getenv("AF3_TOK_VT8") && !atoi(getenv("AF3_TOK_VT8")));
  if (!vt8On) return false;
  const int sms = tokDeviceSms();
  return sms >= 128 && tokUseR3_400(n, heads, (size_t)samples, sms) && tokS192ShortOn();
#endif
}
// Single-owner per-job eligibility for #815 u8 sigmoid(gate) between mixTile192PersistK and tok90_{7wg600,6wg2q,5s3q}_pv8tK.
inline bool g8Takes(int n, int samples, int heads) {
#ifdef LF_EF2_BUILD
  (void)n; (void)samples; (void)heads;
  return false;
#else
  if (!tokG8Env() || !tokH2EpiOn() || !vt8Takes(n, samples, heads)) return false;
  if (samples != 5 || heads != 16 || (n < 577 && !tok7wgExtTakes(n, samples, heads)) || n > tokMaxN()) return false;
  const int sms = tokDeviceSms();
  const int QT = (n + BQ - 1) / BQ, last = n - (QT - 1) * BQ;
  if ((QT == 10 || tok7wgExtTakes(n, samples, heads)) && sms >= 128 && tok7wg600Env() && vt8_7wgOn()) return true;
  if (tok469Env() > 0 && tok5s3qEnv() > 0 && QT == 19 && sms >= 132) return true;
  const bool genB8G8 = tok5s3qGenEnv() > 0 && tok5s3qB8G8Env();
  const bool qtGenW4 = genB8G8 && tok5s3qW4Env() > 0 && (QT == 11 || QT == 12 || QT == 14 || QT == 15);
  const bool qtGen3q = genB8G8 && (QT == 17 || QT == 18 || QT == 20 || QT == 21 || QT >= 23);
  const bool qt5s3q = (QT == 22 || QT == 16) || (tok5s3q800Env() > 0 && QT == 13) || qtGenW4 || qtGen3q;
  const bool useW4 = (tok5s3qW4Env() > 0 && (QT == 16 || (tok5s3q800Env() > 0 && QT == 13))) || qtGenW4;
  static const bool tokG8Lw32 = !(getenv("AF3_TOK_G8_LW32") && !atoi(getenv("AF3_TOK_G8_LW32")));
  if (tok5s3qEnv() > 0 && qt5s3q && sms >= 128 && ((tokG8Lw32 && tok5s3qLw32Env() && tokB8Takes(n, heads)) || !(!useW4 && last > 16 && last <= 32))) return true;
  return false;
#endif
}

inline bool tokPv8E5On();
inline void launchR3Pv8t(const R2TailParams& pt, dim3 grid);

template <int NTILES = 9>
inline void runR3OneWave(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR3W;
  static_assert(L::BYTES * 2 <= 232448, "tok90R3OneWave shared memory");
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
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); p.s192D = tokS192DVal(p.e8, n > 384 && n <= 400); TOK90_RAN = true;
  p.splitRel = false;
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const dim3 grid((unsigned)heads, (unsigned)rows, 3u);
  static const bool r3t = !(getenv("AF3_TOK_R3T") && !atoi(getenv("AF3_TOK_R3T")));
  if (r3t || NTILES == 7) {
    R2TailParams pt{};
    static_cast<Params&>(pt) = p;
    pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
    pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
    pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                          { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
    static const bool r3n3 = !(getenv("AF3_TOK_R3_N3") && !atoi(getenv("AF3_TOK_R3_N3")));
    const bool useApprox = useTokShortApprox();
    const int apMode = !useApprox ? 0 : ((NTILES == 7 && TOK90_V256 && tokS192ShortOn()) ? 2 : 1);
    auto launchT = [&](auto e8Tag, auto n3Tag, auto apTag) {
      constexpr bool e8 = decltype(e8Tag)::value, n3 = decltype(n3Tag)::value;
      constexpr int ap = decltype(apTag)::value;
      using LT = std::conditional_t<n3, LayR3W3, LayR3W>;
      static_assert(LT::BYTES * 2 <= 232448, "tok90R3OneWave shared memory");
      auto k = tok90R3OneWaveK<e8, R2TailParams, n3, NTILES, ap>;
      static LF_TLS bool readyT = false;
      if (!readyT) {
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT::BYTES));
        if constexpr (n3) CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        readyT = true;
      }
      pdlLaunch(k, grid, dim3(LT::THREADS), (size_t)LT::BYTES, pt);
    };
    if constexpr (NTILES == 7) {
      if (TOK90_VT8 && !TOK90_QK8 && apMode == 2 && vt8Takes(n, (int)rows, heads)) {
        TOK90_VT8_RAN = true;
        launchR3Pv8t(pt, grid);
        return;
      }
      if (TOK90_QK8 && p.e8 > 0.f && apMode == 2) {
        pt.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                           { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                           { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
        pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                           { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                           { 64u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
        pt.mq    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides,
                           { 48u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
        pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides,
                           { 48u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
        TOK90_QK8_RAN = true;
        using LT = LayR3W3;
        static_assert(LT::BYTES * 2 <= 232448, "tok90R3OneWave shared memory");
        const bool useB8 = (TOK90_BIAS8 != nullptr) && TOK90_BIAS8_STRIDE >= stride && (TOK90_BIAS8_STRIDE & 63) == 0
                           && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        if (useB8) {
          const uint64_t s8 = (uint64_t)TOK90_BIAS8_STRIDE;
          pt.mb  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                           { s8, (uint64_t)n * s8 }, { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n));
          pt.mbT = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                           { s8, (uint64_t)n * s8 }, { 16u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokBL2p(n));
        }
        static const bool tokR400E8 = !(getenv("AF3_TOK_R400_E8") && !atoi(getenv("AF3_TOK_R400_E8")));
        if (tokR400E8 && n > 384 && n <= 400 && heads == 16 && rows == 5 && tokDeviceSms() >= 128) {
          R2TailParams pt80 = pt;
          pt80.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                               { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                               { 64u, 80u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
          pt80.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides,
                               { 48u, 80u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
          const bool useG8 = (TOK90_G8 != nullptr) && tokG8ShortOn() && tokH2EpiOn();
          if (useG8) {
            pt80.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_G8,
                              { W, (uint64_t)n, rows }, { W, (uint64_t)n * W },
                              { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
            TOK90_G8_RAN = true;
          }
          if (TOK90_VT8 && r400Pv8tTakes(n, (int)rows, heads)) {
            R3VtParams pv{};
            static_cast<R2TailParams&>(pv) = pt80;
            const int nT64 = (n + BK - 1) / BK;
            pv.mvt = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_VT8,
                             { 128ull, (uint64_t)nT64 * 24ull, (uint64_t)(rows * (size_t)heads) },
                             { 128ull, (uint64_t)nT64 * (uint64_t)VT_RAW },
                             { 128u, 24u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
            pv.vtScale = TOK90_VT8_SCALE;
            pv.pv8Shift = tokPv8Shift();
            TOK90_VT8_RAN = true;
            const bool usePv8E5 = tokPv8E5On() && (pv.pv8Shift == 9.f)
                                  && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
            auto launchPv8t = [&](auto b8Tag, auto g8Tag, auto e5Tag) {
              constexpr bool B8 = decltype(b8Tag)::value, G8 = decltype(g8Tag)::value, E5 = decltype(e5Tag)::value;
              using LP = LayR400_128E8Pv8t<B8, G8>;
              auto kp = tok90R400_128E8Pv8tK<B8, G8, E5>;
              static LF_TLS bool readyP = false;
              if (!readyP) {
                CK(cudaFuncSetAttribute(kp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LP::BYTES));
                readyP = true;
              }
              pdlLaunch(kp, dim3(16u, 8u, 1u), dim3(LP::THREADS), (size_t)LP::BYTES, pv);
            };
            if (useB8) {
              if (useG8) { if (usePv8E5) launchPv8t(std::true_type{},  std::true_type{},  std::true_type{});  else launchPv8t(std::true_type{},  std::true_type{},  std::false_type{}); }
              else       { if (usePv8E5) launchPv8t(std::true_type{},  std::false_type{}, std::true_type{});  else launchPv8t(std::true_type{},  std::false_type{}, std::false_type{}); }
            } else {
              if (useG8) { if (usePv8E5) launchPv8t(std::false_type{}, std::true_type{},  std::true_type{});  else launchPv8t(std::false_type{}, std::true_type{},  std::false_type{}); }
              else       { if (usePv8E5) launchPv8t(std::false_type{}, std::false_type{}, std::true_type{});  else launchPv8t(std::false_type{}, std::false_type{}, std::false_type{}); }
            }
            return;
          }
          auto launchE8 = [&](auto b8Tag, auto g8Tag) {
            constexpr bool B8 = decltype(b8Tag)::value, G8 = decltype(g8Tag)::value;
            using LE = LayR400_128E8<B8>;
            auto ke = tok90R400_128E8K<B8, G8>;
            static LF_TLS bool readyE8 = false;
            if (!readyE8) {
              CK(cudaFuncSetAttribute(ke, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LE::BYTES));
              readyE8 = true;
            }
            pdlLaunch(ke, dim3(16u, 8u, 1u), dim3(LE::THREADS), (size_t)LE::BYTES, pt80);
          };
          if (useB8) { if (useG8) launchE8(std::true_type{},  std::true_type{}); else launchE8(std::true_type{},  std::false_type{}); }
          else       { if (useG8) launchE8(std::false_type{}, std::true_type{}); else launchE8(std::false_type{}, std::false_type{}); }
          return;
        }
        auto k = useB8 ? tok90R3OneWaveK<true, R2TailParams, true, 7, 102, true>
                       : tok90R3OneWaveK<true, R2TailParams, true, 7, 2, true>;
        static LF_TLS bool readyQk8[2] = { false, false };
        if (!readyQk8[useB8]) {
          CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT::BYTES));
          CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
          readyQk8[useB8] = true;
        }
        pdlLaunch(k, grid, dim3(LT::THREADS), (size_t)LT::BYTES, pt);
        return;
      }
      static const bool tokR400 = !getenv("AF3_TOK_R400") || atoi(getenv("AF3_TOK_R400")) != 0;
      if (tokR400 && !(p.e8 > 0.f) && apMode == 2 && !TOK90_QK8 && !TOK90_VT8 &&
          n > 384 && n <= 400 && heads == 16 && rows == 5 && tokDeviceSms() >= 128) {
        R2TailParams pw = pt;
        pw.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
        pw.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48u, 16u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
        const bool useB8_16 = !fp8TriHopper() && tok16B8Env() && TOK90_BIAS8 != nullptr && TOK90_BIAS8_STRIDE >= stride && (TOK90_BIAS8_STRIDE & 63) == 0
                              && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        if (useB8_16) {
          const uint64_t s8 = (uint64_t)TOK90_BIAS8_STRIDE;
          pw.mb  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                           { s8, (uint64_t)n * s8 }, { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n));
          pw.mbT = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                           { s8, (uint64_t)n * s8 }, { 16u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokBL2p(n));
          static LF_TLS bool ready400B8 = false;
          if (!ready400B8) {
            CK(cudaFuncSetAttribute(tok90R400_128ctaB8K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayR400_128B8::BYTES));
            ready400B8 = true;
          }
          pw.e8 = (float)(dTrim16(8) | (dTrim16(16) << 4));
          pdlLaunch(tok90R400_128ctaB8K, dim3(16u, 8u, 1u), dim3(LayR400_128B8::THREADS), (size_t)LayR400_128B8::BYTES, pw);
          return;
        }
        static LF_TLS bool ready400 = false;
        if (!ready400) {
          CK(cudaFuncSetAttribute(tok90R400_128ctaK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayR400_128::BYTES));
          ready400 = true;
        }
        pdlLaunch(tok90R400_128ctaK, dim3(16u, 8u, 1u), dim3(LayR400_128::THREADS), (size_t)LayR400_128::BYTES, pw);
        return;
      }
      auto go7 = [&](auto e8Tag) {
        if (apMode == 2)      launchT(e8Tag, std::true_type{}, std::integral_constant<int, 2>{});
        else if (apMode == 1) launchT(e8Tag, std::true_type{}, std::integral_constant<int, 1>{});
        else                  launchT(e8Tag, std::true_type{}, std::integral_constant<int, 0>{});
      };
      if (p.e8 > 0.f) go7(std::true_type{});
      else            go7(std::false_type{});
    } else {
      auto go9 = [&](auto apTag) {
        if (p.e8 > 0.f) { if (r3n3) launchT(std::true_type{}, std::true_type{}, apTag); else launchT(std::true_type{}, std::false_type{}, apTag); }
        else            { if (r3n3) launchT(std::false_type{}, std::true_type{}, apTag); else launchT(std::false_type{}, std::false_type{}, apTag); }
      };
      if (useApprox) go9(std::integral_constant<int, 1>{});
      else           go9(std::integral_constant<int, 0>{});
    }
    return;
  }
  if constexpr (NTILES == 9) {
    if (p.e8 > 0.f) {
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(tok90R3OneWaveK<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(tok90R3OneWaveK<true>, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
    } else {
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(tok90R3OneWaveK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(tok90R3OneWaveK<false>, grid, dim3(L::THREADS), (size_t)L::BYTES, p);
    }
  }
}

inline void runR3Full(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR3W3;
  static_assert(L::BYTES * 2 <= 232448, "tok90R3Full shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  Params p{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  p.mb   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                   { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); p.s192D = (p.e8 == 0.f && !fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? ([] { static const int d = getenv("AF3_TOK_S192_D") ? atoi(getenv("AF3_TOK_S192_D")) : 10; return (d == 12) ? 12.f : ((d == 18 || d == 0) ? 18.f : 10.f); })() : 18.f; TOK90_RAN = true;
  p.splitRel = false;
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const dim3 grid((unsigned)heads, (unsigned)rows, 3u);
  const bool useApprox = useTokShortApprox();
  if (useApprox && TOK90_V256 && tokS192ShortOn()) {
    using LW = LayR3W_W128;
    static_assert(LW::BYTES * 2 <= 232448, "tok90R3FullW128 shared memory");
    p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    auto goW = [&](auto e8Tag) {
      auto k = tok90R3FullW128K<decltype(e8Tag)::value>;
      static LF_TLS bool readyW = false;
      if (!readyW) {
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LW::BYTES));
        CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        readyW = true;
      }
      pdlLaunch(k, grid, dim3(LW::THREADS), (size_t)LW::BYTES, p);
    };
    if (p.e8 > 0.f) goW(std::true_type{});
    else            goW(std::false_type{});
    return;
  }
  if (TOK90_V256) {
    fprintf(stderr, "tok90: runR3Full received V/256 without W128 S192 consumer (useApprox=%d)\n", (int)useApprox);
    lfExit(1);
  }
  p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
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

inline void runR4OneWave(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  using L = LayR4W;
  static_assert(L::BYTES <= 232448, "tok90R4OneWave shared memory");
  const size_t W = (size_t)heads * D;
  if (stride % 8) { fprintf(stderr, "tok90: bias stride %d not a multiple of 8\n", stride); lfExit(1); }
  R2TailParams pt{};
  const uint64_t pitch = 4 * W;
  const std::array<uint64_t, 3> dims = { pitch, (uint64_t)n, rows };
  const std::array<uint64_t, 2> strides = { pitch * 2, n * pitch * 2 };
  pt.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  pt.mq    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  pt.mg    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
  pt.mb    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
  pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
  pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                        { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
  pt.out = out; pt.qBias = qBias; pt.outRowStride = (size_t)n * W; pt.outPosStride = W;
  pt.n = n; pt.heads = heads; pt.rows = (int)rows; pt.scale = scale; pt.e8 = TOK90_E8; pt.halfEpi = tokH2EpiOn(); pt.s192D = tokS192DVal(pt.e8, false); TOK90_RAN = true;
  pt.splitRel = false;
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  pt.biasPre = biasPre && TOK90_BIASPRE;
  const dim3 grid((unsigned)heads, (unsigned)rows, 1u);
  const bool useApprox = useTokShortApprox();
  const int apMode = !useApprox ? 0 : ((TOK90_V256 && tokS192ShortOn()) ? 2 : 1);
  static const int r4_128 = getenv("AF3_TOK_R4_128") ? atoi(getenv("AF3_TOK_R4_128")) : 1;
  if (TOK90_QK8 && pt.e8 > 0.f && apMode == 2 && r4_128 > 0 && n >= 193 && n <= 208 && heads == 16 && rows == 5 && tokDeviceSms() >= 128) {
    R2TailParams pt80 = pt;
    pt80.s192D = tokS192DVal(pt.e8, true);
    pt80.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                         { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                         { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
    pt80.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                         { 2048ull, (uint64_t)n, rows }, { 2048ull, (uint64_t)n * 2048ull },
                         { 64u, 80u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
    pt80.mq    = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides,
                         { 48u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    pt80.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides,
                         { 48u, 80u, 1u }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    TOK90_QK8_RAN = true;
    const bool useB8 = (TOK90_BIAS8 != nullptr) && TOK90_BIAS8_STRIDE >= stride && (TOK90_BIAS8_STRIDE & 63) == 0
                       && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
    if (useB8) {
      const uint64_t s8 = (uint64_t)TOK90_BIAS8_STRIDE;
      pt80.mb  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                         { s8, (uint64_t)n * s8 }, { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n));
      pt80.mbT = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                         { s8, (uint64_t)n * s8 }, { 16u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokBL2p(n));
    }
    const bool useG8 = (TOK90_G8 != nullptr) && tokG8ShortOn() && tokH2EpiOn();
    if (useG8) {
      pt80.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_G8,
                        { W, (uint64_t)n, rows }, { W, (uint64_t)n * W },
                        { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      TOK90_G8_RAN = true;
    }
    auto launchR4E8 = [&](auto b8Tag, auto g8Tag) {
      constexpr bool B8 = decltype(b8Tag)::value, G8 = decltype(g8Tag)::value;
      using LE = LayR4_128E8<B8>;
      auto ke = tok90R4_128E8K<B8, G8>;
      static LF_TLS bool readyE8 = false;
      if (!readyE8) {
        CK(cudaFuncSetAttribute(ke, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LE::BYTES));
        readyE8 = true;
      }
      pdlLaunch(ke, dim3(16u, 8u, 1u), dim3(LE::THREADS), (size_t)LE::BYTES, pt80);
    };
    if (useB8) { if (useG8) launchR4E8(std::true_type{},  std::true_type{}); else launchR4E8(std::true_type{},  std::false_type{}); }
    else       { if (useG8) launchR4E8(std::false_type{}, std::true_type{}); else launchR4E8(std::false_type{}, std::false_type{}); }
    return;
  }
  if (r4_128 > 0 && heads == 16 && rows == 5 && tokDeviceSms() >= 128) {
    const dim3 grid128((unsigned)heads, 8u, 1u);
    // (launched with 171,008 B although the kernel uses 157,232: that puts this one kernel of the 200-token block loop in the
    //  196 KiB shared-memory step. The projection kernels of the 16-bit and plain 8-bit modes fill the 164 KiB step to within
    //  3 KB, so beside the gated add's blocks they have no room and cannot start their weight loads early; with any one kernel
    //  of the loop at the next step they can. Measured, GH200, 200 tokens, diffusion: 16-bit approx -2.3 ms, 16-bit -1.0,
    //  8-bit -1.5, 8-bit approx level (its split QKVG is at that step already). Same bytes out. AF3_TOK_STEP196=0: off)
    static const bool step196 = !(getenv("AF3_TOK_STEP196") && !atoi(getenv("AF3_TOK_STEP196")));
    constexpr int smemStep196 = 167936 - 1024 + 4096;
    static_assert((int)LayR4_128::BYTES <= smemStep196 && smemStep196 <= 232448, "tok90R4_128ctaK launch smem");
    const size_t smem128 = step196 ? (size_t)smemStep196 : (size_t)LayR4_128::BYTES;
    auto go128 = [&](auto e8Tag, auto apTag) {
      constexpr bool E8 = decltype(e8Tag)::value;
      constexpr int AP = decltype(apTag)::value;
      if (tokR4LongTail(n)) {   // (fable #824: more than 16 keys in the last tile -> the full-tail instance)
        auto kf = tok90R4_128ctaK<E8, AP, false, false, true>;
        static LF_TLS bool readyF = false;
        if (!readyF) { CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayR4_128T<false, true>::BYTES)); readyF = true; }
        pdlLaunch(kf, grid128, dim3(LayR4_128::THREADS), (size_t)LayR4_128T<false, true>::BYTES, pt);
        return;
      }
      auto k = tok90R4_128ctaK<E8, AP>;
      static LF_TLS bool ready128 = false;
      if (!ready128) {
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smemStep196));
        ready128 = true;
      }
      pdlLaunch(k, grid128, dim3(LayR4_128::THREADS), smem128, pt);
    };
    // (plain softmax path: K / V tiles as one 96-B SW128 box each. AF3_TOK_W128=0: the two-box form)
    static const int tokW128 = getenv("AF3_TOK_W128") ? atoi(getenv("AF3_TOK_W128")) : 3;   // bit 0: plain path, bit 1: S192 + ONES path
    auto goW = [&](auto e8Tag, auto apTag) {
      constexpr bool E8 = decltype(e8Tag)::value;
      constexpr int AP = decltype(apTag)::value;
      static_assert((int)LayR4_128T<true>::BYTES <= smemStep196, "tok90R4_128ctaK W128 launch smem");
      R2TailParams pw = pt;
      pw.mq32  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      pw.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      if (tokR4LongTail(n)) {   // (fable #824: more than 16 keys in the last tile -> the full-tail one-box instance)
        if constexpr (AP == 2) {
          const bool useB8L = (fp8TriHopper() ? tokR4B8LongOn() : (tok16B8Env() && tok16R4B8LongOn())) && (TOK90_BIAS8 != nullptr)
                              && TOK90_BIAS8_STRIDE >= stride && (TOK90_BIAS8_STRIDE & 63) == 0
                              && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
          if (useB8L) {
            static_assert((int)LayR4_128T<true, true, true>::BYTES <= (int)LayR4_128T<true, true>::BYTES, "tok90R4_128ctaK full-tail 8-bit bias launch smem");
            R2TailParams pb = pw;
            const uint64_t s8 = (uint64_t)TOK90_BIAS8_STRIDE;
            pb.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                            { s8, (uint64_t)n * s8 }, { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n));
            pb.mbT = pb.mb;
            auto kfb = tok90R4_128ctaK<E8, 3, true, false, true>;
            static LF_TLS bool readyWFB = false;
            if (!readyWFB) { CK(cudaFuncSetAttribute(kfb, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayR4_128T<true, true>::BYTES)); readyWFB = true; }
            pdlLaunch(kfb, grid128, dim3(LayR4_128::THREADS), (size_t)LayR4_128T<true, true>::BYTES, pb);
            return;
          }
        }
        auto kf = tok90R4_128ctaK<E8, AP, true, false, true>;
        static LF_TLS bool readyWF = false;
        if (!readyWF) { CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayR4_128T<true, true>::BYTES)); readyWF = true; }
        pdlLaunch(kf, grid128, dim3(LayR4_128::THREADS), (size_t)LayR4_128T<true, true>::BYTES, pw);
        return;
      }
      if constexpr (AP == 2) {
        // (fable #780: the 80-key last stage; not byte-identical to the four-stage form (the running peak is updated once for
        //  keys 128..207), so it lives in the level-2 instance only and has its own switch)
        static const bool tokT80 = !(getenv("AF3_TOK_T80") && !atoi(getenv("AF3_TOK_T80")));
        if (tokT80) {
          {
            // (#1608 / #1291: the same kernel with the pair bias read from the e4m3 plane; the plane exists here only in a
            //  level-2 mode (diffusionBias8Static -> tokB8Takes / tok16B8Takes), and never while an overflow repeat holds the
            //  safe forms. Each mode has its own switch; E8 is only the output format of the instance.)
            const bool useB8 = (fp8TriHopper() ? tokR4B8On() : (tok16B8Env() && tok16R4B8On())) && (TOK90_BIAS8 != nullptr) && TOK90_BIAS8_STRIDE >= stride && (TOK90_BIAS8_STRIDE & 63) == 0
                               && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
            if (useB8) {
              static_assert((int)LayR4_128T<true, false, true>::BYTES <= smemStep196, "tok90R4_128ctaK 8-bit bias launch smem");
              R2TailParams pb = pw;
              const uint64_t s8 = (uint64_t)TOK90_BIAS8_STRIDE;
              pb.mb  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                               { s8, (uint64_t)n * s8 }, { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n));
              pb.mbT = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8, { s8, (uint64_t)n, (uint64_t)heads },
                               { s8, (uint64_t)n * s8 }, { 16u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokBL2p(n));
              auto kb8 = tok90R4_128ctaK<E8, 3, true, true>;
              static LF_TLS bool readyB8 = false;
              if (!readyB8) {
                CK(cudaFuncSetAttribute(kb8, cudaFuncAttributeMaxDynamicSharedMemorySize, smemStep196));
                readyB8 = true;
              }
              pdlLaunch(kb8, grid128, dim3(LayR4_128::THREADS), (size_t)smemStep196, pb);
              return;
            }
          }
          auto k80 = tok90R4_128ctaK<E8, AP, true, true>;
          static LF_TLS bool ready80 = false;
          if (!ready80) {
            CK(cudaFuncSetAttribute(k80, cudaFuncAttributeMaxDynamicSharedMemorySize, smemStep196));
            ready80 = true;
          }
          pdlLaunch(k80, grid128, dim3(LayR4_128::THREADS), (size_t)smemStep196, pw);
          return;
        }
      }
      auto k = tok90R4_128ctaK<E8, AP, true>;
      static LF_TLS bool readyW = false;
      if (!readyW) {
        CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smemStep196));
        readyW = true;
      }
      pdlLaunch(k, grid128, dim3(LayR4_128::THREADS), (size_t)smemStep196, pw);
    };
    auto disp128 = [&](auto e8Tag) {
      if (apMode == 0 && (tokW128 & 1)) { goW(e8Tag, std::integral_constant<int, 0>{}); return; }
      if (apMode == 2 && (tokW128 & 2)) { goW(e8Tag, std::integral_constant<int, 2>{}); return; }
      if (apMode == 2)      go128(e8Tag, std::integral_constant<int, 2>{});
      else if (apMode == 1) go128(e8Tag, std::integral_constant<int, 1>{});
      else                  go128(e8Tag, std::integral_constant<int, 0>{});
    };
    if (pt.e8 > 0.f) disp128(std::true_type{});
    else             disp128(std::false_type{});
    return;
  }
  auto go = [&](auto e8Tag, auto apTag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    constexpr int AP = decltype(apTag)::value;
    auto k = tok90R4OneWaveK<E8, AP>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES));
      ready = true;
    }
    pdlLaunch(k, grid, dim3(L::THREADS), (size_t)L::BYTES, pt);
  };
  auto disp = [&](auto e8Tag) {
    if (apMode == 2)      go(e8Tag, std::integral_constant<int, 2>{});
    else if (apMode == 1) go(e8Tag, std::integral_constant<int, 1>{});
    else                  go(e8Tag, std::integral_constant<int, 0>{});
  };
  if (pt.e8 > 0.f) disp(std::true_type{});
  else             disp(std::false_type{});
}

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
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); p.s192D = (p.e8 == 0.f && !fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? ([] { static const int d = getenv("AF3_TOK_S192_D") ? atoi(getenv("AF3_TOK_S192_D")) : 10; return (d == 12) ? 12.f : ((d == 18 || d == 0) ? 18.f : 10.f); })() : 18.f; TOK90_RAN = true;
  p.splitRel = false;
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ, QGN = (QT + 1) / 2;
  p.items = (int)((size_t)QGN * heads * rows);
  const dim3 grid = SWZ ? dim3((unsigned)heads, (unsigned)rows, (unsigned)QGN)
                        : dim3((unsigned)QGN, (unsigned)heads, (unsigned)rows);
  const bool useApprox = useTokShortApprox();
  const int apMode = !useApprox ? 0 : ((TOK90_V256 && tokS192ShortOn()) ? 2 : 1);
  if (TOK90_V256 && (SWZ || apMode != 2)) {
    fprintf(stderr, "tok90: runR2Single received V/256 with SWZ=%d apMode=%d\n", (int)SWZ, apMode);
    lfExit(1);
  }
  auto launch = [&](auto e8Tag, auto apTag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    constexpr int AP = decltype(apTag)::value;
    constexpr bool W128 = AP == 2;
    using LAp = LayR2S<NST, false, W128>;
    static_assert(LAp::BYTES * 2 <= 232448, "tok90R2Single shared memory");
    Params pw = p;
    if constexpr (W128)
      pw.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    auto go = [&](auto tail) {
      constexpr bool SK = decltype(tail)::value;
      if constexpr (NST == 2 && !SWZ && SK) {
        static const bool r2t = !(getenv("AF3_TOK_R2T") && !atoi(getenv("AF3_TOK_R2T")));
        if (r2t) {
          using LT = LayR2S<2, true, W128>;
          static_assert(LT::BYTES * 2 <= (W128 ? 200704 - 2048 : 167936 - 2048), "tok90R2SingleK TAIL_SLOT fits 2 CTAs");
          R2TailParams pt{};
          static_cast<Params&>(pt) = pw;
          if constexpr (W128) {
            pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
          } else {
            pt.mq32T = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 32, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
            pt.mqT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokKvL2p(n));
          }
          pt.mbT   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                                { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 16, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B, tokBL2p(n));
          auto kt = tok90R2SingleK<NST, E8, true, SWZ, R2TailParams, AP>;
          static LF_TLS bool readyT = false;
          if (!readyT) { CK(cudaFuncSetAttribute(kt, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LT::BYTES)); readyT = true; }
          pdlLaunch(kt, grid, dim3(LT::THREADS), (size_t)LT::BYTES, pt);
          return;
        }
      }
      auto kernel = tok90R2SingleK<NST, E8, SK, SWZ, Params, AP>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LAp::BYTES)); ready = true; }
      pdlLaunch(kernel, grid, dim3(LAp::THREADS), (size_t)LAp::BYTES, pw);
    };
    if (n >= 128 && (n - 1) % BK < 16) go(std::true_type{});
    else go(std::false_type{});
  };
  auto disp = [&](auto e8Tag) {
    if constexpr (!SWZ) {
      if (apMode == 2) { launch(e8Tag, std::integral_constant<int, 2>{}); return; }
    }
    if (apMode == 1) launch(e8Tag, std::integral_constant<int, 1>{});
    else             launch(e8Tag, std::integral_constant<int, 0>{});
  };
  if (p.e8 > 0.f) disp(std::true_type{});
  else            disp(std::false_type{});
}

template <int R, int NST, int MB, bool QKV = false>
void runR(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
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
  p.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, bias, { (uint64_t)stride, (uint64_t)n, (uint64_t)heads },
                    { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokBL2p(n));
  p.out = out; p.qBias = qBias; p.outRowStride = (size_t)n * W; p.outPosStride = W;
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); p.s192D = (p.e8 == 0.f && !fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? ([] { static const int d = getenv("AF3_TOK_S192_D") ? atoi(getenv("AF3_TOK_S192_D")) : 10; return (d == 12) ? 12.f : ((d == 18 || d == 0) ? 18.f : 10.f); })() : 18.f; TOK90_RAN = true;
  // (GH200 261: 8-bit diffusion -2.0 ms, 16-bit +0.75 - the e4m3 form only by default; 2: both, 0: neither)
  static const int splitRel = getenv("AF3_TOK_SPLIT") ? atoi(getenv("AF3_TOK_SPLIT")) : 1;
  p.splitRel = splitRel >= 2 || (splitRel == 1 && TOK90_E8 > 0.f);
  static const bool biasPre = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE")));
  p.biasPre = biasPre && TOK90_BIASPRE;
  const int QT = (n + BQ - 1) / BQ;
  p.items = (int)((size_t)((QT + R - 1) / R) * heads * rows);
  const unsigned grid = SINGLE ? p.items : std::min(p.items, sms * MB);
  static const bool headOuter = !(getenv("AF3_TOK_HORDER") && !atoi(getenv("AF3_TOK_HORDER")));
  p.headOuter = headOuter && !SINGLE && rows > 1;
  auto launch = [&](auto e8Tag, auto pipeTag) {
    constexpr bool E8 = decltype(e8Tag)::value, PIPE = decltype(pipeTag)::value;
    auto go = [&](auto tail) {
      auto kernel = tok90K<R, NST, MB, E8, QKV, PIPE, decltype(tail)::value>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    if (sms >= 114 && n >= 128 && (n - 1) % BK < 16) go(std::true_type{});
    else go(std::false_type{});
  };
  if constexpr (R == 2 && !QKV) {
    static const bool pipeLong = !(getenv("AF3_TOK_PIPE_LONG") && !atoi(getenv("AF3_TOK_PIPE_LONG")));
    if (sms >= 114 && rows == 5 && (pipeLong || n <= 800)) {
      if (p.e8 > 0.f && n >= 321) return launch(std::true_type{}, std::true_type{});
      if (p.e8 <= 0.f && heads == 16 && n >= 385) return launch(std::false_type{}, std::true_type{});
    }
  }
  if (p.e8 > 0.f) launch(std::true_type{}, std::false_type{});
  else launch(std::false_type{}, std::false_type{});
}
inline bool tokPv8E5On() {
  static const bool on = !(getenv("AF3_TOK_PV8_E5") && !atoi(getenv("AF3_TOK_PV8_E5")));
  return on;
}

inline void launchR3Pv8t(const R2TailParams& pt, dim3 grid) {
  R3VtParams pv{};
  static_cast<R2TailParams&>(pv) = pt;
  const int nT64 = (pt.n + BK - 1) / BK;
  pv.mvt = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_VT8,
                   { 128ull, (uint64_t)nT64 * 24ull, (uint64_t)((size_t)pt.rows * (size_t)pt.heads) },
                   { 128ull, (uint64_t)nT64 * (uint64_t)VT_RAW },
                   { 128u, 24u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(pt.n));
  pv.vtScale = TOK90_VT8_SCALE;
  pv.pv8Shift = tokPv8Shift();
  auto go = [&](auto e8Tag) {
    auto k = tok90R3_pv8tK<decltype(e8Tag)::value>;
    static LF_TLS bool ready = false;
    if (!ready) {
      CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LayR3VT::BYTES));
      CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
      ready = true;
    }
    pdlLaunch(k, grid, dim3(LayR3VT::THREADS), (size_t)LayR3VT::BYTES, pv);
  };
  if (pv.e8 > 0.f) go(std::true_type{});
  else             go(std::false_type{});
}

// (claude, #1351) Key-tile skipping in the token attention widens bonds 3-5x when it runs in the fine-noise steps. AF3_TOK_SP_LATE: 0 (default)
// = high-noise steps only (the same "late" as the f16 y of AF3_DIFF_Y8_LBLK: from the Q / K window on, or below 8.2 A), 1 = every step.
// Default AF3_TOK_SP=0 (off; set AF3_TOK_SP=1 to opt in): Claude/Fable 12-30 audit found AF3_TOK_SP=1 doubled inter-chain < 3 A CA/P overlaps.
// AF3_TOK_SP_DIAG: default 1 = the query tile's own key tile and its two neighbours are always kept; -1 = by mass only, as C364..C368.
inline int tokSpEnvVal() {
  if (!lfmath::allowSpatt()) return 0;     // (--spatt: no key-tile selection without the flag, whatever AF3_TOK_SP says)
  static const int explicitVal = getenv("AF3_TOK_SP") ? atoi(getenv("AF3_TOK_SP")) : -1;
  if (explicitVal >= 0) return explicitVal;
  return 0;
}
inline int tokSpMaskOptEnv() {
  static const int v = []() -> int {
    const char* e = getenv("AF3_TOK_SPMASK_OPT");
    if (!e || !*e) return 3;
    const int x = atoi(e);
    return (x == 0 || x == 1 || x == 3 || x == 4) ? x : 3;
  }();
  return v;
}
inline float tokSpTauDefault() {
  return (tokSpMaskOptEnv() == 4) ? 0.75f : 0.92f;
}
inline uint32_t tokSpBlkDense() {
  static const bool hasMask = getenv("AF3_TOK_SP_BLK_MASK") && *getenv("AF3_TOK_SP_BLK_MASK");
  static const uint32_t envMask = []() -> uint32_t {
    const char* e = getenv("AF3_TOK_SP_BLK_MASK");
    if (!e || !*e) return 0u;
    char* end = nullptr;
    const unsigned long v = strtoul(e, &end, 16);
    if (end == e || *end != '\0' || v > 0xFFFFFFul) {
      fprintf(stderr, "AF3_TOK_SP_BLK_MASK=%s: want up to 24 bits in hex, bit b = block b\n", e);
      lfExit(1);
    }
    return (uint32_t)v;
  }();
  return hasMask ? envMask : ((tokSpMaskOptEnv() == 4) ? 0x181u : 0u);
}
inline bool tokSpBlkOn() {
  const int b = lfmath::DT_BLK;
  if (b < 0 || b >= 24) return true;
  return !((tokSpBlkDense() >> b) & 1u);
}
inline int tokSpOpt4Flags(int baseForceLast) {
  static const int massMode = (getenv("AF3_TOK_SP_MASS_MODE") && atoi(getenv("AF3_TOK_SP_MASS_MODE")) != 0) ? 2 : 0;
  static const int meanOnly = (getenv("AF3_TOK_SP_MEAN_ONLY") && atoi(getenv("AF3_TOK_SP_MEAN_ONLY")) != 0) ? 4 : 0;
  return baseForceLast | massMode | meanOnly;
}
inline bool tokSpStepOn() {
  // Unconditional whole-job veto under --toma so merged/full steps never share stale masks (ChatGPT).
  if (lfmath::allowToma()) return false;
  static const int late = getenv("AF3_TOK_SP_LATE")
      ? atoi(getenv("AF3_TOK_SP_LATE"))
      : ((tokSpMaskOptEnv() == 4) ? 1 : 0);
  if (late == 1) return true;
  if (late >= 2) return !lfmath::DIFF_LATE_1A;
  static const int winVeto = getenv("AF3_TOK_SP_WIN_VETO") ? atoi(getenv("AF3_TOK_SP_WIN_VETO")) : 0;
  if (winVeto > 0 && lfmath::DIFF_QKVG8_WIN) return false;
  return !(lfmath::DTRIM_LATE || lfmath::DIFF_FINE_8A || lfmath::DIFF_LATE_1A);
}
inline void run2x2(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const size_t W = (size_t)heads * D;
  const int sms = tokDeviceSms();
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
  p.n = n; p.heads = heads; p.rows = (int)rows; p.scale = scale; p.e8 = TOK90_E8; p.halfEpi = tokH2EpiOn(); p.s192D = (p.e8 == 0.f && !fp8TriHopper() && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? ([] { static const int d = getenv("AF3_TOK_S192_D") ? atoi(getenv("AF3_TOK_S192_D")) : 10; return (d == 12) ? 12.f : ((d == 18 || d == 0) ? 18.f : 10.f); })() : 18.f; TOK90_RAN = true;
  {
    static const bool biasPre16 = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE"))) &&
                                  !(getenv("AF3_TOK_BPRE16") && !atoi(getenv("AF3_TOK_BPRE16")));
    p.biasPre = biasPre16 && TOK90_BIASPRE;
  }
  const int QT = (n + BQ - 1) / BQ, QGN2 = (QT + 1) / 2, QGN4 = (QT + 3) / 4;
  const int origItems = heads * (2 * QGN2 + QGN4);
  const int last = (n - 1) % BK + 1;
#ifdef LF_EF2_BUILD
  const bool usePvHacc = false;
#else
  const bool usePvHacc = tokPvHaccEnv() && n <= tokMaxN() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
  if (usePvHacc) fl90::PV_HACC_USED = true;
#ifdef LF_EF2_BUILD
  const bool useTokApprox = false;
  const int tokApMode = 0;
#else
  const bool useTokApprox = tok192aEnv() && usePvHacc && lfmath::allowApprox() && !fl90::PV_HACC_OFF;
  const int tokApMode = !useTokApprox ? 0 : (TOK90_V256 ? 2 : 1);
#endif
  // Gemini PV8T consumer for Fable's AF3_QKVG8=3 e4m3 V^T (6wg NST=4 for QT<22 & rem6 in {0,1,4}, 5wg QTeven elsewhere / QT>=22)
  if (TOK90_VT8 && useTokApprox && vt8Takes(n, (int)rows, heads)) {
    const int nT64 = (n + BK - 1) / BK;
    VtParams pv{};
    static_cast<Params&>(pv) = p;
    pv.mvt = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_VT8,
                     { 128ull, (uint64_t)nT64 * 24ull, (uint64_t)(rows * (size_t)heads) },
                     { 128ull, (uint64_t)nT64 * (uint64_t)VT_RAW },
                     { 128u, 24u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
    pv.vtScale = TOK90_VT8_SCALE;
    pv.pv8Shift = tokPv8Shift();
    {   // (#519: only tok90_5s3q_pv8tK reads it among the VT8 kernels this branch launches)
      static const bool biasPre5 = !(getenv("AF3_TOK_BPRE") && !atoi(getenv("AF3_TOK_BPRE"))) &&
                                   !(getenv("AF3_TOK_BPRE5") && !atoi(getenv("AF3_TOK_BPRE5")));
      pv.biasPre = biasPre5 && TOK90_BIASPRE;
    }
    TOK90_VT8_RAN = true;
    const bool useQk8 = (TOK90_QK8 != nullptr);
    if (useQk8) {
      pv.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_QK8,
                        { 2048ull, (uint64_t)n, rows },
                        { 2048ull, (uint64_t)n * 2048ull },
                        { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokKvL2p(n));
      TOK90_QK8_RAN = true;
    }
    const bool canB8 = useQk8 && pv.e8 > 0.f && TOK90_BIAS8 != nullptr
                       && TOK90_BIAS8_STRIDE >= stride && (TOK90_BIAS8_STRIDE & 63) == 0
                       && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
    const bool usePv8E5 = tokPv8E5On() && (pv.pv8Shift == 9.f)
                          && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
    const bool canG8 = canB8 && TOK90_G8 != nullptr && tokG8Env() && tokH2EpiOn();
    auto setB8Map = [&]() {
      const uint64_t s8 = (uint64_t)TOK90_BIAS8_STRIDE;
      pv.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8,
                      { s8, (uint64_t)n, (uint64_t)heads },
                      { s8, (uint64_t)n * s8 },
                      { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n));
    };
    auto setG8Map = [&]() {
      pv.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_G8,
                      { (uint64_t)W, (uint64_t)n, rows },
                      { (uint64_t)W, (uint64_t)n * (uint64_t)W },
                      { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      pv.g8 = 1;
      TOK90_G8_RAN = true;
    };
    static const int tokQt11_7wg = getenv("AF3_TOK_QT11_7WG") ? atoi(getenv("AF3_TOK_QT11_7WG")) : 1;
    if ((QT == 10 || tok7wgExtTakes(n, (int)rows, heads) || (QT == 11 && tokQt11_7wg > 0 && rows == 5 && heads == 16 && useQk8 && canB8 && pv.e8 > 0.f)) && sms >= 128 && tok7wg600Env() && vt8_7wgOn() && (!useQk8 || pv.e8 > 0.f)) {
      if (canB8) { setB8Map(); if (canG8) setG8Map(); }
      auto tokSpAllocMask = [&](const half* bKey, int nLen, int nHeads, cudaStreamCaptureStatus cap) -> uint32_t* {
        struct SpEnt { const half* k; int n; uint32_t* v; };
        static LF_TLS std::vector<SpEnt> ents;
        static LF_TLS bool hooked = false;
        if (!hooked) {
          hooked = true;
          FORGET_HOOKS.push_back([] {
            for (auto& e : ents) cudaFree(e.v);
            ents.clear();
          });
        }
        for (const auto& e : ents) if (e.k == bKey && e.n == nLen) return e.v;
        if (cap != cudaStreamCaptureStatusNone) return nullptr;
        uint32_t* m = nullptr;
        if (cudaMalloc(&m, (size_t)nHeads * 32u * sizeof(uint32_t)) != cudaSuccess) return nullptr;
        ents.push_back({ bKey, nLen, m });
        return m;
      };
      const int tokSpEnv7v = tokSpEnvVal();
      static const int tokSpMinN7v = getenv("AF3_TOK_SP_MINN") ? atoi(getenv("AF3_TOK_SP_MINN")) : 705;
      static const float tokSpTau7v = getenv("AF3_TOK_SP_TAU") ? (float)atof(getenv("AF3_TOK_SP_TAU")) : tokSpTauDefault();
      static const int tokSpDiag7v = getenv("AF3_TOK_SP_DIAG") ? atoi(getenv("AF3_TOK_SP_DIAG")) : 1;
      static const int tokSpMinK7v = std::max(3, getenv("AF3_TOK_SP_MINK") ? atoi(getenv("AF3_TOK_SP_MINK")) : 4);
      auto go7v = [&](auto e8Tag, auto lwTag, auto qk8Tag, auto e5Tag) {
        if constexpr (decltype(qk8Tag)::value && (decltype(lwTag)::value >= 100)) {
          if (tokSpEnv7v > 0 && tokSpStepOn() && n >= tokSpMinN7v && QT <= 32 && tokSpBlkOn()) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(STREAM, &cap);
            uint32_t* mask = tokSpAllocMask(bias, n, heads, cap);
            if (mask) {
              auto kernelSp = tok90_7wg600_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(qk8Tag)::value, decltype(e5Tag)::value, true>;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernelSp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay7WgVT::BYTES)); readySp = true; }
              bool builtMask = false;
              if (cap == cudaStreamCaptureStatusNone) {
                VtParams mp = pv;
                mp.qkvg = bias;
                mp.qBias = reinterpret_cast<const float*>(TOK90_QK8);
                mp.out = reinterpret_cast<half*>(mask);
                mp.perH = stride;
                mp.scale = tokSpTau7v;
                mp.c6 = tokSpDiag7v;
                mp.rem = tokSpMinK7v;
                { static const int spmOpt = tokSpMaskOptEnv(); if (spmOpt == 4) tok90_spMaskOptK<4><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(mp, tokSpOpt4Flags(0)); else if (spmOpt == 1) tok90_spMaskOptK<1><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(mp, 0); else if (spmOpt == 3) tok90_spMaskOptK<3><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(mp, 0); else tok90_spMaskK<<<dim3((unsigned)(heads * QT)), dim3(32), 2048, STREAM>>>(mp, 0); }
                builtMask = true;
              }
              pv.qkvg = reinterpret_cast<const half*>(mask);
              if (builtMask) {
                kernelSp<<<dim3(128u), dim3(Lay7WgVT::THREADS), (size_t)Lay7WgVT::BYTES, STREAM>>>(pv);
              } else {
                pdlLaunch(kernelSp, dim3(128u), dim3(Lay7WgVT::THREADS), (size_t)Lay7WgVT::BYTES, pv);
              }
              return;
            }
          }
        }
        auto kernel = tok90_7wg600_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(qk8Tag)::value, decltype(e5Tag)::value, false>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay7WgVT::BYTES)); ready = true; }
        pv.qkvg = nullptr;
        pdlLaunch(kernel, dim3(128u), dim3(Lay7WgVT::THREADS), (size_t)Lay7WgVT::BYTES, pv);
      };
      auto disp7v = [&](auto e8Tag, auto qk8Tag, auto offTag, auto e5Tag) {
        constexpr int OFF = decltype(offTag)::value;
        if (last <= 16)      go7v(e8Tag, std::integral_constant<int, OFF + 16>{}, qk8Tag, e5Tag);
        else if (last <= 32) go7v(e8Tag, std::integral_constant<int, OFF + 32>{}, qk8Tag, e5Tag);
        else if (last <= 48) go7v(e8Tag, std::integral_constant<int, OFF + 48>{}, qk8Tag, e5Tag);
        else                 go7v(e8Tag, std::integral_constant<int, OFF + 64>{}, qk8Tag, e5Tag);
      };
      if (useQk8) {
        if (canB8) {
          if (usePv8E5) disp7v(std::true_type{}, std::true_type{}, std::integral_constant<int, 100>{}, std::true_type{});
          else          disp7v(std::true_type{}, std::true_type{}, std::integral_constant<int, 100>{}, std::false_type{});
        } else          disp7v(std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{},   std::false_type{});
      } else if (pv.e8 > 0.f) disp7v(std::true_type{},  std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
      else                    disp7v(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
      return;
    }
    const int t5s3q = tok5s3qEnv(), t5s3q800 = tok5s3q800Env(), t5s3qW4 = tok5s3qW4Env(), t469 = tok469Env();
    static const int tok6wgQt1718 = getenv("AF3_TOK_6WG2Q_QT1718") ? atoi(getenv("AF3_TOK_6WG2Q_QT1718")) : 1;
    const bool use6wgQt1718 = tok6wgQt1718 > 0 && (QT == 17 || QT == 18) && sms >= 128 && canB8;
    if (t469 > 0 && t5s3q > 0 && rows == 5 && heads == 16 && ((QT == 19 && sms >= 132) || use6wgQt1718) && useQk8 && pv.e8 > 0.f) {
      pv.items = (QT == 19) ? 132 : 128;
      if (canB8) { setB8Map(); if (canG8) setG8Map(); }
      auto tokSpAllocMask62 = [&](const half* bKey, int nLen, int nHeads, cudaStreamCaptureStatus cap) -> uint32_t* {
        struct SpEnt { const half* k; int n; uint32_t* v; };
        static LF_TLS std::vector<SpEnt> ents;
        static LF_TLS bool hooked = false;
        if (!hooked) {
          hooked = true;
          FORGET_HOOKS.push_back([] {
            for (auto& e : ents) cudaFree(e.v);
            ents.clear();
          });
        }
        for (const auto& e : ents) if (e.k == bKey && e.n == nLen) return e.v;
        if (cap != cudaStreamCaptureStatusNone) return nullptr;
        uint32_t* m = nullptr;
        if (cudaMalloc(&m, (size_t)nHeads * 32u * sizeof(uint32_t)) != cudaSuccess) return nullptr;
        ents.push_back({ bKey, nLen, m });
        return m;
      };
      const int tokSpEnv62 = tokSpEnvVal();
      static const int tokSpMinN62 = getenv("AF3_TOK_SP_MINN") ? atoi(getenv("AF3_TOK_SP_MINN")) : 705;
      static const float tokSpTau62 = getenv("AF3_TOK_SP_TAU") ? (float)atof(getenv("AF3_TOK_SP_TAU")) : tokSpTauDefault();
      static const int tokSpDiag62 = getenv("AF3_TOK_SP_DIAG") ? atoi(getenv("AF3_TOK_SP_DIAG")) : 1;
      static const int tokSpMinK62 = std::max(3, getenv("AF3_TOK_SP_MINK") ? atoi(getenv("AF3_TOK_SP_MINK")) : 4);
      auto go62v = [&](auto lwTag, auto e5Tag) {
        if constexpr (decltype(lwTag)::value >= 100) {
          if (tokSpEnv62 > 0 && tokSpStepOn() && n >= tokSpMinN62 && QT <= 32 && tokSpBlkOn()) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(STREAM, &cap);
            uint32_t* mask = tokSpAllocMask62(bias, n, heads, cap);
            if (mask) {
              auto kernelSp = tok90_6wg2q_pv8tK<decltype(lwTag)::value, decltype(e5Tag)::value, true>;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernelSp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6Wg2qVT::BYTES)); readySp = true; }
              bool builtMask = false;
              if (cap == cudaStreamCaptureStatusNone) {
                VtParams mp = pv;
                mp.qkvg = bias;
                mp.qBias = reinterpret_cast<const float*>(TOK90_QK8);
                mp.out = reinterpret_cast<half*>(mask);
                mp.perH = stride;
                mp.scale = tokSpTau62;
                mp.c6 = tokSpDiag62;
                mp.rem = tokSpMinK62;
                { static const int spmOpt = tokSpMaskOptEnv(); if (spmOpt == 4) tok90_spMaskOptK<4><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(mp, tokSpOpt4Flags(0)); else if (spmOpt == 1) tok90_spMaskOptK<1><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(mp, 0); else if (spmOpt == 3) tok90_spMaskOptK<3><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(mp, 0); else tok90_spMaskK<<<dim3((unsigned)(heads * QT)), dim3(32), 2048, STREAM>>>(mp, 0); }
                builtMask = true;
              }
              pv.qkvg = reinterpret_cast<const half*>(mask);
              if (builtMask) {
                kernelSp<<<dim3((unsigned)pv.items), dim3(Lay6Wg2qVT::THREADS), (size_t)Lay6Wg2qVT::BYTES, STREAM>>>(pv);
              } else {
                pdlLaunch(kernelSp, dim3((unsigned)pv.items), dim3(Lay6Wg2qVT::THREADS), (size_t)Lay6Wg2qVT::BYTES, pv);
              }
              return;
            }
          }
        }
        auto kernel = tok90_6wg2q_pv8tK<decltype(lwTag)::value, decltype(e5Tag)::value, false>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6Wg2qVT::BYTES)); ready = true; }
        pv.qkvg = nullptr;
        pdlLaunch(kernel, dim3((unsigned)pv.items), dim3(Lay6Wg2qVT::THREADS), (size_t)Lay6Wg2qVT::BYTES, pv);
      };
      auto disp62v = [&](auto offTag, auto e5Tag) {
        constexpr int OFF = decltype(offTag)::value;
        if (last <= 16)      go62v(std::integral_constant<int, OFF + 16>{}, e5Tag);
        else if (last <= 32) go62v(std::integral_constant<int, OFF + 32>{}, e5Tag);
        else if (last <= 48) go62v(std::integral_constant<int, OFF + 48>{}, e5Tag);
        else                 go62v(std::integral_constant<int, OFF + 64>{}, e5Tag);
      };
      if (QT != 19) {
        if (usePv8E5) disp62v(std::integral_constant<int, 200>{}, std::true_type{});
        else          disp62v(std::integral_constant<int, 200>{}, std::false_type{});
      } else if (canB8) {
        if (usePv8E5) disp62v(std::integral_constant<int, 100>{}, std::true_type{});
        else          disp62v(std::integral_constant<int, 100>{}, std::false_type{});
      } else {
        disp62v(std::integral_constant<int, 0>{}, std::false_type{});
      }
      return;
    }
    const int t5s3qGen = tok5s3qGenEnv();
    const bool qtGenW4 = t5s3qGen > 0 && t5s3qW4 > 0 && (QT == 11 || QT == 12 || QT == 14 || QT == 15);
    const bool qtGen3q = t5s3qGen > 0 && (QT == 17 || QT == 18 || QT == 20 || QT == 21 || QT >= 23);
    const bool qt5s3q = (QT == 22 || QT == 16) || (t5s3q800 > 0 && QT == 13) || qtGenW4 || qtGen3q;
    const bool useW4 = (t5s3qW4 > 0 && (QT == 16 || (t5s3q800 > 0 && QT == 13))) || qtGenW4;
    const bool lw32Veto = (pv.e8 > 0.f && !useW4 && last > 16 && last <= 32) && !(tok5s3qLw32Env() && useQk8 && canB8);
    if (t5s3q > 0 && rows == 5 && heads == 16 && qt5s3q && sms >= 128 &&
        !lw32Veto && (!useQk8 || pv.e8 > 0.f)) {
      const bool pairPlan = useW4 || QT == 16 || QT == 13;
      const int nPair = pairPlan ? ((QT + 1) / 2) : ((3 - (QT % 3)) % 3);
      const int perH = pairPlan ? nPair : ((QT - 2 * nPair) / 3 + nPair);
      pv.items = heads * perH;
      if (canB8) { setB8Map(); if (canG8) setG8Map(); }
      auto tokSpAllocMask53 = [&](const half* bKey, int nLen, int nHeads, cudaStreamCaptureStatus cap) -> uint32_t* {
        struct SpEnt { const half* k; int n; uint32_t* v; };
        static LF_TLS std::vector<SpEnt> ents;
        static LF_TLS bool hooked = false;
        if (!hooked) {
          hooked = true;
          FORGET_HOOKS.push_back([] {
            for (auto& e : ents) cudaFree(e.v);
            ents.clear();
          });
        }
        for (const auto& e : ents) if (e.k == bKey && e.n == nLen) return e.v;
        if (cap != cudaStreamCaptureStatusNone) return nullptr;
        uint32_t* m = nullptr;
        if (cudaMalloc(&m, (size_t)nHeads * 32u * sizeof(uint32_t)) != cudaSuccess) return nullptr;
        ents.push_back({ bKey, nLen, m });
        return m;
      };
      const int tokSpEnv = tokSpEnvVal();
      static const int tokSpMinN = getenv("AF3_TOK_SP_MINN") ? atoi(getenv("AF3_TOK_SP_MINN")) : 705;
      static const float tokSpTau = getenv("AF3_TOK_SP_TAU") ? (float)atof(getenv("AF3_TOK_SP_TAU")) : tokSpTauDefault();
      static const int tokSpDiag = getenv("AF3_TOK_SP_DIAG") ? atoi(getenv("AF3_TOK_SP_DIAG")) : 1;
      static const int tokSpMinK = std::max(3, getenv("AF3_TOK_SP_MINK") ? atoi(getenv("AF3_TOK_SP_MINK")) : 4);
      auto go5s3 = [&](auto e8Tag, auto lwTag, auto w4Tag, auto qk8Tag, auto e5Tag) {
        constexpr bool Q8 = decltype(qk8Tag)::value;
        if constexpr (Q8 && (decltype(lwTag)::value >= 100)) {
          if (tokSpEnv > 0 && tokSpStepOn() && n >= tokSpMinN && QT <= 32 && tokSpBlkOn()) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(STREAM, &cap);
            uint32_t* mask = tokSpAllocMask53(bias, n, heads, cap);
            if (mask) {
              auto kernelSp = tok90_5s3q_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(w4Tag)::value, Q8, decltype(e5Tag)::value, true>;
              static LF_TLS bool readySp = false;
              if (!readySp) { CK(cudaFuncSetAttribute(kernelSp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s3qVT<Q8>::BYTES)); readySp = true; }
              bool builtMask = false;
              if (cap == cudaStreamCaptureStatusNone) {
                VtParams pm = pv;
                pm.qkvg = bias;
                pm.qBias = reinterpret_cast<const float*>(TOK90_QK8);
                pm.perH = stride;
                pm.out = reinterpret_cast<half*>(mask);
                pm.scale = tokSpTau;
                pm.c6 = tokSpDiag;
                pm.rem = tokSpMinK;
                { static const int spmOpt = tokSpMaskOptEnv(); if (spmOpt == 4) tok90_spMaskOptK<4><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(pm, tokSpOpt4Flags(1)); else if (spmOpt == 1) tok90_spMaskOptK<1><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(pm, 1); else if (spmOpt == 3) tok90_spMaskOptK<3><<<dim3((unsigned)(heads * QT)), dim3(256), 2048, STREAM>>>(pm, 1); else tok90_spMaskK<<<dim3((unsigned)(heads * QT)), dim3(32), 2048, STREAM>>>(pm, 1); }
                builtMask = true;
              }
              pv.qkvg = reinterpret_cast<const half*>(mask);
              if (builtMask) {
                kernelSp<<<dim3((unsigned)pv.items), dim3(Lay5s3qVT<Q8>::THREADS), (size_t)Lay5s3qVT<Q8>::BYTES, STREAM>>>(pv);
              } else {
                pdlLaunch(kernelSp, dim3((unsigned)pv.items), dim3(Lay5s3qVT<Q8>::THREADS), (size_t)Lay5s3qVT<Q8>::BYTES, pv);
              }
              return;
            }
          }
        }
        auto kernel = tok90_5s3q_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(w4Tag)::value, Q8, decltype(e5Tag)::value, false>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s3qVT<Q8>::BYTES)); ready = true; }
        pv.qkvg = nullptr;
        pdlLaunch(kernel, dim3((unsigned)pv.items), dim3(Lay5s3qVT<Q8>::THREADS), (size_t)Lay5s3qVT<Q8>::BYTES, pv);
      };
      auto disp5s3 = [&](auto e8Tag, auto w4Tag, auto qk8Tag, auto offTag, auto e5Tag) {
        constexpr int OFF = decltype(offTag)::value;
        if (last <= 16)      go5s3(e8Tag, std::integral_constant<int, OFF + 16>{}, w4Tag, qk8Tag, e5Tag);
        else if (last <= 32) { if constexpr (!decltype(e8Tag)::value || decltype(w4Tag)::value || (OFF == 100 && decltype(qk8Tag)::value)) go5s3(e8Tag, std::integral_constant<int, OFF + 32>{}, w4Tag, qk8Tag, e5Tag); }
        else if (last <= 48) go5s3(e8Tag, std::integral_constant<int, OFF + 48>{}, w4Tag, qk8Tag, e5Tag);
        else                 go5s3(e8Tag, std::integral_constant<int, OFF + 64>{}, w4Tag, qk8Tag, e5Tag);
      };
      if (useQk8) {
        if (canB8) {
          if (useW4) {
            if (usePv8E5) disp5s3(std::true_type{}, std::true_type{},  std::true_type{}, std::integral_constant<int, 100>{}, std::true_type{});
            else          disp5s3(std::true_type{}, std::true_type{},  std::true_type{}, std::integral_constant<int, 100>{}, std::false_type{});
          } else {
            if (usePv8E5) disp5s3(std::true_type{}, std::false_type{}, std::true_type{}, std::integral_constant<int, 100>{}, std::true_type{});
            else          disp5s3(std::true_type{}, std::false_type{}, std::true_type{}, std::integral_constant<int, 100>{}, std::false_type{});
          }
        } else {
          if (useW4) disp5s3(std::true_type{}, std::true_type{},  std::true_type{}, std::integral_constant<int, 0>{}, std::false_type{});
          else       disp5s3(std::true_type{}, std::false_type{}, std::true_type{}, std::integral_constant<int, 0>{}, std::false_type{});
        }
      } else if (useW4) {
        if (pv.e8 > 0.f) disp5s3(std::true_type{},  std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
        else             disp5s3(std::false_type{}, std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
      } else {
        if (pv.e8 > 0.f) disp5s3(std::true_type{},  std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
        else             disp5s3(std::false_type{}, std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
      }
      return;
    }
    const int rem6 = QT % 6;
    static const int vt5Env = getenv("AF3_TOK_VT8_5WG") ? atoi(getenv("AF3_TOK_VT8_5WG")) : -1;
    const bool can6 = (rem6 == 0 || rem6 == 1 || rem6 == 4);
    const bool pick5 = (vt5Env > 0) || !can6 || (vt5Env < 0 && QT >= 22) || (useQk8 && pv.e8 <= 0.f);
    if (!pick5) {
      const int n6 = (rem6 == 1) ? ((QT - 7) / 6) : (QT / 6);
      const int c6 = 5 * n6;
      const int perH = c6 + (rem6 == 1 ? 6 : (rem6 == 4 ? 4 : 0));
      pv.items = heads * perH; pv.perH = perH; pv.c6 = c6; pv.rem = rem6;
      const unsigned gr = (unsigned)std::min(pv.items, sms);
      auto go6v = [&](auto e8Tag, auto lwTag, auto qk8Tag, auto e5Tag) {
        auto kernel = tok90_6wg_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(qk8Tag)::value, decltype(e5Tag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6WgVT::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(gr), dim3(Lay6WgVT::THREADS), (size_t)Lay6WgVT::BYTES, pv);
      };
      auto disp6v = [&](auto e8Tag, auto qk8Tag, auto e5Tag) {
        if (last <= 16)      go6v(e8Tag, std::integral_constant<int, 16>{}, qk8Tag, e5Tag);
        else if (last <= 32) go6v(e8Tag, std::integral_constant<int, 32>{}, qk8Tag, e5Tag);
        else if (last <= 48) go6v(e8Tag, std::integral_constant<int, 48>{}, qk8Tag, e5Tag);
        else                 go6v(e8Tag, std::integral_constant<int, 64>{}, qk8Tag, e5Tag);
      };
      if (useQk8) {
        if (usePv8E5) disp6v(std::true_type{},  std::true_type{},  std::true_type{});
        else          disp6v(std::true_type{},  std::true_type{},  std::false_type{});
      } else if (pv.e8 > 0.f) disp6v(std::true_type{},  std::false_type{}, std::false_type{});
      else                    disp6v(std::false_type{}, std::false_type{}, std::false_type{});
      return;
    } else {
      const int qtEven = (QT + 1) & ~1;
      pv.qtEven = qtEven; pv.items = heads * qtEven;
      const unsigned gr = (unsigned)std::min(pv.items, sms);
      auto go5v = [&](auto e8Tag, auto lwTag, auto qk8Tag, auto e5Tag) {
        auto kernel = tok90_5wg_pv8tK<decltype(e8Tag)::value, decltype(lwTag)::value, decltype(qk8Tag)::value, decltype(e5Tag)::value>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5WgVT::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(gr), dim3(Lay5WgVT::THREADS), (size_t)Lay5WgVT::BYTES, pv);
      };
      auto disp5v = [&](auto e8Tag, auto qk8Tag, auto e5Tag) {
        if (last <= 16)      go5v(e8Tag, std::integral_constant<int, 16>{}, qk8Tag, e5Tag);
        else if (last <= 32) go5v(e8Tag, std::integral_constant<int, 32>{}, qk8Tag, e5Tag);
        else if (last <= 48) go5v(e8Tag, std::integral_constant<int, 48>{}, qk8Tag, e5Tag);
        else                 go5v(e8Tag, std::integral_constant<int, 64>{}, qk8Tag, e5Tag);
      };
      if (useQk8) {
        if (pv.e8 > 0.f) {
          if (usePv8E5) disp5v(std::true_type{},  std::true_type{}, std::true_type{});
          else          disp5v(std::true_type{},  std::true_type{}, std::false_type{});
        } else          disp5v(std::false_type{}, std::true_type{}, std::false_type{});
      } else {
        if (pv.e8 > 0.f) disp5v(std::true_type{},  std::false_type{}, std::false_type{});
        else             disp5v(std::false_type{}, std::false_type{}, std::false_type{});
      }
      return;
    }
  }
  const bool can16B8 = p.e8 == 0.f && !fp8TriHopper() && tokApMode == 2 && usePvHacc && tok16B8Env()
                       && TOK90_BIAS8 != nullptr && TOK90_BIAS8_STRIDE >= stride && (TOK90_BIAS8_STRIDE & 63) == 0
                       && lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  const bool can16Qg8 = can16B8 && TOK90_Q8 != nullptr && TOK90_G8 != nullptr && tokH2EpiOn();
  auto set16B8Map = [&](Params& dst) {
    const uint64_t s8 = (uint64_t)TOK90_BIAS8_STRIDE;
    dst.mb = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_BIAS8,
                     { s8, (uint64_t)n, (uint64_t)heads },
                     { s8, (uint64_t)n * s8 },
                     { 64u, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_64B, tokBL2p(n));
  };
  static const bool tok7wg600 = !(getenv("AF3_TOK_7WG_600") && !atoi(getenv("AF3_TOK_7WG_600")));
  if (tok7wg600 && rows == 5 && heads == 16 && (QT == 10 || tok7wgExtTakes(n, (int)rows, heads)) && sms >= 128) {
    R2TailParams p7{};
    static_cast<Params&>(p7) = p;
    p7.items = 128; p7.qkvg = qkvg;
    p7.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    auto launch7 = [&](auto e8Tag, auto haccTag, auto apxTag, auto b8Tag) {
      constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value, B8 = decltype(b8Tag)::value;
      constexpr int AP = decltype(apxTag)::value;
      auto go7 = [&](auto lwTag) {
        constexpr int LW = decltype(lwTag)::value;
        auto kernel = tok90_7wg600K<E8, LW, HA, AP, true, B8>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay7Wg::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(128u), dim3(Lay7Wg::THREADS), (size_t)Lay7Wg::BYTES, p7);
      };
      if (last <= 16)      go7(std::integral_constant<int, 16>{});
      else if (last <= 32) go7(std::integral_constant<int, 32>{});
      else if (last <= 48) go7(std::integral_constant<int, 48>{});
      else                 go7(std::integral_constant<int, 64>{});
    };
    auto disp7 = [&](auto e8Tag) {
      if (tokApMode == 2)      launch7(e8Tag, std::true_type{}, std::integral_constant<int, 2>{}, std::false_type{});
      else if (tokApMode == 1) launch7(e8Tag, std::true_type{}, std::integral_constant<int, 1>{}, std::false_type{});
      else if (usePvHacc)      launch7(e8Tag, std::true_type{}, std::integral_constant<int, 0>{}, std::false_type{});
      else                     launch7(e8Tag, std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
    };
    if (can16B8) {
      set16B8Map(p7);
      p7.e8 = (float)(dTrim16(8) | (dTrim16(16) << 4));
      launch7(std::false_type{}, std::true_type{}, std::integral_constant<int, 2>{}, std::true_type{});
    } else if (p7.e8 > 0.f) disp7(std::true_type{});
    else disp7(std::false_type{});
    return;
  }
  static const int tok5s2qEnv = getenv("AF3_TOK_5S2Q") ? atoi(getenv("AF3_TOK_5S2Q")) : 1;
  static const int tok5s2q800 = getenv("AF3_TOK_5S2Q_800") ? atoi(getenv("AF3_TOK_5S2Q_800")) : 2;
  // (#823 + #925b: 16a2 5s2q covers QT==14/15 at all tails after #925 LW64 overlap; QT 11/12 use C468 AP_MODE=5 above)
  static const int tok5s2qGen = getenv("AF3_TOK_5S2Q_GEN") ? atoi(getenv("AF3_TOK_5S2Q_GEN")) : 1;
  const bool qt5s2qGen = tok5s2qGen > 0 && p.e8 == 0.f && tokApMode == 2 &&
                         (QT == 14 || QT == 15 || ((QT == 11 || QT == 12) && last <= 48));
  static const int tok468Env = getenv("AF3_TOK_468") ? atoi(getenv("AF3_TOK_468")) : 1;
  static const int tok468Qt1112 = getenv("AF3_TOK_468_QT1112") ? atoi(getenv("AF3_TOK_468_QT1112")) : 1;
  static const bool tok5s2qPolB = !(getenv("AF3_TOK_5S2Q_POLB") && !atoi(getenv("AF3_TOK_5S2Q_POLB")));
  if (tok468Env > 0 && tok468Qt1112 > 0 && tok5s2qEnv > 0 && rows == 5 && heads == 16 && (QT == 11 || QT == 12) && sms >= 128 && tokApMode == 2 && p.e8 == 0.f && usePvHacc) {
    p.items = 128;
    p.rem = tok5s2qPolB ? 1 : 0;
    p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
    auto go468b = [&](auto lwTag, auto b8Tag) {
      constexpr bool B8 = decltype(b8Tag)::value;
      using L = std::conditional_t<B8, Lay5s2qB8, Lay5s2q>;
      auto kernel = tok90_5s2qK<false, decltype(lwTag)::value, true, 5, B8>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3(128u), dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    auto disp468b = [&](auto b8Tag) {
      if (last <= 16)      go468b(std::integral_constant<int, 16>{}, b8Tag);
      else if (last <= 32) go468b(std::integral_constant<int, 32>{}, b8Tag);
      else if (last <= 48) go468b(std::integral_constant<int, 48>{}, b8Tag);
      else                 go468b(std::integral_constant<int, 64>{}, b8Tag);
    };
    if (can16Qg8) {
      ParamsQg8 pq{};
      static_cast<Params&>(pq) = p;
      set16B8Map(pq);
      const uint64_t w8 = (uint64_t)heads * D;
      pq.mq8 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_Q8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      pq.mg  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_G8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      pq.e8 = (float)(dTrim16(8) | (dTrim16(16) << 4));   // (#1131)
      TOK90_Q8_RAN = true; TOK90_G8_RAN = true;
      auto go468bQg = [&](auto lwTag) {
        auto kernel = tok90_5s2qK<false, decltype(lwTag)::value, true, 5, true, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s2qB8::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(128u), dim3(Lay5s2qB8::THREADS), (size_t)Lay5s2qB8::BYTES, pq);
      };
      if (last <= 16)      go468bQg(std::integral_constant<int, 16>{});
      else if (last <= 32) go468bQg(std::integral_constant<int, 32>{});
      else if (last <= 48) go468bQg(std::integral_constant<int, 48>{});
      else                 go468bQg(std::integral_constant<int, 64>{});
    } else if (can16B8) { set16B8Map(p); disp468b(std::true_type{}); }
    else         disp468b(std::false_type{});
    return;
  }
  const bool use5s2q = tok5s2qEnv > 0 && rows == 5 && heads == 16 && sms >= 128 && usePvHacc &&
                       (tokApMode == 2 || tokApMode == 0) &&
                       (QT == 16 || (tok5s2q800 > 0 && QT == 13 && (tokApMode == 0 || tok5s2q800 >= 2)) || qt5s2qGen);
  if (use5s2q) {
    p.rem = (tok5s2qPolB && p.e8 == 0.f && tokApMode == 2) ? 1 : 0;
    if (tok468Env > 0 && QT == 13 && sms >= 132 && tokApMode == 2 && p.e8 == 0.f) {
      p.items = 132;
      p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      auto go468 = [&](auto lwTag, auto b8Tag) {
        constexpr bool B8 = decltype(b8Tag)::value;
        using L = std::conditional_t<B8, Lay5s2qB8, Lay5s2q>;
        auto kernel = tok90_5s2qK<false, decltype(lwTag)::value, true, 4, B8>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(132u), dim3(L::THREADS), (size_t)L::BYTES, p);
      };
      auto disp468 = [&](auto b8Tag) {
        if (last <= 16)      go468(std::integral_constant<int, 16>{}, b8Tag);
        else if (last <= 32) go468(std::integral_constant<int, 32>{}, b8Tag);
        else if (last <= 48) go468(std::integral_constant<int, 48>{}, b8Tag);
        else                 go468(std::integral_constant<int, 64>{}, b8Tag);
      };
      if (can16Qg8) {
        ParamsQg8 pq{};
        static_cast<Params&>(pq) = p;
        set16B8Map(pq);
        const uint64_t w8 = (uint64_t)heads * D;
        pq.mq8 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_Q8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
        pq.mg  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_G8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
        pq.e8 = (float)(dTrim16(8) | (dTrim16(16) << 4));   // (#1131)
        TOK90_Q8_RAN = true; TOK90_G8_RAN = true;
        auto go468Qg = [&](auto lwTag) {
          auto kernel = tok90_5s2qK<false, decltype(lwTag)::value, true, 4, true, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s2qB8::BYTES)); ready = true; }
          pdlLaunch(kernel, dim3(132u), dim3(Lay5s2qB8::THREADS), (size_t)Lay5s2qB8::BYTES, pq);
        };
        if (last <= 16)      go468Qg(std::integral_constant<int, 16>{});
        else if (last <= 32) go468Qg(std::integral_constant<int, 32>{});
        else if (last <= 48) go468Qg(std::integral_constant<int, 48>{});
        else                 go468Qg(std::integral_constant<int, 64>{});
      } else if (can16B8) { set16B8Map(p); disp468(std::true_type{}); }
      else         disp468(std::false_type{});
      return;
    }
    const int qPairs = (QT + 1) / 2;
    p.items = heads * qPairs;
    p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
    auto launch5s2 = [&](auto e8Tag, auto apTag, auto b8Tag) {
      constexpr bool B8 = decltype(b8Tag)::value;
      using L = std::conditional_t<B8, Lay5s2qB8, Lay5s2q>;
      auto go = [&](auto lwTag) {
        auto kernel = tok90_5s2qK<decltype(e8Tag)::value, decltype(lwTag)::value, true, decltype(apTag)::value, B8>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3((unsigned)p.items), dim3(L::THREADS), (size_t)L::BYTES, p);
      };
      if (last <= 16)      go(std::integral_constant<int, 16>{});
      else if (last <= 32) go(std::integral_constant<int, 32>{});
      else if (last <= 48) go(std::integral_constant<int, 48>{});
      else                 go(std::integral_constant<int, 64>{});
    };
    if (can16Qg8) {
      ParamsQg8 pq{};
      static_cast<Params&>(pq) = p;
      set16B8Map(pq);
      const uint64_t w8 = (uint64_t)heads * D;
      pq.mq8 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_Q8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 5u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      pq.mg  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_G8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 5u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      pq.e8 = (float)(dTrim16(8) | (dTrim16(16) << 4));   // (#1131)
      TOK90_Q8_RAN = true; TOK90_G8_RAN = true;
      auto go5s2Qg = [&](auto lwTag) {
        auto kernel = tok90_5s2qK<false, decltype(lwTag)::value, true, 2, true, true>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5s2qB8::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3((unsigned)pq.items), dim3(Lay5s2qB8::THREADS), (size_t)Lay5s2qB8::BYTES, pq);
      };
      if (last <= 16)      go5s2Qg(std::integral_constant<int, 16>{});
      else if (last <= 32) go5s2Qg(std::integral_constant<int, 32>{});
      else if (last <= 48) go5s2Qg(std::integral_constant<int, 48>{});
      else                 go5s2Qg(std::integral_constant<int, 64>{});
    } else if (can16B8) {
      set16B8Map(p);
      launch5s2(std::false_type{}, std::integral_constant<int, 2>{}, std::true_type{});
    } else if (p.e8 > 0.f) {
      if (tokApMode == 2) launch5s2(std::true_type{}, std::integral_constant<int, 2>{}, std::false_type{});
      else                launch5s2(std::true_type{}, std::integral_constant<int, 0>{}, std::false_type{});
    } else {
      if (tokApMode == 2) launch5s2(std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
      else                launch5s2(std::false_type{}, std::integral_constant<int, 0>{}, std::false_type{});
    }
    return;
  }
  static const int tok5s3q16Env = getenv("AF3_TOK_5S3Q") ? atoi(getenv("AF3_TOK_5S3Q")) : 1;
  static const int tok469_16Env = getenv("AF3_TOK_469") ? atoi(getenv("AF3_TOK_469")) : 1;
  const bool use6wg2q16 = (QT == 19 && sms >= 132) || (tok6wg2q16ExtTakes(QT) && sms >= 128);
  if (tok469_16Env > 0 && tok5s3q16Env > 0 && rows == 5 && heads == 16 && use6wg2q16 && usePvHacc && tokApMode == 2 && p.e8 == 0.f) {
    Params6Wg2q p62{};
    static_cast<Params&>(p62) = p;
    p62.items = (QT == 19) ? 132 : 128;
    p62.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    p62.mq1  = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    auto go62 = [&](auto lwTag, auto b8Tag, auto qg8Tag) {
      constexpr bool B8 = decltype(b8Tag)::value, QG8 = decltype(qg8Tag)::value;
      using L = std::conditional_t<B8, Lay6Wg2qB8, Lay6Wg2q>;
      auto kernel = tok90_6wg2qK<decltype(lwTag)::value, B8, QG8>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3((unsigned)p62.items), dim3(L::THREADS), (size_t)L::BYTES, p62);
    };
    auto disp62 = [&](auto b8Tag, auto qg8Tag) {
      if (last <= 16)      go62(std::integral_constant<int, 16>{}, b8Tag, qg8Tag);
      else if (last <= 32) go62(std::integral_constant<int, 32>{}, b8Tag, qg8Tag);
      else if (last <= 48) go62(std::integral_constant<int, 48>{}, b8Tag, qg8Tag);
      else                 go62(std::integral_constant<int, 64>{}, b8Tag, qg8Tag);
    };
    const bool allowB8_62 = (QT == 19) || tok6wg2q16ExtUseB8(QT);
    if (allowB8_62 && can16Qg8) {
      set16B8Map(p62);
      const uint64_t w8 = (uint64_t)heads * D;
      p62.mq = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_Q8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      p62.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_G8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 1u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      p62.e8 = (float)(dTrim16(8) | (dTrim16(16) << 4));   // (#1131)
      TOK90_Q8_RAN = true; TOK90_G8_RAN = true;
      disp62(std::true_type{}, std::true_type{});
    } else if (allowB8_62 && can16B8) { set16B8Map(p62); disp62(std::true_type{}, std::false_type{}); }
    else         disp62(std::false_type{}, std::false_type{});
    return;
  }
  static const bool tok5s3q16Gen = !(getenv("AF3_TOK_5S3Q16_GEN") && !atoi(getenv("AF3_TOK_5S3Q16_GEN")));
  if (tok5s3q16Env > 0 && rows == 5 && heads == 16 && QT >= 20 && n <= tokMaxN() && (last > 48 || tok5s3q16Gen) && sms >= 128 && usePvHacc && tokApMode == 2 && p.e8 == 0.f) {
    const int nPair = (3 - (QT % 3)) % 3, perH = (QT - 2 * nPair) / 3 + nPair;
    p.items = heads * perH;
    p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    p.mq   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 16, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_32B,  tokKvL2p(n));
    p.mg   = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { (uint32_t)D, 64, 5 }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
    auto go5s3_16 = [&](auto lwTag, auto b8Tag, auto qg8Tag) {
      constexpr bool B8 = decltype(b8Tag)::value, QG8 = decltype(qg8Tag)::value;
      using L = std::conditional_t<B8, Lay5s3qB8, Lay5s3q>;
      auto kernel = tok90_5s3qK<false, decltype(lwTag)::value, true, 2, B8, QG8>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3((unsigned)p.items), dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    auto disp5s3_16 = [&](auto b8Tag, auto qg8Tag) {
      if (last <= 16)      go5s3_16(std::integral_constant<int, 16>{}, b8Tag, qg8Tag);
      else if (last <= 32) go5s3_16(std::integral_constant<int, 32>{}, b8Tag, qg8Tag);
      else if (last <= 48) go5s3_16(std::integral_constant<int, 48>{}, b8Tag, qg8Tag);
      else                 go5s3_16(std::integral_constant<int, 64>{}, b8Tag, qg8Tag);
    };
    if (can16Qg8) {
      set16B8Map(p);
      const uint64_t w8 = (uint64_t)heads * D;
      p.mq = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_Q8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 5u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      p.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_UINT8, TOK90_G8, { w8, (uint64_t)n, (uint64_t)rows }, { w8, (uint64_t)n * w8 }, { (uint32_t)D, 64u, 5u }, CU_TENSOR_MAP_SWIZZLE_NONE, tokKvL2p(n));
      p.e8 = (float)(dTrim16(8) | (dTrim16(16) << 4));   // (#1131)
      TOK90_Q8_RAN = true; TOK90_G8_RAN = true;
      disp5s3_16(std::true_type{}, std::true_type{});
    } else if (can16B8) { set16B8Map(p); disp5s3_16(std::true_type{}, std::false_type{}); }
    else         disp5s3_16(std::false_type{}, std::false_type{});
    return;
  }
  static const bool tok5wg = !(getenv("AF3_TOK_5WG") && !atoi(getenv("AF3_TOK_5WG"))); // 0=off; auto-fires when 5-WG drops a wave (1000: 3->2, 1400: 4->3 on 132 SMs)
  const int items5 = heads * QT;
  const bool use5wg = tok5wg && rows == 5 && (QT & 1) == 0 && QT >= 10 && ((items5 + sms - 1) / sms < (origItems + sms - 1) / sms);
  static const bool tokPack = !(getenv("AF3_TOK_2X2_PACK") && !atoi(getenv("AF3_TOK_2X2_PACK")));
  const int QGP = QT / 2;
  const bool has2H = (QT & 3) == 1;
  const int QGQ = has2H ? (QT / 4) : QGN4;
  const int nReg = heads * (2 * QGP + QGQ);
  const int packedItems = nReg + heads + (has2H ? (heads / 2) : 0);
  const bool usePack = tokPack && rows == 5 && (QT & 1) == 1 && (heads & 1) == 0 && QT >= 5 &&
                       ((packedItems + sms - 1) / sms < (origItems + sms - 1) / sms);
  static const int tok6wg = getenv("AF3_TOK_6WG") ? atoi(getenv("AF3_TOK_6WG")) : 2; // 0=off, 1=all eligible (QT>=10, rem in {0,1,4}), 2=wave-drop vs C99 (5WG/pack/orig)
  static const bool tok6wg17 = !(getenv("AF3_TOK_6WG_17") && !atoi(getenv("AF3_TOK_6WG_17"))); // (Danialgharaie: QT=17->18 & QT=21->22 6WG wave drop, 16a2/16a1, byte-identical)
  const bool pad17 = tok6wg17 && QT == 17 && heads == 16 && usePvHacc && tokApMode == 2 && p.e8 == 0.f;
  const bool pad21 = tok6wg17 && QT == 21 && heads == 16 && sms >= 128 && last <= 48 && usePvHacc && tokApMode == 2 && p.e8 == 0.f;
  const int assigned = QT + (int)(pad17 || pad21);
  const int rem6 = assigned % 6;
  if (tok6wg > 0 && rows == 5 && QT >= 10 && (rem6 == 0 || rem6 == 1 || rem6 == 4)) {
    const int n6 = (rem6 == 1) ? ((assigned - 7) / 6) : (assigned / 6);
    const int c6 = 5 * n6;
    const int perH = c6 + (rem6 == 1 ? 6 : (rem6 == 4 ? 4 : 0));
    const int items6 = heads * perH;
    int oldRounds = (origItems + sms - 1) / sms;
    if (use5wg)  oldRounds = std::min(oldRounds, (items5 + sms - 1) / sms);
    if (usePack) oldRounds = std::min(oldRounds, (packedItems + sms - 1) / sms);
    const bool dropWave = (items6 + sms - 1) / sms < oldRounds;
    if (tok6wg == 1 || dropWave) {
      SixWgParams p6{};
      static_cast<Params&>(p6) = p;
      p6.items = items6; p6.qkvg = qkvg; p6.perH = perH; p6.c6 = c6; p6.rem = rem6;
      p6.mg = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
      const unsigned grid6 = (unsigned)std::min(p6.items, sms);
      auto launch6 = [&](auto e8Tag, auto haccTag, auto apxTag) {
        constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value;
        constexpr int AP = decltype(apxTag)::value;
        auto go6 = [&](auto lwTag) {
          constexpr int LW = decltype(lwTag)::value;
          auto kernel = tok90_6wgK<E8, LW, HA, HA, AP, true>;
          static LF_TLS bool ready = false;
          if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay6Wg::BYTES)); ready = true; }
          pdlLaunch(kernel, dim3(grid6), dim3(Lay6Wg::THREADS), (size_t)Lay6Wg::BYTES, p6);
        };
        if (last <= 16)      go6(std::integral_constant<int, 16>{});
        else if (last <= 32) go6(std::integral_constant<int, 32>{});
        else if (last <= 48) go6(std::integral_constant<int, 48>{});
        else                 go6(std::integral_constant<int, 64>{});
      };
      auto disp6 = [&](auto e8Tag) {
        if (tokApMode == 2)      launch6(e8Tag, std::true_type{}, std::integral_constant<int, 2>{});
        else if (tokApMode == 1) launch6(e8Tag, std::true_type{}, std::integral_constant<int, 1>{});
        else if (usePvHacc)      launch6(e8Tag, std::true_type{}, std::integral_constant<int, 0>{});
        else                     launch6(e8Tag, std::false_type{}, std::integral_constant<int, 0>{});
      };
      if (p6.e8 > 0.f) disp6(std::true_type{});
      else disp6(std::false_type{});
      return;
    }
  }
  if (use5wg) {
    p.items = items5;
    p.mq32 = tokMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, qkvg, dims, strides, { 48, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B, tokKvL2p(n));
    const unsigned grid5 = (unsigned)std::min(p.items, sms);
    auto launch5 = [&](auto e8Tag, auto haccTag, auto apxTag) {
      constexpr bool E8 = decltype(e8Tag)::value, HA = decltype(haccTag)::value;
      constexpr int AP = decltype(apxTag)::value;
      auto go5 = [&](auto lwTag) {
        constexpr int LW = decltype(lwTag)::value;
        auto kernel = tok90_5wgK<E8, LW, HA, AP, false>;
        static LF_TLS bool ready = false;
        if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay5Wg::BYTES)); ready = true; }
        pdlLaunch(kernel, dim3(grid5), dim3(Lay5Wg::THREADS), (size_t)Lay5Wg::BYTES, p);
      };
      if (last <= 16)      go5(std::integral_constant<int, 16>{});
      else if (last <= 32) go5(std::integral_constant<int, 32>{});
      else if (last <= 48) go5(std::integral_constant<int, 48>{});
      else                 go5(std::integral_constant<int, 64>{});
    };
    auto disp5 = [&](auto e8Tag) {
      if (tokApMode == 2)      launch5(e8Tag, std::true_type{}, std::integral_constant<int, 2>{});
      else if (tokApMode == 1) launch5(e8Tag, std::true_type{}, std::integral_constant<int, 1>{});
      else if (usePvHacc)      launch5(e8Tag, std::true_type{}, std::integral_constant<int, 0>{});
      else                     launch5(e8Tag, std::false_type{}, std::integral_constant<int, 0>{});
    };
    if (p.e8 > 0.f) disp5(std::true_type{});
    else disp5(std::false_type{});
    return;
  }
  p.pack = usePack;
  p.items = p.pack ? packedItems : origItems;
  const unsigned grid = (unsigned)std::min(p.items, sms);
  p.packFirst = p.pack ? (nReg % (int)grid) : 0;
  const int tok2x2Pipe = tok2x2PipeEnv(); // 0=off, 1=pipe, 2=pipe+erel
  auto launch = [&](auto e8Tag) {
    constexpr bool E8 = decltype(e8Tag)::value;
    auto go = [&](auto lwTag, auto pipeTag, auto erelTag, auto haccTag, auto apxTag) {
      constexpr int LW = decltype(lwTag)::value;
      constexpr bool PP = decltype(pipeTag)::value, ER = decltype(erelTag)::value, HA = decltype(haccTag)::value;
      constexpr int AP = decltype(apxTag)::value;
      using L = Lay2x2<PP>;
      auto kernel = tok90_2x2K<E8, LW, true, true, PP, ER, HA, AP>;
      static LF_TLS bool ready = false;
      if (!ready) { CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES)); ready = true; }
      pdlLaunch(kernel, dim3(grid), dim3(L::THREADS), (size_t)L::BYTES, p);
    };
    auto goPipe = [&](auto lwTag) {
      if (tokApMode == 2 && tok2x2Pipe >= 1) go(lwTag, std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 2>{});
      else if (tokApMode == 1 && tok2x2Pipe >= 1) go(lwTag, std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{});
      else if (usePvHacc && tok2x2Pipe >= 1) go(lwTag, std::true_type{}, std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{});
      else if (tok2x2Pipe >= 2) go(lwTag, std::true_type{}, std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{});
      else if (tok2x2Pipe == 1) go(lwTag, std::true_type{}, std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
      else go(lwTag, std::false_type{}, std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{});
    };
    if (last <= 16)      goPipe(std::integral_constant<int, 16>{});
    else if (last <= 32) goPipe(std::integral_constant<int, 32>{});
    else if (last <= 48) goPipe(std::integral_constant<int, 48>{});
    else                 goPipe(std::integral_constant<int, 64>{});
  };
  if (p.e8 > 0.f) launch(std::true_type{});
  else launch(std::false_type{});
}

template <bool QKV = false>
inline void run(const half* qkvg, const half* bias, int stride, half* out, int n, int heads, size_t rows, float scale, const float* qBias) {
  const int sms = tokDeviceSms();
  const bool tokR2 = tokR2Env();
  if constexpr (!QKV) {
    if (tokUse2x2(n, heads, rows, sms))
      return run2x2(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
  // Five samples at 16 heads give 80 items per query tile. With R=2, MB=2,
  // two query warpgroups share K+V TMA tiles (halving K/V L2 traffic), and
  // OOB tail warpgroups skip all TMAs and exit early.
  if (sms >= 114 && rows == 5 && heads == 16) {
    if constexpr (!QKV) {
      if (tokR3Env() && sms >= 132 && n >= 513 && n <= 528)
        return runR3OneWave<9>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      if (tokUseR3_400(n, heads, rows, sms))
        return runR3OneWave<7>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      if (!TOK90_QK8 && !TOK90_VT8 && tokUseR3Full(n, heads, rows, sms))
        return runR3Full(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      if (tokUseR4_200(n, heads, rows, sms))
        return runR4OneWave(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      if (tokR2 && n >= 193 && n <= 576) {
        const int items = ((n + BQ - 1) / BQ + 1) / 2 * heads * (int)rows;
        if (items <= sms * 2) return runR2Single<2, false>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
        if (TOK90_E8 > 0.f)   return runR2Single<2, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
        return runR2Single<3, true>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
      }
    }
    if (n >= 193 && n <= 384) return runR<1, 2, 4, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
    if (n >= 513 && n <= 576) return runR<1, 3, 3, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  }
  if (n <= 1024 && rows * heads * ((n + BQ - 1) / BQ) <= (size_t)4 * sms) runR<1, 4, 2, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
  else runR<2, 4, 1, QKV>(qkvg, bias, stride, out, n, heads, rows, scale, qBias);
}
// tok90 beats flashGridHalf at every tested shape on both GH200 and H100 PCIe (test_tok90 with run's <2,3,1>:
// on H100 PCIe 1,024x5 122.7 vs 164.6 us, 1,024x8 180.7 vs 260.6, 1,664x5 329.9 vs 414.0, 2,048x5 470.7 vs 605.5;
// hopper-sync's slower H100 numbers matched test_tok90's <1,3,1> default, which run() never dispatches)
inline bool use(int n, size_t rows) {
  static const bool on = hopperKernels();
  return on && n >= 64 && rows * n < ((size_t)1 << 24);
}
}  // namespace tk90
