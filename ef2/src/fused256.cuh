// ESMFold2's launchers for the 256-channel fused kernels (af3/src/fused256.cuh, shared with the AF3
// lineage's 256-channel models)
#pragma once
#include "fast.cuh"
#include "../../af3/src/fused256.cuh"
#include "trii8.cuh"

// ---------------------------------------------------------------- launchers
// The fused 256-channel kernels from 80 tokens - from 60 where their small-pair forms in warp sets (triInSK, triOutWK,
// transitionUpSK below: 64-row blocks, one an SM) take every length from 60 to 79: an A100 (smallSetsCard), whose
// 108 SMs hold them. Measured on the A100: the fused trunk against the unfused one, warm, at 40 / 48 / 56 / 64 tokens
// 19.9 / 20.2 / 20.5 / 21.5 ms against 13.4 / 15.9 / 19.1 / 22.7. Below 100 SMs (an L4's 58, a T4) the fused kernels'
// ordinary forms run there, which lose to the unfused ones below 80 - and the threshold also decides EF2_Z16 (the
// trunk's pair held bf16), so a card that does not gain keeps its precision as well.
inline int fused256MinTokens();
// their shared memory: 66-80 KB a block, beyond a T4's 64 KB - which takes the T4 forms below instead
constexpr size_t TRI_IN256_SMEM = (size_t)128 * (256 + 8) * 2, TRI_OUT256_SMEM = (size_t)256 * 65 * 4 + 2 * 64 * 4,
                 TRANS_UP256_SMEM = transitionUpSmem<256, 8>();
inline bool fused256Big() { return fitsSmem(std::max({TRI_IN256_SMEM, TRI_OUT256_SMEM, TRANS_UP256_SMEM})); }
// ...or their T4 forms (af3's rounds: the input kernel and the transition at 16 warps, their rows normed
// 32 at a time; the output kernel's bf16 tile), byte-identical to the above
constexpr size_t TRI_IN256_T4 = triIn256Smem<half>(256, 16, 8), TRANS_UP256_T4 = transitionUpSmem<256, 16, 16, 8>(),
                 TRI_OUT256_T4 = std::max(triangleOutSmem<256, 4, __nv_bfloat16, 16, __nv_bfloat16>(),
                                          triangleOutSmem<256, 4, __nv_bfloat16, 16, float>());
inline bool fused256Fits() { return fused256Big() || fitsSmem(std::max({TRI_IN256_T4, TRANS_UP256_T4, TRI_OUT256_T4})); }
template <int WARPS>
void transitionUp(const float* x, const float* sc, const float* of, const half* W1, half* gated, size_t rows, int I) {
  constexpr int C = 256, R = 16 * WARPS;
  size_t smem = transitionUpSmem<C, WARPS>();   // 66 KB: two blocks an SM
  static bool attr = false;
  if (!attr) { smemAttr((transitionUpK<C, WARPS>), (int)smem); attr = true; }
  transitionUpK<C, WARPS><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(x, sc, of, W1, gated, rows, I);
}
template <int WARPS, class TP, class T2 = half, int NC = 16>
void triangleOut(const TP* prod, const float* sc, const float* of, const half* Wout, const T2* t2, float* pair,
                 int L, int Lp, RectMap rm = {}) {
  // a small pair, every 64-row block an SM to itself (to 83 tokens): the kernel in two warp sets, the weight streamed
  // (triOutWK, af3's fused256.cuh) - the trunk at 68 / 80 tokens 26.3 -> 25.1, 27.3 -> 26.0 ms. (Four sets 26.3 / 26.9;
  // 128-row blocks of two sets at 96 / 112 tokens 34.9 / 39.7 against 34.3 / 36.6.)
  if constexpr (std::is_same_v<TP, __nv_bfloat16> && std::is_same_v<T2, half>) {
    static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
    const size_t plane = (size_t)Lp * Lp, smem = triOutWSmem<256, 4, 2, TP>();
    if (smallSetsCard() && !rm.J && !rm.T && (plane + 63) / 64 <= (size_t)sms && fitsSmem(smem)) {
      const half* wt = triangleOutTiles(Wout, 256, 16);
      WITH_PAIR_T(
        static bool attr = false;
        if (!attr) { smemAttr((triOutWK<256, 4, 2, TP, PT>), (int)smem); attr = true; }
        triOutWK<256, 4, 2, TP, PT><<<(unsigned)((plane + 63) / 64), 256, smem, STREAM>>>(prod, sc, of, wt, t2, pair, L, Lp, plane));
      return;
    }
  }
  triangleOutRun<256, WARPS, TP, T2, NC>(prod, sc, of, Wout, t2, pair, L, Lp, nullptr, rm);
}
template <int WARPS, class TA, int XROUNDS = 1, int MT = 1, class T2 = half>
void triIn256Form(const float* pair, const float* mask, const std::string& Tn, TA* a, TA* b, T2* t2, int n, int np, size_t cs,
                  RectMap rm = {}) {
  constexpr int C = 256, R = 16 * WARPS * MT;
  size_t pp = rm.J ? rm.size : (size_t)np * np, smem = XROUNDS == 1 ? std::max((size_t)R * (C + 8) * 2, triIn256Smem<TA>(C, WARPS * MT)) : triIn256Smem<TA>(C, WARPS, XROUNDS);
  std::string pg = concatColumns("f/" + Tn + "projectionGate~", C, {{"f/" + Tn + "projection", 2 * C, false},
                                                                   {"f/" + Tn + "gate", 2 * C, false}});
  static std::map<std::string, half*> wtCache;
  static const bool wtHook = (FORGET_HOOKS.push_back([] { wtCache.clear(); }), true);
  (void)wtHook;
  half* wt = nullptr;
  auto it = wtCache.find(Tn);
  if (it != wtCache.end()) {
    wt = it->second;
  } else if (roomFor((size_t)512 << 20)) {
    wt = wpool<half>(triInTileHalves(C));
    tileTriIn(Wh(pg), Fh(Tn + "gatingLinear"), C, 16, wt);
    wtCache[Tn] = wt;
  } else {
    wt = scratch<half>("ftri.wt", triInTileHalves(C));
    tileTriIn(Wh(pg), Fh(Tn + "gatingLinear"), C, 16, wt);
  }
  // a small pair, every block an SM to itself: the kernel in two warp sets (triInSK, af3's fused256.cuh) - 128-row
  // blocks of 16 warps, each warp one row tile and half the weight's steps where it had two tiles and all of them
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<T2, half>) {
    static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
    const size_t s8 = triInSSmem<256, 8, 2, TA>(), s4 = triInSSmem<256, 4, 2, TA>();
    if (smallSetsCard() && !rm.J && !rm.T && rm.ab0 == 0 && rm.ab1 < 0 && a && b && t2) {
      if ((pp + 63) / 64 <= (size_t)sms && fitsSmem(s4)) {
        WITH_PAIR_T(
          static bool attr4 = false;
          if (!attr4) { smemAttr((triInSK<256, 4, 2, TA, PT>), (int)s4); attr4 = true; }
          triInSK<256, 4, 2, TA, PT><<<(unsigned)((pp + 63) / 64), 256, s4, STREAM>>>(
            pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), wt, a, b, t2, n, np, cs, nullptr));
        return;
      }
      if ((pp + 127) / 128 <= (size_t)sms && fitsSmem(s8)) {
        WITH_PAIR_T(
          static bool attr8 = false;
          if (!attr8) { smemAttr((triInSK<256, 8, 2, TA, PT>), (int)s8); attr8 = true; }
          triInSK<256, 8, 2, TA, PT><<<(unsigned)((pp + 127) / 128), 512, s8, STREAM>>>(
            pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), wt, a, b, t2, n, np, cs, nullptr));
        return;
      }
    }
  }
  // an Ampere card (int8Tensor) whose SM holds four of its blocks (an A100): the plain form on the INT8 tensor cores
  // (trii8.cuh) - the kernel 0.90 -> 0.65 ms at 512 residues, 3.50 -> 2.49 at 1,024; a, b and t2 within 8e-3 of the f16 form's
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<T2, half>) {
    static const bool four = [] {
      int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      return (size_t)perSm >= 4 * (tri8::smem() + 1024);
    }();
    if (int8Tensor() && four && !rm.T && rm.ab0 == 0 && rm.ab1 < 0 && (!rm.J || !rm.stride || rm.stride == rm.size) && (a || b)) {
      static std::map<std::string, const unsigned char*> wqCache;
      static const bool wqHook = (FORGET_HOOKS.push_back([] { wqCache.clear(); }), true);
      (void)wqHook;
      auto qit = wqCache.find(Tn);
      if (qit == wqCache.end()) {
        unsigned char* d = wpool<unsigned char>(tri8::packedBytes());
        tri8::pack(wt, d);
        qit = wqCache.emplace(Tn, d).first;
      }
      const unsigned char* wq = qit->second;
      // (one plane a launch - the blocked triangle's b, then a: that plane's own tiles, half the a/b steps)
      const unsigned char* wq1 = nullptr;
      if (!a || !b) {
        const std::string key = Tn + (b ? "~b" : "~a");
        auto it1 = wqCache.find(key);
        if (it1 == wqCache.end()) {
          unsigned char* d = wpool<unsigned char>(tri8::packedOneBytes());
          tri8::packOne(wt, d, b != nullptr);
          it1 = wqCache.emplace(key, d).first;
        }
        wq1 = it1->second;
      }
      WITH_PAIR_T(tri8::run<PT, TA>(pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), wq, a, b, t2, n, np, cs, rm, wq1));
      return;
    }
  }
  WITH_PAIR_T(                    // (the pair f32, or bf16 under PAIR16: see trunk.cuh's EF2_P16)
    static bool attr = false;
    constexpr int MB = ((C == 128 && WARPS == 4 && MT == 2) || (C == 256 && WARPS == 4 && XROUNDS == 1 && MT == 1)) ? 4
                     : (C == 256 && WARPS == 8 && XROUNDS == 1 && MT == 1) ? 2 : 1;      // (the kernel's own default)
    if (!attr) { smemAttr((triIn256K<C, WARPS, TA, XROUNDS, false, PT, MT, MB, T2>), (int)smem); attr = true; }
    triIn256K<C, WARPS, TA, XROUNDS, false, PT, MT, MB, T2><<<(unsigned)((pp + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), wt, a, b, t2, n, np, cs, nullptr, rm));
}
// the 8-warp form where it fits, else the T4's - and where an SM holds two blocks of it, 4 warps of two 16-row tiles
// each (the same 128 rows, shared memory and grid): each weight fragment then feeds two warps' worth of MMAs, the
// kernel being shared-memory bound (Nsight Compute at 988 tokens: the shared wavefronts 68% -> 40% of peak).
// triIn256K 742 -> 714 ms of a 988-token fold, 185.7 -> 178.0 at 494, 61.3 -> 59.8 at 261, flat at 195;
// byte-identical (each output's k order unchanged). 8 warps of two tiles - one block an SM - lost (786): nothing
// then overlaps a block's LN prologue. A part holding one block (an L4, an RTX card: ~100 KB an SM) would lose
// half its warps, unmeasured, so it keeps the one-tile form.
template <class T> struct NoDeduce { using type = T; };     // (t2 typed by the caller, never deduced: a null t2 is f16)
template <class TA, class T2 = half>
void triIn256(const float* pair, const float* mask, const std::string& Tn, TA* a, TA* b, typename NoDeduce<T2>::type* t2, int n, int np, size_t cs,
              RectMap rm = {}) {
  static const bool twoTiles = [] {
    int dev, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    return (size_t)perSm >= 2 * (TRI_IN256_SMEM + 1024);          // (1 KB a block the driver reserves)
  }();
  // ...and where an SM holds ONE 8-warp block (~100 KB: an RTX PRO 6000, an L4), the T4's 16-warp form, its rows normed
  // in rounds, which fits two: measured on Colab's RTX PRO 6000 - 457 -> 428 ms of ESMFold2's 988-token fold, 4490 ->
  // 3882 at 2,964 tokens (the 8-warp form at one block an SM, Nsight Compute: the tensor pipe at 60%); byte-identical
  // (the 8-warp form's arm removed in 40aeaf6)
  if (fused256Big() && twoTiles) triIn256Form<4, TA, 1, 2, T2>(pair, mask, Tn, a, b, t2, n, np, cs, rm);
  else triIn256Form<16, TA, 8, 1, T2>(pair, mask, Tn, a, b, t2, n, np, cs, rm);
}

inline int fused256MinTokens() {
  static const int t = [] {
    int dev, sms = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const bool sets = smallSetsCard() && sms >= 100 && fitsSmem(triInSSmem<256, 4, 2, __nv_bfloat16>()) &&
                      fitsSmem(triOutWSmem<256, 4, 2, __nv_bfloat16>()) && fitsSmem(transitionUpSSmem<256, 4, 2>());
    return sets ? 60 : 80;
  }();
  return t;
}
