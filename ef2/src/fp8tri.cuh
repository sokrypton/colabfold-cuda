// The host half of ESMFold2's e4m3 triangle input kernel (fp8tri.cu, through fp8tri.h): when the form applies, the e4m3
// weight tiles (once a weight, forgotten with the derived weights), the form, the launch.
#pragma once
#include "fp8tri.h"

#ifndef LF_EF2_TRIIN8_SHORT_4090
#define LF_EF2_TRIIN8_SHORT_4090 1
#endif

namespace f8t {
using F8 = __nv_fp8_e4m3;
// the e4m3 tiles of a triangle's weights (tileTriIn's f16 tiles at 16 columns, [tile][k][16], built into scratch as
// triIn256Form builds them): [tile][16 n][C k] at a power-of-two scale that fills e4m3's range (448 / max|w| rounded
// down), inv its inverse; once a weight, forgotten with the derived weights
struct W { const F8* wt = nullptr; float inv = 1.f; };
inline const W& tiles8(const std::string& Tn, int C) {
  static LF_TLS std::map<std::string, W> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto it = cache.find(Tn);
  if (it != cache.end()) return it->second;
  const std::string pg = concatColumns("f/" + Tn + "projectionGate~", C, {{"f/" + Tn + "projection", 2 * C, false},
                                                                         {"f/" + Tn + "gate", 2 * C, false}});
  half* wt = scratch<half>("f8t.wt16", triInTileHalves(C));
  tileTriIn(Wh(pg), Fh(Tn + "gatingLinear"), C, 16, wt);
  const size_t n = (size_t)5 * C * C;
  unsigned* dm = scratch<unsigned>("f8t.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  launchAbsMaxHalf(wt, n, dm, STREAM);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float scale = 1.f;
  W r;
  if ((hm & 0x7F800000u) == 0x7F800000u) {
    scale = std::nanf("");
    r.inv = std::nanf("");
  } else {
    float mx; memcpy(&mx, &hm, 4);
    int k = 0;
    if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= 448.f) ++k; while (mx * ldexpf(1.f, k) > 448.f) --k; }
    scale = ldexpf(1.f, k);
    r.inv = ldexpf(1.f, -k);
  }
  F8* o = wpool<F8>(n);
  launchTriTiles8(wt, o, C, scale, STREAM);
  r.wt = o;
  return cache[Tn] = r;
}
// the form: 4 warps of two row tiles, three 32 KB blocks an SM - the fastest of the three on a Colab RTX PRO 6000 (dev/ef2.md:
// the 783-token trunk 649 ms against 663 at 8 warps whole and 697 at the f16 kernel's 16-warp rounds), every form the
// same 32 KB; the others stay for the next card's measurement
inline int form() { return (int)TILES4; }
// does the e4m3 form run here: an FP8 card (fp8Tensor) and 256 channels
inline bool applies(int C) { return fp8Tensor() && C == 256 && fitsSmem(triIn8Smem256(form())); }
// triIn256's call on e4m3 MMAs: a, b and t2 e4m3 planes; false where the form does not apply
inline bool triIn(const std::string& Tn, const float* pair, const float* mask, const float* lnScale,
                  const float* lnOffset, F8* a, F8* b, F8* t2, int n, int np, size_t cs, RectMap rm, int C) {
  if (!applies(C)) return false;
  const W& w = tiles8(Tn, C);
  Rect r; r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
  unsigned* ovf = nullptr;
#if LF_EF2_TRIIN8_H16 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  if (form() == TILES4) ovf = ef2tr12::halfSumsOvf();
#endif
  int selected = form();
#if LF_EF2_TRIIN8_SHORT_4090 && defined(LF_EF2_MAIN_TU)
  // RTX 4090: WHOLE8 and TILES4 both stage 128 rows in 32 KiB. WHOLE8 fits two blocks per SM.
  // Padding 177 tokens to 192 takes the grid from 242 to 288 blocks, past the 256 resident slots.
  if (selected == TILES4 && !ovf && PAIR16 && !rm.J && n >= 80 && n <= 176 && np <= 176 &&
      ccOf() == 89 && gemm16Sms() == 128)
    selected = WHOLE8;
#endif
  CK(launchTriIn8_256(selected, PAIR16, ovf, pair, mask, lnScale, lnOffset, w.wt, w.inv, a, b, t2, n, np, cs, r, STREAM));
  return true;
}
}  // namespace f8t
