// trii8.cuh's INT8 triangle-input kernel against triIn256K's f16 form (ESMFold2's on an A100: 4 warps of two tiles) on
// the same rows: a, b and t2 compared whole, times interleaved.
//   nvcc -std=c++17 -arch=sm_80 -O2 --default-stream per-thread -Iaf3/src ef2/test_trii8.cu -o test-trii8 -lcublas -lcublasLt -ldl
//   ./test-trii8 [n=500] [reps=10]
#include "../af3/src/common.cuh"
#include "../af3/src/fusedtriangle.cuh"
#include "../af3/src/fused256.cuh"
#include "src/trii8.cuh"
#ifndef TC
#define TC 256
#endif
constexpr int C = TC;
int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 500, reps = argc > 2 ? atoi(argv[2]) : 10, np = (n + 7) / 8 * 8;
  const size_t P = (size_t)n * n, plane = (size_t)np * np;
  using B16 = __nv_bfloat16;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 3;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<B16> hx(P * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C), hm(P, 1.f); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd();
  for (size_t i = 0; i < P; i += 37) hm[i] = 0.f;
  std::vector<half> wpg((size_t)C * 4 * C), wg((size_t)C * C);
  for (auto& v : wpg) { float r = rnd(); v = __float2half(0.6f * r * r * r); }
  for (auto& v : wg) { float r = rnd(); v = __float2half(0.6f * r * r * r); }
  B16 *x, *a1, *b1, *a2, *b2; half *t1, *t2, *dpg, *dg, *wt; float *sc, *of, *mk; unsigned char* wq;
  CK(cudaMalloc(&x, P * C * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&mk, P * 4));
  CK(cudaMalloc(&dpg, wpg.size() * 2)); CK(cudaMalloc(&dg, wg.size() * 2)); CK(cudaMalloc(&wt, triInTileHalves(C) * 2)); CK(cudaMalloc(&wq, tri8::packedBytes<C>()));
  for (B16** p : {&a1, &b1, &a2, &b2}) { CK(cudaMalloc(p, (size_t)C * plane * 2)); CK(cudaMemset(*p, 0, (size_t)C * plane * 2)); }
  for (half** p : {&t1, &t2}) { CK(cudaMalloc(p, plane * C * 2)); CK(cudaMemset(*p, 0, plane * C * 2)); }
  CK(cudaMemcpy(x, hx.data(), P * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(mk, hm.data(), P * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dpg, wpg.data(), wpg.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dg, wg.data(), wg.size() * 2, cudaMemcpyHostToDevice));
  tileTriIn(dpg, dg, C, 16, wt); tri8::pack<C>(wt, wq);
  unsigned char *wqA, *wqB; CK(cudaMalloc(&wqA, tri8::packedOneBytes<C>())); CK(cudaMalloc(&wqB, tri8::packedOneBytes<C>()));
  tri8::packOne<C>(wt, wqA, false); tri8::packOne<C>(wt, wqB, true);
  constexpr size_t smem16 = std::max((size_t)128 * (C + 8) * 2, triIn256Smem<B16>(C, 8));
  constexpr int MB = C == 128 ? 4 : 1;
  smemAttr((triIn256K<C, 4, B16, 1, false, B16, 2, MB, half>), (int)smem16);
  auto run16 = [&] { triIn256K<C, 4, B16, 1, false, B16, 2, MB, half><<<(unsigned)((plane + 127) / 128), 128, smem16, STREAM>>>((float*)x, mk, sc, of, wt, a1, b1, t1, n, np, plane, nullptr, RectMap{}); };
  auto run8 = [&] { tri8::run<B16, B16, C>((float*)x, mk, sc, of, wq, a2, b2, t2, n, np, plane); };
  run16(); run8(); CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
  auto cmp = [&](const void* p, const void* q, size_t cnt, bool bf, const char* name) {
    std::vector<uint16_t> u(cnt), v(cnt);
    CK(cudaMemcpy(u.data(), p, cnt * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v.data(), q, cnt * 2, cudaMemcpyDeviceToHost));
    double d2 = 0, n2 = 0; size_t nan = 0;
    for (size_t i = 0; i < cnt; ++i) {
      double f = bf ? __bfloat162float(*reinterpret_cast<B16*>(&u[i])) : __half2float(*reinterpret_cast<half*>(&u[i]));
      double h = bf ? __bfloat162float(*reinterpret_cast<B16*>(&v[i])) : __half2float(*reinterpret_cast<half*>(&v[i]));
      nan += !(h == h); d2 += (f - h) * (f - h); n2 += f * f;
    }
    printf("  %s: relRMS %.3e (norm %.3e, nan %zu)\n", name, sqrt(d2 / (n2 + 1e-30)), sqrt(n2 / cnt), nan);
    return sqrt(d2 / (n2 + 1e-30));
  };
  const double ea = cmp(a1, a2, (size_t)C * plane, true, "a"), eb = cmp(b1, b2, (size_t)C * plane, true, "b"), et = cmp(t1, t2, plane * C, false, "t2");
  // the blocked triangle's calls: b alone over the plane, then a and t2 over a rectangle (rows [i0, i0 + w) outgoing; columns incoming)
  double er = 0;
  for (int inc = 0; inc < 2; ++inc) {
    const int w = 64, k0 = np >= 128 ? 40 : 0;
    RectMap rm = inc ? RectMap{0, w, k0, (size_t)np * w} : RectMap{k0, np, 0, (size_t)w * np};
    for (B16* p : {a1, a2, b1, b2}) CK(cudaMemsetAsync(p, 0, (size_t)C * plane * 2, STREAM));
    for (half* p : {t1, t2}) CK(cudaMemsetAsync(p, 0, plane * C * 2, STREAM));
    triIn256K<C, 4, B16, 1, false, B16, 2, MB, half><<<(unsigned)((plane + 127) / 128), 128, smem16, STREAM>>>((float*)x, mk, sc, of, wt, nullptr, b1, nullptr, n, np, plane, nullptr, RectMap{});
    triIn256K<C, 4, B16, 1, false, B16, 2, MB, half><<<(unsigned)((rm.size + 127) / 128), 128, smem16, STREAM>>>((float*)x, mk, sc, of, wt, a1, nullptr, t1, n, np, plane, nullptr, rm);
    tri8::run<B16, B16, C>((float*)x, mk, sc, of, wq, nullptr, b2, nullptr, n, np, plane, RectMap{}, wqB);
    tri8::run<B16, B16, C>((float*)x, mk, sc, of, wq, a2, nullptr, t2, n, np, plane, rm, wqA);
    CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
    printf(" %s rectangle:\n", inc ? "incoming" : "outgoing");
    er = std::max({er, cmp(a1, a2, (size_t)C * rm.size, true, "a"), cmp(b1, b2, (size_t)C * plane, true, "b"), cmp(t1, t2, rm.size * C, false, "t2")});
  }
  {  // the one-plane launches' time: b whole, both planes' columns against its own
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    float tm[3] = {1e9f, 1e9f, 1e9f};
    for (int r = 0; r < reps; ++r)
      for (int arm = 0; arm < 3; ++arm) {
        CK(cudaEventRecord(e0, STREAM));
        if (arm == 0) triIn256K<C, 4, B16, 1, false, B16, 2, MB, half><<<(unsigned)((plane + 127) / 128), 128, smem16, STREAM>>>((float*)x, mk, sc, of, wt, nullptr, b1, nullptr, n, np, plane, nullptr, RectMap{});
        else tri8::run<B16, B16, C>((float*)x, mk, sc, of, wq, nullptr, b2, nullptr, n, np, plane, RectMap{}, arm == 2 ? wqB : nullptr);
        CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); tm[arm] = std::min(tm[arm], ms);
      }
    printf("b alone, n %d: f16 %.3f ms, int8 both planes' columns %.3f, int8 its own %.3f\n", n, tm[0], tm[1], tm[2]);
  }
  const int bad = !(ea < 6e-2 && eb < 6e-2 && et < 6e-2 && er < 6e-2);
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<float> ta, tb;
  for (int r = 0; r < reps; ++r)
    for (int arm = 0; arm < 2; ++arm) {
      CK(cudaEventRecord(e0, STREAM));
      if (arm) run8(); else run16();
      CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); (arm ? tb : ta).push_back(ms);
    }
  std::sort(ta.begin(), ta.end()); std::sort(tb.begin(), tb.end());
  printf("triangle input n %d: f16 %.3f ms, int8 %.3f ms (%.2fx)%s\n", n, ta[reps / 2], tb[reps / 2], ta[reps / 2] / tb[reps / 2], bad ? "  FAILED" : "");
  return bad;
}
