// tout90.cuh's Hopper triangle output kernel against triangleOutK on the same bf16 product, f16 gate and bf16 pair; then the two
// timed, interleaved.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_tout90.cu -o test-tout90 -lcublas -lcublasLt -ldl
//   ./test-tout90 [n=512] [reps=20]
#include "src/common.cuh"
#include "src/fusedtransition.cuh"
#include "src/fused256.cuh"

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 512, reps = argc > 2 ? atoi(argv[2]) : 20, C = 128, np = (n + 15) / 16 * 16;
  const size_t pairs = (size_t)n * n, cs = (size_t)np * np;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 13;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<__nv_bfloat16> hx(pairs * C), hp(cs * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd()); for (auto& v : hp) v = __float2bfloat16(8.f * rnd() + 1.f);
  std::vector<half> ht(cs * C), hw((size_t)C * C); for (auto& v : ht) v = __float2half(4.f * rnd()); for (auto& v : hw) v = __float2half(0.2f * rnd());
  std::vector<float> hs(C), ho(C); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd();
  __nv_bfloat16 *x0, *x1, *x2, *dp; half *dt, *dw; float *sc, *of;
  CK(cudaMalloc(&x0, pairs * C * 2)); CK(cudaMalloc(&x1, pairs * C * 2)); CK(cudaMalloc(&x2, pairs * C * 2)); CK(cudaMalloc(&dp, cs * C * 2));
  CK(cudaMalloc(&dt, cs * C * 2)); CK(cudaMalloc(&dw, hw.size() * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4));
  CK(cudaMemcpy(x0, hx.data(), pairs * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dp, hp.data(), cs * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dt, ht.data(), cs * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpyAsync(x1, x0, pairs * C * 2, cudaMemcpyDeviceToDevice, STREAM)); CK(cudaMemcpyAsync(x2, x0, pairs * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  auto old = [&](__nv_bfloat16* x) { triangleOutRun<128, 4, __nv_bfloat16>(dp, sc, of, dw, dt, (float*)x, n, np, nullptr, RectMap{}, nullptr, false); };
  auto neu = [&](__nv_bfloat16* x) { if (!tout90::run<TOUT90_R, TOUT90_NST>(true, dp, sc, of, dw, dt, (float*)x, n, np)) { fprintf(stderr, "not taken\n"); exit(1); } };
  old(x1); neu(x2);
  CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
  std::vector<__nv_bfloat16> a(pairs * C), b(pairs * C);
  CK(cudaMemcpy(a.data(), x1, a.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), x2, b.size() * 2, cudaMemcpyDeviceToHost));
  double d = 0, den = 0; size_t changed = 0, nonfin = 0;
  for (size_t k = 0; k < a.size(); ++k) {
    const double u = __bfloat162float(a[k]), v = __bfloat162float(b[k]), o = __bfloat162float(hx[k]);
    d += (u - v) * (u - v); den += (u - o) * (u - o); changed += v != o; nonfin += !std::isfinite(v);
  }
  // a float64 reference on sampled pairs, for both
  double e1 = 0, e2 = 0, er = 0;
  for (int t = 0; t < 256; ++t) {
    const int i = (t * 7919) % n, j = t < 16 ? n - 1 - t : (t * 104729) % n; const size_t q = (size_t)i * np + j, pr = (size_t)i * n + j;
    double m = 0, v = 0; std::vector<double> xn(C);
    for (int c = 0; c < C; ++c) m += __bfloat162float(hp[(size_t)c * cs + q]); m /= C;
    for (int c = 0; c < C; ++c) { const double dd = __bfloat162float(hp[(size_t)c * cs + q]) - m; v += dd * dd; } v = 1 / sqrt(v / C + 1e-5);
    for (int c = 0; c < C; ++c) xn[c] = __half2float(__float2half((float)((__bfloat162float(hp[(size_t)c * cs + q]) - m) * v * hs[c] + ho[c])));
    for (int o = 0; o < C; ++o) {
      double u = 0; for (int c = 0; c < C; ++c) u += xn[c] * __half2float(hw[(size_t)c * C + o]);
      u /= 1 + exp(-(double)__half2float(ht[q * C + o]));
      const double x = __bfloat162float(hx[pr * C + o]);
      e1 += (__bfloat162float(a[pr * C + o]) - x - u) * (__bfloat162float(a[pr * C + o]) - x - u); e2 += (__bfloat162float(b[pr * C + o]) - x - u) * (__bfloat162float(b[pr * C + o]) - x - u); er += u * u;
    }
  }
  const double rel = sqrt(d / den), r1 = sqrt(e1 / er), r2 = sqrt(e2 / er);
  const bool ok = r2 < 1.25 * r1 + 1e-3 && nonfin == 0;
  printf("n %d: the update's relRMS from float64: triangleOutK %.3e, tout90 %.3e; between them %.3e; elements changed %zu; non-finite %zu  %s\n", n, r1, r2, rel, changed, nonfin, ok ? "ok" : "FAILED");
  cudaEvent_t e0, ee; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&ee));
  std::vector<float> t1, t2;
  for (int r = 0; r < reps; ++r)
    for (int arm = 0; arm < 2; ++arm) {
      CK(cudaEventRecord(e0, STREAM)); if (arm) neu(x2); else old(x1); CK(cudaEventRecord(ee, STREAM)); CK(cudaEventSynchronize(ee));
      float ms; CK(cudaEventElapsedTime(&ms, e0, ee)); (arm ? t2 : t1).push_back(ms);
    }
  std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
  printf("n %d: triangleOutK %.3f ms, tout90 %.3f ms (%.2fx)\n", n, t1[reps / 2], t2[reps / 2], t1[reps / 2] / t2[reps / 2]);
  return !ok;
}
