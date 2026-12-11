// tin90.cuh's Hopper triangle input kernel against a float64 reference on sampled positions - the e4m3 planes (whose own rounding is
// ~3.6% rms) and the f16 gate - both directions, a mask with zeros, the padding checked zero; then its time.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_tin90.cu -o test-tin90 -lcublas -lcublasLt -ldl
//   ./test-tin90 [n=512] [reps=20]
#include "src/common.cuh"
#include "src/fusedtransition.cuh"
#include "src/tin90.cuh"

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 512, reps = argc > 2 ? atoi(argv[2]) : 20, C = 128, np = (n + 15) / 16 * 16;
  const size_t pairs = (size_t)n * n, cs = (size_t)np * np;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 17;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<__nv_bfloat16> hx(pairs * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C), hm(pairs); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd();
  for (size_t k = 0; k < pairs; ++k) hm[k] = (k * 2654435761u >> 7) % 11 ? 1.f : 0.f;
  std::vector<half> wp((size_t)C * 2 * C), wg((size_t)C * 2 * C), wl((size_t)C * C);
  for (auto& v : wp) v = __float2half(0.3f * rnd()); for (auto& v : wg) v = __float2half(0.3f * rnd()); for (auto& v : wl) v = __float2half(0.2f * rnd());
  __nv_bfloat16* x; float *sc, *of, *dm; half *dp, *dg, *dl, *t2; uint8_t *a, *b;
  CK(cudaMalloc(&x, pairs * C * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&dm, pairs * 4));
  CK(cudaMalloc(&dp, wp.size() * 2)); CK(cudaMalloc(&dg, wg.size() * 2)); CK(cudaMalloc(&dl, wl.size() * 2));
  CK(cudaMalloc(&t2, cs * C * 2)); CK(cudaMalloc(&a, cs * C)); CK(cudaMalloc(&b, cs * C));
  CK(cudaMemcpy(x, hx.data(), pairs * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dm, hm.data(), pairs * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dp, wp.data(), wp.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dg, wg.data(), wg.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dl, wl.data(), wl.size() * 2, cudaMemcpyHostToDevice));
  auto e4 = [](uint8_t v) { __nv_fp8_e4m3 f; *reinterpret_cast<uint8_t*>(&f) = v; return (double)(float)f; };
  int bad = 0;
  std::vector<uint8_t> ha(cs * C), hb(cs * C); std::vector<half> ht(cs * C);
  for (int T = 0; T < 2; ++T) {
    CK(cudaMemsetAsync(a, 0x55, cs * C, STREAM)); CK(cudaMemsetAsync(b, 0x55, cs * C, STREAM)); CK(cudaMemsetAsync(t2, 0, cs * C * 2, STREAM));
    if (!tin90::run(true, (const float*)x, dm, sc, of, dp, dg, dl, a, b, t2, n, np, T)) { fprintf(stderr, "not taken\n"); return 1; }
    CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
    CK(cudaMemcpy(ha.data(), a, cs * C, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hb.data(), b, cs * C, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ht.data(), t2, cs * C * 2, cudaMemcpyDeviceToHost));
    double ea = 0, da = 0, eb = 0, db = 0, et = 0, dt = 0; size_t padBad = 0, maskBad = 0;
    for (int t = 0; t < 300; ++t) {
      const int i = t < 8 ? n - 1 - t : (t * 7919) % n, j = t < 16 ? n - 1 - (t * 5) % n : (t * 104729) % n;
      const int jl = j & 15, jp = (j & ~15) + (jl < 8 ? 2 * jl : 2 * (jl - 8) + 1);      // (a plane's tokens within each sixteen: 0, 8, 1, 9, ...)
      const size_t q = (size_t)i * np + jp, pr = T ? (size_t)j * n + i : (size_t)i * n + j, tq = T ? (size_t)j * np + i : (size_t)i * np + j;
      double m = 0, v = 0; std::vector<double> xn(C);
      for (int c = 0; c < C; ++c) m += __bfloat162float(hx[pr * C + c]); m /= C;
      for (int c = 0; c < C; ++c) { const double d = __bfloat162float(hx[pr * C + c]) - m; v += d * d; } v = 1 / sqrt(v / C + 1e-5);
      for (int c = 0; c < C; ++c) xn[c] = __half2float(__float2half((float)((__bfloat162float(hx[pr * C + c]) - m) * v * hs[c] + ho[c])));
      for (int ch = 0; ch < C; ++ch) {
        double pa = 0, ga = 0, pb = 0, gb = 0, l = 0;
        for (int c = 0; c < C; ++c) {
          pa += xn[c] * __half2float(wp[(size_t)c * 2 * C + 2 * ch]); pb += xn[c] * __half2float(wp[(size_t)c * 2 * C + 2 * ch + 1]);
          ga += xn[c] * __half2float(wg[(size_t)c * 2 * C + 2 * ch]); gb += xn[c] * __half2float(wg[(size_t)c * 2 * C + 2 * ch + 1]);
          l += xn[c] * __half2float(wl[(size_t)c * C + ch]);
        }
        const double wa = pa / (1 + exp(-ga)) * hm[pr], wb = pb / (1 + exp(-gb)) * hm[pr];
        const double ga_ = e4(ha[(size_t)ch * cs + q]), gb_ = e4(hb[(size_t)ch * cs + q]), gt = __half2float(ht[tq * C + ch]);
        ea += (ga_ - wa) * (ga_ - wa); da += wa * wa; eb += (gb_ - wb) * (gb_ - wb); db += wb * wb; et += (gt - l) * (gt - l); dt += l * l;
        maskBad += hm[pr] == 0 && (ga_ != 0 || gb_ != 0);
      }
    }
    for (int i = 0; i < np; ++i) for (int j = 0; j < np; ++j) { const int jl = j & 15, jo = (j & ~15) + ((jl & 1) ? jl / 2 + 8 : jl / 2); if (i >= n || jo >= n) for (int ch = 0; ch < C; ch += 17) padBad += ha[(size_t)ch * cs + (size_t)i * np + j] != 0 && ha[(size_t)ch * cs + (size_t)i * np + j] != 0x80; }
    const double ra = sqrt(ea / da), rb = sqrt(eb / db), rt = sqrt(et / dt);
    const bool ok = ra < 0.06 && rb < 0.06 && rt < 3e-3 && padBad == 0 && maskBad == 0;
    printf("n %d %s: relRMS from float64: a %.3e, b %.3e (e4m3), the gate %.3e; padding not zero %zu, masked not zero %zu  %s\n", n, T ? "transposed" : "as it lies", ra, rb, rt, padBad, maskBad, ok ? "ok" : "FAILED");
    bad |= !ok;
  }
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (int T = 0; T < 2; ++T) {
    std::vector<float> tm;
    for (int r = 0; r < reps; ++r) {
      CK(cudaEventRecord(e0, STREAM)); tin90::run(true, (const float*)x, dm, sc, of, dp, dg, dl, a, b, t2, n, np, T); CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); tm.push_back(ms);
    }
    std::sort(tm.begin(), tm.end());
    printf("n %d %s: tin90 %.3f ms\n", n, T ? "transposed" : "as it lies", tm[reps / 2]);
  }
  return bad;
}
