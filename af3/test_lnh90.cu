// lnh90.cuh's Hopper pair-logits kernel against lnHeadsK on the same bf16 pair, with and without a row bias; then their times.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_lnh90.cu -o test-lnh90 -lcublas -lcublasLt -ldl
//   ./test-lnh90 [n=512] [reps=20]
#include "src/common.cuh"
#include "src/fusedtransition.cuh"

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 512, reps = argc > 2 ? atoi(argv[2]) : 20, C = 128, N = 16;
  const size_t rows = (size_t)n * n;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 23;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<__nv_bfloat16> hx(rows * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C), hb(rows); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd(); for (auto& v : hb) v = rnd();
  std::vector<half> hw((size_t)C * N); for (auto& v : hw) v = __float2half(0.3f * rnd());
  __nv_bfloat16* x; float *sc, *of, *rb, *o1, *o2; half* dw;
  CK(cudaMalloc(&x, rows * C * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&rb, rows * 4));
  CK(cudaMalloc(&o1, rows * N * 4)); CK(cudaMalloc(&o2, rows * N * 4)); CK(cudaMalloc(&dw, hw.size() * 2));
  CK(cudaMemcpy(x, hx.data(), rows * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(rb, hb.data(), rows * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
  int bad = 0;
  std::vector<float> a(rows * N), b(rows * N);
  for (int withBias = 0; withBias < 2; ++withBias) {
    CK(cudaMemsetAsync(o1, 0, rows * N * 4, STREAM)); CK(cudaMemsetAsync(o2, 0, rows * N * 4, STREAM));
    lnHeadsRaw<16, 128>((const float*)x, sc, of, dw, o1, rows, nullptr, 0, 0, 0, false, 0, nullptr, withBias ? rb : nullptr);
    if (!lnh90::run(true, (const float*)x, sc, of, dw, o2, rows, withBias ? rb : nullptr)) { fprintf(stderr, "not taken\n"); return 1; }
    CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
    CK(cudaMemcpy(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), o2, b.size() * 4, cudaMemcpyDeviceToHost));
    double d = 0, den = 0; for (size_t k = 0; k < a.size(); ++k) { d += ((double)a[k] - b[k]) * ((double)a[k] - b[k]); den += (double)a[k] * a[k]; }
    const bool ok = sqrt(d / den) < 1e-3;
    printf("n %d %s: relRMS from lnHeadsK %.3e  %s\n", n, withBias ? "a row bias" : "no row bias", sqrt(d / den), ok ? "ok" : "FAILED");
    bad |= !ok;
  }
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<float> t1, t2;
  for (int r = 0; r < reps; ++r)
    for (int arm = 0; arm < 2; ++arm) {
      CK(cudaEventRecord(e0, STREAM));
      if (arm) lnh90::run(true, (const float*)x, sc, of, dw, o2, rows, nullptr); else lnHeadsRaw<16, 128>((const float*)x, sc, of, dw, o1, rows);
      CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); (arm ? t2 : t1).push_back(ms);
    }
  std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
  printf("n %d: lnHeadsK %.3f ms, lnh90 %.3f ms (%.2fx)\n", n, t1[reps / 2], t2[reps / 2], t1[reps / 2] / t2[reps / 2]);
  return bad;
}
