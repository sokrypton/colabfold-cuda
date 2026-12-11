// trouti8.cuh's INT8 triangle-output kernel against triangleOutK (the f16 tensor form) at 256 channels: the pair's update, and
// the time at a fold's size.
//   nvcc -std=c++17 -arch=sm_80 -O2 --default-stream per-thread -Iaf3/src af3/test_trouti8.cu -o test-trouti8 -lcublas -lcublasLt -ldl
//   ./test-trouti8 [n=512]
#include "src/common.cuh"
#include "src/fusedtriangle.cuh"
#include "src/fused256.cuh"
#ifndef TC
#define TC 256
#endif
constexpr int C = TC;
int main(int argc, char** argv) {
  const int nBig = argc > 1 ? atoi(argv[1]) : 512;
  using B16 = __nv_bfloat16;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 5; auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<half> hw((size_t)C * C); for (auto& v : hw) { float r = rnd(); v = __float2half(0.6f * r * r * r); }
  std::vector<float> hs(C), ho(C); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd();
  half* w; float *sc, *of;
  CK(cudaMalloc(&w, hw.size() * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4));
  CK(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice));
  bool ok = true;
  for (int n : {160, 200, nBig}) {       // (the INT8 form runs from 1.5 blocks an SM)
    const int np = (n + 7) / 8 * 8; const size_t P = (size_t)n * n, plane = (size_t)np * np;
    std::vector<B16> hp(plane * C), hx(P * C); for (auto& v : hp) v = __float2bfloat16(4.f * rnd()); for (auto& v : hx) v = __float2bfloat16(2.f * rnd());
    std::vector<half> ht(plane * C); for (auto& v : ht) v = __float2half(6.f * rnd());
    B16 *prod, *x1, *x2; half* t2;
    CK(cudaMalloc(&prod, plane * C * 2)); CK(cudaMalloc(&x1, P * C * 2)); CK(cudaMalloc(&x2, P * C * 2)); CK(cudaMalloc(&t2, plane * C * 2));
    CK(cudaMemcpyAsync(prod, hp.data(), plane * C * 2, cudaMemcpyHostToDevice, STREAM)); CK(cudaMemcpyAsync(t2, ht.data(), plane * C * 2, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(x1, hx.data(), P * C * 2, cudaMemcpyHostToDevice, STREAM)); CK(cudaMemcpyAsync(x2, hx.data(), P * C * 2, cudaMemcpyHostToDevice, STREAM));
    auto run16 = [&] { triangleOutRun<C, 4, B16, half>(prod, sc, of, w, t2, (float*)x1, n, np, nullptr, {}, nullptr, false); };
    auto run8 = [&] { if (!to8::run<half, C>(prod, sc, of, w, t2, (float*)x2, n, np)) { printf("the INT8 form did not run\n"); exit(1); } };
    run16(); run8(); CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
    std::vector<B16> o1(P * C), o2(P * C); CK(cudaMemcpy(o1.data(), x1, P * C * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(o2.data(), x2, P * C * 2, cudaMemcpyDeviceToHost));
    double d = 0, u = 0; for (size_t i = 0; i < P * C; ++i) { double a = __bfloat162float(o1[i]) - __bfloat162float(hx[i]), b = __bfloat162float(o2[i]) - __bfloat162float(hx[i]); d += (a - b) * (a - b); u += a * a; }
    printf("n %d: the update's relRMS against the f16 form %.3e (update rms %.3f)\n", n, sqrt(d / u), sqrt(u / (P * C)));
    ok = ok && sqrt(d / u) < 2e-2;
    if (n == nBig) {
      cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); float best[2] = {1e9, 1e9};
      for (int round = 0; round < 5; ++round)
        for (int k = 0; k < 2; ++k) {
          CK(cudaEventRecord(e0, STREAM)); for (int r = 0; r < 10; ++r) { if (k) run8(); else run16(); }
          CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best[k] = std::min(best[k], ms / 10);
        }
      printf("n %d: f16 %.3f ms, INT8 %.3f ms (%.2fx)\n", n, best[0], best[1], best[0] / best[1]);
    }
    cudaFree(prod); cudaFree(x1); cudaFree(x2); cudaFree(t2);
  }
  printf(ok ? "ok\n" : "FAILED\n");
  return ok ? 0 : 1;
}
