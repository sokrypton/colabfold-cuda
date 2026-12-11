// transi8.cuh's INT8 widening (an Ampere card) against transitionUpK's f16 one and a host reference on sampled rows, and their
// times interleaved.
//   nvcc -std=c++17 -arch=sm_80 -O2 --default-stream per-thread -Iaf3/src ef2/test_transi8.cu -o test-transi8 -lcublas -lcublasLt -ldl
//   ./test-transi8 [rows=262144] [reps=10]
#include "../af3/src/common.cuh"
#include "../af3/src/fusedtriangle.cuh"
#include "../af3/src/fused256.cuh"
#include "src/transi8.cuh"
#ifndef TI8_MINB
#define TI8_MINB 2
#endif
int main(int argc, char** argv) {
  const size_t rows = argc > 1 ? atol(argv[1]) : 262144; const int reps = argc > 2 ? atoi(argv[2]) : 10, C = 256, I = 1024;
  using B16 = __nv_bfloat16;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 11;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<B16> hx(rows * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd();
  std::vector<half> w1((size_t)C * 2 * I); for (auto& v : w1) { float r = rnd(); v = __float2half(0.6f * r * r * r); }   // (heavy-tailed)
  const std::vector<unsigned char> q = ti8::quantiseW1(w1.data(), I);
  B16 *x, *g16, *g8; float *sc, *of; half* dt; unsigned char* dq;
  CK(cudaMalloc(&x, rows * C * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&dt, w1.size() * 2)); CK(cudaMalloc(&dq, q.size()));
  CK(cudaMalloc(&g16, rows * I * 2)); CK(cudaMalloc(&g8, (rows + 16) * I * 2));
  CK(cudaMemcpy(x, hx.data(), rows * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice));
  { half* dw; CK(cudaMalloc(&dw, w1.size() * 2)); CK(cudaMemcpy(dw, w1.data(), w1.size() * 2, cudaMemcpyHostToDevice)); tileTransitionUp(dw, C, I, dt); CK(cudaStreamSynchronize(STREAM)); }
  CK(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice));
  std::vector<B16> guard(16 * I, __float2bfloat16(7.f)); CK(cudaMemcpy(g8 + rows * I, guard.data(), guard.size() * 2, cudaMemcpyHostToDevice));
  constexpr size_t smem16 = transitionUpSmem<256, 8>();
  smemAttr((transitionUpK<256, 8, 32, 1, B16, B16>), (int)smem16);
  smemAttr((ti8::transitionUpI8K<B16, B16, TI8_MINB>), (int)ti8::smem());
  auto run16 = [&] { transitionUpK<256, 8, 32, 1, B16, B16><<<(unsigned)((rows + 127) / 128), 256, smem16, STREAM>>>((float*)x, sc, of, dt, g16, rows, I); };
  auto run8 = [&] { ti8::transitionUpI8K<B16, B16, TI8_MINB><<<(unsigned)((rows + ti8::R - 1) / ti8::R), 32 * ti8::WARPS, ti8::smem(), STREAM>>>((float*)x, sc, of, dq, g8, rows, I); };
  run16(); run8(); CK(cudaStreamSynchronize(STREAM));
  std::vector<B16> h16(rows * I), h8((rows + 16) * I);
  CK(cudaMemcpy(h16.data(), g16, h16.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h8.data(), g8, h8.size() * 2, cudaMemcpyDeviceToHost));
  size_t guardBad = 0; for (size_t i = rows * I; i < (rows + 16) * I; ++i) guardBad += __bfloat162float(h8[i]) != 7.f;
  double n16 = 0, n8 = 0, den = 0, nb = 0;
  for (int t = 0; t < 64; ++t) {
    const size_t r = (t == 63) ? rows - 1 : (size_t)t * 7919 % rows;
    double m = 0, v = 0; for (int c = 0; c < C; ++c) m += __bfloat162float(hx[r * C + c]); m /= C;
    for (int c = 0; c < C; ++c) { double d = __bfloat162float(hx[r * C + c]) - m; v += d * d; } v = 1 / sqrt(v / C + 1e-5);
    std::vector<double> xn(C);
    for (int c = 0; c < C; ++c) xn[c] = (__bfloat162float(hx[r * C + c]) - m) * v * hs[c] + ho[c];
    for (int j = 0; j < I; ++j) {
      double a = 0, b = 0; for (int c = 0; c < C; ++c) { a += xn[c] * __half2float(w1[(size_t)c * 2 * I + j]); b += xn[c] * __half2float(w1[(size_t)c * 2 * I + I + j]); }
      const double want = a / (1 + exp(-a)) * b, a16 = __bfloat162float(h16[r * I + j]), a8 = __bfloat162float(h8[r * I + j]);
      n16 += (a16 - want) * (a16 - want); n8 += (a8 - want) * (a8 - want); nb += (a8 - a16) * (a8 - a16); den += want * want;
    }
  }
  printf("transitionUp rows %zu: relRMS from float64  f16 %.3e  int8 %.3e  (between them %.3e); guard changed %zu\n", rows, sqrt(n16 / den), sqrt(n8 / den), sqrt(nb / den), guardBad);
  const int bad = !(sqrt(n8 / den) < 6e-2) || guardBad;
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<float> t1, t2;
  for (int r = 0; r < reps; ++r)
    for (int arm = 0; arm < 2; ++arm) {
      CK(cudaEventRecord(e0, STREAM));
      if (arm) run8(); else run16();
      CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); (arm ? t2 : t1).push_back(ms);
    }
  std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
  printf("transitionUp rows %zu: f16 %.3f ms, int8 %.3f ms (%.2fx)%s\n", rows, t1[reps / 2], t2[reps / 2], t1[reps / 2] / t2[reps / 2], bad ? "  FAILED" : "");
  return bad;
}
