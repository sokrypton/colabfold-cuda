// tok90.cuh's Hopper token attention (48-wide heads) against flashGridHalf (mma.sync) on the same inputs, and both against a
// float32 reference over a sample of queries; the times a call over batches of 24 calls back to back (a step's blocks).
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_tok90.cu -o test-tok90 -lcublas -lcublasLt -ldl
//   ./test-tok90 [n=512] [samples=1] [reps=20] [query tiles a block=1] [stages=3] [blocks an SM=1]
#include "src/common.cuh"
#include "src/flash.cuh"
#include "src/tok90.cuh"

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 512, heads = 16, D = 48, W = heads * D, stride = (n + 7) / 8 * 8;
  const size_t rows = argc > 2 ? atoi(argv[2]) : 1;
  const int reps = argc > 3 ? atoi(argv[3]) : 20;
  const float scale = 1.f / sqrtf(48.f);
  const int rpb = argc > 4 ? atoi(argv[4]) : 1, nst = argc > 5 ? atoi(argv[5]) : 3, mb = argc > 6 ? atoi(argv[6]) : 1;
  if (!hopperKernels()) { fprintf(stderr, "no sm_90a kernels here\n"); return 1; }
  CK(cudaStreamCreate(&STREAM));
  const size_t nq = rows * n * 4 * W + 128 * 4 * W, nb = (size_t)heads * n * stride;
  std::vector<half> hq(nq), hb(nb);
  uint64_t s = 1;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  for (auto& v : hq) v = __float2half(2.f * rnd());
  for (size_t h = 0; h < (size_t)heads; ++h)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < stride; ++j) hb[(h * n + i) * stride + j] = __float2half(j < n ? 4.f * rnd() : 0.f);
  half *qkvg, *bias, *o1, *o2;
  CK(cudaMalloc(&qkvg, nq * 2)); CK(cudaMalloc(&bias, nb * 2));
  CK(cudaMalloc(&o1, rows * n * W * 2)); CK(cudaMalloc(&o2, rows * n * W * 2));
  CK(cudaMemcpy(qkvg, hq.data(), nq * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(bias, hb.data(), nb * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(o1, 0, rows * n * W * 2)); CK(cudaMemset(o2, 0, rows * n * W * 2));
  CK(cudaDeviceSynchronize());
  auto old = [&] {
    if (rows * (size_t)n >= 4096) flashGridHalfRun<48, 4, 64, false, 4>(qkvg, bias, stride, nullptr, o1, n, heads, 0, rows, false, scale, nullptr);
    else flashGridHalfRun<48, 4, 64, false, 1>(qkvg, bias, stride, nullptr, o1, n, heads, 0, rows, false, scale, nullptr);
  };
  auto neu = [&] {
#define ARM(R_, N_, M_) if (rpb == R_ && nst == N_ && mb == M_) { tk90::runR<R_, N_, M_>(qkvg, bias, stride, o2, n, heads, rows, scale, nullptr); return; }
    ARM(1, 3, 1) ARM(1, 3, 2) ARM(1, 4, 2) ARM(2, 3, 1) ARM(2, 4, 1) ARM(4, 2, 1)
    fprintf(stderr, "no such arm\n"); exit(1);
  };
  old(); neu(); CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
  std::vector<half> a(rows * n * W), b(rows * n * W);
  CK(cudaMemcpy(a.data(), o1, a.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), o2, b.size() * 2, cudaMemcpyDeviceToHost));
  double n1 = 0, n2 = 0, d12 = 0, den = 0;
  for (int t = 0; t < 1024; ++t) {
    const size_t r = (size_t)(t * 2654435761u) % rows; const int i = t < 64 ? n - 1 - t % std::min(n, 64) : (t * 40503) % n, h = t % heads;
    std::vector<double> sc(n); double mx = -1e30;
    for (int j = 0; j < n; ++j) {
      double acc = 0;
      for (int d = 0; d < D; ++d) acc += (double)__half2float(hq[(r * n + i) * 4 * W + h * D + d]) * __half2float(hq[(r * n + j) * 4 * W + W + h * D + d]);
      sc[j] = acc * scale + (double)__half2float(hb[((size_t)h * n + i) * stride + j]) / LOG2E;
      mx = std::max(mx, sc[j]);
    }
    double sum = 0; for (int j = 0; j < n; ++j) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
    for (int d = 0; d < D; ++d) {
      double o = 0; for (int j = 0; j < n; ++j) o += sc[j] * __half2float(hq[(r * n + j) * 4 * W + 2 * W + h * D + d]);
      o /= sum * (1 + exp(-(double)__half2float(hq[(r * n + i) * 4 * W + 3 * W + h * D + d])));
      const size_t k = (r * n + i) * W + h * D + d;
      const double x = __half2float(a[k]), y = __half2float(b[k]);
      n1 += (x - o) * (x - o); n2 += (y - o) * (y - o); d12 += (x - y) * (x - y); den += o * o;
    }
  }
  double all = 0, alld = 0; size_t nonfin = 0;
  for (size_t k = 0; k < a.size(); ++k) { const double x = __half2float(a[k]), y = __half2float(b[k]); all += (x - y) * (x - y); alld += x * x; nonfin += !std::isfinite(y); }
  printf("n %d samples %zu: relRMS from the f32 reference: flashGridHalf %.3e, tok90 %.3e; between them (sample) %.3e, (all) %.3e; non-finite %zu\n",
         n, rows, sqrt(n1 / den), sqrt(n2 / den), sqrt(d12 / den), sqrt(all / alld), nonfin);
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<float> t1, t2;
  for (int k = 0; k < reps; ++k)
    for (int w = 0; w < 2; ++w) {
      CK(cudaEventRecord(e0, STREAM)); for (int c = 0; c < 24; ++c) { if (w) neu(); else old(); } CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); (w ? t2 : t1).push_back(ms / 24 * 1000);
    }
  std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
  printf("  median: flashGridHalf %.1f us a call, tok90 %.1f us\n", t1[reps / 2], t2[reps / 2]);
  return 0;
}
