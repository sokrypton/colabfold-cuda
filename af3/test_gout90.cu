// gout90.cuh's Hopper grid-attention output projection against gridOutK on the same bf16 pair, rows and columns, with and without a
// bias, a window of grid rows; then the two timed, interleaved.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_gout90.cu -o test-gout90 -lcublas -lcublasLt -ldl
//   ./test-gout90 [n=512] [reps=20]
#include "src/common.cuh"
#include "src/fusedtransition.cuh"

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 512, reps = argc > 2 ? atoi(argv[2]) : 20, C = 128;
  const size_t pairs = (size_t)n * n;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 9;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<__nv_bfloat16> hx(pairs * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd());
  std::vector<half> hg(pairs * C), hw((size_t)C * C); for (auto& v : hg) v = __float2half(rnd()); for (auto& v : hw) v = __float2half(0.2f * rnd());
  std::vector<float> hb(C); for (auto& v : hb) v = 0.3f * rnd();
  __nv_bfloat16 *x0, *x1, *x2; half *dg, *dw; float* db;
  CK(cudaMalloc(&x0, pairs * C * 2)); CK(cudaMalloc(&x1, pairs * C * 2)); CK(cudaMalloc(&x2, pairs * C * 2));
  CK(cudaMalloc(&dg, pairs * C * 2)); CK(cudaMalloc(&dw, hw.size() * 2)); CK(cudaMalloc(&db, C * 4));
  CK(cudaMemcpy(x0, hx.data(), pairs * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dg, hg.data(), pairs * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, hb.data(), C * 4, cudaMemcpyHostToDevice));
  int bad = 0;
  std::vector<__nv_bfloat16> a(pairs * C), b(pairs * C);
  struct Case { bool tr, bias; int a0, na; const char* name; };
  const Case cases[] = { {false, false, 0, n, "rows"}, {true, false, 0, n, "columns"}, {false, true, 0, n, "rows, bias"}, {true, true, 0, n, "columns, bias"},
                         {false, false, 7, n - 20, "rows, a window"}, {true, true, 7, n - 20, "columns, bias, a window"} };
  for (const Case& c : cases) {
    CK(cudaMemcpyAsync(x1, x0, pairs * C * 2, cudaMemcpyDeviceToDevice, STREAM)); CK(cudaMemcpyAsync(x2, x0, pairs * C * 2, cudaMemcpyDeviceToDevice, STREAM));
    const size_t q0 = (size_t)c.a0 * n, rows = (size_t)c.na * n;
    gridOutAt<4, 1, 128>(dg, dw, c.bias ? db : nullptr, (float*)x1, n, q0, rows, c.tr);
    if (!gout90::run(true, dg, dw, c.bias ? db : nullptr, (float*)x2, n, q0, rows, c.tr)) { fprintf(stderr, "not taken\n"); return 1; }
    CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
    CK(cudaMemcpy(a.data(), x1, a.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), x2, b.size() * 2, cudaMemcpyDeviceToHost));
    double d = 0, den = 0; size_t untouchedBad = 0, changed = 0;
    for (size_t k = 0; k < a.size(); ++k) {
      const double u = __bfloat162float(a[k]), v = __bfloat162float(b[k]), o = __bfloat162float(hx[k]);
      d += (u - v) * (u - v); den += (u - o) * (u - o); untouchedBad += (u == o) != (v == o) && fabs(u - v) > 0.1; changed += v != o;
    }
    const double rel = sqrt(d / den);
    const bool ok = rel < 3e-2 && untouchedBad == 0;
    printf("%-26s relRMS of the update from gridOutK's %.3e, elements changed %zu, changed-where-not %zu  %s\n", c.name, rel, changed, untouchedBad, ok ? "ok" : "FAILED");
    bad |= !ok;
  }
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (int tr = 0; tr < 2; ++tr) {
    std::vector<float> t1, t2;
    for (int r = 0; r < reps; ++r)
      for (int arm = 0; arm < 2; ++arm) {
        CK(cudaEventRecord(e0, STREAM));
        if (arm) gout90::run(true, dg, dw, nullptr, (float*)x2, n, 0, pairs, tr);
        else gridOutAt<4, 1, 128>(dg, dw, nullptr, (float*)x1, n, 0, pairs, tr);
        CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); (arm ? t2 : t1).push_back(ms);
      }
    std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
    printf("n %d %s: gridOutK %.3f ms, gout90 %.3f ms (%.2fx)\n", n, tr ? "columns" : "rows", t1[reps / 2], t2[reps / 2], t1[reps / 2] / t2[reps / 2]);
  }
  return bad;
}
