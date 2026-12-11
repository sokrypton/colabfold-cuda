// The grid attention's three Hopper kernels with the gate moved out of the attention (fl90::GATE_OUT: gin90 writes no gate quarter,
// flash90 leaves O ungated, gout90 makes the gate from the pair tile it loads) against the same three with the gate inside: the pair
// after both, rows and columns, and the chain's time.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_gate90.cu -o test-gate90 -lcublas -lcublasLt -ldl
//   ./test-gate90 [n=512] [reps=10]
#include "src/common.cuh"
#include "src/fusedtransition.cuh"

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 512, reps = argc > 2 ? atoi(argv[2]) : 10, C = 128, NQ = 512, heads = 4, D = 32, stride = (n + 7) / 8 * 8;
  const size_t pairs = (size_t)n * n;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 5;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<__nv_bfloat16> hx(pairs * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C), hg(C); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd(); for (auto& v : hg) v = rnd();
  std::vector<half> wq((size_t)C * NQ), wb((size_t)C * 16, __float2half(0.f)), wo((size_t)C * C);
  for (auto& v : wq) v = __float2half(0.15f * rnd());
  for (auto& v : wo) v = __float2half(0.2f * rnd());
  for (int k = 0; k < C; ++k) for (int h = 0; h < heads; ++h) wb[(size_t)k * 16 + h] = __float2half(0.2f * rnd());
  __nv_bfloat16 *x0, *x1, *x2; float *sc, *of, *gb; half *dq, *db, *dwo, *qk, *bi, *ga;
  const size_t nb = (size_t)heads * n * stride;
  CK(cudaMalloc(&x0, pairs * C * 2)); CK(cudaMalloc(&x1, pairs * C * 2)); CK(cudaMalloc(&x2, pairs * C * 2));
  CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&gb, C * 4));
  CK(cudaMalloc(&dq, wq.size() * 2)); CK(cudaMalloc(&db, wb.size() * 2)); CK(cudaMalloc(&dwo, wo.size() * 2));
  CK(cudaMalloc(&qk, (pairs + 128) * NQ * 2)); CK(cudaMalloc(&bi, nb * 2)); CK(cudaMalloc(&ga, pairs * C * 2));
  CK(cudaMemcpy(x0, hx.data(), pairs * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(gb, hg.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dq, wq.data(), wq.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dwo, wo.data(), wo.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemsetAsync(qk, 0, (pairs + 128) * NQ * 2, STREAM)); CK(cudaMemsetAsync(bi, 0, nb * 2, STREAM));
  const float scale = 1.f / sqrtf((float)D);
  auto chain = [&](bool gateOut, bool tr, __nv_bfloat16* x) {
    fl90::GATE_OUT = fl90::GateOut{}; fl90::GATE_OUT.want = gateOut;
    if (!gin90::run(true, (const float*)x, sc, of, dq, gb - 3 * C, qk, n, 0, pairs, tr, db, bi, heads, stride, tr, nullptr, nullptr, 0, SIZE_MAX)) { fprintf(stderr, "gin90 not taken\n"); exit(1); }
    fl90::run<half>(qk, bi, stride, ga, n, heads, (size_t)n, scale, nullptr, (size_t)n * heads * D, (size_t)heads * D);
    if (!gout90::run(true, ga, dwo, nullptr, (float*)x, n, 0, pairs, tr)) { fprintf(stderr, "gout90 not taken\n"); exit(1); }
    if (gateOut && !fl90::GATE_OUT.out) { fprintf(stderr, "the gated chain did not close\n"); exit(1); }
    fl90::GATE_OUT = fl90::GateOut{};
  };
  int bad = 0;
  std::vector<__nv_bfloat16> a(pairs * C), b(pairs * C);
  for (int tr = 0; tr < 2; ++tr) {
    CK(cudaMemcpyAsync(x1, x0, pairs * C * 2, cudaMemcpyDeviceToDevice, STREAM)); CK(cudaMemcpyAsync(x2, x0, pairs * C * 2, cudaMemcpyDeviceToDevice, STREAM));
    chain(false, tr, x1); chain(true, tr, x2);
    CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
    CK(cudaMemcpy(a.data(), x1, a.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), x2, b.size() * 2, cudaMemcpyDeviceToHost));
    double d = 0, den = 0; size_t nonfin = 0;
    for (size_t k = 0; k < a.size(); ++k) {
      const double u = __bfloat162float(a[k]), v = __bfloat162float(b[k]), o = __bfloat162float(hx[k]);
      d += (u - v) * (u - v); den += (u - o) * (u - o); nonfin += !std::isfinite(v);
    }
    const double rel = sqrt(d / den);
    const bool ok = rel < 3e-2 && !nonfin;
    printf("n %d %-8s relRMS of the update from the gate-inside chain's %.3e, non-finite %zu  %s\n", n, tr ? "columns" : "rows", rel, nonfin, ok ? "ok" : "FAILED");
    bad |= !ok;
    // the gate-out chain again, eight times: the same bits every time (goutg90K's warpgroups share one ring of stages, and a stage
    // read a phase early - the race its `issued` guards against - shows here as a different pair)
    size_t differ = 0;
    for (int rep = 0; rep < 8; ++rep) {
      CK(cudaMemcpyAsync(x1, x0, pairs * C * 2, cudaMemcpyDeviceToDevice, STREAM));
      chain(true, tr, x1);
      CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
      CK(cudaMemcpy(a.data(), x1, a.size() * 2, cudaMemcpyDeviceToHost));
      differ += memcmp(a.data(), b.data(), a.size() * 2) != 0;
    }
    printf("n %d %-8s the gate-out chain run again: %zu of 8 differ  %s\n", n, tr ? "columns" : "rows", differ, differ ? "FAILED" : "ok");
    bad |= differ != 0;
  }
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (int tr = 0; tr < 2; ++tr) {
    std::vector<float> t1, t2;
    for (int r = 0; r < reps; ++r)
      for (int arm = 0; arm < 2; ++arm) {
        CK(cudaEventRecord(e0, STREAM)); chain(arm, tr, arm ? x2 : x1); CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); (arm ? t2 : t1).push_back(ms);
      }
    std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
    printf("n %d %s: the gate inside %.3f ms, the gate out %.3f ms (%.2fx)\n", n, tr ? "columns" : "rows", t1[reps / 2], t2[reps / 2], t1[reps / 2] / t2[reps / 2]);
  }
  return bad;
}
