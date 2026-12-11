// gin90.cuh's Hopper grid-attention projection against gridInK (mma.sync) on the same bf16 pair: q, k, v and gate and the bias heads -
// rows and columns (tr), the bias swapped or not, and a window's end; then the two timed, interleaved.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_gin90.cu -o test-gin90 -lcublas -lcublasLt -ldl
//   ./test-gin90 [n=512] [reps=20]
#include "src/common.cuh"
#include "src/fusedtransition.cuh"

int main(int argc, char** argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 512, reps = argc > 2 ? atoi(argv[2]) : 20, C = 128, NQ = 512, heads = 4, stride = (n + 7) / 8 * 8;
  const size_t pairs = (size_t)n * n;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 5;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<__nv_bfloat16> hx(pairs * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C), hg(C); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd(); for (auto& v : hg) v = rnd();
  std::vector<half> wq((size_t)C * NQ), wb((size_t)C * 16, __float2half(0.f));
  for (auto& v : wq) v = __float2half(0.15f * rnd());
  for (int k = 0; k < C; ++k) for (int h = 0; h < heads; ++h) wb[(size_t)k * 16 + h] = __float2half(0.2f * rnd());
  __nv_bfloat16* x; float *sc, *of, *gb; half *dq, *db, *o1, *o2, *b1, *b2;
  const size_t nb = (size_t)heads * n * stride;
  CK(cudaMalloc(&x, pairs * C * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&gb, C * 4));
  CK(cudaMalloc(&dq, wq.size() * 2)); CK(cudaMalloc(&db, wb.size() * 2));
  CK(cudaMalloc(&o1, (pairs + 128) * NQ * 2)); CK(cudaMalloc(&o2, (pairs + 128) * NQ * 2)); CK(cudaMalloc(&b1, nb * 2)); CK(cudaMalloc(&b2, nb * 2));
  CK(cudaMemcpy(x, hx.data(), pairs * C * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(gb, hg.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dq, wq.data(), wq.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
  int bad = 0;
  std::vector<half> a((pairs + 128) * NQ), b((pairs + 128) * NQ), ba(nb), bb(nb);
  struct Case { bool tr, swap, bias; size_t whi; const char* name; };
  const Case cases[] = { {false, false, true, SIZE_MAX, "rows, bias"}, {true, true, true, SIZE_MAX, "columns, bias swapped"},
                         {true, false, true, SIZE_MAX, "columns, bias"}, {false, true, true, SIZE_MAX, "rows, bias swapped"},
                         {false, false, true, (size_t)n * 101 + 37, "rows, bias, a window's end"}, {true, false, false, SIZE_MAX, "columns, no bias"} };
  for (const Case& c : cases) {
    CK(cudaMemsetAsync(o1, 0, (pairs + 128) * NQ * 2, STREAM)); CK(cudaMemsetAsync(o2, 0, (pairs + 128) * NQ * 2, STREAM));
    CK(cudaMemsetAsync(b1, 0, nb * 2, STREAM)); CK(cudaMemsetAsync(b2, 0, nb * 2, STREAM));
    const float* qb = gb - 3 * C;
    gridInAt<GI_WARPS, 64, 128>((const float*)x, sc, of, dq, qb, o1, n, 0, pairs, c.tr, c.bias ? db : nullptr, c.bias ? b1 : nullptr, heads, stride, c.swap, nullptr, nullptr, 0, c.whi);
    if (!gin90::run(true, (const float*)x, sc, of, dq, qb, o2, n, 0, pairs, c.tr, c.bias ? db : nullptr, c.bias ? b2 : nullptr, heads, stride, c.swap, nullptr, nullptr, 0, c.whi)) { fprintf(stderr, "not taken\n"); return 1; }
    CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
    CK(cudaMemcpy(a.data(), o1, a.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), o2, b.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ba.data(), b1, nb * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(bb.data(), b2, nb * 2, cudaMemcpyDeviceToHost));
    double d = 0, den = 0, dbi = 0, denb = 0; size_t zeroMismatch = 0;
    for (size_t k = 0; k < a.size(); ++k) { const double u = __half2float(a[k]), v = __half2float(b[k]); d += (u - v) * (u - v); den += u * u; zeroMismatch += (u == 0) != (v == 0); }
    for (size_t k = 0; k < nb; ++k) { const double u = __half2float(ba[k]), v = __half2float(bb[k]); dbi += (u - v) * (u - v); denb += u * u; }
    const double rel = sqrt(d / den), relb = denb > 0 ? sqrt(dbi / denb) : 0;
    const bool ok = rel < 2e-3 && relb < 2e-3 && zeroMismatch < a.size() / 100000 + 16;
    printf("%-28s q/k/v/gate relRMS from gridInK %.3e, bias %.3e, written-where-not %zu  %s\n", c.name, rel, relb, zeroMismatch, ok ? "ok" : "FAILED");
    bad |= !ok;
  }
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  for (int tr = 0; tr < 2; ++tr) {
    std::vector<float> t1, t2;
    for (int r = 0; r < reps; ++r)
      for (int arm = 0; arm < 2; ++arm) {
        CK(cudaEventRecord(e0, STREAM));
        if (arm) gin90::run(true, (const float*)x, sc, of, dq, gb - 3 * C, o2, n, 0, pairs, tr, db, b2, heads, stride, tr, nullptr, nullptr, 0, SIZE_MAX);
        else gridInAt<GI_WARPS, 64, 128>((const float*)x, sc, of, dq, gb - 3 * C, o1, n, 0, pairs, tr, db, b1, heads, stride, tr, nullptr, nullptr, 0, SIZE_MAX);
        CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); (arm ? t2 : t1).push_back(ms);
      }
    std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
    printf("n %d %s: gridInK %.3f ms, gin90 %.3f ms (%.2fx)\n", n, tr ? "columns" : "rows", t1[reps / 2], t2[reps / 2], t1[reps / 2] / t2[reps / 2]);
  }
  return bad;
}
