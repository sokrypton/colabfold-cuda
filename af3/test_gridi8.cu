// gridi8.cuh's INT8 pair-attention input kernel against a float64 host reference (LN, the projection, the bias heads), both
// directions and a window; and its time against the f16 GEMM alone (cuBLAS on rows already normed) at a fold's size.
//   nvcc -std=c++17 -arch=sm_80 -O2 --default-stream per-thread -Iaf3/src af3/test_gridi8.cu -o test-gridi8 -lcublas -lcublasLt -ldl
//   ./test-gridi8 [n=512] [N=512]
#include "src/common.cuh"
#include "src/fusedtriangle.cuh"
#include "src/fused256.cuh"
#include "src/gridi8.cuh"
#ifndef TC
#define TC 256
#endif
constexpr int C = TC;
int main(int argc, char** argv) {
  const int nBig = argc > 1 ? atoi(argv[1]) : 512, N = argc > 2 ? atoi(argv[2]) : 512, heads = 4;
  using B16 = __nv_bfloat16;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 9; auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<half> hw((size_t)C * N), hb((size_t)C * 16);
  for (auto& v : hw) { float r = rnd(); v = __float2half(0.6f * r * r * r); }
  for (size_t i = 0; i < hb.size(); ++i) { float r = rnd(); hb[i] = __float2half((int)(i % 16) < heads ? 0.6f * r * r * r : 0.f); }
  std::vector<float> hs(C), ho(C); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd();
  half *w, *wb; float *sc, *of; unsigned char* wq;
  CK(cudaMalloc(&w, hw.size() * 2)); CK(cudaMalloc(&wb, hb.size() * 2)); CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&wq, gi8::packedBytes<C>(N)));
  CK(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(wb, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice));
  gi8::pack<C>(w, N, wb, wq);
  bool ok = true;
  for (int tr = 0; tr < 2; ++tr) {
    const int n = 37; const size_t P = (size_t)n * n, w0 = 5 * n, w1 = 23 * n;
    std::vector<B16> hx(P * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
    B16* x; half* out; float* raw; CK(cudaMalloc(&x, P * C * 2)); CK(cudaMalloc(&out, (w1 - w0 + 64) * N * 2)); CK(cudaMalloc(&raw, P * heads * 4));
    CK(cudaMemsetAsync(out, 0, (w1 - w0 + 64) * N * 2, STREAM)); CK(cudaMemsetAsync(raw, 0, P * heads * 4, STREAM));
    CK(cudaMemcpyAsync(x, hx.data(), P * C * 2, cudaMemcpyHostToDevice, STREAM));
    gi8::run<B16, C>((float*)x, sc, of, wq, out, raw, heads, n, tr, 0, P, w0, w1, N);
    CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
    std::vector<half> go((w1 - w0 + 64) * N); std::vector<float> gr(P * heads);
    CK(cudaMemcpy(go.data(), out, go.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(gr.data(), raw, gr.size() * 4, cudaMemcpyDeviceToHost));
    double d = 0, u = 0, db = 0, ub = 0; size_t guard = 0;
    for (size_t i = (w1 - w0) * N; i < go.size(); ++i) guard += __half2float(go[i]) != 0.f;
    std::vector<double> xn(C);
    for (size_t q = 0; q < P; ++q) {
      const size_t p = tr ? (q % n) * n + q / n : q;
      double mean = 0, var = 0; for (int k = 0; k < C; ++k) mean += __bfloat162float(hx[p * C + k]); mean /= C;
      for (int k = 0; k < C; ++k) { double v = __bfloat162float(hx[p * C + k]) - mean; var += v * v; } var /= C;
      for (int k = 0; k < C; ++k) xn[k] = (__bfloat162float(hx[p * C + k]) - mean) / sqrt(var + 1e-5) * hs[k] + ho[k];
      for (int h = 0; h < heads; ++h) { double y = 0; for (int k = 0; k < C; ++k) y += xn[k] * __half2float(hb[(size_t)k * 16 + h]); double e = gr[p * heads + h] - y; db += e * e; ub += y * y; }
      if (q < w0 || q >= w1) continue;
      for (int c = 0; c < N; ++c) { double y = 0; for (int k = 0; k < C; ++k) y += xn[k] * __half2float(hw[(size_t)k * N + c]); double e = __half2float(go[(q - w0) * N + c]) - y; d += e * e; u += y * y; }
    }
    printf("tr %d: q/k/v/gate relRMS %.3e, bias heads relRMS %.3e, written past the window %zu\n", tr, sqrt(d / u), sqrt(db / ub), guard);
    ok = ok && sqrt(d / u) < 2e-2 && sqrt(db / ub) < 2e-2 && guard == 0;
    cudaFree(x); cudaFree(out); cudaFree(raw);
  }
  {
    const int n = nBig; const size_t P = (size_t)n * n;
    B16* x; half *out, *xn, *y; float* raw; CK(cudaMalloc(&x, P * C * 2)); CK(cudaMalloc(&out, P * N * 2)); CK(cudaMalloc(&raw, P * heads * 4)); CK(cudaMalloc(&xn, P * C * 2)); CK(cudaMalloc(&y, P * N * 2));
    CK(cudaMemset(x, 0, P * C * 2)); CK(cudaMemset(xn, 0, P * C * 2));
    cublasLtHandle_t lt; CB(cublasLtCreate(&lt));
    cublasLtMatmulDesc_t op; CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasLtMatrixLayout_t la, lb, lc; CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, N, C, N)); CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, C, P, C)); CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, N, P, N));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref)); size_t wsz = 0; CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
    cublasLtMatmulHeuristicResult_t res; int got = 0; CB(cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &res, &got));
    const float one = 1.f, zero = 0.f;
    auto runG = [&] { CB(cublasLtMatmul(lt, op, &one, w, la, xn, lb, &zero, y, lc, y, lc, &res.algo, nullptr, 0, STREAM)); };
    auto run8 = [&](bool tr) { gi8::run<B16, C>((float*)x, sc, of, wq, out, raw, heads, n, tr, 0, P, 0, P, N); };
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); float best[3] = {1e9, 1e9, 1e9};
    runG(); run8(false);
    for (int round = 0; round < 5; ++round)
      for (int k = 0; k < 3; ++k) {
        CK(cudaEventRecord(e0, STREAM)); for (int r = 0; r < 10; ++r) { if (k == 0) runG(); else run8(k == 2); }
        CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); best[k] = std::min(best[k], ms / 10);
      }
    printf("n %d, N %d: the f16 GEMM alone (rows normed already) %.3f ms; int8 with its LN and bias %.3f ms, the column direction %.3f ms\n", n, N, best[0], best[1], best[2]);
  }
  printf(ok ? "ok\n" : "FAILED\n");
  return ok ? 0 : 1;
}
