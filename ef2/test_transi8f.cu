// transi8.cuh's fused transition (ti8f) against the two-kernel form it replaces (ti8's widening, cuBLAS's bf16 GEMM into the
// pair) and a float64 reference on sampled rows; times interleaved.
//   nvcc -std=c++17 -arch=sm_80 -O2 --default-stream per-thread -Iaf3/src ef2/test_transi8f.cu -o test-transi8f -lcublas -lcublasLt -ldl
//   ./test-transi8f [rows=262144] [reps=10]
#include "../af3/src/common.cuh"
#include "../af3/src/fusedtriangle.cuh"
#include "../af3/src/fused256.cuh"
#include "src/transi8.cuh"
int main(int argc, char** argv) {
  const size_t rows = argc > 1 ? atol(argv[1]) : 262144; const int reps = argc > 2 ? atoi(argv[2]) : 10, C = 256, I = 1024;
  using B16 = __nv_bfloat16;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  cublasHandle_t h; CB(cublasCreate(&h)); CB(cublasSetStream(h, STREAM));
  uint64_t s = 11;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<B16> hx((rows + 16) * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd();
  std::vector<half> w1((size_t)C * 2 * I), w2((size_t)I * C); std::vector<B16> w2b(w2.size());
  for (auto& v : w1) { float r = rnd(); v = __float2half(0.6f * r * r * r); }
  for (size_t i = 0; i < w2.size(); ++i) { float r = rnd(); float w = 0.3f * r * r * r + 0.01f * rnd(); w2b[i] = __float2bfloat16(w); w2[i] = __float2half(__bfloat162float(w2b[i])); }
  B16 *x0, *xr, *xf, *g, *dw2b; float *sc, *of; half *dw1, *dw2; unsigned char *dq, *dqf;
  CK(cudaMalloc(&x0, hx.size() * 2)); CK(cudaMalloc(&xr, hx.size() * 2)); CK(cudaMalloc(&xf, hx.size() * 2)); CK(cudaMalloc(&g, rows * I * 2));
  CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&dw1, w1.size() * 2)); CK(cudaMalloc(&dw2, w2.size() * 2)); CK(cudaMalloc(&dw2b, w2.size() * 2));
  CK(cudaMalloc(&dq, (size_t)(I / ti8::NC) * ti8::CHUNK)); CK(cudaMalloc(&dqf, ti8f::packedBytes(I)));
  CK(cudaMemcpy(x0, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dw1, w1.data(), w1.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw2, w2.data(), w2.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw2b, w2b.data(), w2.size() * 2, cudaMemcpyHostToDevice));
  ti8::quantiseW1(dw1, dq, I); ti8f::pack(dw1, dw2, dqf, I);
  smemAttr((ti8::transitionUpI8K<B16, B16>), (int)ti8::smem());
  const float one = 1.f;
  auto runRef = [&] {
    ti8::transitionUpI8K<B16, B16><<<(unsigned)((rows + ti8::R - 1) / ti8::R), 32 * ti8::WARPS, ti8::smem(), STREAM>>>((float*)xr, sc, of, dq, g, rows, I);
    CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)rows, I, &one, dw2b, CUDA_R_16BF, C, g, CUDA_R_16BF, I, &one, xr, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  };
  auto runF = [&] { ti8f::run<B16>((float*)xf, sc, of, dqf, rows, I); };
  auto reset = [&] { CK(cudaMemcpyAsync(xr, x0, hx.size() * 2, cudaMemcpyDeviceToDevice, STREAM)); CK(cudaMemcpyAsync(xf, x0, hx.size() * 2, cudaMemcpyDeviceToDevice, STREAM)); };
  reset(); runRef(); runF(); CK(cudaStreamSynchronize(STREAM)); CK(cudaGetLastError());
  std::vector<B16> hr(hx.size()), hf(hx.size());
  CK(cudaMemcpy(hr.data(), xr, hr.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hf.data(), xf, hf.size() * 2, cudaMemcpyDeviceToHost));
  size_t guardBad = 0; for (size_t i = rows * C; i < hx.size(); ++i) guardBad += __bfloat162float(hf[i]) != __bfloat162float(hx[i]);
  double nr = 0, nf = 0, den = 0, nb = 0;
  for (int t = 0; t < 48; ++t) {
    const size_t r = (t >= 40) ? rows - 1 - (t - 40) : (size_t)t * 7919 % rows;
    double m = 0, v = 0; for (int c = 0; c < C; ++c) m += __bfloat162float(hx[r * C + c]); m /= C;
    for (int c = 0; c < C; ++c) { double d = __bfloat162float(hx[r * C + c]) - m; v += d * d; } v = 1 / sqrt(v / C + 1e-5);
    std::vector<double> xn(C), gt(I), o(C, 0.0);
    for (int c = 0; c < C; ++c) xn[c] = (__bfloat162float(hx[r * C + c]) - m) * v * hs[c] + ho[c];
    for (int j = 0; j < I; ++j) {
      double a = 0, b = 0; for (int c = 0; c < C; ++c) { a += xn[c] * __half2float(w1[(size_t)c * 2 * I + j]); b += xn[c] * __half2float(w1[(size_t)c * 2 * I + I + j]); }
      gt[j] = a / (1 + exp(-a)) * b;
    }
    for (int j = 0; j < I; ++j) for (int c = 0; c < C; ++c) o[c] += gt[j] * __half2float(w2[(size_t)j * C + c]);
    for (int c = 0; c < C; ++c) {
      const double x = __bfloat162float(hx[r * C + c]), dr = __bfloat162float(hr[r * C + c]) - x, df = __bfloat162float(hf[r * C + c]) - x;
      nr += (dr - o[c]) * (dr - o[c]); nf += (df - o[c]) * (df - o[c]); nb += (dr - df) * (dr - df); den += o[c] * o[c];
    }
  }
  printf("transition rows %zu: the update's relRMS from float64  two kernels %.3e  fused %.3e  (between them %.3e); guard changed %zu\n", rows, sqrt(nr / den), sqrt(nf / den), sqrt(nb / den), guardBad);
  const int bad = !(sqrt(nf / den) < 8e-2) || guardBad;
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<float> t1, t2;
  for (int r = 0; r < reps; ++r)
    for (int arm = 0; arm < 2; ++arm) {
      CK(cudaEventRecord(e0, STREAM));
      if (arm) runF(); else runRef();
      CK(cudaEventRecord(e1, STREAM)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); (arm ? t2 : t1).push_back(ms);
    }
  std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
  printf("transition rows %zu: two kernels %.3f ms, fused %.3f ms (%.2fx)%s\n", rows, t1[reps / 2], t2[reps / 2], t1[reps / 2] / t2[reps / 2], bad ? "  FAILED" : "");
  return bad;
}
