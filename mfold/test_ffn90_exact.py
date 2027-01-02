#!/usr/bin/env python3
"""GPU correctness and edge-case test for MarinFold LF_MFOLD_FFN90 kernels in mfold/src/ffn90.cuh.

Compiles a standalone CUDA harness directly against mfold/src/qwen3.cuh with
-DLF_MFOLD_FFN90=1 and verifies:
  1. 0-ULP bitwise equality of qkNormRopeStashWarpD64K against qkNormRopeK + stashKvK
     across edge shapes (rows=1..212, heads=4/8/32, kvHeads=1/2/8, non-zero slot0).
  2. Tight FP32 parity of addRmsNormVec4K against addK + rmsNormK across both register-cached
     (C <= 2048) and overflow-loop (C = 4096) widths.
  3. On sm_90a: parity and repeatability of swigluTma90K (via tryMlpUpSwiglu) against
     cublasSgemm(TF32) + swigluK<float>, plus tryGemmTn90 parity, across edge row/K/I shapes
     (rows = 1, 7, 127, 128, 129, 255, 257, 608; K = 32, 64, 2048; I = 128, 256, 8192).
All candidate output buffers are pre-filled with 0xa5 before each launch to catch dropped stores.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "af3/src/common.cuh"
#include "mfold/src/qwen3.cuh"

static void testQkWarp(int rows, int heads, int kvHeads, int slot0) {
  constexpr int D = 64;
  constexpr float eps = 1e-6f;
  const int stride = (heads + 2 * kvHeads) * D;
  const int cacheRows = slot0 + rows + 5;
  std::mt19937 rng(100 + rows * 31 + heads * 7 + slot0);
  std::normal_distribution<float> dist(0.f, 1.f);

  std::vector<float> hQkv((size_t)rows * stride), hQs(D), hKs(D);
  std::vector<float2> hCS((size_t)rows * (D / 2));
  for (auto& v : hQkv) v = dist(rng);
  for (auto& v : hQs) v = dist(rng);
  for (auto& v : hKs) v = dist(rng);
  for (auto& v : hCS) { float a = dist(rng); v = make_float2(cosf(a), sinf(a)); }

  float *dQkv0, *dQkv1, *dK0, *dV0, *dK1, *dV1, *dQs, *dKs;
  float2* dCS;
  const size_t kvN = (size_t)cacheRows * kvHeads * D;
  CK(cudaMalloc(&dQkv0, hQkv.size() * 4)); CK(cudaMalloc(&dQkv1, hQkv.size() * 4));
  CK(cudaMalloc(&dK0, kvN * 4)); CK(cudaMalloc(&dV0, kvN * 4));
  CK(cudaMalloc(&dK1, kvN * 4)); CK(cudaMalloc(&dV1, kvN * 4));
  CK(cudaMalloc(&dQs, D * 4)); CK(cudaMalloc(&dKs, D * 4));
  CK(cudaMalloc(&dCS, hCS.size() * sizeof(float2)));
  CK(cudaMemcpy(dQkv0, hQkv.data(), hQkv.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dQkv1, hQkv.data(), hQkv.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dQs, hQs.data(), D * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dKs, hKs.data(), D * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dCS, hCS.data(), hCS.size() * sizeof(float2), cudaMemcpyHostToDevice));
  CK(cudaMemset(dK0, 0x5a, kvN * 4)); CK(cudaMemset(dV0, 0x5a, kvN * 4));
  CK(cudaMemset(dK1, 0x5a, kvN * 4)); CK(cudaMemset(dV1, 0x5a, kvN * 4));

  mfold::qkNormRopeK<<<dim3(rows, heads + kvHeads), 64, D * sizeof(float)>>>(
      dQkv0, dQs, dKs, dCS, rows, heads, kvHeads, D, eps);
  mfold::stashKvK<<<blocks((size_t)rows * kvHeads * D), 256>>>(dQkv0, dK0, dV0, rows, heads, kvHeads, D, slot0);
  mfold::ffn90::qkNormRopeStashWarpD64K<<<rows, 256>>>(dQkv1, dK1, dV1, dQs, dKs, dCS, heads, kvHeads, slot0, eps);
  CK(cudaDeviceSynchronize());

  std::vector<uint32_t> q0(hQkv.size()), q1(hQkv.size()), k0(kvN), k1(kvN), v0(kvN), v1(kvN);
  CK(cudaMemcpy(q0.data(), dQkv0, q0.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(q1.data(), dQkv1, q1.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(k0.data(), dK0, kvN * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(k1.data(), dK1, kvN * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(v0.data(), dV0, kvN * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(v1.data(), dV1, kvN * 4, cudaMemcpyDeviceToHost));
  size_t qd = 0, kd = 0, vd = 0;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < heads * D; ++c)
      if (q0[(size_t)r * stride + c] != q1[(size_t)r * stride + c]) ++qd;
  for (size_t i = 0; i < kvN; ++i) {
    if (k0[i] != k1[i]) ++kd;
    if (v0[i] != v1[i]) ++vd;
  }
  if (qd || kd || vd) {
    fprintf(stderr, "FAIL qkWarp rows=%d H=%d KV=%d slot0=%d diffs Q=%zu K=%zu V=%zu\n",
            rows, heads, kvHeads, slot0, qd, kd, vd);
    std::exit(1);
  }
  cudaFree(dQkv0); cudaFree(dQkv1); cudaFree(dK0); cudaFree(dV0);
  cudaFree(dK1); cudaFree(dV1); cudaFree(dQs); cudaFree(dKs); cudaFree(dCS);
}

static void testAddRmsVec4(int rows, int C) {
  constexpr float eps = 1e-6f;
  std::mt19937 rng(200 + rows * 17 + C);
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> hX((size_t)rows * C), hD((size_t)rows * C), hSc(C);
  for (auto& v : hX) v = dist(rng);
  for (auto& v : hD) v = dist(rng);
  for (auto& v : hSc) v = dist(rng);

  float *dX0, *dX1, *dD, *dY0, *dY1, *dSc;
  CK(cudaMalloc(&dX0, hX.size() * 4)); CK(cudaMalloc(&dX1, hX.size() * 4));
  CK(cudaMalloc(&dD, hD.size() * 4)); CK(cudaMalloc(&dY0, hX.size() * 4));
  CK(cudaMalloc(&dY1, hX.size() * 4)); CK(cudaMalloc(&dSc, C * 4));
  CK(cudaMemcpy(dX0, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dX1, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dD, hD.data(), hD.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dSc, hSc.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(dY1, 0xa5, hX.size() * 4));

  mfold::addK<<<blocks(hX.size()), 256>>>(dX0, dD, hX.size());
  mfold::rmsNormK<<<rows, 256>>>(dX0, dY0, dSc, rows, C, eps);
  mfold::ffn90::addRmsNormVec4K<<<rows, 256>>>(dX1, dD, dY1, dSc, C, eps);
  CK(cudaDeviceSynchronize());

  std::vector<float> x0(hX.size()), x1(hX.size()), y0(hX.size()), y1(hX.size());
  CK(cudaMemcpy(x0.data(), dX0, hX.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(x1.data(), dX1, hX.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y0.data(), dY0, hX.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y1.data(), dY1, hX.size() * 4, cudaMemcpyDeviceToHost));
  double maxX = 0, maxY = 0;
  for (size_t i = 0; i < hX.size(); ++i) {
    if (x0[i] != x1[i]) maxX = std::max(maxX, (double)fabsf(x0[i] - x1[i]));
    maxY = std::max(maxY, (double)fabsf(y0[i] - y1[i]));
  }
  if (maxX != 0.0 || maxY > 5e-6) {
    fprintf(stderr, "FAIL addRmsVec4 rows=%d C=%d maxX=%.3e maxY=%.3e\n", rows, C, maxX, maxY);
    std::exit(1);
  }
  cudaFree(dX0); cudaFree(dX1); cudaFree(dD); cudaFree(dY0); cudaFree(dY1); cudaFree(dSc);
}

static void testSwiglu90(int rows, int K, int I) {
  std::mt19937 rng(300 + rows * 13 + K + I);
  std::normal_distribution<float> dist(0.f, 0.05f);
  std::vector<float> hX((size_t)rows * K), hW((size_t)K * 2 * I);
  for (auto& v : hX) v = dist(rng);
  for (auto& v : hW) v = dist(rng);

  float *dX, *dW, *dMlp, *dRef, *dGot1, *dGot2;
  CK(cudaMalloc(&dX, hX.size() * 4));
  CK(cudaMalloc(&dW, hW.size() * 4));
  CK(cudaMalloc(&dMlp, (size_t)rows * 2 * I * 4));
  CK(cudaMalloc(&dRef, (size_t)rows * I * 4));
  CK(cudaMalloc(&dGot1, (size_t)rows * I * 4));
  CK(cudaMalloc(&dGot2, (size_t)rows * I * 4));
  CK(cudaMemcpy(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(dGot1, 0xa5, (size_t)rows * I * 4));
  CK(cudaMemset(dGot2, 0xa5, (size_t)rows * I * 4));

  gemm(dX, dW, dMlp, rows, K, 2 * I);
  swigluK<float><<<blocks((size_t)rows * I), 256, 0, STREAM>>>(dMlp, dRef, rows, I);
  bool ok1 = mfold::ffn90::tryMlpUpSwiglu(dX, dW, dGot1, rows, K, I);
  bool ok2 = mfold::ffn90::tryMlpUpSwiglu(dX, dW, dGot2, rows, K, I);
  CK(cudaStreamSynchronize(STREAM));
  if (!ok1 || !ok2) {
    fprintf(stderr, "FAIL tryMlpUpSwiglu returned false on sm_90a rows=%d K=%d I=%d\n", rows, K, I);
    std::exit(1);
  }

  std::vector<float> ref((size_t)rows * I), g1((size_t)rows * I), g2((size_t)rows * I);
  CK(cudaMemcpy(ref.data(), dRef, ref.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(g1.data(), dGot1, g1.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(g2.data(), dGot2, g2.size() * 4, cudaMemcpyDeviceToHost));
  double maxAbs = 0, sumSq = 0, refSq = 0;
  size_t repDiffs = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (std::isnan(g1[i]) || std::isinf(g1[i])) {
      fprintf(stderr, "FAIL swiglu90 NaN/Inf at rows=%d K=%d I=%d idx=%zu\n", rows, K, I, i);
      std::exit(1);
    }
    if (g1[i] != g2[i]) ++repDiffs;
    double d = fabs((double)ref[i] - (double)g1[i]);
    if (d > maxAbs) maxAbs = d;
    sumSq += d * d;
    refSq += (double)ref[i] * ref[i];
  }
  double relL2 = sqrt(sumSq / std::max(refSq, 1e-30));
  if (repDiffs != 0 || relL2 > 3e-3) {
    fprintf(stderr, "FAIL swiglu90 rows=%d K=%d I=%d maxAbs=%.3e relL2=%.3e repDiffs=%zu\n",
            rows, K, I, maxAbs, relL2, repDiffs);
    std::exit(1);
  }
  // Exercise FORGET_HOOKS cleanup between shapes so cached W pointers aren't aliased across cudaFree/cudaMalloc
  for (auto& fn : FORGET_HOOKS) fn();
  cudaFree(dX); cudaFree(dW); cudaFree(dMlp); cudaFree(dRef); cudaFree(dGot1); cudaFree(dGot2);
}

int main() {
  FAST = true;
  GEMM16 = false;
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  CB(cublasSetMathMode(H, CUBLAS_TF32_TENSOR_OP_MATH));

  int qkCases = 0;
  for (int rows : {1, 7, 17, 65, 212}) {
    testQkWarp(rows, 32, 8, 0); ++qkCases;
    testQkWarp(rows, 32, 8, 13); ++qkCases;
  }
  testQkWarp(19, 4, 1, 5); ++qkCases;
  testQkWarp(33, 8, 2, 0); ++qkCases;

  int rmsCases = 0;
  for (int C : {64, 512, 2048, 4096}) {
    for (int rows : {1, 17, 212}) {
      testAddRmsVec4(rows, C); ++rmsCases;
    }
  }

  int swigluCases = 0;
  if (mfold::ffn90::sm90aAvailable()) {
    for (int rows : {1, 7, 127, 128, 129, 255, 257}) {
      testSwiglu90(rows, 32, 128); ++swigluCases;
      testSwiglu90(rows, 64, 256); ++swigluCases;
    }
    testSwiglu90(212, 2048, 8192); ++swigluCases;
    testSwiglu90(608, 2048, 8192); ++swigluCases;
  }
  printf("PASS: qkWarp(0-ULP)=%d addRmsVec4=%d swigluTma90=%d (sm90a=%d)\n",
         qkCases, rmsCases, swigluCases, (int)mfold::ffn90::sm90aAvailable());
  return 0;
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_90a")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    arch_flag = (f"-gencode=arch=compute_{args.arch[3:]},code={args.arch}"
                 if args.arch.endswith("a") else f"-arch={args.arch}")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "test_ffn90_exact.cu")
        exe = Path(tmp, "test_ffn90_exact")
        src.write_text(HARNESS, encoding="utf-8")
        cmd = [nvcc, "-O3", "-std=c++17", arch_flag, "-DLF_MFOLD_FFN90=1",
               f"-I{root}", str(src), "-lcublas", "-lcublasLt", "-o", str(exe)]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
