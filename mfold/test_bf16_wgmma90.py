#!/usr/bin/env python3
"""GPU edge-case, 0-ULP QK-norm/RoPE, and Hopper BF16 WGMMA GQA4 test (LF_MFOLD_FAST_90)."""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "af3/src/common.cuh"
#include "mfold/src/qwen3_fast.cuh"

using mfold_fast::bf16;

static void testQkNormExact(int rowsTotal, int cacheRows, int heads, int kvHeads) {
  const int D = 64;
  const int stride = (heads + 2 * kvHeads) * D;
  const int kStride = kvHeads * D;
  std::mt19937 rng(777u + (uint32_t)rowsTotal * 31u);
  std::normal_distribution<float> dist(0.f, 0.5f);
  std::vector<bf16> hQkv((size_t)rowsTotal * stride);
  std::vector<float> hQs(D), hKs(D);
  std::vector<float2> hCs((size_t)cacheRows * (D / 2));
  for (auto& v : hQkv) v = __float2bfloat16_rn(dist(rng));
  for (auto& v : hQs) v = 0.5f + fabs(dist(rng));
  for (auto& v : hKs) v = 0.5f + fabs(dist(rng));
  for (int r = 0; r < cacheRows; ++r) {
    for (int i = 0; i < D / 2; ++i) {
      float a = (float)r * powf(500000.f, -(float)(2 * i) / (float)D);
      hCs[(size_t)r * (D / 2) + i] = make_float2(cosf(a), sinf(a));
    }
  }
  bf16 *dQ1, *dQ2, *dK1, *dK2, *dV1, *dV2;
  float *dQs, *dKs;
  float2 *dCs;
  const size_t qBytes = hQkv.size() * 2, kvBytes = (size_t)rowsTotal * kStride * 2;
  CK(cudaMalloc(&dQ1, qBytes)); CK(cudaMalloc(&dQ2, qBytes));
  CK(cudaMalloc(&dK1, kvBytes)); CK(cudaMalloc(&dK2, kvBytes));
  CK(cudaMalloc(&dV1, kvBytes)); CK(cudaMalloc(&dV2, kvBytes));
  CK(cudaMalloc(&dQs, D * 4)); CK(cudaMalloc(&dKs, D * 4));
  CK(cudaMalloc(&dCs, hCs.size() * sizeof(float2)));
  CK(cudaMemcpy(dQ1, hQkv.data(), qBytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dQ2, hQkv.data(), qBytes, cudaMemcpyHostToDevice));
  CK(cudaMemset(dK1, 0xa5, kvBytes)); CK(cudaMemset(dK2, 0xa5, kvBytes));
  CK(cudaMemset(dV1, 0xa5, kvBytes)); CK(cudaMemset(dV2, 0xa5, kvBytes));
  CK(cudaMemcpy(dQs, hQs.data(), D * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dKs, hKs.data(), D * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dCs, hCs.data(), hCs.size() * sizeof(float2), cudaMemcpyHostToDevice));

  dim3 g((unsigned)rowsTotal, heads + 2 * kvHeads);
  mfold_fast::qkNormRopeStashBf16K<<<g, 64, D * sizeof(float), STREAM>>>(
      dQ1, dK1, dV1, dQs, dKs, dCs, rowsTotal, cacheRows, heads, kvHeads, D, 1e-6f);
  if (!mfold_fast::fast90::tryQkNormRopeStash(
          dQ2, dK2, dV2, dQs, dKs, dCs, rowsTotal, cacheRows, heads, kvHeads, D, 1e-6f)) {
    fprintf(stderr, "FAIL tryQkNormRopeStash returned false\n");
    std::exit(1);
  }
  CK(cudaStreamSynchronize(STREAM));

  auto cmpExact = [&](const char* tag, const bf16* a, const bf16* b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    if (memcmp(ha.data(), hb.data(), bytes) != 0) {
      fprintf(stderr, "FAIL qkNorm %s not 0-ULP bit-identical (rows=%d)\n", tag, rowsTotal);
      std::exit(1);
    }
  };
  cmpExact("Q", dQ1, dQ2, qBytes);
  cmpExact("K", dK1, dK2, kvBytes);
  cmpExact("V", dV1, dV2, kvBytes);
  cudaFree(dQ1); cudaFree(dQ2); cudaFree(dK1); cudaFree(dK2); cudaFree(dV1); cudaFree(dV2);
  cudaFree(dQs); cudaFree(dKs); cudaFree(dCs);
}

static void testAttnCase(const char* name, int B, int P, int L, int qRowOff, int qRows, int kvHeads) {
  const int heads = 4 * kvHeads, D = 64;
  const int cacheRows = P + L;
  const int rowsTot = B * cacheRows;
  const int qStride = (heads + 2 * kvHeads) * D;
  const int kStride = kvHeads * D;
  const float scale = 1.f / sqrtf((float)D);

  std::mt19937 rng(13579u + (uint32_t)P * 19u + (uint32_t)L * 7u + (uint32_t)qRowOff * 3u);
  std::normal_distribution<float> dist(0.f, 0.25f);
  std::vector<bf16> hQkv((size_t)rowsTot * qStride);
  std::vector<bf16> hK((size_t)rowsTot * kStride);
  std::vector<bf16> hV((size_t)rowsTot * kStride);
  for (auto& v : hQkv) v = __float2bfloat16_rn(dist(rng));
  for (auto& v : hK)   v = __float2bfloat16_rn(dist(rng));
  for (auto& v : hV)   v = __float2bfloat16_rn(dist(rng));

  const size_t outN = (size_t)B * qRows * heads * D;
  bf16 *dQkv, *dK, *dV, *dRef, *dGot1, *dGot2;
  CK(cudaMalloc(&dQkv, hQkv.size() * 2));
  CK(cudaMalloc(&dK, hK.size() * 2));
  CK(cudaMalloc(&dV, hV.size() * 2));
  CK(cudaMalloc(&dRef, outN * 2));
  CK(cudaMalloc(&dGot1, outN * 2));
  CK(cudaMalloc(&dGot2, outN * 2));
  CK(cudaMemcpy(dQkv, hQkv.data(), hQkv.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(dRef, 0xa5, outN * 2));
  CK(cudaMemset(dGot1, 0xa5, outN * 2));
  CK(cudaMemset(dGot2, 0xa5, outN * 2));

  dim3 grRef(blocks(qRows, 16), kvHeads, B);
  mfold_fast::flashGqa4TreeBf16K<<<grRef, 128, 0, STREAM>>>(
      dQkv, dK, dV, dRef, qRowOff, qRows, cacheRows, P, heads, kvHeads, qStride, scale);

  bool ok1 = mfold_fast::fast90::tryAttn(
      dQkv, dK, dV, dGot1, qRowOff, qRows, cacheRows, P, B, heads, kvHeads, D, qStride, scale);
  bool ok2 = mfold_fast::fast90::tryAttn(
      dQkv, dK, dV, dGot2, qRowOff, qRows, cacheRows, P, B, heads, kvHeads, D, qStride, scale);
  if (!ok1 || !ok2) {
    fprintf(stderr, "FAIL %s: tryAttn returned false on sm_90a\n", name);
    std::exit(1);
  }
  CK(cudaStreamSynchronize(STREAM));

  std::vector<bf16> r(outN), g1(outN), g2(outN);
  CK(cudaMemcpy(r.data(), dRef, outN * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(g1.data(), dGot1, outN * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(g2.data(), dGot2, outN * 2, cudaMemcpyDeviceToHost));
  if (memcmp(g1.data(), g2.data(), outN * 2) != 0) {
    fprintf(stderr, "FAIL %s: non-deterministic output\n", name);
    std::exit(1);
  }
  double s2 = 0, r2 = 0, mx = 0;
  for (size_t i = 0; i < outN; ++i) {
    float a = __bfloat162float(r[i]), b = __bfloat162float(g1[i]);
    if (std::isnan(b) || std::isinf(b)) {
      fprintf(stderr, "FAIL %s: NaN/Inf at %zu\n", name, i);
      std::exit(1);
    }
    double d = fabs((double)a - (double)b);
    if (d > mx) mx = d;
    s2 += d * d;
    r2 += (double)a * a;
  }
  double rel = (r2 > 0) ? sqrt(s2 / r2) : sqrt(s2);
  if (rel > 5e-3 || (r2 == 0 && mx > 0)) {
    fprintf(stderr, "FAIL %s: relL2=%.3e maxAbs=%.3e\n", name, rel, mx);
    std::exit(1);
  }
  cudaFree(dQkv); cudaFree(dK); cudaFree(dV); cudaFree(dRef); cudaFree(dGot1); cudaFree(dGot2);
}

int main() {
  int qkCases = 0, attnCases = 0;
  for (int rows : {1, 17, 69, 205, 608}) { testQkNormExact(rows, rows, 32, 8); ++qkCases; }
  testQkNormExact(8 * 73, 73, 32, 8); ++qkCases;

  if (mfold_fast::fast90::available()) {
    // Prefix + candidates (qRowOff=0, qRows=P+L), including P%32!=0, P%64!=0, qRows=1..608
    testAttnCase("tiny_1",   1,  1,   0, 0,   1, 8); ++attnCases;
    testAttnCase("tiny_7",   1,  5,   2, 0,   7, 8); ++attnCases;
    testAttnCase("edge_31",  1, 20,  11, 0,  31, 8); ++attnCases;
    testAttnCase("edge_32",  1, 21,  11, 0,  32, 8); ++attnCases;
    testAttnCase("edge_33",  1, 22,  11, 0,  33, 8); ++attnCases;
    testAttnCase("edge_63",  1, 45,  18, 0,  63, 8); ++attnCases;
    testAttnCase("edge_64",  1, 45,  19, 0,  64, 8); ++attnCases;
    testAttnCase("edge_65",  1, 45,  20, 0,  65, 8); ++attnCases;
    testAttnCase("L68_full", 1, 144, 68, 0, 212, 8); ++attnCases;
    testAttnCase("L68_last", 1, 144, 68, 143, 69, 8); ++attnCases;
    testAttnCase("L200_B1",  1, 408, 200, 0, 608, 8); ++attnCases;
    testAttnCase("L200_B8",  8, 408, 200, 0, 608, 8); ++attnCases;
    testAttnCase("L200_B8_last", 8, 408, 200, 407, 201, 8); ++attnCases;
    // Non-multiple of 32 P in last layer (checks P-1 own=-1 mixed with P+k own>=0 inside one warp!)
    testAttnCase("oddP_last", 2, 131, 47, 130, 48, 8); ++attnCases;
    // P == 0 edge case (tiles == 0, own >= 0 for all rows)
    testAttnCase("P0_edge",  1, 0, 35, 0, 35, 4); ++attnCases;
  }
  printf("PASS: qkNormExact=%d bf16Wgmma90=%d (available=%d)\n",
         qkCases, attnCases, (int)mfold_fast::fast90::available());
  return 0;
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_90a")
    ap.add_argument("--sanitizer", default="", help="optional compute-sanitizer tool (memcheck/synccheck)")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    arch_flag = (f"-gencode=arch=compute_{args.arch[3:]},code={args.arch}"
                 if args.arch.endswith("a") else f"-arch={args.arch}")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "test_bf16_wgmma90.cu")
        exe = Path(tmp, "test_bf16_wgmma90")
        src.write_text(HARNESS, encoding="utf-8")
        cmd = [nvcc, "-O3", "-std=c++17", arch_flag, "-DLF_MFOLD_FAST=1", "-DLF_MFOLD_FAST_90=1",
               f"-I{root}", str(src), "-lcublas", "-lcublasLt", "-o", str(exe)]
        subprocess.run(cmd, check=True)
        run_cmd = [str(exe)]
        if args.sanitizer:
            san = shutil.which("compute-sanitizer") or "/usr/local/cuda/bin/compute-sanitizer"
            run_cmd = [san, "--tool", args.sanitizer, "--error-exitcode=1", str(exe)]
        subprocess.run(run_cmd, check=True)


if __name__ == "__main__":
    main()
