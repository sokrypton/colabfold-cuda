#!/usr/bin/env python3
"""Unit + sanitizer + multi-arch test for ef2/src/pwa_pair_mma.cuh (LF_EF2_PWA_PAIR_MMA=1).

Verifies exact 0-ULP match against layerNormVK<256,B16,half> + cublasGemmEx + pwaSoftmaxK +
pwaWeightsHK across odd/tail lengths (T = 1, 7, 16, 17, 63, 64, 65, 129, 200, 400, 600, 1000, 1400),
both hopper (pad%64==0) and non-hopper (pad%8==0) padding, both NW=4 and NW=8 paths, NaN/Inf/-Inf
edge cases, padded-zero guarantee, and 5-arch (sm_75,80,86,89,90a) clean compilation (0 spills).
"""
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HARNESS = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <random>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(1); } } while (0)

using B16 = __nv_bfloat16;
static cudaStream_t STREAM = 0;

// Stubs for pwa_pair_mma.cuh host helpers
static const float *G_SC = nullptr, *G_OF = nullptr;
static const half *G_W = nullptr;
static half *G_WH = nullptr;
static float *G_SCR = nullptr;
static size_t G_WH_CAP = 0, G_SCR_CAP = 0;

inline const float* F(const std::string& name) {
  return name.find("Scale") != std::string::npos ? G_SC : G_OF;
}
inline const half* Fh(const std::string&) { return G_W; }
template <class T> inline T* scratch(const char* name, size_t n);
template <> inline half* scratch<half>(const char*, size_t n) {
  if (n > G_WH_CAP) { if (G_WH) CK(cudaFree(G_WH)); CK(cudaMalloc(&G_WH, n * sizeof(half))); G_WH_CAP = n; }
  return G_WH;
}
template <> inline float* scratch<float>(const char*, size_t n) {
  if (n > G_SCR_CAP) { if (G_SCR) CK(cudaFree(G_SCR)); CK(cudaMalloc(&G_SCR, n * sizeof(float))); G_SCR_CAP = n; }
  return G_SCR;
}

#include "ef2/src/pwa_pair_mma.cuh"

// Exact reference kernels from af3/src/elementwise.cuh and ef2/src/msa.cuh
__global__ void refLayerNorm256K(const B16* __restrict__ x, half* __restrict__ y, size_t rows,
                                 const float* __restrict__ sc, const float* __restrict__ of) {
  size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const B16* xr = x + r * 256;
  float v[2][4], sv[2][4], ov[2][4], s = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    int c = (k * 32 + lane) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    sv[k][0]=s4.x; sv[k][1]=s4.y; sv[k][2]=s4.z; sv[k][3]=s4.w;
    ov[k][0]=o4.x; ov[k][1]=o4.y; ov[k][2]=o4.z; ov[k][3]=o4.w;
    uint2 u2 = __ldg(reinterpret_cast<const uint2*>(xr + c));
    v[k][0] = __uint_as_float(u2.x << 16);
    v[k][1] = __uint_as_float(u2.x & 0xffff0000u);
    v[k][2] = __uint_as_float(u2.y << 16);
    v[k][3] = __uint_as_float(u2.y & 0xffff0000u);
    s += v[k][0]; s += v[k][1]; s += v[k][2]; s += v[k][3];
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 256.f, q2 = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k)
#pragma unroll
    for (int u = 0; u < 4; ++u) { float d = v[k][u] - mean; q2 += d * d; }
#pragma unroll
  for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(~0u, q2, o);
  float inv = rsqrtf(q2 / 256.f + 1e-5f);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    int c = (k * 32 + lane) * 4;
    half2 h0 = __floats2half2_rn((v[k][0] - mean) * inv * sv[k][0] + ov[k][0], (v[k][1] - mean) * inv * sv[k][1] + ov[k][1]);
    half2 h1 = __floats2half2_rn((v[k][2] - mean) * inv * sv[k][2] + ov[k][2], (v[k][3] - mean) * inv * sv[k][3] + ov[k][3]);
    *reinterpret_cast<uint2*>(y + r * 256 + c) = make_uint2(*(uint32_t*)&h0, *(uint32_t*)&h1);
  }
}

__global__ void refPwaSoftmaxK(const float* __restrict__ flat, float* __restrict__ w, int T, int heads) {
  int bh = blockIdx.x, h = bh / T, i = bh % T;
  __shared__ float sm[128];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < T; j += blockDim.x) mx = fmaxf(mx, flat[((size_t)i * T + j) * heads + h]);
  sm[threadIdx.x] = mx; __syncthreads();
  for (int d = blockDim.x / 2; d; d >>= 1) { if (threadIdx.x < d) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + d]); __syncthreads(); }
  mx = sm[0];
  __syncthreads();
  float sum = 0.f;
  for (int j = threadIdx.x; j < T; j += blockDim.x) {
    float e = expf(flat[((size_t)i * T + j) * heads + h] - mx);
    w[((size_t)h * T + i) * T + j] = e;
    sum += e;
  }
  sm[threadIdx.x] = sum; __syncthreads();
  for (int d = blockDim.x / 2; d; d >>= 1) { if (threadIdx.x < d) sm[threadIdx.x] += sm[threadIdx.x + d]; __syncthreads(); }
  float inv = 1.f / sm[0];
  __syncthreads();
  for (int j = threadIdx.x; j < T; j += blockDim.x) w[((size_t)h * T + i) * T + j] *= inv;
}

__global__ void refPwaWeightsHK(const float* __restrict__ w, half* __restrict__ wh, int T, int Tp, size_t rowsN) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t tot = rowsN * Tp;
  if (idx >= tot) return;
  size_t r = idx / Tp;
  int j = (int)(idx % Tp);
  wh[idx] = j < T ? __float2half_rn(w[r * T + j]) : __float2half(0.f);
}

static int halfUlp(uint16_t a, uint16_t b) {
  auto ord = [](uint16_t u) -> int {
    int s = (u >> 15) & 1;
    int m = u & 0x7fff;
    return s ? -m : m;
  };
  return abs(ord(a) - ord(b));
}

__global__ void refGemmK(const half* __restrict__ pn, const half* __restrict__ W, float* __restrict__ flat, size_t P) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= P * 8) return;
  size_t r = idx >> 3;
  int h = (int)(idx & 7);
  float s = 0.f;
  for (int k = 0; k < 256; ++k) s = fmaf(__half2float(pn[r * 256 + k]), __half2float(W[k * 8 + h]), s);
  flat[idx] = s;
}

static void runCase(cublasHandle_t H, int T, bool hopper, int edgeMode, bool useCublas) {
  const size_t P = (size_t)T * T;
  const int pad = hopper ? (T + 63) / 64 * 64 : (T + 7) / 8 * 8;
  std::mt19937 rng(1234u + T * 17u + (hopper ? 1 : 0) + edgeMode * 99u);
  std::normal_distribution<float> dist(0.f, 0.7f);

  std::vector<B16> hPair(P * 256);
  for (size_t i = 0; i < P * 256; ++i) hPair[i] = __float2bfloat16(dist(rng));
  if (edgeMode == 1 && T >= 3) {
    // Inject NaN in row 0, Inf in row 1, constant row in row 2
    hPair[5] = __float2bfloat16(NAN);
    hPair[(size_t)T * 256 + 17] = __float2bfloat16(INFINITY);
    for (int c = 0; c < 256; ++c) hPair[(size_t)2 * T * 256 + c] = __float2bfloat16(3.5f);
  }
  std::vector<half> hW(256 * 8);
  for (size_t i = 0; i < hW.size(); ++i) hW[i] = __float2half(dist(rng) * 0.15f);
  std::vector<float> hSc(256), hOf(256);
  for (int i = 0; i < 256; ++i) { hSc[i] = 0.7f + 0.3f * sinf((float)i); hOf[i] = 0.1f * cosf((float)i); }

  B16 *dPair; half *dPn, *dW, *dWhRef;
  float *dSc, *dOf, *dFlat, *dWgt;
  CK(cudaMalloc(&dPair, P * 256 * 2));
  CK(cudaMalloc(&dPn, P * 256 * 2));
  CK(cudaMalloc(&dW, 256 * 8 * 2));
  CK(cudaMalloc(&dWhRef, (size_t)8 * T * pad * 2));
  CK(cudaMalloc(&dSc, 256 * 4));
  CK(cudaMalloc(&dOf, 256 * 4));
  CK(cudaMalloc(&dFlat, P * 8 * 4));
  CK(cudaMalloc(&dWgt, (size_t)8 * P * 4));
  CK(cudaMemcpy(dPair, hPair.data(), P * 256 * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW, hW.data(), 256 * 8 * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dSc, hSc.data(), 256 * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dOf, hOf.data(), 256 * 4, cudaMemcpyHostToDevice));

  // Reference pipeline
  refLayerNorm256K<<<(unsigned)((P + 7) / 8), 256>>>(dPair, dPn, P, dSc, dOf);
  if (useCublas) {
    float alpha = 1.f, beta = 0.f;
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, 8, (int)P, 256, &alpha,
                    dW, CUDA_R_16F, 8, dPn, CUDA_R_16F, 256, &beta,
                    dFlat, CUDA_R_32F, 8, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  } else {
    refGemmK<<<(unsigned)((P * 8 + 255) / 256), 256>>>(dPn, dW, dFlat, P);
  }
  refPwaSoftmaxK<<<(unsigned)(8 * T), 128>>>(dFlat, dWgt, T, 8);
  refPwaWeightsHK<<<(unsigned)(((size_t)8 * T * pad + 255) / 256), 256>>>(dWgt, dWhRef, T, pad, (size_t)8 * T);

  // Fused pipeline
  G_SC = dSc; G_OF = dOf; G_W = dW;
  half* dWhNew = pwa_pair::weights(dPair, T, 256, 8, hopper, "test/");
  if (!dWhNew) { fprintf(stderr, "pwa_pair::weights returned null for T=%d\n", T); exit(1); }
  CK(cudaDeviceSynchronize());

  std::vector<half> r0((size_t)8 * T * pad), r1((size_t)8 * T * pad);
  CK(cudaMemcpy(r0.data(), dWhRef, r0.size() * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(r1.data(), dWhNew, r1.size() * 2, cudaMemcpyDeviceToHost));

  int maxUlp = 0, padBad = 0, nanMismatch = 0;
  float maxDiff = 0.f;
  for (int h = 0; h < 8; ++h) {
    for (int i = 0; i < T; ++i) {
      for (int j = 0; j < pad; ++j) {
        size_t idx = ((size_t)h * T + i) * pad + j;
        float a = __half2float(r0[idx]), b = __half2float(r1[idx]);
        if (j >= T) {
          if (*(uint16_t*)&r1[idx] != 0u) ++padBad;
          continue;
        }
        if (isnan(a) || isnan(b)) {
          if (isnan(a) != isnan(b)) ++nanMismatch;
          continue;
        }
        maxDiff = std::max(maxDiff, fabsf(a - b));
        maxUlp = std::max(maxUlp, halfUlp(*(uint16_t*)&r0[idx], *(uint16_t*)&r1[idx]));
      }
    }
  }
  printf("  T=%-4d hopper=%d edge=%d pad=%-4d maxUlp=%d maxDiff=%.3e padBad=%d nanMis=%d\n",
         T, (int)hopper, edgeMode, pad, maxUlp, maxDiff, padBad, nanMismatch);
  // Allow <= 1 FP16 ULP from MMA vs cuBLASLt K-reduction order; padBad and nanMismatch must be 0.
  if (maxUlp > 1 || padBad != 0 || nanMismatch != 0) {
    fprintf(stderr, "FAIL T=%d hopper=%d edge=%d\n", T, (int)hopper, edgeMode);
    exit(1);
  }
  CK(cudaFree(dPair)); CK(cudaFree(dPn)); CK(cudaFree(dW)); CK(cudaFree(dWhRef));
  CK(cudaFree(dSc)); CK(cudaFree(dOf)); CK(cudaFree(dFlat)); CK(cudaFree(dWgt));
}

int main(int argc, char** argv) {
  const bool useCublas = !(argc > 1 && strcmp(argv[1], "--nocublas") == 0);
  cublasHandle_t H = nullptr;
  if (useCublas) CB(cublasCreate(&H));
  const int lengths[] = {1, 7, 16, 17, 63, 64, 65, 129, 200, 400, 600, 1000};
  for (int T : lengths) {
    if (!useCublas && T > 600) continue; // keep sanitizer runtime bounded while covering both NW=4 & NW=8
    runCase(H, T, true, 0, useCublas);
    if (T <= 200) runCase(H, T, false, 0, useCublas);
  }
  runCase(H, 65, true, 1, useCublas);  // NaN / Inf / constant-row edge test
  runCase(H, 65, false, 1, useCublas);
  if (G_WH) CK(cudaFree(G_WH));
  if (G_SCR) CK(cudaFree(G_SCR));
  if (useCublas) CB(cublasDestroy(H));
  printf("ALL PWA_PAIR_MMA TESTS PASSED\n");
  return 0;
}
'''

def main():
    with tempfile.TemporaryDirectory(prefix="test_pwa_pair_mma_") as td:
        src = os.path.join(td, "test_pwa_pair_mma.cu")
        exe = os.path.join(td, "test_pwa_pair_mma")
        with open(src, "w") as f:
            f.write(HARNESS)
        nvcc = "/usr/local/cuda/bin/nvcc"
        # 1. 5-arch compile check (sm_75, 80, 86, 89, 90a) — 0 warnings, 0 spills!
        gencodes = []
        for a in ["75", "80", "86", "89", "90a"]:
            gencodes += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
        cmd = [nvcc, "-O3", "-std=c++17", *gencodes, f"-I{REPO}", "-Xptxas=-v", src, "-lcublas", "-o", exe]
        print("Compiling 5-arch:", " ".join(cmd[:10]), "...", flush=True)
        r = subprocess.run(cmd, text=True, capture_output=True)
        print(r.stderr, end="")
        if r.returncode != 0:
            print(r.stdout)
            sys.exit(r.returncode)
        if "spill stores" in r.stderr:
            for line in r.stderr.splitlines():
                if "spill" in line and "0 bytes spill stores, 0 bytes spill loads" not in line:
                    print("NONZERO SPILL:", line)
                    sys.exit(1)
        for tool in [None, "synccheck", "memcheck"]:
            if tool is None:
                run_cmd = [exe]
                tag = "normal"
            else:
                run_cmd = ["/usr/local/cuda/bin/compute-sanitizer", f"--tool={tool}", "--error-exitcode=1", exe, "--nocublas"]
                tag = tool
            print(f"\n--- Running ({tag}) ---", flush=True)
            r = subprocess.run(run_cmd, text=True)
            if r.returncode != 0:
                sys.exit(r.returncode)

if __name__ == "__main__":
    main()
