#!/usr/bin/env python3
"""Standalone edge-case & sanitizer unit test for LF_EF2_DENOISER_PAIR16 kernels:
- joinPairRelNorm256HK vs joinPairRelNorm256K (FP32 -> half exact rounding, z16=false/true)
- pairFlashBiasAll16K vs per-block pairFlashBias16K + bias (nb=1,3,4,5,12,16; T=1,7,31,32,33,67; whole & sharded rlo>0)
"""
import argparse, os, subprocess, sys, tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

struct RelIdx {
  const int *asym, *ri, *ti, *ent, *sym;
  const float* Wt;
};
__device__ __forceinline__ int relResOffset(RelIdx, int ri, int rj, int) { return ri - rj; }

__global__ void __launch_bounds__(256, 4)
joinPairRelNorm256K_ref(const float* __restrict__ z, RelIdx rel, float* __restrict__ out,
                        const float* __restrict__ scale, const float* __restrict__ offset,
                        size_t p0, size_t n, int T, bool z16 = false) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  if (row >= n) return;
  int lane = threadIdx.x & 31;
  size_t p = p0 + row;
  int i = (int)(p / (size_t)T), j = (int)(p % (size_t)T);
  const int rb = 32, cb = 2, w = 2 * rb + 2;
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  int ai = __ldg(rel.asym + i), aj = __ldg(rel.asym + j);
  int ri = __ldg(rel.ri + i), rj = __ldg(rel.ri + j);
  bool sameChain = ai == aj, sameRes = ri == rj, sameEnt = __ldg(rel.ent + i) == __ldg(rel.ent + j);
  int b0 = sameChain ? clip(relResOffset(rel, ri, rj, j) + rb, 2 * rb) : 2 * rb + 1;
  int b1 = sameChain && sameRes ? clip(__ldg(rel.ti + i) - __ldg(rel.ti + j) + rb, 2 * rb) : 2 * rb + 1;
  int b3 = sameChain ? 2 * cb + 1 : clip(__ldg(rel.sym + i) - __ldg(rel.sym + j) + cb, 2 * cb);
  const float* w0 = rel.Wt + (size_t)b0 * 256;
  const float* w1 = rel.Wt + (size_t)(w + b1) * 256;
  const float* w2 = rel.Wt + (size_t)(2 * w) * 256;
  const float* w3 = rel.Wt + (size_t)(2 * w + 1 + b3) * 256;
  float xv[16], s = 0.f;
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = z16 ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(z) + p * 256 + c))
                  : __ldg(z + p * 256 + c);
    xv[k] = v; s += v;
  }
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = __ldg(w0 + c) + __ldg(w1 + c) + __ldg(w3 + c);
    if (sameEnt) v += __ldg(w2 + c);
    xv[8 + k] = v; s += v;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 512.f, v = 0.f;
  for (int k = 0; k < 16; ++k) { float d = xv[k] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / 512.f + 1e-5f);
  float* yr = out + row * 512;
  for (int k = 0; k < 16; ++k) {
    int c = k * 32 + lane;
    yr[c] = (xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
  }
}

__global__ void __launch_bounds__(256, 4)
joinPairRelNorm256HK(const float* __restrict__ z, RelIdx rel, half* __restrict__ out,
                     const float* __restrict__ scale, const float* __restrict__ offset,
                     size_t p0, size_t n, int T, bool z16 = false) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  if (row >= n) return;
  int lane = threadIdx.x & 31;
  size_t p = p0 + row;
  int i = (int)(p / (size_t)T), j = (int)(p % (size_t)T);
  const int rb = 32, cb = 2, w = 2 * rb + 2;
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  int ai = __ldg(rel.asym + i), aj = __ldg(rel.asym + j);
  int ri = __ldg(rel.ri + i), rj = __ldg(rel.ri + j);
  bool sameChain = ai == aj, sameRes = ri == rj, sameEnt = __ldg(rel.ent + i) == __ldg(rel.ent + j);
  int b0 = sameChain ? clip(relResOffset(rel, ri, rj, j) + rb, 2 * rb) : 2 * rb + 1;
  int b1 = sameChain && sameRes ? clip(__ldg(rel.ti + i) - __ldg(rel.ti + j) + rb, 2 * rb) : 2 * rb + 1;
  int b3 = sameChain ? 2 * cb + 1 : clip(__ldg(rel.sym + i) - __ldg(rel.sym + j) + cb, 2 * cb);
  const float* w0 = rel.Wt + (size_t)b0 * 256;
  const float* w1 = rel.Wt + (size_t)(w + b1) * 256;
  const float* w2 = rel.Wt + (size_t)(2 * w) * 256;
  const float* w3 = rel.Wt + (size_t)(2 * w + 1 + b3) * 256;
  float xv[16], s = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = z16 ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(z) + p * 256 + c))
                  : __ldg(z + p * 256 + c);
    xv[k] = v; s += v;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = __ldg(w0 + c) + __ldg(w1 + c) + __ldg(w3 + c);
    if (sameEnt) v += __ldg(w2 + c);
    xv[8 + k] = v; s += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 512.f, v = 0.f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) { float d = xv[k] - mean; v += d * d; }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / 512.f + 1e-5f);
  half* yr = out + row * 512;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    int c = k * 32 + lane;
    yr[c] = __float2half((xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
  }
}

struct BiasPtrs16 {
  half* p[16];
  __device__ __forceinline__ half* at(int b) const {
    switch (b) {
      case 0: return p[0];  case 1: return p[1];  case 2: return p[2];  case 3: return p[3];
      case 4: return p[4];  case 5: return p[5];  case 6: return p[6];  case 7: return p[7];
      case 8: return p[8];  case 9: return p[9];  case 10: return p[10]; case 11: return p[11];
      case 12: return p[12]; case 13: return p[13]; case 14: return p[14]; default: return p[15];
    }
  }
};
__global__ void __launch_bounds__(256)
pairFlashBiasAll16K(const float* __restrict__ pbAll, const float* __restrict__ bias, BiasPtrs16 dsts,
                    int nb, size_t p0, size_t n, int T, int stride, int rlo, int rows) {
  __shared__ float tile[32][65];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t pbase = (size_t)blockIdx.x * 32;
  const size_t cols = (size_t)nb * 16;
  const int rBase = tid >> 4, c4 = (tid & 15) * 4;
  const bool valid = (pbase + lane < n);
  int i = 0, j = 0;
  if (valid) {
    const size_t p = p0 + pbase + lane;
    i = (int)(p / (size_t)T) - rlo;
    j = (int)(p % (size_t)T);
  }
  const int bi = warp >> 1, hOff = (warp & 1) * 8;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int g = (nb - b0 < 4) ? (nb - b0) : 4;
    if (c4 < g * 16) {
      const size_t col = (size_t)b0 * 16 + c4;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int r = rBase + 16 * k;
        if (pbase + r < n) {
          const float4 v = *reinterpret_cast<const float4*>(pbAll + (pbase + r) * cols + col);
          tile[r][c4 + 0] = v.x;
          tile[r][c4 + 1] = v.y;
          tile[r][c4 + 2] = v.z;
          tile[r][c4 + 3] = v.w;
        }
      }
    }
    __syncthreads();
    if (valid && bi < g) {
      const int b = b0 + bi;
      half* out = dsts.at(b);
      const int tc0 = bi * 16 + hOff;
      const size_t rowBase = (size_t)i * stride + j;
      const size_t headStride = (size_t)rows * stride;
#pragma unroll
      for (int hk = 0; hk < 8; ++hk) {
        const int h = hOff + hk;
        const float v = tile[lane][tc0 + hk] + __ldg(bias + b * 16 + h);
        out[(size_t)h * headStride + rowBase] = __float2half(v * 1.4426950408889634f);
      }
    }
    if (b0 + 4 < nb) __syncthreads();
  }
}

static void testJoin(int T, size_t p0, size_t n, bool z16) {
  std::mt19937 rng(42u + (uint32_t)T * 17u + (uint32_t)p0 + (uint32_t)z16);
  std::normal_distribution<float> dist(0.f, 0.5f);
  const size_t P = (size_t)T * T;
  const int wtRows = 2 * 66 + 1 + 6;
  std::vector<int> asym(T), ri(T), ti(T), ent(T), sym(T);
  for (int i = 0; i < T; ++i) { asym[i] = i / 11; ri[i] = i; ti[i] = i % 3; ent[i] = i / 11; sym[i] = i % 2; }
  std::vector<float> hWt((size_t)wtRows * 256), hSc(512), hOff(512);
  for (auto& v : hWt) v = dist(rng);
  for (auto& v : hSc) v = 0.5f + fabsf(dist(rng));
  for (auto& v : hOff) v = dist(rng);
  float *dZ = nullptr, *dWt, *dSc, *dOff, *dRef; half* dGot;
  int *dAsym, *dRi, *dTi, *dEnt, *dSym;
  if (z16) {
    std::vector<__nv_bfloat16> hz(P * 256);
    for (auto& v : hz) v = __float2bfloat16_rn(dist(rng));
    CK(cudaMalloc(&dZ, P * 256 * 2));
    CK(cudaMemcpy(dZ, hz.data(), P * 256 * 2, cudaMemcpyHostToDevice));
  } else {
    std::vector<float> hz(P * 256);
    for (auto& v : hz) v = dist(rng);
    CK(cudaMalloc(&dZ, P * 256 * 4));
    CK(cudaMemcpy(dZ, hz.data(), P * 256 * 4, cudaMemcpyHostToDevice));
  }
  CK(cudaMalloc(&dAsym, T * 4)); CK(cudaMalloc(&dRi, T * 4)); CK(cudaMalloc(&dTi, T * 4));
  CK(cudaMalloc(&dEnt, T * 4)); CK(cudaMalloc(&dSym, T * 4));
  CK(cudaMemcpy(dAsym, asym.data(), T * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dRi, ri.data(), T * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dTi, ti.data(), T * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dEnt, ent.data(), T * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dSym, sym.data(), T * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dWt, hWt.size() * 4)); CK(cudaMalloc(&dSc, 512 * 4)); CK(cudaMalloc(&dOff, 512 * 4));
  CK(cudaMemcpy(dWt, hWt.data(), hWt.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dSc, hSc.data(), 512 * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dOff, hOff.data(), 512 * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&dRef, n * 512 * 4)); CK(cudaMalloc(&dGot, n * 512 * 2));
  RelIdx rel{dAsym, dRi, dTi, dEnt, dSym, dWt};
  joinPairRelNorm256K_ref<<<(unsigned)((n + 7) / 8), 256>>>(dZ, rel, dRef, dSc, dOff, p0, n, T, z16);
  joinPairRelNorm256HK<<<(unsigned)((n + 7) / 8), 256>>>(dZ, rel, dGot, dSc, dOff, p0, n, T, z16);
  CK(cudaDeviceSynchronize());
  std::vector<float> ref(n * 512); std::vector<half> got(n * 512);
  CK(cudaMemcpy(ref.data(), dRef, n * 512 * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got.data(), dGot, n * 512 * 2, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n * 512; ++i) {
    uint16_t a = __half_as_ushort(__float2half(ref[i]));
    uint16_t b = __half_as_ushort(got[i]);
    if (a != b) {
      fprintf(stderr, "FAIL joinPairRelNorm256HK T=%d p0=%zu n=%zu z16=%d idx=%zu %04x!=%04x\n",
              T, p0, n, (int)z16, i, a, b);
      std::exit(1);
    }
  }
  cudaFree(dZ); cudaFree(dAsym); cudaFree(dRi); cudaFree(dTi); cudaFree(dEnt); cudaFree(dSym);
  cudaFree(dWt); cudaFree(dSc); cudaFree(dOff); cudaFree(dRef); cudaFree(dGot);
}

static void testBiasAll(int T, int nb, int rlo, int rows) {
  std::mt19937 rng(123u + (uint32_t)T * 31u + (uint32_t)nb * 7u + (uint32_t)rlo);
  std::normal_distribution<float> dist(0.f, 1.5f);
  const int stride = (T + 7) / 8 * 8;
  const size_t pBeg = (size_t)rlo * T, pEnd = (size_t)(rlo + rows) * T;
  const size_t tot = pEnd - pBeg;
  const size_t chunk = std::min<size_t>(tot, 101); // force multiple odd-sized chunks!
  std::vector<float> hPb(tot * nb * 16), hBias(nb * 16);
  for (auto& v : hPb) v = dist(rng);
  for (auto& v : hBias) v = dist(rng);
  float *dPb, *dBias;
  CK(cudaMalloc(&dPb, hPb.size() * 4)); CK(cudaMalloc(&dBias, hBias.size() * 4));
  CK(cudaMemcpy(dPb, hPb.data(), hPb.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dBias, hBias.data(), hBias.size() * 4, cudaMemcpyHostToDevice));
  BiasPtrs16 dsts{};
  const size_t elemPerB = (size_t)16 * rows * stride;
  for (int b = 0; b < nb; ++b) {
    CK(cudaMalloc(&dsts.p[b], elemPerB * 2));
    CK(cudaMemset(dsts.p[b], 0, elemPerB * 2));
  }
  for (size_t off = 0; off < tot; off += chunk) {
    size_t n = std::min(chunk, tot - off);
    pairFlashBiasAll16K<<<(unsigned)((n + 31) / 32), 256>>>(
        dPb + off * nb * 16, dBias, dsts, nb, pBeg + off, n, T, stride, rlo, rows);
  }
  CK(cudaDeviceSynchronize());
  std::vector<half> got(elemPerB);
  for (int b = 0; b < nb; ++b) {
    CK(cudaMemcpy(got.data(), dsts.p[b], elemPerB * 2, cudaMemcpyDeviceToHost));
    for (int h = 0; h < 16; ++h) {
      for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < stride; ++j) {
          uint16_t g = __half_as_ushort(got[((size_t)h * rows + i) * stride + j]);
          uint16_t exp = 0;
          if (j < T) {
            size_t loc = (size_t)i * T + j;
            float v = hPb[loc * nb * 16 + b * 16 + h] + hBias[b * 16 + h];
            exp = __half_as_ushort(__float2half(v * 1.4426950408889634f));
          }
          if (g != exp) {
            fprintf(stderr, "FAIL pairFlashBiasAll16K T=%d nb=%d rlo=%d b=%d h=%d i=%d j=%d %04x!=%04x\n",
                    T, nb, rlo, b, h, i, j, g, exp);
            std::exit(1);
          }
        }
      }
    }
    cudaFree(dsts.p[b]);
  }
  cudaFree(dPb); cudaFree(dBias);
}

int main() {
  int jCases = 0, bCases = 0;
  for (int z16 : {0, 1}) {
    testJoin(1, 0, 1, z16); ++jCases;
    testJoin(7, 3, 25, z16); ++jCases;
    testJoin(33, 17, 131, z16); ++jCases;
  }
  for (int nb : {1, 3, 4, 5, 12, 16}) {
    testBiasAll(1, nb, 0, 1); ++bCases;
    testBiasAll(7, nb, 0, 7); ++bCases;
    testBiasAll(31, nb, 0, 31); ++bCases;
    testBiasAll(33, nb, 5, 17); ++bCases;
    testBiasAll(67, nb, 13, 29); ++bCases;
  }
  printf("PASS: joinPairRelNorm256HK=%d pairFlashBiasAll16K=%d (0-ULP bit-exact)\n", jCases, bCases);
  return 0;
}
"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanitizer", choices=["none", "memcheck", "synccheck"], default="none")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        cu = os.path.join(d, "test_denoiser_pair16.cu")
        exe = os.path.join(d, "test_denoiser_pair16")
        with open(cu, "w") as f:
            f.write(SRC)
        subprocess.run(["nvcc", "-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", cu, "-o", exe], check=True)
        cmd = [exe] if args.sanitizer == "none" else ["compute-sanitizer", "--tool", args.sanitizer, "--error-exitcode", "1", exe]
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
