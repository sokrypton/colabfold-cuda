// ESM2 3B, the language model Chai-1's tokens read (alphafold3/model/esm.py, af3-any-model, is the reading):
//
//   x = embed(ids) * (1 - 0.15 * 0.8)                       token dropout's inference constant
//   per block:  h = LN(x; attn_norm);  q, k, v = h @ W + b   (no q/k norms)
//               q, k = RoPE(q, k)                           head 64, base 10000, split halves, position = row
//               x = x + attn(q, k, v) @ attn_out + b
//               x = x + gelu(LN(x; ffn_norm) @ fc1 + b) @ fc2 + b      (exact gelu, no residual scale)
//   out = LN(x; final_norm), one chain at a time as [BOS, residues, EOS], BOS/EOS stripped
//
// The weights are af3-any-model's own lm/esm2.bin.zst, read as published (common.cuh's blob reader): its matrices
// [in, out] int8 with a float32 scale per output channel, kept RESIDENT as their codes (2.7 GB, not 11) and each
// expanded to float16 for its GEMM (cf-plm can retain these expansions); biases and norms float16. q, k and v are three matrices there, expanded side
// by side into one [in, 3C] so the attention's projection stays one GEMM.
// Loaded under `e/` (Model::loadBundle(dir, "e", nullptr, "esm2/blocks/")).
#pragma once
#include "../af3/src/kshard.h"
#include "../af3/src/common.cuh"
#include "masked_opt.cuh"

#ifndef LF_PLM_PERSIST_W16_CACHE
#define LF_PLM_PERSIST_W16_CACHE 1
#endif

#ifndef PLM_ESM2_OPT
#define PLM_ESM2_OPT 1
#endif

#ifndef LF_ESM2_FLASH
#define LF_ESM2_FLASH 0   // 1: two passes for RoPE and packing, 2: pack directly at the RoPE store
#endif

#ifndef LF_ESM2_FP8
#define LF_ESM2_FP8 0
#endif
#if LF_ESM2_FP8 != 0 && LF_ESM2_FP8 != 1
#error "LF_ESM2_FP8 must be 0 or 1"
#endif
#if LF_ESM2_FP8 && PLM_ESM2_OPT && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204)
#define LF_ESM2_FP8_ENABLED 1
#include <memory>
#ifdef LF_AF3_MAIN_TU
extern LF_TLS bool ATOM_HALF;
#endif
#else
#define LF_ESM2_FP8_ENABLED 0
#endif

// Keep __LINE__ in the existing CUDA diagnostics unchanged in disabled builds.
#line 30
namespace esm2 {
// a resident [in, out] int8 matrix (a blob's: a float32 scale per channel of `out` and per block of rows) expanded
// to float16 into columns [col0, col0 + out) of a [in, ld] matrix. A row a blockIdx.y and columns across the
// threads: per element there is no division left (the 64-bit ones of a flat index made this most of the
// tower's time - 64 ms of Chai-1's target features on 6MRR)
__global__ void expandColumnsK(const signed char* q, const float* scale, __half* w, int out, int g, int ld, int col0)
#if LF_OWN(0)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (col >= out) return;
  w[(size_t)row * ld + col0 + col] = __float2half((float)q[(size_t)row * out + col] * scale[(size_t)(row / g) * out + col]);
}
#else
;
#endif
// ...sixteen columns a thread where the shapes and addresses allow (plm/esmc.cuh's expandColumnsInt8V16K, with this
// tower's side-by-side matrices): a 16-byte read of codes, the scales as float4, two 16-byte stores - the same numbers
__global__ void expandColumns16K(const signed char* __restrict__ q, const float* __restrict__ scale, __half* __restrict__ w,
                                 int out, int g, int ld, int col0, size_t groups)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= groups) return;
  const int o16 = out >> 4;
  const size_t row = t / o16; const int col = (int)(t - row * o16) << 4;
  const size_t idx = row * out + col;
  const uint4 c = __ldg(reinterpret_cast<const uint4*>(q + idx));
  const float4* sc = reinterpret_cast<const float4*>(scale + (row / g) * out + col);
  const unsigned cw[4] = { c.x, c.y, c.z, c.w };
  __half2 h[8];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 s4 = __ldg(sc + i);
    const unsigned u = cw[i];
    h[2 * i] = __floats2half2_rn((float)(signed char)(u & 255) * s4.x, (float)(signed char)((u >> 8) & 255) * s4.y);
    h[2 * i + 1] = __floats2half2_rn((float)(signed char)((u >> 16) & 255) * s4.z, (float)(signed char)(u >> 24) * s4.w);
  }
  uint4* dst = reinterpret_cast<uint4*>(w + row * ld + col0 + col);
  dst[0] = *reinterpret_cast<const uint4*>(&h[0]);
  dst[1] = *reinterpret_cast<const uint4*>(&h[4]);
}
#else
;
#endif
inline void expandColumns(const signed char* q, const float* scale, __half* w, int rows, int out, int g, int ld, int col0) {
  if ((out & 15) == 0 && (ld & 7) == 0 && (col0 & 7) == 0 && (((uintptr_t)q | (uintptr_t)scale | (uintptr_t)w) & 15) == 0) {
    const size_t groups = (size_t)rows * (out >> 4);
    expandColumns16K<<<(unsigned)((groups + 255) / 256), 256, 0, STREAM>>>(q, scale, w, out, g, ld, col0, groups);
    return;
  }
  expandColumnsK<<<dim3((unsigned)((out + 255) / 256), (unsigned)rows), 256, 0, STREAM>>>(q, scale, w, out, g, ld, col0);
}
template<bool MASKED = false>
__global__ void embedK(const int* __restrict__ ids, const float* __restrict__ table, float* __restrict__ x,
                       int rows, int C, float scale)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
#if PLM_ESM2_OPT
  if ((C & 3) == 0 && (((uintptr_t)table | (uintptr_t)x) & 15) == 0) {
    const int c4 = C >> 2;
    const size_t n4 = (size_t)rows * c4;
    if (t < n4) {
      const size_t r = t / c4; const int c = (int)(t - r * c4);
      const float4 v = MASKED && ids[r] == 32 ? make_float4(0, 0, 0, 0)
          : __ldg(reinterpret_cast<const float4*>(table + (size_t)ids[r] * C) + c);
      reinterpret_cast<float4*>(x)[t] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
    return;
  }
#endif
  const size_t total = (size_t)rows * C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < total; i += stride) {
    int id = ids[i / C];
    x[i] = MASKED && id == 32 ? 0.f : table[(size_t)id * C + i % C] * scale;
  }
}
#else
;
#endif
__device__ __forceinline__ void storeNorm4(float* yr, int c, float a, float b, float d, float e) {
  *reinterpret_cast<float4*>(yr + c) = make_float4(a, b, d, e);
}
__device__ __forceinline__ void storeNorm4(__half* yr, int c, float a, float b, float d, float e) {
  __half2 h0 = __floats2half2_rn(a, b), h1 = __floats2half2_rn(d, e);
  *reinterpret_cast<uint2*>(yr + c) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}
// LayerNorm over C = V * 512 (V=5 for ESM2-3B C=2560): 128 threads/row, single coalesced float4 read cached in
// registers, optionally fused with an in-place residual bias add on x and direct float16 output.
template <int V, class TY, bool ADD_BIAS>
__global__ void __launch_bounds__(128)
layerNormWideK(float* __restrict__ x, TY* __restrict__ y, const float* __restrict__ bias,
               const float* __restrict__ scale, const float* __restrict__ offset)
#if LF_OWN(1)
{
  __shared__ float red[8];
  constexpr int C = V * 512;
  float* xr = x + (size_t)blockIdx.x * C;
  float v[V][4];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const int c = (k * 128 + threadIdx.x) * 4;
    float4 a = *reinterpret_cast<const float4*>(xr + c);
    if constexpr (ADD_BIAS) {
      const float4 b = __ldg(reinterpret_cast<const float4*>(bias + c));
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      *reinterpret_cast<float4*>(xr + c) = a;
    }
    v[k][0] = a.x; v[k][1] = a.y; v[k][2] = a.z; v[k][3] = a.w;
    s += (a.x + a.y) + (a.z + a.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  const float mean = __fdividef((red[0] + red[1]) + (red[2] + red[3]), (float)C);
  float var = 0.f;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const float d0 = v[k][0] - mean, d1 = v[k][1] - mean, d2 = v[k][2] - mean, d3 = v[k][3] - mean;
    var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  if ((threadIdx.x & 31) == 0) red[4 + (threadIdx.x >> 5)] = var;
  __syncthreads();
  const float inv = rsqrtf(__fdividef((red[4] + red[5]) + (red[6] + red[7]), (float)C) + 1e-5f);
  TY* yr = y + (size_t)blockIdx.x * C;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const int c = (k * 128 + threadIdx.x) * 4;
    const float4 sc = __ldg(reinterpret_cast<const float4*>(scale + c));
    const float4 of = __ldg(reinterpret_cast<const float4*>(offset + c));
    storeNorm4(yr, c,
               (v[k][0] - mean) * inv * sc.x + of.x,
               (v[k][1] - mean) * inv * sc.y + of.y,
               (v[k][2] - mean) * inv * sc.z + of.z,
               (v[k][3] - mean) * inv * sc.w + of.w);
  }
}
#else
;
#endif
// Generic LayerNorm fallback for non-2560 widths, a warp a row, float32
template <class TY>
__global__ void layerNormK(const float* __restrict__ x, TY* __restrict__ y, int rows, int C,
                           const float* __restrict__ scale, const float* __restrict__ offset)
#if LF_OWN(1)
{
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * C;
  float s = 0; for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = __fdividef(s, (float)C), v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(__fdividef(v, (float)C) + 1e-5f);
  for (int c = lane; c < C; c += 32) {
    float n = (xr[c] - mean) * inv * scale[c] + offset[c];
    if constexpr (std::is_same_v<TY, __half>) y[(size_t)row * C + c] = __float2half(n);
    else y[(size_t)row * C + c] = n;
  }
}
#else
;
#endif
__global__ void biasK(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t < n4) {
      float4 yv = reinterpret_cast<const float4*>(y)[t];
      float4 bv = __ldg(reinterpret_cast<const float4*>(b) + (t % (size_t)c4));
      reinterpret_cast<float4*>(y)[t] = make_float4(yv.x + bv.x, yv.y + bv.y, yv.z + bv.z, yv.w + bv.w);
    }
    return;
  }
  const size_t total = rows * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < total; i += stride) y[i] += b[i % (size_t)C];
}
#else
;
#endif
template <class TY>
inline void runLayerNorm(float* x, TY* y, int rows, int C, const float* scale, const float* offset,
                         const float* addBias = nullptr) {
  if (rows <= 0) return;
#if PLM_ESM2_OPT
  const bool aligned = (((uintptr_t)x | (uintptr_t)scale | (uintptr_t)offset) & 15) == 0 &&
                       ((uintptr_t)y & (std::is_same_v<TY, __half> ? 7 : 15)) == 0 &&
                       (!addBias || ((uintptr_t)addBias & 15) == 0);
  if (C == 2560 && aligned) {
    if (addBias) layerNormWideK<5, TY, true><<<(unsigned)rows, 128, 0, STREAM>>>(x, y, addBias, scale, offset);
    else layerNormWideK<5, TY, false><<<(unsigned)rows, 128, 0, STREAM>>>(x, y, nullptr, scale, offset);
    return;
  }
#endif
  if (addBias) {
    size_t nVec = (C & 3) == 0 ? (size_t)rows * (C >> 2) : (size_t)rows * C;
    biasK<<<blocks(nVec), 256, 0, STREAM>>>(x, addBias, rows, C);
  }
  layerNormK<TY><<<(rows + 7) / 8, 256, 0, STREAM>>>(x, y, rows, C, scale, offset);
}
#if !PLM_ESM2_OPT
__global__ void biasGeluK(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t < n4) {
      float4 yv = reinterpret_cast<const float4*>(y)[t];
      float4 bv = __ldg(reinterpret_cast<const float4*>(b) + (t % (size_t)c4));
      auto g = [](float v) { return 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); };
      reinterpret_cast<float4*>(y)[t] = make_float4(g(yv.x + bv.x), g(yv.y + bv.y), g(yv.z + bv.z), g(yv.w + bv.w));
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;     // (a quarter of the grid where C is a multiple of four)
  for (size_t i = t; i < rows * (size_t)C; i += stride) { float v = y[i] + b[i % C]; y[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); }
}
#else
;
#endif
__global__ void ropeK(float* __restrict__ qkv, const float2* __restrict__ cosSin, int rows, int heads, int C)
#if LF_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * heads * 32) return;
  int d = t & 31, h = (t >> 5) % heads, row = t / (32 * heads);
  float2 cs = __ldg(cosSin + row * 32 + d);
  float* pq = qkv + (size_t)row * 3 * C + h * 64 + d;
  float aq = pq[0], bq = pq[32];
  pq[0] = aq * cs.x - bq * cs.y;
  pq[32] = aq * cs.y + bq * cs.x;
  float* pk = pq + C;
  float ak = pk[0], bk = pk[32];
  pk[0] = ak * cs.x - bk * cs.y;
  pk[32] = ak * cs.y + bk * cs.x;
}
#else
;
#endif
#endif
// Fused bias + exact GeLU + float16 conversion for FC1 -> FC2 input (h is not read after FC2).
__global__ void biasGeluToHalfK(const float* __restrict__ h, const float* __restrict__ b, __half* __restrict__ y,
                                size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  auto g = [](float v) { return 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); };
  if ((C & 3) == 0 && (((uintptr_t)h | (uintptr_t)b) & 15) == 0 && ((uintptr_t)y & 7) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t < n4) {
      float4 hv = __ldg(reinterpret_cast<const float4*>(h) + t);
      float4 bv = __ldg(reinterpret_cast<const float4*>(b) + (t % (size_t)c4));
      __half2 h0 = __floats2half2_rn(g(hv.x + bv.x), g(hv.y + bv.y));
      __half2 h1 = __floats2half2_rn(g(hv.z + bv.z), g(hv.w + bv.w));
      reinterpret_cast<uint2*>(y)[t] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    }
    return;
  }
  const size_t total = rows * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < total; i += stride) y[i] = __float2half(g(h[i] + b[i % (size_t)C]));
}
#else
;
#endif
// rotary on q and k inside the packed [rows, 3C] buffer: channel d with d + 32 of each 64-wide head
__device__ __constant__ float ESM2_INV_FREQ[32] = {
  0x1.000000p+0f,  0x1.800000p-1f,  0x1.200000p-1f,  0x1.afc000p-2f,
  0x1.43c000p-2f,  0x1.e5c000p-3f,  0x1.6c4000p-3f,  0x1.110000p-3f,
  0x1.998000p-4f,  0x1.334000p-4f,  0x1.ccc000p-5f,  0x1.598000p-5f,
  0x1.030000p-5f,  0x1.848000p-6f,  0x1.234000p-6f,  0x1.b50000p-7f,
  0x1.47c000p-7f,  0x1.eb8000p-8f,  0x1.708000p-8f,  0x1.144000p-8f,
  0x1.9e8000p-9f,  0x1.36c000p-9f,  0x1.d24000p-10f, 0x1.5d8000p-10f,
  0x1.064000p-10f, 0x1.894000p-11f, 0x1.26c000p-11f, 0x1.ba4000p-12f,
  0x1.4b8000p-12f, 0x1.f14000p-13f, 0x1.750000p-13f, 0x1.17c000p-13f
};
__device__ __forceinline__ void esm2SincosD(double angle, float* sOut, float* cOut) {
  constexpr double INV_PIO2 = 0x1.45f306dc9c883p-1;
  constexpr double PIO2_HI  = 0x1.921fb54442d18p+0;
  constexpr double PIO2_LO  = 0x1.1a62633145c07p-54;
  double kf = nearbyint(angle * INV_PIO2);
  long long q = (long long)kf;
  double r = fma(-kf, PIO2_HI, angle) - kf * PIO2_LO;
  double r2 = r * r;
  double s = (((((-0x1.ae64567f544e4p-26 * r2 + 0x1.71de3a556c734p-19) * r2
                 - 0x1.a01a01a01a01ap-13) * r2 + 0x1.1111111111111p-7) * r2
               - 0x1.5555555555555p-3) * r2) * r + r;
  double c = (((((-0x1.27e4fb7789f5cp-22 * r2 + 0x1.a01a01a01a01ap-16) * r2
                 - 0x1.6c16c16c16c17p-10) * r2 + 0x1.5555555555555p-5) * r2
               - 0x1.0000000000000p-1) * r2) + 1.0;
  double sinA = (q & 1) ? c : s;
  double cosA = (q & 1) ? -s : c;
  if (q & 2) { sinA = -sinA; cosA = -cosA; }
  *sOut = (float)sinA;
  *cOut = (float)cosA;
}
__global__ void esm2RopeTableK(float2* __restrict__ cosSin, int rows)
#if LF_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 32) return;
  int d = t & 31, row = t >> 5;
  float s, c;
  esm2SincosD((double)((float)row * ESM2_INV_FREQ[d]), &s, &c);
  cosSin[t] = make_float2(c, s);
}
#else
;
#endif
// Fused q/k/v bias add + rotary on q and k inside packed [rows, 3C]. Bit-exact with biasK + ropeK.
__global__ void biasRopeK(float* __restrict__ qkv, const float* __restrict__ bias,
                          const float2* __restrict__ cosSin, int rows, int heads, int C)
#if LF_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * heads * 32) return;
  const int d = t & 31, h = (t >> 5) % heads, row = t / (32 * heads);
  const int col = h * 64 + d;
  const float2 cs = __ldg(cosSin + row * 32 + d);
  float* pq = qkv + (size_t)row * 3 * C + col;
  const float* bq = bias + col;
  const float aq = pq[0] + __ldg(bq), bqv = pq[32] + __ldg(bq + 32);
  pq[0] = aq * cs.x - bqv * cs.y;
  pq[32] = aq * cs.y + bqv * cs.x;
  float* pk = pq + C;
  const float* bk = bq + C;
  const float ak = pk[0] + __ldg(bk), bkv = pk[32] + __ldg(bk + 32);
  pk[0] = ak * cs.x - bkv * cs.y;
  pk[32] = ak * cs.y + bkv * cs.x;
  float* pv = pq + 2 * C;
  const float* bv = bq + 2 * C;
  pv[0] += __ldg(bv);
  pv[32] += __ldg(bv + 32);
}
#else
;
#endif
#if LF_ESM2_FLASH && PLM_ESM2_OPT && (defined(LF_AF3_MAIN_TU) || defined(LF_PLM_MAIN_TU))
#if LF_ESM2_FLASH == 2
// Same pairs and float expressions as biasRopeK, with the half conversion
// at the store. No subsequent consumer needs the float QKV on this path.
__global__ void biasRopePackK(const float* __restrict__ qkv, const float* __restrict__ bias,
                              const float2* __restrict__ cosSin, half* __restrict__ packed,
                              int rows, int heads, int C)
#if LF_OWN(0)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * heads * 32) return;
  const int d = t & 31, h = (t >> 5) % heads, row = t / (32 * heads);
  const int col = h * 64 + d;
  const float2 cs = __ldg(cosSin + row * 32 + d);
  qkv += (size_t)row * 3 * C + col;
  bias += col;
  packed += (size_t)row * 4 * C + col;
  auto pack = [](float x) {
    return __float2half_rn(isfinite(x) ? fminf(65504.f, fmaxf(-65504.f, x)) : x);
  };
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float a = qkv[j * C] + __ldg(bias + j * C);
    const float b = qkv[j * C + 32] + __ldg(bias + j * C + 32);
    packed[j * C] = pack(a * cs.x - b * cs.y);
    packed[j * C + 32] = pack(a * cs.y + b * cs.x);
  }
  packed[2 * C] = pack(qkv[2 * C] + __ldg(bias + 2 * C));
  packed[2 * C + 32] = pack(qkv[2 * C + 32] + __ldg(bias + 2 * C + 32));
  packed[3 * C] = packed[3 * C + 32] = __float2half_rn(65504.f);
}
#else
;
#endif
#else
// After biasRopeK, one chain of unscaled [Q | K | V]. Saturate finite
// overflow only, leaving NaNs and infinities visible to the caller.
__global__ void packQkvgK(const float* __restrict__ qkv, half* __restrict__ packed, int C)
#if LF_OWN(0)
{
  const int c = (blockIdx.y * blockDim.x + threadIdx.x) * 2;
  if (c >= C) return;
  qkv += (size_t)blockIdx.x * 3 * C + c;
  packed += (size_t)blockIdx.x * 4 * C + c;
  auto limit = [](float x) { return isfinite(x) ? fminf(65504.f, fmaxf(-65504.f, x)) : x; };
  #pragma unroll
  for (int j = 0; j < 3; ++j) {
    const float2 v = *reinterpret_cast<const float2*>(qkv + j * C);
    *reinterpret_cast<half2*>(packed + j * C) = __floats2half2_rn(limit(v.x), limit(v.y));
  }
  *reinterpret_cast<half2*>(packed + 3 * C) = __float2half2_rn(65504.f);  // sigm = 1
}
#else
;
#endif
#endif
#endif
// 1-warp-per-row register-cached softmax for rows <= 32 * K_MAX (4 warps/CTA, zero barriers/SMEM).
template <int K_MAX>
__global__ void __launch_bounds__(128) softmaxWarpK(float* __restrict__ S, int rows, int totalRows, float scale)
#if LF_OWN(0)
{
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= totalRows) return;
  const int lane = threadIdx.x & 31;
  float* s = S + (size_t)r * rows;
  float sv[K_MAX];
  float m = -INFINITY;
  #pragma unroll
  for (int k = 0; k < K_MAX; ++k) {
    const int j = lane + k * 32;
    if (j < rows) { const float v = s[j] * scale; sv[k] = v; m = fmaxf(m, v); }
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < K_MAX; ++k) {
    const int j = lane + k * 32;
    if (j < rows) { const float e = __expf(sv[k] - m); sv[k] = e; sum += e; }
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float inv = __fdividef(1.f, sum);
  #pragma unroll
  for (int k = 0; k < K_MAX; ++k) {
    const int j = lane + k * 32;
    if (j < rows) s[j] = sv[k] * inv;
  }
}
#else
;
#endif
// Keep a score in the same thread through max, exp and normalisation. The 256-thread
// stride and the two reductions stay in the streaming kernel's order.
#ifndef LF_PLM_LONG_SOFTMAX
#define LF_PLM_LONG_SOFTMAX 1
#endif
template <int K = 4>
__global__ void softmaxK(float* __restrict__ S, int rows, float scale)
#if LF_OWN(0)
{
  float* s = S + (size_t)blockIdx.x * rows;
  __shared__ float red[32];
  // Only the original K=4 kernel also handles rows too wide for registers.
  if (K > 4 || rows <= 1024) {
    float sv[K];
    float m = -INFINITY;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      int j = threadIdx.x + k * 256;
      if (j < rows) { float v = s[j] * scale; sv[k] = v; m = fmaxf(m, v); }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) { float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
      #pragma unroll
      for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
      if (threadIdx.x == 0) red[0] = v; }
    __syncthreads(); m = red[0]; __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      int j = threadIdx.x + k * 256;
      if (j < rows) { float e = __expf(sv[k] - m); sv[k] = e; sum += e; }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) { float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
      #pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (threadIdx.x == 0) red[0] = v; }
    __syncthreads();
    float inv = __fdividef(1.f, red[0]);
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      int j = threadIdx.x + k * 256;
      if (j < rows) s[j] = sv[k] * inv;
    }
    return;
  }
  float m = -INFINITY;
  for (int j = threadIdx.x; j < rows; j += blockDim.x) { float v = s[j] * scale; s[j] = v; m = fmaxf(m, v); }
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = m;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads(); m = red[0]; __syncthreads();
  float sum = 0;
  for (int j = threadIdx.x; j < rows; j += blockDim.x) { float e = __expf(s[j] - m); s[j] = e; sum += e; }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads();
  float inv = __fdividef(1.f, red[0]);
  for (int j = threadIdx.x; j < rows; j += blockDim.x) s[j] *= inv;
}
#else
;
#endif
inline void softmax(float* S, int rows, unsigned grid, float scale) {
#if LF_PLM_LONG_SOFTMAX
  if (rows > 1024 && rows <= 8192) {
    if (rows <= 2048) softmaxK<8><<<grid, 256, 0, STREAM>>>(S, rows, scale);
    else if (rows <= 4096) softmaxK<16><<<grid, 256, 0, STREAM>>>(S, rows, scale);
    else softmaxK<32><<<grid, 256, 0, STREAM>>>(S, rows, scale);
    return;
  }
#endif
  softmaxK<<<grid, 256, 0, STREAM>>>(S, rows, scale);
}
inline void runSoftmax(float* S, int rows, int totalRows, float scale) {
  if (rows <= 0 || totalRows <= 0) return;
#if PLM_ESM2_OPT
  if (rows <= 288) {
    softmaxWarpK<9><<<(unsigned)((totalRows + 3) / 4), 128, 0, STREAM>>>(S, rows, totalRows, scale);
    return;
  }
  if (rows <= 544) {
    softmaxWarpK<17><<<(unsigned)((totalRows + 3) / 4), 128, 0, STREAM>>>(S, rows, totalRows, scale);
    return;
  }
#endif
  softmax(S, rows, (unsigned)totalRows, scale);
}
__global__ void toHalfRowsK(const float* __restrict__ x, __half* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)y & 7) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(x) + t);
      __half2 h0 = __floats2half2_rn(v.x, v.y);
      __half2 h1 = __floats2half2_rn(v.z, v.w);
      reinterpret_cast<uint2*>(y)[t] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) y[i] = __float2half(x[i]);
}
#else
;
#endif

struct Tower { int layers, C, heads, ffn; float embedScale; };
#if LF_ESM2_FP8_ENABLED
#include "esm2_fp8.cuh"
#endif
#line 506
#if LF_PLM_PERSIST_W16_CACHE
// Names cannot be replaced by Model::loadBundle until unload removes them. Both resident unload/park
// and forgetDerivedWeights advance this epoch, including a reload with identical names and addresses.
// The ordered parts encode each column offset, width and row-scale layout; no device address is a key.
using W16Part = std::tuple<std::string, int, int, int>;  // name, col0, block, rowBlocks
using W16Key = std::tuple<uint64_t, int, int, std::vector<W16Part>>;  // generation, in, out, parts
struct W16Cache {
  uint64_t generation = 1;
  std::map<W16Key, __half*> weights;
  size_t bytes = 0;
  bool enabled = false, admit = true;
  cudaStream_t stream = nullptr;
};
inline W16Cache& w16Cache() { static LF_TLS W16Cache cache; return cache; }
inline void clearW16Cache() {
#if LF_ESM2_FP8_ENABLED
  fp8Cache().clear();
#endif
#line 521
  auto& c = w16Cache();
  if (!c.weights.empty()) {
    // All users are eager. Never publish a cache pointer into a CUDA graph.
    CK(lfDeviceSynchronize());
    for (auto& [key, p] : c.weights) CK(lfFree(p));
    c.weights.clear(); c.bytes = 0; ++MEM_GEN;
  }
  // Fail closed rather than wrap an identity (not reachable in a practical process lifetime).
  if (c.generation == UINT64_MAX) { fprintf(stderr, "ESM2 weight-cache generation exhausted\n"); lfExit(1); }
  ++c.generation;
  c.admit = false;
}
// cf-plm owns the cache across its entire FASTA loop. Other consumers of this shared header keep
// their existing memory policy unless they explicitly open this scope. Destroy it before the CUDA context.
struct PersistW16Scope {
  bool active;
  explicit PersistW16Scope(bool enable = true) : active(enable && !w16Cache().enabled) {
    if (!active) return;
    static LF_TLS const bool hooked = [] {
      FORGET_HOOKS.push_back([] { clearW16Cache(); });
      M.residentForgetHooks.push_back([] { clearW16Cache(); });
      return true;
    }();
    (void)hooked;
    auto& c = w16Cache(); c.enabled = true; c.admit = true; c.stream = STREAM;
  }
  ~PersistW16Scope() { if (active) { clearW16Cache(); w16Cache().enabled = false; } }
  PersistW16Scope(const PersistW16Scope&) = delete;
  PersistW16Scope& operator=(const PersistW16Scope&) = delete;
};
#else
struct PersistW16Scope { explicit PersistW16Scope(bool = true) {} };
#endif
// whether a matrix expanded from here on may be kept (those kept already are used either way)
inline void admitW16(bool on) {
#if LF_PLM_PERSIST_W16_CACHE
  if (w16Cache().enabled) w16Cache().admit = on;
#endif
}

#if LF_ESM2_FP8_ENABLED
// Check before taking any tower pointers. Count only the bytes each buffer
// can reuse. On a tight fit, give back the previous call's excess in one sync.
inline void trimFp8Scratch(const Tower& t, size_t rows, size_t N, bool flash, bool caller) {
  int device;
  if (cudaGetDevice(&device) != cudaSuccess || !esm2Fp8On(t, device)) return;
  const size_t rc = rows * t.C * sizeof(float);
  const std::initializer_list<ScratchUse> uses = {
    {"esm2.x", rc}, {"esm2.qkv", 3 * rc}, {"esm2.ctx", flash ? N * sizeof(float) : rc},
    {"esm2.h", 4 * rc}, {"esm2.xh", 2 * rc}, {"esm2.rope", N * 64 * sizeof(float)},
    {"esm2.scores", flash ? 0 : N * N * t.heads * sizeof(float)},
    {"plm.ids", caller ? rows * sizeof(int) : 0}, {"plm.last", caller ? rc : 0}
  };
  size_t bytes = fp8Headroom(t, device);
  bool excess = false;
  for (const auto& use : uses) {
    bytes += use.limit;
    if (!caller && use.name.compare(0, 4, "plm.") == 0) continue;
    auto it = SCRATCH.find(use.name);
    if (it != SCRATCH.end() && it->second.second > use.limit) excess = true;
  }
  if (!excess || roomFor(bytes, uses)) return;
  if (caller) releaseScratch({"plm.ids", "plm.last", "esm2."});
  else releaseScratch({"esm2."});
}
#endif
#line 561
// A later, longer group must be able to reclaim the optional cache before a mandatory buffer fails.
// Only use the nonfatal/retry path when there is cache storage to reclaim, and never during capture.
template<class T> inline T* cacheScratch(const std::string& name, size_t n) {
#if LF_ESM2_FP8_ENABLED && defined(LF_EF2_BUILD)
  // cf-plm takes IDs first. Only here are both caller buffers still dead.
  // Total wrapped rows bound one chain's length, even for a group.
  if (name == "plm.ids") {
    auto it = SCRATCH.find(name);
    if (it != SCRATCH.end() && it->second.second > n * sizeof(T) && M.has("e/esm2/embed/weights"))
      trimFp8Scratch(tower(), n, n, false, true);
  }
#endif
#if LF_PLM_PERSIST_W16_CACHE
#if LF_ESM2_FP8_ENABLED
  if ((w16Cache().bytes || !fp8Cache().empty()) && !capturingNow()) {
#else
  if (w16Cache().bytes && !capturingNow()) {
#endif
#line 566
    if (T* p = scratch<T>(name, n, false)) return p;
    clearW16Cache();
  }
#endif
  return scratch<T>(name, n);
}
inline bool groupRoom(size_t bytes) {
#if LF_ESM2_FP8_ENABLED
  // esm2Group supplies a total estimate before taking any scratch. All
  // these slots can be reused or released before the group starts.
  const Tower t = tower();
  int device;
  if (cudaGetDevice(&device) == cudaSuccess && esm2Fp8On(t, device)) {
    const std::initializer_list<ScratchUse> kSlots = {
      "plm.ids", "plm.last", "esm2.x", "esm2.qkv", "esm2.ctx",
      "esm2.h", "esm2.xh", "esm2.rope", "esm2.scores", "esm2.w16"
    };
    const size_t head = fp8Headroom(t, device);
    const size_t need = bytes + head;
    if (roomFor(need, kSlots)) return true;
    size_t reclaimable = (size_t)3 * t.layers * t.C * sizeof(float);
#if LF_PLM_PERSIST_W16_CACHE
    reclaimable += w16Cache().bytes;
#endif
    if (!capturingNow() && reclaimable > 0 &&
        roomFor(need > reclaimable ? need - reclaimable : 0, kSlots)) {
      releaseScratch({"plm.ids", "plm.last", "esm2."});
      releaseHalfStorage(true);
      if (roomFor(need)) return true;
    }
    const size_t minFp8 = head > reclaimable ? head - reclaimable : 0;
    if (roomFor(minFp8 + 1, kSlots)) return false;
  }
#endif
#line 573
  if (roomFor(bytes)) return true;
#if LF_PLM_PERSIST_W16_CACHE
#if LF_ESM2_FP8_ENABLED
  if ((w16Cache().bytes || !fp8Cache().empty()) && !capturingNow()) { clearW16Cache(); return roomFor(bytes); }
#else
  if (w16Cache().bytes && !capturingNow()) { clearW16Cache(); return roomFor(bytes); }
#endif
#line 576
#endif
  return false;
}

#if LF_PLM_PERSIST_W16_CACHE
inline __half* persistentW16(const std::vector<std::string>& names, int in, int out, __half* fallback) {
  auto& c = w16Cache();
  // No captured pointer can outlive an eviction. Async-upload warm-up must never populate the cache.
  const bool eager = !capturingNow();
  const bool usable = c.enabled && eager && M.pending.empty();
  if (usable && c.stream != STREAM) { clearW16Cache(); c.stream = STREAM; }
  std::vector<ResidentInt8> resident;
  std::vector<W16Part> parts;
  int col0 = 0;
  for (const auto& name : names) {
    ResidentInt8 r = M.residentInt8("e/" + name);
    if (!r.codes || !r.scales32 || r.rows != (size_t)in || r.block <= 0 || r.block > out - col0 ||
        r.rowBlocks <= 0 || (size_t)r.rowBlocks > r.rows) {
      fprintf(stderr, "e/%s is not a [%d, *] int8 matrix of the blob's\n", name.c_str(), in); lfExit(1);
    }
    resident.push_back(r);
    parts.emplace_back("e/" + name, col0, r.block, r.rowBlocks);
    col0 += r.block;
  }
  if (names.empty() || in <= 0 || out <= 0 || col0 != out || (size_t)in > SIZE_MAX / sizeof(__half) / (size_t)out) {
    fprintf(stderr, "ESM2 weight-cache: invalid concatenated matrix shape\n"); lfExit(1);
  }
  W16Key key{c.generation, in, out, std::move(parts)};
  if (usable) {
    auto it = c.weights.find(key);
    if (it != c.weights.end()) return it->second;
  }
  __half* w = fallback;
  const size_t bytes = (size_t)in * out * sizeof(__half);
  if (usable && c.admit) {
    size_t freeB, totalB;
    // Fresh driver headroom, not deviceMemInfo's memoized/idle-pool credit. Keep at least 1 GiB,
    // an eighth of the card, and any explicit reserve. Scratch w16/xh already exist at this point.
    CK(cudaMemGetInfo(&freeB, &totalB));
    const size_t keep = std::max(std::max((size_t)1 << 30, totalB / 8), MEM_RESERVE);
    if (freeB > keep && bytes <= freeB - keep) {
      __half* fresh = nullptr;
      cudaError_t status = lfMalloc(&fresh, bytes);  // optional: never CK an allocation refusal
      if (status == cudaSuccess) { w = fresh; ++MEM_GEN; }
      else if (status == cudaErrorMemoryAllocation) { cudaGetLastError(); c.admit = false; }
      else CK(status);  // a real CUDA failure is not a memory-pressure fallback
    } else c.admit = false;  // retry admission at the next length group, not every layer
  }
  col0 = 0;
  for (const auto& r : resident) {
    int g = (int)((r.rows + r.rowBlocks - 1) / r.rowBlocks);
    expandColumns(r.codes, r.scales32, w, (int)r.rows, r.block, g, out, col0);
    col0 += r.block;
  }
  if (w != fallback) {
    CK(cudaPeekAtLastError());
    try { c.weights.emplace(std::move(key), w); }
    catch (...) { CK(lfFree(w)); ++MEM_GEN; throw; }
    c.bytes += bytes;
  }
  return w;
}
#endif

// a block's tensor: esm2/blocks/<module>/<layer>/<leaf>, the blob's own naming
inline std::string blockName(int layer, const std::string& module, const std::string& leaf) {
  return "esm2/blocks/" + module + "/" + std::to_string(layer) + "/" + leaf;
}
// the shapes say it (the blob carries no header): 36 blocks x 2560, heads of 64, FFN 10240
inline Tower tower() {
  int layers = 0; while (M.has("e/" + blockName(layers, "q", "weights"))) ++layers;
  int C = (int)M.meta("e/esm2/embed/weights#1"), ffn = (int)M.meta("e/" + blockName(0, "fc1", "weights") + "#1");
  if (layers == 0 || C <= 0 || C % 64 || ffn <= 0) { fprintf(stderr, "e/: not ESM2's blob (%d blocks, width %d)\n", layers, C); lfExit(1); }
  return { layers, C, C / 64, ffn, 1.f - 0.15f * 0.8f };       // (token dropout's inference constant)
}
// Y [rows, out] = xh [rows, in] W (+ beta Y), W the resident [in, out] matrices named, side by side: f16 inputs, f32
// accumulation. Caller allocates xh before calling so cache eviction cannot invalidate w.
inline void gemmPre(const __half* xh, const std::vector<std::string>& names, float* Y, int rows, int in, int out,
                    float beta, int chains) {
  if (names.empty() || in <= 0 || out <= 0) { fprintf(stderr, "ESM2: invalid matrix shape\n"); lfExit(1); }
  __half* w = cacheScratch<__half>("esm2.w16", (size_t)in * out);
#if LF_ESM2_FP8_ENABLED
  if (!expandDenseParts(names, in, out, w)) {
#endif
#line 657
#if LF_PLM_PERSIST_W16_CACHE
  if (w16Cache().enabled) {
    w = persistentW16(names, in, out, w);
  } else {
#endif
  int col0 = 0;
  for (const std::string& name : names) {
    ResidentInt8 r = M.residentInt8("e/" + name);
    if (!r.codes || !r.scales32 || r.rows != (size_t)in || r.block <= 0 || r.block > out - col0 ||
        r.rowBlocks <= 0 || (size_t)r.rowBlocks > r.rows || r.elements != r.rows * r.block) {
      fprintf(stderr, "e/%s is not a [%d, *] int8 matrix of the blob's\n", name.c_str(), in); lfExit(1);
    }
    int g = (int)((r.rows + r.rowBlocks - 1) / r.rowBlocks);
    expandColumns(r.codes, r.scales32, w, (int)r.rows, r.block, g, out, col0);
    col0 += r.block;
  }
  if (col0 != out) { fprintf(stderr, "e/%s...: %d columns, not %d\n", names[0].c_str(), col0, out); lfExit(1); }
#if LF_PLM_PERSIST_W16_CACHE
  }
#endif
#if LF_ESM2_FP8_ENABLED
  }
#endif
#line 677
  const float one = 1.f;
  const int stride = rows / chains;
  for (int i = 0; i < chains; ++i) {
    const size_t offset = (size_t)i * stride;
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, out, stride, in, &one, w, CUDA_R_16F, out, xh + offset * in,
                    CUDA_R_16F, in, &beta, Y + offset * out, CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
}
inline const float* Wf(const std::string& name) { return W("e/" + name); }
// q | k | v's biases as one [layers, 3C] arena, allocated once
inline const float* qkvBias(int layer, int layers, int C) {
  static LF_TLS float* arena = nullptr;
  static LF_TLS std::vector<char> ready;
  static LF_TLS int arenaC = 0, arenaL = 0;
  static LF_TLS bool hooked = false;
#if LF_ESM2_FP8_ENABLED
  // The eager half fallback's bias copy can also be stale on a later record.
  if (!layers) {
    if (arena) { CK(lfFree(arena)); arena = nullptr; ++MEM_GEN; }
    ready.clear(); arenaC = arenaL = 0;
    return nullptr;
  }
#endif
#line 692
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (arena) { CK(lfFree(arena)); arena = nullptr; ++MEM_GEN; }
      ready.clear(); arenaC = arenaL = 0;
    });
    hooked = true;
  }
  if (!arena || arenaC != C || arenaL != layers) {
    if (arena) { float* old = arena; arena = nullptr; arenaC = arenaL = 0; ready.clear(); CK(lfFree(old)); ++MEM_GEN; }
    CK(devMalloc(&arena, (size_t)layers * 3 * (size_t)C * sizeof(float)));
    ready.assign(layers, 0);
    arenaC = C; arenaL = layers;
  }
  float* b = arena + (size_t)layer * 3 * (size_t)C;
  if (!ready[layer]) {
    for (int m = 0; m < 3; ++m)
      CK(cudaMemcpyAsync(b + m * C, Wf(blockName(layer, std::string(1, "qkv"[m]), "bias")), (size_t)C * sizeof(float),
                         cudaMemcpyDeviceToDevice, STREAM));
    ready[layer] = 1;
  }
  return b;
}

#if LF_ESM2_FP8_ENABLED
inline void releaseHalfStorage(bool preserveAdmit) {
  if (capturingNow()) return;
  // Called before any half projection. Preserve w16Cache().admit and any cached
  // E4M3 pack when evicting FP16 storage specifically to admit E4M3.
  releaseScratch({"esm2.w16"});
#if LF_PLM_PERSIST_W16_CACHE
  auto& c = w16Cache();
  if (!c.weights.empty()) {
    CK(lfDeviceSynchronize());
    for (auto& [key, p] : c.weights) CK(lfFree(p));
    c.weights.clear(); c.bytes = 0; ++MEM_GEN;
    if (c.generation == UINT64_MAX) { fprintf(stderr, "ESM2 weight-cache generation exhausted\n"); lfExit(1); }
    ++c.generation;
    if (!preserveAdmit) c.admit = false;
  }
#else
  (void)preserveAdmit;
#endif
  qkvBias(0, 0, 0);
}
#endif
#line 715
// Equal-length chains: ids [chains, n+2] (each with BOS/EOS) -> out [chains, n, C] after the final LayerNorm, or with
// state in 0..layers-1, the residual stream after that many blocks (0 the embedding), no block past it run (cf-plm --layer)
// earlier receives the residue rows for each preceding state before the next block overwrites them.
inline void embedChain(const Tower& t, const int* idsDevWrapped, int n, float* out, int state = -1,
                       const std::function<void(int, const float*)>& earlier = {}, int chains = 1, bool oneMask = false
#if (LF_PLM_MASKED_OPT & 2)
                       , const int* wtCompact = nullptr, const int* maskPos = nullptr
#endif
                       ) {
  const int N = n + 2, R = N * chains, C = t.C;
  // Masked copies can share one projection GEMM. Ordinary FASTA records keep
  // their single-chain GEMM dimensions for byte parity with --sequence.
  const int groups = oneMask ? 1 : chains;
#if LF_ESM2_FLASH && PLM_ESM2_OPT && (defined(LF_AF3_MAIN_TU) || defined(LF_PLM_MAIN_TU))
  // Start beyond runSoftmax's warp path. h is idle until FC1 and must
  // hold one [N, 4C] half pack. biasRopeK uses a signed index per pair.
  const bool useFlash = N > 544 && state < 0 && !earlier && !proc().f32 && lfmath::allowApprox() &&
                        t.heads > 0 && t.heads <= 65535 && C == t.heads * 64 && t.ffn >= 2 * C &&
                        (size_t)N * C / 2 <= INT32_MAX && !FLASH_QLO && !FLASH_QHI &&
                        !capturingNow() && !flashRegStaged() && fitsSmem(2 * faStage<64, 4, 48>());
#else
  constexpr bool useFlash = false;
#endif
#if LF_ESM2_FP8_ENABLED
  // IDs and output are live now, including Chai-1's esm.ids and esm.rows.
  if (state != 0) trimFp8Scratch(t, R, N, useFlash, false);
#endif
#line 731
  float* x = cacheScratch<float>("esm2.x", (size_t)R * C);
#if !PLM_ESM2_OPT
  float* xn = cacheScratch<float>("esm2.xn", (size_t)R * C);
#endif
  float* qkv = cacheScratch<float>("esm2.qkv", (size_t)R * 3 * C);
  float* ctx = cacheScratch<float>("esm2.ctx", useFlash ? (size_t)N : (size_t)R * C);
  float* h = cacheScratch<float>("esm2.h", (size_t)R * t.ffn);
  __half* xh = cacheScratch<__half>("esm2.xh", (size_t)R * std::max(C, t.ffn));
  // 🔴 the attention scores a GROUP of heads at a time, as many as fit what is free (each head's arithmetic is the same
  // either way): all forty at once are 160 bytes a residue pair, 64 GB for one 20,000-residue chain, and chai-1's fold
  // ran out there before the fit check could refuse it - a 4,000-residue chain is 2.6 GB of them (2026-12-01)
  int group = t.heads;
  float* S = nullptr;
  if (useFlash) {
    // One zero bias row at stride 0, including the last 8-half load.
    CK(cudaMemsetAsync(ctx, 0, (size_t)N * sizeof(float), STREAM));
  } else {
    auto calcGroup = [&]() -> int {
      size_t f, tt; deviceMemInfo(&f, &tt);
      for (auto& [name, slot] : SCRATCH) if (name == "esm2.scores") f += slot.second;
      const size_t perHead = (size_t)N * N * 4, keep = spareKept(tt, 20);
      const size_t room = f > keep ? f - keep : 0;
      return (int)std::max<size_t>(1, std::min<size_t>(t.heads, room / 2 / perHead));
    };
    group = calcGroup();
#if LF_PLM_PERSIST_W16_CACHE
    // Preserve the exact baseline attention head-group count: whenever cached weights are held
    // and we did not already fit all heads, evict and re-measure fresh free memory (also leaving
    // admit=false for this call to avoid refill/evict churn on long chains).
#if LF_ESM2_FP8_ENABLED
    if (group < t.heads && (w16Cache().bytes || !fp8Cache().empty()) && !capturingNow()) {
#else
    if (group < t.heads && w16Cache().bytes && !capturingNow()) {
#endif
      clearW16Cache();
      group = calcGroup();
    }
#endif
#line 765
    S = cacheScratch<float>("esm2.scores", (size_t)group * N * N);
  }
  float2* cosSin = reinterpret_cast<float2*>(cacheScratch<float>("esm2.rope", (size_t)N * 64));
  esm2RopeTableK<<<blocks((size_t)N * 32), 256, 0, STREAM>>>(cosSin, N);
  const size_t rcVec = (C & 3) == 0 ? (size_t)R * (C >> 2) : (size_t)R * C;
  const size_t rFfnVec = (t.ffn & 3) == 0 ? (size_t)R * (t.ffn >> 2) : (size_t)R * t.ffn;
  // ESM2 token dropout zeros the mask and corrects for its observed fraction, counting BOS and EOS.
#if (LF_PLM_MASKED_OPT & 2)
  const bool m3cBase = PLM_ESM2_OPT && wtCompact && maskPos && oneMask && chains > 1 && state < 0 && !earlier &&
                       t.layers >= 2 && C == t.heads * 64;
  if (!m3cBase) {
    unsigned grid = blocks(PLM_ESM2_OPT ? rcVec : (size_t)R * C);
    if (oneMask)
      embedK<true><<<grid, 256, 0, STREAM>>>(idsDevWrapped, Wf("esm2/embed/weights"), x, R, C, t.embedScale / (1.f - 1.f / N));
    else
      embedK<false><<<grid, 256, 0, STREAM>>>(idsDevWrapped, Wf("esm2/embed/weights"), x, R, C, t.embedScale);
  }
#else
  unsigned grid = blocks(PLM_ESM2_OPT ? rcVec : (size_t)R * C);
  if (oneMask)
    embedK<true><<<grid, 256, 0, STREAM>>>(idsDevWrapped, Wf("esm2/embed/weights"), x, R, C, t.embedScale / (1.f - 1.f / N));
  else
    embedK<false><<<grid, 256, 0, STREAM>>>(idsDevWrapped, Wf("esm2/embed/weights"), x, R, C, t.embedScale);
#endif
  const float one = 1.f, zero = 0.f;
  auto stateOut = [&] {      // (the residues' rows, BOS and EOS dropped)
    for (int i = 0; i < chains; ++i)
      CK(cudaMemcpyAsync(out + (size_t)i * n * C, x + ((size_t)i * N + 1) * C, (size_t)n * C * sizeof(float),
                         cudaMemcpyDeviceToDevice, STREAM));
  };
  if (state == 0) { stateOut(); return; }
#if LF_ESM2_FP8_ENABLED
  bool persist = fp8PersistScoped();
#if LF_PLM_PERSIST_W16_CACHE
  persist = persist || (w16Cache().enabled && w16Cache().admit);
#endif
  std::shared_ptr<Fp8Tower> fp8;
#if (LF_PLM_MASKED_OPT & 2)
  if (!m3cBase)
#endif
    fp8 = prepareFp8(t, state > 0 ? std::min(state, t.layers) : t.layers, R, chains, persist,
                     {x, xh, qkv, ctx, h, cosSin, out, idsDevWrapped, useFlash ? ctx : S});
#endif
#line 783
  bool attnNormReady = false;
  bool finalDone = false;
#if (LF_PLM_MASKED_OPT & 2)
#if LF_ESM2_FP8_ENABLED
  const bool m3c = m3cBase && !fp8;
#else
  const bool m3c = m3cBase;
#endif
  if (m3cBase && !m3c) {
    unsigned grid = blocks(rcVec);
    embedK<true><<<grid, 256, 0, STREAM>>>(idsDevWrapped, Wf("esm2/embed/weights"), x, R, C, t.embedScale / (1.f - 1.f / N));
  }
  if (m3c) {
    const int Rc = N + 1;
    float* xc = cacheScratch<float>("esm2.m3c.xc", (size_t)Rc * C);
    float* qkvc = cacheScratch<float>("esm2.m3c.qkvc", (size_t)Rc * 3 * C);
    unsigned gridC = blocks((C & 3) == 0 ? (size_t)Rc * (C >> 2) : (size_t)Rc * C);
    embedK<true><<<gridC, 256, 0, STREAM>>>(wtCompact, Wf("esm2/embed/weights"), xc, Rc, C, t.embedScale / (1.f - 1.f / N));
    runLayerNorm(xc, xh, Rc, C, Wf(blockName(0, "attn_norm", "scale")), Wf(blockName(0, "attn_norm", "offset")));
    gemmPre(xh, { blockName(0, "q", "weights"), blockName(0, "k", "weights"), blockName(0, "v", "weights") }, qkvc, Rc, C, 3 * C, 0.f, 1);
    masked_m3c::expandLayer0K<<<dim3((unsigned)N, (unsigned)chains), 256, 0, STREAM>>>(
        xc, qkvc, maskPos, x, qkv, N, chains, C);
  }
#endif
  for (int l = 0; l < t.layers; ++l) {
    if (earlier) for (int i = 0; i < chains; ++i) earlier(l, x + ((size_t)i * N + 1) * C);
    auto weight = [&](const char* module, const char* leaf) { return blockName(l, module, leaf); };
#if PLM_ESM2_OPT
#if (LF_PLM_MASKED_OPT & 2)
    if (m3c && l == t.layers - 1) {
      if (!attnNormReady) runLayerNorm(x, xh, R, C, Wf(weight("attn_norm", "scale")), Wf(weight("attn_norm", "offset")));
      attnNormReady = false;
      gemmPre(xh, { weight("q", "weights"), weight("k", "weights"), weight("v", "weights") }, qkv, R, C, 3 * C, 0.f, 1);
      const float* qbF = qkvBias(l, t.layers, C);
      for (int i = 0; i < chains; ++i) {
        biasRopeK<<<blocks((size_t)N * t.heads * 32), 256, 0, STREAM>>>(qkv + (size_t)i * N * 3 * C, qbF, cosSin, N, t.heads, C);
      }
      float* xDiag = cacheScratch<float>("esm2.m3c.diagx", (size_t)chains * C);
      masked_m3c::diagAttnK<float, half><<<dim3(t.heads, (unsigned)chains), 128, 0, STREAM>>>(
          qkv, (size_t)3 * C, qkv + C, (size_t)3 * C, qkv + 2 * C, (size_t)3 * C,
          maskPos, xh, N, t.heads, chains, 0.125f);
      masked_m3c::gatherDiagK<<<(unsigned)chains, 256, 0, STREAM>>>(x, maskPos, xDiag, N, chains, C);
      gemmPre(xh, { weight("attn_out", "weights") }, xDiag, chains, C, C, 1.f, 1);
      runLayerNorm(xDiag, xh, chains, C, Wf(weight("ffn_norm", "scale")), Wf(weight("ffn_norm", "offset")), Wf(weight("attn_out", "bias")));
      gemmPre(xh, { weight("fc1", "weights") }, h, chains, C, t.ffn, 0.f, 1);
      const size_t dFfnVec = (t.ffn & 3) == 0 ? (size_t)chains * (t.ffn >> 2) : (size_t)chains * t.ffn;
      biasGeluToHalfK<<<blocks(dFfnVec), 256, 0, STREAM>>>(h, Wf(weight("fc1", "bias")), xh, chains, t.ffn);
      gemmPre(xh, { weight("fc2", "weights") }, xDiag, chains, t.ffn, C, 1.f, 1);
      runLayerNorm(xDiag, out, chains, C, Wf("esm2/final_norm/scale"), Wf("esm2/final_norm/offset"), Wf(weight("fc2", "bias")));
      finalDone = true;
      break;
    }
#endif
#if LF_ESM2_FP8_ENABLED
    auto project16 = [&] {
#endif
#line 789
#if (LF_PLM_MASKED_OPT & 2)
    if (!(m3c && l == 0)) {
      if (!attnNormReady) runLayerNorm(x, xh, R, C, Wf(weight("attn_norm", "scale")), Wf(weight("attn_norm", "offset")));
      attnNormReady = false;
      gemmPre(xh, { weight("q", "weights"), weight("k", "weights"), weight("v", "weights") }, qkv, R, C, 3 * C, 0.f, groups);
    } else {
      attnNormReady = false;
    }
#else
    if (!attnNormReady) runLayerNorm(x, xh, R, C, Wf(weight("attn_norm", "scale")), Wf(weight("attn_norm", "offset")));
    attnNormReady = false;
    gemmPre(xh, { weight("q", "weights"), weight("k", "weights"), weight("v", "weights") }, qkv, R, C, 3 * C, 0.f, groups);
#endif
#if LF_ESM2_FP8_ENABLED
    };
    auto attend = [&](const Fp8Layer* p, const float* sx) {
    const float* qb = p ? nullptr : qkvBias(l, t.layers, C);
#else
    const float* qb = qkvBias(l, t.layers, C);
#endif
#line 793
    // Position numbers and the softmax restart at every BOS. Reuse one chain's score buffer.
    for (int i = 0; i < chains; ++i) {
      float* qkvChain = qkv + (size_t)i * N * 3 * C;
#if LF_ESM2_FP8_ENABLED
      if (p) {
        half* dst = useFlash && LF_ESM2_FLASH == 2 ? reinterpret_cast<half*>(h) : nullptr;
        esm2QkvFp8BiasRopeK<<<dim3(N, blocks(C / 2)), 256, 0, STREAM>>>(
            qkvChain, sx + (size_t)i * N, p->qkv.sw, p->qkv.bias, p->kb, p->vb, cosSin, dst, C);
        fp8Check();
      }
#endif
#line 796
#if LF_ESM2_FLASH && PLM_ESM2_OPT && (defined(LF_AF3_MAIN_TU) || defined(LF_PLM_MAIN_TU))
      if (useFlash) {
        half* packed = reinterpret_cast<half*>(h);
#if LF_ESM2_FP8_ENABLED
        if (!p) {
#endif
#if LF_ESM2_FLASH == 2
        biasRopePackK<<<blocks((size_t)N * t.heads * 32), 256, 0, STREAM>>>(qkvChain, qb, cosSin, packed, N, t.heads, C);
#else
        biasRopeK<<<blocks((size_t)N * t.heads * 32), 256, 0, STREAM>>>(qkvChain, qb, cosSin, N, t.heads, C);
#endif
#if LF_ESM2_FP8_ENABLED
        }
#endif
#if LF_ESM2_FLASH != 2
        packQkvgK<<<dim3(N, (C + 511) / 512), 256, 0, STREAM>>>(qkvChain, packed, C);
#endif
#line 805
        // flashGrid2R accumulates QK in half even with A16=false. This
        // form uses float for both products and scales Q inside the kernel.
        flashGridHalfRun<64, 4, 48>(packed, reinterpret_cast<const half*>(ctx), 0, nullptr,
                                    xh + (size_t)i * N * C, N, t.heads, 0, 1, false, 0.125f, nullptr);
        continue;
      }
#endif
#if LF_ESM2_FP8_ENABLED
      if (!p) {
#endif
      biasRopeK<<<blocks((size_t)N * t.heads * 32), 256, 0, STREAM>>>(qkvChain, qb, cosSin, N, t.heads, C);
#if LF_ESM2_FP8_ENABLED
      }
#endif
#line 813
      float* ctxChain = ctx + (size_t)i * N * C;
      // per head: S = K^T Q (col-major [keys, queries]), softmax over keys, ctx = V S
      for (int h0 = 0; h0 < t.heads; h0 += group) {
        const int g = std::min(group, t.heads - h0), o = h0 * 64;
        CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, N, N, 64, &one, qkvChain + C + o, 3 * C, 64, qkvChain + o, 3 * C, 64, &zero,
                                     S, N, (long long)N * N, g));
        runSoftmax(S, N, g * N, 0.125f);
        CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 64, N, N, &one, qkvChain + 2 * C + o, 3 * C, 64, S, N,
                                     (long long)N * N, &zero, ctxChain + o, C, 64, g));
      }
    }
#if LF_ESM2_FP8_ENABLED
    };
    if (fp8) {
      if (fp8->block(l, x, qkv, ctx, h, xh, useFlash, attend)) {
        if (l + 1 == state) { stateOut(); return; }
        continue;
      }
      fp8Cache().erase(fp8->device);
      fp8.reset();
    }
    project16();
    attend(nullptr, nullptr);
#endif
#line 824
    if (!useFlash) toHalfRowsK<<<blocks(rcVec), 256, 0, STREAM>>>(ctx, xh, (size_t)R * C);
    gemmPre(xh, { weight("attn_out", "weights") }, x, R, C, C, 1.f, groups);
    runLayerNorm(x, xh, R, C, Wf(weight("ffn_norm", "scale")), Wf(weight("ffn_norm", "offset")), Wf(weight("attn_out", "bias")));
    gemmPre(xh, { weight("fc1", "weights") }, h, R, C, t.ffn, 0.f, groups);
    biasGeluToHalfK<<<blocks(rFfnVec), 256, 0, STREAM>>>(h, Wf(weight("fc1", "bias")), xh, R, t.ffn);
    gemmPre(xh, { weight("fc2", "weights") }, x, R, t.ffn, C, 1.f, groups);
    const float* fc2Bias = Wf(weight("fc2", "bias"));
    if (l + 1 == state) {
      biasK<<<blocks(rcVec), 256, 0, STREAM>>>(x, fc2Bias, R, C);
      stateOut();
      return;
    }
    if (!earlier && l + 1 < t.layers) {
      runLayerNorm(x, xh, R, C, Wf(blockName(l + 1, "attn_norm", "scale")), Wf(blockName(l + 1, "attn_norm", "offset")), fc2Bias);
      attnNormReady = true;
    } else if (!earlier && l + 1 == t.layers && state < 0) {
      for (int i = 0; i < chains; ++i)
        runLayerNorm(x + ((size_t)i * N + 1) * C, out + (size_t)i * n * C, n, C,
                     Wf("esm2/final_norm/scale"), Wf("esm2/final_norm/offset"), fc2Bias);
      finalDone = true;
    } else {
      biasK<<<blocks(rcVec), 256, 0, STREAM>>>(x, fc2Bias, R, C);
    }
#else
#line 848
    const size_t r3cVec = (C & 3) == 0 ? (size_t)R * 3 * (C >> 2) : (size_t)R * 3 * C;
    layerNormK<float><<<(R + 7) / 8, 256, 0, STREAM>>>(x, xn, R, C, Wf(weight("attn_norm", "scale")), Wf(weight("attn_norm", "offset")));
    toHalfRowsK<<<blocks(rcVec), 256, 0, STREAM>>>(xn, xh, (size_t)R * C);
    gemmPre(xh, { weight("q", "weights"), weight("k", "weights"), weight("v", "weights") }, qkv, R, C, 3 * C, 0.f, groups);
    biasK<<<blocks(r3cVec), 256, 0, STREAM>>>(qkv, qkvBias(l, t.layers, C), R, 3 * C);
    for (int i = 0; i < chains; ++i) {
      float* qkvChain = qkv + (size_t)i * N * 3 * C;
      float* ctxChain = ctx + (size_t)i * N * C;
      ropeK<<<blocks((size_t)N * t.heads * 32), 256, 0, STREAM>>>(qkvChain, cosSin, N, t.heads, C);
      for (int h0 = 0; h0 < t.heads; h0 += group) {
        const int g = std::min(group, t.heads - h0), o = h0 * 64;
        CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, N, N, 64, &one, qkvChain + C + o, 3 * C, 64, qkvChain + o, 3 * C, 64, &zero,
                                     S, N, (long long)N * N, g));
        softmax(S, N, (unsigned)(g * N), 0.125f);
        CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 64, N, N, &one, qkvChain + 2 * C + o, 3 * C, 64, S, N,
                                     (long long)N * N, &zero, ctxChain + o, C, 64, g));
      }
    }
    toHalfRowsK<<<blocks(rcVec), 256, 0, STREAM>>>(ctx, xh, (size_t)R * C);
    gemmPre(xh, { weight("attn_out", "weights") }, x, R, C, C, 1.f, groups);
    biasK<<<blocks(rcVec), 256, 0, STREAM>>>(x, Wf(weight("attn_out", "bias")), R, C);
    layerNormK<float><<<(R + 7) / 8, 256, 0, STREAM>>>(x, xn, R, C, Wf(weight("ffn_norm", "scale")), Wf(weight("ffn_norm", "offset")));
    toHalfRowsK<<<blocks(rcVec), 256, 0, STREAM>>>(xn, xh, (size_t)R * C);
    gemmPre(xh, { weight("fc1", "weights") }, h, R, C, t.ffn, 0.f, groups);
    biasGeluK<<<blocks(rFfnVec), 256, 0, STREAM>>>(h, Wf(weight("fc1", "bias")), R, t.ffn);
    toHalfRowsK<<<blocks(rFfnVec), 256, 0, STREAM>>>(h, xh, (size_t)R * t.ffn);
    gemmPre(xh, { weight("fc2", "weights") }, x, R, t.ffn, C, 1.f, groups);
    biasK<<<blocks(rcVec), 256, 0, STREAM>>>(x, Wf(weight("fc2", "bias")), R, C);
    if (l + 1 == state) { stateOut(); return; }
#endif
  }
  // the final LayerNorm over the residues only (BOS and EOS dropped)
  if (!finalDone) {
    for (int i = 0; i < chains; ++i)
      runLayerNorm(x + ((size_t)i * N + 1) * C, out + (size_t)i * n * C, n, C,
                   Wf("esm2/final_norm/scale"), Wf("esm2/final_norm/offset"));
  }
}
}  // namespace esm2
