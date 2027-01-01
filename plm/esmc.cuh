// ESM-C's tower (cpu/esmc/tower.js is the reading) - the protein language model ESMFold2 reads, here so that any
// model can (plm: the language models, apart from the folding networks that read them):
//
//   h    = LN(x; attn_norm) @ qkv -> [q | k | v]
//   q, k = LN(q; q_norm), LN(k; k_norm)      over the FULL width, no offset, before the heads exist
//   q, k = RoPE(q, k)                         head 64, base 10000, split halves, position = row
//   x    = x + attn(q, k, v) @ attn_out       (attention within one chain: sequence ids)
//   x    = x + swiglu(LN(x; ffn_norm) @ fc1) @ fc2
//
// esmcTower hands every hidden state to its caller - the embedding, each block's, and the last one after the final
// LayerNorm - which is what ESMFold2's shim mixes (ef2/src/shim.cuh). Weights under "c/" (af3-any-model's
// lm/esmc*.bin.zst under its own names, towerKey: int8 codes kept resident); its float32 building blocks are ef2's
// ops.cuh.
#pragma once
#include "../af3/src/kshard.h"
#include "../ef2/src/ops.cuh"
#include "../af3/src/flash.cuh"   // (the attention on --fast, one chain)
#include "esmc_bipart_gopool.h"

#ifndef PLM_ESMC_OPT
#define PLM_ESMC_OPT 1
#endif
#ifndef LF_PLM_ESMC_NOSPILL
#define LF_PLM_ESMC_NOSPILL 1
#endif
#ifndef LF_PLM_ESMC_SLAB_DIRECT
#define LF_PLM_ESMC_SLAB_DIRECT 0
#endif
#if LF_PLM_ESMC_SLAB_DIRECT
#include <list>
#endif

__global__ void embedK(const int* __restrict__ ids, const float* __restrict__ table, float* __restrict__ x, int rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)table | (uintptr_t)x) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)rows * c4;
    if (t < n4) {
      int r = (int)(t / (size_t)c4), c = (int)(t % (size_t)c4);
      reinterpret_cast<float4*>(x)[t] = __ldg(reinterpret_cast<const float4*>(table + (size_t)ids[r] * C) + c);
    }
    return;
  }
  // (launched on a quarter of the grid where C is a multiple of four: each thread takes every grid-th value)
  const size_t total = (size_t)rows * C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < total; i += stride) x[i] = table[(size_t)ids[i / C] * C + i % C];
}
#else
;
#endif
// Precomputed exact pow(10000.0, -(2*d)/64.0) for d = 0..31 (avoids libdevice pow(double, double) in ropeK).
__device__ __constant__ double ESMC_INV_FREQ[32] = {
  0x1.0000000000000p+0,  0x1.7ff2224115d9ap-1,  0x1.1feb33c1c381ep-1,  0x1.afd1354c40d50p-2,
  0x1.43d136248490fp-2,  0x1.e5a84719edcd2p-3,  0x1.6c310e3769f3fp-3,  0x1.111aedafb9a9dp-3,
  0x1.999999999999ap-4,  0x1.33281b6744ae1p-4,  0x1.ccab8602d2697p-5,  0x1.59742aa36710dp-5,
  0x1.030dc4ea03a72p-5,  0x1.84869f47f170fp-6,  0x1.235a71c5ee5ccp-6,  0x1.b4f7e2b2c2a95p-7,
  0x1.47ae147ae147bp-7,  0x1.eb735f0ba1168p-8,  0x1.7089380241edfp-8,  0x1.145ceee91f40bp-8,
  0x1.9e7c6e43390b7p-9,  0x1.36d219065ac0cp-9,  0x1.d22a4fa316facp-10, 0x1.5d931bc235544p-10,
  0x1.0624dd2f1a9fcp-10, 0x1.892918d61a787p-11, 0x1.26d42cce9b24cp-11, 0x1.ba2e4b0e98677p-12,
  0x1.4b96be9c2da2cp-12, 0x1.f150280a2ace0p-13, 0x1.74eea61c12623p-13, 0x1.17a8e301c4436p-13
};
// rotary, split halves: channel d with d + 32 of each 64-wide head, position = row
__global__ void ropeK(float* x, int rows, int heads, int ld)
#if LF_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * heads * 32) return;
  int d = t & 31, h = (t >> 5) % heads, row = t / (32 * heads);
  float s, c;
  fastSincosD((double)row * ESMC_INV_FREQ[d], &s, &c);
  float* p = x + (size_t)row * ld + h * 64 + d;
  float a = p[0], b = p[32];
  p[0] = a * c - b * s;
  p[32] = a * s + b * c;
}
#else
;
#endif
__global__ void esmcRopeTableK(float2* __restrict__ cosSin, int rows)
#if LF_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 32) return;
  int d = t & 31, row = t >> 5;
  float s, c;
  fastSincosD((double)row * ESMC_INV_FREQ[d], &s, &c);
  cosSin[t] = make_float2(c, s);
}
#else
;
#endif
__global__ void esmcRopeTablePosK(float2* __restrict__ cosSin, const int* __restrict__ pos, int rows)
#if LF_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 32) return;
  int d = t & 31, row = t >> 5;
  float s, c;
  fastSincosD((double)pos[row] * ESMC_INV_FREQ[d], &s, &c);
  cosSin[t] = make_float2(c, s);
}
#else
;
#endif
// Fused LayerNorm(q; q_norm) + LayerNorm(k; k_norm) + RoPE(q, k) over C = heads * 64 (MAX_K = 2 * heads).
// Lane d = 0..31 owns both h * 64 + d (step 2*h) and h * 64 + 32 + d (step 2*h + 1), so RoPE pairs stay in-lane.
// PACK: flash's f16 row [q | k | v | gate] of 4C a position instead (packed, as esmcPackQkvgK would make it): a third
// slice of the grid (blockIdx.y 2) copies v beside q and k and sets the gate.
// FP8_EPI: qkv points to raw unscaled FP8 GEMM output D and scales by sx[row] * sw[col] on the fly.
__device__ __forceinline__ half satFloat2Half(float v) {
  return __float2half(isfinite(v) ? fminf(65504.f, fmaxf(-65504.f, v)) : v);
}
template <int MAX_K, bool PACK = false, bool FP8_EPI = false>
__global__ void __launch_bounds__(256, 2)
qkNormRopeK(const float* __restrict__ qkv, float* __restrict__ qOut, float* __restrict__ kOut,
            size_t rows, const float* __restrict__ qScale, const float* __restrict__ kScale,
            const float2* __restrict__ cosSin, float eps, half* __restrict__ packed = nullptr,
            const float* __restrict__ sx = nullptr, const float* __restrict__ sw = nullptr)
#if LF_OWN(2)
{
  constexpr int C = MAX_K * 32, HEADS = MAX_K / 2;
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  int isK = blockIdx.y;
  const float sxr = FP8_EPI ? __ldg(sx + row) : 1.f;
  if constexpr (PACK) {
    if (isK == 2) {
      const float* vr = qkv + row * (3 * C) + 2 * C;
      const float* swv = FP8_EPI ? (sw + 2 * C) : nullptr;
      half* pr = packed + row * (4 * (size_t)C);
      #pragma unroll 4
      for (int c = lane; c < C; c += 32) {
        float val = __ldg(vr + c);
        if constexpr (FP8_EPI) { val = __fmul_rn(sxr * __ldg(swv + c), val); }
        pr[2 * C + c] = satFloat2Half(val);
        pr[3 * C + c] = __float2half(65504.f);
      }
      return;
    }
  }
  const float* xr = qkv + row * (3 * C) + isK * C;
  const float* swr = FP8_EPI ? (sw + isK * C) : nullptr;
  float* yr = PACK ? nullptr : (isK ? kOut : qOut) + row * C;
  const float* scale = isK ? kScale : qScale;
  float xv[MAX_K];
  float s = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const int c = k * 32 + lane;
    float val = __ldg(xr + c);
    if constexpr (FP8_EPI) { val = __fmul_rn(sxr * __ldg(swr + c), val); }
    xv[k] = val;
    s += val;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s * (1.f / (float)C), v = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v * (1.f / (float)C) + eps);
  float2 cs = __ldg(cosSin + row * 32 + lane);
  #pragma unroll
  for (int h = 0; h < HEADS; ++h) {
    int c0 = h * 64 + lane, c1 = c0 + 32;
    float a = (xv[2 * h] - mean) * inv * __ldg(scale + c0);
    float b = (xv[2 * h + 1] - mean) * inv * __ldg(scale + c1);
    if constexpr (PACK) {
      half* pr = packed + row * (4 * (size_t)C) + isK * C;
      pr[c0] = satFloat2Half(a * cs.x - b * cs.y);
      pr[c1] = satFloat2Half(a * cs.y + b * cs.x);
    } else {
      yr[c0] = a * cs.x - b * cs.y;
      yr[c1] = a * cs.y + b * cs.x;
    }
  }
}
#else
;
#endif
// softmax over a score row, keys of another chain (sequence id) excluded; one warp (32 lanes) per (head, query) row
template <int MAX_K>
__global__ void __launch_bounds__(128, 4)
softmaxSeqRegK(float* __restrict__ S, const int* __restrict__ seq, int rows, int totalRows, float scale)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= (size_t)totalRows) return;
  int lane = threadIdx.x & 31;
  int q = (int)(row % (size_t)rows);
  int sq = __ldg(seq + q);
  float* s = S + row * rows;
  float sv[MAX_K];
  float m = -INFINITY;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    if (j < rows) {
      float v = __ldg(seq + j) == sq ? s[j] * scale : -INFINITY;
      sv[k] = v;
      m = fmaxf(m, v);
    }
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    if (j < rows) {
      float e = expf(sv[k] - m);
      sv[k] = e;
      sum += e;
    }
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float inv = 1.f / sum;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    if (j < rows) s[j] = sv[k] * inv;
  }
}
#else
;
#endif
__global__ void softmaxSeqK(float* __restrict__ S, const int* __restrict__ seq, int rows, int totalRows, float scale)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= (size_t)totalRows) return;
  int lane = threadIdx.x & 31;
  int q = (int)(row % (size_t)rows);
  int sq = __ldg(seq + q);
  float* s = S + row * rows;
  float m = -INFINITY;
  for (int j = lane; j < rows; j += 32) {
    float v = __ldg(seq + j) == sq ? s[j] * scale : -INFINITY;
    s[j] = v; m = fmaxf(m, v);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  float sum = 0.f;
  for (int j = lane; j < rows; j += 32) { float e = expf(s[j] - m); s[j] = e; sum += e; }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float inv = 1.f / sum;
  for (int j = lane; j < rows; j += 32) s[j] *= inv;
}
#else
;
#endif
inline void softmaxSeq(float* S, const int* seq, int rows, int totalRows, float scale) {
  unsigned g4 = (unsigned)((totalRows + 3) / 4);
  if (rows <= 128) softmaxSeqRegK<4><<<g4, 128, 0, STREAM>>>(S, seq, rows, totalRows, scale);
  else if (rows <= 256) softmaxSeqRegK<8><<<g4, 128, 0, STREAM>>>(S, seq, rows, totalRows, scale);
  else if (rows <= 512) softmaxSeqRegK<16><<<g4, 128, 0, STREAM>>>(S, seq, rows, totalRows, scale);
  else softmaxSeqK<<<(unsigned)((totalRows + 7) / 8), 256, 0, STREAM>>>(S, seq, rows, totalRows, scale);
}

struct Esmc { int rows, model, heads, ffn, layers, pair; float residualScale = 1.f; };

// a RESIDENT int8 matrix, af3-any-model's (lm/esmc*.bin.zst as published): [in, out] codes with a float32 scale a column
// of `out` (and a block of rows), expanded to float16 in scratch for one GEMM - ESM-C 6B is 6.4 GB as codes and 12.7 GB
// as float16, which no T4 holds
__global__ void expandColumnsInt8K(const signed char* __restrict__ q, const float* __restrict__ scale, __half* __restrict__ w,
                                   int out, int g)
#if LF_OWN(0)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (col < out) {
    size_t idx = (size_t)row * out + col;
    w[idx] = __float2half(__ldg(scale + (size_t)(row / g) * out + col) * (float)__ldg(q + idx));
  }
}
#else
;
#endif
// ...sixteen columns a thread (out a multiple of 16, the codes and w 16-byte aligned): a 16-byte read of codes, the
// scales as four float4, two 16-byte stores - the same numbers as expandColumnsInt8K, at the card's memory speed
__global__ void expandColumnsInt8V16K(const signed char* __restrict__ q, const float* __restrict__ scale, __half* __restrict__ w,
                                      int out, int g, size_t groups)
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
    h[2 * i] = __floats2half2_rn(s4.x * (float)(signed char)(u & 255), s4.y * (float)(signed char)((u >> 8) & 255));
    h[2 * i + 1] = __floats2half2_rn(s4.z * (float)(signed char)((u >> 16) & 255), s4.w * (float)(signed char)(u >> 24));
  }
  uint4* dst = reinterpret_cast<uint4*>(w + idx);
  dst[0] = *reinterpret_cast<const uint4*>(&h[0]);
  dst[1] = *reinterpret_cast<const uint4*>(&h[4]);
}
#else
;
#endif
#ifndef LF_ESMC_EXPAND8
#define LF_ESMC_EXPAND8 0
#endif

#if LF_ESMC_EXPAND8
// Coalesced RPT=8 bit-exact int8->fp16 expander: loads the 8 float scales once per 8 consecutive
// rows in the same scale block (g % 8 == 0) and emits one coalesced 16B uint4 store per row.
// Invariant: r0 must be a multiple of 8 (from blockIdx.y << 3); the eight-row scale reuse depends on it.
// Raises V100 HBM2 throughput from 453-471 GB/s (stock V16K) to 638-718 GB/s (1.41x-1.52x exact).
__global__ void expandColumnsInt8R8K(const signed char* __restrict__ q, const float* __restrict__ scale,
                                     __half* __restrict__ w, int in, int out, int g)
#if LF_OWN(0)
{
  const int col8 = blockIdx.x * blockDim.x + threadIdx.x;
  const int o8 = out >> 3;
  if (col8 >= o8) return;
  const int col = col8 << 3;
  const int r0 = blockIdx.y << 3;
  const float4* sc = reinterpret_cast<const float4*>(scale + (size_t)(r0 / g) * out + col);
  const float4 s0 = __ldg(sc + 0);
  const float4 s1 = __ldg(sc + 1);
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int row = r0 + k;
    if (row >= in) break;
    const size_t idx = (size_t)row * out + col;
    const uint2 c = __ldg(reinterpret_cast<const uint2*>(q + idx));
    const unsigned u0 = c.x, u1 = c.y;
    __half2 h[4];
    h[0] = __floats2half2_rn(s0.x * (float)(signed char)(u0 & 255), s0.y * (float)(signed char)((u0 >> 8) & 255));
    h[1] = __floats2half2_rn(s0.z * (float)(signed char)((u0 >> 16) & 255), s0.w * (float)(signed char)(u0 >> 24));
    h[2] = __floats2half2_rn(s1.x * (float)(signed char)(u1 & 255), s1.y * (float)(signed char)((u1 >> 8) & 255));
    h[3] = __floats2half2_rn(s1.z * (float)(signed char)((u1 >> 16) & 255), s1.w * (float)(signed char)(u1 >> 24));
    // The output is aligned for a vector store. The half2 array need
    // not have uint4 alignment, so copy its representation first.
    uint4 packed;
    memcpy(&packed, h, sizeof(packed));
    *reinterpret_cast<uint4*>(w + idx) = packed;
  }
}
#else
;
#endif
#endif

// (the launch: the sixteen-column form where the shapes and addresses allow it)
inline void expandColumnsInt8(const signed char* q, const float* scale, __half* w, int in, int out, int g) {
#if LF_ESMC_EXPAND8
  if (in > 0 && in <= 8 * 65535 && g >= 8 && (g & 7) == 0 && (out & 7) == 0 &&
      (((uintptr_t)q | (uintptr_t)scale | (uintptr_t)w) & 15) == 0) {
    const dim3 gr((unsigned)(((out >> 3) + 255) / 256), (unsigned)((in + 7) >> 3));
    expandColumnsInt8R8K<<<gr, 256, 0, STREAM>>>(q, scale, w, in, out, g);
    return;
  }
#endif
  if ((out & 15) == 0 && (((uintptr_t)q | (uintptr_t)scale | (uintptr_t)w) & 15) == 0) {
    const size_t groups = (size_t)in * (out >> 4);
    expandColumnsInt8V16K<<<blocks(groups), 256, 0, STREAM>>>(q, scale, w, out, g, groups);
    return;
  }
  expandColumnsInt8K<<<dim3((unsigned)((out + 255) / 256), (unsigned)in), 256, 0, STREAM>>>(q, scale, w, out, g);
}
__global__ void expandColumnsInt8F32K(const signed char* __restrict__ q, const float* __restrict__ scale, float* __restrict__ w,
                                      int out, int g)
#if LF_OWN(0)
{
  int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (col < out) {
    size_t idx = (size_t)row * out + col;
    w[idx] = __ldg(scale + (size_t)(row / g) * out + col) * (float)__ldg(q + idx);
  }
}
#else
;
#endif
// a block matrix the device holds as resident [in, out] int8 codes (from a loaded bundle)
inline bool towerResident(const std::string& w) { return M.isResident(towerKey(w)); }
// --fast on a card with FP8 tensor instructions (Ada, Hopper, Blackwell: cuBLASLt's e4m3 GEMMs, wgmma on Hopper): the
// tower's four GEMMs a block in e4m3, f32 accumulation, as biohub's esm runs ESM-C (esmfold2/fp8.py): each weight held
// e4m3 [out][in] (the TN layout an FP8 GEMM takes) with a scale an OUTPUT row (max|W| over the row / 448), made once on
// the device from what the tower already holds; each GEMM's f16 input quantised a ROW at a time the same way (ESM-C 6B's
// states carry a few large channels, so one scale a tensor leaves an ordinary row a handful of levels). cuBLASLt before
// 12.9 has no row-wise scales, so the GEMM runs unscaled into f32 and towerFp8EpilogueK applies both scales on the way
// into the output (and the residual add). An approximation, measured against the f16 tower in docs.
// The copy is 1 byte a weight beside the tower's own (6.4 GB for ESM-C 6B), so it is made only where the card has room
// for all of it, decided once a model for the whole tower (towerFp8Decide) - a fold never mixes the two forms.
inline bool towerFp8Possible() {
  return FAST && !proc().noFp8 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204 && ccOf() >= 89;
}
inline int TOWER_FP8 = -1;                      // -1 undecided, 0 the f16 tower, 1 the e4m3 copy

// Exact branchless lane-wise unsigned byte |int8| in [0..128] (handles -128 -> 128 without carry).
__device__ __forceinline__ unsigned absS8x4(unsigned u) {
  const unsigned neg = u & 0x80808080u;
  const unsigned mask = (neg - (neg >> 7)) | neg;
  return (u ^ mask) + (neg >> 7);
}
__device__ __forceinline__ unsigned packFp8x4(float a, float b, float c, float d) {
  return __nv_fp8x4_e4m3(make_float4(a, b, c, d)).__x;
}
// 2D-parallel vectorized (4 cols/thread = 128B/warp coalesced, high SM occupancy) bit-exact int8 column amax:
// uses monotonicity of |half(sc * q)| within each scale block so inner loop runs pure uint32 + __vmaxu4.
__global__ void __launch_bounds__(64)
towerInt8ColAmaxV4K(const signed char* __restrict__ q, const float* __restrict__ scale,
                    float* __restrict__ partial, int in, int out, int g, int splits)
#if LF_OWN(0)
{
  const int o4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int o = o4 << 2;
  if (o >= out) return;
  const int sp = blockIdx.y;
  const int chunk = (in + splits - 1) / splits;
  const int i0 = sp * chunk;
  const int i1 = min(in, i0 + chunk);
  const size_t stride = (size_t)(out >> 2);
  float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
  int i = i0;
  while (i < i1) {
    const int blk = i / g;
    const int blkEnd = min(i1, (blk + 1) * g);
    unsigned qm = 0u;
    const unsigned* qp = reinterpret_cast<const unsigned*>(q + (size_t)i * out + o);
    for (int r = i; r < blkEnd; ++r, qp += stride) qm = __vmaxu4(qm, absS8x4(__ldg(qp)));
    const float4 sc = __ldg(reinterpret_cast<const float4*>(scale + (size_t)blk * out + o));
    const float2 f01 = __half22float2(__floats2half2_rn(sc.x * (float)(qm & 255u), sc.y * (float)((qm >> 8) & 255u)));
    const float2 f23 = __half22float2(__floats2half2_rn(sc.z * (float)((qm >> 16) & 255u), sc.w * (float)(qm >> 24)));
    m0 = fmaxf(m0, fabsf(f01.x)); m1 = fmaxf(m1, fabsf(f01.y));
    m2 = fmaxf(m2, fabsf(f23.x)); m3 = fmaxf(m3, fabsf(f23.y));
    i = blkEnd;
  }
  *reinterpret_cast<float4*>(partial + (size_t)sp * out + o) = make_float4(m0, m1, m2, m3);
}
#else
;
#endif
// Scalar fallback for non-multiple-of-4 or unaligned int8 column amax.
__global__ void towerInt8ColAmaxPartialK(const signed char* __restrict__ q, const float* __restrict__ scale,
                                         float* __restrict__ partial, int in, int out, int g, int splits)
#if LF_OWN(0)
{
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  const int sp = blockIdx.y;
  const int chunk = (in + splits - 1) / splits;
  const int i0 = sp * chunk, i1 = min(in, i0 + chunk);
  float m = 0.f;
  int i = i0;
  while (i < i1) {
    const int blk = i / g, blkEnd = min(i1, (blk + 1) * g);
    int qm = 0;
    for (int r = i; r < blkEnd; ++r) qm = max(qm, abs((int)__ldg(q + (size_t)r * out + o)));
    m = fmaxf(m, fabsf(__half2float(__float2half(__ldg(scale + (size_t)blk * out + o) * (float)qm))));
    i = blkEnd;
  }
  partial[(size_t)sp * out + o] = m;
}
#else
;
#endif
// 2D-parallel column amax for f16 weight mirrors (300M/600M).
__global__ void towerHalfColAmaxPartialK(const half* __restrict__ w, float* __restrict__ partial,
                                         int in, int out, int splits)
#if LF_OWN(0)
{
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  const int sp = blockIdx.y;
  const int chunk = (in + splits - 1) / splits;
  const int i0 = sp * chunk, i1 = min(in, i0 + chunk);
  float m = 0.f;
  for (int i = i0; i < i1; ++i) m = fmaxf(m, fabsf(__half2float(__ldg(w + (size_t)i * out + o))));
  partial[(size_t)sp * out + o] = m;
}
#else
;
#endif
__global__ void towerColAmaxReduceK(const float* __restrict__ partial, float* __restrict__ sw, int out, int splits)
#if LF_OWN(0)
{
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  float m = 0.f;
  for (int sp = 0; sp < splits; ++sp) m = fmaxf(m, __ldg(partial + (size_t)sp * out + o));
  sw[o] = m > 0.f ? m / 448.f : 1.f;
}
#else
;
#endif
// Vectorized 64x64 int8 -> e4m3 quantize + bank-conflict-free 1-byte SMEM transpose (4-byte global loads & stores).
__global__ void __launch_bounds__(256)
towerInt8QuantT64K(const signed char* __restrict__ q, const float* __restrict__ scale,
                   const float* __restrict__ sw, __nv_fp8_e4m3* __restrict__ w8, int in, int out, int g)
#if LF_OWN(0)
{
  __shared__ unsigned char tile[64][65];
  const int o0 = blockIdx.x * 64, i0 = blockIdx.y * 64;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int o = o0 + tx * 4;
  if (o < out) {
    const float4 sw4 = __ldg(reinterpret_cast<const float4*>(sw + o));
    int blk = -1, nextBlkI = 0;
    float4 sc4 = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int r = ty; r < 64; r += 16) {
      const int i = i0 + r;
      if (i < in) {
        if (i >= nextBlkI) {
          blk = i / g;
          nextBlkI = (blk + 1) * g;
          sc4 = __ldg(reinterpret_cast<const float4*>(scale + (size_t)blk * out + o));
        }
        const unsigned c4 = __ldg(reinterpret_cast<const unsigned*>(q + (size_t)i * out + o));
        const float2 f01 = __half22float2(__floats2half2_rn(
            sc4.x * (float)(signed char)(c4 & 255u), sc4.y * (float)(signed char)((c4 >> 8) & 255u)));
        const float2 f23 = __half22float2(__floats2half2_rn(
            sc4.z * (float)(signed char)((c4 >> 16) & 255u), sc4.w * (float)(signed char)(c4 >> 24)));
        const unsigned p = packFp8x4(f01.x / sw4.x, f01.y / sw4.y, f23.x / sw4.z, f23.y / sw4.w);
        tile[r][tx * 4 + 0] = (unsigned char)(p & 255u);
        tile[r][tx * 4 + 1] = (unsigned char)((p >> 8) & 255u);
        tile[r][tx * 4 + 2] = (unsigned char)((p >> 16) & 255u);
        tile[r][tx * 4 + 3] = (unsigned char)(p >> 24);
      }
    }
  }
  __syncthreads();
  const int iOut = i0 + tx * 4;
  if (iOut < in) {
    #pragma unroll
    for (int r = ty; r < 64; r += 16) {
      const int oOut = o0 + r;
      if (oOut < out) {
        const unsigned p = (unsigned)tile[tx * 4 + 0][r] |
                           ((unsigned)tile[tx * 4 + 1][r] << 8) |
                           ((unsigned)tile[tx * 4 + 2][r] << 16) |
                           ((unsigned)tile[tx * 4 + 3][r] << 24);
        *reinterpret_cast<unsigned*>(w8 + (size_t)oOut * in + iOut) = p;
      }
    }
  }
}
#else
;
#endif
// Direct int8 -> e4m3 quantize + 32x32 transpose fallback for unaligned/odd shapes.
__global__ void towerInt8QuantTK(const signed char* __restrict__ q, const float* __restrict__ scale,
                                 const float* __restrict__ sw, __nv_fp8_e4m3* __restrict__ w8, int in, int out, int g)
#if LF_OWN(0)
{
  __shared__ __nv_fp8_e4m3 tile[32][33];
  const int o0 = blockIdx.x * 32, i0 = blockIdx.y * 32;
  const int oIn = o0 + threadIdx.x;
  const float swo = oIn < out ? __ldg(sw + oIn) : 1.f;
  int blk = -1, nextBlkI = 0;
  float sc = 0.f;
  #pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int i = i0 + y;
    __nv_fp8_e4m3 v{};
    if (i < in && oIn < out) {
      if (i >= nextBlkI) { blk = i / g; nextBlkI = (blk + 1) * g; sc = __ldg(scale + (size_t)blk * out + oIn); }
      const float vf = __half2float(__float2half(sc * (float)__ldg(q + (size_t)i * out + oIn)));
      v = __nv_fp8_e4m3(vf / swo);
    }
    tile[y][threadIdx.x] = v;
  }
  __syncthreads();
  const int iOut = i0 + threadIdx.x;
  #pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int o = o0 + y;
    if (o < out && iOut < in) w8[(size_t)o * in + iOut] = tile[threadIdx.x][y];
  }
}
#else
;
#endif
// w8[o][i] = e4m3(w[i][o] / sw[o]) for f16 mirrors, quantizing before 1-byte 32x32 SMEM transpose.
__global__ void towerQuantTK(const half* __restrict__ w, const float* __restrict__ sw, __nv_fp8_e4m3* __restrict__ w8,
                             int in, int out)
#if LF_OWN(0)
{
  __shared__ __nv_fp8_e4m3 tile[32][33];
  const int o0 = blockIdx.x * 32, i0 = blockIdx.y * 32;
  const int oIn = o0 + threadIdx.x;
  const float swo = oIn < out ? __ldg(sw + oIn) : 1.f;
  #pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int i = i0 + y;
    __nv_fp8_e4m3 v{};
    if (i < in && oIn < out) v = __nv_fp8_e4m3(__half2float(__ldg(w + (size_t)i * out + oIn)) / swo);
    tile[y][threadIdx.x] = v;
  }
  __syncthreads();
  const int iOut = i0 + threadIdx.x;
  #pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int o = o0 + y;
    if (o < out && iOut < in) w8[(size_t)o * in + iOut] = tile[threadIdx.x][y];
  }
}
#else
;
#endif
__device__ __forceinline__ void roundHalf4(float& a, float& b, float& c, float& d) {
  const float2 f0 = __half22float2(__floats2half2_rn(a, b));
  const float2 f1 = __half22float2(__floats2half2_rn(c, d));
  a = f0.x; b = f0.y; c = f1.x; d = f1.y;
}
// Register-cached uint4 (8 halves/thread) row-wise FP8 quantizer for in <= MAX_U4 * 1024 (128 threads/row).
template <int MAX_U4>
__global__ void __launch_bounds__(128)
towerQuantXRegK(const half* __restrict__ x, __nv_fp8_e4m3* __restrict__ x8, float* __restrict__ sx, int in)
#if LF_OWN(0)
{
  __shared__ float red[4];
  const int n8 = in >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)blockIdx.x * in);
  float v[MAX_U4][8];
  float m = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_U4; ++k) {
    const int idx = k * 128 + threadIdx.x;
    if (idx < n8) {
      const uint4 u = __ldg(xr + idx);
      const __half2* hp = reinterpret_cast<const __half2*>(&u);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(hp[j]);
        v[k][2 * j] = f.x; v[k][2 * j + 1] = f.y;
        m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
  }
  #pragma unroll
  for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  const float s = m > 0.f ? m / 448.f : 1.f, inv = 1.f / s;
  if (threadIdx.x == 0) sx[blockIdx.x] = s;
  uint2* yr = reinterpret_cast<uint2*>(x8 + (size_t)blockIdx.x * in);
  #pragma unroll
  for (int k = 0; k < MAX_U4; ++k) {
    const int idx = k * 128 + threadIdx.x;
    if (idx < n8) {
      yr[idx] = make_uint2(packFp8x4(v[k][0] * inv, v[k][1] * inv, v[k][2] * inv, v[k][3] * inv),
                           packFp8x4(v[k][4] * inv, v[k][5] * inv, v[k][6] * inv, v[k][7] * inv));
    }
  }
}
#else
;
#endif
// Generic row-wise FP8 quantizer fallback for arbitrary width/alignment.
__global__ void __launch_bounds__(256) towerQuantXK(const half* __restrict__ x, __nv_fp8_e4m3* __restrict__ x8,
                                                    float* __restrict__ sx, int in)
#if LF_OWN(0)
{
  __shared__ float red[8];
  const half* xr = x + (size_t)blockIdx.x * in;
  float m = 0.f;
  for (int i = threadIdx.x; i < in; i += 256) m = fmaxf(m, fabsf(__half2float(__ldg(xr + i))));
  for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = red[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) m = fmaxf(m, red[k]);
  const float s = m > 0.f ? m / 448.f : 1.f, inv = 1.f / s;
  if (threadIdx.x == 0) sx[blockIdx.x] = s;
  __nv_fp8_e4m3* yr = x8 + (size_t)blockIdx.x * in;
  for (int i = threadIdx.x; i < in; i += 256) yr[i] = __nv_fp8_e4m3(__half2float(__ldg(xr + i)) * inv);
}
#else
;
#endif
inline void towerQuantX(const half* xh, __nv_fp8_e4m3* x8, float* sx, size_t rows, int in) {
  if (rows == 0) return;
#if PLM_ESMC_OPT
  if ((in & 7) == 0 && (((uintptr_t)xh | (uintptr_t)x8) & 15) == 0 && in <= 4096) {
    if (in <= 1024) towerQuantXRegK<1><<<(unsigned)rows, 128, 0, STREAM>>>(xh, x8, sx, in);
    else if (in <= 2048) towerQuantXRegK<2><<<(unsigned)rows, 128, 0, STREAM>>>(xh, x8, sx, in);
    else if (in <= 3072) towerQuantXRegK<3><<<(unsigned)rows, 128, 0, STREAM>>>(xh, x8, sx, in);
    else towerQuantXRegK<4><<<(unsigned)rows, 128, 0, STREAM>>>(xh, x8, sx, in);
    return;
  }
#endif
  towerQuantXK<<<(unsigned)rows, 256, 0, STREAM>>>(xh, x8, sx, in);
}
// Y[r][o] = beta Y[r][o] + alpha sx[r] sw[o] D[r][o] (2D grid avoids 64-bit div and broadcasts sx[r]).
template <bool BETA_NZ>
__global__ void towerFp8Epilogue2DK(const float* __restrict__ D, float* __restrict__ Y, const float* __restrict__ sx,
                                    const float* __restrict__ sw, int o4, float alpha, float beta)
#if LF_OWN(0)
{
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c4 >= o4) return;
  const size_t r = blockIdx.y;
  const size_t idx = r * (size_t)o4 + c4;
  const float4 d = __ldg(reinterpret_cast<const float4*>(D) + idx);
  const float4 w = __ldg(reinterpret_cast<const float4*>(sw) + c4);
  const float a = alpha * __ldg(sx + r);
  float4 y = make_float4(__fmul_rn(a * w.x, d.x), __fmul_rn(a * w.y, d.y), __fmul_rn(a * w.z, d.z), __fmul_rn(a * w.w, d.w));
  if constexpr (BETA_NZ) {
    const float4 p = reinterpret_cast<const float4*>(Y)[idx];
    y.x = __fadd_rn(y.x, __fmul_rn(beta, p.x)); y.y = __fadd_rn(y.y, __fmul_rn(beta, p.y));
    y.z = __fadd_rn(y.z, __fmul_rn(beta, p.z)); y.w = __fadd_rn(y.w, __fmul_rn(beta, p.w));
  }
  reinterpret_cast<float4*>(Y)[idx] = y;
}
#else
;
#endif
__global__ void towerFp8EpilogueK(const float* __restrict__ D, float* __restrict__ Y, const float* __restrict__ sx,
                                  const float* __restrict__ sw, size_t rows, int out, float alpha, float beta)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
#if !PLM_ESMC_OPT
  if ((out & 3) == 0) {
    const int o4 = out >> 2;
    if (t >= rows * o4) return;
    const size_t r = t / o4; const int o = (int)(t - r * o4) * 4;
    const float4 d = reinterpret_cast<const float4*>(D)[t];
    const float4 w = *reinterpret_cast<const float4*>(sw + o);
    const float a = alpha * sx[r];
    float4 y = make_float4(a * w.x * d.x, a * w.y * d.y, a * w.z * d.z, a * w.w * d.w);
    if (beta != 0.f) { const float4 p = reinterpret_cast<const float4*>(Y)[t];
      y.x += beta * p.x; y.y += beta * p.y; y.z += beta * p.z; y.w += beta * p.w; }
    reinterpret_cast<float4*>(Y)[t] = y;
    return;
  }
#endif
  if (t >= rows * (size_t)out) return;
  const size_t r = t / out; const int o = (int)(t - r * out);
  const float y = alpha * __ldg(sx + r) * __ldg(sw + o) * __ldg(D + t);
  Y[t] = beta != 0.f ? beta * Y[t] + y : y;
}
#else
;
#endif
#ifndef LF_ESMC_FP8_SWIGLU
#define LF_ESMC_FP8_SWIGLU 1
#endif
#if LF_ESMC_FP8_SWIGLU
// FC1's beta=0 epilogue followed by swigluK<half>, without the [rows][2F] f32 round trip.
// Keep both left-associated f32 scale products, siluF, and the final RN half conversion unchanged.
__global__ void __launch_bounds__(256, 4)
towerFp8SwiGluK(const float* __restrict__ D, half* __restrict__ Y, const float* __restrict__ sx,
                const float* __restrict__ sw, size_t rows, int F, float alpha)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int f4 = F >> 2;
  if (t >= rows * (size_t)f4) return;
  const size_t r = t / f4; const int c4 = (int)(t - r * f4);
  const float4* dr = reinterpret_cast<const float4*>(D) + r * (2 * (size_t)f4);
  const float4 da = dr[c4], db = dr[f4 + c4];
  const float4 wa = reinterpret_cast<const float4*>(sw)[c4], wb = reinterpret_cast<const float4*>(sw)[f4 + c4];
  const float a = alpha * sx[r];
  const float4 av = make_float4(a * wa.x * da.x, a * wa.y * da.y, a * wa.z * da.z, a * wa.w * da.w);
  const float4 bv = make_float4(a * wb.x * db.x, a * wb.y * db.y, a * wb.z * db.z, a * wb.w * db.w);
  const __half2 h0 = __floats2half2_rn(siluF(av.x) * bv.x, siluF(av.y) * bv.y);
  const __half2 h1 = __floats2half2_rn(siluF(av.z) * bv.z, siluF(av.w) * bv.w);
  reinterpret_cast<uint2*>(Y)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
}
#else
;
#endif
#endif
inline void runTowerFp8Epilogue(const float* D, float* Y, const float* sx, const float* sw,
                                size_t rows, int out, float alpha, float beta) {
  if (rows == 0) return;
#if PLM_ESMC_OPT
  if ((out & 3) == 0 && rows <= 65535u && (((uintptr_t)D | (uintptr_t)Y | (uintptr_t)sw) & 15) == 0) {
    const int o4 = out >> 2;
    dim3 grid((unsigned)((o4 + 255) / 256), (unsigned)rows);
    if (beta != 0.f) towerFp8Epilogue2DK<true><<<grid, 256, 0, STREAM>>>(D, Y, sx, sw, o4, alpha, beta);
    else towerFp8Epilogue2DK<false><<<grid, 256, 0, STREAM>>>(D, Y, sx, sw, o4, alpha, beta);
    return;
  }
  towerFp8EpilogueK<<<blocks(rows * (size_t)out), 256, 0, STREAM>>>(D, Y, sx, sw, rows, out, alpha, beta);
#else
  towerFp8EpilogueK<<<blocks((out & 3) == 0 ? rows * (size_t)(out >> 2) : rows * (size_t)out), 256, 0, STREAM>>>(D, Y, sx, sw, rows, out, alpha, beta);
#endif
}

// Fused wide LayerNorm (+ optional dual shim output, + optional in-place FP8 residual epilogue) + bit-exact
// half-rounded row-wise FP8 quantization for C = 512 * V (V = 5 for ESM-C 6B C = 2560).
template <int V, bool DUAL, bool FUSE_EPI>
__global__ void __launch_bounds__(128)
layerNormFp8WideK(float* __restrict__ x, float* __restrict__ y1, __nv_fp8_e4m3* __restrict__ x8,
                  float* __restrict__ sxOut, const float* __restrict__ scale1, const float* __restrict__ offset1,
                  const float* __restrict__ scale2, const float* __restrict__ offset2, float eps,
                  const float* __restrict__ D = nullptr, const float* __restrict__ sxIn = nullptr,
                  const float* __restrict__ sw = nullptr, float alpha = 1.f)
#if LF_OWN(0)
{
  __shared__ float red[8];
  constexpr int C = V * 512;
  const size_t row = blockIdx.x;
  float* xr = x + row * C;
  float v[V][4], mean, inv;
  if constexpr (FUSE_EPI) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float a = alpha * __ldg(sxIn + row);
    const float4* dr = reinterpret_cast<const float4*>(D + row * C);
    const float4* sw4 = reinterpret_cast<const float4*>(sw);
    float4* x4 = reinterpret_cast<float4*>(xr);
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < V; ++k) {
      const int idx = k * 128 + t;
      float4 q = x4[idx];
      const float4 d = __ldg(dr + idx);
      const float4 wf = __ldg(sw4 + idx);
      q.x = __fadd_rn(q.x, __fmul_rn(a * wf.x, d.x)); q.y = __fadd_rn(q.y, __fmul_rn(a * wf.y, d.y));
      q.z = __fadd_rn(q.z, __fmul_rn(a * wf.z, d.z)); q.w = __fadd_rn(q.w, __fmul_rn(a * wf.w, d.w));
      x4[idx] = q;
      v[k][0] = q.x; v[k][1] = q.y; v[k][2] = q.z; v[k][3] = q.w;
      s += q.x + q.y + q.z + q.w;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (!lane) red[w] = s;
    __syncthreads();
    mean = (red[0] + red[1] + red[2] + red[3]) / (float)C;
    float q2 = 0.f;
    #pragma unroll
    for (int k = 0; k < V; ++k)
      #pragma unroll
      for (int j = 0; j < 4; ++j) { const float d = v[k][j] - mean; q2 += d * d; }
    #pragma unroll
    for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(~0u, q2, o);
    if (!lane) red[4 + w] = q2;
    __syncthreads();
    inv = rsqrtf((red[4] + red[5] + red[6] + red[7]) / (float)C + eps);
  } else {
    layerNormWideRow<V>(xr, v, mean, inv, eps, red);
  }
  float* yr1 = (DUAL && y1) ? y1 + row * C : nullptr;
  float b[V][4];
  float m = 0.f;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const int c = (k * 128 + threadIdx.x) * 4;
    float a1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float n = (v[k][j] - mean) * inv;
      if constexpr (DUAL) {
        if (yr1) a1[j] = n * __ldg(scale1 + c + j) + __ldg(offset1 + c + j);
        b[k][j] = n * __ldg(scale2 + c + j) + __ldg(offset2 + c + j);
      } else {
        float n2 = n;
        if (scale2) n2 *= __ldg(scale2 + c + j);
        if (offset2) n2 += __ldg(offset2 + c + j);
        b[k][j] = n2;
      }
    }
    if constexpr (DUAL) {
      if (yr1) layerNormWideStore(yr1, c, a1[0], a1[1], a1[2], a1[3]);
    }
    roundHalf4(b[k][0], b[k][1], b[k][2], b[k][3]);
    m = fmaxf(m, fmaxf(fmaxf(fabsf(b[k][0]), fabsf(b[k][1])), fmaxf(fabsf(b[k][2]), fabsf(b[k][3]))));
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  const float s = m > 0.f ? m / 448.f : 1.f, invS = 1.f / s;
  if (threadIdx.x == 0) sxOut[row] = s;
  unsigned* yr8 = reinterpret_cast<unsigned*>(x8 + row * C);
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    yr8[k * 128 + threadIdx.x] = packFp8x4(b[k][0] * invS, b[k][1] * invS, b[k][2] * invS, b[k][3] * invS);
  }
}
#else
;
#endif

// Fused warp-per-row LayerNorm (+ optional dual shim output, + optional in-place FP8 residual epilogue) +
// bit-exact half-rounded FP8 quantization for C = MAX_K * 32 (300M: MAX_K=30, 600M: MAX_K=36).
template <int MAX_K, bool DUAL, bool FUSE_EPI>
__global__ void __launch_bounds__(256, 2)
layerNormFp8RegK(float* __restrict__ x, float* __restrict__ y1, __nv_fp8_e4m3* __restrict__ x8,
                 float* __restrict__ sxOut, size_t rows, const float* __restrict__ scale1,
                 const float* __restrict__ offset1, const float* __restrict__ scale2,
                 const float* __restrict__ offset2, float eps, const float* __restrict__ D = nullptr,
                 const float* __restrict__ sxIn = nullptr, const float* __restrict__ sw = nullptr, float alpha = 1.f)
#if LF_OWN(0)
{
  constexpr int C = MAX_K * 32;
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float* xr = x + row * C;
  const float* dr = FUSE_EPI ? (D + row * C) : nullptr;
  const float a = FUSE_EPI ? (alpha * __ldg(sxIn + row)) : 0.f;
  float xv[MAX_K];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const int c = k * 32 + lane;
    float val = FUSE_EPI ? xr[c] : __ldg(xr + c);
    if constexpr (FUSE_EPI) {
      val = __fadd_rn(val, __fmul_rn(a * __ldg(sw + c), __ldg(dr + c)));
      xr[c] = val;
    }
    xv[k] = val;
    s += val;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s / (float)C;
  float v = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) { const float d = xv[k] - mean; v += d * d; }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float inv = rsqrtf(v / (float)C + eps);
  float* yr1 = (DUAL && y1) ? y1 + row * C : nullptr;
#if LF_PLM_ESMC_NOSPILL
  static_assert((MAX_K & 1) == 0, "layerNormFp8RegK expects even MAX_K");
  __half2 qh[MAX_K / 2];
  float m = 0.f;
  #pragma unroll
  for (int p = 0; p < MAX_K / 2; ++p) {
    float n2a, n2b;
    {
      const int k = 2 * p, c = k * 32 + lane;
      const float n = (xv[k] - mean) * inv;
      if constexpr (DUAL) {
        if (yr1) yr1[c] = n * __ldg(scale1 + c) + __ldg(offset1 + c);
        n2a = n * __ldg(scale2 + c) + __ldg(offset2 + c);
      } else {
        n2a = n;
        if (scale2) n2a *= __ldg(scale2 + c);
        if (offset2) n2a += __ldg(offset2 + c);
      }
    }
    {
      const int k = 2 * p + 1, c = k * 32 + lane;
      const float n = (xv[k] - mean) * inv;
      if constexpr (DUAL) {
        if (yr1) yr1[c] = n * __ldg(scale1 + c) + __ldg(offset1 + c);
        n2b = n * __ldg(scale2 + c) + __ldg(offset2 + c);
      } else {
        n2b = n;
        if (scale2) n2b *= __ldg(scale2 + c);
        if (offset2) n2b += __ldg(offset2 + c);
      }
    }
    const __half2 h = __floats2half2_rn(n2a, n2b);
    qh[p] = h;
    const float2 qf = __half22float2(h);
    m = fmaxf(m, fabsf(qf.x));
    m = fmaxf(m, fabsf(qf.y));
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  const float sc = m > 0.f ? m / 448.f : 1.f, invS = 1.f / sc;
  if (!lane) sxOut[row] = sc;
  __nv_fp8_e4m3* yr8 = x8 + row * C;
  #pragma unroll
  for (int p = 0; p < MAX_K / 2; ++p) {
    const float2 qf = __half22float2(qh[p]);
    yr8[(2 * p) * 32 + lane] = __nv_fp8_e4m3(qf.x * invS);
    yr8[(2 * p + 1) * 32 + lane] = __nv_fp8_e4m3(qf.y * invS);
  }
#else
  float m = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    const int c = k * 32 + lane;
    const float n = (xv[k] - mean) * inv;
    float n2;
    if constexpr (DUAL) {
      if (yr1) yr1[c] = n * __ldg(scale1 + c) + __ldg(offset1 + c);
      n2 = n * __ldg(scale2 + c) + __ldg(offset2 + c);
    } else {
      n2 = n;
      if (scale2) n2 *= __ldg(scale2 + c);
      if (offset2) n2 += __ldg(offset2 + c);
    }
    const float q = __half2float(__float2half(n2));
    xv[k] = q;
    m = fmaxf(m, fabsf(q));
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  const float sc = m > 0.f ? m / 448.f : 1.f, invS = 1.f / sc;
  if (!lane) sxOut[row] = sc;
  __nv_fp8_e4m3* yr8 = x8 + row * C;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) yr8[k * 32 + lane] = __nv_fp8_e4m3(xv[k] * invS);
#endif
}
#else
;
#endif

// Fused SwiGLU (+ optional raw FC1 FP8 epilogue) + bit-exact half-rounded FP8 quantization, 256 threads/row.
template <int MAX_V, bool FP8_EPI>
__global__ void __launch_bounds__(256)
swigluFp8K(const float* __restrict__ h, __nv_fp8_e4m3* __restrict__ x8, float* __restrict__ sxOut, int F,
           const float* __restrict__ sxIn = nullptr, const float* __restrict__ sw = nullptr)
#if LF_OWN(0)
{
  __shared__ float red[8];
  const size_t r = blockIdx.x;
  const int f4 = F >> 2;
  const float4* hr = reinterpret_cast<const float4*>(h + r * 2 * (size_t)F);
  const float4* sw4 = FP8_EPI ? reinterpret_cast<const float4*>(sw) : nullptr;
  const float sxr = FP8_EPI ? __ldg(sxIn + r) : 1.f;
#if LF_PLM_ESMC_NOSPILL
  __half2 outH[MAX_V][2];
#else
  float out[MAX_V][4];
#endif
  float m = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_V; ++k) {
    const int c4 = k * 256 + threadIdx.x;
    if (c4 < f4) {
      float4 a = __ldg(hr + c4);
      float4 b = __ldg(hr + f4 + c4);
      if constexpr (FP8_EPI) {
        const float4 wa = __ldg(sw4 + c4);
        const float4 wb = __ldg(sw4 + f4 + c4);
        a.x = __fmul_rn(sxr * wa.x, a.x); a.y = __fmul_rn(sxr * wa.y, a.y);
        a.z = __fmul_rn(sxr * wa.z, a.z); a.w = __fmul_rn(sxr * wa.w, a.w);
        b.x = __fmul_rn(sxr * wb.x, b.x); b.y = __fmul_rn(sxr * wb.y, b.y);
        b.z = __fmul_rn(sxr * wb.z, b.z); b.w = __fmul_rn(sxr * wb.w, b.w);
      }
      float o0 = siluF(a.x) * b.x, o1 = siluF(a.y) * b.y, o2 = siluF(a.z) * b.z, o3 = siluF(a.w) * b.w;
#if LF_PLM_ESMC_NOSPILL
      const __half2 h0 = __floats2half2_rn(o0, o1);
      const __half2 h1 = __floats2half2_rn(o2, o3);
      outH[k][0] = h0; outH[k][1] = h1;
      const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
      m = fmaxf(m, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
#else
      roundHalf4(o0, o1, o2, o3);
      out[k][0] = o0; out[k][1] = o1; out[k][2] = o2; out[k][3] = o3;
      m = fmaxf(m, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
#endif
    }
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = red[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) m = fmaxf(m, red[k]);
  const float sc = m > 0.f ? m / 448.f : 1.f, invS = 1.f / sc;
  if (threadIdx.x == 0) sxOut[r] = sc;
  unsigned* yr8 = reinterpret_cast<unsigned*>(x8 + r * (size_t)F);
  #pragma unroll
  for (int k = 0; k < MAX_V; ++k) {
    const int c4 = k * 256 + threadIdx.x;
#if LF_PLM_ESMC_NOSPILL
    if (c4 < f4) {
      const float2 f0 = __half22float2(outH[k][0]), f1 = __half22float2(outH[k][1]);
      yr8[c4] = packFp8x4(f0.x * invS, f0.y * invS, f1.x * invS, f1.y * invS);
    }
#else
    if (c4 < f4) yr8[c4] = packFp8x4(out[k][0] * invS, out[k][1] * invS, out[k][2] * invS, out[k][3] * invS);
#endif
  }
}
#else
;
#endif

struct TowerW8 { const __nv_fp8_e4m3* w; const float* sw; };
inline std::vector<void*> TOWER_W8_MEM;           // (projections and scales released together)
inline size_t TOWER_W8_BYTES = 0;
inline unsigned char* TOWER_W8_ARENA = nullptr;
inline size_t TOWER_W8_ARENA_CAP = 0;
inline size_t TOWER_W8_ARENA_USED = 0;
inline size_t TOWER_W8_ARENA_HINT = 0;
inline size_t towerAlign256(size_t n) { return (n + 255u) & ~size_t(255u); }
#if LF_PLM_ESMC_SLAB_DIRECT
#ifndef LF_ESMC_FC2_LN_FUSE
#define LF_ESMC_FC2_LN_FUSE 0
#endif
#ifndef LF_ESMC_FP8_NOSPLIT
#define LF_ESMC_FP8_NOSPLIT 0
#endif
inline LF_TLS bool ESMC_FORCE_NOSPLIT = false;
struct EsmcNoSplitScope {
  bool prev;
  explicit EsmcNoSplitScope(bool on) : prev(ESMC_FORCE_NOSPLIT) { ESMC_FORCE_NOSPLIT = on; }
  ~EsmcNoSplitScope() { ESMC_FORCE_NOSPLIT = prev; }
};
inline bool& towerW8DirectOnly() {
  static bool v = false;
  return v;
}
struct EsmcFp8Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t ws = 0;
};
struct EsmcFp8PlanCache {
  using Key = std::tuple<size_t, int, int, bool>;
  static constexpr size_t MAX_PLANS = 64;
  std::list<Key> lru;
  std::map<Key, std::pair<EsmcFp8Plan, typename std::list<Key>::iterator>> entries;
  size_t peak = 0;
  static void destroy(EsmcFp8Plan& pl) {
    if (pl.op) { cublasLtMatmulDescDestroy(pl.op); pl.op = nullptr; }
    if (pl.a) { cublasLtMatrixLayoutDestroy(pl.a); pl.a = nullptr; }
    if (pl.b) { cublasLtMatrixLayoutDestroy(pl.b); pl.b = nullptr; }
    if (pl.c) { cublasLtMatrixLayoutDestroy(pl.c); pl.c = nullptr; }
  }
  void clear() {
    for (auto& kv : entries) destroy(kv.second.first);
    entries.clear();
    lru.clear();
  }
  EsmcFp8Plan* find(const Key& k) {
    auto it = entries.find(k);
    if (it == entries.end()) return nullptr;
    lru.splice(lru.begin(), lru, it->second.second);
    return &it->second.first;
  }
  EsmcFp8Plan& put(const Key& k, EsmcFp8Plan pl) {
    while (entries.size() >= MAX_PLANS && !lru.empty()) {
      Key old = lru.back();
      lru.pop_back();
      auto oit = entries.find(old);
      if (oit != entries.end()) { destroy(oit->second.first); entries.erase(oit); }
    }
    lru.push_front(k);
    auto res = entries.emplace(k, std::make_pair(pl, lru.begin()));
    if (entries.size() > peak) peak = entries.size();
    return res.first->second.first;
  }
};
inline EsmcFp8PlanCache& esmcFp8PlanCache() {
  static EsmcFp8PlanCache c;
  return c;
}
inline size_t& plmMinFreeBytes() {
  static size_t v = SIZE_MAX;
  return v;
}
inline void plmSampleFreeBytes() {
  size_t f = 0, t = 0;
  if (cudaMemGetInfo(&f, &t) == cudaSuccess && f < plmMinFreeBytes()) plmMinFreeBytes() = f;
}
#endif
#if LF_PLM_ESMC_SLAB_DIRECT
inline void dropTowerCopies(std::map<std::string, TowerW8>& cache, bool force = false) {
  if (towerW8DirectOnly() && !force) return;
#else
inline void dropTowerCopies(std::map<std::string, TowerW8>& cache) {
#endif
  for (void* p : TOWER_W8_MEM) CK(lfFree(p));
  if (!TOWER_W8_MEM.empty()) ++MEM_GEN;
  TOWER_W8_MEM.clear(); TOWER_W8_BYTES = 0;
  TOWER_W8_ARENA = nullptr; TOWER_W8_ARENA_CAP = 0; TOWER_W8_ARENA_USED = 0;
  cache.clear();
#if LF_PLM_ESMC_SLAB_DIRECT
  towerW8DirectOnly() = false;
  esmcFp8PlanCache().clear();
#endif
}
inline std::map<std::string, TowerW8>& towerW8Cache() {
  static std::map<std::string, TowerW8> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] {
#if LF_PLM_ESMC_SLAB_DIRECT
    dropTowerCopies(cache, true); TOWER_FP8 = -1; TOWER_W8_ARENA_HINT = 0;
#else
    dropTowerCopies(cache); TOWER_FP8 = -1; TOWER_W8_ARENA_HINT = 0;
#endif
  }), true);
  (void)hook;
  return cache;
}
inline void* towerW8Alloc(size_t bytes) {
  const size_t aligned = towerAlign256(bytes);
  if (!TOWER_W8_ARENA && TOWER_W8_ARENA_HINT >= aligned) {
    if (devMalloc(&TOWER_W8_ARENA, TOWER_W8_ARENA_HINT) == cudaSuccess) {
      TOWER_W8_MEM.push_back(TOWER_W8_ARENA);
      TOWER_W8_BYTES += TOWER_W8_ARENA_HINT;
      TOWER_W8_ARENA_CAP = TOWER_W8_ARENA_HINT;
      TOWER_W8_ARENA_USED = 0;
    } else {
      cudaGetLastError();
      TOWER_W8_ARENA = nullptr;
      TOWER_W8_ARENA_HINT = 0;
    }
  }
  if (TOWER_W8_ARENA && TOWER_W8_ARENA_USED + aligned <= TOWER_W8_ARENA_CAP) {
    void* p = TOWER_W8_ARENA + TOWER_W8_ARENA_USED;
    TOWER_W8_ARENA_USED += aligned;
    return p;
  }
  void* p = nullptr;
  CK(devMalloc(&p, bytes));
  TOWER_W8_MEM.push_back(p);
  TOWER_W8_BYTES += bytes;
  return p;
}
#if !PLM_ESMC_OPT
__global__ void towerColAmaxK(const half* __restrict__ w, float* __restrict__ sw, int in, int out)
#if LF_OWN(0)
{
  int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  float m = 0.f;
  for (int i = 0; i < in; ++i) m = fmaxf(m, fabsf(__half2float(w[(size_t)i * out + o])));
  sw[o] = m > 0.f ? m / 448.f : 1.f;
}
#else
;
#endif
#endif
#if PLM_ESMC_OPT && LF_PLM_ESMC_SLAB_DIRECT
inline void quantizeInt8ToTowerW8(const signed char* codes, const float* scales32, int in, int out, int g,
                                  __nv_fp8_e4m3* w8, float* sw) {
  const int splits = std::min(64, std::max(1, (in + 31) / 32));
  float* partial = scratch<float>("tower.amax", (size_t)splits * out);
  const unsigned gx = (unsigned)((out + 255) / 256);
  if ((out & 3) == 0 && (((uintptr_t)codes | (uintptr_t)scales32 | (uintptr_t)partial) & 15) == 0) {
    const unsigned gx4 = (unsigned)(((out >> 2) + 63) / 64);
    towerInt8ColAmaxV4K<<<dim3(gx4, (unsigned)splits), 64, 0, STREAM>>>(codes, scales32, partial, in, out, g, splits);
  } else {
    towerInt8ColAmaxPartialK<<<dim3(gx, (unsigned)splits), 256, 0, STREAM>>>(codes, scales32, partial, in, out, g, splits);
  }
  towerColAmaxReduceK<<<gx, 256, 0, STREAM>>>(partial, sw, out, splits);
  if ((in & 3) == 0 && (out & 3) == 0 && (((uintptr_t)codes | (uintptr_t)scales32 | (uintptr_t)sw | (uintptr_t)w8) & 15) == 0) {
    towerInt8QuantT64K<<<dim3((unsigned)((out + 63) / 64), (unsigned)((in + 63) / 64)), dim3(16, 16), 0, STREAM>>>(
        codes, scales32, sw, w8, in, out, g);
  } else {
    towerInt8QuantTK<<<dim3((unsigned)((out + 31) / 32), (unsigned)((in + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
        codes, scales32, sw, w8, in, out, g);
  }
}
#endif
// one matrix's e4m3 copy, from the form the tower holds it in (rebuilt after parking)
inline TowerW8 towerW8(const std::string& w, int in, int out) {
  auto& cache = towerW8Cache();
  auto it = cache.find(w);
  if (it != cache.end()) return it->second;
#if LF_PLM_ESMC_SLAB_DIRECT
  if (towerW8DirectOnly()) {
    fprintf(stderr, "esmc: weight %s missing from direct-loaded FP8 cache\n", w.c_str());
    lfExit(1);
  }
#endif
#if PLM_ESMC_OPT
  auto* w8 = reinterpret_cast<__nv_fp8_e4m3*>(towerW8Alloc((size_t)in * out));
  auto* sw = reinterpret_cast<float*>(towerW8Alloc((size_t)out * sizeof(float)));
#if !LF_PLM_ESMC_SLAB_DIRECT
  const int splits = std::min(64, std::max(1, (in + 31) / 32));
  float* partial = scratch<float>("tower.amax", (size_t)splits * out);
  const unsigned gx = (unsigned)((out + 255) / 256);
#endif
  if (const std::string k = towerKey(w); M.isResident(k)) {   // [in, out] codes, a float32 scale a column
    ResidentInt8 r = M.residentInt8(k);
    if (!r.scales32 || r.rowBlocks <= 0 || r.rows != (size_t)in || r.block != out || r.elements != (size_t)in * out) {
      fprintf(stderr, "%s is not a [%d, %d] int8 matrix with a float32 scale a column\n", k.c_str(), in, out); lfExit(1);
    }
    const int g = (int)((r.rows + r.rowBlocks - 1) / r.rowBlocks);
#if LF_PLM_ESMC_SLAB_DIRECT
    quantizeInt8ToTowerW8(r.codes, r.scales32, in, out, g, w8, sw);
#else
    if ((out & 3) == 0 && (((uintptr_t)r.codes | (uintptr_t)r.scales32 | (uintptr_t)partial) & 15) == 0) {
      const unsigned gx4 = (unsigned)(((out >> 2) + 63) / 64);
      towerInt8ColAmaxV4K<<<dim3(gx4, (unsigned)splits), 64, 0, STREAM>>>(r.codes, r.scales32, partial, in, out, g, splits);
    } else {
      towerInt8ColAmaxPartialK<<<dim3(gx, (unsigned)splits), 256, 0, STREAM>>>(r.codes, r.scales32, partial, in, out, g, splits);
    }
    towerColAmaxReduceK<<<gx, 256, 0, STREAM>>>(partial, sw, out, splits);
    if ((in & 3) == 0 && (out & 3) == 0 && (((uintptr_t)r.codes | (uintptr_t)r.scales32 | (uintptr_t)sw | (uintptr_t)w8) & 15) == 0) {
      towerInt8QuantT64K<<<dim3((unsigned)((out + 63) / 64), (unsigned)((in + 63) / 64)), dim3(16, 16), 0, STREAM>>>(
          r.codes, r.scales32, sw, w8, in, out, g);
    } else {
      towerInt8QuantTK<<<dim3((unsigned)((out + 31) / 32), (unsigned)((in + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
          r.codes, r.scales32, sw, w8, in, out, g);
    }
#endif
  } else {
#if LF_PLM_ESMC_SLAB_DIRECT
    const int splits = std::min(64, std::max(1, (in + 31) / 32));
    float* partial = scratch<float>("tower.amax", (size_t)splits * out);
    const unsigned gx = (unsigned)((out + 255) / 256);
#endif
    const half* w16 = Wh(k);                                   // the f16 mirror, [in, out]
    towerHalfColAmaxPartialK<<<dim3(gx, (unsigned)splits), 256, 0, STREAM>>>(w16, partial, in, out, splits);
    towerColAmaxReduceK<<<gx, 256, 0, STREAM>>>(partial, sw, out, splits);
    towerQuantTK<<<dim3((unsigned)((out + 31) / 32), (unsigned)((in + 31) / 32)), dim3(32, 8), 0, STREAM>>>(w16, sw, w8, in, out);
  }
#else
  __nv_fp8_e4m3* w8; float* sw;
  CK(devMalloc(&w8, (size_t)in * out)); TOWER_W8_MEM.push_back(w8);
  CK(devMalloc(&sw, (size_t)out * sizeof(float))); TOWER_W8_MEM.push_back(sw);
  TOWER_W8_BYTES += (size_t)in * out + out * sizeof(float);
  {
    const half* w16;
    if (const std::string k = towerKey(w); M.isResident(k)) {
      ResidentInt8 r = M.residentInt8(k);
      if (!r.scales32 || r.rowBlocks <= 0 || r.rows != (size_t)in || r.block != out || r.elements != (size_t)in * out) {
        fprintf(stderr, "%s is not a [%d, %d] int8 matrix with a float32 scale a column\n", k.c_str(), in, out); lfExit(1);
      }
      __half* e = scratch<__half>("tower.w16", r.elements);
      const int g = (int)((r.rows + r.rowBlocks - 1) / r.rowBlocks);
      expandColumnsInt8(r.codes, r.scales32, e, in, out, g);
      w16 = e;
    } else w16 = Wh(towerKey(w));
    towerColAmaxK<<<(unsigned)((out + 255) / 256), 256, 0, STREAM>>>(w16, sw, in, out);
    towerQuantTK<<<dim3((out + 31) / 32, (in + 31) / 32), dim3(32, 8), 0, STREAM>>>(w16, sw, w8, in, out);
  }
#endif
  return cache[w] = TowerW8{w8, sw};
}
// whether this model's tower runs in e4m3: once a model, for every layer - where the card has room for every copy
// (`run`: the blocks this call runs - the arena is made for those, not for a whole tower that --layer or --sae stops early)
#if LF_PLM_ESMC_SLAB_DIRECT
inline bool towerFp8Decide(int layers, int C, int ffn, int run = -1, size_t extraBytes = 0) {
#else
inline bool towerFp8Decide(int layers, int C, int ffn, int run = -1) {
#endif
  towerW8Cache();
  if (TOWER_FP8 < 0) {
#if PLM_ESMC_OPT
    const size_t perLayer =
        towerAlign256((size_t)C * 3 * C) + towerAlign256(3 * (size_t)C * sizeof(float)) +
        towerAlign256((size_t)C * C) + towerAlign256((size_t)C * sizeof(float)) +
        towerAlign256((size_t)C * 2 * ffn) + towerAlign256(2 * (size_t)ffn * sizeof(float)) +
        towerAlign256((size_t)ffn * C) + towerAlign256((size_t)C * sizeof(float));
    const size_t bytes = (size_t)layers * perLayer;
#else
    const size_t bytes = (size_t)layers * ((size_t)C * (4 * (size_t)C + 3 * (size_t)ffn) + 4 * (6 * (size_t)C + 2 * (size_t)ffn));
#endif
    // an int8-resident tower (ESM-C 6B's blob, an export's codes): e4m3 on every FP8 card, in place of expanding each
    // matrix to f16 before every GEMM (22 ms of a 750-residue fold on a GH200) - one 8-bit form for another, crystal RMSDs
    // unchanged. An f16 mirror (600M, 300M): where the port's FP8 forms run (fp8Tensor) - on a GH200 e4m3 moved 600M's
    // pLDDT 1.5-1.9 on two gate cases for no time, its GEMMs being a sliver of the fold
    const bool int8 = towerResident("blocks/0/qkv/weights");
#if LF_PLM_ESMC_SLAB_DIRECT
    TOWER_FP8 = towerFp8Possible() && (int8 || fp8Tensor()) && (C & 15) == 0 && (ffn & 15) == 0 && roomFor(bytes + extraBytes) ? 1 : 0;
#else
    TOWER_FP8 = towerFp8Possible() && (int8 || fp8Tensor()) && (C & 15) == 0 && (ffn & 15) == 0 && roomFor(bytes) ? 1 : 0;
#endif
#if PLM_ESMC_OPT
    if (TOWER_FP8 == 1) TOWER_W8_ARENA_HINT = (size_t)(run < 0 ? layers : std::min(run, layers)) * perLayer;
#endif
  }
  return TOWER_FP8 == 1;
}
// Raw unscaled FP8 GEMM: D [rows][out] (f32) = X8 [rows][in] @ W8 [in][out]; returns W8.sw for caller-side epilogue.
inline const float* towerGemmFp8Raw(const __nv_fp8_e4m3* x8, const std::string& w, float* D, size_t rows, int in, int out) {
  TowerW8 W8 = towerW8(w, in, out);
#if LF_PLM_ESMC_SLAB_DIRECT
  static cublasLtHandle_t lt = nullptr;
  if (!lt) CB(cublasLtCreate(&lt));
  auto& plans = esmcFp8PlanCache();
  const bool noSplit = (LF_ESMC_FP8_NOSPLIT != 0) || ESMC_FORCE_NOSPLIT;
  auto key = std::make_tuple(rows, in, out, noSplit);
  EsmcFp8Plan* pl = plans.find(key);
  if (!pl) {
    EsmcFp8Plan np{};
    CB(cublasLtMatmulDescCreate(&np.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(np.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    CB(cublasLtMatmulDescSetAttribute(np.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    CB(cublasLtMatrixLayoutCreate(&np.a, CUDA_R_8F_E4M3, in, out, in));
    CB(cublasLtMatrixLayoutCreate(&np.b, CUDA_R_8F_E4M3, in, (uint64_t)rows, in));
    CB(cublasLtMatrixLayoutCreate(&np.c, CUDA_R_32F, out, (uint64_t)rows, out));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    if (noSplit) {
      uint32_t noRed = CUBLASLT_REDUCTION_SCHEME_NONE;
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &noRed, sizeof noRed));
    }
    cublasLtMatmulHeuristicResult_t res; int got = 0;
    for (size_t wsb : {(size_t)0, (size_t)32 << 20}) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb));
      if (cublasLtMatmulAlgoGetHeuristic(lt, np.op, np.a, np.b, np.c, np.c, pref, 1, &res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        np.algo = res.algo; np.ws = res.workspaceSize; break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { EsmcFp8PlanCache::destroy(np); fprintf(stderr, "no cuBLASLt FP8 algorithm for the tower's %zu x %d x %d\n", rows, in, out); lfExit(1); }
    pl = &plans.put(key, np);
  }
  const float one = 1.f, zero = 0.f;
  void* ws = pl->ws ? scratch<unsigned char>("esmc.fp8ws", pl->ws) : nullptr;
  CB(cublasLtMatmul(lt, pl->op, &one, W8.w, pl->a, x8, pl->b, &zero, D, pl->c, D, pl->c, &pl->algo, ws, pl->ws, STREAM));
#else
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; size_t ws; };
  static cublasLtHandle_t lt = nullptr;
  if (!lt) CB(cublasLtCreate(&lt));
  static std::map<std::tuple<size_t, int, int>, Plan> plans;
  auto key = std::make_tuple(rows, in, out);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    CB(cublasLtMatrixLayoutCreate(&pl.a, CUDA_R_8F_E4M3, in, out, in));
    CB(cublasLtMatrixLayoutCreate(&pl.b, CUDA_R_8F_E4M3, in, (uint64_t)rows, in));
    CB(cublasLtMatrixLayoutCreate(&pl.c, CUDA_R_32F, out, (uint64_t)rows, out));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res; int got = 0;
    for (size_t wsb : {(size_t)0, (size_t)32 << 20}) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.a, pl.b, pl.c, pl.c, pref, 1, &res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        pl.algo = res.algo; pl.ws = res.workspaceSize; break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { fprintf(stderr, "no cuBLASLt FP8 algorithm for the tower's %zu x %d x %d\n", rows, in, out); lfExit(1); }
    it = plans.emplace(key, pl).first;
  }
  Plan& pl = it->second;
  const float one = 1.f, zero = 0.f;
  void* ws = pl.ws ? scratch<unsigned char>("esmc.fp8ws", pl.ws) : nullptr;
  CB(cublasLtMatmul(lt, pl.op, &one, W8.w, pl.a, x8, pl.b, &zero, D, pl.c, D, pl.c, &pl.algo, ws, pl.ws, STREAM));
#endif
  return W8.sw;
}
// Y [rows][out] (f32) = alpha * X [rows][in] W [in][out] + beta * Y, through e4m3
// swiglu: FC1 only, write the fused f16 result to esmc.gh instead of Y (the caller keeps Y allocated).
inline void towerGemmFp8(const half* xh, const std::string& w, float* Y, size_t rows, int in, int out, float beta, float alpha,
                         bool swiglu = false) {
  __nv_fp8_e4m3* x8 = scratch<__nv_fp8_e4m3>("esmc.x8", rows * in);
  float* sx = scratch<float>("esmc.x8scale", rows);
  float* D = scratch<float>("esmc.fp8out", rows * out);
  towerQuantX(xh, x8, sx, rows, in);
  const float* sw = towerGemmFp8Raw(x8, w, D, rows, in, out);
#if LF_ESMC_FP8_SWIGLU
  if (swiglu) {   // FC1 only: beta == 0, out == 2F, F % 4 == 0; allocate gh at the same point as the unfused caller
    half* gh = scratch<half>("esmc.gh", rows * (out / 2));
    towerFp8SwiGluK<<<blocks(rows * (size_t)(out >> 3)), 256, 0, STREAM>>>(D, gh, sx, sw, rows, out / 2, alpha);
    return;
  }
#endif
  runTowerFp8Epilogue(D, Y, sx, sw, rows, out, alpha, beta);
}
inline void towerGemmPre(const half* xh, const std::string& w, float* Y, size_t rows, int in, int out, float beta = 0.f,
                         float alpha = 1.f) {
  if (TOWER_FP8 == 1) { towerGemmFp8(xh, w, Y, rows, in, out, beta, alpha); return; }
  if (const std::string k = towerKey(w); M.isResident(k)) {
    ResidentInt8 r = M.residentInt8(k);
    if (!r.scales32 || r.rowBlocks <= 0 || r.rows != (size_t)in || r.block != out || r.elements != (size_t)in * out) {
      fprintf(stderr, "%s is not a [%d, %d] int8 matrix with a float32 scale a column\n", k.c_str(), in, out); lfExit(1);
    }
    __half* w16 = scratch<__half>("tower.w16", r.elements);
    const int g = (int)((r.rows + r.rowBlocks - 1) / r.rowBlocks);
    expandColumnsInt8(r.codes, r.scales32, w16, in, out, g);
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, in, &alpha, w16, CUDA_R_16F, out, xh, CUDA_R_16F, in, &beta,
                    Y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return;
  }
  gemmHPre(xh, Wh(towerKey(w)), Y, rows, in, out, beta, alpha);
}
inline void towerGemm(const float* X, const std::string& w, float* Y, size_t rows, int in, int out, float beta = 0.f,
                      float alpha = 1.f, bool bf16 = false) {
  if (bf16) {
    size_t n = rows * in;
    auto* xb = scratch<__nv_bfloat16>("tower.xbf", n);
    size_t threads = !(n & 3) && !((uintptr_t)X & 15) && !((uintptr_t)xb & 7) ? n / 4 : n;
    toBf16WK<<<blocks(threads), 256, 0, STREAM>>>(X, xb, n);
    linear(xb, Y, rows, in, out, towerKey(w), false, beta, alpha);
    return;
  }
  if (const std::string k = towerKey(w); M.isResident(k)) {
    if (FAST) {
      __half* xh = scratch<__half>("gemmh.x", rows * in);
      toHalfK<<<blocks(rows * in), 256, 0, STREAM>>>(X, xh, rows * in);
      towerGemmPre(xh, w, Y, rows, in, out, beta, alpha);
      return;
    }
    ResidentInt8 r = M.residentInt8(k);
    if (!r.scales32 || r.rowBlocks <= 0 || r.rows != (size_t)in || r.block != out || r.elements != (size_t)in * out) {
      fprintf(stderr, "%s is not a [%d, %d] int8 matrix with a float32 scale a column\n", k.c_str(), in, out); lfExit(1);
    }
    float* w32 = scratch<float>("tower.w32", r.elements);
    const int g = (int)((r.rows + r.rowBlocks - 1) / r.rowBlocks);
    expandColumnsInt8F32K<<<dim3((unsigned)((out + 255) / 256), (unsigned)in), 256, 0, STREAM>>>(r.codes, r.scales32, w32, out, g);
    gemm(X, w32, Y, rows, in, out, beta, 0, 0, alpha);
    return;
  }
  // (alpha: the residual scale, on every path - it was the resident one's alone, and 300M's 0.9129 then exited here)
  if (FAST) gemmH(X, Wh(towerKey(w)), Y, rows, in, out, beta, alpha);
  else gemm(X, Cw(w), Y, rows, in, out, beta, 0, 0, alpha);
}

// Helpers dispatching fused LayerNorm (+ optional dual shim / FP8 epilogue) -> FP8 quantization when supported.
template <int MAX_K>
inline bool launchLnFp8Reg(float* x, float* y1, __nv_fp8_e4m3* x8, float* sxOut, size_t rows,
                           const float* scale1, const float* offset1, const float* scale2, const float* offset2,
                           bool dual, const float* D, const float* sxIn, const float* sw, float alpha) {
  const unsigned g8 = (unsigned)((rows + 7) / 8);
  if (dual && !D) layerNormFp8RegK<MAX_K, true, false><<<g8, 256, 0, STREAM>>>(x, y1, x8, sxOut, rows, scale1, offset1, scale2, offset2, 1e-5f);
  else if (!dual && D) layerNormFp8RegK<MAX_K, false, true><<<g8, 256, 0, STREAM>>>(x, nullptr, x8, sxOut, rows, nullptr, nullptr, scale2, offset2, 1e-5f, D, sxIn, sw, alpha);
  else if (!dual && !D) layerNormFp8RegK<MAX_K, false, false><<<g8, 256, 0, STREAM>>>(x, nullptr, x8, sxOut, rows, nullptr, nullptr, scale2, offset2, 1e-5f);
#if LF_PLM_ESMC_SLAB_DIRECT
  else if (rows <= 65535u && sxIn && sw && (((uintptr_t)x | (uintptr_t)x8 | (uintptr_t)D | (uintptr_t)sw) & 15) == 0 && (!y1 || ((uintptr_t)y1 & 15) == 0))
    layerNormFp8RegK<MAX_K, true, true><<<g8, 256, 0, STREAM>>>(x, y1, x8, sxOut, rows, scale1, offset1, scale2, offset2, 1e-5f, D, sxIn, sw, alpha);
#endif
  else return false;
  return true;
}
inline bool runLayerNormFp8(float* x, float* y1, __nv_fp8_e4m3* x8, float* sxOut, size_t rows, int C,
                            const float* scale1, const float* offset1, const float* scale2, const float* offset2,
                            bool dual, const float* D = nullptr, const float* sxIn = nullptr,
                            const float* sw = nullptr, float alpha = 1.f) {
#if !PLM_ESMC_OPT
  return false;
#endif
  if (rows == 0) return true;
  if (dual && (!scale2 || !offset2 || (y1 && (!scale1 || !offset1)))) return false;
  if (C == 960) return launchLnFp8Reg<30>(x, y1, x8, sxOut, rows, scale1, offset1, scale2, offset2, dual, D, sxIn, sw, alpha);
  if (C == 1152) return launchLnFp8Reg<36>(x, y1, x8, sxOut, rows, scale1, offset1, scale2, offset2, dual, D, sxIn, sw, alpha);
  if (C == 2560 && rows <= 2147483647u && (((uintptr_t)x | (uintptr_t)x8) & 15) == 0 &&
      (!y1 || ((uintptr_t)y1 & 15) == 0) && (!D || (((uintptr_t)D | (uintptr_t)sw) & 15) == 0)) {
    if (dual && !D) layerNormFp8WideK<5, true, false><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, x8, sxOut, scale1, offset1, scale2, offset2, 1e-5f);
    else if (!dual && D) layerNormFp8WideK<5, false, true><<<(unsigned)rows, 128, 0, STREAM>>>(x, nullptr, x8, sxOut, nullptr, nullptr, scale2, offset2, 1e-5f, D, sxIn, sw, alpha);
    else if (!dual && !D) layerNormFp8WideK<5, false, false><<<(unsigned)rows, 128, 0, STREAM>>>(x, nullptr, x8, sxOut, nullptr, nullptr, scale2, offset2, 1e-5f);
#if LF_PLM_ESMC_SLAB_DIRECT
    else if (rows <= 65535u && sxIn && sw)
      layerNormFp8WideK<5, true, true><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, x8, sxOut, scale1, offset1, scale2, offset2, 1e-5f, D, sxIn, sw, alpha);
#endif
    else return false;
    return true;
  }
  return false;
}
inline bool runSwigluFp8(const float* h, __nv_fp8_e4m3* x8, float* sxOut, size_t rows, int F,
                         const float* sxIn = nullptr, const float* sw = nullptr) {
#if !PLM_ESMC_OPT
  return false;
#endif
  if (rows == 0) return true;
  if ((F & 3) != 0 || rows > 2147483647u || (((uintptr_t)h | (uintptr_t)x8) & 15) != 0) return false;
  if (sxIn && ((uintptr_t)sw & 15) != 0) return false;
  if (F <= 4096) {
    if (sxIn) swigluFp8K<4, true><<<(unsigned)rows, 256, 0, STREAM>>>(h, x8, sxOut, F, sxIn, sw);
    else swigluFp8K<4, false><<<(unsigned)rows, 256, 0, STREAM>>>(h, x8, sxOut, F);
    return true;
  }
  if (F <= 7168) {
    if (sxIn) swigluFp8K<7, true><<<(unsigned)rows, 256, 0, STREAM>>>(h, x8, sxOut, F, sxIn, sw);
    else swigluFp8K<7, false><<<(unsigned)rows, 256, 0, STREAM>>>(h, x8, sxOut, F);
    return true;
  }
  return false;
}

// The fast tower uses flash within one chain, optionally also for disjoint runs of chains. The packed
// [q | k | v | gate] rows have f16's largest gate (sigmoid is 1 in f32). The 2R form accumulates QK in
// f16, the general form in f32. Both accumulate PV in f32 and return f16, so rounding differs from SGEMM.
inline LF_TLS bool ESMC_ONE_CHAIN = false;
__global__ void esmcPackQkvgK(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ qkv,
                              half* __restrict__ qkvg, size_t R, int C)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= R * (size_t)C) return;
  size_t pos = i / C; int c = (int)(i - pos * C);
  half* row = qkvg + pos * 4 * (size_t)C;
  row[c] = satFloat2Half(q[i]);
  row[C + c] = satFloat2Half(k[i]);
  row[2 * C + c] = satFloat2Half(qkv[pos * 3 * (size_t)C + 2 * C + c]);
  row[3 * C + c] = __float2half(65504.f);
}
#else
;
#endif

#ifndef LF_ESMC_CHAIN_FLASH
#define LF_ESMC_CHAIN_FLASH 0
#endif

struct EsmcChainBatch { size_t start; int len; size_t count; };

inline bool esmcFlash2R() {
  return !flashRegStaged() && fitsSmem(2 * fa2Stage<64, 4, 48, 1, 1>());
}
inline bool esmcChainFlashReady(size_t rows, int heads, int model) {
  if (heads <= 0 || heads > 65535 || rows > (size_t)(INT32_MAX / 32u / heads)) return false;
  if (model != heads * 64 || FLASH_QLO || FLASH_QHI) return false;
  return esmcFlash2R() || fitsSmem(2 * faStage<64, 4, FA_BK>());
}

// Only distinct runs partition the keys exactly as softmaxSeq does. Plan once for the whole tower.
inline std::vector<EsmcChainBatch> esmcChainBatches(const std::vector<int>& seq, const Esmc& e) {
  const int heads = e.heads;
  // grid.y is batch * heads. Keep even the generic ropeK index (rows * heads * 32) in int.
  if (heads <= 0 || heads > 65535 || seq.size() > INT32_MAX / 32u / heads) return {};
  if (e.model != heads * 64 || FLASH_QLO || FLASH_QHI) return {};
  // flashGridHalfLaunch checks two stages even when using register staging.
  if (!esmcFlash2R() && !fitsSmem(2 * faStage<64, 4, FA_BK>())) return {};
  const size_t maxBatch = 65535 / heads;
  std::set<int> seen;
  std::vector<EsmcChainBatch> batches;
  for (size_t start = 0, end; start < seq.size(); start = end) {
    if (!seen.insert(seq[start]).second) return {};
    end = start + 1;
    while (end < seq.size() && seq[end] == seq[start]) ++end;
    const int len = (int)(end - start);
    if (!batches.empty() && batches.back().len == len && batches.back().count < maxBatch)
      ++batches.back().count;
    else
      batches.push_back({start, len, 1});
  }
  return batches;
}

__global__ void esmcHalfToBf16K(const half* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)src | (uintptr_t)dst) & 7) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      uint2 in = __ldg(reinterpret_cast<const uint2*>(src) + t);
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&in.x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&in.y));
      __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
      reinterpret_cast<uint2*>(dst)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                                    *reinterpret_cast<const unsigned*>(&b1));
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) dst[i] = __float2bfloat16(__half2float(src[i]));
}
#else
;
#endif

#if LF_PLM_ESMC_SLAB_DIRECT
struct EsmcPending {
  const float* D = nullptr;
  const float* sx = nullptr;
  const float* sw = nullptr;
  float alpha = 1.f;
  int out = 0;
  size_t rows = 0;
  bool active() const { return D != nullptr; }
  void clear() { D = sx = sw = nullptr; out = 0; rows = 0; }
};
inline void flushEsmcPending(EsmcPending& p, float* x) {
  if (p.active()) {
    runTowerFp8Epilogue(p.D, x, p.sx, p.sw, p.rows, p.out, p.alpha, 1.f);
    p.clear();
  }
}
inline void esmcBlock(const Esmc& e, float* x, const int* seq, int layer, const float2* cosSin = nullptr,
                      bool preAttnNorm = false, const std::function<void(float*)>& afterAttention = {}, bool bf16 = false,
                      const std::vector<EsmcChainBatch>* chainRuns = nullptr, EsmcPending* pendOut = nullptr,
                      bool forceChainFlash = false) {
#else
inline void esmcBlock(const Esmc& e, float* x, const int* seq, int layer, const float2* cosSin = nullptr,
                      bool preAttnNorm = false, const std::function<void(float*)>& afterAttention = {}, bool bf16 = false,
                      const std::vector<EsmcChainBatch>* chainRuns = nullptr, bool forceChainFlash = false) {
#endif
  std::string B = "blocks/" + std::to_string(layer) + "/";
  size_t R = e.rows; int C = e.model;
  if (R == 0) return;
  bool useHalf = FAST && !bf16;
  const bool fp8 = (PLM_ESMC_OPT != 0) && useHalf && TOWER_FP8 == 1;
  const bool segmented = (LF_ESMC_CHAIN_FLASH || forceChainFlash) && chainRuns && !chainRuns->empty();
  const bool flashFits = esmcFlash2R() || fitsSmem(2 * faStage<64, 4, FA_BK>());
  const bool flashHere = (useHalf || bf16) && (ESMC_ONE_CHAIN || segmented) && C == e.heads * 64 &&
                         !FLASH_QLO && !FLASH_QHI && flashFits && e.heads > 0 && e.heads <= 65535 &&
                         R <= (size_t)INT_MAX;
  const bool fuseQkvEpi = fp8 && flashHere && cosSin && (C == 960 || C == 1152 || C == 2560);
  float* qkv = nullptr;
  const float* qkvSw = nullptr;
  float* qkvSx = nullptr;
  if (fp8) {
    auto* x8 = scratch<__nv_fp8_e4m3>("esmc.x8", R * std::max(C, e.ffn));
    float* sx = scratch<float>("esmc.x8scale", R);
    float* D = scratch<float>("esmc.fp8out", R * std::max(3 * C, 2 * e.ffn));
    if (!preAttnNorm) {
      if (!runLayerNormFp8(x, nullptr, x8, sx, R, C, nullptr, nullptr, Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"), false)) {
        half* xnh = scratch<half>("esmc.xnh", R * C);
        layerNorm<half>(x, xnh, R, C, Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
        towerQuantX(xnh, x8, sx, R, C);
      }
    }
    qkvSw = towerGemmFp8Raw(x8, B + "qkv/weights", D, R, C, 3 * C);
    qkvSx = sx;
    if (fuseQkvEpi) {
      qkv = D;
    } else {
      qkv = scratch<float>("esmc.qkv", R * 3 * C);
      runTowerFp8Epilogue(D, qkv, sx, qkvSw, R, 3 * C, 1.f, 0.f);
    }
  } else if (useHalf) {
    qkv = scratch<float>("esmc.qkv", R * 3 * C);
    half* xnh = scratch<half>("esmc.xnh", R * C);
    if (!preAttnNorm) layerNorm<half>(x, xnh, R, C, Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
    towerGemmPre(xnh, B + "qkv/weights", qkv, R, C, 3 * C);
  } else if (bf16) {
    qkv = scratch<float>("esmc.qkv", R * 3 * C);
    auto* xnb = scratch<__nv_bfloat16>("esmc.xnb", R * C);
    if (!preAttnNorm) layerNorm<__nv_bfloat16>(x, xnb, R, C, Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
    linear(xnb, qkv, R, C, 3 * C, towerKey(B + "qkv/weights"));
  } else {
    qkv = scratch<float>("esmc.qkv", R * 3 * C);
    float* xn = scratch<float>("esmc.xn", R * C);
    if (!preAttnNorm) layerNorm<float>(x, xn, R, C, Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
    towerGemm(xn, B + "qkv/weights", qkv, R, C, 3 * C, 0.f, 1.f, false);
  }
  const float* qScale = Cw(B + "q_norm/scale");
  const float* kScale = Cw(B + "k_norm/scale");
  float* q = nullptr; float* k = nullptr;
  bool packedQkvg = false;
  if (flashHere && cosSin && (C == 960 || C == 1152 || C == 1536 || C == 2560)) {
    half* qkvg = scratch<half>("esmc.qkvg", R * 4 * C);
    dim3 g((unsigned)((R + 7) / 8), 3);
    auto runPack = [&](auto tag) {
      constexpr int K = decltype(tag)::value;
      if constexpr (K != 48) {
        if (fuseQkvEpi) qkNormRopeK<K, true, true><<<g, 256, 0, STREAM>>>(qkv, nullptr, nullptr, R, qScale, kScale, cosSin, 1e-5f, qkvg, qkvSx, qkvSw);
        else qkNormRopeK<K, true, false><<<g, 256, 0, STREAM>>>(qkv, nullptr, nullptr, R, qScale, kScale, cosSin, 1e-5f, qkvg);
      } else {
        qkNormRopeK<K, true, false><<<g, 256, 0, STREAM>>>(qkv, nullptr, nullptr, R, qScale, kScale, cosSin, 1e-5f, qkvg);
      }
    };
    if (C == 960) runPack(std::integral_constant<int, 30>{});
    else if (C == 1152) runPack(std::integral_constant<int, 36>{});
    else if (C == 1536) runPack(std::integral_constant<int, 48>{});
    else runPack(std::integral_constant<int, 80>{});
    packedQkvg = true;
  } else if (cosSin && C == 960 && e.heads == 15) {
    q = scratch<float>("esmc.q", R * C); k = scratch<float>("esmc.k", R * C);
    qkNormRopeK<30><<<dim3((unsigned)((R + 7) / 8), 2), 256, 0, STREAM>>>(qkv, q, k, R, qScale, kScale, cosSin, 1e-5f);
  } else if (cosSin && C == 1152 && e.heads == 18) {
    q = scratch<float>("esmc.q", R * C); k = scratch<float>("esmc.k", R * C);
    qkNormRopeK<36><<<dim3((unsigned)((R + 7) / 8), 2), 256, 0, STREAM>>>(qkv, q, k, R, qScale, kScale, cosSin, 1e-5f);
  } else if ((useHalf || bf16) && cosSin && C == 1536 && e.heads == 24) {
    q = scratch<float>("esmc.q", R * C); k = scratch<float>("esmc.k", R * C);
    qkNormRopeK<48><<<dim3((unsigned)((R + 7) / 8), 2), 256, 0, STREAM>>>(qkv, q, k, R, qScale, kScale, cosSin, 1e-5f);
  } else {
    q = scratch<float>("esmc.q", R * C); k = scratch<float>("esmc.k", R * C);
    layerNorm(qkv, q, R, C, qScale, nullptr, 1e-5f, 3 * C, C);
    layerNorm(qkv + C, k, R, C, kScale, nullptr, 1e-5f, 3 * C, C);
    ropeK<<<blocks((size_t)R * e.heads * 32), 256, 0, STREAM>>>(q, (int)R, e.heads, C);
    ropeK<<<blocks((size_t)R * e.heads * 32), 256, 0, STREAM>>>(k, (int)R, e.heads, C);
  }
  bool ffnNormFp8Ready = false;
  if (flashHere) {
    half* qkvg = scratch<half>("esmc.qkvg", R * 4 * C);
    if (!packedQkvg) esmcPackQkvgK<<<blocks(R * C), 256, 0, STREAM>>>(q, k, qkv, qkvg, R, C);
    const bool twoR = esmcFlash2R();
    if (bf16) {
      auto* ctxb = scratch<__nv_bfloat16>("esmc.ctxbf", R * C);
      half* ctxh = twoR ? nullptr : scratch<half>("esmc.ctxh", R * C);
      half* zeroBias = nullptr;
      if (!twoR) {
        zeroBias = scratch<half>("esmc.zerobias", R + 256);
        CK(cudaMemsetAsync(zeroBias, 0, (R + 256) * sizeof(half), STREAM));
      }
      auto attendBf = [&](size_t start, int len, size_t count) {
        const half* in = qkvg + start * 4 * C;
        if (twoR) flashGrid2RRun<64, 4, 48, 1, 1, true, false, __nv_bfloat16>(in, nullptr, 0, ctxb + start * C, len, e.heads, count, 0.125f, nullptr);
        else flashGrid<half>(in, zeroBias, 0, nullptr, ctxh + start * C, len, e.heads, 64, 0, count, false, 0.125f);
      };
      if (segmented) {
        for (const auto& run : *chainRuns) attendBf(run.start, run.len, run.count);
      } else attendBf(0, (int)R, 1);
      if (!twoR) {
        const size_t n = R * (size_t)C;
        const size_t nt = ((n & 3) == 0 && (((uintptr_t)ctxh | (uintptr_t)ctxb) & 7) == 0) ? (n >> 2) : n;
        esmcHalfToBf16K<<<blocks(nt), 256, 0, STREAM>>>(ctxh, ctxb, n);
      }
      linear(ctxb, x, R, C, C, towerKey(B + "attn_out/weights"), false, 1.f, 1.f / e.residualScale);
    } else {
      half* ctxh = scratch<half>("esmc.ctxh", R * C);
      half* zeroBias = nullptr;
#if LF_ESMC_BIPART
      // RoPE and packing use global positions. Only attention sees local rows. Both launchers advance
      // by len * 4C inputs and len * C outputs per batch member, aligned since C is a multiple of 64.
      auto attend = [&](size_t start, int len, size_t count) {
        const half* in = qkvg + start * 4 * C;
        half* out = ctxh + start * C;
        if (!segmented && esmc_bipart::launch(in, cosSin, out, len, e.heads, count, 0.125f, STREAM)) return;
        if (!twoR && !zeroBias) {
          zeroBias = scratch<half>("esmc.zerobias", R + 256);
          CK(cudaMemsetAsync(zeroBias, 0, (R + 256) * sizeof(half), STREAM));
        }
        if (twoR) flashGrid2RRun<64, 4, 48, 1, 1, true>(in, nullptr, 0, out, len, e.heads, count, 0.125f, nullptr);
        else flashGrid<half>(in, zeroBias, 0, nullptr, out, len, e.heads, 64, 0, count, false, 0.125f);
      };
#else
      if (!twoR) {
        zeroBias = scratch<half>("esmc.zerobias", R + 256);
        CK(cudaMemsetAsync(zeroBias, 0, (R + 256) * sizeof(half), STREAM));
      }
      // RoPE and packing use global positions. Only attention sees local rows. Both launchers advance
      // by len * 4C inputs and len * C outputs per batch member, aligned since C is a multiple of 64.
      auto attend = [&](size_t start, int len, size_t count) {
        const half* in = qkvg + start * 4 * C;
        half* out = ctxh + start * C;
        if (twoR) flashGrid2RRun<64, 4, 48, 1, 1, true>(in, nullptr, 0, out, len, e.heads, count, 0.125f, nullptr);
        else flashGrid<half>(in, zeroBias, 0, nullptr, out, len, e.heads, 64, 0, count, false, 0.125f);
      };
#endif
      if (segmented) {
        for (const auto& run : *chainRuns) attend(run.start, run.len, run.count);
      } else attend(0, (int)R, 1);
      if (fp8 && !afterAttention) {
        auto* x8 = scratch<__nv_fp8_e4m3>("esmc.x8", R * std::max(C, e.ffn));
        float* sx = scratch<float>("esmc.x8scale", R);
        float* sx2 = scratch<float>("esmc.x8scale2", R);
        float* D = scratch<float>("esmc.fp8out", R * std::max(3 * C, 2 * e.ffn));
        towerQuantX(ctxh, x8, sx2, R, C);
        const float* sw = towerGemmFp8Raw(x8, B + "attn_out/weights", D, R, C, C);
        if (runLayerNormFp8(x, nullptr, x8, sx, R, C, nullptr, nullptr, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"),
                            false, D, sx2, sw, 1.f / e.residualScale)) {
          ffnNormFp8Ready = true;
        } else {
          runTowerFp8Epilogue(D, x, sx2, sw, R, C, 1.f / e.residualScale, 1.f);
        }
      } else {
        towerGemmPre(ctxh, B + "attn_out/weights", x, R, C, C, 1.f, 1.f / e.residualScale);
      }
    }
  } else {
    float* ctx = scratch<float>("esmc.ctx", R * C);
    // v stays in the packed buffer (row stride 3C); q and k were normalised out to stride C
    {
      // the heads a group at a time where every head's scores would not fit with room to spare - each head its own, so the
      // same arithmetic (ESM-C 6B's 40 heads at 16,683 rows were 44.5 GB of scores at once)
      int hg = e.heads;
      while (hg > 1 && !roomFor((size_t)hg * R * R * 4, { "esmc.scores" })) hg = (hg + 1) / 2;
      float* S = scratch<float>("esmc.scores", (size_t)hg * R * R);
      const float one = 1.f, zero = 0.f;
      for (int h0 = 0; h0 < e.heads; h0 += hg) {
        const int g = std::min(hg, e.heads - h0);
        CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)R, (int)R, 64, &one, k + h0 * 64, C, 64, q + h0 * 64, C, 64, &zero,
                                     S, (int)R, (long long)R * R, g));
        softmaxSeq(S, seq, (int)R, (int)(g * R), 0.125f);
        CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 64, (int)R, (int)R, &one, qkv + 2 * C + h0 * 64, 3 * C, 64, S,
                                     (int)R, (long long)R * R, &zero, ctx + h0 * 64, C, 64, g));
      }
    }
    towerGemm(ctx, B + "attn_out/weights", x, R, C, C, 1.f, 1.f / e.residualScale, bf16);   // x + f(x) / sqrt(layers / 36)
  }
  if (afterAttention) afterAttention(x);
  if (fp8) {
    auto* x8 = scratch<__nv_fp8_e4m3>("esmc.x8", R * std::max(C, e.ffn));
    float* sx = scratch<float>("esmc.x8scale", R);
    float* sx2 = scratch<float>("esmc.x8scale2", R);
    float* D = scratch<float>("esmc.fp8out", R * std::max(3 * C, 2 * e.ffn));
    if (!ffnNormFp8Ready) {
      if (!runLayerNormFp8(x, nullptr, x8, sx, R, C, nullptr, nullptr, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"), false)) {
        half* xnh = scratch<half>("esmc.xnh", R * C);
        layerNorm<half>(x, xnh, R, C, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"));
        towerQuantX(xnh, x8, sx, R, C);
      }
    }
    const float* sw1 = towerGemmFp8Raw(x8, B + "fc1/weights", D, R, C, 2 * e.ffn);
    if (!runSwigluFp8(D, x8, sx2, R, e.ffn, sx, sw1)) {
      float* h = scratch<float>("esmc.h", R * 2 * e.ffn);
      half* gh = scratch<half>("esmc.gh", R * e.ffn);
      runTowerFp8Epilogue(D, h, sx, sw1, R, 2 * e.ffn, 1.f, 0.f);
      swigluK<half><<<blocks((e.ffn & 3) == 0 ? R * (size_t)(e.ffn >> 2) : R * e.ffn), 256, 0, STREAM>>>(h, gh, R, e.ffn);
      towerQuantX(gh, x8, sx2, R, e.ffn);
    }
    const float* sw2 = towerGemmFp8Raw(x8, B + "fc2/weights", D, R, e.ffn, C);
#if LF_PLM_ESMC_SLAB_DIRECT
    if (pendOut && R <= 65535u && (C & 3) == 0 && (C == 960 || C == 1152 || C == 2560) &&
        (((uintptr_t)D | (uintptr_t)x | (uintptr_t)sw2) & 15) == 0) {
      *pendOut = {D, sx2, sw2, 1.f / e.residualScale, C, R};
    } else {
      runTowerFp8Epilogue(D, x, sx2, sw2, R, C, 1.f / e.residualScale, 1.f);
    }
#else
    runTowerFp8Epilogue(D, x, sx2, sw2, R, C, 1.f / e.residualScale, 1.f);
#endif
  } else if (useHalf) {
    float* h = scratch<float>("esmc.h", R * 2 * e.ffn);
    half* xnh = scratch<half>("esmc.xnh", R * C);
    layerNorm<half>(x, xnh, R, C, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"));
    // (#681 is reached only in the PLM_ESMC_OPT=0 reference build: `fp8` above is
    //  (PLM_ESMC_OPT != 0) && useHalf && TOWER_FP8 == 1, so with #714 on - the default - a half
    //  tower on the e4m3 copy takes the fp8 branch and never arrives here. TOWER_FP8 == 1 is the
    //  weights' copy, not the activations', which is why an e4m3 tower and a half path agree)
    const bool fusedGlu = LF_ESMC_FP8_SWIGLU && TOWER_FP8 == 1 && ccOf() == 90 && e.ffn > 0 && (e.ffn & 3) == 0;
    if (fusedGlu) towerGemmFp8(xnh, B + "fc1/weights", h, R, C, 2 * e.ffn, 0.f, 1.f, true);
    else towerGemmPre(xnh, B + "fc1/weights", h, R, C, 2 * e.ffn);
    half* gh = scratch<half>("esmc.gh", R * e.ffn);
    if (!fusedGlu) swigluK<half><<<blocks((e.ffn & 3) == 0 ? R * (size_t)(e.ffn >> 2) : R * e.ffn), 256, 0, STREAM>>>(h, gh, R, e.ffn);
    towerGemmPre(gh, B + "fc2/weights", x, R, e.ffn, C, 1.f, 1.f / e.residualScale);
  } else if (bf16) {
    float* h = scratch<float>("esmc.h", R * 2 * e.ffn);
    auto* xnb = scratch<__nv_bfloat16>("esmc.xnb", R * C);
    layerNorm<__nv_bfloat16>(x, xnb, R, C, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"));
    linear(xnb, h, R, C, 2 * e.ffn, towerKey(B + "fc1/weights"));
    auto* gb = scratch<__nv_bfloat16>("esmc.gb", R * e.ffn);
    swigluK<__nv_bfloat16><<<blocks((e.ffn & 3) == 0 ? R * (size_t)(e.ffn >> 2) : R * e.ffn), 256, 0, STREAM>>>(h, gb, R, e.ffn);
    linear(gb, x, R, e.ffn, C, towerKey(B + "fc2/weights"), false, 1.f, 1.f / e.residualScale);
  } else {
    float* h = scratch<float>("esmc.h", R * 2 * e.ffn);
    float* xn = scratch<float>("esmc.xn", R * C);
    float* g = scratch<float>("esmc.g", R * e.ffn);
    layerNorm<float>(x, xn, R, C, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"));
    towerGemm(xn, B + "fc1/weights", h, R, C, 2 * e.ffn, 0.f, 1.f, false);
    swigluK<float><<<blocks((e.ffn & 3) == 0 ? R * (size_t)(e.ffn >> 2) : R * e.ffn), 256, 0, STREAM>>>(h, g, R, e.ffn);
    towerGemm(g, B + "fc2/weights", x, R, e.ffn, C, 1.f, 1.f / e.residualScale, false);
  }
}

// the tower over ids [rows] (seq: each row's chain, attention stays within one): every hidden state handed to
// onState(k, x) - k 0 the embedding, k 1..layers-1 the blocks', k layers the last block's after final_norm. lastState
// below layers stops the tower once that state is handed over (cf-plm --layer: no block past it is run)
// cf-plm requests EF2's fused LayerNorm rounding without writing the unused shim output.
inline void esmcTower(const Esmc& e, const int* ids, const int* seq, const std::function<void(int, const float*)>& onState,
                      float* shimXn = nullptr, const float* shimScale = nullptr, const float* shimOffset = nullptr,
                      int lastState = -1, bool singleChain = false, bool matchFold = false,
                      const int* pos = nullptr, const std::vector<EsmcChainBatch>* extRuns = nullptr) {
  size_t R = e.rows; int C = e.model;
  std::vector<EsmcChainBatch> chainRuns;
  const bool useExt = extRuns && !extRuns->empty();
  const std::vector<EsmcChainBatch>* activeRuns = useExt ? extRuns : &chainRuns;
  ESMC_ONE_CHAIN = useExt ? false : singleChain;
  if (!useExt && !singleChain) {
    cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
    if (capturing == cudaStreamCaptureStatusNone && R > 0) {
      std::vector<int> h(R);
      CK(cudaMemcpyAsync(h.data(), seq, R * sizeof(int), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      ESMC_ONE_CHAIN = std::all_of(h.begin(), h.end(), [&](int v) { return v == h[0]; });
      if (LF_ESMC_CHAIN_FLASH && !ESMC_ONE_CHAIN && FAST) chainRuns = esmcChainBatches(h, e);
    }
  }
  float* x = scratch<float>("esmc.x", R * C);
  embedK<<<blocks((C & 3) == 0 ? R * (size_t)(C >> 2) : R * C), 256, 0, STREAM>>>(ids, W(towerKey("embed/weights")), x, (int)R, C);
  if (!shimXn && lastState == 0) { onState(0, x); return; }
  bool useHalf = FAST;
  towerFp8Decide(e.layers, C, e.ffn, lastState);
  const bool fp8 = (PLM_ESMC_OPT != 0) && useHalf && TOWER_FP8 == 1;
  float2* cosSin = reinterpret_cast<float2*>(scratch<float>("esmc.rope", R * 64));
  if (pos) esmcRopeTablePosK<<<blocks(R * 32), 256, 0, STREAM>>>(cosSin, pos, (int)R);
  else esmcRopeTableK<<<blocks(R * 32), 256, 0, STREAM>>>(cosSin, (int)R);
  const bool foldNorm = shimXn || matchFold;
#if LF_PLM_ESMC_SLAB_DIRECT
  const bool useFc2Fuse = fp8 && (LF_ESMC_FC2_LN_FUSE != 0);
  EsmcPending pend{};
  for (int l = 0; l < e.layers; ++l) {
    if (shimXn || (matchFold && l != lastState)) {
      std::string B = "blocks/" + std::to_string(l) + "/";
      if (fp8) {
        auto* x8 = scratch<__nv_fp8_e4m3>("esmc.x8", R * std::max(C, e.ffn));
        float* sx = scratch<float>("esmc.x8scale", R);
        if (!runLayerNormFp8(x, shimXn, x8, sx, R, C, shimScale, shimOffset,
                             Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"), true,
                             pend.D, pend.sx, pend.sw, pend.alpha)) {
          flushEsmcPending(pend, x);
          half* xnh = scratch<half>("esmc.xnh", R * C);
          layerNormDual<half>(x, shimXn, xnh, R, C, shimScale, shimOffset,
                              Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
          towerQuantX(xnh, x8, sx, R, C);
        } else {
          pend.clear();
        }
      } else if (useHalf) {
        flushEsmcPending(pend, x);
        half* xnh = scratch<half>("esmc.xnh", R * C);
        layerNormDual<half>(x, shimXn, xnh, R, C, shimScale, shimOffset,
                            Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
      } else {
        flushEsmcPending(pend, x);
        float* xn = scratch<float>("esmc.xn", R * C);
        layerNormDual<float>(x, shimXn, xn, R, C, shimScale, shimOffset,
                             Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
      }
    } else {
      flushEsmcPending(pend, x);
    }
    onState(l, x);
    if (l == lastState) return;
    const bool nextCanFuse = useFc2Fuse && (l + 1 < e.layers) && (shimXn || (matchFold && l + 1 != lastState));
    esmcBlock(e, x, seq, l, cosSin, foldNorm, {}, false, activeRuns, nextCanFuse ? &pend : nullptr, useExt);
  }
  flushEsmcPending(pend, x);
#else
  for (int l = 0; l < e.layers; ++l) {
    if (shimXn || (matchFold && l != lastState)) {
      std::string B = "blocks/" + std::to_string(l) + "/";
      if (fp8) {
        auto* x8 = scratch<__nv_fp8_e4m3>("esmc.x8", R * std::max(C, e.ffn));
        float* sx = scratch<float>("esmc.x8scale", R);
        if (!runLayerNormFp8(x, shimXn, x8, sx, R, C, shimScale, shimOffset,
                             Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"), true)) {
          half* xnh = scratch<half>("esmc.xnh", R * C);
          layerNormDual<half>(x, shimXn, xnh, R, C, shimScale, shimOffset,
                              Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
          towerQuantX(xnh, x8, sx, R, C);
        }
      } else if (useHalf) {
        half* xnh = scratch<half>("esmc.xnh", R * C);
        layerNormDual<half>(x, shimXn, xnh, R, C, shimScale, shimOffset,
                            Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
      } else {
        float* xn = scratch<float>("esmc.xn", R * C);
        layerNormDual<float>(x, shimXn, xn, R, C, shimScale, shimOffset,
                             Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
      }
    }
    onState(l, x);
    if (l == lastState) return;
    esmcBlock(e, x, seq, l, cosSin, foldNorm, {}, false, activeRuns, useExt);
  }
#endif
  float* last = scratch<float>("esmc.last", R * C);
  layerNorm(x, last, R, C, W(towerKey("final_norm/scale")), nullptr);
  onState(e.layers, last);
}
