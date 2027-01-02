// The full ESMFold2's MSA encoder (ESMFold2-Fast has none), float32. biohub's modeling_esmfold2.py MSAEncoder,
// MSAEncoderBlock, OuterProductMean and MSAPairWeightedAveraging (modeling_esmfold2_common.py) are the reading:
//
//   m = embed([one-hot(33) * mask | has_deletion | deletion_value]) + project_inputs(s_inputs)[token]
//   per block:  pair += OPM(m)                     Wout(outer(a, b)) / max(pair count, 1), the bias divided too
//               (not the last)  m += PWA(m, pair)  softmax over j of a head's LN(pair) logits, weighting
//                                                  each row's values, gated; m += SwiGLU transition(m)
//               pair += tri out, tri in, pair transition      (the trunk's pair-only block)
//
// Its input pair is z_init and its answer REPLACES the injection every pass (msa_encoder_overwrite). As biohub's,
// each pass encodes its own row draw (msaDraw, pass) under one column mask a fold; within msaMaxDepth rows every
// draw is the whole alignment and pass 0's encoding serves them all. Layout [row][token][channel] (af3's), which no einsum here minds.
#pragma once
#include "host_once.h"
#include "../../af3/src/kshard.h"
#include "trunk.cuh"
#include <map>
#include <random>

inline bool hasMsaEncoder() { return M.has("meta/msaBlocks") && M.meta("meta/msaBlocks") > 0; }

// one-hot rows of the embedding where the column is live, the two deletion features always (biohub masks only
// the one-hot: "bias-free MSAEncoder.embed requires zeroed padding"), plus the projected s_inputs
__global__ void msaEmbedEf2K(const int* rows, const float* del, const float* mask, const float* E, const float* fromInputs,
                             float* m, size_t count, int T, int C)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  int c = (int)(t % C); size_t row = t / C; int token = (int)(row % T);
  float d = del[row];
  float v = mask[row] > 0.f ? E[(size_t)rows[row] * C + c] : 0.f;
  if (d > 0.f) v += E[(size_t)33 * C + c];
  v += 1.57079632679489662f * atanf(d / 3.f) * E[(size_t)34 * C + c];
  m[t] = v + fromInputs[(size_t)token * C + c];
}
#else
;
#endif
// x [rows][a | b] (2H) times the row's mask, split into a [rows][H] and b [rows][H]
__global__ void opmSplitK(const float* x, const float* mask, float* a, float* b, size_t rows, int Hh)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Hh) return;
  size_t r = t / Hh; int c = (int)(t % Hh); float k = mask[r];
  a[t] = x[r * 2 * Hh + c] * k; b[t] = x[r * 2 * Hh + Hh + c] * k;
}
#else
;
#endif
// the projection's f32 rows [a | b] masked and rounded to f16, 16 bytes in a thread (Hh a multiple of 4). (The projection
// writes f32, not f16: a process's first f16-output cuBLASLt GEMM loads that kernel family - 126 ms of a cold A100 fold,
// more than the whole encoder saves; its f16-in, f32-out kernels are already resident)
__global__ void opmSplitFHV(const float* __restrict__ x, const float* __restrict__ mask,
                            half* __restrict__ a, half* __restrict__ b, size_t rows, int Hh)
#if LF_OWN2(0, 8)
{
  const unsigned H4 = (unsigned)Hh >> 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * H4) return;
  const size_t r = t / H4; const unsigned c4 = (unsigned)(t % H4);
  const float k = __ldg(mask + r);
  const float4 av = reinterpret_cast<const float4*>(x)[r * 2 * H4 + c4];
  const float4 bv = reinterpret_cast<const float4*>(x)[r * 2 * H4 + H4 + c4];
  const __half2 a0 = __floats2half2_rn(av.x * k, av.y * k), a1 = __floats2half2_rn(av.z * k, av.w * k);
  const __half2 b0 = __floats2half2_rn(bv.x * k, bv.y * k), b1 = __floats2half2_rn(bv.z * k, bv.w * k);
  reinterpret_cast<uint2*>(a)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1));
  reinterpret_cast<uint2*>(b)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1));
}
#else
;
#endif
// P [(i, c)][(j, e)] -> Pp [(i, j)][(c, e)]
__global__ void opmPermuteEf2K(const float* P, float* Pp, int bi, int T, int Hh)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)bi * T * Hh * Hh) return;
  int e = (int)(t % Hh); size_t r = t / Hh; int c = (int)(r % Hh); r /= Hh; int j = (int)(r % T); int i = (int)(r / T);
  Pp[t] = P[(((size_t)i * Hh + c) * T + j) * Hh + e];
}
#else
;
#endif
// ...into f16 (the default path's output projection reads it as f16 operands: half the bytes written)
__global__ void opmPermuteEf2VH(const float* __restrict__ P, half* __restrict__ Pp, int bi, int T, int Hh)
#if LF_OWN2(0, 8)
{
  const unsigned H4 = (unsigned)Hh >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * Hh * H4) return;
  const unsigned e4 = t % H4; unsigned r = t / H4; const unsigned c = r % Hh; r /= Hh; const unsigned j = r % T, i = r / T;
  const float4 v = reinterpret_cast<const float4*>(P)[(((size_t)i * Hh + c) * T + j) * H4 + e4];
  const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
  reinterpret_cast<uint2*>(Pp)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
}
#else
;
#endif
// pair[(i0 + i) j] += (X * scale + b) / max(count, 1)
__global__ void opmAddClampedK(float* pair, const float* X, const float* b, const float* count, int i0, int bi, int T, int C, float scale = 1.f)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)bi * T * C) return;
  int c = (int)(t % C); size_t ij = t / C;
  size_t at = (size_t)i0 * T + ij;
  pair[at * C + c] += (X[t] * scale + b[c]) / fmaxf(count[at], 1.f);
}
#else
;
#endif
__global__ void opmAddClampedV(float* __restrict__ pair, const float* __restrict__ X, const float* __restrict__ b,
                               const float* __restrict__ count, int i0, int bi, int T, int C, float scale)
#if LF_OWN2(0, 8)
{
  const unsigned C4 = (unsigned)C >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * C4) return;
  const unsigned c4 = t % C4, ij = t / C4;
  const size_t at = (size_t)i0 * T + ij;
  const float inv = 1.f / fmaxf(__ldg(count + at), 1.f);
  const float4 xv = reinterpret_cast<const float4*>(X)[t];
  const float4 bv = __ldg(reinterpret_cast<const float4*>(b) + c4);
  float4 pv = reinterpret_cast<const float4*>(pair)[at * C4 + c4];
  pv.x += (xv.x * scale + bv.x) * inv; pv.y += (xv.y * scale + bv.y) * inv;
  pv.z += (xv.z * scale + bv.z) * inv; pv.w += (xv.w * scale + bv.w) * inv;
  reinterpret_cast<float4*>(pair)[at * C4 + c4] = pv;
}
#else
;
#endif
#ifndef LF_EF2_MSA16
#define LF_EF2_MSA16 1
#endif
// the MSA encoder's outer product and pair-weighted averaging on f16 operands (16-bit rows, f32 sums) on the default path;
// --f32 keeps them float32 throughout (the GH200 branch's fe3907de: ef2.1 trunk -6.9% on an H100 PCIe). Off: --define=LF_EF2_MSA16=0
inline bool msaUseF16() { return FAST && LF_EF2_MSA16; }
LF_ONCE_EF2H void msaOuterProductMean(float* pair, const float* m, const float* mask, int S, int T, int Cm, int C,
                                const std::string& Bn)
#if LF_BODY_EF2H
{
  const int Hh = (int)M.meta("meta/opmHidden");
  size_t rows = (size_t)S * T;
  size_t per = (size_t)T * (2 * Hh * Hh + C) * 4;                  // a query row's outer products and its update
  int Bi = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 20) / per));
  // (the f16 permute indexes a block of query rows in 32 bits)
  const bool f16 = msaUseF16() && (Hh & 3) == 0 && (size_t)Bi * T * Hh * (Hh >> 2) < (1ull << 32);
  half* ah = nullptr; half* bh = nullptr; float* a = nullptr; float* b = nullptr;
  if (f16) {
    ah = scratch<half>("msa.opmah", rows * Hh); bh = scratch<half>("msa.opmbh", rows * Hh);
    half* lnh = scratch<half>("msa.lnh", rows * Cm);
    layerNormH(m, lnh, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
    float* xf = scratch<float>("msa.opmx", rows * 2 * Hh);
    ltGemm(lnh, Fh(Bn + "projection"), xf, false, rows, Cm, 2 * Hh, nullptr, false, 0.f);
    opmSplitFHV<<<blocks(rows * (Hh >> 2)), 256, 0, STREAM>>>(xf, mask, ah, bh, rows, Hh);
  } else {
    float* ln = scratch<float>("msa.ln", rows * Cm);
    layerNorm(m, ln, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
    float* x = scratch<float>("msa.opmx", rows * 2 * Hh);
    gemm(ln, F(Bn + "projection"), x, rows, Cm, 2 * Hh);
    a = scratch<float>("msa.opma", rows * Hh); b = scratch<float>("msa.opmb", rows * Hh);
    opmSplitK<<<blocks(rows * Hh), 256, 0, STREAM>>>(x, mask, a, b, rows, Hh);
  }
  const float one = 1.f, zero = 0.f;
  float* count = scratch<float>("msa.count", (size_t)T * T);      // count[i][j] = sum_s mask[s][i] mask[s][j]
  CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T, T, S, &one, mask, T, mask, T, &zero, count, T));
  float* P = scratch<float>("msa.opmP", (size_t)Bi * T * Hh * Hh);
  float* X = scratch<float>("msa.opmX", (size_t)Bi * T * C);
  if (f16) {
    // (P scaled by 1/S in the product - its f32 sums then rounded to f16 at O(1), never past f16's range however deep the
    // alignment - and by S again, in f32, where it is added: the GH200 branch's fe3907de)
    half* Pph = scratch<half>("msa.opmPph", (size_t)Bi * T * Hh * Hh);
    const float invS = 1.f / (float)S, scaleS = (float)S;
    for (int i0 = 0; i0 < T; i0 += Bi) {
      int bi = std::min(Bi, T - i0);
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, T * Hh, bi * Hh, S, &invS, bh, CUDA_R_16F, T * Hh, ah + (size_t)i0 * Hh, CUDA_R_16F,
                      T * Hh, &zero, P, CUDA_R_32F, T * Hh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      opmPermuteEf2VH<<<blocks((size_t)bi * T * Hh * (Hh >> 2)), 256, 0, STREAM>>>(P, Pph, bi, T, Hh);
      ltGemm(Pph, Fh(Bn + "output"), X, false, (size_t)bi * T, Hh * Hh, C, nullptr, false, 0.f);
      const size_t g = (size_t)bi * T * (C >> 2);
      if ((C & 3) == 0 && g < (1ull << 32)) opmAddClampedV<<<blocks(g), 256, 0, STREAM>>>(pair, X, F(Bn + "outputBias"), count, i0, bi, T, C, scaleS);
      else opmAddClampedK<<<blocks((size_t)bi * T * C), 256, 0, STREAM>>>(pair, X, F(Bn + "outputBias"), count, i0, bi, T, C, scaleS);
    }
    return;
  }
  float* Pp = scratch<float>("msa.opmPp", (size_t)Bi * T * Hh * Hh);
  for (int i0 = 0; i0 < T; i0 += Bi) {
    int bi = std::min(Bi, T - i0);
    // row-major P [(i, c)][(j, e)] = sum_s a[s, i, c] b[s, j, e]; col-major P^T = b (T*H x S) a_blk^T
    CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T * Hh, bi * Hh, S, &one, b, T * Hh, a + (size_t)i0 * Hh, T * Hh, &zero,
                   P, T * Hh));
    opmPermuteEf2K<<<blocks((size_t)bi * T * Hh * Hh), 256, 0, STREAM>>>(P, Pp, bi, T, Hh);
    gemm(Pp, F(Bn + "output"), X, (size_t)bi * T, Hh * Hh, C);
    opmAddClampedK<<<blocks((size_t)bi * T * C), 256, 0, STREAM>>>(pair, X, F(Bn + "outputBias"), count, i0, bi, T, C);
  }
}
#else
;
#endif
// w[h][i][j] = softmax over j of flat[(i j)][h] (every token is real: no mask)
// (Tr: the rows i held - a share of them on several GPUs, flat and w those rows alone; 0 for all T)
__global__ void pwaSoftmaxK(const float* flat, float* w, int T, int heads, int Tr = 0)
#if LF_OWN2(0, 8)
{
  const int Rn = Tr ? Tr : T;
  size_t rowId = blockIdx.x; int h = (int)(rowId / Rn), i = (int)(rowId % Rn);
  float* out = w + rowId * T;
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < T; j += blockDim.x) { float v = flat[((size_t)i * T + j) * heads + h]; out[j] = v; mx = fmaxf(mx, v); }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads(); mx = red[0]; __syncthreads();
  float s = 0;
  for (int j = threadIdx.x; j < T; j += blockDim.x) { float e = expf(out[j] - mx); out[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads();
  float inv = 1.f / red[0];
  for (int j = threadIdx.x; j < T; j += blockDim.x) out[j] *= inv;
}
#else
;
#endif

#ifndef LF_MSAP_PWA_SOFTMAX_H
#define LF_MSAP_PWA_SOFTMAX_H 1
#endif
#if LF_MSAP_PWA_SOFTMAX_H
// pwaSoftmaxK + pwaWeightsHK, keeping each thread's logits/exponentials in registers.
// Keep the 128-thread stride, both reduction trees, and the f32 rounding before f16.
template <int K>
__global__ void __launch_bounds__(128)
pwaSoftmaxHK(const float* flat, half* wh, int T, int Tp, int heads)
#if LF_OWN2(0, 7)
{
  size_t rowId = blockIdx.x; int h = (int)(rowId / T), i = (int)(rowId % T);
  half* out = wh + rowId * Tp;
  __shared__ float red[32];
  float values[K], mx = -INFINITY;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    int j = threadIdx.x + k * 128;
    if (j < T) { float v = flat[((size_t)i * T + j) * heads + h]; values[k] = v; mx = fmaxf(mx, v); }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads(); mx = red[0]; __syncthreads();
  float s = 0;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    int j = threadIdx.x + k * 128;
    if (j < T) { float e = expf(values[k] - mx); values[k] = e; s = __fadd_rn(s, e); }
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads();
  float inv = 1.f / red[0];
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    int j = threadIdx.x + k * 128;
    if (j < T) out[j] = __float2half(__fmul_rn(values[k], inv));
  }
  for (int j = T + threadIdx.x; j < Tp; j += 128) out[j] = __float2half(0.f);
}
#else
;
#endif
// Bounded register use; larger rows retain the streaming baseline. Only grid.x is used.
inline bool pwaSoftmaxH(const float* flat, half* wh, int T, int Tp, int heads) {
  if (T <= 0 || T > 4096 || Tp < T || heads <= 0 || (size_t)heads * T > 2147483647u) return false;
  const unsigned rows = (unsigned)((size_t)heads * T);
  if (T <= 512) pwaSoftmaxHK<4><<<rows, 128, 0, STREAM>>>(flat, wh, T, Tp, heads);
  else if (T <= 1024) pwaSoftmaxHK<8><<<rows, 128, 0, STREAM>>>(flat, wh, T, Tp, heads);
  else if (T <= 2048) pwaSoftmaxHK<16><<<rows, 128, 0, STREAM>>>(flat, wh, T, Tp, heads);
  else pwaSoftmaxHK<32><<<rows, 128, 0, STREAM>>>(flat, wh, T, Tp, heads);
  return true;
}
#endif
// v [s][j][h d + e] -> [h][j][s][e]
template <class TI, class TO>
__global__ void pwaToHeadsK(const TI* v, TO* out, int S, int T, int heads, int d)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * heads * d) return;
  int e = (int)(t % d); size_t r = t / d; int s = (int)(r % S); r /= S; int j = (int)(r % T); int h = (int)(r / T);
  out[t] = v[((size_t)s * T + j) * heads * d + h * d + e];
}
#else
;
#endif
// o [h][i][s][e] -> [s][i][h d + e], times sigmoid(gate)
__device__ __forceinline__ float pwaF(float x) { return x; }
__device__ __forceinline__ float pwaF(half x) { return __half2float(x); }
__device__ __forceinline__ void pwaPut(float* p, float v) { *p = v; }
__device__ __forceinline__ void pwaPut(half* p, float v) { *p = __float2half(v); }
template <class TV>
__global__ void pwaFromHeadsK(const TV* o, const TV* gate, TV* out, int S, int T, int heads, int d)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * heads * d) return;
  int c = (int)(t % (heads * d)); size_t si = t / (heads * d); int i = (int)(si % T), s = (int)(si / T);
  int h = c / d, e = c % d;
  pwaPut(out + t, pwaF(o[(((size_t)h * T + i) * S + s) * d + e]) / (1.f + expf(-pwaF(gate[t]))));
}
#else
;
#endif
// Vectorized f16 pwaToHeads (16B/thread, d % 8 == 0, pads j in [T, Tp) with 0 for aligned batched GEMM)
__global__ void pwaToHeadsHV(const float* __restrict__ v, half* __restrict__ out, int S, int T, int Tp, int heads, int d)
#if LF_OWN2(0, 8)
{
  const unsigned d8 = (unsigned)d >> 3;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * Tp * S * d8) return;
  const unsigned e8 = (unsigned)(t % d8); size_t r = t / d8;
  const unsigned s = (unsigned)(r % S); r /= S;
  const unsigned j = (unsigned)(r % Tp), h = (unsigned)(r / Tp);
  uint4 r16 = make_uint4(0u, 0u, 0u, 0u);
  if (j < (unsigned)T) {     // (the value GEMM's f32 rows, rounded to f16 here: see opmSplitFHV)
    const float4* src = reinterpret_cast<const float4*>(v + ((size_t)s * T + j) * (heads * d) + h * d + e8 * 8);
    const float4 lo = src[0], hi = src[1];
    __half2 q[4] = {__floats2half2_rn(lo.x, lo.y), __floats2half2_rn(lo.z, lo.w), __floats2half2_rn(hi.x, hi.y), __floats2half2_rn(hi.z, hi.w)};
    r16 = *reinterpret_cast<const uint4*>(q);
  }
  reinterpret_cast<uint4*>(out)[t] = r16;
}
#else
;
#endif
// Vectorized f16 pwaFromHeads (16B/thread, d % 8 == 0): o[h][i][s][e] * sigmoid(gate[s][i][h*d+e]) -> out[s][i][h*d+e]
__global__ void pwaFromHeadsHV(const float* __restrict__ o, const float* __restrict__ gate, half* __restrict__ out,
                               int S, int T, int heads, int d)
#if LF_OWN2(0, 8)
{
  const unsigned d8 = (unsigned)d >> 3, wd8 = (unsigned)heads * d8;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * wd8) return;
  const unsigned c8 = (unsigned)(t % wd8); const size_t si = t / wd8;
  const unsigned i = (unsigned)(si % T), s = (unsigned)(si / T);
  const unsigned h = c8 / d8, e8 = c8 % d8;
  const float4* op4 = reinterpret_cast<const float4*>(o + ((((size_t)h * T + i) * S + s) * d8 + e8) * 8);
  const float4 o0 = op4[0], o1 = op4[1];
  const float of8[8] = {o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w};
  const float4 g0 = reinterpret_cast<const float4*>(gate)[2 * t], g1 = reinterpret_cast<const float4*>(gate)[2 * t + 1];
  const float gf8[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  uint4 rv; __half2* rh2 = reinterpret_cast<__half2*>(&rv);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    rh2[k] = __floats2half2_rn(of8[2 * k] / (1.f + __expf(-gf8[2 * k])), of8[2 * k + 1] / (1.f + __expf(-gf8[2 * k + 1])));
  }
  reinterpret_cast<uint4*>(out)[t] = rv;
}
#else
;
#endif
__global__ void pwaWeightsHK(const float* w, half* wh, int T, int Tp, size_t rowsN);
LF_ONCE_EF2H void msaPairWeightedAveraging(float* m, const float* pair, int S, int T, int Cm, int C, const std::string& Bn)
#if LF_BODY_EF2H
{
  const int heads = (int)M.meta("meta/msaHeads"), d = (int)M.meta("meta/msaHeadWidth"), Wd = heads * d;
  size_t rows = (size_t)S * T, P = (size_t)T * T;
  if (msaUseF16() && (d & 7) == 0) {
    half* lnh = scratch<half>("msa.lnh", rows * Cm);
    layerNormH(m, lnh, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
    float* flat = scratch<float>("msa.flat", P * heads);
    size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (2 * (size_t)C));
    half* plnh = scratch<half>("msa.hpln", chunk * C);
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      layerNormH(pair + r0 * C, plnh, r, C, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
      ltGemm(plnh, Fh(Bn + "pairLogits"), flat + r0 * heads, false, r, C, heads, nullptr, false, 0.f);
    }
    float* w = scratch<float>("msa.w", (size_t)heads * P);
    pwaSoftmaxK<<<(unsigned)(heads * T), 128, 0, STREAM>>>(flat, w, T, heads);
    const int Tp = (T + 7) / 8 * 8;
    half* wh = scratch<half>("msa.hw", (size_t)heads * T * Tp);
    pwaWeightsHK<<<blocks((size_t)heads * T * Tp), 256, 0, STREAM>>>(w, wh, T, Tp, (size_t)heads * T);
    int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)Tp * Wd * 2)));
    // (the value, gate and per-head GEMMs write f32, rounded to f16 by the kernels that read them: a process's first
    // f16-output cuBLAS GEMM loads that kernel family - the per-head one's was 127 ms of a cold A100 fold, more than the
    // whole encoder saves; the f16-in, f32-out kernels are already resident)
    float* v = scratch<float>("msa.hv", (size_t)Sc * T * Wd);
    half* gated = scratch<half>("msa.hgated", (size_t)Sc * T * Wd);
    half* vh = scratch<half>("msa.hvh", (size_t)Sc * Tp * Wd);
    float* oh = scratch<float>("msa.hoh", (size_t)Sc * T * Wd);
    float* g = scratch<float>("msa.hg", (size_t)Sc * T * Wd);
    const float one = 1.f, zero = 0.f;
    for (int s0 = 0; s0 < S; s0 += Sc) {
      int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * T;
      const half* lnc = lnh + (size_t)s0 * T * Cm;
      ltGemm(lnc, Fh(Bn + "value"), v, false, cr, Cm, Wd, nullptr, false, 0.f);
      pwaToHeadsHV<<<blocks((size_t)heads * Tp * sc * (d >> 3)), 256, 0, STREAM>>>(v, vh, sc, T, Tp, heads, d);
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, T, Tp, &one, vh, CUDA_R_16F, sc * d,
                                    (long long)Tp * sc * d, wh, CUDA_R_16F, Tp, (long long)T * Tp, &zero, oh, CUDA_R_32F,
                                    sc * d, (long long)T * sc * d, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      ltGemm(lnc, Fh(Bn + "gate"), g, false, cr, Cm, Wd, nullptr, false, 0.f);
      pwaFromHeadsHV<<<blocks(cr * (Wd >> 3)), 256, 0, STREAM>>>(oh, g, gated, sc, T, heads, d);
      ltGemm(gated, Fh(Bn + "output"), m + (size_t)s0 * T * Cm, false, cr, Wd, Cm, nullptr, false, 1.f);
    }
    return;
  }
  float* ln = scratch<float>("msa.ln", rows * Cm);
  layerNorm(m, ln, rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
  float* flat = scratch<float>("msa.flat", P * heads);
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));
  float* pln = scratch<float>("msa.pln", chunk * C);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    layerNorm(pair + r0 * C, pln, r, C, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
    gemm(pln, F(Bn + "pairLogits"), flat + r0 * heads, r, C, heads);
  }
  float* w = scratch<float>("msa.w", (size_t)heads * P);
  pwaSoftmaxK<<<(unsigned)(heads * T), 128, 0, STREAM>>>(flat, w, T, heads);
  // each row's own values, weighted sums, gate and output: a block of rows at a time
  int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)T * Wd * 4)));
  float* v = scratch<float>("msa.v", (size_t)Sc * T * Wd); float* vh = scratch<float>("msa.vh", (size_t)Sc * T * Wd);
  float* oh = scratch<float>("msa.oh", (size_t)Sc * T * Wd); float* g = scratch<float>("msa.g", (size_t)Sc * T * Wd);
  const float one = 1.f, zero = 0.f;
  for (int s0 = 0; s0 < S; s0 += Sc) {
    int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * T;
    const float* lnc = ln + (size_t)s0 * T * Cm;
    gemm(lnc, F(Bn + "value"), v, cr, Cm, Wd);
    pwaToHeadsK<<<blocks(cr * Wd), 256, 0, STREAM>>>(v, vh, sc, T, heads, d);
    // per head: O_h (T x sc d) = W_h (T x T) V_h (T x sc d); col-major O^T = V^T W^T
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, T, T, &one, vh, sc * d, (long long)T * sc * d, w, T,
                                 (long long)P, &zero, oh, sc * d, (long long)T * sc * d, heads));
    gemm(lnc, F(Bn + "gate"), g, cr, Cm, Wd);
    pwaFromHeadsK<<<blocks(cr * Wd), 256, 0, STREAM>>>(oh, g, v, sc, T, heads, d);
    gemm(v, F(Bn + "output"), m + (size_t)s0 * T * Cm, cr, Wd, Cm, 1.f);
  }
}
#else
;
#endif

// MSA Pairformer's --fast uses msaPairWeightedAveragingFast. ESMFold2 can use msa16::encode
// with bf16 rows. Its fallback above can still use f16 when msaUseF16() and d is divisible by 8.
// In msaPairWeightedAveragingFast the LN'd rows, the values,
// gates and weighted sums f16 into tensor-core GEMMs with f32 accumulation (cuBLASLt), the softmax f32 and its weights
// rounded to f16 for the per-head GEMM, the output projection accumulated straight into the f32 rows
// [heads][T][T] f32 -> [heads][T][Tp] f16, the rows padded to a multiple of 8 with zeros: at an odd T (1,023) the
// per-head GEMM's leading dimension took cuBLAS onto an unaligned sm_75 kernel, 571 of 1,175 ms (2,048 x 1,023)
__global__ void pwaWeightsHK(const float* w, half* wh, int T, int Tp, size_t rowsN)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rowsN * Tp) return;
  size_t r = t / Tp; int j = (int)(t % Tp);
  wh[t] = j < T ? __float2half(w[r * T + j]) : __float2half(0.f);
}
#else
;
#endif
// pair16: the pair's buffer holds bf16 (MSA Pairformer's PAIR_BF16; 256 channels)
// The per-head weighted sum and its gate in one kernel (msaPairWeightedAveragingFast): for each head h,
//   v[s][i][h d + e] = sigmoid(gate[s][i][h d + e]) sum_j w_h[i][j] vals[s][j][h d + e]
// as ONE GEMM a head - M the (sequence, channel) pairs, N the residues i, K the residues j - reading the values where the
// value-gate GEMM wrote them (rows ldv apart: [s][j][values | gates]) and writing the MSA's own layout, the gate applied
// on the way out. cuBLAS's form of it was a 32-column GEMM a (sequence, head) - 35 TFLOPS - and a gate pass after it.
// A block: 4 sequences x 32 channels (128 rows of M) by 64 residues, 4 warps of 64 x 32, K in steps of 32 through 4
// cp.async stages; the values [j][(s, e)] reach the tensor cores through ldmatrix.trans, w_h [i][j] directly.
// wh: [heads][T][Tp] f16 (Tp a multiple of 8, zero past T); d 32
constexpr int PH_SQ = 4, PH_BM = PH_SQ * 32, PH_BN = 64, PH_KT = 32, PH_STAGES = 4, PH_NTH = 128;
constexpr size_t PH_STAGE = (size_t)(PH_KT * PH_BM + PH_BN * PH_KT) * 2;
constexpr int PH_LDO = PH_BM + 8;
constexpr size_t PH_SMEM = std::max(PH_STAGES * PH_STAGE, (size_t)PH_BN * PH_LDO * 2);
__device__ __forceinline__ int phA(int r, int c) { return r * PH_BM + ((((c >> 3) ^ r) & 7) | ((c >> 3) & 8)) * 8 + (c & 7); }   // [32][128]
__device__ __forceinline__ int phB(int r, int c) { return r * PH_KT + ((((c >> 3) ^ (r >> 1)) & 3) << 3) + (c & 7); }          // [64][32]
// D: a head's width (32, or 16: ESMFold2.1's), OUT_BF16: the gated values bf16 (msa16.cuh)
template <int D = 32, bool OUT_BF16 = false>
__global__ void __launch_bounds__(PH_NTH) pwaHeadK(const half* __restrict__ vg, int ldv, const half* __restrict__ wh,
                                                   half* __restrict__ out, int S, int T, int Tp, int Wd)
#if LF_OWN2(0, 8)
{
  constexpr int SQ = PH_BM / D, D8 = D / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  auto As = [&](int st) { return (half*)(smem + st * PH_STAGE); };
  auto Bs = [&](int st) { return As(st) + PH_KT * PH_BM; };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp & 1, wn = warp >> 1;
  const int i0 = blockIdx.x * PH_BN, s0 = blockIdx.y * SQ, h = blockIdx.z;
  const int tiles = (T + PH_KT - 1) / PH_KT;
  const half* W = wh + (size_t)h * T * Tp;
  // the copies: A 512 chunks (j 32 x 16 = SQ*D8), B 256 (i 64 x 4), every offset once
  constexpr int AIT = PH_KT * PH_BM / 8 / PH_NTH, BIT = PH_BN * PH_KT / 8 / PH_NTH;
  int aDst[AIT], aJ[AIT], bDst[BIT], bK[BIT]; const half* aSrc[AIT]; const half* bSrc[BIT]; bool aOk[AIT], bOk[BIT];
#pragma unroll
  for (int it = 0; it < AIT; ++it) {
    const int q = it * PH_NTH + threadIdx.x, jr = q / 16, rem = q % 16, sl = rem / D8, ec = (rem % D8) * 8;
    aDst[it] = phA(jr, sl * D + ec); aJ[it] = jr; aOk[it] = s0 + sl < S;
    aSrc[it] = vg + ((size_t)(aOk[it] ? s0 + sl : 0) * T + jr) * ldv + h * D + ec;
  }
#pragma unroll
  for (int it = 0; it < BIT; ++it) {
    const int q = it * PH_NTH + threadIdx.x, ir = q / 4, kc = (q % 4) * 8;
    bDst[it] = phB(ir, kc); bK[it] = kc; bOk[it] = i0 + ir < T;
    bSrc[it] = W + (size_t)(bOk[it] ? i0 + ir : 0) * Tp + kc;
  }
  auto issue = [&](int t, int st) {
    const int j0 = t * PH_KT;
    half *a = As(st), *b = Bs(st);
#pragma unroll
    for (int it = 0; it < AIT; ++it) {
      const bool ok = aOk[it] && j0 + aJ[it] < T;
      cpAsync16(a + aDst[it], ok ? aSrc[it] + (size_t)j0 * ldv : vg, ok);
    }
#pragma unroll
    for (int it = 0; it < BIT; ++it) {
      const bool ok = bOk[it] && j0 + bK[it] < Tp;
      cpAsync16(b + bDst[it], ok ? bSrc[it] + j0 : wh, ok);
    }
    cpCommit();
  };
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
#pragma unroll
  for (int t = 0; t < PH_STAGES - 1; ++t) { if (t < tiles) issue(t, t); else cpCommit(); }
  int aFr[2][4], bFr[2][2];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int q = lane >> 3;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) aFr[ks][mt] = phA(ks * 16 + (q >> 1) * 8 + (lane & 7), wm * 64 + mt * 16 + (q & 1) * 8);
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) bFr[ks][n2] = PH_KT * PH_BM + phB(wn * 32 + n2 * 16 + (q >> 1) * 8 + (lane & 7), ks * 16 + (q & 1) * 8);
  }
  uint32_t fa[2][4][4], fb[2][2][4];
  auto load = [&](const half* stage, int ks, int buf) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) ldsm4t(fa[buf][mt], stage + aFr[ks][mt]);
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) ldsm4(fb[buf][n2], stage + bFr[ks][n2]);
  };
  int st = 0, nst = PH_STAGES - 1;
  for (int t = 0; t < tiles; ++t) {
    cpWait<PH_STAGES - 2>();
    __syncthreads();
    if (t + PH_STAGES - 1 < tiles) issue(t + PH_STAGES - 1, nst); else cpCommit();
    nst = nst + 1 == PH_STAGES ? 0 : nst + 1;
    const half* stage = As(st);
    st = st + 1 == PH_STAGES ? 0 : st + 1;
    load(stage, 0, 0);
#pragma unroll
    for (int ks = 0; ks < PH_KT / 16; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < PH_KT / 16) load(stage, ks + 1, cur ^ 1);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int n2 = 0; n2 < 2; ++n2) {
          mma16816(acc[mt][2 * n2], fa[cur][mt], fb[cur][n2][0], fb[cur][n2][1]);
          mma16816(acc[mt][2 * n2 + 1], fa[cur][mt], fb[cur][n2][2], fb[cur][n2][3]);
        }
    }
  }
  cpWait<0>();
  __syncthreads();
  // the tile [i][(s, e)] through shared memory, then each (s, i)'s 32 channels gated and stored as 64 contiguous bytes
  half* o = (half*)smem;
  const int g = lane >> 2, tig = lane & 3;
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int m = wm * 64 + mt * 16 + g, n = wn * 32 + nt * 8 + tig * 2;
      o[n * PH_LDO + m] = __float2half(acc[mt][nt][0]); o[(n + 1) * PH_LDO + m] = __float2half(acc[mt][nt][1]);
      o[n * PH_LDO + m + 8] = __float2half(acc[mt][nt][2]); o[(n + 1) * PH_LDO + m + 8] = __float2half(acc[mt][nt][3]);
    }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < PH_BN * 16 / PH_NTH; ++it) {
    const int q = it * PH_NTH + threadIdx.x, il = q / 16, rem = q % 16, sl = rem / D8, ec = (rem % D8) * 8;
    const int s = s0 + sl, i = i0 + il;
    if (s >= S || i >= T) { continue; }
    uint4 ov = *reinterpret_cast<const uint4*>(o + il * PH_LDO + sl * D + ec);
    const size_t row = (size_t)s * T + i;
    uint4 gv = *reinterpret_cast<const uint4*>(vg + row * ldv + Wd + h * D + ec);
    const half *op = reinterpret_cast<const half*>(&ov), *gp = reinterpret_cast<const half*>(&gv);
    if constexpr (OUT_BF16) {
      uint4 rv; __nv_bfloat16* rp = reinterpret_cast<__nv_bfloat16*>(&rv);
#pragma unroll
      for (int e = 0; e < 8; ++e) rp[e] = __float2bfloat16(__half2float(op[e]) * sigmH(__half2float(gp[e])));
      *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out) + row * Wd + h * D + ec) = rv;
    } else {
      uint4 rv; half* rp = reinterpret_cast<half*>(&rv);
#pragma unroll
      for (int e = 0; e < 8; ++e) rp[e] = __float2half(__half2float(op[e]) * sigmH(__half2float(gp[e])));
      *reinterpret_cast<uint4*>(out + row * Wd + h * D + ec) = rv;
    }
  }
}
#else
;
#endif
// B: variants side by side - m [B][S][T][Cm], pair [B][T][T][C] (MSA Pairformer's batched passes); the LayerNorm runs over
// every variant's rows at once, the pair side and the per-head sums a variant at a time
LF_ONCE_EF2H void msaPairWeightedAveragingFast(float* m, const float* pair, int S, int T, int Cm, int C, const std::string& Bn,
                                         bool pair16 = false, int B = 1)
#if LF_BODY_EF2H
{
  if (pair16 && C != 256) { fprintf(stderr, "a bf16 pair's pair-weighted averaging is 256 channels\n"); lfExit(1); }
  const int heads = (int)M.meta("meta/msaHeads"), d = (int)M.meta("meta/msaHeadWidth"), Wd = heads * d;
  size_t rows = (size_t)S * T, P = (size_t)T * T;
  // (msa.lnh: one f16 copy of the normed MSA rows - MSA Pairformer's outer product normalises into the same buffer)
  half* lnAll = scratch<half>("msa.lnh", (size_t)B * rows * Cm);
  layerNormH(m, lnAll, (size_t)B * rows, Cm, F(Bn + "normScale"), F(Bn + "normOffset"));
  float* flat = scratch<float>("msa.flat", P * heads);
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (2 * (size_t)C));
  half* pln = scratch<half>("msah.pln", chunk * C);
  // (the f32 weights only where the two kernels run: 4 heads T^2 bytes)
  float* w = LF_MSAP_PWA_SOFTMAX_H && T <= 4096 ? nullptr : scratch<float>("msa.w", (size_t)heads * P);
  const int Tp = (T + 7) / 8 * 8;
  half* wh = scratch<half>("msah.w", (size_t)heads * T * Tp);
  int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, ((size_t)128 << 20) / ((size_t)T * Wd * 2)));
  // the values and gates in one GEMM (valueGate: [Cm][2 Wd]), rows 2 Wd wide
  if (d != 32) { fprintf(stderr, "the fused per-head kernel is 32 channels a head (%d)\n", d); lfExit(1); }
  half* vg = scratch<half>("msah.vg", (size_t)Sc * T * 2 * Wd);
  half* v = scratch<half>("msah.v", (size_t)Sc * T * Wd);
  static bool attr = false;
  if (!attr) { smemAttr((pwaHeadK<>), (int)PH_SMEM); attr = true; }
  for (int b = 0; b < B; ++b) {
    const float* pb = pair16 ? reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(pair) + (size_t)b * P * C)
                             : pair + (size_t)b * P * C;
    float* mb = m + (size_t)b * rows * Cm; const half* ln = lnAll + (size_t)b * rows * Cm;
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      if (pair16)
        layerNormVK<256, __nv_bfloat16, half><<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
            reinterpret_cast<const __nv_bfloat16*>(pb) + r0 * C, pln, r, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
      else layerNormH(pb + r0 * C, pln, r, C, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
      ltGemm(pln, Fh(Bn + "pairLogits"), flat + r0 * heads, false, r, C, heads, nullptr, false, 0.f);
    }
#if LF_MSAP_PWA_SOFTMAX_H
    if (w || !pwaSoftmaxH(flat, wh, T, Tp, heads)) {
      if (!w) w = scratch<float>("msa.w", (size_t)heads * P);
#endif
      pwaSoftmaxK<<<(unsigned)(heads * T), 128, 0, STREAM>>>(flat, w, T, heads);
      pwaWeightsHK<<<blocks((size_t)heads * T * Tp), 256, 0, STREAM>>>(w, wh, T, Tp, (size_t)heads * T);
#if LF_MSAP_PWA_SOFTMAX_H
    }
#endif
    for (int s0 = 0; s0 < S; s0 += Sc) {
      int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * T;
      const half* lnc = ln + (size_t)s0 * T * Cm;
      ltGemm(lnc, Fh(Bn + "valueGate"), vg, true, cr, Cm, 2 * Wd, nullptr, false, 0.f);
      pwaHeadK<><<<dim3((T + PH_BN - 1) / PH_BN, (sc + PH_SQ - 1) / PH_SQ, heads), PH_NTH, PH_SMEM, STREAM>>>(vg, 2 * Wd, wh, v, sc, T, Tp, Wd);
      ltGemm(v, Fh(Bn + "output"), mb + (size_t)s0 * T * Cm, false, cr, Wd, Cm, nullptr, false, 1.f);
    }
  }
}
#else
;
#endif

// --msa-draw=slot|native: how a drawn row's all-gap chain segments are treated (msaEncode)
inline std::string EF2_MSA_DRAW = "slot";
inline int msaDrawFlag(const char* f) {   // consumed, unknown, invalid - samplerFlag's convention
  if (strncmp(f, "--msa-draw=", 11)) return 0;
  std::string v = f + 11;
  if (v != "slot" && v != "native") {
    fprintf(stderr, "--msa-draw takes slot (the default) or native, not %s\n", v.c_str());
    return -1;
  }
  EF2_MSA_DRAW = v;
  return 1;
}
// z_init (in, out): the encoder's pair. The alignment's rows past 1024 are subsampled keeping the query and
// the a3m's order, and 10% of the non-query rows' columns masked - both drawn from the seed, as biohub's
// model does at inference (msa_max_depth 1024, msa_column_mask_rate 0.1); `deterministic` takes the first rows
// and masks nothing (af3-any-model's reading, for a tensor comparison: grad/test_ef2trunk.cu).
// 🔴 pass: the trunk pass this encoding is for. biohub runs the encoder INSIDE every pass (esm 3.4.1 and 3.5.0,
// model.py _run_one_loop: "Fresh row subsample each iteration (column mask was applied once in forward, before the
// loop)"), so the row draw is the pass's own and the column mask the fold's - the same for every pass. This port
// encoded once and reused that one draw for every pass until 2026-12-03 (ef2.cu, EF2_PASS_MSA)
inline uint64_t msaPassSeed(uint64_t seed, int pass) { return seed ^ 0x4d5341ull ^ ((uint64_t)pass * 0x9e3779b97f4a7c15ull); }
// the pass's rows of the alignment as the encoder reads them: the row draw, the slot fill and the column mask
struct MsaDraw { int S; std::vector<int> rows; std::vector<float> del, mask; };
// (wantMask false: the column mask left out - it is the fold's, so a caller that holds it from an earlier pass need not)
LF_ONCE_EF2H MsaDraw msaDraw(int T, uint64_t seed, bool deterministic, int pass, int depthLimit = 0, float maskRate = -1, bool wantMask = true)
#if LF_BODY_EF2H
{
  const int depth = (int)M.meta("meta/msa_depth");
  const int maxDepth = depthLimit ? depthLimit : (int)M.meta("meta/msaMaxDepth");
  const float rate = deterministic ? 0.f : (maskRate >= 0 ? maskRate : (float)M.meta("meta/msaColumnMaskRate"));
  std::mt19937_64 rng(msaPassSeed(seed, pass));          // the pass's row draw
  std::mt19937_64 colRng(seed ^ 0x434f4cull);            // the fold's column mask: the same draw every pass
  std::vector<int> keep(depth);
  for (int s = 0; s < depth; ++s) keep[s] = s;
  if (depth > maxDepth) {
    if (!deterministic) std::shuffle(keep.begin() + 1, keep.end(), rng);
    keep.resize(maxDepth);
    std::sort(keep.begin(), keep.end());
  }
  const int S = (int)keep.size();
  const int* rowsH = M.i("msa/rows"); const float* delH = M.f("msa/deletion");
  std::vector<int> rows((size_t)S * T); std::vector<float> del((size_t)S * T), mask(wantMask ? (size_t)S * T : 0, 1.f);
  for (int s = 0; s < S; ++s)
    for (int t = 0; t < T; ++t) { rows[(size_t)s * T + t] = rowsH[(size_t)keep[s] * T + t]; del[(size_t)s * T + t] = delH[(size_t)keep[s] * T + t]; }
  // --msa-draw=slot (EF2_MSA_DRAW, the default): the alignment is each chain's a3m stacked row for row, so a chain
  // shallower than the deepest is all gap past its own depth - and the 1,024 drawn rows keep that ratio (12ER's 886-row
  // chain among ~13,000-row ones: present in ~70 of them). Each drawn row's all-gap segment of a chain is filled from
  // that chain's own undrawn rows holding residues (shuffled from the seed), as cpp/featurise/msa_draw.h's slot draw
  // does for the AF3 lineage; the query row is never filled. On CASP17's six cases with a shallow chain (25 seeds,
  // 200 steps): top-ranked lDDT 0.678 -> 0.739, TM 0.450 -> 0.510, DockQ 0.380 -> 0.405; a case with no shallow chain
  // folds byte-identical. --msa-draw=native keeps biohub's stack as drawn
  if (EF2_MSA_DRAW == "slot" && S < depth) {
    const int* asym = M.i("asym_id");
    std::map<int, std::vector<int>> cols;
    for (int t = 0; t < T; ++t) cols[asym[t]].push_back(t);
    std::vector<char> drawn(depth, 0);
    for (int k : keep) drawn[k] = 1;
    std::mt19937_64 slotRng(msaPassSeed(seed, pass) ^ 0x534c4f54ull);
    auto holds = [&](const int* r, const std::vector<int>& cs) { for (int t : cs) if (r[t] >= 2) return true; return false; };
    for (auto& [chain, cs] : cols) {
      std::vector<int> donors;
      for (int s = 1; s < depth; ++s) if (!drawn[s] && holds(rowsH + (size_t)s * T, cs)) donors.push_back(s);
      std::shuffle(donors.begin(), donors.end(), slotRng);
      size_t next = 0;
      for (int k = 0; k < S && next < donors.size(); ++k) {
        if (keep[k] == 0 || holds(rows.data() + (size_t)k * T, cs)) continue;
        const int d = donors[next++];
        for (int t : cs) { rows[(size_t)k * T + t] = rowsH[(size_t)d * T + t]; del[(size_t)k * T + t] = delH[(size_t)d * T + t]; }
      }
    }
  }
  if (wantMask && S > 1 && rate > 0.f) {
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int t = 0; t < T; ++t)
      if (u(colRng) < rate) for (int s = 1; s < S; ++s) mask[(size_t)s * T + t] = 0.f;
  }
  return { S, std::move(rows), std::move(del), std::move(mask) };
}
#else
;
#endif
#include "msa16.cuh"
LF_ONCE_EF2H void msaEncode(float* zi, const float* sInputs, int T, int C, int Si, uint64_t seed, bool deterministic = false,
                      int pass = 0, int depthLimit = 0, float maskRate = -1)
#if LF_BODY_EF2H
{
  const int Cm = (int)M.meta("meta/msaChannels");
  MsaDraw dr = msaDraw(T, seed, deterministic, pass, depthLimit, maskRate);
  const int S = dr.S; const std::vector<int>& rows = dr.rows; const std::vector<float>& del = dr.del; const std::vector<float>& mask = dr.mask;
  size_t R = (size_t)S * T, P = (size_t)T * T;
  // 🔴 msak.: the encoder's state, live around every block's trunkBlock - so never in a shared family ("msa." is one,
  // and its slots are the trunk's too: with msa.m there, ftr./ftri. wrote over the MSA between blocks, and at 1,211
  // tokens ftri.t2 grew the slot from under it - an illegal address. Only msa.'s per-stage temporaries share)
  int* rowsD = scratch<int>("msak.rows", R); float* delD = scratch<float>("msak.del", R); float* maskD = scratch<float>("msak.mask", R);
  CK(cudaMemcpyAsync(rowsD, rows.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(delD, del.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(maskD, mask.data(), R * 4, cudaMemcpyHostToDevice, STREAM));
  float* fromInputs = scratch<float>("msak.fromInputs", (size_t)T * Cm);
  gemm(sInputs, F("msaEncoder/projectInputs"), fromInputs, T, Si, Cm);
  if (msa16::on(T, C, Cm, deterministic)) {
    msa16::encode(zi, rowsD, delD, maskD, fromInputs, S, T, Cm, C);
    releaseScratch({ "msa.", "msak.", "msah." });
    return;
  }
  float* m = scratch<float>("msak.m", R * Cm);
  msaEmbedEf2K<<<blocks(R * Cm), 256, 0, STREAM>>>(rowsD, delD, maskD, F("msaEncoder/embed"), fromInputs, m, R, T, Cm);
  float* pmask = scratch<float>("msak.pmask", P);
  fillK<<<blocks(P), 256, 0, STREAM>>>(pmask, 1.f, P);
  const int blocksN = (int)M.meta("meta/msaBlocks");
  for (int b = 0; b < blocksN; ++b) {
    std::string Bn = "msaEncoder/blocks/" + std::to_string(b) + "/";
    msaOuterProductMean(zi, m, maskD, S, T, Cm, C, Bn + "outerProductMean/");
    if (M.has("f/" + Bn + "pairWeightedAveraging/value")) {
      msaPairWeightedAveraging(m, zi, S, T, Cm, C, Bn + "pairWeightedAveraging/");
      msaTransition(m, R, Cm, Bn + "msaTransition/");
    }
    trunkBlock(zi, pmask, T, C, "msaEncoder/blocks", b);
  }
  releaseScratch({ "msa.", "msak.", "msah." });
}
#else
;
#endif
// The same encoder for a fold whose passes each draw their own rows, with the pair bf16 from z_init to the recycle (LF_EF2_ZI16; ef2.cu).
// What every pass shares is made once: z_init before the encoder (`base`), the column mask, its pair counts, the inputs' projection. The
// first outer product reads `base` and writes `pair`. A pass's rows go up from page-locked memory on a stream of their own while
// the pass before is still running, and no buffer is given back with a device-wide wait: the host stays ahead of the card.
namespace msa16 {
#if LF_EF2_MSA_RESIDENT && defined(LF_EF2_MAIN_TU)
struct MsaSelection {
  int S = 0, nChains = 1;
  std::vector<int> chain;
  std::vector<int> source;
  std::vector<float> mask;
};
inline size_t pad64(size_t n) { return (n + 63) & ~size_t(63); }
LF_ONCE_EF2H MsaSelection msaDrawPlan(int T, uint64_t seed, int passes, int depthLimit, float maskRate, bool wantMask = true, int passStart = 0)
#if LF_BODY_EF2H
{
  const int depth = (int)M.meta("meta/msa_depth");
  const int maxDepth = depthLimit ? depthLimit : (int)M.meta("meta/msaMaxDepth");
  const float rate = maskRate >= 0 ? maskRate : (float)M.meta("meta/msaColumnMaskRate");
  const int S = std::min(depth, maxDepth);
  const int* rowsH = M.i("msa/rows");
  MsaSelection sel;
  sel.S = S;
  const bool doSlot = (EF2_MSA_DRAW == "slot" && S < depth);
  std::vector<std::vector<int>> chainCols;
  sel.chain.assign(T, 0);
  if (doSlot) {
    const int* asym = M.i("asym_id");
    std::map<int, std::vector<int>> cols;
    for (int t = 0; t < T; ++t) cols[asym[t]].push_back(t);
    sel.nChains = (int)cols.size();
    chainCols.reserve(sel.nChains);
    int ci = 0;
    for (auto& [cid, cs] : cols) {
      for (int t : cs) sel.chain[t] = ci;
      chainCols.push_back(std::move(cs));
      ++ci;
    }
  } else {
    sel.nChains = 1;
  }
  // Precompute per-(chain, row) non-gap flags once across all passes.
  std::vector<std::vector<uint8_t>> hasRes;
  if (doSlot) {
    hasRes.resize(sel.nChains);
    for (int c = 0; c < sel.nChains; ++c) {
      auto& hr = hasRes[c];
      hr.assign(depth, 0);
      const auto& cs = chainCols[c];
      for (int s = 0; s < depth; ++s) {
        const int* r = rowsH + (size_t)s * T;
        for (int t : cs) {
          if (r[t] >= 2) { hr[s] = 1; break; }
        }
      }
    }
  }
  const size_t stride = (size_t)sel.nChains * S;
  sel.source.resize((size_t)passes * stride);
  std::vector<int> keep(depth);
  std::vector<char> drawn(depth);
  std::vector<int> donors;
  for (int pi = 0; pi < passes; ++pi) {
    const int pass = passStart + pi;
    std::mt19937_64 rng(msaPassSeed(seed, pass));
    keep.resize(depth);
    for (int s = 0; s < depth; ++s) keep[s] = s;
    if (depth > maxDepth) {
      std::shuffle(keep.begin() + 1, keep.end(), rng);
      keep.resize(maxDepth);
      std::sort(keep.begin(), keep.end());
    }
    int* dstBase = sel.source.data() + (size_t)pi * stride;
    for (int c = 0; c < sel.nChains; ++c) {
      int* dst = dstBase + (size_t)c * S;
      for (int k = 0; k < S; ++k) dst[k] = keep[k];
    }
    if (doSlot) {
      std::fill(drawn.begin(), drawn.end(), 0);
      for (int k : keep) drawn[k] = 1;
      std::mt19937_64 slotRng(msaPassSeed(seed, pass) ^ 0x534c4f54ull);
      for (int c = 0; c < sel.nChains; ++c) {
        donors.clear();
        const auto& hr = hasRes[c];
        for (int s = 1; s < depth; ++s) if (!drawn[s] && hr[s]) donors.push_back(s);
        std::shuffle(donors.begin(), donors.end(), slotRng);
        size_t next = 0;
        int* dst = dstBase + (size_t)c * S;
        for (int k = 0; k < S && next < donors.size(); ++k) {
          if (keep[k] == 0 || hr[keep[k]]) continue;
          dst[k] = donors[next++];
        }
      }
    }
  }
  if (wantMask) {
    sel.mask.assign((size_t)S * T, 1.f);
    if (S > 1 && rate > 0.f) {
      std::mt19937_64 colRng(seed ^ 0x434f4cull);
      std::uniform_real_distribution<float> u(0.f, 1.f);
      for (int t = 0; t < T; ++t)
        if (u(colRng) < rate) for (int s = 1; s < S; ++s) sel.mask[(size_t)s * T + t] = 0.f;
    }
  }
  return sel;
}
#else
;
#endif
#endif
struct Passes {
  static constexpr int SLOTS = 2;
  float *mask = nullptr, *count = nullptr, *pmask = nullptr, *fromInputs = nullptr, *del[SLOTS] = {};
  int* rows[SLOTS] = {};
  void* host[SLOTS] = {};
  cudaEvent_t up[SLOTS] = {}, read[SLOTS] = {};
  cudaStream_t copy = nullptr;
  int S = 0; bool ready = false;
#if LF_EF2_MSA_RESIDENT && defined(LF_EF2_MAIN_TU)
  int *allRows = nullptr, *chainSrc = nullptr, *extraSrc = nullptr;
  float* allDel = nullptr;
  cudaEvent_t resUp = nullptr;
  size_t srcOff = 0, stride = 0;
  int nChains = 0, nPasses = 0;
  bool resident = false, resWaited = false;
  std::vector<int> hostChainSrc;
  std::vector<int> hostExtraSrc;
  std::vector<float> hostMask;
#endif
  Passes() = default; Passes(const Passes&) = delete; Passes& operator=(const Passes&) = delete;
  ~Passes() {
    if (copy) { cudaStreamSynchronize(copy); cudaStreamSynchronize(STREAM); cudaStreamDestroy(copy); }
    for (float* p : { mask, count, pmask, fromInputs }) if (p) cudaFree(p);
    for (int k = 0; k < SLOTS; ++k) {
      if (rows[k]) cudaFree(rows[k]);
      if (del[k]) cudaFree(del[k]);
      if (host[k]) cudaFreeHost(host[k]);
      if (up[k]) cudaEventDestroy(up[k]);
      if (read[k]) cudaEventDestroy(read[k]);
    }
#if LF_EF2_MSA_RESIDENT && defined(LF_EF2_MAIN_TU)
    if (allRows) cudaFree(allRows);
    if (allDel) cudaFree(allDel);
    if (chainSrc) cudaFree(chainSrc);
    if (extraSrc) cudaFree(extraSrc);
    if (resUp) cudaEventDestroy(resUp);
#endif
  }
};
#if LF_EF2_MSA_RESIDENT && defined(LF_EF2_MAIN_TU)
LF_ONCE_EF2H void preDrawResident(Passes& st, int T, int passes, uint64_t seed, int depthLimit, float maskRate)
#if LF_BODY_EF2H
{
  if (st.resident || passes <= 0 || !M.has("msa/rows") || !M.has("msa/deletion")) return;
  const int depth = (int)M.meta("meta/msa_depth");
  const int maxDepth = depthLimit ? depthLimit : (int)M.meta("meta/msaMaxDepth");
  if (depth <= maxDepth) return;
  const int S = maxDepth;
  const size_t fullN = (size_t)depth * T;
  const size_t maskBytes = (size_t)S * T * sizeof(float);
  // Conservative room guard: never perturb tight-VRAM or tower/lmZ parking thresholds.
  if (!roomFor(fullN * 8 + maskBytes + 3 * (size_t)T * T * 256 * 4 + ((size_t)512 << 20))) return;

  MsaSelection sel = msaDrawPlan(T, seed, passes, depthLimit, maskRate, true, 0);
  const size_t cPad = pad64((size_t)T);
  const size_t sPad = pad64(sel.source.size());
  const size_t need = fullN * 8 + maskBytes + (cPad + sPad) * sizeof(int);
  if (!roomFor(need + 3 * (size_t)T * T * 256 * 4 + ((size_t)512 << 20))) return;
  st.hostChainSrc.assign(cPad + sPad, 0);
  memcpy(st.hostChainSrc.data(), sel.chain.data(), (size_t)T * sizeof(int));
  memcpy(st.hostChainSrc.data() + cPad, sel.source.data(), sel.source.size() * sizeof(int));
  st.hostMask = std::move(sel.mask);

  CK(cudaStreamCreateWithFlags(&st.copy, cudaStreamNonBlocking));
  CK(cudaEventCreateWithFlags(&st.resUp, cudaEventDisableTiming));
  st.allRows = dallocT<int>(fullN);
  st.allDel = dalloc(fullN);
  st.chainSrc = dallocT<int>(cPad + sPad);
  st.mask = dalloc((size_t)S * T);
  CK(cudaMemcpyAsync(st.allRows, M.i("msa/rows"), fullN * sizeof(int), cudaMemcpyHostToDevice, st.copy));
  CK(cudaMemcpyAsync(st.allDel, M.f("msa/deletion"), fullN * sizeof(float), cudaMemcpyHostToDevice, st.copy));
  CK(cudaMemcpyAsync(st.chainSrc, st.hostChainSrc.data(), (cPad + sPad) * sizeof(int), cudaMemcpyHostToDevice, st.copy));
  CK(cudaMemcpyAsync(st.mask, st.hostMask.data(), (size_t)S * T * sizeof(float), cudaMemcpyHostToDevice, st.copy));
  CK(cudaEventRecord(st.resUp, st.copy));

  st.S = S;
  st.nChains = sel.nChains;
  st.nPasses = passes;
  st.srcOff = cPad;
  st.stride = (size_t)sel.nChains * S;
  st.resident = true;
}
#else
;
#endif
#endif
LF_ONCE_EF2H void encodePass(Passes& st, const B16* base, B16* pair, const float* sInputs, int T, int C, int Si, uint64_t seed, int pass, int depthLimit, float maskRate)
#if LF_BODY_EF2H
{
  const int Cm = (int)M.meta("meta/msaChannels");
#if LF_EF2_MSA_RESIDENT && defined(LF_EF2_MAIN_TU)
  if (st.resident) {
    const size_t R = (size_t)st.S * T, P = (size_t)T * T;
    if (!st.resWaited) {
      CK(cudaStreamWaitEvent(STREAM, st.resUp, 0));
      st.resWaited = true;
    }
    if (!st.ready) {
      st.count = dalloc(P); st.pmask = dalloc(P); st.fromInputs = dalloc((size_t)T * Cm);
      const float one = 1.f, zero = 0.f;
      CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T, T, st.S, &one, st.mask, T, st.mask, T, &zero, st.count, T));
      fillK<<<blocks(P), 256, 0, STREAM>>>(st.pmask, 1.f, P);
      gemm(sInputs, F("msaEncoder/projectInputs"), st.fromInputs, T, Si, Cm);
      st.ready = true;
    }
    const int* srcPtr = nullptr;
    if (pass >= 0 && pass < st.nPasses) {
      srcPtr = st.chainSrc + st.srcOff + (size_t)pass * st.stride;
    } else {
      MsaSelection extra = msaDrawPlan(T, seed, 1, depthLimit, maskRate, false, pass);
      if (st.extraSrc) CK(cudaStreamSynchronize(STREAM));
      else st.extraSrc = dallocT<int>(pad64(st.stride));
      st.hostExtraSrc = std::move(extra.source);
      CK(cudaMemcpyAsync(st.extraSrc, st.hostExtraSrc.data(), st.stride * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      srcPtr = st.extraSrc;
    }
    B16* m = scratch<B16>("msak.m16", R * Cm);
    msaEmbedEf2Bf16IndirectV<<<blocks(R * (Cm >> 2)), 256, 0, STREAM>>>(
        st.allRows, st.allDel, st.mask, F("msaEncoder/embed"), st.fromInputs, m, R, T, Cm,
        st.chainSrc, srcPtr, st.S);
    encodeBlocks(base, pair, m, st.mask, st.count, st.pmask, st.S, T, Cm, C);
    if (shortPair(P, C)) releaseScratch({ "msa.", "msak.", "msah." }); else releaseScratchStream({ "msa.", "msak.", "msah." });
    return;
  }
#endif
  const MsaDraw dr = msaDraw(T, seed, false, pass, depthLimit, maskRate, !st.ready);
  const size_t R = (size_t)dr.S * T, P = (size_t)T * T;
  if (!st.ready) {
    st.S = dr.S;
    CK(cudaStreamCreateWithFlags(&st.copy, cudaStreamNonBlocking));
    st.mask = dalloc(R); st.count = dalloc(P); st.pmask = dalloc(P); st.fromInputs = dalloc((size_t)T * Cm);
    CK(cudaMemcpyAsync(st.mask, dr.mask.data(), R * 4, cudaMemcpyHostToDevice, STREAM));     // (pageable: read before this returns)
    const float one = 1.f, zero = 0.f;                          // count[i][j] = sum_s mask[s][i] mask[s][j]
    CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T, T, dr.S, &one, st.mask, T, st.mask, T, &zero, st.count, T));
    fillK<<<blocks(P), 256, 0, STREAM>>>(st.pmask, 1.f, P);
    gemm(sInputs, F("msaEncoder/projectInputs"), st.fromInputs, T, Si, Cm);
    st.ready = true;
  }
  const int k = pass % Passes::SLOTS;
  if (!st.host[k]) {
    CK(cudaMallocHost(&st.host[k], R * 8));
    st.rows[k] = dallocT<int>(R); st.del[k] = dalloc(R);
    CK(cudaEventCreateWithFlags(&st.up[k], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&st.read[k], cudaEventDisableTiming));
  } else {
    CK(cudaEventSynchronize(st.up[k]));                         // (the page-locked copy read, two passes ago)
    CK(cudaStreamWaitEvent(st.copy, st.read[k], 0));            // (and the card's by the embedding)
  }
  memcpy(st.host[k], dr.rows.data(), R * 4); memcpy((char*)st.host[k] + R * 4, dr.del.data(), R * 4);
  CK(cudaMemcpyAsync(st.rows[k], st.host[k], R * 4, cudaMemcpyHostToDevice, st.copy));
  CK(cudaMemcpyAsync(st.del[k], (char*)st.host[k] + R * 4, R * 4, cudaMemcpyHostToDevice, st.copy));
  CK(cudaEventRecord(st.up[k], st.copy));
  CK(cudaStreamWaitEvent(STREAM, st.up[k], 0));
  B16* m = scratch<B16>("msak.m16", R * Cm);
  msaEmbedEf2Bf16V<<<blocks(R * (Cm >> 2)), 256, 0, STREAM>>>(st.rows[k], st.del[k], st.mask, F("msaEncoder/embed"), st.fromInputs, m, R, T, Cm);
  CK(cudaEventRecord(st.read[k], STREAM));
  encodeBlocks(base, pair, m, st.mask, st.count, st.pmask, dr.S, T, Cm, C);
  if (shortPair(P, C)) releaseScratch({ "msa.", "msak.", "msah." }); else releaseScratchStream({ "msa.", "msak.", "msah." });
}
#else
;
#endif
}  // namespace msa16
