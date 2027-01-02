// ESMFold2's diffusion module (cpu/esmfold2/diffusion.js and biohub's DiffusionModule are the
// reading), one denoiser call:
//
//   conditioning: pair = [z_trunk | rel_pos] -> LN -> zProjection, + 2 transitions   (once a fold)
//                 single = LN(s_inputs) @ sProjection + noise(t), + 2 transitions     (every step)
//                 noise(t) = LN(cos(2 pi (t_noise w + b))) @ noiseProjection, t_noise = log(t / sigma) / 4
//   r = x_noisy / sqrt(t^2 + sigma^2);  q = c0 + [r | 0] @ coordsLinear;  q = 3 windowed SWA blocks (c0)
//   a = pool(relu(q @ toToken)) + LN(single; stepNorm) @ singleToToken
//   12 token blocks:  a += attention(adaLN(a, single), pair bias) * sigmoid(single @ outGate + b)
//                     a += swiglu(adaLN(a, single)) * sigmoid(single @ outGate + b)
//   a = LN(a; tokenNorm);  q = skip + gather(a @ tokenToAtom);  q = 3 windowed SWA blocks (c0)
//   x_denoised = sigma^2 / (sigma^2 + t^2) x_noisy + sigma t / sqrt(sigma^2 + t^2) * (LN(q) @ outputLinear)
#pragma once
#include "host_once.h"
#include "../../af3/src/kshard.h"
#include "atoms.cuh"
#include "../../af3/src/multigpu.cuh"      // (several GPUs: the token attention's query rows, EF2_QLO)
#include "../../af3/src/upswiglu90.cuh"    // (Hopper fused e4m3 up-projection + SwiGLU -> e4m3)
#if defined(LF_EF2_MAIN_TU)
#include "ef2gemm90.h"
#include "ef2rhad8host.cuh"
#else
#include "ef2gemm90.cuh"  // standalone consumers do not link EF2's extra units
#endif

constexpr int DIFFUSION_HALF_WINDOW = 64;     // the diffusion's atom stacks are windowed (128) in both references

// rows [p0, p0 + n) of [z | rel_pos]
__global__ void joinPairRelK(const float* z, RelIdx rel, float* out, size_t p0, size_t n, int T, int C, bool z16 = false)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n * 2 * C) return;
  size_t p = p0 + t / (2 * C); int c = (int)(t % (2 * C));
  out[t] = c < C ? (z16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(z)[p * C + c]) : z[p * C + c])   // (EF2_Z16)
                 : relPosAt(rel, (int)(p / T), (int)(p % T), c - C, C);
}
#else
;
#endif
// Fused [z | rel_pos] + LayerNorm(zInputNorm) for C == 256 (2C == 512), a warp per pair row
__global__ void __launch_bounds__(256, 4)
joinPairRelNorm256K(const float* __restrict__ z, RelIdx rel, float* __restrict__ out,
                    const float* __restrict__ scale, const float* __restrict__ offset,
                    size_t p0, size_t n, int T, bool z16 = false)
#if LF_OWN2(0, 8)
{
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
  float xv[16];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = z16 ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(z) + p * 256 + c))
                  : __ldg(z + p * 256 + c);
    xv[k] = v;
    s += v;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = __ldg(w0 + c) + __ldg(w1 + c) + __ldg(w3 + c);
    if (sameEnt) v += __ldg(w2 + c);
    xv[8 + k] = v;
    s += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 512.f, v = 0.f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / 512.f + 1e-5f);
  float* yr = out + row * 512;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    int c = k * 32 + lane;
    yr[c] = (xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
  }
}
#else
;
#endif
#ifndef LF_EF2_DENOISER_PAIR16
#define LF_EF2_DENOISER_PAIR16 0
#endif
#if LF_EF2_DENOISER_PAIR16 < 0 || LF_EF2_DENOISER_PAIR16 > 2
#error "LF_EF2_DENOISER_PAIR16 must be 0, 1, or 2"
#endif
#if LF_EF2_DENOISER_PAIR16
__global__ void __launch_bounds__(256, 4)
joinPairRelNorm256HK(const float* __restrict__ z, RelIdx rel, half* __restrict__ out,
                     const float* __restrict__ scale, const float* __restrict__ offset,
                     size_t p0, size_t n, int T, bool z16 = false)
#if LF_OWN2(0, 8)
{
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
  float xv[16];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = z16 ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(z) + p * 256 + c))
                  : __ldg(z + p * 256 + c);
    xv[k] = v;
    s += v;
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = __ldg(w0 + c) + __ldg(w1 + c) + __ldg(w3 + c);
    if (sameEnt) v += __ldg(w2 + c);
    xv[8 + k] = v;
    s += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 512.f, v = 0.f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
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
#else
;
#endif
#endif
// out may replace a (transitionLayer passes a for both). b has its own storage.
__global__ void siluMulK(const float* a, const float* __restrict__ b, float* out, size_t n)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 av = reinterpret_cast<const float4*>(a)[t];
      float4 bv = __ldg(reinterpret_cast<const float4*>(b) + t);
      reinterpret_cast<float4*>(out)[t] = make_float4(siluF(av.x) * bv.x, siluF(av.y) * bv.y, siluF(av.z) * bv.z, siluF(av.w) * bv.w);
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) out[i] = siluF(a[i]) * b[i];
}
#else
;
#endif
// TransitionLayer: x += out(silu(LN(x) @ a) * (LN(x) @ b)), over rows in chunks
LF_ONCE_EF2H void transitionLayer(float* x, size_t rows, int C, const std::string& B)
#if LF_BODY_EF2H
{
  int Hd = (int)dimOf("f/" + B + "aProjection", 1);
  size_t chunk = std::max<size_t>(1, ((size_t)32 << 20) / (3 * (size_t)Hd));
  if (GEMM16) {
    std::string ab = concatColumns("f/" + B + "abProj~", C, {{"f/" + B + "aProjection", Hd, false},
                                                             {"f/" + B + "bProjection", Hd, false}});
    half* xnh = scratch<half>("dtr.xnh", std::min(rows, chunk) * C);
    float* abOut = scratch<float>("dtr.ab", std::min(rows, chunk) * 2 * Hd);
    half* gh = scratch<half>("dtr.gh", std::min(rows, chunk) * Hd);
    if ((Hd & 7) == 0 && (C & 7) == 0) {
      half* abOutH = reinterpret_cast<half*>(abOut);
      for (size_t r0 = 0; r0 < rows; r0 += chunk) {
        size_t r = std::min(chunk, rows - r0);
        layerNorm<half>(x + r0 * C, xnh, r, C, F(B + "norm/scale"), F(B + "norm/offset"));
        ltGemm(xnh, Wh(ab), abOutH, true, r, C, 2 * Hd, nullptr, false, 0.f);
        swigluRowsH8K<<<blocks(r * (size_t)(Hd >> 3)), 256, 0, STREAM>>>(abOutH, gh, r, Hd);
        gemmHPre(gh, Fh(B + "outProjection"), x + r0 * C, r, Hd, C, 1.f);
      }
      return;
    }
    for (size_t r0 = 0; r0 < rows; r0 += chunk) {
      size_t r = std::min(chunk, rows - r0);
      layerNorm<half>(x + r0 * C, xnh, r, C, F(B + "norm/scale"), F(B + "norm/offset"));
      gemmHPre(xnh, Wh(ab), abOut, r, C, 2 * Hd);
      swigluK<half><<<blocks((Hd & 3) == 0 ? (r * (size_t)(Hd >> 2)) : (r * Hd)), 256, 0, STREAM>>>(abOut, gh, r, Hd);
      gemmHPre(gh, Fh(B + "outProjection"), x + r0 * C, r, Hd, C, 1.f);
    }
    return;
  }
  float* xn = scratch<float>("dtr.xn", std::min(rows, chunk) * C);
  float* a = scratch<float>("dtr.a", std::min(rows, chunk) * Hd); float* b = scratch<float>("dtr.b", std::min(rows, chunk) * Hd);
  for (size_t r0 = 0; r0 < rows; r0 += chunk) {
    size_t r = std::min(chunk, rows - r0);
    layerNorm(x + r0 * C, xn, r, C, F(B + "norm/scale"), F(B + "norm/offset"));
    gemm(xn, F(B + "aProjection"), a, r, C, Hd);
    gemm(xn, F(B + "bProjection"), b, r, C, Hd);
    size_t n = r * Hd;
    siluMulK<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(a, b, a, n);
    gemm(a, F(B + "outProjection"), x + r0 * C, r, Hd, C, 1.f);
  }
}
#else
;
#endif
// the noise level's scalars, on the device so one captured step serves every level:
// [0] t_noise = log(t / sigma) / 4, [1] 1 / sqrt(t^2 + sigma^2), [2] sigma^2 / (sigma^2 + t^2) (keep),
// [3] sigma t / sqrt(sigma^2 + t^2) (take)
struct NoiseLevel { float v[4]; };
inline NoiseLevel noiseLevel(float t, float sigma) {
  float s2 = sigma * sigma, t2 = t * t;
  return {{0.25f * logf(fmaxf(t / sigma, 1e-20f)), 1.f / sqrtf(t2 + s2), s2 / (s2 + t2), sigma * t / sqrtf(s2 + t2)}};
}
__global__ void fourierK(const float* w, const float* b, const float* level, float* out, int n)
#if LF_OWN2(0, 8)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = cosf(2.f * 3.14159265358979323846f * (level[0] * w[i] + b[i]));
}
#else
;
#endif
// Fast 96-block noiseEmbedK for Ct == 768 (1 block = 8 output channels, 128 threads = 4 warps splitting K, FP32 reduction)
__global__ void noiseEmbed768K(const float* __restrict__ fw, const float* __restrict__ fb,
                               const float* __restrict__ level, const float* __restrict__ lnScale,
                               const float* __restrict__ lnOffset, const float* __restrict__ Wp,
                               float* __restrict__ noise, int nf)
#if LF_OWN2(0, 8)
{
  __shared__ float sFour[1024];
  __shared__ float sW[4], sVar[4];  // other warps can still be reading the sums
  __shared__ float sPart[4][8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;  // 128 threads = 4 warps
  const float lv0 = __ldg(level);
  float sum = 0.f;
  for (int i = tid; i < nf; i += 128) {
    float v = cosf(2.f * 3.14159265358979323846f * (lv0 * __ldg(fw + i) + __ldg(fb + i)));
    sFour[i] = v; sum += v;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  if (lane == 0) sW[warp] = sum;
  __syncthreads();
  const float mean = ((sW[0] + sW[1]) + (sW[2] + sW[3])) / (float)nf;
  float ss = 0.f;
  for (int i = tid; i < nf; i += 128) { float d = sFour[i] - mean; sFour[i] = d; ss += d * d; }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
  if (lane == 0) sVar[warp] = ss;
  __syncthreads();
  const float inv = rsqrtf(((sVar[0] + sVar[1]) + (sVar[2] + sVar[3])) / (float)nf + 1e-5f);
  for (int i = tid; i < nf; i += 128) {
    float v = sFour[i] * inv;
    if (lnScale) v *= __ldg(lnScale + i);
    if (lnOffset) v += __ldg(lnOffset + i);
    sFour[i] = v;
  }
  __syncthreads();
  // 96 blocks x 8 channels = 768 channels; each warp handles 1/4 of K, 4 threads per channel -> 8 channels = 32 lanes
  const int c0 = blockIdx.x * 8;
  const int ch = lane & 7, kSub = lane >> 3;  // kSub in 0..3, warp in 0..3 -> 16-way K split
  float acc = 0.f;
  for (int k = warp * 4 + kSub; k < nf; k += 16)
    acc = fmaf(sFour[k], __ldg(Wp + (size_t)k * 768 + c0 + ch), acc);
  acc += __shfl_xor_sync(~0u, acc, 16);
  acc += __shfl_xor_sync(~0u, acc, 8);
  if (kSub == 0) sPart[warp][ch] = acc;
  __syncthreads();
  if (tid < 8) noise[c0 + tid] = (sPart[0][tid] + sPart[1][tid]) + (sPart[2][tid] + sPart[3][tid]);
}
#else
;
#endif
// Fused fourierK + LN(1, nf) + matvec(nf -> Ct) for conditioningSingle (replaces 3 launches incl. M=1 cuBLAS GEMM; nf <= 1024)
__global__ void noiseEmbedK(const float* __restrict__ fw, const float* __restrict__ fb,
                            const float* __restrict__ level, const float* __restrict__ lnScale,
                            const float* __restrict__ lnOffset, const float* __restrict__ Wp,
                            float* __restrict__ noise, int nf, int Ct)
#if LF_OWN2(0, 8)
{
  __shared__ float sFour[1024];
  __shared__ float sW[2], sVar[2];  // other warps can still be reading the sums
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5; // 64 threads = 2 warps
  const float lv0 = __ldg(level);
  float sum = 0.f;
  for (int i = tid; i < nf; i += 64) {
    float v = cosf(2.f * 3.14159265358979323846f * (lv0 * __ldg(fw + i) + __ldg(fb + i)));
    sFour[i] = v; sum += v;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  if (lane == 0) sW[warp] = sum;
  __syncthreads();
  const float mean = (sW[0] + sW[1]) / (float)nf;
  float ss = 0.f;
  for (int i = tid; i < nf; i += 64) { float d = sFour[i] - mean; sFour[i] = d; ss += d * d; }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
  if (lane == 0) sVar[warp] = ss;
  __syncthreads();
  const float inv = rsqrtf((sVar[0] + sVar[1]) / (float)nf + 1e-5f);
  for (int i = tid; i < nf; i += 64) {
    float v = sFour[i] * inv;
    if (lnScale) v *= __ldg(lnScale + i);
    if (lnOffset) v += __ldg(lnOffset + i);
    sFour[i] = v;
  }
  __syncthreads();
  const int c = blockIdx.x * 64 + tid;
  if (c >= Ct) return;
  float acc = 0.f;
  for (int k = 0; k < nf; ++k) acc = fmaf(sFour[k], __ldg(Wp + (size_t)k * Ct + c), acc);
  noise[c] = acc;
}
#else
;
#endif
// Fused coordsInputK + coordsLinear([A,6]@[6,Ca], cols 3..5 zero) + addK(c0) -> q[A, Ca] (exact FP32, Ca % 4 == 0)
__global__ void coordsLinearAddK(const float* __restrict__ xNoisy, const float* __restrict__ level,
                                 const float* __restrict__ W, const float* __restrict__ c0,
                                 float* __restrict__ q, int A, int Ca, int A0 = 0)
#if LF_OWN2(0, 8)
{
  const int c4 = Ca >> 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)A * c4;
  if (t >= tot) return;
  const int a = (c4 == 32) ? (int)(t >> 5) : (int)(t / (size_t)c4);
  const int c = (c4 == 32) ? (int)(t & 31) : (int)(t % (size_t)c4);
  const int ab = A0 ? (a % A0) : a;
  const float inv = __ldg(level + 1);
  const float rx = __ldg(xNoisy + (size_t)a * 3 + 0) * inv;
  const float ry = __ldg(xNoisy + (size_t)a * 3 + 1) * inv;
  const float rz = __ldg(xNoisy + (size_t)a * 3 + 2) * inv;
  const float4 w0 = __ldg(reinterpret_cast<const float4*>(W + 0 * Ca) + c);
  const float4 w1 = __ldg(reinterpret_cast<const float4*>(W + 1 * Ca) + c);
  const float4 w2 = __ldg(reinterpret_cast<const float4*>(W + 2 * Ca) + c);
  const float4 b  = __ldg(reinterpret_cast<const float4*>(c0) + (size_t)ab * c4 + c);
  reinterpret_cast<float4*>(q)[t] = make_float4(
      fmaf(rz, w2.x, fmaf(ry, w1.x, fmaf(rx, w0.x, b.x))),
      fmaf(rz, w2.y, fmaf(ry, w1.y, fmaf(rx, w0.y, b.y))),
      fmaf(rz, w2.z, fmaf(ry, w1.z, fmaf(rx, w0.z, b.z))),
      fmaf(rz, w2.w, fmaf(ry, w1.w, fmaf(rx, w0.w, b.w))));
}
#else
;
#endif
// Fused decoder LN(q, 128) + outputLinear([A,128]@[128,3]) + edmCombineK -> xDenoised[A, 3] (1 warp/atom, exact FP32)
__global__ void decoderOutEdm128K(const float* __restrict__ q, const float* __restrict__ lnScale,
                                  const float* __restrict__ lnOffset, const float* __restrict__ W,
                                  const float* __restrict__ xNoisy, const float* __restrict__ level,
                                  float* __restrict__ xDenoised, int A)
#if LF_OWN2(0, 8)
{
  const int a = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (a >= A) return;
  const int lane = threadIdx.x & 31;
  float4 v = reinterpret_cast<const float4*>(q + (size_t)a * 128)[lane];
  float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
  for (int o = 16; o; o >>= 1) { sum += __shfl_xor_sync(~0u, sum, o); }
  const float mean = sum * (1.f / 128.f);
  v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
  float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
#pragma unroll
  for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); }
  const float inv = rsqrtf(ss * (1.f / 128.f) + 1e-5f);
  v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
  if (lnScale) {
    const float4 sc = __ldg(reinterpret_cast<const float4*>(lnScale) + lane);
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
  }
  if (lnOffset) {
    const float4 of = __ldg(reinterpret_cast<const float4*>(lnOffset) + lane);
    v.x += of.x; v.y += of.y; v.z += of.z; v.w += of.w;
  }
  const int c0 = lane * 4;
  const float* w0 = W + (c0 + 0) * 3;
  const float* w1 = W + (c0 + 1) * 3;
  const float* w2 = W + (c0 + 2) * 3;
  const float* w3 = W + (c0 + 3) * 3;
  float d0 = fmaf(v.w, __ldg(w3 + 0), fmaf(v.z, __ldg(w2 + 0), fmaf(v.y, __ldg(w1 + 0), v.x * __ldg(w0 + 0))));
  float d1 = fmaf(v.w, __ldg(w3 + 1), fmaf(v.z, __ldg(w2 + 1), fmaf(v.y, __ldg(w1 + 1), v.x * __ldg(w0 + 1))));
  float d2 = fmaf(v.w, __ldg(w3 + 2), fmaf(v.z, __ldg(w2 + 2), fmaf(v.y, __ldg(w1 + 2), v.x * __ldg(w0 + 2))));
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    d0 += __shfl_xor_sync(~0u, d0, o);
    d1 += __shfl_xor_sync(~0u, d1, o);
    d2 += __shfl_xor_sync(~0u, d2, o);
  }
  if (lane == 0) {
    const float l2 = __ldg(level + 2), l3 = __ldg(level + 3);
    const size_t base = (size_t)a * 3;
    xDenoised[base + 0] = fmaf(l2, __ldg(xNoisy + base + 0), l3 * d0);
    xDenoised[base + 1] = fmaf(l2, __ldg(xNoisy + base + 1), l3 * d1);
    xDenoised[base + 2] = fmaf(l2, __ldg(xNoisy + base + 2), l3 * d2);
  }
}
#else
;
#endif
// base defaults to null (in-place on x); avoid __restrict__/__ldg on src/x.
__global__ void addRowK(float* x, const float* __restrict__ row, size_t rows, int C,
                        const float* base = nullptr)
#if LF_OWN2(0, 8)
{
  const float* src = base ? base : x;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)x | (uintptr_t)src | (uintptr_t)row) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t < n4) {
      int c = (int)((unsigned)t % (unsigned)c4);
      float4 xv = reinterpret_cast<const float4*>(src)[t];
      float4 rv = __ldg(reinterpret_cast<const float4*>(row) + c);
      reinterpret_cast<float4*>(x)[t] = make_float4(xv.x + rv.x, xv.y + rv.y, xv.z + rv.z, xv.w + rv.w);
    }
    return;
  }
  const size_t n = rows * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) x[i] = src[i] + row[i % (size_t)C];
}
#else
;
#endif
template <class TY = float>
__global__ void coordsInputK(const float* x, const float* level, TY* out, int A)
#if LF_OWN2(0, 8)
{   // [A, 6] = [x / denom | 0]
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= A * 6) return;
  int a = t / 6, k = t % 6;
  float v = k < 3 ? x[a * 3 + k] * level[1] : 0.f;
  if constexpr (std::is_same_v<TY, half>) out[t] = __float2half(v);
  else out[t] = v;
}
#else
;
#endif
// adaLN: sigmoid(LN(s; scale) @ gate + gateBias) * LN(a) + LN(s; scale) @ shift
// (g and sh rows ld apart)
__global__ void adaCombineK(const float* an, const float* g, const float* gb, const float* sh, float* out, size_t T, int C,
                            int ld)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T * C) return;
  size_t gi = (t / C) * ld + t % C;
  out[t] = an[t] / (1.f + expf(-(g[gi] + gb[t % C]))) + sh[gi];
}
#else
;
#endif
// ...the LayerNorm (affine-free) and that combine in one pass: a block a row, its first warp taking the statistics
// with layerNormK's arithmetic exactly, then all of the block writing the row (a warp a row put the whole combine on
// T warps - 9 blocks at 68 tokens - and was slower than the two kernels)
template <class TY = float>
__global__ void adaLNK(float* __restrict__ a, const float* __restrict__ g, const float* __restrict__ gb,
                       const float* __restrict__ sh, TY* __restrict__ out, size_t T, int C, int ld,
                       const float* __restrict__ o = nullptr, const float* __restrict__ og = nullptr,
                       const float* __restrict__ ogb = nullptr, int T0 = 0)
#if LF_OWN2(0, 8)
{
  __shared__ float4 sx4[256];
  __shared__ float stats[2];
  float* sx = reinterpret_cast<float*>(sx4);
  size_t row = blockIdx.x;
  size_t grow = T0 ? (row % (size_t)T0) : row;
  float* xr = a + row * C;
  int tid = threadIdx.x;
  constexpr uintptr_t outAlign = std::is_same_v<TY, half> ? 7 : 15;
  if (C == 768 && (((uintptr_t)xr | (uintptr_t)(g + grow * ld) | (uintptr_t)gb | (uintptr_t)(sh + grow * ld) | (uintptr_t)o | (uintptr_t)(og ? og + grow * ld : nullptr) | (uintptr_t)ogb) & 15) == 0 && ((uintptr_t)(out + row * 768) & outAlign) == 0) {
    float4 x4, g4, gb4, sh4;
    if (tid < 192) {
      x4 = o ? reinterpret_cast<const float4*>(xr)[tid] : __ldg(reinterpret_cast<const float4*>(xr) + tid);
      if (o) {
        float4 o4 = __ldg(reinterpret_cast<const float4*>(o + row * 768) + tid);
        float4 og4 = __ldg(reinterpret_cast<const float4*>(og + grow * ld) + tid);
        float4 ogb4 = __ldg(reinterpret_cast<const float4*>(ogb) + tid);
        x4.x = __fadd_rn(x4.x, __fmul_rn(o4.x, 1.f / (1.f + expf(-(og4.x + ogb4.x)))));
        x4.y = __fadd_rn(x4.y, __fmul_rn(o4.y, 1.f / (1.f + expf(-(og4.y + ogb4.y)))));
        x4.z = __fadd_rn(x4.z, __fmul_rn(o4.z, 1.f / (1.f + expf(-(og4.z + ogb4.z)))));
        x4.w = __fadd_rn(x4.w, __fmul_rn(o4.w, 1.f / (1.f + expf(-(og4.w + ogb4.w)))));
        reinterpret_cast<float4*>(xr)[tid] = x4;
      }
      g4 = __ldg(reinterpret_cast<const float4*>(g + grow * ld) + tid);
      gb4 = __ldg(reinterpret_cast<const float4*>(gb) + tid);
      sh4 = __ldg(reinterpret_cast<const float4*>(sh + grow * ld) + tid);
      sx4[tid] = x4;
    }
    __syncthreads();
    if (tid < 32) {
      float s = 0;
      #pragma unroll
      for (int k = 0; k < 24; ++k) s += sx[k * 32 + tid];
      #pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s * (1.f / 768.f), v = 0;
      #pragma unroll
      for (int k = 0; k < 24; ++k) { float d = sx[k * 32 + tid] - mean; v += d * d; }
      #pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (tid == 0) { stats[0] = mean; stats[1] = rsqrtf(v * (1.f / 768.f) + 1e-5f); }
    }
    __syncthreads();
    if (tid < 192) {
      float mean = stats[0], inv = stats[1];
      float n0 = __fmul_rn(x4.x - mean, inv);
      float n1 = __fmul_rn(x4.y - mean, inv);
      float n2 = __fmul_rn(x4.z - mean, inv);
      float n3 = __fmul_rn(x4.w - mean, inv);
      float y0 = __fadd_rn(n0 / (1.f + expf(-(g4.x + gb4.x))), sh4.x);
      float y1 = __fadd_rn(n1 / (1.f + expf(-(g4.y + gb4.y))), sh4.y);
      float y2 = __fadd_rn(n2 / (1.f + expf(-(g4.z + gb4.z))), sh4.z);
      float y3 = __fadd_rn(n3 / (1.f + expf(-(g4.w + gb4.w))), sh4.w);
      if constexpr (std::is_same_v<TY, half>) {
        __half2 h0 = __floats2half2_rn(y0, y1);
        __half2 h1 = __floats2half2_rn(y2, y3);
        reinterpret_cast<uint2*>(out + row * 768)[tid] =
            make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
      } else {
        reinterpret_cast<float4*>(out + row * 768)[tid] = make_float4(y0, y1, y2, y3);
      }
    }
    return;
  }
  if (o) {
    for (int c = tid; c < C; c += blockDim.x) {
      float ov = __fmul_rn(o[row * C + c], 1.f / (1.f + expf(-(og[grow * ld + c] + ogb[c]))));
      xr[c] = __fadd_rn(xr[c], ov);
    }
    __syncthreads();
  }
  if (tid < 32) {
    int lane = tid;
    float s = 0;
    for (int c = lane; c < C; c += 32) s += xr[c];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, v = 0;
    for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (lane == 0) { stats[0] = mean; stats[1] = rsqrtf(v / C + 1e-5f); }
  }
  __syncthreads();
  float mean = stats[0], inv = stats[1];
  for (int c = tid; c < C; c += blockDim.x) {
    float n = __fmul_rn(xr[c] - mean, inv);
    size_t gi = grow * ld + c;
    float val = __fadd_rn(n / (1.f + expf(-(g[gi] + gb[c]))), sh[gi]);
    if constexpr (std::is_same_v<TY, half>) out[row * C + c] = __float2half(val);
    else out[row * C + c] = val;
  }
}
#else
;
#endif
// a[t] += x[t] * sigmoid(g + gb): sigmoidMulK then addK in one pass, with their two roundings (no contraction)
// four of G's projections at (row, 4 tid): f32, or (GH) f16 as the step's projection GEMMs write them on the fast path (gHalf)
template <bool GH> __device__ __forceinline__ float4 gLoad4(const float* g, size_t row, int ld, int tid) {
  if constexpr (GH) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(g) + row * ld) + tid);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  } else return __ldg(reinterpret_cast<const float4*>(g + row * ld) + tid);
}
template <bool GH = false, bool XH = false>
__global__ void gateAddK(float* __restrict__ a, const float* __restrict__ x, const float* __restrict__ g,
                         const float* __restrict__ gb, size_t T, int C, int ld, size_t T0 = 0)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ld & 3) == 0 && (((uintptr_t)a | (uintptr_t)x | (uintptr_t)g | (uintptr_t)gb) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = T * (size_t)c4;
    if (t >= n4) return;
    unsigned u = (unsigned)t, uc = (unsigned)c4, r = (c4 == 192) ? (u / 192u) : (u / uc), c = u - r * uc;
    size_t gr = T0 ? ((size_t)r % T0) : (size_t)r;
    float4 av = reinterpret_cast<const float4*>(a)[t];
    float4 xv = XH ? gLoad4<true>(x, 0, 0, (int)t) : __ldg(reinterpret_cast<const float4*>(x) + t);   // (XH: the update f16)
    float4 gv = gLoad4<GH>(g, gr, ld, (int)c);
    float4 gbv = __ldg(reinterpret_cast<const float4*>(gb) + c);
    reinterpret_cast<float4*>(a)[t] = make_float4(
        __fadd_rn(av.x, __fmul_rn(xv.x, 1.f / (1.f + expf(-(gv.x + gbv.x))))),
        __fadd_rn(av.y, __fmul_rn(xv.y, 1.f / (1.f + expf(-(gv.y + gbv.y))))),
        __fadd_rn(av.z, __fmul_rn(xv.z, 1.f / (1.f + expf(-(gv.z + gbv.z))))),
        __fadd_rn(av.w, __fmul_rn(xv.w, 1.f / (1.f + expf(-(gv.w + gbv.w))))));
    return;
  }
  const size_t n = T * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    size_t r; int c;
    if (C == 768 && n <= UINT32_MAX) {
      unsigned u = (unsigned)i, q = u / 768u;
      r = q; c = (int)(u - q * 768u);
    } else if (n <= UINT32_MAX) {
      unsigned u = (unsigned)i, uc = (unsigned)C, q = u / uc;
      r = q; c = (int)(u - q * uc);
    } else {
      r = i / (size_t)C; c = (int)(i % (size_t)C);
    }
    size_t gr = T0 ? (r % T0) : r;
    float xv = XH ? __half2float(__ldg(reinterpret_cast<const half*>(x) + i)) : __ldg(x + i);
    float gv = GH ? __half2float(__ldg(reinterpret_cast<const half*>(g) + gr * (size_t)ld + c)) : __ldg(g + gr * (size_t)ld + c);
    float o = __fmul_rn(xv, 1.f / (1.f + expf(-(gv + __ldg(gb + c)))));
    a[i] = __fadd_rn(a[i], o);
  }
}
#else
;
#endif
__global__ void sigmoidMulK(float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ gb, size_t T, int C, int ld)
#if LF_OWN2(0, 8)
{   // x *= sigmoid(g (+ gb))
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ld & 3) == 0 && (((uintptr_t)x | (uintptr_t)g | (uintptr_t)gb) & 15) == 0) {
    int c4 = C >> 2, ld4 = ld >> 2;
    size_t n4 = T * (size_t)c4;
    if (t >= n4) return;
    unsigned u = (unsigned)t, uc = (unsigned)c4, r = u / uc, c = u - r * uc;
    float4 xv = reinterpret_cast<const float4*>(x)[t];
    float4 gv = __ldg(reinterpret_cast<const float4*>(g) + (size_t)r * ld4 + c);
    float4 gbv = gb ? __ldg(reinterpret_cast<const float4*>(gb) + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(x)[t] = make_float4(
        xv.x / (1.f + expf(-(gv.x + gbv.x))),
        xv.y / (1.f + expf(-(gv.y + gbv.y))),
        xv.z / (1.f + expf(-(gv.z + gbv.z))),
        xv.w / (1.f + expf(-(gv.w + gbv.w))));
    return;
  }
  const size_t n = T * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    int c = (int)(i % (size_t)C);
    x[i] *= 1.f / (1.f + expf(-(g[(i / (size_t)C) * (size_t)ld + c] + (gb ? gb[c] : 0.f))));
  }
}
#else
;
#endif
// out[j] = x * scale[j] for each of n scales, [n, rows, C]
__global__ void scaleCopiesK(const float* __restrict__ x, const float* __restrict__ scales, float* __restrict__ out,
                             size_t rows, int C, int n)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)x | (uintptr_t)scales | (uintptr_t)out) & 15) == 0) {
    int c4 = C >> 2;
    size_t per4 = rows * (size_t)c4, total4 = (size_t)n * per4;
    if (t >= total4) return;
    unsigned u = (unsigned)t, uper = (unsigned)per4, uc = (unsigned)c4;
    unsigned j = u / uper, r = u - j * uper, q = r / uc, c = r - q * uc;
    float4 xv = __ldg(reinterpret_cast<const float4*>(x) + r);
    float4 sv = __ldg(reinterpret_cast<const float4*>(scales) + (size_t)j * c4 + c);
    reinterpret_cast<float4*>(out)[t] = make_float4(xv.x * sv.x, xv.y * sv.y, xv.z * sv.z, xv.w * sv.w);
    return;
  }
  const size_t per = rows * (size_t)C, total = (size_t)n * per, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < total; i += stride) {
    int j = (int)(i / per); size_t r = i % per;
    out[i] = x[r] * scales[(size_t)j * C + r % (size_t)C];
  }
}
#else
;
#endif
// scores [H, T, T] + bias [H, T, T], softmax per row
template <class B>
__global__ void biasSoftmaxK(float* __restrict__ S, const B* __restrict__ bias, int T, float scale)
#if LF_OWN2(0, 8)
{
  size_t row = blockIdx.x;
  float* s = S + row * T; const B* b = bias + row * T;
  __shared__ float red[32];
  if (T <= 1024) {
    float sv[4];
    float m = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int j = threadIdx.x + k * 256;
      if (j < T) {
        float v = s[j] * scale + (float)b[j];
        sv[k] = v;
        m = fmaxf(m, v);
      }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
      float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
      #pragma unroll
      for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
      if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    m = red[0];
    __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int j = threadIdx.x + k * 256;
      if (j < T) {
        float e = expf(sv[k] - m);
        sv[k] = e;
        sum += e;
      }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
      float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
      #pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    float inv = 1.f / red[0];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int j = threadIdx.x + k * 256;
      if (j < T) s[j] = sv[k] * inv;
    }
    return;
  }
  float m = -INFINITY;
  for (int j = threadIdx.x; j < T; j += blockDim.x) { float v = s[j] * scale + (float)b[j]; s[j] = v; m = fmaxf(m, v); }
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = m;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
    if (threadIdx.x == 0) red[0] = v;
  }
  __syncthreads();
  m = red[0];
  __syncthreads();
  float sum = 0;
  for (int j = threadIdx.x; j < T; j += blockDim.x) { float e = expf(s[j] - m); s[j] = e; sum += e; }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (threadIdx.x == 0) red[0] = v;
  }
  __syncthreads();
  float inv = 1.f / red[0];
  for (int j = threadIdx.x; j < T; j += blockDim.x) s[j] *= inv;
}
#else
;
#endif
template <class B>
__global__ void pairToHeadsK(const float* pb, B* out, size_t P, int Hh)
#if LF_OWN2(0, 8)
{   // [P, H] -> [H, P]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < P * Hh) out[(t % Hh) * P + t / Hh] = (B)pb[t];
}
#else
;
#endif
// a chunk of pairs [p0, p0 + n) of [P, H] laid into a block's bias: the flash layout's rows, or [H, P]
template <class B>
__global__ void pairRowsToHeadsK(const float* pb, B* out, size_t p0, size_t n, size_t P, int Hh)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n * Hh) out[(t % Hh) * P + p0 + t / Hh] = (B)pb[t];
}
#else
;
#endif
#ifndef LF_EF2_BIAS_TILE
#define LF_EF2_BIAS_TILE 1
#endif
#if LF_EF2_BIAS_TILE
// Released models: 16 heads. Transpose 32 pairs x 16 heads through shared memory so both
// global reads and writes are contiguous. Stage f32 unchanged; keep the scalar mul + cvt.
__global__ void __launch_bounds__(256)
pairFlashBias16K(const float* pb, half* out, size_t p0, size_t n, int T, int stride, int rlo, int rows)
#if LF_OWN2(0, 8)
{
  __shared__ float tile[32][17];
  const int tid = threadIdx.x, lane = tid & 31;
  const size_t pbase = (size_t)blockIdx.x * 32;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int r = (tid >> 4) + 16 * k, h = tid & 15;
    if (pbase + r < n) tile[r][h] = pb[(pbase + r) * 16 + h];
  }
  __syncthreads();
  if (pbase + lane >= n) return;
  const size_t p = p0 + pbase + lane;
  const int i = (int)(p / T) - rlo, j = (int)(p % T);
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int h = (tid >> 5) + 8 * k;
    out[((size_t)h * rows + i) * stride + j] = __float2half(tile[lane][h] * 1.4426950408889634f);
  }
}
#else
;
#endif
#endif
#if LF_EF2_DENOISER_PAIR16 >= 2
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
                    int nb, size_t p0, size_t n, int T, int stride, int rlo, int rows)
#if LF_OWN2(0, 8)
{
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
#else
;
#endif
#endif
// (rlo, rows: a bias holding query rows [rlo, rlo + rows) alone - several GPUs, EF2_QLO)
__global__ void pairRowsToFlashBiasK(const float* pb, half* out, size_t p0, size_t n, int T, int Hh, int stride,
                                     int rlo = 0, int rows = -1)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n * Hh) return;
  int h = (int)(t % Hh); size_t p = p0 + t / Hh; int i = (int)(p / T), j = (int)(p % T);
  out[((size_t)h * (rows < 0 ? T : rows) + (i - rlo)) * stride + j] = __float2half(pb[t] * 1.4426950408889634f);
}
#else
;
#endif
// several GPUs (ef2/src/mgtrunk.cuh): this rank's query rows of the token attention [EF2_QLO, EF2_QLO + EF2_QROWS) -
// its biases those rows alone, made from its rows of the pair; the attention's output rows all-gathered after each
// block. 0: every query (one GPU)
inline int EF2_QLO = 0, EF2_QROWS = 0;
// the row-split paths taken this fold: several GPUs - or ONE card short of room for a released model's whole pairs,
// which folds as a single rank of them (ef2.cu)
inline bool EF2_SPLIT = false;
#ifndef LF_EF2_SPLIT1_BATCH
#define LF_EF2_SPLIT1_BATCH 0
#endif
inline bool ef2MultiSplit() { return LF_EF2_SPLIT1_BATCH ? (EF2_SPLIT && mg::WORLD > 1) : EF2_SPLIT; }
inline bool ef2MultiQ() { return LF_EF2_SPLIT1_BATCH ? (EF2_QROWS > 0 && mg::WORLD > 1) : (EF2_QROWS > 0); }
// Level 1 batches single-card row splits only. Level 2 also admits the
// requested DN8 bits if this rank holds all queries of one sample. Keep
// all three projections, admission and the cold-pack guard in agreement.
// makeDenoiser still uses EF2_QROWS for the allocated bias layout.
inline bool ef2Dn8Sharded(int tokens) {
  if (LF_EF2_SPLIT1_BATCH != 2 || !EF2_QROWS) return EF2_QROWS != 0;
  return ef2MultiQ() || EF2_QLO != 0 || EF2_QROWS != tokens;
}
// [T * T, H] -> the flash kernel's [H, T, stride] f16, log2(e)-scaled (the padding columns stay as cleared)
__global__ void pairToFlashBiasK(const float* pb, half* out, int T, int Hh, int stride)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * Hh) return;
  int h = (int)(t % Hh); size_t p = t / Hh; int i = (int)(p / T), j = (int)(p % T);
  out[((size_t)h * T + i) * stride + j] = __float2half(pb[t] * 1.4426950408889634f);
}
#else
;
#endif
// [T, 4C] f32 -> f16, the flash kernel's q | k | v | gate rows (the projection's columns in that order)
__global__ void toHalfRowsK(const float* __restrict__ x, half* __restrict__ y, size_t n)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)y & 7) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(x) + t);
      half2 h0 = __floats2half2_rn(v.x, v.y);
      half2 h1 = __floats2half2_rn(v.z, v.w);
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
__global__ void halfToFloatK(const half* __restrict__ x, float* __restrict__ y, size_t n)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)x & 7) == 0 && ((uintptr_t)y & 15) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      uint2 u = __ldg(reinterpret_cast<const uint2*>(x) + t);
      float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
      float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
      reinterpret_cast<float4*>(y)[t] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) y[i] = __half2float(x[i]);
}
#else
;
#endif
__global__ void gatherTokensK(const float* __restrict__ perToken, const int* __restrict__ atomToToken,
                              const float* __restrict__ mask, float* __restrict__ q, int A, int C, int A0 = 0, int T0 = 0)
#if LF_OWN2(0, 8)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)perToken | (uintptr_t)q) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)A * c4;
    if (t >= n4) return;
    int a = (c4 == 32) ? (int)(t >> 5) : (int)(t / (size_t)c4);
    int c = (c4 == 32) ? (int)(t & 31) : (int)(t % (size_t)c4);
    int s = A0 ? (a / A0) : 0, al = A0 ? (a % A0) : a;
    int token = __ldg(mask + al) != 0.f ? __ldg(atomToToken + al) : 0;
    float4 qv = reinterpret_cast<const float4*>(q)[t];
    float4 pv = __ldg(reinterpret_cast<const float4*>(perToken + ((size_t)s * T0 + token) * C) + c);
    reinterpret_cast<float4*>(q)[t] = make_float4(qv.x + pv.x, qv.y + pv.y, qv.z + pv.z, qv.w + pv.w);
    return;
  }
  const size_t n = (size_t)A * C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    int a = (int)(i / (size_t)C), c = (int)(i % (size_t)C);
    int s = A0 ? (a / A0) : 0, al = A0 ? (a % A0) : a;
    int token = mask[al] != 0.f ? atomToToken[al] : 0;
    q[i] += perToken[((size_t)s * T0 + token) * C + c];
  }
}
#else
;
#endif
__global__ void edmCombineK(const float* xNoisy, const float* r, float* out, const float* level, int n)
#if LF_OWN2(0, 8)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = level[2] * xNoisy[t] + level[3] * r[t];
}
#else
;
#endif

struct Denoiser {
  int T, A, Cz, Ct, heads, tokenBlocks, Si, atomBlocks;
  float sigma;
  Atoms atoms;                    // the diffusion encoder's c0, rope table, ranks
  // per token block, [H, T, T] (the pair itself is not kept): f16 under --fast, f32 otherwise
  // (f16 costs the float32 path 5e-5 on the denoiser)
  std::vector<void*> biases; bool biasHalf;
  // flashBias (--fast, a head width the flash kernel has): the biases instead in af3's flash layout -
  // [H, T, stride] f16, log2(e)-scaled, rows padded to `stride` - and the token blocks' attention on that
  // kernel (scores never written), as af3's own denoiser runs
  bool flashBias = false; int stride = 0;
  const float* sInputs;
  // every token block's projections of the single alone, one batched GEMM a step: entry e of G [T, 72 Ct]
  // (columns e Ct..): 4b+0..3 block b's attention gate, shift, transition gate, shift (from LN(single)
  // scaled by that adaLN's singleScale: snScaled [2 blocks, T, Ct]); 48+2b, 48+2b+1 its two out gates
  float* single; float* snScaled; half* snScaledH = nullptr;
  float* G; float* scales; const void** ptrs; int entries;
  const half* wAda = nullptr;     // [Ct, 4*nb*Ct] folded (singleScale * [gateWeights | shiftWeights])
  const half* wOut = nullptr;     // [Ct, 2*nb*Ct] stacked outGateWeights
  float* level;                   // NoiseLevel on the device
  float* sBase = nullptr;         // precomputed LN(s_inputs; sInputNorm) @ sProjection [T, Ct]
  float* encMod = nullptr;        // precomputed silu(c0) @ adaln for diffusionAtomEncoder blocks [atomBlocks, A, 6*Ca]
  float* decMod = nullptr;        // precomputed silu(c0) @ adaln for diffusionAtomDecoder blocks [atomBlocks, A, 6*Ca]
  bool modHalf = false;           // encMod / decMod and atom attnOut / ffnDown stored in f16 (half the bytes -> fits in L2)
};

// Build folded wAda [Ct, 4*nb*Ct] (row r scaled by singleScale_{m/2}[r]) and stacked wOut [Ct, 2*nb*Ct].
__global__ void buildAdaOutWeightsK(const void* const* __restrict__ ptrs, half* __restrict__ wAda,
                                    half* __restrict__ wOut, int Ct, int nb)
#if LF_OWN2(0, 8)
{
  int nAda = 4 * nb, nOut = 2 * nb;
  const half* const* adaW = reinterpret_cast<const half* const*>(ptrs);
  const float* const* adaSc = reinterpret_cast<const float* const*>(ptrs + nAda);
  const half* const* outW = reinterpret_cast<const half* const*>(ptrs + 2 * nAda);
  size_t totalAda = (size_t)Ct * nAda * Ct;
  size_t totalOut = (size_t)Ct * nOut * Ct;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < totalAda; t += (size_t)gridDim.x * blockDim.x) {
    int c = (int)(t % Ct);
    size_t q = t / Ct;
    int m = (int)(q % nAda);
    int r = (int)(q / nAda);
    float s = __ldg(adaSc[m] + r);
    float w = __half2float(__ldg(adaW[m] + (size_t)r * Ct + c));
    wAda[t] = __float2half(w * s);
  }
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < totalOut; t += (size_t)gridDim.x * blockDim.x) {
    int c = (int)(t % Ct);
    size_t q = t / Ct;
    int m = (int)(q % nOut);
    int r = (int)(q / nOut);
    wOut[t] = __ldg(outW[m] + (size_t)r * Ct + c);
  }
}
#else
;
#endif

// Fused LayerNorm(single) + stepNorm + raw half copy for C == 768 (1 warp per row):
// writes snH [T, 768], snStepH [T, 768], singleH [T, 768] (only 3 copies instead of 26).
__global__ void __launch_bounds__(256, 2)
singlePrep3HK(const float* __restrict__ single, const float* __restrict__ stepScale,
              const float* __restrict__ stepOffset, half* __restrict__ outH, int T)
#if LF_OWN2(0, 8)
{
  int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= T) return;
  int lane = threadIdx.x & 31;
  const float4* sr4 = reinterpret_cast<const float4*>(single + (size_t)row * 768);
  uint2* snDst4 = reinterpret_cast<uint2*>(outH + (size_t)row * 768);
  uint2* stepDst4 = reinterpret_cast<uint2*>(outH + (size_t)(T + row) * 768);
  uint2* rawDst4 = reinterpret_cast<uint2*>(outH + (size_t)(2 * T + row) * 768);
  float4 xv[6];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < 6; ++k) {
    int idx = k * 32 + lane;
    float4 v = __ldg(sr4 + idx);
    xv[k] = v;
    s += v.x + v.y + v.z + v.w;
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    rawDst4[idx] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(~0u, s, off);
  float mean = s * (1.f / 768.f), var = 0.f;
  #pragma unroll
  for (int k = 0; k < 6; ++k) {
    float dx = xv[k].x - mean, dy = xv[k].y - mean, dz = xv[k].z - mean, dw = xv[k].w - mean;
    var += dx * dx + dy * dy + dz * dz + dw * dw;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
  float inv = rsqrtf(var * (1.f / 768.f) + 1e-5f);
  const float4* stepSc4 = reinterpret_cast<const float4*>(stepScale);
  const float4* stepOf4 = reinterpret_cast<const float4*>(stepOffset);
  #pragma unroll
  for (int k = 0; k < 6; ++k) {
    int idx = k * 32 + lane;
    float n0 = (xv[k].x - mean) * inv;
    float n1 = (xv[k].y - mean) * inv;
    float n2 = (xv[k].z - mean) * inv;
    float n3 = (xv[k].w - mean) * inv;
    __half2 nh0 = __floats2half2_rn(n0, n1);
    __half2 nh1 = __floats2half2_rn(n2, n3);
    snDst4[idx] = make_uint2(*reinterpret_cast<const unsigned*>(&nh0), *reinterpret_cast<const unsigned*>(&nh1));
    float4 sc = __ldg(stepSc4 + idx);
    float4 of = __ldg(stepOf4 + idx);
    __half2 sh0 = __floats2half2_rn(n0 * sc.x + of.x, n1 * sc.y + of.y);
    __half2 sh1 = __floats2half2_rn(n2 * sc.z + of.z, n3 * sc.w + of.w);
    stepDst4[idx] = make_uint2(*reinterpret_cast<const unsigned*>(&sh0), *reinterpret_cast<const unsigned*>(&sh1));
  }
}
#else
;
#endif

// (--fast: the denoiser's GEMMs on f16 tensor cores, GEMM16 below, and the token blocks' attention flash)
LF_ONCE_EF2H Denoiser makeDenoiser(int T, int A, const float* zTrunk, const float* sInputs, bool check)
#if LF_BODY_EF2H
{
  Denoiser d{};
  d.T = T; d.A = A; d.Cz = (int)M.meta("meta/pairChannels"); d.Ct = (int)M.meta("meta/tokenChannels2");
  d.heads = (int)M.meta("meta/tokenHeads"); d.tokenBlocks = (int)M.meta("meta/tokenBlocks");
  d.Si = (int)M.meta("meta/singleInputs"); d.atomBlocks = (int)M.meta("meta/atomBlocks"); d.sigma = (float)M.meta("meta/sigmaData");
  d.sInputs = sInputs;
  size_t P = (size_t)T * T; int Cz = d.Cz;
  // row chunks of 64 MB: neither [z | rel_pos] nor a normalised copy of the pair is ever whole
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (8 * (size_t)Cz));
#if !LF_EF2_DENOISER_PAIR16
  float* joined = scratch<float>("dc.joined", chunk * 2 * Cz);
#endif
  d.biasHalf = FAST;
  int D = d.Ct / d.heads;
  d.flashBias = FAST && (D == 16 || D == 32 || D == 48 || D == 64);
  d.stride = (T + 7) / 8 * 8;
  // 🔴 STREAMED where the conditioning pair does not fit: every step below is row-wise - [z | rel_pos], its norm, the
  // projection, the two transitions, each block's norm and bias projection - so each chunk of rows goes through all of
  // them and into every block's bias at once, and the f32 pair [P, Cz] (16 GB at 3,952 tokens, where ESMFold2 ran out)
  // never exists. Elsewhere the whole-pair path below, unchanged (its GEMMs chunked as before: the streamed one's
  // transitions see other chunk boundaries, so it rounds differently)
  // (the question includes every block's bias, which both paths allocate: asked without them, 3,952 tokens took the
  // whole-pair path and ran out allocating the biases beside the 16 GB pair)
  const size_t biasBytes = (size_t)d.tokenBlocks * d.heads * (d.flashBias ? (size_t)T * d.stride : P) * (d.biasHalf ? 2 : 4);
  const bool shardedQ = EF2_QROWS > 0;
  if (shardedQ && !d.flashBias) { fprintf(stderr, "several GPUs: this token attention has no form split by rows\n"); lfExit(1); }
  const int biasRows = shardedQ ? EF2_QROWS : T;
#if LF_EF2_DENOISER_PAIR16
  if (FAST && !check) {
    const bool tightPair = shardedQ || !roomFor(P * Cz * 4 + P * d.heads * 4 + biasBytes);
    struct RestorePair16 { bool was = GEMM16; ~RestorePair16() { GEMM16 = was; } } restorePair16;
    GEMM16 = true;
    for (int b = 0; b < d.tokenBlocks; ++b) {
      if (d.flashBias) {
        half* h = dallocT<half>((size_t)d.heads * biasRows * d.stride);
        CK(cudaMemsetAsync(h, 0, (size_t)d.heads * biasRows * d.stride * 2, STREAM));
        d.biases.push_back(h);
      } else if (d.biasHalf) d.biases.push_back(dallocT<half>(P * d.heads));
      else d.biases.push_back(dalloc(P * d.heads));
    }
    const size_t pBeg = shardedQ ? (size_t)EF2_QLO * T : 0, pEnd = shardedQ ? (size_t)(EF2_QLO + EF2_QROWS) * T : P;
    const size_t pairChunk = std::min<size_t>(pEnd - pBeg, std::min<size_t>(chunk, (size_t)10752));
    half* joinedH = scratch<half>("dc.joinedh", pairChunk * 2 * Cz);
    float* joinedF = (Cz == 256) ? nullptr : scratch<float>("dc.joined", pairChunk * 2 * Cz);
    float* rows = scratch<float>("dc.rows", pairChunk * Cz);
    half* pnh = scratch<half>("dc.pnh", pairChunk * Cz);
    bool useFold = false;
#if LF_EF2_DENOISER_PAIR16 >= 2
    struct PairBiasFold {
      const float *key0 = nullptr, *sc0 = nullptr, *off0 = nullptr;
      int nb = 0, Cz = 0, heads = 0;
      half* wAllH = nullptr;
      float* bAllF = nullptr;
      bool ok = false;
      bool hooked = false;
    };
    static LF_TLS PairBiasFold pf;
    if (!pf.hooked) {
      FORGET_HOOKS.push_back([] { pf.key0 = pf.sc0 = pf.off0 = nullptr; pf.wAllH = nullptr; pf.bAllF = nullptr; pf.ok = false; });
      pf.hooked = true;
    }
    BiasPtrs16 dsts{};
    if (d.flashBias && d.heads == 16 && d.tokenBlocks > 0 && d.tokenBlocks <= 16 && (Cz & 7) == 0) {
      const float* k0 = F("diffusion/tokenBlocks/0/attention/pairBiasWeights");
      const float* s0 = F("diffusion/tokenBlocks/0/attention/pairNormScale");
      const float* o0 = F("diffusion/tokenBlocks/0/attention/pairNormOffset");
      if (pf.key0 != k0 || pf.sc0 != s0 || pf.off0 != o0 || pf.nb != d.tokenBlocks || pf.Cz != Cz || pf.heads != d.heads) {
        pf.key0 = k0; pf.sc0 = s0; pf.off0 = o0; pf.nb = d.tokenBlocks; pf.Cz = Cz; pf.heads = d.heads;
        pf.ok = false;
        const int totCols = d.tokenBlocks * d.heads;
        std::vector<float> sc(Cz), off(Cz), w((size_t)Cz * d.heads);
        std::vector<half> hW((size_t)Cz * totCols);
        std::vector<float> hB(totCols);
        bool finiteOk = true;
        for (int b = 0; b < d.tokenBlocks && finiteOk; ++b) {
          std::string B = "diffusion/tokenBlocks/" + std::to_string(b) + "/attention/";
          CK(cudaMemcpyAsync(sc.data(), F(B + "pairNormScale"), (size_t)Cz * 4, cudaMemcpyDeviceToHost, STREAM));
          CK(cudaMemcpyAsync(off.data(), F(B + "pairNormOffset"), (size_t)Cz * 4, cudaMemcpyDeviceToHost, STREAM));
          CK(cudaMemcpyAsync(w.data(), F(B + "pairBiasWeights"), (size_t)Cz * d.heads * 4, cudaMemcpyDeviceToHost, STREAM));
          CK(cudaStreamSynchronize(STREAM));
          for (int h = 0; h < d.heads; ++h) {
            double bsum = 0.0;
            for (int c = 0; c < Cz; ++c) {
              double wc = (double)w[(size_t)c * d.heads + h];
              double fw = (double)sc[c] * wc;
              if (!std::isfinite(fw) || fabs(fw) > 65000.0) { finiteOk = false; break; }
              hW[(size_t)c * totCols + b * d.heads + h] = __float2half((float)fw);
              bsum += (double)off[c] * wc;
            }
            if (!finiteOk || !std::isfinite(bsum)) { finiteOk = false; break; }
            hB[b * d.heads + h] = (float)bsum;
          }
        }
        if (finiteOk) {
          pf.wAllH = wpool<half>((size_t)Cz * totCols);
          pf.bAllF = reinterpret_cast<float*>(wpool<half>((size_t)totCols * 2));
          CK(cudaMemcpyAsync(pf.wAllH, hW.data(), (size_t)Cz * totCols * 2, cudaMemcpyHostToDevice, STREAM));
          CK(cudaMemcpyAsync(pf.bAllF, hB.data(), (size_t)totCols * 4, cudaMemcpyHostToDevice, STREAM));
          pf.ok = true;
        }
      }
      if (pf.ok) {
        for (int b = 0; b < d.tokenBlocks; ++b) dsts.p[b] = (half*)d.biases[b];
        useFold = true;
      }
    }
    float* pbAll = useFold ? scratch<float>("dc.pbAll", pairChunk * d.tokenBlocks * d.heads) : nullptr;
#endif
    float* pb = useFold ? nullptr : scratch<float>("dc.pbRows", pairChunk * d.heads);
    for (size_t p0 = pBeg; p0 < pEnd; p0 += pairChunk) {
      size_t n = std::min(pairChunk, pEnd - p0);
      if (Cz == 256) {
        joinPairRelNorm256HK<<<(unsigned)((n + 7) / 8), 256, 0, STREAM>>>(
            zTrunk, relIdx(), joinedH, F("diffusion/zInputNorm/scale"), F("diffusion/zInputNorm/offset"), p0, n, T, EF2_Z16);
      } else {
        joinPairRelK<<<blocks(n * 2 * Cz), 256, 0, STREAM>>>(zTrunk, relIdx(), joinedF, p0, n, T, Cz, EF2_Z16);
        layerNorm<half>(joinedF, joinedH, n, 2 * Cz, F("diffusion/zInputNorm/scale"), F("diffusion/zInputNorm/offset"));
      }
      gemmHPre(joinedH, Fh("diffusion/zProjection"), rows, n, 2 * Cz, Cz);
      for (int l = 0; l < 2; ++l) {
        std::string B = "diffusion/zTransitions/" + std::to_string(l) + "/";
        int Hd = (int)dimOf("f/" + B + "aProjection", 1);
        if (upsw90::useF16((int)n, Cz, Hd)) {
          std::string ab = concatColumns("f/" + B + "abProj~", Cz, {{"f/" + B + "aProjection", Hd, false},
                                                                    {"f/" + B + "bProjection", Hd, false}});
          const half* wUp = upsw90::packUpW16(Wh(ab), Cz, Hd);
          half* gh = scratch<half>("dtr.gh", pairChunk * Hd);
          layerNorm<half>(rows, pnh, n, Cz, F(B + "norm/scale"), F(B + "norm/offset"));
          upsw90::runF16(pnh, wUp, gh, (int)n, Cz, Hd);
          gemmHPre(gh, Fh(B + "outProjection"), rows, n, Hd, Cz, 1.f);
        } else {
          transitionLayer(rows, n, Cz, B);
        }
      }
#if LF_EF2_DENOISER_PAIR16 >= 2
      if (useFold) {
        layerNorm<half>(rows, pnh, n, Cz, nullptr, nullptr);
        gemmHPre(pnh, pf.wAllH, pbAll, n, Cz, d.tokenBlocks * d.heads);
        pairFlashBiasAll16K<<<(unsigned)((n + 31) / 32), 256, 0, STREAM>>>(
            pbAll, pf.bAllF, dsts, d.tokenBlocks, p0, n, T, d.stride, shardedQ ? EF2_QLO : 0, biasRows);
      } else
#endif
      for (int b = 0; b < d.tokenBlocks; ++b) {
        std::string B = "diffusion/tokenBlocks/" + std::to_string(b) + "/attention/";
        layerNorm<half>(rows, pnh, n, Cz, F(B + "pairNormScale"), F(B + "pairNormOffset"));
        gemmHPre(pnh, Fh(B + "pairBiasWeights"), pb, n, Cz, d.heads);
        if (d.flashBias) {
#if LF_EF2_BIAS_TILE
          if (d.heads == 16 && T >= 32) pairFlashBias16K<<<(unsigned)((n + 31) / 32), 256, 0, STREAM>>>(
              pb, (half*)d.biases[b], p0, n, T, d.stride, shardedQ ? EF2_QLO : 0, biasRows);
          else
#endif
          pairRowsToFlashBiasK<<<blocks(n * d.heads), 256, 0, STREAM>>>(pb, (half*)d.biases[b], p0, n, T, d.heads, d.stride,
                                                                    shardedQ ? EF2_QLO : 0, biasRows);
        } else if (d.biasHalf) pairRowsToHeadsK<half><<<blocks(n * d.heads), 256, 0, STREAM>>>(pb, (half*)d.biases[b], p0, n, P, d.heads);
        else pairRowsToHeadsK<float><<<blocks(n * d.heads), 256, 0, STREAM>>>(pb, (float*)d.biases[b], p0, n, P, d.heads);
      }
    }
    if (tightPair) {
      releaseScratch({ "dc.joined", "dc.joinedh", "dc.rows", "dc.pnh", "dc.pbAll", "dc.pbRows", "dtr." });
    } else if ((size_t)P * Cz * 4 > ((size_t)128 << 20)) {
      releaseScratch();
    } else {
      releaseScratchStream({ "dc.joined", "dc.joinedh", "dc.rows", "dc.pnh", "dc.pbAll", "dc.pbRows", "dtr." });
    }
  } else
#endif
  if (shardedQ || !roomFor(P * Cz * 4 + P * d.heads * 4 + biasBytes)) {
#if LF_EF2_DENOISER_PAIR16
    float* joined = scratch<float>("dc.joined", chunk * 2 * Cz);
#endif
    if (check) { fprintf(stderr, "the oracle check wants the whole conditioning pair\n"); lfExit(1); }
    for (int b = 0; b < d.tokenBlocks; ++b) {
      if (d.flashBias) {
        half* h = dallocT<half>((size_t)d.heads * biasRows * d.stride);
        CK(cudaMemsetAsync(h, 0, (size_t)d.heads * biasRows * d.stride * 2, STREAM));
        d.biases.push_back(h);
      } else if (d.biasHalf) d.biases.push_back(dallocT<half>(P * d.heads));
      else d.biases.push_back(dalloc(P * d.heads));
    }
    float* rows = scratch<float>("dc.rows", chunk * Cz);
    float* pn = scratch<float>("dc.pn", chunk * Cz); float* pb = scratch<float>("dc.pbRows", chunk * d.heads);
    const size_t pBeg = shardedQ ? (size_t)EF2_QLO * T : 0, pEnd = shardedQ ? (size_t)(EF2_QLO + EF2_QROWS) * T : P;
    for (size_t p0 = pBeg; p0 < pEnd; p0 += chunk) {
      size_t n = std::min(chunk, pEnd - p0);
      if (Cz == 256) {
        joinPairRelNorm256K<<<(unsigned)((n + 7) / 8), 256, 0, STREAM>>>(
            zTrunk, relIdx(), joined, F("diffusion/zInputNorm/scale"), F("diffusion/zInputNorm/offset"), p0, n, T, EF2_Z16);
      } else {
        joinPairRelK<<<blocks(n * 2 * Cz), 256, 0, STREAM>>>(zTrunk, relIdx(), joined, p0, n, T, Cz, EF2_Z16);
        layerNorm(joined, joined, n, 2 * Cz, F("diffusion/zInputNorm/scale"), F("diffusion/zInputNorm/offset"));
      }
      gemm(joined, F("diffusion/zProjection"), rows, n, 2 * Cz, Cz);
      for (int l = 0; l < 2; ++l) transitionLayer(rows, n, Cz, "diffusion/zTransitions/" + std::to_string(l) + "/");
      for (int b = 0; b < d.tokenBlocks; ++b) {
        std::string B = "diffusion/tokenBlocks/" + std::to_string(b) + "/attention/";
        layerNorm(rows, pn, n, Cz, F(B + "pairNormScale"), F(B + "pairNormOffset"));
        gemm(pn, F(B + "pairBiasWeights"), pb, n, Cz, d.heads);
        if (d.flashBias) {
#if LF_EF2_BIAS_TILE
          if (d.heads == 16 && T >= 32) pairFlashBias16K<<<(unsigned)((n + 31) / 32), 256, 0, STREAM>>>(
              pb, (half*)d.biases[b], p0, n, T, d.stride, shardedQ ? EF2_QLO : 0, biasRows);
          else
#endif
          pairRowsToFlashBiasK<<<blocks(n * d.heads), 256, 0, STREAM>>>(pb, (half*)d.biases[b], p0, n, T, d.heads, d.stride,
                                                                    shardedQ ? EF2_QLO : 0, biasRows);
        } else if (d.biasHalf) pairRowsToHeadsK<half><<<blocks(n * d.heads), 256, 0, STREAM>>>(pb, (half*)d.biases[b], p0, n, P, d.heads);
        else pairRowsToHeadsK<float><<<blocks(n * d.heads), 256, 0, STREAM>>>(pb, (float*)d.biases[b], p0, n, P, d.heads);
      }
    }
    releaseScratch({ "dc.joined", "dc.rows", "dc.pn", "dc.pbRows", "dtr." });
  } else {
#if LF_EF2_DENOISER_PAIR16
  float* joined = scratch<float>("dc.joined", chunk * 2 * Cz);
#endif
  float* pair = scratch<float>("dc.pair", P * Cz);
  for (size_t p0 = 0; p0 < P; p0 += chunk) {
    size_t n = std::min(chunk, P - p0);
    if (Cz == 256) {
      joinPairRelNorm256K<<<(unsigned)((n + 7) / 8), 256, 0, STREAM>>>(
          zTrunk, relIdx(), joined, F("diffusion/zInputNorm/scale"), F("diffusion/zInputNorm/offset"), p0, n, T, EF2_Z16);
    } else {
      joinPairRelK<<<blocks(n * 2 * Cz), 256, 0, STREAM>>>(zTrunk, relIdx(), joined, p0, n, T, Cz, EF2_Z16);
      layerNorm(joined, joined, n, 2 * Cz, F("diffusion/zInputNorm/scale"), F("diffusion/zInputNorm/offset"));
    }
    gemm(joined, F("diffusion/zProjection"), pair + p0 * Cz, n, 2 * Cz, Cz);
  }
  for (int l = 0; l < 2; ++l) transitionLayer(pair, P, Cz, "diffusion/zTransitions/" + std::to_string(l) + "/");
  if (check) checkOracle("diffusion conditioning pair", pair, P * Cz, "o/cond/pair");
  float* pn = scratch<float>("dc.pn", chunk * Cz); float* pb = scratch<float>("dc.pb", P * d.heads);
  for (int b = 0; b < d.tokenBlocks; ++b) {
    std::string B = "diffusion/tokenBlocks/" + std::to_string(b) + "/attention/";
    for (size_t p0 = 0; p0 < P; p0 += chunk) {
      size_t n = std::min(chunk, P - p0);
      layerNorm(pair + p0 * Cz, pn, n, Cz, F(B + "pairNormScale"), F(B + "pairNormOffset"));
      gemm(pn, F(B + "pairBiasWeights"), pb + p0 * d.heads, n, Cz, d.heads);
    }
    void* bias;
    if (d.flashBias) {
      half* h = dallocT<half>((size_t)d.heads * T * d.stride);
      CK(cudaMemsetAsync(h, 0, (size_t)d.heads * T * d.stride * 2, STREAM));
#if LF_EF2_BIAS_TILE
      if (d.heads == 16 && T >= 32) pairFlashBias16K<<<(unsigned)((P + 31) / 32), 256, 0, STREAM>>>(pb, h, 0, P, T, d.stride, 0, T);
      else
#endif
      pairToFlashBiasK<<<blocks(P * d.heads), 256, 0, STREAM>>>(pb, h, T, d.heads, d.stride);
      bias = h;
    } else if (d.biasHalf) { half* h = dallocT<half>(P * d.heads); pairToHeadsK<<<blocks(P * d.heads), 256, 0, STREAM>>>(pb, h, P, d.heads); bias = h; }
    else { float* f = dalloc(P * d.heads); pairToHeadsK<<<blocks(P * d.heads), 256, 0, STREAM>>>(pb, f, P, d.heads); bias = f; }
    d.biases.push_back(bias);
  }
  if ((size_t)P * Cz * 4 > ((size_t)128 << 20)) releaseScratch();     // the joined and projected pairs (a large input)
  }
  d.atoms = prepareAtoms(A, "diffusionAtomEncoder");
  int Ct = d.Ct, nb = d.tokenBlocks, Ca = d.atoms.ctx.C, ab = d.atomBlocks;
  {
    struct Restore { bool was = GEMM16; ~Restore() { GEMM16 = was; } } restore;
    GEMM16 = FAST;
    d.sBase = dalloc((size_t)T * d.Ct);
    size_t acVec = (Ca & 3) == 0 ? (size_t)A * (Ca >> 2) : (size_t)A * Ca;
    size_t modStride = (size_t)A * 6 * Ca;
    d.modHalf = GEMM16 && Ca == 128;
    d.encMod = dalloc(d.modHalf ? (ab * modStride + 1) / 2 : ab * modStride);
    d.decMod = dalloc(d.modHalf ? (ab * modStride + 1) / 2 : ab * modStride);
    if (GEMM16) {
      float* sn = scratch<float>("dc.sn", (size_t)T * d.Si);
      layerNorm(sInputs, sn, T, d.Si, F("diffusion/sInputNorm/scale"), F("diffusion/sInputNorm/offset"));
      gemm(sn, F("diffusion/sProjection"), d.sBase, T, d.Si, d.Ct);
      half* sch = scratch<half>("atom.siluh", (size_t)A * Ca);
      siluK<half><<<blocks(acVec), 256, 0, STREAM>>>(d.atoms.c0, sch, (size_t)A * Ca);
      for (int b = 0; b < ab; ++b) {
        if (d.modHalf) {
          ltGemm(sch, Fh("diffusionAtomEncoder/blocks/" + std::to_string(b) + "/adaln"), reinterpret_cast<half*>(d.encMod) + b * modStride, true, A, Ca, 6 * Ca, nullptr, false, 0.f);
          ltGemm(sch, Fh("diffusionAtomDecoder/blocks/" + std::to_string(b) + "/adaln"), reinterpret_cast<half*>(d.decMod) + b * modStride, true, A, Ca, 6 * Ca, nullptr, false, 0.f);
        } else {
          gemmHPre(sch, Fh("diffusionAtomEncoder/blocks/" + std::to_string(b) + "/adaln"), d.encMod + b * modStride, A, Ca, 6 * Ca);
          gemmHPre(sch, Fh("diffusionAtomDecoder/blocks/" + std::to_string(b) + "/adaln"), d.decMod + b * modStride, A, Ca, 6 * Ca);
        }
        for (const char* pfx : {"diffusionAtomEncoder/blocks/", "diffusionAtomDecoder/blocks/"}) {
          std::string B = std::string(pfx) + std::to_string(b) + "/";
          Wh(concatColumns("f/" + B + "qkvg~", Ca, {{"f/" + B + "qkv", 3 * Ca, false}, {"f/" + B + "attnGate", Ca, false}}));
        }
      }
      for (int l = 0; l < 2; ++l) {
        std::string B = "diffusion/sTransitions/" + std::to_string(l) + "/";
        int Hd = (int)dimOf("f/" + B + "aProjection", 1);
        Wh(concatColumns("f/" + B + "abProj~", Ct, {{"f/" + B + "aProjection", Hd, false}, {"f/" + B + "bProjection", Hd, false}}));
      }
      if (d.flashBias) {
        for (int b = 0; b < nb; ++b) {
          std::string B = "diffusion/tokenBlocks/" + std::to_string(b) + "/attention/";
          Wh(concatColumns("f/" + B + "qkvg~", Ct, {{"f/" + B + "queryWeights", Ct, false},
                                                    {"f/" + B + "kvWeights", 2 * Ct, false},
                                                    {"f/" + B + "gateWeights", Ct, false}}));
        }
      }
    } else {
      float* sn = scratch<float>("dc.sn", (size_t)T * d.Si);
      layerNorm(sInputs, sn, T, d.Si, F("diffusion/sInputNorm/scale"), F("diffusion/sInputNorm/offset"));
      gemm(sn, F("diffusion/sProjection"), d.sBase, T, d.Si, d.Ct);
      float* sc = scratch<float>("atom.silu", (size_t)A * Ca);
      siluK<float><<<blocks(acVec), 256, 0, STREAM>>>(d.atoms.c0, sc, (size_t)A * Ca);
      for (int b = 0; b < ab; ++b) {
        gemm(sc, F("diffusionAtomEncoder/blocks/" + std::to_string(b) + "/adaln"), d.encMod + b * modStride, A, Ca, 6 * Ca);
        gemm(sc, F("diffusionAtomDecoder/blocks/" + std::to_string(b) + "/adaln"), d.decMod + b * modStride, A, Ca, 6 * Ca);
      }
    }
  }
  d.entries = 6 * nb;
  d.single = dalloc((size_t)T * Ct);
  // denoiseAtLevel sets GEMM16 = FAST for every step. Allocate only the layout
  // that singleProjections will use. The sampler shares it across all samples.
  const bool folded = FAST && Ct == 768;
  // gHalf writes and reads halves. Keep one full float stride even at T=1:
  // adaLN forms its entry pointers in floats before converting the offsets.
  const bool packedG = folded && d.flashBias && T >= 2;
  d.G = dalloc((size_t)T * d.entries * Ct / (packedG ? 2 : 1));
  if (!folded) {
    d.snScaled = dalloc((size_t)2 * nb * T * Ct);
    d.scales = dalloc((size_t)2 * nb * Ct);
    std::vector<const void*> w(d.entries), x(d.entries), y(d.entries);
    for (int b = 0; b < nb; ++b) {
      std::string B = "diffusion/tokenBlocks/" + std::to_string(b) + "/";
      const char* part[2] = {"attention/", "transition/"};
      for (int k = 0; k < 2; ++k) {
        std::string P = B + part[k];
        CK(cudaMemcpyAsync(d.scales + (size_t)(2 * b + k) * Ct, F(P + "adaln/singleScale"), Ct * 4, cudaMemcpyDeviceToDevice, STREAM));
        const float* in = d.snScaled + (size_t)(2 * b + k) * T * Ct;
        w[4 * b + 2 * k] = F(P + "adaln/gateWeights"); x[4 * b + 2 * k] = in;
        w[4 * b + 2 * k + 1] = F(P + "adaln/shiftWeights"); x[4 * b + 2 * k + 1] = in;
        w[4 * nb + 2 * b + k] = F(P + "outGateWeights"); x[4 * nb + 2 * b + k] = d.single;
      }
    }
    for (int e = 0; e < d.entries; ++e) y[e] = d.G + (size_t)e * Ct;
    std::vector<const void*> all(w); all.insert(all.end(), x.begin(), x.end()); all.insert(all.end(), y.begin(), y.end());
    d.ptrs = (const void**)upload((const uintptr_t*)all.data(), all.size());
  } else {
    d.snScaledH = dallocT<half>((size_t)3 * T * Ct);
    static half *cachedWAda = nullptr, *cachedWOut = nullptr;
    static const bool hook = (FORGET_HOOKS.push_back([] { cachedWAda = cachedWOut = nullptr; }), true);
    (void)hook;
    if (!cachedWAda) {
      half* wa = wpool<half>((size_t)Ct * 4 * nb * Ct);
      half* wo = wpool<half>((size_t)Ct * 2 * nb * Ct);
      std::vector<const void*> hp(10 * nb);
      for (int b = 0; b < nb; ++b) {
        std::string B = "diffusion/tokenBlocks/" + std::to_string(b) + "/";
        const char* part[2] = {"attention/", "transition/"};
        for (int k = 0; k < 2; ++k) {
          std::string P = B + part[k];
          int m = 4 * b + 2 * k;
          hp[m] = Fh(P + "adaln/gateWeights");
          hp[m + 1] = Fh(P + "adaln/shiftWeights");
          hp[4 * nb + m] = hp[4 * nb + m + 1] = F(P + "adaln/singleScale");
          hp[8 * nb + 2 * b + k] = Fh(P + "outGateWeights");
        }
      }
      const void** dhp = (const void**)upload((const uintptr_t*)hp.data(), hp.size());
      buildAdaOutWeightsK<<<256, 256, 0, STREAM>>>(dhp, wa, wo, Ct, nb);
      CK(cudaFreeAsync(dhp, STREAM));
      cachedWAda = wa; cachedWOut = wo;   // publish the complete pair together
    }
    d.wAda = cachedWAda;
    d.wOut = cachedWOut;
    // Every sampler runs its first step eagerly, creating the plans for its actual row counts.
    // Keep the weight loads here so the sampler sees the same available memory. The two QKVG
    // concatenations were already prepared above. Dummy GEMMs read unwritten inputs and the
    // atom shapes used the same buffer for their input and output.
    for (const char* name : {"diffusion/singleToToken", "diffusion/tokenBlocks/0/transition/swishWeights",
                             "diffusion/tokenBlocks/0/transition/outWeights", "diffusion/sTransitions/0/outProjection",
                             "diffusionAtomDecoder/tokenToAtom", "diffusionAtomEncoder/blocks/0/attnOut",
                             "diffusionAtomEncoder/blocks/0/ffnUp", "diffusionAtomEncoder/blocks/0/ffnDown"})
      (void)Fh(name);
  }
  d.level = dalloc(4);
  CK(cudaStreamSynchronize(STREAM));
  return d;
}
#else
;
#endif

// single [T, Ct] at noise level t
LF_ONCE_EF2H void conditioningSingle(const Denoiser& d, float* single)
#if LF_BODY_EF2H
{
  int T = d.T, Ct = d.Ct;
  int nf = (int)M.len("f/diffusion/fourier/weights");
  float* noise = scratch<float>("dc.noise", Ct);
  if (nf <= 1024 && Ct == 768) {
    noiseEmbed768K<<<96, 128, 0, STREAM>>>(
        F("diffusion/fourier/weights"), F("diffusion/fourier/offsets"), d.level,
        F("diffusion/noiseNorm/scale"), F("diffusion/noiseNorm/offset"),
        F("diffusion/noiseProjection"), noise, nf);
  } else if (nf <= 1024) {
    noiseEmbedK<<<(unsigned)((Ct + 63) / 64), 64, 0, STREAM>>>(
        F("diffusion/fourier/weights"), F("diffusion/fourier/offsets"), d.level,
        F("diffusion/noiseNorm/scale"), F("diffusion/noiseNorm/offset"),
        F("diffusion/noiseProjection"), noise, nf, Ct);
  } else {
    float* four = scratch<float>("dc.fourier", nf);
    fourierK<<<blocks(nf), 256, 0, STREAM>>>(F("diffusion/fourier/weights"), F("diffusion/fourier/offsets"), d.level, four, nf);
    layerNorm(four, four, 1, nf, F("diffusion/noiseNorm/scale"), F("diffusion/noiseNorm/offset"));
    gemm(four, F("diffusion/noiseProjection"), noise, 1, nf, Ct);
  }
  addRowK<<<blocks((Ct & 3) == 0 ? (size_t)T * (Ct >> 2) : (size_t)T * Ct), 256, 0, STREAM>>>(single, noise, T, Ct, d.sBase);
  for (int l = 0; l < 2; ++l) transitionLayer(single, T, Ct, "diffusion/sTransitions/" + std::to_string(l) + "/");
}
#else
;
#endif

// G f16: the step's projections written f16 by their GEMMs (half the 113 MB a step they were at 512 tokens) and read so by the fast
// path's adaptive LayerNorm and gate - where that path is the one the token blocks take
inline bool gHalf(const Denoiser& d) { return GEMM16 && d.Ct == 768 && d.wAda && d.wOut && d.flashBias; }
// the single's projections for every token block, one batched GEMM. (f16 under --fp8 too, as every GEMM of this denoiser: WARP's e4m3
// gate, widening and down projections took 0 - 60 ms off a five-sample H100 fold and moved the samples 2 - 3 A from --f32's at 400
// tokens, where f16's are 0.1 - 0.5 away)
LF_ONCE_EF2H void singleProjections(const Denoiser& d)
#if LF_BODY_EF2H
{
  int T = d.T, C = d.Ct, n = 2 * d.tokenBlocks;
  const float one = 1.f, zero = 0.f;
  if (GEMM16 && C == 768 && d.wAda && d.wOut) {
    singlePrep3HK<<<(unsigned)((T + 7) / 8), 256, 0, STREAM>>>(
        d.single, F("diffusion/stepNorm/scale"), F("diffusion/stepNorm/offset"), d.snScaledH, T);
    if (gHalf(d)) {
      half* gh = reinterpret_cast<half*>(d.G);
#if defined(LF_EF2_MAIN_TU) && (LF_EF2_DN8 & 4)
      if (ef2dn8Host::HI && C == 768 && !ef2Dn8Sharded(d.T)) {
        ef2dn8Host::runSingle(d.snScaledH, d.wAda, d.wOut, gh, T, C, n, d.entries * C);
      } else {
        ef2dn8Host::PASS_OK = false;
#endif
      ltGemm(d.snScaledH, d.wAda, gh, true, T, C, 2 * n * C, nullptr, false, 0.f, C, d.entries * C);
      ltGemm(d.snScaledH + (size_t)2 * T * C, d.wOut, gh + (size_t)2 * n * C, true, T, C, n * C, nullptr, false, 0.f, C, d.entries * C);
#if defined(LF_EF2_MAIN_TU) && (LF_EF2_DN8 & 4)
      }
#endif
      return;
    }
    gemmHPre(d.snScaledH, d.wAda, d.G, T, C, 2 * n * C, 0.f, 1.f, C, d.entries * C);
    gemmHPre(d.snScaledH + (size_t)2 * T * C, d.wOut, d.G + (size_t)2 * n * C, T, C, n * C, 0.f, 1.f, C, d.entries * C);
    return;
  }
  float* sn = scratch<float>("dn.sn0", (size_t)T * C);
  layerNorm(d.single, sn, T, C, nullptr, nullptr);
  scaleCopiesK<<<blocks((C & 3) == 0 ? (size_t)n * T * (C >> 2) : (size_t)n * T * C), 256, 0, STREAM>>>(sn, d.scales, d.snScaled, T, C, n);
  cublasComputeType_t ct = GEMM16 ? CUBLAS_COMPUTE_32F_FAST_16F : FAST ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  CB(cublasGemmBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, T, C, &one, d.ptrs, CUDA_R_32F, C, d.ptrs + d.entries,
                         CUDA_R_32F, C, &zero, (void* const*)(d.ptrs + 2 * d.entries), CUDA_R_32F, d.entries * C,
                         d.entries, ct, FAST ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
}
#else
;
#endif
// The five samples use the same conditioning row. Keep their activations in registers
// and their six warp sums separate, with one block-wide wait for all five reductions.
#ifndef LF_EF2_ADALN5
#define LF_EF2_ADALN5 0      // (off: 2 - 5% slower below 200 tokens on an H100 and B200, level above)
#endif
#ifndef LF_EF2_ADALN_TWOPASS
#define LF_EF2_ADALN_TWOPASS 0  // off by default: register-resident two-pass variance + __fmul_rn; stages paired multi-seed check separately
#endif
template <bool HAS_O, bool GH = false, bool TANH = false, bool OH = false, int NS = 1>
__global__ void __launch_bounds__(192, NS == 1 ? 8 : 4)
adaLNHalf768K(float* __restrict__ a, const float* __restrict__ g, const float* __restrict__ gb,
              const float* __restrict__ sh, half* __restrict__ out, int ld,
              const float* __restrict__ o = nullptr, const float* __restrict__ og = nullptr,
              const float* __restrict__ ogb = nullptr, int T0 = 0)
#if LF_OWN2(0, 7)
{
#if LF_EF2_ADALN_TWOPASS
  __shared__ float warpSum[NS][6];
  __shared__ float warpVar[NS][6];
#else
  __shared__ float2 warpStat[NS][6];
#endif
  const size_t first = blockIdx.x;
  const size_t grow = (NS == 1 && T0) ? first % (size_t)T0 : first;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float4 updateGate;
  if constexpr (HAS_O) {
    const float4 og4 = gLoad4<GH>(og, grow, ld, tid);
    const float4 ogb4 = __ldg(reinterpret_cast<const float4*>(ogb) + tid);
    auto sg = [](float v) {
      if constexpr (TANH) { return sigmH(v); } else { return 1.f / (1.f + expf(-v)); }
    };
    updateGate = make_float4(sg(og4.x + ogb4.x), sg(og4.y + ogb4.y), sg(og4.z + ogb4.z), sg(og4.w + ogb4.w));
  }
  float4 x[NS];
  #pragma unroll
  for (int k = 0; k < NS; ++k) {
    const size_t row = first + (size_t)k * T0;
    float4* xr = reinterpret_cast<float4*>(a + row * 768) + tid;
    float4 x4 = *xr;
    if constexpr (HAS_O) {
      const float4 o4 = OH ? gLoad4<true>(o, row, 768, tid) : __ldg(reinterpret_cast<const float4*>(o + row * 768) + tid);
      x4.x = __fadd_rn(x4.x, __fmul_rn(o4.x, updateGate.x));
      x4.y = __fadd_rn(x4.y, __fmul_rn(o4.y, updateGate.y));
      x4.z = __fadd_rn(x4.z, __fmul_rn(o4.z, updateGate.z));
      x4.w = __fadd_rn(x4.w, __fmul_rn(o4.w, updateGate.w));
      *xr = x4;
    }
    x[k] = x4;
    float s = (x4.x + x4.y) + (x4.z + x4.w);
#if LF_EF2_ADALN_TWOPASS
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(~0u, s, off);
    if (lane == 0) warpSum[k][warp] = s;
#else
    float s2 = (x4.x * x4.x + x4.y * x4.y) + (x4.z * x4.z + x4.w * x4.w);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor_sync(~0u, s, off);
      s2 += __shfl_xor_sync(~0u, s2, off);
    }
    if (lane == 0) warpStat[k][warp] = make_float2(s, s2);
#endif
  }
  const float4 g4 = gLoad4<GH>(g, grow, ld, tid);
  const float4 gb4 = __ldg(reinterpret_cast<const float4*>(gb) + tid);
  const float4 sh4 = gLoad4<GH>(sh, grow, ld, tid);
  // Keep the denominator for the original division on the non-tanh path.
  auto gate = [](float v) {
    if constexpr (TANH) { return sigmH(v); } else { return 1.f + expf(-v); }
  };
  const float4 scale = make_float4(gate(g4.x + gb4.x), gate(g4.y + gb4.y), gate(g4.z + gb4.z), gate(g4.w + gb4.w));
  __syncthreads();
#if LF_EF2_ADALN_TWOPASS
  #pragma unroll
  for (int k = 0; k < NS; ++k) {
    const float* ws = warpSum[k];
    const float mean = __fmul_rn((ws[0] + ws[1]) + (ws[2] + ws[3]) + (ws[4] + ws[5]), 1.f / 768.f);
    float4 d = x[k];
    d.x -= mean;
    d.y -= mean;
    d.z -= mean;
    d.w -= mean;
    x[k] = d;
    float qd = (d.x * d.x + d.y * d.y) + (d.z * d.z + d.w * d.w);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) qd += __shfl_xor_sync(~0u, qd, off);
    if (lane == 0) warpVar[k][warp] = qd;
  }
  __syncthreads();
  #pragma unroll
  for (int k = 0; k < NS; ++k) {
    const float* wv = warpVar[k];
    const float var = __fmul_rn((wv[0] + wv[1]) + (wv[2] + wv[3]) + (wv[4] + wv[5]), 1.f / 768.f);
    // isfinite(var) subsumes mean: NaN/Inf mean produces NaN/+Inf d and var.
    const float inv = isfinite(var) ? rsqrtf(var + 1e-5f) : __int_as_float(0x7fc00000);
    auto norm = [&](float d, float f, float shift) {
      const float n = d * inv;
      return __fadd_rn(TANH ? n * f : n / f, shift);
    };
    const float4 d4 = x[k];
    const __half2 h0 = __floats2half2_rn(norm(d4.x, scale.x, sh4.x), norm(d4.y, scale.y, sh4.y));
    const __half2 h1 = __floats2half2_rn(norm(d4.z, scale.z, sh4.z), norm(d4.w, scale.w, sh4.w));
    const size_t row = first + (size_t)k * T0;
    reinterpret_cast<uint2*>(out + row * 768)[tid] =
        make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
  }
#else
  #pragma unroll
  for (int k = 0; k < NS; ++k) {
    const float2* w = warpStat[k];
    const float mean = ((w[0].x + w[1].x) + (w[2].x + w[3].x) + (w[4].x + w[5].x)) * (1.f / 768.f);
    const float var = fmaxf(((w[0].y + w[1].y) + (w[2].y + w[3].y) + (w[4].y + w[5].y)) * (1.f / 768.f) - mean * mean, 0.f);
    const float inv = rsqrtf(var + 1e-5f);
    auto norm = [&](float v, float f, float shift) {
      const float n = (v - mean) * inv;
      return __fadd_rn(TANH ? n * f : n / f, shift);
    };
    const float4 x4 = x[k];
    const __half2 h0 = __floats2half2_rn(norm(x4.x, scale.x, sh4.x), norm(x4.y, scale.y, sh4.y));
    const __half2 h1 = __floats2half2_rn(norm(x4.z, scale.z, sh4.z), norm(x4.w, scale.w, sh4.w));
    const size_t row = first + (size_t)k * T0;
    reinterpret_cast<uint2*>(out + row * 768)[tid] =
        make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
  }
#endif
}
#else
;
#endif
// adaLN: sigmoid(LN(s; scale) @ gate + gateBias) * LN(a) + LN(s; scale) @ shift, the projections from G
template <class TY = float>
inline void adaLN(const Denoiser& d, float* a, TY* out, int e, const std::string& B,
                  const float* o = nullptr, const float* og = nullptr, const float* ogb = nullptr, bool oHalf = false,
                  int S = 1) {
  int T1 = d.T, T = S * T1, T0 = S > 1 ? T1 : 0, C = d.Ct, ld = d.entries * C;
  if constexpr (std::is_same_v<TY, half>) {
    if (C == 768) {
      // (G f16 - gHalf: an entry is C halves, so the f32-typed pointers sit at half the byte offset)
      if (gHalf(d)) {
        auto hp = [&](const float* q) { return reinterpret_cast<const float*>(reinterpret_cast<const half*>(d.G) + (q - d.G)); };
        const float *gate = hp(d.G + (size_t)e * C), *bias = F(B + "gateBias"), *shift = hp(d.G + (size_t)(e + 1) * C);
        if (LF_EF2_ADALN5 && S == 5 && T1 >= 384 && (!o || oHalf)) {   // (a fifth of the blocks: 3 - 4% slower on a B200 below 200 tokens)
          if (o) adaLNHalf768K<true, true, true, true, 5><<<(unsigned)T1, 192, 0, STREAM>>>(a, gate, bias, shift, out, ld, o, hp(og), ogb, T1);
          else adaLNHalf768K<false, true, true, false, 5><<<(unsigned)T1, 192, 0, STREAM>>>(a, gate, bias, shift, out, ld, nullptr, nullptr, nullptr, T1);
        } else if (o && oHalf) adaLNHalf768K<true, true, true, true><<<(unsigned)T, 192, 0, STREAM>>>(a, gate, bias, shift, out, ld, o, hp(og), ogb, T0);
        else if (o) adaLNHalf768K<true, true, true><<<(unsigned)T, 192, 0, STREAM>>>(a, gate, bias, shift, out, ld, o, hp(og), ogb, T0);
        else adaLNHalf768K<false, true, true><<<(unsigned)T, 192, 0, STREAM>>>(a, gate, bias, shift, out, ld, nullptr, nullptr, nullptr, T0);
        return;
      }
      if (o)
        adaLNHalf768K<true><<<(unsigned)T, 192, 0, STREAM>>>(a, d.G + (size_t)e * C, F(B + "gateBias"), d.G + (size_t)(e + 1) * C,
                                                             out, ld, o, og, ogb, T0);
      else
        adaLNHalf768K<false><<<(unsigned)T, 192, 0, STREAM>>>(a, d.G + (size_t)e * C, F(B + "gateBias"), d.G + (size_t)(e + 1) * C,
                                                              out, ld, nullptr, nullptr, nullptr, T0);
      return;
    }
  }
  adaLNK<TY><<<(unsigned)T, 256, 0, STREAM>>>(a, d.G + (size_t)e * C, F(B + "gateBias"), d.G + (size_t)(e + 1) * C,
                                              out, T, C, ld, o, og, ogb, T0);
}

// The token blocks' projections on this repo's own Hopper GEMMs (af3/src/denoisegemm90.cuh; the shapes af3's denoiser takes them at) for cuBLASLt's: f16
// rows summed in f32, the same bytes. H100, 5 samples, 134 steps: -3.7% of the sampler at 200 tokens, -6.0% at 400, -3.0% at 600, -2.1% at 800;
// +1% at 1,000, so up to 4,096 rows (tokens x samples). False: not this shape, card or length. Off: --define=LF_EF2_TOK_GEMM=0
#ifndef LF_EF2_TOK_GEMM
#define LF_EF2_TOK_GEMM 1
#endif
inline bool tokGemm90(int M, const half* y) { return LF_EF2_TOK_GEMM && hopperKernels() && M >= 64 && M <= 4096 && ((uintptr_t)y & 15) == 0; }
inline bool tokProj90(const half* x, const half* w, half* y, int M, int K, int N) {
  if (!tokGemm90(M, y) || N != 768 || (K != 768 && K != 1536)) return false;
  const half* km = ptc::kMajor(w, K, N);
  ef2gemm90::project(x, km, y, M, N, K);
  return true;
}
inline bool tokQkvg90(const half* x, const half* w, half* y, int M, int K, int N) {     // (past useF16Qkv's 1,024 rows)
  if (!tokGemm90(M, y) || K != 768 || N != 3072 || M <= 1024) return false;
  ef2gemm90::launchF16ZeroY192(x, ptc::kMajor<true>(w, K, N), y, M, N, K);
  return true;
}

LF_ONCE_EF2H void tokenBlock(const Denoiser& d, float* a, int b, int S = 1)
#if LF_BODY_EF2H
{
  int T1 = d.T, T = S * T1, T0 = S > 1 ? T1 : 0, C = d.Ct, Hh = d.heads, D = C / Hh, ld = d.entries * C, nb = d.tokenBlocks;
  size_t tcVec = (C & 3) == 0 ? (size_t)T * (C >> 2) : (size_t)T * C;
  std::string B = "diffusion/tokenBlocks/" + std::to_string(b) + "/";
  float* o = scratch<float>("tb.o", (size_t)T * C);
  if (GEMM16 && d.flashBias) {
    half* xh = scratch<half>("tb.xh", (size_t)T * C);
    // oH: the block's two updates (the attention's and the transition's output projections) written f16 by their GEMMs and read so
    // by the adaptive LayerNorm's fused residual add - f32 rows before
    const bool oH = gHalf(d) && (C & 7) == 0 && ((int)dimOf("f/" + B + "transition/outWeights", 0) & 7) == 0;
#if defined(LF_EF2_MAIN_TU) && (LF_EF2_DN8 & 2)
    std::string wq = concatColumns("f/" + B + "attention/qkvg~", C, {{"f/" + B + "attention/queryWeights", C, false},
                                                                     {"f/" + B + "attention/kvWeights", 2 * C, false},
                                                                     {"f/" + B + "attention/gateWeights", C, false}});
    half* qh = scratch<half>("tb.qkvgh", (size_t)(T + 128) * 4 * C);    // (padding: the last query block's rows)
    const bool dn8Vg = ef2dn8Host::HI && gHalf(d) && C == 768 && !ef2Dn8Sharded(d.T);
    if (dn8Vg) {
      int8_t* x8 = scratch<int8_t>("tb.dn8x8", (size_t)T * C);
      float* xs = scratch<float>("tb.dn8xs", (size_t)T);
      uint32_t* ovf = ef2dn8Host::ovfDev();
      auto hp = [&](const float* q) { return reinterpret_cast<const half*>(reinterpret_cast<const half*>(d.G) + (q - d.G)); };
      if (b == 0) {
        ef2dn8::launchAdaLN768(false, true, false, a, hp(d.G + (size_t)(4 * b) * C),
                               F(B + "attention/adaln/gateBias"), hp(d.G + (size_t)(4 * b + 1) * C),
                               xh, x8, xs, d.entries * C, nullptr, nullptr, nullptr, T1, S, ovf, STREAM);
      } else {
        std::string Bp = "diffusion/tokenBlocks/" + std::to_string(b - 1) + "/";
        ef2dn8::launchAdaLN768(true, true, oH, a, hp(d.G + (size_t)(4 * b) * C),
                               F(B + "attention/adaln/gateBias"), hp(d.G + (size_t)(4 * b + 1) * C),
                               xh, x8, xs, d.entries * C, o,
                               hp(d.G + (size_t)(4 * nb + 2 * (b - 1) + 1) * C), F(Bp + "transition/outGateBias"),
                               T1, S, ovf, STREAM);
      }
      const ef2dn8Host::QkvSplitW& sp = ef2dn8Host::getQkvSplitW(Wh(wq), C);
      ltGemm(xh, sp.wqk, qh, true, T, C, 2 * C, nullptr, false, 0.f, C, 4 * C);
      ef2dn8::launchI8Gemm(x8, xs, sp.wvg8, sp.vgSc, qh + 2 * C, T, 2 * C, C, 4 * C, ovf, STREAM);
    } else {
      ef2dn8Host::PASS_OK = false;
#endif
    if (b == 0) {
      adaLN<half>(d, a, xh, 4 * b, B + "attention/adaln/", nullptr, nullptr, nullptr, false, S);
    } else {
      std::string Bp = "diffusion/tokenBlocks/" + std::to_string(b - 1) + "/";
      adaLN<half>(d, a, xh, 4 * b, B + "attention/adaln/",
                  o, d.G + (size_t)(4 * nb + 2 * (b - 1) + 1) * C, F(Bp + "transition/outGateBias"), oH, S);
    }
#if !(defined(LF_EF2_MAIN_TU) && (LF_EF2_DN8 & 2))
    std::string wq = concatColumns("f/" + B + "attention/qkvg~", C, {{"f/" + B + "attention/queryWeights", C, false},
                                                                     {"f/" + B + "attention/kvWeights", 2 * C, false},
                                                                     {"f/" + B + "attention/gateWeights", C, false}});
    // (the projection written f16 by the GEMM itself: it was f32 rows and a conversion pass, 2.7 us a block of every step)
    half* qh = scratch<half>("tb.qkvgh", (size_t)(T + 128) * 4 * C);    // (padding: the last query block's rows)
#endif
    if (ef2gemm90::useF16Qkv(T, C, 4 * C)) ef2gemm90::runF16Qkv(xh, ptc::kMajor(Wh(wq), C, 4 * C), qh, T);
    else if (tokQkvg90(xh, Wh(wq), qh, T, C, 4 * C)) {}
    else if ((C & 7) == 0) ltGemm(xh, Wh(wq), qh, true, T, C, 4 * C, nullptr, false, 0.f);
    else {
      float* qkvg = scratch<float>("tb.qkvg", (size_t)T * 4 * C);
      gemmHPre(xh, Wh(wq), qkvg, T, C, 4 * C);
      toHalfRowsK<<<blocks((size_t)T * C), 256, 0, STREAM>>>(qkvg, qh, (size_t)T * 4 * C);
    }
#if defined(LF_EF2_MAIN_TU) && (LF_EF2_DN8 & 2)
    }
#endif
    mg::Shared* ohS = ef2MultiQ() ? &mg::shared("ef2.tok.oh", (size_t)T * C * 2) : nullptr;
    half* oh = ohS ? (half*)ohS->local : scratch<half>("tb.oh", (size_t)T * C);
    if (ef2MultiQ()) { FLASH_QLO = EF2_QLO; FLASH_QHI = EF2_QLO + EF2_QROWS; FLASH_BIAS_ROWS = EF2_QROWS; }
    flashGrid<half>(qh, (const half*)d.biases[b], d.stride, nullptr, oh, T1, Hh, D, 0, S, false, 1.f / sqrtf((float)D),
                    F(B + "attention/queryBias"));
    FLASH_QLO = FLASH_QHI = FLASH_BIAS_ROWS = 0;
    if (ohS) mg::allGather(*ohS, (size_t)EF2_QLO * C * 2, (size_t)EF2_QROWS * C * 2);   // (every rank's query rows)
#if defined(LF_EF2_MAIN_TU) && (LF_EF2_DN8 & 1)
    int Hd = (int)dimOf("f/" + B + "transition/outWeights", 0);
    const bool dn8Ffn = ef2dn8Host::HI && oH && gHalf(d) && C == 768 && Hd == 1536 && !ef2Dn8Sharded(d.T);
    if (dn8Ffn) {
      int8_t* x8 = scratch<int8_t>("tb.dn8x8", (size_t)T * C);
      float* xs = scratch<float>("tb.dn8xs", (size_t)T);
      int8_t* gh8 = scratch<int8_t>("tb.dn8gh8", (size_t)T * Hd);
      float* ghs = scratch<float>("tb.dn8ghs", (size_t)(Hd >> 6) * T);
      uint32_t* ovf = ef2dn8Host::ovfDev();
      const ef2dn8Host::ColW& wao = ef2dn8Host::getColW(Fh(B + "attention/outWeights"), C, C, C, 0);
      ef2dn8::quantRow768(oh, x8, xs, T, ovf, STREAM);
      ef2dn8::launchI8Gemm(x8, xs, wao.w8, wao.sc, reinterpret_cast<half*>(o), T, C, C, C, ovf, STREAM);
      auto hp = [&](const float* q) { return reinterpret_cast<const half*>(reinterpret_cast<const half*>(d.G) + (q - d.G)); };
      ef2dn8::launchAdaLN768(true, false, true, a, hp(d.G + (size_t)(4 * b + 2) * C),
                             F(B + "transition/adaln/gateBias"), hp(d.G + (size_t)(4 * b + 3) * C),
                             nullptr, x8, xs, d.entries * C, o,
                             hp(d.G + (size_t)(4 * nb + 2 * b) * C), F(B + "attention/outGateBias"),
                             T1, S, ovf, STREAM);
      const ef2dn8Host::ColW& wup = ef2dn8Host::getUpSwiW(Fh(B + "transition/swishWeights"), C, Hd);
      const ef2dn8Host::ColW& wdn = ef2dn8Host::getDownBlk64W(Fh(B + "transition/outWeights"), Hd, C);
      ef2dn8::launchUpSwiI8(x8, xs, wup.w8, wup.sc, gh8, ghs, T, C, Hd, ovf, STREAM);
      ef2dn8::launchDownBlk64(gh8, ghs, wdn.w8, wdn.sc, reinterpret_cast<half*>(o), T, C, Hd, ovf, STREAM);
    } else {
      ef2dn8Host::PASS_OK = false;
#endif
    if (oH && ef2gemm90::useF16Out(T, C, C))
      ef2gemm90::runF16Out(oh, ptc::kMajor(Fh(B + "attention/outWeights"), C, C), reinterpret_cast<half*>(o), T);
    else if (oH && tokProj90(oh, Fh(B + "attention/outWeights"), reinterpret_cast<half*>(o), T, C, C)) {}
    else if (oH) ltGemm(oh, Fh(B + "attention/outWeights"), o, true, T, C, C, nullptr, false, 0.f);
    else gemmHPre(oh, Fh(B + "attention/outWeights"), o, T, C, C);
    adaLN<half>(d, a, xh, 4 * b + 2, B + "transition/adaln/",
                o, d.G + (size_t)(4 * nb + 2 * b) * C, F(B + "attention/outGateBias"), oH, S);
#if !(defined(LF_EF2_MAIN_TU) && (LF_EF2_DN8 & 1))
    int Hd = (int)dimOf("f/" + B + "transition/outWeights", 0);
#endif
    half* gh = scratch<half>("tb.gatedh", (size_t)T * Hd);
    if (oH && upsw90::useF16(T, C, Hd)) {
      const half* wUp = upsw90::packUpW16(Fh(B + "transition/swishWeights"), C, Hd);
      upsw90::runF16(xh, wUp, gh, T, C, Hd);
      if (!tokProj90(gh, Fh(B + "transition/outWeights"), reinterpret_cast<half*>(o), T, Hd, C))
        ltGemm(gh, Fh(B + "transition/outWeights"), o, true, T, Hd, C, nullptr, false, 0.f);
    } else {
      float* w = scratch<float>("tb.wide", (size_t)T * 2 * Hd);
      // (the widening f16 from its GEMM and SwiGLU from f16, where it was f32 rows: half their bytes)
      if ((Hd & 7) == 0 && (C & 7) == 0) {
        half* wh = reinterpret_cast<half*>(w);
        ltGemm(xh, Fh(B + "transition/swishWeights"), wh, true, T, C, 2 * Hd, nullptr, false, 0.f);
        swigluRowsH8K<<<blocks((size_t)T * (Hd >> 3)), 256, 0, STREAM>>>(wh, gh, T, Hd);
      } else {
      gemmHPre(xh, Fh(B + "transition/swishWeights"), w, T, C, 2 * Hd);
      swigluK<half><<<blocks((Hd & 3) == 0 ? (size_t)T * (Hd >> 2) : (size_t)T * Hd), 256, 0, STREAM>>>(w, gh, T, Hd);
      }
      if (oH) ltGemm(gh, Fh(B + "transition/outWeights"), o, true, T, Hd, C, nullptr, false, 0.f);
      else gemmHPre(gh, Fh(B + "transition/outWeights"), o, T, Hd, C);
    }
#if defined(LF_EF2_MAIN_TU) && (LF_EF2_DN8 & 1)
    }
#endif
    if (b + 1 == nb) {
      if (oH && (C & 3) == 0 && (ld & 3) == 0)
        gateAddK<true, true><<<blocks(tcVec), 256, 0, STREAM>>>(a, o, reinterpret_cast<const float*>(reinterpret_cast<const half*>(d.G) + (size_t)(4 * nb + 2 * b + 1) * C),
                                                               F(B + "transition/outGateBias"), T, C, ld, (size_t)T0);
      else if (gHalf(d) && (C & 3) == 0 && (ld & 3) == 0)
        gateAddK<true><<<blocks(tcVec), 256, 0, STREAM>>>(a, o, reinterpret_cast<const float*>(reinterpret_cast<const half*>(d.G) + (size_t)(4 * nb + 2 * b + 1) * C),
                                                         F(B + "transition/outGateBias"), T, C, ld, (size_t)T0);
      else gateAddK<false><<<blocks(tcVec), 256, 0, STREAM>>>(a, o, d.G + (size_t)(4 * nb + 2 * b + 1) * C, F(B + "transition/outGateBias"), T, C, ld, (size_t)T0);
    }
    return;
  }
  float* x = scratch<float>("tb.x", (size_t)T * C);
  if (b == 0) {
    adaLN(d, a, x, 4 * b, B + "attention/adaln/");
  } else {
    std::string Bp = "diffusion/tokenBlocks/" + std::to_string(b - 1) + "/";
    adaLN(d, a, x, 4 * b, B + "attention/adaln/",
          o, d.G + (size_t)(4 * nb + 2 * (b - 1) + 1) * C, F(Bp + "transition/outGateBias"));
  }
  if (d.flashBias) {
    // q | k | v | gate in one GEMM (the weights' columns concatenated once), then af3's flash kernel:
    // the query bias, QK^T, the pair bias, the softmax, PV and the gate, no [H, T, T] scores at all
    // (they were 52 of the sampler's 139 GPU ms at 1,044 tokens: the score matrix's softmax and two GEMMs)
    std::string wq = concatColumns("f/" + B + "attention/qkvg~", C, {{"f/" + B + "attention/queryWeights", C, false},
                                                                     {"f/" + B + "attention/kvWeights", 2 * C, false},
                                                                     {"f/" + B + "attention/gateWeights", C, false}});
    float* qkvg = scratch<float>("tb.qkvg", (size_t)T * 4 * C);
    gemm(x, W(wq), qkvg, T, C, 4 * C);
    half* qh = scratch<half>("tb.qkvgh", (size_t)(T + 128) * 4 * C);    // (padding: the last query block's rows)
    toHalfRowsK<<<blocks((size_t)T * C), 256, 0, STREAM>>>(qkvg, qh, (size_t)T * 4 * C);
    mg::Shared* ohS = ef2MultiQ() ? &mg::shared("ef2.tok.oh", (size_t)T * C * 2) : nullptr;
    half* oh = ohS ? (half*)ohS->local : scratch<half>("tb.oh", (size_t)T * C);
    if (ef2MultiQ()) { FLASH_QLO = EF2_QLO; FLASH_QHI = EF2_QLO + EF2_QROWS; FLASH_BIAS_ROWS = EF2_QROWS; }
    flashGrid<half>(qh, (const half*)d.biases[b], d.stride, nullptr, oh, T, Hh, D, 0, 1, false, 1.f / sqrtf((float)D),
                    F(B + "attention/queryBias"));
    FLASH_QLO = FLASH_QHI = FLASH_BIAS_ROWS = 0;
    if (ohS) mg::allGather(*ohS, (size_t)EF2_QLO * C * 2, (size_t)EF2_QROWS * C * 2);   // (every rank's query rows)
    float* ctx = scratch<float>("tb.ctx", (size_t)T * C);
    halfToFloatK<<<blocks(tcVec), 256, 0, STREAM>>>(oh, ctx, (size_t)T * C);
    gemm(ctx, F(B + "attention/outWeights"), o, T, C, C);
  } else {
  float* q = scratch<float>("tb.q", (size_t)T * C); float* kv = scratch<float>("tb.kv", (size_t)T * 2 * C);
  float* gt = scratch<float>("tb.gate", (size_t)T * C);
  gemm(x, F(B + "attention/queryWeights"), q, T, C, C);
  addBias(q, F(B + "attention/queryBias"), T, C);
  gemm(x, F(B + "attention/kvWeights"), kv, T, C, 2 * C);
  gemm(x, F(B + "attention/gateWeights"), gt, T, C, C);
  float* S = scratch<float>("tb.scores", (size_t)Hh * T * T); float* ctx = scratch<float>("tb.ctx", (size_t)T * C);
  const float one = 1.f, zero = 0.f;
  CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, T, T, D, &one, kv, 2 * C, D, q, C, D, &zero, S, T,
                               (long long)T * T, Hh));
  if (d.biasHalf) biasSoftmaxK<<<(unsigned)(Hh * T), 256, 0, STREAM>>>(S, (const half*)d.biases[b], T, 1.f / sqrtf((float)D));
  else biasSoftmaxK<<<(unsigned)(Hh * T), 256, 0, STREAM>>>(S, (const float*)d.biases[b], T, 1.f / sqrtf((float)D));
  CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, D, T, T, &one, kv + C, 2 * C, D, S, T, (long long)T * T,
                               &zero, ctx, C, D, Hh));
  sigmoidMulK<<<blocks(tcVec), 256, 0, STREAM>>>(ctx, gt, nullptr, T, C, C);
  gemm(ctx, F(B + "attention/outWeights"), o, T, C, C);
  }
  // the conditioned transition (fusing the attention's gateAdd in place)
  adaLN(d, a, x, 4 * b + 2, B + "transition/adaln/",
        o, d.G + (size_t)(4 * nb + 2 * b) * C, F(B + "attention/outGateBias"));
  int Hd = (int)dimOf("f/" + B + "transition/outWeights", 0);
  float* w = scratch<float>("tb.wide", (size_t)T * 2 * Hd); float* g = scratch<float>("tb.gated", (size_t)T * Hd);
  gemm(x, F(B + "transition/swishWeights"), w, T, C, 2 * Hd);
  swigluK<<<blocks((Hd & 3) == 0 ? (size_t)T * (Hd >> 2) : (size_t)T * Hd), 256, 0, STREAM>>>(w, g, T, Hd);
  gemm(g, F(B + "transition/outWeights"), o, T, Hd, C);
  if (b + 1 == nb)
    gateAddK<false><<<blocks(tcVec), 256, 0, STREAM>>>(a, o, d.G + (size_t)(4 * nb + 2 * b + 1) * C, F(B + "transition/outGateBias"), T, C, ld);
}
#else
;
#endif

// one denoiser call: x_noisy [A, 3] at the noise level in d.level -> x_denoised [A, 3]; nothing here
// reads the host, so the sampler captures it once and replays it at every level
// DN_PART: 0 the whole step; 1 the level's conditioning alone - it reads the level and the trunk, not the coordinates, so
// every sample of a step shares it; 2 a sample's own part alone (sampler.cuh's sampleMany: one conditioning, then the
// samples side by side)
inline LF_TLS int DN_PART = 0;
LF_ONCE_EF2H void denoiseAtLevel(const Denoiser& d, const float* xNoisy, float* xDenoised, bool check = false, int S = 1)
#if LF_BODY_EF2H
{
  struct Restore { bool was = GEMM16; ~Restore() { GEMM16 = was; } } restore;
  GEMM16 = FAST;
  const int T1 = d.T, A1 = d.A, T = S * T1, A = S * A1, Ct = d.Ct;
  const int T0 = S > 1 ? T1 : 0, A0 = S > 1 ? A1 : 0;
  const AtomCtx& ac = d.atoms.ctx; int Ca = ac.C;
  float* single = d.single;
#if defined(LF_EF2_MAIN_TU) && LF_EF2_DN8
  ef2dn8Host::PassGuard dn8Pass(DN_PART == 0 && !check && ef2dn8Host::HI && gHalf(d) && Ct == 768 && !ef2Dn8Sharded(d.T) && d.tokenBlocks > 0 && !capturingNow());
#endif
  // The step's conditioning on a second stream (Side) beside the atom encoder (byte-identical, RTXPRO6000 980bc43 / GH200 3d5aa03)
#ifndef LF_EF2_FORK
#define LF_EF2_FORK 1      // (build.sh --define=LF_EF2_FORK=0: the one-stream control)
#endif
  constexpr int forkOn = LF_EF2_FORK;
  const bool fork = DN_PART == 0 && sideForCapture(forkOn && !check && GEMM16 && Ct == 768 && gHalf(d));
  if (fork) {
    CK(cudaEventRecord(sideStream().ev[0], STREAM));
    Side side(sideStream().ev[0], sideStream().ev[1]);
    conditioningSingle(d, single);
    singleProjections(d);
    side.join(false);
  } else if (DN_PART != 2) {
    conditioningSingle(d, single);
    singleProjections(d);
  }
  if (DN_PART == 1) return;
  if (check) checkOracle("diffusion conditioning single", single, (size_t)T1 * Ct, "o/cond/single");
  float* q = scratch<float>("dn.q", (size_t)A * Ca);
  if ((Ca & 3) == 0) {
    coordsLinearAddK<<<blocks((size_t)A * (Ca >> 2)), 256, 0, STREAM>>>(
        xNoisy, d.level, F("diffusionAtomEncoder/coordsLinear"), d.atoms.c0, q, A, Ca, A0);
  } else {
    float* r6 = scratch<float>("dn.r6", (size_t)A * 6);
    coordsInputK<float><<<blocks((size_t)A * 6), 256, 0, STREAM>>>(xNoisy, d.level, r6, A);
    gemm(r6, F("diffusionAtomEncoder/coordsLinear"), q, A, 6, Ca);
    for (int s = 0; s < S; ++s)
      addK<<<blocks((size_t)A1 * Ca), 256, 0, STREAM>>>(q + (size_t)s * A1 * Ca, d.atoms.c0, (size_t)A1 * Ca);
  }
  swaStack(ac, q, d.atoms.c0, "diffusionAtomEncoder", d.atomBlocks, DIFFUSION_HALF_WINDOW, d.encMod, d.modHalf, S);
  float* tok = scratch<float>("dn.tok", (size_t)A * Ct);
  float* st = scratch<float>("dn.st", (size_t)T1 * Ct);
  float* a = scratch<float>("dn.a", (size_t)T * Ct);
  if (GEMM16) {
    gemmH(q, Fh("diffusionAtomEncoder/toToken"), tok, A, Ca, Ct);
    if (fork) CK(cudaStreamWaitEvent(STREAM, sideStream().ev[1], 0));
    if (Ct == 768 && d.wAda) {
      const half* snStepH = d.snScaledH + (size_t)T1 * Ct;
      gemmHPre(snStepH, Fh("diffusion/singleToToken"), st, T1, Ct, Ct);
    } else {
      half* snh = scratch<half>("dn.snh", (size_t)T1 * Ct);
      layerNorm<half>(single, snh, T1, Ct, F("diffusion/stepNorm/scale"), F("diffusion/stepNorm/offset"));
      gemmHPre(snh, Fh("diffusion/singleToToken"), st, T1, Ct, Ct);
    }
    if (Ct == 768)
      scatterMean768K<<<(unsigned)T, 192, 0, STREAM>>>(tok, ac.tokenStart, ac.tokenAtoms, ac.mask, a, T1, A1, S, true, st);
    else
      scatterMeanK<<<blocks((size_t)T * Ct), 256, 0, STREAM>>>(tok, ac.tokenStart, ac.tokenAtoms, ac.mask, a, T, Ct, Ct, true, st, T0, A0);
  } else {
    gemm(q, F("diffusionAtomEncoder/toToken"), tok, A, Ca, Ct);
    reluK<<<blocks((Ct & 3) == 0 ? (size_t)A * (Ct >> 2) : (size_t)A * Ct), 256, 0, STREAM>>>(tok, (size_t)A * Ct);
    scatterMeanK<<<blocks((size_t)T * Ct), 256, 0, STREAM>>>(tok, ac.tokenStart, ac.tokenAtoms, ac.mask, a, T, Ct, Ct, false, nullptr, T0, A0);
    float* sn = scratch<float>("dn.sn", (size_t)T1 * Ct);
    layerNorm(single, sn, T1, Ct, F("diffusion/stepNorm/scale"), F("diffusion/stepNorm/offset"));
    gemm(sn, F("diffusion/singleToToken"), st, T1, Ct, Ct);
    for (int s = 0; s < S; ++s)
      addK<<<blocks((Ct & 3) == 0 ? (size_t)T1 * (Ct >> 2) : (size_t)T1 * Ct), 256, 0, STREAM>>>(a + (size_t)s * T1 * Ct, st, (size_t)T1 * Ct);
  }
  for (int b = 0; b < d.tokenBlocks; ++b) tokenBlock(d, a, b, S);
#if defined(LF_EF2_MAIN_TU) && LF_EF2_DN8
  ef2dn8Host::markPackedPass();
#endif
  float* pt = scratch<float>("dn.pt", (size_t)T * Ca);
  if (GEMM16) {
    half* ah = scratch<half>("dn.ah", (size_t)T * Ct);
    layerNorm<half>(a, ah, T, Ct, F("diffusion/tokenNorm/scale"), F("diffusion/tokenNorm/offset"));
    gemmHPre(ah, Fh("diffusionAtomDecoder/tokenToAtom"), pt, T, Ct, Ca);
  } else {
    layerNorm(a, a, T, Ct, F("diffusion/tokenNorm/scale"), F("diffusion/tokenNorm/offset"));
    gemm(a, F("diffusionAtomDecoder/tokenToAtom"), pt, T, Ct, Ca);
  }
  gatherTokensK<<<blocks((Ca & 3) == 0 ? (size_t)A * (Ca >> 2) : (size_t)A * Ca), 256, 0, STREAM>>>(pt, Idev("atom_to_token"), ac.mask, q, A, Ca, A0, T0);
  swaStack(ac, q, d.atoms.c0, "diffusionAtomDecoder", d.atomBlocks, DIFFUSION_HALF_WINDOW, d.decMod, d.modHalf, S);
  if (Ca == 128) {
    decoderOutEdm128K<<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(
        q, F("diffusionAtomDecoder/norm/scale"), F("diffusionAtomDecoder/norm/offset"),
        F("diffusionAtomDecoder/outputLinear"), xNoisy, d.level, xDenoised, A);
  } else {
    layerNorm(q, q, A, Ca, F("diffusionAtomDecoder/norm/scale"), F("diffusionAtomDecoder/norm/offset"));
    float* r = scratch<float>("dn.r", (size_t)A * 3);
    gemm(q, F("diffusionAtomDecoder/outputLinear"), r, A, Ca, 3);
    edmCombineK<<<blocks((size_t)A * 3), 256, 0, STREAM>>>(xNoisy, r, xDenoised, d.level, A * 3);
  }
}
#else
;
#endif
inline void freeDenoiser(Denoiser& d) {
  CK(cudaStreamSynchronize(STREAM));
  for (void* b : d.biases) CK(cudaFree(b));
  for (void* p : {(void*)d.single, (void*)d.snScaled, (void*)d.snScaledH, (void*)d.G, (void*)d.scales, (void*)d.ptrs,
                  (void*)d.level, (void*)d.sBase, (void*)d.encMod, (void*)d.decMod})
    if (p) CK(cudaFree(p));
  freeAtoms(d.atoms);
  d.biases.clear();
}
inline void setLevel(const Denoiser& d, float t) {
  NoiseLevel lv = noiseLevel(t, d.sigma);
  CK(cudaMemcpyAsync(d.level, lv.v, sizeof lv.v, cudaMemcpyHostToDevice, STREAM));
}
inline void denoise(const Denoiser& d, const float* xNoisy, float t, float* xDenoised, bool check = false, int S = 1) {
  setLevel(d, t);
  denoiseAtLevel(d, xNoisy, xDenoised, check);
}
