// Synthyra's ESMFold2 confidence head (biohub ships the checkpoint without one; Synthyra trained it on
// the same frozen trunk). cpu/esmfold2/confidence.js and their ConfidenceHead are the reading:
//
//   s = LN(s_inputs);  z = LN(z_trunk) + rel_pos + bonds + s_to_z(s)_i + s_to_z_T(s)_j + prod_out(in1(s)_i * in2(s)_j)
//   z += distance_embed[#(|x_rep_i - x_rep_j| > boundaries)]
//   z = z + trunk_4_blocks(z)                       (the trunk's own pair block, its own weights)
//   single = (softmax_j(z @ attn) z) @ out          (row-attention pooling)
//   pLDDT per atom = E[bin] over [0, 1] of LN(single[token]) @ plddtWeight[slot in token]
//   PAE = E[bin] over [0, 32] of z @ pae;  pTM / ipTM from the PAE logits (d0 from the live token count)
#pragma once
#include "host_once.h"
#include "../../af3/src/kshard.h"
#include "trunk.cuh"
#include "pae_min.cuh"
#include "ef2_post.cuh"
#include "sampler.cuh"                 // (OutputFeatures)
#include "../../af3/src/confidence_output.cuh"
#include "../../cpp/featurise/ptm.h"   // (the pTM family's one definition: AF3's chain-level scores, every port's)
#include "../../cpp/structure.h"       // (cifPath)

// Merge the widening passes and the final add. A rebuilt residual still
// crosses the same bf16 rounding boundary, now in registers.
#ifndef LF_EF2_CONF_SUM
#define LF_EF2_CONF_SUM 1
#endif

#if LF_EF2_CONF_SUM
template<bool Rebuild>
__global__ void confPairSumK(const __nv_bfloat16* __restrict__ stack,
                             const __nv_bfloat16* __restrict__ residual,
                             float* __restrict__ zc, size_t n)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (!(n & 1) && !(((uintptr_t)stack | (uintptr_t)residual) & 3) && !((uintptr_t)zc & 7)) {
    if (t >= n / 2) return;
    const float2 a = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(stack)[t]);
    __nv_bfloat162 b;
    if constexpr (Rebuild) {
      const float2 r = reinterpret_cast<const float2*>(zc)[t];
      b = __floats2bfloat162_rn(r.x, r.y);
    } else b = reinterpret_cast<const __nv_bfloat162*>(residual)[t];
    const float2 f = __bfloat1622float2(b);
    reinterpret_cast<float2*>(zc)[t] = make_float2(a.x + f.x, a.y + f.y);
    return;
  }
  for (size_t i = t; i < n; i += (size_t)blockDim.x * gridDim.x) {
    __nv_bfloat16 b;
    if constexpr (Rebuild) b = __float2bfloat16(zc[i]);
    else b = residual[i];
    zc[i] = __bfloat162float(stack[i]) + __bfloat162float(b);
  }
}
#else
;
#endif
#endif

// rebuilt is the rounding workspace iff the residual is already in zc.
inline void confPairSum(const __nv_bfloat16* stack, const __nv_bfloat16* residual,
                        float* zc, float* xn, __nv_bfloat16* rebuilt, size_t n) {
#if LF_EF2_CONF_SUM
  (void)xn;
  if (rebuilt) confPairSumK<true><<<blocks(n, 512), 256, 0, STREAM>>>(stack, nullptr, zc, n);
  else confPairSumK<false><<<blocks(n, 512), 256, 0, STREAM>>>(stack, residual, zc, n);
#else
  if (rebuilt) {
    ef2ToBf16K<<<ef2Vec4Blocks(n), 256, 0, STREAM>>>(zc, rebuilt, n);
    residual = rebuilt;
  }
  ef2FromBf16K<<<ef2Vec4Blocks(n), 256, 0, STREAM>>>(residual, xn, n);
  ef2FromBf16K<<<ef2Vec4Blocks(n), 256, 0, STREAM>>>(stack, zc, n);
  addK<<<ef2Vec4Blocks(n), 256, 0, STREAM>>>(zc, xn, n);
#endif
}

__global__ void confZK(float* z, RelIdx rel, Bonds bonds, const float* wBond, const float* rows,
                       const float* cols, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / T), j = (int)(ij % T);
  z[t] += relPosAt(rel, i, j, c, C) + bondAt(bonds, i, j) * wBond[c] + rows[(size_t)i * C + c] + cols[(size_t)j * C + c];
}
#else
;
#endif
// Fused LayerNorm(zTrunk; zNorm) + confZK / confZRowsK for C == 256, a warp per pair row
template <bool ROUND_SCALE = false>
__global__ void __launch_bounds__(256, 2)
confZNorm256K(const float* __restrict__ zIn, float* __restrict__ zOut,
              const float* __restrict__ scale, const float* __restrict__ offset,
              RelIdx rel, Bonds bonds, const float* __restrict__ wBond,
              const float* __restrict__ rows, const float* __restrict__ cols,
              size_t p0, size_t n, int T, bool z16 = false)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  if (row >= n) return;
  int lane = threadIdx.x & 31;
  size_t ij = p0 + row;
  int i = (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);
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
  float bond = bondAt(bonds, i, j);
  float xv[8];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = z16 ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(zIn) + row * 256 + c))
                  : __ldg(zIn + row * 256 + c);
    xv[k] = v;
    s += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 256.f, v = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / 256.f + 1e-5f);
  float* yr = zOut + row * 256;
  const float* riRow = rows + (size_t)i * 256;
  const float* cjRow = cols + (size_t)j * 256;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    const float norm = (xv[k] - mean) * inv;
    float n;
    if constexpr (ROUND_SCALE) n = __fmul_rn(norm, __ldg(scale + c)) + __ldg(offset + c);
    else n = norm * __ldg(scale + c) + __ldg(offset + c);
    float rp = __ldg(w0 + c) + __ldg(w1 + c) + __ldg(w3 + c);
    if (sameEnt) rp += __ldg(w2 + c);
    yr[c] = n + (rp + bond * __ldg(wBond + c) + __ldg(riRow + c) + __ldg(cjRow + c));
  }
}
#else
;
#endif
__global__ void outerProductK(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
                              size_t p0, size_t n, int T, int C)
#if LF_OWN(0)
{   // a_i * b_j, rows p0..
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = n * (size_t)c4;
    if (t >= n4) return;
    size_t q = ((c4 & (c4 - 1)) == 0) ? (t >> (__ffs(c4) - 1)) : (t / c4);
    int c = ((c4 & (c4 - 1)) == 0) ? (int)(t & (size_t)(c4 - 1)) : (int)(t % c4);
    size_t ij = p0 + q;
    int i = (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);
    float4 av = __ldg(reinterpret_cast<const float4*>(a + (size_t)i * C) + c);
    float4 bv = __ldg(reinterpret_cast<const float4*>(b + (size_t)j * C) + c);
    reinterpret_cast<float4*>(out)[t] = make_float4(av.x * bv.x, av.y * bv.y, av.z * bv.z, av.w * bv.w);
    return;
  }
  const size_t total = n * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = t; idx < total; idx += stride) {
    int c = (int)(idx % (size_t)C); size_t ij = p0 + idx / (size_t)C; int i = (int)(ij / (size_t)T), j = (int)(ij % (size_t)T);
    out[idx] = a[(size_t)i * C + c] * b[(size_t)j * C + c];
  }
}
#else
;
#endif
// a warp a pair: its distance and bucket once (a ballot over the edges), then the row 16 bytes a lane - an
// element a thread took the distance and walked every edge for each of the C channels (12 ms of a 1,044-token
// confidence head's 194; C a multiple of 4)
__global__ void distanceEmbedK(const float* base, float* z, const float* x, const int* rep, const float* edges, int nEdges,
                               const float* table, int T, int C, __nv_bfloat16* z16Out = nullptr)
#if LF_OWN(0)
{
  size_t ij = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; int lane = threadIdx.x & 31;
  if (ij >= (size_t)T * T) return;
  int i = (int)(ij / T), j = (int)(ij % T);
  const float* a = x + (size_t)rep[i] * 3; const float* b = x + (size_t)rep[j] * 3;
  float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  float d = sqrtf(dx * dx + dy * dy + dz * dz);
  int bucket = 0;
  for (int e0 = 0; e0 < nEdges; e0 += 32) bucket += __popc(__ballot_sync(~0u, e0 + lane < nEdges && d > edges[e0 + lane]));
  const float4* src = reinterpret_cast<const float4*>(base + ij * C);     // (base may be z)
  float4* row = reinterpret_cast<float4*>(z + ij * C);
  const float4* tb = reinterpret_cast<const float4*>(table + (size_t)bucket * C);
  uint2* row16 = z16Out ? reinterpret_cast<uint2*>(z16Out + ij * C) : nullptr;
  for (int c = lane; c < C / 4; c += 32) {
    float4 v = src[c], w = tb[c];
    v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
    row[c] = v;
    if (row16) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      row16[c] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
  }
}
#else
;
#endif
// ...a chunk of pair positions [p0, p0 + n) of z (EF2_Z16's head, which builds its pair a chunk of rows at a time)
__global__ void confZRowsK(float* z, RelIdx rel, Bonds bonds, const float* wBond, const float* rows,
                           const float* cols, size_t p0, size_t n, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n * C) return;
  int c = (int)(t % C); size_t ij = p0 + t / C; int i = (int)(ij / T), j = (int)(ij % T);
  z[t] += relPosAt(rel, i, j, c, C) + bondAt(bonds, i, j) * wBond[c] + rows[(size_t)i * C + c] + cols[(size_t)j * C + c];
}
#else
;
#endif
__global__ void distanceEmbedRowsK(float* z, const float* x, const int* rep, const float* edges, int nEdges,
                                   const float* table, size_t p0, size_t n, int T, int C)
#if LF_OWN(0)
{
  size_t q = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5; int lane = threadIdx.x & 31;
  if (q >= n) return;
  size_t ij = p0 + q; int i = (int)(ij / T), j = (int)(ij % T);
  const float* a = x + (size_t)rep[i] * 3; const float* b = x + (size_t)rep[j] * 3;
  float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  float d = sqrtf(dx * dx + dy * dy + dz * dz);
  int bucket = 0;
  for (int e0 = 0; e0 < nEdges; e0 += 32) bucket += __popc(__ballot_sync(~0u, e0 + lane < nEdges && d > edges[e0 + lane]));
  float4* row = reinterpret_cast<float4*>(z + q * C);
  const float4* tb = reinterpret_cast<const float4*>(table + (size_t)bucket * C);
  for (int c = lane; c < C / 4; c += 32) { float4 v = row[c], w = tb[c]; v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w; row[c] = v; }
}
#else
;
#endif
// row-attention pooling: pooled[i] = sum_j softmax_j(score[i, j]) z[i, j]   (a block per row; blockDim.x a multiple of 32)
__global__ void rowPoolK(const float* __restrict__ z, const float* __restrict__ score, float* __restrict__ pooled, int T, int C)
#if LF_OWN(0)
{
  const int i = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (T <= 0) {
    for (int c = tid; c < C; c += blockDim.x) pooled[(size_t)i * C + c] = 0.f;
    return;
  }
  const int nWarps = blockDim.x >> 5;
  __shared__ float warpBuf[32];
  __shared__ float mSh, invSumSh;
  __shared__ float sw[2048];
  const float* sc = score + (size_t)i * T;

  float localMax = -INFINITY;
  for (int j = tid; j < T; j += blockDim.x) localMax = fmaxf(localMax, __ldg(sc + j));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, o));
  if (lane == 0) warpBuf[warp] = localMax;
  __syncthreads();
  if (warp == 0) {
    float v = lane < nWarps ? warpBuf[lane] : -INFINITY;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) mSh = v;
  }
  __syncthreads();
  const float mx = mSh;

  float localSum = 0.f;
  if (T <= 2048) {
    for (int j = tid; j < T; j += blockDim.x) {
      float e = expf(__ldg(sc + j) - mx);
      sw[j] = e;
      localSum += e;
    }
  } else {
    for (int j = tid; j < T; j += blockDim.x) localSum += expf(__ldg(sc + j) - mx);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) localSum += __shfl_xor_sync(0xffffffffu, localSum, o);
  if (lane == 0) warpBuf[warp] = localSum;
  __syncthreads();
  if (warp == 0) {
    float v = lane < nWarps ? warpBuf[lane] : 0.f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) invSumSh = 1.f / v;
  }
  __syncthreads();
  const float invSum = invSumSh;

  const float* zi = z + (size_t)i * T * C;
  if (T <= 2048) {
    for (int j = tid; j < T; j += blockDim.x) sw[j] *= invSum;
    __syncthreads();
    for (int c = tid; c < C; c += blockDim.x) {
      float acc = 0.f;
      const float* zr = zi + c;
      for (int j = 0; j < T; ++j) acc = fmaf(sw[j], __ldg(zr + (size_t)j * C), acc);
      pooled[(size_t)i * C + c] = acc;
    }
    return;
  }
  // T > 2048: tile softmax weights in 2048-wide SMEM chunks so expf runs once per j instead of C times.
  if (C <= (int)blockDim.x) {
    float acc = 0.f;
    const float* zr = zi + tid;
    for (int j0 = 0; j0 < T; j0 += 2048) {
      const int tile = min(2048, T - j0);
      for (int k = tid; k < tile; k += blockDim.x) sw[k] = expf(__ldg(sc + j0 + k) - mx) * invSum;
      __syncthreads();
      if (tid < C) {
        const float* zt = zr + (size_t)j0 * C;
        for (int k = 0; k < tile; ++k) acc = fmaf(sw[k], __ldg(zt + (size_t)k * C), acc);
      }
      __syncthreads();
    }
    if (tid < C) pooled[(size_t)i * C + tid] = acc;
  } else {
    for (int c = tid; c < C; c += blockDim.x) pooled[(size_t)i * C + c] = 0.f;
    for (int j0 = 0; j0 < T; j0 += 2048) {
      const int tile = min(2048, T - j0);
      for (int k = tid; k < tile; k += blockDim.x) sw[k] = expf(__ldg(sc + j0 + k) - mx) * invSum;
      __syncthreads();
      for (int c = tid; c < C; c += blockDim.x) {
        float acc = pooled[(size_t)i * C + c];
        const float* zt = zi + (size_t)j0 * C + c;
        for (int k = 0; k < tile; ++k) acc = fmaf(sw[k], __ldg(zt + (size_t)k * C), acc);
        pooled[(size_t)i * C + c] = acc;
      }
      __syncthreads();
    }
  }
}
#else
;
#endif
// per atom: logits over bins from its slot's table, then the expectation over [0, 1]
__global__ void plddtAtomK(const float* __restrict__ s, const int* __restrict__ atomToToken,
                           const int* __restrict__ slot, const float* __restrict__ table,
                           float* __restrict__ plddt, int A, int C, int bins)
#if LF_OWN(0)
{
  int a = blockIdx.x, tid = threadIdx.x;
  __shared__ float shS[512];
  __shared__ float logit[64];
  __shared__ float mxSh;
  const float* sa = s + (size_t)(atomToToken ? __ldg(atomToToken + a) : a) * C;
  if (C <= 512) {
    for (int c = tid; c < C; c += blockDim.x) shS[c] = __ldg(sa + c);
    __syncthreads();
  }
  const float* tb = table + (size_t)slot[a] * C * bins;
  if (C == 384 && bins == 50) {
    if (tid < 50) {
      float acc = 0;
      const float* tbb = tb + tid;
      #pragma unroll 8
      for (int c = 0; c < 384; ++c) acc += shS[c] * __ldg(tbb + c * 50);
      logit[tid] = acc;
    }
  } else {
    for (int b = tid; b < bins; b += blockDim.x) {
      float acc = 0;
      const float* tbb = tb + b;
      if (C <= 512) {
        #pragma unroll 4
        for (int c = 0; c < C; ++c) acc += shS[c] * __ldg(tbb + (size_t)c * bins);
      } else {
        for (int c = 0; c < C; ++c) acc += sa[c] * tbb[(size_t)c * bins];
      }
      logit[b] = acc;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float mx = -INFINITY;
    for (int b = 0; b < bins; ++b) mx = fmaxf(mx, logit[b]);
    mxSh = mx;
  }
  __syncthreads();
  float mx = mxSh;
  for (int b = tid; b < bins; b += blockDim.x) logit[b] = expf(logit[b] - mx);
  __syncthreads();
  if (tid == 0) {
    float tot = 0, e = 0;
    for (int b = 0; b < bins; ++b) { float w = logit[b]; tot += w; e += w * (b + 0.5f) / bins; }
    plddt[a] = e / tot;
  }
}
#else
;
#endif

// PAE and the pTM terms from the logits, a thread a pair: pae = sum p_b centre_b, tm = sum p_b / (1 + (centre_b / d0)^2);
// then a block a row: the row's mean tm over every column and over the other chains' columns (double)
__global__ void paeK(const float* __restrict__ logits, float* __restrict__ pae, float* __restrict__ tm,
                     size_t P, int bins, double width, double d0)
#if LF_OWN(0)
{
  __shared__ double shCentre[64], shDenom[64];
  if (bins <= 64 && threadIdx.x < bins) {
    int b = threadIdx.x;
    double centre = width * (b + 0.5), r = centre / d0;
    shCentre[b] = centre;
    shDenom[b] = 1.0 / (1.0 + r * r);
  }
  __syncthreads();
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= P) return;
  const float* lg = logits + ij * bins;
  if (bins == 64 && ((uintptr_t)lg & 15) == 0) {
    const float4* lg4 = reinterpret_cast<const float4*>(lg);
    float4 v[16];
    float mx = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float4 q = __ldg(lg4 + k);
      v[k] = q;
      mx = fmaxf(mx, fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
    }
    double tot = 0, mean = 0, t = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      int b0 = k * 4;
      double w0 = exp((double)v[k].x - mx); tot += w0; mean += w0 * shCentre[b0 + 0]; t += w0 * shDenom[b0 + 0];
      double w1 = exp((double)v[k].y - mx); tot += w1; mean += w1 * shCentre[b0 + 1]; t += w1 * shDenom[b0 + 1];
      double w2 = exp((double)v[k].z - mx); tot += w2; mean += w2 * shCentre[b0 + 2]; t += w2 * shDenom[b0 + 2];
      double w3 = exp((double)v[k].w - mx); tot += w3; mean += w3 * shCentre[b0 + 3]; t += w3 * shDenom[b0 + 3];
    }
    pae[ij] = (float)(mean / tot); tm[ij] = (float)(t / tot);
    return;
  }
  float mx = -INFINITY;
  for (int b = 0; b < bins; ++b) mx = fmaxf(mx, lg[b]);
  double tot = 0, mean = 0, t = 0;
  for (int b = 0; b < bins; ++b) {
    double w = exp((double)lg[b] - mx), centre = width * (b + 0.5), r = centre / d0;
    tot += w; mean += w * centre; t += w / (1 + r * r);
  }
  pae[ij] = (float)(mean / tot); tm[ij] = (float)(t / tot);
}
#else
;
#endif
__global__ void tmRowsK(const float* tm, const int* asym, double* rows, int T)
#if LF_OWN(0)
{   // rows [T][2]: mean, inter-chain mean
  int i = blockIdx.x;
  __shared__ double s[2][256], c[256];
  double sum = 0, isum = 0, icnt = 0;
  for (int j = threadIdx.x; j < T; j += blockDim.x) {
    double v = tm[(size_t)i * T + j]; sum += v;
    if (asym[i] != asym[j]) { isum += v; icnt += 1; }
  }
  s[0][threadIdx.x] = sum; s[1][threadIdx.x] = isum; c[threadIdx.x] = icnt;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) { s[0][threadIdx.x] += s[0][threadIdx.x + o]; s[1][threadIdx.x] += s[1][threadIdx.x + o]; c[threadIdx.x] += c[threadIdx.x + o]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { rows[2 * i] = s[0][0] / (T + 1e-8); rows[2 * i + 1] = s[1][0] / (c[0] + 1e-8); }
}
#else
;
#endif
// tmRowsK's, rows [i0, i0 + gridDim.x) of a chunk tm holding those rows alone
__global__ void tmRowsAtK(const float* tm, const int* asym, double* rows, int T, int i0)
#if LF_OWN(0)
{
  const int il = blockIdx.x, i = i0 + il;
  __shared__ double s[2][256], c[256];
  double sum = 0, isum = 0, icnt = 0;
  for (int j = threadIdx.x; j < T; j += blockDim.x) {
    double v = tm[(size_t)il * T + j]; sum += v;
    if (asym[i] != asym[j]) { isum += v; icnt += 1; }
  }
  s[0][threadIdx.x] = sum; s[1][threadIdx.x] = isum; c[threadIdx.x] = icnt;
  __syncthreads();
  for (int o = blockDim.x / 2; o; o >>= 1) {
    if (threadIdx.x < o) { s[0][threadIdx.x] += s[0][threadIdx.x + o]; s[1][threadIdx.x] += s[1][threadIdx.x + o]; c[threadIdx.x] += c[threadIdx.x + o]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { rows[2 * i] = s[0][0] / (T + 1e-8); rows[2 * i + 1] = s[1][0] / (c[0] + 1e-8); }
}
#else
;
#endif
// AlphaFold 3's INTERFACE TM term (cpp/featurise/ptm.h), what the chain-level scores are reduced from: each pair's
// softmax against its chain pair's table (ptm::tables, d0 from the pair's own chains). logits [rows, bins] the pairs
// r0 + r of the T x T; chainOf the dense chain index (ptm::Layout). ESMFold2's own pTM / ipTM stay on the global term
__global__ void tmInterfaceK(const float* logits, float* out, size_t rows, size_t r0, int T, int bins, const int* chainOf,
                             int nc, const float* tables)
#if LF_OWN(0)
{
  const size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const size_t p = r0 + r;
  const int a = chainOf[p / T], b = chainOf[p % T];
  if (a < 0 || b < 0) { out[r] = 0.f; return; }
  const float* l = logits + r * bins;
  const float* t = tables + ((size_t)a * nc + b) * bins;
  float mx = -INFINITY;
  for (int k = 0; k < bins; ++k) mx = fmaxf(mx, l[k]);
  double total = 0, w = 0;
  for (int k = 0; k < bins; ++k) { const double e = exp((double)l[k] - mx); total += e; w += e * t[k]; }
  out[r] = (float)(w / total);
}
#else
;
#endif
// paeK + tmInterfaceK in one pass over the logits (one max and one 64-bin exp per pair), preserving separate
// double global weights and float interface tables so both outputs stay bit-identical to the separate kernels.
__global__ void paeInterfaceK(const float* __restrict__ logits, float* __restrict__ pae, float* __restrict__ tm,
                              float* __restrict__ tmI, size_t P, size_t r0, int T, int bins, double width, double d0,
                              const int* __restrict__ chainOf, int nc, const float* __restrict__ tables)
#if LF_OWN(0)
{
  __shared__ double shCentre[64], shDenom[64];
  if (bins <= 64 && threadIdx.x < bins) {
    int b = threadIdx.x;
    double centre = width * (b + 0.5), r = centre / d0;
    shCentre[b] = centre;
    shDenom[b] = 1.0 / (1.0 + r * r);
  }
  __syncthreads();
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= P) return;
  const size_t p = r0 + ij;
  const int ca = chainOf[p / T], cb = chainOf[p % T];
  const float* itab = (ca >= 0 && cb >= 0) ? tables + ((size_t)ca * nc + cb) * bins : nullptr;
  const float* lg = logits + ij * bins;
  if (bins == 64 && ((uintptr_t)lg & 15) == 0 && (!itab || ((uintptr_t)itab & 15) == 0)) {
    const float4* lg4 = reinterpret_cast<const float4*>(lg);
    const float4* it4 = reinterpret_cast<const float4*>(itab);
    float mx = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float4 q = __ldg(lg4 + k);
      mx = fmaxf(mx, fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w)));
    }
    double tot = 0, mean = 0, t = 0, ti = 0;
    for (int k = 0; k < 16; ++k) {
      float4 q = __ldg(lg4 + k);
      int b0 = k * 4;
      double w0 = exp((double)q.x - mx); tot += w0; mean += w0 * shCentre[b0 + 0]; t += w0 * shDenom[b0 + 0];
      double w1 = exp((double)q.y - mx); tot += w1; mean += w1 * shCentre[b0 + 1]; t += w1 * shDenom[b0 + 1];
      double w2 = exp((double)q.z - mx); tot += w2; mean += w2 * shCentre[b0 + 2]; t += w2 * shDenom[b0 + 2];
      double w3 = exp((double)q.w - mx); tot += w3; mean += w3 * shCentre[b0 + 3]; t += w3 * shDenom[b0 + 3];
      if (it4) {
        float4 tq = __ldg(it4 + k);
        ti += w0 * tq.x;
        ti += w1 * tq.y;
        ti += w2 * tq.z;
        ti += w3 * tq.w;
      }
    }
    pae[ij] = (float)(mean / tot); tm[ij] = (float)(t / tot);
    tmI[ij] = it4 ? (float)(ti / tot) : 0.f;
    return;
  }
  float mx = -INFINITY;
  for (int b = 0; b < bins; ++b) mx = fmaxf(mx, lg[b]);
  double tot = 0, mean = 0, t = 0, ti = 0;
  for (int b = 0; b < bins; ++b) {
    double w = exp((double)lg[b] - mx), centre = width * (b + 0.5), r = centre / d0;
    tot += w; mean += w * centre; t += w / (1 + r * r);
    if (itab) ti += w * itab[b];
  }
  pae[ij] = (float)(mean / tot); tm[ij] = (float)(t / tot);
  tmI[ij] = itab ? (float)(ti / tot) : 0.f;
}
#else
;
#endif
// the interface term's device inputs for these tokens' chains: the dense chain index of each and the tables
struct InterfaceTm { ptm::Layout L; int* chainOf = nullptr; float* tables = nullptr; };
inline InterfaceTm interfaceTm(const std::vector<int>& asym, int bins, double width) {
  InterfaceTm it; it.L = ptm::layout(asym.data(), nullptr, (int)asym.size());
  if (it.L.ids.size() * sizeof(double) > 48 * 1024) throw std::runtime_error("the confidence head's per-chain TM sums hold 6144 chains at most");
  std::vector<float> centres(bins); for (int b = 0; b < bins; ++b) centres[b] = (float)(width * (b + 0.5));
  const std::vector<float> tab = ptm::tables(it.L, centres.data(), bins);
  it.chainOf = upload(it.L.of.data(), asym.size());
  it.tables = upload(tab.data(), tab.size());
  return it;
}
// each anchor row's TM terms summed per chain - out [i0 + row][nc] - which is all the chain-level pTM and ipTM read:
// T x nc numbers where the matrix is T x T, so the sharded head can all-gather them at any size (rows: block's rows)
__global__ void tmChainRowsK(const float* tm, const int* chainOf, double* out, int T, int nc, int i0)
#if LF_OWN(0)
{
  extern __shared__ double acc[];
  const int r = blockIdx.x;
  for (int k = threadIdx.x; k < nc; k += blockDim.x) acc[k] = 0;
  __syncthreads();
  for (int j = threadIdx.x; j < T; j += blockDim.x) atomicAdd(&acc[chainOf[j]], (double)tm[(size_t)r * T + j]);
  __syncthreads();
  for (int k = threadIdx.x; k < nc; k += blockDim.x) out[(size_t)(i0 + r) * nc + k] = acc[k];
}
#else
;
#endif
// `tmChainRows`: [T][chains] - each anchor's TM terms summed over each chain (tmChainRowsK), which every chain-level pTM
// and ipTM is a max-of-means over. `atomToken`/`atomMask`: for each chain's mean pLDDT
struct Confidence { std::vector<float> plddtAtom, plddtToken, pae, atomMask, pairChainsIptm; std::vector<double> tmChainRows; std::vector<int> atomToken; double ptm, iptm, meanPlddt; };

// ESMFold2's pair_chains_iptm[c, a]: the best anchor in chain a over chain c, using the global d0 even
// on the diagonal. The JSON's chain_pair_iptm takes anchors in either chain and the interface d0 (ptm.h).
inline std::vector<float> pairChainsIptm(const ptm::Layout& L, const double* rows) {
  const int nc = L.nc();
  std::vector<double> sums(L.of.size() * nc);
  CK(cudaMemcpy(sums.data(), rows, sums.size() * sizeof(double), cudaMemcpyDeviceToHost));
  std::vector<float> scores((size_t)nc * nc);
  for (size_t i = 0; i < L.of.size(); ++i)
    for (int c = 0; c < nc; ++c) {
      float& score = scores[(size_t)c * nc + L.of[i]];
      score = std::max((float)(sums[i * nc + c] / L.count[c]), score);
    }
  return scores;
}

// Several samples of one trunk (WARP's ConfidenceBatch, opus-55-opt-h100 31857d90): the head's input but for a sample's own distances -
// the trunk pair normalised, the single, bond and outer-product terms - is built once, over the trunk's z, and each sample adds its
// distances into `pair`, where its blocks' residual waits. The same sums in the same order: a sample's bytes are the lone head's.
// Only where the head runs its bf16 form with the room for one more pair; elsewhere the caller copies z out and back (ef2.cu).
#ifndef LF_EF2_CONF_SHARED
#define LF_EF2_CONF_SHARED 1       // (build.sh ef2 --define=LF_EF2_CONF_SHARED=0: every sample builds it)
#endif
#ifndef LF_EF2_STREAM_PAE
#define LF_EF2_STREAM_PAE 1        // (build.sh ef2 --define=LF_EF2_STREAM_PAE=0: materialise full [T, T, 64] PAE logits)
#endif
#ifndef LF_EF2_FUSE_PAE_TM
#define LF_EF2_FUSE_PAE_TM 1       // (build.sh ef2 --define=LF_EF2_FUSE_PAE_TM=0: separate paeK + tmInterfaceK)
#endif
struct SharedConfPair {
  float* pair = nullptr; bool built = false;
  void prepare(int T, int C, int samples) {
    const size_t P = (size_t)T * T;
    if (!LF_EF2_CONF_SHARED || samples < 2 || !ef2Pair16(T, C) || !roomFor(P * C * 6)) return;
    pair = scratch<float>("cfkeep.pair", P * C);        // (a name no block's releaseScratch takes)
  }
};

// consume: the trunk's z is read by nothing after this call - on a card short of room the head then works in it
LF_ONCE_EF2H Confidence confidenceHead(int T, int A, const float* zTrunk, const float* sInputs, int Si, const float* xDevice,
                                 bool check, bool consume = false, __nv_bfloat16* z16Kept = nullptr, bool pairScores = false,
                                 bool keepPair = false, SharedConfPair* shared = nullptr)
#if LF_BODY_EF2H
{
  // keepPair (--samples, ef2.cu): the EF2_Z16 trunk pair (z16Kept or PARK_HOST) is left as it came, for the next sample's
  // call - the head's stack built beside it rather than over it, and its residual rebuilt from it a chunk at a time when
  // it is added back rather than stored (the same kernels on the same chunks: the same bits)
  // z16Kept: EF2_Z16's trunk pair, kept on the device through the sampler (ef2.cu, where there was the room) - the
  // head builds its own pair over it in place; null where it is parked in PARK_HOST
  int C = (int)dimOf("f/confidence/sToZ", 1), Cs = (int)dimOf("f/confidence/poolingOutput", 1);
  int pb = (int)dimOf("f/confidence/pae", 1);
  size_t P = (size_t)T * T;
  float* s = scratch<float>("cf.s", (size_t)T * Si);
  layerNorm(sInputs, s, T, Si, F("confidence/sInputsNorm/scale"), F("confidence/sInputsNorm/offset"));
  float* r = nullptr; float* c = nullptr; float* l = nullptr; float* rr = nullptr;
  auto singles = [&] {          // (the single's four projections; again before keepPair's rebuild: cf.* may share a slot with the blocks')
    if (!s) { s = scratch<float>("cf.s", (size_t)T * Si);
              layerNorm(sInputs, s, T, Si, F("confidence/sInputsNorm/scale"), F("confidence/sInputsNorm/offset")); }
    r = scratch<float>("cf.r", (size_t)T * C); c = scratch<float>("cf.c", (size_t)T * C);
    l = scratch<float>("cf.l", (size_t)T * C); rr = scratch<float>("cf.rr", (size_t)T * C);
    gemm(s, F("confidence/sToZ"), r, T, Si, C);
    gemm(s, F("confidence/sToZTranspose"), c, T, Si, C);
    gemm(s, F("confidence/sToZProdIn1"), l, T, Si, C);
    gemm(s, F("confidence/sToZProdIn2"), rr, T, Si, C);
  };
  // on a card short of room, a last call normalises the trunk's z in place (each lane reads its channels before
  // writing them): a 256-channel f32 pair fewer, 4.1 GB at 2000 tokens
  // (tight only where the device lacks the room for the two pair-sized tensors the roomy form holds: parking
  // the residual on the host was 1.17 s of a 1,044-token fold on a 40 GB A100 - a 1.1 GB pinned allocation
  // and a copy each way - with 30 GB free)
  bool tight = !shared && shortPair(P, C) && !roomFor(2 * P * C * 4), inPlace = consume;
  const bool build = !shared || !shared->built;
  if (build) singles();                    // (after the room is measured, as before)
  std::vector<int> asym(T);
  CK(cudaMemcpy(asym.data(), Idev("asym_id"), (size_t)T * 4, cudaMemcpyDeviceToHost));
  const double width = 32.0 / pb, d0 = 1.24 * cbrt(std::max(T, 19) - 15.0) - 1.8;
  InterfaceTm it = interfaceTm(asym, pb, width);
  struct FreeIt { InterfaceTm& it; ~FreeIt() { if (it.chainOf) cudaFree(it.chainOf); if (it.tables) cudaFree(it.tables); } } freeIt{it};
  const int nc = it.L.nc();
  const bool streamPae = LF_EF2_STREAM_PAE && !check;
  float* paeD = nullptr; double* rowsD = nullptr; double* dRows = nullptr; double* dRowsGlobal = nullptr;
  bool paeDone = false;
  auto reducePaeChunk = [&](const float* paeChunk, float* tmChunk, float* tmIChunk, int i0, int b) {
    const size_t p0 = (size_t)i0 * T, n = (size_t)b * T;
    if (LF_EF2_FUSE_PAE_TM) {
      paeInterfaceK<<<blocks(n), 256, 0, STREAM>>>(paeChunk, paeD + p0, tmChunk, tmIChunk, n, p0, T, pb, width, d0, it.chainOf, nc, it.tables);
    } else {
      paeK<<<blocks(n), 256, 0, STREAM>>>(paeChunk, paeD + p0, tmChunk, n, pb, width, d0);
      tmInterfaceK<<<blocks(n), 256, 0, STREAM>>>(paeChunk, tmIChunk, n, p0, T, pb, it.chainOf, nc, it.tables);
    }
    tmRowsAtK<<<(unsigned)b, 256, 0, STREAM>>>(tmChunk, Idev("asym_id"), rowsD, T, i0);
    if (dRowsGlobal) tmChainRowsK<<<(unsigned)b, 256, nc * sizeof(double), STREAM>>>(tmChunk, it.chainOf, dRowsGlobal, T, nc, i0);
    tmChainRowsK<<<(unsigned)b, 256, nc * sizeof(double), STREAM>>>(tmIChunk, it.chainOf, dRows, T, nc, i0);
  };
  // EF2_Z16 (zTrunk null: the trunk's bf16 pair parked in PARK_HOST): the head's pair built a chunk of token rows at
  // a time - normalised, its single and distance terms added, the sum kept (bf16) as the residual -
  // into a bf16 stack its blocks run on in place; then a chunk at a time again, the residual added back, the pooling
  // score, the row pooling and the PAE / TM reductions taken off the f32 rows without holding [P, pb] whole. One bf16
  // pair on the card where the f32 head held one f32 pair beside the blocks' (the head was the next limit: 30 GB at 5,434 tokens)
  float* pooled16 = nullptr; float* paeL16 = nullptr;
  if (!zTrunk) {
    if (!consume) { fprintf(stderr, "a parked bf16 trunk pair is read by the last confidence call only\n"); lfExit(1); }
    using B16 = __nv_bfloat16;
    const int rb = (int)std::max<size_t>(1, ((size_t)64 << 20) / ((size_t)T * C * 4));   // token rows a chunk
    const size_t per = std::min(P, (size_t)rb * T);
    // the trunk's pair on the device (z16Kept) - the stack built over it in place, a chunk read before it is
    // written - or parked; the residual is the stack as its blocks take it (bf16), kept on the device beside a kept
    // pair, else in the parked pair's own pinned buffer once read (an f32 residual pinned of its own was 6.3 s of a
    // 2,964-token fold on 40 GB, 9 GB of pinning)
    const bool kept = z16Kept != nullptr;
    B16* ownedStack = nullptr; B16* ownedResid = nullptr;
    struct Conf16Guard {
      B16*& s; B16*& r;
      ~Conf16Guard() noexcept {
        PAIR16 = false;
        if (s || r) (void)cudaStreamSynchronize(STREAM);
        if (r) { (void)cudaFree(r); r = nullptr; }
        if (s) { (void)cudaFree(s); s = nullptr; }
      }
    } conf16Guard{ownedStack, ownedResid};
    B16* stack = kept && !keepPair ? z16Kept : (ownedStack = dallocT<B16>(P * C));
    // the head's input rows [p0, p0 + n) into zc (f32): the trunk pair's rows normalised, the single and bond terms, the
    // outer product and the distance embedding. Read from the trunk pair on the device, else from its parked copy
    // Before the outer product, prodc can hold either the BF16 source of the fused norm or
    // the widened input of the ordinary norm. Stage in zc when the widening writes prodc.
    auto buildRows = [&](size_t p0, size_t n, float* zc, float* prodc) {
      auto* stage = reinterpret_cast<B16*>(C == 256 ? prodc : zc);
      const B16* src = kept ? z16Kept + p0 * C : stage;
      if (!kept) { CK(cudaMemcpyAsync(stage, reinterpret_cast<const B16*>(PARK_HOST) + p0 * C, n * C * 2, cudaMemcpyHostToDevice, STREAM)); }
      if (C == 256) {
        confZNorm256K<<<(unsigned)((n + 7) / 8), 256, 0, STREAM>>>(
            reinterpret_cast<const float*>(src), zc, F("confidence/zNorm/scale"), F("confidence/zNorm/offset"),
            relIdx(), BONDS, F("featuriser/tokenBonds"), r, c, p0, n, T, true);
      } else {
        ef2FromBf16K<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(src, prodc, n * C);
        layerNorm(prodc, zc, n, C, F("confidence/zNorm/scale"), F("confidence/zNorm/offset"));
        confZRowsK<<<blocks(n * C), 256, 0, STREAM>>>(zc, relIdx(), BONDS, F("featuriser/tokenBonds"), r, c, p0, n, T, C);
      }
      outerProductK<<<blocks((C & 3) == 0 ? n * (size_t)(C >> 2) : n * C), 256, 0, STREAM>>>(l, rr, prodc, p0, n, T, C);
      gemm(prodc, F("confidence/sToZProdOut"), zc, n, C, C, 1.f);
      distanceEmbedRowsK<<<blocks(n * 32), 256, 0, STREAM>>>(zc, xDevice, Idev("distogram_atom_idx"), F("confidence/boundaries"),
        (int)M.len("f/confidence/boundaries"), F("confidence/distanceEmbedding"), p0, n, T, C);
    };
    float* zc = scratch<float>("cf.zc", per * C);
    float* prodc = scratch<float>("cf.prodc", per * C);
    for (size_t p0 = 0; p0 < P; p0 += per) {
      size_t n = std::min(per, P - p0);
      buildRows(p0, n, zc, prodc);
      ef2ToBf16K<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(zc, stack + p0 * C, n * C);
    }
    releaseScratch({ "cf.zc", "cf.prodc" });
    B16* resid = keepPair ? nullptr : kept ? (ownedResid = dallocT<B16>(P * C)) : reinterpret_cast<B16*>(PARK_HOST);
    if (resid) CK(cudaMemcpyAsync(resid, stack, P * C * 2, cudaMemcpyDefault, STREAM));
    float* mask = scratch<float>("trunk.mask", P);
    fillK<<<blocks(P), 256, 0, STREAM>>>(mask, 1.f, P);
    tri90::ONES_MASK = mask; tri90::invalidateZeroPlane();
    PAIR16 = true;
    for (int b = 0; M.has("f/confidence/blocks/" + std::to_string(b) + "/pairTransition/transition1"); ++b)
      trunkBlock(reinterpret_cast<float*>(stack), mask, T, C, "confidence/blocks", b);
    PAIR16 = false;
#if LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
    if (ef2tr12::overflowed()) {
      fprintf(stderr, "warning: EF2 projection overflowed in confidence head, retrying with float sums\n");
      ef2tr12::OVF_OFF = true;
      if (resid) {
        CK(cudaMemcpyAsync(stack, resid, P * C * 2, cudaMemcpyDefault, STREAM));
      } else {
        releaseScratch({ "ftri.", "ftr.", "trib." });
        s = nullptr; singles();
        float* rzc = scratch<float>("cf.zc", per * C);
        float* rprod = scratch<float>("cf.prodc", per * C);
        for (size_t p0 = 0; p0 < P; p0 += per) {
          size_t n = std::min(per, P - p0);
          buildRows(p0, n, rzc, rprod);
          ef2ToBf16K<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(rzc, stack + p0 * C, n * C);
        }
        releaseScratch({ "cf.zc", "cf.prodc" });
        mask = scratch<float>("trunk.mask", P);
        fillK<<<blocks(P), 256, 0, STREAM>>>(mask, 1.f, P);
      }
      tri90::ONES_MASK = mask; tri90::invalidateZeroPlane();
      PAIR16 = true;
      for (int b = 0; M.has("f/confidence/blocks/" + std::to_string(b) + "/pairTransition/transition1"); ++b)
        trunkBlock(reinterpret_cast<float*>(stack), mask, T, C, "confidence/blocks", b);
      PAIR16 = false;
    }
#endif
    releaseScratch({ "ftri.", "ftr.", "trib." });
    pooled16 = scratch<float>("cf.pooled", (size_t)T * C);
    float* paeChunk = nullptr; float* tmChunk = nullptr; float* tmIChunk = nullptr;
    if (streamPae) {
      const size_t perPae = std::min(P, per);
      paeD = scratch<float>("cf.paeOut", P);
      rowsD = scratch<double>("cf.tmRows", (size_t)2 * T);
      dRows = scratch<double>("cf.tmChainRows", (size_t)T * nc);
      if (pairScores) dRowsGlobal = scratch<double>("cf.tmGlobalRows", (size_t)T * nc);
      paeChunk = scratch<float>("cf.paeRows", perPae * pb);
      tmChunk = scratch<float>("cf.tmRows1", perPae);
      tmIChunk = scratch<float>("cf.tmInterfaceRows", perPae);
    } else {
      paeL16 = scratch<float>("cf.pae", P * pb);
    }
    zc = scratch<float>("cf.zc", per * C); float* xn = scratch<float>("cf.xn", per * C);
    float* score = scratch<float>("cf.scoreRows", per);
    // The fused sum writes zc while reading the staged residual. The
    // separate widening pass instead writes xn, so stage in the other buffer.
    B16* rh = kept || keepPair ? nullptr : reinterpret_cast<B16*>(LF_EF2_CONF_SUM ? xn : zc);
    float* prodR = nullptr; B16* stageR = nullptr;
    if (keepPair) { s = nullptr; singles(); prodR = scratch<float>("cf.prodc", per * C); stageR = reinterpret_cast<B16*>(prodR); }
    for (size_t p0 = 0; p0 < P; p0 += per) {
      size_t n = std::min(per, P - p0);
      const B16* rs = nullptr;
      if (keepPair) buildRows(p0, n, zc, prodR);
      else {
        rs = resid + p0 * C;
        if (rh) { CK(cudaMemcpyAsync(rh, rs, n * C * 2, cudaMemcpyHostToDevice, STREAM)); rs = rh; }
      }
      confPairSum(stack + p0 * C, rs, zc, xn, stageR, n * C);
      gemm(zc, F("confidence/poolingAttention"), score, n, C, 1);
      rowPoolK<<<(unsigned)(n / T), 256, 0, STREAM>>>(zc, score, pooled16 + (p0 / T) * C, T, C);
      float* paeDst = streamPae ? paeChunk : paeL16 + p0 * pb;
      if (M.has("f/confidence/paeNorm/scale")) {
        layerNorm(zc, xn, n, C, F("confidence/paeNorm/scale"), F("confidence/paeNorm/offset"));
        gemm(xn, F("confidence/pae"), paeDst, n, C, pb);
      } else gemm(zc, F("confidence/pae"), paeDst, n, C, pb);
      if (streamPae) reducePaeChunk(paeChunk, tmChunk, tmIChunk, (int)(p0 / T), (int)(n / T));
    }
    CK(cudaStreamSynchronize(STREAM));
    if (ownedResid) { CK(cudaFree(ownedResid)); ownedResid = nullptr; }
    if (ownedStack) { CK(cudaFree(ownedStack)); ownedStack = nullptr; }
    releaseScratch({ "cf.zc", "cf.xn", "cf.scoreRows", "cf.prodc",
                     "cf.paeRows", "cf.tmRows1", "cf.tmInterfaceRows" });
    if (streamPae) paeDone = true;
  }
  float* ownedZ = (!shared && zTrunk && !inPlace) ? dalloc(P * C) : nullptr;
  struct OwnedZGuard {
    float*& p;
    ~OwnedZGuard() noexcept { PAIR16 = false; if (p) { (void)cudaStreamSynchronize(STREAM); (void)cudaFree(p); p = nullptr; } }
  } ownedZGuard{ownedZ};
  float* z = shared ? shared->pair : !zTrunk ? nullptr : inPlace ? const_cast<float*>(zTrunk) : ownedZ;
  if (zTrunk) {
  float* base = shared ? const_cast<float*>(zTrunk) : z;
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));
  if (build) {
  if (C == 256) {
    confZNorm256K<<<(unsigned)((P + 7) / 8), 256, 0, STREAM>>>(
        zTrunk, base, F("confidence/zNorm/scale"), F("confidence/zNorm/offset"),
        relIdx(), BONDS, F("featuriser/tokenBonds"), r, c, 0, P, T, false);
  } else {
    layerNorm(zTrunk, base, P, C, F("confidence/zNorm/scale"), F("confidence/zNorm/offset"));
    confZK<<<blocks(P * C), 256, 0, STREAM>>>(base, relIdx(), BONDS, F("featuriser/tokenBonds"), r, c, T, C);
  }
  float* prod = scratch<float>("cf.prod", chunk * C);
  for (size_t p0 = 0; p0 < P; p0 += chunk) {
    size_t n = std::min(chunk, P - p0);
    outerProductK<<<blocks((C & 3) == 0 ? n * (size_t)(C >> 2) : n * C), 256, 0, STREAM>>>(l, rr, prod, p0, n, T, C);
    gemm(prod, F("confidence/sToZProdOut"), base + p0 * C, n, C, C, 1.f);
  }
  if (shared) shared->built = true;
  }
  const bool p16Conf = !tight && !check && ef2Pair16(T, C);
  __nv_bfloat16* p16 = p16Conf ? scratch<__nv_bfloat16>("ef2.p16", P * C) : nullptr;
  distanceEmbedK<<<blocks(P * 32), 256, 0, STREAM>>>(base, z, xDevice, Idev("distogram_atom_idx"), F("confidence/boundaries"),
    (int)M.len("f/confidence/boundaries"), F("confidence/distanceEmbedding"), T, C, p16);
  // z + trunk(z) - on a card short of room z waits in pinned host memory while the blocks run on it in place,
  // then comes back a chunk at a time and is added (the same sum: one more pair-sized tensor not on the card)
  float* mask = scratch<float>("trunk.mask", P);
  fillK<<<blocks(P), 256, 0, STREAM>>>(mask, 1.f, P);
  tri90::ONES_MASK = mask; tri90::invalidateZeroPlane();     // (as foldingTrunk: a mask the Hopper kernels need not read, and the 8-bit planes' padding afresh)
  if (p16Conf) {
    PAIR16 = true;
    for (int b = 0; M.has("f/confidence/blocks/" + std::to_string(b) + "/pairTransition/transition1"); ++b)
      trunkBlock(reinterpret_cast<float*>(p16), mask, T, C, "confidence/blocks", b);
    PAIR16 = false;
#if LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
    if (ef2tr12::overflowed()) {
      fprintf(stderr, "warning: EF2 projection overflowed in confidence head, retrying with float sums\n");
      ef2tr12::OVF_OFF = true;
      size_t n = P * C;
      ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(z, p16, n);
      tri90::ONES_MASK = mask; tri90::invalidateZeroPlane();
      PAIR16 = true;
      for (int b = 0; M.has("f/confidence/blocks/" + std::to_string(b) + "/pairTransition/transition1"); ++b)
        trunkBlock(reinterpret_cast<float*>(p16), mask, T, C, "confidence/blocks", b);
      PAIR16 = false;
    }
#endif
    size_t n = P * C;
    ef2AddBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(z, p16, n);
  } else {
    float* stack = tight ? z : scratch<float>("trunk.stack", P * C);
    static LF_TLS float* heldBuf = nullptr; static LF_TLS size_t heldHave = 0;     // (pinned, kept for the thread, grown as needed)
    if (tight && heldHave < P * C) {
      if (heldBuf) {
        CK(cudaFreeHost(heldBuf));
        heldBuf = nullptr;
        heldHave = 0;
      }
      if (cudaMallocHost(&heldBuf, P * C * 4) != cudaSuccess) {
        fprintf(stderr, "cannot pin %.2f GB of host memory for the confidence head's residual\n", P * C * 4 / 1e9); lfExit(1);
      }
      heldHave = P * C;
    }
    float* held = tight ? heldBuf : nullptr;
    if (tight) CK(cudaMemcpyAsync(held, z, P * C * 4, cudaMemcpyDeviceToHost, STREAM));
    else CK(cudaMemcpyAsync(stack, z, P * C * 4, cudaMemcpyDeviceToDevice, STREAM));
    for (int b = 0; M.has("f/confidence/blocks/" + std::to_string(b) + "/pairTransition/transition1"); ++b)
      trunkBlock(stack, mask, T, C, "confidence/blocks", b);
#if LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
    // The FP32 pair can also take the triangle's half-sum kernel. The
    // original residual is either parked on the host or still in z.
    if (ef2tr12::overflowed()) {
      fprintf(stderr, "warning: EF2 projection overflowed in confidence head, retrying with float sums\n");
      ef2tr12::OVF_OFF = true;
      CK(cudaMemcpyAsync(stack, tight ? held : z, P * C * sizeof(float),
                         tight ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, STREAM));
      tri90::ONES_MASK = mask; tri90::invalidateZeroPlane();
      for (int b = 0; M.has("f/confidence/blocks/" + std::to_string(b) + "/pairTransition/transition1"); ++b)
        trunkBlock(stack, mask, T, C, "confidence/blocks", b);
    }
#endif
    if (tight) {
      releaseScratch({ "ftri.", "ftr.", "trib." });
      float* back = scratch<float>("cf.back", chunk * C);
      for (size_t p0 = 0; p0 < P; p0 += chunk) {
        size_t n = std::min(chunk, P - p0);
        CK(cudaMemcpyAsync(back, held + p0 * C, n * C * 4, cudaMemcpyHostToDevice, STREAM));
        addK<<<ef2Vec4Blocks(n * C), 256, 0, STREAM>>>(z + p0 * C, back, n * C);
      }
    } else {
      addK<<<ef2Vec4Blocks(P * C), 256, 0, STREAM>>>(z, stack, P * C);
    }
  }
  }
  // single by row-attention pooling
  float* pooled = pooled16 ? pooled16 : scratch<float>("cf.pooled", (size_t)T * C);
  float* single = scratch<float>("cf.single", (size_t)T * Cs);
  if (!pooled16) {
    float* score = scratch<float>("cf.score", P);
    gemm(z, F("confidence/poolingAttention"), score, P, C, 1);
    rowPoolK<<<T, 256, 0, STREAM>>>(z, score, pooled, T, C);
  }
  gemm(pooled, F("confidence/poolingOutput"), single, T, C, Cs);
  // pLDDT per atom (a table a slot: the atom's position within its token, clamped)
  int bins = (int)dimOf("f/confidence/plddtWeight", 2), slots = (int)dimOf("f/confidence/plddtWeight", 0);
  std::vector<int> a2t(A), slot(A);
  CK(cudaMemcpy(a2t.data(), Idev("atom_to_token"), A * 4, cudaMemcpyDeviceToHost));
  for (int a = 0, k = 0; a < A; ++a) { if (a > 0 && a2t[a] != a2t[a - 1]) k = 0; slot[a] = std::min(k++, slots - 1); }
  int* dSlot = scratch<int>("cf.slot", A);
  CK(cudaMemcpyAsync(dSlot, slot.data(), (size_t)A * 4, cudaMemcpyHostToDevice, STREAM));
  float* pa = scratch<float>("cf.pa", A);
  layerNorm(single, single, T, Cs, F("confidence/plddtNorm/scale"), F("confidence/plddtNorm/offset"));
  plddtAtomK<<<A, 64, 0, STREAM>>>(single, Idev("atom_to_token"), dSlot, F("confidence/plddtWeight"), pa, A, Cs, bins);
  // PAE logits and PAE / pTM / ipTM reductions
  float* paeL = nullptr;
  if (!paeDone) {
    if (streamPae) {
      const bool hasPaeNorm = M.has("f/confidence/paeNorm/scale");
      const int rb = std::min<int>(T, (int)std::max<size_t>(1, ((size_t)64 << 20) / ((size_t)T * (size_t)(hasPaeNorm ? C : pb) * 4)));
      const size_t per = (size_t)rb * T;
      paeD = scratch<float>("cf.paeOut", P);
      rowsD = scratch<double>("cf.tmRows", (size_t)2 * T);
      dRows = scratch<double>("cf.tmChainRows", (size_t)T * nc);
      if (pairScores) dRowsGlobal = scratch<double>("cf.tmGlobalRows", (size_t)T * nc);
      float* paeChunk = scratch<float>("cf.paeRows", per * pb);
      float* tmChunk = scratch<float>("cf.tmRows1", per);
      float* tmIChunk = scratch<float>("cf.tmInterfaceRows", per);
      float* zn = hasPaeNorm ? scratch<float>("cf.paeIn", per * C) : nullptr;
      for (int i0 = 0; i0 < T; i0 += rb) {
        const int b = std::min(rb, T - i0);
        const size_t p0 = (size_t)i0 * T, n = (size_t)b * T;
        if (hasPaeNorm) {
          layerNorm(z + p0 * C, zn, n, C, F("confidence/paeNorm/scale"), F("confidence/paeNorm/offset"));
          gemm(zn, F("confidence/pae"), paeChunk, n, C, pb);
        } else {
          gemm(z + p0 * C, F("confidence/pae"), paeChunk, n, C, pb);
        }
        reducePaeChunk(paeChunk, tmChunk, tmIChunk, i0, b);
      }
      if (tight) releaseScratch({ "cf.paeIn", "cf.paeRows", "cf.tmRows1", "cf.tmInterfaceRows" });
      paeDone = true;
    } else {
      paeL = paeL16 ? paeL16 : scratch<float>("cf.pae", P * pb);
      if (paeL16) {}
      else if (M.has("f/confidence/paeNorm/scale")) {
        // the released heads LayerNorm the pair in front of the PAE projection (pae_ln); a chunk of rows at a time
        size_t per = std::max<size_t>(1, std::min(P, ((size_t)64 << 20) / (4 * (size_t)C)));
        float* zn = scratch<float>("cf.paeIn", per * C);
        for (size_t p0 = 0; p0 < P; p0 += per) {
          size_t n = std::min(per, P - p0);
          layerNorm(z + p0 * C, zn, n, C, F("confidence/paeNorm/scale"), F("confidence/paeNorm/offset"));
          gemm(zn, F("confidence/pae"), paeL + p0 * pb, n, C, pb);
        }
      } else {
        gemm(z, F("confidence/pae"), paeL, P, C, pb);
      }
    }
  }
  Confidence out;
  out.plddtAtom = download(pa, A);
  std::vector<float> mask_ = download(W("atom_mask"), A);
  out.plddtToken.assign(T, 0.f);
  std::vector<float> cnt(T, 0.f);
  double wsum = 0, wtot = 0;
  for (int a = 0; a < A; ++a) {
    out.plddtToken[a2t[a]] += out.plddtAtom[a] * mask_[a]; cnt[a2t[a]] += mask_[a];
    wsum += out.plddtAtom[a] * mask_[a]; wtot += mask_[a];
  }
  for (int t = 0; t < T; ++t) out.plddtToken[t] /= std::max(cnt[t], 1e-6f);
  out.meanPlddt = wsum / (wtot + 1e-8);
  // PAE and pTM / ipTM, on the device (the logits were 17 MB to download at 261 tokens and 4.4 M
  // exponentials on the host: 50 of the head's 62 ms)
  if (!paeDone) {
    paeD = scratch<float>("cf.paeOut", P);
    float* tmD = scratch<float>("cf.tm", P);
    rowsD = scratch<double>("cf.tmRows", (size_t)2 * T);
    float* tmI = scratch<float>("cf.tmInterface", P);
    if (LF_EF2_FUSE_PAE_TM) {
      paeInterfaceK<<<blocks(P), 256, 0, STREAM>>>(paeL, paeD, tmD, tmI, P, 0, T, pb, width, d0, it.chainOf, nc, it.tables);
    } else {
      paeK<<<blocks(P), 256, 0, STREAM>>>(paeL, paeD, tmD, P, pb, width, d0);
      tmInterfaceK<<<blocks(P), 256, 0, STREAM>>>(paeL, tmI, P, 0, T, pb, it.chainOf, nc, it.tables);
    }
    tmRowsK<<<T, 256, 0, STREAM>>>(tmD, Idev("asym_id"), rowsD, T);
    dRows = scratch<double>("cf.tmChainRows", (size_t)T * nc);
    if (pairScores) {
      tmChainRowsK<<<T, 256, nc * sizeof(double), STREAM>>>(tmD, it.chainOf, dRows, T, nc, 0);
      out.pairChainsIptm = pairChainsIptm(it.L, dRows);
    }
    tmChainRowsK<<<T, 256, nc * sizeof(double), STREAM>>>(tmI, it.chainOf, dRows, T, nc, 0);
  }
  out.pae = download(paeD, P);
  if (paeDone && pairScores) out.pairChainsIptm = pairChainsIptm(it.L, dRowsGlobal);
  out.tmChainRows.resize((size_t)T * nc);
  CK(cudaMemcpy(out.tmChainRows.data(), dRows, out.tmChainRows.size() * 8, cudaMemcpyDeviceToHost));
  out.atomToken = a2t; out.atomMask = mask_;
  std::vector<double> rows(2 * T);
  CK(cudaMemcpy(rows.data(), rowsD, rows.size() * 8, cudaMemcpyDeviceToHost));
  double ptm = -1e30, iptm = -1e30;
  for (int i = 0; i < T; ++i) { ptm = std::max(ptm, rows[2 * i]); iptm = std::max(iptm, rows[2 * i + 1]); }
  out.ptm = ptm; out.iptm = iptm;
  if (check) {
    checkOracle("confidence pLDDT per atom", pa, A, "o/conf/plddt_per_atom");
    checkOracle("confidence PAE logits", paeL, P * pb, "o/conf/pae_logits");
    if (M.has("o/conf/ptm")) printf("  pTM %.6f against the oracle's %.6f\n", out.ptm, M.f("o/conf/ptm")[0]);
  }
  if (ownedZ) { CK(cudaFree(ownedZ)); ownedZ = nullptr; }
  return out;
}
#else
;
#endif

// AlphaFold 3's confidence files beside the PDB, in af3's layout (its sampler.cuh) so one reader
// takes all three ports: <stem>_confidences.json - the expected PAE, token_plddts (the head's own pooling
// of its atoms), the token layout (chain letters from asym_id, residue numbers from residue_index) - and
// <stem>_summary_confidences.json (pTM, ipTM for a complex, mean pLDDT). Atom pLDDTs are the PDB's B factors.
inline std::string confidenceStem(const std::string& pdb) {
  return pdb.size() > 4 && (pdb.substr(pdb.size() - 4) == ".pdb" || cifPath(pdb))
           ? pdb.substr(0, pdb.size() - 4) : pdb;
}
// contacts: matrixText2's pieces, one text for every sample. paeFrom: a sample's --out already written with these confidences,
// whose _confidences.json (it names no file) is copied rather than formatted again
LF_ONCE_EF2H void writeConfidences(const std::string& pdb, int T, const Confidence& conf, const std::vector<std::string>& contacts,
                             const OutputFeatures& ft, const std::string& paeFrom = "", bool detail = true)
#if LF_BODY_EF2H
{
#if !LF_EF2_FAST_POST
  // Use the same missing-value convention for the individual scores and the per-chain lists.
  auto num = [](FILE* g, double v, int digits = 4) {
    if (std::isfinite(v)) fprintf(g, "%.*f", digits, v);
    else fputs("null", g);
  };
#endif
  const std::string stem = confidenceStem(pdb);
  const std::vector<int>&asym = ft.asym, &res = ft.res;
  auto chainId = [](int a) { return chainLabel(a); };   // (the job's own ids: structure.h)
  bool chains = false; for (int t = 1; t < T; ++t) chains |= asym[t] != asym[0];
  int first = *std::min_element(asym.begin(), asym.end());     // (EF2 counts chains and residues from 0;
                                                               //  the PDB from A and 1)
  std::error_code copied = std::make_error_code(std::errc::no_such_file_or_directory);
  if (!paeFrom.empty()) std::filesystem::copy_file(confidenceStem(paeFrom) + "_confidences.json", stem + "_confidences.json",
                                                   std::filesystem::copy_options::overwrite_existing, copied);
  FILE* f;
  if (detail && copied) {
  f = openOut(stem + "_confidences.json", "w");
  {
    auto put = [&](const std::string& s) { fwrite(s.data(), 1, s.size(), f); };
    put("{\"pae\": ");
    for (const auto& s : matrixText2(conf.pae.data(), T)) put(s);
    if (!contacts.empty()) { put(",\n \"contact_probs\": "); for (const auto& s : contacts) put(s); }
  }
#if LF_EF2_FAST_POST
  const std::string tail = ef2_post::buildConfidencesTail(T, conf.plddtToken, asym, first, res, ft.number, chainId);
  fwrite(tail.data(), 1, tail.size(), f);
#else
  fprintf(f, ",\n \"token_plddts\": [");
  for (int i = 0; i < T; ++i) {
    if (i) fputs(", ", f);
    num(f, 100.f * conf.plddtToken[i], 2);
  }
  fprintf(f, "],\n \"token_chain_ids\": [");
  for (int i = 0; i < T; ++i) fprintf(f, "%s\"%s\"", i ? ", " : "", chainId(asym[i] - first + 1).c_str());
  fprintf(f, "],\n \"token_res_ids\": [");
  for (int i = 0; i < T; ++i) fprintf(f, "%s%d", i ? ", " : "", ft.number.empty() ? res[i] + 1 : ft.number[i]);
  fprintf(f, "]}\n");
#endif
  closeOut(f, stem + "_confidences.json");
  }
  // 🔴 THE CHAIN-LEVEL FIELDS, AS ALPHAFOLD 3 DEFINES THEM (cpp/featurise/ptm.h, every port's): chain_pair_iptm off
  // its INTERFACE term (d0 from the pair's own chains, tmInterfaceK - summed per chain on the device), anchored on the
  // tokens with frames; chain_ptm its diagonal; chain_iptm the mean of a chain's row (iptm_xchain). ESM's own reference
  // has none of these (its pair_chains_iptm is directional and on the global term), so the AF3-named fields mean
  // AF3's; pTM and ipTM stay ESMFold2's (every token an anchor, d0 from every token)
  const ptm::Layout L = ptm::layout(asym.data(), nullptr, T);
  const int nc = L.nc();
  const std::vector<int>& chainOf = L.of;
  if (conf.tmChainRows.size() != (size_t)T * nc) throw std::runtime_error("the confidence head returned no per-chain TM sums");
  std::vector<char> frame;
  {   // a NONPOLYMER token (ESM's mol_type 3) is one atom: its reference position the frame rule's
    const int A = (int)conf.atomToken.size();
    std::vector<int> lig(T); std::vector<float> pos((size_t)T * 3, 0.f);
    std::vector<char> live(T, 0);
    const std::vector<int>& mol = ft.mol; const std::vector<float>& refPos = ft.refPos;
    for (int t = 0; t < T; ++t) lig[t] = mol[t] == 3;
    for (int a2 = 0; a2 < A; ++a2) {
      const int t = conf.atomToken[a2];
      if (t < 0 || t >= T || live[t] || !(conf.atomMask[a2] > 0)) continue;
      for (int d = 0; d < 3; ++d) pos[(size_t)t * 3 + d] = refPos[(size_t)a2 * 3 + d];
      live[t] = 1;
    }
    frame = ptm::frameMask(T, lig.data(), asym.data(), res.data(), pos.data(), live.data());
  }
  const ptm::Chains cs = ptm::reduceRows(conf.tmChainRows.data(), T, L, frame.data());
#if !LF_EF2_FAST_POST
  auto list = [&](FILE* g, const char* key, const std::vector<double>& v) {
    fprintf(g, "\"%s\": [", key);
    for (int a = 0; a < (int)v.size(); ++a) { if (a) fprintf(g, ", "); num(g, v[a]); }
    fprintf(g, "], ");
  };
#endif
  if (!conf.pairChainsIptm.empty()) {
    writeNpy(stem + "_plddt.npy", conf.plddtToken, {(size_t)T});
    writeNpy(stem + "_pae.npy", conf.pae, {(size_t)T, (size_t)T});
    writeNpy(stem + "_ptm.npy", {(float)conf.ptm}, {});
    writeNpy(stem + "_iptm.npy", {(float)conf.iptm}, {});
    writeNpy(stem + "_pair_chains_iptm.npy", conf.pairChainsIptm, {(size_t)nc, (size_t)nc});
  }
  f = openOut(stem + "_summary_confidences.json", "w");
#if LF_EF2_FAST_POST
  const std::vector<double> paeMin = ef2_post::chainPairPaeMinParallel(conf.pae.data(), T, nc, chainOf, frame);
  const bool hasChainPlddt = conf.atomToken.size() == conf.plddtAtom.size();
  std::vector<double> chainPlddt;
  if (hasChainPlddt) chainPlddt = ef2_post::computeChainPlddt(conf.atomToken, conf.plddtAtom, conf.atomMask, chainOf, nc);
  const std::string summary = ef2_post::buildSummaryJson({nc, cs.ptm, cs.iptm, cs.pair, paeMin, hasChainPlddt, chainPlddt,
                                                          conf.ptm, chains, conf.iptm, conf.meanPlddt});
  fwrite(summary.data(), 1, summary.size(), f);
#else
  fprintf(f, "{");
  {
    const std::vector<double>& chainPtm = cs.ptm; const std::vector<double>& chainIptm = cs.iptm;
    list(f, "chain_ptm", chainPtm);
    if (nc > 1) list(f, "chain_iptm", chainIptm);
    fprintf(f, "\"chain_pair_iptm\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, cs.pair[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "], ");
  }
  {
    const auto mn = ef2_output::chainPairPaeMin(conf.pae.data(), T, nc, chainOf, frame);
    fprintf(f, "\"chain_pair_pae_min\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, mn[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "], ");
  }
  if (conf.atomToken.size() == conf.plddtAtom.size()) {
    std::vector<double> sum(nc, 0), cnt(nc, 0), plddt(nc, NAN);
    for (size_t a = 0; a < conf.atomToken.size(); ++a) {
      int c = chainOf[conf.atomToken[a]];
      sum[c] += 100.0 * conf.plddtAtom[a] * conf.atomMask[a]; cnt[c] += conf.atomMask[a];
    }
    for (int c = 0; c < nc; ++c) if (cnt[c] > 0) plddt[c] = sum[c] / cnt[c];
    list(f, "chain_plddt", plddt);
  }
  fputs("\"ptm\": ", f); num(f, conf.ptm);
  fputs(", \"iptm\": ", f);
  if (chains) num(f, conf.iptm);
  else fputs("null", f);
  fputs(", \"mean_plddt\": ", f); num(f, 100 * conf.meanPlddt, 2);
  fputs("}\n", f);
#endif
  closeOut(f, stem + "_summary_confidences.json");
}
#else
;
#endif
