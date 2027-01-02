// The confidence head: pLDDT, PAE, PDE. Transcribed from cpu/af3/confidence/confidence.js.
// f32 throughout - the WebGPU head pins f32 too, for accuracy, and it is four blocks.
#pragma once
#include "h90_api.h"
#include "kshard.h"
#include "trunk.cuh"
#include "atom.cuh"
#include "frames.cuh"
#include "matrixjson.cuh"
#include <functional>
#include <future>
#include <random>
#include <thread>

#ifndef LF_PAE_INTER90
#define LF_PAE_INTER90 1
#endif
#ifndef LF_CONF_TM_GPU
#define LF_CONF_TM_GPU 1
#endif
#ifndef LF_CHAI1_CONF_DEFER
#define LF_CHAI1_CONF_DEFER 1
#endif
#ifndef LF_CONF_FUSE
#define LF_CONF_FUSE 0
#endif
#if LF_CONF_FUSE
#include "paefused.cuh"
#endif

inline bool confidenceGpuTm(int n) { return LF_CONF_TM_GPU && n > 0 && n <= 16384; }
// The host deferred layout carries only the global and chain terms. Chai's
// extra ipTM needs row reduction on the device, even when deferral is enabled.
inline bool confidenceDeferChai(int n) { return LF_CHAI1_CONF_DEFER && confidenceGpuTm(n); }

#if LF_BODY_H
namespace gout90 {
LF_H90_LAUNCH(void tu_launchPaeFused90(const void* pair, const half* wKm, const float* gm, const float* bt, const float* mask,
                         const float* centres, const float* perBin, const int* chainOf, const float* tables,
                         float* paeOut, float* tmOut, float* tmChainOut, size_t pairs, int n, int nc, int sms, cudaStream_t stream));
#if LF_PAE_INTER90
LF_H90_TRY(bool tu_paeInter90Ready());
LF_H90_LAUNCH(void tu_launchPaeInterFused90(const void* pair, const __nv_bfloat16* wIntra, const __nv_bfloat16* wInter,
                              const float* mask, const float* centres, const float* perBin,
                              const int* asymOf, const int* chainOf, const float* tables,
                              float* paeOut, float* tmOut, float* tmChainOut,
                              size_t pairs, int n, int nc, int sms, cudaStream_t stream));
#endif
}

// pair[i][j] += left[j] + right[i] + W_dgram[bin(|b_i - b_j|^2)] * mask
// (Wdist: protenix2's second, unbinned distance term - a bias-free projection of the raw distance)
// the distogram bin of each pair (-1: none) and its squared distance, once a pair rather than once a
// channel (a 39-step double-precision search per element was 24 ms of a 1044-token fold)
__global__ void confidenceBinK(const float* beta, int n, int bins, float dmin, float dmax, bool caBins, int* binOut,
                               float* sqOut, bool chaiBins = false)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int i = (int)(ij / n), j = (int)(ij % n);
  float sq = 0;
  for (int k = 0; k < 3; ++k) { float d = beta[i * 3 + k] - beta[j * 3 + k]; sq += d * d; }
  int bin = -1;
  if (chaiBins) {
    // chai-1's: 16 bins, how many of 15 evenly spaced bounds from 3.375 to 21.375 the distance (+1e-10) is past
    float distance = sqrtf(sq + 1e-10f);
    bin = 0;
    for (int at = 0; at < bins - 1; ++at) bin += distance > 3.375f + at * (18.f / (bins - 2));
  } else if (caBins) {
    // rf3's: the bin is how many of `bins - 1` evenly spaced bounds the (real, +1e-10) distance is past
    double distance = sqrt((double)sq + 1e-10);
    bin = (int)((distance - dmin) * ((bins - 1) / (double)(dmax - dmin)));
    if (bin < 0) bin = 0;
    else if (bin > bins - 1) bin = bins - 1;
    while (bin > 0 && !(distance > dmin + (bin - 1) * ((double)(dmax - dmin) / (bins - 1)))) --bin;
    while (bin < bins - 1 && distance > dmin + bin * ((double)(dmax - dmin) / (bins - 1))) ++bin;
  } else {
    double dist = sqrt((double)sq);
    int b0 = (int)((dist - dmin) * ((bins - 1) / (double)(dmax - dmin)));
    if (b0 < 0) b0 = 0;
    else if (b0 >= bins) b0 = bins - 1;
    for (int d = -1; d <= 1; ++d) {
      int b = b0 + d;
      if (b < 0 || b >= bins) continue;
      double lo = dmin + (double)(dmax - dmin) * b / (bins - 1), hi = dmin + (double)(dmax - dmin) * (b + 1) / (bins - 1);
      double lower = lo * lo, upper = b + 1 < bins ? hi * hi : 1e8;
      if (sq > lower && sq < upper) { bin = b; break; }
    }
  }
  binOut[ij] = bin; sqOut[ij] = sq;
}
#else
;
#endif
template <class PT = float>
__global__ void confidencePairInitK(float* pair, const float* left, const float* right, const int* binOf,
                                    const float* sqOf, const float* pairMask, const float* Wd, int n, int C,
                                    const float* Wdist, bool caBins, bool unmasked = false, size_t t0 = 0, size_t tEnd = 0)
#if LF_OWN(0)
{
  size_t end = tEnd ? tEnd : (size_t)n * n * C;
  if ((C & 3) == 0 && (t0 & 3) == 0 && (end & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (end >> 2)) return;
    size_t c4 = (size_t)(C >> 2), ij = t4 / c4;
    int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    float4 l = *(const float4*)(left + (size_t)j * C + c);
    float4 r = *(const float4*)(right + (size_t)i * C + c);
    float4 v = make_float4(l.x + r.x, l.y + r.y, l.z + r.z, l.w + r.w);
    int bin = binOf[ij];
    if (bin >= 0) {
      float m = unmasked ? 1.f : pairMask[ij];
      float4 wd = *(const float4*)(Wd + (size_t)bin * C + c);
      v.x += wd.x * m; v.y += wd.y * m; v.z += wd.z * m; v.w += wd.w * m;
    }
    if (!caBins && Wdist) {
      float dist = sqrtf(sqOf[ij] + 1e-10f);
      float4 wdi = *(const float4*)(Wdist + c);
      v.x += dist * wdi.x; v.y += dist * wdi.y; v.z += dist * wdi.z; v.w += dist * wdi.w;
    }
    float4 p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;     // ([t0, tEnd): a sharded pair's held rows)
  if (t >= end) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  float v = left[(size_t)j * C + c] + right[(size_t)i * C + c];
  int bin = binOf[ij];
  if (bin >= 0) v += Wd[(size_t)bin * C + c] * (unmasked ? 1.f : pairMask[ij]);
  if (!caBins && Wdist) v += sqrtf(sqOf[ij] + 1e-10f) * Wdist[c];
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + v);
}
#else
;
#endif
// Direct BF16 C=128 pair init: 1 warp per (i,j) pair (4 adjacent channels/lane), reading trunkPair once and
// writing conf.pair once (eliminates the D2D pair copy; binOf/sqOf computed in parallel by confidenceBinK).
__global__ void confidencePairInitDirect128K(float* __restrict__ dstPair, const float* __restrict__ srcPair,
                                             const float* __restrict__ left, const float* __restrict__ right,
                                             const int* __restrict__ binOf, const float* __restrict__ sqOf,
                                             const float* __restrict__ pairMask, const float* __restrict__ Wd,
                                             const float* __restrict__ Wdist, int n, bool caBins, bool unmasked)
#if LF_OWN(0)
{
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t ij = ((size_t)blockIdx.x << 3) + (size_t)warp;
  if (ij >= (size_t)n * n) return;
  const int i = (int)(ij / n), j = (int)(ij % n);
  const int c = lane << 2;
  const float4 l = __ldg(reinterpret_cast<const float4*>(left + (size_t)j * 128 + c));
  const float4 r = __ldg(reinterpret_cast<const float4*>(right + (size_t)i * 128 + c));
  float4 v = make_float4(l.x + r.x, l.y + r.y, l.z + r.z, l.w + r.w);
  const int bin = __ldg(binOf + ij);
  if (bin >= 0) {
    const float m = unmasked ? 1.f : __ldg(pairMask + ij);
    const float4 wd = __ldg(reinterpret_cast<const float4*>(Wd + (size_t)bin * 128 + c));
    v.x += wd.x * m; v.y += wd.y * m; v.z += wd.z * m; v.w += wd.w * m;
  }
  if (!caBins && Wdist) {
    const float dist = sqrtf(__ldg(sqOf + ij) + 1e-10f);
    const float4 wdi = __ldg(reinterpret_cast<const float4*>(Wdist + c));
    v.x += dist * wdi.x; v.y += dist * wdi.y; v.z += dist * wdi.z; v.w += dist * wdi.w;
  }
  const float4 p = pairLd4<P16>(srcPair, (ij << 7) + c);
  pairSt4<P16>(dstPair, (ij << 7) + c, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
}
#else
;
#endif
// AlphaFold 3's interface TM term (confidence_head.py's tmscore_adjusted_pae, its second): the same expectation of
// 1 / (1 + (e / d0)^2) over the PAE distribution as the global term, with d0 from the pair's own chains - the chain's
// tokens on the diagonal, the two chains' summed off it - in place of every token's. chain_pair_iptm (and chain_ptm,
// its diagonal) are reduced from it, pTM and ipTM from the global one. A table of the bins' weights a chain pair
// (chainTmTables); out[r] and logits [rows, bins] the pairs r0 + r of the n x n; chainOf -1: a padded token
__global__ void tmChainK(const float* logits, float* out, size_t rows, size_t r0, int n, int bins, const int* chainOf,
                         int nc, const float* tables)
#if LF_OWN(0)
{
  const size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const size_t p = r0 + r;
  const int a = chainOf[p / n], b = chainOf[p % n];
  if (a < 0 || b < 0) { out[r] = 0.f; return; }
  const float* l = logits + r * bins;
  const float* t = tables + ((size_t)a * nc + b) * bins;
  float mx = -INFINITY;
  for (int k = 0; k < bins; ++k) mx = fmaxf(mx, l[k]);
  float total = 0.f, w = 0.f;
  for (int k = 0; k < bins; ++k) { const float e = expf(l[k] - mx); total += e; w += e * t[k]; }
  out[r] = w / total;
}
#else
;
#endif
// Fused PAE expectation + global TM term + per-chain interface TM term for 64-bin non-symmetric logits:
// one pass over [rows, 64] logits with float4 loads (exact same arithmetic as expectationK + tmChainK).
__global__ void expectationTmChain64K(const float* __restrict__ logits, float* __restrict__ paeOut,
                                      const float* __restrict__ mask, size_t rows, size_t r0, int n,
                                      const float* __restrict__ centres, float* __restrict__ tmOut,
                                      const float* __restrict__ perBin, float* __restrict__ tmChainOut,
                                      const int* __restrict__ chainOf, int nc, const float* __restrict__ tables)
#if LF_OWN(0)
{
  const size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float4* l0 = reinterpret_cast<const float4*>(logits + r * 64);
  float mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    float4 a = l0[k];
    mx = fmaxf(mx, a.x); mx = fmaxf(mx, a.y); mx = fmaxf(mx, a.z); mx = fmaxf(mx, a.w);
  }
  const size_t p = r0 + r;
  const int ca = chainOf[p / n], cb = chainOf[p % n];
  const bool hasChain = (ca >= 0 && cb >= 0);
  const float4* c1 = reinterpret_cast<const float4*>(centres);
  const float4* c2 = reinterpret_cast<const float4*>(perBin);
  const float4* ct = hasChain ? reinterpret_cast<const float4*>(tables + ((size_t)ca * nc + cb) * 64) : nullptr;
  float total = 0.f, weighted = 0.f, weighted2 = 0.f, wChain = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    float4 a = l0[k], c = c1[k], d = c2[k];
    float p0 = expf(a.x - mx); total += p0; weighted += p0 * c.x; weighted2 += p0 * d.x;
    float p1 = expf(a.y - mx); total += p1; weighted += p1 * c.y; weighted2 += p1 * d.y;
    float p2 = expf(a.z - mx); total += p2; weighted += p2 * c.z; weighted2 += p2 * d.z;
    float p3 = expf(a.w - mx); total += p3; weighted += p3 * c.w; weighted2 += p3 * d.w;
    if (ct) {
      float4 t = ct[k];
      wChain += p0 * t.x; wChain += p1 * t.y; wChain += p2 * t.z; wChain += p3 * t.w;
    }
  }
  paeOut[r] = weighted / total * (mask ? mask[r] : 1.f);
  tmOut[r] = weighted2 / total;
  tmChainOut[r] = hasChain ? (wChain / total) : 0.f;
}
#else
;
#endif
// expectation over bins of softmax(logits) . centres, optionally symmetrised (logits[ij] + logits[ji])
__global__ void expectationK(const float* logits, float* out, const float* mask, size_t rows, int bins,
                             const float* centres, int symmetricN, float scale,
                             float* out2 = nullptr, const float* centres2 = nullptr)
#if LF_OWN(0)
{
  size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  if (bins == 64) {
    const float4* l0 = reinterpret_cast<const float4*>(logits + r * 64);
    const float4* l1 = symmetricN ? reinterpret_cast<const float4*>(logits + ((r % symmetricN) * symmetricN + (r / symmetricN)) * 64) : nullptr;
    float mx = -INFINITY;
    for (int k = 0; k < 16; ++k) {
      float4 a = l0[k];
      if (l1) { float4 b = l1[k]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
      mx = fmaxf(mx, a.x); mx = fmaxf(mx, a.y); mx = fmaxf(mx, a.z); mx = fmaxf(mx, a.w);
    }
    float total = 0, weighted = 0, weighted2 = 0;
    const float4* c1 = reinterpret_cast<const float4*>(centres);
    const float4* c2 = reinterpret_cast<const float4*>(centres2);
    for (int k = 0; k < 16; ++k) {
      float4 a = l0[k], c = c1[k];
      if (l1) { float4 b = l1[k]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
      float p0 = expf(a.x - mx); total += p0; weighted += p0 * c.x;
      float p1 = expf(a.y - mx); total += p1; weighted += p1 * c.y;
      float p2 = expf(a.z - mx); total += p2; weighted += p2 * c.z;
      float p3 = expf(a.w - mx); total += p3; weighted += p3 * c.w;
      if (out2) {
        float4 d = c2[k];
        weighted2 += p0 * d.x; weighted2 += p1 * d.y; weighted2 += p2 * d.z; weighted2 += p3 * d.w;
      }
    }
    out[r] = weighted / total * scale * (mask ? mask[r] : 1.f);
    if (out2) out2[r] = weighted2 / total * scale;
    return;
  }
  if (bins == 50 && (((uintptr_t)logits | (uintptr_t)centres | (uintptr_t)centres2) & 7) == 0) {
    const float2* l0 = reinterpret_cast<const float2*>(logits + r * 50);
    const float2* l1 = symmetricN ? reinterpret_cast<const float2*>(logits + ((r % symmetricN) * symmetricN + (r / symmetricN)) * 50) : nullptr;
    float mx = -INFINITY;
    for (int k = 0; k < 25; ++k) {
      float2 a = l0[k];
      if (l1) { float2 b = l1[k]; a.x += b.x; a.y += b.y; }
      mx = fmaxf(mx, a.x); mx = fmaxf(mx, a.y);
    }
    float total = 0, weighted = 0, weighted2 = 0;
    const float2* c1 = reinterpret_cast<const float2*>(centres);
    const float2* c2 = reinterpret_cast<const float2*>(centres2);
    for (int k = 0; k < 25; ++k) {
      float2 a = l0[k], c = c1[k];
      if (l1) { float2 b = l1[k]; a.x += b.x; a.y += b.y; }
      float p0 = expf(a.x - mx); total += p0; weighted += p0 * c.x;
      float p1 = expf(a.y - mx); total += p1; weighted += p1 * c.y;
      if (out2) {
        float2 d = c2[k];
        weighted2 += p0 * d.x; weighted2 += p1 * d.y;
      }
    }
    out[r] = weighted / total * scale * (mask ? mask[r] : 1.f);
    if (out2) out2[r] = weighted2 / total * scale;
    return;
  }
  auto at = [&](int b) {
    if (symmetricN == 0) return logits[r * bins + b];
    size_t i = r / symmetricN, j = r % symmetricN;
    return logits[r * bins + b] + logits[(j * symmetricN + i) * bins + b];
  };
  float mx = -INFINITY;
  for (int b = 0; b < bins; ++b) mx = fmaxf(mx, at(b));
  float total = 0, weighted = 0, weighted2 = 0;
  for (int b = 0; b < bins; ++b) {
    float p = expf(at(b) - mx);
    total += p;
    weighted += p * centres[b];
    if (out2) weighted2 += p * centres2[b];
  }
  out[r] = weighted / total * scale * (mask ? mask[r] : 1.f);
  if (out2) out2[r] = weighted2 / total * scale;
}
#else
;
#endif

#endif

inline LF_TLS bool CONF_HALF = false;   // the head's four pairformer blocks in f16
#if LF_BODY_H
// rf3's parameter-free LayerNorm over a WHOLE tensor, real rows only (mask per row), the mean
// and variance over `vendorWidth` columns (wider than C: the extra ones zero, each adding mean^2).
// Deterministic: per-block partials, then one block sums them in order.
// (the pair's element type PT: a bf16 confidence pair, TRUNK_PAIR16; the live rows counted in the same pass - one
// thread counting them over every pair was a serial loop of tokens^2)
template <class PT = float>
__global__ void maskedSumK(const float* x, const float* mask, size_t rows, int C, const double* mean, double* partial,
                           double* livePartial)
#if LF_OWN(0)
{
  __shared__ double red[256], liveRed[256];
  double acc = 0, live = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * C; i += (size_t)gridDim.x * blockDim.x) {
    if (!(mask[i / C] > 0)) continue;
    if (i % C == 0) live += 1;
    double v = pairLd<PT>(x, i);
    if (mean) { v -= *mean; v *= v; }
    acc += v;
  }
  red[threadIdx.x] = acc; liveRed[threadIdx.x] = live; __syncthreads();
  for (int w = blockDim.x / 2; w; w >>= 1) {
    if (threadIdx.x < w) { red[threadIdx.x] += red[threadIdx.x + w]; liveRed[threadIdx.x] += liveRed[threadIdx.x + w]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { partial[blockIdx.x] = red[0]; livePartial[blockIdx.x] = liveRed[0]; }
}
#else
;
#endif
__global__ void globalStatK(const double* partial, const double* livePartial, int parts, int C, int vendorWidth,
                            double* stat, int which)
#if LF_OWN(0)
{
  if (threadIdx.x || blockIdx.x) return;
  double total = 0, live = 0; for (int k = 0; k < parts; ++k) { total += partial[k]; live += livePartial[k]; }
  double count = fmax(live * vendorWidth, 1.0);
  if (which == 0) stat[0] = total / count;                      // the mean
  else {                                                        // 1 / std
    double variance = total + (double)(vendorWidth - C) * live * stat[0] * stat[0];
    stat[1] = 1.0 / sqrt(variance / count + 1e-5);
  }
}
#else
;
#endif
template <class PT = float>
__global__ void applyGlobalNormK(float* x, size_t n, const double* stat)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pairSt<PT>(x, i, (float)((pairLd<PT>(x, i) - stat[0]) * stat[1]));
}
#else
;
#endif
template <class PT = float>
inline void maskedGlobalNorm(float* x, const float* rowMask, size_t rows, int C, int vendorWidth) {
  const int parts = 512;
  double* partial = scratch<double>("gn.partial", parts); double* stat = scratch<double>("gn.stat", 2);
  double* live = scratch<double>("gn.live", parts);
  maskedSumK<PT><<<parts, 256, 0, STREAM>>>(x, rowMask, rows, C, nullptr, partial, live);
  globalStatK<<<1, 1, 0, STREAM>>>(partial, live, parts, C, vendorWidth, stat, 0);
  maskedSumK<PT><<<parts, 256, 0, STREAM>>>(x, rowMask, rows, C, stat, partial, live);
  globalStatK<<<1, 1, 0, STREAM>>>(partial, live, parts, C, vendorWidth, stat, 1);
  applyGlobalNormK<PT><<<blocks(rows * C), 256, 0, STREAM>>>(x, rows * C, stat);
}
// rf3: left/right += (-mean / std) * (row 0 + row 1) of each absent projection (confidence_head.py target_feat_absent)
__global__ void absentColumnsK(float* left, float* right, const float* wl, const float* wr, const double* stat, int n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * C) return;
  const int c = (int)(t % C);
  const float v = (float)(-stat[0] * stat[1]);
  left[t] += v * wl[c] + v * wl[C + c];
  right[t] += v * wr[c] + v * wr[C + c];
}
#else
;
#endif
__global__ void clampK(float* x, float limit, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = fminf(limit, fmaxf(-limit, x[i]));
}
#else
;
#endif
// boltz2's re-embedded pair (after LN_z and the relative encoding): right[i] + left[j] off the
// normalised s_inputs, its own 64-bin distance embedding (bounds evenly over 2..22 A), the bond
// contact and bond-order terms and the contact conditioning's unspecified constant
// each pair's distance bin, once (in double, as it always was): taken per ELEMENT - C times a pair, a double sqrt
// and a 63-step double comparison loop each - it was 252 ms of one launch on a T4 at 510 tokens, whose FP64 runs at
// 1/32 of its f32
__global__ void reembedBinK(const float* beta, int* binOut, int n)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int i = (int)(ij / n), j = (int)(ij % n);
  double sq = 1e-10;
  for (int k = 0; k < 3; ++k) { double d = (double)beta[i * 3 + k] - beta[j * 3 + k]; sq += d * d; }
  double distance = sqrt(sq);
  int bin = (int)((distance - 2.0) * (62.0 / 20.0));
  if (bin < 0) bin = 0;
  else if (bin > 63) bin = 63;
  while (bin > 0 && !(distance > 2.0 + 20.0 * (bin - 1) / 62)) --bin;
  while (bin < 63 && distance > 2.0 + 20.0 * bin / 62) ++bin;
  binOut[ij] = bin;
}
#else
;
#endif
template <class PT = float>
__global__ void reembedPairK(float* pair, const float* left, const float* right, const int* bins, const float* pairMask,
                             const float* Wd, const float* bonds, const float* orders, const float* wBond,
                             const float* wBondType, const float* unspecified, int n, int C, size_t t0 = 0, size_t tEnd = 0)
#if LF_OWN(0)
{
  // [t0, tEnd): the elements this launch covers (a sharded pair's held rows); tEnd 0, all of them
  size_t end = tEnd ? tEnd : (size_t)n * n * C;
  if ((C & 3) == 0 && (t0 & 3) == 0 && (end & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (end >> 2)) return;
    size_t c4 = (size_t)(C >> 2), ij = t4 / c4;
    int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    int bin = bins[ij];
    int o = orders ? boltzBondType((int)orders[ij]) : 0;
    if (o < 0 || o >= 7) o = 0;
    float pm = pairMask[ij], bnd = bonds ? bonds[ij] : 0.f;
    float4 r = *(const float4*)(right + (size_t)i * C + c), l = *(const float4*)(left + (size_t)j * C + c);
    float4 wd = *(const float4*)(Wd + (size_t)bin * C + c);
    float4 wbt = *(const float4*)(wBondType + (size_t)o * C + c), un = *(const float4*)(unspecified + c);
    float4 v = make_float4(r.x + l.x + wd.x * pm + wbt.x + un.x,
                           r.y + l.y + wd.y * pm + wbt.y + un.y,
                           r.z + l.z + wd.z * pm + wbt.z + un.z,
                           r.w + l.w + wd.w * pm + wbt.w + un.w);
    if (bonds) {
      float4 wb = *(const float4*)(wBond + c);
      v.x += bnd * wb.x; v.y += bnd * wb.y; v.z += bnd * wb.z; v.w += bnd * wb.w;
    }
    float4 p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= end) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  int bin = bins[ij];
  int o = orders ? boltzBondType((int)orders[ij]) : 0;
  if (o < 0 || o >= 7) o = 0;
  float v = right[(size_t)i * C + c] + left[(size_t)j * C + c] + Wd[(size_t)bin * C + c] * pairMask[ij]
          + (bonds ? bonds[ij] * wBond[c] : 0.f) + wBondType[(size_t)o * C + c] + unspecified[c];
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + v);
}
#else
;
#endif
// prod[i][j][e] = a[i][e] b[j][e], rows i0.. of a chunk
__global__ void outerProductRowsK(const float* a, const float* b, float* out, int i0, int rowsI, int n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2);
    if (t >= (size_t)rowsI * n * c4) return;
    int e = (int)(t % c4) << 2; size_t ij = t / c4; int i = i0 + (int)(ij / n), j = (int)(ij % n);
    float4 a4 = *(const float4*)(a + (size_t)i * C + e), b4 = *(const float4*)(b + (size_t)j * C + e);
    *(float4*)(out + (t << 2)) = make_float4(a4.x * b4.x, a4.y * b4.y, a4.z * b4.z, a4.w * b4.w);
    return;
  }
  if (t >= (size_t)rowsI * n * C) return;
  int e = (int)(t % C); size_t ij = t / C; int i = i0 + (int)(ij / n), j = (int)(ij % n);
  out[t] = a[(size_t)i * C + e] * b[(size_t)j * C + e];
}
#else
;
#endif
// boltz2's split pair heads: the inter-chain logits where the two tokens' chains differ
// rows [r0, r0 + cnt) of z + z^T, row-major
template <class PT = float>
__global__ void symmetriseRowsK(const float* z, float* out, size_t r0, size_t cnt, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = r0 + t / C; size_t i = ij / T, j = ij % T;
  out[t] = pairLd<PT>(z, ij * C + c) + pairLd<PT>(z, (j * T + i) * C + c);
}
#else
;
#endif
// the transposed pairs of [r0, r0 + cnt): out[(ij - r0) C + c] = z[ji C + c]
template <class PT = float>
__global__ void transposedRowsK(const float* z, float* out, size_t r0, size_t cnt, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = r0 + t / C; size_t i = ij / T, j = ij % T;
  out[t] = pairLd<PT>(z, (j * T + i) * C + c);
}
#else
;
#endif
// A chunk of contiguous pair rows, optionally summed with the same rows of an already transposed shard.
template <class PT = float>
__global__ void ownRowsK(const float* z, float* out, size_t r0, size_t cnt, int C, const float* other = nullptr)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  size_t i = r0 * C + t;
  float v = pairLd<PT>(z, i);
  out[t] = other ? v + pairLd<PT>(other, i) : v;
}
#else
;
#endif
// The PDE projection and its expectation have finished reading ln on STREAM before the PAE uses it.
// Read either pair type directly into the norm. Only an unnormalised 16-bit pair needs explicit widening.
inline const float* confidencePaeRows(const float* pair, bool p16, size_t r0, float* ln, size_t cnt, int C,
                                      const std::string& P) {
  if (hasW(P + ".paeLogitsLnScale"))
    layerNormPairRows(pair, p16, r0, ln, cnt, C, P + ".paeLogitsLnScale", P + ".paeLogitsLnOffset");
  else if (p16)
    ownRowsK<P16><<<blocks(cnt * C), 256, 0, STREAM>>>(pair, ln, r0, cnt, C);
  else return pair + r0 * C;
  return ln;
}
// a chunk's own logits from its inter-chain ones (interChainLogitsRowsK, into a chunk-sized buffer)
__global__ void interChainLogitsChunkK(float* chunk, const float* inter, const int* asym, int n, int bins, size_t r0, size_t cnt)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * bins) return;
  size_t ij = r0 + t / bins; int i = (int)(ij / n), j = (int)(ij % n);
  if (asym[i] != asym[j]) chunk[t] = inter[t];
}
#else
;
#endif
__global__ void interChainLogitsK(float* logits, const float* inter, const int* asym, int n, int bins)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * bins) return;
  size_t ij = t / bins; int i = (int)(ij / n), j = (int)(ij % n);
  if (asym[i] != asym[j]) logits[t] = inter[t];
}
#else
;
#endif
// p16: the pair and the trunk's pair bf16 (TRUNK_PAIR16) - and `pair` may BE the trunk's pair: its only read is the
// row-wise LayerNorm, which a warp does row by row, reading a row before writing it
// The head's target_feat projections (AF3's left and right, boltz2's four) are a fold's alone, the same for every sample: a
// caller that runs one fold's samples back to back sets CONF_REUSE around them and clears CONF_HELD before the first, and the
// first sample's are kept for the rest - only in a private buffer (no shared slot) and never under rf3's global norm, whose
// target_feat is renormalised a call (merge review R52)
#endif
inline LF_TLS bool CONF_REUSE = false, CONF_HELD = false;
#if LF_BODY_H
inline bool confHold(const char* name, size_t bytes) {
  return CONF_REUSE && !M.flag("trunk.dialect.confidenceGlobalNorm") && !sharedFamily(name, bytes);
}
inline void boltz2Reembed(float* pair, float* single, const float* trunkPair, const float* trunkSingle,
                          const float* targetFeat, const float* pseudoBeta, const float* pairMask, int n, int C, int Cs, int F,
                          bool p16 = false) {
  const std::string R = "confidence.reembed.";
  size_t pairs = (size_t)n * n;
  float* sIn = scratch<float>("conf.sInputs", (size_t)n * F);
  layerNorm2<float, float>(targetFeat, sIn, n, F, R + "sInputsNormScale", R + "sInputsNormOffset");
  layerNorm2<float, float>(trunkSingle, single, n, Cs, R + "sNormScale", R + "sNormOffset");
  linear<float, float>(sIn, single, n, F, Cs, R + "sInputToS", false, 1.f);
  if (p16) layerNorm2<P16, P16>(reinterpret_cast<const P16*>(trunkPair),
                                                    reinterpret_cast<P16*>(pair), pairs, C, R + "zNormScale", R + "zNormOffset");
  else layerNorm2<float, float>(trunkPair, pair, pairs, C, R + "zNormScale", R + "zNormOffset");
  if (lenW(R + "relPosProject") != (size_t)139 * C) { fprintf(stderr, "relPosProject is not 139 x %d\n", C); lfExit(1); }
  WITH_PT(p16, relativeEncodingK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(
    Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
    Idev("batch.features.entityId"), Idev("batch.features.symId"), W(R + "relPosProject"), pair, n, C, 32, 2,
    0, 0, false, tokenCyclicPeriod()));
  float* lrp = scratch<float>("conf.lrp", 4 * (size_t)n * C);
  float *left = lrp, *right = lrp + (size_t)n * C, *p1 = lrp + 2 * (size_t)n * C, *p2 = lrp + 3 * (size_t)n * C;
  const bool hold = confHold("conf.lrp", 4 * (size_t)n * C * sizeof(float));
  if (!(hold && CONF_HELD)) {
    std::string w4 = concatColumns(R + "lrp12~stack", 1, {{R + "leftTargetFeatProject", F * C, false},
                                                          {R + "rightTargetFeatProject", F * C, false},
                                                          {R + "sToZProdIn1", F * C, false},
                                                          {R + "sToZProdIn2", F * C, false}});
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, n, F, &one, W(w4), CUDA_R_32F, C,
       (long long)F * C, sIn, CUDA_R_32F, F, 0, &zero, lrp, CUDA_R_32F, C,
       (long long)n * C, 4, F32_TF32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
       F32_TF32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
  }
  CONF_HELD = hold;
  if (lenW(R + "distogramFeatProject") != (size_t)64 * C) { fprintf(stderr, "the reembed distogram is not 64 bins\n"); lfExit(1); }
  int* bins = scratch<int>("conf.bin", pairs);
  reembedBinK<<<blocks(pairs), 256, 0, STREAM>>>(pseudoBeta, bins, n);
  WITH_PT(p16, reembedPairK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(pair, left, right, bins, pairMask, W(R + "distogramFeatProject"),
    M.has("batch.bondMatrix") ? Fdev("batch.bondMatrix") : nullptr,
    M.has("batch.bondOrderMatrix") ? Fdev("batch.bondOrderMatrix") : nullptr,
    W(R + "tokenBondsProject"), W(R + "tokenBondsTypeEmbed"), W(R + "contactEncodingUnspecified"), n, C));
  {   // a job's pocket and contact constraints (constraints.cuh), less the unspecified constant just added
    ConstraintTable ct = boltz2ConstraintTable(R, C);
    WITH_PT(p16, addConstraintTable<PT>(pair, ct, 0, pairs, C));
  }
  // the outer product of the two s_inputs projections through sToZProdOut, in row chunks
  int rowsPer = std::max<int>(1, (int)(CHUNK / ((size_t)n * C)));
  float* prod = scratch<float>("conf.prod", (size_t)std::min(rowsPer, n) * n * C);
  for (int i0 = 0; i0 < n; i0 += rowsPer) {
    int r = std::min(rowsPer, n - i0); size_t elems = (size_t)r * n * C;
    outerProductRowsK<<<blocks((C & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(p1, p2, prod, i0, r, n, C);
    if (!p16) { linear<float, float>(prod, pair + (size_t)i0 * n * C, (size_t)r * n, C, C, R + "sToZProdOut", false, 1.f); continue; }
    float* out = scratch<float>("conf.prodOut", (size_t)std::min(rowsPer, n) * n * C);   // (a bf16 pair: added through f32)
    linear<float, float>(prod, out, (size_t)r * n, C, C, R + "sToZProdOut");
    pairAddK<P16, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(
      reinterpret_cast<float*>(reinterpret_cast<P16*>(pair) + (size_t)i0 * n * C), out, elems);
  }
  releaseScratchStream({ "conf.prod", "conf.prodOut", "conf.bin" });
}
// ...on several GPUs: this rank's rows [lo, lo + rows) of the pair (base: the bf16 slab indexed by global pair), from
// the trunk slab's same rows; the single whole, as above
inline void boltz2ReembedRows(float* base, float* single, const void* trunkRows, const float* trunkSingle,
                              const float* targetFeat, const float* pseudoBeta, const float* pairMask, int n, int C, int Cs,
                              int F, int lo, int rows) {
  using B16 = P16;
  const std::string R = "confidence.reembed.";
  const size_t hf = (size_t)lo * n, hp = (size_t)rows * n;
  float* sIn = scratch<float>("conf.sInputs", (size_t)n * F);
  layerNorm2<float, float>(targetFeat, sIn, n, F, R + "sInputsNormScale", R + "sInputsNormOffset");
  layerNorm2<float, float>(trunkSingle, single, n, Cs, R + "sNormScale", R + "sNormOffset");
  linear<float, float>(sIn, single, n, F, Cs, R + "sInputToS", false, 1.f);
  if (!hp) return;
  layerNorm2<B16, B16>(reinterpret_cast<const B16*>(trunkRows), reinterpret_cast<B16*>(base) + hf * C, hp, C, R + "zNormScale", R + "zNormOffset");
  if (lenW(R + "relPosProject") != (size_t)139 * C) { fprintf(stderr, "relPosProject is not 139 x %d\n", C); lfExit(1); }
  relativeEncodingK<B16><<<blocks((C & 3) == 0 ? (hp * (C >> 2)) : (hp * C)), 256, 0, STREAM>>>(
    Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
    Idev("batch.features.entityId"), Idev("batch.features.symId"), W(R + "relPosProject"), base, n, C, 32, 2,
    hf * C, (hf + hp) * C, false, tokenCyclicPeriod());
  float* lrp = scratch<float>("conf.lrp", 4 * (size_t)n * C);
  float *left = lrp, *right = lrp + (size_t)n * C, *p1 = lrp + 2 * (size_t)n * C, *p2 = lrp + 3 * (size_t)n * C;
  {
    std::string w4 = concatColumns(R + "lrp12~stack", 1, {{R + "leftTargetFeatProject", F * C, false},
                                                          {R + "rightTargetFeatProject", F * C, false},
                                                          {R + "sToZProdIn1", F * C, false},
                                                          {R + "sToZProdIn2", F * C, false}});
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, n, F, &one, W(w4), CUDA_R_32F, C,
       (long long)F * C, sIn, CUDA_R_32F, F, 0, &zero, lrp, CUDA_R_32F, C,
       (long long)n * C, 4, F32_TF32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
       F32_TF32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
  }
  if (lenW(R + "distogramFeatProject") != (size_t)64 * C) { fprintf(stderr, "the reembed distogram is not 64 bins\n"); lfExit(1); }
  int* bins = scratch<int>("conf.bin", (size_t)n * n);
  reembedBinK<<<blocks((size_t)n * n), 256, 0, STREAM>>>(pseudoBeta, bins, n);
  reembedPairK<B16><<<blocks((C & 3) == 0 ? (hp * (C >> 2)) : (hp * C)), 256, 0, STREAM>>>(base, left, right, bins, pairMask, W(R + "distogramFeatProject"),
    M.has("batch.bondMatrix") ? Fdev("batch.bondMatrix") : nullptr,
    M.has("batch.bondOrderMatrix") ? Fdev("batch.bondOrderMatrix") : nullptr,
    W(R + "tokenBondsProject"), W(R + "tokenBondsTypeEmbed"), W(R + "contactEncodingUnspecified"), n, C, hf * C, (hf + hp) * C);
  addConstraintTable<B16>(base, boltz2ConstraintTable(R, C), hf, hf + hp, C);   // (a job's constraints: constraints.cuh)
  const int rowsPer = std::max<int>(1, std::min<int>(rows, (int)(CHUNK / ((size_t)n * C))));
  float* prod = scratch<float>("conf.prod", (size_t)rowsPer * n * C);
  float* out = scratch<float>("conf.prodOut", (size_t)rowsPer * n * C);
  for (int i0 = lo; i0 < lo + rows; i0 += rowsPer) {
    int r = std::min(rowsPer, lo + rows - i0); size_t elems = (size_t)r * n * C;
    outerProductRowsK<<<blocks((C & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(p1, p2, prod, i0, r, n, C);
    linear<float, float>(prod, out, (size_t)r * n, C, C, R + "sToZProdOut");
    pairAddK<B16, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(
      reinterpret_cast<float*>(reinterpret_cast<B16*>(base) + (size_t)i0 * n * C), out, elems);
  }
  releaseScratchStream({ "conf.prod", "conf.prodOut", "conf.bin" });
}
// tmTerm: AlphaFold 3's INTERFACE TM term (tmChainK) - what the chain-level scores are reduced from (writeConfidences);
// ptm and iptm are reduced, in the head, from the global one. ptmRna: Nucleo's pTM over the RNA tokens (NaN: not this
// model's, or no RNA)
#endif
struct ConfidenceOut { std::vector<float> plddt, pae, pde, tmTerm; double meanPlddt = NAN, ptm = NAN, iptm = NAN, ptmRna = NAN; };

// ---------------------------------------------------------------- helixfold3's head (colabfold-jax _helixfold3_embed)
// The sample's dense atoms (host, [tokens][dense][3]) and the rotation and translation its confidence encoder sees the
// structure under (HelixFold3's CentreRandomAugmentation, x @ R + t): the oracle fixes them, a fold draws them from
// HF3_CONF_SEED - the head's answer depends on the draw, in HelixFold3 too
inline LF_TLS const float* HF3_CONF_POSITIONS = nullptr;
inline LF_TLS const float* HF3_CONF_AUGMENT = nullptr;      // R row-major (3x3) then t (3)
inline LF_TLS uint64_t HF3_CONF_SEED = 0;
#if LF_BODY_H
// pair += right_i + left_j + (W[bin] + b): bin the count of 0, .5, ..., 21.5 that d_ij (the tokens' centre atoms, +1e-8
// under the root) exceeds, over every pair, masked or not
template <class PT = float>
__global__ void hf3PairInitK(PT* pair, const float* right, const float* left, const float* rep, const float* Wd,
                             const float* bd, int n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  float dx = rep[i * 3] - rep[j * 3], dy = rep[i * 3 + 1] - rep[j * 3 + 1], dz = rep[i * 3 + 2] - rep[j * 3 + 2];
  float d = sqrtf(dx * dx + dy * dy + dz * dz + 1e-8f);
  int bin = 0;
  for (int b = 0; b < 44; ++b) bin += d > 0.5f * (float)b;
  float v = ((toF(pair[t]) + right[(size_t)i * C + c]) + left[(size_t)j * C + c]) + (Wd[(size_t)bin * C + c] + bd[c]);
  pair[t] = fromF<PT>(v);
}
#else
;
#endif
// act[q] = (broadcast token feature + the encoder's skip) * query mask (atom_cross_att_decoder's start)
__global__ void hf3DecoderStartK(const float* proj, const int* t2qIdx, const float* t2qMask, const float* skip,
                                 const float* qMask, float* act, size_t rows, int C, int dense)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t q = t / C; int c = (int)(t % C);
  float b = t2qMask[q] != 0.f ? proj[(size_t)(t2qIdx[q] / dense) * C + c] : 0.f;
  act[t] = (b + skip[t]) * qMask[q];
}
#else
;
#endif
// HelixFold3's re-embedding: the confidence encoder over the augmented structure (/ sigma_data 16), conditioned on the
// trunk single and the RAW trunk pair; then the pair from LN([token act | target_feat]) and the centre-atom distogram.
// Returns the encoder, whose skips the pLDDT decoder reads
template <class PT = float>
inline EncoderOut hf3ConfidenceEmbed(PT* pair, const float* trunkPair, const float* trunkSingle, const float* targetFeat,
                                     int n, int C, int Cs, int F, const std::function<void()>& trunkPairRead) {
  const std::string P = "confidence";
  if (!HF3_CONF_POSITIONS) { fprintf(stderr, "helixfold3's confidence head reads the sample's atoms, and was handed none\n"); lfExit(1); }
  const int dense = (int)M.meta("batch.dense");
  const size_t atoms = (size_t)n * dense;
  const float* mask = M.f("batch.predDenseAtomMask");
  const float* x = HF3_CONF_POSITIONS;
  double cs[3] = {0, 0, 0}, ms = 0;
  for (size_t a = 0; a < atoms; ++a) { for (int d = 0; d < 3; ++d) cs[d] += (double)x[a * 3 + d] * mask[a]; ms += mask[a]; }
  float centre[3]; for (int d = 0; d < 3; ++d) centre[d] = (float)(cs[d] / (ms + 1e-6));
  float R[9], tr[3];
  if (HF3_CONF_AUGMENT) { memcpy(R, HF3_CONF_AUGMENT, sizeof R); memcpy(tr, HF3_CONF_AUGMENT + 9, sizeof tr); }
  else {                    // a uniform rotation (a normal quaternion) and a standard normal translation
    std::mt19937_64 g(HF3_CONF_SEED ^ 0x9e3779b97f4a7c15ull); std::normal_distribution<double> N01;
    double q[4], qn = 0; for (double& v : q) { v = N01(g); qn += v * v; }
    qn = std::sqrt(qn); double a = q[0] / qn, b = q[1] / qn, c = q[2] / qn, dd = q[3] / qn;
    double r[9] = { a*a+b*b-c*c-dd*dd, 2*(b*c-a*dd), 2*(b*dd+a*c), 2*(b*c+a*dd), a*a-b*b+c*c-dd*dd, 2*(c*dd-a*b),
                    2*(b*dd-a*c), 2*(c*dd+a*b), a*a-b*b-c*c+dd*dd };
    for (int k = 0; k < 9; ++k) R[k] = (float)r[k];
    for (int k = 0; k < 3; ++k) tr[k] = (float)N01(g);
  }
  std::vector<float> xa(atoms * 3), xs(atoms * 3);
  for (size_t a = 0; a < atoms; ++a) {
    float v[3]; for (int d = 0; d < 3; ++d) v[d] = x[a * 3 + d] - centre[d];
    for (int e = 0; e < 3; ++e) {
      float o = (v[0] * R[e] + v[1] * R[3 + e]) + v[2] * R[6 + e];
      xa[a * 3 + e] = (o + tr[e]) * mask[a];
      xs[a * 3 + e] = xa[a * 3 + e] / 16.f;
    }
  }
  // each token's centre atom: CA, or C1', or (neither) its first slot
  const int* chars = M.i("batch.refAtomNameChars");
  std::vector<float> rep((size_t)n * 3);
  for (int t = 0; t < n; ++t) {
    int slot = 0;
    for (int s = 0; s < dense; ++s) {
      const int* c = chars + ((size_t)t * dense + s) * 4;
      if ((c[0] == 35 && c[1] == 33 && c[2] == 0 && c[3] == 0) || (c[0] == 35 && c[1] == 17 && c[2] == 7 && c[3] == 0)) { slot = s; break; }
    }
    for (int d = 0; d < 3; ++d) rep[(size_t)t * 3 + d] = xa[((size_t)t * dense + slot) * 3 + d];
  }
  float* dPos = scratch<float>("hf3c.pos", atoms * 3);
  float* dRep = scratch<float>("hf3c.rep", (size_t)n * 3);
  CK(cudaMemcpyAsync(dPos, xs.data(), atoms * 3 * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(dRep, rep.data(), (size_t)n * 3 * 4, cudaMemcpyHostToDevice, STREAM));
  // (one sample, the whole token range, no streamed or split diffusion state)
  const int ns = NS; const int s0 = ATOM_S0, s1 = ATOM_S1; float* tpGiven = ENC_TP_GIVEN; TokenPairRows tpRows = ENC_TP_ROWS;
  NS = 1; ATOM_S0 = ATOM_S1 = 0; ENC_TP_GIVEN = nullptr; ENC_TP_ROWS = TokenPairRows{};
  EncoderOut enc = prepareEncoder(P + ".encoder", P + ".reference", trunkSingle, trunkPair);
  encoderStep(P + ".encoder", enc, dPos);
  NS = ns; ATOM_S0 = s0; ATOM_S1 = s1; ENC_TP_GIVEN = tpGiven; ENC_TP_ROWS = tpRows;
  if (trunkPairRead) trunkPairRead();
  if (enc.perToken != Cs || lenW(P + ".hf3SingleNormScale") != (size_t)(Cs + F)) {
    fprintf(stderr, "helixfold3's confidence: token act %d and target_feat %d into a %zu-wide LayerNorm\n", enc.perToken, F, lenW(P + ".hf3SingleNormScale"));
    lfExit(1);
  }
  float* feat = scratch<float>("hf3c.feat", (size_t)n * (Cs + F));
  float* featn = scratch<float>("hf3c.featn", (size_t)n * (Cs + F));
  concatK<<<blocks((size_t)n * (Cs + F)), 256, 0, STREAM>>>(enc.tokenAct, Cs, targetFeat, F, feat, n);
  layerNormSlow(feat, featn, n, Cs + F, W(P + ".hf3SingleNormScale"), W(P + ".hf3SingleNormOffset"));
  float* right = scratch<float>("hf3c.right", (size_t)n * C); float* left = scratch<float>("hf3c.left", (size_t)n * C);
  linear<float, float>(featn, right, n, Cs + F, C, P + ".rightTargetFeatProject");
  addVectorK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(right, W(P + ".rightTargetFeatProjectBias"), n, C);
  linear<float, float>(featn, left, n, Cs + F, C, P + ".leftTargetFeatProject");
  addVectorK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(left, W(P + ".leftTargetFeatProjectBias"), n, C);
  if (lenW(P + ".distogramFeatProject") != (size_t)45 * C) { fprintf(stderr, "helixfold3's confidence distogram is not 45 bins\n"); lfExit(1); }
  hf3PairInitK<PT><<<blocks((size_t)n * n * C), 256, 0, STREAM>>>(pair, right, left, dRep, W(P + ".distogramFeatProject"),
                                                                 W(P + ".distogramFeatProjectBias"), n, C);
  return enc;
}
// HelixFold3's pLDDT, PER ATOM: its own atom decoder over LN(single) and the confidence encoder's skips, the features
// LayerNormed and gathered to token atoms, then a biased 50-bin projection
inline void hf3ConfidencePlddt(ConfidenceOut& out, const float* single, const EncoderOut& enc, int n, int Cs) {
  const std::string P = "confidence", Dd = P + ".decoder";
  const int ns = NS; const int s0 = ATOM_S0, s1 = ATOM_S1;
  NS = 1; ATOM_S0 = ATOM_S1 = 0;
  AtomShape sh = atomShape();
  const int C = (int)M.meta(Dd + ".channels"), Cp = (int)M.meta(Dd + ".pairChannels"), heads = (int)M.meta(Dd + ".heads"),
            D = (int)M.meta(Dd + ".dimension"), dense = sh.dense;
  const size_t qRows = (size_t)sh.subsets * sh.queries, atoms = (size_t)n * dense;
  float* sln = scratch<float>("hf3c.sln", (size_t)n * Cs);
  layerNormSlow(single, sln, n, Cs, W(P + ".hf3SingleLnScale"), W(P + ".hf3SingleLnOffset"));
  float* proj = scratch<float>("hf3c.proj", (size_t)n * C);
  linear<float, float>(sln, proj, n, Cs, C, Dd + ".projectTokenFeaturesForBroadcast");
  int nblocks = 0; while (M.has(Dd + ".blocks." + std::to_string(nblocks) + ".qProjection")) ++nblocks;
  std::vector<float*> logits = atomPairLogits(Dd, enc.pair, qRows * sh.keys, Cp, nblocks, heads, sh);
  const bool keyMasked = M.flag(Dd + ".blocks.0.keyMaskedAtomAttention");
  packAtomPairLogitsMMA(logits, enc.qMask, enc.kMask, sh.subsets, heads, D, sh.queries, sh.keys, keyMasked);
  std::vector<AtomBlockCache> blocksC;
  for (int b = 0; b < nblocks; ++b) blocksC.push_back(prepareAtomBlock(Dd + ".blocks." + std::to_string(b), enc.qCond, qRows, C, logits[b]));
  Gather t2q = gatherOf("batch.tokenAtomsToQueries"), q2t = gatherOf("batch.queriesToTokenAtoms");
  float* act = scratch<float>("hf3c.act", qRows * C);
  hf3DecoderStartK<<<blocks(qRows * C), 256, 0, STREAM>>>(proj, t2q.idx, t2q.mask, enc.skip, enc.qMask, act, qRows, C, dense);
  AtomStep st{ gatherOf("batch.queriesToKeys"), enc.qMask, enc.kMask, keyMasked, M.flag(Dd + ".blocks.0.diffusionNoResidual"), false };
  const bool maskPerBlock = M.flag(Dd + ".blocks.0.maskAtomActPerBlock");
  for (int b = 0; b < nblocks; ++b) {
    bool last = b + 1 == nblocks;
    const float* prevGate = b > 0 ? blocksC[b - 1].tg : nullptr;
    const float* prevAttGate = (b > 0 && st.noResidual) ? blocksC[b - 1].zg : nullptr;
    crossAttentionBlock(act, st, blocksC[b], sh, C, heads, D, Dd + ".blocks." + std::to_string(b), prevGate,
                        b > 0 && maskPerBlock ? enc.qMask : nullptr, !last, last ? enc.qMask : nullptr, prevAttGate, false);
  }
  float* featq = scratch<float>("hf3c.featq", qRows * C);
  layerNormSlow(act, featq, qRows, C, W(Dd + ".atomFeaturesLayerNormScale"), Wopt(Dd + ".atomFeaturesLayerNormOffset"));
  float* feat = scratch<float>("hf3c.atomFeat", atoms * C);
  convert(q2t, featq, feat, C);
  NS = ns; ATOM_S0 = s0; ATOM_S1 = s1;
  const int PB = 50;
  float pc[50]; for (int b = 0; b < PB; ++b) pc[b] = 0.5f / PB + (float)b / PB;
  float* dpc = scratch<float>("conf.dpc", PB);
  CK(cudaMemcpyAsync(dpc, pc, PB * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* pl = scratch<float>("conf.plddtLogits", atoms * PB);
  linear<float, float>(feat, pl, atoms, C, PB, P + ".hf3PlddtLogits");
  addVectorK<<<blocks(atoms * PB), 256, 0, STREAM>>>(pl, W(P + ".hf3PlddtLogitsBias"), atoms, PB);
  float* plddt = scratch<float>("conf.plddt", atoms);
  expectationK<<<blocks(atoms), 256, 0, STREAM>>>(pl, plddt, nullptr, atoms, PB, dpc, 0, 100.f);
  out.plddt.resize(atoms);
  CK(cudaMemcpyAsync(out.plddt.data(), plddt, atoms * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
}

// tmChainK's inputs for tokens of chain `chainOfToken` (any id; < 0 or masked: none): the dense chain index of every
// token and, a chain pair, the bins' weights at d0 of the pair's tokens - the chain's own on the diagonal, the two
// chains' summed off it (confidence_head.py: num_interface_tokens). centres: the bins' centres
struct ChainTm { int nc = 0; int* chainOf = nullptr; float* tables = nullptr; };
inline ChainTm chainTmTables(const int* chainOfToken, const float* seq, int n, const float* centres, int bins, const std::string& tag,
                             bool otherChains = false) {
  // (opus-55-opt-h100: stage through TLS pinned memory + cache per fold so confidenceHead avoids cudaStreamSynchronize
  //  in the middle of every sample's head)
  struct PinSlot {
    int* of = nullptr; float* tab = nullptr; size_t ofCap = 0, tabCap = 0;
    uint64_t atomGen = ~0ull, scratchRel = ~0ull; int n = 0, bins = 0, nc = 0; bool other = false;
    int* devOf = nullptr; float* devTab = nullptr;
  };
  static LF_TLS std::map<std::string, PinSlot> pins;
  static LF_TLS bool pinHooked = false;
  if (!pinHooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, s] : pins) { if (s.of) CK(cudaFreeHost(s.of)); if (s.tab) CK(cudaFreeHost(s.tab)); }
      pins.clear();
    });
    pinHooked = true;
  }
  PinSlot& ps = pins[tag];
  const ptm::Layout L = ptm::layout(chainOfToken, seq, n);   // (cpp/featurise/ptm.h: every port's definition)
  const std::vector<int>& of = L.of;
  const std::vector<float> tab = ptm::tables(L, centres, bins, otherChains);
  ChainTm c; c.nc = L.nc();
  c.chainOf = scratch<int>(tag + ".chainOf", n);
  c.tables = scratch<float>(tag + ".chainTables", tab.size());
  if (ps.atomGen == SCORE_ATOMS_GEN && ps.scratchRel == SCRATCH_RELEASES && ps.n == n && ps.bins == bins &&
      ps.other == otherChains && ps.devOf == c.chainOf && ps.devTab == c.tables && ps.nc == c.nc) {
    return c;
  }
  if (ps.ofCap < (size_t)n) {
    if (ps.of) { int* old = ps.of; ps.of = nullptr; ps.ofCap = 0; CK(cudaFreeHost(old)); }
    CK(cudaMallocHost(&ps.of, (size_t)n * sizeof(int))); ps.ofCap = (size_t)n;
  }
  if (ps.tabCap < tab.size()) {
    if (ps.tab) { float* old = ps.tab; ps.tab = nullptr; ps.tabCap = 0; CK(cudaFreeHost(old)); }
    CK(cudaMallocHost(&ps.tab, tab.size() * sizeof(float))); ps.tabCap = tab.size();
  }
  memcpy(ps.of, of.data(), (size_t)n * sizeof(int));
  memcpy(ps.tab, tab.data(), tab.size() * sizeof(float));
  CK(cudaMemcpyAsync(c.chainOf, ps.of, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(c.tables, ps.tab, tab.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  ps.atomGen = SCORE_ATOMS_GEN; ps.scratchRel = SCRATCH_RELEASES; ps.n = n; ps.bins = bins; ps.nc = c.nc;
  ps.other = otherChains; ps.devOf = c.chainOf; ps.devTab = c.tables;
  return c;
}

// consumeTrunkPair: the trunk's pair is read by nothing after this call, so the head works in it rather
// than in a copy (the caller says so for a card short of room, on its last confidence call)
// chai-1's pLDDT: each (token, dense slot)'s ATOM37 index, by its name (AF3's 4 characters, ASCII - 32)
inline const int* atom37Index(int n, int dense) {
  static const char* ATOM37[37] = { "N", "CA", "C", "CB", "O", "CG", "CG1", "CG2", "OG", "OG1", "SG", "CD", "CD1", "CD2",
    "ND1", "ND2", "OD1", "OD2", "SD", "CE", "CE1", "CE2", "CE3", "NE", "NE1", "NE2", "OE1", "OE2", "CH2", "NH1", "NH2", "OH",
    "CZ", "CZ2", "CZ3", "NZ", "OXT" };
  const int* chars = M.i("batch.refAtomNameChars");
  std::vector<int> idx((size_t)n * dense, 0);
  for (size_t a = 0; a < idx.size(); ++a)
    for (int k = 0; k < 37; ++k) {
      bool same = true;
      for (int c = 0; c < 4; ++c) {
        int want = c < (int)strlen(ATOM37[k]) ? ATOM37[k][c] - 32 : 0;
        if (chars[a * 4 + c] != want) { same = false; break; }
      }
      if (same) { idx[a] = k; break; }
    }
  int* d = scratch<int>("conf.atom37", idx.size());
  CK(cudaMemcpy(d, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
  return d;
}
__global__ void gatherPlddt37K(const float* p37, const int* idx, float* out, int n, int dense, int bins)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * dense * bins) return;
  int b = (int)(t % bins); size_t slot = t / bins; size_t token = slot / dense;
  out[t] = p37[(token * 37 + idx[slot]) * bins + b];
}
#else
;
#endif
// chai-1's confidence triangle attention: each direction's output projection plus its transposed twin, summed in
// place once (their two applications cancel to one at inference - af3-any-model modules.py, dual_output)
__global__ void addInPlaceK(float* a, const float* b, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += b[i];
}
#else
;
#endif
inline void foldDualOutputs() {
  static LF_TLS bool done = false;
  if (done) return;
  done = true;
  bool any = false;
  for (int k = 0; M.has("confidence.blocks." + std::to_string(k) + ".singleChannels"); ++k)
    for (int a = 1; a <= 2; ++a) {
      std::string G = "confidence.blocks." + std::to_string(k) + ".pairAttention" + std::to_string(a);
      if (!hasW(G + ".outputProjectionTransposed")) continue;
      addInPlaceK<<<blocks(lenW(G + ".outputProjection")), 256, 0, STREAM>>>(const_cast<float*>(W(G + ".outputProjection")),
        W(G + ".outputProjectionTransposed"), lenW(G + ".outputProjection"));
      // (and its f16 mirror, which the fast head reads: warmSegmentHalf made it at start-up, before this sum)
      if (CONF_HALF) toHalfK<<<blocks(lenW(G + ".outputProjection")), 256, 0, STREAM>>>(W(G + ".outputProjection"),
        const_cast<half*>(Wh(G + ".outputProjection")), lenW(G + ".outputProjection"));
      any = true;
    }
  if (any) CK(cudaStreamSynchronize(STREAM));
}
// pTM and ipTM off the PAE logits' per-pair GLOBAL TM terms: the best anchor's mean over the pairs it selects (ipTM:
// other chains only), the anchors the tokens with frames (tokenFrameMask; AF3's pae_single_mask). shared/heads/tm-score.js.
// out.tmTerm takes the INTERFACE terms (chain): what the chain-level scores are reduced from
// (term as a pointer: the deferred head's pinned copy is read where it is. Each anchor's two means - over every live
// j, and over the other chains' - are summed in j order in ONE pass of its row, rows on a few threads; the best and the
// NaN rule are then taken in row order as the serial loop took them, so the scores are the same doubles.
// AF3_HOST_PAR=0: one thread)
// The tokens pTM and ipTM anchor on: those with a frame. RoseTTAFold3 anchors on every token: foundry's compute_ptm takes
// the max over all rows, frames or not (metrics/predicted_error.py; colabfold-jax #81; main's #1197).
inline std::vector<char> tmAnchors(int n) { return rf3Scores() ? std::vector<char>((size_t)n, (char)1) : tokenFrameMask(n); }
inline void confidenceTm(ConfidenceOut& out, const float* term, std::vector<float> chain, const float* seqMask, int n,
                         const float* hostSeq = nullptr) {
  std::vector<float> seqBuf;
  const float* seq = hostSeq ? hostSeq : hostSeqMask(seqMask, n, seqBuf);
  const int* asym = M.i("batch.asymId");
  const std::vector<char> frame = tmAnchors(n);
  std::vector<double> mean((size_t)n * 2, 0.0);
  std::vector<char> has((size_t)n * 2, 0);                // [i][0]: every live j; [i][1]: the other chains' j
  matrixjson::forRanges(n, matrixjson::hostThreads((size_t)n, 128), [&](int, int i0, int i1) {
    for (int i = i0; i < i1; ++i) {
      if (!frame[i]) continue;
      double tot = 0, totX = 0; int cnt = 0, cntX = 0;
      const float* row = term + (size_t)i * n;
      for (int j = 0; j < n; ++j) {
        if (!(seq[i] > 0 && seq[j] > 0)) continue;
        tot += row[j]; ++cnt;
        if (asym[i] != asym[j]) { totX += row[j]; ++cntX; }
      }
      if (cnt) { has[(size_t)i * 2] = 1; mean[(size_t)i * 2] = tot / cnt; }
      if (cntX) { has[(size_t)i * 2 + 1] = 1; mean[(size_t)i * 2 + 1] = totX / cntX; }
    }
  });
  auto reduce = [&](int which) {
    double best = -1e30; bool any = false;
    for (int i = 0; i < n; ++i) {
      if (!has[(size_t)i * 2 + which]) continue;
      const double v = mean[(size_t)i * 2 + which];
      if (std::isnan(v)) return (double)NAN;     // (std::max passes a NaN by: the score must not)
      any = true; best = std::max(best, v);
    }
    return any ? best : NAN;
  };
  out.ptm = reduce(0); out.iptm = familyIptm(reduce(1));     // (protenix's: one chain's ipTM is 0, scores.cuh)
  out.tmTerm = std::move(chain);
}
inline void confidenceTm(ConfidenceOut& out, const std::vector<float>& term, std::vector<float> chain, const float* seqMask, int n,
                         const float* hostSeq = nullptr) {
  confidenceTm(out, term.data(), std::move(chain), seqMask, n, hostSeq);
}
#if LF_CONF_TM_GPU
// WARP #8115157791 exact 53-bit parallel FP64 row reduction for global pTM / ipTM:
// For n <= 16384, any FP32 value with x == 0 or 2^-15 <= |x| < 2 is an exact multiple of 2^-38,
// so any sum of <= 16384 terms fits exactly in IEEE-754 FP64's 53-bit significand (0-ULP associative).
// Rows with any outlier (including NaN, Inf, subnormal, |x| < 2^-15, |x| >= 2) fall back inside the
// same CTA to warp-0 coalesced serial ascending-j FP64 summation (0 atomics, 100% bit-exact).
__device__ __forceinline__ double tmWidenExact(float v) {
  double d;
  asm("cvt.f64.f32 %0, %1;" : "=d"(d) : "f"(v));
  return d;
}

__global__ void tmReduceRowsExactK(const float* __restrict__ term, const float* __restrict__ seqMask,
                                   const int* __restrict__ asym, const char* __restrict__ frame,
                                   int n, double* __restrict__ meanOut, uint8_t* __restrict__ hasOut)
#if LF_OWN(0)
{
  const int i = (int)blockIdx.x;
  if (i >= n) return;
  const int tid = (int)threadIdx.x;
  if (!frame[i] || !(seqMask[i] > 0.f)) {
    if (tid == 0) {
      hasOut[(size_t)i * 2] = 0;
      hasOut[(size_t)i * 2 + 1] = 0;
      meanOut[(size_t)i * 2] = 0.0;
      meanOut[(size_t)i * 2 + 1] = 0.0;
    }
    return;
  }
  const int ai = asym[i];
  const float* row = term + (size_t)i * (size_t)n;
  double tot = 0.0, totX = 0.0;   // +0.0 init prevents -0.0 under RN-even
  int cnt = 0, cntX = 0;
  int outlier = 0;
  for (int j = tid; j < n; j += 256) {
    if (!(seqMask[j] > 0.f)) continue;
    const float x = row[j];
    const uint32_t u = __float_as_uint(x) & 0x7fffffffu;
    if (!(u == 0u || (u >= 0x38000000u && u < 0x40000000u))) outlier = 1;
    const double dx = tmWidenExact(x);
    tot = __dadd_rn(tot, dx);
    ++cnt;
    if (ai != asym[j]) {
      totX = __dadd_rn(totX, dx);
      ++cntX;
    }
  }
  __shared__ double sTot[256], sTotX[256];
  __shared__ int sCnt[256], sCntX[256], sOut[256];
  sTot[tid] = tot; sTotX[tid] = totX;
  sCnt[tid] = cnt; sCntX[tid] = cntX;
  sOut[tid] = outlier;
  __syncthreads();
  for (int w = 128; w > 0; w >>= 1) {
    if (tid < w) {
      sTot[tid]  = __dadd_rn(sTot[tid],  sTot[tid + w]);
      sTotX[tid] = __dadd_rn(sTotX[tid], sTotX[tid + w]);
      sCnt[tid]  += sCnt[tid + w];
      sCntX[tid] += sCntX[tid + w];
      sOut[tid]  |= sOut[tid + w];
    }
    __syncthreads();
  }
  if (sOut[0] == 0) {
    if (tid == 0) {
      const int c0 = sCnt[0], c1 = sCntX[0];
      hasOut[(size_t)i * 2]      = c0 ? 1u : 0u;
      hasOut[(size_t)i * 2 + 1]  = c1 ? 1u : 0u;
      meanOut[(size_t)i * 2]     = c0 ? __ddiv_rn(sTot[0],  (double)c0) : 0.0;
      meanOut[(size_t)i * 2 + 1] = c1 ? __ddiv_rn(sTotX[0], (double)c1) : 0.0;
    }
    return;
  }
  // Warp-0 coalesced serial fallback in strict ascending j order for outlier/NaN/Inf rows
  if (tid < 32) {
    double st = 0.0, stX = 0.0;
    int sc = 0, scX = 0;
    for (int j0 = 0; j0 < n; j0 += 32) {
      const int j = j0 + tid;
      const bool live = (j < n) && (seqMask[j] > 0.f);
      const uint32_t xb = live ? __float_as_uint(row[j]) : 0u;
      const bool inter = live && (ai != asym[j]);
      const uint32_t liveMask  = __ballot_sync(0xffffffffu, live);
      const uint32_t interMask = __ballot_sync(0xffffffffu, inter);
#pragma unroll
      for (int lane = 0; lane < 32; ++lane) {
        const uint32_t vb = __shfl_sync(0xffffffffu, xb, lane);
        if (tid == 0 && (liveMask & (1u << lane))) {
          const double dv = tmWidenExact(__uint_as_float(vb));
          st = __dadd_rn(st, dv);
          ++sc;
          if (interMask & (1u << lane)) {
            stX = __dadd_rn(stX, dv);
            ++scX;
          }
        }
      }
    }
    if (tid == 0) {
      hasOut[(size_t)i * 2]      = sc  ? 1u : 0u;
      hasOut[(size_t)i * 2 + 1]  = scX ? 1u : 0u;
      meanOut[(size_t)i * 2]     = sc  ? __ddiv_rn(st,  (double)sc)  : 0.0;
      meanOut[(size_t)i * 2 + 1] = scX ? __ddiv_rn(stX, (double)scX) : 0.0;
    }
  }
}
#else
;
#endif

inline const char* frameMaskDevice(int n) {
  struct FrameMaskCache {
    char* pin = nullptr; size_t cap = 0;
    uint64_t atomGen = ~0ull, scratchRel = ~0ull; int n = 0;
    char* dev = nullptr;
  };
  static LF_TLS FrameMaskCache fmc;
  static LF_TLS bool fmcHooked = false;
  if (!fmcHooked) {
    FORGET_HOOKS.push_back([] {
      if (fmc.pin) { CK(cudaFreeHost(fmc.pin)); fmc.pin = nullptr; fmc.cap = 0; }
      fmc.dev = nullptr;
    });
    fmcHooked = true;
  }
  char* dFrame = scratch<char>("conf.frameMask", n);
  if (fmc.atomGen == (uint64_t)SCORE_ATOMS_GEN && fmc.scratchRel == SCRATCH_RELEASES &&
      fmc.n == n && fmc.dev == dFrame) {
    return dFrame;
  }
  const std::vector<char> frame = tmAnchors(n);
  if (fmc.cap < (size_t)n) {
    if (fmc.pin) { char* old = fmc.pin; fmc.pin = nullptr; fmc.cap = 0; CK(cudaFreeHost(old)); }
    CK(cudaMallocHost(&fmc.pin, (size_t)n));
    fmc.cap = (size_t)n;
  }
  memcpy(fmc.pin, frame.data(), (size_t)n);
  CK(cudaMemcpyAsync(dFrame, fmc.pin, (size_t)n, cudaMemcpyHostToDevice, STREAM));
  fmc.atomGen = (uint64_t)SCORE_ATOMS_GEN; fmc.scratchRel = SCRATCH_RELEASES;
  fmc.n = n; fmc.dev = dFrame;
  return dFrame;
}

inline void confidenceTmFromRows(ConfidenceOut& out, const double* mean, const uint8_t* has,
                                 std::vector<float> chain, int n) {
  auto reduce = [&](int which) {
    double best = -1e30; bool any = false;
    for (int i = 0; i < n; ++i) {
      if (!has[(size_t)i * 2 + which]) continue;
      const double v = mean[(size_t)i * 2 + which];
      if (std::isnan(v)) return (double)NAN;     // (std::max passes a NaN by: the score must not)
      any = true; best = std::max(best, v);
    }
    return any ? best : NAN;
  };
  out.ptm = reduce(0); out.iptm = familyIptm(reduce(1));     // (protenix's: one chain's ipTM is 0, scores.cuh)
  out.tmTerm = std::move(chain);
}
#endif

#endif
// (opus-55-opt-h100) deferred results: with CONF_DEFER set, confidenceHead queues its results' copies into this slot's
// pinned memory and returns at once; confidenceFinish waits for them and does the host part. af3.cu queues the next
// sample's head before it finishes this one, so the host's scoring of a sample runs beside the next one's GPU work
// (12 ms of a 32 ms five-sample head was the card idle between samples). AF3_CONF_DEFER=0: off
struct ConfDeferred {
  float* pin = nullptr; size_t cap = 0; cudaEvent_t ev = nullptr;
  size_t pairs = 0, plddtN = 0; int n = 0, dense = 0; const float* seqMask = nullptr;
  std::vector<float> seqBuf; const float* hostSeq = nullptr;
  bool hasPde = true;
#if LF_CONF_TM_GPU
  bool gpuTm = false;
  size_t tmMeanOff = 0, tmHasOff = 0;   // offsets in float units inside pin[] (tmMeanOff is 8-byte aligned)
#if LF_CHAI1_CONF_DEFER
  bool hasTmOthers = false;
  size_t tmOthersMeanOff = 0, tmOthersHasOff = 0;
#endif
#endif

  // The caller has joined the previous reader of this slot. A failed grow
  // in a server must leave neither its old pointer nor its old capacity.
  void prepare(size_t need) {
    if (cap < need) {
      if (pin) CK(cudaFreeHost(pin));
      pin = nullptr; cap = 0;
      float* next = nullptr;
      CK(cudaMallocHost(reinterpret_cast<void**>(&next), need * sizeof(float)));
      pin = next; cap = need;
    }
    if (!ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  }
};
inline LF_TLS ConfDeferred* CONF_DEFER = nullptr;
inline LF_TLS const float* CONF_PLDDT_DEV = nullptr;
#if LF_BODY_H
// pLDDT off the head's single (and its mean over real atoms); headNorm the head's LayerNorm-or-none
template <class HN>
inline void confidencePlddt(ConfidenceOut& out, const float* single, int n, int Cs, HN&& headNorm) {
  const std::string P = "confidence";
  const int dense = std::min((int)M.meta("batch.dense"), 24);     // (the head's slots; a wider token: finishConfidencePlddt)
  const int PB = 50;
  float* dpc = scratch<float>("conf.dpc", PB);
  static const bool confOptOn = true;
  if (confOptOn) {
    struct PlddtBinCache {
      float* pin = nullptr; uint64_t atomGen = ~0ull, scratchRel = ~0ull; float* dev = nullptr;
    };
    static LF_TLS PlddtBinCache pbc;
    static LF_TLS bool pbcHooked = false;
    if (!pbcHooked) {
      FORGET_HOOKS.push_back([] { if (pbc.pin) { CK(cudaFreeHost(pbc.pin)); pbc.pin = nullptr; } pbc.dev = nullptr; });
      pbcHooked = true;
    }
    if (!pbc.pin) {
      CK(cudaMallocHost(&pbc.pin, PB * sizeof(float)));
      for (int b = 0; b < PB; ++b) pbc.pin[b] = 0.5f / PB + (float)b / PB;
    }
    if (pbc.atomGen != (uint64_t)SCORE_ATOMS_GEN || pbc.scratchRel != SCRATCH_RELEASES || pbc.dev != dpc) {
      CK(cudaMemcpyAsync(dpc, pbc.pin, PB * sizeof(float), cudaMemcpyHostToDevice, STREAM));
      pbc.atomGen = (uint64_t)SCORE_ATOMS_GEN; pbc.scratchRel = SCRATCH_RELEASES; pbc.dev = dpc;
    }
  } else {
    float pc[50];
    for (int b = 0; b < PB; ++b) pc[b] = 0.5f / PB + (float)b / PB;
    CK(cudaMemcpyAsync(dpc, pc, PB * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  }
  float* slnBuf = scratch<float>("conf.sln", (size_t)n * Cs);
  const float* sln = headNorm(single, slnBuf, n, Cs, "plddtLn");
  float* pl = scratch<float>("conf.plddtLogits", (size_t)n * dense * PB);
  if (M.flag("trunk.dialect.chaiConfidence")) {
    // chai-1 predicts pLDDT over the 37 ATOM37 slots and gathers each dense slot's by its atom NAME (no match: slot 0)
    float* p37 = scratch<float>("conf.plddt37", (size_t)n * 37 * PB);
    linear<float, float>(sln, p37, n, Cs, 37 * PB, P + ".plddtLogits");
    gatherPlddt37K<<<blocks((size_t)n * dense * PB), 256, 0, STREAM>>>(p37, atom37Index(n, dense), pl, n, dense, PB);
  } else
    linear<float, float>(sln, pl, n, Cs, dense * PB, P + ".plddtLogits");
  float* plddt = scratch<float>("conf.plddt", (size_t)n * dense);
  expectationK<<<blocks((size_t)n * dense), 256, 0, STREAM>>>(pl, plddt, nullptr, (size_t)n * dense, PB, dpc, 0, 100.f);
  if (CONF_DEFER) { CONF_PLDDT_DEV = plddt; return; }     // (copied by confidenceHead into the slot)
  out.plddt.resize((size_t)n * dense);
  CK(cudaMemcpyAsync(out.plddt.data(), plddt, (size_t)n * dense * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
}
inline void finishConfidencePlddt(ConfidenceOut& out, int n, int dense) {
  if (dense > 24 && !M.flag("confidence.hf3")) {   // (boltz2's large modified residues; its pLDDT is the token's, the same in every slot)
    std::vector<float> wide((size_t)n * dense);
    for (size_t a = 0; a < wide.size(); ++a) wide[a] = out.plddt[a / dense * 24];
    out.plddt.swap(wide);
  }
  // (rf3, intellifold2, openbind0: each atom's by its rank among the token's real atoms - plddtByRank in
  // cpu/af3/confidence/confidence.js; a softmax a slot, so the expectation gathers as the logits would)
  if (M.flag("trunk.dialect.perAtomHeadsByRank")) {
    const int* chars = M.i("batch.refAtomNameChars");
    std::vector<float> ranked(out.plddt.size());
    for (int t = 0; t < n; ++t) {
      int rank = -1;
      for (int s = 0; s < dense; ++s) {
        size_t flat = (size_t)t * dense + s;
        bool real = chars[flat * 4] || chars[flat * 4 + 1] || chars[flat * 4 + 2] || chars[flat * 4 + 3];
        if (real) ++rank;
        ranked[flat] = out.plddt[(size_t)t * dense + std::min(std::max(rank, 0), dense - 1)];
      }
    }
    out.plddt.swap(ranked);
  }
  const float* mask = M.f("batch.predDenseAtomMask");
  double sum = 0, count = 0;
  for (size_t i = 0; i < out.plddt.size(); ++i) if (mask[i]) { sum += out.plddt[i]; count += 1; }
  out.meanPlddt = sum / std::max(count, 1.0);
}
inline ConfidenceOut confidenceHead(const float* trunkPair, const float* trunkSingle, const float* targetFeat,
                                    const float* pseudoBeta, const float* seqMask, const float* pairMask, int n,
                                    bool consumeTrunkPair = false, const std::function<void()>& trunkPairRead = {},
                                    bool needPde = true) {
  // trunkPairRead: called once the trunk's pair has been read for the last time here (copied, or re-embedded), so a
  // caller short of room can move it off the card for the rest of the head (af3.cu parks it in host memory)
  const std::string P = "confidence";
  int C = (int)M.meta(P + ".pairChannels"), Cs = (int)M.meta(P + ".singleChannels"), F = (int)M.meta(P + ".targetFeatWidth");
  int dense = (int)M.meta("batch.dense");
  bool caDgram = M.flag("trunk.dialect.confidenceCaDgram");
  size_t pairs = (size_t)n * n;
  bool reembed = M.flag("trunk.dialect.reembedConfidencePair");
  // (boltz2 builds its pair from the trunk's: in f32 into a pair of its own; in bf16 in place when it may, its one
  // read of the trunk's pair being a row-wise LayerNorm)
  bool inPlace = consumeTrunkPair && (!reembed || TRUNK_PAIR16);
  // a bf16 trunk pair (TRUNK_PAIR16: a card short of room, or kept for speed - af3.cu pairStays16): the head's pair is bf16 too, its blocks run under PAIR16
  // and its heads widen a chunk of rows at a time (af3.cu keeps it only for a head that takes it: no re-embedding)
  const bool p16 = TRUNK_PAIR16;
  const size_t pairBytes = pairs * C * (p16 ? 2 : 4);
  float* pair = inPlace ? const_cast<float*>(trunkPair) : scratch<float>("conf.pair", pairBytes / 4);
  float* single = scratch<float>("conf.single", (size_t)n * Cs);
  const bool hf3 = M.flag(P + ".hf3");
  EncoderOut hf3Enc{};
  if (hf3) {
    if (p16) { fprintf(stderr, "helixfold3's confidence head reads an f32 trunk pair\n"); lfExit(1); }
    if (!inPlace) CK(cudaMemcpyAsync(pair, trunkPair, pairBytes, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(single, trunkSingle, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
    hf3Enc = hf3ConfidenceEmbed<float>(pair, trunkPair, trunkSingle, targetFeat, n, C, Cs, F, inPlace ? std::function<void()>{} : trunkPairRead);
  } else if (reembed) {
    boltz2Reembed(pair, single, trunkPair, trunkSingle, targetFeat, pseudoBeta, pairMask, n, C, Cs, F, p16);
    if (!inPlace && trunkPairRead) trunkPairRead();
  } else {
  static const bool confDirectInit = true;
  const bool useDirect128 = confDirectInit && !inPlace && !trunkPairRead && p16 && C == 128 && !M.flag("trunk.dialect.confidenceGlobalNorm");
#if LF_CONF_FUSE
  const bool useDirectWide = !useDirect128 && !inPlace && !trunkPairRead && (C & 3) == 0 && !M.flag("trunk.dialect.confidenceGlobalNorm");
  const bool useDirectAny = useDirect128 || useDirectWide;
  const bool hasInSingleNorm = hasW(P + ".inputSingleNormScale");
  const bool holdSn = hasInSingleNorm && confHold("conf.singleNorm", (size_t)n * Cs * sizeof(float));
  struct SnCache {
    uint64_t atomGen = ~0ull, scratchRel = ~0ull; int n = 0, Cs = 0;
    const float* ts = nullptr; float* dev = nullptr;
  };
  static LF_TLS SnCache snc;
  static LF_TLS bool sncHooked = false;
  if (!sncHooked) { FORGET_HOOKS.push_back([] { snc = {}; }); sncHooked = true; }
  float* snCachedPtr = nullptr;
  bool snReused = false;
  if (hasInSingleNorm && holdSn && CONF_HELD) {
    float* sn = scratch<float>("conf.singleNorm", (size_t)n * Cs);
    if (snc.atomGen == (uint64_t)SCORE_ATOMS_GEN && snc.scratchRel == SCRATCH_RELEASES &&
        snc.n == n && snc.Cs == Cs && snc.ts == trunkSingle && snc.dev == sn) {
      snCachedPtr = sn;
      snReused = true;
    }
  }
  if (!inPlace && !useDirectAny) CK(cudaMemcpyAsync(pair, trunkPair, pairBytes, cudaMemcpyDeviceToDevice, STREAM));
  if (!inPlace && !useDirectAny && trunkPairRead) trunkPairRead();
  if (snReused) CK(cudaMemcpyAsync(single, snCachedPtr, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
  else CK(cudaMemcpyAsync(single, trunkSingle, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
#else
  if (!inPlace && !useDirect128) CK(cudaMemcpyAsync(pair, trunkPair, pairBytes, cudaMemcpyDeviceToDevice, STREAM));
  if (!inPlace && !useDirect128 && trunkPairRead) trunkPairRead();
  CK(cudaMemcpyAsync(single, trunkSingle, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
#endif
  if (M.flag("trunk.dialect.confidenceGlobalNorm")) {
    // rf3 normalises every detached trunk input over the whole tensor first (target_feat over the
    // vendor's 449 columns, two wider than ours)
    float* tf = scratch<float>("conf.targetFeat", (size_t)n * F);
    CK(cudaMemcpyAsync(tf, targetFeat, (size_t)n * F * 4, cudaMemcpyDeviceToDevice, STREAM));
    if (p16) maskedGlobalNorm<P16>(pair, pairMask, pairs, C, C);
    else maskedGlobalNorm(pair, pairMask, pairs, C, C);
    maskedGlobalNorm(single, seqMask, n, Cs, Cs);
    maskedGlobalNorm(tf, seqMask, n, F, 449);
    targetFeat = tf;
  }
  float* lr = scratch<float>("conf.lr", 2 * (size_t)n * C); float *left = lr, *right = lr + (size_t)n * C;
  static const bool confOptOn = true;
  bool lrCached = false;
  if (confOptOn && !M.flag("trunk.dialect.confidenceGlobalNorm") && SHARED_SLOT.find("conf.lr") == SHARED_SLOT.end()) {
    struct LrCache {
      uint64_t atomGen = ~0ull, scratchRel = ~0ull; int n = 0, C = 0, F = 0;
      const float* tf = nullptr; float* dev = nullptr;
    };
    static LF_TLS LrCache lrc;
    if (lrc.atomGen == (uint64_t)SCORE_ATOMS_GEN && lrc.scratchRel == SCRATCH_RELEASES &&
        lrc.n == n && lrc.C == C && lrc.F == F && lrc.tf == targetFeat && lrc.dev == lr) {
      lrCached = true;
    } else {
      lrc = { (uint64_t)SCORE_ATOMS_GEN, SCRATCH_RELEASES, n, C, F, targetFeat, lr };
    }
  }
  const bool hold = confHold("conf.lr", 2 * (size_t)n * C * sizeof(float));
  if (!lrCached && !(hold && CONF_HELD)) {
    std::string w2 = concatColumns(P + ".lrTargetFeat~stack", 1, {{P + ".leftTargetFeatProject", F * C, false},
                                                                  {P + ".rightTargetFeatProject", F * C, false}});
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, n, F, &one, W(w2), CUDA_R_32F, C,
       (long long)F * C, targetFeat, CUDA_R_32F, F, 0, &zero, lr, CUDA_R_32F, C,
       (long long)n * C, 2, F32_TF32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
       F32_TF32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
  }
  CONF_HELD = hold;
  // (rf3: its two dropped s_inputs columns at their normalised value -mean/std, through their own rows - the same on every
  // token; gn.stat still holds target_feat's statistics)
  if (M.flag("trunk.dialect.confidenceGlobalNorm") && hasW(P + ".leftTargetFeatProjectAbsent")) {
    if (lenW(P + ".leftTargetFeatProjectAbsent") != (size_t)2 * C) { fprintf(stderr, "rf3's absent target_feat rows are not 2 x %d\n", C); lfExit(1); }
    absentColumnsK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(left, right, W(P + ".leftTargetFeatProjectAbsent"),
      W(P + ".rightTargetFeatProjectAbsent"), scratch<double>("gn.stat", 2), n, C);
  }
  int bins = (int)(lenW(P + ".distogramFeatProject") / C);
  int* binOf = scratch<int>("conf.bin", pairs); float* sqOf = scratch<float>("conf.sq", pairs);
  const bool chai = M.flag("trunk.dialect.chaiConfidence");     // chai-1's 16-bin distance embedding, unmasked
  if (bins != (chai ? 16 : caDgram ? 40 : 39)) { fprintf(stderr, "confidence distogram has %d bins\n", bins); lfExit(1); }
  confidenceBinK<<<blocks(pairs), 256, 0, STREAM>>>(pseudoBeta, n, bins, 3.25f, 50.75f, caDgram, binOf, sqOf, chai);
  if (useDirect128) {
    confidencePairInitDirect128K<<<blocks(pairs * 32), 256, 0, STREAM>>>(pair, trunkPair, left, right, binOf, sqOf,
      pairMask, W(P + ".distogramFeatProject"), Wopt(P + ".distanceFeatProject"), n, caDgram, chai);
    if (trunkPairRead) trunkPairRead();
#if LF_CONF_FUSE
  } else if (useDirectWide) {
    if (p16) paefused::pairInitDirectK<P16><<<blocks(pairs * 32), 256, 0, STREAM>>>(pair, trunkPair, left, right, binOf, sqOf,
      pairMask, W(P + ".distogramFeatProject"), Wopt(P + ".distanceFeatProject"), n, C, caDgram, chai);
    else paefused::pairInitDirectK<float><<<blocks(pairs * 32), 256, 0, STREAM>>>(pair, trunkPair, left, right, binOf, sqOf,
      pairMask, W(P + ".distogramFeatProject"), Wopt(P + ".distanceFeatProject"), n, C, caDgram, chai);
#endif
  } else {
    size_t initGrid = (C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C);
    if (p16) confidencePairInitK<P16><<<blocks(initGrid), 256, 0, STREAM>>>(pair, left, right, binOf, sqOf, pairMask,
      W(P + ".distogramFeatProject"), n, C, Wopt(P + ".distanceFeatProject"), caDgram, chai);
    else confidencePairInitK<<<blocks(initGrid), 256, 0, STREAM>>>(pair, left, right, binOf, sqOf, pairMask,
      W(P + ".distogramFeatProject"), n, C, Wopt(P + ".distanceFeatProject"), caDgram, chai);
  }
  if (hasW(P + ".inputSingleNormScale")) {
#if LF_CONF_FUSE
    if (!snReused) {
      clampK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(single, 512.f, (size_t)n * Cs);
      float* sn = scratch<float>("conf.singleNorm", (size_t)n * Cs);
      layerNorm2<float, float>(single, sn, n, Cs, P + ".inputSingleNormScale", P + ".inputSingleNormOffset");
      CK(cudaMemcpyAsync(single, sn, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
      if (holdSn) {
        snc = { (uint64_t)SCORE_ATOMS_GEN, SCRATCH_RELEASES, n, Cs, trunkSingle, sn };
      } else {
        snc = {};
      }
    }
#else
    // the trunk single clamped to +-512 and LayerNormed before any use (protenix2)
    clampK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(single, 512.f, (size_t)n * Cs);
    float* sn = scratch<float>("conf.singleNorm", (size_t)n * Cs);
    layerNorm2<float, float>(single, sn, n, Cs, P + ".inputSingleNormScale", P + ".inputSingleNormOffset");
    CK(cudaMemcpyAsync(single, sn, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
#endif
  }
  }
  foldDualOutputs();
  memReport("confidence: pair initialised");
  int nb = 0; while (M.has(P + ".blocks." + std::to_string(nb) + ".singleChannels")) ++nb;
  bool swap = M.flag("trunk.dialect.swapTransposedBias"), divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  struct Pair16Scope { bool was; explicit Pair16Scope(bool on) : was(PAIR16) { PAIR16 = on; } ~Pair16Scope() { PAIR16 = was; } };
  {
  Pair16Scope scope(p16);
  if (p16 && !CONF_HALF) { fprintf(stderr, "a bf16 confidence pair wants the f16 head (--fast)\n"); lfExit(1); }
  static const bool confForkOn = true;
  const bool prevFork = ST_FORK, prevEager = ST_EAGER_LOOP;
  const bool useConfFork = confForkOn && CONF_HALF && p16 && nb > 1 && mg::WORLD == 1 && !STAGES && !shortPair(pairs, C);
  if (useConfFork) { ST_FORK = true; ST_EAGER_LOOP = true; }
#if LF_TC5_ATTN2 && defined(LF_AF3_MAIN_TU)
  tc5attn2::Conf16Scope tc5Conf16Scope;
#endif
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
  mpfa12::Conf16Scope mpfa12Conf16Scope;
#endif
#if LF_FG2R64_L2_SM12 && defined(LF_AF3_MAIN_TU)
  fg2r64l2::Conf16Scope fg2r64Conf16Scope;
#endif
#if LF_FG2R64_ADA && defined(LF_AF3_MAIN_TU)
  fg2r64_ada::Conf16Scope fg2r64AdaConf16Scope;
#endif
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_AF3_MAIN_TU)
  mx8to12::Conf16Scope mx8to12Conf16Scope;
#endif
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
  triwa::Conf16Scope triwaConf16Scope;
#endif
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  gridwa::Conf16Scope gridwaConf16Scope;
#endif
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)
  pairh16_sm86_host::Conf16Scope pairh16Conf16Scope;
#endif
  int k = 0;
#if LF_CHAI1_CONF_FAST
  if (CONF_HALF && mg::WORLD == 1) {
    k = parallelPairformerFastLoop<half>(pair, single, pairMask, seqMask, n, C, Cs, nb, P + ".blocks.", swap, divide, false);
  }
#endif
  for (; k < nb; ++k) {
#if LF_PAIR_MLA && LF_PAIR_MLA_CONF && defined(LF_AF3_MAIN_TU)
    pair_mla::beginConfBlock(k);
#endif
#if LF_GT3_TIN8 || LF_ROWCOL8
    const std::string nextB = (k + 1 < nb) ? (P + ".blocks." + std::to_string(k + 1)) : std::string();
    if (CONF_HALF) pairformerBlockAt<half>(pair, single, pairMask, seqMask, n, C, Cs, P + ".blocks." + std::to_string(k), swap, divide, nullptr, nextB);
    else pairformerBlockAt<float>(pair, single, pairMask, seqMask, n, C, Cs, P + ".blocks." + std::to_string(k), swap, divide, nullptr, nextB);
#else
    if (CONF_HALF) pairformerBlockAt<half>(pair, single, pairMask, seqMask, n, C, Cs, P + ".blocks." + std::to_string(k), swap, divide);
    else pairformerBlockAt<float>(pair, single, pairMask, seqMask, n, C, Cs, P + ".blocks." + std::to_string(k), swap, divide);
#endif
#if LF_PAIR_MLA && LF_PAIR_MLA_CONF && defined(LF_AF3_MAIN_TU)
    pair_mla::endBlock();
#endif
  }
#if LF_GT3_TIN8 || LF_ROWCOL8
  gout90::FUSE_TIN8 = {};
#endif
#if LF_ROWCOL8
  gout90::ROWCOL8 = {};
#endif
#if LF_ROWCOL16
  gout90::ROWCOL16 = {};
#endif
  if (useConfFork) {
    if (tin90::LNH.want) tin90::lnhStandalone();
    ST_FORK = prevFork; ST_EAGER_LOOP = prevEager; singleTrackJoin();
  }
  }
  // A fused PAE writes its three maps directly. Plan before the room check so a PDE-free fold
  // need not hold or evict anything for the fallback's projection buffers. Keep them for any
  // dialect that may need extra TM terms until its actual chains are known below.
  static const bool confOptOn = true;
  const int NB = 64;
  const int paeSm90Sms = p16 && CONF_HALF && hopperKernels() ? gemm16Sms() : 0;
  const bool canPaeBase = confOptOn && paeSm90Sms > 0 && lfmath::allowApprox() && C == 128 && NB == 64 &&
                          !hasW(P + ".paeLogitsBias") && lenW(P + ".paeLogits") == (size_t)C * NB;
  const bool canPaeFused = canPaeBase &&
                           hasW(P + ".paeLogitsLnScale") && hasW(P + ".paeLogitsLnOffset") &&
                           !hasW(P + ".paeInterLogits");
#if LF_PAE_INTER90 && !LF_PAIR_FP16
  const bool canPaeInterFused = canPaeBase && gout90::tu_paeInter90Ready() &&
                                !hasW(P + ".paeLogitsLnScale") && !hasW(P + ".paeLogitsLnOffset") &&
                                hasW(P + ".paeInterLogits") && !hasW(P + ".paeInterLogitsBias") &&
                                lenW(P + ".paeInterLogits") == (size_t)C * NB;
#else
  const bool canPaeInterFused = false;
#endif
#if LF_CONF_FUSE
  const int paeTf32Sms = F32_TF32 && CONF_HALF && (C >= 32) && ((C & 31) == 0) && NB == 64 &&
                         lenW(P + ".paeLogits") == (size_t)C * NB && paefused::paeTf32Ready() ? gemm16Sms() : 0;
  const bool paeHasLnScale = hasW(P + ".paeLogitsLnScale"), paeHasLnOff = hasW(P + ".paeLogitsLnOffset");
  const bool canPaeTf32 = paeTf32Sms > 0 && !hasW(P + ".paeInterLogits") && (paeHasLnScale == paeHasLnOff) &&
                          (!hasW(P + ".paeLogitsBias") || lenW(P + ".paeLogitsBias") == (size_t)NB);
  const bool canPaeInterTf32 = paeTf32Sms > 0 && !paeHasLnScale && !paeHasLnOff &&
                               hasW(P + ".paeInterLogits") && !hasW(P + ".paeLogitsBias") &&
                               !hasW(P + ".paeInterLogitsBias") && lenW(P + ".paeInterLogits") == (size_t)C * NB;
  const bool fusedOnly = !needPde && (
      ((canPaeFused || canPaeInterFused) && !M.flag("trunk.dialect.chaiConfidence") && !M.flag("trunk.dialect.rnaPtm")) ||
      (canPaeTf32 && !(M.flag("trunk.dialect.chaiConfidence") && M.flag("trunk.dialect.rnaPtm"))) ||
      (canPaeInterTf32 && !M.flag("trunk.dialect.chaiConfidence") && !M.flag("trunk.dialect.rnaPtm")));
#else
  const bool fusedOnly = !needPde && (canPaeFused || canPaeInterFused) &&
                         !M.flag("trunk.dialect.chaiConfidence") && !M.flag("trunk.dialect.rnaPtm");
#endif
  // on a card short of room the stack's scratch goes before the heads allocate theirs, so the two peak
  // apart rather than together
  // (and where the pair is not short of room but the heads' whole forms do not fit beside the stack's scratch: Mol-1's
  // 448-wide blocks hold 19 GB of it at 1,033 tokens, and the heads' LayerNorm was 1.9 GB short on a 40 GB A100. The
  // heads' own go back at the end then, or the next sample's blocks meet them)
  const bool headsTight = !shortPair(pairs, C) && [&] {
    if (fusedOnly) {
      size_t missing = 0;
      auto checkPair = [&](const char* name) {
        auto it = SCRATCH.find(name);
        if (it == SCRATCH.end() || !it->second.first || it->second.second < pairs * sizeof(float)) ++missing;
      };
      for (auto name : {"conf.pae", "conf.tmTerm", "conf.tmChain"}) checkPair(name);
      if (M.flag("trunk.dialect.chaiConfidence")) checkPair("conf.tmOthers");
      if (M.flag("trunk.dialect.rnaPtm")) checkPair("conf.tmRna");
      if (!missing) return false;
      size_t f, tt; deviceMemInfo(&f, &tt);
      return f < pairs * (missing + 2) * sizeof(float) + spareKept(tt, 20);
    }
    auto ln = SCRATCH.find("conf.ln");
    if (ln != SCRATCH.end() && ln->second.first) return false;     // (held from the sample before: they fitted)
    size_t f, tt; deviceMemInfo(&f, &tt);
    // (LN, two sets of logits, the maps; and the symmetrised pair a PDE projected from z + z^T reads: conf.sym)
    const size_t wide = needPde && M.flag("trunk.dialect.preSymmetrisedPde") ? 2 * (size_t)C : (size_t)C;
    return f < pairs * (wide + 2 * 64 + 5) * sizeof(float) + spareKept(tt, 20);
  }();
  if (shortPair(pairs, C) || headsTight) {
    releaseScratch({ "tri.", "trib.", "grid.", "mpfa.", "ri.", "tg.", "attn.vt8", "tr.", "st.", "p16.", "ada384." });
  }
  memReport("confidence: blocks done");
  // The 64 error bins go up to 31 A, with a final step past the second-to-last.
  // (helixfold3's top edge is 32 A: colabfold-jax HELIXFOLD3_SETTINGS heads.confidence.max_error_bin)
  double step = (M.has(P + ".maxErrorBin") ? M.meta(P + ".maxErrorBin") : 31.0) / (NB - 2);
  float dCentresBuf[128];
  for (int b = 0; b < NB - 1; ++b) dCentresBuf[b] = (float)(b * step + step / 2);
  dCentresBuf[NB - 1] = (float)(dCentresBuf[NB - 2] + step);
  // (helixfold3 weights pTM by the FRAME mask as well: a token without a frame counts toward neither d0 nor any pair -
  // helixfold/common/confidence.py, colabfold-jax confidence_head)
  const float* tmSeqMask = seqMask;
  if (hf3) {
    std::vector<float> seqBuf;
    const float* seq = hostSeqMask(seqMask, n, seqBuf);
    const std::vector<char> frame = tokenFrameMask(n);
    std::vector<float> ts(n);
    for (int i = 0; i < n; ++i) ts[i] = seq[i] > 0 && frame[i] ? 1.f : 0.f;
    float* d = scratch<float>("conf.tmSeq", n);
    CK(cudaMemcpyAsync(d, ts.data(), n * 4, cudaMemcpyHostToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    tmSeqMask = d;
  }
  float* dTables = scratch<float>("conf.centres", 2 * NB);
  if (confOptOn) {
    struct CentreCache {
      float* pin = nullptr; uint64_t atomGen = ~0ull, scratchRel = ~0ull; int n = 0;
      const float* seqMask = nullptr; float* dev = nullptr;
    };
    static LF_TLS CentreCache cc;
    static LF_TLS bool ccHooked = false;
    if (!ccHooked) {
      FORGET_HOOKS.push_back([] { if (cc.pin) { CK(cudaFreeHost(cc.pin)); cc.pin = nullptr; } cc.dev = nullptr; });
      ccHooked = true;
    }
    if (cc.atomGen != (uint64_t)SCORE_ATOMS_GEN || cc.scratchRel != SCRATCH_RELEASES ||
        cc.n != n || cc.seqMask != tmSeqMask || cc.dev != dTables) {
      std::vector<float> seqBuf;
      const float* seq = hostSeqMask(tmSeqMask, n, seqBuf);
      int real = 0; for (int i = 0; i < n; ++i) real += seq[i] > 0;
      double d0 = 1.24 * std::cbrt(std::max(real, 19) - 15.0) - 1.8;
      for (int b = 0; b < NB; ++b) dCentresBuf[NB + b] = (float)(1 / (1 + (double)dCentresBuf[b] * dCentresBuf[b] / (d0 * d0)));
      if (!cc.pin) CK(cudaMallocHost(&cc.pin, 2 * NB * sizeof(float)));
      memcpy(cc.pin, dCentresBuf, 2 * NB * sizeof(float));
      CK(cudaMemcpyAsync(dTables, cc.pin, 2 * NB * sizeof(float), cudaMemcpyHostToDevice, STREAM));
      cc.atomGen = (uint64_t)SCORE_ATOMS_GEN; cc.scratchRel = SCRATCH_RELEASES;
      cc.n = n; cc.seqMask = tmSeqMask; cc.dev = dTables;
    }
  } else {
    double d0 = 0;
    {
      std::vector<float> seqBuf;
      const float* seq = hostSeqMask(tmSeqMask, n, seqBuf);
      int real = 0; for (int i = 0; i < n; ++i) real += seq[i] > 0;
      d0 = 1.24 * std::cbrt(std::max(real, 19) - 15.0) - 1.8;
      for (int b = 0; b < NB; ++b) dCentresBuf[NB + b] = (float)(1 / (1 + (double)dCentresBuf[b] * dCentresBuf[b] / (d0 * d0)));
    }
    CK(cudaMemcpyAsync(dTables, dCentresBuf, 2 * NB * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  }
  const float* dCentres = dTables;
  const float* dPerBin = dTables + NB;
  ChainTm ct;
  {
    std::vector<float> seqBuf;
    ct = chainTmTables(M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId"),
                       hostSeqMask(tmSeqMask, n, seqBuf), n, dCentresBuf, NB, "conf");
  }
  // on a card short of room the heads' LayerNorm (and the symmetrised pair it reads) run in row chunks
  bool chunked = shortPair(pairs, C) || p16;   // (a bf16 pair is read in widened row chunks)
  size_t rowsPer = chunked ? std::max<size_t>(1, std::min(pairs, CHUNK / C)) : pairs;
  float* ln = fusedOnly ? nullptr : scratch<float>("conf.ln", rowsPer * C);
  // Chunked projections reuse one chunk of logits. The fused kernel never materialises them.
  float* logits = fusedOnly ? nullptr : scratch<float>("conf.logits", rowsPer * NB);
  ConfidenceOut out;
  // Only callers such as oracle comparisons and the sharded gather read PDE.
  float* pde = needPde ? scratch<float>("conf.pde", pairs) : nullptr;
  float* pae = scratch<float>("conf.pae", pairs);
  bool preSym = M.flag("trunk.dialect.preSymmetrisedPde");
  // a head LayerNorm the bundle does not carry is no LayerNorm (boltz2 reads z and s directly)
  auto headNorm = [&](const float* x, float* buf, size_t rows, int Cx, const std::string& name) -> const float* {
    if (!hasW(P + "." + name + "Scale")) return x;
    layerNorm2<float, float>(x, buf, rows, Cx, P + "." + name + "Scale", P + "." + name + "Offset");
    return buf;
  };
  // boltz2 splits each pair head into an intra-chain and an inter-chain projection
  const int* asymDev = Idev("batch.asymId");
  float* interLogits = !fusedOnly && (hasW(P + ".interHalfDistanceLogits") || hasW(P + ".paeInterLogits"))
    ? scratch<float>("conf.interLogits", rowsPer * NB) : nullptr;
  auto project = [&](const float* x, const std::string& w, const std::string& inter) {
    linear<float, float>(x, logits, pairs, C, NB, P + "." + w);
    if (hasW(P + "." + w + "Bias")) addVectorK<<<blocks(pairs * NB), 256, 0, STREAM>>>(logits, W(P + "." + w + "Bias"), pairs, NB);
    if (!hasW(P + "." + inter)) return;
    linear<float, float>(x, interLogits, pairs, C, NB, P + "." + inter);
    interChainLogitsK<<<blocks(pairs * NB), 256, 0, STREAM>>>(logits, interLogits, asymDev, n, NB);
  };
  if (hasW(P + ".interHalfDistanceLogits") && !preSym) { fprintf(stderr, "split PDE heads need the pre-symmetrised PDE\n"); lfExit(1); }
  // The normalised PDE needs a separate input only when the sum precedes the norm.
  const bool normPde = needPde && hasW(P + ".logitsLnScale");
  float* sym = normPde && preSym && chunked ? scratch<float>("conf.sym", rowsPer * C) : nullptr;
  // chunked: a chunk's logits (with boltz2's inter-chain half) and their expectation, pair by pair
  auto chunkLogits = [&](const float* xn, size_t r0, size_t cnt, const std::string& w, const std::string& inter) {
    linear<float, float>(xn, logits, cnt, C, NB, P + "." + w);
    if (hasW(P + "." + w + "Bias")) addVectorK<<<blocks(cnt * NB), 256, 0, STREAM>>>(logits, W(P + "." + w + "Bias"), cnt, NB);
    if (!hasW(P + "." + inter)) return;
    linear<float, float>(xn, interLogits, cnt, C, NB, P + "." + inter);
    interChainLogitsChunkK<<<blocks(cnt * NB), 256, 0, STREAM>>>(logits, interLogits, asymDev, n, NB, r0, cnt);
  };
  float* tmTerm = scratch<float>("conf.tmTerm", pairs);
  float* tmChain = scratch<float>("conf.tmChain", pairs);
  // chai-1's ipTM takes d0 from the tokens outside the anchor's chain (chai_lab/ranking/ptm.py): a term of its own
  ChainTm co; float* tmOthers = nullptr;
  if (M.flag("trunk.dialect.chaiConfidence") && ct.nc > 1) {
    std::vector<float> seqBuf;
    co = chainTmTables(M.i("batch.asymId"), hostSeqMask(seqMask, n, seqBuf), n, dCentresBuf, NB, "conf.others", true);
    tmOthers = scratch<float>("conf.tmOthers", pairs);
  }
  // Nucleo's ptm_rna (sample_confidence.py, calculate_ptm with the RNA tokens and d0 "rna"): the RNA tokens as one
  // chain, the bins' weights at US-align's RNA d0 of their count
  ChainTm cr; float* tmRna = nullptr; std::vector<char> rna;
  if (M.flag("trunk.dialect.rnaPtm")) {
    std::vector<float> seqBuf;
    const float* seq = hostSeqMask(seqMask, n, seqBuf);
    const int* isRna = M.i("batch.isRna");
    rna.resize(n);
    std::vector<int> of(n);
    int count = 0;
    for (int i = 0; i < n; ++i) { rna[i] = isRna[i] && seq[i] > 0; of[i] = rna[i] ? 0 : -1; count += rna[i]; }
    if (count) {
      const double dr = ptm::d0Rna(count);
      std::vector<float> tab(NB);
      for (int b = 0; b < NB; ++b) tab[b] = (float)(1 / (1 + (double)dCentresBuf[b] * dCentresBuf[b] / (dr * dr)));
      cr.nc = 1;
      cr.chainOf = scratch<int>("conf.rna.chainOf", n);
      cr.tables = scratch<float>("conf.rna.tables", NB);
      CK(cudaMemcpyAsync(cr.chainOf, of.data(), n * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      CK(cudaMemcpyAsync(cr.tables, tab.data(), NB * sizeof(float), cudaMemcpyHostToDevice, STREAM));
      CK(cudaStreamSynchronize(STREAM));   // (of, tab are this block's)
      tmRna = scratch<float>("conf.tmRna", pairs);
    }
  }
  if (chunked) {
    // the PDE: AF3 symmetrises AFTER the projection (expectation of l_ij + l_ji), protenix2 and boltz2 before it
    // (LN(z + z^T) W). Chunked, AF3's form is taken through linearity, W LN(z_ij) + W LN(z_ji) = W (LN(z_ij) +
    // LN(z_ji)): one projection of the summed norms, its own chunk - the same logits up to rounding
    float* sym2 = normPde && !preSym ? scratch<float>("conf.symT", rowsPer * C) : nullptr;
    float* ln2 = normPde && !preSym ? scratch<float>("conf.ln2", rowsPer * C) : nullptr;
    if (needPde) for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
      size_t cnt = std::min(rowsPer, pairs - r0);
      if (preSym || !normPde) {
        float* sum = normPde ? sym : ln;
        if (p16) symmetriseRowsK<P16><<<blocks(cnt * C), 256, 0, STREAM>>>(pair, sum, r0, cnt, n, C);
        else symmetriseRowsK<<<blocks(cnt * C), 256, 0, STREAM>>>(pair, sum, r0, cnt, n, C);
        if (normPde) layerNorm2<float, float>(sum, ln, cnt, C, P + ".logitsLnScale", P + ".logitsLnOffset");
      } else {
        layerNormPairRows(pair, p16, r0, ln, cnt, C, P + ".logitsLnScale", P + ".logitsLnOffset");
        if (p16) transposedRowsK<P16><<<blocks(cnt * C), 256, 0, STREAM>>>(pair, sym2, r0, cnt, n, C);
        else transposedRowsK<<<blocks(cnt * C), 256, 0, STREAM>>>(pair, sym2, r0, cnt, n, C);
        layerNorm2<float, float>(sym2, ln2, cnt, C, P + ".logitsLnScale", P + ".logitsLnOffset");
        launchAddK(ln, ln2, cnt * C);
      }
      chunkLogits(ln, r0, cnt, "leftHalfDistanceLogits", "interHalfDistanceLogits");
      expectationK<<<blocks(cnt), 256, 0, STREAM>>>(logits, pde + r0, pairMask + r0, cnt, NB, dCentres, 0, 1.f);
    }
    if (canPaeFused && !tmOthers && !tmRna) {
      gout90::tu_launchPaeFused90(pair, ptc::kMajor(Wh(P + ".paeLogits"), 128, 64),
                                  W(P + ".paeLogitsLnScale"), W(P + ".paeLogitsLnOffset"), pairMask,
                                  dCentres, dPerBin, ct.chainOf, ct.tables,
                                  pae, tmTerm, tmChain, pairs, n, ct.nc, paeSm90Sms, STREAM);
#if LF_PAE_INTER90 && !LF_PAIR_FP16
    } else if (canPaeInterFused && !tmOthers && !tmRna) {
      gout90::tu_launchPaeInterFused90(pair, Wbf(P + ".paeLogits"), Wbf(P + ".paeInterLogits"), pairMask,
                                       dCentres, dPerBin, asymDev, ct.chainOf, ct.tables,
                                       pae, tmTerm, tmChain, pairs, n, ct.nc, paeSm90Sms, STREAM);
#endif
#if LF_CONF_FUSE
    } else if (canPaeTf32 && !(tmOthers && tmRna)) {
      paefused::PaeTf32P pp{
        pair, W(P + ".paeLogits"), Wopt(P + ".paeLogitsBias"),
        paeHasLnScale ? W(P + ".paeLogitsLnScale") : nullptr,
        paeHasLnOff ? W(P + ".paeLogitsLnOffset") : nullptr,
        pairMask, dCentres, dPerBin, ct.chainOf, ct.tables, pae, tmTerm, tmChain,
        tmOthers ? co.chainOf : (tmRna ? cr.chainOf : nullptr),
        tmOthers ? co.tables  : (tmRna ? cr.tables  : nullptr),
        tmOthers ? tmOthers   : tmRna,
        pairs, n, ct.nc, tmOthers ? co.nc : (tmRna ? cr.nc : 0), C
      };
      if (p16) paefused::launchPaeFusedTf32<P16>(pp, paeHasLnScale, paeTf32Sms, STREAM);
      else paefused::launchPaeFusedTf32<float>(pp, paeHasLnScale, paeTf32Sms, STREAM);
    } else if (canPaeInterTf32 && !tmOthers && !tmRna) {
      paefused::PaeInterTf32P ip{
        pair, W(P + ".paeLogits"), W(P + ".paeInterLogits"), pairMask, dCentres, dPerBin,
        asymDev, ct.chainOf, ct.tables, pae, tmTerm, tmChain, pairs, n, ct.nc, C
      };
      if (p16) paefused::launchPaeInterFusedTf32<P16>(ip, paeTf32Sms, STREAM);
      else paefused::launchPaeInterFusedTf32<float>(ip, paeTf32Sms, STREAM);
#endif
    } else for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
      size_t cnt = std::min(rowsPer, pairs - r0);
      const float* xn = confidencePaeRows(pair, p16, r0, ln, cnt, C, P);
      chunkLogits(xn, r0, cnt, "paeLogits", "paeInterLogits");
      if (confOptOn && NB == 64) {
        expectationTmChain64K<<<blocks(cnt), 256, 0, STREAM>>>(logits, pae + r0, pairMask + r0, cnt, r0, n,
          dCentres, tmTerm + r0, dPerBin, tmChain + r0, ct.chainOf, ct.nc, ct.tables);
      } else {
        expectationK<<<blocks(cnt), 256, 0, STREAM>>>(logits, pae + r0, pairMask + r0, cnt, NB, dCentres, 0, 1.f, tmTerm + r0, dPerBin);
        tmChainK<<<blocks(cnt), 256, 0, STREAM>>>(logits, tmChain + r0, cnt, r0, n, NB, ct.chainOf, ct.nc, ct.tables);
      }
      if (tmOthers) tmChainK<<<blocks(cnt), 256, 0, STREAM>>>(logits, tmOthers + r0, cnt, r0, n, NB, co.chainOf, co.nc, co.tables);
      if (tmRna) tmChainK<<<blocks(cnt), 256, 0, STREAM>>>(logits, tmRna + r0, cnt, r0, n, NB, cr.chainOf, cr.nc, cr.tables);
    }
  } else {
    if (needPde) {
      const float* src = pair;
      if (preSym) {
        // symmetrised BEFORE the projection: LN(z + z^T) W (protenix2, boltz2); AF3 adds the transpose after
        float* whole = scratch<float>("conf.sym", pairs * C);
        symmetriseK<<<blocks(pairs * C), 256, 0, STREAM>>>(pair, whole, n, C);
        src = whole;
      }
      project(headNorm(src, ln, pairs, C, "logitsLn"), "leftHalfDistanceLogits", "interHalfDistanceLogits");
      expectationK<<<blocks(pairs), 256, 0, STREAM>>>(logits, pde, pairMask, pairs, NB, dCentres, preSym ? 0 : n, 1.f);
    }
#if LF_CONF_FUSE
    if (canPaeTf32 && !(tmOthers && tmRna)) {
      paefused::PaeTf32P pp{
        pair, W(P + ".paeLogits"), Wopt(P + ".paeLogitsBias"),
        paeHasLnScale ? W(P + ".paeLogitsLnScale") : nullptr,
        paeHasLnOff ? W(P + ".paeLogitsLnOffset") : nullptr,
        pairMask, dCentres, dPerBin, ct.chainOf, ct.tables, pae, tmTerm, tmChain,
        tmOthers ? co.chainOf : (tmRna ? cr.chainOf : nullptr),
        tmOthers ? co.tables  : (tmRna ? cr.tables  : nullptr),
        tmOthers ? tmOthers   : tmRna,
        pairs, n, ct.nc, tmOthers ? co.nc : (tmRna ? cr.nc : 0), C
      };
      paefused::launchPaeFusedTf32<float>(pp, paeHasLnScale, paeTf32Sms, STREAM);
    } else if (canPaeInterTf32 && !tmOthers && !tmRna) {
      paefused::PaeInterTf32P ip{
        pair, W(P + ".paeLogits"), W(P + ".paeInterLogits"), pairMask, dCentres, dPerBin,
        asymDev, ct.chainOf, ct.tables, pae, tmTerm, tmChain, pairs, n, ct.nc, C
      };
      paefused::launchPaeInterFusedTf32<float>(ip, paeTf32Sms, STREAM);
    } else {
      project(headNorm(pair, ln, pairs, C, "paeLogitsLn"), "paeLogits", "paeInterLogits");
      if (confOptOn && NB == 64) {
        expectationTmChain64K<<<blocks(pairs), 256, 0, STREAM>>>(logits, pae, pairMask, pairs, 0, n,
          dCentres, tmTerm, dPerBin, tmChain, ct.chainOf, ct.nc, ct.tables);
      } else {
        expectationK<<<blocks(pairs), 256, 0, STREAM>>>(logits, pae, pairMask, pairs, NB, dCentres, 0, 1.f, tmTerm, dPerBin);
        tmChainK<<<blocks(pairs), 256, 0, STREAM>>>(logits, tmChain, pairs, 0, n, NB, ct.chainOf, ct.nc, ct.tables);
      }
      if (tmOthers) tmChainK<<<blocks(pairs), 256, 0, STREAM>>>(logits, tmOthers, pairs, 0, n, NB, co.chainOf, co.nc, co.tables);
      if (tmRna) tmChainK<<<blocks(pairs), 256, 0, STREAM>>>(logits, tmRna, pairs, 0, n, NB, cr.chainOf, cr.nc, cr.tables);
    }
#else
    project(headNorm(pair, ln, pairs, C, "paeLogitsLn"), "paeLogits", "paeInterLogits");
    if (confOptOn && NB == 64) {
      expectationTmChain64K<<<blocks(pairs), 256, 0, STREAM>>>(logits, pae, pairMask, pairs, 0, n,
        dCentres, tmTerm, dPerBin, tmChain, ct.chainOf, ct.nc, ct.tables);
    } else {
      expectationK<<<blocks(pairs), 256, 0, STREAM>>>(logits, pae, pairMask, pairs, NB, dCentres, 0, 1.f, tmTerm, dPerBin);
      tmChainK<<<blocks(pairs), 256, 0, STREAM>>>(logits, tmChain, pairs, 0, n, NB, ct.chainOf, ct.nc, ct.tables);
    }
    if (tmOthers) tmChainK<<<blocks(pairs), 256, 0, STREAM>>>(logits, tmOthers, pairs, 0, n, NB, co.chainOf, co.nc, co.tables);
    if (tmRna) tmChainK<<<blocks(pairs), 256, 0, STREAM>>>(logits, tmRna, pairs, 0, n, NB, cr.chainOf, cr.nc, cr.tables);
#endif
  }
  // pTM and ipTM off the PAE logits: per pair the expected TM term, then the best anchor's
  // mean over the pairs it selects (ipTM: other chains only). shared/heads/tm-score.js.
  if (CONF_DEFER && ((tmOthers && !confidenceDeferChai(n)) || tmRna || hf3)) {
    fprintf(stderr, "confidenceHead: no deferred form for the requested TM terms or confidence head\n"); lfExit(1);
  }
  if (hf3) hf3ConfidencePlddt(out, single, hf3Enc, n, Cs);
  else confidencePlddt(out, single, n, Cs, headNorm);
  // When the heads borrowed the next sample's block scratch, return their
  // large buffers on both deferred exits too. Only the tight path synchronizes.
  auto releaseTight = [&] {
    if (headsTight) releaseScratch({ "conf.ln", "conf.ln2", "conf.sym", "conf.symT", "conf.logits", "conf.interLogits" });
  };
  if (CONF_DEFER) {
    ConfDeferred& d = *CONF_DEFER;
    const size_t pd = (size_t)n * std::min(dense, 24);
#if LF_CONF_TM_GPU
    const bool useGpuTm = confidenceGpuTm(n);
    if (useGpuTm) {
      double* dTmMean = scratch<double>("conf.tmMean", (size_t)n * 2);
      uint8_t* dTmHas = scratch<uint8_t>("conf.tmHas", (size_t)n * 2);
      tmReduceRowsExactK<<<(unsigned)n, 256, 0, STREAM>>>(tmTerm, tmSeqMask, asymDev, frameMaskDevice(n), n, dTmMean, dTmHas);
      const size_t nMat = needPde ? 3 : 2;
      const size_t tmMeanOff = (nMat * pairs + pd + 1) & ~size_t(1);   // 8-byte aligned in float units
      const size_t tmHasOff = tmMeanOff + (size_t)n * 4;               // 2*n doubles = 4*n floats
      size_t need = tmHasOff + ((size_t)n * 2 + 3) / 4;
#if LF_CHAI1_CONF_DEFER
      double* dTmOMean = nullptr; uint8_t* dTmOHas = nullptr;
      size_t tmOMeanOff = 0, tmOHasOff = 0;
      if (tmOthers) {
        dTmOMean = scratch<double>("conf.tmOMean", (size_t)n * 2);
        dTmOHas = scratch<uint8_t>("conf.tmOHas", (size_t)n * 2);
        tmReduceRowsExactK<<<(unsigned)n, 256, 0, STREAM>>>(tmOthers, seqMask, asymDev, frameMaskDevice(n), n, dTmOMean, dTmOHas);
        tmOMeanOff = (need + 1) & ~size_t(1);
        tmOHasOff = tmOMeanOff + (size_t)n * 4;
        need = tmOHasOff + ((size_t)n * 2 + 3) / 4;
      }
#endif
      d.prepare(need);
      CK(cudaMemcpyAsync(d.pin, tmChain, pairs * 4, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaMemcpyAsync(d.pin + pairs, pae, pairs * 4, cudaMemcpyDeviceToHost, STREAM));
      if (needPde) CK(cudaMemcpyAsync(d.pin + 2 * pairs, pde, pairs * 4, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaMemcpyAsync(d.pin + nMat * pairs, CONF_PLDDT_DEV, pd * 4, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaMemcpyAsync(d.pin + tmMeanOff, dTmMean, (size_t)n * 2 * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaMemcpyAsync(d.pin + tmHasOff, dTmHas, (size_t)n * 2 * sizeof(uint8_t), cudaMemcpyDeviceToHost, STREAM));
#if LF_CHAI1_CONF_DEFER
      if (tmOthers) {
        CK(cudaMemcpyAsync(d.pin + tmOMeanOff, dTmOMean, (size_t)n * 2 * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
        CK(cudaMemcpyAsync(d.pin + tmOHasOff, dTmOHas, (size_t)n * 2 * sizeof(uint8_t), cudaMemcpyDeviceToHost, STREAM));
      }
      d.hasTmOthers = (tmOthers != nullptr); d.tmOthersMeanOff = tmOMeanOff; d.tmOthersHasOff = tmOHasOff;
#endif
      CK(cudaEventRecord(d.ev, STREAM));
      d.pairs = pairs; d.plddtN = pd; d.n = n; d.dense = dense; d.seqMask = tmSeqMask; d.hasPde = needPde;
      d.gpuTm = true; d.tmMeanOff = tmMeanOff; d.tmHasOff = tmHasOff;
      d.seqBuf.clear(); d.hostSeq = nullptr;
      releaseTight();
      return out;
    }
    d.gpuTm = false;
#if LF_CHAI1_CONF_DEFER
    d.hasTmOthers = false;
#endif
#endif
    const size_t nMat = needPde ? 4 : 3;
    const size_t need = nMat * pairs + pd;
    d.prepare(need);
    CK(cudaMemcpyAsync(d.pin, tmTerm, pairs * 4, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(d.pin + pairs, tmChain, pairs * 4, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(d.pin + 2 * pairs, pae, pairs * 4, cudaMemcpyDeviceToHost, STREAM));
    if (needPde) CK(cudaMemcpyAsync(d.pin + 3 * pairs, pde, pairs * 4, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(d.pin + nMat * pairs, CONF_PLDDT_DEV, pd * 4, cudaMemcpyDeviceToHost, STREAM));
    CK(cudaEventRecord(d.ev, STREAM));
    d.pairs = pairs; d.plddtN = pd; d.n = n; d.dense = dense; d.seqMask = seqMask; d.hasPde = needPde;
    d.seqBuf.clear(); d.hostSeq = hostSeqMask(seqMask, n, d.seqBuf);
    releaseTight();
    return out;
  }
#if LF_CONF_TM_GPU
  const bool useGpuTmEager = confidenceGpuTm(n);
  std::vector<double> tmMeanHost; std::vector<uint8_t> tmHasHost;
  std::vector<float> tmHost;
  std::vector<float> chainHost(pairs);
  out.pae.resize(pairs);
  if (needPde) out.pde.resize(pairs);
  if (useGpuTmEager) {
    double* dTmMean = scratch<double>("conf.tmMean", (size_t)n * 2);
    uint8_t* dTmHas = scratch<uint8_t>("conf.tmHas", (size_t)n * 2);
    tmReduceRowsExactK<<<(unsigned)n, 256, 0, STREAM>>>(tmTerm, tmSeqMask, asymDev, frameMaskDevice(n), n, dTmMean, dTmHas);
    tmMeanHost.resize((size_t)n * 2); tmHasHost.resize((size_t)n * 2);
    CK(cudaMemcpyAsync(tmMeanHost.data(), dTmMean, (size_t)n * 2 * sizeof(double), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaMemcpyAsync(tmHasHost.data(), dTmHas, (size_t)n * 2 * sizeof(uint8_t), cudaMemcpyDeviceToHost, STREAM));
  } else {
    tmHost.resize(pairs);
    CK(cudaMemcpyAsync(tmHost.data(), tmTerm, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  }
  CK(cudaMemcpyAsync(chainHost.data(), tmChain, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(out.pae.data(), pae, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  if (needPde) CK(cudaMemcpyAsync(out.pde.data(), pde, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  finishConfidencePlddt(out, n, dense);
  if (useGpuTmEager) confidenceTmFromRows(out, tmMeanHost.data(), tmHasHost.data(), std::move(chainHost), n);
  else confidenceTm(out, tmHost, std::move(chainHost), tmSeqMask, n);
#else
  std::vector<float> tmHost(pairs), chainHost(pairs);
  out.pae.resize(pairs);
  if (needPde) out.pde.resize(pairs);
  CK(cudaMemcpyAsync(tmHost.data(), tmTerm, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(chainHost.data(), tmChain, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(out.pae.data(), pae, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  if (needPde) CK(cudaMemcpyAsync(out.pde.data(), pde, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  finishConfidencePlddt(out, n, dense);
  confidenceTm(out, tmHost, std::move(chainHost), tmSeqMask, n);
#endif
  if (tmOthers) { ConfidenceOut own; confidenceTm(own, download(tmOthers, pairs), {}, seqMask, n); out.iptm = own.iptm; }
  if (tmRna) {     // the best RNA anchor's mean over the RNA tokens (0 where no RNA token has a frame, as Nucleo's)
    const std::vector<float> term = download(tmRna, pairs);
    const std::vector<char> frame = tokenFrameMask(n);
    out.ptmRna = 0;
    bool any = false;
    for (int i = 0; i < n; ++i) {
      if (!rna[i] || !frame[i]) continue;
      double tot = 0; int cnt = 0;
      for (int j = 0; j < n; ++j) if (rna[j]) { tot += term[(size_t)i * n + j]; ++cnt; }
      if (std::isnan(tot / cnt)) { out.ptmRna = NAN; break; }
      out.ptmRna = any ? std::max(out.ptmRna, tot / cnt) : tot / cnt; any = true;
    }
  }
  releaseTight();
  return out;
}
#endif

// (a slot's results are on the host once its event has fired; its PAE plane and its chain TM term, [n][n] each, as
// confidenceFinish copies them out - af3.cu's sample thread renders the file's text and reduces the summary's chain
// scores from them while confidenceFinish runs)
inline void confidenceWait(ConfDeferred& d) { CK(cudaEventSynchronize(d.ev)); }
#if LF_CONF_TM_GPU
inline const float* confidencePae(const ConfDeferred& d) { return d.pin + (d.gpuTm ? d.pairs : 2 * d.pairs); }
inline const float* confidenceChainTerm(const ConfDeferred& d) { return d.pin + (d.gpuTm ? 0 : d.pairs); }
#else
inline const float* confidencePae(const ConfDeferred& d) { return d.pin + 2 * d.pairs; }
inline const float* confidenceChainTerm(const ConfDeferred& d) { return d.pin + d.pairs; }     // (ConfidenceOut's tmTerm)
#endif
// confidenceFinish in its two parts: the per-atom pLDDT first - all a structure file needs of the head, so af3.cu starts
// the sample's structure on it - then the pair planes and the TM scores
LF_ONCE_H void confidenceFinishPlddt(ConfDeferred& d, ConfidenceOut& out)
#if LF_BODY_H
{
  CK(cudaEventSynchronize(d.ev));
#if LF_CONF_TM_GPU
  const size_t p = d.pairs, nMat = (d.hasPde ? 4 : 3) - (d.gpuTm ? 1 : 0);
#else
  const size_t p = d.pairs, nMat = d.hasPde ? 4 : 3;
#endif
  out.plddt.assign(d.pin + nMat * p, d.pin + nMat * p + d.plddtN);
  finishConfidencePlddt(out, d.n, d.dense);
}
#else
;
#endif
LF_ONCE_H void confidenceFinishPairs(ConfDeferred& d, ConfidenceOut& out)
#if LF_BODY_H
{
  const size_t p = d.pairs;
#if LF_CONF_TM_GPU
  if (d.gpuTm) {
    auto planes = [&] {
      out.pae.assign(d.pin + p, d.pin + 2 * p);
      if (d.hasPde) out.pde.assign(d.pin + 2 * p, d.pin + 3 * p);
    };
    auto chain = [&] { return std::vector<float>(d.pin, d.pin + p); };
    const double* meanP = reinterpret_cast<const double*>(d.pin + d.tmMeanOff);
    const uint8_t* hasP = reinterpret_cast<const uint8_t*>(d.pin + d.tmHasOff);
    if (matrixjson::hostThreads(p, (size_t)1 << 18) > 1) {
      auto planesDone = matrixjson::spawn(planes);
      auto chainDone = matrixjson::spawn(chain);
      confidenceTmFromRows(out, meanP, hasP, {}, d.n);
      out.tmTerm = chainDone.get();
      planesDone.get();
    } else {
      planes();
      confidenceTmFromRows(out, meanP, hasP, chain(), d.n);
    }
#if LF_CHAI1_CONF_DEFER
    if (d.hasTmOthers) {
      ConfidenceOut own;
      confidenceTmFromRows(own, reinterpret_cast<const double*>(d.pin + d.tmOthersMeanOff),
                           reinterpret_cast<const uint8_t*>(d.pin + d.tmOthersHasOff), {}, d.n);
      out.iptm = own.iptm;
    }
#endif
    return;
  }
#endif
  auto planes = [&] {
    out.pae.assign(d.pin + 2 * p, d.pin + 3 * p);
    if (d.hasPde) out.pde.assign(d.pin + 3 * p, d.pin + 4 * p);
  };
  auto chain = [&] { return std::vector<float>(d.pin + p, d.pin + 2 * p); };
  // (the planes' copies - 8 MB each at 1,400 tokens - beside the TM reduction where they are worth a thread; the TM
  // plane is read in place, not copied)
  if (matrixjson::hostThreads(p, (size_t)1 << 18) > 1) {
    auto planesDone = matrixjson::spawn(planes);
    auto chainDone = matrixjson::spawn(chain);
    confidenceTm(out, d.pin, {}, d.seqMask, d.n, d.hostSeq);
    out.tmTerm = chainDone.get();
    planesDone.get();
  } else {
    planes();
    confidenceTm(out, d.pin, chain(), d.seqMask, d.n, d.hostSeq);
  }
}
#else
;
#endif
inline ConfidenceOut confidenceFinish(ConfDeferred& d) {
  ConfidenceOut out;
  confidenceFinishPlddt(d, out);
  confidenceFinishPairs(d, out);
  return out;
}
// Several GPUs on a sharded pair (sharded.cuh): the head on this rank's rows - its pair a copy of the trunk's slab, its
// blocks sh::pairUpdates and the sharded single track. Rank 0 gathers each rank's PAE and TM terms.
// A caller requesting PDE also needs a final all-to-all transpose and the extra output rows.
// This is collective. Rank 0 owns the results. The AF3 lineage's head
// without re-embedding or a global norm (not boltz2 or rf3 yet), in f16 (--fast)
// whether this model's confidence head has a sharded form: the AF3 lineage's plain head in f16 (af3.cu gathers the pair
// onto rank 0 for the others' - boltz2's re-embedding, rf3's, chai-1's - and runs their one-GPU head there)
inline bool confidenceShardable() {
  const std::string P = "confidence";
  return !(M.flag("trunk.dialect.confidenceGlobalNorm") || M.flag("trunk.dialect.chaiConfidence") || !CONF_HALF || M.flag(P + ".hf3") ||
           (hasW(P + ".interHalfDistanceLogits") && !M.flag("trunk.dialect.preSymmetrisedPde")));
}
#if LF_BODY_H
inline ConfidenceOut confidenceSharded(const mg::Shared& trunkZ, int lo, int rowsHere, const float* trunkSingle,
                                       const float* targetFeat, const float* pseudoBeta, const float* seqMask,
                                       const float* pairMask, int n, bool consume = false, bool needPde = true) {
  // consume: nothing reads the trunk's slab after this call - the head works in it rather than in a copy
  const std::string P = "confidence";
  int C = (int)M.meta(P + ".pairChannels"), Cs = (int)M.meta(P + ".singleChannels"), F = (int)M.meta(P + ".targetFeatWidth");
  const bool caDgram = M.flag("trunk.dialect.confidenceCaDgram"), chai = M.flag("trunk.dialect.chaiConfidence");
  if (!confidenceShardable()) {
    fprintf(stderr, "a sharded confidence head: the AF3 lineage's head and boltz2's in f16 only (not rf3 or chai-1 yet)\n"); lfExit(1);
  }
  const bool reembed = M.flag("trunk.dialect.reembedConfidencePair");
  const size_t pairs = (size_t)n * n, hp = (size_t)rowsHere * n, hf = (size_t)lo * n;
  const size_t slab = (size_t)sh::maxStored(n) * n * C * 2;
  mg::Shared& cz = consume ? const_cast<mg::Shared&>(trunkZ) : mg::shared("sh.cz", slab);
  mg::Shared* czTp = nullptr;                // (made where a form wants it: sh::pairUpdates, the PDE's rows)
  float* pair = (float*)cz.local;
  float* base = (float*)((P16*)cz.local - hf * C);
  float* single = scratch<float>("conf.single", (size_t)n * Cs);
  if (reembed) boltz2ReembedRows(base, single, trunkZ.local, trunkSingle, targetFeat, pseudoBeta, pairMask, n, C, Cs, F, lo, rowsHere);
  else {
  if (hp && !consume) CK(cudaMemcpyAsync(pair, trunkZ.local, hp * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(single, trunkSingle, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
  float* lr = scratch<float>("conf.lr", 2 * (size_t)n * C); float *left = lr, *right = lr + (size_t)n * C;
  static const bool confOptOn = true;
  bool lrCached = false;
  if (confOptOn && !M.flag("trunk.dialect.confidenceGlobalNorm") && SHARED_SLOT.find("conf.lr") == SHARED_SLOT.end()) {
    struct LrCache {
      uint64_t atomGen = ~0ull, scratchRel = ~0ull; int n = 0, C = 0, F = 0;
      const float* tf = nullptr; float* dev = nullptr;
    };
    static LF_TLS LrCache lrc;
    if (lrc.atomGen == (uint64_t)SCORE_ATOMS_GEN && lrc.scratchRel == SCRATCH_RELEASES &&
        lrc.n == n && lrc.C == C && lrc.F == F && lrc.tf == targetFeat && lrc.dev == lr) {
      lrCached = true;
    } else {
      lrc = { (uint64_t)SCORE_ATOMS_GEN, SCRATCH_RELEASES, n, C, F, targetFeat, lr };
    }
  }
  if (!lrCached) {
    std::string w2 = concatColumns(P + ".lrTargetFeat~stack", 1, {{P + ".leftTargetFeatProject", F * C, false},
                                                                  {P + ".rightTargetFeatProject", F * C, false}});
    const float one = 1.f, zero = 0.f;
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, n, F, &one, W(w2), CUDA_R_32F, C,
       (long long)F * C, targetFeat, CUDA_R_32F, F, 0, &zero, lr, CUDA_R_32F, C,
       (long long)n * C, 2, F32_TF32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
       F32_TF32 ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT));
  }
  int bins = (int)(lenW(P + ".distogramFeatProject") / C);
  if (bins != (caDgram ? 40 : 39)) { fprintf(stderr, "confidence distogram has %d bins\n", bins); lfExit(1); }
  int* binOf = scratch<int>("conf.bin", pairs); float* sqOf = scratch<float>("conf.sq", pairs);
  confidenceBinK<<<blocks(pairs), 256, 0, STREAM>>>(pseudoBeta, n, bins, 3.25f, 50.75f, caDgram, binOf, sqOf, false);
  if (hp) confidencePairInitK<P16><<<blocks((C & 3) == 0 ? (hp * (C >> 2)) : (hp * C)), 256, 0, STREAM>>>(base, left, right, binOf, sqOf, pairMask,
    W(P + ".distogramFeatProject"), n, C, Wopt(P + ".distanceFeatProject"), caDgram, false, hf * C, (hf + hp) * C);
  // (every pair's bin and distance, read by that init alone: 2.4 GB of whole-pair tables a rank at 17,290 tokens on 8)
  if (shortPair(pairs, C)) releaseScratch({ "conf.bin", "conf.sq" });
  if (hasW(P + ".inputSingleNormScale")) {
    clampK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(single, 512.f, (size_t)n * Cs);
    float* sn = scratch<float>("conf.singleNorm", (size_t)n * Cs);
    layerNorm2<float, float>(single, sn, n, Cs, P + ".inputSingleNormScale", P + ".inputSingleNormOffset");
    CK(cudaMemcpyAsync(single, sn, (size_t)n * Cs * 4, cudaMemcpyDeviceToDevice, STREAM));
  }
  }
  foldDualOutputs();
  int nb = 0; while (M.has(P + ".blocks." + std::to_string(nb) + ".singleChannels")) ++nb;
  bool swap = M.flag("trunk.dialect.swapTransposedBias"), divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  const bool was16 = PAIR16;
  PAIR16 = true;
  for (int k = 0; k < nb; ++k) {
    const std::string B = P + ".blocks." + std::to_string(k);
    sh::pairUpdates<half>(cz, czTp, "sh.czT", pairMask, n, C, B, swap, divide, 4);
    singleTrack<half>(single, pair, seqMask, n, C, Cs, B, nullptr, lo);
  }
  if (!czTp) {        // (a card short of room, the blocks' exchange buffers given back first: the triangle's product share
                      //  idle beside a new z^T share was 9 GB too many a rank at 11,856 tokens on 4)
    releaseScratch({ "tri.", "trib.", "grid.", "mpfa.", "ri.", "tg.", "attn.vt8", "tr.", "st.", "ada384." });
    trimPool();
    mg::release({ "sh.tp", "sh.tsa", "sh.tsb", "sh.zTc", "sh.bias" }, mg::FREE);
    if (needPde) czTp = &mg::shared("sh.czT", slab);
  }
  if (needPde) sh::transpose(cz, *czTp, n, C);
  PAIR16 = was16;
  releaseScratch({ "tri.", "trib.", "grid.", "mpfa.", "ri.", "tg.", "attn.vt8", "tr.", "st.", "ada384." });
  // (helixfold3's top edge is 32 A: colabfold-jax HELIXFOLD3_SETTINGS heads.confidence.max_error_bin)
  const int NB = 64; double step = (M.has(P + ".maxErrorBin") ? M.meta(P + ".maxErrorBin") : 31.0) / (NB - 2);
  std::vector<float> centres(NB);
  for (int b = 0; b < NB - 1; ++b) centres[b] = (float)(b * step + step / 2);
  centres[NB - 1] = (float)(centres[NB - 2] + step);
  float* dCentres = scratch<float>("conf.centres", NB);
  CK(cudaMemcpyAsync(dCentres, centres.data(), NB * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  double d0;
  {
    std::vector<float> seqBuf;
    const float* seq = hostSeqMask(seqMask, n, seqBuf);
    int real = 0; for (int i = 0; i < n; ++i) real += seq[i] > 0;
    d0 = 1.24 * std::cbrt(std::max(real, 19) - 15.0) - 1.8;
  }
  std::vector<float> perBin(NB);
  for (int b = 0; b < NB; ++b) perBin[b] = (float)(1 / (1 + (double)centres[b] * centres[b] / (d0 * d0)));
  float* dPerBin = scratch<float>("conf.perBin", NB);
  CK(cudaMemcpyAsync(dPerBin, perBin.data(), NB * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  auto headNorm = [&](const float* x, float* buf, size_t rows, int Cx, const std::string& name) -> const float* {
    if (!hasW(P + "." + name + "Scale")) return x;
    layerNorm2<float, float>(x, buf, rows, Cx, P + "." + name + "Scale", P + "." + name + "Offset");
    return buf;
  };
  const bool preSym = M.flag("trunk.dialect.preSymmetrisedPde");
  const size_t held = (size_t)sh::maxStored(n) * n;
  mg::Shared* pdeS = needPde ? &mg::shared("sh.c.pde", std::max<size_t>(held, 1) * 4) : nullptr;
  mg::Shared& paeS = mg::shared("sh.c.pae", std::max<size_t>(held, 1) * 4);
  mg::Shared& tmS = mg::shared("sh.c.tm", std::max<size_t>(held, 1) * 4);
  mg::Shared& tmcS = mg::shared("sh.c.tmc", std::max<size_t>(held, 1) * 4);   // (the interface term: tmChainK)
  float* pde = pdeS ? (float*)pdeS->local : nullptr;
  float *pae = (float*)paeS.local, *tm = (float*)tmS.local, *tmc = (float*)tmcS.local;
  ChainTm ct;
  {
    std::vector<float> seqBuf;
    ct = chainTmTables(M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId"),
                       hostSeqMask(seqMask, n, seqBuf), n, centres.data(), NB, "conf");
  }
  const size_t rowsPer = std::max<size_t>(1, std::min(std::max<size_t>(hp, 1), CHUNK / C));
  float* ln = scratch<float>("conf.ln", rowsPer * C);
  const bool normPde = needPde && hasW(P + ".logitsLnScale");
  float* ln2 = normPde ? scratch<float>("conf.ln2", rowsPer * C) : nullptr;
  float* logits = scratch<float>("conf.logits", rowsPer * NB);
  // boltz2's pair heads: an intra-chain and an inter-chain projection, each pair taking its own
  const int* asymDev = Idev("batch.asymId");
  float* interLogits = (needPde && hasW(P + ".interHalfDistanceLogits")) || hasW(P + ".paeInterLogits")
                           ? scratch<float>("conf.interLogits", rowsPer * NB) : nullptr;
  auto chunkLogits = [&](const float* xn, size_t r0, size_t cnt, const std::string& w, const std::string& inter) {
    linear<float, float>(xn, logits, cnt, C, NB, P + "." + w);
    if (!hasW(P + "." + inter)) return;
    linear<float, float>(xn, interLogits, cnt, C, NB, P + "." + inter);
    interChainLogitsChunkK<<<blocks(cnt * NB), 256, 0, STREAM>>>(logits, interLogits, asymDev, n, NB, hf + r0, cnt);
  };
  for (size_t r0 = 0; r0 < hp; r0 += rowsPer) {
    size_t cnt = std::min(rowsPer, hp - r0);
    if (needPde) {
      // Both shards are contiguous. Keep the old operand order for each PDE, including the no-norm case.
      const float* trn = (const float*)czTp->local;
      if (preSym || !normPde) {
        float* sum = normPde ? ln2 : ln;
        ownRowsK<P16><<<blocks(cnt * C), 256, 0, STREAM>>>(preSym ? trn : pair, sum, r0, cnt, C, preSym ? pair : trn);
        if (normPde) layerNorm2<float, float>(sum, ln, cnt, C, P + ".logitsLnScale", P + ".logitsLnOffset");
      } else {
        layerNormPairRows(pair, true, r0, ln, cnt, C, P + ".logitsLnScale", P + ".logitsLnOffset");
        layerNormPairRows(trn, true, r0, ln2, cnt, C, P + ".logitsLnScale", P + ".logitsLnOffset");
        launchAddK(ln, ln2, cnt * C);
      }
      chunkLogits(ln, r0, cnt, "leftHalfDistanceLogits", "interHalfDistanceLogits");
      expectationK<<<blocks(cnt), 256, 0, STREAM>>>(logits, pde + r0, pairMask + hf + r0, cnt, NB, dCentres, 0, 1.f);
    }
    chunkLogits(confidencePaeRows(pair, true, r0, ln, cnt, C, P), r0, cnt, "paeLogits", "paeInterLogits");
    expectationK<<<blocks(cnt), 256, 0, STREAM>>>(logits, pae + r0, pairMask + hf + r0, cnt, NB, dCentres, 0, 1.f, tm + r0, dPerBin);
    tmChainK<<<blocks(cnt), 256, 0, STREAM>>>(logits, tmc + r0, cnt, hf + r0, n, NB, ct.chainOf, ct.nc, ct.tables);
  }
  ConfidenceOut out;
  mg::fence(); mg::hostFence();
  if (mg::RANK == 0) {
    std::vector<float> term(pairs), chain(pairs);
    out.pae.resize(pairs); if (needPde) out.pde.resize(pairs);
    for (int r = 0; r < mg::WORLD; ++r) {
      int rlo, rhi; sh::rowsOf(n, r, rlo, rhi); const size_t cntR = (size_t)sh::storedRows(n, r) * n;
      if (!cntR) continue;
      CK(cudaMemcpy(out.pae.data() + (size_t)rlo * n, paeS.peer[r], cntR * 4, cudaMemcpyDefault));
      if (pdeS) CK(cudaMemcpy(out.pde.data() + (size_t)rlo * n, pdeS->peer[r], cntR * 4, cudaMemcpyDefault));
      CK(cudaMemcpy(term.data() + (size_t)rlo * n, tmS.peer[r], cntR * 4, cudaMemcpyDefault));
      CK(cudaMemcpy(chain.data() + (size_t)rlo * n, tmcS.peer[r], cntR * 4, cudaMemcpyDefault));
    }
    confidenceTm(out, term, std::move(chain), seqMask, n);
    confidencePlddt(out, single, n, Cs, headNorm);
    CK(cudaStreamSynchronize(STREAM));
    finishConfidencePlddt(out, n, (int)M.meta("batch.dense"));
  }
  mg::release({ "sh.cz", "sh.c." });       // (collective: the next sample's head makes its own)
  return out;
}
#endif
