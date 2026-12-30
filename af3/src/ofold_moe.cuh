// OFold's mixture of experts (ofold/modules/moe, colabfold-jax network/ofold.py _moe_page): 64 routed experts and one
// shared expert. The router is sigmoid(W x); the experts are chosen on the score plus the routing biases of the
// position's modality group (4 token modalities, 10 modality pairs) and a global bias, top 7 (the lower index first on
// a tie, as a stable argsort); the selected raw scores, renormalised, weight the experts' outputs. A masked position
// gives zero and is routed to nothing.
//
// The routed experts run as a grouped GEMM over only the selected (position, expert) pairs: the positions sorted into
// per-expert segments padded to the tile height, one tile of one expert a block, no host round trip.
#pragma once
#include "ofold_ops.cuh"
#include <mma.h>

namespace ofo {

constexpr int NE = 64, TOPK = 7, TM = 64;   // experts, chosen, tile height (a segment is padded to it)

// one position a thread: sel ascending by expert (the combine's summation order), w the renormalised scores
__global__ void routeK(const float* __restrict__ logits, const int* __restrict__ groups, const float* __restrict__ valid,
                       const float* __restrict__ rbias, const float* __restrict__ gbias, int* __restrict__ sel,
                       float* __restrict__ wsel, int* __restrict__ counts, size_t P) {
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  if (valid && valid[p] == 0.f) {
    for (int k = 0; k < TOPK; ++k) { sel[p * TOPK + k] = -1; wsel[p * TOPK + k] = 0.f; }
    return;
  }
  const float* lg = logits + p * NE;
  const float* rb = rbias + (size_t)groups[p] * NE;
  float key[NE];
  for (int e = 0; e < NE; ++e) key[e] = (1.f / (1.f + expf(-lg[e])) + rb[e]) + gbias[e];
  int chosen[TOPK];
  unsigned long long taken = 0;
  for (int k = 0; k < TOPK; ++k) {
    int best = -1; float bv = 0.f;
    for (int e = 0; e < NE; ++e)
      if (!((taken >> e) & 1ull) && (best < 0 || key[e] > bv)) { best = e; bv = key[e]; }
    taken |= 1ull << best; chosen[k] = best;
  }
  // ascending by expert
  for (int a = 1; a < TOPK; ++a) for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) { int t = chosen[b]; chosen[b] = chosen[b - 1]; chosen[b - 1] = t; }
  float sc[TOPK], s = 0.f;
  for (int k = 0; k < TOPK; ++k) { sc[k] = 1.f / (1.f + expf(-lg[chosen[k]])); }
  // (the sum in selection order is what JAX's w.sum takes; the set is the same, the order of seven positive
  // terms moves the last bit at most)
  for (int k = 0; k < TOPK; ++k) s += sc[k];
  s = fmaxf(s, 1.17549435e-38f);
  for (int k = 0; k < TOPK; ++k) {
    sel[p * TOPK + k] = chosen[k]; wsel[p * TOPK + k] = sc[k] / s;
    atomicAdd(&counts[chosen[k]], 1);
  }
}
// per expert: its segment's offset (padded to TM) and the expert of every tile; cursor zeroed
__global__ void scanK(const int* counts, int* offset, int* cursor, int* tileExpert, int* nTiles, int tm) {
  __shared__ int off[NE + 1];
  if (threadIdx.x == 0) {
    int o = 0;
    for (int e = 0; e < NE; ++e) { off[e] = o; o += (counts[e] + tm - 1) / tm * tm; }
    off[NE] = o; *nTiles = o / tm;
  }
  __syncthreads();
  int e = threadIdx.x;
  if (e < NE) {
    offset[e] = off[e]; cursor[e] = 0;
    for (int t = off[e] / tm; t < off[e + 1] / tm; ++t) tileExpert[t] = e;
  }
}
__global__ void assignK(const int* sel, const int* offset, int* cursor, int* slotPos, int* posSlot, size_t P) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * TOPK) return;
  int e = sel[t];
  if (e < 0) { posSlot[t] = -1; return; }
  int s = offset[e] + atomicAdd(&cursor[e], 1);
  slotPos[s] = (int)(t / TOPK);
  posSlot[t] = s;
}
// Y[slot, n] = sum_c A[row(slot), c] W_e[n, c]   (DUAL: silu(A W1_e^T) * (A W2_e^T))
// row(slot) = gather[slot] (or slot); a padding slot (gather -1) reads zeros. One TM x 64 tile a block.
__device__ __forceinline__ float wf(float v) { return v; }
__device__ __forceinline__ float wf(half v) { return __half2float(v); }
template <bool DUAL, class TW>
__global__ void __launch_bounds__(256) groupedK(const float* __restrict__ A, int lda, const int* __restrict__ gather,
                                                const TW* __restrict__ W1, const TW* __restrict__ W2, long long wStride,
                                                int N, int C, const int* __restrict__ tileExpert,
                                                const int* __restrict__ nTiles, float* __restrict__ Y) {
  const int tile = blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = blockIdx.y * 64;
  const TW* w1 = W1 + (long long)e * wStride;
  const TW* w2 = DUAL ? W2 + (long long)e * wStride : nullptr;
  __shared__ float As[16][TM + 1];
  __shared__ float B1[16][64 + 1];
  __shared__ float B2[DUAL ? 16 : 1][64 + 1];
  __shared__ int rows[TM];
  const int tid = threadIdx.x;
  if (tid < TM) { int s = tile * TM + tid; rows[tid] = gather ? gather[s] : s; }
  __syncthreads();
  const int tr = tid / 16, tc = tid % 16;   // 16 x 16 threads, 4 x 4 outputs each
  float acc1[4][4] = {}, acc2[4][4] = {};
  for (int k0 = 0; k0 < C; k0 += 16) {
    for (int q = tid; q < TM * 16; q += 256) {
      int r = q / 16, kk = q % 16; int row = rows[r];
      As[kk][r] = row < 0 ? 0.f : A[(size_t)row * lda + k0 + kk];
    }
    for (int q = tid; q < 64 * 16; q += 256) {
      int n = q / 16, kk = q % 16;
      bool in = n0 + n < N;
      B1[kk][n] = in ? wf(w1[(size_t)(n0 + n) * C + k0 + kk]) : 0.f;
      if (DUAL) B2[kk][n] = in ? wf(w2[(size_t)(n0 + n) * C + k0 + kk]) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      float a[4], b1[4], b2[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = As[kk][tr * 4 + i];
#pragma unroll
      for (int j = 0; j < 4; ++j) { b1[j] = B1[kk][tc * 4 + j]; if (DUAL) b2[j] = B2[kk][tc * 4 + j]; }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc1[i][j] += a[i] * b1[j]; if (DUAL) acc2[i][j] += a[i] * b2[j]; }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int n = n0 + tc * 4 + j;
      if (n >= N) continue;
      size_t s = (size_t)tile * TM + tr * 4 + i;
      float v = acc1[i][j];
      if (DUAL) v = v / (1.f + expf(-v)) * acc2[i][j];
      Y[s * N + n] = v;
    }
}
// groupedK on the tensor cores, the default path: the experts' f16 weights, A converted to f16 as it is staged,
// float32 accumulation (sm_70 and later). One TC_M x 64 tile a block (segments padded to TC_M), eight warps of
// 32 x 32, K in steps of 32 with the next step's loads issued before this step's products. DUAL's SwiGLU is applied
// in the accumulators (the two fragments share a layout). Needs C % 32 == 0 and N % 16 == 0
constexpr int TC_M = 128;
template <bool DUAL>
__global__ void __launch_bounds__(256) groupedHK(const float* __restrict__ A, int lda, const int* __restrict__ gather,
                                                 const half* __restrict__ W1, const half* __restrict__ W2, long long wStride,
                                                 int N, int C, const int* __restrict__ tileExpert,
                                                 const int* __restrict__ nTiles, float* __restrict__ Y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  const int tile = blockIdx.x;
  if (tile >= *nTiles) return;
  const int e = tileExpert[tile];
  const int n0 = blockIdx.y * 64;
  const half* w1 = W1 + (long long)e * wStride;
  const half* w2 = DUAL ? W2 + (long long)e * wStride : nullptr;
  constexpr int BK = 32, LK = BK + 8;
  __shared__ __align__(32) half As[TC_M * LK];
  __shared__ __align__(32) half B1[64 * LK];
  __shared__ __align__(32) half B2[DUAL ? 64 * LK : 16];
  __shared__ int rows[TC_M];
  const int tid = threadIdx.x, warp = tid >> 5;
  if (tid < TC_M) { int s = tile * TC_M + tid; rows[tid] = gather ? gather[s] : s; }
  __syncthreads();
  const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c1[2][2], c2[2][2];
  for (int i = 0; i < 2; ++i) for (int f = 0; f < 2; ++f) { wmma::fill_fragment(c1[i][f], 0.f); if (DUAL) wmma::fill_fragment(c2[i][f], 0.f); }
  // per thread: 4 float4 of A (rows tid/8 + 32 q, columns (tid%8)*4), 2 of 4 halves of each B (rows tid/8 + 32 q)
  const int lr = tid >> 3, lc = (tid & 7) * 4;
  float4 ra[4]; uint2 rb1[2], rb2[2];
  auto load = [&](int k0) {
    for (int q = 0; q < 4; ++q) {
      const int row = rows[lr + 32 * q];
      ra[q] = row < 0 ? make_float4(0.f, 0.f, 0.f, 0.f) : *reinterpret_cast<const float4*>(A + (size_t)row * lda + k0 + lc);
    }
    for (int q = 0; q < 2; ++q) {
      const int n = n0 + lr + 32 * q;
      rb1[q] = n < N ? *reinterpret_cast<const uint2*>(w1 + (size_t)n * C + k0 + lc) : make_uint2(0u, 0u);
      if (DUAL) rb2[q] = n < N ? *reinterpret_cast<const uint2*>(w2 + (size_t)n * C + k0 + lc) : make_uint2(0u, 0u);
    }
  };
  auto h4 = [](float4 v) {
    half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    uint2 u; u.x = *reinterpret_cast<uint32_t*>(&a); u.y = *reinterpret_cast<uint32_t*>(&b); return u;
  };
  load(0);
  for (int k0 = 0; k0 < C; k0 += BK) {
    __syncthreads();
    for (int q = 0; q < 4; ++q) *reinterpret_cast<uint2*>(As + (lr + 32 * q) * LK + lc) = h4(ra[q]);
    for (int q = 0; q < 2; ++q) {
      *reinterpret_cast<uint2*>(B1 + (lr + 32 * q) * LK + lc) = rb1[q];
      if (DUAL) *reinterpret_cast<uint2*>(B2 + (lr + 32 * q) * LK + lc) = rb2[q];
    }
    __syncthreads();
    if (k0 + BK < C) load(k0 + BK);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
      for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], As + (wm + 16 * i) * LK + kk, LK);
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
        wmma::load_matrix_sync(b, B1 + (wn + 16 * f) * LK + kk, LK);
        for (int i = 0; i < 2; ++i) wmma::mma_sync(c1[i][f], a[i], b, c1[i][f]);
        if (DUAL) {
          wmma::load_matrix_sync(b, B2 + (wn + 16 * f) * LK + kk, LK);
          for (int i = 0; i < 2; ++i) wmma::mma_sync(c2[i][f], a[i], b, c2[i][f]);
        }
      }
    }
  }
  for (int i = 0; i < 2; ++i)
    for (int f = 0; f < 2; ++f) {
      const int n = n0 + wn + 16 * f;
      if (n >= N) continue;
      if (DUAL) {
        for (int t = 0; t < c1[i][f].num_elements; ++t) { const float v = c1[i][f].x[t]; c1[i][f].x[t] = v / (1.f + expf(-v)) * c2[i][f].x[t]; }
      }
      wmma::store_matrix_sync(Y + ((size_t)tile * TC_M + wm + 16 * i) * N + n, c1[i][f], N, wmma::mem_row_major);
    }
#else
  __trap();
#endif
}
inline bool moeTensorCores(int C, int Hd) {
  static int cc = -1;
  if (cc < 0) { int dev = 0; CK(cudaGetDevice(&dev)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev)); cc = pr.major * 10 + pr.minor; }
  return cc >= 70 && C % 32 == 0 && Hd % 32 == 0;
}
// out[p, :] = (out[p, :] + sum_k w[p,k] Y[slot(p,k), :]) * valid[p]   (out holds the shared expert)
__global__ void combineK(float* out, const float* Y, const int* posSlot, const float* wsel, const float* valid, size_t P, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * (size_t)C) return;
  size_t p = t / C; int c = (int)(t % C);
  if (valid && valid[p] == 0.f) { out[t] = 0.f; return; }
  float acc = 0.f;
  for (int k = 0; k < TOPK; ++k) {
    int s = posSlot[p * TOPK + k];
    if (s >= 0) acc += wsel[p * TOPK + k] * Y[(size_t)s * C + c];
  }
  out[t] = out[t] + acc;
}

// a SwiGLU MoE (MoEExperts, act swiglu) on P positions of width C: out[P, C] = MoE(x); `ff` is the feed_forward
// layer (router/weight, routing_bias, global_routing_bias, gate_weight, value_weight, output_weight, shared_expert/*);
// groups[P] the routing group, valid[P] (nullable: all) the mask. x must be zero where invalid (the caller masks).
inline void moeSwiglu(const L& ff, const float* x, float* out, size_t P, int C, const int* groups, const float* valid) {
  if (!P) return;
  const int Hd = ff.dim("gate_weight", 1);
  const Wp w1 = ff("gate_weight"), w2 = ff("value_weight"), w3 = ff("output_weight");
  const bool half16 = !EXACT && w1.h;         // the default path: the experts' f16 weights
  const bool tc = half16 && moeTensorCores(C, Hd);
  const int tm = tc ? TC_M : TM;
  // pages: the routed slots' hidden and output rows bounded to ~0.75 GB
  const size_t perPos = (size_t)TOPK * (Hd + C) + NE + 4 * TOPK;
  const size_t page = std::max<size_t>(4096, std::min<size_t>(P, ((size_t)192 << 20) / perPos));
  const size_t maxSlots = page * TOPK + (size_t)NE * TC_M;
  float* logits = tmpf(page * NE);
  int* sel = tmp<int>(page * TOPK); float* wsel = tmpf(page * TOPK);
  int* posSlot = tmp<int>(page * TOPK); int* slotPos = tmp<int>(maxSlots);
  int* meta = tmp<int>(3 * NE + 1 + maxSlots / TM);   // (TM: the smaller tile, the more tiles)
  int *counts = meta, *offset = meta + NE, *cursor = meta + 2 * NE, *nTiles = meta + 3 * NE, *tileExpert = meta + 3 * NE + 1;
  float* Hb = tmpf(maxSlots * Hd); float* Yb = tmpf(maxSlots * C);
  float* sg = tmpf(page * Hd); float* sv = tmpf(page * Hd);
  const L se = ff.sub("shared_expert");
  for (size_t p0 = 0; p0 < P; p0 += page) {
    const size_t np = std::min(page, P - p0);
    const float* xp = x + p0 * C; float* op = out + p0 * C;
    gemmF32(xp, ff("router/weight"), logits, np, C, NE);
    zero(counts, NE * 4);
    routeK<<<blocks(np, 128), 128, 0, STREAM>>>(logits, groups + p0, valid ? valid + p0 : nullptr, ff("routing_bias"),
                                           ff("global_routing_bias"), sel, wsel, counts, np);
    scanK<<<1, NE, 0, STREAM>>>(counts, offset, cursor, tileExpert, nTiles, tm);
    CK(cudaMemsetAsync(slotPos, 0xff, maxSlots * 4, STREAM));
    assignK<<<blocks(np * TOPK), 256, 0, STREAM>>>(sel, offset, cursor, slotPos, posSlot, np);
    const unsigned tiles = (unsigned)((np * TOPK + (size_t)NE * tm) / tm);
    if (tc) {
      groupedHK<true><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1.h, w2.h, (long long)Hd * C, Hd, C,
                                                                       tileExpert, nTiles, Hb);
      groupedHK<false><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3.h, nullptr, (long long)C * Hd, C, Hd,
                                                                       tileExpert, nTiles, Yb);
    } else if (half16) {
      groupedK<true, half><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1.h, w2.h, (long long)Hd * C, Hd,
                                                                            C, tileExpert, nTiles, Hb);
      groupedK<false, half><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3.h, nullptr, (long long)C * Hd,
                                                                            C, Hd, tileExpert, nTiles, Yb);
    } else {
      groupedK<true, float><<<dim3(tiles, (Hd + 63) / 64), 256, 0, STREAM>>>(xp, C, slotPos, w1, w2, (long long)Hd * C, Hd, C,
                                                                             tileExpert, nTiles, Hb);
      groupedK<false, float><<<dim3(tiles, (C + 63) / 64), 256, 0, STREAM>>>(Hb, Hd, nullptr, w3, nullptr, (long long)C * Hd, C,
                                                                             Hd, tileExpert, nTiles, Yb);
    }
    // the shared expert into out
    gemm(xp, se("gate_projection/weight"), sg, np, C, Hd);
    gemm(xp, se("value_projection/weight"), sv, np, C, Hd);
    gate(sg, sg, sv, np * Hd, 1);
    gemm(sg, se("output_projection/weight"), op, np, Hd, C);
    combineK<<<blocks(np * C), 256, 0, STREAM>>>(op, Yb, posSlot, wsel, valid ? valid + p0 : nullptr, np, C);
  }
  fr(logits); fr(sel); fr(wsel); fr(posSlot); fr(slotPos); fr(meta); fr(Hb); fr(Yb); fr(sg); fr(sv);
}

// the atom-pair encoder's ReLU MoE (16->2->2->16 at the input embedding, 64->8->8->64 in the denoiser), one position a
// thread: out[p] = (shared(x) + sum w_k expert_k(x)) * valid; expert(x) = W3 relu(W2 relu(W1 x))
template <int C, int HD>
__global__ void moeReluK(const float* __restrict__ x, float* __restrict__ out, const int* __restrict__ groups,
                         const float* __restrict__ valid, size_t P, const float* __restrict__ Wr,
                         const float* __restrict__ rb, const float* __restrict__ gb, const float* __restrict__ W1,
                         const float* __restrict__ W2, const float* __restrict__ W3, const float* __restrict__ S1,
                         const float* __restrict__ S2, const float* __restrict__ S3) {
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P) return;
  float* o = out + p * C;
  if (valid[p] == 0.f) { for (int c = 0; c < C; ++c) o[c] = 0.f; return; }
  float xv[C];
  for (int c = 0; c < C; ++c) xv[c] = x[p * C + c];
  float sc[NE], key[NE];
  const float* rbg = rb + (size_t)groups[p] * NE;
  for (int e = 0; e < NE; ++e) {
    float a = 0.f;
    for (int c = 0; c < C; ++c) a += Wr[e * C + c] * xv[c];
    sc[e] = 1.f / (1.f + expf(-a));
    key[e] = (sc[e] + rbg[e]) + gb[e];
  }
  int chosen[TOPK]; unsigned long long taken = 0;
  for (int k = 0; k < TOPK; ++k) {
    int best = -1; float bv = 0.f;
    for (int e = 0; e < NE; ++e) if (!((taken >> e) & 1ull) && (best < 0 || key[e] > bv)) { best = e; bv = key[e]; }
    taken |= 1ull << best; chosen[k] = best;
  }
  // Precompute normalized chosen-expert weights so sc[NE] dies before expert().
  // Works around CUDA 13.0.48 cicc compute_100/120 stack-slot overlap (h1[8] aliasing sc[0..7]).
  float wc[TOPK], s = 0.f;
  for (int k = 0; k < TOPK; ++k) { wc[k] = sc[chosen[k]]; s += wc[k]; }
  s = fmaxf(s, 1.17549435e-38f);
  for (int k = 0; k < TOPK; ++k) wc[k] /= s;
  auto expert = [&](const float* w1, const float* w2, const float* w3, float* y) {
    float h1[HD], h2[HD];
    for (int i = 0; i < HD; ++i) { float a = 0.f; for (int c = 0; c < C; ++c) a += w1[i * C + c] * xv[c]; h1[i] = fmaxf(a, 0.f); }
    for (int i = 0; i < HD; ++i) { float a = 0.f; for (int j = 0; j < HD; ++j) a += w2[i * HD + j] * h1[j]; h2[i] = fmaxf(a, 0.f); }
    for (int c = 0; c < C; ++c) { float a = 0.f; for (int j = 0; j < HD; ++j) a += w3[c * HD + j] * h2[j]; y[c] = a; }
  };
  float acc[C], y[C];
  for (int c = 0; c < C; ++c) acc[c] = 0.f;
  for (int e = 0; e < NE; ++e) {          // (in expert order: the einsum's)
    if (!((taken >> e) & 1ull)) continue;
    float w = 0.f;
    for (int k = 0; k < TOPK; ++k) if (chosen[k] == e) w = wc[k];
    expert(W1 + (size_t)e * HD * C, W2 + (size_t)e * HD * HD, W3 + (size_t)e * C * HD, y);
    for (int c = 0; c < C; ++c) acc[c] += w * y[c];
  }
  expert(S1, S2, S3, y);
  for (int c = 0; c < C; ++c) o[c] = y[c] + acc[c];
}
inline void moeRelu(const L& ff, const float* x, float* out, size_t P, int C, const int* groups, const float* valid) {
  if (!P) return;
  const L se = ff.sub("shared_expert");
  auto run = [&](auto k) {
    k<<<blocks(P, 128), 128, 0, STREAM>>>(x, out, groups, valid, P, ff("router/weight"), ff("routing_bias"),
                                         ff("global_routing_bias"), ff("input_weight"), ff("intermediate_weight"),
                                         ff("output_weight"), se("input_projection/weight"),
                                         se("intermediate_projection/weight"), se("output_projection/weight"));
  };
  const int hd = ff.dim("input_weight", 1);
  if (C == 16 && hd == 2) run(moeReluK<16, 2>);
  else if (C == 64 && hd == 8) run(moeReluK<64, 8>);
  else { fprintf(stderr, "ofold: no atom-pair MoE kernel for %d -> %d\n", C, hd); lfExit(1); }
}

}  // namespace ofo
