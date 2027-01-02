// tri_jlm0.cuh - CuBeans-verified Strided JL-M0 (s=8, r=8) Exact Cumulative-Energy
// Dead-Channel Pruning for Triangle Multiplication (sm_80..sm_88, default OFF).
//
// Zero layer indices, zero human heuristics, zero token merging, zero host sync, CUDA-Graph safe.
// Uses deterministic Rademacher sign hash (zero HBM table read, bitwise deterministic).
// Runs BEFORE quantOut/quantIn on BOTH INT4 (trimul_mx_rhad64_i4) and INT8 (trimul_mx_rhad64):
//   - Dead channels skip quantOut + quantIn + triMx (only fast zero-store on P[c]).
//   - Safe because CenterNorm normalizes across all C=128 channels.
//   - Non-finite checking covers sampled rows/columns only; unsampled non-finites
//     in a pruned channel are not scanned by this strided sketch.
// Formal Bean specs: af3/src/bean/tri_jlm0_step1.bean, af3/src/bean/tri_jlm0_step2.bean.
#pragma once
#ifndef LF_TRI_JLM0
#define LF_TRI_JLM0 0
#endif
#ifndef LF_TRI_JLM0_EPS_MILLI
#define LF_TRI_JLM0_EPS_MILLI 50
#endif
#if LF_TRI_JLM0 != 0 && LF_TRI_JLM0 != 1
#error "LF_TRI_JLM0 must be 0 or 1"
#endif

#if (LF_TRI_JLM0 && (defined(LF_AF3_MAIN_TU) || defined(LF_TRI_JLM0_STANDALONE))) || defined(LF_TRI_JLM0_HOST_TEST)
#if defined(__CUDACC__)
#ifndef LF_TRI_JLM0_STANDALONE
#include "kshard.h"
#else
#define LF_OWN(n) 1
#endif
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace tri_jlm0 {

constexpr int STRIDE = 8;

#if defined(__CUDACC__)
__device__ __forceinline__ float radSign(int k, int r) {
  // Mix k and r jointly before a 32-bit avalanche so the (ms x 8) sign matrix
  // has full column rank 8 instead of factoring into row(k) * col(r).
  uint32_t h = (uint32_t)k * 0x9e3779b1u + (uint32_t)r * 0x85ebca77u;
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  h ^= (h >> 16);
  return (h & 0x80000000u) ? -0.35355339f : 0.35355339f; // +-1/sqrt(8)
}
#endif

inline bool mulOverflow(size_t a, size_t b, size_t& out) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return true;
  out = a * b;
  return false;
}

inline bool addOverflow(size_t a, size_t b, size_t& out) {
  if (b > std::numeric_limits<size_t>::max() - a) return true;
  out = a + b;
  return false;
}

inline size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }

inline bool align256Checked(size_t x, size_t& out) {
  if (x > std::numeric_limits<size_t>::max() - 255u) return false;
  out = (x + 255u) & ~size_t(255u);
  return true;
}

inline size_t scratchBytes(int np, int C) {
  if (np <= 0 || C <= 0 || C > 128) return 0u;
  const size_t npu = (size_t)np;
  const size_t cu = (size_t)C;
  size_t c8 = 0u, uElems = 0u, uRaw = 0u, uBytes = 0u;
  size_t eRaw = 0u, eBytes = 0u, nfRaw = 0u, nfBytes = 0u, deadBytes = 0u;
  // mulOverflow/addOverflow below are unreachable while C <= 128 bounds every product
  // below 2^42 on 64-bit size_t; kept as forward guards if C or np is widened.
  if (mulOverflow(cu, 8u, c8) || mulOverflow(c8, npu, uElems) ||
      mulOverflow(uElems, sizeof(float), uRaw) || !align256Checked(uRaw, uBytes) ||
      mulOverflow(cu, sizeof(float), eRaw) || !align256Checked(eRaw, eBytes) ||
      mulOverflow(cu, sizeof(unsigned), nfRaw) || !align256Checked(nfRaw, nfBytes) ||
      !align256Checked(cu * sizeof(uint8_t), deadBytes)) {
    return 0u;
  }
  size_t total = 0u;
  if (addOverflow(uBytes, eBytes, total) ||
      addOverflow(total, nfBytes, total) ||
      addOverflow(total, deadBytes, total)) {
    return 0u;
  }
  return total;
}

#if defined(__CUDACC__)

// Step 1 (outgoing): u[c, r, j] = sum_{ks} B[c, ks*8, j] * radSign(ks, r)
// 100% coalesced along j for A @ B^T.
__global__ void __launch_bounds__(256)
jlM0Step1OutK(const __nv_bfloat16* __restrict__ B, float* __restrict__ uOut,
              unsigned* __restrict__ nfOut, int np, int ms)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.y;
  const int j = (int)blockIdx.x * 256 + (int)threadIdx.x;
  if (j >= np) return;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* bc = B + (size_t)c * cs + j;
  float acc[8] = {};
  int nf = 0;
  for (int ks = 0; ks < ms; ++ks) {
    const float bv = __bfloat162float(bc[(size_t)(ks * STRIDE) * np]);
    if (!isfinite(bv)) nf = 1;
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = fmaf(bv, radSign(ks, r), acc[r]);
  }
  const size_t uBase = ((size_t)c * 8u) * (size_t)np + j;
  #pragma unroll
  for (int r = 0; r < 8; ++r) uOut[uBase + (size_t)r * np] = acc[r];
  if (nf) atomicExch(&nfOut[c], 1u);
}
#else
;
#endif

// Step 1 (incoming): u[c, r, j] = sum_{ks} A[c, j, ks*8] * radSign(ks, r)
// Samples the column axis of A to match B^T @ A. One warp per row j for
// stride-16B coalesced reads across consecutive ks.
__global__ void __launch_bounds__(256)
jlM0Step1InK(const __nv_bfloat16* __restrict__ A, float* __restrict__ uOut,
             unsigned* __restrict__ nfOut, int np, int ms)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j = (int)blockIdx.x * 8 + warp;
  if (j >= np) return;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* row = A + (size_t)c * cs + (size_t)j * np;
  float acc[8] = {};
  int nf = 0;
  for (int ks = lane; ks < ms; ks += 32) {
    const float av = __bfloat162float(row[ks * STRIDE]);
    if (!isfinite(av)) nf = 1;
    #pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = fmaf(av, radSign(ks, r), acc[r]);
  }
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    float v = acc[r];
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    acc[r] = v;
  }
  nf = __any_sync(0xffffffffu, nf);
  if (lane == 0) {
    const size_t uBase = ((size_t)c * 8u) * (size_t)np + j;
    #pragma unroll
    for (int r = 0; r < 8; ++r) uOut[uBase + (size_t)r * np] = acc[r];
    if (nf) atomicExch(&nfOut[c], 1u);
  }
}
#else
;
#endif

// Step 2 (outgoing): v[c, r, is] = sum_j A[c, is*8, j] * u[c, r, j] -> e[c] = sum v^2
__global__ void __launch_bounds__(256)
jlM0Step2OutK(const __nv_bfloat16* __restrict__ A, const float* __restrict__ uIn,
              float* __restrict__ eOut, unsigned* __restrict__ nfOut, int np, int ms)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.x;
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* ac = A + (size_t)c * cs;
  const float* uc = uIn + (size_t)c * 8u * (size_t)np;
  double eSum = 0.0;
  int nf = (tid == 0 && nfOut[c]) ? 1 : 0;
  for (int is = warp; is < ms; is += 8) {
    const __nv_bfloat16* row = ac + (size_t)(is * STRIDE) * np;
    float acc[8] = {};
    for (int j = lane; j < np; j += 32) {
      const float av = __bfloat162float(row[j]);
      if (!isfinite(av)) nf = 1;
      #pragma unroll
      for (int r = 0; r < 8; ++r) acc[r] = fmaf(av, uc[(size_t)r * np + j], acc[r]);
    }
    double rE = 0.0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      float v = acc[r];
      #pragma unroll
      for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (lane == 0) { if (!isfinite(v)) nf = 1; rE += (double)v * (double)v; }
    }
    if (lane == 0) eSum += rE;
  }
  __shared__ double smE[8];
  __shared__ int smNF[8];
  if (lane == 0) { smE[warp] = eSum; smNF[warp] = nf; }
  __syncthreads();
  if (tid == 0) {
    double tE = 0.0; int tNF = nfOut[c] ? 1 : 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { tE += smE[w]; tNF |= smNF[w]; }
    eOut[c] = (tNF || !isfinite(tE)) ? -1.0f : (float)tE;
    nfOut[c] = (unsigned)tNF;
  }
}
#else
;
#endif

// Step 2 (incoming): v[c, r, is] = sum_j A[c, j, is*8] * u[c, r, j] (broadcast u across threads!)
__global__ void __launch_bounds__(256)
jlM0Step2InK(const __nv_bfloat16* __restrict__ A, const float* __restrict__ uIn,
             float* __restrict__ eOut, unsigned* __restrict__ nfOut, int np, int ms)
#if LF_OWN(3)
{
  const int c = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const size_t cs = (size_t)np * (size_t)np;
  const __nv_bfloat16* ac = A + (size_t)c * cs;
  const float* uc = uIn + (size_t)c * 8u * (size_t)np;
  double eSum = 0.0;
  int nf = (tid == 0 && nfOut[c]) ? 1 : 0;
  for (int is = tid; is < ms; is += 256) {
    const int col = is * STRIDE;
    float acc[8] = {};
    for (int j = 0; j < np; ++j) {
      const float av = __bfloat162float(ac[(size_t)j * np + col]);
      if (!isfinite(av)) nf = 1;
      #pragma unroll
      for (int r = 0; r < 8; ++r) acc[r] = fmaf(av, uc[(size_t)r * np + j], acc[r]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (!isfinite(acc[r])) nf = 1;
      eSum += (double)acc[r] * (double)acc[r];
    }
  }
  __shared__ double smE[256];
  __shared__ int smNF[256];
  smE[tid] = eSum; smNF[tid] = nf;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) { smE[tid] += smE[tid + s]; smNF[tid] |= smNF[tid + s]; }
    __syncthreads();
  }
  if (tid == 0) {
    const double tE = smE[0];
    const int tNF = smNF[0] | (nfOut[c] ? 1 : 0);
    eOut[c] = (tNF || !isfinite(tE)) ? -1.0f : (float)tE;
    nfOut[c] = (unsigned)tNF;
  }
}
#else
;
#endif

// Step 3: Exact cumulative-energy marker <<<1, 128>>> (C <= 128).
// Also clears nfOut[tid] = 0 for the next call (zero per-call cudaMemsetAsync!).
__global__ void __launch_bounds__(128)
jlM0MarkCumK(const float* __restrict__ eIn, unsigned* __restrict__ nfInOut,
             uint8_t* __restrict__ deadOut, int C, float eps2)
#if LF_OWN(3)
{
  __shared__ float smE[128];
  __shared__ int smIdx[128];
  const int tid = (int)threadIdx.x;
  float ev = (tid < C) ? eIn[tid] : INFINITY;
  int bad = (tid < C) ? (nfInOut[tid] || !isfinite(ev) || ev < 0.f) : 0;
  if (tid < C) nfInOut[tid] = 0u;
  if (__syncthreads_or(bad)) {
    if (tid < C) deadOut[tid] = 0u;
    return;
  }
  smE[tid] = (tid < C) ? ev : INFINITY;
  smIdx[tid] = tid;
  __syncthreads();
  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const bool asc = ((tid & k) == 0);
        const float a = smE[tid], b = smE[ixj];
        if ((asc && a > b) || (!asc && a < b)) {
          smE[tid] = b; smE[ixj] = a;
          const int ia = smIdx[tid], ib = smIdx[ixj];
          smIdx[tid] = ib; smIdx[ixj] = ia;
        }
      }
      __syncthreads();
    }
  }
  if (tid == 0) {
    double tot = 0.0;
    for (int i = 0; i < C; ++i) tot += (double)smE[i];
    if (!(tot > 0.0) || !isfinite(tot)) {
      for (int i = 0; i < C; ++i) deadOut[i] = 0u;
      return;
    }
    const double cap = (double)eps2 * tot;
    double run = 0.0;
    for (int i = 0; i < C; ++i) {
      if (run + (double)smE[i] <= cap && i + 1 < C) {
        run += (double)smE[i];
        deadOut[smIdx[i]] = 1u;
      } else {
        deadOut[smIdx[i]] = 0u;
      }
    }
  }
}
#else
;
#endif
#endif  // defined(__CUDACC__)

// Returns pointer to dDead[C] inside ws (CUDA-Graph safe, zero host sync),
// or nullptr if declined without launching (callers treat nullptr as no dead-channel skip).
inline uint8_t* run(cudaStream_t stream, bool outgoing, int np, int C,
                    const __nv_bfloat16* a, const __nv_bfloat16* b,
                    unsigned char* ws) {
  if (C <= 0 || C > 128 || np <= 0 || !a || !b || !ws) return nullptr;
  if (scratchBytes(np, C) == 0u) return nullptr;
  const int ms = (np - 1) / STRIDE + 1;
  const unsigned gridOutX = (unsigned)((np - 1) / 256 + 1);
  const unsigned gridInX = (unsigned)((np - 1) / 8 + 1);
  size_t off = 0;
  float* dU     = reinterpret_cast<float*>(ws + off);    off += align256((size_t)C * 8u * (size_t)np * sizeof(float));
  float* dE     = reinterpret_cast<float*>(ws + off);    off += align256((size_t)C * sizeof(float));
  unsigned* dNF = reinterpret_cast<unsigned*>(ws + off); off += align256((size_t)C * sizeof(unsigned));
  uint8_t* dDead = reinterpret_cast<uint8_t*>(ws + off);
  const __nv_bfloat16* srcA = outgoing ? a : b;
  const __nv_bfloat16* srcB = outgoing ? b : a;
  const float eps = (float)LF_TRI_JLM0_EPS_MILLI * 0.001f;
#if defined(__CUDACC__)
  cudaMemsetAsync(dNF, 0, (size_t)C * sizeof(unsigned), stream);
  if (outgoing) {
    jlM0Step1OutK<<<dim3(gridOutX, (unsigned)C), 256, 0, stream>>>(srcB, dU, dNF, np, ms);
    jlM0Step2OutK<<<(unsigned)C, 256, 0, stream>>>(srcA, dU, dE, dNF, np, ms);
  } else {
    jlM0Step1InK<<<dim3(gridInX, (unsigned)C), 256, 0, stream>>>(srcB, dU, dNF, np, ms);
    jlM0Step2InK<<<(unsigned)C, 256, 0, stream>>>(srcA, dU, dE, dNF, np, ms);
  }
  jlM0MarkCumK<<<1, 128, 0, stream>>>(dE, dNF, dDead, C, eps * eps);
#elif defined(LF_TRI_JLM0_HOST_TEST)
  (void)stream; (void)srcA; (void)srcB; (void)eps;
  tri_jlm0_host_test_record(outgoing, np, C, ms, gridOutX, gridInX, dU, dE, dNF, dDead);
#else
  (void)stream; (void)srcA; (void)srcB; (void)dU; (void)dE; (void)dNF; (void)eps;
  (void)ms; (void)gridOutX; (void)gridInX;
#endif
  return dDead;
}

}  // namespace tri_jlm0
#endif  // LF_TRI_JLM0
