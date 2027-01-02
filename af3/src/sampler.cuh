// AF3's EDM sampler around the denoiser, and the PDB the fold writes.
// Transcribed from cpu/af3/diffusion/diffusion-sampler.js.
#pragma once
#include "kshard.h"
#include "confidence_output.cuh"
#include "../../cpp/featurise/run_flags.h"
#ifndef LF_SAMPLER_OPTIONS_ONLY
#include <charconv>
#include "matrixjson.cuh"
#include "diffusion.cuh"
#include "../../cpp/af3/src/rigid.cuh"
#include "rigidpolar.cuh"   // rigidAlignPolarK: the same alignment without the float64 per-atom sums and the serial Jacobi (Hopper)
#include "../../cpp/structure.h"   // (chainLabel: the job's chain ids)
#include "frames.cuh"
#include "../../cpp/featurise/constraints.h"   // (LF_BOLTZ2_FORCE, LF_PHYS_GUIDE)
#if LF_BOLTZ2_FORCE || LF_PHYS_GUIDE
#include "forceguide.cuh"   // the guidance step: boltz2's forced contacts, and the inter-chain bonds both models hold
#endif
#include <random>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include "sampler_shared.cuh"
__global__ void initialNoiseK(float* x, size_t n3, const uint64_t* seeds, float scale, size_t total)
#if LF_OWN_DIFF
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) x[i] = scale * gaussian(seeds[i / n3], 0, i % n3);
}
#else
;
#endif
// one block of 1024 a sample (256 left a 1044-token fold's 25k atoms at 85 us a step), a fixed
// reduction order so the centre is the same every run
__global__ void __launch_bounds__(1024) centroidK(const float* x, const float* mask, size_t atoms, float* c)
#if LF_OWN_DIFF
{
  __shared__ float s[4][32];
  const float* xs = x + (size_t)blockIdx.x * atoms * 3;         // one block a sample
  float a[4] = {0, 0, 0, 0};
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (mask[i]) { a[0] += xs[i * 3]; a[1] += xs[i * 3 + 1]; a[2] += xs[i * 3 + 2]; a[3] += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int k = 0; k < 4; ++k) {
    for (int o = 16; o; o >>= 1) a[k] += __shfl_xor_sync(~0u, a[k], o);
    if (lane == 0) s[k][warp] = a[k];
  }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    for (int k = 0; k < 4; ++k) {
      float v = lane < nw ? s[k][lane] : 0.f;
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      a[k] = v;
    }
    if (lane < 3) c[blockIdx.x * 3 + lane] = (lane == 0 ? a[0] : lane == 1 ? a[1] : a[2]) / (a[3] + 1e-6f);
  }
}
#else
;
#endif
__global__ void __launch_bounds__(1024) centroidAugmentNoiseK(float* __restrict__ x, float* __restrict__ noisy,
                                                              const float* __restrict__ mask, float* __restrict__ c,
                                                              const float* __restrict__ rot, const uint64_t* __restrict__ seeds,
                                                              uint32_t step, float injected, size_t atoms,
                                                              float* __restrict__ noisyKeep = nullptr,
                                                              const float* __restrict__ denoised = nullptr, float scale = 0.f)
#if LF_OWN_DIFF
{
  __shared__ float s[4][32];
  __shared__ float ck[3];
  size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  float* ns = noisy + k * atoms * 3;
  float* nk = noisyKeep ? noisyKeep + k * atoms * 3 : nullptr;
  // (denoised: the step before's Euler update first, x = noisy + scale (noisy - D), eulerK's expression - each thread writes
  // the atoms it reads again below, so no other thread's write is waited on; merge review R06)
  if (denoised) {
    const float* ds = denoised + k * atoms * 3;
    for (size_t i = threadIdx.x; i < atoms * 3; i += blockDim.x) xs[i] = ns[i] + scale * (ns[i] - ds[i]);
    __syncthreads();
  }
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (__ldg(mask + i)) { a0 += xs[i * 3]; a1 += xs[i * 3 + 1]; a2 += xs[i * 3 + 2]; a3 += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) {
      float cv = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
      c[k * 3 + lane] = cv;
      ck[lane] = cv;
    }
  }
  __syncthreads();
  const float* r = rot + k * 12;
  float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  float c0 = ck[0], c1 = ck[1], c2 = ck[2];
  uint64_t seed = __ldg(seeds + k);
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    bool live = __ldg(mask + i) != 0;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (live) {
      float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
      v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
      v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
      v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
    }
    xs[i * 3]     = v0;
    xs[i * 3 + 1] = v1;
    xs[i * 3 + 2] = v2;
    float nv0 = v0 + injected * gaussian(seed, step, i * 3);
    float nv1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
    float nv2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
    ns[i * 3]     = nv0;
    ns[i * 3 + 1] = nv1;
    ns[i * 3 + 2] = nv2;
    if (nk) { nk[i * 3] = nv0; nk[i * 3 + 1] = nv1; nk[i * 3 + 2] = nv2; }
  }
}
#else
;
#endif
// The same step as two launches, for a sample of many atoms (the kernel above is ONE block a sample: 8,000 atoms' Gaussians on 1,024
// threads): the centroid by that block's reduction (the same sums in the same order: the same bits), then the augmentation and the
// noise an atom a thread over as many blocks as the atoms ask for.
__global__ void __launch_bounds__(1024) centroidStepK(const float* __restrict__ x, const float* __restrict__ mask, float* __restrict__ c, size_t atoms)
#if LF_OWN_DIFF
{
  __shared__ float s[4][32];
  size_t k = blockIdx.x;
  const float* xs = x + k * atoms * 3;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (__ldg(mask + i)) { a0 += xs[i * 3]; a1 += xs[i * 3 + 1]; a2 += xs[i * 3 + 2]; a3 += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) {
      float cv = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
      c[k * 3 + lane] = cv;
    }
  }
}
#else
;
#endif
__global__ void __launch_bounds__(256) augmentNoiseK(float* __restrict__ x, float* __restrict__ noisy, const float* __restrict__ mask,
                                                     const float* __restrict__ c, const float* __restrict__ rot,
                                                     const uint64_t* __restrict__ seeds, uint32_t step, float injected, size_t atoms,
                                                     float* __restrict__ noisyKeep = nullptr)
#if LF_OWN_DIFF
{
  const size_t k = blockIdx.y;
  float* xs = x + k * atoms * 3;
  float* ns = noisy + k * atoms * 3;
  float* nk = noisyKeep ? noisyKeep + k * atoms * 3 : nullptr;
  const float* r = rot + k * 12;
  float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  float c0 = __ldg(c + k * 3), c1 = __ldg(c + k * 3 + 1), c2 = __ldg(c + k * 3 + 2);
  uint64_t seed = __ldg(seeds + k);
  {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= atoms) return;
    bool live = __ldg(mask + i) != 0;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (live) {
      float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
      v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
      v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
      v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
    }
    xs[i * 3]     = v0;
    xs[i * 3 + 1] = v1;
    xs[i * 3 + 2] = v2;
    float nv0 = v0 + injected * gaussian(seed, step, i * 3);
    float nv1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
    float nv2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
    ns[i * 3]     = nv0;
    ns[i * 3 + 1] = nv1;
    ns[i * 3 + 2] = nv2;
    if (nk) { nk[i * 3] = nv0; nk[i * 3 + 1] = nv1; nk[i * 3 + 2] = nv2; }
  }
}
#else
;
#endif
inline void centroidAugmentNoise(float* x, float* noisy, const float* mask, float* c, const float* rot, const uint64_t* seeds,
                                 int ns, uint32_t step, float injected, size_t atoms, float* noisyKeep = nullptr) {
  // (a GH200, the diffusion's 200 steps: 211.6 -> 210.7 ms at 256 tokens / ~2,000 atoms, 285.4 -> 281.5 at 512, 439.5 -> 431.7 at
  // 1,024 / ~8,000 atoms; the structures the same to the bit)
  if (atoms >= 1536) {
    centroidStepK<<<ns, 1024, 0, STREAM>>>(x, mask, c, atoms);
    augmentNoiseK<<<dim3((unsigned)((atoms + 255) / 256), ns), 256, 0, STREAM>>>(x, noisy, mask, c, rot, seeds, step, injected, atoms, noisyKeep);
  } else centroidAugmentNoiseK<<<ns, 1024, 0, STREAM>>>(x, noisy, mask, c, rot, seeds, step, injected, atoms, noisyKeep);
}
__global__ void eulerK(float* x, const float* noisy, const float* denoised, float scale, size_t n3)
#if LF_OWN_DIFF
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] = noisy[i] + scale * (noisy[i] - denoised[i]);
}
#else
;
#endif
#ifndef LF_DIFF_LOW16_LOOP
#define LF_DIFF_LOW16_LOOP 0
#endif
#ifndef LF_B2_REALIGN_GRAPH
#define LF_B2_REALIGN_GRAPH 1
#endif
#if LF_B2_REALIGN_GRAPH != 0 && LF_B2_REALIGN_GRAPH != 1
#error "LF_B2_REALIGN_GRAPH must be 0 or 1"
#endif
struct StepScalar { float injected; float coef; };
// Fused Euler update + next-step centroid (identical summation order to centroidStepK: bit-exact, OPUS 3da1d31).
// With WITH_COND, the last block increments dStepIdx and updates the CUDA conditional while handle.
template <bool WITH_COND>
__global__ void __launch_bounds__(1024)
eulerCentroidStepK(float* __restrict__ x, const float* __restrict__ noisy, const float* __restrict__ denoised,
                   const float* __restrict__ mask, float* __restrict__ c, const StepScalar* __restrict__ stepTab,
                   int* __restrict__ dStepIdx, int* __restrict__ dDone, int steps, size_t atoms, float fixedCoef,
#if CUDART_VERSION >= 12040
                   cudaGraphConditionalHandle condH
#else
                   unsigned long long condH
#endif
)
#if LF_OWN_DIFF
{
  __shared__ float s[4][32];
  const int sIdx = WITH_COND ? *dStepIdx : 0;
  const float scale = WITH_COND ? stepTab[sIdx].coef : fixedCoef;
  const size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  const float* ns = noisy + k * atoms * 3;
  const float* ds = denoised + k * atoms * 3;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    const float n0 = ns[i * 3], n1 = ns[i * 3 + 1], n2 = ns[i * 3 + 2];
    const float x0 = n0 + scale * (n0 - ds[i * 3]);
    const float x1 = n1 + scale * (n1 - ds[i * 3 + 1]);
    const float x2 = n2 + scale * (n2 - ds[i * 3 + 2]);
    xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
    if (__ldg(mask + i)) { a0 += x0; a1 += x1; a2 += x2; a3 += 1.f; }
  }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) c[k * 3 + lane] = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
  }
  if constexpr (WITH_COND) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      if (atomicAdd(dDone, 1) == (int)gridDim.x - 1) {
        *dDone = 0;
        const int next = sIdx + 1;
        *dStepIdx = next;
#if CUDART_VERSION >= 12040
        cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
      }
    }
  }
}
#else
;
#endif
// Multi-CTA-per-sample PDL kernel fusing maskLnProject3K + convertK + denoiseOutK + eulerCentroidStepK (AF3_DIFF_BND=1):
// 128 dense atom slots/CTA, 256 threads (8 warps):
//   - Pre-PDL: loads step-invariant lnScale/lnOffset/Wp + compacts active (q2tMask!=0) slots in SMEM (~42/128 active).
//   - Post-PDL: 8 warps process ONLY active slots (~5 iters/warp, 128B coalesced float4 loads of act) -> sU[128][3],
//     then warps 0..3 execute Euler update + centroid at 1 thread/slot (0 loops), followed by warp-parallel __ldcg reduction.
template <bool BRIDGE = false>
__global__ void __launch_bounds__(256, 4)
eulerMaskLnStepK(float* __restrict__ x, const float* __restrict__ noisy,
                 const float* __restrict__ act, const float* __restrict__ qMask,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const float* __restrict__ Wp,
                 const int* __restrict__ q2tIdx, const float* __restrict__ q2tMask,
                 const float* __restrict__ predMask, const float* __restrict__ cMask,
                 float* __restrict__ c, float4* __restrict__ partial,
                 const float* __restrict__ noiseParams, const StepScalar* __restrict__ stepTab,
                 int* __restrict__ dStepIdx, int* __restrict__ dDone, int* __restrict__ dDoneSample,
                 int steps, size_t atoms, size_t q1,
#if CUDART_VERSION >= 12040
                 cudaGraphConditionalHandle condH
#else
                 unsigned long long condH
#endif
)
#if LF_OWN_DIFF
{
  __shared__ uint8_t sActSlot[128];
  __shared__ int sActQi[128];
  __shared__ float sU[128][3];
  __shared__ int sWarpCnt[4];
  __shared__ int sNAct;
  __shared__ float sRed[4][4];
  __shared__ int sIsLast;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c0 = lane * 4;
  const float sc0 = __ldg(lnScale + c0),     sc1 = __ldg(lnScale + c0 + 1),
              sc2 = __ldg(lnScale + c0 + 2), sc3 = __ldg(lnScale + c0 + 3);
  const float of0 = lnOffset ? __ldg(lnOffset + c0)     : 0.f,
              of1 = lnOffset ? __ldg(lnOffset + c0 + 1) : 0.f,
              of2 = lnOffset ? __ldg(lnOffset + c0 + 2) : 0.f,
              of3 = lnOffset ? __ldg(lnOffset + c0 + 3) : 0.f;
  float wp0[4], wp1[4], wp2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int ch = c0 + j;
    wp0[j] = __ldg(Wp + ch * 3);
    wp1[j] = __ldg(Wp + ch * 3 + 1);
    wp2[j] = __ldg(Wp + ch * 3 + 2);
  }
  const int sIdx = BRIDGE ? dStepIdx[2] : *dStepIdx;
  const float scale = stepTab[sIdx].coef;
  float skip, outS, inS;
  scalings(noiseParams, skip, outS, inS);
  (void)inS;
  const unsigned b = blockIdx.x, k = blockIdx.y;
  const size_t aBeg = (size_t)b * 128;
  const int nSlots = aBeg < atoms ? (int)(aBeg + 128 <= atoms ? 128 : (atoms - aBeg)) : 0;

  // Compact active (q2tMask != 0) slots among this CTA's 128 dense slots BEFORE PDL_WAIT() (step-invariant!).
  bool actSlot = false;
  int myQi = 0;
  unsigned bm = 0u;
  if (warp < 4) {
    sU[tid][0] = 0.f; sU[tid][1] = 0.f; sU[tid][2] = 0.f;
    if (tid < nSlots) {
      const size_t idxSlot = aBeg + (size_t)tid;
      if (__ldg(q2tMask + idxSlot) != 0.f) {
        actSlot = true;
        myQi = __ldg(q2tIdx + idxSlot);
      }
    }
    bm = __ballot_sync(0xffffffffu, actSlot);
    if (lane == 0) sWarpCnt[warp] = __popc(bm);
  }
  __syncthreads();
  if (warp < 4 && actSlot) {
    int base = 0;
#pragma unroll
    for (int pw = 0; pw < 4; ++pw) if (pw < warp) base += sWarpCnt[pw];
    const int pos = base + __popc(bm & ((1u << lane) - 1u));
    sActSlot[pos] = (uint8_t)tid;
    sActQi[pos] = myQi;
  }
  if (tid == 0) sNAct = sWarpCnt[0] + sWarpCnt[1] + sWarpCnt[2] + sWarpCnt[3];
  __syncthreads();

  float* xs = x + (size_t)k * atoms * 3;
  const float* nsPtr = noisy + (size_t)k * atoms * 3;
  const float* actS = act + (size_t)k * q1 * 128;

  PDL_WAIT();

  const int nAct = sNAct;
  for (int a = warp; a < nAct; a += 8) {
    const int qi = sActQi[a];
    const float qm = __ldg(qMask + qi);
    float4 xv = __ldg(reinterpret_cast<const float4*>(actS + (size_t)qi * 128) + lane);
    xv.x *= qm; xv.y *= qm; xv.z *= qm; xv.w *= qm;
    float s = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.f / 128.f);
    const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
    float v = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const float inv = rsqrtf(v * (1.f / 128.f) + 1e-5f);
    const float l0 = fmaf(d0 * inv, sc0, of0);
    const float l1 = fmaf(d1 * inv, sc1, of1);
    const float l2 = fmaf(d2 * inv, sc2, of2);
    const float l3 = fmaf(d3 * inv, sc3, of3);
    float u0 = fmaf(l0, wp0[0], fmaf(l1, wp0[1], fmaf(l2, wp0[2], l3 * wp0[3])));
    float u1 = fmaf(l0, wp1[0], fmaf(l1, wp1[1], fmaf(l2, wp1[2], l3 * wp1[3])));
    float u2 = fmaf(l0, wp2[0], fmaf(l1, wp2[1], fmaf(l2, wp2[2], l3 * wp2[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      u0 += __shfl_xor_sync(0xffffffffu, u0, o);
      u1 += __shfl_xor_sync(0xffffffffu, u1, o);
      u2 += __shfl_xor_sync(0xffffffffu, u2, o);
    }
    if (lane == 0) {
      const int sl = (int)sActSlot[a];
      sU[sl][0] = u0; sU[sl][1] = u1; sU[sl][2] = u2;
    }
  }
  __syncthreads();

  if (warp < 4) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (tid < nSlots) {
      const size_t i = aBeg + (size_t)tid;
      const float u0 = sU[tid][0], u1 = sU[tid][1], u2 = sU[tid][2];
      const float am = __ldg(predMask + i);
      const float n0 = __ldg(nsPtr + i * 3), n1 = __ldg(nsPtr + i * 3 + 1), n2 = __ldg(nsPtr + i * 3 + 2);
      const float d0 = (skip * n0 + outS * u0) * am;
      const float d1 = (skip * n1 + outS * u1) * am;
      const float d2 = (skip * n2 + outS * u2) * am;
      const float x0 = n0 + scale * (n0 - d0);
      const float x1 = n1 + scale * (n1 - d1);
      const float x2 = n2 + scale * (n2 - d2);
      xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
      if (__ldg(cMask + i) != 0.f) { a0 = x0; a1 = x1; a2 = x2; a3 = 1.f; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, o);
      a1 += __shfl_xor_sync(0xffffffffu, a1, o);
      a2 += __shfl_xor_sync(0xffffffffu, a2, o);
      a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
    if (lane == 0) { sRed[warp][0] = a0; sRed[warp][1] = a1; sRed[warp][2] = a2; sRed[warp][3] = a3; }
  }
  __syncthreads();
  if (tid == 0) {
    const float p0 = sRed[0][0] + sRed[1][0] + sRed[2][0] + sRed[3][0];
    const float p1 = sRed[0][1] + sRed[1][1] + sRed[2][1] + sRed[3][1];
    const float p2 = sRed[0][2] + sRed[1][2] + sRed[2][2] + sRed[3][2];
    const float p3 = sRed[0][3] + sRed[1][3] + sRed[2][3] + sRed[3][3];
    partial[(size_t)k * gridDim.x + b] = make_float4(p0, p1, p2, p3);
    if constexpr (BRIDGE) {
      if (b == 0 && k == 0) {
        const int next = sIdx + 1;
        dStepIdx[0] = next;
        dStepIdx[3] = 1;
#if CUDART_VERSION >= 12040
        cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
      }
    } else {
      __threadfence();
      sIsLast = (atomicAdd(dDoneSample + k, 1) == (int)gridDim.x - 1) ? 1 : 0;
    }
  }
  if constexpr (!BRIDGE) {
    __syncthreads();
    if (sIsLast && warp == 0) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (unsigned j = (unsigned)lane; j < gridDim.x; j += 32u) {
        const float4 pv = __ldcg(partial + (size_t)k * gridDim.x + j);
        s0 += pv.x; s1 += pv.y; s2 += pv.z; s3 += pv.w;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        s3 += __shfl_xor_sync(0xffffffffu, s3, o);
      }
      if (lane == 0) {
        dDoneSample[k] = 0;
        const float invC = 1.f / (s3 + 1e-6f);
        c[k * 3] = s0 * invC; c[k * 3 + 1] = s1 * invC; c[k * 3 + 2] = s2 * invC;
        if (atomicAdd(dDone, 1) == (int)gridDim.y - 1) {
          *dDone = 0;
          const int next = sIdx + 1;
          *dStepIdx = next;
#if CUDART_VERSION >= 12040
          cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
        }
      }
    }
  }
}
#else
;
#endif

#if LF_ORBIT_DEC90
// Final decoder block already projected each query row to 3 position deltas (stride 4 float4).
// Keep the exact 128 dense slots, four centroid warps, and step bridge of eulerMaskLnStepK<true>.
template <int STRIDE>
__global__ void __launch_bounds__(128, 4)
orbitEulerK(float* __restrict__ x, const float* __restrict__ noisy,
            const float* __restrict__ upd, const int* __restrict__ q2tIdx, const float* __restrict__ q2tMask,
            const float* __restrict__ predMask, const float* __restrict__ cMask,
            float4* __restrict__ partial, const float* __restrict__ noiseParams, const StepScalar* __restrict__ stepTab,
            int* __restrict__ dStepIdx, int steps, size_t atoms, size_t q1,
#if CUDART_VERSION >= 12040
            cudaGraphConditionalHandle condH
#else
            unsigned long long condH
#endif
)
#if LF_OWN_DIFF
{
  static_assert(STRIDE == 4, "orbitEulerK update stride");
  __shared__ float sRed[4][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int sIdx = dStepIdx[2];
  const float scale = stepTab[sIdx].coef;
  float skip, outS, inS;
  scalings(noiseParams, skip, outS, inS);
  (void)inS;
  const unsigned b = blockIdx.x, k = blockIdx.y;
  const size_t i = (size_t)b * 128 + (size_t)tid;
  const bool valid = i < atoms;
  const bool active = valid && __ldg(q2tMask + i) != 0.f;
  const size_t qi = active ? (size_t)__ldg(q2tIdx + i) : 0;
  const float am = valid ? __ldg(predMask + i) : 0.f;
  const bool center = valid && __ldg(cMask + i) != 0.f;
  float* xs = x + (size_t)k * atoms * 3;
  const float* nsPtr = noisy + (size_t)k * atoms * 3;

  PDL_WAIT();

  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  if (valid) {
    float u0 = 0.f, u1 = 0.f, u2 = 0.f;
    if (active) {
      const size_t row = (size_t)k * q1 + qi;
      const float4 v = __ldg(reinterpret_cast<const float4*>(upd) + row);
      u0 = v.x; u1 = v.y; u2 = v.z;
    }
    const float n0 = __ldg(nsPtr + i * 3), n1 = __ldg(nsPtr + i * 3 + 1), n2 = __ldg(nsPtr + i * 3 + 2);
    const float d0 = (skip * n0 + outS * u0) * am;
    const float d1 = (skip * n1 + outS * u1) * am;
    const float d2 = (skip * n2 + outS * u2) * am;
    const float x0 = n0 + scale * (n0 - d0);
    const float x1 = n1 + scale * (n1 - d1);
    const float x2 = n2 + scale * (n2 - d2);
    xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
    if (center) { a0 = x0; a1 = x1; a2 = x2; a3 = 1.f; }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(0xffffffffu, a0, o);
    a1 += __shfl_xor_sync(0xffffffffu, a1, o);
    a2 += __shfl_xor_sync(0xffffffffu, a2, o);
    a3 += __shfl_xor_sync(0xffffffffu, a3, o);
  }
  if (lane == 0) { sRed[warp][0] = a0; sRed[warp][1] = a1; sRed[warp][2] = a2; sRed[warp][3] = a3; }
  __syncthreads();
  if (tid == 0) {
    const float p0 = sRed[0][0] + sRed[1][0] + sRed[2][0] + sRed[3][0];
    const float p1 = sRed[0][1] + sRed[1][1] + sRed[2][1] + sRed[3][1];
    const float p2 = sRed[0][2] + sRed[1][2] + sRed[2][2] + sRed[3][2];
    const float p3 = sRed[0][3] + sRed[1][3] + sRed[2][3] + sRed[3][3];
    partial[(size_t)k * gridDim.x + b] = make_float4(p0, p1, p2, p3);
    if (b == 0 && k == 0) {
      const int next = sIdx + 1;
      dStepIdx[0] = next;
      dStepIdx[3] = 1;
#if CUDART_VERSION >= 12040
      cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
    }
  }
}
#else
;
#endif
#endif

// Single-CTA-per-sample fused convertK + denoiseOutK + eulerCentroidStepK (AF3_STEP_FUSE=1):
// replaces 3 serial kernels (convertK + denoiseOutK + eulerCentroidStepK) with ns CTAs x 1024 threads,
// eliminating dec.out & dn.out round-trips while keeping exact bit-identical centroid reduction order.
__global__ void __launch_bounds__(1024)
eulerConvertDenoiseStepK(float* __restrict__ x, const float* __restrict__ noisy,
                         const float* __restrict__ decUpd, const int* __restrict__ q2tIdx, const float* __restrict__ q2tMask,
                         const float* __restrict__ predMask, const float* __restrict__ cMask,
                         float* __restrict__ c,
                         const float* __restrict__ noiseParams, const StepScalar* __restrict__ stepTab,
                         int* __restrict__ dStepIdx, int* __restrict__ dDone,
                         int steps, size_t atoms, size_t q1,
#if CUDART_VERSION >= 12040
                         cudaGraphConditionalHandle condH
#else
                         unsigned long long condH
#endif
)
#if LF_OWN_DIFF
{
  __shared__ float s[4][32];
  const int sIdx = *dStepIdx;
  const float scale = stepTab[sIdx].coef;
  float skip, outS, inS;
  scalings(noiseParams, skip, outS, inS);
  (void)inS;
  const size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  const float* nsPtr = noisy + k * atoms * 3;
  const float* updBase = decUpd + k * q1 * 3;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    float u0 = 0.f, u1 = 0.f, u2 = 0.f;
    if (__ldg(q2tMask + i) != 0.f) {
      const size_t qi = (size_t)__ldg(q2tIdx + i) * 3;
      u0 = __ldg(updBase + qi);
      u1 = __ldg(updBase + qi + 1);
      u2 = __ldg(updBase + qi + 2);
    }
    const float am = __ldg(predMask + i);
    const float n0 = __ldg(nsPtr + i * 3), n1 = __ldg(nsPtr + i * 3 + 1), n2 = __ldg(nsPtr + i * 3 + 2);
    const float d0 = (skip * n0 + outS * u0) * am;
    const float d1 = (skip * n1 + outS * u1) * am;
    const float d2 = (skip * n2 + outS * u2) * am;
    const float x0 = n0 + scale * (n0 - d0);
    const float x1 = n1 + scale * (n1 - d1);
    const float x2 = n2 + scale * (n2 - d2);
    xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
    if (__ldg(cMask + i)) { a0 += x0; a1 += x1; a2 += x2; a3 += 1.f; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    const int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) c[k * 3 + lane] = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(dDone, 1) == (int)gridDim.x - 1) {
      *dDone = 0;
      const int next = sIdx + 1;
      *dStepIdx = next;
#if CUDART_VERSION >= 12040
      cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
    }
  }
}
#else
;
#endif
// Fused augmentNoiseK + stepPreCopyK (+ optional scalePositionsK) reading the current step index from device memory.
__global__ void __launch_bounds__(256)
augmentAndPreCopyStepK(const float* __restrict__ x, float* __restrict__ noisy, const float* __restrict__ mask,
                       const float* __restrict__ c, const float* __restrict__ rotBase,
                       const uint64_t* __restrict__ seeds, const StepScalar* __restrict__ stepTab,
                       int* __restrict__ dStepIdx, int ns, size_t atoms,
                       unsigned augPerSample, unsigned augBlocks,
                       float* __restrict__ dstNoise, const float* __restrict__ srcLevels,
                       float4* __restrict__ dstSingle, const float4* __restrict__ preSingleBase, size_t nSingle4,
                       float4* __restrict__ dstSnProj, const float4* __restrict__ preSnProjBase, size_t nSnProj4,
                       unsigned long long stepOffN, unsigned long long stepOffR,
                       float* __restrict__ scaled = nullptr, const float* __restrict__ predMask = nullptr,
                       const float4* __restrict__ partial = nullptr, unsigned ctasPerSample = 0, int preSlot = -1)
#if LF_OWN_DIFF
{
  PDL_WAIT();   // (in a body of several steps this kernel follows the step before's last kernel, which writes the step index)
  const int s = dStepIdx[0];
  if (partial && blockIdx.x == 0 && threadIdx.x == 0) dStepIdx[2] = s;
  PDL_TRIGGER();
  if (blockIdx.x >= augBlocks) {
    const size_t t = (size_t)(blockIdx.x - augBlocks) * blockDim.x + threadIdx.x;
    if (t == 0 && srcLevels) *dstNoise = srcLevels[s];
    // (preSlot >= 0: the conditioning products are a window the body refilled - this step's slot in it, not its level)
    if (t == 0) { const unsigned long long g = preSlot >= 0 ? preSlot : s; LF_DT_OFF[0] = g * stepOffN; LF_DT_OFF[1] = g * stepOffR; }
    if (t < nSingle4) dstSingle[t] = preSingleBase[(size_t)s * nSingle4 + t];
    if (t < nSnProj4) dstSnProj[t] = preSnProjBase[(size_t)s * nSnProj4 + t];
    return;
  }
  const size_t k = blockIdx.x / augPerSample;
  const size_t i = (size_t)(blockIdx.x - k * augPerSample) * blockDim.x + threadIdx.x;
  __shared__ float sC[3];
  if (partial && dStepIdx[3]) {
    if (threadIdx.x < 32) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (unsigned j = threadIdx.x; j < ctasPerSample; j += 32u) {
        const float4 pv = __ldg(partial + (size_t)k * ctasPerSample + j);
        s0 += pv.x; s1 += pv.y; s2 += pv.z; s3 += pv.w;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        s3 += __shfl_xor_sync(0xffffffffu, s3, o);
      }
      if (threadIdx.x == 0) {
        const float invC = 1.f / (s3 + 1e-6f);
        sC[0] = s0 * invC; sC[1] = s1 * invC; sC[2] = s2 * invC;
      }
    }
  } else if (threadIdx.x == 0) {
    sC[0] = __ldg(c + k * 3); sC[1] = __ldg(c + k * 3 + 1); sC[2] = __ldg(c + k * 3 + 2);
  }
  __syncthreads();
  if (i >= atoms) return;
  const float* xs = x + k * atoms * 3;
  float* nsPtr = noisy + k * atoms * 3;
  const float* r = rotBase + ((size_t)s * ns + k) * 12;
  const float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  const float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  const float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  const float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  const float c0 = sC[0], c1 = sC[1], c2 = sC[2];
  const uint64_t seed = __ldg(seeds + k);
  const float injected = stepTab[s].injected;
  const uint32_t step = (uint32_t)(s + 1);
  const bool live = __ldg(mask + i) != 0;
  float v0 = 0.f, v1 = 0.f, v2 = 0.f;
  if (live) {
    const float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
    v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
    v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
    v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
  }
  const float n0 = v0 + injected * gaussian(seed, step, i * 3);
  const float n1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
  const float n2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
  nsPtr[i * 3]     = n0;
  nsPtr[i * 3 + 1] = n1;
  nsPtr[i * 3 + 2] = n2;
  if (scaled) {
    const float sv = srcLevels[s], inS = rsqrtf(sv * sv + 256.f);
    const float am = __ldg(predMask + i);
    float* scPtr = scaled + k * atoms * 3;
    scPtr[i * 3]     = n0 * am * inS;
    scPtr[i * 3 + 1] = n1 * am * inS;
    scPtr[i * 3 + 2] = n2 * am * inS;
  }
}
#else
;
#endif
// the multistep update: the previous prediction moved into this step's frame (the rotation and shift augmentNoiseK
// gave x, about x's centroid), extrapolated with this one, x' = noisy + scale (noisy - D) for
// D = (1 + w) d - w previous; then this prediction kept as the next step's previous
__global__ void multistepK(float* x, const float* noisy, const float* denoised, float* previous, const float* mask,
                           const float* c, const float* rot, float scale, float w, size_t atoms, size_t total)
#if LF_OWN_DIFF
{
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  size_t k = a / atoms; const float* r = rot + k * 12; const float* ck = c + k * 3;
  float p[3] = {previous[a * 3] - ck[0], previous[a * 3 + 1] - ck[1], previous[a * 3 + 2] - ck[2]};
  bool live = mask[a % atoms] != 0;
  for (int d = 0; d < 3; ++d) {
    float moved = live ? p[0] * r[d] + p[1] * r[3 + d] + p[2] * r[6 + d] + r[9 + d] : 0.f;
    float now = denoised[a * 3 + d], blend = (1 + w) * now - w * moved;
    x[a * 3 + d] = noisy[a * 3 + d] + scale * (noisy[a * 3 + d] - blend);
    previous[a * 3 + d] = now;
  }
}
#else
;
#endif
// x' = noisy + dt g1 (g1 = (noisy - D1) / tHat, kept), and the second call's input is x'
__global__ void chaiEulerK(float* x, float* g1, const float* noisy, const float* d1, float tHat, float dt, size_t n3)
#if LF_OWN_DIFF
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n3) return;
  float g = (noisy[i] - d1[i]) / tHat;
  g1[i] = g; x[i] = noisy[i] + dt * g;
}
#else
;
#endif
// x += dt ((x - D2) / level + g1) / 2 - the averaged correction ADDED to the Euler-updated point
__global__ void chaiCorrectK(float* x, const float* d2, const float* g1, float level, float dt, size_t n3)
#if LF_OWN_DIFF
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] += dt * ((x[i] - d2[i]) / level + g1[i]) * 0.5f;
}
#else
;
#endif
// the exponential Heun step (chai-1's --chai-second-order on its default update): x' = noisy + (r - 1) (noisy - D1) - a point
// at the step's own level, where the second call evaluates it (S 1, as chai-lab's first stage is plain Euler) - D1 kept, and
// after the second call x = noisy + c (noisy - (D1 + D2) / 2), c = r^S - 1: with D2 = D1 the one-call exponential step
__global__ void expHeun1K(float* x, float* keep, const float* noisy, const float* d1, float c, size_t n3)
#if LF_OWN_DIFF
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n3) return;
  keep[i] = d1[i]; x[i] = noisy[i] + c * (noisy[i] - d1[i]);
}
#else
;
#endif
__global__ void expHeun2K(float* x, const float* noisy, const float* d1, const float* d2, float c, size_t n3)
#if LF_OWN_DIFF
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] = noisy[i] + c * (noisy[i] - 0.5f * (d1[i] + d2[i]));
}
#else
;
#endif
// chai-1's sampler (af3-any-model diffusion_head.py, chai1.py's): its schedule (sigma_max 80, rho 7, sigma_min 4e-4)
// at the N MIDPOINTS t = (2k + 1) / 2N; per transition the augmentation, churn min(80 / N, sqrt 2 - 1) only
// where 4e-4 <= sigma_prev <= 80 (the scaled sigma against chai's raw thresholds - the weights were sampled so),
// noise 1.003 sqrt(max(1e-6, tHat^2 - sigma_prev^2)), and its second-order step:
//   x' = noisy + dt g1;  x = x' + dt ((x' - D(x', sigma)) / sigma + g1) / 2      (dt = sigma - tHat)
// (two denoiser calls a step, both on one input buffer so one captured graph serves them), the correction
// ADDED to the Euler point rather than replacing it - so the walk overshoots, as AF3's step scale 1.5 does.
// 🔴 BY DEFAULT IT IS ONE CALL A STEP: taking the second call's denoised structure as the first's,
// D(x', sigma) = D(noisy, tHat), makes its slope EXACTLY g1 (x' - D is (noisy - D) sigma / tHat), so the step is
// x = noisy + 2 dt g1. Same seed, same steps, the two land 0.02-0.07 A apart at 200 steps (6MRR, 5CAJ) with
// the same bond geometry on protein, glycerol, ATP, a phosphoserine and DNA - for half the diffusion
// (5CAJ, 5 x 200: 1805 -> 917 ms) - and at equal calls one-call 50 beats two-call 25 (backbone bonds 0.042
// against 0.054 A). --chai-second-order is chai-lab's sampler as written.
#ifndef LF_CHAI_HN8
#define LF_CHAI_HN8 0            // sampleChai: 8-bit denoiser at tHat >= LF_CHAI_HN8_LEVEL (opt-in until FoldBench)
#endif
#ifndef LF_CHAI_HN8_LEVEL
#define LF_CHAI_HN8_LEVEL 1.0    // (A; 159 of 199 steps at the default schedule)
#endif
#ifndef LF_CHAI_HN8_TEST
#define LF_CHAI_HN8_TEST 0       // graphs swapped, 16 bits kept: md5 must equal LF_CHAI_HN8=0's
#endif
#include "chai_hn8_rht.h"
// 🔴 AND ITS DEFAULT STEP IS THE EXPONENTIAL ONE (2026-10-17): x' = r^S noisy + (1 - r^S) D, r = sigma / tHat, S = 2 - its
// one-call step above is Euler at that scale (x = noisy + 2 dt g1) - on its own schedule. Measured with the AF3 lineage's
// decision run (seven systems x two seeds of bonds, six crystal targets x three seeds) at the page's 25 steps: mainchain
// 0.063 -> 0.034 A, peptide 0.052 -> 0.019, side chain 0.075 -> 0.052, nucleic 0.075 -> 0.048, ligand mean 0.092 -> 0.058
// (1/6 torn -> 0/6) - its own 200 steps' bonds - crystals level (1.294 -> 1.285 A), clashes as before. The geometric
// schedule bought the same bonds and one to three more clashes a fold (docs/AF3.md, "chai-1's sampler").
//   --update=euler         its own step (the sampler before), --step-scale= another S
//   --schedule=geometric   its endpoints (80, 4e-4) at the same midpoints, evenly spaced in log sigma
//   --no-churn             its churn off
//   --chai-second-order    two calls a step: on the exponential update the exponential Heun step (expHeun1K/2K), with
//                          --update=euler chai-lab's sampler as written
inline std::vector<float> sampleChai(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                     const std::function<const float*(const float*, float, const float*)>& denoiseFn,
                                     const std::function<void(const std::vector<float>&)>& onLevels,
                                     bool geometric = false, bool exponential = true, bool churnOn = true,
                                     double stepScale = 0, DiffusionFold* dfOpt = nullptr) {
  int ns = (int)seeds.size(), N = steps;
  size_t atoms = mask.size(), n3 = atoms * 3, all3 = n3 * ns;
  std::vector<double> levels(N);
  for (int k = 0; k < N; ++k) {
    const double t = (2.0 * k + 1) / (2.0 * N);
    levels[k] = geometric ? 16 * std::exp(std::log(80.0) + t * (std::log(0.0004) - std::log(80.0)))
                          : noiseSchedule(t, 16, 0.0004, 80, 7);
  }
  const double churn = churnOn ? std::min(80.0 / N, std::sqrt(2.0) - 1.0) : 0.0;
  const double S = stepScale > 0 ? stepScale : 2.0;
  int T = N - 1;                       // transitions
  std::vector<float> rot((size_t)std::max(T, 1) * ns * 12), at;     // [tHat, sigma] a transition
  for (int k = 0; k < ns; ++k) {
    Normal normal(seeds[k]);
    for (int s = 0; s < T; ++s) {
      double v0[3] = {normal(), normal(), normal()}, v1[3] = {normal(), normal(), normal()};
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e0[3], e1[3], e2[3], s0 = 1 / std::max(1e-10, norm(v0));
      for (int d = 0; d < 3; ++d) e0[d] = v0[d] * s0;
      double dot = v1[0] * e0[0] + v1[1] * e0[1] + v1[2] * e0[2], w[3];
      for (int d = 0; d < 3; ++d) w[d] = v1[d] - e0[d] * dot;
      double s1 = 1 / std::max(1e-10, norm(w));
      for (int d = 0; d < 3; ++d) e1[d] = w[d] * s1;
      e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
      float* r = &rot[((size_t)s * ns + k) * 12];
      for (int d = 0; d < 3; ++d) { r[d] = (float)e0[d]; r[3 + d] = (float)e1[d]; r[6 + d] = (float)e2[d]; }
      for (int d = 0; d < 3; ++d) r[9 + d] = (float)normal();
    }
  }
  std::vector<double> tHats(T);
  for (int s = 0; s < T; ++s) {
    double prev = levels[s];
    tHats[s] = prev * (1 + (prev >= 4e-4 && prev <= 80 ? churn : 0));
    at.push_back((float)tHats[s]); at.push_back((float)levels[s + 1]);
  }
  // Keep the paired device table and the frame/Heun indexing unchanged.
  // First order calls only slot 2*s. Second order also calls slot 2*s+1.
  if (onLevels) {
    if (!CHAI_SECOND_ORDER && chaiPreGOn()) {
      std::vector<float> used(T);
      for (int s = 0; s < T; ++s) used[s] = at[2 * s];
      onLevels(used);
    } else onLevels(at);
  }
  float* dX = scratch<float>("sample.x", all3);
  uint64_t* dSeeds = scratch<uint64_t>("sample.seeds", ns);
  CK(cudaMemcpyAsync(dSeeds, seeds.data(), ns * 8, cudaMemcpyHostToDevice, STREAM));
  initialNoiseK<<<blocks(all3), 256, 0, STREAM>>>(dX, n3, dSeeds, (float)levels[0], all3);
  float* dRot = scratch<float>("sample.rot", rot.size());
  CK(cudaMemcpyAsync(dRot, rot.data(), rot.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dMask = scratch<float>("sample.mask", atoms);
  CK(cudaMemcpyAsync(dMask, mask.data(), atoms * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dIn = scratch<float>("sample.noisy", all3); float* dC = scratch<float>("sample.centroid", 3 * ns);
  float* dG = scratch<float>("sample.grad", all3); float* dNoisy = scratch<float>("sample.noisyKeep", all3);
  float* dLevels = scratch<float>("sample.levels", at.size());
  CK(cudaMemcpyAsync(dLevels, at.data(), at.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  // LF_CHAI_HN8 (opt-in, changes results): Chai-1's denoiser in 8 bits at the steps whose tHat >= LF_CHAI_HN8_LEVEL
  // (A), its own 16 bits below (DENOISER16 is Chai-1's whole-sampler choice: the 8-bit denoiser everywhere cost mean
  // DockQ -0.014). Each precision keeps its own captured graph, swapped in the DiffusionFold as sample()'s QK window
  // does, so a replay never runs the other precision's kernels. LF_CHAI_HN8_TEST swaps the graphs and keeps 16 bits:
  // its bytes must equal LF_CHAI_HN8=0's.
#if LF_CHAI_HN8_RHT
  const bool hnOn = CHAI_HN8_RHT_ON && dfOpt && DENOISER16;
  const double hnThr = (double)LF_CHAI_HN8_RHT_LEVEL;
#else
  const bool hnOn = LF_CHAI_HN8 && dfOpt && DENOISER16 && fp8TriHopper() && !CHAI_SECOND_ORDER;
  const double hnThr = (double)LF_CHAI_HN8_LEVEL;
#endif
  struct HnGraphs {
    DiffusionFold* fold; bool test; bool swapped = false;
    cudaGraphExec_t graph = nullptr;
    const float *input = nullptr, *eager = nullptr, *refusedInput = nullptr;
    int graphNs = 0, eagerNs = 0, refusedNs = 0; bool graphRefused = false;
    void select(bool e8) {
      if (!fold || e8 == swapped) return;
      std::swap(fold->graph, graph); std::swap(fold->graphInput, input); std::swap(fold->graphNs, graphNs);
      std::swap(fold->eagerInput, eager); std::swap(fold->eagerNs, eagerNs); std::swap(fold->graphRefused, graphRefused);
      std::swap(fold->refusedInput, refusedInput); std::swap(fold->refusedNs, refusedNs);
      swapped = e8; DENOISER16 = test ? true : !e8;
    }
    ~HnGraphs() { select(false); if (graph) (void)cudaGraphExecDestroy(graph); }
  } hnG{hnOn ? dfOpt : nullptr, LF_CHAI_HN8_TEST != 0};
  for (int s = 1; s <= T; ++s) {
    if (hnOn) hnG.select(tHats[s - 1] >= hnThr);
    double prev = levels[s - 1], level = levels[s], tHat = tHats[s - 1], dt = level - tHat;
    double injected = 1.003 * std::sqrt(std::max(1e-6, tHat * tHat - prev * prev));
    centroidAugmentNoise(dX, dIn, dMask, dC, dRot + (size_t)(s - 1) * ns * 12, dSeeds, ns, (uint32_t)s, (float)injected, atoms, dNoisy);
    const float* d1 = denoiseFn(dIn, (float)tHat, dLevels + 2 * (s - 1));
    if (s == 1 && STAGES) { CK(cudaStreamSynchronize(STREAM)); STAGE_MS.clear(); }
    if (FRAME_HOOK) FRAME_HOOK(d1, s, T);
    if (!CHAI_SECOND_ORDER) {                    // one call: the correction's D taken as this step's (see above)
      if (exponential) eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d1, (float)(std::pow(level / tHat, S) - 1), all3);
      else chaiEulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)tHat, (float)(S * dt), all3);
      continue;
    }
    if (exponential) {                         // the exponential Heun step (dG keeps D1 across the second call)
      const float c = (float)(std::pow(level / tHat, S) - 1);
      expHeun1K<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)(level / tHat - 1), all3);
      CK(cudaMemcpyAsync(dIn, dX, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
#if LF_CHAI_HN8_RHT
      if (hnOn) hnG.select(level >= hnThr);
#endif
      const float* d2 = denoiseFn(dIn, (float)level, dLevels + 2 * (s - 1) + 1);
      expHeun2K<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, dG, d2, c, all3);
      continue;
    }
    chaiEulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)tHat, (float)dt, all3);
    CK(cudaMemcpyAsync(dIn, dX, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
#if LF_CHAI_HN8_RHT
    if (hnOn) hnG.select(level >= hnThr);
#endif
    const float* d2 = denoiseFn(dIn, (float)level, dLevels + 2 * (s - 1) + 1);
    chaiCorrectK<<<blocks(all3), 256, 0, STREAM>>>(dX, d2, dG, (float)level, (float)dt, all3);
  }
  return download(dX, all3);
}
// The diffusion's discretisation, after Blitz (Blitz: accelerating the diffusion modules of AlphaFold3 and Boltz-2,
// under review at ICLR 2027) - none of it trained, all of it the teacher's own denoiser:
//   geometric:   the noise levels evenly spaced in log sigma (rho -> infinity in Karras's schedule), the same endpoints
//   exponential: x' = r^S x + (1 - r^S) D, r = sigma' / sigma, where the Euler step is x' = x + S (r - 1) (x - D) -
//                at a large step (r < 1/3 with S 1.5) Euler's coefficient on x goes negative and the walk overshoots
//   churn:       AlphaFold 3's noise injection (gamma0); off, the walk is deterministic past its first draw
//   multistep:   the exponential step on DPM-Solver++ 2M's extrapolation from the previous prediction; with
//                --multistep-below=<A> only at steps under that noise level. Measured, NOT a default: everywhere it
//                moves chains (af3's crystals 1.106 -> 1.344 A at 12 steps), below 4 A it keeps them and helps
//                ligands a little (docs/AF3.md, "A multistep update")
//   --schedule-split=<A>:<K>: the geometric schedule in two segments, K steps down to that level and the rest
//                below - measured, NOT a default: steps above ~4 A place assemblies and steps below settle ligands,
//                and every reallocation of the default's 25 cost one or the other (docs/AF3.md)
#endif
#include "sampler_options.h"
#ifndef LF_SAMPLER_OPTIONS_ONLY
// The denoised estimate with the motif's atoms replaced (DiffusionOptions::motifFile): per sample, the target fitted
// onto the estimate's own motif atoms (Kabsch, rigid.cuh) and written over them. A copy - `d` is the denoiser's.
inline const float* inpaintMotif(const float* d, const DiffusionOptions& opt, size_t atoms) {
  const size_t k = opt.motifSlots.size(), all3 = atoms * 3 * NS;
  float* g = scratch<float>("sample.inpainted", all3);
  CK(cudaMemcpyAsync(g, d, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
  std::vector<float> host(all3);
  CK(cudaMemcpyAsync(host.data(), g, all3 * 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  std::vector<float> pred(k * 3), fit(k * 3), w(k, 1.f);
  for (int s = 0; s < NS; ++s) {
    float* x = host.data() + (size_t)s * atoms * 3;
    for (size_t a = 0; a < k; ++a) for (int c = 0; c < 3; ++c) pred[a * 3 + c] = x[(size_t)opt.motifSlots[a] * 3 + c];
    fit = opt.motifXyz;
    rigidAlign(fit.data(), pred.data(), w.data(), (int)k);
    for (size_t a = 0; a < k; ++a) for (int c = 0; c < 3; ++c) x[(size_t)opt.motifSlots[a] * 3 + c] = fit[a * 3 + c];
  }
  CK(cudaMemcpyAsync(g, host.data(), all3 * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return g;
}

// Use the very same float tHat for choosing the fold's storage and each step's precision.
// The caller supplies the sampler defaults. A model's overrides are applied here.
inline std::vector<double> samplerLevels(int steps, const DiffusionOptions& opt, std::vector<float>& tHats,
                                         double& gamma0, double& gammaMin, double& noiseScale, double& stepScale) {
  // a model's own EDM constants where its dialect carries them (boltz2)
  double sigmaMin = 0.0004, sigmaMax = 160, rho = 7;
  const std::string S = "trunk.dialect.sampler.";
  if (M.has(S + "gamma0")) {
    gamma0 = M.meta(S + "gamma0"); gammaMin = M.meta(S + "gammaMin"); noiseScale = M.meta(S + "noiseScale");
    stepScale = M.meta(S + "stepScale"); rho = M.meta(S + "rho"); sigmaMin = M.meta(S + "sigmaMin"); sigmaMax = M.meta(S + "sigmaMax");
  }
  // how the schedule ends (cpu/af3/diffusion/diffusion-sampler.js noiseLevels): 0 AF3's N + 1 endpoints, 1 N points
  // then a 0 (boltz), 2 AF3's with the last 0 (protenix, OpenDDE), 3 AF3's then a 0 (IntelliFold, one more step)
  const int tail = M.has(S + "scheduleTail") ? (int)M.meta(S + "scheduleTail") : 0;
  std::vector<double> levels(steps + 1);
  if (SAMPLER_SIGMA_MAX > 0) sigmaMax = SAMPLER_SIGMA_MAX;
  if (opt.stepScale > 0) stepScale = opt.stepScale;
  for (int k = 0; k <= steps; ++k)
    levels[k] = opt.geometric ? 16 * std::exp(std::log(sigmaMax) + (double)k / steps * (std::log(sigmaMin) - std::log(sigmaMax)))
                              : noiseSchedule((double)k / steps, 16, sigmaMin, sigmaMax, rho);
  if (opt.splitAt > 0) {      // two geometric segments, in A: 16 sigmaMax -> splitAt in splitAbove steps, then -> 16 sigmaMin
    const double top = std::log(16 * sigmaMax), mid = std::log(opt.splitAt), bottom = std::log(16 * sigmaMin);
    for (int k = 0; k <= steps; ++k)
      levels[k] = std::exp(k <= opt.splitAbove ? top + (double)k / opt.splitAbove * (mid - top)
                                               : mid + (double)(k - opt.splitAbove) / (steps - opt.splitAbove) * (bottom - mid));
  }
  if (tail != 0) {
    // (its points on whichever schedule the fold runs - Karras, or the geometric default - then its own ending)
    const int points = tail == 1 ? steps : steps + 1;
    levels.assign(points + (tail == 1 || tail == 3 ? 1 : 0), 0.0);
#if LF_ALGO_SPLIT_TAIL
    const int last = points - 1;
    if (opt.splitAt > 0 && opt.splitAbove >= 1 && opt.splitAbove < last) {
      const double top = std::log(16 * sigmaMax), mid = std::log(opt.splitAt), bottom = std::log(16 * sigmaMin);
      for (int k = 0; k < points; ++k)
        levels[k] = std::exp(k <= opt.splitAbove ? top + (double)k / opt.splitAbove * (mid - top)
                                                 : mid + (double)(k - opt.splitAbove) / (last - opt.splitAbove) * (bottom - mid));
    } else
#endif
    for (int k = 0; k < points; ++k) {
      const double t = points == 1 ? 0.0 : (double)k / (points - 1);
      levels[k] = opt.geometric ? 16 * std::exp(std::log(sigmaMax) + t * (std::log(sigmaMin) - std::log(sigmaMax)))
                                : noiseSchedule(t, 16, sigmaMin, sigmaMax, rho);
    }
    if (tail == 2) levels[points - 1] = 0;
    steps = (int)levels.size() - 1;
  }
#if LF_ALGO_PHI_TAPER
  if (opt.gammaMinOverride >= 0.0) gammaMin = opt.gammaMinOverride;
#endif
  if (!opt.churn) gamma0 = 0;
  // helixfold3 samples without churn above 1400 real tokens (colabfold-jax SAMPLER_GAMMA_TOKEN_CUTOFF)
  if (M.has("trunk.dialect.samplerGammaTokenCutoff")) {
    const float* sm = M.f("batch.seqMask"); size_t real = 0;
    for (size_t i = 0; i < M.len("batch.seqMask"); ++i) real += sm[i] > 0;
    if ((double)real > M.meta("trunk.dialect.samplerGammaTokenCutoff")) gamma0 = 0;
  }
  tHats.resize(steps);
  for (int s = 0; s < steps; ++s) {
    double previous = levels[s], level = levels[s + 1];
#if LF_ALGO_PHI_TAPER
    double gEff = 0.0;
    if (level > gammaMin) {
      gEff = gamma0;
      if (opt.gammaTaperHi > gammaMin && level < opt.gammaTaperHi)
        gEff = gamma0 * (level - gammaMin) / (opt.gammaTaperHi - gammaMin);
    }
    tHats[s] = (float)(previous * (1 + gEff));
#else
    tHats[s] = (float)(previous * (1 + (level > gammaMin ? gamma0 : 0)));
#endif
  }
  return levels;
}

// Do not reserve the MX budget or decide the Ada weight layout here.
// Those choices need the shapes and scratch budget of the first transformer.
inline bool diffLow16Candidate() {
  if (DENOISER16) return false;
  if (fp8Denoiser() || diffi8::eligibleForFold() || diffE8LtEligible()) return true;
#if LF_DIFF16_W8A16_SM80 || LF_DIFF16_GA_W8_SM80
  if (diff16::w8Active() || diff16::gaW8Active()) return true;
#endif
  if (!fp8Tensor()) return false;
#if LF_DIFF_I8_RHT64 && defined(LF_AF3_MAIN_TU)
  if (ccOf() == 89 && diff_rht64::active(LF_DIFF_I8_RHT64)) return true;
#endif
#if LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  if (ccOf() == 89) return diff_ada_fp8::active();
#endif
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (diffOriginalAf3()) return true;  // immediate conditioning, even without --approx
#if defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
#if LF_DIFF_NVFP4_SM12
  if (nv4df12::READY_CACHED) return true;
#endif
#if LF_MXFP8_DIFF2_SM12
#if LF_MX8DF2_APPROX_SM12 && ((LF_MXFP8_DIFF2_SM12 & 7) == 7)
  if (mx8df2::APPROX_READY) return true;
#endif
  if (mx8df2::defaultEligible()) return true;
#endif
#if LF_MXFP8_DIFF_SM12
  if (MXFP8_MODEL && !lfmath::allowApprox() && mx8df12::cardOk()) return true;
#endif
#endif
  return false;
}

inline DiffLow16 planDiffLow16(int steps, const DiffusionOptions& opt) {
  if (!(diffLow16Level() > 0) || !DIFF_HALF || M.flag("trunk.dialect.chaiSampler") || !diffLow16Candidate())
    return DiffLow16::Off;
  double gamma0 = 0.8, gammaMin = 1., noiseScale = 1.003, stepScale = 1.5;
  std::vector<float> hats;
  samplerLevels(steps, opt, hats, gamma0, gammaMin, noiseScale, stepScale);
  const size_t low = std::count_if(hats.begin(), hats.end(), [](float t) { return t < diffLow16Level(); });
  if (!low) return DiffLow16::Off;
  if (LF_DIFF_LOW16_PREP_ONLY) return DiffLow16::PrepOnly;
  if (low == hats.size()) return DiffLow16::Full;
  // Like TOKW8, use the card or --memory limit. Free memory changes between a
  // cold job and a served one. The extra TOKW8 bias is Hopper-only.
  // The smaller floor keeps the mixed path available on 24 GB Ampere/Ada.
  const int minGB = fp8Denoiser() ? 32 : 16;
  if (cardBytes() < (size_t)minGB * 1000000000ull) {
    fprintf(stderr, "diffusion: using 16 bits throughout below %d GB (LF_DIFF_LOW16_LEVEL)\n", minGB);
    return DiffLow16::Full;
  }
  return DiffLow16::Mixed;
}

// Returns every sample's positions, sample-major [ns][atoms][3].
inline std::vector<float> sample(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                 const std::function<const float*(const float*, float, const float*)>& denoiseFn,
                                 double gamma0 = 0.8, double gammaMin = 1.0, double noiseScale = 1.003,
                                 double stepScale = 1.5,
                                 const std::function<void(const std::vector<float>&)>& onLevels = {},
                                 const DiffusionOptions& opt = {},
                                 DiffusionFold* dfOpt = nullptr) {
  if (!validateDiffusionOptions(opt, steps)) return {};
  int ns = (int)seeds.size();
  size_t atoms = mask.size(), n3 = atoms * 3, all3 = n3 * ns;
  const bool realign = M.flag("trunk.dialect.realignSampler");
  if (M.flag("trunk.dialect.chaiSampler")) {
    auto inpainted = [&](const float* noisy, float tHat, const float* level) {
      const float* d = denoiseFn(noisy, tHat, level);
      return !opt.motifSlots.empty() && tHat > opt.motifUntil ? inpaintMotif(d, opt, atoms) : d;
    };
    // (its own schedule unless --schedule said otherwise - DiffusionOptions' default schedule is the AF3 lineage's)
    return sampleChai(steps, seeds, mask, inpainted, onLevels, opt.scheduleGiven && opt.geometric, opt.exponential, opt.churn,
                      opt.stepScale, dfOpt);
  }
  std::vector<float> tHats;
  const auto levels = samplerLevels(steps, opt, tHats, gamma0, gammaMin, noiseScale, stepScale);
  steps = (int)tHats.size();
  const auto low16 = dfOpt ? dfOpt->low16 : DiffLow16::Off;
  ScopedDenoiser16 precision(low16);
  const bool mixed16 = low16 == DiffLow16::Mixed;
  auto step16 = [&](int step) { return mixed16 && tHats[step - 1] < diffLow16Level(); };
  std::vector<float> rot((size_t)steps * ns * 12);
  for (int k = 0; k < ns; ++k) {
    Normal normal(seeds[k]);
    for (int s = 0; s < steps; ++s) {
      double v0[3] = {normal(), normal(), normal()}, v1[3] = {normal(), normal(), normal()};
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e0[3], e1[3], e2[3], s0 = 1 / std::max(1e-10, norm(v0));
      for (int d = 0; d < 3; ++d) e0[d] = v0[d] * s0;
      double dot = v1[0] * e0[0] + v1[1] * e0[1] + v1[2] * e0[2], w[3];
      for (int d = 0; d < 3; ++d) w[d] = v1[d] - e0[d] * dot;
      double s1 = 1 / std::max(1e-10, norm(w));
      for (int d = 0; d < 3; ++d) e1[d] = w[d] * s1;
      e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
      float* r = &rot[((size_t)s * ns + k) * 12];
      for (int d = 0; d < 3; ++d) { r[d] = (float)e0[d]; r[3 + d] = (float)e1[d]; r[6 + d] = (float)e2[d]; }
      for (int d = 0; d < 3; ++d) r[9 + d] = (float)normal();
    }
  }
  float* dX = scratch<float>("sample.x", all3);
  uint64_t* dSeeds = scratch<uint64_t>("sample.seeds", ns);
  CK(cudaMemcpyAsync(dSeeds, seeds.data(), ns * 8, cudaMemcpyHostToDevice, STREAM));
  initialNoiseK<<<blocks(all3), 256, 0, STREAM>>>(dX, n3, dSeeds, (float)levels[0], all3);
  float* dRot = scratch<float>("sample.rot", rot.size());
  CK(cudaMemcpyAsync(dRot, rot.data(), rot.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dMask = scratch<float>("sample.mask", atoms);
  CK(cudaMemcpyAsync(dMask, mask.data(), atoms * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dNoisy = scratch<float>("sample.noisy", all3); float* dC = scratch<float>("sample.centroid", 3 * ns);
  float* dPrev = opt.multistep ? scratch<float>("sample.prev", all3) : nullptr;
  if (dPrev) CK(cudaMemsetAsync(dPrev, 0, all3 * 4, STREAM));
#if CUDART_VERSION >= 12040
  // (the steps as a CUDA while loop, on a Hopper card: the host launches one graph for the whole diffusion)
  // CUDA 12.4+ conditional graph while-loops are supported on sm_80+ (Ampere and newer).
  // (a Hopper card alone: on a B200, RTX PRO 6000, L40S and A100 the loop's steps take 0-2% longer than the graphs launched one
  //  by one, and its centroid, summed 128 atoms at a time, moves the last digits - 100 cases, eight models, 200-1,000 tokens)
  // The unmodified all-16 schedule keeps the full loop. Only a mixed
  // schedule cuts it short. A non-monotone tail follows tHat step by step.
  int loopAfter = steps + 1;
  if (mixed16) for (int s = 1; s <= steps; ++s) if (step16(s)) { loopAfter = s; break; }
  const bool loopPath = loopAfter > 1 && hopperKernels() && dfOpt && GRAPHS && !STAGES && !FRAME_HOOK && opt.motifSlots.empty() &&
#if LF_BOLTZ2_FORCE || LF_PHYS_GUIDE
                        // (the forced contacts step on the host between the denoiser and the update, which a
                        //  captured loop cannot do - as the motif path above cannot. boltz2 also sets `realign`)
                        !lf::force::guided() &&
#endif
#if LF_B2_REALIGN_GRAPH
                        (!realign || atoms <= (size_t)INT_MAX) && !opt.multistep && steps >= 2;
#else
                        !realign && !opt.multistep && steps >= 2;
#endif
  // (a body of the loop takes `unroll` steps; the conditioning products are made a body's levels at a time - preGFill -
  // so the precompute, which onLevels can start, is told before it)
  static const int unrollAsked = 4;
  const int loopSteps = steps - 1;
  const int unroll = unrollAsked <= loopSteps / 4 ? unrollAsked : 1;      // (at least four bodies' worth of steps)
  if (dfOpt) dfOpt->preWinWant = loopPath ? unroll : 0;
#else
  if (dfOpt) dfOpt->preWinWant = 0;
#endif
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
  // C340/C341 select by the level a step ends at (before churn), not the noisy
  // input tHat. Round the start forward to whole loop bodies even if the
  // host drives the steps. Frames set PV_HACC_HOLD before the trunk and
  // keep the window off for the whole job, including later samples.
  int qkFirst = steps + 1, qkAfter = steps + 1;
#if CUDART_VERSION >= 12040
  // (OpenBind-0 without byte rows in this fold: the window of LF_DIFF_QK16_WIN, as before)
  const bool qkBytes = diffqk::ob0Tokw8 && !(LF_TOKW8_OB0_B78 && diffqk::ob0 && TCACHE.biasW8.empty());
  const bool qkModeOk = qkBytes
      ? (dfOpt && LF_TOKW8 && lfmath::allowApprox() && hopperKernels() && tri90::smCount() >= 128 &&
         ns == 5 && DIFF_BIAS_E8_ROWS5 && TCACHE.nblocks == 24 &&
         tokw8::takesTokens(dfOpt->n, tri90::smCount()) && !TCACHE.biasW8.empty())
      : (!(LF_TOKW8 && tokw8::MODEL_ON && !TCACHE.biasW8.empty()) && TCACHE.nblocks >= 12);
  if (dfOpt && diffqk::model && LF_QKV_ALLE8 && qkModeOk && !LF_QKV_X16 &&
      DIFF_HALF && fp8Denoiser() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      sh::DLO < 0 && (size_t)dfOpt->n * ns >= 192 &&
      !hasW("diffusion.transformer.superBlocks.0.blocks.0.ffwAToB")) {
    for (int step = steps; step >= 1; --step) {
      if (levels[step] < 8.2) qkFirst = step;
      if (levels[step] < 0.08) qkAfter = step;
    }
    qkFirst = std::max(2, qkAfter - (qkAfter - qkFirst) / unroll * unroll);
  }
#endif
  const bool qkEnabled = qkFirst < qkAfter;
  // Keep the host-driven step's window graph local to this sample call.
  // The ordinary graph and its eager shape must still match on exit.
  struct QkStepGraphs {
    DiffusionFold* fold;
    bool swapped = false;
    cudaGraphExec_t graph = nullptr;
    const float *input = nullptr, *eager = nullptr, *refusedInput = nullptr;
    int graphNs = 0, eagerNs = 0, refusedNs = 0;
    bool graphRefused = false;
    void select(bool wide) {
      if (wide != swapped) {
        std::swap(fold->graph, graph);
        std::swap(fold->graphInput, input);
        std::swap(fold->graphNs, graphNs);
        std::swap(fold->eagerInput, eager);
        std::swap(fold->eagerNs, eagerNs);
        std::swap(fold->graphRefused, graphRefused);
        std::swap(fold->refusedInput, refusedInput);
        std::swap(fold->refusedNs, refusedNs);
        swapped = wide;
      }
      diffqk::active = wide;
    }
    ~QkStepGraphs() {
      select(false);
      diffqk::prime = false;
      if (graph) (void)cudaGraphExecDestroy(graph);
    }
  } qkGraphs{dfOpt};
#endif
  // A new precision can allocate different weights and scratch. Retire both
  // step graphs and their shape records before an eager step can move a buffer.
  // Keep the level index and the precomputed conditioning on the fold.
  auto dropStep = [&] {
    if (dfOpt->graph) { CK(cudaGraphExecDestroy(dfOpt->graph)); dfOpt->graph = nullptr; }
    dfOpt->graphInput = dfOpt->eagerInput = dfOpt->refusedInput = nullptr;
    dfOpt->graphNs = dfOpt->eagerNs = dfOpt->refusedNs = 0;
    dfOpt->graphRefused = false;
  };
  if (mixed16) dropStep();
  bool inLow = false;
  auto selectStep = [&](int step) {
    const bool low = step16(step);
    if (low != inLow) {
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
      qkGraphs.select(true); dropStep();
      qkGraphs.select(false);
#endif
      dropStep();
      dfOpt->preWinAt = -1;
#if LF_PREG_ANCHOR && defined(LF_AF3_MAIN_TU)
      dfOpt->preAnc.invalidate();
#endif
      precision.use(low);
      inLow = low;
    }
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
    qkGraphs.select(!low && step >= qkFirst && step < qkAfter);
#endif
  };
#if LF_SPEC_PICARD_DIFF
  // onLevels may size the conditioning window now or defer it until
  // after the first step. Share this decision across both paths.
  struct SpecWindow {
    DiffusionFold* df;
    ~SpecWindow() { if (df) { df->specWinK = 0; df->specWinGb = 1; } }
  } specWindow{dfOpt};
  if (dfOpt) { dfOpt->specWinK = 0; dfOpt->specWinGb = 1; }
  bool specAllowed = ns == 1 && steps >= 3 && !proc().f32 && lfmath::allowApprox() && approxAllowed(2) &&
                     dfOpt && onLevels && !opt.multistep && opt.motifSlots.empty() && !STAGES && !FRAME_HOOK &&
                     !splitTokens() && sh::DLO < 0 && mg::WORLD == 1 && !M.has("oracle.stages.stages.decoder.update") &&
                     !M.has("oracle.stages.stages.encoder.tokenAct") && !M.has("oracle.stages.stages.transformer.out");
#if LF_SPEC_PICARD_DIFF == 2
  if (specAllowed && (!spec_picard::SCORED_JOB || dfOpt->n > LF_SPEC_PICARD_MAX_N)) specAllowed = false;
#endif
#if LF_BOLTZ2_FORCE || LF_PHYS_GUIDE
  if (specAllowed && lf::force::guided()) specAllowed = false;
#endif
  spec_picard::Config spCfg;
  if (specAllowed) {
    spCfg = spec_picard::readConfig();
    const size_t sn = (size_t)dfOpt->n * (size_t)M.meta("diffusion.perTokenChannels");
    const int last = steps - spCfg.tailExact;
    const float maxT = std::min(spCfg.maxSigma, (float)gammaMin);
    int run = 0, longest = 0;
    for (int i = spCfg.warmSteps; i < last; ++i) {
      if (tHats[i] >= spCfg.minSigma && tHats[i] <= maxT) {
        if (run && step16(i + 1) != step16(i)) run = 0;
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
        if (qkEnabled && (i + 1 == qkFirst || i + 1 == qkAfter)) run = 0;
#endif
        longest = std::max(longest, ++run);
      } else run = 0;
    }
    specAllowed = spCfg.maxK >= 2 && longest >= spCfg.maxK && sn && (sn & 3u) == 0;
    if (specAllowed) { dfOpt->specWinK = spCfg.maxK; dfOpt->specWinGb = spCfg.preWinGb; }
  }
#endif
#if LF_DIFF_E8PLAN_OB0_SM89
  // (the plan's fold of the host's loop below. Of the job, e8pFoldOk (diffusion.cuh); of this call, 64 rows or more, which the e4m3
  //  projection needs, and that loop itself: neither the speculative sampler's path nor the loop graph's, whose steps set no mask
  //  (the loop graph is a Hopper card's, which e8pFoldOk's card is not: asked here all the same); of its levels, none that asks a
  //  block the fold's memory plan did not count (E8Plan::e8: with the compiled table a level of 1e9 A or more, which no band of it
  //  holds; a table with a band there is turned off by such a level only where that band asks a block that was not counted, and
  //  `none`, which counted all 24, is not). The fold's memory plan has read the table by now, without failing (e8pTable).
  //  e8pPlan(), where a value that is not a table fails the job, is asked only once the call's other conditions hold: a call the
  //  plan is off for is never failed by the table, has no graph dropped and no mask set by the plan (a mixed schedule drops its
  //  own, above) and keeps the default job's eligibility and fallback rules. Its fold's memory plan has charged the table's packs
  //  all the same, before this call's rows, path or levels were known: near a memory limit that can change what those rules
  //  select (common.cuh).
  //  A step graph holds the blocks of the step it was captured at: the fold starts without one of an earlier call
  //  and leaves none behind but one whose blocks are all f16, as a call that is not its step has them)
#if LF_SPEC_PICARD_DIFF
  const bool e8pSpec = specAllowed;
#else
  const bool e8pSpec = false;
#endif
#if CUDART_VERSION >= 12040
  const bool e8pLoop = loopPath;
#else
  const bool e8pLoop = false;
#endif
  const size_t e8pRows = dfOpt ? (size_t)dfOpt->n * ns : (size_t)0;
  const bool e8pAsk = dfOpt && e8pFoldOk(low16 == DiffLow16::Off) && e8pRows >= 64 && !e8pSpec && !e8pLoop;
  const bool e8pFold = e8pAsk && (e8pNeeds(e8pPlan(), tHats.data(), steps) & ~e8pPlan().e8) == 0;
  auto e8pDrop = [&] {
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
    const bool wide = qkGraphs.swapped;
    qkGraphs.select(!wide); dropStep();
    qkGraphs.select(wide);
#endif
    dropStep();
  };
  uint32_t e8pMask = 0xffffffu, e8pRan = 0;      // (the mask the step graph was captured at; the blocks that took the e4m3 projection there)
  int e8pAsked = 0, e8pKept = 0, e8pSteps = 0;   // (the trace's sums: the block-steps asked f16, those that ran it)
  int e8pHow[4] = {0, 0, 0, 0};                  // (the trace's: the steps that ran eager, captured, replayed, with a capture refused)
  if (e8pFold) { e8pDrop(); }
  if (e8pFold) {      // (the table a fold ran with, in the job's log with or without the trace)
    fprintf(stderr, "e8p fold: plan=%s steps=%d samples=%d\n", e8pPlan().text.c_str(), steps, ns);
  } else if (E8P_MODEL && ccOf() == 89 && e8pTrace()) {
    fprintf(stderr, "e8p: plan off, default projection (OpenBind-0 on sm_89; FP8 forms and --approx %d, one GPU %d, no 16-bit schedule %d, "
            "the fold given %d, rows %zu of 64, not the speculative sampler %d, not the loop graph %d, "
            "no level asks a block the memory plan did not count %s)\n",
            fp8Tensor() && lfmath::allowApprox() ? 1 : 0, mg::WORLD == 1 && sh::DLO < 0 ? 1 : 0,
            low16 == DiffLow16::Off && !diffStep16() ? 1 : 0, dfOpt ? 1 : 0, e8pRows, e8pSpec ? 0 : 1, e8pLoop ? 0 : 1,
            e8pAsk ? "0" : "unchecked");      // (asked only of a call every other condition holds for)
  }
#endif
  if (onLevels) onLevels(tHats);       // every step's noise level, before the first step
  float* dLevels = scratch<float>("sample.levels", steps);
  CK(cudaMemcpyAsync(dLevels, tHats.data(), steps * sizeof(float), cudaMemcpyHostToDevice, STREAM));
#if LF_SPEC_PICARD_DIFF
  if (specAllowed) {
    if (spCfg.maxK >= 2) {
      int K = spCfg.maxK;
      const int fn = dfOpt->n;
      const int perToken = (int)M.meta("diffusion.perTokenChannels");
      const size_t nSn = (size_t)fn * (size_t)perToken;
      const bool nSnAlign = ((nSn & 3) == 0);
      std::vector<spec_picard::StepInfo> sInfo(steps);
      for (int s = 1; s <= steps; ++s) {
        double prevL = levels[s - 1], curL = levels[s], th = tHats[s - 1];
        double inj = (curL > gammaMin && gamma0 != 0)
            ? noiseScale * std::sqrt(std::max(0.0, th * th - prevL * prevL)) : 0.0;
        double cf = opt.exponential ? std::pow(curL / th, stepScale) - 1 : stepScale * (curL - th) / th;
        sInfo[s - 1] = { (float)inj, (float)cf, (float)th, 0.f };
      }
      auto* dStepInfo = scratch<spec_picard::StepInfo>("spec.stepInfo", steps);
      CK(cudaMemcpyAsync(dStepInfo, sInfo.data(), (size_t)steps * sizeof(spec_picard::StepInfo), cudaMemcpyHostToDevice, STREAM));
      float* dLastD = scratch<float>("spec.dLast", n3);
      float* dPrevD = scratch<float>("spec.dPrev", n3);
      float* dXDraft = scratch<float>("spec.xDraft", (size_t)K * n3);
      float* dNoisyDraft = scratch<float>("spec.noisyDraft", (size_t)K * n3);
      // The realignment below overwrites its first operand after the denoiser.
      float* dSelfInput = realign && spCfg.selftest ? scratch<float>("spec.selfInput", (size_t)K * n3) : nullptr;
      float* dXEval = scratch<float>("spec.xEval", (size_t)K * n3);
      float* dMaxErr = scratch<float>("spec.maxErr", K);
      float* dSumSq = scratch<float>("spec.sumSq", K);
      float* dSpecLevels = scratch<float>("spec.levels", K);
      float* dSpecSnProj = scratch<float>("spec.snProj", (size_t)K * nSn);
      int* dStart1 = scratch<int>("spec.start1", 1); // 1-based startStep
      int* dStart0 = scratch<int>("spec.start0", 1); // 0-based startStep - 1
      float* hErrPinned = nullptr;
      CK(cudaMallocHost(&hErrPinned, (size_t)2 * K * sizeof(float)));
      cudaGraphExec_t specExecOwned = nullptr;
      struct SpecResGuard {
        float** hp;
        cudaGraphExec_t* ge;
        DiffusionFold* df;
        ~SpecResGuard() {
          if (ge && *ge) { (void)cudaStreamSynchronize(STREAM); (void)cudaGraphExecDestroy(*ge); *ge = nullptr; }
          if (hp && *hp) { (void)cudaFreeHost(*hp); *hp = nullptr; }
          if (df) df->preWinAt = -1;
        }
      } resGuard{ &hErrPinned, &specExecOwned, dfOpt };
      float* hMaxErr = hErrPinned;
      float* hSumSq = hErrPinned + K;
      float liveAtoms = 0.f;
      for (size_t i = 0; i < atoms; ++i) if (mask[i] != 0.f) liveAtoms += 1.f;
      if (liveAtoms < 1.f) liveAtoms = 1.f;

      // Exact sequential warmup steps 1..warmSteps
      int curStep = 1;
      bool havePrev = false;
      const int warmEnd = std::min(steps, std::max(1, spCfg.warmSteps));
      for (; curStep <= warmEnd; ++curStep) {
        if (curStep > 1) {
          spec_picard::picardRotateVecK<<<1, 256, 0, STREAM>>>(dLastD, dMask, dRot, curStep - 1, curStep, atoms, dPrevD);
          havePrev = true;
        }
        centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot + (size_t)(curStep - 1) * 12, dSeeds, 1,
                             (uint32_t)curStep, sInfo[curStep - 1].injected, atoms);
        selectStep(curStep);
        const float* d = denoiseFn(dNoisy, tHats[curStep - 1], dLevels + curStep - 1);
        if (realign) {
          if (hopperKernels()) rigidAlignPolarK<<<1, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
          else rigidAlignK<<<1, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
        }
        CK(cudaMemcpyAsync(dLastD, d, n3 * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
        eulerK<<<blocks(n3), 256, 0, STREAM>>>(dX, dNoisy, d, sInfo[curStep - 1].coef, n3);
        if (!dfOpt->preWanted.empty() && dfOpt->calls >= 1) {
          std::vector<float> l; l.swap(dfOpt->preWanted); precomputeNow(*dfOpt, l);
        }
      }

      K = (dfOpt->preWin > 0) ? std::min(spCfg.maxK, dfOpt->preWin) : spCfg.maxK;
      const bool canSpec = K >= 2 && dfOpt->usePre && dfOpt->preG && dfOpt->preSnProj && nSnAlign && !dfOpt->preAncOn;
      if (spCfg.log && !canSpec) {
        fprintf(stderr, "[spec-picard] SKIP canSpec=0 (usePre=%d preG=%d preSnProj=%d nSnAlign=%d preAncOn=%d preWin=%d K=%d)\n",
                (int)dfOpt->usePre, (int)dfOpt->preG, (int)(dfOpt->preSnProj != nullptr), (int)nSnAlign, (int)dfOpt->preAncOn, dfOpt->preWin, K);
      }
      if (canSpec) {
        // A larger batch can move shared scratch under both the ordinary and
        // QK-window graphs. Drop both while preserving the current selection.
        auto dropSingleGraphs = [&] {
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
          const bool wide = qkGraphs.swapped;
          qkGraphs.select(!wide);
          dropStep();
          qkGraphs.select(wide);
#endif
          dropStep();
        };
        auto launchBatchBody = [&](int startStep, bool eagerFirst) -> float* {
          struct SpecGuard {
            int savedNs = NS;
            bool savedMulti = SPEC_MULTI_STEP;
            const float* savedLv = SPEC_NOISE_VEC;
            const float* savedSn = SPEC_SN_PROJ;
            bool savedPre = DT_PRE_ON;
            ~SpecGuard() {
              NS = savedNs; SPEC_MULTI_STEP = savedMulti;
              SPEC_NOISE_VEC = savedLv; SPEC_SN_PROJ = savedSn; DT_PRE_ON = savedPre;
            }
          } g;
          (void)eagerFirst;
          spec_picard::picardDraftK<<<1, 1024, 0, STREAM>>>(
              dX, dLastD, havePrev ? dPrevD : nullptr, dMask, dRot, dSeeds, dStepInfo,
              dStart1, K, spCfg.draftMode, spCfg.draftAlpha, atoms, dXDraft, dNoisyDraft);
          spec_picard::copySpecSliceK<<<blocks(std::max((size_t)K, (size_t)K * (nSn >> 2))), 256, 0, STREAM>>>(
              dStart0, dLevels, reinterpret_cast<const float4*>(dfOpt->preSnProj),
              nSn >> 2, K, steps, dSpecLevels, reinterpret_cast<float4*>(dSpecSnProj));
          if (dfOpt->preWin) {
            preGFill(*dfOpt, dStart0, 0, K);
          } else {
            lfDtOffSetAsync((unsigned long long)(startStep - 1) * (size_t)fn * dfOpt->preLdn,
                            (unsigned long long)(startStep - 1) * (size_t)fn * dfOpt->preLdr, STREAM);
          }
          if (dfOpt->preWin && !capturingNow()) lfDtOffSetAsync(0ull, 0ull, STREAM);
          NS = K;
          SPEC_MULTI_STEP = true;
          SPEC_NOISE_VEC = dSpecLevels;
          SPEC_SN_PROJ = dSpecSnProj;
          DT_PRE_ON = true;
          if (dSelfInput)
            CK(cudaMemcpyAsync(dSelfInput, dNoisyDraft, (size_t)K * n3 * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
          float* dOut = denoiseCore(*dfOpt, dNoisyDraft, tHats[startStep - 1]);
          if (realign) {
            if (hopperKernels()) rigidAlignPolarK<<<K, 256, 0, STREAM>>>(dNoisyDraft, dOut, dMask, (int)atoms);
            else rigidAlignK<<<K, 256, 0, STREAM>>>(dNoisyDraft, dOut, dMask, (int)atoms);
          }
          spec_picard::picardEvalErrK<<<K, 256, 0, STREAM>>>(
              dNoisyDraft, dOut, dXDraft, dMask, dStepInfo, dStart1, K, atoms, 1, dXEval, dMaxErr, dSumSq);
          return dOut;
        };

        cudaGraphExec_t& specExec = specExecOwned;
        bool trySpecGraph = GRAPHS && spCfg.useGraph;
        float* dOutPtr = nullptr;
        int specExecKey = -1; // bit 0 = step16, bit 1 = qkWindow
        auto stepModeKey = [&](int step) -> int {
          const bool low = step16(step);
          bool qk = false;
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
          qk = qkEnabled && !low && step >= qkFirst && step < qkAfter;
#endif
          return (low ? 1 : 0) | (qk ? 2 : 0);
        };
        auto retireSpec = [&] {
          if (specExec) {
            CK(cudaStreamSynchronize(STREAM));
            CK(cudaGraphExecDestroy(specExec));
            specExec = nullptr;
          }
          dOutPtr = nullptr;
          specExecKey = -1;
          dfOpt->preWinAt = -1;
        };
        int iters = 0, totalAcc = 0, maxAccSeen = 0;
        int hist[17] = {};
        // Per-sigma-bucket acceptance: >16, 4..16, 1..4, <1
        int bIters[4] = {}, bAcc[4] = {};
        double bSumMaxErr[4] = {}, bSumRmsErr[4] = {};
        int bErrCnt[4] = {};
        double maxSelfDiff = 0.0;
        int selfTested = 0;

        auto bucketOf = [](float th) { return th > 16.f ? 0 : (th > 4.f ? 1 : (th > 1.f ? 2 : 3)); };

        const float effMaxSigma = std::min(spCfg.maxSigma, (float)gammaMin);
        bool specAborted = false;
        while (curStep <= steps) {
          const int winKey = stepModeKey(curStep);
          const bool sameMode = !specAborted && (curStep + K - 1 <= steps) && [&] {
            for (int k = 1; k < K; ++k) if (stepModeKey(curStep + k) != winKey) return false;
            return true;
          }();
          const int maxAllowedStep = steps - spCfg.tailExact;
          const bool sigmaOk = tHats[curStep - 1] <= effMaxSigma &&
                               tHats[std::min(steps - 1, curStep + K - 2)] >= spCfg.minSigma;
          if (specAborted || curStep + K - 1 > maxAllowedStep || !sameMode || !sigmaOk) {
            // If a batched NS=K pass already ran, it may have grown/moved scratch buffers
            // (invalidating any NS=1 dfOpt->graph) and overwritten DT_PRE_GN/GR without updating preWinAt!
            // Also retire specExec so a precision/QK switch never replays an old graph or stale dOutPtr.
            if (dOutPtr || specExec) {
              if (spCfg.log)
                fprintf(stderr, "[spec-picard] graph RETIRED (detour step=%d key=%d->%d)\n", curStep, specExecKey, winKey);
              retireSpec();
              dropSingleGraphs();
            }
            // Single exact step
            spec_picard::picardRotateVecK<<<1, 256, 0, STREAM>>>(dLastD, dMask, dRot, curStep - 1, curStep, atoms, dPrevD);
            havePrev = true;
            centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot + (size_t)(curStep - 1) * 12, dSeeds, 1,
                                 (uint32_t)curStep, sInfo[curStep - 1].injected, atoms);
            selectStep(curStep);
            const float* d = denoiseFn(dNoisy, tHats[curStep - 1], dLevels + curStep - 1);
            if (realign) {
              if (hopperKernels()) rigidAlignPolarK<<<1, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
              else rigidAlignK<<<1, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
            }
            CK(cudaMemcpyAsync(dLastD, d, n3 * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
            eulerK<<<blocks(n3), 256, 0, STREAM>>>(dX, dNoisy, d, sInfo[curStep - 1].coef, n3);
            ++curStep;
            continue;
          }

          if ((dOutPtr || specExec) && specExecKey != winKey) {
            if (spCfg.log)
              fprintf(stderr, "[spec-picard] graph RETIRED (switch step=%d key=%d->%d)\n", curStep, specExecKey, winKey);
            retireSpec();
          }
          selectStep(curStep);
          const int s1 = curStep, s0 = curStep - 1;
          CK(cudaMemcpyAsync(dStart1, &s1, sizeof(int), cudaMemcpyHostToDevice, STREAM));
          CK(cudaMemcpyAsync(dStart0, &s0, sizeof(int), cudaMemcpyHostToDevice, STREAM));

          if (!dOutPtr) {
            // Drop any NS=1 graph before NS=K grows scratch, then warm up NS=K eagerly for winKey.
            dropSingleGraphs();
            dOutPtr = launchBatchBody(curStep, true);
            specExecKey = winKey;
            if (spCfg.log)
              fprintf(stderr, "[spec-picard] warmup step=%d key=%d\n", curStep, winKey);
          } else if (trySpecGraph && dfOpt->preWin && !specExec) {
            // Capture the entire K-step draft+preG+denoiser+evalErr pass into ONE graph for winKey!
            // Sync before capture and keep lfDtOffSetAsync outside (it is fixed {0,0}!).
            CK(cudaStreamSynchronize(STREAM));
            lfDtOffSetAsync(0ull, 0ull, STREAM);
            CK(cudaStreamSynchronize(STREAM));
            pdlClearPack();
            cudaGraph_t g = lfCaptureJobGraph(STREAM, [&] { (void)launchBatchBody(curStep, false); });
            if (!lfInstantiateGraphOrRefuse(&specExec, g, STREAM, mg::WORLD == 1)) {
              specExec = nullptr;
              trySpecGraph = false;
              dOutPtr = launchBatchBody(curStep, false);
              specExecKey = winKey;
              if (spCfg.log) fprintf(stderr, "[spec-picard] graph REFUSED key=%d\n", winKey);
            } else {
              specExecKey = winKey;
              if (spCfg.log) fprintf(stderr, "[spec-picard] graph CAPTURED key=%d step=%d\n", winKey, curStep);
              CK(cudaGraphLaunch(specExec, STREAM));
            }
          } else if (specExec && specExecKey == winKey) {
            CK(cudaGraphLaunch(specExec, STREAM));
          } else {
            dOutPtr = launchBatchBody(curStep, false);
            specExecKey = winKey;
          }

          // Optional exactness self-test: compare batched K-step dOut[0..K-1] against K sequential denoiseCore calls on dNoisyDraft[0..K-1]!
          if (spCfg.selftest && selfTested == 0 && curStep >= 20) {
            dfOpt->preWinAt = -1;
            std::vector<float> hBat((size_t)K * n3), hNoisy((size_t)K * n3);
            CK(cudaMemcpyAsync(hBat.data(), dOutPtr, (size_t)K * n3 * 4, cudaMemcpyDeviceToHost, STREAM));
            CK(cudaMemcpyAsync(hNoisy.data(), dSelfInput ? dSelfInput : dNoisyDraft,
                               (size_t)K * n3 * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
            CK(cudaStreamSynchronize(STREAM));
            retireSpec();
            double worstK[4] = {}, rmsK[4] = {};
            int worstAtom[4] = {};
            for (int k = 0; k < K; ++k) {
              float* dN1 = scratch<float>("spec.stNoisy", n3);
              CK(cudaMemcpyAsync(dN1, hNoisy.data() + (size_t)k * n3, n3 * 4, cudaMemcpyHostToDevice, STREAM));
              const float* dSeq = denoiseFn(dN1, tHats[curStep + k - 1], dLevels + curStep + k - 1);
              std::vector<float> hSeq(n3);
              CK(cudaMemcpyAsync(hSeq.data(), dSeq, n3 * 4, cudaMemcpyDeviceToHost, STREAM));
              CK(cudaStreamSynchronize(STREAM));
              double mx = 0.0, ssq = 0.0; int cnt = 0, wa = -1;
              for (size_t i = 0; i < atoms; ++i) {
                if (mask[i] == 0.f) continue;
                double d2 = 0.0;
                for (int d = 0; d < 3; ++d) {
                  double diff = std::fabs((double)hBat[(size_t)k * n3 + i * 3 + d] - (double)hSeq[i * 3 + d]);
                  d2 += diff * diff;
                  if (diff > mx) { mx = diff; wa = (int)i; }
                }
                ssq += d2; cnt++;
              }
              if (k < 4) { worstK[k] = mx; rmsK[k] = cnt ? std::sqrt(ssq / cnt) : 0.0; worstAtom[k] = wa; }
              if (mx > maxSelfDiff) maxSelfDiff = mx;
            }
            fprintf(stderr, "[spec-picard SELFTEST] step=%d K=%d max=(%.3e@%d, %.3e@%d, %.3e@%d, %.3e@%d) rms=(%.3e, %.3e, %.3e, %.3e) (A)\n",
                    curStep, K,
                    worstK[0], worstAtom[0], K > 1 ? worstK[1] : 0.0, K > 1 ? worstAtom[1] : -1,
                    K > 2 ? worstK[2] : 0.0, K > 2 ? worstAtom[2] : -1, K > 3 ? worstK[3] : 0.0, K > 3 ? worstAtom[3] : -1,
                    rmsK[0], K > 1 ? rmsK[1] : 0.0, K > 2 ? rmsK[2] : 0.0, K > 3 ? rmsK[3] : 0.0);
            selfTested = 1;
            dropSingleGraphs();
            // Re-run batch to get fresh dOutPtr cleanly.
            CK(cudaMemcpyAsync(dStart1, &s1, sizeof(int), cudaMemcpyHostToDevice, STREAM));
            CK(cudaMemcpyAsync(dStart0, &s0, sizeof(int), cudaMemcpyHostToDevice, STREAM));
            dOutPtr = launchBatchBody(curStep, true);
            specExecKey = winKey;
          }

          CK(cudaMemcpyAsync(hMaxErr, dMaxErr, (size_t)K * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
          CK(cudaMemcpyAsync(hSumSq, dSumSq, (size_t)K * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
          CK(cudaStreamSynchronize(STREAM));

          int acc = 1;
          for (int k = 1; k < K; ++k) {
            if (!std::isfinite(hMaxErr[k]) || !std::isfinite(hSumSq[k])) break;
            const float rms = std::sqrt(hSumSq[k] / liveAtoms);
            const float metric = (spCfg.tolMode == 1) ? rms : hMaxErr[k];
            const int bk = bucketOf(tHats[curStep + k - 1]);
            if (k == 1) { bSumMaxErr[bk] += hMaxErr[k]; bSumRmsErr[bk] += rms; bErrCnt[bk]++; }
            if (metric <= spCfg.tol) acc = k + 1;
            else break;
          }
          const int bk0 = bucketOf(tHats[curStep - 1]);
          bIters[bk0]++; bAcc[bk0] += acc;
          iters++; totalAcc += acc; maxAccSeen = std::max(maxAccSeen, acc);
          hist[std::min(acc, 16)]++;

          // Advance using freshly evaluated outputs of ALL accepted slots [0..acc-1]!
          if (spCfg.integrate && realign) {
            // Boltz-2 aligns the noisy state onto each estimate before Euler.
            // The draft was aligned for acceptance only. The new rollout has
            // its own states, so apply the fit again for every accepted step.
            for (int k = 0; k < acc; ++k) {
              const int step = curStep + k;
              const float* d = dOutPtr + (size_t)k * n3;
              centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot + (size_t)(step - 1) * 12,
                                   dSeeds, 1, (uint32_t)step, sInfo[step - 1].injected, atoms);
              if (hopperKernels()) rigidAlignPolarK<<<1, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
              else rigidAlignK<<<1, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
              eulerK<<<blocks(n3), 256, 0, STREAM>>>(dX, dNoisy, d, sInfo[step - 1].coef, n3);
            }
          } else if (spCfg.integrate) {
            spec_picard::picardIntegrateK<<<1, 1024, 0, STREAM>>>(
                dX, dOutPtr, dMask, dRot, dSeeds, dStepInfo, curStep, acc, atoms);
          } else {
            CK(cudaMemcpyAsync(dX, dXEval + (size_t)(acc - 1) * n3, n3 * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
          }
          if (acc >= 2) {
            spec_picard::picardRotateVecK<<<1, 256, 0, STREAM>>>(
                dOutPtr + (size_t)(acc - 2) * n3, dMask, dRot, curStep + acc - 2, curStep + acc - 1, atoms, dPrevD);
          } else {
            spec_picard::picardRotateVecK<<<1, 256, 0, STREAM>>>(
                dLastD, dMask, dRot, curStep - 1, curStep, atoms, dPrevD);
          }
          havePrev = true;
          CK(cudaMemcpyAsync(dLastD, dOutPtr + (size_t)(acc - 1) * n3, n3 * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
          curStep += acc;
          if (iters >= 4 && totalAcc < iters * 2) specAborted = true;
        }
        retireSpec();
        CK(cudaFreeHost(hErrPinned)); hErrPinned = nullptr;
        if (spCfg.log) {
          fprintf(stderr,
                  "[spec-picard] n=%d K=%d tol=%.4f(%s) minS=%.3f maxS=%.2f draft=%d(a=%.2f) graph=%d iters=%d acc_steps=%d mean_acc=%.3f hist=[1:%d,2:%d,4:%d,6:%d,8:%d,12:%d,16:%d]\n",
                  fn, K, spCfg.tol, spCfg.tolMode ? "rms" : "max", spCfg.minSigma, spCfg.maxSigma, spCfg.draftMode, spCfg.draftAlpha, (int)spCfg.useGraph,
                  iters, totalAcc, iters ? (double)totalAcc / iters : 0.0, hist[1], hist[2], hist[4], hist[6], hist[8], hist[12], hist[16]);
          const char* bNames[4] = { ">16A", "4-16A", "1-4A", "<1A" };
          for (int b = 0; b < 4; ++b) {
            if (bIters[b] || bErrCnt[b]) {
              fprintf(stderr, "  bucket %-5s: iters=%3d mean_acc=%.3f | k1_mean_max=%.4fA k1_mean_rms=%.4fA (n=%d)\n",
                      bNames[b], bIters[b], bIters[b] ? (double)bAcc[b] / bIters[b] : 0.0,
                      bErrCnt[b] ? bSumMaxErr[b] / bErrCnt[b] : 0.0,
                      bErrCnt[b] ? bSumRmsErr[b] / bErrCnt[b] : 0.0, bErrCnt[b]);
            }
          }
        }
        return download(dX, n3);
      }
      CK(cudaFreeHost(hErrPinned)); hErrPinned = nullptr;
      // Fall through if !canSpec: finish remaining steps sequentially!
      for (; curStep <= steps; ++curStep) {
        centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot + (size_t)(curStep - 1) * 12, dSeeds, 1,
                             (uint32_t)curStep, sInfo[curStep - 1].injected, atoms);
        selectStep(curStep);
        const float* d = denoiseFn(dNoisy, tHats[curStep - 1], dLevels + curStep - 1);
        if (realign) {
          if (hopperKernels()) rigidAlignPolarK<<<1, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
          else rigidAlignK<<<1, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
        }
        eulerK<<<blocks(n3), 256, 0, STREAM>>>(dX, dNoisy, d, sInfo[curStep - 1].coef, n3);
      }
      return download(dX, n3);
    }
  }
#endif
#if CUDART_VERSION >= 12040
  if (loopPath) {
    std::vector<StepScalar> stepTab(steps);
    for (int step = 1; step <= steps; ++step) {
      double previous = levels[step - 1], level = levels[step], tHat = tHats[step - 1];
      double injected = (level > gammaMin && gamma0 != 0)
          ? noiseScale * std::sqrt(std::max(0.0, tHat * tHat - previous * previous)) : 0.0;
      double coef = opt.exponential ? std::pow(level / tHat, stepScale) - 1 : stepScale * (level - tHat) / tHat;
      stepTab[step - 1] = { (float)injected, (float)coef };
    }
    auto denoiseAt = [&](int step) {
      centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot + (size_t)(step - 1) * ns * 12, dSeeds, ns, (uint32_t)step, stepTab[step - 1].injected, atoms);
      selectStep(step);
      return denoiseFn(dNoisy, tHats[step - 1], dLevels + step - 1);
    };
    auto finishOnHost = [&](int first) {
      for (int step = first; step <= steps; ++step) {
        const float* d = denoiseAt(step);
#if LF_B2_REALIGN_GRAPH
        if (realign) rigidAlignPolarK<<<ns, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
#endif
        eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d, stepTab[step - 1].coef, all3);
      }
      return download(dX, all3);
    };
    // Step 1 eagerly (allocates every denoiser buffer).
    centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot, dSeeds, ns, 1u, stepTab[0].injected, atoms);
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
    diffqk::prime = qkEnabled;
#endif
    const float* d1 = denoiseFn(dNoisy, tHats[0], dLevels);
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
    diffqk::prime = false;
#endif
#if LF_B2_REALIGN_GRAPH
    if (realign) rigidAlignPolarK<<<ns, 256, 0, STREAM>>>(dNoisy, d1, dMask, (int)atoms);
#endif
    if (!dfOpt->preWanted.empty() && dfOpt->calls >= 1) {
      std::vector<float> l; l.swap(dfOpt->preWanted); precomputeNow(*dfOpt, l);
    }
    const size_t fn = (size_t)dfOpt->n;
    const size_t nSingle = fn * (size_t)M.meta("diffusion.conditioning.seqChannels");
    const size_t nSnProj = fn * (size_t)M.meta("diffusion.perTokenChannels");
    if (dfOpt->usePre && dfOpt->preLevels.size() == (size_t)steps && ((nSingle | nSnProj) & 3) == 0) {
      if (!noiseParams) setNoise(tHats[1]);
      float* dcSingle = scratch<float>("dc.single", nSingle);
      float* dnSnProj = scratch<float>("dn.snProj", nSnProj);
      StepScalar* dStepTab = scratch<StepScalar>("sample.stepTab", steps);
      CK(cudaMemcpyAsync(dStepTab, stepTab.data(), (size_t)steps * sizeof(StepScalar), cudaMemcpyHostToDevice, STREAM));
      int* dLoopState = scratch<int>("sample.loopState", 4 + (size_t)ns);
      std::vector<int> initState(4 + (size_t)ns, 0);
      initState[0] = 1;
      CK(cudaMemcpyAsync(dLoopState, initState.data(), initState.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      // Finish step 1 Euler update + compute step 2 centroid in one fused pass.
      eulerCentroidStepK<false><<<ns, 1024, 0, STREAM>>>(
          dX, dNoisy, d1, dMask, dC, nullptr, nullptr, nullptr, steps, atoms, stepTab[0].coef,
          cudaGraphConditionalHandle{});
      // Capture steps 2..steps into CUDA conditional while-loop graphs.
      // A turn of the while loop costs ~3.5 us more than an edge between two kernels of one graph (GH200, globaltimer from
      // the step's last kernel setting the condition to the next step's first block: 7.7-9.7 us at 200-600 tokens against
      // 2.2 inside a body). So the body holds AF3_LOOP_UNROLL steps (default 4; 1 = one step a turn, the form before):
      // three of four step boundaries are then ordinary edges. The steps that do not fill a body, and two bodies' worth more,
      // run first through a one-step loop that is launched before the long body is captured, so the capture of the long
      // body (~2.3 ms of host time at 4 steps) hides behind them as the one-step capture hides behind step 1.
      if (dfOpt->graph) { CK(cudaGraphExecDestroy(dfOpt->graph)); dfOpt->graph = nullptr; }
      const int headSteps = unroll > 1 ? loopSteps % unroll + 2 * unroll : 0;   // (the rest is a multiple of unroll, >= unroll)
      auto buildLoop = [&](int stopAt, int bodySteps) -> cudaGraphExec_t {
      // The parent owns its conditional body. Own the parent before any scratch request can throw.
      struct BuildLoopGuard {
        cudaGraph_t outer = nullptr;
        std::unique_lock<std::recursive_mutex> lock{CAPTURE_MU, std::defer_lock};
        cudaStream_t stream = STREAM;
        bool recording = false, rollback = false;
        std::set<int> savedSlots;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
        const char* savedScribble = nullptr;
#endif
        bool prevPre = DT_PRE_ON, prevRaw = DEC_RAW_UPD;
        float* prevScaled = DN_SCALED_GIVEN;
        DecFuseLnInfo prevFuse = DEC_FUSE_LN;
        ~BuildLoopGuard() noexcept {
          if (recording) {  // lock still held, including on a served job's exception
            cudaGraph_t child = nullptr;
            const auto rc = cudaStreamEndCapture(stream, &child);
            if (rc == cudaErrorStreamCaptureInvalidated || rc == cudaErrorStreamCaptureUnjoined)
              (void)cudaGetLastError();
            else CK(rc);
          }
          if (outer) (void)cudaGraphDestroy(outer);
          if (rollback) {
            SLOT_CAPTURED.swap(savedSlots);
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
            SCRIBBLE_LAST = savedScribble;
#endif
            ++SCRATCH_RELEASES;
          }
          DN_SCALED_GIVEN = prevScaled;
          DEC_RAW_UPD = prevRaw;
          DEC_FUSE_LN = prevFuse;
          DT_PRE_ON = prevPre;
        }
      } blGuard;
      CK(cudaGraphCreate(&blGuard.outer, 0));
      cudaGraph_t outer = blGuard.outer;
      cudaGraphConditionalHandle condH{};
      CK(cudaGraphConditionalHandleCreate(&condH, outer, 1, cudaGraphCondAssignDefault));
      cudaGraphNodeParams np{};
      np.type = cudaGraphNodeTypeConditional;
      np.conditional.handle = condH;
      np.conditional.type = cudaGraphCondTypeWhile;
      np.conditional.size = 1;
      cudaGraphNode_t condNode = nullptr;
#if CUDART_VERSION >= 13000
      CK(cudaGraphAddNode(&condNode, outer, nullptr, nullptr, 0, &np));
#else
      CK(cudaGraphAddNode(&condNode, outer, nullptr, 0, &np));
#endif
      cudaGraph_t bodyGraph = np.conditional.phGraph_out[0];
      const size_t nS4 = nSingle >> 2, nP4 = nSnProj >> 2, mx4 = std::max(nS4, nP4);
      const unsigned augPerSample = (unsigned)((atoms + 255) / 256);
      const unsigned augBlocks = augPerSample * (unsigned)ns;
      const unsigned preBlocks = (unsigned)((mx4 + 255) / 256);
      const unsigned long long stepOffN = dfOpt->preG ? (unsigned long long)fn * dfOpt->preLdn : 0ull;
      const unsigned long long stepOffR = dfOpt->preG ? (unsigned long long)fn * dfOpt->preLdr : 0ull;
      static const bool stepFuse = true;
      static const bool diffBndOn = true;
      const Gather q2t = gatherOf("batch.queriesToTokenAtoms");
      const bool fuseStep = stepFuse && !splitTokens() && !STAGES && noiseParams != nullptr &&
                            !M.has("oracle.stages.stages.decoder.update") &&
                            !M.has("oracle.stages.stages.encoder.tokenAct") &&
                            !M.has("oracle.stages.stages.transformer.out") &&
                            (size_t)q2t.count == atoms
#if LF_B2_REALIGN_GRAPH
                            && !realign
#endif
                            ;
      const float* predMask = fuseStep ? Fdev("batch.predDenseAtomMask") : nullptr;
      float* dnScaled = fuseStep ? scratch<float>("dn.scaled", (size_t)ns * atoms * 3) : nullptr;
      const unsigned ctasPerSample = std::max<unsigned>(1u, (unsigned)((atoms + 127) / 128));
      float4* dPartial = (fuseStep && diffBndOn) ? scratch<float4>("sample.partial", (size_t)ns * ctasPerSample) : nullptr;
      const size_t q1 = (size_t)atomShape().subsets * atomShape().queries;
      blGuard.savedSlots = SLOT_CAPTURED;
#if defined(LF_SCRATCH_PROOF) && LF_SCRATCH_PROOF >= 1
      blGuard.savedScribble = SCRIBBLE_LAST;
#endif
      DT_PRE_ON = dfOpt->usePre && dfOpt->preG;
      pdlClearPack();
      blGuard.lock.lock();
      CK(cudaStreamBeginCaptureToGraph(blGuard.stream, bodyGraph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
      blGuard.recording = blGuard.rollback = true;
      for (int bodyStep = 0; bodyStep < bodySteps; ++bodyStep) {
      static const bool bridgeOn = true;
      const float4* bridgePartial = (bridgeOn && fuseStep && diffBndOn) ? dPartial : nullptr;
      const int preSlot = (dfOpt->preG && dfOpt->preWin) ? bodyStep : -1;
      if (preSlot == 0) preGFill(*dfOpt, dLoopState, 0, bodySteps);     // (the body's levels, before its first step)
      if (diffBndOn) {
        pdlLaunch(augmentAndPreCopyStepK, dim3(augBlocks + preBlocks), dim3(256), 0,
            (const float*)dX, dNoisy, dMask, dC, dRot, dSeeds, dStepTab, dLoopState, ns, atoms, augPerSample, augBlocks,
            noiseParams, dLevels,
            reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(dfOpt->preSingle), nS4,
            reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(dfOpt->preSnProj), nP4,
            stepOffN, stepOffR, dnScaled, predMask, bridgePartial, ctasPerSample, preSlot);
      } else {
        augmentAndPreCopyStepK<<<augBlocks + preBlocks, 256, 0, STREAM>>>(
            dX, dNoisy, dMask, dC, dRot, dSeeds, dStepTab, dLoopState, ns, atoms, augPerSample, augBlocks,
            noiseParams, dLevels,
            reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(dfOpt->preSingle), nS4,
            reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(dfOpt->preSnProj), nP4,
            stepOffN, stepOffR, dnScaled, predMask, nullptr, 0u, preSlot);
      }
      DEC_FUSE_LN = DecFuseLnInfo{};
#if LF_ORBIT_DEC90
      const int orbitStride = (affn90::orbitDecModel && fuseStep && diffBndOn && bridgeOn && ns == 5 &&
                               hopperKernels() && lfmath::allowApprox() &&
                               !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ? 4 : 0;
#endif
      if (fuseStep) {
        DN_SCALED_GIVEN = dnScaled; DEC_RAW_UPD = true; DEC_FUSE_LN.request = diffBndOn;
#if LF_ORBIT_DEC90
        DEC_FUSE_LN.orbitStride = orbitStride;
#endif
      }
      const float* dOut = denoiseCore(*dfOpt, dNoisy, tHats[1]);
      DN_SCALED_GIVEN = nullptr; DEC_RAW_UPD = false;
      const DecFuseLnInfo fuseLn = DEC_FUSE_LN;
      DEC_FUSE_LN = DecFuseLnInfo{};
#if LF_B2_REALIGN_GRAPH
      if (realign) rigidAlignPolarK<<<ns, 256, 0, STREAM>>>(dNoisy, dOut, dMask, (int)atoms);
#endif
#if LF_ORBIT_DEC90
      if (fuseLn.orbitUsed || fuseLn.orbitStride) {
        if (!fuseLn.orbitUsed || orbitStride != 4 || fuseLn.orbitStride != orbitStride) {
          fprintf(stderr, "invalid ORBIT decoder handoff (requested %d, got %d, used %d)\n",
                  orbitStride, fuseLn.orbitStride, (int)fuseLn.orbitUsed);
          lfExit(1);
        }
        pdlLaunch(orbitEulerK<4>, dim3(ctasPerSample, (unsigned)ns), dim3(128), 0,
            dX, dNoisy, dOut, q2t.idx, q2t.mask, predMask, dMask, dPartial,
            noiseParams, dStepTab, dLoopState, stopAt, atoms, q1, condH);
      } else
#endif
      if (fuseStep && fuseLn.fused) {
        if (bridgeOn) {
          pdlLaunch(eulerMaskLnStepK<true>, dim3(ctasPerSample, (unsigned)ns), dim3(256), 0,
              dX, dNoisy, dOut, fuseLn.qMask, fuseLn.lnScale, fuseLn.lnOffset, fuseLn.Wp,
              q2t.idx, q2t.mask, predMask, dMask, dC, dPartial,
              noiseParams, dStepTab, dLoopState, dLoopState + 1, dLoopState + 4, stopAt, atoms, q1, condH);
        } else {
          pdlLaunch(eulerMaskLnStepK<false>, dim3(ctasPerSample, (unsigned)ns), dim3(256), 0,
              dX, dNoisy, dOut, fuseLn.qMask, fuseLn.lnScale, fuseLn.lnOffset, fuseLn.Wp,
              q2t.idx, q2t.mask, predMask, dMask, dC, dPartial,
              noiseParams, dStepTab, dLoopState, dLoopState + 1, dLoopState + 4, stopAt, atoms, q1, condH);
        }
      } else if (fuseStep) {
        eulerConvertDenoiseStepK<<<ns, 1024, 0, STREAM>>>(
            dX, dNoisy, dOut, q2t.idx, q2t.mask, predMask, dMask, dC,
            noiseParams, dStepTab, dLoopState, dLoopState + 1, stopAt, atoms, q1, condH);
      } else {
        eulerCentroidStepK<true><<<ns, 1024, 0, STREAM>>>(
            dX, dNoisy, dOut, dMask, dC, dStepTab, dLoopState, dLoopState + 1, stopAt, atoms, 0.f, condH);
      }
      }
      const auto ended = cudaStreamEndCapture(blGuard.stream, &bodyGraph);
      blGuard.recording = false;
      CK(ended);
      blGuard.lock.unlock();
      cudaGraphExec_t exec = nullptr;
      blGuard.outer = nullptr;  // lfInstantiateGraphOrRefuse consumes the parent
      if (!lfInstantiateGraphOrRefuse(&exec, outer, blGuard.stream, true)) return nullptr;
      blGuard.rollback = false;
      return exec;
      };
      if (mixed16
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
          || qkEnabled
#endif
          ) {
        // Up to three high spans and one optional low span, each with
        // at most a short head and an unrolled loop. Retain every
        // executable until download or a refusal drains STREAM.
        struct Loops {
          cudaGraphExec_t exec[LF_DIFF_LOW16_LOOP ? 8 : 6]{};
          int count = 0;
          void retire() noexcept { while (count) (void)cudaGraphExecDestroy(exec[--count]); }
          ~Loops() { retire(); }
        } loops;
        int nextHostStep = 2;
        bool mixRefused = false;
        auto run = [&](int stop, int width) {
          if (mixRefused) return;
          auto graph = buildLoop(stop, width);
          if (!graph) { loops.retire(); mixRefused = true; return; }
          loops.exec[loops.count++] = graph;
          CK(cudaGraphLaunch(graph, STREAM));
          nextHostStep = stop + 1;
        };
        auto span = [&](int first, int after, bool wide) {
          int count = after - first;
          if (count <= 0 || mixRefused) return;
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
          struct QkGuard { bool prev; ~QkGuard() noexcept { diffqk::active = prev; } } qkG{diffqk::active};
          diffqk::active = wide;
#else
          (void)wide;
#endif
          int head = count % unroll;
          if (first == 2 && unroll > 1 && count >= 4 * unroll) head += 2 * unroll;
          if (head) run(first + head - 1, 1);
          if (count > head) run(after - 1, unroll);
        };
#if LF_DIFF_QK16_WIN || LF_TOKW8_OB0_B78
        const int firstWide = qkEnabled ? std::min(loopAfter, qkFirst) : loopAfter;
        const int afterWide = qkEnabled ? std::min(loopAfter, qkAfter) : loopAfter;
        span(2, firstWide, false);
        span(firstWide, afterWide, true);
        span(afterWide, loopAfter, false);
        diffqk::active = false;
#else
        span(2, loopAfter, false);
#endif
#if LF_DIFF_LOW16_LOOP
        // Only a single contiguous 16-bit suffix can share one capture.
        // The other graph spans stop just before loopAfter (one-based).
        bool lowTail = !mixRefused && mixed16 && steps - loopAfter >= 4;
        for (int s = loopAfter + 1; lowTail && s <= steps; ++s) lowTail = step16(s);
        if (lowTail) {
          // Change precision outside capture. This step primes the low
          // weights and buffers and uses the original noise and rotation.
          const float* dLow = denoiseAt(loopAfter);
#if LF_B2_REALIGN_GRAPH
          if (realign) rigidAlignPolarK<<<ns, 256, 0, STREAM>>>(dNoisy, dLow, dMask, (int)atoms);
#endif
          eulerCentroidStepK<false><<<ns, 1024, 0, STREAM>>>(
              dX, dNoisy, dLow, dMask, dC, nullptr, nullptr, nullptr, steps, atoms, stepTab[loopAfter - 1].coef,
              cudaGraphConditionalHandle{});
          // The eager update produced dC. Forget the previous loop's
          // partial centroids ([3]), per-sample counts, and done counter.
          // [0] is the zero-based index of the next step to execute.
          std::vector<int> lowState(initState.size(), 0);
          lowState[0] = loopAfter;
          CK(cudaMemcpyAsync(dLoopState, lowState.data(), lowState.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
          nextHostStep = loopAfter + 1;
          if (steps - loopAfter < 4 * unroll) run(steps, 1);
          else span(loopAfter + 1, steps + 1, false);
          if (mixRefused) return finishOnHost(nextHostStep);
          return download(dX, all3);
        }
#endif
        // Step 1 or the last loop already updated dX. The host tail takes
        // the next original rotation and noise draw, without another update.
        return finishOnHost(mixRefused ? nextHostStep : loopAfter);
      }
      // (each step's last kernel sets the condition to "step index < stopAt": the head loop stops after headSteps steps and
      // leaves the index where the long loop takes over; within a long body only the last step can reach `steps`)
      struct HeadExecGuard {
        cudaGraphExec_t exec = nullptr;
        ~HeadExecGuard() noexcept { if (exec) (void)cudaGraphExecDestroy(exec); }
      } headGuard;
      int nextStep = 2;
      if (headSteps) {
        headGuard.exec = buildLoop(1 + headSteps, 1);
        if (!headGuard.exec) return finishOnHost(2);
        CK(cudaGraphLaunch(headGuard.exec, STREAM));
        nextStep = 2 + headSteps;
      }
      dfOpt->graph = buildLoop(steps, unroll);
      dfOpt->graphInput = nullptr;
      if (!dfOpt->graph) {
        // The refusal synchronized STREAM. Return the head's memory before the eager tail.
        if (headGuard.exec) { CK(cudaGraphExecDestroy(headGuard.exec)); headGuard.exec = nullptr; }
        return finishOnHost(nextStep);
      }
      CK(cudaGraphLaunch(dfOpt->graph, STREAM));
      return download(dX, all3);
    }
    // Fallback if precompute did not fit: finish step 1 and run steps 2..steps via normal loop.
    eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d1, stepTab[0].coef, all3);
    return finishOnHost(2);
  }
#endif
#if LF_PHYS_GUIDE
  const auto pairwise = lf::force::readPairwise(atoms);
#endif
  const float* pendingD = nullptr; float pendingCoef = 0.f;     // (the step before's Euler update, not yet applied)
#if LF_ALGO_PHI_TAPER
  int phiWCnt = 0, phiChurnOff = 0, phiTermW0 = 0;
  double phiWSum = 0.0, phiWMin = 1e30, phiWMax = -1e30;
#endif
  for (int step = 1; step <= steps; ++step) {
    double previous = levels[step - 1], level = levels[step], tHat = tHats[step - 1];
    // Zero nominal churn stays zero after tHat is rounded to float32.
    double injected = (level > gammaMin && gamma0 != 0)
        ? noiseScale * std::sqrt(std::max(0.0, tHat * tHat - previous * previous)) : 0.0;
#if LF_ALGO_PHI_TAPER
    if (injected == 0.0) ++phiChurnOff;
#endif
    centroidAugmentNoiseK<<<ns, 1024, 0, STREAM>>>(dX, dNoisy, dMask, dC, dRot + (size_t)(step - 1) * ns * 12,
                                                   dSeeds, (uint32_t)step, (float)injected, atoms, nullptr, pendingD, pendingCoef);
    pendingD = nullptr;
    selectStep(step);
#if LF_DIFF_E8PLAN_OB0_SM89
    // (the step's blocks for the denoiser call below and for nothing after it: all f16 again as soon as the call returns, before
    //  the frame hook and the guidance - and when it throws)
    struct E8PlanStep { ~E8PlanStep() { E8P_F16 = 0xffffffu; } } e8pStep;
    int e8pBand = -1;
    cudaGraphExec_t e8pG0 = nullptr; const float* e8pIn0 = nullptr; int e8pNs0 = 0; bool e8pRef0 = false;
    if (e8pFold) {
      const uint32_t f16 = e8pMaskAt(e8pPlan(), (float)tHat, e8pBand);
      if (f16 != e8pMask) { e8pDrop(); e8pMask = f16; }      // (other blocks than the captured step's: an eager step, then its own graph)
      E8P_F16 = f16;
      E8P_RAN = 0;
      // (for the trace alone: the step graph as the call finds it)
      if (e8pTrace()) { e8pG0 = dfOpt->graph; e8pIn0 = dfOpt->graphInput; e8pNs0 = dfOpt->graphNs; e8pRef0 = dfOpt->graphRefused; }
    }
#endif
    const float* d = denoiseFn(dNoisy, (float)tHat, dLevels + step - 1);
#if LF_DIFF_E8PLAN_OB0_SM89
    E8P_F16 = 0xffffffu;
    // (asked and run: the blocks ran on the host in an eager or captured step and told which took the e4m3 projection; a replayed
    //  graph's are those of the step it was captured at, under this mask. Where they are not the blocks asked - a shape the
    //  projection cannot take - the line says so. graph=, how the step ran. replay: the blocks' host code did not run, the step
    //  graph was launched. capture: it ran and left a step graph that was not there, or was another batch's. refused: it ran and
    //  this step's capture was refused - the steps after it run eager. eager: it ran and no capture was attempted)
    if (e8pFold && e8pTrace()) {
      const bool host = (E8P_RAN & 0x1000000u) != 0;
      if (host) { e8pRan = E8P_RAN & 0xffffffu; }
      const uint32_t asked = ~e8pMask & 0xffffffu;
      e8pAsked += __builtin_popcount(e8pMask); e8pKept += 24 - __builtin_popcount(e8pRan); ++e8pSteps;
      const bool fresh = dfOpt->graph && (dfOpt->graph != e8pG0 || dfOpt->graphInput != e8pIn0 || dfOpt->graphNs != e8pNs0);
      const int how = !host ? 2 : fresh ? 1 : dfOpt->graphRefused && !e8pRef0 ? 3 : 0;
      static const char* const names[4] = {"eager", "capture", "replay", "refused"};
      ++e8pHow[how];
      fprintf(stderr, "e8p step=%d that=%.9g f16=%06x e8=%06x band=%d plan=%s samples=%d graph=%s%s\n", step - 1, (double)(float)tHat,
              (unsigned)e8pMask, (unsigned)e8pRan, e8pBand, e8pPlan().text.c_str(), ns, names[how],
              e8pRan == asked ? "" : " (the e4m3 projection did not run in every block asked)");
    }
#endif
    if (step == 1 && STAGES) { CK(cudaStreamSynchronize(STREAM)); STAGE_MS.clear(); }
    if (!opt.motifSlots.empty() && tHat > opt.motifUntil) d = inpaintMotif(d, opt, atoms);
#if LF_PHYS_GUIDE
    d = lf::force::guideContacts(d, atoms, step, steps, ns, pairwise.get());
#elif LF_BOLTZ2_FORCE
    // (boltz2's forced contacts, where the job has any: on the estimate, before the step, as Boltz steers them)
    d = lf::force::guideContacts(d, atoms, step, steps, ns);
#endif
    if (FRAME_HOOK) FRAME_HOOK(d, step, steps);
    // (boltz2: the noisy copy rigid-aligned onto the answer, each sample, before the step - rigid.cuh)
    if (realign && hopperKernels()) rigidAlignPolarK<<<ns, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
    else if (realign) rigidAlignK<<<ns, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
    const double coef = opt.exponential ? std::pow(level / tHat, stepScale) - 1 : stepScale * (level - tHat) / tHat;
    // the multistep weight w = 1 / (2 rho), rho the previous gap between evaluated levels over this step's, both in
    // log sigma; the first step, and any whose levels do not fall, is the plain exponential step (w 0)
    double w = 0;
    if (opt.multistep && step > 1 && tHat < opt.multistepBelow) {
      const double h = std::log(tHat / level), hPrev = std::log(tHats[step - 2] / tHat);
#if LF_ALGO_PHI_TAPER
      if (opt.termW0Sigma > 0.0 && level <= opt.termW0Sigma) {
        w = 0.0;
        ++phiTermW0;
      } else if (h > 0 && hPrev > 0 && std::isfinite(h) && std::isfinite(hPrev)) {
        if (opt.msWeightMode == 0) {
          if (h < 2 * hPrev) w = h / (2 * hPrev);
        } else if (opt.msWeightMode == 1) {
          const double z = stepScale * h;
          const double em = -std::expm1(-z);
          const double f = (z > 1e-6 && em > 0) ? (1.0 / em - 1.0 / z) : (0.5 + z / 12.0);
          const double wc = (h / hPrev) * f;
          if (std::isfinite(wc) && wc > 0 && wc < 1.0) w = wc;
        } else if (opt.msWeightMode == 2) {
          const double p = opt.phiP;
          const double z = stepScale * h;
          const double y = p * h;
          const double emz = -std::expm1(-z);
          double wc = 0.0;
          if (y <= 1e-6) {
            const double fLog = (z > 1e-6 && emz > 0.0) ? (1.0 / emz - 1.0 / z) : (0.5 + z / 12.0);
            const double ph = p * hPrev;
            const double invDenomP = (ph > 1e-6) ? (p / std::expm1(ph)) : (1.0 / (hPrev * (1.0 + 0.5 * ph)));
            wc = h * fLog * invDenomP;
          } else {
            double num = 0.0;
            if (z <= 1e-6 || !(emz > 0.0)) {
              num = 1.0 - (-std::expm1(-y)) / y;
            } else {
              const double d = z - y;
              if (std::fabs(d) <= 1e-5) {
                num = 1.0 - (z * std::exp(-z) / emz) * (1.0 + d * (0.5 + d / 6.0));
              } else if (d > 0.0) {
                num = 1.0 - (z / d) * (std::exp(-y) * (-std::expm1(-d)) / emz);
              } else {
                num = 1.0 - (z / (-d)) * (std::exp(-z) * (-std::expm1(d)) / emz);
              }
            }
            const double denom = std::expm1(p * hPrev);
            wc = (denom > 0.0 && std::isfinite(num) && std::isfinite(denom)) ? (num / denom) : 0.0;
          }
          if (std::isfinite(wc) && wc > 0.0 && wc < 1.0) w = wc;
        } else {
          w = 0.0;
        }
        if (w > 0) {
          ++phiWCnt; phiWSum += w;
          if (w < phiWMin) phiWMin = w;
          if (w > phiWMax) phiWMax = w;
        }
      }
#else
      // (so is any whose w would reach 1: churn makes it 5 at 200 steps, which diverges, and a last step to 0 infinite)
      if (h > 0 && h < 2 * hPrev) w = h / (2 * hPrev);
#endif
    }
    if (opt.multistep)
      multistepK<<<blocks(atoms * ns), 256, 0, STREAM>>>(dX, dNoisy, d, dPrev, dMask, dC,
                                                          dRot + (size_t)(step - 1) * ns * 12, (float)coef, (float)w,
                                                          atoms, atoms * ns);
    else if (step < steps) { pendingD = d; pendingCoef = (float)coef; }     // (taken by the next step's centroid pass)
    else
      eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d, (float)coef, all3);
  }
#if LF_DIFF_E8PLAN_OB0_SM89
  if (e8pFold && e8pMask != 0xffffffu) { e8pDrop(); }
  if (e8pFold && e8pTrace()) {
    fprintf(stderr, "e8p fold end: %d steps, f16 asked in %d block-steps of %d, run in %d; steps eager %d, capture %d, replay %d, refused %d\n",
            e8pSteps, e8pAsked, 24 * e8pSteps, e8pKept, e8pHow[0], e8pHow[1], e8pHow[2], e8pHow[3]);
  }
#endif
#if LF_ALGO_PHI_TAPER
  if (proc().mem && (opt.msWeightMode != 0 || opt.gammaMinOverride >= 0.0 || opt.gammaTaperHi > 0.0 || opt.termW0Sigma > 0.0))
    fprintf(stderr, "[algo-phi] mode=%d p=%.2f term_w0=%.3f term_w0_hits=%d steps=%d gamma_min=%.3f taper_hi=%.3f churn_off=%d w_cnt=%d w_mean=%.4f w_min=%.4f w_max=%.4f\n",
            opt.msWeightMode, opt.phiP, opt.termW0Sigma, phiTermW0, steps, gammaMin, opt.gammaTaperHi, phiChurnOff, phiWCnt,
            phiWCnt > 0 ? phiWSum / phiWCnt : 0.0,
            phiWCnt > 0 ? phiWMin : 0.0,
            phiWCnt > 0 ? phiWMax : 0.0);
#endif
  return download(dX, all3);
}


#include "sampler_io.cuh"
#endif
