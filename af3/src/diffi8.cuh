// diffi8.cuh - Ampere (sm_80..sm_88) INT8 IMMA (--fp8) diffusion token-transformer GEMM & fused SwiGLU engine.
//
// On Ampere (A100-40GB 624 TOPS INT8 / A30-24GB 330 TOPS INT8 / sm_86), --fp8 activates INT8 tensor cores
// (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) for the trunk's pair track, while diffusion ran 100% FP16
// (60.5-68.3% of diffusion time in QKVg, Out, glu80::upK SwiGLU, and Down).
//
// Design:
//   - Per-row dynamic activation quantization (int8, 127 / row_absmax, zero clipping) fused directly into
//     gatedAddAdaLnSamples80I8K (zero extra launch for QKVg b=1..23 & SwiGLU Up, halving AdaLN output store bytes)
//     plus a zero-SMEM 1-warp/row vectorized quantRowI8K for Out, Down, and non-5-sample / b=0 fallback.
//   - Per-column static weight quantization ([N][K] int8 + [N] float invScale, 127 / col_absmax) packed once
//     outside CUDA graph capture via keptMalloc (CaptureRelaxed) and freed in FORGET_HOOKS via lfFree.
//   - Zero-bank-conflict XOR-swizzled BK=64 SMEM ring (ST=4 64 KB on 164 KB A100/A30, ST=3 48 KB on 100 KB sm_86),
//     precomputed SMEM base addresses with constant +1024 B immediate ldmatrix strides, cross-k32 ldsm4 overlap,
//     exact int32 accumulation with int32 -> float dequantization (float cast exact up to 2^24, i.e. K <= 1040; rare sums > 2^24 at K=1536 round in the cast), and coalesced 16-byte uint4 stores.
//   - Straggler-aware SM wave selector across 128x128 (8w), 128x64 (4w), and 64x64 (4w) tiles.
//   - Strict safety: active ONLY when int8Asked() && !DENOISER16 && !SCRATCH_DIRECT && ccOf() >= 80 && ccOf() < 89;
//     Boltz-2 (anyUp) keeps QKVg in exact FP16 (matching Hopper/Blackwell). Opt-out: --define=LF_DIFF_I8_SM80=0.
#pragma once
#include <cstdint>
#include <map>
#include <tuple>
#include <algorithm>
#include "common.cuh"

#ifndef LF_DIFF_I8_SM80
#define LF_DIFF_I8_SM80 0
#endif

namespace diffi8 {

#define DI8_DEV __device__ __forceinline__

DI8_DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DI8_DEV int sw64(int row, int c16) { return (row << 6) + ((c16 ^ ((row >> 1) & 3)) << 4); }
DI8_DEV uint32_t packH2(float lo, float hi) {
  __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
DI8_DEV uint32_t q4f(float a, float b, float c, float d, float s) {
  auto rb = [](float v) { return __float_as_uint(v + 12582912.f) & 255u; };
  return rb(a * s) | (rb(b * s) << 8) | (rb(c * s) << 16) | (rb(d * s) << 24);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
DI8_DEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
DI8_DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DI8_DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DI8_DEV void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
DI8_DEV void mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
DI8_DEV void cp16(uint32_t, const void*, bool) { __trap(); }
DI8_DEV void cp_commit() {}
template <int N> DI8_DEV void cp_wait() {}
DI8_DEV void ldsm4(uint32_t (&)[4], uint32_t) { __trap(); }
DI8_DEV void mmaS8(int (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) { __trap(); }
#endif

// Zero-SMEM 1-warp/row (4 rows/CTA) FP16 -> per-row INT8 quantizer for K in {768, 1536}.
template <int K>
__global__ void __launch_bounds__(128)
quantRowI8K(const half* __restrict__ x, int8_t* __restrict__ out8, float* __restrict__ outSc, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  static_assert(K % 256 == 0, "K multiple of 256");
  constexpr int VECS = K / 256;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * K);
  uint4 v[VECS];
  __half2 mx2 = __float2half2_rn(0.f);
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    v[i] = xr[i * 32 + lane];
    const __half2 h0 = __habs2(*reinterpret_cast<const __half2*>(&v[i].x));
    const __half2 h1 = __habs2(*reinterpret_cast<const __half2*>(&v[i].y));
    const __half2 h2 = __habs2(*reinterpret_cast<const __half2*>(&v[i].z));
    const __half2 h3 = __habs2(*reinterpret_cast<const __half2*>(&v[i].w));
    mx2 = __hmax2(mx2, __hmax2(__hmax2(h0, h1), __hmax2(h2, h3)));
  }
  float mx = fmaxf(__low2float(mx2), __high2float(mx2));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const bool ok = (mx > 0.f && isfinite(mx));
  const float qSc = ok ? (127.f / mx) : 0.f;
  if (lane == 0) outSc[row] = ok ? (mx * (1.f / 127.f)) : 0.f;
  uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * K);
#pragma unroll
  for (int i = 0; i < VECS; ++i) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v[i].w));
    uint2 q;
    q.x = q4f(f0.x, f0.y, f1.x, f1.y, qSc);
    q.y = q4f(f2.x, f2.y, f3.x, f3.y, qSc);
    or8[i * 32 + lane] = q;
  }
#else
  (void)x; (void)out8; (void)outSc; (void)rows; __trap();
#endif
}

// Generic 1-warp/row FP16 -> INT8 quantizer for any K a multiple of 64.
template <int = 0>
__global__ void __launch_bounds__(128)
quantRowI8GenK(const half* __restrict__ x, int8_t* __restrict__ out8, float* __restrict__ outSc, int rows, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= rows) return;
  const int n8 = K >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * K);
  __half2 mx2 = __float2half2_rn(0.f);
  for (int i = lane; i < n8; i += 32) {
    const uint4 v = xr[i];
    const __half2 h0 = __habs2(*reinterpret_cast<const __half2*>(&v.x));
    const __half2 h1 = __habs2(*reinterpret_cast<const __half2*>(&v.y));
    const __half2 h2 = __habs2(*reinterpret_cast<const __half2*>(&v.z));
    const __half2 h3 = __habs2(*reinterpret_cast<const __half2*>(&v.w));
    mx2 = __hmax2(mx2, __hmax2(__hmax2(h0, h1), __hmax2(h2, h3)));
  }
  float mx = fmaxf(__low2float(mx2), __high2float(mx2));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const bool ok = (mx > 0.f && isfinite(mx));
  const float qSc = ok ? (127.f / mx) : 0.f;
  if (lane == 0) outSc[row] = ok ? (mx * (1.f / 127.f)) : 0.f;
  uint2* or8 = reinterpret_cast<uint2*>(out8 + (size_t)row * K);
  for (int i = lane; i < n8; i += 32) {
    const uint4 v = xr[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    uint2 q;
    q.x = q4f(f0.x, f0.y, f1.x, f1.y, qSc);
    q.y = q4f(f2.x, f2.y, f3.x, f3.y, qSc);
    or8[i] = q;
  }
#else
  (void)x; (void)out8; (void)outSc; (void)rows; (void)K; __trap();
#endif
}

// One-time weight packer: W [K][N] row-major half -> wq [N][K] int8 + wSc [N] float (invScale = colMax / 127).
// When SWIGLU=true (N = 2*I), interleaves 32 columns of W1a and the matching 32 columns of W1b per 64-col warp slice.
template <bool SWIGLU>
__global__ void __launch_bounds__(256)
packWeightI8K(const half* __restrict__ W, int8_t* __restrict__ wq, float* __restrict__ wSc, int K, int N, int I) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  const int n = blockIdx.x;
  if (n >= N) return;
  int col = n;
  if constexpr (SWIGLU) {
    const int tile = n / 128, wcol = (n % 128) / 64, r = n % 64;
    const int h = tile * 64 + wcol * 32 + (r & 31);
    col = (r < 32) ? h : (I + h);
  }
  const int tid = threadIdx.x;
  float mx = 0.f;
  for (int k = tid; k < K; k += 256) mx = fmaxf(mx, fabsf(__half2float(W[(size_t)k * N + col])));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? sm[tid] : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const float rmx = sm[0];
  const bool ok = (rmx > 0.f && isfinite(rmx));
  const float qSc = ok ? (127.f / rmx) : 0.f;
  if (tid == 0) wSc[n] = ok ? (rmx * (1.f / 127.f)) : 0.f;
  int8_t* dst = wq + (size_t)n * K;
  for (int k = tid; k < K; k += 256) {
    const float v = __half2float(W[(size_t)k * N + col]) * qSc;
    dst[k] = (int8_t)__float2int_rn(v);
  }
#else
  (void)W; (void)wq; (void)wSc; (void)K; (void)N; (void)I; __trap();
#endif
}

// Unified Ampere INT8 IMMA GEMM (SWIGLU=false) and fused 2-branch SwiGLU Up (SWIGLU=true).
// Zero-bank-conflict BK=64 sw64 ring, precomputed u32 SMEM bases, +1024 B constant ldmatrix strides, cross-k32 overlap.
template <int BM, int BN, int WM, int WN, int ST, bool SWIGLU, int MINB>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
diffI8K(const int8_t* __restrict__ x, const float* __restrict__ xSc,
        const int8_t* __restrict__ wt, const float* __restrict__ wSc,
        half* __restrict__ out, int rows, int K, int N, int ldy, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int BK = 64, NTHR = WM * WN * 32;
  constexpr uint32_t STAGE_BYTES = (uint32_t)((BM + BN) * BK);
  constexpr uint32_t RING_BYTES = (uint32_t)ST * STAGE_BYTES;
  constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  constexpr int MI = WARP_M / 16, NJ = WARP_N / 8;
  constexpr int NP = ((BM + BN) * 4) / NTHR;
  static_assert(WARP_M % 16 == 0 && WARP_N % 16 == 0, "warp tile multiples");
  static_assert(!SWIGLU || WARP_N == 64, "SwiGLU pairs 32a + 32b per warp");
  static_assert(((BM + BN) * 4) % NTHR == 0, "exact cp.async pieces");

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smBase = su32(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp % WM, wn = warp / WM;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, kc = K >> 6;
  const int c16 = tid & 3;
  uint32_t smDst[NP];
  const int8_t* gPtr[NP];
  bool valid[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    const int piece = tid + NTHR * p, row = piece >> 2;
    smDst[p] = smBase + (uint32_t)sw64(row, c16);
    if (row < BM) {
      const int r = m0 + row;
      valid[p] = (r < rows);
      gPtr[p] = x + (size_t)(valid[p] ? r : 0) * K + (c16 << 4);
    } else {
      valid[p] = true;
      gPtr[p] = wt + (size_t)(n0 + row - BM) * K + (c16 << 4);
    }
  }
  uint32_t wrOff = 0u, rdOff = 0u;
  auto issueNext = [&]() {
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      cp16(smDst[p] + wrOff, gPtr[p], valid[p]);
      gPtr[p] += BK;
    }
    wrOff += STAGE_BYTES;
    if (wrOff == RING_BYTES) wrOff = 0u;
  };

  int acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

  const int aRow0 = wm * WARP_M + (lane & 15), aC16 = (lane >> 4);
  const int bRow0 = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3), bC16 = ((lane >> 3) & 1);
  // ((row + 16) >> 1) & 3 == (row >> 1) & 3, so advancing by 16 rows in sw64 is an exact +1024 B immediate offset.
  const uint32_t aSm0 = smBase + (uint32_t)sw64(aRow0, aC16);
  const uint32_t aSm1 = smBase + (uint32_t)sw64(aRow0, 2 + aC16);
  const uint32_t bSm0 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, bC16);
  const uint32_t bSm1 = smBase + (uint32_t)(BM * BK) + (uint32_t)sw64(bRow0, 2 + bC16);

#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { if (s < kc) issueNext(); cp_commit(); }
  for (int k = 0; k < kc; ++k) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (k + ST - 1 < kc) issueNext();
    cp_commit();

    uint32_t a0[MI][4], a1[MI][4], b[2][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) ldsm4(a0[i], aSm0 + rdOff + (uint32_t)(i * 1024));
    ldsm4(b[0], bSm0 + rdOff);
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      if (jj + 1 < NJ / 2) {
        ldsm4(b[(jj + 1) & 1], bSm0 + rdOff + (uint32_t)((jj + 1) * 1024));
      } else {
#pragma unroll
        for (int i = 0; i < MI; ++i) ldsm4(a1[i], aSm1 + rdOff + (uint32_t)(i * 1024));
        ldsm4(b[(jj + 1) & 1], bSm1 + rdOff);
      }
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a0[i], b[jj & 1][0], b[jj & 1][1]);
        mmaS8(acc[i][2 * jj + 1], a0[i], b[jj & 1][2], b[jj & 1][3]);
      }
    }
    constexpr int B1_START = (NJ / 2) & 1;
#pragma unroll
    for (int jj = 0; jj < NJ / 2; ++jj) {
      const int cur = (B1_START + jj) & 1;
      if (jj + 1 < NJ / 2) ldsm4(b[cur ^ 1], bSm1 + rdOff + (uint32_t)((jj + 1) * 1024));
#pragma unroll
      for (int i = 0; i < MI; ++i) {
        mmaS8(acc[i][2 * jj], a1[i], b[cur][0], b[cur][1]);
        mmaS8(acc[i][2 * jj + 1], a1[i], b[cur][2], b[cur][3]);
      }
    }
    rdOff += STAGE_BYTES;
    if (rdOff == RING_BYTES) rdOff = 0u;
  }
  cp_wait<0>();
  __syncthreads();

  const int g = lane >> 2, q = 2 * (lane & 3);
  constexpr int OUT_W = SWIGLU ? (WARP_N / 2) : WARP_N;
  constexpr int LDO = OUT_W * 2 + 16;
  static_assert((size_t)(WM * WN) * 16 * LDO <= (size_t)RING_BYTES, "epilogue fits in SMEM ring");
  uint8_t* Os = smem + (size_t)warp * 16 * LDO;

  if constexpr (SWIGLU) {
    float2 sa[4], sb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int na = n0 + wn * 64 + j * 8 + q;
      sa[j] = *reinterpret_cast<const float2*>(wSc + na);
      sb[j] = *reinterpret_cast<const float2*>(wSc + na + 32);
    }
#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int r0 = m0 + wm * WARP_M + i * 16 + g;
      const float xs0 = (r0 < rows) ? xSc[r0] : 0.f;
      const float xs1 = (r0 + 8 < rows) ? xSc[r0 + 8] : 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float a0_ = (float)acc[i][j][0] * (xs0 * sa[j].x);
        const float a1_ = (float)acc[i][j][1] * (xs0 * sa[j].y);
        const float a2_ = (float)acc[i][j][2] * (xs1 * sa[j].x);
        const float a3_ = (float)acc[i][j][3] * (xs1 * sa[j].y);
        const float b0_ = (float)acc[i][j + 4][0] * (xs0 * sb[j].x);
        const float b1_ = (float)acc[i][j + 4][1] * (xs0 * sb[j].y);
        const float b2_ = (float)acc[i][j + 4][2] * (xs1 * sb[j].x);
        const float b3_ = (float)acc[i][j + 4][3] * (xs1 * sb[j].y);
        *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2)       = packH2(a0_ * sigm(a0_) * b0_, a1_ * sigm(a1_) * b1_);
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) = packH2(a2_ * sigm(a2_) * b2_, a3_ * sigm(a3_) * b3_);
      }
      __syncwarp();
      const int rb = r0 - g;
      const int hc0 = blockIdx.x * (BN / 2) + wn * 32;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32, orow = p >> 2, oc = (p & 3) * 16;
        if (rb + orow < rows)
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * ldy + hc0) * 2 + oc) =
              *reinterpret_cast<const uint4*>(Os + orow * LDO + oc);
      }
      __syncwarp();
    }
  } else {
    float2 sc[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const float2 v = *reinterpret_cast<const float2*>(wSc + n0 + wn * WARP_N + j * 8 + q);
      sc[j] = make_float2(v.x * alpha, v.y * alpha);
    }
#pragma unroll
    for (int i = 0; i < MI; ++i) {
      const int r0 = m0 + wm * WARP_M + i * 16 + g;
      const float xs0 = (r0 < rows) ? xSc[r0] : 0.f;
      const float xs1 = (r0 + 8 < rows) ? xSc[r0 + 8] : 0.f;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const float y0 = (float)acc[i][j][0] * (xs0 * sc[j].x);
        const float y1 = (float)acc[i][j][1] * (xs0 * sc[j].y);
        const float y2 = (float)acc[i][j][2] * (xs1 * sc[j].x);
        const float y3 = (float)acc[i][j][3] * (xs1 * sc[j].y);
        *reinterpret_cast<uint32_t*>(Os + g * LDO + (j * 8 + q) * 2)       = packH2(y0, y1);
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + (j * 8 + q) * 2) = packH2(y2, y3);
      }
      __syncwarp();
      const int rb = r0 - g;
      const int oc0 = n0 + wn * WARP_N;
      constexpr int CHUNKS_PER_ROW = OUT_W / 8;
      constexpr int ST_ITERS = (16 * CHUNKS_PER_ROW) / 32;
#pragma unroll
      for (int k = 0; k < ST_ITERS; ++k) {
        const int p = lane + k * 32, orow = p / CHUNKS_PER_ROW, oc = (p % CHUNKS_PER_ROW) * 16;
        if (rb + orow < rows)
          *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(rb + orow) * ldy + oc0) * 2 + oc) =
              *reinterpret_cast<const uint4*>(Os + orow * LDO + oc);
      }
      __syncwarp();
    }
  }
#else
  (void)x; (void)xSc; (void)wt; (void)wSc; (void)out; (void)rows; (void)K; (void)N; (void)ldy; (void)alpha;
  __trap();
#endif
}

inline int smCount() {
  static const int sms = [] {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return sms;
}

#ifndef LF_DIFF_I8_ROOM
#define LF_DIFF_I8_ROOM 1
#endif

inline bool active() {
#if LF_DIFF_I8_SM80
  if (!(bf16Kernels() && int8Asked() && !DENOISER16 && ccOf() >= 80 && ccOf() < 89)) return false;
#if LF_DIFF_I8_ROOM
  // Replace coarse !SCRATCH_DIRECT (set from the trunk's pair size) with a real free-VRAM check for
  // diffusion INT8 activation buffers + packed weights (~180-220 MB across 24 blocks), keeping a
  // constant request size so ROOM_ANSWERED matches between eager step 1 and captured step 2.
  return !SCRATCH_DIRECT || roomFor((size_t)256 << 20, { "dt.i8q", "dt.i8o", "dt.i8t", "dt.i8g" });
#else
  return !SCRATCH_DIRECT;
#endif
#else
  return false;
#endif
}

inline void quantRow(const half* x, int8_t* out8, float* outSc, int rows, int K) {
  if (rows <= 0) return;
  const unsigned grid = (unsigned)((rows + 3) / 4);
  if (K == 768) quantRowI8K<768><<<grid, 128, 0, STREAM>>>(x, out8, outSc, rows);
  else if (K == 1536) quantRowI8K<1536><<<grid, 128, 0, STREAM>>>(x, out8, outSc, rows);
  else quantRowI8GenK<0><<<grid, 128, 0, STREAM>>>(x, out8, outSc, rows, K);
}

struct PackedW {
  int8_t* w8 = nullptr;
  float* sc = nullptr;
};

inline const PackedW* packedWeight(const half* wPtr, int K, int N, bool swiglu, int I) {
  using Key = std::tuple<const half*, int, int, int>;
  static LF_TLS std::map<Key, PackedW> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w8) CK(lfFree(kv.second.w8));
        if (kv.second.sc) CK(lfFree(kv.second.sc));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key(wPtr, K, N, swiglu ? I : 0);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;
  const size_t wBytes = (size_t)N * K, scBytes = (size_t)N * sizeof(float);
  if (!roomFor(wBytes + scBytes)) return nullptr;
  PackedW e;
  if (keptMalloc(&e.w8, wBytes) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  if (keptMalloc(&e.sc, scBytes) != cudaSuccess) {
    cudaGetLastError();
    CK(lfFree(e.w8));
    return nullptr;
  }
  if (swiglu) packWeightI8K<true><<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w8, e.sc, K, N, I);
  else        packWeightI8K<false><<<(unsigned)N, 256, 0, STREAM>>>(wPtr, e.w8, e.sc, K, N, 0);
  return &(cache[key] = e);
}

inline bool ensureAttrs(bool bigSmem) {
  static LF_TLS bool setBig = false, setSmall = false;
  if (bigSmem) {
    if (setBig) return true;
    if (capturingNow()) return false;
    smemAttrNamed((diffI8K<128, 128, 4, 2, 4, false, 2>), (size_t)4 * 256 * 64, "diffi8::128x128_st4");
    smemAttrNamed((diffI8K<128, 128, 4, 2, 4, true, 2>),  (size_t)4 * 256 * 64, "diffi8::128x128_sw_st4");
    smemAttrNamed((diffI8K<128, 64, 4, 1, 4, false, 3>),  (size_t)4 * 192 * 64, "diffi8::128x64_st4");
    smemAttrNamed((diffI8K<64, 64, 2, 2, 4, false, 4>),   (size_t)4 * 128 * 64, "diffi8::64x64_st4");
    setBig = true;
    return true;
  }
  if (setSmall) return true;
  if (capturingNow()) return false;
  smemAttrNamed((diffI8K<128, 128, 4, 2, 3, false, 2>), (size_t)3 * 256 * 64, "diffi8::128x128_st3");
  smemAttrNamed((diffI8K<128, 128, 4, 2, 3, true, 2>),  (size_t)3 * 256 * 64, "diffi8::128x128_sw_st3");
  smemAttrNamed((diffI8K<128, 64, 4, 1, 4, false, 2>),  (size_t)4 * 192 * 64, "diffi8::128x64_st4s");
  smemAttrNamed((diffI8K<64, 64, 2, 2, 4, false, 3>),   (size_t)4 * 128 * 64, "diffi8::64x64_st4s");
  setSmall = true;
  return true;
}

// Prepare (validate + ensure SMEM attrs + lazily pack weights outside capture) BEFORE AdaLN so fused INT8 AdaLN
// is armed only when the subsequent INT8 IMMA kernel is guaranteed to run.
inline const PackedW* prepareLinear(const half* wPtr, int rows, int K, int N, const void* x16, const void* x8, const void* out) {
  if (!active() || rows < 64 || K <= 0 || (K & 63) != 0 || N <= 0 || (N & 127) != 0) return nullptr;
  if (!wPtr || !x16 || !x8 || !out || (((uintptr_t)x16 | (uintptr_t)x8 | (uintptr_t)out) & 15) != 0) return nullptr;
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  if (!bigSmem && !smHolds(2, (size_t)3 * 256 * 64)) return nullptr;
  if (!ensureAttrs(bigSmem)) return nullptr;
  return packedWeight(wPtr, K, N, false, 0);
}

inline const PackedW* prepareUpSwiglu(const half* w1Ptr, int rows, int C, int I, const void* x16, const void* x8, const void* gated) {
  if (!active() || rows < 64 || C <= 0 || (C & 63) != 0 || I <= 0 || (I & 63) != 0) return nullptr;
  if (!w1Ptr || !x16 || !x8 || !gated || (((uintptr_t)x16 | (uintptr_t)x8 | (uintptr_t)gated) & 15) != 0) return nullptr;
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  if (!bigSmem && !smHolds(2, (size_t)3 * 256 * 64)) return nullptr;
  if (!ensureAttrs(bigSmem)) return nullptr;
  return packedWeight(w1Ptr, C, 2 * I, true, I);
}

// Launch prepared INT8 IMMA Linear: out [rows, N] = alpha * X [rows, K] * W [K, N].
// If x8Ready is false, quantizes x16 -> (x8, xSc) first.
inline void launchLinear(const PackedW* pw, const half* x16, int8_t* x8, float* xSc, bool x8Ready,
                         half* out, int rows, int K, int N, float alpha = 1.f) {
  if (!x8Ready) quantRow(x16, x8, xSc, rows, K);
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);

  // Straggler-aware tile selection across 128x128 (8w), 128x64 (4w), and 64x64 (4w).
  const int sms = smCount();
  auto tileCost = [&](int bm, int bn, float effFull, float effLow) -> float {
    const int ctas = (N / bn) * ((rows + bm - 1) / bm);
    const int maxPerSm = (ctas + sms - 1) / sms;
    const float eff = (maxPerSm >= 2) ? effFull : effLow;
    return (float)(maxPerSm * bm * bn) / eff;
  };
  const float c128 = tileCost(128, 128, 1.00f, 0.82f);
  const float c128x64 = tileCost(128, 64, 0.92f, 0.68f);
  const float c64 = tileCost(64, 64, 0.76f, 0.55f);

  if (c128 <= c128x64 && c128 <= c64) {
    const dim3 g((unsigned)(N / 128), (unsigned)((rows + 127) / 128));
    if (bigSmem)
      diffI8K<128, 128, 4, 2, 4, false, 2><<<g, 256, (size_t)4 * 256 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, N, alpha);
    else
      diffI8K<128, 128, 4, 2, 3, false, 2><<<g, 256, (size_t)3 * 256 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, N, alpha);
  } else if (c128x64 <= c64) {
    const dim3 g((unsigned)(N / 64), (unsigned)((rows + 127) / 128));
    if (bigSmem)
      diffI8K<128, 64, 4, 1, 4, false, 3><<<g, 128, (size_t)4 * 192 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, N, alpha);
    else
      diffI8K<128, 64, 4, 1, 4, false, 2><<<g, 128, (size_t)4 * 192 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, N, alpha);
  } else {
    const dim3 g((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
    if (bigSmem)
      diffI8K<64, 64, 2, 2, 4, false, 4><<<g, 128, (size_t)4 * 128 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, N, alpha);
    else
      diffI8K<64, 64, 2, 2, 4, false, 3><<<g, 128, (size_t)4 * 128 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, out, rows, K, N, N, alpha);
  }
}

// Launch prepared fused INT8 IMMA 2-branch SwiGLU Up: gated [rows, I] = silu(X W1a) * (X W1b), W1 [C, 2*I].
inline void launchUpSwiglu(const PackedW* pw, const half* x16, int8_t* x8, float* xSc, bool x8Ready,
                           half* gated, int rows, int C, int I) {
  if (!x8Ready) quantRow(x16, x8, xSc, rows, C);
  const bool bigSmem = smHolds(2, (size_t)4 * 256 * 64);
  const int N = 2 * I;
  const dim3 g((unsigned)(N / 128), (unsigned)((rows + 127) / 128));
  if (bigSmem)
    diffI8K<128, 128, 4, 2, 4, true, 2><<<g, 256, (size_t)4 * 256 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, gated, rows, C, N, I, 1.f);
  else
    diffI8K<128, 128, 4, 2, 3, true, 2><<<g, 256, (size_t)3 * 256 * 64, STREAM>>>(x8, xSc, pw->w8, pw->sc, gated, rows, C, N, I, 1.f);
}

inline bool runLinear(const half* x16, int8_t* x8, float* xSc, bool x8Ready,
                      const half* wPtr, half* out, int rows, int K, int N, float alpha = 1.f) {
  const PackedW* pw = prepareLinear(wPtr, rows, K, N, x8Ready ? (const void*)x8 : (const void*)x16, x8, out);
  if (!pw) return false;
  launchLinear(pw, x16, x8, xSc, x8Ready, out, rows, K, N, alpha);
  return true;
}

#undef DI8_DEV
}  // namespace diffi8
