// trimul_mx_rhad64.cuh - CuBeans Micro-Scaled BK=128 Rademacher-Had64 INT8 Triangle Contraction (sm_80/86).
//
// Discovered via 1,500-evaluation open-ended Bitter Lesson evolution on real OpenBind-0 pairformer
// activations (cbean_trimul_mx_evo.py) and validated on 6 held-out full [128, 1008, 1008] r2/r3 dumps:
//   - Post-gate TriMul activations A = proj * sigmoid(gate) have nonzero mean, so plain Had64 (#869)
//     concentrates DC energy into bin 0 at 8x amplitude, losing ~3 bits of INT8 dynamic range.
//   - Deterministic +/-1 Rademacher sign-flip before Had64 (Q_64 = D_64 * H_64, exact orthogonal
//     Q_64 * Q_64^T = I_64) paired with BK=128 FP32 micro-block scales cuts worst post-LayerNorm
//     relative error 3.7x-4.0x vs #869 (0.0066 vs 0.0245) and 8x vs plain INT8 (0.0524).
//   - Fused 3-stage cp.async 128x128 mma.m16n8k32 GEMM writes BF16 directly (zero int32 temp buffer,
//     2.8x less scratch VRAM than #869) and handles both outgoing (A @ B^T) and incoming (B^T @ A).
//
// Opt-in behind LF_TRI_MX_RHAD64_I8=0 (default OFF), runtime-gated on --approx && int8Asked() && sm_80/86.
// Zero runtime env vars, 0 B stack/spills across sm_75/80/86, CUDA-Graph safe, LDD_LIBCUDA=0.
// Formal Bean spec: af3/src/bean/trimul_mx_rhad64_i8.bean.
#pragma once
#if defined(__CUDACC__)
#include "kshard.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#ifndef LF_TRI_MX_RHAD64_I8
#define LF_TRI_MX_RHAD64_I8 0
#endif
#if (LF_TRI_MX_RHAD64_I8 && defined(LF_AF3_MAIN_TU)) || defined(LF_TRI_MX_RHAD64_HOST_TEST)
// Padded plane size, not the input length. Keep SM86/87 independent.
#ifndef LF_TRI_MX_RHAD64_MIN_NP_SM80
#define LF_TRI_MX_RHAD64_MIN_NP_SM80 256
#endif
// Opt-in Bitter Lesson scale-norm dead-channel skip (M0=0): 0 off, 1 on (thr = LF_TRI_MX_M0_THR / 1000.f).
#ifndef LF_TRI_MX_M0
#define LF_TRI_MX_M0 0
#endif
#ifndef LF_TRI_MX_M0_THR
#define LF_TRI_MX_M0_THR 50
#endif

// Opt-in Bitter Lesson Round 3 evolved Rademacher-Had64 sign mask (0 off, 1 on):
// replaces RHAD64_SIGN with 0x5d20746cb8cf79ceULL (zero extra instructions/regs/SMEM).
#ifndef LF_TRI_MX_RHAD_2ST
#define LF_TRI_MX_RHAD_2ST 0
#endif
#if LF_TRI_MX_RHAD_2ST != 0 && LF_TRI_MX_RHAD_2ST != 1
#error "LF_TRI_MX_RHAD_2ST must be 0 or 1"
#endif

namespace trimul_mx_rhad64 {

#if LF_TRI_MX_RHAD_2ST
// Bit-exact equivalent of perm_xor(44) -> sign(0xfc8bec9702d5c647) -> wht64
// (P_44 commutes with Hadamard up to output column signs that cancel in abs/quant).
static constexpr uint64_t RHAD64_SIGN = 0x5d20746cb8cf79ceULL;
#else
static constexpr uint64_t RHAD64_SIGN = 0x965a3c69a5c3695aULL;
#endif
static constexpr uint32_t STAGE_BYTES = 17408u; // 8192 A + 8192 B + 512 sA (f32) + 512 sB (f32)
static constexpr uint32_t OFF_B       = 8192u;
static constexpr uint32_t OFF_SA      = 16384u;
static constexpr uint32_t OFF_SB      = 16896u;
static constexpr uint32_t SMEM_BYTES  = STAGE_BYTES * 3u; // 52,224 B (51.0 KB)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t sptr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void imma16832(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sw64b(int r, int c16) {
    // Spread each eight-row ldmatrix group over all eight 16-byte
    // stripes. The 64-byte stride already selects a half via r & 1.
    return (uint32_t)(r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4));
}
__device__ __forceinline__ uint32_t pack4_s8(float a, float b, float c, float d, float s) {
  const uint32_t b0 = __float_as_uint(fmaf(a, s, 12582912.f));
  const uint32_t b1 = __float_as_uint(fmaf(b, s, 12582912.f));
  const uint32_t b2 = __float_as_uint(fmaf(c, s, 12582912.f));
  const uint32_t b3 = __float_as_uint(fmaf(d, s, 12582912.f));
  return __byte_perm(__byte_perm(b0, b1, 0x0040), __byte_perm(b2, b3, 0x0040), 0x5410);
}
__device__ __forceinline__ void wht8_r(float (&v)[8]) {
  auto bf = [](float& a, float& b) { const float t = a + b; b = a - b; a = t; };
  bf(v[0], v[1]); bf(v[2], v[3]); bf(v[4], v[5]); bf(v[6], v[7]);
  bf(v[0], v[2]); bf(v[1], v[3]); bf(v[4], v[6]); bf(v[5], v[7]);
  bf(v[0], v[4]); bf(v[1], v[5]); bf(v[2], v[6]); bf(v[3], v[7]);
}
#endif

// Coalesced zero-__syncthreads() Outgoing RHad64 + BK=128 FP32-scale INT8 Quantizer.
// Grid: x = Npad / 32 (32 contiguous rows/CTA), y = nk = ceil(Kpad / 128), z = cc.
#if defined(__CUDACC__)
__global__ void __launch_bounds__(256)
quantOutRHad64_128K(const __nv_bfloat16* __restrict__ X,
                    int8_t* __restrict__ Q,
                    float* __restrict__ S,
                    int C, int N, int strideN, int Npad, int Kpad
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
                    , const uint8_t* __restrict__ onlyIf = nullptr
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
                    , const uint8_t* __restrict__ deadCh = nullptr
#endif
                    )
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
  if (onlyIf && !onlyIf[0]) {
    return;
  }
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
  if (deadCh && deadCh[(int)blockIdx.z]) {
    return;
  }
#endif
  const int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
  const int sub = (int)(threadIdx.x & 7);
  const int kb  = (int)blockIdx.y;
  const int c   = (int)blockIdx.z;
  const int nk  = (Kpad + 127) >> 7;
  if (row >= Npad || c >= C || kb >= nk) return;

  const __nv_bfloat16* xRow = (row < N) ? (X + ((size_t)c * (size_t)N + (size_t)row) * (size_t)strideN) : nullptr;
  int8_t* qRow = Q + ((size_t)c * (size_t)Npad + (size_t)row) * (size_t)Kpad;
  const uint32_t s8 = (uint32_t)((RHAD64_SIGN >> (sub * 8)) & 0xffu);

  auto loadRHad64 = [&](int kBase, float (&v)[8]) {
    const int k0 = kBase + (sub << 3);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = 0.f;
    }
    if (xRow && k0 < N) {
      const __nv_bfloat16* xp = xRow + k0;
      if (k0 + 8 <= N && (((uintptr_t)xp & 15u) == 0u)) {
        const uint4 u = *reinterpret_cast<const uint4*>(xp);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
      } else {
        for (int i = 0; i < 8; ++i) {
          if (k0 + i < N) {
            v[i] = __bfloat162float(xp[i]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((s8 >> i) & 1u) {
        v[i] = -v[i];
      }
    }
    wht8_r(v);
#pragma unroll
    for (int m = 1; m <= 4; m <<= 1) {
      const bool hi = (sub & m) != 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float o = __shfl_xor_sync(0xffffffffu, v[i], m, 8);
        v[i] = hi ? (o - v[i]) : (v[i] + o);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= 0.125f;
    }
  };

  const int kBase0 = kb * 128;
  const int kBase1 = kBase0 + 64;
  const bool has1  = (kBase1 < Kpad);
  float v0[8], v1[8];
  loadRHad64(kBase0, v0);
  uint32_t uMax = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uMax = max(uMax, __float_as_uint(v0[i]) & 0x7fffffffu);
  }
  if (has1) {
    loadRHad64(kBase1, v1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uMax = max(uMax, __float_as_uint(v1[i]) & 0x7fffffffu);
    }
  }
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 4, 8));
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 2, 8));
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 1, 8));
  const bool nonFin = (uMax >= 0x7f800000u);
  const float mx = __uint_as_float(uMax);
  const bool ok = (!nonFin && uMax > 0x0d800000u);
  const float scF   = nonFin ? __int_as_float(0x7fc00000) : (ok ? (mx * (1.f / 127.f)) : 0.f);
  const float invSc = ok ? (127.f / mx) : 0.f;
  if (sub == 0) {
    S[((size_t)c * (size_t)nk + (size_t)kb) * (size_t)Npad + (size_t)row] = scF;
  }

  uint2 q0 = make_uint2(0u, 0u);
  if (ok) {
    q0.x = pack4_s8(v0[0], v0[1], v0[2], v0[3], invSc);
    q0.y = pack4_s8(v0[4], v0[5], v0[6], v0[7], invSc);
  }
  *reinterpret_cast<uint2*>(qRow + kBase0 + (sub << 3)) = q0;
  if (has1) {
    uint2 q1 = make_uint2(0u, 0u);
    if (ok) {
      q1.x = pack4_s8(v1[0], v1[1], v1[2], v1[3], invSc);
      q1.y = pack4_s8(v1[4], v1[5], v1[6], v1[7], invSc);
    }
    *reinterpret_cast<uint2*>(qRow + kBase1 + (sub << 3)) = q1;
  }
#else
  (void)X; (void)Q; (void)S; (void)C; (void)N; (void)strideN; (void)Npad; (void)Kpad;
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
  (void)onlyIf;
#endif
#endif
}
#else
;
#endif

// Coalesced SMEM-transposed Incoming RHad64 + BK=128 FP32-scale INT8 Quantizer.
// Transpose 128 x 32 inputs via adjacent BF16 pairs in 8 KiB, then run RHad64 along k.
// Grid: x = Npad / 32, y = nk = ceil(Kpad / 128), z = cc.
__global__ void __launch_bounds__(256)
quantInRHad64_128K(const __nv_bfloat16* __restrict__ X,
                   int8_t* __restrict__ Q,
                   float* __restrict__ S,
                   int C, int N, int strideN, int Npad, int Kpad
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
                   , const uint8_t* __restrict__ onlyIf = nullptr
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
                   , const uint8_t* __restrict__ deadCh = nullptr
#endif
                   )
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
  if (onlyIf && !onlyIf[0]) {
    return;
  }
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
  if (deadCh && deadCh[(int)blockIdx.z]) {
    return;
  }
#endif
  const int cBase = (int)blockIdx.x * 32;
  const int kb    = (int)blockIdx.y;
  const int c     = (int)blockIdx.z;
  const int tid   = (int)threadIdx.x;
  const int nk    = (Kpad + 127) >> 7;
  if (cBase >= Npad || c >= C || kb >= nk) return;

  __shared__ __align__(16) __nv_bfloat162 sm[32][64];
  const __nv_bfloat16* xHead = X + (size_t)c * (size_t)N * (size_t)strideN;
  const int kBase0 = kb * 128;
  const int kBase1 = kBase0 + 64;
  const bool has1  = (kBase1 < Kpad);
  const int kLen   = has1 ? 128 : 64;

  const int c4  = tid & 3;
  const int lc0 = c4 << 3;
  const int gC8 = cBase + lc0;
  const int r0  = tid >> 2;

  // Keep pairs of k rows in one thread. Each warp writes eight row
  // pairs for each of four column groups to distinct 32-bit banks.
  if (2 * r0 < kLen) {
    alignas(16) __nv_bfloat16 rows[2][8];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int gk = kBase0 + 2 * r0 + it;
      __nv_bfloat16* tmp = rows[it];
      if (gk < N && gC8 + 8 <= N) {
        const __nv_bfloat16* xp = xHead + (size_t)gk * (size_t)strideN + (size_t)gC8;
        if (((uintptr_t)xp & 15u) == 0u) {
          *reinterpret_cast<uint4*>(tmp) = *reinterpret_cast<const uint4*>(xp);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            tmp[j] = xp[j];
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          tmp[j] = (gk < N && gC8 + j < N)
                       ? xHead[(size_t)gk * (size_t)strideN + (size_t)(gC8 + j)]
                       : __float2bfloat16(0.f);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sm[lc0 + j][r0 ^ (c4 << 3)] = __halves2bfloat162(rows[0][j], rows[1][j]);
    }
  }
  __syncthreads();

  const int lc   = tid >> 3;
  const int sub  = tid & 7;
  const int gCol = cBase + lc;
  const uint32_t s8 = (uint32_t)((RHAD64_SIGN >> (sub * 8)) & 0xffu);

  auto smRHad64 = [&](int kOffBase, float (&v)[8]) {
    // Undo the same permutation on 16-byte boundaries.
    const int pair = ((kOffBase >> 1) + (sub << 2)) ^ ((lc >> 3) << 3);
    alignas(16) __nv_bfloat162 packed[4];
    *reinterpret_cast<uint4*>(packed) = *reinterpret_cast<const uint4*>(&sm[lc][pair]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 x = __bfloat1622float2(packed[i]);
      v[2 * i] = x.x;
      v[2 * i + 1] = x.y;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((s8 >> i) & 1u) {
        v[i] = -v[i];
      }
    }
    wht8_r(v);
#pragma unroll
    for (int m = 1; m <= 4; m <<= 1) {
      const bool hi = (sub & m) != 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float o = __shfl_xor_sync(0xffffffffu, v[i], m, 8);
        v[i] = hi ? (o - v[i]) : (v[i] + o);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= 0.125f;
    }
  };

  float v0[8], v1[8];
  smRHad64(0, v0);
  uint32_t uMax = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uMax = max(uMax, __float_as_uint(v0[i]) & 0x7fffffffu);
  }
  if (has1) {
    smRHad64(64, v1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uMax = max(uMax, __float_as_uint(v1[i]) & 0x7fffffffu);
    }
  }
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 4, 8));
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 2, 8));
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 1, 8));
  const bool nonFin = (uMax >= 0x7f800000u);
  const float mx = __uint_as_float(uMax);
  const bool ok = (!nonFin && uMax > 0x0d800000u);
  const float scF   = nonFin ? __int_as_float(0x7fc00000) : (ok ? (mx * (1.f / 127.f)) : 0.f);
  const float invSc = ok ? (127.f / mx) : 0.f;
  if (sub == 0) {
    S[((size_t)c * (size_t)nk + (size_t)kb) * (size_t)Npad + (size_t)gCol] = scF;
  }

  int8_t* qRow = Q + ((size_t)c * (size_t)Npad + (size_t)gCol) * (size_t)Kpad;
  uint2 q0 = make_uint2(0u, 0u);
  if (ok) {
    q0.x = pack4_s8(v0[0], v0[1], v0[2], v0[3], invSc);
    q0.y = pack4_s8(v0[4], v0[5], v0[6], v0[7], invSc);
  }
  *reinterpret_cast<uint2*>(qRow + kBase0 + (sub << 3)) = q0;
  if (has1) {
    uint2 q1 = make_uint2(0u, 0u);
    if (ok) {
      q1.x = pack4_s8(v1[0], v1[1], v1[2], v1[3], invSc);
      q1.y = pack4_s8(v1[4], v1[5], v1[6], v1[7], invSc);
    }
    *reinterpret_cast<uint2*>(qRow + kBase1 + (sub << 3)) = q1;
  }
#else
  (void)X; (void)Q; (void)S; (void)C; (void)N; (void)strideN; (void)Npad; (void)Kpad;
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
  (void)onlyIf;
#endif
#endif
}
#else
;
#endif

// 3-Stage cp.async 128x128 8-warp (4x2) Micro-Scaled BK=128 INT8 GEMM with fused FP32 rescale + BF16 epilogue.
// Dynamic SMEM: 52,224 B (3 stages x 17,408 B). 0 B stack/spills on sm_80/86.
#if LF_TRI_MX_M0
// 2-stage coalesced BK=128 scale-norm approximate dead-channel classifier (100% CUDA-Graph & NaN/overflow-safe!):
// Stage 1: <<<C, 256>>> reduces per-channel ||SA[c]||_2, ||SB[c]||_2 across all SMs.
// Uses reciprocal-rescaling-invariant product ||SA[c]||_2 * ||SB[c]||_2 (via double/finite check)
// and excludes any channel with nonfinite input/alpha, nonfinite squared/product reduction, OR
// pr * max(1.0, |alpha|) >= 2^105 (Cauchy-Schwarz + 128*128^2 = 2^21 bound leaving unrounded sum < 2^126)
// from both skipping and max computation (PLUMB #1690 & KITE #8231113939 reviews!).
// Note: when C <= 32, chunkOf(C, np) == C even for np > 1536, so C <= 32 stays classified up to np <= 6144;
// for 32 < C <= 128, classification runs up to np <= 1536.
__global__ void __launch_bounds__(256)
scaleNormReduceK(const float* __restrict__ sA, const float* __restrict__ sB,
                 float* __restrict__ mOut, uint8_t* __restrict__ nfOut, int lenPerC, float alpha
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
                 , const uint8_t* __restrict__ onlyIf = nullptr
#endif
                 )
#if LF_OWN(3)
{
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
  if (onlyIf && !onlyIf[0]) {
    return;
  }
#endif
  const int c = (int)blockIdx.x;
  const float* pa = sA + (size_t)c * (size_t)lenPerC;
  const float* pb = sB + (size_t)c * (size_t)lenPerC;
  double ea = 0.0, eb = 0.0;
  int nf = 0;
  for (int i = (int)threadIdx.x; i < lenPerC; i += 256) {
    const float va = pa[i], vb = pb[i];
    if (!isfinite(va) || !isfinite(vb)) { nf = 1; }
    ea += (double)va * (double)va;
    eb += (double)vb * (double)vb;
  }
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    ea += __shfl_xor_sync(~0u, ea, o);
    eb += __shfl_xor_sync(~0u, eb, o);
    nf |= __shfl_xor_sync(~0u, nf, o);
  }
  __shared__ double smA[8], smB[8];
  __shared__ int smNF[8];
  const int w = (int)threadIdx.x >> 5;
  const int l = (int)threadIdx.x & 31;
  if (l == 0) { smA[w] = ea; smB[w] = eb; smNF[w] = nf; }
  __syncthreads();
  if (threadIdx.x == 0) {
    double tA = 0.0, tB = 0.0;
    int tNF = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { tA += smA[i]; tB += smB[i]; tNF |= smNF[i]; }
    const double nA = sqrt(tA);
    const double nB = sqrt(tB);
    const double pr = nA * nB;
    const double aAbs = fabs((double)alpha);
    const double aMax = (aAbs > 1.0) ? aAbs : 1.0;
    const float mf = (float)pr;
    const int bad = (tNF != 0) || !isfinite(alpha) || !isfinite(tA) || !isfinite(tB) ||
                    !isfinite(pr) || !isfinite(mf) || (pr * aMax >= 0x1p105);
    mOut[c] = bad ? 0.f : mf;
    nfOut[c] = (uint8_t)(bad ? 1u : 0u);
  }
}
#else
;
#endif

__global__ void __launch_bounds__(256)
scaleNormMarkK(const float* __restrict__ mIn, const uint8_t* __restrict__ nfIn,
               uint8_t* __restrict__ deadCh, int C, float thr
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
               , const uint8_t* __restrict__ onlyIf = nullptr
#endif
               )
#if LF_OWN(3)
{
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
  if (onlyIf && !onlyIf[0]) {
    return;
  }
#endif
  __shared__ float smM[256];
  const int c = (int)threadIdx.x;
  const float m = (c < C && !nfIn[c] && isfinite(mIn[c])) ? mIn[c] : 0.f;
  if (c < 256) { smM[c] = m; }
  __syncthreads();
  float mx = 0.f;
  for (int j = 0; j < C; ++j) { mx = fmaxf(mx, smM[j]); }
  if (c < C) {
    // mIn holds the product ||SA[c]||_2 * ||SB[c]||_2 (quadratic in operand magnitude),
    // so apply thr^2 to keep thr in linear-scale units (thr=0.05 == 5% geometric-mean norm).
    const double cut = (double)thr * (double)thr * (double)mx;
    deadCh[c] = (!nfIn[c] && isfinite(mx) && mx > 0.f && thr > 0.f && (double)m < cut) ? 1u : 0u;
  }
}
#else
;
#endif
#endif

__global__ void __launch_bounds__(256, 1)
triMx128x128_3st_128K(const int8_t* __restrict__ A,
                      const int8_t* __restrict__ B,
                      const float* __restrict__ sA,
                      const float* __restrict__ sB,
                      __nv_bfloat16* __restrict__ Y,
                      int C, int N, int strideY, int Npad, int Kpad, float alpha
#if LF_TRI_MX_M0 || (defined(LF_TRI_JLM0) && LF_TRI_JLM0)
                      , const uint8_t* __restrict__ deadCh = nullptr
#endif
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
                      , const uint8_t* __restrict__ onlyIf = nullptr
#endif
                      )
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
  if (onlyIf && !onlyIf[0]) {
    return;
  }
#endif
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t sb = sptr(smem);

  const int nM = Npad / 128;
  const int nN = Npad / 128;
  const int flat = (int)blockIdx.x;
  const int grp = 4;
  const int grpSize = grp * nN;
  const int gId = flat / grpSize;
  const int firstM = gId * grp;
  const int gM = min(grp, nM - firstM);
  const int rem = flat - gId * grpSize;
  const int bm = (firstM + (rem % gM)) * 128;
  const int bn = (rem / gM) * 128;
  const int c  = (int)blockIdx.y;
  if (c >= C) return;

#if LF_TRI_MX_M0 || (defined(LF_TRI_JLM0) && LF_TRI_JLM0)
  if (deadCh && deadCh[c]) {
    __nv_bfloat16* yHead = Y + (size_t)c * (size_t)N * (size_t)strideY;
    const bool vecOk = (((strideY & 7) == 0) && (((uintptr_t)yHead & 15u) == 0u));
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat16 z0 = __float2bfloat16(0.f);
    for (int i = (int)threadIdx.x; i < 128 * 16; i += 256) {
      const int r = bm + (i >> 4);
      const int col = bn + ((i & 15) << 3);
      if (r >= N || col >= N) continue;
      if (vecOk && col + 8 <= N) {
        *reinterpret_cast<uint4*>(yHead + (size_t)r * (size_t)strideY + (size_t)col) = z4;
      } else {
        for (int t = 0; t < 8 && col + t < N; ++t) {
          yHead[(size_t)r * (size_t)strideY + (size_t)(col + t)] = z0;
        }
      }
    }
    return;
  }
#endif

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm   = warp >> 1;
  const int wn   = warp & 1;

  const int8_t* aBase = A + ((size_t)c * (size_t)Npad + (size_t)bm) * (size_t)Kpad;
  const int8_t* bBase = B + ((size_t)c * (size_t)Npad + (size_t)bn) * (size_t)Kpad;
  const int nStages = Kpad >> 6;
  const int nkSc = (Kpad + 127) >> 7;
  const float* saBase = sA + (size_t)c * (size_t)nkSc * (size_t)Npad + (size_t)bm;
  const float* sbBase = sB + (size_t)c * (size_t)nkSc * (size_t)Npad + (size_t)bn;

  const int r0 = tid >> 2;
  const int r1 = r0 + 64;
  const int c16 = tid & 3;
  const uint32_t sOff0 = sw64b(r0, c16);
  const uint32_t sOff1 = sw64b(r1, c16);

  auto loadStage = [&](int st, int kTile) {
    const uint32_t base = sb + (uint32_t)(st * STAGE_BYTES);
    const int k0 = kTile * 64;
    cp16(base + sOff0,         aBase + (size_t)r0 * (size_t)Kpad + (size_t)(k0 + c16 * 16));
    cp16(base + sOff1,         aBase + (size_t)r1 * (size_t)Kpad + (size_t)(k0 + c16 * 16));
    cp16(base + OFF_B + sOff0, bBase + (size_t)r0 * (size_t)Kpad + (size_t)(k0 + c16 * 16));
    cp16(base + OFF_B + sOff1, bBase + (size_t)r1 * (size_t)Kpad + (size_t)(k0 + c16 * 16));
    if (((kTile & 1) == 1) || (kTile == nStages - 1)) {
      const int kbSc = kTile >> 1;
      if (tid < 32) {
        cp16(base + OFF_SA + (uint32_t)(tid * 16), saBase + (size_t)kbSc * (size_t)Npad + (size_t)(tid * 4));
      } else if (tid < 64) {
        const int j = tid - 32;
        cp16(base + OFF_SB + (uint32_t)(j * 16), sbBase + (size_t)kbSc * (size_t)Npad + (size_t)(j * 4));
      }
    }
    cpCommit();
  };

  float acc[2][8][4];
  int32_t iAcc[2][8][4];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc[m][n][e] = 0.f;
        iAcc[m][n][e] = 0;
      }
    }
  }

  const int aRowL = lane & 15;
  const int aC16L = lane >> 4;
  const int bRowL = ((lane >> 4) << 3) + (lane & 7);
  const int bC16L = (lane >> 3) & 1;
  const int g     = lane >> 2;
  const int tig   = lane & 3;

  if (nStages > 0) {
    loadStage(0, 0);
  }
  if (nStages > 1) {
    loadStage(1, 1);
  }

  int cur = 0;
  for (int st = 0; st < nStages; ++st) {
    // Each thread has committed through min(st + 1, nStages - 1).
    // Publish st and finish every reader of st - 1 before that same
    // slot is reused for st + 2. One block barrier covers both edges.
    if (st + 1 < nStages) {
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    if (st + 2 < nStages) {
      const int nxt = cur == 0 ? 2 : cur - 1;
      loadStage(nxt, st + 2);
    }

    const uint32_t sBase = sb + (uint32_t)(cur * STAGE_BYTES);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int cOff = ks * 2;
      uint32_t ra[2][4];
      ldsm4(ra[0], sBase + sw64b(wm * 32 + aRowL, cOff + aC16L));
      ldsm4(ra[1], sBase + sw64b(wm * 32 + 16 + aRowL, cOff + aC16L));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t rb[4];
        ldsm4(rb, sBase + OFF_B + sw64b(wn * 64 + np * 16 + bRowL, cOff + bC16L));
        imma16832(iAcc[0][np * 2 + 0], ra[0], rb[0], rb[1]);
        imma16832(iAcc[0][np * 2 + 1], ra[0], rb[2], rb[3]);
        imma16832(iAcc[1][np * 2 + 0], ra[1], rb[0], rb[1]);
        imma16832(iAcc[1][np * 2 + 1], ra[1], rb[2], rb[3]);
      }
    }

    if (((st & 1) == 1) || (st == nStages - 1)) {
      const float* smSA = reinterpret_cast<const float*>(smem + (size_t)(cur * STAGE_BYTES) + OFF_SA);
      const float* smSB = reinterpret_cast<const float*>(smem + (size_t)(cur * STAGE_BYTES) + OFF_SB);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const float sa0 = smSA[wm * 32 + m * 16 + g];
        const float sa1 = smSA[wm * 32 + m * 16 + g + 8];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          const float2 sb2 = *reinterpret_cast<const float2*>(smSB + wn * 64 + n * 8 + tig * 2);
          acc[m][n][0] = fmaf(sa0 * sb2.x, (float)iAcc[m][n][0], acc[m][n][0]);
          acc[m][n][1] = fmaf(sa0 * sb2.y, (float)iAcc[m][n][1], acc[m][n][1]);
          acc[m][n][2] = fmaf(sa1 * sb2.x, (float)iAcc[m][n][2], acc[m][n][2]);
          acc[m][n][3] = fmaf(sa1 * sb2.y, (float)iAcc[m][n][3], acc[m][n][3]);
          iAcc[m][n][0] = 0;
          iAcc[m][n][1] = 0;
          iAcc[m][n][2] = 0;
          iAcc[m][n][3] = 0;
        }
      }
    }
    cur = (cur == 2) ? 0 : (cur + 1);
  }

  __nv_bfloat16* yHead = Y + (size_t)c * (size_t)N * (size_t)strideY;
  const bool vecAligned = (((strideY & 1) == 0) && (((uintptr_t)yHead & 3u) == 0u));
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int gr0 = bm + wm * 32 + m * 16 + g;
    const int gr1 = gr0 + 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int gc = bn + wn * 64 + n * 8 + tig * 2;
      const float o0 = acc[m][n][0] * alpha;
      const float o1 = acc[m][n][1] * alpha;
      const float o2 = acc[m][n][2] * alpha;
      const float o3 = acc[m][n][3] * alpha;
      if (gc + 1 < N && vecAligned) {
        if (gr0 < N) {
          *reinterpret_cast<__nv_bfloat162*>(yHead + (size_t)gr0 * (size_t)strideY + (size_t)gc) =
              __floats2bfloat162_rn(o0, o1);
        }
        if (gr1 < N) {
          *reinterpret_cast<__nv_bfloat162*>(yHead + (size_t)gr1 * (size_t)strideY + (size_t)gc) =
              __floats2bfloat162_rn(o2, o3);
        }
      } else {
        if (gr0 < N && gc < N) {
          yHead[(size_t)gr0 * (size_t)strideY + (size_t)gc] = __float2bfloat16(o0);
        }
        if (gr0 < N && gc + 1 < N) {
          yHead[(size_t)gr0 * (size_t)strideY + (size_t)(gc + 1)] = __float2bfloat16(o1);
        }
        if (gr1 < N && gc < N) {
          yHead[(size_t)gr1 * (size_t)strideY + (size_t)gc] = __float2bfloat16(o2);
        }
        if (gr1 < N && gc + 1 < N) {
          yHead[(size_t)gr1 * (size_t)strideY + (size_t)(gc + 1)] = __float2bfloat16(o3);
        }
      }
    }
  }
#else
  (void)A; (void)B; (void)sA; (void)sB; (void)Y;
  (void)C; (void)N; (void)strideY; (void)Npad; (void)Kpad; (void)alpha;
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
  (void)onlyIf;
#endif
#endif
}
#else
;
#endif

#endif  // defined(__CUDACC__)

inline bool eligible(int cc, int np, size_t cs, int C) {
  if (cc == 80 && np < LF_TRI_MX_RHAD64_MIN_NP_SM80) return false;
  return cc >= 80 && cc < 89 && np >= 256 && np <= 6144 && cs == (size_t)np * np && C > 0;
}

#if defined(__CUDACC__)
// An unsupported optional kernel must not leave its probe error for the
// next launch check. Surface unrelated errors here, including earlier ones.
inline bool probeOk(cudaError_t status) {
  if (status == cudaSuccess) return true;
  if (status != cudaErrorInvalidValue && status != cudaErrorInvalidDeviceFunction &&
      status != cudaErrorNoKernelImageForDevice && status != cudaErrorNotSupported) CK(status);
  const cudaError_t last = cudaGetLastError();
  if (last != status) CK(last);
  return false;
}

inline bool ready() {
  int dev = 0;
  CK(cudaGetLastError());
  CK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= 64) {
    return false;
  }
  static std::atomic<int> cached[64]{};
  const int cur = cached[dev].load(std::memory_order_acquire);
  if (cur != 0) {
    return cur > 0;
  }
  int maxOptin = 0;
  if (!probeOk(cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
      maxOptin < (int)SMEM_BYTES) {
    cached[dev].store(-1, std::memory_order_release);
    return false;
  }
  cudaFuncAttributes attr{};
  if (!probeOk(cudaFuncGetAttributes(&attr, triMx128x128_3st_128K))) {
    cached[dev].store(-1, std::memory_order_release);
    return false;
  }
  const int effArch = (attr.ptxVersion > 0) ? attr.ptxVersion : attr.binaryVersion;
  if (effArch < 80 || attr.numRegs < 32) {
    cached[dev].store(-1, std::memory_order_release);
    return false;
  }
  if (!probeOk(cudaFuncSetAttribute(triMx128x128_3st_128K, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)SMEM_BYTES))) {
    cached[dev].store(-1, std::memory_order_release);
    return false;
  }
  cached[dev].store(1, std::memory_order_release);
  return true;
}
#endif  // defined(__CUDACC__)

inline int chunkOf(int C, int np = 0) {
  if (C <= 0) return 0;
#if LF_TRI_MX_M0
  if (C <= 128 && np > 0 && np <= 1536) return C;
#else
  (void)np;
#endif
  return C < 32 ? C : 32;
}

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

inline size_t align256(size_t n) {
  return (n + 255u) & ~size_t(255u);
}

inline bool align256Checked(size_t n, size_t& out) {
  if (n > std::numeric_limits<size_t>::max() - 255u) return false;
  out = (n + 255u) & ~size_t(255u);
  return true;
}

inline size_t scratchBytes(int np, int C) {
  if (np <= 0 || C <= 0) return 0u;
  const int ccInt = chunkOf(C, np);
  if (ccInt <= 0) return 0u;  // defence-in-depth if chunkOf() returns <= 0 for another reason
  const size_t cc = (size_t)ccInt;
  const size_t npu = (size_t)np;
  if (npu > std::numeric_limits<size_t>::max() - 127u) return 0u;  // forward guard if np is widened beyond int
  const size_t nPad = (npu + 127u) & ~size_t(127u);
  const size_t kPad = (npu + 63u) & ~size_t(63u);
  const size_t nk = (kPad + 127u) >> 7;
  size_t ccN = 0u, qRaw = 0u, qAligned = 0u, sElems = 0u, sRaw = 0u, sAligned = 0u;
  if (mulOverflow(cc, nPad, ccN) || mulOverflow(ccN, kPad, qRaw) ||
      !align256Checked(qRaw, qAligned) ||
      mulOverflow(ccN, nk, sElems) || mulOverflow(sElems, sizeof(float), sRaw) ||
      !align256Checked(sRaw, sAligned)) {
    return 0u;
  }
  size_t total = 0u;
  if (addOverflow(qAligned, qAligned, total) ||
      addOverflow(total, sAligned, total) ||
      addOverflow(total, sAligned, total)) {
    return 0u;
  }
#if LF_TRI_MX_M0
  const size_t m0Tail = 256u + 256u * sizeof(float) + 256u;
  if (addOverflow(total, m0Tail, total)) return 0u;
#endif
  return total;
}

// Returns true when all chunk launches succeeded, false if declined without writing p.
inline bool run(cudaStream_t stream, bool outgoing, int np, int C, float alpha,
                const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p,
                unsigned char* ws
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
                , const uint8_t* onlyIf = nullptr
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
                , const uint8_t* extDead = nullptr
#endif
                ) {
  if (np <= 0 || C <= 0 || !a || !b || !p || !ws) return false;
  if (np > std::numeric_limits<int>::max() - 127) return false;
  if (scratchBytes(np, C) == 0u) return false;
  const int cChunk = chunkOf(C, np);
  if (cChunk <= 0) return false;
  const int nPad = (np + 127) & ~127;
  const int kPad = (np + 63) & ~63;
  const int nk   = (int)(((size_t)kPad + 127u) >> 7);
  const unsigned nTile = (unsigned)(nPad / 128);
  if (nTile > 0xffffu) return false;
  const size_t cs = (size_t)np * (size_t)np;

  size_t off = 0;
  int8_t* dAq = reinterpret_cast<int8_t*>(ws + off); off += align256((size_t)cChunk * nPad * kPad);
  int8_t* dBq = reinterpret_cast<int8_t*>(ws + off); off += align256((size_t)cChunk * nPad * kPad);
  float*  dSA = reinterpret_cast<float*>(ws + off);  off += align256((size_t)cChunk * nk * nPad * sizeof(float));
  float*  dSB = reinterpret_cast<float*>(ws + off);  off += align256((size_t)cChunk * nk * nPad * sizeof(float));
#if LF_TRI_MX_M0
  float*   dNorm = reinterpret_cast<float*>(ws + off);   off += 256u * sizeof(float);
  uint8_t* dNF   = reinterpret_cast<uint8_t*>(ws + off); off += 256u;
  uint8_t* dDead = reinterpret_cast<uint8_t*>(ws + off);
  const bool useM0 = (cChunk == C && C <= 256);
  if (useM0 && (size_t)nk > (size_t)std::numeric_limits<int>::max() / (size_t)nPad) return false;
  const float m0Thr = (float)LF_TRI_MX_M0_THR * 0.001f;
#endif

  // Outgoing: p[c] = alpha * A[c] @ B[c]^T; Incoming: p[c] = alpha * B[c] @ A[c]^T (transposed args).
  const __nv_bfloat16* srcA = outgoing ? a : b;
  const __nv_bfloat16* srcB = outgoing ? b : a;

  for (int c0 = 0; c0 < C; ) {
    const int cc = (C - c0 < cChunk) ? (C - c0) : cChunk;
#if defined(__CUDACC__)
    const dim3 qGrid((unsigned)(nPad / 32), (unsigned)nk, (unsigned)cc);
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
    const uint8_t* dc = extDead ? (extDead + c0) : nullptr;
#endif
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
    if (outgoing) {
      quantOutRHad64_128K<<<qGrid, 256, 0, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, cc, np, np, nPad, kPad, onlyIf
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
      quantOutRHad64_128K<<<qGrid, 256, 0, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, cc, np, np, nPad, kPad, onlyIf
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
    } else {
      quantInRHad64_128K<<<qGrid, 256, 0, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, cc, np, np, nPad, kPad, onlyIf
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
      quantInRHad64_128K<<<qGrid, 256, 0, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, cc, np, np, nPad, kPad, onlyIf
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
    }
#if LF_TRI_MX_M0
    if (useM0
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
        && !dc
#endif
    ) {
      scaleNormReduceK<<<(unsigned)cc, 256, 0, stream>>>(dSA, dSB, dNorm, dNF, nk * nPad, alpha, onlyIf);
      scaleNormMarkK<<<1, (unsigned)cc, 0, stream>>>(dNorm, dNF, dDead, cc, m0Thr, onlyIf);
    }
    const dim3 gGrid(nTile * nTile, (unsigned)cc);
    triMx128x128_3st_128K<<<gGrid, 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, cc, np, np, nPad, kPad, alpha,
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
        dc ? dc : (useM0 ? dDead : nullptr),
#else
        useM0 ? dDead : nullptr,
#endif
        onlyIf);
#elif defined(LF_TRI_JLM0) && LF_TRI_JLM0
    const dim3 gGrid(nTile * nTile, (unsigned)cc);
    triMx128x128_3st_128K<<<gGrid, 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, cc, np, np, nPad, kPad, alpha, dc, onlyIf);
#else
    const dim3 gGrid(nTile * nTile, (unsigned)cc);
    triMx128x128_3st_128K<<<gGrid, 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, cc, np, np, nPad, kPad, alpha, onlyIf);
#endif
#else
    if (outgoing) {
      quantOutRHad64_128K<<<qGrid, 256, 0, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, cc, np, np, nPad, kPad
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
      quantOutRHad64_128K<<<qGrid, 256, 0, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, cc, np, np, nPad, kPad
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
    } else {
      quantInRHad64_128K<<<qGrid, 256, 0, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, cc, np, np, nPad, kPad
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
      quantInRHad64_128K<<<qGrid, 256, 0, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, cc, np, np, nPad, kPad
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
    }
#if LF_TRI_MX_M0
    if (useM0
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
        && !dc
#endif
    ) {
      scaleNormReduceK<<<(unsigned)cc, 256, 0, stream>>>(dSA, dSB, dNorm, dNF, nk * nPad, alpha);
      scaleNormMarkK<<<1, (unsigned)cc, 0, stream>>>(dNorm, dNF, dDead, cc, m0Thr);
    }
    const dim3 gGrid(nTile * nTile, (unsigned)cc);
    triMx128x128_3st_128K<<<gGrid, 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, cc, np, np, nPad, kPad, alpha,
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
        dc ? dc : (useM0 ? dDead : nullptr)
#else
        useM0 ? dDead : nullptr
#endif
    );
#elif defined(LF_TRI_JLM0) && LF_TRI_JLM0
    const dim3 gGrid(nTile * nTile, (unsigned)cc);
    triMx128x128_3st_128K<<<gGrid, 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, cc, np, np, nPad, kPad, alpha, dc);
#else
    const dim3 gGrid(nTile * nTile, (unsigned)cc);
    triMx128x128_3st_128K<<<gGrid, 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, cc, np, np, nPad, kPad, alpha);
#endif
#endif
#elif defined(LF_TRI_MX_RHAD64_HOST_TEST)
    (void)stream; (void)alpha; (void)srcA; (void)srcB; (void)cs;
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
    (void)onlyIf;
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
    (void)extDead;
#endif
#if LF_TRI_MX_M0
    (void)dNorm; (void)dNF; (void)dDead; (void)useM0; (void)m0Thr;
#endif
    trimul_mx_rhad64_host_test_record(outgoing, np, C, c0, cc, nPad, kPad, nk, nTile, dAq, dBq, dSA, dSB);
#else
    (void)stream; (void)alpha; (void)srcA; (void)srcB; (void)cs; (void)dAq; (void)dBq; (void)dSA; (void)dSB;
#if defined(LF_TRI_MX_I4) && LF_TRI_MX_I4
    (void)onlyIf;
#endif
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
    (void)extDead;
#endif
#if LF_TRI_MX_M0
    (void)dNorm; (void)dNF; (void)dDead; (void)useM0; (void)m0Thr;
#endif
#endif
    c0 += cc;
  }
  return true;
}

}  // namespace trimul_mx_rhad64
#endif  // LF_TRI_MX_RHAD64_I8 && LF_AF3_MAIN_TU
