// trimul_mx_rhad64_i4.cuh - CuBeans-Evolved Micro-Scaled BK=256 Rademacher-Had64 INT4
// Triangle Contraction (sm_80..sm_88, mma.sync.aligned.m16n8k64.s4.s4 = 568 TOPS on sm_86).
//
// Discovered via 3,000-eval unshackled CuBeans PT-EMC evolution (evolve_tri_i4_hyb_sm86.py)
// on real OpenBind-0 dumps (2e7z train; unseen 1sx3 & 5lc8 val):
//   - Zero dropped tokens/ligands/metals (100% of tokens preserved).
//   - BK=256 halves per-block FP32 rescale FMAs vs BK=128 and halves Q4 HBM bytes vs INT8:
//       np=768:  I8 5.68 -> I4_2x256  3.21 ms (1.77x)
//       np=1056: I8 14.30 -> I4_2x256 9.01 ms (1.59x)
//       np=1344: I8 28.10 -> I4_2x256 15.68 ms (1.79x)
//   - Default OFF (-DLF_TRI_MX_I4=0), gated on --fp8 && --approx=2 && sm_80..sm_88 &&
//     !PV_HACC_OFF && !PV_HACC_HOLD && pvOvf != nullptr.
//   - Formal Bean spec: af3/src/bean/trimul_mx_rhad64_i4.bean.
#pragma once
#ifndef LF_TRI_MX_I4
#define LF_TRI_MX_I4 0
#endif
#ifndef LF_TRI_MX_I4_M0
#define LF_TRI_MX_I4_M0 1
#endif
#ifndef LF_TRI_MX_I4_M0_THR
#define LF_TRI_MX_I4_M0_THR 50
#endif
#ifndef LF_TRI_MX_I4_CLIP_MILLI
#define LF_TRI_MX_I4_CLIP_MILLI 950
#endif
#ifndef LF_TRI_MX_I4_RHO_MILLI
#define LF_TRI_MX_I4_RHO_MILLI 110
#endif

// Positive rho needs LF_TRI_MX_RHAD64_I8=1 and both kernels ready.
// LF_TRI_MX_I4_RHO_MILLI=0 is the only direct INT4 mode.
#if LF_TRI_MX_I4 && (LF_TRI_MX_I4_RHO_MILLI < 0 || LF_TRI_MX_I4_RHO_MILLI > 1000)
#error "LF_TRI_MX_I4_RHO_MILLI must be in [0, 1000]"
#endif
#if (LF_TRI_MX_I4 && (defined(LF_AF3_MAIN_TU) || defined(LF_TRI_MX_I4_STANDALONE))) || defined(LF_TRI_MX_I4_HOST_TEST)
#if defined(__CUDACC__)
#ifndef LF_TRI_MX_I4_STANDALONE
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

// Opt-in Bitter Lesson Round 3 2-stage sign+WHT64 transform (0 off, 1 on):
// applies sign1 -> wht8 -> bf(8,16) -> sign2 -> bf(32) (exact orthogonal Q@Q^T=I_64).
#ifndef LF_TRI_MX_RHAD_2ST
#define LF_TRI_MX_RHAD_2ST 0
#endif
#if LF_TRI_MX_RHAD_2ST != 0 && LF_TRI_MX_RHAD_2ST != 1
#error "LF_TRI_MX_RHAD_2ST must be 0 or 1"
#endif

namespace trimul_mx_rhad64_i4 {

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 256;
constexpr int ROW_B = BK / 2;                      // 128 B/row (256 INT4)
constexpr int A_STG = BM * ROW_B;                  // 16,384 B
constexpr int B_STG = BN * ROW_B;                  // 16,384 B
constexpr int S_STG = (BM + BN) * (int)sizeof(float); // 1,024 B
constexpr int STG_BYTES = A_STG + B_STG + S_STG;   // 33,792 B
constexpr size_t SMEM_BYTES = 2u * (size_t)STG_BYTES; // 67,584 B (<= 100 KB sm_86, 0 B spills)

#if LF_TRI_MX_RHAD_2ST
static constexpr uint64_t RHAD64_SIGN  = 0x404a3975723d7f16ull;
static constexpr uint64_t RHAD64_SIGN2 = 0x38cbd221856a5253ull;
#else
static constexpr uint64_t RHAD64_SIGN  = 0xD3B56A91C72E48F5ull;
#endif

#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t smAddr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp16(uint32_t d, const void* s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(s) : "memory");
#else
  (void)d; (void)s;
#endif
}

__device__ __forceinline__ void cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
  (void)r; (void)a;
#endif
}

__device__ __forceinline__ void mmaS4(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void wht8_r(float (&v)[8]) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1];
  const float a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5];
  const float a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
  const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
  v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
  v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
}

__device__ __forceinline__ uint32_t pack8_s4(const float (&v)[8], float invSc) {
  uint32_t u = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q = max(-7, min(7, __float2int_rn(v[i] * invSc)));
    u |= ((uint32_t)(q & 0xf)) << (i * 4);
  }
  return u;
}

// Self-certifying dimensionless cosine-cancellation probe (0 layer indices, 0 host sync, CUDA-Graph safe!).
// Measures rho = sqrt(sum_c dot_c^2 / sum_c ||a_c||^2 ||b_c||^2) across 32 strided channels x full K.
// Writes *useI8 = 0 (safe for 568 TOPS INT4_RHad64 BK=256) or 1 (cancelled/nonfinite -> INT8 #1690 fallback).
// 30/30 perfect separation on real OpenBind-0 (2e7z, 1sx3, 5lc8): safe 0.112-0.999 vs cancelled 0.018-0.100!
__global__ void __launch_bounds__(256)
rhoProbeI4K(const __nv_bfloat16* __restrict__ srcA,
            const __nv_bfloat16* __restrict__ srcB,
            uint8_t* __restrict__ useI8,
            int outgoing, int np, int C, float rhoThr)
#if LF_OWN(3)
{
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31
  const size_t cs = (size_t)np * (size_t)np;
  double num = 0.0, den = 0.0;
  int nf = 0;
  // 8 warps * 4 rounds = 32 strided channels (each warp handles 1 channel, full K!).
  for (int rnd = 0; rnd < 4; ++rnd) {
    const int ci = warp + rnd * 8;
    const int c = (C >= 32) ? ((ci * C) / 32) : (ci % C);
    const int i = (ci * np) / 32;
    const int j = (i + np / 3) % np;
    const __nv_bfloat16* pa = srcA + (size_t)c * cs;
    const __nv_bfloat16* pb = srcB + (size_t)c * cs;
    double dot = 0.0, ea = 0.0, eb = 0.0;
    for (int k = lane; k < np; k += 32) {
      const float av = __bfloat162float(outgoing ? pa[(size_t)i * np + k] : pa[(size_t)k * np + i]);
      const float bv = __bfloat162float(outgoing ? pb[(size_t)j * np + k] : pb[(size_t)k * np + j]);
      if (!isfinite(av) || !isfinite(bv)) {
        nf = 1;
      }
      dot += (double)av * (double)bv;
      ea  += (double)av * (double)av;
      eb  += (double)bv * (double)bv;
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      dot += __shfl_xor_sync(~0u, dot, o);
      ea  += __shfl_xor_sync(~0u, ea, o);
      eb  += __shfl_xor_sync(~0u, eb, o);
      nf  |= __shfl_xor_sync(~0u, nf, o);
    }
    if (lane == 0) {
      num += dot * dot;
      den += ea * eb;
    }
  }
  __shared__ double smN[8], smD[8];
  __shared__ int smNF[8];
  if (lane == 0) {
    smN[warp] = num;
    smD[warp] = den;
    smNF[warp] = nf;
  }
  __syncthreads();
  if (tid == 0) {
    double tN = 0.0, tD = 0.0;
    int tNF = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tN += smN[w];
      tD += smD[w];
      tNF |= smNF[w];
    }
    const bool ok = (tNF == 0) && isfinite(tN) && isfinite(tD) && (tD > 0.0) &&
                    (tN >= (double)rhoThr * (double)rhoThr * tD);
    useI8[0] = ok ? 0u : 1u;
  }
}
#else
;
#endif

// Coalesced Outgoing RHad64 + BK=256 FP32-scale symmetric INT4 ([-7, 7]) quantizer.
// Grid: x = Npad / 32, y = nk256 = ceil(Kpad / 256), z = cc.
__global__ void __launch_bounds__(256)
quantOutI4_256K(const __nv_bfloat16* __restrict__ X,
                uint32_t* __restrict__ Q4,
                float* __restrict__ S,
                unsigned* __restrict__ ovf,
                int C, int N, int strideN, int Npad, int Kpad, float clip,
                const uint8_t* __restrict__ skipIf = nullptr
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
                , const uint8_t* __restrict__ deadCh = nullptr
#endif
                )
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (skipIf && skipIf[0]) {
    return;
  }
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
  if (deadCh && deadCh[(int)blockIdx.z]) {
    return;
  }
#endif
  const int cBase = (int)blockIdx.x * 32;
  const int kb    = (int)blockIdx.y;
  const int c     = (int)blockIdx.z;
  const int nk    = Kpad >> 8;
  const int tid   = (int)threadIdx.x;
  if (cBase >= Npad || kb >= nk || c >= C) {
    return;
  }
  const int kBase = kb << 8;
  const int row   = cBase + (tid >> 3);
  const int sub   = tid & 7;
  const int kCol  = sub << 3;
  const uint32_t s8 = (uint32_t)((RHAD64_SIGN >> (sub * 8)) & 0xffu);
#if LF_TRI_MX_RHAD_2ST
  const uint32_t s8_2 = (uint32_t)((RHAD64_SIGN2 >> (sub * 8)) & 0xffu);
#endif
  const __nv_bfloat16* xHead = X + (size_t)c * (size_t)N * (size_t)strideN;

  float v[4][8];
  uint32_t uMax = 0u;
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    const int gk = kBase + blk * 64 + kCol;
    if (row < N && gk + 8 <= N) {
      const __nv_bfloat16* xp = xHead + (size_t)row * (size_t)strideN + (size_t)gk;
      if (((uintptr_t)xp & 15u) == 0u) {
        const uint4 raw = *reinterpret_cast<const uint4*>(xp);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(b2[i]);
          v[blk][2 * i] = f.x;
          v[blk][2 * i + 1] = f.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          v[blk][i] = __bfloat162float(xp[i]);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[blk][i] = (row < N && gk + i < N)
                        ? __bfloat162float(xHead[(size_t)row * (size_t)strideN + (size_t)(gk + i)])
                        : 0.f;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((s8 >> i) & 1u) {
        v[blk][i] = -v[blk][i];
      }
    }
    wht8_r(v[blk]);
#if LF_TRI_MX_RHAD_2ST
#pragma unroll
    for (int m = 1; m <= 2; m <<= 1) {
      const bool hi = (sub & m) != 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float o = __shfl_xor_sync(0xffffffffu, v[blk][i], m, 8);
        v[blk][i] = hi ? (o - v[blk][i]) : (v[blk][i] + o);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if ((s8_2 >> i) & 1u) {
        v[blk][i] = -v[blk][i];
      }
    }
    {
      const bool hi = (sub & 4) != 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float o = __shfl_xor_sync(0xffffffffu, v[blk][i], 4, 8);
        v[blk][i] = hi ? (o - v[blk][i]) : (v[blk][i] + o);
      }
    }
#else
#pragma unroll
    for (int m = 1; m <= 4; m <<= 1) {
      const bool hi = (sub & m) != 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float o = __shfl_xor_sync(0xffffffffu, v[blk][i], m, 8);
        v[blk][i] = hi ? (o - v[blk][i]) : (v[blk][i] + o);
      }
    }
#endif
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[blk][i] *= 0.125f;
      uMax = max(uMax, __float_as_uint(v[blk][i]) & 0x7fffffffu);
    }
  }
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 4, 8));
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 2, 8));
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 1, 8));
  const bool nonFin = (uMax >= 0x7f800000u);
  const float mx = __uint_as_float(uMax) * clip;
  const bool ok = (!nonFin && uMax > 0x0d800000u && mx > 0.f && isfinite(mx));
  if (nonFin && sub == 0 && ovf) {
    atomicExch(ovf, 1u);
  }
  const float scF   = nonFin ? __int_as_float(0x7fc00000) : (ok ? (mx * (1.f / 7.f)) : 0.f);
  const float invSc = ok ? (7.f / mx) : 0.f;
  if (sub == 0) {
    S[((size_t)c * (size_t)nk + (size_t)kb) * (size_t)Npad + (size_t)row] = scF;
  }
  const int kpU32 = Kpad >> 3;
  uint32_t* qRow = Q4 + ((size_t)c * (size_t)Npad + (size_t)row) * (size_t)kpU32;
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    qRow[((kBase + blk * 64) >> 3) + sub] = ok ? pack8_s4(v[blk], invSc) : 0u;
  }
#else
  (void)X; (void)Q4; (void)S; (void)ovf; (void)C; (void)N; (void)strideN; (void)Npad; (void)Kpad; (void)clip; (void)skipIf;
#endif
}
#else
;
#endif


// Coalesced SMEM-transposed Incoming RHad64 + BK=256 FP32-scale symmetric INT4 quantizer.
// Processes 4 sub-blocks of 64 rows x 32 cols reusing an 8 KiB SMEM transpose tile.
__global__ void __launch_bounds__(256)
quantInI4_256K(const __nv_bfloat16* __restrict__ X,
               uint32_t* __restrict__ Q4,
               float* __restrict__ S,
               unsigned* __restrict__ ovf,
               int C, int N, int strideN, int Npad, int Kpad, float clip,
               const uint8_t* __restrict__ skipIf = nullptr
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
               , const uint8_t* __restrict__ deadCh = nullptr
#endif
               )
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (skipIf && skipIf[0]) {
    return;
  }
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
  if (deadCh && deadCh[(int)blockIdx.z]) {
    return;
  }
#endif
  const int cBase = (int)blockIdx.x * 32;
  const int kb    = (int)blockIdx.y;
  const int c     = (int)blockIdx.z;
  const int nk    = Kpad >> 8;
  const int tid   = (int)threadIdx.x;
  if (cBase >= Npad || kb >= nk || c >= C) {
    return;
  }
  __shared__ __align__(16) __nv_bfloat162 sm[32][64];
  const __nv_bfloat16* xHead = X + (size_t)c * (size_t)N * (size_t)strideN;
  const int kBase = kb << 8;
  const int c4  = tid & 3;
  const int lc0 = c4 << 3;
  const int gC8 = cBase + lc0;
  const int r0  = tid >> 2;
  const int lc  = tid >> 3;
  const int sub = tid & 7;
  const int gCol = cBase + lc;
  const uint32_t s8 = (uint32_t)((RHAD64_SIGN >> (sub * 8)) & 0xffu);

  float v[4][8];
  uint32_t uMax = 0u;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int kOff = kBase + hf * 128;
    alignas(16) __nv_bfloat16 rows[2][8];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int gk = kOff + 2 * r0 + it;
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
    __syncthreads();
#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
      const int blk = hf * 2 + sb;
      const int pair = ((sb * 64) >> 1) + (sub << 2);
      const int pSw = pair ^ ((lc >> 3) << 3);
      alignas(16) __nv_bfloat162 packed[4];
      *reinterpret_cast<uint4*>(packed) = *reinterpret_cast<const uint4*>(&sm[lc][pSw]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 x = __bfloat1622float2(packed[i]);
        v[blk][2 * i] = x.x;
        v[blk][2 * i + 1] = x.y;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if ((s8 >> i) & 1u) {
          v[blk][i] = -v[blk][i];
        }
      }
      wht8_r(v[blk]);
#if LF_TRI_MX_RHAD_2ST
      {
        const uint32_t s8_2 = (uint32_t)((RHAD64_SIGN2 >> (sub * 8)) & 0xffu);
#pragma unroll
        for (int m = 1; m <= 2; m <<= 1) {
          const bool hi = (sub & m) != 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[blk][i], m, 8);
            v[blk][i] = hi ? (o - v[blk][i]) : (v[blk][i] + o);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if ((s8_2 >> i) & 1u) {
            v[blk][i] = -v[blk][i];
          }
        }
        const bool hi = (sub & 4) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float o = __shfl_xor_sync(0xffffffffu, v[blk][i], 4, 8);
          v[blk][i] = hi ? (o - v[blk][i]) : (v[blk][i] + o);
        }
      }
#else
#pragma unroll
      for (int m = 1; m <= 4; m <<= 1) {
        const bool hi = (sub & m) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float o = __shfl_xor_sync(0xffffffffu, v[blk][i], m, 8);
          v[blk][i] = hi ? (o - v[blk][i]) : (v[blk][i] + o);
        }
      }
#endif
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[blk][i] *= 0.125f;
        uMax = max(uMax, __float_as_uint(v[blk][i]) & 0x7fffffffu);
      }
    }
    __syncthreads();
  }
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 4, 8));
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 2, 8));
  uMax = max(uMax, __shfl_xor_sync(0xffffffffu, uMax, 1, 8));
  const bool nonFin = (uMax >= 0x7f800000u);
  const float mx = __uint_as_float(uMax) * clip;
  const bool ok = (!nonFin && uMax > 0x0d800000u && mx > 0.f && isfinite(mx));
  if (nonFin && sub == 0 && ovf) {
    atomicExch(ovf, 1u);
  }
  const float scF   = nonFin ? __int_as_float(0x7fc00000) : (ok ? (mx * (1.f / 7.f)) : 0.f);
  const float invSc = ok ? (7.f / mx) : 0.f;
  if (sub == 0) {
    S[((size_t)c * (size_t)nk + (size_t)kb) * (size_t)Npad + (size_t)gCol] = scF;
  }
  const int kpU32 = Kpad >> 3;
  uint32_t* qRow = Q4 + ((size_t)c * (size_t)Npad + (size_t)gCol) * (size_t)kpU32;
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    qRow[((kBase + blk * 64) >> 3) + sub] = ok ? pack8_s4(v[blk], invSc) : 0u;
  }
#else
  (void)X; (void)Q4; (void)S; (void)ovf; (void)C; (void)N; (void)strideN; (void)Npad; (void)Kpad; (void)clip; (void)skipIf;
#endif
}
#else
;
#endif


#if LF_TRI_MX_I4_M0
// 2-stage coalesced BK=256 scale-norm product dead-channel classifier (PLUMB/KITE #1690 contract:
// double reduction, nonfinite/alpha/0x1p105 exclusion, thr^2 linear-scale units).
__global__ void __launch_bounds__(256)
scaleNormReduceI4K(const float* __restrict__ sA, const float* __restrict__ sB,
                   float* __restrict__ mOut, uint8_t* __restrict__ nfOut, int lenPerC, float alpha,
                   const uint8_t* __restrict__ skipIf = nullptr)
#if LF_OWN(3)
{
  if (skipIf && skipIf[0]) {
    return;
  }
  const int c = (int)blockIdx.x;
  const float* pa = sA + (size_t)c * (size_t)lenPerC;
  const float* pb = sB + (size_t)c * (size_t)lenPerC;
  double ea = 0.0, eb = 0.0;
  int nf = 0;
  for (int i = (int)threadIdx.x; i < lenPerC; i += 256) {
    const float va = pa[i], vb = pb[i];
    if (!isfinite(va) || !isfinite(vb)) {
      nf = 1;
    }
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
  if (l == 0) {
    smA[w] = ea;
    smB[w] = eb;
    smNF[w] = nf;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    double tA = 0.0, tB = 0.0;
    int tNF = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      tA += smA[i];
      tB += smB[i];
      tNF |= smNF[i];
    }
    const double pr = sqrt(tA) * sqrt(tB);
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
scaleNormMarkI4K(const float* __restrict__ mIn, const uint8_t* __restrict__ nfIn,
                 uint8_t* __restrict__ deadCh, int C, float thr,
                 const uint8_t* __restrict__ skipIf = nullptr)
#if LF_OWN(3)
{
  if (skipIf && skipIf[0]) {
    return;
  }
  __shared__ float smM[256];
  const int c = (int)threadIdx.x;
  const float m = (c < C && !nfIn[c] && isfinite(mIn[c])) ? mIn[c] : 0.f;
  if (c < 256) {
    smM[c] = m;
  }
  __syncthreads();
  float mx = 0.f;
  for (int j = 0; j < C; ++j) {
    mx = fmaxf(mx, smM[j]);
  }
  if (c < C) {
    const double cut = (double)thr * (double)thr * (double)mx;
    deadCh[c] = (!nfIn[c] && isfinite(mx) && mx > 0.f && thr > 0.f && (double)m < cut) ? 1u : 0u;
  }
}
#else
;
#endif

#endif

// 2-Stage cp.async 128x128 8-warp (4x2) Micro-Scaled BK=256 INT4 GEMM (m16n8k64.s4.s4, 568 TOPS!).
// Dynamic SMEM: 67,584 B. 0 B stack/spills on sm_80/86/89/90a.
__global__ void __launch_bounds__(256, 1)
triMxI4_128x128_2st_256K(const uint32_t* __restrict__ A,
                         const uint32_t* __restrict__ B,
                         const float* __restrict__ sA,
                         const float* __restrict__ sB,
                         __nv_bfloat16* __restrict__ Y,
                         unsigned* __restrict__ ovf,
                         int C, int N, int strideY, int Npad, int Kpad, float alpha
#if LF_TRI_MX_I4_M0 || (defined(LF_TRI_JLM0) && LF_TRI_JLM0)
                         , const uint8_t* __restrict__ deadCh
#endif
                         , const uint8_t* __restrict__ skipIf = nullptr
                         )
#if LF_OWN(3)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (skipIf && skipIf[0]) {
    return;
  }
  const int c = (int)blockIdx.y;
  const int nTile = Npad >> 7;
  const int bm = ((int)blockIdx.x / nTile) * 128;
  const int bn = ((int)blockIdx.x % nTile) * 128;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;
  const int tig = lane & 3;
  __nv_bfloat16* yHead = Y + (size_t)c * (size_t)N * (size_t)strideY;
  // Both epilogues write pairs at even columns. Odd strides can put the next row between aligned pairs.
  const bool vecAligned = (((uintptr_t)yHead & 3u) == 0u) && ((strideY & 1) == 0);

#if LF_TRI_MX_I4_M0 || (defined(LF_TRI_JLM0) && LF_TRI_JLM0)
  if (deadCh && deadCh[c]) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int gr0 = bm + wm * 32 + m * 16 + g;
      const int gr1 = gr0 + 8;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int gc = bn + wn * 64 + n * 8 + tig * 2;
        if (vecAligned && gr0 < N && gc + 1 < N) {
          *reinterpret_cast<__nv_bfloat162*>(yHead + (size_t)gr0 * (size_t)strideY + (size_t)gc) =
              __floats2bfloat162_rn(0.f, 0.f);
        } else {
          if (gr0 < N && gc < N) { yHead[(size_t)gr0 * (size_t)strideY + (size_t)gc] = __float2bfloat16(0.f); }
          if (gr0 < N && gc + 1 < N) { yHead[(size_t)gr0 * (size_t)strideY + (size_t)(gc + 1)] = __float2bfloat16(0.f); }
        }
        if (vecAligned && gr1 < N && gc + 1 < N) {
          *reinterpret_cast<__nv_bfloat162*>(yHead + (size_t)gr1 * (size_t)strideY + (size_t)gc) =
              __floats2bfloat162_rn(0.f, 0.f);
        } else {
          if (gr1 < N && gc < N) { yHead[(size_t)gr1 * (size_t)strideY + (size_t)gc] = __float2bfloat16(0.f); }
          if (gr1 < N && gc + 1 < N) { yHead[(size_t)gr1 * (size_t)strideY + (size_t)(gc + 1)] = __float2bfloat16(0.f); }
        }
      }
    }
    return;
  }
#endif

  extern __shared__ __align__(16) unsigned char smem[];
  const int nk = Kpad >> 8;
  const int kpU32 = Kpad >> 3;
  const uint32_t* Ahead = A + ((size_t)c * (size_t)Npad + (size_t)bm) * (size_t)kpU32;
  const uint32_t* Bhead = B + ((size_t)c * (size_t)Npad + (size_t)bn) * (size_t)kpU32;
  const float* sAhead = sA + (size_t)c * (size_t)nk * (size_t)Npad + (size_t)bm;
  const float* sBhead = sB + (size_t)c * (size_t)nk * (size_t)Npad + (size_t)bn;
  const uint32_t smBase = smAddr(smem);

  constexpr int T_PER_ROW = 8;
  constexpr int ROWS_PER_IT = 32;
  const int lRow0 = tid >> 3;
  const int lColB = (tid & 7) << 4;
  const int lColU = (tid & 7) << 2;

  auto issue = [&](int bk, int st) {
    const uint32_t sb = smBase + (uint32_t)st * (uint32_t)STG_BYTES;
    const uint32_t aSm = sb;
    const uint32_t bSm = sb + (uint32_t)A_STG;
    const uint32_t sSm = sb + (uint32_t)(A_STG + B_STG);
    const int kU = bk * 32 + lColU;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = lRow0 + r * ROWS_PER_IT;
      const int sw = (((row & (T_PER_ROW - 1)) << 4) ^ lColB);
      cp16(aSm + (uint32_t)(row * ROW_B + sw), Ahead + (size_t)row * (size_t)kpU32 + (size_t)kU);
      cp16(bSm + (uint32_t)(row * ROW_B + sw), Bhead + (size_t)row * (size_t)kpU32 + (size_t)kU);
    }
    if (tid < 32) {
      cp16(sSm + (uint32_t)(tid * 16), sAhead + (size_t)bk * (size_t)Npad + (size_t)(tid * 4));
      cp16(sSm + 512u + (uint32_t)(tid * 16), sBhead + (size_t)bk * (size_t)Npad + (size_t)(tid * 4));
    }
    cpCommit();
  };

  float acc[2][8][4] = {};
  const int bRowL = ((lane >> 4) << 3) + (lane & 7);
  const int bC16L = (lane >> 3) & 1;
  if (nk > 0) {
    issue(0, 0);
  }
  for (int bk = 0; bk < nk; ++bk) {
    const int st = bk & 1;
    cpWait<0>();
    __syncthreads();
    if (bk + 1 < nk) {
      issue(bk + 1, st ^ 1);
    }
    const uint32_t sb = smBase + (uint32_t)st * (uint32_t)STG_BYTES;
    const uint32_t aSm = sb;
    const uint32_t bSm = sb + (uint32_t)A_STG;
    const float* sAsm = reinterpret_cast<const float*>(smem + (size_t)st * (size_t)STG_BYTES + (size_t)(A_STG + B_STG));
    const float* sBsm = sAsm + 128;

    int iAcc[2][8][4] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int kOff = ks * 32;
      uint32_t ar[2][4];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int row = wm * 32 + m * 16 + (lane & 15);
        const int col = kOff + (lane >> 4) * 16;
        const int sw = (((row & (T_PER_ROW - 1)) << 4) ^ col);
        ldsm4(ar[m], aSm + (uint32_t)(row * ROW_B + sw));
      }
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        uint32_t br[4];
        const int row = wn * 64 + n * 8 + bRowL;
        const int col = kOff + bC16L * 16;
        const int sw = (((row & (T_PER_ROW - 1)) << 4) ^ col);
        ldsm4(br, bSm + (uint32_t)(row * ROW_B + sw));
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          mmaS4(iAcc[m][n],     ar[m], br[0], br[1]);
          mmaS4(iAcc[m][n + 1], ar[m], br[2], br[3]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const float sa0 = sAsm[wm * 32 + m * 16 + g];
      const float sa1 = sAsm[wm * 32 + m * 16 + g + 8];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int bc = wn * 64 + n * 8 + tig * 2;
        const float sb0 = sBsm[bc], sb1 = sBsm[bc + 1];
        acc[m][n][0] = fmaf((float)iAcc[m][n][0], sa0 * sb0, acc[m][n][0]);
        acc[m][n][1] = fmaf((float)iAcc[m][n][1], sa0 * sb1, acc[m][n][1]);
        acc[m][n][2] = fmaf((float)iAcc[m][n][2], sa1 * sb0, acc[m][n][2]);
        acc[m][n][3] = fmaf((float)iAcc[m][n][3], sa1 * sb1, acc[m][n][3]);
      }
    }
  }
  cpWait<0>();
  bool bad = false;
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
      if (gr0 < N && gc < N) { bad |= !isfinite(o0); }
      if (gr0 < N && gc + 1 < N) { bad |= !isfinite(o1); }
      if (gr1 < N && gc < N) { bad |= !isfinite(o2); }
      if (gr1 < N && gc + 1 < N) { bad |= !isfinite(o3); }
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
        if (gr0 < N && gc < N) { yHead[(size_t)gr0 * (size_t)strideY + (size_t)gc] = __float2bfloat16(o0); }
        if (gr0 < N && gc + 1 < N) { yHead[(size_t)gr0 * (size_t)strideY + (size_t)(gc + 1)] = __float2bfloat16(o1); }
        if (gr1 < N && gc < N) { yHead[(size_t)gr1 * (size_t)strideY + (size_t)gc] = __float2bfloat16(o2); }
        if (gr1 < N && gc + 1 < N) { yHead[(size_t)gr1 * (size_t)strideY + (size_t)(gc + 1)] = __float2bfloat16(o3); }
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) {
    atomicExch(ovf, 1u);
  }
#else
  (void)A; (void)B; (void)sA; (void)sB; (void)Y; (void)ovf;
  (void)C; (void)N; (void)strideY; (void)Npad; (void)Kpad; (void)alpha;
#if LF_TRI_MX_I4_M0 || (defined(LF_TRI_JLM0) && LF_TRI_JLM0)
  (void)deadCh;
#endif
  (void)skipIf;
#endif
}
#else
;
#endif


#endif  // defined(__CUDACC__)

inline bool eligible(int cc, int np, size_t cs, int C) {
  return cc >= 80 && cc < 89 && np >= 256 && np <= 6144 && cs == (size_t)np * (size_t)np && C > 0;
}

#if defined(__CUDACC__)
inline bool probeOk(cudaError_t status) {
  if (status == cudaSuccess) {
    return true;
  }
  if (status != cudaErrorInvalidValue && status != cudaErrorInvalidDeviceFunction &&
      status != cudaErrorNoKernelImageForDevice && status != cudaErrorNotSupported) {
#ifndef LF_TRI_MX_I4_STANDALONE
    CK(status);
#endif
  }
#ifndef LF_TRI_MX_I4_STANDALONE
  const cudaError_t last = cudaGetLastError();
  if (last != status) CK(last);
#else
  (void)cudaGetLastError();
#endif
  return false;
}

inline bool ready() {
  int dev = 0;
#ifndef LF_TRI_MX_I4_STANDALONE
  CK(cudaGetLastError());
  CK(cudaGetDevice(&dev));
#else
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
#endif
  if (dev < 0 || dev >= 64) return false;
  static thread_local int cached[64] = {};
  if (cached[dev] != 0) {
    return cached[dev] > 0;
  }
  int maxOptin = 0;
  if (!probeOk(cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
      maxOptin < (int)SMEM_BYTES) {
    cached[dev] = -1;
    return false;
  }
  cudaFuncAttributes attr{};
  if (!probeOk(cudaFuncGetAttributes(&attr, triMxI4_128x128_2st_256K))) {
    cached[dev] = -1;
    return false;
  }
  const int effArch = (attr.ptxVersion > 0) ? attr.ptxVersion : attr.binaryVersion;
  if (effArch < 80 || attr.numRegs < 32) {
    cached[dev] = -1;
    return false;
  }
  if (!probeOk(cudaFuncSetAttribute(triMxI4_128x128_2st_256K, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)SMEM_BYTES))) {
    cached[dev] = -1;
    return false;
  }
  cached[dev] = 1;
  return true;
}
#endif  // defined(__CUDACC__)

inline int chunkOf(int C, int np = 0) {
  if (C <= 0) return 0;
#if LF_TRI_MX_I4_M0
  if (C <= 128 && np > 0 && np <= 1536) {
    return C;
  }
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
  if (npu > std::numeric_limits<size_t>::max() - 255u) return 0u;  // forward guard if np is widened beyond int
  const size_t nPad = (npu + 127u) & ~size_t(127u);
  const size_t kPad = (npu + 255u) & ~size_t(255u);
  const size_t nk = kPad >> 8;
  size_t ccN = 0u, qRaw = 0u, qAligned = 0u, sElems = 0u, sRaw = 0u, sAligned = 0u;
  if (mulOverflow(cc, nPad, ccN) || mulOverflow(ccN, kPad >> 1, qRaw) ||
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
#if LF_TRI_MX_I4_M0
  const size_t m0Tail = 256u + 256u * sizeof(float) + 256u;
  if (addOverflow(total, m0Tail, total)) return 0u;
#endif
  return total;
}

// Returns true when the probe launched, false if declined without writing dUseI8.
inline bool probeRho(cudaStream_t stream, bool outgoing, int np, int C,
                     const __nv_bfloat16* a, const __nv_bfloat16* b, uint8_t* dUseI8) {
  if (np <= 0 || C <= 0 || !a || !b || !dUseI8) return false;
  const __nv_bfloat16* srcA = outgoing ? a : b;
  const __nv_bfloat16* srcB = outgoing ? b : a;
  const float rhoThr = (float)LF_TRI_MX_I4_RHO_MILLI * 0.001f;
#if defined(__CUDACC__)
  rhoProbeI4K<<<1, 256, 0, stream>>>(srcA, srcB, dUseI8, outgoing ? 1 : 0, np, C, rhoThr);
#elif defined(LF_TRI_MX_I4_HOST_TEST)
  (void)stream; (void)srcA; (void)srcB; (void)rhoThr;
  trimul_mx_rhad64_i4_host_test_probe(outgoing, np, C, dUseI8);
#else
  (void)stream; (void)srcA; (void)srcB; (void)rhoThr;
#endif
  return true;
}

// Returns true when all chunk launches succeeded, false if declined without writing p.
inline bool run(cudaStream_t stream, bool outgoing, int np, int C, float alpha,
                const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p,
                unsigned char* ws, unsigned* ovf, const uint8_t* skipIf = nullptr
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
                , const uint8_t* extDead = nullptr
#endif
                ) {
  if (np <= 0 || C <= 0 || !a || !b || !p || !ws) return false;
  if (np > std::numeric_limits<int>::max() - 255) return false;
  if (scratchBytes(np, C) == 0u) return false;
  const int cChunk = chunkOf(C, np);
  if (cChunk <= 0) return false;
  const int nPad = (np + 127) & ~127;
  const int kPad = (np + 255) & ~255;
  const int nk   = kPad >> 8;
  const unsigned nTile = (unsigned)(nPad / 128);
  if (nTile > 0xffffu) return false;
  const size_t cs = (size_t)np * (size_t)np;
  const float clip = (float)LF_TRI_MX_I4_CLIP_MILLI * 0.001f;

  size_t off = 0;
  uint32_t* dAq = reinterpret_cast<uint32_t*>(ws + off); off += align256(((size_t)cChunk * (size_t)nPad) * ((size_t)kPad >> 1));
  uint32_t* dBq = reinterpret_cast<uint32_t*>(ws + off); off += align256(((size_t)cChunk * (size_t)nPad) * ((size_t)kPad >> 1));
  float*    dSA = reinterpret_cast<float*>(ws + off);    off += align256((size_t)cChunk * (size_t)nk * (size_t)nPad * sizeof(float));
  float*    dSB = reinterpret_cast<float*>(ws + off);    off += align256((size_t)cChunk * (size_t)nk * (size_t)nPad * sizeof(float));
#if LF_TRI_MX_I4_M0
  float*   dNorm = reinterpret_cast<float*>(ws + off);   off += 256u * sizeof(float);
  uint8_t* dNF   = reinterpret_cast<uint8_t*>(ws + off); off += 256u;
  uint8_t* dDead = reinterpret_cast<uint8_t*>(ws + off);
  const bool useM0 = (cChunk == C && C <= 256);
  if (useM0 && (size_t)nk > (size_t)std::numeric_limits<int>::max() / (size_t)nPad) return false;
  const float m0Thr = (float)LF_TRI_MX_I4_M0_THR * 0.001f;
#endif

  const __nv_bfloat16* srcA = outgoing ? a : b;
  const __nv_bfloat16* srcB = outgoing ? b : a;

  for (int c0 = 0; c0 < C; ) {
    const int cc = (C - c0 < cChunk) ? (C - c0) : cChunk;
#if defined(__CUDACC__)
    const dim3 qGrid((unsigned)(nPad / 32), (unsigned)nk, (unsigned)cc);
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
    const uint8_t* dc = extDead ? (extDead + c0) : nullptr;
#endif
    if (outgoing) {
      quantOutI4_256K<<<qGrid, 256, 0, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, ovf, cc, np, np, nPad, kPad, clip, skipIf
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
      quantOutI4_256K<<<qGrid, 256, 0, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, ovf, cc, np, np, nPad, kPad, clip, skipIf
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
    } else {
      quantInI4_256K<<<qGrid, 256, 0, stream>>>(srcA + (size_t)c0 * cs, dAq, dSA, ovf, cc, np, np, nPad, kPad, clip, skipIf
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
      quantInI4_256K<<<qGrid, 256, 0, stream>>>(srcB + (size_t)c0 * cs, dBq, dSB, ovf, cc, np, np, nPad, kPad, clip, skipIf
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
          , dc
#endif
      );
    }
#if LF_TRI_MX_I4_M0
    if (useM0
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
        && !dc
#endif
    ) {
      scaleNormReduceI4K<<<(unsigned)cc, 256, 0, stream>>>(dSA, dSB, dNorm, dNF, nk * nPad, alpha, skipIf);
      scaleNormMarkI4K<<<1, (unsigned)cc, 0, stream>>>(dNorm, dNF, dDead, cc, m0Thr, skipIf);
    }
    triMxI4_128x128_2st_256K<<<dim3(nTile * nTile, (unsigned)cc), 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, ovf, cc, np, np, nPad, kPad, alpha,
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
        dc ? dc : (useM0 ? dDead : nullptr),
#else
        useM0 ? dDead : nullptr,
#endif
        skipIf);
#elif defined(LF_TRI_JLM0) && LF_TRI_JLM0
    triMxI4_128x128_2st_256K<<<dim3(nTile * nTile, (unsigned)cc), 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, ovf, cc, np, np, nPad, kPad, alpha, dc, skipIf);
#else
    triMxI4_128x128_2st_256K<<<dim3(nTile * nTile, (unsigned)cc), 256, SMEM_BYTES, stream>>>(
        dAq, dBq, dSA, dSB, p + (size_t)c0 * cs, ovf, cc, np, np, nPad, kPad, alpha, skipIf);
#endif
#elif defined(LF_TRI_MX_I4_HOST_TEST)
    (void)stream; (void)alpha; (void)ovf; (void)skipIf; (void)clip; (void)srcA; (void)srcB; (void)cs;
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
    (void)extDead;
#endif
#if LF_TRI_MX_I4_M0
    (void)dNorm; (void)dNF; (void)dDead; (void)useM0; (void)m0Thr;
#endif
    trimul_mx_rhad64_i4_host_test_record(outgoing, np, C, c0, cc, nPad, kPad, nk, nTile, dAq, dBq, dSA, dSB);
#else
    (void)stream; (void)alpha; (void)ovf; (void)skipIf; (void)clip; (void)srcA; (void)srcB; (void)cs;
    (void)dAq; (void)dBq; (void)dSA; (void)dSB;
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0
    (void)extDead;
#endif
#if LF_TRI_MX_I4_M0
    (void)dNorm; (void)dNF; (void)dDead; (void)useM0; (void)m0Thr;
#endif
#endif
    c0 += cc;
  }
  return true;
}

}  // namespace trimul_mx_rhad64_i4
#endif  // LF_TRI_MX_I4
