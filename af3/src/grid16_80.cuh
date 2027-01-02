// Wide-pair 16-bit Register/SMEM-Fused Grid Attention Input + Pair Bias
//   - Ada Lovelace (sm_89, C == 256, STAGES=4, 40 KB SMEM -> 2 CTAs/SM): default ON via
//     -DLF_GRIDIN16_80_SM89=1 (opt-out =0 compiles out with 0 SASS diff).
//   - Ampere mma.sync (sm_80..sm_88, C in {320, 384, 448, 512}, 16-bit mode): on (LF_GRIDIN16_80). A100-SXM4-80GB, Mol-1, --no-fp8, whole
//     fold at 400 / 1,000 tokens: -1.5 / -1.7%, 0.8 GB less at 1,000 (rdk). C == 256 stays off there: +0.7 / +0.5% (LF_GRIDIN16_80_C256).
// The Ampere/Ada kernels exclude Turing, Hopper and Blackwell. The independent
// AF3 sm_100a opt-in (LF_TC5_GRID_WIDE) shares only the model pack lifecycle.
//
// Pure 16-bit FP16-weight / FP32-accum HMMA.16816.F32 compute ONLY — zero 8-bit math.
//
// Runtime gate (decided once at model load, independent of transient per-fold free memory):
//   bf16Kernels() && ((LF_GRIDIN16_80 && 80 <= cc < 89) || (LF_GRIDIN16_80_SM89 && cc == 89)) &&
//   PAIR16 && !int8Asked() && cardCanLaunchC(C) (supportedC + sm_89 C==256 + 2-CTA SMEM + loaded
//   ptxVersion in [80, 89) on Ampere or == 89 on Ada) && 1 <= heads <= 16 && Wd > 0 && (Wd & 31) == 0 &&
//   n >= (C == 256 ? (cc == 89 ? LF_GRIDIN16_80_SM89_MIN_N : 400) : 192) &&
//   0 < pairs <= UINT32_MAX - 256 && (pairs + 127) / 128 >= deviceSms() * 2 &&
//   load-time slab prepared (not declined)
//   (and !rawBias && !gFused && !anyI8 && !mg::splitting(pair) && !GRID_JOIN.want in gridAttention).
//   prepareModel() packs ONLY cardCanLaunchC(C) widths once at model load after roomFor(slab + coldHalfBytes),
//   declining cleanly (cached until FORGET_HOOKS, zero lfFailJob/lfExit) if room or allocation fails.
//
// Kernels:
//   - packGridIn16_80K<C>: packs Wq, Wk, Wv, Wg (perm32) + Wb into one contiguous heldPool() slab of
//     [NT64][KC32][64][32] half + [KC32][16][32] half (replaces grid80 F16 slab 1-to-1).
//   - gridIn16RegFused80K<C, PT, TR, ALL_REG, WHOLE_K, STAGES>: single-kernel fused 2-pass FP32 LN
//     (with inline transpose for column pass and bitwise non-finite guard) + direct 16-head Pair Bias
//     + BN=64 QKV/Gate HMMA.16816.F32 with zero-SMEM direct STG.128 + fused gateBias.
//     * C == 256: ALL_REG=true (xa[2][16][4] in registers, 0 LDSM(A), 4.00 HMMA/LDSM; WHOLE_K 64 KB
//       -> 2 CTAs/SM on 164 KB sm_80 with 2 static BAR.SYNC and 100% W[0] prefetch overlap with Bias;
//       STAGES=4 40 KB -> 2 CTAs/SM on 100 KB sm_86).
//     * C in {320, 384, 448, 512}: Hybrid Reg+SMEM (mt=0 in registers xa[0][KS][4], mt=1 in swizzled
//       SMEM Xs1, 3.20 HMMA/LDSM, 128 FLOPs/B L2 weight reuse, 0 LDGSTS(A), 56..80 KB -> 2 CTAs/SM
//       on 164 KB sm_80).
//     * Eliminates lnNormHeadsK, lnPairRowsTransposedK, layerNormK, grid.norm, grid.act, grid.act32,
//       and grid.rawbias.
//   - gridBias16Tail80K<C, PT, TR>: high-occupancy bias-only tail kernel when VRAM forces multi-chunking
//     (bit-identical bias to gridIn16RegFused80K).
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#endif
#ifndef LF_GRIDIN16_80_STANDALONE
#include <map>
#include <string>
#include <tuple>
#include <vector>
#endif

#ifndef LF_GRIDIN16_80
#define LF_GRIDIN16_80 1
#endif
#ifndef LF_GRIDIN16_80_C256
#define LF_GRIDIN16_80_C256 0
#endif
#ifndef LF_GRIDIN16_80_SM89
#define LF_GRIDIN16_80_SM89 1
#endif
#ifndef LF_GRIDIN16_80_SM89_MIN_N
#define LF_GRIDIN16_80_SM89_MIN_N 192
#endif
#if defined(LF_AF3_MAIN_TU) && !defined(LF_GRIDIN16_80_STANDALONE)
#include "tc5gridwide.h"
#if LF_SEER_SM89
#include "seer_sm89.h"
#endif
#endif
#if LF_TC5_GRID_WIDE && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && !defined(LF_GRIDIN16_80_STANDALONE)
#define LF_GRIDIN16_TC5 1
#include "tc5optional.cuh"
#else
#define LF_GRIDIN16_TC5 0
#endif
#define LF_GRIDIN16_80_ANY (LF_GRIDIN16_80 || LF_GRIDIN16_80_SM89 || LF_GRIDIN16_TC5)
#ifndef LF_GRIDIN16_STREAM_WHOLE
#define LF_GRIDIN16_STREAM_WHOLE 1
#endif

namespace grid16_80 {

#if LF_GRIDIN16_80_ANY || defined(LF_GRIDIN16_80_STANDALONE)

constexpr float G16_LOG2E = 1.4426950408889634074f;
constexpr size_t G16_STAGE_BYTES = 4096;  // 64 cols * 32 k * 2 B

__host__ __device__ constexpr bool supportedC(int C) {
  return C == 256 || C == 320 || C == 384 || C == 448 || C == 512;
}

__device__ __forceinline__ uint32_t g16_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void g16_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void g16_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void g16_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void g16_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void g16_mmaF16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

// Permute 32-col group so MMA lane (j=0..3, tig, e=0..1) lands on 8 contiguous canonical cols [tig*8 .. tig*8+7].
__host__ __device__ __forceinline__ int g16_perm32(int cl) {
  return (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
}

// 64-byte row swizzle (32 halves/row, 8-half = 16-byte chunks) — conflict-free for both cp.async.cg and ldsm4.
__device__ __forceinline__ int g16_sw32(int row, int c8) {
  return row * 32 + (c8 ^ (((row >> 1) & 3) << 3));
}

template <class PT>
__device__ __forceinline__ float2 g16_ld2f(const PT* p) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
#else
    (void)p; __trap(); return make_float2(0.f, 0.f);
#endif
  } else {
    return __half22float2(*reinterpret_cast<const half2*>(p));
  }
}

// 2-pass FP32 LN of 16 warp rows into swizzled [KC32][16][32] half at myX (16*C*2 bytes).
// Supports C % 256 == 0 (32 lanes/row, uint4 16B loads/stores) and C % 64 == 0 (16 lanes/row, uint2 8B loads/stores).
// Padding rows (srcRow == ~size_t(0)) receive exact LN(0) = offset.
// Live rows with NaN/Inf use a bitwise exponent check (safe under --use_fast_math) so NaN propagates cleanly.
template <int C, class PT, class RowFn>
__device__ __forceinline__ void g16_lnWarp16(const PT* __restrict__ pair, const float* __restrict__ sc,
                                             const float* __restrict__ of, half* __restrict__ myX,
                                             int lane, RowFn rowFn) {
  if constexpr (C % 256 == 0) {
    constexpr int V8 = C / 256;
    constexpr int B = (C == 256) ? 4 : 2;
    float sv[V8 * 8], ov[V8 * 8];
#pragma unroll
    for (int it = 0; it < V8; ++it) {
      const int ch = (lane + 32 * it) * 8, b = it * 8;
      const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
      const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + ch + 4));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + ch + 4));
      sv[b+0]=s0.x; sv[b+1]=s0.y; sv[b+2]=s0.z; sv[b+3]=s0.w;
      sv[b+4]=s1.x; sv[b+5]=s1.y; sv[b+6]=s1.z; sv[b+7]=s1.w;
      ov[b+0]=o0.x; ov[b+1]=o0.y; ov[b+2]=o0.z; ov[b+3]=o0.w;
      ov[b+4]=o1.x; ov[b+5]=o1.y; ov[b+6]=o1.z; ov[b+7]=o1.w;
    }
#pragma unroll 1
    for (int rr = 0; rr < 16; rr += B) {
      uint4 w[B][V8];
      bool real[B];
#pragma unroll
      for (int bi = 0; bi < B; ++bi) {
        const size_t sr = rowFn(rr + bi);
        real[bi] = (sr != ~(size_t)0);
        const PT* xp = pair + (real[bi] ? sr * (size_t)C : 0);
#pragma unroll
        for (int it = 0; it < V8; ++it)
          w[bi][it] = real[bi] ? __ldg(reinterpret_cast<const uint4*>(xp + (lane + 32 * it) * 8))
                               : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int bi = 0; bi < B; ++bi) {
        const int rl = rr + bi;
        float v[V8 * 8], s = 0.f;
        if (real[bi]) {
#pragma unroll
          for (int it = 0; it < V8; ++it) {
            const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = g16_ld2f<PT>(h + 2 * e);
              v[it * 8 + 2 * e] = f.x; v[it * 8 + 2 * e + 1] = f.y;
              s += f.x + f.y;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < V8 * 8; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / (float)C);
        float qd = 0.f;
#pragma unroll
        for (int k = 0; k < V8 * 8; ++k) { const float d = v[k] - mean; qd += d * d; }
        for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
        const bool finMean = ((__float_as_uint(mean) & 0x7f800000u) < 0x7f800000u);
        const float inv = (qd == 0.f && finMean) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
#pragma unroll
        for (int it = 0; it < V8; ++it) {
          const int ch = (lane + 32 * it) * 8, b = it * 8;
          uint4 o4; half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            oh[e] = __floats2half2_rn(
                __fmaf_rn((v[b + 2 * e]     - mean) * inv, sv[b + 2 * e],     ov[b + 2 * e]),
                __fmaf_rn((v[b + 2 * e + 1] - mean) * inv, sv[b + 2 * e + 1], ov[b + 2 * e + 1]));
          }
          const int kc = ch >> 5, c8 = ch & 24;
          *reinterpret_cast<uint4*>(myX + (size_t)kc * 512 + g16_sw32(rl, c8)) = o4;
        }
      }
    }
  } else {
    // C in {320, 384, 448}: 16 lanes/row, stream sc/of via __ldg to minimize register pressure.
    constexpr int V4 = C / 64;
    const int sub = lane >> 4, l16 = lane & 15;
#pragma unroll 1
    for (int rr = 0; rr < 16; rr += 4) {
      uint2 w[2][V4];
      bool real[2];
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const size_t sr = rowFn(rr + bi * 2 + sub);
        real[bi] = (sr != ~(size_t)0);
        const PT* xp = pair + (real[bi] ? sr * (size_t)C : 0);
#pragma unroll
        for (int it = 0; it < V4; ++it)
          w[bi][it] = real[bi] ? __ldg(reinterpret_cast<const uint2*>(xp + (l16 + 16 * it) * 4))
                               : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const int rl = rr + bi * 2 + sub;
        float v[V4 * 4], s = 0.f;
        if (real[bi]) {
#pragma unroll
          for (int it = 0; it < V4; ++it) {
            const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
            const float2 f0 = g16_ld2f<PT>(h), f1 = g16_ld2f<PT>(h + 2);
            v[it*4+0]=f0.x; v[it*4+1]=f0.y; v[it*4+2]=f1.x; v[it*4+3]=f1.y;
            s += f0.x + f0.y + f1.x + f1.y;
          }
        } else {
#pragma unroll
          for (int k = 0; k < V4 * 4; ++k) v[k] = 0.f;
        }
        for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o, 16);
        const float mean = __fdiv_rn(s, (float)C);
        float qd = 0.f;
#pragma unroll
        for (int k = 0; k < V4 * 4; ++k) { const float d = v[k] - mean; qd += d * d; }
        for (int o = 8; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o, 16);
        const bool finMean = ((__float_as_uint(mean) & 0x7f800000u) < 0x7f800000u);
        const float inv = (qd == 0.f && finMean) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
#pragma unroll
        for (int it = 0; it < V4; ++it) {
          const int ch = (l16 + 16 * it) * 4, b0 = it * 4;
          const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
          const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
          uint2 o2; half2* oh = reinterpret_cast<half2*>(&o2);
          oh[0] = __floats2half2_rn(__fmaf_rn((v[b0+0] - mean) * inv, s0.x, o0.x),
                                    __fmaf_rn((v[b0+1] - mean) * inv, s0.y, o0.y));
          oh[1] = __floats2half2_rn(__fmaf_rn((v[b0+2] - mean) * inv, s0.z, o0.z),
                                    __fmaf_rn((v[b0+3] - mean) * inv, s0.w, o0.w));
          const int kc = ch >> 5, c8 = ch & 24, sub4 = ch & 4;
          *reinterpret_cast<uint2*>(myX + (size_t)kc * 512 + g16_sw32(rl, c8) + sub4) = o2;
        }
      }
    }
  }
}

__host__ __device__ constexpr size_t gridPackedBytes(int C, int Wd) {
  return (((size_t)4 * (size_t)Wd * (size_t)C + (size_t)16 * (size_t)C) * sizeof(half) + 255) & ~(size_t)255;
}

template <int C, bool ALL_REG, bool WHOLE_K, int STAGES>
__host__ __device__ constexpr size_t gridSmemBytes() {
  if constexpr (ALL_REG) {
    // Phase 1+2 (overlapped W[0] in [0..128*C) while Bias reads sWb [128*C..160*C) and writes Ob [160*C..160*C+4096)):
    // At C=256: p12 = 44 KB, WHOLE_K p3 = 64 KB -> max = 64 KB (0 B extra SMEM, 2 static BAR.SYNC!).
    constexpr size_t p12 = (size_t)160 * (size_t)C + (WHOLE_K ? (size_t)4096 : (size_t)0);
    constexpr size_t p3  = WHOLE_K ? (size_t)256 * (size_t)C : (size_t)STAGES * G16_STAGE_BYTES;
    return p12 > p3 ? p12 : p3;
  } else {
    constexpr size_t tail = ((size_t)32 * (size_t)C > (size_t)STAGES * G16_STAGE_BYTES)
                          ? (size_t)32 * (size_t)C : (size_t)STAGES * G16_STAGE_BYTES;
    return (size_t)128 * (size_t)C + tail;
  }
}

template <int C>
__host__ __device__ constexpr size_t gridBiasTailSmem() {
  return (size_t)160 * (size_t)C;
}

// Pure per-card SMEM capacity check (unit-testable without GPU allocations):
// true iff C is supported and the card can seat 2 CTAs/SM for both the main kernel and bias tail.
template <class SmHoldsFn>
__host__ __device__ constexpr bool widthFitsCard(int C, SmHoldsFn smHoldsFn) {
  switch (C) {
    case 256:
      return (smHoldsFn(2, gridSmemBytes<256, true, true, 4>()) ||
              smHoldsFn(2, gridSmemBytes<256, true, false, 4>())) &&
             smHoldsFn(2, gridBiasTailSmem<256>());
    case 320: return smHoldsFn(2, gridSmemBytes<320, false, false, 4>()) && smHoldsFn(2, gridBiasTailSmem<320>());
    case 384: return smHoldsFn(2, gridSmemBytes<384, false, false, 4>()) && smHoldsFn(2, gridBiasTailSmem<384>());
    case 448: return smHoldsFn(2, gridSmemBytes<448, false, false, 4>()) && smHoldsFn(2, gridBiasTailSmem<448>());
    case 512: return smHoldsFn(2, gridSmemBytes<512, false, false, 4>()) && smHoldsFn(2, gridBiasTailSmem<512>());
    default:  return false;
  }
}

template <int C>
__global__ void packGridIn16_80K(const half* __restrict__ Wq, const half* __restrict__ Wk,
                                 const half* __restrict__ Wv, const half* __restrict__ Wg,
                                 const half* __restrict__ Wb, int Wd, int heads, half* __restrict__ out)
#if LF_OWN(4)
{
  if constexpr (LF_ON_SM90A) LF_TRAP      // (eligibleCard(): cc 80..89 or cc 100, never cc 90)
  static_assert(supportedC(C), "wide C in {256, 320, 384, 448, 512}");
  constexpr int KC32 = C / 32;
  const size_t nQkv = (size_t)4 * (size_t)Wd * (size_t)C;
  const size_t nWb  = (size_t)16 * (size_t)C;
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e < nQkv) {
    const int kl = (int)(e & 31);
    const size_t r1 = e >> 5;
    const int cl = (int)(r1 & 63);
    const size_t r2 = r1 >> 6;
    const int kc = (int)(r2 % (size_t)KC32);
    const int t  = (int)(r2 / (size_t)KC32);
    const int k  = kc * 32 + kl;
    const int srcCol = t * 64 + g16_perm32(cl);
    const int sec = srcCol / Wd, c = srcCol - sec * Wd;
    half v;
    if (sec == 0)      v = Wq[(size_t)c * (size_t)C + (size_t)k];
    else if (sec == 1) v = Wk[(size_t)c * (size_t)C + (size_t)k];
    else if (sec == 2) v = Wv[(size_t)k * (size_t)Wd + (size_t)c];
    else               v = Wg[(size_t)c * (size_t)C + (size_t)k];
    out[e] = v;
  } else if (e < nQkv + nWb) {
    const size_t f = e - nQkv;
    const int kl = (int)(f & 31);
    const size_t r1 = f >> 5;
    const int h  = (int)(r1 & 15);
    const int kc = (int)(r1 >> 4);
    const int k  = kc * 32 + kl;
    out[e] = (h < heads) ? Wb[(size_t)k * (size_t)heads + (size_t)h] : __float2half(0.f);
  }
}
#else
;
#endif

template <int C, class PT, bool TR, bool ALL_REG, bool WHOLE_K, int STAGES>
__global__ void __launch_bounds__(128, 2)
gridIn16RegFused80K(const PT* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                    const half* __restrict__ packedW, const float* __restrict__ gateBias,
                    half* __restrict__ qkvgOut, half* __restrict__ bias,
                    int n, int stride, int heads, int Wd, bool swapBias,
                    uint32_t q0, uint32_t count, uint32_t w0, uint32_t w1)
#if LF_OWN_AF3(2, 4)
{
#if defined(__CUDA_ARCH__) && (((LF_GRIDIN16_80 || defined(LF_GRIDIN16_80_STANDALONE)) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || ((LF_GRIDIN16_80_SM89 || defined(LF_GRIDIN16_80_STANDALONE)) && __CUDA_ARCH__ == 890))
  static_assert(supportedC(C), "wide C in {256, 320, 384, 448, 512}");
  static_assert(!WHOLE_K || ALL_REG, "WHOLE_K requires ALL_REG");
  constexpr int KS = C / 16, KC = C / 32;
  constexpr size_t WARP_X = (size_t)16 * (size_t)C * sizeof(half);
  constexpr size_t WB_OFF = (size_t)128 * (size_t)C;
  constexpr size_t W_OFF  = ALL_REG ? 0 : (size_t)128 * (size_t)C;

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = g16_sm(smem);

  const uint32_t row0 = q0 + blockIdx.x * 128u;
  const uint32_t qEnd = q0 + count;
  const bool needGemm = (row0 < w1) && (row0 + 128u > w0);
  if (!bias && !needGemm) return;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;
  const bool full = (row0 + 128u <= qEnd);
  const int NQ = 4 * Wd, NT64 = NQ >> 6;

  if (bias) {
    const half* WbSlab = packedW + (size_t)NQ * (size_t)C;
    const int nChunks = C / 64;
    for (int it = 0; it < nChunks; ++it) {
      const int idx = it * 128 + tid;
      const int kc = idx >> 6, inK = idx & 63, h = inK >> 2, c8 = (inK & 3) * 8;
      g16_cp16(smBase + (uint32_t)(WB_OFF + (size_t)kc * 1024 + (size_t)g16_sw32(h, c8) * 2),
               WbSlab + (size_t)idx * 8, true);
    }
    g16_cpCommit();
  }

  uint32_t xa[ALL_REG ? 2 : 1][KS][4];
  half* myX = reinterpret_cast<half*>(smem + (size_t)warp * WARP_X);
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  const uint32_t aLd0 = (uint32_t)(g16_sw32(lane & 15, (lane >> 4) * 8) * 2);

  auto srcOf = [&](uint32_t off) -> size_t {
    const uint32_t q = row0 + off;
    if (!full && q >= qEnd) return ~(size_t)0;
    if constexpr (!TR) return (size_t)q;
    const unsigned rAtt = q / nu, jAtt = q - rAtt * nu;
    return (size_t)jAtt * nu + rAtt;
  };

  g16_lnWarp16<C, PT>(pair, sc, of, myX, lane, [&](int rl) -> size_t {
    return srcOf((uint32_t)(warp * 32 + rl));
  });
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    const uint32_t base = myXBase + (uint32_t)(kc * 1024);
    g16_ldsm4(xa[0][kc * 2],     base + aLd0);
    g16_ldsm4(xa[0][kc * 2 + 1], base + (aLd0 ^ 32u));
  }
  __syncwarp();

  g16_lnWarp16<C, PT>(pair, sc, of, myX, lane, [&](int rl) -> size_t {
    return srcOf((uint32_t)(warp * 32 + 16 + rl));
  });
  __syncwarp();
  if constexpr (ALL_REG) {
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const uint32_t base = myXBase + (uint32_t)(kc * 1024);
      g16_ldsm4(xa[1][kc * 2],     base + aLd0);
      g16_ldsm4(xa[1][kc * 2 + 1], base + (aLd0 ^ 32u));
    }
  }

  const uint32_t dB0 = (uint32_t)(g16_sw32(tid >> 2, (tid & 3) * 8) * 2);
  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC8 = ((lane >> 3) & 1) * 8;
  const uint32_t ldB0 = (uint32_t)(g16_sw32(bRow0, bC8) * 2);

  auto issueTileWhole = [&](int t, int st) {
    const uint32_t baseDst = smBase + (uint32_t)(W_OFF + (size_t)st * (size_t)(128 * C)) + dB0;
    const half* baseSrc = packedW + (size_t)t * (size_t)(64 * C) + tid * 8;
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      g16_cp16(baseDst + (uint32_t)(kc * 4096),        baseSrc + (size_t)kc * 2048,        true);
      g16_cp16(baseDst + (uint32_t)(kc * 4096 + 2048), baseSrc + (size_t)kc * 2048 + 1024, true);
    }
    g16_cpCommit();
  };

  const int totalSteps = NT64 * KC;
  auto issueSlice = [&](int step) {
    const bool ok = (step < totalSteps);
    const uint32_t dst = smBase + (uint32_t)(W_OFF + (size_t)(step & (STAGES - 1)) * G16_STAGE_BYTES) + dB0;
    const half* src = packedW + (size_t)(ok ? step : 0) * 2048 + tid * 8;
    g16_cp16(dst, src, ok);
    g16_cp16(dst + 2048u, src + 1024, ok);
    g16_cpCommit();
  };

  // BAR #1: all warps finished reading myX (if ALL_REG) and Wb (if bias) landed in sWb.
  if (bias) g16_cpWait<0>();
  __syncthreads();

  // When WHOLE_K=true (ALL_REG=true, C=256), overlap W[0] prefetch into [0..128*C) 100% with Phase 2 Bias.
  if constexpr (WHOLE_K) {
    if (needGemm) issueTileWhole(0, 0);
  }

  // Phase 2: Direct 16-head Pair Bias (exact FP16-weight / FP32-accum HMMA.16816.F32).
  if (bias) {
    float bacc[2][2][4] = {};
    const int bbRow = (lane & 7) + 8 * (lane >> 4), bbC8 = ((lane >> 3) & 1) * 8;
    const uint32_t bLd0 = (uint32_t)(g16_sw32(bbRow, bbC8) * 2);
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const uint32_t wbSlice = smBase + (uint32_t)(WB_OFF + (size_t)kc * 1024);
      uint32_t bf0[4], bf1[4];
      g16_ldsm4(bf0, wbSlice + bLd0);
      g16_ldsm4(bf1, wbSlice + (bLd0 ^ 32u));
      g16_mmaF16(bacc[0][0], xa[0][kc * 2],     bf0[0], bf0[1]);
      g16_mmaF16(bacc[0][1], xa[0][kc * 2],     bf0[2], bf0[3]);
      g16_mmaF16(bacc[0][0], xa[0][kc * 2 + 1], bf1[0], bf1[1]);
      g16_mmaF16(bacc[0][1], xa[0][kc * 2 + 1], bf1[2], bf1[3]);
      if constexpr (ALL_REG) {
        g16_mmaF16(bacc[1][0], xa[1][kc * 2],     bf0[0], bf0[1]);
        g16_mmaF16(bacc[1][1], xa[1][kc * 2],     bf0[2], bf0[3]);
        g16_mmaF16(bacc[1][0], xa[1][kc * 2 + 1], bf1[0], bf1[1]);
        g16_mmaF16(bacc[1][1], xa[1][kc * 2 + 1], bf1[2], bf1[3]);
      } else {
        uint32_t a1_0[4], a1_1[4];
        const uint32_t xSlice = myXBase + (uint32_t)(kc * 1024);
        g16_ldsm4(a1_0, xSlice + aLd0);
        g16_ldsm4(a1_1, xSlice + (aLd0 ^ 32u));
        g16_mmaF16(bacc[1][0], a1_0, bf0[0], bf0[1]);
        g16_mmaF16(bacc[1][1], a1_0, bf0[2], bf0[3]);
        g16_mmaF16(bacc[1][0], a1_1, bf1[0], bf1[1]);
        g16_mmaF16(bacc[1][1], a1_1, bf1[2], bf1[3]);
      }
    }
    if constexpr (!WHOLE_K) __syncthreads();
    constexpr size_t OB_OFF = WHOLE_K ? ((size_t)160 * (size_t)C) : WB_OFF;
    half* Ob = reinterpret_cast<half*>(smem + OB_OFF) + (size_t)warp * 512;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int hBase = nt * 8 + tig * 2;
        Ob[hBase * 32 + rl0]       = __float2half(bacc[mt][nt][0] * G16_LOG2E);
        Ob[(hBase + 1) * 32 + rl0] = __float2half(bacc[mt][nt][1] * G16_LOG2E);
        Ob[hBase * 32 + rl1]       = __float2half(bacc[mt][nt][2] * G16_LOG2E);
        Ob[(hBase + 1) * 32 + rl1] = __float2half(bacc[mt][nt][3] * G16_LOG2E);
      }
    }
    __syncwarp();
    const uint32_t q = row0 + (uint32_t)(warp * 32 + lane);
    const bool okB = full || (q < qEnd);
    const unsigned qa = okB ? (q / nu) : 0u;
    const unsigned qb = okB ? (q - qa * nu) : 0u;
    const unsigned aIdx = TR ? qb : qa, bIdx = TR ? qa : qb;
    const unsigned bi = swapBias ? bIdx : aIdx, bj = swapBias ? aIdx : bIdx;
    const size_t baseOff = (size_t)bi * (size_t)stride + bj;
    const bool doPad = okB && (stride > n) && (bj + 1u == nu);
    for (int h = 0; h < heads; ++h) {
      if (okB) {
        half* dst = bias + (size_t)h * (size_t)nu * (size_t)stride + baseOff;
        *dst = Ob[h * 32 + lane];
        if (doPad) {
#pragma unroll 1
          for (int pj = n; pj < stride; ++pj) dst[pj - (int)bj] = __float2half(0.f);
        }
      }
    }
    if (!needGemm) return;
    if constexpr (!WHOLE_K) __syncthreads();
  }

  if constexpr (!WHOLE_K) {
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issueSlice(s);
  }

  auto runSlice = [&](uint32_t stB, int kc, float (&acc)[2][8][4]) {
    const uint32_t ldB1 = ldB0 ^ 32u;
    const int ks0 = kc * 2, ks1 = kc * 2 + 1;
    uint32_t af1_0[4], af1_1[4];
    if constexpr (!ALL_REG) {
      const uint32_t xSlice = myXBase + (uint32_t)(kc * 1024);
      g16_ldsm4(af1_0, xSlice + aLd0);
      g16_ldsm4(af1_1, xSlice + (aLd0 ^ 32u));
    }
    uint32_t bf[2][4];
    g16_ldsm4(bf[0], stB + ldB0);
    g16_ldsm4(bf[1], stB + ldB0 + 1024u);
    auto mmaPair = [&](int ks, int j0, const uint32_t (&breg)[4], const uint32_t (&a1)[4]) {
      g16_mmaF16(acc[0][j0],     xa[0][ks], breg[0], breg[1]);
      g16_mmaF16(acc[0][j0 + 1], xa[0][ks], breg[2], breg[3]);
      if constexpr (ALL_REG) {
        g16_mmaF16(acc[1][j0],     xa[1][ks], breg[0], breg[1]);
        g16_mmaF16(acc[1][j0 + 1], xa[1][ks], breg[2], breg[3]);
      } else {
        g16_mmaF16(acc[1][j0],     a1,        breg[0], breg[1]);
        g16_mmaF16(acc[1][j0 + 1], a1,        breg[2], breg[3]);
      }
    };
    mmaPair(ks0, 0, bf[0], af1_0);
    g16_ldsm4(bf[0], stB + ldB0 + 2048u);
    mmaPair(ks0, 2, bf[1], af1_0);
    g16_ldsm4(bf[1], stB + ldB0 + 3072u);
    mmaPair(ks0, 4, bf[0], af1_0);
    g16_ldsm4(bf[0], stB + ldB1);
    mmaPair(ks0, 6, bf[1], af1_0);
    g16_ldsm4(bf[1], stB + ldB1 + 1024u);
    mmaPair(ks1, 0, bf[0], af1_1);
    g16_ldsm4(bf[0], stB + ldB1 + 2048u);
    mmaPair(ks1, 2, bf[1], af1_1);
    g16_ldsm4(bf[1], stB + ldB1 + 3072u);
    mmaPair(ks1, 4, bf[0], af1_1);
    mmaPair(ks1, 6, bf[1], af1_1);
  };

  const uint32_t eStop = (w1 < qEnd) ? w1 : qEnd;
  const int gate0 = 3 * Wd;
  for (int t = 0; t < NT64; ++t) {
    float acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nj = 0; nj < 8; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0.f;

    if constexpr (WHOLE_K) {
      const int st = t & 1;
      g16_cpWait<0>();
      __syncthreads();
      if (t + 1 < NT64) issueTileWhole(t + 1, st ^ 1);
      const uint32_t tileBase = smBase + (uint32_t)(W_OFF + (size_t)st * (size_t)(128 * C));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) runSlice(tileBase + (uint32_t)(kc * 4096), kc, acc);
    } else {
      const int baseStep = t * KC;
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const int step = baseStep + kc;
        g16_cpWait<STAGES - 2>();
        __syncthreads();
        issueSlice(step + STAGES - 1);
        runSlice(smBase + (uint32_t)(W_OFF + (size_t)(step & (STAGES - 1)) * G16_STAGE_BYTES), kc, acc);
      }
    }

    const int cBase = t * 64;
    const int c0 = cBase + tig * 8, c1 = cBase + 32 + tig * 8;
    const bool hasGb0 = (gateBias != nullptr) && (cBase >= gate0);
    const bool hasGb1 = (gateBias != nullptr) && (cBase + 32 >= gate0);
    auto emitHalf = [&](int cStart, bool hasGb, int jOff) {
      const float4 gbA = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0)))     : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 gbB = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0) + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const uint32_t qA = row0 + (uint32_t)(warp * 32 + mt * 16 + g);
        const uint32_t qB = qA + 8u;
        if (qA >= w0 && qA < eStop) {
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(acc[mt][jOff+0][0] + gbA.x, acc[mt][jOff+0][1] + gbA.y);
          h[1] = __floats2half2_rn(acc[mt][jOff+1][0] + gbA.z, acc[mt][jOff+1][1] + gbA.w);
          h[2] = __floats2half2_rn(acc[mt][jOff+2][0] + gbB.x, acc[mt][jOff+2][1] + gbB.y);
          h[3] = __floats2half2_rn(acc[mt][jOff+3][0] + gbB.z, acc[mt][jOff+3][1] + gbB.w);
          *reinterpret_cast<uint4*>(qkvgOut + (size_t)(qA - w0) * (size_t)NQ + cStart) = o;
        }
        if (qB >= w0 && qB < eStop) {
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(acc[mt][jOff+0][2] + gbA.x, acc[mt][jOff+0][3] + gbA.y);
          h[1] = __floats2half2_rn(acc[mt][jOff+1][2] + gbA.z, acc[mt][jOff+1][3] + gbA.w);
          h[2] = __floats2half2_rn(acc[mt][jOff+2][2] + gbB.x, acc[mt][jOff+2][3] + gbB.y);
          h[3] = __floats2half2_rn(acc[mt][jOff+3][2] + gbB.z, acc[mt][jOff+3][3] + gbB.w);
          *reinterpret_cast<uint4*>(qkvgOut + (size_t)(qB - w0) * (size_t)NQ + cStart) = o;
        }
      }
    };
    emitHalf(c0, hasGb0, 0);
    emitHalf(c1, hasGb1, 4);
  }
  g16_cpWait<0>();
#else
  (void)pair; (void)sc; (void)of; (void)packedW; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)stride; (void)heads; (void)Wd; (void)swapBias; (void)q0; (void)count; (void)w0; (void)w1;
  __trap();
#endif
}
#else
;
#endif

template <int C, class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
gridBias16Tail80K(const PT* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                  const half* __restrict__ packedW, half* __restrict__ bias,
                  int n, int stride, int heads, int Wd, bool swapBias,
                  uint32_t q0, uint32_t count)
#if LF_OWN(5)
{
#if defined(__CUDA_ARCH__) && (((LF_GRIDIN16_80 || defined(LF_GRIDIN16_80_STANDALONE)) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || ((LF_GRIDIN16_80_SM89 || defined(LF_GRIDIN16_80_STANDALONE)) && __CUDA_ARCH__ == 890))
  static_assert(supportedC(C), "wide C in {256, 320, 384, 448, 512}");
  constexpr int KC = C / 32;
  constexpr size_t WARP_X = (size_t)16 * (size_t)C * sizeof(half);
  constexpr size_t WB_OFF = (size_t)128 * (size_t)C;

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = g16_sm(smem);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t row0 = q0 + blockIdx.x * 64u;
  const uint32_t qEnd = q0 + count;
  if (row0 >= qEnd) return;
  const bool full = (row0 + 64u <= qEnd);
  const unsigned nu = (unsigned)n;

  {
    const half* WbSlab = packedW + (size_t)(4 * Wd) * (size_t)C;
    const int nChunks = C / 64;
    for (int it = 0; it < nChunks; ++it) {
      const int idx = it * 128 + tid;
      const int kc = idx >> 6, inK = idx & 63, h = inK >> 2, c8 = (inK & 3) * 8;
      g16_cp16(smBase + (uint32_t)(WB_OFF + (size_t)kc * 1024 + (size_t)g16_sw32(h, c8) * 2),
               WbSlab + (size_t)idx * 8, true);
    }
    g16_cpCommit();
  }

  half* myX = reinterpret_cast<half*>(smem + (size_t)warp * WARP_X);
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  g16_lnWarp16<C, PT>(pair, sc, of, myX, lane, [&](int rl) -> size_t {
    const uint32_t q = row0 + (uint32_t)(warp * 16 + rl);
    if (!full && q >= qEnd) return ~(size_t)0;
    if constexpr (!TR) return (size_t)q;
    const unsigned rAtt = q / nu, jAtt = q - rAtt * nu;
    return (size_t)jAtt * nu + rAtt;
  });

  g16_cpWait<0>();
  __syncthreads();

  float bacc[2][4] = {};
  const uint32_t aLd0 = (uint32_t)(g16_sw32(lane & 15, (lane >> 4) * 8) * 2);
  const int bbRow = (lane & 7) + 8 * (lane >> 4), bbC8 = ((lane >> 3) & 1) * 8;
  const uint32_t bLd0 = (uint32_t)(g16_sw32(bbRow, bbC8) * 2);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    const uint32_t xSlice = myXBase + (uint32_t)(kc * 1024);
    const uint32_t wbSlice = smBase + (uint32_t)(WB_OFF + (size_t)kc * 1024);
    uint32_t af0[4], af1[4], bf0[4], bf1[4];
    g16_ldsm4(af0, xSlice + aLd0);
    g16_ldsm4(bf0, wbSlice + bLd0);
    g16_mmaF16(bacc[0], af0, bf0[0], bf0[1]);
    g16_mmaF16(bacc[1], af0, bf0[2], bf0[3]);
    g16_ldsm4(af1, xSlice + (aLd0 ^ 32u));
    g16_ldsm4(bf1, wbSlice + (bLd0 ^ 32u));
    g16_mmaF16(bacc[0], af1, bf1[0], bf1[1]);
    g16_mmaF16(bacc[1], af1, bf1[2], bf1[3]);
  }
  __syncthreads();
  half* Ob = reinterpret_cast<half*>(smem + WB_OFF) + (size_t)warp * 256;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int hBase = nt * 8 + tig * 2;
    Ob[hBase * 16 + g]           = __float2half(bacc[nt][0] * G16_LOG2E);
    Ob[(hBase + 1) * 16 + g]     = __float2half(bacc[nt][1] * G16_LOG2E);
    Ob[hBase * 16 + g + 8]       = __float2half(bacc[nt][2] * G16_LOG2E);
    Ob[(hBase + 1) * 16 + g + 8] = __float2half(bacc[nt][3] * G16_LOG2E);
  }
  __syncwarp();
  const int rL = lane & 15, hHalf = lane >> 4;
  const uint32_t q = row0 + (uint32_t)(warp * 16 + rL);
  const bool okB = full || (q < qEnd);
  const unsigned qa = okB ? (q / nu) : 0u;
  const unsigned qb = okB ? (q - qa * nu) : 0u;
  const unsigned aIdx = TR ? qb : qa, bIdx = TR ? qa : qb;
  const unsigned bi = swapBias ? bIdx : aIdx, bj = swapBias ? aIdx : bIdx;
  const size_t baseOff = (size_t)bi * (size_t)stride + bj;
  const bool doPad = okB && (stride > n) && (bj + 1u == nu);
  for (int h = hHalf; h < heads; h += 2) {
    if (okB) {
      half* dst = bias + (size_t)h * (size_t)nu * (size_t)stride + baseOff;
      *dst = Ob[h * 16 + rL];
      if (doPad) {
#pragma unroll 1
        for (int pj = n; pj < stride; ++pj) dst[pj - (int)bj] = __float2half(0.f);
      }
    }
  }
#else
  (void)pair; (void)sc; (void)of; (void)packedW; (void)bias;
  (void)n; (void)stride; (void)heads; (void)Wd; (void)swapBias; (void)q0; (void)count;
  __trap();
#endif
}
#else
;
#endif

#endif  // LF_GRIDIN16_80_ANY || defined(LF_GRIDIN16_80_STANDALONE)

// ============================================================================
// HOST DISPATCH & PACKED SLAB CACHE (CUDA-12.8 explicit types, !capturingNow())
// ============================================================================
#ifndef LF_GRIDIN16_80_STANDALONE

#if LF_GRIDIN16_80_ANY

inline bool eligibleCard() {
#if LF_GRIDIN16_TC5
  if (ccOf() == 100) return !proc().f32 && !M.flag("trunk.dialect.bf16TriAttBias");
#endif
  static LF_TLS int ok = -1;
  if (ok < 0) {
    const int cc = ccOf();
    ok = (bf16Kernels() && ((LF_GRIDIN16_80 && cc >= 80 && cc < 89) ||
                            (LF_GRIDIN16_80_SM89 && cc == 89))) ? 1 : 0;
  }
  return ok == 1;
}

inline int deviceSms() {
  static LF_TLS int sms = 0;
  if (!sms) {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    sms = v;
  }
  return sms;
}

inline bool wavesFilled128(size_t rows) {
  const size_t blks = (rows + 127) / 128;
  return blks >= (size_t)deviceSms() * 2;
}

using GridKey = std::tuple<const half*, const half*, const half*, const half*, const half*, int, int, int>;

struct GridPackCache {
  wide_ada_slab::HeldSlab storage{};
  half* slab = nullptr;  // typed view for the launch and optional grid80 borrower
  bool prepared = false;
  bool declined = false;  // no room at load-time ask: kept until FORGET_HOOKS so folds never depend on transient free VRAM
  std::map<GridKey, const half*> entries;
  bool hooked = false;
#if LF_GRIDIN16_TC5
  int device = -1;
  std::map<const half*, tc5gridwide::Maps> maps;
#endif

  void evict() {
    wide_ada_slab::freeHeldSlabOne(storage);
    slab = nullptr;
    prepared = false;
    declined = false;
    entries.clear();
#if LF_GRIDIN16_TC5
    maps.clear();
    device = -1;
#endif
  }

  void decline() {
    evict();
    declined = true;
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS GridPackCache GRID_CACHE;

inline bool useWholeK256() {
  return smHolds(2, gridSmemBytes<256, true, true, 4>());
}

template <int C, bool ALL_REG, bool WHOLE_K, int STAGES>
inline bool ensureGridAttr() {
  constexpr size_t smem = gridSmemBytes<C, ALL_REG, WHOLE_K, STAGES>();
  constexpr size_t tSmem = gridBiasTailSmem<C>();
  static LF_TLS int state = 0;  // 0 = unchecked, 1 = ready, -1 = unavailable
  if (state == 0) {
    if (capturingNow()) return false;
    if (!smHolds(2, smem) || !smHolds(2, tSmem)) { state = -1; return false; }
    cudaFuncAttributes a0{}, a1{}, b0{}, b1{};
#if LF_PAIR_FP16
    const cudaError_t e0 = cudaFuncGetAttributes(&a0, (gridIn16RegFused80K<C, half, false, ALL_REG, WHOLE_K, STAGES>));
    const cudaError_t e1 = cudaFuncGetAttributes(&a1, (gridIn16RegFused80K<C, half, true,  ALL_REG, WHOLE_K, STAGES>));
    const cudaError_t e2 = cudaFuncGetAttributes(&b0, (gridBias16Tail80K<C, half, false>));
    const cudaError_t e3 = cudaFuncGetAttributes(&b1, (gridBias16Tail80K<C, half, true>));
#else
    const cudaError_t e0 = cudaFuncGetAttributes(&a0, (gridIn16RegFused80K<C, __nv_bfloat16, false, ALL_REG, WHOLE_K, STAGES>));
    const cudaError_t e1 = cudaFuncGetAttributes(&a1, (gridIn16RegFused80K<C, __nv_bfloat16, true,  ALL_REG, WHOLE_K, STAGES>));
    const cudaError_t e2 = cudaFuncGetAttributes(&b0, (gridBias16Tail80K<C, __nv_bfloat16, false>));
    const cudaError_t e3 = cudaFuncGetAttributes(&b1, (gridBias16Tail80K<C, __nv_bfloat16, true>));
#endif
    const bool sm89 = (ccOf() == 89);
    auto ptxOk = [sm89](cudaError_t e, const cudaFuncAttributes& a) {
      return e == cudaSuccess && a.numRegs > 4 && (sm89 ? (LF_GRIDIN16_80_SM89 && a.binaryVersion == 89 && a.ptxVersion >= 89)
                                                        : (LF_GRIDIN16_80 && a.binaryVersion >= 80 && a.binaryVersion < 89 && a.ptxVersion >= 80));
    };
    const bool ok = ptxOk(e0, a0) && ptxOk(e1, a1) && ptxOk(e2, b0) && ptxOk(e3, b1);
    if (!ok) {
      cudaGetLastError();
      state = -1;
      return false;
    }
#if LF_PAIR_FP16
    smemAttr((gridIn16RegFused80K<C, half, false, ALL_REG, WHOLE_K, STAGES>), (int)smem);
    smemAttr((gridIn16RegFused80K<C, half, true,  ALL_REG, WHOLE_K, STAGES>), (int)smem);
    smemAttr((gridBias16Tail80K<C, half, false>), (int)tSmem);
    smemAttr((gridBias16Tail80K<C, half, true>),  (int)tSmem);
#else
    smemAttr((gridIn16RegFused80K<C, __nv_bfloat16, false, ALL_REG, WHOLE_K, STAGES>), (int)smem);
    smemAttr((gridIn16RegFused80K<C, __nv_bfloat16, true,  ALL_REG, WHOLE_K, STAGES>), (int)smem);
    smemAttr((gridBias16Tail80K<C, __nv_bfloat16, false>), (int)tSmem);
    smemAttr((gridBias16Tail80K<C, __nv_bfloat16, true>),  (int)tSmem);
#endif
    state = 1;
  }
  return state == 1;
}

// Single source of truth for per-card width eligibility (supportedC + sm_89 C==256 + 2-CTA SMEM + loaded ptxVersion).
// Shared by warm(), prepareModel() pack filtering, and prepareGrid16() launch gating.
inline bool cardCanLaunchC(int C) {
#if LF_GRIDIN16_TC5
  if (ccOf() == 100) {
    if (C != 256 && C != 320 && C != 384) return false;
    if (capturingNow()) return false;  // load/warm only, never probe in prepareGrid16
    int device;
    if (cudaPeekAtLastError() != cudaSuccess || !tc5opt::probe(cudaGetDevice(&device))) return false;
    static LF_TLS std::map<std::pair<int, int>, bool> checked;
    auto [it, fresh] = checked.emplace(std::make_pair(device, C), false);
    if (fresh) it->second = tc5opt::encoder() && tc5gridwide::probe(C);
    return it->second;
  }
#endif
  if (ccOf() == 89 && C != 256) return false;
  if (ccOf() != 89 && C == 256 && !LF_GRIDIN16_80_C256) return false;
  switch (C) {
    case 256:
#if LF_GRIDIN16_80
      if (useWholeK256()) return ensureGridAttr<256, true, true, 4>();
#endif
      return ensureGridAttr<256, true, false, 4>();
#if LF_GRIDIN16_80
    case 320: return ensureGridAttr<320, false, false, 4>();
    case 384: return ensureGridAttr<384, false, false, 4>();
    case 448: return ensureGridAttr<448, false, false, 4>();
    case 512: return ensureGridAttr<512, false, false, 4>();
#endif
    default:  return false;
  }
}

// Pre-probe loaded ptxVersion and smemAttr at model load time (outside any CUDA Graph capture).
inline void warm() {
  if (!eligibleCard() || capturingNow()) return;
#if LF_GRIDIN16_TC5
  if (ccOf() == 100) {
    for (int C : {256, 320, 384}) (void)cardCanLaunchC(C);
    return;
  }
#endif
#if LF_GRIDIN16_80
  for (int C : {256, 320, 384, 448, 512}) (void)cardCanLaunchC(C);
#else
  (void)cardCanLaunchC(256);
#endif
}

inline const half* findWarmWh(const std::string& k) {
  auto it = WH.find(k);
  return (it != WH.end()) ? it->second : nullptr;
}

inline const half* lookupGridPacked(const std::string& pre, int C, int Wd, int heads) {
  const half* Wq = findWarmWh(pre + ".qProjection");
  const half* Wk = findWarmWh(pre + ".kProjection");
  const half* Wv = findWarmWh(pre + ".vProjection");
  const half* Wg = findWarmWh(pre + ".gatingQuery");
  const half* Wb = findWarmWh(pre + ".pairBiasProjection");
  if (!Wq || !Wk || !Wv || !Wg || !Wb) return nullptr;
  auto it = GRID_CACHE.entries.find(GridKey{Wq, Wk, Wv, Wg, Wb, C, Wd, heads});
  return (it != GRID_CACHE.entries.end()) ? it->second : nullptr;
}

#if LF_GRIDIN16_TC5
inline bool makeWideMap(CUtensorMap& map, half* w, int C, int cols, int boxCols) {
  if ((uintptr_t)w & 15u) return false;
  const cuuint64_t dims[] = {(cuuint64_t)C, (cuuint64_t)cols}, strides[] = {(cuuint64_t)C * 2};
  const cuuint32_t box[] = {64u, (cuuint32_t)boxCols}, step[] = {1u, 1u};
  return tc5opt::encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, w, dims, strides, box, step,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                         CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
#endif

// Probe readiness & pre-pack ONLY card-launchable live wide grid-attention blocks into one contiguous
// heldPool() slab ONCE at model load (and again after FORGET_HOOKS clears caches). Must run outside capture.
// Declines cleanly (never lfFailJob/lfExit) when roomFor() or allocation fails, caching the decline for the
// loaded model so fold arithmetic never depends on transient per-fold free memory.
LF_ONCE_T void prepareModel()
#if LF_BODY_T
{
#if LF_GRIDIN16_TC5
  const bool wide = ccOf() == 100;
  if (wide && capturingNow()) return;
#endif
  GRID_CACHE.ensureHook();
  if (GRID_CACHE.prepared || GRID_CACHE.declined) return;
  if (capturingNow()) return;
  if (!eligibleCard() || int8Asked()) return;

  struct Target {
    std::string pre;
    int C, Wd, heads;
  };
  std::vector<Target> targets;
  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kSuffix = ".pairBiasProjection";
  for (const auto& kv : M.index) {
    const std::string& wbName = kv.first;
    if (!weightOnDevice(wbName, kv.second) || wbName.size() <= kSuffix.size()) continue;
    if (wbName.compare(wbName.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
    const std::string pre = wbName.substr(0, wbName.size() - kSuffix.size());
    if (msaFree && pre.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    if (isDeadGridAttention(pre)) continue;
    if (!M.has(pre + ".heads") || !M.has(pre + ".dimension")) continue;
    const int heads = (int)M.meta(pre + ".heads"), D = (int)M.meta(pre + ".dimension");
    if (heads < 1 || heads > 16 || D <= 0) continue;
#if LF_GRIDIN16_TC5
    if (wide && D != 32) continue;
#endif
    const int Wd = heads * D;
    if (Wd <= 0 || (Wd & 31) != 0) continue;
    const size_t wbLen = lenW(wbName);
    if (wbLen == 0 || (wbLen % (size_t)heads) != 0) continue;
    const int C = (int)(wbLen / (size_t)heads);
#if LF_GRIDIN16_TC5
    if (wide && (Wd != C || (C == 320 && !LF_LNH_MOL1))) continue;
#endif
    if (!cardCanLaunchC(C)) continue;
    const std::string qName  = pre + ".qProjection";
    const std::string kName  = pre + ".kProjection";
    const std::string vName  = pre + ".vProjection";
    const std::string gName  = pre + ".gatingQuery";
    const std::string scName = pre + ".actNormScale";
    const std::string ofName = pre + ".actNormOffset";
    const size_t qLen = (size_t)C * (size_t)Wd;
    if (!hasW(qName) || !hasW(kName) || !hasW(vName) || !hasW(gName) || !hasW(scName) || !hasW(ofName)) continue;
    if (lenW(qName) != qLen || lenW(kName) != qLen || lenW(vName) != qLen || lenW(gName) != qLen) continue;
    if (lenW(scName) != (size_t)C || lenW(ofName) != (size_t)C) continue;
#if LF_GRIDIN16_TC5
    if (wide) {
      const std::string gb = pre + ".gatingQueryBias";
      if (hasW(gb) && lenW(gb) != (size_t)C) continue;
      const float* gate = hasW(gb) ? W(gb) : nullptr;
      if (((uintptr_t)W(scName) | (uintptr_t)W(ofName) | (uintptr_t)gate) & 15u) continue;
    }
#endif
    targets.push_back({pre, C, Wd, heads});
  }
  if (targets.empty()) {
    GRID_CACHE.prepared = true;
    return;
  }

  // Upfront memory preflight: packed slab bytes PLUS any cold FP16 mirror bytes before calling Wh() or allocHeldSlab().
  size_t estSlabBytes = 0;
  std::vector<std::string> cold;
  cold.reserve(targets.size() * 5);
  for (const Target& t : targets) {
    estSlabBytes += gridPackedBytes(t.C, t.Wd);
    cold.push_back(t.pre + ".qProjection");
    cold.push_back(t.pre + ".kProjection");
    cold.push_back(t.pre + ".vProjection");
    cold.push_back(t.pre + ".gatingQuery");
    cold.push_back(t.pre + ".pairBiasProjection");
  }
  const size_t needBytes = estSlabBytes + coldHalfBytes(cold);
  if (needBytes > 0 && !roomFor(needBytes)) {
    GRID_CACHE.decline();
    return;
  }

  struct Spec {
    const half *Wq, *Wk, *Wv, *Wg, *Wb;
    int C, Wd, heads;
    const half** slot;
  };
  std::vector<Spec> specs;
  // Deduplicate directly into the eventual lookup map. Allocate every node before
  // taking the GPU slab, so a host allocation failure cannot strand the slab.
  decltype(GRID_CACHE.entries) entries;
  specs.reserve(targets.size());
  for (const Target& t : targets) {
    const half* Wq = Wh(t.pre + ".qProjection");
    const half* Wk = Wh(t.pre + ".kProjection");
    const half* Wv = Wh(t.pre + ".vProjection");
    const half* Wg = Wh(t.pre + ".gatingQuery");
    const half* Wb = Wh(t.pre + ".pairBiasProjection");
    if (!Wq || !Wk || !Wv || !Wg || !Wb) {
      GRID_CACHE.decline();
      return;
    }
    GridKey key{Wq, Wk, Wv, Wg, Wb, t.C, t.Wd, t.heads};
    auto [it, inserted] = entries.emplace(key, nullptr);
    if (inserted) specs.push_back({Wq, Wk, Wv, Wg, Wb, t.C, t.Wd, t.heads, &it->second});
  }
  if (specs.empty()) {
    GRID_CACHE.prepared = true;
    return;
  }

  size_t totalBytes = 0;
  for (const auto& s : specs) totalBytes += gridPackedBytes(s.C, s.Wd);

  // Evict any stale slab before allocating replacement so old and new slabs never coexist.
  GRID_CACHE.evict();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    GRID_CACHE.decline();
    return;
  }

#if LF_GRIDIN16_TC5
  decltype(GRID_CACHE.maps) maps;
  if (wide) {
    size_t off = 0;
    for (const auto& s : specs) {
      half* d = reinterpret_cast<half*>(guard.slab.ptr + off);
      auto& m = maps[d];
      if (!makeWideMap(m.proj, d, s.C, 4 * s.C, 128) ||
          !makeWideMap(m.bias, d + 4 * s.C * s.C, s.C, 16, 16)) {
        GRID_CACHE.decline();
        return;
      }
      off += gridPackedBytes(s.C, s.Wd);
    }
    CK(cudaGetDevice(&GRID_CACHE.device));
  }
#endif
  size_t byteOff = 0;
  for (const auto& s : specs) {
    half* d = reinterpret_cast<half*>(guard.slab.ptr + byteOff);
    byteOff += gridPackedBytes(s.C, s.Wd);
#if LF_GRIDIN16_TC5
    if (wide) {
      tc5opt::check(tc5gridwide::pack(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, d, s.C, STREAM), "tc5gridwide pack");
      *s.slot = d;
      continue;
    }
#endif
    const size_t nel = (size_t)4 * (size_t)s.Wd * (size_t)s.C + (size_t)16 * (size_t)s.C;
    const unsigned grid = (unsigned)((nel + 255) / 256);
    switch (s.C) {
      case 256: packGridIn16_80K<256><<<grid, 256, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
#if LF_GRIDIN16_80
      case 320: packGridIn16_80K<320><<<grid, 256, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
      case 384: packGridIn16_80K<384><<<grid, 256, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
      case 448: packGridIn16_80K<448><<<grid, 256, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
      case 512: packGridIn16_80K<512><<<grid, 256, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
#endif
      default: break;
    }
    CK(cudaGetLastError());  // (a launch that failed is a fault, not a full card)
    *s.slot = d;  // std::map insertions keep earlier nodes in place
  }
  pdlMarkPack();
  GRID_CACHE.entries.swap(entries);
#if LF_GRIDIN16_TC5
  GRID_CACHE.maps.swap(maps);
#endif
  GRID_CACHE.storage = guard.release();
  GRID_CACHE.slab = reinterpret_cast<half*>(GRID_CACHE.storage.ptr);
  GRID_CACHE.prepared = true;
}
#else
;
#endif

#if LF_GRIDIN16_TC5
// Vector loads from the pair and uint4 stores to QKVG. storeBias writes
// individual halves, including any padding at the end of each row.
inline bool canFuseGrid16(const float* pair, const half* qkvgOut, const half* bias, int n, int stride, bool first) {
  return pair && qkvgOut && !(((uintptr_t)pair | (uintptr_t)qkvgOut) & 15u) &&
         n > 0 && stride >= n && (!first || (bias && !((uintptr_t)bias & 1u)));
}

// Use the ordinary grid buffers. During capture a missing or undersized
// slot cannot be allocated or grown, even when it belongs to another family.
inline half* wideScratch(const char* name, size_t count) {
  if (capturingNow()) {
    const auto it = SCRATCH.find(SCRATCH_NS ? std::string(SCRATCH_NS) + name : heldAs(name));
    if (it == SCRATCH.end() || !it->second.first || it->second.second < count * sizeof(half))
      lfFailJob(std::string("tc5gridwide: scratch not sized before capture: ") + name);
  }
  half* p = scratch<half>(name, count, false);
  if (!p) lfFailJob(std::string("tc5gridwide: out of device memory for ") + name);
  return p;
}

template<class T> struct WideBuffers {
  T *bias = nullptr, *qkvg = nullptr;
  size_t rows = 0;

  // The TC5 case of gridAttention's row budget: D=32, Wd=C, non-streaming,
  // no wide8, gather or sparse workspace. Charge bias before asking for rows.
  bool prepare(const float* pair, const std::string& pre, int n, int C, int heads, int stride) {
    if (!pair || ((uintptr_t)pair & 15u) || stride < n) return false;
    bias = wideScratch("grid.bias", (size_t)heads * n * stride);
    const size_t minRows = LF_GRID_DIRECT && MASK_ALL_ONES && !hasW(pre + ".outputProjectionBias")
        ? flashGrid2RDirectMinRows(n, heads, 32) : SIZE_MAX;
    const bool direct = minRows <= (size_t)n;
    const size_t row = (size_t)n * C, perRow = row * (5 * sizeof(half) + (direct ? 0 : sizeof(half) + 8));
    const size_t spare = spareKept(cardBytes(), 16);
    const size_t tail = direct && minRows > 1 ? (minRows - 1) * row * sizeof(half) : 0;
    rows = std::max<size_t>(1, std::min<size_t>(n, CHUNK / (4 * row)));
    rows = std::max(rows, leverRows("grid.rows", perRow, n, spare + tail));
    if (direct && rows < minRows)
      rows = std::min(rows, std::max<size_t>(1, leverRows("grid.rows", perRow + row * sizeof(half), n, spare)));
    qkvg = wideScratch("grid.qkvg", (rows * n + 128) * 4 * C);
    return canFuseGrid16(pair, qkvg, bias, n, stride, true);
  }
};
#endif

inline bool prepareGrid16(const std::string& pre, int n, int C, int Wd, int heads, size_t pairs) {
#if LF_GRIDIN16_TC5
  if (ccOf() == 100) {
    // gridAttention only asks for T=half, !rawBias, !JOIN and an unsharded pair.
    // Short-pair QKVG can use a different LN reduction from the bias pass.
    if (!PAIR16 || proc().f32 || int8Asked() || n < 400 || Wd != C || heads != C / 32 ||
        (C != 256 && C != 320 && C != 384) || pairs != (size_t)n * n || pairs > UINT32_MAX - 256u ||
        RESIDUAL_UNTRANSPOSED || !GRID_CACHE.prepared || GRID_CACHE.declined ||
        !GRID_CACHE.slab || shortPair(pairs, C)) return false;
    int device;
    CK(cudaGetDevice(&device));
    if (device != GRID_CACHE.device) return false;
#if LF_WIDE_E8
    // A fused input would suppress the caller's KV8 pack and flash8Run.
    if (MASK_ALL_ONES && !FLASH_QHI && !hasW(pre + ".outputProjectionBias") && wideE8Attn(n, C))
      return false;
#endif
    const half* packed = lookupGridPacked(pre, C, Wd, heads);
    return packed && GRID_CACHE.maps.count(packed);
  }
#endif
  if (!eligibleCard() || !PAIR16 || int8Asked()) return false;
  if (!GRID_CACHE.prepared || GRID_CACHE.declined || GRID_CACHE.slab == nullptr) return false;
  if (heads < 1 || heads > 16 || Wd <= 0 || (Wd & 31) != 0) return false;
  // C=256 (Protenix-2) needs N >= 400 on 108-SM A100; sm_89 uses LF_GRIDIN16_80_SM89_MIN_N.
  // C in {320, 384, 448, 512} (Mol-1, OpenDDE-v2) win across all lengths N >= 192 (>= 85% wave fill).
  const int minN = (C == 256) ? (ccOf() == 89 ? LF_GRIDIN16_80_SM89_MIN_N : 400) : 192;
  if (n < minN) return false;
  if (pairs == 0 || pairs > (size_t)UINT32_MAX - 256u || !wavesFilled128(pairs)) return false;
  if (!cardCanLaunchC(C)) return false;
  return lookupGridPacked(pre, C, Wd, heads) != nullptr;
}

template <int C, bool TR, bool ALL_REG, bool WHOLE_K, int STAGES>
inline void launchGrid16Kernel(const float* pair, const float* sc, const float* of,
                               const half* packedW, const float* gateBias,
                               half* qkvgOut, half* bias,
                               int n, int stride, int heads, int Wd, bool swapBias,
                               size_t q0, size_t count, size_t w0, size_t w1) {
  constexpr size_t smem = gridSmemBytes<C, ALL_REG, WHOLE_K, STAGES>();
  const bool splitTail = (bias != nullptr) && (q0 == w0) && (w1 > w0) && (q0 + count > w1);
  const size_t gemmCount = splitTail ? (w1 - w0) : count;
  const unsigned grid = (unsigned)((gemmCount + 127) / 128);
#if LF_PAIR_FP16
  gridIn16RegFused80K<C, half, TR, ALL_REG, WHOLE_K, STAGES><<<grid, 128, smem, STREAM>>>(
      reinterpret_cast<const half*>(pair), sc, of, packedW, gateBias, qkvgOut, bias,
      n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
  CK(cudaGetLastError());
  if (splitTail) {
    const size_t tailCount = q0 + count - w1;
    const unsigned tGrid = (unsigned)((tailCount + 63) / 64);
    gridBias16Tail80K<C, half, TR><<<tGrid, 128, gridBiasTailSmem<C>(), STREAM>>>(
        reinterpret_cast<const half*>(pair), sc, of, packedW, bias,
        n, stride, heads, Wd, swapBias, (uint32_t)w1, (uint32_t)tailCount);
    CK(cudaGetLastError());
  }
#else
  gridIn16RegFused80K<C, __nv_bfloat16, TR, ALL_REG, WHOLE_K, STAGES><<<grid, 128, smem, STREAM>>>(
      reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, packedW, gateBias, qkvgOut, bias,
      n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1);
  CK(cudaGetLastError());
  if (splitTail) {
    const size_t tailCount = q0 + count - w1;
    const unsigned tGrid = (unsigned)((tailCount + 63) / 64);
    gridBias16Tail80K<C, __nv_bfloat16, TR><<<tGrid, 128, gridBiasTailSmem<C>(), STREAM>>>(
        reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, packedW, bias,
        n, stride, heads, Wd, swapBias, (uint32_t)w1, (uint32_t)tailCount);
    CK(cudaGetLastError());
  }
#endif
}

template <int C>
inline void runGrid16Width(const float* pair, const std::string& pre, const float* gateBias,
                           half* qkvgOut, half* bias, int n, int stride, int heads, int Wd,
                           bool tr, bool biasSwap, size_t q0, size_t count, size_t w0, size_t w1) {
  const half* pw = lookupGridPacked(pre, C, Wd, heads);
  const float* sc = W(pre + ".actNormScale");
  const float* of = W(pre + ".actNormOffset");
  if constexpr (C == 256) {
#if LF_SEER_SM89 && LF_SEER_SM89_WIDE && LF_SEER_SM89_FUSE_GIN && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU) && !defined(LF_GRIDIN16_80_STANDALONE)
    if (seer_sm89::FUSE_WANT && ccOf() == 89 && Wd == 256 && heads == 8 && (!bias || q0 == w0) &&
        (w0 % (size_t)n == 0) && (w1 % (size_t)n == 0) && (w1 > w0) &&
        (((uintptr_t)pair | (uintptr_t)sc | (uintptr_t)of | (uintptr_t)pw |
          (uintptr_t)qkvgOut | (uintptr_t)bias | (uintptr_t)gateBias) & 15u) == 0) {
      if (seer_sm89::meta().ginReady && seer_sm89::meta().maxW == 256) {
        const bool splitTail = (bias != nullptr) && (q0 == w0) && (w1 > w0) && (q0 + count > w1);
        const int r0i = (int)(w0 / (size_t)n);
        const int rowsi = (int)((w1 - w0) / (size_t)n);
        seer_sm89::launchGridIn16(tr, reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, pw, gateBias,
                                  qkvgOut, bias, n, stride, heads, Wd, biasSwap, r0i, rowsi,
                                  seer_sm89::FUSE_SCALE, STREAM);
        CK(cudaGetLastError());
        if (splitTail) {
          const size_t tailCount = q0 + count - w1;
          const unsigned tGrid = (unsigned)((tailCount + 63) / 64);
          if (tr)
            gridBias16Tail80K<256, __nv_bfloat16, true><<<tGrid, 128, gridBiasTailSmem<256>(), STREAM>>>(
                reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, pw, bias,
                n, stride, heads, Wd, biasSwap, (uint32_t)w1, (uint32_t)tailCount);
          else
            gridBias16Tail80K<256, __nv_bfloat16, false><<<tGrid, 128, gridBiasTailSmem<256>(), STREAM>>>(
                reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, pw, bias,
                n, stride, heads, Wd, biasSwap, (uint32_t)w1, (uint32_t)tailCount);
          CK(cudaGetLastError());
        }
        return;
      }
    }
#endif
#if LF_GRIDIN16_80
    if (useWholeK256()) {
      if (tr) launchGrid16Kernel<256, true,  true, true,  4>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
      else    launchGrid16Kernel<256, false, true, true,  4>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
    } else
#endif
    {
      if (tr) launchGrid16Kernel<256, true,  true, false, 4>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
      else    launchGrid16Kernel<256, false, true, false, 4>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
    }
  } else {
    if (tr) launchGrid16Kernel<C, true,  false, false, 4>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
    else    launchGrid16Kernel<C, false, false, false, 4>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
  }
}

inline void runGrid16(const float* pair, const std::string& pre, const float* gateBias,
                      half* qkvgOut, half* bias, int n, int C, int stride, int heads, int Wd,
                      bool tr, bool biasSwap, size_t q0, size_t count, size_t w0, size_t w1) {
#if LF_GRIDIN16_TC5
  if (ccOf() == 100) {
    // No stock LN or concatenated weight was prepared for this pass. A
    // broken launch contract must unwind the job, even on a later window.
    const size_t pairs = (size_t)n * n;
    if (!canFuseGrid16(pair, qkvgOut, bias, n, stride, w0 == 0) || ((uintptr_t)gateBias & 15u) ||
        pairs > UINT32_MAX - 256u || q0 != w0 || w1 <= w0 || w1 > pairs ||
        count != (w0 ? w1 - w0 : pairs))
      lfFailJob("tc5gridwide: invalid buffers or grid window for " + pre);
    const half* packed = lookupGridPacked(pre, C, Wd, heads);
    const auto it = GRID_CACHE.maps.find(packed);
    if (!packed || it == GRID_CACHE.maps.end())
      lfFailJob("tc5gridwide: missing prepared weights for " + pre);
    tc5gridwide::Args p{pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), gateBias,
                        qkvgOut, w0 == 0 ? bias : nullptr, n, stride, (unsigned)w0,
                        (unsigned)(q0 + count), (unsigned)w1, tr, biasSwap};
    const cudaError_t err = tc5gridwide::launch(C, it->second, p, STREAM);
    if (err != cudaSuccess)
      lfFailJob("tc5gridwide: launch failed for " + pre + ": " + cudaGetErrorString(err));
    return;
  }
#endif
  switch (C) {
    case 256: runGrid16Width<256>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
#if LF_GRIDIN16_80
    case 320: runGrid16Width<320>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
    case 384: runGrid16Width<384>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
    case 448: runGrid16Width<448>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
    case 512: runGrid16Width<512>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
#endif
    default:  break;
  }
}

#else

inline void warm() {}
inline void prepareModel() {}
inline bool prepareGrid16(const std::string&, int, int, int, int, size_t) { return false; }
inline void runGrid16(const float*, const std::string&, const float*, half*, half*,
                      int, int, int, int, int, bool, bool, size_t, size_t, size_t, size_t) {}

#endif  // LF_GRIDIN16_80_ANY

#endif  // LF_GRIDIN16_80_STANDALONE

}  // namespace grid16_80
