// Wide-pair Grid Attention Input Projection + LN + Pair Bias (C in {256, 320, 384, 448, 512})
// on Ampere mma.sync (sm_80..sm_88 ONLY: bf16Kernels() && ccOf() >= 80 && ccOf() < 89).
// Gated off on Turing (sm_75), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120).
//
// Two independently toggleable tracks:
//   1. Track I8 (-DLF_GRID80_I8=1, default 1; Ampere sm_80..sm_88 ONLY):
//      Runtime gate (Option A, purely by (model, shape, card) + loaded ptxVersion in [80, 89)):
//        bf16Kernels() && ccOf() >= 80 && ccOf() < 89 && int8Asked() && PAIR16 &&
//        C in {256, 320, 384, 448, 512} && 1 <= heads <= 16 && Wd > 0 && (Wd & 31) == 0 &&
//        0 < pairs <= UINT32_MAX - 256 && smHolds(minB, minSm) && (pairs + 127) / 128 >= deviceSms() * minB
//        (and !rawBias && !gFused && !mg::splitting(pair) && !GRID_JOIN.want in gridAttention).
//      - packRF80I8K<C>: packs Wq/Wk/Wv/Wg + Wb into one contiguous heldPool() slab of
//        [NT64][KC64][64][64] perm32-ordered int8 + [KS32][16][32] Wb + per-col inv scales using
//        uint32 bit-max + __fdiv_rn (zero/tiny -> 0.f; non-finite NaN/Inf -> quiet NaN scale).
//      - gridInI8RegFused80K<C, PT, TR, WHOLE_K>: 2-barrier register-fused LN + overlapped
//        warp-private 16-head Pair Bias + BN=64 IMMA.16832.S8 QKV/Gate projection:
//          * Zero X8 HBM traffic, zero grid.rawbias, zero biasLayoutK, zero addGateBiasK.
//          * 3 CTAs/SM for C == 256 (32 KB SMEM) and 2 CTAs/SM for C in {320, 384, 448, 512}.
//          * 2-barrier overlapped pipeline: W[0] cp.async starts right after BAR #1 and overlaps
//            100% with warp-private Phase 2 Bias (cuts static BAR.SYNC 5 -> 2 in WHOLE_K=true
//            with 0 B extra SMEM across all 5 widths).
//          * NaN/Inf-propagating uint32 bit-max + __fdiv_rn + __fmaf_rn(..., 12582912.f) quantizer
//            (non-finite live rows -> quiet NaN scale; padding rows stay exact 0.0).
//      - gridBiasI8Tail80K<C, PT, TR>: high-occupancy bias-only tail kernel used when VRAM forces
//        multi-chunking (bit-identical bias to gridInI8RegFused80K; eliminates wave-tail imbalance
//        on [w1, pairs)).
//   2. Track F16 (-DLF_GRID80_F16=1, default 1; Ampere sm_80..sm_88 ONLY):
//      Runtime gate: bf16Kernels() && ccOf() >= 80 && ccOf() < 89 &&
//        C in {256, 320, 384, 448, 512} && Wd > 0 && (Wd & 31) == 0 && pairs >= 4096 &&
//        fitsSmem(F16_SMEM_3) (and !gFused && !anyI8 && !mg::splitting(pair) in gridAttention).
//      - packWqF16SlabK: packs zero-copy Wq/Wk/Wv/Wg directly into [NT][KC32][128][32] perm32-ordered
//        half slabs (replaces Wh(qkvg) 1-to-1 -> 0 B extra persistent VRAM).
//      - gridIn16Gemm80K<C, STAGES>: 4-warp 128x128x32 exact 0-ULP FP16-weight / F32-accum HMMA.16816
//        (STAGES=5 80 KB / 2 CTAs/SM when smHolds(2, 80 KB) on 164 KB sm_80; STAGES=3 48 KB / 2 CTAs/SM
//        on 100 KB sm_86), non-transposed ldsm4, zero-SMEM direct STG.128, fused gateBias.
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstdint>
#include <type_traits>
#endif
#ifndef LF_GRID80_STANDALONE
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>
#endif

#ifndef LF_GRID80_I8
#define LF_GRID80_I8 1
#endif
#ifndef LF_GRID80_F16
#define LF_GRID80_F16 1
#endif
#ifndef LF_GRID80_I8_SM89
#define LF_GRID80_I8_SM89 1
#endif
#ifndef LF_GRID80_I8_SM89_ALL
#define LF_GRID80_I8_SM89_ALL 0
#endif

namespace grid80 {

constexpr size_t F16_STAGE_BYTES = 16384;          // (128 + 128) * 32 half
constexpr size_t F16_SMEM_3 = 3 * F16_STAGE_BYTES; // 48 KB -> 2 CTAs/SM on 100 KB cards
constexpr size_t F16_SMEM_5 = 5 * F16_STAGE_BYTES; // 80 KB -> 2 CTAs/SM on 164 KB sm_80 (A100/A30)
constexpr float GR80_LOG2E = 1.4426950408889634074f;

__device__ __forceinline__ uint32_t gr80_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void gr80_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void gr80_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gr80_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void gr80_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void gr80_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void gr80_mmaF16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

// Exact int32->float for |n| < 2^22 (C <= 256: 256*127^2 = 4,128,768 < 4,194,304); standard cast for C > 256.
template <int C>
__device__ __forceinline__ float gr80_fiC(int n) {
  if constexpr (C <= 256) return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f;
  else return (float)n;
}

// Permute 32-col group so MMA lane (j=0..3, tig, e=0..1) lands on 8 contiguous canonical cols [tig*8 .. tig*8+7].
__host__ __device__ __forceinline__ int gr80_perm32(int cl) {
  return (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
}

__device__ __forceinline__ int gr80_sw32(int row, int c16) {
  return row * 32 + (c16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ int gr80_sw64(int row, int c16) {
  return row * 64 + (c16 ^ (((row >> 1) & 3) << 4));
}

__device__ __forceinline__ int gr80_sw16(int row, int c8) {
  return row * 32 + (c8 ^ (((row >> 1) & 3) << 3));
}

// Fast NaN/Inf-safe quantize of 4 floats to packed s8x4 (caller guarantees qs == 0 when row is non-finite or tiny).
__device__ __forceinline__ uint32_t gr80_q4s8(float a, float b, float c, float d, float qs) {
  if (qs == 0.f) return 0u;
  auto rb = [](float v) { return __float_as_uint(v) & 255u; };
  return rb(__fmaf_rn(a, qs, 12582912.f)) |
         (rb(__fmaf_rn(b, qs, 12582912.f)) << 8) |
         (rb(__fmaf_rn(c, qs, 12582912.f)) << 16) |
         (rb(__fmaf_rn(d, qs, 12582912.f)) << 24);
}

template <class PT>
__device__ __forceinline__ float2 gr80_ld2f(const PT* p) {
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

// ============================================================================
// TRACK I8: Single-Kernel 2-Barrier Register-Fused Ampere INT8 (sm_80..sm_88 ONLY)
// ============================================================================

__host__ __device__ constexpr size_t packedI8Bytes(int C, int Wd) {
  return (((size_t)4 * Wd * C + (size_t)16 * C + (size_t)(4 * Wd + 16) * sizeof(float) + 255) & ~(size_t)255);
}

template <int C> __host__ __device__ constexpr int i8MinBlocks() { return C <= 256 ? 3 : 2; }

// SMEM layout (note 80*C + 4608 <= 128*C for ALL C >= 256):
//   Phase 1: [0..64*C) = myX (4 warps x 16*C), [64*C..80*C) = sWb, [80*C+4096..80*C+4608) = sRowScale.
//   Phase 2: W[0] prefetches into [0..64*C) (WHOLE_K) or [0..16384) (!WHOLE_K), overlapped with
//            warp-private Bias reading sWb [64*C..80*C) and transposing in Ob [80*C..80*C+4096)!
//   Phase 3: [0..128*C) double-buffered W (WHOLE_K) or [0..16384) 4-stage BK=64 ring (!WHOLE_K).
template <int C, bool WHOLE_K> __host__ __device__ constexpr size_t i8Smem() {
  if constexpr (WHOLE_K) {
    return (size_t)128 * C;
  } else {
    return (size_t)80 * C + (size_t)4608;
  }
}

template <int C> __host__ __device__ constexpr size_t biasTailSmem() {
  // 4 warps x 16*C (myX) + 16*C (sWb) + 2048 B (4 warps x 16 heads x 16 rows x 2 B) + 256 B (sRowScale[64])
  return (size_t)80 * C + (size_t)2304;
}

// Pack zero-copy Wq(Wd,C), Wk(Wd,C), Wv(C,Wd), Wg(Wd,C) into [NT64][KC64][64][64] perm32-ordered int8
// + Wb(C,heads) into [KS32][16][32] int8 + float wScale[4*Wd] + float wbScale[16].
// Separates zero/tiny (mxBits <= 0x0d800000u -> 0.f) from non-finite (mxBits >= 0x7f800000u -> quiet NaN
// 0x7fc00000u scale) so broken weight columns propagate NaN to output instead of silently zeroing.
template <int C>
__global__ void packRF80I8K(const half* __restrict__ Wq, const half* __restrict__ Wk,
                            const half* __restrict__ Wv, const half* __restrict__ Wg,
                            const half* __restrict__ Wb, int Wd, int heads, uint8_t* __restrict__ out)
#if LF_OWN(4)
{
  if constexpr (LF_NEVER_80UP || LF_NEVER_CC8) LF_TRAP      // (int8Asked() or ccOf() == 89 && fp8Tensor())
  const int bidx = (int)blockIdx.x;
  const int k = (int)threadIdx.x;
  const int NQ = 4 * Wd;
  float wv = 0.f;
  int srcCol = 0;
  if (bidx < NQ) {
    const int t = bidx >> 6, cl = bidx & 63;
    srcCol = t * 64 + gr80_perm32(cl);
    const int sec = srcCol / Wd, c = srcCol - sec * Wd;
    if (sec == 0)      wv = __half2float(Wq[(size_t)c * C + k]);
    else if (sec == 1) wv = __half2float(Wk[(size_t)c * C + k]);
    else if (sec == 2) wv = __half2float(Wv[(size_t)k * Wd + c]);
    else               wv = __half2float(Wg[(size_t)c * C + k]);
  } else {
    const int h = bidx - NQ;
    if (h < heads) wv = __half2float(Wb[(size_t)k * heads + h]);
  }
  __shared__ uint32_t mx_[C];
  mx_[k] = __float_as_uint(wv) & 0x7fffffffu;
  __syncthreads();
  for (int s = C; s > 1;) {
    const int h = (s + 1) / 2;
    if (k < s - h) {
      const uint32_t a = mx_[k], b = mx_[k + h];
      mx_[k] = a > b ? a : b;
    }
    __syncthreads();
    s = h;
  }
  const uint32_t mxBits = mx_[0];
  const bool nonFinite = (mxBits >= 0x7f800000u);
  const bool valid = !nonFinite && (mxBits > 0x0d800000u);
  const float mx = __uint_as_float(mxBits);
  const float sc = valid ? __fdiv_rn(127.f, mx) : 0.f;
  const int8_t qv = valid ? (int8_t)max(-127, min(127, __float2int_rn(wv * sc))) : (int8_t)0;
  const float outScale = nonFinite ? __uint_as_float(0x7fc00000u)
                                   : (valid ? __fdiv_rn(mx, 127.f) : 0.f);
  if (bidx < NQ) {
    const int t = bidx >> 6, cl = bidx & 63, kc = k >> 6, kl = k & 63;
    const size_t dst = (size_t)t * 64 * C + ((size_t)kc * 64 + cl) * 64 + kl;
    reinterpret_cast<int8_t*>(out)[dst] = qv;
    if (k == 0) {
      float* wScale = reinterpret_cast<float*>(out + (size_t)NQ * C + (size_t)16 * C);
      wScale[srcCol] = outScale;
    }
  } else {
    const int h = bidx - NQ, ks = k >> 5, kl = k & 31;
    int8_t* wbDst = reinterpret_cast<int8_t*>(out + (size_t)NQ * C);
    wbDst[((size_t)ks * 16 + h) * 32 + kl] = qv;
    if (k == 0) {
      float* wbScale = reinterpret_cast<float*>(out + (size_t)NQ * C + (size_t)16 * C + (size_t)NQ * sizeof(float));
      wbScale[h] = outScale;
    }
  }
}
#else
;
#endif

template <int C, class PT, bool TR, bool WHOLE_K>
__global__ void __launch_bounds__(128, i8MinBlocks<C>())
gridInI8RegFused80K(const PT* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                    const uint8_t* __restrict__ packedW, const float* __restrict__ gateBias,
                    half* __restrict__ qkvgOut, half* __restrict__ bias,
                    int n, int stride, int heads, int Wd, bool swapBias,
                    uint32_t q0, uint32_t count, uint32_t w0, uint32_t w1,
                    unsigned* __restrict__ ovf = nullptr)
#if LF_OWN2(5, 4)
{
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_GRID80_I8_SM89 && __CUDA_ARCH__ == 890))
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "wide C multiple of 64");
  constexpr int KS = C / 32, KC = C / 64;
  constexpr int WARP_X = 16 * C;
  constexpr size_t WB_OFF = (size_t)64 * C;
  constexpr size_t OB_OFF = (size_t)80 * C;
  constexpr size_t RS_OFF = OB_OFF + 4096;

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = gr80_sm(smem);
  float* sRowScale = reinterpret_cast<float*>(smem + RS_OFF);

  const uint32_t row0_init = q0 + blockIdx.x * 128u;
  const uint32_t qEnd_init = q0 + count;
  const bool needGemm = (row0_init < w1) && (row0_init + 128u > w0);
  if (!bias && !needGemm) return;

  // Prefetch Wb (16 * C <= 8 KB) into [64*C..80*C) while LN runs.
  if (bias) {
    const int tid = (int)threadIdx.x;
    const int8_t* WbSlab = reinterpret_cast<const int8_t*>(packedW + (size_t)(4 * Wd) * C);
#pragma unroll
    for (int it = 0; it < (C + 127) / 128; ++it) {
      const int idx = it * 128 + tid;
      if (C % 128 == 0 || idx < C) {
        const int ks = idx >> 5, inK = idx & 31, h = inK >> 1, c16 = (inK & 1) * 16;
        gr80_cp16(smBase + (uint32_t)(WB_OFF + ks * 512 + gr80_sw32(h, c16)), WbSlab + (size_t)idx * 16, true);
      }
    }
    gr80_cpCommit();
  }

  // Phase 1: 16B/8B-vectorized 2-pass FP32 LN -> warp-private int8 Xs -> ldsm4 into register-resident xa[2][KS][4].
  uint32_t xa[2][KS][4];
  {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned char* myX = smem + (size_t)warp * WARP_X;
    const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
    const uint32_t aLdOff = (uint32_t)gr80_sw32(lane & 15, (lane >> 4) * 16);
    const unsigned nu = (unsigned)n;
    const bool full = (row0_init + 128u <= qEnd_init);
    auto srcOf = [&](uint32_t off) -> size_t {
      const uint32_t q = row0_init + off;
      if constexpr (!TR) return (size_t)q;
      const unsigned rAtt = q / nu, jAtt = q - rAtt * nu;
      return (size_t)jAtt * nu + rAtt;
    };

    if constexpr (C % 256 == 0) {
      constexpr int V8 = C / 256;
      constexpr int B = (C == 256) ? 4 : 2;
      float sv[V8 * 8], ov[V8 * 8];
#pragma unroll
      for (int it = 0; it < V8; ++it) {
        const int ch = (lane + 32 * it) * 8, b = it * 8;
        float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
        float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + ch + 4));
        float4 o1 = __ldg(reinterpret_cast<const float4*>(of + ch + 4));
        sv[b+0]=s0.x; sv[b+1]=s0.y; sv[b+2]=s0.z; sv[b+3]=s0.w;
        sv[b+4]=s1.x; sv[b+5]=s1.y; sv[b+6]=s1.z; sv[b+7]=s1.w;
        ov[b+0]=o0.x; ov[b+1]=o0.y; ov[b+2]=o0.z; ov[b+3]=o0.w;
        ov[b+4]=o1.x; ov[b+5]=o1.y; ov[b+6]=o1.z; ov[b+7]=o1.w;
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
        for (int rr = 0; rr < 16; rr += B) {
          uint4 w[B][V8];
#pragma unroll
          for (int bi = 0; bi < B; ++bi) {
            const uint32_t off = (uint32_t)(warp * 32 + mt * 16 + rr + bi);
            const bool ok = full || (row0_init + off < qEnd_init);
            const PT* xp = pair + (ok ? srcOf(off) * (size_t)C : 0);
#pragma unroll
            for (int it = 0; it < V8; ++it)
              w[bi][it] = ok ? __ldg(reinterpret_cast<const uint4*>(xp + (lane + 32 * it) * 8)) : make_uint4(0u, 0u, 0u, 0u);
          }
#pragma unroll
          for (int bi = 0; bi < B; ++bi) {
            const int rl = rr + bi, lr = warp * 32 + mt * 16 + rl;
            const bool ok = full || (row0_init + (uint32_t)lr < qEnd_init);
            float v[V8 * 8], s = 0.f;
#pragma unroll
            for (int it = 0; it < V8; ++it) {
              const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                float2 f = gr80_ld2f<PT>(h + 2 * e);
                v[it * 8 + 2 * e] = f.x; v[it * 8 + 2 * e + 1] = f.y;
                s += f.x + f.y;
              }
            }
            for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
            const float mean = s * (1.f / C);
            float qd = 0.f;
#pragma unroll
            for (int k = 0; k < V8 * 8; ++k) { float d = v[k] - mean; qd += d * d; }
            for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
            const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / C) + 1e-5f);
            uint32_t mxBits = 0u;
#pragma unroll
            for (int k = 0; k < V8 * 8; ++k) {
              v[k] = __fmaf_rn((v[k] - mean) * inv, sv[k], ov[k]);
              const uint32_t ab = __float_as_uint(v[k]) & 0x7fffffffu;
              mxBits = ab > mxBits ? ab : mxBits;
            }
            for (int o = 16; o; o >>= 1) {
              const uint32_t other = __shfl_xor_sync(~0u, mxBits, o);
              mxBits = other > mxBits ? other : mxBits;
            }
            const bool nonFinite = ok && (!isfinite(mean) || !isfinite(qd) || mxBits >= 0x7f800000u);
            const bool okS = ok && !nonFinite && (mxBits > 0x0d800000u);
            const float mx = __uint_as_float(mxBits);
            const float qs = okS ? __fdiv_rn(127.f, mx) : 0.f;
            const float rs = nonFinite ? __uint_as_float(0x7fc00000u)
                                       : (okS ? __fdiv_rn(mx, 127.f) : 0.f);
            if (lane == 0) sRowScale[lr] = rs;
#pragma unroll
            for (int it = 0; it < V8; ++it) {
              const int ch = (lane + 32 * it) * 8, b = it * 8;
              uint2 o2;
              o2.x = gr80_q4s8(v[b+0], v[b+1], v[b+2], v[b+3], qs);
              o2.y = gr80_q4s8(v[b+4], v[b+5], v[b+6], v[b+7], qs);
              const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub8 = inK & 8;
              *reinterpret_cast<uint2*>(myX + (size_t)ks * 512 + gr80_sw32(rl, c16) + sub8) = o2;
            }
          }
        }
        __syncwarp();
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) gr80_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
        __syncwarp();
      }
    } else {
      // C in {320, 384, 448}: cache sv/ov in registers (2 CTAs/SM, zero extra __ldg in LN loop).
      constexpr int V4 = C / 64;
      const int sub = lane >> 4, l16 = lane & 15;
      float sv[V4 * 4], ov[V4 * 4];
#pragma unroll
      for (int it = 0; it < V4; ++it) {
        const int ch = (l16 + 16 * it) * 4, b = it * 4;
        const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
        const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
        sv[b+0]=s0.x; sv[b+1]=s0.y; sv[b+2]=s0.z; sv[b+3]=s0.w;
        ov[b+0]=o0.x; ov[b+1]=o0.y; ov[b+2]=o0.z; ov[b+3]=o0.w;
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
        for (int rr = 0; rr < 16; rr += 4) {
          uint2 w[2][V4];
#pragma unroll
          for (int bi = 0; bi < 2; ++bi) {
            const uint32_t off = (uint32_t)(warp * 32 + mt * 16 + rr + bi * 2 + sub);
            const bool ok = full || (row0_init + off < qEnd_init);
            const PT* xp = pair + (ok ? srcOf(off) * (size_t)C : 0);
#pragma unroll
            for (int it = 0; it < V4; ++it)
              w[bi][it] = ok ? __ldg(reinterpret_cast<const uint2*>(xp + (l16 + 16 * it) * 4)) : make_uint2(0u, 0u);
          }
#pragma unroll
          for (int bi = 0; bi < 2; ++bi) {
            const int rl = rr + bi * 2 + sub, lr = warp * 32 + mt * 16 + rl;
            const bool ok = full || (row0_init + (uint32_t)lr < qEnd_init);
            float v[V4 * 4], s = 0.f;
#pragma unroll
            for (int it = 0; it < V4; ++it) {
              const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
              float2 f0 = gr80_ld2f<PT>(h), f1 = gr80_ld2f<PT>(h + 2);
              v[it*4+0]=f0.x; v[it*4+1]=f0.y; v[it*4+2]=f1.x; v[it*4+3]=f1.y;
              s += f0.x + f0.y + f1.x + f1.y;
            }
            for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o, 16);
            const float mean = __fdiv_rn(s, (float)C);
            float qd = 0.f;
#pragma unroll
            for (int k = 0; k < V4 * 4; ++k) { float d = v[k] - mean; qd += d * d; }
            for (int o = 8; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o, 16);
            const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / C) + 1e-5f);
            uint32_t mxBits = 0u;
#pragma unroll
            for (int k = 0; k < V4 * 4; ++k) {
              v[k] = __fmaf_rn((v[k] - mean) * inv, sv[k], ov[k]);
              const uint32_t ab = __float_as_uint(v[k]) & 0x7fffffffu;
              mxBits = ab > mxBits ? ab : mxBits;
            }
            for (int o = 8; o; o >>= 1) {
              const uint32_t other = __shfl_xor_sync(~0u, mxBits, o, 16);
              mxBits = other > mxBits ? other : mxBits;
            }
            const bool nonFinite = ok && (!isfinite(mean) || !isfinite(qd) || mxBits >= 0x7f800000u);
            const bool okS = ok && !nonFinite && (mxBits > 0x0d800000u);
            const float mx = __uint_as_float(mxBits);
            const float qs = okS ? __fdiv_rn(127.f, mx) : 0.f;
            const float rs = nonFinite ? __uint_as_float(0x7fc00000u)
                                       : (okS ? __fdiv_rn(mx, 127.f) : 0.f);
            if (l16 == 0) sRowScale[lr] = rs;
#pragma unroll
            for (int it = 0; it < V4; ++it) {
              const int ch = (l16 + 16 * it) * 4, b0 = it * 4;
              const uint32_t u4 = gr80_q4s8(v[b0+0], v[b0+1], v[b0+2], v[b0+3], qs);
              const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub4 = inK & 12;
              *reinterpret_cast<uint32_t*>(myX + (size_t)ks * 512 + gr80_sw32(rl, c16) + sub4) = u4;
            }
          }
        }
        __syncwarp();
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) gr80_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
        __syncwarp();
      }
    }
  }

  float rxs[2][2];
  {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2;
    rxs[0][0] = sRowScale[warp * 32 + g];
    rxs[0][1] = sRowScale[warp * 32 + g + 8];
    rxs[1][0] = sRowScale[warp * 32 + 16 + g];
    rxs[1][1] = sRowScale[warp * 32 + 16 + g + 8];
  }

  // BAR #1: all warps finished reading myX + sRowScale, and Wb (if bias) landed in sWb!
  if (bias) gr80_cpWait<0>();
  __syncthreads();

  const int pTidH = (int)threadIdx.x;
  const uint32_t dB0H = (uint32_t)gr80_sw64(pTidH >> 2, (pTidH & 3) * 16);
  const int8_t* WBaseH = reinterpret_cast<const int8_t*>(packedW) + pTidH * 16;
  const int NT64 = Wd >> 4;
  const int totalSteps = NT64 * KC;

  auto issueTileWhole = [&](int t, int st) {
    const uint32_t baseDst = smBase + (uint32_t)(st * (64 * C)) + dB0H;
    const int8_t* baseSrc = WBaseH + (size_t)t * (64 * C);
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      gr80_cp16(baseDst + (uint32_t)(kc * 4096), baseSrc + (size_t)kc * 4096, true);
      gr80_cp16(baseDst + (uint32_t)(kc * 4096 + 2048), baseSrc + (size_t)kc * 4096 + 2048, true);
    }
    gr80_cpCommit();
  };
  auto issueSlice = [&](int step) {
    const bool ok = (step < totalSteps);
    const uint32_t dst = smBase + (uint32_t)((step & 3) * 4096) + dB0H;
    const int8_t* src = WBaseH + (size_t)(ok ? step : 0) * 4096;
    gr80_cp16(dst, src, ok);
    gr80_cp16(dst + 2048u, src + 2048, ok);
    gr80_cpCommit();
  };

  // Start prefetching W[0] into [0..64*C) (WHOLE_K) or [0..16384) (!WHOLE_K) right now —
  // 100% overlapped with Phase 2 Bias (which only touches sWb [64*C..80*C) and Ob [80*C..80*C+4096))!
  if (needGemm) {
    if constexpr (WHOLE_K) {
      issueTileWhole(0, 0);
    } else {
      issueSlice(0); issueSlice(1); issueSlice(2);
    }
  }

  // Phase 2: Warp-private 16-head Pair Bias (ZERO __syncthreads(), overlapped with W[0] cp.async!).
  if (bias) {
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    int bacc[2][2][4] = {};
    const int bbRow = (lane & 7) + 8 * (lane >> 4), bbC16 = ((lane >> 3) & 1) * 16;
    const uint32_t bLdB = (uint32_t)gr80_sw32(bbRow, bbC16);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t bf[4];
      gr80_ldsm4(bf, smBase + (uint32_t)(WB_OFF + ks * 512) + bLdB);
      gr80_mmaS8(bacc[0][0], xa[0][ks], bf[0], bf[1]);
      gr80_mmaS8(bacc[0][1], xa[0][ks], bf[2], bf[3]);
      gr80_mmaS8(bacc[1][0], xa[1][ks], bf[0], bf[1]);
      gr80_mmaS8(bacc[1][1], xa[1][ks], bf[2], bf[3]);
    }
    half* Ob = reinterpret_cast<half*>(smem + OB_OFF) + (size_t)warp * 512;
    const float* wbScale = reinterpret_cast<const float*>(packedW + (size_t)(4 * Wd) * C + (size_t)16 * C + (size_t)(4 * Wd) * sizeof(float));
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
      const float rs0 = rxs[mt][0] * GR80_LOG2E;
      const float rs1 = rxs[mt][1] * GR80_LOG2E;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int hBase = nt * 8 + tig * 2;
        const float2 wbs = __ldg(reinterpret_cast<const float2*>(wbScale + hBase));
        Ob[hBase * 32 + rl0]       = __float2half(gr80_fiC<C>(bacc[mt][nt][0]) * (rs0 * wbs.x));
        Ob[(hBase + 1) * 32 + rl0] = __float2half(gr80_fiC<C>(bacc[mt][nt][1]) * (rs0 * wbs.y));
        Ob[hBase * 32 + rl1]       = __float2half(gr80_fiC<C>(bacc[mt][nt][2]) * (rs1 * wbs.x));
        Ob[(hBase + 1) * 32 + rl1] = __float2half(gr80_fiC<C>(bacc[mt][nt][3]) * (rs1 * wbs.y));
      }
    }
    __syncwarp();
    const uint32_t q = q0 + blockIdx.x * 128u + (uint32_t)(warp * 32 + lane);
    const bool okB = q < (q0 + count);
    const unsigned nu = (unsigned)n;
    const unsigned qa = okB ? (q / nu) : 0u;
    const unsigned qb = okB ? (q - qa * nu) : 0u;
    const unsigned a = TR ? qb : qa, b = TR ? qa : qb;
    const unsigned bi = swapBias ? b : a, bj = swapBias ? a : b;
    const size_t baseOff = (size_t)bi * (size_t)stride + bj;
    const bool doPad = okB && (stride > n) && (bj + 1u == nu);
    bool badBias = false;
    for (int h = 0; h < heads; ++h) {
      if (okB) {
        half* dst = bias + (size_t)h * (size_t)nu * (size_t)stride + baseOff;
        const half bv = Ob[h * 32 + lane];
        badBias |= (__hisinf(bv) || __hisnan(bv));
        *dst = bv;
        if (doPad) {
#pragma unroll 1
          for (int pj = n; pj < stride; ++pj) dst[pj - (int)bj] = __float2half(0.f);
        }
      }
    }
    if (__any_sync(0xffffffffu, badBias) && lane == 0 && ovf) atomicExch(ovf, 1u);
    if (!needGemm) return;
  }

  // Phase 3: QKV/Gate IMMA.16832.S8 GEMM (BN=64, 4.00 IMMA/LDSM, zero LDSM(A), direct STG.128 + gateBias).
  const int pLane = (int)threadIdx.x & 31;
  const int bRow0 = (pLane & 7) + 8 * (pLane >> 4), bC16 = ((pLane >> 3) & 1) * 16;
  const uint32_t ldB0 = (uint32_t)gr80_sw64(bRow0, bC16);

  for (int t = 0; t < NT64; ++t) {
    int acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nj = 0; nj < 8; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0;

    auto runSlice = [&](uint32_t stB, int ks0, int ks1) {
      const uint32_t ldB1 = ldB0 ^ 32u;
      uint32_t bf[4][4];
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) gr80_ldsm4(bf[nj], stB + ldB0 + (uint32_t)(nj * 1024));
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        gr80_mmaS8(acc[0][2 * nj],     xa[0][ks0], bf[nj][0], bf[nj][1]);
        gr80_mmaS8(acc[0][2 * nj + 1], xa[0][ks0], bf[nj][2], bf[nj][3]);
        gr80_mmaS8(acc[1][2 * nj],     xa[1][ks0], bf[nj][0], bf[nj][1]);
        gr80_mmaS8(acc[1][2 * nj + 1], xa[1][ks0], bf[nj][2], bf[nj][3]);
      }
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) gr80_ldsm4(bf[nj], stB + ldB1 + (uint32_t)(nj * 1024));
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        gr80_mmaS8(acc[0][2 * nj],     xa[0][ks1], bf[nj][0], bf[nj][1]);
        gr80_mmaS8(acc[0][2 * nj + 1], xa[0][ks1], bf[nj][2], bf[nj][3]);
        gr80_mmaS8(acc[1][2 * nj],     xa[1][ks1], bf[nj][0], bf[nj][1]);
        gr80_mmaS8(acc[1][2 * nj + 1], xa[1][ks1], bf[nj][2], bf[nj][3]);
      }
    };

    if constexpr (WHOLE_K) {
      const int st = t & 1;
      gr80_cpWait<0>();
      __syncthreads();
      if (t + 1 < NT64) issueTileWhole(t + 1, st ^ 1);
      const uint32_t tileBase = smBase + (uint32_t)(st * (64 * C));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) runSlice(tileBase + (uint32_t)(kc * 4096), kc * 2, kc * 2 + 1);
    } else {
      const int baseStep = t * KC;
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const int step = baseStep + kc;
        gr80_cpWait<2>();
        __syncthreads();
        issueSlice(step + 3);
        runSlice(smBase + (uint32_t)((step & 3) * 4096), kc * 2, kc * 2 + 1);
      }
    }

    const int eTid = (int)threadIdx.x, eWarp = eTid >> 5, eLane = eTid & 31;
    const int eG = eLane >> 2, eTig = eLane & 3;
    const uint32_t eRow0 = q0 + blockIdx.x * 128u;
    const uint32_t eStop = (w1 < q0 + count) ? w1 : (q0 + count);
    const int NQ = 4 * Wd, gate0 = 3 * Wd;
    const float* wScale = reinterpret_cast<const float*>(packedW + (size_t)NQ * C + (size_t)16 * C);
    const int cBase = t * 64;

    const int c0 = cBase + eTig * 8, c1 = cBase + 32 + eTig * 8;
    const bool hasGb0 = (gateBias != nullptr) && (cBase >= gate0);
    const bool hasGb1 = (gateBias != nullptr) && (cBase + 32 >= gate0);
    bool badOut = false;
    auto h2Bad = [](uint32_t u) -> bool {
      return ((u & 0x7c00u) == 0x7c00u) || ((u & 0x7c000000u) == 0x7c000000u);
    };
    auto emitHalf = [&](int cStart, bool hasGb, int jOff) {
      const float4 wsA = __ldg(reinterpret_cast<const float4*>(wScale + cStart));
      const float4 wsB = __ldg(reinterpret_cast<const float4*>(wScale + cStart + 4));
      const float4 gbA = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0))) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 gbB = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0) + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const uint32_t qA = eRow0 + (uint32_t)(eWarp * 32 + mt * 16 + eG);
        const uint32_t qB = qA + 8u;
        if (qA >= w0 && qA < eStop) {
          const float xs = rxs[mt][0];
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(__fmaf_rn(gr80_fiC<C>(acc[mt][jOff+0][0]), xs * wsA.x, gbA.x), __fmaf_rn(gr80_fiC<C>(acc[mt][jOff+0][1]), xs * wsA.y, gbA.y));
          h[1] = __floats2half2_rn(__fmaf_rn(gr80_fiC<C>(acc[mt][jOff+1][0]), xs * wsA.z, gbA.z), __fmaf_rn(gr80_fiC<C>(acc[mt][jOff+1][1]), xs * wsA.w, gbA.w));
          h[2] = __floats2half2_rn(__fmaf_rn(gr80_fiC<C>(acc[mt][jOff+2][0]), xs * wsB.x, gbB.x), __fmaf_rn(gr80_fiC<C>(acc[mt][jOff+2][1]), xs * wsB.y, gbB.y));
          h[3] = __floats2half2_rn(__fmaf_rn(gr80_fiC<C>(acc[mt][jOff+3][0]), xs * wsB.z, gbB.z), __fmaf_rn(gr80_fiC<C>(acc[mt][jOff+3][1]), xs * wsB.w, gbB.w));
          badOut |= h2Bad(o.x) | h2Bad(o.y) | h2Bad(o.z) | h2Bad(o.w);
          *reinterpret_cast<uint4*>(qkvgOut + (size_t)(qA - w0) * (size_t)NQ + cStart) = o;
        }
        if (qB >= w0 && qB < eStop) {
          const float xs = rxs[mt][1];
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(__fmaf_rn(gr80_fiC<C>(acc[mt][jOff+0][2]), xs * wsA.x, gbA.x), __fmaf_rn(gr80_fiC<C>(acc[mt][jOff+0][3]), xs * wsA.y, gbA.y));
          h[1] = __floats2half2_rn(__fmaf_rn(gr80_fiC<C>(acc[mt][jOff+1][2]), xs * wsA.z, gbA.z), __fmaf_rn(gr80_fiC<C>(acc[mt][jOff+1][3]), xs * wsA.w, gbA.w));
          h[2] = __floats2half2_rn(__fmaf_rn(gr80_fiC<C>(acc[mt][jOff+2][2]), xs * wsB.x, gbB.x), __fmaf_rn(gr80_fiC<C>(acc[mt][jOff+2][3]), xs * wsB.y, gbB.y));
          h[3] = __floats2half2_rn(__fmaf_rn(gr80_fiC<C>(acc[mt][jOff+3][2]), xs * wsB.z, gbB.z), __fmaf_rn(gr80_fiC<C>(acc[mt][jOff+3][3]), xs * wsB.w, gbB.w));
          badOut |= h2Bad(o.x) | h2Bad(o.y) | h2Bad(o.z) | h2Bad(o.w);
          *reinterpret_cast<uint4*>(qkvgOut + (size_t)(qB - w0) * (size_t)NQ + cStart) = o;
        }
      }
    };
    emitHalf(c0, hasGb0, 0);
    emitHalf(c1, hasGb1, 4);
    if (__any_sync(0xffffffffu, badOut) && eLane == 0 && ovf) atomicExch(ovf, 1u);
  }
  gr80_cpWait<0>();
#else
  (void)pair; (void)sc; (void)of; (void)packedW; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)stride; (void)heads; (void)Wd; (void)swapBias; (void)q0; (void)count; (void)w0; (void)w1; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

// High-occupancy bias-only tail kernel for multi-chunk runs (computes [q0, q0+count) bias with
// bit-identical arithmetic to gridInI8RegFused80K without wasting 2-CTA/SM GEMM slots on chunk 0).
template <int C, class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
gridBiasI8Tail80K(const PT* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                  const uint8_t* __restrict__ packedW, half* __restrict__ bias,
                  int n, int stride, int heads, int Wd, bool swapBias,
                  uint32_t q0, uint32_t count,
                  unsigned* __restrict__ ovf = nullptr)
#if LF_OWN3(2, 1, 5)
{
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || (LF_GRID80_I8_SM89 && __CUDA_ARCH__ == 890))
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "wide C");
  constexpr int KS = C / 32;
  constexpr int WARP_X = 16 * C;
  constexpr size_t WB_OFF = (size_t)64 * C;
  constexpr size_t OB_OFF = (size_t)80 * C;
  constexpr size_t RS_OFF = OB_OFF + 2048;

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = gr80_sm(smem);
  float* sRowScale = reinterpret_cast<float*>(smem + RS_OFF);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t row0 = q0 + blockIdx.x * 64u;
  const uint32_t qEnd = q0 + count;
  if (row0 >= qEnd) return;
  const bool full = (row0 + 64u <= qEnd);
  const unsigned nu = (unsigned)n;
  auto srcOf = [&](uint32_t off) -> size_t {
    const uint32_t q = row0 + off;
    if constexpr (!TR) return (size_t)q;
    const unsigned rAtt = q / nu, jAtt = q - rAtt * nu;
    return (size_t)jAtt * nu + rAtt;
  };

  // Prefetch Wb into [64*C..80*C)
  {
    const int8_t* WbSlab = reinterpret_cast<const int8_t*>(packedW + (size_t)(4 * Wd) * C);
#pragma unroll
    for (int it = 0; it < (C + 127) / 128; ++it) {
      const int idx = it * 128 + tid;
      if (C % 128 == 0 || idx < C) {
        const int ks = idx >> 5, inK = idx & 31, h = inK >> 1, c16 = (inK & 1) * 16;
        gr80_cp16(smBase + (uint32_t)(WB_OFF + ks * 512 + gr80_sw32(h, c16)), WbSlab + (size_t)idx * 16, true);
      }
    }
    gr80_cpCommit();
  }

  unsigned char* myX = smem + (size_t)warp * WARP_X;
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  if constexpr (C % 256 == 0) {
    constexpr int V8 = C / 256;
    float sv[V8 * 8], ov[V8 * 8];
#pragma unroll
    for (int it = 0; it < V8; ++it) {
      const int ch = (lane + 32 * it) * 8, b = it * 8;
      float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
      float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
      float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + ch + 4));
      float4 o1 = __ldg(reinterpret_cast<const float4*>(of + ch + 4));
      sv[b+0]=s0.x; sv[b+1]=s0.y; sv[b+2]=s0.z; sv[b+3]=s0.w;
      sv[b+4]=s1.x; sv[b+5]=s1.y; sv[b+6]=s1.z; sv[b+7]=s1.w;
      ov[b+0]=o0.x; ov[b+1]=o0.y; ov[b+2]=o0.z; ov[b+3]=o0.w;
      ov[b+4]=o1.x; ov[b+5]=o1.y; ov[b+6]=o1.z; ov[b+7]=o1.w;
    }
#pragma unroll 1
    for (int rr = 0; rr < 16; rr += 2) {
      uint4 w[2][V8];
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const uint32_t off = (uint32_t)(warp * 16 + rr + bi);
        const bool ok = full || (row0 + off < qEnd);
        const PT* xp = pair + (ok ? srcOf(off) * (size_t)C : 0);
#pragma unroll
        for (int it = 0; it < V8; ++it)
          w[bi][it] = ok ? __ldg(reinterpret_cast<const uint4*>(xp + (lane + 32 * it) * 8)) : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const int rl = rr + bi, lr = warp * 16 + rl;
        const bool ok = full || (row0 + (uint32_t)lr < qEnd);
        float v[V8 * 8], s = 0.f;
#pragma unroll
        for (int it = 0; it < V8; ++it) {
          const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float2 f = gr80_ld2f<PT>(h + 2 * e);
            v[it * 8 + 2 * e] = f.x; v[it * 8 + 2 * e + 1] = f.y;
            s += f.x + f.y;
          }
        }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / C);
        float qd = 0.f;
#pragma unroll
        for (int k = 0; k < V8 * 8; ++k) { float d = v[k] - mean; qd += d * d; }
        for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
        const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / C) + 1e-5f);
        uint32_t mxBits = 0u;
#pragma unroll
        for (int k = 0; k < V8 * 8; ++k) {
          v[k] = __fmaf_rn((v[k] - mean) * inv, sv[k], ov[k]);
          const uint32_t ab = __float_as_uint(v[k]) & 0x7fffffffu;
          mxBits = ab > mxBits ? ab : mxBits;
        }
        for (int o = 16; o; o >>= 1) {
          const uint32_t other = __shfl_xor_sync(~0u, mxBits, o);
          mxBits = other > mxBits ? other : mxBits;
        }
        const bool nonFinite = ok && (!isfinite(mean) || !isfinite(qd) || mxBits >= 0x7f800000u);
        const bool okS = ok && !nonFinite && (mxBits > 0x0d800000u);
        const float mx = __uint_as_float(mxBits);
        const float qs = okS ? __fdiv_rn(127.f, mx) : 0.f;
        const float rs = nonFinite ? __uint_as_float(0x7fc00000u)
                                   : (okS ? __fdiv_rn(mx, 127.f) : 0.f);
        if (lane == 0) sRowScale[lr] = rs;
#pragma unroll
        for (int it = 0; it < V8; ++it) {
          const int ch = (lane + 32 * it) * 8, b = it * 8;
          uint2 o2;
          o2.x = gr80_q4s8(v[b+0], v[b+1], v[b+2], v[b+3], qs);
          o2.y = gr80_q4s8(v[b+4], v[b+5], v[b+6], v[b+7], qs);
          const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub8 = inK & 8;
          *reinterpret_cast<uint2*>(myX + (size_t)ks * 512 + gr80_sw32(rl, c16) + sub8) = o2;
        }
      }
    }
  } else {
    constexpr int V4 = C / 64;
    const int sub = lane >> 4, l16 = lane & 15;
#pragma unroll 1
    for (int rr = 0; rr < 16; rr += 4) {
      uint2 w[2][V4];
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const uint32_t off = (uint32_t)(warp * 16 + rr + bi * 2 + sub);
        const bool ok = full || (row0 + off < qEnd);
        const PT* xp = pair + (ok ? srcOf(off) * (size_t)C : 0);
#pragma unroll
        for (int it = 0; it < V4; ++it)
          w[bi][it] = ok ? __ldg(reinterpret_cast<const uint2*>(xp + (l16 + 16 * it) * 4)) : make_uint2(0u, 0u);
      }
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const int rl = rr + bi * 2 + sub, lr = warp * 16 + rl;
        const bool ok = full || (row0 + (uint32_t)lr < qEnd);
        float v[V4 * 4], s = 0.f;
#pragma unroll
        for (int it = 0; it < V4; ++it) {
          const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
          float2 f0 = gr80_ld2f<PT>(h), f1 = gr80_ld2f<PT>(h + 2);
          v[it*4+0]=f0.x; v[it*4+1]=f0.y; v[it*4+2]=f1.x; v[it*4+3]=f1.y;
          s += f0.x + f0.y + f1.x + f1.y;
        }
        for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o, 16);
        const float mean = __fdiv_rn(s, (float)C);
        float qd = 0.f;
#pragma unroll
        for (int k = 0; k < V4 * 4; ++k) { float d = v[k] - mean; qd += d * d; }
        for (int o = 8; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o, 16);
        const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / C) + 1e-5f);
        uint32_t mxBits = 0u;
#pragma unroll
        for (int it = 0; it < V4; ++it) {
          const int ch = (l16 + 16 * it) * 4, b0 = it * 4;
          const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
          const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
          v[b0+0] = __fmaf_rn((v[b0+0] - mean) * inv, s0.x, o0.x);
          v[b0+1] = __fmaf_rn((v[b0+1] - mean) * inv, s0.y, o0.y);
          v[b0+2] = __fmaf_rn((v[b0+2] - mean) * inv, s0.z, o0.z);
          v[b0+3] = __fmaf_rn((v[b0+3] - mean) * inv, s0.w, o0.w);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const uint32_t ab = __float_as_uint(v[b0+e]) & 0x7fffffffu;
            mxBits = ab > mxBits ? ab : mxBits;
          }
        }
        for (int o = 8; o; o >>= 1) {
          const uint32_t other = __shfl_xor_sync(~0u, mxBits, o, 16);
          mxBits = other > mxBits ? other : mxBits;
        }
        const bool nonFinite = ok && (!isfinite(mean) || !isfinite(qd) || mxBits >= 0x7f800000u);
        const bool okS = ok && !nonFinite && (mxBits > 0x0d800000u);
        const float mx = __uint_as_float(mxBits);
        const float qs = okS ? __fdiv_rn(127.f, mx) : 0.f;
        const float rs = nonFinite ? __uint_as_float(0x7fc00000u)
                                   : (okS ? __fdiv_rn(mx, 127.f) : 0.f);
        if (l16 == 0) sRowScale[lr] = rs;
#pragma unroll
        for (int it = 0; it < V4; ++it) {
          const int ch = (l16 + 16 * it) * 4, b0 = it * 4;
          const uint32_t u4 = gr80_q4s8(v[b0+0], v[b0+1], v[b0+2], v[b0+3], qs);
          const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub4 = inK & 12;
          *reinterpret_cast<uint32_t*>(myX + (size_t)ks * 512 + gr80_sw32(rl, c16) + sub4) = u4;
        }
      }
    }
  }

  gr80_cpWait<0>();
  __syncthreads();

  int bacc[2][4] = {};
  const uint32_t aLdOff = (uint32_t)gr80_sw32(lane & 15, (lane >> 4) * 16);
  const int bbRow = (lane & 7) + 8 * (lane >> 4), bbC16 = ((lane >> 3) & 1) * 16;
  const uint32_t bLdB = (uint32_t)gr80_sw32(bbRow, bbC16);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    uint32_t af[4], bf[4];
    gr80_ldsm4(af, myXBase + (uint32_t)(ks * 512) + aLdOff);
    gr80_ldsm4(bf, smBase + (uint32_t)(WB_OFF + ks * 512) + bLdB);
    gr80_mmaS8(bacc[0], af, bf[0], bf[1]);
    gr80_mmaS8(bacc[1], af, bf[2], bf[3]);
  }
  half* Ob = reinterpret_cast<half*>(smem + OB_OFF) + (size_t)warp * 256;  // 16 heads * 16 rows
  const float* wbScale = reinterpret_cast<const float*>(packedW + (size_t)(4 * Wd) * C + (size_t)16 * C + (size_t)(4 * Wd) * sizeof(float));
  const float rs0 = sRowScale[warp * 16 + g] * GR80_LOG2E;
  const float rs1 = sRowScale[warp * 16 + g + 8] * GR80_LOG2E;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int hBase = nt * 8 + tig * 2;
    const float2 wbs = __ldg(reinterpret_cast<const float2*>(wbScale + hBase));
    Ob[hBase * 16 + g]           = __float2half(gr80_fiC<C>(bacc[nt][0]) * (rs0 * wbs.x));
    Ob[(hBase + 1) * 16 + g]     = __float2half(gr80_fiC<C>(bacc[nt][1]) * (rs0 * wbs.y));
    Ob[hBase * 16 + g + 8]       = __float2half(gr80_fiC<C>(bacc[nt][2]) * (rs1 * wbs.x));
    Ob[(hBase + 1) * 16 + g + 8] = __float2half(gr80_fiC<C>(bacc[nt][3]) * (rs1 * wbs.y));
  }
  __syncwarp();
  const int rL = lane & 15, hHalf = lane >> 4;
  const uint32_t q = row0 + (uint32_t)(warp * 16 + rL);
  const bool okB = full || (q < qEnd);
  const unsigned qa = okB ? (q / nu) : 0u;
  const unsigned qb = okB ? (q - qa * nu) : 0u;
  const unsigned a = TR ? qb : qa, b = TR ? qa : qb;
  const unsigned bi = swapBias ? b : a, bj = swapBias ? a : b;
  const size_t baseOff = (size_t)bi * (size_t)stride + bj;
  const bool doPad = okB && (stride > n) && (bj + 1u == nu);
  bool badBias = false;
  for (int h = hHalf; h < heads; h += 2) {
    if (okB) {
      half* dst = bias + (size_t)h * (size_t)nu * (size_t)stride + baseOff;
      const half bv = Ob[h * 16 + rL];
      badBias |= (__hisinf(bv) || __hisnan(bv));
      *dst = bv;
      if (doPad) {
#pragma unroll 1
        for (int pj = n; pj < stride; ++pj) dst[pj - (int)bj] = __float2half(0.f);
      }
    }
  }
  if (__any_sync(0xffffffffu, badBias) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)sc; (void)of; (void)packedW; (void)bias;
  (void)n; (void)stride; (void)heads; (void)Wd; (void)swapBias; (void)q0; (void)count; (void)ovf;
  __trap();
#endif
}
#else
;
#endif

// ============================================================================
// TRACK F16: Exact 0-ULP FP16 Wide-Pair Grid Input QKV/Gate GEMM (sm_80..sm_88)
// ============================================================================

__global__ void packWqF16SlabK(const half* __restrict__ Wq, const half* __restrict__ Wk,
                               const half* __restrict__ Wv, const half* __restrict__ Wg,
                               int C, int Wd, half* __restrict__ out)
#if LF_OWN(4)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int NQ = 4 * Wd;
  const size_t total = (size_t)NQ * (size_t)C;
  if (e >= total) return;
  const int kl = (int)(e & 31);
  const size_t r1 = e >> 5;
  const int cl = (int)(r1 & 127);
  const size_t r2 = r1 >> 7;
  const int KC = C >> 5;
  const int kc = (int)(r2 % (size_t)KC);
  const int t = (int)(r2 / (size_t)KC);
  const int srcCol = t * 128 + gr80_perm32(cl);
  const int k = kc * 32 + kl;
  const int sec = srcCol / Wd;
  const int c = srcCol - sec * Wd;
  half v;
  if (sec == 0)      v = Wq[(size_t)c * C + k];
  else if (sec == 1) v = Wk[(size_t)c * C + k];
  else if (sec == 2) v = Wv[(size_t)k * Wd + c];
  else               v = Wg[(size_t)c * C + k];
  out[e] = v;
}
#else
;
#endif

// 4-warp 128x128x32 exact 0-ULP FP16-weight / F32-accum QKV/Gate GEMM:
// STAGES=5 (80 KB, 2 CTAs/SM on 164 KB sm_80), STAGES=3 (48 KB, 2 CTAs/SM on 100 KB sm_86).
// Supports both 2D grid dim3(NT, rowTiles) (rowTiles <= 65535) and 1D fallback dim3(rowTiles * NT, 1).
template <int C, int STAGES>
__global__ void __launch_bounds__(128, 2)
gridIn16Gemm80K(const half* __restrict__ X16, const half* __restrict__ Wslab,
                const float* __restrict__ gateBias, half* __restrict__ qkvgOut, size_t prs, int Wd)
#if LF_OWN3(2, 6, 5)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int KC = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];

  const int NQ = 4 * Wd, NT = NQ >> 7;
  int t;
  size_t rTile;
  if (gridDim.y == 1 && (int)gridDim.x > NT) {
    rTile = (size_t)blockIdx.x / (size_t)NT;
    t = (int)((size_t)blockIdx.x - rTile * (size_t)NT);
  } else {
    t = (int)blockIdx.x;
    rTile = (size_t)blockIdx.y;
  }
  const size_t row0 = rTile * 128;
  if (row0 >= prs) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;

  const int rBase = tid >> 2, c8 = (tid & 3) * 8;
  const uint32_t dA0 = (uint32_t)(gr80_sw16(rBase, c8) * 2);
  const uint32_t dB0 = (uint32_t)(8192 + gr80_sw16(rBase, c8) * 2);

  const half* sA[4];
  bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t r = row0 + (size_t)(rBase + 32 * i);
    okA[i] = (r < prs);
    sA[i] = X16 + (okA[i] ? r * (size_t)C : 0) + c8;
  }
  const half* sB = Wslab + (size_t)t * 128 * C + tid * 8;
  const uint32_t smBase = gr80_sm(smem);

  const int aRow = wm * 64 + (lane & 15), aC8 = (lane >> 4) * 8;
  const int bRow = wn * 64 + (lane & 7) + 8 * (lane >> 4), bC8 = ((lane >> 3) & 1) * 8;
  const uint32_t ldA0 = (uint32_t)(gr80_sw16(aRow, aC8) * 2);
  const uint32_t ldA1 = (uint32_t)(gr80_sw16(aRow, aC8 ^ 16) * 2);
  const uint32_t ldB0 = (uint32_t)(8192 + gr80_sw16(bRow, bC8) * 2);
  const uint32_t ldB1 = (uint32_t)(8192 + gr80_sw16(bRow, bC8 ^ 16) * 2);

  auto issue = [&](int kc) {
    if (kc < KC) {
      const uint32_t stPtr = smBase + (uint32_t)((kc % STAGES) * F16_STAGE_BYTES);
#pragma unroll
      for (int i = 0; i < 4; ++i) gr80_cp16(stPtr + dA0 + (uint32_t)(i * 2048), sA[i] + kc * 32, okA[i]);
      const half* sbk = sB + (size_t)kc * 4096;
#pragma unroll
      for (int i = 0; i < 4; ++i) gr80_cp16(stPtr + dB0 + (uint32_t)(i * 2048), sbk + i * 1024, true);
    }
    gr80_cpCommit();
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue(s);

  float acc[4][8][4];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int nj = 0; nj < 8; ++nj)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0.f;

  uint32_t af[2][4][4], bf[2][4][4];
  auto loadHalf = [&](int buf, int kc, int ks) {
    const uint32_t stPtr = smBase + (uint32_t)((kc % STAGES) * F16_STAGE_BYTES);
    const uint32_t aOff = ks ? ldA1 : ldA0;
    const uint32_t bOff = ks ? ldB1 : ldB0;
#pragma unroll
    for (int m = 0; m < 4; ++m) gr80_ldsm4(af[buf][m], stPtr + aOff + (uint32_t)(m * 1024));
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) gr80_ldsm4(bf[buf][nj], stPtr + bOff + (uint32_t)(nj * 1024));
  };
  auto runMma = [&](int buf) {
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        gr80_mmaF16(acc[m][2 * nj],     af[buf][m], bf[buf][nj][0], bf[buf][nj][1]);
        gr80_mmaF16(acc[m][2 * nj + 1], af[buf][m], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };

  gr80_cpWait<STAGES - 2>();
  __syncthreads();
  issue(STAGES - 1);
  loadHalf(0, 0, 0);

#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    loadHalf(1, kc, 1);
    runMma(0);
    if (kc + 1 < KC) {
      gr80_cpWait<STAGES - 2>();
      __syncthreads();
      issue(kc + STAGES);
      loadHalf(0, kc + 1, 0);
    }
    runMma(1);
  }
  gr80_cpWait<0>();

  const int eTid = threadIdx.x, eWarp = eTid >> 5, eLane = eTid & 31;
  const int eG = eLane >> 2, eTig = eLane & 3;
  const int eWm = eWarp & 1, eWn = eWarp >> 1;
  int eT;
  size_t eRTile;
  if (gridDim.y == 1 && (int)gridDim.x > NT) {
    eRTile = (size_t)blockIdx.x / (size_t)NT;
    eT = (int)((size_t)blockIdx.x - eRTile * (size_t)NT);
  } else {
    eT = (int)blockIdx.x;
    eRTile = (size_t)blockIdx.y;
  }
  const size_t eRow0 = eRTile * 128;

  const int cBase = eT * 128 + eWn * 64;
  const int c0 = cBase + eTig * 8;
  const int c1 = cBase + 32 + eTig * 8;
  const int gate0 = 3 * Wd;

  float4 gb00 = make_float4(0.f, 0.f, 0.f, 0.f), gb01 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 gb10 = make_float4(0.f, 0.f, 0.f, 0.f), gb11 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (gateBias) {
    if (cBase >= gate0) {
      gb00 = __ldg(reinterpret_cast<const float4*>(gateBias + (c0 - gate0)));
      gb01 = __ldg(reinterpret_cast<const float4*>(gateBias + (c0 - gate0) + 4));
    }
    if (cBase + 32 >= gate0) {
      gb10 = __ldg(reinterpret_cast<const float4*>(gateBias + (c1 - gate0)));
      gb11 = __ldg(reinterpret_cast<const float4*>(gateBias + (c1 - gate0) + 4));
    }
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const size_t r0 = eRow0 + (size_t)(eWm * 64 + mi * 16 + eG);
    const size_t r1 = r0 + 8;
    if (r0 < prs) {
      uint4 o0, o1;
      half2* h0 = reinterpret_cast<half2*>(&o0);
      half2* h1 = reinterpret_cast<half2*>(&o1);
      h0[0] = __floats2half2_rn(acc[mi][0][0] + gb00.x, acc[mi][0][1] + gb00.y);
      h0[1] = __floats2half2_rn(acc[mi][1][0] + gb00.z, acc[mi][1][1] + gb00.w);
      h0[2] = __floats2half2_rn(acc[mi][2][0] + gb01.x, acc[mi][2][1] + gb01.y);
      h0[3] = __floats2half2_rn(acc[mi][3][0] + gb01.z, acc[mi][3][1] + gb01.w);
      h1[0] = __floats2half2_rn(acc[mi][4][0] + gb10.x, acc[mi][4][1] + gb10.y);
      h1[1] = __floats2half2_rn(acc[mi][5][0] + gb10.z, acc[mi][5][1] + gb10.w);
      h1[2] = __floats2half2_rn(acc[mi][6][0] + gb11.x, acc[mi][6][1] + gb11.y);
      h1[3] = __floats2half2_rn(acc[mi][7][0] + gb11.z, acc[mi][7][1] + gb11.w);
      *reinterpret_cast<uint4*>(qkvgOut + r0 * (size_t)NQ + c0) = o0;
      *reinterpret_cast<uint4*>(qkvgOut + r0 * (size_t)NQ + c1) = o1;
    }
    if (r1 < prs) {
      uint4 o0, o1;
      half2* h0 = reinterpret_cast<half2*>(&o0);
      half2* h1 = reinterpret_cast<half2*>(&o1);
      h0[0] = __floats2half2_rn(acc[mi][0][2] + gb00.x, acc[mi][0][3] + gb00.y);
      h0[1] = __floats2half2_rn(acc[mi][1][2] + gb00.z, acc[mi][1][3] + gb00.w);
      h0[2] = __floats2half2_rn(acc[mi][2][2] + gb01.x, acc[mi][2][3] + gb01.y);
      h0[3] = __floats2half2_rn(acc[mi][3][2] + gb01.z, acc[mi][3][3] + gb01.w);
      h1[0] = __floats2half2_rn(acc[mi][4][2] + gb10.x, acc[mi][4][3] + gb10.y);
      h1[1] = __floats2half2_rn(acc[mi][5][2] + gb10.z, acc[mi][5][3] + gb10.w);
      h1[2] = __floats2half2_rn(acc[mi][6][2] + gb11.x, acc[mi][6][3] + gb11.y);
      h1[3] = __floats2half2_rn(acc[mi][7][2] + gb11.z, acc[mi][7][3] + gb11.w);
      *reinterpret_cast<uint4*>(qkvgOut + r1 * (size_t)NQ + c0) = o0;
      *reinterpret_cast<uint4*>(qkvgOut + r1 * (size_t)NQ + c1) = o1;
    }
  }
#else
  (void)X16; (void)Wslab; (void)gateBias; (void)qkvgOut; (void)prs; (void)Wd;
  __trap();
#endif
}
#else
;
#endif

// ============================================================================
// HOST DISPATCH & WEIGHT CACHES (CUDA-12.8 explicit types, !capturingNow())
// ============================================================================
#ifndef LF_GRID80_STANDALONE

inline bool width(int C) { return C == 256 || C == 320 || C == 384 || C == 448 || C == 512; }

inline int deviceSms() {
  static const int sms = [] {
    int dev = 0, v = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return sms;
}

inline bool eligibleAmpereCard() {
  static const bool ok = bf16Kernels() && ccOf() >= 80 && ccOf() < 89;
  return ok;
}

inline bool eligibleI8Card() {
  static const bool ok = bf16Kernels() && ((LF_GRID80_I8 && ccOf() >= 80 && ccOf() < 89) || (LF_GRID80_I8_SM89 && ccOf() == 89));
  return ok;
}

template <class Fn>
inline void runPackSafe(Fn fn) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    fn(STREAM);
    pdlMarkPack();
  } else {
    ::CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    fn(side);
    CK(cudaStreamSynchronize(side));
  }
}

// ---------- Track I8 Host Helpers (Option A: (model, shape, card), single heldPool slab) ----------

inline bool allocHeldPack(uint8_t*& p, size_t bytes, bool& fromPool) {
  p = nullptr;
  fromPool = false;
  ++MEM_GEN;
  cudaError_t e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  if (e != cudaSuccess) {
    cudaGetLastError();
    trimPool();
    e = cudaMallocFromPoolAsync(&p, bytes, heldPool(), STREAM);
  }
  if (e == cudaSuccess) { fromPool = true; return true; }
  cudaGetLastError();
  if (keptMalloc(&p, bytes) == cudaSuccess) { fromPool = false; return true; }
  cudaGetLastError();
  p = nullptr;
  return false;
}

using I8Key = std::tuple<const half*, const half*, const half*, const half*, const half*, int, int, int>;

struct I8PackCache {
  uint8_t* slab = nullptr;
  size_t   bytes = 0;
  bool     fromPool = false;
  std::map<I8Key, uint8_t*> entries;
  bool     hooked = false;

  void evict() {
    if (slab) {
      if (fromPool) {
        CK(cudaFreeAsync(slab, STREAM));
        CK(cudaStreamSynchronize(STREAM));
      } else {
        CK(lfDeviceSynchronize());
        CK(lfFree(slab));
      }
      slab = nullptr;
      ++MEM_GEN;
    }
    bytes = 0;
    fromPool = false;
    entries.clear();
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS I8PackCache I8_CACHE;
inline LF_TLS bool I8_SM89_MODEL_ON = false;

template <int C>
inline bool useWholeKI8() {
  static const bool ok = smHolds(i8MinBlocks<C>(), i8Smem<C, true>());
  return ok;
}

inline bool i8Fills(int C, size_t pairs) {
  const int minB = (C <= 256) ? 3 : 2;
  size_t minSm = 0;
  switch (C) {
    case 256: minSm = i8Smem<256, true>();  break;
    case 320: minSm = i8Smem<320, true>();  break;
    case 384: minSm = i8Smem<384, true>();  break;
    case 448: minSm = i8Smem<448, false>(); break;
    case 512: minSm = i8Smem<512, false>(); break;
    default:  return false;
  }
  if (!smHolds(minB, minSm)) return false;
  return (pairs + 127) / 128 >= (size_t)deviceSms() * (size_t)minB;
}

inline bool canRunI8(int C, int Wd, int heads, size_t pairs) {
#if LF_GRID80_I8 || LF_GRID80_I8_SM89
  const bool modeOk = (ccOf() == 89) ? (LF_GRID80_I8_SM89 && I8_SM89_MODEL_ON && fp8Tensor() && !lfmath::allowApprox())
                                     : (LF_GRID80_I8 && int8Asked());
  if (!eligibleI8Card() || !modeOk || !PAIR16) return false;
  if (!width(C) || heads < 1 || heads > 16 || Wd <= 0 || (Wd & 31) != 0) return false;
  if (pairs == 0 || pairs > (size_t)UINT32_MAX - 256u) return false;
  return i8Fills(C, pairs);
#else
  (void)C; (void)Wd; (void)heads; (void)pairs;
  return false;
#endif
}

template <int C>
inline const uint8_t* lookupPackedI8W(const std::string& pre, int Wd, int heads) {
  const half* Wq = Wh(pre + ".qProjection");
  const half* Wk = Wh(pre + ".kProjection");
  const half* Wv = Wh(pre + ".vProjection");
  const half* Wg = Wh(pre + ".gatingQuery");
  const half* Wb = Wh(pre + ".pairBiasProjection");
  auto it = I8_CACHE.entries.find(I8Key{Wq, Wk, Wv, Wg, Wb, C, Wd, heads});
  return (it != I8_CACHE.entries.end()) ? it->second : nullptr;
}

// Option A: once eligible by (model, shape, card), pack all live grid-attention blocks into one
// contiguous heldPool() slab (evicting any old slab before allocating a replacement so peak VRAM
// never exceeds max(old, new)). Refused allocation is fatal OOM — never silently falls back to a
// differently-rounded path based on fluctuating free VRAM or cold half mirrors.
inline bool preparePackedI8(const std::string& reqPre, int reqC, int reqWd, int reqHeads) {
#if LF_GRID80_I8 || LF_GRID80_I8_SM89
  I8_CACHE.ensureHook();
  if (capturingNow()) return false;

  struct Spec {
    const half* Wq = nullptr;
    const half* Wk = nullptr;
    const half* Wv = nullptr;
    const half* Wg = nullptr;
    const half* Wb = nullptr;
    int C = 0, Wd = 0, heads = 0;
  };
  std::vector<Spec> specs;
  std::set<I8Key> seen;
  auto addBlock = [&](const std::string& pre, int C, int Wd, int heads) {
    if (!width(C) || heads < 1 || heads > 16 || Wd <= 0 || (Wd & 31) != 0) return;
    const std::string qName = pre + ".qProjection";
    const std::string kName = pre + ".kProjection";
    const std::string vName = pre + ".vProjection";
    const std::string gName = pre + ".gatingQuery";
    const std::string wbName = pre + ".pairBiasProjection";
    const std::string scName = pre + ".actNormScale";
    const std::string ofName = pre + ".actNormOffset";
    const size_t qLen = (size_t)C * (size_t)Wd;
    const size_t wbLen = (size_t)C * (size_t)heads;
    if (!hasW(qName) || !hasW(kName) || !hasW(vName) || !hasW(gName) || !hasW(wbName) || !hasW(scName) || !hasW(ofName)) return;
    if (lenW(qName) != qLen || lenW(kName) != qLen || lenW(vName) != qLen || lenW(gName) != qLen || lenW(wbName) != wbLen) return;
    if (lenW(scName) != (size_t)C || lenW(ofName) != (size_t)C) return;
    const half* Wq = Wh(qName);
    const half* Wk = Wh(kName);
    const half* Wv = Wh(vName);
    const half* Wg = Wh(gName);
    const half* Wb = Wh(wbName);
    if (!Wq || !Wk || !Wv || !Wg || !Wb) return;
    I8Key key{Wq, Wk, Wv, Wg, Wb, C, Wd, heads};
    if (seen.insert(key).second) specs.push_back({ Wq, Wk, Wv, Wg, Wb, C, Wd, heads });
  };

  const bool msaFree = M.flag("trunk.dialect.msaFree");
  static const std::string kSuffix = ".pairBiasProjection";
  for (const auto& kv : M.index) {
    const std::string& wbName = kv.first;
    if (!weightOnDevice(wbName, kv.second) || wbName.size() <= kSuffix.size()) continue;
    if (kv.second.seg < 0 || kv.second.seg >= (int)M.segs.size() || !M.segs[kv.second.seg].device) continue;
    if (wbName.compare(wbName.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) continue;
    const std::string pre = wbName.substr(0, wbName.size() - kSuffix.size());
    if (msaFree && pre.compare(0, 16, "trunk.msaBlocks.") == 0) continue;
    if (isDeadGridAttention(pre)) continue;
    if (!M.has(pre + ".heads") || !M.has(pre + ".dimension")) continue;
    const std::string qName = pre + ".qProjection";
    const std::string kName = pre + ".kProjection";
    const std::string vName = pre + ".vProjection";
    const std::string gName = pre + ".gatingQuery";
    if (!hasW(qName) || !hasW(kName) || !hasW(vName) || !hasW(gName)) continue;
    const int heads = (int)M.meta(pre + ".heads");
    const int D = (int)M.meta(pre + ".dimension");
    if (heads < 1 || heads > 16 || D <= 0) continue;
    const int Wd = heads * D;
    if (Wd <= 0 || (Wd & 31) != 0) continue;
    const size_t wbLen = lenW(wbName);
    if (wbLen == 0 || (wbLen % (size_t)heads) != 0) continue;
    const int C = (int)(wbLen / (size_t)heads);
    if (!width(C)) continue;
    const size_t qLen = (size_t)C * (size_t)Wd;
    if (lenW(qName) != qLen || lenW(kName) != qLen || lenW(vName) != qLen || lenW(gName) != qLen) continue;
    addBlock(pre, C, Wd, heads);
  }
  addBlock(reqPre, reqC, reqWd, reqHeads);
  if (specs.empty()) return false;

  size_t totalBytes = 0;
  for (const auto& s : specs) totalBytes += packedI8Bytes(s.C, s.Wd);

  bool reuse = (I8_CACHE.slab != nullptr && I8_CACHE.bytes == totalBytes && I8_CACHE.entries.size() == specs.size());
  if (reuse) {
    for (const auto& s : specs) {
      if (!I8_CACHE.entries.count(I8Key{s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.C, s.Wd, s.heads})) { reuse = false; break; }
    }
  }
  if (reuse) return true;

  // Evict stale slab before allocating replacement so old and new slabs never coexist.
  I8_CACHE.evict();
  uint8_t* slab = nullptr;
  bool fromPool = false;
  if (!allocHeldPack(slab, totalBytes, fromPool)) {
    scratchReportOOM("grid80.i8W", totalBytes);
    lfFailJob("out of device memory for the grid attention's packed weights");      // (a server goes on to its next job)
  }

  size_t off = 0;
  for (const auto& s : specs) {
    uint8_t* d = slab + off;
    off += packedI8Bytes(s.C, s.Wd);
    const unsigned grid = (unsigned)(4 * s.Wd + 16);
    switch (s.C) {
      case 256: packRF80I8K<256><<<grid, 256, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
      case 320: packRF80I8K<320><<<grid, 320, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
      case 384: packRF80I8K<384><<<grid, 384, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
      case 448: packRF80I8K<448><<<grid, 448, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
      case 512: packRF80I8K<512><<<grid, 512, 0, STREAM>>>(s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.Wd, s.heads, d); break;
      default: break;
    }
    CK(cudaGetLastError());
    I8_CACHE.entries[I8Key{s.Wq, s.Wk, s.Wv, s.Wg, s.Wb, s.C, s.Wd, s.heads}] = d;
  }
  pdlMarkPack();
  I8_CACHE.slab = slab;
  I8_CACHE.bytes = totalBytes;
  I8_CACHE.fromPool = fromPool;
  return true;
#else
  (void)reqPre; (void)reqC; (void)reqWd; (void)reqHeads;
  return false;
#endif
}

// Verify loaded sm_80..sm_88 PTX/SASS (ptxVersion in [80, 89)) and pre-warm smemAttr for both
// TR=false and TR=true (main kernel + bias tail) outside graph capture using explicit CUDA types.
template <int C, bool WHOLE_K>
inline bool ensureI8Attr() {
  constexpr size_t smem = i8Smem<C, WHOLE_K>();
  constexpr size_t tSmem = biasTailSmem<C>();
  static LF_TLS int state = 0;  // 0 = unchecked, 1 = ready, -1 = unavailable
  if (state == 0) {
    if (capturingNow()) return false;
    if (!smHolds(1, smem) || !smHolds(1, tSmem)) { state = -1; return false; }
    cudaFuncAttributes a0{}, a1{}, b0{}, b1{};
#if LF_PAIR_FP16
    const cudaError_t e0 = cudaFuncGetAttributes(&a0, (gridInI8RegFused80K<C, half, false, WHOLE_K>));
    const cudaError_t e1 = cudaFuncGetAttributes(&a1, (gridInI8RegFused80K<C, half, true,  WHOLE_K>));
    const cudaError_t e2 = cudaFuncGetAttributes(&b0, (gridBiasI8Tail80K<C, half, false>));
    const cudaError_t e3 = cudaFuncGetAttributes(&b1, (gridBiasI8Tail80K<C, half, true>));
#else
    const cudaError_t e0 = cudaFuncGetAttributes(&a0, (gridInI8RegFused80K<C, __nv_bfloat16, false, WHOLE_K>));
    const cudaError_t e1 = cudaFuncGetAttributes(&a1, (gridInI8RegFused80K<C, __nv_bfloat16, true,  WHOLE_K>));
    const cudaError_t e2 = cudaFuncGetAttributes(&b0, (gridBiasI8Tail80K<C, __nv_bfloat16, false>));
    const cudaError_t e3 = cudaFuncGetAttributes(&b1, (gridBiasI8Tail80K<C, __nv_bfloat16, true>));
#endif
    const bool sm89 = (ccOf() == 89);
    auto ptxOk = [sm89](cudaError_t e, const cudaFuncAttributes& a) {
      return e == cudaSuccess && (sm89 ? (a.ptxVersion >= 89) : (a.ptxVersion >= 80 && a.ptxVersion < 89));
    };
    const bool ok = ptxOk(e0, a0) && ptxOk(e1, a1) && ptxOk(e2, b0) && ptxOk(e3, b1);
    if (!ok) {
      cudaGetLastError();
      state = -1;
      return false;
    }
#if LF_PAIR_FP16
    smemAttr((gridInI8RegFused80K<C, half, false, WHOLE_K>), (int)smem);
    smemAttr((gridInI8RegFused80K<C, half, true,  WHOLE_K>), (int)smem);
    smemAttr((gridBiasI8Tail80K<C, half, false>), (int)tSmem);
    smemAttr((gridBiasI8Tail80K<C, half, true>),  (int)tSmem);
#else
    smemAttr((gridInI8RegFused80K<C, __nv_bfloat16, false, WHOLE_K>), (int)smem);
    smemAttr((gridInI8RegFused80K<C, __nv_bfloat16, true,  WHOLE_K>), (int)smem);
    smemAttr((gridBiasI8Tail80K<C, __nv_bfloat16, false>), (int)tSmem);
    smemAttr((gridBiasI8Tail80K<C, __nv_bfloat16, true>),  (int)tSmem);
#endif
    state = 1;
  }
  return state == 1;
}

template <int C, bool TR, bool WHOLE_K>
inline void launchI8Kernel(const float* pair, const float* sc, const float* of,
                           const uint8_t* packedW, const float* gateBias,
                           half* qkvgOut, half* bias,
                           int n, int stride, int heads, int Wd, bool swapBias,
                           size_t q0, size_t count, size_t w0, size_t w1,
                           unsigned* ovf) {
  constexpr size_t smem = i8Smem<C, WHOLE_K>();
  // When multi-chunking is forced by tight VRAM (bias != nullptr and count > w1 - w0), run the heavy
  // GEMM kernel ONLY on [w0, w1) (100% uniform CTAs) and dispatch the high-occupancy bias tail on [w1, q0+count).
  const bool splitTail = (bias != nullptr) && (q0 == w0) && (w1 > w0) && (q0 + count > w1);
  const size_t gemmCount = splitTail ? (w1 - w0) : count;
  const unsigned grid = (unsigned)((gemmCount + 127) / 128);
#if LF_PAIR_FP16
  gridInI8RegFused80K<C, half, TR, WHOLE_K><<<grid, 128, smem, STREAM>>>(
    reinterpret_cast<const half*>(pair), sc, of, packedW, gateBias, qkvgOut, bias,
    n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1, ovf);
  CK(cudaGetLastError());
  if (splitTail) {
    const size_t tailCount = q0 + count - w1;
    const unsigned tGrid = (unsigned)((tailCount + 63) / 64);
    gridBiasI8Tail80K<C, half, TR><<<tGrid, 128, biasTailSmem<C>(), STREAM>>>(
      reinterpret_cast<const half*>(pair), sc, of, packedW, bias,
      n, stride, heads, Wd, swapBias, (uint32_t)w1, (uint32_t)tailCount, ovf);
    CK(cudaGetLastError());
  }
#else
  gridInI8RegFused80K<C, __nv_bfloat16, TR, WHOLE_K><<<grid, 128, smem, STREAM>>>(
    reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, packedW, gateBias, qkvgOut, bias,
    n, stride, heads, Wd, swapBias, (uint32_t)q0, (uint32_t)gemmCount, (uint32_t)w0, (uint32_t)w1, ovf);
  CK(cudaGetLastError());
  if (splitTail) {
    const size_t tailCount = q0 + count - w1;
    const unsigned tGrid = (unsigned)((tailCount + 63) / 64);
    gridBiasI8Tail80K<C, __nv_bfloat16, TR><<<tGrid, 128, biasTailSmem<C>(), STREAM>>>(
      reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, packedW, bias,
      n, stride, heads, Wd, swapBias, (uint32_t)w1, (uint32_t)tailCount, ovf);
    CK(cudaGetLastError());
  }
#endif
}

template <int C>
inline bool prepareI8Width(const std::string& pre, int Wd, int heads, bool tr) {
  (void)tr;
  const bool attrOk = useWholeKI8<C>() ? ensureI8Attr<C, true>() : ensureI8Attr<C, false>();
  if (!attrOk) return false;
  if (I8_CACHE.slab != nullptr && lookupPackedI8W<C>(pre, Wd, heads) != nullptr) return true;
  if (!preparePackedI8(pre, C, Wd, heads)) return false;
  return lookupPackedI8W<C>(pre, Wd, heads) != nullptr;
}

inline bool prepareI8(const std::string& pre, int C, int Wd, int heads, size_t pairs, bool tr) {
#if LF_GRID80_I8 || LF_GRID80_I8_SM89
  if (!canRunI8(C, Wd, heads, pairs)) return false;
  switch (C) {
    case 256: return prepareI8Width<256>(pre, Wd, heads, tr);
    case 320: return prepareI8Width<320>(pre, Wd, heads, tr);
    case 384: return prepareI8Width<384>(pre, Wd, heads, tr);
    case 448: return prepareI8Width<448>(pre, Wd, heads, tr);
    case 512: return prepareI8Width<512>(pre, Wd, heads, tr);
    default:  return false;
  }
#else
  (void)pre; (void)C; (void)Wd; (void)heads; (void)pairs; (void)tr;
  return false;
#endif
}

template <int C>
inline void runI8Width(const float* pair, const std::string& pre, const float* gateBias,
                       half* qkvgOut, half* bias, int n, int stride, int heads, int Wd,
                       bool tr, bool biasSwap, size_t q0, size_t count, size_t w0, size_t w1,
                       unsigned* ovf) {
  const uint8_t* pw = lookupPackedI8W<C>(pre, Wd, heads);
  const float* sc = W(pre + ".actNormScale");
  const float* of = W(pre + ".actNormOffset");
  if (useWholeKI8<C>()) {
    if (tr) launchI8Kernel<C, true,  true >(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1, ovf);
    else    launchI8Kernel<C, false, true >(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1, ovf);
  } else {
    if (tr) launchI8Kernel<C, true,  false>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1, ovf);
    else    launchI8Kernel<C, false, false>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1, ovf);
  }
}

inline void runI8(const float* pair, const std::string& pre, const float* gateBias,
                  half* qkvgOut, half* bias, int n, int C, int stride, int heads, int Wd,
                  bool tr, bool biasSwap, size_t q0, size_t count, size_t w0, size_t w1,
                  unsigned* ovf = nullptr) {
#if LF_GRID80_I8 || LF_GRID80_I8_SM89
  switch (C) {
    case 256: runI8Width<256>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1, ovf); break;
    case 320: runI8Width<320>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1, ovf); break;
    case 384: runI8Width<384>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1, ovf); break;
    case 448: runI8Width<448>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1, ovf); break;
    case 512: runI8Width<512>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1, ovf); break;
    default:  break;
  }
#else
  (void)pair; (void)pre; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)C; (void)stride; (void)heads; (void)Wd;
  (void)tr; (void)biasSwap; (void)q0; (void)count; (void)w0; (void)w1; (void)ovf;
#endif
}

// ---------- Track F16 Host Helpers ----------

inline bool canRunF16(int C, int Wd, size_t pairs) {
#if LF_GRID80_F16
  if (!eligibleAmpereCard()) return false;
  if (!width(C) || Wd <= 0 || (Wd & 31) != 0) return false;
  if (pairs < 4096) return false;
  return fitsSmem(F16_SMEM_3);
#else
  (void)C; (void)Wd; (void)pairs;
  return false;
#endif
}

inline const half* getPackedF16W(const std::string& pre, int C, int Wd) {
  using Key = std::tuple<const half*, const half*, const half*, const half*, int, int>;
  static LF_TLS std::map<Key, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { if (kv.second) CK(cudaFreeAsync(kv.second, STREAM)); }
      cache.clear();
    });
    hooked = true;
  }
  const half* Wq = Wh(pre + ".qProjection");
  const half* Wk = Wh(pre + ".kProjection");
  const half* Wv = Wh(pre + ".vProjection");
  const half* Wg = Wh(pre + ".gatingQuery");
  Key key{Wq, Wk, Wv, Wg, C, Wd};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const size_t elems = (size_t)4 * Wd * C;
  half* d = nullptr;
  CK(keptMalloc(&d, elems * sizeof(half)));
  runPackSafe([&](cudaStream_t st) { packWqF16SlabK<<<(unsigned)((elems + 255) / 256), 256, 0, st>>>(Wq, Wk, Wv, Wg, C, Wd, d); });
  return cache[key] = d;
}

template <int C, int STAGES>
inline bool ensureF16Attr() {
  constexpr size_t smem = (STAGES == 5) ? F16_SMEM_5 : F16_SMEM_3;
  static LF_TLS bool attr = false;
  if (!attr) {
    if (capturingNow()) return false;
    smemAttr((gridIn16Gemm80K<C, STAGES>), (int)smem);
    attr = true;
  }
  return true;
}

template <int C, int STAGES>
inline void launchF16Kernel(const half* act, const half* Wslab, const float* gateBias,
                            half* qkvgOut, size_t prs, int Wd) {
  constexpr size_t smem = (STAGES == 5) ? F16_SMEM_5 : F16_SMEM_3;
  const int NT = (4 * Wd) >> 7;
  const size_t rowTiles = (prs + 127) / 128;
  const dim3 grid = (rowTiles <= 65535) ? dim3((unsigned)NT, (unsigned)rowTiles, 1u)
                                        : dim3((unsigned)(rowTiles * (size_t)NT), 1u, 1u);
  gridIn16Gemm80K<C, STAGES><<<grid, 128, smem, STREAM>>>(act, Wslab, gateBias, qkvgOut, prs, Wd);
}

inline bool prepareF16(const std::string& pre, int C, int Wd, size_t pairs) {
#if LF_GRID80_F16
  if (!canRunF16(C, Wd, pairs)) return false;
  static const bool useSt5 = smHolds(2, F16_SMEM_5);
  bool attrOk = false;
  switch (C) {
    case 256: attrOk = useSt5 ? ensureF16Attr<256, 5>() : ensureF16Attr<256, 3>(); break;
    case 320: attrOk = useSt5 ? ensureF16Attr<320, 5>() : ensureF16Attr<320, 3>(); break;
    case 384: attrOk = useSt5 ? ensureF16Attr<384, 5>() : ensureF16Attr<384, 3>(); break;
    case 448: attrOk = useSt5 ? ensureF16Attr<448, 5>() : ensureF16Attr<448, 3>(); break;
    case 512: attrOk = useSt5 ? ensureF16Attr<512, 5>() : ensureF16Attr<512, 3>(); break;
    default:  return false;
  }
  return attrOk && getPackedF16W(pre, C, Wd) != nullptr;
#else
  (void)pre; (void)C; (void)Wd; (void)pairs;
  return false;
#endif
}

template <int C>
inline void runF16Width(const half* act, const std::string& pre, const float* gateBias,
                        half* qkvgOut, size_t prs, int Wd) {
  const half* wslab = getPackedF16W(pre, C, Wd);
  static const bool useSt5 = smHolds(2, F16_SMEM_5);
  if (useSt5) launchF16Kernel<C, 5>(act, wslab, gateBias, qkvgOut, prs, Wd);
  else        launchF16Kernel<C, 3>(act, wslab, gateBias, qkvgOut, prs, Wd);
}

inline void runF16(const half* act, const std::string& pre, const float* gateBias,
                   half* qkvgOut, size_t prs, int C, int Wd) {
#if LF_GRID80_F16
  switch (C) {
    case 256: runF16Width<256>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    case 320: runF16Width<320>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    case 384: runF16Width<384>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    case 448: runF16Width<448>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    case 512: runF16Width<512>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    default:  break;
  }
#else
  (void)act; (void)pre; (void)gateBias; (void)qkvgOut; (void)prs; (void)C; (void)Wd;
#endif
}

#endif  // LF_GRID80_STANDALONE

}  // namespace grid80
