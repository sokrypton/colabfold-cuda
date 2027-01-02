// Wide-pair Triangle Output (centerNorm + outputProj + gate + residual add, C in {256, 320, 384, 448, 512})
// on Ampere (sm_80..sm_88) mma.sync. LF_TRIOUT80_F16_EXT also opts the ordinary F16 path into
// native sm_89 (bit 0) and sm_120/121 (bit 1). I8 and compact dispatch stay Ampere-only.
//
// Two independently toggleable tracks (<= 0 B extra persistent VRAM, <= 0 B extra peak scratch VRAM):
//   1. Track I8 (-DLF_TRIOUT80_I8=1, default 1; Ampere sm_80..sm_88 + --fp8 ONLY):
//      - packI8K<C>: packs Wout [C][C] half -> [C/32][C/64][32][64] s8 (kperm + nperm32) + invW[C] f32
//        (exact C*C + 4*C bytes = 0 B delta vs to8::packed<C>).
//      - triOutI8K80<PT, C, LIVE, MINB>: 4-warp MT=2 (R=128 rows/CTA) zero-spill register-fused
//        IMMA.16832.S8 kernel:
//          * 0-pad sw64_bf16 128B full-line prod loads (2 rounds x 64 rows), 0-conflict GW=16 row stats.
//          * Single-pass ldmatrix.trans hardware transpose into register-resident xa[2][KS][4] (0 LDSM(A)).
//          * BN=32 WHOLE_K STAGES=2 sw64b weight staging (4.00 IMMA/LDSM, SMEM 33.25..65.25 KB -> 3/3/3/2/2
//            CTAs/SM on 164 KB sm_80 vs to8's 3/3/2/2/2 and 0 B spills vs to8's 80..232 B stack spills!).
//          * Direct 16B STG.128 / float4 epilogue (0 Os SMEM, 0 SHFL, prefetched t2 & pair).
//   2. Track F16 (-DLF_TRIOUT80_F16=1, default 1; Ampere by default):
//      - packF16K<C>: packs Wout [C][C] half -> [C/32][C/32][32][32] half (nperm32)
//        (exact C*C*2 bytes = 0 B delta vs triangleOutTiles(Wout, C, 32)).
//      - triOutF16K80<PT, C, WARPS, STAGES, LIVE, MINB>: zero-spill 0-ULP FP16-weight / F32-accum HMMA.16816:
//          * C in {256, 320, 384}: WARPS=4 (R=64), STAGES=2 (SMEM 33..49 KB -> 3/2/2 CTAs/SM on 164 KB
//            AND 2/2/2 CTAs/SM on 100 KB vs triangleOutK<VST>'s 1 CTA/SM at C=384!).
//          * C in {448, 512}: WARPS=8 (R=128 -> HALF L2 Wout traffic & 8 warps/SM even on 100 KB cards!),
//            STAGES=2 (C=448, 57.5 KB) or STAGES=3 (C=512, 97 KB when fitsSmem, else STAGES=2 65.5 KB).
//          * Non-transposed ldsm4 (0 MT88 in GEMM), 0 SHFL epilogue, 0 B stack spills on all 7 arches.
#pragma once
#include "kshard.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstdint>
#include <type_traits>
#endif
#ifndef LF_TRIOUT80_STANDALONE
#include <map>
#include "liveplanes.cuh"
#else
#ifndef LF_TRI_LIVE_PROD_SM80
#define LF_TRI_LIVE_PROD_SM80 1
#endif
#ifndef LF_TRI_LIVE_PROD_SM86
#define LF_TRI_LIVE_PROD_SM86 0
#endif
#endif

#ifndef LF_TRIOUT80_I8
#define LF_TRIOUT80_I8 1
#endif
#ifndef LF_TRIOUT80_F16
#define LF_TRIOUT80_F16 1
#endif

#ifndef LF_TRIOUT80_F16_EXT
#define LF_TRIOUT80_F16_EXT 2
#define LF_TRIOUT80_F16_EXT_AUTO 1
#else
#define LF_TRIOUT80_F16_EXT_AUTO 0
#endif
#if LF_TRIOUT80_F16_EXT < 0 || LF_TRIOUT80_F16_EXT > 3
#error "LF_TRIOUT80_F16_EXT must be in 0..3"
#endif
#ifndef LF_TRIOUT80_F16_EXT_ENV
#define LF_TRIOUT80_F16_EXT_ENV 0
#endif
#if LF_TRIOUT80_F16_EXT_ENV != 0 && LF_TRIOUT80_F16_EXT_ENV != 1
#error "LF_TRIOUT80_F16_EXT_ENV must be 0 or 1"
#endif
#ifndef LF_TRIOUT80_F16_EXT_SM12_MIN_SMS
#define LF_TRIOUT80_F16_EXT_SM12_MIN_SMS 150
#endif
#if LF_TRIOUT80_F16_EXT_SM12_MIN_SMS < 0
#error "LF_TRIOUT80_F16_EXT_SM12_MIN_SMS must be >= 0"
#endif
#if LF_TRIOUT80_F16_EXT && LF_TRIOUT80_F16_EXT_ENV && !defined(__CUDACC_RTC__)
#include <cstdlib>
#endif
#if LF_TRIOUT80_F16_EXT && defined(LF_AF3_MAIN_TU) && !defined(LF_TRIOUT80_STANDALONE)
#include "mx8triout12.h"
#include "triwide_ada.h"
#endif

#ifndef LF_TRIOUT80_COMPACT
#define LF_TRIOUT80_COMPACT 1
#endif
#ifndef LF_TRIOUT80_COMPACT_SM86
#define LF_TRIOUT80_COMPACT_SM86 1
#endif
#if LF_TRIOUT80_COMPACT_SM86 != 0 && LF_TRIOUT80_COMPACT_SM86 != 1
#error "LF_TRIOUT80_COMPACT_SM86 must be 0 or 1"
#endif

namespace triout80 {

// ============================================================================
// Device Primitives (unique to80_ prefix; sm_80+ PTX strictly arch-guarded)
// ============================================================================

__device__ __forceinline__ int to80_sw64_bf16(int c, int p) { return c * 64 + ((p ^ (c & 7)) << 3); }
__device__ __forceinline__ int to80_sw64b(int r, int k16)   { return r * 64 + ((k16 ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ int to80_sw32_h(int r, int k8)   { return r * 32 + ((k8 ^ ((r >> 1) & 3)) << 3); }

__device__ __forceinline__ void to80_cp16(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)valid; __trap();
#endif
}

__device__ __forceinline__ void to80_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void to80_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void to80_ldsm4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)p; __trap();
#endif
}

__device__ __forceinline__ void to80_ldsm4t(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)p; __trap();
#endif
}

__device__ __forceinline__ void to80_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void to80_mmaF16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ float to80_sigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ uint32_t to80_packH2(float lo, float hi) {
  half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float2 to80_bf2f(uint32_t w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
#else
  (void)w; __trap(); return make_float2(0.f, 0.f);
#endif
}

template <int C>
__device__ __forceinline__ float to80_fi(int n) {
  if constexpr (C <= 256) return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f;
  else return (float)n;
}

__device__ __forceinline__ uint32_t to80_packS8x4(float a, float b, float c, float d) {
  auto rb = [](float v) { return __float_as_uint(v + 12582912.f) & 255u; };
  return rb(a) | (rb(b) << 8) | (rb(c) << 16) | (rb(d) << 24);
}

// K-permutation mapping ldsm4t lane order to mma.m16n8k32.s8 4-byte A-fragment order.
__host__ __device__ __forceinline__ int to80_kperm(int k) {
  int b = k & ~15, p = k & 15, tig = p >> 2, e = p & 3;
  return b + ((e >> 1) << 3) + (tig << 1) + (e & 1);
}

// N-permutation within 32-col groups so each lane's 4 MMA N-tiles (8 outputs) are contiguous canonical cols.
__host__ __device__ __forceinline__ int to80_nperm32(int c) {
  int b = c & ~31, p = c & 31, nt = p >> 3, tig = (p >> 1) & 3, e = p & 1;
  return b + (tig << 3) + (nt << 1) + e;
}

template <class PT>
__device__ __forceinline__ void to80_epilI8Row8(PT* pair, size_t off, const int (&acc)[4][4], int ab,
                                                float ir, const float (&iw)[8], const uint4& gv, const uint4& pv16, int Cval) {
  (void)Cval;
  const uint32_t gs[4] = {gv.x, gv.y, gv.z, gv.w};
  if constexpr (std::is_same_v<PT, float>) {
    float4 p0 = *reinterpret_cast<const float4*>(pair + off);
    float4 p1 = *reinterpret_cast<const float4*>(pair + off + 4);
    float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gs[0]));
    float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gs[1]));
    float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[2]));
    float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gs[3]));
    p0.x = fmaf((float)acc[0][ab * 2]     * (ir * iw[0]), to80_sigm(g0.x), p0.x);
    p0.y = fmaf((float)acc[0][ab * 2 + 1] * (ir * iw[1]), to80_sigm(g0.y), p0.y);
    p0.z = fmaf((float)acc[1][ab * 2]     * (ir * iw[2]), to80_sigm(g1.x), p0.z);
    p0.w = fmaf((float)acc[1][ab * 2 + 1] * (ir * iw[3]), to80_sigm(g1.y), p0.w);
    p1.x = fmaf((float)acc[2][ab * 2]     * (ir * iw[4]), to80_sigm(g2.x), p1.x);
    p1.y = fmaf((float)acc[2][ab * 2 + 1] * (ir * iw[5]), to80_sigm(g2.y), p1.y);
    p1.z = fmaf((float)acc[3][ab * 2]     * (ir * iw[6]), to80_sigm(g3.x), p1.z);
    p1.w = fmaf((float)acc[3][ab * 2 + 1] * (ir * iw[7]), to80_sigm(g3.y), p1.w);
    *reinterpret_cast<float4*>(pair + off)     = p0;
    *reinterpret_cast<float4*>(pair + off + 4) = p1;
  } else {
    const uint32_t ps[4] = {pv16.x, pv16.y, pv16.z, pv16.w};
    uint32_t out[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[nt]));
      float o0 = (Cval <= 256 ? to80_fi<256>(acc[nt][ab * 2])     : (float)acc[nt][ab * 2])     * (ir * iw[2 * nt]);
      float o1 = (Cval <= 256 ? to80_fi<256>(acc[nt][ab * 2 + 1]) : (float)acc[nt][ab * 2 + 1]) * (ir * iw[2 * nt + 1]);
      if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ps[nt]));
        __nv_bfloat162 res = __floats2bfloat162_rn(fmaf(o0, to80_sigm(g2.x), p2.x),
                                                   fmaf(o1, to80_sigm(g2.y), p2.y));
        out[nt] = *reinterpret_cast<const uint32_t*>(&res);
#else
        out[nt] = 0u;
#endif
      } else {
        float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&ps[nt]));
        half2 res = __floats2half2_rn(fmaf(o0, to80_sigm(g2.x), p2.x),
                                      fmaf(o1, to80_sigm(g2.y), p2.y));
        out[nt] = *reinterpret_cast<const uint32_t*>(&res);
      }
    }
    *reinterpret_cast<uint4*>(pair + off) = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

template <class PT>
__device__ __forceinline__ void to80_epilF16Row8(PT* pair, size_t off, const float (&acc)[4][4], int ab,
                                                 const uint4& gv, const uint4& pv16) {
  const uint32_t gs[4] = {gv.x, gv.y, gv.z, gv.w};
  if constexpr (std::is_same_v<PT, float>) {
    float4 p0 = *reinterpret_cast<const float4*>(pair + off);
    float4 p1 = *reinterpret_cast<const float4*>(pair + off + 4);
    float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gs[0]));
    float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gs[1]));
    float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[2]));
    float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&gs[3]));
    p0.x = fmaf(acc[0][ab * 2],     to80_sigm(g0.x), p0.x);
    p0.y = fmaf(acc[0][ab * 2 + 1], to80_sigm(g0.y), p0.y);
    p0.z = fmaf(acc[1][ab * 2],     to80_sigm(g1.x), p0.z);
    p0.w = fmaf(acc[1][ab * 2 + 1], to80_sigm(g1.y), p0.w);
    p1.x = fmaf(acc[2][ab * 2],     to80_sigm(g2.x), p1.x);
    p1.y = fmaf(acc[2][ab * 2 + 1], to80_sigm(g2.y), p1.y);
    p1.z = fmaf(acc[3][ab * 2],     to80_sigm(g3.x), p1.z);
    p1.w = fmaf(acc[3][ab * 2 + 1], to80_sigm(g3.y), p1.w);
    *reinterpret_cast<float4*>(pair + off)     = p0;
    *reinterpret_cast<float4*>(pair + off + 4) = p1;
  } else {
    const uint32_t ps[4] = {pv16.x, pv16.y, pv16.z, pv16.w};
    uint32_t out[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[nt]));
      if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ps[nt]));
        __nv_bfloat162 res = __floats2bfloat162_rn(fmaf(acc[nt][ab * 2],     to80_sigm(g2.x), p2.x),
                                                   fmaf(acc[nt][ab * 2 + 1], to80_sigm(g2.y), p2.y));
        out[nt] = *reinterpret_cast<const uint32_t*>(&res);
#else
        out[nt] = 0u;
#endif
      } else {
        float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&ps[nt]));
        half2 res = __floats2half2_rn(fmaf(acc[nt][ab * 2],     to80_sigm(g2.x), p2.x),
                                      fmaf(acc[nt][ab * 2 + 1], to80_sigm(g2.y), p2.y));
        out[nt] = *reinterpret_cast<const uint32_t*>(&res);
      }
    }
    *reinterpret_cast<uint4*>(pair + off) = make_uint4(out[0], out[1], out[2], out[3]);
  }
}

// ============================================================================
// TRACK I8: Zero-Spill Register-Fused Ampere INT8 (sm_80..sm_88 ONLY)
// ============================================================================

template <int C>
struct I8Cfg {
  static constexpr int R = 128, XR = 64, BN = 32, BK = 64;
  static constexpr int MINB = (C <= 256) ? 3 : 2;
  static constexpr size_t MAIN = (size_t)C * XR * 2;
  static constexpr size_t SMEM = MAIN + (size_t)3 * XR * 4 + (size_t)R * 4;
  static constexpr size_t PACKED_BYTES = (size_t)C * C + (size_t)C * sizeof(float);
};

template <int C>
__global__ void packI8K(const half* __restrict__ W, unsigned char* __restrict__ dst)
#if LF_OWN(4)
{
  if constexpr (LF_NEVER_INT8) LF_TRAP      // (eligibleI8Card(): bf16Kernels() && cc 80..88 && int8Asked())
  const int col = blockIdx.x;
  const int realCol = to80_nperm32(col);
  const int k = threadIdx.x;
  const int realK = to80_kperm(k);
  __shared__ float smx[C];
  const float w = __half2float(W[(size_t)realK * C + realCol]);
  smx[k] = fabsf(w);
  __syncthreads();
  for (int len = C; len > 1;) {
    const int s = (len + 1) >> 1;
    if (k + s < len) smx[k] = fmaxf(smx[k], smx[k + s]);
    __syncthreads();
    len = s;
  }
  const float mx = smx[0], sc = mx > 0.f ? 127.f / mx : 0.f;
  const int nb32 = col >> 5, nn = col & 31;
  const int kb = k >> 6, kk = k & 63;
  dst[((size_t)nb32 * (C >> 6) + kb) * (32 * 64) + nn * 64 + kk] =
      (unsigned char)(signed char)__float2int_rn(w * sc);
  if (k == 0) reinterpret_cast<float*>(dst + (size_t)C * C)[realCol] = mx * (1.f / 127.f);
}
#else
;
#endif

template <class PT, int C, bool LIVE, int MINB = I8Cfg<C>::MINB, int FIXED = 0>
__global__ void __launch_bounds__(128, MINB)
triOutI8K80(const __nv_bfloat16* __restrict__ prod,
            const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
            const unsigned char* __restrict__ Wq, const half* __restrict__ t2,
            PT* __restrict__ pair, int L, int Lp, RectMap rm, int K)
#if LF_OWN(4)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  // Mol-1's most compact products have one or two slabs. Stage only those
  // slabs, keeping C as the global weight stride and the norm denominator.
  constexpr int WIDTH = FIXED ? FIXED : C;
  using Cfg = I8Cfg<WIDTH>;
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
  const int products = FIXED ? K : (LIVE ? (((K >> 16) > 0 && ((K >> 16) - 1) < (K & 0xFFFF)) ? ((K >> 16) - 1) : (K & 0xFFFF)) : C);
  if constexpr (FIXED) { K = FIXED; }
  else if constexpr (LIVE) { K = K & 0xFFFF; }
#else
  const int products = FIXED ? K : C;
  if constexpr (FIXED) K = FIXED;
#endif
  constexpr int MT = 2, R = 128, XR = 64, BN = 32, BK = 64, KS = C / 32, KB_TOT = C >> 6;
  const int kbLim = LIVE ? (K >> 6) : KB_TOT;

  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(smem + Cfg::MAIN);
  unsigned* prs = reinterpret_cast<unsigned*>(stat + 3 * XR);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, tig = lane & 3;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  const size_t row0 = (size_t)blockIdx.x * R;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)Lp;

  {
    const size_t row = row0 + threadIdx.x;
    unsigned u = (unsigned)row, iq = u / Jr, ii = rm.i0 + iq, jj = rm.j0 + (u - iq * Jr);
    prs[threadIdx.x] = (row < plane && ii < (unsigned)L && jj < (unsigned)L) ? (ii * (unsigned)L + jj) : ~0u;
  }

  uint32_t xa[MT][KS][4];
  float invR[MT][2];

  const int pLoad  = threadIdx.x & 7;
  const int cLoad0 = threadIdx.x >> 3;
  const int cLdSub = (lane >> 3) * 8 + (lane & 7);
  constexpr int GW = 16, GP = 2, NV = C / GW;
  const int grp = lane >> 4, c0 = lane & 15;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int wL = pLoad >> 1, abL = pLoad & 1;
    const size_t rowL = row0 + (size_t)wL * 32 + mt * 16 + abL * 8;
    const bool validL = rowL < plane;
    const size_t srcOff = validL ? rowL : 0;
    if constexpr (LIVE) {
      for (int kb = 0; kb < kbLim; ++kb) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c = kb * 64 + s * 16 + cLoad0;
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
          const bool validP = validL && (c < products);
          to80_cp16(Ps + to80_sw64_bf16(c, pLoad), validP ? (prod + (size_t)c * stride + srcOff) : prod, validP);
#else
          to80_cp16(Ps + to80_sw64_bf16(c, pLoad), prod + (size_t)c * stride + srcOff, validL && (!FIXED || c < products));
#endif
        }
      }
    } else {
#pragma unroll
      for (int c = cLoad0; c < C; c += 16)
        to80_cp16(Ps + to80_sw64_bf16(c, pLoad), prod + (size_t)c * stride + srcOff, validL);
    }
    to80_cpCommit();
    to80_cpWait<0>();
    __syncthreads();

#pragma unroll 1
    for (int it = 0; it < 8 / GP; ++it) {
      const int rpLocal = it * GP + grp;
      const int pChunk  = warp * 2 + (rpLocal >> 2);
      const int wOff    = rpLocal & 3;
      uint32_t raw[NV];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < KB_TOT; ++kb) {
        if constexpr (LIVE) { if (kb >= kbLim) break; }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int k = kb * 4 + e;
          uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + to80_sw64_bf16(c0 + 16 * k, pChunk) + wOff * 2);
          raw[k] = w;
          float2 f = to80_bf2f(w);
          s0 += f.x; s1 += f.y;
        }
      }
#pragma unroll
      for (int o = GW / 2; o; o >>= 1) {
        s0 += __shfl_xor_sync(~0u, s0, o, GW);
        s1 += __shfl_xor_sync(~0u, s1, o, GW);
      }
      const float m0 = s0 * (1.f / (float)C), m1 = s1 * (1.f / (float)C);
      float q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < KB_TOT; ++kb) {
        if constexpr (LIVE) { if (kb >= kbLim) break; }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int k = kb * 4 + e;
          float2 f = to80_bf2f(raw[k]);
          float d0 = f.x - m0, d1 = f.y - m1;
          q0 = fmaf(d0, d0, q0); q1 = fmaf(d1, d1, q1);
        }
      }
      if constexpr (LIVE) {
        float dead = (float)((KB_TOT - kbLim) * 4);
        q0 = fmaf(dead, m0 * m0, q0); q1 = fmaf(dead, m1 * m1, q1);
      }
#pragma unroll
      for (int o = GW / 2; o; o >>= 1) {
        q0 += __shfl_xor_sync(~0u, q0, o, GW);
        q1 += __shfl_xor_sync(~0u, q1, o, GW);
      }
      const float inv0 = rsqrtf(q0 * (1.f / (float)C) + 1e-5f);
      const float inv1 = rsqrtf(q1 * (1.f / (float)C) + 1e-5f);
      float mx0 = 0.f, mx1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < KB_TOT; ++kb) {
        if constexpr (LIVE) { if (kb >= kbLim) break; }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int k = kb * 4 + e;
          const int ch = c0 + 16 * k;
          const float sc = __ldg(cnScale + ch), of = __ldg(cnOffset + ch);
          float2 f = to80_bf2f(raw[k]);
          mx0 = fmaxf(mx0, fabsf((f.x - m0) * inv0 * sc + of));
          mx1 = fmaxf(mx1, fabsf((f.y - m1) * inv1 * sc + of));
        }
      }
#pragma unroll
      for (int o = GW / 2; o; o >>= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, o, GW));
        mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, o, GW));
      }
      const int sr = warp * 16 + rpLocal * 2;
      if (c0 == 0) {
        stat[sr] = m0; stat[sr + 1] = m1;
        stat[XR + sr] = inv0; stat[XR + sr + 1] = inv1;
        stat[2 * XR + sr] = mx0; stat[2 * XR + sr + 1] = mx1;
      }
    }
    __syncwarp();

    const int ra = warp * 16 + g, rb = ra + 8;
    const float ma = stat[ra], ia = stat[XR + ra], mxa = stat[2 * XR + ra];
    const float mb = stat[rb], ib = stat[XR + rb], mxb = stat[2 * XR + rb];
    const float sa = mxa > 0.f ? 127.f / mxa : 0.f;
    const float sb = mxb > 0.f ? 127.f / mxb : 0.f;
    invR[mt][0] = mxa * (1.f / 127.f);
    invR[mt][1] = mxb * (1.f / 127.f);

#pragma unroll
    for (int kb = 0; kb < KB_TOT; ++kb) {
      if constexpr (LIVE) { if (kb >= kbLim) break; }
      else if constexpr (C >= 448) { if (K > 0 && kb >= (K >> 6)) break; }
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int ks = kb * 2 + sub;
        uint32_t ra4[4], rb4[4];
        to80_ldsm4t(ra4, Ps + to80_sw64_bf16(ks * 32 + cLdSub, warp * 2));
        to80_ldsm4t(rb4, Ps + to80_sw64_bf16(ks * 32 + cLdSub, warp * 2 + 1));
        const int kbase = ks * 32 + (tig << 1);
        auto qHalf = [&](uint32_t u0, uint32_t u1, int c0_, float m, float iv, float s) -> uint32_t {
          const float2 sc0 = __ldg(reinterpret_cast<const float2*>(cnScale + c0_));
          const float2 of0 = __ldg(reinterpret_cast<const float2*>(cnOffset + c0_));
          const float2 sc1 = __ldg(reinterpret_cast<const float2*>(cnScale + c0_ + 8));
          const float2 of1 = __ldg(reinterpret_cast<const float2*>(cnOffset + c0_ + 8));
          const float2 f0 = to80_bf2f(u0);
          const float2 f1 = to80_bf2f(u1);
          return to80_packS8x4(((f0.x - m) * iv * sc0.x + of0.x) * s,
                               ((f0.y - m) * iv * sc0.y + of0.y) * s,
                               ((f1.x - m) * iv * sc1.x + of1.x) * s,
                               ((f1.y - m) * iv * sc1.y + of1.y) * s);
        };
        xa[mt][ks][0] = qHalf(ra4[0], ra4[1], kbase,      ma, ia, sa);
        xa[mt][ks][1] = qHalf(rb4[0], rb4[1], kbase,      mb, ib, sb);
        xa[mt][ks][2] = qHalf(ra4[2], ra4[3], kbase + 16, ma, ia, sa);
        xa[mt][ks][3] = qHalf(rb4[2], rb4[3], kbase + 16, mb, ib, sb);
      }
      if constexpr (C == 256) __syncwarp();
    }
    __syncthreads();
  }

  const float* invW = reinterpret_cast<const float*>(Wq + (size_t)C * C);
  const int wRow0 = threadIdx.x >> 2;
  const int wK16  = threadIdx.x & 3;
  const int mLd   = lane >> 3;
  const int nLd   = (mLd >> 1) * 8 + (lane & 7);
  const int k16Ld = mLd & 1;
  constexpr size_t STAGE_BYTES = (size_t)BN * WIDTH;

  auto issueN = [&](int nb, int st) {
    unsigned char* dst = smem + (size_t)st * STAGE_BYTES;
    const unsigned char* base = Wq + (size_t)nb * BN * C;
    if constexpr (LIVE) {
      for (int kb = 0; kb < kbLim; ++kb)
        to80_cp16(dst + (size_t)kb * (32 * BK) + to80_sw64b(wRow0, wK16),
                  base + (size_t)kb * (32 * BK) + wRow0 * 64 + (wK16 << 4), true);
    } else {
#pragma unroll
      for (int kb = 0; kb < KB_TOT; ++kb)
        to80_cp16(dst + (size_t)kb * (32 * BK) + to80_sw64b(wRow0, wK16),
                  base + (size_t)kb * (32 * BK) + wRow0 * 64 + (wK16 << 4), true);
    }
    to80_cpCommit();
  };

  constexpr int NSTEPS = C / BN;
  issueN(0, 0);

  for (int nb = 0; nb < NSTEPS; ++nb) {
    const int st = nb & 1;
    const int colBase = nb * BN + (tig << 3);
    uint4 gv[MT][2] = {}, pv[MT][2] = {};
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int ab = 0; ab < 2; ++ab) {
        const int lr = warp * 32 + mt * 16 + g + ab * 8;
        const unsigned pr = prs[lr];
        if (pr != ~0u) {
          gv[mt][ab] = *reinterpret_cast<const uint4*>(t2 + (row0 + lr) * C + colBase);
          if constexpr (sizeof(PT) == 2)
            pv[mt][ab] = *reinterpret_cast<const uint4*>(pair + (size_t)pr * C + colBase);
        }
      }

    to80_cpWait<0>();
    __syncthreads();
    if (nb + 1 < NSTEPS) issueN(nb + 1, st ^ 1);

    const unsigned char* Wst = smem + (size_t)st * STAGE_BYTES;
    int acc[MT][4][4] = {};
#pragma unroll
    for (int kb = 0; kb < KB_TOT; ++kb) {
      if constexpr (LIVE) { if (kb >= kbLim) break; }
      const unsigned char* blk = Wst + (size_t)kb * (32 * BK);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int ks = kb * 2 + sub;
        const int k16 = sub * 2 + k16Ld;
        uint32_t b0[4], b1[4];
        to80_ldsm4(b0, blk + to80_sw64b(nLd, k16));
        to80_ldsm4(b1, blk + to80_sw64b(16 + nLd, k16));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          to80_mmaS8(acc[mt][0], xa[mt][ks], b0[0], b0[1]);
          to80_mmaS8(acc[mt][1], xa[mt][ks], b0[2], b0[3]);
          to80_mmaS8(acc[mt][2], xa[mt][ks], b1[0], b1[1]);
          to80_mmaS8(acc[mt][3], xa[mt][ks], b1[2], b1[3]);
        }
      }
    }

    const float4 iw0 = __ldg(reinterpret_cast<const float4*>(invW + colBase));
    const float4 iw1 = __ldg(reinterpret_cast<const float4*>(invW + colBase + 4));
    const float iw[8] = {iw0.x, iw0.y, iw0.z, iw0.w, iw1.x, iw1.y, iw1.z, iw1.w};
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int ab = 0; ab < 2; ++ab) {
        const int lr = warp * 32 + mt * 16 + g + ab * 8;
        const unsigned pr = prs[lr];
        if (pr == ~0u) continue;
        to80_epilI8Row8<PT>(pair, (size_t)pr * C + colBase, acc[mt], ab, invR[mt][ab], iw, gv[mt][ab], pv[mt][ab], C);
      }
    }
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wq; (void)t2; (void)pair; (void)L; (void)Lp; (void)rm; (void)K;
#endif
}
#else
;
#endif

// ============================================================================
// TRACK F16: Zero-Spill Exact FP16-Weight / F32-Accum HMMA.16816
// ============================================================================

template <int C, int WARPS, int STAGES = 2>
struct F16Cfg {
  static constexpr int R = 16 * WARPS, XR = 64, NTH = 32 * WARPS, BN = 32;
  static constexpr int MINB = (WARPS == 8) ? 1 : (C <= 256 ? 3 : 2);
  static constexpr size_t PS_BYTES = (size_t)C * XR * 2;
  static constexpr size_t WS_BYTES = (size_t)STAGES * BN * C * 2;
  static constexpr size_t MAIN = PS_BYTES > WS_BYTES ? PS_BYTES : WS_BYTES;
  static constexpr size_t SMEM = MAIN + (size_t)2 * XR * 4 + (size_t)R * 4;
};

template <int C>
__global__ void packF16K(const half* __restrict__ W, half* __restrict__ dst)
#if LF_OWN(4)
{
  if constexpr (LF_NEVER_80UP_BUT_90) LF_TRAP      // (eligibleF16Card() or cc 89/120/121 device->native(ptx>=cc))
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)C * C) return;
  const int kk = (int)(e & 31);
  const size_t t1 = e >> 5;
  const int nn = (int)(t1 & 31);
  const size_t t2 = t1 >> 5;
  const int kb = (int)(t2 % (C >> 5));
  const int nb = (int)(t2 / (C >> 5));
  const int realCol = to80_nperm32(nb * 32 + nn);
  const int realK   = kb * 32 + kk;
  dst[e] = W[(size_t)realK * C + realCol];
}
#else
;
#endif

template <class PT, int C, int WARPS, int STAGES, bool LIVE, int MINB = F16Cfg<C, WARPS, STAGES>::MINB, int FIXED = 0>
__global__ void __launch_bounds__(32 * WARPS, MINB)
triOutF16K80(const __nv_bfloat16* __restrict__ prod,
             const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
             const half* __restrict__ Wp, const half* __restrict__ t2,
             PT* __restrict__ pair, int L, int Lp, RectMap rm, int K)
#if LF_OWN_AF3(3, 12)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if constexpr (FIXED == 0 && LF_TRIOUT80_F16_EXT == 0) LF_TRAP      // (eligibleF16Card(); runCompact()'s FIXED forms run on every card)
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int WIDTH = FIXED ? FIXED : C;
  using Cfg = F16Cfg<WIDTH, WARPS, STAGES>;
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
  const int products = FIXED ? K : (LIVE ? (((K >> 16) > 0 && ((K >> 16) - 1) < (K & 0xFFFF)) ? ((K >> 16) - 1) : (K & 0xFFFF)) : C);
  if constexpr (FIXED) { K = FIXED; }
  else if constexpr (LIVE) { K = K & 0xFFFF; }
#else
  const int products = FIXED ? K : C;
  if constexpr (FIXED) K = FIXED;
#endif
  static_assert(WARPS == 4 || WARPS == 8);
  static_assert(STAGES == 2 || STAGES == 3);
  constexpr int R = 16 * WARPS, XR = 64, NTH = 32 * WARPS, BN = 32, KS = C / 16, KB32 = C >> 5, KB64 = C >> 6;
  const int kb64Lim = LIVE ? (K >> 6) : KB64;
  const int kb32Lim = LIVE ? (K >> 5) : KB32;

  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(smem + Cfg::MAIN);
  unsigned* prs = reinterpret_cast<unsigned*>(stat + 2 * XR);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, tig = lane & 3;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  const size_t row0 = (size_t)blockIdx.x * R;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)Lp;

  if (threadIdx.x < R) {
    const size_t row = row0 + threadIdx.x;
    unsigned u = (unsigned)row, iq = u / Jr, ii = rm.i0 + iq, jj = rm.j0 + (u - iq * Jr);
    prs[threadIdx.x] = (row < plane && ii < (unsigned)L && jj < (unsigned)L) ? (ii * (unsigned)L + jj) : ~0u;
  }

  uint32_t xa[KS][4];

  const int pLoad  = threadIdx.x & 7;
  const int cLoad0 = threadIdx.x >> 3;
  constexpr int C_STEP = NTH / 8;
  const int cLdSub = (lane >> 3) * 8 + (lane & 7);
  // The F16 body already exists on all sm_80+ targets. Match triangleOutK's
  // 32 partial sums (including its four-bucket STATS8 tree) only on opt-in targets.
#if defined(__CUDA_ARCH__) && (((LF_TRIOUT80_F16_EXT & 1) && __CUDA_ARCH__ == 890) || \
    ((LF_TRIOUT80_F16_EXT & 2) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)))
#define LF_TRIOUT80_EXT_STATS 1
  constexpr int GW = 32;
#else
#define LF_TRIOUT80_EXT_STATS 0
  constexpr int GW = C >= 448 ? 32 : 16;
#endif
  constexpr int GP = 32 / GW;
  constexpr int NV = C / GW;
  constexpr int E_PER_64 = 64 / GW;
  const int grp = lane / GW, c0 = lane % GW;

  constexpr int ROUNDS = WARPS / 4;
#pragma unroll
  for (int rd = 0; rd < ROUNDS; ++rd) {
    const size_t rowL = row0 + (size_t)rd * 64 + pLoad * 8;
    const bool validL = rowL < plane;
    const size_t srcOff = validL ? rowL : 0;
    if constexpr (LIVE) {
      for (int kb64 = 0; kb64 < kb64Lim; ++kb64) {
#pragma unroll
        for (int s = 0; s < 64 / C_STEP; ++s) {
          const int c = kb64 * 64 + s * C_STEP + cLoad0;
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
          const bool validP = validL && (c < products);
          to80_cp16(Ps + to80_sw64_bf16(c, pLoad), validP ? (prod + (size_t)c * stride + srcOff) : prod, validP);
#else
          to80_cp16(Ps + to80_sw64_bf16(c, pLoad), prod + (size_t)c * stride + srcOff, validL && (!FIXED || c < products));
#endif
        }
      }
    } else {
#pragma unroll
      for (int c = cLoad0; c < C; c += C_STEP)
        to80_cp16(Ps + to80_sw64_bf16(c, pLoad), prod + (size_t)c * stride + srcOff, validL);
    }
    to80_cpCommit();
    to80_cpWait<0>();
    __syncthreads();

    constexpr int RPW = 32 / WARPS;
    for (int it = 0; it < RPW / GP; ++it) {
      const int rpGlob = warp * RPW + it * GP + grp;
      const int pChunk = rpGlob >> 2;
      const int wOff   = rpGlob & 3;
      uint32_t raw[NV];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int kb64 = 0; kb64 < KB64; ++kb64) {
        if constexpr (LIVE) { if (kb64 >= kb64Lim) break; }
#pragma unroll
        for (int e = 0; e < E_PER_64; ++e) {
          const int k = kb64 * E_PER_64 + e;
          uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + to80_sw64_bf16(c0 + GW * k, pChunk) + wOff * 2);
          raw[k] = w;
          float2 f = to80_bf2f(w);
          s0 += f.x; s1 += f.y;
        }
      }
#pragma unroll
      for (int o = GW / 2; o; o >>= 1) {
        s0 += __shfl_xor_sync(~0u, s0, o, GW);
        s1 += __shfl_xor_sync(~0u, s1, o, GW);
      }
#if LF_TRIOUT80_EXT_STATS
      const float m0 = s0 / C, m1 = s1 / C;
#else
      const float m0 = s0 * (1.f / (float)C), m1 = s1 * (1.f / (float)C);
#endif
      float q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int kb64 = 0; kb64 < KB64; ++kb64) {
        if constexpr (LIVE) { if (kb64 >= kb64Lim) break; }
#pragma unroll
        for (int e = 0; e < E_PER_64; ++e) {
          const int k = kb64 * E_PER_64 + e;
          float2 f = to80_bf2f(raw[k]);
          float d0 = f.x - m0, d1 = f.y - m1;
          q0 = fmaf(d0, d0, q0); q1 = fmaf(d1, d1, q1);
        }
      }
      if constexpr (LIVE) {
#if LF_TRIOUT80_EXT_STATS
        // Each skipped zero contributes one rounded FMA per 32 channels.
        for (int k = kb32Lim; k < KB32; ++k) {
          q0 = fmaf(m0, m0, q0); q1 = fmaf(m1, m1, q1);
        }
#else
        float dead = (float)((KB64 - kb64Lim) * E_PER_64);
        q0 = fmaf(dead, m0 * m0, q0); q1 = fmaf(dead, m1 * m1, q1);
#endif
      }
#pragma unroll
      for (int o = GW / 2; o; o >>= 1) {
        q0 += __shfl_xor_sync(~0u, q0, o, GW);
        q1 += __shfl_xor_sync(~0u, q1, o, GW);
      }
      const int sr = rpGlob * 2;
      if (c0 == 0) {
        stat[sr] = m0; stat[sr + 1] = m1;
#if LF_TRIOUT80_EXT_STATS
        stat[XR + sr] = rsqrtf(q0 / C + 1e-5f);
        stat[XR + sr + 1] = rsqrtf(q1 / C + 1e-5f);
#else
        stat[XR + sr] = rsqrtf(q0 * (1.f / (float)C) + 1e-5f);
        stat[XR + sr + 1] = rsqrtf(q1 * (1.f / (float)C) + 1e-5f);
#endif
#undef LF_TRIOUT80_EXT_STATS
      }
    }
    if constexpr (WARPS == 8) __syncthreads();
    else __syncwarp();

    if (WARPS == 4 || (warp >> 2) == rd) {
      const int lw = warp & 3;
      const int ra = lw * 16 + g, rb = ra + 8;
      const float ma = stat[ra], ia = stat[XR + ra];
      const float mb = stat[rb], ib = stat[XR + rb];
#pragma unroll
      for (int kb64 = 0; kb64 < KB64; ++kb64) {
        if constexpr (LIVE) { if (kb64 >= kb64Lim) break; }
        else if constexpr (C >= 448) { if (K > 0 && kb64 >= (K >> 6)) break; }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int k32 = kb64 * 2 + h;
          uint32_t ra4[4], rb4[4];
          to80_ldsm4t(ra4, Ps + to80_sw64_bf16(k32 * 32 + cLdSub, lw * 2));
          to80_ldsm4t(rb4, Ps + to80_sw64_bf16(k32 * 32 + cLdSub, lw * 2 + 1));
          const int kbase = k32 * 32 + (tig << 1);
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int ks = 2 * k32 + sub;
            const int c0_ = kbase + sub * 16;
            const int c1_ = c0_ + 8;
            const float2 s0 = __ldg(reinterpret_cast<const float2*>(cnScale + c0_));
            const float2 o0 = __ldg(reinterpret_cast<const float2*>(cnOffset + c0_));
            const float2 s1 = __ldg(reinterpret_cast<const float2*>(cnScale + c1_));
            const float2 o1 = __ldg(reinterpret_cast<const float2*>(cnOffset + c1_));
            const float2 fa0 = to80_bf2f(ra4[2 * sub]);
            const float2 fb0 = to80_bf2f(rb4[2 * sub]);
            const float2 fa1 = to80_bf2f(ra4[2 * sub + 1]);
            const float2 fb1 = to80_bf2f(rb4[2 * sub + 1]);
            xa[ks][0] = to80_packH2((fa0.x - ma) * ia * s0.x + o0.x, (fa0.y - ma) * ia * s0.y + o0.y);
            xa[ks][1] = to80_packH2((fb0.x - mb) * ib * s0.x + o0.x, (fb0.y - mb) * ib * s0.y + o0.y);
            xa[ks][2] = to80_packH2((fa1.x - ma) * ia * s1.x + o1.x, (fa1.y - ma) * ia * s1.y + o1.y);
            xa[ks][3] = to80_packH2((fb1.x - mb) * ib * s1.x + o1.x, (fb1.y - mb) * ib * s1.y + o1.y);
          }
        }
        if constexpr (C == 256 || C == 448) __syncwarp();
      }
    }
    __syncthreads();
  }

  const int wRow0 = threadIdx.x >> 2;
  const int wK8   = threadIdx.x & 3;
  const int mLd   = lane >> 3;
  const int nLd   = (mLd >> 1) * 8 + (lane & 7);
  const int k8Ld  = mLd & 1;

  auto issueN = [&](int nb, int st) {
    half* dst = reinterpret_cast<half*>(smem + (size_t)st * ((size_t)BN * WIDTH * 2));
    const half* base = Wp + (size_t)nb * ((size_t)BN * C);
    if constexpr (WARPS == 8) {
      const int kbOff = wRow0 >> 5;
      const int nr    = wRow0 & 31;
      if constexpr (LIVE) {
        for (int kb = kbOff; kb < kb32Lim; kb += 2)
          to80_cp16(dst + (size_t)kb * (32 * 32) + to80_sw32_h(nr, wK8),
                    base + (size_t)kb * (32 * 32) + nr * 32 + (wK8 << 3), true);
      } else {
#pragma unroll
        for (int kb = kbOff; kb < KB32; kb += 2)
          to80_cp16(dst + (size_t)kb * (32 * 32) + to80_sw32_h(nr, wK8),
                    base + (size_t)kb * (32 * 32) + nr * 32 + (wK8 << 3), true);
      }
    } else {
      if constexpr (LIVE) {
        for (int kb = 0; kb < kb32Lim; ++kb)
          to80_cp16(dst + (size_t)kb * (32 * 32) + to80_sw32_h(wRow0, wK8),
                    base + (size_t)kb * (32 * 32) + wRow0 * 32 + (wK8 << 3), true);
      } else {
#pragma unroll
        for (int kb = 0; kb < KB32; ++kb)
          to80_cp16(dst + (size_t)kb * (32 * 32) + to80_sw32_h(wRow0, wK8),
                    base + (size_t)kb * (32 * 32) + wRow0 * 32 + (wK8 << 3), true);
      }
    }
    to80_cpCommit();
  };

  constexpr int NSTEPS = C / BN;
  issueN(0, 0);
  if constexpr (STAGES == 3) { if (1 < NSTEPS) issueN(1, 1); }

  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const unsigned pr0 = prs[lr0], pr1 = prs[lr1];

  for (int nb = 0; nb < NSTEPS; ++nb) {
    const int st = (STAGES == 3) ? (nb % 3) : (nb & 1);
    const int colBase = nb * BN + (tig << 3);
    uint4 gv0 = {}, pv0 = {}, gv1 = {}, pv1 = {};
    if (pr0 != ~0u) {
      gv0 = *reinterpret_cast<const uint4*>(t2 + (row0 + lr0) * C + colBase);
      if constexpr (sizeof(PT) == 2) pv0 = *reinterpret_cast<const uint4*>(pair + (size_t)pr0 * C + colBase);
    }
    if (pr1 != ~0u) {
      gv1 = *reinterpret_cast<const uint4*>(t2 + (row0 + lr1) * C + colBase);
      if constexpr (sizeof(PT) == 2) pv1 = *reinterpret_cast<const uint4*>(pair + (size_t)pr1 * C + colBase);
    }
    if constexpr (STAGES == 3) {
      if (nb + 1 < NSTEPS) to80_cpWait<1>();
      else to80_cpWait<0>();
    } else {
      to80_cpWait<0>();
    }
    __syncthreads();
    if constexpr (STAGES == 3) {
      if (nb + 2 < NSTEPS) issueN(nb + 2, (nb + 2) % 3);
    } else {
      if (nb + 1 < NSTEPS) issueN(nb + 1, st ^ 1);
    }
    const half* Wst = reinterpret_cast<const half*>(smem + (size_t)st * ((size_t)BN * WIDTH * 2));

    float acc[4][4] = {};
    uint32_t fb[2][4];
    if constexpr (!LIVE) {
      // Continuous double-buffered single-slot LDSM across all K (zero cross-kb64 LDSM stalls!)
      to80_ldsm4(fb[0], Wst + to80_sw32_h(nLd, k8Ld));
#pragma unroll
      for (int s = 0; s < 2 * KS; ++s) {
        const int cur = s & 1;
        const int ks  = s >> 1;
        const int m   = 2 * cur;
        if (s + 1 < 2 * KS) {
          const int ns = s + 1, nks = ns >> 1, nn = ns & 1;
          const int nkb = nks >> 1, nsub = nks & 1;
          to80_ldsm4(fb[cur ^ 1], Wst + (size_t)nkb * (32 * 32) + to80_sw32_h(nn * 16 + nLd, nsub * 2 + k8Ld));
        }
        to80_mmaF16(acc[m],     xa[ks], fb[cur][0], fb[cur][1]);
        to80_mmaF16(acc[m + 1], xa[ks], fb[cur][2], fb[cur][3]);
      }
    } else {
#pragma unroll
      for (int kb64 = 0; kb64 < KB64; ++kb64) {
        if (kb64 >= kb64Lim) break;
        const half* blk0 = Wst + (size_t)(kb64 * 2) * (32 * 32);
        to80_ldsm4(fb[0], blk0 + to80_sw32_h(nLd, k8Ld));
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const int cur = s & 1;
          const int h   = s >> 2;
          const int sub = (s >> 1) & 1;
          const int ks  = kb64 * 4 + h * 2 + sub;
          const int m   = 2 * cur;
          if (s < 7) {
            const int ns = s + 1, nh = ns >> 2, nsub = (ns >> 1) & 1, nn = ns & 1;
            to80_ldsm4(fb[cur ^ 1], Wst + (size_t)(kb64 * 2 + nh) * (32 * 32) + to80_sw32_h(nn * 16 + nLd, nsub * 2 + k8Ld));
          }
          to80_mmaF16(acc[m],     xa[ks], fb[cur][0], fb[cur][1]);
          to80_mmaF16(acc[m + 1], xa[ks], fb[cur][2], fb[cur][3]);
        }
      }
    }

    if (pr0 != ~0u) to80_epilF16Row8<PT>(pair, (size_t)pr0 * C + colBase, acc, 0, gv0, pv0);
    if (pr1 != ~0u) to80_epilF16Row8<PT>(pair, (size_t)pr1 * C + colBase, acc, 1, gv1, pv1);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)Wp; (void)t2; (void)pair; (void)L; (void)Lp; (void)rm; (void)K;
#endif
}
#else
;
#endif

#ifndef LF_TRIOUT80_STANDALONE

// ============================================================================
// CaptureRelaxed RAII Scope & Lazy Weight Packers (0 B Extra VRAM Delta!)
// ============================================================================

struct PackCaptureScope {
  bool capturing = false;
  cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
  cudaStream_t execStream = nullptr;
  PackCaptureScope() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &st));
    capturing = (st != cudaStreamCaptureStatusNone);
    if (capturing) {
      CK(cudaThreadExchangeStreamCaptureMode(&saved));
#if LF_TRIOUT80_F16_EXT
      int dev;
      CK(cudaGetDevice(&dev));
      static LF_TLS std::map<int, cudaStream_t> sides;
      cudaStream_t& side = sides[dev];
#else
      static LF_TLS cudaStream_t side = nullptr;
#endif
      if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
      execStream = side;
    } else {
      execStream = STREAM;
    }
  }
  void finish() {
    if (capturing) {
      CK(cudaStreamSynchronize(execStream));
      CK(cudaThreadExchangeStreamCaptureMode(&saved));
      capturing = false;
    } else {
      pdlMarkPack();
    }
  }
  ~PackCaptureScope() {
    if (capturing) CK(cudaThreadExchangeStreamCaptureMode(&saved));
  }
  PackCaptureScope(const PackCaptureScope&) = delete;
  PackCaptureScope& operator=(const PackCaptureScope&) = delete;
};

inline bool eligibleI8Card() {
  return bf16Kernels() && ccOf() >= 80 && ccOf() < 89 && int8Asked();
}

inline bool eligibleF16Card() {
  return bf16Kernels() && ccOf() >= 80 && ccOf() < 89;
}

template <int C>
inline const unsigned char* packedI8(const half* Wout) {
  static LF_TLS std::map<const half*, unsigned char*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : made) CK(cudaFreeAsync(kv.second, STREAM));
      made.clear();
    });
    hooked = true;
  }
  auto it = made.find(Wout);
  if (it != made.end()) return it->second;
  PackCaptureScope scope;
  unsigned char* d = nullptr;
  CK(keptMalloc(&d, I8Cfg<C>::PACKED_BYTES));
  packI8K<C><<<C, C, 0, scope.execStream>>>(Wout, d);
  CK(cudaGetLastError());
  scope.finish();
  return made.emplace(Wout, d).first->second;
}

template <int C>
inline const half* packedF16(const half* Wout, bool ext = false, bool capturing = false) {
#if LF_TRIOUT80_F16_EXT
  static LF_TLS std::map<int, std::map<const half*, half*>> byDevice;
  int dev = 0;
  if (ext) {
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
  } else {
    CK(cudaGetDevice(&dev));
  }
  auto& made = byDevice[dev];
#else
  (void)ext; (void)capturing;
  static LF_TLS std::map<const half*, half*> made;
#endif
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
#if LF_TRIOUT80_F16_EXT
      int current = 0;
      const bool haveDev = (cudaGetDevice(&current) == cudaSuccess);
      if (!haveDev) (void)cudaGetLastError();
      for (auto& dkv : byDevice) {
        for (auto& kv : dkv.second) {
          if (haveDev && dkv.first == current) CK(cudaFreeAsync(kv.second, STREAM));
          else CK(cudaFree(kv.second));
        }
      }
      byDevice.clear();
#else
      for (auto& kv : made) CK(cudaFreeAsync(kv.second, STREAM));
      made.clear();
#endif
    });
    hooked = true;
  }
  auto it = made.find(Wout);
  if (it != made.end()) return it->second;
#if LF_TRIOUT80_F16_EXT
  if (ext) {
    // Decline cold packing during capture so a side stream never reads Wout
    // ahead of a captured Wh() materialization on STREAM.
    if (capturing) return nullptr;
    half* d = nullptr;
    const size_t elems = (size_t)C * C;
    cudaError_t e = keptMalloc(&d, elems * sizeof(half));
    if (e != cudaSuccess) {
      if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
      return nullptr;
    }
    packF16K<C><<<(unsigned)((elems + 255) / 256), 256, 0, STREAM>>>(Wout, d);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
      (void)cudaFreeAsync(d, STREAM);
      return nullptr;
    }
    pdlMarkPack();
    return made.emplace(Wout, d).first->second;
  }
#endif
  PackCaptureScope scope;
  half* d = nullptr;
  const size_t elems = (size_t)C * C;
  CK(keptMalloc(&d, elems * sizeof(half)));
  packF16K<C><<<(unsigned)((elems + 255) / 256), 256, 0, scope.execStream>>>(Wout, d);
  CK(cudaGetLastError());
  scope.finish();
  return made.emplace(Wout, d).first->second;
}

// ============================================================================
// Host Dispatchers (Explicit CUDA 12.8 Kernel Types — Zero Local Aliases!)
// ============================================================================

// A compact triangle has two different widths. Only the first products
// planes need contracting. The rest of the slab is constant zero before
// center norm but contributes through its scale, offset and output rows.
// cp.async supplies those zeros directly in shared memory.
template <int C>
inline void runCompact(const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout,
                       const half* t2, float* pair, int L, int Lp, int K, int products) {
  const size_t plane = (size_t)Lp * Lp;
  auto launch = [&](auto width) {
    constexpr int S = decltype(width)::value;
    if (int8Asked()) {
      const unsigned char* Wq = packedI8<C>(Wout);
      triOutI8K80<P16, C, true, 3, S><<<(unsigned)((plane + 127) / 128), 128, I8Cfg<S>::SMEM, STREAM>>>(
          prod, sc, of, Wq, t2, reinterpret_cast<P16*>(pair), L, Lp, {}, products);
    } else {
      const half* Wp = packedF16<C>(Wout);
      triOutF16K80<P16, C, 4, 2, true, 4, S><<<(unsigned)((plane + 63) / 64), 128, F16Cfg<S, 4, 2>::SMEM, STREAM>>>(
          prod, sc, of, Wp, t2, reinterpret_cast<P16*>(pair), L, Lp, {}, products);
    }
  };
  if (K == 64) launch(std::integral_constant<int, 64>{});
  else launch(std::integral_constant<int, 128>{});
}

template <int C, bool LIVE>
inline bool ensureI8Attr() {
  constexpr size_t bytes = I8Cfg<C>::SMEM;
#if LF_PAIR_FP16
  static LF_TLS bool attr = false;
  if (!attr) {
    if (capturingNow()) return false;
    smemAttrNamed((triOutI8K80<half, C, LIVE, I8Cfg<C>::MINB>), bytes, "triOutI8K80<half>");
    attr = true;
  }
#else
  static LF_TLS bool attr = false;
  if (!attr) {
    if (capturingNow()) return false;
    smemAttrNamed((triOutI8K80<__nv_bfloat16, C, LIVE, I8Cfg<C>::MINB>), bytes, "triOutI8K80<bf16>");
    attr = true;
  }
#endif
  return true;
}

template <int C, bool LIVE>
inline bool launchI8Pair16(const __nv_bfloat16* prod, const float* sc, const float* of,
                           const half* Wout, const half* t2, float* pair,
                           int L, int Lp, RectMap rm, int K, size_t plane) {
  if (!ensureI8Attr<C, LIVE>()) return false;
  const unsigned char* Wq = packedI8<C>(Wout);
  constexpr size_t bytes = I8Cfg<C>::SMEM;
  const unsigned gx = (unsigned)((plane + 127) / 128);
#if LF_PAIR_FP16
  triOutI8K80<half, C, LIVE, I8Cfg<C>::MINB><<<gx, 128, bytes, STREAM>>>(
      prod, sc, of, Wq, t2, reinterpret_cast<half*>(pair), L, Lp, rm, K);
#else
  triOutI8K80<__nv_bfloat16, C, LIVE, I8Cfg<C>::MINB><<<gx, 128, bytes, STREAM>>>(
      prod, sc, of, Wq, t2, reinterpret_cast<__nv_bfloat16*>(pair), L, Lp, rm, K);
#endif
  return true;
}

template <int C>
inline bool runI8(const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout,
                  const half* t2, float* pair, int L, int Lp, RectMap rm, int K, int prodLim = -1) {
#if LF_TRIOUT80_I8
  if (!PAIR16 || !eligibleI8Card()) return false;
  constexpr size_t bytes = I8Cfg<C>::SMEM;
  if (!fitsSmem(bytes)) return false;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  if (!prod || !t2 || !pair || plane == 0 || (plane & 7) != 0 || (stride & 7) != 0) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2 | (uintptr_t)pair) & 15) != 0) return false;
  static const int sms = [] {
    int dev = 0, v = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  if ((plane + 127) / 128 * 2 < (size_t)sms * (C <= 256 ? 3 : 1)) return false;
  if (K < C && K > 0 && (K % 64 == 0)) {
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
    const int kArg = (((LF_TRI_LIVE_PROD_SM80 && ccOf() == 80) || (LF_TRI_LIVE_PROD_SM86 && ccOf() == 86)) && prodLim >= 0 && prodLim < K) ? (K | ((prodLim + 1) << 16)) : K;
    return launchI8Pair16<C, true>(prod, sc, of, Wout, t2, pair, L, Lp, rm, kArg, plane);
#else
    (void)prodLim;
    return launchI8Pair16<C, true>(prod, sc, of, Wout, t2, pair, L, Lp, rm, K, plane);
#endif
  }
  (void)prodLim;
  return launchI8Pair16<C, false>(prod, sc, of, Wout, t2, pair, L, Lp, rm, C, plane);
#else
  (void)prod; (void)sc; (void)of; (void)Wout; (void)t2; (void)pair; (void)L; (void)Lp; (void)rm; (void)K; (void)prodLim;
  return false;
#endif
}

template <int C, int WARPS, int STAGES, bool LIVE>
inline bool ensureF16Attr() {
  constexpr size_t bytes = F16Cfg<C, WARPS, STAGES>::SMEM;
  if (PAIR16) {
#if LF_PAIR_FP16
    static LF_TLS bool attr16 = false;
    if (!attr16) {
      if (capturingNow()) return false;
      smemAttrNamed((triOutF16K80<half, C, WARPS, STAGES, LIVE, F16Cfg<C, WARPS, STAGES>::MINB>), bytes, "triOutF16K80<half>");
      attr16 = true;
    }
#else
    static LF_TLS bool attr16 = false;
    if (!attr16) {
      if (capturingNow()) return false;
      smemAttrNamed((triOutF16K80<__nv_bfloat16, C, WARPS, STAGES, LIVE, F16Cfg<C, WARPS, STAGES>::MINB>), bytes, "triOutF16K80<bf16>");
      attr16 = true;
    }
#endif
  } else {
    static LF_TLS bool attr32 = false;
    if (!attr32) {
      if (capturingNow()) return false;
      smemAttrNamed((triOutF16K80<float, C, WARPS, STAGES, LIVE, F16Cfg<C, WARPS, STAGES>::MINB>), bytes, "triOutF16K80<float>");
      attr32 = true;
    }
  }
  return true;
}

#if LF_TRIOUT80_F16_EXT
// ccOf(), smemLimit() and the original attribute flags assume a fixed device.
// Cache the opt-in path by actual ordinal and kernel (including PT and LIVE).
struct F16Device {
  int cc = 0, sms = 0, limit = 0;
  std::map<const void*, bool> ready;

  bool native(const void* kernel, size_t bytes, bool capturing) {
    auto it = ready.find(kernel);
    if (it != ready.end()) return it->second;
    if (capturing || cudaPeekAtLastError() != cudaSuccess) return false;
    cudaFuncAttributes a{};
    cudaError_t e = cudaFuncGetAttributes(&a, kernel);
    bool ok = e == cudaSuccess && a.binaryVersion == cc && a.ptxVersion >= cc &&
              a.numRegs > 4 && a.localSizeBytes == 0 && a.sharedSizeBytes + bytes <= (size_t)limit;
    if (ok && bytes > (size_t)a.maxDynamicSharedSizeBytes) {
      static std::mutex f16AttrMu;
      std::lock_guard<std::mutex> lock(f16AttrMu);
      e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
      ok = e == cudaSuccess;
    }
    if (e != cudaSuccess) {
      // Only drain a matching error from this probe. Leave other errors visible
      // and retry transient failures on the next clean eager call.
      if (e != cudaErrorInvalidDeviceFunction && e != cudaErrorNoKernelImageForDevice &&
          e != cudaErrorInvalidValue) return false;
      if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
    }
    return ready.emplace(kernel, ok).first->second;
  }
};

inline F16Device* f16Device(bool& capturing) {
  if (cudaPeekAtLastError() != cudaSuccess) return nullptr;
  int id;
  cudaStreamCaptureStatus status;
  if (cudaGetDevice(&id) != cudaSuccess || cudaStreamIsCapturing(STREAM, &status) != cudaSuccess ||
      status == cudaStreamCaptureStatusInvalidated) return nullptr;
  capturing = status != cudaStreamCaptureStatusNone;
  static thread_local std::map<int, F16Device> devices;
  auto it = devices.find(id);
  if (it != devices.end()) return &it->second;
  if (capturing) return nullptr;
  int major = 0, minor = 0;
  F16Device d;
  auto getAttr = [&](cudaDeviceAttr attr, int& out) -> bool {
    cudaError_t e = cudaDeviceGetAttribute(&out, attr, id);
    if (e == cudaSuccess) return true;
    if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
    return false;
  };
  if (!getAttr(cudaDevAttrComputeCapabilityMajor, major) ||
      !getAttr(cudaDevAttrComputeCapabilityMinor, minor) ||
      !getAttr(cudaDevAttrMultiProcessorCount, d.sms) ||
      !getAttr(cudaDevAttrMaxSharedMemoryPerBlockOptin, d.limit)) return nullptr;
  d.cc = major * 10 + minor;
  return &devices.emplace(id, d).first->second;
}

inline int runtimeExtMask() {
#if LF_TRIOUT80_F16_EXT && LF_TRIOUT80_F16_EXT_ENV && !defined(__CUDACC_RTC__)
  static const int mask = [] {
    const char* v = std::getenv("LF_TRIOUT80_F16_EXT");
    if (!v || !*v) return (int)LF_TRIOUT80_F16_EXT;
    const int parsed = std::atoi(v);
    return (parsed >= 0 && parsed <= 3) ? (parsed & (int)LF_TRIOUT80_F16_EXT) : 0;
  }();
  return mask;
#else
  return (int)LF_TRIOUT80_F16_EXT;
#endif
}

inline bool eligibleF16Ext(int cc, int C, int K, int sms = -1) {
  const int extMask = runtimeExtMask();
  if (!(((extMask & 1) && cc == 89) ||
        ((extMask & 2) && (cc == 120 || cc == 121)))) return false;
  if (cc == 120 || cc == 121) {
    int cardSms = sms;
    if (cardSms < 0) {
      bool cap = false;
      F16Device* d = f16Device(cap);
      if (!d) return false;
      cardSms = d->sms;
    }
#if LF_TRIOUT80_F16_EXT_AUTO
    if (!(cc == 120 && (cardSms == 188 || cardSms == 170) && (C == 384 || C == 512))) return false;
#else
    if (LF_TRIOUT80_F16_EXT_SM12_MIN_SMS > 0 && cardSms < LF_TRIOUT80_F16_EXT_SM12_MIN_SMS) return false;
#endif
  }
#if defined(LF_AF3_MAIN_TU)
  // triangleOutRun tries F16 *before* its FP8 dispatchers. Defer whenever
  // they may take this call, without probing either dispatcher in capture.
  if (PAIR16 && !proc().noFp8 && !proc().f32) {
#if LF_TRI_WIDE_ADA
    if (cc == 89 && lfmath::allowApprox()) return false;
#endif
#if LF_MXFP8_TRIOUT_SM12
    if (cc >= 120 && MXFP8_WIDE_MODEL && !(C == 256 && K == 256) &&
        (LF_MXFP8_TRIOUT_SM12 != 2 || lfmath::allowApprox())) return false;
#endif
  }
#endif
  return true;
}
#endif

template <int C, int WARPS, int STAGES, bool LIVE>
inline bool launchF16Typed(const __nv_bfloat16* prod, const float* sc, const float* of,
                           const half* Wout, const half* t2, float* pair,
                           int L, int Lp, RectMap rm, int K, size_t plane,
                           bool prepared = false, bool capturing = false) {
  if (!prepared && !ensureF16Attr<C, WARPS, STAGES, LIVE>()) return false;
  const half* Wp = packedF16<C>(Wout, prepared, capturing);
  if (!Wp) return false;
  constexpr int R = 16 * WARPS;
  constexpr size_t bytes = F16Cfg<C, WARPS, STAGES>::SMEM;
  const unsigned gx = (unsigned)((plane + R - 1) / R);
  if (PAIR16) {
#if LF_PAIR_FP16
    triOutF16K80<half, C, WARPS, STAGES, LIVE, F16Cfg<C, WARPS, STAGES>::MINB><<<gx, 32 * WARPS, bytes, STREAM>>>(
        prod, sc, of, Wp, t2, reinterpret_cast<half*>(pair), L, Lp, rm, K);
#else
    triOutF16K80<__nv_bfloat16, C, WARPS, STAGES, LIVE, F16Cfg<C, WARPS, STAGES>::MINB><<<gx, 32 * WARPS, bytes, STREAM>>>(
        prod, sc, of, Wp, t2, reinterpret_cast<__nv_bfloat16*>(pair), L, Lp, rm, K);
#endif
  } else {
    triOutF16K80<float, C, WARPS, STAGES, LIVE, F16Cfg<C, WARPS, STAGES>::MINB><<<gx, 32 * WARPS, bytes, STREAM>>>(
        prod, sc, of, Wp, t2, pair, L, Lp, rm, K);
  }
  return true;
}

template <int C>
inline bool runF16(const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout,
                   const half* t2, float* pair, int L, int Lp, RectMap rm, int K, int prodLim = -1) {
#if LF_TRIOUT80_F16
#if LF_TRIOUT80_F16_EXT
  const int extMask = runtimeExtMask();
  bool capturing = false;
  F16Device* device = extMask ? f16Device(capturing) : nullptr;
  const bool wantExt = device && (((extMask & 1) && device->cc == 89) ||
                                  ((extMask & 2) && (device->cc == 120 || device->cc == 121)));
  bool ext = false;
  if (wantExt) {
    ext = true;
    if (!eligibleF16Ext(device->cc, C, K, device->sms) || !sc || !of || !Wout ||
        (((uintptr_t)sc | (uintptr_t)of) & 7) || ((uintptr_t)Wout & 1) ||
        K <= 0 || K > C || (K & 63) || L <= 0 || L > 65535 || Lp <= 0 ||
        rm.T || rm.J < 0 || rm.i0 < 0 || rm.j0 < 0) return false;
  } else if (!eligibleF16Card()) return false;
#else
  if (!eligibleF16Card()) return false;
#endif
  const size_t plane = rm.J ? rm.size : (size_t)Lp * Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  if (!prod || !t2 || !pair || plane == 0 || (plane & 7) != 0 || (stride & 7) != 0) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2 | (uintptr_t)pair) & 15) != 0) return false;
  constexpr int WARPS = (C >= 448) ? 8 : 4;
#if LF_TRIOUT80_F16_EXT
  if (ext) {
    if (plane > 0xffffffffu || stride < plane || stride > SIZE_MAX / (C * sizeof(*prod)) ||
        (WARPS == 8 && (plane + 127) / 128 < (size_t)device->sms)) return false;
    auto launch = [&](auto stages, auto trim) {
      constexpr int S = decltype(stages)::value;
      constexpr bool live = decltype(trim)::value;
      constexpr size_t bytes = F16Cfg<C, WARPS, S>::SMEM;
      const void* kernel = PAIR16 ? (const void*)triOutF16K80<P16, C, WARPS, S, live>
                                  : (const void*)triOutF16K80<float, C, WARPS, S, live>;
      if (bytes > (size_t)device->limit || !device->native(kernel, bytes, capturing) ||
          !device->native((const void*)packF16K<C>, 0, capturing)) return false;
      return launchF16Typed<C, WARPS, S, live>(prod, sc, of, Wout, t2, pair, L, Lp, rm, K, plane, true, capturing);
    };
    auto choose = [&](auto stages) {
      return K < C ? launch(stages, std::true_type{}) : launch(stages, std::false_type{});
    };
    if constexpr (C == 512) {
      if (F16Cfg<512, 8, 3>::SMEM <= (size_t)device->limit &&
          choose(std::integral_constant<int, 3>{}))
        return true;
    }
    return choose(std::integral_constant<int, 2>{});
  }
#endif
  if constexpr (WARPS == 8) {
    static const int sms = [] {
      int dev = 0, v = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
      return v;
    }();
    // Preserve 64-row granularity for tiny pairs that would under-fill the GPU with 128-row CTAs.
    if ((plane + 127) / 128 < (size_t)sms) return false;
  }
  const bool live = (K < C && K > 0 && (K % 64 == 0));
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
  const int kArg = (live && ((LF_TRI_LIVE_PROD_SM80 && ccOf() == 80) || (LF_TRI_LIVE_PROD_SM86 && ccOf() == 86)) && prodLim >= 0 && prodLim < K) ? (K | ((prodLim + 1) << 16)) : K;
#else
  (void)prodLim;
  const int kArg = K;
#endif
  if constexpr (C == 512) {
    static const bool useSt3 = fitsSmem(F16Cfg<512, 8, 3>::SMEM);
    if (useSt3) {
      return live ? launchF16Typed<512, 8, 3, true>(prod, sc, of, Wout, t2, pair, L, Lp, rm, kArg, plane)
                  : launchF16Typed<512, 8, 3, false>(prod, sc, of, Wout, t2, pair, L, Lp, rm, C, plane);
    }
  }
  if (!fitsSmem(F16Cfg<C, WARPS, 2>::SMEM)) return false;
  return live ? launchF16Typed<C, WARPS, 2, true>(prod, sc, of, Wout, t2, pair, L, Lp, rm, kArg, plane)
              : launchF16Typed<C, WARPS, 2, false>(prod, sc, of, Wout, t2, pair, L, Lp, rm, C, plane);
#else
  (void)prod; (void)sc; (void)of; (void)Wout; (void)t2; (void)pair; (void)L; (void)Lp; (void)rm; (void)K; (void)prodLim;
  return false;
#endif
}

#endif  // LF_TRIOUT80_STANDALONE

}  // namespace triout80
