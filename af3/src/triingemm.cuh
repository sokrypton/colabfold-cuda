// The triangle multiplication's input side as a tiled GEMM (Ampere on): LN(pair) -> [projection | gate] and the
// gating linear, the gated, masked a and b written channel-major and the gating linear's raw output t2 - what
// triIn256K computes, with the opposite trade. triIn256K keeps a warp's 16 LN'd rows in registers as A fragments
// and streams the weights 16 columns a step, so each weight fragment it loads from shared memory feeds one warp's
// 16 rows (Nsight Compute at 384 channels: shared memory 70% busy, the tensor pipe ~50%, 172 registers, two blocks
// an SM). Here the LN'd rows are written once as f16 (lnPlaneK, the padded plane's rows) and a block of 4 warps
// computes a 128 x 128 tile from them, each warp 64 x 64 - 32 MMA chains and 4 MMAs for every ldmatrix - with A and
// B both streamed through a three-stage cp.async pipeline. The grid runs a row tile's column tiles side by side, so
// its A rows are read from L2 after the first.
//
// The weights are packed once (triInGemmWeights) into [NT][C][128] tiles: for the first C/32 tiles,
// [proj 32 | gate 32 | proj 32 | gate 32] - each warp's 64 columns are 32 projection columns and their gates, so
// the gating happens in registers - then C/128 tiles of the gating linear. A projection column 2ch is a's channel
// ch, 2ch + 1 b's (the [projection | gate] matrix's interleave, as triIn256K reads it).
#pragma once
#include "kshard.h"
#ifndef LF_SKIP_TRIIN_GEMM448_SM89
#define LF_SKIP_TRIIN_GEMM448_SM89 1
#endif
#include "fused256.cuh"
#include "liveplanes.cuh"
#if defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
#include "ddeproj89.h"
#if LF_DDE_PROJ_SM89
namespace ddeproj89 {
inline LF_TLS bool MODEL_ON = false;   // set at model load, never derived from job addresses
inline bool eligible(const std::string& pre, int n) {
  // At least two waves of two resident 128-row blocks per SM for a triangle.
  // Keep the parent path for explicit memory caps, staging and the refiner.
  return MODEL_ON && PAIR16 && n >= 256 && !MEM_BALLAST && !STAGES &&
         proc().fp8Asked && !proc().f32 && !lfmath::allowApprox() && fp8Tensor() && pre.compare(0, 6, "trunk.") == 0;
}
}  // namespace ddeproj89
#endif
#endif
#include "t2bytes16.h"
#ifndef LF_NO_WIDE90
#define LF_NO_WIDE90 0
#endif
#if LF_NO_WIDE90 != 0 && LF_NO_WIDE90 != 1
#error "LF_NO_WIDE90 must be 0 or 1"
#endif
#if !LF_NO_WIDE90
#include "tinw90.cuh"       // (Hopper: the wide pair's input on wgmma - a weight tile resident a block)
#else
// (tinw90.cuh's switches, read by the callers for pairs of 320 channels and more: off with its kernels)
#undef LF_TINW90_FP8_C512
#define LF_TINW90_FP8_C512 0
#undef LF_TINW90_F16_C512
#define LF_TINW90_F16_C512 0
#undef LF_TOUTW16_TIN16
#define LF_TOUTW16_TIN16 0
#undef LF_TRI16_LIVE_H90
#define LF_TRI16_LIVE_H90 0
#undef LF_MOL1_TMA_LIVE
#define LF_MOL1_TMA_LIVE 0
#ifndef LF_WIDE90_PRUNE_DEAD
#define LF_WIDE90_PRUNE_DEAD 1      // (ginw90.cuh reads it too)
#endif
namespace tinw90 {
[[noreturn]] inline void unexpectedWide90(const char* what, int C, int n) {
  fprintf(stderr, "wide90: unexpected %s launch (C=%d, n=%d) with LF_NO_WIDE90=1. Rebuild with --define=LF_NO_WIDE90=0\n",
          what, C, n);
  lfExit(1);
}
inline bool enabled() { return hopperKernels(); }
inline bool enabled16() { return hopperKernels(); }
inline bool canFuse512(const float*, const float*, const float*, void*, void*, half*, int, int, size_t, int) { return false; }
template <int C> inline uint8_t* plane(size_t) {
  if (hopperKernels()) unexpectedWide90("tinw90::plane", C, 0);
  return nullptr;
}
template <int C> inline void run16(const half*, const half*, const float*, void*, void*, half*, int n, int, bool = false,
                                   const __nv_bfloat16* = nullptr, const float* = nullptr, const float* = nullptr, int = C) {
  unexpectedWide90("tinw90::run16", C, n);
}
template <int C> inline bool run(const uint8_t*, const half*, const std::string&, const float*, void*, void*, half*,
                                 int n, int, size_t, bool, bool, const __nv_bfloat16* = nullptr,
                                 const float* = nullptr, const float* = nullptr, int = C, unsigned* = nullptr) {
  unexpectedWide90("tinw90::run", C, n);
}
}  // namespace tinw90
#endif

// GeForce Blackwell (sm_120 / sm_121): 2x-rate f16-accum m16n8k16 MMAs in tgMain for wide-pair GEMMs
// (C in {320, 384, 448, 512}, --approx only; --define=LF_TG_H16_SM12=0 restores base bit-exact).
#ifndef LF_TG_H16_SM12
#define LF_TG_H16_SM12 1      // (FoldBench, with the two of widegemm80.cuh: Mol-1 and OpenDDE pass)
#endif
// Extend #340/#355 wide FP16-accum GEMMs (C >= 320, --approx) to Ada (sm_89).
// Default-OFF pending sm_89 FoldBench (identical mma16816h kernels passed FoldBench on sm_120 in 5ca63bfc).
// Enable with --define=LF_WIDE_H16_SM89=1.
#ifndef LF_WIDE_H16_SM89
#define LF_WIDE_H16_SM89 0
#endif
#if LF_PAIR_FP16
#undef LF_WIDE_H16_SM89
#define LF_WIDE_H16_SM89 0      // (transUpGemm80K does not check its FP16 output there - CODEX)
#endif
// (kshard.h: the cards tgH16Acquire() refuses)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200 && __CUDA_ARCH__ != 1210 && !(LF_WIDE_H16_SM89 && __CUDA_ARCH__ == 890)
#define LF_NEVER_TG_H16 1
#else
#define LF_NEVER_TG_H16 0
#endif
#if LF_TG_H16_SM12 && defined(LF_AF3_MAIN_TU)
namespace f8a { inline unsigned* pvHaccAcquire(); }
#endif

#ifndef LF_DDE_LN_PAGE_SM89
#define LF_DDE_LN_PAGE_SM89 1
#endif
#if LF_DDE_LN_PAGE_SM89 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && !LF_WIDE_H16_SM89
#define LF_DDE_LN_PAGES 1
#else
#define LF_DDE_LN_PAGES 0
#endif

// LN of the padded plane's rows into f16 (a padding row is LN(0) = the offset, as triIn256K computes it);
// TR: read pair transposed (row (i, j) takes pair (j, i), for the incoming FP8/TN triangle contraction);
// 8/16-byte vectorised loads and stores for K % 4 == 0 (C 384/512 in bf16 or float: opendde lnPlaneK<384> 9.3 -> 7.7 ms,
// intellifold2 lnPlaneK<512> 43.7 -> 41.4 ms on 5CAJ)
// E8 (C a multiple of 128): the plane written e4m3 at x16, a byte an element - tinw90's operand, with no f16 plane between
#if LF_DDE_LN_PAGES
template <int C, class PT, bool TR, bool E8>
__device__ __forceinline__ void lnPlaneRows(const float* __restrict__ pair, half* __restrict__ out,
    int n, int np, const float* __restrict__ sc, const float* __restrict__ of, size_t base)
#else
template <int C, class PT, bool TR = false, bool E8 = false>
__global__ void __launch_bounds__(256, 6)
lnPlaneK(const float* __restrict__ pair, half* __restrict__ out, int n, int np, const float* __restrict__ sc,
         const float* __restrict__ of)
#endif
#if LF_OWN(1)
{
#if defined(LF_KSHARD)
  // At C=320/448, triInGemm's 16-bit path is called with tr=false and fuses PAIR16.
  // The remaining routes require PAIR16 and either fuse LN before tinw90::plane or
  // call widegemm80::launchLnPlane<448>. Keep the standalone comparison in dev/probes.
  if constexpr ((C == 320 || C == 448) && (E8 || TR || !std::is_same_v<PT, float>)) LF_TRAP
#endif
  constexpr int K = C / 32;
  size_t q = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5), pp = (size_t)np * np;
  int lane = threadIdx.x & 31;
#if LF_DDE_LN_PAGES
  // Read the original pair coordinates and write page-local row q.
  if (base + q >= pp) return;
  unsigned u = (unsigned)(base + q), i = u / (unsigned)np, j = u - i * (unsigned)np;
#else
  if (q >= pp) return;
  unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
#endif
  bool real = i < (unsigned)n && j < (unsigned)n;
  size_t pr = TR ? ((size_t)j * n + i) : ((size_t)i * n + j);
  if constexpr (K % 4 == 0) {
    constexpr int VEC = (!std::is_same_v<PT, float> && K % 8 == 0) ? 8 : 4, KK = K / VEC;
    using InVT = std::conditional_t<std::is_same_v<PT, float>, float4, std::conditional_t<VEC == 8, uint4, uint2>>;
    using OutVT = std::conditional_t<VEC == 8, uint4, uint2>;
    float v[K], s = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        InVT w = *reinterpret_cast<const InVT*>(xp + (lane + 32 * kk) * VEC);
        if constexpr (std::is_same_v<PT, float>) {
          v[kk * 4 + 0] = w.x; v[kk * 4 + 1] = w.y; v[kk * 4 + 2] = w.z; v[kk * 4 + 3] = w.w;
          s += w.x + w.y + w.z + w.w;
        } else {
          const PT* h = reinterpret_cast<const PT*>(&w);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e) {
            float2 f = ld2f(h + 2 * e);
            v[kk * VEC + 2 * e] = f.x; v[kk * VEC + 2 * e + 1] = f.y;
            s += f.x + f.y;
          }
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < K; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, qd = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) { float d = v[k] - mean; qd += d * d; }
    for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
    float inv = rsqrtf(qd / C + 1e-5f);
    half* yp = out + q * C;
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      int ch = (lane + 32 * kk) * VEC;
      OutVT o4; half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
      for (int e = 0; e < VEC / 4; ++e) {
        float4 sc4 = __ldg(reinterpret_cast<const float4*>(sc + ch + 4 * e));
        float4 of4 = __ldg(reinterpret_cast<const float4*>(of + ch + 4 * e));
        int b = kk * VEC + 4 * e;
        if constexpr (E8) {
          const __nv_fp8x2_e4m3 q0(make_float2(((v[b] - mean) * inv * sc4.x + of4.x) * 16.f, ((v[b + 1] - mean) * inv * sc4.y + of4.y) * 16.f));
          const __nv_fp8x2_e4m3 q1(make_float2(((v[b + 2] - mean) * inv * sc4.z + of4.z) * 16.f, ((v[b + 3] - mean) * inv * sc4.w + of4.w) * 16.f));
          reinterpret_cast<uint32_t*>(&o4)[e] = (uint32_t)(*reinterpret_cast<const uint16_t*>(&q0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&q1)) << 16);
        } else {
        oh[2 * e]     = __floats2half2_rn((v[b] - mean) * inv * sc4.x + of4.x, (v[b + 1] - mean) * inv * sc4.y + of4.y);
        oh[2 * e + 1] = __floats2half2_rn((v[b + 2] - mean) * inv * sc4.z + of4.z, (v[b + 3] - mean) * inv * sc4.w + of4.w);
        }
      }
      if constexpr (E8) {
        if constexpr (VEC == 8) *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + q * C + ch) = make_uint2(reinterpret_cast<uint32_t*>(&o4)[0], reinterpret_cast<uint32_t*>(&o4)[1]);
        else *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + q * C + ch) = reinterpret_cast<uint32_t*>(&o4)[0];
      } else
      *reinterpret_cast<OutVT*>(yp + ch) = o4;
    }
    return;
  }
  if constexpr (K % 2 == 0 && !std::is_same_v<PT, float>) {
    constexpr int KK = K / 2;
    float v[K], s = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const uint32_t u2 = __ldg(reinterpret_cast<const uint32_t*>(xp + (lane + 32 * kk) * 2));
        const float2 f = ld2f(reinterpret_cast<const PT*>(&u2));
        v[kk * 2 + 0] = f.x; v[kk * 2 + 1] = f.y;
        s += f.x + f.y;
      }
    } else {
#pragma unroll
      for (int k = 0; k < K; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, qd = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) { float d = v[k] - mean; qd += d * d; }
    for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
    float inv = rsqrtf(qd / C + 1e-5f);
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      const int ch = (lane + 32 * kk) * 2;
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(sc + ch));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(of + ch));
      const float y0 = (v[kk * 2 + 0] - mean) * inv * sc2.x + of2.x;
      const float y1 = (v[kk * 2 + 1] - mean) * inv * sc2.y + of2.y;
      if constexpr (E8) {
        const __nv_fp8x2_e4m3 q0(make_float2(y0 * 16.f, y1 * 16.f));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(out) + q * C + ch) = *reinterpret_cast<const uint16_t*>(&q0);
      } else {
        *reinterpret_cast<half2*>(out + q * C + ch) = __floats2half2_rn(y0, y1);
      }
    }
    return;
  }
  float v[K], s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { v[k] = real ? pairLd<PT>(pair, pr * C + lane + 32 * k) : 0.f; s += v[k]; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, qd = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { float d = v[k] - mean; qd += d * d; }
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
  float inv = rsqrtf(qd / C + 1e-5f);
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const float y = (v[k] - mean) * inv * sc[lane + 32 * k] + of[lane + 32 * k];
    if constexpr (E8) {
      const __nv_fp8_e4m3 q8(y * 16.f);
      reinterpret_cast<uint8_t*>(out)[q * C + lane + 32 * k] = *reinterpret_cast<const uint8_t*>(&q8);
    } else {
      out[q * C + lane + 32 * k] = __float2half(y);
    }
  }
}
#else
;
#endif
#if LF_DDE_LN_PAGES
template <int C, class PT, bool TR = false, bool E8 = false>
__global__ void __launch_bounds__(256, 6)
lnPlaneK(const float* __restrict__ pair, half* __restrict__ out, int n, int np, const float* __restrict__ sc,
         const float* __restrict__ of)
#if LF_OWN(1)
{ lnPlaneRows<C, PT, TR, E8>(pair, out, n, np, sc, of, 0); }
#else
;
#endif
template <bool TR>
__global__ void __launch_bounds__(256, 6) lnPlanePageK(const float* __restrict__ pair, half* __restrict__ out,
    int n, int np, const float* __restrict__ sc, const float* __restrict__ of, size_t base)
#if LF_OWN(1)
{
  if constexpr (LF_NEVER_ONLY_89) LF_TRAP     // (triInGemm(): ccOf() == 89 && fp8Tensor())
  else lnPlaneRows<384, __nv_bfloat16, TR, false>(pair, out, n, np, sc, of, base);
}
#else
;
#endif
// Only these two forms are outside the generated list. Emit them once even when the part is split.
#if LF_OWN(1) && LF_KSHARD_EXPLICIT && LF_KSHARD_HALF1
template __global__ void lnPlanePageK<false>(const float*, half*, int, int, const float*, const float*, size_t);
template __global__ void lnPlanePageK<true>(const float*, half*, int, int, const float*, const float*, size_t);
#endif
#endif

#include "tri_helpers.cuh"
#if LF_TG_H16_SM12
__device__ __forceinline__ void tgMma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}
// Separate H16 main loop (identical pipeline to tgMain) so HACC=false, af2, and rfd4p keep zero SASS drift.
template <int C>
__device__ __forceinline__ void tgMainH16(const half* __restrict__ X, const half* __restrict__ Wt, size_t row0, size_t pp,
                                          unsigned char* smem, uint32_t (&accH)[4][8][2], size_t rs = C, size_t ks = 32,
                                          unsigned rowWrap = 0, unsigned gridN = 0, unsigned gridNp = 0) {
  constexpr int KC = C / 32;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return (half*)(smem + s * TG_STAGE); };
  auto Bs = [&](int s) { return As(s) + 128 * 32; };
  const int tid = threadIdx.x, l4 = lane >> 4, ar = wm * 64 + (lane & 15), kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int aBase = ar * 32 + ((l4 ^ ((ar >> 1) & 3)) << 3);
  const int bBase = kl * 128 + wn * 64 + ((l4 ^ (lane & 7)) << 3);
  const int dA = tgA(tid >> 2, (tid & 3) * 8), dB = tgB(tid >> 4, (tid & 15) * 8);
  const half* sA[4]; bool okA[4];
  const GridRow0 g0 = gridNp ? gridRow0(row0, gridNp) : GridRow0{0, 0};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    size_t q = row0 + (tid >> 2) + 32 * i;
    okA[i] = q < pp;
    size_t qr = 0;
    if (okA[i]) {
      if (gridNp) { okA[i] = gridPair(g0, (unsigned)(q - row0), gridN, gridNp, qr); if (!okA[i]) qr = 0; }
      else if (rowWrap) { unsigned u = (unsigned)q, iq = u / rowWrap; qr = (size_t)iq * 32 * rowWrap + (u - iq * rowWrap); }
      else qr = q;
    }
    sA[i] = X + qr * rs + (tid & 3) * 8;
  }
  const half* sB = Wt + (size_t)(tid >> 4) * 128 + (tid & 15) * 8;
  auto issue = [&](int kc) {
    if (kc < KC) {
      half *A = As(kc % TG_STAGES), *B = Bs(kc % TG_STAGES);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(A + dA + i * 1024, sA[i] + kc * ks, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(B + dB + i * 1024, sB + (size_t)kc * 4096 + i * 1024, true);
    }
    cpCommit();
  };
#pragma unroll
  for (int s0 = 0; s0 < TG_STAGES - 1; ++s0) issue(s0);
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int kc, int ks) {
    const half *A = As(kc % TG_STAGES), *B = Bs(kc % TG_STAGES);
    const half* a0 = A + (aBase ^ (ks * 16));
    const half* b0 = B + ks * 2048;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm4(af[buf][mi], a0 + mi * 512);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) ldsm4t(bf[buf][nj], b0 + (bBase ^ (nj * 16)));
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        tgMma16816h(accH[mi][2 * nj], af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        tgMma16816h(accH[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  cpWait<TG_STAGES - 2>();
  __syncthreads();
  issue(TG_STAGES - 1);
  load(0, 0, 0);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc, 1);
    mmas(0);
    if (kc + 1 < KC) {
      cpWait<TG_STAGES - 2>();
      __syncthreads();
      issue(kc + TG_STAGES);
      load(0, kc + 1, 0);
    }
    mmas(1);
  }
  cpWait<0>();
}
__device__ __forceinline__ void tgReportH16Ovf(const uint32_t (&accH)[4][8][2], int lane, unsigned* pvOvf) {
  uint32_t ovf = 0u;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t u0 = accH[mi][j][0], u1 = accH[mi][j][1];
      ovf |= ((u0 & 0x7C00u) == 0x7C00u) | ((u0 & 0x7C000000u) == 0x7C000000u) |
             ((u1 & 0x7C00u) == 0x7C00u) | ((u1 & 0x7C000000u) == 0x7C000000u);
    }
  if (__any_sync(0xFFFFFFFFu, ovf != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
}
#if defined(LF_AF3_MAIN_TU)
template <auto Fn>
inline bool tgH16KernReady() {
  static LF_TLS int ready = -1;
  if (ready < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, Fn) != cudaSuccess) { cudaGetLastError(); ready = 0; }
    else ready = (a.ptxVersion >= 120 || (LF_WIDE_H16_SM89 && a.ptxVersion == 89)) ? 1 : 0;      // (the code that holds these bodies: LF_NEVER_TG_H16)
  }
  return ready == 1;
}
template <auto Fn>
inline unsigned* tgH16Acquire() {
  if ((ccOf() != 120 && ccOf() != 121 && !(LF_WIDE_H16_SM89 && ccOf() == 89)) || !lfmath::allowApprox() || !haccAllowed() || !tgH16KernReady<Fn>()) return nullptr;
  return f8a::pvHaccAcquire();
}
#endif
#endif
#if LF_DDE_LN_PAGES
template <int C, class TA, bool TR, bool HACC>
__device__ __forceinline__ void triInGemmRows(const half* __restrict__ X, const float* __restrict__ pair,
    const float* __restrict__ mask, const half* __restrict__ Wg, TA* __restrict__ a, TA* __restrict__ b,
    half* __restrict__ t2, int n, int np, size_t cs, int liveAb, unsigned* pvOvf, size_t base)
#else
template <int C, class TA, bool TR = false, bool HACC = false>
__global__ void __launch_bounds__(128) triInGemmK(const half* __restrict__ X, const float* __restrict__ pair,
    const float* __restrict__ mask, const half* __restrict__ Wg, TA* __restrict__ a, TA* __restrict__ b,
    half* __restrict__ t2, int n, int np, size_t cs, int liveAb = C / 32, unsigned* pvOvf = nullptr)
#endif
#if LF_OWN(2)
{
  if constexpr ((HACC && LF_NEVER_TG_H16) ||                    // (tgH16Acquire())
                (C == 448 && LF_NEVER_80UP_BUT_90) ||           // (triInGemm(): wide448 is widegemm80::eligibleCard(); wide90 returns via tinw90)
                (sizeof(TA) == 1 && LF_NEVER_FP8_TENSOR)) LF_TRAP  // (pairtrack.cuh f8: fp8Tensor() off Hopper; tinw90::plane() takes 384/512 on sm_90a)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  if constexpr (sizeof(TA) == 1) return;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  if constexpr (HACC) return;
#endif
  constexpr int KC = C / 32, NAB = C / 32, LDT = sizeof(TA) == 1 ? 80 : 72;
  const int ntLive = liveAb + (C + 127) / 128;
  extern __shared__ __align__(16) unsigned char smem[];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  int wm = warp & 1, wn = warp >> 1;
  const int ti = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % ntLive);   // the column tile (fastest: a row tile's run together)
  const int t = ti < liveAb ? ti : NAB + (ti - liveAb);
#if LF_DDE_LN_PAGES
  const size_t pp = (size_t)np * np, row0 = base + (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / ntLive)) * 128;
#else
  const size_t pp = (size_t)np * np, row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / ntLive)) * 128;
#endif
  const half* Wt = Wg + (size_t)t * C * 128;
  // the thread's eight rows' masks, read before the main loop (issued under the pipeline's fill)
  float msk[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t q = row0 + wm * 64 + mi * 16 + g + h * 8;
      float v = 0.f;
      if (t < NAB && q < pp) {
        unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
        if (i < (unsigned)n && j < (unsigned)n) v = mask ? mask[TR ? ((size_t)j * n + i) : ((size_t)i * n + j)] : 1.f;
      }
      msk[mi][h] = v;
    }
  using AccT = std::conditional_t<HACC, uint32_t, float>;
  AccT acc[4][8][HACC ? 2 : 4] = {};
  if constexpr (HACC) {
#if LF_TG_H16_SM12
    tgMainH16<C>(X, Wt, row0, pp, smem, acc);
    tgReportH16Ovf(acc, lane, pvOvf);
#else
    (void)pvOvf;
#endif
  } else {
    (void)pvOvf;
#if LF_DDE_LN_PAGES
    tgMain<C>(X, Wt, row0 - base, pp - base, smem, acc);
#else
    tgMain<C>(X, Wt, row0, pp, smem, acc);
#endif
  }
  __syncthreads();                      // the stages are free: the epilogue's staging takes them
  if (t < NAB) {
    // a and b: projection n8 tiles 0..3 against their gates 4..7, staged channel-major for 8/16-byte row stores
    TA* Ta = (TA*)smem + warp * 2 * 16 * LDT;
    TA* Tb = Ta + 16 * LDT;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g;
      const float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float p0, p1, p2, p3, q0, q1, q2, q3;
        if constexpr (HACC) {
          const float2 fp0 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j][0]));
          const float2 fp1 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j][1]));
          const float2 fq0 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j + 4][0]));
          const float2 fq1 = __half22float2(*reinterpret_cast<const half2*>(&acc[mi][j + 4][1]));
          p0 = fp0.x; p1 = fp0.y; p2 = fp1.x; p3 = fp1.y;
          q0 = fq0.x; q1 = fq0.y; q2 = fq1.x; q3 = fq1.y;
        } else {
          const float* p = acc[mi][j]; const float* q = acc[mi][j + 4];
          p0 = p[0]; p1 = p[1]; p2 = p[2]; p3 = p[3];
          q0 = q[0]; q1 = q[1]; q2 = q[2]; q3 = q[3];
        }
        Ta[chl * LDT + r0] = TA(p0 * sigmH(q0) * m0);
        Tb[chl * LDT + r0] = TA(p1 * sigmH(q1) * m0);
        Ta[chl * LDT + r0 + 8] = TA(p2 * sigmH(q2) * m1);
        Tb[chl * LDT + r0 + 8] = TA(p3 * sigmH(q3) * m1);
      }
    }
    __syncwarp();
    if constexpr (sizeof(TA) == 1) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int idx = lane + 32 * i, chl = idx >> 2, r16 = (idx & 3) * 16;
        size_t q = row0 + wm * 64 + r16;
        if (q < cs) {
          size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r16);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r16);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int idx = lane + 32 * i, chl = idx >> 3, r8 = (idx & 7) * 8;
        size_t q = row0 + wm * 64 + r8;
        if (q < cs) {
          size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r8);
        }
      }
    }
  } else {
#if LF_WIDEGEMM80
    const int cBase = (t - NAB) * 128 + wn * 64;
    if (cBase >= C) return;
    constexpr int LDO = 72;  // 64 halves + 8 pad -> 4 warps * 16 * 72 * 2 = 9,216 B << 48 KB
    half* Os = reinterpret_cast<half*>(smem) + (size_t)warp * 16 * LDO;
    const int c8 = (lane & 7) * 8, rL = lane >> 3;
    auto t2At = [&](size_t q) -> size_t {
      if constexpr (!TR) return q;
      unsigned u = (unsigned)q, iq = u / (unsigned)np;
      return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
    };
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = j * 8 + tig * 2;
        if constexpr (HACC) {
          *reinterpret_cast<uint32_t*>(Os + g * LDO + col)       = acc[mi][j][0];
          *reinterpret_cast<uint32_t*>(Os + (g + 8) * LDO + col) = acc[mi][j][1];
        } else {
          *reinterpret_cast<half2*>(Os + g * LDO + col)       = __floats2half2_rn(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<half2*>(Os + (g + 8) * LDO + col) = __floats2half2_rn(acc[mi][j][2], acc[mi][j][3]);
        }
      }
      __syncwarp();
      if (cBase + c8 < C) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int rr = k * 4 + rL;
          const size_t q = row0 + (size_t)(wm * 64 + mi * 16 + rr);
          if (q < pp)
            *reinterpret_cast<uint4*>(t2 + t2At(q) * (size_t)C + cBase + c8) = *reinterpret_cast<const uint4*>(Os + rr * LDO + c8);
        }
      }
      if (mi < 3) __syncwarp();
    }
#else
    auto t2At = [&](size_t q) -> size_t {
      if constexpr (!TR) return q;
      unsigned u = (unsigned)q, iq = u / (unsigned)np;
      return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
    };
    int c0 = (t - NAB) * 128 + wn * 64 + 2 * tig;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      size_t q0 = row0 + wm * 64 + mi * 16 + g, q1 = q0 + 8;
      size_t r0 = t2At(q0), r1 = t2At(q1);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (c0 + j * 8 >= C) continue;      // (a width not a multiple of 128 - Mol-1's 448 and 320: the last tile's padding)
        if constexpr (HACC) {
          if (q0 < pp) *reinterpret_cast<uint32_t*>(t2 + r0 * C + c0 + j * 8) = acc[mi][j][0];
          if (q1 < pp) *reinterpret_cast<uint32_t*>(t2 + r1 * C + c0 + j * 8) = acc[mi][j][1];
        } else {
          if (q0 < pp) *reinterpret_cast<half2*>(t2 + r0 * C + c0 + j * 8) = __floats2half2_rn(acc[mi][j][0], acc[mi][j][1]);
          if (q1 < pp) *reinterpret_cast<half2*>(t2 + r1 * C + c0 + j * 8) = __floats2half2_rn(acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
#endif
  }
}
#else
;
#endif
#if LF_DDE_LN_PAGES
template <int C, class TA, bool TR = false, bool HACC = false>
__global__ void __launch_bounds__(128) triInGemmK(const half* __restrict__ X, const float* __restrict__ pair,
    const float* __restrict__ mask, const half* __restrict__ Wg, TA* __restrict__ a, TA* __restrict__ b,
    half* __restrict__ t2, int n, int np, size_t cs, int liveAb = C / 32, unsigned* pvOvf = nullptr)
#if LF_OWN(2)
{ triInGemmRows<C, TA, TR, HACC>(X, pair, mask, Wg, a, b, t2, n, np, cs, liveAb, pvOvf, 0); }
#else
;
#endif
template <bool TR>
__global__ void __launch_bounds__(128) triInGemmPageK(const half* __restrict__ X, const float* __restrict__ pair,
    const float* __restrict__ mask, const half* __restrict__ Wg, __nv_fp8_e4m3* __restrict__ a,
    __nv_fp8_e4m3* __restrict__ b, half* __restrict__ t2, int n, int np, size_t cs, int liveAb, size_t base)
#if LF_OWN(2)
{
  if constexpr (LF_NEVER_ONLY_89) LF_TRAP     // (triInGemm(): ccOf() == 89 && fp8Tensor())
  else triInGemmRows<384, __nv_fp8_e4m3, TR, false>(X, pair, mask, Wg, a, b, t2, n, np, cs, liveAb, nullptr, base);
}
#else
;
#endif
// Only these two forms are outside the generated list. Emit them once even when the part is split.
#if LF_OWN(2) && LF_KSHARD_EXPLICIT && LF_KSHARD_HALF1
template __global__ void triInGemmPageK<false>(const half*, const float*, const float*, const half*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, half*, int, int, size_t, int, size_t);
template __global__ void triInGemmPageK<true>(const half*, const float*, const float*, const half*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, half*, int, int, size_t, int, size_t);
#endif
#endif

#include "widegemm80.cuh"

// [NT][C][128] tiles from the [C][2C] projection and gate matrices and the [C][C] gating linear (see above)
__global__ void triInGemmPackK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wgl,
                               int C, half* __restrict__ out, bool direct)
#if LF_OWN(0)
{
  size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int NAB = C / 32, NT = NAB + (C + 127) / 128;
  if (e >= (size_t)NT * C * 128) return;
  int cl = (int)(e % 128); size_t rest = e / 128; int k = (int)(rest % C), t = (int)(rest / C);
  // Hopper TMA reads K contiguously. Rearrange the final gate so
  // each lane can store eight consecutive halves in a single vector.
  size_t dst = e;
  if (direct) {
    dst = ((size_t)t * 128 + cl) * C + k;
    if (t >= NAB) cl = (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
  }
  half v;
  if (t < NAB) {
    int seg = cl >> 5, i = cl & 31;
    int p = t * 64 + (seg >> 1) * 32 + i;                         // the projection column (seg 0, 2) or its gate's (1, 3)
    v = (seg & 1 ? Wgate : Wp)[(size_t)k * 2 * C + p];
  } else {
    const int col = (t - NAB) * 128 + cl;
    v = col < C ? Wgl[(size_t)k * C + col] : __float2half(0.f);
  }
  out[dst] = v;
}
#else
;
#endif
inline const half* triInGemmWeights(const std::string& pre, int C, bool direct = false, bool okAlloc = true) {
  // (a derived weight: forgotten with the others - see Wbf in common.cuh for what a kept one cost)
  static LF_TLS std::map<std::string, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, p] : cache) CK(cudaFreeAsync(p, STREAM)); cache.clear(); }); hooked = true; }
  const auto key = direct ? pre + ".tin16" : pre;
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (!okAlloc) return nullptr;
  size_t nel = (size_t)(C / 32 + (C + 127) / 128) * C * 128;
  half* w = poolAllocT<half>(nel);
  triInGemmPackK<<<blocks(nel), 256, 0, STREAM>>>(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, w, direct);
  return cache[key] = w;
}
template <int C, class TA, bool MAY_TR = true>
inline bool triInGemm(const float* pair, const float* mask, const float* sc, const float* of, const std::string& pre, TA* a, TA* b,
                      half* t2, int n, int np, size_t cs, bool tr = false, int products = 0, int inputPlanes = 0) {
  if constexpr (!(C == 320 || C == 384 || C == 448 || C == 512)) {
    return false;
  } else {
  // (from 384 channels: at 256 the LN pass it needs costs more than the GEMM saves - protenix2's trunk 713 -> 719 ms,
  // where OpenDDE's goes 1453 -> 1422 and IntelliFold-2's 2309 -> 2261; on FP8 tensor-core cards (sm_89, sm_120),
  // TA = __nv_fp8_e4m3 writes 1-byte e4m3 operands with 16-byte uint4 stores and tr = !outgoing so C = 384/512 take
  // fp8GemmTN: 12.3 ms vs 21.9 ms/pass on OpenDDE and 12.7 ms vs 21.8 ms/pass on IntelliFold-2 on RTX PRO 6000)
  constexpr size_t smem = triInGemmSmem();
  if (!fitsSmem(smem)) return false;
#if LF_TINW90_F16_C512
  if constexpr ((C == 320 || C == 384 || C == 448 || C == 512) && std::is_same_v<TA, __nv_bfloat16>) {
#else
  if constexpr ((C == 320 || C == 384 || C == 448) && std::is_same_v<TA, __nv_bfloat16>) {
#endif
    if (tinw90::enabled16() && np % 8 == 0 && cs == (size_t)np * np && n >= h90TriMin()
#if LF_TINW90_F16_C512
        && (C != 512 || (((uintptr_t)a | (uintptr_t)b | (uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)sc | (uintptr_t)of) & 15) == 0)
#endif
    ) {
      const half* w = triInGemmWeights(pre, C, true);
      static const int lnMode = 2;
      const bool fuseLn = PAIR16 && (lnMode == 1 || (lnMode == 2 && !tr));
      if (fuseLn) {
        tinw90::run16<C>(nullptr, w, mask, a, b, t2, n, np, tr, reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, inputPlanes ? inputPlanes : live::planes(pre, C));
        return true;
      }
      half* x = scratch<half>("tri.lnplane", cs * C);
      if (tr) { WITH_PAIR_T(lnPlaneK<C, PT, true><<<(unsigned)(cs / 8), 256, 0, STREAM>>>(pair, x, n, np, sc, of)); }
      else    { WITH_PAIR_T(lnPlaneK<C, PT, false><<<(unsigned)(cs / 8), 256, 0, STREAM>>>(pair, x, n, np, sc, of)); }
      tinw90::run16<C>(x, w, mask, a, b, t2, n, np, tr, nullptr, nullptr, nullptr, inputPlanes ? inputPlanes : live::planes(pre, C));
      return true;
    }
  }
  // (whole 128-column tiles of the gating linear: a width that is not a multiple of 128 - Mol-1's 448 - takes triIn256K,
  // but on a Hopper card in 8-bit, whose tinw90 takes 320 and 448 of a bf16 pair below)
  const bool wide90 = (C == 320 || C == 448) && PAIR16 && tinw90::enabled();
#if LF_WIDEGEMM80
  const bool skip448Sm89 = LF_SKIP_TRIIN_GEMM448_SM89 && ccOf() == 89 && sizeof(TA) == 1 &&
                           !(LF_TG_H16_SM12 && LF_WIDE_H16_SM89 && lfmath::allowApprox() && haccAllowed());
  const bool wide448 = (!skip448Sm89 && C == 448) && PAIR16 && widegemm80::eligibleCard();
  if (!wide90 && !wide448 && (C < 384 || C % 128 != 0)) return false;
#else
  if (!wide90 && (C < 384 || C % 128 != 0)) return false;
#endif
  const half* Wg = triInGemmWeights(pre, C);
  size_t pp = (size_t)np * np, rowTiles = (pp + 127) / 128;
  const int K = products ? ((products + 31) & ~31) : live::planes(pre, C);
  const int liveAb = (K > 0 && K < C && K % 32 == 0) ? (K / 32) : (C / 32);
  const int ntLive = liveAb + (C + 127) / 128;
#if defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && LF_DDE_PROJ_SM89
  if constexpr (C == ddeproj89::C && std::is_same_v<TA, __nv_fp8_e4m3>) {
    if (!products && t2 && a && b && np >= n && np % 16 == 0 && cs == pp && pp <= INT_MAX &&
        K > 0 && K <= C && K == 32 * liveAb && ddeproj89::eligible(pre, n)) {
      // Retain the original slot request, even during graph sizing. Removing it
      // changes the refiner's memory budget, chunking and GEMM reduction order.
      half* work = scratch<half>("tri.lnplane", pp * C);
      CK(ddeproj89::triangle(pair, sc, of, Wg, work, n, np, K, tr, mask, a, b, t2, STREAM));
      return true;
    }
  }
#endif
#if LF_DDE_LN_PAGES
  if constexpr (C == 384 && MAY_TR && std::is_same_v<TA, __nv_fp8_e4m3>) {
    constexpr size_t page = 142 * 128;
    if (PAIR16 && ccOf() == 89 && fp8Tensor() && gemm16Sms() == 142 && pp >= 2 * page &&
        cs == pp && pp <= INT_MAX && np >= n && !(np & 15) && t2 && a && b) {
      half* X = scratch<half>("tri.lnplane", pp * C);  // the stock launch's scratch request: same name, same size
      auto runPages = [&](auto dir) {
        constexpr bool TR = decltype(dir)::value;
        static LF_TLS bool attr = false;
        if (!attr) { smemAttr((triInGemmPageK<TR>), (int)smem); attr = true; }
        // Every full page has 142 tiles. Fold a last half-page into its predecessor.
        for (size_t q = 0; q < pp;) {
          const size_t r = pp - q < page + page / 2 ? pp - q : page;
          lnPlanePageK<TR><<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, sc, of, q);
          const dim3 pg((unsigned)ntLive, (unsigned)((r + 127) / 128));
          triInGemmPageK<TR><<<pg, 128, smem, STREAM>>>(X, pair, mask, Wg, a, b, t2, n, np, cs, liveAb, q);
          q += r;
        }
      };
      if (tr) { runPages(std::true_type{}); }
      else { runPages(std::false_type{}); }
      return true;
    }
  }
#endif
  dim3 grid = rowTiles <= 65535 ? dim3((unsigned)ntLive, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * ntLive), 1);
  if (tr) {
    if constexpr (!MAY_TR) {
      fprintf(stderr, "triInGemm: unexpected tr=true\n"); lfExit(1);
    } else {
    if constexpr (C == 320 || C == 384 || C == 448 || C == 512) {
      static const int ln8Mode = -1;
      static const bool fp8_256 = true;
#if LF_TINW90_FP8_C512
      const bool fuse8_512 = C == 512 && PAIR16 && sizeof(TA) == 1 &&
          tinw90::canFuse512(pair, sc, of, a, b, t2, n, np, cs, K);
      if (PAIR16 && tinw90::enabled() && (ln8Mode == 1 || (ln8Mode < 0 && (C == 320 || C == 448 || (fp8_256 && (C == 384 || fuse8_512) && sizeof(TA) == 1))))) {
#else
      if (PAIR16 && tinw90::enabled() && (ln8Mode == 1 || (ln8Mode < 0 && (C == 320 || C == 448 || (fp8_256 && C == 384 && sizeof(TA) == 1))))) {
#endif
#if LF_WIDE90_PRUNE_DEAD
        if (tinw90::run<C>(nullptr, Wg, pre, mask, a, b, t2, n, np, cs, true, sizeof(TA) == 1,
                           reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, K))
          return true;
        if constexpr ((C == 320 || C == 448) && sizeof(TA) == 1) return false;
#else
        tinw90::run<C>(nullptr, Wg, pre, mask, a, b, t2, n, np, cs, true, sizeof(TA) == 1,
                       reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, K);
        return true;
#endif
      }
      if (uint8_t* x8 = tinw90::plane<C>(pp)) {      // (a Hopper card: the plane e4m3 straight from the LayerNorm)
        WITH_PAIR_T(lnPlaneK<C, PT, true, true><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, reinterpret_cast<half*>(x8), n, np, sc, of));
        tinw90::run<C>(x8, Wg, pre, mask, a, b, t2, n, np, cs, true, sizeof(TA) == 1, nullptr, nullptr, nullptr, K);
        return true;
      }
    }
    if constexpr (C == 384 || C == 512 || (LF_WIDEGEMM80 && C == 448)) {
    half* X = scratch<half>("tri.lnplane", pp * C);
#if LF_WIDEGEMM80
    if constexpr (C == 448) {
      if (PAIR16) widegemm80::launchLnPlane<448, true>(pair, X, n, np, sc, of, 0, pp, 0, 0, 0);
      else        lnPlaneK<448, float, true><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, sc, of);
    } else
#endif
    { WITH_PAIR_T(lnPlaneK<C, PT, true><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, sc, of)); }
#if LF_TG_H16_SM12 && defined(LF_AF3_MAIN_TU)
    if constexpr (C == 384 || C == 448 || C == 512) {
      if (PAIR16) {
        if (unsigned* tgOvf = tgH16Acquire<triInGemmK<C, TA, true, true>>()) {
          static LF_TLS bool attrTH = false;
          if (!attrTH) { smemAttr((triInGemmK<C, TA, true, true>), (int)smem); attrTH = true; }
          triInGemmK<C, TA, true, true><<<grid, 128, smem, STREAM>>>(X, pair, mask, Wg, a, b, t2, n, np, cs, liveAb, tgOvf);
          return true;
        }
      }
    }
#endif
    static LF_TLS bool attrT = false;
    if (!attrT) { smemAttr((triInGemmK<C, TA, true>), (int)smem); attrT = true; }
    triInGemmK<C, TA, true><<<grid, 128, smem, STREAM>>>(X, pair, mask, Wg, a, b, t2, n, np, cs, liveAb);
    } else {
      fprintf(stderr, "triInGemm: width %d fell past tinw90\n", C); lfExit(1);
    }
    }
  } else {
    if constexpr (C == 320 || C == 384 || C == 448 || C == 512) {
      static const int ln8Mode = -1;
      static const bool fp8_256 = true;
#if LF_TINW90_FP8_C512
      const bool fuse8_512 = C == 512 && PAIR16 && sizeof(TA) == 1 &&
          tinw90::canFuse512(pair, sc, of, a, b, t2, n, np, cs, K);
      if (PAIR16 && tinw90::enabled() && (ln8Mode == 1 || ln8Mode == 2 || (ln8Mode < 0 && (C == 320 || C == 448 || (fp8_256 && (C == 384 || fuse8_512) && sizeof(TA) == 1))))) {
#else
      if (PAIR16 && tinw90::enabled() && (ln8Mode == 1 || ln8Mode == 2 || (ln8Mode < 0 && (C == 320 || C == 448 || (fp8_256 && C == 384 && sizeof(TA) == 1))))) {
#endif
#if LF_WIDE90_PRUNE_DEAD
        if (tinw90::run<C>(nullptr, Wg, pre, mask, a, b, t2, n, np, cs, false, sizeof(TA) == 1,
                           reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, K))
          return true;
        if constexpr ((C == 320 || C == 448) && sizeof(TA) == 1) return false;
#else
        tinw90::run<C>(nullptr, Wg, pre, mask, a, b, t2, n, np, cs, false, sizeof(TA) == 1,
                       reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, K);
        return true;
#endif
      }
      if (uint8_t* x8 = tinw90::plane<C>(pp)) {      // (a Hopper card: the plane e4m3 straight from the LayerNorm)
        WITH_PAIR_T(lnPlaneK<C, PT, false, true><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, reinterpret_cast<half*>(x8), n, np, sc, of));
        tinw90::run<C>(x8, Wg, pre, mask, a, b, t2, n, np, cs, false, sizeof(TA) == 1, nullptr, nullptr, nullptr, K);
        return true;
      }
    }
    if constexpr (C == 384 || C == 512 || (LF_WIDEGEMM80 && C == 448)) {
    half* X = scratch<half>("tri.lnplane", pp * C);
#if LF_WIDEGEMM80
    if constexpr (C == 448) {
      if (PAIR16) widegemm80::launchLnPlane<448, false>(pair, X, n, np, sc, of, 0, pp, 0, 0, 0);
      else        lnPlaneK<448, float, false><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, sc, of);
    } else
#endif
    { WITH_PAIR_T(lnPlaneK<C, PT, false><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, sc, of)); }
#if LF_TG_H16_SM12 && defined(LF_AF3_MAIN_TU)
    if constexpr (C == 384 || C == 448 || C == 512) {
      if (PAIR16) {
        if (unsigned* tgOvf = tgH16Acquire<triInGemmK<C, TA, false, true>>()) {
          static LF_TLS bool attrH = false;
          if (!attrH) { smemAttr((triInGemmK<C, TA, false, true>), (int)smem); attrH = true; }
          triInGemmK<C, TA, false, true><<<grid, 128, smem, STREAM>>>(X, pair, mask, Wg, a, b, t2, n, np, cs, liveAb, tgOvf);
          return true;
        }
      }
    }
#endif
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triInGemmK<C, TA, false>), (int)smem); attr = true; }
    triInGemmK<C, TA, false><<<grid, 128, smem, STREAM>>>(X, pair, mask, Wg, a, b, t2, n, np, cs, liveAb);
    } else {
      fprintf(stderr, "triInGemm: width %d fell past tinw90\n", C); lfExit(1);
    }
  }
  return true;
  }
}

