// adamx2_12.cuh - Blackwell (sm_120 / sm_121, >= 114 SMs) 0-ULP bit-exact fused
// Gated-Add + AdaLN + MXFP8 quantization kernels for mx8df2 (FFN & hybrid QKV).
// Eliminates quantF16VecK launches + FP16 intermediate reads/writes (and tn writes on FFN)
// while producing bit-identical FP32 residual act, half output (when DUAL_HALF=true),
// E4M3 quantized activations, and UE8M0 block scales to stock gatedAddAdaLn + quantF16VecK.
// Opt out completely at compile time with -DLF_ADA_MX2_SM12=0 (0 SASS diff vs stock).
#pragma once
#include "kshard.h"
#ifndef LF_ADA_MX2_SM12
#define LF_ADA_MX2_SM12 1
#endif
#ifndef LF_RF3_ADAMX2_SM12
#define LF_RF3_ADAMX2_SM12 1
#define LF_RF3_ADAMX2_SM12_AUTO 1
#else
#define LF_RF3_ADAMX2_SM12_AUTO 0
#endif
#if LF_RF3_ADAMX2_SM12 != 0 && LF_RF3_ADAMX2_SM12 != 1
#error "LF_RF3_ADAMX2_SM12 must be 0 or 1"
#endif
#if LF_ADA_MX2_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <cuda_fp8.h>
#include <cstdint>
#include <cstring>

namespace adamx2_12 {

struct AdaMx2Req {
  uint8_t* q8 = nullptr;
  uint32_t* sf = nullptr;
  unsigned* ovf = nullptr;
  bool dualHalf = false;
  bool done = false;
};
inline LF_TLS AdaMx2Req ADALN_MX2;

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

// Quantize one warp's 128 consecutive channels (4 halves/lane, 8 lanes = 32-elem MXFP8 block)
// from already-rounded FP16 bits `packed` into q8[row, kb*128 + lane*4] and sf[kb * Mp + row].
// Bitwise 0x7C007C00u non-finite check precedes fmaxf (safe under -O2 --use_fast_math).
__device__ __forceinline__ void quantWarp128(uint2 packed, uint8_t* __restrict__ q8,
                                             uint32_t* __restrict__ sf, size_t row,
                                             int kb, int Mp, unsigned* __restrict__ ovf, bool badVar) {
  const int lane = (int)(threadIdx.x & 31);
  const bool bad = badVar || (__vcmpeq2(packed.x & 0x7C007C00u, 0x7C007C00u) != 0) ||
                   (__vcmpeq2(packed.y & 0x7C007C00u, 0x7C007C00u) != 0);
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
  float m = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
  const uint32_t code = ue8m0Of(m);
  const float inv = ue8m0Inv(code);
  const uint32_t q = e4x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
  *reinterpret_cast<uint32_t*>(q8 + row * 768u + (size_t)(kb * 128 + lane * 4)) = q;
  const uint32_t c0 = __shfl_sync(~0u, code, 0);
  const uint32_t c1 = __shfl_sync(~0u, code, 8);
  const uint32_t c2 = __shfl_sync(~0u, code, 16);
  const uint32_t c3 = __shfl_sync(~0u, code, 24);
  if (lane == 0) sf[(size_t)kb * (size_t)Mp + row] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
}

__device__ __forceinline__ void padScaleTail(uint32_t* __restrict__ sf, int rows, int Mp) {
  if (blockIdx.x == 0) {
    const int padRows = Mp - rows;
    const int tot = padRows * 6;
    for (int i = (int)threadIdx.x; i < tot; i += (int)blockDim.x) {
      const int kb = i % 6;
      const int r = rows + i / 6;
      sf[(size_t)kb * (size_t)Mp + (size_t)r] = 0x7F7F7F7Fu;
    }
  }
}

// 1-warp-per-sample (160 threads = 5 warps, 0 B SMEM, 0 CTA barriers) bit-exact fused AdaLN + MXFP8 quant.
// Matches gatedAddAdaLnW32K<false, 1, false, true, false, 0> + mx8df2::quantF16VecK 0-ULP bit-for-bit.
template <bool DUAL_HALF>
__global__ void __launch_bounds__(160, 4)
gatedAddAdaLnW32MxK(float* __restrict__ act, const half* __restrict__ y, const half* __restrict__ gate, int ldg,
                    const half* __restrict__ scale, const half* __restrict__ shift, int lds,
                    half* __restrict__ out, uint8_t* __restrict__ q8, uint32_t* __restrict__ sf,
                    unsigned* __restrict__ ovf, int period, uint64_t aProp)
#if LF_OWN_DIFF
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  auto ldActF4 = [&](size_t off) -> float4 {
    const float* ptr = act + off;
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr) : "memory");
    return r;
  };
  auto stAct4 = [&](size_t off, float4 r) {
    float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t aPol = 0;
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                 :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
    (void)aProp;
    *reinterpret_cast<float4*>(ptr) = r;
#endif
  };
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
  const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
  const size_t token = blockIdx.x;
  const size_t row = (size_t)warp * (size_t)period + token;
  const unsigned c0 = (unsigned)(lane * 4);
  const size_t base = row * 768u + c0;
  float4 v[6];
  uint2 gCond[6], scCond[6], shCond[6];
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    v[h] = ldActF4(base + (size_t)(h * 128));
    gCond[h]  = __ldca(reinterpret_cast<const uint2*>(gate  + token * (size_t)ldg + c0 + h * 128));
    scCond[h] = __ldca(reinterpret_cast<const uint2*>(scale + token * (size_t)lds + c0 + h * 128));
    shCond[h] = __ldca(reinterpret_cast<const uint2*>(shift + token * (size_t)lds + c0 + h * 128));
  }
  PDL_WAIT();
  PDL_TRIGGER();
  uint2 upd[6];
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    upd[h] = *reinterpret_cast<const uint2*>(y + base + (size_t)(h * 128));
  }
  float4 vu[6];
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    float4 cur = v[h];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sgv = sigmH(__half2float(reinterpret_cast<const half*>(&gCond[h])[j]));
      reinterpret_cast<float*>(&cur)[j] += __half2float(reinterpret_cast<const half*>(&upd[h])[j]) * sgv;
    }
    stAct4(base + (size_t)(h * 128), cur);
    vu[h] = cur;
  }
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum4 = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq4 = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s[3], ss[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    s[j]  = adjacent(sum4(vu[2 * j])) + adjacent(sum4(vu[2 * j + 1]));
    ss[j] = adjacent(sq4(vu[2 * j]))  + adjacent(sq4(vu[2 * j + 1]));
  }
#pragma unroll
  for (int o = 16; o > 1; o >>= 1) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      s[j]  += __shfl_xor_sync(~0u, s[j], o);
      ss[j] += __shfl_xor_sync(~0u, ss[j], o);
    }
  }
  const float mean = ((s[0] + s[1]) + s[2]) * (1.f / 768.f);
  // Vote on the unclamped moment once per row. fmaxf hides NaN and rsqrtf(+Inf) gives zero.
  const float rawVar = ((ss[0] + ss[1]) + ss[2]) * (1.f / 768.f) - mean * mean;
  const float inv = rsqrtf(fmaxf(rawVar, 0.f) + 1e-5f);
  const int rows = 5 * period;
  const int Mp = (rows + 127) & ~127;
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    uint2 packed;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float norm = (reinterpret_cast<float*>(&vu[h])[j] - mean) * inv;
      const float scv = sigmH(__half2float(reinterpret_cast<const half*>(&scCond[h])[j]));
      const float sh = __half2float(reinterpret_cast<const half*>(&shCond[h])[j]);
      reinterpret_cast<half*>(&packed)[j] = __float2half(scv * norm + sh);
    }
    if constexpr (DUAL_HALF) {
      *reinterpret_cast<uint2*>(out + base + (size_t)(h * 128)) = packed;
    }
    quantWarp128(packed, q8, sf, row, h, Mp, ovf, h == 0 && !isfinite(rawVar));
  }
  padScaleTail(sf, rows, Mp);
#else
  (void)act; (void)y; (void)gate; (void)ldg; (void)scale; (void)shift; (void)lds;
  (void)out; (void)q8; (void)sf; (void)ovf; (void)period; (void)aProp;
  __trap();
#endif
}
#else
;
#endif

// Token-grid (96 threads = 3 warps, 1 CTA per token covering 5 samples) bit-exact fused AdaLN + MXFP8 quant.
// Matches gatedAddAdaLnTokK<false, false, false, false, false> + mx8df2::quantF16VecK 0-ULP bit-for-bit.
template <bool DUAL_HALF>
__global__ void __launch_bounds__(96)
gatedAddAdaLnTokMxK(float* __restrict__ act, const half* __restrict__ y, const half* __restrict__ gate, int ldg,
                    const half* __restrict__ scale, const half* __restrict__ shift, int lds,
                    half* __restrict__ out, uint8_t* __restrict__ q8, uint32_t* __restrict__ sf,
                    unsigned* __restrict__ ovf, int period, uint64_t aProp)
#if LF_OWN_DIFF
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int NS = 5;
  auto ldActF4 = [&](size_t off) -> float4 {
    const float* ptr = act + off;
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr) : "memory");
    return r;
  };
  auto stAct4 = [&](size_t off, float4 r) {
    float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t aPol = 0;
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                 :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
    (void)aProp;
    *reinterpret_cast<float4*>(ptr) = r;
#endif
  };
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; if (gate) gate += oR; } }
  const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
  const int c = warp * 256 + lane * 4;
  const size_t token = blockIdx.x;
  float4 v[NS][2];
  uint2 gRaw[2], scRaw[2], shRaw[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = c + h * 128;
    gRaw[h]  = __ldg(reinterpret_cast<const uint2*>(gate  + token * (size_t)ldg + col));
    scRaw[h] = __ldg(reinterpret_cast<const uint2*>(scale + token * (size_t)lds + col));
    shRaw[h] = __ldg(reinterpret_cast<const uint2*>(shift + token * (size_t)lds + col));
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const size_t off = ((size_t)sm * (size_t)period + token) * 768u + (size_t)col;
      v[sm][h] = ldActF4(off);
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  uint2 upd[NS][2];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      upd[sm][h] = *reinterpret_cast<const uint2*>(y + ((size_t)sm * (size_t)period + token) * 768u + (size_t)(c + h * 128));
    }
  }
  float preG[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      preG[h][j] = sigmH(__half2float(reinterpret_cast<const half*>(&gRaw[h])[j]));
    }
  }
  float4 vu[NS][2];
  float s[NS], ss[NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    s[sm] = 0.f; ss[sm] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float4 cur = v[sm][h];
      float* vv = reinterpret_cast<float*>(&cur);
#pragma unroll
      for (int j = 0; j < 4; ++j) vv[j] += __half2float(reinterpret_cast<const half*>(&upd[sm][h])[j]) * preG[h][j];
      stAct4(((size_t)sm * (size_t)period + token) * 768u + (size_t)(c + h * 128), cur);
      vu[sm][h] = cur;
      const float hs = vv[0] + vv[1] + vv[2] + vv[3];
      const float hq = vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3];
      s[sm] += hs + __shfl_xor_sync(~0u, hs, 1);
      ss[sm] += hq + __shfl_xor_sync(~0u, hq, 1);
    }
  }
  __shared__ float2 red[3][NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    for (int o = 16; o > 1; o >>= 1) { s[sm] += __shfl_xor_sync(~0u, s[sm], o); ss[sm] += __shfl_xor_sync(~0u, ss[sm], o); }
    if (!lane) red[warp][sm] = make_float2(s[sm], ss[sm]);
  }
  __syncthreads();
  float preSc[2][4], preSh[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      preSc[h][j] = sigmH(__half2float(reinterpret_cast<const half*>(&scRaw[h])[j]));
      preSh[h][j] = __half2float(reinterpret_cast<const half*>(&shRaw[h])[j]);
    }
  }
  const int rows = NS * period;
  const int Mp = (rows + 127) & ~127;
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
    const float rawVar = (red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean;
    const float inv = rsqrtf(fmaxf(rawVar, 0.f) + 1e-5f);
    const size_t row = (size_t)sm * (size_t)period + token;
    const size_t base = row * 768u + (size_t)c;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* vv = reinterpret_cast<const float*>(&vu[sm][h]);
      uint2 packed;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        reinterpret_cast<half*>(&packed)[j] = __float2half(preSc[h][j] * ((vv[j] - mean) * inv) + preSh[h][j]);
      }
      if constexpr (DUAL_HALF) {
        *reinterpret_cast<uint2*>(out + base + (size_t)(h * 128)) = packed;
      }
      quantWarp128(packed, q8, sf, row, warp * 2 + h, Mp, ovf, h == 0 && !isfinite(rawVar));
    }
  }
  padScaleTail(sf, rows, Mp);
#else
  (void)act; (void)y; (void)gate; (void)ldg; (void)scale; (void)shift; (void)lds;
  (void)out; (void)q8; (void)sf; (void)ovf; (void)period; (void)aProp;
  __trap();
#endif
}
#else
;
#endif


#if LF_RF3_ADAMX2_SM12
struct AdaMx2DualReq {
  uint8_t* q8_1 = nullptr;
  uint32_t* sf_1 = nullptr;
  uint8_t* q8_2 = nullptr;
  uint32_t* sf_2 = nullptr;
  unsigned* ovf = nullptr;
  bool done = false;
};
inline LF_TLS AdaMx2DualReq ADALN_MX2_DUAL;

// Token-grid dual-AdaLN + dual-MXFP8 kernel for noResidual diffusion models (RoseTTAFold-3):
// 0-ULP bit-exact to gatedAddAdaLnSamplesK<false, true, true, false, false> + 2x mx8df2::quantF16VecK.
// Loads (gate, scale, shift, gate2, scale2, shift2) once per token, writes FP16 out (for hybrid Q+K),
// skips FP16 out2 (tn) HBM store completely, and emits both MXFP8 streams (q8_1/sf_1 for QKV V+G on main
// stream and q8_2/sf_2 for FFW on side stream).
template <int NS, bool RAW = false>
__global__ void __launch_bounds__(96, 8)
gatedAddAdaLnTokDualMxK(float* __restrict__ act, const half* __restrict__ y, const half* __restrict__ gate, int ldg,
                        const half* __restrict__ scale, const half* __restrict__ shift, int lds,
                        half* __restrict__ out, const half* __restrict__ scale2, const half* __restrict__ shift2,
                        const half* __restrict__ y2, const half* __restrict__ gate2,
                        uint8_t* __restrict__ q8_1, uint32_t* __restrict__ sf_1,
                        uint8_t* __restrict__ q8_2, uint32_t* __restrict__ sf_2,
                        unsigned* __restrict__ ovf, int period, uint64_t aProp)
#if LF_OWN_DIFF
{
  static_assert(!RAW, "gatedAddAdaLnTokDualMxK is non-RAW (eps = 1e-5f) only");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y;
    scale2 += dtOff.x; shift2 += dtOff.x; gate2 += dtOff.y; }
  const int warp = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
  const unsigned c = (unsigned)(warp * 256 + lane * 4);
  const size_t token = blockIdx.x;
  float g[2][2][4], sc[2][2][4];
  uint2 shRaw[2][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const uint2 gRaw  = __ldca(reinterpret_cast<const uint2*>((b ? gate2  : gate)  + token * (unsigned)ldg + c + h * 128));
      const uint2 scRaw = __ldca(reinterpret_cast<const uint2*>((b ? scale2 : scale) + token * (unsigned)lds + c + h * 128));
      shRaw[b][h]       = __ldca(reinterpret_cast<const uint2*>((b ? shift2 : shift) + token * (unsigned)lds + c + h * 128));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        g[b][h][j]  = sigmH(__half2float(reinterpret_cast<const half*>(&gRaw)[j]));
        sc[b][h][j] = sigmH(__half2float(reinterpret_cast<const half*>(&scRaw)[j]));
      }
    }
  }
  uint64_t aPol = 0;
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
  __shared__ float2 red[2][3];
  PDL_WAIT();
  PDL_TRIGGER();
  const int rows = NS * period;
  const int Mp = (rows + 127) & ~127;
#pragma unroll 1
  for (int sm = 0; sm < NS; ++sm) {
    const int sb = sm & 1;
    const size_t row = (size_t)sm * (size_t)period + token;
    const size_t base = row * 768u + c;
    float4 v[2];
    uint2 update[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* ptr = act + base + h * 128;
      asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v[h].x), "=f"(v[h].y), "=f"(v[h].z), "=f"(v[h].w) : "l"(ptr) : "memory");
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        update[b][h] = *reinterpret_cast<const uint2*>((b ? y2 : y) + base + h * 128);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int b = 0; b < 2; ++b) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&update[b][h])[j]) * g[b][h][j];
        }
      }
      float* ptr = act + base + h * 128;
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(ptr), "f"(v[h].x), "f"(v[h].y), "f"(v[h].z), "f"(v[h].w), "l"(aPol) : "memory");
    }
    auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
    auto sum = [](float4 x) { return x.x + x.y + x.z + x.w; };
    auto sq = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
    float s  = adjacent(sum(v[0])) + adjacent(sum(v[1]));
    float ss = adjacent(sq(v[0]))  + adjacent(sq(v[1]));
    for (int o = 16; o > 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if (!lane) red[sb][warp] = make_float2(s, ss);
    __syncthreads();
    const float mean = (red[sb][0].x + red[sb][1].x + red[sb][2].x) * (1.f / 768.f);
    const float rawVar = (red[sb][0].y + red[sb][1].y + red[sb][2].y) * (1.f / 768.f) - mean * mean;
    const float inv  = rsqrtf(fmaxf(rawVar, 0.f) + 1e-5f);
    const bool badVar = !isfinite(rawVar);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // Output 0 (QKV): write FP16 out (for Q+K) + MXFP8 q8_1/sf_1 (for V+G)
      uint2 p0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        const float sh = __half2float(reinterpret_cast<const half*>(&shRaw[0][h])[j]);
        reinterpret_cast<half*>(&p0)[j] = __float2half(sc[0][h][j] * norm + sh);
      }
      *reinterpret_cast<uint2*>(out + base + (size_t)(h * 128)) = p0;
      quantWarp128(p0, q8_1, sf_1, row, warp * 2 + h, Mp, ovf, h == 0 && badVar);
      // Output 1 (FFW): skip FP16 tn HBM store completely, emit MXFP8 q8_2/sf_2 directly!
      uint2 p1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        const float sh = __half2float(reinterpret_cast<const half*>(&shRaw[1][h])[j]);
        reinterpret_cast<half*>(&p1)[j] = __float2half(sc[1][h][j] * norm + sh);
      }
      quantWarp128(p1, q8_2, sf_2, row, warp * 2 + h, Mp, ovf, h == 0 && badVar);
    }
  }
  padScaleTail(sf_1, rows, Mp);
  padScaleTail(sf_2, rows, Mp);
#else
  (void)act; (void)y; (void)gate; (void)ldg; (void)scale; (void)shift; (void)lds;
  (void)out; (void)scale2; (void)shift2; (void)y2; (void)gate2;
  (void)q8_1; (void)sf_1; (void)q8_2; (void)sf_2; (void)ovf; (void)period; (void)aProp;
  __trap();
#endif
}
#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT
template __global__ void gatedAddAdaLnTokDualMxK<5, false>(
    float*, const half*, const half*, int, const half*, const half*, int,
    half*, const half*, const half*, const half*, const half*,
    uint8_t*, uint32_t*, uint8_t*, uint32_t*, uint32_t*, int, size_t);
#endif
#else
;
#endif

inline bool dualReadyCached() {
  static std::atomic<int> cache[64]{};
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  const int cached = cache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
#if LF_RF3_ADAMX2_SM12_AUTO
  int maj = 0, minr = 0, sms = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (!(maj == 12 && minr == 0 && sms == 188)) {
    cache[dev].store(-1, std::memory_order_release);
    return false;
  }
#endif
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
  if (!swapped) (void)cudaGetLastError();
  cudaFuncAttributes a5{};
  bool ok = (cudaFuncGetAttributes(&a5, gatedAddAdaLnTokDualMxK<5, false>) == cudaSuccess &&
             (a5.ptxVersion == 120 || a5.ptxVersion == 121));
  if (!ok) (void)cudaGetLastError();
  if (swapped) {
    if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
  }
  cache[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
}
#endif

}  // namespace adamx2_12
#endif
