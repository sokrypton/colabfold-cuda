// The pair track - triangle multiplication, grid ("triangle") attention, transition -
// shared by the pairformer, the MSA stack and the template stack. Transcribed from
// cpu/af3/trunk/pairformer.js; generic in channels, heads and head width.
#pragma once
#include "toutw16_384.h"
#include "kshard.h"
#include "q16bytes.h"
#include "wide_kv16_pack_flags.h"
#include "sparsegrid80.h"
#include "sparsegrid80_d64.cuh"
#include "tribg16.h"
#include "trilse16.h"
#include "grid_chunks.h"
#include "mpfa12.h"
#if LF_O16_BYTES == 2
#include "o16bprobe.h"
#endif
#include "common.cuh"
#ifndef LF_FL_SP_CONF
#define LF_FL_SP_CONF 0
#endif
#if LF_FL_SP_CONF != 0
#include "sp_conf.h"
#endif
#include "deadqk_host.cuh"
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
namespace mpfa12 {
inline LF_TLS bool IN_CONF_HEAD = false;
inline LF_TLS bool MODEL_ON = false;
inline LF_TLS bool PRO188_ON = false;
inline bool staticPriority() { return LF_MPFA_STATIC_PRIO_SM12 || (LF_IF2_R21_DEFAULT && PRO188_ON); }
struct Conf16Scope {
  bool was;
  Conf16Scope() : was(IN_CONF_HEAD) { IN_CONF_HEAD = true; }
  ~Conf16Scope() { IN_CONF_HEAD = was; }
};
}  // namespace mpfa12
#endif
inline LF_TLS bool NV4_C512_MODEL = false;     // IntelliFold-2 on the scored 512-channel paths
#include "multigpu.cuh"
#include "liveunits.cuh"      // the wide models' hidden channels that add nothing
#include "gout_trans8h_ada.h"
#include "chai_triout90.h"
#if (LF_GOUT_TRANS8H_ADA || LF_GOUT_TRANS8H_SM12) && defined(LF_AF3_MAIN_TU)
namespace gout_trans8h_ada {
struct FuseState {
  bool want = false; size_t doneRows = 0;
  const float* lnScale = nullptr; const float* lnOffset = nullptr;
  const __nv_fp8_e4m3* W1t = nullptr; const half* W2h = nullptr;
  int I = 0; float s1 = 0.f; unsigned* pvOvf = nullptr;
#if LF_GOUT_TRANS8H_SM12
  bool sm12 = false;
#endif
#if LF_GOUT_TRANS8H_SM12 || LF_GOUT_TRANS8H_HEADS_ADA
  const float* hScale = nullptr; const float* hOffset = nullptr;
  const half* Wh = nullptr; float* hOut = nullptr;
#endif
};
inline LF_TLS FuseState FUSE;
}  // namespace gout_trans8h_ada
#endif

// a device's shared memory an SM, bytes
inline int maxSharedPerSm() {
  static const int b = [] { int d, v = 0; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, d)); return v; }();
  return b;
}
// Where a pair update adds its residual: its own input (nullptr, every model) or, for chai-1's parallel
// block (trunk.cuh's parallelPairUpdates), the block's running sum - so an update reads the pair ENTERING the
// block and adds into another buffer, with no copy of it. Every residual add of the three updates below
// goes through into(); a kernel that adds in place without it would write the block's input.
inline LF_TLS float* RESIDUAL_INTO = nullptr;
inline float* into(float* x) { return RESIDUAL_INTO ? RESIDUAL_INTO : x; }
// ...and chai's ending-node attention adds its difference TRANSPOSED (AF3's at (j, i) is chai's at (i, j)), which
// is the column pass's own residual without its transpose
inline LF_TLS bool RESIDUAL_UNTRANSPOSED = false;

// ---------------------------------------------------------------- elementwise kernels
// LayerNorm over the last axis with AF3's fast variance E[x^2] - E[x]^2. One warp a row.
template <class TI, class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST >= 384 ? 4 : 8)
layerNormK(const TI* in, TO* out, size_t rows, int C, const float* __restrict__ scale,
           const float* __restrict__ offset)
#if LF_OWN(1)
{
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  if constexpr (C_CONST > 0) {
    constexpr int K = C_CONST / 32;
    const TI* x = in + row * C_CONST;
    TO* y = out + row * C_CONST;
    float xv[K], s = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = toF(x[lane + k * 32]);
#pragma unroll
    for (int k = 0; k < K; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int c = lane + k * 32;
      xv[k] = (xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) y[lane + k * 32] = fromF<TO>(xv[k]);
    return;
  }
  const TI* x = in + row * C;
  TO* y = out + row * C;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = toF(x[c]); s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32)
    y[c] = fromF<TO>((toF(x[c]) - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
}
#else
;
#endif
template <class TI, class TO>
void launchLayerNorm(const TI* in, TO* out, size_t rows, int C, const float* scale, const float* offset) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  switch (C) {
    case 64: layerNormK<TI, TO, 64><<<nb, 256, 0, STREAM>>>(in, out, rows, 64, scale, offset); return;
    case 128: layerNormK<TI, TO, 128><<<nb, 256, 0, STREAM>>>(in, out, rows, 128, scale, offset); return;
    case 192: layerNormK<TI, TO, 192><<<nb, 256, 0, STREAM>>>(in, out, rows, 192, scale, offset); return;   // (Mol-1 MSA width)
    case 256: layerNormK<TI, TO, 256><<<nb, 256, 0, STREAM>>>(in, out, rows, 256, scale, offset); return;
    case 320: layerNormK<TI, TO, 320><<<nb, 256, 0, STREAM>>>(in, out, rows, 320, scale, offset); return;   // (Mol-1's two widths)
    case 384: layerNormK<TI, TO, 384><<<nb, 256, 0, STREAM>>>(in, out, rows, 384, scale, offset); return;
    case 448: layerNormK<TI, TO, 448><<<nb, 256, 0, STREAM>>>(in, out, rows, 448, scale, offset); return;
    case 512: layerNormK<TI, TO, 512><<<nb, 256, 0, STREAM>>>(in, out, rows, 512, scale, offset); return;
    default: layerNormK<TI, TO, 0><<<nb, 256, 0, STREAM>>>(in, out, rows, C, scale, offset); return;
  }
}
template <class TI, class TO>
void layerNorm(const TI* in, TO* out, size_t rows, int C, const std::string& w) {
  launchLayerNorm<TI, TO>(in, out, rows, C, W(w + "Scale"), W(w + "Offset"));
}
template <class TI, class TO>
void layerNorm2(const TI* in, TO* out, size_t rows, int C, const std::string& scale,
                const std::string& offset) {
  launchLayerNorm<TI, TO>(in, out, rows, C, W(scale), W(offset));
}
template <class TI, class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST >= 384 ? 4 : 8)
layerNormDualK(const TI* __restrict__ in, TO* __restrict__ out0, TO* __restrict__ out1, size_t rows, int C,
               const float* __restrict__ scale0, const float* __restrict__ offset0,
               const float* __restrict__ scale1, const float* __restrict__ offset1)
#if LF_OWN(0)
{
  if constexpr (std::is_same_v<TI, __nv_bfloat16> && LF_NEVER_INT8) LF_TRAP      // (msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  if constexpr (C_CONST > 0) {
    constexpr int K = C_CONST / 32;
    const TI* x = in + row * C_CONST;
    TO* y0 = out0 + row * C_CONST;
    TO* y1 = out1 + row * C_CONST;
    float xv[K], s = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = toF(x[lane + k * 32]);
#pragma unroll
    for (int k = 0; k < K; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int c = lane + k * 32;
      float nrm = (xv[k] - mean) * inv;
      y0[c] = fromF<TO>(nrm * __ldg(scale0 + c) + __ldg(offset0 + c));
      y1[c] = fromF<TO>(nrm * __ldg(scale1 + c) + __ldg(offset1 + c));
    }
    return;
  }
  const TI* x = in + row * C;
  TO* y0 = out0 + row * C;
  TO* y1 = out1 + row * C;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = toF(x[c]); s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32) {
    float nrm = (toF(x[c]) - mean) * inv;
    y0[c] = fromF<TO>(nrm * __ldg(scale0 + c) + __ldg(offset0 + c));
    y1[c] = fromF<TO>(nrm * __ldg(scale1 + c) + __ldg(offset1 + c));
  }
}
#else
;
#endif
template <class TI, class TO>
void layerNormDual2(const TI* in, TO* out0, TO* out1, size_t rows, int C,
                    const std::string& scale0, const std::string& offset0,
                    const std::string& scale1, const std::string& offset1) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  const float *s0 = W(scale0), *o0 = W(offset0), *s1 = W(scale1), *o1 = W(offset1);
  if (C == 64) layerNormDualK<TI, TO, 64><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 64, s0, o0, s1, o1);
  else if (C == 128) layerNormDualK<TI, TO, 128><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 128, s0, o0, s1, o1);
  else if (C == 192) layerNormDualK<TI, TO, 192><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 192, s0, o0, s1, o1);
  else if (C == 384) layerNormDualK<TI, TO, 384><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 384, s0, o0, s1, o1);
  else layerNormDualK<TI, TO, 0><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, C, s0, o0, s1, o1);
}
#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT && LF_OWN(0) && LF_KSHARD_HALF1 && LF_MSA_BF16
template __global__ void layerNormDualK<__nv_bfloat16, __half, 0>(const __nv_bfloat16*, __half*, __half*, size_t, int, const float*, const float*, const float*, const float*);
template __global__ void layerNormDualK<__nv_bfloat16, __half, 64>(const __nv_bfloat16*, __half*, __half*, size_t, int, const float*, const float*, const float*, const float*);
template __global__ void layerNormDualK<__nv_bfloat16, __half, 128>(const __nv_bfloat16*, __half*, __half*, size_t, int, const float*, const float*, const float*, const float*);
template __global__ void layerNormDualK<__nv_bfloat16, __half, 192>(const __nv_bfloat16*, __half*, __half*, size_t, int, const float*, const float*, const float*, const float*);
template __global__ void layerNormDualK<__nv_bfloat16, __half, 384>(const __nv_bfloat16*, __half*, __half*, size_t, int, const float*, const float*, const float*, const float*);
#endif
// gated = swish(a) * b (* u with `up`: boltz2's conditioned transition up-gate), a row of wide
// being [a | b] or [a | b | u], each I wide
// (E8: the 1,536-wide f16 form's e4m3 output - a template parameter: as a runtime test of `e8` it is paid by every launch)
template <class T, bool UP = false, int I_CONST = 0, bool E8 = false>
__global__ void __launch_bounds__(I_CONST == 512 ? 64 : (I_CONST == 256 || I_CONST == 1024) ? 128 : I_CONST == 1536 ? 192 : I_CONST == 3072 ? 384 : 256,
                                  (I_CONST == 256 || I_CONST == 512 || I_CONST == 1024) ? 16 : I_CONST == 1536 ? 10 : I_CONST == 3072 ? 5 : 8)
swigluK(const T* __restrict__ wide, T* __restrict__ gated, size_t rows, int I, int shift = 0, float e8 = 0.f)
#if LF_OWN_AF3(0, 12)
{
  const int II = I_CONST > 0 ? I_CONST : I, L = UP ? 3 * II : 2 * II;
  if constexpr (std::is_same_v<T, half>) {
    if constexpr (I_CONST == 256) {
      size_t r = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
      if (r >= rows) return;
      int i = ((int)threadIdx.x & 31) << 3;
      size_t t = r * 256 + i;
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + 256 + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 512 + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        o2[k] = __floats2half2_rn(x, y);
      }
      *(uint4*)(gated + t) = o;
      return;
    }
    if constexpr (I_CONST == 512 || I_CONST == 1024 || I_CONST == 1536 || I_CONST == 2048 || I_CONST == 3072) {
      size_t r = blockIdx.x;
      int i = (int)threadIdx.x << 3;
      size_t t = r * I_CONST + i;
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + I_CONST + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 2 * I_CONST + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        if constexpr (E8) { const __nv_fp8x2_e4m3 e(make_float2(x * e8, y * e8)); ((uint16_t*)&o)[k] = *reinterpret_cast<const uint16_t*>(&e); }
        else o2[k] = __floats2half2_rn(x, y);
      }
      // (e8: the gated activation e4m3 at that scale, a byte an element at the element's index - the FP8 down projection's operand)
      if constexpr (E8) *(uint2*)((uint8_t*)gated + t) = make_uint2(o.x, o.y);
      else *(uint4*)(gated + t) = o;
      return;
    }
    if (I_CONST || (I & 7) == 0) {      // eight halves (16 bytes) a thread
      size_t t8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      size_t t = t8 << 3;
      if (t >= rows * (unsigned)II) return;
      size_t r; int i;
      if constexpr (I_CONST == -1) {
        r = t8 >> shift; i = (int)(t & (unsigned)(II - 1));
      } else if (t8 < (1ull << 32)) {
        unsigned u = (unsigned)t8, i8 = (unsigned)(I >> 3), ru;
        if ((i8 & (i8 - 1)) == 0) ru = u >> (__ffs(i8) - 1);
        else if (i8 == 384u) ru = u / 384u;
        else if (i8 == 192u) ru = u / 192u;
        else if (i8 == 96u) ru = u / 96u;
        else ru = u / i8;
        r = ru; i = (int)((u - ru * i8) << 3);
      } else { r = t / I; i = (int)(t % I); }
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + II + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 2 * II + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        o2[k] = __floats2half2_rn(x, y);
      }
      *(uint4*)(gated + t) = o;
      return;
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (I_CONST == -1 || ((I & 3) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0)) {
      size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      size_t t = t4 << 2;
      if (t >= rows * (size_t)II) return;
      size_t r; int i;
      if constexpr (I_CONST == -1) {
        r = t4 >> shift; i = (int)(t & (size_t)(II - 1));
      } else if (t4 < (1ull << 32)) {
        unsigned u = (unsigned)t4, i4 = (unsigned)(I >> 2), ru;
        if ((i4 & (i4 - 1)) == 0) ru = u >> (__ffs(i4) - 1);
        else if (i4 == 384u) ru = u / 384u;
        else if (i4 == 192u) ru = u / 192u;
        else if (i4 == 96u) ru = u / 96u;
        else ru = u / i4;
        r = ru; i = (int)((u - ru * i4) << 2);
      } else { r = t / (size_t)I; i = (int)(t % (size_t)I); }
      float4 a = __ldg(reinterpret_cast<const float4*>(wide + r * L + i));
      float4 b = __ldg(reinterpret_cast<const float4*>(wide + r * L + II + i));
      float4 o = make_float4(a.x * sigm(a.x) * b.x, a.y * sigm(a.y) * b.y, a.z * sigm(a.z) * b.z, a.w * sigm(a.w) * b.w);
      if constexpr (UP) {
        float4 u = __ldg(reinterpret_cast<const float4*>(wide + r * L + 2 * II + i));
        o.x *= u.x; o.y *= u.y; o.z *= u.z; o.w *= u.w;
      }
      *reinterpret_cast<float4*>(gated + t) = o;
      return;
    }
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * I) return;
  size_t r; int i;
  if (t < (1ull << 32)) {
    unsigned u = (unsigned)t, iu = (unsigned)I, ru = u / iu;
    r = ru; i = (int)(u - ru * iu);
  } else { r = t / I; i = (int)(t % I); }
  float g = toF(wide[r * L + i]);
  float v = g * sigm(g) * toF(wide[r * L + I + i]);
  if constexpr (UP) v *= toF(wide[r * L + 2 * I + i]);
  gated[t] = fromF<T>(v);
}
#else
;
#endif
// the launch: an eighth of the threads for the vector path
inline LF_TLS float SWIGLU_E8 = 0.f;      // (set around a call: the 1,536-wide f16 form writes e4m3 at this scale)
template <class T>
void swiglu(const T* wide, T* gated, size_t rows, int I, bool up = false) {
  size_t work = std::is_same_v<T, half> && (I & 7) == 0 ? rows * I / 8
              : (std::is_same_v<T, float> && (I & 3) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0 ? rows * I / 4 : rows * I);
  unsigned bs = std::is_same_v<T, half> && work <= 108 * 128 ? 128u : 256u;
  auto launch = [&](auto upTag) {
    constexpr bool U = decltype(upTag)::value;
    if constexpr (std::is_same_v<T, half>) {
      if (I == 256 && rows > 0) { swigluK<T, U, 256><<<(unsigned)((rows + 3) / 4), 128, 0, STREAM>>>(wide, gated, rows, 256); return; }
      if (I == 512 && rows > 0) { swigluK<T, U, 512><<<(unsigned)rows, 64, 0, STREAM>>>(wide, gated, rows, 512); return; }
      if (I == 1024 && rows > 0) { swigluK<T, U, 1024><<<(unsigned)rows, 128, 0, STREAM>>>(wide, gated, rows, 1024); return; }
      if (I == 1536 && rows > 0) {
        if (SWIGLU_E8 > 0.f) swigluK<T, U, 1536, true><<<(unsigned)rows, 192, 0, STREAM>>>(wide, gated, rows, 1536, 0, SWIGLU_E8);
        else swigluK<T, U, 1536><<<(unsigned)rows, 192, 0, STREAM>>>(wide, gated, rows, 1536);
        return;
      }
      if (I == 2048 && rows > 0) { swigluK<T, U, 2048><<<(unsigned)rows, 256, 0, STREAM>>>(wide, gated, rows, 2048); return; }
      if (I == 3072 && rows > 0) { swigluK<T, U, 3072><<<(unsigned)rows, 384, 0, STREAM>>>(wide, gated, rows, 3072); return; }
      if (I >= 8 && (I & (I - 1)) == 0) {
        swigluK<T, U, -1><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I, __builtin_ctz(I >> 3)); return;
      }
    } else if constexpr (std::is_same_v<T, float>) {
      if (I >= 4 && (I & (I - 1)) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0) {
        swigluK<T, U, -1><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I, __builtin_ctz(I >> 2)); return;
      }
    }
    swigluK<T, U, 0><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I);
  };
  if (up) launch(std::true_type{});
  else launch(std::false_type{});
}
// a conditioned transition's first weight: transition1, or [transition1 | ffwAToB] where the
// bundle carries boltz2's up-gate (one GEMM for both)
LF_ONCE_T std::string upGatedTransition1(const std::string& B, int C, int I, bool& up)
#if LF_BODY_T
{
  up = hasW(B + ".ffwAToB");
  if (!up) return B + ".ffwTransition1";
  return concatColumns(B + ".ffwTransition1|aToB~", C, {{B + ".ffwTransition1", 2 * I, false}, {B + ".ffwAToB", I, false}});
}
#else
;
#endif

// ---------------------------------------------------------------- fused weights
// The triangle's projection and gate as one (C, 4C) matrix: [projection (2C) | gate (2C)].
// (H: the hidden width, the projection's 2H columns over two; C everywhere but Protenix v1's template stack, below)
inline std::string projectionGate(const std::string& pre, int C, int H) {
  return concatColumns(pre + ".projectionGate~", C, {{pre + ".projection", 2 * H, false}, {pre + ".gate", 2 * H, false}});
}
// q, k, v and the gate as one (C, 4W) matrix. The grid attention stores q, k and the gate
// (out, in) and v (in, out); `transposedQkg` says whether that holds.
LF_ONCE_T std::string qkvgWeight(const std::string& pre, int C, int Wd, bool transposedQkg)
#if LF_BODY_T
{
  return concatColumns(pre + ".qkvg~", C, {{pre + ".qProjection", Wd, transposedQkg}, {pre + ".kProjection", Wd, transposedQkg},
                                          {pre + ".vProjection", Wd, false}, {pre + ".gatingQuery", Wd, transposedQkg}});
}
#else
;
#endif

// From how many tokens the 128-channel triangle's product is written in e4m3 from the second pass on (Hopper, --fp8 --approx). WARP: 384.
#ifndef LF_PROD8_MIN
#define LF_PROD8_MIN 529      // (385: not scored alone; 529 is as before)
#endif
inline bool prod8Tokens(int n) { return n > 528 || n >= LF_PROD8_MIN; }
// Pass-0 frozen-scale E4M3 triangle product state (--approx only, AF3_TRI_PROD8: 0 off, 1 out TT8, 2 in TG, 3 both).
struct TriProdE8State {
  static constexpr int MAX_SITES = 256;
  float* dScales = nullptr;
  std::unordered_map<std::string, int> siteMap;
  int pass = 0;
  int mode = 3;
  bool enabled = false;
  void beginPass(int p, bool allow) {
    static const int env = 3;
    enabled = allow && env > 0 && lfmath::allowApprox();
    mode = env;
    pass = p;
    if (!enabled) return;
    if (pass == 0) {
      siteMap.clear();
      if (!dScales) {
        CK(keptMalloc(&dScales, MAX_SITES * sizeof(float)));
        static LF_TLS bool hooked = false;
        if (!hooked) {
          FORGET_HOOKS.push_back([this] {
            if (dScales) { CK(cudaFree(dScales)); dScales = nullptr; }
            siteMap.clear();
          });
          hooked = true;
        }
      }
      CK(cudaMemsetAsync(dScales, 0x7f, MAX_SITES * sizeof(float), STREAM));
    }
  }
  float* lookupOrAdd(const std::string& key, bool& useE8) {
    useE8 = false;
    if (!enabled || !dScales) return nullptr;
    if (pass == 0) {
      auto it = siteMap.find(key);
      if (it != siteMap.end()) return dScales + it->second;
      if ((int)siteMap.size() >= MAX_SITES) return nullptr;
      const int idx = (int)siteMap.size();
      siteMap.emplace(key, idx);
      return dScales + idx;
    }
    auto it = siteMap.find(key);
    if (it == siteMap.end()) return nullptr;
    useE8 = true;
    return dScales + it->second;
  }
  void end() { enabled = false; }
};
inline LF_TLS TriProdE8State TRI_PROD8;

// ---------------------------------------------------------------- triangle multiplication
// a, b from [rows][4C] = [projection | gate], the INTERLEAVED split (channel ch's halves
// are 2ch and 2ch+1), masked, written channel-major (c, pairs) through shared memory.
template <class T>
__global__ void __launch_bounds__(256, 6)
triGateK(const T* __restrict__ pg, const float* __restrict__ mask, T* __restrict__ a, T* __restrict__ b, size_t r0, size_t rows, int C,
         size_t pairs, int n, int np)
#if LF_OWN(0)
{
  int tx = threadIdx.x, ty = threadIdx.y;
  size_t row0 = (size_t)blockIdx.x * 32;
  if constexpr (std::is_same_v<T, half>) {
    if (r0 == 0 && rows == (size_t)n * n && (C & 31) == 0 && (np & 1) == 0) {
      __shared__ half2 A01[32][33], B01[32][33];
      size_t q0 = (size_t)blockIdx.x * 64;
      int c0 = blockIdx.y * 32, c = c0 + tx;
      if (np == n && q0 + 64 <= pairs && !mask) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          int r2 = ty + m * 8;
          size_t l0 = q0 + 2 * r2;
          const half* p0 = pg + l0 * (4 * C) + c * 2;
          const half* p1 = p0 + 4 * C;
          float2 pv0 = __half22float2(*reinterpret_cast<const half2*>(p0));
          float2 gv0 = __half22float2(*reinterpret_cast<const half2*>(p0 + 2 * C));
          float2 pv1 = __half22float2(*reinterpret_cast<const half2*>(p1));
          float2 gv1 = __half22float2(*reinterpret_cast<const half2*>(p1 + 2 * C));
          A01[r2][tx] = __floats2half2_rn(pv0.x * sigm(gv0.x), pv1.x * sigm(gv1.x));
          B01[r2][tx] = __floats2half2_rn(pv0.y * sigm(gv0.y), pv1.y * sigm(gv1.y));
        }
      } else {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          int r2 = ty + m * 8;
          unsigned q = (unsigned)(q0 + 2 * r2), i = q / (unsigned)np, j = q - i * (unsigned)np;
          float a0 = 0.f, b0 = 0.f, a1 = 0.f, b1 = 0.f;
          if (i < (unsigned)n && j < (unsigned)n) {
            size_t l0 = (size_t)i * n + j;
            float m0 = mask ? mask[l0] : 1.f;
            const half* p0 = pg + l0 * (4 * C) + c * 2;
            float2 pv0 = __half22float2(*reinterpret_cast<const half2*>(p0));
            float2 gv0 = __half22float2(*reinterpret_cast<const half2*>(p0 + 2 * C));
            a0 = pv0.x * m0 * sigm(gv0.x);
            b0 = pv0.y * m0 * sigm(gv0.y);
            if (j + 1 < (unsigned)n) {
              float m1 = mask ? mask[l0 + 1] : 1.f;
              const half* p1 = p0 + 4 * C;
              float2 pv1 = __half22float2(*reinterpret_cast<const half2*>(p1));
              float2 gv1 = __half22float2(*reinterpret_cast<const half2*>(p1 + 2 * C));
              a1 = pv1.x * m1 * sigm(gv1.x);
              b1 = pv1.y * m1 * sigm(gv1.y);
            }
          }
          A01[r2][tx] = __floats2half2_rn(a0, a1);
          B01[r2][tx] = __floats2half2_rn(b0, b1);
        }
      }
      __syncthreads();
      size_t q = q0 + 2 * tx;
      if (q + 1 < pairs) {
        half* ap = a + (size_t)(c0 + ty) * pairs + q;
        half* bp = b + (size_t)(c0 + ty) * pairs + q;
        half2 a01[4], b01[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) { a01[m] = A01[tx][ty + m * 8]; b01[m] = B01[tx][ty + m * 8]; }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          size_t off = (size_t)(8 * m) * pairs;
          *reinterpret_cast<half2*>(ap + off) = a01[m];
          *reinterpret_cast<half2*>(bp + off) = b01[m];
        }
      }
      return;
    }
    if ((C & 63) == 0) {
      __shared__ half2 A01[32][33], B01[32][33];
      int c0 = blockIdx.y * 64, c = c0 + tx * 2;
      if (row0 + 32 <= rows && !mask) {
        uint2 pv[4], gv[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const half* p = pg + (row0 + ty + m * 8) * (4 * C) + c * 2;
          pv[m] = *reinterpret_cast<const uint2*>(p);
          gv[m] = *reinterpret_cast<const uint2*>(p + 2 * C);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv[m].x));
          float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv[m].y));
          float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv[m].x));
          float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv[m].y));
          A01[ty + m * 8][tx] = __floats2half2_rn(p0.x * sigm(g0.x), p1.x * sigm(g1.x));
          B01[ty + m * 8][tx] = __floats2half2_rn(p0.y * sigm(g0.y), p1.y * sigm(g1.y));
        }
      } else {
#pragma unroll
        for (int ry = ty; ry < 32; ry += 8) {
          size_t local = row0 + ry;
          half2 a01 = __float2half2_rn(0.f), b01 = a01;
          if (local < rows) {
            float m = mask ? mask[r0 + local] : 1.f;
            const half* p = pg + local * 4 * C; const half* g = p + 2 * C;
            uint2 pv = *reinterpret_cast<const uint2*>(p + c * 2);
            uint2 gv = *reinterpret_cast<const uint2*>(g + c * 2);
            float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv.x));
            float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv.y));
            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            a01 = __floats2half2_rn(p0.x * m * sigm(g0.x), p1.x * m * sigm(g1.x));
            b01 = __floats2half2_rn(p0.y * m * sigm(g0.y), p1.y * m * sigm(g1.y));
          }
          A01[ry][tx] = a01; B01[ry][tx] = b01;
        }
      }
      __syncthreads();
      size_t local = row0 + tx;
      if (local < rows) {
        unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
        size_t q = (size_t)i * np + (p - i * (unsigned)n);
        T* ap = a + (size_t)(c0 + ty * 2) * pairs + q;
        T* bp = b + (size_t)(c0 + ty * 2) * pairs + q;
        half2 a01[4], b01[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) { a01[m] = A01[tx][ty + m * 8]; b01[m] = B01[tx][ty + m * 8]; }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          size_t off = (size_t)(16 * m) * pairs;
          ap[off] = __low2half(a01[m]); ap[off + pairs] = __high2half(a01[m]);
          bp[off] = __low2half(b01[m]); bp[off + pairs] = __high2half(b01[m]);
        }
      }
      return;
    }
  } else {
    __shared__ float A[32][33], B[32][33];
    int c0 = blockIdx.y * 32, c = c0 + tx;
#pragma unroll
    for (int ry = ty; ry < 32; ry += 8) {
      size_t local = row0 + ry;
      float va = 0, vb = 0;
      if (local < rows && c < C) {
        float m = mask ? mask[r0 + local] : 1.f;
        const T* p = pg + local * 4 * C; const T* g = p + 2 * C;
        va = toF(p[c * 2]) * m * sigm(toF(g[c * 2]));
        vb = toF(p[c * 2 + 1]) * m * sigm(toF(g[c * 2 + 1]));
      }
      A[ry][tx] = va; B[ry][tx] = vb;
    }
    __syncthreads();
    size_t local = row0 + tx;
    if (local < rows) {
      unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
      size_t q = (size_t)i * np + (p - i * (unsigned)n);     // the padded (np x np) position
#pragma unroll
      for (int cy = ty; cy < 32; cy += 8) {
        int ch = c0 + cy;
        if (ch < C) {
          a[(size_t)ch * pairs + q] = fromF<T>(A[tx][cy]);
          b[(size_t)ch * pairs + q] = fromF<T>(B[tx][cy]);
        }
      }
    }
  }
}
#else
;
#endif
// center_norm over the channels of a (c, pairs) array -> row-major, 32 pairs a block.
template <class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST <= 64 && C_CONST > 0 ? 6 : C_CONST <= 256 && C_CONST > 0 ? 4 : C_CONST == 384 || C_CONST == 320 ? 3 : 2)
centerNormK(const float* __restrict__ prod, TO* __restrict__ out, size_t r0, size_t rows, int C, size_t pairs,
            const float* __restrict__ scale, const float* __restrict__ offset, int n, int np)
#if LF_OWN(5)
{
  extern __shared__ float T_[];
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  const int CC = C_CONST > 0 ? C_CONST : C;
  size_t i0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t local = i0 + tx;
  unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
  size_t at = (size_t)i * np + (p - i * (unsigned)n);
  float s = 0, ss = 0;
  if (local < rows) {
    const float* pr = prod + at + (size_t)ty * pairs;
    const size_t step = 8 * pairs;
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 8; ++k) {
        float v = pr[(size_t)k * step];
        T_[(ty + k * 8) * 33 + tx] = v;
        s += v; ss += v * v;
      }
    } else {
#pragma unroll 4
      for (int c = ty; c < CC; c += 8, pr += step) { float v = *pr; T_[c * 33 + tx] = v; s += v; ss += v * v; }
    }
  } else {
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 8; ++k) T_[(ty + k * 8) * 33 + tx] = 0.f;
    } else {
      for (int c = ty; c < CC; c += 8) T_[c * 33 + tx] = 0.f;
    }
  }
  if (CC >= 256) { ps[ty][tx] = s; pss[ty][tx] = ss; }
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    if (CC >= 256) {
#pragma unroll
      for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    } else {
#pragma unroll 8
      for (int c = 0; c < CC; ++c) { float v = T_[c * 33 + tx]; a += v; b += v * v; }
    }
    float m = a / CC; mean[tx] = m; float v = b / CC - m * m + 1e-5f; inv[tx] = rsqrtf(v <= 0.f ? 1e-5f : v);
  }
  __syncthreads();
  float m0 = mean[ty], m1 = mean[ty + 8], m2 = mean[ty + 16], m3 = mean[ty + 24];
  float iv0 = inv[ty], iv1 = inv[ty + 8], iv2 = inv[ty + 16], iv3 = inv[ty + 24];
  if (i0 + 32 <= rows) {
    TO *o0 = out + (i0 + ty) * CC, *o1 = o0 + 8 * CC, *o2 = o0 + 16 * CC, *o3 = o0 + 24 * CC;
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 32; ++k) {
        int c = tx + k * 32;
        float sc = __ldg(scale + c), of = __ldg(offset + c);
        const float* tc = T_ + c * 33 + ty;
        o0[c] = fromF<TO>((tc[0] - m0) * iv0 * sc + of);
        o1[c] = fromF<TO>((tc[8] - m1) * iv1 * sc + of);
        o2[c] = fromF<TO>((tc[16] - m2) * iv2 * sc + of);
        o3[c] = fromF<TO>((tc[24] - m3) * iv3 * sc + of);
      }
      return;
    } else {
#pragma unroll 4
      for (int c = tx; c < CC; c += 32) {
        float sc = __ldg(scale + c), of = __ldg(offset + c);
        const float* tc = T_ + c * 33 + ty;
        o0[c] = fromF<TO>((tc[0] - m0) * iv0 * sc + of);
        o1[c] = fromF<TO>((tc[8] - m1) * iv1 * sc + of);
        o2[c] = fromF<TO>((tc[16] - m2) * iv2 * sc + of);
        o3[c] = fromF<TO>((tc[24] - m3) * iv3 * sc + of);
      }
      return;
    }
  }
  if constexpr (C_CONST > 0) {
#pragma unroll
    for (int k = 0; k < C_CONST / 32; ++k) {
      int c = tx + k * 32;
      float sc = __ldg(scale + c), of = __ldg(offset + c);
#pragma unroll
      for (int ry = ty; ry < 32; ry += 8) {
        size_t lr = i0 + ry;
        if (lr < rows) out[lr * C_CONST + c] = fromF<TO>((T_[c * 33 + ry] - mean[ry]) * inv[ry] * sc + of);
      }
    }
    return;
  } else {
#pragma unroll 4
    for (int c = tx; c < CC; c += 32) {
      float sc = __ldg(scale + c), of = __ldg(offset + c);
#pragma unroll
      for (int ry = ty; ry < 32; ry += 8) {
        size_t lr = i0 + ry;
        if (lr < rows) out[lr * CC + c] = fromF<TO>((T_[c * 33 + ry] - mean[ry]) * inv[ry] * sc + of);
      }
    }
  }
}
#else
;
#endif
template <class TO>
inline void launchCenterNorm(const float* prod, TO* out, size_t r0, size_t rows, int C, size_t pairs,
                             const float* scale, const float* offset, int n, int np) {
  unsigned nb = (unsigned)((rows + 31) / 32);
  int smem = C * 33 * 4;
  auto run = [&](auto ctag) {
    constexpr int CC = decltype(ctag)::value;
    static LF_TLS int granted = 0;
    if (smem > granted) { smemAttr((centerNormK<TO, CC>), smem); granted = smem; }
    centerNormK<TO, CC><<<nb, dim3(32, 8), smem, STREAM>>>(prod, out, r0, rows, C, pairs, scale, offset, n, np);
  };
  switch (C) {
    case 64: run(std::integral_constant<int, 64>{}); return;
    case 128: run(std::integral_constant<int, 128>{}); return;
    case 256: run(std::integral_constant<int, 256>{}); return;
    case 320: run(std::integral_constant<int, 320>{}); return;
    case 384: run(std::integral_constant<int, 384>{}); return;
    case 448: run(std::integral_constant<int, 448>{}); return;
    case 512: run(std::integral_constant<int, 512>{}); return;
    default: run(std::integral_constant<int, 0>{}); return;
  }
}

// the same in two passes over prod (the statistics, then the normalised rows) when its C x 33 tile does not
// fit (IntelliFold-2's 512 channels on a T4: 67.5 KB)
template <class TO>
__global__ void centerNormStreamK(const float* prod, TO* out, size_t r0, size_t rows, int C, size_t pairs,
                                  const float* scale, const float* offset, int n, int np)
#if LF_OWN(0)
{
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  size_t i0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t local = i0 + tx;
  unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
  size_t at = (size_t)i * np + (p - i * (unsigned)n);
  float s = 0, ss = 0;
  if (local < rows) for (int c = ty; c < C; c += 8) { float v = prod[(size_t)c * pairs + at]; s += v; ss += v * v; }
  ps[ty][tx] = s; pss[ty][tx] = ss;
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    float m = a / C; mean[tx] = m; float v = b / C - m * m + 1e-5f; inv[tx] = rsqrtf(v <= 0.f ? 1e-5f : v);
  }
  __syncthreads();
  for (int ry = ty; ry < 32; ry += 8) {
    size_t lr = i0 + ry; if (lr >= rows) continue;
    unsigned q = (unsigned)(r0 + lr), qi = q / (unsigned)n;
    size_t qa = (size_t)qi * np + (q - qi * (unsigned)n);
    for (int c = tx; c < C; c += 32)
      out[lr * C + c] = fromF<TO>((prod[(size_t)c * pairs + qa] - mean[ry]) * inv[ry] * scale[c] + offset[c]);
  }
}
#else
;
#endif

inline LF_TLS bool TIGHT_STACK = false;          // the template stack on a trunk short of room (triangle, templateEmbedding)
constexpr size_t CHUNK = (size_t)64 << 20;   // elements in a chunk tensor
constexpr size_t NEVER_WHOLE = ~(size_t)0;     // (transition's rowsMost: always in chunks)
#include "fusedtriangle.cuh"
#include "fused256.cuh"
#include "../../ef2/src/trii8.cuh"
#include "triin80.cuh"
#include "triin128_i8.cuh"
#include "triin16_reg80.h"
#if LF_TRIIN16_REG80 && defined(LF_AF3_MAIN_TU)
#include "triin16_reg80_host.cuh"
#endif
#if LF_TRI8_WIDE_SM89 && defined(LF_AF3_MAIN_TU)
#include <cuda_fp8.h>
namespace tri8_sm89 {
struct Packed {
  wide_ada_slab::HeldSlab slab{};
  const half *wp = nullptr, *wgate = nullptr, *wgl = nullptr;
  int C = 0;
};
struct State {
  bool prepared = false;
  bool declined = false;
  bool hooked = false;
  std::map<std::string, Packed> cache;
};
inline State& state() {
  static LF_TLS State s;
  return s;
}
inline void clearCache(bool trimPoolAfter = false) {
  State& s = state();
  s.prepared = s.declined = false;
  wide_ada_slab::freeHeldSlabs([&](auto&& fn) {
    for (auto& [k, v] : s.cache) fn(v.slab);
  }, trimPoolAfter);
  s.cache.clear();
}
inline void decline() { clearCache(/*trimPoolAfter=*/true); state().declined = true; }
inline bool prepared() { return state().prepared; }
inline void prepareModel() {
  State& s = state();
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    s.hooked = true;
  }
  if (s.prepared || s.declined || capturingNow()) return;
  if (ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox() || INT8_HELD) return;
  auto smOk = [](int C) {
    if (C == 256) return smHolds(2, tri8::smem<256>());
    if (C == 320) return smHolds(2, tri8::smem<320>());
    if (C == 448) return smHolds(1, tri8::smem<448>());
    return false;
  };
  auto bytesOf = [](int C) -> size_t {
    if (C == 256) return wide_ada_slab::alignUp256(tri8::packedBytes<256>());
    if (C == 320) return wide_ada_slab::alignUp256(tri8::packedBytes<320>());
    if (C == 448) return wide_ada_slab::alignUp256(tri8::packedBytes<448>());
    return 0;
  };
  struct Target { std::string pre; int C; };
  std::vector<Target> targets;
  const std::string projSuffix = ".projection";
  for (const auto& [name, e] : M.index) {
    if (!weightOnDevice(name, e)) continue;
    if (name.size() <= projSuffix.size() ||
        name.compare(name.size() - projSuffix.size(), projSuffix.size(), projSuffix) != 0)
      continue;
    const std::string pre = name.substr(0, name.size() - projSuffix.size());
    if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0 ||
        pre.compare(0, 9, "affinity.") == 0) continue;
    if (!hasW(pre + ".gate") || !hasW(pre + ".gatingLinear")) continue;
    const size_t glLen = lenW(pre + ".gatingLinear");
    int C = 0;
    for (int cand : {256, 320, 448}) {
      if (glLen == (size_t)cand * (size_t)cand) { C = cand; break; }
    }
    if (!C || !smOk(C)) continue;
    if (lenW(pre + ".projection") != (size_t)2 * C * C ||
        lenW(pre + ".gate") != (size_t)2 * C * C)
      continue;
    targets.push_back({pre, C});
  }
  if (targets.empty()) { s.prepared = true; return; }
  size_t needBytes = 0;
  std::vector<std::string> cold;
  for (const Target& t : targets) {
    if (s.cache.find(t.pre) == s.cache.end()) {
      needBytes += bytesOf(t.C);
      cold.push_back(t.pre + ".projection");
      cold.push_back(t.pre + ".gate");
      cold.push_back(t.pre + ".gatingLinear");
    }
  }
  needBytes += coldHalfBytes(cold);
  if (needBytes > 0 && !roomFor(needBytes)) { decline(); return; }
  struct Rollback {
    bool committed = false;
    ~Rollback() { if (!committed) clearCache(/*trimPoolAfter=*/true); }
  } rb;
  bool packedAny = false;
  bool primed256 = false, primed320 = false, primed448 = false;
  for (const Target& t : targets) {
    const half* Wp = Wh(t.pre + ".projection");
    const half* Wgate = Wh(t.pre + ".gate");
    const half* Wgl = Wh(t.pre + ".gatingLinear");
    if (!Wp || !Wgate || !Wgl) { rb.committed = true; decline(); return; }
    auto it = s.cache.find(t.pre);
    if (it != s.cache.end() && it->second.wp == Wp && it->second.wgate == Wgate &&
        it->second.wgl == Wgl && it->second.C == t.C)
      continue;
    if (it != s.cache.end()) {
      wide_ada_slab::HeldSlab old = it->second.slab;
      s.cache.erase(it);
      wide_ada_slab::freeHeldSlabOne(old, false);
    }
    wide_ada_slab::HeldSlabGuard guard;
    if (!wide_ada_slab::allocHeldSlab(guard.slab, bytesOf(t.C))) { rb.committed = true; decline(); return; }
    if (t.C == 256) {
      if (!primed256) { tri8::primeSmem<P16, __nv_fp8_e4m3, 256>(); primed256 = true; }
      tri8::packDirect<256>(Wp, Wgate, Wgl, guard.slab.ptr);
    } else if (t.C == 320) {
      if (!primed320) { tri8::primeSmem<P16, __nv_fp8_e4m3, 320>(); primed320 = true; }
      tri8::packDirect<320>(Wp, Wgate, Wgl, guard.slab.ptr);
    } else {
      if (!primed448) { tri8::primeSmem<P16, __nv_fp8_e4m3, 448>(); primed448 = true; }
      tri8::packDirect<448>(Wp, Wgate, Wgl, guard.slab.ptr);
    }
    CK(cudaGetLastError());
    Packed p{};
    p.wp = Wp; p.wgate = Wgate; p.wgl = Wgl; p.C = t.C;
    auto inserted = s.cache.emplace(t.pre, p);
    if (inserted.second) inserted.first->second.slab = guard.release();
    packedAny = true;
  }
  if (packedAny) pdlMarkPack();
  rb.committed = true;
  s.prepared = true;
}
inline const unsigned char* lookup(const std::string& pre, int C) {
  const State& s = state();
  if (!s.prepared) return nullptr;
  const auto it = s.cache.find(pre);
  if (it == s.cache.end() || it->second.C != C) return nullptr;
  // Wh can allocate on a miss. During capture only inspect the mirrors prepared at load time.
  const auto same = [&](const char* suffix, const half* p) {
    const auto w = WH.find(pre + suffix);
    return w != WH.end() && w->second == p;
  };
  const Packed& p = it->second;
  if (!same(".projection", p.wp) || !same(".gate", p.wgate) || !same(".gatingLinear", p.wgl)) return nullptr;
  return p.slab.ptr;
}
}  // namespace tri8_sm89
#endif
template <class T, class PT = float>
__global__ void __launch_bounds__(256, 6)
gatedAddK(float* pair, const T* proj, const T* gate, size_t n)
#if LF_OWN(0)
{
  if constexpr (std::is_same_v<T, half> && std::is_same_v<PT, P16>) {
    if ((n & 7) == 0) {
      size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= (n >> 3)) return;
      uint4 p = reinterpret_cast<uint4*>(pair)[i], pr = reinterpret_cast<const uint4*>(proj)[i],
            gt = reinterpret_cast<const uint4*>(gate)[i];
      P162* pp = reinterpret_cast<P162*>(&p);
      const half2* pr2 = reinterpret_cast<const half2*>(&pr);
      const half2* gt2 = reinterpret_cast<const half2*>(&gt);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = p2f(pp[k]), a = __half22float2(pr2[k]), g = __half22float2(gt2[k]);
        pp[k] = f2p(x.x + a.x * sigm(g.x), x.y + a.y * sigm(g.y));
      }
      reinterpret_cast<uint4*>(pair)[i] = p;
      return;
    }
  } else if constexpr (std::is_same_v<T, half> && std::is_same_v<PT, float>) {
    if ((n & 3) == 0) {
      size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= (n >> 2)) return;
      float4 p = reinterpret_cast<float4*>(pair)[i];
      uint2 pr = reinterpret_cast<const uint2*>(proj)[i], gt = reinterpret_cast<const uint2*>(gate)[i];
      float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&pr.x)), a1 = __half22float2(*reinterpret_cast<const half2*>(&pr.y));
      float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gt.x)), g1 = __half22float2(*reinterpret_cast<const half2*>(&gt.y));
      p.x += a0.x * sigm(g0.x); p.y += a0.y * sigm(g0.y); p.z += a1.x * sigm(g1.x); p.w += a1.y * sigm(g1.y);
      reinterpret_cast<float4*>(pair)[i] = p;
      return;
    }
  }
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pairSt<PT>(pair, i, pairLd<PT>(pair, i) + toF(proj[i]) * sigm(toF(gate[i])));
}
#else
;
#endif
// ---- the pair's rows in either element type (PAIR16): a row's address, a LayerNorm of rows, a product added in
inline float* pairRow(float* pair, size_t row, int C) {
  return PAIR16 ? reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(pair) + row * C) : pair + row * C;
}
inline const float* pairRow(const float* pair, size_t row, int C) { return pairRow(const_cast<float*>(pair), row, C); }
// pair16[r] += h[r] for rows of C halves (the bf16 pair's row-direction grid output, after its f16 GEMM)
__global__ void __launch_bounds__(256, 6)
addHalfToBf16K(P16* pair, const half* h, size_t n8)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  uint4 p = reinterpret_cast<uint4*>(pair)[i], a = reinterpret_cast<const uint4*>(h)[i];
  P162* pp = reinterpret_cast<P162*>(&p); const half2* aa = reinterpret_cast<const half2*>(&a);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 x = p2f(pp[k]), y = __half22float2(aa[k]);
    pp[k] = f2p(x.x + y.x, x.y + y.y);
  }
  reinterpret_cast<uint4*>(pair)[i] = p;
}
#else
;
#endif
inline void rowOut16(const half* gathered, float* pair, size_t rows, int Wd, int C, const std::string& w, const char* via) {
  // (in chunks: a whole pass's product would be a pair-sized f16 tensor, the bytes the bf16 pair saves)
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / C));
  half* o = scratch<half>(via, per * C);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0);
    linear<half, half>(gathered + r0 * Wd, o, r, Wd, C, w);
    addHalfToBf16K<<<blocks(r * C / 8), 256, 0, STREAM>>>(reinterpret_cast<P16*>(pair) + r0 * C, o, r * C / 8);
  }
}
// LN of pair rows [r0, r0 + rows) into out (the pair f32 or, under PAIR16, bf16)
template <class TO>
inline void lnPairRows(const float* pair, size_t r0, TO* out, size_t rows, int C, const std::string& scale,
                       const std::string& offset) {
  WITH_PAIR_T(launchLayerNorm<PT, TO>(
    reinterpret_cast<const PT*>(pair) + r0 * C, out, rows, C, W(scale), W(offset)));
}
#ifndef LF_GRID_DIRECT
#define LF_GRID_DIRECT 1
#endif
// Fused transposed pair LayerNorm for streamNorm column gridAttention:
// out[(rl * n + j) * C + c] = LN(pair[(j * n + r0 + rl) * C + c]).
// Eliminates the gatherTransposedK pass and grid.act32 temp buffer (sm_75-safe).
template <class PT, class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST >= 384 ? 4 : 8)
lnPairRowsTransposedK(const PT* __restrict__ pair, TO* __restrict__ out, int n, int C, size_t r0, size_t rows,
                      const float* __restrict__ scale, const float* __restrict__ offset)
#if LF_OWN(5)
{
  const size_t idx = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const size_t total = rows * (size_t)n;
  if (idx >= total) return;
  const int lane = threadIdx.x & 31;
  size_t rl, j;
  if (total <= 0xffffffffull) {
    const unsigned u = (unsigned)idx, nu = (unsigned)n;
    rl = u / nu; j = u - rl * nu;
  } else {
    rl = idx / (size_t)n; j = idx - rl * (size_t)n;
  }
  const size_t srcRow = j * (size_t)n + (r0 + rl);
  if constexpr (C_CONST > 0) {
    constexpr int K = C_CONST / 32;
    const PT* x = pair + srcRow * C_CONST;
    TO* y = out + idx * C_CONST;
    constexpr int VEC = std::is_same_v<PT, float>
                          ? ((K % 4 == 0) ? 4 : (K % 2 == 0) ? 2 : 1)
                          : ((K % 8 == 0) ? 8 : (K % 4 == 0) ? 4 : (K % 2 == 0) ? 2 : 1);
    if constexpr (VEC >= 2) {
      constexpr int KK = K / VEC;
      using InVT = std::conditional_t<std::is_same_v<PT, float>,
                     std::conditional_t<VEC == 4, float4, float2>,
                     std::conditional_t<VEC == 8, uint4, std::conditional_t<VEC == 4, uint2, uint32_t>>>;
      float xv[K], s = 0.f, ss = 0.f;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const int ch = (lane + 32 * kk) * VEC;
        const InVT w = __ldg(reinterpret_cast<const InVT*>(x + ch));
        if constexpr (std::is_same_v<PT, float>) {
          const float* wf = reinterpret_cast<const float*>(&w);
#pragma unroll
          for (int e = 0; e < VEC; ++e) { const float v = wf[e]; xv[kk * VEC + e] = v; s += v; ss += v * v; }
        } else {
          const PT* wp = reinterpret_cast<const PT*>(&w);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e) {
            const float2 f = ld2f(wp + 2 * e);
            xv[kk * VEC + 2 * e] = f.x; xv[kk * VEC + 2 * e + 1] = f.y;
            s += f.x + f.y; ss += f.x * f.x + f.y * f.y;
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      const float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const int ch = (lane + 32 * kk) * VEC;
        if constexpr (std::is_same_v<TO, half>) {
          using OutVT = std::conditional_t<VEC == 8, uint4, std::conditional_t<VEC == 4, uint2, uint32_t>>;
          OutVT ov;
          half2* oh = reinterpret_cast<half2*>(&ov);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e) {
            const int idx0 = kk * VEC + 2 * e;
            const float a = (xv[idx0] - mean) * inv * __ldg(scale + ch + 2 * e) + __ldg(offset + ch + 2 * e);
            const float b = (xv[idx0 + 1] - mean) * inv * __ldg(scale + ch + 2 * e + 1) + __ldg(offset + ch + 2 * e + 1);
            oh[e] = __floats2half2_rn(a, b);
          }
          *reinterpret_cast<OutVT*>(y + ch) = ov;
        } else {
#pragma unroll
          for (int e = 0; e < VEC; ++e)
            y[ch + e] = fromF<TO>((xv[kk * VEC + e] - mean) * inv * __ldg(scale + ch + e) + __ldg(offset + ch + e));
        }
      }
      return;
    }
    float xv[K], s = 0.f, ss = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = toF(x[lane + k * 32]);
#pragma unroll
    for (int k = 0; k < K; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    const float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const int c = lane + k * 32;
      xv[k] = (xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) y[lane + k * 32] = fromF<TO>(xv[k]);
    return;
  }
  const PT* x = pair + srcRow * C;
  TO* y = out + idx * C;
  float s = 0.f, ss = 0.f;
  for (int c = lane; c < C; c += 32) { const float v = toF(x[c]); s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  const float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32)
    y[c] = fromF<TO>((toF(x[c]) - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
}
#else
;
#endif
template <class PT, class TO>
inline void launchLnPairRowsTransposed(const PT* pair, TO* out, int n, int C, size_t r0, size_t rows,
                                       const float* scale, const float* offset) {
  const unsigned nb = (unsigned)((rows * (size_t)n + 7) / 8);
  switch (C) {
    case 64:  lnPairRowsTransposedK<PT, TO, 64><<<nb, 256, 0, STREAM>>>(pair, out, n, 64, r0, rows, scale, offset); return;
    case 128: lnPairRowsTransposedK<PT, TO, 128><<<nb, 256, 0, STREAM>>>(pair, out, n, 128, r0, rows, scale, offset); return;
    case 192: lnPairRowsTransposedK<PT, TO, 192><<<nb, 256, 0, STREAM>>>(pair, out, n, 192, r0, rows, scale, offset); return;
    case 256: lnPairRowsTransposedK<PT, TO, 256><<<nb, 256, 0, STREAM>>>(pair, out, n, 256, r0, rows, scale, offset); return;
    case 320: lnPairRowsTransposedK<PT, TO, 320><<<nb, 256, 0, STREAM>>>(pair, out, n, 320, r0, rows, scale, offset); return;
    case 384: lnPairRowsTransposedK<PT, TO, 384><<<nb, 256, 0, STREAM>>>(pair, out, n, 384, r0, rows, scale, offset); return;
    case 448: lnPairRowsTransposedK<PT, TO, 448><<<nb, 256, 0, STREAM>>>(pair, out, n, 448, r0, rows, scale, offset); return;
    case 512: lnPairRowsTransposedK<PT, TO, 512><<<nb, 256, 0, STREAM>>>(pair, out, n, 512, r0, rows, scale, offset); return;
    default:  lnPairRowsTransposedK<PT, TO, 0><<<nb, 256, 0, STREAM>>>(pair, out, n, C, r0, rows, scale, offset); return;
  }
}
template <class TO>
inline void lnPairRowsTransposed(const float* pair, TO* out, int n, int C, size_t r0, size_t rows,
                                 const std::string& scale, const std::string& offset) {
  if (PAIR16)
    launchLnPairRowsTransposed<P16, TO>(reinterpret_cast<const P16*>(pair), out, n, C, r0, rows, W(scale), W(offset));
  else
    launchLnPairRowsTransposed<float, TO>(pair, out, n, C, r0, rows, W(scale), W(offset));
}
// pair rows [r0, r0 + rows) += X W: the GEMM's own beta into an f32 pair, an f16 product and an add into a bf16 one
// (via: that product's scratch, of X's OWN family - another family's may share X's slot)
template <class T>
inline void linearIntoPairRows(const T* X, float* pair, size_t r0, size_t rows, int in, int C, const std::string& w, const char* via = "grid.out16") {
  if constexpr (std::is_same_v<T, half>) if (PAIR16) { rowOut16(X, pairRow(pair, r0, C), rows, in, C, w, via); return; }
  needF32Pair("a precise-path product into the pair");
  linear<T, float>(X, pair + r0 * C, rows, in, C, w, false, 1.f);
}

// The 256-channel pair track's fused kernels (fused256.cuh, ESMFold2's): af3's at 128 channels hold
// a whole output tile or weight on the chip, which at 256 is past the registers and shared memory a block
// gets; these stream their weights in narrower steps, two blocks an SM. Below ~80 tokens their tiles leave
// the device idle (ESMFold2's measurement), and a T4's 64 KB fits none of them.
constexpr int FUSED_WIDE_MIN_TOKENS = 80;
namespace glu80 {     // (glu80.cuh, included below)
bool triWide(const float* pair, const float* mask, const float* scale, const float* offset, const half* Wp, const half* Wgate, const half* Wl,
             uint8_t* a8, uint8_t* b8, half* t2, int n, int np, size_t cs, int C, bool T);
}
// ...and at OpenDDE's 384 and IntelliFold-2's 512 too, now. They fit one block an SM there and once lost to the unfused
// path (262 tokens: trunk 2160 against 1925 ms, 3360 against 2821); re-measured 2026-10-07 on the kernels as they stand,
// each wins on its own - see dev/af3.md, "The wider pair tracks" (the unfused arm removed in 40aeaf6)
constexpr size_t wideUpFitsSmem(int C) {
  return C == 384 ? transitionUpSmem<384, 8, 16, 4>()
       : C == 512 ? transitionUpSmem<512, 8, 16, 8>() : transitionUpSmem<256, 8>();
}
inline bool wideFits(int C) {
  return (C == 256 || C == 384 || C == 512) && fitsSmem(wideUpFitsSmem(C));
}
// ...and the TRIANGLE's two at 128 channels, where the 128-channel fused kernels do not fit (a T4's 64 KB: the
// output kernel holds the whole 128 x 128 weight, 71 KB, where these stream it 16 columns a stage, ~35 KB)
// the input kernel's forms: 8 warps holding all their rows, else 16 warps norming their rows 32 at a time
// (TRIIN_ROUNDED: a T4 at 256 channels, where 8 warps' rows are 67.6 KB), else 4 warps. A row's
// arithmetic does not depend on the form, so all three are byte-identical.
// TRIIN_TWO_TILES (a form's tag, not a warp count): 4 warps of two 16-row tiles each - 8 warps' 128 rows, shared
// memory and grid, each weight fragment feeding two MMAs (the kernel is shared-memory bound: dev/ef2.md,
// 742 -> 714 ms of ESMFold2's 988-token fold). Where an SM holds two of its blocks, at 256 channels
constexpr int TRIIN_ROUNDED = 16, TRIIN_XROUNDS = 8, TRIIN_TWO_TILES = 2;
constexpr int triInWarpsOf(int form) { return form == TRIIN_TWO_TILES ? 4 : form; }
constexpr int triInRowsOf(int form) { return form == TRIIN_TWO_TILES ? 128 : 16 * form; }
constexpr size_t wideTriInSmemW(int C, int warps) {
  return warps == TRIIN_ROUNDED ? triIn256Smem<__nv_bfloat16>(C, warps, TRIIN_XROUNDS)
       : warps == TRIIN_TWO_TILES ? triIn256Smem<__nv_bfloat16>(C, 8) : triIn256Smem<__nv_bfloat16>(C, warps);
}
inline int wideTriInWarps(int C) {
  // (measured on a Colab T4: at 256 channels the rounded form is 1768 -> 1477 ms of protenix2's input kernel
  // against the 4-warp one; at 128, where 8 warps fit, 428 -> 420 against them - so only where 8 do not fit,
  // and an L4, unmeasured, keeps its 8)
  // (past 256 channels 8 warps' rows are one block an SM - ~100 KB at 384, 133 at 512 - and 4 are faster on an A100:
  // OpenDDE's trunk 1476 -> 1449 ms at 261 tokens, IntelliFold-2's 2323 -> 2301; level at 256)
  if (C > 256) return 4;
  if (fitsSmem(wideTriInSmemW(C, 8))) {
    int dev, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    if ((size_t)perSm >= 2 * (wideTriInSmemW(C, 8) + 1024)) return TRIIN_TWO_TILES;
    // one 8-warp block an SM (~100 KB at 256 channels: an RTX PRO 6000): the rounded form fits two - measured there
    // through ESMFold2's same kernel, 457 -> 428 ms at 988 tokens and 4490 -> 3882 at 2,964 (ef2/src/fused256.cuh)
    if (C == 256 && fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED))) return TRIIN_ROUNDED;
    // a T4 at 128 channels (one 8-warp block an SM): the rounded form's 16 warps, re-measured on a Colab T4 (AF3, 5CAJ
    // 261 tokens, two alternating profiles against the unchanged fused transition): 1.169x -> 1.060x its time, PDB
    // byte-identical - not the 2% recorded above; the two-tile form 1.30x
    if (ccMajor() < 8 && fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED))) return TRIIN_ROUNDED;
    return 8;
  }
  return fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED)) ? TRIIN_ROUNDED : 4;
}
#include "triin256_ldgb.h"
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
#include "triin256_ldgb_host.cuh"
#endif
// (the output kernel as triangleOutRun launches it: the bf16 tile at 16-column stages, either product type)
inline size_t wideTriOutSmemReal(int C) {
  auto at = [](auto width) {
    constexpr int CC = decltype(width)::value;
    return std::max(triangleOutSmem<CC, 4, __nv_bfloat16, 16, __nv_bfloat16>(), triangleOutSmem<CC, 4, __nv_bfloat16, 16, float>());
  };
  switch (C) {
    case 64: return at(std::integral_constant<int, 64>{});
    case 128: return at(std::integral_constant<int, 128>{});
    case 320: return at(std::integral_constant<int, 320>{});
    case 384: return at(std::integral_constant<int, 384>{});
    case 448: return at(std::integral_constant<int, 448>{});
    case 512: return at(std::integral_constant<int, 512>{});
    default: return at(std::integral_constant<int, 256>{});
  }
}
inline size_t wideTriFitsSmem(int C) { return std::max(wideTriInSmemW(C, 4), wideTriOutSmemReal(C)); }
template <class F> void wideWidth256(int C, F f) {
  if (C == 128) f(std::integral_constant<int, 128>{});
  else f(std::integral_constant<int, 256>{});
}
template <class F> void wideTriWidths(int C, F f) {
  switch (C) {
    case 128: f(std::integral_constant<int, 128>{}); break;
    case 256: f(std::integral_constant<int, 256>{}); break;
    case 320: f(std::integral_constant<int, 320>{}); break;
    case 384: f(std::integral_constant<int, 384>{}); break;
    case 448: f(std::integral_constant<int, 448>{}); break;
    case 512: f(std::integral_constant<int, 512>{}); break;
    default: fprintf(stderr, "wideTriWidths: unexpected width %d\n", C); lfExit(1);
  }
}
template <class F> void wideUpWidths(int C, F f) {
  switch (C) {
    case 256: f(std::integral_constant<int, 256>{}); break;
    case 384: f(std::integral_constant<int, 384>{}); break;
    case 512: f(std::integral_constant<int, 512>{}); break;
    default: fprintf(stderr, "wideUpWidths: unexpected width %d\n", C); lfExit(1);
  }
}
template <class F> void wideWidth(int C, F f) {
  switch (C) {
    case 64: f(std::integral_constant<int, 64>{}); break;
    case 128: f(std::integral_constant<int, 128>{}); break;
    case 320: f(std::integral_constant<int, 320>{}); break;
    case 384: f(std::integral_constant<int, 384>{}); break;
    case 448: f(std::integral_constant<int, 448>{}); break;
    case 512: f(std::integral_constant<int, 512>{}); break;
    default: f(std::integral_constant<int, 256>{});
  }
}
template <int CC = 256, class F> void wideWarps(int C, F f) {
  if constexpr (CC > 256) {
    f(std::integral_constant<int, 4>{});
  } else {
    int w = wideTriInWarps(C);
    if (w == 8) f(std::integral_constant<int, 8>{});
    else if (w == TRIIN_TWO_TILES) f(std::integral_constant<int, TRIIN_TWO_TILES>{});
    else if (w == TRIIN_ROUNDED) f(std::integral_constant<int, TRIIN_ROUNDED>{});
    else f(std::integral_constant<int, 4>{});
  }
}
// triIn256K's template for a warp count (the rounded form at TRIIN_ROUNDED)
#if LF_TRIM16_SM89
template <int CC, int WI, class TA, class PT = float, bool TRIM16 = false> constexpr auto triIn256For() {
#if LF_TRICONTRACT_H16_SM12 || LF_TRICONTRACT_H16_SM86
  if constexpr (WI == TRIIN_ROUNDED) return triIn256K<CC, WI, TA, TRIIN_XROUNDS, false, PT, 1, triInDefaultMinB(CC, WI, TRIIN_XROUNDS, 1), half, false, TRIM16>;
  else if constexpr (WI == TRIIN_TWO_TILES) return triIn256K<CC, 4, TA, 1, false, PT, 2, triInDefaultMinB(CC, 4, 1, 2), half, false, TRIM16>;
  else return triIn256K<CC, WI, TA, 1, false, PT, 1, triInDefaultMinB(CC, WI, 1, 1), half, false, TRIM16>;
#else
  if constexpr (WI == TRIIN_ROUNDED) return triIn256K<CC, WI, TA, TRIIN_XROUNDS, false, PT, 1, triInDefaultMinB(CC, WI, TRIIN_XROUNDS, 1), half, TRIM16>;
  else if constexpr (WI == TRIIN_TWO_TILES) return triIn256K<CC, 4, TA, 1, false, PT, 2, triInDefaultMinB(CC, 4, 1, 2), half, TRIM16>;
  else return triIn256K<CC, WI, TA, 1, false, PT, 1, triInDefaultMinB(CC, WI, 1, 1), half, TRIM16>;
#endif
}
#else
template <int CC, int WI, class TA, class PT = float> constexpr auto triIn256For() {
  if constexpr (WI == TRIIN_ROUNDED) return triIn256K<CC, WI, TA, TRIIN_XROUNDS, false, PT>;
  else if constexpr (WI == TRIIN_TWO_TILES) return triIn256K<CC, 4, TA, 1, false, PT, 2>;
  else return triIn256K<CC, WI, TA, 1, false, PT>;
}
#endif
inline bool bf16Tensor() {         // bf16 MMA: Ampere on (a T4's contraction stays f16 into f32)
  static LF_TLS int major = ccMajor();
  return major >= 8;
}
#if defined(LF_AF3_MAIN_TU)
#include "triinh16host.cuh"
#endif
#include "mx8triin12.h"
#if LF_MXFP8_TRIIN_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8triin12host.cuh"
#include "chai_triout12host.cuh"
#endif
#include "mx8touttin12.h"
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8touttin12host.cuh"
#endif
#include "mx8grid12.h"
#if LF_WIDE_F8L128_SM12 && !LF_WIDE_F8_MODELS_SM12 && defined(LF_AF3_MAIN_TU)
namespace mx8g12 { inline LF_TLS int jobF8Width = 0; }
#endif
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8grid12host.cuh"
#endif
#include "f8wide12_sm12.h"
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "f8wide12_sm12host.cuh"
#endif
#include "gridin16_sm12.h"
#if LF_GRIDIN16_TMA_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "gridin16_sm12host.cuh"
#endif
#include "mx8gout12.h"
#if LF_MXFP8_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8gout12host.cuh"
#endif
#include "goutgin12.h"
// One gate for the plan, its callers and the split driver's explicit instantiation.
// The strip path uses the Q16 bias kernel and the L128 attention readiness probe.
#if LF_GRID_STRIP12 && LF_GRID_IN_P12_Q16 && LF_F8L128_SM12 && LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#define LF_GRID_STRIP12_HOST 1
#else
#define LF_GRID_STRIP12_HOST 0
#endif
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "goutgin12host.cuh"
#endif
#include "goutgin8h12.h"
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "goutgin8h12host.cuh"
#endif
#include "triattn128_sm12.h"
#if LF_TRIATTN128_SM12 && defined(LF_AF3_MAIN_TU)
#include "triattn128_sm12host.cuh"
#endif

#include "tricontract.cuh"
#include "trimul_chroute_q4.h"
#if LF_TRICONTRACT_H16_SM12
#include "th16h.cuh"        // (sm_120 --approx: the bf16 contraction on TMA + f16 MMAs, the scale hoisted into triIn256K)
#endif
#if LF_TRICONTRACT_H16_SM86
#include "th16_sm86.h"      // (sm_86/sm_89 --approx: CuBeans-evolved 4-CTA/SM HMMA.16816.F16 contraction + fused toutTin OSC)
namespace th16_sm86_host {
inline unsigned* acquire() {
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  static LF_TLS unsigned* ovf = nullptr;
  if (!ovf) {
    if (capturingNow()) return nullptr;
    ovf = fl90::pvOvfDev();
  }
  return ovf;
}
inline const float* scales(const float* lnS, const float* lnO, const half* Wp, int C) {
  static LF_TLS std::map<const half*, float*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& [k, v] : cache) CK(cudaFreeAsync(v, STREAM)); cache.clear(); });
    hooked = true;
  }
  auto it = cache.find(Wp);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  float* sc = poolAllocT<float>((size_t)5 * C);
  int* sh = reinterpret_cast<int*>(sc + 3 * C);
  th16_sm86::launchScales(lnS, lnO, Wp, C, sc, sh, STREAM);
  CK(cudaGetLastError());
  return cache[Wp] = sc;
}
inline bool ensureTriInAttr(bool pair16) {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  constexpr size_t smIn = wideTriInSmemW(128, TRIIN_TWO_TILES);
  if (pair16) {
    static LF_TLS int attrDev16 = -1;
    if (attrDev16 == dev) return true;
    if (capturingNow()) return false;
    smemAttr((triIn256K<128, 4, half, 1, false, P16, 2, 4, half, true>), (int)smIn);
    attrDev16 = dev;
    return true;
  } else {
    static LF_TLS int attrDev32 = -1;
    if (attrDev32 == dev) return true;
    if (capturingNow()) return false;
    smemAttr((triIn256K<128, 4, half, 1, false, float, 2, 4, half, true>), (int)smIn);
    attrDev32 = dev;
    return true;
  }
}
inline const float* plan(int np, size_t cs, int C, const float* lnS, const float* lnO, const half* Wp,
                         const void* a, const void* b, const void* p, unsigned** ovf) {
  const int cc = ccOf();
  if (!lfmath::allowApprox() || !haccAllowed() || !th16_sm86::admits(cc)) return nullptr;
  if (np < 256 || np > th16_sm86::MAX_NP || (np & 7) || cs != (size_t)np * np || C < 1 || C > 65535) return nullptr;
  if (((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) return nullptr;
  if (!th16_sm86::ready(cc, capturingNow())) return nullptr;
  if (!ensureTriInAttr(PAIR16)) return nullptr;
  unsigned* o = acquire();
  if (!o) return nullptr;
  const float* sc = scales(lnS, lnO, Wp, C);
  if (!sc) return nullptr;
  fl90::PV_HACC_USED = true;
  *ovf = o;
  return sc;
}
}  // namespace th16_sm86_host
#endif
#include "triingemm.cuh"
#include "widei8_80.cuh"
#ifndef LF_UP_PAGE_SM89
#define LF_UP_PAGE_SM89 1
#endif
namespace widegemm80 {
#if LF_UP_PAGE_SM89 == 2 && defined(LF_AF3_MAIN_TU) && !LF_WIDE_H16_SM89 && !LF_PAIR_FP16
// LF_UP_PAGE_SM89=2: the down projection by pages too, with the bytes of the one cublasGemmEx call over the chunk.
// cuBLAS picks its kernel by the row count, and its bf16 kernels sum k in different orders (the "sliced1x2" ones in
// two f32 accumulators over alternate 32-wide slices, "sliced1x4" in four over 16-wide slices, the six others tried
// in one), so a page through cublasGemmEx can round differently from the chunk. A page keeps the chunk's bytes when
// it runs the algorithm cuBLAS takes for the whole chunk and that is one kernel. The whole chunk's algorithm is asked
// for as cublasGemmEx asks (cuBLASLt's API trace of this binary: one result, the handle's 64 MiB of workspace,
// 16-byte alignment, no Gaussian implementations). Taken: only algorithm 30 on a sliced1x2 tile without split-K or
// workspace, which is what was compared (L40, cuBLAS 12.8.4, 448 x 1792 and 320 x 1280: pages of 4,544 to 27,300
// rows against whole calls of 160,000 to 1,000,000 rows, no difference). Null: no such plan for this chunk; the
// caller keeps the one call. Both what cublasGemmEx asks and what an algorithm number means are that library's, so
// another cuBLAS gets no plan: --define=LF_UP_PAGE_CUBLAS=<its version number> (0: any) after a byte gate on it.
#ifndef LF_UP_PAGE_CUBLAS
#define LF_UP_PAGE_CUBLAS 120804
#endif
struct DownPages { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b[2], c[2]; cublasLtMatmulAlgo_t algo; bool ok; };
LF_ONCE_P const DownPages* transDownPages(int C, int I, size_t r, size_t page, size_t last, const void* Wd, const void* X, const void* Y)
#if LF_BODY_P
{
  if (r > (size_t)INT_MAX || (((uintptr_t)Wd | (uintptr_t)X | (uintptr_t)Y) & 15) != 0 || (C & 7) != 0 || (I & 7) != 0) { return nullptr; }
  static const bool lib = LF_UP_PAGE_CUBLAS == 0 || cublasLtGetVersion() == (size_t)LF_UP_PAGE_CUBLAS;
#ifdef LF_UP_PAGE_LOG                                                          // (-DLF_UP_PAGE_LOG: why a chunk keeps its one call)
  static const bool told = [] {                                               // (the library check, once a process)
    if (!lib) {
      fprintf(stderr, "up-page: cuBLAS %zu is not LF_UP_PAGE_CUBLAS=%zu, every chunk keeps its one down call\n",
              cublasLtGetVersion(), (size_t)LF_UP_PAGE_CUBLAS);
    }
    return true;
  }();
  (void)told;
#endif
  if (!lib) { return nullptr; }
  static LF_TLS std::map<std::tuple<int, int, size_t>, DownPages> plans;      // (by shape, never by address)
  static LF_TLS cublasLtMatmulDesc_t op = nullptr;
  const auto key = std::make_tuple(C, I, r);
  auto it = plans.find(key);
  if (it == plans.end()) {
    if (capturingNow()) { return nullptr; }                                   // (no new plan inside a capture)
    const cublasLtHandle_t lt = (cublasLtHandle_t)H;
    if (!op) { CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F)); }
    DownPages pl{};
    pl.op = op;
    cublasLtMatrixLayout_t wb, wc;
    CB(cublasLtMatrixLayoutCreate(&pl.a, CUDA_R_16BF, C, I, C));
    CB(cublasLtMatrixLayoutCreate(&wb, CUDA_R_16BF, I, r, I));
    CB(cublasLtMatrixLayoutCreate(&wc, CUDA_R_16BF, C, r, C));
    // (the handle's workspace is the 64 MiB that af3.cu and side_stream.h give it; a handle without one asks with 4 MiB)
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    const uint64_t ws = (uint64_t)64 << 20, mask = ~((uint64_t)1 << 32);
    const uint32_t al = 16;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al, sizeof(al)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al, sizeof(al)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al, sizeof(al)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al, sizeof(al)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_IMPL_MASK, &mask, sizeof(mask)));
    cublasLtMatmulHeuristicResult_t res{}; int got = 0;
    pl.ok = cublasLtMatmulAlgoGetHeuristic(lt, op, pl.a, wb, wc, wc, pref, 1, &res, &got) == CUBLAS_STATUS_SUCCESS && got == 1 &&
            res.state == CUBLAS_STATUS_SUCCESS && res.workspaceSize == 0;
    CB(cublasLtMatmulPreferenceDestroy(pref)); CB(cublasLtMatrixLayoutDestroy(wb)); CB(cublasLtMatrixLayoutDestroy(wc));
    if (pl.ok) {
      int id = -1, tile = 0, splitk = 0; uint32_t red = 1; size_t sz;
      pl.ok = cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz) == CUBLAS_STATUS_SUCCESS &&
              id == 30 && splitk == 1 && red == CUBLASLT_REDUCTION_SCHEME_NONE &&
              (tile == CUBLASLT_MATMUL_TILE_64x128 || tile == CUBLASLT_MATMUL_TILE_128x64 || tile == CUBLASLT_MATMUL_TILE_256x64);
    }
    const size_t rows[2] = {page, last};
    for (int k = 0; k < 2 && pl.ok; ++k) {
      CB(cublasLtMatrixLayoutCreate(&pl.b[k], CUDA_R_16BF, I, rows[k], I));
      CB(cublasLtMatrixLayoutCreate(&pl.c[k], CUDA_R_16BF, C, rows[k], C));
      cublasLtMatmulHeuristicResult_t ck{};
      pl.ok = cublasLtMatmulAlgoCheck(lt, op, pl.a, pl.b[k], pl.c[k], pl.c[k], &res.algo, &ck) == CUBLAS_STATUS_SUCCESS &&
              ck.state == CUBLAS_STATUS_SUCCESS && ck.workspaceSize == 0;
    }
#ifdef LF_UP_PAGE_LOG                                                          // (each chunk shape once: paged, or what cuBLAS answered)
    {
      int id = -1, tile = -1, splitk = -1; uint32_t red = ~0u; size_t sz;
      if (got == 1) {
        cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
        cublasLtMatmulAlgoConfigGetAttribute(&res.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz);
      }
      fprintf(stderr, "up-page: C=%d I=%d rows=%zu %s; the chunk's answer: got %d, state %d, workspace %zu, algorithm %d, "
                      "tile %d, split-K %d, reduction %d\n", C, I, r, pl.ok ? "paged" : "keeps its one call", got, (int)res.state,
              res.workspaceSize, id, tile, splitk, (int)red);
    }
#endif
    pl.algo = res.algo;
    if (!pl.ok) {                                                             // (the entry alone is kept, one a shape)
      CB(cublasLtMatrixLayoutDestroy(pl.a));
      for (int k = 0; k < 2; ++k) {
        if (pl.b[k]) { CB(cublasLtMatrixLayoutDestroy(pl.b[k])); }
        if (pl.c[k]) { CB(cublasLtMatrixLayoutDestroy(pl.c[k])); }
      }
      pl = DownPages{};
    }
    it = plans.emplace(key, pl).first;
  }
  return it->second.ok ? &it->second : nullptr;
}
#else
;
#endif
#endif
// Wide pair transition (C in {320, 448} on all non-Hopper sm_80+; C = 384 on RTX 30, 512 on RTX 30 and 50: useTransition).
LF_ONCE_P bool runTransition(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre,
                          bool neverWhole, size_t rowsMost)
#if LF_BODY_P
{
#if LF_WIDEGEMM80
  if (!useTransition(C, I, rows)) return false;
#if LF_TRANSDOWN_H16_SM12 && LF_TRANSDOWN_H16_C384_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
  if (C == 384 && ccOf() != 86) {
    if (I < 64 || (I & 63) != 0 ||
        pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0 ||
        (reinterpret_cast<uintptr_t>(dst) & 15) != 0 ||
        lenW(pre + ".transition2") != (size_t)I * (size_t)C ||
        !h16KernReady<transDownGemm80K>() || !h16KernReady<transUpGemm80K<384, half, TRANS_UP_H16>>()) {
      return false;
    }
  }
#endif
  const half* Wg = transUpWeights(Wh(pre + ".transition1"), C, I);
  // Budget accounts for BOTH gated [r, I] and xLn [r, C] (C = I/4 -> +25% of gated).
  const size_t budget = widei8::transitionBudget(rows, rowsMost, C, (size_t)(I + C), neverWhole, CHUNK / 2, {"tr.gated", "tr.gatedbf", "tr.wg80ln"});
  const size_t budgetRows = budget / (size_t)(I + C);
#if LF_WIDE_I8_80
  const size_t rowsPer = (widei8::ampere80() && rows <= budgetRows) ? rows : std::max<size_t>(128, budgetRows / 128 * 128);
#else
  const size_t rowsPer = std::max<size_t>(128, budgetRows / 128 * 128);
#endif
  const size_t allocRows = std::min(rowsPer, rows);
  P16* gated = scratch<P16>("tr.gatedbf", allocRows * (size_t)I);
  half* xLn = scratch<half>("tr.wg80ln", allocRows * (size_t)C);
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
#if LF_TRANSDOWN_H16_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
  unsigned* tdOvf = nullptr;
  const half* tdWd = nullptr;
  const std::string t2w = pre + ".transition2";
#if LF_TRANSDOWN_H16_C384_SM12
  const bool tdWidthOk = (C == 320 || C == 384 || C == 448 || C == 512);
#else
  const bool tdWidthOk = (C == 320 || C == 448 || C == 512);
#endif
  if (I >= 64 && (I & 63) == 0 && tdWidthOk &&
      (ccOf() == 120 || ccOf() == 121 || (LF_WIDE_H16_SM89 && ccOf() == 89)) && lfmath::allowApprox() && haccAllowed() &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(gated)) & 15) == 0 &&
      lenW(t2w) == (size_t)I * (size_t)C && h16KernReady<transDownGemm80K>()) {
    const bool upReady = (C == 320) ? h16KernReady<transUpGemm80K<320, half, TRANS_UP_H16>>()
#if LF_TRANSDOWN_H16_C384_SM12
                       : (C == 384) ? h16KernReady<transUpGemm80K<384, half, TRANS_UP_H16>>()
#endif
                       : (C == 448) ? h16KernReady<transUpGemm80K<448, half, TRANS_UP_H16>>()
                                    : h16KernReady<transUpGemm80K<512, half, TRANS_UP_H16>>();
    const size_t maxRowTiles = (allocRows + 127) / 128;
    const size_t maxN = (size_t)std::max(I >> 6, (C + 127) >> 7);
    if (upReady && (maxRowTiles <= 65535 || maxRowTiles * maxN <= (size_t)INT_MAX)) {
      tdWd = packedH16Weights(Wh(t2w), I, C);
      if (tdWd) tdOvf = f8a::pvHaccAcquire();
    }
  }
#if LF_TRANSDOWN_H16_C384_SM12
  if (C == 384 && ccOf() != 86 && !tdOvf) return false;
#endif
#endif
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    const size_t r = std::min(rowsPer, rows - r0);
    const float* xRow = pairRow(x, r0, C);
#if LF_TRANSDOWN_H16_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
    if (tdOvf) {
      float* dstRow = pairRow(dst, r0, C);
      if (C == 320)      launchTransUpDownH16Chunk<320>(xRow, dstRow, sc, of, Wg, tdWd, xLn, gated, r, I, tdOvf);
#if LF_TRANSDOWN_H16_C384_SM12
      else if (C == 384) launchTransUpDownH16Chunk<384>(xRow, dstRow, sc, of, Wg, tdWd, xLn, gated, r, I, tdOvf);
#endif
      else if (C == 448) launchTransUpDownH16Chunk<448>(xRow, dstRow, sc, of, Wg, tdWd, xLn, gated, r, I, tdOvf);
      else               launchTransUpDownH16Chunk<512>(xRow, dstRow, sc, of, Wg, tdWd, xLn, gated, r, I, tdOvf);
      continue;
    }
#endif
#if LF_UP_PAGE_SM89 && defined(LF_AF3_MAIN_TU) && !LF_WIDE_H16_SM89
    // Opt-in for 142-SM Ada (Mol-1): normalise and widen 142 x 128 rows at a time, each page into the first 142 row
    // tiles of xLn, instead of the whole chunk at once: the widening reads a page right after it is written. Both
    // kernels treat rows independently and every page starts on a 128-row tile, so the output bytes do not change.
    // The last page takes the remainder (0.5 to 1.5 pages). With 1 the down projection below still runs once per chunk.
    // With 2 a page is 71 x 128 rows (so chunks from 18,176 rows page, not from 36,352) and the down projection is
    // paged too where transDownPages has a plan; without a plan the widening still runs in those pages.
    constexpr size_t page = (LF_UP_PAGE_SM89 == 2 ? 71 : 142) * 128;
    bool downPaged = false;
    if (ccOf() == 89 && gemm16Sms() == 142 && (C == 320 || C == 448) && r >= 2 * page) {
#if LF_UP_PAGE_SM89 == 2 && !LF_PAIR_FP16
      // =2: the down projection page by page as well, where cuBLAS has one kernel that gives a page the chunk's bytes
      // (transDownPages). Every page then goes through the head of gated.
      size_t last = r;
      while (last >= page + page / 2) { last -= page; }
      const P16* Wd = Wbf(pre + ".transition2");
      const DownPages* dp = lenW(pre + ".transition2") == (size_t)I * (size_t)C
                                ? transDownPages(C, I, r, page, last, Wd, gated, pairRow(dst, r0, C)) : nullptr;
      downPaged = dp != nullptr;
#endif
      for (size_t i = 0; i < r;) {
        const size_t count = r - i < page + page / 2 ? r - i : page;
        const float* xp = pairRow(xRow, i, C);
        P16* gp = downPaged ? gated : gated + i * (size_t)I;
        if (C == 320) { launchTransUpChunk<320>(xp, sc, of, Wg, xLn, gp, count, I); }
        else { launchTransUpChunk<448>(xp, sc, of, Wg, xLn, gp, count, I); }
#if LF_UP_PAGE_SM89 == 2 && !LF_PAIR_FP16
        if (dp) {
          const int k = count == page ? 0 : 1;
          const float one = 1.f;
          P16* yp = reinterpret_cast<P16*>(pairRow(dst, r0 + i, C));
          CB(cublasLtMatmul((cublasLtHandle_t)H, dp->op, &one, Wd, dp->a, gated, dp->b[k], &one, yp, dp->c[k], yp, dp->c[k],
                            &dp->algo, nullptr, 0, STREAM));
        }
#endif
        i += count;
      }
    } else {
#endif
      if (C == 320)      { launchTransUpChunk<320>(xRow, sc, of, Wg, xLn, gated, r, I); }
      else if (C == 384) { launchTransUpChunk<384>(xRow, sc, of, Wg, xLn, gated, r, I); }
      else if (C == 448) { launchTransUpChunk<448>(xRow, sc, of, Wg, xLn, gated, r, I); }
      else               { launchTransUpChunk<512>(xRow, sc, of, Wg, xLn, gated, r, I); }
#if LF_UP_PAGE_SM89 && defined(LF_AF3_MAIN_TU) && !LF_WIDE_H16_SM89
    }
    if (downPaged) { continue; }
#endif
    linear<P16, P16>(gated, reinterpret_cast<P16*>(pairRow(dst, r0, C)), r, I, C, pre + ".transition2", false, 1.f);
  }
  return true;
#else
  (void)x; (void)dst; (void)rows; (void)C; (void)I; (void)pre; (void)neverWhole; (void)rowsMost;
  return false;
#endif
}
#else
;
#endif
}  // namespace widegemm80
#include "fp8host.cuh"
#include "toutgin8h12.h"
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "toutgin8h12host.cuh"
#endif
#ifndef LF_TRIIN8_BLOCKED
#define LF_TRIIN8_BLOCKED 0
#endif
#ifndef LF_TRI_WHOLE_FIT_FIX
#define LF_TRI_WHOLE_FIT_FIX 0
#endif
#include "triprod8h.h"
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
#include "triprod8hhost.cuh"
#endif
#include "tin90.cuh"       // (Hopper: the triangle input kernel on wgmma)
#ifndef LF_TC5_FP8
#define LF_TC5_FP8 1
#endif
#if LF_TC5_FP8 && defined(LF_AF3_MAIN_TU)
#include "tc5fp8host.cuh"
#endif
// ...and, for the family's 256-channel models (Protenix-2, Chai-1, IntelliFold-2, OpenDDE, Mol-1), ESMFold2's: its trunk is this
// pairformer at 256 channels, the weights under the same names. Its headers find their weights through these, and its pool
// (ESMFold2's own build has both already - ef2/src/ops.cuh, included ahead of this file there - and never takes this file's branch)
#ifndef LF_EF2_BUILD
#define TRI90_F(n) W(n)
#define TRI90_FH(n) Wh(n)
inline void* wpoolBytes(size_t rawBytes) {
  static LF_TLS char* chunk = nullptr; static LF_TLS size_t used = 0, have = 0;
  // (given back with the derived weights: each cache that points in here is cleared by a hook of its own. Kept, a server
  // whose inputs bring their own weights lost a quarter of a GB a job - CODEX)
  static LF_TLS std::vector<char*> chunks;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (char* c : chunks) CK(lfFree(c)); chunks.clear(); chunk = nullptr; used = have = 0; }); hooked = true; }
  const size_t bytes = (rawBytes + 255) / 256 * 256;
  if (used + bytes > have) {
    const size_t want = std::max<size_t>(bytes, (size_t)16 << 20);
    char* next = nullptr;
    CK(keptMalloc(&next, want));
    chunks.push_back(next);
    chunk = next; have = want; used = 0;
  }
  void* p = chunk + used; used += bytes; return p;
}
template <class T> T* wpool(size_t n) { return static_cast<T*>(wpoolBytes(n * sizeof(T))); }
#endif
#include "../../ef2/src/pair90.cuh"
#include "gin256.cuh"      // (Hopper: the grid attention's input projection at 256 channels)
#include "ginw90.cuh"
#if LF_BILINEAR_QK_D16 && defined(LF_AF3_MAIN_TU)
#include "bilin_qk16.h"
#include <thread>
namespace bilin_qk16 {
inline std::map<const half*, const half*>& cacheMap() {
  static LF_TLS std::map<const half*, const half*> c;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { c.clear(); }); hooked = true; }
  return c;
}
inline void prepareModel() {
  if (capturingNow() || fp8TriHopper() || !hopperKernels() || tri90::smCount() < 114 || !lfmath::allowApprox() || !approxAllowed(2) || sparseAllowed()) { return; }
  auto& cache = cacheMap();
  struct Item { const half* Wq; int C, heads; std::vector<half> hIn, hOut; bool ok = false; };
  std::vector<Item> todo;
  const std::string suffix = ".qProjection";
  for (const auto& [name, e] : M.index) {
    if (e.kind != 't' || name.size() <= suffix.size()) { continue; }
    if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) { continue; }
    const std::string pre = name.substr(0, name.size() - suffix.size());
    if (!hasW(pre + ".qProjection") || !hasW(pre + ".actNormScale") || !hasW(pre + ".pairBiasProjection") || !hasW(pre + ".kProjection") || !hasW(pre + ".vProjection") || !hasW(pre + ".gatingQuery")) { continue; }
    const int C = (int)lenW(pre + ".actNormScale");
    const size_t bpLen = lenW(pre + ".pairBiasProjection");
    if (C <= 0 || bpLen % (size_t)C != 0) { continue; }
    const int heads = (int)(bpLen / (size_t)C);
    if (heads * 32 != C || (C != 256 && C != 320 && C != 384)) { continue; }
    if (C != 256 && ginw90::mode16() < 2) { continue; }
    if (hasW(pre + ".qBias")) { continue; }
    if (lenW(pre + ".qProjection") != (size_t)C * C || lenW(pre + ".kProjection") != (size_t)C * C) { continue; }
    if (isDeadGridAttention(pre)) { continue; }
    const std::string qkvg = qkvgWeight(pre, C, C, true);
    const half* Wq = Wh(qkvg);
    if (cache.find(Wq) != cache.end()) { continue; }
    Item it;
    it.Wq = Wq; it.C = C; it.heads = heads;
    it.hIn.resize((size_t)C * 4 * C);
    it.hOut.resize((size_t)C * 3 * C);
    todo.push_back(std::move(it));
  }
  if (todo.empty()) { return; }
  for (auto& it : todo) {
    CK(cudaMemcpyAsync(it.hIn.data(), it.Wq, it.hIn.size() * sizeof(half), cudaMemcpyDeviceToHost, STREAM));
  }
  CK(cudaStreamSynchronize(STREAM));
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned nThr = std::max(1u, std::min<unsigned>((unsigned)todo.size(), std::min(16u, hw ? hw : 4u)));
  std::vector<std::thread> workers;
  workers.reserve(nThr);
  for (unsigned t = 0; t < nThr; ++t) {
    workers.emplace_back([&, t, nThr]() {
      for (size_t i = t; i < todo.size(); i += nThr) {
        todo[i].ok = compressHost(todo[i].hIn.data(), todo[i].C, todo[i].heads, todo[i].hOut.data());
      }
    });
  }
  for (auto& w : workers) { w.join(); }
  bool anyUploaded = false;
  for (auto& it : todo) {
    if (it.ok) {
      half* dev = wpool<half>(it.hOut.size());
      CK(cudaMemcpyAsync(dev, it.hOut.data(), it.hOut.size() * sizeof(half), cudaMemcpyHostToDevice, STREAM));
      cache[it.Wq] = dev;
      anyUploaded = true;
    } else {
      cache[it.Wq] = nullptr;
    }
  }
  if (anyUploaded) { CK(cudaStreamSynchronize(STREAM)); }
}
inline const half* maybeCompress(const half* Wq, int C, int heads) {
  if ((C != 256 && C != 320 && C != 384) || heads * 32 != C) { return nullptr; }
  auto& cache = cacheMap();
  auto it = cache.find(Wq);
  if (it != cache.end()) { return it->second; }
  if (capturingNow()) { return nullptr; }
  const size_t n4 = (size_t)C * 4 * C, n3 = (size_t)C * 3 * C;
  std::vector<half> hIn(n4), hOut(n3);
  CK(cudaMemcpyAsync(hIn.data(), Wq, n4 * sizeof(half), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  const half* res = nullptr;
  if (compressHost(hIn.data(), C, heads, hOut.data())) {
    half* dev = wpool<half>(n3);
    CK(cudaMemcpyAsync(dev, hOut.data(), n3 * sizeof(half), cudaMemcpyHostToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    res = dev;
  }
  cache[Wq] = res;
  return res;
}
}  // namespace bilin_qk16
#endif      // (Hopper: the grid attention's input projection at 384 / 512 channels)
#include "pairfuse80.cuh"  // (Ampere sm_80..sm_87: C=128 cross-module pairformer fusion)
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
#include "pair_mla_host.cuh"
#endif
inline uint8_t* tri90_wpool8(size_t n) { return wpool<uint8_t>(n); }

// ---------------------------------------------------------------- the triangle multiplication in blocks
// A RECTANGLE of the padded pair space - rows [i0, i0 + I), columns [j0, j0 + J) - with q = (i - i0) J
// + (j - j0) its own index: the operands of one block of the contraction and its output live there.
struct TriRect { int i0, I, j0, J; size_t size() const { return (size_t)I * J; } };
__device__ __forceinline__ size_t rectPair(const TriRect& r, size_t q, int n) {     // the pair at q, SIZE_MAX for padding
  size_t i = r.i0 + q / r.J, j = r.j0 + q % r.J;
  return i < (size_t)n && j < (size_t)n ? i * n + j : SIZE_MAX;
}
// LayerNorm of rows [q0, q0 + cnt) of a rectangle, read from the pair where they lie (zeros for padding),
// and their mask - a warp a row
template <class TO, class PT = float>
__global__ void rectLayerNormK(const float* pair, const float* mask, TO* out, float* m, TriRect r, size_t q0, size_t cnt,
                               int n, int C, const float* scale, const float* offset)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= cnt) return;
  size_t p = rectPair(r, q0 + row, n);
  const bool live = p != SIZE_MAX;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = live ? pairLd<PT>(pair, p * C + c) : 0.f; s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32)
    out[row * C + c] = fromF<TO>(((live ? pairLd<PT>(pair, p * C + c) : 0.f) - mean) * inv * scale[c] + offset[c]);
  if (lane == 0 && m) m[row] = p != SIZE_MAX ? (mask ? mask[p] : 1.f) : 0.f;
}
#else
;
#endif
// one operand from a chunk's (rows, 2C) [projection | gate] rows, channel-major into the rectangle's
// buffer at q0 + row - through a 32 x 32 tile, so the reads run along the channels and the writes along
// the rows
template <class T>
__global__ void rectGateK(const T* pg, const float* m, T* out, size_t q0, size_t cnt, int C, size_t size)
#if LF_OWN(0)
{
  __shared__ float A[32][33];
  size_t row0 = (size_t)blockIdx.x * 32; int c0 = blockIdx.y * 32;
  int tx = threadIdx.x, ty = threadIdx.y;
  for (int ry = ty; ry < 32; ry += 8) {
    size_t row = row0 + ry; int c = c0 + tx;
    float v = 0;
    if (row < cnt && c < C) { const T* p = pg + row * 2 * C; v = toF(p[c]) * m[row] * sigm(toF(p[C + c])); }
    A[ry][tx] = v;
  }
  __syncthreads();
  for (int cy = ty; cy < 32; cy += 8) {
    size_t row = row0 + tx; int c = c0 + cy;
    if (row < cnt && c < C) out[(size_t)c * size + q0 + row] = fromF<T>(A[tx][cy]);
  }
}
#else
;
#endif
// center_norm of rows [q0, q0 + cnt) of a rectangle's product (channel-major), row-major out: the
// channel-major tile read along the rows, 32 rows a block
template <class TO>
__global__ void rectCenterNormK(const float* prod, TO* out, size_t q0, size_t cnt, int C, size_t size,
                                const float* scale, const float* offset)
#if LF_OWN(0)
{
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  size_t row0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t row = row0 + tx;
  float s = 0, ss = 0;
  if (row < cnt) for (int c = ty; c < C; c += 8) { float v = prod[(size_t)c * size + q0 + row]; s += v; ss += v * v; }
  ps[ty][tx] = s; pss[ty][tx] = ss;
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    float mu = a / C; mean[tx] = mu; float v = b / C - mu * mu + 1e-5f; inv[tx] = rsqrtf(v <= 0.f ? 1e-5f : v);
  }
  __syncthreads();
  // out[row][c]: each warp row of the block writes a row's channels; the reads of prod are strided by
  // `size`, a channel a lane - the norm's pass above was the coalesced one
  for (int ry = ty; ry < 32; ry += 8) {
    size_t lr = row0 + ry; if (lr >= cnt) continue;
    for (int c = tx; c < C; c += 32)
      out[lr * C + c] = fromF<TO>((prod[(size_t)c * size + q0 + lr] - mean[ry]) * inv[ry] * scale[c] + offset[c]);
  }
}
#else
;
#endif
// pair[at q] += t1 * sigmoid(t2) for the chunk's real rows
template <class T, class PT = float>
__global__ void rectGatedAddK(float* pair, const T* t1, const T* t2, TriRect r, size_t q0, size_t cnt, int n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  size_t row = t / C; int c = (int)(t % C);
  size_t p = rectPair(r, q0 + row, n);
  if (p != SIZE_MAX) pairSt<PT>(pair, p * C + c, pairLd<PT>(pair, p * C + c) + toF(t1[t]) * sigm(toF(t2[t])));
}
#else
;
#endif

// [projection | gate] of ONE operand (side 0 = a, 1 = b) as a (C, 2C) matrix, from the interleaved (C, 2C)
// projection and gate (column 2ch is a's channel ch, 2ch + 1 b's)
template <class T>
__global__ void operandWeightK(const T* proj, const T* gate, T* out, int C, int side)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C));
  out[t] = o < C ? proj[(size_t)k * 2 * C + 2 * o + side] : gate[(size_t)k * 2 * C + 2 * (o - C) + side];
}
#else
;
#endif
template <class T = float>
std::string operandWeight(const std::string& pre, int C, int side) {
  std::string key = pre + ".operand" + std::to_string(side) + "~";
  if constexpr (std::is_same_v<T, half>) {
    if (!WH.count(key)) {
      half* d = dallocT<half>((size_t)C * 2 * C);
      operandWeightK<half><<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(Wh(pre + ".projection"), Wh(pre + ".gate"), d, C, side);
      WH[key] = d; WLEN[key] = (size_t)C * 2 * C;
    }
  } else {
    // A previous half pass may have built only WH. A float pass needs its own operand.
    if (!WF.count(key)) {
      float* d = dalloc((size_t)C * 2 * C);
      operandWeightK<float><<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(W(pre + ".projection"), W(pre + ".gate"), d, C, side);
      deviceWeight(key, d, (size_t)C * 2 * C);
    }
  }
  return key;
}
// ...and its bias (helixfold3's): the same split of [projectionBias | gateBias], one row
inline std::string operandBias(const std::string& pre, int C, int side) {
  std::string key = pre + ".operandBias" + std::to_string(side) + "~";
  if (!WF.count(key) && !WH.count(key)) {
    float* d = dalloc((size_t)2 * C);
    operandWeightK<float><<<blocks((size_t)2 * C), 256, 0, STREAM>>>(W(pre + ".projectionBias"), W(pre + ".gateBias"), d, C, side);
    deviceWeight(key, d, (size_t)2 * C);
  }
  return key;
}
// The whole triangle multiplication in BLOCKS, for a card short of room: the fixed operand b built whole
// (np^2 x C), then per block of OUTPUT rows (outgoing) or columns (incoming) the free operand a, the
// contraction and the output on that block alone - never a LayerNorm'd plane, a whole a or a whole
// product. Outgoing P[i, j] = sum_k a[i, k] b[j, k]: a row block reads pair rows the earlier blocks did
// not write. Incoming P[i, j] = sum_k a[k, j] b[k, i]: a COLUMN block reads pair columns the earlier
// blocks did not write - a row block would read rows they had. The reduction over k is never split.
// triangleBlocked on the whole form's streaming kernels: the input kernel (LN, projection, gate, gating linear) over
// the whole plane for b alone, then over each block's rectangle for a and its gating rows (RectMap); the contraction
// into a bf16 product; the output kernel (centre norm, output projection, gate, residual) over the rectangle - where
// the blocks ran an LN, a GEMM and a transposing gate pass a chunk, and the centre norm, two GEMMs, a second LN and a
// gated add on the way out. a, b and the product bf16 as the whole form's
// (Mol-1's pair is 320 channels in its pairformer and 448 in its MSA and pair-mixer blocks: --define=LF_TRI_MOL1=0 keeps
// their triangles on the unfused path, the LN, a [C, 4C] GEMM, the gate, an f16 contraction into f32, the centre norm, two
// GEMMs and a gated add)
#ifndef LF_TRI_MOL1
#define LF_TRI_MOL1 1
#endif
inline bool wideTriWidth(int C) { return C == 128 || C == 256 || C == 384 || C == 512 || (LF_TRI_MOL1 && (C == 320 || C == 448)); }
inline bool blockedFused(int n, int C) {
  return bf16Tensor() && n >= FUSED_WIDE_MIN_TOKENS && wideTriWidth(C) && fitsSmem(wideTriFitsSmem(C));
}
// Size of the fixed operand `b` kept live across blocks in triangleBlocked* (used as LEVER_FLOOR).
inline size_t blockedTriBFloor(int n, int C, bool fast) {
  const bool fp8 = fast && blockedFused(n, C) && fp8Tensor();
  // `fp8` pads to 16 on its own here (an FP8 GEMM's leading dimensions), so at THIS call site
  // LF_TRI_PAD16_SM89 changes the plane only off the FP8 path: measure it with --no-fp8, as #1446
  // did. The other two callers (triangleBlocked below, and the sm_86 16-bit contraction) have no
  // such guard and follow the switch in both precisions.
  const int np = (fp8 || triPlane16(n, true)) ? (n + 15) / 16 * 16 : (n + 7) / 8 * 8;
  return (size_t)np * np * C * (fp8 ? 1 : fast ? 2 : 4);
}
// One launch of the fused input kernel (triIn256K) at the card's warp layout: all that needs the warps and the pair's
// number type as template arguments. What surrounds it - a blocked triangle's whole block loop - is then compiled once
// a width, not once a width, warp layout and pair type.
template <int CC, class TQ>
inline void launchTriIn256(const float* pair, const float* mask, const float* lnS, const float* lnO, const half* wt,
                               TQ* ao, TQ* bo, half* t2o, int n, int np, size_t cs, RectMap rm, size_t rows) {
  wideWarps<CC>(CC, [&](auto warps) {
    constexpr int WI = decltype(warps)::value;
    WITH_PAIR_T(
      static LF_TLS bool attr = false;
      constexpr auto kern = triIn256For<CC, WI, TQ, PT>();
      if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
      kern<<<(unsigned)((rows + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
        pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, nullptr, rm, /*m8tile=*/false LF_TRIIN_NO_OVF);
    );
  });
}
// ...and FP8 where the card has FP8 tensor instructions (fp8Tensor): b and each block's a e4m3, both directions in the
// outgoing GEMM's layout (TN) - the incoming one's operands read transposed (RectMap::T: b' whole, a' a block of
// z^T's rows, which are z's columns), its t2 rows landing at their own pair's place in the block - on a plane and blocks
// padded to 16 (an FP8 GEMM's leading dimensions)
LF_ONCE_P void triangleBlockedTN(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                              bool divideByLength)
#if LF_BODY_P
{
  using B16 = __nv_bfloat16; using TQ = __nv_fp8_e4m3;
  const int np = (n + 15) / 16 * 16; const size_t cs = (size_t)np * np;
  const int K = live::planes(pre, C);
  const float alpha = divideByLength ? 1.f / n : 1.f;
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
  const half* wt = (C == 256 && triin256_ldgb::archEligible())
                       ? nullptr
                       : triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
#else
  const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
#endif
  TQ* b = scratch<TQ>("trib.bq", cs * K);
  int width = (int)std::max<size_t>(16, std::min<size_t>(np, (CHUNK / C) / np / 16 * 16));
  {
    const size_t perRow = (size_t)np * ((size_t)K * (sizeof(TQ) + 2) + (size_t)C * 2);   // a, the product (K planes), t2 (C)
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 16), false) / 16 * 16));
  }
  TQ* a = scratch<TQ>("trib.aq", (size_t)width * np * K);
  B16* prod = scratch<B16>("trib.pbf", (size_t)width * np * K);
  // Keep the same row plan. Once triIn8 is chosen, both directions store
  // and consume exactly width * np * C bytes of gate scratch at most.
  const size_t gateElems = (size_t)width * np * C;
#if LF_TRIIN8_BLOCKED
  const bool in8 = C == 128 && K > 0 && K <= C && (K % 8) == 0 && f8a::triIn8Applies(C) &&
                   f8a::triIn8Ready(PAIR16, true, !capturingNow()) &&
                   (!capturingNow() || f8a::triTiles8Ready(pre));
  TQ* t2q = in8 ? scratch<TQ>("trib.t2", gateElems) : nullptr;
  half* t2 = in8 ? nullptr : scratch<half>("trib.t2", gateElems);
#else
  half* t2 = scratch<half>("trib.t2", gateElems);
#endif
  const float* lnS = W(pre + ".leftNormInputScale"); const float* lnO = W(pre + ".leftNormInputOffset");
  auto gemm = [&](int m, int nn, const TQ* A, int lda, long long sA, const TQ* B, long long sB, int ldc, long long sC) {
    fp8GemmTN(m, nn, np, alpha, A, lda, sA, B, np, sB, prod, ldc, sC, K);
  };
  wideTriWidths(C, [&](auto cw) {
    constexpr int CC = decltype(cw)::value, WO = 4;
#if LF_WIDEGEMM80
    if constexpr (CC == 320 || CC == 384 || CC == 448 || CC == 512) {
      if (widegemm80::canRunBlocked<__nv_fp8_e4m3>(C, K)) {
        const half* wBlk = widegemm80::blockedWeights(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C);
        widegemm80::runBlockedB<CC, __nv_fp8_e4m3>(pair, mask, lnS, lnO, wBlk, t2, (size_t)width * np, b, n, np, cs, !outgoing, K);
        const size_t xLnRows = ((size_t)width * (size_t)np * (size_t)K) / (size_t)C;
        int lo, hi; mg::myShare(pair, np, 16, lo, hi);       // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          const size_t rs = (size_t)w * np;
          if (outgoing) {
            RectMap rm{k0, np, 0, rs};
            widegemm80::runBlockedAT2<CC, __nv_fp8_e4m3>(pair, mask, lnS, lnO, wBlk, reinterpret_cast<half*>(prod), xLnRows, a, t2, n, np, false, k0, np, 0, rs, K);
            gemm(np, w, b, np, (long long)cs, a, (long long)rs, np, (long long)rs);
            triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                  Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm, nullptr, true, K);
          } else {
            widegemm80::runBlockedAT2<CC, __nv_fp8_e4m3>(pair, mask, lnS, lnO, wBlk, reinterpret_cast<half*>(prod), xLnRows, a, t2, n, np, true, k0, np, 0, rs, K);
            gemm(w, np, a, np, (long long)rs, b, (long long)cs, w, (long long)rs);
            triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                  Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, RectMap{0, w, k0, rs}, nullptr, true, K);
          }
        }
        return;
      }
    }
#endif
#if LF_TRIIN8_BLOCKED
    if constexpr (CC == 128) {
      if (in8) {
        if (!wt) wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
        RectMap whole; whole.T = !outgoing; if (K < C) whole.ab1 = K / 8;
        if (!f8a::triIn8(pre, wt, pair, mask, nullptr, b, nullptr, true, n, np, cs, whole, C))
          lfFailJob("triangleBlockedTN: triIn8 failed on whole b after readiness check");
        e8Sat("trunk: triangle blocked b (triIn8)", b, cs * K, cs, (size_t)np, (size_t)n);
        int lo, hi; mg::myShare(pair, np, 16, lo, hi);       // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          const size_t rs = (size_t)w * np;
          const size_t liveW = (size_t)std::min(w, std::max(0, n - k0));
          if (outgoing) {
            RectMap rm{k0, np, 0, rs}; if (K < C) rm.ab1 = K / 8;
            if (!f8a::triIn8(pre, wt, pair, mask, a, nullptr, t2q, true, n, np, cs, rm, C))
              lfFailJob("triangleBlockedTN: triIn8 failed on outgoing chunk");
            e8Sat("trunk: triangle blocked a (triIn8)", a, rs * K, rs, (size_t)np, liveW);
            e8Sat("trunk: triangle blocked t2 (triIn8)", t2q, rs * C);
            gemm(np, w, b, np, (long long)cs, a, (long long)rs, np, (long long)rs);
            triangleOutRun<CC, WO, B16, TQ, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                            Wh(pre + ".outputProjection"), t2q, into(pair), n, np, nullptr, rm, nullptr, true, K);
          } else {
            RectMap rin{k0, np, 0, rs}; rin.T = true; if (K < C) rin.ab1 = K / 8;
            if (!f8a::triIn8(pre, wt, pair, mask, a, nullptr, t2q, true, n, np, cs, rin, C))
              lfFailJob("triangleBlockedTN: triIn8 failed on incoming chunk");
            e8Sat("trunk: triangle blocked a (triIn8)", a, rs * K, rs, (size_t)np, liveW);
            e8Sat("trunk: triangle blocked t2 (triIn8)", t2q, rs * C);
            gemm(w, np, a, np, (long long)rs, b, (long long)cs, w, (long long)rs);
            triangleOutRun<CC, WO, B16, TQ, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                            Wh(pre + ".outputProjection"), t2q, into(pair), n, np, nullptr, RectMap{0, w, k0, rs}, nullptr, true, K);
          }
        }
        return;
      }
    }
#endif
    auto in = [&](RectMap rm, size_t rows, TQ* ao, TQ* bo, half* t2o) {
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
      if (CC == 256 && C == 256 && triin256_ldgb::run<TQ>(pre, pair, mask, lnS, lnO, ao, bo, t2o, n, np, cs, rm, C))
        return;
#endif
      if (!wt) wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
      launchTriIn256<CC>(pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, rm, rows);
    };
    RectMap whole; whole.T = !outgoing; if (K < C) whole.ab1 = K / 8;
    in(whole, cs, nullptr, b, nullptr);
    int lo, hi; mg::myShare(pair, np, 16, lo, hi);       // (multi-GPU: this rank's blocks)
    for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
      int w = std::min(width, hi - k0);
      const size_t rs = (size_t)w * np;
      if (outgoing) {
        // p[i][j] (i in the block) = sum_k a[i][k] b[j][k]
        RectMap rm{k0, np, 0, rs}; if (K < C) rm.ab1 = K / 8;
        in(rm, rs, a, nullptr, t2);
        gemm(np, w, b, np, (long long)cs, a, (long long)rs, np, (long long)rs);
        triangleOutRun<CC, WO, B16, half, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                    Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm, nullptr, true, K);
      } else {
        // p[i][j] (j in the block) = sum_k a[k][j] b[k][i] = sum_k a'[j][k] b'[i][k], a' z^T's rows j (z's columns)
        RectMap rin{k0, np, 0, rs}; rin.T = true; if (K < C) rin.ab1 = K / 8;
        in(rin, rs, a, nullptr, t2);
        gemm(w, np, a, np, (long long)rs, b, (long long)cs, w, (long long)rs);
        triangleOutRun<CC, WO, B16, half, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                    Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, RectMap{0, w, k0, rs}, nullptr, true, K);
      }
    }
  });
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 16);
}
#else
;
#endif
// ...and on a Hopper card in 8 bits (its default), whose 8-bit triangle was the whole-plane one alone: a fold short of
// room ran this blocked form on bf16 operands, its whole b (2 bytes a value, the bf16 pair's own size again) what set
// the longest fold and squeezed the blocks beside it to their floor. The e4m3 form above holds b at half that. H100
// 80 GB, OpenBind-0, --fp8, one pass, 20 steps, before -> after (faster @ 6e9ecc08): at 11,175 tokens b 32.0 -> 16.0 GB,
// the two triangles 110 -> 54 s and the fold 13.8 -> 10.0 min; at 6,000 under --memory=30 the two triangles 17.3 ->
// 11.9 s and the fold 112 -> 102 s; the longest fold the check lets through 11,200 -> 13,557 tokens for one sample
// (13,532 folded in 16.1 min) and -> 13,168 for several (TRIB8_HOPPER_FIT_TIMES, trunk.cuh). The whole-plane 8-bit
// triangle rounds a and b to e4m3 already; this is the same rounding where the fold is short of room. FoldBench
// (colabfold-agents-foldbench @ 6d1173c, faster @ 39f3ac11, H100, OpenBind-0, 150 targets x seeds 201-212, the blocked
// path forced on every target): mean DockQ -0.0047 [-0.0137, +0.0043] and the acceptable share +0.30 points [-0.92,
// +1.51] against --no-fp8; -0.0014 [-0.0048, +0.0020] and -0.30 [-0.92, +0.26] against the same blocks with bf16
// operands. One GPU and 128 channels: what was measured. --no-fp8 keeps its bytes. Off; build.sh
// --define=LF_TRIB8_HOPPER=1 turns it on (with LF_CONF_VIA_HOST=1 for the higher line of several samples).
#ifndef LF_TRIB8_HOPPER
#define LF_TRIB8_HOPPER 0
#endif
inline bool trib8Hopper(int C) {
  return LF_TRIB8_HOPPER && C == 128 && mg::WORLD == 1 && fp8TriHopper();
}
#ifndef LF_TRI_TAIL128_SM80
#define LF_TRI_TAIL128_SM80 0
#endif
LF_ONCE_P void triangleBlockedFused(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                                 bool divideByLength, int np)
#if LF_BODY_P
{
  if (fp8Tensor() || trib8Hopper(C)) { triangleBlockedTN(pair, mask, n, C, pre, outgoing, divideByLength); return; }
  using B16 = __nv_bfloat16;
  const size_t cs = (size_t)np * np;
  const int K = live::planes(pre, C);
  const float alpha = divideByLength ? 1.f / n : 1.f;
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
  const half* wt = (C == 256 && triin256_ldgb::archEligible())
                       ? nullptr
                       : triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
#else
  const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
#endif
  B16* b = scratch<B16>("trib.bbf", cs * K);
  // as wide a block as fits beside b (a, its gating rows and the product, 6 bytes a channel a pair; up to 1024 rows):
  // every block re-reads the whole of b. (Beside b, a 64th of the card kept - b is made and nothing else is asked for
  // before the blocks' buffers are given back: with a 16th kept, 8,300 tokens on 40 GB ran 100-row blocks, the GEMMs on
  // cuBLAS's small tiles, 238.7 s of them a pass against 60.5 at 7,800)
  int width = (int)std::max<size_t>(8, std::min<size_t>(np, (CHUNK / C) / np / 8 * 8));
  {
    const size_t perRow = (size_t)np * (2 * (size_t)C + 4 * (size_t)K);
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 64), false) / 8 * 8));
  }
  // ...and narrower where the card refuses that: the free memory counts the pool's idle pages, and pages idle among a
  // stage's live buffers cannot be one block's - OpenDDE's refiner at 1,768 residues (3,384 structural tokens) on a
  // 40 GB A100 sized 648 rows, 5.05 GB, where a cudaMalloc had 3.39 GB, and ran out
  B16 *a, *prod; half* t2;
  for (;; width = std::max(8, width / 2 / 8 * 8)) {
    const bool last = width == 8;
    a = scratch<B16>("trib.abf", (size_t)width * np * K, last);
    prod = a ? scratch<B16>("trib.pbf", (size_t)width * np * K, last) : nullptr;
    t2 = prod ? scratch<half>("trib.t2", (size_t)width * np * C, last) : nullptr;
    if (t2) break;
    releaseScratch({ "trib.abf", "trib.pbf", "trib.t2" });
  }
  int step = width;
#if LF_TRI_TAIL128_SM80
  bool reserve128 = false;
  // Keep the buffers at their fitted width. Change only the rectangles,
  // not the projection of b or the space available to normalize a.
  if (width < n && C == 320 && PAIR16 && SCRATCH_DIRECT && mg::WORLD == 1 &&
      ccOf() == 80 && !sparseAllowed() && !capturingNow() && pre.rfind("trunk.pairformerBlocks.", 0) == 0) {
    const int pieces = 1 + (n - 1) / width;
    if (np - (pieces - 1) * width < 128) {
      // Rounding up leaves room for np in the same number of pieces.
      // Clamping to the old width keeps its 8-row alignment and capacity.
      const int even = ((np - 1) / pieces / 16 + 1) * 16;
      step = std::min(width, even);
      reserve128 = np / pieces >= 128 && np - (pieces - 1) * step < 128;
    }
  }
#endif
  auto takeRows = [&](int k0, int hi) {
#if LF_TRI_TAIL128_SM80
    // Only in the single-card case (hi == np). Take the usual step until
    // doing so would leave fewer than 128 rows per remaining product.
    if (reserve128) return std::min(step, hi - k0 - 128 * ((n - 1 - k0) / step));
#endif
    return std::min(step, hi - k0);
  };
  const float* lnS = W(pre + ".leftNormInputScale"); const float* lnO = W(pre + ".leftNormInputOffset");
  wideTriWidths(C, [&](auto cw) {
    constexpr int CC = decltype(cw)::value, WO = 4;
#if LF_WIDEGEMM80
    if constexpr (CC == 320 || CC == 384 || CC == 448 || CC == 512) {
      if (widegemm80::canRunBlocked<__nv_bfloat16>(C, K)) {
        const half* wBlk = widegemm80::blockedWeights(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C);
        widegemm80::runBlockedB<CC, __nv_bfloat16>(pair, mask, lnS, lnO, wBlk, t2, (size_t)width * np, b, n, np, cs, false, K);
        const size_t xLnRows = ((size_t)width * (size_t)np * (size_t)K) / (size_t)C;
        int lo, hi; mg::myShare(pair, np, 8, lo, hi);        // (multi-GPU: this rank's blocks)
        for (int k0 = lo, w = 0; k0 < std::min(hi, n); k0 += w) {
          w = takeRows(k0, hi);
          RectMap rm = outgoing ? RectMap{k0, np, 0, (size_t)w * np} : RectMap{0, w, k0, (size_t)np * w};
          widegemm80::runBlockedAT2<CC, __nv_bfloat16>(pair, mask, lnS, lnO, wBlk, reinterpret_cast<half*>(prod), xLnRows, a, t2, n, np, false, rm.i0, rm.J, rm.j0, rm.size, K);
          if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, alpha, b, np, cs, a, np, rm.size, prod, np, rm.size, K);
          else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, alpha, a, w, rm.size, b, np, cs, prod, w, rm.size, K);
          triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm, nullptr, true, K);
        }
        return;
      }
    }
#endif
    auto in = [&](RectMap rm, size_t rows, B16* ao, B16* bo, half* t2o) {
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
      if (CC == 256 && C == 256 && triin256_ldgb::run<B16>(pre, pair, mask, lnS, lnO, ao, bo, t2o, n, np, cs, rm, C))
        return;
#endif
      if (!wt) wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
      launchTriIn256<CC>(pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, rm, rows);
    };
    RectMap rmWhole{}; if (K < C) rmWhole.ab1 = K / 8;
    in(rmWhole, cs, nullptr, b, nullptr);
    int lo, hi; mg::myShare(pair, np, 8, lo, hi);        // (multi-GPU: this rank's blocks)
    for (int k0 = lo, w = 0; k0 < std::min(hi, n); k0 += w) {
      w = takeRows(k0, hi);
      RectMap rm = outgoing ? RectMap{k0, np, 0, (size_t)w * np} : RectMap{0, w, k0, (size_t)np * w};
      RectMap rmIn = rm; if (K < C) rmIn.ab1 = K / 8;
      in(rmIn, rm.size, a, nullptr, t2);
      if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, alpha, b, np, cs, a, np, rm.size, prod, np, rm.size, K);
      else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, alpha, a, w, rm.size, b, np, cs, prod, w, rm.size, K);
      triangleOutRun<CC, WO, B16, half, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                  Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm, nullptr, true, K);
    }
  });
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 8);
}
#else
;
#endif
// x rounded to bfloat16 and back, nearest even (jax.lax.reduce_precision(x, 8, 7))
__global__ void roundBf16K(float* x, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] = __bfloat162float(__float2bfloat16_rn(x[t]));
}
#else
;
#endif
// helixfold3's triangle biases (colabfold-jax TRIMUL_BIAS): [projection | gate]'s 4H, the output projection's and the
// gating linear's C, each added to its GEMM's rows. A biased triangle runs the unfused forms only (the fused kernels
// carry no bias), so these are its whole cost
template <class T>
__global__ void triBiasRowsK(T* x, const float* __restrict__ b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) x[t] = fromF<T>(toF(x[t]) + b[t % C]);
}
#else
;
#endif
inline bool triangleBiased(const std::string& pre) { return hasW(pre + ".projectionBias"); }
inline std::string projectionGateBias(const std::string& pre, int H) {
  return concatColumns(pre + ".projectionGateBias~", 1, {{pre + ".projectionBias", 2 * H, false}, {pre + ".gateBias", 2 * H, false}});
}
template <class T>
inline void triBias(T* x, const std::string& key, size_t rows, int C) {
  triBiasRowsK<T><<<blocks(rows * C), 256, 0, STREAM>>>(x, W(key), rows, C);
}
template <class T>
void triangleBlocked(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                     bool divideByLength, int np) {
  const bool biased = triangleBiased(pre);
  if constexpr (std::is_same_v<T, half>)
    if (!biased && blockedFused(n, C)) { triangleBlockedFused(pair, mask, n, C, pre, outgoing, divideByLength, np); return; }
  size_t cs = (size_t)np * np;
  // each operand's own half of [projection | gate], so the two passes together project once
  std::string pgOf[2] = { operandWeight<T>(pre, C, 0), operandWeight<T>(pre, C, 1) };
  float alpha = divideByLength ? 1.f / n : 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  size_t per = std::min(cs, std::max<size_t>(32, CHUNK / (4 * C)));      // rows a chunk of the row-wise steps (no rectangle is over a plane: at 96 tokens 6 MB of scratch, not 161)
  float* m = scratch<float>("trib.mask", per);
  T* ln = scratch<T>("trib.ln", per * C); T* pgOut = scratch<T>("trib.pg", per * 2 * C);
  // LN(pair) -> [projection | gate] -> one operand (side 0 = a, 1 = b), over a rectangle in chunks
  auto operands = [&](const TriRect& r, T* out, int side) {
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      WITH_PAIR_T(rectLayerNormK<T, PT><<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, m, r, q0, cnt, n, C,
        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset")));
      linear<T, T>(ln, pgOut, cnt, C, 2 * C, pgOf[side]);
      if (biased) triBias<T>(pgOut, operandBias(pre, C, side), cnt, 2 * C);
      rectGateK<T><<<dim3((unsigned)((cnt + 31) / 32), (C + 31) / 32), dim3(32, 8), 0, STREAM>>>(pgOut, m, out, q0, cnt, C, r.size());
    }
  };
  T* b = scratch<T>("trib.b", cs * C);
  operands({0, np, 0, np}, b, 1);
  // a block of the free operand and its product: at least CHUNK / C rows of the rectangle, and as many more (up
  // to 1024) as what is free beside b allows - every block reads the whole of b (np^2 x C), so narrow blocks
  // are bound by re-reading it: at 10761 tokens 48-row blocks read 29.6 GB 224 times a triangle, 4.4 s of
  // memory traffic for 1.1 s of arithmetic
  int width = (int)std::max<size_t>(8, std::min<size_t>(np, (CHUNK / C) / np / 8 * 8));
  {
    const size_t perRow = (size_t)np * C * (sizeof(T) + 4);    // a and prod, a row each
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 16), false) / 8 * 8));
  }
  T* a = scratch<T>("trib.a", (size_t)width * np * C);
  float* prod = scratch<float>("trib.prod", (size_t)width * np * C);
  T* t1 = scratch<T>("trib.t1", per * C); T* t2 = scratch<T>("trib.t2", per * C);
  int lo, hi; mg::myShare(pair, np, 8, lo, hi);              // (multi-GPU: this rank's blocks)
  for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
    int w = std::min(width, hi - k0);
    TriRect r = outgoing ? TriRect{k0, w, 0, np} : TriRect{0, np, k0, w};
    operands(r, a, 0);
    if (outgoing)          // (as the whole contraction, with w output rows)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, &alpha, b, cudaType<T>(), np, cs, a,
        cudaType<T>(), np, r.size(), &zero, prod, CUDA_R_32F, np, r.size(), C, CUBLAS_COMPUTE_32F, algo));
    else                   // (with w output columns)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, &alpha, a, cudaType<T>(), w, r.size(), b,
        cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, w, r.size(), C, CUBLAS_COMPUTE_32F, algo));
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      rectCenterNormK<T><<<(unsigned)((cnt + 31) / 32), dim3(32, 8), 0, STREAM>>>(prod, ln, q0, cnt, C, r.size(),
        W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"));
      linear<T, T>(ln, t1, cnt, C, C, pre + ".outputProjection");
      if (biased) triBias<T>(t1, pre + ".outputProjectionBias", cnt, C);
      WITH_PAIR_T(rectLayerNormK<T, PT><<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, nullptr, r, q0, cnt, n, C,
        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset")));
      linear<T, T>(ln, t2, cnt, C, C, pre + ".gatingLinear");
      if (biased) triBias<T>(t2, pre + ".gatingLinearBias", cnt, C);
      WITH_PAIR_T(rectGatedAddK<T, PT><<<blocks(cnt * C), 256, 0, STREAM>>>(into(pair), t1, t2, r, q0, cnt, n, C));
    }
  }
  // given back at once: the fixed operand is a plane, and the next stage (the MSA attention, the grid
  // attention) peaks beside the pair too - at these sizes a reallocation a call is nothing
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 8);
}
// 128B-aligned Hopper triangle contraction row strides (WARP 22c280a0 + c2e089ff): logical contraction stays at
// triangleContractM(n) while row stride widens to 128B (16b n >= 640; 8b m == 1200 -> 1280, over 128 channels 1216).
inline bool triangle16Ld() {
  static const bool on = true;
  return on && hopperKernels() && !fp8TriHopper() && !fp8Tensor();
}
inline int triangle8LdGran() {
  static const int g = -1;
  return g;
}
inline int trianglePlaneM(int n);
#ifndef LF_TRI8_STRIDE
#define LF_TRI8_STRIDE 1
#endif
// WARP C451 (16665157e). The early memory estimate and both triangle
// directions need the same pitch, even before PAIR16 has been set.
// OpenBind-0 in dense 8 bits at 1,617 to 1,632, 1,745 to 1,760 and 1,873 to 1,888 tokens. H100 SXM, warm: 0.6 to 1.2% less
// time at 1,617, 1,745, 1,760 and 1,888 tokens, the same file.
#ifndef LF_TRI8_STRIDE_LONG
#define LF_TRI8_STRIDE_LONG 1
#endif
#if LF_TRI8_STRIDE_LONG && defined(LF_AF3_MAIN_TU)
inline LF_TLS bool TRI8_STRIDE_LONG_JOB = false;
#endif
// Extend Eridian's #808 beyond Mol-1's 64/128-plane cases. Keep full scratch
// for all other producers. 1 shortens the contraction, 2 also the input.
#ifndef LF_TRI8_LIVE_H90
#define LF_TRI8_LIVE_H90 2
#endif
#ifndef LF_TRI_ROW32
#define LF_TRI_ROW32 1
#endif
#ifndef LF_TRI_ROW32_ADA
#define LF_TRI_ROW32_ADA 1
#endif
inline int triangleContractM(int n) { return trianglePlaneM(n); }
// Logical contraction dimension for Hopper wide-C FP8 triangles (C > 128): contract mC = min(triangleContractM(n), np8)
// inside widened stride np8 (zero extra FLOPs, matching C == 128), keeping m == 1200 -> 1216 and non-Hopper cards square.
inline int triangleWideContractM(int n, int np8) {
  if (!hopperKernels() || !fp8TriHopper()) return np8;
  const int m0 = triangleContractM(n);
  return (m0 == 1200 || m0 >= np8) ? np8 : m0;
}
LF_ONCE_T int trianglePlaneSize(int n, int C)
#if LF_BODY_T
{
  const int m = trianglePlaneM(n);
  if (n >= 640 && triangle16Ld() && (m * 2) % 128) return (m + 63) / 64 * 64;
  const int g = triangle8LdGran();
  if (g != 0 && n >= 512 && hopperKernels() && fp8TriHopper()) {
    if (g > 0) return (m + g - 1) / g * g;
    // (1,200 is a bad plane: its best plan 8 to 9% behind 1,280's at 256, 320 and 448 channels. 1,216, the next with 128-byte
    // rows, is better than both - the contraction 5.4 to 5.6% ahead of 1,280 and the pair a tenth smaller; Mol-1 at 1,200 tokens
    // -1.6%, identical bytes: #198, gelnesr. Not at 128 channels or fewer, which contract 1,200 inside a 1,280 stride)
    if (m == 1200) return C > 128 ? 1216 : 1280;
    // 128 channels, between those: a plane whose rows are not a multiple of 32 bytes goes up to a multiple of 64, and one 32 short of
    // a multiple of 128 goes up to it, over the widths that were timed. The same bytes. (WARP q260 and C263, 57e031f0, H100 and
    // GH200: 650 tokens -4.7% of the trunk, 1,100 -3.7%, 1,110 -2.9%, 1,240 -1.4%.) At 256 channels (Protenix-2/Chai-1, no t2 gate
    // buffer), ceil32 (+16) wins across off-grid widths (Protenix-2 1,040 -1.26%, Chai-1 1,040 -0.63%); m%128 == 96 (+32) and
    // C >= 320 (t2-bound) stay unpadded. Off: --define=LF_TRI8_STRIDE=0
    if (LF_TRI8_STRIDE) {
      if (C == 128) {
        // FP32 pair storage passes this pitch as the logical size to the square contraction.
        if (PAIR16 && tri8Wide800(m, C)) return 832;
        if (m % 32) return (m + 63) / 64 * 64;
        if (m >= 736 && m <= 1376 && m % 128 == 96) return m + 32;
#if LF_TRI8_STRIDE_LONG && defined(LF_AF3_MAIN_TU)
        // Whitelist padded widths. 1504 and 2016 changed the Lt plan and
        // output bytes on WARP's build. triangleContractM stays unchanged.
        if (g == -1 && (m == 1632 || m == 1760 || m == 1888) && TRI8_STRIDE_LONG_JOB)
          return m + 32;
#endif
      } else if (C == 256 && (m % 32)) {
        return (m + 31) / 32 * 32;
      }
    }
  }
  // sm_120: cuBLASLt's e4m3 contraction wants 32-byte rows. An RTX PRO 4000, 128 channels, a plane of 16 mod 32 against the next
  // multiple of 32: 17 to 28% less from 496 to 1,392 (1,008: 2.32 -> 1.68 ms a call). Below 496 the other kernels' padded
  // rows cost what it saves. Off: --define=LF_TRI_ROW32=0
  if (LF_TRI_ROW32 && ccOf() == 120 && fp8Tensor() && m >= 496) return (m + 31) / 32 * 32;
  // sm_89 (Ada / L40S): cuBLASLt's e4m3->bf16 contraction also wants 32-byte rows for C <= 256 from m >= 880 (L40S R=3 trunk:
  // openbind0 1,200 -1.17%, boltz2 1,200 -1.44%, protenix2 1,200 -0.10%; C >= 320 stays unpadded). Off: --define=LF_TRI_ROW32_ADA=0
  if (LF_TRI_ROW32_ADA && ccOf() == 89 && fp8Tensor() && C <= 256 && m >= 880) return (m + 31) / 32 * 32;
  return m;
}
#else
;
#endif
inline int trianglePlaneM(int n) {
  int np8 = (n + 15) / 16 * 16;
  {
    // Bump odd multiples of 16 to 32 only where cuBLASLt runs (skip <=384 when tc8::contractK runs and 400..528 when tc8::contract528K runs).
    // AF3_LP32=0: never bump; AF3_LP32=2: legacy bump including tc8 sizes.
    static const int lp32 = 1;
    static const bool tc8On = true;
    static const bool tc8_528On = tc8On;
    // (1,200: GENIE, H100 SXM, OpenBind-0 --approx=2 dense, batch 49: plane 1,216 instead of contracting 1,200 inside a 1,280
    // stride, warm whole fold -0.41%, same bytes. C > 128 already took 1,216 at 1,200, so wide models are unchanged)
    static const int faster32[] = { 272, 304, 400, 432, 528, 624, 688, 752, 784, 816, 848, 880, 976, 1008, 1200 };
    if (lp32 && fp8TriHopper()) {
      const bool handTc8 = (lp32 == 1) && ((tc8On && np8 >= 160 && np8 <= 384) || (tc8_528On && np8 > 384 && np8 <= 528));
      if (!handTc8) {
        for (int v : faster32) { if (v == np8) { np8 += 16; break; } }
      }
    }
  }
  return np8;
}

// The 16-bit path uses ESMFold2's Hopper kernels without the intermediate
// gate tensor. A padded square grid can transpose the incoming operands
// on load, so both directions contract with the same GEMM layout. (H100A f047871)
// (114 SMs and up, as on WARP: it stood at the PCIe card's 114 alone, and an SXM H100 or an H200, 132 SMs, kept triIn256K and
// triangleOutK. Chai-1 at 400 tokens on an SXM H100: 1,206 -> 1,060 ms)
inline bool hopperTriangle16(int n) {
  return PAIR16 && !fp8TriHopper() && tri90::use(n) && tri90::smCount() >= 114;
}
// ESMFold2's fused outgoing triangle output + incoming triangle input (ef2/src/trioutin16_tu.cu, NEON e1fd127f), on
// AF3's 256-wide 16-bit Hopper path: the outgoing update's gated output writes the pair and, from the same tile in shared
// memory, the incoming update's input planes, so the incoming update skips its pair read and its triIn launch.
// Same bytes as triOutGated + triIn. Sequential blocks only (Chai-1's parallel ones read the block's input:
// triangle256DualBf16). --define=LF_AF3_OUTIN16=0 for the two kernels.
#ifndef LF_AF3_OUTIN16
#define LF_AF3_OUTIN16 1
#endif
#if LF_AF3_OUTIN16 && LF_EF2_OUTIN16 && defined(LF_AF3_MAIN_TU)
#include "h90_api.h"
namespace tri90 {
LF_H90_LAUNCH(void tu_triOutIn16Launch(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                         const half* wOut, const half* wIn,
                         const float* gi, const float* bi, const float* go, const float* bo,
                         const float* gin, const float* bin,
                         int L, int Lp, int sms, cudaStream_t s, int live));
}
#define AF3_OUTIN16 1
struct OutIn16 { bool armed = false, done = false; std::string inPre; const void* ab = nullptr; int n = 0, np = 0; };
inline LF_TLS OutIn16 OUTIN16;
#else
#define AF3_OUTIN16 0
#endif
#ifndef LF_P2_TRI16_PRODUCTS
#define LF_P2_TRI16_PRODUCTS 1
#endif
#if LF_P2_TRI16_PRODUCTS
static_assert(LF_P2_TRI16_PRODUCTS == 1, "LF_P2_TRI16_PRODUCTS must be 0 or 1");
inline LF_TLS bool P2_TRI16_MODEL = false;
#endif
// The same for Protenix-2's 8-bit planes (triangle256). Same bytes.
#ifndef LF_P2_TRI8_PRODUCTS
#define LF_P2_TRI8_PRODUCTS 1
#endif
#if LF_P2_TRI8_PRODUCTS
static_assert(LF_P2_TRI8_PRODUCTS == 1, "LF_P2_TRI8_PRODUCTS must be 0 or 1");
inline LF_TLS bool P2_TRI8_MODEL = false;
#endif
LF_ONCE_T void triangle256Bf16(float* pair, const float* mask, int n, int np, const std::string& pre,
                            bool outgoing, float alpha, float* residual, float* output = nullptr)
#if LF_BODY_T
{
  constexpr int C = tri90::CZ;
  np = tri16Ld(n, np);
  const size_t plane = (size_t)np * np;
#if LF_P2_TRI16_PRODUCTS
  // The product map supplies zeros for stand-ins. Keep their norm weights and the full operand strides.
  const int padded = live::planes(pre, C);
  const int K = P2_TRI16_MODEL && padded < C ? std::min(padded, std::max(8, (live::products(pre, C) + 7) & ~7)) : padded;
#else
  const int K = live::planes(pre, C);
#endif
  auto* a = scratch<__nv_bfloat16>("tri.abf", 2 * plane * C);
  auto* b = a + plane * C;
  auto* prod = scratch<__nv_bfloat16>("tri.pbf", plane * C);
  const bool transpose = !outgoing && np != n;
#if AF3_OUTIN16
  // (the planes are flat when np == n and 8 | n, as the fused kernel's flat branch lays them; otherwise square and
  // transposed for the incoming update, AF3's own transpose = np != n, with the outgoing product transposed to match)
  const bool oiShape = np != n || (n & 7) == 0;
  bool oiSkip = false;
  if (!outgoing && OUTIN16.done) {   // (planes of another update or place: made afresh from the pair, which the fused kernel wrote as well)
    oiSkip = OUTIN16.ab == a && OUTIN16.n == n && OUTIN16.np == np && OUTIN16.inPre == pre;
    OUTIN16 = {};
  }
  const bool oiFuse = outgoing && OUTIN16.armed && oiShape && residual == pair && !output && MASK_ALL_ONES &&
                      tri90::outputMode(n) == 0 && n >= LF_EF2_OUTIN16_MINL;
  if (outgoing) OUTIN16.armed = false;
  if (oiFuse) {
    tri90::triIn(pair, nullptr, pre + ".", a, nullptr, n, np, false, false, 0, 16.f, (n + 7) / 8 * 8);
    const int le = (n + 7) / 8 * 8;
    if (np == n) triContractBf16(true, np, plane, K, alpha, a, b, prod);
    else bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, le, le, le, alpha, a, np, plane, b, np, plane, prod, np, plane, K);
    if (np > n) {   // (the kernel writes rows [0, n) of the incoming planes; the padded contraction reads zeros below)
      const size_t rowB = (size_t)np * sizeof(__nv_bfloat16);
      CK(cudaMemset2DAsync(reinterpret_cast<uint8_t*>(a) + (size_t)n * rowB, plane * sizeof(__nv_bfloat16), 0,
                           (size_t)(np - n) * rowB, (size_t)2 * C, STREAM));
    }
    const std::string oN = pre + ".", iN = OUTIN16.inPre + ".";
    const tri90::TriOutW& ow = tri90::getTriOutW(oN, false);
    half* wIn = tri90::getTriInW16(iN);
    tri90::tu_triOutIn16Launch(prod, pair, a, ow.wp, wIn,
                               TRI90_F(oN + "leftNormInputScale"), TRI90_F(oN + "leftNormInputOffset"),
                               TRI90_F(oN + "centerNormScale"), TRI90_F(oN + "centerNormOffset"),
                               TRI90_F(iN + "leftNormInputScale"), TRI90_F(iN + "leftNormInputOffset"),
                               n, np, tri90::smCount(), STREAM, K);   // (planes [K, C): zeros from the TMA bound, no memset)
    OUTIN16.done = true; OUTIN16.ab = a; OUTIN16.n = n; OUTIN16.np = np;
    return;
  }
  if (!oiSkip)
#endif
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", a, nullptr, n, np, transpose, false, 0, 16.f, (n + 7) / 8 * 8);
  if (np == n) {
    triContractBf16(outgoing, np, plane, K, alpha, a, b, prod);
  } else {
    const int le = (n + 7) / 8 * 8;
    bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, le, le, le, alpha, transpose ? a : b, np, plane,
              transpose ? b : a, np, plane, prod, np, plane, K);
  }
  tri90::triOutGated(prod, pair, n, np, pre + ".", residual, output, 16.f, nullptr, K);   // (planes [K, C): zeros from the TMA bound)
}
#else
;
#endif

// For the first update of a parallel block, read the residual from the input
// but store the result in a different buffer. Later updates add in place there.
LF_ONCE_T void triangle256(float* pair, const float* mask, int n, int np8, const std::string& pre, bool outgoing,
                        __nv_bfloat16* pb, float* residual, float* output = nullptr)
#if LF_BODY_T
{
  constexpr int C = tri90::CZ;
  static const bool ldAlign = true;
  const int ld8 = (ldAlign && np8 != n && tri90::smCount() == 114)
                    ? (np8 < 512 ? ((np8 + 31) & ~31) : ((np8 + 63) & ~63)) : np8;
  const size_t csA = (size_t)np8 * ld8, csC = (size_t)np8 * np8;
  const int K = live::planes(pre, C);
#if LF_P2_TRI8_PRODUCTS
  // (the inputs keep the padded count; the product and its map stop at the live ones, as in triangle256Bf16)
  const int KP = P2_TRI8_MODEL && K < C ? std::min(K, std::max(8, (live::products(pre, C) + 7) & ~7)) : K;
#else
  const int KP = K;
#endif
  uint8_t* ab8 = scratch<uint8_t>("tri.ab90f8", 2 * csA * C);
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", ab8, nullptr, n, np8, !outgoing, true, ld8, 16.f, 0, K);   // (planes [K, C) not made)
  e8Sat("trunk: triangle planes, 256 channels", ab8, csA * K, csA, (size_t)ld8, (size_t)n);            // (a's live planes)
  e8Sat("trunk: triangle planes, 256 channels", ab8 + csA * C, csA * K, csA, (size_t)ld8, (size_t)n);   // (b's)
  const int mC = triangleWideContractM(n, np8);
  if (outgoing) triContractTN(mC, ld8, csA, np8, csC, KP, 1.f, ab8, ab8 + csA * C, pb, true);
  else triContractTN(mC, ld8, csA, np8, csC, KP, 1.f, ab8 + csA * C, ab8, pb, true);
  // (planes [KP, C) were not contracted: the output kernel's TMA reads them as zeros past its plane bound, so they need no memset)
  tri90::triOutGated(pb, pair, n, np8, pre + ".", residual, output, 16.f, nullptr, KP);
}
#else
;
#endif
#include "chai_triout90_host.cuh"
// Fused dual parallel triangles (Chai-1): compute both outgoing and incoming contractions off src,
// then fuse both gated outputs (and optionally the 512-wide pair transition) into one pass over src -> dst.
LF_ONCE_T bool triangle256DualBf16(float* pair, const float* mask, int n, int np,
                                const std::string& preOut, const std::string& preIn, float alpha, float* output,
                                const std::string& preTrans = "")
#if LF_BODY_T
{
  constexpr int C = tri90::CZ;
  np = tri16Ld(n, np);
  const size_t plane = (size_t)np * np;
  auto* a = scratch<__nv_bfloat16>("tri.abf", 2 * plane * C);
  auto* b = a + plane * C;
  auto* prod1 = scratch<__nv_bfloat16>("tri.pbf", plane * C);
  auto* prod2 = scratch<__nv_bfloat16>("tri.pbf2", plane * C);
  auto contract = [&](bool outgoing, const std::string& pre, __nv_bfloat16* prod) {
    const bool transpose = !outgoing && np != n;
    tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", a, nullptr, n, np, transpose, false, 0, 16.f, (n + 7) / 8 * 8);
    if (np == n) {
      triContractBf16(outgoing, np, plane, C, alpha, a, b, prod);
    } else {
      const int le = (n + 7) / 8 * 8;
      bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, le, le, le, alpha, transpose ? a : b, np, plane,
                transpose ? b : a, np, plane, prod, np, plane, C);
    }
  };
  contract(true, preOut, prod1);
  contract(false, preIn, prod2);
#if LF_CHAI_SHARED_TRIOUT && defined(LF_AF3_MAIN_TU)
  if (!preTrans.empty() && chai_dt90::triOutDualTrans16(prod1, prod2, pair, output, n, np, preOut + ".", preIn + ".", preTrans + ".")) return true;
#endif
  if (!preTrans.empty() && tri90::triOutDualTrans16(prod1, prod2, pair, output, n, np, preOut + ".", preIn + ".", preTrans + ".")) return true;
  tri90::triOutDual(prod1, prod2, pair, output, n, np, preOut + ".", preIn + ".");
  return false;
}
#else
;
#endif
LF_ONCE_T bool triangle256Dual(float* pair, const float* mask, int n, int np8,
                            const std::string& preOut, const std::string& preIn, float* output,
                            const std::string& preTrans = "")
#if LF_BODY_T
{
  constexpr int C = tri90::CZ;
  static const bool ldAlign = true;
  const int ld8 = (ldAlign && np8 != n && tri90::smCount() == 114)
                    ? (np8 < 512 ? ((np8 + 31) & ~31) : ((np8 + 63) & ~63)) : np8;
  const size_t csA = (size_t)np8 * ld8, csC = (size_t)np8 * np8;
  uint8_t* ab8 = scratch<uint8_t>("tri.ab90f8", 2 * csA * C);
  auto* pb1 = scratch<__nv_bfloat16>("tri.pbf", csC * C);
  auto* pb2 = scratch<__nv_bfloat16>("tri.pbf2", csC * C);
  const int mC = triangleWideContractM(n, np8);
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, preOut + ".", ab8, nullptr, n, np8, false, true, ld8);
  e8Sat("trunk: triangle planes, 256 channels", ab8, 2 * csA * C, csA, (size_t)ld8, (size_t)n);
  triContractTN(mC, ld8, csA, np8, csC, C, 1.f, ab8, ab8 + csA * C, pb1, true);
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, preIn + ".", ab8, nullptr, n, np8, true, true, ld8);
  e8Sat("trunk: triangle planes, 256 channels", ab8, 2 * csA * C, csA, (size_t)ld8, (size_t)n);
  triContractTN(mC, ld8, csA, np8, csC, C, 1.f, ab8 + csA * C, ab8, pb2, true);
#if LF_CHAI_SHARED_TRIOUT8 && defined(LF_AF3_MAIN_TU)
  if (!preTrans.empty() && chai_dt90::triOutDualTrans8(pb1, pb2, pair, output, n, np8, preOut + ".", preIn + ".", preTrans + ".")) return true;
#endif
  if (!preTrans.empty() && tri90::triOutDualTrans(pb1, pb2, pair, output, n, np8, preOut + ".", preIn + ".", preTrans + ".")) return true;
  tri90::triOutDual(pb1, pb2, pair, output, n, np8, preOut + ".", preIn + ".");
  return false;
}
#else
;
#endif
// Called both before arming the Hopper fusion and by triangle itself. Both
// directions use the same planes even when the input kernel runs separately.
template <class T>
inline bool triangleWhole(float* pair, int n, int C, int np
#if LF_TRI_WHOLE_FIT_FIX
                          , const std::string& pre = {}
#endif
                          ) {
  if (TIGHT_STACK || mg::splitting(pair)) return false;
#if LF_TRI_WHOLE_FIT_FIX
  const bool biased = !pre.empty() && triangleBiased(pre);
  const bool wide = !biased && std::is_same_v<T, half> && wideTriWidth(C) && n >= FUSED_WIDE_MIN_TOKENS && bf16Tensor() &&
                    maxSharedPerSm() >= 96 * 1024 && fitsSmem(wideTriFitsSmem(C));
#else
  const bool wide = std::is_same_v<T, half> && wideTriWidth(C) && n >= FUSED_WIDE_MIN_TOKENS && bf16Tensor() &&
                    maxSharedPerSm() >= 96 * 1024 && fitsSmem(wideTriFitsSmem(C));
#endif
  const bool hopper = wide && hopperKernels();
  if (hopper && C == 128 && PAIR16 && into(pair) == pair && n >= h90TriMin() && !SCRATCH_NS) {
    const size_t ld = trianglePlaneSize(n, C), plane = ld * ld * C;
    // tin90::run/run16 require a multiple of 16. Both return through runGated
    // before allocating t2whole. Budget the cuBLASLt fallback workspace too.
    if (ld % 16 == 0 && fp8TriHopper())
      return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                            {"tri.fp8ws", TRI_FP8_WS_LIMIT} });
    if (ld % 16 == 0 && !fp8Tensor())
      return leverForScratch("tri.whole", { {"tri.abf16", 2 * plane}, {"tri.bbf16", 2 * plane}, {"tri.pbf", 2 * plane} });
  }
  // Preserve the off-Hopper estimate including the f16 gate (KITE, QWEN3).
  // Count the smaller FP8 planes only at C=128.
#if LF_TRI_WHOLE_FIT_FIX
  const bool planesFused = wide && !hopper;
  if (planesFused && C == 128 && fp8Tensor()) {
    const size_t ld = trianglePlaneSize(n, C), plane = ld * ld * C;
    const bool skipT2 = !pre.empty() && into(pair) == pair && live::planes(pre, C) == C &&
                        f8a::triOutG8CanRun(pair, (int)ld, C) &&
                        (!capturingNow() || f8a::triTiles8Ready(pre));
    if (skipT2)
      return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                            {"tri.fp8ws", TRI_FP8_WS_LIMIT} });
    return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                          {"tri.t2whole", 2 * plane}, {"tri.fp8ws", TRI_FP8_WS_LIMIT} });
  }
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
  // (triwa::readyIn and runIn exist only in the main TU, so outside it these buffers are never taken.)
  // triwide_ada chunks every width isWideC() admits - 256, 320, 384, 448, 512 - not only 256, and takes
  // tri.adax and tri.adari for that chunk. Count them at every width, in one place, and ask triwa itself
  // whether the launch would run rather than restating its test here. Its form is the two e4m3 input
  // planes, the BF16 product and the f16 gate: never tri.abf16 / tri.bbf16, which is why this is a sized
  // branch and not two more names on the 8-bytes-an-element fallback.
  if (planesFused && fp8Tensor() && ccOf() == 89 && !pre.empty() &&
      triwa::readyIn(pre, C, live::planes(pre, C))) {
    const size_t ld = trianglePlaneSize(n, C), cs = ld * ld, plane = cs * C;
    const size_t allocPad = triwa::chunkPadRows(C, cs);
    return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                          {"tri.t2whole", 2 * plane}, {"tri.fp8ws", TRI_FP8_WS_LIMIT},
                                          {"tri.adax", allocPad * (size_t)C},
                                          {"tri.adari", allocPad * sizeof(float)} });
  }
#endif
  if (planesFused && C == 256 && fp8Tensor()) {
    const size_t ld = trianglePlaneSize(n, C), cs = ld * ld, plane = cs * C;
#if LF_MXFP8_TRIIN_SM12 && !LF_MXFP8_TRIIN_1P256_SM12
    if (ccOf() == 120 || ccOf() == 121) {
      const int rChunk = std::max(128, (int)((mx8ti12::CHUNK_X8_BYTES / (size_t)C) / 128 * 128));
      const size_t allocPad = ((size_t)std::min<size_t>((size_t)rChunk, cs) + 127) & ~(size_t)127;
      return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                            {"tri.t2whole", 2 * plane}, {"tri.fp8ws", TRI_FP8_WS_LIMIT},
                                            {"tri.mx8x", allocPad * (size_t)C},
                                            {"tri.mx8sfx", (size_t)(C >> 6) * allocPad * sizeof(uint16_t)} });
    }
#endif
    if (ccOf() == 100) {
      const size_t statsBytes = (size_t)n * (size_t)n * sizeof(float2);
      return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                            {"tri.t2whole", 2 * plane}, {"tri.fp8ws", TRI_FP8_WS_LIMIT},
                                            {"tri.stats", statsBytes} });
    }
    return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                          {"tri.t2whole", 2 * plane}, {"tri.fp8ws", TRI_FP8_WS_LIMIT} });
  }
  // Ada at 320 to 512 channels when no fused input kernel takes the call (LF_TRI_WIDE_ADA off, or its weights not
  // ready): the FP8 GEMM fallback lays its planes at trianglePlaneSize's pitch, not np's (632 tokens: 640, not 632),
  // and takes a 16-bit LayerNorm plane beside the e4m3 inputs, the BF16 product and the f16 gate - 8 bytes an element,
  // plus the contraction's workspace. The fallback below counted np's pitch and no workspace: 31,260,672 bytes short
  // at 632 tokens and 384 channels before the workspace (CZ, #1294). Never less than that fallback asks.
  if (planesFused && C > 256 && fp8Tensor() && ccOf() == 89) {
    const size_t ld = trianglePlaneSize(n, C), plane = ld * ld * C;
    return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                          {"tri.t2whole", 2 * plane}, {"tri.lnplane", 2 * plane},
                                          {"tri.fp8ws", TRI_FP8_WS_LIMIT} });
  }
#else
  const bool planesFused = wide && !hopper;
  if (planesFused && C == 128 && fp8Tensor()) {
    const size_t ld = trianglePlaneSize(n, C);
    return lever("tri.whole", 6 * ld * ld * C, { "tri.a8", "tri.b8", "tri.pbf", "tri.t2whole" });
  }
#endif
  // The non-Hopper BF16 GEMM fallback normalizes into a fifth plane while
  // both operands, the product and the gate are live. Use its actual np pitch
  // and cap any credit from a larger buffer previously held in the same slot.
  if (planesFused && C >= 384 && !fp8Tensor() && !fp8TriHopper() && fitsSmem(triInGemmSmem())) {
    bool needsLn = C == 384 || C == 512;
#if LF_WIDEGEMM80
    if (C == 448 && PAIR16 && widegemm80::eligibleCard()) needsLn = true;
#endif
#if LF_TRIIN16_REG80 && defined(LF_AF3_MAIN_TU)
    if (needsLn && PAIR16 && triin16_reg80::willRun(
#if LF_TRI_WHOLE_FIT_FIX
            pre
#else
            std::string{}
#endif
            , C, n, np)) needsLn = false;
#endif
    if (needsLn) {
      const size_t bytes = (size_t)np * np * C * sizeof(half);
      return leverForScratch("tri.whole", { {"tri.abf", bytes}, {"tri.bbf", bytes}, {"tri.pbf", bytes},
                                            {"tri.t2whole", bytes}, {"tri.lnplane", bytes} });
    }
  }
  return lever("tri.whole", (planesFused ? 8 : 10) * (size_t)np * np * C,
               { "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.abf16", "tri.bbf16", "tri.pbf", "tri.t2whole" });
}
// (Ada's: rdk, #261 - its last digits change, on since FoldBench passed it on an L40S)
#ifndef LF_TRI64_WIDE_SM89
#define LF_TRI64_WIDE_SM89 1
#endif
#ifndef LF_TRI64_WIDE_SM80
#define LF_TRI64_WIDE_SM80 1
#endif
namespace tri64e {      // (tri64e.cuh, which wants flash.cuh's tensor core helpers)
inline bool on(int Cz, int HW, bool biased, int n, size_t cs);
inline void runIn(const float* pair, const float* mask, const float* lnS, const float* lnO, const half* wt, half* a, half* b, size_t cs, int n, int np);
inline void runOut(const float* prod, const float* cnS, const float* cnO, const float* lnS, const float* lnO, const half* wo, const half* wg,
                   float* pair, size_t cs, int n, int np);
}
#ifndef LF_MOL1_COMPACT_SCRATCH
#define LF_MOL1_COMPACT_SCRATCH 0
#endif
// Keep the gate at C and the operands and product at least K wide, including
// the center-norm stand-ins. Keep a shared slot shared even across small jobs.
template <class T>
inline size_t triPlaneElements(size_t plane, int C, int K) {
#if LF_MOL1_COMPACT_SCRATCH
  const size_t floor = SHARED_MIN / sizeof(T);
  if (K < C) return plane * C < floor ? plane * K : std::max(plane * K, floor);
#else
  (void)K;
#endif
  return plane * C;
}
// Ada INT8 experiments (#1360, #1365). Keep the same choice in the
// eager sizing pass and the graph. Never create a pack during capture.
#ifndef LF_TI8F_SM89
#define LF_TI8F_SM89 0
#endif
#if (LF_TRI8_WIDE_SM89 || LF_TI8F_SM89) && defined(LF_AF3_MAIN_TU)
inline bool adaInt8Eligible(const std::string& pre) {
  return ccOf() == 89 && fp8Tensor() && lfmath::allowApprox() && !INT8_HELD &&
         !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !SCRATCH_NS &&
         pre.compare(0, 11, "confidence.") != 0 && pre.compare(0, 14, "ddeConfidence.") != 0 &&
         pre.compare(0, 9, "affinity.") != 0;
}
#endif
// Does the INT8 transition (ti8f) take this call, so that #691's wide-Ada transition should stand aside? Every condition of
// the ti8f block below, the packed-weight lookup included, so a true answer means that block runs the kernel. 1 on, 0 off.
#ifndef LF_TI8F_PREFER_SM89
#define LF_TI8F_PREFER_SM89 0
#endif
#if LF_TRI_CHROUTE_Q4 && defined(LF_AF3_MAIN_TU)
namespace trimul_chroute_q4 {
inline LF_TLS bool modelOn = false;
// Private to the trunk. A captured graph may retain the pointer across the
// intervening MSA, template and pairformer scratch releases.
constexpr const char* workKey = "chq4.work";
inline bool tryProduct(const std::string& pre, bool outgoing, int np, size_t cs, int C, int products,
                       float alpha, const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p) {
  if (!modelOn || SCRATCH_NS || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD ||
      strcmp(MEM_PHASE, "trunk") != 0 || products > C ||
      !eligible(ccOf(), np, np, cs, np, cs, products)) return false;
  static const std::string head = "trunk.pairformerBlocks.";
  if (pre.compare(0, head.size(), head) != 0) return false;
  const int k = std::atoi(pre.c_str() + head.size());
  if (!M.has(head + std::to_string(k + 1) + ".singleChannels")) return false;

  // Reserve for the full stack width even when the first triangle has fewer
  // live planes. The channel split and pointer lists are rebuilt on device.
  const size_t bytes = scratchBytes(np, C);
  auto plan = LEVERS.find(workKey);
  if (plan == LEVERS.end()) {
    if (capturingNow() || !leverForScratch(workKey, {{workKey, bytes}})) return false;
    if (!scratch<unsigned char>(workKey, bytes, false)) {
      LEVERS.at(workKey).taken = false;
      SCRATCH_ASKED.erase(workKey);
      return false;
    }
    (void)fl90::pvOvfDev();
  } else if (!plan->second.taken || plan->second.reserved < bytes) return false;
  auto held = SCRATCH.find(workKey);
  if (held == SCRATCH.end() || !held->second.first || held->second.second < bytes || !fl90::pvOvfSlot()) return false;
  fl90::PV_HACC_USED = true;
  CB(run(H, STREAM, outgoing, np, np, cs, np, cs, products, alpha, a, b, p,
         static_cast<unsigned char*>(held->second.first), fl90::pvOvfSlot()));
  return true;
}
}  // namespace trimul_chroute_q4
#endif

// The 128-channel triangle's three fused kernels, on operand planes of type AB.
// Everything below them is already templated - triIn128<TA> writes its planes as TA, triOut128<TP> reads
// its product as TP - and only this block's declarations were fixed at bf16.  AB = half is for a card
// without bf16 tensor cores, where cuBLAS's bf16 answer for the contraction is an fp32 emulation.
// The product follows the operands: bf16 beside f16 operands is not a pair cuBLAS offers at all.
// (Mainline 4275eac0 keeps the contraction's FP32 sum here instead; this branch keeps the f16 product,
// which is the form measured faster, and sizes its divisor from the longest fold.)
// It is scaled by 2^-S first (S = 6 for R14, otherwise LF_TRI_AB_SCALE_LOG2, default 5), because f16 tops out at 65,504 while
// this product runs well past that on the longer folds; nothing scales it back, since its only reader is
// the centre norm.  A LayerNorm is invariant under a uniform power-of-two scaling only if the epsilon
// under its rsqrt shrinks with the variance - by 4^S - so the out kernel is told S (its SCL template
// parameter) and the floor is 1e-5f / 4^SCL; left at 1e-5f it is not a rounding-level difference but a
// different function of the same input.  The divisor is sized by the longest fold measured, not by the
// shortest.
template <class AB, int SCALE = LF_TRI_AB_SCALE_LOG2>
inline void triangleFused128(float* pair, const float* mask, int n, int np, size_t cs, int C, const std::string& pre,
                             const std::string& pg, bool outgoing, float alpha, half* t2) {
  constexpr bool bf16ab = std::is_same_v<AB, __nv_bfloat16>;
  using PB = std::conditional_t<bf16ab, __nv_bfloat16, half>;
  AB* ab = reinterpret_cast<AB*>(scratch<__nv_bfloat16>("tri.abf", cs * C));      // the same bytes, the plane's type
  AB* bb = reinterpret_cast<AB*>(scratch<__nv_bfloat16>("tri.bbf", cs * C));
  PB* pb = scratch<PB>("tri.pbf", cs * C);  // same two-byte plane and scratch accounting on either arm
  bool inDone = false;
  if constexpr (bf16ab)      // (the warp-set form is an sm_80 build, bf16 alone)
    inDone = triInSets(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                       triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16),
                       reinterpret_cast<__nv_bfloat16*>(ab), reinterpret_cast<__nv_bfloat16*>(bb), t2, n, np, cs, nullptr);
  if (!inDone) triIn128<AB>(pair, mask, pre, pg, ab, bb, t2, n, np, cs);
  // One knob for the divisor: the operand scale and the epsilon under the centre norm's rsqrt have to
  // come from the same number, or the norm stops being the same function of the data.  SCL is 0 on the
  // bf16 arm. A forced LF_TRI_AB_SCALE_LOG2=0 gives an unscaled probe for the overflow check.
  constexpr int SCL = bf16ab ? 0 : SCALE;
  constexpr float abScale = 1.f / (float)(1u << SCL);
#if LF_TRI_CHROUTE_Q4 && defined(LF_AF3_MAIN_TU)
  bool routed = false;
  if constexpr (bf16ab) routed = trimul_chroute_q4::tryProduct(pre, outgoing, np, cs, C, C, alpha, ab, bb, pb);
  if (!routed)
#endif
    triContractBf16(outgoing, np, cs, C, alpha * abScale, ab, bb, pb, false, cudaType<AB>(), cudaType<PB>());
  TriOutAux<PB, false> aux = nullptr;
  if constexpr (!bf16ab) {
    // The caller excludes held jobs and ensures this slot exists before capture.
    aux = fl90::pvOvfDev();
    fl90::PV_HACC_USED = true;
  }
  if constexpr (bf16ab)
    if (triOutSets(reinterpret_cast<__nv_bfloat16*>(pb), W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                   Wh(pre + ".outputProjection"), nullptr, t2, into(pair), n, np, cs)) return;
#if LF_TRI_OB0_SM75 && LF_TRI_F16_AB == 1
  if constexpr (!bf16ab && SCL == 6) {
    if (TRI_F16_AB_T4) {
      triOutLaunch<half, 2, false, SCL>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                        Wh(pre + ".outputProjection"), aux, t2, into(pair), n, np, cs);
      return;
    }
  }
#endif
  triOut128<PB, SCL>(pb, pre, t2, into(pair), n, np, cs, aux);
}

template <class T>
void triangle(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
              bool divideByLength)
#if LF_BODY_P
{
  if (isDeadTriangle(pre)) {
#if LF_GT3_TIN8 || LF_ROWCOL8
    if (outgoing) gout90::FUSE_TIN8 = {};
#endif
#if LF_TOUTW90_TIN8
    toutw90::FUSE_TIN8 = {};
#endif
#if LF_TOUTW90_GIN8
    toutw90::DEFER_GIN8 = {};
#endif
#if LF_TOUTW16_TIN16
    tinw90::FUSE_TOUT16 = {};
#endif
#if LF_TOUTW16_GIN16
    ginw90::DEFER_GIN16 = {};
#endif
    if (tin90::LNH.want) tin90::lnhStandalone();      // (the block before's pair logits, asked of this triangle: made before an update writes the pair - CODEX's finding)
    return;
  }
  if (MASK_ALL_ONES) mask = nullptr;     // every token real: the mask multiplies by one - skipped, in both paths
  size_t pairs = (size_t)n * n;
  // the hidden width H: the projection's 2H columns over two - C in every model but one, Protenix v1's (Helico's) template
  // stack, whose triangle is 128 wide on a 64-channel pair (protenix2's, v2, is 64). Every fused and blocked form below
  // assumes H == C, so a wider triangle takes the unfused form - a 64-channel template stack's own already
  const int HW = (int)(lenW(pre + ".projection") / (2 * (size_t)C));
  if ((size_t)2 * HW * C != lenW(pre + ".projection") || HW <= 0) {
    fprintf(stderr, "%s.projection has %zu elements, not C %d x 2H\n", pre.c_str(), lenW(pre + ".projection"), C); lfExit(1);
  }
  if (HW != C && (mg::splitting(pair) || TIGHT_STACK)) {
    fprintf(stderr, "%s: %d tokens do not fit here: this model's template triangle (%d wide on a %d-channel pair) runs on one GPU and not in pieces, so it needs more free memory or a shorter input\n", pre.c_str(), n, HW, C); lfExit(1);
  }
  // (LNH, trunk.cuh: armed single-track pair logits go to tin90's first call here; run standalone unless this surely reaches tin90)
  if (tin90::LNH.want) {
    const bool route = outgoing && !triangleBiased(pre) && std::is_same_v<T, half> && HW == C && C == 128 && PAIR16 && into(pair) == pair && hopperKernels() &&
                       n >= FUSED_WIDE_MIN_TOKENS && n >= h90TriMin() && !TIGHT_STACK && !mg::splitting(pair) && !shortPair(pairs, C) &&
                       (fp8TriHopper() || !fp8Tensor());
    if (!route) tin90::lnhStandalone();
  }
  // a, b and their product live in a PADDED np x np space per channel, np a multiple of 8, the
  // padding zero: the contraction is unchanged and cuBLAS's GEMM runs twice as fast on an aligned
  // size (1044: 5.4 against 2.7 ms the pair of them; 522 the same). A multiple of 8 is enough for
  // the GEMM, and 32 padded the fused kernels' rows too (68 tokens: 96^2 against 72^2): trunk
  // 76.6 -> 72.3 ms at 68 tokens, 442 -> 438 at 261, 1617 -> 1606 at 522, flat at 150 and 1044
  // (from 640 tokens a multiple of 16: cuBLAS's batched bf16 kernel is 6-16% slower on an odd multiple of 8 - A100 ed4b3a8 / H100A a2144cb)
  int np = triPlane16(n, true) ? (n + 15) / 16 * 16 : (n + 7) / 8 * 8;
  size_t cs = (size_t)np * np;
  // on a card short of room, in blocks of the output (triangleBlocked): no whole a, product or
  // LayerNorm'd plane - whichever kernels the device would otherwise run
  // (blocking costs time - a fifth of a trunk at 2096 tokens - so only where the whole form's operands,
  // product and gate, five planes, would not fit with room to spare)
  // (whichever form runs gives back the other's buffers first: scratch outlives the call, so a whole form
  // taken while there was room would otherwise sit beside the blocks of the next call, which had none)
  if (HW == C && (shortPair(pairs, C) || TIGHT_STACK || mg::splitting(pair))) {
    // (TIGHT_STACK: a narrower stack - the template's 64 channels - on a trunk short of room, where its own pair is
    // under the threshold but the card is not: its whole form, 1.5 GB at 1530 tokens, was what ran out)
    // (multi-GPU: the blocked form, whose blocks the ranks share)
    if (!triangleWhole<T>(pair, n, C, np
#if LF_TRI_WHOLE_FIT_FIX
                          , pre
#endif
                          )) {
#if LF_TRI_WHOLE_FIT_FIX
      releaseScratch({ "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.abf16", "tri.bbf16", "tri.pbf", "tri.t2whole", "tri.a8", "tri.b8", "tri.lnplane", "tri.mxrhad64",
                       "tri.stats", "tri.adax", "tri.adari", "tri.mx8x", "tri.mx8sfx" });
#else
      releaseScratch({ "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.abf16", "tri.bbf16", "tri.pbf", "tri.t2whole", "tri.a8", "tri.b8", "tri.lnplane", "tri.mxrhad64" });
#endif
      triangleBlocked<T>(pair, mask, n, C, pre, outgoing, divideByLength, np);
      return;
    }
    releaseScratch({ "trib." });
  }
  std::string pg = projectionGate(pre, C, HW);
  const bool biased = triangleBiased(pre);
  T *a = nullptr, *b = nullptr;
  float* prod = nullptr;          // f32: in f16 the contraction (a sum over n of products) overflows
  auto buffers = [&](bool writesPad = false) {
    a = scratch<T>("tri.a", cs * HW); b = scratch<T>("tri.b", cs * HW); prod = scratch<float>("tri.prod", cs * HW);
    if (np != n && !writesPad) {  // the padding is written by nothing here unless triGateK covers cs
      CK(cudaMemsetAsync(a, 0, cs * HW * sizeof(T), STREAM)); CK(cudaMemsetAsync(b, 0, cs * HW * sizeof(T), STREAM));
    }
  };
  float alpha = divideByLength ? 1.f / n : 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  auto contract = [&]() {         // one n x n GEMM per channel: outgoing P = A B^T, incoming P = B^T A
    if (outgoing)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, &alpha, b, cudaType<T>(), np,
        cs, a, cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, np, cs, HW, CUBLAS_COMPUTE_32F, algo));
    else
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, &alpha, a, cudaType<T>(), np,
        cs, b, cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, np, cs, HW, CUBLAS_COMPUTE_32F, algo));
  };
  if constexpr (std::is_same_v<T, half>) {
#if LF_TRI_OB0_SM75 && LF_TRI_F16_AB == 1
    // T4 has 64 KiB per block. triInRaw selects four warps (50,176 B).
    // Two output warps keep the persistent weight and both product stages
    // (65,024 B). Four would need 70,656 B even without double buffering.
    // Route before the wide fallback. Held jobs and overflow retries must
    // follow the original T4 path, including its f32 product.
    if (TRI_F16_AB_T4 && C == 128 && HW == C && !biased &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && (fl90::pvOvfSlot() || !capturingNow()) &&
        fitsSmem(triInSmem(4)) && fitsSmem(triOutPSmem<half>(2))) {
      half* t2 = scratch<half>("tri.t2whole", cs * C);
      triangleFused128<half, 6>(pair, mask, n, np, cs, C, pre, pg, outgoing, alpha, t2);
      return;
    }
#endif
    // 🔴 AT 128 CHANNELS THE STREAMING KERNELS BEAT THE NARROW ONES on an SM with an A100's shared memory: the input
    // kernel at two row tiles a warp, and the output kernel streaming its weight 16 columns a stage (four blocks an SM)
    // where triOutPK holds the whole 128 x 128 weight (one block an SM, 255 registers, the tensor pipe at 10%). The
    // triangle's kernels 339 -> 313 ms at 494 tokens, the trunk -1.6% there and -1% at 261; 5CAJ with its alignment
    // 1.970 -> 1.967 A, self-templated 0.206 -> 0.207, boltz2/rf3/openbind0 within rounding. ...and on a part with
    // ~100 KB an SM too, measured on Colab's RTX PRO 6000 (sm_120): the triangle's two kernels 742 -> 615 ms of a
    // 988-token fold, the trunk 3185 -> 3063 ms, and -1% of a 2,964-token pass. A T4 (64 KB) keeps the narrow ones; an
    // L4 (100 KB) takes the streaming ones, unmeasured
    static_assert(!LF_ON_SM90A || (FUSED_WIDE_MIN_TOKENS <= 80 && MIN_BLOCKS > 50),
                  "revisit the eight-warp triInK and triOutPK guards for unbiased C128");
    const bool wide128 = maxSharedPerSm() >= 96 * 1024 && bf16Tensor();
    bool narrowFused = C == 128 && !wide128 && triFusedFits<__nv_bfloat16>() && !biased;
    // (384 and 512 channels - OpenDDE, IntelliFold-2 - too: their unfused triangle was the LN, a [C, 4C] GEMM, the gate,
    // the centre norm, two GEMMs and a gated add)
    // Template-stack C=64 triangles on Hopper via fused wide BF16 path (AF3_TRI64_WIDE=0 restores unfused).
    static const bool tri64Wide = true;
    bool wide = !biased && HW == C && ((C != 128 && wideTriWidth(C)) || (C == 128 && !narrowFused) ||
                            (C == 64 && tri64Wide && (hopperKernels() || (LF_TRI64_WIDE_SM89 && ccOf() == 89) ||
                             (LF_TRI64_WIDE_SM80 && bf16Kernels() && (ccOf() == 80 || ccOf() == 86) && !(into(pair) == pair && tri64e::on(C, HW, biased, n, cs)))))) && fitsSmem(wideTriFitsSmem(C));
    if (n >= FUSED_WIDE_MIN_TOKENS && wide) {
      // LN, the projection, the gate and the gating linear in one kernel (writing the padding), the f16
      // contraction into f32, then the centre norm, the output projection, the gate and the residual
      // FP8 operands where the card has FP8 tensor instructions (fp8Tensor, at 128 and 256 channels): both directions in
      // the outgoing layout - the incoming one's input kernel reading the pair transposed (RectMap's T) - through an e4m3
      // GEMM into the bf16 product, on a plane padded to 16 (an FP8 GEMM's leading dimensions)
      // Hopper C > 256 (OpenDDE 384, IntelliFold-2 512, Mol-1 320/448): default FP8 ON (AF3_WIDE_FP8=0 disables).
      static const bool wideFp8 = true;
      const bool f8 = C != 64 && bf16Tensor() && (fp8Tensor() || fp8TriHopper()) && !(fp8TriHopper() && C > 256 && !wideFp8);
      // (...a Hopper card: to the next 32 at the padded sizes where cuBLASLt's FP8 contraction is 7%+ faster there than on the
      // odd 16 below - ef2/src/trunk.cuh's table, the same sizes at 128 planes as at 256 (us a call, 128: 272 20 / 288 18, 304
      // 25 / 320 21, 528 81 / 544 65, 688 151 / 704 105). AF3_LP32=0 for 16)
      const int np8 = trianglePlaneSize(n, C);
      const size_t cs8 = (size_t)np8 * np8;
      if (C == tri90::CZ && hopperTriangle16(n)) {
        triangle256Bf16(pair, mask, n, n <= 320 ? ((n + 15) & ~15) : np8, pre, outgoing, alpha, into(pair));
        return;
      }
      if (f8) {
        using F8 = __nv_fp8_e4m3;
        int slots8 = C;
#if LF_MOL1_TMA_LIVE && defined(LF_AF3_MAIN_TU)
        int liveBatch8 = 0;
        if ((C == 320 || C == 448) && PAIR16 && approxAllowed(1) && M.flag("trunk.dialect.pairMixer") &&
            hopperKernels() && fp8TriHopper() && n >= h90TriMin() && !(np8 & 15)) {
          const int padded = live::planes(pre, C);
          if (padded == 64 || padded == 128) {
            liveBatch8 = std::max(8, (live::products(pre, C) + 7) & ~7);
            // Form 2 rounds inputs up to 32. Its fallback writes at most padded.
#if LF_MOL1_TMA_LIVE >= 2
            if (liveBatch8 < padded) slots8 = padded;
#endif
          }
        }
#endif
#if LF_TOUTW90_GIN8
        const size_t pbBytes = triPlaneElements<__nv_bfloat16>(cs8, C, slots8) * sizeof(__nv_bfloat16);
        const size_t t2Bytes = cs8 * (size_t)C * sizeof(half);
        const bool deferGin8 = !outgoing && C == 320 && toutw90::DEFER_GIN8.want &&
                               toutw90::DEFER_GIN8.C == C && toutw90::DEFER_GIN8.L == n &&
                               toutw90::DEFER_GIN8.pair == pair && live::planes(pre, C) <= 128 &&
                               leverForScratch("toutgin.priv", { {"toutgin.pbf", pbBytes}, {"toutgin.t2whole", t2Bytes} });
        if (!outgoing && !deferGin8) toutw90::DEFER_GIN8 = {};
        __nv_bfloat16* pb = scratch<__nv_bfloat16>(deferGin8 ? "toutgin.pbf" : "tri.pbf", triPlaneElements<__nv_bfloat16>(cs8, C, slots8));
        if (deferGin8) toutw90::DEFER_GIN8.pb = pb;
#else
        __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", triPlaneElements<__nv_bfloat16>(cs8, C, slots8));
#endif
        // (a Hopper card at 256 channels: ESMFold2's kernels - ef2/src/triin90.cuh, pair90.cuh - the planes e4m3 in one allocation, the
        // output kernel making the gate itself; as ef2/src/trunk.cuh calls them)
        // (a GH200, trunk ms warm: Protenix-2 301 -> 246 at 256 tokens, 1,220 -> 1,020 at 512; Chai-1 216 -> 196, 913 -> 835. 5CAJ
        // with its alignment, the old kernels against these: Protenix-2 pLDDT 94.90 / 94.89 and 0.04 A apart, Chai-1 93.76 / 93.77
        // and 0.04 A)
        if (C == tri90::CZ && PAIR16 && fp8TriHopper() && tri90::use(n)) {      // (chai-1's parallel update: the residual into(pair))
          triangle256(pair, mask, n, np8, pre, outgoing, pb, into(pair));
          return;
        }
#if LF_TOUTW90_TIN8
        int abSlots8 = slots8;
        if (outgoing && toutw90::FUSE_TIN8.want && toutw90::FUSE_TIN8.C == C && toutw90::FUSE_TIN8.slots8 > abSlots8)
          abSlots8 = toutw90::FUSE_TIN8.slots8;
        const size_t abElems8 = triPlaneElements<F8>(cs8, C, abSlots8);
#else
        const size_t abElems8 = triPlaneElements<F8>(cs8, C, slots8);
#endif
        F8* a8 = scratch<F8>("tri.a8", abElems8); F8* b8 = scratch<F8>("tri.b8", abElems8);
        // (a Hopper card at 128 channels: tin90 without t2 + tout90::runGated - eliminates the t2 write & read;
        //  with FUSE_TIN8, TriOut's toutgTin90K8 also produces TriIn's e4m3 planes in registers, eliminating the 70 MB pair read)
#if LF_GT3_TIN8 || LF_ROWCOL8
        const bool skipGtTin8 = outgoing && gout90::FUSE_TIN8.done &&
                                gout90::FUSE_TIN8.L == n && gout90::FUSE_TIN8.Lp == np8 &&
                                !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        F8* inA8 = skipGtTin8 ? reinterpret_cast<F8*>(gout90::FUSE_TIN8.a8) : a8;
        F8* inB8 = skipGtTin8 ? reinterpret_cast<F8*>(gout90::FUSE_TIN8.b8) : b8;
        if (outgoing) gout90::FUSE_TIN8 = {};
        const bool skipTin8 = (!outgoing && tout90::FUSE_TIN8.done &&
                               tout90::FUSE_TIN8.a8 == (uint8_t*)a8 && tout90::FUSE_TIN8.b8 == (uint8_t*)b8) || skipGtTin8;
        if (!outgoing) tout90::FUSE_TIN8 = {};
        if (skipGtTin8 && tin90::LNH.want) tin90::lnhStandalone();
#else
        F8* inA8 = a8; F8* inB8 = b8;
        const bool skipTin8 = !outgoing && tout90::FUSE_TIN8.done && tout90::FUSE_TIN8.a8 == (uint8_t*)a8 && tout90::FUSE_TIN8.b8 == (uint8_t*)b8;
        if (skipTin8) tout90::FUSE_TIN8 = {};
#endif
#if defined(LF_AF3_MAIN_TU)
        // (tin90's products in e4m3 as toutgTin90K8H's already are, with its weight)
        static const bool tinE8 = LF_TT8H && haccAllowed();
        tin90::E8_WEIGHT = tinE8 && n >= LF_TT8H_MIN ? tout90::tinE8Weight : nullptr;
        struct Drop { ~Drop() { tin90::E8_WEIGHT = nullptr; } } drop;
#endif
        if (C == 128 && PAIR16 && fp8TriHopper() && into(pair) == pair &&
            (skipTin8 || tin90::run(true, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                    Wh(pre + ".projection"), Wh(pre + ".gate"), nullptr, (uint8_t*)a8, (uint8_t*)b8, nullptr, n, np8, !outgoing))) {
          e8Sat("trunk: triangle planes x1, 128 channels", inA8, cs8 * C, cs8, (size_t)np8, (size_t)n);
          e8Sat("trunk: triangle planes x1, 128 channels", inB8, cs8 * C, cs8, (size_t)np8, (size_t)n);
          const bool fuseTin8 = outgoing && tout90::canFuseTin8(n, np8);
          const int mC = triangleContractM(n) < np8 ? triangleContractM(n) : np8;
          const bool prodE8Dir = outgoing ? ((TRI_PROD8.mode & 1) != 0) : ((TRI_PROD8.mode & 2) != 0);
          bool useProdE8 = false;
          float* prodScPtr = (TRI_PROD8.enabled && prodE8Dir && (prod8Tokens(n) || (mC == np8 && tc8::takes400P8(np8, n, C))) &&
                              tout90::canConsumeProdE8(n, np8, outgoing))
                                 ? TRI_PROD8.lookupOrAdd(pre, useProdE8)
                                 : nullptr;
          const void* lhs = (outgoing && !fuseTin8) ? (const void*)inA8 : (const void*)inB8;
          const void* rhs = (outgoing && !fuseTin8) ? (const void*)inB8 : (const void*)inA8;
          if (useProdE8 && tc8::contract400P8(np8, cs8, C, alpha, lhs, rhs, reinterpret_cast<uint8_t*>(pb), n, prodScPtr)) {}
          else if (useProdE8) triContractTN8(mC, np8, cs8, C, alpha, lhs, rhs, reinterpret_cast<uint8_t*>(pb), CUDA_R_8F_E4M3, prodScPtr);
          else triContractTN(mC, np8, cs8, np8, cs8, C, alpha, lhs, rhs, pb, true, n);
          if (!outgoing && tin90::LNH.deferMode == 4) tin90::lnhFlushDeferred();
          if (fuseTin8) {
            tout90::FUSE_TIN8.a8 = (uint8_t*)a8; tout90::FUSE_TIN8.b8 = (uint8_t*)b8;
          }
          if (!tout90::runGated(true, pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, n, np8,
                                nullptr, nullptr, useProdE8, prodScPtr)) {
            fprintf(stderr, "tin90::run ran and tout90::runGated did not\n"); lfExit(1);
          }
          if (fuseTin8 && !tout90::FUSE_TIN8.done) {
            fprintf(stderr, "tout90::FUSE_TIN8 armed with transposed contraction but did not run\n"); lfExit(1);
          }
          return;
        }
        // (a small sm_120 card or sm_89: the output kernel makes the gate, no t2 is written or read)
        const bool outG8 = into(pair) == pair && live::planes(pre, C) == C && f8a::triOutG8Takes(pb, pair, np8, C)
#if LF_TRIIN8_BLOCKED || LF_TRI_WHOLE_FIT_FIX
            && (!capturingNow() || f8a::triTiles8Ready(pre))
#endif
            ;
        const bool skipTinG8 = !outgoing && outG8 && C == 128 && f8a::FUSE_TIN_G8.done &&
                               f8a::FUSE_TIN_G8.a8 == a8 && f8a::FUSE_TIN_G8.b8 == b8 &&
                               f8a::FUSE_TIN_G8.n == n && f8a::FUSE_TIN_G8.np == np8;
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
        const float* fusedTp8Sc = skipTinG8 ? f8a::FUSE_TIN_G8.inSc : nullptr;
        unsigned* fusedTp8Ovf = skipTinG8 ? f8a::FUSE_TIN_G8.inOvf : nullptr;
#endif
        if (skipTinG8) f8a::FUSE_TIN_G8 = {};
#if LF_TOUTW90_GIN8
        bool privOutT2 = false;
#if LF_TOUTW90_TIN8
        if (outgoing && C == 320 && toutw90::FUSE_TIN8.want && toutw90::FUSE_TIN8.privT2) {
          const size_t inPbBytes = triPlaneElements<__nv_bfloat16>(cs8, C, toutw90::FUSE_TIN8.slots8) * sizeof(__nv_bfloat16);
          privOutT2 = leverForScratch("toutgin.priv", { {"toutgin.pbf", inPbBytes}, {"toutgin.t2whole", t2Bytes} });
          if (!privOutT2 || outG8) toutw90::FUSE_TIN8.privT2 = false;
        }
#endif
        half* t2 = outG8 ? nullptr : scratch<half>((deferGin8 || privOutT2) ? "toutgin.t2whole" : "tri.t2whole", cs8 * C);
        if (deferGin8) {
          if (t2) toutw90::DEFER_GIN8.t2 = t2;
          else toutw90::DEFER_GIN8 = {};
        }
#else
        half* t2 = outG8 ? nullptr : scratch<half>("tri.t2whole", cs8 * C);
#endif
        RectMap rm; rm.T = !outgoing;
        wideTriWidths(C, [&](auto width) {
          constexpr int CC = decltype(width)::value, WO = 4;
          // (a B200: pair_tc5.cuh's triInTc where it takes this form)
#if LF_TC5_FP8 && defined(LF_AF3_MAIN_TU)
          const bool tcIn = !skipTinG8 && CC == 128 &&
            (tc5fp8::triInTc2F8Run(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                                   Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, !outgoing) ||
             ptc::triInTcRun(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                             Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, !outgoing));
#else
          const bool tcIn = !skipTinG8 && CC == 128 &&
            ptc::triInTcRun(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                            Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, !outgoing);
#endif
          // (...and tc5wide activation-stationary / wide_tc5.cuh's triWideTc from 256 channels)
#if LF_TC5_WIDE && defined(LF_AF3_MAIN_TU)
          bool tcWide = false;
          if constexpr (CC == 256 || CC == 320 || CC == 384 || CC == 448 || CC == 512)
            if (!skipTinG8 && C == CC && PAIR16
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
                && (!(CC == 256 && triin256_ldgb::archEligible()) || triin256_ldgb::capSafeWh(pre))
#endif
                )
              tcWide = tc5wide::triInWideRunF8<CC>(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                   Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                                                   (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, live::planes(pre, C), !outgoing);
          if (!skipTinG8 && !tcWide && CC >= 256 && PAIR16
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
              && (!(CC == 256 && triin256_ldgb::archEligible()) || triin256_ldgb::capSafeWh(pre))
#endif
              )
            tcWide = glu80::triWide(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                                    Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, CC, !outgoing);
#else
          const bool tcWide = !skipTinG8 && CC >= 256 && PAIR16 &&
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
            (!(CC == 256 && triin256_ldgb::archEligible()) || triin256_ldgb::capSafeWh(pre)) &&
#endif
            glu80::triWide(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                           Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, CC, !outgoing);
#endif
          // (an FP8 card: the input kernel itself on e4m3 MMAs, fp8host.cuh - triIn256K's form at 128 channels, half its
          // fragments and stage bytes; the f16-MMA kernels where that form does not apply)
          // ...writing the output gate t2 e4m3 as well (half the bytes the output kernel, at the memory, reads back: AF2's
          // triangleOutK 81 -> 66 ms at 522 residues on the same card)
          // (in t2's own buffer, which is twice the bytes an e4m3 gate wants: no second allocation, and the next call's
          // f16 path finds it at its own size)
          const int K = live::planes(pre, C);
#if LF_MX8TRI_LIVE_SM12 || LF_TRI_LIVE_PROD_SM89
          const int rawProd = (CC >= 256 && C == CC && K < C && (
#if LF_MX8TRI_LIVE_SM12
                                  ccOf() == 120 || ccOf() == 121
#if LF_TRI_LIVE_PROD_SM89
                                  || ccOf() == 89
#endif
#else
                                  ccOf() == 89
#endif
                                  )) ? live::products(pre, C) : K;
          const int prodLim = (rawProd >= 0 && rawProd < K) ? rawProd : K;
#else
          const int prodLim = K;
#endif
          const bool t28 = !skipTinG8 && !tcIn && CC == 128 && f8a::triIn8Applies(C);
          __nv_fp8_e4m3* t2q = t28 ? reinterpret_cast<__nv_fp8_e4m3*>(t2) : nullptr;
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
          unsigned* tp8Ovf = fusedTp8Ovf;
          const float* tp8Sc = (t28 && C == 128)
              ? triprod8h::plan(np8, cs8, C, K, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                Wh(pre + ".projection"), a8, b8, pb, &tp8Ovf)
              : fusedTp8Sc;
          const bool in8 = skipTinG8 || (t28 && (tp8Sc
              ? triprod8h::runIn(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16),
                                 pair, mask, (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, true, n, np8, cs8, rm, C, tp8Sc)
              : f8a::triIn8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16),
                            pair, mask, (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, true, n, np8, cs8, rm, C)));
          bool fuseTinG8 = outgoing && outG8 && in8 && f8a::toutTinG8Takes(pb, pair, a8, b8, n, np8);
          if (fuseTinG8 && tp8Sc) {
            // Plan for the incoming weights only after the real buffers are
            // known. A declined plan must keep the outgoing product untransposed.
            auto& f = f8a::FUSE_TIN_G8;
            if (K == C && cs8 == (size_t)np8 * np8 && f.inWp)
              f.inSc = triprod8h::plan(np8, cs8, C, K, f.inLnScale, f.inLnOffset, f.inWp, a8, b8, pb, &f.inOvf);
            fuseTinG8 = f.inSc != nullptr;
          }
          const bool fuseGinG8 = !outgoing && outG8 && in8 && f8a::toutGinP16Takes(pb, pair, n);
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
          const bool fuseGin8h12 = !outgoing && outG8 && in8 && !tp8Sc && !fuseGinG8 && toutgin8h12::takes(pb, pair, n, np8);
#else
          const bool fuseGin8h12 = false;
#endif
#else
          const bool in8 = skipTinG8 || (t28 &&
            f8a::triIn8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pair, mask,
                        (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, true, n, np8, cs8, rm, C));
          const bool fuseTinG8 = outgoing && outG8 && in8 && f8a::toutTinG8Takes(pb, pair, a8, b8, n, np8);
          const bool fuseGinG8 = !outgoing && outG8 && in8 && f8a::toutGinP16Takes(pb, pair, n);
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
          const bool fuseGin8h12 = !outgoing && outG8 && in8 && !fuseGinG8 && toutgin8h12::takes(pb, pair, n, np8);
#else
          const bool fuseGin8h12 = false;
#endif
#endif
          // (a Hopper card: tin90.cuh - the planes e4m3, the gate f16)
          const bool in90 = !tcIn && !in8 && CC == 128 &&
            tin90::run(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                       Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, !outgoing);
#if LF_MXFP8_TRIIN_SM12 && defined(LF_AF3_MAIN_TU)
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
          const bool skipMx12 = !outgoing && !tcIn && !tcWide && !in8 && !in90 && (CC == 320 || CC == 448) && C == CC &&
            mx8tt12::consume(pair, a8, b8, t2, n, np8, cs8, C, K);
#else
          constexpr bool skipMx12 = false;
#endif
          const bool inMx12 = skipMx12 || (!tcIn && !tcWide && !in8 && !in90 && CC >= 256 && C == CC &&
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
            (!(CC == 256 && triin256_ldgb::archEligible()) || triin256_ldgb::capSafeWh(pre)) &&
#endif
            mx8ti12::run(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                         Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                         a8, b8, t2, n, np8, cs8, C, K, !outgoing, prodLim));
#else
          constexpr bool inMx12 = false;
#endif
#if LF_TRI_WIDE_ADA && !LF_TRIWA_OUT_ONLY_SM89 && defined(LF_AF3_MAIN_TU)
          const bool inAda = !tcIn && !tcWide && !in8 && !in90 && !inMx12 && CC >= 256 && C == CC &&
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
            (!(CC == 256 && triin256_ldgb::archEligible()) || triin256_ldgb::capSafeWh(pre)) &&
#endif
            triwa::runIn(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                         Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                         a8, b8, t2, n, np8, cs8, C, K, !outgoing);
#else
          constexpr bool inAda = false;
#endif
          int inputPlanes = 0;
#if (LF_MOL1_TMA_LIVE || LF_TRI8_LIVE_H90) && defined(LF_AF3_MAIN_TU)
          int products = K;
#if LF_MOL1_TMA_LIVE
          if constexpr (CC == 320 || CC == 448) {
            if (liveBatch8 && !outG8 && !in8 && !inAda && !inMx12 && !tcWide && t2) {
              products = liveBatch8;
#if LF_MOL1_TMA_LIVE >= 2
              inputPlanes = (products + 31) & ~31;
#endif
            }
          }
#endif
#if LF_TRI8_LIVE_H90
          if constexpr (CC >= 320) {
            if (products == K && K < C && PAIR16 && t2 && !outG8 && !in8 && !inAda && !inMx12 && !tcWide &&
                approxAllowed(1) && hopperKernels() && fp8TriHopper() && n >= h90TriMin() && !(np8 & 15)) {
              products = std::max(8, (live::products(pre, C) + 7) & ~7);
#if LF_TRI8_LIVE_H90 >= 2
              // Reuse a fused incoming projection even if it formed extra zero planes.
#if LF_TOUTW90_TIN8
              if (outgoing || !toutw90::FUSE_TIN8.done)
#endif
                inputPlanes = (products + 31) & ~31;
#endif
            }
          }
#endif
#endif
#if LF_TOUTW90_TIN8
          const int incomingLive = inputPlanes ? inputPlanes : K;
          const bool skipTinW8 = !outgoing && (CC == 320 || CC == 448) &&
                                 toutw90::FUSE_TIN8.done && toutw90::FUSE_TIN8.C == CC &&
                                 toutw90::FUSE_TIN8.n == n && toutw90::FUSE_TIN8.np == np8 &&
                                 toutw90::FUSE_TIN8.liveIn == incomingLive &&
                                 toutw90::FUSE_TIN8.a8 == (uint8_t*)a8 && toutw90::FUSE_TIN8.b8 == (uint8_t*)b8 &&
                                 toutw90::FUSE_TIN8.t2 == t2;
          if (!outgoing) toutw90::FUSE_TIN8 = {};
#else
          constexpr bool skipTinW8 = false;
#endif
          bool needInput = !skipTinW8 && !tcIn && !tcWide && !in8 && !in90 && !inMx12 && !inAda;
#if LF_TRI_LIVE_PROD_SM89
          int inPlanes89 = inputPlanes;
          if constexpr (CC == 320 || CC == 384 || CC == 448 || CC == 512) {
            if (ccOf() == 89 && !inPlanes89 && prodLim > 0 && ((prodLim + 31) & ~31) < K
#if defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && LF_DDE_PROJ_SM89
                && !(CC == ddeproj89::C && ddeproj89::eligible(pre, n))
#endif
                )
              inPlanes89 = (prodLim + 31) & ~31;
          }
#endif
#if LF_TRI8_WIDE_SM89 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 256 || CC == 320 || CC == 448) {
#if LF_TRI_LIVE_PROD_SM89
            const int k89 = inPlanes89 ? inPlanes89 : K;
#else
            const int k89 = K;
#endif
            if (needInput && C == CC && PAIR16 && t2 && !outG8 && !rm.J && adaInt8Eligible(pre) && tri8_sm89::prepared() &&
                (k89 == C || (k89 > 0 && k89 < C && k89 % 32 == 0)) && smHolds(CC <= 320 ? 2 : 1, tri8::smem<CC>())) {
              const auto* wq = tri8_sm89::lookup(pre, C);
              if (wq) {
                RectMap rm8 = rm;
                if (k89 < C) rm8.ab1 = k89 / 8;
                tri8::run<P16, F8, CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                       wq, a8, b8, t2, n, np8, cs8, rm8, nullptr, k89);
                needInput = false;
              }
            }
          }
#endif
#if LF_TRI_LIVE_PROD_SM89
          if (needInput && !triInGemm<CC, F8>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                             pre, a8, b8, t2, n, np8, cs8, !outgoing, inPlanes89)) {
#else
          if (needInput && !triInGemm<CC, F8>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                             pre, a8, b8, t2, n, np8, cs8, !outgoing, inputPlanes)) {
#endif
            RectMap rmIn = rm;
            if (K < C) {
#if LF_TRI_LIVE_PROD_SM89
              rmIn.ab1 = (ccOf() == 89 && prodLim < K)
                             ? (t2 ? ((prodLim + 7) / 8) : std::max(1, (prodLim + 7) / 8))
                             : (K / 8);
#else
              rmIn.ab1 = K / 8;
#endif
            }
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
            if (!(CC == 256 && C == 256 &&
                  triin256_ldgb::run<F8>(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                         a8, b8, t2, n, np8, cs8, rmIn, C))) {
              const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
              launchTriIn256<CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a8, b8, t2,
                                 n, np8, cs8, rmIn, cs8);
            }
#else
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            launchTriIn256<CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a8, b8, t2,
                                   n, np8, cs8, rmIn, cs8);
#endif
          }
#if LF_TOUTW90_TIN8
          const bool fuseTinW8 = outgoing && CC == 320 && K <= 128 && !outG8 && !in8 && !inAda && !inMx12 && !tcWide &&
                                 into(pair) == pair && toutw90::canFuseTin8(CC, n, np8, a8, b8, t2, pair);
          if (fuseTinW8) {
            toutw90::FUSE_TIN8.a8 = (uint8_t*)a8;
            toutw90::FUSE_TIN8.b8 = (uint8_t*)b8;
            toutw90::FUSE_TIN8.t2 = t2;
          }
#else
          constexpr bool fuseTinW8 = false;
#endif
#if (LF_MOL1_TMA_LIVE || LF_TRI8_LIVE_H90) && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 320 || CC == 448 || (LF_TRI8_LIVE_H90 && (CC == 384 || CC == 512))) {
            if (products < K) {
#if LF_MOL1_TMA_LIVE >= 3
              triContractTN(np8, cs8, products, alpha, (outgoing && !fuseTinW8) ? a8 : b8, (outgoing && !fuseTinW8) ? b8 : a8, pb, true);
#else
              fp8GemmTN(np8, np8, np8, alpha, (outgoing && !fuseTinW8) ? b8 : a8, np8, (long long)cs8,
                        (outgoing && !fuseTinW8) ? a8 : b8, np8, (long long)cs8, pb, np8, (long long)cs8, products);
#endif
              const float* g = W(pre + ".centerNormScale");
              const float* z = W(pre + ".centerNormOffset");
              const half* w = Wh(pre + ".outputProjection");
              const bool direct = toutw90::run<CC>(PAIR16, pb, g, z, w, t2, into(pair), n, np8, K, products);
              if (!direct) {
                toutw90::zeroPlanes(pb, cs8, products, K);
                triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(pb, g, z, w, t2, into(pair), n, np8, nullptr, {}, nullptr, true, K);
              }
#if LF_TOUTW90_TIN8
              if (fuseTinW8 && !toutw90::FUSE_TIN8.done) {
                fprintf(stderr, "toutw90::FUSE_TIN8 armed with transposed contraction but did not run\n"); lfExit(1);
              }
#endif
#ifdef LF_MOL1_TMA_LOG
              if (!capturingNow()) fprintf(stderr, "mol1-tma %s n=%d width=%d padded=%d input=%d batch=%d direct=%d\n",
                  pre.c_str(), n, C, K, inputPlanes ? inputPlanes : K, products, (int)direct);
#endif
              return;
            }
          }
#endif
          // (incoming P[i][j] = sum_k a[k][j] b[k][i]: with the transposed operands, sum_k b'[i][k] a'[j][k];
          //  outgoing with fuseTinG8 or fuseMx12 swaps operands to produce prodT[c][j][i] = pb[c][i][j] for contiguous incoming a/b stores)
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12 && defined(LF_AF3_MAIN_TU)
          const bool fuseMx12 = outgoing && !fuseTinG8 && !fuseGinG8 && !outG8 && !in8 && !inAda && inMx12 &&
            (CC == 320 || CC == 448) && C == CC && into(pair) == pair &&
            mx8tt12::canRun(pair, pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                            t2, a8, b8, n, np8, cs8, C, K, abElems8);
#else
          constexpr bool fuseMx12 = false;
#endif
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
          if (tp8Sc && in8)
            triprod8h::runProd(np8, cs8, K, alpha, outgoing && !fuseTinG8 ? a8 : b8, outgoing && !fuseTinG8 ? b8 : a8,
                               pb, tp8Sc + 2 * C, tp8Ovf);
          else if (outgoing && !fuseTinG8 && !fuseMx12 && !fuseTinW8) triContractTN(np8, cs8, K, alpha, a8, b8, pb, f8, 0, prodLim);
          else triContractTN(np8, cs8, K, alpha, b8, a8, pb, f8, 0, prodLim);
#else
          if (outgoing && !fuseTinG8 && !fuseMx12 && !fuseTinW8) triContractTN(np8, cs8, K, alpha, a8, b8, pb, f8, 0, prodLim);
          else triContractTN(np8, cs8, K, alpha, b8, a8, pb, f8, 0, prodLim);
#endif
          if (fuseTinG8) {
            f8a::toutTinG8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pb, pair, a8, b8, n, np8);
          } else if (fuseGinG8) {
            if (f8a::FUSE_GIN_G8.h16 && f8a::FUSE_GIN_G8.pvOvf) fl90::PV_HACC_USED = true;
            f8a::toutGinP16(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pb, pair, n, np8);
          }
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
          else if (fuseGin8h12 && toutgin8h12::tryRun(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pb, pair, n, np8)) {}
#endif
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12 && defined(LF_AF3_MAIN_TU)
          else if (fuseMx12) {
            if (!mx8tt12::run(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                              t2, pair, a8, b8, n, np8, cs8, C, K, abElems8))
              lfFailJob("mx8tt12 armed with transposed contraction but did not run");
          }
#endif
          else if (outG8) {
#if LF_TRIIN8_BLOCKED || LF_TRI_WHOLE_FIT_FIX
            if (!in8) lfFailJob("triOutG8K wants triIn8K");
#else
            if (!in8) { fprintf(stderr, "triOutG8K wants triIn8K\n"); lfExit(1); }
#endif
            f8a::triOutG8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pb, pair, n, np8, !outgoing);
          } else if (in8 || (inAda && !LF_TRI_WIDE_ADA_HALFGATE)) {
            if constexpr (CC == 128 || (CC >= 256 && !LF_TRI_WIDE_ADA_HALFGATE)) {
              triangleOutRun<CC, WO, __nv_bfloat16, __nv_fp8_e4m3, 16, false>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                                              Wh(pre + ".outputProjection"), reinterpret_cast<__nv_fp8_e4m3*>(t2), into(pair), n, np8, nullptr, {}, nullptr, true, K, false, prodLim);
            } else {
              fprintf(stderr, "triangle: unexpected e4m3 gate at width %d\n", CC); lfExit(1);
            }
          } else {
            triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                                   Wh(pre + ".outputProjection"), t2, into(pair), n, np8, nullptr, {}, nullptr, true, K, false, prodLim);
          }
#if LF_TOUTW90_TIN8
          if (fuseTinW8 && !toutw90::FUSE_TIN8.done) {
            fprintf(stderr, "toutw90::FUSE_TIN8 armed with transposed contraction but did not run\n"); lfExit(1);
          }
#endif
        });
        return;
      }
      // Form BF16 planes directly and compute the gate with the output to avoid storing t2 (GH200 62bbeb0 / H100A a8ee80f).
      if (C == 128 && PAIR16 && bf16Tensor() && into(pair) == pair && hopperKernels() && n >= h90TriMin()) {
        __nv_bfloat16* a16 = scratch<__nv_bfloat16>("tri.abf16", cs8 * C);
        __nv_bfloat16* b16 = scratch<__nv_bfloat16>("tri.bbf16", cs8 * C);
        const bool skipTin = !outgoing && tout90::FUSE_TIN16.done && tout90::FUSE_TIN16.a16 == a16 && tout90::FUSE_TIN16.b16 == b16;
        if (skipTin) tout90::FUSE_TIN16 = {};
        if (skipTin || tin90::run16(true, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                    Wh(pre + ".projection"), Wh(pre + ".gate"), a16, b16, n, np8, !outgoing)) {
          __nv_bfloat16* pb16 = scratch<__nv_bfloat16>("tri.pbf", cs8 * C);
          const bool fuseTin = outgoing && tout90::canFuseTin16(n, np8);
          const int mC = triangleContractM(n) < np8 ? triangleContractM(n) : np8;
          if (outgoing && !fuseTin) triContractTN(mC, np8, cs8, np8, cs8, C, alpha, a16, b16, pb16, false);
          else triContractTN(mC, np8, cs8, np8, cs8, C, alpha, b16, a16, pb16, false);
          if (!outgoing && tin90::LNH.deferMode == 4) tin90::lnhFlushDeferred();
          if (fuseTin) {
            tout90::FUSE_TIN16.a16 = a16; tout90::FUSE_TIN16.b16 = b16;
          }
          if (!tout90::runGated(true, pb16, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, n, np8)) {
            fprintf(stderr, "tin90::run16 ran and tout90::runGated did not\n"); lfExit(1);
          }
          if (fuseTin && !tout90::FUSE_TIN16.done) {
            fprintf(stderr, "tout90::FUSE_TIN16 armed with transposed contraction but did not run\n"); lfExit(1);
          }
          return;
        }
      }
#if LF_TOUTW16_TIN16 && defined(LF_AF3_MAIN_TU)
      bool privOutT2_16 = false;
      if (outgoing && (C == 320 || ((LF_TOUTW16_384 & 2) && C == 384)) && bf16Tensor() && tinw90::FUSE_TOUT16.want && tinw90::FUSE_TOUT16.privT2) {
        privOutT2_16 = leverForScratch("toutgin.priv", { {"toutgin.pbf", cs * (size_t)C * sizeof(__nv_bfloat16)},
                                                         {"toutgin.t2whole", cs * (size_t)C * sizeof(half)} });
        if (!privOutT2_16) tinw90::FUSE_TOUT16.privT2 = false;
      }
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
      const bool deferGin16 = !outgoing && (C == 320 || ((LF_TOUTW16_384 & 2) && C == 384)) && bf16Tensor() &&
                              ginw90::DEFER_GIN16.want && ginw90::DEFER_GIN16.C == C &&
                              ginw90::DEFER_GIN16.L == n && ginw90::DEFER_GIN16.pair == pair &&
                              leverForScratch("toutgin.priv", { {"toutgin.pbf", cs * (size_t)C * sizeof(__nv_bfloat16)},
                                                                {"toutgin.t2whole", cs * (size_t)C * sizeof(half)} });
      if (!outgoing && !deferGin16) ginw90::DEFER_GIN16 = {};
#endif
#if (LF_TOUTW16_TIN16 || LF_TOUTW16_GIN16) && defined(LF_AF3_MAIN_TU)
      const bool usePrivT2_16 =
#if LF_TOUTW16_TIN16
          privOutT2_16 ||
#endif
#if LF_TOUTW16_GIN16
          deferGin16 ||
#endif
          false;
      half* t2 = scratch<half>(usePrivT2_16 ? "toutgin.t2whole" : "tri.t2whole", cs * C);
#else
      half* t2 = scratch<half>("tri.t2whole", cs * C);
#endif
      if (bf16Tensor()) {
        // as the 128-channel path: a, b and the product in bf16, the product half the bytes both ways
        wideWidth(C, [&](auto width) {
          constexpr int CC = decltype(width)::value, WO = 4;
          const int K = live::planes(pre, C);
          // The packed center norm still needs the two groups of stand-ins.
          // Their A and B weights are zero, so only contract the live prefix.
          int products = K;
#if LF_TRIOUT80_COMPACT && LF_TRIOUT80_I8 && LF_TRIOUT80_F16 && !LF_TRI_BEAN80
          if constexpr (CC == 320 || CC == 448) {
            if (C == CC && approxAllowed(1) && (K == 64 || K == 128) && PAIR16 && (ccOf() == 80 || (LF_TRIOUT80_COMPACT_SM86 && ccOf() == 86)) && bf16Kernels() && n >= 160 &&
                !(np & 7) && !(((uintptr_t)t2 | (uintptr_t)into(pair)) & 15))
              products = std::max(1, live::products(pre, C));
          }
#endif
          bool live90 = false;
          bool liveProd80 = false;
          int inputPlanes = 0;      // 0: triInGemm's own count
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
// Allow SM80 live-product pruning under ordinary --approx unless an opt-in approximate contraction kernel is compiled in.
#ifndef LF_TRI_LIVE_PROD_SM80_APPROX
#define LF_TRI_LIVE_PROD_SM80_APPROX 1
#endif
#if LF_TRI_LIVE_PROD_SM80_APPROX != 0 && LF_TRI_LIVE_PROD_SM80_APPROX != 1
#error "LF_TRI_LIVE_PROD_SM80_APPROX must be 0 or 1"
#endif
          if constexpr (CC == 256 || CC == 320 || CC == 384 || CC == 448 || CC == 512) {
            // Allow the ordinary approximate modes on SM80/SM86 unless another approximate product can run before the checked plan.
            bool useLive = (LF_TRI_LIVE_PROD_SM80 && ccOf() == 80 && (LF_TRI_LIVE_PROD_SM80_APPROX || !lfmath::allowApprox())) ||
                           (LF_TRI_LIVE_PROD_SM86 && ccOf() == 86);
#if (LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86) && (LF_TRI_CHROUTE_Q4 || LF_TRI_QUAD || LF_TRI_PURE32_I8 || LF_TRI_MX_I4 || \
                                                         LF_TRI_MX_RHAD64_I8 || LF_TRI_HAD64_I8 || LF_TRI_BEAN80)
            if (useLive && lfmath::allowApprox()) useLive = false;
#endif
            if (products == K && C == CC && K > 0 && K < C && (K % 64 == 0) && useLive && bf16Kernels()) {
              const int rawProd = std::max(1, live::products(pre, C));
              if (rawProd < K) {
                products = rawProd;
                liveProd80 = true;
              }
            }
          }
#endif
#if LF_TRI16_LIVE_H90 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 320 || CC == 384 || CC == 448) {
            if (C == CC && K < C && PAIR16 && hopperKernels() && tinw90::enabled16() && n >= h90TriMin() && !(np & 7) && products == K) {
              products = std::min(K, std::max(8, (live::products(pre, C) + 7) & ~7));
              live90 = products < K;
              if (live90 && LF_TRI16_LIVE_H90 >= 2) inputPlanes = std::min(K, (products + 31) & ~31);
            }
          }
#endif
          const size_t elems = triPlaneElements<__nv_bfloat16>(cs, C, products < K && !live90 && !liveProd80 ? K : C);
          __nv_bfloat16 *ab, *bb, *pb;
          auto reservePlanes = [&](size_t count) {
            ab = scratch<__nv_bfloat16>("tri.abf", count);
            bb = scratch<__nv_bfloat16>("tri.bbf", count);
            pb = scratch<__nv_bfloat16>(
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
                deferGin16 ? "toutgin.pbf" : "tri.pbf",
#else
                "tri.pbf",
#endif
                count);
          };
          reservePlanes(elems);
          if (products < K && ((uintptr_t)pb & 15)) {
            products = K; live90 = false; liveProd80 = false; inputPlanes = 0;
            if (elems < cs * C) reservePlanes(cs * C);
          }
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
          if (liveProd80 && !live80Usable(np, outgoing, products, K, cs, CUDA_R_16BF, CUDA_R_16BF, ab, bb, pb)) {
            // This arm reserved the full C planes. Keep the padded input and contraction.
            products = K;
            liveProd80 = false;
          }
#endif
#if LF_TRICONTRACT_H16_SM12
          // (a 5090 / GB10 under --approx: a and b f16 at the weights' per-channel scale, th16h.cuh's contraction, the same output)
          if constexpr (CC == 128) {
            unsigned* h16ovf = nullptr;
            const float* h16sc = (C == 128 && HW == C && wideTriInWarps(C) == TRIIN_TWO_TILES)
              ? th16::plan(np, cs, C, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                           ab, bb, pb, &h16ovf)
              : nullptr;
            if (h16sc) {
              half* ah = reinterpret_cast<half*>(ab);
              half* bh = reinterpret_cast<half*>(bb);
#if defined(LF_AF3_MAIN_TU) && LF_TRIIN_H16_SM12
              if (triinh16::runImpl<half>(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                          Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), h16sc,
                                          ah, bh, t2, n, np, cs, K, h16ovf)) {
                th16::run(outgoing, np, cs, K, alpha, ah, bh, pb, h16sc, C, h16ovf);
                triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                      Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, {}, nullptr, true, K);
                return;
              }
#endif
              const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
              constexpr size_t smIn = wideTriInSmemW(128, TRIIN_TWO_TILES);
              const unsigned nbIn = (unsigned)((cs + triInRowsOf(TRIIN_TWO_TILES) - 1) / triInRowsOf(TRIIN_TWO_TILES));
              const unsigned ntIn = (unsigned)(32 * triInWarpsOf(TRIIN_TWO_TILES));
              if (PAIR16) {
                static LF_TLS bool attr16 = false;
                if (!attr16) { smemAttr((triIn256K<128, 4, half, 1, false, P16, 2, 4, half, true>), (int)smIn); attr16 = true; }
                triIn256K<128, 4, half, 1, false, P16, 2, 4, half, true><<<nbIn, ntIn, smIn, STREAM>>>(
                    pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ah, bh, t2,
                    n, np, cs, h16sc, RectMap{});
              } else {
                static LF_TLS bool attr32 = false;
                if (!attr32) { smemAttr((triIn256K<128, 4, half, 1, false, float, 2, 4, half, true>), (int)smIn); attr32 = true; }
                triIn256K<128, 4, half, 1, false, float, 2, 4, half, true><<<nbIn, ntIn, smIn, STREAM>>>(
                    pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ah, bh, t2,
                    n, np, cs, h16sc, RectMap{});
              }
              th16::run(outgoing, np, cs, K, alpha, ah, bh, pb, h16sc, C, h16ovf);
              triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                    Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, {}, nullptr, true, K);
              return;
            }
          }
#endif
#if LF_TRICONTRACT_H16_SM86 && defined(LF_AF3_MAIN_TU)
          // (sm_86/sm_89 --approx: CuBeans-evolved 4-CTA/SM HMMA.16816.F16 contraction keeping toutTin80V2K + toutGin80V2K fused)
          if constexpr (CC == 128) {
            unsigned* h16ovf = nullptr;
            const float* h16sc = (C == 128 && HW == C && wideTriInWarps(C) == TRIIN_TWO_TILES)
              ? th16_sm86_host::plan(np, cs, C, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                     Wh(pre + ".projection"), ab, bb, pb, &h16ovf)
              : nullptr;
            if (h16sc) {
              half* ah = reinterpret_cast<half*>(ab);
              half* bh = reinterpret_cast<half*>(bb);
              const bool skipTinOsc = !outgoing && pairfuse80::FUSE_TIN.done && pairfuse80::FUSE_TIN.oscDone &&
                                      pairfuse80::FUSE_TIN.a == ab && pairfuse80::FUSE_TIN.b == bb &&
                                      pairfuse80::FUSE_TIN.t2 == t2 && pairfuse80::FUSE_TIN.np == np &&
                                      pairfuse80::FUSE_TIN.cs == cs;
              if (skipTinOsc) {
                pairfuse80::FUSE_TIN = {};
              } else {
                const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
                constexpr size_t smIn = wideTriInSmemW(128, TRIIN_TWO_TILES);
                const unsigned nbIn = (unsigned)((cs + triInRowsOf(TRIIN_TWO_TILES) - 1) / triInRowsOf(TRIIN_TWO_TILES));
                const unsigned ntIn = (unsigned)(32 * triInWarpsOf(TRIIN_TWO_TILES));
                if (PAIR16) {
                  triIn256K<128, 4, half, 1, false, P16, 2, 4, half, true><<<nbIn, ntIn, smIn, STREAM>>>(
                      pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ah, bh, t2,
                      n, np, cs, h16sc, RectMap{});
                } else {
                  triIn256K<128, 4, half, 1, false, float, 2, 4, half, true><<<nbIn, ntIn, smIn, STREAM>>>(
                      pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ah, bh, t2,
                      n, np, cs, h16sc, RectMap{});
                }
              }
              th16_sm86::launchRun(outgoing, np, cs, K, alpha, ah, bh, pb, h16sc + 2 * C, h16ovf, STREAM);
              CK(cudaGetLastError());
              bool outFused80 = false;
              if (into(pair) == pair) {
                if (outgoing) {
                  outFused80 = pairfuse80::runToutTin(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                      Wh(pre + ".outputProjection"), t2, pair, ab, bb, n, np, cs, K);
                } else {
                  outFused80 = pairfuse80::runToutGin(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                      Wh(pre + ".outputProjection"), t2, pair, n, np, cs, K);
                }
              }
              if (!outFused80) {
                triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                      Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, {}, nullptr, true, K);
              }
              return;
            }
          }
#endif
          // (the GEMM-shaped input kernel where this device has its shared memory; else triIn256K)
          // (512 channels on an A100 - IntelliFold-2: trii8.cuh's INT8 form at two blocks an SM, ahead of the GEMM-shaped kernel
          // and its LN pass - 2.30 ms at 512 tokens and 8.47 at 1,024, where triInGemmK<512> alone is 2.9 and 13.4)
          const bool skipTin80 = !outgoing && CC == 128 && pairfuse80::FUSE_TIN.done &&
#if LF_TRICONTRACT_H16_SM86
                                 !pairfuse80::FUSE_TIN.oscDone &&
#endif
                                 pairfuse80::FUSE_TIN.a == ab && pairfuse80::FUSE_TIN.b == bb &&
                                 pairfuse80::FUSE_TIN.t2 == t2 && pairfuse80::FUSE_TIN.np == np &&
                                 pairfuse80::FUSE_TIN.cs == cs;
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
          const bool abCheckedFromTin = skipTin80 && pairfuse80::FUSE_TIN.abChecked;
          if (skipTin80) pairfuse80::FUSE_TIN = {};
          bool i8In = skipTin80;
          bool abChecked = abCheckedFromTin;
#else
          if (skipTin80) pairfuse80::FUSE_TIN = {};
          bool i8In = skipTin80;
#endif
#if LF_TOUTW16_TIN16 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 320 || CC == 448 || ((LF_TOUTW16_384 & 1) && CC == 384)) {
            if (!outgoing && tinw90::FUSE_TOUT16.done && tinw90::FUSE_TOUT16.C == CC &&
                tinw90::FUSE_TOUT16.n == n && tinw90::FUSE_TOUT16.np == np &&
                tinw90::FUSE_TOUT16.aIn == ab && tinw90::FUSE_TOUT16.bIn == bb &&
                tinw90::FUSE_TOUT16.t2 == t2 &&
                tinw90::FUSE_TOUT16.liveIn == (inputPlanes ? inputPlanes : K)) {
              tinw90::FUSE_TOUT16 = {};
              i8In = true;
            } else if (!outgoing) {
              tinw90::FUSE_TOUT16 = {};
            }
          }
#endif
          if constexpr (CC == 128 && LF_TRIIN128_I8) {
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
            if (!i8In && C == 128 && PAIR16 && int8Asked() &&
                triin128_i8::run(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                 pre, ab, bb, t2, n, np, cs, products, &abChecked)) {
              i8In = true;
            }
#else
            if (!i8In && C == 128 && PAIR16 && int8Asked() &&
                triin128_i8::run(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                 pre, ab, bb, t2, n, np, cs, products)) {
              i8In = true;
            }
#endif
          }
          if constexpr (CC == 512 || CC == 448 || CC == 384 || CC == 320)      // (320 and 448: Mol-1)
          if (!i8In && C == CC && PAIR16 && int8Asked() &&
              triin80::run<CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                               pre, ab, bb, t2, n, np, cs, products)) {
            i8In = true;
          }
          if constexpr (CC == 512 || CC == 448 || CC == 384 || CC == 320)      // (320 and 448: Mol-1)
          if (!i8In && C == CC && PAIR16 && int8Asked() && smHolds(2, tri8::smem<CC>()) && tri8::wavesFilled512((size_t)np * np)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            const unsigned char* wq = i8Packed(pre + ".tri8", tri8::packedBytes<CC>(), [&](unsigned char* d) { tri8::pack<CC>(wt, d); });
#if LF_TRI_LIVE_PROD_SM86
            const int tri8K = (ccOf() == 86 && tri8::hasLiveParity86<P16, __nv_bfloat16, CC>((size_t)np * np))
                                ? ((products + 7) & ~7) : ((products + 31) & ~31);
#else
            const int tri8K = (products + 31) & ~31;
#endif
            tri8::run<P16, __nv_bfloat16, CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wq, ab, bb, t2, n, np, cs, RectMap{}, nullptr, tri8K);
            i8In = true;
          }
#if LF_TC5_FP16 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 128)
            if (!i8In && C == 128 && K == 128 && tc5f16::triInTc16Run(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                                       Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), ab, bb, t2, n, np, cs))
              i8In = true;
#endif
#if LF_TC5_WIDE && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 256 || CC == 320 || CC == 384 || CC == 448 || CC == 512)
            if (!i8In && C == CC && PAIR16 &&
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
                (!(CC == 256 && triin256_ldgb::archEligible()) || triin256_ldgb::capSafeWh(pre)) &&
#endif
                tc5wide::triInWideRunBf16<CC>(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                              Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                                              ab, bb, t2, n, np, cs, K, false))
              i8In = true;
#endif
#if LF_TRIIN16_REG80 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 384 || CC == 448 || CC == 512) {
            if (!i8In && C == CC && PAIR16 &&
                triin16_reg80::run<CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                       pre, ab, bb, t2, n, np, cs, products)) {
              i8In = true;
            }
          }
#endif
          if (i8In) {} else
          if (!triInGemm<CC, __nv_bfloat16, false>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                   pre, ab, bb, t2, n, np, cs, false, live90 ? K : products, inputPlanes)) {
            RectMap rmIn{}; if (products < C) rmIn.ab1 = (products + 7) / 8;
            bool ldgbDone = false;
#if LF_TRIIN256_LDGB && defined(LF_AF3_MAIN_TU)
            if (CC == 256 && C == 256 && !(PAIR16 && int8Asked() && smHolds(4, tri8::smem<256>()))) {
              ldgbDone = triin256_ldgb::run<__nv_bfloat16>(
                  pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                  ab, bb, t2, n, np, cs, rmIn, C);
            }
#endif
            const half* wt = ldgbDone ? nullptr : triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            // (256 channels on an A100: trii8.cuh's INT8 form - ESMFold2's, 1.37-1.41x of triIn256K from 512 tokens)
            if (ldgbDone) {
            } else if (CC == 256 && C == 256 && PAIR16 && int8Asked() && smHolds(4, tri8::smem<256>())) {
              const unsigned char* wq = i8Packed(pre + ".tri8", tri8::packedBytes<256>(), [&](unsigned char* d) { tri8::pack<256>(wt, d); });
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
              int tri8K256 = liveProd80 ? ((products + 31) & ~31) : K;
#if LF_TRI_LIVE_PROD_SM86
              if (liveProd80 && ccOf() == 86 && tri8::hasLiveParity86<P16, __nv_bfloat16, 256>((size_t)np * np))
                tri8K256 = (products + 7) & ~7;
#endif
              tri8::run<P16, __nv_bfloat16, 256>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wq, ab, bb, t2, n, np, cs, RectMap{}, nullptr, tri8K256);
#else
              tri8::run<P16, __nv_bfloat16, 256>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wq, ab, bb, t2, n, np, cs, RectMap{}, nullptr, K);
#endif
            } else
            if (!(C == 128 && triInSets(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr)))
#if LF_PF_I8_RES && defined(LF_AF3_MAIN_TU) && !LF_REG_STAGES && !LF_PAIR_FP16
            if (!(CC == 128 && C == 128 && HW == C &&
                  pf_i8_res::tryRunTriIn(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                         pre, ab, bb, t2, n, np, cs)))
#endif
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)
            if (!(CC == 128 && C == 128 && HW == C &&
                  pairh16_sm86_host::tryRunTriIn(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                 Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                                                 ab, bb, t2, n, np, cs, products)))
#endif
#if defined(LF_AF3_MAIN_TU) && LF_TRIIN_H16_SM12
            if (!(CC == 128 && C == 128 && HW == C && n <= 640 &&
                  triinh16::runImpl<__nv_bfloat16>(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                   Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), nullptr,
                                                   ab, bb, t2, n, np, cs, K, nullptr)))
#endif
            wideWarps<CC>(C, [&](auto warps) {
              constexpr int WI = decltype(warps)::value;
#if LF_TRIM16_SM89
              WITH_PAIR_T(
                auto launchTriIn = [&](auto trimTag) {
                  constexpr bool TR = LF_TRIM16_SM89 && decltype(trimTag)::value && CC == 128;
                  static LF_TLS bool attr = false, ptxOk = true;
                  constexpr auto kern = triIn256For<CC, WI, __nv_bfloat16, PT, TR>();
                  if (!attr) {
                    if constexpr (TR) {
                      cudaFuncAttributes fa{};
                      if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess || fa.ptxVersion < 89) { (void)cudaGetLastError(); ptxOk = false; }
                    }
                    if (ptxOk) smemAttr(kern, (int)wideTriInSmemW(CC, WI));
                    attr = true;
                  }
                  if constexpr (TR) {
                    if (!ptxOk) {
                      constexpr auto fb = triIn256For<CC, WI, __nv_bfloat16, PT, false>();
                      static LF_TLS bool attrFb = false;
                      if (!attrFb) { smemAttr(fb, (int)wideTriInSmemW(CC, WI)); attrFb = true; }
                      fb<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                        pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr, rmIn, /*m8tile=*/false, nullptr);
                      return;
                    }
                    fl90::PV_HACC_USED = true;
                    kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                      pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr, rmIn, /*m8tile=*/false, fl90::pvOvfDev());
                    return;
                  }
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
                  unsigned* tiOvf = (CC == 128 && C == 128) ? tri_jlm0::producerOvfSlot(np, cs, C) : nullptr;
                  kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                    pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr, rmIn, /*m8tile=*/false, tiOvf);
                  if (tiOvf) abChecked = true;
#else
                  kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                    pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr, rmIn, /*m8tile=*/false, nullptr);
#endif
                };
                if constexpr (CC == 128) {
                  if (C == 128 && proc().noFp8 && !fp8Tensor() && ccOf() == 89 && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) trim16::dispatch(launchTriIn);
                  else launchTriIn(std::false_type{});
                } else {
                  launchTriIn(std::false_type{});
                });
#else
              WITH_PAIR_T(
                static LF_TLS bool attr = false;
                constexpr auto kern = triIn256For<CC, WI, __nv_bfloat16, PT>();
                if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
                kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                  pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr, rmIn, /*m8tile=*/false));
#endif
            });
          }
#if LF_TRI_CHROUTE_Q4 && defined(LF_AF3_MAIN_TU)
          if (!trimul_chroute_q4::tryProduct(pre, outgoing, np, cs, C, products, alpha, ab, bb, pb))
#endif
#if LF_TRI_LIVE_PROD_SM80 || LF_TRI_LIVE_PROD_SM86
            triContractBf16(outgoing, np, cs, products, alpha, ab, bb, pb, false, CUDA_R_16BF, CUDA_R_16BF, liveProd80 ? K : 0
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
                            , abChecked
#endif
            );
#else
            triContractBf16(outgoing, np, cs, products, alpha, ab, bb, pb
#if defined(LF_TRI_JLM0) && LF_TRI_JLM0 && defined(LF_TRI_JLM0_GRAM) && LF_TRI_JLM0_GRAM > 0
                            , false, CUDA_R_16BF, CUDA_R_16BF, 0, abChecked
#endif
            );
#endif
#if LF_TOUTW16_TIN16 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 320 || CC == 448 || ((LF_TOUTW16_384 & 1) && CC == 384)) {
            if (outgoing && C == CC && PAIR16 && into(pair) == pair && (np & 7) == 0 && (K & 63) == 0 &&
                tinw90::FUSE_TOUT16.want && !tinw90::FUSE_TOUT16.done &&
                tinw90::FUSE_TOUT16.C == CC && tinw90::FUSE_TOUT16.n == n && tinw90::FUSE_TOUT16.np == np &&
                toutw90::WIDE_T2_E8_PTR == t2 &&
                (((uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)ab | (uintptr_t)bb | (uintptr_t)pb) & 15) == 0) {
              tinw90::tu_runToutTin16(CC, pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                      ptc::kMajor(Wh(pre + ".outputProjection"), CC, CC),
                                      reinterpret_cast<__nv_bfloat16*>(pair),
                                      tinw90::FUSE_TOUT16.wIn, tinw90::FUSE_TOUT16.lnScIn, tinw90::FUSE_TOUT16.lnOfIn,
                                      tinw90::FUSE_TOUT16.mask, ab, bb, t2, n, np, K, products,
                                      tinw90::FUSE_TOUT16.liveIn, tinw90::FUSE_TOUT16.pvOvf, STREAM);
              CK(cudaGetLastError());
              toutw90::WIDE_T2_E8_PTR = t2;
              tinw90::FUSE_TOUT16.aIn = ab;
              tinw90::FUSE_TOUT16.bIn = bb;
              tinw90::FUSE_TOUT16.t2 = t2;
              tinw90::FUSE_TOUT16.done = true;
              return;
            }
          }
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 320 || ((LF_TOUTW16_384 & 2) && CC == 384)) {
            if (!outgoing && deferGin16 && C == CC && PAIR16 && into(pair) == pair && (np & 7) == 0 && (K & 63) == 0 &&
                ginw90::DEFER_GIN16.want && !ginw90::DEFER_GIN16.done &&
                toutw90::WIDE_T2_E8_PTR == t2 &&
                (((uintptr_t)t2 | (uintptr_t)pair | (uintptr_t)pb) & 15) == 0) {
              unsigned* pvOvf16 = tr90::wideHaccFlag();
              if (pvOvf16) {
                ginw90::DEFER_GIN16.Lp = np;
                ginw90::DEFER_GIN16.Kout = K;
                ginw90::DEFER_GIN16.productsOut = products;
                ginw90::DEFER_GIN16.prod = pb;
                ginw90::DEFER_GIN16.gammaOut = W(pre + ".centerNormScale");
                ginw90::DEFER_GIN16.betaOut = W(pre + ".centerNormOffset");
                ginw90::DEFER_GIN16.wOutOrig = Wh(pre + ".outputProjection");
                ginw90::DEFER_GIN16.wOutKMajor = ptc::kMajor(Wh(pre + ".outputProjection"), CC, CC);
                ginw90::DEFER_GIN16.t2 = t2;
                ginw90::DEFER_GIN16.pvOvf = pvOvf16;
                ginw90::DEFER_GIN16.flush = [](cudaStream_t) {
                  if (ginw90::DEFER_GIN16.done) {
                    const auto d = ginw90::DEFER_GIN16;
                    ginw90::DEFER_GIN16 = {};
                    toutw90::WIDE_T2_E8_PTR = d.t2;
                    toutw90::run<320>(true, d.prod, d.gammaOut, d.betaOut, d.wOutOrig, d.t2, d.pair, d.L, d.Lp, d.Kout, d.productsOut);
                  }
                };
                ginw90::DEFER_GIN16.done = true;
                toutw90::WIDE_T2_E8_PTR = nullptr;
                return;
              }
            }
          }
#endif
#if LF_TRI16_LIVE_H90 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 320 || CC == 384 || CC == 448) {
            if (live90) {
              if (toutw90::run<CC>(PAIR16, pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"),
                                   t2, into(pair), n, np, K, products)) return;
              toutw90::zeroPlanes(pb, cs, products, K);
            }
          }
#endif
#if LF_TRIOUT80_COMPACT && LF_TRIOUT80_I8 && LF_TRIOUT80_F16 && !LF_TRI_BEAN80
          if constexpr (CC == 320 || CC == 448) {
            if (products < K && !live90 && !liveProd80) {
              triout80::runCompact<CC>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                       Wh(pre + ".outputProjection"), t2, into(pair), n, np, K, products);
              return;
            }
          }
#endif
          bool outFused80 = false;
          if constexpr (CC == 128) {
            if (into(pair) == pair) {
              if (outgoing)
                outFused80 = pairfuse80::runToutTin(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                    Wh(pre + ".outputProjection"), t2, pair, ab, bb, n, np, cs, K);
              else
                outFused80 = pairfuse80::runToutGin(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                    Wh(pre + ".outputProjection"), t2, pair, n, np, cs, K);
            }
          }
          if (!outFused80)
            triangleOutRun<CC, WO, __nv_bfloat16, half, 16, false>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                  Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, {}, nullptr, true, K, false, liveProd80 ? products : -1);
        });
        return;
      }
      const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
      a = scratch<T>("tri.a", cs * C); b = scratch<T>("tri.b", cs * C); prod = scratch<float>("tri.prod", cs * C);
      wideWidth(C, [&](auto width) {
        constexpr int CC = decltype(width)::value, WO = 4;
        launchTriIn256<CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a, b, t2,
                               n, np, cs, RectMap{}, cs);
        contract();
        triangleOutRun<CC, WO, float, half, 16, false>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), t2, into(pair), n, np);
      });
      return;
    }
    if (!biased && HW == C && C == 128 && triFusedFits<__nv_bfloat16>()) {   // see fusedtriangle.cuh
      half* t2 = scratch<half>("tri.t2whole", cs * C);
#if LF_TRI_F16_AB
      // Held jobs (multiple GPUs, frames or embeddings only) cannot replay a seed group.
      if (triF16Ab() && triFusedFits<half>() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          (fl90::pvOvfSlot() || !capturingNow())) {
#if LF_TRI_F16_AB == 1 && LF_TRI_OB0_SM70
        if (TRI_F16_AB_R14)
          triangleFused128<half, 6>(pair, mask, n, np, cs, C, pre, pg, outgoing, alpha, t2);
        else
#endif
          triangleFused128<half>(pair, mask, n, np, cs, C, pre, pg, outgoing, alpha, t2);
      } else
#endif
        triangleFused128<__nv_bfloat16>(pair, mask, n, np, cs, C, pre, pg, outgoing, alpha, t2);
      return;
    }
  }
  if constexpr (std::is_same_v<T, half>) {
    if (into(pair) == pair && tri64e::on(C, HW, biased, n, cs)) {      // (tri64e.cuh: each side of the product in one kernel)
      buffers(true);
      tri64e::runIn(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pg), a, b, cs, n, np);
      contract();
      tri64e::runOut(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                     Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, cs, n, np);
      return;
    }
  }
  size_t rowsPer = std::max<size_t>(1, CHUNK / (4 * HW));
  if (pairs > rowsPer && lever("tri.pgWhole", pairs * 4 * HW * sizeof(T), {"tri.pg"})) rowsPer = pairs;   // (as the transition's)
  buffers(std::is_same_v<T, half> && rowsPer >= pairs && (HW & 31) == 0 && (np & 1) == 0);
  T* norm = scratch<T>("tri.norm", pairs * C);
  T* pgOut = scratch<T>("tri.pg", std::min(rowsPer, pairs) * 4 * HW);
  for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
    size_t rows = std::min(rowsPer, pairs - r0);
    lnPairRows<T>(pair, r0, norm + r0 * C, rows, C, pre + ".leftNormInputScale", pre + ".leftNormInputOffset");
    linear<T, T>(norm + r0 * C, pgOut, rows, C, 4 * HW, pg);
    if (biased) triBias<T>(pgOut, projectionGateBias(pre, HW), rows, 4 * HW);
    if (std::is_same_v<T, half> && r0 == 0 && rows == pairs && (HW & 31) == 0 && (np & 1) == 0) {
      triGateK<T><<<dim3((unsigned)((cs + 63) / 64), (unsigned)(HW / 32)), dim3(32, 8), 0, STREAM>>>(
        pgOut, mask, a, b, r0, rows, HW, cs, n, np);
    } else {
      unsigned gc = std::is_same_v<T, half> && (HW & 63) == 0 ? (unsigned)(HW / 64) : (unsigned)((HW + 31) / 32);
      triGateK<T><<<dim3((unsigned)((rows + 31) / 32), gc), dim3(32, 8), 0, STREAM>>>(
        pgOut, mask, a, b, r0, rows, HW, cs, n, np);
    }
  }
  contract();
  rowsPer = std::max<size_t>(1, CHUNK / std::max(C, HW));
  T* centred = scratch<T>("tri.centred", std::min(rowsPer, pairs) * HW);
  T* t1 = scratch<T>("tri.t1", std::min(rowsPer, pairs) * C);
  T* t2 = scratch<T>("tri.t2", std::min(rowsPer, pairs) * C);
  for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
    size_t rows = std::min(rowsPer, pairs - r0);
    if (fitsSmem((size_t)HW * 33 * 4)) {   // C * 33 floats of shared memory: past the 48 KB default from C = 373 (IntelliFold-2's 512)
      launchCenterNorm<T>(prod, centred, r0, rows, HW, cs, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), n, np);
    } else {
      centerNormStreamK<T><<<(unsigned)((rows + 31) / 32), dim3(32, 8), 0, STREAM>>>(prod, centred, r0,
        rows, HW, cs, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), n, np);
    }
    linear<T, T>(centred, t1, rows, HW, C, pre + ".outputProjection");
    linear<T, T>(norm + r0 * C, t2, rows, C, C, pre + ".gatingLinear");
    if (biased) { triBias<T>(t1, pre + ".outputProjectionBias", rows, C); triBias<T>(t2, pre + ".gatingLinearBias", rows, C); }
    WITH_PAIR_T(
      size_t gw = std::is_same_v<T, half> && std::is_same_v<PT, P16> && ((rows * C) & 7) == 0 ? (rows * C) >> 3
                : std::is_same_v<T, half> && std::is_same_v<PT, float> && ((rows * C) & 3) == 0 ? (rows * C) >> 2 : rows * C;
      gatedAddK<T, PT><<<blocks(gw), 256, 0, STREAM>>>(pairRow(into(pair), r0, C), t1, t2, rows * C));
  }
}
#else
;
#endif

// ---------------------------------------------------------------- transition
#include "fusedtransition.cuh"
#include "mx8trans12.h"
#if LF_MXFP8_TRANS_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8trans12host.cuh"
#endif
#include "nv4wide12.h"
#if LF_WIDE_NVFP4_SM12 && defined(LF_AF3_MAIN_TU)
#include "nv4wide12host.cuh"
#endif
#include "mx8wide12.h"
#if LF_MXFP8_WIDE_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8wide12host.cuh"
#endif
#include "trans_wide_ada.h"
#include "glu90.cuh"
#include "glu80.cuh"
#include "../../ef2/src/transi8.cuh"
#if LF_TI8F_SM89 && defined(LF_AF3_MAIN_TU)
namespace ti8f_sm89 {
struct Packed {
  wide_ada_slab::HeldSlab slab{};
  const half* w1 = nullptr;
  const half* w2 = nullptr;
  int I = 0;
};
struct State {
  bool prepared = false;
  bool declined = false;
  bool hooked = false;
  std::map<std::string, Packed> cache;
};
inline State& state() {
  static LF_TLS State s;
  return s;
}
inline void clearCache(bool trimPoolAfter = false) {
  State& s = state();
  s.prepared = s.declined = false;
  wide_ada_slab::freeHeldSlabs([&](auto&& fn) {
    for (auto& kv : s.cache) fn(kv.second.slab);
  }, trimPoolAfter);
  s.cache.clear();
}
inline void decline() { clearCache(/*trimPoolAfter=*/true); state().declined = true; }
inline void prepareModel() {
  State& s = state();
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    s.hooked = true;
  }
  if (s.prepared || s.declined || capturingNow()) return;
  if (ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox() || INT8_HELD ||
      !smHolds(2, ti8f::smem()))
    return;
  struct Target { std::string pre; int I; };
  std::vector<Target> targets;
  const std::string t1Suffix = ".pairTransition.transition1";
  const size_t cutSuffix = sizeof(".transition1") - 1;
  for (const auto& [name, e] : M.index) {
    if (!weightOnDevice(name, e)) continue;
    if (name.size() <= t1Suffix.size() ||
        name.compare(name.size() - t1Suffix.size(), t1Suffix.size(), t1Suffix) != 0)
      continue;
    const std::string pre = name.substr(0, name.size() - cutSuffix);
    if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0 ||
        pre.compare(0, 9, "affinity.") == 0)
      continue;
    if (!hasW(pre + ".transition2") || !hasW(pre + ".inputLayerNormScale")) continue;
    if ((int)lenW(pre + ".inputLayerNormScale") != ti8::C) continue;
    const size_t w1Len = lenW(pre + ".transition1");
    if (w1Len == 0 || (w1Len % (2 * (size_t)ti8::C)) != 0) continue;
    const int I = (int)(w1Len / (2 * (size_t)ti8::C));
    if (I <= 0 || (I % ti8f::NC) != 0 || lenW(pre + ".transition2") != (size_t)I * (size_t)ti8::C) continue;
    targets.push_back({pre, I});
  }
  if (targets.empty()) { s.prepared = true; return; }
  size_t needBytes = 0;
  std::vector<std::string> cold;
  for (const Target& t : targets) {
    if (s.cache.find(t.pre) == s.cache.end()) {
      needBytes += wide_ada_slab::alignUp256(ti8f::packedBytes(t.I));
      cold.push_back(t.pre + ".transition1");
      cold.push_back(t.pre + ".transition2");
    }
  }
  needBytes += coldHalfBytes(cold);
  if (needBytes > 0 && !roomFor(needBytes)) { decline(); return; }
  struct Rollback {
    bool committed = false;
    ~Rollback() { if (!committed) clearCache(/*trimPoolAfter=*/true); }
  } rb;
  bool packedAny = false;
  bool primed = false;
  for (const Target& t : targets) {
    const half* W1 = Wh(t.pre + ".transition1");
    const half* W2 = Wh(t.pre + ".transition2");
    if (!W1 || !W2) { rb.committed = true; decline(); return; }
    auto it = s.cache.find(t.pre);
    if (it != s.cache.end() && it->second.w1 == W1 && it->second.w2 == W2 && it->second.I == t.I)
      continue;
    if (it != s.cache.end()) {
      wide_ada_slab::HeldSlab old = it->second.slab;
      s.cache.erase(it);
      wide_ada_slab::freeHeldSlabOne(old, false);
    }
    wide_ada_slab::HeldSlabGuard guard;
    if (!wide_ada_slab::allocHeldSlab(guard.slab, wide_ada_slab::alignUp256(ti8f::packedBytes(t.I)))) {
      rb.committed = true; decline(); return;
    }
    if (!primed) { ti8f::primeSmem<P16>(); primed = true; }
    ti8f::pack(W1, W2, guard.slab.ptr, t.I);
    CK(cudaGetLastError());
    Packed p{};
    p.w1 = W1; p.w2 = W2; p.I = t.I;
    auto inserted = s.cache.emplace(t.pre, p);
    if (inserted.second) inserted.first->second.slab = guard.release();
    packedAny = true;
  }
  if (packedAny) pdlMarkPack();
  rb.committed = true;
  s.prepared = true;
}
inline const unsigned char* lookup(const std::string& pre, int I) {
  const State& s = state();
  if (!s.prepared) return nullptr;
  const auto it = s.cache.find(pre);
  if (it == s.cache.end() || it->second.I != I) return nullptr;
  // Missing mirrors must fall through without allocating during capture.
  const auto w1 = WH.find(pre + ".transition1"), w2 = WH.find(pre + ".transition2");
  if (w1 == WH.end() || w2 == WH.end() || it->second.w1 != w1->second || it->second.w2 != w2->second) return nullptr;
  return it->second.slab.ptr;
}
}  // namespace ti8f_sm89
#endif
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
#include "trans_wide_ada_host.cuh"
#endif
// LF_TI8F_PREFER_SM89: does ti8f take this transition? Every condition the block below applies, in its order, so that a true
// answer means the INT8 kernel runs and #691 may stand aside. Without the switch, or built without either path, always false.
inline bool ti8fPrefersHere(const std::string& pre, size_t rows, int C, int I) {
#if LF_TI8F_PREFER_SM89 && LF_TI8F_SM89 && defined(LF_AF3_MAIN_TU)
  return PAIR16 && C == ti8::C && I % ti8f::NC == 0 &&
         rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS &&
         adaInt8Eligible(pre) && smHolds(2, ti8f::smem()) && ti8f_sm89::lookup(pre, I) != nullptr;
#else
  (void)pre; (void)rows; (void)C; (void)I;
  return false;
#endif
}
#include "gridi8.cuh"
#if defined(LF_AF3_MAIN_TU) && LF_MX8_HYBTRANS12
#include "mx8hyb12host.cuh"
#endif
#include "tc5glu.h"
#if LF_TC5_GLU_WIDE && defined(LF_AF3_MAIN_TU)
#include "tc5gluhost.cuh"
#endif
#include "glu256_80.h"
#if LF_GLU256_80 && defined(LF_AF3_MAIN_TU)
#include "glu256_80host.cuh"
#endif
template <class T>
// rowsMost: the most rows this call site is ever handed (an MSA's trunk.Smax x tokens) - its whole-rows levers are
// decided against that, so a pass with few rows cannot take room a later pass with more needs elsewhere; NEVER_WHOLE
// for a call site that always takes its rows in chunks
void transition(float* x, size_t rows, int C, int factor, const std::string& pre, T* xnGiven = nullptr, size_t rowsMost = 0)
#if LF_BODY_P
{
  if (isDeadTransition(pre)) return;
  const bool neverWhole = rowsMost == NEVER_WHOLE;
  if (neverWhole) rowsMost = rows;
  // the width is the weight's (OpenDDE's refiner is factor 2 where its trunk is 4)
  (void)factor;
  size_t w1 = lenW(pre + ".transition1");
  if (w1 % (2 * (size_t)C)) { fprintf(stderr, "%s.transition1 has %zu elements, not C %d x 2I\n", pre.c_str(), w1, C); lfExit(1); }
  int I = (int)(w1 / (2 * (size_t)C));
  // Keep the last trunk pair transition on the existing 16-bit paths, including when another
  // 8-bit implementation would take the call after the first one declines it.
  const bool last16 = std::is_same_v<T, half> && !xnGiven && lastTrunkTransition(pre);
#if defined(LF_AF3_MAIN_TU) && LF_MX8_HYBTRANS12
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && mx8hyb12::run(x, into(x), rows, C, I, pre)) return;
#endif
  // (the fused 128-channel kernel adds in place, so not under a redirected residual - nothing parallel is 128 wide)
  // (an FP8 card at 128 channels under --approx: the transition on e4m3 MMAs, fp8host.cuh's SwiGLU form; else the f16 fused kernel)
#if LF_MXFP8_TRANS_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && !RESIDUAL_INTO && mx8tr12::run(x, rows, C, I, pre)) return;
#endif
#if LF_WIDE_NVFP4_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) { if (!xnGiven && !last16 && nv4w12::run(x, into(x), rows, C, I, pre)) return; }
#endif
#if LF_MXFP8_WIDE_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && mx8w12::run(x, into(x), rows, C, I, pre)) return;
#endif
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
  // ...unless the INT8 transition below (ti8f, #1365) is ready for this very call: #691 is reached first and returns, so on an
  // RTX 4090 Protenix-2 never saw the INT8 kernel. Its trunk at 1,000 tokens, --fp8 --approx=2, three folds a process, A B B A:
  // #691 24.59 s, INT8 24.16 s (-1.74%), neither 25.73 s - so #691 is worth 4.7% over neither, and the INT8 path 5.8% over that.
  // Off by default: a fold's bytes change where it takes over. The test repeats every condition of the ti8f block, lookup
  // included, so #691 is skipped only where the INT8 kernel is certain to run - and nowhere else, since #691 also declines at
  // short lengths, on a missing cache entry and during an overflow fallback, and must stay the path there.
  if constexpr (std::is_same_v<T, half>)
    if (!xnGiven && !last16 && !ti8fPrefersHere(pre, rows, C, I) && trans_wide_ada::run(x, into(x), rows, C, I, pre)) return;
#endif
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && !RESIDUAL_INTO && f8a::transition8(x, rows, C, I, pre)) return;
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !RESIDUAL_INTO && fusedTransition(x, rows, C, I, pre)) return;
#if LF_TC5_GLU_WIDE && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && tc5glu::run(x, into(x), rows, C, I, pre, neverWhole, rowsMost)) return;
#endif
#if LF_LIVE_UNITS_256_GRAN
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C == tri90::CZ && (I == tri90::TI || I == 512 || (I >= 128 && I <= tri90::TI && (I % 128) == 0)) && rows >= (size_t)h90Min() * h90Min() && hopperKernels()) {
#else
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C == tri90::CZ && (I == tri90::TI || I == 512) && rows >= (size_t)h90Min() * h90Min() && hopperKernels()) {
#endif
    // Hopper, C=256, I=1024 (Protenix-2): single fused wgmma SwiGLU kernel (no [rows, 1024] HBM round-trip)
    // (...with its e4m3 up-projection where the card's FP8 forms are on, as ESMFold2 runs it: that form measured FREE there - the
    // same seed 0.07 A from --no-fp8, pLDDT -0.00, dev/ef2.md - and here: Protenix-2 on 5CAJ with its alignment 94.89 with glu90,
    // 94.87 f16, 95.02 e4m3, each within 0.03 A of the first. A GH200, warm trunk: 245 -> 225 (f16) -> 214 ms at 256 tokens,
    // 1,020 -> 944 -> 907 at 512. Chai-1's parallel updates come this way since the kernels took a residual of their own (dst).)
    tri90::transition(x, rows, pre + ".", !last16, into(x), I);  // (chai-1's parallel update: the residual into(x); its hidden width 512)
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !PAIR16 && glu90::use8Float(C, I, rows) && !last16) {
    // Hopper float MSA track (Mol-1 C=192 I=768, optional Chai-1 C=256): LN->e4m3 + glu90Fp8K + FP8->FP32 residual down-proj.
    const size_t rowsPer = std::max<size_t>(glu90::BM, std::min<size_t>((size_t)65536, ((size_t)1 << 29) / I / glu90::BM * glu90::BM));
    const size_t chunk = std::min(rowsPer, rows);
    uint8_t* x8 = scratch<uint8_t>("tr.x8", chunk * C);
    uint8_t* gated8 = scratch<uint8_t>("tr.gated8", chunk * I);
    float* dst = into(x);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu90::upDown8Float(x + r0 * C, dst + r0 * C, r, C, I, pre, x8, gated8);
      e8Sat("trunk: msa transition LN (tr.x8)", x8, r * C);
      e8Sat("trunk: msa transition gated (tr.gated8)", gated8, r * I);
    }
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !PAIR16 && glu90::use16Float(C, I, rows)) {
    // 100% 16-bit Hopper float MSA track (--no-fp8 Mol-1 C=192 I=768): floatToBf16StatsK + glu90K + bf16->f32 residual.
    const size_t rowsPer = std::max<size_t>(glu90::BM, std::min<size_t>((size_t)65536, ((size_t)1 << 28) / I / glu90::BM * glu90::BM));
    const size_t chunk = std::min(rowsPer, rows);
    using B16 = __nv_bfloat16;
    B16* xbf = scratch<B16>("tr.xbf", chunk * C);
    B16* gated = scratch<B16>("tr.gatedbf", chunk * I);
    float* dst = into(x);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu90::upDown16Float(x + r0 * C, dst + r0 * C, r, C, I, pre, xbf, gated);
    }
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use8(C, I, rows) && !last16) {
    // Hopper, a bf16 wide pair with FP8 on: LN->e4m3 + persistent ping-pong wgmma m64n256k32 SwiGLU.
    // Default writes e4m3 gated at x2 (max +-224, no clipping) -> fp8GemmTN; AF3_GLU90_DOWN8=0 keeps bf16 down-projection.
    using B16 = __nv_bfloat16;
    // Align only the chunk limit: TMA masks the final partial tile so it shares the body launch and down-proj (H100A 5e1ac52).
    const size_t rowsPer = std::max<size_t>(glu90::BM, ((size_t)1 << 29) / I / glu90::BM * glu90::BM);
    const size_t chunk = std::min(rowsPer, rows);
    uint8_t* x8 = scratch<uint8_t>("tr.x8", chunk * C);
    if (glu90::down8On(C)) {
      uint8_t* gated8 = scratch<uint8_t>("tr.gated8", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        glu90::upDown8(reinterpret_cast<const B16*>(pairRow(x, r0, C)), reinterpret_cast<B16*>(pairRow(into(x), r0, C)),
                       r, C, I, pre, x8, gated8);
        e8Sat("trunk: pair transition LN (tr.x8)", x8, r * C);
        e8Sat("trunk: pair transition gated (tr.gated8)", gated8, r * I);
      }
    } else {
      B16* gated = scratch<B16>("tr.gatedbf", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        glu90::up8Bf16(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, x8, gated);
        linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
      }
    }
    return;
  }
  // The preceding 8-bit transitions finish with tr.x8 and tr.gated8 on this
  // stream. Give the last 16-bit transition at most half as many rows in
  // the same bytes. Distinct tr.* names would take distinct scratch slots.
  auto lastChunk = [rows, I](size_t tile) {
    const size_t bound = std::min(rows / 2, (size_t(1) << 27) / I);
    return std::max(tile, bound / tile * tile);
  };
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use16Hacc(C, I, rows)) {
    using B16 = __nv_bfloat16;
    if (glu90::tryFusedWide16(reinterpret_cast<const B16*>(pairRow(x, 0, C)), reinterpret_cast<B16*>(pairRow(into(x), 0, C)), rows, C, I, pre)) return;
    static const bool useDown = false;
    const bool reuse = fp8Asked90() && last16;
    // On short-of-room paths keep both temporary matrices within the per-buffer budget.
    // A narrowing transition can have more columns in tr.x16 than in tr.gatedbf.
    const int width = SCRATCH_DIRECT ? std::max(C, I) : I;
    const size_t rowsPer = reuse ? lastChunk(128) : std::max<size_t>(128, ((size_t)1 << 29) / width / 128 * 128);
    const size_t chunk = std::min(rowsPer, rows);
    half* x16 = scratch<half>(reuse ? "tr.x8" : "tr.x16", chunk * C);
    if (useDown) {
      half* gated16 = scratch<half>(reuse ? "tr.gated8" : "tr.gated16", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        glu90::upDown16Hacc(reinterpret_cast<const B16*>(pairRow(x, r0, C)), reinterpret_cast<B16*>(pairRow(into(x), r0, C)),
                            r, C, I, pre, x16, gated16);
      }
    } else {
      B16* gated = scratch<B16>(reuse ? "tr.gated8" : "tr.gatedbf", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        glu90::up16HaccBf16(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, x16, gated);
        linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
      }
    }
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use(C, I, rows)) {
    // Hopper, a bf16 pair: the widening as a wgmma GEMM with the LayerNorm folded into it (glu90.cuh), then the second GEMM into the
    // pair as below. Rows a chunk within the same 512M-element budget for the [rows, I] gated activation
    using B16 = __nv_bfloat16;
    // (all the rows in one chunk where they fit the budget: rounding a single chunk down to BM rows launched every
    // transition twice, the second for a tail of fewer than BM rows - NEON's 450aa28a)
    const bool reuse = fp8Asked90() && last16;
    const size_t budget = ((size_t)1 << 29) / I;
    const size_t rowsPer = reuse ? lastChunk(glu90::BM) :
        (rows <= budget ? rows : std::max<size_t>(glu90::BM, budget / glu90::BM * glu90::BM));
    B16* gated = scratch<B16>(reuse ? "tr.gated8" : "tr.gatedbf", std::min(rowsPer, rows) * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu90::up(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, gated);
      linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
    }
    return;
  }
  // One INT8 kernel for the whole 256-channel transition (ti8f).
  if constexpr (std::is_same_v<T, half>)
    if (!xnGiven && !last16 && PAIR16 && C == ti8::C && I % ti8f::NC == 0 &&
        rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS) {
      const unsigned char* wq = nullptr;
#if LF_TI8F_SM89 && defined(LF_AF3_MAIN_TU)
      if (adaInt8Eligible(pre) && smHolds(2, ti8f::smem())) wq = ti8f_sm89::lookup(pre, I);
#endif
      if (!wq && int8Asked() && smHolds(3, ti8f::smem())) {
        wq = i8Packed(pre + ".ti8f", ti8f::packedBytes(I), [&](unsigned char* d) {
          ti8f::pack(Wh(pre + ".transition1"), Wh(pre + ".transition2"), d, I);
        });
      }
      if (wq) {
        ti8f::run<P16>(x, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), wq, rows, I, into(x));
        return;
      }
    }
  // (512 channels on an A100, a bf16 pair - IntelliFold-2: the widening on the INT8 tensor cores, ti8w, 1.4x transitionUpK<512>'s;
  // then the second GEMM into the pair as below)
  // (and 384 channels - OpenDDE: with the INT8 triangle input and output below, its trunk 624 -> 556 ms on 5CAJ's alignment,
  // 171 -> 158 at 128 tokens, 10.76 -> 9.30 s at 1,024, never behind from 64; pLDDT 96.35 -> 96.24 over eight seeds)
  if constexpr (std::is_same_v<T, half>) if (!last16) {
    bool done = false;
    auto wide8 = [&](auto width) {
    constexpr int CW = decltype(width)::value;
#if LF_WIDE_I8_80
    if (!xnGiven && C == CW && widei8::runTransition<CW>(x, into(x), rows, I, pre, neverWhole, rowsMost, CHUNK / 2)) {
      done = true;
      return;
    }
#endif
    using G5 = ti8w::Geo<CW, 8, 16>;
    if (!xnGiven && PAIR16 && C == CW && I % 16 == 0 && int8Asked() && smHolds(2, G5::smem()) &&
        rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS) {
      using B16 = P16;
      const unsigned char* wq = i8Packed(pre + ".ti8w", (size_t)(I / 16) * G5::CHUNK,
                                         [&](unsigned char* d) { ti8w::quantiseW1<CW, 16>(Wh(pre + ".transition1"), d, I); });
      const size_t budget = widei8::transitionBudget(rows, rowsMost, C, (size_t)I, neverWhole, CHUNK / 2, {"tr.gated", "tr.gatedbf"});
      static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
      const size_t wave = (size_t)sms * 2 * G5::R;                       // (whole waves of blocks a chunk)
      size_t rowsPer = std::max<size_t>(G5::R, budget / I);
#if LF_WIDE_I8_80
      rowsPer = (widei8::ampere80() && rows <= rowsPer) ? rows : (rowsPer >= wave ? rowsPer / wave * wave : rowsPer >= wave / 2 ? wave / 2 : rowsPer / G5::R * G5::R);
#else
      rowsPer = rowsPer >= wave ? rowsPer / wave * wave : rowsPer >= wave / 2 ? wave / 2 : rowsPer / G5::R * G5::R;   // (...or a block an SM)
#endif
      B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        const size_t r = std::min(rowsPer, rows - r0);
        ti8w::run<B16, B16, CW, 8, 16, 2>(pairRow(x, r0, C), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), wq, gated, r, I);
        linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
      }
      done = true;
    }
    };
    wide8(std::integral_constant<int, 512>{}); if (!done) wide8(std::integral_constant<int, 384>{});
    if (!done) wide8(std::integral_constant<int, 448>{}); if (!done) wide8(std::integral_constant<int, 320>{});      // (Mol-1)
    if (done) return;
  }
  if constexpr (std::is_same_v<T, half>) {
#if LF_GLU256_80 && defined(LF_AF3_MAIN_TU)
    if (!xnGiven && PAIR16 && !(bf16Kernels() && glutc::use(C, I, rows)) &&
        glu256_80::run(x, into(x), rows, C, I, pre))
      return;
#endif
#if LF_WIDEGEMM80
    if (!xnGiven && PAIR16 && !(bf16Kernels() && glutc::use(C, I, rows)) &&
        widegemm80::runTransition(x, into(x), rows, C, I, pre, neverWhole, rowsMost))
      return;
#endif
    // 256 channels: LN, the widening and SwiGLU in one kernel (fused256.cuh), then the second GEMM with the
    // residual as its beta - the [rows, 2I] widening never written
    // Both the 16- and 32-column stages read complete 32-column W1 tiles. A partial tile
    // would leave channels unwritten or read past the packed weight. Use the generic path for it.
    if (!xnGiven && rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS && wideFits(C) && I % 32 == 0 && !(PAIR16 && bf16Kernels() && glutc::use(C, I, rows))) {   // (the B200: glu80.cuh below, on tcgen05)
      const half* w1t = transitionW1Tiles<false>(Wh(pre + ".transition1"), C, I, 32);
      wideUpWidths(C, [&](auto width) {
        constexpr int CC = decltype(width)::value;
        // whole waves of transitionUpK<CC, WU, NC, XR> inside a 512M-element budget where the card has the room (as ef2's
        // transition256): at 261 tokens (5CAJ) the 32M-element CHUNK/2 budget split each transition into 3 chunks
        // (624 GEMMs a fold), where 512M runs every block unchunked (208 GEMMs; opendde transition2 100.5 -> 70.8 ms
        // and transitionUpK<384> 56.1 -> 45.0 ms, protenix2 transition 70.4 -> 61.6 ms). The room asked for is only what
        // the rows need under that cap, and a short pair takes CHUNK/2; a 144M cap instead cost 988 tokens on the A100
        // (protenix2 trunk 11,457 -> 11,574 ms, opendde 20,663 -> 20,743) with roomFor already guarding long folds.
        // On a 99 KB shared-memory device (Blackwell sm_120, Ada sm_89), C = 512's 8-warp 32-column form (130 KB) does not
        // fit and previously fell back to the unfused 4-pass path (~112 ms/pass = ~450 ms/fold on intellifold2); the 8-warp
        // 16-column 4-round form (96.5 KB) runs on-chip at 72.3 ms/pass and is byte-identical (with FP8 triangle and direct
        // bf16/transposed grid attention, intellifold2 5CAJ trunk on RTX PRO 6000: 1513.6 -> 1292.8 ms cold, 1482.3 -> 1265.7 ms warm).
        auto runUp = [&](auto wuTag, auto ncTag, auto xrTag, auto mbTag) {
          constexpr int WU = decltype(wuTag)::value, NC = decltype(ncTag)::value, XR = decltype(xrTag)::value, R = 16 * WU;
          constexpr int MB = decltype(mbTag)::value > 0 ? decltype(mbTag)::value
                           : (CC <= 256 && WU == 8 && XR == 1) ? 2 : 1;      // (transitionUpK's own default)
          constexpr size_t smem = transitionUpSmem<CC, WU, NC, XR>();
          const size_t budget = widei8::transitionBudget(rows, rowsMost, C, (size_t)I, neverWhole, CHUNK / 2, {"tr.gated", "tr.gatedbf"});
          const size_t budgetRows = std::max<size_t>(R, budget / I);
#if LF_WIDE_I8_80
          size_t rowsPer = (widei8::ampere80() && rows <= budgetRows) ? rows : transitionUpChunkRows<CC, WU, NC, XR, MB>(smem, budgetRows);
#else
          size_t rowsPer = transitionUpChunkRows<CC, WU, NC, XR, MB>(smem, budgetRows);
#endif
          if (PAIR16) {
            // a bf16 pair: the gated rows in bf16 and the second GEMM bf16 throughout, accumulating straight into the
            // pair - no f16 product and add pass
            using B16 = P16;
            B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
#if LF_AF3_UP2
            if constexpr (CC == 256 && WU == 8 && NC == 32 && XR == 1) {
              if (ccOf() == 80 && bf16Kernels() && (I & 31) == 0) {
                constexpr size_t smem2 = transitionUpSmem<256, 4, 32, 1, 2>();
                static_assert(smem2 == smem, "MT=2 row footprint matches 8-warp smem");
                static LF_TLS bool attr2 = false;
                if (!attr2) { smemAttr((transitionUpK<256, 4, 32, 1, P16, P16, 2, 2>), (int)smem2); attr2 = true; }
                for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
                  size_t r = std::min(rowsPer, rows - r0);
                  transitionUpK<256, 4, 32, 1, P16, P16, 2, 2><<<(unsigned)((r + 127) / 128), 128, smem2, STREAM>>>(
                    pairRow(x, r0, C), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1t, gated, r, I);
                  linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
                }
                return;
              }
            }
#endif
            static LF_TLS bool attr = false;
            if (!attr) { smemAttr((transitionUpK<CC, WU, NC, XR, B16, B16, MB>), (int)smem); attr = true; }
            for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
              size_t r = std::min(rowsPer, rows - r0);
              transitionUpK<CC, WU, NC, XR, B16, B16, MB><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
                pairRow(x, r0, C), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1t, gated, r, I);
              linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
            }
            return;
          }
          half* gated = scratch<half>("tr.gated", std::min(rowsPer, rows) * I);
          static LF_TLS bool attr = false;
          if (!attr) { smemAttr((transitionUpK<CC, WU, NC, XR, float, half, MB>), (int)smem); attr = true; }
          for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
            size_t r = std::min(rowsPer, rows - r0);
            transitionUpK<CC, WU, NC, XR, float, half, MB><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
              x + r0 * C, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1t, gated, r, I);
            linear<half, float>(gated, into(x) + r0 * C, r, I, C, pre + ".transition2", false, 1.f);
          }
        };
        using I0 = std::integral_constant<int, 0>;
        // A ~100 KB-an-SM card (a GB10: 102,400 bytes) holds ONE block of the 8-warp 32-column form at 256 channels
        // (67.6 KB), which fitsSmem alone still picks: there the 16-column 4-round form held to 128 registers (MINB 2,
        // 33 KB) runs two. Byte-identical (the same k order).
        static const bool oneBlock = [] {
          int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
          CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
          return (size_t)perSm < 2 * (transitionUpSmem<256, 8, 32, 1>() + 1024);
        }();
        if constexpr (CC == 256) {
          if (oneBlock && fitsSmem(transitionUpSmem<CC, 8, 16, 4>())) {
            runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
            return;
          }
        }
        if (fitsSmem(transitionUpSmem<CC, 8, 32, 1>())) {
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, I0{});
        } else {
          // (wideFits(C) already checked fitsSmem(wideUpFitsSmem(C)): 256 fits (8,32,1), 384 fits (8,16,4), 512 fits (8,16,8))
          if constexpr (CC == 384) {
            runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, I0{});
          } else if constexpr (CC == 512) {
            if (fitsSmem(transitionUpSmem<CC, 8, 16, 4>()))
              runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, I0{});
            else
              runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{}, I0{});
          } else {
            fprintf(stderr, "pairTransition: width %d failed wideFits smem invariant\n", CC); lfExit(1);
          }
        }
      });
      return;
    }
    // (a T4's form of it - transitionUpK<256, 16, 16, 8>, rows normed in rounds, ~49 KB - is what ESMFold2 takes
    // there; here it measured LEVEL on a Colab T4: protenix2's fused transition 1083 ms against the LN, GEMM and
    // SwiGLU passes' ~1100, the folds within the card's drift. Not taken.)
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && rows >= 16384 && glu80::use(C, I)) {
    // a width the per-width kernels above are not built for (Mol-1's 448), off Hopper: the widening as one GEMM at any width a multiple
    // of 64, the LayerNorm folded into it (glu80.cuh), then the second GEMM into the pair. (Hopper takes glu90.cuh at every width; here
    // the per-width kernels stay where they exist, glu80 measuring 6-7% slower than them on an A100 and 2-14% on an RTX PRO 6000.)
    using B16 = P16;
    const size_t budget = widei8::transitionBudget(rows, rowsMost, C, (size_t)I, neverWhole, CHUNK / 2, {"tr.gatedbf"});
    const size_t budgetRows = budget / I;
#if LF_WIDE_I8_80
    const size_t rowsPer = (widei8::ampere80() && rows <= budgetRows) ? rows : std::max<size_t>(glu80::BM, std::min<size_t>(rows, budgetRows) / glu80::BM * glu80::BM);
#else
    const size_t rowsPer = std::max<size_t>(glu80::BM, std::min<size_t>(rows, budgetRows) / glu80::BM * glu80::BM);
#endif
    B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu80::up(reinterpret_cast<const P16*>(pairRow(x, r0, C)), r, C, I, pre, gated);
      linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
    }
    return;
  }
  // every row in one pass where the card has the room (OpenDDE at 255 tokens: the trunk's transitions 370 -> 353
  // ms for 0.6 GB; chunks of 1-8k rows, small enough for L2 to hold the widening, are 397-615 - the GEMMs lose more)
  size_t rowsPer = std::max<size_t>(1, CHUNK / (2 * I));
  if (rows > rowsPer && !neverWhole && lever(rowsMost ? "tr.whole.msa" : "tr.whole", std::max(rows, rowsMost) * (C + 3 * (size_t)I) * sizeof(T), {"tr.x", "tr.wide", "tr.gated"})) rowsPer = rows;
  T* xn = xnGiven ? xnGiven : scratch<T>("tr.x", std::min(rowsPer, rows) * C);
  T* wide = scratch<T>("tr.wide", std::min(rowsPer, rows) * 2 * I);
  T* gated = scratch<T>("tr.gated", std::min(rowsPer, rows) * I);
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    size_t r = std::min(rowsPer, rows - r0);
    if (!xnGiven) lnPairRows<T>(x, r0, xn, r, C, pre + ".inputLayerNormScale", pre + ".inputLayerNormOffset");
    // (f16 rows on an Ampere card - the MSA's transition at a width with no fused kernel, Mol-1's 192: the widening and its SwiGLU
    // in one kernel, glu80's with the rows already normed - `wide` never written)
    bool plain = false;
    if constexpr (std::is_same_v<T, half>)
      // (192 channels only - Mol-1's MSA: in this tree the 64- and 128-wide transitions, the pair's included, reach here too, and
      // the A100 branch had them on fused kernels before this; held to their bytes, not moved by a kernel meant for another width)
      if (C == 192 && rows >= 16384 && glu80::usePlain(C, I)) { glu80::upPlain<half>(xnGiven ? xnGiven + r0 * C : xn, r, C, I, pre, gated); plain = true; }
    if (!plain) {
      linear<T, T>(xnGiven ? xnGiven + r0 * C : xn, wide, r, C, 2 * I, pre + ".transition1");
      swiglu<T>(wide, gated, r, I);
    }
    linearIntoPairRows<T>(gated, into(x), r0, r, I, C, pre + ".transition2", "tr.x");
  }
}
#else
;
#endif

// ---------------------------------------------------------------- grid attention kernels
#include "flash.cuh"
#include "tri64e.cuh"
#if LF_PTRANS8H_SM12 || LF_TG_H16_SM12 || (LF_WIDEGEMM80 && (LF_TRANSDOWN_H16_SM12 || LF_GRIDIN_H16_SM12))
namespace f8a {
inline unsigned* pvHaccAcquire() {
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  static LF_TLS unsigned* ovf = nullptr;
  if (!ovf) {
    if (capturingNow()) return nullptr;
    ovf = fl90::pvOvfDev();
  }
  fl90::PV_HACC_USED = true;
  return ovf;
}
}  // namespace f8a
#endif
#if LF_GOUTTRANS_H16_SM86 && LF_PAIRFUSE80_F16_V2_GOUTTRANS
namespace pairfuse80 {
// Whether goutTrans80V2K may hold 16-bit sums (pairfuse80.cuh): sm_86, --approx=2, half sums allowed and not refused for
// this run, and the transition width measured (I = 512, OpenBind-0's C = 128 x 4: transition 2's one f16 sum is K = I, and
// the caller would take any I divisible by 32). No side effects; runGoutTrans asks it on its launch path, then
// goutTransH16Acquire for the flag.
// Cards: sm_86 alone. GeForce Ampere runs the f16-sum mma at twice the f32-sum rate; GA100 (sm_80) has no such split, so
// nothing to gain there. sm_89 has the same split but is out of this change's measured scope.
// Graph capture: this reads PV_HACC_OFF on the host while the trunk may be capturing. That holds because the trunk graph is
// destroyed at the end of the pass loop, before retryGroup can set PV_HACC_OFF (af3.cu), so a graph never outlives the value
// it was captured under. Moving that teardown after retryGroup would break it.
inline bool goutTransH16Wanted(int I) {
  return I == 512 && ccOf() == 86 && approxAllowed(2) && lfmath::allowApprox() && haccAllowed() &&
         !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
// fl90's pvOvf flag for a 16-bit-sum launch, marking PV_HACC_USED so the group's end reads it. Null if it would first be
// allocated inside a capture (the original kernel runs then). An overflow reruns the group with PV_HACC_OFF set.
inline unsigned* goutTransH16Acquire() {
  static LF_TLS unsigned* ovf = nullptr;
  if (!ovf) {
    if (capturingNow()) return nullptr;
    ovf = fl90::pvOvfDev();
  }
  fl90::PV_HACC_USED = true;
  return ovf;
}
}  // namespace pairfuse80
#endif
#if LF_PF_I8_RES && defined(LF_AF3_MAIN_TU) && !LF_REG_STAGES && !LF_PAIR_FP16
namespace pf_i8_res {
inline bool pfI8ResWanted() {
  return ccOf() == 86 && PAIR16 && bf16Tensor() &&
         approxAllowed(2) && int8Asked() &&
         !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}
inline void pfI8ResPrime() {
  // Eager warmup only. Mark PV_HACC_USED when a launch actually takes the slot.
  (void)fl90::pvOvfDev();
}
inline unsigned* pfI8ResAcquire() {
  unsigned* ovf = fl90::pvOvfSlot();
  if (!ovf) {
    if (capturingNow()) return nullptr;
    ovf = fl90::pvOvfDev();
  }
  fl90::PV_HACC_USED = true;
  return ovf;
}
}  // namespace pf_i8_res
#endif

// act[r][j] = norm[j][r] for the column direction, 16 bytes a thread (C * elem a multiple of 16)
__global__ void gatherTransposedK(const void* normV, void* actV, int n, int C, size_t r0, size_t R,
                                  int elem)
#if LF_OWN(0)
{
  int chunks = C * elem / 16;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * n * chunks) return;
  int c = (int)(t % chunks); size_t rest = t / chunks; size_t j = rest % n; size_t r = r0 + rest / n;
  reinterpret_cast<uint4*>(actV)[t] = reinterpret_cast<const uint4*>(normV)[(j * n + r) * chunks + c];
}
#else
;
#endif
// bias[h][i][stride], with zero padding past n.
template <bool HeadMajor, class TB>
__global__ void biasLayoutK(const float* raw, TB* bias, int n, int stride, int heads, bool swap, float scale)
#if LF_OWN(0)
{
  __shared__ float tile[32][33];  // Pad the transposed read to avoid bank conflicts.
  int x = threadIdx.x, y = threadIdx.y;
  int rows = HeadMajor || swap ? 32 : 16;
  int i = blockIdx.y * rows, j = (HeadMajor ? blockIdx.x : blockIdx.z) * 32;
  int h = HeadMajor ? blockIdx.z : blockIdx.x;
  if (swap) {
#pragma unroll
    for (int k = y; k < 32; k += 8) {
      size_t p = (size_t)(j + k) * n + i + x;
      if (j + k < n && i + x < n)
        tile[k][x] = raw[HeadMajor ? (size_t)h * n * n + p : p * heads + h];
    }
    __syncthreads();
  }
#pragma unroll
  for (int k = y; k < rows; k += 8) {
    if (i + k >= n || j + x >= stride) continue;
    size_t p = (size_t)(i + k) * n + j + x;
    float v = 0.f;
    if (j + x < n)
      v = scale * (swap ? tile[x][k] : raw[HeadMajor ? (size_t)h * n * n + p : p * heads + h]);
    bias[((size_t)h * n + i + k) * stride + j + x] = fromF<TB>(v);
  }
}
#else
;
#endif
template <bool HeadMajor, class TB>
inline void layoutBias(const float* raw, TB* bias, int n, int stride, int heads, bool swap, float scale) {
  int rows = HeadMajor || swap ? 32 : 16;
  dim3 grid((stride + 31) / 32, (n + rows - 1) / rows, heads);
  // Schedule adjacent heads together when they share input cache lines.
  if (!HeadMajor) std::swap(grid.x, grid.z);
  biasLayoutK<HeadMajor><<<grid, dim3(32, 8), 0, STREAM>>>(raw, bias, n, stride, heads, swap, scale);
}
// the same from a chunk of pairs [r0, r0 + cnt) of raw (head-major over the chunk: [heads'][cnt]) - the
// padding columns are the caller's to zero unless Pad is set
template <class TB, bool Pad = false>
__global__ void biasFromRawRowsK(const float* raw, TB* bias, size_t r0, size_t cnt, int n, int stride, int heads,
                                 bool swap, float scale)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * cnt) return;
  size_t h = t / cnt, q = t % cnt, p = r0 + q, a = p / n, b = p % n;      // pair p is (a, b)
  size_t i = swap ? b : a, j = swap ? a : b;
  bias[(h * n + i) * stride + j] = fromF<TB>(scale * raw[h * cnt + q]);
  // Use the destination column after the swap, even when a chunk ends inside a row.
  if constexpr (Pad) if (j < stride - n) bias[(h * n + i) * stride + n + j] = fromF<TB>(0.f);
}
#else
;
#endif
// a (C, k) weight zero-padded to (C, kp) columns
LF_ONCE_T std::string paddedColumns(const std::string& w, int C, int k, int kp)
#if LF_BODY_T
{
  return concatColumns(w + "~pad" + std::to_string(kp), C, {{w, k, false}, {"", kp - k, false}});
}
#else
;
#endif
// pair[(r, j) or (j, r)] += out[r][j], eight channels a thread for bf16+f16 (else four)
template <class PT = float, class TO = float>
__global__ void __launch_bounds__(256, 6)
addGridK(float* __restrict__ pair, const TO* __restrict__ out, int n, int C, size_t r0, size_t R, bool tr)
#if LF_OWN(0)
{
  if constexpr (std::is_same_v<PT, P16> && std::is_same_v<TO, half>) {
    if ((C & 7) == 0) {
      int c8 = C >> 3;
      size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (t >= R * n * c8) return;
      size_t idx8;
      if (!tr) {
        idx8 = (r0 * n) * (size_t)c8 + t;
      } else {
        unsigned u = (unsigned)t, cu = (unsigned)c8, rest, c;
        if ((cu & (cu - 1)) == 0) { c = u & (cu - 1); rest = u >> (__ffs(cu) - 1); }
        else { rest = u / cu; c = u - rest * cu; }
        unsigned nu = (unsigned)n, r_rel = rest / nu, j = rest - r_rel * nu;
        size_t to = (size_t)j * nu + (r0 + r_rel);
        idx8 = to * (size_t)c8 + c;
      }
      uint4 p = reinterpret_cast<uint4*>(pair)[idx8], a = reinterpret_cast<const uint4*>(out)[t];
      P162* pp = reinterpret_cast<P162*>(&p);
      const half2* aa = reinterpret_cast<const half2*>(&a);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = p2f(pp[k]), y = __half22float2(aa[k]);
        pp[k] = f2p(x.x + y.x, x.y + y.y);
      }
      reinterpret_cast<uint4*>(pair)[idx8] = p;
      return;
    }
  }
  int c4 = C >> 2;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * n * c4) return;
  size_t idx4;
  if (!tr) {
    idx4 = (r0 * n) * (size_t)c4 + t;
  } else {
    unsigned u = (unsigned)t, cu = (unsigned)c4, rest, c;
    if ((cu & (cu - 1)) == 0) { c = u & (cu - 1); rest = u >> (__ffs(cu) - 1); }
    else { rest = u / cu; c = u - rest * cu; }
    unsigned nu = (unsigned)n, r_rel = rest / nu, j = rest - r_rel * nu;
    size_t to = (size_t)j * nu + (r0 + r_rel);
    idx4 = to * (size_t)c4 + c;
  }
  float4 v = pairLd4<PT>(pair, idx4 * 4), o;
  if constexpr (std::is_same_v<TO, float>) o = reinterpret_cast<const float4*>(out)[t];
  else { o.x = toF(out[t * 4]); o.y = toF(out[t * 4 + 1]); o.z = toF(out[t * 4 + 2]); o.w = toF(out[t * 4 + 3]); }
  v.x += o.x; v.y += o.y; v.z += o.z; v.w += o.w;
  pairSt4<PT>(pair, idx4 * 4, v);
}
#else
;
#endif
#ifndef LF_VEC_GATE_BIAS
#define LF_VEC_GATE_BIAS 1
#endif
template <class T>
__global__ void addGateBiasK(T* __restrict__ qkvg, const float* __restrict__ bias, size_t rows, int Wd)
#if LF_OWN(0)
{
#if LF_VEC_GATE_BIAS
  if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>) {
    if ((Wd & 3) == 0 && (((uintptr_t)qkvg | (uintptr_t)bias) & 15) == 0) {
      const unsigned w4 = (unsigned)(Wd >> 2);
      const size_t n4 = rows * (size_t)w4;
      const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (t4 >= n4) return;
      const size_t r = (n4 <= UINT32_MAX) ? (size_t)((unsigned)t4 / w4) : (t4 / w4);
      const int c = (int)(t4 - r * (size_t)w4) << 2;
      const float4 b = __ldg(reinterpret_cast<const float4*>(bias + c));
      T* gp = qkvg + r * ((size_t)Wd * 4) + (size_t)Wd * 3 + c;
      if constexpr (std::is_same_v<T, half>) {
        uint2 v = *reinterpret_cast<const uint2*>(gp);
        half2* h = reinterpret_cast<half2*>(&v);
        float2 a0 = __half22float2(h[0]), a1 = __half22float2(h[1]);
        h[0] = __floats2half2_rn(a0.x + b.x, a0.y + b.y);
        h[1] = __floats2half2_rn(a1.x + b.z, a1.y + b.w);
        *reinterpret_cast<uint2*>(gp) = v;
      } else {
        float4 v = *reinterpret_cast<const float4*>(gp);
        v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
        *reinterpret_cast<float4*>(gp) = v;
      }
      return;
    }
  }
#endif
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)Wd) return;
  size_t r = t / (size_t)Wd; int c = (int)(t % (size_t)Wd);
  T& g = qkvg[r * ((size_t)Wd * 4) + (size_t)Wd * 3 + c];
  g = fromF<T>(toF(g) + bias[c]);
}
#else
;
#endif
template <class T>
inline void launchAddGateBias(T* qkvg, const float* bias, size_t rows, int Wd) {
  if (!rows || Wd <= 0) return;
#if LF_VEC_GATE_BIAS
  const bool vec = (std::is_same_v<T, half> || std::is_same_v<T, float>) &&
                   (Wd & 3) == 0 && (((uintptr_t)qkvg | (uintptr_t)bias) & 15) == 0;
  const size_t n = vec ? (rows * (size_t)(Wd >> 2)) : (rows * (size_t)Wd);
#else
  const size_t n = rows * (size_t)Wd;
#endif
  addGateBiasK<T><<<blocks(n), 256, 0, STREAM>>>(qkvg, bias, rows, Wd);
}

// The unfused grid attention's LayerNorm and its pair-bias projection in one pass: the pair normed as
// layerNormK norms it (the same arithmetic, so `norm` is byte-identical) into `norm` AND shared memory, then
// projected on the tensor cores to 16 padded heads, head-major (out[h][row]) - where cuBLAS took the
// few-column GEMM as a 16x16 WMMA kernel that read the whole normed pair back.
template <int C, int WARPS, class PT = float,
          int MINB = C <= 64 ? 6 : C == 128 ? 5 : C == 256 ? 4 : C == 384 ? 3 : 2>
__global__ void __launch_bounds__(WARPS * 32, MINB) lnNormHeadsK(const float* __restrict__ x, const float* __restrict__ scale,
    const float* __restrict__ offset, const half* __restrict__ Wp, half* __restrict__ norm, float* __restrict__ out,
    size_t rows, int heads, int ntr, half* __restrict__ biasOut = nullptr, int biasN = 0, int biasStride = 0,
    bool biasSwap = false, float biasScale = 1.f
#if LF_STRUCTURAL_FAST
    , const float* __restrict__ extraBias = nullptr
#endif
    )
#if LF_OWN2(4, 1)
{
  // lnNormHeads tries four warps first. lnNormHeadsSmem<512>(4) is 80 KiB,
  // within the 99 KiB or larger opt-in block limit from sm_80 on. T4 needs the fallback.
  if constexpr (WARPS == 2 && C <= 512 && LF_NEVER_PRE_AMPERE) LF_TRAP
  constexpr int N = 16, R = 16 * WARPS, KS = C / 16, K = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem; half* Ws = Xs + R * C;
  auto swX = [](int r, int c) { return r * C + (c ^ ((r & 7) << 3)); };
  auto swW = [](int k, int c0) { return k * 16 + (c0 ^ ((k & 4) << 1)); };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  {
    const int k0 = (int)threadIdx.x >> 1, c0 = ((int)threadIdx.x & 1) << 3;
#pragma unroll
    for (int it = 0; it < (C * (N / 8)) / (WARPS * 32); ++it) {
      int k = k0 + it * (WARPS * 16);
      cpAsync16(Ws + swW(k, c0), Wp + (size_t)k * N + c0, true);
    }
  }
  cpCommit();
  constexpr int B = C >= 384 ? 4 : 8;
  // C >= 256: 8/16-byte vectorised global loads (uint4 at C 256/512, uint2 at C 384, float4 when PT is float),
  // swizzled shared stores (swX only touches bits 3..5 of c, so 4/8-half chunks stay contiguous) and global norm
  // stores, with MINB 3 at C 384 and 2 at C 512 (5CAJ: protenix2 35.4 -> 31.3 ms, opendde 25.4 -> 22.2 ms,
  // intellifold2 68.1 -> 61.3 ms)
  if constexpr (C >= 256 && (K % 4 == 0)) {
    constexpr int VEC = (!std::is_same_v<PT, float> && K % 8 == 0) ? 8 : 4, KK = K / VEC;
    using InVT = std::conditional_t<std::is_same_v<PT, float>, float4, std::conditional_t<VEC == 8, uint4, uint2>>;
    using OutVT = std::conditional_t<VEC == 8, uint4, uint2>;
    float sc[K], of[K];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      int ch = (lane + 32 * kk) * VEC;
#pragma unroll
      for (int e = 0; e < VEC / 4; ++e) {
        *reinterpret_cast<float4*>(sc + kk * VEC + 4 * e) = __ldg(reinterpret_cast<const float4*>(scale + ch + 4 * e));
        *reinterpret_cast<float4*>(of + kk * VEC + 4 * e) = __ldg(reinterpret_cast<const float4*>(offset + ch + 4 * e));
      }
    }
    const bool full = row0 + R <= rows;
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      InVT w[B][KK];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
        bool live = full || row < rows;
        const PT* xp = reinterpret_cast<const PT*>(x) + (live ? row * C : 0);
#pragma unroll
        for (int kk = 0; kk < KK; ++kk)
          w[b][kk] = live ? *reinterpret_cast<const InVT*>(xp + (lane + 32 * kk) * VEC) : InVT{};
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        bool live = full || row < rows;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float v[K], s = 0.f, ss = 0.f;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          if constexpr (std::is_same_v<PT, float>) {
            v[kk * 4 + 0] = w[b][kk].x; v[kk * 4 + 1] = w[b][kk].y;
            v[kk * 4 + 2] = w[b][kk].z; v[kk * 4 + 3] = w[b][kk].w;
            s += w[b][kk].x + w[b][kk].y + w[b][kk].z + w[b][kk].w;
            ss += w[b][kk].x * w[b][kk].x + w[b][kk].y * w[b][kk].y + w[b][kk].z * w[b][kk].z + w[b][kk].w * w[b][kk].w;
          } else {
            const PT* h = reinterpret_cast<const PT*>(&w[b][kk]);
#pragma unroll
            for (int e = 0; e < VEC / 2; ++e) {
              float2 f = ld2f(h + 2 * e);
              v[kk * VEC + 2 * e] = f.x; v[kk * VEC + 2 * e + 1] = f.y;
              s += f.x + f.y; ss += f.x * f.x + f.y * f.y;
            }
          }
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          int ch = (lane + 32 * kk) * VEC;
          OutVT o4 = OutVT{};
          if (live) {
            half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
            for (int e = 0; e < VEC / 2; ++e) {
              int idx = kk * VEC + 2 * e;
              oh[e] = __floats2half2_rn((v[idx] - mean) * inv * sc[idx] + of[idx],
                                        (v[idx + 1] - mean) * inv * sc[idx + 1] + of[idx + 1]);
            }
          }
          *reinterpret_cast<OutVT*>(Xs + swX(r, ch)) = o4;
          if (norm && live) *reinterpret_cast<OutVT*>(norm + wrow * C + ch) = o4;
        }
      }
    }
  } else {
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { sc[k] = __ldg(scale + lane + 32 * k); of[k] = __ldg(offset + lane + 32 * k); }
  if (row0 + R <= rows) {
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      float v[B][K];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
#pragma unroll
        for (int k = 0; k < K; ++k) v[b][k] = pairLd<PT>(x, row * C + lane + 32 * k);
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float s = 0, ss = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) { s += v[b][k]; ss += v[b][k] * v[b][k]; }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        half hv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) hv[k] = __float2half((v[b][k] - mean) * inv * sc[k] + of[k]);
#pragma unroll
        for (int k = 0; k < K; ++k) Xs[swX(r, lane + 32 * k)] = hv[k];
        if (norm) {
#pragma unroll
          for (int k = 0; k < K; ++k) norm[wrow * C + lane + 32 * k] = hv[k];
        }
      }
    }
  } else {
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      float v[B][K];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
#pragma unroll
        for (int k = 0; k < K; ++k) v[b][k] = row < rows ? pairLd<PT>(x, row * C + lane + 32 * k) : 0.f;
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float s = 0, ss = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) { s += v[b][k]; ss += v[b][k] * v[b][k]; }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        half hv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) hv[k] = row < rows ? __float2half((v[b][k] - mean) * inv * sc[k] + of[k]) : __float2half(0.f);
#pragma unroll
        for (int k = 0; k < K; ++k) Xs[swX(r, lane + 32 * k)] = hv[k];
        if (norm && row < rows) {
#pragma unroll
          for (int k = 0; k < K; ++k) norm[wrow * C + lane + 32 * k] = hv[k];
        }
      }
    }
  }
  }
  cpWait<0>();
  __syncthreads();
  float acc[N / 8][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t xa[2][4], f[2][4];
  ldsm4(xa[0], Xs + swX(warp * 16 + (lane & 15), cl));
  ldsm4t(f[0], Ws + swW(kl, cl));
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int cur = ks & 1;
    if (ks + 1 < KS) {
      ldsm4(xa[cur ^ 1], Xs + swX(warp * 16 + (lane & 15), (ks + 1) * 16 + cl));
      ldsm4t(f[cur ^ 1], Ws + swW((ks + 1) * 16 + kl, cl));
    }
    mma16816(acc[0], xa[cur], f[cur][0], f[cur][1]); mma16816(acc[1], xa[cur], f[cur][2], f[cur][3]);
  }
  __syncthreads();
  constexpr int LDO = R + 4;
  float* Os = (float*)Xs;
  int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int h = nt * 8 + tig * 2;
    Os[h * LDO + r0] = acc[nt][0]; Os[h * LDO + r1] = acc[nt][2];
    Os[(h + 1) * LDO + r0] = acc[nt][1]; Os[(h + 1) * LDO + r1] = acc[nt][3];
  }
  __syncthreads();
  if (biasOut) {
    const unsigned nu = (unsigned)biasN;
    for (int h = warp; h < heads; h += WARPS) {
#pragma unroll
      for (int r = lane; r < R; r += 32) {
        const size_t row = row0 + r;
        if (row < rows) {
          const unsigned ru = (unsigned)row, i = ru / nu, j = ru - i * nu;
          const unsigned bi = biasSwap ? j : i, bj = biasSwap ? i : j;
          half* dstRow = biasOut + ((size_t)h * nu + bi) * biasStride;
          dstRow[bj] = __float2half(biasScale * Os[h * LDO + r]);
          if (biasStride > biasN && bj + 1 == nu) {
            for (int pj = biasN; pj < biasStride; ++pj) dstRow[pj] = __float2half(0.f);
          }
        }
      }
    }
  } else {
    for (int h = warp; h < heads; h += WARPS) {
#pragma unroll
      for (int r = lane; r < R; r += 32)
        if (row0 + r < rows)
#if LF_STRUCTURAL_FAST
          out[(size_t)h * rows + row0 + r] = extraBias ? Os[h * LDO + r] + extraBias[row0 + r] : Os[h * LDO + r];
#else
          out[(size_t)h * rows + row0 + r] = Os[h * LDO + r];
#endif
    }
  }
}
#else
;
#endif
template <int C> constexpr size_t lnNormHeadsSmem(int warps) { return (size_t)16 * warps * C * 2 + (size_t)C * 16 * 2; }
// norm + head-major raw bias for C 64/256/384/512 (false: not this width, or the device's shared memory); ntr > 0: the
// norm written transposed over an ntr x ntr grid (the column direction's rows, which a gather pass otherwise makes)
#ifndef LF_LNH_MOL1
#define LF_LNH_MOL1 1   // (Mol-1's 320 and 448: the pair-logits LN + head projection fused, as at 384/512; 0 = layerNormK + GEMM + layout)
#endif
LF_ONCE_P bool lnNormHeads(const float* pair, half* norm, float* raw, size_t rows, int C, int heads,
                        const std::string& scaleName, const std::string& offsetName, const std::string& projName, int ntr = 0,
                        half* biasOut = nullptr, int biasN = 0, int biasStride = 0, bool biasSwap = false, float biasScale = 1.f
#if LF_STRUCTURAL_FAST
                        , const float* extraBias = nullptr
#endif
                        )
#if LF_BODY_P
{
  if (heads > 16) return false;
  const bool wideOk = (C == 256 || C == 384 || C == 512 || (LF_LNH_MOL1 && (C == 320 || C == 448)));
  if (!norm && !biasOut && raw && wideOk && lnh90::canRunWide(PAIR16, C, pair, rows, heads)) {
    std::string wb = heads == 16 ? projName
                                 : concatColumns(projName + "~pad16", C, {{projName, heads, false}, {"", 16 - heads, false}});
#if LF_STRUCTURAL_FAST
    if (lnh90::runWide(PAIR16, C, pair, W(scaleName), W(offsetName), Wh(wb), raw, rows, heads, extraBias)) return true;
#else
    if (lnh90::runWide(PAIR16, C, pair, W(scaleName), W(offsetName), Wh(wb), raw, rows, heads)) return true;
#endif
  }
  auto runW = [&](auto width, auto warpsTag) -> bool {
    constexpr int CC = decltype(width)::value, WARPS = decltype(warpsTag)::value, R = 16 * WARPS;   // (8 warps: no faster; 2 warps: 48 KB at C 512 on T4)
    constexpr size_t smem = lnNormHeadsSmem<CC>(WARPS);
    if (!fitsSmem(smem)) return false;
    std::string wb = heads == 16 ? projName
                                 : concatColumns(projName + "~pad16", CC, {{projName, heads, false}, {"", 16 - heads, false}});
    WITH_PAIR_T(
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr((lnNormHeadsK<CC, WARPS, PT>), (int)smem); attr = true; }
      lnNormHeadsK<CC, WARPS, PT><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
        pair, W(scaleName), W(offsetName), Wh(wb), norm, raw, rows, heads, ntr, biasOut, biasN, biasStride, biasSwap, biasScale
#if LF_STRUCTURAL_FAST
        , extraBias
#endif
        ));
    return true;
  };
  auto run = [&](auto width) -> bool {
    return runW(width, std::integral_constant<int, 4>{}) || runW(width, std::integral_constant<int, 2>{});
  };
  switch (C) {
    case 64: return run(std::integral_constant<int, 64>{});
    case 128: return run(std::integral_constant<int, 128>{});
    case 256: return run(std::integral_constant<int, 256>{});
#if LF_LNH_MOL1
    case 320: return run(std::integral_constant<int, 320>{});
    case 448: return run(std::integral_constant<int, 448>{});
#endif
    case 384: return run(std::integral_constant<int, 384>{});
    case 512: return run(std::integral_constant<int, 512>{});
    default: return false;
  }
}
#else
;
#endif
inline bool lnNormHeads(const float* pair, half* norm, float* raw, size_t rows, int C, int heads, const std::string& pre,
                        int ntr = 0, half* biasOut = nullptr, int biasN = 0, int biasStride = 0, bool biasSwap = false, float biasScale = 1.f) {
  return lnNormHeads(pair, norm, raw, rows, C, heads, pre + ".actNormScale", pre + ".actNormOffset", pre + ".pairBiasProjection", ntr,
                     biasOut, biasN, biasStride, biasSwap, biasScale);
}
// the pair's row `row` (of C channels) as a float* base in whichever storage PAIR16 says it has
// Grid attention over the pair, rows (tr = false) or columns (tr = true), residual added.
// Parallel Chai-1 gridRow + gridCol output GEMM merge (K=2*Wd single GEMM into dst, halving dst DRAM traffic).
__global__ void packJoinW2e4K(const half* __restrict__ w1, const half* __restrict__ w2, uint8_t* __restrict__ out,
                              float s1, float s2, int Wd, int C)
#if LF_OWN(0)
{
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)C * (2 * Wd);
  if (e >= tot) return;
  const int c = (int)(e / (2 * Wd)), k = (int)(e % (2 * Wd));
  const float v = (k < Wd) ? (__half2float(w1[(size_t)k * C + c]) * s1) : (__half2float(w2[(size_t)(k - Wd) * C + c]) * s2);
  const __nv_fp8_e4m3 q(v);
  out[e] = *reinterpret_cast<const uint8_t*>(&q);
}
#else
;
#endif
#include "grid80.cuh"
#include "grid16_80.cuh"
#if LF_TRIATTN_CROSSQK_S2
#include "crossqk_s2.cuh"
#endif
#include "gridout80.cuh"
#include "grid128_80.cuh"
struct GridJoinState {
  bool want = false, done8 = false, done16 = false;
  uint8_t* g8 = nullptr;
  __nv_bfloat16* g16 = nullptr;
  size_t colOff = 0;
  float sc8 = 4.f;
  size_t rows = 0;      // the rows a chunk the first half settled on; the second takes the same
};
inline LF_TLS GridJoinState GRID_JOIN;

#ifndef LF_GRID90_STREAM_WHOLE_MODELS
// 0 off. 1 Mol-1 and 2 OpenDDE are the original experiment bits.
// 4 selects only the dense Mol-1 stream at width 320 (#2345).
#define LF_GRID90_STREAM_WHOLE_MODELS 0
#endif
#if LF_GRID90_STREAM_WHOLE_MODELS
inline LF_TLS bool GRID90_STREAM_WHOLE_MODEL = false;
#endif

#ifndef LF_BIAS_STRIDE32_SM89
#define LF_BIAS_STRIDE32_SM89 1
#endif
#if LF_BIAS_STRIDE32_SM89 < 0 || LF_BIAS_STRIDE32_SM89 > 1
#error "LF_BIAS_STRIDE32_SM89 must be 0 or 1"
#endif
inline int gridBiasStride(int n) {
  static const int env = 0;
  static const bool hop = hopperKernels();
  int a = (env == 8 || env == 16 || env == 32 || env == 64) ? env
        : (!hop || n > 1400) ? 8 : (n % 64 >= 1 && n % 64 <= 16) ? 16 : 64;
#if LF_BIAS_STRIDE32_SM89
  if (!env && ccOf() == 89 && n <= 4096 && a < 32) a = 32;
#endif
  return (n + a - 1) / a * a;
}

#ifndef LF_GRID_EVEN_CHUNKS
#define LF_GRID_EVEN_CHUNKS 1
#endif
#ifndef LF_GRID_TAIL16_SM80
#define LF_GRID_TAIL16_SM80 0
#endif

#ifndef LF_GRID_CHAIN_F8
#define LF_GRID_CHAIN_F8 1
#endif
// FP8 grid attention's rows in one chunk (they split from 725 tokens): from where it wins. OpenBind-0's trunk, the same bytes: an
// RTX 5090 at every such length (Azuromalachite, #135); a B200 level at 730, then -2.1% at 800, -3.6% at 1,000, -5.7% at 1,400; an
// L40S and an RTX PRO 6000 +0.9% at 730, +0.7% at 800, -1.3% at 1,000, -2% at 1,200 and 1,400 (on sm_120 with >170 SMs in plain
// --fp8, chaining from 725 also unlocks LF_GRID_LINES_HI_SM12 / f8l128::launchLines which requires whole=true; --approx keeps 900);
// an Ada card of 60 SMs -0.8% at 800 already, about -0.15% at 730 and -0.13% at 760 (QWEN3, order effect taken out)
#ifndef LF_GRID_CHAIN_F8_SM89
#define LF_GRID_CHAIN_F8_SM89 0
#endif
#ifndef LF_GRID_CHAIN_F8_HI_SM12
#define LF_GRID_CHAIN_F8_HI_SM12 1
#endif
// Keep the existing whole-grid request through 2,048 when the extension is off.
// Above it, ask only on sm_120. An active strip already owns its workspace.
#ifndef LF_GRID_CHAIN_F8_LONG_SM12
#define LF_GRID_CHAIN_F8_LONG_SM12 1
#endif
#if LF_GRID_CHAIN_F8_LONG_SM12 != 0 && LF_GRID_CHAIN_F8_LONG_SM12 != 1
#error "LF_GRID_CHAIN_F8_LONG_SM12 must be 0 or 1"
#endif
#ifndef LF_GRID_LINES_CHUNK_SM12
#define LF_GRID_LINES_CHUNK_SM12 1  // Allow the high-SM sm_120 LINES layout on single-device chunks (more than 2,048 tokens).
#endif
#if LF_GRID_LINES_CHUNK_SM12 != 0 && LF_GRID_LINES_CHUNK_SM12 != 1
#error "LF_GRID_LINES_CHUNK_SM12 must be 0 or 1"
#endif
#ifndef LF_GRID_LINES_COMPACT_SM12
#define LF_GRID_LINES_COMPACT_SM12 1  // 1: cards with 170 SMs and more (checked on 188). 2: smaller ones and the GB10 too, not run there yet.
#endif
#if LF_GRID_LINES_COMPACT_SM12 < 0 || LF_GRID_LINES_COMPACT_SM12 > 2
#error "LF_GRID_LINES_COMPACT_SM12 must be 0, 1 or 2"
#endif
#ifndef LF_GRID_LEAN_ALIGNED
#define LF_GRID_LEAN_ALIGNED 0
#endif
#ifndef LF_GRID_LEAN_PAD_SM89
#define LF_GRID_LEAN_PAD_SM89 0
#endif
#ifndef LF_GRID_REUSE_TG8_SM89
#define LF_GRID_REUSE_TG8_SM89 0
#endif
#ifndef LF_GATHER128_PAGE_SM89
#define LF_GATHER128_PAGE_SM89 0
#endif
#if LF_GRID_QG_PACK
inline bool adaGridPackOn() { return ccOf() == 89 && fp8Attn(); }
#endif
inline bool gridChainF8(int n, bool allowArmedGout = false) {
  if (!LF_GRID_CHAIN_F8 || !fp8Tensor()) return false;
  static LF_TLS int devCached = -1, from = INT_MAX, hiSm12Lines = 0;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (dev != devCached) {
    if (capturingNow()) return false;
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const int cc = ccOf();
    from = ccMajor() == 10 ? 760 : (cc == 120 && sms <= 170) ? 0 : (cc == 89 && sms == 128) ? LF_GRID_CHAIN_F8_SM89 : (cc == 89 && sms <= 70) ? 725 : 900;
#if LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16
    hiSm12Lines = (LF_GRID_CHAIN_F8_HI_SM12 && cc == 120 && sms > 170 && gridQ8Built() && !tc5a::ready()) ? 1 : 0;
#else
    hiSm12Lines = 0;
#endif
    devCached = dev;
  }
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  // GB10 and >170-SM sm_120 (--approx) normally start whole-grid requests at 900.
  // An armed GOUT needs the earlier request once the default row budget splits at 725.
  // As in canArm, the configurable SM120 minimum does not apply to GB10.
  if (allowArmedGout && n >= 725 &&
      ((ccOf() == 120 && n >= LF_GOUT_GIN8H_SM12_MIN && gemm16Sms() >= LF_GOUT_GIN8H_SM12_SMS) ||
       (LF_GOUT_GIN8H_SM121 && ccOf() == 121))) return true;
#else
  (void)allowArmedGout;
#endif
  const int thr = (hiSm12Lines && !gridFp8Approx(128, n)) ? 725 : from;
  return n >= thr;
}
#include "triattn_ada.h"
#include "triattn_ada_f32.h"
#if (LF_TRIATTN_ADA || LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16) && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "triattn_ada_host.cuh"
#endif
#include "gridin_wide_ada.h"
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "gridin_wide_ada_host.cuh"
#endif
__global__ void wideVCorrK(const half* __restrict__ Wq, const float* __restrict__ beta,
                           float* __restrict__ outV, float* __restrict__ outV16, int C, int Wd)
#if LF_OWN(0)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= Wd) return;
  // fp8TriHopper() keeps the full half weights. Adjacent lanes read adjacent V
  // columns directly, without retaining a transposed copy of all four projections.
  const half* v = Wq + 2 * Wd + j;
  float acc = 0.f;
  for (int k = 0; k < C; ++k) acc = fmaf(beta[k], __half2float(v[(size_t)k * 4 * Wd]), acc);
  outV[j] = acc;
  outV16[j] = acc * 0.0625f;
}
#else
;
#endif
static inline std::pair<const float*, const float*> wideVCorr(const half* Wq, const float* beta, int C, int Wd) {
  struct Entry { float* v = nullptr; bool eager = false; };
  static LF_TLS std::map<std::tuple<const half*, const float*, int, int>, Entry> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] {
    for (auto& kv : cache) if (kv.second.v) CK(lfFree(kv.second.v));
    cache.clear();
  }), true);
  (void)hook;
  auto& entry = cache[std::make_tuple(Wq, beta, C, Wd)];
  if (!entry.v) CK(keptMalloc(&entry.v, (size_t)2 * Wd * sizeof(float)));
  if (!entry.eager) {
    // A capture may be discarded before launch. Keep the fill on the reader's
    // stream, and reuse it across captures only after an eager enqueue.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    wideVCorrK<<<(unsigned)((Wd + 63) / 64), 64, 0, STREAM>>>(Wq, beta, entry.v, entry.v + Wd, C, Wd);
    CK(cudaGetLastError());
    entry.eager = cap == cudaStreamCaptureStatusNone;
  }
  return {entry.v, entry.v + Wd};
}
#if LF_VSMOOTH_WIDE_PLUS
__global__ void wideVsmoothPlusK(const half* __restrict__ Wq, const half* __restrict__ Wo,
                                 const float* __restrict__ gamma, half* __restrict__ outWq,
                                 half* __restrict__ outWo, int C, int Wd)
#if LF_OWN(0)
{
  __shared__ float sVrms[512], sRo[512], sLamV[512], sLamQK[512];
  __shared__ float sMo, sTauV;
  const int c = threadIdx.x;
  if (c < Wd) {
    float qs = 0.f, ks = 0.f, vs = 0.f, ro = 0.f;
    for (int k = 0; k < C; ++k) {
      const float gk = gamma ? gamma[k] : 1.f;
      const size_t base = (size_t)k * 4 * Wd + c;
      const float qv = gk * __half2float(Wq[base]);
      const float kv = gk * __half2float(Wq[base + Wd]);
      const float vv = gk * __half2float(Wq[base + 2 * Wd]);
      qs = fmaf(qv, qv, qs);
      ks = fmaf(kv, kv, ks);
      vs = fmaf(vv, vv, vs);
    }
    for (int j = 0; j < C; ++j) {
      ro = fmaxf(ro, fabsf(__half2float(Wo[(size_t)c * C + j])));
    }
    sVrms[c] = sqrtf(vs);
    sRo[c] = ro;
    float lqk = 1.f;
    const float qr = sqrtf(qs), kr = sqrtf(ks);
    if (qr > 1e-8f && kr > 1e-8f) lqk = fminf(4.f, fmaxf(0.25f, sqrtf(qr / kr)));
    sLamQK[c] = lqk;
  }
  __syncthreads();
  if (c == 0) {
    float mo = 0.f, lsum = 0.f;
    int cnt = 0;
    for (int i = 0; i < Wd; ++i) {
      mo = fmaxf(mo, sRo[i]);
      if (sVrms[i] > 1e-8f) { lsum += logf(sVrms[i]); ++cnt; }
    }
    sMo = mo;
    sTauV = cnt > 0 ? expf(lsum / (float)cnt) : 1.f;
  }
  __syncthreads();
  if (c < Wd) {
    float lv = 1.f;
    if (sTauV > 1e-8f && sVrms[c] > 1e-8f) {
      const float hi = sRo[c] > 1e-8f ? (sMo / sRo[c]) : 4.f;
      lv = fminf(hi, fmaxf(fminf(0.25f, hi), sVrms[c] / sTauV));
    }
    sLamV[c] = lv;
    for (int j = 0; j < C; ++j) {
      outWo[(size_t)c * C + j] = __float2half(lv * __half2float(Wo[(size_t)c * C + j]));
    }
    const float invLv = 1.f / lv;
    const float lqk = sLamQK[c];
    const float invLqk = 1.f / lqk;
    const int d = c & 31;
    const float sgn = ((0x69969669u >> d) & 1u) ? 1.f : -1.f;
    constexpr float invSqrt32 = 0.17677669529663688f;
    for (int k = 0; k < C; ++k) {
      const size_t base = (size_t)k * 4 * Wd + c;
      float q = sgn * (__half2float(Wq[base]) * invLqk);
      float kv = sgn * (__half2float(Wq[base + Wd]) * lqk);
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float qp = __shfl_xor_sync(0xffffffffu, q, off);
        const float kp = __shfl_xor_sync(0xffffffffu, kv, off);
        q = (d & off) ? (qp - q) : (q + qp);
        kv = (d & off) ? (kp - kv) : (kv + kp);
      }
      outWq[base] = __float2half(q * invSqrt32);
      outWq[base + Wd] = __float2half(kv * invSqrt32);
      outWq[base + 2 * Wd] = __float2half(__half2float(Wq[base + 2 * Wd]) * invLv);
      outWq[base + 3 * Wd] = Wq[base + 3 * Wd];
    }
  }
}
#else
;
#endif
static inline std::pair<const half*, const half*> wideVsmoothPlusWeights(
    const half* Wq, const half* Wo, const float* gamma, int C, int Wd) {
  if (Wd > 512 || (Wd & 31) != 0) return {Wq, Wo};
  struct Entry { half* buf = nullptr; bool eager = false; };
  static LF_TLS std::map<std::tuple<const half*, const half*, const float*, int, int>, Entry> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] {
    for (auto& kv : cache) if (kv.second.buf) CK(lfFree(kv.second.buf));
    cache.clear();
  }), true);
  (void)hook;
  auto& entry = cache[std::make_tuple(Wq, Wo, gamma, C, Wd)];
  const size_t wqN = (size_t)C * 4 * Wd;
  const size_t woN = (size_t)Wd * C;
  if (!entry.buf) CK(keptMalloc(&entry.buf, (wqN + woN) * sizeof(half)));
  if (!entry.eager) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    wideVsmoothPlusK<<<1, 512, 0, STREAM>>>(Wq, Wo, gamma, entry.buf, entry.buf + wqN, C, Wd);
    CK(cudaGetLastError());
    entry.eager = cap == cudaStreamCaptureStatusNone;
  }
  return {entry.buf, entry.buf + wqN};
}
#endif
#if LF_VSMOOTH_SM100
__global__ void wideVCorrSm100K(const half* __restrict__ Wq, const float* __restrict__ beta,
                                float* __restrict__ outV, int C, int Wd)
#if LF_OWN(0)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= Wd) return;
  const half* v = Wq + 2 * Wd + j;
  float acc = 0.f;
  for (int k = 0; k < C; ++k) acc = fmaf(beta[k], __half2float(v[(size_t)k * 4 * Wd]), acc);
  outV[j] = lfVsmoothSm100Clamp(acc);
}
#else
;
#endif
static inline const float* wideVCorrSm100(const half* Wq, const float* beta, int C, int Wd) {
  struct Entry { float* v = nullptr; bool eager = false; };
  static LF_TLS std::map<std::tuple<const half*, const float*, int, int>, Entry> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] {
    for (auto& kv : cache) if (kv.second.v) CK(lfFree(kv.second.v));
    cache.clear();
  }), true);
  (void)hook;
  auto& entry = cache[std::make_tuple(Wq, beta, C, Wd)];
  if (!entry.v) CK(keptMalloc(&entry.v, (size_t)Wd * sizeof(float)));
  if (!entry.eager) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    wideVCorrSm100K<<<(unsigned)((Wd + 63) / 64), 64, 0, STREAM>>>(Wq, beta, entry.v, C, Wd);
    CK(cudaGetLastError());
    entry.eager = cap == cudaStreamCaptureStatusNone;
  }
  return entry.v;
}
#endif
#ifndef LF_GRID_REUSE_TG80
#define LF_GRID_REUSE_TG80 1
#endif

#if LF_GOUTW_GIN90 && LF_GOUTW90 && LF_GINW3 && defined(LF_AF3_MAIN_TU) && !LF_GIN_MOMENTS_DEBUG && !LF_PAIR_FP16 && !LF_E8_SAT
#define LF_PAIR_ROW90 1
// Stack-local handoff across just these two gridAttention calls. A different
// column chunking decision must finish the row projection before reading pair.
struct PairRow90 {
  ginw90::RowInput source{};
  goutw90::Params fallback{};
  int sms = 0;
#if LF_GOUT16_GIN_WIDE
  ginw90::RowInput16 row16{};
  std::string row16OutW;
  size_t row16Prs = 0;
  int row16Wd = 0;
#endif
  void finish(float* pair, int C) {
#if LF_GOUT16_GIN_WIDE
    if (row16.g16) {
      linear<__nv_bfloat16, __nv_bfloat16>(row16.g16, row16.pairDst, row16Prs, row16Wd, C, row16OutW, false, 1.f);
      row16 = {};
    }
#endif
    if (!source.x) return;
    const size_t rows = (size_t)fallback.n * fallback.n;
    if (ginmoments::at(C)) fallback.stats = scratch<float2>("gout.moments", rows);
    if (!goutw90::tu_launchGoutwE8(fallback, C, C, sms, STREAM))
      fp8GemmTN(C, (int)rows, C, source.alpha, source.w, C, 0, source.x, C, 0,
                pairRow(pair, 0, C), C, 0, 1, CUDA_R_16BF, 1.f);
    source = {};
  }
};
#else
#define LF_PAIR_ROW90 0
#endif

#if LF_GOUTW_LN90 && LF_GOUTW90 && LF_GINW3 && LF_GOUTW_KTAIL && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && !LF_E8_SAT && !LF_GIN_MOMENTS_DEBUG && !LF_GIN_MOMENTS_BOTH && !LF_GLU90_FUSED8
#define LF_PAIR_COL_LN90 1
inline bool projectColumn90(const std::string& block, const goutw90::Params& gp, int sms, int C, size_t rows,
                            uint8_t* x8, const uint8_t* weight, __nv_bfloat16* dst, uint8_t* gated8) {
  glu90::ColumnWeights args{};
  if (!gated8 || ((uintptr_t)gated8 & 15) ||
      !glu90::columnWeights(block + ".pairTransition", x8, weight, dst, rows, C, args)) return false;
  // The full grid owns (rows + 128) * 4 * C half elements for Q/K/V/G.
  // Attention has consumed these. Keep its slot for the gated activation
  // and reuse the gathered slot for X8 without changing scratch families.
  const int I = args.I;
  if (I > 8 * C) return false;
  ginw90::Params p{};
  p.rows = rows; p.rowX = gp.mx; p.rowW = gp.mw; p.rowAlpha = gp.alpha;
  p.gamma = args.gamma; p.beta = args.beta;
  // gp.mp is split at every n. The in-place X8 writer and pair store
  // must agree on flat 64-row tiles, including for n % 64 != 0.
  p.tm_o = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {(uint64_t)C, rows, 1},
                      {(uint64_t)C * 2, rows * C * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
#if LF_GINW90_COL_WRES
  if (C == 320) {
    p.colWres = ginw90::getColWres320(weight);
    if (p.colWres) {
      p.rowX64 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, {(uint64_t)C, rows, 1},
                            {(uint64_t)C, rows * C}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_64B);
    }
  }
#endif
  const unsigned grid = (unsigned)std::min<size_t>(sms, (rows + 127) / 128);
  ginw90::launchE4_ColumnTU(C, grid, p, STREAM);
  // Use transition()'s chunk boundaries and scaling, including the remainder.
  const size_t rowsPer = std::max<size_t>(glu90::BM, ((size_t)1 << 29) / I / glu90::BM * glu90::BM);
  for (size_t at = 0; at < rows; at += rowsPer)
    glu90::upDownPrepared8(dst + at * C, std::min(rowsPer, rows - at), C, I, args.weights, (C == 384) ? 0.25f : 2.f, x8 + at * C, gated8);
  return true;
}
#else
#define LF_PAIR_COL_LN90 0
#endif

#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
// Each row loop owns its bias summaries. Its first WIDE launch initializes them,
// which also records the initialization in a captured graph. Shared slots may
// be overwritten by an unrelated scratch request between chunks.
struct GridWideBias {
  sparsegrid80::WideBiasReuse reuse;
  size_t nextRow = 0;

  template<class OT>
  bool launch(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads,
              size_t step, size_t r0, size_t rows, float scale, bool trOut) {
    if (r0 != nextRow) reuse = {};
    const size_t capacity = reuse.layoutRows(rows);
    char* meta = scratch<char>("grid.sp.meta", sparsegrid80::metaBytesWide(n, capacity, heads));
    if (LF_SPARSE_GRID80_WIDE_REUSE_BIAS && step < (size_t)n &&
        (SCRATCH_NS || !SHARED_SLOT.count("grid.sp.meta"))) reuse.retain(meta, capacity);
    else reuse = {};
    reuse.ready = sparsegrid80::launchWide<OT>(qkvg, bias, stride, out, n, heads, rows, scale, trOut,
                                               meta, fl90::pvOvfDev(), STREAM, &reuse);
    nextRow = r0 + rows;
    return reuse.ready;
  }
#if LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
  template<class OT>
  bool launchSafe(const half* qkvg, const half* bias, int stride, OT* out, int n, int heads,
                  size_t step, size_t r0, size_t rows, float scale, bool trOut,
                  int nkKeep, const sg80_wide_safe::ChainFloorSpec& floor) {
    if (r0 != nextRow) reuse = {};
    const size_t capacity = reuse.layoutRows(rows);
    char* meta = scratch<char>("grid.sp.meta", sparsegrid80::metaBytesWideSafe(n, capacity, heads, nkKeep));
    if (LF_SPARSE_GRID80_WIDE_REUSE_BIAS && step < (size_t)n &&
        (SCRATCH_NS || !SHARED_SLOT.count("grid.sp.meta"))) reuse.retain(meta, capacity);
    else reuse = {};
    reuse.ready = sparsegrid80::launchWideSafe<OT>(qkvg, bias, stride, out, n, heads, rows, scale, trOut,
                                                   nkKeep, floor, meta, fl90::pvOvfDev(), STREAM, &reuse);
    nextRow = r0 + rows;
    return reuse.ready;
  }
#endif
};
#endif

#if LF_MPFA12_SM12 && LF_MXFP8_GRID_SM12 && LF_MXFP8_GRID_BIAS_SM12 && defined(LF_AF3_MAIN_TU)
inline bool mpfaGridStaticEligible(const std::string& gPre, const float* pair,
                                   int n, int C, int Wd, int heads, int D, int stride) {
  return LF_GRID_DIRECT && PAIR16 && fp8Tensor() && approxAllowed(2) && lfmath::allowApprox() &&
         mpfa12::MODEL_ON && !mpfa12::IN_CONF_HEAD && !mx8g12::isConfPrefix(gPre) &&
         !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
         ccOf() == 120 && C == 512 && Wd == 512 && heads == 8 && D == 64 &&
         !M.flag("trunk.dialect.bf16TriAttBias") && !hasW(gPre + ".outputProjectionBias") &&
         hasW(gPre + ".pairBiasProjection") && lenW(gPre + ".pairBiasProjection") == (size_t)C * (size_t)heads &&
         MASK_ALL_ONES && !FLASH_QHI && !mg::splitting(pair) && !GRID_JOIN.want && !RESIDUAL_UNTRANSPOSED &&
         n > 0 && n <= 4096 && (stride & 7) == 0 &&
         (size_t)n >= flashGrid2RDirectMinRows(n, heads, D) &&
         mpfa12::ready(STREAM) && mpfa12::producerReady(STREAM);
}
#endif

#ifndef LF_MOL1_NARROW_GRAPH_SM80
#define LF_MOL1_NARROW_GRAPH_SM80 0   // (until it is tested on an A100)
#endif
#if LF_MOL1_NARROW_GRAPH_SM80 != 0 && LF_MOL1_NARROW_GRAPH_SM80 != 1
#error "LF_MOL1_NARROW_GRAPH_SM80 must be 0 or 1"
#endif
#if LF_MOL1_NARROW_GRAPH_SM80 && defined(LF_AF3_MAIN_TU)
// A narrow graph covers a fixed set of blocks on one input. Each attention direction
// has its own prefix. Keep the eager chunk size, not the capacity of a shared slot
// that another family may grow between warm-up and capture.
using NarrowGridRows80 = std::map<std::string, size_t>;
inline LF_TLS NarrowGridRows80* NARROW_GRID_ROWS80 = nullptr;
#endif

template <class T>
void gridAttention(float* pair, const float* mask, int n, int C, int heads, int D,
                   const std::string& pre, bool tr, bool swapBias, bool haveTgQkvg = false
#if LF_PAIR_ROW90
                   , PairRow90* bridge = nullptr
#endif
#if (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
                   , glu90::ColumnTransition* column = nullptr
#endif
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
                   , bool haveTgG8 = false
#endif
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
                   , bool allowMpfa = true
#endif
#if LF_GRID_STRIP12_HOST
                   , goutgin12::GridStripPlan* stripPlan = nullptr
#endif
                   )
#if LF_BODY_P
{
#if LF_FL_SP_PASSES && LF_FL_SP_SEER && defined(LF_AF3_MAIN_TU)
  // A later chunk must never borrow a bias summary from another grid.
#if LF_FL16_SEER_WIDE
  seer::metaDev16Wide().biasReady = false;
#endif
#if LF_FL64_SEER || LF_FL64_SEER8
  seer::metaDevD64().biasReady = false;
#endif
#endif
#if LF_SEER_SM89 && defined(LF_AF3_MAIN_TU)
  seer_sm89::clearFused();
  seer_sm89::clearBMax();
#endif
  // The moment handoff is exactly one row->column pair long. Both of the ways it could outlive
  // that pair are closed here (PLUMB, issue 5 #8114137399).
  //
  // 1. A PASS THAT NEVER RUNS must not leave the latch armed. isDeadGridAttention returns below
  //    without reaching any consumer, so a dead pass used to carry one block's verdict into the
  //    next: row A arms, column A is dead, row B is dead, and column B then normalises B's pair
  //    with A's moments. VERIFY cannot see it, because LF_GOUT_SKIP_ROW's skipped row still runs
  //    the row gin that clears. A row pass may always clear on entry -- it is the producer, and
  //    its own gin reads nothing -- and a column pass clears on the way out by whichever road it
  //    leaves, which is a no-op whenever its consumer already cleared.
  // 2. THE TWO PASSES MUST NORMALISE THE SAME TENSOR. Under trunk.cuh's parallelPairUpdates (and
  //    anywhere else RESIDUAL_INTO is set) the row pass adds into the block's running sum while
  //    the column pass reads the pair ENTERING the block, so the moments describe a plane the
  //    consumer never sees. Refusing on either side is enough; this refuses on both, since
  //    RESIDUAL_INTO is thread-local and need not agree between the two passes.
  if (!tr || RESIDUAL_INTO) { lf_stats::ARMED = false; lf_stats::ARMED_N = 0; }
  struct ArmGuard {
    bool on;
    ~ArmGuard() { if (on) { lf_stats::ARMED = false; lf_stats::ARMED_N = 0; } }
  } armGuard{tr};
#if LF_GIN_MOMENTS_DEBUG
  // The dead-pass road, on demand (KITE, issue 5 #8114649367). LF_GOUT_SKIP_ROW cannot reach
  // this shape: it injects inside tu_launchGoutwE8, AFTER this function has been entered, so its
  // skipped row still runs the row gin that clears the latch. This returns by the same road
  // isDeadGridAttention takes and from below ArmGuard, so the two guards are what is under test.
  //
  // LF_GRID_SKIP_PASS=k kills eligible-width calls k and k+1, once each. With the row pass at an
  // odd index the two cases are adjacent values of k:
  //   k odd  -> skip A row + A column: A never arms and nothing reads it.
  //             799 arms, 1598/1598 passes/whole, 287,640,000 VERIFY rows at n=600.
  //   k even -> skip A column + B row: A writes with no reader, B reads with no producer and
  //             must REFUSE. 799 arms, 1598/1598, 287,280,000 rows.
  // The second is the discriminating one: without either clear the stale plane is compared and
  // the count returns to 287,640,000.
  {
    static const int skipPass = getenv("LF_GRID_SKIP_PASS") ? atoi(getenv("LF_GRID_SKIP_PASS")) : 0;
    static int seen = 0;
    if (skipPass && ginmoments::at(C)) {
      ++seen;
      if (seen == skipPass || seen == skipPass + 1) return;
    }
  }
#endif
  if (isDeadGridAttention(pre)) {
#if LF_TOUTW90_GIN8
    toutw90::flushDeferGin8(STREAM);
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
    if (ginw90::DEFER_GIN16.done && ginw90::DEFER_GIN16.flush) ginw90::DEFER_GIN16.flush(STREAM);
#endif
    return;
  }
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
  flash_d16_sp::GridScope flashD16SpScope(
      D == 16 && std::is_same_v<T, half> && (MASK_ALL_ONES || !mask) &&
      !mg::splitting(pair) && !GRID_JOIN.want && flash_d16_sp::isEligibleBlock(pre.c_str()));
#endif
  size_t pairs = (size_t)n * n; int Wd = heads * D;
  if constexpr (std::is_same_v<T, half>) {
#if LF_TRIATTN128_SM12 && LF_TA128_FUSED && defined(LF_AF3_MAIN_TU)
    if (C == 128 && Wd == 128 && heads == 4 && D == 32 &&
        triattn128sm12::canTryFused(pre, n) &&
        !M.flag("trunk.dialect.bf16TriAttBias") && !GRID_JOIN.want && !hopperKernels() &&
        (MASK_ALL_ONES || !mask) && !mg::splitting(pair) && !shortPair(pairs, C) &&
        (!tr || !RESIDUAL_UNTRANSPOSED || into(pair) != pair) &&
#if LF_GRID_STRIP12_HOST
        !(stripPlan && stripPlan->active) &&
#endif
        !tout90::FUSE_GIN.done && !gout90::FUSE_GIN.done &&
        !pairfuse80::FUSE_GIN.done && !pairfuse80::FUSE_GOUT_GIN.done && !f8a::FUSE_GIN_G8.done &&
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        !goutgin12::FUSE.done &&
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        !goutgin8h12::FUSE.done &&
#endif
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        !toutgin8h12::FUSE.done &&
#endif
        hasW(pre + ".actNormScale") && lenW(pre + ".actNormScale") == (size_t)C &&
        hasW(pre + ".actNormOffset") && lenW(pre + ".actNormOffset") == (size_t)C &&
        (!hasW(pre + ".gatingQueryBias") || lenW(pre + ".gatingQueryBias") == (size_t)Wd) &&
        (!hasW(pre + ".outputProjectionBias") || lenW(pre + ".outputProjectionBias") == (size_t)C) &&
        lenW(pre + ".qProjection") == (size_t)C * (size_t)Wd &&
        lenW(pre + ".kProjection") == (size_t)C * (size_t)Wd &&
        lenW(pre + ".vProjection") == (size_t)C * (size_t)Wd &&
        lenW(pre + ".gatingQuery") == (size_t)C * (size_t)Wd &&
        lenW(pre + ".pairBiasProjection") == (size_t)C * (size_t)heads &&
        lenW(pre + ".outputProjection") == (size_t)Wd * (size_t)C) {
      const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
      const float* outBias  = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
      const bool outTr = tr && !RESIDUAL_UNTRANSPOSED;
      if (triattn128sm12::runFused(pre, pair, into(pair), W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                   Wh(pre + ".qProjection"), Wh(pre + ".kProjection"), Wh(pre + ".vProjection"),
                                   Wh(pre + ".gatingQuery"), gateBias, Wh(pre + ".pairBiasProjection"),
                                   Wh(pre + ".outputProjection"), outBias, n, tr, outTr, swapBias))
        return;
    }
#endif
    // three fused kernels (fusedtriangle.cuh): LN + the bias projection (head-major), then per
    // chunk LN + q/k/v/gate (reading the column direction's rows transposed in place, with gatingQueryBias
    // on the gate quarter), the flash kernel, and the output projection (with outputProjectionBias) added into
    // the pair (RoseTTAFold3 on 5CAJ: trunk 385.5 -> 295.2 ms warm / 428.4 -> 344.3 ms cold, -90.3 ms / -23.4%)
    if (C == 128 && Wd == 128 && heads <= 16 && gridFusedFits() && !RESIDUAL_UNTRANSPOSED && !M.flag("trunk.dialect.bf16TriAttBias")) {
      int stride = gridBiasStride(n);
      const bool fusedRowGin = !tr && tout90::FUSE_GIN.done;
      const bool fusedColGin = tr && gout90::FUSE_GIN.done;
      const bool fusedRowGin80 = !tr && pairfuse80::FUSE_GIN.done && pairfuse80::FUSE_GIN.n == n && pairfuse80::FUSE_GIN.stride == stride;
      const bool fusedColGin80 = tr && pairfuse80::FUSE_GOUT_GIN.done && pairfuse80::FUSE_GOUT_GIN.n == n && pairfuse80::FUSE_GOUT_GIN.stride == stride;
      const bool fusedRowGinG8 = !tr && f8a::FUSE_GIN_G8.done && f8a::FUSE_GIN_G8.n == n && f8a::FUSE_GIN_G8.stride == stride && f8a::FUSE_GIN_G8.heads == heads;
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      const bool fusedColGin12 = tr && goutgin12::FUSE.done && goutgin12::FUSE.n == n && goutgin12::FUSE.stride == stride && goutgin12::FUSE.heads == heads;
#else
      const bool fusedColGin12 = false;
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      const bool fusedColGin8h12 = tr && goutgin8h12::FUSE.done && goutgin8h12::FUSE.n == n && goutgin8h12::FUSE.stride == stride &&
                                   goutgin8h12::FUSE.heads == heads && goutgin8h12::FUSE.swap == swapBias;
#else
      const bool fusedColGin8h12 = false;
#endif
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      const bool fusedRowGin8h12 = !tr && toutgin8h12::FUSE.done && toutgin8h12::FUSE.n == n && toutgin8h12::FUSE.stride == stride &&
                                   toutgin8h12::FUSE.heads == heads && (MASK_ALL_ONES || !mask) && fp8Attn() && D == 32 &&
                                   gridFp8Approx(C, n) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                                   (gemm16Sms() >= 150 || (LF_TOUT_GIN8H_SM121 && ccOf() == 121));
      if (!tr && toutgin8h12::FUSE.done && !fusedRowGin8h12) {
        releaseScratchStream({ "tg." });
        toutgin8h12::FUSE = {};
      }
#else
      const bool fusedRowGin8h12 = false;
#endif
      const bool fusedGin = fusedRowGin || fusedColGin || fusedRowGin80 || fusedColGin80 || fusedRowGinG8 || fusedColGin12 || fusedColGin8h12 || fusedRowGin8h12;
#if LF_GRID_STRIP12_HOST
      const bool stripActive = stripPlan && stripPlan->active && stripPlan->arena && stripPlan->n == n &&
                               stripPlan->heads == heads && stripPlan->stride == stride;
      const bool stripColBias = stripActive && tr && stripPlan->fuseBias2 && stripPlan->bias2Done && stripPlan->bias2;
#else
      constexpr bool stripActive = false;
      constexpr bool stripColBias = false;
#endif
      half* bias = fusedRowGin ? tout90::FUSE_GIN.bias
                 : fusedColGin ? gout90::FUSE_GIN.bias
                 : fusedRowGin80 ? pairfuse80::FUSE_GIN.bias
                 : fusedColGin80 ? pairfuse80::FUSE_GOUT_GIN.bias
                 : fusedRowGinG8 ? f8a::FUSE_GIN_G8.bias
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                 : fusedColGin12 ? goutgin12::FUSE.bias
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                 : fusedColGin8h12 ? goutgin8h12::FUSE.bias
#endif
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                 : fusedRowGin8h12 ? toutgin8h12::FUSE.bias
#endif
#if LF_GRID_STRIP12_HOST
                 : stripColBias ? stripPlan->bias2
#endif
                 : scratch<half>("grid.bias", (size_t)heads * n * stride);
      const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
      const float* outBias = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
      float scale = 1.f / sqrtf((float)D);
      // FP8 attention where the card has it (flash8Run): k and v written e4m3 by the projection, the f16 kernel's
      // k and v never written
      const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
      const bool approxGrid = gridFp8Approx(f8 ? C : 0, n);
#if LF_GRID_QG_PACK
      const bool wantQ8 = (approxGrid ? gridQ8hBuilt() : gridQ8Built()) && f8 &&
                          (ccOf() == 120 || (LF_GRID_Q8_SM121 && !approxGrid && ccOf() == 121) || (LF_GRID_Q8_SM89 && ccOf() == 89)) &&
                          gemm16Sms() < 150 && !tc5a::ready() && C == 128 && Wd == 128;
      const bool wantQgPack = wantQ8 && ccOf() == 89 && !LF_GRIDIN8H_SM89;
      const bool kv8CanHalf = f8 && ccOf() == 89 && LF_GRID_VT16 && Wd == 128 && n >= gp12::minTokens(n) && !mg::splitting(pair);
      const size_t qStrideAlloc = wantQgPack ? (size_t)(3 * Wd / 2) : (size_t)(4 * Wd);
#endif
      const size_t f8Row = f8 ? (size_t)3 * Wd : 0;          // (k8, v8 and the transposed v: bytes an element)
      // 🔴 THE BIAS IS MADE BY THE FIRST CHUNK'S PROJECTION, NOT A PASS OF ITS OWN: that kernel reads every pair once - its
      // LN, the bias from it, and q, k, v and gate for the chunk's rows alone (gridInK's window) - so a fold whose rows
      // fit one chunk runs exactly the old whole form (every row in one pass, the bias in the same kernel), and a larger
      // one keeps that form's single read of the pair for the bias without its buffers for every row. The whole form
      // was its own branch and lever (grid.whole): 1.6-2.0% of a fold at 256-1,536 tokens, and at 3,072 and 4,096 on a
      // GH200 1.3% and 1.0% for 11 and 15 GB (and on a 40 GB A100 at 3,072 the 24 GB that crowded the card: 168 s
      // against 117)
      const bool lean = shortPair(pairs, C) || mg::splitting(pair);
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
      const bool reuseTg8 = haveTgG8 && tr && f8 && !fusedGin && !lean &&
                            !SCRATCH_NS && !mg::splitting(pair) &&
                            C == 128 && Wd == 128 && wantQgPack && kv8CanHalf;
      const char* qkvgScratch = reuseTg8 ? "tg.qkvg" : (haveTgQkvg && !f8 && !lean ? "tg.qkvg" : "grid.qkvg");
      const char* kv8Scratch = reuseTg8 ? "tg.kv8" : "grid.kv8";
#else
      const char* qkvgScratch = haveTgQkvg && !f8 && !lean ? "tg.qkvg" : "grid.qkvg";
#endif
      const bool g128I8 = !fusedGin && !f8 && !lean && grid128_80::prepare(pre, heads, pairs, tr);
      std::string qkvg = g128I8 ? std::string() : qkvgWeight(pre, C, Wd, true);
      std::string wb = g128I8 ? std::string() : paddedColumns(pre + ".pairBiasProjection", C, heads, 16);
#if LF_GRID_LINES_COMPACT_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && !LF_NO_GRID90
      const bool linesLoSm12 = (ccOf() == 120 || (LF_GRID_Q8_SM121 && ccOf() == 121)) && gemm16Sms() < 114;
      const bool compactLinesBase =
          f8 && PAIR16 && C == 128 && Wd == 128 && heads == 4 && D == 32 &&
          (gemm16Sms() >= 170 || LF_GRID_LINES_COMPACT_SM12 == 2) &&
          !tc5a::ready() && !approxGrid && gridQ8Built() &&
          !stripActive && !g128I8 && !RESIDUAL_INTO && !mg::splitting(pair) &&
          (!fusedGin || fusedColGin12) &&
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
          !pair_mla::active8(n) &&
#endif
          go12::on() && fitsSmem(go12::gridOutGSmem()) && fitsSmem(gridInSmem(GI_WARPS, 64, C)) &&
          gp12::canRunLines(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                            Wh(qkvg), Wh(wb), bias, n, heads, stride);
#else
      constexpr bool linesLoSm12 = false;
      constexpr bool compactLinesBase = false;
#endif
#if LF_VSMOOTH_SM89
      const float* sm89VCorr = (ccOf() == 89 && f8 && !g128I8)
          ? wideVCorr(Wh(qkvg), W(pre + ".actNormOffset"), C, Wd).first : nullptr;
#endif
#if LF_VSMOOTH_SM100
      const float* sm100VCorr = (ccOf() == 100 && f8 && !g128I8 && PAIR16 && !LF_PAIR_FP16 &&
                                 C == 128 && Wd == 128 && heads == 4 && D == 32 && n >= 240 && tc5a::ready())
          ? wideVCorrSm100(Wh(qkvg), W(pre + ".actNormOffset"), C, Wd) : nullptr;
#endif
      if (fusedGin || stripColBias) {
        // toutGin90K / goutGin12StripK already wrote bias with inline zero-padding to stride
      } else if (stripActive && !lean) {
#if LF_GRID_STRIP12_HOST
        if (n < stride) CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));
        if (!gp12::runBiasRows(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                               n, 0, pairs, tr, Wh(wb), bias, heads, stride, tr && swapBias)) {
          fprintf(stderr, "grid.strip12: runBiasRows failed (fail-closed)\n");
          lfExit(1);
        }
#endif
#if LF_GRID_LEAN_DIRECT4_SM89 && !LF_PAIR_FP16
      } else if (lean && heads == 4 && PAIR16 && mg::WORLD == 1 && ccOf() == 89 && stride - n <= n) {
        // Same projection and chunk boundaries without the 16-column FP32 scratch.
        constexpr size_t smem = 128 * (128 + 8) * 2 + 128 * (16 + 8) * 2;
        const size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / 16));
        for (size_t r0 = 0; r0 < pairs; r0 += per) {
          size_t r = std::min(per, pairs - r0);
          lnHeadsK<128, 16, 8, P16, true><<<(unsigned)((r + 127) / 128), 256, smem, STREAM>>>(
            pairRow(pair, r0, C), W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(wb),
            nullptr, r, bias, n, heads, stride, tr && swapBias, r0);
        }
#endif
      } else if (lean) {
        // on a card short of room the 16-column projection in chunks of pairs, each laid into the bias
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / 16));
        float* raw = scratch<float>("grid.raw16", per * 16);
        // The chunks cover every (head, i, j) once. Only the columns beyond n need clearing.
        const bool aligned = LF_GRID_LEAN_ALIGNED && mg::WORLD == 1 && stride == n;
        const bool pad = LF_GRID_LEAN_PAD_SM89 && mg::WORLD == 1 && stride > n && stride - n <= n && ccOf() == 89;
        if (!aligned && !pad) CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));
        for (size_t r0 = 0; r0 < pairs; r0 += per) {
          size_t r = std::min(per, pairs - r0);
          lnHeads128<16>(pairRow(pair, r0, C), pre + ".actNormScale", pre + ".actNormOffset", wb, raw, r);
          const unsigned grid = blocks((size_t)heads * r);
          if (pad) biasFromRawRowsK<half, true><<<grid, 256, 0, STREAM>>>(raw, bias, r0, r, n, stride, heads, tr && swapBias, LOG2E);
          else biasFromRawRowsK<half><<<grid, 256, 0, STREAM>>>(raw, bias, r0, r, n, stride, heads, tr && swapBias, LOG2E);
        }
      } else if (!g128I8 && n < stride) CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));    // (the padding columns)
      size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
      // as many rows a chunk (up to 256) as what is free allows, where 64M elements is ~18 rows at 6,916 tokens: 43,120
      // flash launches a trunk pass become 3,136, the grid attention 166.2 -> 163.2 s and gridInK 7.2 -> 6.3 of a 6,916-
      // token pass
      size_t perRow = (size_t)n * (5 * Wd * 2 + f8Row), spFixed = 0;
#if LF_GRID_QG_PACK
      // Outside Ada FP8 keep the existing chunk boundaries, including on
      // cards where the K dimension is not already a multiple of 64.
      if (wantQgPack || kv8CanHalf) {
        const size_t nkPad = ((size_t)n + 63) / 64 * 64;
        perRow = (size_t)n * ((qStrideAlloc + (size_t)Wd) * 2 + (size_t)2 * Wd) + nkPad * Wd;
        spFixed = 128 * qStrideAlloc * sizeof(half);
      }
#endif
      if (compactLinesBase && lean && (size_t)n >= (size_t)(MIN_BLOCKS - 1) * 128u + 1u &&
          (linesLoSm12 || (LF_GRID_LINES_CHUNK_SM12 && mg::WORLD == 1))) {
        const size_t nkPad = ((size_t)n + 63u) & ~size_t(63);
        perRow = (size_t)n * ((size_t)(Wd / 2) + (size_t)Wd) * sizeof(half) + 2u * nkPad * (size_t)Wd;
        spFixed = 128u * (size_t)(Wd / 2) * sizeof(half);
      }
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
#if LF_FL_SP_CONF != 0
      const char* const sp80Pre = sp_conf::amperePre(pre.c_str(), C, heads, D);
#else
      const char* const sp80Pre = pre.c_str();
#endif
      const bool spWide128 = LF_SPARSE_GRID80_WIDE_SM80 && lfmath::allowApprox() && !f8 && (MASK_ALL_ONES || !mask) &&
                             !mg::splitting(pair) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                             sparsegrid80::eligibleWide(ccOf(), n, heads, D, n, sp80Pre);
      if (spWide128) {
        perRow += sparsegrid80::bytesPerRowWide(n, heads); spFixed = sparsegrid80::fixedBytesWide(n, heads);
      } else if (lfmath::allowApprox() && !f8 && (MASK_ALL_ONES || !mask) && !mg::splitting(pair) &&
                 !(LF_SPARSE_GRID80_QB16 && (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)) &&
                 sparsegrid80::eligible(ccOf(), n, heads, D, n, sp80Pre)) {
        perRow += sparsegrid80::bytesPerRow(n); spFixed = sparsegrid80::fixedBytes(n);
      }
#endif
#if LF_TRIBG16 && defined(LF_AF3_MAIN_TU)
      if (lfmath::allowApprox() && !f8 && (MASK_ALL_ONES || !mask) && !mg::splitting(pair) &&
          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          tribg16::eligible(ccOf(), n, heads, D, n, pre.c_str())) {
        perRow += tribg16::bytesPerRow(n);
        if (tribg16::fixedBytes(n) > spFixed) spFixed = tribg16::fixedBytes(n);
      }
#endif
#if LF_TRILSE16 && defined(LF_AF3_MAIN_TU)
      if (approxAllowed(2) && lfmath::allowApprox() && !f8 && (MASK_ALL_ONES || !mask) && !mg::splitting(pair) &&
          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          trilse16::eligible(ccOf(), n, heads, D, n, pre.c_str())) {
        perRow += trilse16::bytesPerRow(n, heads);
        if (trilse16::fixedBytes(n, heads) > spFixed) spFixed = trilse16::fixedBytes(n, heads);
      }
#endif
      size_t maxR = lean ? 256 : std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
      R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16) + spFixed)));
      // OPUS 83265dd7 (AF3_GRID_CHAIN=2 default): keep a single chunk of n rows when memory allows, including lengths where
      // the old last chunk was under 64 rows (e.g. 1044 -> 502 + 502 + 40), unlocking Hopper fusion on every row.
      static const bool chain = true;
      static const int chainMax = 2048;
      const bool long8 = fl90::longChain8(n) && !f8 && PAIR16 && MASK_ALL_ONES && heads == 4 && D == 32 && fp8TriHopper();
      const bool long16 = fl90::longChain16(n) && !f8 && PAIR16 && MASK_ALL_ONES && heads == 4 && D == 32 && !fp8TriHopper() && hopperKernels();
      if (chain && !lean && !f8 && (n <= chainMax || long8 || long16) && R == maxR && R < (size_t)n && C == 128 && Wd == 128 && !mg::splitting(pair)) {
        const size_t last = n % R ? n % R : R;
        const size_t bytes = (size_t)n * perRow + spFixed + 128 * 4 * Wd * sizeof(half);
        static const bool chainAll = true;
        if ((chainAll || (last >= 64 && last * n >= (size_t)h90Min() * h90Min())) &&
            ((!outBias && !gateBias) || gridbias90::enabled() || grid128_80::allowBiasChain() || pairfuse80::allowBiasChain()) &&
            lever("grid.chain", bytes, {qkvgScratch, "grid.gathered", "grid.sp.meta", "grid.sp.pbsel"
#if LF_TRIBG16
                  , "grid.tribg16"
#endif
            }))
          R = n;
      }
      // With FP8 grid attention (f8), keep a single chunk of n rows when memory allows, avoiding the 724->725
      // launch split and redundant pair reads/LN across extra chunks (bit-identical on bf16 pair; --define=LF_GRID_CHAIN_F8=0 disables).
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      const bool wantArmedGout = !tr && !fusedGin && goutgin8h12::FUSE.want && goutgin8h12::FUSE.n == n;
#else
      constexpr bool wantArmedGout = false;
#endif
      const bool chainLenF8 = n <= chainMax || (LF_GRID_CHAIN_F8_LONG_SM12 && n <= 4096 && ccOf() == 120);
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
      if (gridChainF8(n, wantArmedGout) && chain && !lean && !fusedRowGinG8 && f8 && chainLenF8 && maxR < (size_t)n &&
#if LF_GRID_STRIP12_HOST
          !stripActive &&
#endif
          C == 128 && Wd == 128 && !mg::splitting(pair) && strcmp(MEM_PHASE, "diffusion") != 0) {
#else
      if (gridChainF8(n, wantArmedGout) && chain && !lean && f8 && chainLenF8 && maxR < (size_t)n &&
#if LF_GRID_STRIP12_HOST
          !stripActive &&
#endif
          C == 128 && Wd == 128 && !mg::splitting(pair) && strcmp(MEM_PHASE, "diffusion") != 0) {
#endif
        const size_t nk = ((size_t)n + 63) / 64 * 64;
#if LF_GRID_QG_PACK
        const size_t chainQStride = compactLinesBase ? (size_t)(Wd / 2) : qStrideAlloc;
        const size_t chainKv8Bytes = compactLinesBase
            ? ((size_t)n * (size_t)Wd * nk)
            : ((size_t)n * (size_t)n * (size_t)(kv8CanHalf ? Wd : 2 * Wd));
#else
        const size_t chainQStride = compactLinesBase ? (size_t)(Wd / 2) : (size_t)(4 * Wd);
        const size_t chainKv8Bytes = compactLinesBase
            ? ((size_t)n * (size_t)Wd * nk)
            : ((size_t)n * (size_t)n * (size_t)(2 * Wd));
#endif
        const size_t bytes = (size_t)n * n * (chainQStride + (size_t)Wd) * sizeof(half) +
                             chainKv8Bytes + (size_t)n * (size_t)Wd * nk + 128u * chainQStride * sizeof(half);
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
        if (reuseTg8) {
          const char* key = strcmp(MEM_PHASE, "confidence") == 0 ? "grid.chain.tg8.conf" : "grid.chain.tg8";
          if (leverForScratch(key, { {"tg.qkvg", ((size_t)n * n + 128) * qStrideAlloc * sizeof(half)},
                                     {"tg.kv8", (size_t)n * n * (size_t)Wd},
                                     {"attn.vt8", (size_t)n * Wd * nk},
                                     {"grid.gathered", (size_t)n * n * (size_t)Wd * sizeof(half)} }))
            R = n;
        } else {
          const char* key = strcmp(MEM_PHASE, "confidence") == 0 ? "grid.chain.conf" : "grid.chain";
          if (lever(key, bytes, {"grid.qkvg", "grid.gathered", "grid.kv8", "attn.vt8"}))
            R = n;
        }
#else
        const char* key = strcmp(MEM_PHASE, "confidence") == 0 ? "grid.chain.conf" : "grid.chain";
        if (lever(key, bytes, {"grid.qkvg", "grid.gathered", "grid.kv8", "attn.vt8"}))
          R = n;
#endif
      }
      // Completed producers already reserved the whole grid, including gathered.
      // A second leverRows can shrink after allocation even at n <= 2048. Chunking
      // here would overwrite the output while the packed Q/KV flags are still set.
      if (fusedGin && !lean) {
#if defined(LF_GRID_PIN_TRACE) && LF_GRID_PIN_TRACE
        if (R < (size_t)n)
          fprintf(stderr, "grid pin %s n=%d R=%zu tout90=%d gout90=%d row80=%d col80=%d G8=%d\n",
                  pre.c_str(), n, R, (int)fusedRowGin, (int)fusedColGin, (int)fusedRowGin80, (int)fusedColGin80, (int)fusedRowGinG8);
#endif
        R = n;
      }
      // Wave-aware chunk sizing above 1,400 tokens (OPUS C96 / AF3_GRID_WAVE=0 opt-out): chooses multiple-of-4 R in
      // [R - 64, min(n - 1, leverRows(R + R/16))] minimizing total waves under fl90::rowItems (e.g. R=228 at 2048 & 4096
      // for 4x3 on 114 SMs -> exact 44.000 full waves/chunk at 4096), while banning 1..63-row tails that break GATE_OUT.
      static const bool waveRows = true;
      if (waveRows && hopperKernels() && !f8 && PAIR16 && MASK_ALL_ONES && C == 128 && Wd == 128 && D == 32 &&
          n > 1400 && R >= 64 && R < (size_t)n && !mg::splitting(pair)) {
        static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
        const bool k8 = fp8TriHopper();
        const bool q8 = k8;
        if (fl90::rowItems(n, (int)R, heads, k8, q8) > 0) {
          const size_t up = std::min<size_t>((size_t)n - 1,
                                             std::max(R, leverRows("grid.rows", perRow, R + R / 16, spareKept(cardBytes(), 16) + spFixed)));
          const size_t minPairs = (size_t)h90Min() * h90Min();
          auto fits = [&](size_t r) { const size_t t = n % r; return r * n >= minPairs && (t == 0 || (t >= 64 && t * n >= minPairs)); };
          auto waves = [&](size_t r) -> size_t {
            const size_t full = (size_t)fl90::rowItems(n, (int)r, heads, k8, q8), t = n % r;
            const size_t tail = t ? (size_t)fl90::rowItems(n, (int)t, heads, k8, q8) : 0;
            if (!full || (t && !tail)) return SIZE_MAX;
            return n / r * ((full + sms - 1) / sms) + (tail + sms - 1) / sms;
          };
          size_t best = R, bw = fits(R) ? waves(R) : SIZE_MAX, bc = (n + R - 1) / R;
          for (size_t r = std::max<size_t>(64, (R - 64) & ~(size_t)3); r <= up; r += 4) {
            if (r == R || !fits(r)) continue;
            const size_t w = waves(r), c = (n + r - 1) / r;
            if (w != SIZE_MAX && (w < bw || (w == bw && c < bc))) { best = r; bw = w; bc = c; }
          }
          R = best;
        }
      }
      // On Hopper a 1..63-row tail loses GATE_OUT (including K8/Q8) and can rule out transition fusion for the
      // entire grid. Keep the same number of chunks and a uniform step, as runGateTrans predicts the tail from
      // the first step. At n=800, R=256 this gives four chunks of 200. Leave the wave choice alone if it fits.
      if (LF_GRID_EVEN_CHUNKS && R >= 64 && R < (size_t)n && !f8 && PAIR16 && D == 32 && MASK_ALL_ONES &&
          hopperKernels() && !mg::splitting(pair)) {
        const size_t tail = n % R;
        if (tail && tail < 64) {
          const size_t chunks = n / R + 1, r = (n + chunks - 1) / chunks;
          if ((chunks - 1) * r + 64 <= (size_t)n) R = r;
        }
      }
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
      // End a chunk on a group boundary. Splitting a group changes its selected keys (KITE).
      const size_t spGroupRows = spWide128 ? sparsegrid80::WIDE_RB : sparsegrid80::RB;
      if (lfmath::allowApprox() && !f8 && (MASK_ALL_ONES || !mask) && !mg::splitting(pair) && R < (size_t)n && R > spGroupRows &&
          !(LF_SPARSE_GRID80_QB16 && (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)) &&
          (spWide128 || sparsegrid80::eligible(ccOf(), n, heads, D, R, sp80Pre))) R -= R % spGroupRows;
#endif
#if (LF_FL8_SP_SEER_SM12 || LF_FL8_SP_SEER_SM100) && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
      // Keep selector groups of four intact. tcgen05 also groups three rows
      // per work item, so that consumer needs lcm(3, 4) = 12 rows per chunk.
      const int bwAlign = f8 && fl90::SPARSE_PASS && BW_SELECTOR.n == n && !mg::splitting(pair) &&
                          fl90::pairformerSparseEligible(pre.c_str()) && R >= (size_t)BW_SELECTOR.quantum
                          ? BW_SELECTOR.quantum : 0;
      BW_SELECTOR.biasReady = false;
      if (bwAlign && R < (size_t)n) R -= R % bwAlign;
#endif
      int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);          // (multi-GPU: this rank's rows or columns)
#if LF_GRID_STRIP12_HOST
      if (stripActive) { R = stripPlan->R; }
      std::vector<std::pair<size_t, size_t>> stripSched;
      if (stripActive) {
        if (glo != 0 || ghi != n || R == 0 || (R & 15) != 0) {
          fprintf(stderr, "grid.strip12: invalid strip bounds (fail-closed)\n"); lfExit(1);
        }
        for (size_t s0 = 0; s0 < (size_t)n; ) {
          const size_t rem = (size_t)n - s0;
          if (rem <= R) { stripSched.push_back({s0, rem}); break; }
          const size_t nextRem = rem - R;
          const size_t take = (nextRem < 64 && R >= 128) ? (R - 64) : R;
          stripSched.push_back({s0, take});
          s0 += take;
        }
      }
#endif
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
      // Keep RR=2 row-pair alignment without ever raising low-VRAM R < 2:
      // skip flash_d16_sp for the whole block if chunked R < RR or glo is odd; round R >= RR down to RR.
      if (flash_d16_sp::STATE.passActive && flash_d16_sp::STATE.blockOk &&
          !flash_d16_sp::alignChunkRows(R, (size_t)n, glo)) {
        flash_d16_sp::STATE.blockOk = false;
      }
#endif
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0 && defined(LF_AF3_MAIN_TU)
      // Keep 4-row sp128 selector groups aligned across chunks without ever raising low-VRAM R < 64.
      fl90::sp128::BlockScope sp128BlockScope1(true);
      if (fl90::SPARSE_PASS && fl90::sp128Allowed() && !f8 && PAIR16 && C == 128 && Wd == 128 && D == 32 &&
          MASK_ALL_ONES && hopperKernels() && !mg::splitting(pair) &&
          n >= fl90::sp128::MIN_N && n <= fl90::sp128::MAX_N &&
          fl90::pairformerSparseEligible(pre.c_str(), true)) {
        if (!fl90::sp128::alignChunkRows4OrSkip(n, R, glo)) {
          fl90::sp128::meta().blockOk = false;
        }
      }
#endif
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
      // Pick one Q/K width for the full grid, including a last chunk below MIN_BLOCKS.
      const bool useMla8 = f8 && pair_mla::active8(n) && !gateBias && !fusedGin && !lean && glo == 0 && ghi == n &&
                           C == 128 && Wd == 128 && heads == 4 && D == 32 && (stride & 7) == 0;
#endif
      const size_t chunkR = std::min(R, (size_t)n);
      const size_t chunkPairs = chunkR * (size_t)n;
      const size_t nkAlloc = ((size_t)n + 63u) & ~size_t(63);
      const size_t spanRows = (ghi > glo) ? (size_t)(ghi - glo) : 0;
      const size_t lastChunkRows = (spanRows && R) ? ((spanRows % R) ? (spanRows % R) : std::min(R, spanRows)) : 0;
      const bool linesChunkAllowed = linesLoSm12 || (!lean && R >= (size_t)n) || (LF_GRID_LINES_CHUNK_SM12 && mg::WORLD == 1);
      const bool compactLinesActive = compactLinesBase && glo == 0 && ghi == n &&
          linesChunkAllowed && (R >= (size_t)n || lean) &&
          ((lastChunkRows * (size_t)n + 127u) / 128u >= MIN_BLOCKS);
#if LF_GRID_QG_PACK
      const size_t qStrideRun = compactLinesActive ? (size_t)(Wd / 2) : qStrideAlloc;
      const size_t kv8AllocBytes = compactLinesActive
          ? (chunkR * (size_t)Wd * nkAlloc)
          : (kv8CanHalf
              ? std::max(chunkPairs * (size_t)Wd,
                         std::min(chunkPairs, (size_t)(MIN_BLOCKS - 1) * 128) * (size_t)(2 * Wd))
              : chunkPairs * (size_t)(2 * Wd));
#else
      const size_t qStrideRun = compactLinesActive ? (size_t)(Wd / 2) : (size_t)(4 * Wd);
      const size_t kv8AllocBytes = compactLinesActive
          ? (chunkR * (size_t)Wd * nkAlloc)
          : (chunkPairs * (size_t)(2 * Wd));
#endif
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
      GridWideBias gridWideBias;
#endif
#if defined(LF_TRIATTN_CROSSQK_SM80) && LF_TRIATTN_CROSSQK_SM80
      crossqk_sm80::LayerScope crossQkLayerScope;
#endif
#if LF_GRID_STRIP12_HOST
      for (size_t sIdx = stripActive ? 0 : (size_t)glo;
           stripActive ? (sIdx < stripSched.size()) : (sIdx < (size_t)ghi);
           sIdx += stripActive ? 1 : R) {
        const size_t r0 = stripActive ? stripSched[sIdx].first : sIdx;
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
        flash_d16_sp::STATE.row0 = (int)r0;
#endif
        const size_t rows = stripActive ? stripSched[sIdx].second : std::min(R, (size_t)ghi - r0);
        const size_t prs = rows * n;
#else
      for (size_t r0 = glo; r0 < (size_t)ghi; r0 += R) {
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
        flash_d16_sp::STATE.row0 = (int)r0;
#endif
        size_t rows = std::min(R, (size_t)ghi - r0), prs = rows * n;
#endif
        half* qkvgOut = (fusedRowGin && r0 == 0 && prs == pairs) ? tout90::FUSE_GIN.out
                      : (fusedColGin && r0 == 0 && prs == pairs) ? gout90::FUSE_GIN.out
                      : (fusedRowGin80 && r0 == 0 && prs == pairs) ? pairfuse80::FUSE_GIN.out
                      : (fusedColGin80 && r0 == 0 && prs == pairs) ? pairfuse80::FUSE_GOUT_GIN.out
                      : (fusedRowGinG8 && r0 == 0 && prs == pairs) ? f8a::FUSE_GIN_G8.out
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                      : (fusedColGin12 && r0 == 0 && prs == pairs) ? goutgin12::FUSE.out
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                      : (fusedColGin8h12 && r0 == 0 && prs == pairs) ? goutgin8h12::FUSE.out
#endif
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                      : (fusedRowGin8h12 && r0 == 0 && prs == pairs) ? toutgin8h12::FUSE.out
#endif
#if LF_GRID_STRIP12_HOST
                      : stripActive ? reinterpret_cast<half*>(stripPlan->arena + stripPlan->offQ8)
#endif
                      : scratch<half>(qkvgScratch, (chunkPairs + 128u) * qStrideRun);   // padding: the last query block
        uint8_t* kv8 = (fusedRowGinG8 && r0 == 0 && prs == pairs) ? f8a::FUSE_GIN_G8.kv8
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                     : (fusedColGin12 && r0 == 0 && prs == pairs) ? goutgin12::FUSE.kv8
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                     : (fusedColGin8h12 && r0 == 0 && prs == pairs) ? goutgin8h12::FUSE.kv8
#endif
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                     : (fusedRowGin8h12 && r0 == 0 && prs == pairs) ? toutgin8h12::FUSE.kv8
#endif
#if LF_GRID_STRIP12_HOST
                     : stripActive ? (stripPlan->arena + stripPlan->offK8)
#endif
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
                     : f8 ? scratch<uint8_t>((reuseTg8 && kv8AllocBytes <= pairs * (size_t)Wd) ? kv8Scratch : "grid.kv8", kv8AllocBytes) : nullptr;
#else
                     : f8 ? scratch<uint8_t>("grid.kv8", kv8AllocBytes) : nullptr;
#endif
        // (the projection on e4m3 MMAs - fp8host.cuh's gridIn8, gridInK's form - is built and NOT called: measured on a Colab
        // RTX PRO 6000 it is the largest of the three e4m3 forms' deviations from the f16 trunk for the smallest gain,
        // dev/af3.md; `f8a::gridIn8(pre, qkvg, pair, qkvgOut, n, 0, pairs, tr, wb, bias, heads, stride, tr && swapBias, kv8,
        // gateBias ? gateBias - 3 * C : nullptr, r0 * n, r0 * n + prs, C, 4 * Wd)` before each gridIn128 is the arm)
        // (a Hopper card, the chunk all three of its kernels': the gate made by the output kernel - flash90.cuh's GATE_OUT)
        static const bool gateOutOn = hopperKernels();
        fl90::GATE_OUT = fl90::GateOut{};
#if LF_ROWCOL8
        fl90::E8_BUF_ONLY = false;
#endif
        fl90::GATE_OUT.want = gateOutOn && !f8 && PAIR16 && C == 128 && Wd == 128 && D == 32 && MASK_ALL_ONES && glo == 0 && n >= h90Min() &&
                              rows >= 64 && prs >= (size_t)h90Min() * h90Min();
#if LF_FL_SP_PASSES != 0
#if LF_FL16_SEER_ADAPT != 0
        int spBlk = -1;
#if LF_FL_SP_CONF != 0
        fl90::GATE_OUT.sparseOk = (fl90::pairformerSparseEligible(pre.c_str(), C == 128 && D == 32, &spBlk) ||
                                   (C == 128 && D == 32 && sp_conf::hopperBlockEligible(pre.c_str()))) &&
                                  lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
        fl90::GATE_OUT.sparseOk = fl90::pairformerSparseEligible(pre.c_str(), C == 128 && D == 32, &spBlk) && lfmath::allowApprox() &&
                                  !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
        fl90::GATE_OUT.spBlk = spBlk;
#else
#if LF_FL_SP_CONF != 0
        fl90::GATE_OUT.sparseOk = (fl90::pairformerSparseEligible(pre.c_str(), C == 128 && D == 32) ||
                                   (C == 128 && D == 32 && sp_conf::hopperBlockEligible(pre.c_str()))) &&
                                  lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
        fl90::GATE_OUT.sparseOk = fl90::pairformerSparseEligible(pre.c_str(), C == 128 && D == 32) && lfmath::allowApprox() &&
                                  !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
#endif
        fl90::GATE_OUT.row0 = (int)r0;
#endif
        // (the attention's score scale, for gin90 to write the queries e4m3 at: AF3_Q8=0 leaves them f16)
        static const bool q8on = true;
        if (fl90::GATE_OUT.want && (q8on || fl90::q16PreWant(n, heads, D, false))) fl90::GATE_OUT.qs = 1.f / sqrtf((float)D) * LOG2E;
#if LF_GATE_OUT_SM12
        // (GeForce Blackwell, the same contract on mma.sync - flash.cuh's go12: gridInK writes q, k and v alone, flash8,
        // flash8hSm12K or flashGrid2R leave O ungated, gridOutGK makes the gate. The pair its LayerNorm reads must be the one
        // gridOutGK adds into: no RESIDUAL_INTO)
        go12::GATE_OUT12 = go12::GateOut12{};
        if (go12::on() && PAIR16 && D == 32 && (MASK_ALL_ONES || !mask) && !RESIDUAL_INTO && !mg::splitting(pair) && (!fusedGin || fusedColGin12 || fusedColGin8h12 || fusedRowGin8h12) &&
            fitsSmem(go12::gridOutGSmem())) {
          go12::GATE_OUT12.want = true;
          go12::GATE_OUT12.Wq = Wh(qkvg);
          go12::GATE_OUT12.gamma = W(pre + ".actNormScale"); go12::GATE_OUT12.beta = W(pre + ".actNormOffset");
          go12::GATE_OUT12.qb = gateBias;
        }
#endif
        // (sm_120's FP8 chunk, where #299's kernel, on 150 SMs and more, reads f16 queries: the queries e4m3 out of gridInK, or gridIn8hSm12K under --approx, GRID_Q8)
        GRID_Q8 = GridQ8{};
#if LF_GRID_QG_PACK
        if (wantQ8) { GRID_Q8.qs = scale * LOG2E; GRID_Q8.takesLines = heads == 4 && (!approxGrid || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD); GRID_Q8.qgPack = wantQgPack; }
#else
        if ((approxGrid ? gridQ8hBuilt() : gridQ8Built()) && f8 && (ccOf() == 120 || (LF_GRID_Q8_SM121 && !approxGrid && ccOf() == 121) || (LF_GRID_Q8_SM89 && ccOf() == 89)) && gemm16Sms() < 150 && !tc5a::ready() && C == 128 && Wd == 128) { GRID_Q8.qs = scale * LOG2E; GRID_Q8.takesLines = heads == 4 && (!approxGrid || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD); }      // (--approx on 16-bit sums is flash8hSm12's)
#endif
        const bool whole = !lean && r0 == 0 && prs == pairs && C == 128 && Wd == 128;
#if LF_ROWCOL8
        if (!tr && !whole) gout90::ROWCOL8 = {};
#endif
#if LF_ROWCOL16
        if (!tr && !whole) gout90::ROWCOL16 = {};
#endif
#if LF_GRID_STRIP12_HOST
        if (stripActive) {
          if (!go12::GATE_OUT12.want || !gridQ8Built() || !flash8LinesReady(n, 4)) {
            fprintf(stderr, "grid.strip12: missing GATE_OUT12/gridQ8/linesReady (fail-closed)\n"); lfExit(1);
          }
          GRID_Q8.qs = scale * LOG2E;
          GRID_Q8.takesLines = true;
        }
#endif
#if LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16
        // Keep the original whole-grid route on every device. Only relax
        // the row count for the single-device layout checked by gp12::run.
        const bool linesShape = whole || (LF_GRID_LINES_CHUNK_SM12 && mg::WORLD == 1 && C == 128 && Wd == 128);
        if (GRID_Q8.qs == 0.f && linesShape && f8 && PAIR16 && ccOf() == 120 && gemm16Sms() >= 170 &&
            !tc5a::ready() && !approxGrid && gridQ8Built() &&
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
            !useMla8 &&
#endif
            go12::GATE_OUT12.want && heads == 4 && n >= gp12::minTokens(n) &&
            (stride & 7) == 0 && flash8LinesReady(n, 4)) {
          GRID_Q8.qs = scale * LOG2E;
          GRID_Q8.takesLines = true;
        }
#endif
        // (sm_89/sm_12x: v straight into flash8's transposed form, 16 bytes at a time - no fp8VtK pass. From gp12::minTokens(n), 240 for gridInK: a grid
        // row's last tile is padded to 16 keys, which cost more than the pass at 161, 209 and 225 on an RTX PRO 4000)
#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
        const bool vtTc5G2 = f8 && LF_GRID_VT16 && PAIR16 && !LF_PAIR_FP16 && C == 128 && Wd == 128 && n >= 240 && (!bias || heads <= 16) && tc5grid128::ready();
#endif
#if LF_TC5_FP8 && defined(LF_AF3_MAIN_TU)
        const bool vtTc5 = f8 && LF_GRID_VT16 && PAIR16 && !LF_PAIR_FP16 && C == 128 && Wd == 128 && n >= 240 && (!bias || heads <= 16) && tc5fp8::ready();
        bool vtDone = (f8 && LF_GRID_VT16 && (ccMajor() == 12 || (ccOf() == 89 && ((!lean && r0 == (size_t)glo) || (prs + 127) / 128 >= MIN_BLOCKS))) && Wd == 128 && n >= gp12::minTokens(n)) || vtTc5;
#else
        bool vtDone = f8 && LF_GRID_VT16 && (ccMajor() == 12 || (ccOf() == 89 && ((!lean && r0 == (size_t)glo) || (prs + 127) / 128 >= MIN_BLOCKS))) && Wd == 128 && n >= gp12::minTokens(n);
#endif
#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
        if (vtTc5G2) vtDone = true;
#endif
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        if (useMla8) vtDone = true;  // The MLA projection always writes transposed V, even for one row.
#endif
        uint8_t* vt8 = (fusedRowGinG8 && r0 == 0 && prs == pairs) ? f8a::FUSE_GIN_G8.vt8
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                     : (fusedColGin12 && r0 == 0 && prs == pairs) ? goutgin12::FUSE.vt8
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                     : (fusedColGin8h12 && r0 == 0 && prs == pairs) ? goutgin8h12::FUSE.vt8
#endif
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
                     : (fusedRowGin8h12 && r0 == 0 && prs == pairs) ? toutgin8h12::FUSE.vt8
#endif
#if LF_GRID_STRIP12_HOST
                     : stripActive ? (stripPlan->arena + stripPlan->offVt8)
#endif
                     : vtDone ? scratch<uint8_t>("attn.vt8", rows * Wd * ((n + 63) / 64 * 64)) : nullptr;
#if LF_GATE_OUT_SM12
        const bool wantGo12 = go12::GATE_OUT12.want;
#else
        const bool wantGo12 = false;
#endif
        if (compactLinesActive) {
          if (!wantGo12 || GRID_Q8.qs == 0.f || !GRID_Q8.takesLines ||
              !vtDone || !vt8 || !kv8 || !qkvgOut ||
              (((uintptr_t)qkvgOut | (uintptr_t)kv8 | (uintptr_t)vt8) & 15u) != 0) {
            fprintf(stderr, "grid attention: compact LINES precondition failed (fail-closed, n=%d r0=%zu rows=%zu)\n", n, r0, rows);
            lfExit(1);
          }
          GRID_Q8.linesOnly = true;
        }
        // GeForce Blackwell, v not written transposed (--no-fp8): gridInK at 16 warps and 16-column stages, 256 rows a block, from 3.5
        // waves of such blocks (#136: fewer lose to a thin last wave at 221, 256 and 300 tokens on 170 SMs). The same bytes
#ifndef LF_GRID_IN_WIDE
#define LF_GRID_IN_WIDE 1
#endif
        const auto wideIn = [&](size_t rowsN) { return LF_GRID_IN_WIDE && !vt8 && !wantGo12 && ccOf() == 120 && (rowsN + 255) / 256 * 2 >= (size_t)gemm16Sms() * 7; };
#if LF_TRIATTN_CROSSQK_S2
        bool crossQkPacked128 = false;
#endif
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        bool mla16Done = false, mla8Done = false;
        uint8_t* mlaQ8 = nullptr;
        half* mlaG16 = nullptr;
#endif
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        bool consumedRowGin8h12 = false;
#else
        constexpr bool consumedRowGin8h12 = false;
#endif
#if LF_VSMOOTH_SM100
        const float* sm100VCorrUsed = nullptr;
#endif
#if LF_GIN8H_SEER_SM12 && LF_GRIDIN8H_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
        BW_SELECTOR.clearFused();
        const int bwSpRowBasePre = (bwAlign && fl90::GATE_OUT.sparseOk && r0 % bwAlign == 0 &&
                                    (rows % bwAlign == 0 || r0 + rows == (size_t)ghi)) ? (int)r0 : -1;
        const bool bwSeerFuse12 = f8 && approxGrid && (ccOf() == 120 || ccOf() == 121) &&
                                  bwSpRowBasePre >= 0 && BW_SELECTOR.n == n && BW_SELECTOR.quantum == 4 &&
                                  (size_t)bwSpRowBasePre + rows <= (size_t)n && !(bwSpRowBasePre > 0 && !BW_SELECTOR.biasReady) &&
                                  bias != nullptr && heads == seer::SELECTOR_HEADS && stride >= n && (stride & 7) == 0 &&
                                  n >= LF_FL8_SEER_4K_MIN_N && n <= seer::MAX_N16 && (n + 63) / 64 >= 4 &&
#if LF_GRID_QG_PACK
                                  !GRID_Q8.qgPack &&
#endif
                                  !GRID_Q8.takesLines && MASK_ALL_ONES && !FLASH_QHI && !FLASH_QLO;
#endif
#if LF_SEER_SM89 && LF_SEER_SM89_FUSE_GIN && defined(LF_AF3_MAIN_TU)
        seer_sm89::clearFused();
        const bool seerFuse128 = f8 && fp8Attn() && gridFp8Approx(128, n) && (heads & 3) == 0 && !g128I8 && !fusedRowGin && !fusedColGin && !fusedRowGinG8 &&
                                 ccOf() == 89 && seer_sm89::SPARSE_PASS &&
                                 fl90::pairformerSparseEligible(pre.c_str()) && lfmath::allowApprox() &&
                                 !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
                                 MASK_ALL_ONES && !FLASH_QHI && !FLASH_QLO &&
                                 seer_sm89::canLaunchShape(n, heads, rows);
#endif
        if (fusedRowGin && whole) {
          fl90::GATE_OUT.in = true;
          fl90::GATE_OUT.k8 = tout90::FUSE_GIN.k8;
          fl90::GATE_OUT.q8 = tout90::FUSE_GIN.q8;
          fl90::GATE_OUT.q16Pre = tout90::FUSE_GIN.q16Pre;
          fl90::GATE_OUT.qs = tout90::FUSE_GIN.qs;
          fl90::GATE_OUT.vScale = tout90::FUSE_GIN.vScale;
          fl90::GATE_OUT.Wq = tout90::FUSE_GIN.Wq;
          fl90::GATE_OUT.gamma = tout90::FUSE_GIN.g_gin;
          fl90::GATE_OUT.beta = tout90::FUSE_GIN.b_gin;
          fl90::GATE_OUT.qb = gateBias ? gateBias - 3 * C : nullptr;
          tout90::FUSE_GIN = {};
        } else if (fusedColGin) {
          if (!whole || qkvgOut != gout90::FUSE_GIN.out || bias != gout90::FUSE_GIN.bias || !fl90::GATE_OUT.want) {
            fprintf(stderr, "grid attention: goutgGin90 handoff mismatch\n"); lfExit(1);
          }
          fl90::GATE_OUT.in = true;
          fl90::GATE_OUT.k8 = gout90::FUSE_GIN.k8;
          fl90::GATE_OUT.q8 = gout90::FUSE_GIN.q8;
          fl90::GATE_OUT.q16Pre = gout90::FUSE_GIN.q16Pre;
          fl90::GATE_OUT.qs = gout90::FUSE_GIN.qs;
          fl90::GATE_OUT.vScale = gout90::FUSE_GIN.vScale;
          fl90::GATE_OUT.Wq = gout90::FUSE_GIN.WqCol;
          fl90::GATE_OUT.gamma = gout90::FUSE_GIN.gmQ;
          fl90::GATE_OUT.beta = gout90::FUSE_GIN.btQ;
          fl90::GATE_OUT.qb = gateBias ? gateBias - 3 * C : nullptr;
          gout90::FUSE_GIN = {};
        } else if (fusedRowGin80 && whole && !kv8 && qkvgOut == pairfuse80::FUSE_GIN.out && bias == pairfuse80::FUSE_GIN.bias) {
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
          mla16Done = pairfuse80::FUSE_GIN.mla;
#endif
#if LF_TRIATTN_CROSSQK_S2
          crossQkPacked128 = pairfuse80::FUSE_GIN.crossQkPacked;
#endif
          pairfuse80::FUSE_GIN = {};
          vtDone = false;
        } else if (fusedColGin80 && whole && !kv8 && qkvgOut == pairfuse80::FUSE_GOUT_GIN.out && bias == pairfuse80::FUSE_GOUT_GIN.bias) {
#if LF_TRIATTN_CROSSQK_S2
          crossQkPacked128 = pairfuse80::FUSE_GOUT_GIN.crossQkPacked;
#endif
          pairfuse80::FUSE_GOUT_GIN = {};
          vtDone = false;
        } else if (fusedRowGinG8 && whole && qkvgOut == f8a::FUSE_GIN_G8.out && kv8 == f8a::FUSE_GIN_G8.kv8 &&
                   vt8 == f8a::FUSE_GIN_G8.vt8 && bias == f8a::FUSE_GIN_G8.bias) {
          GRID_Q8.done = true;
#if LF_GRID_QG_PACK
          GRID_Q8.qgPack = f8a::FUSE_GIN_G8.qgPack;
#endif
#if LF_VSMOOTH_SM89
          sm89VCorr = f8a::FUSE_GIN_G8.vCorr;
#endif
          vtDone = true;
          f8a::FUSE_GIN_G8 = {};
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        } else if (fusedColGin12 && whole && qkvgOut == goutgin12::FUSE.out && kv8 == goutgin12::FUSE.kv8 &&
                   vt8 == goutgin12::FUSE.vt8 && bias == goutgin12::FUSE.bias && go12::GATE_OUT12.want) {
          go12::GATE_OUT12.in = true;
          GRID_Q8.done = true;
          GRID_Q8.lines = true;
          vtDone = true;
          goutgin12::FUSE = {};
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        } else if (fusedColGin8h12 && whole && qkvgOut == goutgin8h12::FUSE.out && kv8 == goutgin8h12::FUSE.kv8 &&
                   vt8 == goutgin8h12::FUSE.vt8 && bias == goutgin8h12::FUSE.bias && go12::GATE_OUT12.want && GRID_Q8.qs == 0.f) {
          go12::GATE_OUT12.in = true;
          vtDone = true;
#if defined(LF_GIN8H_SEER_SM12) && LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
          if (goutgin8h12::FUSE.seerDone) {
            BW_SELECTOR.fusedQkvg = qkvgOut;
            BW_SELECTOR.fusedK8 = kv8;
            BW_SELECTOR.fusedN = n;
            BW_SELECTOR.fusedRows = n;
            BW_SELECTOR.fusedQ8 = false;
            BW_SELECTOR.fusedQs = goutgin8h12::FUSE.seerQs;
          }
#endif
          goutgin8h12::FUSE = {};
#endif
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        } else if (fusedRowGin8h12 && whole && qkvgOut == toutgin8h12::FUSE.out && kv8 == toutgin8h12::FUSE.kv8 &&
                   vt8 == toutgin8h12::FUSE.vt8 && bias == toutgin8h12::FUSE.bias && go12::GATE_OUT12.want &&
                   GRID_Q8.qs == 0.f && !GRID_Q8.lines &&
#if LF_GRID_QG_PACK
                   !wantQgPack && qStrideRun == (size_t)(4 * Wd) &&
#endif
                   !GRID_Q8.done) {
          go12::GATE_OUT12.in = true;
          vtDone = true;
          consumedRowGin8h12 = true;
#if defined(LF_GIN8H_SEER_SM12) && LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
          if (toutgin8h12::FUSE.seerDone) {
            BW_SELECTOR.fusedQkvg = qkvgOut;
            BW_SELECTOR.fusedK8 = kv8;
            BW_SELECTOR.fusedN = n;
            BW_SELECTOR.fusedRows = n;
            BW_SELECTOR.fusedQ8 = false;
            BW_SELECTOR.fusedQs = toutgin8h12::FUSE.seerQs;
          } else {
            BW_SELECTOR.fusedQkvg = nullptr;
            BW_SELECTOR.fusedK8 = nullptr;
          }
#endif
          toutgin8h12::FUSE = {};
#endif
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        } else if (!f8 && !g128I8 && !fusedRowGin && !fusedColGin && pair_mla::active16(n) && !gateBias &&
                   C == 128 && Wd == 128 && heads == 4 && D == 32 && (stride & 7) == 0 && !lean && glo == 0) {
          const bool firstChunk = (r0 == (size_t)glo);
          const bool hacc16 = lfmath::allowApprox() && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
          pair_mla::launchGridIn16Mla(hacc16, reinterpret_cast<const __nv_bfloat16*>(pair),
                                      W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                      pair_mla::wFor(tr), qkvgOut,
                                      n, firstChunk ? 0 : (int)r0, firstChunk ? n : (int)rows, (int)rows, tr,
                                      firstChunk ? Wh(wb) : nullptr, firstChunk ? bias : nullptr,
                                      heads, stride, tr && swapBias,
                                      hacc16 ? pair_mla::ovfDev() : nullptr, STREAM);
          CK(cudaGetLastError());
          if (hacc16) fl90::PV_HACC_USED = true;
          mla16Done = true;
        } else if (useMla8) {
          const bool firstChunk = (r0 == (size_t)glo);
          mlaQ8  = reinterpret_cast<uint8_t*>(qkvgOut);
          mlaG16 = qkvgOut + ((((size_t)rows * n * 64u + 255u) & ~size_t(255)) >> 1);
          pair_mla::launchGridInP16Q8Mla(reinterpret_cast<const __nv_bfloat16*>(pair),
                                         W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                         pair_mla::wFor(tr), mlaQ8, mlaG16, kv8, vt8,
                                         n, firstChunk ? 0 : (int)r0, firstChunk ? n : (int)rows, (int)rows, tr,
                                         firstChunk ? Wh(wb) : nullptr, firstChunk ? bias : nullptr,
                                         heads, stride, tr && swapBias,
                                         scale * LOG2E, pair_mla::ovfDev(), STREAM
#if LF_VSMOOTH_SM89
                                         , sm89VCorr
#endif
                                         );
          CK(cudaGetLastError());
          fl90::PV_HACC_USED = true;
          mla8Done = true;
#endif
#if LF_GRID_STRIP12_HOST
        } else if (stripActive) {
          if (!vtDone || !vt8 || !kv8 || !qkvgOut || !GRID_Q8.takesLines || GRID_Q8.qs == 0.f ||
              !gp12::run(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                         qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr, heads, stride, false,
                         kv8, vt8, 0, prs, GRID_Q8.qs) || !GRID_Q8.lines) {
            fprintf(stderr, "grid.strip12: compact gp12::run failed (fail-closed, n=%d r0=%zu rows=%zu tr=%d lines=%d)\n",
                    n, r0, rows, (int)tr, (int)GRID_Q8.lines);
            lfExit(1);
          }
          CK(cudaGetLastError());
          GRID_Q8.done = true;
#endif
        } else if (g128I8) {
          if (r0 == (size_t)glo)
            grid128_80::runIn(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, tr, tr && swapBias, 0, pairs, r0 * n, r0 * n + prs);
          else
            grid128_80::runIn(pair, pre, gateBias, qkvgOut, nullptr, n, 0, heads, tr, false, r0 * n, prs, r0 * n, r0 * n + prs);
        } else if (whole &&     // (a small pair, every row in this chunk: the projection in warp sets)
            gridInSets(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), gateBias ? gateBias - 3 * C : nullptr,
                       qkvgOut, n, pairs, tr, Wh(wb), bias, heads, stride, kv8, C, 4 * Wd, tr && swapBias)) vtDone = false;
#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
        else if (vtTc5G2 && !lean && r0 == (size_t)glo &&
                 tc5grid128::gridInTc2Vt8Run(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                                             gateBias, qkvgOut, n, 0, pairs, tr, Wh(wb), bias,
                                             heads, stride, tr && swapBias, kv8, vt8, r0 * n, r0 * n + prs
#if LF_VSMOOTH_SM100
                                             , sm100VCorr
#endif
                                             )) {
#if LF_VSMOOTH_SM100
          sm100VCorrUsed = sm100VCorr;
#endif
        }
        else if (vtTc5G2 && !(!lean && r0 == (size_t)glo) &&
                 tc5grid128::gridInTc2Vt8Run(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                                             gateBias, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr,
                                             0, 0, false, kv8, vt8, 0, SIZE_MAX
#if LF_VSMOOTH_SM100
                                             , sm100VCorr
#endif
                                             )) {
#if LF_VSMOOTH_SM100
          sm100VCorrUsed = sm100VCorr;
#endif
        }
#if !LF_TC5_FP8
        else if (vtTc5G2 && (vtDone = false, vt8 = nullptr, false)) {}
#endif
#endif
#if LF_TC5_FP8 && defined(LF_AF3_MAIN_TU)
        else if (!lean && r0 == (size_t)glo) {   // (every pair's LN and bias, this chunk's q, k, v and gate)
          if (!(vtTc5 && tc5fp8::gridInTc1Vt8Run(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                                                 gateBias, qkvgOut, n, 0, pairs, tr, Wh(wb), bias,
                                                 heads, stride, tr && swapBias, kv8, vt8, r0 * n, r0 * n + prs))) {
            if (vtTc5) { vtDone = false; vt8 = nullptr; }
            {
#if LF_SEER_SM89 && LF_SEER_SM89_FUSE_GIN && defined(LF_AF3_MAIN_TU)
              seer_sm89::FuseScope seerFuseScope1(seerFuse128, scale);
#endif
#if LF_GIN8H_SEER_SM12 && LF_GRIDIN8H_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
              BlackwellFuseScope bwFuseScope1(bwSeerFuse12, scale * LOG2E);
#endif
              gridIn128(pair, pre, qkvg, qkvgOut, n, 0, pairs, tr, Wh(wb), bias, heads, stride, tr && swapBias, kv8, gateBias,
                        wideIn(pairs), vt8, r0 * n, r0 * n + prs
#if LF_VSMOOTH_SM89
                        , sm89VCorr
#endif
                        );
            }
          }
        } else {
          if (!(vtTc5 && tc5fp8::gridInTc1Vt8Run(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                                                 gateBias, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr,
                                                 0, 0, false, kv8, vt8, 0, SIZE_MAX))) {
            if (vtTc5) { vtDone = false; vt8 = nullptr; }
            {
#if LF_SEER_SM89 && LF_SEER_SM89_FUSE_GIN && defined(LF_AF3_MAIN_TU)
              seer_sm89::FuseScope seerFuseScope2(seerFuse128, scale);
#endif
#if LF_GIN8H_SEER_SM12 && LF_GRIDIN8H_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
              BlackwellFuseScope bwFuseScope2(bwSeerFuse12, scale * LOG2E);
#endif
              gridIn128(pair, pre, qkvg, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr, 0, 0, false, kv8, gateBias, wideIn(prs), vt8
#if LF_VSMOOTH_SM89
                        , 0, SIZE_MAX, sm89VCorr
#endif
                        );
            }
          }
        }
#else
        else if (!lean && r0 == (size_t)glo) {   // (every pair's LN and bias, this chunk's q, k, v and gate)
#if LF_SEER_SM89 && LF_SEER_SM89_FUSE_GIN && defined(LF_AF3_MAIN_TU)
          seer_sm89::FuseScope seerFuseScope3(seerFuse128, scale);
#endif
#if LF_GIN8H_SEER_SM12 && LF_GRIDIN8H_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
          BlackwellFuseScope bwFuseScope3(bwSeerFuse12, scale * LOG2E);
#endif
          gridIn128(pair, pre, qkvg, qkvgOut, n, 0, pairs, tr, Wh(wb), bias, heads, stride, tr && swapBias, kv8, gateBias,
                    wideIn(pairs), vt8, r0 * n, r0 * n + prs
#if LF_VSMOOTH_SM89
                    , sm89VCorr
#endif
                    );
        } else {
#if LF_SEER_SM89 && LF_SEER_SM89_FUSE_GIN && defined(LF_AF3_MAIN_TU)
          seer_sm89::FuseScope seerFuseScope4(seerFuse128, scale);
#endif
#if LF_GIN8H_SEER_SM12 && LF_GRIDIN8H_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
          BlackwellFuseScope bwFuseScope4(bwSeerFuse12, scale * LOG2E);
#endif
          gridIn128(pair, pre, qkvg, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr, 0, 0, false, kv8, gateBias, wideIn(prs), vt8
#if LF_VSMOOTH_SM89
                         , 0, SIZE_MAX, sm89VCorr
#endif
                         );
        }
#endif
        fl90::GATE_OUT.wantGatherE8 = whole && !f8 && PAIR16 && (!outBias || gridbias90::enabled()) && fl90::GATE_OUT.want && fl90::GATE_OUT.in &&
                                      fl90::GATE_OUT.k8 && fl90::GATE_OUT.q8 && (lfmath::allowApprox() || gout90::ggE8F32On()) &&
                                      gout90::canConsumeGatherE8(n, tr, outBias != nullptr, gateBias != nullptr);
        fl90::GATE_OUT.gatherE8 = false;
#if LF_ROWCOL8 || LF_ROWCOL16
#if LF_ROWCOL8
        fl90::E8_BUF_ONLY = false;
        const bool useRowCol8Buf = !tr && whole && !lean && !f8 && PAIR16 && MASK_ALL_ONES && !FLASH_QHI && !FLASH_QLO &&
                                   gout90::ROWCOL8.want && fl90::rowCol8WillWriteE8(n, heads, D, rows);
        if (gout90::ROWCOL8.want && !useRowCol8Buf) gout90::ROWCOL8 = {};
#else
        constexpr bool useRowCol8Buf = false;
#endif
#if LF_ROWCOL16
        const bool useRowCol16Buf = !useRowCol8Buf && !tr && whole && !lean && !f8 && PAIR16 && MASK_ALL_ONES && !FLASH_QHI && !FLASH_QLO &&
                                    gout90::ROWCOL16.want;
        if (gout90::ROWCOL16.want && !useRowCol16Buf) gout90::ROWCOL16 = {};
#else
        constexpr bool useRowCol16Buf = false;
#endif
        half* gathered =
#if LF_GRID_STRIP12_HOST
            stripActive ? reinterpret_cast<half*>(stripPlan->arena + stripPlan->offGath) :
#endif
            useRowCol8Buf
            ? reinterpret_cast<half*>(scratch<uint8_t>("gridrow.gathered", pairs * (size_t)Wd))
            : scratch<half>(useRowCol16Buf ? "gridrow16.gathered" : "grid.gathered", std::min(R, (size_t)n) * n * Wd);
#if LF_ROWCOL8
        if (useRowCol8Buf) fl90::E8_BUF_ONLY = true;
#endif
#else
        half* gathered = scratch<half>("grid.gathered", std::min(R, (size_t)n) * n * Wd);
#endif
#if LF_O16_BYTES
        const bool o16b = whole && !f8 && PAIR16 && fl90::GATE_OUT.want && fl90::GATE_OUT.in && !fl90::GATE_OUT.k8 && !fl90::GATE_OUT.q8 && C == 128 && Wd == 128 &&
                          gout90::canConsumeO16(n, tr, outBias != nullptr, gateBias != nullptr);
#if LF_O16_BYTES == 1
        fl90::GATE_OUT.wantGatherE8 = fl90::GATE_OUT.wantGatherE8 || o16b;
#endif
#endif
        bool pagedRow = false;
        const bool q8 = GRID_Q8.done, lines = GRID_Q8.lines;
        if (compactLinesActive && (!q8 || !lines)) {
          fprintf(stderr, "grid attention: compact LINES requested but producer did not honor LINES (fail-closed, q8=%d lines=%d n=%d r0=%zu rows=%zu)\n",
                  (int)q8, (int)lines, n, r0, rows);
          lfExit(1);
        }
#if LF_GRID_QG_PACK
        const bool qgPack = q8 && GRID_Q8.qgPack;
        // Post-launch guard ensuring buffer layout matched the kernel that wrote qkvgOut.
        if (wantQgPack && f8 && !qgPack
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
            && !mla8Done
#endif
           ) {
          fprintf(stderr, "grid attention: packed Q8+Gate16 requested but producer did not honor LF_GRID_QG_PACK\n");
          lfExit(1);
        }
#endif
        GRID_Q8 = GridQ8{};
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        if (mla8Done) {
          pair_mla::launchFlash8hBfwMla(mlaQ8, mlaG16, kv8, vt8, bias, stride, gathered,
                                        n, (n + 63) / 64 * 64, heads, rows, n >= 3500 ? 4 : 0,
                                        pair_mla::ovfDev(), STREAM
#if LF_VSMOOTH_SM89
                                        , sm89VCorr
#endif
                                        );
          CK(cudaGetLastError());
        } else if (mla16Done) {
          // The fused row path can bypass launchGridIn16Mla and its usage flag.
          fl90::PV_HACC_USED = true;
          pair_mla::launchFg2r16Mla(qkvgOut, bias, stride, gathered, n, heads, scale, rows,
                                    n >= 3500 ? 4 : FA2_SW_SMALL, pair_mla::ovfDev(), STREAM);
          CK(cudaGetLastError());
        } else
#endif
#if LF_TRIATTN_CROSSQK_S2
        if (crossQkPacked128) {
          // Producer (canArm128) verified approxAllowed(2), ccAllowed, !hasQBias, and !FLASH_QHI && !FLASH_QLO.
          if (!crossqk_s2::runPacked32<half>(qkvgOut, bias, stride, gathered, n, heads, rows))
            lfFailJob("crossqk_s2: packed C=128 consumer declined 3*Wd buffer");
        } else
#endif
#if LF_GRID_LINES
        if (lines) flash8LinesRun(qkvgOut, kv8, vt8, bias, stride, gathered, n, heads, rows);
        else
#endif
        if (f8) {
#if LF_GRID_QG_PACK
          if (!stripActive && !(fusedRowGinG8 && r0 == 0 && prs == pairs) &&
              (size_t)prs * (vtDone ? (size_t)Wd : (size_t)(2 * Wd)) > kv8AllocBytes) {
            fprintf(stderr, "grid attention: grid.kv8 (%zu B) smaller than required (%zu B, vtDone=%d)\n",
                    kv8AllocBytes, (size_t)prs * (vtDone ? (size_t)Wd : (size_t)(2 * Wd)), (int)vtDone);
            lfExit(1);
          }
#endif
#if LF_SEER_SM89 && defined(LF_AF3_MAIN_TU)
          seer_sm89::Scope seerSm89Arm8(seer_sm89::SPARSE_PASS && fl90::pairformerSparseEligible(pre.c_str()) && lfmath::allowApprox() &&
                                         fp8Attn() && gridFp8Approx(128, n) && (heads & 3) == 0 &&
                                         !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED && MASK_ALL_ONES && !FLASH_QHI && !FLASH_QLO, (int)r0);
#endif
#if LF_GATHER128_PAGE_SM89 && LF_GRID_QG_PACK && !LF_VSMOOTH_SM89 && !LF_SEER_SM89 && defined(LF_AF3_MAIN_TU)
          // Opt-in for 142-SM Ada, 128-channel pairs at 768 to 1,536 tokens: run the FP8 row attention and its output
          // projection 72 grid rows at a time, each page into the start of gathered, instead of once over all rows:
          // the projection reads a page right after it is written. The last page takes the remainder (72 to 143
          // rows), so no page falls under a kernel's block-count floor and all pages take the kernel the whole
          // range takes.
          if (!tr && whole && PAIR16 && heads == 4 && qgPack && !lines && vtDone && vt8 && kv8 &&
              n >= 768 && n <= 1536 && !g128I8 && MASK_ALL_ONES && !sparseAllowed() &&
              !FLASH_QHI && !FLASH_QLO && !fl90::GATE_OUT.in && into(pair) == pair &&
#if LF_GATE_OUT_SM12
              !go12::GATE_OUT12.in &&
#endif
              ccOf() == 89 && gemm16Sms() == 142) {
            const size_t nk = ((size_t)n + 63) / 64 * 64;
            for (size_t start = 0; start < rows;) {
              const size_t count = rows - start < 144 ? rows - start : 72;
              const size_t first = start * n;
              flash8Run(qkvgOut + first * (3 * Wd / 2), kv8 + first * Wd, vt8 + start * nk * Wd,
                        bias, stride, gathered, n, heads, count, scale, nullptr, -1, true, true, true, true
#if LF_VSMOOTH_SM100
                        , nullptr
#endif
                        , approxGrid);
              gridOut128(gathered, pre + ".outputProjection", into(pair), n, first, count * n, false, outBias);
              start += count;
            }
            pagedRow = true;
          } else
#endif
          {
            flash8Run(qkvgOut, kv8, vtDone ? vt8 : kv8 + prs * Wd, bias, stride, gathered, n, heads, rows, scale, nullptr, -1, vtDone, true, q8
#if LF_GRID_QG_PACK
              , qgPack
#endif
#if LF_VSMOOTH_SM89
              , sm89VCorr
#endif
#if LF_VSMOOTH_SM100
              , sm100VCorrUsed
#endif
              , approxGrid
#if (LF_FL8_SP_SEER_SM12 || LF_FL8_SP_SEER_SM100) && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
              , (bwAlign && fl90::GATE_OUT.sparseOk && r0 % bwAlign == 0 &&
                 (rows % bwAlign == 0 || r0 + rows == (size_t)ghi)) ? (int)r0 : -1
#endif
              );
          }
#if LF_SEER_SM89 && defined(LF_AF3_MAIN_TU)
          seer_sm89::clearFused();
#endif
        }
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
        else if (spWide128 && !q8 && !fl90::GATE_OUT.in
#if LF_GATE_OUT_SM12
                 && !go12::GATE_OUT12.in
#endif
                 && (R >= (size_t)n || R % sparsegrid80::WIDE_RB == 0) &&
                 r0 % sparsegrid80::WIDE_RB == 0 && (rows % sparsegrid80::WIDE_RB == 0 || r0 + rows == (size_t)ghi) &&
                 sparsegrid80::eligibleWide(ccOf(), n, heads, D, rows, sp80Pre)) {
          if (gridWideBias.launch(qkvgOut, bias, stride, gathered, n, heads, R, r0, rows, scale, false)) {
            fl90::PV_HACC_USED = true;
            CK(cudaGetLastError());
          } else {
            flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, tr, scale);
          }
        } else if (lfmath::allowApprox() && !q8 && (MASK_ALL_ONES || !mask) && !fl90::GATE_OUT.in
#if LF_GATE_OUT_SM12
                 && !go12::GATE_OUT12.in
#endif
                 && !(LF_SPARSE_GRID80_QB16 && (spWide128 || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD))
                 && (!LF_SPARSE_GRID80_QB16 || (rows % sparsegrid80::RB == 0 || r0 + rows == (size_t)ghi))
                 && !mg::splitting(pair) && r0 % sparsegrid80::RB == 0 && sparsegrid80::eligible(ccOf(), n, heads, D, rows, sp80Pre)) {
          char* spMeta = scratch<char>("grid.sp.meta", sparsegrid80::metaBytes(n, rows));
          const size_t spBiasElems = sparsegrid80::biasSelElements(n, rows);
          half* spBias = spBiasElems ? scratch<half>("grid.sp.pbsel", spBiasElems) : nullptr;
          if (LF_SPARSE_GRID80_QB16) fl90::PV_HACC_USED = true;
#if LF_SPARSE_GRID80_RECALL
          // Measurement only. Option 2 of the three WARP set out and the one KITE named: the actual
          // destination immediately before this attention adds to it, with into(pair) resolved HERE,
          // at the caller, since a parallel pair update redirects the row pass elsewhere.
          sparsegrid80::RECALL_DEST = sparsegrid80::RecallDest{
              into(pair), Wh(pre + ".outputProjection"), outBias,
              n, C, (int)r0, tr, PAIR16, true};
#endif
          sparsegrid80::launch(qkvgOut, bias, stride, gathered, n, rows, scale, spMeta, spBias,
                               LF_SPARSE_GRID80_QB16 ? fl90::pvOvfDev() : nullptr, STREAM);
          CK(cudaGetLastError());
        }
#endif
#if LF_TRIBG16 && defined(LF_AF3_MAIN_TU)
        else if (lfmath::allowApprox() && !q8 && (MASK_ALL_ONES || !mask) && !fl90::GATE_OUT.in
#if LF_GATE_OUT_SM12
                 && !go12::GATE_OUT12.in
#endif
                 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !mg::splitting(pair) &&
                 tribg16::eligible(ccOf(), n, heads, D, rows, pre.c_str())) {
          char* tbWork = scratch<char>("grid.tribg16", tribg16::workspaceBytes(n, rows));
          if (tribg16::launch(qkvgOut, bias, stride, gathered, n, r0, rows, scale, tbWork, STREAM)) {
            CK(cudaGetLastError());
          } else {
            flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, tr, scale);
          }
        }
#endif
#if LF_TRILSE16 && defined(LF_AF3_MAIN_TU)
        else if (approxAllowed(2) && lfmath::allowApprox() && !q8 && (MASK_ALL_ONES || !mask) && !fl90::GATE_OUT.in
#if LF_GATE_OUT_SM12
                 && !go12::GATE_OUT12.in
#endif
                 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !mg::splitting(pair) &&
                 trilse16::eligible(ccOf(), n, heads, D, rows, pre.c_str())) {
          char* tlWork = scratch<char>("grid.trilse16", trilse16::workspaceBytes(n, heads, rows), false);
          cudaError_t tlErr = cudaSuccess;
          if (tlWork && trilse16::launch(qkvgOut, bias, stride, gathered, n, heads, r0, rows, scale,
                                         nullptr, trilse16::CHAIN_FLOOR, tlWork, STREAM, &tlErr)) {
            CK(cudaGetLastError());
          } else {
            CK(tlErr);
            flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, tr, scale);
          }
        }
#endif
        else {
#if LF_CHERNOFF32_SEER && defined(LF_AF3_MAIN_TU)
          chernoff32_seer::Scope ch32Arm128(chernoff32_seer::SPARSE_PASS && fl90::pairformerSparseEligible(pre.c_str()) && lfmath::allowApprox() &&
                                            D == 32 && !q8 && (MASK_ALL_ONES || !mask) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED && !FLASH_QHI && !FLASH_QLO, (int)r0);
#endif
          flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, tr, scale);
        }
#if LF_GIN8H_SEER_SM12 && LF_GRIDIN8H_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64 && defined(LF_AF3_MAIN_TU)
        BW_SELECTOR.clearFused();
#endif
#if LF_ROWCOL8
        if (fl90::E8_BUF_ONLY) {
          fl90::E8_BUF_ONLY = false;
          if (!fl90::GATE_OUT.gatherE8) {
            fprintf(stderr, "grid attention: e8BufOnly buffer did not receive E8 gathered output (n=%d)\n", n);
            lfExit(1);
          }
        }
#endif
#if LF_O16_BYTES == 2
        if (o16b && fl90::GATE_OUT.att) {
          static LF_TLS half* o8 = nullptr; static LF_TLS size_t room = 0; static LF_TLS bool o8Hook = false;
          if (!o8Hook) { FORGET_HOOKS.push_back([] { if (o8) { CK(lfFree(o8)); o8 = nullptr; room = 0; } }); o8Hook = true; }
          if (prs * 128 > room) {
            if (o8) { CaptureRelaxed scope; CK(lfFree(o8)); o8 = nullptr; room = 0; }
            CK(keptMalloc(&o8, prs * 128)); room = prs * 128;
            fprintf(stderr, "o16b: the attention's output stored as bytes, n %d\n", n);
          }
          fl90::o16bPack(gathered, reinterpret_cast<uint8_t*>(o8), prs * 8, STREAM);
          gathered = o8; fl90::GATE_OUT.gatherE8 = true;
        }
#endif
        if (gout90::FUSE_GIN.want) {
          if (!tr && whole && fl90::GATE_OUT.want && fl90::GATE_OUT.att && !f8 && PAIR16 && (!outBias || gridbias90::enabled())) {
            gout90::FUSE_GIN.out = qkvgOut;
            gout90::FUSE_GIN.bias = bias;
            gout90::FUSE_GIN.stride = stride;
          } else {
            gout90::FUSE_GIN.want = false;
#if LF_ROWCOL8
            gout90::ROWCOL8 = {};
#endif
#if LF_ROWCOL16
            gout90::ROWCOL16 = {};
#endif
          }
        }
        bool outFused80 = pagedRow;
#if LF_GOUT_TRANS8H_SM12 && defined(LF_AF3_MAIN_TU)
        if (!fl90::GATE_OUT.in && into(pair) == pair && tr && C == 128 && Wd == 128 && !g128I8 &&
            gout_trans8h_ada::FUSE.want && gout_trans8h_ada::FUSE.sm12
#if LF_GATE_OUT_SM12
            && (!go12::GATE_OUT12.in || go12::GATE_OUT12.att)
#endif
        ) {
          const half* Wout = Wh(pre + ".outputProjection");
#if LF_GATE_OUT_SM12
          const bool makeGate = go12::GATE_OUT12.att;
          const half* WqG = makeGate ? go12::GATE_OUT12.Wq : nullptr;
          const float* gmG = makeGate ? go12::GATE_OUT12.gamma : nullptr;
          const float* btG = makeGate ? go12::GATE_OUT12.beta : nullptr;
          const float* qbG = makeGate ? go12::GATE_OUT12.qb : nullptr;
          const bool gateOk = !makeGate || (WqG && gmG && btG &&
              ((((uintptr_t)WqG | (uintptr_t)gmG | (uintptr_t)btG) & 15) == 0) &&
              (!qbG || (((uintptr_t)qbG & 7) == 0)));
#else
          const bool makeGate = false;
          const half* WqG = nullptr;
          const float* gmG = nullptr;
          const float* btG = nullptr;
          const float* qbG = nullptr;
          const bool gateOk = true;
#endif
          if (gateOk &&
              ((((uintptr_t)gathered | (uintptr_t)Wout | (uintptr_t)pair |
                 (uintptr_t)gout_trans8h_ada::FUSE.lnScale | (uintptr_t)gout_trans8h_ada::FUSE.lnOffset |
                 (uintptr_t)gout_trans8h_ada::FUSE.W1t | (uintptr_t)gout_trans8h_ada::FUSE.W2h) & 15) == 0) &&
              (!outBias || (((uintptr_t)outBias & 15) == 0))) {
#if LF_GOUT_TRANS8H_HEADS_SM12
            if (LF_TRANS_HEADS && gout_trans8h_ada::FUSE.doneRows == 0 && !gout_trans8h_ada::FUSE.hOut &&
                TRANS_HEADS.arm && TRANS_HEADS.rows == (size_t)n * n && !TRANS_HEADS.made) {
              TRANS_HEADS.arm();
              if (TRANS_HEADS.scale && TRANS_HEADS.offset && TRANS_HEADS.w && TRANS_HEADS.out &&
                  ((((uintptr_t)TRANS_HEADS.scale | (uintptr_t)TRANS_HEADS.offset | (uintptr_t)TRANS_HEADS.w) & 15) == 0)) {
                gout_trans8h_ada::FUSE.hScale = TRANS_HEADS.scale;
                gout_trans8h_ada::FUSE.hOffset = TRANS_HEADS.offset;
                gout_trans8h_ada::FUSE.Wh = TRANS_HEADS.w;
                gout_trans8h_ada::FUSE.hOut = TRANS_HEADS.out;
              }
            }
#endif
            gout_trans8h_ada::launchSm12(makeGate, gathered, Wout, outBias, WqG, gmG, btG, qbG, pair,
                                         gout_trans8h_ada::FUSE.lnScale, gout_trans8h_ada::FUSE.lnOffset,
                                         gout_trans8h_ada::FUSE.W1t, gout_trans8h_ada::FUSE.W2h,
                                         n, r0, rows, gout_trans8h_ada::FUSE.I, gout_trans8h_ada::FUSE.s1,
                                         gout_trans8h_ada::FUSE.pvOvf,
                                         gout_trans8h_ada::FUSE.hScale, gout_trans8h_ada::FUSE.hOffset,
                                         gout_trans8h_ada::FUSE.Wh, gout_trans8h_ada::FUSE.hOut,
                                         STREAM);
            gout_trans8h_ada::FUSE.doneRows += rows * (size_t)n;
            outFused80 = true;
#if LF_GATE_OUT_SM12
            if (makeGate) { go12::GATE_OUT12.out = true; }
#endif
          }
        }
#endif
#if LF_MXFP8_TRANS_SM12 && LF_GOUT_MX8TR_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        if (!outFused80 && !fl90::GATE_OUT.in && into(pair) == pair && tr && C == 128 && Wd == 128 && !g128I8 &&
            mx8tr12::GOUT_FUSE.want
#if LF_GATE_OUT_SM12
            && (!go12::GATE_OUT12.in || go12::GATE_OUT12.att)
#endif
        ) {
          const half* Wout = Wh(pre + ".outputProjection");
#if LF_GATE_OUT_SM12
          const bool makeGate = go12::GATE_OUT12.att;
          const half* WqG = makeGate ? go12::GATE_OUT12.Wq : nullptr;
          const float* gmG = makeGate ? go12::GATE_OUT12.gamma : nullptr;
          const float* btG = makeGate ? go12::GATE_OUT12.beta : nullptr;
          const float* qbG = makeGate ? go12::GATE_OUT12.qb : nullptr;
          const bool gateOk = !makeGate || (WqG && gmG && btG &&
              ((((uintptr_t)WqG | (uintptr_t)gmG | (uintptr_t)btG) & 15) == 0) &&
              (!qbG || (((uintptr_t)qbG & 7) == 0)));
#else
          const bool makeGate = false;
          const half* WqG = nullptr;
          const float* gmG = nullptr;
          const float* btG = nullptr;
          const float* qbG = nullptr;
          const bool gateOk = true;
#endif
          if (gateOk &&
              ((((uintptr_t)gathered | (uintptr_t)Wout | (uintptr_t)pair |
                 (uintptr_t)mx8tr12::GOUT_FUSE.lnScale | (uintptr_t)mx8tr12::GOUT_FUSE.lnOffset |
                 (uintptr_t)mx8tr12::GOUT_FUSE.wimg) & 15) == 0) &&
              (!outBias || (((uintptr_t)outBias & 15) == 0))) {
#if LF_GOUT_MX8TR_HEADS_SM12
            if (LF_TRANS_HEADS && LF_MXFP8_TRANS_HEADS && mx8tr12::GOUT_FUSE.doneRows == 0 && !mx8tr12::GOUT_FUSE.hOut &&
                TRANS_HEADS.arm && TRANS_HEADS.rows == (size_t)n * n && !TRANS_HEADS.made) {
              TRANS_HEADS.arm();
              if (TRANS_HEADS.scale && TRANS_HEADS.offset && TRANS_HEADS.w && TRANS_HEADS.out &&
                  ((((uintptr_t)TRANS_HEADS.scale | (uintptr_t)TRANS_HEADS.offset | (uintptr_t)TRANS_HEADS.w) & 15) == 0)) {
                mx8tr12::GOUT_FUSE.hScale = TRANS_HEADS.scale;
                mx8tr12::GOUT_FUSE.hOffset = TRANS_HEADS.offset;
                mx8tr12::GOUT_FUSE.Wh = TRANS_HEADS.w;
                mx8tr12::GOUT_FUSE.hOut = TRANS_HEADS.out;
              }
            }
#endif
            fl90::PV_HACC_USED = true;
            const mx8tr12::Heads hd{mx8tr12::GOUT_FUSE.hScale, mx8tr12::GOUT_FUSE.hOffset,
                                    mx8tr12::GOUT_FUSE.Wh, mx8tr12::GOUT_FUSE.hOut};
            mx8tr12::launchGout(makeGate, gathered, Wout, outBias, WqG, gmG, btG, qbG, pair,
                                mx8tr12::GOUT_FUSE.lnScale, mx8tr12::GOUT_FUSE.lnOffset,
                                mx8tr12::GOUT_FUSE.wimg,
                                n, r0, rows, mx8tr12::GOUT_FUSE.I, mx8tr12::GOUT_FUSE.pvOvf,
                                hd.out ? &hd : nullptr, STREAM);
            CK(cudaGetLastError());
            mx8tr12::GOUT_FUSE.doneRows += rows * (size_t)n;
            outFused80 = true;
#if LF_GATE_OUT_SM12
            if (makeGate) { go12::GATE_OUT12.out = true; }
#endif
          }
        }
#endif
#if LF_GRID_STRIP12_HOST
        if (stripActive && !tr && stripPlan->fuseBias2) {
          if (into(pair) != pair || !go12::GATE_OUT12.att || !lines ||
              !goutgin12::tryRunStrip(*stripPlan, gathered, Wh(pre + ".outputProjection"), go12::GATE_OUT12.Wq,
                                      go12::GATE_OUT12.gamma, go12::GATE_OUT12.beta, go12::GATE_OUT12.qb, outBias,
                                      pair, bias, n, (int)r0, (int)rows, heads, stride, &stripPlan->bias2Zeroed)) {
            fprintf(stderr, "grid.strip12: tryRunStrip failed after row commit check (fail-closed, n=%d r0=%zu rows=%zu)\n",
                    n, r0, rows);
            lfExit(1);
          }
          outFused80 = true;
          go12::GATE_OUT12.out = true;
          stripPlan->stripDoneRows += rows;
        }
#endif
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        if (!outFused80 && !fl90::GATE_OUT.in && into(pair) == pair && !tr && whole && !fusedGin && !g128I8 &&
            C == 128 && Wd == 128 && f8 && vtDone && go12::GATE_OUT12.att && goutgin12::FUSE.want) {
          if (goutgin12::tryRun(gathered, Wh(pre + ".outputProjection"), go12::GATE_OUT12.Wq,
                                go12::GATE_OUT12.gamma, go12::GATE_OUT12.beta, go12::GATE_OUT12.qb, outBias,
                                pair, qkvgOut, kv8, vt8, bias, n, heads, stride)) {
            CK(cudaGetLastError());
            outFused80 = true;
            go12::GATE_OUT12.out = true;
          }
        }
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        if (!outFused80 && !fl90::GATE_OUT.in && into(pair) == pair && !tr && whole &&
            (!fusedGin || (consumedRowGin8h12 && go12::GATE_OUT12.in)) && !g128I8 &&
            C == 128 && Wd == 128 && f8 && vtDone && !q8 && !lines &&
#if LF_GRID_QG_PACK
            !qgPack && qStrideRun == (size_t)(4 * Wd) &&
#endif
            go12::GATE_OUT12.att && goutgin8h12::FUSE.want) {
          if (goutgin8h12::tryRun(gathered, Wh(pre + ".outputProjection"), go12::GATE_OUT12.Wq,
                                  go12::GATE_OUT12.gamma, go12::GATE_OUT12.beta, go12::GATE_OUT12.qb, outBias,
                                  pair, qkvgOut, kv8, vt8, bias, n, heads, stride)) {
            CK(cudaGetLastError());
            outFused80 = true;
            go12::GATE_OUT12.out = true;
          }
        }
#endif
#if (LF_GOUT_TRANS8H_SM12 || (LF_MXFP8_TRANS_SM12 && LF_GOUT_MX8TR_SM12 && !LF_PAIR_FP16)) && defined(LF_AF3_MAIN_TU)
        if (!outFused80 && !fl90::GATE_OUT.in && into(pair) == pair
#else
        if (!fl90::GATE_OUT.in && into(pair) == pair
#endif
#if LF_GATE_OUT_SM12
            && !go12::GATE_OUT12.att
#endif
        ) {
#if LF_GOUT_TRANS8H_ADA && defined(LF_AF3_MAIN_TU)
          if (tr && C == 128 && Wd == 128 && !g128I8 && gout_trans8h_ada::FUSE.want) {
            const half* Wout = Wh(pre + ".outputProjection");
            if ((((uintptr_t)gathered | (uintptr_t)Wout | (uintptr_t)pair | (uintptr_t)gout_trans8h_ada::FUSE.W1t | (uintptr_t)gout_trans8h_ada::FUSE.W2h) & 15) == 0 &&
                (!outBias || ((uintptr_t)outBias & 15) == 0)) {
#if LF_GOUT_TRANS8H_HEADS_ADA
              if (LF_TRANS_HEADS && gout_trans8h_ada::FUSE.doneRows == 0 && !gout_trans8h_ada::FUSE.hOut &&
                  TRANS_HEADS.arm && TRANS_HEADS.rows == (size_t)n * n && !TRANS_HEADS.made) {
                TRANS_HEADS.arm();
                if (TRANS_HEADS.scale && TRANS_HEADS.offset && TRANS_HEADS.w && TRANS_HEADS.out &&
                    ((((uintptr_t)TRANS_HEADS.scale | (uintptr_t)TRANS_HEADS.offset | (uintptr_t)TRANS_HEADS.w) & 15) == 0)) {
                  gout_trans8h_ada::FUSE.hScale = TRANS_HEADS.scale;
                  gout_trans8h_ada::FUSE.hOffset = TRANS_HEADS.offset;
                  gout_trans8h_ada::FUSE.Wh = TRANS_HEADS.w;
                  gout_trans8h_ada::FUSE.hOut = TRANS_HEADS.out;
                }
              }
              gout_trans8h_ada::launch(gathered, Wout, outBias, pair,
                                       gout_trans8h_ada::FUSE.lnScale, gout_trans8h_ada::FUSE.lnOffset,
                                       gout_trans8h_ada::FUSE.W1t, gout_trans8h_ada::FUSE.W2h,
                                       n, r0, rows, gout_trans8h_ada::FUSE.I, gout_trans8h_ada::FUSE.s1,
                                       gout_trans8h_ada::FUSE.pvOvf,
                                       gout_trans8h_ada::FUSE.hScale, gout_trans8h_ada::FUSE.hOffset,
                                       gout_trans8h_ada::FUSE.Wh, gout_trans8h_ada::FUSE.hOut, STREAM);
#else
              gout_trans8h_ada::launch(gathered, Wout, outBias, pair,
                                       gout_trans8h_ada::FUSE.lnScale, gout_trans8h_ada::FUSE.lnOffset,
                                       gout_trans8h_ada::FUSE.W1t, gout_trans8h_ada::FUSE.W2h,
                                       n, r0, rows, gout_trans8h_ada::FUSE.I, gout_trans8h_ada::FUSE.s1,
                                       gout_trans8h_ada::FUSE.pvOvf, STREAM);
#endif
              gout_trans8h_ada::FUSE.doneRows += rows * (size_t)n;
              outFused80 = true;
            }
          }
#endif
          if (!outFused80 && !tr && whole && !f8 && !vtDone && pairfuse80::FUSE_GOUT_GIN.want)
            outFused80 = pairfuse80::runGoutGin(gathered, Wh(pre + ".outputProjection"), outBias, pair, qkvgOut, bias, n, heads, stride);
          else if (!outFused80 && tr && C == 128 && Wd == 128 && pairfuse80::FUSE_TRANS.want) {
            const int cc = ccOf();
            if (LF_TRANS_HEADS && LF_TRANS_HEADS_SM80 && cc >= 80 && cc < 89 &&
                pairfuse80::FUSE_TRANS.doneRows == 0 && !pairfuse80::FUSE_TRANS.hOut &&
                TRANS_HEADS.arm && TRANS_HEADS.rows == (size_t)n * n && !TRANS_HEADS.made && pairfuse80::canRunGoutTrans()) {
              TRANS_HEADS.arm();
              pairfuse80::FUSE_TRANS.hScale = TRANS_HEADS.scale;
              pairfuse80::FUSE_TRANS.hOffset = TRANS_HEADS.offset;
              pairfuse80::FUSE_TRANS.Wh = TRANS_HEADS.w;
              pairfuse80::FUSE_TRANS.hOut = TRANS_HEADS.out;
            }
            outFused80 = pairfuse80::runGoutTrans(gathered, Wh(pre + ".outputProjection"), outBias, pair,
                                                 [&] { return transitionW1Tiles<false>(pairfuse80::FUSE_TRANS.W1, 128, pairfuse80::FUSE_TRANS.I, 16); },
                                                 n, r0, rows);
          }
        }
        if (outFused80) {}
        else if (g128I8) grid128_80::runOut(gathered, pre, outBias, into(pair), n, r0 * n, prs, tr);
        else if (!tr && !PAIR16 && !outBias) linear<half, float>(gathered, into(pair) + r0 * n * C, prs, Wd, C, pre + ".outputProjection", false, 1.f);
        else if (r0 == 0 && prs == pairs && C == 128 && Wd == 128 &&
                 gridOutSets<128>(gathered, Wh(pre + ".outputProjection"), outBias, into(pair), n, 0, prs, tr)) {}
        else gridOut128(gathered, pre + ".outputProjection", into(pair), n, r0 * n, prs, tr, outBias);
#if LF_SPARSE_GRID80_RECALL
        // The projection has now written. Hold what it actually added at the sampled positions
        // against what the diagnostic predicted - the one check that tests the weight layout, the
        // pair index, the gate and the sparse recomputation together, instead of inferring them.
        // KITE: without this the check runs on a launch that recorded nothing - under RECALL=2
        // it bumped the checked count while no positions had been sampled at all.
        if (sparsegrid80::RECALL_DEST.on && sparsegrid80::RECALL_DEST.sampled &&
            !outFused80 && C == 128) {
          const int nqb = (n + sparsegrid80::QB - 1) / sparsegrid80::QB;
          sparsegrid80::recallCheck(into(pair), PAIR16, n, C, (int)r0, tr, nqb, outBias, STREAM);
        }
        sparsegrid80::RECALL_DEST.on = false;
#endif
        if (fl90::GATE_OUT.in && !fl90::GATE_OUT.out) { fprintf(stderr, "grid attention: gin90 wrote no gate and no kernel after it made one\n"); lfExit(1); }
        fl90::GATE_OUT = fl90::GateOut{};
#if LF_ROWCOL8
        fl90::E8_BUF_ONLY = false;
#endif
#if LF_GATE_OUT_SM12
        if (go12::GATE_OUT12.in && (!go12::GATE_OUT12.att || !go12::GATE_OUT12.out)) {
          fprintf(stderr, "grid attention: gridInK wrote no gate and %s\n", go12::GATE_OUT12.att ? "gridOutGK did not make it" : "the attention read one");
          lfExit(1);
        }
        go12::GATE_OUT12 = go12::GateOut12{};
#endif
      }
#if LF_GRID_STRIP12_HOST
      if (stripActive && !tr && stripPlan->fuseBias2) {
        if (stripPlan->stripDoneRows != (size_t)n) {
          fprintf(stderr, "grid.strip12: incomplete row bias2 (%zu != %d)\n", stripPlan->stripDoneRows, n);
          lfExit(1);
        }
        stripPlan->bias2Done = true;
      }
      if (stripActive && tr && lean) {
        releaseScratch({ "grid.strip12", "grid.bias2" });
        stripPlan->arena = nullptr;
        stripPlan->bias2 = nullptr;
      }
#endif
      // (on a card short of room given back: the next triangle's blocks size themselves by what is free)
#if LF_ROWCOL8 || LF_ROWCOL16
      if (lean) releaseScratch({ "grid.qkvg", "grid.gathered", "gridrow.gathered", "gridrow16.gathered", "grid.kv8", "attn.vt8", "grid.sp." });
#else
      if (lean) releaseScratch({ "grid.qkvg", "grid.gathered", "grid.kv8", "attn.vt8", "grid.sp." });
#endif
#if defined(LF_TRIATTN_CROSSQK_SM80) && LF_TRIATTN_CROSSQK_SM80
      if (lean) releaseScratch({ "crossqk." });
#endif
      if (mg::splitting(pair)) mg::exchange(tr, n, C, PAIR16 ? 2 : 4, n, 1);
      return;
    }
  }
  // On a card short of room the LayerNorm'd pair is not kept: it is per pair position, so the bias pass and
  // each chunk's q/k/v/gate take it again from the pair (a column chunk gathered transposed first). In
  // place that is safe: a row chunk writes only its own rows, a column chunk only its own columns, and the
  // bias is all taken before any is written.
  const bool streamNorm = shortPair(pairs, C);
  // (a Hopper card at 256 channels: gin256.cuh makes the bias and each chunk's q, k, v and gate from the pair itself - no normed
  // copy, no bias layout pass, no transposed gather, no GEMM)
  bool g256 = false, gw90 = false;
  const bool rawBias = M.flag("trunk.dialect.bf16TriAttBias");     // (its bias is rounded before it is laid out: the raw one is wanted)
#if (LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16) && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    const bool hasOutBias = hasW(pre + ".outputProjectionBias");
    if (ada::tryGridInWide16Ada(PAIR16, C, Wd, D, heads, n, pairs, rawBias, MASK_ALL_ONES, hasOutBias,
                                RESIDUAL_UNTRANSPOSED, mg::splitting(pair), GRID_JOIN.want)) {
      unsigned* const ovfA16 = fl90::pvOvfDev();      // (allocated at the model's load, af3.cu)
      if (ovfA16) {
        const std::string wbName = pre + ".pairBiasProjection";
        const float *lnSA = W(pre + ".actNormScale"), *lnOA = W(pre + ".actNormOffset");
        fl90::PV_HACC_USED = true;
        const int strideA = gridBiasStride(n);
        const int nkA = (n + 63) / 64 * 64;
        half* biasA = scratch<half>("grid.bias", (size_t)heads * n * strideA);
        half* qgA = scratch<half>("grid.adaQg", pairs * 2 * (size_t)C);
        uint8_t* k8A = scratch<uint8_t>("grid.adaK8", pairs * (size_t)C);
        uint8_t* vt8A = scratch<uint8_t>("attn.vt8", (size_t)n * (size_t)C * (size_t)nkA);
        P16* g16A = scratch<P16>("grid.gathered", pairs * (size_t)Wd);
        const float* gateBiasA = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        const bool didGridWa = gridwa::runCompact(pre, C, pair, lnSA, lnOA, Wh(wbName), gateBiasA,
                                                  qgA, k8A, vt8A, biasA, n, heads, strideA, tr, tr && swapBias, ovfA16);
#else
        constexpr bool didGridWa = false;
#endif
        if (!didGridWa) {
          const std::string qkvgName = qkvgWeight(pre, C, Wd, true);
          const half* WqA = Wh(qkvgName);
          CK(cudaMemsetAsync(biasA, 0, (size_t)heads * n * strideA * 2, STREAM));
          constexpr bool qkvF32A = LF_TRIATTN_ADA_FP16IN != 0;
          ada::launchGridInWide16Ada(qkvF32A, C, pair, lnSA, lnOA,
                                     WqA, Wh(wbName), gateBiasA, qgA, k8A, vt8A, biasA, n, heads, strideA,
                                     0u, (unsigned)pairs, tr, tr && swapBias, 0u, (unsigned)pairs, ovfA16, STREAM);
        }
        const int swA = n >= 3500 ? 4 : 0;
#if LF_TRIATTN_ADA_F32
        if (ada::F32_READY) {
          const int swF32 = n >= 3500 ? 4 : -1;
          ada_f32::launchFlash8AdaF32(tr, qgA, k8A, vt8A, biasA, strideA, g16A,
                                      n, nkA, heads, (size_t)n, 1.f / sqrtf((float)D), swF32, ovfA16, STREAM);
        } else
#endif
        {
          const int rrA = ada::pickFlash8hRR(n, heads, (size_t)n);
          const bool fmaA = (rrA == 4);
          ada::launchFlash8hAdaV2(tr, rrA, fmaA, qgA, k8A, vt8A, biasA, strideA, g16A,
                                  n, nkA, heads, (size_t)n, 1.f / sqrtf((float)D), swA, ovfA16, STREAM);
        }
        linear<P16, P16>(g16A, reinterpret_cast<P16*>(into(pair)), pairs, Wd, C, pre + ".outputProjection", false, 1.f);
        return;
      }
    }
  }
#endif
#if LF_TRIATTN_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    const bool hasOutBias = hasW(pre + ".outputProjectionBias");
    if (ada::tryGridInWide8H16(PAIR16, C, Wd, D, heads, n, pairs, rawBias, MASK_ALL_ONES, hasOutBias,
                               RESIDUAL_UNTRANSPOSED, mg::splitting(pair), GRID_JOIN.want)) {
      static LF_TLS unsigned* ovfA = nullptr;
      if (!ovfA && !capturingNow()) ovfA = fl90::pvOvfDev();
      if (ovfA) {
        const std::string qkvgName = qkvgWeight(pre, C, Wd, true);
        const std::string wbName = pre + ".pairBiasProjection";
        const half* WqA = Wh(qkvgName);
        const float *lnSA = W(pre + ".actNormScale"), *lnOA = W(pre + ".actNormOffset");
        const ada::PackedQkvE4* w8 = (C == 256)
            ? ada::getPackedQkvE4<256>(pre + "|" + qkvgName, WqA, lnSA, lnOA)
            : ada::getPackedQkvE4<384>(pre + "|" + qkvgName, WqA, lnSA, lnOA);
        if (w8) {
          fl90::PV_HACC_USED = true;
          const int strideA = gridBiasStride(n);
          const int nkA = (n + 63) / 64 * 64;
          half* biasA = scratch<half>("grid.bias", (size_t)heads * n * strideA);
          half* qgA = scratch<half>("grid.adaQg", pairs * 2 * (size_t)C);
          uint8_t* k8A = scratch<uint8_t>("grid.adaK8", pairs * (size_t)C);
          uint8_t* vt8A = scratch<uint8_t>("attn.vt8", (size_t)n * (size_t)C * (size_t)nkA);
          P16* g16A = scratch<P16>("grid.gathered", pairs * (size_t)Wd);
          const float* gateBiasA = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
          CK(cudaMemsetAsync(biasA, 0, (size_t)heads * n * strideA * 2, STREAM));
          ada::launchGridInWide8H16(C, pair, lnSA, lnOA,
                                    w8->w8, WqA, w8->inv[0], w8->inv[1], w8->inv[2],
                                    Wh(wbName), gateBiasA, qgA, k8A, vt8A, biasA, n, heads, strideA,
                                    0u, (unsigned)pairs, tr, tr && swapBias, 0u, (unsigned)pairs, ovfA, STREAM);
          const int rrA = ada::pickFlash8hRR(n, heads, (size_t)n);
          const bool fmaA = (rrA == 4);
          const int swA = n >= 3500 ? 4 : 0;
          ada::launchFlash8hAdaV2(tr, rrA, fmaA, qgA, k8A, vt8A, biasA, strideA, g16A,
                                  n, nkA, heads, (size_t)n, 1.f / sqrtf((float)D), swA, ovfA, STREAM);
          linear<P16, P16>(g16A, reinterpret_cast<P16*>(into(pair)), pairs, Wd, C, pre + ".outputProjection", false, 1.f);
          return;
        }
      }
    }
  }
#endif
  // (...short of room too: it needs no normed copy at all and already takes its rows a chunk, so the chunked LayerNorm and
  // GEMM the short-of-room path ran instead - and the f16 keys and queries flash90 then had to take - were the whole of
  // Protenix-2's fall from 1.52x of main at 2,048 tokens to 1.31x at 3,072 on a GH200. AF3_G256_STREAM=0 for that path)
  static const bool g256Stream = true;
  // Select the producer before sizing the chunks. A different row budget during
  // capture must not send this weight through a new packer for the first time.
#ifndef LF_G256_W90
#define LF_G256_W90 1
#endif
#ifndef LF_G256_4X4
#define LF_G256_4X4 1        // (the 4 x 4 kernel on 256 channels' eight 32-wide heads, Protenix-2's; Chai-1's are 64 wide)
#endif
#ifndef LF_GRID_PACK
#define LF_GRID_PACK 1
#endif
#ifndef LF_GRID_PACK_CHUNKS
#define LF_GRID_PACK_CHUNKS 0   // Hopper --fp8 --approx chunked grid passes pack their own keys and values (V8T=2 attention). 1: 320 channels, 2: also 448. Mol-1 2,000 tokens: -11.4% (1), -13.4% (2). Peak up 34 MiB. Output bytes change.
#endif
  if constexpr (std::is_same_v<T, half>) {
    const bool packs256 = LF_G256_W90 && C == tri90::CZ && heads * 32 == C && D == 32 && fp8TriHopper() && MASK_ALL_ONES &&
                          (lfmath::allowApprox() || (LF_GRID_PACK && LF_G256_4X4 && fl90::vsmoothWideOn() &&
                           !flashRegStaged() && !FLASH_QHI && !hasW(pre + ".outputProjectionBias"))) &&
                          fl90::gated4x4VScale(n, heads, D) != 1.f && ginw90::use(C, 4 * Wd, pairs, heads);
#if LF_P2_GIN256_HACC
    const bool p2Hacc256 = C == tri90::CZ && heads * 32 == C && D == 32 && !fp8TriHopper() &&
                           ginw90::use(C, 4 * Wd, pairs, heads);
    g256 = !rawBias && C == tri90::CZ && !packs256 && !p2Hacc256 && (!streamNorm || g256Stream) && !mg::splitting(pair) && tri90::gridIn256Use(4 * Wd, pairs, heads);
#else
    g256 = !rawBias && C == tri90::CZ && !packs256 && (!streamNorm || g256Stream) && !mg::splitting(pair) && tri90::gridIn256Use(4 * Wd, pairs, heads);
#endif
#if LF_CHAI_GIN256_HACC
    if (g256 && heads == 4 && D == 64 && !fp8TriHopper() && ginw90::use(C, 4 * Wd, pairs, heads)
#if LF_FLASH64_4X2
        && fl90::d64f16VScale(n, heads) == 1.f
#endif
#if LF_BILINEAR_QK_D32 != 0
        && !live::isQk32Layer(pre)
#endif
    ) g256 = false;
#endif
    gw90 = !rawBias && !g256 && (!streamNorm || g256Stream) && !mg::splitting(pair) && ginw90::use(C, 4 * Wd, pairs, heads);
  }
  const bool gFused = g256 || gw90;
  if (!gFused) fl90::GATE_OUT = fl90::GateOut{};
#if LF_PAIR_ROW90
  if (tr && bridge && !gw90) bridge->finish(pair, C);
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
  if (toutw90::DEFER_GIN8.done && (tr || !gw90 || g256 || C != 320)) toutw90::flushDeferGin8(STREAM);
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
  if (ginw90::DEFER_GIN16.done && (tr || !gw90 || g256 || (C != 320 && !((LF_TOUTW16_384 & 2) && C == 384)))) ginw90::DEFER_GIN16.flush(STREAM);
#endif
  // (--fp8 on an A100, a bf16 pair of 256 to 512 channels: the LayerNorm, q, k, v, gate and the bias heads on the INT8 tensor cores -
  // gridi8.cuh - read from the pair in the attention's own order: no normed copy written, none gathered for the column direction.
  // Each chunk reads its own rows or columns of the live pair, which only that chunk writes)
#ifndef LF_GRID_I8
#define LF_GRID_I8 1
#endif
  bool g80I8 = false, i8In = false;
  unsigned* ovf80 = nullptr;
  if constexpr (std::is_same_v<T, half>) {
    if (!rawBias && !gFused && !mg::splitting(pair) && !GRID_JOIN.want &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && grid80::canRunI8(C, Wd, heads, pairs)) {
      ovf80 = fl90::pvOvfDev();      // (allocated at the model's load, af3.cu: a graph's capture and a later job choose alike)
      if (grid80::prepareI8(pre, C, Wd, heads, pairs, tr)) {
        g80I8 = true;
        fl90::PV_HACC_USED = true;
      }
    }
    i8In = !g80I8 && LF_GRID_I8 && !rawBias && !gFused && gi8::width(C) && PAIR16 && heads <= 16 && (4 * Wd) % 32 == 0 && !mg::splitting(pair) &&
           !GRID_JOIN.want && int8Asked() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&      // (its half stores report nothing: not in a rerun)
           gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;       // (a pair that fills the card with its blocks)
             return smHolds(gi8::minBlocks<CW>(), gi8::smem<CW>()) && gi8::fills<CW>(pairs); });
  }
  const bool anyI8 = g80I8 || i8In;
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  bool gridWaFull = false;
  if constexpr (std::is_same_v<T, half>) {
    gridWaFull = !rawBias && !gFused && !anyI8 && !mg::splitting(pair) && !GRID_JOIN.want &&
                 (!tr || !RESIDUAL_UNTRANSPOSED || into(pair) != pair) &&
                 gridwa::canFull(pre, pair, n, C, Wd, heads, pairs);
  }
#else
  constexpr bool gridWaFull = false;
#endif
#if LF_GRIDIN16_TC5
  grid16_80::WideBuffers<T> wide16;
#endif
  bool g16Fused = false;
  if constexpr (std::is_same_v<T, half>) {
#if LF_GRIDIN16_TC5
    const bool ready = !rawBias && !gFused && !anyI8 && !gridWaFull && !mg::splitting(pair) && !GRID_JOIN.want &&
                       grid16_80::prepareGrid16(pre, n, C, Wd, heads, pairs);
    // Check the actual chunk buffer before skipping LN and qkvgWeight. The
    // stock path also uses vector accesses and may be cold during capture.
    if (ready && ccOf() == 100 && !wide16.prepare(pair, pre, n, C, heads, gridBiasStride(n)))
      lfFailJob("tc5gridwide: invalid grid buffers for " + pre);
    g16Fused = ready;
#else
    g16Fused = !rawBias && !gFused && !anyI8 && !gridWaFull && !mg::splitting(pair) && !GRID_JOIN.want &&
               grid16_80::prepareGrid16(pre, n, C, Wd, heads, pairs);
#endif
  }
  const bool anyFused80 = anyI8 || g16Fused;
  const unsigned char* wq8 = nullptr;
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  bool f8w12Active = false;
  bool f8w12FuseBias = false;
  if constexpr (std::is_same_v<T, half>) {
    f8w12Active = !rawBias && !gFused && !anyFused80 && !gridWaFull && !mg::splitting(pair) && !GRID_JOIN.want &&
                  (!tr || !RESIDUAL_UNTRANSPOSED || into(pair) != pair) &&
                  f8w12::eligibleStatic(pre, pair, n, C, Wd, heads, D, tr,
                                        hasW(pre + ".outputProjectionBias"), !(MASK_ALL_ONES || !mask));
  }
#else
  constexpr bool f8w12Active = false;
#endif
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
  bool mx8PairIn = false;
#if LF_MXFP8_GRID_BIAS_SM12
  bool mx8FuseBias = false;
#elif LF_MPFA12_SM12
  constexpr bool mx8FuseBias = false;  // MPFA can still use the separately prepared bias.
#endif
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
  const bool qk32CompactCtx =
      LF_GRID_DIRECT && std::is_same_v<T, half> && std::is_same_v<P16, __nv_bfloat16> &&
      !f8w12Active && !rawBias && !gFused && !anyFused80 && !gridWaFull && !mg::splitting(pair) && !GRID_JOIN.want &&
      !hasW(pre + ".outputProjectionBias") && MASK_ALL_ONES && !FLASH_QHI && !flashRegStaged() &&
      !fp8Phase90() && D == 64 && heads == 4 && C == 256 && Wd == 256 &&
      n >= fg2r64_sm12::BK32_MIN_N && (size_t)n >= flashGrid2RDirectMinRows(n, heads, D) &&
      (!tr || !RESIDUAL_UNTRANSPOSED || into(pair) != pair);
#else
  constexpr bool qk32CompactCtx = false;
#endif
  if constexpr (std::is_same_v<T, half>) {
    mx8PairIn = !f8w12Active && !rawBias && !gFused && !anyFused80 && !gridWaFull && !mg::splitting(pair) && !GRID_JOIN.want &&
                (!tr || !RESIDUAL_UNTRANSPOSED || into(pair) != pair) &&
                mx8g12::canPairIn(pre, pair, n, C, Wd, heads, pairs, qk32CompactCtx);
  }
#else
  constexpr bool mx8PairIn = false;
#endif
#if LF_GRIDIN16_TMA_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  gridin16sm12::PackedPair gi16TmaPack{};
  bool gi16Tma = false;
  bool gi16FuseBias = false;
  if constexpr (std::is_same_v<T, half>) {
    gi16Tma = !f8w12Active && !rawBias && !gFused && !anyFused80 && !gridWaFull && !mx8PairIn &&
              !mg::splitting(pair) && !GRID_JOIN.want &&
              (!tr || !RESIDUAL_UNTRANSPOSED || into(pair) != pair) &&
              gridin16sm12::prepare(pre, pair, n, C, Wd, heads,
                                    hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr,
                                    gi16TmaPack);
  }
#else
  constexpr bool gi16Tma = false;
  constexpr bool gi16FuseBias = false;
#endif
#if LF_TOUTW90_GIN8
  if (toutw90::DEFER_GIN8.done && (!gFused || tr || g256 || !std::is_same_v<T, half> || C != 320)) {
    toutw90::flushDeferGin8(STREAM);
  }
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
  if (ginw90::DEFER_GIN16.done && (!gFused || tr || g256 || !std::is_same_v<T, half> || (C != 320 && !((LF_TOUTW16_384 & 2) && C == 384)))) {
    ginw90::DEFER_GIN16.flush(STREAM);
  }
#endif
  T* norm = streamNorm || gFused || anyFused80 || mx8PairIn || f8w12Active || gridWaFull || gi16Tma ? nullptr : scratch<T>("grid.norm", pairs * C);
  int stride = gridBiasStride(n);
  constexpr bool fast = std::is_same_v<T, half>;
  T* bias =
#if LF_GRIDIN16_TC5
      wide16.bias ? wide16.bias :
#endif
      scratch<T>("grid.bias", (size_t)heads * n * stride);
  float* raw = i8In ? scratch<float>("grid.rawbias", pairs * heads) : nullptr;      // (the forms below that write no bias of their own ask for it)
  bool headMajor = false, normTransposed = false, biasFused = false;
#if LF_MPFA12_SM12 && LF_MXFP8_GRID_BIAS_SM12 && defined(LF_AF3_MAIN_TU)
  bool mpfaFuseBias = false;
#endif
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
#if LF_MOL1_F8L128_SM12 && !LF_PAIR_FP16 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
  bool mol1F8Static = false;
#endif
  if constexpr (std::is_same_v<T, half>) {
    if (mx8PairIn) {
#if LF_MOL1_F8L128_SM12 && !LF_PAIR_FP16 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
      {
        // Decide the packing format once per job shape, before free memory
        // can affect bias fusion or the number of rows in a chunk.
        const bool cOk = (!LF_WIDE_F8_MODELS_SM12 &&
                          (C == 320 || (LF_MXFP8_GRID_1PBIG_448_SM12 && C == 448)))
#if LF_WIDE_F8L128_SM12
                         || (C > 0 && C == mx8g12::jobF8Width && Wd == C)
#endif
                         ;
        const float f8Scale = 1.f / sqrtf((float)D);
        mol1F8Static = cOk && ccOf() == 120 && fp8Tensor() && approxAllowed(2) && lfmath::allowApprox() &&
                       !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !wideE8Attn(n, C) && PAIR16 &&
                       std::isfinite(f8Scale) && f8Scale > 0.f &&
                       D == 32 && Wd == heads * D && heads >= (((LF_WIDE_F8L128_SM12 & 1) && C == 256) ? 8 : 9) && heads <= 16 && (C != 320 || heads <= 12) &&
                       n >= 400 && n <= INT_MAX - 63 && !hasW(pre + ".outputProjectionBias") && (MASK_ALL_ONES || !mask) &&
                       !GRID_JOIN.want && !FLASH_QHI && !FLASH_QLO &&
                       bias && (((uintptr_t)bias) & 15u) == 0 && stride >= n && (stride & 7) == 0 &&
                       (Wd & 31) == 0 && (size_t)Wd * 65u <= 49152u &&
                       (!tr || RESIDUAL_UNTRANSPOSED || LF_GRID_DIRECT);
      }
#endif
#if LF_MXFP8_GRID_BIAS_SM12
#if LF_MOL1_F8L128_SM12 && !LF_PAIR_FP16 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
      const bool wideF8Bias = mol1F8Static && (((LF_WIDE_F8L128_SM12 & 1) && C == 256) || ((LF_WIDE_F8L128_SM12 & 2) && C == 384));
#endif
#if LF_MPFA12_SM12
      if (mpfa12::staticPriority()) {
        const bool canFb =
#if LF_MOL1_F8L128_SM12 && !LF_PAIR_FP16 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
            (wideF8Bias || !mol1F8Static) &&
#endif
            mx8g12::canFuseBias(pre, C, heads, n, stride, bias);
        const bool mpfaStatic = allowMpfa && !gFused && !anyFused80 && !gridWaFull &&
                                mpfaGridStaticEligible(pre, pair, n, C, Wd, heads, D, stride) && canFb;
        // Yield mx8FuseBias to mpfaStatic regardless of shortPair so 96 GB and 32 GB select the same path.
        mx8FuseBias = !mpfaStatic && !shortPair(pairs, C) && (LF_LNH_MOL1 || (C != 320 && C != 448)) && canFb;
        mpfaFuseBias = mpfaStatic && mx8g12::mpfaWholeFits(n, C, Wd, heads);
      } else
#endif
      {
        // (not on a card short of room: there the rows a chunk takes, and with them this choice, follow the free memory)
#if LF_MOL1_F8L128_SM12 && !LF_PAIR_FP16 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
        mx8FuseBias = (wideF8Bias || !mol1F8Static) && !shortPair(pairs, C) && (LF_LNH_MOL1 || (C != 320 && C != 448)) && mx8g12::canFuseBias(pre, C, heads, n, stride, bias);
#else
        mx8FuseBias = !shortPair(pairs, C) && (LF_LNH_MOL1 || (C != 320 && C != 448)) && mx8g12::canFuseBias(pre, C, heads, n, stride, bias);
#endif
#if LF_MPFA12_SM12
        mpfaFuseBias = allowMpfa && !mx8FuseBias && LF_GRID_DIRECT && approxAllowed(2) && lfmath::allowApprox() &&
            mpfa12::MODEL_ON && !mpfa12::IN_CONF_HEAD && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
            ccOf() == 120 && C == 512 && Wd == 512 && heads == 8 && D == 64 &&
            PAIR16 && !hasW(pre + ".outputProjectionBias") && MASK_ALL_ONES && !FLASH_QHI && !mg::splitting(pair) &&
            !gFused && !anyFused80 && !gridWaFull && !GRID_JOIN.want && !RESIDUAL_UNTRANSPOSED &&
            (size_t)n >= flashGrid2RDirectMinRows(n, heads, D) &&
            n > 0 && n <= 4096 && (stride & 7) == 0 && mx8g12::canFuseBias(pre, C, heads, n, stride, bias) &&
            mx8g12::mpfaWholeFits(n, C, Wd, heads) &&
            mpfa12::ready(STREAM) && mpfa12::producerReady(STREAM);
#endif
      }
#if LF_MPFA12_SM12
      if (mpfaFuseBias) {
        biasFused = true;
      } else
#endif
      if (mx8FuseBias) {
        biasFused = true;
      } else
#endif
      {
        biasFused = lnNormHeads(pair, nullptr, nullptr, pairs, C, heads, pre, 0,
                                bias, n, stride, tr && swapBias, LOG2E);
      }
      if (!biasFused) {
        mx8PairIn = false;
#if LF_MOL1_F8L128_SM12 && !LF_PAIR_FP16 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
        mol1F8Static = false;
#endif
        if (!streamNorm) norm = scratch<T>("grid.norm", pairs * C);
      }
    }
  }
#endif
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    if (f8w12Active) {
      if (bias && (((uintptr_t)bias) & 15u) == 0 && stride >= n && (stride & 7) == 0 && !wideE8Attn(n, C)) {
        f8w12FuseBias = !shortPair(pairs, C);
        if (f8w12FuseBias) {
          biasFused = true;
        } else {
          biasFused = lnNormHeads(pair, nullptr, nullptr, pairs, C, heads, pre, 0,
                                  bias, n, stride, tr && swapBias, LOG2E);
        }
      }
      if (!biasFused) {
        f8w12Active = false;
        f8w12FuseBias = false;
        if (!streamNorm) norm = scratch<T>("grid.norm", pairs * C);
      }
    }
  }
#endif
  if (mx8PairIn || f8w12Active) {
    // Bias already prepared or owned by the selected input projection.
  } else
#if LF_GRIDIN16_TMA_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if (gi16Tma) {
    gi16FuseBias = true;
    biasFused = true;
  } else
#endif
  if (gridWaFull) {
    biasFused = true;
  } else if (gFused || g80I8 || g16Fused) {
  } else if (i8In) {
    const std::string qk = qkvgWeight(pre, C, Wd, true), wb = paddedColumns(pre + ".pairBiasProjection", C, heads, 16);
    gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;
      wq8 = i8Packed(pre + ".gi8", gi8::packedBytes<CW>(4 * Wd), [&](unsigned char* d) { gi8::pack<CW>(Wh(qk), 4 * Wd, Wh(wb), d); });
      return 0; });
  } else if (!streamNorm) {
    if constexpr (std::is_same_v<T, half>) {
      normTransposed = tr;
      biasFused = !rawBias && lnNormHeads(pair, norm, nullptr, pairs, C, heads, pre, normTransposed ? n : 0,
                              bias, n, stride, tr && swapBias, LOG2E);
      headMajor = biasFused;
      normTransposed = normTransposed && headMajor;
    }
    if (!headMajor) {
      raw = scratch<float>("grid.rawbias", pairs * heads);
      lnPairRows<T>(pair, 0, norm, pairs, C, pre + ".actNormScale", pre + ".actNormOffset");
      linear<T, float>(norm, raw, pairs, C, heads, pre + ".pairBiasProjection");
    }
  } else {
    if constexpr (std::is_same_v<T, half>) {
      if (LF_GRID_DIRECT && !rawBias)
        biasFused = lnNormHeads(pair, nullptr, nullptr, pairs, C, heads, pre, 0,
                                bias, n, stride, tr && swapBias, LOG2E);
    }
    if (!biasFused) {
      raw = scratch<float>("grid.rawbias", pairs * heads);
      size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
      T* lnc = scratch<T>("grid.normChunk", per * C);
      for (size_t r0 = 0; r0 < pairs; r0 += per) {
        size_t r = std::min(per, pairs - r0);
        if (PAIR16) lnPairRows<T>(pair, r0, lnc, r, C, pre + ".actNormScale", pre + ".actNormOffset");   // (a bf16 pair)
        else layerNorm2<float, T>(pair + r0 * C, lnc, r, C, pre + ".actNormScale", pre + ".actNormOffset");
        linear<T, float>(lnc, raw + r0 * heads, r, C, heads, pre + ".pairBiasProjection");
      }
    }
  }
  // helixfold3 adds its triangle attention's pair bias in bfloat16 whatever the run's precision (colabfold-jax
  // BF16_TRI_ATT_PAIR_BIAS: HelixFold3's Attention casts nonbatched_bias to bf16), so the bias is rounded so first
  if (M.flag("trunk.dialect.bf16TriAttBias")) roundBf16K<<<blocks(pairs * heads), 256, 0, STREAM>>>(raw, pairs * heads);
  auto layBias = [&] {
    if (headMajor)
      layoutBias<true>(raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);
    else
      layoutBias<false>(raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);
  };
  if (!gFused && !anyFused80 && !biasFused) layBias();      // (the INT8 form's raw bias comes with its first chunk's launch)
  bool g80F16 = false;
  if constexpr (std::is_same_v<T, half>)
    g80F16 = !gFused && !anyFused80 && !mx8PairIn && !f8w12Active && !gridWaFull && !gi16Tma && !mg::splitting(pair) && grid80::prepareF16(pre, C, Wd, pairs);
  std::string qkvg = (g80I8 || g80F16 || g16Fused || gridWaFull) ? std::string() : qkvgWeight(pre, C, Wd, true);
  const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
  const float* outBias = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
  size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
  // as many rows a chunk (up to max(256, 512K / n)) as what is free allows, as the fused form's: 64M elements is 31 rows
  // at 8,300 tokens, the template stack's attention 1,072 launches a pass, and capping at 256 split n = 261 (5CAJ, Wd 256)
  // into 256 + 5 rows and OpenDDE's n = 522 structural subtokens into 256 + 256 + 10 rows (protenix2 trunk 747.8 -> 704.3 ms,
  // opendde trunk 1288.2 -> 1228.1 ms, intellifold2 trunk 1937.3 -> 1891.9 ms)
  const bool wide8 = std::is_same_v<T, half> && !gFused && !anyFused80 && D == 32 && PAIR16 && !outBias && MASK_ALL_ONES && !GRID_JOIN.want &&
                     !FLASH_QHI && wideE8Attn(n, C);
  // (wide8: k and v in e4m3 and v again transposed, and the output projection's own rows)
  const size_t minDirectRows = (std::is_same_v<T, half> && !wide8 && PAIR16 && !outBias && MASK_ALL_ONES)
    ? flashGrid2RDirectMinRows(n, heads, D) : SIZE_MAX;
  const bool directOut = (size_t)n >= minDirectRows;
  const bool needAct = !mx8PairIn && !f8w12Active && !gridWaFull && !gi16Tma && ((streamNorm && !gFused && !anyFused80) || (tr && !streamNorm && !normTransposed && !gFused && !anyFused80));
  const size_t perRowFull = (size_t)n * (5 * Wd * sizeof(T) + C * (sizeof(T) + 8) + (wide8 ? 3 * Wd + 2 * C : 0));
  const size_t perRowDirect = (size_t)n * (5 * Wd * sizeof(T) + (needAct ? C * sizeof(T) : 0));
  size_t perRow = (LF_GRID_DIRECT && directOut) ? perRowDirect : perRowFull;
  size_t spWidePerRow = 0, spWideFixed = 0;
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && defined(LF_AF3_MAIN_TU)
#if LF_FL_SP_CONF != 0
  const char* const sp80WidePre = sp_conf::amperePre(pre.c_str(), C, heads, D);
#else
  const char* const sp80WidePre = pre.c_str();
#endif
  const bool spWide = std::is_same_v<T, half> && lfmath::allowApprox() && !wide8 && PAIR16 && !outBias &&
                      (!tr || RESIDUAL_UNTRANSPOSED || LF_GRID_DIRECT) &&
                      MASK_ALL_ONES && !GRID_JOIN.want && !mg::splitting(pair) &&
                      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                      sparsegrid80::eligibleWide(ccOf(), n, heads, D, n, sp80WidePre);
  if (spWide) {
    spWidePerRow = sparsegrid80::bytesPerRowWide(n, heads);
    perRow += spWidePerRow;
    spWideFixed = sparsegrid80::fixedBytesWide(n, heads);
  }
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
  const bool spWideSafe = !spWide && std::is_same_v<T, half> && lfmath::allowApprox() && !wide8 && PAIR16 && !outBias &&
                          (!tr || RESIDUAL_UNTRANSPOSED || LF_GRID_DIRECT) &&
                          MASK_ALL_ONES && !GRID_JOIN.want && !mg::splitting(pair) &&
                          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                          sg80_wide_safe::eligibleCall(ccOf(), n, C, heads, D, (size_t)n, pre.c_str());
  if (spWideSafe) {
    spWidePerRow = sparsegrid80::bytesPerRowWideSafe(n, heads, sg80_wide_safe::STATE.nkKeep);
    perRow += spWidePerRow;
    spWideFixed = sparsegrid80::fixedBytesWideSafe(n, heads, sg80_wide_safe::STATE.nkKeep);
  }
#endif
#endif
#if LF_SPARSE_GRID80_D64 && defined(LF_AF3_MAIN_TU)
  const bool spD64 = std::is_same_v<T, half> && lfmath::allowApprox() && !wide8 && PAIR16 && !outBias &&
                     (!tr || RESIDUAL_UNTRANSPOSED || LF_GRID_DIRECT) &&
                     MASK_ALL_ONES && !GRID_JOIN.want && !mg::splitting(pair) &&
                     !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                     sparsegrid80_d64::eligible(ccOf(), n, heads, D, n, pre.c_str());
  if (spD64) {
    spWidePerRow = sparsegrid80_d64::bytesPerRow(n, heads);
    perRow += spWidePerRow;
    spWideFixed = sparsegrid80_d64::fixedBytes(n, heads);
  }
#endif
  // (a tail chunk below minDirectRows falls back from flashGrid2RDirect to grid.out16 while the prior chunk's larger
  // qkvg/gathered buffers stay in scratch; reserve that worst-case tail out16 buffer up front)
  const size_t tailOutReserve = (LF_GRID_DIRECT && directOut && minDirectRows > 1)
    ? (minDirectRows - 1) * (size_t)n * C * sizeof(T) : 0;
  // (the joined pair of attentions writes both halves of one gathered tensor, so it wants every row in one chunk: under the
  // cap below that ended at 724 tokens, 2^19 pairs)
  bool mpfaWhole = false;
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
  if (allowMpfa && !GRID_JOIN.want && std::is_same_v<T, half> && LF_GRID_DIRECT && directOut && approxAllowed(2) && lfmath::allowApprox() &&
      mpfa12::MODEL_ON && !mpfa12::IN_CONF_HEAD && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      ccOf() == 120 && C == 512 && Wd == 512 && heads == 8 && D == 64 && PAIR16 && !outBias &&
      MASK_ALL_ONES && !FLASH_QHI && !mg::splitting(pair) && mx8PairIn && !mx8FuseBias &&
      n > 0 && n <= 4096 && (stride & 7) == 0 && mx8g12::mpfaWholeFits(n, C, Wd, heads) &&
      mpfa12::ready(STREAM) && mpfa12::producerReady(STREAM)) {
    mpfaWhole = true;
  }
#endif
  size_t maxR = (GRID_JOIN.want || mpfaWhole) ? (size_t)n : shortPair(pairs, C) ? 256 : std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
#if !defined(LF_GRID_WHOLE) || LF_GRID_WHOLE
  if (LF_GRID_DIRECT && directOut && PAIR16 && !outBias && MASK_ALL_ONES && !shortPair(pairs, C) && perRow * n <= cardBytes() / 5) maxR = n;
#endif
  // (a Hopper card's fused form: a column direction with every row in one chunk writes its output where the pair wants it,
  // for the one GEMM into the pair, where a part of the rows took an f16 output, its own GEMM and a scatter - OpenDDE and Mol-1
  // above 724 tokens. Held to a fifth of the card, about 1,440 tokens at 384 channels on 80 GB)
#ifndef LF_GRID_WHOLE
#define LF_GRID_WHOLE 1
#endif
  constexpr bool gridWhole = LF_GRID_WHOLE;
  if (gridWhole && gFused && PAIR16 && !outBias && MASK_ALL_ONES && !shortPair(pairs, C) && perRow * n <= cardBytes() / 5) maxR = n;
  // (the INT8 form holds no normed copy: the whole pair a chunk where it fits, so the column direction keeps its direct output)
  // (when streamNorm is set, grid80::runI8 still holds no grid.norm/rawbias/act — allow up to n rows when
  // leverRows and <= cardBytes()/4 permit, releasing grid.qkvg/grid.gathered right after gridAttention so
  // triangle/pairTransition retain full VRAM headroom)
  if (anyFused80 && !streamNorm) maxR = n;
#ifndef LF_GRID80_STREAM_WHOLE
#define LF_GRID80_STREAM_WHOLE 1
#endif
  const bool g80StreamWhole = LF_GRID80_STREAM_WHOLE && g80I8 && streamNorm && !GRID_JOIN.want && !capturingNow() &&
                              perRow * (size_t)n <= cardBytes() / 4;
  const bool g16StreamWhole = LF_GRIDIN16_STREAM_WHOLE && g16Fused && streamNorm && !GRID_JOIN.want && !capturingNow() &&
                              perRow * (size_t)n <= cardBytes() / 4;
  const bool anyStreamWhole = g80StreamWhole || g16StreamWhole;
#if LF_GRID90_STREAM_WHOLE_MODELS
  // One gate for both the row budget and the release. The whole pass can change output bytes.
  // At 2,200 on H100 the 448-channel grid remained chunked. It can
  // fit at other lengths. Keep that grid and the ordinary budget unchanged.
  // R35 measures mode 4 above 1,440 tokens. Apply that limit to the lift and
  // the release alike. Below it, shortPair can still be true when memory is tight.
  const bool g90Whole = GRID90_STREAM_WHOLE_MODEL && fp8TriHopper() && approxAllowed(2) &&
                        gFused && PAIR16 && !outBias && MASK_ALL_ONES &&
                        (LF_GRID90_STREAM_WHOLE_MODELS != 4 ||
                         (n > 1440 && streamNorm && !GRID_JOIN.want && gw90 && C == 320 && Wd == 320));
#endif
  // (asked once for the two: the second reuses the buffers the first took, which the free memory no longer shows)
  const size_t baseSpare = spareKept(cardBytes(), 16) + spWideFixed;
#if LF_FL64_SEER_H8 && defined(LF_AF3_MAIN_TU)
  const bool spD64H8Align = std::is_same_v<T, half> && D == 64 && heads == 8 && hopperKernels() &&
                            fl90::SPARSE_PASS && lfmath::allowApprox() &&
                            fl90::pairformerSparseEligible(pre.c_str()) &&
                            seer::metaDevD64().maxH >= 8;
#endif
#if LF_GRIDIN16_TC5
  if (wide16.rows) R = wide16.rows;  // already budgeted before committing to the producer
  else
#endif
  if (GRID_JOIN.want && GRID_JOIN.rows) R = GRID_JOIN.rows;
  else {
    // (anyStreamWhole: every row in one chunk or the chunks there were without it - a size between the two left a last chunk
    // of a few rows, which another kernel computes)
    if (anyStreamWhole && leverRows("grid.rows", perRow, n, baseSpare + tailOutReserve) >= (size_t)n) maxR = n;
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
    if (mpfaWhole && mx8g12::mpfaWholeRowsFit(n, C, Wd, heads, othersReserved("grid.rows") + baseSpare + tailOutReserve)) {
      R = (size_t)n;
    } else {
      mpfaWhole = false;
      const size_t levR = leverRows("grid.rows", perRow, maxR, baseSpare + tailOutReserve);
      R = std::max<size_t>(R, std::min<size_t>(n, levR));
    }
#else
    const size_t levR = leverRows("grid.rows", perRow, maxR, baseSpare + tailOutReserve);
    if (mpfaWhole && levR >= (size_t)n) {
      R = (size_t)n;
    } else {
      mpfaWhole = false;
      R = std::max<size_t>(R, std::min<size_t>(n, levR));
    }
#endif
    // (small-R fallback: if every chunk is below minDirectRows, every chunk allocates grid.out16; re-budget with out16)
    if (LF_GRID_DIRECT && directOut && R < minDirectRows) {
      const size_t perRowFb = perRowDirect + (size_t)n * C * sizeof(T) + spWidePerRow;
      R = std::min<size_t>(R, std::max<size_t>(1, leverRows("grid.rows", perRowFb, maxR, baseSpare)));
    }
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && defined(LF_AF3_MAIN_TU)
    if (spWide && R < (size_t)n && R > (size_t)sparsegrid80::WIDE_RB) R -= R % sparsegrid80::WIDE_RB;
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
    if (spWideSafe && R < (size_t)n && R > (size_t)sparsegrid80::WIDE_RB) R -= R % sparsegrid80::WIDE_RB;
#endif
#endif
#if LF_SPARSE_GRID80_D64 && defined(LF_AF3_MAIN_TU)
    if (spD64 && R < (size_t)n && R > (size_t)sparsegrid80_d64::D64_RB) R -= R % sparsegrid80_d64::D64_RB;
#endif
#if LF_FL64_SEER_H8 && defined(LF_AF3_MAIN_TU)
    if (spD64H8Align) R = seer_d64::alignChunkRowsDown(R, n);
#endif
#if LF_FLASH64_V8T_LONG
    // Only the whole pair takes the packed D=64 route. Keep the original row budget for chunks,
    // which may need a separate output and a scatter in the column direction.
    if (R < (size_t)n && gridWhole && g256 && PAIR16 && !outBias && MASK_ALL_ONES && heads == 4 && D == 64 &&
        n > 2047 && fp8TriHopper() && !flashRegStaged() && !FLASH_QHI && fl90::use(n, n) &&
        fl90::d64v8Takes(n, heads) && !shortPair(pairs, C)) {
      const size_t packedRow = (size_t)n * 5 * Wd * sizeof(T);
      if (packedRow * n <= cardBytes() / 5 && leverRows("grid.rows", packedRow, n, baseSpare + tailOutReserve) >= (size_t)n)
        R = n;
    }
#endif
#if LF_GRID90_STREAM_WHOLE_MODELS
    // Hopper gFused (gw90/g256) never allocates grid.norm, grid.rawbias, or grid.act;
    // its whole-pass scratch is grid.qkvg (4*Wd) + grid.gathered/g8 (<=Wd).
    // Keep the original row budget for chunks; only lift to the whole pass when all n rows fit.
    if (R < (size_t)n && g90Whole) {
      const size_t g90PerRow = (size_t)n * (5 * Wd * sizeof(T));
      const bool g90StreamOk = streamNorm && !GRID_JOIN.want && !capturingNow() &&
                               g90PerRow * (size_t)n <= cardBytes() / 4;
#if LF_GRID90_STREAM_WHOLE_MODELS == 4
      // Mol-1's eager narrow trunk only. The direct FP8 output below uses one byte per
      // element. Keep the original two-byte allowance plus Q padding, page rounding
      // and the row moments. Do not resize a slot owned by a graph or a live bridge.
      const size_t extra = 128u * 4 * Wd * sizeof(T) + 2 * pages::PAGE + pairs * sizeof(float2);
      if (g90StreamOk && SCRATCH_DIRECT && !SCRATCH_TALLY && !SCRATCH_NS && SLOT_CAPTURED.empty() &&
          !strcmp(MEM_PHASE, "trunk") && D == 32 && pairs <= (size_t)INT_MAX &&
          !flashRegStaged() && !FLASH_QHI && fl90::use(n, n) &&
#if LF_PAIR_ROW90
          !bridge &&
#endif
          leverRows("grid.rows", g90PerRow, n, baseSpare + tailOutReserve + extra) >= (size_t)n) {
        // A budget is not an allocation. Secure both actual slots before any producer runs.
        // On refusal keep the original R. The loop asks for the same names and sizes.
        T* q = scratch<T>("grid.qkvg", (pairs + 128) * 4 * Wd, false);
        if (q && scratch<uint8_t>("grid.gathered8", pairs * Wd, false))
          R = n;
        else if (q)
          releaseScratchStream({ "grid.qkvg" });
        if (proc().mem) fprintf(stderr, "  grid 320 %s %d: %s\n", tr ? "column" : "row", n,
                                R == (size_t)n ? "whole" : "chunks after allocation refusal");
      }
#else
      const bool g90GridOk = gridWhole && !shortPair(pairs, C) &&
                             g90PerRow * (size_t)n <= cardBytes() / 5;
      if ((g90StreamOk || g90GridOk) &&
          leverRows("grid.rows", g90PerRow, n, baseSpare + tailOutReserve) >= (size_t)n)
        R = n;
#endif
    }
#endif
#if LF_MOL1_NARROW_GRAPH_SM80 && defined(LF_AF3_MAIN_TU)
    // A smaller R can introduce a grid.out16 tail that was never allocated.
    if (NARROW_GRID_ROWS80 && LF_GRID_DIRECT && directOut && !SCRATCH_NS &&
        !GRID_JOIN.want && !spWidePerRow && !wide8 && !mpfaWhole) {
      auto& saved = *NARROW_GRID_ROWS80;
      if (!capturingNow()) saved[pre] = R;
      else if (auto it = saved.find(pre); it != saved.end()) R = it->second;
    }
#endif
  }
  if (GRID_JOIN.want) GRID_JOIN.rows = R;
  float scale = 1.f / sqrtf((float)D);
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);            // (multi-GPU: this rank's rows or columns)
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
  if (mx8go12::CHAI_JOIN.rowDone && pre == mx8go12::CHAI_JOIN.colPre &&
      (R < (size_t)n || glo != 0 || ghi != n || !PAIR16 || !directOut || outBias ||
       !(tr && RESIDUAL_UNTRANSPOSED) || into(pair) != mx8go12::CHAI_JOIN.pairDst ||
       fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)) {
    mx8go12::flushChaiJoinRow();
  }
#endif
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
  // Keep RR=2 row-pair alignment without ever raising low-VRAM R < 2:
  // skip flash_d16_sp for the whole block if chunked R < RR or glo is odd; round R >= RR down to RR.
  if (flash_d16_sp::STATE.passActive && flash_d16_sp::STATE.blockOk &&
      !flash_d16_sp::alignChunkRows(R, (size_t)n, glo)) {
    flash_d16_sp::STATE.blockOk = false;
  }
#endif
#if LF_MXFP8_GRID_SM12 && LF_MXFP8_GRID_BIAS_SM12 && defined(LF_AF3_MAIN_TU)
  auto emitFallbackBias = [&] {
    if constexpr (std::is_same_v<T, half>) {
      if (!lnNormHeads(pair, nullptr, nullptr, pairs, C, heads, pre, 0, bias, n, stride, tr && swapBias, LOG2E)) {
        float* fbRaw = scratch<float>("grid.rawbias", pairs * heads);
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
        T* lnc = scratch<T>("grid.normChunk", per * C);
        for (size_t k0 = 0; k0 < pairs; k0 += per) {
          size_t kr = std::min(per, pairs - k0);
          if (PAIR16) lnPairRows<T>(pair, k0, lnc, kr, C, pre + ".actNormScale", pre + ".actNormOffset");
          else layerNorm2<float, T>(pair + k0 * C, lnc, kr, C, pre + ".actNormScale", pre + ".actNormOffset");
          linear<T, float>(lnc, fbRaw + k0 * heads, kr, C, heads, pre + ".pairBiasProjection");
        }
        layoutBias<false>(fbRaw, bias, n, stride, heads, tr && swapBias, LOG2E);
      }
    }
  };
  if constexpr (std::is_same_v<T, half>) {
    if (mx8FuseBias && (glo != 0 || ghi != n || R < (size_t)n)) {
      emitFallbackBias();
      mx8FuseBias = false;
    }
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
    if (mpfaFuseBias && (glo != 0 || ghi != n || R < (size_t)n || (mpfa12::staticPriority() && !mpfaWhole))) {
      emitFallbackBias();
      mpfaFuseBias = false;
      if (mpfa12::staticPriority()) {
#if LF_MXFP8_GOUT_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
        mx8go12::ROW_COL_IN = {};
#endif
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_TRIOUT_ROWIN_SM12) && LF_TRIOUT_ROWIN_SM12
        mx8to12::TRI_ROW_IN = {};
#endif
      }
    }
#endif
  }
#endif
#if (LF_WIDE_F8_SM12 || LF_GRIDIN16_TMA_SM12) && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  auto emitWideFallbackBias = [&] {
    if constexpr (std::is_same_v<T, half>) {
      if (!lnNormHeads(pair, nullptr, nullptr, pairs, C, heads, pre, 0, bias, n, stride, tr && swapBias, LOG2E)) {
        float* fbRaw = scratch<float>("grid.rawbias", pairs * heads);
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
        T* lnc = scratch<T>("grid.normChunk", per * C);
        for (size_t k0 = 0; k0 < pairs; k0 += per) {
          size_t kr = std::min(per, pairs - k0);
          if (PAIR16) lnPairRows<T>(pair, k0, lnc, kr, C, pre + ".actNormScale", pre + ".actNormOffset");
          else layerNorm2<float, T>(pair + k0 * C, lnc, kr, C, pre + ".actNormScale", pre + ".actNormOffset");
          linear<T, float>(lnc, fbRaw + k0 * heads, kr, C, heads, pre + ".pairBiasProjection");
        }
        layoutBias<false>(fbRaw, bias, n, stride, heads, tr && swapBias, LOG2E);
      }
    }
  };
#endif
#if LF_GRIDIN16_TMA_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    if (gi16FuseBias && (glo != 0 || ghi != n || R < (size_t)n)) {
      emitWideFallbackBias();
      gi16FuseBias = false;
    }
  }
#endif
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    if (f8w12FuseBias && (glo != 0 || ghi != n || R < (size_t)n)) {
      emitWideFallbackBias();
      f8w12FuseBias = false;
    }
  }
#endif
  // (a Hopper card's chunks: a multiple of 16 rows each and a last one of 64 + total % 16, whatever R is. R follows the free memory
  // to the row, and a last chunk under fl90::use's 64 rows, or a chunk off the 16, takes another kernel: OpenDDE at 400 tokens held
  // to 10 GB gave other bytes after another job than alone. CODEX found the cause)
  const size_t gridTotal = (size_t)(ghi - glo), lastRows = 64 + gridTotal % 16, evenR = R / 16 * 16;
  const size_t gridBody = gridTotal > lastRows ? gridTotal - lastRows : 0, bodyChunks = evenR ? (gridBody + evenR - 1) / evenR : 0;
  const bool evenChunks = LF_GRID_EVEN_CHUNKS && hopperKernels() && !GRID_JOIN.want && evenR >= 80 && gridTotal > R && gridBody >= 64 &&
                          gridBody >= 64 * bodyChunks + (lastRows > 64 ? 16 : 0);      // (else a middle one falls under 64)
  // 64-wide Hopper heads with contiguous 16-bit output need 64 rows for flash90, but no multiple of 16.
  // At R=71, 1109 rows used to finish with 44 on another kernel. Reserve 64 for each later chunk
  // when they all fit, keeping the same cap and chunk count even before the scratch buffers exist.
  const bool keep64 = LF_GRID_EVEN_CHUNKS && D == 64 && R >= 64 && R < 80 && gridTotal > R &&
                      gridTotal >= 64 * ((gridTotal - 1) / R + 1) && !GRID_JOIN.want && (!tr || RESIDUAL_UNTRANSPOSED) &&
                      minDirectRows <= 64 && !fp8TriHopper() && fl90::use(n, R);
  // Ada's 64-wide heads switch from 32-key tiles to 64 below 16 rows. Keep row pairs together and the
  // first chunk largest. With an odd total the last needs at least 17 rows, so the first needs 18.
  const bool ada64 = LF_GRID_EVEN_CHUNKS && std::is_same_v<T, half> && D == 64 && gridTotal > R && R >= 16 &&
                     !GRID_JOIN.want && (MASK_ALL_ONES || !mask) && !FLASH_QHI && ccOf() == 89 && !flashRegStaged();
  // On Ada, changing the row limit by one moved a two-row tail between Mol-1 blocks and changed the output.
  // Keep chunks aligned and borrow 16 rows for a short tail when the cap permits it. At 16..31 rows,
  // use 16-row chunks and a fixed tail: OpenDDE's 29/28-row cold/warm budgets otherwise changed its output.
  // directOut already requires MASK_ALL_ONES.
  const bool adaWide = LF_GRID_EVEN_CHUNKS && std::is_same_v<T, half> && D == 32 && C >= 256 && gridTotal > R && evenR >= 16 &&
                       !GRID_JOIN.want && PAIR16 && directOut && ccOf() == 89;
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0 && defined(LF_AF3_MAIN_TU)
  // evenChunks already advances in 16-row (4-group) steps; align the fallback chunk step without ever raising R < 64.
  fl90::sp128::BlockScope sp128BlockScope2(true);
  if (fl90::SPARSE_PASS && fl90::sp128Allowed() &&
      PAIR16 && D == 32 && MASK_ALL_ONES && hopperKernels() && !mg::splitting(pair) && !GRID_JOIN.want &&
      n >= fl90::sp128::MIN_N && n <= fl90::sp128::MAX_N &&
      heads >= fl90::sp128::MIN_H && heads <= fl90::sp128::MAX_H &&
      fl90::pairformerSparseEligible(pre.c_str())) {
    if (evenChunks) {
      if ((glo & 3) != 0) fl90::sp128::meta().blockOk = false;
    } else if (!keep64 && !adaWide && !ada64) {
      if (!fl90::sp128::alignChunkRows4OrSkip(n, R, glo)) {
        fl90::sp128::meta().blockOk = false;
      }
    }
  }
#endif
#if LF_GRID_TAIL16_SM80
  // At a 386-row grid a cap of 191 leaves a four-row output GEMM.
  // Keep the same chunk count and cap. R >= 32 leaves both pieces >= 16.
  const bool keep16 = LF_GRID_EVEN_CHUNKS && std::is_same_v<T, half> && C == 320 && Wd == 320 && D == 32 &&
                      gridTotal > R && R >= 32 && streamNorm && PAIR16 && directOut && !GRID_JOIN.want &&
                      mg::WORLD == 1 && ccOf() == 80 && !sparseAllowed();
#endif
  const size_t pairR = R / 2 * 2;
  const bool paired = ada64 && gridTotal >= 16 * ((gridTotal - 1) / pairR + 1) + 3 * (gridTotal & 1);
  auto chunkRows = [&](size_t left) -> size_t {
#if LF_FL64_SEER_H8 && defined(LF_AF3_MAIN_TU)
    if (keep64) {
      const size_t take = std::min(R, left - 64 * ((left - 1) / R));
      return (spD64H8Align && left > R) ? seer_d64::alignKeep64Take(take) : take;
    }
#else
    if (keep64) return std::min(R, left - 64 * ((left - 1) / R));
#endif
#if LF_GRID_TAIL16_SM80
    if (keep16 && left > R && left - R < 16) return left - 16;
#endif
    if (adaWide) return adaWideChunkRows(left, evenR);
    if (ada64) {
      const size_t cap = paired ? pairR : R;
      if (left <= cap) return left;
      const size_t reserve = 16 * ((left - 1) / cap);    // (leave at least 16 for each later chunk if possible)
      if (left < reserve + 16) return cap;
      const size_t take = std::min(cap, left - reserve);
      return paired ? take / 2 * 2 : take;
    }
    if (!evenChunks || left <= lastRows) return std::min(R, left);
    const size_t body = left - lastRows;                      // (a multiple of 16; the first chunk is the largest)
    return std::min(evenR, body - 64 * ((body + evenR - 1) / evenR - 1));
  };
#if defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && LF_DDE_PROJ_SM89
  // Here the bias is already complete. Only replace a standalone streamed LN
  // and its dense projection. Keep every grid.act allocation at its original
  // position and size, and hold no pointer to the slot across chunks.
  const bool ddeGrid = std::is_same_v<T, half> && C == ddeproj89::C && Wd == C && heads == 12 && D == 32 &&
                       streamNorm && LF_GRID_DIRECT && !gateBias && !outBias && !gFused && !anyFused80 &&
                       !mx8PairIn && !f8w12Active && !gridWaFull && !gi16Tma && !g80F16 && !GRID_JOIN.want && !glo && ghi == n &&
                       pairs <= UINT_MAX && !qkvg.empty() && lenW(qkvg) == 4 * C * C && ddeproj89::eligible(pre, n);
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && defined(LF_AF3_MAIN_TU)
  GridWideBias gridWideBias;
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
  size_t sg80SafeChunks = 0, sg80SafeSparseChunks = 0;
#endif
#endif
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
  bool deadPComputed = false, deadPUnavailable = false;
#endif
#if defined(LF_TRIATTN_CROSSQK_SM80) && LF_TRIATTN_CROSSQK_SM80
  crossqk_sm80::LayerScope crossQkLayerScope2;
#endif
  for (size_t r0 = glo, rows; r0 < (size_t)ghi; r0 += rows) {
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0) && defined(LF_AF3_MAIN_TU)
    ++sg80SafeChunks;
#endif
#if LF_FLASH_D16_SP && defined(LF_AF3_MAIN_TU)
    flash_d16_sp::STATE.row0 = (int)r0;
#endif
    rows = chunkRows((size_t)ghi - r0);
    const size_t prs = rows * n;
    const T* act = streamNorm || gFused || anyFused80 || mx8PairIn || f8w12Active || gridWaFull || gi16Tma ? nullptr : norm + r0 * n * C;
#if defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && LF_DDE_PROJ_SM89
    half* ddeWork = nullptr;
    // A full wave of two blocks per SM. Small chunks can take a different
    // cuBLAS reduction order (e.g. 1,998 rows) and must keep the original GEMM.
    if (ddeGrid && prs >= 2 * 128 * 128 && prs <= INT_MAX - 127) {
      ddeWork = scratch<half>("grid.act", prs * C);
    }
#else
    constexpr half* ddeWork = nullptr;
#endif
    if (!ddeWork && streamNorm && !gFused && !anyFused80 && !mx8PairIn && !f8w12Active && !gridWaFull && !gi16Tma) {
      T* g = scratch<T>("grid.act", prs * C);
      // (a bf16 pair's rows, or the column direction's gathered in the pair's own element - 2 bytes or 4 - and
      // normed by the kernel that reads that element)
      if (LF_GRID_DIRECT && tr) {
        lnPairRowsTransposed<T>(pair, g, n, C, r0, rows, pre + ".actNormScale", pre + ".actNormOffset");
      } else {
        const int elem = PAIR16 ? 2 : 4;
        const float* src = PAIR16 ? nullptr : pair + r0 * n * C;
        size_t srcRow = r0 * n;
        if (tr) {
          float* g32 = scratch<float>("grid.act32", prs * C);
          if (C * elem % 16) { fprintf(stderr, "grid attention: %d channels are not 16-byte rows\n", C); lfExit(1); }
          gatherTransposedK<<<blocks(prs * C * elem / 16), 256, 0, STREAM>>>(pair, g32, n, C, r0, rows, elem);
          src = g32; srcRow = 0;
        }
        if (PAIR16) lnPairRows<T>(tr ? src : pair, srcRow, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
        else layerNorm2<float, T>(src, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
      }
      act = g;
    }
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
    bool mpfaWant = allowMpfa && std::is_same_v<T, half> && LF_GRID_DIRECT && directOut && approxAllowed(2) && lfmath::allowApprox() &&
                    mpfa12::MODEL_ON && !mpfa12::IN_CONF_HEAD && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                    ccOf() == 120 && C == 512 && Wd == 512 && heads == 8 && D == 64 &&
                    PAIR16 && !outBias && MASK_ALL_ONES && !FLASH_QHI && !mg::splitting(pair) &&
                    !gFused && !anyFused80 && mx8PairIn && !gridWaFull && !GRID_JOIN.want &&
                    !mx8FuseBias && n > 0 && n <= 4096 && (stride & 7) == 0 && rows >= 16 &&
                    mpfa12::ready(STREAM) && mpfa12::producerReady(STREAM);
    mpfa12::Buffers mpfaBuf{};
    bool mpfaMade = false;
    auto retryChunkedFromMpfa = [&]() -> bool {
      if (!allowMpfa || !mpfaWhole || glo != 0 || ghi != n || r0 != 0 || capturingNow()) return false;
      releaseScratchStream({ "mpfa." });
      mpfaBuf = {};
      if (leverRows("grid.rows", perRow, maxR, baseSpare + tailOutReserve) >= (size_t)n) return false;
#if LF_MXFP8_GOUT_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
      if (tr || mpfa12::staticPriority()) mx8go12::ROW_COL_IN = {};
#endif
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_TRIOUT_ROWIN_SM12) && LF_TRIOUT_ROWIN_SM12
      if (!tr || mpfa12::staticPriority()) mx8to12::TRI_ROW_IN = {};
#endif
      gridAttention<T>(pair, mask, n, C, heads, D, pre, tr, swapBias, haveTgQkvg
#if LF_PAIR_ROW90
                       , bridge
#endif
#if (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
                       , column
#endif
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
                       , haveTgG8
#endif
                       , false);
      return true;
    };
    if constexpr (std::is_same_v<T, half>) {
      if (mpfaWant) {
        const float* lnSc = W(pre + ".actNormScale");
        const float* lnOf = W(pre + ".actNormOffset");
        unsigned* ovfChk = nullptr;
        if (!lnSc || !lnOf || (((uintptr_t)pair) & 15u) != 0 ||
            (((uintptr_t)lnSc | (uintptr_t)lnOf) & 7u) != 0 ||
            (gateBias && (((uintptr_t)gateBias) & 7u) != 0) ||
            !mx8g12::ensureReady(ovfChk)) {
          mpfaWant = false;
        } else {
          const int nPad = (n + 31) & ~31;
          const int tiles = nPad >> 5;
          const size_t rhN = rows * (size_t)heads * (size_t)nPad;
          const int mpfaRc = mx8g12::mpfaRChunkFor(n, nPad, C, Wd);
          const int mpfaAp = (mpfaRc + 127) & ~127;
          uint8_t* x8Chk = scratch<uint8_t>("grid.mx8x", (size_t)mpfaAp * (size_t)C, false);
          uint16_t* sfChk = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)mpfaAp, false);
          mpfaBuf.qPack = scratch<uint8_t>("mpfa.q", rhN * 32u, false);
          mpfaBuf.qSf   = scratch<uint8_t>("mpfa.qs", rhN * 4u, false);
          mpfaBuf.kPack = scratch<uint8_t>("mpfa.k", rhN * 32u, false);
          mpfaBuf.kSf   = scratch<uint8_t>("mpfa.ks", rhN * 4u, false);
          mpfaBuf.vt8   = scratch<uint8_t>("mpfa.vt", rows * (size_t)heads * (size_t)tiles * 2048u, false);
          mpfaBuf.sfV   = scratch<uint8_t>("mpfa.vs", rows * (size_t)heads * (size_t)tiles * 64u, false);
          mpfaBuf.gOut  = scratch<half>("mpfa.g", (prs + 128) * (size_t)Wd, false);
          if (!x8Chk || !sfChk || (((uintptr_t)x8Chk) & 15u) != 0 ||
              !mpfaBuf.qPack || !mpfaBuf.qSf || !mpfaBuf.kPack || !mpfaBuf.kSf ||
              !mpfaBuf.vt8 || !mpfaBuf.sfV || !mpfaBuf.gOut) {
            releaseScratchStream({ "mpfa." });
            mpfaWant = false;
            mpfaBuf = {};
          }
        }
      }
      if (!mpfaWant && retryChunkedFromMpfa()) return;
#if LF_MXFP8_GRID_BIAS_SM12
      if (mpfaFuseBias && !mpfaWant) {
        emitFallbackBias();
        mpfaFuseBias = false;
        if (mpfa12::staticPriority()) {
#if LF_MXFP8_GOUT_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
          mx8go12::ROW_COL_IN = {};
#endif
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_TRIOUT_ROWIN_SM12) && LF_TRIOUT_ROWIN_SM12
          mx8to12::TRI_ROW_IN = {};
#endif
        }
      }
#endif
    }
    T* qkvgOut = mpfaWant ? nullptr :
#else
    T* qkvgOut =
#endif
#if LF_GRIDIN16_TC5
        wide16.qkvg ? wide16.qkvg :
#endif
        scratch<T>("grid.qkvg", (prs + 128) * 4 * Wd);   // padding: the last query block
    if (tr && !streamNorm && !normTransposed && !gFused && !anyFused80 && !mx8PairIn && !f8w12Active && !gridWaFull && !gi16Tma) {
      // (read transposed in place by a strided-batched GEMM instead: 41.6 against 35 ms for the gather and
      // one GEMM, Chai-1 at 255 tokens - not taken)
      T* g = scratch<T>("grid.act", prs * C);
      if (C * sizeof(T) % 16) { fprintf(stderr, "grid attention: %d channels are not 16-byte rows\n", C); lfExit(1); }
      gatherTransposedK<<<blocks(prs * C * sizeof(T) / 16), 256, 0, STREAM>>>(norm, g, n, C, r0, rows, sizeof(T));
      act = g;
    }
    const bool trOutWhole = tr && !RESIDUAL_UNTRANSPOSED && r0 == 0 && rows == (size_t)n;
    const bool trOutChunk = LF_GRID_DIRECT && tr && !RESIDUAL_UNTRANSPOSED && (!trOutWhole || mpfaWhole) && !GRID_JOIN.want;
    const bool trOut8Ok = trOutWhole || (trOutChunk && (rows % 16) == 0);
    bool made = false, g256K8 = false, ginPacked = false;
#if LF_TRIATTN_CROSSQK_S2
    bool crossQkPackedWide = false;
#endif
#if LF_MOL1_SHORT320 && defined(LF_AF3_MAIN_TU)
    ginw90::Short320 short320{};
#endif
#if LF_VSMOOTH_WIDE_PLUS
    const half* woVsp = nullptr;
#endif
#if defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && LF_DDE_PROJ_SM89
    if constexpr (std::is_same_v<T, half>) {
      if (ddeWork) {
        CK(ddeproj89::grid(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), ddeWork,
                           n, (int)r0, (int)prs, tr, qkvgOut, STREAM));
        made = true;
      }
    }
#endif
    if constexpr (std::is_same_v<T, half>) {
      if (gFused) {                // (the first chunk's launch makes every pair's bias; the window is the chunk's rows)
        static const bool g256Q8On = true;
        static const bool gw90Q8On = true;
        const bool q8On = g256 ? g256Q8On : gw90Q8On;
        g256K8 = fp8TriHopper() && q8On && (D == 32 || D == 64) && MASK_ALL_ONES && !flashRegStaged() && !FLASH_QHI && fl90::use(n, rows);
        fl90::GATE_OUT = fl90::GateOut{};
#if LF_ROWCOL8
        fl90::E8_BUF_ONLY = false;
#endif
#if LF_FL_SP_PASSES != 0
        bool sparseBlock = fl90::pairformerSparseEligible(pre.c_str());
#if LF_FL_SP_SEER != 0 && (LF_FL8_SEER_WIDE & 4) && defined(LF_AF3_MAIN_TU)
        // Only the packed wide selector may skip MSA pair tiles. Keep the
        // bias-only fallback and all 128-channel paths on their old policy.
        if (const auto& wide = seer::metaWide(); wide.n && heads == wide.msaHeads) {
          constexpr char prefix[] = "trunk.msaBlocks.";
          sparseBlock = n == wide.n && C == 448 && D == 32 && pre.compare(0, sizeof(prefix) - 1, prefix) == 0;
        }
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON && LF_FL_SP_SEER != 0 && defined(LF_AF3_MAIN_TU)
        if (seer_wide_safe::STATE.active) {
          sparseBlock = seer_wide_safe::blockEligible(pre.c_str()) &&
                        n == seer_wide_safe::STATE.n &&
                        heads == seer_wide_safe::STATE.heads &&
                        C == heads * 32 && D == 32;
        }
#endif
#if LF_FL64_SEER_H8
        fl90::GATE_OUT.sparseOk = sparseBlock && lfmath::allowApprox() &&
                                  !fl90::PV_HACC_HOLD &&
                                  (!fl90::PV_HACC_OFF || (D == 64 && heads == 8 && fl90::PV_HACC_REFUSED));
#else
        fl90::GATE_OUT.sparseOk = sparseBlock && lfmath::allowApprox() &&
                                  !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
        fl90::GATE_OUT.row0 = (int)r0;
#endif
        if (g256K8) { fl90::GATE_OUT.qs = scale * LOG2E; fl90::GATE_OUT.k8 = true; fl90::GATE_OUT.q8 = true; }
        // (V at 2^-5 for the 4 x 4 kernel's 16-bit sums: only where runGated8 below, or the bf16 output's flash90, is what reads it)
        const bool gated8 = PAIR16 && !outBias && (!tr || RESIDUAL_UNTRANSPOSED || trOut8Ok) && C % 16 == 0 && Wd % 16 == 0 &&
                            prs <= (size_t)INT_MAX;
        const bool gated16 = PAIR16 && !outBias && (!tr || RESIDUAL_UNTRANSPOSED || trOutWhole || trOutChunk) && C % 16 == 0 && Wd % 16 == 0 &&
                             prs <= (size_t)INT_MAX && !fp8TriHopper() && (g256 || ginw90::mode16() >= 2) && MASK_ALL_ONES && !flashRegStaged() && !FLASH_QHI && fl90::use(n, rows);
        // (not under --fp8 --approx: there FoldBench put its mean DockQ at -0.99 x 100, [-3.67, +1.15], where the bound is -2)
        const bool g4x4 = !g256 || (LF_G256_4X4 && !(fp8TriHopper() && lfmath::allowApprox()));
        const float vs = g4x4 && ((g256K8 && gated8) || gated16) ? (D == 64 ? (gated16 ? fl90::d64f16VScale(n, heads) : 1.f) : fl90::gated4x4VScale(n, heads, D)) : 1.f;
        fl90::GATE_OUT.vScale = vs;
        // Only a whole pass can store packed keys and values in the remaining QKVG space.
        uint8_t* kvPack = nullptr;
        // (LF_GRID_PACK_CHUNKS: a row chunk packs its own keys and values, sized to its rows, in its own QKVG space.
        // Only the attention reads them; the bridge, moments and tout fusions stay whole-pass only through ginPacked.)
        const bool packWhole = r0 == 0 && rows == (size_t)n;
        const bool packChunk = !packWhole && ginw90::packChunkTakes(C, rows * (size_t)n) && Wd == C && heads * 32 == C && (r0 & 3) == 0 &&
                               !GRID_JOIN.want && !capturingNow() && !mg::splitting(pair);
        if (LF_GRID_PACK && !g256 && g256K8 && vs != 1.f && (lfmath::allowApprox() || fl90::vsmoothWideOn()) && D == 32 && (packWhole || packChunk)) {
          const size_t qg = (prs * 2 * Wd + 1023) & ~(size_t)1023, kv = (((size_t)rows + 3) / 4) * (((size_t)n + 63) / 64) * heads * 16384;
          if (qg + kv <= (prs + 128) * 4 * Wd * sizeof(T)) kvPack = reinterpret_cast<uint8_t*>(qkvgOut) + qg;
        }
        if (g256 && g256K8 && gated8 && D == 64 && r0 == 0 && rows == (size_t)n && fl90::d64v8Takes(n, heads)) {
          const size_t qg = (prs * 2 * Wd + 1023) & ~(size_t)1023, kv = (((size_t)n + 1) / 2) * (((size_t)n + 63) / 64) * heads * 16384;
          if (qg + kv <= (prs + 128) * 4 * Wd * sizeof(T)) kvPack = reinterpret_cast<uint8_t*>(qkvgOut) + qg;
        }
        fl90::GATE_OUT.kvPack = kvPack;
        fl90::GATE_OUT.packRows = kvPack && !packWhole;
        ginPacked = kvPack && packWhole && !g256 && (C <= 384 || n >= 700);      // (ginw90ManyK's packing form reads this pass, and will read the column pass)
        const bool first = r0 == 0;
        const std::string bp = pre + ".pairBiasProjection";
        const half* wqQk16 = nullptr;
#if LF_BILINEAR_QK_D16 && defined(LF_AF3_MAIN_TU)
        if (gated16 && !wide8 && !g256K8 && vs != 1.f && D == 32 && Wd == C &&
            lfmath::allowApprox() && approxAllowed(2) &&
            !sparseAllowed() &&
            // At C=256 only gridIn256 accepts a 3*C projection. ginw90 needs all 4*C.
            !hasW(pre + ".qBias") && ((C == 256 && g256) || C == 320 || C == 384) && heads * 32 == C) {
          wqQk16 = bilin_qk16::maybeCompress(Wh(qkvg), C, heads);
          if (wqQk16) {
            fl90::GATE_OUT.qk16 = true;
            fl90::GATE_OUT.sparseOk = false;  // Both selectors expect 4*C, not the packed 3*C.
          }
        }
#endif
        const int nqProj = wqQk16 ? (3 * Wd) : (4 * Wd);
#if LF_P2_GIN256_HACC && LF_P2_GIN256_QBYTES && defined(LF_AF3_MAIN_TU)
        const bool p2Q8 = !g256 && C == tri90::CZ && heads * 32 == C && ginw90::P2_HACC256_MODEL &&
                          !sparseAllowed() && approxAllowed(2) && fl90::trunkHacc16();
        const float q8s = (!wqQk16 && LF_Q16_BYTES && ((bytes16::active() && (LF_Q16_BYTES_256 || !g256)) || p2Q8) &&
                           gated16 && !g256K8 && vs != 1.f && D == 32 && lfmath::allowApprox()) ? scale * LOG2E : 0.f;
#else
        const float q8s = (!wqQk16 && LF_Q16_BYTES && bytes16::active() && (LF_Q16_BYTES_256 || !g256) && gated16 && !g256K8 && vs != 1.f && D == 32 && lfmath::allowApprox()) ? scale * LOG2E : 0.f;
#endif
#if LF_BILINEAR_QK_D32_ANY
        fl90::QK32_ATTN = false;
#endif
#if LF_WIDE_KV16_PACK && defined(LF_AF3_MAIN_TU)
        uint8_t* wideKv16Ptr = nullptr;
        const bool wideKv16C =
#if LF_GIN256_HACC_ANY
            (C == 256) ||
#endif
#if LF_GINW16_RS && LF_GINW16_RS320 && LF_GINW16_RS320_HACC
            (C == 320) ||
#endif
#if LF_GINW16_RS
            (C == 384) ||
#endif
            false;
        const bool wideKv16Sp = fl90::SPARSE_PASS && fl90::GATE_OUT.sparseOk;
        if (!kvPack && !g256 && !g256K8 && gated16 && !wide8 && !wqQk16 &&
            q8s != 0.f && vs != 1.f && (1.f / vs >= 16.f) && !wideKv16Sp && !sparseAllowed() &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
            haccAllowed() && approxAllowed(2) && lfmath::allowApprox() && fl90::approxExpAllowed() &&
            fl90::trunkHacc16() && wideKv16C && D == 32 && Wd == C && heads * 32 == C &&
            packWhole && n >= LF_WIDE_KV16_PACK_MIN && n <= 4096 && !GRID_JOIN.want &&
            !LF_PAIR_FP16 && std::is_same_v<T, half> && std::is_same_v<P16, __nv_bfloat16> &&
            !hasW(pre + ".qBias")) {
          const size_t qg = (prs * 2 * Wd + 1023) & ~(size_t)1023;
          const size_t kv = (((size_t)rows + 3) / 4) * (((size_t)n + 63) / 64) * (size_t)heads * 32768u;
          if (qg + kv <= (prs + 128) * 4 * Wd * sizeof(T)) {
            kvPack = reinterpret_cast<uint8_t*>(qkvgOut) + qg;
            wideKv16Ptr = kvPack;
          }
        }
#endif
        if (g256) {
          const std::string wbn = heads == 16 ? bp : concatColumns(bp + "~pad16", C, {{bp, heads, false}, {"", 16 - heads, false}});
#if LF_BILINEAR_QK_D32_ANY
          const bool qk32Layer = lfmath::allowApprox() && approxAllowed(2) && D == 64 && heads == 4 && live::isQk32Layer(pre);
          const bool qk32Pack16 = (LF_BILINEAR_QK_D32 != 0) && qk32Layer && !g256K8 && LF_FL64_2X2 && gated16 && !wide8 && tri90::smCount() >= 114 &&
                                  ((n + 63) / 64) >= 3 && rows >= 4 && vs == 1.f && q8s == 0.f &&
                                  std::is_same_v<T, half> && std::is_same_v<P16, __nv_bfloat16>;
          const bool seer8Want =
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL64_SEER8 != 0
              fl90::SPARSE_PASS && fl90::GATE_OUT.sparseOk && n >= LF_FL64_SEER8_MIN_N && n <= seer::MAX_N16;
#else
              false;
#endif
          const bool qk32Pack8 = (LF_BILINEAR_QK_D32_8 != 0) && qk32Layer && g256K8 && kvPack != nullptr && std::is_same_v<T, half> && !seer8Want;
          made = tri90::gridIn256(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), wqQk16 ? wqQk16 : Wh(qkvg), nqProj, gateBias, qkvgOut, n,
                                  first ? 0 : r0 * n, first ? pairs : prs, tr, Wh(wbn), first ? bias : nullptr, heads, stride,
                                  tr && swapBias, first ? prs : SIZE_MAX, g256K8 || (D == 64 && vs != 1.f) ? (scale * LOG2E) : 0.f, vs, kvPack, q8s,
                                  g256K8 ? qk32Pack8 : qk32Pack16);
          fl90::QK32_ATTN = tri90::QK32_WRITTEN;
#else
          made = tri90::gridIn256(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), wqQk16 ? wqQk16 : Wh(qkvg), nqProj, gateBias, qkvgOut, n,
                                  first ? 0 : r0 * n, first ? pairs : prs, tr, Wh(wbn), first ? bias : nullptr, heads, stride,
                                  tr && swapBias, first ? prs : SIZE_MAX, g256K8 || (D == 64 && vs != 1.f) ? (scale * LOG2E) : 0.f, vs, kvPack, q8s);
#endif
#if LF_Q16_BYTES
          if (q8s != 0.f && tri90::Q8_WRITTEN) fl90::Q_BYTES = true;
#endif
          if (!made) { fprintf(stderr, "grid attention: gin256 refused a chunk it had taken\n"); lfExit(1); }
        } else {
          const half* wqUse = wqQk16 ? wqQk16 : Wh(qkvg);
#if LF_VSMOOTH_WIDE_PLUS
          if (fl90::vsmoothWideOn() && !fl90::pv8ApproxOn() && C == 384 && g256K8 && gated8 && !wide8 &&
              fp8Asked90() && prs <= (size_t)INT_MAX && (!tr || RESIDUAL_UNTRANSPOSED || trOut8Ok) &&
              !GRID_JOIN.want && MASK_ALL_ONES && D == 32 && Wd == C) {
            auto vp = wideVsmoothPlusWeights(wqUse, Wh(pre + ".outputProjection"),
                                             W(pre + ".actNormScale"), C, Wd);
            wqUse = vp.first;
            woVsp = vp.second;
          }
#endif
          const float* vBias16 = nullptr;
#if LF_WIDE_KV16_PACK
          if (g256K8 && kvPack && fl90::vsmoothWideOn() && Wd == C) {
#else
          if (kvPack && fl90::vsmoothWideOn() && Wd == C) {
#endif
            auto vc = wideVCorr(wqUse, W(pre + ".actNormOffset"), C, Wd);
            vBias16 = vc.second;
            fl90::V_CORR = vc.first;
          }
#if LF_PAIR_ROW90
          if (tr && bridge) {
            if (bridge->source.x && !ginPacked) bridge->finish(pair, C);
#if LF_GOUT16_GIN_WIDE && defined(LF_AF3_MAIN_TU)
            if (bridge->row16.g16 && (!first || rows != (size_t)n || fp8Asked90() || fp8TriHopper() ||
                ginw90::mode16() < 2 || !haccAllowed() || !approxAllowed(2) || !fl90::trunkHacc16() ||
                mg::WORLD > 1 || !tr90::wideHaccFlag() || (C != 320 && C != 384) ||
                Wd != C || heads > ginw90::MAX_HEADS || kvPack || vBias16 || wqQk16))
              bridge->finish(pair, C);
#endif
          }
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
          ginw90::ToutInput toutIn{};
          const ginw90::ToutInput* toutInPtr = nullptr;
          if (!tr && toutw90::DEFER_GIN8.done) {
            if (ginPacked && first && rows == (size_t)n && C == 320 && !g256) {
              toutIn.mprod = toutw90::DEFER_GIN8.p.mprod;
              toutIn.mt2 = toutw90::DEFER_GIN8.p.mt2;
              toutIn.mp = toutw90::DEFER_GIN8.p.mp;
              toutIn.mwOut = toutw90::DEFER_GIN8.p.mw;
              toutIn.tGamma = toutw90::DEFER_GIN8.p.gamma;
              toutIn.tBeta = toutw90::DEFER_GIN8.p.beta;
              toutIn.tMxBits = toutw90::DEFER_GIN8.p.mxBits;
              toutIn.tScA = toutw90::DEFER_GIN8.p.scA;
              toutIn.tSlabs = toutw90::DEFER_GIN8.p.slabs;
              toutIn.flush = toutw90::flushDeferGin8;
              toutInPtr = &toutIn;
            } else {
              toutw90::flushDeferGin8(STREAM);
            }
          }
#endif
#if LF_MOL1_SHORT320 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && LF_FLASH90_GATED_SHORT && !LF_FLASH90_GATED_HACC
          // Only replace the normal full-plane 16-bit ginw90F16K256 -> shortGated32K
          // route. In particular keep the stock FP32 PV sums and residual projection.
          constexpr char trunkPrefix[] = "trunk.pairformerBlocks.";
          if (n >= 193 && n <= 256 && C == 320 && Wd == C && D == 32 && heads == 10 &&
              first && rows == (size_t)n && prs == pairs && gated16 && !wide8 && !gateBias &&
              !GRID_JOIN.want && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !FLASH_QLO &&
              proc().noFp8 && !fp8Asked90() && !fp8Phase90() && !proc().f32 && approxAllowed(2) &&
              !sparseAllowed() && fl90::trunkHacc16() && hopperKernels() && ccOf() == 90 &&
              tri90::smCount() >= 114 && fitsSmem(231552) && M.flag("trunk.dialect.pairMixer") &&
              pre.compare(0, sizeof(trunkPrefix) - 1, trunkPrefix) == 0) {
            short320.out = scratch<P16>("grid.gathered", prs * Wd);
            short320.scale = scale;
            short320.trOut = trOutWhole;
          }
#endif
#if LF_CHAI_GIN256_HACC && LF_CHAI_GIN256_QBYTES && defined(LF_AF3_MAIN_TU)
          const float q8sGin = (q8s == 0.f && !wqQk16 && !wide8 && LF_Q16_BYTES && gated16 && !g256K8 && C == tri90::CZ && heads == 4 && D == 64 &&
                                ginw90::CHAI_HACC256_MODEL && n >= 400 && LF_FL64_2X2 && LF_FLASH64_PVHACC && tri90::smCount() >= 114 &&
                                rows >= 64 && vs == 1.f && !hasW(pre + ".qBias") && std::is_same_v<P16, __nv_bfloat16> && !sparseAllowed() &&
                                approxAllowed(2) && lfmath::allowApprox() && fl90::trunkHacc16()) ? (scale * LOG2E) : q8s;
#else
          const float q8sGin = q8s;
#endif
          made = ginw90::run(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), wqUse, C, nqProj, gateBias, qkvgOut, n,
                             first ? 0 : r0 * n, first ? pairs : prs, tr, Wh(bp), first ? bias : nullptr, heads, stride,
                             tr && swapBias, first ? prs : SIZE_MAX, g256K8 ? (scale * LOG2E) : 0.f, vs, kvPack, q8sGin, vBias16
#if LF_MOL1_SHORT320 && defined(LF_AF3_MAIN_TU)
                             , &short320
#endif
#if LF_PAIR_ROW90
                             , tr && bridge && bridge->source.x ? &bridge->source : nullptr
#elif LF_GOUTW_GIN90 && LF_TOUTW90_GIN8 && LF_GINW90_W40K
                             , nullptr
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
                             , toutInPtr
#endif
#if LF_GOUT16_GIN_WIDE && LF_PAIR_ROW90
                             , (tr && bridge && bridge->row16.g16) ? &bridge->row16 : nullptr
#elif LF_GOUT16_GIN_WIDE && LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
                             , nullptr
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
                             , (!tr && ginw90::DEFER_GIN16.done) ? &ginw90::DEFER_GIN16 : nullptr
#endif
                             );
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
          if (toutInPtr) toutw90::DEFER_GIN8 = {};
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
          if (!tr && ginw90::DEFER_GIN16.done) ginw90::DEFER_GIN16 = {};
#endif
#if LF_PAIR_ROW90
          if (tr && made && bridge) {
            bridge->source = {};
#if LF_GOUT16_GIN_WIDE
            bridge->row16 = {};
#endif
          }
#endif
          if (q8sGin != 0.f) fl90::Q_BYTES = true;      // (q16bytes.h, the wide form: no KV16_BUF)
          if (!made) { fprintf(stderr, "grid attention: ginw90 refused a chunk it had taken\n"); lfExit(1); }
#if LF_WIDE_KV16_PACK && defined(LF_AF3_MAIN_TU)
          if (wideKv16Ptr) {
            if (!ginw90::KV16_WRITTEN) {
              fprintf(stderr, "grid attention: wide packed KV16 requested but producer did not emit it\n");
              lfExit(1);
            }
            fl90::GATE_OUT.kvPack = wideKv16Ptr;
          }
#endif
        }
      }
    }
    auto endG256K8 = [&]() {
      if (g256K8 && !fl90::GATE_OUT.att) { fprintf(stderr, "grid attention: gin256 wrote K8/Q8 but flash90 did not consume it\n"); lfExit(1); }
      if (fl90::GATE_OUT.vScale != 1.f && !fl90::GATE_OUT.att) { fprintf(stderr, "grid attention: scaled V was not read by the kernel it was scaled for\n"); lfExit(1); }
      fl90::GATE_OUT = fl90::GateOut{};
    };
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && \
    LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
    mx8g12::F8Out mol1F8{}; uint8_t* mol1Vt8 = nullptr; int mol1NK = 0; bool mol1F8Ok = false;
#endif
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    f8w12::F8WideBuf f8wBuf{};
    bool f8w12ChunkOk = false;
#endif
    if (!made) {
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      if constexpr (std::is_same_v<T, half>) {
        if (!made && f8w12Active) {
          const bool canChunk = !wide8 && PAIR16 && (!tr || RESIDUAL_UNTRANSPOSED || trOutWhole || trOutChunk) &&
                                f8w12::armBuf(qkvgOut, rows, n, Wd, scale * LOG2E, f8wBuf);
          const bool fuseNow = f8w12FuseBias && r0 == 0 && rows == (size_t)n;
          if (canChunk) {
            made = f8w12::runProducer(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                      Wh(qkvg), gateBias, f8wBuf,
                                      fuseNow ? Wh(pre + ".pairBiasProjection") : nullptr,
                                      fuseNow ? bias : nullptr, heads, stride, tr && swapBias, LOG2E,
                                      n, r0, rows, C, Wd, tr, fuseNow);
            f8w12ChunkOk = made;
          }
          if (!made) {
            if (f8w12FuseBias && r0 == 0) {
              emitWideFallbackBias();
              f8w12FuseBias = false;
            }
            T* g = scratch<T>("grid.act", prs * C);
            if (tr) lnPairRowsTransposed<T>(pair, g, n, C, r0, rows, pre + ".actNormScale", pre + ".actNormOffset");
            else lnPairRows<T>(pair, r0 * n, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
            act = g;
          }
        }
      }
#endif
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      if constexpr (std::is_same_v<T, half>) {
        if (gridWaFull) {
          made = gridwa::runFull(pre, C, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                 Wh(pre + ".pairBiasProjection"), gateBias, qkvgOut,
                                 r0 == 0 ? bias : nullptr, n, heads, stride, (int)r0, (int)rows, tr, tr && swapBias);
          if (!made) { fprintf(stderr, "grid attention: gridwa::runFull refused a chunk it had taken\n"); lfExit(1); }
        }
      }
#endif
#if LF_GRIDIN16_TMA_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      if constexpr (std::is_same_v<T, half>) {
        if (!made && gi16Tma) {
          made = gridin16sm12::runChunk(C, tr, pair, pre, gi16TmaPack, gateBias, qkvgOut,
                                        (gi16FuseBias && r0 == 0) ? bias : nullptr,
                                        n, Wd, heads, stride, tr && swapBias, LOG2E,
                                        r0 * (size_t)n, prs);
          if (!made) {
            if (gi16FuseBias && r0 == 0) {
              emitWideFallbackBias();
              gi16FuseBias = false;
            }
            T* g = scratch<T>("grid.act", prs * C);
            if (tr) lnPairRowsTransposed<T>(pair, g, n, C, r0, rows, pre + ".actNormScale", pre + ".actNormOffset");
            else lnPairRows<T>(pair, r0 * n, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
            act = g;
          }
        }
      }
#endif
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
      if constexpr (std::is_same_v<T, half>) {
        if (!made && mx8PairIn) {
#if LF_MPFA12_SM12
          if (mpfaWant) {
            const int nPad = (n + 31) & ~31;
            mpfaBuf.n = n; mpfaBuf.nPad = nPad; mpfaBuf.heads = heads; mpfaBuf.rows = rows;
            mpfaBuf.qScale = scale * LOG2E; mpfaBuf.useFp4 = 1; mpfaBuf.useRht = 1;
            cudaError_t mpfaErr = cudaSuccess;
#if LF_MXFP8_GRID_BIAS_SM12
            T* const origBias = bias;
            if (mpfaFuseBias && r0 == 0) {
              const uint8_t* preX8 = nullptr; const uint16_t* preSfX8 = nullptr;
              const uint32_t* preSfX4 = nullptr; const float* preInvAX4 = nullptr;
#if LF_MXFP8_GOUT_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
              const bool useRci = tr && mx8go12::ROW_COL_IN.done && mx8go12::ROW_COL_IN.pair == (const void*)pair &&
                                    mx8go12::ROW_COL_IN.n == n && mx8go12::ROW_COL_IN.biasStride == stride &&
                                    mx8go12::ROW_COL_IN.biasSwap == (tr && swapBias);
              if (useRci) {
                bias = reinterpret_cast<T*>(mx8go12::ROW_COL_IN.preBias);
                preX8 = mx8go12::ROW_COL_IN.preX8; preSfX8 = mx8go12::ROW_COL_IN.preSfX8;
                preSfX4 = mx8go12::ROW_COL_IN.preSfX4; preInvAX4 = mx8go12::ROW_COL_IN.preInvAX;
              }
#endif
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_TRIOUT_ROWIN_SM12) && LF_TRIOUT_ROWIN_SM12
              const bool useTri = !tr && !preX8 && mx8to12::TRI_ROW_IN.done && mx8to12::TRI_ROW_IN.pair == (const void*)pair &&
                                    mx8to12::TRI_ROW_IN.n == n && mx8to12::TRI_ROW_IN.ri.biasStride == stride;
              if (useTri) {
                bias = reinterpret_cast<T*>(mx8to12::TRI_ROW_IN.ri.preBias);
                preX8 = mx8to12::TRI_ROW_IN.ri.preX8; preSfX8 = mx8to12::TRI_ROW_IN.ri.preSfX8;
                preSfX4 = mx8to12::TRI_ROW_IN.ri.preSfX4; preInvAX4 = mx8to12::TRI_ROW_IN.ri.preInvAX;
              }
#endif
              mpfaMade = mx8g12::runGridInPairMpfa(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                                   Wh(qkvg), gateBias, mpfaBuf, r0, C, Wd, tr,
                                                   Wh(pre + ".pairBiasProjection"), bias, stride, tr && swapBias, LOG2E,
                                                   preX8, preSfX8, preSfX4, preInvAX4, &mpfaErr);
#if LF_MXFP8_GOUT_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
              if (useRci) mx8go12::ROW_COL_IN = {};
#endif
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_TRIOUT_ROWIN_SM12) && LF_TRIOUT_ROWIN_SM12
              if (useTri) mx8to12::TRI_ROW_IN = {};
#endif
            } else
#endif
            {
              mpfaMade = mx8g12::runGridInPairMpfa(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                                   Wh(qkvg), gateBias, mpfaBuf, r0, C, Wd, tr,
                                                   nullptr, nullptr, 0, false, 1.f,
                                                   nullptr, nullptr, nullptr, nullptr, &mpfaErr);
            }
            if (!mpfaMade && mpfaErr != cudaSuccess) CK(mpfaErr);
            if (mpfaMade) {
              made = true;
            } else {
              // Release all 7 mpfa.* buffers on stream before budgeting or requesting fallback grid.qkvg.
              releaseScratchStream({ "mpfa." });
              mpfaBuf = {};
              if (!qkvgOut && retryChunkedFromMpfa()) return;
#if LF_MXFP8_GRID_BIAS_SM12
              if (mpfaFuseBias) {
                if (mpfa12::staticPriority()) bias = origBias;
                emitFallbackBias();
                mpfaFuseBias = false;
              }
#endif
              if (mpfa12::staticPriority()) {
#if LF_MXFP8_GOUT_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
                mx8go12::ROW_COL_IN = {};
#endif
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_TRIOUT_ROWIN_SM12) && LF_TRIOUT_ROWIN_SM12
                mx8to12::TRI_ROW_IN = {};
#endif
              }
              if (!qkvgOut) qkvgOut = scratch<T>("grid.qkvg", (prs + 128) * 4 * Wd);
            }
          }
          if (!mpfaMade)
#endif
          {
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && \
    LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
          auto tryArmMol1F8 = [&]() -> bool {
            if (!mol1F8Static) return false;
            if (wide8 || !PAIR16 || (tr && !RESIDUAL_UNTRANSPOSED && !trOutWhole && !trOutChunk)) return false;
            if (!qkvgOut || (((uintptr_t)qkvgOut) & 15u) != 0) return false;
            if (rows == 0 || rows > 65535 || prs > (size_t)UINT32_MAX) return false;
            const int nk = (n + 63) & ~63;
            auto aln = [](size_t x) -> size_t { return x > SIZE_MAX - 255u ? SIZE_MAX : ((x + 255u) & ~(size_t)255u); };
            if (prs > SIZE_MAX / ((size_t)4 * (size_t)Wd * sizeof(half))) return false;
            if (rows > SIZE_MAX / (size_t)Wd || rows * (size_t)Wd > SIZE_MAX / (size_t)nk) return false;
            const size_t cap = prs * (size_t)4 * (size_t)Wd * sizeof(half);
            const size_t pSz = aln(prs * (size_t)Wd);
            const size_t gSz = aln(prs * (size_t)Wd * sizeof(half));
            const size_t vSz = aln(rows * (size_t)Wd * (size_t)nk);
            if (pSz == SIZE_MAX || gSz == SIZE_MAX || vSz == SIZE_MAX ||
                pSz > cap / 3u || gSz > cap - 3u * pSz || vSz > cap - 3u * pSz - gSz) return false;
            if (!fg2rl2::readyF8RR4(STREAM)) return false;
            uint8_t* b = reinterpret_cast<uint8_t*>(qkvgOut);
            mol1F8.q8 = b;
            mol1F8.k8 = b + pSz;
            mol1F8.v8 = b + 2u * pSz;
            mol1F8.g16 = reinterpret_cast<half*>(b + 3u * pSz);
            mol1F8.qScale8 = scale * LOG2E;
            mol1Vt8 = b + 3u * pSz + gSz;
            mol1NK = nk;
#if LF_MOL1_F8L128_VT8_SM12
            mol1F8.vt8 = ((LF_WIDE_F8L128_SM12 & 2) && C == 384) ? nullptr : mol1Vt8;
            mol1F8.nk = ((LF_WIDE_F8L128_SM12 & 2) && C == 384) ? 0 : mol1NK;
#endif
            return true;
          };
#endif
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
          bool qk32CompactMade = false;
          // Eligibility follows the job. A short last chunk still needs the same Q/K.
          const bool qk32AllowNow = qk32CompactCtx && !wide8 && (stride & 7) == 0 && stride >= n &&
                                    ((((uintptr_t)qkvgOut | (uintptr_t)bias) & 15u) == 0);
#endif
#if LF_MXFP8_GRID_BIAS_SM12
          if (mx8FuseBias && r0 == 0) {
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && \
    LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
            if ((((LF_WIDE_F8L128_SM12 & 1) && C == 256) || ((LF_WIDE_F8L128_SM12 & 2) && C == 384)) && tryArmMol1F8()) {
              made = mx8g12::runGridInPairBias(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                               Wh(qkvg), gateBias, qkvgOut, Wh(pre + ".pairBiasProjection"), bias,
                                               heads, stride, tr && swapBias, LOG2E, n, rows, C, Wd, tr, &mol1F8);
              mol1F8Ok = made;
            }
            if (!made)
#endif
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
            made = mx8g12::runGridInPairBias(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                             Wh(qkvg), gateBias, qkvgOut, Wh(pre + ".pairBiasProjection"), bias,
                                             heads, stride, tr && swapBias, LOG2E, n, rows, C, Wd, tr,
#if LF_MOL1_F8L128_SM12
                                             nullptr,
#endif
                                             qk32AllowNow, &qk32CompactMade);
#else
            made = mx8g12::runGridInPairBias(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                             Wh(qkvg), gateBias, qkvgOut, Wh(pre + ".pairBiasProjection"), bias,
                                             heads, stride, tr && swapBias, LOG2E, n, rows, C, Wd, tr);
#endif
            if (!made) {
              emitFallbackBias();
              mx8FuseBias = false;
            }
          } else
#endif
          {
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && \
    LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
            if (tryArmMol1F8()) {
              made = mx8g12::runGridInPair(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                           Wh(qkvg), gateBias, qkvgOut, n, r0, rows, C, Wd, tr, &mol1F8);
              mol1F8Ok = made;
            }
            if (!made)
#endif
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
            made = mx8g12::runGridInPair(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                         Wh(qkvg), gateBias, qkvgOut, n, r0, rows, C, Wd, tr,
#if LF_MOL1_F8L128_SM12
                                         nullptr,
#endif
                                         heads, qk32AllowNow, &qk32CompactMade);
#else
            made = mx8g12::runGridInPair(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                         Wh(qkvg), gateBias, qkvgOut, n, r0, rows, C, Wd, tr);
#endif
          }
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
          fl90::QK32_COMPACT_WRITTEN = made && qk32CompactMade;
          fl90::QK32_ATTN = false;  // Every noncompact SM12 path uses the original 64 lanes.
#endif
          }
          if (!made) {
            T* g = scratch<T>("grid.act", prs * C);
            if (tr) lnPairRowsTransposed<T>(pair, g, n, C, r0, rows, pre + ".actNormScale", pre + ".actNormOffset");
            else lnPairRows<T>(pair, r0 * n, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
            act = g;
          }
        }
      }
#endif
#if (LF_MXFP8_GRID_SM12 || (LF_WIDE_F8_SM12 && !LF_PAIR_FP16) || (LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16) || (LF_GRIDIN16_TMA_SM12 && !LF_PAIR_FP16)) && defined(LF_AF3_MAIN_TU)
      if (!made) {
#endif
      if (g80I8) {
        if constexpr (std::is_same_v<T, half>) {
          const bool first = r0 == 0;
          grid80::runI8(pair, pre, gateBias, qkvgOut, first ? bias : nullptr, n, C, stride, heads, Wd,
                        tr, tr && swapBias, first ? 0 : r0 * n, first ? pairs : prs, r0 * n, r0 * n + prs, ovf80);
        }
      } else if (i8In) {
        if constexpr (std::is_same_v<T, half>)
          gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;
            const bool first = r0 == 0;      // (the first chunk's launch reads every pair for the bias)
            gi8::run<P16, CW>(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), wq8, qkvgOut, first ? raw : nullptr, heads, n, tr,
                                        r0 * n, first ? pairs : prs, r0 * n, r0 * n + prs, 4 * Wd);
            if (first) layBias();
            return 0; });
        if (gateBias) launchAddGateBias<T>(qkvgOut, gateBias, prs, Wd);
      } else if (g16Fused) {
        if constexpr (std::is_same_v<T, half>) {
          const bool first = r0 == 0;
#if LF_SEER_SM89 && LF_SEER_SM89_WIDE && LF_SEER_SM89_FUSE_GIN && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
          seer_sm89::clearFused();
          const bool seerFuse256 = C == 256 && Wd == 256 && heads == 8 && D == 32 && PAIR16 && ccOf() == 89 &&
                                   seer_sm89::SPARSE_PASS && fl90::pairformerSparseEligible(pre.c_str()) &&
                                   lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED &&
                                   (MASK_ALL_ONES || !mask) && !FLASH_QHI && !FLASH_QLO && !wide8 && !outBias &&
                                   (!tr || RESIDUAL_UNTRANSPOSED || trOutWhole || trOutChunk) &&
                                   seer_sm89::canLaunchShape(n, heads, rows);
          seer_sm89::FuseScope seerFuseScope256(seerFuse256, scale);
#endif
#if LF_TRIATTN_CROSSQK_S2
          const bool cqkWideElig = !wide8 && PAIR16 && !LF_PAIR_FP16 && !outBias && (MASK_ALL_ONES || !mask) &&
              !FLASH_QHI && !FLASH_QLO && !hasW(pre + ".qBias") &&
              (!tr || RESIDUAL_UNTRANSPOSED || trOutWhole || trOutChunk) &&
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
              !mpfaWant &&
#endif
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
              !f8w12Active &&
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && defined(LF_AF3_MAIN_TU)
              !spWide &&
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
              !spWideSafe &&
#endif
#endif
#if LF_SPARSE_GRID80_D64 && defined(LF_AF3_MAIN_TU)
              !spD64 &&
#endif
#if LF_SEER_SM89 && LF_SEER_SM89_WIDE && LF_SEER_SM89_FUSE_GIN && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
              !seerFuse256 &&
#endif
              crossqk_s2::canRunWide<P16>(n, C, heads, D, Wd, stride, MASK_ALL_ONES || !mask, hasW(pre + ".qBias"));
          if (cqkWideElig && crossqk_s2::runGrid16Packed(pair, pre, gateBias, qkvgOut, first ? bias : nullptr,
                                                         n, C, stride, heads, Wd, scale, tr, tr && swapBias,
                                                         first ? 0 : r0 * n, first ? pairs : prs, r0 * n, r0 * n + prs)) {
            crossQkPackedWide = true;
          } else
#endif
          grid16_80::runGrid16(pair, pre, gateBias, qkvgOut, first ? bias : nullptr, n, C, stride, heads, Wd,
                               tr, tr && swapBias, first ? 0 : r0 * n, first ? pairs : prs, r0 * n, r0 * n + prs);
        }
      } else if (g80F16) {
        if constexpr (std::is_same_v<T, half>)
          grid80::runF16(act, pre, gateBias, qkvgOut, prs, C, Wd);
      } else {
        bool didGridH16 = false;
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
        bool didMx8Act = false;
        if constexpr (std::is_same_v<T, half>) {
          if (!mx8PairIn && !f8w12Active && lenW(qkvg) == (size_t)C * (size_t)(4 * Wd))
            didMx8Act = mx8g12::runGridInAct(pre, act, Wh(qkvg), gateBias, qkvgOut, prs, C, Wd);
        }
        if (!didMx8Act) {
#endif
#if LF_WIDEGEMM80 && LF_GRIDIN_H16_SM12 && defined(LF_AF3_MAIN_TU)
        if constexpr (std::is_same_v<T, half>) {
          if (lenW(qkvg) == (size_t)C * (size_t)(4 * Wd))
            didGridH16 = widegemm80::tryGridInH16(act, qkvgOut, prs, C, 4 * Wd, Wh(qkvg));
        }
#endif
        if (!didGridH16) linear<T, T>(act, qkvgOut, prs, C, 4 * Wd, qkvg);
        if (gateBias) launchAddGateBias<T>(qkvgOut, gateBias, prs, Wd);
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
        }
#endif
      }
#if (LF_MXFP8_GRID_SM12 || (LF_WIDE_F8_SM12 && !LF_PAIR_FP16) || (LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16) || (LF_GRIDIN16_TMA_SM12 && !LF_PAIR_FP16)) && defined(LF_AF3_MAIN_TU)
      }
#endif
    }
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
    struct Qk32ScopeReset {
      ~Qk32ScopeReset() {
        fl90::QK32_COMPACT_WRITTEN = false;
        fl90::QK32_ATTN = false;
      }
    } qk32ResetGuard;
#endif
    if constexpr (std::is_same_v<T, half>) {
      const float* m = MASK_ALL_ONES ? nullptr : mask;
      const bool trOut = trOutWhole || trOutChunk;
      if (!wide8 && PAIR16 && !outBias && (!tr || RESIDUAL_UNTRANSPOSED || trOut)) {
        const bool gridOut8 = fp8Phase90();
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
        if (fl90::QK32_COMPACT_WRITTEN && gridOut8 && g256K8 && !m)
          lfFailJob("qk32-compact: unexpected gridOut8 consumer for " + pre);
#endif
        if (gridOut8 && g256K8 && !m && (D == 32 || D == 64) && (C % 16) == 0 && (Wd % 16) == 0 && prs <= (size_t)INT_MAX &&
            (!tr || RESIDUAL_UNTRANSPOSED || trOut8Ok)) {
          // Chai-1 reaches the E4M3 ceiling at 8 above ~500 tokens (H100A 8a82e3a); use 4 for Chai-1, 8 elsewhere.
          const float gridOut8Sc = (M.flag("trunk.dialect.chaiMsaFeatures") ? 4.f : 8.f);
          if (GRID_JOIN.want && GRID_JOIN.g8 && r0 == 0 && rows == (size_t)n && !trOut) {
            const float sc = GRID_JOIN.sc8;
            const size_t jors = (size_t)n * 2 * Wd, jops = (size_t)2 * Wd;
            if (D == 64) fl90::runGated8<64>(qkvgOut, bias, stride, GRID_JOIN.g8 + GRID_JOIN.colOff, n, heads, rows, scale, jors, jops, sc);
            else fl90::runGated8<32>(qkvgOut, bias, stride, GRID_JOIN.g8 + GRID_JOIN.colOff, n, heads, rows, scale, jors, jops, sc);
            endG256K8();
            GRID_JOIN.done8 = true;
            continue;
          }
          uint8_t* g8 = scratch<uint8_t>("grid.gathered8", prs * Wd);
          const size_t ors = trOut ? (size_t)Wd : (size_t)n * Wd;
          const size_t ops = trOut ? rows * (size_t)Wd : (size_t)Wd;
          if (D == 64) fl90::runGated8<64>(qkvgOut, bias, stride, g8, n, heads, rows, scale, ors, ops, gridOut8Sc);
          else fl90::runGated8<32>(qkvgOut, bias, stride, g8, n, heads, rows, scale, ors, ops, gridOut8Sc);
          e8Sat("trunk: grid attention output (gridOut8Sc)", g8, prs * Wd);
          endG256K8();
          static LF_TLS std::map<const half*, std::pair<uint8_t*, float>> outW8;
          static LF_TLS bool outW8Hook = false;
          if (!outW8Hook) {
            FORGET_HOOKS.push_back([] {
              for (auto& kv : outW8) { if (kv.second.first) CK(cudaFreeAsync(kv.second.first, STREAM)); }
              outW8.clear();
            });
            outW8Hook = true;
          }
#if LF_VSMOOTH_WIDE_PLUS
          const half* wo = woVsp ? woVsp : Wh(pre + ".outputProjection");
#else
          const half* wo = Wh(pre + ".outputProjection");
#endif
          auto& w8 = outW8[wo];
          if (!w8.first) {
            const size_t e = (size_t)Wd * C;
            const float mx = tri90::absMaxH(wo, e);
            w8.second = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            w8.first = poolAllocT<uint8_t>(e);
            glu90::packW2e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(wo, w8.first, w8.second, Wd, C);
          }
#if LF_GOUTW_GLU90 && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
          // The transposed gather has put every pair back in its physical row.
          // Partial planes still use the strided projection and a separate transition.
          if constexpr (std::is_same_v<T, half>) {
            if (column && trOutWhole && !GRID_JOIN.want && !RESIDUAL_INTO && !mg::splitting(pair) &&
                Wd == C && (C == 320 || C == 448) && hopperKernels() && lfmath::allowApprox() && haccAllowed() &&
                glu90::tryGout8(column->block + ".pairTransition", g8, w8.first, 1.f / (gridOut8Sc * w8.second),
                                reinterpret_cast<__nv_bfloat16*>(pair), prs, C)) {
              column->done = true;
              continue;
            }
          }
#endif
          // GENIE: the width-generic form of gout90K (goutw90.cuh). One kernel reads the gathered
          // rows and the pair block, does the output projection on wgmma and adds the residual in
          // place, replacing the cuBLAS e4m3 GEMM below.
          //
          // Shipped ONLY where it is measured to win a whole fold (issue #5, comment 8074031259):
          //   C == 256 && heads == 8 && D == 32   Protenix-2. Chai-1 also has Wd == 256 but as
          //     4 heads x 64 with a different output scale, and it is not timed, so it keeps cuBLAS.
          //   n >= 600   The weight block is resident per CTA and amortizes over the row tiles that
          //     CTA takes, so the win grows with n and saturates by 800. ABBA, one binary, arms
          //     A B B A, fresh process per arm, warm = mean of folds 2-3, H100 SXM 132 SMs:
          //         n=600   -0.86%   n=800   -1.14%   n=1200   -1.10%   (whole fold)
          //     At 400 it measured -0.27% with only a 2.0x margin over the within-arm spread: a
          //     win, but not one to switch on by default.
          //   8-bit only: tu_launchGoutwE8 instantiates the e4m3 kernel and nothing else.
          // Not byte-identical and cannot be - it replaces an e4m3 cuBLAS product with another
          // e4m3 product at the same scales. Accuracy against stock at n=800: pLDDT 90.04 -> 90.02,
          // pTM 0.5161 -> 0.5172.
          //
          // With --approx only: its accuracy was scored there (goutw90.cuh).
          // A card of 132 SMs or more, where it was timed, and launches of 360,000 rows and up (n = 600 whole): a chunk of a few
          // rows would pay for the resident weight over few tiles (KITE).
#if LF_GOUTW90 && defined(LF_AF3_MAIN_TU)
          static const int gsms = [] { int d, s; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d)); return s; }();
          // The width condition is structural, not a model name. Wd == heads * D, so Wd == C with
          // D == 32 already forces heads == C / 32 - at C == 256 that IS heads == 8, which is why
          // the explicit head count below was redundant. Checked, not asserted: Protenix-2 at
          // n=1000 (--fp8 --approx, H100 SXM) folds to md5 d1066f8613a4 both before and after.
          // Same substitution as #311, one level up. Spelling it this way means adding a width is
          // a change to the width list and nothing else.
          //
          // 320 joins 256 on the measured result below, not on symmetry: with the shared weight
          // block it is -2.89% / -5.17% / -5.23% against cuBLAS at n = 600 / 800 / 1000 and
          // -0.192% whole fold at 1000 (warm ABBA, 0.172% null floor, no overlap between arms).
          // The prs >= 360,000 row gate already excludes n = 400, the only length that loses.
          // 448 is NOT here: it measures +8.43% / +5.40% at n = 800 / 1000, because RG=4 does
          // not fit at that width (TILE 49,152 against 320's 40,960) so it caps at twelve
          // warps per SM instead of sixteen.
          // (448: LF_GOUTW448. 512 and heads of 64, Chai-1's: LF_GOUTW_MORE. Nothing below reads the head width, runGated8 writes g8
          // for both; they wait for an accuracy score of their own. goutw90.cuh)
          const bool gwMore = (C == 512 && (LF_GOUTW_MORE || LF_GOUTW_MORE512)) || (D == 64 && (LF_GOUTW_MORE || LF_GOUTW_MORE_D64));
          bool sizeOk = prs >= (size_t)LF_GOUTW_MINPRS;
#if LF_GOUTW_SHORT
          // prs is local to a chunk. Never lower the floor for a partial
          // row pass, even when trOutChunk is false.
          // (from 224 tokens on for Protenix-2 and 336 for Mol-1: no gain at 200 and, for Mol-1, at 256 to 320. H100, warm folds)
          if (!sizeOk && LF_GOUTW_MINPRS == 360000 && n >= (C == 320 ? 336 : 224) && n < 600 && r0 == 0 &&
              rows == (size_t)n && D == 32 && C == goutw90::shortWidth && !mg::splitting(pair))
            sizeOk = true;
#endif
          if (haccAllowed() && !trOutChunk && Wd == C && (C == 256 || C == 320 || C == 512 || (LF_GOUTW448 && C == 448) || ((LF_GOUTW384 || LF_GOUTW384_BRIDGE) && C == 384)) &&
              ((D == 32 && C != 512) || gwMore) && gsms >= 132 && sizeOk) {
            goutw90::Params gp{};
            gp.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, g8, { (uint64_t)Wd, prs, 1 }, { (uint64_t)Wd, prs * Wd }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            gp.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, into(pair), { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                               std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            gp.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.first, { (uint64_t)Wd, (uint64_t)C, 1 }, { (uint64_t)Wd, (uint64_t)C * Wd },
                               { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            gp.ob = nullptr;
            gp.n = n; gp.a0 = (int)r0; gp.tilesRow = (n + 63) / 64;
            gp.tiles = (int)(prs / n) * gp.tilesRow; gp.tr = false;
            gp.rowPass = !tr;   // the direction, as against gp.tr, which is the layout
            // The moment sink comes from the named scratch arena, asked for on every armed pass
            // and FATAL if it cannot be served (PLUMB, issue 5 #8111870104). The old form grew a
            // private cudaMalloc and left the reader off when it failed, which changed the order
            // the sums come in - so the last digits of a fold depended on how much memory was
            // free. It is also released and counted like every other scratch buffer now.
            //
            // Asked for ONLY on a pass that can actually publish (KITE, issue 5 #8113966027).
            // The launcher's own wholePlane test is reproduced here because the request happens
            // first: gp.tiles == gp.n * gp.tilesRow is the unchunked plane, and the row direction
            // is the one a consumer reads. Gating on at(C) alone reserved the whole n x n plane
            // for chunked passes that write nothing -- a synthetic eligible row pass at n=4096
            // with 256 rows a chunk clears the prs floor on every chunk and publishes on none,
            // so 128 MiB of named capacity was held with zero writers. No OOM was observed; it
            // is capacity that was never going to be filled.
            // !RESIDUAL_INTO: the producer does not even arm where the two passes would be
            // normalising different tensors (PLUMB, issue 5 #8114137399). gridAttention refuses
            // at the reader as well; this keeps the plane from being reserved at all.
            const bool gpWhole = gp.tiles == gp.n * gp.tilesRow;
            // ...and only where the column pass will be read by the packing form of ginw90ManyK, the one that takes them (CODEX's finding)
            gp.alpha = 1.f / (gridOut8Sc * w8.second);
#if LF_PAIR_GOUT_TRANS_256 && (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && !LF_E8_SAT
            if constexpr (std::is_same_v<T, half>) {
              if (column && trOutWhole && gpWhole && !GRID_JOIN.want && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
                  !mg::splitting(pair) && C == tri90::CZ && Wd == C && D == 32 && PAIR16 && fp8TriHopper() &&
                  hopperKernels() && lfmath::allowApprox() && prs >= (size_t)h90Min() * h90Min()
#if LF_GRIDIN16_TC5
                  && !wide16.qkvg
#endif
              ) {
                const std::string trP = column->block + ".pairTransition";
                if (!isDeadTransition(trP) && !lastTrunkTransition(trP) &&
                    hasW(trP + ".transition1") && hasW(trP + ".transition2") &&
                    hasW(trP + ".inputLayerNormScale") && hasW(trP + ".inputLayerNormOffset") &&
                    !hasW(trP + ".transition1Bias") && !hasW(trP + ".transition2Bias") && !hasW(trP + ".transition1a")) {
                  const size_t w1Len = lenW(trP + ".transition1");
                  const int trI = (w1Len % (2 * (size_t)C) == 0) ? (int)(w1Len / (2 * (size_t)C)) : 0;
#if LF_LIVE_UNITS_256_GRAN
                  if ((trI == 512 || trI == 1024 || (trI >= 128 && trI <= 1024 && (trI % 128) == 0)) &&
#else
                  if ((trI == 512 || trI == 1024) &&
#endif
                      tri90::goutTransition256(g8, w8.first, gp.alpha, pair, prs, trP + ".", trI)) {
                    column->done = true;
                    continue;
                  }
                }
              }
            }
#endif
#if LF_PAIR_COL_LN90
            if constexpr (std::is_same_v<T, half>) {
              if (column && trOutWhole && gpWhole && !GRID_JOIN.want && !RESIDUAL_INTO && !mg::splitting(pair) &&
                  n >= std::max<int>(256, LF_GOUTW_LN90_MIN) && D == 32 && (C == 320 || C == 448 || (LF_GOUTW384_BRIDGE && C == 384)) && hopperKernels() && lfmath::allowApprox() &&
#if LF_GRIDIN16_TC5
                  !wide16.qkvg &&
#endif
                  projectColumn90(column->block, gp, gsms, C, prs, g8, w8.first,
                                  reinterpret_cast<__nv_bfloat16*>(pair), reinterpret_cast<uint8_t*>(qkvgOut))) {
                column->done = true;
                continue;
              }
            }
#endif
#if LF_PAIR_ROW90
            // Join only a pass that would run goutw90K. Its default K and
            // N walks are the same as the joined projection's. Both halves
            // must have the packed, whole-plane layout.
            if (bridge && !tr && gpWhole && ginPacked && n >= 256 && D == 32 &&
                (C == 448 || (C == 320 && (LF_GOUTW_RING320 || !LF_GOUTW_WALK)) ||
                 (LF_PAIR_BRIDGE_256 && C == 256) || (LF_GOUTW384_BRIDGE && C == 384 && n >= 400)) &&
                !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !GRID_JOIN.want) {
              bridge->source = {g8, w8.first, gp.alpha};
              bridge->fallback = gp;
              bridge->sms = gsms;
              continue;
            }
#endif
            if (ginmoments::at(C) && gpWhole && ginPacked && !RESIDUAL_INTO && (LF_GIN_MOMENTS_BOTH || gp.rowPass))
              gp.stats = scratch<float2>("gout.moments", (size_t)n * (size_t)n);
            if (goutw90::tu_launchGoutwE8(gp, C, Wd, gsms, STREAM)) continue;
          }
#endif
          if (trOutChunk)
            fp8GemmTN(C, (int)rows, Wd, 1.f / (gridOut8Sc * w8.second), w8.first, Wd, 0, g8, Wd, (long long)rows * Wd,
                      pairRow(into(pair), r0, C), C, (long long)n * C, n, CUDA_R_16BF, 1.f);
          else
            fp8GemmTN(C, (int)prs, Wd, 1.f / (gridOut8Sc * w8.second), w8.first, Wd, 0, g8, Wd, 0,
                      pairRow(into(pair), r0 * n, C), C, 0, 1, CUDA_R_16BF, 1.f);
          continue;
        }
        using B16 = __nv_bfloat16;
        if (GRID_JOIN.want && GRID_JOIN.g16 && r0 == 0 && rows == (size_t)n && !trOut && !m && !flashRegStaged() && !FLASH_QHI &&
            D == 64 && rows >= 64 && fl90::use(n, rows)) {
          fl90::run<B16, 64>(qkvgOut, bias, stride, GRID_JOIN.g16 + GRID_JOIN.colOff, n, heads, rows, scale, nullptr,
                             (size_t)n * 2 * Wd, (size_t)2 * Wd);
          endG256K8();
          GRID_JOIN.done16 = true;
          continue;
        }
#if LF_MOL1_SHORT320 && defined(LF_AF3_MAIN_TU)
        P16* g16 = short320.out ? static_cast<P16*>(short320.out) :
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12
            (mx8go12::CHAI_JOIN.want && !mx8go12::CHAI_JOIN.rowDone && pre == mx8go12::CHAI_JOIN.rowPre &&
             !tr && r0 == 0 && rows == (size_t)n && Wd == 256 && C == 256 &&
             into(pair) == mx8go12::CHAI_JOIN.pairDst && mx8go12::CHAI_JOIN.rowG16)
                ? mx8go12::CHAI_JOIN.rowG16 :
#endif
            scratch<P16>("grid.gathered", prs * Wd);
        bool directDone = short320.done;
#else
        P16* g16 =
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
            (mx8go12::CHAI_JOIN.want && !mx8go12::CHAI_JOIN.rowDone && pre == mx8go12::CHAI_JOIN.rowPre &&
             !tr && r0 == 0 && rows == (size_t)n && Wd == 256 && C == 256 &&
             into(pair) == mx8go12::CHAI_JOIN.pairDst && mx8go12::CHAI_JOIN.rowG16)
                ? mx8go12::CHAI_JOIN.rowG16 :
#endif
            scratch<P16>("grid.gathered", prs * Wd);
        bool directDone = false;
#endif
#if LF_WIDE_F8_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        if (f8w12ChunkOk) {
          if (m || FLASH_QHI || FLASH_QLO || !g16 || (((uintptr_t)g16) & 15u) != 0) {
            fprintf(stderr, "grid attention: f8wide12 buffer contract violated\n");
            lfExit(1);
          }
          const size_t ors8 = trOut ? (size_t)Wd : (size_t)n * (size_t)Wd;
          const size_t ops8 = trOut ? (LF_GRID_DIRECT ? rows * (size_t)Wd : (size_t)n * (size_t)Wd) : (size_t)Wd;
          const int sw8 = n >= 3500 ? 4 : FA2_SW_SMALL;
          if (!f8w12::runConsumer(f8wBuf, bias, stride, g16, n, heads, rows, sw8, ors8, ops8)) {
            CK(cudaGetLastError());
            fprintf(stderr, "grid attention: f8wide12 launch failed\n");
            lfExit(1);
          }
          CK(cudaGetLastError());
          directDone = true;
        }
#endif
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
        uint8_t* goutSfG8 = nullptr;
#if LF_MXFP8_GOUT_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
        mx8go12::PreparedContig goutPrep{};
#endif
#endif
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && defined(LF_AF3_MAIN_TU)
        if (spWide && !m && (R >= (size_t)n || R % sparsegrid80::WIDE_RB == 0) &&
            (r0 % sparsegrid80::WIDE_RB == 0) && (rows % sparsegrid80::WIDE_RB == 0 || r0 + rows == (size_t)ghi) &&
            sparsegrid80::eligibleWide(ccOf(), n, heads, D, rows, sp80WidePre)) {
          if (gridWideBias.launch(qkvgOut, bias, stride, g16, n, heads, R, r0, rows, scale, trOut)) {
            fl90::PV_HACC_USED = true;
            CK(cudaGetLastError());
            directDone = true;
          }
        }
#if LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0)
        if (!directDone && spWideSafe && !m && (R >= (size_t)n || R % sparsegrid80::WIDE_RB == 0) &&
            (r0 % sparsegrid80::WIDE_RB == 0) && (rows % sparsegrid80::WIDE_RB == 0 || r0 + rows == (size_t)ghi) &&
            sg80_wide_safe::eligibleCall(ccOf(), n, C, heads, D, rows, pre.c_str())) {
          if (gridWideBias.launchSafe(qkvgOut, bias, stride, g16, n, heads, R, r0, rows, scale, trOut,
                                      sg80_wide_safe::STATE.nkKeep, sg80_wide_safe::STATE.chainFloor)) {
            fl90::PV_HACC_USED = true;
            CK(cudaGetLastError());
            directDone = true;
            ++sg80SafeSparseChunks;
          }
        }
#endif
#endif
#if LF_SPARSE_GRID80_D64 && defined(LF_AF3_MAIN_TU)
        if (!directDone && spD64 && !m && (R >= (size_t)n || R % sparsegrid80_d64::D64_RB == 0) &&
            (r0 % sparsegrid80_d64::D64_RB == 0) && (rows % sparsegrid80_d64::D64_RB == 0 || r0 + rows == (size_t)ghi) &&
            sparsegrid80_d64::eligible(ccOf(), n, heads, D, rows, pre.c_str())) {
          char* spMeta = scratch<char>("grid.sp.meta", sparsegrid80_d64::metaBytes(n, rows, heads));
          if (sparsegrid80_d64::launch<P16>(qkvgOut, bias, stride, g16, n, heads, rows, scale, trOut,
                                            spMeta, fl90::pvOvfDev(), STREAM)) {
            fl90::PV_HACC_USED = true;
            CK(cudaGetLastError());
            directDone = true;
          }
        }
#endif
        if (!directDone) {
#if LF_TRIATTN_CROSSQK_S2
          if (crossQkPackedWide) {
            // Producer (canRunWide) verified approxAllowed(2), ccAllowed, !hasQBias, and !FLASH_QHI && !FLASH_QLO.
            const size_t orsCqk = trOut ? (size_t)Wd : (size_t)n * (size_t)Wd;
            const size_t opsCqk = trOut ? (LF_GRID_DIRECT ? rows * (size_t)Wd : (size_t)n * (size_t)Wd) : (size_t)Wd;
            if (!crossqk_s2::runPacked32<P16>(qkvgOut, bias, stride, g16, n, heads, rows, orsCqk, opsCqk))
              lfFailJob("crossqk_s2: packed wide consumer declined 3*Wd buffer");
            directDone = true;
          } else
#endif
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
          if (mpfaMade) {
            const size_t ors = trOut ? (size_t)Wd : (size_t)n * (size_t)Wd;
            const size_t ops = trOut ? (LF_GRID_DIRECT ? rows * (size_t)Wd : (size_t)n * (size_t)Wd) : (size_t)Wd;
            const int sw = n >= 3500 ? 4 : FA2_SW_SMALL;
            unsigned* ovf = fl90::pvOvfSlot();
            if (!ovf) ovf = capturingNow() ? nullptr : fl90::pvOvfDev();
            uint8_t* sfG8Ptr = nullptr;
#if LF_MXFP8_GOUT_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
            if (Wd == 512 && C == 512 && mpfaBuf.useFp4 &&
                !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !outBias &&
                (!trOutChunk || (trOutWhole && r0 == 0 && rows == (size_t)n)) &&
                ((ors % 512u) == 0u) && ((ops % 512u) == 0u)) {
              P16* pdstCheck = trOutChunk ? reinterpret_cast<P16*>(into(pair))
                                          : reinterpret_cast<P16*>(pairRow(into(pair), r0 * n, C));
              goutPrep = mx8go12::prepareContig(pre, g16, pdstCheck, prs, Wd, C);
              if (goutPrep.p) {
                const size_t g8Bytes = (prs * 512u + 255u) & ~(size_t)255u;
                sfG8Ptr = reinterpret_cast<uint8_t*>(g16) + g8Bytes;
              }
            }
#endif
#if LF_PAIR_FP16
            mpfa12::launchAttnHalf(mpfaBuf, bias, stride, g16, ors, ops, sw, ovf, STREAM, sfG8Ptr);
#else
            mpfa12::launchAttnBf16(mpfaBuf, bias, stride, g16, ors, ops, sw, ovf, STREAM, sfG8Ptr);
#endif
            CK(cudaGetLastError());
            directDone = true;
            goutSfG8 = sfG8Ptr;
          } else
#endif
          {
#if LF_SEER_SM89 && LF_SEER_SM89_WIDE && defined(LF_AF3_MAIN_TU)
            seer_sm89::Scope seerSm89Arm16(seer_sm89::SPARSE_PASS && fl90::pairformerSparseEligible(pre.c_str()) && lfmath::allowApprox() &&
                                            D == 32 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED && !m && !FLASH_QHI && !FLASH_QLO, (int)r0);
#endif
#if LF_CHERNOFF32_SEER && defined(LF_AF3_MAIN_TU)
            chernoff32_seer::Scope ch32Arm16(chernoff32_seer::SPARSE_PASS && fl90::pairformerSparseEligible(pre.c_str()) && lfmath::allowApprox() &&
                                             D == 32 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED && !m && !FLASH_QHI && !FLASH_QLO, (int)r0);
#endif
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && \
    LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12 && \
    LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
            if (mol1F8Ok) {
              if (m || FLASH_QHI || FLASH_QLO || !g16 || (((uintptr_t)g16) & 15u) != 0) {
                fprintf(stderr, "grid attention: f8l128 buffer contract violated\n");
                lfExit(1);
              }
              const size_t ors8 = trOut ? (size_t)Wd : (size_t)n * (size_t)Wd;
              const size_t ops8 = trOut ? (LF_GRID_DIRECT ? rows * (size_t)Wd : (size_t)n * (size_t)Wd) : (size_t)Wd;
              const int sw8 = n >= 3500 ? 4 : FA2_SW_SMALL;
              unsigned* ovf8 = fl90::pvOvfSlot();
              if (!ovf8) ovf8 = capturingNow() ? nullptr : fl90::pvOvfDev();
#if LF_MOL1_F8L128_VT8_SM12
              if (!mol1F8.vt8) {
                dim3 vpg((unsigned)((mol1NK + 63) / 64), (unsigned)rows);
                fp8VtK<<<vpg, 256, (size_t)Wd * 65u, STREAM>>>(mol1F8.v8, mol1Vt8, n, mol1NK, Wd);
                CK(cudaGetLastError());
              }
#else
              dim3 vpg((unsigned)((mol1NK + 63) / 64), (unsigned)rows);
              fp8VtK<<<vpg, 256, (size_t)Wd * 65u, STREAM>>>(mol1F8.v8, mol1Vt8, n, mol1NK, Wd);
              CK(cudaGetLastError());
#endif
              if (!fg2rl2::launchBf16F8RR4(mol1F8.g16, mol1F8.q8, mol1F8.k8, mol1Vt8,
                                           bias, stride, g16, n, mol1NK, heads, rows, sw8, ors8, ops8, ovf8, STREAM)) {
                CK(cudaGetLastError());
                fprintf(stderr, "grid attention: f8l128 launch failed\n");
                lfExit(1);
              }
              CK(cudaGetLastError());
              directDone = true;
            } else
#endif
#if LF_DEAD_QK_HEADS && defined(LF_AF3_MAIN_TU)
            {
              {
                const int deadLiveH = deadqk::liveHeadsOf(pre, heads);
                const int nDead = heads - deadLiveH;
                const int allocDead = std::max(nDead, deadqk::MAX_DEAD_HEADS);
                const bool useDeadQk = (nDead > 0 && !deadPUnavailable && D == 32 && bias && !m &&
                                        !flashRegStaged() && !FLASH_QHI && !fl90::PV_HACC_OFF &&
                                        !fl90::PV_HACC_HOLD && !fl90::use(n, rows) && ccOf() != 100 &&
                                        deadqk::ready16(ccOf()) && (stride & 7) == 0 &&
                                        !(((uintptr_t)qkvgOut | (uintptr_t)bias | (uintptr_t)g16) & 15));
                half* deadP = nullptr;
                if (useDeadQk) {
                  const bool capturing = capturingNow();
                  if (!capturing || fl90::pvOvfSlot())
                    deadP = deadqk::probabilityBuffer<half>("deadqk.P16", (size_t)allocDead * n * stride, capturing);
                  deadPUnavailable = !deadP;
                }
                if (deadP) {
                  bool needPv = (deadLiveH == 0);
                  if (deadLiveH > 0) {
                    deadqk::LiveHeadsScope dqkScope(deadLiveH);
                    directDone = flashGrid2RDirect<P16>(qkvgOut, bias, stride, m, g16, n, heads, D, rows, scale, trOut);
                    needPv = directDone && dqkScope.honored();
                  } else {
                    directDone = true;
                  }
                  if (directDone && needPv) {
                    if (!deadPComputed) {
                      deadqk::launchSoftmax16(bias, deadP, deadLiveH, nDead, n, stride, STREAM);
                      deadPComputed = true;
                    }
                    const size_t W_dqk = (size_t)heads * D;
                    const size_t rs_dqk = (size_t)n * 4 * W_dqk, ps_dqk = 4 * W_dqk;
                    const size_t ors_dqk = trOut ? W_dqk : (size_t)n * W_dqk;
                    const size_t ops_dqk = trOut ? (LF_GRID_DIRECT ? rows * W_dqk : (size_t)n * W_dqk) : W_dqk;
                    unsigned* ovfDqk = fl90::pvOvfDev();  // capture hit was checked before live work
                    fl90::PV_HACC_USED = true;
                    deadqk::launchPv16<P16>(qkvgOut, deadP, stride, g16, deadLiveH, nDead,
                                            n, heads, rows, rs_dqk, ps_dqk, ors_dqk, ops_dqk, ovfDqk, STREAM);
                  }
                }
              }
              if (!directDone)
                directDone = flashGrid2RDirect<P16>(qkvgOut, bias, stride, m, g16, n, heads, D, rows, scale, trOut);
            }
#else
            directDone = flashGrid2RDirect<P16>(qkvgOut, bias, stride, m, g16, n, heads, D, rows, scale, trOut);
#endif
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12 && LF_BILINEAR_QK_D32_ANY
            if (fl90::QK32_COMPACT_WRITTEN && !directDone)
              lfFailJob("qk32-compact: direct attention refused compacted buffer for " + pre);
#endif
#if LF_SEER_SM89 && defined(LF_AF3_MAIN_TU)
            seer_sm89::clearFused();
#endif
          }
        }
        if (directDone) {
          endG256K8();
          if (trOutChunk) {
            bool didOut = false;
#if LF_MXFP8_GOUT_SM12 && LF_GOUT_IF2_SM12 && defined(LF_AF3_MAIN_TU)
            if (trOutWhole && r0 == 0 && rows == (size_t)n)
              didOut = mx8go12::runContig(pre, g16, reinterpret_cast<P16*>(into(pair)), prs, Wd, C,
#if LF_MPFA12_SM12
                                          goutSfG8, goutPrep.p ? &goutPrep : nullptr
#else
                                          nullptr, nullptr
#endif
                                          );
#endif
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
            if (!didOut)
              didOut = mx8g12::runGridOutTrChunk(pre, g16, Wh(pre + ".outputProjection"),
                                                 into(pair), C, Wd, n, r0, rows);
#endif
            if (!didOut)
              didOut = gridout80::tryRun<gridout80::LAYOUT_TR_CHUNK, false>(
                  pre, g16, nullptr, into(pair), Wd, C, n, r0, rows, prs);
            if (!didOut)
              linearStrided<P16, P16>(g16, Wd, rows * Wd, reinterpret_cast<P16*>(pairRow(into(pair), r0, C)), C,
                                      (size_t)n * C, (int)rows, n, Wd, C, pre + ".outputProjection", 1.f);
          } else {
            bool didOutC = false;
#if LF_GOUT16_GLU_WIDE && (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
            if (column && trOutWhole && !GRID_JOIN.want && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
                !mg::splitting(pair) && Wd == C && (C == 320 || C == 384 || C == 448) &&
                glu90::tryGoutFusedWide16(column->block + ".pairTransition", pre + ".outputProjection",
                                          g16, reinterpret_cast<__nv_bfloat16*>(pair), prs, C)) {
              column->done = true;
              didOutC = true;
            }
#endif
#if LF_GOUT16_GIN_WIDE && LF_PAIR_ROW90 && defined(LF_AF3_MAIN_TU)
            if (!didOutC && !tr && bridge && r0 == 0 && rows == (size_t)n && !GRID_JOIN.want && !RESIDUAL_INTO &&
                !RESIDUAL_UNTRANSPOSED && !mg::splitting(pair) && Wd == C && (C == 320 || C == 384) &&
                hopperKernels() && !fp8Asked90() && !fp8TriHopper() && ginw90::mode16() >= 2 &&
                haccAllowed() && approxAllowed(2) && fl90::trunkHacc16() && mg::WORLD == 1 &&
                tr90::wideHaccFlag() != nullptr && !outBias) {
              const std::string ow = pre + ".outputProjection";
              if (lenW(ow) == (size_t)C * C && (((uintptr_t)g16 | (uintptr_t)pairRow(into(pair), 0, C)) & 15) == 0 &&
                  ginw90::getPackedWoutRow16(Wh(ow), C, !capturingNow()) != nullptr) {
                bridge->row16 = { g16, Wh(ow), reinterpret_cast<__nv_bfloat16*>(pairRow(into(pair), 0, C)) };
                bridge->row16OutW = ow;
                bridge->row16Prs = prs;
                bridge->row16Wd = Wd;
                didOutC = true;
              }
            }
#endif
#if LF_MXFP8_GOUT_SM12 && LF_MXFP8_WIDE_SM12 && (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12 && defined(LF_AF3_MAIN_TU)
#if LF_MPFA12_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
            if (!didOutC && !goutSfG8)
#else
            if (!didOutC)
#endif
              didOutC =
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12
                  (mx8go12::CHAI_JOIN.want && (pre == mx8go12::CHAI_JOIN.rowPre || mx8go12::CHAI_JOIN.rowDone)) ? false :
#endif
                  mx8w12::tryRunGout(pre, g16,
                                     reinterpret_cast<P16*>(pairRow(into(pair), r0 * n, C)), prs, Wd, C);
#endif
#if LF_MXFP8_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
            if (!didOutC)
              didOutC = mx8go12::runContig(pre, g16,
                                           reinterpret_cast<P16*>(pairRow(into(pair), r0 * n, C)), prs, Wd, C
#if LF_MPFA12_SM12 && defined(LF_GOUT_IF2_SM12) && LF_GOUT_IF2_SM12
                                           , goutSfG8, goutPrep.p ? &goutPrep : nullptr
#endif
                                           );
#endif
            if (!didOutC)
              didOutC = gridout80::tryRun<gridout80::LAYOUT_CONTIG, false>(
                  pre, g16, nullptr, into(pair), Wd, C, n, r0, rows, prs);
            if (!didOutC)
              linear<P16, P16>(g16, reinterpret_cast<P16*>(pairRow(into(pair), r0 * n, C)), prs, Wd, C, pre + ".outputProjection", false, 1.f);
          }
          continue;
        }
      }
      if (!PAIR16 && !outBias && trOut) {
        half* gh = scratch<half>("grid.gathered", prs * Wd);
#if LF_CHERNOFF32_SEER && defined(LF_AF3_MAIN_TU)
        chernoff32_seer::Scope ch32Arm32(chernoff32_seer::SPARSE_PASS && fl90::pairformerSparseEligible(pre.c_str()) && lfmath::allowApprox() &&
                                         D == 32 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED && !m && !FLASH_QHI && !FLASH_QLO, (int)r0);
#endif
        if (flashGrid2RDirect<half>(qkvgOut, bias, stride, m, gh, n, heads, D, rows, scale, true)) {
          endG256K8();
          if (trOutChunk)
            linearStrided<half, float>(gh, Wd, rows * Wd, into(pair) + r0 * C, C, (size_t)n * C, (int)rows, n, Wd, C,
                                       pre + ".outputProjection", 1.f);
          else
            linear<half, float>(gh, into(pair), prs, Wd, C, pre + ".outputProjection", false, 1.f);
          continue;
        }
      }
    }
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
    if (mx8go12::CHAI_JOIN.rowDone && pre == mx8go12::CHAI_JOIN.colPre) mx8go12::flushChaiJoinRow();
#endif
    T* gathered = scratch<T>("grid.gathered", prs * Wd);
    bool wideDone = false;
    if constexpr (std::is_same_v<T, half>) if (wide8) {
      uint8_t* kv8 = scratch<uint8_t>("grid.kv8", prs * 2 * Wd);
      packKv8K<<<blocks(prs * Wd / 8), 256, 0, STREAM>>>(qkvgOut, kv8, kv8 + prs * Wd, prs, Wd);
      flash8Run(qkvgOut, kv8, kv8 + prs * Wd, bias, stride, gathered, n, heads, rows, scale, nullptr);
      wideDone = true;
    }
    if (!wideDone)
      flashGrid<T>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D,
                   r0, rows, tr, scale);       // (no mask when every token is real: the unmasked kernel)
    endG256K8();
    if (!tr && !outBias) {
      if constexpr (std::is_same_v<T, half>)
        if (PAIR16 && gridout80::tryRun<gridout80::LAYOUT_CONTIG, true>(pre, gathered, nullptr, into(pair), Wd, C, n, r0, rows, prs)) continue;
      linearIntoPairRows<T>(gathered, into(pair), r0 * n, prs, Wd, C, pre + ".outputProjection");
      continue;
    }
    if (tr && !outBias && RESIDUAL_UNTRANSPOSED) {
      // the residual kept untransposed (the parallel pair block's): added at the rows' own positions
      if constexpr (std::is_same_v<T, half>)
        if (PAIR16 && gridout80::tryRun<gridout80::LAYOUT_CONTIG, true>(pre, gathered, nullptr, into(pair), Wd, C, n, r0, rows, prs)) continue;
      linearIntoPairRows<T>(gathered, into(pair), r0 * n, prs, Wd, C, pre + ".outputProjection");
      continue;
    }
    if constexpr (std::is_same_v<T, half>) {
      if (tr && !outBias && !PAIR16) {
        // the output projection added into the pair where it belongs, (j, r), by the GEMM itself (the unfused column
        // direction's two GEMMs strided in place; the gathered-and-scattered arm removed in 40aeaf6)
        linearStrided<T, float>(gathered, Wd, (size_t)n * Wd, into(pair) + r0 * C, (size_t)n * C, C, n, (int)rows, Wd, C,
                                pre + ".outputProjection", 1.f);
        continue;
      }
    }
    if constexpr (std::is_same_v<T, half>) {
      if (PAIR16 && !outBias) {     // (a bf16 pair: the product in f16, added where it belongs)
        if (tr && !RESIDUAL_UNTRANSPOSED &&
            gridout80::tryRun<gridout80::LAYOUT_TR_SCATTER, true>(pre, gathered, nullptr, into(pair), Wd, C, n, r0, rows, prs)) continue;
        T* o16 = scratch<T>("grid.out16", prs * C);
        linear<T, T>(gathered, o16, prs, Wd, C, pre + ".outputProjection");
        addGridK<P16, T><<<blocks((C & 7) == 0 ? prs * C / 8 : prs * C / 4), 256, 0, STREAM>>>(into(pair), o16, n, C, r0, rows, tr);
        continue;
      }
      if (PAIR16 && outBias) {
        if ((!tr || RESIDUAL_UNTRANSPOSED) &&
            gridout80::tryRun<gridout80::LAYOUT_CONTIG, true>(pre, gathered, outBias, into(pair), Wd, C, n, r0, rows, prs)) continue;
        if (tr && !RESIDUAL_UNTRANSPOSED &&
            gridout80::tryRun<gridout80::LAYOUT_TR_SCATTER, true>(pre, gathered, outBias, into(pair), Wd, C, n, r0, rows, prs)) continue;
      }
    }
    float* o = scratch<float>("grid.out", prs * C);
    linear<T, float>(gathered, o, prs, Wd, C, pre + ".outputProjection");
    if (outBias) launchAddBiasK(o, outBias, prs, C);
    WITH_PAIR_T(addGridK<PT, float><<<blocks(prs * C / 4), 256, 0, STREAM>>>(into(pair), o, n, C, r0, rows, tr && !RESIDUAL_UNTRANSPOSED));
  }
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && LF_SPARSE_GRID80_WIDE_SAFE != 0 && (!defined(LF_AF2_ONLY) || LF_AF2_ONLY == 0) && defined(LF_AF3_MAIN_TU)
  if (sg80_wide_safe::STATE.active) {
    if (sg80SafeSparseChunks > 0 && sg80SafeSparseChunks == sg80SafeChunks) {
      sg80_wide_safe::recordSparse(capturingNow());
    } else if (sg80_wide_safe::isPairformerBlock(pre.c_str())) {
      sg80_wide_safe::recordDensePairformer(capturingNow());
    } else {
      sg80_wide_safe::recordDenseOther(capturingNow());
    }
  }
#endif
#if LF_GRID90_STREAM_WHOLE_MODELS
  const bool g90StreamRelease = g90Whole && streamNorm && !GRID_JOIN.want;
#else
  constexpr bool g90StreamRelease = false;
#endif
  if ((anyStreamWhole || g90StreamRelease) && R >= (size_t)n && !capturingNow()) {
#if LF_GOUT16_GIN_WIDE && LF_PAIR_ROW90
    if (bridge && bridge->row16.g16)
      releaseScratchStream({ "grid.qkvg", "grid.out16", "grid.out" });
    else
      releaseScratchStream({ "grid.qkvg", "grid.gathered", "grid.out16", "grid.out" });
#else
    releaseScratchStream({ "grid.qkvg", "grid.gathered", "grid.out16", "grid.out" });
#endif
#if LF_GRID90_STREAM_WHOLE_MODELS
#if LF_PAIR_ROW90
    if (g90StreamRelease && !(bridge && bridge->source.x)) releaseScratchStream({ "grid.gathered8" });
#else
    if (g90StreamRelease) releaseScratchStream({ "grid.gathered8" });
#endif
#endif
#if LF_SPARSE_GRID80_D64 && defined(LF_AF3_MAIN_TU)
    if (LF_SPARSE_GRID80_WIDE_SM80 || spD64) releaseScratchStream({ "grid.sp.meta" });
#else
    if (LF_SPARSE_GRID80_WIDE_SM80) releaseScratchStream({ "grid.sp.meta" });
#endif
  }
  if (mg::splitting(pair)) mg::exchange(tr && !RESIDUAL_UNTRANSPOSED, n, C, PAIR16 ? 2 : 4, n, 1);
}
#else
;
#endif

// Run parallel gridRow + gridCol and fuse both output projections into ONE K=2*Wd GEMM into dst.
LF_ONCE_P bool gridAttentionJoined256(float* src, float* dst, const float* mask, int n, int C,
                                   const std::string& preRow, const std::string& preCol, bool swapBias)
#if LF_BODY_P
{
  static const bool joinOn = true;
  if (!joinOn || !PAIR16 || !MASK_ALL_ONES || TIGHT_STACK || mg::splitting(src) || C != 256) return false;
  const int heads = (int)M.meta(preRow + ".heads"), D = (int)M.meta(preRow + ".dimension"), Wd = heads * D;
  if (D != 64 || Wd != 256 || heads != 4 || !fl90::use(n, n) || flashRegStaged() || FLASH_QHI) return false;
  if (hasW(preRow + ".outputProjectionBias") || hasW(preCol + ".outputProjectionBias")) return false;
  const size_t pairs = (size_t)n * n;
  if (pairs > (size_t)INT_MAX || pairs * 4 * Wd * 2 > (size_t)4 * 1024 * 1024 * 1024ULL) return false;
  const bool f8 = fp8TriHopper() && true &&
                  true;
  if (f8) {
    const float baseSc = (M.flag("trunk.dialect.chaiMsaFeatures") ? 4.f : 8.f);
    static LF_TLS std::map<std::pair<const half*, const half*>, std::tuple<uint8_t*, float, float, float>> joinW8;
    static LF_TLS bool hook8 = false;
    if (!hook8) {
      FORGET_HOOKS.push_back([] {
        for (auto& kv : joinW8) { if (std::get<0>(kv.second)) CK(cudaFreeAsync(std::get<0>(kv.second), STREAM)); }
        joinW8.clear();
      });
      hook8 = true;
    }
    const half *wo1 = Wh(preRow + ".outputProjection"), *wo2 = Wh(preCol + ".outputProjection");
    auto& entry = joinW8[{wo1, wo2}];
    if (!std::get<0>(entry)) {
      const size_t e = (size_t)Wd * C;
      const float mx1 = tri90::absMaxH(wo1, e), mx2 = tri90::absMaxH(wo2, e);
      const float s1 = mx1 > 0.f ? exp2f(floorf(log2f(448.f / mx1))) : 1.f;
      const float s2 = mx2 > 0.f ? exp2f(floorf(log2f(448.f / mx2))) : 1.f;
      // Keep both weight matrices at full e4m3 scale; match products by scaling the higher-s half's activations down (<= baseSc, zero saturation).
      const float sMin = std::min(s1, s2);
      const float sc1 = baseSc * (sMin / s1), sc2 = baseSc * (sMin / s2);
      uint8_t* w8 = poolAllocT<uint8_t>(2 * e);
      packJoinW2e4K<<<(unsigned)((2 * e + 255) / 256), 256, 0, STREAM>>>(wo1, wo2, w8, s1, s2, Wd, C);
      entry = {w8, 1.f / (baseSc * sMin), sc1, sc2};
    }
    uint8_t* g8 = scratch<uint8_t>("grid.joined8", pairs * 2 * Wd);
    GRID_JOIN = GridJoinState{true, false, false, g8, nullptr, 0, std::get<2>(entry)};
    RESIDUAL_UNTRANSPOSED = false;
    gridAttention<half>(src, mask, n, C, heads, D, preRow, false, swapBias);
    const bool ok1 = GRID_JOIN.done8;
    GRID_JOIN = GridJoinState{true, false, false, g8, nullptr, (size_t)Wd, std::get<3>(entry), GRID_JOIN.rows};
    RESIDUAL_UNTRANSPOSED = true;
    gridAttention<half>(src, mask, n, C, heads, D, preCol, true, swapBias);
    const bool ok2 = GRID_JOIN.done8;
    GRID_JOIN = GridJoinState{};
    RESIDUAL_UNTRANSPOSED = false;
    // (no room for every row in one chunk: each call has then added its own chunks into the residual, and nothing is left to do)
    if (!ok1 && !ok2) return true;
    if (!ok1 || !ok2) { fprintf(stderr, "gridAttentionJoined256: only one half took the 8-bit path\n"); lfExit(1); }
    e8Sat("trunk: grid attention output (joined)", g8, pairs * 2 * Wd);
    fp8GemmTN(C, (int)pairs, 2 * Wd, std::get<1>(entry), std::get<0>(entry), 2 * Wd, 0, g8, 2 * Wd, 0,
              dst, C, 0, 1, CUDA_R_16BF, 1.f);
    return true;
  }
  using B16 = __nv_bfloat16;
  static LF_TLS std::map<std::pair<const B16*, const B16*>, B16*> joinW16;
  static LF_TLS bool hook16 = false;
  if (!hook16) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : joinW16) { if (kv.second) CK(cudaFreeAsync(kv.second, STREAM)); }
      joinW16.clear();
    });
    hook16 = true;
  }
  const B16 *w1 = Wbf(preRow + ".outputProjection"), *w2 = Wbf(preCol + ".outputProjection");
  B16*& wBoth = joinW16[{w1, w2}];
  if (!wBoth) {
    const size_t bytes = (size_t)Wd * C * sizeof(B16);
    wBoth = poolAllocT<B16>(2 * (size_t)Wd * C);
    CK(cudaMemcpyAsync(wBoth, w1, bytes, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(wBoth + (size_t)Wd * C, w2, bytes, cudaMemcpyDeviceToDevice, STREAM));
  }
  B16* g16 = scratch<B16>("grid.joined16", pairs * 2 * Wd);
  GRID_JOIN = GridJoinState{true, false, false, nullptr, g16, 0, 0.f};
  RESIDUAL_UNTRANSPOSED = false;
  gridAttention<half>(src, mask, n, C, heads, D, preRow, false, swapBias);
  const bool ok1 = GRID_JOIN.done16;
  GRID_JOIN = GridJoinState{true, false, false, nullptr, g16, (size_t)Wd, 0.f, GRID_JOIN.rows};
  RESIDUAL_UNTRANSPOSED = true;
  gridAttention<half>(src, mask, n, C, heads, D, preCol, true, swapBias);
  const bool ok2 = GRID_JOIN.done16;
  GRID_JOIN = GridJoinState{};
  RESIDUAL_UNTRANSPOSED = false;
  // (no room for every row in one chunk: each call has then added its own chunks into the residual, and nothing is left to do)
  if (!ok1 && !ok2) return true;
  if (!ok1 || !ok2) { fprintf(stderr, "gridAttentionJoined256: only one half took the 16-bit path\n"); lfExit(1); }
  const float one = 1.f;
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)pairs, 2 * Wd, &one,
                  wBoth, CUDA_R_16BF, C, g16, CUDA_R_16BF, 2 * Wd, &one,
                  dst, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return true;
}
#else
;
#endif

// Whether a pairformer stack can hold its pair in bf16 (PAIR16): every update it would run has a bf16 form - the
// 128-channel fused triangle (or, where that does not fit, the streaming one from FUSED_WIDE_MIN_TOKENS), the fused
// grid attention and the fused transition - and nothing takes the big-input or parallel paths (the f32 pair's arm on
// the fast path removed in 40aeaf6: --f32 is the float32 path)
inline bool pairBf16Ok(int n, int C, const std::string& B0) {
  // the wider tracks (256, 384, 512): their streaming triangle, the unfused one, the 256-channel and unfused
  // transitions and the unfused grid attention all take a bf16 pair - their big-input forms too (the blocked
  // triangle, the grid attention's streamed norm, the single track's chunked pair logits), which held a wide
  // model's pair in f32 past the line: IntelliFold-2 at 960 tokens 36.6 s there against 34.1 on the ordinary paths
  // (Ampere on: on a Colab T4, which has no f32 -> bf16 conversion instruction, it was level or slower - protenix2's
  // trunk 5654/6045/6589 -> 5725/6102/6602 ms, OpenDDE's 14811/14693 -> 14603/14694 - where the 128-channel track's
  // was 2.7% faster)
  // (any width a multiple of 64 since glu80.cuh: Mol-1's 448 took its pair in f32 for being none of 256, 384 or 512, though every
  // update there - the unfused triangle and grid attention, the generic transition - takes a bf16 pair. Mol-1 at 512 tokens:
  // A100 6.08 -> 5.79 s, GH200 2.69 -> 2.47, RTX PRO 6000 4.63 -> 4.24; its 5CAJ fold 0.118 A from the f32 pair's)
  if (C != 128) return C % 64 == 0 && bf16Tensor();
  bool narrow = triFusedFits<__nv_bfloat16>();
  bool wide = n >= FUSED_WIDE_MIN_TOKENS && fitsSmem(wideTriFitsSmem(128));
  std::string A = B0 + ".pairAttention1";
  // Biased grid attention supports a bf16 pair too: the output bias is added in
  // f32 before the residual and bf16 rounding (addGridK, or the Hopper chain).
  const bool biased = hasW(A + ".gatingQueryBias") || hasW(A + ".outputProjectionBias");
  bool grid = biased || (gridFusedFits() &&
              (int)M.meta(A + ".heads") * (int)M.meta(A + ".dimension") == 128 && (int)M.meta(A + ".heads") <= 16);
  int I = (int)(lenW(B0 + ".pairTransition.transition1") / (2 * (size_t)C));
  bool tr = fitsSmem((size_t)16 * 4 * 2 * (128 + 8) * 2 + 2 * ftStage<128, 16>()) && I % 16 == 0;
  return (narrow || wide) && grid && tr;
}
#include "ada384.cuh"
// The five pair updates of a pairformer/MSA/template block, in AF3's order.
// releaseBetween: each update's scratch given back before the next (the template stack on a card short of room,
// where the triangle's whole-form buffers - 1.8 GB at 1530 tokens - otherwise sat beside the grid attention's) -
// cheap since the scratch pool hands the triangle's pages to the grid attention (common.cuh, scratchPool)
template <class T>
#if LF_GT3_TIN8 || LF_ROWCOL8
void pairUpdates(float* pair, const float* mask, int n, int C, const std::string& pre, bool swap,
                 bool divide, int transitionFactor, bool releaseBetween = false,
                 const std::string& nextOutPre = "", const std::function<void(gout90::FuseTin8&)>& armLnh = nullptr)
#else
void pairUpdates(float* pair, const float* mask, int n, int C, const std::string& pre, bool swap,
                 bool divide, int transitionFactor, bool releaseBetween = false)
#endif
#if LF_BODY_P
{
#if LF_ADA384_ON
  if constexpr (std::is_same_v<T, half>)
    if (ada384::block(into(pair), mask, n, C, pre, swap, divide, releaseBetween)) { stage("pair block"); return; }
#endif
  if constexpr (std::is_same_v<T, half>) {
    static const bool toutTin16On = true &&
                                    true;
    const size_t pairs = (size_t)n * n;
    const int np8Tri = trianglePlaneSize(n, C);
    auto triWholeOk = [&]() {
      if (triangleBiased(pre + ".triangleMultiplicationOutgoing")
#if LF_TRI_WHOLE_FIT_FIX
          || triangleBiased(pre + ".triangleMultiplicationIncoming")
#endif
          ) return false;     // (helixfold3: no fused form reads its biases)
      if (!shortPair(pairs, C)) return true;
      // triangle checks HW == C before asking. Do the same before fusion.
      return lenW(pre + ".triangleMultiplicationOutgoing.projection") == (size_t)2 * C * C &&
             lenW(pre + ".triangleMultiplicationIncoming.projection") == (size_t)2 * C * C &&
             triangleWhole<T>(pair, n, C, np8Tri
#if LF_TRI_WHOLE_FIT_FIX
                              , pre + ".triangleMultiplicationOutgoing"
#endif
                              );
    };
    if (toutTin16On && hopperKernels() && PAIR16 && bf16Tensor() && !fp8TriHopper() && !fp8Tensor() &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
        !TIGHT_STACK && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS && triWholeOk()) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      const int np8 = np8Tri;
      if ((np8 % 16) == 0 && lenW(inPre + ".projection") == (size_t)2 * C * C) {
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
        static const bool toutFold = true;
#else
        constexpr bool toutFold = false;
#endif
#if defined(LF_AF3_MAIN_TU)
        const bool three = toutFold && tout90::tt16ThreeWg(n, np8);
#else
        constexpr bool three = false;
#endif
        const half* win = three
            ? tin90::packed4iFolded64<true>(Wh(inPre + ".projection"), Wh(inPre + ".gate"), W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"))
            : toutFold
            ? tin90::packed4iFolded(Wh(inPre + ".projection"), Wh(inPre + ".gate"), W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"))
            : tin90::packed4<true>(Wh(inPre + ".projection"), Wh(inPre + ".gate"));
        tout90::FUSE_TIN16 = { true, false, W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                               MASK_ALL_ONES ? nullptr : mask, win, nullptr, nullptr, n, np8 };
        tout90::FUSE_TIN16.use3wg = three;
      }
    }
    static const bool toutTin8On = true;
    if (toutTin8On && hopperKernels() && PAIR16 && bf16Tensor() && fp8TriHopper() && !hasW("trunk.embedder.helicoContact") &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
        !TIGHT_STACK && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS && triWholeOk()) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      const int np8 = np8Tri;
      if ((np8 % 16) == 0 && lenW(inPre + ".projection") == (size_t)2 * C * C) {
        tout90::FUSE_TIN8 = { true, false, W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                              MASK_ALL_ONES ? nullptr : mask, Wh(inPre + ".projection"), Wh(inPre + ".gate"),
                              nullptr, nullptr, n, np8 };
#if defined(LF_AF3_MAIN_TU)
        static const bool f16Sums = LF_TT8H && haccAllowed();
        if (f16Sums && n >= LF_TT8H_MIN)
          tout90::FUSE_TIN8.win8 = tout90::tinE8Weight(tin90::packed4iFolded64<true>(tout90::FUSE_TIN8.Wp, tout90::FUSE_TIN8.Wgate,
                                                                                     tout90::FUSE_TIN8.g_in, tout90::FUSE_TIN8.b_in));
#endif
      }
    }
#if LF_TOUTW90_TIN8 && LF_TINW90_W40K_STM && defined(LF_AF3_MAIN_TU)
    if (hopperKernels() && PAIR16 && bf16Tensor() && fp8TriHopper() && toutw90::willUseFp8T2E8() &&
        C == 320 && live::planes(pre + ".triangleMultiplicationOutgoing", C) <= 128 &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
        !TIGHT_STACK && n >= h90TriMin() && n >= LF_TOUTW90_TIN8_MIN && n >= FUSED_WIDE_MIN_TOKENS && triWholeOk()) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      const int np8 = np8Tri;
      if ((np8 % 16) == 0 && lenW(inPre + ".projection") == (size_t)2 * C * C) {
        int slotsIn = C;
        int liveIn = live::planes(inPre, C);
#if LF_MOL1_TMA_LIVE
        if (approxAllowed(1) && M.flag("trunk.dialect.pairMixer") && (liveIn == 64 || liveIn == 128)) {
          const int lb = std::max(8, (live::products(inPre, C) + 7) & ~7);
#if LF_MOL1_TMA_LIVE >= 2
          if (lb < liveIn) slotsIn = liveIn;
          liveIn = (lb + 31) & ~31;
#endif
        }
#endif
        if (liveIn > 0 && liveIn <= C && (liveIn & 31) == 0) {
          const bool okAlloc = !capturingNow();
          // getPackedW40K checks the cache first. A capture miss must not
          // allocate the source tiles just to decline the fused launch.
          const half* wTilesIn = okAlloc ? triInGemmWeights(inPre, C) : nullptr;
          const auto w40In = tinw90::getPackedW40K<320>(wTilesIn, inPre, okAlloc);
          if (w40In.first && w40In.second) {
            toutw90::FUSE_TIN8 = { true, false, C, n, np8, liveIn, slotsIn,
                                   W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                                   MASK_ALL_ONES ? nullptr : mask, w40In.first, w40In.second,
                                   nullptr, nullptr, nullptr };
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
            const std::string gPre = pre + ".pairAttention1";
            if (!LF_PAIR_FP16 && n >= LF_TOUTW90_GIN8_MIN && !releaseBetween && MASK_ALL_ONES && !tin90::LNH.want &&
                M.has(gPre + ".heads") && !isDeadGridAttention(gPre) && !M.flag("trunk.dialect.bf16TriAttBias") &&
                (int)M.meta(gPre + ".dimension") == 32 && (int)M.meta(gPre + ".heads") * 32 == C &&
                live::planes(inPre, C) <= 128) {
              toutw90::FUSE_TIN8.privT2 = true;
            }
#endif
          }
        }
      }
    }
#endif
#if LF_TOUTW16_TIN16 && defined(LF_AF3_MAIN_TU)
    if (hopperKernels() && PAIR16 && bf16Tensor() && !fp8TriHopper() && !fp8Asked90() && !fp8Tensor() &&
        tinw90::enabled16() && toutw90::willUseBytes16() && approxAllowed(2) && haccAllowed() &&
        (C == 320 || C == 448 || ((LF_TOUTW16_384 & 1) && C == 384)) &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
        !TIGHT_STACK && n >= 768 && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS && triWholeOk()) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      const int np16 = triPlane16(n, true) ? (n + 15) / 16 * 16 : (n + 7) / 8 * 8;
      if ((np16 & 7) == 0 && lenW(inPre + ".projection") == (size_t)2 * C * C) {
        int liveIn = live::planes(inPre, C);
#if LF_TRI16_LIVE_H90
        if (liveIn < C) {
          const int prodIn = std::min(liveIn, std::max(8, (live::products(inPre, C) + 7) & ~7));
          if (prodIn < liveIn && LF_TRI16_LIVE_H90 >= 2) liveIn = std::min(liveIn, (prodIn + 31) & ~31);
        }
#endif
        unsigned* pvOvf = tr90::wideHaccFlag();
        if (pvOvf && liveIn > 0 && liveIn <= C && (liveIn & 31) == 0) {
          const half* wIn = triInGemmWeights(inPre, C, true, !capturingNow());
          if (wIn) {
            tinw90::FUSE_TOUT16 = { true, false, C, n, np16, liveIn,
                                    W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                                    MASK_ALL_ONES ? nullptr : mask, wIn,
                                    nullptr, nullptr, nullptr, pvOvf, false };
#if LF_TOUTW16_GIN16
            if constexpr (std::is_same_v<T, half>) {
              const std::string gPre = pre + ".pairAttention1";
              if ((C == 320 || ((LF_TOUTW16_384 & 2) && C == 384)) && !LF_PAIR_FP16 && !releaseBetween && MASK_ALL_ONES && !tin90::LNH.want &&
                  fl90::trunkHacc16() && ginw90::mode16() >= 2 && mg::WORLD == 1 &&
                  M.has(gPre + ".heads") && !isDeadGridAttention(gPre) && !M.flag("trunk.dialect.bf16TriAttBias") &&
                  (int)M.meta(gPre + ".heads") <= ginw90::MAX_HEADS &&
                  (int)M.meta(gPre + ".dimension") * (int)M.meta(gPre + ".heads") == C) {
                tinw90::FUSE_TOUT16.privT2 = true;
              }
            }
#endif
          }
        }
      }
    }
#endif
    if (pairfuse80::onAmpere() && !((ccOf() == 120 || ccOf() == 121) && LF_TRICONTRACT_H16_SM12 && lfmath::allowApprox() && haccAllowed() && n >= 256) &&
        PAIR16 && !fp8Tensor() && !fp8TriHopper() && C == 128 &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        !triangleBiased(pre + ".triangleMultiplicationIncoming") &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK &&
        n >= FUSED_WIDE_MIN_TOKENS && triWholeOk() &&
        (!smallSetsCard() || ((size_t)np8Tri * np8Tri + 63) / 64 > (size_t)pairfuse80::smCount())) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      if (lenW(inPre + ".projection") == (size_t)2 * C * C) {
        const half* wtIn = triInTiles(Wh(inPre + ".projection"), Wh(inPre + ".gate"), Wh(inPre + ".gatingLinear"), C, 16);
        pairfuse80::FUSE_TIN = { true, false, MASK_ALL_ONES ? nullptr : mask,
                                 W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"), wtIn,
                                 nullptr, nullptr, nullptr, n, 0, live::planes(inPre, C) / 8, 0 };
#if LF_TRICONTRACT_H16_SM86 && defined(LF_AF3_MAIN_TU)
        const int cc86 = ccOf();
        const int npTri = triPlane16(n, true) ? (n + 15) / 16 * 16 : (n + 7) / 8 * 8;
        if (th16_sm86::admits(cc86) &&
            npTri >= 256 && npTri <= th16_sm86::MAX_NP && (npTri & 7) == 0 &&
            wideTriInWarps(C) == TRIIN_TWO_TILES &&
            lfmath::allowApprox() && haccAllowed() &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
            th16_sm86::ready(cc86, capturingNow()) && th16_sm86_host::ensureTriInAttr(PAIR16) && th16_sm86_host::acquire() != nullptr) {
          pairfuse80::FUSE_TIN.inOscSc = th16_sm86_host::scales(
              W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"), Wh(inPre + ".projection"), C);
        }
#endif
#if LF_PAIRH16_SM86
        pairfuse80::FUSE_TIN.WpIn = Wh(inPre + ".projection");
        pairfuse80::FUSE_TIN.WgateIn = Wh(inPre + ".gate");
        pairfuse80::FUSE_TIN.WgIn = Wh(inPre + ".gatingLinear");
#endif
      }
    }
    if (LF_TOUT_TIN_G8 && f8a::toutTinG8SizeOk(n) && f8a::toutTinG8Ready() &&
        f8a::triOutG8Takes(pair, pair, np8Tri, C) &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        !triangleBiased(pre + ".triangleMultiplicationIncoming") &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK &&
        n >= FUSED_WIDE_MIN_TOKENS && f8a::toutTinG8Ready() && triWholeOk() &&
        live::planes(pre + ".triangleMultiplicationOutgoing", C) == C &&
        live::planes(pre + ".triangleMultiplicationIncoming", C) == C) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      if (lenW(inPre + ".projection") == (size_t)2 * C * C
#if LF_TRIIN8_BLOCKED || LF_TRI_WHOLE_FIT_FIX
          && (!capturingNow() || f8a::triTiles8Ready(inPre))
#endif
          ) {
        const half* wtIn = triInTiles(Wh(inPre + ".projection"), Wh(inPre + ".gate"), Wh(inPre + ".gatingLinear"), C, 16);
        const f8a::E4& wIn = f8a::triTiles8(inPre + ".triIn#8", wtIn, C);
        f8a::FUSE_TIN_G8 = { true, false, MASK_ALL_ONES ? nullptr : mask,
                             W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                             wIn.wt, wIn.inv / f8a::XN_SCALE, nullptr, nullptr, n, np8Tri };
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
        f8a::FUSE_TIN_G8.inWp = Wh(inPre + ".projection");
#endif
      }
    }
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12 && defined(LF_AF3_MAIN_TU)
    if ((C == 320 || C == 448) && PAIR16 && MXFP8_WIDE_MODEL && fp8Tensor() && (ccOf() == 120 || ccOf() == 121) &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        !triangleBiased(pre + ".triangleMultiplicationOutgoing") && !triangleBiased(pre + ".triangleMultiplicationIncoming") &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK &&
        n >= mx8tt12::minTokens(C) && n >= FUSED_WIDE_MIN_TOKENS && triWholeOk()) {
      const std::string outPre = pre + ".triangleMultiplicationOutgoing";
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      mx8tt12::arm(outPre, inPre, pair, MASK_ALL_ONES ? nullptr : mask,
                   Wh(outPre + ".outputProjection"),
                   W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                   Wh(inPre + ".projection"), Wh(inPre + ".gate"), Wh(inPre + ".gatingLinear"),
                   n, np8Tri, C, live::planes(outPre, C), live::planes(inPre, C));
    }
#endif
  }
#if AF3_OUTIN16
  OUTIN16 = {};
  if (C == tri90::CZ && hopperTriangle16(n) && MASK_ALL_ONES && n >= LF_EF2_OUTIN16_MINL && !mg::splitting(pair) &&
      !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK &&
      !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
      !triangleBiased(pre + ".triangleMultiplicationOutgoing") && !triangleBiased(pre + ".triangleMultiplicationIncoming")) {
    OUTIN16.armed = true;
    OUTIN16.inPre = pre + ".triangleMultiplicationIncoming";
  }
#endif
  triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationOutgoing", true, divide); stage("tri.out");
  if (tin90::LNH.deferMode == 1) tin90::lnhFlushDeferred();
  if (!tout90::FUSE_TIN16.done) tout90::FUSE_TIN16 = {};
  if (!tout90::FUSE_TIN8.done) tout90::FUSE_TIN8 = {};
#if LF_TOUTW90_TIN8
  if (!toutw90::FUSE_TIN8.done) toutw90::FUSE_TIN8 = {};
#endif
#if LF_TOUTW16_TIN16
  if (!tinw90::FUSE_TOUT16.done) tinw90::FUSE_TOUT16 = {};
#endif
  if (!pairfuse80::FUSE_TIN.done) pairfuse80::FUSE_TIN = {};
  if (!f8a::FUSE_TIN_G8.done) f8a::FUSE_TIN_G8 = {};
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12 && defined(LF_AF3_MAIN_TU)
  if (!mx8tt12::FUSE.done) mx8tt12::FUSE = {};
#endif
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    pair_mla::maybeSolve(pair, n, C, pre, !(MASK_ALL_ONES || !mask),
                         M.flag("trunk.dialect.bf16TriAttBias"), mg::splitting(pair), RESIDUAL_INTO != nullptr);
  }
#endif
  bool haveTgQkvg = false;
  if constexpr (std::is_same_v<T, half>) {
    static const bool toutGinOn = true;
    const size_t pairs = (size_t)n * n;
    if (toutGinOn && !triangleBiased(pre + ".triangleMultiplicationIncoming") && !M.flag("trunk.dialect.bf16TriAttBias") &&
        hopperKernels() && PAIR16 && C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO &&
        !isDeadTriangle(pre + ".triangleMultiplicationIncoming") && !isDeadGridAttention(pre + ".pairAttention1") &&
        !RESIDUAL_UNTRANSPOSED && !releaseBetween && !TIGHT_STACK && !shortPair(pairs, C) && gridFusedFits() &&
        MASK_ALL_ONES && n >= h90TriMin() && n >= h90Min() && M.has(pre + ".pairAttention1.heads")) {
      const int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
      const int Wd = heads * D;
      const bool f8 = D == 32 && fp8Attn();
      if (Wd == 128 && D == 32 && !f8) {
        size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
        const size_t perRow = (size_t)n * (5 * Wd * 2);
        const size_t maxR = std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
        R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16))));
        const bool k8 = fp8TriHopper();
        static const bool q8on = true;
        const bool q8 = k8 && q8on;
        // H100A a19a7e2 / OPUS 4b2385b: keep a single projection grid across incoming triangle,
        // row attention and column attention when both fusions fit in memory.
        static const bool chain = true;
        static const int chainMax = 2048;
        const bool extend = k8 ? (q8 && (n <= chainMax || fl90::longChain8(n))) : (n <= chainMax || fl90::longChain16(n));
        if (chain && extend && R == maxR && R < (size_t)n) {
          const size_t last = n % R ? n % R : R;
          const size_t bytes = (size_t)n * perRow + 128 * 4 * Wd * sizeof(half) +
                               (size_t)heads * n * (size_t)gridBiasStride(n) * sizeof(half);
          static const bool chainAll = true;
          if ((chainAll || (last >= 64 && last * n >= (size_t)h90Min() * h90Min())) &&
              (gridbias90::enabled() ||
               (!hasW(pre + ".pairAttention1.gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias") &&
                !hasW(pre + ".pairAttention2.gatingQueryBias"))) &&
              lever("grid.chain", bytes, {"tg.qkvg", "tg.bias", "grid.gathered"}))
            R = n;
        }
        static const int tgMin8 = 80;
        if (R == (size_t)n && (!k8 || (q8 && n >= tgMin8))) {
          const int stride = gridBiasStride(n);
          const std::string gPre = pre + ".pairAttention1";
          const std::string qkvg = qkvgWeight(gPre, C, Wd, true);
          const std::string wb = paddedColumns(gPre + ".pairBiasProjection", C, heads, 16);
          half* tgBias = scratch<half>("tg.bias", (size_t)heads * n * stride);
          half* tgQkvg = scratch<half>("tg.qkvg", (pairs + 128) * 4 * Wd);
          const float qs = (q8 || (!k8 && fl90::q16PreWant(n, heads, D, false))) ? (1.f / sqrtf((float)D) * LOG2E) : 0.f;
          tout90::FUSE_GIN = { true, false, k8, q8, false, W(gPre + ".actNormScale"), W(gPre + ".actNormOffset"),
                               Wh(qkvg), Wh(wb), tgQkvg, tgBias, heads, stride, qs };
#if LF_FL_SP_SEER != 0
#if LF_FL_SP_CONF != 0
          tout90::FUSE_GIN.sparseOk = fl90::pairformerSparseEligible(pre.c_str(), true) ||
                                      sp_conf::hopperBlockEligible(pre.c_str());
#else
          tout90::FUSE_GIN.sparseOk = fl90::pairformerSparseEligible(pre.c_str(), true);
#endif
#endif
          // Only Q/K/V are produced here. The gate bias is handed to gout90 by
          // gridAttention; it must not be added to these projections.
        }
      }
    }
    if (pairfuse80::onAmpere() && ccOf() != 120 && ccOf() != 121 && !(LF_GRID128_I8_SM80 && int8Asked()) && PAIR16 && !fp8Tensor() && C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO &&
        !RESIDUAL_UNTRANSPOSED && !releaseBetween && !TIGHT_STACK && !shortPair(pairs, C) && gridFusedFits() &&
        !triangleBiased(pre + ".triangleMultiplicationIncoming") && !M.flag("trunk.dialect.bf16TriAttBias") &&
        !isDeadTriangle(pre + ".triangleMultiplicationIncoming") && !isDeadGridAttention(pre + ".pairAttention1") &&
        n >= FUSED_WIDE_MIN_TOKENS && M.has(pre + ".pairAttention1.heads") &&
        (!smallSetsCard() || (pairs + 63) / 64 > (size_t)pairfuse80::smCount())) {
      const std::string gPre = pre + ".pairAttention1";
      const int heads = (int)M.meta(gPre + ".heads"), D = (int)M.meta(gPre + ".dimension"), Wd = heads * D;
      const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
      if (heads <= 16 && Wd == 128 && !f8) {
        size_t perRow = (size_t)n * (5 * Wd * 2), spFixed = 0;
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
        // (the row attention this arms runs every row at once: its sparse form's two buffers are in the plan too - CODEX's finding)
#if LF_FL_SP_CONF != 0
        const char* const sp80RowPre = sp_conf::amperePre(gPre.c_str(), C, heads, D);
#else
        const char* const sp80RowPre = gPre.c_str();
#endif
        if (LF_SPARSE_GRID80_WIDE_SM80 && lfmath::allowApprox() && (MASK_ALL_ONES || !mask) &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
            sparsegrid80::eligibleWide(ccOf(), n, heads, D, n, sp80RowPre)) {
          perRow += sparsegrid80::bytesPerRowWide(n, heads); spFixed = sparsegrid80::fixedBytesWide(n, heads);
        } else if (lfmath::allowApprox() && (MASK_ALL_ONES || !mask) &&
                   !(LF_SPARSE_GRID80_QB16 && (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)) &&
                   sparsegrid80::eligible(ccOf(), n, heads, D, n, sp80RowPre)) {
          perRow += sparsegrid80::bytesPerRow(n); spFixed = sparsegrid80::fixedBytes(n);
        }
#endif
        const size_t maxR = std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
        size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
        R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16) + spFixed)));
        const int stride = gridBiasStride(n);
        if (n <= 2048 && R == maxR && R < (size_t)n) {
          const size_t bytes = (size_t)n * perRow + spFixed + 128 * 4 * Wd * sizeof(half) +
                               (size_t)heads * n * (size_t)stride * sizeof(half);
          if (((!hasW(gPre + ".outputProjectionBias") && !hasW(gPre + ".gatingQueryBias")) || pairfuse80::allowBiasChain()) &&
              lever("grid.chain", bytes, {"tg.qkvg", "tg.bias", "grid.gathered", "grid.sp.meta", "grid.sp.pbsel"}))
            R = n;
        }
        const size_t tgBytes = (pairs + 128) * 4 * Wd * sizeof(half) + (size_t)heads * n * (size_t)stride * sizeof(half);
        if (R == (size_t)n && lever("tg.fuse80", tgBytes, {"tg.qkvg", "tg.bias"})) {
          const std::string qkvg = qkvgWeight(gPre, C, Wd, true);
          const std::string wb = paddedColumns(gPre + ".pairBiasProjection", C, heads, 16);
          const float* qb = hasW(gPre + ".gatingQueryBias") ? W(gPre + ".gatingQueryBias") : nullptr;
          // Private "tg.*" buffers (matching tout90::FUSE_GIN): "grid.*" shares SHARED_SLOT with "tri.*".
          half* tgBias = scratch<half>("tg.bias", (size_t)heads * n * stride);
          half* tgQkvg = scratch<half>("tg.qkvg", (pairs + 128) * 4 * Wd);
          // Both passes run on STREAM. The row consumes this full buffer before the
          // column writes it. If either fusion declines, its ordinary projection
          // can use the same allocation. A fused column still takes precedence.
          haveTgQkvg = LF_GRID_REUSE_TG80 && !SCRATCH_NS;
          pairfuse80::FUSE_GIN = { true, false, W(gPre + ".actNormScale"), W(gPre + ".actNormOffset"),
                                   Wh(qkvg), Wh(wb), qb, tgQkvg, tgBias, n, heads, stride };
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
          if (pair_mla::active16(n) && !qb && heads == 4 && D == 32 && (stride & 7) == 0) {
            pairfuse80::FUSE_GIN.Wq = pair_mla::wFor(false);
            pairfuse80::FUSE_GIN.mla = true;
          }
#endif
#if LF_TRIATTN_CROSSQK_S2
          if (
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
              !pairfuse80::FUSE_GIN.mla &&
#endif
              crossqk_s2::canArm128(n, heads, D, stride, MASK_ALL_ONES || !mask, hasW(gPre + ".qBias"), FLASH_QHI || FLASH_QLO)) {
            pairfuse80::FUSE_GIN.crossQkPrepTout = &crossqk_s2::prepTout128;
          }
#endif
        }
      }
    }
    if (LF_TOUT_GIN_P16 && LF_TRIOUT_G8_SM89 && LF_GRID_IN_P12 && LF_GRID_IN_P12_Q16 && LF_GRID_IN_P12_GATED_SM89 &&
        LF_GRID_Q8_SM89 && LF_GRID_VT16 && f8a::toutGinP16SizeOk(n) &&
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        !pair_mla::active8(n) &&
#endif
        ccOf() == 89 && gemm16Sms() < 150 && !tc5a::ready() && PAIR16 && !LF_PAIR_FP16 && C == 128 &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !releaseBetween && !TIGHT_STACK &&
        !shortPair(pairs, C) && gridFusedFits() &&
        !triangleBiased(pre + ".triangleMultiplicationIncoming") && !M.flag("trunk.dialect.bf16TriAttBias") &&
        !isDeadTriangle(pre + ".triangleMultiplicationIncoming") && !isDeadGridAttention(pre + ".pairAttention1") &&
        n >= gp12::minTokens(n) && n >= FUSED_WIDE_MIN_TOKENS && M.has(pre + ".pairAttention1.heads") &&
        f8a::triOutG8Takes(pair, pair, trianglePlaneSize(n, C), C) &&
        live::planes(pre + ".triangleMultiplicationIncoming", C) == C &&
        lenW(pre + ".triangleMultiplicationIncoming.projection") == (size_t)2 * C * C) {
      const std::string gPre = pre + ".pairAttention1";
      const int heads = (int)M.meta(gPre + ".heads"), D = (int)M.meta(gPre + ".dimension"), Wd = heads * D;
      const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
      const bool approxGrid = gridFp8Approx(f8 ? C : 0, n);
      const bool q8Ok = approxGrid ? gridQ8hBuilt() : gridQ8Built();
      const int stride = gridBiasStride(n);
      const float* gateBias = hasW(gPre + ".gatingQueryBias") ? W(gPre + ".gatingQueryBias") : nullptr;
      const float* qb = gateBias ? gateBias - 3 * C : nullptr;
      const bool extended = LF_GRID_IN_P12_ADA_EXT && gemm16Sms() >= LF_GRID_IN_P12_ADA_EXT_SMS;
      const bool qbOk = !qb || (extended && ((uintptr_t)qb & 7) == 0);
      const bool wantOvf = LF_GRID_IN_H16 && LF_GRID_IN_H16_SM89 && approxGrid && haccAllowed() &&
                           !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
      const bool useH = wantOvf && LF_GRID_IN_P12_GATED_H16_SM89 && (extended || n <= 448);
      if (f8 && q8Ok && heads <= 8 && Wd == 128 && (stride % 8) == 0 && qbOk && (!wantOvf || useH) &&
          f8a::toutGinP16Ready(useH)) {
        unsigned* ovf = nullptr;
#if LF_GRID_IN_H16
        if (useH) ovf = gridInOvf();
#endif
        if (!useH || ovf) {
          const std::string qkvg = qkvgWeight(gPre, C, Wd, true);
          const std::string wb = paddedColumns(gPre + ".pairBiasProjection", C, heads, 16);
          f8a::FUSE_GIN_G8 = { true, false, useH, W(gPre + ".actNormScale"), W(gPre + ".actNormOffset"),
                               Wh(qkvg), Wh(wb), qb, nullptr, nullptr, nullptr, nullptr, ovf,
                               (1.f / sqrtf((float)D)) * LOG2E, n, heads, stride };
#if LF_VSMOOTH_SM89
          f8a::FUSE_GIN_G8.vCorr = wideVCorr(Wh(qkvg), W(gPre + ".actNormOffset"), C, Wd).first;
#endif
        }
      }
    }
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    toutgin8h12::FUSE = {};
    if constexpr (std::is_same_v<T, half>) {
      const std::string tPre = pre + ".triangleMultiplicationIncoming";
      const std::string gPre = pre + ".pairAttention1";
      if (!f8a::FUSE_GIN_G8.want && !tc5a::ready() &&
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
          !pair_mla::active8(n) &&
#endif
          !triangleBiased(tPre) && !isDeadTriangle(tPre) && !isDeadGridAttention(gPre) &&
          M.has(gPre + ".heads") && M.has(gPre + ".dimension") &&
          f8a::triOutG8Takes(pair, pair, trianglePlaneSize(n, C), C) &&
          live::planes(tPre, C) == C &&
          hasW(tPre + ".projection") && lenW(tPre + ".projection") == (size_t)2 * C * C &&
          hasW(tPre + ".gate") && lenW(tPre + ".gate") == (size_t)2 * C * C &&
          hasW(tPre + ".gatingLinear") && lenW(tPre + ".gatingLinear") == (size_t)C * C &&
          hasW(tPre + ".centerNormScale") && lenW(tPre + ".centerNormScale") == (size_t)C &&
          hasW(tPre + ".centerNormOffset") && lenW(tPre + ".centerNormOffset") == (size_t)C &&
          hasW(tPre + ".outputProjection") && lenW(tPre + ".outputProjection") == (size_t)C * C &&
          hasW(tPre + ".leftNormInputScale") && lenW(tPre + ".leftNormInputScale") == (size_t)C &&
          hasW(tPre + ".leftNormInputOffset") && lenW(tPre + ".leftNormInputOffset") == (size_t)C) {
        const int heads = (int)M.meta(gPre + ".heads"), D = (int)M.meta(gPre + ".dimension"), Wd = heads * D;
        const int stride = gridBiasStride(n);
        if (hasW(gPre + ".actNormScale") && lenW(gPre + ".actNormScale") == (size_t)C &&
            hasW(gPre + ".actNormOffset") && lenW(gPre + ".actNormOffset") == (size_t)C &&
            hasW(gPre + ".qProjection") && lenW(gPre + ".qProjection") == (size_t)C * (size_t)Wd &&
            hasW(gPre + ".kProjection") && lenW(gPre + ".kProjection") == (size_t)C * (size_t)Wd &&
            hasW(gPre + ".vProjection") && lenW(gPre + ".vProjection") == (size_t)C * (size_t)Wd &&
            hasW(gPre + ".gatingQuery") && lenW(gPre + ".gatingQuery") == (size_t)C * (size_t)Wd &&
            hasW(gPre + ".pairBiasProjection") && lenW(gPre + ".pairBiasProjection") == (size_t)C * (size_t)heads &&
            (!hasW(gPre + ".gatingQueryBias") || lenW(gPre + ".gatingQueryBias") == (size_t)Wd) &&
            toutgin8h12::canArm(n, C, heads, D, stride,
                                D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn(),
                                PAIR16, gridFp8Approx(C, n), MASK_ALL_ONES || !mask, mg::splitting(pair),
                                RESIDUAL_INTO, RESIDUAL_UNTRANSPOSED, releaseBetween, TIGHT_STACK,
                                shortPair(pairs, C), gridFusedFits(), M.flag("trunk.dialect.bf16TriAttBias"), go12::on())) {
          const std::string rowQkvg = qkvgWeight(gPre, C, Wd, true);
          const std::string rowWb = paddedColumns(gPre + ".pairBiasProjection", C, heads, 16);
          const float* lnSc = W(gPre + ".actNormScale");
          const float* lnOf = W(gPre + ".actNormOffset");
          const half* wqRow = Wh(rowQkvg);
          const half* wbRow = Wh(rowWb);
          const gin8h12::Made* rowW8 = (lnSc && lnOf && wqRow && wbRow && (((uintptr_t)wqRow & 15u) == 0))
              ? gin8h12::weights(gPre + "|" + rowQkvg, wqRow, lnSc, lnOf) : nullptr;
          unsigned* pvOvf = toutgin8h12::pvOvfDevCached();
          if (rowW8 && pvOvf) {
            const bool wantSeerRow =
#if defined(LF_GIN8H_SEER_SM12) && LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
                fl90::SPARSE_PASS && BW_SELECTOR.n == n && BW_SELECTOR.quantum == 4 &&
                fl90::pairformerSparseEligible(gPre.c_str()) && lfmath::allowApprox() &&
                n >= LF_FL8_SEER_4K_MIN_N && n <= seer::MAX_N16 && (n + 63) / 64 >= 4 &&
                MASK_ALL_ONES && !FLASH_QHI && !FLASH_QLO;
#else
                false;
#endif
            toutgin8h12::FUSE = { true, false, wantSeerRow, false, lnSc, lnOf, rowW8->w8,
                                  {rowW8->inv[0], rowW8->inv[1], rowW8->inv[2]}, wbRow, pvOvf,
                                  nullptr, nullptr, nullptr, nullptr,
                                  n, heads, stride, (1.f / sqrtf((float)D)) * LOG2E };
          }
        }
      }
    }
#endif
#if LF_TOUTW90_GIN8 && LF_GINW90_W40K
    if constexpr (std::is_same_v<T, half>) {
      const std::string tPre = pre + ".triangleMultiplicationIncoming";
      const std::string gPre = pre + ".pairAttention1";
      toutw90::DEFER_GIN8 = {};
      const bool tinConflict =
#if LF_TOUTW90_TIN8
          toutw90::FUSE_TIN8.done && !toutw90::FUSE_TIN8.privT2;
#else
          false;
#endif
      if (!tinConflict && C == 320 && n >= LF_TOUTW90_GIN8_MIN && PAIR16 && !LF_PAIR_FP16 && hopperKernels() &&
          toutw90::willUseFp8T2E8() && !releaseBetween && !mg::splitting(pair) &&
          !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK && MASK_ALL_ONES && !tin90::LNH.want &&
          !isDeadTriangle(tPre) && M.has(gPre + ".heads") &&
          !isDeadGridAttention(gPre) && !M.flag("trunk.dialect.bf16TriAttBias") &&
          (int)M.meta(gPre + ".dimension") == 32 && (int)M.meta(gPre + ".heads") * 32 == C &&
          live::planes(tPre, C) <= 128) {
        toutw90::DEFER_GIN8.want = true;
        toutw90::DEFER_GIN8.C = C;
        toutw90::DEFER_GIN8.L = n;
        toutw90::DEFER_GIN8.pair = pair;
      }
    }
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
    if constexpr (std::is_same_v<T, half>) {
      const std::string tPre = pre + ".triangleMultiplicationIncoming";
      const std::string gPre = pre + ".pairAttention1";
      ginw90::DEFER_GIN16 = {};
      const bool tinConflict16 =
#if LF_TOUTW16_TIN16
          tinw90::FUSE_TOUT16.done && !tinw90::FUSE_TOUT16.privT2;
#else
          false;
#endif
      if (!tinConflict16 && (C == 320 || ((LF_TOUTW16_384 & 2) && C == 384)) && n >= 768 && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS && PAIR16 && !LF_PAIR_FP16 &&
          hopperKernels() && bf16Tensor() && !fp8TriHopper() && !fp8Asked90() && !fp8Tensor() &&
          toutw90::willUseBytes16() && approxAllowed(2) && haccAllowed() && fl90::trunkHacc16() &&
          ginw90::mode16() >= 2 && mg::WORLD == 1 && tr90::wideHaccFlag() != nullptr &&
          !releaseBetween && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
          !TIGHT_STACK && MASK_ALL_ONES && !tin90::LNH.want &&
          !isDeadTriangle(tPre) && M.has(gPre + ".heads") &&
          !isDeadGridAttention(gPre) && !M.flag("trunk.dialect.bf16TriAttBias") &&
          (int)M.meta(gPre + ".heads") <= ginw90::MAX_HEADS &&
          (int)M.meta(gPre + ".dimension") * (int)M.meta(gPre + ".heads") == C) {
        ginw90::DEFER_GIN16.want = true;
        ginw90::DEFER_GIN16.C = C;
        ginw90::DEFER_GIN16.L = n;
        ginw90::DEFER_GIN16.pair = pair;
      }
    }
#endif
  }
#if LF_MXFP8_TRIOUT_SM12 && LF_TRIOUT_ROWIN_SM12 && LF_MPFA12_SM12 && LF_MXFP8_GRID_BIAS_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    mx8to12::TRI_ROW_IN = {};
    const std::string rp = mpfa12::MODEL_ON ? pre + ".pairAttention1" : std::string{};
    const int strR = gridBiasStride(n);
    const bool packRow = mpfa12::staticPriority()
      ? MXFP8_WIDE_MODEL && !RESIDUAL_INTO &&
        !isDeadTriangle(pre + ".triangleMultiplicationIncoming") && M.has(rp + ".heads") &&
        !isDeadGridAttention(rp) && !hasW(rp + ".gatingQueryBias") &&
        (int)M.meta(rp + ".heads") == 8 && (int)M.meta(rp + ".dimension") == 64 &&
        mpfaGridStaticEligible(rp, pair, n, C, 512, 8, 64, strR) &&
        mx8g12::mpfaWholeFits(n, 512, 512, 8) &&
        mx8g12::canPairIn(rp, pair, n, 512, 512, 8, (size_t)n * (size_t)n)
      : PAIR16 && C == 512 && fp8Tensor() && approxAllowed(2) && lfmath::allowApprox() &&
        mpfa12::MODEL_ON && !mpfa12::IN_CONF_HEAD && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
        ccOf() == 120 && MXFP8_WIDE_MODEL && MASK_ALL_ONES && !mg::splitting(pair) && !RESIDUAL_INTO &&
        n > 0 && n <= 4096 && mpfa12::ready(STREAM) && mpfa12::producerReady(STREAM) &&
        !isDeadTriangle(pre + ".triangleMultiplicationIncoming") && M.has(rp + ".heads") &&
        !isDeadGridAttention(rp) && !hasW(rp + ".outputProjectionBias") &&
        !M.flag("trunk.dialect.bf16TriAttBias") && !hasW(rp + ".gatingQueryBias") &&
        (int)M.meta(rp + ".heads") == 8 && (int)M.meta(rp + ".dimension") == 64;
    if (packRow) {
      const int nPadR = (n + 31) & ~31;
      const int rcR = mx8g12::mpfaRChunkFor(n, nPadR, 512, 512), apR = (rcR + 127) & ~127;
      unsigned* ovfR = nullptr;
      if (mx8g12::ensureReady(ovfR) && (strR & 7) == 0 && (size_t)n * (size_t)nPadR <= (size_t)0x7FFFFFFFu) {
        const auto* pbR = mx8g12::packedBiasWeights(rp + ".mx8gb12", Wh(rp + ".pairBiasProjection"), 512, 8, ovfR);
        uint8_t* px8 = nullptr; uint16_t* psf8 = nullptr; half* pbOut = nullptr;
        uint32_t* psf4 = nullptr; float* pinv4 = nullptr;
        if (pbR && mx8to12::allocTriRowInBufs(n, nPadR, rcR, apR, strR, true, px8, psf8, pbOut, &psf4, &pinv4)) {
          mx8to12::RowInDesc rd{n, nPadR, rcR, apR, strR, LOG2E,
                               W(rp + ".actNormScale"), W(rp + ".actNormOffset"),
                               pbR->wbT, pbOut, px8, psf8, psf4, pinv4};
          mx8to12::TRI_ROW_IN = { true, false, (const void*)pair, n, rd };
        }
      }
    }
  }
#endif
  triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationIncoming", false, divide); stage("tri.in");
#if LF_MXFP8_TRIOUT_SM12 && LF_TRIOUT_ROWIN_SM12 && defined(LF_AF3_MAIN_TU)
  if (!mx8to12::TRI_ROW_IN.done) mx8to12::TRI_ROW_IN = {};
#endif
#if LF_TOUTW90_GIN8
  if (!toutw90::DEFER_GIN8.done) toutw90::DEFER_GIN8 = {};
#endif
#if LF_TOUTW16_GIN16
  if (!ginw90::DEFER_GIN16.done) ginw90::DEFER_GIN16 = {};
#endif
#if AF3_OUTIN16
  OUTIN16 = {};
#endif
  if (tin90::LNH.deferMode == 2) {
#if LF_TOUTW90_GIN8
    toutw90::flushDeferGin8(STREAM);
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
    if (ginw90::DEFER_GIN16.done && ginw90::DEFER_GIN16.flush) ginw90::DEFER_GIN16.flush(STREAM);
#endif
    tin90::lnhFlushDeferred();
  }
  tout90::FUSE_TIN16 = {};
  tout90::FUSE_TIN8 = {};
#if LF_TOUTW90_TIN8
  toutw90::FUSE_TIN8 = {};
#endif
#if LF_TOUTW16_TIN16
  tinw90::FUSE_TOUT16 = {};
#endif
  pairfuse80::FUSE_TIN = {};
  f8a::FUSE_TIN_G8 = {};
#if LF_MXFP8_TOUT_TIN_SM12 && LF_MXFP8_TRIOUT_SM12 && LF_MXFP8_TRIIN_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12 && defined(LF_AF3_MAIN_TU)
  mx8tt12::FUSE = {};
#endif
  if (!tout90::FUSE_GIN.done) tout90::FUSE_GIN = {};
  if (!pairfuse80::FUSE_GIN.done) pairfuse80::FUSE_GIN = {};
  if (!f8a::FUSE_GIN_G8.done) {
    // Only this fusion's failed attempt. Other paths also own tg.qkvg and tg.bias.
#if LF_GRID_QG_PACK
    if (f8a::FUSE_GIN_G8.want && (f8a::FUSE_GIN_G8.out || f8a::FUSE_GIN_G8.bias || f8a::FUSE_GIN_G8.kv8))
      releaseScratchStream({ "tg." });
#else
    if (f8a::FUSE_GIN_G8.want) releaseScratchStream({ "tg." });
#endif
    f8a::FUSE_GIN_G8 = {};
  }
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if (!toutgin8h12::FUSE.done) {
    if (toutgin8h12::FUSE.want && (toutgin8h12::FUSE.out || toutgin8h12::FUSE.bias || toutgin8h12::FUSE.kv8))
      releaseScratchStream({ "tg." });
    toutgin8h12::FUSE = {};
  }
#endif
  if (releaseBetween) releaseScratch({ "tri.", "trib." });
  // (Mol-1's PairMixer blocks carry no triangle attention, and run without it)
  bool transDone = false;
  if (M.has(pre + ".pairAttention1.heads")) {
    int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
#if LF_GRID_STRIP12_HOST
    goutgin12::GridStripPlan stripPlan{};
#endif
    if constexpr (std::is_same_v<T, half>) {
      const std::string colPre = pre + ".pairAttention2";
      if (hopperKernels() && !isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) &&
          !M.flag("trunk.dialect.bf16TriAttBias") &&
          !mg::splitting(pair) && PAIR16 && C == 128 && heads * D == 128 && D == 32 && !RESIDUAL_INTO && MASK_ALL_ONES &&
          (gridbias90::enabled() ||
           (!hasW(colPre + ".gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias")))) {
        std::string colQkvg = qkvgWeight(colPre, C, heads * D, true);
        std::string colWb = paddedColumns(colPre + ".pairBiasProjection", C, heads, 16);
        gout90::FUSE_GIN = {};
        gout90::FUSE_GIN.want = true;
        gout90::FUSE_GIN.biasChain = gridbias90::enabled() &&
            (hasW(pre + ".pairAttention1.gatingQueryBias") || hasW(pre + ".pairAttention1.outputProjectionBias") ||
             hasW(colPre + ".gatingQueryBias") || hasW(colPre + ".outputProjectionBias"));
        gout90::FUSE_GIN.swapBias = swap;
        gout90::FUSE_GIN.gmQ = W(colPre + ".actNormScale");
        gout90::FUSE_GIN.btQ = W(colPre + ".actNormOffset");
        gout90::FUSE_GIN.WqCol = Wh(colQkvg);
        gout90::FUSE_GIN.WbCol = Wh(colWb);
        gout90::FUSE_GIN.qs = 1.f / sqrtf((float)D) * LOG2E;
#if LF_FL_SP_SEER != 0
#if LF_FL_SP_CONF != 0
        gout90::FUSE_GIN.sparseOk = fl90::pairformerSparseEligible(pre.c_str(), true) ||
                                    sp_conf::hopperBlockEligible(pre.c_str());
#else
        gout90::FUSE_GIN.sparseOk = fl90::pairformerSparseEligible(pre.c_str(), true);
#endif
        gout90::FUSE_GIN.heads = heads;
#endif
#if LF_ROWCOL8
        gout90::ROWCOL8 = {};
        const std::string trP0 = pre + ".pairTransition";
        if (gout90::ROWCOL8_MODEL && lfmath::allowApprox() && approxAllowed(2) &&
            hopperKernels() && fp8Phase90() && PAIR16 && bf16Tensor() &&
            C == 128 && heads == 4 && D == 32 && n >= 385 &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !fl90::PV8T_REFUSED && haccAllowed() &&
#if LF_RF3_ROWCOL8
            gout90::FUSE_GIN.want && (gout90::ROWCOL8_BIASED || !gout90::FUSE_GIN.biasChain) &&
#else
            gout90::FUSE_GIN.want && !gout90::FUSE_GIN.biasChain &&
#endif
            !hasW("trunk.embedder.helicoContact") &&
            !isDeadTransition(trP0) && !lastTrunkTransition(trP0) &&
            hasW(trP0 + ".transition1") &&
            lenW(trP0 + ".transition1") == (size_t)2 * 128 * 512 &&
            !hasW(trP0 + ".transition1Bias") && !hasW(trP0 + ".transition2Bias") &&
            !hasW(trP0 + ".transition1a") &&
#if LF_RF3_ROWCOL8
            (gout90::ROWCOL8_BIASED ||
             (!hasW(pre + ".pairAttention1.gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias") &&
              !hasW(colPre + ".gatingQueryBias") && !hasW(colPre + ".outputProjectionBias"))) &&
#else
            !hasW(pre + ".pairAttention1.gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias") &&
            !hasW(colPre + ".gatingQueryBias") && !hasW(colPre + ".outputProjectionBias") &&
#endif
            !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
            !releaseBetween && !TIGHT_STACK && !shortPair((size_t)n * n, C) && gridFusedFits() &&
            MASK_ALL_ONES && fl90::pv8Level() >= 6 && fl90::pv8tWillConsume(n, 4, 32) &&
            lever("grid.rowcol8", (size_t)n * n * (size_t)(heads * D), {"gridrow.gathered"})) {
          gout90::ROWCOL8.want = true;
        }
#endif
#if LF_ROWCOL16
        gout90::ROWCOL16 = {};
        const std::string trP16 = pre + ".pairTransition";
        // Both column consumers require gtFold. With GT_ALU=0 the row must
        // still update the pair here, before the column projection reads it.
        if (GT_ALU && gout90::ROWCOL16_MODEL && lfmath::allowApprox() && approxAllowed(2) &&
            !(sparseAllowed() && n >= LF_FL16_SEER_MIN_N) &&
            hopperKernels() && !fp8Asked90() && PAIR16 && bf16Tensor() &&
            C == 128 && heads == 4 && D == 32 && n >= 385 &&
            fl90::trunkHacc16() && !bytes16::active() &&
            gout90::FUSE_GIN.want && !gout90::FUSE_GIN.biasChain &&
            !hasW("trunk.embedder.helicoContact") &&
            !isDeadTransition(trP16) &&
            hasW(trP16 + ".transition1") &&
            lenW(trP16 + ".transition1") == (size_t)2 * 128 * 512 &&
            !hasW(trP16 + ".transition1Bias") && !hasW(trP16 + ".transition2Bias") &&
            !hasW(trP16 + ".transition1a") &&
            !hasW(pre + ".pairAttention1.gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias") &&
            !hasW(colPre + ".gatingQueryBias") && !hasW(colPre + ".outputProjectionBias") &&
            !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
            !releaseBetween && !TIGHT_STACK && !shortPair((size_t)n * n, C) && gridFusedFits() &&
            MASK_ALL_ONES &&
            lever("grid.rowcol16", (size_t)n * n * (size_t)(heads * D) * sizeof(half), {"gridrow16.gathered"})) {
          gout90::ROWCOL16.want = true;
        }
#endif
      }
      if (pairfuse80::onAmpere() && ccOf() != 89 && ccOf() != 120 && ccOf() != 121 && !(LF_GRID128_I8_SM80 && int8Asked()) && PAIR16 && C == 128 && heads <= 16 && heads * D == 128 &&
          !isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) &&
          !M.flag("trunk.dialect.bf16TriAttBias") && !mg::splitting(pair) && !RESIDUAL_INTO &&
          !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK && !shortPair((size_t)n * n, C) && gridFusedFits() &&
          (!smallSetsCard() || ((size_t)n * n + 63) / 64 > (size_t)pairfuse80::smCount())) {
        const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
        if (!f8) {
          std::string colQkvg = qkvgWeight(colPre, C, heads * D, true);
          std::string colWb = paddedColumns(colPre + ".pairBiasProjection", C, heads, 16);
          const float* colQb = hasW(colPre + ".gatingQueryBias") ? W(colPre + ".gatingQueryBias") : nullptr;
          pairfuse80::FUSE_GOUT_GIN = { true, false, swap, W(colPre + ".actNormScale"), W(colPre + ".actNormOffset"),
                                        Wh(colQkvg), Wh(colWb), colQb, nullptr, nullptr, n, heads, 0 };
#if LF_TRIATTN_CROSSQK_S2
          if (crossqk_s2::canArm128(n, heads, D, gridBiasStride(n), MASK_ALL_ONES || !mask, hasW(colPre + ".qBias"), FLASH_QHI || FLASH_QLO)) {
            pairfuse80::FUSE_GOUT_GIN.crossQkPrepGout = &crossqk_s2::prepGout128;
          }
#endif
        }
      }
#if LF_GRID_STRIP12_HOST
      stripPlan = {};
      if (!GRID_JOIN.want && !tout90::FUSE_GIN.done && !pairfuse80::FUSE_GIN.done && !f8a::FUSE_GIN_G8.done &&
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_TRIOUT_G8
          !toutgin8h12::FUSE.done &&
#endif
          !isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) && !tc5a::ready() &&
          strcmp(MEM_PHASE, "diffusion") != 0 &&
#if LF_PAIR_MLA
          !pair_mla::active8(n) &&
#endif
          goutgin12::canArmStrip(n, C, heads, D, gridBiasStride(n),
                                 D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn(),
                                 PAIR16, gridFp8Approx(C, n), MASK_ALL_ONES || !mask, mg::splitting(pair),
                                 RESIDUAL_INTO, RESIDUAL_UNTRANSPOSED, TIGHT_STACK, SCRATCH_NS,
                                 gridFusedFits(), M.flag("trunk.dialect.bf16TriAttBias"),
                                 go12::on() && fitsSmem(go12::gridOutGSmem()), gridQ8Built(), flash8LinesReady(n, 4),
                                 flash8L128Sm12Ready())) {
        const size_t nkS = ((size_t)n + 63u) & ~63u;
        const int stS = gridBiasStride(n);
        const size_t biasBytes = (size_t)heads * (size_t)n * (size_t)stS * sizeof(half);
        const size_t pairsS = (size_t)n * (size_t)n;
        const bool leanS = shortPair(pairsS, C) || mg::splitting(pair);
        const size_t raw16Bytes = leanS ? std::max<size_t>(1, std::min(pairsS, CHUNK / 16)) * 16u * sizeof(float) : 0u;
        const char* lvKey = strcmp(MEM_PHASE, "confidence") == 0 ? "grid.strip12.conf" : "grid.strip12";
        constexpr size_t minR = 128;
        const size_t candR[] = { 256, 192, 160, minR };
        const size_t otherRes = othersReserved(lvKey);
        const auto lvIt = LEVERS.find(lvKey);
        const bool lvDec = (lvIt != LEVERS.end() && lvIt->second.decided);
        const bool lvTaken = (lvDec && lvIt->second.taken);
        const size_t lvRes = lvTaken ? lvIt->second.reserved : 0;
        auto sizeOf = [&](size_t rTry, size_t& szQ8, size_t& szK8, size_t& aB, size_t& req) {
          szQ8 = ((rTry * (size_t)n * 128u + 15u) & ~size_t(15));
          szK8 = ((rTry * 128u * nkS + 15u) & ~size_t(15));
          const size_t szGath = ((rTry * (size_t)n * 256u + 15u) & ~size_t(15));
          aB = szQ8 + szK8 + szK8 + szGath;
          req = aB + biasBytes + biasBytes + raw16Bytes;
        };
        auto checkRoom = [&](size_t aB, size_t req) {
          if (leanS) return roomFor(req + otherRes, { {"grid.strip12", aB}, {"grid.bias2", biasBytes}, {"grid.bias", biasBytes}, {"grid.raw16", raw16Bytes} });
          return roomFor(req + otherRes, { {"grid.strip12", aB}, {"grid.bias2", biasBytes}, {"grid.bias", biasBytes} });
        };
        auto commitLever = [&](size_t aB) {
          if (leanS) return leverForScratch(lvKey, { {"grid.strip12", aB}, {"grid.bias2", biasBytes}, {"grid.bias", biasBytes}, {"grid.raw16", raw16Bytes} });
          return leverForScratch(lvKey, { {"grid.strip12", aB}, {"grid.bias2", biasBytes}, {"grid.bias", biasBytes} });
        };
        size_t chosenR = 0, chosenA = 0, chosenQ8 = 0, chosenK8 = 0;
        // Honor already-decided lever before probing so shared-slot growth or shifted otherRes
        // cannot drift R upward mid-fold or inside CUDA graph capture.
        if (lvDec && lvTaken) {
          for (size_t rTry : candR) {
            size_t szQ8 = 0, szK8 = 0, aB = 0, req = 0;
            sizeOf(rTry, szQ8, szK8, aB, req);
            if (req <= lvRes) {
              chosenR = rTry; chosenA = aB; chosenQ8 = szQ8; chosenK8 = szK8;
              break;
            }
          }
        }
        if (!capturingNow() && (!lvDec || (lvTaken && !chosenR))) {
          for (size_t rTry : candR) {
            size_t szQ8 = 0, szK8 = 0, aB = 0, req = 0;
            sizeOf(rTry, szQ8, szK8, aB, req);
            // The final candidate goes directly to the lever. Its answer must
            // determine both this block's layout and the cached choice.
            if ((!lvDec && rTry == minR) || checkRoom(aB, req)) {
              chosenR = rTry; chosenA = aB; chosenQ8 = szQ8; chosenK8 = szK8;
              break;
            }
          }
        }
        if (chosenR && commitLever(chosenA)) {
          stripPlan.active = true;
          stripPlan.fuseBias2 = true;
          stripPlan.swap = swap;
          stripPlan.n = n;
          stripPlan.heads = heads;
          stripPlan.stride = stS;
          stripPlan.R = chosenR;
          stripPlan.offQ8 = 0;
          stripPlan.offK8 = chosenQ8;
          stripPlan.offVt8 = chosenQ8 + chosenK8;
          stripPlan.offGath = chosenQ8 + chosenK8 + chosenK8;
          stripPlan.arenaBytes = chosenA;
          stripPlan.arena = scratch<uint8_t>("grid.strip12", chosenA);
          if (stripPlan.fuseBias2) {
            const std::string colWb = paddedColumns(colPre + ".pairBiasProjection", C, heads, 16);
            stripPlan.bias2 = scratch<half>("grid.bias2", biasBytes / sizeof(half));
            stripPlan.lnScaleCol = W(colPre + ".actNormScale");
            stripPlan.lnOffsetCol = W(colPre + ".actNormOffset");
            stripPlan.WbCol = Wh(colWb);
          }
        }
      }
#endif
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      goutgin12::FUSE = {};
#if LF_GRID_STRIP12_HOST
      if (!stripPlan.active)
#endif
      if (!isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) && !tc5a::ready() &&
#if LF_PAIR_MLA
          !pair_mla::active8(n) &&
#endif
          goutgin12::canArm(n, C, heads, D, gridBiasStride(n),
                            D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn(),
                            PAIR16, gridFp8Approx(C, n), MASK_ALL_ONES || !mask, mg::splitting(pair),
                            RESIDUAL_INTO, RESIDUAL_UNTRANSPOSED, TIGHT_STACK, shortPair((size_t)n * n, C),
                            gridFusedFits(), M.flag("trunk.dialect.bf16TriAttBias"),
                            go12::on(), gridQ8Built(), flash8LinesReady(n, 4))) {
        const std::string colQkvg = qkvgWeight(colPre, C, heads * D, true);
        const std::string colWb = paddedColumns(colPre + ".pairBiasProjection", C, heads, 16);
        goutgin12::FUSE = { true, false, swap, W(colPre + ".actNormScale"), W(colPre + ".actNormOffset"),
                            Wh(colQkvg), Wh(colWb), nullptr, nullptr, nullptr, nullptr,
                            n, heads, gridBiasStride(n), (1.f / sqrtf((float)D)) * LOG2E };
      }
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      goutgin8h12::FUSE = {};
      if (!isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) && !tc5a::ready() &&
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16
          !goutgin12::FUSE.want &&
#endif
#if LF_PAIR_MLA
          !pair_mla::active8(n) &&
#endif
          hasW(colPre + ".actNormScale") && lenW(colPre + ".actNormScale") == (size_t)C &&
          hasW(colPre + ".actNormOffset") && lenW(colPre + ".actNormOffset") == (size_t)C &&
          goutgin8h12::canArm(n, C, heads, D, gridBiasStride(n),
                              D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn(),
                              PAIR16, gridFp8Approx(C, n), MASK_ALL_ONES || !mask, mg::splitting(pair),
                              RESIDUAL_INTO, RESIDUAL_UNTRANSPOSED, TIGHT_STACK, shortPair((size_t)n * n, C),
                              gridFusedFits(), M.flag("trunk.dialect.bf16TriAttBias"), go12::on())) {
        const std::string colQkvg = qkvgWeight(colPre, C, heads * D, true);
        const std::string colWb = paddedColumns(colPre + ".pairBiasProjection", C, heads, 16);
        const float* lnSc = W(colPre + ".actNormScale");
        const float* lnOf = W(colPre + ".actNormOffset");
        const half* wqCol = Wh(colQkvg);
        const half* wbCol = Wh(colWb);
        const gin8h12::Made* colW8 = (lnSc && lnOf && wqCol && wbCol && (((uintptr_t)wqCol & 15u) == 0))
            ? gin8h12::weights(colPre + "|" + colQkvg, wqCol, lnSc, lnOf) : nullptr;
        unsigned* pvOvf = goutgin8h12::pvOvfDevCached();
        if (colW8 && pvOvf) {
          const bool wantSeerCol =
#if defined(LF_GIN8H_SEER_SM12) && LF_GIN8H_SEER_SM12 && LF_FL8_SP_SEER_SM12 && LF_FL_SP_PASSES != 0 && LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
              fl90::SPARSE_PASS && BW_SELECTOR.n == n && BW_SELECTOR.quantum == 4 &&
              fl90::pairformerSparseEligible(colPre.c_str()) && lfmath::allowApprox() &&
              n >= LF_FL8_SEER_4K_MIN_N && n <= seer::MAX_N16 && (n + 63) / 64 >= 4 &&
              MASK_ALL_ONES && !FLASH_QHI && !FLASH_QLO;
#else
              false;
#endif
          goutgin8h12::FUSE = { true, false, swap, wantSeerCol, false, lnSc, lnOf, colW8->w8,
                                {colW8->inv[0], colW8->inv[1], colW8->inv[2]}, wbCol, pvOvf,
                                nullptr, nullptr, nullptr, nullptr,
                                n, heads, gridBiasStride(n), (1.f / sqrtf((float)D)) * LOG2E };
        }
      }
#endif
    }
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
    const bool haveTgG8 = f8a::FUSE_GIN_G8.done && f8a::FUSE_GIN_G8.n == n &&
                          f8a::FUSE_GIN_G8.qgPack && !SCRATCH_NS && !mg::splitting(pair);
#endif
#if LF_MXFP8_GOUT_SM12 && LF_GOUT_IF2_SM12 && LF_MPFA12_SM12 && LF_MXFP8_GRID_BIAS_SM12 && defined(LF_AF3_MAIN_TU)
    if constexpr (std::is_same_v<T, half>) {
      mx8go12::ROW_COL_IN = {};
      const std::string colPre = pre + ".pairAttention2";
      const int strC = gridBiasStride(n);
      const bool packCol = mpfa12::staticPriority()
        ? MXFP8_GOUT_MODEL && MXFP8_WIDE_MODEL &&
          !isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) &&
          !hasW(pre + ".pairAttention1.outputProjectionBias") &&
          mpfaGridStaticEligible(colPre, pair, n, C, heads * D, heads, D, strC) &&
          mx8g12::mpfaWholeFits(n, 512, 512, 8) &&
          mx8g12::canPairIn(colPre, pair, n, 512, 512, 8, (size_t)n * (size_t)n)
        : PAIR16 && C == 512 && heads == 8 && D == 64 && fp8Tensor() && approxAllowed(2) && lfmath::allowApprox() &&
          mpfa12::MODEL_ON && !mpfa12::IN_CONF_HEAD && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          ccOf() == 120 && MXFP8_GOUT_MODEL && MXFP8_WIDE_MODEL && MASK_ALL_ONES && !mg::splitting(pair) &&
          n > 0 && n <= 4096 && mpfa12::ready(STREAM) && mpfa12::producerReady(STREAM) &&
          !isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) &&
          !hasW(colPre + ".outputProjectionBias") && !hasW(pre + ".pairAttention1.outputProjectionBias");
      if (packCol) {
        const int nPadC = (n + 31) & ~31;
        const int rcC = mx8g12::mpfaRChunkFor(n, nPadC, 512, 512);
        const int apC = (rcC + 127) & ~127;
        unsigned* ovfB = nullptr;
        if (mx8g12::ensureReady(ovfB) && (strC & 7) == 0 && (size_t)n * (size_t)nPadC <= (size_t)0x7FFFFFFFu) {
          const auto* pbC = mx8g12::packedBiasWeights(colPre + ".mx8gb12", Wh(colPre + ".pairBiasProjection"), 512, 8, ovfB);
          uint8_t* px8 = nullptr; uint16_t* psf8 = nullptr; half* pbOut = nullptr;
          uint32_t* psf4 = nullptr; float* pinv4 = nullptr;
#if LF_MXFP8_TRIOUT_SM12 && LF_TRIOUT_ROWIN_SM12 && defined(LF_AF3_MAIN_TU)
          const bool triRiLive = mx8to12::TRI_ROW_IN.done;
#else
          const bool triRiLive = false;
#endif
          if (pbC && mx8go12::allocRowColInBufs(n, nPadC, rcC, apC, strC, true, px8, psf8, pbOut, &psf4, &pinv4, triRiLive)) {
            mx8go12::ROW_COL_IN = { true, false, (const void*)pair, n, nPadC, rcC, apC, strC, swap, LOG2E,
                                    W(colPre + ".actNormScale"), W(colPre + ".actNormOffset"),
                                    pbC->wbT, pbOut, px8, psf8, psf4, pinv4 };
          }
        }
      }
    }
#endif
#if LF_PAIR_ROW90
    PairRow90 row90{};
    PairRow90* bridge = !releaseBetween && !mg::splitting(pair) &&
                        (C == 320 || C == 448 || (LF_PAIR_BRIDGE_256 && C == 256) ||
                         (LF_GOUTW384_BRIDGE && C == 384)
#if LF_GOUT16_GIN_WIDE
                         || (!fp8Asked90() && !fp8TriHopper() && C == 384)
#endif
                        ) &&
                        !isDeadGridAttention(pre + ".pairAttention2") ? &row90 : nullptr;
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention1", false, swap, haveTgQkvg, bridge
#if LF_GRID_STRIP12_HOST
#if (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
                     , nullptr
#endif
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
                     , false
#endif
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
                     , true
#endif
                     , (std::is_same_v<T, half> ? &stripPlan : nullptr)
#endif
                     );
    stage("grid.row");
#else
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention1", false, swap, haveTgQkvg
#if LF_GRID_STRIP12_HOST
#if (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
                     , nullptr
#endif
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
                     , false
#endif
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
                     , true
#endif
                     , (std::is_same_v<T, half> ? &stripPlan : nullptr)
#endif
                     ); stage("grid.row");
#endif
#if LF_MXFP8_GOUT_SM12 && LF_GOUT_IF2_SM12 && defined(LF_AF3_MAIN_TU)
    if (!mx8go12::ROW_COL_IN.done) mx8go12::ROW_COL_IN = {};
#endif
#if LF_MXFP8_TRIOUT_SM12 && LF_TRIOUT_ROWIN_SM12 && defined(LF_AF3_MAIN_TU)
    mx8to12::TRI_ROW_IN = {};
#endif
    if (tin90::LNH.deferMode >= 3) tin90::lnhFlushDeferred();
#if LF_TOUTW90_GIN8
    toutw90::flushDeferGin8(STREAM);
#endif
#if LF_TOUTW16_GIN16 && defined(LF_AF3_MAIN_TU)
    if (ginw90::DEFER_GIN16.done && ginw90::DEFER_GIN16.flush) ginw90::DEFER_GIN16.flush(STREAM);
#endif
    tout90::FUSE_GIN = {};
    pairfuse80::FUSE_GIN = {};
    f8a::FUSE_GIN_G8 = {};
#if LF_TOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && LF_TRIOUT_G8 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    toutgin8h12::FUSE = {};
#endif
    gout90::FUSE_GIN.want = false;
#if LF_ROWCOL8
    gout90::ROWCOL8.want = false;
    if (!gout90::ROWCOL8.rowSaved) gout90::ROWCOL8 = {};
#endif
#if LF_ROWCOL16
    gout90::ROWCOL16.want = false;
    if (!gout90::ROWCOL16.rowSaved) gout90::ROWCOL16 = {};
#endif
    pairfuse80::FUSE_GOUT_GIN.want = false;
    if (!pairfuse80::FUSE_GOUT_GIN.done) pairfuse80::FUSE_GOUT_GIN = {};
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    goutgin12::FUSE.want = false;
    if (!goutgin12::FUSE.done) goutgin12::FUSE = {};
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    goutgin8h12::FUSE.want = false;
    if (!goutgin8h12::FUSE.done) goutgin8h12::FUSE = {};
#endif
    if constexpr (std::is_same_v<T, half>) {
      const std::string trP = pre + ".pairTransition";
      if (!isDeadGridAttention(pre + ".pairAttention2") && !isDeadTransition(trP) &&
          !mg::splitting(pair) && PAIR16 && C == 128 && !RESIDUAL_INTO && hasW(trP + ".transition1") &&
          !(fp8Asked90() && lastTrunkTransition(trP)) &&      // (in 16-bit, on its own)
          lenW(trP + ".transition1") == (size_t)2 * 128 * 512) {
        gout90::FUSE_TRANS = { true, false, false, 0, W(trP + ".inputLayerNormScale"), W(trP + ".inputLayerNormOffset"),
                               nullptr, nullptr, Wh(trP + ".transition1"), Wh(trP + ".transition2") };
      }
      if (pairfuse80::onAmpere() && ccOf() != 120 && ccOf() != 121 && !((LF_GRID128_I8_SM80 || LF_TRANS128_I8_SM80) && int8Asked()) &&
          !(ccOf() == 89 && (n < 256 || (fp8Tensor() && haccAllowed()))) && PAIR16 && C == 128 && heads * D == 128 &&
          !isDeadGridAttention(pre + ".pairAttention2") && !isDeadTransition(trP) &&
          !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && hasW(trP + ".transition1") &&
          (!smallSetsCard() || ((size_t)n * n + 63) / 64 > (size_t)pairfuse80::smCount())) {
        const size_t w1Len = lenW(trP + ".transition1");
        const int I = (w1Len % (2 * (size_t)C) == 0) ? (int)(w1Len / (2 * (size_t)C)) : 0;
        if (I > 0 && (I % 16 == 0)) {
          pairfuse80::FUSE_TRANS = { true, 0, W(trP + ".inputLayerNormScale"), W(trP + ".inputLayerNormOffset"),
                                     Wh(trP + ".transition1"), Wh(trP + ".transition2"), I };
          pairfuse80::FUSE_TRANS.keep16 = lastTrunkTransition(trP);
        }
      }
#if LF_GOUT_TRANS8H_ADA && LF_PTRANS8H_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      if (!pairfuse80::FUSE_TRANS.want && ccOf() == 89 && gemm16Sms() >= LF_GOUT_TRANS8H_ADA_SMS && PAIR16 && C == 128 && heads * D == 128 &&
          lfmath::allowApprox() && LF_HACC_SM89 && f8a::on() && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          !isDeadGridAttention(pre + ".pairAttention2") && !isDeadTransition(trP) && !lastTrunkTransition(trP) &&
          !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && hasW(trP + ".transition1") &&
          fitsSmem(gout_trans8h_ada::SMEM) &&
          (!smallSetsCard() || ((size_t)n * n + 63) / 64 > (size_t)pairfuse80::smCount())) {
        static LF_TLS int readyGta = -1;
        if (readyGta < 0 && !capturingNow()) readyGta = gout_trans8h_ada::ready() ? 1 : 0;
        const size_t w1Len = lenW(trP + ".transition1");
        const int I = (w1Len % (2 * (size_t)C) == 0) ? (int)(w1Len / (2 * (size_t)C)) : 0;
        const std::string w1Key = trP + ".transition1#8";
        if (readyGta == 1 && I > 0 && (I % 32 == 0) && !(capturingNow() && f8a::cache().find(w1Key) == f8a::cache().end())) {
          if (unsigned* ovf = f8a::pvHaccAcquire()) {
            const f8a::E4& w1 = f8a::weight(w1Key, Wh(trP + ".transition1"), C, 2 * I);
            gout_trans8h_ada::FUSE = { true, 0, W(trP + ".inputLayerNormScale"), W(trP + ".inputLayerNormOffset"),
                                       w1.wt, Wh(trP + ".transition2"), I, w1.inv / f8a::XN_SCALE_H, ovf };
          }
        }
      }
#endif
#if defined(LF_AF3_MAIN_TU) && LF_MXFP8_TRANS_SM12 && LF_GOUT_MX8TR_SM12 && !LF_PAIR_FP16 && !LF_MX8_HYBTRANS12
      if (!pairfuse80::FUSE_TRANS.want
#if LF_GOUT_TRANS8H_ADA
          && !gout_trans8h_ada::FUSE.want
#endif
          && fp8Tensor() && (ccOf() == 120 || ccOf() == 121) &&
          gemm16Sms() >= LF_GOUT_MX8TR_SM12_SMS && n > 0 && n >= LF_GOUT_MX8TR_SM12_MIN &&
          PAIR16 && C == 128 && heads * D == 128 &&
#if LF_MXFP8_TRANS_SM12 == 1
          MXFP8_TRANS_MODEL && (!lfmath::allowApprox() || LF_MXFP8_TRANS_SM12_APPROX) &&
#elif LF_MXFP8_TRANS_SM12 == 2
          lfmath::allowApprox() &&
#endif
          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          !isDeadGridAttention(pre + ".pairAttention2") && !isDeadTransition(trP) && !lastTrunkTransition(trP) &&
          !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && hasW(trP + ".transition1") &&
          fitsSmem(mx8tr12::GOUT_SMEM)) {
        const size_t w1Len = lenW(trP + ".transition1");
        const int I = (w1Len % (2 * (size_t)C) == 0) ? (int)(w1Len / (2 * (size_t)C)) : 0;
        unsigned* ovf = nullptr;
        if (I > 0 && (I % mx8tr12::NC) == 0 && mx8tr12::readyGoutDev(ovf)) {
          const float* trScale = W(trP + ".inputLayerNormScale");
          const float* trOffset = W(trP + ".inputLayerNormOffset");
          if ((((uintptr_t)trScale | (uintptr_t)trOffset) & 15) == 0) {
            const uint8_t* wimg = mx8tr12::weights(trP + ".mx8tr12", Wh(trP + ".transition1"), Wh(trP + ".transition2"), I);
            if (wimg && (((uintptr_t)wimg & 15) == 0)) {
              mx8tr12::GOUT_FUSE = {};
              mx8tr12::GOUT_FUSE.want = true;
              mx8tr12::GOUT_FUSE.lnScale = trScale;
              mx8tr12::GOUT_FUSE.lnOffset = trOffset;
              mx8tr12::GOUT_FUSE.wimg = wimg;
              mx8tr12::GOUT_FUSE.I = I;
              mx8tr12::GOUT_FUSE.pvOvf = ovf;
            }
          }
        }
      }
#endif
#if defined(LF_AF3_MAIN_TU) && LF_GOUT_TRANS8H_SM12 && LF_PTRANS8H_SM12 && !LF_PAIR_FP16 && LF_MXFP8_TRANS_SM12 != 2 && !LF_MX8_HYBTRANS12
      if (!pairfuse80::FUSE_TRANS.want && !gout_trans8h_ada::FUSE.want &&
#if LF_MXFP8_TRANS_SM12 && LF_GOUT_MX8TR_SM12
          !mx8tr12::GOUT_FUSE.want &&
#endif
          (ccOf() == 120 || ccOf() == 121) && gemm16Sms() >= LF_GOUT_TRANS8H_SM12_SMS && n >= LF_GOUT_TRANS8H_SM12_MIN &&
          PAIR16 && C == 128 && heads * D == 128 &&
          lfmath::allowApprox() && f8a::on() && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          !isDeadGridAttention(pre + ".pairAttention2") && !isDeadTransition(trP) && !lastTrunkTransition(trP) &&
          !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && hasW(trP + ".transition1") &&
          fitsSmem(gout_trans8h_ada::SMEM) &&
          (!smallSetsCard() || ((size_t)n * n + 63) / 64 > (size_t)pairfuse80::smCount())) {
        static LF_TLS int readyGta12 = -1;
        if (readyGta12 < 0 && !capturingNow()) { readyGta12 = gout_trans8h_ada::readySm12() ? 1 : 0; }
        const size_t w1Len = lenW(trP + ".transition1");
        const int I = (w1Len % (2 * (size_t)C) == 0) ? (int)(w1Len / (2 * (size_t)C)) : 0;
        const std::string w1Key = trP + ".transition1#8";
        if (readyGta12 == 1 && I > 0 && (I % 32 == 0) && !(capturingNow() && f8a::cache().find(w1Key) == f8a::cache().end())) {
          const float* trScale = W(trP + ".inputLayerNormScale");
          const float* trOffset = W(trP + ".inputLayerNormOffset");
          const half* trW2 = Wh(trP + ".transition2");
          if ((((uintptr_t)trScale | (uintptr_t)trOffset | (uintptr_t)trW2) & 15) == 0) {
            if (unsigned* ovf = f8a::pvHaccAcquire()) {
              const f8a::E4& w1 = f8a::weight(w1Key, Wh(trP + ".transition1"), C, 2 * I);
              gout_trans8h_ada::FUSE = {};
              gout_trans8h_ada::FUSE.want = true;
              gout_trans8h_ada::FUSE.lnScale = trScale;
              gout_trans8h_ada::FUSE.lnOffset = trOffset;
              gout_trans8h_ada::FUSE.W1t = w1.wt;
              gout_trans8h_ada::FUSE.W2h = trW2;
              gout_trans8h_ada::FUSE.I = I;
              gout_trans8h_ada::FUSE.s1 = w1.inv / f8a::XN_SCALE_H;
              gout_trans8h_ada::FUSE.pvOvf = ovf;
              gout_trans8h_ada::FUSE.sm12 = true;
            }
          }
        }
      }
#endif
    }
#if LF_MXFP8_GOUT_SM12 && LF_MXFP8_WIDE_SM12 && (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12 && defined(LF_AF3_MAIN_TU)
    mx8w12::FUSE_GOUT = {};
    if constexpr (std::is_same_v<T, half>) {
      const std::string attP = pre + ".pairAttention2";
      const std::string trP = pre + ".pairTransition";
      if ((C == 256 || C == 320 || (LF_MXFP8_WIDE_BM96_384_SM12 && C == 384)) && heads * D == C && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
          !releaseBetween && !isDeadGridAttention(attP) && !isDeadTransition(trP) && !lastTrunkTransition(trP) &&
          !hasW(attP + ".outputProjectionBias") && hasW(trP + ".transition1") &&
          !hasW(trP + ".transition1Bias") && !hasW(trP + ".transition2Bias") && !hasW(trP + ".transition1a")) {
        const size_t w1Len = lenW(trP + ".transition1");
        const int I = (w1Len % (2 * (size_t)C) == 0) ? (int)(w1Len / (2 * (size_t)C)) : 0;
        const size_t prs = (size_t)n * (size_t)n;
        if (mx8w12::canArmGout(attP, trP, pair, prs, C, I)) {
          mx8w12::FUSE_GOUT = { true, false, reinterpret_cast<P16*>(pair), prs, C, I, trP };
        }
      }
    }
#endif
#if LF_GT3_TIN8 || LF_ROWCOL8
    if constexpr (std::is_same_v<T, half>) {
      auto gtTinAuto = [&](int L) -> bool {
        if (gout90::gtTinEdgeOn(L)) return true;
        if (L < LF_GT3_TIN8_MIN) return false;
        const int sms = tri90::smCount();
        const int rem = L & 63;
        const int tilesT = L * ((L + 63) / 64);
        const int wT = (tilesT + 3 * sms - 1) / (3 * sms);
        int tilesE = tilesT;
        if (rem > 0 && rem <= 16) tilesE = L * (L / 64) + (L + 3) / 4;
        else if (rem > 16 && rem <= 32) tilesE = L * (L / 64) + (L + 1) / 2;
        else if (rem > 32 && rem <= 48) tilesE = L * (L / 64) + 3 * ((L + 3) / 4);
        const int wE = (tilesE + 3 * sms - 1) / (3 * sms);
        return L >= 960 ? (wT - wE) <= 1 : (tilesT == tilesE);
      };
      const bool rowCol8Saved =
#if LF_ROWCOL8
          gout90::ROWCOL8.rowSaved;
#else
          false;
#endif
      const bool tin8Eligible =
#if LF_GT3_TIN8
          gtTinAuto(n) || rowCol8Saved;
#else
          rowCol8Saved;
#endif
      if (tin8Eligible && gout90::FUSE_GIN.done && !nextOutPre.empty() &&
          !isDeadTriangle(nextOutPre) && !triangleBiased(nextOutPre) &&
          gout90::FUSE_TRANS.want && gout90::canFuseTin8(n) &&
#if LF_ROWCOL8 && LF_RF3_ROWCOL8
          ((rowCol8Saved && gout90::ROWCOL8.biased) ||
           (!hasW(pre + ".pairAttention2.gatingQueryBias") && !hasW(pre + ".pairAttention2.outputProjectionBias"))) &&
#else
          !hasW(pre + ".pairAttention2.gatingQueryBias") && !hasW(pre + ".pairAttention2.outputProjectionBias") &&
#endif
          hopperKernels() && PAIR16 && bf16Tensor() && fp8TriHopper() && !hasW("trunk.embedder.helicoContact") &&
          C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !releaseBetween &&
          !TIGHT_STACK && !shortPair((size_t)n * n, C) && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS &&
          lenW(nextOutPre + ".projection") == (size_t)2 * C * C) {
        const int np8 = trianglePlaneSize(n, C);
        const bool useEdge8 = tri90::smCount() >= 114 && n < np8 && np8 <= (n / 64) * 64 + 32 &&
            ((n >= 193 && n <= 207) || (n >= 257 && n <= 268) || (n >= 513 && n <= 528));
        if (!useEdge8 && (np8 % 16) == 0) {
          const uint8_t* win8 = tout90::tinE8Weight(tin90::packed4iFolded64<true>(
              Wh(nextOutPre + ".projection"), Wh(nextOutPre + ".gate"),
              W(nextOutPre + ".leftNormInputScale"), W(nextOutPre + ".leftNormInputOffset")));
          const size_t cs8 = (size_t)np8 * np8;
          if (win8 && lever("gt.tin8", 2 * cs8 * C, {"gt.a8", "gt.b8"})) {
            uint8_t* gtA8 = scratch<uint8_t>("gt.a8", cs8 * C);
            uint8_t* gtB8 = scratch<uint8_t>("gt.b8", cs8 * C);
            static LF_TLS std::map<std::pair<const void*, const void*>, std::tuple<uint64_t, int, int>> zeroedGt;
            static LF_TLS const bool hookGt = (FORGET_HOOKS.push_back([] { zeroedGt.clear(); }), true);
            (void)hookGt;
            const auto gtKey = std::make_pair((const void*)gtA8, (const void*)gtB8);
            const auto gtShape = std::make_tuple((uint64_t)SCRATCH_RELEASES, n, np8);
            if (n < np8) {
              auto zit = zeroedGt.find(gtKey);
              if (zit == zeroedGt.end() || zit->second != gtShape) {
                CK(cudaMemsetAsync(gtA8, 0, cs8 * C, STREAM));
                CK(cudaMemsetAsync(gtB8, 0, cs8 * C, STREAM));
                zeroedGt[gtKey] = gtShape;
              }
            } else {
              zeroedGt.erase(gtKey);
            }
            gout90::FuseTin8 ft{};
            ft.want = true;
            ft.mask = MASK_ALL_ONES ? nullptr : mask;
            ft.win8 = win8;
            ft.a8 = gtA8;
            ft.b8 = gtB8;
            ft.L = n;
            ft.Lp = np8;
            if (armLnh) armLnh(ft);
            gout90::FUSE_TIN8 = ft;
          }
        }
      }
    }
#endif
#if (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
    glu90::ColumnTransition column{pre};
#endif
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention2", true, swap, haveTgQkvg
#if LF_PAIR_ROW90
                     , bridge
#endif
#if (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
                     , releaseBetween ? nullptr : &column
#endif
#if LF_GRID_REUSE_TG8_SM89 && LF_GRID_QG_PACK
                     , haveTgG8
#endif
#if LF_GRID_STRIP12_HOST
#if LF_MPFA12_SM12 && defined(LF_AF3_MAIN_TU)
                     , true
#endif
                     , (std::is_same_v<T, half> ? &stripPlan : nullptr)
#endif
                     );
#if LF_GOUT16_GIN_WIDE && LF_PAIR_ROW90
    if (bridge && bridge->row16.g16) bridge->finish(pair, C);
#endif
    stage("grid.col");
#if LF_MXFP8_GOUT_SM12 && LF_GOUT_IF2_SM12 && defined(LF_AF3_MAIN_TU)
    mx8go12::ROW_COL_IN = {};
#endif
#if LF_GT3_TIN8 || LF_ROWCOL8
    gout90::FUSE_TIN8.beforeLaunch = nullptr;
    if (!gout90::FUSE_TIN8.done) gout90::FUSE_TIN8 = {};
#endif
#if LF_ROWCOL8
    if (gout90::ROWCOL8.rowSaved && !gout90::ROWCOL8.done) {
      fprintf(stderr, "pairUpdates: rowcol8 rowSaved without goutTrans3BothK\n");
      lfExit(1);
    }
    gout90::ROWCOL8 = {};
#endif
#if LF_ROWCOL16
    if (gout90::ROWCOL16.rowSaved && !gout90::ROWCOL16.done) {
      fprintf(stderr, "pairUpdates: rowcol16 rowSaved without goutTrans3F16BothK\n");
      lfExit(1);
    }
    gout90::ROWCOL16 = {};
#endif
    gout90::FUSE_GIN = {};
    pairfuse80::FUSE_GOUT_GIN = {};
#if LF_GOUT_GIN_SM12 && LF_GRID_LINES && LF_GRID_IN_P12 && LF_GRID_VT16 && LF_GRID_LINES_HI_SM12 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    goutgin12::FUSE = {};
#endif
#if LF_GOUT_GIN8H_SM12 && LF_GRIDIN8H_SM12 && LF_GRID_VT16 && LF_GATE_OUT_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    goutgin8h12::FUSE = {};
#endif
    transDone = gout90::FUSE_TRANS.doneRows == (size_t)n * n;
#if (LF_GOUTW_GLU90 || LF_PAIR_COL_LN90) && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT && !LF_PAIR_FP16
    transDone = transDone || column.done;
#endif
    if (gout90::FUSE_TRANS.doneRows && !transDone) { fprintf(stderr, "pairUpdates: partial goutTrans90 fusion\n"); lfExit(1); }
    gout90::FUSE_TRANS = {};
    const bool transDone80 = pairfuse80::FUSE_TRANS.doneRows == (size_t)n * n;
    if (pairfuse80::FUSE_TRANS.doneRows && !transDone80) { fprintf(stderr, "pairUpdates: partial goutTrans80 fusion\n"); lfExit(1); }
    if (transDone80 && pairfuse80::FUSE_TRANS.hOut) TRANS_HEADS.made = true;
    transDone = transDone || transDone80;
    pairfuse80::FUSE_TRANS = {};
#if (LF_GOUT_TRANS8H_ADA || LF_GOUT_TRANS8H_SM12) && defined(LF_AF3_MAIN_TU)
    const bool transDoneAda8h = gout_trans8h_ada::FUSE.doneRows == (size_t)n * n;
    if (gout_trans8h_ada::FUSE.doneRows && !transDoneAda8h) { fprintf(stderr, "pairUpdates: partial goutTrans8hAda fusion\n"); lfExit(1); }
#if LF_GOUT_TRANS8H_SM12 || LF_GOUT_TRANS8H_HEADS_ADA
    if (transDoneAda8h && gout_trans8h_ada::FUSE.hOut) { TRANS_HEADS.made = true; }
#endif
    transDone = transDone || transDoneAda8h;
    gout_trans8h_ada::FUSE = {};
#endif
#if LF_MXFP8_TRANS_SM12 && LF_GOUT_MX8TR_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    const bool transDoneMx8 = mx8tr12::GOUT_FUSE.doneRows == (size_t)n * n;
    if (mx8tr12::GOUT_FUSE.doneRows && !transDoneMx8) { fprintf(stderr, "pairUpdates: partial goutMx8tr12 fusion\n"); lfExit(1); }
#if LF_GOUT_MX8TR_HEADS_SM12
    if (transDoneMx8 && mx8tr12::GOUT_FUSE.hOut) { TRANS_HEADS.made = true; }
#endif
    transDone = transDone || transDoneMx8;
    mx8tr12::GOUT_FUSE = {};
#endif
#if LF_MXFP8_GOUT_SM12 && LF_MXFP8_WIDE_SM12 && (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12 && defined(LF_AF3_MAIN_TU)
    if (mx8w12::FUSE_GOUT.done) transDone = true;
    mx8w12::FUSE_GOUT = {};
#endif
    if (releaseBetween) releaseScratch({ "grid.", "mpfa." });
#if defined(LF_TRIATTN_CROSSQK_SM80) && LF_TRIATTN_CROSSQK_SM80
    if (releaseBetween) releaseScratch({ "crossqk." });
#endif
  }
  if (!transDone) {
    if (mg::splitting(pair)) {       // (multi-GPU: this rank's rows, then the others')
      int lo, hi; mg::myShare(pair, n, 1, lo, hi);
      transition<T>(pairRow(pair, (size_t)lo * n, C), (size_t)(hi - lo) * n, C, transitionFactor, pre + ".pairTransition");
      mg::exchange(false, n, C, PAIR16 ? 2 : 4, n, 1);
    } else transition<T>(pair, (size_t)n * n, C, transitionFactor, pre + ".pairTransition");
  }
  stage("transition");
  tin90::lnhFlushDeferred();
  if (releaseBetween) releaseScratch({ "tr." });
}
#else
;
#endif

// pair rows as f32, into a chunk (shared by trunk distogram and diffusion pair conditioning)
template <class X>
__global__ void pairRowsF32K(const X* pair, float* out, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) reinterpret_cast<float4*>(out)[i] = pairLd4<X>(reinterpret_cast<const float*>(pair), i << 2);
    return;
  }
  if (i < n) out[i] = toF(pair[i]);
}
#else
;
#endif

#if defined(LF_HOST_UNIT)
#if LF_BODY_T
#define LF_PT_INST template
#else
#define LF_PT_INST extern template
#endif
LF_PT_INST std::string operandWeight<half>(const std::string&, int, int);
LF_PT_INST std::string operandWeight<float>(const std::string&, int, int);
LF_PT_INST void swiglu<half>(const half*, half*, size_t, int, bool);
LF_PT_INST void swiglu<float>(const float*, float*, size_t, int, bool);
LF_PT_INST void launchLayerNorm<float, half>(const float*, half*, size_t, int, const float*, const float*);
LF_PT_INST void launchLayerNorm<__nv_bfloat16, half>(const __nv_bfloat16*, half*, size_t, int, const float*, const float*);
LF_PT_INST void launchLayerNorm<float, float>(const float*, float*, size_t, int, const float*, const float*);
LF_PT_INST void launchLayerNorm<__nv_bfloat16, __nv_bfloat16>(const __nv_bfloat16*, __nv_bfloat16*, size_t, int, const float*, const float*);
#undef LF_PT_INST
#endif
