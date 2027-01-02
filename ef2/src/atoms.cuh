// ESMFold2's sliding-window atom transformer with 3D RoPE (cpu/esmfold2/atom-transformer.js
// is the reading): the inputs embedder, and the stacks the diffusion module's atom encoder and
// decoder reuse.
//
//   c0 = LN(atomFeatures @ linear);  q = c0 (+ coords @ coordsLinear in the diffusion's encoder)
//   3 x adaLN-Zero block, conditioned on c0 throughout:
//       mod = silu(c0) @ adaln -> shift_a scale_a gate_a shift_f scale_f gate_f
//       q  += gate_a * SWA(rms(q) (1 + scale_a) + shift_a)
//       q  += gate_f * swiglu(rms(q) (1 + scale_f) + shift_f)
//   SWA: qkv; q, k rms-normed PER HEAD then rotated; q, k, v narrowed to bfloat16 (the module casts
//   whatever the model's dtype); keys within halfWindow in rank among VALID atoms, the diagonal always;
//   out = (ctx * live * sigmoid(input @ attnGate)) @ attnOut
//   Every rms is affine-free with torch's eps (float32 epsilon, 1.19e-7).
#pragma once
#include "host_once.h"
#include <atomic>
#include "../../af3/src/kshard.h"
#include "ops.cuh"

constexpr int ATOM_FEATURES = 3 + 1 + 1 + 128 + 4 * 64;   // 389
constexpr float RMS_EPS = 1.1920928955078125e-7f;
#include "tc5ef2atomffn.cuh"
// the module narrows q, k, v to bfloat16 whatever the model's dtype; false is the control arm, held to
// an oracle written with oracle.py --float32-attention (the rope table stays bfloat16 either way) - set by ef2.cu
// for an --exact oracle check, and by grad's tests
inline bool ATOM_BF16 = true;

__device__ __forceinline__ float bf16Round(float v) {      // round to nearest even, back to float
  unsigned w = __float_as_uint(v);
  w = (w + 0x7fffu + ((w >> 16) & 1u)) & 0xffff0000u;
  return __uint_as_float(w);
}

__global__ void atomFeaturesK(const float* pos, const float* charge, const float* mask, const int* element,
                              const int* nameChars, float* out, int A)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)A * ATOM_FEATURES) return;
  int atom = (int)(t / ATOM_FEATURES), f = (int)(t % ATOM_FEATURES);
  bool live = mask[atom] != 0.f;
  float v = 0.f;
  if (f < 3) v = pos[atom * 3 + f];
  else if (f == 3) v = charge[atom];
  else if (f == 4) v = mask[atom];
  else if (f < 5 + 128) v = live && element[atom] == f - 5 ? 1.f : 0.f;
  else { int i = (f - 133) / 64, ch = (f - 133) % 64; v = live && nameChars[atom * 4 + i] == ch ? 1.f : 0.f; }
  out[t] = v;
}
#else
;
#endif
// the rotary table [A, 16]: x's two pairs (base 20), y's, z's, then the space uid's ten (base 10000);
// spacing 1 / base^(i/n); stored in bfloat16 as the model stores it
__device__ __constant__ double ATOM_INV_FREQ[16] = {
  0x1.0000000000000p+0, 0x1.c9f25c5bfedd9p-3, 0x1.0000000000000p+0, 0x1.c9f25c5bfedd9p-3,
  0x1.0000000000000p+0, 0x1.c9f25c5bfedd9p-3, 0x1.0000000000000p+0, 0x1.97a967f7524b3p-2,
  0x1.44960c576b374p-3, 0x1.0270ac3f8a9fap-4, 0x1.9b8c272fbe6dep-6, 0x1.47ae147ae147bp-7,
  0x1.04e74cc73ee88p-8, 0x1.9f7861b7937a3p-10, 0x1.4acda94717d66p-11, 0x1.0763f01e8e5adp-12
};
__global__ void ropeTableK(const float* pos, const int* uid, float* cosT, float* sinT, int A)
#if LF_OWN(0)
{
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= A * 16) return;
  int atom = t >> 4, at = t & 15;
  double coord = (at < 6) ? (double)pos[atom * 3 + (at >> 1)] : (double)uid[atom];
  float s, c;
  fastSincosD(coord * ATOM_INV_FREQ[at], &s, &c);
  cosT[t] = bf16Round(c);
  sinT[t] = bf16Round(s);
}
#else
;
#endif
template <class TY = float>
__global__ void siluK(const float* __restrict__ x, TY* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr uintptr_t yAlign = std::is_same_v<TY, half> ? 7 : 15;
  if ((n & 3) == 0 && ((uintptr_t)x & 15) == 0 && ((uintptr_t)y & yAlign) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 xv = __ldg(reinterpret_cast<const float4*>(x) + t);
      float o0 = siluF(xv.x), o1 = siluF(xv.y), o2 = siluF(xv.z), o3 = siluF(xv.w);
      if constexpr (std::is_same_v<TY, half>) {
        __half2 h0 = __floats2half2_rn(o0, o1);
        __half2 h1 = __floats2half2_rn(o2, o3);
        reinterpret_cast<uint2*>(y)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&h0),
                                                    *reinterpret_cast<const unsigned*>(&h1));
      } else {
        reinterpret_cast<float4*>(y)[t] = make_float4(o0, o1, o2, o3);
      }
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    float v = siluF(x[i]);
    if constexpr (std::is_same_v<TY, half>) { y[i] = __float2half(v); }
    else { y[i] = v; }
  }
}
#else
;
#endif
// rms(x) * (1 + mod[scale]) + mod[shift], a warp a row (C = 128); optionally fuses x += dMod[gateWhich] * d first
// MH: mod / dMod stored as f16 (half the 79 MB at 512 residues -> fits in L2); DH: d stored as f16 (ltGemm yHalf)
template <class TY = float, bool MH = false, bool DH = false>
__global__ void rmsModulateK(float* __restrict__ x, const float* __restrict__ mod, TY* __restrict__ y,
                             int rows, int C, int shift, int scale,
                             const float* __restrict__ d = nullptr, int gateWhich = 0,
                             const float* __restrict__ dMod = nullptr, int A0 = 0)
#if LF_OWN(0)
{
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int mrow = A0 ? (row % A0) : row;
  float* xr = x + (size_t)row * C;
  TY* yr = y + (size_t)row * C;
  if constexpr (MH || DH) {
    if (C == 128) {
      auto ld4h = [](const half* p, int idx) -> float4 {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(p) + idx);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
      };
      float4 v = d ? reinterpret_cast<const float4*>(xr)[lane] : __ldg(reinterpret_cast<const float4*>(xr) + lane);   // (written below when d is given)
      if (d) {
        const float4 dv = DH ? ld4h(reinterpret_cast<const half*>(d) + (size_t)row * 128, lane)
                             : __ldg(reinterpret_cast<const float4*>(d + (size_t)row * 128) + lane);
        const float* dmBase = dMod ? dMod : mod;
        const float4 gv = MH ? ld4h(reinterpret_cast<const half*>(dmBase) + (size_t)mrow * 6 * 128 + gateWhich * 128, lane)
                             : __ldg(reinterpret_cast<const float4*>(dmBase + (size_t)mrow * 6 * 128 + gateWhich * 128) + lane);
        v.x += gv.x * dv.x; v.y += gv.y * dv.y; v.z += gv.z * dv.z; v.w += gv.w * dv.w;
        reinterpret_cast<float4*>(xr)[lane] = v;
      }
      float s = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      #pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float inv = rsqrtf(s * (1.f / 128.f) + RMS_EPS);
      const float4 sc = MH ? ld4h(reinterpret_cast<const half*>(mod) + (size_t)mrow * 6 * 128 + scale * 128, lane)
                           : __ldg(reinterpret_cast<const float4*>(mod + (size_t)mrow * 6 * 128 + scale * 128) + lane);
      const float4 sh = MH ? ld4h(reinterpret_cast<const half*>(mod) + (size_t)mrow * 6 * 128 + shift * 128, lane)
                           : __ldg(reinterpret_cast<const float4*>(mod + (size_t)mrow * 6 * 128 + shift * 128) + lane);
      if constexpr (std::is_same_v<TY, half>) {
        __half2 h0 = __floats2half2_rn(v.x * inv * (1.f + sc.x) + sh.x, v.y * inv * (1.f + sc.y) + sh.y);
        __half2 h1 = __floats2half2_rn(v.z * inv * (1.f + sc.z) + sh.z, v.w * inv * (1.f + sc.w) + sh.w);
        reinterpret_cast<uint2*>(yr)[lane] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
      } else {
        reinterpret_cast<float4*>(yr)[lane] = make_float4(v.x * inv * (1.f + sc.x) + sh.x, v.y * inv * (1.f + sc.y) + sh.y,
                                                          v.z * inv * (1.f + sc.z) + sh.z, v.w * inv * (1.f + sc.w) + sh.w);
      }
      return;
    }
  }
  const float* m = mod + (size_t)mrow * 6 * C;
  const float* dm = (dMod ? dMod : mod) + (size_t)mrow * 6 * C;
  const float* dr = d ? d + (size_t)row * C : nullptr;
  if (C == 128) {
    if constexpr (std::is_same_v<TY, half>) {
      if ((((uintptr_t)xr | (uintptr_t)m | (uintptr_t)dm | (uintptr_t)dr) & 15) == 0 && ((uintptr_t)yr & 7) == 0) {
        float4 v = d ? reinterpret_cast<const float4*>(xr)[lane] : __ldg(reinterpret_cast<const float4*>(xr) + lane);   // (written below when d is given)
        if (dr) {
          float4 dv = __ldg(reinterpret_cast<const float4*>(dr) + lane);
          float4 gv = __ldg(reinterpret_cast<const float4*>(dm + gateWhich * 128) + lane);
          v.x += gv.x * dv.x; v.y += gv.y * dv.y; v.z += gv.z * dv.z; v.w += gv.w * dv.w;
          reinterpret_cast<float4*>(xr)[lane] = v;
        }
        float s = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        #pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        float inv = rsqrtf(s * (1.f / 128.f) + RMS_EPS);
        float4 sc = __ldg(reinterpret_cast<const float4*>(m + scale * 128) + lane);
        float4 sh = __ldg(reinterpret_cast<const float4*>(m + shift * 128) + lane);
        __half2 h0 = __floats2half2_rn(v.x * inv * (1.f + sc.x) + sh.x, v.y * inv * (1.f + sc.y) + sh.y);
        __half2 h1 = __floats2half2_rn(v.z * inv * (1.f + sc.z) + sh.z, v.w * inv * (1.f + sc.w) + sh.w);
        reinterpret_cast<uint2*>(yr)[lane] = make_uint2(*reinterpret_cast<const unsigned*>(&h0),
                                                        *reinterpret_cast<const unsigned*>(&h1));
        return;
      }
    }
    float xv[4];
    float s = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = k * 32 + lane;
      float v = d ? xr[c] : __ldg(xr + c);
      if (dr) {
        v += __ldg(dm + gateWhich * 128 + c) * __ldg(dr + c);
        xr[c] = v;
      }
      xv[k] = v;
      s += v * v;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float inv = rsqrtf(s * (1.f / 128.f) + RMS_EPS);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = k * 32 + lane;
      float val = xv[k] * inv * (1.f + __ldg(m + scale * 128 + c)) + __ldg(m + shift * 128 + c);
      if constexpr (std::is_same_v<TY, half>) yr[c] = __float2half(val);
      else yr[c] = val;
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) {
    float v = xr[c];
    if (dr) { v += dm[gateWhich * C + c] * dr[c]; xr[c] = v; }
    s += v * v;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float inv = rsqrtf(s / C + RMS_EPS);
  for (int c = lane; c < C; c += 32) {
    float val = xr[c] * inv * (1.f + m[scale * C + c]) + m[shift * C + c];
    if constexpr (std::is_same_v<TY, half>) yr[c] = __float2half(val);
    else yr[c] = val;
  }
}
#else
;
#endif
template <bool BF16 = true>
__device__ __forceinline__ uint32_t swaPack16(float a, float b) {
  if constexpr (BF16) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
  } else {
    auto cl = [](float x) { return fminf(fmaxf(bf16Round(x), -65504.f), 65504.f); };
    __half2 v = __floats2half2_rn(cl(a), cl(b));
    return *reinterpret_cast<uint32_t*>(&v);
  }
}
// q and k (heads of 32, inside the packed [A, 3C] or [A, 4C] qkv): rms per head, rotate, narrow to bfloat16 (or bf16-rounded half on sm_75); v narrowed.
// (QH: the packed qkv f16 - written so by its GEMM, half the bytes)
template <bool BF16 = true, bool QH = false>
__global__ void qkvPrepare128K(const float* __restrict__ qkv, const float* __restrict__ cosT, const float* __restrict__ sinT,
                               int A, int rs, uint16_t* __restrict__ qkv16, int A0 = 0)
#if LF_OWN(0)
{
  int atom = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (atom >= A) return;
  const int a0 = A0 ? (atom % A0) : atom;
  int lane = threadIdx.x & 31;
  int head = lane >> 3, sub = lane & 7;
  float2 c2 = __ldg(reinterpret_cast<const float2*>(cosT + a0 * 16) + sub);
  float2 s2 = __ldg(reinterpret_cast<const float2*>(sinT + a0 * 16) + sub);
  const float* base = QH ? reinterpret_cast<const float*>(reinterpret_cast<const half*>(qkv) + (size_t)atom * rs) : qkv + (size_t)atom * rs;
  auto ld2 = [&](int off, int i) -> float2 {          // elements off + 2 i, off + 2 i + 1 of the atom's row
    if constexpr (QH) return __half22float2(__ldg(reinterpret_cast<const __half2*>(reinterpret_cast<const half*>(base) + off) + i));
    else return __ldg(reinterpret_cast<const float2*>(base + off) + i);
  };
  #pragma unroll
  for (int part = 0; part < 2; ++part) {
    const int p = part * 128 + head * 32;
    float2 x0 = ld2(p, sub);
    float2 x1 = ld2(p + 16, sub);
    float s = (x0.x * x0.x + x0.y * x0.y) + (x1.x * x1.x + x1.y * x1.y);
    s += __shfl_xor_sync(~0u, s, 4);
    s += __shfl_xor_sync(~0u, s, 2);
    s += __shfl_xor_sync(~0u, s, 1);
    float inv = rsqrtf(s * (1.f / 32.f) + RMS_EPS);
    float v0x = x0.x * inv, v0y = x0.y * inv;
    float v1x = x1.x * inv, v1y = x1.y * inv;
    uint32_t* dst = reinterpret_cast<uint32_t*>(qkv16 + ((size_t)atom * 3 + part) * 128 + head * 32);
    dst[sub] = swaPack16<BF16>(v0x * c2.x - v1x * s2.x, v0y * c2.y - v1y * s2.y);
    dst[8 + sub] = swaPack16<BF16>(v1x * c2.x + v0x * s2.x, v1y * c2.y + v0y * s2.y);
  }
  if constexpr (QH) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(base) + 256) + lane);
    const float2 va = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    reinterpret_cast<uint2*>(qkv16 + ((size_t)atom * 3 + 2) * 128)[lane] =
        make_uint2(swaPack16<BF16>(va.x, va.y), swaPack16<BF16>(vb.x, vb.y));
  } else {
    const float4 vx = __ldg(reinterpret_cast<const float4*>(base + 256) + lane);
    reinterpret_cast<uint2*>(qkv16 + ((size_t)atom * 3 + 2) * 128)[lane] =
        make_uint2(swaPack16<BF16>(vx.x, vx.y), swaPack16<BF16>(vx.z, vx.w));
  }
}
#else
;
#endif
// One warp (32 lanes, d = 0..31) per (atom, head): coalesced reads/writes, cos/sin loaded once for both q and k.
__global__ void qkvPrepareK(float* __restrict__ qkv, const float* __restrict__ cosT, const float* __restrict__ sinT,
                            int A, int C, int heads, bool bf16, int rowStride = 0,
                            uint16_t* __restrict__ qkv16 = nullptr, int A0 = 0)
#if LF_OWN(0)
{
  int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int d = threadIdx.x & 31;
  if (warpId >= A * heads) return;
  int head = (heads == 4) ? (warpId & 3) : (warpId % heads);
  int atom = (heads == 4) ? (warpId >> 2) : (warpId / heads);
  const int a0 = A0 ? (atom % A0) : atom;
  int rs = rowStride ? rowStride : 3 * C;
  float c = __ldg(cosT + a0 * 16 + (d & 15));
  float sn = __ldg(sinT + a0 * 16 + (d & 15));
  float* base = qkv + (size_t)atom * rs + head * 32;
  #pragma unroll
  for (int part = 0; part < 2; ++part) {
    float* p = base + part * C;
    float x = p[d];
    float s = x * x;
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float inv = rsqrtf(s * (1.f / 32.f) + RMS_EPS);
    float v = x * inv;
    float partner = __shfl_xor_sync(~0u, v, 16);
    float out = (d < 16) ? (v * c - partner * sn) : (v * c + partner * sn);
    if (qkv16) {
      __nv_bfloat16 b = __float2bfloat16_rn(out);
      qkv16[((size_t)atom * 3 + part) * C + head * 32 + d] = *reinterpret_cast<uint16_t*>(&b);
    } else {
      p[d] = bf16 ? bf16Round(out) : out;
    }
  }
  if (qkv16) {
    float* pv = base + 2 * C;
    __nv_bfloat16 b = __float2bfloat16_rn(pv[d]);
    qkv16[((size_t)atom * 3 + 2) * C + head * 32 + d] = *reinterpret_cast<uint16_t*>(&b);
  } else if (bf16) {
    float* pv = base + 2 * C;
    pv[d] = bf16Round(pv[d]);
  }
}
#else
;
#endif
// the windowed attention itself, f32 throughout (no [heads, A, A] matrix): a valid query's keys are the
// valid atoms within halfWindow in rank, valid[rank - hw .. rank + hw], itself among them. A block takes
// 16 consecutive valid queries of one head and walks the union of their windows in tiles of SWA_KT keys
// staged in shared memory; each warp handles four consecutive queries at once, online softmax, a lane a
// key for the scores and a lane a channel for the output. An invalid atom's row is zero (gateLiveK zeroes it in any case).
constexpr int SWA_KT = 144, SWA_Q = 16;     // 16 queries (4 warps) and their whole +-64 window in one tile
__global__ void __launch_bounds__(128, 4) swaWindowK(const float* __restrict__ qkv, const int* __restrict__ valid,
                                                     int nValid, float* __restrict__ ctx, int C,
                                                     int halfWindow, float scale, int rowStride = 0, int A0 = 0)
#if LF_OWN(0)
{
  __shared__ float Ks[SWA_KT][33];
  __shared__ float Vs[SWA_KT][32];
  __shared__ float4 Qs[SWA_Q / 4][32];
  int head = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int r0 = blockIdx.x * SWA_Q, r1 = min(nValid, r0 + SWA_Q) - 1;
  int klo = max(0, r0 - halfWindow), khi = min(nValid - 1, r1 + halfWindow);
  int rs = rowStride ? rowStride : 3 * C;
  if (A0) { const size_t s = (size_t)blockIdx.z; qkv += s * (size_t)A0 * rs; ctx += s * (size_t)A0 * C; }
  // each warp's four consecutive queries, together: one key read serves all four
  int rq = r0 + 4 * warp;
  float m[4], l[4], acc[4];
  float4 q4;
  #pragma unroll
  for (int u = 0; u < 4; ++u) { m[u] = -INFINITY; l[u] = 0.f; acc[u] = 0.f; }
  q4.x = __ldg(qkv + (size_t)valid[min(rq + 0, nValid - 1)] * rs + head * 32 + lane) * scale;
  q4.y = __ldg(qkv + (size_t)valid[min(rq + 1, nValid - 1)] * rs + head * 32 + lane) * scale;
  q4.z = __ldg(qkv + (size_t)valid[min(rq + 2, nValid - 1)] * rs + head * 32 + lane) * scale;
  q4.w = __ldg(qkv + (size_t)valid[min(rq + 3, nValid - 1)] * rs + head * 32 + lane) * scale;
  Qs[warp][lane] = q4;
  for (int t0 = klo; t0 <= khi; t0 += SWA_KT) {
    int n = min(SWA_KT, khi - t0 + 1);
    __syncthreads();
    for (int e = threadIdx.x; e < n * 8; e += blockDim.x) {
      int j = e >> 3, part = e & 7;
      const float* row = qkv + (size_t)valid[t0 + j] * rs + head * 32 + part * 4;
      float4 k = *reinterpret_cast<const float4*>(row + C), v = *reinterpret_cast<const float4*>(row + 2 * C);
      Ks[j][part * 4] = k.x; Ks[j][part * 4 + 1] = k.y; Ks[j][part * 4 + 2] = k.z; Ks[j][part * 4 + 3] = k.w;
      *reinterpret_cast<float4*>(&Vs[j][part * 4]) = v;
    }
    __syncthreads();
    if (rq > r1) continue;
    // the union of the four windows inside this tile
    int lo = max(rq - halfWindow, t0) - t0, hi = min(min(rq + 3, r1) + halfWindow, t0 + n - 1) - t0;
    for (int j0 = lo; j0 <= hi; j0 += 32) {
      int j = j0 + lane, key = t0 + j;
      float s[4] = {0.f, 0.f, 0.f, 0.f};
      if (j <= hi) {
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
          float k = Ks[j][d];
          float4 qv = Qs[warp][d];
          s[0] += qv.x * k;
          s[1] += qv.y * k;
          s[2] += qv.z * k;
          s[3] += qv.w * k;
        }
      }
      float p[4];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        bool ok = j <= hi && abs(key - (rq + u)) <= halfWindow;
        float v = ok ? s[u] : -INFINITY, cm = v;
        #pragma unroll
        for (int o = 16; o; o >>= 1) cm = fmaxf(cm, __shfl_xor_sync(~0u, cm, o));
        float mn = fmaxf(m[u], cm);
        if (mn == -INFINITY) { p[u] = 0.f; continue; }      // nothing of this query's in the chunk yet
        float corr = (m[u] == -INFINITY) ? 0.f : (m[u] == mn) ? 1.f : expf(m[u] - mn);
        p[u] = ok ? expf(v - mn) : 0.f;
        float ps = p[u];
        #pragma unroll
        for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(~0u, ps, o);
        l[u] = l[u] * corr + ps; acc[u] *= corr; m[u] = mn;
      }
      if (j0 + 31 <= hi) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
          float v = Vs[j0 + k][lane];
          #pragma unroll
          for (int u = 0; u < 4; ++u) acc[u] += __shfl_sync(~0u, p[u], k) * v;
        }
      } else {
        int cnt = hi - j0 + 1;
        for (int k = 0; k < cnt; ++k) {
          float v = Vs[j0 + k][lane];
          #pragma unroll
          for (int u = 0; u < 4; ++u) acc[u] += __shfl_sync(~0u, p[u], k) * v;
        }
      }
    }
  }
  #pragma unroll
  for (int u = 0; u < 4; ++u)
    if (rq + u <= r1) ctx[(size_t)valid[rq + u] * C + head * 32 + lane] = acc[u] / l[u];
}
#else
;
#endif
__device__ __forceinline__ void swaLdsm4(uint32_t r[4], const void* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  ldsm4(r, smem);      // (Volta: flash.cuh's emulations)
#else
  uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ void swaLdsm4t(uint32_t r[4], const void* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  ldsm4t(r, smem);
#else
  uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#endif
}
template <bool BF16 = true>
__device__ __forceinline__ void swaMma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  if constexpr (BF16) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
  } else {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ < 750
    mma16816(d, a, b0, b1);
#else
    asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
  }
}
__device__ __forceinline__ void swaCpAsync16(void* smem, const void* gmem, bool pred) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int srcBytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(srcBytes) : "memory");
#else
  *reinterpret_cast<uint4*>(smem) = pred ? *reinterpret_cast<const uint4*>(gmem) : make_uint4(0, 0, 0, 0);
#endif
}
// Tensor Core m16n8k16 (bf16 on sm_80+, m16n8k8 f16 on sm_75) sliding-window atom attention for D == 32, halfWindow <= 64:
// 16 queries x 1 head per warp, 144 keys per window in XOR-swizzled 16-bit smem,
// split K/V cp.async groups (overlaps V loads with Q K^T) and hardware ex2.approx.ftz.f32 (rounded immediately to 7-bit bf16).
#ifndef LF_EF2_SWA_SHARE4
#define LF_EF2_SWA_SHARE4 1
#endif
constexpr int SWA_MMA_Q = 16, SWA_MMA_KT = 144;
__device__ __forceinline__ float swaEx2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// (LF_EF2_SWA_M8: opt-in native Volta m8 path of swaWindowMMAK for !BF16 && !GH && WARPS == 1;
//  default 0 keeps the stock kernels, 1 enables it)
#ifndef LF_EF2_SWA_M8
#define LF_EF2_SWA_M8 0
#endif
// (GH: the gate f16, [A][gateStride] halves)
template <bool BF16 = true, bool GH = false, int WARPS = 1>
__global__ void __launch_bounds__(32 * WARPS, 8 / WARPS)
swaWindowMMAK(const uint16_t* __restrict__ qkv16, const float* __restrict__ gate,
              const int* __restrict__ valid, int nValid,
              float* __restrict__ ctx, half* __restrict__ ctxh, int C, int halfWindow,
              float scale, int gateStride = 0, int A0 = 0)
#if LF_OWN(2)
{
  // Four consecutive 16-query windows share 192 rows instead of staging 4 x 144.
  // The one-warp form keeps arbitrary radii and small grids.
  static_assert(WARPS == 1 || WARPS == 4);
  constexpr int ROWS = SWA_MMA_KT + (WARPS - 1) * SWA_MMA_Q, COPIES = ROWS / (8 * WARPS);
  __shared__ __align__(16) uint16_t Ks[ROWS * 32], Vs[ROWS * 32];
  const int warp = WARPS == 1 ? 0 : ((int)threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int head = blockIdx.y;
  const int g = lane >> 2, tig = lane & 3;
  const int first = blockIdx.x * (WARPS * SWA_MMA_Q), r0 = first + warp * SWA_MMA_Q;
  const int hw = WARPS == 4 ? 64 : halfWindow;
  const int base = max(0, first - hw), klo = max(0, r0 - hw);
  int nKeys, staged;
  if constexpr (WARPS == 1) {
    const int r1 = min(nValid, r0 + SWA_MMA_Q) - 1;
    nKeys = staged = min(nValid - 1, r1 + hw) - klo + 1;
  } else {
    nKeys = min(nValid - klo, r0 - klo + SWA_MMA_Q + hw);
    staged = min(nValid - base, first - base + WARPS * SWA_MMA_Q + hw);
  }
  // Each warp starts at a multiple of 16 rows, preserving the XOR swizzle and MMA slots.
  const uint16_t *Kw = Ks + (klo - base) * 32, *Vw = Vs + (klo - base) * 32;
  const int gs = gateStride ? gateStride : 4 * C;
  if (A0) {
    const size_t s = (size_t)blockIdx.z;
    qkv16 += s * (size_t)A0 * 3 * C;
    if constexpr (GH) gate = reinterpret_cast<const float*>(reinterpret_cast<const half*>(gate) + s * (size_t)A0 * gs);
    else gate += s * (size_t)A0 * gs;
    if (ctxh) ctxh += s * (size_t)A0 * C;
    if (ctx) ctx += s * (size_t)A0 * C;
  }
#ifndef LF_EF2_SWA_SWZ64_FIX
#define LF_EF2_SWA_SWZ64_FIX 1
#endif
  int atoms[COPIES];
#if LF_M8N8K4 && LF_EF2_SWA_M8
  // (Volta m8: V is staged [dim][key] in the same 144-key buffer, the 4-key XOR flashSplitHalf uses)
  auto vtOff = [](int dim, int key) { return dim * SWA_MMA_KT + ((((key >> 2) ^ ((dim >> 2) & 3)) << 2) | (key & 3)); };
#endif
  #pragma unroll
  for (int i = 0; i < COPIES; ++i) {
    int key = (i * WARPS + warp) * 8 + g, c = tig * 8;
    int cs = c ^ ((LF_EF2_SWA_SWZ64_FIX ? ((key >> 1) & 3) : (key & 3)) * 8);
    bool live = (key < staged);
    int atom = live ? __ldg(valid + base + key) : -1;
    atoms[i] = atom;
    swaCpAsync16(Ks + key * 32 + cs, qkv16 + ((size_t)(live ? atom : 0) * 3 + 1) * C + head * 32 + c, live);
  }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
  #pragma unroll
  for (int i = 0; i < COPIES; ++i) {
    int key = (i * WARPS + warp) * 8 + g, c = tig * 8;
    bool live = (atoms[i] >= 0);
#if LF_M8N8K4 && LF_EF2_SWA_M8
    if constexpr (!BF16 && !GH && WARPS == 1) {
      // (m8's PV B fragment reads four contiguous keys of one channel: eight channels of this key land transposed)
      const uint4 v4 = live ? *reinterpret_cast<const uint4*>(qkv16 + ((size_t)(live ? atoms[i] : 0) * 3 + 2) * C + head * 32 + c) : make_uint4(0, 0, 0, 0);
      const half* s8 = reinterpret_cast<const half*>(&v4);
      half* Vh = reinterpret_cast<half*>(Vs);
#pragma unroll
      for (int j = 0; j < 8; ++j) Vh[vtOff(c + j, key)] = s8[j];
    } else
#endif
    {
      int cs = c ^ ((LF_EF2_SWA_SWZ64_FIX ? ((key >> 1) & 3) : (key & 3)) * 8);
      swaCpAsync16(Vs + key * 32 + cs, qkv16 + ((size_t)(live ? atoms[i] : 0) * 3 + 2) * C + head * 32 + c, live);
    }
  }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
  const int rq0 = r0 + g, rq1 = rq0 + 8;
  const int a0 = __ldg(valid + min(rq0, nValid - 1)), a1 = __ldg(valid + min(rq1, nValid - 1));
  uint32_t qa[2][4];
  #pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    int e = ks * 16 + tig * 2;
    qa[ks][0] = __ldg(reinterpret_cast<const uint32_t*>(qkv16 + (size_t)a0 * 3 * C + head * 32 + e));
    qa[ks][1] = __ldg(reinterpret_cast<const uint32_t*>(qkv16 + (size_t)a1 * 3 * C + head * 32 + e));
    qa[ks][2] = __ldg(reinterpret_cast<const uint32_t*>(qkv16 + (size_t)a0 * 3 * C + head * 32 + e + 8));
    qa[ks][3] = __ldg(reinterpret_cast<const uint32_t*>(qkv16 + (size_t)a1 * 3 * C + head * 32 + e + 8));
  }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
  if constexpr (WARPS == 1) __syncwarp(); else __syncthreads();
  const float scaleLog2 = scale * 1.4426950408889634f;
  float sv[SWA_MMA_KT / 8][4];
  float m0 = -1e30f, m1 = -1e30f;
  // At the left edge all four windows start at rank zero. Shorter windows end
  // at 80, 96 or 112: redirect whole missing fragments to the zero rows at 128
  // so even a non-finite V outside the original window cannot enter the product.
  auto slot = [&](int k) { return WARPS == 4 && first == 0 && k >= nKeys ? 128 : k; };
  const int swL = LF_EF2_SWA_SWZ64_FIX ? ((lane >> 1) & 3) : (lane & 3);
#if LF_M8N8K4 && LF_EF2_SWA_M8
  if constexpr (!BF16 && !GH && WARPS == 1) {
    uint32_t qm8[8][2];
    {
      const int mrb = (lane >> 2) & 1, Lb = ((lane & 3) << 2) | ((lane >> 4) << 4);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t p4[4] = {qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kb = ks * 4 + j, r = (j >> 1) * 2, ta = (2 * j) & 3, tb = (ta + 1) & 3;
          uint32_t lo = __shfl_sync(~0u, p4[r], Lb | ta), hi = __shfl_sync(~0u, p4[r + 1], Lb | ta);
          qm8[kb][0] = mrb ? hi : lo;
          lo = __shfl_sync(~0u, p4[r], Lb | tb); hi = __shfl_sync(~0u, p4[r + 1], Lb | tb);
          qm8[kb][1] = mrb ? hi : lo;
        }
      }
    }
    const int cbc = (lane >> 3) & 1, bhi = lane >> 4;
#pragma unroll
    for (int g16 = 0; g16 < SWA_MMA_KT / 16; ++g16) {
      const int key = 16 * g16 + 8 * cbc + (lane & 3) + 4 * bhi;
      const int swz = LF_EF2_SWA_SWZ64_FIX ? ((key >> 1) & 3) : (key & 3);
      float d8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        // (Ks: row key, channel block (kb>>1) XOR-swizzled by key, four halfs within it)
        const uint2 bb = *reinterpret_cast<const uint2*>(Ks + key * 32 + ((kb >> 1) ^ swz) * 8 + (kb & 1) * 4);
        mmaM8N8K4(d8, qm8[kb][0], qm8[kb][1], bb.x, bb.y);
      }
      m8Retile(d8, 0, sv[2 * g16]);
      m8Retile(d8, 1, sv[2 * g16 + 1]);
    }
#pragma unroll
    for (int nt = 0; nt < SWA_MMA_KT / 8; ++nt) {
      int idx = nt * 8 + tig * 2, kr = klo + idx;
      sv[nt][0] = (idx < nKeys && abs(kr - rq0) <= halfWindow) ? sv[nt][0] * scaleLog2 : -1e30f;
      sv[nt][1] = (idx + 1 < nKeys && abs(kr + 1 - rq0) <= halfWindow) ? sv[nt][1] * scaleLog2 : -1e30f;
      sv[nt][2] = (idx < nKeys && abs(kr - rq1) <= halfWindow) ? sv[nt][2] * scaleLog2 : -1e30f;
      sv[nt][3] = (idx + 1 < nKeys && abs(kr + 1 - rq1) <= halfWindow) ? sv[nt][3] * scaleLog2 : -1e30f;
      m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
      m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
    }
  } else
#endif
  {
  uint32_t kb[2][4];
  swaLdsm4(kb[0], Kw + (lane & 7) * 32 + ((lane >> 3) ^ swL) * 8);
  #pragma unroll
  for (int nt = 0; nt < SWA_MMA_KT / 8; ++nt) {
    const int cur = nt & 1;
    if (nt + 1 < SWA_MMA_KT / 8)
      swaLdsm4(kb[cur ^ 1], Kw + (slot((nt + 1) * 8) + (lane & 7)) * 32 + ((lane >> 3) ^ swL) * 8);
    sv[nt][0] = sv[nt][1] = sv[nt][2] = sv[nt][3] = 0.f;
    swaMma16816<BF16>(sv[nt], qa[0], kb[cur][0], kb[cur][1]);
    swaMma16816<BF16>(sv[nt], qa[1], kb[cur][2], kb[cur][3]);
    if constexpr (WARPS == 4) {
      // Only slots 0..15 can cross the lower bound. Those slots always precede
      // the upper bound for radius 64, including the final group.
      const int idx = nt * 8 + tig * 2;
      auto keep = [&](int key, int rq) {
        const int q = rq - klo;
        return nt < 2 ? key >= q - 64 : key <= min(q + 64, nKeys - 1);
      };
      sv[nt][0] = keep(idx, rq0) ? sv[nt][0] * scaleLog2 : -1e30f;
      sv[nt][1] = keep(idx + 1, rq0) ? sv[nt][1] * scaleLog2 : -1e30f;
      sv[nt][2] = keep(idx, rq1) ? sv[nt][2] * scaleLog2 : -1e30f;
      sv[nt][3] = keep(idx + 1, rq1) ? sv[nt][3] * scaleLog2 : -1e30f;
    } else {
      int idx = nt * 8 + tig * 2, kr = klo + idx;
      sv[nt][0] = (idx < nKeys && abs(kr - rq0) <= halfWindow) ? sv[nt][0] * scaleLog2 : -1e30f;
      sv[nt][1] = (idx + 1 < nKeys && abs(kr + 1 - rq0) <= halfWindow) ? sv[nt][1] * scaleLog2 : -1e30f;
      sv[nt][2] = (idx < nKeys && abs(kr - rq1) <= halfWindow) ? sv[nt][2] * scaleLog2 : -1e30f;
      sv[nt][3] = (idx + 1 < nKeys && abs(kr + 1 - rq1) <= halfWindow) ? sv[nt][3] * scaleLog2 : -1e30f;
    }
    m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
    m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
  }
  }
  m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 2));
  float l0 = 0.f, l1 = 0.f;
  #pragma unroll
  for (int t = 0; t < SWA_MMA_KT / 16; ++t) {
    #pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      int nt = 2 * t + s2;
      sv[nt][0] = swaEx2f(sv[nt][0] - m0); sv[nt][1] = swaEx2f(sv[nt][1] - m0);
      sv[nt][2] = swaEx2f(sv[nt][2] - m1); sv[nt][3] = swaEx2f(sv[nt][3] - m1);
      l0 += sv[nt][0] + sv[nt][1]; l1 += sv[nt][2] + sv[nt][3];
    }
    uint32_t p0 = swaPack16<BF16>(sv[2 * t][0], sv[2 * t][1]), p1 = swaPack16<BF16>(sv[2 * t][2], sv[2 * t][3]);
    uint32_t p2 = swaPack16<BF16>(sv[2 * t + 1][0], sv[2 * t + 1][1]), p3 = swaPack16<BF16>(sv[2 * t + 1][2], sv[2 * t + 1][3]);
    uint32_t* pa = reinterpret_cast<uint32_t*>(sv[t]);
    pa[0] = p0; pa[1] = p1; pa[2] = p2; pa[3] = p3;
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
  if constexpr (WARPS == 1) __syncwarp(); else __syncthreads();
  float o[4][4] = {};
#if LF_M8N8K4 && LF_EF2_SWA_M8
  if constexpr (!BF16 && !GH && WARPS == 1) {
    float o8[2][8] = {};
    const half* Vh = reinterpret_cast<const half*>(Vw);
    const int rb2 = (lane >> 2) & 1, Lb = ((lane & 3) << 2) | ((lane >> 4) << 4);
    const int dcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
#pragma unroll
    for (int t = 0; t < SWA_MMA_KT / 16; ++t) {
      const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int rr = (kb >> 1) * 2, ta = (2 * kb) & 3, tb = (ta + 1) & 3;
        uint32_t lo = __shfl_sync(~0u, pa[rr], Lb | ta), hi = __shfl_sync(~0u, pa[rr + 1], Lb | ta);
        const uint32_t A0 = rb2 ? hi : lo;
        lo = __shfl_sync(~0u, pa[rr], Lb | tb); hi = __shfl_sync(~0u, pa[rr + 1], Lb | tb);
        const uint32_t A1 = rb2 ? hi : lo;
#pragma unroll
        for (int dg = 0; dg < 2; ++dg) {
          const uint2 bb = *reinterpret_cast<const uint2*>(Vh + vtOff(dcol + 16 * dg, 16 * t + 4 * kb));
          mmaM8N8K4(o8[dg], A0, A1, bb.x, bb.y);
        }
      }
    }
    m8Retile(o8[0], 0, o[0]);
    m8Retile(o8[0], 1, o[1]);
    m8Retile(o8[1], 0, o[2]);
    m8Retile(o8[1], 1, o[3]);
  } else
#endif
  {
  uint32_t vb0[2][4], vb1[2][4];
  swaLdsm4t(vb0[0], Vw + (((lane >> 3) & 1) * 8 + (lane & 7)) * 32 + ((lane >> 4) ^ swL) * 8);
  swaLdsm4t(vb1[0], Vw + (((lane >> 3) & 1) * 8 + (lane & 7)) * 32 + ((2 + (lane >> 4)) ^ swL) * 8);
  #pragma unroll
  for (int t = 0; t < SWA_MMA_KT / 16; ++t) {
    const int cur = t & 1;
    if (t + 1 < SWA_MMA_KT / 16) {
      swaLdsm4t(vb0[cur ^ 1], Vw + (slot((t + 1) * 16) + ((lane >> 3) & 1) * 8 + (lane & 7)) * 32 + ((lane >> 4) ^ swL) * 8);
      swaLdsm4t(vb1[cur ^ 1], Vw + (slot((t + 1) * 16) + ((lane >> 3) & 1) * 8 + (lane & 7)) * 32 + ((2 + (lane >> 4)) ^ swL) * 8);
    }
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
    swaMma16816<BF16>(o[0], pa, vb0[cur][0], vb0[cur][1]);
    swaMma16816<BF16>(o[1], pa, vb0[cur][2], vb0[cur][3]);
    swaMma16816<BF16>(o[2], pa, vb1[cur][0], vb1[cur][1]);
    swaMma16816<BF16>(o[3], pa, vb1[cur][2], vb1[cur][3]);
  }
  }
  if (rq0 < nValid) {
    float inv0 = 1.f / l0;
    size_t off0 = (size_t)a0 * C + head * 32;
    #pragma unroll
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      float v0 = o[et][0] * inv0, v1 = o[et][1] * inv0;
      if (ctxh) {
        float2 gv = GH ? __half22float2(__ldg(reinterpret_cast<const __half2*>(reinterpret_cast<const half*>(gate) + (size_t)a0 * gs + head * 32 + e)))
                       : __ldg(reinterpret_cast<const float2*>(gate + (size_t)a0 * gs + head * 32 + e));
        *reinterpret_cast<__half2*>(ctxh + off0 + e) =
          __floats2half2_rn(v0 * sigmH(gv.x), v1 * sigmH(gv.y));   // (the gate on one special-function instruction: rounded to f16 here)
      } else {
        *reinterpret_cast<float2*>(ctx + off0 + e) = make_float2(v0, v1);
      }
    }
  }
  if (rq1 < nValid) {
    float inv1 = 1.f / l1;
    size_t off1 = (size_t)a1 * C + head * 32;
    #pragma unroll
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      float v0 = o[et][2] * inv1, v1 = o[et][3] * inv1;
      if (ctxh) {
        float2 gv = GH ? __half22float2(__ldg(reinterpret_cast<const __half2*>(reinterpret_cast<const half*>(gate) + (size_t)a1 * gs + head * 32 + e)))
                       : __ldg(reinterpret_cast<const float2*>(gate + (size_t)a1 * gs + head * 32 + e));
        *reinterpret_cast<__half2*>(ctxh + off1 + e) =
          __floats2half2_rn(v0 * sigmH(gv.x), v1 * sigmH(gv.y));   // (the gate on one special-function instruction: rounded to f16 here)
      } else {
        *reinterpret_cast<float2*>(ctx + off1 + e) = make_float2(v0, v1);
      }
    }
  }
}
#else
;
#endif

template <bool BF16, bool GH = false>
inline void swaWindow16(const uint16_t* qkv16, const float* gate, const int* valid, int nValid, half* ctxh,
                        int C, int hw, int gs, int A0, int S) {
  auto launch = [&](auto count) {
    constexpr int W = decltype(count)::value, Q = W * SWA_MMA_Q;
    const dim3 grid(((unsigned)nValid + Q - 1) / Q, 4u, (unsigned)S);
    swaWindowMMAK<BF16, GH, W><<<grid, W * 32, 0, STREAM>>>(
        qkv16, gate, valid, nValid, nullptr, ctxh, C, hw, 1.f / sqrtf(32.f), gs, A0);
  };
#if LF_EF2_SWA_SHARE4
  // Keep at least 256 blocks across four heads and samples. The first group
  // needs 128 valid ranks so its clipped windows end on 16-row boundaries.
  // An L40S: the sampler -0.7 to -1.1% at 200 to 1,000 tokens. An A100 level, an H100 +1.5% at 600 and 1,000 with five samples.
  const int swaCc = ccOf();
  bool swaOkCc = (swaCc == 89);
#if defined(LF_EF2_MAIN_TU) && LF_EF2_SWA_SHARE4_SM12
  if (!swaOkCc) {
#if LF_EF2_SWA_SHARE4_SM12_AUTO
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
      static std::atomic<int8_t> sm12Auto[64]{};
      int8_t v = sm12Auto[dev].load(std::memory_order_relaxed);
      if (v == 0) {
        int maj = 0, minr = 0, sms = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
          v = (maj == 12 && minr == 0 && (sms == 188 || sms == 170)) ? 1 : -1;
        } else {
          (void)cudaGetLastError();
          v = -1;
        }
        sm12Auto[dev].store(v, std::memory_order_relaxed);
      }
      swaOkCc = (v > 0);
    }
#else
    swaOkCc = (swaCc == 120 || swaCc == 121);
#endif
  }
#endif
  if (swaOkCc && hw == 64 && nValid >= 128 && (size_t)nValid * S >= 4096)
    return launch(std::integral_constant<int, 4>{});
#endif
  launch(std::integral_constant<int, 1>{});
}
template <class TY = float>
__global__ void gateLiveK(const float* __restrict__ ctx, const float* __restrict__ gate,
                          const float* __restrict__ mask, TY* __restrict__ out,
                          size_t A, int C, int gateStride = 0, size_t A0 = 0)
#if LF_OWN(0)
{
  int gs = gateStride ? gateStride : C;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr uintptr_t outAlign = std::is_same_v<TY, half> ? 7 : 15;
  if ((C & 3) == 0 && (gs & 3) == 0 && (((uintptr_t)ctx | (uintptr_t)gate) & 15) == 0 && ((uintptr_t)out & outAlign) == 0) {
    int c4 = C >> 2, gs4 = gs >> 2;
    size_t n4 = A * (size_t)c4;
    if (t >= n4) return;
    size_t a = (c4 == 32) ? (t >> 5) : (t / (size_t)c4);
    int c = (c4 == 32) ? (int)(t & 31) : (int)(t % (size_t)c4);
    size_t ma = A0 ? (a % A0) : a;
    if (__ldg(mask + ma) == 0.f) {
      if constexpr (std::is_same_v<TY, half>) reinterpret_cast<uint2*>(out)[t] = make_uint2(0u, 0u);
      else reinterpret_cast<float4*>(out)[t] = make_float4(0.f, 0.f, 0.f, 0.f);
      return;
    }
    float4 cv = __ldg(reinterpret_cast<const float4*>(ctx) + t);
    float4 gv = __ldg(reinterpret_cast<const float4*>(gate) + a * (size_t)gs4 + c);
    float o0 = cv.x / (1.f + expf(-gv.x));
    float o1 = cv.y / (1.f + expf(-gv.y));
    float o2 = cv.z / (1.f + expf(-gv.z));
    float o3 = cv.w / (1.f + expf(-gv.w));
    if constexpr (std::is_same_v<TY, half>) {
      __half2 h0 = __floats2half2_rn(o0, o1);
      __half2 h1 = __floats2half2_rn(o2, o3);
      reinterpret_cast<uint2*>(out)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&h0),
                                                    *reinterpret_cast<const unsigned*>(&h1));
    } else {
      reinterpret_cast<float4*>(out)[t] = make_float4(o0, o1, o2, o3);
    }
    return;
  }
  const size_t n = A * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    size_t a = i / (size_t)C; int c = (int)(i % (size_t)C);
    size_t ma = A0 ? (a % A0) : a;
    if (mask[ma] == 0.f) { out[i] = (TY)0.f; continue; }
    float val = ctx[i] / (1.f + expf(-gate[a * (size_t)gs + c]));
    if constexpr (std::is_same_v<TY, half>) { out[i] = __float2half(val); }
    else { out[i] = val; }
  }
}
#else
;
#endif
template <bool MH = false, bool DH = false>
__global__ void gatedAddK(float* __restrict__ x, const float* __restrict__ mod, const float* __restrict__ d, int A, int C, int which, int A0 = 0)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (MH || DH) {
    int c4 = C >> 2;
    size_t n4 = (size_t)A * c4;
    if (t >= n4) return;
    size_t a = (c4 == 32) ? (t >> 5) : (t / (size_t)c4);
    int c = (c4 == 32) ? (int)(t & 31) : (int)(t % (size_t)c4);
    size_t ma = A0 ? (a % (size_t)A0) : a;
    auto ld4h = [](const half* p, size_t idx) -> float4 {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(p) + idx);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      return make_float4(f0.x, f0.y, f1.x, f1.y);
    };
    float4 xv = reinterpret_cast<const float4*>(x)[t];
    float4 dv = DH ? ld4h(reinterpret_cast<const half*>(d), t) : __ldg(reinterpret_cast<const float4*>(d) + t);
    float4 mv = MH ? ld4h(reinterpret_cast<const half*>(mod) + ma * 6 * C + which * C, c)
                   : __ldg(reinterpret_cast<const float4*>(mod + ma * 6 * C + which * C) + c);
    reinterpret_cast<float4*>(x)[t] = make_float4(xv.x + mv.x * dv.x, xv.y + mv.y * dv.y, xv.z + mv.z * dv.z, xv.w + mv.w * dv.w);
    return;
  }
  if ((C & 3) == 0 && (((uintptr_t)x | (uintptr_t)mod | (uintptr_t)d) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)A * c4;
    if (t >= n4) return;
    size_t a = (c4 == 32) ? (t >> 5) : (t / (size_t)c4);
    int c = (c4 == 32) ? (int)(t & 31) : (int)(t % (size_t)c4);
    size_t ma = A0 ? (a % (size_t)A0) : a;
    float4 xv = reinterpret_cast<const float4*>(x)[t];
    float4 dv = __ldg(reinterpret_cast<const float4*>(d) + t);
    float4 mv = __ldg(reinterpret_cast<const float4*>(mod + ma * 6 * C + which * C) + c);
    reinterpret_cast<float4*>(x)[t] = make_float4(xv.x + mv.x * dv.x, xv.y + mv.y * dv.y, xv.z + mv.z * dv.z, xv.w + mv.w * dv.w);
    return;
  }
  const size_t n = (size_t)A * C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    size_t a = i / (size_t)C; int c = (int)(i % (size_t)C);
    size_t ma = A0 ? (a % (size_t)A0) : a;
    x[i] += mod[ma * 6 * C + which * C + c] * d[i];
  }
}
#else
;
#endif

struct AtomCtx { int A, C, heads, hidden; const float* mask; const float* cosT; const float* sinT;
                 const int* valid; int nValid;                  // the valid atoms in order (rank -> atom)
                 const int* tokenStart; const int* tokenAtoms;  // each token's valid atoms (CSR)
               };

// Keep the conditional outside the signature so the short kernel parts
// see a declaration of swaBlock in both modes.
#if LF_TC5_EF2_ATOM_FFN_HERE
#define LF_AFFN_PLAN , const tc5ef2atomffn::Params* tc5 = nullptr
#else
#define LF_AFFN_PLAN
#endif
LF_ONCE_EF2H void swaBlock(const AtomCtx& a, float* x, const float* cond, const std::string& B, int halfWindow,
                     const float* preMod = nullptr, const float* preSilu = nullptr,
                     const float* prevMod = nullptr, bool fuseOut = false, bool zeroCtx = true, bool modHalf = false, int S = 1
                     LF_AFFN_PLAN)
#if LF_BODY_EF2H
{
  const size_t A1 = a.A, A = (size_t)S * A1; int C = a.C;
  const int A0 = S > 1 ? (int)A1 : 0;
  size_t acVec = (C & 3) == 0 ? A * (size_t)(C >> 2) : A * C;
  const float* mod = preMod;
  float* att = scratch<float>("atom.att", A * C);
  if (GEMM16) {
    const bool mH = modHalf && mod && C == 128;
    const bool dH = mH && (a.hidden & 7) == 0;
    if (!mod) {
      half* sch = scratch<half>("atom.siluh", A1 * C);
      siluK<half><<<blocks((C & 3) == 0 ? A1 * (size_t)(C >> 2) : A1 * C), 256, 0, STREAM>>>(cond, sch, A1 * C);
      float* modBuf = scratch<float>("atom.mod", A1 * 6 * C);
      gemmHPre(sch, Fh(B + "adaln"), modBuf, A1, C, 6 * C);
      mod = modBuf;
    }
    std::string wqkvg = concatColumns("f/" + B + "qkvg~", C, {{"f/" + B + "qkv", 3 * C, false},
                                                              {"f/" + B + "attnGate", C, false}});
    half* ctxh = scratch<half>("atom.ctxh", A * C);
    int hw = std::min(halfWindow, (int)A1);
    const bool qH = (ATOM_BF16 || FAST) && hw <= 64 && a.heads == 4 && C == 128 && bf16Kernels();
#if defined(LF_EF2_ATOMFFN90)
    if (mH && !prevMod && qH && affn90::useQkv(C, A1)) {
      uint16_t* qkv16 = scratch<uint16_t>("atom.qkv16", A * 3 * C);
      half* gateH = scratch<half>("atom.gateh", A * C);
      affn90::runQkv(x, reinterpret_cast<const half*>(mod), a.cosT, a.sinT, Wh(wqkvg), qkv16, gateH, (int)A1, S);
      if (zeroCtx && a.nValid < (int)A1) CK(cudaMemsetAsync(ctxh, 0, A * C * 2, STREAM));
      if (a.nValid)
        swaWindow16<true, true>(qkv16, reinterpret_cast<const float*>(gateH), a.valid, a.nValid, ctxh, C, hw, C, A0, S);
      if (dH && !fuseOut && affn90::use(C, a.hidden, A1)) {
        affn90::run(x, ctxh, reinterpret_cast<const half*>(mod),
                    Fh(B + "attnOut"), Fh(B + "ffnUp"), Fh(B + "ffnDown"), (int)A1, a.hidden, S);
        return;
      }
      goto afterAttn;
    }
#endif
#if defined(LF_EF2_MAIN_TU) && LF_EF2_ATOMFUSE
    if (mH && !prevMod && qH && dnatomHost::useQkv(C, A1, S, Wh(wqkvg))) {
      uint16_t* qkv16 = scratch<uint16_t>("atom.qkv16", A * 3 * C);
      half* gateH = scratch<half>("atom.gateh", A * C);
      dnatomHost::runQkv(x, reinterpret_cast<const half*>(mod), a.cosT, a.sinT, Wh(wqkvg), qkv16, gateH, (int)A1, S);
      if (zeroCtx && a.nValid < (int)A1) CK(cudaMemsetAsync(ctxh, 0, A * C * 2, STREAM));
      if (a.nValid)
        swaWindow16<true, true>(qkv16, reinterpret_cast<const float*>(gateH), a.valid, a.nValid, ctxh, C, hw, C, A0, S);
      if (dH && !fuseOut && dnatomHost::useFfn(C, a.hidden, A1, S, Fh(B + "ffnUp"))) {
        dnatomHost::runFfn(x, ctxh, reinterpret_cast<const half*>(mod),
                           Fh(B + "attnOut"), Fh(B + "ffnUp"), Fh(B + "ffnDown"), (int)A1, a.hidden, S);
        return;
      }
      goto afterAttn;
    }
#endif
    {
      half* xmh = scratch<half>("atom.xmh", A * C);
      if (dH)
        rmsModulateK<half, true, true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 0, 1,
                                                                                     prevMod ? att : nullptr, 5, prevMod, A0);
      else if (mH)
        rmsModulateK<half, true, false><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 0, 1,
                                                                                      prevMod ? att : nullptr, 5, prevMod, A0);
      else
        rmsModulateK<half><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 0, 1,
                                                                        prevMod ? att : nullptr, 5, prevMod, A0);
      float* qkvg = scratch<float>("atom.qkv", A * 4 * C);
      // qH: q | k | v | gate written f16 by the GEMM (4.4 MB a block at 4,256 atoms where the f32 rows were 8.7), read so by the
      // preparation and by the attention's gate
      // (the sampler 115.5 -> 113.1 ms at 256 residues, 149.0 -> 146.5 at 512, 217.5 -> 212.0 at 1,024)
      if (qH) ltGemm(xmh, Wh(wqkvg), qkvg, true, A, C, 4 * C, nullptr, false, 0.f);
      else gemmHPre(xmh, Wh(wqkvg), qkvg, A, C, 4 * C);
      if ((ATOM_BF16 || FAST) && hw <= 64 && a.heads == 4 && C == 128) {
        uint16_t* qkv16 = scratch<uint16_t>("atom.qkv16", A * 3 * C);
        if (qH) {
          qkvPrepare128K<true, true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(qkvg, a.cosT, a.sinT, (int)A, 4 * C, qkv16, A0);
          if (zeroCtx && a.nValid < (int)A1) CK(cudaMemsetAsync(ctxh, 0, A * C * 2, STREAM));
          if (a.nValid)
            swaWindow16<true, true>(qkv16, reinterpret_cast<const float*>(reinterpret_cast<const half*>(qkvg) + 3 * C),
                                    a.valid, a.nValid, ctxh, C, hw, 4 * C, A0, S);
        } else if (bf16Kernels()) {
          qkvPrepare128K<true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(qkvg, a.cosT, a.sinT, (int)A, 4 * C, qkv16, A0);
          if (zeroCtx && a.nValid < (int)A1) CK(cudaMemsetAsync(ctxh, 0, A * C * 2, STREAM));
          if (a.nValid)
            swaWindow16<true>(qkv16, qkvg + 3 * C, a.valid, a.nValid, ctxh, C, hw, 4 * C, A0, S);
        } else {
          qkvPrepare128K<false><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(qkvg, a.cosT, a.sinT, (int)A, 4 * C, qkv16, A0);
          if (zeroCtx && a.nValid < (int)A1) CK(cudaMemsetAsync(ctxh, 0, A * C * 2, STREAM));
          if (a.nValid)
            swaWindow16<false>(qkv16, qkvg + 3 * C, a.valid, a.nValid, ctxh, C, hw, 4 * C, A0, S);
        }
      } else {
        qkvPrepareK<<<blocks(A * a.heads * 32, 256), 256, 0, STREAM>>>(qkvg, a.cosT, a.sinT, (int)A, C, a.heads, ATOM_BF16, 4 * C, nullptr, A0);
        float* ctx = scratch<float>("atom.ctx", A * C);
        if (a.nValid)
          swaWindowK<<<dim3((unsigned)((a.nValid + SWA_Q - 1) / SWA_Q), (unsigned)a.heads, (unsigned)S), SWA_Q / 4 * 32, 0, STREAM>>>(
              qkvg, a.valid, a.nValid, ctx, C, hw, 1.f / sqrtf(32.f), 4 * C, A0);
        gateLiveK<half><<<blocks(acVec), 256, 0, STREAM>>>(ctx, qkvg + 3 * C, a.mask, ctxh, A, C, 4 * C, (size_t)A0);
      }
    }
#if defined(LF_EF2_ATOMFFN90) || (defined(LF_EF2_MAIN_TU) && LF_EF2_ATOMFUSE)
    afterAttn:;
#endif
#if defined(LF_EF2_ATOMFFN90)
    if (dH && !fuseOut && affn90::use(C, a.hidden, A1)) {
      affn90::run(x, ctxh, reinterpret_cast<const half*>(mod),
                  Fh(B + "attnOut"), Fh(B + "ffnUp"), Fh(B + "ffnDown"), (int)A1, a.hidden, S);
      return;
    }
#endif
#if defined(LF_EF2_MAIN_TU) && LF_EF2_ATOMFUSE
    if (dH && !fuseOut && dnatomHost::useFfn(C, a.hidden, A1, S, Fh(B + "ffnUp"))) {
      dnatomHost::runFfn(x, ctxh, reinterpret_cast<const half*>(mod),
                         Fh(B + "attnOut"), Fh(B + "ffnUp"), Fh(B + "ffnDown"), (int)A1, a.hidden, S);
      return;
    }
#endif
#if LF_TC5_EF2_ATOM_FFN_HERE
    if (tc5 && dH && !fuseOut && tc5ef2atomffn::launch(*tc5, ctxh)) return;
#endif
    half* xmh = scratch<half>("atom.xmh", A * C);
    if (dH) {
      ltGemm(ctxh, Fh(B + "attnOut"), att, true, A, C, C, nullptr, false, 0.f);
      rmsModulateK<half, true, true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 3, 4, att, 2, nullptr, A0);
    } else {
      gemmHPre(ctxh, Fh(B + "attnOut"), att, A, C, C);
      if (mH) rmsModulateK<half, true, false><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 3, 4, att, 2, nullptr, A0);
      else rmsModulateK<half><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 3, 4, att, 2, nullptr, A0);
    }
    float* h = scratch<float>("atom.h", A * 2 * a.hidden);
    half* gh = scratch<half>("atom.gh", A * a.hidden);
    if ((a.hidden & 7) == 0 && (C & 7) == 0) {        // (f16 from the GEMM, as the token blocks' widening: diffusion.cuh)
      half* hh = reinterpret_cast<half*>(h);
      ltGemm(xmh, Fh(B + "ffnUp"), hh, true, A, C, 2 * a.hidden, nullptr, false, 0.f);
      swigluRowsH8K<<<blocks(A * (size_t)(a.hidden >> 3)), 256, 0, STREAM>>>(hh, gh, A, a.hidden);
    } else {
      gemmHPre(xmh, Fh(B + "ffnUp"), h, A, C, 2 * a.hidden);
      swigluK<half><<<blocks((a.hidden & 3) == 0 ? A * (size_t)(a.hidden >> 2) : A * a.hidden), 256, 0, STREAM>>>(h, gh, A, a.hidden);
    }
    if (dH) {
      ltGemm(gh, Fh(B + "ffnDown"), att, true, A, a.hidden, C, nullptr, false, 0.f);
      if (!fuseOut) gatedAddK<true, true><<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5, A0);
    } else {
      gemmHPre(gh, Fh(B + "ffnDown"), att, A, a.hidden, C);
      if (!fuseOut) {
        if (mH) gatedAddK<true, false><<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5, A0);
        else gatedAddK<<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5, A0);
      }
    }
    return;
  }
  if (!mod) {
    const float* sc = preSilu;
    if (!sc) {
      float* scBuf = scratch<float>("atom.silu", A1 * C);
      siluK<float><<<blocks((C & 3) == 0 ? A1 * (size_t)(C >> 2) : A1 * C), 256, 0, STREAM>>>(cond, scBuf, A1 * C);
      sc = scBuf;
    }
    float* modBuf = scratch<float>("atom.mod", A1 * 6 * C);
    gemm(sc, F(B + "adaln"), modBuf, A1, C, 6 * C);
    mod = modBuf;
  }
  float* xm = scratch<float>("atom.xm", A * C);
  rmsModulateK<float><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xm, (int)A, C, 0, 1,
                                                                   prevMod ? att : nullptr, 5, prevMod, A0);
  float* qkv = scratch<float>("atom.qkv", A * 3 * C);
  gemm(xm, F(B + "qkv"), qkv, A, C, 3 * C);
  qkvPrepareK<<<blocks(A * a.heads * 32, 256), 256, 0, STREAM>>>(qkv, a.cosT, a.sinT, (int)A, C, a.heads, ATOM_BF16, 0, nullptr, A0);
  float* ctx = scratch<float>("atom.ctx", A * C);
  if (a.nValid)
    swaWindowK<<<dim3((unsigned)((a.nValid + SWA_Q - 1) / SWA_Q), (unsigned)a.heads, (unsigned)S), SWA_Q / 4 * 32, 0, STREAM>>>(
        qkv, a.valid, a.nValid, ctx, C, std::min(halfWindow, (int)A1), 1.f / sqrtf(32.f), 0, A0);
  float* gate = scratch<float>("atom.gate", A * C);
  gemm(xm, F(B + "attnGate"), gate, A, C, C);
  gateLiveK<float><<<blocks(acVec), 256, 0, STREAM>>>(ctx, gate, a.mask, xm, A, C, 0, (size_t)A0);     // (xm: read for the last time just above)
  gemm(xm, F(B + "attnOut"), att, A, C, C);
  rmsModulateK<float><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xm, (int)A, C, 3, 4, att, 2, nullptr, A0);
  float* h = scratch<float>("atom.h", A * 2 * a.hidden); float* g = scratch<float>("atom.g", A * a.hidden);
  gemm(xm, F(B + "ffnUp"), h, A, C, 2 * a.hidden);
  swigluK<float><<<blocks((a.hidden & 3) == 0 ? A * (size_t)(a.hidden >> 2) : A * a.hidden), 256, 0, STREAM>>>(h, g, A, a.hidden);
  gemm(g, F(B + "ffnDown"), att, A, a.hidden, C);
  if (!fuseOut) gatedAddK<<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5, A0);
}
#else
;
#endif
#undef LF_AFFN_PLAN

LF_ONCE_EF2H void swaStack(const AtomCtx& a, float* x, const float* cond, const std::string& prefix, int blocksN, int halfWindow,
                     const float* preModStack = nullptr, bool modHalf = false, int S = 1)
#if LF_BODY_EF2H
{
  const float* sc = nullptr;
  if (!preModStack && blocksN > 0) {
    size_t A = a.A; int C = a.C;
    size_t acVec = (C & 3) == 0 ? A * (size_t)(C >> 2) : A * C;
    float* scBuf = scratch<float>("atom.silu", A * C);
    siluK<float><<<blocks(acVec), 256, 0, STREAM>>>(cond, scBuf, A * C);
    sc = scBuf;
  }
  size_t modStride = (size_t)a.A * 6 * a.C;
  bool canFuse = preModStack != nullptr;
  auto modAt = [&](int b) -> const float* {
    if (!preModStack) return nullptr;
    if (modHalf) return reinterpret_cast<const float*>(reinterpret_cast<const half*>(preModStack) + (size_t)b * modStride);
    return preModStack + (size_t)b * modStride;
  };
  bool useAffn90 = false;
#if defined(LF_EF2_ATOMFFN90)
  useAffn90 = GEMM16 && modHalf && preModStack && affn90::use(a.C, a.hidden, a.A);
#endif
#if defined(LF_EF2_MAIN_TU) && LF_EF2_ATOMFUSE
  useAffn90 = useAffn90 || (GEMM16 && modHalf && preModStack && dnatomHost::useFfn(a.C, a.hidden, a.A, S));
#endif
#if LF_TC5_EF2_ATOM_FFN_HERE
  const float* pending = nullptr;
#endif
  for (int b = 0; b < blocksN; ++b) {
    const float* curMod = modAt(b);
#if LF_TC5_EF2_ATOM_FFN_HERE
    const auto block = prefix + "/blocks/" + std::to_string(b) + "/";
    tc5ef2atomffn::Params plan{};
    const bool ready = !useAffn90 && GEMM16 && modHalf && tc5ef2atomffn::prepare(plan, x, curMod, block, a.C, a.hidden, a.A, S);
    // Only carry an add actually deferred by the previous block. If the
    // context fails the final alignment check, !defer still runs gatedAddK.
    const bool defer = canFuse && !useAffn90 && !ready && b + 1 < blocksN;
    swaBlock(a, x, cond, block, halfWindow, curMod, sc, pending, defer, b == 0, modHalf, S, ready ? &plan : nullptr);
    pending = defer ? curMod : nullptr;
#else
    const float* prevMod = (canFuse && !useAffn90 && b > 0) ? modAt(b - 1) : nullptr;
    swaBlock(a, x, cond, prefix + "/blocks/" + std::to_string(b) + "/", halfWindow,
             curMod, sc, prevMod, canFuse && !useAffn90 && (b + 1 < blocksN), b == 0, modHalf, S);
#endif
  }
}
#else
;
#endif

__global__ void reluK(float* __restrict__ x, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)x & 15) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 xv = reinterpret_cast<const float4*>(x)[t];
      reinterpret_cast<float4*>(x)[t] = make_float4(fmaxf(xv.x, 0.f), fmaxf(xv.y, 0.f), fmaxf(xv.z, 0.f), fmaxf(xv.w, 0.f));
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) x[i] = fmaxf(x[i], 0.f);
}
#else
;
#endif
// mean over each token's atoms, weighted by the mask, into s_inputs' first C columns (row stride ld)
__global__ void scatterMeanK(const float* __restrict__ v, const int* __restrict__ tokenStart,
                             const int* __restrict__ tokenAtoms, const float* __restrict__ mask,
                             float* __restrict__ out, int T, int C, int ld,
                             bool relu = false, const float* __restrict__ add = nullptr, int T0 = 0, int A0 = 0)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // one thread per (token, channel)
  if (t >= (size_t)T * C) return;
  int token = (int)(t / C), c = (int)(t % C);
  int s = T0 ? (token / T0) : 0, tl = T0 ? (token % T0) : token;
  const size_t aOff = (size_t)s * A0;
  float sAcc = 0, w = 0;
  int k0 = __ldg(tokenStart + tl), k1 = __ldg(tokenStart + tl + 1);
  for (int k = k0; k < k1; ++k) {
    int a = __ldg(tokenAtoms + k);
    float m = __ldg(mask + a);
    float val = __ldg(v + (aOff + a) * C + c);
    if (relu) val = fmaxf(val, 0.f);
    sAcc += val * m; w += m;
  }
  float res = sAcc / fmaxf(w, 1e-9f);
  if (add) res += __ldg(add + (size_t)tl * C + c);
  out[(size_t)token * ld + c] = res;
}
#else
;
#endif
// Vectorized float4 scatterMean for C == 768 (1 block of 192 threads per (token, sample), token-grouped for L2 reuse of tokenAtoms/mask/add)
__global__ void __launch_bounds__(192, 8)
scatterMean768K(const float* __restrict__ v, const int* __restrict__ tokenStart,
                const int* __restrict__ tokenAtoms, const float* __restrict__ mask,
                float* __restrict__ out, int T1, int A1, int S, bool relu, const float* __restrict__ add)
#if LF_OWN(0)
{
  __shared__ int sAt[64];
  __shared__ float sM[64];
  __shared__ float sInvW;
  const int bid = (int)blockIdx.x, tid = threadIdx.x;
  const int tl = (S > 1) ? (bid / S) : bid;
  const int s = (S > 1) ? (bid - tl * S) : 0;
  const int k0 = __ldg(tokenStart + tl), k1 = __ldg(tokenStart + tl + 1), cnt = k1 - k0;
  const size_t aOff = (size_t)s * A1;
  const float4 ad = add ? __ldg(reinterpret_cast<const float4*>(add + (size_t)tl * 768) + tid) : make_float4(0.f, 0.f, 0.f, 0.f);
  if (cnt <= 64) {
    if (tid < cnt) {
      const int a = __ldg(tokenAtoms + k0 + tid);
      sAt[tid] = a;
      sM[tid] = __ldg(mask + a);
    }
    __syncthreads();
    if (tid == 0) {
      float w = 0.f;
      for (int i = 0; i < cnt; ++i) w += sM[i];
      sInvW = 1.f / fmaxf(w, 1e-9f);
    }
    __syncthreads();
    const float invW = sInvW;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int i = 0; i < cnt; ++i) {
      const float m = sM[i];
      float4 vv = __ldg(reinterpret_cast<const float4*>(v + (aOff + sAt[i]) * 768) + tid);
      if (relu) { vv.x = fmaxf(vv.x, 0.f); vv.y = fmaxf(vv.y, 0.f); vv.z = fmaxf(vv.z, 0.f); vv.w = fmaxf(vv.w, 0.f); }
      s0 += vv.x * m; s1 += vv.y * m; s2 += vv.z * m; s3 += vv.w * m;
    }
    reinterpret_cast<float4*>(out + ((size_t)s * T1 + tl) * 768)[tid] =
        make_float4(s0 * invW + ad.x, s1 * invW + ad.y, s2 * invW + ad.z, s3 * invW + ad.w);
    return;
  }
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, w = 0.f;
  for (int k = k0; k < k1; ++k) {
    const int a = __ldg(tokenAtoms + k);
    const float m = __ldg(mask + a);
    float4 vv = __ldg(reinterpret_cast<const float4*>(v + (aOff + a) * 768) + tid);
    if (relu) { vv.x = fmaxf(vv.x, 0.f); vv.y = fmaxf(vv.y, 0.f); vv.z = fmaxf(vv.z, 0.f); vv.w = fmaxf(vv.w, 0.f); }
    s0 += vv.x * m; s1 += vv.y * m; s2 += vv.z * m; s3 += vv.w * m; w += m;
  }
  const float invW = 1.f / fmaxf(w, 1e-9f);
  reinterpret_cast<float4*>(out + ((size_t)s * T1 + tl) * 768)[tid] =
      make_float4(s0 * invW + ad.x, s1 * invW + ad.y, s2 * invW + ad.z, s3 * invW + ad.w);
}
#else
;
#endif
__global__ void tailInputsK(const float* aatype, const float* profile, const float* delMean, float* out, int T, int C,
                            int K, int ld)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * (2 * K + 1)) return;
  int token = (int)(t / (2 * K + 1)), f = (int)(t % (2 * K + 1));
  float v = f < K ? aatype[token * K + f] : !profile ? 0.f : f < 2 * K ? profile[token * K + f - K] : delMean[token];
  out[(size_t)token * ld + C + f] = v;
}
#else
;
#endif

// the atom side of an input, built once: features -> c0, the rope table, ranks
struct Atoms { AtomCtx ctx; float* c0; };
LF_ONCE_EF2H Atoms prepareAtoms(int A, const std::string& prefix)
#if LF_BODY_EF2H
{
  Atoms at{};
  int C = (int)M.meta("meta/atomChannels");
  at.ctx.A = A; at.ctx.C = C; at.ctx.heads = (int)M.meta("meta/atomHeads");
  at.ctx.hidden = (int)dimOf("f/" + prefix + "/blocks/0/ffnDown", 0);
  at.ctx.mask = W("atom_mask");
  {   // the valid atoms in order, and each token's (for the windowed attention and the pooling)
    std::vector<float> mask = download(at.ctx.mask, A);
    std::vector<int> toToken(A), valid;
    CK(cudaMemcpy(toToken.data(), Idev("atom_to_token"), (size_t)A * 4, cudaMemcpyDeviceToHost));
    int T = (int)M.meta("meta/tokens");
    std::vector<std::vector<int>> byToken(T);
    for (int a = 0; a < A; ++a) if (mask[a] != 0.f) { valid.push_back(a); byToken.at(toToken[a]).push_back(a); }
    std::vector<int> start{0}, atoms;
    for (auto& v : byToken) { atoms.insert(atoms.end(), v.begin(), v.end()); start.push_back((int)atoms.size()); }
    at.ctx.nValid = (int)valid.size();
    at.ctx.valid = upload(valid.data(), std::max<size_t>(valid.size(), 1));
    at.ctx.tokenStart = upload(start.data(), start.size());
    at.ctx.tokenAtoms = upload(atoms.data(), std::max<size_t>(atoms.size(), 1));
  }
  float* cosT = dalloc((size_t)A * 16); float* sinT = dalloc((size_t)A * 16);
  ropeTableK<<<blocks((size_t)A * 16), 256, 0, STREAM>>>(W("ref_pos"), Idev("ref_space_uid"), cosT, sinT, A);
  at.ctx.cosT = cosT; at.ctx.sinT = sinT;
  float* feat = scratch<float>("atom.features", (size_t)A * ATOM_FEATURES);
  atomFeaturesK<<<blocks((size_t)A * ATOM_FEATURES), 256, 0, STREAM>>>(W("ref_pos"), W("ref_charge"), at.ctx.mask,
    Idev("ref_element"), Idev("ref_atom_name_chars"), feat, A);
  at.c0 = dalloc((size_t)A * C);
  gemm(feat, F(prefix + "/linear"), at.c0, A, ATOM_FEATURES, C);
  layerNorm(at.c0, at.c0, A, C, F(prefix + "/norm/scale"), F(prefix + "/norm/offset"));
  return at;
}
#else
;
#endif

inline void freeAtoms(Atoms& at) {
  CK(cudaStreamSynchronize(STREAM));
  for (const void* p : {(const void*)at.c0, (const void*)at.ctx.cosT, (const void*)at.ctx.sinT,
                        (const void*)at.ctx.valid, (const void*)at.ctx.tokenStart, (const void*)at.ctx.tokenAtoms})
    CK(cudaFree((void*)p));
  at = Atoms{};
}
// the inputs embedder: s_inputs [T, 451] = [pool(relu(stack(c0) @ toToken)) | aatype | profile | deletion mean]
// halfWindow 64 is biohub's esm package - the vendor's code, which windows every atom stack (flash-attn
// window_size=(64, 64) on CUDA, the rank mask on the CPU). Dense is the page's reading, from Synthyra's
// fastplms, which never windows this stage (dev/ef2.md); --inputs-window=0 is that arm. Measured
// natively against the crystals, neither reading wins everywhere: 6MRR 0.92 A windowed against 1.59
// dense (five seeds), 1QYS 0.89 against 0.94, 5CAJ 2.10 against 1.86 (three)
inline int INPUTS_HALF_WINDOW = 64;
LF_ONCE_EF2H void inputsEmbedder(int T, int A, float* sInputs, int sWidth, bool check = false)
#if LF_BODY_EF2H
{
  Atoms at = prepareAtoms(A, "atom");
  if (check) checkOracle("atom norm (c0)", at.c0, (size_t)A * at.ctx.C, "o/atom/norm");
  int C = at.ctx.C, Ct = (int)dimOf("f/atom/toToken", 1), K = (int)M.meta("meta/classes");
  float* x = scratch<float>("embed.x", (size_t)A * C);
  CK(cudaMemcpyAsync(x, at.c0, (size_t)A * C * 4, cudaMemcpyDeviceToDevice, STREAM));
  size_t acVec = (C & 3) == 0 ? (size_t)A * (C >> 2) : (size_t)A * C;
  float* sc = scratch<float>("atom.silu", (size_t)A * C);
  siluK<<<blocks(acVec), 256, 0, STREAM>>>(at.c0, sc, (size_t)A * C);
  for (int b = 0; b < (int)M.meta("meta/atomBlocks"); ++b) {
    swaBlock(at.ctx, x, at.c0, "atom/blocks/" + std::to_string(b) + "/", INPUTS_HALF_WINDOW, nullptr, sc);
    if (check) checkOracle(("atom block " + std::to_string(b)).c_str(), x, (size_t)A * C, "o/atom/block" + std::to_string(b));
  }
  float* tok = scratch<float>("embed.tok", (size_t)A * Ct);
  gemm(x, F("atom/toToken"), tok, A, C, Ct);
  reluK<<<blocks((Ct & 3) == 0 ? (size_t)A * (Ct >> 2) : (size_t)A * Ct), 256, 0, STREAM>>>(tok, (size_t)A * Ct);
  scatterMeanK<<<blocks((size_t)T * Ct), 256, 0, STREAM>>>(tok, at.ctx.tokenStart, at.ctx.tokenAtoms, at.ctx.mask, sInputs, T, Ct, sWidth);
  // the alignment's profile and mean deletion only where the checkpoint reads them: the released models do; the
  // experimental tier (disable_msa_features) zeroes both, and its bundles predate the field
  const bool msaFeatures = M.has("meta/msaFeatures") && M.meta("meta/msaFeatures") > 0;
  tailInputsK<<<blocks((size_t)T * (2 * K + 1)), 256, 0, STREAM>>>(W("aatype"), msaFeatures ? W("profile") : nullptr,
                                                                 msaFeatures ? W("deletion_mean") : nullptr, sInputs,
                                                                 T, Ct, K, sWidth);
  freeAtoms(at);
}
#else
;
#endif
