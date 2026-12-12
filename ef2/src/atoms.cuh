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
#include "../../af3/src/fusedtransition.cuh"
#include "ops.cuh"

constexpr int ATOM_FEATURES = 3 + 1 + 1 + 128 + 4 * 64;   // 389
constexpr float RMS_EPS = 1.1920928955078125e-7f;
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
                              const int* nameChars, float* out, int A) {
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
// the rotary table [A, 16]: x's two pairs (base 20), y's, z's, then the space uid's ten (base 10000);
// spacing 1 / base^(i/n); stored in bfloat16 as the model stores it
__device__ __constant__ double ATOM_INV_FREQ[16] = {
  0x1.0000000000000p+0, 0x1.c9f25c5bfedd9p-3, 0x1.0000000000000p+0, 0x1.c9f25c5bfedd9p-3,
  0x1.0000000000000p+0, 0x1.c9f25c5bfedd9p-3, 0x1.0000000000000p+0, 0x1.97a967f7524b3p-2,
  0x1.44960c576b374p-3, 0x1.0270ac3f8a9fap-4, 0x1.9b8c272fbe6dep-6, 0x1.47ae147ae147bp-7,
  0x1.04e74cc73ee88p-8, 0x1.9f7861b7937a3p-10, 0x1.4acda94717d66p-11, 0x1.0763f01e8e5adp-12
};
__global__ void ropeTableK(const float* pos, const int* uid, float* cosT, float* sinT, int A) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= A * 16) return;
  int atom = t >> 4, at = t & 15;
  double coord = (at < 6) ? (double)pos[atom * 3 + (at >> 1)] : (double)uid[atom];
  float s, c;
  fastSincosD(coord * ATOM_INV_FREQ[at], &s, &c);
  cosT[t] = bf16Round(c);
  sinT[t] = bf16Round(s);
}
__global__ void rankK(const float* __restrict__ mask, int* __restrict__ rank, int A) {      // inclusive scan, 256 threads
  if (blockIdx.x) return;
  __shared__ int warpSums[8];
  __shared__ int base;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) base = 0;
  __syncthreads();
  for (int a0 = 0; a0 < A; a0 += 256) {
    int a = a0 + tid;
    int v = (a < A && mask[a] != 0.f) ? 1 : 0;
    int s = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int n = __shfl_up_sync(~0u, s, o);
      if (lane >= o) s += n;
    }
    if (lane == 31) warpSums[warp] = s;
    __syncthreads();
    if (warp == 0) {
      int ws = (lane < 8) ? warpSums[lane] : 0;
      #pragma unroll
      for (int o = 1; o < 8; o <<= 1) {
        int n = __shfl_up_sync(~0u, ws, o);
        if (lane >= o) ws += n;
      }
      if (lane < 8) warpSums[lane] = ws;
    }
    __syncthreads();
    int prefix = base + (warp > 0 ? warpSums[warp - 1] : 0) + s;
    if (a < A) rank[a] = prefix - 1;
    if (tid == 255) base += warpSums[7];
    __syncthreads();
  }
}
template <class TY = float>
__global__ void siluK(const float* __restrict__ x, TY* __restrict__ y, size_t n) {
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
  if (t < n) {
    float v = siluF(x[t]);
    if constexpr (std::is_same_v<TY, half>) y[t] = __float2half(v);
    else y[t] = v;
  }
}
// rms(x) * (1 + mod[scale]) + mod[shift], a warp a row (C = 128); optionally fuses x += dMod[gateWhich] * d first
// MH: mod / dMod stored as f16 (half the 79 MB at 512 residues -> fits in L2); DH: d stored as f16 (ltGemm yHalf)
template <class TY = float, bool MH = false, bool DH = false>
__global__ void rmsModulateK(float* __restrict__ x, const float* __restrict__ mod, TY* __restrict__ y,
                             int rows, int C, int shift, int scale,
                             const float* __restrict__ d = nullptr, int gateWhich = 0,
                             const float* __restrict__ dMod = nullptr) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  float* xr = x + (size_t)row * C;
  TY* yr = y + (size_t)row * C;
  if constexpr (MH || DH) {
    if (C == 128) {
      auto ld4h = [](const half* p, int idx) -> float4 {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(p) + idx);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
      };
      float4 v = __ldg(reinterpret_cast<const float4*>(xr) + lane);
      if (d) {
        const float4 dv = DH ? ld4h(reinterpret_cast<const half*>(d) + (size_t)row * 128, lane)
                             : __ldg(reinterpret_cast<const float4*>(d + (size_t)row * 128) + lane);
        const float* dmBase = dMod ? dMod : mod;
        const float4 gv = MH ? ld4h(reinterpret_cast<const half*>(dmBase) + (size_t)row * 6 * 128 + gateWhich * 128, lane)
                             : __ldg(reinterpret_cast<const float4*>(dmBase + (size_t)row * 6 * 128 + gateWhich * 128) + lane);
        v.x += gv.x * dv.x; v.y += gv.y * dv.y; v.z += gv.z * dv.z; v.w += gv.w * dv.w;
        reinterpret_cast<float4*>(xr)[lane] = v;
      }
      float s = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
      #pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float inv = rsqrtf(s * (1.f / 128.f) + RMS_EPS);
      const float4 sc = MH ? ld4h(reinterpret_cast<const half*>(mod) + (size_t)row * 6 * 128 + scale * 128, lane)
                           : __ldg(reinterpret_cast<const float4*>(mod + (size_t)row * 6 * 128 + scale * 128) + lane);
      const float4 sh = MH ? ld4h(reinterpret_cast<const half*>(mod) + (size_t)row * 6 * 128 + shift * 128, lane)
                           : __ldg(reinterpret_cast<const float4*>(mod + (size_t)row * 6 * 128 + shift * 128) + lane);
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
  const float* m = mod + (size_t)row * 6 * C;
  const float* dm = (dMod ? dMod : mod) + (size_t)row * 6 * C;
  const float* dr = d ? d + (size_t)row * C : nullptr;
  if (C == 128) {
    if constexpr (std::is_same_v<TY, half>) {
      if ((((uintptr_t)xr | (uintptr_t)m | (uintptr_t)dm | (uintptr_t)dr) & 15) == 0 && ((uintptr_t)yr & 7) == 0) {
        float4 v = __ldg(reinterpret_cast<const float4*>(xr) + lane);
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
      float v = __ldg(xr + c);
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
                               int A, int rs, uint16_t* __restrict__ qkv16) {
  int atom = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (atom >= A) return;
  int lane = threadIdx.x & 31;
  int head = lane >> 3, sub = lane & 7;
  float2 c2 = __ldg(reinterpret_cast<const float2*>(cosT + atom * 16) + sub);
  float2 s2 = __ldg(reinterpret_cast<const float2*>(sinT + atom * 16) + sub);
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
// One warp (32 lanes, d = 0..31) per (atom, head): coalesced reads/writes, cos/sin loaded once for both q and k.
__global__ void qkvPrepareK(float* __restrict__ qkv, const float* __restrict__ cosT, const float* __restrict__ sinT,
                            int A, int C, int heads, bool bf16, int rowStride = 0,
                            uint16_t* __restrict__ qkv16 = nullptr) {
  int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int d = threadIdx.x & 31;
  if (warpId >= A * heads) return;
  int head = (heads == 4) ? (warpId & 3) : (warpId % heads);
  int atom = (heads == 4) ? (warpId >> 2) : (warpId / heads);
  int rs = rowStride ? rowStride : 3 * C;
  float c = __ldg(cosT + atom * 16 + (d & 15));
  float sn = __ldg(sinT + atom * 16 + (d & 15));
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
// the windowed attention itself, f32 throughout (no [heads, A, A] matrix): a valid query's keys are the
// valid atoms within halfWindow in rank, valid[rank - hw .. rank + hw], itself among them. A block takes
// 32 consecutive valid queries of one head and walks the union of their windows in tiles of SWA_KT keys
// staged in shared memory; a warp a query at a time, online softmax, a lane a key for the scores and a
// lane a channel for the output. An invalid atom's row is zero (gateLiveK zeroes it in any case).
constexpr int SWA_KT = 144, SWA_Q = 16;     // 16 queries (4 warps) and their whole +-64 window in one tile
__global__ void __launch_bounds__(128, 4) swaWindowK(const float* __restrict__ qkv, const int* __restrict__ valid,
                                                     int nValid, float* __restrict__ ctx, int C,
                                                     int halfWindow, float scale, int rowStride = 0) {
  __shared__ float Ks[SWA_KT][33];
  __shared__ float Vs[SWA_KT][32];
  __shared__ float4 Qs[SWA_Q / 4][32];
  int head = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  int r0 = blockIdx.x * SWA_Q, r1 = min(nValid, r0 + SWA_Q) - 1;
  int klo = max(0, r0 - halfWindow), khi = min(nValid - 1, r1 + halfWindow);
  int rs = rowStride ? rowStride : 3 * C;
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
// 1 warp (32 threads, 16 queries x 1 head per block, 18 KB smem -> higher occupancy and SM balance), 144 keys in XOR-swizzled 16-bit smem,
// split K/V cp.async groups (overlaps V loads with Q K^T) and hardware ex2.approx.ftz.f32 (rounded immediately to 7-bit bf16).
constexpr int SWA_MMA_Q = 16, SWA_MMA_KT = 144;
__device__ __forceinline__ float swaEx2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// (GH: the gate f16, [A][gateStride] halves)
template <bool BF16 = true, bool GH = false>
__global__ void __launch_bounds__(32, 8)
swaWindowMMAK(const uint16_t* __restrict__ qkv16, const float* __restrict__ gate,
              const int* __restrict__ valid, int nValid,
              float* __restrict__ ctx, half* __restrict__ ctxh, int C, int halfWindow,
              float scale, int gateStride = 0) {
  __shared__ __align__(16) uint16_t Kw[SWA_MMA_KT * 32];
  __shared__ __align__(16) uint16_t Vw[SWA_MMA_KT * 32];
  const int lane = threadIdx.x & 31;
  const int head = blockIdx.y;
  const int g = lane >> 2, tig = lane & 3;
  const int r0 = blockIdx.x * SWA_MMA_Q, r1 = min(nValid, r0 + SWA_MMA_Q) - 1;
  const int klo = max(0, r0 - halfWindow), khi = min(nValid - 1, r1 + halfWindow);
  const int nKeys = khi - klo + 1;
  const int gs = gateStride ? gateStride : 4 * C;
  int atoms[SWA_MMA_KT / 8];
  #pragma unroll
  for (int i = 0; i < SWA_MMA_KT / 8; ++i) {
    int key = i * 8 + g, c = tig * 8, cs = c ^ ((key & 3) * 8);
    bool live = (key < nKeys);
    int atom = live ? __ldg(valid + klo + key) : -1;
    atoms[i] = atom;
    swaCpAsync16(Kw + key * 32 + cs, qkv16 + ((size_t)(live ? atom : 0) * 3 + 1) * C + head * 32 + c, live);
  }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
  #pragma unroll
  for (int i = 0; i < SWA_MMA_KT / 8; ++i) {
    int key = i * 8 + g, c = tig * 8, cs = c ^ ((key & 3) * 8);
    bool live = (atoms[i] >= 0);
    swaCpAsync16(Vw + key * 32 + cs, qkv16 + ((size_t)(live ? atoms[i] : 0) * 3 + 2) * C + head * 32 + c, live);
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
  __syncwarp();
  const float scaleLog2 = scale * 1.4426950408889634f;
  float sv[SWA_MMA_KT / 8][4];
  float m0 = -1e30f, m1 = -1e30f;
  uint32_t kb[2][4];
  swaLdsm4(kb[0], Kw + (lane & 7) * 32 + ((lane >> 3) ^ (lane & 3)) * 8);
  #pragma unroll
  for (int nt = 0; nt < SWA_MMA_KT / 8; ++nt) {
    const int cur = nt & 1;
    if (nt + 1 < SWA_MMA_KT / 8)
      swaLdsm4(kb[cur ^ 1], Kw + ((nt + 1) * 8 + (lane & 7)) * 32 + ((lane >> 3) ^ (lane & 3)) * 8);
    sv[nt][0] = sv[nt][1] = sv[nt][2] = sv[nt][3] = 0.f;
    swaMma16816<BF16>(sv[nt], qa[0], kb[cur][0], kb[cur][1]);
    swaMma16816<BF16>(sv[nt], qa[1], kb[cur][2], kb[cur][3]);
    int idx = nt * 8 + tig * 2, kr = klo + idx;
    sv[nt][0] = (idx < nKeys && abs(kr - rq0) <= halfWindow) ? sv[nt][0] * scaleLog2 : -1e30f;
    sv[nt][1] = (idx + 1 < nKeys && abs(kr + 1 - rq0) <= halfWindow) ? sv[nt][1] * scaleLog2 : -1e30f;
    sv[nt][2] = (idx < nKeys && abs(kr - rq1) <= halfWindow) ? sv[nt][2] * scaleLog2 : -1e30f;
    sv[nt][3] = (idx + 1 < nKeys && abs(kr + 1 - rq1) <= halfWindow) ? sv[nt][3] * scaleLog2 : -1e30f;
    m0 = fmaxf(m0, fmaxf(sv[nt][0], sv[nt][1]));
    m1 = fmaxf(m1, fmaxf(sv[nt][2], sv[nt][3]));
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
  __syncwarp();
  float o[4][4] = {};
  uint32_t vb0[2][4], vb1[2][4];
  swaLdsm4t(vb0[0], Vw + (((lane >> 3) & 1) * 8 + (lane & 7)) * 32 + ((lane >> 4) ^ (lane & 3)) * 8);
  swaLdsm4t(vb1[0], Vw + (((lane >> 3) & 1) * 8 + (lane & 7)) * 32 + ((2 + (lane >> 4)) ^ (lane & 3)) * 8);
  #pragma unroll
  for (int t = 0; t < SWA_MMA_KT / 16; ++t) {
    const int cur = t & 1;
    if (t + 1 < SWA_MMA_KT / 16) {
      swaLdsm4t(vb0[cur ^ 1], Vw + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * 32 + ((lane >> 4) ^ (lane & 3)) * 8);
      swaLdsm4t(vb1[cur ^ 1], Vw + ((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * 32 + ((2 + (lane >> 4)) ^ (lane & 3)) * 8);
    }
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(sv[t]);
    swaMma16816<BF16>(o[0], pa, vb0[cur][0], vb0[cur][1]);
    swaMma16816<BF16>(o[1], pa, vb0[cur][2], vb0[cur][3]);
    swaMma16816<BF16>(o[2], pa, vb1[cur][0], vb1[cur][1]);
    swaMma16816<BF16>(o[3], pa, vb1[cur][2], vb1[cur][3]);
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
template <class TY = float>
__global__ void gateLiveK(const float* __restrict__ ctx, const float* __restrict__ gate,
                          const float* __restrict__ mask, TY* __restrict__ out,
                          size_t A, int C, int gateStride = 0) {
  int gs = gateStride ? gateStride : C;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr uintptr_t outAlign = std::is_same_v<TY, half> ? 7 : 15;
  if ((C & 3) == 0 && (gs & 3) == 0 && (((uintptr_t)ctx | (uintptr_t)gate) & 15) == 0 && ((uintptr_t)out & outAlign) == 0) {
    int c4 = C >> 2, gs4 = gs >> 2;
    size_t n4 = A * (size_t)c4;
    if (t >= n4) return;
    size_t a = (c4 == 32) ? (t >> 5) : (t / (size_t)c4);
    int c = (c4 == 32) ? (int)(t & 31) : (int)(t % (size_t)c4);
    if (__ldg(mask + a) == 0.f) {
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
  if (t >= A * C) return;
  size_t a = t / C; int c = (int)(t % C);
  if (mask[a] == 0.f) { out[t] = (TY)0.f; return; }
  float val = ctx[t] / (1.f + expf(-gate[a * (size_t)gs + c]));
  if constexpr (std::is_same_v<TY, half>) out[t] = __float2half(val);
  else out[t] = val;
}
template <bool MH = false, bool DH = false>
__global__ void gatedAddK(float* __restrict__ x, const float* __restrict__ mod, const float* __restrict__ d, int A, int C, int which) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (MH || DH) {
    int c4 = C >> 2;
    size_t n4 = (size_t)A * c4;
    if (t >= n4) return;
    size_t a = (c4 == 32) ? (t >> 5) : (t / (size_t)c4);
    int c = (c4 == 32) ? (int)(t & 31) : (int)(t % (size_t)c4);
    auto ld4h = [](const half* p, size_t idx) -> float4 {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(p) + idx);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      return make_float4(f0.x, f0.y, f1.x, f1.y);
    };
    float4 xv = reinterpret_cast<const float4*>(x)[t];
    float4 dv = DH ? ld4h(reinterpret_cast<const half*>(d), t) : __ldg(reinterpret_cast<const float4*>(d) + t);
    float4 mv = MH ? ld4h(reinterpret_cast<const half*>(mod) + a * 6 * C + which * C, c)
                   : __ldg(reinterpret_cast<const float4*>(mod + a * 6 * C + which * C) + c);
    reinterpret_cast<float4*>(x)[t] = make_float4(xv.x + mv.x * dv.x, xv.y + mv.y * dv.y, xv.z + mv.z * dv.z, xv.w + mv.w * dv.w);
    return;
  }
  if ((C & 3) == 0 && (((uintptr_t)x | (uintptr_t)mod | (uintptr_t)d) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)A * c4;
    if (t >= n4) return;
    size_t a = (c4 == 32) ? (t >> 5) : (t / (size_t)c4);
    int c = (c4 == 32) ? (int)(t & 31) : (int)(t % (size_t)c4);
    float4 xv = reinterpret_cast<const float4*>(x)[t];
    float4 dv = __ldg(reinterpret_cast<const float4*>(d) + t);
    float4 mv = __ldg(reinterpret_cast<const float4*>(mod + a * 6 * C + which * C) + c);
    reinterpret_cast<float4*>(x)[t] = make_float4(xv.x + mv.x * dv.x, xv.y + mv.y * dv.y, xv.z + mv.z * dv.z, xv.w + mv.w * dv.w);
    return;
  }
  if (t >= (size_t)A * C) return;
  size_t a = t / C; int c = (int)(t % C);
  x[t] += mod[a * 6 * C + which * C + c] * d[t];
}

// The atom block's feed-forward GEMMs in one kernel (the H100 agent's atomFfn90K idea, on mma.sync; af3's fusedTransitionK
// without its ends): out = SwiGLU(xm W1) W2, f16 in and out, the 2 x hidden intermediate in registers 32 columns at a time
// and never in memory. 64 atoms a block on 4 warps; the weights stream through four stages (W1 as transitionW1Tiles lays
// it), three chunks in flight. rmsModulateK before it and the gated add after stay kernels of their own: with them inside
// (a warp walking its 16 rows) the block's serial loads made it 35 us a call against 13 - measured, 5CAJ's sampler
// 204 -> 217 ms.
// (NST 4 is 115.7 KB a block - an A100's SM holds it; NST 3, 91.1 KB, fits a card of ~100 KB an SM - an RTX PRO 6000,
// where it is level with the GEMMs and so off - and a card that fits neither keeps the GEMMs)
constexpr int AFFN_NC = 32;      // weight stages: NST - 1 chunks in flight (a block is bound by their latency, not by its MMAs)
template <int AFFN_NST>
__global__ void __launch_bounds__(128, 1)
atomFfnK(const half* __restrict__ xm, const half* __restrict__ W1t, const half* __restrict__ W2, half* __restrict__ out, int rows, int I) {
  constexpr int C = 128, WARPS = 4, NC = AFFN_NC, FT_ROWS = 64, NTH = 128, LDX = C + 8, KS = C / 16, NT = C / 8, NST = AFFN_NST;
  constexpr size_t STAGE = ftStage<C, NC, false>();
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;
  unsigned char* stages = smem + (size_t)FT_ROWS * LDX * 2;
  auto W1a = [&](int s) { return (half*)(stages + s * STAGE); };
  auto W1b = [&](int s) { return W1a(s) + C * NC; };
  auto W2s = [&](int s) { return W1b(s) + C * NC; };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int row0 = blockIdx.x * FT_ROWS, chunks = I / NC;
  constexpr int IT1 = (C * (NC / 8) + NTH - 1) / NTH, IT2 = (NC * (C / 8) + NTH - 1) / NTH;
  static_assert((C * (NC / 8)) % NTH == 0 && (NC * (C / 8)) % NTH == 0, "whole pieces a thread");
  const int k0_1 = (int)threadIdx.x / (NC / 8), c0_1 = ((int)threadIdx.x % (NC / 8)) * 8, sw1 = stageSw<NC>(k0_1, c0_1);
  const int k0_2 = (int)threadIdx.x / (C / 8), c0_2 = ((int)threadIdx.x % (C / 8)) * 8, sw2 = w2Sw<C>(k0_2, c0_2);
  auto issue = [&](int j, int st) {
    half *a = W1a(st) + sw1, *b = W1b(st) + sw1, *w2 = W2s(st) + sw2;
    const half* src1 = W1t + ((size_t)j * C + k0_1) * NC + c0_1;
    const half* src2 = W2 + (size_t)(j * NC + k0_2) * C + c0_2;
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int off = it * (NTH / (NC / 8)) * NC;
      cpAsync16(a + off, src1 + off, true); cpAsync16(b + off, src1 + off + (size_t)C * I, true);
    }
#pragma unroll
    for (int it = 0; it < IT2; ++it) { const int off = it * (NTH / (C / 8)) * C; cpAsync16(w2 + off, src2 + off, true); }
    cpCommit();
  };
#pragma unroll
  for (int j = 0; j < NST - 1; ++j) { if (j < chunks) issue(j, j); else cpCommit(); }
  // the rows (rmsModulateK's f16 output) by cp.async, a group of their own: 64 x 16 pieces of 16 bytes, 8 a thread
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int piece = it * NTH + (int)threadIdx.x, r = piece >> 4, c = (piece & 15) * 8, row = row0 + r;
    cpAsync16(Xs + r * LDX + c, xm + (size_t)(row < rows ? row : 0) * C + c, row < rows);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  float acc[NT][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl8 = (lane >> 4) * 8;
  for (int j = 0; j < chunks; ++j) {
    const int st = j % NST;
    // chunk j has landed (NST - 2 later groups may be in flight); past the barrier no warp reads chunk j - 1's stage
    cpWait<NST - 2>();
    __syncthreads();
    if (j + NST - 1 < chunks) issue(j + NST - 1, (j + NST - 1) % NST); else cpCommit();
    const half *a = W1a(st), *b = W1b(st), *w2 = W2s(st);
    float ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
    constexpr int N2 = NC / 16, STEPS1 = KS * N2;
    uint32_t fa[2][4], fb[2][4];
    ldsm4t(fa[0], a + stageSw<NC>(kl, cl8)); ldsm4t(fb[0], b + stageSw<NC>(kl, cl8));
#pragma unroll
    for (int s1 = 0; s1 < STEPS1; ++s1) {
      const int cur = s1 & 1, ks = s1 / N2, n2 = s1 % N2;
      if (s1 + 1 < STEPS1) {
        const int nks = (s1 + 1) / N2, nn2 = (s1 + 1) % N2;
        ldsm4t(fa[cur ^ 1], a + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl8)); ldsm4t(fb[cur ^ 1], b + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl8));
      }
      mma16816(ha[2 * n2], xa[ks], fa[cur][0], fa[cur][1]); mma16816(ha[2 * n2 + 1], xa[ks], fa[cur][2], fa[cur][3]);
      mma16816(hb[2 * n2], xa[ks], fb[cur][0], fb[cur][1]); mma16816(hb[2 * n2 + 1], xa[ks], fb[cur][2], fb[cur][3]);
    }
    auto gate = [&](int nt, int e) { const float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; };
#pragma unroll
    for (int t = 0; t < NC / 16; ++t) {
      uint32_t pa[4] = {pack2(gate(2 * t, 0), gate(2 * t, 1)), pack2(gate(2 * t, 2), gate(2 * t, 3)),
                        pack2(gate(2 * t + 1, 0), gate(2 * t + 1, 1)), pack2(gate(2 * t + 1, 2), gate(2 * t + 1, 3))};
      uint32_t vb[2][4];
      ldsm4t(vb[0], w2 + w2Sw<C>(t * 16 + kl, cl8));
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NT) ldsm4t(vb[cur ^ 1], w2 + w2Sw<C>(t * 16 + kl, (et + 2) * 8 + cl8));
        mma16816(acc[et], pa, vb[cur][0], vb[cur][1]); mma16816(acc[et + 1], pa, vb[cur][2], vb[cur][3]);
      }
    }
  }
  // the end, through the warp's own rows of Xs (fusedTransitionK's): 64 f32 columns at a time, a float4 a lane
  constexpr int RW = 16, LDY = C / 2 + 4, LPR = 2;
  float* Ys = reinterpret_cast<float*>(Xs + warp * RW * LDX);
  const int rl0 = lane / (C / 8), cl = (lane % (C / 8)) * 4;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = hh * (C / 2) + cl;
#pragma unroll
    for (int e8 = 0; e8 < NT / 2; ++e8) {
      const int et = hh * (NT / 2) + e8, c8 = e8 * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * LDY + c8) = make_float2(acc[et][0], acc[et][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c8) = make_float2(acc[et][2], acc[et][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < RW / LPR; ++i) {
      const int row = row0 + warp * RW + rl0 + i * LPR;
      if (row >= rows) continue;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + (rl0 + i * LPR) * LDY + cl);
      const __half2 h0 = __floats2half2_rn(a4.x, a4.y), h1 = __floats2half2_rn(a4.z, a4.w);
      *reinterpret_cast<uint2*>(out + (size_t)row * C + c) = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
    }
    if (hh == 0) __syncwarp();
  }
}
struct AtomCtx { int A, C, heads, hidden; const float* mask; const int* rank; const float* cosT; const float* sinT;
                 const int* valid; int nValid;                  // the valid atoms in order (rank -> atom)
                 const int* tokenStart; const int* tokenAtoms;  // each token's valid atoms (CSR)
               };

inline void swaBlock(const AtomCtx& a, float* x, const float* cond, const std::string& B, int halfWindow,
                     const float* preMod = nullptr, const float* preSilu = nullptr,
                     const float* prevMod = nullptr, bool fuseOut = false, bool zeroCtx = true, bool modHalf = false) {
  size_t A = a.A; int C = a.C;
  size_t acVec = (C & 3) == 0 ? A * (size_t)(C >> 2) : A * C;
  const float* mod = preMod;
  float* att = scratch<float>("atom.att", A * C);
  if (GEMM16) {
    const bool mH = modHalf && mod && C == 128;
    const bool dH = mH && (a.hidden & 7) == 0;
    if (!mod) {
      half* sch = scratch<half>("atom.siluh", A * C);
      siluK<half><<<blocks(acVec), 256, 0, STREAM>>>(cond, sch, A * C);
      float* modBuf = scratch<float>("atom.mod", A * 6 * C);
      gemmHPre(sch, Fh(B + "adaln"), modBuf, A, C, 6 * C);
      mod = modBuf;
    }
    half* xmh = scratch<half>("atom.xmh", A * C);
    if (dH)
      rmsModulateK<half, true, true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 0, 1,
                                                                                   prevMod ? att : nullptr, 5, prevMod);
    else if (mH)
      rmsModulateK<half, true, false><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 0, 1,
                                                                                    prevMod ? att : nullptr, 5, prevMod);
    else
      rmsModulateK<half><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 0, 1,
                                                                      prevMod ? att : nullptr, 5, prevMod);
    std::string wqkvg = concatColumns("f/" + B + "qkvg~", C, {{"f/" + B + "qkv", 3 * C, false},
                                                              {"f/" + B + "attnGate", C, false}});
    float* qkvg = scratch<float>("atom.qkv", A * 4 * C);
    half* ctxh = scratch<half>("atom.ctxh", A * C);
    int hw = std::min(halfWindow, (int)A);
    // qH: q | k | v | gate written f16 by the GEMM (4.4 MB a block at 4,256 atoms where the f32 rows were 8.7), read so by the
    // preparation and by the attention's gate
    // (the sampler 115.5 -> 113.1 ms at 256 residues, 149.0 -> 146.5 at 512, 217.5 -> 212.0 at 1,024)
    const bool qH = (ATOM_BF16 || FAST) && hw <= 64 && a.heads == 4 && C == 128 && bf16Kernels();
    if (qH) ltGemm(xmh, Wh(wqkvg), qkvg, true, A, C, 4 * C, nullptr, false, 0.f);
    else gemmHPre(xmh, Wh(wqkvg), qkvg, A, C, 4 * C);
    if ((ATOM_BF16 || FAST) && hw <= 64 && a.heads == 4 && C == 128) {
      uint16_t* qkv16 = scratch<uint16_t>("atom.qkv16", A * 3 * C);
      if (qH) {
        qkvPrepare128K<true, true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(qkvg, a.cosT, a.sinT, (int)A, 4 * C, qkv16);
        if (zeroCtx && a.nValid < (int)A) CK(cudaMemsetAsync(ctxh, 0, A * C * 2, STREAM));
        if (a.nValid)
          swaWindowMMAK<true, true><<<dim3((unsigned)((a.nValid + SWA_MMA_Q - 1) / SWA_MMA_Q), 4u), 32, 0, STREAM>>>(
              qkv16, reinterpret_cast<const float*>(reinterpret_cast<const half*>(qkvg) + 3 * C), a.valid, a.nValid, nullptr, ctxh, C, hw, 1.f / sqrtf(32.f), 4 * C);
      } else if (bf16Kernels()) {
        qkvPrepare128K<true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(qkvg, a.cosT, a.sinT, (int)A, 4 * C, qkv16);
        if (zeroCtx && a.nValid < (int)A) CK(cudaMemsetAsync(ctxh, 0, A * C * 2, STREAM));
        if (a.nValid)
          swaWindowMMAK<true><<<dim3((unsigned)((a.nValid + SWA_MMA_Q - 1) / SWA_MMA_Q), 4u), 32, 0, STREAM>>>(
              qkv16, qkvg + 3 * C, a.valid, a.nValid, nullptr, ctxh, C, hw, 1.f / sqrtf(32.f), 4 * C);
      } else {
        qkvPrepare128K<false><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(qkvg, a.cosT, a.sinT, (int)A, 4 * C, qkv16);
        if (zeroCtx && a.nValid < (int)A) CK(cudaMemsetAsync(ctxh, 0, A * C * 2, STREAM));
        if (a.nValid)
          swaWindowMMAK<false><<<dim3((unsigned)((a.nValid + SWA_MMA_Q - 1) / SWA_MMA_Q), 4u), 32, 0, STREAM>>>(
              qkv16, qkvg + 3 * C, a.valid, a.nValid, nullptr, ctxh, C, hw, 1.f / sqrtf(32.f), 4 * C);
      }
    } else {
      qkvPrepareK<<<blocks(A * a.heads * 32, 256), 256, 0, STREAM>>>(qkvg, a.cosT, a.sinT, (int)A, C, a.heads, ATOM_BF16, 4 * C);
      float* ctx = scratch<float>("atom.ctx", A * C);
      if (a.nValid)
        swaWindowK<<<dim3((unsigned)((a.nValid + SWA_Q - 1) / SWA_Q), (unsigned)a.heads), SWA_Q / 4 * 32, 0, STREAM>>>(
            qkvg, a.valid, a.nValid, ctx, C, hw, 1.f / sqrtf(32.f), 4 * C);
      gateLiveK<half><<<blocks(acVec), 256, 0, STREAM>>>(ctx, qkvg + 3 * C, a.mask, ctxh, A, C, 4 * C);
    }
#if defined(LF_EF2_ATOMFFN90)
    if (dH && !fuseOut && affn90::use(C, a.hidden, A)) {
      ltGemm(ctxh, Fh(B + "attnOut"), att, true, A, C, C, nullptr, false, 0.f);
      affn90::run(x, reinterpret_cast<const half*>(att), reinterpret_cast<const half*>(mod),
                  Fh(B + "ffnUp"), Fh(B + "ffnDown"), (int)A, a.hidden);
      return;
    }
#endif
    constexpr int affnBytes4 = 64 * (128 + 8) * 2 + 4 * (int)ftStage<128, AFFN_NC, false>(), affnBytes3 = affnBytes4 - (int)ftStage<128, AFFN_NC, false>();
    // (the three-stage form is OFF unless EF2_AFFN=1: on an RTX PRO 6000 the sampler is level with it to 512 residues -
    // 130.6 against 129.5 ms at 256, 148.9 / 149.5 at 384, 180.6 / 181.2 at 512 - and 1.5% ahead at 1,024. EF2_AFFN=0: neither)
    static const int affnEnv = getenv("EF2_AFFN") ? atoi(getenv("EF2_AFFN")) : -1;
    static const int affnNst = affnEnv == 0 ? 0 : fitsSmem(affnBytes4) ? 4 : affnEnv == 1 && fitsSmem(affnBytes3) ? 3 : 0;
    if (dH && a.hidden % AFFN_NC == 0 && affnNst) {
      // (out and d are one buffer where the next block takes the add: a block reads its rows' d before it writes them)
      ltGemm(ctxh, Fh(B + "attnOut"), att, true, A, C, C, nullptr, false, 0.f);
      const half* w1 = transitionW1Tiles<false>(Fh(B + "ffnUp"), C, a.hidden, AFFN_NC);
      static LF_TLS bool attr = false;
      if (!attr) { if (affnNst == 4) smemAttr(atomFfnK<4>, affnBytes4); else smemAttr(atomFfnK<3>, affnBytes3); attr = true; }
      rmsModulateK<half, true, true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 3, 4, att, 2);
      if (affnNst == 4) atomFfnK<4><<<(unsigned)((A + 63) / 64), 128, affnBytes4, STREAM>>>(xmh, w1, Fh(B + "ffnDown"), reinterpret_cast<half*>(att), (int)A, a.hidden);
      else atomFfnK<3><<<(unsigned)((A + 63) / 64), 128, affnBytes3, STREAM>>>(xmh, w1, Fh(B + "ffnDown"), reinterpret_cast<half*>(att), (int)A, a.hidden);
      if (!fuseOut) gatedAddK<true, true><<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5);
      return;
    }
    if (dH) {
      ltGemm(ctxh, Fh(B + "attnOut"), att, true, A, C, C, nullptr, false, 0.f);
      rmsModulateK<half, true, true><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 3, 4, att, 2);
    } else {
      gemmHPre(ctxh, Fh(B + "attnOut"), att, A, C, C);
      if (mH) rmsModulateK<half, true, false><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 3, 4, att, 2);
      else rmsModulateK<half><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xmh, (int)A, C, 3, 4, att, 2);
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
      if (!fuseOut) gatedAddK<true, true><<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5);
    } else {
      gemmHPre(gh, Fh(B + "ffnDown"), att, A, a.hidden, C);
      if (!fuseOut) {
        if (mH) gatedAddK<true, false><<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5);
        else gatedAddK<<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5);
      }
    }
    return;
  }
  if (!mod) {
    const float* sc = preSilu;
    if (!sc) {
      float* scBuf = scratch<float>("atom.silu", A * C);
      siluK<float><<<blocks(acVec), 256, 0, STREAM>>>(cond, scBuf, A * C);
      sc = scBuf;
    }
    float* modBuf = scratch<float>("atom.mod", A * 6 * C);
    gemm(sc, F(B + "adaln"), modBuf, A, C, 6 * C);
    mod = modBuf;
  }
  float* xm = scratch<float>("atom.xm", A * C);
  rmsModulateK<float><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xm, (int)A, C, 0, 1,
                                                                   prevMod ? att : nullptr, 5, prevMod);
  float* qkv = scratch<float>("atom.qkv", A * 3 * C);
  gemm(xm, F(B + "qkv"), qkv, A, C, 3 * C);
  qkvPrepareK<<<blocks(A * a.heads * 32, 256), 256, 0, STREAM>>>(qkv, a.cosT, a.sinT, (int)A, C, a.heads, ATOM_BF16);
  float* ctx = scratch<float>("atom.ctx", A * C);
  if (a.nValid)
    swaWindowK<<<dim3((unsigned)((a.nValid + SWA_Q - 1) / SWA_Q), (unsigned)a.heads), SWA_Q / 4 * 32, 0, STREAM>>>(
        qkv, a.valid, a.nValid, ctx, C, std::min(halfWindow, (int)A), 1.f / sqrtf(32.f));
  float* gate = scratch<float>("atom.gate", A * C);
  gemm(xm, F(B + "attnGate"), gate, A, C, C);
  gateLiveK<float><<<blocks(acVec), 256, 0, STREAM>>>(ctx, gate, a.mask, ctx, A, C);
  gemm(ctx, F(B + "attnOut"), att, A, C, C);
  rmsModulateK<float><<<(unsigned)((A + 7) / 8), 256, 0, STREAM>>>(x, mod, xm, (int)A, C, 3, 4, att, 2);
  float* h = scratch<float>("atom.h", A * 2 * a.hidden); float* g = scratch<float>("atom.g", A * a.hidden);
  gemm(xm, F(B + "ffnUp"), h, A, C, 2 * a.hidden);
  swigluK<float><<<blocks((a.hidden & 3) == 0 ? A * (size_t)(a.hidden >> 2) : A * a.hidden), 256, 0, STREAM>>>(h, g, A, a.hidden);
  gemm(g, F(B + "ffnDown"), att, A, a.hidden, C);
  if (!fuseOut) gatedAddK<<<blocks(acVec), 256, 0, STREAM>>>(x, mod, att, (int)A, C, 5);
}
inline void swaStack(const AtomCtx& a, float* x, const float* cond, const std::string& prefix, int blocksN, int halfWindow,
                     const float* preModStack = nullptr, bool modHalf = false) {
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
  for (int b = 0; b < blocksN; ++b) {
    const float* curMod = modAt(b);
    const float* prevMod = (canFuse && !useAffn90 && b > 0) ? modAt(b - 1) : nullptr;
    swaBlock(a, x, cond, prefix + "/blocks/" + std::to_string(b) + "/", halfWindow,
             curMod, sc, prevMod, canFuse && !useAffn90 && (b + 1 < blocksN), b == 0, modHalf);
  }
}

__global__ void reluK(float* __restrict__ x, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)x & 15) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 xv = reinterpret_cast<const float4*>(x)[t];
      reinterpret_cast<float4*>(x)[t] = make_float4(fmaxf(xv.x, 0.f), fmaxf(xv.y, 0.f), fmaxf(xv.z, 0.f), fmaxf(xv.w, 0.f));
    }
    return;
  }
  if (t < n) x[t] = fmaxf(x[t], 0.f);
}
// mean over each token's atoms, weighted by the mask, into s_inputs' first C columns (row stride ld)
__global__ void scatterMeanK(const float* __restrict__ v, const int* __restrict__ tokenStart,
                             const int* __restrict__ tokenAtoms, const float* __restrict__ mask,
                             float* __restrict__ out, int T, int C, int ld,
                             bool relu = false, const float* __restrict__ add = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // one thread per (token, channel)
  if (t >= (size_t)T * C) return;
  int token = (int)(t / C), c = (int)(t % C);
  float s = 0, w = 0;
  int k0 = __ldg(tokenStart + token), k1 = __ldg(tokenStart + token + 1);
  for (int k = k0; k < k1; ++k) {
    int a = __ldg(tokenAtoms + k);
    float m = __ldg(mask + a);
    float val = __ldg(v + (size_t)a * C + c);
    if (relu) val = fmaxf(val, 0.f);
    s += val * m; w += m;
  }
  float res = s / fmaxf(w, 1e-9f);
  if (add) res += __ldg(add + (size_t)token * C + c);
  out[(size_t)token * ld + c] = res;
}
__global__ void tailInputsK(const float* aatype, const float* profile, const float* delMean, float* out, int T, int C,
                            int K, int ld) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * (2 * K + 1)) return;
  int token = (int)(t / (2 * K + 1)), f = (int)(t % (2 * K + 1));
  float v = f < K ? aatype[token * K + f] : !profile ? 0.f : f < 2 * K ? profile[token * K + f - K] : delMean[token];
  out[(size_t)token * ld + C + f] = v;
}

// the atom side of an input, built once: features -> c0, the rope table, ranks
struct Atoms { AtomCtx ctx; float* c0; };
inline Atoms prepareAtoms(int A, const std::string& prefix) {
  Atoms at{};
  int C = (int)M.meta("meta/atomChannels");
  at.ctx.A = A; at.ctx.C = C; at.ctx.heads = (int)M.meta("meta/atomHeads");
  at.ctx.hidden = (int)dimOf("f/" + prefix + "/blocks/0/ffnDown", 0);
  at.ctx.mask = W("atom_mask");
  int* rank = dallocT<int>(A); rankK<<<1, 256, 0, STREAM>>>(at.ctx.mask, rank, A); at.ctx.rank = rank;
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

inline void freeAtoms(Atoms& at) {
  CK(cudaStreamSynchronize(STREAM));
  for (const void* p : {(const void*)at.c0, (const void*)at.ctx.rank, (const void*)at.ctx.cosT, (const void*)at.ctx.sinT,
                        (const void*)at.ctx.valid, (const void*)at.ctx.tokenStart, (const void*)at.ctx.tokenAtoms})
    CK(cudaFree((void*)p));
  at = Atoms{};
}
// the inputs embedder: s_inputs [T, 451] = [pool(relu(stack(c0) @ toToken)) | aatype | profile | deletion mean]
// halfWindow 64 is biohub's esm package - the vendor's code, which windows every atom stack (flash-attn
// window_size=(64, 64) on CUDA, the rank mask on the CPU). Dense is the page's reading, from Synthyra's
// fastplms, which never windows this stage (docs/EF2FAST.md); --inputs-window=0 is that arm. Measured
// natively against the crystals, neither reading wins everywhere: 6MRR 0.92 A windowed against 1.59
// dense (five seeds), 1QYS 0.89 against 0.94, 5CAJ 2.10 against 1.86 (three)
inline int INPUTS_HALF_WINDOW = 64;
inline void inputsEmbedder(int T, int A, float* sInputs, int sWidth, bool check = false) {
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
