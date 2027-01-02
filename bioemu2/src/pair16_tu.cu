// Standalone TU for BioEmu-2 BF16 pair trunk bridge kernels and Hopper triOutIn16.
// Default-OFF (LF_BE2_PAIR16=0); skipped by dev/optin_units.py and empty when disabled.
#include "pair16.h"
#if LF_BE2_PAIR16
#ifndef LF_TRANS256_HACC
#define LF_TRANS256_HACC 0
#endif
#define LF_OI16_SHARED 1  // Original FP16 interface and defaults.
#include "../../ef2/src/trioutin16_tu.cu"
#if LF_BE2_PAIR16_ENV
#include <cstdlib>
#endif

namespace be2_pair16 {

namespace {

constexpr unsigned MAX_GRID_1D = 65535u * 16u;

inline unsigned grid1d(size_t n) {
  if (!n) return 0u;
  const size_t b = (n + 255u) / 256u;
  return (unsigned)(b > MAX_GRID_1D ? MAX_GRID_1D : b);
}

inline unsigned gridRows8(size_t rows) {
  if (!rows) return 0u;
  const size_t b = (rows + 7u) / 8u;
  return (unsigned)(b > MAX_GRID_1D ? MAX_GRID_1D : b);
}

__global__ void toBf16K(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  if ((n & 3u) == 0u && ((uintptr_t)in & 15u) == 0u && ((uintptr_t)out & 7u) == 0u) {
    const size_t n4 = n >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    uint2* out4 = reinterpret_cast<uint2*>(out);
    for (size_t i = tid; i < n4; i += stride) {
      const float4 v = __ldg(in4 + i);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      out4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                           *reinterpret_cast<const uint32_t*>(&b1));
    }
    return;
  }
  for (size_t i = tid; i < n; i += stride) out[i] = __float2bfloat16_rn(in[i]);
}

__global__ void fromBf16K(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  if ((n & 3u) == 0u && ((uintptr_t)in & 7u) == 0u && ((uintptr_t)out & 15u) == 0u) {
    const size_t n4 = n >> 2;
    const uint2* in4 = reinterpret_cast<const uint2*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (size_t i = tid; i < n4; i += stride) {
      const uint2 u = __ldg(in4 + i);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      out4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return;
  }
  for (size_t i = tid; i < n; i += stride) out[i] = __bfloat162float(in[i]);
}

__global__ void addToBf16K(const float* __restrict__ a, const float* __restrict__ b,
                           __nv_bfloat16* __restrict__ out, size_t n) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  if ((n & 3u) == 0u && (((uintptr_t)a | (uintptr_t)b) & 15u) == 0u && ((uintptr_t)out & 7u) == 0u) {
    const size_t n4 = n >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    uint2* out4 = reinterpret_cast<uint2*>(out);
    for (size_t i = tid; i < n4; i += stride) {
      const float4 av = __ldg(a4 + i);
      const float4 bv = __ldg(b4 + i);
      const __nv_bfloat162 h0 = __floats2bfloat162_rn(av.x + bv.x, av.y + bv.y);
      const __nv_bfloat162 h1 = __floats2bfloat162_rn(av.z + bv.z, av.w + bv.w);
      out4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                           *reinterpret_cast<const uint32_t*>(&h1));
    }
    return;
  }
  for (size_t i = tid; i < n; i += stride) out[i] = __float2bfloat16_rn(a[i] + b[i]);
}

__global__ void addBiasIntoBf16K(__nv_bfloat16* __restrict__ z16, const float* __restrict__ add,
                                 const float* __restrict__ bias, size_t rows, int C) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  if (C == C_PAIR && ((uintptr_t)z16 & 7u) == 0u && (((uintptr_t)add | (uintptr_t)bias) & 15u) == 0u) {
    const size_t n4 = rows * 64u;
    uint2* z4 = reinterpret_cast<uint2*>(z16);
    const float4* a4 = reinterpret_cast<const float4*>(add);
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    for (size_t i = tid; i < n4; i += stride) {
      const uint2 zu = z4[i];
      const float4 av = __ldg(a4 + i);
      const float4 bv = __ldg(b4 + (i & 63u));
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zu.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zu.y));
      const __nv_bfloat162 h0 = __floats2bfloat162_rn(f0.x + av.x + bv.x, f0.y + av.y + bv.y);
      const __nv_bfloat162 h1 = __floats2bfloat162_rn(f1.x + av.z + bv.z, f1.y + av.w + bv.w);
      z4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1));
    }
    return;
  }
  const size_t total = rows * (size_t)C;
  for (size_t i = tid; i < total; i += stride) {
    const int c = (int)(i % (size_t)C);
    z16[i] = __float2bfloat16_rn(__bfloat162float(z16[i]) + add[i] + bias[c]);
  }
}

__global__ void __launch_bounds__(256, 4)
lnBf16ToHalfK(const __nv_bfloat16* __restrict__ x, half* __restrict__ y, size_t rows,
              const float* __restrict__ scale, const float* __restrict__ offset) {
  constexpr int C = C_PAIR;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const size_t step = (size_t)gridDim.x * 8u;
  for (size_t row = (size_t)blockIdx.x * 8u + (size_t)warp; row < rows; row += step) {
    const __nv_bfloat16* xr = x + row * C;
    float xv[8];
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float v = __bfloat162float(__ldg(xr + k * 32 + lane));
      xv[k] = v;
      s += v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.f / 256.f);
    float var = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float d = xv[k] - mean;
      var += d * d;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    const float inv = rsqrtf(var * (1.f / 256.f) + 1e-5f);
    half* yr = y + row * C;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c = k * 32 + lane;
      float n = (xv[k] - mean) * inv;
      if (scale) n *= __ldg(scale + c);
      if (offset) n += __ldg(offset + c);
      yr[c] = __float2half_rn(n);
    }
  }
}

__global__ void __launch_bounds__(256, 4)
pwaNormProjBf16K(const __nv_bfloat16* __restrict__ z, const float* __restrict__ scale,
                 const float* __restrict__ bias, const float* __restrict__ projW,
                 float* __restrict__ b, size_t Pn) {
  constexpr int C = C_PAIR, H = 8;
  __shared__ float sScale[C];
  __shared__ float sBias[C];
  __shared__ float sW[H][C];
  const int tx = threadIdx.x;
  sScale[tx] = __ldg(scale + tx);
  sBias[tx] = __ldg(bias + tx);
  #pragma unroll
  for (int h = 0; h < H; ++h) sW[h][tx] = __ldg(projW + h * C + tx);
  __syncthreads();
  const int lane = tx & 31;
  const int warp = tx >> 5;
  const size_t step = (size_t)gridDim.x * 8u;
  for (size_t row = (size_t)blockIdx.x * 8u + (size_t)warp; row < Pn; row += step) {
    const __nv_bfloat16* zr = z + row * C;
    float xv[8];
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float v = __bfloat162float(__ldg(zr + k * 32 + lane));
      xv[k] = v;
      sum += v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float mean = sum * (1.f / 256.f);
    float var = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float d = xv[k] - mean;
      var += d * d;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
    const float inv = rsqrtf(var * (1.f / 256.f) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c = k * 32 + lane;
      xv[k] = (xv[k] - mean) * inv * sScale[c] + sBias[c];
    }
    float dot[H];
    #pragma unroll
    for (int h = 0; h < H; ++h) {
      float acc = 0.f;
      #pragma unroll
      for (int k = 0; k < 8; ++k) acc += xv[k] * sW[h][k * 32 + lane];
      dot[h] = acc;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      #pragma unroll
      for (int h = 0; h < H; ++h) dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], o);
    }
    if (lane < H) b[row * H + lane] = dot[lane];
  }
}

__global__ void transposeColsFloatK(const float* __restrict__ src, float* __restrict__ dst,
                                    int out, int in) {
  const size_t total = (size_t)out * (size_t)in;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += stride) {
    const int k = (int)(t / (size_t)out);
    const int o = (int)(t % (size_t)out);
    dst[t] = src[(size_t)o * (size_t)in + (size_t)k];
  }
}

}  // namespace

void toBf16(const float* in, __nv_bfloat16* out, size_t n, cudaStream_t stream) {
  if (!n) return;
  const bool vec4 = (n & 3u) == 0u && ((uintptr_t)in & 15u) == 0u && ((uintptr_t)out & 7u) == 0u;
  toBf16K<<<grid1d(vec4 ? (n >> 2) : n), 256, 0, stream>>>(in, out, n);
}

void fromBf16(const __nv_bfloat16* in, float* out, size_t n, cudaStream_t stream) {
  if (!n) return;
  const bool vec4 = (n & 3u) == 0u && ((uintptr_t)in & 7u) == 0u && ((uintptr_t)out & 15u) == 0u;
  fromBf16K<<<grid1d(vec4 ? (n >> 2) : n), 256, 0, stream>>>(in, out, n);
}

void addToBf16(const float* a, const float* b, __nv_bfloat16* out, size_t n, cudaStream_t stream) {
  if (!n) return;
  const bool vec4 = (n & 3u) == 0u && (((uintptr_t)a | (uintptr_t)b) & 15u) == 0u && ((uintptr_t)out & 7u) == 0u;
  addToBf16K<<<grid1d(vec4 ? (n >> 2) : n), 256, 0, stream>>>(a, b, out, n);
}

void addBiasIntoBf16(__nv_bfloat16* z16, const float* add, const float* bias, size_t rows, int C, cudaStream_t stream) {
  if (!rows || C <= 0) return;
  const bool vec4 = (C == C_PAIR) && ((uintptr_t)z16 & 7u) == 0u && (((uintptr_t)add | (uintptr_t)bias) & 15u) == 0u;
  const size_t work = vec4 ? rows * 64u : rows * (size_t)C;
  addBiasIntoBf16K<<<grid1d(work), 256, 0, stream>>>(z16, add, bias, rows, C);
}

void lnBf16ToHalf(const __nv_bfloat16* x, half* y, size_t rows, const float* scale, const float* offset, cudaStream_t stream) {
  if (!rows) return;
  lnBf16ToHalfK<<<gridRows8(rows), 256, 0, stream>>>(x, y, rows, scale, offset);
}

void pwaNormProjBf16(const __nv_bfloat16* z16, const float* scale, const float* bias,
                     const float* projW, float* b, size_t Pn, cudaStream_t stream) {
  if (!Pn) return;
  pwaNormProjBf16K<<<gridRows8(Pn), 256, 0, stream>>>(z16, scale, bias, projW, b, Pn);
}

void transposeColsFloat(const float* src, float* dst, int out, int in, cudaStream_t stream) {
  const size_t total = (size_t)out * (size_t)in;
  if (!total) return;
  transposeColsFloatK<<<grid1d(total), 256, 0, stream>>>(src, dst, out, in);
}

bool hasOutIn16Support() {
#if LF_EF2_OUTIN16
  return true;
#else
  return false;
#endif
}

bool launchTriOutIn16(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                      const half* wOut, const half* wIn,
                      const float* gi, const float* bi, const float* go, const float* bo,
                      const float* gin, const float* bin,
                      int L, int Lp, int sms, cudaStream_t stream) {
#if LF_EF2_OUTIN16
  tri90::tu_triOutIn16Launch(prod, pair, ab, wOut, wIn, gi, bi, go, bo, gin, bin, L, Lp, sms, stream, 0);
  return true;
#else
  (void)prod; (void)pair; (void)ab; (void)wOut; (void)wIn;
  (void)gi; (void)bi; (void)go; (void)bo; (void)gin; (void)bin;
  (void)L; (void)Lp; (void)sms; (void)stream;
  return false;
#endif
}

#if LF_BE2_PAIR16_ENV
bool envEnabled() {
  static const bool on = envToggleActive(std::getenv("BE2_PAIR16"));
  return on;
}

int envOutIn16MinT() {
  static const int minT = [] {
    bool ok = true;
    return parseEnvOutIn16MinT(std::getenv("BE2_PAIR16_OUTIN16_MINL"), OUTIN16_MIN_T, ok);
  }();
  return minT;
}

bool envTraceEnabled() {
  static const bool on = envTraceActive(std::getenv("BE2_PAIR16_TRACE"));
  return on;
}
#endif

}  // namespace be2_pair16
#endif
