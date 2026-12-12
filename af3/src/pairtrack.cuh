// The pair track - triangle multiplication, grid ("triangle") attention, transition -
// shared by the pairformer, the MSA stack and the template stack. Transcribed from
// cpu/af3/trunk/pairformer.js; generic in channels, heads and head width.
#pragma once
#include "common.cuh"
#include "multigpu.cuh"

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
layerNormK(const TI* __restrict__ in, TO* __restrict__ out, size_t rows, int C, const float* __restrict__ scale,
           const float* __restrict__ offset) {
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
    float mean = s / C_CONST, inv = rsqrtf(ss / C_CONST - mean * mean + 1e-5f);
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
  float mean = s / C, inv = rsqrtf(ss / C - mean * mean + 1e-5f);
  for (int c = lane; c < C; c += 32)
    y[c] = fromF<TO>((toF(x[c]) - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
}
template <class TI, class TO>
inline void launchLayerNorm(const TI* in, TO* out, size_t rows, int C, const float* scale, const float* offset) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  switch (C) {
    case 64: layerNormK<TI, TO, 64><<<nb, 256, 0, STREAM>>>(in, out, rows, 64, scale, offset); return;
    case 128: layerNormK<TI, TO, 128><<<nb, 256, 0, STREAM>>>(in, out, rows, 128, scale, offset); return;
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
               const float* __restrict__ scale1, const float* __restrict__ offset1) {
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
    float mean = s / C_CONST, inv = rsqrtf(ss / C_CONST - mean * mean + 1e-5f);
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
  float mean = s / C, inv = rsqrtf(ss / C - mean * mean + 1e-5f);
  for (int c = lane; c < C; c += 32) {
    float nrm = (toF(x[c]) - mean) * inv;
    y0[c] = fromF<TO>(nrm * __ldg(scale0 + c) + __ldg(offset0 + c));
    y1[c] = fromF<TO>(nrm * __ldg(scale1 + c) + __ldg(offset1 + c));
  }
}
template <class TI, class TO>
void layerNormDual2(const TI* in, TO* out0, TO* out1, size_t rows, int C,
                    const std::string& scale0, const std::string& offset0,
                    const std::string& scale1, const std::string& offset1) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  const float *s0 = W(scale0), *o0 = W(offset0), *s1 = W(scale1), *o1 = W(offset1);
  if (C == 64) layerNormDualK<TI, TO, 64><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 64, s0, o0, s1, o1);
  else if (C == 128) layerNormDualK<TI, TO, 128><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 128, s0, o0, s1, o1);
  else if (C == 384) layerNormDualK<TI, TO, 384><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 384, s0, o0, s1, o1);
  else layerNormDualK<TI, TO, 0><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, C, s0, o0, s1, o1);
}
// gated = swish(a) * b (* u with `up`: boltz2's conditioned transition up-gate), a row of wide
// being [a | b] or [a | b | u], each I wide
// (E8: the 1,536-wide f16 form's e4m3 output - a template parameter: as a runtime test of `e8` it is paid by every launch)
template <class T, bool UP = false, int I_CONST = 0, bool E8 = false>
__global__ void __launch_bounds__(I_CONST == 512 ? 64 : (I_CONST == 256 || I_CONST == 1024) ? 128 : I_CONST == 1536 ? 192 : I_CONST == 3072 ? 384 : 256,
                                  (I_CONST == 256 || I_CONST == 512 || I_CONST == 1024) ? 16 : I_CONST == 1536 ? 10 : I_CONST == 3072 ? 5 : 8)
swigluK(const T* __restrict__ wide, T* __restrict__ gated, size_t rows, int I, int shift = 0, float e8 = 0.f) {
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
inline std::string upGatedTransition1(const std::string& B, int C, int I, bool& up) {
  up = hasW(B + ".ffwAToB");
  if (!up) return B + ".ffwTransition1";
  return concatColumns(B + ".ffwTransition1|aToB~", C, {{B + ".ffwTransition1", 2 * I, false}, {B + ".ffwAToB", I, false}});
}

// ---------------------------------------------------------------- fused weights
// The triangle's projection and gate as one (C, 4C) matrix: [projection (2C) | gate (2C)].
// (H: the hidden width, the projection's 2H columns over two; C everywhere but Protenix v1's template stack, below)
inline std::string projectionGate(const std::string& pre, int C, int H) {
  return concatColumns(pre + ".projectionGate~", C, {{pre + ".projection", 2 * H, false}, {pre + ".gate", 2 * H, false}});
}
// q, k, v and the gate as one (C, 4W) matrix. The grid attention stores q, k and the gate
// (out, in) and v (in, out); `transposedQkg` says whether that holds.
inline std::string qkvgWeight(const std::string& pre, int C, int Wd, bool transposedQkg) {
  return concatColumns(pre + ".qkvg~", C, {{pre + ".qProjection", Wd, transposedQkg}, {pre + ".kProjection", Wd, transposedQkg},
                                          {pre + ".vProjection", Wd, false}, {pre + ".gatingQuery", Wd, transposedQkg}});
}

// ---------------------------------------------------------------- triangle multiplication
// a, b from [rows][4C] = [projection | gate], the INTERLEAVED split (channel ch's halves
// are 2ch and 2ch+1), masked, written channel-major (c, pairs) through shared memory.
template <class T>
__global__ void __launch_bounds__(256, 6)
triGateK(const T* __restrict__ pg, const float* __restrict__ mask, T* __restrict__ a, T* __restrict__ b, size_t r0, size_t rows, int C,
         size_t pairs, int n, int np) {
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
// center_norm over the channels of a (c, pairs) array -> row-major, 32 pairs a block.
template <class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST <= 64 && C_CONST > 0 ? 6 : C_CONST <= 256 && C_CONST > 0 ? 4 : C_CONST == 384 || C_CONST == 320 ? 3 : 2)
centerNormK(const float* __restrict__ prod, TO* __restrict__ out, size_t r0, size_t rows, int C, size_t pairs,
            const float* __restrict__ scale, const float* __restrict__ offset, int n, int np) {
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
    float m = a / CC; mean[tx] = m; inv[tx] = rsqrtf(b / CC - m * m + 1e-5f);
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
                                  const float* scale, const float* offset, int n, int np) {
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
    float m = a / C; mean[tx] = m; inv[tx] = rsqrtf(b / C - m * m + 1e-5f);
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

inline LF_TLS bool TIGHT_STACK = false;          // the template stack on a trunk short of room (triangle, templateEmbedding)
constexpr size_t CHUNK = (size_t)64 << 20;   // elements in a chunk tensor
constexpr size_t NEVER_WHOLE = ~(size_t)0;     // (transition's rowsMost: always in chunks)
#include "fusedtriangle.cuh"
#include "fused256.cuh"
template <class T, class PT = float>
__global__ void __launch_bounds__(256, 6)
gatedAddK(float* pair, const T* proj, const T* gate, size_t n) {
  if constexpr (std::is_same_v<T, half> && std::is_same_v<PT, __nv_bfloat16>) {
    if ((n & 7) == 0) {
      size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= (n >> 3)) return;
      uint4 p = reinterpret_cast<uint4*>(pair)[i], pr = reinterpret_cast<const uint4*>(proj)[i],
            gt = reinterpret_cast<const uint4*>(gate)[i];
      __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
      const half2* pr2 = reinterpret_cast<const half2*>(&pr);
      const half2* gt2 = reinterpret_cast<const half2*>(&gt);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = __bfloat1622float2(pp[k]), a = __half22float2(pr2[k]), g = __half22float2(gt2[k]);
        pp[k] = __floats2bfloat162_rn(x.x + a.x * sigm(g.x), x.y + a.y * sigm(g.y));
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
// ---- the pair's rows in either element type (PAIR16): a row's address, a LayerNorm of rows, a product added in
inline float* pairRow(float* pair, size_t row, int C) {
  return PAIR16 ? reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(pair) + row * C) : pair + row * C;
}
inline const float* pairRow(const float* pair, size_t row, int C) { return pairRow(const_cast<float*>(pair), row, C); }
// pair16[r] += h[r] for rows of C halves (the bf16 pair's row-direction grid output, after its f16 GEMM)
__global__ void __launch_bounds__(256, 6)
addHalfToBf16K(__nv_bfloat16* pair, const half* h, size_t n8) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  uint4 p = reinterpret_cast<uint4*>(pair)[i], a = reinterpret_cast<const uint4*>(h)[i];
  __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p); const half2* aa = reinterpret_cast<const half2*>(&a);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 x = __bfloat1622float2(pp[k]), y = __half22float2(aa[k]);
    pp[k] = __floats2bfloat162_rn(x.x + y.x, x.y + y.y);
  }
  reinterpret_cast<uint4*>(pair)[i] = p;
}
inline void rowOut16(const half* gathered, float* pair, size_t rows, int Wd, int C, const std::string& w, const char* via) {
  // (in chunks: a whole pass's product would be a pair-sized f16 tensor, the bytes the bf16 pair saves)
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / C));
  half* o = scratch<half>(via, per * C);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0);
    linear<half, half>(gathered + r0 * Wd, o, r, Wd, C, w);
    addHalfToBf16K<<<blocks(r * C / 8), 256, 0, STREAM>>>(reinterpret_cast<__nv_bfloat16*>(pair) + r0 * C, o, r * C / 8);
  }
}
// LN of pair rows [r0, r0 + rows) into out (the pair f32 or, under PAIR16, bf16)
template <class TO>
inline void lnPairRows(const float* pair, size_t r0, TO* out, size_t rows, int C, const std::string& scale,
                       const std::string& offset) {
  WITH_PAIR_T(launchLayerNorm<PT, TO>(
    reinterpret_cast<const PT*>(pair) + r0 * C, out, rows, C, W(scale), W(offset)));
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
// (the output kernel as triangleOutRun launches it: the bf16 tile at 16-column stages, either product type)
inline size_t wideTriOutSmemReal(int C) {
  auto at = [](auto width) {
    constexpr int CC = decltype(width)::value;
    return std::max(triangleOutSmem<CC, 4, __nv_bfloat16, 16, __nv_bfloat16>(), triangleOutSmem<CC, 4, __nv_bfloat16, 16, float>());
  };
  switch (C) {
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
template <class F> void wideWidth(int C, F f) {
  switch (C) {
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
template <int CC, int WI, class TA, class PT = float> constexpr auto triIn256For() {
  if constexpr (WI == TRIIN_ROUNDED) return triIn256K<CC, WI, TA, TRIIN_XROUNDS, false, PT>;
  else if constexpr (WI == TRIIN_TWO_TILES) return triIn256K<CC, 4, TA, 1, false, PT, 2>;
  else return triIn256K<CC, WI, TA, 1, false, PT>;
}
inline bool bf16Tensor() {         // bf16 MMA: Ampere on (a T4's contraction stays f16 into f32)
  static LF_TLS int major = ccMajor();
  return major >= 8;
}

#include "tricontract.cuh"
#include "triingemm.cuh"
#include "fp8host.cuh"
#include "tin90.cuh"       // (Hopper: the triangle input kernel on wgmma)
// ...and, for the family's 256-channel models (Protenix-2, Chai-1, IntelliFold-2, OpenDDE, Mol-1), ESMFold2's: its trunk is this
// pairformer at 256 channels, the weights under the same names. Its headers find their weights through these, and its pool
// (ESMFold2's own build has both already - ef2/src/ops.cuh, included ahead of this file there - and never takes this file's branch)
#ifndef LF_EF2_BUILD
#define TRI90_F(n) W(n)
#define TRI90_FH(n) Wh(n)
template <class T> T* wpool(size_t n) {
  static LF_TLS char* chunk = nullptr; static LF_TLS size_t used = 0, have = 0;
  const size_t bytes = (n * sizeof(T) + 255) / 256 * 256;
  if (used + bytes > have) { have = std::max<size_t>(bytes, (size_t)16 << 20); CK(cudaMalloc(&chunk, have)); used = 0; }
  T* p = (T*)(chunk + used); used += bytes; return p;
}
#endif
#include "../../ef2/src/pair90.cuh"
#include "gin256.cuh"      // (Hopper: the grid attention's input projection at 256 channels)
inline uint8_t* tri90_wpool8(size_t n) { return wpool<uint8_t>(n); }
// ...and, for the family's 256-channel models (Protenix-2, Chai-1) on an Ampere card, ESMFold2's INT8 kernels: its trunk is this
// pairformer at 256 channels under the same weight names (the idea the GH200 branch's 367ba66 had for its Hopper kernels)
#include "../../ef2/src/trii8.cuh"
#include "../../ef2/src/transi8.cuh"
#include "gridi8.cuh"          // (the pair attention's input projection in the same form)
// ...and on an FP8 card (fp8Tensor: an RTX PRO 6000) ESMFold2's e4m3 triangle input kernel (ef2/src/fp8tri.cu, a unit of its own
// that build.sh links into cf-af3): f8t::triIn8K256, the rows and the weight tiles e4m3, a, b and the gate written e4m3
#include "../../ef2/src/fp8tri.h"
namespace f8t256 {
struct W { const __nv_fp8_e4m3* wt = nullptr; float inv = 1.f; };
// the e4m3 tiles of a triangle's f16 tiles (triInTiles' at 16 columns), at a power-of-two scale that fills e4m3's range - once a
// weight by name, forgotten with the derived weights (as ef2/src/fp8tri.cuh's tiles8)
inline const W& tiles(const std::string& key, const half* wt16, int C) {
  static LF_TLS std::map<std::string, W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync((void*)v.wt, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  const size_t n = (size_t)5 * C * C;
  unsigned* dm = scratch<unsigned>("f8t256.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  f8t::launchAbsMaxHalf(wt16, n, dm, STREAM);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= 448.f) ++k; while (mx * ldexpf(1.f, k) > 448.f) --k; }
  W r; r.inv = ldexpf(1.f, -k);
  __nv_fp8_e4m3* o; CK(cudaMalloc(&o, n));
  f8t::launchTriTiles8(wt16, o, C, ldexpf(1.f, k), STREAM);
  r.wt = o;
  return made.emplace(key, r).first->second;
}
inline bool applies(int C) {
  static const bool on = fp8Tensor() && !(getenv("AF3_TRI8_256") && !atoi(getenv("AF3_TRI8_256"))) && fitsSmem(f8t::triIn8Smem256((int)f8t::TILES4));
  return on && C == 256;
}
}  // namespace f8t256
// ...and ESMFold2's e4m3 transition (ef2/src/transf8.cuh's widening, the gated rows e4m3, cuBLASLt's FP8 GEMM into the pair - as
// ef2/src/trunk.cuh runs it on such a card), the two weights packed e4m3 on the device at a per-tensor scale
#include "../../ef2/src/transf8.cuh"
namespace tf8a {
using F8 = __nv_fp8_e4m3;
// W1 [C][2I] f16 (the gate half, then the other) -> tf8's chunks [I / NC][2][NC][C] e4m3, scaled by s
__global__ void packW1K(const half* __restrict__ w1h, F8* __restrict__ q, int I, float s) {
  const int col = blockIdx.x, k = threadIdx.x, h = col / I, j = (col % I) / tf8::NC, n = (col % I) % tf8::NC;
  q[(((size_t)j * 2 + h) * tf8::NC + n) * tf8::C + k] = F8(__half2float(w1h[(size_t)k * 2 * I + col]) * s);
}
// W2 [I][C] f16 -> [C][I] e4m3 (the TN layout an FP8 GEMM takes), scaled by s
__global__ void packW2K(const half* __restrict__ w2h, F8* __restrict__ t, int I, float s) {
  const int i = blockIdx.x, c = threadIdx.x;
  t[(size_t)c * I + i] = F8(__half2float(w2h[(size_t)i * tf8::C + c]) * s);
}
struct W { const F8* w1 = nullptr; const F8* w2 = nullptr; float inv1 = 1.f, inv2 = 1.f; };
inline const W& weights(const std::string& key, const half* w1h, const half* w2h, int I) {
  static LF_TLS std::map<std::string, W> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) { CK(cudaFreeAsync((void*)v.w1, STREAM)); CK(cudaFreeAsync((void*)v.w2, STREAM)); } made.clear(); }); hooked = true; }
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  constexpr int C = tf8::C;
  unsigned* dm = scratch<unsigned>("tf8a.absmax", 2);
  CK(cudaMemsetAsync(dm, 0, 8, STREAM));
  f8t::launchAbsMaxHalf(w1h, (size_t)C * 2 * I, dm, STREAM);
  f8t::launchAbsMaxHalf(w2h, (size_t)I * C, dm + 1, STREAM);
  unsigned hm[2] = {0, 0};
  CK(cudaMemcpyAsync(hm, dm, 8, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float m1, m2; memcpy(&m1, &hm[0], 4); memcpy(&m2, &hm[1], 4);
  const float s1 = m1 > 0.f ? 448.f / m1 : 1.f, s2 = m2 > 0.f ? 448.f / m2 : 1.f;
  F8 *d1, *d2; CK(cudaMalloc(&d1, (size_t)C * 2 * I)); CK(cudaMalloc(&d2, (size_t)C * I));
  packW1K<<<2 * I, C, 0, STREAM>>>(w1h, d1, I, s1);
  packW2K<<<I, C, 0, STREAM>>>(w2h, d2, I, s2);
  W r; r.w1 = d1; r.w2 = d2; r.inv1 = 1.f / s1; r.inv2 = 1.f / s2;
  return made.emplace(key, r).first->second;
}
inline bool applies(int C, int I) {
  static const bool on = tf8::BUILT && fp8Tensor() && !(getenv("AF3_TF8_256") && !atoi(getenv("AF3_TF8_256"))) && fitsSmem(tf8::smem());
  return on && C == tf8::C && I % tf8::NC == 0;
}
}  // namespace tf8a
// a weight packed s8 once, by name (forgotten with the derived weights)
template <class Pack> inline const unsigned char* i8Packed(const std::string& key, size_t bytes, Pack&& pack) {
  static LF_TLS std::map<std::string, unsigned char*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  unsigned char* d; CK(cudaMalloc(&d, bytes));
  pack(d);
  return made.emplace(key, d).first->second;
}
// (an SM that holds `blocksAnSm` blocks of `bytes` shared memory each: an A100's 164 KB, not an sm_86 card's 100)
inline bool smHolds(int blocksAnSm, size_t bytes) {
  static const int perSm = [] { int dev = 0, v = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev)); return v; }();
  if (i8AtTwo()) return (size_t)perSm >= 2 * (bytes + 1024);     // (an RTX PRO 6000: common.cuh's i8AtTwo)
  return (size_t)perSm >= blocksAnSm * (bytes + 1024);
}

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
                               int n, int C, const float* scale, const float* offset) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= cnt) return;
  size_t p = rectPair(r, q0 + row, n);
  const bool live = p != SIZE_MAX;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = live ? pairLd<PT>(pair, p * C + c) : 0.f; s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(ss / C - mean * mean + 1e-5f);
  for (int c = lane; c < C; c += 32)
    out[row * C + c] = fromF<TO>(((live ? pairLd<PT>(pair, p * C + c) : 0.f) - mean) * inv * scale[c] + offset[c]);
  if (lane == 0 && m) m[row] = p != SIZE_MAX ? (mask ? mask[p] : 1.f) : 0.f;
}
// one operand from a chunk's (rows, 2C) [projection | gate] rows, channel-major into the rectangle's
// buffer at q0 + row - through a 32 x 32 tile, so the reads run along the channels and the writes along
// the rows
template <class T>
__global__ void rectGateK(const T* pg, const float* m, T* out, size_t q0, size_t cnt, int C, size_t size) {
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
// center_norm of rows [q0, q0 + cnt) of a rectangle's product (channel-major), row-major out: the
// channel-major tile read along the rows, 32 rows a block
template <class TO>
__global__ void rectCenterNormK(const float* prod, TO* out, size_t q0, size_t cnt, int C, size_t size,
                                const float* scale, const float* offset) {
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
    float mu = a / C; mean[tx] = mu; inv[tx] = rsqrtf(b / C - mu * mu + 1e-5f);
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
// pair[at q] += t1 * sigmoid(t2) for the chunk's real rows
template <class T, class PT = float>
__global__ void rectGatedAddK(float* pair, const T* t1, const T* t2, TriRect r, size_t q0, size_t cnt, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  size_t row = t / C; int c = (int)(t % C);
  size_t p = rectPair(r, q0 + row, n);
  if (p != SIZE_MAX) pairSt<PT>(pair, p * C + c, pairLd<PT>(pair, p * C + c) + toF(t1[t]) * sigm(toF(t2[t])));
}

// [projection | gate] of ONE operand (side 0 = a, 1 = b) as a (C, 2C) matrix, from the interleaved (C, 2C)
// projection and gate (column 2ch is a's channel ch, 2ch + 1 b's)
__global__ void operandWeightK(const float* proj, const float* gate, float* out, int C, int side) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C));
  out[t] = o < C ? proj[(size_t)k * 2 * C + 2 * o + side] : gate[(size_t)k * 2 * C + 2 * (o - C) + side];
}
inline std::string operandWeight(const std::string& pre, int C, int side) {
  std::string key = pre + ".operand" + std::to_string(side) + "~";
  if (!WF.count(key) && !WH.count(key)) {
    float* d = dalloc((size_t)C * 2 * C);
    operandWeightK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(W(pre + ".projection"), W(pre + ".gate"), d, C, side);
    deviceWeight(key, d, (size_t)C * 2 * C);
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
inline bool blockedFused(int n, int C) {
  return bf16Tensor() && n >= FUSED_WIDE_MIN_TOKENS &&
         (C == 128 || C == 256 || C == 320 || C == 384 || C == 448 || C == 512) && fitsSmem(wideTriFitsSmem(C));
}
// ...and FP8 where the card has FP8 tensor instructions (fp8Tensor): b and each block's a e4m3, both directions in the
// outgoing GEMM's layout (TN) - the incoming one's operands read transposed (RectMap::T: b' whole, a' a block of
// z^T's rows, which are z's columns), its t2 rows landing at their own pair's place in the block - on a plane and blocks
// padded to 16 (an FP8 GEMM's leading dimensions)
inline void triangleBlockedTN(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                              bool divideByLength) {
  using B16 = __nv_bfloat16; using TQ = __nv_fp8_e4m3;
  const int np = (n + 15) / 16 * 16; const size_t cs = (size_t)np * np;
  const float alpha = divideByLength ? 1.f / n : 1.f;
  const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
  TQ* b = scratch<TQ>("trib.bq", cs * C);
  int width = (int)std::max<size_t>(16, std::min<size_t>(np, (CHUNK / C) / np / 16 * 16));
  {
    const size_t perRow = (size_t)np * C * (sizeof(TQ) + 4);   // a, the product, t2
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 16)) / 16 * 16));
  }
  TQ* a = scratch<TQ>("trib.aq", (size_t)width * np * C);
  B16* prod = scratch<B16>("trib.pbf", (size_t)width * np * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * np * C);
  const float* lnS = W(pre + ".leftNormInputScale"); const float* lnO = W(pre + ".leftNormInputOffset");
  auto gemm = [&](int m, int nn, const TQ* A, int lda, long long sA, const TQ* B, long long sB, int ldc, long long sC) {
    fp8GemmTN(m, nn, np, alpha, A, lda, sA, B, np, sB, prod, ldc, sC, C);
  };
  wideWidth(C, [&](auto cw) {
    constexpr int CC = decltype(cw)::value, WO = 4;
    wideWarps<CC>(C, [&](auto warps) {
      constexpr int WI = decltype(warps)::value;
      WITH_PAIR_T(
        static LF_TLS bool attr = false;
        constexpr auto kern = triIn256For<CC, WI, TQ, PT>();
        if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
        auto in = [&](RectMap rm, size_t rows, TQ* ao, TQ* bo, half* t2o) {
          kern<<<(unsigned)((rows + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
            pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, nullptr, rm);
        };
        RectMap whole; whole.T = !outgoing;
        in(whole, cs, nullptr, b, nullptr);
        int lo, hi; mg::myShare(pair, np, 16, lo, hi);       // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          const size_t rs = (size_t)w * np;
          if (outgoing) {
            // p[i][j] (i in the block) = sum_k a[i][k] b[j][k]
            RectMap rm{k0, np, 0, rs};
            in(rm, rs, a, nullptr, t2);
            gemm(np, w, b, np, (long long)cs, a, (long long)rs, np, (long long)rs);
            triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                        Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm);
          } else {
            // p[i][j] (j in the block) = sum_k a[k][j] b[k][i] = sum_k a'[j][k] b'[i][k], a' z^T's rows j (z's columns)
            RectMap rin{k0, np, 0, rs}; rin.T = true;
            in(rin, rs, a, nullptr, t2);
            gemm(w, np, a, np, (long long)rs, b, (long long)cs, w, (long long)rs);
            triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                        Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, RectMap{0, w, k0, rs});
          }
        }
      );
    });
  });
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 16);
}
inline void triangleBlockedFused(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                                 bool divideByLength, int np) {
  if (fp8Tensor()) { triangleBlockedTN(pair, mask, n, C, pre, outgoing, divideByLength); return; }
  using B16 = __nv_bfloat16;
  const size_t cs = (size_t)np * np;
  const float alpha = divideByLength ? 1.f / n : 1.f;
  const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
  B16* b = scratch<B16>("trib.bbf", cs * C);
  // as wide a block as fits beside b (a, its gating rows and the product, 6 bytes a channel a pair; up to 1024 rows):
  // every block re-reads the whole of b. (Beside b, a 64th of the card kept - b is made and nothing else is asked for
  // before the blocks' buffers are given back: with a 16th kept, 8,300 tokens on 40 GB ran 100-row blocks, the GEMMs on
  // cuBLAS's small tiles, 238.7 s of them a pass against 60.5 at 7,800)
  int width = (int)std::max<size_t>(8, std::min<size_t>(np, (CHUNK / C) / np / 8 * 8));
  {
    const size_t perRow = (size_t)np * C * 6;
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 64)) / 8 * 8));
  }
  // ...and narrower where the card refuses that: the free memory counts the pool's idle pages, and pages idle among a
  // stage's live buffers cannot be one block's - OpenDDE's refiner at 1,768 residues (3,384 structural tokens) on a
  // 40 GB A100 sized 648 rows, 5.05 GB, where a cudaMalloc had 3.39 GB, and ran out
  B16 *a, *prod; half* t2;
  for (;; width = std::max(8, width / 2 / 8 * 8)) {
    const bool last = width == 8;
    a = scratch<B16>("trib.abf", (size_t)width * np * C, last);
    prod = a ? scratch<B16>("trib.pbf", (size_t)width * np * C, last) : nullptr;
    t2 = prod ? scratch<half>("trib.t2", (size_t)width * np * C, last) : nullptr;
    if (t2) break;
    releaseScratch({ "trib.abf", "trib.pbf", "trib.t2" });
  }
  const float* lnS = W(pre + ".leftNormInputScale"); const float* lnO = W(pre + ".leftNormInputOffset");
  wideWidth(C, [&](auto cw) {
    constexpr int CC = decltype(cw)::value, WO = 4;
    wideWarps<CC>(C, [&](auto warps) {
      constexpr int WI = decltype(warps)::value;
      WITH_PAIR_T(
        static LF_TLS bool attr = false;
        constexpr auto kern = triIn256For<CC, WI, B16, PT>();
        if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
        auto in = [&](RectMap rm, size_t rows, B16* ao, B16* bo, half* t2o) {
          kern<<<(unsigned)((rows + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
            pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, nullptr, rm);
        };
        in(RectMap{}, cs, nullptr, b, nullptr);
        int lo, hi; mg::myShare(pair, np, 8, lo, hi);        // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          RectMap rm = outgoing ? RectMap{k0, np, 0, (size_t)w * np} : RectMap{0, w, k0, (size_t)np * w};
          in(rm, rm.size, a, nullptr, t2);
          if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, alpha, b, np, cs, a, np, rm.size, prod, np, rm.size, C);
          else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, alpha, a, w, rm.size, b, np, cs, prod, w, rm.size, C);
          triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                      Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm);
        }
      );
    });
  });
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 8);
}
template <class T>
void triangleBlocked(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                     bool divideByLength, int np) {
  if constexpr (std::is_same_v<T, half>)
    if (blockedFused(n, C)) { triangleBlockedFused(pair, mask, n, C, pre, outgoing, divideByLength, np); return; }
  size_t cs = (size_t)np * np;
  // each operand's own half of [projection | gate], so the two passes together project once
  std::string pgOf[2] = { operandWeight(pre, C, 0), operandWeight(pre, C, 1) };
  float alpha = divideByLength ? 1.f / n : 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  size_t per = std::max<size_t>(32, CHUNK / (4 * C));            // rows a chunk of the row-wise steps
  float* m = scratch<float>("trib.mask", per);
  T* ln = scratch<T>("trib.ln", per * C); T* pgOut = scratch<T>("trib.pg", per * 2 * C);
  // LN(pair) -> [projection | gate] -> one operand (side 0 = a, 1 = b), over a rectangle in chunks
  auto operands = [&](const TriRect& r, T* out, int side) {
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      WITH_PAIR_T(rectLayerNormK<T, PT><<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, m, r, q0, cnt, n, C,
        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset")));
      linear<T, T>(ln, pgOut, cnt, C, 2 * C, pgOf[side]);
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
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 16)) / 8 * 8));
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
      WITH_PAIR_T(rectLayerNormK<T, PT><<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, nullptr, r, q0, cnt, n, C,
        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset")));
      linear<T, T>(ln, t2, cnt, C, C, pre + ".gatingLinear");
      WITH_PAIR_T(rectGatedAddK<T, PT><<<blocks(cnt * C), 256, 0, STREAM>>>(into(pair), t1, t2, r, q0, cnt, n, C));
    }
  }
  // given back at once: the fixed operand is a plane, and the next stage (the MSA attention, the grid
  // attention) peaks beside the pair too - at these sizes a reallocation a call is nothing
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 8);
}
template <class T>
void triangle(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
              bool divideByLength) {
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
    fprintf(stderr, "%s: a triangle %d wide on a %d-channel pair runs unsharded and with room only\n", pre.c_str(), HW, C); lfExit(1);
  }
  // a, b and their product live in a PADDED np x np space per channel, np a multiple of 8, the
  // padding zero: the contraction is unchanged and cuBLAS's GEMM runs twice as fast on an aligned
  // size (1044: 5.4 against 2.7 ms the pair of them; 522 the same). A multiple of 8 is enough for
  // the GEMM, and 32 padded the fused kernels' rows too (68 tokens: 96^2 against 72^2): trunk
  // 76.6 -> 72.3 ms at 68 tokens, 442 -> 438 at 261, 1617 -> 1606 at 522, flat at 150 and 1044
  int np = (n + 7) / 8 * 8;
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
    if (TIGHT_STACK || mg::splitting(pair) || !lever("tri.whole", 5 * cs * C * 2, { "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.pbf", "tri.t2whole" })) {
      releaseScratch({ "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.pbf", "tri.t2whole" });
      triangleBlocked<T>(pair, mask, n, C, pre, outgoing, divideByLength, np);
      return;
    }
    releaseScratch({ "trib." });
  }
  std::string pg = projectionGate(pre, C, HW);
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
    // 🔴 AT 128 CHANNELS THE STREAMING KERNELS BEAT THE NARROW ONES on an SM with an A100's shared memory: the input
    // kernel at two row tiles a warp, and the output kernel streaming its weight 16 columns a stage (four blocks an SM)
    // where triOutPK holds the whole 128 x 128 weight (one block an SM, 255 registers, the tensor pipe at 10%). The
    // triangle's kernels 339 -> 313 ms at 494 tokens, the trunk -1.6% there and -1% at 261; 5CAJ with its alignment
    // 1.970 -> 1.967 A, self-templated 0.206 -> 0.207, boltz2/rf3/openbind0 within rounding. ...and on a part with
    // ~100 KB an SM too, measured on Colab's RTX PRO 6000 (sm_120): the triangle's two kernels 742 -> 615 ms of a
    // 988-token fold, the trunk 3185 -> 3063 ms, and -1% of a 2,964-token pass. A T4 (64 KB) keeps the narrow ones; an
    // L4 (100 KB) takes the streaming ones, unmeasured
    static const bool wide128 = [] {
      int dev, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      return perSm >= 96 * 1024 && bf16Tensor();
    }();
    bool narrowFused = C == 128 && !wide128 && triFusedFits<__nv_bfloat16>();
    // (384 and 512 channels - OpenDDE, IntelliFold-2 - too: their unfused triangle was the LN, a [C, 4C] GEMM, the gate,
    // the centre norm, two GEMMs and a gated add)
    bool wide = HW == C && (C == 256 || C == 320 || C == 384 || C == 448 || C == 512 || (C == 128 && !narrowFused)) && fitsSmem(wideTriFitsSmem(C));
    if (n >= FUSED_WIDE_MIN_TOKENS && wide) {
      // LN, the projection, the gate and the gating linear in one kernel (writing the padding), the f16
      // contraction into f32, then the centre norm, the output projection, the gate and the residual
      // FP8 operands where the card has FP8 tensor instructions (fp8Tensor, at 128 and 256 channels): both directions in
      // the outgoing layout - the incoming one's input kernel reading the pair transposed (RectMap's T) - through an e4m3
      // GEMM into the bf16 product, on a plane padded to 16 (an FP8 GEMM's leading dimensions)
      const bool f8 = bf16Tensor() && (fp8Tensor() || fp8TriHopper());
      // (...a Hopper card: to the next 32 at the padded sizes where cuBLASLt's FP8 contraction is 7%+ faster there than on the
      // odd 16 below - ef2/src/trunk.cuh's table, the same sizes at 128 planes as at 256 (us a call, 128: 272 20 / 288 18, 304
      // 25 / 320 21, 528 81 / 544 65, 688 151 / 704 105). AF3_LP32=0 for 16)
      int np8 = (n + 15) / 16 * 16;
      {
        static const bool lp32 = !(getenv("AF3_LP32") && !atoi(getenv("AF3_LP32")));
        static const int faster32[] = { 272, 304, 400, 432, 528, 624, 688, 752, 784, 816, 848, 880, 976, 1008 };
        if (lp32 && fp8TriHopper())
          for (int v : faster32) if (v == np8) { np8 += 16; break; }
      }
      const size_t cs8 = (size_t)np8 * np8;
      if (f8) {
        using F8 = __nv_fp8_e4m3;
        __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", cs8 * C);
        // (a Hopper card at 256 channels: ESMFold2's kernels - ef2/src/triin90.cuh, pair90.cuh - the planes e4m3 in one allocation, the
        // output kernel making the gate itself; as ef2/src/trunk.cuh calls them)
        // (a GH200, trunk ms warm: Protenix-2 301 -> 246 at 256 tokens, 1,220 -> 1,020 at 512; Chai-1 216 -> 196, 913 -> 835. 5CAJ
        // with its alignment, the old kernels against these: Protenix-2 pLDDT 94.90 / 94.89 and 0.04 A apart, Chai-1 93.76 / 93.77
        // and 0.04 A)
        if (C == tri90::CZ && PAIR16 && fp8TriHopper() && tri90::use(n)) {      // (chai-1's parallel update: the residual into(pair))
          uint8_t* ab8 = scratch<uint8_t>("tri.ab90f8", 2 * cs8 * C);
          tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", ab8, nullptr, n, np8, !outgoing, true);
          if (outgoing) triContractTN(np8, cs8, C, 1.f, ab8, ab8 + cs8 * C, pb, true);
          else triContractTN(np8, cs8, C, 1.f, ab8 + cs8 * C, ab8, pb, true);
          tri90::triOutGated(pb, pair, n, np8, pre + ".", into(pair));
          return;
        }
        F8* a8 = scratch<F8>("tri.a8", cs8 * C); F8* b8 = scratch<F8>("tri.b8", cs8 * C);
        // (a Hopper card at 128 channels: tin90 without t2 + tout90::runGated - eliminates the t2 write & read)
        if (C == 128 && PAIR16 && fp8TriHopper() && into(pair) == pair &&
            tin90::run(true, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                       Wh(pre + ".projection"), Wh(pre + ".gate"), nullptr, (uint8_t*)a8, (uint8_t*)b8, nullptr, n, np8, !outgoing)) {
          if (outgoing) triContractTN(np8, cs8, C, alpha, a8, b8, pb, true);
          else triContractTN(np8, cs8, C, alpha, b8, a8, pb, true);
          tout90::runGated(true, pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                           W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                           Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, n, np8);
          return;
        }
        half* t2 = scratch<half>("tri.t2whole", cs8 * C);
        RectMap rm; rm.T = !outgoing;
        wideWidth(C, [&](auto width) {
          constexpr int CC = decltype(width)::value, WO = 4;
          // (a B200: pair_tc5.cuh's triInTc where it takes this form)
          const bool tcIn = CC == 128 &&
            ptc::triInTcRun(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                            Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, !outgoing);
          // (an FP8 card: the input kernel itself on e4m3 MMAs, fp8host.cuh - triIn256K's form at 128 channels, half its
          // fragments and stage bytes; the f16-MMA kernels where that form does not apply)
          // ...writing the output gate t2 e4m3 as well (half the bytes the output kernel, at the memory, reads back: AF2's
          // triangleOutK 81 -> 66 ms at 522 residues on the same card)
          // (in t2's own buffer, which is twice the bytes an e4m3 gate wants: no second allocation, and the next call's
          // f16 path finds it at its own size)
          const bool t28 = !tcIn && CC == 128 && f8a::triIn8Applies(C);
          __nv_fp8_e4m3* t2q = t28 ? reinterpret_cast<__nv_fp8_e4m3*>(t2) : nullptr;
          bool in8 = t28 &&
            f8a::triIn8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pair, mask,
                        (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, true, n, np8, cs8, rm, C);
          // (256 channels - Protenix-2, Chai-1 - on an FP8 card: ESMFold2's e4m3 kernel, f8t::triIn8K256 at 4 warps of two row
          // tiles, the gate e4m3 in t2's own buffer and the output kernel at 32-column stages on sm_12x, as ef2/src/trunk.cuh)
          bool in256 = false;
          if constexpr (CC == 256) {
            if (!tcIn && !in8 && f8t256::applies(C)) {
              const f8t256::W& w8 = f8t256::tiles(pre + ".f8t", triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), C);
              f8t::Rect r8; r8.T = rm.T;
              t2q = reinterpret_cast<__nv_fp8_e4m3*>(t2);
              f8t::launchTriIn8_256((int)f8t::TILES4, PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), w8.wt,
                                    w8.inv / 16.f, (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, n, np8, cs8, r8, STREAM);
              in256 = in8 = true;
            }
          }
          // (a Hopper card: tin90.cuh - the planes e4m3, the gate f16)
          const bool in90 = !tcIn && !in8 && CC == 128 &&
            tin90::run(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                       Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, !outgoing);
          if (!tcIn && !in8 && !in90 && !triInGemm<CC, F8>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                 pre, a8, b8, t2, n, np8, cs8, !outgoing)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            wideWarps<CC>(C, [&](auto warps) {
              constexpr int WI = decltype(warps)::value;
              WITH_PAIR_T(
                static LF_TLS bool attr = false;
                constexpr auto kern = triIn256For<CC, WI, F8, PT>();
                if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
                kern<<<(unsigned)((cs8 + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                  pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a8, b8, t2, n, np8, cs8, nullptr, rm));
            });
          }
          // (incoming P[i][j] = sum_k a[k][j] b[k][i]: with the transposed operands, sum_k b'[i][k] a'[j][k])
          if (outgoing) triContractTN(np8, cs8, C, alpha, a8, b8, pb, f8);
          else triContractTN(np8, cs8, C, alpha, b8, a8, pb, f8);
          if (in256 && ccMajor() == 12) triangleOutRun<CC, WO, __nv_bfloat16, __nv_fp8_e4m3, 32>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                                        Wh(pre + ".outputProjection"), t2q, into(pair), n, np8);
          else if (in8) triangleOutRun<CC, WO, __nv_bfloat16, __nv_fp8_e4m3>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                                        Wh(pre + ".outputProjection"), t2q, into(pair), n, np8);
          else triangleOutRun<CC, WO, __nv_bfloat16>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                     Wh(pre + ".outputProjection"), t2, into(pair), n, np8);
        });
        return;
      }
      half* t2 = scratch<half>("tri.t2whole", cs * C);
      if (bf16Tensor()) {
        // as the 128-channel path: a, b and the product in bf16, the product half the bytes both ways
        __nv_bfloat16* ab = scratch<__nv_bfloat16>("tri.abf", cs * C);
        __nv_bfloat16* bb = scratch<__nv_bfloat16>("tri.bbf", cs * C);
        __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", cs * C);
        wideWidth(C, [&](auto width) {
          constexpr int CC = decltype(width)::value, WO = 4;
          // (the GEMM-shaped input kernel where this device has its shared memory; else triIn256K)
          // (384 channels - OpenDDE - the same form, the same rule)
          // (512 channels on an A100 - IntelliFold-2: trii8.cuh's INT8 form at two blocks an SM, ahead of the GEMM-shaped kernel
          // and its LN pass - 2.30 ms at 512 tokens and 8.47 at 1,024, where triInGemmK<512> alone is 2.9 and 13.4)
          bool i8In = false;
          if constexpr (CC == 512 || CC == 384)
          if (C == CC && PAIR16 && int8Tensor() && smHolds(2, tri8::smem<CC>()) && tri8::wavesFilled512((size_t)np * np)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            const unsigned char* wq = i8Packed(pre + ".tri8", tri8::packedBytes<CC>(), [&](unsigned char* d) { tri8::pack<CC>(wt, d); });
            tri8::run<__nv_bfloat16, __nv_bfloat16, CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wq, ab, bb, t2, n, np, cs);
            i8In = true;
          }
          if (i8In) {} else
          if (!triInGemm<CC, __nv_bfloat16>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                           pre, ab, bb, t2, n, np, cs)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            // (256 channels on an A100: trii8.cuh's INT8 form - ESMFold2's, 1.37-1.41x of triIn256K from 512 tokens)
            if (CC == 256 && C == 256 && PAIR16 && int8Tensor() && smHolds(4, tri8::smem<256>())) {
              const unsigned char* wq = i8Packed(pre + ".tri8", tri8::packedBytes<256>(), [&](unsigned char* d) { tri8::pack<256>(wt, d); });
              tri8::run<__nv_bfloat16, __nv_bfloat16, 256>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wq, ab, bb, t2, n, np, cs);
            } else
            if (!(C == 128 && triInSets(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr)))
            wideWarps<CC>(C, [&](auto warps) {
              constexpr int WI = decltype(warps)::value;
              WITH_PAIR_T(
                static LF_TLS bool attr = false;
                constexpr auto kern = triIn256For<CC, WI, __nv_bfloat16, PT>();
                if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
                kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                  pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr, RectMap{}));
            });
          }
          triContractBf16(outgoing, np, cs, C, alpha, ab, bb, pb);
          triangleOutRun<CC, WO, __nv_bfloat16>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                Wh(pre + ".outputProjection"), t2, into(pair), n, np);
        });
        return;
      }
      const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
      a = scratch<T>("tri.a", cs * C); b = scratch<T>("tri.b", cs * C); prod = scratch<float>("tri.prod", cs * C);
      wideWidth(C, [&](auto width) {
        constexpr int CC = decltype(width)::value, WO = 4;
        wideWarps<CC>(C, [&](auto warps) {
          constexpr int WI = decltype(warps)::value;
          WITH_PAIR_T(
            static LF_TLS bool attr = false;
            constexpr auto kern = triIn256For<CC, WI, half, PT>();
            if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
            kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
              pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a, b, t2, n, np, cs, nullptr, RectMap{}));
        });
        contract();
        triangleOutRun<CC, WO>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), t2, into(pair), n, np);
      });
      return;
    }
    if (HW == C && C == 128 && triFusedFits<__nv_bfloat16>()) {   // see fusedtriangle.cuh
      half* t2 = scratch<half>("tri.t2whole", cs * C);
      // a, b and the contraction's product in bf16: f32's range at half the bytes (f16's
      // range is what overflowed), AF3's own activation precision
      __nv_bfloat16* ab = scratch<__nv_bfloat16>("tri.abf", cs * C);
      __nv_bfloat16* bb = scratch<__nv_bfloat16>("tri.bbf", cs * C);
      __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", cs * C);
      // (a small pair: the kernels in warp sets, fused256.cuh's triInSets)
      if (!triInSets(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                     triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), ab, bb, t2, n, np, cs, nullptr))
        triIn128(pair, mask, pre, pg, ab, bb, t2, n, np, cs);
      triContractBf16(outgoing, np, cs, C, alpha, ab, bb, pb);
      if (!triOutSets(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), nullptr, t2,
                      into(pair), n, np, cs))
        triOut128(pb, pre, t2, into(pair), n, np, cs);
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
    WITH_PAIR_T(
      size_t gw = std::is_same_v<T, half> && std::is_same_v<PT, __nv_bfloat16> && ((rows * C) & 7) == 0 ? (rows * C) >> 3
                : std::is_same_v<T, half> && std::is_same_v<PT, float> && ((rows * C) & 3) == 0 ? (rows * C) >> 2 : rows * C;
      gatedAddK<T, PT><<<blocks(gw), 256, 0, STREAM>>>(pairRow(into(pair), r0, C), t1, t2, rows * C));
  }
}

// ---------------------------------------------------------------- transition
#include "fusedtransition.cuh"
#include "glu90.cuh"
#include "glu80.cuh"
template <class T>
// rowsMost: the most rows this call site is ever handed (an MSA's trunk.Smax x tokens) - its whole-rows levers are
// decided against that, so a pass with few rows cannot take room a later pass with more needs elsewhere; NEVER_WHOLE
// for a call site that always takes its rows in chunks
void transition(float* x, size_t rows, int C, int factor, const std::string& pre, T* xnGiven = nullptr, size_t rowsMost = 0) {
  const bool neverWhole = rowsMost == NEVER_WHOLE;
  if (neverWhole) rowsMost = rows;
  // the width is the weight's (OpenDDE's refiner is factor 2 where its trunk is 4)
  (void)factor;
  size_t w1 = lenW(pre + ".transition1");
  if (w1 % (2 * (size_t)C)) { fprintf(stderr, "%s.transition1 has %zu elements, not C %d x 2I\n", pre.c_str(), w1, C); lfExit(1); }
  int I = (int)(w1 / (2 * (size_t)C));
  // (the fused 128-channel kernel adds in place, so not under a redirected residual - nothing parallel is 128 wide)
  // (an FP8 card at 128 channels: the transition on e4m3 MMAs, fp8host.cuh's SwiGLU form, else the f16 fused kernel)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !RESIDUAL_INTO && f8a::transition8(x, rows, C, I, pre)) return;
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !RESIDUAL_INTO && fusedTransition(x, rows, C, I, pre)) return;
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C == tri90::CZ && (I == tri90::TI || I == 512) && rows >= (size_t)h90Min() * h90Min() && hopperKernels()) {
    // Hopper, C=256, I=1024 (Protenix-2): single fused wgmma SwiGLU kernel (no [rows, 1024] HBM round-trip)
    // (...with its e4m3 up-projection where the card's FP8 forms are on, as ESMFold2 runs it: that form measured FREE there - the
    // same seed 0.07 A from --no-fp8, pLDDT -0.00, dev/ef2.md - and here: Protenix-2 on 5CAJ with its alignment 94.89 with glu90,
    // 94.87 f16, 95.02 e4m3, each within 0.03 A of the first. A GH200, warm trunk: 245 -> 225 (f16) -> 214 ms at 256 tokens,
    // 1,020 -> 944 -> 907 at 512. Chai-1's parallel updates come this way since the kernels took a residual of their own (dst).)
    tri90::transition(x, rows, pre + ".", true, into(x), I);  // (chai-1's parallel update: the residual into(x); its hidden width 512)
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use(C, I, rows)) {
    // Hopper, a bf16 pair: the widening as a wgmma GEMM with the LayerNorm folded into it (glu90.cuh), then the second GEMM into the
    // pair as below. Rows a chunk within the same 512M-element budget for the [rows, I] gated activation
    using B16 = __nv_bfloat16;
    const size_t rowsPer = std::max<size_t>(glu90::BM, std::min<size_t>(rows, ((size_t)1 << 29) / I) / glu90::BM * glu90::BM);
    B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu90::up(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, gated);
      linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
    }
    return;
  }
  // (256 channels on an FP8 card, a bf16 pair - Protenix-2, Chai-1 on an RTX PRO 6000: ESMFold2's e4m3 transition, tf8a above;
  // ahead of the fused INT8 kernel there, whose two blocks an SM run 0.94 ms a call at 512 tokens)
  if constexpr (std::is_same_v<T, half>)
    if (!xnGiven && PAIR16 && tf8a::applies(C, I) && rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS) {
      using F8 = __nv_fp8_e4m3; using B16 = __nv_bfloat16;
      const tf8a::W& w8 = tf8a::weights(pre + ".tf8", Wh(pre + ".transition1"), Wh(pre + ".transition2"), I);
      const size_t rowsPer = std::max<size_t>(tf8::R, std::min<size_t>(rows, ((size_t)1 << 30) / I) / tf8::R * tf8::R);
      F8* gm = scratch<F8>("tr.g8", std::min(rowsPer, rows) * I);
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr((tf8::transitionUpF8K<B16>), (int)tf8::smem()); attr = true; }
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        const size_t r = std::min(rowsPer, rows - r0);
        tf8::transitionUpF8K<B16><<<(unsigned)((r + tf8::R - 1) / tf8::R), 32 * tf8::WARPS, tf8::smem(), STREAM>>>(
          pairRow(x, r0, C), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w8.w1, w8.inv1, gm, r, I);
        fp8GemmTN(C, (int)r, I, w8.inv2, w8.w2, I, 0, gm, I, 0, pairRow(into(x), r0, C), C, 0, 1, CUDA_R_16BF, 1.f);
      }
      return;
    }
  // (256 channels on an A100, a bf16 pair: the whole transition in one kernel on the INT8 tensor cores - transi8.cuh's ti8f, ESMFold2's)
  if constexpr (std::is_same_v<T, half>)
    if (!xnGiven && PAIR16 && C == ti8::C && I % ti8f::NC == 0 && int8Tensor() && smHolds(3, ti8f::smem()) &&
        rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS) {
      const unsigned char* wq = i8Packed(pre + ".ti8f", ti8f::packedBytes(I),
                                         [&](unsigned char* d) { ti8f::pack(Wh(pre + ".transition1"), Wh(pre + ".transition2"), d, I); });
      ti8f::run<__nv_bfloat16>(x, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), wq, rows, I, into(x));   // (Chai-1's parallel update: into another pair)
      return;
    }
  // (512 channels on an A100, a bf16 pair - IntelliFold-2: the widening on the INT8 tensor cores, ti8w, 1.4x transitionUpK<512>'s;
  // then the second GEMM into the pair as below)
  // (and 384 channels - OpenDDE: with the INT8 triangle input and output below, its trunk 624 -> 556 ms on 5CAJ's alignment,
  // 171 -> 158 at 128 tokens, 10.76 -> 9.30 s at 1,024, never behind from 64; pLDDT 96.35 -> 96.24 over eight seeds)
  if constexpr (std::is_same_v<T, half>) {
    bool done = false;
    auto wide8 = [&](auto width) {
    constexpr int CW = decltype(width)::value;
    using G5 = ti8w::Geo<CW, 8, 16>;
    if (!xnGiven && PAIR16 && C == CW && I % 16 == 0 && int8Tensor() && smHolds(2, G5::smem()) &&
        rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS) {
      using B16 = __nv_bfloat16;
      const unsigned char* wq = i8Packed(pre + ".ti8w", (size_t)(I / 16) * G5::CHUNK,
                                         [&](unsigned char* d) { ti8w::quantiseW1<CW, 16>(Wh(pre + ".transition1"), d, I); });
      const size_t full = std::min<size_t>(std::max(rows, rowsMost) * I, (size_t)1 << 29);
      const size_t budget = (!neverWhole && !shortPair(rows, C) && lever(rowsMost ? "tr.upWhole.msa" : "tr.upWhole", full * 2, {"tr.gated", "tr.gatedbf"})) ? full : CHUNK / 2;
      static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
      const size_t wave = (size_t)sms * 2 * G5::R;                       // (whole waves of blocks a chunk)
      size_t rowsPer = std::max<size_t>(G5::R, budget / I);
      rowsPer = rowsPer >= wave ? rowsPer / wave * wave : rowsPer >= wave / 2 ? wave / 2 : rowsPer / G5::R * G5::R;   // (...or a block an SM)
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
    if (done) return;
  }
  if constexpr (std::is_same_v<T, half>) {
    // 256 channels: LN, the widening and SwiGLU in one kernel (fused256.cuh), then the second GEMM with the
    // residual as its beta - the [rows, 2I] widening never written
    if (!xnGiven && rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS && wideFits(C)) {
      const half* w1t = transitionW1Tiles<false>(Wh(pre + ".transition1"), C, I, 32);
      wideWidth(C, [&](auto width) {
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
          const size_t full = std::min<size_t>(std::max(rows, rowsMost) * I, (size_t)1 << 29);
          const size_t budget = (!neverWhole && !shortPair(rows, C) && lever(rowsMost ? "tr.upWhole.msa" : "tr.upWhole", full * 2, {"tr.gated", "tr.gatedbf"})) ? full : CHUNK / 2;
          size_t rowsPer = transitionUpChunkRows<CC, WU, NC, XR>(smem, std::max<size_t>(R, budget / I));
          if (PAIR16) {
            // a bf16 pair: the gated rows in bf16 and the second GEMM bf16 throughout, accumulating straight into the
            // pair - no f16 product and add pass
            using B16 = __nv_bfloat16;
            B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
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
        if (oneBlock && CC == 256 && fitsSmem(transitionUpSmem<CC, 8, 16, 4>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        else if (fitsSmem(transitionUpSmem<CC, 8, 32, 1>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, I0{});
        else if (fitsSmem(transitionUpSmem<CC, 8, 16, 4>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, I0{});
        else if (fitsSmem(transitionUpSmem<CC, 8, 16, 8>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{}, I0{});
        else
          runUp(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, I0{});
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
    using B16 = __nv_bfloat16;
    const size_t full = std::min<size_t>(std::max(rows, rowsMost) * I, (size_t)1 << 29);
    const size_t budget = (!neverWhole && !shortPair(rows, C) && lever(rowsMost ? "tr.upWhole.msa" : "tr.upWhole", full * 2, {"tr.gatedbf"}))
                        ? full : CHUNK / 2;
    const size_t rowsPer = std::max<size_t>(glu80::BM, std::min<size_t>(rows, budget / I) / glu80::BM * glu80::BM);
    B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu80::up(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, gated);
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
    linear<T, T>(xnGiven ? xnGiven + r0 * C : xn, wide, r, C, 2 * I, pre + ".transition1");
    swiglu<T>(wide, gated, r, I);
    linearIntoPairRows<T>(gated, into(x), r0, r, I, C, pre + ".transition2", "tr.x");
  }
}

// ---------------------------------------------------------------- grid attention kernels
#include "flash.cuh"

// act[r][j] = norm[j][r] for the column direction, 16 bytes a thread (C * elem a multiple of 16)
__global__ void gatherTransposedK(const void* normV, void* actV, int n, int C, size_t r0, size_t R,
                                  int elem) {
  int chunks = C * elem / 16;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * n * chunks) return;
  int c = (int)(t % chunks); size_t rest = t / chunks; size_t j = rest % n; size_t r = r0 + rest / n;
  reinterpret_cast<uint4*>(actV)[t] = reinterpret_cast<const uint4*>(normV)[(j * n + r) * chunks + c];
}
// bias[h][i][stride] (j padded to a multiple of 8, zeros past n), scaled by `scale`
template <class TB>
__global__ void biasLayoutK(const float* raw, TB* bias, int n, int stride, int heads, bool swap,
                            float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)heads * n * stride;
  if (t >= total) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n); int h = (int)(rest / n);
  float v = j < n ? scale * raw[(swap ? ((size_t)j * n + i) : ((size_t)i * n + j)) * heads + h] : 0.f;
  bias[t] = fromF<TB>(v);
}
// the same from head-major raw logits [hp][pairs] (hp >= heads, the padded projection's width)
template <class TB>
__global__ void biasLayoutHeadMajorK(const float* raw, TB* bias, int n, int stride, int heads, bool swap,
                                     float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)heads * n * stride, pairs = (size_t)n * n;
  if (t >= total) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n); int h = (int)(rest / n);
  float v = j < n ? scale * raw[(size_t)h * pairs + (swap ? ((size_t)j * n + i) : ((size_t)i * n + j))] : 0.f;
  bias[t] = fromF<TB>(v);
}
// the same from a chunk of pairs [r0, r0 + cnt) of raw (head-major over the chunk: [heads'][cnt]) - the
// padding columns are the caller's to zero
template <class TB>
__global__ void biasFromRawRowsK(const float* raw, TB* bias, size_t r0, size_t cnt, int n, int stride, int heads,
                                 bool swap, float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * cnt) return;
  size_t h = t / cnt, q = t % cnt, p = r0 + q, a = p / n, b = p % n;      // pair p is (a, b)
  size_t i = swap ? b : a, j = swap ? a : b;
  bias[(h * n + i) * stride + j] = fromF<TB>(scale * raw[h * cnt + q]);
}
// a (C, k) weight zero-padded to (C, kp) columns
inline std::string paddedColumns(const std::string& w, int C, int k, int kp) {
  return concatColumns(w + "~pad" + std::to_string(kp), C, {{w, k, false}, {"", kp - k, false}});
}
// pair[(r, j) or (j, r)] += out[r][j], eight channels a thread for bf16+f16 (else four)
template <class PT = float, class TO = float>
__global__ void __launch_bounds__(256, 6)
addGridK(float* __restrict__ pair, const TO* __restrict__ out, int n, int C, size_t r0, size_t R, bool tr) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16> && std::is_same_v<TO, half>) {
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
      __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
      const half2* aa = reinterpret_cast<const half2*>(&a);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = __bfloat1622float2(pp[k]), y = __half22float2(aa[k]);
        pp[k] = __floats2bfloat162_rn(x.x + y.x, x.y + y.y);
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
template <class T>
__global__ void addGateBiasK(T* qkvg, const float* bias, size_t rows, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * Wd) return;
  size_t r = t / Wd; int c = (int)(t % Wd);
  T& g = qkvg[r * 4 * Wd + 3 * Wd + c];
  g = fromF<T>(toF(g) + bias[c]);
}

// The unfused grid attention's LayerNorm and its pair-bias projection in one pass: the pair normed as
// layerNormK norms it (the same arithmetic, so `norm` is byte-identical) into `norm` AND shared memory, then
// projected on the tensor cores to 16 padded heads, head-major (out[h][row]) - where cuBLAS took the
// few-column GEMM as a 16x16 WMMA kernel that read the whole normed pair back.
template <int C, int WARPS, class PT = float,
          int MINB = C <= 64 ? 6 : C == 128 ? 5 : C == 256 ? 4 : C == 384 ? 3 : 2>
__global__ void __launch_bounds__(WARPS * 32, MINB) lnNormHeadsK(const float* __restrict__ x, const float* __restrict__ scale,
    const float* __restrict__ offset, const half* __restrict__ Wp, half* __restrict__ norm, float* __restrict__ out,
    size_t rows, int heads, int ntr) {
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
        float mean = s / C, inv = rsqrtf(ss / C - mean * mean + 1e-5f);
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
        float mean = s / C, inv = rsqrtf(ss / C - mean * mean + 1e-5f);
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
        float mean = s / C, inv = rsqrtf(ss / C - mean * mean + 1e-5f);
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
  for (int h = warp; h < heads; h += WARPS) {
#pragma unroll
    for (int r = lane; r < R; r += 32)
      if (row0 + r < rows) out[(size_t)h * rows + row0 + r] = Os[h * LDO + r];
  }
}
template <int C> constexpr size_t lnNormHeadsSmem(int warps) { return (size_t)16 * warps * C * 2 + (size_t)C * 16 * 2; }
// norm + head-major raw bias for C 64/256/384/512 (false: not this width, or the device's shared memory); ntr > 0: the
// norm written transposed over an ntr x ntr grid (the column direction's rows, which a gather pass otherwise makes)
inline bool lnNormHeads(const float* pair, half* norm, float* raw, size_t rows, int C, int heads,
                        const std::string& scaleName, const std::string& offsetName, const std::string& projName, int ntr = 0) {
  if (heads > 16) return false;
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
        pair, W(scaleName), W(offsetName), Wh(wb), norm, raw, rows, heads, ntr));
    return true;
  };
  auto run = [&](auto width) -> bool {
    return runW(width, std::integral_constant<int, 4>{}) || runW(width, std::integral_constant<int, 2>{});
  };
  switch (C) {
    case 64: return run(std::integral_constant<int, 64>{});
    case 128: return run(std::integral_constant<int, 128>{});
    case 256: return run(std::integral_constant<int, 256>{});
    case 384: return run(std::integral_constant<int, 384>{});
    case 512: return run(std::integral_constant<int, 512>{});
    default: return false;
  }
}
inline bool lnNormHeads(const float* pair, half* norm, float* raw, size_t rows, int C, int heads, const std::string& pre,
                        int ntr = 0) {
  return lnNormHeads(pair, norm, raw, rows, C, heads, pre + ".actNormScale", pre + ".actNormOffset", pre + ".pairBiasProjection", ntr);
}
// the pair's row `row` (of C channels) as a float* base in whichever storage PAIR16 says it has
// Grid attention over the pair, rows (tr = false) or columns (tr = true), residual added.
template <class T>
void gridAttention(float* pair, const float* mask, int n, int C, int heads, int D,
                   const std::string& pre, bool tr, bool swapBias) {
  size_t pairs = (size_t)n * n; int Wd = heads * D;
  if constexpr (std::is_same_v<T, half>) {
    // three fused kernels (fusedtriangle.cuh): LN + the bias projection (head-major), then per
    // chunk LN + q/k/v/gate (reading the column direction's rows transposed in place, with gatingQueryBias
    // on the gate quarter), the flash kernel, and the output projection (with outputProjectionBias) added into
    // the pair (RoseTTAFold3 on 5CAJ: trunk 385.5 -> 295.2 ms warm / 428.4 -> 344.3 ms cold, -90.3 ms / -23.4%)
    if (C == 128 && Wd == 128 && heads <= 16 && gridFusedFits() && !RESIDUAL_UNTRANSPOSED) {
      int stride = (n + 7) / 8 * 8;
      half* bias = scratch<half>("grid.bias", (size_t)heads * n * stride);
      std::string qkvg = qkvgWeight(pre, C, Wd, true);
      std::string wb = paddedColumns(pre + ".pairBiasProjection", C, heads, 16);
      const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
      const float* outBias = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
      float scale = 1.f / sqrtf((float)D);
      // FP8 attention where the card has it (flash8Run): k and v written e4m3 by the projection, the f16 kernel's
      // k and v never written
      const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
      const size_t f8Row = f8 ? (size_t)3 * Wd : 0;          // (k8, v8 and the transposed v: bytes an element)
      // 🔴 THE BIAS IS MADE BY THE FIRST CHUNK'S PROJECTION, NOT A PASS OF ITS OWN: that kernel reads every pair once - its
      // LN, the bias from it, and q, k, v and gate for the chunk's rows alone (gridInK's window) - so a fold whose rows
      // fit one chunk runs exactly the old whole form (every row in one pass, the bias in the same kernel), and a larger
      // one keeps that form's single read of the pair for the bias without its buffers for every row. The whole form
      // was its own branch and lever (grid.whole): 1.6-2.0% of a fold at 256-1,536 tokens, and at 3,072 and 4,096 on a
      // GH200 1.3% and 1.0% for 11 and 15 GB (and on a 40 GB A100 at 3,072 the 24 GB that crowded the card: 168 s
      // against 117)
      const bool lean = shortPair(pairs, C) || mg::splitting(pair);
      if (lean) {
        // on a card short of room the 16-column projection in chunks of pairs, each laid into the bias
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / 16));
        float* raw = scratch<float>("grid.raw16", per * 16);
        CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));     // the padding columns
        for (size_t r0 = 0; r0 < pairs; r0 += per) {
          size_t r = std::min(per, pairs - r0);
          lnHeads128<16>(pairRow(pair, r0, C), pre + ".actNormScale", pre + ".actNormOffset", wb, raw, r);
          biasFromRawRowsK<half><<<blocks((size_t)heads * r), 256, 0, STREAM>>>(raw, bias, r0, r, n, stride, heads,
                                                                              tr && swapBias, LOG2E);
        }
      } else CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));    // (the padding columns)
      size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
      // as many rows a chunk (up to 256) as what is free allows, where 64M elements is ~18 rows at 6,916 tokens: 43,120
      // flash launches a trunk pass become 3,136, the grid attention 166.2 -> 163.2 s and gridInK 7.2 -> 6.3 of a 6,916-
      // token pass
      const size_t perRow = (size_t)n * (5 * Wd * 2 + f8Row);
      size_t maxR = lean ? 256 : std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
      R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16))));
      int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);          // (multi-GPU: this rank's rows or columns)
      for (size_t r0 = glo; r0 < (size_t)ghi; r0 += R) {
        size_t rows = std::min(R, (size_t)ghi - r0), prs = rows * n;
        half* qkvgOut = scratch<half>("grid.qkvg", (std::min(R, (size_t)n) * n + 128) * 4 * Wd);   // padding: the last query block
        uint8_t* kv8 = f8 ? scratch<uint8_t>("grid.kv8", std::min(R, (size_t)n) * n * 2 * Wd) : nullptr;
        // (the projection on e4m3 MMAs - fp8host.cuh's gridIn8, gridInK's form - is built and NOT called: measured on a Colab
        // RTX PRO 6000 it is the largest of the three e4m3 forms' deviations from the f16 trunk for the smallest gain,
        // dev/af3.md; `f8a::gridIn8(pre, qkvg, pair, qkvgOut, n, 0, pairs, tr, wb, bias, heads, stride, tr && swapBias, kv8,
        // gateBias ? gateBias - 3 * C : nullptr, r0 * n, r0 * n + prs, C, 4 * Wd)` before each gridIn128 is the arm)
        // (a Hopper card, the chunk all three of its kernels': the gate made by the output kernel - flash90.cuh's GATE_OUT)
        static const bool gateOutOn = hopperKernels();
        fl90::GATE_OUT = fl90::GateOut{};
        fl90::GATE_OUT.want = gateOutOn && !f8 && PAIR16 && C == 128 && Wd == 128 && heads == 4 && MASK_ALL_ONES && glo == 0 && n >= h90Min() &&
                              rows >= 64 && prs >= (size_t)h90Min() * h90Min();
        // (the attention's score scale, for gin90 to write the queries e4m3 at: AF3_Q8=0 leaves them f16)
        static const bool q8on = !(getenv("AF3_Q8") && !atoi(getenv("AF3_Q8")));
        if (fl90::GATE_OUT.want && q8on) fl90::GATE_OUT.qs = 1.f / sqrtf((float)D) * LOG2E;
        // (an RTX Blackwell card's FP8 chunk: the queries e4m3 out of gridInK - GRID_Q8, fusedtriangle.cuh. AF3_Q8G=0/1)
        static const bool q8g = getenv("AF3_Q8G") ? atoi(getenv("AF3_Q8G")) != 0 : ccMajor() == 12;
        GRID_Q8 = GridQ8{};
        static const bool g8g = getenv("AF3_G8G") ? atoi(getenv("AF3_G8G")) != 0 : ccMajor() == 12;
        if (f8 && q8g && !tc5a::ready() && C == 128 && Wd == 128) { GRID_Q8.qs = scale * LOG2E; GRID_Q8.gate = g8g; }
        const bool whole = !lean && r0 == 0 && prs == pairs && C == 128 && Wd == 128;
        if (whole &&     // (a small pair, every row in this chunk: the projection in warp sets)
            gridInSets(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), gateBias ? gateBias - 3 * C : nullptr,
                       qkvgOut, n, pairs, tr, Wh(wb), bias, heads, stride, kv8, C, 4 * Wd, tr && swapBias)) {}
        else if (!lean && r0 == (size_t)glo)     // (every pair's LN and bias, this chunk's q, k, v and gate)
          gridIn128(pair, pre, qkvg, qkvgOut, n, 0, pairs, tr, Wh(wb), bias, heads, stride, tr && swapBias, kv8, gateBias,
                    false, nullptr, r0 * n, r0 * n + prs);
        else gridIn128(pair, pre, qkvg, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr, 0, 0, false, kv8, gateBias);
        half* gathered = scratch<half>("grid.gathered", std::min(R, (size_t)n) * n * Wd);
        const int q8 = GRID_Q8.done ? (GRID_Q8.gate ? 3 : 1) : 0;
        GRID_Q8 = GridQ8{};
        if (f8) flash8Run(qkvgOut, kv8, kv8 + prs * Wd, bias, stride, gathered, n, heads, rows, scale, nullptr, -1, false, true, q8);
        else flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, tr, scale);
        if (!tr && !PAIR16 && !outBias) linear<half, float>(gathered, into(pair) + r0 * n * C, prs, Wd, C, pre + ".outputProjection", false, 1.f);
        else if (r0 == 0 && prs == pairs && C == 128 && Wd == 128 &&
                 gridOutSets<128>(gathered, Wh(pre + ".outputProjection"), outBias, into(pair), n, 0, prs, tr)) {}
        else gridOut128(gathered, pre + ".outputProjection", into(pair), n, r0 * n, prs, tr, outBias);
        if (fl90::GATE_OUT.in && !fl90::GATE_OUT.out) { fprintf(stderr, "grid attention: gin90 wrote no gate and no kernel after it made one\n"); lfExit(1); }
        fl90::GATE_OUT = fl90::GateOut{};
      }
      // (on a card short of room given back: the next triangle's blocks size themselves by what is free)
      if (lean) releaseScratch({ "grid.qkvg", "grid.gathered", "grid.kv8", "attn.vt8" });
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
  bool g256 = false;
  if constexpr (std::is_same_v<T, half>) g256 = C == tri90::CZ && !streamNorm && !mg::splitting(pair) && tri90::gridIn256Use(4 * Wd, pairs, heads);
  // 256 channels on an A100, a bf16 pair: LN, q/k/v/gate and the bias heads on the INT8 tensor cores (gridi8.cuh), read from
  // the pair in the attention's own order - no normed copy of the pair written, none gathered for the column direction.
  // (Each chunk reads its own rows or columns of the live pair, which only that chunk writes - as the stream form below.)
  bool i8In = false;
  if constexpr (std::is_same_v<T, half>)
    i8In = !g256 && !streamNorm && gi8::width(C) && PAIR16 && heads <= 16 && (4 * Wd) % 32 == 0 && !mg::splitting(pair) && int8Tensor() &&
           gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;       // (a pair that fills the card with its blocks)
             return smHolds(gi8::minBlocks<CW>(), gi8::smem<CW>()) && gi8::fills<CW>(pairs); });
  const unsigned char* wq8 = nullptr;
  T* norm = streamNorm || g256 || i8In ? nullptr : scratch<T>("grid.norm", pairs * C);
  float* raw = g256 ? nullptr : scratch<float>("grid.rawbias", pairs * heads);
  bool headMajor = false, normTransposed = false;
  if (g256) {
  } else if (i8In) {
    const std::string qk = qkvgWeight(pre, C, Wd, true), wb = paddedColumns(pre + ".pairBiasProjection", C, heads, 16);
    // (the bias of every pair by the first chunk's launch, below: its blocks outside the chunk take the LN and the bias step alone)
    gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;
      wq8 = i8Packed(pre + ".gi8", gi8::packedBytes<CW>(4 * Wd), [&](unsigned char* d) { gi8::pack<CW>(Wh(qk), 4 * Wd, Wh(wb), d); });
      return 0; });
  } else if (!streamNorm) {
    if constexpr (std::is_same_v<T, half>) {
      normTransposed = tr;
      headMajor = lnNormHeads(pair, norm, raw, pairs, C, heads, pre, normTransposed ? n : 0);
      normTransposed = normTransposed && headMajor;
    }
    if (!headMajor) {
      lnPairRows<T>(pair, 0, norm, pairs, C, pre + ".actNormScale", pre + ".actNormOffset");
      linear<T, float>(norm, raw, pairs, C, heads, pre + ".pairBiasProjection");
    }
  } else {
    size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
    T* lnc = scratch<T>("grid.normChunk", per * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      if (PAIR16) lnPairRows<T>(pair, r0, lnc, r, C, pre + ".actNormScale", pre + ".actNormOffset");   // (a bf16 pair)
      else layerNorm2<float, T>(pair + r0 * C, lnc, r, C, pre + ".actNormScale", pre + ".actNormOffset");
      linear<T, float>(lnc, raw + r0 * heads, r, C, heads, pre + ".pairBiasProjection");
    }
  }
  int stride = (n + 7) / 8 * 8;
  constexpr bool fast = std::is_same_v<T, half>;
  T* bias = scratch<T>("grid.bias", (size_t)heads * n * stride);
  auto layBias = [&] {
    if (headMajor)
      biasLayoutHeadMajorK<T><<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(
        raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);
    else
      biasLayoutK<T><<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(
        raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);
  };
  if (!i8In && !g256) layBias();        // (the INT8 form's raw bias comes with its first chunk's launch)
  std::string qkvg = qkvgWeight(pre, C, Wd, true);
  const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
  const float* outBias = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
  size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
  // as many rows a chunk (up to max(256, 512K / n)) as what is free allows, as the fused form's: 64M elements is 31 rows
  // at 8,300 tokens, the template stack's attention 1,072 launches a pass, and capping at 256 split n = 261 (5CAJ, Wd 256)
  // into 256 + 5 rows and OpenDDE's n = 522 structural subtokens into 256 + 256 + 10 rows (protenix2 trunk 747.8 -> 704.3 ms,
  // opendde trunk 1288.2 -> 1228.1 ms, intellifold2 trunk 1937.3 -> 1891.9 ms)
  const size_t perRow = (size_t)n * (5 * Wd * sizeof(T) + C * (sizeof(T) + 8));
  size_t maxR = shortPair(pairs, C) ? 256 : std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
  // (the INT8 form holds no normed copy of the pair: the whole pair a chunk where it fits, so the column direction keeps its
  // direct output - no gather, no scattered add. Protenix-2's trunk 10425 -> 10150 ms at 1,024 tokens, Chai-1's 7533 -> 7449)
  if (i8In) maxR = n;
  R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16))));
  float scale = 1.f / sqrtf((float)D);
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);            // (multi-GPU: this rank's rows or columns)
  for (size_t r0 = glo; r0 < (size_t)ghi; r0 += R) {
    size_t rows = std::min(R, (size_t)ghi - r0), prs = rows * n;
    const T* act = streamNorm || i8In || g256 ? nullptr : norm + r0 * n * C;
    if (streamNorm) {
      T* g = scratch<T>("grid.act", prs * C);
      // (a bf16 pair's rows, or the column direction's gathered in the pair's own element - 2 bytes or 4 - and
      // normed by the kernel that reads that element)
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
      act = g;
    }
    T* qkvgOut = scratch<T>("grid.qkvg", (prs + 128) * 4 * Wd);   // padding: the last query block
    if (tr && !streamNorm && !normTransposed && !i8In && !g256) {
      // (read transposed in place by a strided-batched GEMM instead: 41.6 against 35 ms for the gather and
      // one GEMM, Chai-1 at 255 tokens - not taken)
      T* g = scratch<T>("grid.act", prs * C);
      if (C * sizeof(T) % 16) { fprintf(stderr, "grid attention: %d channels are not 16-byte rows\n", C); lfExit(1); }
      gatherTransposedK<<<blocks(prs * C * sizeof(T) / 16), 256, 0, STREAM>>>(norm, g, n, C, r0, rows, sizeof(T));
      act = g;
    }
    bool made = false, g256K8 = false;
    if constexpr (std::is_same_v<T, half>) {
      if (g256) {                // (the first chunk's launch makes every pair's bias; the window is the chunk's rows)
        static const bool g256Q8On = !(getenv("AF3_G256_Q8") && !atoi(getenv("AF3_G256_Q8")));
        g256K8 = g256Q8On && (D == 32 || D == 64) && MASK_ALL_ONES && !flashRegStaged() && !FLASH_QHI && fl90::use(n, rows);
        fl90::GATE_OUT = fl90::GateOut{};
        if (g256K8) { fl90::GATE_OUT.qs = scale * LOG2E; fl90::GATE_OUT.k8 = true; fl90::GATE_OUT.q8 = true; }
        const bool first = r0 == 0;
        const std::string bp = pre + ".pairBiasProjection";
        const std::string wbn = heads == 16 ? bp : concatColumns(bp + "~pad16", C, {{bp, heads, false}, {"", 16 - heads, false}});
        made = tri90::gridIn256(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), 4 * Wd, gateBias, qkvgOut, n,
                                first ? 0 : r0 * n, first ? pairs : prs, tr, Wh(wbn), first ? bias : nullptr, heads, stride,
                                tr && swapBias, first ? prs : SIZE_MAX, g256K8 ? (scale * LOG2E) : 0.f);
        if (!made) { fprintf(stderr, "grid attention: gin256 refused a chunk it had taken\n"); lfExit(1); }
      }
    }
    auto endG256K8 = [&]() {
      if (g256K8 && !fl90::GATE_OUT.att) { fprintf(stderr, "grid attention: gin256 wrote K8/Q8 but flash90 did not consume it\n"); lfExit(1); }
      if (g256K8) fl90::GATE_OUT = fl90::GateOut{};
    };
    if (!made) {
      if (i8In) {
        if constexpr (std::is_same_v<T, half>)
          gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;
            if (r0 == 0) {
              gi8::run<__nv_bfloat16, CW>(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), wq8, qkvgOut, raw, heads, n, tr,
                                          0, pairs, 0, prs, 4 * Wd);
              layBias();
            } else gi8::run<__nv_bfloat16, CW>(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), wq8, qkvgOut, nullptr, heads, n, tr,
                                             r0 * n, prs, r0 * n, r0 * n + prs, 4 * Wd);
            return 0; });
      } else linear<T, T>(act, qkvgOut, prs, C, 4 * Wd, qkvg);
      if (gateBias) addGateBiasK<T><<<blocks(prs * Wd), 256, 0, STREAM>>>(qkvgOut, gateBias, prs, Wd);
    }
    if constexpr (std::is_same_v<T, half>) {
      const float* m = MASK_ALL_ONES ? nullptr : mask;
      const bool trOut = tr && !RESIDUAL_UNTRANSPOSED && r0 == 0 && rows == (size_t)n;
      if (PAIR16 && !outBias && (!tr || RESIDUAL_UNTRANSPOSED || trOut)) {
        using B16 = __nv_bfloat16;
        B16* g16 = scratch<B16>("grid.gathered", prs * Wd);
        if (flashGrid2RDirect<B16>(qkvgOut, bias, stride, m, g16, n, heads, D, rows, scale, trOut)) {
          endG256K8();
          linear<B16, B16>(g16, reinterpret_cast<B16*>(pairRow(into(pair), r0 * n, C)), prs, Wd, C, pre + ".outputProjection", false, 1.f);
          continue;
        }
      }
      if (!PAIR16 && !outBias && trOut) {
        half* gh = scratch<half>("grid.gathered", prs * Wd);
        if (flashGrid2RDirect<half>(qkvgOut, bias, stride, m, gh, n, heads, D, rows, scale, true)) {
          endG256K8();
          linear<half, float>(gh, into(pair), prs, Wd, C, pre + ".outputProjection", false, 1.f);
          continue;
        }
      }
    }
    T* gathered = scratch<T>("grid.gathered", prs * Wd);
    flashGrid<T>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D,
                 r0, rows, tr, scale);       // (no mask when every token is real: the unmasked kernel)
    endG256K8();
    if (!tr && !outBias) {
      linearIntoPairRows<T>(gathered, into(pair), r0 * n, prs, Wd, C, pre + ".outputProjection");
      continue;
    }
    if (tr && !outBias && RESIDUAL_UNTRANSPOSED) {
      // the residual kept untransposed (the parallel pair block's): added at the rows' own positions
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
        T* o16 = scratch<T>("grid.out16", prs * C);
        linear<T, T>(gathered, o16, prs, Wd, C, pre + ".outputProjection");
        addGridK<__nv_bfloat16, T><<<blocks((C & 7) == 0 ? prs * C / 8 : prs * C / 4), 256, 0, STREAM>>>(into(pair), o16, n, C, r0, rows, tr);
        continue;
      }
    }
    float* o = scratch<float>("grid.out", prs * C);
    linear<T, float>(gathered, o, prs, Wd, C, pre + ".outputProjection");
    if (outBias) addBiasK<<<blocks(prs * C), 256, 0, STREAM>>>(o, outBias, prs, C);
    WITH_PAIR_T(addGridK<PT, float><<<blocks(prs * C / 4), 256, 0, STREAM>>>(into(pair), o, n, C, r0, rows, tr && !RESIDUAL_UNTRANSPOSED));
  }
  if (mg::splitting(pair)) mg::exchange(tr && !RESIDUAL_UNTRANSPOSED, n, C, PAIR16 ? 2 : 4, n, 1);
}

// Whether a pairformer stack can hold its pair in bf16 (PAIR16): every update it would run has a bf16 form - the
// 128-channel fused triangle (or, where that does not fit, the streaming one from FUSED_WIDE_MIN_TOKENS), the fused
// grid attention and the fused transition - and nothing takes the big-input or parallel paths (the f32 pair's arm on
// the fast path removed in 40aeaf6: --exact is the f32 path)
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
  // (a grid attention with biases - rf3's gating query and output projection - runs the unfused kernels, which take a
  // bf16 pair as the wide tracks' do: the output bias is added in f32 and the sum laid into the pair by addGridK<PT>)
  const bool biased = hasW(A + ".gatingQueryBias") || hasW(A + ".outputProjectionBias");
  bool grid = biased || (gridFusedFits() &&
              (int)M.meta(A + ".heads") * (int)M.meta(A + ".dimension") == 128 && (int)M.meta(A + ".heads") <= 16);
  int I = (int)(lenW(B0 + ".pairTransition.transition1") / (2 * (size_t)C));
  bool tr = fitsSmem((size_t)16 * 4 * 2 * (128 + 8) * 2 + 2 * ftStage<128, 16>()) && I % 16 == 0;
  return (narrow || wide) && grid && tr;
}
// The five pair updates of a pairformer/MSA/template block, in AF3's order.
// releaseBetween: each update's scratch given back before the next (the template stack on a card short of room,
// where the triangle's whole-form buffers - 1.8 GB at 1530 tokens - otherwise sat beside the grid attention's) -
// cheap since the scratch pool hands the triangle's pages to the grid attention (common.cuh, scratchPool)
template <class T>
void pairUpdates(float* pair, const float* mask, int n, int C, const std::string& pre, bool swap,
                 bool divide, int transitionFactor, bool releaseBetween = false) {
  triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationOutgoing", true, divide); stage("tri.out");
  triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationIncoming", false, divide); stage("tri.in");
  if (releaseBetween) releaseScratch({ "tri.", "trib." });
  // (Mol-1's PairMixer blocks carry no triangle attention, and run without it)
  bool transDone = false;
  if (M.has(pre + ".pairAttention1.heads")) {
    int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention1", false, swap); stage("grid.row");
    if constexpr (std::is_same_v<T, half>) {
      const std::string trP = pre + ".pairTransition";
      if (!mg::splitting(pair) && PAIR16 && C == 128 && !RESIDUAL_INTO && hasW(trP + ".transition1") &&
          lenW(trP + ".transition1") == (size_t)2 * 128 * 512) {
        gout90::FUSE_TRANS = { true, false, false, 0, W(trP + ".inputLayerNormScale"), W(trP + ".inputLayerNormOffset"),
                               nullptr, nullptr, Wh(trP + ".transition1"), Wh(trP + ".transition2") };
      }
    }
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention2", true, swap); stage("grid.col");
    transDone = gout90::FUSE_TRANS.doneRows == (size_t)n * n;
    if (gout90::FUSE_TRANS.doneRows && !transDone) { fprintf(stderr, "pairUpdates: partial goutTrans90 fusion\n"); lfExit(1); }
    gout90::FUSE_TRANS = {};
    if (releaseBetween) releaseScratch({ "grid." });
  }
  if (!transDone) {
    if (mg::splitting(pair)) {       // (multi-GPU: this rank's rows, then the others')
      int lo, hi; mg::myShare(pair, n, 1, lo, hi);
      transition<T>(pairRow(pair, (size_t)lo * n, C), (size_t)(hi - lo) * n, C, transitionFactor, pre + ".pairTransition");
      mg::exchange(false, n, C, PAIR16 ? 2 : 4, n, 1);
    } else transition<T>(pair, (size_t)n * n, C, transitionFactor, pre + ".pairTransition");
  }
  stage("transition");
  if (releaseBetween) releaseScratch({ "tr." });
}
