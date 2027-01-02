// The full ESMFold2's MSA encoder with its alignment track and its pair in bf16, on the default path where the trunk's pair is bf16 too
// (ef2Pair16): the pair blocks run the trunk's own fused kernels where the f32 pair ran the unfused ones, and every 16-bit sum is
// f32 inside its product. WARP's opus-55-opt-h100 (322a836c, c155e241, a443e133), without its reuse of buffers across passes and its
// 114-SM input kernel. Off: --define=LF_EF2_MSA_BF16=0
#pragma once
#include "../../af3/src/kshard.h"
#include "opm90.cuh"
#if defined(LF_EF2_MAIN_TU)
#include "tc5ef2opm.cuh"
#include "tc5ef2pwa.cuh"
#endif
#ifndef LF_TC5_EF2_PWA_HERE   // (cf-msap reads this file without the kernel)
#define LF_TC5_EF2_PWA_HERE 0
#endif
#ifndef LF_EF2_OPM_DIRECT80
#define LF_EF2_OPM_DIRECT80 0
#endif
#if LF_EF2_OPM_DIRECT80 && defined(LF_EF2_MAIN_TU)
#include "opm_direct80.cuh"
#endif
#ifndef LF_EF2_MSA_BF16
#define LF_EF2_MSA_BF16 1
#endif
// z_init bf16 from its sum to the recycle, made once a fold and not once a pass, and a pass's rows sent up while the pass before runs
// (msa.cuh, encodePass). The same bytes. Off: --define=LF_EF2_ZI16=0
#ifndef LF_EF2_ZI16
#define LF_EF2_ZI16 1
#endif
#ifndef LF_EF2_MSA_RESIDENT
#define LF_EF2_MSA_RESIDENT 0
#endif
#if LF_EF2_MSA_RESIDENT != 0 && LF_EF2_MSA_RESIDENT != 1
#error "LF_EF2_MSA_RESIDENT must be 0 or 1"
#endif
#ifndef LF_EF2_MSA_PWA_CHUNK
#define LF_EF2_MSA_PWA_CHUNK 0
#endif
#if LF_EF2_MSA_PWA_CHUNK != 0 && LF_EF2_MSA_PWA_CHUNK != 1
#error "LF_EF2_MSA_PWA_CHUNK must be 0 or 1"
#endif
#include "opmin90.h"
namespace msa16 {
using B16 = __nv_bfloat16;
inline bool on(int T, int C, int Cm, bool deterministic) {
  const int Hh = (int)M.meta("meta/opmHidden"), d = (int)M.meta("meta/msaHeadWidth"), Wd = (int)M.meta("meta/msaHeads") * d;
  return LF_EF2_MSA_BF16 && !deterministic && msaUseF16() && C == 256 && Cm == 128 && Hh == 32 && (d == 16 || d == 32) && (Wd & 7) == 0 &&
         fitsSmem(PH_SMEM) && ef2Pair16(T, C) && (size_t)T * T * Hh * (Hh >> 3) < (1ull << 32);
}
// the embedded rows, four channels a thread
__global__ void msaEmbedEf2Bf16V(const int* __restrict__ rows, const float* __restrict__ del, const float* __restrict__ mask,
                                 const float* __restrict__ E, const float* __restrict__ fromInputs,
                                 __nv_bfloat16* __restrict__ m, size_t count, int T, int C)
#if LF_OWN(0)
{
  const unsigned C4 = (unsigned)C >> 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C4) return;
  const unsigned c4 = (unsigned)(t % C4);
  const size_t row = t / C4;
  const int token = (int)(row % T);
  const float d = __ldg(del + row);
  float4 v = __ldg(mask + row) > 0.f
      ? __ldg(reinterpret_cast<const float4*>(E) + (size_t)__ldg(rows + row) * C4 + c4)
      : make_float4(0.f, 0.f, 0.f, 0.f);
  if (d > 0.f) {
    const float4 e33 = __ldg(reinterpret_cast<const float4*>(E) + (size_t)33 * C4 + c4);
    v.x += e33.x; v.y += e33.y; v.z += e33.z; v.w += e33.w;
  }
  if (d != 0.f) {
    const float s34 = 1.57079632679489662f * atanf(d / 3.f);
    const float4 e34 = __ldg(reinterpret_cast<const float4*>(E) + (size_t)34 * C4 + c4);
    v.x = fmaf(s34, e34.x, v.x); v.y = fmaf(s34, e34.y, v.y);
    v.z = fmaf(s34, e34.z, v.z); v.w = fmaf(s34, e34.w, v.w);
  }
  const float4 fi = __ldg(reinterpret_cast<const float4*>(fromInputs) + (size_t)token * C4 + c4);
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x + fi.x, v.y + fi.y);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z + fi.z, v.w + fi.w);
  reinterpret_cast<uint2*>(m)[t] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}
#else
;
#endif
#if LF_EF2_MSA_RESIDENT
// Indirect gather from the resident full alignment via per-(chain, slot) source indices (256 B aligned).
__global__ void msaEmbedEf2Bf16IndirectV(const int* __restrict__ rows, const float* __restrict__ del, const float* __restrict__ mask,
                                         const float* __restrict__ E, const float* __restrict__ fromInputs,
                                         __nv_bfloat16* __restrict__ m, size_t count, int T, int C,
                                         const int* __restrict__ chain, const int* __restrict__ source, int S)
#if LF_OWN(0)
{
  const unsigned C4 = (unsigned)C >> 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C4) return;
  const unsigned c4 = (unsigned)(t % C4);
  const size_t row = t / C4;
  const int token = (int)(row % T);
  const int slot = (int)(row / T);
  const size_t src = (size_t)__ldg(source + (size_t)__ldg(chain + token) * S + slot) * T + token;
  const float d = __ldg(del + src);
  float4 v = __ldg(mask + row) > 0.f
      ? __ldg(reinterpret_cast<const float4*>(E) + (size_t)__ldg(rows + src) * C4 + c4)
      : make_float4(0.f, 0.f, 0.f, 0.f);
  if (d > 0.f) {
    const float4 e33 = __ldg(reinterpret_cast<const float4*>(E) + (size_t)33 * C4 + c4);
    v.x += e33.x; v.y += e33.y; v.z += e33.z; v.w += e33.w;
  }
  if (d != 0.f) {
    const float s34 = 1.57079632679489662f * atanf(d / 3.f);
    const float4 e34 = __ldg(reinterpret_cast<const float4*>(E) + (size_t)34 * C4 + c4);
    v.x = fmaf(s34, e34.x, v.x); v.y = fmaf(s34, e34.y, v.y);
    v.z = fmaf(s34, e34.z, v.z); v.w = fmaf(s34, e34.w, v.w);
  }
  const float4 fi = __ldg(reinterpret_cast<const float4*>(fromInputs) + (size_t)token * C4 + c4);
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x + fi.x, v.y + fi.y);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z + fi.z, v.w + fi.w);
  reinterpret_cast<uint2*>(m)[t] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}
#else
;
#endif
#endif
// a weight in bf16, made once
inline const __nv_bfloat16* Fbf(const std::string& name) {
  static std::map<const float*, __nv_bfloat16*> copies;
  static const bool hook = (FORGET_HOOKS.push_back([] { copies.clear(); }), true);
  (void)hook;
  const float* f = F(name);
  auto it = copies.find(f);
  if (it != copies.end()) return it->second;
  const size_t n = M.len("f/" + name);
  __nv_bfloat16* b = wpool<__nv_bfloat16>(n);
  ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(f, b, n);
  return copies[f] = b;
}
// the projection's rows [a | b] masked and split, 16 bytes a thread
__global__ void opmSplitHV(const half* __restrict__ x, const float* __restrict__ mask,
                           half* __restrict__ a, half* __restrict__ b, size_t rows, int Hh)
#if LF_OWN(0)
{
  const unsigned H4 = (unsigned)Hh >> 2;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * H4) return;
  const size_t r = t / H4; const unsigned c4 = (unsigned)(t % H4);
  const float k = __ldg(mask + r);
  const __half2 hk = __float2half2_rn(k);
  const uint2 av = reinterpret_cast<const uint2*>(x)[r * 2 * H4 + c4];
  const uint2 bv = reinterpret_cast<const uint2*>(x)[r * 2 * H4 + H4 + c4];
  const __half2 a0 = __hmul2(*reinterpret_cast<const __half2*>(&av.x), hk);
  const __half2 a1 = __hmul2(*reinterpret_cast<const __half2*>(&av.y), hk);
  const __half2 b0 = __hmul2(*reinterpret_cast<const __half2*>(&bv.x), hk);
  const __half2 b1 = __hmul2(*reinterpret_cast<const __half2*>(&bv.y), hk);
  reinterpret_cast<uint2*>(a)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1));
  reinterpret_cast<uint2*>(b)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&b0), *reinterpret_cast<const unsigned*>(&b1));
}
#else
;
#endif
// P [(i, c)][(j, e)] -> [(i, j)][(c, e)]
__global__ void opmPermuteEf2HH(const half* __restrict__ P, half* __restrict__ Pp, int bi, int T, int Hh)
#if LF_OWN(0)
{
  const unsigned H8 = (unsigned)Hh >> 3;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * Hh * H8) return;
  const unsigned e8 = t % H8; unsigned r = t / H8; const unsigned c = r % Hh; r /= Hh; const unsigned j = r % T, i = r / T;
  reinterpret_cast<uint4*>(Pp)[t] = reinterpret_cast<const uint4*>(P)[(((size_t)i * Hh + c) * T + j) * H8 + e8];
}
#else
;
#endif
// pair[(i0 + i) j] += (X * scale + b) / max(count, 1)
__global__ void opmAddClampedBf16HV(__nv_bfloat16* __restrict__ pair, const half* __restrict__ X,
                                    const float* __restrict__ b, const float* __restrict__ count,
                                    int i0, int bi, int T, int C, float scale,
                                    const half* __restrict__ Pp, const half* __restrict__ W, int depth)
#if LF_OWN(0)
{
  const unsigned C4 = (unsigned)C >> 2;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)bi * T * C4) return;
  const unsigned c4 = t % C4, ij = t / C4;
  const size_t at = (size_t)i0 * T + ij;
  const float inv = 1.f / fmaxf(__ldg(count + at), 1.f);
  const uint2 xraw = reinterpret_cast<const uint2*>(X)[t];
  float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xraw.x));
  float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xraw.y));
  // Lt writes half X. A finite dot product can overflow before normalization.
  // Recover only affected lanes from the same two operands, preserving finite X.
  // Pp and X are chunk-local, unlike pair and count (which include i0).
  auto recover = [&](float v, unsigned lane) {
    if ((__float_as_uint(v) & 0x7fffffffu) < 0x7f800000u) return v;
    const half* row = Pp + (size_t)ij * depth;
    const half* col = W + 4 * c4 + lane;
    float x = 0.f;
    #pragma unroll 1
    for (int k = 0; k < depth; ++k)
      x = __fmaf_rn(__half2float(row[k]), __half2float(col[(size_t)k * C]), x);
    return x;
  };
  x01.x = recover(x01.x, 0);
  x01.y = recover(x01.y, 1);
  x23.x = recover(x23.x, 2);
  x23.y = recover(x23.y, 3);
  const float4 bv = __ldg(reinterpret_cast<const float4*>(b) + c4);
  const uint2 raw = reinterpret_cast<const uint2*>(pair)[at * C4 + c4];
  const float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  const __nv_bfloat162 b01 = __floats2bfloat162_rn(p01.x + (x01.x * scale + bv.x) * inv, p01.y + (x01.y * scale + bv.y) * inv);
  const __nv_bfloat162 b23 = __floats2bfloat162_rn(p23.x + (x23.x * scale + bv.z) * inv, p23.y + (x23.y * scale + bv.w) * inv);
  reinterpret_cast<uint2*>(pair)[at * C4 + c4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
}
#else
;
#endif
// Transpose + mask + e4m3 quantize for FP8 OPM contraction (S % 16 == 0, Hh % 4 == 0):
// x [S][T][2*Hh] -> a8 [T*Hh][S], b8 [T*Hh][S] (e4m3 to 448, unscaled)
__global__ void opmSplitE4TK(const half* __restrict__ x, const float* __restrict__ mask,
                             uint8_t* __restrict__ a8, uint8_t* __restrict__ b8, int S, int T, int Hh)
#if LF_OWN(0)
{
  __shared__ uint8_t sA[32][33], sB[32][33];
  const int s0 = (int)blockIdx.x * 32, th0 = (int)blockIdx.y * 32;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int TH = T * Hh;
  const int thIn = th0 + tx;
  const int tIn = thIn / Hh, cIn = thIn - tIn * Hh;
#pragma unroll
  for (int ry = ty; ry < 32; ry += 8) {
    const int s = s0 + ry;
    uint8_t va = 0, vb = 0;
    if (s < S && thIn < TH) {
      const float k = __ldg(mask + (size_t)s * T + tIn);
      const size_t base = ((size_t)s * T + tIn) * (2 * Hh) + cIn;
      const __nv_fp8_e4m3 ea(__half2float(__ldg(x + base)) * k);
      const __nv_fp8_e4m3 eb(__half2float(__ldg(x + base + Hh)) * k);
      va = ea.__x; vb = eb.__x;
    }
    sA[ry][tx] = va; sB[ry][tx] = vb;
  }
  __syncthreads();
  const int sOut = s0 + tx;
  if (sOut < S) {
#pragma unroll
    for (int cy = ty; cy < 32; cy += 8) {
      const int thOut = th0 + cy;
      if (thOut < TH) {
        const size_t at = (size_t)thOut * S + sOut;
        a8[at] = sA[tx][cy];
        b8[at] = sB[tx][cy];
      }
    }
  }
}
#else
;
#endif

// pair += outer product mean of m: sum over the alignment of a[s i c] b[s j e], projected. Hopper reads the product where the GEMM left it
// and projects, corrects and adds in one kernel (opm90); under --fp8 there (and where the depth is a multiple of 16) a and b are e4m3
// (base: the pair read, where it is not the one written)
#ifndef LF_EF2_OPM_IN_FUSE
#define LF_EF2_OPM_IN_FUSE 1
#endif
#if LF_EF2_OPM_IN_FUSE != 0 && LF_EF2_OPM_IN_FUSE != 1
#error "LF_EF2_OPM_IN_FUSE must be 0 or 1"
#elif LF_EF2_OPM_IN_FUSE && defined(LF_EF2_MAIN_TU)
#include "opm_in_fuse.cuh"
#endif
#if LF_EF2_OPMIN90 && defined(LF_EF2_MAIN_TU)
inline bool runOpmIn90(const B16* m, const float* mask, void* a, void* b, int S, int T, int Cm, int Hh,
                       const std::string& Bn, bool e8) {
  if (!(hopperKernels() && Cm == 128 && Hh == 32 && S >= 32 && T >= 16)) return false;
  if (e8 && (S & 15) != 0) return false;
  const float* Wproj = F(Bn + "projection");
  static LF_TLS std::map<const float*, half*> packed;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  half* wsw = nullptr;
  auto it = packed.find(Wproj);
  if (it != packed.end()) {
    wsw = it->second;
  } else {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(STREAM, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return false;
    }
    if (!opmin90::available(STREAM)) return false;
    wsw = wpool<half>(128 * 64);
    if (!opmin90::packW(Wproj, wsw, STREAM)) return false;
    packed.emplace(Wproj, wsw);
  }
  const float *sc = F(Bn + "normScale"), *of = F(Bn + "normOffset");
  return e8 ? opmin90::launchE8(m, sc, of, mask, wsw, static_cast<uint8_t*>(a), static_cast<uint8_t*>(b), S, T, 1.f, STREAM)
            : opmin90::launchF16(m, sc, of, mask, wsw, static_cast<half*>(a), static_cast<half*>(b), S, T, 1.f, STREAM);
}
#endif
// Preserve source locations in disabled builds, including __LINE__ in CK and CB below.
#line 158
inline void outerProductMean(B16* pair, const B16* base, const B16* m, const float* mask, const float* count, int S, int T, int Cm, int C, const std::string& Bn) {
  const int Hh = (int)M.meta("meta/opmHidden");
  const size_t rows = (size_t)S * T;
#if (LF_EF2_OPM_IN_FUSE || LF_EF2_OPMIN90) && defined(LF_EF2_MAIN_TU)
  const bool e8 = (fp8TriHopper() || fp8Tensor()) && (S & 15) == 0;
  half *a = nullptr, *b = nullptr; uint8_t *a8 = nullptr, *b8 = nullptr;
  if (e8) {
    a8 = scratch<uint8_t>("msa.opma8", rows * Hh); b8 = scratch<uint8_t>("msa.opmb8", rows * Hh);
  } else {
    a = scratch<half>("msa.opmah", rows * Hh); b = scratch<half>("msa.opmbh", rows * Hh);
  }
#if LF_EF2_OPMIN90
  bool fused = e8 ? runOpmIn90(m, mask, a8, b8, S, T, Cm, Hh, Bn, true)
                  : runOpmIn90(m, mask, a, b, S, T, Cm, Hh, Bn, false);
#if LF_EF2_OPM_IN_FUSE
  if (!fused) {
    fused = e8 ? opm_in_fuse::run<true>(m, mask, a8, b8, S, T, Cm, Hh, Bn)
               : opm_in_fuse::run<false>(m, mask, a, b, S, T, Cm, Hh, Bn);
  }
#endif
#else
  const bool fused = e8 ? opm_in_fuse::run<true>(m, mask, a8, b8, S, T, Cm, Hh, Bn)
                        : opm_in_fuse::run<false>(m, mask, a, b, S, T, Cm, Hh, Bn);
#endif
  if (!fused) {
    half* lnh = scratch<half>("msa.lnh", rows * Cm);
    layerNormVK<128, B16, half><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(m, lnh, rows, F(Bn + "normScale"), F(Bn + "normOffset"));
    half* xh = scratch<half>("msa.opmxh", rows * 2 * Hh);
    ltGemm(lnh, Fh(Bn + "projection"), xh, true, rows, Cm, 2 * Hh, nullptr, false, 0.f);
    if (e8) opmSplitE4TK<<<dim3((unsigned)((S + 31) / 32), (unsigned)((T * Hh + 31) / 32)), dim3(32, 8), 0, STREAM>>>(xh, mask, a8, b8, S, T, Hh);
    else opmSplitHV<<<blocks(rows * (Hh >> 2)), 256, 0, STREAM>>>(xh, mask, a, b, rows, Hh);
  }
#else
#line 161
  half* lnh = scratch<half>("msa.lnh", rows * Cm);
  layerNormVK<128, B16, half><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(m, lnh, rows, F(Bn + "normScale"), F(Bn + "normOffset"));
  half* xh = scratch<half>("msa.opmxh", rows * 2 * Hh);
  ltGemm(lnh, Fh(Bn + "projection"), xh, true, rows, Cm, 2 * Hh, nullptr, false, 0.f);
  const bool e8 = (fp8TriHopper() || fp8Tensor()) && (S & 15) == 0;
  half *a = nullptr, *b = nullptr; uint8_t *a8 = nullptr, *b8 = nullptr;
  if (e8) {
    a8 = scratch<uint8_t>("msa.opma8", rows * Hh); b8 = scratch<uint8_t>("msa.opmb8", rows * Hh);
    opmSplitE4TK<<<dim3((unsigned)((S + 31) / 32), (unsigned)((T * Hh + 31) / 32)), dim3(32, 8), 0, STREAM>>>(xh, mask, a8, b8, S, T, Hh);
  } else {
    a = scratch<half>("msa.opmah", rows * Hh); b = scratch<half>("msa.opmbh", rows * Hh);
    opmSplitHV<<<blocks(rows * (Hh >> 2)), 256, 0, STREAM>>>(xh, mask, a, b, rows, Hh);
  }
#endif
#line 174
  const bool direct = T >= 128 && hopperKernels();
  const size_t per = (size_t)T * (direct ? (size_t)Hh * Hh : (size_t)(2 * Hh * Hh + C)) * 2;        // a query row's products (and update)
  const int Bi = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 20) / per));
#if (LF_EF2_OPM_DIRECT80 || LF_TC5_EF2_OPM) && defined(LF_EF2_MAIN_TU)
  // Keep the non-Hopper contraction shapes. Check the actual P address before dropping either temporary or the copy.
  half* P = scratch<half>("msa.opmPh", (size_t)Bi * T * Hh * Hh);
  bool separate = !direct;
#if LF_TC5_EF2_OPM
  const float* b5 = direct ? nullptr : F(Bn + "outputBias");
  const CUtensorMap* w5 = nullptr;
  if (!direct) {
    const half* w = Fh(Bn + "output");
    CK(cudaGetLastError());
    static LF_TLS tc5ef2opm::Cache cache;
    w5 = tc5ef2opm::prepare(cache, P, w, b5, count, base, pair, S, T, C, Hh, Bi, STREAM);
    if (w5) {
      static LF_TLS const bool hooked = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
      (void)hooked;
      separate = false;
    }
  }
#endif
#if LF_EF2_OPM_DIRECT80
  const bool candidate = separate && opm_direct80::eligible(S, T, C, Hh, Bi);
  const half* w80 = candidate ? Fh(Bn + "output") : nullptr;
  const float* b80 = candidate ? F(Bn + "outputBias") : nullptr;
  const bool use80 = candidate && opm_direct80::aligned(P, w80, b80, count, base, pair);
  if (use80) separate = false;
#endif
  if (separate && base != pair) CK(cudaMemcpyAsync(pair, base, (size_t)T * T * C * 2, cudaMemcpyDeviceToDevice, STREAM));
#else
  const bool separate = !direct;
  if (!direct && base != pair) CK(cudaMemcpyAsync(pair, base, (size_t)T * T * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  half* P = scratch<half>("msa.opmPh", (size_t)Bi * T * Hh * Hh);
#endif
  half* Pp = separate ? scratch<half>("msa.opmPph", (size_t)Bi * T * Hh * Hh) : nullptr;
  half* X = separate ? scratch<half>("msa.opmXh", (size_t)Bi * T * C) : nullptr;
  const float invS = 1.f / (float)S, scale = (float)S, zero = 0.f;      // (P by 1 / S: O(1) in f16 however deep the alignment)
  for (int i0 = 0; i0 < T; i0 += Bi) {
    const int bi = std::min(Bi, T - i0); const size_t at = (size_t)i0 * T;
    if (e8) fp8GemmTN(T * Hh, bi * Hh, S, invS, b8, S, 0, a8 + (size_t)i0 * Hh * S, S, 0, P, T * Hh, 0, 1, CUDA_R_16F);
    else CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, T * Hh, bi * Hh, S, &invS, b, CUDA_R_16F, T * Hh, a + (size_t)i0 * Hh, CUDA_R_16F, T * Hh,
                         &zero, P, CUDA_R_16F, T * Hh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (direct) { opm90::run(P, Fh(Bn + "output"), pair + at * C, F(Bn + "outputBias"), count + at, bi, T, scale,
                             base == pair ? nullptr : const_cast<B16*>(base) + at * C); continue; }
#if LF_TC5_EF2_OPM && defined(LF_EF2_MAIN_TU)
    if (w5) {
      CK(tc5ef2opm::launch(*w5, P, b5, count + at, base + at * C, pair + at * C, bi, T, scale, STREAM));
      continue;
    }
#endif
#if LF_EF2_OPM_DIRECT80 && defined(LF_EF2_MAIN_TU)
    if (use80) {
      opm_direct80::run(P, w80, b80, count + at, base + at * C, pair + at * C, bi, T, scale);
      continue;
    }
#endif
    opmPermuteEf2HH<<<blocks((size_t)bi * T * Hh * (Hh >> 3)), 256, 0, STREAM>>>(P, Pp, bi, T, Hh);
    const half* wOut = Fh(Bn + "output");
    ltGemm(Pp, wOut, X, true, (size_t)bi * T, Hh * Hh, C, nullptr, false, 0.f);
    opmAddClampedBf16HV<<<blocks((size_t)bi * T * (C >> 2)), 256, 0, STREAM>>>(
        pair, X, F(Bn + "outputBias"), count, i0, bi, T, C, scale, Pp, wOut, Hh * Hh);
  }
}
#ifndef LF_EF2_PWA_PAIR_FUSE
#define LF_EF2_PWA_PAIR_FUSE 0
#endif
#if LF_EF2_PWA_PAIR_FUSE < 0 || LF_EF2_PWA_PAIR_FUSE > 1
#error "LF_EF2_PWA_PAIR_FUSE must be 0 or 1"
#endif
#if LF_EF2_PWA_PAIR_FUSE && defined(LF_EF2_MAIN_TU)
#include "pwa_pair_fuse.cuh"
#define LF_EF2_PWA_PAIR_HERE 1
#else
#define LF_EF2_PWA_PAIR_HERE 0
#endif
#if LF_EF2_PWA90_HERE
inline CUtensorMap pwaPlanes(half* p, size_t rows, int nPad, int box) {
  CUtensorMap m; const cuuint64_t dims[2] = { (cuuint64_t)nPad, rows }, strides[1] = { (cuuint64_t)nPad * 2 };
  const cuuint32_t boxes[2] = { 64, (cuuint32_t)box }, elem[2] = { 1, 1 };
  const CUresult r = tc5a::encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, p, dims, strides, boxes, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "pass90: cuTensorMapEncodeTiled %d\n", (int)r); lfExit(1); }
  return m;
}
// (w: the softmax, [8 heads][T][T] f32)
#if LF_EF2_PWA_PAIR_HERE
inline void averageHopper(B16* m, const float* w, int S, int T, const std::string& Bn, half* wh = nullptr) {
#else
inline void averageHopper(B16* m, const float* w, int S, int T, const std::string& Bn) {
#endif
  struct Packed { half *v, *g, *out; };
  static std::map<const float*, Packed> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  const float* value = F(Bn + "value");
  auto it = packed.find(value);
  if (it == packed.end()) {
    Packed p{ wpool<half>(128 * 128), wpool<half>(128 * 128), wpool<half>(128 * 128) };
    pass90::pack(value, F(Bn + "gate"), F(Bn + "output"), p.v, p.g, p.out, STREAM);
    it = packed.emplace(value, p).first;
  }
  const pass90::Weights W{ F(Bn + "normScale"), F(Bn + "normOffset"), it->second.v, it->second.g, it->second.out };
  const int nPad = (T + 63) / 64 * 64;
#if LF_EF2_PWA_PAIR_HERE
  if (!wh) {
    wh = scratch<half>("msa.hw", (size_t)8 * T * nPad);
#else
  half* wh = scratch<half>("msa.hw", (size_t)8 * T * nPad);
#endif
    pwaWeightsHK<<<blocks((size_t)8 * T * nPad), 256, 0, STREAM>>>(w, wh, T, nPad, (size_t)8 * T);
#if LF_EF2_PWA_PAIR_HERE
  }
#endif
  size_t pwaCap = (size_t)256 << 20;
#if LF_EF2_MSA_PWA_CHUNK && defined(LF_EF2_MAIN_TU)
  if ((size_t)S * (size_t)nPad * 256 > pwaCap) {
    const size_t want = std::min((size_t)512 << 20, (size_t)S * (size_t)nPad * 256);
    if (roomFor(3 * want + ((size_t)512 << 20), { "msa.hv", "msa.hvg", "msa.hout" })) pwaCap = want;
  }
#endif
  const int most = std::max(64, (int)(pwaCap / ((size_t)nPad * 256) / 8 * 8));      // 256 MB a buffer: larger chunks are no slower
  const int chunks = (S + most - 1) / most, Sc = std::min(S, ((S + chunks - 1) / chunks + 7) / 8 * 8);
  half *v = scratch<half>("msa.hv", (size_t)Sc * nPad * 128), *sig = scratch<half>("msa.hvg", (size_t)Sc * T * 128),
       *out = scratch<half>("msa.hout", (size_t)Sc * T * 128);
  const CUtensorMap tmW = pwaPlanes(wh, (size_t)8 * T, nPad, pass90::wide(T) ? 256 : 128);
  for (int s0 = 0; s0 < S; s0 += Sc) {
    const int sc = std::min(Sc, S - s0);
    pass90::run(m + (size_t)s0 * T * 128, W, tmW, pwaPlanes(v, (size_t)8 * (sc / 2) * 32, nPad, 128), v, sig, out, sc, T, nPad, STREAM);
  }
}
#endif
#ifndef LF_EF2_PWA_VG_FUSE
#define LF_EF2_PWA_VG_FUSE 0
#endif
#if LF_EF2_PWA_VG_FUSE != 0 && LF_EF2_PWA_VG_FUSE != 1
#error "LF_EF2_PWA_VG_FUSE must be 0 or 1"
#elif LF_EF2_PWA_VG_FUSE && defined(LF_EF2_MAIN_TU)
#include "pwa_vg_fuse.cuh"
#endif
// Preserve the original diagnostic locations when the projection is disabled.
#line 273
// m += each head's softmax over the pair averaging the row's values, gated
inline void pairWeightedAveraging(B16* m, const B16* pair, int S, int T, int Cm, int C, const std::string& Bn) {
  const int heads = (int)M.meta("meta/msaHeads"), d = (int)M.meta("meta/msaHeadWidth"), Wd = heads * d;
  const size_t rows = (size_t)S * T, P = (size_t)T * T;
#if LF_EF2_PWA90_HERE
  const bool hopper = hopperKernels() && heads == 8 && d == 16 && Cm == 128 && (S & 1) == 0 && S >= 32 && T >= 64;
#else
  constexpr bool hopper = false;
#endif
#if (LF_TC5_EF2_PWA_HERE || LF_EF2_PWA_VG_FUSE) && defined(LF_EF2_MAIN_TU)
  if (S <= 0 || T <= 0) return;
#else
#line 282
  half* lnh = hopper ? nullptr : scratch<half>("msa.lnh", rows * Cm);
  if (!hopper) layerNormVK<128, B16, half><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(m, lnh, rows, F(Bn + "normScale"), F(Bn + "normOffset"));
#endif
#line 284
#if LF_EF2_PWA_PAIR_HERE
  half* wh = pwa_pair::weights(pair, T, C, heads, hopper, Bn);
#if LF_EF2_PWA90_HERE
  if (wh && hopper) { averageHopper(m, nullptr, S, T, Bn, wh); return; }
#endif
  const int Tp = (T + 7) / 8 * 8;
  if (!wh) {
#endif
    float* flat = scratch<float>("msa.flat", P * heads);
    const size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (2 * (size_t)C));
    half* pn = scratch<half>("msa.hpln", chunk * C);
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      const size_t r = std::min(chunk, P - r0);
      layerNormVK<256, B16, half><<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(pair + r0 * C, pn, r, F(Bn + "pairNormScale"), F(Bn + "pairNormOffset"));
      ltGemm(pn, Fh(Bn + "pairLogits"), flat + r0 * heads, false, r, C, heads, nullptr, false, 0.f);
    }
    float* w = scratch<float>("msa.w", (size_t)heads * P);
    pwaSoftmaxK<<<(unsigned)(heads * T), 128, 0, STREAM>>>(flat, w, T, heads);
#if LF_EF2_PWA90_HERE
    if (hopper) { averageHopper(m, w, S, T, Bn); return; }
#endif
#if LF_EF2_PWA_PAIR_HERE
    wh = scratch<half>("msa.hw", (size_t)heads * T * Tp);
#else
  const int Tp = (T + 7) / 8 * 8;
  half* wh = scratch<half>("msa.hw", (size_t)heads * T * Tp);
#endif
    pwaWeightsHK<<<blocks((size_t)heads * T * Tp), 256, 0, STREAM>>>(w, wh, T, Tp, (size_t)heads * T);
#if LF_EF2_PWA_PAIR_HERE
  }
#endif
#undef LF_EF2_PWA_PAIR_HERE
// Keep the original __LINE__ values in the cuBLAS checks below.
#line 276
  const int Sc = (int)std::max<size_t>(1, std::min<size_t>(std::min(S, 256), ((size_t)128 << 20) / ((size_t)T * 2 * Wd * 2)));   // sequences a time
  half* vg = scratch<half>("msa.hvg", (size_t)Sc * T * 2 * Wd);
  B16* v = scratch<B16>("msa.hv", (size_t)Sc * T * Wd);
  const half* Wvg = Wh(concatColumns("f/" + Bn + "valueGate~", Cm, {{"f/" + Bn + "value", Wd, false}, {"f/" + Bn + "gate", Wd, false}}));
#if (LF_TC5_EF2_PWA_HERE || LF_EF2_PWA_VG_FUSE) && defined(LF_EF2_MAIN_TU)
  // Decide once with the actual buffers and the largest chunk, before any residual updates to m.
  const float *scale = F(Bn + "normScale"), *offset = F(Bn + "normOffset");
#if LF_TC5_EF2_PWA_HERE
  const tc5ef2pwa::Buffers buffers{m, scale, offset, Wvg, vg};
  const unsigned clusters = tc5ef2pwa::prepare(buffers, hopper, S, T, Sc, Cm, Wd, heads, d, STREAM);
#else
  constexpr unsigned clusters = 0;
#endif
#if LF_EF2_PWA_VG_FUSE
  const unsigned vgCap = clusters ? 0 : pwa_vg::gridCap(hopper, S, T, Cm, Wd, (size_t)Sc * T, m, scale, offset, Wvg, vg);
#else
  constexpr unsigned vgCap = 0;
#endif
  half* lnh = nullptr;
  if (!clusters && !vgCap) {
    lnh = scratch<half>("msa.lnh", rows * Cm);
    layerNormVK<128, B16, half><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(m, lnh, rows, scale, offset);
  }
#endif
#line 280
  const float one = 1.f;
  for (int s0 = 0; s0 < S; s0 += Sc) {
    const int sc = std::min(Sc, S - s0); const size_t cr = (size_t)sc * T, at = (size_t)s0 * T * Cm;
#if LF_TC5_EF2_PWA_HERE
    if (clusters) {
      CK(tc5ef2pwa::launch(buffers, at, (unsigned)cr, clusters, STREAM));
    } else
#endif
#if LF_EF2_PWA_VG_FUSE && defined(LF_EF2_MAIN_TU)
    if (vgCap) {
      pwa_vg::run(m + at, scale, offset, Wvg, vg, (unsigned)cr, vgCap);
    } else
#endif
#line 283
    ltGemm(lnh + at, Wvg, vg, true, cr, Cm, 2 * Wd, nullptr, false, 0.f);
    auto run = [&](auto dw) {
      constexpr int D = decltype(dw)::value; constexpr auto kern = pwaHeadK<D, true>;
      static LF_TLS bool attr = false; if (!attr) { smemAttr(kern, (int)PH_SMEM); attr = true; }
      kern<<<dim3((T + PH_BN - 1) / PH_BN, (sc + PH_BM / D - 1) / (PH_BM / D), heads), PH_NTH, PH_SMEM, STREAM>>>(vg, 2 * Wd, wh, reinterpret_cast<half*>(v), sc, T, Tp, Wd);
    };
    if (d == 16) run(std::integral_constant<int, 16>{}); else run(std::integral_constant<int, 32>{});
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, Cm, (int)cr, Wd, &one, Fbf(Bn + "output"), CUDA_R_16BF, Cm, v, CUDA_R_16BF, Wd, &one,
                    m + at, CUDA_R_16BF, Cm, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
}
// the encoder's blocks over the embedded rows m: `base`'s pair in, `pair` out (the same buffer, or two)
inline void encodeBlocks(const B16* base, B16* pair, B16* m, const float* mask, const float* count, const float* pmask, int S, int T, int Cm, int C) {
  const float* wasOnes = tri90::ONES_MASK; const bool was16 = PAIR16;
  tri90::ONES_MASK = pmask;
  const int nb = (int)M.meta("meta/msaBlocks");
  for (int b = 0; b < nb; ++b) {
    const std::string Bn = "msaEncoder/blocks/" + std::to_string(b) + "/";
    outerProductMean(pair, b ? pair : base, m, mask, count, S, T, Cm, C, Bn + "outerProductMean/");
    if (M.has("f/" + Bn + "pairWeightedAveraging/value")) {
      pairWeightedAveraging(m, pair, S, T, Cm, C, Bn + "pairWeightedAveraging/");
      msaTransition(m, (size_t)S * T, Cm, Bn + "msaTransition/");
    }
    PAIR16 = true; tri90::invalidateZeroPlane();                 // (msa.'s scratch may be the planes')
    trunkBlock(reinterpret_cast<float*>(pair), pmask, T, C, "msaEncoder/blocks", b);
    PAIR16 = was16;
  }
  tri90::ONES_MASK = wasOnes;
}
// zi (f32) in, the encoder's answer in it out
inline void encode(float* zi, const int* rows, const float* del, const float* mask, const float* fromInputs, int S, int T, int Cm, int C) {
  const size_t R = (size_t)S * T, P = (size_t)T * T, n = P * C;
  B16* m = scratch<B16>("msak.m16", R * Cm);
  msaEmbedEf2Bf16V<<<blocks(R * (Cm >> 2)), 256, 0, STREAM>>>(rows, del, mask, F("msaEncoder/embed"), fromInputs, m, R, T, Cm);
  float* count = scratch<float>("msak.count", P);                // count[i][j] = sum_s mask[s][i] mask[s][j]
  const float one = 1.f, zero = 0.f;
  CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, T, T, S, &one, mask, T, mask, T, &zero, count, T));
  float* pmask = scratch<float>("msak.pmask", P);
  fillK<<<blocks(P), 256, 0, STREAM>>>(pmask, 1.f, P);
  B16* pair = scratch<B16>("msak.p16", n);
  ef2ToBf16K<<<blocks(n >> 2), 256, 0, STREAM>>>(zi, pair, n);
  encodeBlocks(pair, pair, m, mask, count, pmask, S, T, Cm, C);
  ef2FromBf16K<<<blocks(n >> 2), 256, 0, STREAM>>>(pair, zi, n);
}
}  // namespace msa16
