// The triangle multiplication's two row-wise halves as one kernel each, on the f16 path (C = 128).
//
//   triInK:  LN(pair) -> [projection | gate] (C x 4C) and the gating linear (C x C):
//            a, b = projection * sigmoid(gate) * mask, written CHANNEL-major for the contraction,
//            and t2 (the output gate's logits) row-major. The LayerNorm'd rows never leave the
//            chip, and neither does the 4C projection the unfused form wrote and read back.
//   triOutK: center-norm of the contraction (channel-major in), the output projection, and
//            pair += t1 * sigmoid(t2) - the centred rows and t1 stay on the chip.
//
// The same skeleton as fusedtransition.cuh: a warp's 16 rows as MMA A fragments in registers, the
// weights streamed through shared memory, outputs straight from the accumulators.
#pragma once
#include "v100_occ.h"
#include "kshard.h"
// The small-pair kernels in warp sets (triInSK, gridInSK, triOutSK, gridOutSK, fusedTransitionSK, triOutWK,
// transitionUpSK) and gridOutPK were measured on an A100 only, and on another card they would have replaced kernels
// that were tuned there (an RTX PRO 6000's 16-warp forms, an L4's, a B200's): taken only on compute capability 8.0.
inline bool smallSetsCard() { return ccOf() == 80 && bf16Kernels(); }     // (not a T4's build run on an A100)
#include "flash.cuh"
#include "trim16_mode.h"
#if LF_TRIM16_SM89
#include "trim16.h"
#include "q16bytes.h"
#include <cstring>
#endif
#include <cuda_bf16.h>

// LayerNorm of a block's R rows into shared memory as f16, a warp a row and several rows' loads in
// flight per warp (one at a time left the loads latency-bound). rowOf(r) is row r's index in x,
// or SIZE_MAX for a row past the end (normalised zeros).
// up to LN_ROWS_IN_FLIGHT rows' loads in flight a warp: 8 where it was 4 (ncu: ~30% of gridInK's stall
// samples were this prologue waiting on DRAM) - 1-3% on triInK, gridInK and the transition, byte-identical;
// 16 measures the same as 8
// The pair in bf16 (AlphaFold 3's own activation precision) while a stack runs on kernels that take it: PAIR16
// says the buffer behind a `float* pair` holds bf16 now, and these kernels read it through PT (their pair element
// type, picked at launch by WITH_PAIR_T). A path that has no bf16 form asks needF32Pair, which refuses rather
// than read bf16 as f32.
inline LF_TLS bool PAIR16 = false;
inline void needF32Pair(const char* where) {
  if (PAIR16) { fprintf(stderr, "%s has no bf16-pair form: the stack should have kept the pair f32\n", where); lfExit(1); }
}
// ...and with the flag given (the trunk's pair outside its pair-track updates: t.p16)
#define WITH_PT(flag, ...) do { if (flag) { using PT = P16; __VA_ARGS__; } else { using PT = float; __VA_ARGS__; } } while (0)
template <class PT> __device__ __forceinline__ void pairSt(float* p, size_t i, float v) { reinterpret_cast<PT*>(p)[i] = fromF<PT>(v); }
#define WITH_PAIR_T(...) do { if (PAIR16) { using PT = P16; __VA_ARGS__; } else { using PT = float; __VA_ARGS__; } } while (0)
template <class PT> __device__ __forceinline__ float pairLd(const float* p, size_t i) {
  return (float)reinterpret_cast<const PT*>(p)[i];
}
template <class PT> __device__ __forceinline__ float4 pairLd4(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) return *reinterpret_cast<const float4*>(p + i);
  else {
    uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(p) + i);
    float2 a, b;
    if constexpr (std::is_same_v<PT, half>) { a = __half22float2(*reinterpret_cast<half2*>(&w.x)); b = __half22float2(*reinterpret_cast<half2*>(&w.y)); }
    else { a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w.x)); b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w.y)); }
    return make_float4(a.x, a.y, b.x, b.y);
  }
}
template <class PT> __device__ __forceinline__ void pairSt4(float* p, size_t i, float4 v) {
  if constexpr (std::is_same_v<PT, float>) *reinterpret_cast<float4*>(p + i) = v;
  else {
    uint2 w;
    if constexpr (std::is_same_v<PT, half>) {
      half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
      w.x = *reinterpret_cast<uint32_t*>(&a); w.y = *reinterpret_cast<uint32_t*>(&b);
    } else {
      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
      w.x = *reinterpret_cast<uint32_t*>(&a); w.y = *reinterpret_cast<uint32_t*>(&b);
    }
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(p) + i) = w;
  }
}
template <class PT> __device__ __forceinline__ float2 pairLd2(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) return *reinterpret_cast<const float2*>(p + i);
  else if constexpr (std::is_same_v<PT, half>) return __half22float2(*reinterpret_cast<const half2*>(reinterpret_cast<const PT*>(p) + i));
  else return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const PT*>(p) + i));
}
template <class PT> __device__ __forceinline__ void pairSt2(float* p, size_t i, float2 v) {
  if constexpr (std::is_same_v<PT, float>) *reinterpret_cast<float2*>(p + i) = v;
  else if constexpr (std::is_same_v<PT, half>) *reinterpret_cast<half2*>(reinterpret_cast<PT*>(p) + i) = __floats2half2_rn(v.x, v.y);
  else *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<PT*>(p) + i) = __floats2bfloat162_rn(v.x, v.y);
}
#include "ln8.cuh"
#ifndef LN_VEC16
#define LN_VEC16 1
#endif
#ifndef LN_VEC_MIN_K
#define LN_VEC_MIN_K 8
#endif
#ifndef LN_ROWS_IN_FLIGHT
#define LN_ROWS_IN_FLIGHT 8
#endif
// EIGHT false: never ln8.cuh's form, whose registers a kernel of four blocks an SM does not have
#if LF_TRIM16_SM89
template <int C, int R, int WARPS, class PT = float, bool FAST_VAR = false, int MAX_B = LN_ROWS_IN_FLIGHT, bool EIGHT = true, bool TRIM16 = false, bool VECTORIZE = true, class RowOf>
#else
template <int C, int R, int WARPS, class PT = float, bool FAST_VAR = false, int MAX_B = LN_ROWS_IN_FLIGHT, bool EIGHT = true, bool VECTORIZE = true, class RowOf>
#endif
__device__ __forceinline__ void lnRowsToShared(const float* __restrict__ x, RowOf rowOf, const float* __restrict__ scale,
                                               const float* __restrict__ offset, half* Xs, int LDX, int warp, int lane) {
#if LN8_DEVICE
  if constexpr (EIGHT && C == 128 && std::is_same_v<PT, __nv_bfloat16> && !FAST_VAR && (R / WARPS) % 8 == 0 && MAX_B == LN_ROWS_IN_FLIGHT) {
#if LF_TRIM16_SM89
    ln8Group<R / WARPS, WARPS, TRIM16>(reinterpret_cast<const __nv_bfloat16*>(x), rowOf, scale, offset, warp, lane, [&](int r, int c, float4 y) {
#else
    ln8Group<R / WARPS, WARPS>(reinterpret_cast<const __nv_bfloat16*>(x), rowOf, scale, offset, warp, lane, [&](int r, int c, float4 y) {
#endif
      const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
      *reinterpret_cast<uint2*>(Xs + r * LDX + c) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    });
    return;
  }
#endif
  constexpr int RPW = R / WARPS, B = MAX_B > 0 && RPW % MAX_B == 0 ? MAX_B
                                  : (MAX_B >= 4 && RPW % 4 == 0) ? 4 : ((MAX_B >= 2 && RPW % 2 == 0) ? 2 : 1), K = C / 32;
#if LN_VEC16
#if LF_TRIM16_SM89
  if constexpr (VECTORIZE && !std::is_same_v<PT, float> && K >= LN_VEC_MIN_K && K % 2 == 0 && MAX_B > 1 && !TRIM16) {
#else
  if constexpr (VECTORIZE && !std::is_same_v<PT, float> && K >= LN_VEC_MIN_K && K % 2 == 0 && MAX_B > 1) {
#endif
    // a bf16 row 4/8/16 bytes a lane (including C 384 -> K 12 -> VEC 4 uint2 loads/stores, where K % 8 == 0 left
    // OpenDDE's 384-channel triangleOutK and transitionUpK on 2-byte scalar loads): a lane's channels
    // (lane + 32 kk) * VEC .. + VEC-1, one load and one store each (opendde transitionUpK<384> 56.1 -> 45.0 ms,
    // triangleOutK<384> 39.2 -> 35.7 ms on 5CAJ)
    constexpr int VEC = K % 8 == 0 ? 8 : (K % 4 == 0 ? 4 : 2), KK = K / VEC;
    using VT = std::conditional_t<VEC == 8, uint4, std::conditional_t<VEC == 4, uint2, uint32_t>>;
    using FT = std::conditional_t<VEC >= 4, float4, float2>;
    float sc[K], of[K];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      int ch = (lane + 32 * kk) * VEC;
      *reinterpret_cast<FT*>(sc + kk * VEC) = *reinterpret_cast<const FT*>(scale + ch);
      *reinterpret_cast<FT*>(of + kk * VEC) = *reinterpret_cast<const FT*>(offset + ch);
      if constexpr (VEC == 8) {
        *reinterpret_cast<FT*>(sc + kk * VEC + 4) = *reinterpret_cast<const FT*>(scale + ch + 4);
        *reinterpret_cast<FT*>(of + kk * VEC + 4) = *reinterpret_cast<const FT*>(offset + ch + 4);
      }
    }
    for (int base = 0; base < RPW; base += B) {
      VT w[B][KK];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = rowOf(warp + (base + b) * WARPS);
#pragma unroll
        for (int kk = 0; kk < KK; ++kk)
          w[b][kk] = row != SIZE_MAX ? *reinterpret_cast<const VT*>(reinterpret_cast<const PT*>(x) + row * C + (lane + 32 * kk) * VEC)
                                     : VT{};
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float v[K];
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          const PT* h = reinterpret_cast<const PT*>(&w[b][kk]);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e) { float2 f = ld2f(h + 2 * e); v[kk * VEC + 2 * e] = f.x; v[kk * VEC + 2 * e + 1] = f.y; }
        }
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) s += v[k];
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        float mean = s / C, inv;
        if constexpr (FAST_VAR) {
          float ss = 0.f;
#pragma unroll
          for (int k = 0; k < K; ++k) ss += v[k] * v[k];
          for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
          inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        } else {
          float q = 0.f;
#pragma unroll
          for (int k = 0; k < K; ++k) { float d = v[k] - mean; q += d * d; }
          for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
          inv = rsqrtf(q / C + 1e-5f);
        }
        int r = warp + (base + b) * WARPS;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          VT o4; half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e)
            oh[e] = __floats2half2_rn((v[kk * VEC + 2 * e] - mean) * inv * sc[kk * VEC + 2 * e] + of[kk * VEC + 2 * e],
                                      (v[kk * VEC + 2 * e + 1] - mean) * inv * sc[kk * VEC + 2 * e + 1] + of[kk * VEC + 2 * e + 1]);
          *reinterpret_cast<VT*>(Xs + r * LDX + (lane + 32 * kk) * VEC) = o4;
        }
      }
    }
    return;
  } else {
#else
  {
#endif
  float sc[MAX_B > 1 ? K : 1], of[MAX_B > 1 ? K : 1]; // a lane's channels' scale and offset, loaded once for all its rows
  if constexpr (MAX_B > 1) {
#pragma unroll
    for (int k = 0; k < K; ++k) { sc[k] = scale[lane + 32 * k]; of[k] = offset[lane + 32 * k]; }
  }
  for (int base = 0; base < RPW; base += B) {
    PT w[B][K];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      size_t row = rowOf(warp + (base + b) * WARPS);
      const PT* xp = reinterpret_cast<const PT*>(x) + (row != SIZE_MAX ? row * C + lane : 0);
#pragma unroll
      for (int k = 0; k < K; ++k) w[b][k] = row != SIZE_MAX ? xp[32 * k] : PT(0.f);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, inv;
      if constexpr (FAST_VAR) {
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) ss += v[k] * v[k];
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
        inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
      } else {
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) { float d = v[k] - mean; q += d * d; }
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        inv = rsqrtf(q / C + 1e-5f);
      }
      half* xrow = Xs + (warp + (base + b) * WARPS) * LDX + lane;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        float sk = MAX_B > 1 ? sc[k] : scale[lane + 32 * k];
        float ok = MAX_B > 1 ? of[k] : offset[lane + 32 * k];
#if LF_TRIM16_SM89
        float z = (v[k] - mean) * inv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
        if constexpr (TRIM16) {
          const half q = __float2half_rn(trim16::off<true, true>(z));
          uint16_t u;
          memcpy(&u, &q, 2);
          uint32_t r = trim16::row<true, true>((uint32_t)u);
          uint16_t ru = (uint16_t)r;
          half qh;
          memcpy(&qh, &ru, 2);
          z = __half2float(qh);
        }
#endif
        xrow[32 * k] = __float2half(z * sk + ok);
#else
        xrow[32 * k] = __float2half((v[k] - mean) * inv * sk + ok);
#endif
      }
    }
  }
  }
}

// W's columns [col0, col0 + cols) as cols / NC tiles of [K][NC], each contiguous: a kernel streaming NC
// columns at a time then reads one run of global memory per stage, where from W itself each 16-byte
// piece is a row (ld halves) from its neighbour's - and a cp.async write takes one shared wavefront per
// global row it touches (Nsight Compute: triIn256K's stage writes at 5.4x their ideal wavefronts).
// Tiled and swizzled (stageSw), a 1,044-token ESMFold2 trunk's three streaming kernels: triIn256K 1010 ->
// 893 ms, transitionUpK 877 -> 737, triangleOutK 736 -> 687 - the trunk 3753 -> 3463 ms, byte-identical;
// the tiling is a few microseconds a call, into scratch, so it costs no memory that persists
__global__ void tileColumnsK(const half* __restrict__ W, int K, int ld, int col0, int cols, int NC, half* __restrict__ out)
#if LF_OWN(0)
{
  size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (e >= (size_t)K * cols) return;
  int c = (int)(e % NC); size_t rest = e / NC; int k = (int)(rest % K), t = (int)(rest / K);
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(W + (size_t)k * ld + col0 + t * NC + c);
}
#else
;
#endif
inline void tileColumns(const half* W, int K, int ld, int col0, int cols, int NC, half* out) {
  size_t n8 = (size_t)K * cols / 8;
  tileColumnsK<<<(unsigned)((n8 + 255) / 256), 256, 0, STREAM>>>(W, K, ld, col0, cols, NC, out);
}
#include "tri_helpers.cuh"

// triIn256K's weights as it streams them (5 C^2 halves, NC columns a tile): the
// projection's first half (a and b), its second (their gates), then the gating linear - so step j's
// tile is at (j * C) * NC whichever of the three it falls in, the second half 2 C^2 on
constexpr size_t triInTileHalves(int C) { return (size_t)5 * C * C; }
// (the three segments in one launch: ESMFold2's trunk at 261 tokens 214.2 -> 213.05 ms against three)
__global__ void tileTriInK(const half* __restrict__ Wpg, const half* __restrict__ Wg, int C, int NC, half* __restrict__ out)
#if LF_OWN(0)
{
  size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8, seg = (size_t)2 * C * C;
  if (e >= (size_t)5 * C * C) return;
  int part = e / seg < 2 ? (int)(e / seg) : 2;           // the projection's halves, then the gating linear
  size_t f = e - part * seg;
  int c = (int)(f % NC); size_t rest = f / NC; int k = (int)(rest % C), t = (int)(rest / C);
  const half* src = part < 2 ? Wpg + (size_t)k * 4 * C + part * 2 * C + t * NC + c : Wg + (size_t)k * C + t * NC + c;
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(src);
}
#else
;
#endif
inline void tileTriIn(const half* Wpg, const half* Wg, int C, int NC, half* out) {
  size_t n8 = (size_t)5 * C * C / 8;
  tileTriInK<<<(unsigned)((n8 + 255) / 256), 256, 0, STREAM>>>(Wpg, Wg, C, NC, out);
}
// The same five segments re-laid for Volta's m8n8k4: inside each C*NC stage the tile becomes [col][k], the 4-k
// groups XOR'd by the column, so a lane's B fragment is one contiguous 8-byte read. Only the positions INSIDE a
// stage change - every block keeps the offset the [k][NC] form put it at - which is why the kernel's staging
// arithmetic and its segment numbering stay untouched.
__global__ void tileTriInM8K(const half* __restrict__ Wpg, const half* __restrict__ Wg, int C, int NC,
                             half* __restrict__ out)
#if LF_OWN(0)
{
  size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;      // one (stage, column, 4-k group)
  if (g >= (size_t)5 * C * C / 4) return;
  const int perStage = (C / 4) * NC, t = (int)(g / perStage), r = (int)(g % perStage);
  const int c = r / (C / 4), kb = r % (C / 4), k = 4 * kb;
  const int k01 = C / NC;                                        // stages one 2C^2 segment holds
  const int part = t < 2 * k01 ? 0 : t < 4 * k01 ? 1 : 2;
  const int j = t - (part == 0 ? 0 : part == 1 ? 2 * k01 : 4 * k01);
  const half* s = part < 2 ? Wpg + (size_t)k * 4 * C + part * 2 * C + j * NC + c
                           : Wg + (size_t)k * C + j * NC + c;
  const size_t rs = part < 2 ? (size_t)4 * C : (size_t)C;
  half* d = out + (size_t)t * C * NC + (size_t)c * C + (((kb ^ ((c >> 2) & 3)) << 2));
  d[0] = s[0]; d[1] = s[rs]; d[2] = s[2 * rs]; d[3] = s[3 * rs];
}
#else
;
#endif
inline void tileTriInM8(const half* Wpg, const half* Wg, int C, int NC, half* out) {
  size_t n4 = (size_t)5 * C * C / 4;
  tileTriInM8K<<<(unsigned)((n4 + 255) / 256), 256, 0, STREAM>>>(Wpg, Wg, C, NC, out);
}
__global__ void tileTriIn3K(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wg,
                            int C, int NC, half* __restrict__ out)
#if LF_OWN(0)
{
  size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8, seg = (size_t)2 * C * C;
  if (e >= (size_t)5 * C * C) return;
  int part = e / seg < 2 ? (int)(e / seg) : 2;
  size_t f = e - part * seg;
  int c = (int)(f % NC); size_t rest = f / NC; int k = (int)(rest % C), t = (int)(rest / C);
  const half* src = part == 0 ? Wp + (size_t)k * 2 * C + t * NC + c
                  : part == 1 ? Wgate + (size_t)k * 2 * C + t * NC + c
                              : Wg + (size_t)k * C + t * NC + c;
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(src);
}
#else
;
#endif
struct TriInTileEntry { half* p = nullptr; bool eager = false; };
struct TriInTileState {
  std::map<std::pair<const half*, int>, TriInTileEntry> tiles;
  std::vector<half*> chunks;
  size_t used = 0, have = 0;
  bool hooked = false;
};
inline TriInTileState& triInTileState() {
  static LF_TLS TriInTileState st;
  if (!st.hooked) {
    FORGET_HOOKS.push_back([] {
      TriInTileState& s = triInTileState();
      for (half* p : s.chunks) CK(cudaFreeAsync(p, STREAM));
      s.chunks.clear();
      s.tiles.clear();
      s.used = s.have = 0;
    });
    st.hooked = true;
  }
  return st;
}
inline const half* findTriInTilesWarm(const half* Wp, int NC = 16) {
  auto& st = triInTileState();
  auto it = st.tiles.find({Wp, NC});
  return (it != st.tiles.end() && it->second.eager) ? it->second.p : nullptr;
}
inline const half* triInTiles(const half* Wp, const half* Wgate, const half* Wg, int C, int NC = 16) {
  auto& st = triInTileState();
  auto it = st.tiles.find({Wp, NC});
  if (it != st.tiles.end()) {
    if (!it->second.eager && !capturingNow()) it->second.eager = true;
    return it->second.p;
  }
  size_t n = (triInTileHalves(C) + 127) / 128 * 128;
  if (st.used + n > st.have) {
    st.have = std::max<size_t>(n, (size_t)8 << 20);
    st.chunks.push_back(poolAllocT<half>(st.have));
    st.used = 0;
  }
  half* out = st.chunks.back() + st.used;
  st.used += n;
  size_t n8 = (size_t)5 * C * C / 8;
  tileTriIn3K<<<(unsigned)((n8 + 255) / 256), 256, 0, STREAM>>>(Wp, Wgate, Wg, C, NC, out);
  st.tiles[{Wp, NC}] = TriInTileEntry{out, !capturingNow()};
  return out;
}

constexpr int TI_NC = 32;
// a stage's two [C][TI_NC] weight chunks, unpadded 64-byte rows with each 16-byte piece XOR-swizzled by
// (k >> 1) & 3 (tiSw): eight cp.async writes then fill one aligned 128-byte line and the 8-row ldmatrix
// reads still hit distinct banks (the padded 80-byte rows: ncu, 31% of triInK's shared wavefronts excessive).
// 55.3 -> 53.2 ms of a 261-token fold, 725 -> 698 at 1,044, byte-identical. (gridInK's 144-byte rows the
// same way, 128 bytes with k & 7: no change, so left.)
__host__ __device__ constexpr size_t tiStage(int C) { return (size_t)2 * C * TI_NC * 2; }
__device__ __forceinline__ int tiSw(int k, int c) { return stageSw<TI_NC>(k, c); }

// LF_M8N8K4 (Volta): the three streaming kernels' stages with k CONTIGUOUS of a row - [n][k] where they
// were [k][n] - because Volta's m8n8k4 wants four consecutive k of one column in a register pair and sm_70
// has no ldmatrix.trans to transpose the tile on the way in. The transposes below are once a weight,
// cached (as triInTiles' are). A row of C halves is C / 8 eight-half chunks XOR-swizzled by (n & 7): the
// rows are 256 bytes at C 128 and so all begin on the same bank, and unswizzled every lane of a fragment's
// 16 distinct rows would land in one chunk position; swizzled they take 8 (the four halves a lane reads
// are 8-byte aligned, so the swizzle has to be at that granularity, and 8 chunk positions is as far as
// four bits of a bank pair reach). The cp.async copy stays one contiguous run: the swizzle permutes
// chunks within a row, so a whole-row write covers the same bytes.
// (m8Runnable(), common.cuh: the one place this threshold is written)
__host__ __device__ constexpr int tSw(int C, int n, int c) { return n * C + (c ^ ((n & (C / 8 - 1)) << 3)); }
// triInK's weights (the projection's a|b, its gate, the gating linear - 5 C^2 halves) as the stage layout
// of m8Runnable()'s kernel: [step][chunk][TI_NC n][C k], a step's two chunks adjacent so that the streaming
// kernel copies 2 TI_NC C halves in one run. A thread one 16-byte piece: eight k of one column, which is
// one 16-bit read a row of the source (a gather, but once a weight)
__global__ void tileTriInTK(const half* __restrict__ Wpg, const half* __restrict__ Wg, int C, half* __restrict__ out)
#if LF_OWN(0)
{
  const size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (e >= (size_t)5 * C * C) return;
  const int jc = (int)(e / ((size_t)TI_NC * C)), rem = (int)(e - (size_t)jc * TI_NC * C);
  const int n = rem / C, o = rem - n * C, k0 = o ^ ((n & (C / 8 - 1)) << 3);
  const int j = jc >> 1, c = jc & 1, st = C / 16;                 // (j < st: the projection | its gate)
  const half* p; size_t ld;
  if (j < st) { p = Wpg + (size_t)(j * TI_NC + n) + (c ? 2 * C : 0); ld = 4 * C; }
  else { p = Wg + (size_t)((2 * (j - st) + c) * TI_NC + n); ld = C; }
  half h[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) h[i] = p[(size_t)(k0 + i) * ld];
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(h);
}
#else
;
#endif
inline const half* triInTilesT(const half* Wpg, const half* Wg, int C) {
  static LF_TLS std::map<std::pair<const half*, const half*>, half*> tiles;
  static LF_TLS std::vector<half*> chunks; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : chunks) CK(cudaFreeAsync(p, STREAM)); chunks.clear(); tiles.clear(); used = have = 0; });
    hooked = true;
  }
  auto it = tiles.find({Wpg, Wg});
  if (it != tiles.end()) return it->second;
  size_t n = (triInTileHalves(C) + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)8 << 20);
    chunks.push_back(poolAllocT<half>(have)); used = 0;
  }
  half* out = chunks.back() + used; used += n;
  tileTriInTK<<<(unsigned)(((size_t)5 * C * C / 8 + 255) / 256), 256, 0, STREAM>>>(Wpg, Wg, C, out);
  return tiles[{Wpg, Wg}] = out;
}
// any [K][ld] weight's cols columns in the [chunk][NC n][K k] stage layout of m8Runnable()'s kernels (tSw) - gridInK's
// Wq, triOutPK's Wout, the pair bias's projection: the streaming kernel then copies a chunk in one contiguous run,
// and one global read at run time is one run of the source. A thread one 16-byte piece, eight k of one column -
// a gather, but once a weight
__global__ void tileColsTK(const half* __restrict__ W, int K, int ld, int cols, int NC, half* __restrict__ out)
#if LF_OWN(0)
{
  const size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (e >= (size_t)K * cols) return;
  const int j = (int)(e / ((size_t)NC * K)), rem = (int)(e - (size_t)j * NC * K);
  const int n = rem / K, o = rem - n * K, k0 = o ^ ((n & (K / 8 - 1)) << 3);
  const half* p = W + (size_t)j * NC + n;
  half h[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) h[i] = p[(size_t)(k0 + i) * ld];
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(h);
}
#else
;
#endif
inline const half* gridInTilesT(const half* W, int K, int ld, int cols, int NC) {
  static LF_TLS std::map<std::tuple<const half*, int, int, int>, half*> tiles;
  static LF_TLS std::vector<half*> chunks; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : chunks) CK(cudaFreeAsync(p, STREAM)); chunks.clear(); tiles.clear(); used = have = 0; });
    hooked = true;
  }
  auto it = tiles.find({W, ld, cols, NC});
  if (it != tiles.end()) return it->second;
  size_t n = ((size_t)K * cols + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)8 << 20);
    chunks.push_back(poolAllocT<half>(have)); used = 0;
  }
  half* out = chunks.back() + used; used += n;
  tileColsTK<<<(unsigned)(((size_t)K * cols / 8 + 255) / 256), 256, 0, STREAM>>>(W, K, ld, cols, NC, out);
  return tiles[{W, ld, cols, NC}] = out;
}

// TA: a and b's type - f16, or bf16 so the contraction can write a bf16 product (f16 overflows).
// BIAS: AlphaFold 2's projections carry biases, AF3's do not - `bias` is [4C, the projection | gate columns
// in Wpg's order][C, the gating linear's]; without BIAS the kernel is the one AF3 has always run
template <int C, int WARPS, class TA, bool BIAS = false, class PT = float>
__global__ void __launch_bounds__(WARPS * 32) triInK(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const half* __restrict__ Wpg,
    const half* __restrict__ Wg, TA* __restrict__ a, TA* __restrict__ b, half* __restrict__ t2, int n, int np,
    size_t cs, const float* __restrict__ bias = nullptr)
#if LF_OWN(5)
{
  // triF16Ab requires cc70 and TRI_F16_AB_T4 requires cc75. EF2 also calls triInK with half at C=256. Keep that width.
  if constexpr (LF_NEVER_PRE_AMPERE && !BIAS && C == 128 && std::is_same_v<TA, half>) LF_TRAP
  // The unbiased C128 path on Hopper takes the wide triangle at n >= 80. Below, np <= 80 gives
  // at most 50 tiles of 128 rows. warpsFor needs 54 to select eight warps. Four fit by triFusedFits.
  if constexpr (LF_ON_SM90A && !BIAS && C == 128 && WARPS == 8 && std::is_same_v<TA, __nv_bfloat16>) LF_TRAP
  // rows are the PADDED pair space (np x np, np a multiple of 8, which is what the contraction's
  // GEMM wants); a padding row maps to no pair and writes zeros
  const size_t pp = (size_t)np * np;
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;    // 32-bit: a 64-bit divide is ~70 instructions
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDX = C + 8, LDW = TI_NC, KS = C / 16, LDT = R + 8;
  constexpr size_t STAGE = tiStage(C);
  extern __shared__ __align__(16) unsigned char smem[];
  // Xs is dead once its rows are A fragments, so a and b's staging takes its place (the first
  // write follows the loop's first barrier, after every warp's ldmatrix): two blocks an SM at 8 warps
  static_assert(2 * 16 * (R + 8) * sizeof(TA) <= R * LDX * 2, "staging fits in Xs");
  half* Xs = (half*)smem;                                           // [R][LDX]
  TA* Ta = (TA*)Xs;                                                 // [16 channels][LDT], a then b
  TA* Tb = Ta + 16 * LDT;
  unsigned char* stages = (unsigned char*)(Xs + R * LDX);
  auto W0 = [&](int s) { return (half*)(stages + s * STAGE); };
  auto W1 = [&](int s) { return W0(s) + C * LDW; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  // steps 0 .. C/16-1: 16 channels of a and b (projection columns 2ch.., gate columns 2C+2ch..);
  // then C/32 steps of the gating linear, 32 columns each
  // (the gating linear two tiles a step, one a stage: four of twelve steps become two, eight chains each)
  const int steps = C / 16 + C / TI_NC / 2;
#if LF_M8N8K4
  // (the tiles triInTilesT made are already this stage's layout, and a step's two chunks are adjacent in
  // them: the copy is one contiguous run of 2 TI_NC C halves, a lane 16 bytes of it)
  auto issue = [&](int j, int st) {
    half* d = W0(st);
    const half* s = Wpg + (size_t)j * 2 * TI_NC * C;
    constexpr int N8 = 2 * TI_NC * C / 8;
#pragma unroll
    for (int it = 0; it < (N8 + NTH - 1) / NTH; ++it) {
      int e = (it * NTH + (int)threadIdx.x) * 8;
      if (N8 % NTH != 0 && e >= 2 * TI_NC * C) break;
      cpAsync16(d + e, s + e, true);
    }
    cpCommit();
  };
#else
  const int k0 = (int)threadIdx.x / (TI_NC / 8), c0_ = ((int)threadIdx.x % (TI_NC / 8)) * 8, sw0 = tiSw(k0, c0_);
  auto issue = [&](int j, int st) {
    half *w0 = W0(st) + sw0, *w1 = W1(st) + sw0;
    #pragma unroll
    for (int it = 0; it < (C * (TI_NC / 8) + NTH - 1) / NTH; ++it) {
      int k = k0 + it * (NTH / (TI_NC / 8)), c = c0_;
      if ((C * (TI_NC / 8)) % NTH != 0 && k >= C) break;
      int off = it * (NTH / (TI_NC / 8)) * TI_NC;
      if (j < C / 16) {
        cpAsync16(w0 + off, Wpg + (size_t)k * 4 * C + j * 32 + c, true);
        cpAsync16(w1 + off, Wpg + (size_t)k * 4 * C + 2 * C + j * 32 + c, true);
      } else {
        cpAsync16(w0 + off, Wg + (size_t)k * C + 2 * (j - C / 16) * TI_NC + c, true);
        cpAsync16(w1 + off, Wg + (size_t)k * C + (2 * (j - C / 16) + 1) * TI_NC + c, true);
      }
    }
    cpCommit();
  };
#endif
  issue(0, 0);
  lnRowsToShared<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
#if LF_M8N8K4
  // A in the m8n8k4 layout: a thread's row 8*rb + (lane&3) + 4*hi and four k a fragment, so two registers
  // where the m16n8k8 fragment takes two for eight (64 at C 128 against 32). Xs becomes Ta/Tb's storage
  // after the first step's barrier, so these cannot be re-read from it
  uint32_t xa[C / 4][2];
  {
    const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
    const half* ar = Xs + (warp * 16 + arow) * LDX;
#pragma unroll
    for (int kb = 0; kb < C / 4; ++kb) {
      const uint2 t = *reinterpret_cast<const uint2*>(ar + 4 * kb);
      xa[kb][0] = t.x; xa[kb][1] = t.y;
    }
  }
#else
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
#endif
  int lr0 = warp * 16 + g, lr1 = lr0 + 8;                          // the thread's rows within the block
  size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
  float m0 = pr0 != SIZE_MAX ? (mask ? __ldg(mask + pr0) : 1.f) : 0.f, m1 = pr1 != SIZE_MAX ? (mask ? __ldg(mask + pr1) : 1.f) : 0.f;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  for (int j = 0; j < steps; ++j) {
    int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < steps) issue(j + 1, st ^ 1);
    bool gating = j >= C / 16;
    const half *w0 = W0(st), *w1 = W1(st);
    float2 bp[TI_NC / 8], bq[TI_NC / 8];
    if constexpr (BIAS) {
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt) {
        int col = (gating ? 4 * C + 2 * (j - C / 16) * TI_NC : j * TI_NC) + nt * 8 + tig * 2;
        int qcol = gating ? col + TI_NC : 2 * C + col;
        bp[nt] = __ldg(reinterpret_cast<const float2*>(bias + col));
        bq[nt] = __ldg(reinterpret_cast<const float2*>(bias + qcol));
      }
    }
    float p[TI_NC / 8][4] = {}, q[TI_NC / 8][4] = {};
#if LF_M8N8K4
    {
      // a 16-column block of the step at a time on Volta's own tensor core: the block's 16 columns of B are
      // one 8-byte read a lane a 4-k chunk, all C/4 of them accumulated into one 16x16 grid that m8Retile
      // puts back on p's (q's) two 8-column accumulators
      const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
      const int swb = (brow & (C / 8 - 1)) << 3;
#pragma unroll
      for (int cb = 0; cb < TI_NC / 16; ++cb) {
        const half* r0 = w0 + (cb * 16 + brow) * C;
        const half* r1 = w1 + (cb * 16 + brow) * C;
        float d8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, e8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kb = 0; kb < C / 4; ++kb) {
          const uint2 bp = *reinterpret_cast<const uint2*>(r0 + (4 * kb ^ swb));
          const uint2 bq = *reinterpret_cast<const uint2*>(r1 + (4 * kb ^ swb));
          mmaM8N8K4(d8, xa[kb][0], xa[kb][1], bp.x, bp.y);
          mmaM8N8K4(e8, xa[kb][0], xa[kb][1], bq.x, bq.y);
        }
        float s4[4];
        m8Retile(d8, 0, s4); p[2 * cb][0] = s4[0]; p[2 * cb][1] = s4[1]; p[2 * cb][2] = s4[2]; p[2 * cb][3] = s4[3];
        m8Retile(d8, 1, s4); p[2 * cb + 1][0] = s4[0]; p[2 * cb + 1][1] = s4[1]; p[2 * cb + 1][2] = s4[2]; p[2 * cb + 1][3] = s4[3];
        m8Retile(e8, 0, s4); q[2 * cb][0] = s4[0]; q[2 * cb][1] = s4[1]; q[2 * cb][2] = s4[2]; q[2 * cb][3] = s4[3];
        m8Retile(e8, 1, s4); q[2 * cb + 1][0] = s4[0]; q[2 * cb + 1][1] = s4[1]; q[2 * cb + 1][2] = s4[2]; q[2 * cb + 1][3] = s4[3];
      }
    }
#else
    constexpr int N2 = TI_NC / 16, STEPS = KS * N2;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + tiSw(kl, cl));
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
      const int ks = s / N2, n2 = s % N2;
      ldsm4t(f1, w1 + tiSw(ks * 16 + kl, n2 * 16 + cl));
      mma16816(p[2 * n2], xa[ks], f0[0], f0[1]); mma16816(p[2 * n2 + 1], xa[ks], f0[2], f0[3]);
      if (s + 1 < STEPS) {
        const int nks = (s + 1) / N2, nn2 = (s + 1) % N2;
        ldsm4t(f0, w0 + tiSw(nks * 16 + kl, nn2 * 16 + cl));
      }
      mma16816(q[2 * n2], xa[ks], f1[0], f1[1]); mma16816(q[2 * n2 + 1], xa[ks], f1[2], f1[3]);
    }
#endif
    if constexpr (BIAS) {
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt) {
        float b0 = bp[nt].x, b1 = bp[nt].y, g0 = bq[nt].x, g1 = bq[nt].y;
        p[nt][0] += b0; p[nt][1] += b1; p[nt][2] += b0; p[nt][3] += b1;
        q[nt][0] += g0; q[nt][1] += g1; q[nt][2] += g0; q[nt][3] += g1;
      }
    }
    if (gating) {                       // t2, row-major: columns (j - C/16)*32 + nt*8 + 2 tig
      int c0 = 2 * (j - C / 16) * TI_NC;                    // p the first tile's columns, q the second's
      half* Ys = Xs + warp * 16 * LDX;
      constexpr int W2 = 2 * TI_NC;
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt) {
        int c = nt * 8 + tig * 2;
        *reinterpret_cast<half2*>(Ys + g * LDX + c) = __floats2half2_rn(p[nt][0], p[nt][1]);
        *reinterpret_cast<half2*>(Ys + (g + 8) * LDX + c) = __floats2half2_rn(p[nt][2], p[nt][3]);
        *reinterpret_cast<half2*>(Ys + g * LDX + TI_NC + c) = __floats2half2_rn(q[nt][0], q[nt][1]);
        *reinterpret_cast<half2*>(Ys + (g + 8) * LDX + TI_NC + c) = __floats2half2_rn(q[nt][2], q[nt][3]);
      }
      __syncwarp();
      const int r_base = lane / (W2 / 8), c = (lane % (W2 / 8)) * 8;
#pragma unroll
      for (int i = 0; i < 16 * (W2 / 8) / 32; ++i) {
        int r = i * (32 / (W2 / 8)) + r_base;
        size_t row = row0 + warp * 16 + r;
        if (row < pp) *reinterpret_cast<uint4*>(t2 + row * C + c0 + c) = *reinterpret_cast<const uint4*>(Ys + r * LDX + c);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt) {
        int ch = nt * 4 + tig;                    // (sigmH: the product is rounded to 16 bits next)
        Ta[ch * LDT + lr0] = TA(p[nt][0] * sigmH(q[nt][0]) * m0);
        Tb[ch * LDT + lr0] = TA(p[nt][1] * sigmH(q[nt][1]) * m0);
        Ta[ch * LDT + lr1] = TA(p[nt][2] * sigmH(q[nt][2]) * m1);
        Tb[ch * LDT + lr1] = TA(p[nt][3] * sigmH(q[nt][3]) * m1);
      }
      __syncthreads();
      if (row0 + r8 < cs) {
        #pragma unroll
        for (int it = 0; it < (16 * (R / 8) + NTH - 1) / NTH; ++it) {
          int ch = ch0 + it * (NTH / (R / 8));
          if ((16 * (R / 8)) % NTH != 0 && ch >= 16) break;
          size_t at = (size_t)(j * 16 + ch) * cs + row0 + r8;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + ch * LDT + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + ch * LDT + r8);
        }
      }
    }
  }
}
#else
;
#endif

// The optional unbiased half product needs an overflow flag. Reuse the unused argument slot
// for that pointer. The biased AF2 path and all wide products keep their float bias parameter.
template <class TP, bool BIAS>
using TriOutAux = std::conditional_t<std::is_same_v<TP, half> && !BIAS, unsigned*, const float*>;

// The norm already sums every product entry. A nonfinite addend makes its row sum Inf or NaN.
// Every partial sum of 128 finite half values fits in float (128 * 65504 = 8384512).
// Check the raw exponent before normalization, even in an unscaled overflow probe.
__device__ __forceinline__ void triOutReport(float sum, unsigned* ovf, bool leader) {
  if (leader && (__float_as_uint(sum) & 0x7f800000u) == 0x7f800000u) atomicExch(ovf, 1u);
}

// pair += (LN_center(prod) Wout) * sigmoid(t2); prod channel-major [C][pairs]
template <int C, int WARPS, class TP, bool BIAS = false, class PT = float, int SCL = 0>
__global__ void __launch_bounds__(WARPS * 32) triOutK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
    float* __restrict__ pair, int n, int np, size_t cs, TriOutAux<TP, BIAS> __restrict__ aux)
#if LF_OWN_AF3(3, 12)
{
  // triOutLaunch returns after triOutPK whenever the persistent tile fits.
  if constexpr (LF_ON_SM90A && WARPS <= 8 && sizeof(TP) <= 4) LF_TRAP
  const size_t pp = (size_t)np * np;
  constexpr int PV = 16 / sizeof(TP);                               // product elements in 16 bytes
  // SCL is the log2 of the divisor the product was scaled by before it was written here (0 where it was
  // not scaled).  The scale takes the channel variance down by 2^-2SCL, so this floor has to come down
  // with it; left as it was, the norm is a slightly different function of the same data.
  constexpr float divisor = (float)(1u << SCL);
  constexpr float kNormEps = 1e-5f / (divisor * divisor);
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDP = R + PV, LDX = C + 8, LDW = C + 8, KS = C / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem;                                           // [C][LDW], the whole output projection
  half* Xs = Ws + C * LDW;                                          // [R][LDX]
  TP* Ps = (TP*)(Xs + R * LDX);                                     // [C][LDP]
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  for (int t = threadIdx.x; t < C * (C / 8); t += NTH) {
    int k = t / (C / 8), c = (t % (C / 8)) * 8;
    cpAsync16(Ws + k * LDW + c, Wout + (size_t)k * C + c, true);
  }
  cpCommit();
  for (int t = threadIdx.x; t < C * (R / PV); t += NTH) {           // 16 bytes a thread
    int c = t / (R / PV), r = (t % (R / PV)) * PV;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  for (int r = warp; r < R; r += WARPS) {                            // the center norm, a warp a row
    float v[C / 32]; float s = 0.f;
    for (int k = 0; k < C / 32; ++k) { v[k] = (float)Ps[(lane + 32 * k) * LDP + r]; s += v[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if constexpr (std::is_same_v<TP, half> && !BIAS) triOutReport(s, aux, lane == 0);
    float mean = s / C, q = 0.f;
    for (int k = 0; k < C / 32; ++k) { float d = v[k] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    float inv = rsqrtf(q / C + kNormEps);
    for (int k = 0; k < C / 32; ++k) {
      int c = lane + 32 * k;
      Xs[r * LDX + c] = __float2half((v[k] - mean) * inv * cnScale[c] + cnOffset[c]);
    }
  }
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  float acc[NT][4] = {};
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
    for (int et = 0; et < NT; et += 2) {
      uint32_t f[4];
      ldsm4t(f, Ws + (ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDW + (et + (lane >> 4)) * 8);
      mma16816(acc[et], xa[ks], f[0], f[1]);
      mma16816(acc[et + 1], xa[ks], f[2], f[3]);
    }
  }
  // padded rows (t2 is in the padded space too) back to pairs
  size_t r0 = row0 + warp * 16 + g, r1 = r0 + 8;
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;    // 32-bit: a 64-bit divide is ~70 instructions
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  size_t p0 = pairOf(r0), p1 = pairOf(r1);
#pragma unroll
  for (int et = 0; et < NT; ++et) {
    int c = et * 8 + tig * 2;
    float ob0 = 0.f, ob1 = 0.f;      // (the output projection's bias, where the model has one)
    if constexpr (BIAS) { ob0 = aux[c]; ob1 = aux[c + 1]; }
    if (p0 != SIZE_MAX) {
      float2 gt = __half22float2(*reinterpret_cast<const half2*>(t2 + r0 * C + c));
      float2 v = pairLd2<PT>(pair, p0 * C + c);
      v.x += (acc[et][0] + ob0) * sigmH(gt.x); v.y += (acc[et][1] + ob1) * sigmH(gt.y); pairSt2<PT>(pair, p0 * C + c, v);
    }
    if (p1 != SIZE_MAX) {
      float2 gt = __half22float2(*reinterpret_cast<const half2*>(t2 + r1 * C + c));
      float2 v = pairLd2<PT>(pair, p1 * C + c);
      v.x += (acc[et][2] + ob0) * sigmH(gt.x); v.y += (acc[et][3] + ob1) * sigmH(gt.y); pairSt2<PT>(pair, p1 * C + c, v);
    }
  }
}
#else
;
#endif

// triOutK as a PERSISTENT kernel: each block keeps the output projection in shared memory for
// every tile it takes and prefetches its next product tile while it computes the current one
// (the one-shot kernel loaded 32 KB of weights and its tile, then computed, at two blocks an SM)
template <int C, int WARPS, class TP, bool BIAS = false, class PT = float, int SCL = 0>
__global__ void __launch_bounds__(WARPS * 32) triOutPK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
    float* __restrict__ pair, int n, int np, size_t cs, TriOutAux<TP, BIAS> __restrict__ aux)
#if LF_OWN(1)
{
  // triF16Ab requires cc70 and TRI_F16_AB_T4 requires cc75. The same half operands give triangleFused128 a half product.
  if constexpr (LF_NEVER_PRE_AMPERE && !BIAS && C == 128 && std::is_same_v<TP, half>) LF_TRAP
  // Same limit as triInK: at most 50 tiles of 128 rows on the narrow path. AF2 sets BIAS.
  if constexpr (LF_ON_SM90A && !BIAS && C == 128 && WARPS == 8 && std::is_same_v<TP, __nv_bfloat16>) LF_TRAP
  const size_t pp = (size_t)np * np;
  constexpr int PV = 16 / sizeof(TP);
  constexpr float divisor = (float)(1u << SCL);
  constexpr float kNormEps = 1e-5f / (divisor * divisor);   // (see triOutK: scales with the divisor)
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDP = R + PV, LDX = C + 8, LDW = C + 8, KS = C / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
#if LF_M8N8K4
  constexpr size_t WSSZ = (size_t)C * C;                            // (Volta: [C][C], k contiguous - 2 KB less)
#else
  constexpr size_t WSSZ = (size_t)C * LDW;
#endif
  half* Ws = (half*)smem;                                           // [C][LDW]
  half* Xs = Ws + WSSZ;                                             // [R][LDX]
  TP* Pst = (TP*)(Xs + R * LDX);                                    // two stages of [C][LDP]
  // the center norm's scale and offset, read once: a thread's half row of them was 128 scalar loads a
  // tile from global memory, four times the epilogue's (ncu: lg_throttle the kernel's top stall)
  float* Ns = (float*)(Pst + 2 * C * LDP);                           // [2][C]
  for (int c = threadIdx.x; c < C; c += NTH) { Ns[c] = cnScale[c]; Ns[C + c] = cnOffset[c]; }
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t tiles = (pp + R - 1) / R;
#if LF_M8N8K4
  // (Wout is gridInTilesT's transpose of the output projection: [C n][C k] with k contiguous, so the stage is one
  // plain contiguous copy and a fragment's B one 8-byte read)
  for (int t = threadIdx.x; t * 8 < C * C; t += NTH) cpAsync16(Ws + t * 8, Wout + t * 8, true);
#else
  {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < (C * (C / 8)) / NTH; ++it) {
      int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
  }
#endif
  const int c0_p = (int)threadIdx.x / (R / PV), r0_p = ((int)threadIdx.x % (R / PV)) * PV;
  auto issue = [&](size_t tile, int st) {
    TP* Ps = Pst + st * C * LDP;
    size_t row = tile * R + r0_p;
    bool ok = row < cs;
    const TP* srcBase = prod + (ok ? row : 0);
#pragma unroll
    for (int it = 0; it < (C * (R / PV)) / NTH; ++it) {
      int c = c0_p + it * (NTH / (R / PV));
      cpAsync16(Ps + c * LDP + r0_p, srcBase + (size_t)c * cs, ok);
    }
    cpCommit();
  };
  size_t tile = blockIdx.x;
  if (tile < tiles) issue(tile, 0); else cpCommit();
  for (int it = 0; tile < tiles; ++it, tile += gridDim.x) {
    int st = it & 1;
    size_t next = tile + gridDim.x;
    if (next < tiles) { issue(next, st ^ 1); cpWait<1>(); }
    else cpWait<0>();
    // the epilogue's operands, loaded now so the norm and the GEMM cover their latency (one block
    // an SM: nothing else would)
    auto pairOf = [&](size_t q) -> size_t {
      if (q >= pp) return SIZE_MAX;
      unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
      return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
    };
    // in the epilogue's layout (below): half hh of the columns, piece i - row i * 2 + lane / 16 of the
    // warp's 16, columns hh * 64 + (lane % 16) * 4 .. + 4 - so a load is 16 bytes of pair and 8 of gate,
    // whole rows, where a fragment's layout was 8 and 4 bytes in each of 8 rows (ncu: lg_throttle 35%)
    constexpr int EP = 16 * (C / 2) / 4 / 32;                       // pieces a lane, a half
    static_assert(C == 128 && EP == 8, "the epilogue is laid out for C 128");
    size_t pe[EP]; float4 pv[2][EP]; uint2 gv[2][EP];
#pragma unroll
    for (int i = 0; i < EP; ++i) {
      size_t rr = tile * R + warp * 16 + i * 2 + (lane >> 4);
      pe[i] = pairOf(rr);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        int c = hh * (C / 2) + (lane & 15) * 4;
        if (pe[i] != SIZE_MAX) { pv[hh][i] = pairLd4<PT>(pair, pe[i] * C + c); gv[hh][i] = *reinterpret_cast<const uint2*>(t2 + rr * C + c); }
      }
    }
    __syncthreads();
    const TP* Ps = Pst + st * C * LDP;
    // the center norm, a THREAD a row: the tile is channel-major, so a warp reading one row across
    // its channels hit four-way bank conflicts; a thread per row reads 32 consecutive rows a warp,
    // and writes its row in 16-byte pieces (rows 272 bytes apart cover all 32 banks)
    // (two adjacent lanes a row, each over half the channels: R rows are half the block's threads)
    static_assert(2 * R == NTH, "a row is two threads");
    {
      int r = threadIdx.x >> 1, cb = (threadIdx.x & 1) * (C / 2);
      float s = 0.f;
#pragma unroll 8
      for (int c = cb; c < cb + C / 2; ++c) s += (float)Ps[c * LDP + r];
      s += __shfl_xor_sync(~0u, s, 1);
      if constexpr (std::is_same_v<TP, half> && !BIAS) triOutReport(s, aux, !(lane & 1));
      float mean = s / C, q = 0.f;
#pragma unroll 8
      for (int c = cb; c < cb + C / 2; ++c) { float d = (float)Ps[c * LDP + r] - mean; q += d * d; }
      q += __shfl_xor_sync(~0u, q, 1);
      float inv = rsqrtf(q / C + kNormEps);
#pragma unroll
      for (int c0 = cb; c0 < cb + C / 2; c0 += 8) {
        uint32_t w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          int c = c0 + 2 * e;
          w[e] = pack2(((float)Ps[c * LDP + r] - mean) * inv * Ns[c] + Ns[C + c],
                       ((float)Ps[(c + 1) * LDP + r] - mean) * inv * Ns[c + 1] + Ns[C + c + 1]);
        }
        *reinterpret_cast<uint4*>(Xs + r * LDX + c0) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
    __syncthreads();
    float acc[NT][4] = {};
#if LF_M8N8K4
    {
      // the whole GEMM read from shared on demand: Xs holds this tile's rows until the epilogue's barrier, so
      // neither operand needs a register held across the loop - A one 8-byte read a 4-k chunk, shared by the
      // NT/2 column blocks, and B one the block (which is what took this kernel's 192 bytes of spill away)
      const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
      const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
      const int swb = (brow & (C / 8 - 1)) << 3;
      const half* ar = Xs + (warp * 16 + arow) * LDX;
      const half* br = Ws + brow * C;
      float d8[NT / 2][8];
#pragma unroll
      for (int cb = 0; cb < NT / 2; ++cb)
#pragma unroll
        for (int i = 0; i < 8; ++i) d8[cb][i] = 0.f;
#pragma unroll
      for (int kb = 0; kb < C / 4; ++kb) {
        const uint2 aa = *reinterpret_cast<const uint2*>(ar + 4 * kb);
        const int o = 4 * kb ^ swb;
#pragma unroll
        for (int cb = 0; cb < NT / 2; ++cb) {
          const uint2 bb = *reinterpret_cast<const uint2*>(br + cb * 16 * C + o);
          mmaM8N8K4(d8[cb], aa.x, aa.y, bb.x, bb.y);
        }
      }
      float s4[4];
#pragma unroll
      for (int cb = 0; cb < NT / 2; ++cb) {
        m8Retile(d8[cb], 0, s4); for (int i = 0; i < 4; ++i) acc[2 * cb][i] = s4[i];
        m8Retile(d8[cb], 1, s4); for (int i = 0; i < 4; ++i) acc[2 * cb + 1][i] = s4[i];
      }
    }
#else
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t xa[2][4], f[2][4];
    ldsm4(xa[0], Xs + (warp * 16 + (lane & 15)) * LDX + cl);
    ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int xcur = ks & 1;
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NT) ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (et + 2) * 8 + cl);
        else if (ks + 1 < KS) {
          ldsm4(xa[xcur ^ 1], Xs + (warp * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + cl);
          ldsm4t(f[0], Ws + ((ks + 1) * 16 + kl) * LDW + cl);
        }
        mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]);
        mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]);
      }
    }
#endif
    // the accumulators through the warp's own Xs rows (dead since its fragments were loaded; the next
    // tile's norm writes them after the loop's last barrier), 64 f32 columns at a time - 16 rows of 68
    // floats is exactly those rows' 4352 bytes - then written back as whole-row pieces
    float* Ys = reinterpret_cast<float*>(Xs + warp * 16 * LDX);
    constexpr int LDY = C / 2 + 4;
    static_assert(16 * LDY * 4 <= 16 * LDX * 2, "a half of the warp's accumulators fits in its rows");
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int e8 = 0; e8 < NT / 2; ++e8) {
        int et = hh * (NT / 2) + e8, c = e8 * 8 + tig * 2;
        *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < EP; ++i) {
        if (pe[i] == SIZE_MAX) continue;
        int rl = i * 2 + (lane >> 4), cl = (lane & 15) * 4, c = hh * (C / 2) + cl;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl), v = pv[hh][i];
        float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gv[hh][i].x));
        float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gv[hh][i].y));
        if constexpr (BIAS) {
          float4 b4 = *reinterpret_cast<const float4*>(aux + c);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x * sigmH(g01.x); v.y += a4.y * sigmH(g01.y);
        v.z += a4.z * sigmH(g23.x); v.w += a4.w * sigmH(g23.y);
        pairSt4<PT>(pair, pe[i] * C + c, v);
      }
      __syncwarp();
    }
    __syncthreads();                                                 // Xs and this stage are reused
  }
}
#else
;
#endif

// triOutK for a SMALL pair, in warp sets (triInSK's reason, fused256.cuh): a block is RW row tiles of 16 and SETS sets
// of RW warps - the product tile centre-normed once by all of them, then set k makes output columns k C / SETS .. and
// their epilogue (gate, bias, residual) alone, a warp's chain of MMAs 1 / SETS as long. One tile a block (C 128, biased).
template <int C, int RW, int SETS, class TP> constexpr size_t triOutSSmem() {
  return (size_t)C * (C + 8) * 2 + (size_t)16 * RW * (C + 8) * 2 + (size_t)C * (16 * RW + 16 / sizeof(TP)) * sizeof(TP)
         + (size_t)2 * C * 4 + (size_t)RW * SETS * 16 * (C / SETS + 4) * 4;
}
template <int C, int RW, int SETS, class TP, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1) triOutSK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
    float* __restrict__ pair, int n, int np, size_t cs, const float* __restrict__ bias)
#if LF_OWN(0)
{
  const size_t pp = (size_t)np * np;
  constexpr int PV = 16 / sizeof(TP), WARPS = RW * SETS, R = 16 * RW, NTH = 32 * WARPS, LDP = R + PV, LDX = C + 8, LDW = C + 8, KS = C / 16;
  constexpr int CS = C / SETS, NTC = CS / 8, LDY = CS + 4, TPR = NTH / R, CPT = C / TPR;
  static_assert(C == 128 && NTC % 2 == 0 && CPT % 8 == 0 && (C * (C / 8)) % NTH == 0 && (C * (R / PV)) % NTH == 0, "whole pieces a thread");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem;                                           // [C][LDW]
  half* Xs = Ws + C * LDW;                                          // [R][LDX]
  TP* Ps = (TP*)(Xs + R * LDX);                                     // [C][LDP]
  float* Ns = (float*)(Ps + C * LDP);                               // [2][C]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW;
  float* Ys = Ns + 2 * C + warp * 16 * LDY;
  for (int c = threadIdx.x; c < C; c += NTH) { Ns[c] = cnScale[c]; Ns[C + c] = cnOffset[c]; }
  const size_t tile = blockIdx.x;
  {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < (C * (C / 8)) / NTH; ++it) {
      const int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
    const int c0_p = (int)threadIdx.x / (R / PV), r0_p = ((int)threadIdx.x % (R / PV)) * PV;
    const size_t row = tile * R + r0_p;
    const bool ok = row < cs;
    const TP* srcBase = prod + (ok ? row : 0);
#pragma unroll
    for (int it = 0; it < (C * (R / PV)) / NTH; ++it) {
      const int c = c0_p + it * (NTH / (R / PV));
      cpAsync16(Ps + c * LDP + r0_p, srcBase + (size_t)c * cs, ok);
    }
    cpCommit();
  }
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  // the set's columns of the warp's 16 rows, as the epilogue takes them: piece i - rows i * RPI + lane / LR, four columns
  constexpr int LR = CS / 4, RPI = 32 / LR, EP = 16 / RPI;
  const int ec = set * CS + (lane % LR) * 4;
  size_t pe[EP]; float4 pv[EP]; uint2 gv[EP];
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    const size_t rr = tile * R + rw * 16 + i * RPI + lane / LR;
    pe[i] = pairOf(rr);
    if (pe[i] != SIZE_MAX) { pv[i] = pairLd4<PT>(pair, pe[i] * C + ec); gv[i] = *reinterpret_cast<const uint2*>(t2 + rr * C + ec); }
  }
  cpWait<0>();
  __syncthreads();
  {
    // the centre norm, TPR adjacent lanes a row, each over C / TPR channels
    const int r = threadIdx.x / TPR, cb = ((int)threadIdx.x % TPR) * CPT;
    float s = 0.f;
#pragma unroll 8
    for (int c = cb; c < cb + CPT; ++c) { s += (float)Ps[c * LDP + r]; }
#pragma unroll
    for (int o = 1; o < TPR; o <<= 1) { s += __shfl_xor_sync(~0u, s, o); }
    const float mean = s / C;
    float q = 0.f;
#pragma unroll 8
    for (int c = cb; c < cb + CPT; ++c) { const float d = (float)Ps[c * LDP + r] - mean; q += d * d; }
#pragma unroll
    for (int o = 1; o < TPR; o <<= 1) { q += __shfl_xor_sync(~0u, q, o); }
    const float inv = rsqrtf(q / C + 1e-5f);
#pragma unroll
    for (int c0 = cb; c0 < cb + CPT; c0 += 8) {
      uint32_t w[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = c0 + 2 * e;
        w[e] = pack2(((float)Ps[c * LDP + r] - mean) * inv * Ns[c] + Ns[C + c],
                     ((float)Ps[(c + 1) * LDP + r] - mean) * inv * Ns[c + 1] + Ns[C + c + 1]);
      }
      *reinterpret_cast<uint4*>(Xs + r * LDX + c0) = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
  __syncthreads();
  float acc[NTC][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8, wc = set * CS + cl;
  {
    uint32_t xa[2][4], f[2][4];
    ldsm4(xa[0], Xs + (rw * 16 + (lane & 15)) * LDX + cl);
    ldsm4t(f[0], Ws + kl * LDW + wc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int xcur = ks & 1;
#pragma unroll
      for (int et = 0; et < NTC; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NTC) { ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (et + 2) * 8 + wc); }
        else if (ks + 1 < KS) {
          ldsm4(xa[xcur ^ 1], Xs + (rw * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + cl);
          ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + wc);
        }
        mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]);
        mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]);
      }
    }
  }
#pragma unroll
  for (int e8 = 0; e8 < NTC; ++e8) {
    const int c = e8 * 8 + tig * 2;
    *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[e8][0], acc[e8][1]);
    *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[e8][2], acc[e8][3]);
  }
  __syncwarp();
  const float4 b4 = bias ? *reinterpret_cast<const float4*>(bias + ec) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    if (pe[i] == SIZE_MAX) continue;
    const int rl = i * RPI + lane / LR;
    float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + (lane % LR) * 4), v = pv[i];
    const float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gv[i].x));
    const float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gv[i].y));
    a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
    v.x += a4.x * sigmH(g01.x); v.y += a4.y * sigmH(g01.y);
    v.z += a4.z * sigmH(g23.x); v.w += a4.w * sigmH(g23.y);
    pairSt4<PT>(pair, pe[i] * C + ec, v);
  }
}
#else
;
#endif
constexpr int TI_WARPS = 8, TO_WARPS = 8;    // triInK: 8 warps fit two blocks an SM (1044 tokens: 828 -> 748 ms against 16)
// rows a block, by size: a small input in the large tiles left most of the device idle (68 tokens:
// 36 blocks of 256 rows on 108 SMs); the warps are the largest that still give two blocks an SM
constexpr size_t MIN_BLOCKS = 54;      // swept: 68 tokens 89.3 -> 75.8 ms of trunk at 54, 150 tokens flat (108 and 216 slower there)
inline int warpsFor(size_t rows, std::initializer_list<int> options) {
  int last = 0;
  for (int w : options) { last = w; if ((rows + 16 * w - 1) / (16 * w) >= MIN_BLOCKS) return w; }
  return last;
}
// ...and no more than the device's shared memory allows (a T4's 64 KB): the first option, at or after
// `w`, whose blocks fit; 0 if none does
template <class F> int warpsFitting(int w, std::initializer_list<int> options, F smemFor) {
  bool from = false;
  for (int o : options) { if (o == w) from = true; if (from && fitsSmem(smemFor(o))) return o; }
  return 0;
}
// the launchers on raw pointers (AlphaFold 2 calls these with its own weights and biases), then AF3's by name
#include "v100_triin.h"
template <class TA, int WARPS, bool BIAS>
void triInLaunch(const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wpg,
                 const half* Wg, const float* bias, TA* a, TA* b, half* t2, int n, int np, size_t cs) {
  constexpr int C = 128, R = 16 * WARPS;
  size_t pp = (size_t)np * np;
  size_t smem = (size_t)R * (C + 8) * 2 + 2 * tiStage(C);
  // a Volta: the kernel reads its weights from the transposed stage layout triInTilesT makes (once a
  // weight), so Wpg is that tile's base and Wg is not read at all
  const half* WpgT = m8Runnable() ? triInTilesT(Wpg, Wg, C) : Wpg;
  WITH_PAIR_T(
#if LF_V100_TRIIN && defined(LF_AF3_MAIN_TU) && !(defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70) && !LF_PAIR_FP16
    if constexpr (C == 128 && TI_NC == 32 && !BIAS && std::is_same_v<TA, half> && (!LN_VEC16 || LN_VEC_MIN_K > 4 || std::is_same_v<PT, float>)) {
      if (m8Runnable() && v100_triin::launch<PT>(pair, mask, lnScale, lnOffset, WpgT, a, b, t2, n, np, cs, STREAM)) return;
    }
#endif
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triInK<C, WARPS, TA, BIAS, PT>), (int)smem); attr = true; }
    triInK<C, WARPS, TA, BIAS, PT><<<(unsigned)((pp + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      pair, mask, lnScale, lnOffset, WpgT, Wg, a, b, t2, n, np, cs, bias));
}
inline size_t triInSmem(int warps) { return (size_t)16 * warps * (128 + 8) * 2 + 2 * tiStage(128); }
template <class TA, bool BIAS = false>
void triInRaw(const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wpg,
              const half* Wg, const float* bias, TA* a, TA* b, half* t2, int n, int np, size_t cs) {
  switch (warpsFitting(warpsFor((size_t)np * np, {TI_WARPS, 4}), {TI_WARPS, 4}, triInSmem)) {
    case 4: triInLaunch<TA, 4, BIAS>(pair, mask, lnScale, lnOffset, Wpg, Wg, bias, a, b, t2, n, np, cs); break;
    default: triInLaunch<TA, TI_WARPS, BIAS>(pair, mask, lnScale, lnOffset, Wpg, Wg, bias, a, b, t2, n, np, cs);
  }
}
template <class TA>
void triIn128(const float* pair, const float* mask, const std::string& pre, const std::string& pg,
              TA* a, TA* b, half* t2, int n, int np, size_t cs) {
  triInRaw<TA>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pg), Wh(pre + ".gatingLinear"),
               nullptr, a, b, t2, n, np, cs);
}
template <class TP> constexpr size_t triOutPSmem(int warps = TO_WARPS) {
  return (size_t)128 * 136 * 2 + (size_t)16 * warps * 136 * 2 + (size_t)2 * 128 * (16 * warps + 16 / sizeof(TP)) * sizeof(TP)
         + 2 * 128 * sizeof(float);
}
template <class TP> constexpr size_t triOutSmem(int warps = TO_WARPS) {
  return (size_t)128 * 136 * 2 + (size_t)16 * warps * 136 * 2 + (size_t)128 * (16 * warps + 16 / sizeof(TP)) * sizeof(TP);
}
// the three fused triangle kernels fit this device - at 4 warps if not 8: an L4's 99 KB a block takes the
// output kernel at 4 (71 KB; 104 KB at 8); a T4's 64 KB takes none, and the unfused path runs there
template <class TP> bool triFusedFits() {
  return fitsSmem(triInSmem(4)) && fitsSmem(std::min(triOutPSmem<TP>(4), triOutSmem<TP>(4)));
}
template <class TP, int WARPS, bool BIAS, int SCL = 0>
void triOutLaunch(const TP* prod, const float* cnScale, const float* cnOffset, const half* Wout, TriOutAux<TP, BIAS> aux,
                  const half* t2, float* pair, int n, int np, size_t cs) {
  constexpr int C = 128, R = 16 * WARPS;
  size_t pp = (size_t)np * np;
  // Keep the sm_90a guard in triOutK tied to the opt-in block limit if the tile changes.
  static_assert(WARPS > 8 || sizeof(TP) > 4 || triOutPSmem<TP>(WARPS) <= 227 * 1024);
  if (fitsSmem(triOutPSmem<TP>(WARPS))) {
    size_t smem = triOutPSmem<TP>(WARPS);
    size_t tiles = (pp + R - 1) / R;
    // (a Volta: the output projection as its [C][C] transposed stage, once a weight - the one-shot triOutK below
    // is not launched there and keeps Wout as it is)
    const half* WoutT = m8Runnable() ? gridInTilesT(Wout, C, C, C, C) : Wout;
    WITH_PAIR_T(
#if LF_V100_OCC && defined(LF_AF3_MAIN_TU) && !(defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70)
      if constexpr (C == 128 && !BIAS &&
                    ((std::is_same_v<TP, half> && (SCL == 5 || SCL == 6)) || (std::is_same_v<TP, __nv_bfloat16> && SCL == 0)) &&
                    std::is_same_v<PT, __nv_bfloat16>) {
        unsigned* ovfPtr = nullptr;
        if constexpr (std::is_same_v<TP, half>) ovfPtr = aux;
        if (m8Runnable() && v100_occ::launchTriOutBf16(prod, cnScale, cnOffset, WoutT, t2, reinterpret_cast<__nv_bfloat16*>(pair), std::is_same_v<TP, __nv_bfloat16>, n, np, cs, SCL, ovfPtr, STREAM)) return;
      }
#endif
      static LF_TLS int grid = 0;
      if (!grid) {
        smemAttr((triOutPK<C, WARPS, TP, BIAS, PT, SCL>), (int)smem);
        int perSm = 0, sms = 0, dev = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, triOutPK<C, WARPS, TP, BIAS, PT, SCL>, 32 * WARPS, smem));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        grid = std::max(1, perSm) * sms;
      }
      triOutPK<C, WARPS, TP, BIAS, PT, SCL><<<(unsigned)std::min<size_t>(grid, tiles), 32 * WARPS, smem, STREAM>>>(
        prod, cnScale, cnOffset, WoutT, t2, pair, n, np, cs, aux));
    return;
  }
  size_t smem = (size_t)C * (C + 8) * 2 + (size_t)R * (C + 8) * 2 + (size_t)C * (R + 16 / sizeof(TP)) * sizeof(TP);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triOutK<C, WARPS, TP, BIAS, PT, SCL>), (int)smem); attr = true; }
    triOutK<C, WARPS, TP, BIAS, PT, SCL><<<(unsigned)((pp + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      prod, cnScale, cnOffset, Wout, t2, pair, n, np, cs, aux));
}
template <class TP, bool BIAS = false, int SCL = 0>
void triOutRaw(const TP* prod, const float* cnScale, const float* cnOffset, const half* Wout, TriOutAux<TP, BIAS> aux,
               const half* t2, float* pair, int n, int np, size_t cs) {
  if (warpsFor((size_t)np * np, {TO_WARPS, 4}) == TO_WARPS &&
      fitsSmem(std::min(triOutPSmem<TP>(TO_WARPS), triOutSmem<TP>(TO_WARPS))))
    triOutLaunch<TP, TO_WARPS, BIAS, SCL>(prod, cnScale, cnOffset, Wout, aux, t2, pair, n, np, cs);
  else triOutLaunch<TP, 4, BIAS, SCL>(prod, cnScale, cnOffset, Wout, aux, t2, pair, n, np, cs);
}
template <class TP, int SCL = 0>
void triOut128(const TP* prod, const std::string& pre, const half* t2, float* pair, int n, int np, size_t cs,
               TriOutAux<TP, false> aux) {
  triOutRaw<TP, false, SCL>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), aux,
                t2, pair, n, np, cs);
}

#ifndef LF_GRID_LEAN_DIRECT4_SM89
#define LF_GRID_LEAN_DIRECT4_SM89 0
#endif
// out[h][row] = (LN(x[row]) W)[h] for a projection to few heads (N a multiple of 16, W (C, N)):
// the single track's pair logits, the pair read once and written head-major (the layout the
// softmax reads) through shared memory.
#if LF_GRID_LEAN_DIRECT4_SM89
template <int C, int N, int WARPS, class PT = float, bool GRID4 = false>
#else
template <int C, int N, int WARPS, class PT = float>
#endif
__global__ void __launch_bounds__(WARPS * 32, C <= 128 ? 4 : 3) lnHeadsK(const float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ Wp, float* __restrict__ out, size_t rows,
    half* __restrict__ biasOut = nullptr, int L = 0, int H = 0, int stride = 0, bool tr = false, size_t r0 = 0,
    const float* __restrict__ pairMask = nullptr, const float* __restrict__ rowBias = nullptr)
#if LF_OWN(0)
{
  static_assert(N % 16 == 0, "the column loop takes 16 at a time");
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDX = C + 8, LDW = N + 8, KS = C / 16, LDO = R + 4;
  static_assert((size_t)N * LDO * 4 <= (size_t)R * LDX * 2, "Os fits in Xs");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem; half* Ws = Xs + R * LDX; float* Os = (float*)smem;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
#if LF_M8N8K4
  // a V100: Wp arrives pre-laid as [n][k] with k contiguous (gridInTilesT) - one contiguous run of C*N halves
  for (int t = (int)threadIdx.x; t < C * (N / 8); t += NTH) cpAsync16(Ws + (size_t)t * 8, Wp + (size_t)t * 8, true);
#else
  {
    const int k0 = (int)threadIdx.x / (N / 8), c0 = ((int)threadIdx.x % (N / 8)) * 8;
#pragma unroll
    for (int it = 0; it < (C * (N / 8) + NTH - 1) / NTH; ++it) {
      int k = k0 + it * (NTH / (N / 8));
      if ((C * (N / 8)) % NTH == 0 || k < C) cpAsync16(Ws + k * LDW + c0, Wp + (size_t)k * N + c0, true);
    }
  }
#endif
  cpCommit();
  lnRowsToShared<C, R, WARPS, PT, false, LN_ROWS_IN_FLIGHT, false>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                              lnScale, lnOffset, Xs, LDX, warp, lane);
  int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  float rb0 = (rowBias && row0 + lr0 < rows) ? __ldg(rowBias + row0 + lr0) : 0.f;
  float rb1 = (rowBias && row0 + lr1 < rows) ? __ldg(rowBias + row0 + lr1) : 0.f;
  cpWait<0>();
  __syncthreads();
  float acc[N / 8][4] = {};
#if LF_M8N8K4
  if constexpr (N == 16) {
    // one m8n8k4 column block is exactly this projection's N. A from the LN'd rows in shared, one 8-byte read a 4-k
    // chunk; B from the stage, four contiguous k under the lane's column. The stage's row here is the column (brow),
    // not a key-row offset - this kernel holds the whole C*N weight - so the swizzle is (brow & (C/8-1)) << 3, and
    // since 4*kb has its low two bits clear and the XOR only touches bits 3-4, one uint2 never crosses an 8-half group.
    // A is read, not held: preloading it was v2, 16.10 against 16.08 (dev notes), for 64 registers this does not spend.
    const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
    const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
    const int swb = (brow & (C / 8 - 1)) << 3;
    const half* ar = Xs + (warp * 16 + arow) * LDX;
    const half* br = Ws + brow * C;
    float d8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < C / 4; ++kb) {
      const uint2 aa = *reinterpret_cast<const uint2*>(ar + 4 * kb);
      const uint2 bb = *reinterpret_cast<const uint2*>(br + (4 * kb ^ swb));
      mmaM8N8K4(d8, aa.x, aa.y, bb.x, bb.y);
    }
    float s4[4];
    m8Retile(d8, 0, s4);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[0][i] = s4[i];
    m8Retile(d8, 1, s4);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[1][i] = s4[i];
  } else
#endif
  {
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t xa[2][4], f[2][4];
  ldsm4(xa[0], Xs + (warp * 16 + (lane & 15)) * LDX + cl);
  ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int xcur = ks & 1;
#pragma unroll
    for (int n2 = 0; n2 < N / 16; ++n2) {
      const int cur = (ks * (N / 16) + n2) & 1;
      if (n2 + 1 < N / 16) ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (n2 + 1) * 16 + cl);
      else if (ks + 1 < KS) {
        ldsm4(xa[xcur ^ 1], Xs + (warp * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + cl);
        ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + cl);
      }
      mma16816(acc[2 * n2], xa[xcur], f[cur][0], f[cur][1]); mma16816(acc[2 * n2 + 1], xa[xcur], f[cur][2], f[cur][3]);
    }
  }
  }
  __syncthreads();
#pragma unroll
  for (int nt = 0; nt < N / 8; ++nt) {
    int h = nt * 8 + tig * 2;
    Os[h * LDO + lr0] = acc[nt][0] + rb0; Os[(h + 1) * LDO + lr0] = acc[nt][1] + rb0;
    Os[h * LDO + lr1] = acc[nt][2] + rb1; Os[(h + 1) * LDO + lr1] = acc[nt][3] + rb1;
  }
  __syncthreads();
  if (biasOut) {
    const int r = (int)threadIdx.x & (R - 1), h0 = (int)threadIdx.x / R;
    if (row0 + r >= rows) return;
    unsigned ij = (unsigned)(r0 + row0 + r), ul = (unsigned)L, i = ij / ul, j = ij - i * ul;
    const float pm = pairMask ? 1e9f * (__ldg(pairMask + ij) - 1.f) : 0.f;
    if (tr) { unsigned x = i; i = j; j = x; }
#if LF_GRID_LEAN_DIRECT4_SM89
    if constexpr (GRID4) {
      // The lean grid scatter has no mask or clamp. Each destination column owns at most one pad column.
#pragma unroll
      for (int h = h0; h < 4; h += NTH / R) {
        half* dst = biasOut + ((size_t)h * L + i) * stride;
        dst[j] = fromF<half>(LOG2E * Os[h * LDO + r]);
        if (j < (unsigned)(stride - L)) dst[L + j] = fromF<half>(0.f);
      }
      return;
    }
#endif
    for (int h = h0; h < H; h += NTH / R) {
      float v = Os[h * LDO + r] + pm;
      biasOut[((size_t)h * L + i) * stride + j] = __float2half(fmaxf(v * LOG2E, -6e4f));
      if (j == ul - 1) for (int pad = L; pad < stride; ++pad) biasOut[((size_t)h * L + i) * stride + pad] = __float2half(0.f);
    }
    return;
  }
  const int h0 = (int)threadIdx.x / R, r = (int)threadIdx.x % R;
  if (row0 + r < rows) {
#pragma unroll
    for (int it = 0; it < (N * R + NTH - 1) / NTH; ++it) {
      int h = h0 + it * (NTH / R);
      if ((N * R) % NTH == 0 || h < N) out[(size_t)h * rows + row0 + r] = Os[h * LDO + r];
    }
  }
}
#else
;
#endif
// (Hopper: the single track's pair logits on wgmma - lnh90.cuh, included below once the helpers it shares are)
#ifndef LF_NO_GRID90
#define LF_NO_GRID90 0
#endif
#if LF_NO_GRID90 != 0 && LF_NO_GRID90 != 1
#error "LF_NO_GRID90 must be 0 or 1"
#endif
#ifndef LF_NO_C128_FUSED
#define LF_NO_C128_FUSED 0
#endif
#if LF_NO_C128_FUSED != 0 && LF_NO_C128_FUSED != 1
#error "LF_NO_C128_FUSED must be 0 or 1"
#endif
#if defined(LF_EF2_MAIN_TU) && LF_EF2_ONLY
#define LF_EF2_NO_GRID90 1
#else
#define LF_EF2_NO_GRID90 0
#endif
#define LF_SKIP_GRID90 (LF_EF2_NO_GRID90 || LF_NO_GRID90)
namespace lnh90 {
#if LF_SKIP_GRID90
inline bool run(bool, const float*, const float*, const float*, const half*, float*, size_t, const float*) {
#if LF_NO_GRID90
  fprintf(stderr, "lnh90: unexpected lnh90::run with LF_NO_GRID90=1. Rebuild with --define=LF_NO_GRID90=0\n");
#else
  fprintf(stderr, "cf-ef2: unexpected lnh90::run. Rebuild with --define=LF_EF2_ONLY=0\n");
#endif
  lfExit(1);
  return false;
}
inline bool run16H8(bool, const float*, const float*, const float*, const half*, half*, size_t, int, int) {
#if LF_NO_GRID90
  fprintf(stderr, "lnh90: unexpected lnh90::run16H8 with LF_NO_GRID90=1. Rebuild with --define=LF_NO_GRID90=0\n");
#else
  fprintf(stderr, "cf-ef2: unexpected lnh90::run16H8. Rebuild with --define=LF_EF2_ONLY=0\n");
#endif
  lfExit(1);
  return false;
}
#else
inline bool run(bool pair16, const float* x, const float* scale, const float* offset, const half* W, float* out, size_t rows, const float* rowBias);
inline bool run16H8(bool pair16, const float* x, const float* scale, const float* offset, const half* W, half* out, size_t rows, int L, int stride);
#endif
}
template <int N, int C = 128>
LF_ONCE_T void lnHeadsRaw(const float* x, const float* scale, const float* offset, const half* w, float* out, size_t rows,
                       half* biasOut = nullptr, int L = 0, int H = 0, int stride = 0, bool tr = false, size_t r0 = 0,
                       const float* pairMask = nullptr, const float* rowBias = nullptr)
#if LF_BODY_T
{
  if constexpr (N == 16 && C == 128) {
    if (biasOut && !out && H == 8 && !tr && r0 == 0 && !pairMask && !rowBias && PAIR16) {
      if (lnh90::run16H8(true, x, scale, offset, w, biasOut, rows, L, stride)) return;
    }
  }
  constexpr int WARPS = 8, R = 16 * WARPS;      // (raw pointers: AF2's pair-bias pass)
  size_t smem = (size_t)R * (C + 8) * 2 + (size_t)C * (N + 8) * 2;
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    const half* w8 = m8Runnable() ? gridInTilesT(w, C, N, N, N) : w;
    if (!attr) { smemAttr((lnHeadsK<C, N, WARPS, PT>), (int)smem); attr = true; }
    lnHeadsK<C, N, WARPS, PT><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      x, scale, offset, w8, out, rows, biasOut, L, H, stride, tr, r0, pairMask, rowBias));
}
#else
;
#endif
template <int N, int C = 128>
inline void lnHeads128(const float* x, const std::string& scale, const std::string& offset, const std::string& w,
                       float* out, size_t rows, const float* rowBias = nullptr) {
  if constexpr (N == 16 && C == 128)       // (a Hopper card: lnh90.cuh)
    if (lnh90::run(PAIR16, x, W(scale), W(offset), Wh(w), out, rows, rowBias)) return;
  lnHeadsRaw<N, C>(x, W(scale), W(offset), Wh(w), out, rows, nullptr, 0, 0, 0, false, 0, nullptr, rowBias);
}

// The grid attention's input projection: LN(pair row) -> q, k, v, gate (C x NQ), for output rows
// q0 .. q0+rows of the attention's (row, position) order; in the column direction (tr) output row
// (r, j) reads pair row (j, r), so the transposed copy the unfused form made is never written.
// With `bias` (only when one call covers every row), it also writes the pair bias - LN(pair) times
// the (C, 16) zero-padded bias projection, heads < 16 - straight into the flash kernel's
// [h][i][stride] f16 layout, scaled by log2(e), (i, j) swapped where `swap`.
// a key's place in flash8's transposed V (fp8VtK's order within each 64-key group)
__host__ __device__ inline int vtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}
// gridInK's dynamic shared memory (its launchers', and its own __launch_bounds__')
constexpr size_t gridInSmem(int warps, int nc = 64, int C = 128) {
  size_t xr = (size_t)16 * warps * (C + 8) * 2, st = (size_t)C * (nc + 8) * 2, ys = (size_t)16 * warps * (nc + 8) * 2;
  return st + (xr > st + ys ? xr : st + ys);
}
// FP16 sums in gridInK (sm_120, and sm_89 since FoldBench passed it on an L40S, FASTER.md; --approx). Alone, OpenBind-0 --approx on an RTX PRO 6000, six seeds, mean DockQ x 100: +0.75
// [+0.02, +1.54], where the bound is -2
#ifndef LF_GRID_IN_H16
#define LF_GRID_IN_H16 1
#endif
#ifndef LF_GRID_IN_H16_SM89
#define LF_GRID_IN_H16_SM89 1
#endif
constexpr int gridInMinB(int C, int WARPS, int NCI, int MT) {
  return (WARPS == 4 && NCI == 64 && MT == 1 && (C == 128 || C == 64)) ? 3
       : (((WARPS == 8 && NCI == 64 && MT == 1) || (WARPS == 4 && NCI == 32 && MT == 2)) && (C == 128 || C == 64)) ? 2 : 1;
}
template <int C, int NQ, int WARPS, class PT = float, int NCI = 64, int MT = 1,
          int MINB = gridInMinB(C, WARPS, NCI, MT), bool HACC = false,
          bool VT16 = false,   // VT16 (with vt8, whole grid rows): a tile's 16 rows are 16 aligned keys of one grid row, so v is stored 16 bytes at a time
          bool NOGATE = false // NOGATE: go12's (flash.cuh) - q, k and v alone, the gate quarter neither staged, multiplied nor written
#if LF_TRIM16_SM89
          , bool TRIM16 = false // RF3 sm_89 opt-in (-DLF_TRIM16_SM89=1): Q/K/V mantissa trims (+ optional pre-affine 1/16 LN when LF_TRIM16_SM89_LN=1)
#endif
          >
__global__ void __launch_bounds__(WARPS * 32, fitBlocks(MINB, gridInSmem(WARPS, NCI, C))) gridInK(const float* __restrict__ pair, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ Wq, half* __restrict__ out, int n, size_t q0,
    size_t rows, bool tr, const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap,
    const float* __restrict__ qb = nullptr,      // qb: a bias on the NQ projected columns (AF2's gate bias), or none
    uint8_t* __restrict__ kv8 = nullptr,         // kv8: k and v written e4m3 here instead (flash8's K8, then V8, rows x NQ/4 each)
    uint8_t* __restrict__ vt8 = nullptr,         // vt8 (with kv8): v instead straight into flash8's transposed form - fp8VtK's,
                                                 // [grid row][dim][NK], each 64-key group in vtPerm64's order, its padding zero
    size_t wlo = 0, size_t whi = SIZE_MAX,       // q, k, v and gate for rows [wlo, whi) only (out, kv8 and vt8 from wlo, whole
                                                 // grid rows); every row's LN, and its bias where `bias` - see gridInRaw
    unsigned* __restrict__ pvOvf = nullptr,      // HACC: set where a sum of a live row passed FP16's range (fl90::pvOverflowed)
    float q8s = 0.f                              // q8s (with kv8): q written e4m3 too - GRID_Q8 below
#if LF_GRID_QG_PACK
    , bool qgPack = false
#endif
#if LF_VSMOOTH_SM89
    , const float* __restrict__ vCorr = nullptr
#endif
    )
#if LF_OWN_AF2_GRID
{
#if LF_TRIM16_SM89
  constexpr bool IS_TRIM16 = TRIM16;
#else
  constexpr bool IS_TRIM16 = false;
#endif
  if constexpr ((MT == 2 && LF_NEVER_PRE_AMPERE) ||                                           // (gridInRaw(): ccMajor() < 8)
                (IS_TRIM16 && LF_NEVER_ONLY_89) ||                                            // (gridInAt(): ccOf() == 89 && ptxVersion >= 89)
                (VT16 && LF_NEVER_FP8_TENSOR) ||                                              // (gridInAt(): kv8/vt8 require fp8Tensor())
                ((HACC || NOGATE || (WARPS == 16 && NCI == 16)) && LF_ON_SM90A)) LF_TRAP      // (gridInAt()/gridInRaw(): HACC 89/120, go12 89/12x, wide 12x; none on 9.0)
  constexpr int R = 16 * WARPS * MT, XR = 16 * WARPS, NTH = 32 * WARPS, LDX = C + 8, NC = NCI, LDW = NC + 8, KS = C / 16;   // NC: weight columns a stage
  // (the f16 P V accumulators are an sm_89 / sm_120 form: gridInAt asks for those instantiations whatever the
  // architecture, so a Volta build compiles them too, but it never launches one - the overflow word they report
  // to needs a card of 8.9 or 12 - and the m8n8k4 body below keeps its output in f32. They ask this instead.)
  constexpr bool HACC16 = HACC && !LF_M8N8K4;
  extern __shared__ __align__(16) unsigned char smem[];
  // stage 0 of Wst sits at smem[0 .. WSTG); Xs sits right after stage 0 during the prologue (aliasing stage 1 of Wst + YsBase,
  // which are only written after every warp has loaded its xa fragments from Xs), shrinking 4-warp NC=32 smem to 27.0 KB (2 blocks/SM on 64 KB T4)
  // (on a Volta the stages are [NC][C], k contiguous - m8n8k4's B layout - rather than [C][LDW]; that is a little
  // smaller either way, so gridInSmem's arithmetic, which __launch_bounds__ needs at compile time, is left as the bound)
#if LF_M8N8K4
  constexpr size_t WSTG = (size_t)NC * C;
#else
  constexpr size_t WSTG = (size_t)C * LDW;
#endif
  half* Wst = (half*)smem;                                         // two stages of [C][LDW] ([NC][C] on a Volta)
  half* Xs = Wst + WSTG;                                           // [XR][LDX] in prologue
  half* YsBase = Wst + 2 * WSTG;                                   // [WARPS * 16][LDW] in chunk loop
  half* Wbs = Wst;                                                 // [C][24], the bias projection (reuses Wst after chunks)
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  static_assert(!VT16 || (MT == 1 && NCI == 64), "VT16: one 16-row tile a warp, 64 columns a stage");
  // the first row of 16-row tile t of the block, and how many of its rows are there (VT16: a grid row's last tile is short)
  auto tileAt = [&](int t, int& len) -> size_t {
    len = 16;
    if constexpr (VT16) {
      const unsigned T = blockIdx.x * (unsigned)(R / 16) + t, per = ((unsigned)n + 15) / 16, gr = T / per, p0 = (T - gr * per) * 16;
      if (p0 + 16 > (unsigned)n) len = n - p0;
      return (size_t)gr * n + p0;
    } else return row0 + t * 16;
  };
  int tileLen; const size_t tile0 = tileAt(warp, tileLen);
#if LF_M8N8K4
  // (Wq is gridInTilesT's transpose of the weight here: a chunk's NC*C halves are contiguous in it, so a stage is one
  // plain run - a thread's 16 bytes, ITER times - and a fragment's B one 8-byte read of the row it lands in)
  constexpr int ITER = (NC * C / 8 + NTH - 1) / NTH;
  const int wOff0 = (int)threadIdx.x * 8;
  auto stage = [&](int j, int st, auto&& op) {
    half* w = Wst + st * WSTG + wOff0;
    const half* s = Wq + (size_t)j * WSTG + wOff0;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      if ((NC * C / 8) % NTH != 0 && (it * NTH + (int)threadIdx.x) * 8 >= NC * C) break;
      op(it, w + it * NTH * 8, s + (size_t)it * NTH * 8);
    }
  };
#else
  constexpr int ITER = (C * (NC / 8) + NTH - 1) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0 = ((int)threadIdx.x % (NC / 8)) * 8;
  const int wOff0 = k0 * LDW + c0;
  const half* wq0 = Wq + (size_t)k0 * NQ + c0;
  auto stage = [&](int j, int st, auto&& op) {
    half* w = Wst + st * C * LDW + wOff0;
    const half* s = wq0 + j * NC;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      op(it, w + it * (NTH / (NC / 8)) * LDW, s + (size_t)it * (NTH / (NC / 8)) * NQ);
    }
  };
#endif
  auto issue = [&](int j, int st) { stage(j, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
#if LF_REG_STAGES
  RegStage<ITER> next;                // (sm_75: the next chunk's weights held in registers across this chunk)
#endif
  issue(0, 0);
#if LF_M8N8K4
  uint32_t xa[MT][C / 4][2];
#else
  uint32_t xa[MT][KS][4];
#endif
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    if (mt > 0) __syncthreads();
#if LF_TRIM16_SM89
    lnRowsToShared<C, XR, WARPS, PT, false, LN_ROWS_IN_FLIGHT, true, TRIM16 && HACC16 && LF_TRIM16_SM89_LN>(pair, [&](int r) {
#else
    lnRowsToShared<C, XR, WARPS, PT>(pair, [&](int r) {
#endif
        size_t q;
        if constexpr (VT16) { int len; q = tileAt(r >> 4, len) + (r & 15); if ((r & 15) >= len) return (size_t)SIZE_MAX; }
        else q = row0 + (MT == 1 ? r : ((r >> 4) * MT + mt) * 16 + (r & 15));
        if (q >= rows) return (size_t)SIZE_MAX;
        size_t Q = q0 + q;
        if (!tr) return Q;
        unsigned u = (unsigned)Q, a = u / (unsigned)n;           // 32-bit: a 64-bit divide is ~70 instructions
        return (size_t)(u - a * (unsigned)n) * n + a;
      }, lnScale, lnOffset, Xs, LDX, warp, lane);
    if (mt + 1 == MT) {
#if !LF_REG_STAGES
      cpWait<0>();
#endif
    }
    __syncthreads();
#if LF_M8N8K4
    // (the m8n8k4 A layout: a thread's row 8*rb + (lane&3) + 4*hi, four k a register pair - Xs is the weights'
    // prologue aliasing space and the Ys scratch after it, so these stay in registers)
    const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
    const half* ar = Xs + (warp * 16 + arow) * LDX;
#pragma unroll
    for (int kb = 0; kb < C / 4; ++kb) {
      const uint2 t = *reinterpret_cast<const uint2*>(ar + 4 * kb);
      xa[mt][kb][0] = t.x; xa[mt][kb][1] = t.y;
    }
#else
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[mt][ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
#endif
  }
  __syncthreads();
  static_assert(!NOGATE || (3 * (NQ / 4)) % NC == 0, "NOGATE: the gate quarter whole chunks");
  const int chunks = (NOGATE ? 3 * (NQ / 4) : NQ) / NC;
  const size_t wRows = (whi < rows ? whi : rows) - wlo;
  // a block of rows wholly outside the window: its LN'd rows to the bias alone (block-uniform, so its barriers are)
  size_t blk0 = row0, blk1 = row0 + R;
  if constexpr (VT16) { int len; blk0 = tileAt(0, len); blk1 = tileAt(R / 16 - 1, len) + 16; }
  if (blk0 >= wlo + wRows || blk1 <= wlo) {
    if (!bias) return;
    cpWait<0>();
    __syncthreads();
#if LF_M8N8K4
    for (int t = threadIdx.x; t * 8 < C * 16; t += NTH) cpAsync16(Wbs + t * 8, Wb + t * 8, true);
#else
    for (int t = threadIdx.x; t < C * 2; t += NTH) {
      int k = t / 2, c = (t % 2) * 8;
      cpAsync16(Wbs + k * 24 + c, Wb + (size_t)k * 16 + c, true);
    }
#endif
    cpCommit();
    goto biasOnly;
  }
  {
#if !LF_REG_STAGES
  if (1 < chunks) issue(1, 1);
  else if (bias) {
    const int kb0 = (int)threadIdx.x >> 1, cb0 = ((int)threadIdx.x & 1) * 8;
#pragma unroll
    for (int it = 0; it < (C * 2 + NTH - 1) / NTH; ++it) {
      int k = kb0 + it * (NTH / 2);
      if ((C * 2) % NTH == 0 || k < C) cpAsync16(Wbs + k * 24 + cb0, Wb + (size_t)k * 16 + cb0, true);
    }
    cpCommit();
  }
#endif
  const int r_base = lane / (NC / 8), c_out = (lane % (NC / 8)) * 8;
  for (int j = 0; j < chunks; ++j) {
    int st = j & 1;
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, st ^ 1, [&](int i, half*, const half* src) { next.load(i, src); });
#endif
    // the bias read BEFORE the MMAs, so its global latency hides behind them: read after, the adds waiting on it were a
    // fifth of the kernel's stall samples (ncu, AF2 at 600 residues); the same adds, so byte-identical
    float2 qbv[NC / 8];
    if (qb && j * NC >= 3 * (NQ / 4)) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + j * NC + nt * 8 + tig * 2));
    }
#if LF_REG_STAGES
    __syncthreads();
#else
    if (j > 0) {
      cpWait<0>();
      __syncthreads();
      if (j + 1 < chunks) issue(j + 1, st ^ 1);
      else if (bias) {
        const int kb0 = (int)threadIdx.x >> 1, cb0 = ((int)threadIdx.x & 1) * 8;
#pragma unroll
        for (int it = 0; it < (C * 2 + NTH - 1) / NTH; ++it) {
          int k = kb0 + it * (NTH / 2);
          if ((C * 2) % NTH == 0 || k < C) cpAsync16(Wbs + k * 24 + cb0, Wb + (size_t)k * 16 + cb0, true);
        }
        cpCommit();
      }
    }
#endif
#if LF_M8N8K4
    const half* w = Wst + st * WSTG;
    float acc[MT][NC / 8][4] = {};
    {
      // a 16-column block of the stage at a time: its own 16 columns of B, one 8-byte read a lane a 4-k chunk and
      // shared by every row tile (MT), accumulated over C/4 of them into one 16x16 grid m8Retile puts back
      const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
      const int swb = (brow & (C / 8 - 1)) << 3;
      float d8[MT][8];
#pragma unroll
      for (int cb = 0; cb < NC / 16; ++cb) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int i = 0; i < 8; ++i) d8[mt][i] = 0.f;
        const half* r0 = w + (cb * 16 + brow) * C;
#pragma unroll
        for (int kb = 0; kb < C / 4; ++kb) {
          const uint2 bb = *reinterpret_cast<const uint2*>(r0 + (4 * kb ^ swb));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mmaM8N8K4(d8[mt], xa[mt][kb][0], xa[mt][kb][1], bb.x, bb.y);
        }
        float s4[4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          m8Retile(d8[mt], 0, s4); for (int i = 0; i < 4; ++i) acc[mt][2 * cb][i] = s4[i];
          m8Retile(d8[mt], 1, s4); for (int i = 0; i < 4; ++i) acc[mt][2 * cb + 1][i] = s4[i];
        }
      }
    }
#else
    const half* w = Wst + st * C * LDW;
    using AT = std::conditional_t<HACC, uint32_t, float>;
    AT acc[MT][NC / 8][HACC ? 2 : 4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f[2][4];
    ldsm4t(f[0], w + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        const int cur = (ks * (NC / 16) + n2) & 1;
        if (n2 + 1 < NC / 16) ldsm4t(f[cur ^ 1], w + (ks * 16 + kl) * LDW + (n2 + 1) * 16 + cl);
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + ((ks + 1) * 16 + kl) * LDW + cl);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          if constexpr (HACC) {
            mma16816h(acc[mt][2 * n2], xa[mt][ks], f[cur][0], f[cur][1]);
            mma16816h(acc[mt][2 * n2 + 1], xa[mt][ks], f[cur][2], f[cur][3]);
          } else {
            mma16816(acc[mt][2 * n2], xa[mt][ks], f[cur][0], f[cur][1]);
            mma16816(acc[mt][2 * n2 + 1], xa[mt][ks], f[cur][2], f[cur][3]);
          }
        }
      }
    }
#endif
    if (qb && j * NC >= 3 * (NQ / 4)) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        if constexpr (HACC) {
          const half2 bh = __floats2half2_rn(qbv[nt].x, qbv[nt].y);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            acc[mt][nt][0] = asU32(__hadd2(asH2(acc[mt][nt][0]), bh));
            acc[mt][nt][1] = asU32(__hadd2(asH2(acc[mt][nt][1]), bh));
          }
        } else {
          float b0 = qbv[nt].x, b1 = qbv[nt].y;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            acc[mt][nt][0] += b0; acc[mt][nt][1] += b1; acc[mt][nt][2] += b0; acc[mt][nt][3] += b1;
          }
        }
      }
    }
    // through the warp's own rows of YsBase (16 x LDW per warp) so a
    // store is 16 bytes a lane, whole 128-byte rows, rather than 4 bytes in each of 8 rows: 781 -> 595 ms
    // over a 1,044-token fold's 424 calls, 59.1 -> 44.8 at 261, the fold byte-identical
    half* Ys = YsBase + warp * 16 * LDW;
    constexpr int WQ = NQ / 4;
#if LF_GRID_QG_PACK
    const bool packQg = LF_GRID_Q8_DEVICE && kv8 && q8s != 0.f && qgPack;
    const int outStride = packQg ? (3 * WQ / 2) : NQ;
    const int gateBase = packQg ? (WQ / 2 - 3 * WQ) : 0;
#else
    constexpr int outStride = NQ, gateBase = 0;
#endif
#if LF_VSMOOTH_SM89
    const bool subV = (vCorr != nullptr) && kv8 && (j * NC >= 2 * WQ) && (j * NC < 3 * WQ);
#endif
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      if (mt > 0) __syncwarp();
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        int c = nt * 8 + tig * 2;
#if LF_VSMOOTH_SM89
        if (subV) {
          const float2 vc = __ldg(reinterpret_cast<const float2*>(vCorr + (j * NC - 2 * WQ) + c));
          if constexpr (HACC16) {
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&acc[mt][nt][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&acc[mt][nt][1]));
            *reinterpret_cast<half2*>(Ys + g * LDW + c) = __floats2half2_rn(f0.x - vc.x, f0.y - vc.y);
            *reinterpret_cast<half2*>(Ys + (g + 8) * LDW + c) = __floats2half2_rn(f1.x - vc.x, f1.y - vc.y);
          } else {
            *reinterpret_cast<half2*>(Ys + g * LDW + c) = __floats2half2_rn(acc[mt][nt][0] - vc.x, acc[mt][nt][1] - vc.y);
            *reinterpret_cast<half2*>(Ys + (g + 8) * LDW + c) = __floats2half2_rn(acc[mt][nt][2] - vc.x, acc[mt][nt][3] - vc.y);
          }
        } else
#endif
        {
          if constexpr (HACC16) {
            *reinterpret_cast<uint32_t*>(Ys + g * LDW + c) = acc[mt][nt][0];
            *reinterpret_cast<uint32_t*>(Ys + (g + 8) * LDW + c) = acc[mt][nt][1];
          } else {
            *reinterpret_cast<half2*>(Ys + g * LDW + c) = __floats2half2_rn(acc[mt][nt][0], acc[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * LDW + c) = __floats2half2_rn(acc[mt][nt][2], acc[mt][nt][3]);
          }
        }
      }
      __syncwarp();
      size_t tileRow0 = VT16 ? tile0 : row0 + (warp * MT + mt) * 16;
      if constexpr (HACC16) {     // (here, before e4m3's saturation or a gate's sigmoid could hide an Inf or a NaN)
        const auto live = [&](int r) { const size_t row = tileRow0 + r; return row < rows && row >= wlo && row - wlo < wRows && (!VT16 || r < tileLen); };
        const bool a = live(g), b = live(g + 8);
        uint32_t ca = 0u, cb = 0u, zero = 0u;      // 0 x a finite value adds nothing, 0 x an Inf or a NaN leaves a NaN there: an instruction for two values
        asm volatile("" : "+r"(zero));
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(ca) : "r"(acc[mt][nt][0]), "r"(zero));
          asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(cb) : "r"(acc[mt][nt][1]), "r"(zero));
        }
        const bool bad = (a && (ca & 0x7FFF7FFFu)) || (b && (cb & 0x7FFF7FFFu));
        if (bad && pvOvf) atomicExch(pvOvf, 1u);
      }
      if (VT16 && j * NC >= 2 * WQ && j * NC < 3 * WQ) {
        // v: a lane takes two columns down the tile's 16 keys, vtPerm64's order - word w is keys 2w, 2w+1, 2w+8, 2w+9
        if (tile0 < rows && tile0 >= wlo && tile0 - wlo < wRows) {
          const unsigned nk = ((unsigned)n + 63u) & ~63u, tr0 = (unsigned)(tile0 - wlo), gr = tr0 / (unsigned)n, p0 = tr0 - gr * (unsigned)n;
          uint32_t b[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const uint32_t x = *reinterpret_cast<const uint32_t*>(Ys + i * LDW + lane * 2);
            __half2_raw f; f.x = (unsigned short)(x & 0xFFFF); f.y = (unsigned short)(x >> 16);
            b[i] = i < tileLen ? (uint32_t)__nv_cvt_halfraw2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3) : 0u;
          }
          uint32_t w0[4], w1[4];
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t x0 = b[2 * w], x1 = b[2 * w + 1], x2 = b[2 * w + 8], x3 = b[2 * w + 9];
            w0[w] = (x0 & 0xFF) | (x1 & 0xFF) << 8 | (x2 & 0xFF) << 16 | (x3 & 0xFF) << 24;
            w1[w] = (x0 >> 8 & 0xFF) | (x1 >> 8 & 0xFF) << 8 | (x2 >> 8 & 0xFF) << 16 | (x3 >> 8 & 0xFF) << 24;
          }
          uint8_t* col = vt8 + ((size_t)gr * WQ + (j * NC) % WQ + lane * 2) * nk;
          *reinterpret_cast<uint4*>(col + p0) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
          *reinterpret_cast<uint4*>(col + nk + p0) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
          if (p0 + 16 >= (unsigned)n)                  // (a grid row's last tile zeroes the padding)
            for (unsigned q = p0 + 16; q < nk; q += 16) {
              *reinterpret_cast<uint4*>(col + q) = make_uint4(0, 0, 0, 0);
              *reinterpret_cast<uint4*>(col + nk + q) = make_uint4(0, 0, 0, 0);
            }
        }
      } else if (kv8 && j * NC >= WQ && j * NC < 3 * WQ) {        // k or v: e4m3, 8 bytes a lane
        const bool isV = j * NC >= 2 * WQ;
        uint8_t* dst = kv8 + (isV ? wRows * WQ : (size_t)0) + (j * NC) % WQ;
        auto e2 = [](uint32_t h) -> uint32_t {
          __half2_raw r; r.x = (unsigned short)(h & 0xFFFF); r.y = (unsigned short)(h >> 16);
          return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
        };
#pragma unroll
        for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
          int r = i * (32 / (NC / 8)) + lane / (NC / 8), c = (lane % (NC / 8)) * 8;
          size_t row = tileRow0 + r;
          if (row < rows && row >= wlo && row - wlo < wRows && (!VT16 || r < tileLen)) {
            row -= wlo;
            uint4 h = *reinterpret_cast<const uint4*>(Ys + r * LDW + c);
            uint2 v8 = make_uint2(e2(h.x) | e2(h.y) << 16, e2(h.z) | e2(h.w) << 16);
            if (isV && vt8) {
              // byte by byte into [grid row][dim][NK], a grid row's last key also zeroing its group's padding
              const unsigned nk = ((unsigned)n + 63u) & ~63u, gr = (unsigned)row / (unsigned)n, pos = (unsigned)row - gr * (unsigned)n;
              uint8_t* col = vt8 + ((size_t)gr * WQ + (j * NC) % WQ + c) * nk + (pos & ~63u);
#pragma unroll
              for (int e = 0; e < 8; ++e)
                col[(size_t)e * nk + vtPerm64(pos & 63u)] = (uint8_t)((e < 4 ? v8.x >> (8 * e) : v8.y >> (8 * (e - 4))) & 0xFFu);
              if (pos == (unsigned)n - 1)
                for (unsigned lk = (pos & 63u) + 1; lk < 64 && (pos & ~63u) + lk < nk; ++lk)
#pragma unroll
                  for (int e = 0; e < 8; ++e) col[(size_t)e * nk + vtPerm64(lk)] = 0;
            } else *reinterpret_cast<uint2*>(dst + row * WQ + c) = v8;
          }
        }
#if LF_GRID_Q8_DEVICE
      } else if (kv8 && q8s != 0.f && j * NC < WQ) {       // q: e4m3 at the attention's scale, bytes at the head of its quarter
        auto q2 = [q8s](uint32_t h) -> uint32_t {            // (flash8's own conversion of the f16 query it would have read)
          const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h));
          const half2 b = __floats2half2_rn(a.x * q8s, a.y * q8s);
          __half2_raw r = *reinterpret_cast<const __half2_raw*>(&b);
          return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
        };
#pragma unroll
        for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
          int r = i * (32 / (NC / 8)) + lane / (NC / 8), c = (lane % (NC / 8)) * 8;
          size_t row = tileRow0 + r;
          if (row < rows && row >= wlo && row - wlo < wRows && (!VT16 || r < tileLen)) {
            uint4 h = *reinterpret_cast<const uint4*>(Ys + r * LDW + c);
            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out + (row - wlo) * outStride) + j * NC + c) =
              make_uint2(q2(h.x) | q2(h.y) << 16, q2(h.z) | q2(h.w) << 16);
          }
        }
#endif
      } else {
#pragma unroll
        for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
          int r = i * (32 / (NC / 8)) + r_base;
          size_t row = tileRow0 + r;
#if LF_TRIM16_SM89
          if (row < rows && row >= wlo && row - wlo < wRows && (!VT16 || r < tileLen)) {
            uint4 v = *reinterpret_cast<const uint4*>(Ys + r * LDW + c_out);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
            if constexpr (TRIM16 && HACC16) {
              using Round = bytes16::RoundBits<true>;
              const int col = j * NC;
              if (col < WQ) {
                v.x = bytes16::roundKV16x2<Round::q>(v.x); v.y = bytes16::roundKV16x2<Round::q>(v.y);
                v.z = bytes16::roundKV16x2<Round::q>(v.z); v.w = bytes16::roundKV16x2<Round::q>(v.w);
              } else if (col < 2 * WQ) {
                v.x = bytes16::roundKV16x2<Round::k>(v.x); v.y = bytes16::roundKV16x2<Round::k>(v.y);
                v.z = bytes16::roundKV16x2<Round::k>(v.z); v.w = bytes16::roundKV16x2<Round::k>(v.w);
              } else if (col < 3 * WQ) {
                v.x = bytes16::roundKV16x2<Round::v>(v.x); v.y = bytes16::roundKV16x2<Round::v>(v.y);
                v.z = bytes16::roundKV16x2<Round::v>(v.z); v.w = bytes16::roundKV16x2<Round::v>(v.w);
              }
            }
#endif
            *reinterpret_cast<uint4*>(out + (row - wlo) * outStride + j * NC + gateBase + c_out) = v;
          }
#else
          if (row < rows && row >= wlo && row - wlo < wRows && (!VT16 || r < tileLen))
            *reinterpret_cast<uint4*>(out + (row - wlo) * outStride + j * NC + gateBase + c_out) = *reinterpret_cast<const uint4*>(Ys + r * LDW + c_out);
#endif
        }
      }
    }
    __syncwarp();
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, st ^ 1, [&](int i, half* d, const half*) { next.store(i, d); });
    __syncthreads();
#endif
  }
  }
  if (bias) {
#if LF_REG_STAGES
    if (row0 < wlo + wRows && row0 + R > wlo) {     // (a block outside the window loaded it already)
#if LF_M8N8K4
      // (Wb is gridInTilesT's transpose of the bias projection here too: [16][C], contiguous, swizzled)
      for (int t = threadIdx.x; t * 8 < C * 16; t += NTH) cpAsync16(Wbs + t * 8, Wb + t * 8, true);
#else
      for (int t = threadIdx.x; t < C * 2; t += NTH) {
        int k = t / 2, c = (t % 2) * 8;
        cpAsync16(Wbs + k * 24 + c, Wb + (size_t)k * 16 + c, true);
      }
#endif
      cpCommit();
    }
#endif
  biasOnly:
    cpWait<0>();
    __syncthreads();
    float acc[MT][2][4] = {};
#if LF_M8N8K4
    {
      // (16 output columns: one 16-column block, the same m8n8k4 - both halves retiled, `heads <= 8` uses the first)
      const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
      const int swb = (brow & (C / 8 - 1)) << 3;
      const half* r0 = Wbs + brow * C;
      float d8[MT][8];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 8; ++i) d8[mt][i] = 0.f;
#pragma unroll
      for (int kb = 0; kb < C / 4; ++kb) {
        const uint2 bb = *reinterpret_cast<const uint2*>(r0 + (4 * kb ^ swb));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mmaM8N8K4(d8[mt], xa[mt][kb][0], xa[mt][kb][1], bb.x, bb.y);
      }
      float s4[4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        m8Retile(d8[mt], 0, s4); for (int i = 0; i < 4; ++i) acc[mt][0][i] = s4[i];
        m8Retile(d8[mt], 1, s4); for (int i = 0; i < 4; ++i) acc[mt][1][i] = s4[i];
      }
    }
#else
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f[2][4];
    ldsm4t(f[0], Wbs + kl * 24 + cl);
    if (heads <= 8) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4t(f[cur ^ 1], Wbs + ((ks + 1) * 16 + kl) * 24 + cl);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(acc[mt][0], xa[mt][ks], f[cur][0], f[cur][1]);
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4t(f[cur ^ 1], Wbs + ((ks + 1) * 16 + kl) * 24 + cl);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816(acc[mt][0], xa[mt][ks], f[cur][0], f[cur][1]);
          mma16816(acc[mt][1], xa[mt][ks], f[cur][2], f[cur][3]);
        }
      }
    }
#endif
    if (swap == tr) {
      half* Ys = YsBase + warp * 16 * 20;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) __syncwarp();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          if (nt == 1 && heads <= 8) break;
          int h = nt * 8 + tig * 2;
          Ys[h * 20 + g] = __float2half(LOG2E * acc[mt][nt][0]);
          Ys[(h + 1) * 20 + g] = __float2half(LOG2E * acc[mt][nt][1]);
          Ys[h * 20 + g + 8] = __float2half(LOG2E * acc[mt][nt][2]);
          Ys[(h + 1) * 20 + g + 8] = __float2half(LOG2E * acc[mt][nt][3]);
        }
        __syncwarp();
        int r = lane & 15;
        size_t q = (VT16 ? tile0 : row0 + (warp * MT + mt) * 16) + r;
        if (q < rows && (!VT16 || r < tileLen)) {
          unsigned Q = (unsigned)(q0 + q), qa = Q / (unsigned)n, qb = Q - qa * (unsigned)n;
          size_t base = (size_t)qa * stride + qb, hStep = (size_t)n * stride;
          for (int h = lane >> 4; h < heads; h += 2) bias[h * hStep + base] = Ys[h * 20 + r];
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        size_t r0 = (VT16 ? tile0 : row0 + (warp * MT + mt) * 16) + g;
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          size_t q = r0 + half8 * 8;
          if (q >= rows || (VT16 && g + half8 * 8 >= tileLen)) continue;
          unsigned Q = (unsigned)(q0 + q), qa = Q / (unsigned)n, qb = Q - qa * (unsigned)n;
          unsigned a = tr ? qb : qa, b = tr ? qa : qb;               // p = (a, b)
          size_t i = swap ? b : a, jj = swap ? a : b;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              int h = nt * 8 + tig * 2 + e;
              if (h < heads) bias[((size_t)h * n + i) * stride + jj] = __float2half(LOG2E * acc[mt][nt][half8 * 2 + e]);
            }
        }
      }
    }
  }
}
#else
;
#endif
// pair[(j, r)] += (gathered[(r, j)] Wout) for output rows q0 .. q0+rows (the column direction)
// WQ 4 (a T4's): the weight streamed through one buffer a quarter of K at a time (32 rows, 9 KB) where it was held whole (35 KB) -
// the block 26 KB, two an SM where the 52 KB form held one (4 warps); each quarter's copy behind a barrier, the second block
// hiding it
// LF_GOUT_M8_BF16: the m8 output product of gridOutK, which the float-output instances
// already take, extended to PT = __nv_bfloat16. Only when LF_ACC16 is off: that switch
// halves the accumulator to two half2 words, which is the real reason bf16 was excluded.
#ifndef LF_GOUT_M8_BF16
#define LF_GOUT_M8_BF16 1
#endif

template <int C, int WD, int WARPS, class PT = float, int WQ = 1,
          int MINB = (C == 128 && WD == 128 && WARPS == 4 && WQ == 1) ? (LF_ACC16 && !std::is_same_v<PT, float> ? 4 : 3) : (C <= 128 && WARPS == 4 && WQ == 4) ? 2 : 1>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, (C <= 128 && WARPS == 4 && WQ == 4) ? 2 : 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
gridOutK(const half* __restrict__ gathered, const half* __restrict__ Wout,
    float* __restrict__ pair, int n, size_t q0, size_t rows, bool tr, const float* __restrict__ ob = nullptr)
#if LF_OWN(1)
{
  // ob: the output projection's bias (AF2's and RoseTTAFold3's), or none
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDX = WD + 8, LDW = C + 8, KS = WD / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem; half* Xs = Ws + WD / WQ * LDW;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  // (braced: CUDA 12.2 compiled this `if constexpr` without braces as though the X loop below were inside it too, so
  // at WQ 4 the X tile was never loaded - every output its residual, pTM NaN - where CUDA 13 compiles it as written)
  if constexpr (WQ == 1) {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < WD * (C / 8) / NTH; ++it) {
      int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
  }
  {
    const int r0_ = (int)threadIdx.x / (WD / 8), c0 = ((int)threadIdx.x % (WD / 8)) * 8;
#pragma unroll
    for (int it = 0; it < R * (WD / 8) / NTH; ++it) {
      int r = r0_ + it * (NTH / (WD / 8));
      size_t q = row0 + r;
      cpAsync16(Xs + r * LDX + c0, gathered + (q < rows ? q : 0) * WD + c0, q < rows);
    }
  }
  cpCommit();
  // the residual's rows, read before the GEMM covers their latency, in the epilogue's layout: half hh of
  // the columns, piece i - row i * 2 + lane / 16 of the warp's 16, columns hh * 64 + (lane % 16) * 4 - so
  // the read-modify-write is 16 bytes a lane of whole rows, where a fragment's layout was 8 bytes in each
  // of 8 rows (ncu: 69% of the kernel's stall samples on those two lines)
  constexpr int EP = 16 * (C / 2) / 4 / 32, LPR = 32 / (C / 8);
  static_assert((C == 64 || C == 128) && WD == C, "the epilogue is laid out for C 64 or 128");
  const int rl0 = lane / (C / 8), cl0 = (lane % (C / 8)) * 4;
  // (a bf16 pair's rows held as their 16-bit words - 32 registers where float4s were 64; a third of the kernel's)
  constexpr bool PF = std::is_same_v<PT, float>;
  using PV = std::conditional_t<PF, float4, uint2>;
  unsigned pe[EP]; PV pv[2][EP];
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    size_t q = row0 + warp * 16 + i * LPR + rl0;
    if (q < rows) {
      unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;           // 32-bit: a 64-bit divide is ~70 instructions
      pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        if constexpr (PF) pv[hh][i] = pairLd4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0);
        else pv[hh][i] = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + (size_t)pe[i] * C + hh * (C / 2) + cl0);
      }
    } else pe[i] = ~0u;
  }
  cpWait<0>();
  __syncthreads();
  // (LF_ACC16: the 16 x C output accumulated in f16 over WD - AF2's 128 - 32 registers where f32 took 64)
  constexpr bool A16 = LF_ACC16 && !PF;
  // (the m8 product writes four f32 accumulators, so it is only reachable with A16 off;
  // maybe_unused because its only reader sits inside the m8 #if, which is empty off Volta)
  [[maybe_unused]] constexpr bool OM8 = PF || (LF_GOUT_M8_BF16 && !A16);
  using AT = std::conditional_t<A16, uint32_t, float>;
  AT acc[NT][A16 ? 2 : 4] = {};
#if LF_REG_STAGES
  // (sm_75, no cp.async: the next quarter loaded into registers before this quarter's MMAs, stored after them)
  constexpr int QPT = WQ > 1 ? WD / WQ * (C / 8) / NTH : 1;
  static_assert(WQ == 1 || WD / WQ * (C / 8) % NTH == 0, "a quarter is a whole number of pieces a thread");
  RegStage<QPT> nextW;
  auto loadQ = [&](int q) {
#pragma unroll
    for (int i = 0; i < QPT; ++i) {
      int t = i * NTH + threadIdx.x, k = t / (C / 8), c = (t % (C / 8)) * 8;
      nextW.load(i, Wout + (size_t)(q * (WD / WQ) + k) * C + c);
    }
  };
  auto storeQ = [&] {
#pragma unroll
    for (int i = 0; i < QPT; ++i) {
      int t = i * NTH + threadIdx.x, k = t / (C / 8), c = (t % (C / 8)) * 8;
      nextW.store(i, Ws + k * LDW + c);
    }
  };
  if constexpr (WQ > 1) loadQ(0);
#endif
#if LF_M8N8K4
  // a V100 (sm_70): Volta's own tensor core on 16 x 16 output blocks over four of k. The weight arrives in
  // gridInTilesT's [n][k] layout, where the WQ quarters split the OUTPUT COLUMNS - 32 contiguous n a quarter, one
  // contiguous copy - so each quarter accumulates over every k and A stays resident in Xs throughout, read WQ times.
  if constexpr (OM8) {
    constexpr int QB = C / WQ / 16;
    static_assert(C / WQ % 16 == 0 && QB * WQ * 2 == NT, "a quarter is whole 16-column blocks of the output");
    const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
    const int brow = 8 * (((lane >> 2) >> 1) & 1) + (lane & 3) + 4 * (lane >> 4);
    const int swb = (brow & (WD / 8 - 1)) << 3;
    const half* ar = Xs + (warp * 16 + arow) * LDX;
    const half* br = Ws + brow * WD;
    float s4[4];
#pragma unroll
    for (int q = 0; q < WQ; ++q) {
      if (q) __syncthreads();                  // every warp done with the quarter the one buffer holds
      for (int t = (int)threadIdx.x; t < (C / WQ) * (WD / 8); t += NTH) {
        int nq = t / (WD / 8), k8 = (t % (WD / 8)) * 8;
        cpAsync16(Ws + (size_t)nq * WD + k8, Wout + (size_t)(q * (C / WQ) + nq) * WD + k8, true);
      }
      cpCommit(); cpWait<0>();
      __syncthreads();
      float d8[QB][8];
#pragma unroll
      for (int cb = 0; cb < QB; ++cb)
#pragma unroll
        for (int i = 0; i < 8; ++i) d8[cb][i] = 0.f;
      // the whole of this quarter's columns over every k: A one 8-byte read a 4-k chunk, shared by the QB blocks
#pragma unroll
      for (int kb = 0; kb < WD / 4; ++kb) {
        const uint2 aa = *reinterpret_cast<const uint2*>(ar + 4 * kb);
        const int o = 4 * kb ^ swb;
#pragma unroll
        for (int cb = 0; cb < QB; ++cb) {
          const uint2 bb = *reinterpret_cast<const uint2*>(br + cb * 16 * WD + o);
          mmaM8N8K4(d8[cb], aa.x, aa.y, bb.x, bb.y);
        }
      }
#pragma unroll
      for (int cb = 0; cb < QB; ++cb) {
        m8Retile(d8[cb], 0, s4); for (int i = 0; i < 4; ++i) acc[2 * (q * QB + cb)][i] = s4[i];
        m8Retile(d8[cb], 1, s4); for (int i = 0; i < 4; ++i) acc[2 * (q * QB + cb) + 1][i] = s4[i];
      }
    }
  } else
#endif
  // (braced, as this file's own note at :1686 asks: an `else` that a #pragma'd loop follows directly is the
  // wrong-code pattern that cost two builds. The brace stays in both preprocessor states.)
  {
#pragma unroll
  for (int q = 0; q < WQ; ++q) {
    if constexpr (WQ > 1) {        // this quarter's weight rows into the one buffer, every warp done with the last quarter's
      if (q) __syncthreads();
#if LF_REG_STAGES
      storeQ();
      __syncthreads();
      if (q + 1 < WQ) loadQ(q + 1);
#else
      for (int t = threadIdx.x; t < WD / WQ * (C / 8); t += NTH) {
        int k = t / (C / 8), c = (t % (C / 8)) * 8;
        cpAsync16(Ws + k * LDW + c, Wout + (size_t)(q * (WD / WQ) + k) * C + c, true);
      }
      cpCommit(); cpWait<0>();
      __syncthreads();
#endif
    }
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t xa[2][4], f[2][4];
    ldsm4(xa[0], Xs + (warp * 16 + (lane & 15)) * LDX + (q * (KS / WQ)) * 16 + (lane >> 4) * 8);
    ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
    for (int kq = 0; kq < KS / WQ; ++kq) {
      const int ks = q * (KS / WQ) + kq, xcur = kq & 1;
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NT) ldsm4t(f[cur ^ 1], Ws + (kq * 16 + kl) * LDW + (et + 2) * 8 + cl);
        else if (kq + 1 < KS / WQ) {
          ldsm4(xa[xcur ^ 1], Xs + (warp * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + (lane >> 4) * 8);
          ldsm4t(f[cur ^ 1], Ws + ((kq + 1) * 16 + kl) * LDW + cl);
        }
        if constexpr (A16) { mma16816h(acc[et], xa[xcur], f[cur][0], f[cur][1]); mma16816h(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]); }
        else { mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]); mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]); }
      }
    }
  }
  }
  // the accumulators through the warp's own Xs rows (only it read them), 64 f32 columns at a time
  float* Ys = reinterpret_cast<float*>(Xs + warp * 16 * LDX);
  constexpr int LDY = C / 2 + 4;
  static_assert(16 * LDY * 4 <= 16 * LDX * 2, "a half of the warp's accumulators fits in its rows");
  __syncwarp();
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
    for (int e8 = 0; e8 < NT / 2; ++e8) {
      int et = hh * (NT / 2) + e8, c = e8 * 8 + tig * 2;
      if constexpr (A16) {
        *reinterpret_cast<float2*>(Ys + g * LDY + c) = __half22float2(asH2(acc[et][0]));
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = __half22float2(asH2(acc[et][1]));
      } else {
        *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < EP; ++i) {
      if (pe[i] == ~0u) continue;
      int rl = i * LPR + rl0;
      float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl0), v;
      if constexpr (PF) v = pv[hh][i];
      else {
        const float2 lo = p2f(*reinterpret_cast<const P162*>(&pv[hh][i].x)), hi = p2f(*reinterpret_cast<const P162*>(&pv[hh][i].y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
      }
      if (ob) {
        float4 b4 = *reinterpret_cast<const float4*>(ob + hh * (C / 2) + cl0);
        a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
      }
      v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
      pairSt4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0, v);
    }
    __syncwarp();
  }
}
#else
;
#endif
// gridOutK kept resident: a block stages the weight ONCE and walks the row tiles blockIdx.x, + gridDim.x, ... - the
// grid as many blocks as the card seats at once, where a block a tile restaged 35 KB of weight for every 17 KB of rows
// and a call's time stepped with the count of waves. XST 2: the next tile's rows in flight behind this tile's GEMM
template <int C, int WARPS, class PT, int XST, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
gridOutPK(const half* __restrict__ gathered, const half* __restrict__ Wout,
    float* __restrict__ pair, int n, size_t q0, size_t rows, bool tr, const float* __restrict__ ob)
#if LF_OWN(0)
{
  constexpr int WD = C, R = 16 * WARPS, NTH = 32 * WARPS, LDX = WD + 8, LDW = C + 8, KS = WD / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t tiles = (rows + R - 1) / R, nb = gridDim.x;
  {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < WD * (C / 8) / NTH; ++it) {
      int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
  }
  auto issueX = [&](size_t tile, int st) {
    half* Xd = Ws + WD * LDW + st * R * LDX;
    const size_t row0 = tile * R;
    const int r0_ = (int)threadIdx.x / (WD / 8), c0 = ((int)threadIdx.x % (WD / 8)) * 8;
#pragma unroll
    for (int it = 0; it < R * (WD / 8) / NTH; ++it) {
      int r = r0_ + it * (NTH / (WD / 8));
      size_t q = row0 + r;
      cpAsync16(Xd + r * LDX + c0, gathered + (q < rows ? q : 0) * WD + c0, q < rows);
    }
    cpCommit();
  };
  issueX(blockIdx.x, 0);
  constexpr int EP = 16 * (C / 2) / 4 / 32, LPR = 32 / (C / 8);
  static_assert(C == 64 || C == 128, "the epilogue is laid out for C 64 or 128");
  const int rl0 = lane / (C / 8), cl0 = (lane % (C / 8)) * 4;
  constexpr bool PF = std::is_same_v<PT, float>;
  using PV = std::conditional_t<PF, float4, uint2>;
  constexpr bool A16 = LF_ACC16 && !PF;
  using AT = std::conditional_t<A16, uint32_t, float>;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  int st = 0;
  for (size_t tile = blockIdx.x; tile < tiles; tile += nb) {
    const bool more = tile + nb < tiles;
    half* Xs = Ws + WD * LDW + st * R * LDX;
    const size_t row0 = tile * R;
    if constexpr (XST == 2) { if (more) issueX(tile + nb, st ^ 1); }
    unsigned pe[EP]; PV pv[2][EP];
#pragma unroll
    for (int i = 0; i < EP; ++i) {
      size_t q = row0 + warp * 16 + i * LPR + rl0;
      if (q < rows) {
        unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;
        pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          if constexpr (PF) pv[hh][i] = pairLd4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0);
          else pv[hh][i] = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + (size_t)pe[i] * C + hh * (C / 2) + cl0);
        }
      } else pe[i] = ~0u;
    }
    if constexpr (XST == 2) { if (more) { cpWait<1>(); } else { cpWait<0>(); } }
    else { cpWait<0>(); }
    __syncthreads();
    AT acc[NT][A16 ? 2 : 4] = {};
    {
      uint32_t xa[2][4], f[2][4];
      ldsm4(xa[0], Xs + (warp * 16 + (lane & 15)) * LDX + (lane >> 4) * 8);
      ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
      for (int kq = 0; kq < KS; ++kq) {
        const int xcur = kq & 1;
#pragma unroll
        for (int et = 0; et < NT; et += 2) {
          const int cur = (et >> 1) & 1;
          if (et + 2 < NT) { ldsm4t(f[cur ^ 1], Ws + (kq * 16 + kl) * LDW + (et + 2) * 8 + cl); }
          else if (kq + 1 < KS) {
            ldsm4(xa[xcur ^ 1], Xs + (warp * 16 + (lane & 15)) * LDX + (kq + 1) * 16 + (lane >> 4) * 8);
            ldsm4t(f[cur ^ 1], Ws + ((kq + 1) * 16 + kl) * LDW + cl);
          }
          if constexpr (A16) { mma16816h(acc[et], xa[xcur], f[cur][0], f[cur][1]); mma16816h(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]); }
          else { mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]); mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]); }
        }
      }
    }
    float* Ys = reinterpret_cast<float*>(Xs + warp * 16 * LDX);
    constexpr int LDY = C / 2 + 4;
    static_assert(16 * LDY * 4 <= 16 * LDX * 2, "a half of the warp's accumulators fits in its rows");
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int e8 = 0; e8 < NT / 2; ++e8) {
        int et = hh * (NT / 2) + e8, c = e8 * 8 + tig * 2;
        if constexpr (A16) {
          *reinterpret_cast<float2*>(Ys + g * LDY + c) = __half22float2(asH2(acc[et][0]));
          *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = __half22float2(asH2(acc[et][1]));
        } else {
          *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[et][0], acc[et][1]);
          *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
        }
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < EP; ++i) {
        if (pe[i] == ~0u) continue;
        int rl = i * LPR + rl0;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl0), v;
        if constexpr (PF) { v = pv[hh][i]; }
        else {
          const float2 lo = p2f(*reinterpret_cast<const P162*>(&pv[hh][i].x)), hi = p2f(*reinterpret_cast<const P162*>(&pv[hh][i].y));
          v = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        if (ob) {
          float4 b4 = *reinterpret_cast<const float4*>(ob + hh * (C / 2) + cl0);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
        pairSt4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0, v);
      }
      __syncwarp();
    }
    if (more) {
      __syncthreads();
      if constexpr (XST == 2) { st ^= 1; } else { issueX(tile + nb, 0); }
    }
  }
}
#else
;
#endif
#if LF_GATE_OUT_SM12
// gridOutK with the gate made here (go12, GeForce Blackwell): `gathered` comes UNGATED and gate = sigmoid(LN(pair) Wg + qb) is
// made from the very pair rows this kernel reads for the residual - LayerNormed by lnRowsToShared as gridInK takes them and
// multiplied in gridInK's order, so the logits are gridInK's f32 accumulators to the bit, rounded to f16 as it wrote them for
// the attention (the gate every epilogue read: flash8hSm12K's chain to the bit, flash8's and flashGrid2R's O / l rounded to f16
// once more ahead of it) - and applied to the gathered tile in the output product's A fragments (k-step ks's are the gate product's
// accumulators of column tiles 2 ks and 2 ks + 1). gridOutK's epilogue. A warp a 16-row tile, the block persistent over them
// with both weights resident, unpadded, row k's 16-byte chunk c at c ^ (k & 7) (ldmatrix.trans reads eight rows at one chunk:
// conflict-free): 64 KB, and a warp's 16 x 136 halves for its LN'd rows, then its gathered rows, then the epilogue's f32 rows -
// 100,352 bytes, one block of eight warps an SM, as gridOutK's 69.6 KB seats there
namespace go12 {
constexpr int GO_WARPS = 8, GO_LDX = 128 + 8;
constexpr size_t gridOutGSmem() { return (size_t)2 * 128 * 128 * 2 + (size_t)GO_WARPS * 16 * GO_LDX * 2; }
static_assert(gridOutGSmem() == 100352 && gridOutGSmem() + 1024 <= (100 << 10), "gridOutGK: one block an sm_89/sm_12x SM");
}
template <class PT>
__global__ void __launch_bounds__(go12::GO_WARPS * 32, 1)
gridOutGK(const half* __restrict__ gathered, const half* __restrict__ Wout, const half* __restrict__ Wq,
          const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const float* __restrict__ qb,
          float* __restrict__ pair, int n, size_t q0, size_t rows, bool tr, const float* __restrict__ ob)
#if LF_OWN(2)
{
  constexpr int C = 128, NQ = 4 * C, WARPS = go12::GO_WARPS, NTH = 32 * WARPS, LDX = go12::GO_LDX, KS = C / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem;                              // Wout [k][n]
  half* Wgs = Ws + C * C;                              // Wq's gate columns [k][n]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  half* Xw = Wgs + C * C + warp * 16 * LDX;            // the warp's 16 rows
  for (int t = threadIdx.x; t < C * (C / 8); t += NTH) {
    const int k = t / (C / 8), c = t % (C / 8), sw = (c ^ (k & 7)) * 8;
    cpAsync16(Ws + k * C + sw, Wout + (size_t)k * C + c * 8, true);
    cpAsync16(Wgs + k * C + sw, Wq + (size_t)k * NQ + 3 * C + c * 8, true);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  // a weight's B fragments for k-step ks and column tiles et, et + 1 (gridOutK's ldsm4t lanes): row ks * 16 + kl, chunk et + ch,
  // the row's low three bits the lane's
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), ch = lane >> 4, sx = lane & 7;
  auto wAt = [&](const half* w, int ks, int et) { return w + (ks * 16 + kl) * C + (((et + ch) ^ sx) << 3); };
  constexpr int EP = 16 * (C / 2) / 4 / 32, LPR = 32 / (C / 8);
  const int rl0 = lane / (C / 8), cl0 = (lane % (C / 8)) * 4;
  const size_t tiles = (rows + 15) / 16;
  for (size_t tile = (size_t)blockIdx.x * WARPS + warp; tile < tiles; tile += (size_t)gridDim.x * WARPS) {
    const size_t row0 = tile * 16;
    // the residual's rows first, in gridOutK's epilogue layout: their latency under the LayerNorm and both products
    unsigned pe[EP]; uint2 pv[2][EP];
#pragma unroll
    for (int i = 0; i < EP; ++i) {
      const size_t q = row0 + i * LPR + rl0;
      if (q < rows) {
        unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;           // 32-bit: a 64-bit divide is ~70 instructions
        pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          pv[hh][i] = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + (size_t)pe[i] * C + hh * (C / 2) + cl0);
      } else pe[i] = ~0u;
    }
    // the same rows LayerNormed as gridInK took them (its rowOf, its arithmetic), f16 into the warp's rows
    lnRowsToShared<C, 16, 1, PT>(pair, [&](int r) {
        const size_t q = row0 + r;
        if (q >= rows) return (size_t)SIZE_MAX;
        const size_t Q = q0 + q;
        if (!tr) return Q;
        unsigned u = (unsigned)Q, a = u / (unsigned)n;
        return (size_t)(u - a * (unsigned)n) * n + a;
      }, lnScale, lnOffset, Xw, LDX, 0, lane);
    __syncwarp();
    uint32_t la[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(la[ks], Xw + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8);
    __syncwarp();                                      // (every lane's LN'd rows read before the gathered rows overwrite them)
#pragma unroll
    for (int it = 0; it < 16 * (C / 8) / 32; ++it) {
      const int u = it * 32 + lane, r = u / (C / 8), c = (u % (C / 8)) * 8;
      const size_t q = row0 + r;
      cpAsync16(Xw + r * LDX + c, gathered + (q < rows ? q : 0) * C + c, q < rows);
    }
    cpCommit();
    // the gate's logits, under the gathered rows' copy: gridInK's products for its gate quarter, in its order
    float acc[NT][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        uint32_t f[4];
        ldsm4t(f, wAt(Wgs, ks, et));
        mma16816(acc[et], la[ks], f[0], f[1]); mma16816(acc[et + 1], la[ks], f[2], f[3]);
      }
    }
    cpWait<0>();
    __syncwarp();
    // O / l times sigmoid(logit + qb) as the flash kernels' epilogues took it, in f32, into f16 A fragments - the logit the f16
    // gridInK stored (unrounded it was up to half an f16 ulp from the gate the baseline applied)
    auto gt = [](uint32_t v, float g0, float g1) {
      const float2 a = __half22float2(asH2(v)), f = __half22float2(__floats2half2_rn(g0, g1));
      return pack2(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y)));
    };
    uint32_t ga[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t x[4];
      ldsm4(x, Xw + (lane & 15) * LDX + ks * 16 + (lane >> 4) * 8);
      const int c0 = ks * 16 + tig * 2;
      const float2 b0 = qb ? __ldg(reinterpret_cast<const float2*>(qb + c0)) : make_float2(0.f, 0.f);
      const float2 b1 = qb ? __ldg(reinterpret_cast<const float2*>(qb + c0 + 8)) : make_float2(0.f, 0.f);
      ga[ks][0] = gt(x[0], acc[2 * ks][0] + b0.x, acc[2 * ks][1] + b0.y);
      ga[ks][1] = gt(x[1], acc[2 * ks][2] + b0.x, acc[2 * ks][3] + b0.y);
      ga[ks][2] = gt(x[2], acc[2 * ks + 1][0] + b1.x, acc[2 * ks + 1][1] + b1.y);
      ga[ks][3] = gt(x[3], acc[2 * ks + 1][2] + b1.x, acc[2 * ks + 1][3] + b1.y);
    }
    // the output product (gridOutK's, its A from the registers)
#pragma unroll
    for (int et = 0; et < NT; ++et) { acc[et][0] = 0.f; acc[et][1] = 0.f; acc[et][2] = 0.f; acc[et][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        uint32_t f[4];
        ldsm4t(f, wAt(Ws, ks, et));
        mma16816(acc[et], ga[ks], f[0], f[1]); mma16816(acc[et + 1], ga[ks], f[2], f[3]);
      }
    }
    // gridOutK's epilogue: the accumulators through the warp's rows (its gathered rows all read), 64 f32 columns at a time
    float* Ys = reinterpret_cast<float*>(Xw);
    constexpr int LDY = C / 2 + 4;
    static_assert(16 * LDY * 4 <= 16 * LDX * 2, "a half of the warp's accumulators fits in its rows");
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int e8 = 0; e8 < NT / 2; ++e8) {
        const int et = hh * (NT / 2) + e8, c = e8 * 8 + tig * 2;
        *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < EP; ++i) {
        if (pe[i] == ~0u) continue;
        const int rl = i * LPR + rl0;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl0);
        const float2 lo = p2f(*reinterpret_cast<const P162*>(&pv[hh][i].x)), hi = p2f(*reinterpret_cast<const P162*>(&pv[hh][i].y));
        float4 v = make_float4(lo.x, lo.y, hi.x, hi.y);
        if (ob) {
          float4 b4 = *reinterpret_cast<const float4*>(ob + hh * (C / 2) + cl0);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
        pairSt4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0, v);
      }
      __syncwarp();                                    // (its f32 rows read before the next tile's LN'd rows)
    }
  }
}
#else
;
#endif
#endif
// gridInK for a SMALL pair, in warp sets (as triInSK, fused256.cuh: the card idle, a call one warp's chain): a block is
// RW row tiles of 16 and SETS sets of RW warps - the rows LayerNorm'd once by all of them, then set k takes the weight's
// 32-column chunks k, k + SETS, ... through stages of its own; set 0 then makes the pair bias. The whole grid in one
// call, f16 outputs, the bias in the (i, j) order of the rows read (swap == tr), heads <= 8.
template <int C, int NQ, int RW, int SETS> __host__ __device__ constexpr size_t gridInSTail() { return (size_t)RW * SETS * 16 * (32 + 8) * 2; }
template <int C, int NQ, int RW, int SETS> constexpr size_t gridInSSmem() {
  const size_t rows = (size_t)16 * RW * (C + 8) * 2, tail = gridInSTail<C, NQ, RW, SETS>();
  return rows + (size_t)SETS * 2 * C * 32 * 2 + (tail <= rows ? 0 : tail);
}
template <int C, int NQ, int RW, int SETS, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
gridInSK(const float* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const half* __restrict__ Wq, half* __restrict__ out, int n, size_t rows, bool tr, const half* __restrict__ Wb,
    half* __restrict__ bias, int heads, int stride, const float* __restrict__ qb, bool swap)
#if LF_OWN(1)
{
  constexpr int NC = 32, WARPS = RW * SETS, R = 16 * RW, NTH = 32 * WARPS, NTS = 32 * RW, LDX = C + 8, LDY = NC + 8, KS = C / 16;
  constexpr size_t STAGE = (size_t)C * NC * 2, XB = (size_t)R * LDX * 2;
  constexpr int chunks = NQ / NC, steps = chunks / SETS;
  static_assert(chunks % SETS == 0 && steps % 2 == 0 && (C * (NC / 8)) % NTS == 0 && (C * 2) % NTS == 0 && R % WARPS == 0, "whole chunks a set, whole pieces a thread");
  static_assert((size_t)C * 24 * 2 <= STAGE, "the bias projection fits a stage");
  auto sw = [](int k, int c) { return stageSw<NC>(k, c); };
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW, tix = (int)threadIdx.x - set * NTS;
  half* Xs = (half*)smem;
  auto Wst = [&](int s) { return (half*)(smem + XB + (set * 2 + s) * STAGE); };
  half* Ys = (half*)(gridInSTail<C, NQ, RW, SETS>() <= XB ? smem : smem + XB + SETS * 2 * STAGE) + warp * 16 * LDY;
  half* Wbs = (half*)(smem + XB);                                   // set 0's stage 0, idle in its last step
  const size_t row0 = (size_t)blockIdx.x * R;
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= rows) return SIZE_MAX;
    if (!tr) return q;
    unsigned u = (unsigned)q, a = u / (unsigned)n;
    return (size_t)(u - a * (unsigned)n) * n + a;
  };
  constexpr int ITER = C * (NC / 8) / NTS;
  const int k0 = tix / (NC / 8), c0 = (tix % (NC / 8)) * 8;
  auto issue = [&](int j, int st) {
    half* w = Wst(st);
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int k = k0 + it * (NTS / (NC / 8));
      cpAsync16(w + sw(k, c0), Wq + (size_t)k * NQ + j * NC + c0, true);
    }
    cpCommit();
  };
  issue(set, 0);
  lnRowsToShared<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) { ldsm4(xa[ks], Xs + (rw * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8); }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int r_base = lane / (NC / 8), c_out = (lane % (NC / 8)) * 8;
  for (int it = 0; it < steps; ++it) {
    const int j = it * SETS + set, st = it & 1;
    const bool gate = j * NC >= 3 * (NQ / 4);
    float2 qbv[NC / 8];
    if (qb && gate) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + j * NC + nt * 8 + tig * 2)); }
    }
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) { issue(j + SETS, st ^ 1); }
    else if (bias && set == 0) {
#pragma unroll
      for (int i = 0; i < C * 2 / NTS; ++i) {
        const int t = i * NTS + tix, k = t / 2, c = (t % 2) * 8;
        cpAsync16(Wbs + k * 24 + c, Wb + (size_t)k * 16 + c, true);
      }
      cpCommit();
    }
    const half* w = Wst(st);
    float acc[NC / 8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        const int cur = (ks * (NC / 16) + n2) & 1;
        if (n2 + 1 < NC / 16) { ldsm4t(f[cur ^ 1], w + sw(ks * 16 + kl, (n2 + 1) * 16 + cl)); }
        else if (ks + 1 < KS) { ldsm4t(f[cur ^ 1], w + sw((ks + 1) * 16 + kl, cl)); }
        mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qb && gate) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y; acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y; }
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<half2*>(Ys + g * LDY + c) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(Ys + (g + 8) * LDY + c) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
      const int r = i * (32 / (NC / 8)) + r_base;
      const size_t row = row0 + rw * 16 + r;
      if (row < rows) { *reinterpret_cast<uint4*>(out + row * NQ + j * NC + c_out) = *reinterpret_cast<const uint4*>(Ys + r * LDY + c_out); }
    }
    __syncwarp();
  }
  if (!bias) return;
  cpWait<0>();
  __syncthreads();
  if (set != 0) return;
  float acc[4] = {};
  {
    uint32_t f[2][4];
    ldsm4t(f[0], Wbs + kl * 24 + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) { ldsm4t(f[cur ^ 1], Wbs + ((ks + 1) * 16 + kl) * 24 + cl); }
      mma16816(acc, xa[ks], f[cur][0], f[cur][1]);
    }
  }
  if (swap == tr) {
    const int h0 = tig * 2;
    Ys[h0 * 20 + g] = __float2half(LOG2E * acc[0]);
    Ys[(h0 + 1) * 20 + g] = __float2half(LOG2E * acc[1]);
    Ys[h0 * 20 + g + 8] = __float2half(LOG2E * acc[2]);
    Ys[(h0 + 1) * 20 + g + 8] = __float2half(LOG2E * acc[3]);
    __syncwarp();
    const int r = lane & 15;
    const size_t q = row0 + rw * 16 + r;
    if (q < rows) {
      const unsigned Q = (unsigned)q, qa = Q / (unsigned)n, qc = Q - qa * (unsigned)n;
      const size_t base = (size_t)qa * stride + qc, hStep = (size_t)n * stride;
      for (int h = lane >> 4; h < heads; h += 2) { bias[h * hStep + base] = Ys[h * 20 + r]; }
    }
  } else {
    // (the bias in the other order of the pair than the rows read: element by element, as gridInK)
#pragma unroll
    for (int half8 = 0; half8 < 2; ++half8) {
      const size_t q = row0 + rw * 16 + g + half8 * 8;
      if (q >= rows) continue;
      const unsigned Q = (unsigned)q, qa = Q / (unsigned)n, qc = Q - qa * (unsigned)n;
      const unsigned a = tr ? qc : qa, b = tr ? qa : qc;
      const size_t i = swap ? b : a, jj = swap ? a : b;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int h = tig * 2 + e;
        if (h < heads) { bias[((size_t)h * n + i) * stride + jj] = __float2half(LOG2E * acc[half8 * 2 + e]); }
      }
    }
  }
}
#else
;
#endif
// gridOutK for a SMALL pair in two warp sets (triOutSK's form): the gathered rows staged once, set k the output columns
// k C / 2 .. and their residual. One 64-row tile a block.
template <int C, int RW, int SETS> constexpr size_t gridOutSSmem() {
  return (size_t)C * (C + 8) * 2 + (size_t)16 * RW * (C + 8) * 2 + (size_t)RW * SETS * 16 * (C / SETS + 4) * 4;
}
template <int C, int RW, int SETS, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
gridOutSK(const half* __restrict__ gathered, const half* __restrict__ Wout, float* __restrict__ pair, int n, size_t rows,
          bool tr, const float* __restrict__ ob)
#if LF_OWN(0)
{
  constexpr int WARPS = RW * SETS, R = 16 * RW, NTH = 32 * WARPS, LDX = C + 8, LDW = C + 8, KS = C / 16;
  constexpr int CS = C / SETS, NTC = CS / 8, LDY = CS + 4;
  static_assert(C == 128 && NTC % 2 == 0 && (C * (C / 8)) % NTH == 0 && (R * (C / 8)) % NTH == 0, "whole pieces a thread");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem; half* Xs = Ws + C * LDW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW;
  float* Ys = (float*)(Xs + R * LDX) + warp * 16 * LDY;
  const size_t row0 = (size_t)blockIdx.x * R;
  {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < C * (C / 8) / NTH; ++it) {
      const int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
#pragma unroll
    for (int it = 0; it < R * (C / 8) / NTH; ++it) {
      const int r = k0 + it * (NTH / (C / 8));
      const size_t q = row0 + r;
      cpAsync16(Xs + r * LDX + c0, gathered + (q < rows ? q : 0) * C + c0, q < rows);
    }
    cpCommit();
  }
  constexpr int LR = CS / 4, RPI = 32 / LR, EP = 16 / RPI;
  constexpr bool PF = std::is_same_v<PT, float>;
  using PV = std::conditional_t<PF, float4, uint2>;
  const int ec = set * CS + (lane % LR) * 4;
  unsigned pe[EP]; PV pv[EP];
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    const size_t q = row0 + rw * 16 + i * RPI + lane / LR;
    if (q < rows) {
      const unsigned Q = (unsigned)q, a = Q / (unsigned)n;
      pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
      if constexpr (PF) { pv[i] = pairLd4<PT>(pair, (size_t)pe[i] * C + ec); }
      else { pv[i] = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + (size_t)pe[i] * C + ec); }
    } else { pe[i] = ~0u; }
  }
  cpWait<0>();
  __syncthreads();
  float acc[NTC][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8, wc = set * CS + cl;
  {
    uint32_t xa[2][4], f[2][4];
    ldsm4(xa[0], Xs + (rw * 16 + (lane & 15)) * LDX + cl);
    ldsm4t(f[0], Ws + kl * LDW + wc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int xcur = ks & 1;
#pragma unroll
      for (int et = 0; et < NTC; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NTC) { ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (et + 2) * 8 + wc); }
        else if (ks + 1 < KS) {
          ldsm4(xa[xcur ^ 1], Xs + (rw * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + cl);
          ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + wc);
        }
        mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]);
        mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]);
      }
    }
  }
#pragma unroll
  for (int e8 = 0; e8 < NTC; ++e8) {
    const int c = e8 * 8 + tig * 2;
    *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[e8][0], acc[e8][1]);
    *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[e8][2], acc[e8][3]);
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    if (pe[i] == ~0u) continue;
    const int rl = i * RPI + lane / LR;
    float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + (lane % LR) * 4), v;
    if constexpr (PF) { v = pv[i]; }
    else {
      const float2 lo = p2f(*reinterpret_cast<const P162*>(&pv[i].x)), hi = p2f(*reinterpret_cast<const P162*>(&pv[i].y));
      v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    if (ob) {
      const float4 b4 = *reinterpret_cast<const float4*>(ob + ec);
      a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
    }
    v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
    pairSt4<PT>(pair, (size_t)pe[i] * C + ec, v);
  }
}
#else
;
#endif
#ifndef GI_T4_NC
#define GI_T4_NC 32
#endif
#ifndef GO_QUARTERS
#define GO_QUARTERS 1
#endif
constexpr int GI_WARPS = 8, GO_WARPS = 8;
#if LF_GRID_IN_H16
// the sticky overflow word, fetched in an eager step (none while a capture runs and no step has yet: the FP32 form then)
inline unsigned* gridInOvf() {
  static LF_TLS unsigned* d = nullptr;
  if (!d && !capturingNow()) d = fl90::pvOvfDev();
  return d;
}
#endif
// The queries e4m3 out of the projection (with kv8, flash8's chunk; sokrypton's e0d3ea09): flash8 turns each f16 query into
// e4m3 as it loads it, so the projection writes those bytes itself (the query times qs, rounded to f16 and then e4m3: bit for
// bit what flash8 made) at the head of qkvg's q quarter - 128 bytes a position written and read where 256 were.
// The caller arms qs; gridInAt or, under --approx, gridIn8hSm12K takes it and says so (`done`), and the caller tells flash8Run. Any
// other projection leaves `done` down and the queries f16.
// takesLines: the caller hands q, k and v to flash8LinesRun when `lines` says they are in its order (gridInPK, LF_GRID_LINES)
struct GridQ8 {
  float qs = 0.f;
  bool done = false, takesLines = false, lines = false, linesOnly = false;
#if LF_GRID_QG_PACK
  bool qgPack = false;
#endif
};
inline LF_TLS GridQ8 GRID_Q8;
// the launchers on raw pointers (AF2 calls these with its own weights and biases), then AF3's by name
#ifndef LF_GRID_VT16
#define LF_GRID_VT16 1
#endif
#if !LF_NO_GRID90
#include "gridinp12.cuh"
template <int WARPS, int NCI = 64, int C = 128, int MT = 1>
LF_ONCE_T void gridInAt(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, const float* qb, half* out,
              int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, bool swap,
              uint8_t* kv8 = nullptr, uint8_t* vt8 = nullptr, size_t wlo = 0, size_t whi = SIZE_MAX
#if LF_VSMOOTH_SM89
              , const float* vCorr = nullptr
#endif
              )
#if LF_BODY_T
{
  constexpr int NQ = 4 * C, R = 16 * WARPS * MT, MB = gridInMinB(C, WARPS, NCI, MT);
  size_t smem = gridInSmem(WARPS, NCI, C);
  // a Volta: the kernel reads its weights from gridInTilesT's transposed stage layout (once a weight, cached); on every
  // other card m8Runnable() is false, the prepack is skipped and these are the caller's own pointers
  const half* WqT = m8Runnable() ? gridInTilesT(Wq, C, NQ, NQ, NCI) : Wq;
  const half* WbT = (m8Runnable() && Wb) ? gridInTilesT(Wb, C, 16, 16, 16) : Wb;
  // v in flash8's transposed form, 16 bytes at a time (whole grid rows, each padded to 16 keys)
  constexpr bool V16 = LF_GRID_VT16 && C == 128 && WARPS == 8 && NCI == 64 && MT == 1;
  const bool vt16 = V16 && vt8 && kv8 && (ccOf() == 89 || ccMajor() == 12) && n >= gp12::minTokens(n) && q0 % n == 0 && rows % n == 0 && wlo % n == 0;
  const unsigned blocksIn = vt16 ? (unsigned)((rows / n * (((size_t)n + 15) / 16) + WARPS - 1) / WARPS) : (unsigned)((rows + R - 1) / R);
  // q, k and v alone where the output projection makes the gate (go12, flash.cuh)
  constexpr bool NG = LF_GATE_OUT_SM12 && C == 128 && NCI == 64 && MT == 1;
  bool noGate = false;
#if LF_GATE_OUT_SM12
  if constexpr (NG) {
    go12::GateOut12& go = go12::GATE_OUT12;
    noGate = go.want && PAIR16 && Wq == go.Wq && lnScale == go.gamma && lnOffset == go.beta;
    if (noGate) go.in = true;
  }
#endif
  unsigned* ovf = nullptr;
#if LF_GRID_IN_H16
  if constexpr (MT == 1) {
    if (((LF_GRID_IN_H16_SM89 && ccOf() == 89) || ccOf() == 120) && gridFp8Approx(kv8 ? C : 0, n) && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) ovf = gridInOvf();
    if (ovf) fl90::PV_HACC_USED = true;
  }
#endif
  // one form of the kernel (PT: the pair's type; H, V, G: gridInK's HACC, VT16, NOGATE)
  auto go1 = [&](auto pt, auto H, auto V, auto G) {
    if (GRID_Q8.linesOnly) {
      fprintf(stderr, "gridInAt: compact LINES buffer armed but fell back to gridInK (fail-closed, WARPS=%d n=%d q0=%zu rows=%zu wlo=%zu whi=%zu)\n",
              WARPS, n, q0, rows, wlo, whi);
      lfExit(1);
    }
    using PT = decltype(pt);
#if LF_TRIM16_SM89
    using Ht = decltype(H); using Vt = decltype(V); using Gt = decltype(G);      // (named here: inside `launch` gcc 13 takes them for references)
    auto launch = [&](auto trimTag) {
      constexpr bool TR = LF_TRIM16_SM89 && decltype(trimTag)::value && Ht::value && !Vt::value && C == 128 && NQ == 512 && MT == 1;
      constexpr auto kern = gridInK<C, NQ, WARPS, PT, NCI, MT, MB, Ht::value, Vt::value, Gt::value, TR>;
      static LF_TLS bool attr = false, ptxOk = true;
      if (!attr) {
        if constexpr (TR) {
          cudaFuncAttributes fa{};
          if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess || fa.ptxVersion < 89) { (void)cudaGetLastError(); ptxOk = false; }
        }
        if (ptxOk) smemAttr(kern, (int)smem);
        attr = true;
      }
      if constexpr (TR) {
        if (!ptxOk) {
          constexpr auto fb = gridInK<C, NQ, WARPS, PT, NCI, MT, MB, Ht::value, Vt::value, Gt::value, false>;
          static LF_TLS bool attrFb = false;
          if (!attrFb) { smemAttr(fb, (int)smem); attrFb = true; }
          fb<<<blocksIn, 32 * WARPS, smem, STREAM>>>(pair, lnScale, lnOffset, WqT, out, n, q0, rows, tr, WbT, bias, heads, stride, swap, qb,
                                                     kv8, vt8, wlo, whi, ovf, kv8 ? GRID_Q8.qs : 0.f
#if LF_GRID_QG_PACK
                                                     , false
#endif
#if LF_VSMOOTH_SM89
                                                     , vCorr
#endif
                                                     );
          return;
        }
      }
      kern<<<blocksIn, 32 * WARPS, smem, STREAM>>>(pair, lnScale, lnOffset, WqT, out, n, q0, rows, tr, WbT, bias, heads, stride, swap, qb,
                                                  kv8, vt8, wlo, whi, ovf, kv8 ? GRID_Q8.qs : 0.f
#if LF_GRID_QG_PACK
                                                  , kv8 && GRID_Q8.qs != 0.f && GRID_Q8.qgPack
#endif
#if LF_VSMOOTH_SM89
                                                  , vCorr
#endif
                                                  );
    };
    if constexpr (Ht::value && !Vt::value && C == 128 && NQ == 512 && MT == 1) {
      if (!kv8 && proc().noFp8 && !fp8Tensor() && ccOf() == 89 && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD) trim16::dispatch(launch);
      else launch(std::false_type{});
    } else {
      launch(std::false_type{});
    }
#else
    constexpr auto kern = gridInK<C, NQ, WARPS, PT, NCI, MT, MB, decltype(H)::value, decltype(V)::value, decltype(G)::value>;
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr(kern, (int)smem); attr = true; }
    kern<<<blocksIn, 32 * WARPS, smem, STREAM>>>(pair, lnScale, lnOffset, WqT, out, n, q0, rows, tr, WbT, bias, heads, stride, swap, qb,
                                                kv8, vt8, wlo, whi, ovf, kv8 ? GRID_Q8.qs : 0.f
#if LF_GRID_QG_PACK
                                                , kv8 && GRID_Q8.qs != 0.f && GRID_Q8.qgPack
#endif
#if LF_VSMOOTH_SM89
                                                , vCorr
#endif
                                                );
#endif
    if (kv8 && GRID_Q8.qs != 0.f) GRID_Q8.done = true;
  };
  using F = std::false_type; using T = std::true_type;
  auto go2 = [&](auto pt, auto H) {
    if constexpr (NG && std::is_same_v<decltype(pt), P16>) if (noGate) {
#if LF_GRID_IN_P12
      if constexpr (V16 && !decltype(H)::value) {
#if LF_GRID_IN_P12_Q16
        if (vt16 && gp12::run(pair, lnScale, lnOffset, Wq, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi, GRID_Q8.qs)) { if (GRID_Q8.qs != 0.f) GRID_Q8.done = true; return; }
#else
        if (vt16 && GRID_Q8.qs != 0.f && gp12::run(pair, lnScale, lnOffset, Wq, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi, GRID_Q8.qs)) { GRID_Q8.done = true; return; }
#endif
      }
#endif
      if constexpr (V16) if (vt16) { go1(pt, H, T{}, T{}); return; }
      go1(pt, H, F{}, T{});
      return;
    }
#if LF_SEER_SM89 && LF_SEER_SM89_FUSE_GIN && defined(LF_AF3_MAIN_TU)
    if constexpr (V16 && C == 128 && NQ == 512 && std::is_same_v<decltype(pt), __nv_bfloat16>) {
      if (seer_sm89::FUSE_WANT && ccOf() == 89 && vt16 && !noGate && (heads & 3) == 0 && kv8 && vt8 && GRID_Q8.qs != 0.f &&
          wlo == 0 && (whi == SIZE_MAX || (whi <= rows && whi % n == 0)) &&
          (!qb || ((uintptr_t)qb & 7u) == 0) && (!bias || (heads <= 8 && stride % 8 == 0 && Wb)) &&
          (((uintptr_t)pair | (uintptr_t)lnScale | (uintptr_t)lnOffset | (uintptr_t)Wq | (uintptr_t)Wb |
            (uintptr_t)out | (uintptr_t)kv8 | (uintptr_t)vt8 | (uintptr_t)bias) & 15u) == 0 &&
          (!decltype(H)::value || ovf != nullptr)) {
        if (seer_sm89::meta().ginReady && seer_sm89::meta().maxW == 128) {
          const int gRows = (int)(rows / (size_t)n);
          const int wRows = (int)((whi < rows ? whi : rows) / (size_t)n);
          const int r0i = (int)(q0 / (size_t)n);
#if LF_GRID_QG_PACK
          const bool qgp = GRID_Q8.qgPack;
#else
          const bool qgp = false;
#endif
#if LF_VSMOOTH_SM89
          const float* vc = vCorr;
#else
          const float* vc = nullptr;
#endif
          seer_sm89::launchGridInP16(decltype(H)::value, reinterpret_cast<const __nv_bfloat16*>(pair),
                                     lnScale, lnOffset, Wq, out, kv8, vt8, n, r0i, gRows, wRows, tr,
                                     Wb, bias, heads, stride, swap, GRID_Q8.qs, ovf, qb, qgp, vc, STREAM);
          GRID_Q8.done = true;
          return;
        }
      }
    }
#endif
#if LF_GRID_IN_P12 && LF_GRID_IN_P12_Q16 && LF_GRID_IN_P12_GATED_SM89
    if constexpr (V16 && !decltype(H)::value && std::is_same_v<decltype(pt), __nv_bfloat16>)
      if (vt16 && (!qb || LF_GRID_IN_P12_ADA_EXT) && GRID_Q8.qs != 0.f && gp12::runGatedQ8(pair, lnScale, lnOffset, Wq, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi, GRID_Q8.qs, qb
#if LF_GRID_QG_PACK
          , GRID_Q8.qgPack
#endif
#if LF_VSMOOTH_SM89
          , vCorr
#endif
          )) { GRID_Q8.done = true; return; }
#if LF_GRID_IN_P12_GATED_H16_SM89
    if constexpr (V16 && decltype(H)::value && std::is_same_v<decltype(pt), __nv_bfloat16>)
      if (vt16 && (!qb || LF_GRID_IN_P12_ADA_EXT) && GRID_Q8.qs != 0.f && gp12::runGatedQ8H(pair, lnScale, lnOffset, Wq, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi, GRID_Q8.qs, ovf, qb
#if LF_GRID_QG_PACK
          , GRID_Q8.qgPack
#endif
#if LF_VSMOOTH_SM89
          , vCorr
#endif
          )) { GRID_Q8.done = true; return; }
#endif
#endif
    if constexpr (V16) if (vt16) { go1(pt, H, T{}, F{}); return; }
    go1(pt, H, F{}, F{});
  };
  auto go3 = [&](auto pt) {
    if constexpr (LF_GRID_IN_H16 && MT == 1) if (ovf) { go2(pt, T{}); return; }
    go2(pt, F{});
  };
  if (PAIR16) go3(P16{}); else go3(float{});
}
#else
;
#endif
#endif  // !LF_NO_GRID90
inline size_t gridOutSmem(int warps, int C = 128) { return (size_t)C * (C + 8) * 2 + (size_t)16 * warps * (C + 8) * 2; }
inline bool gridFusedFits(int C = 128) { return fitsSmem(gridInSmem(2, 64, C)) && fitsSmem(gridOutSmem(2, C)); }
#include "pair_tc5.cuh"
#ifndef LF_TC5_GRID128
#define LF_TC5_GRID128 1
#endif
#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
#include "tc5grid128host.cuh"
#endif
#if !LF_NO_C128_FUSED
#include "trans90.cuh"    // (Hopper: the pair transition, and the PTX helpers gin90.cuh shares)
#else
#include "tr90_ptx.cuh"
namespace tr90 {
inline bool run(bool, float*, size_t rows, int Cin, int Iin, const float*, const float*, const half*, const half*,
                const float* = nullptr, const float* = nullptr, const half* = nullptr, float* = nullptr) {
  fprintf(stderr, "tr90::run: unavailable with LF_NO_C128_FUSED=1 (C=%d, I=%d, rows=%zu). Rebuild with --define=LF_NO_C128_FUSED=0\n", Cin, Iin, rows);
  lfExit(1);
  return false;
}
inline bool run64(float*, size_t rows, int Cin, int Iin, const float*, const float*, const half*, const half*) {
  fprintf(stderr, "tr90::run64: unavailable with LF_NO_C128_FUSED=1 (C=%d, I=%d, rows=%zu). Rebuild with --define=LF_NO_C128_FUSED=0\n", Cin, Iin, rows);
  lfExit(1);
  return false;
}
inline bool runRelu(bool, float*, size_t rows, int Cin, int Iin, const float*, const float*, const half*, const half*,
                    const float*, const float*) {
  fprintf(stderr, "tr90::runRelu: unavailable with LF_NO_C128_FUSED=1 (C=%d, I=%d, rows=%zu). Rebuild with --define=LF_NO_C128_FUSED=0\n", Cin, Iin, rows);
  lfExit(1);
  return false;
}
inline bool runMsaOutTrans64(const half*, const half*, const half*, float*, int S, int n,
                             const float*, const float*, const half*, const half*) {
  fprintf(stderr, "tr90::runMsaOutTrans64: unavailable with LF_NO_C128_FUSED=1 (S=%d, n=%d). Rebuild with --define=LF_NO_C128_FUSED=0\n", S, n);
  lfExit(1);
  return false;
}
}  // namespace tr90
#endif
#if !LF_SKIP_GRID90
#include "gin90.cuh"      // (Hopper: this projection on wgmma)
#endif
template <int C = 128>
LF_ONCE_T void gridInRaw(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, const float* qb,
                      half* out, int n, size_t q0, size_t rows, bool tr, const half* Wb = nullptr, half* bias = nullptr,
                      int heads = 0, int stride = 0, bool swap = false, uint8_t* kv8 = nullptr, bool wide = false,
                      uint8_t* vt8 = nullptr, size_t wlo = 0, size_t whi = SIZE_MAX, bool tc = true
#if LF_VSMOOTH_SM89
                      , const float* vCorr = nullptr
#endif
                      )
#if LF_BODY_T
{
#if LF_NO_GRID90
  fprintf(stderr, "gridInRaw: unavailable with LF_NO_GRID90=1 (C=%d, n=%d, rows=%zu). Rebuild with --define=LF_NO_GRID90=0\n", C, n, rows);
  lfExit(1);
#else
  // a B200: its common AF3 form on tcgen05 (pair_tc5.cuh; tc false: gridInK there too - test_pair_tc5 compares the two)
  if (C == 128 && tc && ptc::gridInTcRun(PAIR16, pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi)) return;
#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
  if (C == 128 && tc && tc5grid128::gridInTc2F16Run(PAIR16, pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi)) return;
#endif
#if LF_TC5_FP16 && defined(LF_AF3_MAIN_TU)
  if (C == 128 && tc && tc5f16::gridInTc16Run(PAIR16, pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi)) return;
#endif
  // a Hopper card: the same on wgmma (gin90.cuh; tc false: gridInK there too - test_gin90 compares the two)
#if LF_SKIP_GRID90
  if (C == 128 && tc) { fprintf(stderr, "cf-ef2: unexpected gridInRaw. Rebuild with --define=LF_EF2_ONLY=0\n"); lfExit(1); }
#else
  if (C == 128 && tc && gin90::run(PAIR16, pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi)) return;
#endif
  // wide (AF2 on sm_12x): 16 warps, 256 rows a block, the weight in 16-column stages to fit (88 KB) - each stage spread
  // over twice the rows: an RTX PRO 6000's 1,000-residue triangle attention 3.63 -> 3.41 ms a call (--bench-pair: 16
  // warps at 32-column stages 3.43, at the 64-column ones 3.63), bit-identical
  if (wide && (rows + 255) / 256 >= MIN_BLOCKS && fitsSmem(gridInSmem(16, 16, C))) {
    gridInAt<16, 16, C>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    return;
  }
  // a T4 (64 KB an SM): 4 warps at two 16-row tiles each (MT=2, 128 rows a block) and 32-column stages, with prologue Xs
  // aliasing stage 1 of Wst + YsBase (27.0 KB a block -> 2 blocks = 8 warps = 256 rows an SM, and half the shared-memory
  // ldsm4t weight reads per row)
  if (GI_T4_NC && ccMajor() < 8 && (rows + 127) / 128 >= (size_t)MIN_BLOCKS && fitsSmem(gridInSmem(4, GI_T4_NC, C))) {
    gridInAt<4, GI_T4_NC, C, 2>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
    return;
  }
  switch (warpsFitting(warpsFor(rows, {GI_WARPS, 4, 2}), {GI_WARPS, 4, 2}, [](int w) { return gridInSmem(w, 64, C); })) {
    case 2: gridInAt<2, 64, C>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        ); break;
    case 4: gridInAt<4, 64, C>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        ); break;
    default: gridInAt<GI_WARPS, 64, C>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi
#if LF_VSMOOTH_SM89
        , vCorr
#endif
        );
  }
#endif  // !LF_NO_GRID90
}
#else
;
#endif
// GeForce Blackwell, --fp8 --approx: AF3's projection with q, k and v on e4m3 MMAs with f16 sums, the gate on HMMA.F16 and the
// bias on f32 sums, two 8-warp blocks an SM where gridInK seats one (gridIn8hSm12K, gin8h12_tu.cu; its host half
// gin8h12host.cuh) - cf-af3's unit alone (LF_AF3_MAIN_TU: what else includes this header links no gin8h12_tu.cu);
// --define=LF_GRIDIN8H_SM12=0: base bit-exact (its lines numbered as base's again below)
#include "gin8h12_flags.h"
#if (LF_GRIDIN8H_SM12 || LF_GRIDIN8H_SM89) && defined(LF_AF3_MAIN_TU)
#include "gin8h12host.cuh"
#endif
#if !((LF_GRIDIN8H_SM12 || LF_GRIDIN8H_SM89) && defined(LF_AF3_MAIN_TU))
#endif
template <int C = 128>
inline void gridIn128(const float* pair, const std::string& pre, const std::string& wq, half* out, int n, size_t q0,
                      size_t rows, bool tr, const half* Wb = nullptr, half* bias = nullptr, int heads = 0,
                      int stride = 0, bool swap = false, uint8_t* kv8 = nullptr, const float* qb = nullptr,
                      bool wide = false, uint8_t* vt8 = nullptr, size_t wlo = 0, size_t whi = SIZE_MAX
#if LF_VSMOOTH_SM89
                      , const float* vCorr = nullptr
#endif
                      ) {
#if (LF_GRIDIN8H_SM12 || LF_GRIDIN8H_SM89) && defined(LF_AF3_MAIN_TU)
  if (
#if LF_VSMOOTH_SM89
      !vCorr &&
#endif
      gin8h12::run<C>(pair, pre, wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, wide, vt8, wlo, whi)) return;
#endif
#if !((LF_GRIDIN8H_SM12 || LF_GRIDIN8H_SM89) && defined(LF_AF3_MAIN_TU))
#endif
  gridInRaw<C>(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(wq), qb ? qb - 3 * C : nullptr, out, n, q0, rows, tr, Wb, bias,
               heads, stride, swap, kv8, wide, vt8, wlo, whi
#if LF_VSMOOTH_SM89
               , true, vCorr
#endif
               );
}
template <int WARPS, int WQ = 1, int C = 128>
LF_ONCE_T void gridOutAt(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr)
#if LF_BODY_T
{
  constexpr int WD = C, R = 16 * WARPS;
  size_t smem = (size_t)WD / WQ * (C + 8) * 2 + (size_t)R * (WD + 8) * 2;
  WITH_PAIR_T(
    // a Volta: the kernel reads this weight from gridInTilesT's [n][k] stage layout (once a weight, cached)
    constexpr bool OMB = std::is_same_v<PT, float> || (LF_GOUT_M8_BF16 && !LF_ACC16);
    const half* WoutT = (m8Runnable() && OMB) ? gridInTilesT(Wout, WD, C, C, C) : Wout;
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((gridOutK<C, WD, WARPS, PT, WQ>), (int)smem); attr = true; }
    gridOutK<C, WD, WARPS, PT, WQ><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(gathered, WoutT, pair, n, q0, rows, tr, ob));
}
#else
;
#endif
// a small pair, a 64-row block an SM: two warp sets (gridOutSK). false: not taken
template <int C = 128>
inline bool gridOutSets(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const int smsS = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  if constexpr (C == 128) {
    const size_t smemS = gridOutSSmem<128, 4, 2>();
    if (smallSetsCard() && q0 == 0 && (rows + 63) / 64 <= (size_t)smsS && fitsSmem(smemS)) {
      WITH_PAIR_T(
        static LF_TLS bool attrS = false;
        if (!attrS) { smemAttr((gridOutSK<128, 4, 2, PT>), (int)smemS); attrS = true; }
        gridOutSK<128, 4, 2, PT><<<(unsigned)((rows + 63) / 64), 256, smemS, STREAM>>>(gathered, Wout, pair, n, rows, tr, ob));
      return true;
    }
  }
  return false;
}
// gridOutPK launched: 8 warps a block (128-row tiles), two blocks an SM, where the rows are more tiles than the card
// seats and an SM's shared memory holds two (an A100's 164 KB; 70 KB a block). AF2 on the A100, a warm pass's
// calls: 192 residues 29.5 -> 26.6 us, 256 46.5 -> 42.8, 320 68.5 -> 67.4, 448 126.1 -> 121.7, 522 169.8 -> 163.6.
// (4 warps at three blocks an SM 44.5 at 256, 4 warps with the next tile's rows in flight 43.6, 2 warps 47.3)
template <int C = 128>
inline bool gridOutPersist(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  if (gridOutSets<C>(gathered, Wout, ob, pair, n, q0, rows, tr)) return true;
  // (measured on AF2's bf16 pair at 128 channels only: an f32 pair's residual rows and f32 accumulators spill at this
  // block's 128 registers - 192 bytes of stack - and the 64-channel template stack was never timed)
  if constexpr (C != 128) { return false; }
  if (!PAIR16) { return false; }
  constexpr int WARPS = 8, R = 16 * WARPS, SEAT = 2;
  const size_t smem = gridOutSmem(WARPS, C), tiles = (rows + R - 1) / R;
  static const int seats = [] {
    int dev, sms = 0, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    return (size_t)perSm >= SEAT * (gridOutSmem(WARPS, C) + 1024) ? sms * SEAT : 0;
  }();
  if (!smallSetsCard() || !seats || !fitsSmem(smem) || tiles <= (size_t)seats) return false;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((gridOutPK<C, WARPS, P16, 1, SEAT>), (int)smem); attr = true; }
  gridOutPK<C, WARPS, P16, 1, SEAT><<<(unsigned)seats, 32 * WARPS, smem, STREAM>>>(gathered, Wout, pair, n, q0, rows, tr, ob);
  return true;
}
#if !LF_SKIP_GRID90
#include "gout90.cuh"     // (Hopper: this projection on wgmma)
#include "goutw90.cuh"    // (the same projection, width-generic; kernel in goutw90_tu.cu)
#include "lnh90.cuh"
#include "opmout90.cuh"
#endif
#if LF_GATE_OUT_SM12 && !LF_NO_GRID90
namespace go12 {
// gridOutGK launched for a chunk whose attention left O ungated: a block an SM, each persistent over its warps' 16-row tiles
inline void gridOutGate(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  const GateOut12& go = GATE_OUT12;
  if (!PAIR16 || !go.Wq || !go.gamma || !go.beta || !fitsSmem(gridOutGSmem())) {
    fprintf(stderr, "gridOutGK: an ungated attention reached an output projection that cannot gate it\n"); lfExit(1);
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const size_t tiles = (rows + 15) / 16, blocks = std::min<size_t>((size_t)sms, (tiles + GO_WARPS - 1) / GO_WARPS);
  if (blocks) {
    using PT = P16;
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((gridOutGK<PT>), gridOutGSmem()); attr = true; }
    gridOutGK<PT><<<(unsigned)blocks, 32 * GO_WARPS, gridOutGSmem(), STREAM>>>(gathered, Wout, go.Wq, go.gamma, go.beta, go.qb,
                                                                               pair, n, q0, rows, tr, ob);
  }
  GATE_OUT12.out = true;
}
}
#endif
template <int C = 128>
// (tc false: the mma.sync form where tcgen05 would run - a B200; test_pair_tc5 compares the two)
// (persist: gridOutPK where it applies - AF2 asks for it)
LF_ONCE_T void gridOutRaw(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr,
                       bool tc = true, bool persist = false)
#if LF_BODY_T
{
#if LF_NO_GRID90
  fprintf(stderr, "gridOutRaw: unavailable with LF_NO_GRID90=1 (C=%d, n=%d, rows=%zu). Rebuild with --define=LF_NO_GRID90=0\n", C, n, rows);
  lfExit(1);
#else
#if LF_GATE_OUT_SM12
  if constexpr (C == 128) {
    if (go12::GATE_OUT12.att) { go12::gridOutGate(gathered, Wout, ob, pair, n, q0, rows, tr); return; }    // (go12: the gate is made here)
  }
#endif
  if (C == 128 && tc && ptc::gridOutTcRun(PAIR16, gathered, Wout, ob, pair, n, q0, rows, tr)) return;   // (a B200: pair_tc5.cuh)
#if LF_SKIP_GRID90
  if (C == 128 && tc) { fprintf(stderr, "cf-ef2: unexpected gridOutRaw. Rebuild with --define=LF_EF2_ONLY=0\n"); lfExit(1); }
#else
  if (C == 128 && tc && gout90::run(PAIR16, gathered, Wout, ob, pair, n, q0, rows, tr)) return;      // (a Hopper card: gout90.cuh)
#endif
  if (persist && gridOutPersist<C>(gathered, Wout, ob, pair, n, q0, rows, tr)) return;
  // 4 warps where an SM holds three of their blocks (an A100's 164 KB): the 8-warp block's 166 registers a thread and
  // 70 KB held one block an SM, the kernel latency-bound at 41% of the memory's bandwidth - 212 -> 149 ms of a 988-token
  // fold, byte-identical. A part with ~100 KB an SM holds one block of either and keeps the eight
  static const bool four = [] {
    int dev, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    const size_t lim = (size_t)perSm;
    return lim >= 3 * (gridOutSmem(4, C) + 1024);
  }();
  // a part without cp.async (a T4): the weight a quarter at a time, two 4-warp blocks an SM (gridOutK's WQ)
  if (GO_QUARTERS && ccMajor() < 8 && (rows + 63) / 64 >= (size_t)MIN_BLOCKS && fitsSmem((size_t)(C / 4) * (C + 8) * 2 + (size_t)64 * (C + 8) * 2)) {
    gridOutAt<4, 4, C>(gathered, Wout, ob, pair, n, q0, rows, tr);
    return;
  }
  switch (four && fitsSmem(gridOutSmem(4, C)) && (rows + 63) / 64 >= (size_t)MIN_BLOCKS ? 4
          : warpsFitting(warpsFor(rows, {GO_WARPS, 4, 2}), {GO_WARPS, 4, 2}, [](int w) { return gridOutSmem(w, C); })) {
    case 2: gridOutAt<2, 1, C>(gathered, Wout, ob, pair, n, q0, rows, tr); break;
    case 4: gridOutAt<4, 1, C>(gathered, Wout, ob, pair, n, q0, rows, tr); break;
    default: gridOutAt<GO_WARPS, 1, C>(gathered, Wout, ob, pair, n, q0, rows, tr);
  }
#endif  // !LF_NO_GRID90
}
#else
;
#endif
template <int C = 128>
inline void gridOut128(const half* gathered, const std::string& w, float* pair, int n, size_t q0, size_t rows, bool tr,
                       const float* ob = nullptr) {
  gridOutRaw<C>(gathered, Wh(w), ob, pair, n, q0, rows, tr);
}
