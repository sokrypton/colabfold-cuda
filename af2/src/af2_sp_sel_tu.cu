#include "af2_sp_sel.h"

#if LF_AF2_SP_ON

#include <cuda.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace af2sp {
namespace {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define AF2SP_SM90 1
#else
#define AF2SP_SM90 0
#endif

// Real sm_90a feature probe (matching hopperProbeK in common.cuh):
// distinguishes sm_90a (__CUDA_ARCH_FEAT_SM90_ALL) from JIT-compiled compute_80 PTX or non-'a' sm_90.
#if AF2SP_SM90
static __global__ void __launch_bounds__(32) af2SpHopperProbeK() {}
#else
static __global__ void af2SpHopperProbeK() {}
#endif

#if AF2SP_SM90
__device__ __forceinline__ void pdlWait()    { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void wgFence()    { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit()   { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgWait0()    { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fenceR16(uint32_t (&a)[16]) {
#pragma unroll
  for (int i = 0; i < 16; ++i) { asm volatile("" : "+r"(a[i]) :: "memory"); }
}
__device__ __forceinline__ uint32_t smemAddr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cpAsync16Z(void* dstSmem, const void* srcGlob, int srcBytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smemAddr(dstSmem)), "l"(srcGlob), "r"(srcBytes) : "memory");
}
__device__ __forceinline__ void cpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cpAsyncWait0()  { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void cpAsyncWait1()  { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }

__device__ __forceinline__ uint64_t desc32(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) |
         ((uint64_t)(256 >> 4) << 32) | ((uint64_t)3 << 62);
}
__device__ __forceinline__ uint64_t desc64(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) |
         ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void mmaS8(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
__device__ __forceinline__ void mmaS16(uint32_t (&d)[16], const uint32_t* a, uint64_t b) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
__device__ __forceinline__ __half2 ex2h2Sfu(__half2 x) {
  uint32_t u = *reinterpret_cast<uint32_t*>(&x), y;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(y) : "r"(u));
  return *reinterpret_cast<__half2*>(&y);
}
__device__ __forceinline__ __half2 ex2h2FmaFast(__half2 x) {
  const __half2 cut = __float2half2_rn(-15.0f);
  const __half2 live = __hgt2(x, cut);
  const __half2 hx = __hmax2(x, cut);
  const __half2 magic = __float2half2_rn(1039.0f);
  const __half2 z = __hadd2(hx, magic);
  const __half2 n = __hsub2(z, magic);
  const __half2 f = __hsub2(hx, n);
  __half2 p = __hfma2(f, __float2half2_rn(0.242641f), __float2half2_rn(0.703554f));
  p = __hfma2(f, p, __float2half2_rn(1.0f));
  uint32_t pu = *reinterpret_cast<uint32_t*>(&p);
  uint32_t zu = *reinterpret_cast<const uint32_t*>(&z);
  uint32_t ru = pu + (zu << 10) - 0x3D903C00u;
  return __hmul2(*reinterpret_cast<__half2*>(&ru), live);
}
__device__ __forceinline__ float wmax4(float v) {
  v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
  return fmaxf(v, __shfl_xor_sync(~0u, v, 2));
}
__device__ __forceinline__ float wsum4(float v) {
  v += __shfl_xor_sync(~0u, v, 1);
  return v + __shfl_xor_sync(~0u, v, 2);
}
__device__ __forceinline__ float wmax32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); }
  return v;
}
__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(~0u, v, o); }
  return v;
}
__device__ __forceinline__ uint32_t isBadH2(uint32_t u, uint32_t m2) {
  const uint32_t lo = u & 0xffffu, hi = u >> 16;
  return ((lo & 0x7fffu) > 0x7c00u) | (lo == 0x7c00u) | ((lo == 0xfc00u) & ((m2 & 1u) == 0u)) |
         ((hi & 0x7fffu) > 0x7c00u) | (hi == 0x7c00u) | ((hi == 0xfc00u) & ((m2 & 2u) == 0u));
}
__device__ __forceinline__ uint32_t scanVec4Bad(uint4 v, bool is8) {
  if (is8) {
    return (hasE4m3NanU32(v.x) | hasE4m3NanU32(v.y) | hasE4m3NanU32(v.z) | hasE4m3NanU32(v.w)) ? 1u : 0u;
  }
  return (hasFp16NonFinU32(v.x) | hasFp16NonFinU32(v.y) | hasFp16NonFinU32(v.z) | hasFp16NonFinU32(v.w)) ? 1u : 0u;
}
#endif  // AF2SP_SM90

// Stage 1: full-tile bias NaN/+Inf scan across ALL qCnt x kCnt entries (matching seer::biasTileK),
// while repacking the 2 sampled query rows (ql = min(8, qCnt-1) and min(40, qCnt-1)) directly into
// WGMMA accumulator layout d[0..15] + negInfMask. Grid = (tiles, tiles, H), 128 threads.
template <bool BIAS_T, bool LONG64>
__global__ void __launch_bounds__(128, 6) af2BiasSmpK(
    const half* __restrict__ bias,
    int stride, int H, int N, int tiles,
    uint32_t* __restrict__ biasWgU32,
    uint32_t* __restrict__ negInfMask,
    uint32_t* __restrict__ badHead) {
#if AF2SP_SM90
  pdlWait();
  const int kt = (int)blockIdx.x, qt = (int)blockIdx.y, h = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64;
  const int qCnt = (q0 + 64 <= N) ? 64 : (N - q0);
  const int k0 = kt * 64;
  const int kCnt = (k0 + 64 <= N) ? 64 : (N - k0);
  const int qlS0 = (8 < qCnt) ? 8 : (qCnt - 1);
  const int qlS1 = (40 < qCnt) ? 40 : (qCnt - 1);

  __shared__ uint32_t sWarpBad[4];
  uint32_t localBad = 0u;

  auto packSampleRow = [&](int sub, uint16_t u0, uint16_t u1) {
    const int m = qt * 2 + sub;
    const int qc = LONG64 ? (m >> 6) : 0;
    const int rm = m & 63;
    const size_t blkB = ((size_t)qc * (size_t)H + (size_t)h) * (size_t)tiles + (size_t)kt;
    const int n8 = lane >> 2;
    const int tid4 = lane & 3;
    const int c = n8 >> 1;
    const int halfC = n8 & 1;
    const int kLoc0 = lane * 2;
    const int kLoc1 = kLoc0 + 1;

    uint16_t out0 = 0u, out1 = 0u;
    uint32_t m0 = 1u, m1 = 1u;
    if (kLoc0 < kCnt) {
      if (isFp16NegInf(u0)) {
        out0 = 0u; m0 = 1u;
      } else if (isFp16NanOrPosInf(u0)) {
        out0 = 0u; m0 = 0u; localBad = 1u;
      } else {
        out0 = u0; m0 = 0u;
      }
    }
    if (kLoc1 < kCnt) {
      if (isFp16NegInf(u1)) {
        out1 = 0u; m1 = 1u;
      } else if (isFp16NanOrPosInf(u1)) {
        out1 = 0u; m1 = 0u; localBad = 1u;
      } else {
        out1 = u1; m1 = 0u;
      }
    }

    const uint32_t u32 = (uint32_t)out0 | ((uint32_t)out1 << 16);
    const int wDst  = rm >> 4;
    const int isHi8 = (rm >> 3) & 1;
    const int gDst  = rm & 7;
    const int tidW  = wDst * 32 + gDst * 4 + tid4;
    const int xyzw  = halfC * 2 + isHi8;
    biasWgU32[((blkB * 4u + (size_t)c) * 128u + (size_t)tidW) * 4u + (size_t)xyzw] = u32;

    const int regIdx = 4 * c + xyzw;
    uint32_t bits = (m0 << (2 * regIdx)) | (m1 << (2 * regIdx + 1));
    bits |= __shfl_xor_sync(~0u, bits, 4);
    bits |= __shfl_xor_sync(~0u, bits, 8);
    bits |= __shfl_xor_sync(~0u, bits, 16);
    if (n8 == 0 && bits != 0u) {
      atomicOr(&negInfMask[blkB * 128u + (size_t)tidW], bits);
    }
  };

  if constexpr (!BIAS_T) {
    const bool fullK = (kCnt == 64);
    const int kl0 = lane * 2, kl1 = kl0 + 1;
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      const half* rp = bias + ((size_t)h * (size_t)N + (size_t)qi) * (size_t)stride + (size_t)k0;
      uint16_t u0 = 0u, u1 = 0u;
      if (fullK && (((uintptr_t)rp & 3u) == 0u)) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(rp + kl0);
        u0 = (uint16_t)(w & 0xffffu);
        u1 = (uint16_t)(w >> 16);
        if (isFp16NanOrPosInf(u0) || isFp16NanOrPosInf(u1)) { localBad = 1u; }
      } else {
        if (kl0 < kCnt) {
          u0 = *reinterpret_cast<const uint16_t*>(rp + kl0);
          if (isFp16NanOrPosInf(u0)) { localBad = 1u; }
        }
        if (kl1 < kCnt) {
          u1 = *reinterpret_cast<const uint16_t*>(rp + kl1);
          if (isFp16NanOrPosInf(u1)) { localBad = 1u; }
        }
      }
      if (ql == qlS0) { packSampleRow(0, u0, u1); }
      if (ql == qlS1) { packSampleRow(1, u0, u1); }
    }
  } else {
    __shared__ uint16_t sSmp[2][64];
    const bool fullQ = (qCnt == 64);
    const int ql0 = lane * 2, ql1 = ql0 + 1;
    for (int kl = warp; kl < kCnt; kl += 4) {
      const int kj = k0 + kl;
      const half* rp = bias + ((size_t)h * (size_t)N + (size_t)kj) * (size_t)stride + (size_t)q0;
      uint16_t v0 = 0u, v1 = 0u;
      if (fullQ && (((uintptr_t)rp & 3u) == 0u)) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(rp + ql0);
        v0 = (uint16_t)(w & 0xffffu);
        v1 = (uint16_t)(w >> 16);
        if (isFp16NanOrPosInf(v0) || isFp16NanOrPosInf(v1)) { localBad = 1u; }
      } else {
        if (ql0 < qCnt) {
          v0 = *reinterpret_cast<const uint16_t*>(rp + ql0);
          if (isFp16NanOrPosInf(v0)) { localBad = 1u; }
        }
        if (ql1 < qCnt) {
          v1 = *reinterpret_cast<const uint16_t*>(rp + ql1);
          if (isFp16NanOrPosInf(v1)) { localBad = 1u; }
        }
      }
      if (ql0 == qlS0) { sSmp[0][kl] = v0; }
      if (ql1 == qlS0) { sSmp[0][kl] = v1; }
      if (ql0 == qlS1) { sSmp[1][kl] = v0; }
      if (ql1 == qlS1) { sSmp[1][kl] = v1; }
    }
    __syncthreads();
    if (warp < 2) {
      const int kl0 = lane * 2, kl1 = kl0 + 1;
      const uint16_t u0 = (kl0 < kCnt) ? sSmp[warp][kl0] : 0u;
      const uint16_t u1 = (kl1 < kCnt) ? sSmp[warp][kl1] : 0u;
      packSampleRow(warp, u0, u1);
    }
  }

  const uint32_t wBad = __any_sync(~0u, localBad) ? 1u : 0u;
  if (lane == 0) { sWarpBad[warp] = wBad; }
  __syncthreads();
  if (tid == 0 && (sWarpBad[0] | sWarpBad[1] | sWarpBad[2] | sWarpBad[3]) != 0u) {
    atomicOr(&badHead[h], 1u);
  }
#else
  (void)bias; (void)stride; (void)H; (void)N; (void)tiles;
  (void)biasWgU32; (void)negInfMask; (void)badHead;
#endif
}

// Stage 2: 2-WG fused WGMMA Mode-2 true-softmax selector -> uint64_t per-(rg4, h, qt) masks (buf[0] == 3u).
// Scans ALL live rows & ALL N positions of Q and K (including unsampled rows/queries) for NaN/Inf fail-closed dense fallback.
// kMode:
//   0 = v8tPack   (IS8=true,  slotB=16384, srw*2048)
//   1 = kv816Pack (IS8=true,  slotB=24576, srw*2048)
//   2 = kv16Pack  (IS8=false, slotB=32768, srw*8192, SW64)
//   3 = qkvg      (un-packed [row][pos][256*H], linear K swizzled on load for 16-bit)
// qMode:
//   0 = qPacked   ([h][row][pos][32B / 64B])
//   1 = qCompact  ([row][pos][H*32B / H*64B])
//   2 = qkvg      ([row][pos][256*H])
template <bool IS8, int KMODE, bool LONG64>
__global__ void __launch_bounds__(256, LONG64 ? 2 : 4) af2SpSoftWgmmaK(
    const uint8_t* __restrict__ qU8,
    const void* __restrict__ kPtr,
    const uint4* __restrict__ biasWg,
    const uint32_t* __restrict__ negInfMask,
    const uint32_t* __restrict__ badHead,
    uint32_t* __restrict__ spBuf,
    int qMode, int qHp, int kT, int H, int N, int R, int rowBase, int tiles,
    bool isMsa, int itemKind, int spDiag, int minKeep,
    int poolPct, int thrPct, float massFloor, float qkScale, int nr) {
#if AF2SP_SM90
  pdlWait();
  const int tid  = (int)threadIdx.x;
  const int wg   = tid >> 7;
  const int ltid = tid & 127;
  const int lwarp = ltid >> 5, lane = ltid & 31, gid = lane >> 2, tid4 = lane & 3;
  const int warp = tid >> 5;
  const int g8   = (int)blockIdx.x, h = (int)blockIdx.y;
  const int nLiveHf = (8 * g8 + 4 < R) ? 2 : 1;
  const int rowsQ = 2 * tiles;
  const int nQc = LONG64 ? ((rowsQ > 64) ? 2 : 1) : 1;
  const bool forceLast = ((N & 63) != 0);
  const uint64_t fullM64 = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  uint64_t* itemMask64 = reinterpret_cast<uint64_t*>(spBuf + 16);

  const size_t qPosStride = (qMode == 0) ? (IS8 ? 32u : 64u)
                          : (qMode == 1) ? (size_t)H * (IS8 ? 32u : 64u)
                          : (size_t)H * 256u;
  const size_t qHeadOff   = (qMode == 0) ? 0u : (size_t)h * (IS8 ? 32u : 64u);
  const size_t kQkvgOff   = (size_t)H * 64u + (size_t)h * (IS8 ? 32u : 64u);

  constexpr uint32_t K_BUF_B  = IS8 ? 2048u : 4096u;
  constexpr uint32_t LSE_OFF  = 4u * K_BUF_B;  // 8192 (IS8) or 16384 (FP16)
  constexpr int LSE_STRIDE    = LONG64 ? 65 : 33;
  constexpr int LSE_ROWS      = LONG64 ? 128 : 64;
  constexpr uint32_t LSE_SIZE = 2u * (uint32_t)LSE_ROWS * (uint32_t)LSE_STRIDE * 4u;
  constexpr uint32_t W_OFF    = (LSE_OFF + LSE_SIZE + 15u) & ~15u;
  constexpr int W_QT          = LONG64 ? 64 : 32;
  constexpr int W_T           = LONG64 ? 64 : 32;

  extern __shared__ __align__(1024) uint8_t dynSmem[];
  float* sLse = reinterpret_cast<float*>(dynSmem + LSE_OFF);
  float* sW   = reinterpret_cast<float*>(dynSmem + W_OFF);
  __shared__ uint32_t sBad;

  if (tid == 0) { sBad = badHead[h]; }
  __syncthreads();

  auto wgSync = [&]() {
    if (wg == 0) { asm volatile("bar.sync 1, 128;\n" ::: "memory"); }
    else         { asm volatile("bar.sync 2, 128;\n" ::: "memory"); }
  };

  const bool needQScale = !IS8 && (fabsf(qkScale - 1.0f) > 1e-6f);
  const __half2 qs2 = __float2half2_rn(qkScale);

  if (wg < nLiveHf) {
    const int rg = 2 * g8 + wg;
    const int stepRows = (nr >= 2) ? 2 : 4;
    const int nrLive = (nr > 1 && rg * 4 + 2 < R) ? 2 : 1;
    uint32_t badBits = 0u;

    auto scanQTileRow = [&](int scanRow, int kt) {
      const uint8_t* qBase = (qMode == 0)
          ? (qU8 + (((size_t)h * (size_t)qHp + (size_t)scanRow) * (size_t)N) * (IS8 ? 32u : 64u))
          : (qU8 + (size_t)scanRow * (size_t)N * qPosStride + qHeadOff);
      if constexpr (IS8) {
        const int qs = ltid >> 1;
        const int c2 = ltid & 1;
        const int pos = kt * 64 + qs;
        if (pos < N) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(qBase + (size_t)pos * qPosStride) + c2);
          badBits |= scanVec4Bad(v, true);
        }
      } else {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 128 + ltid;
          const int qs = idx >> 2, c4 = idx & 3;
          const int pos = kt * 64 + qs;
          if (pos < N) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(qBase + (size_t)pos * qPosStride) + c4);
            badBits |= scanVec4Bad(v, false);
          }
        }
      }
    };

    auto scanKTileExtraRow = [&](int extraSrw, int kt) {
      if constexpr (KMODE == 0 || KMODE == 1) {
        constexpr size_t slotB = (KMODE == 0) ? 16384u : 24576u;
        const int ks = ltid >> 1;
        if (kt * 64 + ks < N) {
          const uint4* src = reinterpret_cast<const uint4*>(
              static_cast<const uint8_t*>(kPtr) +
              (((size_t)rg * (size_t)kT + (size_t)kt) * 4u + (size_t)h) * slotB + (size_t)extraSrw * 2048u);
          badBits |= scanVec4Bad(__ldg(&src[ltid]), true);
        }
      } else if constexpr (KMODE == 2) {
        constexpr size_t slotB = 32768u;
        const uint4* src = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(kPtr) +
            (((size_t)rg * (size_t)kT + (size_t)kt) * 4u + (size_t)h) * slotB + (size_t)extraSrw * 8192u);
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          const int idx = it * 128 + ltid;
          const int ks = idx >> 2;
          if (kt * 64 + ks < N) {
            badBits |= scanVec4Bad(__ldg(&src[idx]), false);
          }
        }
      } else {
        const uint8_t* kRow = static_cast<const uint8_t*>(kPtr) +
            (size_t)(rg * 4 + extraSrw) * (size_t)N * qPosStride + kQkvgOff;
        if constexpr (IS8) {
          const int ks = ltid >> 1;
          const int c2 = ltid & 1;
          const int pos = kt * 64 + ks;
          if (pos < N) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(kRow + (size_t)pos * qPosStride) + c2);
            badBits |= scanVec4Bad(v, true);
          }
        } else {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            const int idx = it * 128 + ltid;
            const int ks = idx >> 2, c4 = idx & 3;
            const int pos = kt * 64 + ks;
            if (pos < N) {
              const uint4 v = __ldg(reinterpret_cast<const uint4*>(kRow + (size_t)pos * qPosStride) + c4);
              badBits |= scanVec4Bad(v, false);
            }
          }
        }
      }
    };

    for (int si = 0; si < nrLive; ++si) {
      if (si > 0) { wgSync(); }
      const int srw = si * stepRows;
      const int row = rg * 4 + srw;

      const uint8_t* qRowBase = (qMode == 0)
          ? (qU8 + (((size_t)h * (size_t)qHp + (size_t)row) * (size_t)N) * 32u * (IS8 ? 1u : 2u))
          : (qU8 + (size_t)row * (size_t)N * qPosStride + qHeadOff);

      const uint8_t* kQkvgRow = (KMODE == 3)
          ? (static_cast<const uint8_t*>(kPtr) + (size_t)row * (size_t)N * qPosStride + kQkvgOff)
          : nullptr;

      auto queryPos = [&](int m) -> int {
        if (m >= rowsQ) { return N; }
        const int q0 = (m >> 1) * 64;
        const int qc = (q0 + 64 <= N) ? 64 : (N - q0);
        const int ql = (m & 1) * 32 + 8;
        return q0 + (ql < qc ? ql : (qc - 1));
      };

      uint32_t qa[LONG64 ? 2 : 1][IS8 ? 4 : 8];
#pragma unroll
      for (int qc = 0; qc < (LONG64 ? 2 : 1); ++qc) {
        if (qc >= nQc) {
#pragma unroll
          for (int j = 0; j < (IS8 ? 4 : 8); ++j) { qa[qc][j] = 0u; }
          continue;
        }
        const int m0 = qc * 64 + lwarp * 16 + gid;
        const int m1 = m0 + 8;
        const int qp0 = queryPos(m0);
        const int qp1 = queryPos(m1);
        if constexpr (IS8) {
          qa[qc][0] = qa[qc][1] = qa[qc][2] = qa[qc][3] = 0u;
          if (qp0 < N) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(qRowBase + (size_t)qp0 * qPosStride);
            qa[qc][0] = p0[tid4]; qa[qc][2] = p0[4 + tid4];
          }
          if (qp1 < N) {
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(qRowBase + (size_t)qp1 * qPosStride);
            qa[qc][1] = p1[tid4]; qa[qc][3] = p1[4 + tid4];
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) { qa[qc][j] = 0u; }
          if (qp0 < N) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(qRowBase + (size_t)qp0 * qPosStride);
            qa[qc][0] = p0[tid4]; qa[qc][2] = p0[4 + tid4]; qa[qc][4] = p0[8 + tid4]; qa[qc][6] = p0[12 + tid4];
          }
          if (qp1 < N) {
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(qRowBase + (size_t)qp1 * qPosStride);
            qa[qc][1] = p1[tid4]; qa[qc][3] = p1[4 + tid4]; qa[qc][5] = p1[8 + tid4]; qa[qc][7] = p1[12 + tid4];
          }
          if (needQScale) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              *reinterpret_cast<__half2*>(&qa[qc][j]) = __hmul2(*reinterpret_cast<const __half2*>(&qa[qc][j]), qs2);
            }
          }
        }
      }

      auto loadKAsync = [&](int kt, int buf) {
        uint8_t* dstB = dynSmem + ((size_t)wg * 2u + (size_t)buf) * (size_t)K_BUF_B;
        if constexpr (KMODE == 0 || KMODE == 1) {
          constexpr size_t slotB = (KMODE == 0) ? 16384u : 24576u;
          const uint4* src = reinterpret_cast<const uint4*>(
              static_cast<const uint8_t*>(kPtr) +
              (((size_t)rg * (size_t)kT + (size_t)kt) * 4u + (size_t)h) * slotB + (size_t)srw * 2048u);
          uint4* dst = reinterpret_cast<uint4*>(dstB);
          const int ks = ltid >> 1;
          const bool valid = (kt * 64 + ks < N);
          cpAsync16Z(&dst[ltid], &src[ltid], valid ? 16 : 0);
        } else if constexpr (KMODE == 2) {
          constexpr size_t slotB = 32768u;
          const uint4* src = reinterpret_cast<const uint4*>(
              static_cast<const uint8_t*>(kPtr) +
              (((size_t)rg * (size_t)kT + (size_t)kt) * 4u + (size_t)h) * slotB + (size_t)srw * 8192u);
          uint4* dst = reinterpret_cast<uint4*>(dstB);
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            const int idx = it * 128 + ltid;
            const int ks = idx >> 2;
            const bool valid = (kt * 64 + ks < N);
            cpAsync16Z(&dst[idx], &src[idx], valid ? 16 : 0);
          }
        } else {
          if constexpr (IS8) {
            uint4* dst = reinterpret_cast<uint4*>(dstB);
            const uint4* safeSrc = reinterpret_cast<const uint4*>(kQkvgRow);
            const int ks = ltid >> 1;
            const int c2 = ltid & 1;
            const int pos = kt * 64 + ks;
            const bool valid = (pos < N);
            const uint4* src = valid ? (reinterpret_cast<const uint4*>(kQkvgRow + (size_t)pos * qPosStride) + c2) : safeSrc;
            const int dstIdx = ks * 2 + (c2 ^ ((ks >> 2) & 1));
            cpAsync16Z(&dst[dstIdx], src, valid ? 16 : 0);
          } else {
            uint4* dst = reinterpret_cast<uint4*>(dstB);
            const uint4* safeSrc = reinterpret_cast<const uint4*>(kQkvgRow);
#pragma unroll
            for (int it = 0; it < 2; ++it) {
              const int idx = it * 128 + ltid;
              const int ks = idx >> 2, c4 = idx & 3;
              const int pos = kt * 64 + ks;
              const bool valid = (pos < N);
              const uint4* src = valid ? (reinterpret_cast<const uint4*>(kQkvgRow + (size_t)pos * qPosStride) + c4) : safeSrc;
              cpAsync16Z(&dst[ks * 4 + (c4 ^ ((ks >> 1) & 3))], src, valid ? 16 : 0);
            }
          }
        }
        cpAsyncCommit();
      };

      loadKAsync(0, 0);

      for (int kt = 0; kt < tiles; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < tiles) { loadKAsync(kt + 1, cur ^ 1); cpAsyncWait1(); }
        else                { cpAsyncWait0(); }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wgSync();

        uint8_t* kSmemPtr = dynSmem + ((size_t)wg * 2u + (size_t)cur) * (size_t)K_BUF_B;
        // Scan sampled row's K directly in smem (0 global traffic; OOB keys were zero-filled).
        {
          const uint4* kSmem4 = reinterpret_cast<const uint4*>(kSmemPtr);
          badBits |= scanVec4Bad(kSmem4[ltid], IS8);
          if constexpr (!IS8) {
            badBits |= scanVec4Bad(kSmem4[128 + ltid], false);
          }
        }
        // Scan sampled row's full Q tile + all unsampled rows' full Q & K tiles for NaN/Inf.
        scanQTileRow(row, kt);
        for (int extraSrw = srw + 1; extraSrw < srw + stepRows && rg * 4 + extraSrw < R; ++extraSrw) {
          scanKTileExtraRow(extraSrw, kt);
          scanQTileRow(rg * 4 + extraSrw, kt);
        }

        const uint32_t kAddr = smemAddr(kSmemPtr);
        const uint64_t bDesc0 = IS8 ? desc32(kAddr) : desc64(kAddr);
        const uint64_t bDesc1 = IS8 ? 0ull : desc64(kAddr + 32u);

        for (int qc = 0; qc < nQc; ++qc) {
          const int m0 = qc * 64 + lwarp * 16 + gid;
          const int m1 = m0 + 8;
          const size_t blkB = ((size_t)qc * (size_t)H + (size_t)h) * (size_t)tiles + (size_t)kt;
          const uint4* bPtr = biasWg + blkB * 4u * 128u;
          const uint32_t mInf = __ldg(&negInfMask[blkB * 128u + (size_t)ltid]);
          uint32_t d[16];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint4 v = __ldg(&bPtr[c * 128 + ltid]);
            d[4 * c + 0] = v.x; d[4 * c + 1] = v.y; d[4 * c + 2] = v.z; d[4 * c + 3] = v.w;
          }
          fenceR16(d);
          wgFence();
          if constexpr (IS8) {
            mmaS8(d, qa[qc], bDesc0);
          } else {
            mmaS16(d, &qa[qc][0], bDesc0);
            mmaS16(d, &qa[qc][4], bDesc1);
          }
          wgCommit();
          wgWait0();
          fenceR16(d);

          if (mInf != 0u) {
            constexpr uint32_t kNegInfH = 0xfc00u;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const bool liveRow = ((i & 1) == 0) ? (m0 < rowsQ) : (m1 < rowsQ);
              const uint32_t b0 = (mInf >> (2 * i)) & 1u;
              const uint32_t b1 = (mInf >> (2 * i + 1)) & 1u;
              if (liveRow && (b0 | b1)) {
                if (b0) {
                  const uint32_t lo = d[i] & 0xffffu;
                  if (((lo & 0x7fffu) > 0x7c00u) || (lo == 0x7c00u)) { badBits = 1u; }
                  d[i] = (d[i] & 0xffff0000u) | kNegInfH;
                }
                if (b1) {
                  const uint32_t hi = d[i] >> 16;
                  if (((hi & 0x7fffu) > 0x7c00u) || (hi == 0x7c00u)) { badBits = 1u; }
                  d[i] = (d[i] & 0x0000ffffu) | (kNegInfH << 16);
                }
              }
            }
          }

          __half2 hmx0 = *reinterpret_cast<__half2*>(&d[0]);
          __half2 hmx1 = *reinterpret_cast<__half2*>(&d[1]);
          if (m0 < rowsQ) { badBits |= isBadH2(d[0], mInf & 3u); }
          if (m1 < rowsQ) { badBits |= isBadH2(d[1], (mInf >> 2) & 3u); }
#pragma unroll
          for (int n8 = 1; n8 < 8; ++n8) {
            if (m0 < rowsQ) { badBits |= isBadH2(d[2 * n8],     (mInf >> (4 * n8)) & 3u); }
            if (m1 < rowsQ) { badBits |= isBadH2(d[2 * n8 + 1], (mInf >> (4 * n8 + 2)) & 3u); }
            hmx0 = __hmax2(hmx0, *reinterpret_cast<__half2*>(&d[2 * n8]));
            hmx1 = __hmax2(hmx1, *reinterpret_cast<__half2*>(&d[2 * n8 + 1]));
          }
          float2 fm0 = __half22float2(hmx0), fm1 = __half22float2(hmx1);
          float mx0 = wmax4(fmaxf(fm0.x, fm0.y));
          float mx1 = wmax4(fmaxf(fm1.x, fm1.y));
          const bool live0 = wmax4(((~mInf) & 0x33333333u) ? 1.f : 0.f) > 0.f;
          const bool live1 = wmax4(((~mInf) & 0xccccccccu) ? 1.f : 0.f) > 0.f;
          const bool ok0 = live0 && !isnan(mx0) && !isinf(mx0);
          const bool ok1 = live1 && !isnan(mx1) && !isinf(mx1);
          if ((m0 < rowsQ && live0 && !ok0) || (m1 < rowsQ && live1 && !ok1)) { badBits = 1u; }
          __half2 hMx0 = __float2half2_rn(ok0 ? mx0 : 0.f);
          __half2 hMx1 = __float2half2_rn(ok1 ? mx1 : 0.f);

          __half2 hs0 = __float2half2_rn(0.f), hs1 = __float2half2_rn(0.f);
#pragma unroll
          for (int n8 = 0; n8 < 8; ++n8) {
            __half2 x0 = __hsub2(*reinterpret_cast<__half2*>(&d[2 * n8]),     hMx0);
            __half2 x1 = __hsub2(*reinterpret_cast<__half2*>(&d[2 * n8 + 1]), hMx1);
            if ((n8 & 1) == 0) {
              hs0 = __hadd2(hs0, ex2h2Sfu(x0));
              hs1 = __hadd2(hs1, ex2h2Sfu(x1));
            } else {
              hs0 = __hadd2(hs0, ex2h2FmaFast(x0));
              hs1 = __hadd2(hs1, ex2h2FmaFast(x1));
            }
          }
          float2 fs0 = __half22float2(hs0), fs1 = __half22float2(hs1);
          float s0 = wsum4(fs0.x + fs0.y);
          float s1 = wsum4(fs1.x + fs1.y);
          if (tid4 == 0) {
            if (m0 < rowsQ) {
              sLse[(wg * LSE_ROWS + m0) * LSE_STRIDE + kt] = (ok0 && s0 > 0.f) ? (mx0 + log2f(s0)) : -1e30f;
            }
            if (m1 < rowsQ) {
              sLse[(wg * LSE_ROWS + m1) * LSE_STRIDE + kt] = (ok1 && s1 > 0.f) ? (mx1 + log2f(s1)) : -1e30f;
            }
          }
        }
        wgSync();
      }

      for (int qt = lwarp; qt < tiles; qt += 4) {
        if constexpr (!LONG64) {
          float myP = 0.f;
          bool bad = false;
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const float lse = (lane < tiles) ? sLse[(wg * LSE_ROWS + qt * 2 + q) * LSE_STRIDE + lane] : -1e30f;
            const float gmx = wmax32(lse);
            const float w = (lane < tiles && lse > -1e20f && gmx > -1e20f) ? exp2f(lse - gmx) : 0.f;
            const float z = wsum32(w);
            if (!(z > 0.f) || !(z < 1e30f)) { bad = true; }
            else { myP += w / z; }
          }
          if (bad && lane == 0) { atomicOr(&sBad, 1u); }
          const float contrib = (lane < tiles) ? ((0.5f / (float)nrLive) * myP) : 0.f;
          const int idx = (wg * W_QT + qt) * W_T + lane;
          sW[idx] = (si == 0) ? contrib : (sW[idx] + contrib);
        } else {
          float myP0 = 0.f, myP1 = 0.f;
          bool bad = false;
          const int t0 = lane, t1 = lane + 32;
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const float lse0 = (t0 < tiles) ? sLse[(wg * LSE_ROWS + qt * 2 + q) * LSE_STRIDE + t0] : -1e30f;
            const float lse1 = (t1 < tiles) ? sLse[(wg * LSE_ROWS + qt * 2 + q) * LSE_STRIDE + t1] : -1e30f;
            const float gmx = wmax32(fmaxf(lse0, lse1));
            const float w0 = (t0 < tiles && lse0 > -1e20f && gmx > -1e20f) ? exp2f(lse0 - gmx) : 0.f;
            const float w1 = (t1 < tiles && lse1 > -1e20f && gmx > -1e20f) ? exp2f(lse1 - gmx) : 0.f;
            const float z = wsum32(w0 + w1);
            if (!(z > 0.f) || !(z < 1e30f)) { bad = true; }
            else { myP0 += w0 / z; myP1 += w1 / z; }
          }
          if (bad && lane == 0) { atomicOr(&sBad, 1u); }
          const float scale = 0.5f / (float)nrLive;
          if (t0 < tiles) {
            const int idx0 = (wg * W_QT + qt) * W_T + t0;
            sW[idx0] = (si == 0) ? (scale * myP0) : (sW[idx0] + scale * myP0);
          }
          if (t1 < tiles) {
            const int idx1 = (wg * W_QT + qt) * W_T + t1;
            sW[idx1] = (si == 0) ? (scale * myP1) : (sW[idx1] + scale * myP1);
          }
        }
      }
    }
    if (__any_sync(~0u, badBits != 0u)) {
      if (lane == 0) { atomicOr(&sBad, 1u); }
    }
  }
  __syncthreads();

  if (nLiveHf == 2 && poolPct > 0) {
    const float a = 0.01f * (float)poolPct;
    for (int qt = warp; qt < tiles; qt += 8) {
      if constexpr (!LONG64) {
        const float x = sW[qt * W_T + lane], y = sW[(W_QT + qt) * W_T + lane];
        sW[qt * W_T + lane] = a * x + (1.f - a) * y;
        sW[(W_QT + qt) * W_T + lane] = a * y + (1.f - a) * x;
      } else {
        for (int pass = 0; pass < 2; ++pass) {
          const int t = pass * 32 + lane;
          if (t < tiles) {
            const float x = sW[qt * W_T + t], y = sW[(W_QT + qt) * W_T + t];
            sW[qt * W_T + t] = a * x + (1.f - a) * y;
            sW[(W_QT + qt) * W_T + t] = a * y + (1.f - a) * x;
          }
        }
      }
    }
    __syncthreads();
  }

  const float thr = 0.01f * (float)thrPct;
  const bool forceDense = (sBad != 0u) || (massFloor >= 1.f);

  auto pickMask64 = [&](float myP0, float myP1, uint64_t fMask) -> uint64_t {
    if (forceDense) { return fullM64; }
    const int t0 = lane, t1 = lane + 32;
    const float pSum = LONG64 ? wsum32(myP0 + myP1) : wsum32(myP0);
    if (pSum > 0.f) {
      myP0 /= pSum;
      if constexpr (LONG64) { myP1 /= pSum; }
    } else {
      myP0 = (t0 < tiles) ? (1.f / (float)tiles) : 0.f;
      if constexpr (LONG64) { myP1 = (t1 < tiles) ? (1.f / (float)tiles) : 0.f; }
    }
    uint64_t m = fMask & fullM64;
    float kept = wsum32(((t0 < tiles && ((m >> t0) & 1ull) != 0ull) ? myP0 : 0.f) +
                        ((LONG64 && t1 < tiles && ((m >> t1) & 1ull) != 0ull) ? myP1 : 0.f));
    while ((kept < massFloor || __popcll(m) < minKeep || thrPct > 0) && m != fullM64) {
      const bool av0 = (t0 < tiles) && (((m >> t0) & 1ull) == 0ull);
      const bool av1 = LONG64 && (t1 < tiles) && (((m >> t1) & 1ull) == 0ull);
      const uint32_t c0 = (av0 && myP0 > 0.f) ? __float_as_uint(myP0) : 0u;
      const uint32_t c1 = (av1 && myP1 > 0.f) ? __float_as_uint(myP1) : 0u;
      const uint32_t cMax = (c0 > c1) ? c0 : c1;
      uint32_t bu = 0u;
      asm("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(bu) : "r"(cMax));
      const uint32_t tie0 = __ballot_sync(~0u, av0 && c0 == bu);
      const uint32_t tie1 = LONG64 ? __ballot_sync(~0u, av1 && c1 == bu) : 0u;
      if (!tie0 && !tie1) { break; }
      const float bestV = (bu > 0u) ? __uint_as_float(bu) : 0.f;
      if (thrPct > 0 && kept >= massFloor && __popcll(m) >= minKeep && bestV * (float)tiles < thr) { break; }
      if (tie0) { m |= (1ull << (__ffs((int)tie0) - 1)); }
      else      { m |= (1ull << (32 + __ffs((int)tie1) - 1)); }
      if (bu > 0u) { kept += bestV; }
    }
    if (__popcll(m) < 3) { m = (m | 7ull) & fullM64; }
    return m & fullM64;
  };

  int nItems = 0, nTrip = 0, nPair = 0;
  if (itemKind == 0) {
    nPair = (3 - (tiles % 3)) % 3; nTrip = (tiles - 2 * nPair) / 3; nItems = nTrip + nPair;
  } else {
    nPair = (4 - (tiles % 4)) % 4; nTrip = (tiles - 3 * nPair) / 4; nItems = nTrip + nPair;
  }

  const int effDiag = isMsa ? 0 : spDiag;

  for (int it = warp; it < nItems; it += 8) {
    int qt0 = 0, nq = 0;
    if (itemKind == 0) {
      if (it < nTrip) { qt0 = it * 3; nq = 3; }
      else            { qt0 = nTrip * 3 + (it - nTrip) * 2; nq = 2; }
    } else {
      if (it < nTrip) { qt0 = it * 4; nq = 4; }
      else            { qt0 = nTrip * 4 + (it - nTrip) * 3; nq = 3; }
    }

    uint64_t fBase = 0ull;
    if (forceLast) { fBase |= (1ull << (tiles - 1)); }
    if (effDiag & (1 | 4)) {
      for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
        if (effDiag & 1) { fBase |= (1ull << q); }
        if (effDiag & 4) {
          if (q > 0) { fBase |= (1ull << (q - 1)); }
          if (q + 1 < tiles) { fBase |= (1ull << (q + 1)); }
        }
      }
    }

    for (int hf = 0; hf < nLiveHf; ++hf) {
      const int rg = 2 * g8 + hf;
      float myP0 = 0.f, myP1 = 0.f;
      if (lane < tiles) {
        for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
          myP0 += sW[(hf * W_QT + q) * W_T + lane];
        }
      }
      if constexpr (LONG64) {
        if (lane + 32 < tiles) {
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
            myP1 += sW[(hf * W_QT + q) * W_T + lane + 32];
          }
        }
      }
      uint64_t fMask = fBase;
      if (effDiag & 2) {
        const int rt = (rowBase + rg * 4) >> 6;
        if (rt < tiles) { fMask |= (1ull << rt); }
        if (effDiag & 8) {
          if (rt > 0) { fMask |= (1ull << (rt - 1)); }
          if (rt + 1 < tiles) { fMask |= (1ull << (rt + 1)); }
        }
      }
      const uint64_t m = pickMask64(myP0, myP1, fMask);
      if (lane == 0) {
        uint64_t* dst = itemMask64 + ((size_t)rg * (size_t)H + (size_t)h) * 64u;
        for (int q = qt0; q < qt0 + nq && q < tiles; ++q) { dst[q] = m; }
      }
    }
  }

  if (g8 == 0 && h == 0 && tid == 0) {
    spBuf[0] = 3u;
    spBuf[1] = (uint32_t)effDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)H;
    spBuf[4] = (uint32_t)rowBase;
    spBuf[5] = (uint32_t)R;
    spBuf[6] = 0u;
    spBuf[7] = forceLast ? 0u : 1u;
  }
#else
  (void)qU8; (void)kPtr; (void)biasWg; (void)negInfMask; (void)badHead; (void)spBuf;
  (void)qMode; (void)qHp; (void)kT; (void)H; (void)N; (void)R; (void)rowBase; (void)tiles;
  (void)isMsa; (void)itemKind; (void)spDiag; (void)minKeep;
  (void)poolPct; (void)thrPct; (void)massFloor; (void)qkScale; (void)nr;
#endif
}

struct BoundWorkspace {
  uint8_t* base = nullptr;
  WorkspaceLayout lay{};
};

static LF_TLS BoundWorkspace TLS_WS{};

static constexpr int kSmem8_32  = 8192 + 2 * 64 * 33 * 4 + 2 * 32 * 32 * 4;
static constexpr int kSmem16_32 = 16384 + 2 * 64 * 33 * 4 + 2 * 32 * 32 * 4;
static constexpr int kSmem8_64  = 8192 + 2 * 128 * 65 * 4 + 2 * 64 * 64 * 4;
static constexpr int kSmem16_64 = 16384 + 2 * 128 * 65 * 4 + 2 * 64 * 64 * 4;

inline bool devIsSm90(int dev) {
  if (dev < 0 || dev >= 16) { return false; }
  static std::atomic<int> sm90Ok[16];
  int st = sm90Ok[dev].load(std::memory_order_relaxed);
  if (st != 0) { return st > 0; }
  // Never clear or poison a pre-existing sticky CUDA error before inspecting attributes.
  if (cudaPeekAtLastError() != cudaSuccess) { return false; }
  int maj = 0, min = 0;
  cudaFuncAttributes probeAttr{};
  cudaFuncAttributes kernAttr{};
  const bool ok =
      (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
      (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
      (maj == 9 && min == 0) &&
      (cudaFuncGetAttributes(&probeAttr, af2SpHopperProbeK) == cudaSuccess) &&
      (probeAttr.ptxVersion == 90) &&
      (probeAttr.maxThreadsPerBlock == 32) &&
      (cudaFuncGetAttributes(&kernAttr, af2SpSoftWgmmaK<true, 0, false>) == cudaSuccess) &&
      (kernAttr.ptxVersion == 90);
  if (!ok) {
    (void)cudaGetLastError();
    st = -1;
  } else {
    st = 1;
  }
  sm90Ok[dev].store(st, std::memory_order_relaxed);
  return st > 0;
}

inline void prepLong64Smem(int dev) {
  static LF_TLS bool prepped[16] = {};
  if (dev < 0 || dev >= 16 || prepped[dev]) { return; }
  auto setAttr = [](auto kFn, int smemBytes) {
    const cudaError_t e = cudaFuncSetAttribute(kFn, cudaFuncAttributeMaxDynamicSharedMemorySize, smemBytes);
    if (e != cudaSuccess) {
      fprintf(stderr, "af2sp: cudaFuncSetAttribute(%d) failed: %s\n", smemBytes, cudaGetErrorString(e));
      std::fflush(stderr);
      std::_Exit(1);
    }
  };
  setAttr(af2SpSoftWgmmaK<true,  0, true>, kSmem8_64);
  setAttr(af2SpSoftWgmmaK<true,  1, true>, kSmem8_64);
  setAttr(af2SpSoftWgmmaK<false, 2, true>, kSmem16_64);
  setAttr(af2SpSoftWgmmaK<true,  3, true>, kSmem8_64);
  setAttr(af2SpSoftWgmmaK<false, 3, true>, kSmem16_64);
  prepped[dev] = true;
}

template <class KFn>
inline void launchSelK(KFn kFn, int smemBytes, dim3 grid, dim3 block,
                       bool usePdl, cudaStream_t stream,
                       const uint8_t* qU8, const void* kPtr,
                       const uint4* dBiasWg, const uint32_t* dNegInfMask, const uint32_t* dBadHead,
                       uint32_t* spBuf,
                       int qMode, int qHp, int kT, int H, int N, int R, int rowBase, int tiles,
                       bool isMsa, int itemKind, int spDiag, int minKeep,
                       int poolPct, int thrPct, float massFloor, float qkScale, int nr) {
  // The final shared array is sW[2][tileCap][tileCap]. Each active group
  // writes only the first tiles rows. With R <= 4 only group zero runs.
  const int tileCap = tiles <= 32 ? 32 : 64;
  const int unusedRows = tileCap - tiles + (R <= 4 ? tileCap : 0);
  smemBytes -= unusedRows * tileCap * int(sizeof(float));
  if (usePdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = (size_t)smemBytes;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kFn,
        qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, spBuf,
        qMode, qHp, kT, H, N, R, rowBase, tiles, isMsa, itemKind, spDiag, minKeep,
        poolPct, thrPct, massFloor, qkScale, nr);
    if (e != cudaSuccess) {
      fprintf(stderr, "af2sp: cudaLaunchKernelEx(af2SpSoftWgmmaK) failed: %s\n", cudaGetErrorString(e));
      std::fflush(stderr);
      std::_Exit(1);
    }
    return;
  }
  kFn<<<grid, block, (size_t)smemBytes, stream>>>(
      qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, spBuf,
      qMode, qHp, kT, H, N, R, rowBase, tiles, isMsa, itemKind, spDiag, minKeep,
      poolPct, thrPct, massFloor, qkScale, nr);
}

}  // namespace

bool sm90Ready() {
  int dev = 0;
  if (cudaPeekAtLastError() != cudaSuccess) { return false; }
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return devIsSm90(dev);
}

void bindFoldWorkspace(void* devPtr, const WorkspaceLayout& lay) {
  TLS_WS.base = static_cast<uint8_t*>(devPtr);
  TLS_WS.lay = lay;
  if (devPtr && lay.tiles > 32) {
    int dev = 0;
    const cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) {
      fprintf(stderr, "af2sp: cudaGetDevice failed in bindFoldWorkspace: %s\n", cudaGetErrorString(e));
      std::fflush(stderr);
      std::_Exit(1);
    }
    if (devIsSm90(dev)) {
      prepLong64Smem(dev);
    }
  }
}

void clearFoldState() {
  TLS_WS = {};
  FOLD_ACTIVE = false;
  DENSE_THIS_PASS = false;
  SEER16_ACTIVE = false;
}

uint32_t* spSelectHook(
    void* ctx,
    const void* qPtr, const void* kPtr, const half* bias, int stride, bool biasT,
    int n, int r, int heads,
    bool is8, bool pv8t, bool pv8tPack, bool qPacked, bool qCompact,
    int kT, int kvRg4, int qHp, float qkScale, int itemKind,
    int nr, int stag, cudaStream_t stream, bool pdlUse) {
  (void)kvRg4;
  (void)stag;
  if (!ctx || !qPtr || !kPtr || !bias || !FOLD_ACTIVE || DENSE_THIS_PASS) { return nullptr; }
  const SpReq* req = static_cast<const SpReq*>(ctx);
  if (req->isMsa) {
    if (!msaEnabled()) { return nullptr; }
  } else {
    if (!enabled()) { return nullptr; }
  }
  if (n < minN(req->isMsa, is8) || n > maxN() || n > MAX_SP_N ||
      heads < 1 || heads > 16 || r <= 0 || r > MAX_SP_N) {
    return nullptr;
  }
  if (!req->isMsa && r > n) { return nullptr; }
  if (is8 && pv8t && !pv8tPack) { return nullptr; }

  const int tiles = (n + 63) / 64;
  if (tiles < MIN_SP_TILES || tiles > 64) { return nullptr; }

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    fprintf(stderr, "af2sp: cudaGetDevice failed in spSelectHook\n");
    std::fflush(stderr);
    std::_Exit(1);
  }
  if (!devIsSm90(dev)) { return nullptr; }

  const int nQc = (tiles > 32) ? 2 : 1;
  const size_t blk = (size_t)nQc * (size_t)heads * (size_t)tiles;
  const size_t needBiasB = blk * 4u * 128u * 16u;
  const size_t needMaskB = blk * 128u * sizeof(uint32_t);
  const int rg4 = (r + 3) / 4;
  const size_t needSpB = 16u * sizeof(uint32_t) + (size_t)rg4 * (size_t)heads * 64u * sizeof(uint64_t);

  if (!TLS_WS.base ||
      needBiasB > TLS_WS.lay.biasBytes ||
      needMaskB > TLS_WS.lay.maskBytes ||
      needSpB > TLS_WS.lay.spBufBytes) {
    fprintf(stderr,
            "af2sp: pre-allocated workspace missing or undersized (base=%p, need=%zu/%zu/%zu, cap=%zu/%zu/%zu, n=%d, r=%d, H=%d)\n",
            static_cast<void*>(TLS_WS.base), needBiasB, needMaskB, needSpB,
            TLS_WS.lay.biasBytes, TLS_WS.lay.maskBytes, TLS_WS.lay.spBufBytes, n, r, heads);
    std::fflush(stderr);
    std::_Exit(1);
  }

  uint4*    dBiasWg     = reinterpret_cast<uint4*>(TLS_WS.base + TLS_WS.lay.biasOff);
  uint32_t* dNegInfMask = reinterpret_cast<uint32_t*>(TLS_WS.base + TLS_WS.lay.maskOff);
  uint32_t* dBadHead    = reinterpret_cast<uint32_t*>(TLS_WS.base + TLS_WS.lay.badOff);
  uint32_t* dSpBuf      = reinterpret_cast<uint32_t*>(TLS_WS.base + TLS_WS.lay.spBufOff);

  const cudaError_t e1 = cudaMemsetAsync(dNegInfMask, 0, needMaskB, stream);
  const cudaError_t e2 = cudaMemsetAsync(dBadHead, 0, 16u * sizeof(uint32_t), stream);
  if (e1 != cudaSuccess || e2 != cudaSuccess) {
    fprintf(stderr, "af2sp: cudaMemsetAsync failed: %s / %s\n", cudaGetErrorString(e1), cudaGetErrorString(e2));
    std::fflush(stderr);
    std::_Exit(1);
  }

  const bool long64 = (tiles > 32);
  static const bool selPdlEnv = envInt2("AF3_AF2_SP_PDL", "AF3_FL_SP_SEL_PDL", 1) > 0;
  const bool usePdl = pdlUse && selPdlEnv;

  // Stage 1: full-tile bias NaN/+Inf scan + sampled WGMMA bias & negInfMask pack.
  {
    const dim3 g1((unsigned)tiles, (unsigned)tiles, (unsigned)heads);
    auto launchB = [&](auto biasK) {
      if (usePdl) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = g1; cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        const cudaError_t e = cudaLaunchKernelEx(&cfg, biasK, bias, stride, heads, n, tiles,
            reinterpret_cast<uint32_t*>(dBiasWg), dNegInfMask, dBadHead);
        if (e != cudaSuccess) {
          fprintf(stderr, "af2sp: cudaLaunchKernelEx(af2BiasSmpK) failed: %s\n", cudaGetErrorString(e));
          std::fflush(stderr);
      std::_Exit(1);
        }
        return;
      }
      biasK<<<g1, 128, 0, stream>>>(
          bias, stride, heads, n, tiles,
          reinterpret_cast<uint32_t*>(dBiasWg), dNegInfMask, dBadHead);
    };
    if (biasT) {
      if (long64) { launchB(af2BiasSmpK<true, true>); }
      else        { launchB(af2BiasSmpK<true, false>); }
    } else {
      if (long64) { launchB(af2BiasSmpK<false, true>); }
      else        { launchB(af2BiasSmpK<false, false>); }
    }
  }

  // Stage 2 thresholds / tuning.
  static const int floor8Env   = envInt3("AF3_AF2_SP8_F", "AF3_AF2_SP_FLOOR", "AF3_FL_SP_FLOOR", LF_AF2_SP8_F);
  static const int floor16Env  = envInt3("AF3_AF2_SP16_F", "AF3_AF2_SP_FLOOR", "AF3_FL_SP_FLOOR", LF_AF2_SP16_F);
  static const int floorMsaEnv = envInt3("AF3_AF2_MSA_SP_F", "AF3_AF2_MSA_SP_FLOOR", "AF3_AF2_SP_FLOOR", LF_AF2_MSA_SP_F);
  const float massFloor = 0.01f * (float)(req->isMsa ? floorMsaEnv : (is8 ? floor8Env : floor16Env));

  static const int thr8PairEnv  = envInt3("AF3_AF2_SP8_T", "AF3_AF2_SP_THR8", "AF3_AF2_SP_THR", LF_AF2_SP8_T);
  static const int thr16PairEnv = envInt3("AF3_AF2_SP16_T", "AF3_AF2_SP_THR16", "AF3_AF2_SP_THR", LF_AF2_SP16_T);
  static const int thrMsaEnv    = envInt3("AF3_AF2_MSA_SP_T", "AF3_AF2_MSA_SP_THR", "AF3_AF2_SP_THR", LF_AF2_MSA_SP_T);
  const int thrPct = req->isMsa ? thrMsaEnv : (is8 ? thr8PairEnv : thr16PairEnv);

  static const int poolPairEnv = envInt3("AF3_AF2_SP_POOL", "AF3_FL_SP_POOL", nullptr, LF_AF2_SP_POOL);
  static const int poolMsaEnv  = envInt2("AF3_AF2_MSA_SP_POOL", nullptr, LF_AF2_MSA_SP_POOL);
  const int poolPct = req->isMsa ? poolMsaEnv : poolPairEnv;

  static const int minKeepEnv = envInt2("AF3_AF2_SP_MIN_KEEP", nullptr, 3);
  const int minKeep = (minKeepEnv > 3) ? minKeepEnv : 3;

  static const int diagEnv = envInt2("AF3_AF2_SP_DIAG", nullptr, 0);
  const int spDiag = req->isMsa ? 0 : diagEnv;

  const int effNr = (nr >= 1 && nr <= 2) ? nr : 2;

  const int qMode = (is8 || !req->isMsa)
      ? (qPacked ? 0 : ((pv8tPack || qCompact) ? 1 : 2))
      : 2;
  const int kMode = is8
      ? (pv8tPack ? (pv8t ? 0 : 1) : 3)
      : (pv8tPack ? 2 : 3);

  const int g8Cnt = (r + 7) / 8;
  const dim3 g2((unsigned)g8Cnt, (unsigned)heads);
  const uint8_t* qU8 = static_cast<const uint8_t*>(qPtr);

  if (kMode == 0) {
    if (long64) {
      launchSelK(af2SpSoftWgmmaK<true, 0, true>, kSmem8_64, g2, dim3(256), usePdl, stream,
          qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
          qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
          poolPct, thrPct, massFloor, qkScale, effNr);
    } else {
      launchSelK(af2SpSoftWgmmaK<true, 0, false>, kSmem8_32, g2, dim3(256), usePdl, stream,
          qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
          qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
          poolPct, thrPct, massFloor, qkScale, effNr);
    }
  } else if (kMode == 1) {
    if (long64) {
      launchSelK(af2SpSoftWgmmaK<true, 1, true>, kSmem8_64, g2, dim3(256), usePdl, stream,
          qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
          qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
          poolPct, thrPct, massFloor, qkScale, effNr);
    } else {
      launchSelK(af2SpSoftWgmmaK<true, 1, false>, kSmem8_32, g2, dim3(256), usePdl, stream,
          qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
          qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
          poolPct, thrPct, massFloor, qkScale, effNr);
    }
  } else if (kMode == 2) {
    if (long64) {
      launchSelK(af2SpSoftWgmmaK<false, 2, true>, kSmem16_64, g2, dim3(256), usePdl, stream,
          qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
          qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
          poolPct, thrPct, massFloor, qkScale, effNr);
    } else {
      launchSelK(af2SpSoftWgmmaK<false, 2, false>, kSmem16_32, g2, dim3(256), usePdl, stream,
          qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
          qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
          poolPct, thrPct, massFloor, qkScale, effNr);
    }
  } else {
    if (is8) {
      if (long64) {
        launchSelK(af2SpSoftWgmmaK<true, 3, true>, kSmem8_64, g2, dim3(256), usePdl, stream,
            qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
            qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
            poolPct, thrPct, massFloor, qkScale, effNr);
      } else {
        launchSelK(af2SpSoftWgmmaK<true, 3, false>, kSmem8_32, g2, dim3(256), usePdl, stream,
            qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
            qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
            poolPct, thrPct, massFloor, qkScale, effNr);
      }
    } else {
      if (long64) {
        launchSelK(af2SpSoftWgmmaK<false, 3, true>, kSmem16_64, g2, dim3(256), usePdl, stream,
            qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
            qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
            poolPct, thrPct, massFloor, qkScale, effNr);
      } else {
        launchSelK(af2SpSoftWgmmaK<false, 3, false>, kSmem16_32, g2, dim3(256), usePdl, stream,
            qU8, kPtr, dBiasWg, dNegInfMask, dBadHead, dSpBuf,
            qMode, qHp, kT, heads, n, r, req->rowBase, tiles, req->isMsa, itemKind, spDiag, minKeep,
            poolPct, thrPct, massFloor, qkScale, effNr);
      }
    }
  }

  return dSpBuf;
}

}  // namespace af2sp

#endif  // LF_AF2_SP_ON
