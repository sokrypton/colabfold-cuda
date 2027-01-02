#include "af2_only.h"
#include "fl8_4x4_unified.h"
// cf-af2 alone never launches the e5m2 softmax, so its E1 units stay empty. Only with the separate forms: the combined ones
// keep every 8-bit V form in these units.
#if !LF_FL8_4X4_UNIFIED && defined(FL8_4X4_LAST) && defined(FL8_4X4_E5) && FL8_4X4_E5 == 1 && defined(LF_FL8_PV8_E5) && LF_FL8_PV8_E5 == 0
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
namespace fl90 {
struct Params;
static void noE5() { fprintf(stderr, "flash90_4x4: the e5m2 softmax forms are not in this binary (LF_FL8_PV8_E5=0)\n"); exit(1); }
#if FL8_4X4_LAST == 32
void run8_4x4L32E1(const Params&, int, cudaStream_t, bool) { noE5(); }
#elif FL8_4X4_LAST == 48
void run8_4x4L48E1(const Params&, int, cudaStream_t, bool) { noE5(); }
#elif FL8_4X4_LAST == 64
void run8_4x4L64E1(const Params&, int, cudaStream_t, bool) { noE5(); }
#endif
}  // namespace fl90
#else
#ifndef LF_FL8_GSMEM
#define LF_FL8_GSMEM 2
#endif
#ifndef LF_FL8_P8_GSMEM
#define LF_FL8_P8_GSMEM 0  // extend the one-slot experiment to dense paired items
#endif
#if LF_FL8_P8_GSMEM != 0 && LF_FL8_P8_GSMEM != 1
#error "LF_FL8_P8_GSMEM must be 0 or 1"
#endif
// 8-bit Hopper 4x4 PV_HACC triangle attention kernels.
#include "flash90_4x4_common.cuh"
#include "flash90_sp_128.h"
// Only the device helpers and layout constants are needed in this unit.
#define LF_SEER_KERNEL_TU 1
#include "seer_meta.cuh"
#undef LF_SEER_KERNEL_TU
#ifndef LF_AF2_SP
#define LF_AF2_SP 0
#endif

// Experimental dense LAST=64 schedule. Bit 0 selects 9 items per group,
// bit 1 selects 15. Leave the existing 11-item schedule unchanged.
#ifndef LF_FL8_PAIR8_CYCLE
#define LF_FL8_PAIR8_CYCLE 0
#endif

// Like LF_FL16_PAIR8_R1_WIDE, select the other last-key widths for the
// dense gated 4m+1 schedule (bit 0: 16, bit 1: 48, bit 2: 64).
#ifndef LF_FL8_PAIR8_R1_WIDE
#define LF_FL8_PAIR8_R1_WIDE 0
#endif
#if LF_FL8_PAIR8_R1_WIDE < 0 || LF_FL8_PAIR8_R1_WIDE > 7
#error "LF_FL8_PAIR8_R1_WIDE is a mask in 0..7"
#endif

// Dense PAIR8 only. Rotate 11-item groups on grids divisible by 11.
#ifndef LF_FL8_DENSE_ROT11
#define LF_FL8_DENSE_ROT11 0
#endif

// WARP #1256. Rotate complete groups of four quads when G fixes a CTA
// to the same quarter each wave. All producers and consumers use itemAt.
#ifndef LF_FL8_SEER_ROT4
#define LF_FL8_SEER_ROT4 0
#endif
#ifndef LF_FL8_BIAS_FIRST
#define LF_FL8_BIAS_FIRST 0   // bit 0 LAST=16, bit 1 LAST=32
#endif
#ifndef LF_FL8_3W
#define LF_FL8_3W 0
#endif

#ifndef LF_FL_SEER_BIAS_SKIP_RANK
#define LF_FL_SEER_BIAS_SKIP_RANK 0
#endif

// The selector and its host entry point are defined once, in the hot unit (flash90_4x4_8_hot_tu.cu): its kernels launch
// with the hot forms, and a fold then loads no 4x4 unit's whole module for them.
#if LF_FL_SP_SEER != 0 && (!LF_AF2_ONLY_ON || LF_AF2_SEER_ON || LF_AF2_SP || LF_AF2_MSA16_SP_ON || LF_AF2_MSA8_SP_ON || (defined(LF_AF2_SEER_SM12) && LF_AF2_SEER_SM12)) && defined(LF_FL8_4X4_HOT)
#include "flash90_seer_common.cuh"
namespace seer {
#if LF_FL_SP_SEER_V3 != 0

// v3 Selector Stage 1A: 1-pass coalesced half2 bias tile stats (grid = tiles x tiles x heads, 0 memsets, 0 atomics).
template <bool BIAS_T>
__global__ void __launch_bounds__(128, 4) biasTileK(
    const half* __restrict__ bias, int n, int stride, int tiles,
    float* __restrict__ rowLse, uint8_t* __restrict__ tileBad) {
#if LF_FL90
  const int kt = blockIdx.x, qt = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, qEnd = min(n, q0 + 64), qCnt = qEnd - q0;
  const int k0 = kt * 64, kEnd = min(n, k0 + 64), kCnt = kEnd - k0;

  uint32_t warpBad = 0u;

  if constexpr (!BIAS_T) {
    const bool fullK = (kCnt == 64);
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      const half* rp = bias + ((size_t)h * (size_t)n + (size_t)qi) * (size_t)stride + k0;
      float v0 = -1e30f, v1 = -1e30f;
      int f0 = 0, f1 = 0;
      const int kl0 = lane * 2, kl1 = kl0 + 1;
      if (fullK && (((uintptr_t)rp & 3u) == 0u)) {
        const float2 fv = __half22float2(*reinterpret_cast<const half2*>(rp + kl0));
        if (isnan(fv.x) || (isinf(fv.x) && fv.x > 0.f)) warpBad = 1u;
        else if (!isinf(fv.x)) { v0 = fv.x; f0 = 1; }
        if (isnan(fv.y) || (isinf(fv.y) && fv.y > 0.f)) warpBad = 1u;
        else if (!isinf(fv.y)) { v1 = fv.y; f1 = 1; }
      } else {
        if (kl0 < kCnt) {
          const float x = __half2float(rp[kl0]);
          if (isnan(x) || (isinf(x) && x > 0.f)) warpBad = 1u;
          else if (!isinf(x)) { v0 = x; f0 = 1; }
        }
        if (kl1 < kCnt) {
          const float y = __half2float(rp[kl1]);
          if (isnan(y) || (isinf(y) && y > 0.f)) warpBad = 1u;
          else if (!isinf(y)) { v1 = y; f1 = 1; }
        }
      }
      float rmx = fmaxf(v0, v1);
      int hasFin = f0 | f1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      hasFin = __any_sync(~0u, hasFin);
      float esum = 0.f;
      if (hasFin) {
        if (f0) esum += exp2f(v0 - rmx);
        if (f1) esum += exp2f(v1 - rmx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
      }
      if (lane == 0) {
        rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + kt] =
            (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
      }
    }
  } else {
    __shared__ half sB[64][66];
    const bool fullQ = (qCnt == 64);
    for (int kl = warp; kl < kCnt; kl += 4) {
      const int kj = k0 + kl;
      const half* rp = bias + ((size_t)h * (size_t)n + (size_t)kj) * (size_t)stride + q0;
      const int ql0 = lane * 2;
      if (fullQ && (((uintptr_t)rp & 3u) == 0u)) {
        *reinterpret_cast<half2*>(&sB[kl][ql0]) = *reinterpret_cast<const half2*>(rp + ql0);
      } else {
        if (ql0 < qCnt) sB[kl][ql0] = rp[ql0];
        if (ql0 + 1 < qCnt) sB[kl][ql0 + 1] = rp[ql0 + 1];
      }
    }
    __syncthreads();
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      float v0 = -1e30f, v1 = -1e30f;
      int f0 = 0, f1 = 0;
      if (lane < kCnt) {
        const float x = __half2float(sB[lane][ql]);
        if (isnan(x) || (isinf(x) && x > 0.f)) warpBad = 1u;
        else if (!isinf(x)) { v0 = x; f0 = 1; }
      }
      if (lane + 32 < kCnt) {
        const float y = __half2float(sB[lane + 32][ql]);
        if (isnan(y) || (isinf(y) && y > 0.f)) warpBad = 1u;
        else if (!isinf(y)) { v1 = y; f1 = 1; }
      }
      float rmx = fmaxf(v0, v1);
      int hasFin = f0 | f1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      hasFin = __any_sync(~0u, hasFin);
      float esum = 0.f;
      if (hasFin) {
        if (f0) esum += exp2f(v0 - rmx);
        if (f1) esum += exp2f(v1 - rmx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
      }
      if (lane == 0) {
        rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + kt] =
            (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
      }
    }
  }

  warpBad = __any_sync(~0u, warpBad != 0u) ? 1u : 0u;
  __shared__ uint32_t sBad[4];
  if (lane == 0) sBad[warp] = warpBad;
  __syncthreads();
  if (tid == 0) {
    const uint32_t bad = sBad[0] | sBad[1] | sBad[2] | sBad[3];
    tileBad[(h * MAX_TILES + qt) * MAX_TILES + kt] = (uint8_t)(bad != 0u);
  }
#else
  (void)bias; (void)n; (void)stride; (void)tiles; (void)rowLse; (void)tileBad;
#endif
}

// v3 Selector Stage 1B: Exact #886 per-(h, qt) bias-only mask + per-tile bLse (grid = heads * tiles, 256 thr).
__global__ void __launch_bounds__(256, 4) biasMaskK(
    const float* __restrict__ rowLse, const uint8_t* __restrict__ tileBad,
    int n, int tiles, float* __restrict__ bLse, uint32_t* __restrict__ mask886) {
#if LF_FL90
  const int blk = blockIdx.x, h = blk / tiles, qt = blk - h * tiles;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, qEnd = min(n, q0 + 64), qCnt = qEnd - q0;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);

  __shared__ float sRowLse[64][33];
  __shared__ float sLse[32];
  __shared__ uint32_t sMeta[3];  // [0]=badFlag, [1]=baseMask, [2]=rescueMask

  if (tid == 0) { sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u; }
  for (int idx = tid; idx < qCnt * tiles; idx += 256) {
    const int ql = idx / tiles, kt = idx - ql * tiles;
    sRowLse[ql][kt] = rowLse[((size_t)h * (size_t)n + (size_t)(q0 + ql)) * MAX_TILES + kt];
  }
  __syncthreads();

  if (tid < tiles) {
    const int kt = tid;
    const uint8_t bad = tileBad[(h * MAX_TILES + qt) * MAX_TILES + kt];
    if (bad) atomicOr(&sMeta[0], 1u);
    const int k0 = kt * 64, kCnt = min(64, n - k0);
    float mx = -1e30f;
    for (int ql = 0; ql < qCnt; ++ql) mx = fmaxf(mx, sRowLse[ql][kt]);
    float esum = 0.f;
    if (mx > -1e20f) {
      for (int ql = 0; ql < qCnt; ++ql) {
        const float rl = sRowLse[ql][kt];
        if (rl > -1e20f) esum += exp2f(rl - mx);
      }
    }
    const float tileLse = (mx > -1e20f && esum > 0.f) ? (mx + log2f(esum) - log2f((float)(qCnt * kCnt))) : -1e30f;
    sLse[kt] = tileLse;
    bLse[(h * MAX_TILES + qt) * MAX_TILES + kt] = tileLse;
  }
  __syncthreads();

  if (warp == 0) {
    const float v = (lane < tiles) ? sLse[lane] : -1e30f;
    float gMax = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gMax = fmaxf(gMax, __shfl_xor_sync(~0u, gMax, o));
    int rk = 0;
#pragma unroll
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, v, j);
      rk += (vj > v) || (vj == v && j < lane);
    }
    const float spTau = (float)LF_FL_SP_TAU_X10 * 0.1f;
    const bool keep = (lane < tiles) && ((v >= gMax - spTau) || (rk < LF_FL_SP_MIN_K));
    uint32_t m = __ballot_sync(~0u, keep);
    if constexpr ((LF_FL_SP_DIAG & 1) != 0) { m |= (1u << qt); }
    if constexpr ((LF_FL_SP_DIAG & 4) != 0) {
      if (qt > 0) m |= (1u << (qt - 1));
      if (qt + 1 < tiles) m |= (1u << (qt + 1));
    }
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (sMeta[0] != 0u || !(gMax > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  if (sMeta[1] != fullM) {
    const float pct = 0.01f * (float)LF_FL_SP_ROW_TILE_PCT;
    uint32_t myRescue = 0u;
    for (int ql = warp; ql < qCnt; ql += 8) {
      const float rl = (lane < tiles) ? sRowLse[ql][lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      float rowMax = rl;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rowMax = fmaxf(rowMax, __shfl_xor_sync(~0u, rowMax, o));
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      float zAll = w;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) zAll += __shfl_xor_sync(~0u, zAll, o);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM; break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= pct * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    mask886[h * MAX_TILES + qt] = m;
  }
#else
  (void)rowLse; (void)tileBad; (void)n; (void)tiles; (void)bLse; (void)mask886;
#endif
}

// v3 Selector Stage 2: Per-rg4 SeerAttention v3 (uncentered qBox x kBox + FP32 sKCenter W2 + bLse promotion + D/(D+R) fallback).
__global__ void __launch_bounds__(256, 4) seerRg4MaskK(
    int n, int tiles, int topK, uint32_t spDiag,
    const uint16_t* __restrict__ seerQ,
    const uint16_t* __restrict__ seerK,
    const float* __restrict__ bLse,
    const uint32_t* __restrict__ mask886,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(n, r0 + 4);
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);

  // Pre-transform {min, max} -> {mid, rad} ONCE during SMEM staging (uncentered) with round-up
  // radius inflation so [midH - radH, midH + radH] is a sound outer enclosure for every E4M3 pair.
  // Static SMEM = 33,280 B (cuobjdump SHARED: 34,816 B incl. 1 KiB Hopper driver SMEM + 512 B granule; 4 blocks/SM = 136 KiB << 227 KiB).
  __shared__ half2 sQMidRad[4][MAX_TILES][32];
  __shared__ half2 sKMidRad[4][32][MAX_TILES];
  __shared__ float sKCenter[4][32];
  static_assert(sizeof(sQMidRad) + sizeof(sKMidRad) + sizeof(sKCenter) == 33280u,
                "seerRg4MaskK static SMEM must stay at 33,280 B (34,816 B w/ driver SMEM) for 4 blocks/SM");

  const int totalTC = tiles * 128;
  bool badInput = false;

  for (int idx = tid; idx < totalTC; idx += 256) {
    const int t = idx >> 7, c = idx & 127;
    const int h = c >> 5, d = c & 31;
    float qMn = 1e30f, qMx = -1e30f, kMn = 1e30f, kMx = -1e30f;
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int row = r0 + dr;
      if (row < rEnd) {
        const size_t off = ((size_t)row * (size_t)tiles + (size_t)t) * 128u + (size_t)c;
        const uint16_t qb = seerQ[off];
        const uint16_t kb = seerK[off];
        // A NaN in E4M3 sorts to one end of its box. Check both ends before
        // fminf/fmaxf can lose it against a finite value from another row.
        badInput |= (qb & 0x007fu) == 0x007fu || (qb & 0x7f00u) == 0x7f00u ||
                    (kb & 0x007fu) == 0x007fu || (kb & 0x7f00u) == 0x7f00u;
        qMn = fminf(qMn, e4m3ToF((uint8_t)(qb & 0xffu)));
        qMx = fmaxf(qMx, e4m3ToF((uint8_t)(qb >> 8)));
        kMn = fminf(kMn, e4m3ToF((uint8_t)(kb & 0xffu)));
        kMx = fmaxf(kMx, e4m3ToF((uint8_t)(kb >> 8)));
      }
    }
    const float qMidF = 0.5f * (qMn + qMx), qRadF = 0.5f * (qMx - qMn);
    const half  qMidH = __float2half_rn(qMidF);
    const half  qRadH = __float2half_ru(qRadF + fabsf(qMidF - __half2float(qMidH)));
    const float kMidF = 0.5f * (kMn + kMx), kRadF = 0.5f * (kMx - kMn);
    const half  kMidH = __float2half_rn(kMidF);
    const half  kRadH = __float2half_ru(kRadF + fabsf(kMidF - __half2float(kMidH)));
    sQMidRad[h][t][d]     = __halves2half2(qMidH, qRadH);
    sKMidRad[h][d][t ^ d] = __halves2half2(kMidH, kRadH);
  }
  // One block owns these four rows. Vote at the barrier without adding shared storage.
  const bool denseGroup = __syncthreads_or(badInput) != 0;

  // Compute FP32 per-(rg4, h, d) key-midpoint mean sKCenter[h][d] without mutating sKMidRad:
  // aMid stays uncentered (preventing FP16 cancellation when keys cluster around a large mean),
  // while t2 = qRad * (kMid - sKCenter) applies softmax-invariant centering in FP32.
  if (tid < 128) {
    const int h = tid >> 5, d = tid & 31;
    float sumMid = 0.f;
    for (int t = 0; t < tiles; ++t) sumMid += __low2float(sKMidRad[h][d][t ^ d]);
    sKCenter[h][d] = (tiles > 0) ? (sumMid / (float)tiles) : 0.f;
  }
  __syncthreads();

  auto warpMax = [](float v) __attribute__((always_inline)) -> float {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
    return v;
  };
  auto warpSum = [](float v) __attribute__((always_inline)) -> float {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    return v;
  };

  const int h = warp >> 1, wSub = warp & 1;
  uint32_t* itemMask = spBuf + 16;
  const size_t maskBase = (size_t)(g * 4 + h) * 32u;
  const int last = ((n - 1) & 63) + 1;
  uint32_t pinMask = 0u;
  if (spDiag & 2u) {
    const int rt = g >> 4;
    if (rt < tiles) pinMask |= (1u << rt);
    if (spDiag & 8u) {
      if (rt > 0) pinMask |= (1u << (rt - 1));
      if (rt + 1 < tiles) pinMask |= (1u << (rt + 1));
    }
  }
  // Only LAST=16,32,48 force the final tile. Lengths ending in 49..63
  // use LAST=64, where the consumer can skip it like any other tile.
  if (last <= 48) pinMask |= (1u << (tiles - 1));
  pinMask &= fullM;

  for (int qt = wSub; qt < tiles; qt += 2) {
    float shM = -1e30f;
    float w2  = 0.f;
    float bl  = -1e30f;
    if (lane < tiles) {
      float aMid = 0.f, w2Sq = 0.f;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const float2 q = __half22float2(sQMidRad[h][qt][d]);
        const float2 k = __half22float2(sKMidRad[h][d][lane ^ d]);
        aMid = fmaf(q.x, k.x, aMid);
        const float t1 = q.x * k.y;
        const float t2 = q.y * (k.x - sKCenter[h][d]);
        const float t3 = q.y * k.y;
        w2Sq = fmaf(t1, t1, fmaf(t2, t2, fmaf(t3, t3, w2Sq)));
      }
      if constexpr (QK_LOGIT_CORR != 1.0f) {
        aMid *= QK_LOGIT_CORR;
        w2Sq *= (QK_LOGIT_CORR * QK_LOGIT_CORR);
      }
      bl  = bLse[(h * MAX_TILES + qt) * MAX_TILES + lane];
      shM = aMid;
      w2  = sqrtf(w2Sq);
    }
    const float scRank = (lane < tiles && bl > -1e20f) ? (bl + shM) : -1e30f;
    int rk = 0;
#pragma unroll
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, scRank, j);
      rk += (vj > scRank) || (vj == scRank && j < lane);
    }
    const uint32_t mTopK = __ballot_sync(~0u, (lane < tiles) && (rk < topK));
    uint32_t m = denseGroup ? fullM : ((mTopK | mask886[h * MAX_TILES + qt]) & fullM);

    if constexpr (LF_FL_SP_SEER_PROM_X100 > 0 || LF_FL_SP_SEER_DR_X100 > 0) {
      uint32_t mEff = (m | pinMask) & fullM;
      if (!denseGroup && mEff != fullM) {
        const bool live = (lane < tiles) && (bl > -1e20f);
        const float mxM = warpMax(scRank);
        if (!(mxM > -1e20f) || isnan(mxM)) {
          m = fullM;
        } else {
          const float wM = live ? exp2f(scRank - mxM) : 0.f;
          if constexpr (LF_FL_SP_SEER_PROM_X100 > 0) {
            // Per-tile promotion: rescue any dropped tile whose W2-boosted mass B[t]*2^{M[t]+a*W2[t]}
            // exceeds promRatio of the initially kept mass, moving it directly into bitmask m.
            const bool isK0 = live && (((mEff >> lane) & 1u) != 0u);
            const float zKeep0 = warpSum(isK0 ? wM : 0.f);
            constexpr float w2Alpha = 0.01f * (float)LF_FL_SP_SEER_W2_X100;
            constexpr float promRatio = 0.01f * (float)LF_FL_SP_SEER_PROM_X100;
            const float wU = live ? exp2f((scRank + w2Alpha * w2) - mxM) : 0.f;
            const bool doProm = live && !isK0 && ((zKeep0 <= 0.f) || isnan(wU) || (wU >= promRatio * zKeep0));
            const uint32_t mProm = __ballot_sync(~0u, doProm);
            m = (m | mProm) & fullM;
            mEff = (m | pinMask) & fullM;
          }
          if constexpr (LF_FL_SP_SEER_DR_X100 > 0) {
            if (mEff != fullM) {
              // Cumulative omitted-mass D/(D+R) dense fallback on remaining dropped tiles.
              const bool isK = live && (((mEff >> lane) & 1u) != 0u);
              const bool isD = live && !isK;
              const float D = warpSum(isD ? wM : 0.f);
              const float R = warpSum(isK ? wM : 0.f);
              if (!(R > 0.f) || isnan(D) || isnan(R) || (100.f * D > (float)LF_FL_SP_SEER_DR_X100 * (D + R))) {
                m = fullM;
              }
            }
          }
        }
      }
    }

    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (lane == 0) itemMask[maskBase + (size_t)qt] = m;
  }

  if (blockIdx.x == 0 && tid == 0) {
    spBuf[0] = 2u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
    // Zero remaining header words (buf[4]=headDenseMask/dyn, buf[5]=dyn) on every graph replay & chunk.
#pragma unroll
    for (int z = 4; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)n; (void)tiles; (void)topK; (void)spDiag; (void)seerQ; (void)seerK; (void)bLse; (void)mask886; (void)spBuf;
#endif
}

#else

// v2 Selector Stage 1A: 1-pass coalesced half2 bias tile stats (grid = tiles x tiles x heads, 0 memsets, 0 atomics).
template <bool BIAS_T>
__global__ void __launch_bounds__(128, 4) biasTileK(
    const half* __restrict__ bias, int n, int stride, int tiles,
    float* __restrict__ rowLse, float* __restrict__ bMax, uint8_t* __restrict__ tileBad) {
#if LF_FL90
  const int kt = blockIdx.x, qt = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, qEnd = min(n, q0 + 64), qCnt = qEnd - q0;
  const int k0 = kt * 64, kEnd = min(n, k0 + 64), kCnt = kEnd - k0;

  float warpMx = -1e30f;
  uint32_t warpBad = 0u;

  if constexpr (!BIAS_T) {
    const bool fullK = (kCnt == 64);
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      const half* rp = bias + ((size_t)h * (size_t)n + (size_t)qi) * (size_t)stride + k0;
      float v0 = -1e30f, v1 = -1e30f;
      int f0 = 0, f1 = 0;
      const int kl0 = lane * 2, kl1 = kl0 + 1;
      if (fullK && (((uintptr_t)rp & 3u) == 0u)) {
        const float2 fv = __half22float2(*reinterpret_cast<const half2*>(rp + kl0));
        if (isnan(fv.x) || (isinf(fv.x) && fv.x > 0.f)) warpBad = 1u;
        else if (!isinf(fv.x)) { v0 = fv.x; f0 = 1; }
        if (isnan(fv.y) || (isinf(fv.y) && fv.y > 0.f)) warpBad = 1u;
        else if (!isinf(fv.y)) { v1 = fv.y; f1 = 1; }
      } else {
        if (kl0 < kCnt) {
          const float x = __half2float(rp[kl0]);
          if (isnan(x) || (isinf(x) && x > 0.f)) warpBad = 1u;
          else if (!isinf(x)) { v0 = x; f0 = 1; }
        }
        if (kl1 < kCnt) {
          const float y = __half2float(rp[kl1]);
          if (isnan(y) || (isinf(y) && y > 0.f)) warpBad = 1u;
          else if (!isinf(y)) { v1 = y; f1 = 1; }
        }
      }
      float rmx = fmaxf(v0, v1);
      int hasFin = f0 | f1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      hasFin = __any_sync(~0u, hasFin);
      float esum = 0.f;
      if (hasFin) {
        if (f0) esum += exp2f(v0 - rmx);
        if (f1) esum += exp2f(v1 - rmx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
      }
      if (lane == 0) {
        if (hasFin) warpMx = fmaxf(warpMx, rmx);
        rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + kt] =
            (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
      }
    }
  } else {
    __shared__ half sB[64][66];
    const bool fullQ = (qCnt == 64);
    for (int kl = warp; kl < kCnt; kl += 4) {
      const int kj = k0 + kl;
      const half* rp = bias + ((size_t)h * (size_t)n + (size_t)kj) * (size_t)stride + q0;
      const int ql0 = lane * 2;
      if (fullQ && (((uintptr_t)rp & 3u) == 0u)) {
        *reinterpret_cast<half2*>(&sB[kl][ql0]) = *reinterpret_cast<const half2*>(rp + ql0);
      } else {
        if (ql0 < qCnt) sB[kl][ql0] = rp[ql0];
        if (ql0 + 1 < qCnt) sB[kl][ql0 + 1] = rp[ql0 + 1];
      }
    }
    __syncthreads();
    for (int ql = warp; ql < qCnt; ql += 4) {
      const int qi = q0 + ql;
      float v0 = -1e30f, v1 = -1e30f;
      int f0 = 0, f1 = 0;
      if (lane < kCnt) {
        const float x = __half2float(sB[lane][ql]);
        if (isnan(x) || (isinf(x) && x > 0.f)) warpBad = 1u;
        else if (!isinf(x)) { v0 = x; f0 = 1; }
      }
      if (lane + 32 < kCnt) {
        const float y = __half2float(sB[lane + 32][ql]);
        if (isnan(y) || (isinf(y) && y > 0.f)) warpBad = 1u;
        else if (!isinf(y)) { v1 = y; f1 = 1; }
      }
      float rmx = fmaxf(v0, v1);
      int hasFin = f0 | f1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, o));
      hasFin = __any_sync(~0u, hasFin);
      float esum = 0.f;
      if (hasFin) {
        if (f0) esum += exp2f(v0 - rmx);
        if (f1) esum += exp2f(v1 - rmx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) esum += __shfl_xor_sync(~0u, esum, o);
      }
      if (lane == 0) {
        if (hasFin) warpMx = fmaxf(warpMx, rmx);
        rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + kt] =
            (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
      }
    }
  }

  __shared__ float sMx[4];
  __shared__ uint32_t sBad[4];
  const uint32_t wBad = __any_sync(~0u, warpBad) ? 1u : 0u;
  if (lane == 0) { sMx[warp] = warpMx; sBad[warp] = wBad; }
  __syncthreads();
  if (tid == 0) {
    const float mx = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
    const uint8_t bd = (uint8_t)((sBad[0] | sBad[1] | sBad[2] | sBad[3]) ? 1u : 0u);
    const int idx = (h * MAX_TILES + qt) * MAX_TILES + kt;
    bMax[idx] = mx;
    tileBad[idx] = bd;
  }
#else
  (void)bias; (void)n; (void)stride; (void)tiles; (void)rowLse; (void)bMax; (void)tileBad;
#endif
}

#ifndef LF_FL_SEER_BIAS_MASK_GRID_2D
#define LF_FL_SEER_BIAS_MASK_GRID_2D 0
#endif

// v2 Selector Stage 1B: Exact #886 tile LSE + 20% per-row rescue from L2-resident rowLse (0 diffs vs #886).
__global__ void __launch_bounds__(256, 4) biasMaskK(
    const float* __restrict__ rowLse, const uint8_t* __restrict__ tileBad,
    int n, int tiles, uint32_t* __restrict__ mask886) {
#if LF_FL90
#if LF_FL_SEER_BIAS_MASK_GRID_2D
  const int h = (int)blockIdx.y;
  const int qt = (int)blockIdx.x;
#else
  const int h = (int)blockIdx.x / tiles;
  const int qt = (int)blockIdx.x - h * tiles;
#endif
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, qEnd = min(n, q0 + 64), qCnt = qEnd - q0;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);

  __shared__ float sRowLse[64][33];
  __shared__ float sLse[MAX_TILES];
  __shared__ uint32_t sMeta[3];

  for (int ql = warp; ql < qCnt; ql += 8) {
    const int qi = q0 + ql;
    sRowLse[ql][lane] = (lane < tiles) ? rowLse[((size_t)h * (size_t)n + (size_t)qi) * MAX_TILES + lane] : -1e30f;
  }
  if (tid == 0) { sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u; }
  __syncthreads();

  if (warp == 0) {
    const uint32_t b = (lane < tiles) ? (uint32_t)tileBad[(h * MAX_TILES + qt) * MAX_TILES + lane] : 0u;
    if (__any_sync(~0u, b != 0u) && lane == 0) sMeta[0] = 1u;
  }

  for (int kt = warp; kt < tiles; kt += 8) {
    float mxR = -1e30f;
    for (int ql = lane; ql < qCnt; ql += 32) mxR = fmaxf(mxR, sRowLse[ql][kt]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mxR = fmaxf(mxR, __shfl_xor_sync(~0u, mxR, o));
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int ql = lane; ql < qCnt; ql += 32) {
        const float v = sRowLse[ql][kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) sumR += __shfl_xor_sync(~0u, sumR, o);
    }
    if (lane == 0) {
      const float den = (float)(qCnt > 0 ? (qCnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / den + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();

  if (warp == 0) {
    const float myLse = (lane < tiles) ? sLse[lane] : -1e30f;
    float gMax = myLse;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gMax = fmaxf(gMax, __shfl_xor_sync(~0u, gMax, o));
    const float rel = (lane < tiles && myLse > -1e20f && gMax > -1e20f) ? (myLse - gMax) : -1e30f;
#if LF_FL_SEER_BIAS_SKIP_RANK
    const float tau = -0.1f * (float)LF_FL_SP_TAU_X10;
    // The LSE above emits a finite score or the finite masked sentinel.
    // Above that sentinel, a threshold keeping K keys includes the first K by rank.
    uint32_t m = __ballot_sync(~0u, lane < tiles && rel >= tau);
    if (!(tau > -1e30f) || __popc(m) < LF_FL_SP_MIN_K) {
#endif
      int rk = 0;
#pragma unroll
      for (int j = 0; j < tiles; ++j) {
        const float vj = __shfl_sync(~0u, myLse, j);
        rk += (vj > myLse) || (vj == myLse && j < lane);
      }
#if LF_FL_SEER_BIAS_SKIP_RANK
      m |= __ballot_sync(~0u, lane < tiles && rk < LF_FL_SP_MIN_K);
    }
#else
    const float tau = -0.1f * (float)LF_FL_SP_TAU_X10;
    const bool keep = (lane < tiles) && ((rel >= tau) || (rk < LF_FL_SP_MIN_K));
    uint32_t m = __ballot_sync(~0u, keep);
#endif
    if constexpr ((LF_FL_SP_DIAG & 1) != 0) m |= (1u << qt);
    if constexpr ((LF_FL_SP_DIAG & 4) != 0) {
      if (qt > 0) m |= (1u << (qt - 1));
      if (qt + 1 < tiles) m |= (1u << (qt + 1));
    }
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (sMeta[0] != 0u || !(gMax > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  if (sMeta[1] != fullM) {
    const float pct = 0.01f * (float)LF_FL_SP_ROW_TILE_PCT;
    uint32_t myRescue = 0u;
    for (int ql = warp; ql < qCnt; ql += 8) {
      const float rl = (lane < tiles) ? sRowLse[ql][lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      float rowMax = rl;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rowMax = fmaxf(rowMax, __shfl_xor_sync(~0u, rowMax, o));
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      float zAll = w;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) zAll += __shfl_xor_sync(~0u, zAll, o);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM; break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= pct * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    mask886[h * MAX_TILES + qt] = m;
  }
#else
  (void)rowLse; (void)tileBad; (void)n; (void)tiles; (void)mask886;
#endif
}

// A/B the box selector's full-bias and invalid-metadata bypass.
#ifndef LF_FL_SEER_FULL_MASK_SHORTCUT
#define LF_FL_SEER_FULL_MASK_SHORTCUT 0
#endif

// Bypass CTA metadata staging when the bias alone retains every key tile.
#ifndef LF_FL_SEER_CTA_FULL_PRETEST
#define LF_FL_SEER_CTA_FULL_PRETEST 0
#endif

// Mode 2 only. 1 uses the v3 XOR layout for FP32 (suggested by KITE).
// 2 stores the two E4M3 endpoints in a single word with a 33-word row.
#ifndef LF_FL_SEER_BOX_LAYOUT
#define LF_FL_SEER_BOX_LAYOUT 0
#endif
#if LF_FL_SEER_BOX_LAYOUT < 0 || LF_FL_SEER_BOX_LAYOUT > 2
#error "LF_FL_SEER_BOX_LAYOUT must be 0, 1 or 2"
#endif

__device__ __forceinline__ void writeRg4Mode2Header(uint32_t* spBuf, uint32_t spDiag, int tiles) {
  spBuf[0] = 2u;
  spBuf[1] = spDiag;
  spBuf[2] = (uint32_t)tiles;
  spBuf[3] = 4u;
  // Zero remaining header words (buf[4]=headDenseMask/dyn, buf[5]=dyn) on every graph replay & chunk.
#pragma unroll
  for (int z = 4; z < 16; ++z) spBuf[z] = 0u;
}

// v2 Selector Stage 2: Per-rg4 SeerAttention Top-K U #886 mask writer (buf[0]==2, 1,048,640 B spBufDev).
__global__ void __launch_bounds__(256, 3) seerRg4MaskK(
    int n, int tiles, int topK, uint32_t spDiag,
    const half* __restrict__ seerQ,
    const uint16_t* __restrict__ seerK,
    const float* __restrict__ bMax,
    const uint32_t* __restrict__ mask886,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  const int g = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(n, r0 + 4), rCnt = max(1, rEnd - r0);
  const float invR = 1.f / (float)rCnt;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);

#if LF_FL_SEER_CTA_FULL_PRETEST
  static_assert(MAX_TILES == 32, "mode-2 query masks have a 32-word head stride");
  const bool liveQuery = tid < 4 * MAX_TILES && (tid % MAX_TILES) < tiles;
  if (__syncthreads_and(!liveQuery || (mask886[tid] & fullM) == fullM)) {
    if (liveQuery) spBuf[16u + (size_t)g * (4 * MAX_TILES) + (size_t)tid] = fullM;
    if (g == 0 && tid == 0) writeRg4Mode2Header(spBuf, spDiag, tiles);
    return;
  }
#endif

  // Producers vary d at fixed t. Consumers vary t at fixed d.
  // Both XOR and a stride of 33 map each warp to distinct banks in both directions.
  static_assert(MAX_TILES == 32, "mode-2 box indexing assumes 32 tiles");
  __shared__ float sQMean[4][MAX_TILES][32];
#if LF_FL_SEER_BOX_LAYOUT == 2
  __shared__ half2 sKBox[4][32][MAX_TILES + 1];
  static_assert(sizeof(sQMean) + sizeof(sKBox) == 33280u, "unexpected mode-2 packed box size");
#else
  __shared__ float sKMin[4][32][MAX_TILES];
  __shared__ float sKMax[4][32][MAX_TILES];
  static_assert(sizeof(sQMean) + sizeof(sKMin) + sizeof(sKMax) == 49152u,
                "seerRg4MaskK static SMEM must stay within the 48 KiB default cap");
#endif

  const int totalTC = tiles * 128;
  bool badInput = false;

  for (int idx = tid; idx < totalTC; idx += 256) {
    const int t = idx >> 7, c = idx & 127;
    const int h = c >> 5, d = c & 31;
    float qSum = 0.f, kMn = 1e30f, kMx = -1e30f;
#pragma unroll
    for (int dr = 0; dr < 4; ++dr) {
      const int row = r0 + dr;
      if (row < rEnd) {
        const size_t off = ((size_t)row * (size_t)tiles + (size_t)t) * 128u + (size_t)c;
        const half q = seerQ[off];
        qSum += __half2float(q);
        const uint16_t kb = seerK[off];
        // A NaN in E4M3 sorts to one end of its box. Check both ends before
        // fminf/fmaxf can lose it against a finite value from another row.
        badInput |= (__half_as_ushort(q) & 0x7c00u) == 0x7c00u ||
                    (kb & 0x007fu) == 0x007fu || (kb & 0x7f00u) == 0x7f00u;
        kMn = fminf(kMn, e4m3ToF((uint8_t)(kb & 0xffu)));
        kMx = fmaxf(kMx, e4m3ToF((uint8_t)(kb >> 8)));
      }
    }
    sQMean[h][t][d] = qSum * invR;
#if LF_FL_SEER_BOX_LAYOUT == 2
    // For valid input min/max select finite E4M3 values, all exactly representable
    // in FP16. Keep the query mean and all arithmetic in FP32. Bad rows vote below.
    sKBox[h][d][t] = __floats2half2_rn(kMn, kMx);
#else
    const int col = LF_FL_SEER_BOX_LAYOUT == 1 ? (t ^ d) : t;
    sKMin[h][d][col] = kMn;
    sKMax[h][d][col] = kMx;
#endif
  }
  // One block owns these four rows. Vote at the existing barrier without adding shared storage.
  const bool denseGroup = __syncthreads_or(badInput) != 0;

  const int h = warp >> 1, wSub = warp & 1;
  uint32_t* itemMask = spBuf + 16;
  const size_t maskBase = (size_t)(g * 4 + h) * 32u;

  for (int qt = wSub; qt < tiles; qt += 2) {
#if LF_FL_SEER_FULL_MASK_SHORTCUT
    // The union cannot prune a tile when this group's fallback or the bias mask is dense.
    uint32_t m = denseGroup ? fullM : (mask886[h * MAX_TILES + qt] & fullM);
    if (m == fullM) {
      if (lane == 0) itemMask[maskBase + (size_t)qt] = m;
      continue;
    }
#endif
    float uSeer = -1e30f;
    float mSeer = -1e30f;
    if (lane < tiles) {
      float accHi = 0.f, accLo = 0.f;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const float qv = sQMean[h][qt][d];
#if LF_FL_SEER_BOX_LAYOUT == 2
        const float2 box = __half22float2(sKBox[h][d][lane]);
        const float p0 = qv * box.x;
        const float p1 = qv * box.y;
#else
        const int col = LF_FL_SEER_BOX_LAYOUT == 1 ? (lane ^ d) : lane;
        const float p0 = qv * sKMin[h][d][col];
        const float p1 = qv * sKMax[h][d][col];
#endif
        accHi += fmaxf(p0, p1);
        accLo += fminf(p0, p1);
      }
      if constexpr (QK_LOGIT_CORR != 1.0f) {
        accHi *= QK_LOGIT_CORR;
        accLo *= QK_LOGIT_CORR;
      }
      const float bm = bMax[(h * MAX_TILES + qt) * MAX_TILES + lane];
      uSeer = accHi + bm;
      mSeer = 0.5f * (accHi + accLo) + bm;
    }
    int rk = 0;
#pragma unroll
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, uSeer, j);
      rk += (vj > uSeer) || (vj == uSeer && j < lane);
    }
#if LF_FL_SEER_FULL_MASK_SHORTCUT
    m |= __ballot_sync(~0u, (lane < tiles) && (rk < topK));
#else
    const uint32_t mTopK = __ballot_sync(~0u, (lane < tiles) && (rk < topK));
    uint32_t m = denseGroup ? fullM : ((mTopK | mask886[h * MAX_TILES + qt]) & fullM);
#endif
    if constexpr (LF_FL_SP_SEER_FB_TAU > 0) {
      // Per-rg4 uncertain-row dense fallback (zero consumer changes):
      // Compare best kept tile's midpoint mSeer against best unkept tile's upper bound uSeer.
      // Exclude consumer-pinned diagonal and partial tail tiles from the unkept set.
      uint32_t mEff = m;
      if (spDiag & 2u) {
        const int rt = g >> 4;
        if (rt < tiles) mEff |= (1u << rt);
        if (spDiag & 8u) {
          if (rt > 0) mEff |= (1u << (rt - 1));
          if (rt + 1 < tiles) mEff |= (1u << (rt + 1));
        }
      }
      // Only LAST=16,32,48 force the final tile. Lengths ending in 49..63
      // use LAST=64, where the consumer can skip it like any other tile.
      const int last = ((n - 1) & 63) + 1;
      if (last <= 48) mEff |= (1u << (tiles - 1));
      mEff &= fullM;
      if (mEff != fullM) {
        const bool live = (lane < tiles);
        const bool isKeep = live && (((mEff >> lane) & 1u) != 0u);
        const bool isDrop = live && !isKeep;
        float sKeepM = isKeep ? mSeer : -1e30f;
        float sDropU = isDrop ? uSeer : -1e30f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          sKeepM = fmaxf(sKeepM, __shfl_xor_sync(~0u, sKeepM, o));
          sDropU = fmaxf(sDropU, __shfl_xor_sync(~0u, sDropU, o));
        }
        if (!(sKeepM > -1e20f) || isnan(sKeepM) || isnan(sDropU) ||
            (sDropU - sKeepM > (float)LF_FL_SP_SEER_FB_TAU)) {
          m = fullM;
        }
      }
    }
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (lane == 0) itemMask[maskBase + (size_t)qt] = m;
  }

  if (g == 0 && tid == 0) writeRg4Mode2Header(spBuf, spDiag, tiles);
#else
  (void)n; (void)tiles; (void)topK; (void)spDiag; (void)seerQ; (void)seerK; (void)bMax; (void)mask886; (void)spBuf;
#endif
}
#endif

#if LF_FL_SEER_MEAN64
#if LF_FL_SEER_VARISO
template <bool BIAS_T, bool BLEND = false>
#else
template <bool BIAS_T>
#endif
__global__ void __launch_bounds__(128, 4) biasMaxTile16K(
    const half* __restrict__ bias, int n, int stride,
    float* __restrict__ bMax) {
#if LF_FL90 || (defined(__CUDA_ARCH__) && ((LF_FL8_SP_SEER_SM100 && __CUDA_ARCH__ == 1000) || \
    (LF_FL8_SP_SEER_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210))))
  const int qt = blockIdx.x, kt = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, k0 = kt * 64;
  const int qCnt = min(64, n - q0), kCnt = min(64, n - k0);
  const size_t hOff = (size_t)h * (size_t)n * (size_t)stride;
  float mx = -1e30f;
#if LF_FL_SEER_VARISO && LF_SEER_BMAX_VEC
  const bool fastVec = (qCnt == 64 && kCnt == 64 && (stride & 7) == 0 && ((reinterpret_cast<uintptr_t>(bias) & 15) == 0));
  uint4 v4[4];
  if constexpr (BLEND) {
    if (fastVec) {
    const int sub = lane >> 3, c8 = (lane & 7) * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = warp * 16 + i * 4 + sub;
      const size_t off = BIAS_T ? (size_t)(k0 + r) * (size_t)stride + (size_t)(q0 + c8)
                                : (size_t)(q0 + r) * (size_t)stride + (size_t)(k0 + c8);
      v4[i] = __ldg(reinterpret_cast<const uint4*>(bias + hOff + off));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half* hv = reinterpret_cast<const half*>(&v4[i]);
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float v = __half2float(hv[e]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    }
  } else {
    if constexpr (BIAS_T) {
      for (int kl = warp; kl < kCnt; kl += 4) {
        const half* row = bias + hOff + (size_t)(k0 + kl) * (size_t)stride + (size_t)q0;
        if (lane < qCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
        if (lane + 32 < qCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      }
    } else {
      for (int ql = warp; ql < qCnt; ql += 4) {
        const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
        if (lane < kCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
        if (lane + 32 < kCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      }
    }
  }
  } else {
  // Full 64x64 tile, 16-byte aligned rows: 8 lanes per row, 4 rows per warp pass,
  // 4 passes, all 16-byte loads issued before any reduction. max is order-free: same bits.
  if (qCnt == 64 && kCnt == 64 && (stride & 7) == 0 && ((reinterpret_cast<uintptr_t>(bias) & 15) == 0)) {
    const int sub = lane >> 3, c8 = (lane & 7) * 8;
    uint4 v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = warp * 16 + i * 4 + sub;
      const size_t off = BIAS_T ? (size_t)(k0 + r) * (size_t)stride + (size_t)(q0 + c8)
                                : (size_t)(q0 + r) * (size_t)stride + (size_t)(k0 + c8);
      v4[i] = __ldg(reinterpret_cast<const uint4*>(bias + hOff + off));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half* hv = reinterpret_cast<const half*>(&v4[i]);
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float v = __half2float(hv[e]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    }
  } else {
    if constexpr (BIAS_T) {
      for (int kl = warp; kl < kCnt; kl += 4) {
        const half* row = bias + hOff + (size_t)(k0 + kl) * (size_t)stride + (size_t)q0;
        if (lane < qCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
        if (lane + 32 < qCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      }
    } else {
      for (int ql = warp; ql < qCnt; ql += 4) {
        const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
        if (lane < kCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
        if (lane + 32 < kCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      }
    }
  }  }
#elif LF_SEER_BMAX_VEC
  // Full 64x64 tile, 16-byte aligned rows: 8 lanes per row, 4 rows per warp pass,
  // 4 passes, all 16-byte loads issued before any reduction. max is order-free: same bits.
  if (qCnt == 64 && kCnt == 64 && (stride & 7) == 0 && ((reinterpret_cast<uintptr_t>(bias) & 15) == 0)) {
    const int sub = lane >> 3, c8 = (lane & 7) * 8;
    uint4 v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = warp * 16 + i * 4 + sub;
      const size_t off = BIAS_T ? (size_t)(k0 + r) * (size_t)stride + (size_t)(q0 + c8)
                                : (size_t)(q0 + r) * (size_t)stride + (size_t)(k0 + c8);
      v4[i] = __ldg(reinterpret_cast<const uint4*>(bias + hOff + off));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const half* hv = reinterpret_cast<const half*>(&v4[i]);
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float v = __half2float(hv[e]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    }
  } else {
    if constexpr (BIAS_T) {
      for (int kl = warp; kl < kCnt; kl += 4) {
        const half* row = bias + hOff + (size_t)(k0 + kl) * (size_t)stride + (size_t)q0;
        if (lane < qCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
        if (lane + 32 < qCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      }
    } else {
      for (int ql = warp; ql < qCnt; ql += 4) {
        const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
        if (lane < kCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
        if (lane + 32 < kCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      }
    }
  }
#else
  if constexpr (BIAS_T) {
    for (int kl = warp; kl < kCnt; kl += 4) {
      const half* row = bias + hOff + (size_t)(k0 + kl) * (size_t)stride + (size_t)q0;
      if (lane < qCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      if (lane + 32 < qCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    }
  } else {
    for (int ql = warp; ql < qCnt; ql += 4) {
      const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
      if (lane < kCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
      if (lane + 32 < kCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    }
  }
#endif
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o)); }
  __shared__ float sMx[4];
  if (lane == 0) { sMx[warp] = mx; }
  __syncthreads();
#if LF_FL_SEER_VARISO
  if constexpr (BLEND) {
  const float mAll = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
  if (mAll >= 1e29f || !(mAll > -1e20f)) {
    if (tid == 0) { bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt] = mAll; }
  } else {
    float esum = 0.f;
#if LF_SEER_BMAX_VEC
    if (fastVec) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const half* hv = reinterpret_cast<const half*>(&v4[i]);
#pragma unroll
        for (int e = 0; e < 8; ++e) { esum += exp2f(__half2float(hv[e]) - mAll); }
      }
    } else
#endif
    {
      if constexpr (BIAS_T) {
        for (int kl = warp; kl < kCnt; kl += 4) {
          const half* row = bias + hOff + (size_t)(k0 + kl) * (size_t)stride + (size_t)q0;
          if (lane < qCnt) { esum += exp2f(__half2float(row[lane]) - mAll); }
          if (lane + 32 < qCnt) { esum += exp2f(__half2float(row[lane + 32]) - mAll); }
        }
      } else {
        for (int ql = warp; ql < qCnt; ql += 4) {
          const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
          if (lane < kCnt) { esum += exp2f(__half2float(row[lane]) - mAll); }
          if (lane + 32 < kCnt) { esum += exp2f(__half2float(row[lane + 32]) - mAll); }
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { esum += __shfl_xor_sync(~0u, esum, o); }
    __syncthreads();
    if (lane == 0) { sMx[warp] = esum; }
    __syncthreads();
    if (tid == 0) {
      const float tot = sMx[0] + sMx[1] + sMx[2] + sMx[3];
      const float bLse = (tot > 0.f && isfinite(tot)) ? (mAll + log2f(tot) - log2f((float)max(qCnt, 1))) : mAll;
      const float bMaxVol = mAll + log2f((float)max(kCnt, 1));
      bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt] = 0.5f * (bLse + bMaxVol);
    }
  }
  } else {
    if (tid == 0) {
      const float mAll = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
      bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt] = mAll;
    }
  }
#else
  if (tid == 0) {
    const float mAll = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
    bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt] = mAll;
  }
#endif
#else
  (void)bias; (void)n; (void)stride; (void)bMax;
#endif
}

void launchBiasMaxTile16TU(const half* bias, int n, int stride, int tiles, int heads,
                           float* bMax, cudaStream_t stream) {
  biasMaxTile16K<false><<<dim3((unsigned)tiles, (unsigned)tiles, (unsigned)heads), 128, 0, stream>>>(
      bias, n, stride, bMax);
}
bool biasMaxTile16ReadyTU() {
  cudaFuncAttributes aBias{};
  if (cudaFuncGetAttributes(&aBias, biasMaxTile16K<false>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return (aBias.ptxVersion >= 90 || aBias.binaryVersion >= 90);
}


__global__ void __launch_bounds__(256, 3) seerRg4MeanMaskK(
    int n, int tiles, int topK, uint32_t spDiag, uint64_t chainFloor,
    const half* __restrict__ seerQ,
    const half* __restrict__ seerK,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf
#if LF_FL_SEER_VARISO
    , const float* __restrict__ qSqMean
    , const float* __restrict__ kSqMean
#endif
) {
#if LF_FL90 || (defined(__CUDA_ARCH__) && ((LF_FL8_SP_SEER_SM100 && __CUDA_ARCH__ == 1000) || \
    (LF_FL8_SP_SEER_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210))))
  const int g = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(n, r0 + 4), rCnt = max(1, rEnd - r0);
  const float invR = 1.f / (float)rCnt;
#if LF_SEER_SEL_FAST
  __shared__ __align__(4) half sQ[MAX_TILES16][128];
  __shared__ __align__(4) half sK[MAX_TILES16][130];
#else
  __shared__ half sQ[MAX_TILES16][128];
  __shared__ half sK[MAX_TILES16][130];
#endif
  bool badInput = false;
#if LF_SEER_SEL_VEC
  // (GENIE: 16-byte loads, all four rows in flight; the same float sums in the same row order, so the same means and masks)
  const int totalV = tiles * 16;
  for (int idx = tid; idx < totalV; idx += 256) {
    const int t = idx >> 4, c8 = (idx & 15) * 8;
    uint4 qv4[4], kv4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (r0 + i < rEnd) {
        const size_t off = ((size_t)(r0 + i) * (size_t)tiles + (size_t)t) * 128u + (size_t)c8;
        qv4[i] = __ldg(reinterpret_cast<const uint4*>(seerQ + off));
        kv4[i] = __ldg(reinterpret_cast<const uint4*>(seerK + off));
      }
    }
    float sq[8], sk[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { sq[e] = 0.f; sk[e] = 0.f; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (r0 + i < rEnd) {
        const half* qh = reinterpret_cast<const half*>(&qv4[i]);
        const half* kh = reinterpret_cast<const half*>(&kv4[i]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float qv = __half2float(qh[e]);
          const float kv = __half2float(kh[e]);
          if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
          sq[e] += qv; sk[e] += kv;
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      sQ[t][c8 + e] = __float2half_rn(sq[e] * invR);
      sK[t][c8 + e] = __float2half_rn(sk[e] * invR);
    }
  }
#else
  const int total = tiles * 128;
  for (int idx = tid; idx < total; idx += 256) {
    const int t = idx >> 7, c = idx & 127;
    float sq = 0.f, sk = 0.f;
    for (int r = r0; r < rEnd; ++r) {
      const size_t off = ((size_t)r * (size_t)tiles + (size_t)t) * 128u + (size_t)c;
      const float qv = __half2float(seerQ[off]);
      const float kv = __half2float(seerK[off]);
      if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
      sq += qv; sk += kv;
    }
    sQ[t][c] = __float2half_rn(sq * invR);
    sK[t][c] = __float2half_rn(sk * invR);
  }
#endif
#if LF_FL_SEER_VARISO
  __shared__ float sQSq[4][MAX_TILES16];
  __shared__ float sKSq[4][MAX_TILES16];
  __shared__ float sQN2[4][MAX_TILES16];
  __shared__ float sKN2[4][MAX_TILES16];
  __syncthreads();
  if (tid < tiles * 4) {
    const int t = tid >> 2, hh = tid & 3;
    float aQS = 0.f, aKS = 0.f;
    for (int r = r0; r < rEnd; ++r) {
      const size_t sOff = ((size_t)r * (size_t)tiles + (size_t)t) * 4u + (size_t)hh;
      const float qs = __ldg(qSqMean + sOff);
      const float ks = __ldg(kSqMean + sOff);
      if (!isfinite(qs) || !isfinite(ks)) { badInput = true; }
      aQS += qs; aKS += ks;
    }
    sQSq[hh][t] = aQS * invR;
    sKSq[hh][t] = aKS * invR;
    float qn = 0.f, kn = 0.f;
    const half* qP = &sQ[t][hh * 32];
    const half* kP = &sK[t][hh * 32];
#pragma unroll
    for (int d = 0; d < 32; ++d) {
      const float qv = __half2float(qP[d]), kv = __half2float(kP[d]);
      qn = fmaf(qv, qv, qn); kn = fmaf(kv, kv, kn);
    }
    sQN2[hh][t] = qn;
    sKN2[hh][t] = kn;
  }
#endif
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  const int h = warp >> 1, wSub = warp & 1;
  uint64_t* itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);
  const size_t maskBase = (size_t)(g * 4 + h) * (size_t)MAX_TILES16;
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kWant = min(max(topK, 3), tiles);
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) return -1e30f;
    const half* qP = &sQ[qt][h * 32];
    const half* kP = &sK[kt][h * 32];
    float dot = 0.f;
#if LF_SEER_SEL_FAST
    const __half2* q2 = reinterpret_cast<const __half2*>(qP);
    const __half2* k2 = reinterpret_cast<const __half2*>(kP);
#pragma unroll
    for (int d2 = 0; d2 < 16; ++d2) {
      const float2 qf = __half22float2(q2[d2]), kf = __half22float2(k2[d2]);
      dot = fmaf(qf.x, kf.x, dot);
      dot = fmaf(qf.y, kf.y, dot);
    }
#else
#pragma unroll
    for (int d = 0; d < 32; ++d) {
      dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    }
#endif
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
#if LF_FL_SEER_VARISO
    const float vIso = fmaxf(0.f, sQSq[h][qt] * sKSq[h][kt] - sQN2[h][qt] * sKN2[h][kt]) * (0.34657359028f / 32.f);
    return (isfinite(dot) && isfinite(bm) && isfinite(vIso)) ? (dot + bm + vIso) : 1e30f;
#else
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
#endif
  };
  for (int qt = wSub; qt < tiles; qt += 2) {
    uint64_t m = 0ull;
    if (denseGroup || kWant >= tiles) {
      m = fullM;
#if LF_SEER_SEL_FAST && !LF_FL_SEER_MEAN_REDUX
    } else if (tiles <= 32) {
      // Break ties by ascending index as in the greedy loop below. A bad score keeps the tile dense.
      const float v = scoreTile(qt, lane);
      if (__any_sync(0xffffffffu, v >= 1e29f)) {
        m = fullM;
      } else {
        int rank = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          const float o = __shfl_sync(0xffffffffu, v, j);
          rank += (o > v || (o == v && j < lane)) ? 1 : 0;
        }
        m = (uint64_t)__ballot_sync(0xffffffffu, rank < kWant && v > -1e29f);
        if (spDiag & 1u) {
          m |= (1ull << qt);
          if (spDiag & 4u) {
            if (qt > 0) m |= (1ull << (qt - 1));
            if (qt + 1 < tiles) m |= (1ull << (qt + 1));
          }
        }
        m = (m | chainFloor) & fullM;
        if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
      }
#endif
    } else {
#if LF_FL_SEER_MEAN_REDUX
      const int inactive = meanScoreKey(-1e30f);
      int rem0 = meanScoreKey(scoreTile(qt, lane));
      int rem1 = meanScoreKey(scoreTile(qt, lane + 32));
      for (int sel = 0; sel < kWant; ++sel) {
        const int best = __reduce_max_sync(~0u, max(rem0, rem1));
        // The thresholds match the floating-point control below.
        if (best >= meanScoreKey(1e29f)) { m = fullM; break; }
        if (best <= meanScoreKey(-1e29f)) break;
        // Reduce the index separately to keep the lower-index tie break at full score precision.
        const int candidate = rem0 == best ? lane : (rem1 == best ? lane + 32 : 64);
        const int bestI = __reduce_min_sync(~0u, candidate);
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = inactive;
        if (lane + 32 == bestI) rem1 = inactive;
      }
#else
      float rem0 = scoreTile(qt, lane);
      float rem1 = scoreTile(qt, lane + 32);
      for (int sel = 0; sel < kWant; ++sel) {
        float bestV = (rem1 > rem0) ? rem1 : rem0;
        int bestI = (rem1 > rem0) ? (lane + 32) : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
          if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        // An invalid bias or score keeps the entire query tile dense.
        if (bestV >= 1e29f) { m = fullM; break; }
        if (bestV <= -1e29f) break;
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = -1e30f;
        if (lane + 32 == bestI) rem1 = -1e30f;
      }
#endif
      if (spDiag & 1u) {
        m |= (1ull << qt);
        if (spDiag & 4u) {
          if (qt > 0) m |= (1ull << (qt - 1));
          if (qt + 1 < tiles) m |= (1ull << (qt + 1));
        }
      }
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    }
    if (lane == 0) { itemMask[maskBase + (size_t)qt] = m; }
  }
  if (blockIdx.x == 0 && tid == 0) {
    spBuf[0] = 3u;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = 4u;
#pragma unroll
    for (int z = 4; z < 16; ++z) spBuf[z] = 0u;
  }
#else
  (void)n; (void)tiles; (void)topK; (void)spDiag; (void)chainFloor; (void)seerQ; (void)seerK; (void)bMax; (void)spBuf;
#if LF_FL_SEER_VARISO
  (void)qSqMean; (void)kSqMean;
#endif
#endif
}
#if LF_FL8_SP_SEER_SM100 || LF_FL8_SP_SEER_SM12
// Hopper's body is also live in Hopper PTX. Require a Blackwell image
// here so the host can never accept an empty device stub.
#if defined(__CUDA_ARCH__) && ((LF_FL8_SP_SEER_SM100 && __CUDA_ARCH__ == 1000) || \
    (LF_FL8_SP_SEER_SM12 && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)))
static __global__ void __launch_bounds__(32) seerBlackwellProbeK() {}
#else
static __global__ void __launch_bounds__(1) seerBlackwellProbeK() {}
#endif
bool meanSelectorBlackwellReady(int cc) {
  cudaFuncAttributes p{}, a{}, b{};
  if (cudaFuncGetAttributes(&p, seerBlackwellProbeK) != cudaSuccess ||
#if LF_FL_SEER_VARISO
      cudaFuncGetAttributes(&a, biasMaxTile16K<false, true>) != cudaSuccess ||
#else
      cudaFuncGetAttributes(&a, biasMaxTile16K<false>) != cudaSuccess ||
#endif
      cudaFuncGetAttributes(&b, seerRg4MeanMaskK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  auto live = [cc](int v) { return cc == 100 ? v == 100 : (v == 120 || v == 121); };
  return p.maxThreadsPerBlock == 32 && live(a.ptxVersion) && live(b.ptxVersion);
}
void launchMeanSelectorBlackwellTU(const half* bias, int n, int rows, int stride, int topK, uint64_t chainFloor,
                                    bool computeBias, half* qMean, const half* kMean, float* bMax,
                                    uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
#if LF_FL_SEER_VARISO
  if (computeBias) biasMaxTile16K<false, true><<<dim3(tiles, tiles, SELECTOR_HEADS), 128, 0, stream>>>(bias, n, stride, bMax);
#else
  if (computeBias) biasMaxTile16K<false><<<dim3(tiles, tiles, SELECTOR_HEADS), 128, 0, stream>>>(bias, n, stride, bMax);
#endif
#if LF_FL_SEER_VARISO
  const float* qSqMean = reinterpret_cast<const float*>(qMean + (size_t)n * (size_t)tiles * 128u);
  const float* kSqMean = reinterpret_cast<const float*>(kMean + (size_t)n * (size_t)tiles * 128u);
  seerRg4MeanMaskK<<<(rows + 3) / 4, 256, 0, stream>>>(rows, tiles, topK, 2u, chainFloor, qMean, kMean, bMax, spBuf, qSqMean, kSqMean);
#else
  seerRg4MeanMaskK<<<(rows + 3) / 4, 256, 0, stream>>>(rows, tiles, topK, 2u, chainFloor, qMean, kMean, bMax, spBuf);
#endif
}
#endif
void launchMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads, int topK, uint64_t chainFloor,
                          half* qMean, const half* kMean, float* bMax,
                          uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES16 || rg4 > MAX_RG4_16) return;
#if LF_FL_SEER_VARISO
  if (biasT) biasMaxTile16K<true, true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  else       biasMaxTile16K<false, true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
#else
  if (biasT) biasMaxTile16K<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  else       biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
#endif
#if LF_FL_SEER_VARISO
  const float* qSqMean = reinterpret_cast<const float*>(qMean + (size_t)n * (size_t)tiles * 128u);
  const float* kSqMean = reinterpret_cast<const float*>(kMean + (size_t)n * (size_t)tiles * 128u);
  seerRg4MeanMaskK<<<rg4, 256, 0, stream>>>(n, tiles, topK, 2u, chainFloor, qMean, kMean, bMax, spBuf, qSqMean, kSqMean);
#else
  seerRg4MeanMaskK<<<rg4, 256, 0, stream>>>(n, tiles, topK, 2u, chainFloor, qMean, kMean, bMax, spBuf);
#endif
}
#if LF_FL_SEER_JOINT
// Fresh-every-call joint per-item softmax-mass selector (heads=4, up to 64 tiles, 8-bit & 16-bit).
template <int MAX_T, bool PAIR_HF>
__global__ void __launch_bounds__(JointCTA<MAX_T>::threads, JointCTA<MAX_T>::minBlocks) seerRg4JointMaskK(
    int n, int tiles, uint32_t spDiag, uint64_t chainFloor,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    const half* __restrict__ seerQ,
    const half* __restrict__ seerK,
    const float* __restrict__ bMax,
    uint32_t* __restrict__ spBuf
#if LF_FL_SEER_VARISO
    , const float* __restrict__ qSqMean
    , const float* __restrict__ kSqMean
#endif
) {
#if LF_FL90
  const int blkIdx = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg4 = (n + 3) >> 2;
  constexpr int N_HF = PAIR_HF ? 2 : 1;
  const int nLiveHf = PAIR_HF ? ((2 * blkIdx + 1 < rg4) ? 2 : 1) : 1;

#if LF_FL_SEER_VARISO && (LF_FL_SEER_JOINT_PERROW != 0)
  constexpr bool FUSED_PR = (MAX_T <= 32);
  constexpr int PR_ROWS = FUSED_PR ? ((LF_FL_SEER_JOINT_PERROW == 2) ? 2 : 4) : 1;
  __shared__ __align__(4) half sQ[PR_ROWS][MAX_T][32];
  __shared__ __align__(4) half sK[PR_ROWS][MAX_T][34];
  __shared__ float sW[N_HF][MAX_T][JointCTA<MAX_T>::cols];
  __shared__ uint32_t sBad[N_HF];
  __shared__ float sQSq[PR_ROWS][MAX_T];
  __shared__ float sKSq[PR_ROWS][MAX_T];
  __shared__ float sQN2[PR_ROWS][MAX_T];
  __shared__ float sKN2[PR_ROWS][MAX_T];
  constexpr float jointBeta = 0.01f * (float)LF_FL_SEER_JOINT_BETA_PCT;
#else
  __shared__ __align__(4) half sQ[MAX_T][32];
  __shared__ __align__(4) half sK[MAX_T][34];
  __shared__ float sW[N_HF][MAX_T][JointCTA<MAX_T>::cols];
  __shared__ uint32_t sBad[N_HF];
#if LF_FL_SEER_VARISO
  __shared__ float sQSq[MAX_T];
  __shared__ float sKSq[MAX_T];
  __shared__ float sQN2[MAX_T];
  __shared__ float sKN2[MAX_T];
  constexpr float jointBeta = 0.01f * (float)LF_FL_SEER_JOINT_BETA_PCT;
#endif
#endif

  if (tid < N_HF) { sBad[tid] = 0u; }
  __syncthreads();

  for (int hf = 0; hf < nLiveHf; ++hf) {
    const int rg = PAIR_HF ? (2 * blkIdx + hf) : blkIdx;
    const int r0 = rg * 4, rEnd = min(n, r0 + 4), rCnt = max(1, rEnd - r0);
    const float invR = 1.f / (float)rCnt;
#if LF_FL_SEER_VARISO && (LF_FL_SEER_JOINT_PERROW != 0)
    if constexpr (FUSED_PR) {
      const int prLive = (PR_ROWS == 2) ? min(rCnt, 2) : rCnt;
      const float invPr = 1.f / (float)prLive;
      auto rowOf = [&](int ri) __attribute__((always_inline)) -> int {
        if constexpr (PR_ROWS == 2) {
          return r0 + ((ri == 0) ? 0 : ((rCnt >= 3) ? 2 : 1));
        } else {
          return r0 + ri;
        }
      };
      bool badInput = false;
      const int totalV = prLive * tiles * 4;
      const int totalPad = (totalV + 31) & ~31;
      for (int idx = tid; idx < totalPad; idx += JointCTA<MAX_T>::threads) {
        float pq = 0.f, pk = 0.f;
        int ri = 0, t = 0;
        if (idx < totalV) {
          const int tileIdx = idx >> 2, c8 = (idx & 3) * 8;
          ri = tileIdx / tiles;
          t = tileIdx - ri * tiles;
          const int r = rowOf(ri);
          const size_t off = ((size_t)r * (size_t)tiles + (size_t)t) * 128u + (size_t)h * 32u + (size_t)c8;
          const uint4 qv = __ldg(reinterpret_cast<const uint4*>(seerQ + off));
          const uint4 kv = __ldg(reinterpret_cast<const uint4*>(seerK + off));
          const half* qh = reinterpret_cast<const half*>(&qv);
          const half* kh = reinterpret_cast<const half*>(&kv);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float qf = __half2float(qh[e]);
            const float kf = __half2float(kh[e]);
            if (!isfinite(qf) || !isfinite(kf)) { badInput = true; }
            sQ[ri][t][c8 + e] = qh[e];
            sK[ri][t][c8 + e] = kh[e];
            pq = fmaf(qf, qf, pq);
            pk = fmaf(kf, kf, pk);
          }
        }
        pq += __shfl_xor_sync(~0u, pq, 1);
        pq += __shfl_xor_sync(~0u, pq, 2);
        pk += __shfl_xor_sync(~0u, pk, 1);
        pk += __shfl_xor_sync(~0u, pk, 2);
        if (idx < totalV && (idx & 3) == 0) {
          sQN2[ri][t] = pq;
          sKN2[ri][t] = pk;
          const int r = rowOf(ri);
          const size_t sOff = ((size_t)r * (size_t)tiles + (size_t)t) * 4u + (size_t)h;
          const float qs = __ldg(qSqMean + sOff);
          const float ks = __ldg(kSqMean + sOff);
          if (!isfinite(qs) || !isfinite(ks)) { badInput = true; }
          sQSq[ri][t] = qs;
          sKSq[ri][t] = ks;
        }
      }
      const bool badA = (__syncthreads_or(badInput) != 0);
      if (badA) {
        if (tid == 0) { sBad[hf] = 1u; }
      } else {
        const int kt = (lane < tiles) ? lane : 0;
        for (int qt = warp; qt < tiles; qt += JointCTA<MAX_T>::warps) {
          const float bm = (lane < tiles) ? __ldg(&bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + lane]) : -1e30f;
          const bool badBm = (lane < tiles) && !isfinite(bm);
          float pAcc = 0.f;
          bool badAnyRow = false;
#pragma unroll
          for (int ri = 0; ri < PR_ROWS; ++ri) {
            if (ri >= prLive) { break; }
            const half2* q2 = reinterpret_cast<const half2*>(&sQ[ri][qt][0]);
            const half2* k2 = reinterpret_cast<const half2*>(&sK[ri][kt][0]);
            float dot = 0.f;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
              const float2 qf = __half22float2(q2[d]);
              const float2 kf = __half22float2(k2[d]);
              dot = fmaf(qf.x, kf.x, dot);
              dot = fmaf(qf.y, kf.y, dot);
            }
            const float vIso = fmaxf(0.f, sQSq[ri][qt] * sKSq[ri][kt] - sQN2[ri][qt] * sKN2[ri][kt]) * (0.34657359028f / 32.f);
            const float s0 = (lane < tiles)
                ? ((isfinite(dot) && !badBm && isfinite(vIso)) ? (dot + bm + vIso) : 1e30f)
                : -1e30f;
            const bool badLane = (lane < tiles) && (s0 >= 1e29f || isnan(s0));
            const bool badAny = (__any_sync(~0u, badLane) != 0);
            const float mx = jointWarpMax(fmaxf(s0, -1e30f));
            const float e0 = (lane < tiles && s0 > -1e20f && mx > -1e20f) ? exp2f(jointBeta * (s0 - mx)) : 0.f;
            const float z = jointWarpSum(e0);
            if (badAny || !(z > 0.f) || !isfinite(z)) {
              badAnyRow = true;
            } else {
              pAcc += e0 / z;
            }
          }
          if (badAnyRow) {
            if (lane == 0) { atomicOr(&sBad[hf], 1u); }
            sW[hf][qt][lane] = 0.f;
          } else {
            sW[hf][qt][lane] = pAcc * invPr;
          }
        }
      }
      __syncthreads();
    } else {
      bool badInput = false;
      const int totalV = tiles * 4;
      const int totalPad = (totalV + 31) & ~31;
      for (int idx = tid; idx < totalPad; idx += JointCTA<MAX_T>::threads) {
        float pq = 0.f, pk = 0.f;
        int t = 0;
        if (idx < totalV) {
          t = idx >> 2;
          const int c8 = (idx & 3) * 8;
          uint4 qv4[4], kv4[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (r0 + i < rEnd) {
              const size_t off = ((size_t)(r0 + i) * (size_t)tiles + (size_t)t) * 128u + (size_t)h * 32u + (size_t)c8;
              qv4[i] = __ldg(reinterpret_cast<const uint4*>(seerQ + off));
              kv4[i] = __ldg(reinterpret_cast<const uint4*>(seerK + off));
            }
          }
          float sq[8], sk[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) { sq[e] = 0.f; sk[e] = 0.f; }
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            if (r0 + i < rEnd) {
              const half* qh = reinterpret_cast<const half*>(&qv4[i]);
              const half* kh = reinterpret_cast<const half*>(&kv4[i]);
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                const float qv = __half2float(qh[e]);
                const float kv = __half2float(kh[e]);
                if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
                sq[e] += qv; sk[e] += kv;
              }
            }
          }
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float qm = sq[e] * invR, km = sk[e] * invR;
            sQ[0][t][c8 + e] = __float2half_rn(qm);
            sK[0][t][c8 + e] = __float2half_rn(km);
            pq = fmaf(qm, qm, pq);
            pk = fmaf(km, km, pk);
          }
        }
        pq += __shfl_xor_sync(~0u, pq, 1);
        pq += __shfl_xor_sync(~0u, pq, 2);
        pk += __shfl_xor_sync(~0u, pk, 1);
        pk += __shfl_xor_sync(~0u, pk, 2);
        if (idx < totalV && (idx & 3) == 0) {
          sQN2[0][t] = pq;
          sKN2[0][t] = pk;
          float aQS = 0.f, aKS = 0.f;
          for (int r = r0; r < rEnd; ++r) {
            const size_t sOff = ((size_t)r * (size_t)tiles + (size_t)t) * 4u + (size_t)h;
            const float qs = __ldg(qSqMean + sOff);
            const float ks = __ldg(kSqMean + sOff);
            if (!isfinite(qs) || !isfinite(ks)) { badInput = true; }
            aQS += qs; aKS += ks;
          }
          sQSq[0][t] = aQS * invR;
          sKSq[0][t] = aKS * invR;
        }
      }
      const bool badA = (__syncthreads_or(badInput) != 0);
      if (badA) {
        if (tid == 0) { sBad[hf] = 1u; }
      } else {
        jointPhaseB<MAX_T>(h, hf, tiles, warp, lane, sQ[0], sK[0], bMax, sW, sBad,
                           sQSq[0], sKSq[0], sQN2[0], sKN2[0], jointBeta, false, 1.f);
      }
      __syncthreads();
    }
#else
    bool badInput = false;
    const int totalV = tiles * 4;  // 32 halfs per tile = 4 uint4 loads
#if LF_FL_SEER_VARISO
    const int totalPad = (totalV + 31) & ~31;
    for (int idx = tid; idx < totalPad; idx += JointCTA<MAX_T>::threads) {
      float pq = 0.f, pk = 0.f;
      int t = 0;
      if (idx < totalV) {
        t = idx >> 2;
        const int c8 = (idx & 3) * 8;
        uint4 qv4[4], kv4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (r0 + i < rEnd) {
            const size_t off = ((size_t)(r0 + i) * (size_t)tiles + (size_t)t) * 128u + (size_t)h * 32u + (size_t)c8;
            qv4[i] = __ldg(reinterpret_cast<const uint4*>(seerQ + off));
            kv4[i] = __ldg(reinterpret_cast<const uint4*>(seerK + off));
          }
        }
        float sq[8], sk[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) { sq[e] = 0.f; sk[e] = 0.f; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (r0 + i < rEnd) {
            const half* qh = reinterpret_cast<const half*>(&qv4[i]);
            const half* kh = reinterpret_cast<const half*>(&kv4[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float qv = __half2float(qh[e]);
              const float kv = __half2float(kh[e]);
              if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
              sq[e] += qv; sk[e] += kv;
            }
          }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float qm = sq[e] * invR, km = sk[e] * invR;
          sQ[t][c8 + e] = __float2half_rn(qm);
          sK[t][c8 + e] = __float2half_rn(km);
          pq = fmaf(qm, qm, pq);
          pk = fmaf(km, km, pk);
        }
      }
      pq += __shfl_xor_sync(~0u, pq, 1);
      pq += __shfl_xor_sync(~0u, pq, 2);
      pk += __shfl_xor_sync(~0u, pk, 1);
      pk += __shfl_xor_sync(~0u, pk, 2);
      if (idx < totalV && (idx & 3) == 0) {
        sQN2[t] = pq;
        sKN2[t] = pk;
        float aQS = 0.f, aKS = 0.f;
        for (int r = r0; r < rEnd; ++r) {
          const size_t sOff = ((size_t)r * (size_t)tiles + (size_t)t) * 4u + (size_t)h;
          const float qs = __ldg(qSqMean + sOff);
          const float ks = __ldg(kSqMean + sOff);
          if (!isfinite(qs) || !isfinite(ks)) { badInput = true; }
          aQS += qs; aKS += ks;
        }
        sQSq[t] = aQS * invR;
        sKSq[t] = aKS * invR;
      }
    }
#else
    for (int idx = tid; idx < totalV; idx += JointCTA<MAX_T>::threads) {
      const int t = idx >> 2, c8 = (idx & 3) * 8;
      uint4 qv4[4], kv4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (r0 + i < rEnd) {
          const size_t off = ((size_t)(r0 + i) * (size_t)tiles + (size_t)t) * 128u + (size_t)h * 32u + (size_t)c8;
          qv4[i] = __ldg(reinterpret_cast<const uint4*>(seerQ + off));
          kv4[i] = __ldg(reinterpret_cast<const uint4*>(seerK + off));
        }
      }
      float sq[8], sk[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { sq[e] = 0.f; sk[e] = 0.f; }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (r0 + i < rEnd) {
          const half* qh = reinterpret_cast<const half*>(&qv4[i]);
          const half* kh = reinterpret_cast<const half*>(&kv4[i]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float qv = __half2float(qh[e]);
            const float kv = __half2float(kh[e]);
            if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
            sq[e] += qv; sk[e] += kv;
          }
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sQ[t][c8 + e] = __float2half_rn(sq[e] * invR);
        sK[t][c8 + e] = __float2half_rn(sk[e] * invR);
      }
    }
#endif
    const bool badA = (__syncthreads_or(badInput) != 0);
    if (badA) {
      if (tid == 0) { sBad[hf] = 1u; }
    } else {
#if LF_FL_SEER_VARISO
      jointPhaseB<MAX_T>(h, hf, tiles, warp, lane, sQ, sK, bMax, sW, sBad,
                         sQSq, sKSq, sQN2, sKN2, jointBeta, false, 1.f);
#else
      jointPhaseB<MAX_T>(h, hf, tiles, warp, lane, sQ, sK, bMax, sW, sBad);
#endif
    }
    __syncthreads();
#endif
  }

#if LF_FL_SEER_VARISO
  jointPhaseC<MAX_T, PAIR_HF, 0, (LF_FL_SEER_JOINT_QG != 0)>(blkIdx, h, n, 0, rg4, nLiveHf, tiles, 4, spDiag, chainFloor,
                              massFloor, thr, minKeep, maxKeep, pinLast, tid, warp, lane, false, false, false,
                              sW, sBad, spBuf);
#else
  jointPhaseC<MAX_T, PAIR_HF>(blkIdx, h, n, 0, rg4, nLiveHf, tiles, 4, spDiag, chainFloor,
                              massFloor, thr, minKeep, maxKeep, pinLast, tid, warp, lane, false, false, false,
                              sW, sBad, spBuf);
#endif
#else
  (void)n; (void)tiles; (void)spDiag; (void)chainFloor; (void)massFloor; (void)thr;
  (void)minKeep; (void)maxKeep; (void)pinLast; (void)seerQ; (void)seerK; (void)bMax; (void)spBuf;
#if LF_FL_SEER_VARISO
  (void)qSqMean; (void)kSqMean;
#endif
#endif
}

void launchJointMeanSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                               uint32_t spDiag, int massFloorPct, int thrPct, int minKeep, int maxKeep, bool pinLast,
                               uint64_t chainFloor, half* qMean, const half* kMean,
                               float* bMax, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES16 || rg4 > MAX_RG4_16) return;
#if LF_FL_SEER_VARISO
  if (biasT) biasMaxTile16K<true, true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  else       biasMaxTile16K<false, true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
#else
  if (biasT) biasMaxTile16K<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
  else       biasMaxTile16K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMax);
#endif
  const int g8Cnt = (rg4 + 1) / 2;
  const float massFloor = 0.01f * (float)massFloorPct;
  const float thr = 0.01f * (float)thrPct;
  const bool needPair = jointNeedPair(tiles, rg4, false);
#if LF_FL_SEER_VARISO
  const float* qSqMean = reinterpret_cast<const float*>(qMean + (size_t)n * (size_t)tiles * 128u);
  const float* kSqMean = reinterpret_cast<const float*>(kMean + (size_t)n * (size_t)tiles * 128u);
#if LF_FL_SEER_JOINT_4W & 1
  if (tiles <= 16 && !needPair) {
    seerRg4JointMaskK<16, false><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf, qSqMean, kSqMean);
  } else if (tiles <= 16) {
    seerRg4JointMaskK<16, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf, qSqMean, kSqMean);
  } else
#endif
  if (tiles <= 32 && !needPair) {
    seerRg4JointMaskK<32, false><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf, qSqMean, kSqMean);
  } else if (tiles <= 32) {
    seerRg4JointMaskK<32, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf, qSqMean, kSqMean);
  } else {
    seerRg4JointMaskK<64, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf, qSqMean, kSqMean);
  }
#else
#if LF_FL_SEER_JOINT_4W & 1
  if (tiles <= 16 && !needPair) {
    seerRg4JointMaskK<16, false><<<dim3((unsigned)rg4, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf);
  } else if (tiles <= 16) {
    seerRg4JointMaskK<16, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), JointCTA<16>::threads, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf);
  } else
#endif
  if (tiles <= 32 && !needPair) {
    seerRg4JointMaskK<32, false><<<dim3((unsigned)rg4, (unsigned)heads), 256, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf);
  } else if (tiles <= 32) {
    seerRg4JointMaskK<32, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf);
  } else {
    seerRg4JointMaskK<64, true><<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
        n, tiles, spDiag, chainFloor, massFloor, thr, minKeep, maxKeep, pinLast, qMean, kMean, bMax, spBuf);
  }
#endif
}
#endif
#endif  // LF_FL_SEER_MEAN64

#if LF_FL_SP_SEER_V3 != 0
void launchSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                      uint16_t* qBox, uint16_t* kBox, float* rowLse, float* bLse, uint8_t* tileBad,
                      uint32_t* mask886, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES || rg4 > MAX_RG4) return;
  if (biasT) biasTileK<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, tiles, rowLse, tileBad);
  else       biasTileK<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, tiles, rowLse, tileBad);
  biasMaskK<<<heads * tiles, 256, 0, stream>>>(rowLse, tileBad, n, tiles, bLse, mask886);
  seerRg4MaskK<<<rg4, 256, 0, stream>>>(n, tiles, LF_FL_SP_SEER_K, (uint32_t)LF_FL_SP_DIAG, qBox, kBox, bLse, mask886, spBuf);
}
#else
void launchSelectorTU(const half* bias, bool biasT, int n, int stride, int heads,
                      half* qMean, uint16_t* kBox, float* rowLse, float* bMax, uint8_t* tileBad,
                      uint32_t* mask886, uint32_t* spBuf, cudaStream_t stream) {
  const int tiles = (n + 63) / 64;
  const int rg4 = (n + 3) / 4;
  if (heads != 4 || tiles < 4 || tiles > MAX_TILES || rg4 > MAX_RG4) return;
  if (biasT) biasTileK<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, tiles, rowLse, bMax, tileBad);
  else       biasTileK<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, tiles, rowLse, bMax, tileBad);
#if LF_FL_SEER_BIAS_MASK_GRID_2D
  biasMaskK<<<dim3(tiles, heads), 256, 0, stream>>>(rowLse, tileBad, n, tiles, mask886);
#else
  biasMaskK<<<heads * tiles, 256, 0, stream>>>(rowLse, tileBad, n, tiles, mask886);
#endif
  seerRg4MaskK<<<rg4, 256, 0, stream>>>(n, tiles, LF_FL_SP_SEER_K, (uint32_t)LF_FL_SP_DIAG, qMean, kBox, bMax, mask886, spBuf);
}
#endif

}  // namespace seer
#endif

#if LF_FL8_ONLY
// TEST-ONLY build: --define=LF_FL8_ONLY=1 keeps the gated wide family (Mol-1, OpenDDE, ...), 2 the ungated one (OpenBind-0), 3 both;
// every other streamRows8_4x4K and every streamRows16_4x4K body is __trap(). The unit compiles in minutes. Never time or ship it.
#include <cstdio>
#ifndef FL8_4X4_LAST   // (once, not again from each tail unit)
static const int lfFl8OnlyWarn_ = (std::fprintf(stderr, "WARNING: built with --define=LF_FL8_ONLY=%d: test build, most attention kernels trap; do not time it\n", (int)(LF_FL8_ONLY)), 0);
#endif
#endif
namespace fl90 {
// The last fragment's codes of a row are kept in their registers until its product is done by folding their top bit into the
// overflow mask. A code's sign is 0 in a real row; in a padding row (n % 4 != 0), whose packed keys nobody writes, it is whatever
// memory held, so it goes to that row's own bit, which writeOut4x4 reads for a live row alone. (In row 0's it sent warm OpenDDE
// jobs to the FP32 rerun.)
FL90_DEVI uint32_t pinRow(uint32_t code, uint32_t bit) { return (code >> 31) ? bit : 0u; }

#if LF_FL_SP_PASSES != 0
#if LF_FL_SP_QK
#include "flash90_sp_qk.cuh"
#endif
// The fallback selector depends only on bias orientation. All four tails share its
// two specializations, including their per-thread shared-memory opt-in.
void launchSpSel4x4TU(const Params& p, bool biasT, cudaStream_t stream, bool pdlUse);
#ifndef FL8_4X4_LAST
// Bias-only Hopper block-sparse tile selector (per-QT adaptive smooth b_lse + per-row rescue, H <= 16, tiles in [4, 32], N <= 2048).
// Buffer layout (shared with wide-model consumers):
//   buf[0..15] : header {mode=1, spDiag, tiles, heads}
//   buf + 16   : qtMaskG[h * 32 + qt] (uint32_t bitmask per head & query tile; 2,112 B total at H=16)
// Computes per-query-row tile log2-sum-exp with per-query max before exp2f (zero FP32 underflow at large negative offsets),
// exact partial-tile true mass esum / (qcnt * 64), and per-row tile rescue keeping every tile carrying >= rowTileFrac of any
// live query row's bias-only softmax mass (falling back dense on non-finite values or empty live rows).
template <bool BIAS_T>
__global__ void __launch_bounds__(640, 1) streamRows8_spSelK(const __grid_constant__ Params p) {
#if LF_FL90
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = p.n, tiles = (n + 63) / 64;
  uint32_t* buf = p.spBuf;
  uint32_t* qtMaskG = buf + 16;
  constexpr int spK = LF_FL_SP_MIN_K;
  constexpr int spDiag = LF_FL_SP_DIAG;
  constexpr float spTau = (float)LF_FL_SP_TAU_X10 * 0.1f;
  constexpr float rowTileFrac = (float)LF_FL_SP_ROW_TILE_PCT * 0.01f;
  auto warpMax = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    return v;
  };
  auto warpSum = [](float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
    return v;
  };
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const int h = (int)blockIdx.x / tiles, qt = (int)blockIdx.x - h * tiles;
  const int qcnt = (qt * 64 + 64 <= n) ? 64 : (n - qt * 64);
  uint64_t* sBar = reinterpret_cast<uint64_t*>(smem + 65536);
  float* sLse = reinterpret_cast<float*>(smem + 65536 + 64);          // [32] tile-level true-mass log2 LSE
  uint32_t* sMeta = reinterpret_cast<uint32_t*>(smem + 65536 + 256);  // [0]=badFlag, [1]=baseMask, [2]=rescueMask
  // Different rows of one tile are read by different lanes of the same warp.
  // Pad by one word so the 32 lanes address distinct banks in both directions.
  constexpr int rowPitch = 33;
  static_assert(512 + 64 * rowPitch * sizeof(float) <= 9216, "row LSE fits selector scratch");
  float* sRowLse = reinterpret_cast<float*>(smem + 65536 + 512);
  if (tid == 0) {
    barInit(sBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    sMeta[0] = 0u; sMeta[1] = 0u; sMeta[2] = 0u;
  }
  __syncthreads();
  PDL_WAIT();
  uint32_t ph = 0u;
  uint32_t localBad = 0u;
  for (int kt0 = 0; kt0 < tiles; kt0 += 8, ph ^= 1u) {
    const int cnt = (tiles - kt0 < 8) ? (tiles - kt0) : 8;
    if (tid == 0) {
      barExpect(sBar, (uint32_t)(cnt * 8192));
      for (int j = 0; j < cnt; ++j) {
        if constexpr (BIAS_T) { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, qt * 64, (kt0 + j) * 64, h); }
        else                  { tma3(su(smem) + (uint32_t)(j * 8192), &p.mb, sBar, (kt0 + j) * 64, qt * 64, h); }
      }
    }
    barWait(sBar, ph);
    if (warp < cnt) {
      const int kt = kt0 + warp;
      const int kcnt = (kt * 64 + 64 <= n) ? 64 : (n - kt * 64);
      const uint8_t* tPtr = smem + warp * 8192;
      if constexpr (!BIAS_T) {
        // 4 lanes per query row (tig = lane & 3), all 32 lanes stay converged across warp shuffles.
        const int tig = lane & 3;
        for (int r0 = 0; r0 < qcnt; r0 += 8) {
          const int q_loc = r0 + (lane >> 2);
          const bool qValid = (q_loc < qcnt);
          const int c0 = tig * 2, c1 = tig * 2 + 1;
          uint4 u0{}, u1{};
          if (qValid) {
            u0 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c0 ^ (q_loc & 7)) << 4));
            u1 = *reinterpret_cast<const uint4*>(tPtr + q_loc * 128 + ((c1 ^ (q_loc & 7)) << 4));
          }
          const half* h0 = reinterpret_cast<const half*>(&u0);
          const half* h1 = reinterpret_cast<const half*>(&u1);
          float rmx = -1e30f;
          int hasFin = 0;
          if (qValid) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
                else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
              }
            }
          }
          rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 1));
          rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, 2));
          hasFin |= __shfl_xor_sync(~0u, hasFin, 1);
          hasFin |= __shfl_xor_sync(~0u, hasFin, 2);
          float esum = 0.f;
          if (qValid && hasFin) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              if (c0 * 8 + e < kcnt) {
                const float v = __half2float(h0[e]);
                if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
              }
              if (c1 * 8 + e < kcnt) {
                const float v = __half2float(h1[e]);
                if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
              }
            }
          }
          esum += __shfl_xor_sync(~0u, esum, 1);
          esum += __shfl_xor_sync(~0u, esum, 2);
          if (qValid && tig == 0) {
            sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
          }
        }
      } else {
        // BIAS_T == true: SMEM row is key k_loc, SMEM col is query q_loc.
        for (int s = 0; s < 2; ++s) {
          const int q_loc = lane + s * 32;
          if (q_loc >= qcnt) continue;
          const int qBlk = q_loc >> 3, qEl = q_loc & 7;
          float rmx = -1e30f;
          int hasFin = 0;
          for (int k_loc = 0; k_loc < kcnt; ++k_loc) {
            const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
            const float v = __half2float(hv);
            if (isnan(v) || (isinf(v) && v > 0.f)) localBad = 1u;
            else if (!isinf(v)) { rmx = fmaxf(rmx, v); hasFin = 1; }
          }
          float esum = 0.f;
          if (hasFin) {
            for (int k_loc = 0; k_loc < kcnt; ++k_loc) {
              const half hv = *reinterpret_cast<const half*>(tPtr + k_loc * 128 + (((qBlk ^ (k_loc & 7)) << 4) + (qEl << 1)));
              const float v = __half2float(hv);
              if (!isnan(v) && !isinf(v)) esum += exp2f(v - rmx);
            }
          }
          sRowLse[q_loc * rowPitch + kt] = (hasFin && esum > 0.f) ? (rmx + log2f(esum)) : -1e30f;
        }
      }
    }
    __syncthreads();
  }
  if (localBad) atomicOr(&sMeta[0], 1u);
  __syncthreads();

  // Tile-level true-mass log2 LSE (exact equivalent of log2(sum_{r,k} 2^{B[r,k]} / (qcnt * 64)))
  for (int kt = warp; kt < tiles; kt += 20) {
    float mxR = -1e30f;
    for (int r = lane; r < qcnt; r += 32) mxR = fmaxf(mxR, sRowLse[r * rowPitch + kt]);
    mxR = warpMax(mxR);
    float sumR = 0.f;
    if (mxR > -1e20f) {
      for (int r = lane; r < qcnt; r += 32) {
        const float v = sRowLse[r * rowPitch + kt];
        if (v > -1e20f) sumR += exp2f(v - mxR);
      }
      sumR = warpSum(sumR);
    }
    if (lane == 0) {
      const float massDen = (float)(qcnt > 0 ? (qcnt * 64) : 1);
      sLse[kt] = (mxR > -1e20f && sumR > 0.f) ? (mxR + log2f(sumR / massDen + 1e-12f)) : -1e30f;
    }
  }
  __syncthreads();
#if LF_FL_SP_QK
  if (p.spQ) {
    // Stage 1. Keep the fixed pitch even below 2048. No bias-only rescue or mask in QK mode.
    if (tid < tiles) reinterpret_cast<float*>(buf + SP_QK_BIAS)[(h * 32 + qt) * 32 + tid] = sLse[tid];
    if (tid == 0) buf[SP_QK_BAD + h * 32 + qt] = (sMeta[0] != 0u);
    return;
  }
#endif

  // Initial tile-level mask (warp 0)
  if (warp == 0) {
    const float myLse = (lane < tiles) ? sLse[lane] : -1e30f;
    const float gMaxLse = warpMax(myLse);
    const float relLse2 = (lane < tiles && myLse > -1e20f && gMaxLse > -1e20f) ? (myLse - gMaxLse) : -1e30f;
    int rk = 0;
    for (int j = 0; j < tiles; ++j) {
      const float vj = __shfl_sync(~0u, myLse, j);
      rk += (vj > myLse) || (vj == myLse && j < lane);
    }
    const bool keep = (lane < tiles) && ((relLse2 >= -spTau) || (rk < (spK > 0 ? spK : 3)));
    uint32_t m = __ballot_sync(~0u, keep);
    if constexpr ((spDiag & 1) != 0) { m |= (1u << qt); }
    if constexpr ((spDiag & 4) != 0) { if (qt > 0) m |= (1u << (qt - 1)); if (qt + 1 < tiles) m |= (1u << (qt + 1)); }
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    if (sMeta[0] != 0u || !(gMaxLse > -1e20f)) m = fullM;
    if (lane == 0) sMeta[1] = m;
  }
  __syncthreads();

  // Per-row tile rescue: keep every tile carrying >= rowTileFrac of any live query row's bias-only softmax mass,
  // using each row's own max before exp2f (zero FP32 underflow); fall back dense on non-finite or empty live rows.
  const uint32_t baseM = sMeta[1];
  if (baseM != fullM && rowTileFrac > 0.f && rowTileFrac < 1.f) {
    uint32_t myRescue = 0u;
    for (int r = warp; r < qcnt; r += 20) {
      const float rl = (lane < tiles) ? sRowLse[r * rowPitch + lane] : -1e30f;
      const int badLane = (lane < tiles) && (isnan(rl) || isinf(rl));
      const float rowMax = warpMax(rl);
      const float w = (lane < tiles && rl > -1e20f && rowMax > -1e20f) ? exp2f(rl - rowMax) : 0.f;
      const float zAll = warpSum(w);
      if (__any_sync(~0u, badLane) || !(rowMax > -1e20f) || !(zAll > 0.f) || isnan(zAll) || isinf(zAll)) {
        myRescue = fullM;
        break;
      }
      myRescue |= __ballot_sync(~0u, (lane < tiles) && (w >= rowTileFrac * zAll));
    }
    if (lane == 0 && myRescue != 0u) atomicOr(&sMeta[2], myRescue);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t m = (sMeta[1] | sMeta[2]) & fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
    qtMaskG[h * 32 + qt] = m;
    if (blockIdx.x == 0) {
      buf[0] = 1u; buf[1] = (uint32_t)spDiag;
      buf[2] = (uint32_t)tiles; buf[3] = (uint32_t)p.heads;
    }
  }
#else
  (void)p;
#endif
}

void launchSpSel4x4TU(const Params& p, bool biasT, cudaStream_t stream, bool pdlUse) {
  auto launch = [&](auto btTag) {
    constexpr bool BTV = decltype(btTag)::value;
    constexpr size_t SEL_SMEM = 65536 + 9216;
    static thread_local bool sReady = false;
    auto sk = streamRows8_spSelK<BTV>;
    setSmemOnce4(sk, sReady, SEL_SMEM);
    const int spTiles = (p.n + BQ - 1) / BQ;
    void* args0[] = { const_cast<Params*>(&p) };
    if (pdlUse) {
      cudaLaunchAttribute attr{}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t cfg{}; cfg.gridDim = dim3((unsigned)(p.heads * spTiles)); cfg.blockDim = dim3(640); cfg.dynamicSmemBytes = SEL_SMEM; cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
      cudaError_t e = cudaLaunchKernelExC(&cfg, reinterpret_cast<const void*>(sk), args0);
      if (e != cudaSuccess) { fprintf(stderr, "flash90_spSel: %s\n", cudaGetErrorString(e)); exit(1); }
    } else {
      sk<<<dim3((unsigned)(p.heads * spTiles)), dim3(640), SEL_SMEM, stream>>>(p);
    }
  };
  if (biasT) launch(std::true_type{});
  else       launch(std::false_type{});
}
#endif  // !FL8_4X4_LAST
#endif

// X85/X114/X120: 8-bit (E4M3 Q/K, FP16 V/Bias or PV8T E4M3 V^T or packed 16 KiB K8+V8T) R=4 rows x TQ=4 query tiles.
// When QWG=true (V8T>0), quads assign 1 query tile per WG across 4 rows, holding 8 bias words in registers and preserving fused PV + next QK overlap.
#ifndef LF_FL8_BAL_APPROX
#define LF_FL8_BAL_APPROX 1   // --approx: items of four and three query tiles dealt evenly over the blocks. 0 round robin, 1 up to 448 tokens, 2 every length
#endif
#ifndef LF_FL_SP_DYN
#define LF_FL_SP_DYN 1   // sparse launches claim items by an atomic ticket (BalSched::ticket, zeroed per launch)
#endif
#ifndef LF_FLASH90_GATED_LUT
#define LF_FLASH90_GATED_LUT 1
#endif
#ifndef LF_FL8_P8_TEN
#define LF_FL8_P8_TEN 0   // 1 pair-only specialization, 2 also fix the small packed producer settings
#endif

static constexpr size_t SMEM8T_P8 = 227408;

template <int LAST, bool E5, bool APPROX, int V8T = 0, bool ONE_FENCE = false, bool QWG = false, bool BIAS_T = false, int PAIR8 = 0, bool GATED = false, bool SPARSE = false, int GE8 = -1, bool NO_GSMEM = false>
__global__ void __launch_bounds__(640, 1) streamRows8_4x4K(const __grid_constant__ Params p, const __grid_constant__ BalSched bal, const __grid_constant__ SplitTail st) {
#if LF_FL90
#if LF_FL8_ONLY
  constexpr bool FAM_ = APPROX && V8T == 2 && ONE_FENCE && QWG && !SPARSE;
  constexpr bool KEEP_ = FAM_ && ((((LF_FL8_ONLY) & 1) && GATED && !BIAS_T) || (((LF_FL8_ONLY) & 2) && !GATED));
  if constexpr (!KEEP_) { __trap(); } else {
#endif
#ifndef LF_FL8_SEER_MASK
#define LF_FL8_SEER_MASK 0
#endif
  constexpr bool MASK8 = SPARSE && LAST == 64 && (LF_FL8_SEER_MASK != 0);
  constexpr bool MASK32 = (LF_FL8_4X4_UNIFIED != 0) && (V8T == 2 || APPROX) && (LAST == 32 || LAST == 64);
  constexpr bool IS_P8 = (PAIR8 > 0);
  constexpr bool CAN_GATHER_E8 = !LF_AF2_ONLY_ON && APPROX && (V8T == 2) && !GATED;
  static_assert(V8T == 0 || APPROX, "V8T requires APPROX");
  static_assert(!GATED || V8T != 1, "gated outputs come with f16 V or the packed e4m3 V");
  static_assert(!IS_P8 || ((V8T == 2 && QWG) || (V8T == 0 && !APPROX)), "PAIR8 requires V8T==2+QWG or 8d !APPROX");
  constexpr int D = 32, NST = 3;
  // GSMEM: gated packed-8bit QWG items stage their gate words in the retired second Q slot
  // The paired path already uses the output coordinates for gate copies, including
  // WGs 2/3 at row0+4. Triple items keep their ordinary direct gate loads.
  constexpr bool GSMEM = (LF_FL8_GSMEM >= 2) && GATED && (V8T == 2) && QWG && !NO_GSMEM &&
                         (!IS_P8 || (LF_FL8_P8_GSMEM && !SPARSE));
  constexpr int QSLOTS = GSMEM ? 1 : ((V8T > 0) ? 2 : 1);
  constexpr int K_BLK = 4 * BK * D;
  constexpr int V_ROW = (V8T == 1) ? 2560 : ((V8T == 2) ? 2048 : 4096);
  constexpr int V_BLK = (V8T > 0) ? 10240 : (4 * 4096);
  constexpr uint32_t V_TX = (V8T > 0) ? (4u * 2048u) : (uint32_t)V_BLK;
  constexpr int KV0_OFF = IS_P8 ? ((V8T == 2) ? (4 * BIAS_B + 2048) : (5 * BIAS_B)) : (4 * BIAS_B);
  constexpr int KV1_OFF = 2 * BIAS_B;
  constexpr int STG = KV0_OFF + K_BLK + V_BLK;
  constexpr int Q_TILE = 4 * BQ * D;
  constexpr int Q_QUAD = 4 * Q_TILE;
  constexpr int O_ONES = NST * STG;
  constexpr int O_Q = O_ONES + 2048;
  constexpr int O_BARS = O_Q + QSLOTS * Q_QUAD;
  constexpr int TOTAL_B = O_BARS + (2 * NST + 2 * QSLOTS) * 8;
  constexpr int O_GLUT = ((TOTAL_B + (SPARSE ? 64 : 0) + 15) & ~15);
  constexpr bool HAS_GATE_LUT = (LF_FLASH90_GATED_LUT != 0) && GATED && (O_GLUT + 1024 <= 232448);
  static_assert(O_GLUT + (HAS_GATE_LUT ? 1024 : 0) <= 232448, "streamRows8_4x4K smem");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full   = reinterpret_cast<uint64_t*>(smem + O_BARS);
  uint64_t* empty  = full + NST;
  uint64_t* qFull  = empty + NST;
  uint64_t* qEmpty = qFull + QSLOTS;
  uint32_t* spMeta = reinterpret_cast<uint32_t*>(smem + ((TOTAL_B + 15) & ~15));
  auto rdSpMeta = [&](int slot) __attribute__((always_inline)) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(su(spMeta + slot)));
    return v;
  };
  const int tid = threadIdx.x, wg = (LF_FL8_4X4_OPT && V8T == 2) ? __shfl_sync(~0u, tid >> 7, 0) : (tid >> 7), lane = tid & 31;
  const int n = p.n, heads = p.heads, Wd = heads * D, tiles = (n + BK - 1) / BK, KVH = GATED ? heads : 4;
  const int qt1 = (n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const int qtp = (qt1 + 3) / 4;
  const int nQuad = qt1 - 3 * qtp;
  const int nTrip = qtp - nQuad;
  const bool p8Rem1 = (PAIR8 == 2) && ((qt1 & 3) == 1);
  const int qFullP8 = p8Rem1 ? ((qt1 - 5) >> 2) : ((qt1 - 2) >> 2);
  const int perRowP8 = qFullP8 + (p8Rem1 ? 1 : 0);
  const int perSgP8 = 2 * perRowP8 + 1, rg8 = rg4 >> 1;
#if !LF_FL8_EPILOGUE_OPT
  const int totalItemsP8 = rg8 * heads * perSgP8;
#endif
  // At LAST=32 the regular dispatcher passes PAIR8=2. Its PAIR8=1
  // specialization below checks the producer settings on the host.
  constexpr bool fixedP8Cand = LF_FL8_P8_TEN >= 2 && LAST == 32 && PAIR8 == 1 &&
                               APPROX && V8T == 2 && ONE_FENCE && QWG && !GATED && !SPARSE;
  const bool fixedP8 = fixedP8Cand && p.rowHeads && p.gatherE8;
#if LF_FL8_3W
  constexpr bool COMPILE_3W = true;
  const bool use3w = !fixedP8 && (bal.kvFirst == 3);
#else
  constexpr bool COMPILE_3W = false;
  constexpr bool use3w = false;
#endif
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { barInit(full + s, use3w ? 2 : 1); barInit(empty + s, 16); }
    for (int qs = 0; qs < QSLOTS; ++qs) { barInit(qFull + qs, 1); barInit(qEmpty + qs, 16); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Append ones at the same E4M3 scale as V. Gated wide writers always use 1/16.
  const uint32_t ones8 = (!GATED && p.heads == 4 && longV8tHalf(p.n)) ? 0x10101010u : 0x18181818u;
  if constexpr (V8T == 2) {
    if (tid < 512) {
#pragma unroll
      for (int s = 0; s < NST; ++s) {
        reinterpret_cast<uint32_t*>(smem + s * STG + KV0_OFF + 16384)[tid] = ones8;
        if constexpr (IS_P8) {
          reinterpret_cast<uint32_t*>(smem + s * STG + KV1_OFF + 16384)[tid] = ones8;
        }
      }
    }
  } else if constexpr (V8T == 1) {
    if (tid < 512) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int w = tid * 3 + k, slot = w >> 7;
        reinterpret_cast<uint32_t*>(smem + (slot >> 2) * STG + 4 * BIAS_B + K_BLK + (slot & 3) * V_ROW + 2048)[w & 127] = ones8;
      }
    }
  } else {
    const uint32_t onesH2 = asU32(__float2half2_rn(1.f / p.outSc));
    if (tid < 512) reinterpret_cast<uint32_t*>(smem + O_ONES)[tid] = onesH2;
  }
  if constexpr (HAS_GATE_LUT) {
    if (tid < 256) {
      const uint16_t u16 = (uint16_t)tid;
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(u16));
      const float fv = __low2float(asH2(h2));
      float th;
      asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.03125f * fv));
      reinterpret_cast<float*>(smem + O_GLUT)[tid] = fmaf(0.5f, th, 0.5f);
    }
  }
  const float* gateLut = HAS_GATE_LUT ? reinterpret_cast<const float*>(smem + O_GLUT) : nullptr;
  constexpr int O_GSM = O_GLUT + (HAS_GATE_LUT ? 1024 : 0);
  constexpr bool GSTAGE = GSMEM && (LF_FL8_GSMEM == 2);
  static_assert(!GSTAGE || O_GSM + 8 * 4096 <= 232448, "gsmem region");
  static_assert(!GSTAGE || !IS_P8 || O_GLUT + 8 * 4096 <= SMEM8T_P8, "paired gate tile exceeds launch allocation");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int G = (int)gridDim.x;
#if LF_FL_FASTDIV
  const int rotMode = IS_P8 ? 0 : st.rotMode;
  auto bDiv = [](int x, uint32_t m, uint32_t s) __attribute__((always_inline)) -> int {
    return (int)(((uint32_t)x + __umulhi((uint32_t)x, m)) >> s);
  };
#else
  auto gcdInt = [](int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; };
  const int rotMode = (IS_P8 || nTrip == 0 || gcdInt(G, qtp) == 1) ? 0
                    : (gcdInt(G + 1, qtp) == 1) ? 1
                    : (gcdInt(G + 3, qtp) == 1) ? 3 : 5;
#endif
  // Sparse items cost unequal time, so a static item = block + k * grid split left 3.5-11% of the launch idle.
  // With dynOn the producer claims a ticket, which is the flat item index; consumers read it from spMeta[2 + qs].
  int dynItem = 0;
  constexpr bool DYN_T = SPARSE && (LF_FL_SP_DYN != 0) && APPROX;   // dense kernels compile as before
  const bool dynOn = DYN_T && !st.on && !use3w && (bal.ticket != nullptr);
  auto itemAt = [&](int k, int& q0, int& row0, int& h, bool& isTrip, bool& isPair) -> bool {
    if constexpr (IS_P8) {
#if LF_FL8_EPILOGUE_OPT
      const int totalItemsP8 = rg8 * heads * perSgP8;
#endif
      int item;
#if LF_FL8_4X4_OPT
      if constexpr (V8T == 2) {
        if (p8Rem1 && bal.on && !dynOn) {
          const int c = (int)blockIdx.x;
          if (k < bal.P) {
            int b;
            if (bal.d == 1) b = c;
            else {
#if LF_FL_FASTDIV
              const int qk = bDiv(k, bal.mL, bal.sL);
              const int a = qk - bDiv(qk, bal.mD, bal.sD) * bal.d;
#else
              const int a = (k / bal.L) % bal.d;
#endif
              if (bal.dPow2) b = c ^ a;
              else { b = c + a; if (b >= G) b -= G; }
            }
            item = k * G + b;
          } else {
            if (k * G + c >= totalItemsP8) return false;
            const int j = k - bal.P;
            const int x = j * G + c;
            const int u = j * bal.E + (c < bal.E ? c : bal.E);
            const int v = x - u;
            const int D = (u < bal.HA ? u : bal.HA) + (v < bal.HB ? v : bal.HB);
            const bool heavy = (c < bal.E) ? (u < bal.HA) : (v < bal.HB);
            const int nHeavyP8 = 2 * qFullP8 + 1;
            if (heavy) {
#if LF_FL_FASTDIV
              item = bal.P * G + D + 2 * bDiv(D, bal.mH8, bal.sH8);
#else
              item = bal.P * G + D + 2 * (D / nHeavyP8);
#endif
            } else {
              const int rr = D + bal.totS - 1 - x;
              item = bal.P * G + nHeavyP8 + rr + nHeavyP8 * (rr >> 1);
            }
          }
        } else {
          item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
          if (item >= totalItemsP8) return false;
        }
      } else {
        item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
        if (item >= totalItemsP8) return false;
      }
#else
      item = dynOn ? dynItem : ((int)blockIdx.x + k * G);
      if (item >= totalItemsP8) return false;
#endif
      int sg, qi;
#if LF_FL_FASTDIV
      const int grp = st.fdPerSg.div(item);
      qi = item - grp * perSgP8;
      if (p.rowHeads) {
        if (heads == 4) { sg = grp >> 2; h = grp & 3; }
        else { sg = st.fdH.div(grp); h = grp - sg * heads; }
      } else {
        if (heads == 4) {
          const int hi = (grp >= 2 * rg8), r = grp - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; sg = r - lo * rg8;
        } else {
          h = st.fdRg8.div(grp); sg = grp - h * rg8;
        }
      }
#elif LF_FL_DIVFREE
      const unsigned grp = (unsigned)item / (unsigned)perSgP8;
      qi = item - (int)grp * perSgP8;
      if (p.rowHeads) {
        if (heads == 4) { sg = (int)(grp >> 2); h = (int)(grp & 3u); }
        else { sg = (int)(grp / (unsigned)heads); h = (int)grp - sg * heads; }
      } else {
        if (heads == 4) {
          const int g = (int)grp;
          const int hi = (g >= 2 * rg8), r = g - hi * (2 * rg8), lo = (r >= rg8);
          h = 2 * hi + lo; sg = r - lo * rg8;
        } else {
          h = (int)(grp / (unsigned)rg8); sg = (int)grp - h * rg8;
        }
      }
#else
      if (p.rowHeads) {
        const int hp = heads * perSgP8;
        sg = item / hp; const int rem = item - sg * hp;
        h = rem / perSgP8; qi = rem - h * perSgP8;
      } else {
        const int sp = rg8 * perSgP8;
        h = item / sp; const int rem = item - h * sp;
        sg = rem / perSgP8; qi = rem - sg * perSgP8;
      }
#endif
#if LF_FL8_DENSE_ROT11
      // At 22 tiles p8Rem1 is false even for PAIR8=2. Dense items use the
      // flat schedule and all 11 slots of a group have the same wave k.
      if constexpr (!SPARSE) {
        if (qt1 == 22 && G % 11 == 0)
          qi = int((unsigned(qi) + unsigned(k)) % 11u);
      }
#endif
      // Eleven items a group on 132 blocks: every full wave gave the paired tail to the same twelve blocks. A group lies in one
      // wave, so turning it by the wave's number passes the tail around and still takes each item once.
      if constexpr (LAST == 64 && V8T == 2 && PAIR8 == 1 && !SPARSE && !GATED) {
        if (!p.rowHeads) {
#if !LF_FL8_DENSE_ROT11
          if (perSgP8 == 11 && G == 132) qi = (int)((unsigned)(qi + k) % 11u);
#endif
#if LF_FL8_PAIR8_CYCLE
          // A group may straddle waves. Its first wave is k-1 exactly when
          // the current block index is less than the offset within the group.
          // For p items and d=gcd(G,p), group starts repeat every p/d waves.
          // Rotate once per repeat so the tail visits each block residue mod d.
          if (G >= perSgP8 && G % 3 == 0) {
            const unsigned first = (unsigned)k - (blockIdx.x < (unsigned)qi);
            if ((LF_FL8_PAIR8_CYCLE & 1) && perSgP8 == 9)
              qi = ((unsigned)qi + (G % 9 == 0 ? first : first / 3u)) % 9u;
            if ((LF_FL8_PAIR8_CYCLE & 2) && perSgP8 == 15)
              qi = ((unsigned)qi + (G % 15 == 0 ? first : first / 5u)) % 15u;
          }
#endif
        }
      }
#if LF_FL8_4X4_OPT
      if constexpr (V8T == 2) {
        if (p8Rem1) {
          if (qi < qFullP8) {
            isPair = false; isTrip = false; row0 = (sg << 3); q0 = (qi << 2) * BQ;
          } else if (qi < 2 * qFullP8) {
            isPair = false; isTrip = false; row0 = (sg << 3) + 4; q0 = ((qi - qFullP8) << 2) * BQ;
          } else if (qi == 2 * qFullP8) {
            isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
          } else {
            isPair = false; isTrip = true; row0 = (sg << 3) + ((qi - 2 * qFullP8 - 1) << 2); q0 = (qFullP8 << 2) * BQ;
          }
          return true;
        }
      }
#endif
      if (qi < perRowP8) {
        isPair = false; isTrip = p8Rem1 && (qi == qFullP8); row0 = (sg << 3); q0 = (qi << 2) * BQ;
      } else if (qi < 2 * perRowP8) {
        const int lq = qi - perRowP8;
        isPair = false; isTrip = p8Rem1 && (lq == qFullP8); row0 = (sg << 3) + 4; q0 = (lq << 2) * BQ;
      } else {
        isPair = true; isTrip = false; row0 = (sg << 3); q0 = (qt1 - 2) * BQ;
      }
      return true;
    } else if (st.on) {
      isPair = false;
      const int c = (int)blockIdx.x;
      int grp, qTile0;
      auto splitDiv = [&](int qIdx) __attribute__((always_inline)) {
        if (qIdx < st.unsplitQ) {
#if LF_FL_FASTDIV
          grp = st.fdQ.div(qIdx); qTile0 = (qIdx - grp * st.qtp) * 4;
#elif LF_FL_DIVFREE
          if (st.qtp == 4) { grp = qIdx >> 2; qTile0 = (qIdx & 3) * 4; }
          else { grp = (int)((unsigned)qIdx / (unsigned)st.qtp); qTile0 = (qIdx - grp * st.qtp) * 4; }
#else
          grp = qIdx / st.qtp; qTile0 = (qIdx - grp * st.qtp) * 4;
#endif
        } else {
          const int rem = qIdx - st.unsplitQ, qRem = st.qtp - 3;
#if LF_FL_FASTDIV
          const int sg = st.fdQRem.div(rem);
#elif LF_FL_DIVFREE
          const int sg = (qRem == 1) ? rem : (int)((unsigned)rem / (unsigned)qRem);
#else
          const int sg = rem / qRem;
#endif
          grp = (st.groups - st.S) + sg;
          qTile0 = (rem - sg * qRem) * 4;
        }
      };
      if (k < st.qHeavy) {
        splitDiv(k * G + c);
        isTrip = false;
      } else if (c < st.X) {
        if (k > st.K) return false;
        const int tIdx = (k - st.qHeavy) * st.X + c;
        grp = (st.groups - st.S) + (tIdx >> 2);
        qTile0 = 4 * (st.qtp - 3) + 3 * (tIdx & 3);
        isTrip = true;
      } else {
        if (k >= st.K) return false;
        splitDiv(st.qHeavy * G + (k - st.qHeavy) * (G - st.X) + (c - st.X));
        isTrip = false;
      }
      if (p.rowHeads) {
#if LF_FL_FASTDIV
        if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
        else { const int rg = st.fdH.div(grp); h = grp - rg * heads; row0 = rg * 4; }
#elif LF_FL_DIVFREE
        if (heads == 4) { row0 = (grp >> 2) * 4; h = grp & 3; }
        else { const int rg = (int)((unsigned)grp / (unsigned)heads); h = grp - rg * heads; row0 = rg * 4; }
#else
        const int rg = grp / heads; h = grp - rg * heads; row0 = rg * 4;
#endif
      } else {
#if LF_FL_FASTDIV
        if (heads == 4) {
          const int hi = (grp >= 2 * rg4), r = grp - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = st.fdRg4.div(grp); const int rg = grp - h * rg4; row0 = rg * 4;
        }
#elif LF_FL_DIVFREE
        if (heads == 4) {
          const int hi = (grp >= 2 * rg4), r = grp - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = (int)((unsigned)grp / (unsigned)rg4); const int rg = grp - h * rg4; row0 = rg * 4;
        }
#else
        h = grp / rg4; const int rg = grp - h * rg4; row0 = rg * 4;
#endif
      }
      if constexpr (SPARSE && LF_FL8_SEER_ROT4) {
        // The last S groups each trade three quads for four triples.
        if (st.qtp == 4 && (G & 3) == 0 && grp < st.groups - st.S)
          qTile0 = (int)(((unsigned)qTile0 - (unsigned)row0) & 15u);
      }
      q0 = qTile0 * BQ;
      return true;
    } else {
      if constexpr (NO_GSMEM) {
        return false;
      } else {
      isPair = false;
      int item;
      if constexpr (!APPROX || (LF_FL8_BAL_APPROX && !SPARSE)) {
        if (bal.on) {
          const int c = (int)blockIdx.x;
          if (k < bal.P) {
            int b;
            if (bal.d == 1) b = c;
            else {
#if LF_FL_FASTDIV
              const int qk = bDiv(k, bal.mL, bal.sL);
              const int a = qk - bDiv(qk, bal.mD, bal.sD) * bal.d;
#else
              const int a = (k / bal.L) % bal.d;
#endif
              if (bal.dPow2) b = c ^ a;
              else { b = c + a; if (b >= G) b -= G; }
            }
            item = k * G + b;
          } else {
            if (k * G + c >= p.items) return false;
            const int j = k - bal.P;
            const int x = j * G + c;
            const int u = j * bal.E + (c < bal.E ? c : bal.E);
            const int v = x - u;
            const int D = (u < bal.HA ? u : bal.HA) + (v < bal.HB ? v : bal.HB);
            const bool heavy = (c < bal.E) ? (u < bal.HA) : (v < bal.HB);
            if (heavy) {
#if LF_FL_FASTDIV
              item = bal.P * G + D + nTrip * bDiv(D, bal.mQ, bal.sQ);
#else
              item = bal.P * G + D + nTrip * (D / nQuad);
#endif
            } else {
              const int rr = D + bal.totS - 1 - x;
#if LF_FL_FASTDIV
              item = bal.P * G + nQuad + rr + nQuad * bDiv(rr, bal.mT, bal.sT);
#else
              item = bal.P * G + nQuad + rr + nQuad * (rr / nTrip);
#endif
            }
          }
        } else {
#if LF_FL_FASTDIV
          const int b = (rotMode == 0) ? (int)blockIdx.x : st.fdG.rem((int)blockIdx.x + k * rotMode, G);
#else
          const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
#endif
          item = dynOn ? dynItem : (b + k * G);
          if (item >= p.items) return false;
        }
      } else {
#if LF_FL_FASTDIV
        const int b = (rotMode == 0) ? (int)blockIdx.x : st.fdG.rem((int)blockIdx.x + k * rotMode, G);
#else
        const int b = (rotMode == 0) ? (int)blockIdx.x : (((int)blockIdx.x + k * rotMode) % G);
#endif
        item = dynOn ? dynItem : (b + k * G);
        if (item >= p.items) return false;
      }
      int qi;
#if LF_FL_FASTDIV
      const int g = st.fdQ.div(item);
      qi = item - g * qtp;
      if (p.rowHeads) {
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else if (heads == 4) {
          row0 = (g >> 2) * 4; h = g & 3;
        } else {
          const int rg = st.fdH.div(g); h = g - rg * heads; row0 = rg * 4;
        }
      } else {
        if (heads == 4) {
          const int hi = (g >= 2 * rg4), r = g - hi * (2 * rg4), lo = (r >= rg4);
          h = 2 * hi + lo; row0 = (r - lo * rg4) * 4;
        } else {
          h = st.fdRg4.div(g); const int rg = g - h * rg4; row0 = rg * 4;
        }
      }
#else
      if (p.rowHeads) {
#if LF_FL_DIVFREE
        const unsigned gu = (unsigned)item / (unsigned)qtp;
        const int g = (int)gu;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else if (heads == 4) {
          row0 = (int)(gu >> 2) * 4; h = (int)(gu & 3u);
        } else {
          const int rg = (int)(gu / (unsigned)heads); h = g - rg * heads; row0 = rg * 4;
        }
#else
        const int g = item / qtp;
        qi = item - g * qtp;
        if (st.headPair && heads == 4) {
          const int hi = (g >= 2 * rg4), x = g - hi * (2 * rg4);
          row0 = 4 * (x >> 1); h = (hi << 1) + (x & 1);
        } else {
          const int rg = g / heads; h = g - rg * heads; row0 = rg * 4;
        }
#endif
      } else {
        const int hq = rg4 * qtp;
        h = item / hq; const int rem = item - h * hq, rg = rem / qtp;
        qi = rem - rg * qtp; row0 = rg * 4;
      }
#endif
      if constexpr (SPARSE && LF_FL8_SEER_ROT4) {
        if (qt1 == 16 && (G & 3) == 0)
          qi = (int)(((unsigned)qi - (unsigned)(row0 >> 2)) & 3u);
      }
      isTrip = (qi >= nQuad);
      q0 = (isTrip ? (nQuad * 4 + (qi - nQuad) * 3) : (qi * 4)) * BQ;
      return true;
      }
    }
  };
#if (LF_AF2_SP != 0 && LF_FL_SP_SEER != 0) || (LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0)
  using SpMaskT = uint64_t;
#else
  using SpMaskT = uint32_t;
#endif
  auto getItemMask = [&](int q0, int row0, int h, bool isTrip, bool isPair) -> SpMaskT {
    if constexpr (!SPARSE) { return ~(SpMaskT)0; }
    const uint32_t* buf = p.spBuf;
    const uint32_t spDiag = buf[1];
    const int qt0 = q0 >> 6;
#if LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0 && (LF_FL_SEER_JOINT || LF_FL_SEER_WIDE_JOINT)
    if (buf && heads <= 16 && tiles <= 64 && buf[0] == JointGroups::TAG &&
        buf[2] == (uint32_t)tiles && buf[3] == (uint32_t)heads) {
      const uint32_t g = (uint32_t)(row0 >> 2);
      const uint64_t* buf64 = reinterpret_cast<const uint64_t*>(buf + 16);
      const int idx = JointGroups::index(qt1, qt0, isTrip, (PAIR8 != 0) && isPair);
      const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
      uint64_t jm = (row0 < p.rows && (unsigned)idx < 64u)
          ? buf64[(((size_t)g * (size_t)heads + (size_t)h) << 6) + (size_t)idx]
          : fullM;
      jm &= fullM;
      if (__popcll(jm) < 3) { jm = (jm | 7ull) & fullM; }
      return (SpMaskT)jm;
    }
#endif
    const int nq = (PAIR8 && isPair) ? 2 : (isTrip ? 3 : 4);
    SpMaskT m = 0;
#if (LF_AF2_SP != 0 && LF_FL_SP_SEER != 0) || (LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0)
    if (buf[0] == 3u) {
      const uint32_t g = (uint32_t)(row0 >> 2);
      const uint64_t* buf64 = reinterpret_cast<const uint64_t*>(buf + 16);
      if (row0 < p.rows) {
        const uint64_t* base = buf64 + ((((size_t)g * (size_t)heads + (size_t)h) << 6) + (size_t)qt0);
#pragma unroll 1
        for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= base[i];
      }
      if constexpr (PAIR8 != 0) {
        if (isPair && row0 + 4 < p.rows) {
          const uint64_t* base2 = buf64 + (((((size_t)g + 1u) * (size_t)heads + (size_t)h) << 6) + (size_t)qt0);
#pragma unroll 1
          for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= base2[i];
        }
      }
    } else
#endif
#if LF_FL_SP_SEER != 0 || LF_FL_SP_QK
    if (buf[0] == 2u) {
      const uint32_t g = (uint32_t)(row0 >> 2);
      if (row0 < p.rows) {
        const uint32_t* base = buf + 16 + (((g * (uint32_t)heads + (uint32_t)h) << 5) + (uint32_t)qt0);
#pragma unroll 1
        for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= (SpMaskT)base[i];
      }
      if constexpr (PAIR8 != 0) {
        if (isPair && row0 + 4 < p.rows) {
          const uint32_t* base2 = buf + 16 + ((((g + 1u) * (uint32_t)heads + (uint32_t)h) << 5) + (uint32_t)qt0);
#pragma unroll 1
          for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= (SpMaskT)base2[i];
        }
      }
    } else
#endif
    {
      const uint32_t* base = buf + 16 + h * 32;
#pragma unroll 1
      for (int i = 0; i < nq && qt0 + i < qt1; ++i) m |= (SpMaskT)base[qt0 + i];
    }
    if (spDiag & 2u) {
      const int rt = row0 >> 6;
      if (rt < tiles) m |= ((SpMaskT)1 << rt);
      if (spDiag & 8u) { if (rt > 0) m |= ((SpMaskT)1 << (rt - 1)); if (rt + 1 < tiles) m |= ((SpMaskT)1 << (rt + 1)); }
      if constexpr (PAIR8 != 0) {
        if (isPair) {
          const int rt2 = (row0 + 4) >> 6;
          if (rt2 < tiles) m |= ((SpMaskT)1 << rt2);
          if (spDiag & 8u) { if (rt2 > 0) m |= ((SpMaskT)1 << (rt2 - 1)); if (rt2 + 1 < tiles) m |= ((SpMaskT)1 << (rt2 + 1)); }
        }
      }
    }
#if (LF_AF2_SP != 0 && LF_FL_SP_SEER != 0) || (LF_FL_SP_SEER != 0 && LF_FL8_SP_SEER_4K != 0)
    const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
    m &= fullM;
    if (__popcll(m) < 3) m = (m | 7ull) & fullM;
#else
    const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
    m &= fullM;
    if (__popc(m) < 3) m = (m | 7u) & fullM;
#endif
    return m;
  };
#if LF_FL_SP_128TILE != 0
  auto getItemMask128 = [&](int q0, int row0, int h, bool isTrip, bool isPair) -> sp128::Mask128 {
    if constexpr (!SPARSE) { return sp128::Mask128{~0ull, ~0ull}; }
    const uint32_t* buf = p.spBuf;
    const int qt0 = q0 >> 6;
    if (tiles >= sp128::MIN_TILES && tiles <= sp128::MAX_TILES) {
      const int nq = (PAIR8 && isPair) ? 2 : (isTrip ? 3 : 4);
      return sp128::readConsumerMask(buf, n, p.rows, heads, tiles, qt0, qt1, nq, row0, h, PAIR8 && isPair);
    }
    return sp128::Mask128{(uint64_t)getItemMask(q0, row0, h, isTrip, isPair), 0ull};
  };
#endif
  // LF_FL16_SEER_EARLY adapted for two query slots. Read the mask at
  // 1 and also send its first tile at 2. The slot metadata stays behind
  // qEmpty in both cases. The packed V implementation sets kvFirst to 0.
#ifndef LF_FL8_SEER_EARLY
#define LF_FL8_SEER_EARLY 0
#endif
  constexpr bool EARLY_MASK = SPARSE && (LF_FL8_SEER_EARLY != 0);
  constexpr bool EARLY_KV = SPARSE && (LF_FL8_SEER_EARLY >= 2);
  if (wg == 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    const int pTid = tid & 127;
    const bool hintQ = !fixedP8 && p.qHint >= 1;
    const bool hintB = !fixedP8 && p.qHint >= 2;
    uint64_t polQ = 0, polB = 0;
    if (hintQ) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polQ));
    if (hintB) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polB));
#if LF_FL8_3W
    if (use3w) {
      if (pTid == 0) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)(2 * BIAS_B) : (isTrip ? (uint32_t)(3 * BIAS_B) : (uint32_t)(4 * BIAS_B));
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          }
        }
      } else if (pTid == 32) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        constexpr uint32_t kv1Bytes = (uint32_t)K_BLK + V_TX;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t kvBytes = isPair ? (2u * kv1Bytes) : kv1Bytes;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, kvBytes);
            if constexpr (V8T == 2) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            } else if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
        }
      } else if (pTid == 64) {
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const int qs = (QSLOTS == 2) ? (k & 1) : 0;
          const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
          if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
          const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
          const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
          barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
          tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
          tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
          if constexpr (PAIR8) {
            if (isPair) {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
              tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
            } else {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
              if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
            }
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        }
      }
    } else if (pTid == 0) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      auto prodNext = [&](int k) -> bool {
        if constexpr (DYN_T) {
          if (dynOn) {
            dynItem = (int)atomicAdd(bal.ticket, 1u);
            if (itemAt(k, q0, row0, h, isTrip, isPair)) return true;
            const int qs = (QSLOTS == 2) ? (k & 1) : 0;
            const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
            if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
            spMeta[2 + qs] = 0x7fffffffu;   // sentinel: no item; completes qFull with no bytes
            barExpect(qFull + qs, 0u);
            return false;
          }
        }
        return itemAt(k, q0, row0, h, isTrip, isPair);
      };
      for (int k = 0; prodNext(k); ++k) {
        const uint32_t stgBytes = IS_P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 2 * (K_BLK + V_TX)) : (uint32_t)((isTrip ? 3 : 4) * BIAS_B + K_BLK + V_TX))
                                        : ((isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX);
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
          auto issueB = [&]() {
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          };
          if constexpr (V8T == 2) {
            constexpr bool biasFirstCand = !LF_AF2_ONLY_ON && QWG && !GATED && !SPARSE &&
                ((LAST == 16 && (LF_FL8_BIAS_FIRST & 1)) || (LAST == 32 && (LF_FL8_BIAS_FIRST & 2)));
            if constexpr (biasFirstCand) {
              const bool biasFirst = p.rowHeads && p.gatherE8;
              if (biasFirst) issueB();
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
              if (!biasFirst) issueB();
            } else {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
              issueB();
            }
          } else {
            issueB();
            if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
          ++u;
        };
        const int tStart = (!fixedP8 && !SPARSE && k > 0 && bal.kvFirst) ? (bal.kvFirst >= 2 ? 2 : 1) : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
#if LF_FL_SP_128TILE != 0
        sp128::Mask128 spRem{};
        if constexpr (EARLY_MASK) {
          spRem = getItemMask128(q0, row0, h, isTrip, isPair);
          if constexpr (EARLY_KV) {
            if constexpr (LAST < 64) { sp128::setTileBit(spRem, tiles - 1); }
            else if constexpr (MASK32) { if (((n - 1) & 63) < 48) { sp128::setTileBit(spRem, tiles - 1); } }
            if (k >= QSLOTS) {
              if (spRem.lo) issueKV(__ffsll((long long)spRem.lo) - 1);
              else if (spRem.hi) issueKV(64 + (__ffsll((long long)spRem.hi) - 1));
            }
          }
        }
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        if constexpr (DYN_T) { if (dynOn) spMeta[2 + qs] = (uint32_t)dynItem; }
        if constexpr (SPARSE) {
          if constexpr (!EARLY_MASK) { spRem = getItemMask128(q0, row0, h, isTrip, isPair); }
          if constexpr (LAST < 64) {
            if constexpr (!EARLY_KV) { sp128::setTileBit(spRem, tiles - 1); }
            spMeta[qs] = (uint32_t)(__popcll((unsigned long long)spRem.lo) + __popcll((unsigned long long)spRem.hi));
          } else {
            if constexpr (MASK32 && !EARLY_KV) { if (((n - 1) & 63) < 48) { sp128::setTileBit(spRem, tiles - 1); } }
            const uint32_t cnt = (uint32_t)(__popcll((unsigned long long)spRem.lo) + __popcll((unsigned long long)spRem.hi));
            const uint32_t lastBit = sp128::testTile(spRem, tiles - 1) ? 1u : 0u;
            spMeta[qs] = (cnt << 1) | lastBit;
          }
          // Count the full mask before removing the tile already issued.
          if constexpr (EARLY_KV) {
            if (k >= QSLOTS) {
              if (spRem.lo) spRem.lo &= spRem.lo - 1ull;
              else if (spRem.hi) spRem.hi &= spRem.hi - 1ull;
            }
          }
        }
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qHp = fixedP8 ? 0 : p.qHp;
        const int qC0 = qHp ? 0 : (h * D), qR0 = row0 + h * qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
        if constexpr (SPARSE) {
#pragma unroll 1
          for (uint64_t rem = spRem.lo; rem != 0; rem &= (rem - 1)) {
            issueKV(__ffsll((long long)rem) - 1);
          }
#pragma unroll 1
          for (uint64_t rem = spRem.hi; rem != 0; rem &= (rem - 1)) {
            issueKV(64 + (__ffsll((long long)rem) - 1));
          }
        } else {
#pragma unroll 1
          for (int t = tStart; t < tiles; ++t) {
            issueKV(t);
          }
        }
#else
        SpMaskT spRem = 0;
        if constexpr (EARLY_MASK) {
          spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (EARLY_KV) {
            if constexpr (LAST < 64) spRem |= ((SpMaskT)1 << (tiles - 1));
            else if constexpr (MASK32) { if (((n - 1) & 63) < 48) spRem |= ((SpMaskT)1 << (tiles - 1)); }
            if (k >= QSLOTS && spRem)
              issueKV(sizeof(SpMaskT) == 8 ? (__ffsll((long long)spRem) - 1) : (__ffs((int)spRem) - 1));
          }
        }
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        if constexpr (DYN_T) { if (dynOn) spMeta[2 + qs] = (uint32_t)dynItem; }
        if constexpr (SPARSE) {
          if constexpr (!EARLY_MASK) spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (LAST < 64) {
            if constexpr (!EARLY_KV) spRem |= ((SpMaskT)1 << (tiles - 1));
            spMeta[qs] = (uint32_t)(sizeof(SpMaskT) == 8 ? __popcll((unsigned long long)spRem) : __popc((unsigned)spRem));
          } else {
            if constexpr (MASK32 && !EARLY_KV) { if (((n - 1) & 63) < 48) spRem |= ((SpMaskT)1 << (tiles - 1)); }
            const uint32_t cnt = (uint32_t)(sizeof(SpMaskT) == 8 ? __popcll((unsigned long long)spRem) : __popc((unsigned)spRem));
            spMeta[qs] = (cnt << 1) | (uint32_t)((spRem >> (tiles - 1)) & (SpMaskT)1);
          }
          // Count the full mask before removing the tile already issued.
          if constexpr (EARLY_KV) {
            if (k >= QSLOTS) spRem &= spRem - 1;
          }
        }
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qHp = fixedP8 ? 0 : p.qHp;
        const int qC0 = qHp ? 0 : (h * D), qR0 = row0 + h * qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
        if constexpr (SPARSE) {
#pragma unroll 1
          for (SpMaskT rem = spRem; rem != 0; rem &= (rem - 1)) {
            issueKV(sizeof(SpMaskT) == 8 ? (__ffsll((long long)rem) - 1) : (__ffs((int)rem) - 1));
          }
        } else {
#pragma unroll 1
          for (int t = tStart; t < tiles; ++t) {
            issueKV(t);
          }
        }
#endif
      }
    }
#else
    auto runProd1w = [&]() __attribute__((always_inline)) {
      uint32_t u = 0;
      int q0, row0, h; bool isTrip, isPair;
      auto prodNext = [&](int k) -> bool {
        if constexpr (DYN_T) {
          if (dynOn) {
            dynItem = (int)atomicAdd(bal.ticket, 1u);
            if (itemAt(k, q0, row0, h, isTrip, isPair)) return true;
            const int qs = (QSLOTS == 2) ? (k & 1) : 0;
            const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
            if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
            spMeta[2 + qs] = 0x7fffffffu;   // sentinel: no item; completes qFull with no bytes
            barExpect(qFull + qs, 0u);
            return false;
          }
        }
        return itemAt(k, q0, row0, h, isTrip, isPair);
      };
      for (int k = 0; prodNext(k); ++k) {
        const uint32_t stgBytes = IS_P8 ? (isPair ? (uint32_t)(2 * BIAS_B + 2 * (K_BLK + V_TX)) : (uint32_t)((isTrip ? 3 : 4) * BIAS_B + K_BLK + V_TX))
                                        : ((isTrip ? (uint32_t)(STG - BIAS_B) : (uint32_t)STG) - (uint32_t)V_BLK + V_TX);
        auto issueKV = [&](int t) {
          const int s = (int)(u % NST);
          if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
          const uint32_t st = su(smem) + (uint32_t)s * STG;
          barExpect(full + s, stgBytes);
          auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
          auto issueB = [&]() {
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          };
          if constexpr (V8T == 2) {
            constexpr bool biasFirstCand = !LF_AF2_ONLY_ON && QWG && !GATED && !SPARSE &&
                ((LAST == 16 && (LF_FL8_BIAS_FIRST & 1)) || (LAST == 32 && (LF_FL8_BIAS_FIRST & 2)));
            if constexpr (biasFirstCand) {
              const bool biasFirst = p.rowHeads && p.gatherE8;
              if (biasFirst) issueB();
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
              if (!biasFirst) issueB();
            } else {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
              issueB();
            }
          } else {
            issueB();
            if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
          ++u;
        };
        const int tStart = (!fixedP8 && !SPARSE && k > 0 && bal.kvFirst) ? (bal.kvFirst >= 2 ? 2 : 1) : 0;
        for (int t = 0; t < tStart; ++t) issueKV(t);
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
#if LF_FL_SP_128TILE != 0
        sp128::Mask128 spRem{};
        if constexpr (EARLY_MASK) {
          spRem = getItemMask128(q0, row0, h, isTrip, isPair);
          if constexpr (EARLY_KV) {
            if constexpr (LAST < 64) { sp128::setTileBit(spRem, tiles - 1); }
            else if constexpr (MASK32) { if (((n - 1) & 63) < 48) { sp128::setTileBit(spRem, tiles - 1); } }
            if (k >= QSLOTS) {
              if (spRem.lo) issueKV(__ffsll((long long)spRem.lo) - 1);
              else if (spRem.hi) issueKV(64 + (__ffsll((long long)spRem.hi) - 1));
            }
          }
        }
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        if constexpr (DYN_T) { if (dynOn) spMeta[2 + qs] = (uint32_t)dynItem; }
        if constexpr (SPARSE) {
          if constexpr (!EARLY_MASK) { spRem = getItemMask128(q0, row0, h, isTrip, isPair); }
          if constexpr (LAST < 64) {
            // Pinning the partial physical last tile keeps LAST < 64 on one dense-shaped consumer loop (eliminates
            // branch duplication & stack spills while beating the old two-path consumer even with the extra tail tile).
            if constexpr (!EARLY_KV) { sp128::setTileBit(spRem, tiles - 1); }
            spMeta[qs] = (uint32_t)(__popcll((unsigned long long)spRem.lo) + __popcll((unsigned long long)spRem.hi));
          } else {
            if constexpr (MASK32 && !EARLY_KV) { if (((n - 1) & 63) < 48) { sp128::setTileBit(spRem, tiles - 1); } }
            const uint32_t cnt = (uint32_t)(__popcll((unsigned long long)spRem.lo) + __popcll((unsigned long long)spRem.hi));
            const uint32_t lastBit = sp128::testTile(spRem, tiles - 1) ? 1u : 0u;
            spMeta[qs] = (cnt << 1) | lastBit;
          }
          // Count the full mask before removing the tile already issued.
          if constexpr (EARLY_KV) {
            if (k >= QSLOTS) {
              if (spRem.lo) spRem.lo &= spRem.lo - 1ull;
              else if (spRem.hi) spRem.hi &= spRem.hi - 1ull;
            }
          }
        }
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qHp = fixedP8 ? 0 : p.qHp;
        const int qC0 = qHp ? 0 : (h * D), qR0 = row0 + h * qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
        if constexpr (SPARSE) {
#pragma unroll 1
          for (uint64_t rem = spRem.lo; rem != 0; rem &= (rem - 1)) {
            issueKV(__ffsll((long long)rem) - 1);
          }
#pragma unroll 1
          for (uint64_t rem = spRem.hi; rem != 0; rem &= (rem - 1)) {
            issueKV(64 + (__ffsll((long long)rem) - 1));
          }
        } else {
#pragma unroll 1
          for (int t = tStart; t < tiles; ++t) {
            issueKV(t);
          }
        }
#else
        SpMaskT spRem = 0;
        if constexpr (EARLY_MASK) {
          spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (EARLY_KV) {
            if constexpr (LAST < 64) spRem |= ((SpMaskT)1 << (tiles - 1));
            else if constexpr (MASK32) { if (((n - 1) & 63) < 48) spRem |= ((SpMaskT)1 << (tiles - 1)); }
            if (k >= QSLOTS && spRem)
              issueKV(sizeof(SpMaskT) == 8 ? (__ffsll((long long)spRem) - 1) : (__ffs((int)spRem) - 1));
          }
        }
        if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
        if constexpr (DYN_T) { if (dynOn) spMeta[2 + qs] = (uint32_t)dynItem; }
        if constexpr (SPARSE) {
          if constexpr (!EARLY_MASK) spRem = getItemMask(q0, row0, h, isTrip, isPair);
          if constexpr (LAST < 64) {
            // Pinning the partial physical last tile keeps LAST < 64 on one dense-shaped consumer loop (eliminates
            // branch duplication & stack spills while beating the old two-path consumer even with the extra tail tile).
            if constexpr (!EARLY_KV) spRem |= ((SpMaskT)1 << (tiles - 1));
            spMeta[qs] = (uint32_t)(sizeof(SpMaskT) == 8 ? __popcll((unsigned long long)spRem) : __popc((unsigned)spRem));
          } else {
            if constexpr (MASK32 && !EARLY_KV) { if (((n - 1) & 63) < 48) spRem |= ((SpMaskT)1 << (tiles - 1)); }
            const uint32_t cnt = (uint32_t)(sizeof(SpMaskT) == 8 ? __popcll((unsigned long long)spRem) : __popc((unsigned)spRem));
            spMeta[qs] = (cnt << 1) | (uint32_t)((spRem >> (tiles - 1)) & (SpMaskT)1);
          }
          // Count the full mask before removing the tile already issued.
          if constexpr (EARLY_KV) {
            if (k >= QSLOTS) spRem &= spRem - 1;
          }
        }
        const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
        const int qHp = fixedP8 ? 0 : p.qHp;
        const int qC0 = qHp ? 0 : (h * D), qR0 = row0 + h * qHp;
        barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
        tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
        tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
        if constexpr (PAIR8) {
          if (isPair) {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
            tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        } else {
          tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
          if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
        }
        if constexpr (SPARSE) {
#pragma unroll 1
          for (SpMaskT rem = spRem; rem != 0; rem &= (rem - 1)) {
            issueKV(sizeof(SpMaskT) == 8 ? (__ffsll((long long)rem) - 1) : (__ffs((int)rem) - 1));
          }
        } else {
#pragma unroll 1
          for (int t = tStart; t < tiles; ++t) {
            issueKV(t);
          }
        }
#endif
      }
    };
    if constexpr (COMPILE_3W) {
    if (use3w) {
      if (pTid == 0) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t bBytes = isPair ? (uint32_t)(2 * BIAS_B) : (isTrip ? (uint32_t)(3 * BIAS_B) : (uint32_t)(4 * BIAS_B));
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, bBytes);
            auto tmaB = [&](uint32_t d, int qc) { if constexpr (BIAS_T) tma3H(hintB, polB, d, &p.mb, full + s, qc, t * BK, h); else tma3H(hintB, polB, d, &p.mb, full + s, t * BK, qc, h); };
            tmaB(st,              q0);
            tmaB(st + BIAS_B,     q0 + BQ);
            if (!isPair) {
              tmaB(st + 2 * BIAS_B, q0 + 2 * BQ);
              if (!isTrip) tmaB(st + 3 * BIAS_B, q0 + 3 * BQ);
            }
          }
        }
      } else if (pTid == 32) {
        uint32_t u = 0;
        int q0, row0, h; bool isTrip, isPair;
        constexpr uint32_t kv1Bytes = (uint32_t)K_BLK + V_TX;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const uint32_t kvBytes = isPair ? (2u * kv1Bytes) : kv1Bytes;
#pragma unroll 1
          for (int t = 0; t < tiles; ++t, ++u) {
            const int s = (int)(u % NST);
            if (u >= NST) { barWait(empty + s, ((u / NST) - 1u) & 1u); if constexpr (LF_FL8_4X4_OPT && V8T == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
            const uint32_t st = su(smem) + (uint32_t)s * STG;
            barExpect(full + s, kvBytes);
            if constexpr (V8T == 2) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * KVH + h) * 128, (row0 >> 2) + 1); }
            } else if (V8T == 0 && p.pv8tPack) {
              tma3(st + KV0_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, row0 >> 2);
              if constexpr (PAIR8) { if (isPair) tma3(st + KV1_OFF, &p.mg, full + s, 0, (t * 4 + h) * 192, (row0 >> 2) + 1); }
            } else {
              tma3(st + KV0_OFF, &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0);
              if constexpr (V8T == 1) {
#pragma unroll
                for (int r = 0; r < 4; ++r) tma3(st + KV0_OFF + K_BLK + r * V_ROW, &p.mg, full + s, 0, t * 128 + h * D, row0 + r);
              } else {
                tma3(st + KV0_OFF + K_BLK, &p.mq, full + s, 2 * Wd + h*D, t * BK, row0);
                if constexpr (PAIR8) {
                  if (isPair) {
                    tma3(st + KV1_OFF,         &p.mk8, full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                    tma3(st + KV1_OFF + K_BLK, &p.mq,  full + s, 2 * Wd + h*D, t * BK, row0 + 4);
                  }
                }
              }
            }
          }
        }
      } else if (pTid == 64) {
        int q0, row0, h; bool isTrip, isPair;
        for (int k = 0; itemAt(k, q0, row0, h, isTrip, isPair); ++k) {
          const int qs = (QSLOTS == 2) ? (k & 1) : 0;
          const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
          if (k >= QSLOTS) barWait(qEmpty + qs, qPh ^ 1u);
          const uint32_t qDst = su(smem) + O_Q + (uint32_t)qs * Q_QUAD;
          const int qC0 = p.qHp ? 0 : (h * D), qR0 = row0 + h * p.qHp;
          barExpect(qFull + qs, isTrip ? (uint32_t)(3 * Q_TILE) : (uint32_t)Q_QUAD);
          tma3H(hintQ, polQ, qDst,              &p.mq8, qFull + qs, qC0, q0,          qR0);
          tma3H(hintQ, polQ, qDst + Q_TILE,     &p.mq8, qFull + qs, qC0, q0 + BQ,     qR0);
          if constexpr (PAIR8) {
            if (isPair) {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0,      qR0 + 4);
              tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + BQ, qR0 + 4);
            } else {
              tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
              if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
            }
          } else {
            tma3H(hintQ, polQ, qDst + 2 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 2 * BQ, qR0);
            if (!isTrip) tma3H(hintQ, polQ, qDst + 3 * Q_TILE, &p.mq8, qFull + qs, qC0, q0 + 3 * BQ, qR0);
          }
        }
      }
    } else if (pTid == 0) {
      runProd1w();
    }
    } else if (pTid == 0) {
      runProd1w();
    }
#endif
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
  const int warp = (tid >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const uint32_t smBase = su(smem);
  uint32_t bBase0, bBase1, bBase2, bBase3;
  constexpr bool BS3_8D = PAIR8 && QWG && (V8T == 0) && !APPROX;
  if constexpr (BIAS_T) {
    const int trow = ((lane & 16) >> 1) + (lane & 7);
    const int tcol = warp * 2 + ((lane >> 3) & 1);
    bBase0 = smBase + ((uint32_t)trow * 128u + (((uint32_t)tcol ^ ((uint32_t)lane & 7u)) << 4));
    bBase1 = BS3_8D ? 0u : (bBase0 + 2048u);
    bBase2 = BS3_8D ? 0u : (bBase0 + 4096u);
    bBase3 = BS3_8D ? 0u : (bBase0 + 6144u);
  } else {
    const int brow = warp * 16 + (lane & 15), bkb = lane >> 4;
    bBase0 = smBase + ((uint32_t)brow * 128u + (((uint32_t)(0 + bkb) ^ ((uint32_t)brow & 7u)) << 4));
    bBase1 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(2 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase2 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(4 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
    bBase3 = BS3_8D ? 0u : (smBase + ((uint32_t)brow * 128u + (((uint32_t)(6 + bkb) ^ ((uint32_t)brow & 7u)) << 4)));
  }
  const uint32_t q0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wg * 2048u, 0);
  const uint32_t q1Addr = q0Addr + Q_TILE, q2Addr = q0Addr + 2u * Q_TILE, q3Addr = q0Addr + 3u * Q_TILE;
  const uint32_t k0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + wg * 2048u), 0);
  const uint32_t v0Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK + wg * (uint32_t)((V8T == 2) ? 512 : V_ROW)), 0);
  const uint32_t kd0Lo = (uint32_t)desc32(k0Stage);
  const uint32_t startBaseS = __shfl_sync(~0u, (v0Stage >> 4) + ((su(smem + O_ONES) - v0Stage) << 12), 0);
  const uint32_t k1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + wg * 2048u), 0);
  const uint32_t v1Stage = __shfl_sync(~0u, smBase + (uint32_t)(KV1_OFF + K_BLK + wg * (uint32_t)((V8T == 2) ? 512 : V_ROW)), 0);
  const uint32_t kd1Lo = (uint32_t)desc32(k1Stage);
  const uint32_t startBaseS1 = __shfl_sync(~0u, (v1Stage >> 4) + ((su(smem + O_ONES) - v1Stage) << 12), 0);
  const uint32_t startStepS = ((uint32_t)STG >> 4) - ((uint32_t)STG << 12);
  const uint64_t qd0Base = desc32(q0Addr), qd1Base = desc32(q1Addr), qd2Base = desc32(q2Addr), qd3Base = desc32(q3Addr);
  auto doPV = [&](auto cwTag, auto firstTag, auto preTqTag, auto noComTag, int curS, uint32_t (&S)[16], PVAcc4x4& acc,
                  __half2& peaks, __half2& thresh, uint32_t& bFold, uint32_t& ovfMask, uint32_t ovfBitLo, uint32_t (&nextS)[16], uint32_t sBase = 0u, int preTq = -1) {
    constexpr int CW = decltype(cwTag)::value;
    constexpr bool FIRST = decltype(firstTag)::value;
    constexpr int PRE_TQ = decltype(preTqTag)::value;
    if constexpr (V8T > 0) {
      constexpr bool NO_COM = decltype(noComTag)::value;
      const uint32_t v8 = v0Stage + (uint32_t)curS * STG;
      const uint64_t vd0 = (V8T == 2) ? desc64_2048(v8) : desc64(v8);
      softmaxPV8_4x4<E5, CW, FIRST, (V8T == 2), PRE_TQ, STG, NO_COM, BIAS_T>(S, acc, thresh, bFold, ovfMask, ovfBitLo, vd0, nextS, curS, bBase0, bBase1, bBase2, bBase3);
    } else {
      softmaxPV_4x4<CW, FIRST, APPROX, true, PRE_TQ, STG, BIAS_T>(curS, sBase ? sBase : startBaseS, startStepS, S, acc, peaks, thresh, bFold, ovfMask, ovfBitLo, nextS, bBase0, bBase1, bBase2, bBase3, preTq >= 0 ? preTq : PRE_TQ);
    }
  };
  uint32_t u = 0;
  int q0, row0, h; bool isTrip, isPair;
  auto consNext = [&](int k) -> bool {
    if constexpr (DYN_T) {
      if (dynOn) {
        const int qs = (QSLOTS == 2) ? (k & 1) : 0;
        const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
        barWait(qFull + qs, qPh);
        dynItem = (int)rdSpMeta(2 + qs);
      }
    }
    return itemAt(k, q0, row0, h, isTrip, isPair);
  };
  for (int k = 0; consNext(k); ++k) {
    const int qs = (QSLOTS == 2) ? (k & 1) : 0;
    const uint32_t qPh = (QSLOTS == 2) ? ((uint32_t)(k >> 1) & 1u) : ((uint32_t)k & 1u);
    const uint64_t qOff = (uint64_t)((uint32_t)qs * (Q_QUAD >> 4));
    const uint64_t qd0 = qd0Base + qOff, qd1 = qd1Base + qOff, qd2 = qd2Base + qOff, qd3 = qd3Base + qOff;
    barWait(qFull + qs, qPh);
    if (PAIR8 != 1 && isTrip) {
      if constexpr (QWG && V8T == 2 && ONE_FENCE && LF_FL8_4X4_OPT) {
        const int wgU = wg;
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
        const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
        const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
        constexpr uint32_t V8_RSTEP = 512u;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t bias8[8], carry[16], next[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasLo8_4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, bBase1, bias8);
        loadBiasHi8_4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase2, bBase3, carry);
        copyBiasLo8_4x4<64>(bias8, carry);
        issueQK8_4x4<64, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry);
        wgWait0(); fenceR(carry);
#define STEP3_8_BS1F(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
          softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, true, STG, true, BIAS_T, true, MASK8, MASK32>(T_IDX, tqA, curS, n, tig, bBase2, bBase3, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), next); \
          issueQK8_4x4<CW, STG, true>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, next); \
          wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
          softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, true, STG, true, BIAS_T, false, MASK8, MASK32>(T_IDX, 1, curS, n, tig, bBase2, bBase3, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry, bBase0, bBase1); \
          issueQK8_4x4<CW, STG, true>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
          if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); } \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            softmaxPV8_4x4_qwg_next<E5, CW, NW, FIRST, NLAST, true, STG, BIAS_T, MASK8, MASK32>((T_IDX) + 1, tqA, nxtS, nxtPh, full, n, tig, bBase0, bBase1, bBase2, bBase3, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), next); \
            issueQK8_4x4<NW, STG, true>(nxtS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, next); \
            wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            for (int i = 0; i < 16; ++i) carry[i] = next[i]; \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            softmaxPV8_4x4<E5, CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), next, curS, bBase0, bBase1, bBase2, bBase3); \
            wgWait0(); fenceR(carry); a2.fence(); \
            if constexpr (LAST == 32 || LAST == 64) { ovfMask |= pinRow(carry[LAST / 8 - 1], 32u); } \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        if constexpr (SPARSE && LAST == 64) {
          const uint32_t spM = __shfl_sync(~0u, rdSpMeta(qs), 0);
          const int spMid = (int)(spM >> 1) - 2;
          u += (spM >> 1);
          STEP3_8_BS1F(0, true, 64, false, true, 64, false);
#pragma unroll 1
          for (int it = 1; it < spMid; ++it) {
            STEP3_8_BS1F(it, false, 64, false, true, 64, false);
          }
          const int tEnd = (spM & 1u) ? (tiles - 1) : 0;
          STEP3_8_BS1F(tEnd - 1, false, 64, false, true, LAST, true);
          STEP3_8_BS1F(tEnd,     false, LAST, true, false, LAST, true);
        } else if constexpr (SPARSE) {
          const int spSteps = __shfl_sync(~0u, (int)rdSpMeta(qs), 0);
          u += (uint32_t)spSteps;
          STEP3_8_BS1F(0, true, 64, false, true, 64, false);
#pragma unroll 1
          for (int it = 1; it < spSteps - 2; ++it) {
            STEP3_8_BS1F(it, false, 64, false, true, 64, false);
          }
          STEP3_8_BS1F(tiles - 2, false, 64, false, true, LAST, true);
          STEP3_8_BS1F(tiles - 1, false, LAST, true, false, LAST, true);
        } else {
          STEP3_8_BS1F(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
          for (int t = 1; t < tiles - 2; ++t, ++u) {
            STEP3_8_BS1F(t, false, 64, false, true, 64, false);
          }
          STEP3_8_BS1F(tiles - 2, false, 64, false, true, LAST, true); ++u;
          STEP3_8_BS1F(tiles - 1, false, LAST, true, false, LAST, true); ++u;
        }
#undef STEP3_8_BS1F
        const GPre4x4 gpre0_0 = gatePre4x4<true, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre0_1 = gatePre4x4<true, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre0_2 = gatePre4x4<true, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        const VCorr4x4 vcPre0 = vcorrPre4x4<true>(p, h, tig);
#if LF_FL8_EPILOGUE_OPT
#define EMIT_OUT0(GE8) do { \
          uint32_t bad0 = 0u; \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre0_0, &vcPre0, &bad0); \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre0_1, &vcPre0, &bad0); \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre0_2, &vcPre0, &bad0); \
          if ((bad0 & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); } \
        } while (0)
#else
#define EMIT_OUT0(GE8) do { \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre0_0, &vcPre0); \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre0_1, &vcPre0); \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre0_2, &vcPre0); \
        } while (0)
#endif
        if constexpr (!CAN_GATHER_E8 || GE8 == 0) {
          EMIT_OUT0(false);
        } else if constexpr (GE8 == 1) {
          EMIT_OUT0(true);
        } else {
          if (p.gatherE8) { EMIT_OUT0(true); } else { EMIT_OUT0(false); }
        }
#undef EMIT_OUT0
      } else if constexpr (QWG && V8T == 2 && !ONE_FENCE) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD, 0);
        const uint32_t qA0Addr = qSlot + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u;
        const uint32_t qBAddr  = qSlot + Q_TILE + (uint32_t)wgU * 2048u;
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase0  = __shfl_sync(~0u, smBase + (uint32_t)(KV0_OFF + K_BLK), 0);
        constexpr uint32_t V8_RSTEP = 512u;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile = desc64_2048(vBase0 + (uint32_t)curS * STG); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV8_4x4<E5, CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile + (uint64_t)rA0 * (V8_RSTEP >> 4), biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV8_4x4<E5, CW, FIRST, true, 0, STG, false, BIAS_T>(biasA, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(rA0 + 1) * (V8_RSTEP >> 4), carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T, false, MASK32>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
          softmaxPV8_4x4<E5, CW, FIRST, true, 0, STG, false, BIAS_T>(carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + (uint64_t)wgU * (V8_RSTEP >> 4), biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T, false, MASK32>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8_BS
        const GPre4x4 gpre1_0 = gatePre4x4<true, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre1_1 = gatePre4x4<true, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre1_2 = gatePre4x4<true, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        const VCorr4x4 vcPre1 = vcorrPre4x4<true>(p, h, tig);
#if LF_FL8_EPILOGUE_OPT
#define EMIT_OUT1(GE8) do { \
          uint32_t bad1 = 0u; \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre1_0, &vcPre1, &bad1); \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre1_1, &vcPre1, &bad1); \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre1_2, &vcPre1, &bad1); \
          if ((bad1 & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); } \
        } while (0)
#else
#define EMIT_OUT1(GE8) do { \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre1_0, &vcPre1); \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre1_1, &vcPre1); \
          writeOut4x4<true, true, (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre1_2, &vcPre1); \
        } while (0)
#endif
        if constexpr (!CAN_GATHER_E8 || GE8 == 0) {
          EMIT_OUT1(false);
        } else if constexpr (GE8 == 1) {
          EMIT_OUT1(true);
        } else {
          if (p.gatherE8) { EMIT_OUT1(true); } else { EMIT_OUT1(false); }
        }
#undef EMIT_OUT1
      } else if constexpr (BS3_8D) {
        const int wgU = __shfl_sync(~0u, wg, 0);
        const int tqA = (wgU < 2) ? 0 : 2, rA0 = (wgU & 1) * 2;
        const uint32_t qA0Addr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)tqA * Q_TILE + (uint32_t)rA0 * 2048u, 0);
        const uint32_t qBAddr  = __shfl_sync(~0u, smBase + O_Q + Q_TILE + (uint32_t)wgU * 2048u, 0);
        const uint32_t kBase0  = __shfl_sync(~0u, smBase + (uint32_t)KV0_OFF, 0);
        const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
        constexpr uint32_t KD_RSTEP = 2048u >> 4;
        const uint32_t vBase3  = kBase0 + K_BLK + 3u * 4096u;
        const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
        constexpr uint64_t V_RPOS8 = 0x00ffff00ull;
        PVAcc4x4 a0{}, a1{}, a2{};
        __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f), peaks2 = __float2half2_rn(-65504.f);
        __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
        uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
        uint32_t biasA[16], carry[16];
        int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
        barWait(full + curS, curPh);
        loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, tqA, curS, n, tig, bBase0, biasA);
#define STEP3_8D_BS(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
          const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
          copyBias4x4<CW>(biasA, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)rA0 * KD_RSTEP, qA0Addr, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)(rA0 + 1) * KD_RSTEP, qA0Addr + 2048u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - rA0) * V_RPOS8, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, biasA); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(biasA); \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(2 - rA0) * V_RPOS8, biasA, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, 1, curS, n, tig, bBase0, carry); \
          issueQK8_4x4<CW, STG, false>(curS, kdBase0 + (uint32_t)wgU * KD_RSTEP, qBAddr, carry); \
          wgWait0(); fenceR(biasA); a1.fence(); fenceR(carry); \
          if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
          softmaxPV_4x4_vd<CW, FIRST, false, 1, 0, STG, BIAS_T>(curS, vdTile3 + (uint64_t)(3 - wgU) * V_RPOS8, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, biasA); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, tqA, nxtS, n, tig, bBase0, biasA); \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(carry); a2.fence(); \
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } while (0)
        STEP3_8D_BS(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8D_BS(t, false, 64, false, true, 64, false);
        }
        STEP3_8D_BS(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8D_BS(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP3_8D_BS
        const GPre4x4 gpre2_0 = gatePre4x4<false, GATED>(p, row0, rA0, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre2_1 = gatePre4x4<false, GATED>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig);
        const GPre4x4 gpre2_2 = gatePre4x4<false, GATED>(p, row0, wgU, h, q0 + BQ, warp, g, tig);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, rA0,     h, q0 + tqA * BQ, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre2_0);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, rA0 + 1, h, q0 + tqA * BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre2_1);
        writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, row0, wgU,     h, q0 + BQ,       warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre2_2);
      } else {
      PVAcc4x4 a0{}, a1{}, a2{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, false, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP3_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (V8T > 0) && !(CLAST); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 1>{}, std::bool_constant<OF>{}, curS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T, MASK32>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 2>{}, std::bool_constant<OF>{}, curS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T, MASK32>(2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 0>{}, std::false_type{}, curS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, false, false, BIAS_T, MASK32>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, next); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(next); \
          for (int i = 0; i < 16; ++i) { carry[i] = next[i]; } \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
#if LF_AF2_SEER8_ON || (LF_AF2_SP != 0 && LF_FL_SP_SEER != 0) || LF_FL_SP_128TILE != 0
      if constexpr (SPARSE && LAST == 64) {
        const uint32_t spM = __shfl_sync(~0u, rdSpMeta(qs), 0);
        const int spMid = (int)(spM >> 1) - 2;
        u += (spM >> 1);
        STEP3_8(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spMid; ++it) {
          STEP3_8(it, false, 64, false, true, 64, false);
        }
        const int tEnd = (spM & 1u) ? (tiles - 1) : 0;
        STEP3_8(tEnd - 1, false, 64, false, true, LAST, true);
        STEP3_8(tEnd,     false, LAST, true, false, LAST, true);
      } else if constexpr (SPARSE) {
        const int spSteps = __shfl_sync(~0u, (int)rdSpMeta(qs), 0);
        u += (uint32_t)spSteps;
        STEP3_8(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spSteps - 2; ++it) {
          STEP3_8(it, false, 64, false, true, 64, false);
        }
        STEP3_8(tiles - 2, false, 64, false, true, LAST, true);
        STEP3_8(tiles - 1, false, LAST, true, false, LAST, true);
      } else
#endif
      {
        STEP3_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP3_8(t, false, 64, false, true, 64, false);
        }
        STEP3_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP3_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
      }
#undef STEP3_8
      const GPre4x4 gpre3_0 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0, warp, g, tig);
      const GPre4x4 gpre3_1 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + BQ, warp, g, tig);
      const GPre4x4 gpre3_2 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig);
      const VCorr4x4 vcPre3 = vcorrPre4x4<(V8T == 2)>(p, h, tig);
#if LF_FL8_EPILOGUE_OPT
#define EMIT_OUT3(GE8) do { \
        uint32_t bad3 = 0u; \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre3_0, &vcPre3, &bad3); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre3_1, &vcPre3, &bad3); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre3_2, &vcPre3, &bad3); \
        if ((bad3 & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); } \
      } while (0)
#else
#define EMIT_OUT3(GE8) do { \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre3_0, &vcPre3); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre3_1, &vcPre3); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + 2 * BQ, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre3_2, &vcPre3); \
      } while (0)
#endif
      if constexpr (!CAN_GATHER_E8 || GE8 == 0) {
        EMIT_OUT3(false);
      } else if constexpr (GE8 == 1) {
        EMIT_OUT3(true);
      } else {
        if (p.gatherE8) { EMIT_OUT3(true); } else { EMIT_OUT3(false); }
      }
#undef EMIT_OUT3
      }
    } else if constexpr (QWG && V8T > 0) {
      const int bSlot = LF_FL8_4X4_OPT ? __shfl_sync(~0u, (PAIR8 && isPair) ? (wg & 1) : wg, 0) : ((PAIR8 && isPair) ? (wg & 1) : wg);
      const uint32_t kvOff = LF_FL8_4X4_OPT ? __shfl_sync(~0u, (PAIR8 && isPair && wg >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF, 0) : ((PAIR8 && isPair && wg >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF);
      const uint32_t outRowQPack = LF_FL8_4X4_OPT ? __shfl_sync(~0u, ((uint32_t)(row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0)) << 16) | (uint32_t)(q0 + bSlot * BQ), 0) : 0u;
      const uint32_t qWgSlot = __shfl_sync(~0u, smBase + O_Q + (uint32_t)qs * Q_QUAD + (uint32_t)wg * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase0 = __shfl_sync(~0u, smBase + kvOff + K_BLK, 0);
      constexpr uint32_t V8_RSTEP = (V8T == 2) ? 512u : (uint32_t)V_ROW;
      if constexpr (GSTAGE) {   // the item's whole gate tile, hidden under the K loop
        // outRowQPack is 0 when LF_FL8_4X4_OPT is off: take the same fallback writeOut takes (KITE)
        const int gRow = LF_FL8_4X4_OPT ? (int)(outRowQPack >> 16) : (row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0));
        const int gQ = LF_FL8_4X4_OPT ? (int)(outRowQPack & 0xffffu) : (q0 + bSlot * BQ);
        const size_t W8g = (size_t)p.heads * 32;
#if (defined(LF_FL8_4X4_HOT) || defined(LF_FL8_4X4_GATED_HOT)) && LF_FL8_GATE_L2
        if constexpr (!SPARSE) {
          // The packed Q/G allocation also backs the Q tensor map. Each
          // head starts on a 32-byte boundary relative to that aligned base.
          // Two lanes copy one head. The two half-warps fill opposite sides
          // in the same [row][side][thread][8] layout the consumer reads.
          static_assert(O_GSM % 16 == 0);
          const int i = gQ + warp * 16 + (lane >> 1);
          const uint32_t dst0 = su(smem + O_GSM) + 8u * (tid & ~31)
                              + 4096u * (lane >> 4) + 16u * (lane & 15);
          const size_t stride = (size_t)p.n * 2 * W8g;
          const size_t base = (size_t)gRow * stride + (2 * i + 1) * W8g + 32 * h + 16 * (lane & 1);
          // A slot may have been read by another lane of this warp.
          __syncwarp();
#pragma unroll
          for (int a = 0; a < 4; ++a) {
            const bool on = gRow + a < p.rows && i < p.n;
            const uint8_t* src = p.gate8 + (on ? base + a * stride : 0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dst0 + a * 8192u), "l"(src), "r"(on ? 16 : 0) : "memory");
          }
        } else
#endif
        {
#pragma unroll
          for (int a = 0; a < 4; ++a) {
#pragma unroll
            for (int side = 0; side < 2; ++side) {
              const int i = gQ + warp * 16 + side * 8 + g;
              const bool on = (gRow + a < p.rows) && (i < p.n);
              const uint8_t* src = p.gate8 + ((size_t)(gRow + a) * p.n + i) * 2 * W8g + W8g + h * 32 + tig * 8;
              const uint32_t dst = su(smem + O_GSM) + (uint32_t)(8 * ((2 * a + side) * 512 + tid));
              asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                           :: "r"(dst), "l"(src), "r"(on ? 8 : 0) : "memory");
            }
          }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      }
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 thresh0 = __float2half2_rn(-65504.f);
      __half2 thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f);
      __half2 thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias8[8], carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      loadBiasLo8_4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, bBase1, bias8);
      seedBiasHi8_4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry);
      issueQK8_4x4<64, STG, false>(curS, kdBase0, qWgSlot, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (LF_FL8_4X4_OPT ? true : !(CLAST)); \
        const uint64_t vdTile = (V8T == 2) ? desc64_2048(vBase0 + (uint32_t)curS * STG) : desc64(vBase0 + (uint32_t)curS * STG); \
        softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T, true, MASK8, MASK32>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry, a0, thresh0, bFold0, ovfMask, 1u, vdTile, next); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + KD_RSTEP, qWgSlot + 2048u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T, true, MASK8, MASK32>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, next, a1, thresh1, bFold1, ovfMask, 4u, vdTile + (uint64_t)(V8_RSTEP >> 4), carry); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + 2u * KD_RSTEP, qWgSlot + 4096u, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        softmaxPV8_4x4_qwg<E5, CW, FIRST, CLAST, (V8T == 2), STG, OF, BIAS_T, true, MASK8, MASK32>(T_IDX, bSlot, curS, n, tig, bBase2, bBase3, bias8, carry, a2, thresh2, bFold2, ovfMask, 16u, vdTile + 2ull * (uint64_t)(V8_RSTEP >> 4), next); \
        issueQK8_4x4<CW, STG, OF>(curS, kdBase0 + 3u * KD_RSTEP, qWgSlot + 6144u, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { __syncwarp(); if (lane == 0) barArrive(qEmpty + qs); } \
        if constexpr (OF && HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          softmaxPV8_4x4_qwg_next<E5, CW, NW, FIRST, NLAST, (V8T == 2), STG, BIAS_T, MASK8, MASK32>((T_IDX) + 1, bSlot, nxtS, nxtPh, full, n, tig, bBase0, bBase1, bBase2, bBase3, bias8, next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry); \
          issueQK8_4x4<NW, STG, true>(nxtS, kdBase0, qWgSlot, carry); \
          wgWait0(); fenceR(next); fenceR(carry); a3.fence(); \
          if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
          __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          softmaxPV8_4x4<E5, CW, FIRST, (V8T == 2), 0, STG, false, BIAS_T>(next, a3, thresh3, bFold3, ovfMask, 64u, vdTile + 3ull * (uint64_t)(V8_RSTEP >> 4), carry, curS, bBase0, bBase1, bBase2, bBase3); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasLo8_4x4<NW, NLAST, STG, BIAS_T, MASK32>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, bBase1, bias8); \
            seedBiasHi8_4x4<NW, NLAST, STG, BIAS_T, MASK8, MASK32>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase2, bBase3, bias8, carry); \
            issueQK8_4x4<NW, STG, false>(nxtS, kdBase0, qWgSlot, carry); \
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
            fenceR(next); a3.fence(); \
            if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
            wgWait0(); fenceR(carry); \
            curS = nxtS; curPh = nxtPh; \
          } else { \
            wgWait0(); fenceR(next); a3.fence(); \
            if constexpr (LF_FL8_4X4_OPT && (LAST == 32 || LAST == 64)) { ovfMask |= pinRow(next[LAST / 8 - 1], 128u); } \
            if constexpr (LF_FL8_4X4_OPT == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); \
            __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          } \
        } \
      } while (0)
      if constexpr (SPARSE && LAST == 64) {
        const uint32_t spM = __shfl_sync(~0u, rdSpMeta(qs), 0);
        const int spMid = (int)(spM >> 1) - 2;
        u += (spM >> 1);
        STEP4_8_QWG(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spMid; ++it) {
          STEP4_8_QWG(it, false, 64, false, true, 64, false);
        }
        const int tEnd = (spM & 1u) ? (tiles - 1) : 0;
        STEP4_8_QWG(tEnd - 1, false, 64, false, true, LAST, true);
        STEP4_8_QWG(tEnd,     false, LAST, true, false, LAST, true);
      } else if constexpr (SPARSE) {
        const int spSteps = __shfl_sync(~0u, (int)rdSpMeta(qs), 0);
        u += (uint32_t)spSteps;
        STEP4_8_QWG(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spSteps - 2; ++it) {
          STEP4_8_QWG(it, false, 64, false, true, 64, false);
        }
        STEP4_8_QWG(tiles - 2, false, 64, false, true, LAST, true);
        STEP4_8_QWG(tiles - 1, false, LAST, true, false, LAST, true);
      } else {
        STEP4_8_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP4_8_QWG(t, false, 64, false, true, 64, false);
        }
        STEP4_8_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP4_8_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
      }
#undef STEP4_8_QWG
      const int outRow0 = LF_FL8_4X4_OPT ? (int)(outRowQPack >> 16) : (row0 + ((PAIR8 && isPair && wg >= 2) ? 4 : 0));
      const int qOut = LF_FL8_4X4_OPT ? (int)(outRowQPack & 0xffffu) : (q0 + bSlot * BQ);
      GPre4x4 gpre4_0, gpre4_1, gpre4_2, gpre4_3;
      if constexpr (GSTAGE) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncwarp();
        const uint8_t* gb = smem + O_GSM + 8 * tid;
        auto rd = [&](int a, int side) -> uint2 {
          return *reinterpret_cast<const uint2*>(gb + 8 * (2 * a + side) * 512);
        };
        gpre4_0.w[0] = rd(0, 0); gpre4_0.w[1] = rd(0, 1);
        gpre4_1.w[0] = rd(1, 0); gpre4_1.w[1] = rd(1, 1);
        gpre4_2.w[0] = rd(2, 0); gpre4_2.w[1] = rd(2, 1);
        gpre4_3.w[0] = rd(3, 0); gpre4_3.w[1] = rd(3, 1);
      } else {
        gpre4_0 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 0, h, qOut, warp, g, tig);
        gpre4_1 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 1, h, qOut, warp, g, tig);
        gpre4_2 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 2, h, qOut, warp, g, tig);
        gpre4_3 = gatePre4x4<(V8T == 2), GATED>(p, outRow0, 3, h, qOut, warp, g, tig);
      }
      const VCorr4x4 vcPre4 = vcorrPre4x4<(V8T == 2)>(p, h, tig);
#if LF_FL8_EPILOGUE_OPT
#define EMIT_OUT4(GE8) do { \
        uint32_t bad4 = 0u; \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre4_0, &vcPre4, &bad4); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre4_1, &vcPre4, &bad4); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre4_2, &vcPre4, &bad4); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre4_3, &vcPre4, &bad4); \
        if ((bad4 & 0x80008000u) && p.pvOvf) { atomicExch(p.pvOvf, 1u); } \
      } while (0)
#else
#define EMIT_OUT4(GE8) do { \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre4_0, &vcPre4); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre4_1, &vcPre4); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre4_2, &vcPre4); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre4_3, &vcPre4); \
      } while (0)
#endif
      if constexpr (!CAN_GATHER_E8 || GE8 == 0) {
        EMIT_OUT4(false);
      } else if constexpr (GE8 == 1) {
        EMIT_OUT4(true);
      } else {
        if (p.gatherE8) { EMIT_OUT4(true); } else { EMIT_OUT4(false); }
      }
#undef EMIT_OUT4
    } else if constexpr (QWG && V8T == 0 && !APPROX) {
      const int wgU = __shfl_sync(~0u, wg, 0);
      const int bSlot = (PAIR8 && isPair) ? (wgU & 1) : wgU;
      const uint32_t kvOff = (PAIR8 && isPair && wgU >= 2) ? (uint32_t)KV1_OFF : (uint32_t)KV0_OFF;
      const uint32_t qWgAddr = __shfl_sync(~0u, smBase + O_Q + (uint32_t)wgU * Q_TILE, 0);
      const uint32_t kBase0 = __shfl_sync(~0u, smBase + kvOff, 0);
      const uint32_t kdBase0 = (uint32_t)desc32(kBase0);
      constexpr uint32_t KD_RSTEP = 2048u >> 4;
      const uint32_t vBase3 = kBase0 + K_BLK + 3u * 4096u;
      const uint32_t vStart3 = __shfl_sync(~0u, (vBase3 >> 4) + ((su(smem + O_ONES) - vBase3) << 12), 0);
      constexpr uint64_t V_RPOS8 = 0x00ffff00ull;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), peaks1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), peaks3 = __float2half2_rn(-65504.f);
      __half2 thresh0 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 thresh2 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t bias[16], carry[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      barWait(full + curS, curPh);
      constexpr bool USE_PAIR_G2_8D = (PAIR8 == 0 && (LAST == 48 || LAST == 16)) || (PAIR8 == 2);
      loadBiasMaskXor4x4<64, false, STG, BIAS_T>(0, bSlot, curS, n, tig, bBase0, carry);
#define STEP4_8D_QWG(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        const uint64_t vdTile3 = ((2ull << 62) | (32ull << 32)) | (uint64_t)(vStart3 + (uint32_t)curS * startStepS + (uint32_t)(CW / 16 - 1) * (64u - (64u << 16))); \
        copyBias4x4<CW>(carry, bias); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0,            qWgAddr,          carry); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + KD_RSTEP, qWgAddr + 2048u,  bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 3ull * V_RPOS8, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(bias); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + 2ull * V_RPOS8, bias, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry); \
        if constexpr (USE_PAIR_G2_8D) { \
          wgWait0(); fenceR(carry); a0.fence(); fenceR(bias); a1.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
        } else { \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a0.fence(); \
          loadBiasMaskXor4x4<CW, CLAST, STG, BIAS_T>(T_IDX, bSlot, curS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a1.fence(); \
        } \
        copyBias4x4<CW>(carry, bias); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + 2u * KD_RSTEP, qWgAddr + 4096u,  carry); \
        issueQK8_4x4<CW, STG, false>(curS, kdBase0 + 3u * KD_RSTEP, qWgAddr + 6144u,  bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(carry); \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3 + V_RPOS8, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, bias); \
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
        fenceR(bias); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        softmaxPV_4x4_vd<CW, FIRST, false, (USE_PAIR_G2_8D ? 2 : 1), 0, STG, BIAS_T>(curS, vdTile3, bias, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry); \
        if constexpr (USE_PAIR_G2_8D) { \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          if constexpr (HASNXT) { \
            int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
            barWait(full + nxtS, nxtPh); \
            loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
            curS = nxtS; curPh = nxtPh; \
          } \
        } else if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(carry); a2.fence(); \
          barWait(full + nxtS, nxtPh); \
          loadBiasMaskXor4x4<NW, NLAST, STG, BIAS_T>((T_IDX) + 1, bSlot, nxtS, n, tig, bBase0, carry); \
          wgWait0(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(carry); a2.fence(); fenceR(bias); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
      STEP4_8D_QWG(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
      for (int t = 1; t < tiles - 2; ++t, ++u) {
        STEP4_8D_QWG(t, false, 64, false, true, 64, false);
      }
      STEP4_8D_QWG(tiles - 2, false, 64, false, true, LAST, true); ++u;
      STEP4_8D_QWG(tiles - 1, false, LAST, true, false, LAST, true); ++u;
#undef STEP4_8D_QWG
      const int outRow0 = row0 + ((PAIR8 && isPair && wgU >= 2) ? 4 : 0);
      const int qOut = q0 + bSlot * BQ;
      const GPre4x4 gpre5_0 = gatePre4x4<false, GATED>(p, outRow0, 0, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_1 = gatePre4x4<false, GATED>(p, outRow0, 1, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_2 = gatePre4x4<false, GATED>(p, outRow0, 2, h, qOut, warp, g, tig);
      const GPre4x4 gpre5_3 = gatePre4x4<false, GATED>(p, outRow0, 3, h, qOut, warp, g, tig);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 0, h, qOut, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre5_0);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 1, h, qOut, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre5_1);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 2, h, qOut, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre5_2);
      writeOut4x4<false, false, false, GATED, false, HAS_GATE_LUT>(p, outRow0, 3, h, qOut, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre5_3);
    } else {
      const uint32_t kdLoB = (PAIR8 && isPair) ? kd1Lo : kd0Lo;
      const uint32_t startBaseSB = (PAIR8 && isPair) ? startBaseS1 : startBaseS;
      const int tq2 = (PAIR8 && isPair) ? 0 : 2;
      const int tq3 = (PAIR8 && isPair) ? 1 : 3;
      PVAcc4x4 a0{}, a1{}, a2{}, a3{};
      __half2 peaks0 = __float2half2_rn(-65504.f), thresh0 = __float2half2_rn(-65504.f);
      __half2 peaks1 = __float2half2_rn(-65504.f), thresh1 = __float2half2_rn(-65504.f);
      __half2 peaks2 = __float2half2_rn(-65504.f), thresh2 = __float2half2_rn(-65504.f);
      __half2 peaks3 = __float2half2_rn(-65504.f), thresh3 = __float2half2_rn(-65504.f);
      uint32_t bFold0 = 0u, bFold1 = 0u, bFold2 = 0u, bFold3 = 0u, ovfMask = 0u;
      uint32_t carry[16], next[16];
      int curS = (int)(u % NST); uint32_t curPh = (u / NST) & 1u;
      loadQK8_4x4<64, false, STG, false, false, BIAS_T>(0, 0, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry);
      wgWait0(); fenceR(carry);
#define STEP4_8(T_IDX, FIRST, CW, CLAST, HASNXT, NW, NLAST) do { \
        constexpr bool OF = ONE_FENCE && (V8T > 0) && !(CLAST); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 1>{}, std::bool_constant<OF>{}, curS, carry, a0, peaks0, thresh0, bFold0, ovfMask, 1u, next, startBaseS, 1); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T, MASK32>(1, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd1, next); \
        wgWait0(); fenceR(carry); fenceR(next); a0.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 2>{}, std::bool_constant<OF>{}, curS, next, a1, peaks1, thresh1, bFold1, ovfMask, 4u, carry, startBaseS, tq2); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T, MASK32>(tq2, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd2, carry); \
        wgWait0(); fenceR(next); fenceR(carry); a1.fence(); \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 3>{}, std::bool_constant<OF>{}, curS, carry, a2, peaks2, thresh2, bFold2, ovfMask, 16u, next, startBaseSB, tq3); \
        loadQK8_4x4<CW, CLAST, STG, true, OF, BIAS_T, MASK32>(tq3, T_IDX, curS, curPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kdLoB, qd3, next); \
        wgWait0(); fenceR(carry); fenceR(next); a2.fence(); \
        if constexpr (!(HASNXT)) { if (lane == 0) barArrive(qEmpty + qs); } \
        doPV(std::integral_constant<int, CW>{}, std::bool_constant<FIRST>{}, std::integral_constant<int, 0>{}, std::false_type{}, curS, next, a3, peaks3, thresh3, bFold3, ovfMask, 64u, carry, startBaseSB); \
        if constexpr (HASNXT) { \
          int nxtS = curS + 1; uint32_t nxtPh = curPh; if (nxtS == NST) { nxtS = 0; nxtPh ^= 1u; } \
          loadQK8_4x4<NW, NLAST, STG, false, false, BIAS_T, MASK32>(0, (T_IDX) + 1, nxtS, nxtPh, n, tig, full, bBase0, bBase1, bBase2, bBase3, kd0Lo, qd0, carry); \
          asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); \
          fenceR(next); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
          wgWait0(); fenceR(carry); \
          curS = nxtS; curPh = nxtPh; \
        } else { \
          wgWait0(); fenceR(next); a3.fence(); \
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); __syncwarp(); if (lane == 0) barArrive(empty + curS); \
        } \
      } while (0)
#if LF_AF2_SEER8_ON || (LF_AF2_SP != 0 && LF_FL_SP_SEER != 0) || LF_FL_SP_128TILE != 0
      if constexpr (SPARSE && LAST == 64) {
        const uint32_t spM = __shfl_sync(~0u, rdSpMeta(qs), 0);
        const int spMid = (int)(spM >> 1) - 2;
        u += (spM >> 1);
        STEP4_8(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spMid; ++it) {
          STEP4_8(it, false, 64, false, true, 64, false);
        }
        const int tEnd = (spM & 1u) ? (tiles - 1) : 0;
        STEP4_8(tEnd - 1, false, 64, false, true, LAST, true);
        STEP4_8(tEnd,     false, LAST, true, false, LAST, true);
      } else if constexpr (SPARSE) {
        const int spSteps = __shfl_sync(~0u, (int)rdSpMeta(qs), 0);
        u += (uint32_t)spSteps;
        STEP4_8(0, true, 64, false, true, 64, false);
#pragma unroll 1
        for (int it = 1; it < spSteps - 2; ++it) {
          STEP4_8(it, false, 64, false, true, 64, false);
        }
        STEP4_8(tiles - 2, false, 64, false, true, LAST, true);
        STEP4_8(tiles - 1, false, LAST, true, false, LAST, true);
      } else
#endif
      {
        STEP4_8(0, true, 64, false, true, 64, false); ++u;
#pragma unroll 1
        for (int t = 1; t < tiles - 2; ++t, ++u) {
          STEP4_8(t, false, 64, false, true, 64, false);
        }
        STEP4_8(tiles - 2, false, 64, false, true, LAST, true); ++u;
        STEP4_8(tiles - 1, false, LAST, true, false, LAST, true); ++u;
      }
#undef STEP4_8
      const int rowB = (PAIR8 && isPair) ? (row0 + 4) : row0;
      const int q2Out = (PAIR8 && isPair) ? q0 : (q0 + 2 * BQ);
      const int q3Out = (PAIR8 && isPair) ? (q0 + BQ) : (q0 + 3 * BQ);
      const GPre4x4 gpre6_0 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0, warp, g, tig);
      const GPre4x4 gpre6_1 = gatePre4x4<(V8T == 2), GATED>(p, row0, wg, h, q0 + BQ, warp, g, tig);
      const GPre4x4 gpre6_2 = gatePre4x4<(V8T == 2), GATED>(p, rowB, wg, h, q2Out, warp, g, tig);
      const GPre4x4 gpre6_3 = gatePre4x4<(V8T == 2), GATED>(p, rowB, wg, h, q3Out, warp, g, tig);
      const VCorr4x4 vcPre6 = vcorrPre4x4<(V8T == 2)>(p, h, tig);
#define EMIT_OUT6(GE8) do { \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0, warp, g, tig, a0, ovfMask, 1u, gateLut, &gpre6_0, &vcPre6); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, row0, wg, h, q0 + BQ, warp, g, tig, a1, ovfMask, 4u, gateLut, &gpre6_1, &vcPre6); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, rowB, wg, h, q2Out, warp, g, tig, a2, ovfMask, 16u, gateLut, &gpre6_2, &vcPre6); \
        writeOut4x4<APPROX, (V8T == 2), (GE8), GATED, false, HAS_GATE_LUT>(p, rowB, wg, h, q3Out, warp, g, tig, a3, ovfMask, 64u, gateLut, &gpre6_3, &vcPre6); \
      } while (0)
      if constexpr (!CAN_GATHER_E8 || GE8 == 0) {
        EMIT_OUT6(false);
      } else if constexpr (GE8 == 1) {
        EMIT_OUT6(true);
      } else {
        if (p.gatherE8) { EMIT_OUT6(true); } else { EMIT_OUT6(false); }
      }
#undef EMIT_OUT6
    }
  }
#if LF_FL8_ONLY
  }
#endif
#endif
}


// The ticket is allocated on the first claiming launch made outside graph capture. A launch captured before that
// gets nullptr and keeps the static schedule (same output), so a pass that only starts claiming under capture is safe.
// (one ticket buffer for all four tail units: defined in this unit, declared in flash90_4x4_8_l*_tu.cu)
#ifdef FL8_4X4_LAST
uint32_t* flTicketDev4x4(cudaStream_t stream);
#else
uint32_t* flTicketDev4x4(cudaStream_t stream) {
  static LF_TLS uint32_t* d = nullptr;
  if (!d) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
    if (cudaMalloc(&d, 256) != cudaSuccess) { d = nullptr; fprintf(stderr, "flash90_4x4: ticket cudaMalloc failed\n"); exit(1); }
  }
  return d;
}
#endif
// A form of streamRows8_4x4K named by a type: fl8HotK<F8x4<...>>() is its kernel. The forms folds launch by default are
// instantiated in flash90_4x4_8_hot_tu.cu alone (flash90_4x4_8_hot.h); every other form stays in the unit that reaches it.
template <int LAST, bool E5, bool APPROX, int V8T = 0, bool ONE_FENCE = false, bool QWG = false, bool BIAS_T = false, int PAIR8 = 0, bool GATED = false, bool SPARSE = false, int GE8 = -1, bool NO_GSMEM = false>
struct F8x4 {
  using T = void (*)(Params, BalSched, SplitTail);
  static T k() { return streamRows8_4x4K<LAST, E5, APPROX, V8T, ONE_FENCE, QWG, BIAS_T, PAIR8, GATED, SPARSE, GE8, NO_GSMEM>; }
};
template <class F> typename F::T fl8HotK() { return F::k(); }
#include "flash90_4x4_8_hot.h"
#define FL8_HOT_EXTERN(...) extern template F8x4<__VA_ARGS__>::T fl8HotK<F8x4<__VA_ARGS__>>();
#if !defined(LF_FL8_4X4_HOT)
FL8_4X4_HOT_UNGATED_LIST(FL8_HOT_EXTERN)
#endif
#if !defined(LF_FL8_4X4_GATED_HOT)
FL8_4X4_HOT_GATED(FL8_HOT_EXTERN)
#endif
#if LF_FL8_4X4_UNIFIED
void run8_4x4L16E1(const Params&, int, cudaStream_t, bool);
#endif
template <int LAST, bool E5, int V8T_MODE = 0, int GATE_MODE = 0, int SP_MODE = 0, int AP_MODE = 0>
static void run8_4x4Impl(const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  // (GENIE) a launch that claims items by ticket zeroes the ticket first (a captured memset, so every replay starts at 0).
  auto lp4 = [&](auto kern, dim3 g, dim3 b, size_t sm, const Params& pp, BalSched bb, SplitTail ss, cudaStream_t strm, bool pdl) {
    const bool want = (LF_FL_SP_DYN != 0) && !pdl && !ss.on && (pp.spBuf != nullptr);   // sparse launches only
#if LF_AF2_SEER8_ON
    // The AF2 driver reserved and reset this ticket on the launch stream.
    // A sibling lane may already be capturing when this lane runs eagerly.
    if (want && pp.spBuf == seer::af2Mask8) bb.ticket = seer::af2Ticket8();
    else
#endif
#if LF_AF2_SP && LF_FL_SP_SEER
    if (want && pp.spBuf == seer::af2SoftMask) bb.ticket = seer::af2SoftTicket;
    else
#endif
#if LF_AF2_MSA8_SP_ON
    if (want && pp.spBuf == seer::af2Msa8Mask && seer::af2Msa8Ticket != nullptr) {
      bb.ticket = seer::af2Msa8Ticket;
      if (cudaMemsetAsync(bb.ticket, 0, sizeof(uint32_t), strm) != cudaSuccess) { fprintf(stderr, "flash90_4x4: ticket memset failed\n"); exit(1); }
    } else
#endif
    if (want && (bb.ticket = flTicketDev4x4(strm)) != nullptr) {
      if (cudaMemsetAsync(bb.ticket, 0, sizeof(uint32_t), strm) != cudaSuccess) { fprintf(stderr, "flash90_4x4: ticket memset failed\n"); exit(1); }
    }
    launchPdl4Bal(kern, g, b, sm, pp, bb, ss, strm, pdl);
  };

  constexpr size_t SMEM = 206912, SMEM8T = 221264;
  static const bool fl192s = true;
  static const int flBal = 2;
  static const int flSplit8 = -1;
  static const int flKvFirst = -1;
  // GENIE: the packed 4x4 path's two-producer staging (use3w, through bal.kvFirst == 3). 50e568eb
  // added that form and 94e4207b kept it from 132 SMs up, both measured on OpenBind-0. Mol-1 does
  // not want it on an H100 SXM. One binary a constant apart, Bench7 on real bundles, A B B A,
  // warm mean of calls 2-3, --fp8 --approx, every cif byte-identical. Per length, mean of the
  // A B B A blocks (negative = this form off is faster), blocks negative out of blocks run:
  //   200 -0.34% 4/5 | 400 -0.04% 2/5 | 600 -0.54% 7/7 | 800 -0.21% 3/3 | 1000 -0.20% 4/4
  //   1200 +0.03% 1/4 | 1400 -0.20% 3/3   - 24 of 31 blocks negative, -0.21% over the seven.
  // Clear at 600-1000 and 1400, level at 400 and 1200. Other models were not measured here, so
  // if one of them still wants the two-producer form this wants a gate rather than this default.
  static const int fl8_3w = 0;
  const bool useApprox = p.approx && fl192s && p.outSc >= 16.f;
  const bool useV8t = (useApprox || (p.vCorr != nullptr && fl192s && p.outSc >= 16.f)) && p.pv8t;
  const bool useV8tPack = useV8t && p.pv8tPack;
#if defined(LF_AF2_ROWPACK) && LF_AF2_ROWPACK
  // K8/V16 also sets pv8tPack, with pv8t false. It has its own V8T=0 consumers.
  if (p.pv8t && p.pv8tPack && !useV8tPack) { fprintf(stderr, "flash90_4x4: packed KV requires useV8tPack\n"); exit(1); }
#endif
  if (p.gatherE8 && !useV8tPack) { fprintf(stderr, "flash90_4x4: gatherE8 requires V8T_M == 2\n"); exit(1); }
  if constexpr (LF_AF2_ONLY_ON) {
    if (p.gatherE8) { fprintf(stderr, "flash90_4x4: gatherE8 unavailable in LF_AF2_ONLY\n"); exit(1); }
  }
  const int grid = std::min(p.items, sms);
  // A sparse-only unit disables balancing at launch. Dense fallbacks prepare their own schedule.
  constexpr bool canBalance = SP_MODE != 2;
  const bool balOn = canBalance && ((flBal == 1) || (flBal == 2 && (!useApprox || p.n <= 448)));
  BalSched bal = balOn ? computeBalSched(p.n, p.items, grid) : BalSched{};
  const int kvFirstVal = flKvFirst >= 0 ? flKvFirst : (useV8tPack ? 0 : 1);
  bal.kvFirst = (fl8_3w >= 2 || (fl8_3w == 1 && useApprox)) ? 3 : kvFirstVal;
#if !LF_FL8_3W
  if (bal.kvFirst == 3) { fprintf(stderr, "flash90_4x4: bal.kvFirst==3 requires LF_FL8_3W=1\n"); exit(1); }
#endif
#if LF_FL_SP_128TILE != 0
  // (the gated kernel's sparse form has no split tail: with a tile choice made, the whole items win)
  const bool spWide =
#if LF_FL_SP_SEER != 0 && LF_FL8_SEER_WIDE
      (p.gate8 != nullptr && p.spBuf != nullptr && p.spPrebuilt && useV8tPack) ||
#endif
      (p.n >= sp128::MIN_N && p.n <= sp128::MAX_N && p.spBuf != nullptr && p.spPrebuilt && useApprox);
#elif LF_FL_SP_SEER != 0 && LF_FL8_SEER_WIDE
  // (the gated kernel's sparse form has no split tail: with a tile choice made, the whole items win)
  const bool spWide = p.gate8 != nullptr && p.spBuf != nullptr && p.spPrebuilt && useV8tPack;
#else
  constexpr bool spWide = false;
#endif
  const bool doSplit8 = !spWide && ((flSplit8 >= 0) ? (flSplit8 != 0) : (useV8tPack || sms >= 132));
  SplitTail st = doSplit8 ? computeSplitTail(p.n, p.rows, p.heads, grid) : SplitTail{};
  static constexpr int fl8_1f = 1;   // (constexpr: a form it rules out is not compiled, 2 s of cicc each)
  constexpr int fl8Qwg = -1;
  constexpr int fl8QwgMinN = 700;
  constexpr int fl8Pair8 = 1;
  constexpr int fl4x4Pdl = -1;
  const bool pdlUse = usePdl && (fl4x4Pdl >= 0 ? (fl4x4Pdl != 0) : (p.n < 385));
  // Below 700, a selector alone builds a mask the dense consumer ignores.
  // Switch only the launches carrying a ready joint mask. In particular,
  // leave the final dense pass and allocation/refusal paths unchanged.
#if LF_FL_SP_SEER && LF_FL8_SEER_SHORT && LF_FL8_4X4_OPT
  const bool shortJoint = useV8tPack && p.spBuf && p.spPrebuilt && p.spJoint;
#else
  constexpr bool shortJoint = false;
#endif
#if LF_AF2_SP != 0 && LF_FL_SP_SEER != 0
  const bool useQwg8 = fl8Qwg >= 0 ? (fl8Qwg != 0) :
                       (shortJoint || p.n >= fl8QwgMinN || (useV8tPack && p.n >= 385 && p.n <= 448) ||
                        (p.spPrebuilt && p.spBuf && p.spBuf == seer::af2SoftMask && useV8tPack && p.n >= 577));
#else
  const bool useQwg8 = fl8Qwg >= 0 ? (fl8Qwg != 0) :
                       (shortJoint || p.n >= fl8QwgMinN || (useV8tPack && p.n >= 385 && p.n <= 448));
#endif
  const int qt1 = (p.n + BQ - 1) / BQ, rg4 = (p.rows + 3) / 4;
  const bool p8Rem2 = ((qt1 & 3) == 2) && qt1 >= 10;
#if LF_FL8_4X4_UNIFIED
  const int lastRaw = (p.n - 1) % BK + 1;
  const bool isL32 = (lastRaw > 16 && lastRaw <= 32);
  const int r1Bit = (lastRaw <= 16) ? 1 : (lastRaw <= 32) ? 0 : (lastRaw <= 48) ? 2 : 4;
  const bool extraR1 = LF_FL8_4X4_OPT && LF_FL_PAIR8_R1 && ((LF_FL8_PAIR8_R1_WIDE & r1Bit) != 0);
  const bool r1Width = isL32 || (extraR1 && useV8tPack && p.gate8 && !p.spBuf && p.rows == p.n);
#else
  constexpr int r1Bit = LAST == 16 ? 1 : LAST == 48 ? 2 : LAST == 64 ? 4 : 0;
  constexpr bool extraR1 = LF_FL8_4X4_OPT && LF_FL_PAIR8_R1 && (LF_FL8_PAIR8_R1_WIDE & r1Bit);
  const bool r1Width = LAST == 32 || (extraR1 && useV8tPack && p.gate8 && !p.spBuf && p.rows == p.n);
#endif
  const bool p8Rem1 = (LF_FL_PAIR8_R1 != 0) && r1Width && ((qt1 & 3) == 1) && qt1 >= 9 && (useV8tPack || !useApprox);
  const bool usePair8Shape = (fl8Pair8 > 0) && !st.on && (p8Rem2 || p8Rem1) && rg4 >= 2 && ((rg4 & 1) == 0);
  const bool usePair8 = usePair8Shape && useV8tPack && (useQwg8 || p.gate8 || fl8Pair8 >= 2 || qt1 == 10 || p8Rem1);
  const bool usePair8_8d = usePair8Shape && !useApprox && !useV8t && (qt1 >= 14 || p8Rem1 || ((LF_FL_PAIR8_R1 != 0) && qt1 >= 10));
  const int perRowP8 = p8Rem1 ? (((qt1 - 5) >> 2) + 1) : ((qt1 - 2) >> 2);
  const int totalItemsP8 = (rg4 >> 1) * p.heads * (2 * perRowP8 + 1);
  const int gridP8 = (usePair8 || usePair8_8d) ? std::min(totalItemsP8, sms) : grid;
#if LF_FL8_4X4_OPT
  if (canBalance && p8Rem1 && usePair8) {
    const int kvfSaved = bal.kvFirst;
    bal = computeBalSchedGS(totalItemsP8, gridP8, 2 * perRowP8 - 1, 2);
    bal.kvFirst = kvfSaved;
  }
#endif
  // (CODEX: the even deal was worked out for --approx up to 448 tokens and never read. 400 tokens on 132 SMs: 25 query tiles on the
  //  busiest block, 22 with it. Longer inputs have 1 to 3% to gain on that block, and nothing showed in the time.)
  if (canBalance && LF_FL8_BAL_APPROX && useApprox && !usePair8) {
    const int kvfSaved = bal.kvFirst;
    if (LF_FL8_BAL_APPROX > 1 && !balOn) bal = computeBalSched(p.n, p.items, grid);
    bal.kvFirst = kvfSaved;
  }
  constexpr size_t SMEM8D_P8 = 231552;
#if LF_FL_SP_PASSES != 0
  const bool spRun = (p.spBuf != nullptr) && useV8tPack && useQwg8 && (fl8_1f != 0) && (LF_FL8_4X4_OPT != 0);
  auto launchSpSel = [&](auto btTag) {
    launchSpSel4x4TU(p, decltype(btTag)::value, stream, pdlUse);
#if LF_FL_SP_QK
    if (p.spQ) launchSpQk(p, usePair8, p8Rem1, stream);
#endif
  };
  auto launchSp = [&](auto btTag, auto k, int g, size_t sm, bool& ready) {
#if LF_FL_SP_SEER != 0 || LF_FL_SP_128TILE != 0
    if (!p.spPrebuilt) launchSpSel(btTag);
#else
    launchSpSel(btTag);
#endif
    BalSched balSp = bal;
    balSp.kvFirst = 0;
    balSp.on = 0;
    const size_t smSp = sm + 64;
    setSmemOnce4(k, ready, smSp);
    lp4(k, dim3((unsigned)g), dim3(640), smSp, p, balSp, st, stream, pdlUse);
  };
#endif
  if (p.gate8) {           // (gated models - 8, 10, 12 and 14 heads: f16 V, e4m3 out through the gates)
    if constexpr (GATE_MODE == 2) {
      fprintf(stderr, "flash90_4x4: gated launch reached ungated-only unit (n=%d)\n", p.n);
      exit(1);
    } else {
    constexpr size_t GLUT_B = (LF_FLASH90_GATED_LUT != 0) ? 1024u : 0u;
    auto launch = [&](auto k, int g, size_t sm, bool& ready) {
      const size_t smG = (sm + GLUT_B <= 232448u) ? (sm + GLUT_B) : sm;
      setSmemOnce4(k, ready, smG);
      launchPdl4Bal(k, dim3((unsigned)g), dim3(640), smG, p, bal, st, stream, pdlUse);
    };
    auto goG = [&]() {
      if constexpr (V8T_MODE != 2 && (!E5 || LF_MOL1_PV8_E5 || LF_P2_PV8_E5) && (E5 || LF_FL8_PV8_E5 != 1)) {
        static thread_local bool r6 = false, r7 = false, r8 = false;
        if (useV8tPack) {     // (the packed keys and e4m3 values: OpenBind-0's kernel body, its gates read as before)
          constexpr bool F1 = LF_FL8_4X4_OPT ? true : (LAST == 16 || LAST == 48);
          constexpr int P8_M = (LAST == 32) ? 2 : 1;
#if LF_FL_SP_PASSES != 0 && (!LF_AF2_ONLY_ON || LF_AF2_MSA8_SP_ON)
          if (spRun && F1 && (usePair8 || !st.on)) {   // (split-tail launches stay dense)
            static thread_local bool s6 = false, s8 = false;
            if (usePair8) launchSp(std::false_type{}, fl8HotK<F8x4<LAST, E5, true, 2, F1, true, false, P8_M, true, true>>(), gridP8, SMEM8T_P8 + GLUT_B, s6);
            else          launchSp(std::false_type{}, fl8HotK<F8x4<LAST, E5, true, 2, F1, true, false, 0, true, true>>(), grid, SMEM8T + GLUT_B, s8);
            return;
          }
#endif
#if LF_FL8_4X4_UNIFIED
          if constexpr (LAST != 32 && LF_FL8_4X4_OPT && LF_FL_PAIR8_R1 && ((LF_FL8_PAIR8_R1_WIDE & (LAST == 64 ? 6 : 1)) != 0)) {
            if (extraR1 && usePair8 && p8Rem1) {
              static thread_local bool readyR1 = false;
              launch(fl8HotK<F8x4<LAST, E5, true, 2, F1, true, false, 2, true>>(), gridP8, SMEM8T_P8, readyR1);
              return;
            }
          }
#else
          if constexpr (extraR1) {
            // A triple per four rows, then the final pair shared by eight rows.
            // PAIR8=1 below has no triple, and needs its own attribute setup.
            if (usePair8 && p8Rem1) {
              static thread_local bool readyR1 = false;
              launch(fl8HotK<F8x4<LAST, E5, true, 2, F1, true, false, 2, true>>(), gridP8, SMEM8T_P8, readyR1);
              return;
            }
          }
#endif
#if LF_FL8_4X4_UNIFIED
          // Keep the hot LAST=16 gated form (L=400 / L=2000) exact so 7-tile gated folds incur zero LAST=32 overhead.
          if constexpr (LAST == 32 && !E5 && F1 && (LF_FL8_PV8_E5 == 0 || LF_FL8_PV8_E5 == 2)) {
            if (!usePair8 && !st.on && ((p.n - 1) % BK + 1) <= 16) {
              static thread_local bool r8_16 = false;
              launch(fl8HotK<F8x4<16, false, true, 2, true, true, false, 0, true>>(), grid, SMEM8T, r8_16);
              return;
            }
          }
#endif
          if (usePair8)      launch(fl8HotK<F8x4<LAST, E5, true, 2, F1, true, false, P8_M, true>>(), gridP8, SMEM8T_P8, r6);
          else if (st.on)    launch(fl8HotK<F8x4<LAST, E5, true, 2, F1, true, false, 0, true, false, -1, true>>(), grid, SMEM8T, r7);
          else               launch(fl8HotK<F8x4<LAST, E5, true, 2, F1, true, false, 0, true>>(), grid, SMEM8T, r8);
          return;
        }
      } else {
        if (useV8tPack) {
          fprintf(stderr, "flash90_4x4: gated V8T launch reached ineligible unit (n=%d, e5=%d)\n", p.n, (int)E5);
          exit(1);
        }
      }
      if constexpr (!E5 && V8T_MODE != 1) {
        static thread_local bool r0 = false, r2 = false, r4 = false;
        if constexpr (AP_MODE != 2) {
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0
        if (useApprox) {
          if (p.spBuf != nullptr && p.spPrebuilt && !st.on &&
              p.n >= sp128::MIN_N && p.n <= sp128::MAX_N) {
            static thread_local bool sReady128G = false;
            launchSp(std::false_type{}, fl8HotK<F8x4<LAST, false, true, 0, false, false, false, 0, true, true>>(), grid, SMEM + GLUT_B, sReady128G);
            return;
          }
        }
#endif
#if LF_AF2_SP != 0 && LF_FL_SP_SEER != 0
        if (useApprox) {
          if (p.spPrebuilt && p.spBuf && p.spBuf == seer::af2SoftMask && qt1 >= 6 && (!LF_FL_SP_128TILE || p.n <= 4096)) {
            auto k = streamRows8_4x4K<LAST, false, true, 0, false, false, false, 0, true, true>;
            static thread_local bool sReady = false;
            BalSched balSp = bal;
            balSp.kvFirst = 0;
            balSp.on = 0;
            SplitTail stSp{};
            const size_t smSp = SMEM + GLUT_B + 64;
            setSmemOnce4(k, sReady, smSp);
            lp4(k, dim3((unsigned)grid), dim3(640), smSp, p, balSp, stSp, stream, pdlUse);
            return;
          }
        }
#endif
        if (useApprox) { launch(fl8HotK<F8x4<LAST, false, true, 0, false, false, false, 0, true>>(), grid, SMEM, r0); return; }
        } else {
          if (useApprox) {
            fprintf(stderr, "flash90_4x4: gated V8T==0 approx reached exact-only unit (n=%d)\n", p.n);
            exit(1);
          }
        }
        if (usePair8_8d) {
          constexpr int P8_M = (LAST == 32) ? 2 : 1;
          launch(fl8HotK<F8x4<LAST, false, false, 0, false, (LAST == 64 || LAST == 32), false, P8_M, true>>(), gridP8, SMEM8D_P8, r2);
          return;
        }
        if constexpr (LAST == 48) {
          if (!st.on && p.n >= 577) { static thread_local bool r5 = false; launch(fl8HotK<F8x4<LAST, false, false, 0, false, true, false, 0, true>>(), grid, SMEM, r5); return; }
        }
        launch(fl8HotK<F8x4<LAST, false, false, 0, false, false, false, 0, true>>(), grid, SMEM, r4);
      } else {
        fprintf(stderr, "flash90_4x4: gated V8T==0 launch reached V8T==2-only unit (n=%d)\n", p.n);
        exit(1);
      }
    };
    goG();
    return;
    }
  }
  if constexpr (GATE_MODE == 1) {
    fprintf(stderr, "flash90_4x4: ungated launch reached gated-only unit (n=%d)\n", p.n);
    exit(1);
  } else {
  auto go = [&](auto apTag, auto v8tTag) {
    // (named here, not in the inner lambdas: g++ 11 stops with an internal error where a nested generic lambda reads an outer tag under `if constexpr`)
    constexpr bool AP = decltype(apTag)::value;
    constexpr int V8T_M = decltype(v8tTag)::value;
    constexpr size_t SM = (V8T_M > 0) ? SMEM8T : SMEM;
    constexpr bool CAN_1F = (V8T_M > 0) && (LAST == 16 || LAST == 48);
    constexpr bool CAN_1F_QWG = LF_FL8_4X4_OPT ? (V8T_M == 2) : CAN_1F;
    // Under default Seer switches, every ungated 4-head sparse model (OpenBind-0, Boltz-2, RF3)
    // selects E5M2 PV8 (PV8_E5_MODEL=true, PV8_E5_FROM=0), so E5==false ungated sparse is unreachable
    // unless E5 is disabled, Seer is off, sampled-QK is on, or AF2 8-bit Seer is enabled.
#if LF_FL_SP_PASSES != 0
    constexpr bool CAN_SP_UNGATED = E5 || (LF_FL8_PV8_E5 == 0) || (LF_FL_SP_SEER == 0) || (LF_FL_SP_QK != 0) || LF_AF2_SEER8_ON || (LF_AF2_SP != 0) || (LF_FL_SP_128TILE != 0);
    (void)CAN_SP_UNGATED;
#endif
    if constexpr (V8T_M == 2) {
      if (p.gatherE8 && !fl8_1f) { fprintf(stderr, "flash90_4x4: gatherE8 requires AF3_FL8_1F!=0\n"); exit(1); }
      auto goBt = [&](auto btTag) {
        constexpr bool BT = decltype(btTag)::value;
        if (!st.on && usePair8) {
          auto launchP8 = [&](auto p8Tag) {
            constexpr int P8_M = decltype(p8Tag)::value;
            if constexpr (CAN_1F_QWG && fl8_1f != 0) {
#if LF_FL_SP_PASSES != 0 && (!LF_AF2_ONLY_ON || LF_AF2_SEER8_ON || LF_AF2_SP)
              if constexpr (SP_MODE != 1 && CAN_SP_UNGATED) {
                if (spRun) {
                  static thread_local bool sReady = false;
                  launchSp(btTag, fl8HotK<F8x4<LAST, E5, true, 2, CAN_1F_QWG, true, BT, P8_M, false, true>>(), gridP8, SMEM8T_P8, sReady);
                  return;
                }
              } else if (spRun) {
                fprintf(stderr, "flash90_4x4: unreachable ungated sparse PAIR8 (n=%d, spMode=%d)\n", p.n, SP_MODE);
                exit(1);
              }
#endif
              if constexpr (SP_MODE == 2) {
#if LF_FL8_4X4_UNIFIED
                run8_4x4L16E1(p, sms, stream, usePdl);
                return;
#else
                fprintf(stderr, "flash90_4x4: dense PAIR8 reached sparse-only unit (n=%d)\n", p.n);
                exit(1);
#endif
              } else {
#if LF_FL8_P8_TEN && !LF_FL8_EPILOGUE_OPT
              // Ten Q tiles take four quads and one paired item per eight rows.
              // Reserve PAIR8=2 (with the triple body) for the regular route.
              if constexpr (!LF_AF2_ONLY_ON && LAST == 32 && CAN_1F_QWG) {
                if (p.gatherE8 && p.rowHeads && qt1 == 10 && !p.qHp && !p.qHint && bal.kvFirst == 0) {
                  auto k10 = fl8HotK<F8x4<32, E5, true, 2, true, true, BT, 1>>();
                  static thread_local bool ready10 = false;
                  setSmemOnce4(k10, ready10, SMEM8T_P8);
                  launchPdl4Bal(k10, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
                  return;
                }
              }
#endif
              auto k = fl8HotK<F8x4<LAST, E5, true, 2, CAN_1F_QWG, true, BT, P8_M>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8T_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
              }
            } else {
              if constexpr (SP_MODE == 2) {
#if LF_FL8_4X4_UNIFIED
                run8_4x4L16E1(p, sms, stream, usePdl);
                return;
#else
                fprintf(stderr, "flash90_4x4: dense PAIR8 reached sparse-only unit (n=%d)\n", p.n);
                exit(1);
#endif
              } else {
              auto k = fl8HotK<F8x4<LAST, E5, true, 2, false, true, BT, P8_M>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8T_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8T_P8, p, bal, st, stream, pdlUse);
              }
            }
          };
#if LF_FL8_EPILOGUE_OPT
          // The remainder-one tail needs a triple. fixedP8 also assumes no Q hints or early KV.
          if constexpr (LAST == 32) {
            const bool p8Need2 = p8Rem1 || (LF_FL8_P8_TEN >= 2 && (p.qHp || p.qHint || bal.kvFirst));
            if (p8Need2) launchP8(std::integral_constant<int, 2>{});
            else         launchP8(std::integral_constant<int, 1>{});
          } else {
            launchP8(std::integral_constant<int, 1>{});
          }
#else
          launchP8(std::integral_constant<int, (LAST == 32) ? 2 : 1>{});
#endif
          return;
        }
        if (useQwg8) {
          if constexpr (CAN_1F_QWG && fl8_1f != 0) {
#if LF_FL_SP_PASSES != 0 && (!LF_AF2_ONLY_ON || LF_AF2_SEER8_ON || LF_AF2_SP)
            if constexpr (SP_MODE != 1 && CAN_SP_UNGATED) {
              if (spRun) {
                static thread_local bool sReady = false;
                launchSp(btTag, fl8HotK<F8x4<LAST, E5, true, 2, CAN_1F_QWG, true, BT, 0, false, true>>(), grid, SM, sReady);
                return;
              }
            } else if (spRun) {
              fprintf(stderr, "flash90_4x4: unreachable ungated sparse (n=%d, spMode=%d)\n", p.n, SP_MODE);
              exit(1);
            }
#endif
            if constexpr (SP_MODE == 2) {
#if LF_FL8_4X4_UNIFIED
              run8_4x4L16E1(p, sms, stream, usePdl);
              return;
#else
              fprintf(stderr, "flash90_4x4: dense QWG reached sparse-only unit (n=%d)\n", p.n);
              exit(1);
#endif
            } else {
            // Short-sequence (LAST=16, e.g. L=400) dense hot forms keep exact LAST=16 + epilogue specialization
            // so the 7-tile epilogue stays at 0.0% warm overhead (extern-templated in flash90_4x4_8_hot_tu.cu).
#if LF_FL8_4X4_UNIFIED
            if constexpr (LAST == 32 && E5 && CAN_1F_QWG && !LF_AF2_ONLY_ON) {
              if (!st.on && ((p.n - 1) % BK + 1) <= 16) {
                if (p.gatherE8) {
                  auto k = fl8HotK<F8x4<16, true, true, 2, true, true, BT, 0, false, false, 1>>();
                  static thread_local bool ready = false;
                  setSmemOnce4(k, ready, SM);
                  launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
                  return;
                }
                if constexpr (BT) {
                  auto k = fl8HotK<F8x4<16, true, true, 2, true, true, true, 0, false, false, 0>>();
                  static thread_local bool ready = false;
                  setSmemOnce4(k, ready, SM);
                  launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
                  return;
                }
              }
            }
#else
            if constexpr (LAST == 16 && E5 && CAN_1F_QWG && !LF_AF2_ONLY_ON) {
              if (!st.on) {
                if (p.gatherE8) {
                  auto k = fl8HotK<F8x4<LAST, true, true, 2, true, true, BT, 0, false, false, 1>>();
                  static thread_local bool ready = false;
                  setSmemOnce4(k, ready, SM);
                  launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
                  return;
                }
                auto k = fl8HotK<F8x4<LAST, true, true, 2, true, true, BT, 0, false, false, 0>>();
                static thread_local bool ready = false;
                setSmemOnce4(k, ready, SM);
                launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
                return;
              }
            }
#endif
            auto k = fl8HotK<F8x4<LAST, E5, true, 2, CAN_1F_QWG, true, BT>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
            }
          } else {
            if constexpr (SP_MODE == 2) {
#if LF_FL8_4X4_UNIFIED
              run8_4x4L16E1(p, sms, stream, usePdl);
              return;
#else
              fprintf(stderr, "flash90_4x4: dense QWG reached sparse-only unit (n=%d)\n", p.n);
              exit(1);
#endif
            } else {
            auto k = fl8HotK<F8x4<LAST, E5, true, 2, false, true, BT>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
            }
          }
          return;
        }
        // computeSplitTail (qt1>=16 => n>=961) guarantees p.n >= fl8QwgMinN (700),
        // so useQwg8 is always true when st.on.
        if constexpr (SP_MODE == 2) {
#if LF_FL8_4X4_UNIFIED
          run8_4x4L16E1(p, sms, stream, usePdl);
          return;
#else
          fprintf(stderr, "flash90_4x4: dense !QWG reached sparse-only unit (n=%d)\n", p.n);
          exit(1);
#endif
        } else {
        if (!st.on || fl8Qwg == 0 || fl8QwgMinN > 961) {
          if constexpr (CAN_1F && fl8_1f != 0) {
            auto k = fl8HotK<F8x4<LAST, E5, true, 2, CAN_1F, false, BT>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          } else {
            auto k = fl8HotK<F8x4<LAST, E5, true, 2, false, false, BT>>();
            static thread_local bool ready = false;
            setSmemOnce4(k, ready, SM);
            launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
          }
        } else {
          fprintf(stderr, "flash90_4x4: unreachable !useQwg8 (n=%d)\n", p.n);
          exit(1);
        }
        }
      };
      if (p.biasT) goBt(std::true_type{});
      else         goBt(std::false_type{});
      return;
    } else if constexpr (V8T_M == 0 && !AP) {
      constexpr int fl8dQwg = 1;
      constexpr int fl8dQwgG2 = 1;
      auto goBt0 = [&](auto btTag) {
        constexpr bool BT = decltype(btTag)::value;
        if (!st.on) {
          if (usePair8_8d) {
            if constexpr ((LAST == 64 || LAST == 32) && fl8dQwg > 0) {
              constexpr int P8_M = (LAST == 32) ? 2 : 1;
              auto k = fl8HotK<F8x4<LAST, false, false, 0, false, true, BT, P8_M>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8D_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8D_P8, p, bal, st, stream, pdlUse);
              return;
            } else {
              auto k = fl8HotK<F8x4<LAST, false, false, 0, false, false, BT, 1>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SMEM8D_P8);
              launchPdl4Bal(k, dim3((unsigned)gridP8), dim3(640), SMEM8D_P8, p, bal, st, stream, pdlUse);
              return;
            }
          }
          if constexpr ((LAST == 48 || LAST == 16) && fl8dQwgG2 > 0) {
            if (p.n >= (LAST == 48 ? 577 : 385)) {
              auto k = fl8HotK<F8x4<LAST, false, false, 0, false, true, BT, 0>>();
              static thread_local bool ready = false;
              setSmemOnce4(k, ready, SM);
              launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
              return;
            }
          }
        }
        // Ungated 4x4 requires n>=385 (stream8 n>=449), and BT=true requires kv816Pack
        // (n>=LF_STREAM_PACK_MIN=577), so LAST==16 and BT LAST==48 without st.on have returned above.
        if (!st.on && fl8dQwgG2 > 0 && (LAST == 16 || (LAST == 48 && BT && LF_STREAM_PACK_MIN >= 577))) {
          fprintf(stderr, "flash90_4x4: unreachable 8d fallback (n=%d, last=%d, bt=%d)\n", p.n, LAST, (int)BT);
          exit(1);
        }
        auto k = fl8HotK<F8x4<LAST, false, false, 0, false, false, BT>>();
        static thread_local bool ready = false;
        setSmemOnce4(k, ready, SM);
        launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
      };
      if (p.biasT) goBt0(std::true_type{});
      else         goBt0(std::false_type{});
      return;
    } else {
#if LF_FL_SP_PASSES != 0 && LF_FL_SP_128TILE != 0
      if constexpr (V8T_M == 0 && AP) {
        if (!st.on && p.spBuf != nullptr && p.spPrebuilt &&
            p.n >= sp128::MIN_N && p.n <= sp128::MAX_N) {
          static thread_local bool sReady128F = false, sReady128T = false;
          if (p.biasT) launchSp(std::true_type{},  fl8HotK<F8x4<LAST, false, true, 0, false, false, true, 0, false, true>>(), grid, SM, sReady128T);
          else         launchSp(std::false_type{}, fl8HotK<F8x4<LAST, false, true, 0, false, false, false, 0, false, true>>(), grid, SM, sReady128F);
          return;
        }
      }
#endif
#if LF_AF2_SEER8_ON
      if constexpr (V8T_M == 0 && AP) {
        if (p.spBuf && p.spBuf == seer::af2Mask8 && p.spPrebuilt && p.pv8tPack && !p.biasT) {
          static thread_local bool sReady = false;
          launchSp(std::false_type{}, fl8HotK<F8x4<LAST, false, true, 0, false, false, false, 0, false, true>>(),
                   grid, SM, sReady);
          return;
        }
      }
#endif
      if constexpr (CAN_1F && fl8_1f != 0) {
        auto k = fl8HotK<F8x4<LAST, (E5 && V8T_M != 0), AP, V8T_M, CAN_1F, false>>();
        static thread_local bool ready = false;
        setSmemOnce4(k, ready, SM);
        launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
      } else {
#if LF_AF2_SP != 0 && LF_FL_SP_SEER != 0
        if constexpr (V8T_M == 0 && AP) {
          if (p.spPrebuilt && p.spBuf && p.spBuf == seer::af2SoftMask && qt1 >= 6 && (!LF_FL_SP_128TILE || p.n <= 4096)) {
            auto launchSpV0 = [&](auto btTag) {
              auto k = streamRows8_4x4K<LAST, false, true, 0, false, false, decltype(btTag)::value, 0, false, true>;
              static thread_local bool sReady = false;
              BalSched balSp = bal;
              balSp.kvFirst = 0;
              balSp.on = 0;
              SplitTail stSp{};
              const size_t smSp = SM + 64;
              setSmemOnce4(k, sReady, smSp);
              lp4(k, dim3((unsigned)grid), dim3(640), smSp, p, balSp, stSp, stream, pdlUse);
            };
            if (p.biasT) { launchSpV0(std::true_type{}); }
            else         { launchSpV0(std::false_type{}); }
            return;
          }
        }
#endif
        auto k = fl8HotK<F8x4<LAST, (E5 && V8T_M != 0), AP, V8T_M, false, false>>();
        static thread_local bool ready = false;
        setSmemOnce4(k, ready, SM);
        launchPdl4Bal(k, dim3((unsigned)grid), dim3(640), SM, p, bal, st, stream, pdlUse);
      }
    }
  };
  if constexpr ((E5 || LF_FL8_PV8_E5 != 1) && V8T_MODE != 2) {
    if (useV8tPack)  { go(std::true_type{}, std::integral_constant<int, 2>{}); return; }
#if defined(AF3_TOUTG_FAST) && !AF3_TOUTG_FAST
    if (useV8t)      { go(std::true_type{}, std::integral_constant<int, 1>{}); return; }
#else
    // pv8Level() is fixed at 6 and tout90 uses lm==3 unless AF3_TOUTG_FAST=0, so every V8T producer sets pv8tPack.
    if (useV8t)      { fprintf(stderr, "flash90_4x4: unpacked V8T requires AF3_TOUTG_FAST=0\n"); exit(1); }
#endif
  } else {
    if (useV8tPack || useV8t) { fprintf(stderr, "flash90_4x4: V8T launch reached V8T==0 unit (n=%d)\n", p.n); exit(1); }
  }
  if constexpr (!E5 && V8T_MODE != 1) {
    if (useApprox) {
      if constexpr (AP_MODE != 2) { go(std::true_type{}, std::integral_constant<int, 0>{}); }
      else { fprintf(stderr, "flash90_4x4: V8T==0 approx launch reached exact-only unit (n=%d)\n", p.n); exit(1); }
    } else {
      go(std::false_type{}, std::integral_constant<int, 0>{});
    }
  } else {
    if (!useV8tPack && !useV8t) { fprintf(stderr, "flash90_4x4: V8T==0 launch reached V8T==2 unit (n=%d)\n", p.n); exit(1); }
  }
  }
}

// Each (LAST, E5) slice is a unit of its own (flash90_4x4_8_*_tu.cu include this file with
// FL8_4X4_LAST and FL8_4X4_E5 set), so the eight slices compile in parallel.
#define FL8_4X4_UNIT_E0(L, FN) \
  void FN(const Params& p, int sms, cudaStream_t s, bool pdl) { \
    run8_4x4Impl<L, false, 0, 2>(p, sms, s, pdl); \
  }
#if LF_FL8_PV8_E5 != 0
#define FL8_4X4_UNIT_E1(L, FN) \
  void FN(const Params& p, int sms, cudaStream_t s, bool pdl) { \
    run8_4x4Impl<L, true, 0, 2>(p, sms, s, pdl); \
  }
#else
#define FL8_4X4_UNIT_E1(L, FN) \
  void FN(const Params&, int, cudaStream_t, bool) {}
#endif
#if defined(LF_FL8_4X4_HOT) || defined(LF_FL8_4X4_GATED_HOT)
// (the hot units hold forms only: no entry point)
#elif defined(LF_FL8_4X4_GATED)
#if LF_FL8_4X4_GATED == 1
void run8_4x4GatedV8t(const Params& p, int sms, int last, bool wantE5, cudaStream_t s, bool pdl) {
#if LF_FL8_4X4_UNIFIED
  if (wantE5) {
#if LF_FL8_PV8_E5 != 0 && (LF_MOL1_PV8_E5 || LF_P2_PV8_E5)
    if (((p.n - 1) % BK + 1) <= 32) { run8_4x4Impl<32, true, 1, 1, 1, 0>(p, sms, s, pdl); }
    else                            { run8_4x4Impl<64, true, 1, 1, 0, 0>(p, sms, s, pdl); }
#else
    (void)sms; (void)last; (void)s; (void)pdl;
    fprintf(stderr, "flash90_4x4: gated E5 launch with LF_MOL1_PV8_E5=0 and LF_P2_PV8_E5=0 (n=%d)\n", p.n);
    exit(1);
#endif
    return;
  }
  if (last <= 32) { run8_4x4Impl<32, false, 1, 1, 0, 0>(p, sms, s, pdl); }
  else            { run8_4x4Impl<64, false, 1, 1, 0, 0>(p, sms, s, pdl); }
#else
  (void)wantE5;
#if LF_FL8_PV8_E5 != 0
  if (last <= 16)      run8_4x4Impl<16, true, 0, 1>(p, sms, s, pdl);
  else if (last <= 32) run8_4x4Impl<32, true, 0, 1>(p, sms, s, pdl);
  else if (last <= 48) run8_4x4Impl<48, true, 0, 1>(p, sms, s, pdl);
  else                 run8_4x4Impl<64, true, 0, 1>(p, sms, s, pdl);
#else
  (void)p; (void)sms; (void)last; (void)s; (void)pdl;
#endif
#endif
}
#elif LF_FL8_4X4_GATED == 2
void run8_4x4GatedE0(const Params& p, int sms, int last, bool useApprox, cudaStream_t s, bool pdl) {
#if LF_FL8_4X4_UNIFIED
  if (useApprox) {
    if (last <= 32) { run8_4x4Impl<32, false, 2, 1, 0, 0>(p, sms, s, pdl); }
    else            { run8_4x4Impl<64, false, 2, 1, 0, 0>(p, sms, s, pdl); }
  } else {
    if (last <= 16)      { run8_4x4Impl<16, false, 2, 1, 0, 2>(p, sms, s, pdl); }
    else if (last <= 32) { run8_4x4Impl<32, false, 2, 1, 0, 0>(p, sms, s, pdl); }
    else if (last <= 48) { run8_4x4Impl<48, false, 2, 1, 0, 2>(p, sms, s, pdl); }
    else                 { run8_4x4Impl<64, false, 2, 1, 0, 0>(p, sms, s, pdl); }
  }
#else
  (void)useApprox;
  if (last <= 16)      run8_4x4Impl<16, false, 0, 1>(p, sms, s, pdl);
  else if (last <= 32) run8_4x4Impl<32, false, 0, 1>(p, sms, s, pdl);
  else if (last <= 48) run8_4x4Impl<48, false, 0, 1>(p, sms, s, pdl);
  else                 run8_4x4Impl<64, false, 0, 1>(p, sms, s, pdl);
#endif
}
#else
#error "unsupported LF_FL8_4X4_GATED"
#endif
#elif defined(FL8_4X4_LAST)
#ifndef FL8_4X4_E5
#define FL8_4X4_E5 0
#endif
#if LF_FL8_4X4_UNIFIED
#if FL8_4X4_LAST == 16 && FL8_4X4_E5 == 0
void run8_4x4L16E0(const Params& p, int sms, cudaStream_t s, bool pdl) { run8_4x4Impl<16, false, 2, 2, 0, 2>(p, sms, s, pdl); }
#elif FL8_4X4_LAST == 32 && FL8_4X4_E5 == 0
void run8_4x4L32E0(const Params& p, int sms, cudaStream_t s, bool pdl) { run8_4x4Impl<32, false, 2, 2, 0, 0>(p, sms, s, pdl); }
#elif FL8_4X4_LAST == 32 && FL8_4X4_E5 == 1
void run8_4x4L32E1(const Params& p, int sms, cudaStream_t s, bool pdl) {
#if LF_FL8_PV8_E5 != 0
  run8_4x4Impl<32, true, 1, 2, 2, 0>(p, sms, s, pdl);
#else
  fprintf(stderr, "flash90_4x4: E5 launch with LF_FL8_PV8_E5=0 (n=%d)\n", p.n); exit(1);
#endif
}
#elif FL8_4X4_LAST == 48 && FL8_4X4_E5 == 0
void run8_4x4L48E0(const Params& p, int sms, cudaStream_t s, bool pdl) { run8_4x4Impl<48, false, 2, 2, 0, 2>(p, sms, s, pdl); }
#elif FL8_4X4_LAST == 48 && FL8_4X4_E5 == 1
void run8_4x4L48E1(const Params& p, int sms, cudaStream_t s, bool pdl) { run8_4x4Impl<32, false, 1, 2, 0, 0>(p, sms, s, pdl); }
#elif FL8_4X4_LAST == 64 && FL8_4X4_E5 == 0
void run8_4x4L64E0(const Params& p, int sms, cudaStream_t s, bool pdl) { run8_4x4Impl<64, false, 2, 2, 0, 0>(p, sms, s, pdl); }
#elif FL8_4X4_LAST == 64 && FL8_4X4_E5 == 1
void run8_4x4L64E1(const Params& p, int sms, cudaStream_t s, bool pdl) {
  run8_4x4Impl<64, false, 1, 2, 0, 0>(p, sms, s, pdl);
}
#else
#error "unsupported (FL8_4X4_LAST, FL8_4X4_E5)"
#endif
#else
#if FL8_4X4_LAST == 16 && FL8_4X4_E5 == 0
FL8_4X4_UNIT_E0(16, run8_4x4L16E0)
#elif FL8_4X4_LAST == 32 && FL8_4X4_E5 == 0
FL8_4X4_UNIT_E0(32, run8_4x4L32E0)
#elif FL8_4X4_LAST == 32 && FL8_4X4_E5 == 1
FL8_4X4_UNIT_E1(32, run8_4x4L32E1)
#elif FL8_4X4_LAST == 48 && FL8_4X4_E5 == 0
FL8_4X4_UNIT_E0(48, run8_4x4L48E0)
#elif FL8_4X4_LAST == 48 && FL8_4X4_E5 == 1
FL8_4X4_UNIT_E1(48, run8_4x4L48E1)
#elif FL8_4X4_LAST == 64 && FL8_4X4_E5 == 0
FL8_4X4_UNIT_E0(64, run8_4x4L64E0)
#elif FL8_4X4_LAST == 64 && FL8_4X4_E5 == 1
FL8_4X4_UNIT_E1(64, run8_4x4L64E1)
#else
#error "unsupported (FL8_4X4_LAST, FL8_4X4_E5)"
#endif
#endif
#elif defined(LF_BUILD_NO_FL90_TAILS) && LF_BUILD_NO_FL90_TAILS
// No sm_90a image in this build. Fail visibly on an unexpected dispatch.
void launchStreamRows8_4x4TU(const Params&, int, int, bool, int, int, cudaStream_t, bool, bool) {
  fprintf(stderr, "flash90_4x4: 8-bit Hopper attention requires an sm_90a build\n");
  exit(1);
}
#else
static_assert(BK == 64, "the l64 unit instantiates LAST = BK");
void run8_4x4L16E0(const Params&, int, cudaStream_t, bool);
void run8_4x4L32E0(const Params&, int, cudaStream_t, bool);
void run8_4x4L32E1(const Params&, int, cudaStream_t, bool);
void run8_4x4L48E0(const Params&, int, cudaStream_t, bool);
void run8_4x4L48E1(const Params&, int, cudaStream_t, bool);
void run8_4x4L64E0(const Params&, int, cudaStream_t, bool);
void run8_4x4L64E1(const Params&, int, cudaStream_t, bool);
void run8_4x4GatedV8t(const Params&, int, int, bool, cudaStream_t, bool);
void run8_4x4GatedE0(const Params&, int, int, bool, cudaStream_t, bool);
#if LF_FL8_4X4_UNIFIED
void run8_4x4L16E1(const Params& p, int sms, cudaStream_t s, bool pdl) {
#if LF_FL8_PV8_E5 != 0
  if (((p.n - 1) % BK + 1) <= 32) { run8_4x4Impl<32, true, 1, 2, 1, 0>(p, sms, s, pdl); }
  else                            { run8_4x4Impl<64, true, 1, 2, 0, 0>(p, sms, s, pdl); }
#else
  (void)p; (void)sms; (void)s; (void)pdl;
  fprintf(stderr, "flash90_4x4: E5 launch with LF_FL8_PV8_E5=0\n");
  exit(1);
#endif
}
#endif

void launchStreamRows8_4x4TU(const Params& p, int sms, int last, bool rowHeads, int mode,
                             int peakShift, cudaStream_t stream, bool usePdl, bool pv8E5) {
  const bool gatherE8 = (mode == 10);
  (void)peakShift;
  Params pr = p;
  pr.rowHeads = rowHeads;
  pr.gatherE8 = gatherE8;
  const bool useApprox = pr.approx && pr.outSc >= 16.f;
  const bool useV8t = (useApprox || (pr.vCorr != nullptr && pr.outSc >= 16.f)) && pr.pv8t;
  const bool useV8tPack = useV8t && pr.pv8tPack;
  const bool needV8t = pr.gate8 ? useV8tPack : useV8t;
#if LF_FL8_PV8_E5 == 2
  const bool wantE5 = pv8E5 && needV8t;
#elif LF_FL8_PV8_E5 != 0
  (void)pv8E5;
  const bool wantE5 = needV8t;
#else
  (void)pv8E5;
  (void)needV8t;
  const bool wantE5 = false;
#endif
#if LF_FL8_4X4_UNIFIED
  if (pr.gate8) {
    if (needV8t) { run8_4x4GatedV8t(pr, sms, last, wantE5, stream, usePdl); }
    else         { run8_4x4GatedE0(pr, sms, last, useApprox, stream, usePdl); }
    return;
  }
  if (needV8t) {
    if (wantE5) {
#if LF_FL8_PV8_E5 != 0
      if (last <= 32 && pr.spBuf != nullptr) { run8_4x4L32E1(pr, sms, stream, usePdl); }
      else                                   { run8_4x4L16E1(pr, sms, stream, usePdl); }
#else
      run8_4x4L16E1(pr, sms, stream, usePdl);
#endif
    } else if (last <= 32) {
      run8_4x4L48E1(pr, sms, stream, usePdl);
    } else {
      run8_4x4L64E1(pr, sms, stream, usePdl);
    }
  } else if (useApprox) {
    if (last <= 32) { run8_4x4L32E0(pr, sms, stream, usePdl); }
    else            { run8_4x4L64E0(pr, sms, stream, usePdl); }
  } else {
    if (last <= 16)      { run8_4x4L16E0(pr, sms, stream, usePdl); }
    else if (last <= 32) { run8_4x4L32E0(pr, sms, stream, usePdl); }
    else if (last <= 48) { run8_4x4L48E0(pr, sms, stream, usePdl); }
    else                 { run8_4x4L64E0(pr, sms, stream, usePdl); }
  }
#else
  if (pr.gate8) {
    if (wantE5) { run8_4x4GatedV8t(pr, sms, last, true, stream, usePdl); }
    else        { run8_4x4GatedE0(pr, sms, last, useApprox, stream, usePdl); }
    return;
  }
  if (last <= 16) {
    if (wantE5) {
#if LF_FL8_PV8_E5 != 0
      run8_4x4Impl<16, true, 0, 2>(pr, sms, stream, usePdl);
#endif
    } else {
      run8_4x4L16E0(pr, sms, stream, usePdl);
    }
  } else if (last <= 32) {
    if (wantE5) run8_4x4L32E1(pr, sms, stream, usePdl);
    else        run8_4x4L32E0(pr, sms, stream, usePdl);
  } else if (last <= 48) {
    if (wantE5) run8_4x4L48E1(pr, sms, stream, usePdl);
    else        run8_4x4L48E0(pr, sms, stream, usePdl);
  } else {
    if (wantE5) run8_4x4L64E1(pr, sms, stream, usePdl);
    else        run8_4x4L64E0(pr, sms, stream, usePdl);
  }
#endif
}
#endif

}  // namespace fl90
#endif
