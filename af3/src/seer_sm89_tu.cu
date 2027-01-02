// seer_sm89_tu.cu - Standalone Ada (sm_89) Seer-Mean64 selector & flash8hSeerSm89K<2,2,4>.
// Empty TU when LF_SEER_SM89 == 0; device bodies guarded by __CUDA_ARCH__ == 890.
#include "seer_sm89.h"
#if LF_SEER_SM89
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if LF_SEER_SM89_FUSE_GIN
#include "ln8.cuh"
#endif

namespace seer_sm89 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
constexpr float LOG2E_F = 1.4426950408889634f;

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool ok) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h));
  return d;
}
__device__ __forceinline__ void unpackE4m3x4ToF(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
  uint32_t h01, h23;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"((uint16_t)(w & 0xffffu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h23) : "h"((uint16_t)(w >> 16)));
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h01));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h23));
  f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}
#endif

// Reduces Q8 (already scaled by (1/sqrt(32))*LOG2E) and K8 (scale 1.0f) over 64-token tiles.
// Grid: (T, (rows + 3) / 4), block: 128 (4 warps; 1 warp per (row, tile)).
template <bool QG_PACK>
__global__ void __launch_bounds__(128, 4) seerMeanQ8K8Sm89K(
    const half* __restrict__ qkvg, const uint8_t* __restrict__ K8,
    int n, int rows, int T, int W, half* __restrict__ qMean, half* __restrict__ kMean) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const int t = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.y * 4 + warp;
  if (row >= rows || t >= T) return;
  const int j0 = t * 64;
  const int tLen = min(64, n - j0);
  const size_t qStrideB = (size_t)(QG_PACK ? (3 * W / 2) : (4 * W)) * 2u;
  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(qkvg) + ((size_t)row * n + j0) * qStrideB;
  const uint8_t* kBase = K8 + ((size_t)row * n + j0) * (size_t)W;
  const int groups = W >> 7; // W = 128 -> 1 uint32 (4 bytes) per lane
  const float inv = 1.f / fmaxf((float)tLen, 1.f);
  for (int gp = 0; gp < groups; ++gp) {
    const int c4 = gp * 128 + lane * 4;
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
    float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f;
    int j = 0;
    const uint8_t* qp = qBase + c4;
    const uint8_t* kp = kBase + c4;
    for (; j + 3 < tLen; j += 4, qp += 4 * qStrideB, kp += 4 * (size_t)W) {
      const uint32_t qw0 = *reinterpret_cast<const uint32_t*>(qp);
      const uint32_t kw0 = *reinterpret_cast<const uint32_t*>(kp);
      const uint32_t qw1 = *reinterpret_cast<const uint32_t*>(qp + qStrideB);
      const uint32_t kw1 = *reinterpret_cast<const uint32_t*>(kp + (size_t)W);
      const uint32_t qw2 = *reinterpret_cast<const uint32_t*>(qp + 2 * qStrideB);
      const uint32_t kw2 = *reinterpret_cast<const uint32_t*>(kp + 2 * (size_t)W);
      const uint32_t qw3 = *reinterpret_cast<const uint32_t*>(qp + 3 * qStrideB);
      const uint32_t kw3 = *reinterpret_cast<const uint32_t*>(kp + 3 * (size_t)W);
      float a0, a1, a2, a3;
      unpackE4m3x4ToF(qw0, a0, a1, a2, a3); q0 += a0; q1 += a1; q2 += a2; q3 += a3;
      unpackE4m3x4ToF(kw0, a0, a1, a2, a3); k0 += a0; k1 += a1; k2 += a2; k3 += a3;
      unpackE4m3x4ToF(qw1, a0, a1, a2, a3); q0 += a0; q1 += a1; q2 += a2; q3 += a3;
      unpackE4m3x4ToF(kw1, a0, a1, a2, a3); k0 += a0; k1 += a1; k2 += a2; k3 += a3;
      unpackE4m3x4ToF(qw2, a0, a1, a2, a3); q0 += a0; q1 += a1; q2 += a2; q3 += a3;
      unpackE4m3x4ToF(kw2, a0, a1, a2, a3); k0 += a0; k1 += a1; k2 += a2; k3 += a3;
      unpackE4m3x4ToF(qw3, a0, a1, a2, a3); q0 += a0; q1 += a1; q2 += a2; q3 += a3;
      unpackE4m3x4ToF(kw3, a0, a1, a2, a3); k0 += a0; k1 += a1; k2 += a2; k3 += a3;
    }
    for (; j < tLen; ++j, qp += qStrideB, kp += (size_t)W) {
      const uint32_t qw = *reinterpret_cast<const uint32_t*>(qp);
      const uint32_t kw = *reinterpret_cast<const uint32_t*>(kp);
      float a0, a1, a2, a3;
      unpackE4m3x4ToF(qw, a0, a1, a2, a3); q0 += a0; q1 += a1; q2 += a2; q3 += a3;
      unpackE4m3x4ToF(kw, a0, a1, a2, a3); k0 += a0; k1 += a1; k2 += a2; k3 += a3;
    }
    const size_t outOff = ((size_t)row * T + t) * (size_t)W + c4;
    *reinterpret_cast<half2*>(qMean + outOff)     = __floats2half2_rn(q0 * inv, q1 * inv);
    *reinterpret_cast<half2*>(qMean + outOff + 2) = __floats2half2_rn(q2 * inv, q3 * inv);
    *reinterpret_cast<half2*>(kMean + outOff)     = __floats2half2_rn(k0 * inv, k1 * inv);
    *reinterpret_cast<half2*>(kMean + outOff + 2) = __floats2half2_rn(k2 * inv, k3 * inv);
  }
#else
  (void)qkvg; (void)K8; (void)n; (void)rows; (void)T; (void)W; (void)qMean; (void)kMean;
#endif
}

// Reduces FP16 Q (scaled by scale*LOG2E + optional qBias) and K over 64-token tiles for fg2rl2 (C=256/320).
// Grid: (T, (rows + 3) / 4), block: 128 (4 warps; 1 warp per (row, tile)).
__global__ void __launch_bounds__(128, 4) seerMeanF16Sm89K(
    const half* __restrict__ qkvg, int n, int rows, int T, int W,
    float qScaleLog2E, const float* __restrict__ qBias,
    size_t rowStride, size_t posStride, half* __restrict__ qMean, half* __restrict__ kMean) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const int t = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.y * 4 + warp;
  if (row >= rows || t >= T) return;
  const int j0 = t * 64;
  const int tLen = min(64, n - j0);
  const half* base = qkvg + (size_t)row * rowStride + (size_t)j0 * posStride;
  const float inv = 1.f / fmaxf((float)tLen, 1.f);
  const float qMul = qScaleLog2E * inv;
  // Single-pass uint4 (512 B/warp) for W == 256 when 16B-aligned; exact sequential FP32 accumulation (0-ULP).
  if (W == 256 && (((uintptr_t)qkvg) & 15u) == 0 && (rowStride & 7u) == 0 && (posStride & 7u) == 0) {
    const int c = lane * 8;
    float qa[8] = {}, ka[8] = {};
    const half* qp = base + c;
    const half* kp = base + 256 + c;
    auto accVec = [](const uint4& v, float* acc) __attribute__((always_inline)) {
      const half2* h = reinterpret_cast<const half2*>(&v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        acc[2 * i] += f.x; acc[2 * i + 1] += f.y;
      }
    };
    int j = 0;
    for (; j + 1 < tLen; j += 2, qp += 2 * posStride, kp += 2 * posStride) {
      const uint4 q0v = *reinterpret_cast<const uint4*>(qp);
      const uint4 k0v = *reinterpret_cast<const uint4*>(kp);
      const uint4 q1v = *reinterpret_cast<const uint4*>(qp + posStride);
      const uint4 k1v = *reinterpret_cast<const uint4*>(kp + posStride);
      accVec(q0v, qa); accVec(k0v, ka);
      accVec(q1v, qa); accVec(k1v, ka);
    }
    if (j < tLen) {
      const uint4 q0v = *reinterpret_cast<const uint4*>(qp);
      const uint4 k0v = *reinterpret_cast<const uint4*>(kp);
      accVec(q0v, qa); accVec(k0v, ka);
    }
    if (qBias) {
#pragma unroll
      for (int i = 0; i < 8; ++i) qa[i] += (float)tLen * qBias[c + i];
    }
    uint4 qo, ko;
    half2* qh = reinterpret_cast<half2*>(&qo);
    half2* kh = reinterpret_cast<half2*>(&ko);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      qh[i] = __floats2half2_rn(qa[2 * i] * qMul, qa[2 * i + 1] * qMul);
      kh[i] = __floats2half2_rn(ka[2 * i] * inv,  ka[2 * i + 1] * inv);
    }
    const size_t outOff = ((size_t)row * T + t) * 256u + c;
    *reinterpret_cast<uint4*>(qMean + outOff) = qo;
    *reinterpret_cast<uint4*>(kMean + outOff) = ko;
    return;
  }
  // Generic fallback (multiple of 64 or 32; step 64 halves = 1 half2/lane -> coalesced 128 B).
  for (int c0 = 0; c0 < W; c0 += 64) {
    const int c = c0 + lane * 2;
    if (c < W) {
      float q0 = 0.f, q1 = 0.f, k0 = 0.f, k1 = 0.f;
      for (int j = 0; j < tLen; ++j) {
        const half2 qv = *reinterpret_cast<const half2*>(base + (size_t)j * posStride + c);
        const half2 kv = *reinterpret_cast<const half2*>(base + (size_t)j * posStride + W + c);
        const float2 qf = __half22float2(qv);
        const float2 kf = __half22float2(kv);
        q0 += qf.x; q1 += qf.y;
        k0 += kf.x; k1 += kf.y;
      }
      if (qBias) {
        q0 += (float)tLen * qBias[c];
        q1 += (float)tLen * qBias[c + 1];
      }
      const size_t outOff = ((size_t)row * T + t) * (size_t)W + c;
      *reinterpret_cast<half2*>(qMean + outOff) = __floats2half2_rn(q0 * qMul, q1 * qMul);
      *reinterpret_cast<half2*>(kMean + outOff) = __floats2half2_rn(k0 * inv,  k1 * inv);
    }
  }
#else
  (void)qkvg; (void)n; (void)rows; (void)T; (void)W; (void)qScaleLog2E; (void)qBias; (void)rowStride; (void)posStride; (void)qMean; (void)kMean;
#endif
}

// Per-64x64 tile max over bias[h][q][k] (already scaled by LOG2E).
__global__ void __launch_bounds__(128, 4) biasMaxTileSm89K(
    const half* __restrict__ bias, int n, int stride, int T, float* __restrict__ bMax) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const int qt = blockIdx.x, kt = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, k0 = kt * 64;
  const int qCnt = min(64, n - q0), kCnt = min(64, n - k0);
  const size_t hOff = (size_t)h * (size_t)n * (size_t)stride;
  float mx = -1e30f;
  for (int ql = warp; ql < qCnt; ql += 4) {
    const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
    if (lane < kCnt) { const float v = __half2float(row[lane]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
    if (lane + 32 < kCnt) { const float v = __half2float(row[lane + 32]); mx = isfinite(v) ? fmaxf(mx, v) : 1e30f; }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  __shared__ float sMx[4];
  if (lane == 0) sMx[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    const float mAll = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
    bMax[((size_t)h * T + qt) * T + kt] = mAll;
  }
#else
  (void)bias; (void)n; (void)stride; (void)T; (void)bMax;
#endif
}

// Per-(rg4, head) selector: 64 threads, 8.25 KiB SMEM (supports any heads <= 16).
__global__ void __launch_bounds__(64, 6) seerRg4HeadMeanMaskSm89K(
    int rows, int rowBase, int T, int W, int heads, int topK, uint32_t spDiag, uint64_t chainFloor,
    const half* __restrict__ qMean, const half* __restrict__ kMean,
    const float* __restrict__ bMax, uint64_t* __restrict__ itemMask) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const int g = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = g * 4, rEnd = min(rows, r0 + 4), rCnt = max(1, rEnd - r0);
  const float invR = 1.f / (float)rCnt;
  __shared__ half sQ[64][32];
  __shared__ half sK[64][34]; // +2 pad halves avoids 2-way bank conflicts
  bool badInput = false;
  const int hBase = h * 32;
  const int total = T * 32;
  for (int idx = tid; idx < total; idx += 64) {
    const int t = idx >> 5, d = idx & 31;
    float sq = 0.f, sk = 0.f;
    for (int r = r0; r < rEnd; ++r) {
      const size_t off = ((size_t)r * T + t) * (size_t)W + hBase + d;
      const float qv = __half2float(qMean[off]);
      const float kv = __half2float(kMean[off]);
      if (!isfinite(qv) || !isfinite(kv)) badInput = true;
      sq += qv; sk += kv;
    }
    sQ[t][d] = __float2half_rn(sq * invR);
    sK[t][d] = __float2half_rn(sk * invR);
  }
  const bool denseGroup = __syncthreads_or(badInput) != 0;
  const uint64_t fullM = (T >= 64) ? ~0ull : ((1ull << T) - 1ull);
  const int kWant = min(max(topK, 3), T);
  const size_t maskBase = ((size_t)g * heads + h) * (size_t)T;
  const size_t bBase = (size_t)h * T * T;
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= T) return -1e30f;
    const half* qP = &sQ[qt][0];
    const half* kP = &sK[kt][0];
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 32; ++d) dot = fmaf(__half2float(qP[d]), __half2float(kP[d]), dot);
    const float bm = bMax[bBase + (size_t)qt * T + kt];
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
  };
  for (int qt = warp; qt < T; qt += 2) {
    uint64_t m = 0ull;
    if (denseGroup || kWant >= T) {
      m = fullM;
    } else {
      float rem0 = scoreTile(qt, lane);
      float rem1 = scoreTile(qt, lane + 32);
      for (int sel = 0; sel < kWant; ++sel) {
#if LF_SEER_SM89_MIN_REDUX
        float bestV = fmaxf(rem0, rem1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          bestV = fmaxf(bestV, __shfl_xor_sync(0xffffffffu, bestV, o));
        }
#else
        float bestV = (rem1 > rem0) ? rem1 : rem0;
        int bestI = (rem1 > rem0) ? (lane + 32) : lane;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
          if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
#endif
        if (bestV >= 1e29f) { m = fullM; break; }
        if (bestV <= -1e29f) break;
#if LF_SEER_SM89_MIN_REDUX
        // Ties select the lowest tile, including ties between the two lane groups.
        const int first = rem0 == bestV ? lane : (rem1 == bestV ? lane + 32 : 64);
        const int bestI = __reduce_min_sync(0xffffffffu, first);
#endif
        m |= (1ull << bestI);
        if (lane == bestI) rem0 = -1e30f;
        if (lane + 32 == bestI) rem1 = -1e30f;
      }
      if (spDiag & 1u) {
        m |= (1ull << qt);
        if (spDiag & 4u) {
          if (qt > 0) m |= (1ull << (qt - 1));
          if (qt + 1 < T) m |= (1ull << (qt + 1));
        }
      }
      // Both consumers read the finished mask. The chunk may start inside a
      // tile, so pin each endpoint of the four-row group in global coordinates.
      if (spDiag & 2u) {
        const int first = (rowBase + r0) >> 6;
        const int last = (rowBase + rEnd - 1) >> 6;
        m |= (1ull << first) | (1ull << last);
        if (spDiag & 8u) {
          if (first > 0) m |= 1ull << (first - 1);
          if (last + 1 < T) m |= 1ull << (last + 1);
        }
      }
      m = (m | chainFloor) & fullM;
      if (__popcll(m) < 3) m = (m | 7ull) & fullM;
    }
    if (lane == 0) itemMask[maskBase + (size_t)qt] = m;
  }
#else
  (void)rows; (void)rowBase; (void)T; (void)W; (void)heads; (void)topK; (void)spDiag; (void)chainFloor; (void)qMean; (void)kMean; (void)bMax; (void)itemMask;
#endif
}

// Sparse clone of flash8hSm12K<2, 2, 4, 2, true, NOGATE, QG_PACK> (BQ=64, RR=4, BK=64, 49,152 B SMEM, 2 CTAs/SM).
// Maps 1-to-1 onto (rg, h, qt) mask bits with 0 row/qt union dilution.
template <bool NOGATE, bool QG_PACK>
__global__ void __launch_bounds__(256, 2) flash8hSeerSm89K(
    const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
    const half* __restrict__ bias, int biasStride, half* __restrict__ out,
    int n, int NK, int heads, size_t rows, int sw, unsigned* __restrict__ pvOvf,
    const float* __restrict__ vCorr, const uint64_t* __restrict__ itemMask, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  constexpr int WARPS = 2, MT = 2, RR = 4, D = 32, BK = 64, THR = WARPS * RR * 32, BQ = WARPS * MT * 16, NT = 8, C8 = 8, C16 = 4;
  constexpr int SB = BQ * BK * 2 + 2 * RR * BK * 32;
  static_assert(2 * SB == 49152 && (size_t)WARPS * RR * MT * 16 * 64 <= 2 * SB, "48 KB smem for 2 blk/SM");
  extern __shared__ __align__(16) uint8_t f8hSm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const int rr = warp / WARPS, wq = warp % WARPS, W = heads * D;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
  }
  const int h = (int)(b / (unsigned)perHead), rg = (int)(b % (unsigned)perHead), q0 = (int)qt * BQ;
  const size_t row0 = (size_t)rg * RR;
  const bool warpLive = q0 + wq * MT * 16 < n;
  auto asH2 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
  auto asU32 = [](__half2 x) -> uint32_t { return *reinterpret_cast<const uint32_t*>(&x); };
  auto mulU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmul2(asH2(a), asH2(b2))); };
  auto maxU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmax2(asH2(a), asH2(b2))); };

  const half* biasH = bias + (size_t)h * n * biasStride;
  const uint8_t* K8H = K8 + h * 32;
  const uint8_t* Vt8H = Vt8 + (size_t)(h * 32) * NK;

  const int hBr = tid / C8, hBc = (tid % C8) * 8, hKc = tid & 1, hKr = (tid >> 1) % BK, hKx = (tid >> 1) / BK;
  const int hVc = tid % C16, hVr = (tid / C16) % 32, hVx = tid / (C16 * 32);
  const uint32_t hBd = hBr * BK * 2 + (((tid % C8) ^ (hBr & 7)) << 4);
  const uint32_t hKd = BQ * BK * 2 + hKx * BK * 32 + hKr * 32 + ((hKc ^ ((hKr >> 2) & 1)) << 4);
  const uint32_t hVd = BQ * BK * 2 + RR * BK * 32 + hVx * 32 * BK + hVr * BK + ((hVc ^ ((hVr >> 1) & (C16 - 1))) << 4);
  auto hRow = [&](int x) { return row0 + x < rows ? row0 + x : rows - 1; };
  const bool hQ0 = q0 + hBr < n, hQ1 = q0 + hBr + THR / C8 < n;
  const half* const hB0 = biasH + (size_t)(q0 + hBr) * biasStride + hBc;
  const uint8_t* const hK0 = K8H + (hRow(hKx) * n + hKr) * (size_t)W + hKc * 16;
  const uint8_t* const hK1 = K8H + (hRow(hKx + THR / (2 * BK)) * n + hKr) * (size_t)W + hKc * 16;
  const uint8_t* const hV0 = Vt8H + (hRow(hVx) * W + hVr) * (size_t)NK + hVc * 16;
  const uint8_t* const hV1 = Vt8H + (hRow(hVx + THR / (C16 * 32)) * W + hVr) * (size_t)NK + hVc * 16;
  auto load = [&](int j0, uint8_t* S) {
    const bool bOk = j0 + hBc < n, kOk = j0 + hKr < n, vOk = j0 + hVc * 16 < NK;
    cpAsync16(S + hBd, hQ0 && bOk ? hB0 + j0 : biasH, hQ0 && bOk);
    cpAsync16(S + hBd + (THR / C8) * BK * 2, hQ1 && bOk ? hB0 + (size_t)(THR / C8) * biasStride + j0 : biasH, hQ1 && bOk);
    cpAsync16(S + hKd, kOk ? hK0 + (size_t)j0 * W : K8H, kOk);
    cpAsync16(S + hKd + (THR / (2 * BK)) * BK * 32, kOk ? hK1 + (size_t)j0 * W : K8H, kOk);
    cpAsync16(S + hVd, vOk ? hV0 + j0 : Vt8H, vOk);
    cpAsync16(S + hVd + (THR / (C16 * 32)) * 32 * BK, vOk ? hV1 + j0 : Vt8H, vOk);
    cpCommit();
  };

  const uint64_t fullM = (T >= 64) ? ~0ull : ((1ull << T) - 1ull);
  uint64_t rem = itemMask ? itemMask[((size_t)rg * heads + h) * (size_t)T + qt] : fullM;
  if (rem == 0ull) rem = fullM;
  int ktTile = __ffsll(rem) - 1;
  rem &= rem - 1ull;
  load(ktTile * BK, f8hSm);

  uint32_t qa[MT][4], o[MT][4][2], lh[MT][2];
  __half2 mx[MT];
  {
    const size_t row = (row0 + rr < rows) ? (row0 + rr) : (rows - 1);
    const size_t qStride = QG_PACK ? (size_t)(3 * W / 2) : (size_t)(4 * W);
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
      return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(qkvg + (row * n + qi) * qStride) + h * 32 + e);
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t);      qa[m][1] = q4(qb + 8, 4 * t);
      qa[m][2] = q4(qb, 16 + 4 * t); qa[m][3] = q4(qb + 8, 16 + 4 * t);
      lh[m][0] = lh[m][1] = 0u;
      mx[m] = asH2(0xF800F800u);
#pragma unroll
      for (int d = 0; d < 4; ++d) o[m][d][0] = o[m][d][1] = 0u;
    }
  }

  auto exp2E4 = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
    const uint32_t lo = e4m3x2(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp)))));
    const uint32_t hi = e4m3x2(ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp)))));
    return lo | (hi << 16);
  };

  for (int jb = 0; ; ++jb) {
    const int j0 = ktTile * BK;
    const int liveK = n - j0;
    const bool partialK = (j0 + BK > n);
    const bool lastIter = (rem == 0ull);
    int ktNext = 0;
    if (!lastIter) {
      ktNext = __ffsll(rem) - 1;
      rem &= rem - 1ull;
    }
    uint8_t* S = f8hSm + (jb & 1) * SB;
    cpWait<0>();
    __syncthreads();
    if (!lastIter) load(ktNext * BK, f8hSm + ((jb + 1) & 1) * SB);
    if (warpLive) {
      const uint8_t* Bs = S;
      const int kLane = (((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4);
      const uint8_t* Ks = S + BQ * BK * 2 + rr * BK * 32 + kLane;
      const uint8_t* Vs = S + BQ * BK * 2 + RR * BK * 32 + rr * 32 * BK;
      uint32_t s[MT][NT][2];
#pragma unroll
      for (int np = 0; np < NT / 2; ++np) {
        uint32_t kb[4];
        if (!(partialK && np * 16 >= liveK)) ldsm4(kb, Ks + np * 512);
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int nt = np * 2 + e;
            if (partialK && nt * 8 >= liveK) { s[m][nt][0] = s[m][nt][1] = 0xFC00FC00u; continue; }
            const uint8_t* bp = Bs + (wq * MT + m) * 16 * BK * 2 + ((nt ^ g) << 4) + t * 4;
            s[m][nt][0] = *reinterpret_cast<const uint32_t*>(bp + g * BK * 2);
            s[m][nt][1] = *reinterpret_cast<const uint32_t*>(bp + (g + 8) * BK * 2);
            mma8h(s[m][nt], qa[m], kb[e * 2], kb[e * 2 + 1]);
          }
      }
      if (partialK) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
          for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              if (kk >= n) s[m][nt][r] = 0xFC00FC00u;
              else if (kk + 1 >= n) s[m][nt][r] = (s[m][nt][r] & 0xFFFFu) | 0xFC000000u;
            }
        }
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint32_t a = s[m][0][0], b2 = s[m][0][1];
#pragma unroll
        for (int nt = 1; nt < NT; ++nt) { a = maxU(a, s[m][nt][0]); b2 = maxU(b2, s[m][nt][1]); }
        uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
        const bool need = (jb == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
        if (__any_sync(0xFFFFFFFFu, need)) {
          bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
          bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
          const __half2 nm = __hmax2(mx[m], asH2(bm));
          const uint32_t sc = (jb == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
          mx[m] = nm;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
            lh[m][r] = mulU(lh[m][r], sr);
#pragma unroll
            for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
          }
        }
      }
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        if (partialK && kt * 32 >= liveK) continue;
        uint32_t pa[MT][4];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));
          const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
#pragma unroll
          for (int x = 0; x < 4; ++x)
            pa[m][x] = partialK && (kt * 4 + (x & 2)) * 8 >= liveK ? 0u
                       : exp2E4(s[m][kt * 4 + (x & 2)][x & 1], s[m][kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
          mma8h(lh[m], pa[m], 0x38383838u, 0x38383838u);
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int r = et * 8 + (mi >> 1) * 8 + l7, c = kt * 2 + (mi & 1);
          uint32_t vb[4];
          ldsm4(vb, Vs + r * BK + ((c ^ ((r >> 1) & (C16 - 1))) << 4));
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            mma8h(o[m][et], pa[m], vb[0], vb[1]);
            mma8h(o[m][et + 1], pa[m], vb[2], vb[3]);
          }
        }
      }
      if (!lastIter) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
          for (int d = 1; d < 4; ++d) {
            om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu);
            om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu);
          }
          const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
          const uint32_t kf = asU32(__hmax2(__hgt2(asH2(__byte_perm(lh[m][0], lh[m][1], 0x5410u)), asH2(0x60006000u)),
                                            __hgt2(asH2(om), asH2(0x70007000u))));
          if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
            uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
            kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
            mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
            const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
              lh[m][r] = mulU(lh[m][r], sr);
#pragma unroll
              for (int d = 0; d < 4; ++d) o[m][d][r] = mulU(o[m][d][r], sr);
            }
          }
        }
      }
    }
    if (lastIter) break;
    ktTile = ktNext;
  }

  __syncthreads();
  const size_t row = row0 + rr;
  if (row >= rows || !warpLive) return;
  uint8_t* Os = f8hSm + (size_t)warp * (MT * 16 * 64);
  float2 vc[4] = {};
  if (vCorr) {
#pragma unroll
    for (int d = 0; d < 4; ++d)
      vc[d] = __ldg(reinterpret_cast<const float2*>(vCorr + h * 32 + d * 8 + t * 2));
  }
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t lu = lh[m][r];
      const float inv = ((lu & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / __low2float(asH2(lu)));
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 ov = __half22float2(asH2(o[m][d][r]));
        const float vx = vCorr ? fmaf(ov.x, inv, vc[d].x) : (ov.x * inv);
        const float vy = vCorr ? fmaf(ov.y, inv, vc[d].y) : (ov.y * inv);
        *reinterpret_cast<uint32_t*>(Os + (m * 16 + g + r * 8) * 64 + d * 16 + t * 4) =
            asU32(__floats2half2_rn(vx, vy));
      }
    }
  __syncwarp();
  auto gate = [&](uint32_t v, uint32_t gt) -> uint32_t {
    const float2 a = __half22float2(asH2(v)), f = __half22float2(asH2(gt));
    return asU32(__floats2half2_rn(a.x / (1.f + __expf(-f.x)), a.y / (1.f + __expf(-f.y))));
  };
  uint32_t bad = 0u;
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {
    const int idx = lane + 32 * i, rw = idx >> 2, c = idx & 3, q = q0 + wq * MT * 16 + rw;
    if (q < n) {
      uint4 v = *reinterpret_cast<const uint4*>(Os + rw * 64 + c * 16);
      bad |= ((v.x & 0x7C00u) == 0x7C00u) | ((v.x & 0x7C000000u) == 0x7C000000u) |
             ((v.y & 0x7C00u) == 0x7C00u) | ((v.y & 0x7C000000u) == 0x7C000000u) |
             ((v.z & 0x7C00u) == 0x7C00u) | ((v.z & 0x7C000000u) == 0x7C000000u) |
             ((v.w & 0x7C00u) == 0x7C00u) | ((v.w & 0x7C000000u) == 0x7C000000u);
      if constexpr (!NOGATE) {
        const size_t qStrideE = QG_PACK ? (size_t)(3 * W / 2) : (size_t)(4 * W);
        const size_t gOffE = QG_PACK ? (size_t)(W / 2) : (size_t)(3 * W);
        const uint4 gt = *reinterpret_cast<const uint4*>(qkvg + ((row * n + q) * qStrideE) + gOffE + h * 32 + c * 8);
        v.x = gate(v.x, gt.x); v.y = gate(v.y, gt.y); v.z = gate(v.z, gt.z); v.w = gate(v.w, gt.w);
      } else {
        (void)gate;
      }
      *reinterpret_cast<uint4*>(out + ((row * n + q) * (size_t)W) + h * 32 + c * 8) = v;
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out; (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)pvOvf; (void)vCorr; (void)itemMask; (void)T;
#endif
}

bool ready() {
  constexpr int B12 = 49152;
  cudaFuncAttributes a[4]{};
  const auto ok = [](const cudaFuncAttributes& x) {
    return x.ptxVersion >= 89 && x.binaryVersion == 89 && x.numRegs > 4 && x.maxThreadsPerBlock >= 256 && x.sharedSizeBytes <= (size_t)B12;
  };
  if (cudaFuncGetAttributes(&a[0], flash8hSeerSm89K<false, false>) != cudaSuccess || !ok(a[0]) ||
      cudaFuncGetAttributes(&a[1], flash8hSeerSm89K<false, true>) != cudaSuccess || !ok(a[1]) ||
      cudaFuncGetAttributes(&a[2], flash8hSeerSm89K<true, false>) != cudaSuccess || !ok(a[2]) ||
      cudaFuncGetAttributes(&a[3], flash8hSeerSm89K<true, true>) != cudaSuccess || !ok(a[3])) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(flash8hSeerSm89K<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, B12) != cudaSuccess ||
      cudaFuncSetAttribute(flash8hSeerSm89K<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, B12) != cudaSuccess ||
      cudaFuncSetAttribute(flash8hSeerSm89K<true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, B12) != cudaSuccess ||
      cudaFuncSetAttribute(flash8hSeerSm89K<true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, B12) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launchFlash8h(bool nogate, bool qgPack, const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
                   const half* bias, int biasStride, half* out, int n, int NK, int heads, size_t rows,
                   int sw, unsigned* pvOvf, const float* vCorr, cudaStream_t stream) {
  auto& m = meta();
  const int T = (n + 63) / 64;
  const int rg4 = ((int)rows + 3) / 4;
  const int W = heads * 32;
#if LF_SEER_SM89_FUSE_GIN
  const bool haveFused = (m.fusedQkvg == qkvg && m.fusedK8 == K8 && m.fusedN == n && m.fusedRows == rows);
  m.fusedQkvg = nullptr; m.fusedK8 = nullptr; m.fusedN = 0; m.fusedRows = 0;
#endif
  const bool saturated = maskSaturated(n);
  const uint64_t* maskPtr = nullptr;
  if (saturated) {
    clearBMax();
  } else {
#if LF_SEER_SM89_FUSE_GIN
    if (!haveFused) {
      if (qgPack) seerMeanQ8K8Sm89K<true><<<dim3(T, rg4), 128, 0, stream>>>(qkvg, K8, n, (int)rows, T, W, m.qMean, m.kMean);
      else        seerMeanQ8K8Sm89K<false><<<dim3(T, rg4), 128, 0, stream>>>(qkvg, K8, n, (int)rows, T, W, m.qMean, m.kMean);
    }
#else
    if (qgPack) seerMeanQ8K8Sm89K<true><<<dim3(T, rg4), 128, 0, stream>>>(qkvg, K8, n, (int)rows, T, W, m.qMean, m.kMean);
    else        seerMeanQ8K8Sm89K<false><<<dim3(T, rg4), 128, 0, stream>>>(qkvg, K8, n, (int)rows, T, W, m.qMean, m.kMean);
#endif
    if (ROW_BASE == 0 || m.bMaxBias == nullptr || m.bMaxBias != bias || m.bMaxN != n || m.bMaxH != heads || m.bMaxStride != biasStride) {
      biasMaxTileSm89K<<<dim3(T, T, heads), 128, 0, stream>>>(bias, n, biasStride, T, m.bMax);
      m.bMaxBias = bias; m.bMaxN = n; m.bMaxH = heads; m.bMaxStride = biasStride;
    }
    seerRg4HeadMeanMaskSm89K<<<dim3(rg4, heads), 64, 0, stream>>>(
        (int)rows, ROW_BASE, T, W, heads, LF_SEER_SM89_K, (uint32_t)LF_SEER_SM89_DIAG, CHAIN_FLOOR_MASK,
        m.qMean, m.kMean, m.bMax, m.itemMask);
    maskPtr = m.itemMask;
  }
  dim3 g12((unsigned)T, (unsigned)(((rows + 3) / 4) * heads));
  constexpr int B12 = 49152;
  if (nogate) {
    if (qgPack) flash8hSeerSm89K<true, true><<<g12, 256, B12, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf, vCorr, maskPtr, T);
    else        flash8hSeerSm89K<true, false><<<g12, 256, B12, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf, vCorr, maskPtr, T);
  } else {
    if (qgPack) flash8hSeerSm89K<false, true><<<g12, 256, B12, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf, vCorr, maskPtr, T);
    else        flash8hSeerSm89K<false, false><<<g12, 256, B12, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw, pvOvf, vCorr, maskPtr, T);
  }
}

const uint64_t* buildMaskF16(const half* qkvg, const half* bias, int biasStride, int n, int heads, size_t rows,
                             float scale, const float* qBias, size_t rowStride, size_t posStride,
                             cudaStream_t stream, int& outT64) {
  auto& m = meta();
  const int T = (n + 63) / 64;
  const int rg4 = ((int)rows + 3) / 4;
  const int W = heads * 32;
  constexpr float LOG2E = 1.4426950408889634f;
#if LF_SEER_SM89_FUSE_GIN
  const bool haveFused = (m.fusedQkvg == qkvg && m.fusedK8 == nullptr && m.fusedN == n && m.fusedRows == rows && qBias == nullptr);
  m.fusedQkvg = nullptr; m.fusedK8 = nullptr; m.fusedN = 0; m.fusedRows = 0;
#endif
  if (maskSaturated(n)) {
    clearBMax();
    outT64 = T;
    return nullptr;
  }
#if LF_SEER_SM89_FUSE_GIN
  if (!haveFused) {
    seerMeanF16Sm89K<<<dim3(T, rg4), 128, 0, stream>>>(
        qkvg, n, (int)rows, T, W, scale * LOG2E, qBias, rowStride, posStride, m.qMean, m.kMean);
  }
#else
  seerMeanF16Sm89K<<<dim3(T, rg4), 128, 0, stream>>>(
      qkvg, n, (int)rows, T, W, scale * LOG2E, qBias, rowStride, posStride, m.qMean, m.kMean);
#endif
  if (ROW_BASE == 0 || m.bMaxBias == nullptr || m.bMaxBias != bias || m.bMaxN != n || m.bMaxH != heads || m.bMaxStride != biasStride) {
    biasMaxTileSm89K<<<dim3(T, T, heads), 128, 0, stream>>>(bias, n, biasStride, T, m.bMax);
    m.bMaxBias = bias; m.bMaxN = n; m.bMaxH = heads; m.bMaxStride = biasStride;
  }
  seerRg4HeadMeanMaskSm89K<<<dim3(rg4, heads), 64, 0, stream>>>(
      (int)rows, ROW_BASE, T, W, heads, LF_SEER_SM89_K, (uint32_t)LF_SEER_SM89_DIAG, CHAIN_FLOOR_MASK,
      m.qMean, m.kMean, m.bMax, m.itemMask);
  outT64 = T;
  return m.itemMask;
}


#if LF_SEER_SM89_FUSE_GIN
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
__device__ __forceinline__ uint32_t smAddr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cpAsync16U(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm4U(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816F(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816H(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int g16Sw32(int row, int c8) {
  return row * 32 + (c8 ^ (((row >> 1) & 3) << 3));
}
template <class RowFn>
__device__ __forceinline__ void g16LnWarp16C256Bf16(
    const __nv_bfloat16* __restrict__ pair, const float* __restrict__ sc,
    const float* __restrict__ of, half* __restrict__ myX, int lane, RowFn rowFn) {
  constexpr int C = 256, V8 = 1, B = 4;
  float sv[8], ov[8];
  const int ch0 = lane * 8;
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch0));
  const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch0));
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + ch0 + 4));
  const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + ch0 + 4));
  sv[0]=s0.x; sv[1]=s0.y; sv[2]=s0.z; sv[3]=s0.w;
  sv[4]=s1.x; sv[5]=s1.y; sv[6]=s1.z; sv[7]=s1.w;
  ov[0]=o0.x; ov[1]=o0.y; ov[2]=o0.z; ov[3]=o0.w;
  ov[4]=o1.x; ov[5]=o1.y; ov[6]=o1.z; ov[7]=o1.w;
#pragma unroll 1
  for (int rr = 0; rr < 16; rr += B) {
    uint4 w[B];
    bool real[B];
#pragma unroll
    for (int bi = 0; bi < B; ++bi) {
      const size_t sr = rowFn(rr + bi);
      real[bi] = (sr != ~(size_t)0);
      const __nv_bfloat16* xp = pair + (real[bi] ? sr * (size_t)C : 0);
      w[bi] = real[bi] ? __ldg(reinterpret_cast<const uint4*>(xp + ch0))
                       : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int bi = 0; bi < B; ++bi) {
      const int rl = rr + bi;
      float v[8], s = 0.f;
      if (real[bi]) {
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&w[bi]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h + 2 * e));
          v[2 * e] = f.x; v[2 * e + 1] = f.y;
          s += f.x + f.y;
        }
      } else {
#pragma unroll
        for (int k = 0; k < V8 * 8; ++k) v[k] = 0.f;
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s * (1.f / (float)C);
      float qd = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) { const float d = v[k] - mean; qd += d * d; }
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const bool finMean = ((__float_as_uint(mean) & 0x7f800000u) < 0x7f800000u);
      const float inv = (qd == 0.f && finMean) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);
      uint4 o4; half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        oh[e] = __floats2half2_rn(
            __fmaf_rn((v[2 * e]     - mean) * inv, sv[2 * e],     ov[2 * e]),
            __fmaf_rn((v[2 * e + 1] - mean) * inv, sv[2 * e + 1], ov[2 * e + 1]));
      }
      const int kc = ch0 >> 5, c8 = ch0 & 24;
      *reinterpret_cast<uint4*>(myX + (size_t)kc * 512 + g16Sw32(rl, c8)) = o4;
    }
  }
}
#endif

// Tile-aligned C=256 clone of gridIn16RegFused80K<256, bf16, TR, true, false, 4>
// with exact sequential FP32 Q/K 64-token mean reduction fused in SMEM (40 KB, 2 CTAs/SM).
template <bool TR>
__global__ void __launch_bounds__(128, 2)
gridIn16SeerSm89K(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                   const half* __restrict__ packedW, const float* __restrict__ gateBias,
                   half* __restrict__ qkvgOut, half* __restrict__ bias,
                   int n, int stride, int heads, int Wd, bool swapBias,
                   int r0, int rows, int T, float qScaleLog2E,
                   half* __restrict__ qMean, half* __restrict__ kMean) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  constexpr int C = 256, KS = 16, KC = 8, STAGES = 4, NQ = 1024, NT64 = 16;
  constexpr size_t STAGE_BYTES = 4096;
  constexpr size_t WARP_X = (size_t)16 * (size_t)C * sizeof(half);
  constexpr size_t WB_OFF = (size_t)128 * (size_t)C;
  constexpr size_t S_TILE_OFF = (size_t)STAGES * STAGE_BYTES;
  constexpr int S_STRIDE = 72; // 144 B (16B aligned), 2 tiles * 64 * 72 * 2 B = 18432 B <= 24576 B

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = smAddr(smem);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int pairIdx = warp >> 1, sub = warp & 1;
  const size_t totalTiles = (size_t)rows * (size_t)T;
  const size_t tileIdx = (size_t)blockIdx.x * 2u + (size_t)pairIdx;
  const bool tileLive = (tileIdx < totalTiles);
  const int localRow = tileLive ? (int)(tileIdx / (size_t)T) : 0;
  const int t64 = tileLive ? (int)(tileIdx - (size_t)localRow * (size_t)T) : 0;
  const int globalRow = r0 + localRow;
  const int jBase = t64 * 64 + sub * 32;
  const int tLen = tileLive ? min(64, n - t64 * 64) : 0;

  if (bias) {
    const half* WbSlab = packedW + (size_t)NQ * (size_t)C;
    for (int it = 0; it < C / 64; ++it) {
      const int idx = it * 128 + tid;
      const int kc = idx >> 6, inK = idx & 63, h = inK >> 2, c8 = (inK & 3) * 8;
      cpAsync16U(smBase + (uint32_t)(WB_OFF + (size_t)kc * 1024 + (size_t)g16Sw32(h, c8) * 2),
                 WbSlab + (size_t)idx * 8, true);
    }
    cpCommit();
  }

  uint32_t xa[2][KS][4];
  half* myX = reinterpret_cast<half*>(smem + (size_t)warp * WARP_X);
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  const uint32_t aLd0 = (uint32_t)(g16Sw32(lane & 15, (lane >> 4) * 8) * 2);

  auto srcOf = [&](int rl) -> size_t {
    const int j = jBase + rl;
    if (!tileLive || j >= n) return ~(size_t)0;
    if constexpr (!TR) return (size_t)globalRow * (size_t)n + (size_t)j;
    return (size_t)j * (size_t)n + (size_t)globalRow;
  };

  g16LnWarp16C256Bf16(pair, sc, of, myX, lane, [&](int rl) -> size_t { return srcOf(rl); });
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    const uint32_t base = myXBase + (uint32_t)(kc * 1024);
    ldsm4U(xa[0][kc * 2],     base + aLd0);
    ldsm4U(xa[0][kc * 2 + 1], base + (aLd0 ^ 32u));
  }
  __syncwarp();

  g16LnWarp16C256Bf16(pair, sc, of, myX, lane, [&](int rl) -> size_t { return srcOf(16 + rl); });
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    const uint32_t base = myXBase + (uint32_t)(kc * 1024);
    ldsm4U(xa[1][kc * 2],     base + aLd0);
    ldsm4U(xa[1][kc * 2 + 1], base + (aLd0 ^ 32u));
  }

  const uint32_t dB0 = (uint32_t)(g16Sw32(tid >> 2, (tid & 3) * 8) * 2);
  const int bRow0 = (lane & 7) + 8 * (lane >> 4), bC8 = ((lane >> 3) & 1) * 8;
  const uint32_t ldB0 = (uint32_t)(g16Sw32(bRow0, bC8) * 2);

  const int totalSteps = NT64 * KC;
  auto issueSlice = [&](int step) {
    const bool ok = (step < totalSteps);
    const uint32_t dst = smBase + (uint32_t)((size_t)(step & (STAGES - 1)) * STAGE_BYTES) + dB0;
    const half* src = packedW + (size_t)(ok ? step : 0) * 2048 + tid * 8;
    cpAsync16U(dst, src, ok);
    cpAsync16U(dst + 2048u, src + 1024, ok);
    cpCommit();
  };

  if (bias) cpWait<0>();
  __syncthreads();

  if (bias) {
    float bacc[2][2][4] = {};
    const int bbRow = (lane & 7) + 8 * (lane >> 4), bbC8 = ((lane >> 3) & 1) * 8;
    const uint32_t bLd0 = (uint32_t)(g16Sw32(bbRow, bbC8) * 2);
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const uint32_t wbSlice = smBase + (uint32_t)(WB_OFF + (size_t)kc * 1024);
      uint32_t bf0[4], bf1[4];
      ldsm4U(bf0, wbSlice + bLd0);
      ldsm4U(bf1, wbSlice + (bLd0 ^ 32u));
      mma16816F(bacc[0][0], xa[0][kc * 2],     bf0[0], bf0[1]);
      mma16816F(bacc[0][1], xa[0][kc * 2],     bf0[2], bf0[3]);
      mma16816F(bacc[0][0], xa[0][kc * 2 + 1], bf1[0], bf1[1]);
      mma16816F(bacc[0][1], xa[0][kc * 2 + 1], bf1[2], bf1[3]);
      mma16816F(bacc[1][0], xa[1][kc * 2],     bf0[0], bf0[1]);
      mma16816F(bacc[1][1], xa[1][kc * 2],     bf0[2], bf0[3]);
      mma16816F(bacc[1][0], xa[1][kc * 2 + 1], bf1[0], bf1[1]);
      mma16816F(bacc[1][1], xa[1][kc * 2 + 1], bf1[2], bf1[3]);
    }
    __syncthreads();
    half* Ob = reinterpret_cast<half*>(smem + WB_OFF) + (size_t)warp * 512;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int hBase = nt * 8 + tig * 2;
        Ob[hBase * 32 + rl0]       = __float2half(bacc[mt][nt][0] * LOG2E_F);
        Ob[(hBase + 1) * 32 + rl0] = __float2half(bacc[mt][nt][1] * LOG2E_F);
        Ob[hBase * 32 + rl1]       = __float2half(bacc[mt][nt][2] * LOG2E_F);
        Ob[(hBase + 1) * 32 + rl1] = __float2half(bacc[mt][nt][3] * LOG2E_F);
      }
    }
    __syncwarp();
    const int j = jBase + lane;
    const bool okB = tileLive && (j < n);
    const int aIdx = TR ? j : globalRow, bIdx = TR ? globalRow : j;
    const int bi = swapBias ? bIdx : aIdx, bj = swapBias ? aIdx : bIdx;
    const size_t baseOff = (size_t)bi * (size_t)stride + (size_t)bj;
    const bool doPad = okB && (stride > n) && (bj + 1 == n);
    for (int h = 0; h < heads; ++h) {
      if (okB) {
        half* dst = bias + (size_t)h * (size_t)n * (size_t)stride + baseOff;
        *dst = Ob[h * 32 + lane];
        if (doPad) {
#pragma unroll 1
          for (int pj = n; pj < stride; ++pj) dst[pj - bj] = __float2half(0.f);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issueSlice(s);

  auto runSlice = [&](uint32_t stB, int kc, float (&acc)[2][8][4]) {
    const uint32_t ldB1 = ldB0 ^ 32u;
    const int ks0 = kc * 2, ks1 = kc * 2 + 1;
    uint32_t bf[2][4];
    ldsm4U(bf[0], stB + ldB0);
    ldsm4U(bf[1], stB + ldB0 + 1024u);
    auto mmaPair = [&](int ks, int j0, const uint32_t (&breg)[4]) {
      mma16816F(acc[0][j0],     xa[0][ks], breg[0], breg[1]);
      mma16816F(acc[0][j0 + 1], xa[0][ks], breg[2], breg[3]);
      mma16816F(acc[1][j0],     xa[1][ks], breg[0], breg[1]);
      mma16816F(acc[1][j0 + 1], xa[1][ks], breg[2], breg[3]);
    };
    mmaPair(ks0, 0, bf[0]);
    ldsm4U(bf[0], stB + ldB0 + 2048u);
    mmaPair(ks0, 2, bf[1]);
    ldsm4U(bf[1], stB + ldB0 + 3072u);
    mmaPair(ks0, 4, bf[0]);
    ldsm4U(bf[0], stB + ldB1);
    mmaPair(ks0, 6, bf[1]);
    ldsm4U(bf[1], stB + ldB1 + 1024u);
    mmaPair(ks1, 0, bf[0]);
    ldsm4U(bf[0], stB + ldB1 + 2048u);
    mmaPair(ks1, 2, bf[1]);
    ldsm4U(bf[1], stB + ldB1 + 3072u);
    mmaPair(ks1, 4, bf[0]);
    mmaPair(ks1, 6, bf[1]);
  };

  half* sTile = reinterpret_cast<half*>(smem + S_TILE_OFF);
  const int gate0 = 3 * Wd;
  for (int t = 0; t < NT64; ++t) {
    float acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nj = 0; nj < 8; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0.f;

    const int baseStep = t * KC;
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      const int step = baseStep + kc;
      cpWait<STAGES - 2>();
      __syncthreads();
      issueSlice(step + STAGES - 1);
      runSlice(smBase + (uint32_t)((size_t)(step & (STAGES - 1)) * STAGE_BYTES), kc, acc);
    }

    const int cBase = t * 64;
    const int c0 = cBase + tig * 8, c1 = cBase + 32 + tig * 8;
    const bool hasGb0 = (gateBias != nullptr) && (cBase >= gate0);
    const bool hasGb1 = (gateBias != nullptr) && (cBase + 32 >= gate0);
    const bool doMean = (t < 8);
    auto emitHalf = [&](int cStart, bool hasGb, int jOff) {
      const float4 gbA = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0)))     : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 gbB = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0) + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int tokA = sub * 32 + mt * 16 + g;
        const int tokB = tokA + 8;
        const int jA = t64 * 64 + tokA;
        const int jB = jA + 8;
        if (tileLive && jA < n) {
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(acc[mt][jOff+0][0] + gbA.x, acc[mt][jOff+0][1] + gbA.y);
          h[1] = __floats2half2_rn(acc[mt][jOff+1][0] + gbA.z, acc[mt][jOff+1][1] + gbA.w);
          h[2] = __floats2half2_rn(acc[mt][jOff+2][0] + gbB.x, acc[mt][jOff+2][1] + gbB.y);
          h[3] = __floats2half2_rn(acc[mt][jOff+3][0] + gbB.z, acc[mt][jOff+3][1] + gbB.w);
          *reinterpret_cast<uint4*>(qkvgOut + ((size_t)localRow * (size_t)n + (size_t)jA) * (size_t)NQ + cStart) = o;
          if (doMean)
            *reinterpret_cast<uint4*>(sTile + ((size_t)pairIdx * 64 + (size_t)tokA) * S_STRIDE + (cStart - cBase)) = o;
        }
        if (tileLive && jB < n) {
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(acc[mt][jOff+0][2] + gbA.x, acc[mt][jOff+0][3] + gbA.y);
          h[1] = __floats2half2_rn(acc[mt][jOff+1][2] + gbA.z, acc[mt][jOff+1][3] + gbA.w);
          h[2] = __floats2half2_rn(acc[mt][jOff+2][2] + gbB.x, acc[mt][jOff+2][3] + gbB.y);
          h[3] = __floats2half2_rn(acc[mt][jOff+3][2] + gbB.z, acc[mt][jOff+3][3] + gbB.w);
          *reinterpret_cast<uint4*>(qkvgOut + ((size_t)localRow * (size_t)n + (size_t)jB) * (size_t)NQ + cStart) = o;
          if (doMean)
            *reinterpret_cast<uint4*>(sTile + ((size_t)pairIdx * 64 + (size_t)tokB) * S_STRIDE + (cStart - cBase)) = o;
        }
      }
    };
    emitHalf(c0, hasGb0, 0);
    emitHalf(c1, hasGb1, 4);
    if (doMean) {
      __syncthreads();
      if (tileLive) {
        const int col64 = sub * 32 + lane;
        const half* sp = sTile + (size_t)pairIdx * (64 * S_STRIDE) + col64;
        float sum = 0.f;
        for (int jj = 0; jj < tLen; ++jj) sum += __half2float(sp[jj * S_STRIDE]);
        const float inv = 1.f / fmaxf((float)tLen, 1.f);
        const bool isQ = (t < 4);
        const float mul = isQ ? (qScaleLog2E * inv) : inv;
        half* dstMean = isQ ? qMean : kMean;
        const int cOut = (isQ ? t : (t - 4)) * 64 + col64;
        dstMean[((size_t)localRow * (size_t)T + (size_t)t64) * 256u + (size_t)cOut] = __float2half_rn(sum * mul);
      }
    }
  }
  cpWait<0>();
#else
  (void)pair; (void)sc; (void)of; (void)packedW; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)stride; (void)heads; (void)Wd; (void)swapBias; (void)r0; (void)rows; (void)T;
  (void)qScaleLog2E; (void)qMean; (void)kMean;
#endif
}

// Tile-aligned C=128 gated Q8+K8+VT8+G16 clone of gp12::gridInP16K<true, true, H>
// with exact sequential FP32 Q8/K8 64-token mean reduction fused directly from Ys (48 KB, 2 CTAs/SM).
template <bool H>
__global__ void __launch_bounds__(256, 2)
gridInP16SeerSm89K(const __nv_bfloat16* __restrict__ pair, const float* __restrict__ lnScale,
                   const float* __restrict__ lnOffset, const half* __restrict__ Wq,
                   half* __restrict__ out, uint8_t* __restrict__ k8, uint8_t* __restrict__ vt8,
                   int n, int row0, int rows, int wRows, bool tr,
                   const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap,
                   float q8s, unsigned* __restrict__ pvOvf, const float* __restrict__ qb,
                   bool qgPack, const float* __restrict__ vCorr, int T,
                   half* __restrict__ qMean, half* __restrict__ kMean) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  constexpr int WARPS = 8, NC = 64, C = 128, WQ = 128, NQ = 512;
  constexpr size_t STAGE = (size_t)C * NC * 2;
  constexpr int NTH = WARPS * 32, KS = C / 16, CHUNKS = 4 * WQ / NC;
  const int qStride = qgPack ? (3 * WQ / 2) : NQ;
  const int gBase = qgPack ? (WQ / 2 - 3 * WQ) : 0;
  const bool hasBias = bias != nullptr;
  const int items = CHUNKS + (hasBias ? 1 : 0);
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  unsigned char* Xs = smem + STAGE + warp * 16 * C * 2;
  unsigned char* Ys = smem + 2 * STAGE + warp * 16 * NC * 2;
  auto xAt = [](int r, int c) { return r * C * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto wAt = [](int k, int c) { return k * NC * 2 + (((c >> 3) ^ (k & 7)) << 4); };
  auto yAt16 = [](int r, int c) { return r * NC * 2 + (((c >> 3) ^ (r & 7)) << 4) + (c & 7) * 2; };
  auto yAt8 = [](int r, int c) { return r * NC + (((c >> 4) ^ ((r >> 1) & 3)) << 4) + (c & 15); };
  const unsigned nk = ((unsigned)n + 63u) & ~63u;
  const size_t totalTiles = (size_t)rows * (size_t)T;
  const size_t wTiles = (size_t)wRows * (size_t)T;
  const bool biasOnlyBlk = ((size_t)blockIdx.x * 2u >= wTiles);
  if (!hasBias && biasOnlyBlk) return;
  const int k0 = (int)threadIdx.x / (NC / 8), c0 = ((int)threadIdx.x % (NC / 8)) * 8;
  auto issueW = [&](int j, int st) {
    unsigned char* d = smem + st * STAGE;
    if (hasBias && j == CHUNKS) {
      const int k = (int)threadIdx.x >> 1, c = ((int)threadIdx.x & 1) * 8;
      cpAsync16(d + k * 48 + c * 2, Wb + k * 16 + c, true);
    } else {
#pragma unroll
      for (int it = 0; it < C * (NC / 8) / NTH; ++it) {
        const int k = k0 + it * (NTH / (NC / 8));
        cpAsync16(d + wAt(k, c0), Wq + k * NQ + j * NC + c0, true);
      }
    }
    cpCommit();
  };
  const int pairIdx = warp >> 2, sub16 = warp & 3;
  const size_t tileIdx = (size_t)blockIdx.x * 2u + (size_t)pairIdx;
  const bool tileLive = (tileIdx < totalTiles);
  const unsigned gr = tileLive ? (unsigned)(tileIdx / (size_t)T) : 0u;
  const unsigned t64 = tileLive ? (unsigned)(tileIdx - (size_t)gr * (size_t)T) : 0u;
  const unsigned p0 = t64 * 64u + (unsigned)sub16 * 16u;
  const unsigned G = (unsigned)row0 + gr;
  const int len = (!tileLive || p0 >= (unsigned)n) ? 0 : (p0 + 16u > (unsigned)n ? (n - (int)p0) : 16);
  const bool inW = tileLive && (gr < (unsigned)wRows);
  const int wlen = inW ? len : 0;
  int st = 0;
  issueW(biasOnlyBlk ? CHUNKS : 0, 0);
  {
    {
      float4 sc[8], of[8];
      ln8Weights(lnScale, lnOffset, lane, sc, of);
      ln8Rows8<16, 1>([&](int r) {
          const bool ok = r < len;
          const __nv_bfloat16* x = pair + (!ok ? 0 : tr ? (size_t)(p0 + r) * n + G : (size_t)G * n + p0 + r) * C;
          return [=](int c) { return ok ? *reinterpret_cast<const uint2*>(x + c) : make_uint2(0u, 0u); };
        }, sc, of, 0, lane,
        [&](int r, int c, float4 y) {
          const half2 lo = __floats2half2_rn(y.x, y.y), hi = __floats2half2_rn(y.z, y.w);
          *reinterpret_cast<uint2*>(Xs + xAt(r, c)) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        });
    }
    __syncwarp();
    uint32_t xa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4U(xa[ks], smAddr(Xs + xAt(lane & 15, ks * 16 + (lane >> 4) * 8)));
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    const size_t pos = (size_t)gr * n + p0;
    if (!biasOnlyBlk) {
#pragma unroll 1
      for (int j = 0; j < CHUNKS; ++j, st ^= 1) {
        cpWait<0>();
        __syncthreads();
        if (j + 1 < items) issueW(j + 1, st ^ 1);
        const unsigned char* w = smem + st * STAGE;
        using AT = std::conditional_t<H, uint32_t, float>;
        AT acc[NC / 8][H ? 2 : 4] = {};
        uint32_t f[2][4];
        ldsm4t(f[0], w + wAt(kl, cl));
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
          for (int n2 = 0; n2 < NC / 16; ++n2) {
            const int cur = (ks * (NC / 16) + n2) & 1;
            if (n2 + 1 < NC / 16) ldsm4t(f[cur ^ 1], w + wAt(ks * 16 + kl, (n2 + 1) * 16 + cl));
            else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + wAt((ks + 1) * 16 + kl, cl));
            if constexpr (H) {
              mma16816H(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
              mma16816H(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
            } else {
              mma16816F(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
              mma16816F(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
            }
          }
        }
        if (qb && j * NC >= 3 * WQ) {
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + j * NC + nt * 8 + tig * 2));
            if constexpr (H) {
              const half2 bh = __floats2half2_rn(qbv.x, qbv.y);
              const half2 h0 = __hadd2(*reinterpret_cast<const half2*>(&acc[nt][0]), bh);
              const half2 h1 = __hadd2(*reinterpret_cast<const half2*>(&acc[nt][1]), bh);
              acc[nt][0] = *reinterpret_cast<const uint32_t*>(&h0);
              acc[nt][1] = *reinterpret_cast<const uint32_t*>(&h1);
            } else {
              acc[nt][0] += qbv.x; acc[nt][1] += qbv.y; acc[nt][2] += qbv.x; acc[nt][3] += qbv.y;
            }
          }
        }
        if constexpr (H) {
          if (pvOvf) {
            uint32_t ca = 0u, cb = 0u, zero = 0u;
            asm volatile("" : "+r"(zero));
#pragma unroll
            for (int nt = 0; nt < NC / 8; ++nt) {
              asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(ca) : "r"(acc[nt][0]), "r"(zero));
              asm("fma.rn.f16x2 %0, %1, %2, %0;" : "+r"(cb) : "r"(acc[nt][1]), "r"(zero));
            }
            if ((g < wlen && (ca & 0x7FFF7FFFu)) || (g + 8 < wlen && (cb & 0x7FFF7FFFu))) atomicExch(pvOvf, 1u);
          }
        }
        auto e2 = [](float a, float b) -> uint32_t {
          half2 h = __floats2half2_rn(a, b);
          return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
        };
        auto e2h = [](uint32_t h) -> uint32_t {
          __half2_raw r; r.x = (unsigned short)(h & 0xFFFFu); r.y = (unsigned short)(h >> 16);
          return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
        };
        const int cc = (j * NC) % WQ;
        if (j * NC < WQ) {
          auto e2q = [q8s](float a, float b) -> uint32_t {
            half2 h = __floats2half2_rn(a, b);
            const float2 x = __half22float2(h);
            h = __floats2half2_rn(x.x * q8s, x.y * q8s);
            return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
          };
          auto e2qh = [q8s](uint32_t h) -> uint32_t {
            const float2 x = __half22float2(*reinterpret_cast<const half2*>(&h));
            const half2 b = __floats2half2_rn(x.x * q8s, x.y * q8s);
            return __nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&b), __NV_SATFINITE, __NV_E4M3) & 0xFFFFu;
          };
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c = nt * 8 + tig * 2;
            if constexpr (H) {
              *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c)) = (uint16_t)e2qh(acc[nt][0]);
              *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2qh(acc[nt][1]);
            } else {
              *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c)) = (uint16_t)e2q(acc[nt][0], acc[nt][1]);
              *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2q(acc[nt][2], acc[nt][3]);
            }
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g;
            if (r < wlen) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(out + (pos + r) * qStride) + cc + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt8(r, tig * 16));
          }
        } else if (j * NC >= 3 * WQ) {
          const int r_base = lane >> 3, c_out = (lane & 7) * 8;
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c = nt * 8 + tig * 2;
            if constexpr (H) {
              *reinterpret_cast<uint32_t*>(Ys + yAt16(g, c)) = acc[nt][0];
              *reinterpret_cast<uint32_t*>(Ys + yAt16(g + 8, c)) = acc[nt][1];
            } else {
              *reinterpret_cast<half2*>(Ys + yAt16(g, c)) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
              *reinterpret_cast<half2*>(Ys + yAt16(g + 8, c)) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
            }
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int r = i * 4 + r_base;
            if (r < wlen) *reinterpret_cast<uint4*>(out + (pos + r) * qStride + j * NC + gBase + c_out) = *reinterpret_cast<const uint4*>(Ys + yAt16(r, c_out));
          }
        } else if (j * NC < 2 * WQ) {
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c = nt * 8 + tig * 2;
            if constexpr (H) {
              *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c)) = (uint16_t)e2h(acc[nt][0]);
              *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2h(acc[nt][1]);
            } else {
              *reinterpret_cast<uint16_t*>(Ys + yAt8(g, c)) = (uint16_t)e2(acc[nt][0], acc[nt][1]);
              *reinterpret_cast<uint16_t*>(Ys + yAt8(g + 8, c)) = (uint16_t)e2(acc[nt][2], acc[nt][3]);
            }
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g;
            if (r < wlen) *reinterpret_cast<uint4*>(k8 + (pos + r) * WQ + cc + tig * 16) = *reinterpret_cast<const uint4*>(Ys + yAt8(r, tig * 16));
          }
        } else {
          const bool odd = g & 1, a = g < wlen, b = g + 8 < wlen;
          uint32_t m[NC / 8];
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            uint32_t x, y;
            if (vCorr) {
              const float2 vc = __ldg(reinterpret_cast<const float2*>(vCorr + cc + nt * 8 + tig * 2));
              if constexpr (H) {
                const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&acc[nt][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&acc[nt][1]));
                x = a ? e2(f0.x - vc.x, f0.y - vc.y) : 0u;
                y = b ? e2(f1.x - vc.x, f1.y - vc.y) : 0u;
              } else {
                x = a ? e2(acc[nt][0] - vc.x, acc[nt][1] - vc.y) : 0u;
                y = b ? e2(acc[nt][2] - vc.x, acc[nt][3] - vc.y) : 0u;
              }
            } else {
              if constexpr (H) { x = a ? e2h(acc[nt][0]) : 0u; y = b ? e2h(acc[nt][1]) : 0u; }
              else { x = a ? e2(acc[nt][0], acc[nt][1]) : 0u; y = b ? e2(acc[nt][2], acc[nt][3]) : 0u; }
            }
            m[nt] = (x & 0xFFu) | (y & 0xFFu) << 8 | (x & 0xFF00u) << 8 | (y & 0xFF00u) << 16;
          }
#pragma unroll
          for (int nt = 0; nt < NC / 8; nt += 2) {
            const uint32_t give = odd ? (m[nt] & 0xFFFFu) | m[nt + 1] << 16 : m[nt] >> 16 | (m[nt + 1] & 0xFFFF0000u);
            const uint32_t got = __shfl_xor_sync(~0u, give, 4);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const uint32_t mine = odd ? m[nt + e] >> 16 : m[nt + e] & 0xFFFFu, his = e ? got >> 16 : got & 0xFFFFu;
              const uint32_t lo = odd ? his : mine, hi = odd ? mine : his;
              const uint32_t wd = (lo & 0xFFu) | (hi & 0xFFu) << 8 | (lo & 0xFF00u) << 8 | (hi & 0xFF00u) << 16;
              *reinterpret_cast<uint32_t*>(Ys + ((nt + e) * 8 + tig * 2 + odd) * 16 + (g >> 1) * 4) = wd;
            }
          }
          __syncwarp();
          if (inW) {
            // T * 64 == nk, so sub16 in {0..3} covers every padded 16-key slot;
            // slots with p0 >= n have wlen == 0 and Ys already zeroed.
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              uint8_t* col = vt8 + ((size_t)gr * WQ + cc + i * 32 + lane) * nk;
              *reinterpret_cast<uint4*>(col + p0) = *reinterpret_cast<const uint4*>(Ys + (i * 32 + lane) * 16);
            }
          }
        }
        if (j < 4) {
          __syncthreads();
          if (sub16 == 0 && inW) {
            const int c2 = lane * 2;
            const int tLen = min(64, n - (int)(t64 * 64u));
            float a0 = 0.f, a1 = 0.f;
            const unsigned char* baseY = smem + 2 * STAGE + (size_t)pairIdx * (4 * 16 * NC * 2);
            for (int jj = 0; jj < tLen; ++jj) {
              const int sW = jj >> 4, sR = jj & 15;
              const uint16_t w2 = *reinterpret_cast<const uint16_t*>(baseY + (size_t)sW * (16 * NC * 2) + yAt8(sR, c2));
              uint32_t h01;
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"(w2));
              const float2 f = __half22float2(*reinterpret_cast<const half2*>(&h01));
              a0 += f.x; a1 += f.y;
            }
            const float inv = 1.f / fmaxf((float)tLen, 1.f);
            half* dstMean = (j < 2) ? qMean : kMean;
            const size_t outOff = ((size_t)gr * (size_t)T + (size_t)t64) * 128u + (size_t)cc + (size_t)c2;
            *reinterpret_cast<half2*>(dstMean + outOff) = __floats2half2_rn(a0 * inv, a1 * inv);
          }
        }
        __syncwarp();
      }
    }
    if (hasBias) {
      cpWait<0>();
      __syncthreads();
      const half* w = reinterpret_cast<const half*>(smem + st * STAGE);
      float acc[2][4] = {};
      uint32_t f[2][4];
      ldsm4t(f[0], w + kl * 24 + cl);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + ((ks + 1) * 16 + kl) * 24 + cl);
        mma16816F(acc[0], xa[ks], f[cur][0], f[cur][1]);
      }
      if (swap == tr) {
        half* Bs = reinterpret_cast<half*>(Ys);
        Bs[tig * 40 + g] = __float2half(LOG2E_F * acc[0][0]); Bs[tig * 40 + 20 + g] = __float2half(LOG2E_F * acc[0][1]);
        Bs[tig * 40 + g + 8] = __float2half(LOG2E_F * acc[0][2]); Bs[tig * 40 + 20 + g + 8] = __float2half(LOG2E_F * acc[0][3]);
        __syncwarp();
        const int h = lane & 7, e = (lane >> 3) * 4;
        if (h < heads && e < len)
          *reinterpret_cast<uint2*>(bias + ((size_t)h * n + G) * stride + p0 + e) = *reinterpret_cast<const uint2*>(Bs + h * 20 + e);
      } else {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int h = tig * 2 + (e & 1), r = g + (e >> 1) * 8;
          if (h < heads && r < len) bias[((size_t)h * n + p0 + r) * stride + G] = __float2half(LOG2E_F * acc[0][e]);
        }
      }
    }
  }
#else
  (void)pair; (void)lnScale; (void)lnOffset; (void)Wq; (void)out; (void)k8; (void)vt8;
  (void)n; (void)row0; (void)rows; (void)wRows; (void)tr; (void)Wb; (void)bias;
  (void)heads; (void)stride; (void)swap; (void)q8s; (void)pvOvf; (void)qb;
  (void)qgPack; (void)vCorr; (void)T; (void)qMean; (void)kMean;
#endif
}

bool readyGridInP16() {
  constexpr size_t SM = 49152;
  cudaFuncAttributes a{}, b{};
  const auto ok = [](const cudaFuncAttributes& x) {
    return x.ptxVersion >= 89 && x.binaryVersion == 89 && x.numRegs > 4 && x.maxThreadsPerBlock >= 256 && x.sharedSizeBytes <= SM;
  };
  if (cudaFuncGetAttributes(&a, gridInP16SeerSm89K<true>) != cudaSuccess || !ok(a) ||
      cudaFuncGetAttributes(&b, gridInP16SeerSm89K<false>) != cudaSuccess || !ok(b)) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(gridInP16SeerSm89K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess ||
      cudaFuncSetAttribute(gridInP16SeerSm89K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launchGridInP16(bool h16, const __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                     const half* Wq, half* out, uint8_t* k8, uint8_t* vt8,
                     int n, int row0, int rows, int wRows, bool tr,
                     const half* Wb, half* bias, int heads, int stride, bool swap, float q8s,
                     unsigned* pvOvf, const float* qb, bool qgPack, const float* vCorr,
                     cudaStream_t stream) {
  auto& m = meta();
  const int T = (n + 63) / 64;
  const size_t totalTiles = (size_t)rows * (size_t)T;
  const unsigned grid = (unsigned)((totalTiles + 1u) / 2u);
  constexpr size_t SM = 49152;
  if (h16)
    gridInP16SeerSm89K<true><<<grid, 256, SM, stream>>>(
        pair, lnScale, lnOffset, Wq, out, k8, vt8, n, row0, rows, wRows, tr,
        Wb, bias, heads, stride, swap, q8s, pvOvf, qb, qgPack, vCorr, T, m.qMean, m.kMean);
  else
    gridInP16SeerSm89K<false><<<grid, 256, SM, stream>>>(
        pair, lnScale, lnOffset, Wq, out, k8, vt8, n, row0, rows, wRows, tr,
        Wb, bias, heads, stride, swap, q8s, pvOvf, qb, qgPack, vCorr, T, m.qMean, m.kMean);
  m.fusedQkvg = out;
  m.fusedK8 = k8;
  m.fusedN = n;
  m.fusedRows = (size_t)wRows;
}

bool readyGridIn16() {
  constexpr size_t SM = 40960;
  cudaFuncAttributes a{}, b{};
  const auto ok = [](const cudaFuncAttributes& x) {
    return x.ptxVersion >= 89 && x.binaryVersion == 89 && x.numRegs > 4 && x.maxThreadsPerBlock >= 128 && x.sharedSizeBytes <= SM;
  };
  if (cudaFuncGetAttributes(&a, gridIn16SeerSm89K<false>) != cudaSuccess || !ok(a) ||
      cudaFuncGetAttributes(&b, gridIn16SeerSm89K<true>) != cudaSuccess || !ok(b)) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(gridIn16SeerSm89K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess ||
      cudaFuncSetAttribute(gridIn16SeerSm89K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launchGridIn16(bool tr, const __nv_bfloat16* pair, const float* sc, const float* of,
                    const half* packedW, const float* gateBias, half* qkvgOut, half* bias,
                    int n, int stride, int heads, int Wd, bool swapBias,
                    int r0, int rows, float scale, cudaStream_t stream) {
  auto& m = meta();
  constexpr float LOG2E = 1.4426950408889634f;
  const int T = (n + 63) / 64;
  const size_t totalTiles = (size_t)rows * (size_t)T;
  const unsigned grid = (unsigned)((totalTiles + 1u) / 2u);
  constexpr size_t SM = 40960;
  if (tr)
    gridIn16SeerSm89K<true><<<grid, 128, SM, stream>>>(
        pair, sc, of, packedW, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias,
        r0, rows, T, scale * LOG2E, m.qMean, m.kMean);
  else
    gridIn16SeerSm89K<false><<<grid, 128, SM, stream>>>(
        pair, sc, of, packedW, gateBias, qkvgOut, bias, n, stride, heads, Wd, swapBias,
        r0, rows, T, scale * LOG2E, m.qMean, m.kMean);
  m.fusedQkvg = qkvgOut;
  m.fusedK8 = nullptr;
  m.fusedN = n;
  m.fusedRows = (size_t)rows;
}
#endif

}  // namespace seer_sm89
#endif
