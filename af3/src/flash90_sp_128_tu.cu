// Track N5-128Tile: Hopper sm_90a 128-tile (N = 4097..8192, tiles = 65..128) Mode-2 2-WG WGMMA Soft Selector.
#include "flash90_sp_128.h"

#if LF_FL_SP_128TILE != 0

static __device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
static __device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
static __device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a)); return r;
}
static __device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r;
}
#include "flash90_kern.cuh"
#include <cuda_fp8.h>
#include <type_traits>

namespace fl90 {
namespace sp128 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
static __global__ void __launch_bounds__(32) sp128Sm90aProbeK() {}
#else
static __global__ void sp128Sm90aProbeK() {}
#endif

#if LF_FL90
__device__ __forceinline__ float e4m3ToF_sp128(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)b));
  return __half2float(*reinterpret_cast<const half*>(&h2));
#else
  __nv_fp8_e4m3 x;
  *reinterpret_cast<uint8_t*>(&x) = b;
  return (float)x;
#endif
}

__device__ __forceinline__ void mma64x64x16_f32_SS(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b));
}
#endif

template <bool BIAS_T>
__global__ void __launch_bounds__(128, 4) biasTile128K(
    const half* __restrict__ bias, int n, int stride,
    float* __restrict__ bMean, float* __restrict__ bMax, uint32_t* __restrict__ dBadHead) {
#if LF_FL90
  const int qt = (int)blockIdx.x, kt = (int)blockIdx.y, h = (int)blockIdx.z;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q0 = qt * 64, k0 = kt * 64;
  const int qCnt = min(64, n - q0), kCnt = min(64, n - k0);
  const size_t hOff = (size_t)h * (size_t)n * (size_t)stride;
  float mx = -1e30f;
  float sum = 0.f;
  int cnt = 0;
  uint32_t bad = 0u;
  auto acc = [&](float v) {
    if (isnan(v) || (isinf(v) && v > 0.f)) {
      bad = 1u;
    } else if (isfinite(v)) {
      mx = fmaxf(mx, v);
      sum += v;
      ++cnt;
    }
  };
  if constexpr (BIAS_T) {
    for (int kl = warp; kl < kCnt; kl += 4) {
      const half* row = bias + hOff + (size_t)(k0 + kl) * (size_t)stride + (size_t)q0;
      if (lane < qCnt) acc(__half2float(row[lane]));
      if (lane + 32 < qCnt) acc(__half2float(row[lane + 32]));
    }
  } else {
    for (int ql = warp; ql < qCnt; ql += 4) {
      const half* row = bias + hOff + (size_t)(q0 + ql) * (size_t)stride + (size_t)k0;
      if (lane < kCnt) acc(__half2float(row[lane]));
      if (lane + 32 < kCnt) acc(__half2float(row[lane + 32]));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    sum += __shfl_xor_sync(~0u, sum, o);
    cnt += __shfl_xor_sync(~0u, cnt, o);
    bad |= __shfl_xor_sync(~0u, bad, o);
  }
  __shared__ float sMx[4], sSum[4];
  __shared__ int sCnt[4];
  __shared__ uint32_t sBad[4];
  if (lane == 0) {
    sMx[warp] = mx;
    sSum[warp] = sum;
    sCnt[warp] = cnt;
    sBad[warp] = bad;
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t anyBad = sBad[0] | sBad[1] | sBad[2] | sBad[3];
    const size_t idx = ((size_t)h * (size_t)MAX_TILES + (size_t)qt) * (size_t)MAX_TILES + (size_t)kt;
    if (anyBad) {
      atomicOr(dBadHead + h, 1u);
      bMax[idx] = 1e30f;
      bMean[idx] = 1e30f;
    } else {
      const float mAll = fmaxf(fmaxf(sMx[0], sMx[1]), fmaxf(sMx[2], sMx[3]));
      const float sumAll = sSum[0] + sSum[1] + sSum[2] + sSum[3];
      const int cntAll = sCnt[0] + sCnt[1] + sCnt[2] + sCnt[3];
      bMax[idx] = (cntAll > 0) ? mAll : -1e30f;
      bMean[idx] = (cntAll > 0) ? (sumAll / (float)cntAll) : -1e30f;
    }
  }
#else
  (void)bias; (void)n; (void)stride; (void)bMean; (void)bMax; (void)dBadHead;
#endif
}

__global__ void __launch_bounds__(128) sp128All1K(
    uint32_t* __restrict__ spBuf, int tiles, int heads, int chunkRow0, int rows, uint32_t spDiag) {
  const int g = (int)blockIdx.x, h = (int)blockIdx.y;
  const int qt = (int)threadIdx.x;
  if (qt < tiles) {
    Floor128* outMask = reinterpret_cast<Floor128*>(spBuf + HEADER_U32);
    outMask[mask128Index(g, h, qt, heads) >> 1] = { fullMask128Lo(tiles), fullMask128Hi(tiles) };
  }
  if (g == 0 && h == 0 && qt == 0) {
    spBuf[0] = BUF_TAG;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)heads;
    spBuf[4] = (uint32_t)chunkRow0;
    spBuf[5] = (uint32_t)rows;
#pragma unroll
    for (int z = 6; z < HEADER_U32; ++z) spBuf[z] = 0u;
  }
}

// LAYOUT: 0=FP16 Q/K, 1=E4M3 Q + FP16 K, 2=E4M3 Q/K interleaved, 3=E4M3 gate8 Q + kvPack K
template <int LAYOUT, int JSTRIDE>
__global__ void __launch_bounds__(256, 2) sp128WgmmaMaskK(
    const half* __restrict__ qkvg,
    const uint8_t* __restrict__ kvPack,
    int n, int rows, int chunkRow0, int tiles, int heads,
    uint32_t spDiag, int minKeep,
    uint64_t shKeyLo, uint64_t shKeyHi,
    uint64_t shAllLo, uint64_t shAllHi,
    int poolPct, int thrPct, float massFloor,
    float qScale,
    const float* __restrict__ bMean, const float* __restrict__ bMax,
    const uint32_t* __restrict__ dBadHead,
    uint32_t* __restrict__ spBuf) {
#if LF_FL90
  // 2-WG SMEM: sQ[2][64][32] (8 KiB) + sK[2][64][32] (8 KiB) + sS[2][64][132] (66 KiB) = 83,968 B.
  extern __shared__ __align__(1024) uint8_t smem[];
  half (*sQ)[64][32] = reinterpret_cast<half (*)[64][32]>(smem);
  half (*sK)[64][32] = reinterpret_cast<half (*)[64][32]>(smem + 8192);
  float (*sS)[64][132] = reinterpret_cast<float (*)[64][132]>(smem + 16384);

  const int g = (int)blockIdx.x, h = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int wg = tid >> 7;
  const int warpInWg = (tid >> 5) & 3;
  const int gWarp = tid >> 5;
  const int lane = tid & 31;
  const int r0 = g * 4, rEnd = min(rows, r0 + 4);
  const size_t W = (size_t)heads * 32u;
  const size_t jStrideH = 4u * W, rowStrideH = (size_t)n * jStrideH;
  const size_t jStrideB = 8u * W, rowStrideB = (size_t)n * jStrideB;
  const uint8_t* qkvgB = reinterpret_cast<const uint8_t*>(qkvg);

  bool badInput = (dBadHead[h] != 0u) || !isfinite(qScale);
  for (int t = gWarp; t < MAX_TILES; t += 8) {
    const int tr = t & 63;
    const int dSw = (((lane >> 3) ^ ((tr >> 1) & 3)) << 3) | (lane & 7);
    if (t >= tiles) {
      sQ[t >> 6][tr][dSw] = __float2half_rn(0.f);
      sK[t >> 6][tr][dSw] = __float2half_rn(0.f);
      continue;
    }
    const int jStart = t * 64, jEnd = min(n, jStart + 64);
    float sq = 0.f, sk = 0.f;
    int cnt = 0;
    for (int r = r0; r < rEnd; ++r) {
      if constexpr (LAYOUT == 3) {
        const int rr = r - r0;
        const uint8_t* qBase = qkvgB + (size_t)r * (size_t)n * (2u * W) + (size_t)h * 32u;
        const uint8_t* kBase = kvPack + (((size_t)g * (size_t)tiles + (size_t)t) * (size_t)heads + (size_t)h) * 16384u + (size_t)rr * 2048u;
        for (int tok = 0; tok < jEnd - jStart; ++tok) {
          const int j = jStart + tok;
          const float qv = e4m3ToF_sp128(qBase[(size_t)j * (2u * W) + (size_t)lane]);
          const float kv = e4m3ToF_sp128(kBase[tok * 32 + (lane ^ ((tok & 4) << 2))]);
          if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
          if ((tok % JSTRIDE) != 0) continue;
          sq += qv; sk += kv; ++cnt;
        }
      } else {
        const size_t rOffH = (size_t)r * rowStrideH;
        const size_t rOffB = (size_t)r * rowStrideB;
        for (int j = jStart; j < jEnd; ++j) {
          float qv, kv;
          if constexpr (LAYOUT == 0) {
            qv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + (size_t)h * 32u + (size_t)lane]);
            kv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
          } else if constexpr (LAYOUT == 1) {
            qv = e4m3ToF_sp128(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]);
            kv = __half2float(qkvg[rOffH + (size_t)j * jStrideH + W + (size_t)h * 32u + (size_t)lane]);
          } else {
            qv = e4m3ToF_sp128(qkvgB[rOffB + (size_t)j * jStrideB + (size_t)h * 32u + (size_t)lane]);
            kv = e4m3ToF_sp128(qkvgB[rOffB + (size_t)j * jStrideB + 2u * W + (size_t)h * 32u + (size_t)lane]);
          }
          if (!isfinite(qv) || !isfinite(kv)) { badInput = true; }
          if (((j - jStart) % JSTRIDE) != 0) continue;
          sq += qv; sk += kv; ++cnt;
        }
      }
    }
    const float inv = (cnt > 0) ? (1.f / (float)cnt) : 0.f;
    const half qh = __float2half_rn(sq * (inv * qScale));
    const half kh = __float2half_rn(sk * inv);
    if (!isfinite(__half2float(qh)) || !isfinite(__half2float(kh))) { badInput = true; }
    sQ[t >> 6][tr][dSw] = qh;
    sK[t >> 6][tr][dSw] = kh;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  const bool denseGroup = __syncthreads_or(badInput) != 0;

  if (!denseGroup) {
    const uint32_t qBase = fl90::su(&sQ[wg][0][0]);
    const uint32_t kLoBase = fl90::su(&sK[0][0][0]);
    const uint32_t kHiBase = fl90::su(&sK[1][0][0]);
    const uint64_t qa0 = fl90::desc64(qBase), qa1 = fl90::desc64(qBase + 32u);
    const uint64_t kb0_lo = fl90::desc64(kLoBase), kb1_lo = fl90::desc64(kLoBase + 32u);
    const uint64_t kb0_hi = fl90::desc64(kHiBase), kb1_hi = fl90::desc64(kHiBase + 32u);
    float accLo[32] = {};
    float accHi[32] = {};
    fl90::wgFence();
    mma64x64x16_f32_SS(accLo, qa0, kb0_lo);
    mma64x64x16_f32_SS(accLo, qa1, kb1_lo);
    mma64x64x16_f32_SS(accHi, qa0, kb0_hi);
    mma64x64x16_f32_SS(accHi, qa1, kb1_hi);
    fl90::wgCommit();
    fl90::wgWait0();
    fl90::fenceF(accLo);
    fl90::fenceF(accHi);

    const int qtBase = wg * 64;
    const int rLo = warpInWg * 16 + (lane >> 2);
    const int rHi = rLo + 8;
    const int cBase = (lane & 3) * 2;
    const float poolAlpha = (poolPct <= 0) ? 0.f : ((poolPct >= 100) ? 1.f : ((float)poolPct * 0.01f));
    auto combineScore = [&](int qt, int kt, float dot) -> float {
      if (qt >= tiles || kt >= tiles) return -1e30f;
      const size_t bIdx = ((size_t)h * (size_t)MAX_TILES + (size_t)qt) * (size_t)MAX_TILES + (size_t)kt;
      const float bm = bMean[bIdx];
      const float bx = bMax[bIdx];
      if (!isfinite(dot) || !isfinite(bm) || !isfinite(bx) || bx >= 1e29f || bm >= 1e29f) return 1e30f;
      if (bx <= -1e29f || bm <= -1e29f) return -1e30f;
      const float bVal = (poolAlpha <= 0.f) ? bm : (bm + poolAlpha * (bx - bm));
      const float out = dot + bVal;
      return isfinite(out) ? out : 1e30f;
    };
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int c = nb * 8 + cBase;
      sS[wg][rLo][c]          = combineScore(qtBase + rLo, c,      accLo[4 * nb + 0]);
      sS[wg][rLo][c + 1]      = combineScore(qtBase + rLo, c + 1,  accLo[4 * nb + 1]);
      sS[wg][rHi][c]          = combineScore(qtBase + rHi, c,      accLo[4 * nb + 2]);
      sS[wg][rHi][c + 1]      = combineScore(qtBase + rHi, c + 1,  accLo[4 * nb + 3]);
      sS[wg][rLo][64 + c]     = combineScore(qtBase + rLo, 64 + c, accHi[4 * nb + 0]);
      sS[wg][rLo][65 + c]     = combineScore(qtBase + rLo, 65 + c, accHi[4 * nb + 1]);
      sS[wg][rHi][64 + c]     = combineScore(qtBase + rHi, 64 + c, accHi[4 * nb + 2]);
      sS[wg][rHi][65 + c]     = combineScore(qtBase + rHi, 65 + c, accHi[4 * nb + 3]);
    }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
  }

  Floor128* outMask = reinterpret_cast<Floor128*>(spBuf + HEADER_U32);
  const uint64_t fullLo = fullMask128Lo(tiles);
  const uint64_t fullHi = fullMask128Hi(tiles);
  const int kMin = min(max(minKeep, 3), tiles);
  const float normFloor = (massFloor > 1.f) ? (massFloor * 0.01f) : massFloor;
  const float thrFrac = fmaxf(fmaxf(0.f, normFloor), fminf(1.f, (float)thrPct * 0.01f));

  for (int ql = warpInWg; ql < 64 && (wg * 64 + ql) < tiles; ql += 4) {
    const int qt = wg * 64 + ql;
    Floor128 m{};
    if (denseGroup || hasTileBit(shAllLo, shAllHi, qt)) {
      m.lo = fullLo;
      m.hi = fullHi;
    } else {
      float rem0 = (lane < tiles) ? sS[wg][ql][lane] : -1e30f;
      float rem1 = (lane + 32 < tiles) ? sS[wg][ql][lane + 32] : -1e30f;
      float rem2 = (lane + 64 < tiles) ? sS[wg][ql][lane + 64] : -1e30f;
      float rem3 = (lane + 96 < tiles) ? sS[wg][ql][lane + 96] : -1e30f;

      const bool anyBad = __any_sync(0xffffffffu,
          (lane < tiles && (!isfinite(rem0) || rem0 >= 1e29f)) ||
          (lane + 32 < tiles && (!isfinite(rem1) || rem1 >= 1e29f)) ||
          (lane + 64 < tiles && (!isfinite(rem2) || rem2 >= 1e29f)) ||
          (lane + 96 < tiles && (!isfinite(rem3) || rem3 >= 1e29f)));

      float rowMax = fmaxf(fmaxf(rem0, rem1), fmaxf(rem2, rem3));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rowMax = fmaxf(rowMax, __shfl_xor_sync(0xffffffffu, rowMax, o));

      if (anyBad || !isfinite(rowMax) || rowMax >= 1e29f || rowMax <= -1e29f) {
        m.lo = fullLo;
        m.hi = fullHi;
      } else {
        const float w0 = (lane < tiles && rem0 > -1e20f) ? exp2f(rem0 - rowMax) : 0.f;
        const float w1 = (lane + 32 < tiles && rem1 > -1e20f) ? exp2f(rem1 - rowMax) : 0.f;
        const float w2 = (lane + 64 < tiles && rem2 > -1e20f) ? exp2f(rem2 - rowMax) : 0.f;
        const float w3 = (lane + 96 < tiles && rem3 > -1e20f) ? exp2f(rem3 - rowMax) : 0.f;
        float totalMass = w0 + w1 + w2 + w3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) totalMass += __shfl_xor_sync(0xffffffffu, totalMass, o);

        if (!isfinite(totalMass) || totalMass <= 0.f) {
          m.lo = fullLo;
          m.hi = fullHi;
        } else {
          // All scores are finite here. Match the float comparison's treatment
          // of signed zeros and subnormals under the selected flush-to-zero mode.
          auto rankKey = [](float score) {
            const int bits = __float_as_int(score);
            return score == 0.f ? 0 : (bits < 0 ? -(bits & 0x7fffffff) : bits);
          };
          const float targetMass = totalMass * thrFrac;
          float cumMass = 0.f;
          for (int sel = 0; sel < tiles; ++sel) {
            if (sel >= kMin && cumMass >= targetMass) break;
            float bestV = rem0;
            int bestI = lane;
            if (rem1 > bestV) { bestV = rem1; bestI = lane + 32; }
            if (rem2 > bestV) { bestV = rem2; bestI = lane + 64; }
            if (rem3 > bestV) { bestV = rem3; bestI = lane + 96; }
            const int laneKey = rankKey(bestV);
            const int best = __reduce_max_sync(0xffffffffu, laneKey);
            if (best <= rankKey(-1e29f)) break;
            bestI = __reduce_min_sync(0xffffffffu, laneKey == best ? bestI : MAX_TILES);
            setTileBit(m, bestI);
            float wPick = 0.f;
            if (lane == bestI) { wPick = w0; rem0 = -1e30f; }
            if (lane + 32 == bestI) { wPick = w1; rem1 = -1e30f; }
            if (lane + 64 == bestI) { wPick = w2; rem2 = -1e30f; }
            if (lane + 96 == bestI) { wPick = w3; rem3 = -1e30f; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) wPick += __shfl_xor_sync(0xffffffffu, wPick, o);
            cumMass += wPick;
          }
          m.lo |= shKeyLo;
          m.hi |= shKeyHi;
          applyDiag128(m, qt, chunkRow0, r0, rEnd - r0, rows, tiles, spDiag);
          m.lo &= fullLo;
          m.hi &= fullHi;
          if (__popcll((unsigned long long)m.lo) + __popcll((unsigned long long)m.hi) < 3) {
            m.lo = (m.lo | 7ull) & fullLo;
          }
        }
      }
    }
    if (lane == 0) {
      outMask[mask128Index(g, h, qt, heads) >> 1] = m;
    }
  }

  if (g == 0 && h == 0 && tid == 0) {
    spBuf[0] = BUF_TAG;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)heads;
    spBuf[4] = (uint32_t)chunkRow0;
    spBuf[5] = (uint32_t)rows;
#pragma unroll
    for (int z = 6; z < HEADER_U32; ++z) spBuf[z] = 0u;
  }
#else
  (void)qkvg; (void)kvPack; (void)n; (void)rows; (void)chunkRow0; (void)tiles; (void)heads;
  (void)spDiag; (void)minKeep; (void)shKeyLo; (void)shKeyHi; (void)shAllLo; (void)shAllHi;
  (void)poolPct; (void)thrPct; (void)massFloor; (void)qScale;
  (void)bMean; (void)bMax; (void)dBadHead; (void)spBuf;
#endif
}

static constexpr int SP128_SMEM_BYTES = 16384 + 2 * 64 * 132 * (int)sizeof(float);  // 83,968 B

static inline bool probeOk(cudaError_t e) {
  if (e == cudaSuccess) return true;
  if (cudaPeekAtLastError() == e) (void)cudaGetLastError();
  return false;
}

template <int JSTRIDE>
static inline bool configureJStrideAttrs() {
  auto cfg = [](const void* fn) -> bool {
    cudaFuncAttributes a{};
    if (!probeOk(cudaFuncGetAttributes(&a, fn))) return false;
    if (a.ptxVersion < 90 || a.binaryVersion != 90 || a.maxThreadsPerBlock < 256) return false;
    return probeOk(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SP128_SMEM_BYTES));
  };
  return cfg(reinterpret_cast<const void*>(sp128WgmmaMaskK<0, JSTRIDE>)) &&
         cfg(reinterpret_cast<const void*>(sp128WgmmaMaskK<1, JSTRIDE>)) &&
         cfg(reinterpret_cast<const void*>(sp128WgmmaMaskK<2, JSTRIDE>)) &&
         cfg(reinterpret_cast<const void*>(sp128WgmmaMaskK<3, JSTRIDE>));
}

// Probe Hopper sm_90a compiled code and pre-configure dynamic SMEM attributes for all 4 layouts
// BEFORE CUDA Graph capture, without swallowing any pre-existing CUDA error.
bool readyTU(bool capturing) {
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = -1, maj = 0, min = 0;
  if (!probeOk(cudaGetDevice(&dev))) return false;
  static thread_local int readyDev = -1;
  static thread_local bool readyOk = false;
  if (readyDev == dev) return readyOk;
  if (capturing) return false;
  if (!probeOk(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev)) ||
      !probeOk(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev))) {
    return false;
  }
  bool ok = false;
  if (maj == 9 && min == 0) {
    cudaFuncAttributes pa{}, b0{}, b1{};
    if (probeOk(cudaFuncGetAttributes(&pa, sp128Sm90aProbeK)) && pa.maxThreadsPerBlock == 32 &&
        probeOk(cudaFuncGetAttributes(&b0, biasTile128K<false>)) && b0.ptxVersion >= 90 && b0.binaryVersion == 90 &&
        probeOk(cudaFuncGetAttributes(&b1, biasTile128K<true>)) && b1.ptxVersion >= 90 && b1.binaryVersion == 90) {
      const int jStride = sp128JStride();
      if (jStride == 1)      ok = configureJStrideAttrs<1>();
      else if (jStride == 2) ok = configureJStrideAttrs<2>();
      else if (jStride == 8) ok = configureJStrideAttrs<8>();
      else                   ok = configureJStrideAttrs<4>();
    }
  }
  readyDev = dev;
  readyOk = ok;
  return ok;
}

template <int LAYOUT, int JSTRIDE>
static inline cudaError_t launchMaskKernel(
    const half* qkvg, const uint8_t* kvPack,
    int n, int rows, int chunkRow0, int tiles, int heads,
    uint32_t spDiag, int minKeep,
    uint64_t shKeyLo, uint64_t shKeyHi,
    uint64_t shAllLo, uint64_t shAllHi,
    int poolPct, int thrPct, float massFloor,
    float qScale, float* bMean, float* bMax, uint32_t* dBadHead, uint32_t* spBuf,
    cudaStream_t stream) {
  const int rg4 = (rows + 3) / 4;
  sp128WgmmaMaskK<LAYOUT, JSTRIDE><<<dim3(rg4, heads), 256, SP128_SMEM_BYTES, stream>>>(
      qkvg, kvPack, n, rows, chunkRow0, tiles, heads,
      spDiag, minKeep, shKeyLo, shKeyHi, shAllLo, shAllHi,
      poolPct, thrPct, massFloor, qScale, bMean, bMax, dBadHead, spBuf);
  return cudaGetLastError();
}

// Explicit CUDA error propagation across every stage (cudaMemsetAsync -> biasTile128K -> sp128WgmmaMaskK):
// never consumes/swallows launch errors or returns false silently.
cudaError_t launchSelectorTU(
    const half* qkvg, const uint8_t* kvPack,
    const half* bias, bool biasT,
    int n, int rows, int chunkRow0, int stride, int heads, int layout,
    bool all1, uint32_t spDiag, int minKeep,
    Mask128 shKey, Mask128 shAll,
    int poolPct, int thrPct, float massFloor,
    float qScale, bool runBias,
    float* bMean, float* bMax, uint32_t* dBadHead, uint32_t* spBuf,
    cudaStream_t stream,
    const char** failedStage) {
  if (failedStage) *failedStage = nullptr;
  const cudaError_t preErr = cudaPeekAtLastError();
  if (preErr != cudaSuccess) {
    if (failedStage) *failedStage = "preexisting";
    return preErr;
  }
  if (!qkvg || !bias || !bMean || !bMax || !dBadHead || !spBuf ||
      stride < n || layout < IN_F16 || layout > IN_K8Q8_PACK ||
      !sp128ShapeOk(n, rows, chunkRow0, heads, D_HEAD) ||
      (layout == IN_K8Q8_PACK && !kvPack)) {
    if (failedStage) *failedStage = "args";
    return cudaErrorInvalidValue;
  }
  cudaStreamCaptureStatus capSt = cudaStreamCaptureStatusNone;
  const cudaError_t capErr = cudaStreamIsCapturing(stream, &capSt);
  if (capErr != cudaSuccess) {
    if (failedStage) *failedStage = "cudaStreamIsCapturing";
    return capErr;
  }
  if (!readyTU(capSt != cudaStreamCaptureStatusNone)) {
    if (failedStage) *failedStage = "readyTU";
    return cudaErrorInvalidDeviceFunction;
  }
  const int tiles = (n + 63) / 64;
  if (all1) {
    const int rg4 = (rows + 3) / 4;
    sp128All1K<<<dim3(rg4, heads), 128, 0, stream>>>(spBuf, tiles, heads, chunkRow0, rows, spDiag);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess && failedStage) *failedStage = "sp128All1K";
    return err;
  }
  if (runBias) {
    cudaError_t err = cudaMemsetAsync(dBadHead, 0, (size_t)heads * sizeof(uint32_t), stream);
    if (err != cudaSuccess) {
      if (failedStage) *failedStage = "cudaMemsetAsync";
      return err;
    }
    if (biasT) {
      biasTile128K<true><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMean, bMax, dBadHead);
    } else {
      biasTile128K<false><<<dim3(tiles, tiles, heads), 128, 0, stream>>>(bias, n, stride, bMean, bMax, dBadHead);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      if (failedStage) *failedStage = "biasTile128K";
      return err;
    }
  }
  const int jStride = sp128JStride();
  auto run = [&](auto layoutTag) -> cudaError_t {
    constexpr int L = decltype(layoutTag)::value;
    if (jStride == 1)      return launchMaskKernel<L, 1>(qkvg, kvPack, n, rows, chunkRow0, tiles, heads, spDiag, minKeep, shKey.lo, shKey.hi, shAll.lo, shAll.hi, poolPct, thrPct, massFloor, qScale, bMean, bMax, dBadHead, spBuf, stream);
    else if (jStride == 2) return launchMaskKernel<L, 2>(qkvg, kvPack, n, rows, chunkRow0, tiles, heads, spDiag, minKeep, shKey.lo, shKey.hi, shAll.lo, shAll.hi, poolPct, thrPct, massFloor, qScale, bMean, bMax, dBadHead, spBuf, stream);
    else if (jStride == 8) return launchMaskKernel<L, 8>(qkvg, kvPack, n, rows, chunkRow0, tiles, heads, spDiag, minKeep, shKey.lo, shKey.hi, shAll.lo, shAll.hi, poolPct, thrPct, massFloor, qScale, bMean, bMax, dBadHead, spBuf, stream);
    else                   return launchMaskKernel<L, 4>(qkvg, kvPack, n, rows, chunkRow0, tiles, heads, spDiag, minKeep, shKey.lo, shKey.hi, shAll.lo, shAll.hi, poolPct, thrPct, massFloor, qScale, bMean, bMax, dBadHead, spBuf, stream);
  };
  cudaError_t err = cudaSuccess;
  if (layout == IN_K8Q8_PACK)   err = run(std::integral_constant<int, 3>{});
  else if (layout == IN_K8Q8)   err = run(std::integral_constant<int, 2>{});
  else if (layout == IN_Q8_F16) err = run(std::integral_constant<int, 1>{});
  else                          err = run(std::integral_constant<int, 0>{});
  if (err != cudaSuccess && failedStage) *failedStage = "sp128WgmmaMaskK";
  return err;
}

}  // namespace sp128
}  // namespace fl90

#endif  // LF_FL_SP_128TILE != 0
