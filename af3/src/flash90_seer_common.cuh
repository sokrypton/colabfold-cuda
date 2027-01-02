// Shared device helpers and feature defaults for Hopper SeerAttention selector TUs.
#pragma once

#ifndef LF_SEER_SEL_VEC
#define LF_SEER_SEL_VEC 1
#endif
#ifndef LF_SEER_SEL_FAST
#define LF_SEER_SEL_FAST 0  // Load half2 pairs. Rank up to 32 tiles unless MEAN_REDUX is enabled.
#endif
#ifndef LF_SEER_BMAX_VEC
#define LF_SEER_BMAX_VEC 1
#endif

namespace seer {
// A/B the mean selector's argmax using native signed integer warp reductions.
// R9 used REDUX=1. It affects the wide top-K fallback only, since the
// joint selector has its own reductions. Leave the four-head path alone.
#ifndef LF_FL16_SEER_WIDE_REDUX
#ifdef LF_FL_SEER_MEAN_REDUX
#define LF_FL16_SEER_WIDE_REDUX LF_FL_SEER_MEAN_REDUX
#else
#define LF_FL16_SEER_WIDE_REDUX 1
#endif
#endif
#ifndef LF_FL_SEER_MEAN_REDUX
#define LF_FL_SEER_MEAN_REDUX 0
#endif

// The same selector also runs in the optional SM100 and SM12 device builds.
#if LF_FL_SEER_MEAN_REDUX || (LF_FL16_SEER_WIDE && LF_FL16_SEER_WIDE_REDUX)
// Finite floats ordered as signed integers for native warp reductions. Both zeros map to 0.
__device__ __forceinline__ int meanScoreKey(float score) {
  const int bits = __float_as_int(score);
  return bits < 0 ? -(bits & 0x7fffffff) : bits;
}
#endif

// Up to 16 key tiles, try four warps in the D32 joint mask builder.
// Set 1 for four heads, 2 for wide 8-bit or 4 for wide 16-bit. Combine as a mask.
#ifndef LF_FL_SEER_JOINT_4W
#define LF_FL_SEER_JOINT_4W 0
#endif
#if LF_FL_SEER_JOINT_4W < 0 || LF_FL_SEER_JOINT_4W > 7
#error "LF_FL_SEER_JOINT_4W must be in 0..7"
#endif
static __host__ __device__ __forceinline__ uint64_t fixedFloor(uint64_t f) { return f; }
#if LF_FL8_SEER_WIDE_CHAINS
static __host__ __device__ __forceinline__ uint64_t fixedFloor(const WideFloor& f) { return f.pinned; }
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
static __host__ __device__ __forceinline__ uint64_t fixedFloor(const seer_wide_safe::ChainFloorSpec& f) { return f.pinned; }
#endif

#if LF_FL_SEER_JOINT || LF_FL_SEER_WIDE_JOINT
// Phase B writes a full warp of probabilities, including zeroes for
// missing keys. Keep those columns even when only 16 query tiles fit.
template <int MAX_T> struct JointCTA {
  static constexpr int cols = MAX_T < 32 ? 32 : MAX_T;
  static constexpr int warps = MAX_T == 16 ? 4 : 8;
  static constexpr int threads = 32 * warps;
  static constexpr int minBlocks = MAX_T == 16 ? 8 : (MAX_T == 32 ? 4 : 3);
};
// Shared Phase B + Phase C helpers for 4-head, wide 8-bit, and wide 16-bit joint per-item selectors.
// Exact same log2 softmax -> JointGroups (TAG=5) T%4-compacted F/T/MAX_K selection across all 3 kernels.
// MAX_T=32 + PAIR_HF=false cuts SMEM from 41 KiB to 8.25 KiB (4 CTAs/SM, 2x CTAs) and skips lane+32 work;
// bit-exact to MAX_T=64 for every tiles<=32.
static __host__ __device__ __forceinline__ bool jointNeedPair(int tiles, int rg4, bool noPair) {
  const int rem4 = tiles & 3;
  return !noPair && ((rem4 == 2 && tiles >= 10) || (rem4 == 1 && tiles >= 9)) &&
         (rg4 >= 2) && ((rg4 & 1) == 0);
}
__device__ __forceinline__ float jointWarpMax(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); }
  return v;
}
// Opt in on Hopper to reduce the sanitized row scores with REDUX.MAX.S32.
#ifndef LF_FL_SEER_JOINT_MAX_REDUX
#define LF_FL_SEER_JOINT_MAX_REDUX 0
#endif
#if LF_FL_SEER_JOINT_MAX_REDUX && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
// Flip the magnitude bits of negatives. This preserves float order as signed
// integers, sorts -0 before +0, and applying it twice recovers the float bits.
__device__ __forceinline__ int jointOrderBits(int bits) {
  return bits ^ ((bits >> 31) & 0x7fffffff);
}
__device__ __forceinline__ float jointScoreMax(float laneMax) {
  const int key = jointOrderBits(__float_as_int(laneMax));
  return __int_as_float(jointOrderBits(__reduce_max_sync(~0u, key)));
}
#endif
__device__ __forceinline__ float jointWarpSum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(~0u, v, o); }
  return v;
}
template <int MAX_T>
__device__ __forceinline__ void jointPhaseB(
    int h, int hf, int tiles, int warp, int lane,
    const half (*sQ)[32], const half (*sK)[34], const float* __restrict__ bMax,
    float (*sW)[MAX_T][JointCTA<MAX_T>::cols], uint32_t* sBad
#if LF_FL_SEER_VARISO
    , const float* sQSq = nullptr, const float* sKSq = nullptr,
    const float* sQN2 = nullptr, const float* sKN2 = nullptr,
    float beta = 1.f, bool accum = false, float wScale = 1.f
#endif
) {
  auto scoreTile = [&](int qt, int kt) __attribute__((always_inline)) -> float {
    if (kt >= tiles) { return -1e30f; }
    const half2* q2 = reinterpret_cast<const half2*>(&sQ[qt][0]);
    const half2* k2 = reinterpret_cast<const half2*>(&sK[kt][0]);
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      const float2 qf = __half22float2(q2[d]);
      const float2 kf = __half22float2(k2[d]);
      dot = fmaf(qf.x, kf.x, dot);
      dot = fmaf(qf.y, kf.y, dot);
    }
    const float bm = bMax[(h * MAX_TILES16 + qt) * MAX_TILES16 + kt];
#if LF_FL_SEER_VARISO
    float vIso = 0.f;
    if (sQSq) {
      vIso = fmaxf(0.f, sQSq[qt] * sKSq[kt] - sQN2[qt] * sKN2[kt]) * (0.34657359028f / 32.f);
    }
    return (isfinite(dot) && isfinite(bm) && isfinite(vIso)) ? (dot + bm + vIso) : 1e30f;
#else
    return (isfinite(dot) && isfinite(bm)) ? (dot + bm) : 1e30f;
#endif
  };
  for (int qt = warp; qt < tiles; qt += JointCTA<MAX_T>::warps) {
    const float s0 = scoreTile(qt, lane);
    if constexpr (MAX_T <= 32) {
#if LF_FL_SEER_JOINT_MAX_REDUX && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
      const float mx = jointScoreMax(fmaxf(s0, -1e30f));
      // scoreTile maps nonfinite operands to +1e30 and pads missing keys with -1e30.
      const bool badAny = mx >= 1e29f;
#else
      const bool badLane = (lane < tiles && (s0 >= 1e29f || isnan(s0)));
      const bool badAny = (__any_sync(~0u, badLane) != 0);
      const float mx = jointWarpMax(fmaxf(s0, -1e30f));
#endif
#if LF_FL_SEER_VARISO
      const float e0 = (lane < tiles && s0 > -1e20f && mx > -1e20f) ? exp2f(beta * (s0 - mx)) : 0.f;
#else
      const float e0 = (lane < tiles && s0 > -1e20f && mx > -1e20f) ? exp2f(s0 - mx) : 0.f;
#endif
      const float z = jointWarpSum(e0);
      if (badAny || !(z > 0.f) || !isfinite(z)) {
        if (lane == 0) { atomicOr(&sBad[hf], 1u); }
        sW[hf][qt][lane] = 0.f;
      } else {
        const float invZ = 1.f / z;
#if LF_FL_SEER_VARISO
        const float p = e0 * invZ * wScale;
        sW[hf][qt][lane] = accum ? (sW[hf][qt][lane] + p) : p;
#else
        sW[hf][qt][lane] = e0 * invZ;
#endif
      }
    } else {
      const float s1 = scoreTile(qt, lane + 32);
#if LF_FL_SEER_JOINT_MAX_REDUX && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
      const float mx = jointScoreMax(fmaxf(s0, s1));
      const bool badAny = mx >= 1e29f;
#else
      const bool badLane = (lane < tiles && (s0 >= 1e29f || isnan(s0))) ||
                           (lane + 32 < tiles && (s1 >= 1e29f || isnan(s1)));
      const bool badAny = (__any_sync(~0u, badLane) != 0);
      const float mx = jointWarpMax(fmaxf(s0, s1));
#endif
#if LF_FL_SEER_VARISO
      const float e0 = (lane < tiles && s0 > -1e20f && mx > -1e20f) ? exp2f(beta * (s0 - mx)) : 0.f;
      const float e1 = (lane + 32 < tiles && s1 > -1e20f && mx > -1e20f) ? exp2f(beta * (s1 - mx)) : 0.f;
#else
      const float e0 = (lane < tiles && s0 > -1e20f && mx > -1e20f) ? exp2f(s0 - mx) : 0.f;
      const float e1 = (lane + 32 < tiles && s1 > -1e20f && mx > -1e20f) ? exp2f(s1 - mx) : 0.f;
#endif
      const float z = jointWarpSum(e0 + e1);
      if (badAny || !(z > 0.f) || !isfinite(z)) {
        if (lane == 0) { atomicOr(&sBad[hf], 1u); }
        sW[hf][qt][lane] = 0.f;
        sW[hf][qt][lane + 32] = 0.f;
      } else {
        const float invZ = 1.f / z;
#if LF_FL_SEER_VARISO
        const float p0 = e0 * invZ * wScale;
        const float p1 = e1 * invZ * wScale;
        sW[hf][qt][lane] = accum ? (sW[hf][qt][lane] + p0) : p0;
        sW[hf][qt][lane + 32] = accum ? (sW[hf][qt][lane + 32] + p1) : p1;
#else
        sW[hf][qt][lane] = e0 * invZ;
        sW[hf][qt][lane + 32] = e1 * invZ;
#endif
      }
    }
  }
}

#if LF_FL_SEER_VARISO
template <int MAX_T, bool PAIR_HF, int WIDE_PEAK = 0, bool USE_QG = false, class Floor>
#else
template <int MAX_T, bool PAIR_HF, int WIDE_PEAK = 0, class Floor>
#endif
__device__ __forceinline__ void jointPhaseC(
    int blkIdx, int h, int rows, int chunkRow0, int rg4, int nLiveHf,
    int tiles, int heads, uint32_t spDiag, const Floor& floor,
    float massFloor, float thr, int minKeep, int maxKeep, bool pinLast,
    int tid, int warp, int lane, bool writeChunkHeader, bool canSkipTrips, bool noPair,
    const float (*sW)[MAX_T][JointCTA<MAX_T>::cols], const uint32_t* sBad,
    uint32_t* __restrict__ spBuf) {
  using Groups = fl90::JointGroups;
  const uint64_t chainFloor = fixedFloor(floor);
  const uint64_t fullM = (tiles >= 64) ? ~0ull : ((1ull << tiles) - 1ull);
  const int kMin = min(max(minKeep, 3), tiles);
  const int kMax = min(max(maxKeep, kMin), tiles);
  const uint64_t pinTailBit = pinLast ? (1ull << (tiles - 1)) : 0ull;
  uint64_t* const itemMask = reinterpret_cast<uint64_t*>(spBuf + 16);

  auto keyOf = [](float v) __attribute__((always_inline)) -> unsigned {
    return (v <= 0.f ? 0u : __float_as_uint(v)) + 1u;
  };
#if LF_FL_SEER_VARISO && LF_FL_SEER_JOINT_QG
  auto pickMaskQG = [&](float q00, float q01, float q02, float q03,
                        float q10, float q11, float q12, float q13,
                        int width, uint64_t fMask, bool forceDense) __attribute__((always_inline)) -> uint64_t {
    if (forceDense) { return fullM; }
    const float uni = 1.f / (float)tiles;
    auto normQ = [&](float& a0, float& a1, bool act) __attribute__((always_inline)) {
      if (!act) { a0 = 0.f; a1 = 0.f; return; }
      const float qs = (MAX_T <= 32) ? jointWarpSum(a0) : jointWarpSum(a0 + a1);
      if (qs > 0.f && isfinite(qs)) {
        const float iqs = 1.f / qs;
        a0 *= iqs;
        if constexpr (MAX_T > 32) { a1 *= iqs; }
      } else {
        a0 = (lane < tiles) ? uni : 0.f;
        if constexpr (MAX_T > 32) { a1 = (lane + 32 < tiles) ? uni : 0.f; }
      }
    };
    normQ(q00, q10, 0 < width);
    normQ(q01, q11, 1 < width);
    normQ(q02, q12, 2 < width);
    normQ(q03, q13, 3 < width);
    const float invW = 1.f / (float)width;
    const float p0 = (q00 + q01 + q02 + q03) * invW;
    const float p1 = (MAX_T > 32) ? ((q10 + q11 + q12 + q13) * invW) : 0.f;
    uint64_t m = fMask & fullM;
    const bool inM0 = (lane < tiles) && (((m >> lane) & 1ull) != 0ull);
    const bool inM1 = (MAX_T > 32) && (lane + 32 < tiles) && (((m >> (lane + 32)) & 1ull) != 0ull);
    float kept = (MAX_T <= 32)
        ? jointWarpSum(inM0 ? p0 : 0.f)
        : jointWarpSum((inM0 ? p0 : 0.f) + (inM1 ? p1 : 0.f));
    auto initK = [&](float a0, float a1, bool act) __attribute__((always_inline)) -> float {
      if (!act) { return 1.f; }
      return (MAX_T <= 32)
          ? jointWarpSum(inM0 ? a0 : 0.f)
          : jointWarpSum((inM0 ? a0 : 0.f) + (inM1 ? a1 : 0.f));
    };
    float kQ0 = initK(q00, q10, 0 < width);
    float kQ1 = initK(q01, q11, 1 < width);
    float kQ2 = initK(q02, q12, 2 < width);
    float kQ3 = initK(q03, q13, 3 < width);
    constexpr float minQtF = 0.01f * (float)LF_FL_SEER_JOINT_MIN_QT;
    while (__popcll(m) < kMax && m != fullM) {
      const float mnQ = fminf(fminf(kQ0, kQ1), fminf(kQ2, kQ3));
      const bool needFloor = (kept < massFloor) || (__popcll(m) < kMin) || (minQtF > 0.f && mnQ < minQtF);
      if (!needFloor && !(thr > 0.f)) { break; }
      const float r0 = fmaxf(1e-4f, 1.f - kQ0);
      const float r1 = fmaxf(1e-4f, 1.f - kQ1);
      const float r2 = fmaxf(1e-4f, 1.f - kQ2);
      const float r3 = fmaxf(1e-4f, 1.f - kQ3);
      const float sc0 = fmaf(r3, q03, fmaf(r2, q02, fmaf(r1, q01, r0 * q00)));
      const float sc1 = (MAX_T > 32) ? fmaf(r3, q13, fmaf(r2, q12, fmaf(r1, q11, r0 * q10))) : 0.f;
      unsigned bestK = 0u;
      int bestI = 0;
      if constexpr (MAX_T <= 32) {
        const unsigned k0 = (lane < tiles && (((m >> lane) & 1ull) == 0ull)) ? keyOf(sc0) : 0u;
        bestK = __reduce_max_sync(~0u, k0);
        if (bestK == 0u) { break; }
        bestI = __ffs(__ballot_sync(~0u, k0 == bestK)) - 1;
      } else {
        const unsigned k0 = (lane < tiles && (((m >> lane) & 1ull) == 0ull)) ? keyOf(sc0) : 0u;
        const unsigned k1 = (lane + 32 < tiles && (((m >> (lane + 32)) & 1ull) == 0ull)) ? keyOf(sc1) : 0u;
        bestK = __reduce_max_sync(~0u, max(k0, k1));
        if (bestK == 0u) { break; }
        const unsigned b0 = __ballot_sync(~0u, k0 == bestK);
        bestI = b0 ? (__ffs(b0) - 1) : (32 + __ffs(__ballot_sync(~0u, k1 == bestK)) - 1);
      }
      const float bestP = (MAX_T <= 32 || bestI < 32)
          ? __shfl_sync(~0u, p0, bestI & 31)
          : __shfl_sync(~0u, p1, bestI & 31);
      if (!needFloor && bestP * (float)tiles < thr) { break; }
      m |= (1ull << bestI);
      if (bestP > 0.f) { kept += bestP; }
      auto addK = [&](float& kq, float a0, float a1) __attribute__((always_inline)) {
        const float dq = (MAX_T <= 32 || bestI < 32)
            ? __shfl_sync(~0u, a0, bestI & 31)
            : __shfl_sync(~0u, a1, bestI & 31);
        if (dq > 0.f) { kq += dq; }
      };
      addK(kQ0, q00, q10);
      addK(kQ1, q01, q11);
      addK(kQ2, q02, q12);
      addK(kQ3, q03, q13);
    }
    if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
    return m & fullM;
  };
#endif
  auto pickMask = [&](float p0, float p1, uint64_t fMask, bool forceDense) __attribute__((always_inline)) -> uint64_t {
    if (forceDense) { return fullM; }
    const float pSum = (MAX_T <= 32) ? jointWarpSum(p0) : jointWarpSum(p0 + p1);
    if (pSum > 0.f && isfinite(pSum)) {
      const float invS = 1.f / pSum;
      p0 *= invS;
      if constexpr (MAX_T > 32) { p1 *= invS; }
    } else {
      const float uni = 1.f / (float)tiles;
      p0 = (lane < tiles) ? uni : 0.f;
      if constexpr (MAX_T > 32) { p1 = (lane + 32 < tiles) ? uni : 0.f; }
    }
    uint64_t m = fMask & fullM;
    float kept = (MAX_T <= 32)
        ? jointWarpSum((lane < tiles && (((m >> lane) & 1ull) != 0ull)) ? p0 : 0.f)
        : jointWarpSum(
            ((lane < tiles && (((m >> lane) & 1ull) != 0ull)) ? p0 : 0.f) +
            ((lane + 32 < tiles && (((m >> (lane + 32)) & 1ull) != 0ull)) ? p1 : 0.f));
    while ((kept < massFloor || __popcll(m) < kMin || thr > 0.f) && __popcll(m) < kMax && m != fullM) {
      unsigned bestK = 0u;
      int bestI = 0;
      if constexpr (MAX_T <= 32) {
        const unsigned k0 = (lane < tiles && (((m >> lane) & 1ull) == 0ull)) ? keyOf(p0) : 0u;
        bestK = __reduce_max_sync(~0u, k0);
        if (bestK == 0u) { break; }
        bestI = __ffs(__ballot_sync(~0u, k0 == bestK)) - 1;
      } else {
        const unsigned k0 = (lane < tiles && (((m >> lane) & 1ull) == 0ull)) ? keyOf(p0) : 0u;
        const unsigned k1 = (lane + 32 < tiles && (((m >> (lane + 32)) & 1ull) == 0ull)) ? keyOf(p1) : 0u;
        bestK = __reduce_max_sync(~0u, max(k0, k1));
        if (bestK == 0u) { break; }
        const unsigned b0 = __ballot_sync(~0u, k0 == bestK);
        bestI = b0 ? (__ffs(b0) - 1) : (32 + __ffs(__ballot_sync(~0u, k1 == bestK)) - 1);
      }
      const float bestV = __uint_as_float(bestK - 1u);
      if (thr > 0.f && kept >= massFloor && __popcll(m) >= kMin && bestV * (float)tiles < thr) { break; }
      m |= (1ull << bestI);
      if (bestV > 0.f) { kept += bestV; }
    }
    if (__popcll(m) < 3) { m = (m | 7ull) & fullM; }
#if LF_FL8_SEER_WIDE_CHAINS
    if constexpr (std::is_same_v<Floor, WideFloor>) {
      // Add only to the completed mask. A mixed boundary tile does not
      // stand in for either chain. Ties go to the lowest numbered key.
      for (int c = 0; c < floor.count && m != fullM; ++c) {
        const uint64_t keys = floor.mask[c] & fullM;
        if (!keys || (m & keys)) continue;
        if (!(keys & (keys - 1))) { m |= keys; continue; }
        const unsigned k0 = ((keys >> lane) & 1ull) ? keyOf(p0) : 0u;
        unsigned k1 = 0u;
        if constexpr (MAX_T > 32) k1 = ((keys >> (lane + 32)) & 1ull) ? keyOf(p1) : 0u;
        const unsigned bestK = __reduce_max_sync(~0u, max(k0, k1));
        if (!bestK) continue;
        const unsigned b0 = __ballot_sync(~0u, k0 == bestK);
        const int bestI = b0 ? __ffs(b0) - 1 : 32 + __ffs(__ballot_sync(~0u, k1 == bestK)) - 1;
        m |= 1ull << bestI;
      }
    }
#endif
#if defined(LF_FL_SEER_WIDE_SAFE) && LF_FL_SEER_WIDE_SAFE != 0 && !LF_AF2_ONLY_ON
    if constexpr (std::is_same_v<Floor, seer_wide_safe::ChainFloorSpec>) {
      if constexpr (LF_FL_SEER_WIDE_SAFE_CHAINS != 0) {
        for (int c = 0; c < floor.count && m != fullM; ++c) {
          const uint64_t keys = floor.mask[c] & fullM;
          if (!keys || (m & keys)) { continue; }
          if (!(keys & (keys - 1ull))) { m |= keys; continue; }
          const unsigned k0 = ((keys >> lane) & 1ull) ? keyOf(p0) : 0u;
          unsigned k1 = 0u;
          if constexpr (MAX_T > 32) { k1 = ((keys >> (lane + 32)) & 1ull) ? keyOf(p1) : 0u; }
          const unsigned bestK = __reduce_max_sync(~0u, max(k0, k1));
          if (!bestK) { continue; }
          const unsigned b0 = __ballot_sync(~0u, k0 == bestK);
          const int bestI = b0 ? (__ffs(b0) - 1) : (32 + __ffs(__ballot_sync(~0u, k1 == bestK)) - 1);
          m |= (1ull << bestI);
        }
      }
    }
#endif
    return m & fullM;
  };

  auto pinRowSpan = [&](uint64_t& fMask, int rStart, int rFinish) __attribute__((always_inline)) {
    if (!(spDiag & 2u) || rFinish <= rStart) { return; }
    const int first = (chunkRow0 + rStart) >> 6;
    const int last  = (chunkRow0 + rFinish - 1) >> 6;
    if (first < tiles) { fMask |= (1ull << first); }
    if (last < tiles)  { fMask |= (1ull << last); }
    if (spDiag & 8u) {
      if (first > 0) { fMask |= (1ull << (first - 1)); }
      if (last + 1 < tiles) { fMask |= (1ull << (last + 1)); }
    }
  };
  auto pinQueryPeak = [&](uint64_t& m, int hfIdx, int qt) __attribute__((always_inline)) {
    if (m == fullM) { return; }
    if constexpr (MAX_T <= 32) {
      const float v0 = (lane < tiles && lane != qt) ? sW[hfIdx][qt][lane] : 0.f;
      const unsigned k0 = (v0 > 0.f) ? keyOf(v0) : 0u;
      const unsigned bestK = __reduce_max_sync(~0u, k0);
      if (bestK != 0u) {
        const int bestI = __ffs(__ballot_sync(~0u, k0 == bestK)) - 1;
        m |= (1ull << bestI);
      }
    } else {
      const float v0 = (lane < tiles && lane != qt) ? sW[hfIdx][qt][lane] : 0.f;
      const float v1 = (lane + 32 < tiles && (lane + 32) != qt) ? sW[hfIdx][qt][lane + 32] : 0.f;
      const unsigned k0 = (v0 > 0.f) ? keyOf(v0) : 0u;
      const unsigned k1 = (v1 > 0.f) ? keyOf(v1) : 0u;
      const unsigned bestK = __reduce_max_sync(~0u, max(k0, k1));
      if (bestK != 0u) {
        const unsigned b0 = __ballot_sync(~0u, k0 == bestK);
        const int bestI = b0 ? (__ffs(b0) - 1) : (32 + __ffs(__ballot_sync(~0u, k1 == bestK)) - 1);
        m |= (1ull << bestI);
      }
    }
  };

  const int rem4 = tiles & 3;
  const bool needPair = PAIR_HF && jointNeedPair(tiles, rg4, noPair);
  // In run8_4x4 the prebuilt gated mask disables SplitTail. With a
  // two-tile remainder and paired rows, PAIR8 consumes the whole tail.
  // Gated 16-bit and 4-head paths can still use SplitTail or disable pairing.
  const bool skipTrips = canSkipTrips && (rem4 == 0 || (rem4 == 2 && needPair));
  const int nTrips = skipTrips ? 0
                   : (rem4 == 0) ? (tiles >= 16 ? 4 : 0)
                   : (rem4 == 1) ? 4
                   : (rem4 == 2) ? 2 : 1;
  auto tripOffsetAt = [rem4](int ti) __attribute__((always_inline)) -> int {
    if (rem4 == 0) { return ti * 3; }
    if (rem4 == 1) { return ti == 0 ? 0 : (ti == 1 ? 2 : (ti == 2 ? 3 : 6)); }
    if (rem4 == 2) { return ti * 3; }
    return 0;
  };
  const int nQuads = tiles >> 2;
  const int nPerHf = nQuads + nTrips;
  const int totalTasks = PAIR_HF ? (nLiveHf * nPerHf + (needPair ? 1 : 0)) : nPerHf;

  for (int task = warp; task < totalTasks; task += JointCTA<MAX_T>::warps) {
    if constexpr (PAIR_HF) {
      if (needPair && task == nLiveHf * nPerHf) {
        const bool dense = (sBad[0] != 0u) || (nLiveHf == 2 && sBad[1] != 0u) || (massFloor >= 1.f);
        const int q0 = tiles - 2;
        uint64_t m = 0ull;
#if LF_FL_SEER_VARISO && LF_FL_SEER_JOINT_QG
        if constexpr (USE_QG) {
          float q00 = 0.f, q01 = 0.f, q10 = 0.f, q11 = 0.f;
          if (!dense) {
            for (int hf = 0; hf < nLiveHf; ++hf) {
              q00 += sW[hf][q0][lane];
              q01 += sW[hf][q0 + 1][lane];
              if constexpr (MAX_T > 32) {
                q10 += sW[hf][q0][lane + 32];
                q11 += sW[hf][q0 + 1][lane + 32];
              }
            }
          }
          uint64_t fMask = chainFloor | pinTailBit;
          pinRowSpan(fMask, 8 * blkIdx, min(rows, 8 * blkIdx + (nLiveHf == 2 ? 8 : 4)));
          m = pickMaskQG(q00, q01, 0.f, 0.f, q10, q11, 0.f, 0.f, 2, fMask, dense);
        } else {
#endif
        float p0 = 0.f, p1 = 0.f;
        if (!dense) {
          for (int hf = 0; hf < nLiveHf; ++hf) {
            if constexpr (WIDE_PEAK == 2) {
              p0 = fmaxf(p0, fmaxf(sW[hf][q0][lane], sW[hf][q0 + 1][lane]));
              if constexpr (MAX_T > 32) { p1 = fmaxf(p1, fmaxf(sW[hf][q0][lane + 32], sW[hf][q0 + 1][lane + 32])); }
            } else {
              p0 += sW[hf][q0][lane] + sW[hf][q0 + 1][lane];
              if constexpr (MAX_T > 32) { p1 += sW[hf][q0][lane + 32] + sW[hf][q0 + 1][lane + 32]; }
            }
          }
        }
        uint64_t fMask = chainFloor | pinTailBit;
        pinRowSpan(fMask, 8 * blkIdx, min(rows, 8 * blkIdx + (nLiveHf == 2 ? 8 : 4)));
        m = pickMask(p0, p1, fMask, dense);
        if constexpr (WIDE_PEAK == 1) {
          if (!dense) {
            for (int hf = 0; hf < nLiveHf; ++hf) {
              pinQueryPeak(m, hf, q0);
              pinQueryPeak(m, hf, q0 + 1);
            }
            m &= fullM;
          }
        }
#if LF_FL_SEER_VARISO && LF_FL_SEER_JOINT_QG
        }
#endif
        if (lane == 0) {
          itemMask[(((size_t)(2 * blkIdx) * (size_t)heads + (size_t)h) << 6) + (size_t)Groups::PAIR] = m;
          if (nLiveHf == 2) {
            itemMask[(((size_t)(2 * blkIdx + 1) * (size_t)heads + (size_t)h) << 6) + (size_t)Groups::PAIR] = m;
          }
        }
        continue;
      }
    }
    const int hf = PAIR_HF ? (task / nPerHf) : 0;
    const int loc = PAIR_HF ? (task - hf * nPerHf) : task;
    const int rg = PAIR_HF ? (2 * blkIdx + hf) : blkIdx;
    const bool dense = (sBad[hf] != 0u) || (massFloor >= 1.f);
    int slotIdx, q0, width;
    if (loc < nQuads) {
      slotIdx = loc;
      q0 = loc * 4;
      width = 4;
    } else {
      const int off = tripOffsetAt(loc - nQuads);
      q0 = tiles - 3 - off;
      if (q0 < 0) { continue; }
      slotIdx = Groups::TRIP + off;
      width = 3;
    }
    uint64_t m = 0ull;
#if LF_FL_SEER_VARISO && LF_FL_SEER_JOINT_QG
    if constexpr (USE_QG) {
      float q00 = 0.f, q01 = 0.f, q02 = 0.f, q03 = 0.f;
      float q10 = 0.f, q11 = 0.f, q12 = 0.f, q13 = 0.f;
      if (!dense) {
        q00 = sW[hf][q0][lane];
        q01 = sW[hf][q0 + 1][lane];
        q02 = sW[hf][q0 + 2][lane];
        if (width > 3) { q03 = sW[hf][q0 + 3][lane]; }
        if constexpr (MAX_T > 32) {
          q10 = sW[hf][q0][lane + 32];
          q11 = sW[hf][q0 + 1][lane + 32];
          q12 = sW[hf][q0 + 2][lane + 32];
          if (width > 3) { q13 = sW[hf][q0 + 3][lane + 32]; }
        }
      }
      uint64_t fMask = chainFloor | pinTailBit;
      pinRowSpan(fMask, rg * 4, min(rows, rg * 4 + 4));
      m = pickMaskQG(q00, q01, q02, q03, q10, q11, q12, q13, width, fMask, dense);
    } else {
#endif
    float p0 = 0.f, p1 = 0.f;
    if (!dense) {
      for (int qi = 0; qi < width; ++qi) {
        if constexpr (WIDE_PEAK == 2) {
          p0 = fmaxf(p0, sW[hf][q0 + qi][lane]);
          if constexpr (MAX_T > 32) { p1 = fmaxf(p1, sW[hf][q0 + qi][lane + 32]); }
        } else {
          p0 += sW[hf][q0 + qi][lane];
          if constexpr (MAX_T > 32) { p1 += sW[hf][q0 + qi][lane + 32]; }
        }
      }
    }
    uint64_t fMask = chainFloor | pinTailBit;
    pinRowSpan(fMask, rg * 4, min(rows, rg * 4 + 4));
    m = pickMask(p0, p1, fMask, dense);
    if constexpr (WIDE_PEAK == 1) {
      if (!dense) {
        for (int qi = 0; qi < width; ++qi) {
          pinQueryPeak(m, hf, q0 + qi);
        }
        m &= fullM;
      }
    }
#if LF_FL_SEER_VARISO && LF_FL_SEER_JOINT_QG
    }
#endif
    if (lane == 0) {
      itemMask[(((size_t)rg * (size_t)heads + (size_t)h) << 6) + (size_t)slotIdx] = m;
    }
  }

  if (blkIdx == 0 && h == 0 && tid == 0) {
    spBuf[0] = Groups::TAG;
    spBuf[1] = spDiag;
    spBuf[2] = (uint32_t)tiles;
    spBuf[3] = (uint32_t)heads;
    spBuf[4] = writeChunkHeader ? (uint32_t)chunkRow0 : 0u;
    spBuf[5] = writeChunkHeader ? (uint32_t)rows : 0u;
#pragma unroll
    for (int z = 6; z < 16; ++z) { spBuf[z] = 0u; }
  }
}
#endif
}  // namespace seer
