// fg2rl2_tu.cu - Ampere (sm_80/sm_86, opt-in) / Ada (sm_89) / GeForce Blackwell (sm_120 / sm_121) L2-tiled 32-wide FP16-accum grid attention (flashGrid2R A16).
// Guarded by #if LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86 (empty TU when all 0); device body guarded by sm_80/sm_86/sm_89/sm_120/sm_121
// so 8-arch builds (sm_75,80,86,89,90a,100a,120,121) stay clean.
#include "fg2rl2.h"
#if LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89 || LF_FG2R_L2_SM80 || LF_FG2R_L2_SM86
#include <algorithm>
#include <atomic>
#include <cmath>
#if LF_MOL1_F8L128_SM12 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
#include <climits>
#include <mutex>
#endif
#include <type_traits>

#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif

namespace fg2rl2 {
static_assert(SMEM <= 101376 && (size_t)MINB * (SMEM + 1024) <= 101376, "fits sm_89/sm_12x 99 KB max dynamic SMEM");
static_assert((size_t)WARPS * RR * 16 * 64 <= 2 * STAGE, "epilogue Os fits stages");

#if (LF_FG2R_L2_SM89 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890) || \
    (LF_FG2R_L2_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)) || \
    (LF_FG2R_L2_SM80 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800) || \
    (LF_FG2R_L2_SM86 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860)
#define FG2RL2_DEV 1
#else
#define FG2RL2_DEV 0
#endif

#if (LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_ST3_SM12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)) || \
    (LF_FG2R_L2_SM12 != 2 && LF_FG2R_L2_SM89 && LF_FG2RL2_ST3_SM89 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890) || \
    (LF_FG2R_L2_SM12 != 2 && LF_FG2R_L2_SM80 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800) || \
    (LF_FG2R_L2_SM12 != 2 && LF_FG2R_L2_SM86 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860)
#define FG2RL2_ST3_DEV 1
#else
#define FG2RL2_ST3_DEV 0
#endif

#if FG2RL2_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; }
__device__ __forceinline__ uint32_t asU32(__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; }
__device__ __forceinline__ uint32_t asU32(__nv_bfloat162 b) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&b)); return u; }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ int fa2Kv32(int row, int col) {
  return row * 32 + (((col >> 3) ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ int bSwz(int row, int c8) {
  if constexpr (!SWZ_BIAS) return c8 * 8;
  else return (c8 ^ ((row >> 1) & 3)) * 8;
}
#if FG2RL2_ST3_DEV
__device__ __forceinline__ void cpAsync16A(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void mma16816_lsum4(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ __half2 f2h2_rd(float x) {
  const __half h = __float2half_rd(x);
  return __half2(h, h);
}
#endif
#endif

#if FG2RL2_ST3_DEV && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && \
    defined(LF_GRID_HEADS_ADA) && LF_GRID_HEADS_ADA && defined(LF_GRID_TAIL32_ADA) && LF_GRID_TAIL32_ADA
#define FG2RL2_TAIL32_DEV 1
#else
#define FG2RL2_TAIL32_DEV 0
#endif

#if FG2RL2_TAIL32_DEV
template <bool tail, class OT, bool NOGATE>
__device__ __forceinline__ void grid2RStage3(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                   OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                   size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* __restrict__ pvOvf) {
#else
template <class OT, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flashGrid2RL2Sm12K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                   OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                   size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* __restrict__ pvOvf) {
#endif
#if FG2RL2_ST3_DEV
#if !FG2RL2_TAIL32_DEV
  constexpr bool tail = false;
#endif
  // The final 1-32 queries use two warps per head. Two neighboring heads
  // share a block, each with two 10 KiB stages inside the existing 48 KiB.
  constexpr int D = 32, LDK = 32, NTR = tail ? 64 / RR : WARPS * 32;
  constexpr int biasRows = NTR * RR / 4;
  constexpr int copies = BK * 4 / NTR;
  constexpr size_t stageBytes = tail ? RR * 2 * BK * LDK * 2 + 32 * LDB * 2 : STAGE;
  static_assert(!tail || 4 * stageBytes <= 3 * STAGE);
  constexpr float SPEC_RISE = LF_SPEC_RISE16;
  extern __shared__ __align__(16) unsigned char smem[];
  // Only the first 128 threads take the tail path. They use a counted
  // barrier after each asynchronous wait and before reusing a stage.
  auto sync = []() {
    if constexpr (tail) asm volatile("bar.sync 1, 128;" ::: "memory");
    else __syncthreads();
  };
  const int group = tail ? threadIdx.x / 64 : 0;
  const uint32_t sb = su(smem + group * 2 * stageBytes);
  const int tid = threadIdx.x - group * 64;
  const int rg = tid / NTR, tr = tid % NTR;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out) {
    if constexpr (tail) {
      hOut = (blockIdx.y & 7u) + group;
      rlOut = (blockIdx.y >> 3) * RR + rg;
      liveOut = rlOut < rowsTotal;
      if (!liveOut) rlOut = rowsTotal - 1;
      q0Out = (n / BQ) * BQ;
      return;
    }
    const size_t perHead = (rowsTotal + RR - 1) / RR;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && LF_GRID_HEADS_ADA
    // Eight-head form of sw < 0, avoiding a runtime divide and remainder.
    if (!NOGATE && std::is_same_v<OT, __nv_bfloat16> && heads == 8 && sw == ADA_HEADS_SW && n >= 512 && n <= 1024 &&
        posStride == 1024 && gridDim.y == perHead * 8) {
      hOut = blockIdx.y & 7u;
      rlOut = (blockIdx.y >> 3) * RR + rg;
      liveOut = rlOut < rowsTotal;
      if (!liveOut) rlOut = rowsTotal - 1;
      q0Out = blockIdx.x * BQ;
      return;
    }
#endif
    size_t b, qt;
    if (sw > 0) {
      const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, perHeadBlocks = perHead * nq;
      const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
      const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
      b = (L / perHeadBlocks) * perHead + group * sw + within % gsz; qt = within / gsz;
    } else if (sw < 0) {
      b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads; qt = blockIdx.x;
    } else { b = blockIdx.y; qt = blockIdx.x; }
    hOut = (int)(b / perHead);
    rlOut = (b % perHead) * RR + rg;
    liveOut = rlOut < rowsTotal;
    if (!liveOut) rlOut = rowsTotal - 1;
    q0Out = (int)qt * BQ;
  };

  size_t kvElemOff, bElemOff0;
  uint32_t kDst0, bDst0;
  bool bOk0, bOk1, warpLive;
  uint32_t qa[MT][2][4];
  {
    int h, q0; size_t rl; bool live;
    decodeBlock(h, rl, live, q0);
    const int Wd = heads * D;
    const size_t baseOff = rl * rowStride + (size_t)(h * D);
    const int jj = tr >> 2, kc = (tr & 3) * 8;
    kvElemOff = baseOff + (size_t)jj * posStride + (size_t)(Wd + kc);
    kDst0 = sb + (uint32_t)(rg * 2 * BK * LDK * 2 + fa2Kv32(jj, kc) * 2);
    const int qi0 = tid >> 2, c8 = tid & 3;
    bDst0 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + (qi0 * LDB + bSwz(qi0, c8)) * 2);
    const int bLiveRows = n - (q0 + qi0);
    bOk0 = 0 < bLiveRows;
    bOk1 = biasRows < bLiveRows;
    bElemOff0 = ((size_t)h * (size_t)n + (size_t)(q0 + qi0)) * (size_t)biasStride + (size_t)(c8 * 8);

    warpLive = (q0 + warp * 16 * MT) < n;
    const half* base = qkvg + baseOff;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e);
      float2 f = __half22float2(v);
      if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e); qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  const int Wd = heads * D;
  const size_t kvStep = (size_t)BK * posStride;
#if FG2RL2_TAIL32_DEV
  const size_t bRowStep = (size_t)biasRows * biasStride;

  auto issueFullOff = [&](uint32_t soff) {
#pragma unroll
    for (int u = 0; u < copies; ++u) {
      const int row = u * (NTR / 4);
      const size_t src = kvElemOff + (size_t)row * posStride;
      const uint32_t dst = kDst0 + soff + row * LDK * 2;
      const half* kp = qkvg + src;
      cpAsync16A(dst, kp);
      cpAsync16A(dst + (uint32_t)(BK * LDK * 2), kp + Wd);
    }
    cpAsync16(bDst0 + soff, bOk0 ? (bias + bElemOff0) : bias, bOk0);
    cpAsync16(bDst0 + soff + (uint32_t)(biasRows * LDB * 2), bOk1 ? (bias + bElemOff0 + bRowStep) : bias, bOk1);
    cpCommit();
    kvElemOff += kvStep; bElemOff0 += BK;
  };
  auto issueLastOff = [&](int j0, uint32_t soff) {
#pragma unroll
    for (int u = 0; u < copies; ++u) {
      const int row = u * (NTR / 4);
      const size_t src = kvElemOff + (size_t)row * posStride;
      const uint32_t dst = kDst0 + soff + row * LDK * 2;
      const bool kOk = (j0 + (tr >> 2) + row) < n;
      cpAsync16(dst, kOk ? (qkvg + src) : qkvg, kOk);
      cpAsync16(dst + (uint32_t)(BK * LDK * 2), kOk ? (qkvg + src + Wd) : qkvg, kOk);
    }
    const bool jOk = (j0 + (tid & 3) * 8) < n;
    const bool ok0 = bOk0 && jOk;
    const bool ok1 = bOk1 && jOk;
    cpAsync16(bDst0 + soff, ok0 ? (bias + bElemOff0) : bias, ok0);
    cpAsync16(bDst0 + soff + (uint32_t)(biasRows * LDB * 2), ok1 ? (bias + bElemOff0 + bRowStep) : bias, ok1);
    cpCommit();
  };

#else
  const size_t bRowStep64 = (size_t)64 * (size_t)biasStride;

  auto issueFullOff = [&](uint32_t soff) {
    const half* kp = qkvg + kvElemOff;
    cpAsync16A(kDst0 + soff, kp);
    cpAsync16A(kDst0 + soff + (uint32_t)(BK * LDK * 2), kp + Wd);
    cpAsync16(bDst0 + soff, bOk0 ? (bias + bElemOff0) : bias, bOk0);
    cpAsync16(bDst0 + soff + (uint32_t)(64 * LDB * 2), bOk1 ? (bias + bElemOff0 + bRowStep64) : bias, bOk1);
    cpCommit();
    kvElemOff += kvStep; bElemOff0 += BK;
  };
  auto issueLastOff = [&](int j0, uint32_t soff) {
    const bool kOk = (j0 + (tr >> 2)) < n;
    cpAsync16(kDst0 + soff, kOk ? (qkvg + kvElemOff) : qkvg, kOk);
    cpAsync16(kDst0 + soff + (uint32_t)(BK * LDK * 2), kOk ? (qkvg + kvElemOff + Wd) : qkvg, kOk);
    const bool jOk = (j0 + (tid & 3) * 8) < n;
    const bool ok0 = bOk0 && jOk;
    const bool ok1 = bOk1 && jOk;
    cpAsync16(bDst0 + soff, ok0 ? (bias + bElemOff0) : bias, ok0);
    cpAsync16(bDst0 + soff + (uint32_t)(64 * LDB * 2), ok1 ? (bias + bElemOff0 + bRowStep64) : bias, ok1);
    cpCommit();
  };

#endif
  const int tiles = (n + BK - 1) / BK;
  if (tiles > 1) issueFullOff(0u); else issueLastOff(0, 0u);
  if constexpr (!tail) {
    if (tiles > 2) issueFullOff((uint32_t)STAGE);
    else if (tiles == 2) issueLastOff(BK, (uint32_t)STAGE);
  }

  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum[MT][4] = {};
  __half2 hn[MT][2], mxThr[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bCAdd = lane >> 4;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vCol0 = (lane >> 4) * 8;
  const uint32_t kLdBase  = sb + (uint32_t)(rg * 2 * BK * LDK * 2 + fa2Kv32(lane & 7, (lane >> 3) * 8) * 2);
  const uint32_t vLdBase0 = sb + (uint32_t)((rg * 2 + 1) * BK * LDK * 2 + fa2Kv32(vRowL, vCol0) * 2);
  const uint32_t vLdBase2 = sb + (uint32_t)((rg * 2 + 1) * BK * LDK * 2 + fa2Kv32(vRowL, 16 + vCol0) * 2);
  const uint32_t bLdBase0 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + ((warp * 16 * MT + bRowL) * LDB + bSwz(bRowL, bCAdd)) * 2);
  const uint32_t bLdBase2 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + ((warp * 16 * MT + bRowL) * LDB + bSwz(bRowL, 2 + bCAdd)) * 2);

  auto runTile = [&](int tile, uint32_t soff, uint32_t nxtSoff, auto isFirstTag, auto isLastTag, auto issueKindTag) {
    constexpr bool FIRST = decltype(isFirstTag)::value;
    constexpr bool LAST  = decltype(isLastTag)::value;
    constexpr int IK = decltype(issueKindTag)::value;
    if constexpr (!LAST) cpWait<1>(); else cpWait<0>();
    sync();
    if (warpLive) {
      const int liveKeys = LAST ? (n - tile * BK) : BK;
      uint32_t sh[MT][BK / 8][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mOff = (uint32_t)(mt * 16 * LDB * 2);
        uint32_t r4[4];
        ldsm4(r4, bLdBase0 + soff + mOff);
        sh[mt][0][0] = r4[0]; sh[mt][0][1] = r4[1]; sh[mt][1][0] = r4[2]; sh[mt][1][1] = r4[3];
        if constexpr (!LAST) {
          ldsm4(r4, bLdBase2 + soff + mOff);
          sh[mt][2][0] = r4[0]; sh[mt][2][1] = r4[1]; sh[mt][3][0] = r4[2]; sh[mt][3][1] = r4[3];
        } else {
          if (16 < liveKeys) {
            ldsm4(r4, bLdBase2 + soff + mOff);
            sh[mt][2][0] = r4[0]; sh[mt][2][1] = r4[1]; sh[mt][3][0] = r4[2]; sh[mt][3][1] = r4[3];
          } else {
            sh[mt][2][0] = sh[mt][2][1] = sh[mt][3][0] = sh[mt][3][1] = 0xFC00FC00u;
          }
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveKeys) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveKeys) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], kLdBase + soff);
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        if constexpr (LAST) { if (nt * 8 >= liveKeys) continue; }
        const int cur = nt & 1;
        if (nt + 1 < BK / 8 && (!LAST || (nt + 1) * 8 < liveKeys))
          ldsm4(kb[cur ^ 1], kLdBase + soff + (uint32_t)((nt + 1) * 8 * 32 * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }
      __half2 x0_[MT], x1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) {
          if (!LAST || nt * 8 < liveKeys) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        }
        x0_[mt] = x0; x1_[mt] = x1;
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], vLdBase0 + soff);
      if constexpr (FIRST) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = fmaxf(__low2float(x0_[mt]), __high2float(x0_[mt]));
          float t1 = fmaxf(__low2float(x1_[mt]), __high2float(x1_[mt]));
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          const float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
          mx[mt][0] = n0; mx[mt][1] = n1;
          hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          mxThr[mt][0] = f2h2_rd(n0 + SPEC_RISE); mxThr[mt][1] = f2h2_rd(n1 + SPEC_RISE);
        }
      } else {
        uint32_t anyMask = 0;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          anyMask |= asU32(__hgt2(x0_[mt], mxThr[mt][0]));
          anyMask |= asU32(__hgt2(x1_[mt], mxThr[mt][1]));
        }
        if (__any_sync(~0u, anyMask != 0u)) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            float t0 = fmaxf(__low2float(x0_[mt]), __high2float(x0_[mt]));
            float t1 = fmaxf(__low2float(x1_[mt]), __high2float(x1_[mt]));
            t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
            t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
            lsum[mt][0] *= c0; lsum[mt][2] *= c1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
            mxThr[mt][0] = f2h2_rd(n0 + SPEC_RISE); mxThr[mt][1] = f2h2_rd(n1 + SPEC_RISE);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
        if constexpr (LAST) { if (t * 16 >= liveKeys) continue; }
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int cur = (t * 2 + (et >> 1)) & 1;
          if (et + 2 < 4) ldsm4t(vb[cur ^ 1], vLdBase2 + soff + (uint32_t)(t * 16 * 32 * 2));
          else if (t + 1 < BK / 16 && (!LAST || (t + 1) * 16 < liveKeys))
            ldsm4t(vb[cur ^ 1], vLdBase0 + soff + (uint32_t)((t + 1) * 16 * 32 * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816_lsum4(lsum[mt], pa[mt], ONES_H2, ONES_H2);
      }
    }
    if constexpr (IK == 1) {
      issueFullOff(nxtSoff);
    } else if constexpr (IK == 2) {
      const int nxtTile = tile + 2;
      if (nxtTile < tiles) {
        if (nxtTile + 1 < tiles) issueFullOff(nxtSoff);
        else                     issueLastOff(nxtTile * BK, nxtSoff);
      }
    }
  };

  using K0 = std::integral_constant<int, 0>;
  using K1 = std::integral_constant<int, 1>;
  using K2 = std::integral_constant<int, 2>;
  constexpr uint32_t S0 = 0u, S1 = (uint32_t)STAGE, S2 = (uint32_t)(2 * STAGE);
  if constexpr (tail) {
    // Stage 0 is already in flight. Issue one tile ahead, then wait for
    // every warp to finish reading before reusing its stage.
    for (int tile = 0; tile < tiles; ++tile) {
      const uint32_t cur = (tile & 1) * stageBytes, next = stageBytes - cur;
      if (tile + 2 < tiles) issueFullOff(next);
      else if (tile + 1 < tiles) issueLastOff((tile + 1) * BK, next);
      if (!tile) runTile(tile, cur, 0, std::true_type{}, std::false_type{}, K0{});
      else if (tile + 1 == tiles) runTile(tile, cur, 0, std::false_type{}, std::true_type{}, K0{});
      else runTile(tile, cur, 0, std::false_type{}, std::false_type{}, K0{});
      if (tile + 1 < tiles) sync();
    }
  } else if (tiles == 1) {
    runTile(0, S0, S0, std::true_type{}, std::true_type{}, K0{});
  } else if (tiles == 2) {
    runTile(0, S0, S2, std::true_type{}, std::false_type{}, K0{});
    runTile(1, S1, S0, std::false_type{}, std::true_type{}, K0{});
  } else {
    runTile(0, S0, S2, std::true_type{}, std::false_type{}, K2{});
    int tile = 1;
    for (; tile + 5 < tiles; tile += 3) {
      runTile(tile,     S1, S0, std::false_type{}, std::false_type{}, K1{});
      runTile(tile + 1, S2, S1, std::false_type{}, std::false_type{}, K1{});
      runTile(tile + 2, S0, S2, std::false_type{}, std::false_type{}, K1{});
    }
    int st = 1;
    for (; tile < tiles - 1; ++tile) {
      const int nxtSt = (st == 0) ? 2 : (st - 1);
      runTile(tile, (uint32_t)st * (uint32_t)STAGE, (uint32_t)nxtSt * (uint32_t)STAGE,
              std::false_type{}, std::false_type{}, K2{});
      st = (st == 2) ? 0 : (st + 1);
    }
    runTile(tile, (uint32_t)st * (uint32_t)STAGE, 0u, std::false_type{}, std::true_type{}, K0{});
  }

  sync();
  int h, q0; size_t rl; bool live;
  decodeBlock(h, rl, live, q0);
  if (!warpLive || !live) return;
  uint8_t* Os = smem + (size_t)(threadIdx.x >> 5) * (16 * 64);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  constexpr uint32_t EXP_LO = std::is_same_v<OT, half> ? 0x7C00u : 0x7F80u;
  constexpr uint32_t EXP_HI = EXP_LO << 16;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum[mt][0]), lu1 = __float_as_uint(lsum[mt][2]);
    // Branchless normal-positive check: catches <= 0, subnormals, +-Inf, and NaN even under --use_fast_math.
    if (i0 < n) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (i1 < n) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      OT2 z0, z1;
      if constexpr (NOGATE) {
        z0 = cv(f0.x * inv0, f0.y * inv0);
        z1 = cv(f1.x * inv1, f1.y * inv1);
      } else {
        const half* base = qkvg + rl * rowStride + h * D;
        const int e = et * 8 + tig * 2;
        const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
        const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
        const float2 a = __half22float2(ga), b2 = __half22float2(gb);
        z0 = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
        z1 = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      }
      // Post-RNE packed exponent mask: catches |y| >= 65520 (half) / 0x1.ffp127f (bf16), +-Inf/NaN accumulators, and NaN gates.
      const uint32_t zu0 = asU32(z0), zu1 = asU32(z1);
      if (i0 < n) bad |= ((zu0 & EXP_LO) == EXP_LO) | ((zu0 & EXP_HI) == EXP_HI);
      if (i1 < n) bad |= ((zu1 & EXP_LO) == EXP_LO) | ((zu1 & EXP_HI) == EXP_HI);
      *reinterpret_cast<OT2*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = z0;
      *reinterpret_cast<OT2*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 4; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#if FG2RL2_TAIL32_DEV
}

template <class OT, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flashGrid2RL2Sm12K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                   OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                   size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* __restrict__ pvOvf) {
  if constexpr (!NOGATE && std::is_same_v<OT, __nv_bfloat16>) {
    if (heads == 8 && sw == ADA_HEADS_SW && n >= 512 && n <= 1024 && posStride == 1024 &&
        n % BQ != 0 && n % BQ <= 32 && blockIdx.x + 1 == gridDim.x &&
        gridDim.y == ((rowsTotal + RR - 1) / RR) * 8) {
      // Even head blocks own two adjacent heads. Full query tiles stay unchanged.
      if ((blockIdx.y & 1u) || threadIdx.x >= 128) return;
      grid2RStage3<true, OT, NOGATE>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rowsTotal,
                              rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
      return;
    }
  }
  grid2RStage3<false, OT, NOGATE>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rowsTotal,
                              rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
#endif
#elif FG2RL2_DEV
  constexpr int D = 32, LDK = 32, NT = WARPS * RR * 32, NTR = WARPS * 32;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  const int warp = tr >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rowsTotal + RR - 1) / RR;
  size_t b, qt;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, perHeadBlocks = perHead * nq;
    const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / perHeadBlocks) * perHead + group * sw + within % gsz; qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads; qt = blockIdx.x;
  } else { b = blockIdx.y; qt = blockIdx.x; }
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  constexpr int KV_CHUNKS = BK * (D / 8), B_CHUNKS = BQ * (BK / 8);
  constexpr int KV_PER = (KV_CHUNKS + NTR - 1) / NTR, B_PER = (B_CHUNKS + NT - 1) / NT;
  const half* kvCur[KV_PER]; int kvOff[KV_PER], kvJ[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    const int u = k * NTR + tr, jj = u / (D / 8), c = (u % (D / 8)) * 8;
    kvJ[k] = (KV_CHUNKS % NTR == 0 || u < KV_CHUNKS) ? jj : (1 << 30);
    kvOff[k] = fa2Kv32(jj, c) * 2;
    kvCur[k] = base + (size_t)jj * posStride + Wd + c;
  }
  const half* bCur[B_PER]; int bOff[B_PER], bC[B_PER]; bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    const int u = k * NT + (int)threadIdx.x, qi = u / (BK / 8), c8 = u % (BK / 8), c = c8 * 8, i = q0 + qi;
    const bool valid = B_CHUNKS % NT == 0 || u < B_CHUNKS;
    bRow[k] = valid && i < n;
    bC[k] = valid ? c : (1 << 30);
    bOff[k] = valid ? (qi * LDB + bSwz(qi, c8)) * 2 : 0;
    bCur[k] = biasHead + (size_t)(bRow[k] ? i : 0) * biasStride + c;
  }
  const size_t kvStep = (size_t)BK * posStride;
  const uint32_t kRgOff = (uint32_t)(rg * 2 * BK * LDK * 2);
  const uint32_t bStOff = (uint32_t)(RR * 2 * BK * LDK * 2);
  auto issue = [&](int j0, int st) {
    const uint32_t stBase = sb + (uint32_t)(st * STAGE);
    const uint32_t K = stBase + kRgOff, V = K + (uint32_t)(BK * LDK * 2), B = stBase + bStOff;
    const bool last = j0 + BK > n;
    if (!last) {
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        if (KV_CHUNKS % NTR == 0 || kvJ[k] < (1 << 30)) {
          cpAsync16(K + (uint32_t)kvOff[k], kvCur[k], true);
          cpAsync16(V + (uint32_t)kvOff[k], kvCur[k] + Wd, true);
        }
        kvCur[k] += kvStep;
      }
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        if (B_CHUNKS % NT == 0 || bC[k] < (1 << 30)) cpAsync16(B + (uint32_t)bOff[k], bRow[k] ? bCur[k] : biasHead, bRow[k]);
        bCur[k] += BK;
      }
      cpCommit();
      return;
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      if (kvJ[k] >= (1 << 30)) continue;
      const bool ok = j0 + kvJ[k] < n;
      cpAsync16(K + (uint32_t)kvOff[k], ok ? kvCur[k] : base, ok);
      cpAsync16(V + (uint32_t)kvOff[k], (ok ? kvCur[k] : base) + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      if (B_CHUNKS % NT != 0 && bC[k] >= (1 << 30)) continue;
      const bool ok = bRow[k] && j0 + bC[k] < n;
      cpAsync16(B + (uint32_t)bOff[k], ok ? bCur[k] : biasHead, ok);
    }
    cpCommit();
  };
  issue(0, 0);

  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    const half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e);
    float2 f = __half22float2(v);
    if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  auto ib = [&](int mt) { return q0 + warp * 16 * MT + mt * 16 + g; };
  const bool warpLive = q0 + warp * 16 * MT < n;
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[mt][ks][0] = q2(ib(mt), e); qa[mt][ks][1] = q2(ib(mt) + 8, e);
      qa[mt][ks][2] = q2(ib(mt), e + 8); qa[mt][ks][3] = q2(ib(mt) + 8, e + 8);
    }
  }
  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bCAdd = lane >> 4;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    if (warpLive) {
      const uint32_t stBase = sb + (uint32_t)(st * STAGE);
      const uint32_t K = stBase + kRgOff, V = K + (uint32_t)(BK * LDK * 2), B = stBase + bStOff;
      uint32_t sh[MT][BK / 8][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int qr = warp * 16 * MT + mt * 16 + bRowL;
#pragma unroll
        for (int nt = 0; nt < BK / 8; nt += 2) {
          uint32_t r4[4];
          ldsm4(r4, B + (uint32_t)((qr * LDB + bSwz(bRowL, nt + bCAdd)) * 2));
          sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], K + (uint32_t)(fa2Kv32(lane & 7, (lane >> 3) * 8) * 2));
      if (tile == tiles - 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jg = tile * BK + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int cur = nt & 1;
        if (nt + 1 < BK / 8) ldsm4(kb[cur ^ 1], K + (uint32_t)(fa2Kv32((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }
      constexpr float SPEC_RISE = LF_SPEC_RISE16;
      __half2 hn[MT][2];
      float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) over |= t0_[mt] > mx[mt][0] + SPEC_RISE || t1_[mt] > mx[mt][1] + SPEC_RISE;
        full = __any_sync(~0u, over);
        if (!full) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] + 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] + 8.f); }
        }
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], V + (uint32_t)(fa2Kv32(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          if (tile == 0) {
            const float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
            mx[mt][0] = n0; mx[mt][1] = n1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
            lsum0[mt] *= c0; lsum2[mt] *= c1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
          mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int cur = (t * 2 + (et >> 1)) & 1;
          if (et + 2 < 4) ldsm4t(vb[cur ^ 1], V + (uint32_t)(fa2Kv32(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8) * 2));
          else if (t + 1 < BK / 16) ldsm4t(vb[cur ^ 1], V + (uint32_t)(fa2Kv32((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
      }
    }
  }
  __syncthreads();
  if (!warpLive || !live) return;
  uint8_t* Os = smem + (size_t)(threadIdx.x >> 5) * (16 * 64);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  constexpr uint32_t EXP_LO = std::is_same_v<OT, half> ? 0x7C00u : 0x7F80u;
  constexpr uint32_t EXP_HI = EXP_LO << 16;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = ib(mt), i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum0[mt]), lu1 = __float_as_uint(lsum2[mt]);
    // Branchless normal-positive check: catches <= 0, subnormals, +-Inf, and NaN even under --use_fast_math.
    if (i0 < n) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (i1 < n) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      OT2 z0, z1;
      if constexpr (NOGATE) {
        z0 = cv(f0.x * inv0, f0.y * inv0);
        z1 = cv(f1.x * inv1, f1.y * inv1);
      } else {
        const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
        const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
        const float2 a = __half22float2(ga), b2 = __half22float2(gb);
        z0 = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
        z1 = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      }
      // Post-RNE packed exponent mask: catches |y| >= 65520 (half) / 0x1.ffp127f (bf16), +-Inf/NaN accumulators, and NaN gates.
      const uint32_t zu0 = asU32(z0), zu1 = asU32(z1);
      if (i0 < n) bad |= ((zu0 & EXP_LO) == EXP_LO) | ((zu0 & EXP_HI) == EXP_HI);
      if (i1 < n) bad |= ((zu1 & EXP_LO) == EXP_LO) | ((zu1 & EXP_HI) == EXP_HI);
      *reinterpret_cast<OT2*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = z0;
      *reinterpret_cast<OT2*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 4; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf;
#endif
}

static size_t launchSmemFor(int cc) {
  if (cc >= 120 && ST3_SM12) return 3 * STAGE;
  if (cc == 89 && ST3_SM89) return 3 * STAGE;
  if (cc == 80 && ST3_SM80) return 3 * STAGE;
  if (cc == 86 && ST3_SM86) return 3 * STAGE;
  return 2 * STAGE;
}

static size_t launchSmemNow() {
  if constexpr (!ST3_SM12 && !ST3_SM89 && !ST3_SM80 && !ST3_SM86) return 2 * STAGE;
  // (a card that cannot be asked: the larger size, which CUDA refuses where it was not granted)
  static std::atomic<int> devSmem[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 3 * STAGE;
  if (dev < 64) {
    const int sm = devSmem[dev].load(std::memory_order_relaxed);
    if (sm != 0) return (size_t)sm;
  }
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
    return 3 * STAGE;
  const size_t sm = launchSmemFor(maj * 10 + min);
  if (dev < 64) devSmem[dev].store((int)sm, std::memory_order_relaxed);
  return sm;
}

bool ready(int cc) {
  cudaFuncAttributes a{}, b{}, c{};
  const auto okArch = [&](const cudaFuncAttributes& x) {
    if (x.numRegs <= 4) return false;
    if (cc == 80) return LF_FG2R_L2_SM80 && x.binaryVersion == 80 && x.ptxVersion == 80;
    if (cc == 86) return ST3_SM86 && x.binaryVersion == 86 && x.ptxVersion == 86;
    return (cc == 89 ? (LF_FG2R_L2_SM89 && x.binaryVersion == 89 && x.ptxVersion >= 89)
                     : (LF_FG2R_L2_SM12 && x.ptxVersion >= 120));
  };
  if (cudaFuncGetAttributes(&a, flashGrid2RL2Sm12K<half, false>) != cudaSuccess || !okArch(a) ||
      cudaFuncGetAttributes(&b, flashGrid2RL2Sm12K<half, true>) != cudaSuccess || !okArch(b) ||
      cudaFuncGetAttributes(&c, flashGrid2RL2Sm12K<__nv_bfloat16, false>) != cudaSuccess || !okArch(c)) {
    (void)cudaGetLastError();
    return false;
  }
  const size_t sm = launchSmemFor(cc);
  if (cudaFuncSetAttribute(flashGrid2RL2Sm12K<half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess ||
      cudaFuncSetAttribute(flashGrid2RL2Sm12K<half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess ||
      cudaFuncSetAttribute(flashGrid2RL2Sm12K<__nv_bfloat16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

template <class OT, bool NOGATE>
static void launchImpl(const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* pvOvf, cudaStream_t stream) {
  const size_t sm = launchSmemNow();
  const size_t per = (size_t)(65535 / heads) * RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR - 1) / RR * heads));
    flashGrid2RL2Sm12K<OT, NOGATE><<<grid, 32 * WARPS * RR, sm, stream>>>(
        qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
  }
}

void launchHalf(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream) {
  if (nogate)
    launchImpl<half, true>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
  else
    launchImpl<half, false>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

void launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream) {
#if LF_GRID_HEADS_ADA == 2
  if (ST3_SM89 && n >= 512 && n <= 1024) sw = adaHeadOrder(sw, heads, posStride);
#endif
  launchImpl<__nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

#if LF_DEAD_QK_HEADS
template <class OT, bool NOGATE>
static void launchImplLive(const half* qkvg, const half* bias, int biasStride, OT* out,
                           int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                           size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                           int sw, unsigned* pvOvf, cudaStream_t stream) {
  if (liveHeads <= 0) return;
  const int runH = std::min(liveHeads, heads);
  const int swRun = (runH < heads && sw < 0) ? 0 : sw;
  const size_t sm = launchSmemNow();
  const size_t per = (size_t)(65535 / runH) * RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR - 1) / RR * runH));
    flashGrid2RL2Sm12K<OT, NOGATE><<<grid, 32 * WARPS * RR, sm, stream>>>(
        qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, swRun, pvOvf);
  }
}

void launchHalfLive(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                    int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, unsigned* pvOvf, cudaStream_t stream) {
  if (nogate)
    launchImplLive<half, true>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
  else
    launchImplLive<half, false>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

void launchBf16Live(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                    int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                    size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                    int sw, unsigned* pvOvf, cudaStream_t stream) {
  launchImplLive<__nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}
#endif

#if LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
#define FG2RL2_RR4_DEV 1
#if !FG2RL2_ST3_DEV
__device__ __forceinline__ void cpAsync16A(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void mma16816_lsum4(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ __half2 f2h2_rd(float x) {
  const __half h = __float2half_rd(x);
  return __half2(h, h);
}
#endif
#else
#define FG2RL2_RR4_DEV 0
#endif

template <class OT, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR4 * 32, 1)
flashGrid2RL2RR4Sm12K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                      OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                      size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, unsigned* __restrict__ pvOvf) {
#if FG2RL2_RR4_DEV
  constexpr int D = 32, LDK = 32;
  constexpr float SPEC_RISE = LF_SPEC_RISE16;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7, tr = tid & 127;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out) {
    const size_t perHead = (rowsTotal + RR4 - 1) / RR4;
    size_t b, qt;
    if (sw > 0) {
      const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, perHeadBlocks = perHead * nq;
      const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
      const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
      b = (L / perHeadBlocks) * perHead + group * sw + within % gsz; qt = within / gsz;
    } else if (sw < 0) {
      b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads; qt = blockIdx.x;
    } else { b = blockIdx.y; qt = blockIdx.x; }
    hOut = (int)(b / perHead);
    rlOut = (b % perHead) * RR4 + rg;
    liveOut = rlOut < rowsTotal;
    if (!liveOut) rlOut = rowsTotal - 1;
    q0Out = (int)qt * BQ;
  };

  size_t kvElemOff, bElemOff0;
  uint32_t kDst0, bDst0;
  bool bOk0, warpLive;
  uint32_t qa[MT][2][4];
  {
    int h, q0; size_t rl; bool live;
    decodeBlock(h, rl, live, q0);
    const int Wd = heads * D;
    const size_t baseOff = rl * rowStride + (size_t)(h * D);
    const int jj = tr >> 2, kc = (tr & 3) * 8;
    kvElemOff = baseOff + (size_t)jj * posStride + (size_t)(Wd + kc);
    kDst0 = sb + (uint32_t)(rg * 2 * BK * LDK * 2 + fa2Kv32(jj, kc) * 2);
    // 512 threads = 128 bias rows * 4 chunks -> 1 cp.async per thread for Bias (zero row split).
    const int qi0 = tid >> 2, c8 = tid & 3;
    bDst0 = sb + (uint32_t)(RR4 * 2 * BK * LDK * 2 + (qi0 * LDB + bSwz(qi0, c8)) * 2);
    bOk0 = (q0 + qi0) < n;
    bElemOff0 = ((size_t)h * (size_t)n + (size_t)(q0 + qi0)) * (size_t)biasStride + (size_t)(c8 * 8);

    warpLive = (q0 + warp * 16 * MT) < n;
    const half* base = qkvg + baseOff;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e);
      float2 f = __half22float2(v);
      if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e); qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  const int Wd = heads * D;
  const size_t kvStep = (size_t)BK * posStride;

  auto issueFullOff = [&](uint32_t soff) {
    const half* kp = qkvg + kvElemOff;
    cpAsync16A(kDst0 + soff, kp);
    cpAsync16A(kDst0 + soff + (uint32_t)(BK * LDK * 2), kp + Wd);
    cpAsync16(bDst0 + soff, bOk0 ? (bias + bElemOff0) : bias, bOk0);
    cpCommit();
    kvElemOff += kvStep; bElemOff0 += BK;
  };
  auto issueLastOff = [&](int j0, uint32_t soff) {
    const bool kOk = (j0 + (tr >> 2)) < n;
    cpAsync16(kDst0 + soff, kOk ? (qkvg + kvElemOff) : qkvg, kOk);
    cpAsync16(kDst0 + soff + (uint32_t)(BK * LDK * 2), kOk ? (qkvg + kvElemOff + Wd) : qkvg, kOk);
    const bool ok0 = bOk0 && ((j0 + (tid & 3) * 8) < n);
    cpAsync16(bDst0 + soff, ok0 ? (bias + bElemOff0) : bias, ok0);
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (tiles > 1) issueFullOff(0u); else issueLastOff(0, 0u);
  if (tiles > 2) issueFullOff((uint32_t)STAGE_RR4);
  else if (tiles == 2) issueLastOff(BK, (uint32_t)STAGE_RR4);

  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum[MT][4] = {};
  __half2 hn[MT][2], mxThr[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bCAdd = lane >> 4;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vCol0 = (lane >> 4) * 8;
  const uint32_t kLdBase  = sb + (uint32_t)(rg * 2 * BK * LDK * 2 + fa2Kv32(lane & 7, (lane >> 3) * 8) * 2);
  const uint32_t vLdBase0 = sb + (uint32_t)((rg * 2 + 1) * BK * LDK * 2 + fa2Kv32(vRowL, vCol0) * 2);
  const uint32_t vLdBase2 = sb + (uint32_t)((rg * 2 + 1) * BK * LDK * 2 + fa2Kv32(vRowL, 16 + vCol0) * 2);
  const uint32_t bLdBase0 = sb + (uint32_t)(RR4 * 2 * BK * LDK * 2 + ((warp * 16 * MT + bRowL) * LDB + bSwz(bRowL, bCAdd)) * 2);
  const uint32_t bLdBase2 = sb + (uint32_t)(RR4 * 2 * BK * LDK * 2 + ((warp * 16 * MT + bRowL) * LDB + bSwz(bRowL, 2 + bCAdd)) * 2);

  auto runTile = [&](int tile, uint32_t soff, uint32_t nxtSoff, auto isFirstTag, auto isLastTag, auto issueKindTag) {
    constexpr bool FIRST = decltype(isFirstTag)::value;
    constexpr bool LAST  = decltype(isLastTag)::value;
    constexpr int IK = decltype(issueKindTag)::value;
    if constexpr (!LAST) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    if (warpLive) {
      const int liveKeys = LAST ? (n - tile * BK) : BK;
      uint32_t sh[MT][BK / 8][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mOff = (uint32_t)(mt * 16 * LDB * 2);
        uint32_t r4[4];
        ldsm4(r4, bLdBase0 + soff + mOff);
        sh[mt][0][0] = r4[0]; sh[mt][0][1] = r4[1]; sh[mt][1][0] = r4[2]; sh[mt][1][1] = r4[3];
        if constexpr (!LAST) {
          ldsm4(r4, bLdBase2 + soff + mOff);
          sh[mt][2][0] = r4[0]; sh[mt][2][1] = r4[1]; sh[mt][3][0] = r4[2]; sh[mt][3][1] = r4[3];
        } else {
          if (16 < liveKeys) {
            ldsm4(r4, bLdBase2 + soff + mOff);
            sh[mt][2][0] = r4[0]; sh[mt][2][1] = r4[1]; sh[mt][3][0] = r4[2]; sh[mt][3][1] = r4[3];
          } else {
            sh[mt][2][0] = sh[mt][2][1] = sh[mt][3][0] = sh[mt][3][1] = 0xFC00FC00u;
          }
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveKeys) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveKeys) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], kLdBase + soff);
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        if constexpr (LAST) { if (nt * 8 >= liveKeys) continue; }
        const int cur = nt & 1;
        if (nt + 1 < BK / 8 && (!LAST || (nt + 1) * 8 < liveKeys))
          ldsm4(kb[cur ^ 1], kLdBase + soff + (uint32_t)((nt + 1) * 8 * 32 * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }
      __half2 x0_[MT], x1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) {
          if (!LAST || nt * 8 < liveKeys) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        }
        x0_[mt] = x0; x1_[mt] = x1;
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], vLdBase0 + soff);
      if constexpr (FIRST) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = fmaxf(__low2float(x0_[mt]), __high2float(x0_[mt]));
          float t1 = fmaxf(__low2float(x1_[mt]), __high2float(x1_[mt]));
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          const float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
          mx[mt][0] = n0; mx[mt][1] = n1;
          hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          mxThr[mt][0] = f2h2_rd(n0 + SPEC_RISE); mxThr[mt][1] = f2h2_rd(n1 + SPEC_RISE);
        }
      } else {
        uint32_t anyMask = 0;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          anyMask |= asU32(__hgt2(x0_[mt], mxThr[mt][0]));
          anyMask |= asU32(__hgt2(x1_[mt], mxThr[mt][1]));
        }
        if (__any_sync(~0u, anyMask != 0u)) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            float t0 = fmaxf(__low2float(x0_[mt]), __high2float(x0_[mt]));
            float t1 = fmaxf(__low2float(x1_[mt]), __high2float(x1_[mt]));
            t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
            t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
            lsum[mt][0] *= c0; lsum[mt][2] *= c1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
            mxThr[mt][0] = f2h2_rd(n0 + SPEC_RISE); mxThr[mt][1] = f2h2_rd(n1 + SPEC_RISE);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
        if constexpr (LAST) { if (t * 16 >= liveKeys) continue; }
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int cur = (t * 2 + (et >> 1)) & 1;
          if (et + 2 < 4) ldsm4t(vb[cur ^ 1], vLdBase2 + soff + (uint32_t)(t * 16 * 32 * 2));
          else if (t + 1 < BK / 16 && (!LAST || (t + 1) * 16 < liveKeys))
            ldsm4t(vb[cur ^ 1], vLdBase0 + soff + (uint32_t)((t + 1) * 16 * 32 * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816_lsum4(lsum[mt], pa[mt], ONES_H2, ONES_H2);
      }
    }
    if constexpr (IK == 1) {
      issueFullOff(nxtSoff);
    } else if constexpr (IK == 2) {
      const int nxtTile = tile + 2;
      if (nxtTile < tiles) {
        if (nxtTile + 1 < tiles) issueFullOff(nxtSoff);
        else                     issueLastOff(nxtTile * BK, nxtSoff);
      }
    }
  };

  using K0 = std::integral_constant<int, 0>;
  using K1 = std::integral_constant<int, 1>;
  using K2 = std::integral_constant<int, 2>;
  constexpr uint32_t S0 = 0u, S1 = (uint32_t)STAGE_RR4, S2 = (uint32_t)(2 * STAGE_RR4);
  if (tiles == 1) {
    runTile(0, S0, S0, std::true_type{}, std::true_type{}, K0{});
  } else if (tiles == 2) {
    runTile(0, S0, S2, std::true_type{}, std::false_type{}, K0{});
    runTile(1, S1, S0, std::false_type{}, std::true_type{}, K0{});
  } else {
    runTile(0, S0, S2, std::true_type{}, std::false_type{}, K2{});
    int tile = 1;
    for (; tile + 5 < tiles; tile += 3) {
      runTile(tile,     S1, S0, std::false_type{}, std::false_type{}, K1{});
      runTile(tile + 1, S2, S1, std::false_type{}, std::false_type{}, K1{});
      runTile(tile + 2, S0, S2, std::false_type{}, std::false_type{}, K1{});
    }
    int st = 1;
    for (; tile < tiles - 1; ++tile) {
      const int nxtSt = (st == 0) ? 2 : (st - 1);
      runTile(tile, (uint32_t)st * (uint32_t)STAGE_RR4, (uint32_t)nxtSt * (uint32_t)STAGE_RR4,
              std::false_type{}, std::false_type{}, K2{});
      st = (st == 2) ? 0 : (st + 1);
    }
    runTile(tile, (uint32_t)st * (uint32_t)STAGE_RR4, 0u, std::false_type{}, std::true_type{}, K0{});
  }

  __syncthreads();
  int h, q0; size_t rl; bool live;
  decodeBlock(h, rl, live, q0);
  if (!warpLive || !live) return;
  uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * 64);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  constexpr uint32_t EXP_LO = std::is_same_v<OT, half> ? 0x7C00u : 0x7F80u;
  constexpr uint32_t EXP_HI = EXP_LO << 16;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum[mt][0]), lu1 = __float_as_uint(lsum[mt][2]);
    if (i0 < n) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (i1 < n) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      OT2 z0, z1;
      if constexpr (NOGATE) {
        z0 = cv(f0.x * inv0, f0.y * inv0);
        z1 = cv(f1.x * inv1, f1.y * inv1);
      } else {
        const half* base = qkvg + rl * rowStride + h * D;
        const int e = et * 8 + tig * 2;
        const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
        const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
        const float2 a = __half22float2(ga), b2 = __half22float2(gb);
        z0 = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
        z1 = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      }
      const uint32_t zu0 = asU32(z0), zu1 = asU32(z1);
      if (i0 < n) bad |= ((zu0 & EXP_LO) == EXP_LO) | ((zu0 & EXP_HI) == EXP_HI);
      if (i1 < n) bad |= ((zu1 & EXP_LO) == EXP_LO) | ((zu1 & EXP_HI) == EXP_HI);
      *reinterpret_cast<OT2*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = z0;
      *reinterpret_cast<OT2*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 4; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw; (void)pvOvf;
#endif
}

static bool prepRR4Kernel(const void* fn, size_t maxSmem) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess ||
      a.binaryVersion != 120 || a.ptxVersion < 120 || a.numRegs <= 4 ||
      (size_t)a.sharedSizeBytes + SMEM_RR4 > maxSmem) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_RR4) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool readyRR4() {
  int dev = 0, maj = 0, min = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || min != 0 || (size_t)maxSmem < SMEM_RR4) return false;
  return prepRR4Kernel((const void*)flashGrid2RL2RR4Sm12K<half, false>, (size_t)maxSmem) &&
         prepRR4Kernel((const void*)flashGrid2RL2RR4Sm12K<half, true>, (size_t)maxSmem) &&
         prepRR4Kernel((const void*)flashGrid2RL2RR4Sm12K<__nv_bfloat16, false>, (size_t)maxSmem);
}

template <class OT, bool NOGATE>
static void launchImplRR4(const half* qkvg, const half* bias, int biasStride, OT* out,
                          int n, int heads, float scale, const float* qBias, size_t rows,
                          size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                          int sw, unsigned* pvOvf, cudaStream_t stream) {
  if (n <= 0 || rows == 0 || heads <= 0 || heads > 65535) return;
  const size_t per = (size_t)(65535 / heads) * RR4;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR4 - 1) / RR4 * heads));
    flashGrid2RL2RR4Sm12K<OT, NOGATE><<<grid, 32 * WARPS * RR4, SMEM_RR4, stream>>>(
        qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, sw, pvOvf);
  }
}

void launchHalfRR4(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* pvOvf, cudaStream_t stream) {
  if (nogate)
    launchImplRR4<half, true>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
  else
    launchImplRR4<half, false>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

void launchBf16RR4(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* pvOvf, cudaStream_t stream) {
  launchImplRR4<__nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

#if LF_DEAD_QK_HEADS
template <class OT, bool NOGATE>
static void launchImplRR4Live(const half* qkvg, const half* bias, int biasStride, OT* out,
                              int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                              size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                              int sw, unsigned* pvOvf, cudaStream_t stream) {
  if (liveHeads <= 0) return;
  const int runH = std::min(liveHeads, heads);
  const int swRun = (runH < heads && sw < 0) ? 0 : sw;
  const size_t per = (size_t)(65535 / runH) * RR4;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR4 - 1) / RR4 * runH));
    flashGrid2RL2RR4Sm12K<OT, NOGATE><<<grid, 32 * WARPS * RR4, SMEM_RR4, stream>>>(
        qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, swRun, pvOvf);
  }
}

void launchHalfRR4Live(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                       int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* pvOvf, cudaStream_t stream) {
  if (nogate)
    launchImplRR4Live<half, true>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
  else
    launchImplRR4Live<half, false>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}

void launchBf16RR4Live(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                       int n, int heads, int liveHeads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* pvOvf, cudaStream_t stream) {
  launchImplRR4Live<__nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, liveHeads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, stream);
}
#endif

#if LF_MOL1_F8L128_SM12 && LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
__global__ void __launch_bounds__(WARPS * RR4 * 32, 1)
flash8L128Bf16G16K(const half* __restrict__ g16, const uint8_t* __restrict__ Q8,
                   const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
                   const half* __restrict__ bias, int biasStride, __nv_bfloat16* __restrict__ out,
                   int n, int NK, int heads, size_t rows, int sw, size_t ors, size_t ops,
                   unsigned* __restrict__ pvOvf) {
#if FG2RL2_RR4_DEV && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  constexpr int BK8 = 64, LDB8 = 64, D = 32;
  constexpr int KT8 = BK8 * D, VT8 = D * BK8;
  constexpr size_t F8_STAGE = (size_t)RR4 * (KT8 + VT8) + (size_t)BQ * LDB8 * 2;
  static_assert(F8_STAGE == 32768u && 2 * F8_STAGE == 65536u, "f8l128 stage bytes");
  auto asH2_8 = [](uint32_t u) { __half2 h; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u)); return h; };
  auto asU32_8 = [](__half2 h) { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h)); return u; };
  auto cp16_8 = [](uint32_t dst, const void* src, bool ok) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory"); };
  auto cp16A_8 = [](uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory"); };
  auto ldsm4u = [](uint32_t* r, uint32_t a) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory"); };
  auto mma8h = [](uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) { asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); };
  auto mma8f = [](float* c, const uint32_t* a, uint32_t b0, uint32_t b1) { asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); };
  auto mma8f_lsum = [](float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) { float d1, d3; asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};" : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); asm volatile("" :: "f"(d1), "f"(d3)); };
  auto e4m3x2 = [](uint32_t h) { unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return (uint32_t)d; };
  auto e4m3x4 = [](uint32_t lo, uint32_t hi) { uint32_t r; asm("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n mov.b32 %0, {a, b};\n}" : "=r"(r) : "r"(lo), "r"(hi)); return r; };
  auto kOff = [](int r, int c) { return r * D + ((c ^ ((r >> 2) & 1)) << 4); };
  auto vOff = [](int r, int c) { return r * BK8 + ((c ^ ((r >> 1) & 3)) << 4); };
  auto bSwz64 = [](int r, int c8) { return r * LDB8 + ((c8 ^ (r & 7)) * 8); };
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid >> 7, tr = tid & 127;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out) {
    const size_t perHead = (rows + RR4 - 1) / RR4;
    unsigned b = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
    unsigned qt = blockIdx.x;
    if (sw > 0) {
      const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
      const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
      const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
      b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
    }
    hOut = (int)(b / (unsigned)perHead);
    rlOut = (size_t)(b % (unsigned)perHead) * RR4 + rg;
    liveOut = rlOut < rows;
    if (!liveOut) rlOut = rows - 1;
    q0Out = (int)qt * BQ;
  };
  size_t kOffG, vOffG, bOffG;
  uint32_t qa[MT][4];
  uint32_t flags = 0u;
  {
    int h, q0; size_t rl; bool live;
    decodeBlock(h, rl, live, q0);
    const int W = heads * D;
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hBc = (tid & 7) * 8;
    kOffG = (rl * (size_t)n + (size_t)hKr) * (size_t)W + (size_t)(h * D + hKc * 16);
    vOffG = ((rl * heads + h) * (size_t)D + (size_t)hVr) * (size_t)NK + (size_t)(hVc * 16);
    bOffG = ((size_t)h * (size_t)n + (size_t)(q0 + hQi)) * (size_t)biasStride + (size_t)hBc;
    const int bLive = n - (q0 + hQi);
    flags = (uint32_t)(0 < bLive) | ((uint32_t)(64 < bLive) << 1) | ((uint32_t)((q0 + warp * 32) < n) << 2);
    const uint8_t* qb = Q8 + (rl * (size_t)n) * (size_t)W + (size_t)(h * D);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
      qa[mt][0] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * (size_t)W + 4 * tig) : 0u;
      qa[mt][1] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * (size_t)W + 4 * tig) : 0u;
      qa[mt][2] = i0 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i0 * (size_t)W + 16 + 4 * tig) : 0u;
      qa[mt][3] = i1 < n ? *reinterpret_cast<const uint32_t*>(qb + (size_t)i1 * (size_t)W + 16 + 4 * tig) : 0u;
    }
  }
  auto issueFull = [&](uint32_t soff) {
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hC8 = tid & 7;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + kOff(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + KT8 + vOff(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR4 * (KT8 + VT8) + (size_t)bSwz64(hQi, hC8) * 2);
    const size_t bStep64 = (size_t)64 * (size_t)biasStride;
    const bool ok0 = (flags & 1u) != 0u, ok1 = (flags & 2u) != 0u;
    cp16A_8(kDst, K8 + kOffG);
    cp16A_8(vDst, Vt8 + vOffG);
    cp16_8(bDst, ok0 ? (bias + bOffG) : bias, ok0);
    cp16_8(bDst + (uint32_t)(64 * LDB8 * 2), ok1 ? (bias + bOffG + bStep64) : bias, ok1);
    cpCommit();
    kOffG += (size_t)BK8 * (size_t)(heads * D);
    vOffG += (size_t)BK8;
    bOffG += BK8;
  };
  auto issueLast = [&](int j0, uint32_t soff) {
    const int hKr = tr >> 1, hKc = tr & 1, hVr = tr >> 2, hVc = tr & 3;
    const int hQi = tid >> 3, hC8 = tid & 7, hBc = hC8 * 8;
    const uint32_t kDst = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + kOff(hKr, hKc));
    const uint32_t vDst = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + KT8 + vOff(hVr, hVc));
    const uint32_t bDst = sb + soff + (uint32_t)((size_t)RR4 * (KT8 + VT8) + (size_t)bSwz64(hQi, hC8) * 2);
    const size_t bStep64 = (size_t)64 * (size_t)biasStride;
    const bool kOk = (j0 + hKr) < n, bOk = (j0 + hBc) < n;
    const bool ok0 = bOk && ((flags & 1u) != 0u), ok1 = bOk && ((flags & 2u) != 0u);
    cp16_8(kDst, kOk ? (K8 + kOffG) : K8, kOk);
    cp16A_8(vDst, Vt8 + vOffG);
    cp16_8(bDst, ok0 ? (bias + bOffG) : bias, ok0);
    cp16_8(bDst + (uint32_t)(64 * LDB8 * 2), ok1 ? (bias + bOffG + bStep64) : bias, ok1);
    cpCommit();
  };
  const int tiles = (n + BK8 - 1) / BK8;
  if (tiles > 1) issueFull(0u); else issueLast(0, 0u);
  float o[MT][4][4] = {}, lsum[MT][2] = {};
  uint32_t mxH[MT] = {0xFC00FC00u, 0xFC00FC00u};
  auto runTile = [&](int tile, uint32_t soff, uint32_t nxtSoff, auto isLastTag) {
    constexpr bool LAST = decltype(isLastTag)::value;
    cpWait<0>();
    __syncthreads();
    if constexpr (!LAST) {
      if (tile + 2 < tiles) issueFull(nxtSoff);
      else                  issueLast((tile + 1) * BK8, nxtSoff);
    }
    if ((flags & 4u) != 0u) {
      const int qm = lane >> 3, l7 = lane & 7;
      const int bRowL = l7 + ((lane >> 3) & 1) * 8, bCAdd = lane >> 4;
      const uint32_t bRowBase = sb + soff + (uint32_t)((size_t)RR4 * (KT8 + VT8) + (size_t)((warp * 32 + bRowL) * LDB8) * 2);
      const uint32_t kLdBase  = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + kOff((qm >> 1) * 8 + l7, qm & 1));
      uint32_t sh[MT][8][2];
      if constexpr (!LAST) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB8 * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            uint32_t r4[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t kb[4];
          ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt],     qa[mt], kb[0], kb[1]);
            mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      } else {
        const int liveK = n - tile * BK8;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * LDB8 * 2);
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            if (nt * 8 >= liveK) { sh[mt][nt][0] = sh[mt][nt][1] = sh[mt][nt + 1][0] = sh[mt][nt + 1][1] = 0xFC00FC00u; continue; }
            uint32_t r4[4];
            ldsm4u(r4, rOff + (uint32_t)((((nt + bCAdd) ^ l7) * 8) * 2));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveK) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          if (nt * 8 >= liveK) continue;
          uint32_t kb[4];
          ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]);
            if ((nt + 1) * 8 < liveK) mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2_8(sh[mt][0][0]), x1 = asH2_8(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, asH2_8(sh[mt][nt][0])); x1 = __hmax2(x1, asH2_8(sh[mt][nt][1])); }
        uint32_t bm = asU32_8(__hmax2(asH2_8(__byte_perm(asU32_8(x0), asU32_8(x1), 0x5410u)),
                                      asH2_8(__byte_perm(asU32_8(x0), asU32_8(x1), 0x7632u))));
        const bool over = (tile == 0) || (asU32_8(__hgt2(asH2_8(bm), asH2_8(mxH[mt]))) != 0u);
        if (__any_sync(~0u, over)) {
          bm = asU32_8(__hmax2(asH2_8(bm), asH2_8(__shfl_xor_sync(~0u, bm, 1))));
          bm = asU32_8(__hmax2(asH2_8(bm), asH2_8(__shfl_xor_sync(~0u, bm, 2))));
          const uint32_t nm = asU32_8(__hmax2(asH2_8(mxH[mt]), asH2_8(bm)));
          const float2 mf = __half22float2(asH2_8(mxH[mt])), nf = __half22float2(asH2_8(nm));
          const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
          mxH[mt] = nm;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          lsum[mt][0] *= c0; lsum[mt][1] *= c1;
        }
      }
      const uint32_t vLdBase0 = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + KT8 + vOff((qm >> 1) * 8 + l7, qm & 1));
      const uint32_t vLdBase1 = sb + soff + (uint32_t)((size_t)rg * (KT8 + VT8) + KT8 + vOff((qm >> 1) * 8 + l7, 2 + (qm & 1)));
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if constexpr (LAST) { if (t * 32 >= (n - tile * BK8)) continue; }
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t hnPair = asU32_8(__hsub2(asH2_8(mxH[mt]), asH2_8(0x48004800u)));
          const __half2 hn0 = asH2_8(__byte_perm(hnPair, hnPair, 0x1010u));
          const __half2 hn1 = asH2_8(__byte_perm(hnPair, hnPair, 0x3232u));
          if constexpr (!LAST) {
            auto ex = [&](int nt, int hr) -> uint32_t { return ex2h2(asU32_8(__hsub2(asH2_8(sh[mt][nt][hr]), hr ? hn1 : hn0))); };
            pa[mt][0] = e4m3x4(ex(4 * t, 0),     ex(4 * t + 1, 0));
            pa[mt][1] = e4m3x4(ex(4 * t, 1),     ex(4 * t + 1, 1));
            pa[mt][2] = e4m3x4(ex(4 * t + 2, 0), ex(4 * t + 3, 0));
            pa[mt][3] = e4m3x4(ex(4 * t + 2, 1), ex(4 * t + 3, 1));
          } else {
            const int liveK = n - tile * BK8;
            auto e = [&](int nt, int hr) -> uint32_t {
              if (nt * 8 >= liveK) return 0u;
              return e4m3x2(ex2h2(asU32_8(__hsub2(asH2_8(sh[mt][nt][hr]), hr ? hn1 : hn0))));
            };
            pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
            pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
            pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
            pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
          }
        }
        const uint32_t Vbase = (t == 0 ? vLdBase0 : vLdBase1);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          uint32_t v1[4];
          ldsm4u(v1, Vbase + (uint32_t)(et * 8 * BK8));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma8f(o[mt][et],     pa[mt], v1[0], v1[1]);
            mma8f(o[mt][et + 1], pa[mt], v1[2], v1[3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          mma8f_lsum(lsum[mt][0], lsum[mt][1], pa[mt], 0x38383838u, 0x38383838u);
      }
    }
  };
  constexpr uint32_t S0 = 0u, S1 = (uint32_t)F8_STAGE;
  for (int tile = 0; tile < tiles - 1; ++tile)
    runTile(tile, (tile & 1) ? S1 : S0, (tile & 1) ? S0 : S1, std::false_type{});
  runTile(tiles - 1, ((tiles - 1) & 1) ? S1 : S0, 0u, std::true_type{});
  __syncthreads();
  int h, q0; size_t rl; bool live;
  decodeBlock(h, rl, live, q0);
  if (((flags & 4u) == 0u) || !live) return;
  const int W = heads * D;
  constexpr int ES = D * 4 + 32, EW = 16 * ES;
  uint8_t* Es = smem + (size_t)(tid >> 5) * EW;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum[mt][0]), lu1 = __float_as_uint(lsum[mt][1]);
    if (i0 < n) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (i1 < n) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][1];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      *reinterpret_cast<float2*>(Es + g * ES + e * 4) = make_float2(o[mt][et][0] * inv0, o[mt][et][1] * inv0);
      *reinterpret_cast<float2*>(Es + (g + 8) * ES + e * 4) = make_float2(o[mt][et][2] * inv1, o[mt][et][3] * inv1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u / 4, e = (u % 4) * 8, i = q0 + warp * 32 + mt * 16 + r;
      if (i >= n) continue;
      const float4* v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
      const float4 v0 = v[0], v1 = v[1];
      const uint4 gt = *reinterpret_cast<const uint4*>(g16 + (rl * (size_t)n + (size_t)i) * (size_t)W + (size_t)(h * D + e));
      auto gated = [&](float x, float y, uint32_t f) -> uint32_t {
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
        __nv_bfloat162 z = __floats2bfloat162_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
        const uint32_t zu = *reinterpret_cast<uint32_t*>(&z);
        bad |= ((zu & 0x7F80u) == 0x7F80u) | ((zu & 0x7F800000u) == 0x7F800000u);
        return zu;
      };
      *reinterpret_cast<uint4*>(out + rl * ors + (size_t)i * ops + (size_t)(h * D + e)) =
        make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)g16; (void)Q8; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw; (void)ors; (void)ops; (void)pvOvf;
#endif
}

static bool prepF8RR4One(const void* fn, size_t maxSmem, bool& apiErr) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
    apiErr = true;
    (void)cudaGetLastError();
    return false;
  }
  if (a.binaryVersion != 120 || a.ptxVersion < 120 || a.numRegs <= 4 ||
      a.maxThreadsPerBlock < WARPS * RR4 * 32 || (size_t)a.sharedSizeBytes + 65536u > maxSmem) {
    return false;
  }
  {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) != cudaSuccess) {
      apiErr = true;
      (void)cudaGetLastError();
      return false;
    }
  }
  int blocks = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, WARPS * RR4 * 32, 65536) != cudaSuccess) {
    apiErr = true;
    (void)cudaGetLastError();
    return false;
  }
  return blocks >= 1;
}

bool readyF8RR4(cudaStream_t stream) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone)
      (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return false;
  static std::atomic<int8_t> state[64]{};
  const int8_t cached = state[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
    return false;
  int maxSmem = 0;
  if (cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maxSmem < 65536) {
    state[dev].store(-1, std::memory_order_release);
    return false;
  }
  bool apiErr = false;
  const bool ok = prepF8RR4One((const void*)flash8L128Bf16G16K, (size_t)maxSmem, apiErr);
  if (apiErr) return false;
  state[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
#else
  (void)stream;
  return false;
#endif
}

bool launchBf16F8RR4(const half* g16, const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8,
                     const half* bias, int biasStride, __nv_bfloat16* out, int n, int NK, int heads,
                     size_t rows, int sw, size_t outRowStride, size_t outPosStride,
                     unsigned* pvOvf, cudaStream_t stream) {
  if (!g16 || !Q8 || !K8 || !Vt8 || !bias || !out) return false;
  if (n <= 0 || n > INT_MAX - 63 || NK < ((n + 63) & ~63) || (NK & 63) != 0) return false;
  if (heads <= 0 || heads > 65535 || rows == 0) return false;
  if (biasStride < n || (biasStride & 7) != 0) return false;
  if ((outRowStride & 7u) != 0 || (outPosStride & 7u) != 0) return false;
  if ((((uintptr_t)g16 | (uintptr_t)Q8 | (uintptr_t)K8 | (uintptr_t)Vt8 |
        (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) return false;
  const int W = heads * 32;
  const size_t per = (size_t)(65535 / heads) * RR4;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR4 - 1) / RR4 * heads));
    const half* gAt = g16 + at * (size_t)n * (size_t)W;
    const uint8_t* qAt = Q8 + at * (size_t)n * (size_t)W;
    const uint8_t* kAt = K8 + at * (size_t)n * (size_t)W;
    const uint8_t* vAt = Vt8 + at * (size_t)W * (size_t)NK;
    __nv_bfloat16* oAt = out + at * outRowStride;
    flash8L128Bf16G16K<<<grid, 32 * WARPS * RR4, 65536, stream>>>(
        gAt, qAt, kAt, vAt, bias, biasStride, oAt, n, NK, heads, r, sw, outRowStride, outPosStride, pvOvf);
    if (cudaPeekAtLastError() != cudaSuccess) return false;
  }
  return true;
}
#endif
#endif

#if LF_SEER_SM89 && LF_SEER_SM89_WIDE && LF_FG2R_L2_SM89
template <class OT, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flashGrid2RL2Sm12SparseK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                         OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                         size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                         int sw, unsigned* __restrict__ pvOvf, const uint64_t* __restrict__ itemMask, int T64, size_t rg4Off) {
#if FG2RL2_ST3_DEV && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  constexpr int D = 32, LDK = 32, NTR = WARPS * 32;
  constexpr float SPEC_RISE = LF_SPEC_RISE16;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x;
  const int rg = tid / NTR, tr = tid % NTR;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto decodeBlock = [&](int& hOut, size_t& rlOut, bool& liveOut, int& q0Out, size_t& rg4Out) {
    const size_t perHead = (rowsTotal + RR - 1) / RR;
    size_t b, qt;
    if (sw > 0) {
      const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, perHeadBlocks = perHead * nq;
      const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
      const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
      b = (L / perHeadBlocks) * perHead + group * sw + within % gsz; qt = within / gsz;
    } else if (sw < 0) {
      b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads; qt = blockIdx.x;
    } else { b = blockIdx.y; qt = blockIdx.x; }
    hOut = (int)(b / perHead);
    const size_t locPair = b % perHead;
    rg4Out = rg4Off + (locPair >> 1);
    rlOut = locPair * RR + rg;
    liveOut = rlOut < rowsTotal;
    if (!liveOut) rlOut = rowsTotal - 1;
    q0Out = (int)qt * BQ;
  };

  size_t kvBaseOff, bBaseOff0, rg4Blk;
  uint32_t kDst0, bDst0;
  bool bOk0, bOk1, warpLive;
  int hBlk, q0Blk;
  uint32_t qa[MT][2][4];
  {
    int h, q0; size_t rl, rg4v; bool live;
    decodeBlock(h, rl, live, q0, rg4v);
    hBlk = h; q0Blk = q0; rg4Blk = rg4v;
    const int Wd = heads * D;
    const size_t baseOff = rl * rowStride + (size_t)(h * D);
    const int jj = tr >> 2, kc = (tr & 3) * 8;
    kvBaseOff = baseOff + (size_t)jj * posStride + (size_t)(Wd + kc);
    kDst0 = sb + (uint32_t)(rg * 2 * BK * LDK * 2 + fa2Kv32(jj, kc) * 2);
    const int qi0 = tid >> 2, c8 = tid & 3;
    bDst0 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + (qi0 * LDB + bSwz(qi0, c8)) * 2);
    const int bLiveRows = n - (q0 + qi0);
    bOk0 = 0 < bLiveRows;
    bOk1 = 64 < bLiveRows;
    bBaseOff0 = ((size_t)h * (size_t)n + (size_t)(q0 + qi0)) * (size_t)biasStride + (size_t)(c8 * 8);

    warpLive = (q0 + warp * 16 * MT) < n;
    const half* base = qkvg + baseOff;
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const half2 v = *reinterpret_cast<const half2*>(base + (size_t)i * posStride + e);
      float2 f = __half22float2(v);
      if (qBias) { f.x += qBias[h * D + e]; f.y += qBias[h * D + e + 1]; }
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < D / 16; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e); qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  const int Wd = heads * D;
  const size_t kvStep = (size_t)BK * posStride;
  const size_t bRowStep64 = (size_t)64 * (size_t)biasStride;

  auto issueTile = [&](int t32, uint32_t soff) {
    const int j0 = t32 * BK;
    const size_t kvOff = kvBaseOff + (size_t)t32 * kvStep;
    const size_t bOff0 = bBaseOff0 + (size_t)t32 * BK;
    if (j0 + BK <= n) {
      const half* kp = qkvg + kvOff;
      cpAsync16A(kDst0 + soff, kp);
      cpAsync16A(kDst0 + soff + (uint32_t)(BK * LDK * 2), kp + Wd);
      cpAsync16(bDst0 + soff, bOk0 ? (bias + bOff0) : bias, bOk0);
      cpAsync16(bDst0 + soff + (uint32_t)(64 * LDB * 2), bOk1 ? (bias + bOff0 + bRowStep64) : bias, bOk1);
    } else {
      const bool kOk = (j0 + (tr >> 2)) < n;
      cpAsync16(kDst0 + soff, kOk ? (qkvg + kvOff) : qkvg, kOk);
      cpAsync16(kDst0 + soff + (uint32_t)(BK * LDK * 2), kOk ? (qkvg + kvOff + Wd) : qkvg, kOk);
      const bool jOk = (j0 + (tid & 3) * 8) < n;
      const bool ok0 = bOk0 && jOk, ok1 = bOk1 && jOk;
      cpAsync16(bDst0 + soff, ok0 ? (bias + bOff0) : bias, ok0);
      cpAsync16(bDst0 + soff + (uint32_t)(64 * LDB * 2), ok1 ? (bias + bOff0 + bRowStep64) : bias, ok1);
    }
    cpCommit();
  };

  const int qt0 = q0Blk >> 6;
  uint64_t m64 = itemMask[(rg4Blk * (size_t)heads + (size_t)hBlk) * (size_t)T64 + (size_t)qt0];
  if (qt0 + 1 < T64 && q0Blk + 64 < n)
    m64 |= itemMask[(rg4Blk * (size_t)heads + (size_t)hBlk) * (size_t)T64 + (size_t)(qt0 + 1)];
  if (m64 == 0ull) m64 = (T64 >= 64) ? ~0ull : ((1ull << T64) - 1ull);

  struct Tile32Iter {
    uint64_t rem;
    int cur64, half, n, tiles32;
    __device__ __forceinline__ int next() {
      if (half == 0) {
        half = 1;
        const int tOdd = cur64 * 2 + 1;
        if (tOdd < tiles32) return tOdd;
      }
      if (rem == 0ull) return -1;
      cur64 = __ffsll(rem) - 1;
      rem &= rem - 1ull;
      half = 0;
      return cur64 * 2;
    }
  } it{m64, 0, 1, n, (n + BK - 1) / BK};

  constexpr uint32_t S0 = 0u, S1 = (uint32_t)STAGE;
  int tCur = it.next();
  int tNxt = it.next();
  issueTile(tCur, S0);
  if (tNxt >= 0) issueTile(tNxt, S1);

  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum[MT][4] = {};
  __half2 hn[MT][2], mxThr[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bCAdd = lane >> 4;
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int vCol0 = (lane >> 4) * 8;
  const uint32_t kLdBase  = sb + (uint32_t)(rg * 2 * BK * LDK * 2 + fa2Kv32(lane & 7, (lane >> 3) * 8) * 2);
  const uint32_t vLdBase0 = sb + (uint32_t)((rg * 2 + 1) * BK * LDK * 2 + fa2Kv32(vRowL, vCol0) * 2);
  const uint32_t vLdBase2 = sb + (uint32_t)((rg * 2 + 1) * BK * LDK * 2 + fa2Kv32(vRowL, 16 + vCol0) * 2);
  const uint32_t bLdBase0 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + ((warp * 16 * MT + bRowL) * LDB + bSwz(bRowL, bCAdd)) * 2);
  const uint32_t bLdBase2 = sb + (uint32_t)(RR * 2 * BK * LDK * 2 + ((warp * 16 * MT + bRowL) * LDB + bSwz(bRowL, 2 + bCAdd)) * 2);

  int st = 0;
  bool first = true;
  while (tCur >= 0) {
    const int tPref = (tNxt >= 0) ? it.next() : -1;
    const uint32_t soff = (uint32_t)st * (uint32_t)STAGE;
    const int nxtSt = (st == 0) ? 2 : (st - 1);
    const uint32_t nxtSoff = (uint32_t)nxtSt * (uint32_t)STAGE;
    const bool partialK = ((tCur + 1) * BK > n);
    if (tNxt >= 0) cpWait<1>(); else cpWait<0>();
    __syncthreads();
    if (warpLive) {
      const int liveKeys = partialK ? (n - tCur * BK) : BK;
      uint32_t sh[MT][BK / 8][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t mOff = (uint32_t)(mt * 16 * LDB * 2);
        uint32_t r4[4];
        ldsm4(r4, bLdBase0 + soff + mOff);
        sh[mt][0][0] = r4[0]; sh[mt][0][1] = r4[1]; sh[mt][1][0] = r4[2]; sh[mt][1][1] = r4[3];
        if (!partialK) {
          ldsm4(r4, bLdBase2 + soff + mOff);
          sh[mt][2][0] = r4[0]; sh[mt][2][1] = r4[1]; sh[mt][3][0] = r4[2]; sh[mt][3][1] = r4[3];
        } else {
          if (16 < liveKeys) {
            ldsm4(r4, bLdBase2 + soff + mOff);
            sh[mt][2][0] = r4[0]; sh[mt][2][1] = r4[1]; sh[mt][3][0] = r4[2]; sh[mt][3][1] = r4[3];
          } else {
            sh[mt][2][0] = sh[mt][2][1] = sh[mt][3][0] = sh[mt][3][1] = 0xFC00FC00u;
          }
#pragma unroll
          for (int nt = 0; nt < BK / 8; ++nt) {
            const int jg = nt * 8 + tig * 2;
            if (jg >= liveKeys) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
            if (jg + 1 >= liveKeys) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], kLdBase + soff);
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        if (partialK && nt * 8 >= liveKeys) continue;
        const int cur = nt & 1;
        if (nt + 1 < BK / 8 && (!partialK || (nt + 1) * 8 < liveKeys))
          ldsm4(kb[cur ^ 1], kLdBase + soff + (uint32_t)((nt + 1) * 8 * 32 * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }
      __half2 x0_[MT], x1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) {
          if (!partialK || nt * 8 < liveKeys) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        }
        x0_[mt] = x0; x1_[mt] = x1;
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], vLdBase0 + soff);
      if (first) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = fmaxf(__low2float(x0_[mt]), __high2float(x0_[mt]));
          float t1 = fmaxf(__low2float(x1_[mt]), __high2float(x1_[mt]));
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          const float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
          mx[mt][0] = n0; mx[mt][1] = n1;
          hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          mxThr[mt][0] = f2h2_rd(n0 + SPEC_RISE); mxThr[mt][1] = f2h2_rd(n1 + SPEC_RISE);
        }
      } else {
        uint32_t anyMask = 0;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          anyMask |= asU32(__hgt2(x0_[mt], mxThr[mt][0]));
          anyMask |= asU32(__hgt2(x1_[mt], mxThr[mt][1]));
        }
        if (__any_sync(~0u, anyMask != 0u)) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            float t0 = fmaxf(__low2float(x0_[mt]), __high2float(x0_[mt]));
            float t1 = fmaxf(__low2float(x1_[mt]), __high2float(x1_[mt]));
            t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
            t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1)); }
            lsum[mt][0] *= c0; lsum[mt][2] *= c1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
            mxThr[mt][0] = f2h2_rd(n0 + SPEC_RISE); mxThr[mt][1] = f2h2_rd(n1 + SPEC_RISE);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
        if (partialK && t * 16 >= liveKeys) continue;
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int cur = (t * 2 + (et >> 1)) & 1;
          if (et + 2 < 4) ldsm4t(vb[cur ^ 1], vLdBase2 + soff + (uint32_t)(t * 16 * 32 * 2));
          else if (t + 1 < BK / 16 && (!partialK || (t + 1) * 16 < liveKeys))
            ldsm4t(vb[cur ^ 1], vLdBase0 + soff + (uint32_t)((t + 1) * 16 * 32 * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816_lsum4(lsum[mt], pa[mt], ONES_H2, ONES_H2);
      }
    }
    if (tPref >= 0) issueTile(tPref, nxtSoff);
    tCur = tNxt;
    tNxt = tPref;
    st = (st == 2) ? 0 : (st + 1);
    first = false;
  }

  __syncthreads();
  int h, q0; size_t rl, rg4v; bool live;
  decodeBlock(h, rl, live, q0, rg4v);
  if (!warpLive || !live) return;
  uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * 64);
  auto cv = [](float x, float y) {
    if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
    else return __floats2bfloat162_rn(x, y);
  };
  using OT2 = decltype(cv(0.f, 0.f));
  constexpr uint32_t EXP_LO = std::is_same_v<OT, half> ? 0x7C00u : 0x7F80u;
  constexpr uint32_t EXP_HI = EXP_LO << 16;
  uint32_t bad = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    const uint32_t lu0 = __float_as_uint(lsum[mt][0]), lu1 = __float_as_uint(lsum[mt][2]);
    if (i0 < n) bad |= ((lu0 - 0x00800000u) >= 0x7F000000u);
    if (i1 < n) bad |= ((lu1 - 0x00800000u) >= 0x7F000000u);
    const float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      OT2 z0, z1;
      if constexpr (NOGATE) {
        z0 = cv(f0.x * inv0, f0.y * inv0);
        z1 = cv(f1.x * inv1, f1.y * inv1);
      } else {
        const half* base = qkvg + rl * rowStride + h * D;
        const int e = et * 8 + tig * 2;
        const half2 ga = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
        const half2 gb = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
        const float2 a = __half22float2(ga), b2 = __half22float2(gb);
        z0 = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
        z1 = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
      }
      const uint32_t zu0 = asU32(z0), zu1 = asU32(z1);
      if (i0 < n) bad |= ((zu0 & EXP_LO) == EXP_LO) | ((zu0 & EXP_HI) == EXP_HI);
      if (i1 < n) bad |= ((zu1 & EXP_LO) == EXP_LO) | ((zu1 & EXP_HI) == EXP_HI);
      *reinterpret_cast<OT2*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = z0;
      *reinterpret_cast<OT2*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = z1;
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 16 * 4; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + warp * 16 * MT + mt * 16 + r;
      if (i >= n) continue;
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c * 8) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
    }
    __syncwarp();
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
  (void)pvOvf; (void)itemMask; (void)T64; (void)rg4Off;
#endif
}

bool readySparse(int cc) {
  if constexpr (!ST3_SM89) return false;
  if (cc != 89 || !LF_FG2R_L2_SM89) return false;
  cudaFuncAttributes a{}, b{}, c{};
  const auto okSp = [](const cudaFuncAttributes& x) {
    return x.ptxVersion >= 89 && x.binaryVersion == 89 && x.numRegs > 4 && x.maxThreadsPerBlock >= 256 && x.sharedSizeBytes <= SMEM;
  };
  if (cudaFuncGetAttributes(&a, flashGrid2RL2Sm12SparseK<half, false>) != cudaSuccess || !okSp(a) ||
      cudaFuncGetAttributes(&b, flashGrid2RL2Sm12SparseK<half, true>) != cudaSuccess || !okSp(b) ||
      cudaFuncGetAttributes(&c, flashGrid2RL2Sm12SparseK<__nv_bfloat16, false>) != cudaSuccess || !okSp(c)) {
    (void)cudaGetLastError();
    return false;
  }
  const size_t sm = launchSmemFor(cc);
  if (cudaFuncSetAttribute(flashGrid2RL2Sm12SparseK<half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess ||
      cudaFuncSetAttribute(flashGrid2RL2Sm12SparseK<half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess ||
      cudaFuncSetAttribute(flashGrid2RL2Sm12SparseK<__nv_bfloat16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

template <class OT, bool NOGATE>
static void launchImplSparse(const half* qkvg, const half* bias, int biasStride, OT* out,
                             int n, int heads, float scale, const float* qBias, size_t rows,
                             size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                             int sw, unsigned* pvOvf, const uint64_t* itemMask, int T64, cudaStream_t stream) {
  const size_t sm = launchSmemNow();
  const size_t per = ((size_t)(65535 / heads) * RR) & ~(size_t)3;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR - 1) / RR * heads));
    flashGrid2RL2Sm12SparseK<OT, NOGATE><<<grid, 32 * WARPS * RR, sm, stream>>>(
        qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
        rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, itemMask, T64, at >> 2);
  }
}

void launchHalfSparse(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                      int n, int heads, float scale, const float* qBias, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, unsigned* pvOvf, const uint64_t* itemMask, int T64, cudaStream_t stream) {
  if (nogate)
    launchImplSparse<half, true>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, itemMask, T64, stream);
  else
    launchImplSparse<half, false>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, itemMask, T64, stream);
}

void launchBf16Sparse(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                      int n, int heads, float scale, const float* qBias, size_t rows,
                      size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                      int sw, unsigned* pvOvf, const uint64_t* itemMask, int T64, cudaStream_t stream) {
  launchImplSparse<__nv_bfloat16, false>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows, rowStride, posStride, outRowStride, outPosStride, sw, pvOvf, itemMask, T64, stream);
}
#endif
}  // namespace fg2rl2
#endif
