// tok120.cuh - sm_120+ (Blackwell) FP16-MMA (m16n8k16) diffusion token attention (D=48, BQ=64, BK=32)
//   - 4 warps (128 threads), 2-stage cp.async (24 KB SMEM -> 4 CTAs/SM = 16 warps/SM!).
//   - 100% FP16 Tensor Core MMA (exact accuracy, matching flashGridHalf / tok90) with hardware
//     ldmatrix.x4.trans for V (zero transpose overhead, zero bank conflicts via LDK=56, LDB=40)
//     and 1-cycle SFU ex2.approx.f32.
//   - Diagonal-first tile traversal + optional per-16-key-subtile online (m + log2(l) - T) P*V skip.
//     Score-only skipping can discard high-V contributions; enable only after accuracy validation.
//   - Templated <bool E8>: writes e4m3 output at scale e8=2.0f directly for AF3_OUT8 (fp8GemmTN).
//   - Opt-out via AF3_TOK120=0; threshold via AF3_TOK120_SKIP (default 0.0, skip disabled).
#pragma once
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace tok120 {

#define TK120_DEVI __device__ __forceinline__

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
TK120_DEVI uint32_t t_su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TK120_DEVI void t_cpAsync16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(t_su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
TK120_DEVI void t_cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> TK120_DEVI void t_cpWait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
TK120_DEVI void t_ldsm4(uint32_t* d, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(t_su(p)));
}
TK120_DEVI void t_ldsm4t(uint32_t* d, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(t_su(p)));
}
TK120_DEVI uint32_t t_e4m3x2(uint32_t h) {
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h));
  return (uint32_t)d;
}
TK120_DEVI float t_ex2f(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
TK120_DEVI void t_mma16f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

template <bool E8>
__global__ void __launch_bounds__(128, 4) tok120F16K(
    const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
    void* __restrict__ outPtr, int n, int heads, int rows,
    float scale, const float* __restrict__ qBias, float e8Scale, float skipThresh) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr int D = 48;
  constexpr int BQ = 64;
  constexpr int BK = 32;
  constexpr int LDK = 56;       // 48 + 8 -> zero bank conflicts for ldmatrix.x4 / .trans
  constexpr int LDB = BK + 8;   // 40     -> zero bank conflicts for ldmatrix.x4
  constexpr int WARPS = 4;
  constexpr int NT = WARPS * 32;  // 128

  constexpr int KV_ELEMS = BK * LDK;       // 1792
  constexpr int B_ELEMS  = BQ * LDB;       // 2560
  constexpr int STAGE_ELEMS = 2 * KV_ELEMS + B_ELEMS;  // 6144 halves = 12288 B (2 stages = 24 KB -> 4 CTAs/SM!)

  extern __shared__ __align__(16) half smem[];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;

  const int q_blk = blockIdx.x;
  const int bh = blockIdx.y;
  const int h = bh / rows;
  const int rl = bh % rows;
  const int q0 = q_blk * BQ;
  if (q0 >= n) return;

  const int W = heads * D;
  const int W4 = 4 * W;
  const half* base = qkvg + (size_t)rl * n * W4 + h * D;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto Kst = [&](int st) { return smem + st * STAGE_ELEMS; };
  auto Vst = [&](int st) { return smem + st * STAGE_ELEMS + KV_ELEMS; };
  auto Bst = [&](int st) { return smem + st * STAGE_ELEMS + 2 * KV_ELEMS; };

  // Stage loader: cp.async 16B for K [32,48], V [32,48], B [64,32]
  auto loadStage = [&](int j0, int st) {
    half* Ks = Kst(st);
    half* Vs = Vst(st);
    half* Bs = Bst(st);
    // K and V: 32 * 6 = 192 chunks of 8 halves (16B)
    #pragma unroll
    for (int u = tid; u < 192; u += NT) {
      int kr = u / 6, c8 = u % 6;
      int key = j0 + kr;
      bool ok = (key < n);
      const half* rowp = base + (size_t)(ok ? key : 0) * W4;
      t_cpAsync16(Ks + kr * LDK + c8 * 8, rowp + W + c8 * 8, ok);
      t_cpAsync16(Vs + kr * LDK + c8 * 8, rowp + 2 * W + c8 * 8, ok);
    }
    // B: 64 * 4 = 256 chunks of 8 halves (16B)
    #pragma unroll
    for (int u = tid; u < 256; u += NT) {
      int qi = u >> 2, c8 = u & 3, i = q0 + qi;
      bool ok = (i < n) && (j0 + c8 * 8 < n);
      t_cpAsync16(Bs + qi * LDB + c8 * 8, ok ? (biasHead + (size_t)i * biasStride + j0 + c8 * 8) : biasHead, ok);
    }
    t_cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  const int start_tile = (q0 / BK < tiles) ? (q0 / BK) : 0;
  auto tileIdx = [&](int step) {
    int t = start_tile + step;
    return t < tiles ? t : t - tiles;
  };

  loadStage(tileIdx(0) * BK, 0);

  // Load Q [16, 48] FP16 into registers while tile 0 is in flight
  constexpr float LOG2E = 1.4426950408889634f;
  const float qs = scale * LOG2E;
  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * W4 + e));
    if (qBias) {
      a.x += qBias[h * D + e + 0];
      a.y += qBias[h * D + e + 1];
    }
    half2 h2 = __floats2half2_rn(a.x * qs, a.y * qs);
    return *reinterpret_cast<uint32_t*>(&h2);
  };
  const int i0 = q0 + warp * 16 + g, i1 = i0 + 8;
  uint32_t qa[3][4];
  #pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    int e = ks * 16 + tig * 2;
    qa[ks][0] = q2(i0, e);     qa[ks][1] = q2(i1, e);
    qa[ks][2] = q2(i0, e + 8); qa[ks][3] = q2(i1, e + 8);
  }

  float o[D / 8][4] = {};
  float l0 = 0.0f, l1 = 0.0f;
  float m0 = -INFINITY, m1 = -INFINITY;

  const int b_row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int b_c   = (lane >> 4) * 8;
  const int k_sub = (lane & 7);
  const int k_hi  = (lane >> 4);
  const int k_c8  = ((lane >> 3) & 1) * 8;
  const int k_c32 = (lane >> 3) * 8;
  const int v_kr  = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int v_hi  = (lane >> 4) * 8;

  for (int step = 0; step < tiles; ++step) {
    t_cpWait<0>();
    __syncthreads();
    const int st = step & 1;
    if (step + 1 < tiles) {
      loadStage(tileIdx(step + 1) * BK, st ^ 1);
    }

    const int cur_tile = tileIdx(step);
    const int j0 = cur_tile * BK;
    const half* Ks = Kst(st);
    const half* Vs = Vst(st);
    const half* Bs = Bst(st);

    // 1. S = B + Q * K^T (4 x n8 tiles = 32 keys)
    float sv[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; nt += 2) {
      uint32_t r4[4], kb0[4], kb1[4], kb2[4];
      t_ldsm4(r4, Bs + b_row * LDB + nt * 8 + b_c);
      t_ldsm4(kb0, Ks + (nt * 8 + k_sub) * LDK + k_c32);
      t_ldsm4(kb1, Ks + ((nt + 1) * 8 + k_sub) * LDK + k_c32);
      t_ldsm4(kb2, Ks + ((nt + k_hi) * 8 + k_sub) * LDK + 32 + k_c8);
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        float2 u = __half22float2(*reinterpret_cast<const half2*>(&r4[2 * p]));
        float2 v = __half22float2(*reinterpret_cast<const half2*>(&r4[2 * p + 1]));
        if (j0 + BK > n) {
          int jg = j0 + (nt + p) * 8 + tig * 2;
          if (jg >= n) { u.x = -INFINITY; v.x = -INFINITY; }
          if (jg + 1 >= n) { u.y = -INFINITY; v.y = -INFINITY; }
        }
        sv[nt + p][0] = u.x; sv[nt + p][1] = u.y;
        sv[nt + p][2] = v.x; sv[nt + p][3] = v.y;
      }
      t_mma16f(sv[nt],     qa[0], kb0[0], kb0[1]);
      t_mma16f(sv[nt],     qa[1], kb0[2], kb0[3]);
      t_mma16f(sv[nt + 1], qa[0], kb1[0], kb1[1]);
      t_mma16f(sv[nt + 1], qa[1], kb1[2], kb1[3]);
      t_mma16f(sv[nt],     qa[2], kb2[0], kb2[1]);
      t_mma16f(sv[nt + 1], qa[2], kb2[2], kb2[3]);
    }

    // 2. Per-16-key sub-tile maxima (tk = 0, 1) + full tile max
    float sm0[2], sm1[2];
    #pragma unroll
    for (int tk = 0; tk < 2; ++tk) {
      float a0 = fmaxf(fmaxf(sv[2 * tk][0], sv[2 * tk][1]), fmaxf(sv[2 * tk + 1][0], sv[2 * tk + 1][1]));
      float a1 = fmaxf(fmaxf(sv[2 * tk][2], sv[2 * tk][3]), fmaxf(sv[2 * tk + 1][2], sv[2 * tk + 1][3]));
      a0 = fmaxf(a0, __shfl_xor_sync(~0u, a0, 1)); a0 = fmaxf(a0, __shfl_xor_sync(~0u, a0, 2));
      a1 = fmaxf(a1, __shfl_xor_sync(~0u, a1, 1)); a1 = fmaxf(a1, __shfl_xor_sync(~0u, a1, 2));
      sm0[tk] = a0; sm1[tk] = a1;
    }
    float t0 = fmaxf(sm0[0], sm0[1]);
    float t1 = fmaxf(sm1[0], sm1[1]);

    float th0 = -INFINITY, th1 = -INFINITY;
    bool skip_all = false;
    if (step > 0 && skipThresh > 0.0f) {
      th0 = m0 + __log2f(fmaxf(l0, 1e-12f)) - skipThresh;
      th1 = m1 + __log2f(fmaxf(l1, 1e-12f)) - skipThresh;
      skip_all = !__any_sync(~0u, (t0 >= th0) || (t1 >= th1));
    }

    if (!skip_all) {
      float n0 = fmaxf(m0, t0);
      float n1 = fmaxf(m1, t1);
      if (step > 0 && __any_sync(~0u, (n0 > m0) || (n1 > m1))) {
        float c0 = t_ex2f(m0 - n0), c1 = t_ex2f(m1 - n1);
        #pragma unroll
        for (int et = 0; et < D / 8; ++et) {
          o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1;
        }
        l0 *= c0; l1 *= c1;
      }
      m0 = n0; m1 = n1;

      // 3. Softmax ex2.approx.f32 + O += P * V with per-16-key sub-tile skipping!
      float sl0 = 0.0f, sl1 = 0.0f;
      #pragma unroll
      for (int tk = 0; tk < 2; ++tk) {
        if (step > 0 && skipThresh > 0.0f && !__any_sync(~0u, (sm0[tk] >= th0) || (sm1[tk] >= th1))) {
          continue;
        }
        uint32_t pa[4];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          int nt = 2 * tk + p;
          float e0 = t_ex2f(sv[nt][0] - m0), e1 = t_ex2f(sv[nt][1] - m0);
          float e2 = t_ex2f(sv[nt][2] - m1), e3 = t_ex2f(sv[nt][3] - m1);
          sl0 += e0 + e1;
          sl1 += e2 + e3;
          half2 h0 = __floats2half2_rn(e0, e1);
          half2 h1 = __floats2half2_rn(e2, e3);
          pa[2 * p + 0] = *reinterpret_cast<uint32_t*>(&h0);
          pa[2 * p + 1] = *reinterpret_cast<uint32_t*>(&h1);
        }
        #pragma unroll
        for (int et = 0; et < D / 8; et += 2) {
          uint32_t vb[4];
          t_ldsm4t(vb, Vs + (tk * 16 + v_kr) * LDK + et * 8 + v_hi);
          t_mma16f(o[et],     pa, vb[0], vb[1]);
          t_mma16f(o[et + 1], pa, vb[2], vb[3]);
        }
      }
      sl0 += __shfl_xor_sync(~0u, sl0, 1); sl0 += __shfl_xor_sync(~0u, sl0, 2);
      sl1 += __shfl_xor_sync(~0u, sl1, 1); sl1 += __shfl_xor_sync(~0u, sl1, 2);
      l0 += sl0; l1 += sl1;
    }
  }

  // 4. Epilogue: out = O / l * sigmoid(gate) [in FP16 or e4m3 at e8Scale]
  float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if constexpr (E8) { inv0 *= e8Scale; inv1 *= e8Scale; }

  #pragma unroll
  for (int et = 0; et < D / 8; ++et) {
    int e = et * 8 + tig * 2;
    if (i0 < n) {
      float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i0 * W4 + 3 * W + e));
      float v0 = o[et][0] * inv0 / (1.0f + __expf(-a.x));
      float v1 = o[et][1] * inv0 / (1.0f + __expf(-a.y));
      if constexpr (E8) {
        half2 h2 = __floats2half2_rn(v0, v1);
        uint16_t q2 = (uint16_t)t_e4m3x2(*reinterpret_cast<uint32_t*>(&h2));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(outPtr) + ((size_t)rl * n + i0) * W + h * D + e) = q2;
      } else {
        *reinterpret_cast<half2*>(reinterpret_cast<half*>(outPtr) + ((size_t)rl * n + i0) * W + h * D + e) = __floats2half2_rn(v0, v1);
      }
    }
    if (i1 < n) {
      float2 a = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i1 * W4 + 3 * W + e));
      float v0 = o[et][2] * inv1 / (1.0f + __expf(-a.x));
      float v1 = o[et][3] * inv1 / (1.0f + __expf(-a.y));
      if constexpr (E8) {
        half2 h2 = __floats2half2_rn(v0, v1);
        uint16_t q2 = (uint16_t)t_e4m3x2(*reinterpret_cast<uint32_t*>(&h2));
        *reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(outPtr) + ((size_t)rl * n + i1) * W + h * D + e) = q2;
      } else {
        *reinterpret_cast<half2*>(reinterpret_cast<half*>(outPtr) + ((size_t)rl * n + i1) * W + h * D + e) = __floats2half2_rn(v0, v1);
      }
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)outPtr; (void)n; (void)heads; (void)rows; (void)scale; (void)qBias; (void)e8Scale; (void)skipThresh;
  __trap();
#endif
}

inline bool use(int n, int rows) {
  if (n < 64 || rows <= 0) return false;
  static const bool ok = [] {
    if (const char* e = getenv("AF3_TOK120")) return atoi(e) != 0;
    return true;
  }();
  return ok;
}

template <bool E8>
inline void run(const half* qkvg, const half* bias, int biasStride, void* outPtr,
                int n, int heads, int rows, float scale, const float* qBias, float e8Scale = 2.0f) {
  constexpr int SMEM = 2 * (2 * 32 * 56 + 64 * 40) * 2;  // 24576 B (24 KB -> 4 CTAs/SM!)
  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttr(tok120F16K<false>, SMEM);
    smemAttr(tok120F16K<true>,  SMEM);
    attr = true;
  }
  static const float skipThresh = [] {
    if (const char* e = getenv("AF3_TOK120_SKIP")) return (float)atof(e);
    return 0.0f;
  }();
  dim3 grid((unsigned)((n + 63) / 64), (unsigned)(heads * rows));
  tok120F16K<E8><<<grid, 128, SMEM, STREAM>>>(qkvg, bias, biasStride, outPtr, n, heads, rows, scale, qBias, e8Scale, skipThresh);
}

#undef TK120_DEVI
}  // namespace tok120
