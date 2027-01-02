// Self-contained sm_80+ TU for triIn256K (C=256) with prepacked Wfrag
// and ld.global.nc.L1::evict_last.L2::256B.v4.u32 (4 BAR.SYNC, 0 LDGSTS, 33,792 B SMEM).
// Follows glu256_80_tu.cu idiom: zero kshard.h / fusedtriangle.cuh / flash.cuh / common.cuh includes.
#include "triin256_ldgb.h"
#if LF_TRIIN256_LDGB

#include <atomic>
#include <mutex>
#include <type_traits>

namespace triin256_ldgb {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TRIIN256_LDGB_DEV 1
#else
#define TRIIN256_LDGB_DEV 0
#endif

template <class PT>
__device__ __forceinline__ float2 ld2f(const PT* p) {
#if TRIIN256_LDGB_DEV
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  } else if constexpr (std::is_same_v<PT, half>) {
    return __half22float2(*reinterpret_cast<const half2*>(p));
  } else {
    return make_float2(p[0], p[1]);
  }
#else
  (void)p;
  __trap();
  return make_float2(0.f, 0.f);
#endif
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
#if TRIIN256_LDGB_DEV
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  (void)r; (void)p; __trap();
#endif
}

__device__ __forceinline__ void mmaF16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if TRIIN256_LDGB_DEV
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ uint4 ldNcWfrag(const uint4* p) {
#if TRIIN256_LDGB_DEV
  uint4 v;
  asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ float sigmH(float x) {
#if TRIIN256_LDGB_DEV
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
#else
  return 1.f / (1.f + __expf(-x));
#endif
}

__device__ __forceinline__ void t2St2(half* p, float x, float y) {
  *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
}

// Exact match to fusedtriangle.cuh:126-188 (VEC8=true, TRIIN_TWO_TILES) and 194-253 (VEC8=false, TRIIN_ROUNDED scalar).
template <class PT, bool VEC8, class RowOf>
__device__ __forceinline__ void lnRows256(const float* __restrict__ x, RowOf rowOf,
                                          const float* __restrict__ scale,
                                          const float* __restrict__ offset,
                                          half* Xs, int warp, int lane) {
#if TRIIN256_LDGB_DEV
  constexpr int WARPS = 4, R = 64, RPW = R / WARPS, LDX = 264, K = 8;
  if constexpr (VEC8 && !std::is_same_v<PT, float>) {
    constexpr int B = 8;
    float sc[K], of[K];
    const int ch0 = lane * 8;
    *reinterpret_cast<float4*>(sc)     = *reinterpret_cast<const float4*>(scale + ch0);
    *reinterpret_cast<float4*>(sc + 4) = *reinterpret_cast<const float4*>(scale + ch0 + 4);
    *reinterpret_cast<float4*>(of)     = *reinterpret_cast<const float4*>(offset + ch0);
    *reinterpret_cast<float4*>(of + 4) = *reinterpret_cast<const float4*>(offset + ch0 + 4);
    for (int base = 0; base < RPW; base += B) {
      uint4 w[B];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const size_t row = rowOf(warp + (base + b) * WARPS);
        w[b] = (row != SIZE_MAX)
                   ? *reinterpret_cast<const uint4*>(reinterpret_cast<const PT*>(x) + row * C + ch0)
                   : make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float v[K];
        const PT* h = reinterpret_cast<const PT*>(&w[b]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = ld2f<PT>(h + 2 * e);
          v[2 * e] = f.x;
          v[2 * e + 1] = f.y;
        }
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) s += v[k];
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s / (float)C;
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) { const float d = v[k] - mean; q += d * d; }
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        const float inv = rsqrtf(q / (float)C + 1e-5f);
        const int r = warp + (base + b) * WARPS;
        uint4 o4;
        half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          oh[e] = __floats2half2_rn((v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e],
                                    (v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]);
        }
        *reinterpret_cast<uint4*>(Xs + r * LDX + ch0) = o4;
      }
    }
  } else {
    float sc[K], of[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      sc[k] = scale[lane + 32 * k];
      of[k] = offset[lane + 32 * k];
    }
    for (int base = 0; base < RPW; ++base) {
      const size_t row = rowOf(warp + base * WARPS);
      const PT* xp = reinterpret_cast<const PT*>(x) + (row != SIZE_MAX ? row * C + lane : 0);
      PT w[K];
#pragma unroll
      for (int k = 0; k < K; ++k) w[k] = (row != SIZE_MAX) ? xp[32 * k] : PT(0.f);
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / (float)C;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(q / (float)C + 1e-5f);
      half* xrow = Xs + (warp + base * WARPS) * LDX + lane;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        xrow[32 * k] = __float2half((v[k] - mean) * inv * sc[k] + of[k]);
      }
    }
  }
#else
  (void)x; (void)rowOf; (void)scale; (void)offset; (void)Xs; (void)warp; (void)lane;
#endif
}

__global__ void packTriIn256LdgBK(const half* __restrict__ wt, uint4* __restrict__ out) {
#if TRIIN256_LDGB_DEV
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= WFRAG_UINT4) return;
  const int lane = (int)(idx & 31);
  const int ks   = (int)((idx >> 5) & 15);
  const int side = (int)((idx >> 9) & 1);
  const int step = (int)(idx >> 10);
  const int ti   = (step < 32) ? (side == 0 ? step : 32 + step) : (64 + 2 * (step - 32) + side);
  const int g = lane >> 2, tig = lane & 3, k0 = ks * 16 + tig * 2;
  const size_t base = (size_t)ti * C * NC;
  auto pack2 = [&](int nn, int kk) -> uint32_t {
    const half2 h2 = __halves2half2(wt[base + (size_t)kk * NC + nn],
                                    wt[base + (size_t)(kk + 1) * NC + nn]);
    return *reinterpret_cast<const uint32_t*>(&h2);
  };
  out[idx] = make_uint4(pack2(g, k0), pack2(g, k0 + 8), pack2(8 + g, k0), pack2(8 + g, k0 + 8));
#else
  (void)wt; (void)out; __trap();
#endif
}

template <class TA, class PT, bool ALLOW_VEC, int MINB = 2>
__global__ void __launch_bounds__(128, MINB)
triIn256LdgBK(const float* __restrict__ pair, const float* __restrict__ mask,
              const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              const uint4* __restrict__ wf,
              TA* __restrict__ a, TA* __restrict__ b, half* __restrict__ t2,
              int n, int np, size_t cs, Rect256 rm) {
#if TRIIN256_LDGB_DEV
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  if constexpr (sizeof(TA) == 1) return;
#endif
  constexpr int MT = 2, R = 128, LDX = 264, LDT_W = 32;
  const unsigned pp = rm.J ? (unsigned)rm.size : (unsigned)np * (unsigned)np;
  if (rm.J) cs = rm.size;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    const unsigned iq = q / Jr;
    unsigned i = (unsigned)rm.i0 + iq;
    unsigned j = (unsigned)rm.j0 + (q - iq * Jr);
    if (rm.T) { const unsigned x = i; i = j; j = x; }
    return (i < (unsigned)n && j < (unsigned)n) ? (size_t)i * (size_t)n + j : SIZE_MAX;
  };
  auto t2Row = [&](unsigned q) -> size_t {
    if (!rm.T) return q;
    const unsigned iq = q / Jr;
    return (size_t)(q - iq * Jr) * (size_t)(pp / Jr) + iq;
  };

  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = reinterpret_cast<half*>(smem);
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
  const int g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * R;
  const int abSteps = C / CH;
  const int ab0 = rm.ab0, nAb = (rm.ab1 < 0 ? abSteps : rm.ab1) - rm.ab0;
  const int steps = nAb + (t2 ? C / NC / 2 : 0);
  auto stepOf = [&](int i) { return i < nAb ? ab0 + i : abSteps + (i - nAb); };

  uint32_t xa[MT][KS][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    lnRows256<PT, ALLOW_VEC>(pair, [&](int r) {
      return pairOf(row0 + ((r >> 4) * MT + mt) * 16 + (r & 15));
    }, lnScale, lnOffset, Xs, warp, lane);
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4(xa[mt][ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
    }
    __syncthreads();
  }

  // Disjoint per-warp scratch (4 * 1536 = 6,144 B <= 33,792 B): no CTA barrier inside step loop.
  unsigned char* warpBase = smem + (size_t)warp * 1536u;
  TA* TaW = reinterpret_cast<TA*>(warpBase);
  TA* TbW = TaW + CH * LDT_W;
  const int lrBase = warp * (16 * MT) + g;
  float m0[MT], m1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
    const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
    m0[mt] = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f;
    m1[mt] = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  }

  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it);
    const bool gating = j >= abSteps;
    const uint4* w0 = wf + (size_t)j * (2 * KS * 32);
    const uint4* w1 = w0 + KS * 32;
    float p[MT][NC / 8][4], q[MT][NC / 8][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) { p[mt][nt][e] = 0.f; q[mt][nt][e] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const uint4 f0 = ldNcWfrag(w0 + ks * 32 + lane);
      const uint4 f1 = ldNcWfrag(w1 + ks * 32 + lane);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mmaF16(p[mt][0], xa[mt][ks], f0.x, f0.y);
        mmaF16(p[mt][1], xa[mt][ks], f0.z, f0.w);
        mmaF16(q[mt][0], xa[mt][ks], f1.x, f1.y);
        mmaF16(q[mt][1], xa[mt][ks], f1.z, f1.w);
      }
    }
    if (gating) {
      const int c0 = 2 * (j - abSteps) * NC;
      if (!rm.T) {
        half* Ys = reinterpret_cast<half*>(warpBase);
        const int sw0 = (g >> 1) & 3;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c8p = (nt ^ sw0) * 8 + tig * 2;
            const int c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
            *reinterpret_cast<half2*>(Ys + g * 32 + c8p)       = __floats2half2_rn(p[mt][nt][0], p[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[mt][nt][2], p[mt][nt][3]);
            *reinterpret_cast<half2*>(Ys + g * 32 + c8q)       = __floats2half2_rn(q[mt][nt][0], q[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[mt][nt][2], q[mt][nt][3]);
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
            const unsigned qa = row0 + (unsigned)(warp * MT + mt) * 16 + (unsigned)r;
            if (qa < pp) {
              *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) =
                  *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
            }
          }
          __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c = c0 + nt * 8 + tig * 2;
            const unsigned qa = row0 + (unsigned)lr0, qb = row0 + (unsigned)lr1;
            const size_t ra = t2Row(qa), rb = t2Row(qb);
            if (qa < pp) t2St2(t2 + ra * C + c, p[mt][nt][0], p[mt][nt][1]);
            if (qb < pp) t2St2(t2 + rb * C + c, p[mt][nt][2], p[mt][nt][3]);
            if (qa < pp) t2St2(t2 + ra * C + c + NC, q[mt][nt][0], q[mt][nt][1]);
            if (qb < pp) t2St2(t2 + rb * C + c + NC, q[mt][nt][2], q[mt][nt][3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0_w = mt * 16 + g, lr1_w = lr0_w + 8;
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int ch = nt * 4 + tig;
          TaW[ch * LDT_W + lr0_w] = TA(p[mt][nt][0] * sigmH(q[mt][nt][0]) * m0[mt]);
          TbW[ch * LDT_W + lr0_w] = TA(p[mt][nt][1] * sigmH(q[mt][nt][1]) * m0[mt]);
          TaW[ch * LDT_W + lr1_w] = TA(p[mt][nt][2] * sigmH(q[mt][nt][2]) * m1[mt]);
          TbW[ch * LDT_W + lr1_w] = TA(p[mt][nt][3] * sigmH(q[mt][nt][3]) * m1[mt]);
        }
      }
      __syncwarp();
      const int ch = lane >> 2, rr_w = (lane & 3) * 8;
      const unsigned row = row0 + (unsigned)(warp * 32 + rr_w);
      if (row < cs) {
        const size_t at = (size_t)(j * CH + ch) * cs + row;
        using V8 = std::conditional_t<sizeof(TA) == 1, uint2, uint4>;
        if (a) *reinterpret_cast<V8*>(a + at) = *reinterpret_cast<const V8*>(TaW + ch * LDT_W + rr_w);
        if (b) *reinterpret_cast<V8*>(b + at) = *reinterpret_cast<const V8*>(TbW + ch * LDT_W + rr_w);
      }
      __syncwarp();
    }
  }
#else
  (void)pair; (void)mask; (void)lnScale; (void)lnOffset; (void)wf;
  (void)a; (void)b; (void)t2; (void)n; (void)np; (void)cs; (void)rm;
  __trap();
#endif
}

static inline std::mutex& attrMu() {
  static std::mutex m;
  return m;
}

template <class K>
static inline cudaError_t smemOnce(K kernel, size_t& ready, size_t bytes) {
  if (ready >= bytes) return cudaSuccess;
  std::lock_guard<std::mutex> hold(attrMu());
  cudaFuncAttributes now{};
  cudaError_t err = cudaFuncGetAttributes(&now, (const void*)kernel);
  if (err != cudaSuccess) return err;
  if (now.maxDynamicSharedSizeBytes < (int)bytes) {
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    if (err != cudaSuccess) return err;
  }
  ready = bytes;
  return cudaSuccess;
}

void launchPackTriIn256LdgB(const half* wt, uint4* out, cudaStream_t stream) {
  packTriIn256LdgBK<<<(unsigned)((WFRAG_UINT4 + 255) / 256), 256, 0, stream>>>(wt, out);
}

template <class TA, class PT, bool VEC>
static inline bool probeInst() {
  static std::atomic<int> state[64]{};
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  int st = state[dev].load(std::memory_order_acquire);
  if (st == 0) {
    cudaFuncAttributes attr{};
    int maxOptin = 0;
    auto kern = triIn256LdgBK<TA, PT, VEC, 2>;
    cudaError_t err = cudaFuncGetAttributes(&attr, kern);
    if (err == cudaSuccess) err = cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const bool ok = (err == cudaSuccess && attr.numRegs > 4 && attr.localSizeBytes == 0 &&
                     attr.maxThreadsPerBlock >= 128 &&
                     (size_t)attr.sharedSizeBytes + SMEM_BYTES <= (size_t)maxOptin);
    if (ok) {
      static thread_local size_t rdy = 0;
      err = smemOnce(kern, rdy, SMEM_BYTES);
    }
    st = (ok && err == cudaSuccess) ? 1 : -1;
    if (st < 0 && err != cudaSuccess) (void)cudaGetLastError();
    state[dev].store(st, std::memory_order_release);
  }
  return st == 1;
}

template <class TA, class PT, bool VEC>
static inline cudaError_t launchInst(const float* pair, const float* mask,
                                     const float* lnScale, const float* lnOffset,
                                     const uint4* wf, void* a, void* b, half* t2,
                                     int n, int np, size_t cs, Rect256 rm,
                                     cudaStream_t stream) {
  static thread_local size_t rdy = 0;
  auto kern = triIn256LdgBK<TA, PT, VEC, 2>;
  const cudaError_t err = smemOnce(kern, rdy, SMEM_BYTES);
  if (err != cudaSuccess) return err;
  const unsigned grid = (unsigned)((cs + 127) / 128);
  kern<<<grid, 128, SMEM_BYTES, stream>>>(pair, mask, lnScale, lnOffset, wf,
                                          reinterpret_cast<TA*>(a), reinterpret_cast<TA*>(b), t2,
                                          n, np, cs, rm);
  return cudaGetLastError();
}

bool probeReady(bool taE4m3, bool pairBf16, bool allowVec) {
  if (taE4m3) {
    if (pairBf16) return allowVec ? probeInst<__nv_fp8_e4m3, __nv_bfloat16, true>() : probeInst<__nv_fp8_e4m3, __nv_bfloat16, false>();
    return probeInst<__nv_fp8_e4m3, float, false>();
  }
  if (pairBf16) return allowVec ? probeInst<__nv_bfloat16, __nv_bfloat16, true>() : probeInst<__nv_bfloat16, __nv_bfloat16, false>();
  return probeInst<__nv_bfloat16, float, false>();
}

cudaError_t launchTriIn256LdgB(bool taE4m3, bool pairBf16, bool allowVec,
                                const float* pair, const float* mask,
                                const float* lnScale, const float* lnOffset,
                                const uint4* wf, void* a, void* b, half* t2,
                                int n, int np, size_t cs, Rect256 rm,
                                cudaStream_t stream) {
  if (taE4m3) {
    if (pairBf16) {
      return allowVec ? launchInst<__nv_fp8_e4m3, __nv_bfloat16, true>(pair, mask, lnScale, lnOffset, wf, a, b, t2, n, np, cs, rm, stream)
                      : launchInst<__nv_fp8_e4m3, __nv_bfloat16, false>(pair, mask, lnScale, lnOffset, wf, a, b, t2, n, np, cs, rm, stream);
    }
    return launchInst<__nv_fp8_e4m3, float, false>(pair, mask, lnScale, lnOffset, wf, a, b, t2, n, np, cs, rm, stream);
  }
  if (pairBf16) {
    return allowVec ? launchInst<__nv_bfloat16, __nv_bfloat16, true>(pair, mask, lnScale, lnOffset, wf, a, b, t2, n, np, cs, rm, stream)
                    : launchInst<__nv_bfloat16, __nv_bfloat16, false>(pair, mask, lnScale, lnOffset, wf, a, b, t2, n, np, cs, rm, stream);
  }
  return launchInst<__nv_bfloat16, float, false>(pair, mask, lnScale, lnOffset, wf, a, b, t2, n, np, cs, rm, stream);
}

}  // namespace triin256_ldgb
#endif  // LF_TRIIN256_LDGB
