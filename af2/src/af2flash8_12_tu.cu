// af2flash8_12_tu.cu - Separate TU for Blackwell (sm_120 / sm_121) 2-CTA/SM RR=4 FP32-accum FP8 pair attention (cf-af2).
//   - Native on sm_120/sm_120a/sm_121/sm_121a; sm_89 with LF_AF2_GRID12_SM89=1 and CUDA >= 12.8.
//   - Zero pointer aliasing hints (__restrict__), zero libcuda linkage, <= 128 regs, 0 B stack/spills on CUDA 12.8..13.2 (-O1 & -O2 --use_fast_math).
//   - WARPS=2, MT=2, RR=4 (BQ=64, BK=64, D=32, 256 threads/CTA, 49,152 B SMEM -> 2 CTAs/SM = 16 warps/SM).
//   - 0-ULP bit-exact to stock flash8<2, 64, 2, 3, SPEC=true, NOGATE=true> (Q8=true, vtDone=true).
#include "af2flash8_12.h"
#if LF_AF2_FLASH8_12
#include <cmath>
#include <cstdint>

namespace af2flash8 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210 || (AF2GRID12_ADA && __CUDA_ARCH__ == 890))
#define AF2FLASH8_12_DEV 1
static __global__ void __launch_bounds__(32) af2Flash8_12ProbeK() {}
#else
#define AF2FLASH8_12_DEV 0
static __global__ void af2Flash8_12ProbeK() {}
#endif

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

#if AF2FLASH8_12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpAsync16u(uint32_t dstOff, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dstOff), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t off) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(off) : "memory");
}
__device__ __forceinline__ uint32_t lds32u(uint32_t off) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(off) : "memory");
  return v;
}
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef LF_AF2_SM12_MX8_UNIT_MMA
#define LF_AF2_SM12_MX8_UNIT_MMA 1
#endif
__device__ __forceinline__ void mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if LF_AF2_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  const uint32_t unit = 0x7F7Fu;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
#else
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float t0, t1;
#if LF_AF2_SM12_MX8_UNIT_MMA && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
  const uint32_t unit = 0x7F7Fu;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000}, %10, {0,0}, %10, {0,0};\n"
               : "+f"(d0), "=f"(t0), "+f"(d2), "=f"(t1)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
#else
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(t0), "+f"(d2), "=f"(t1)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
  asm volatile("" :: "f"(t0), "f"(t1));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
  const __half2 r = __hmax2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}
#endif

template <bool SPEC>
static __global__ void __launch_bounds__(256, 2)
af2Flash8_12K(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
              const half* bias, int biasStride, half* out,
              int n, int NK, int heads, size_t rows, int sw) {
#if AF2FLASH8_12_DEV
  constexpr int WARPS = 2, MT = 2, D = 32, HEADS = 4, W = HEADS * D;
  constexpr int KT = BK * D, VT = D * BK, BSZ = BQ * BK * 2;
  constexpr int STAGE = BSZ + RR * (KT + VT);
  static_assert((size_t)2 * STAGE == SMEM && (size_t)WARPS * RR * 16 * 64 <= SMEM, "49,152 B SMEM");
  (void)heads;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int rg = warp >> 1, wq = warp & 1, tr = tid & 63;

  const uint32_t perHead = (uint32_t)((rows + RR - 1) / RR);
  uint32_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const uint32_t nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const uint32_t r = L % phb, group = r / ((uint32_t)sw * nq), within = r % ((uint32_t)sw * nq);
    const uint32_t left = perHead - group * (uint32_t)sw, gsz = left < (uint32_t)sw ? left : (uint32_t)sw;
    b = (L / phb) * perHead + group * (uint32_t)sw + within % gsz;
    qt = within / gsz;
  }

  const int h = (int)(b / perHead), q0 = (int)qt * BQ;
  const uint32_t rowIdx = (b % perHead) * (uint32_t)RR + (uint32_t)rg;
  const bool live = (size_t)rowIdx < rows;
  const uint32_t rl = live ? rowIdx : (uint32_t)(rows - 1);

  auto kOff = [](int r, int c) -> uint32_t { return (uint32_t)(r * 32 + ((c ^ ((r >> 2) & 1)) << 4)); };
  auto vOff = [](int r, int c) -> uint32_t { return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); };
  auto bSwz = [](int r, int c8) -> uint32_t { return (uint32_t)(r * 128 + ((c8 ^ (r & 7)) << 4)); };

  // Compute 32-bit SMEM addresses and global addresses inside issue() so ZERO 64-bit
  // staging pointers stay live across the Q@K^T / softmax / P@V register peak.
  auto issue = [&](int j0, uint32_t sOff, bool isTail) {
    const int bQi0 = tid >> 3, bC8 = tid & 7;
    const uint32_t bDst0 = sOff + bSwz(bQi0, bC8);
    const bool bCok = !isTail || (j0 + bC8 * 8 < n);
    const bool ok0 = ((q0 + bQi0) < n) && bCok;
    const bool ok1 = ((q0 + bQi0 + 32) < n) && bCok;
    const half* bBase = bias + ((size_t)h * (size_t)n + (size_t)(ok0 ? (q0 + bQi0) : 0)) * (size_t)biasStride + bC8 * 8 + j0;
    cpAsync16u(bDst0,        ok0 ? bBase : bias,                                  ok0);
    cpAsync16u(bDst0 + 4096, ok1 ? (bBase + (size_t)32 * (size_t)biasStride) : bias, ok1);

    const int kR0 = tr >> 1;
    const uint32_t kDst0 = sOff + (uint32_t)(BSZ + rg * (KT + VT)) + kOff(kR0, tr & 1);
    const uint8_t* ks = K8 + (((size_t)rl * (size_t)n + (size_t)(j0 + kR0)) * (size_t)W) + h * D + (tr & 1) * 16;
    const bool kOk0 = !isTail || (j0 + kR0 < n);
    const bool kOk1 = !isTail || (j0 + kR0 + 32 < n);
    cpAsync16u(kDst0,        kOk0 ? ks : K8,                      kOk0);
    cpAsync16u(kDst0 + 1024, kOk1 ? (ks + 32 * W) : K8,           kOk1);

    const uint32_t vDst0 = sOff + (uint32_t)(BSZ + rg * (KT + VT) + KT) + vOff(tr >> 2, tr & 3);
    const uint8_t* vs = Vt8 + ((((size_t)rl * HEADS + (size_t)h) * (size_t)D + (size_t)(tr >> 2)) * (size_t)NK) + j0 + (tr & 3) * 16;
    cpAsync16u(vDst0,        vs,                       true);
    cpAsync16u(vDst0 + 1024, vs + (size_t)16 * (size_t)NK, true);
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  issue(0, smemBase, tiles == 1);

  // Load pre-quantized E4M3 Q fragments directly into registers
  uint32_t qa[MT][4];
  {
    const uint8_t* qBase = reinterpret_cast<const uint8_t*>(qkvg + ((size_t)rl * (size_t)n) * (size_t)(4 * W)) + h * D;
    constexpr size_t strideQ = (size_t)(4 * W) * 2;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + (wq * MT + mt) * 16 + g, i1 = i0 + 8;
      qa[mt][0] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * strideQ + 4 * tig) : 0u;
      qa[mt][1] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * strideQ + 4 * tig) : 0u;
      qa[mt][2] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * strideQ + 16 + 4 * tig) : 0u;
      qa[mt][3] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * strideQ + 16 + 4 * tig) : 0u;
    }
  }

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;

  const int qm = lane >> 3, l7 = lane & 7;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    const bool isLast = (tile == tiles - 1);
    cpWait<0>();
    __syncthreads();
    if (!isLast) {
      issue((tile + 1) * BK, smemBase + (uint32_t)((st ^ 1) * STAGE), tile + 2 >= tiles);
    }
    const uint32_t sOff  = smemBase + (uint32_t)(st * STAGE);
    const uint32_t ksOff = sOff + (uint32_t)(BSZ + rg * (KT + VT));
    const uint32_t vsOff = ksOff + (uint32_t)KT;

    // Bank-conflict-free swizzled bias load + Q@K^T fused per 16 keys (32-bit SMEM addressing)
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t kb[4];
      const int key = nt * 8 + (qm >> 1) * 8 + l7;
      ldsm4u(kb, ksOff + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t bp = sOff + (uint32_t)((wq * MT + mt) * 16 * 128 + tig * 4);
        const uint32_t c0 = (uint32_t)((nt ^ g) << 4), c1 = (uint32_t)(((nt + 1) ^ g) << 4);
        sh[mt][nt][0]     = lds32u(bp + (uint32_t)(g * 128) + c0);
        sh[mt][nt][1]     = lds32u(bp + (uint32_t)((g + 8) * 128) + c0);
        sh[mt][nt + 1][0] = lds32u(bp + (uint32_t)(g * 128) + c1);
        sh[mt][nt + 1][1] = lds32u(bp + (uint32_t)((g + 8) * 128) + c1);
        mma8h(sh[mt][nt],     qa[mt], kb[0], kb[1]);
        mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
      }
    }
    if (__builtin_expect(isLast, 0)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int jg = tile * BK + nt * 8 + tig * 2;
        if (jg >= n) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
        }
        if (jg + 1 >= n) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }

    // Single-pass HMAX2 SPEC check (reuses x0/x1 directly on rescale -> 0-ULP bit-exact to stock flash8)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t x0 = sh[mt][0][0], x1 = sh[mt][0][1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = hmax2u(x0, sh[mt][nt][0]); x1 = hmax2u(x1, sh[mt][nt][1]); }
      const __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
      float t0 = fmaxf(__low2float(h0), __high2float(h0));
      float t1 = fmaxf(__low2float(h1), __high2float(h1));
      bool doFull = true;
      if constexpr (SPEC) {
        const bool over = (t0 > mx[mt][0] + 0.5f) || (t1 > mx[mt][1] + 0.5f);
        doFull = (__any_sync(~0u, over) != 0);
      }
      if (doFull) {
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
        const float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
        lsum[mt][0] *= c0; lsum[mt][1] *= c1;
      }
    }

    // On-the-fly E4M3 P packing per 32-key half (derives hn from mx on demand -> -4 live regs!)
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const __half2 hn0 = __float2half2_rn(mx[mt][0] - 8.f);
        const __half2 hn1 = __float2half2_rn(mx[mt][1] - 8.f);
        auto e = [&](int nt, int hr) {
          __half2 d = __hsub2(*reinterpret_cast<__half2*>(&sh[mt][nt][hr]), hr ? hn1 : hn0);
          return e4m3x2(ex2h2(*reinterpret_cast<uint32_t*>(&d)));
        };
        pa[mt][0] = e(4 * t, 0)     | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1)     | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        mma8f_lsum(lsum[mt][0], lsum[mt][1], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        const int dim = et * 8 + (qm >> 1) * 8 + l7;
        ldsm4u(vb, vsOff + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8f(o[mt][et],     pa[mt], vb[0], vb[1]);
          mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]);
        }
      }
    }
  }

  __syncthreads();
  if (!live) return;
  // 0-conflict swizzled half epilogue (1,024 B/warp, 16-byte coalesced uint4 stores, 0-ULP identical to stock NOGATE)
  uint8_t* Os = smem + (size_t)warp * (16 * 64);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float l0 = lsum[mt][0], l1 = lsum[mt][1];
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const half2 z0 = __floats2half2_rn(o[mt][et][0] / l0, o[mt][et][1] / l0);
      const half2 z1 = __floats2half2_rn(o[mt][et][2] / l1, o[mt][et][3] / l1);
      *reinterpret_cast<uint32_t*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4)       = *reinterpret_cast<const uint32_t*>(&z0);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = *reinterpret_cast<const uint32_t*>(&z1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + (wq * MT + mt) * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + (size_t)i) * (size_t)W + h * D + c * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw;
#endif
}

bool ready(int cc) {
  RelaxedCaptureGuard guard;
  if (!guard.active) return false;
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (major * 10 + minor != cc || maxSmem < (int)SMEM) return false;
  cudaFuncAttributes attr{};
  if (!af2grid12::checked(cudaFuncGetAttributes(&attr, af2Flash8_12ProbeK)) || attr.maxThreadsPerBlock != 32) return false;
#if AF2GRID12_ADA
  if (cc == 89)
    return attr.binaryVersion == 89 && attr.ptxVersion >= 89 &&
           af2grid12::configure89(af2Flash8_12K<false>, SMEM, maxSmem, true) &&
           af2grid12::configure89(af2Flash8_12K<true>, SMEM, maxSmem, true);
#endif
  // An sm_89 PTX image can also be loaded on Blackwell.
  if ((cc != 120 && cc != 121) || (attr.ptxVersion != 120 && attr.ptxVersion != 121)) return false;
  if (cudaFuncSetAttribute(af2Flash8_12K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(af2Flash8_12K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

void launch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) {
  LaunchGrid g{};
  if (!computeGrid(n, heads, rows, BQ, g)) return;
  const dim3 grid(g.x, g.y);
  if (spec) {
    af2Flash8_12K<true><<<grid, 256, SMEM, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw);
  } else {
    af2Flash8_12K<false><<<grid, 256, SMEM, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw);
  }
}


#if LF_AF2_FLASH8_128_SM12
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
static __global__ void __launch_bounds__(32) af2Flash8_128ProbeK() {}
#else
static __global__ void af2Flash8_128ProbeK() {}
#endif
template <bool SPEC>
static __global__ void __launch_bounds__(512, 1)
af2Flash8_128K(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
              const half* bias, int biasStride, half* out,
              int n, int NK, int heads, size_t rows, int sw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  constexpr int WARPS = 4, MT = 2, D = 32, HEADS = 4, W = HEADS * D;
  constexpr int KT = BK * D, VT = D * BK, BSZ = BQ_128 * BK * 2;
  constexpr int STAGE = BSZ + RR * (KT + VT);
  static_assert((size_t)2 * STAGE == SMEM_128 && (size_t)WARPS * RR * 16 * 64 <= SMEM_128, "65,536 B SMEM");
  (void)heads;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int rg = warp >> 2, wq = warp & 3, tr = tid & 127;

  const uint32_t perHead = (uint32_t)((rows + RR - 1) / RR);
  uint32_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const uint32_t nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const uint32_t r = L % phb, group = r / ((uint32_t)sw * nq), within = r % ((uint32_t)sw * nq);
    const uint32_t left = perHead - group * (uint32_t)sw, gsz = left < (uint32_t)sw ? left : (uint32_t)sw;
    b = (L / phb) * perHead + group * (uint32_t)sw + within % gsz;
    qt = within / gsz;
  }

  const int h = (int)(b / perHead), q0 = (int)qt * BQ_128;
  const uint32_t rowIdx = (b % perHead) * (uint32_t)RR + (uint32_t)rg;
  const bool live = (size_t)rowIdx < rows;
  const uint32_t rl = live ? rowIdx : (uint32_t)(rows - 1);

  auto kOff = [](int r, int c) -> uint32_t { return (uint32_t)(r * 32 + ((c ^ ((r >> 2) & 1)) << 4)); };
  auto vOff = [](int r, int c) -> uint32_t { return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); };
  auto bSwz = [](int r, int c8) -> uint32_t { return (uint32_t)(r * 128 + ((c8 ^ (r & 7)) << 4)); };

  // Compute 32-bit SMEM addresses and global addresses inside issue() so ZERO 64-bit
  // staging pointers stay live across the Q@K^T / softmax / P@V register peak.
  auto issue = [&](int j0, uint32_t sOff, bool isTail) {
    const int bQi0 = tid >> 3, bC8 = tid & 7;
    const uint32_t bDst0 = sOff + bSwz(bQi0, bC8);
    const bool bCok = !isTail || (j0 + bC8 * 8 < n);
    const bool ok0 = ((q0 + bQi0) < n) && bCok;
    const bool ok1 = ((q0 + bQi0 + 64) < n) && bCok;
    const half* bBase0 = bias + ((size_t)h * (size_t)n + (size_t)(ok0 ? (q0 + bQi0) : 0)) * (size_t)biasStride + bC8 * 8 + j0;
    const half* bBase1 = bias + ((size_t)h * (size_t)n + (size_t)(ok1 ? (q0 + bQi0 + 64) : 0)) * (size_t)biasStride + bC8 * 8 + j0;
    cpAsync16u(bDst0,        ok0 ? bBase0 : bias, ok0);
    cpAsync16u(bDst0 + 8192, ok1 ? bBase1 : bias, ok1);

    const int kR = tr >> 1;
    const uint32_t kDst = sOff + (uint32_t)(BSZ + rg * (KT + VT)) + kOff(kR, tr & 1);
    const uint8_t* ks = K8 + (((size_t)rl * (size_t)n + (size_t)(j0 + kR)) * (size_t)W) + h * D + (tr & 1) * 16;
    const bool kOk = !isTail || (j0 + kR < n);
    cpAsync16u(kDst, kOk ? ks : K8, kOk);

    const uint32_t vDst = sOff + (uint32_t)(BSZ + rg * (KT + VT) + KT) + vOff(tr >> 2, tr & 3);
    const uint8_t* vs = Vt8 + ((((size_t)rl * HEADS + (size_t)h) * (size_t)D + (size_t)(tr >> 2)) * (size_t)NK) + j0 + (tr & 3) * 16;
    cpAsync16u(vDst, vs, true);
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  issue(0, smemBase, tiles == 1);

  // Load pre-quantized E4M3 Q fragments directly into registers
  uint32_t qa[MT][4];
  {
    const uint8_t* qBase = reinterpret_cast<const uint8_t*>(qkvg + ((size_t)rl * (size_t)n) * (size_t)(4 * W)) + h * D;
    constexpr size_t strideQ = (size_t)(4 * W) * 2;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + (wq * MT + mt) * 16 + g, i1 = i0 + 8;
      qa[mt][0] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * strideQ + 4 * tig) : 0u;
      qa[mt][1] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * strideQ + 4 * tig) : 0u;
      qa[mt][2] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * strideQ + 16 + 4 * tig) : 0u;
      qa[mt][3] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * strideQ + 16 + 4 * tig) : 0u;
    }
  }

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;

  const int qm = lane >> 3, l7 = lane & 7;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    const bool isLast = (tile == tiles - 1);
    cpWait<0>();
    __syncthreads();
    if (!isLast) {
      issue((tile + 1) * BK, smemBase + (uint32_t)((st ^ 1) * STAGE), tile + 2 >= tiles);
    }
    const uint32_t sOff  = smemBase + (uint32_t)(st * STAGE);
    const uint32_t ksOff = sOff + (uint32_t)(BSZ + rg * (KT + VT));
    const uint32_t vsOff = ksOff + (uint32_t)KT;

    // Bank-conflict-free swizzled bias load + Q@K^T fused per 16 keys (32-bit SMEM addressing)
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t kb[4];
      const int key = nt * 8 + (qm >> 1) * 8 + l7;
      ldsm4u(kb, ksOff + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t bp = sOff + (uint32_t)((wq * MT + mt) * 16 * 128 + tig * 4);
        const uint32_t c0 = (uint32_t)((nt ^ g) << 4), c1 = (uint32_t)(((nt + 1) ^ g) << 4);
        sh[mt][nt][0]     = lds32u(bp + (uint32_t)(g * 128) + c0);
        sh[mt][nt][1]     = lds32u(bp + (uint32_t)((g + 8) * 128) + c0);
        sh[mt][nt + 1][0] = lds32u(bp + (uint32_t)(g * 128) + c1);
        sh[mt][nt + 1][1] = lds32u(bp + (uint32_t)((g + 8) * 128) + c1);
        mma8h(sh[mt][nt],     qa[mt], kb[0], kb[1]);
        mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
      }
    }
    if (__builtin_expect(isLast, 0)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int jg = tile * BK + nt * 8 + tig * 2;
        if (jg >= n) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
        }
        if (jg + 1 >= n) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }

    // Single-pass HMAX2 SPEC check (reuses x0/x1 directly on rescale -> 0-ULP bit-exact to stock flash8)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t x0 = sh[mt][0][0], x1 = sh[mt][0][1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = hmax2u(x0, sh[mt][nt][0]); x1 = hmax2u(x1, sh[mt][nt][1]); }
      const __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
      float t0 = fmaxf(__low2float(h0), __high2float(h0));
      float t1 = fmaxf(__low2float(h1), __high2float(h1));
      bool doFull = true;
      if constexpr (SPEC) {
        const bool over = (t0 > mx[mt][0] + 0.5f) || (t1 > mx[mt][1] + 0.5f);
        doFull = (__any_sync(~0u, over) != 0);
      }
      if (doFull) {
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
        const float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
        lsum[mt][0] *= c0; lsum[mt][1] *= c1;
      }
    }

    // On-the-fly E4M3 P packing per 32-key half (derives hn from mx on demand -> -4 live regs!)
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const __half2 hn0 = __float2half2_rn(mx[mt][0] - 8.f);
        const __half2 hn1 = __float2half2_rn(mx[mt][1] - 8.f);
        auto e = [&](int nt, int hr) {
          __half2 d = __hsub2(*reinterpret_cast<__half2*>(&sh[mt][nt][hr]), hr ? hn1 : hn0);
          return e4m3x2(ex2h2(*reinterpret_cast<uint32_t*>(&d)));
        };
        pa[mt][0] = e(4 * t, 0)     | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1)     | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        mma8f_lsum(lsum[mt][0], lsum[mt][1], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        const int dim = et * 8 + (qm >> 1) * 8 + l7;
        ldsm4u(vb, vsOff + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8f(o[mt][et],     pa[mt], vb[0], vb[1]);
          mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]);
        }
      }
    }
  }

  __syncthreads();
  if (!live) return;
  // 0-conflict swizzled half epilogue (1,024 B/warp, 16-byte coalesced uint4 stores, 0-ULP identical to stock NOGATE)
  uint8_t* Os = smem + (size_t)warp * (16 * 64);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float l0 = lsum[mt][0], l1 = lsum[mt][1];
    const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const half2 z0 = __floats2half2_rn(o[mt][et][0] / l0, o[mt][et][1] / l0);
      const half2 z1 = __floats2half2_rn(o[mt][et][2] / l1, o[mt][et][3] / l1);
      *reinterpret_cast<uint32_t*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4)       = *reinterpret_cast<const uint32_t*>(&z0);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = *reinterpret_cast<const uint32_t*>(&z1);
    }
    __syncwarp();
#pragma unroll
    for (int u = lane; u < 64; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0 + (wq * MT + mt) * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + (rl * (size_t)n + (size_t)i) * (size_t)W + h * D + c * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw;
#endif
}

bool ready128(int cc) {
  if (cc != 120 && cc != 121) return false;
  RelaxedCaptureGuard guard;
  if (!guard.active) return false;
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const int devCc = major * 10 + minor;
  if (devCc != 120 && devCc != 121) return false;
  if ((size_t)maxSmem < SMEM_128) return false;
  cudaFuncAttributes attr{};
  if (!af2grid12::checked(cudaFuncGetAttributes(&attr, af2Flash8_128ProbeK)) || attr.maxThreadsPerBlock != 32) return false;
  if (cudaFuncSetAttribute(af2Flash8_128K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_128) != cudaSuccess ||
      cudaFuncSetAttribute(af2Flash8_128K<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_128) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

void launch128(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
               const half* bias, int biasStride, half* out,
               int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) {
  LaunchGrid g{};
  if (!computeGrid(n, heads, rows, BQ_128, g)) return;
  const dim3 grid(g.x, g.y);
  if (spec) {
    af2Flash8_128K<true><<<grid, 512, SMEM_128, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw);
  } else {
    af2Flash8_128K<false><<<grid, 512, SMEM_128, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw);
  }
}
#endif


#if LF_AF2_FLASH8_RR6_SM12
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
static __global__ void __launch_bounds__(32) af2Flash8_RR6ProbeK() {}
#else
static __global__ void af2Flash8_RR6ProbeK() {}
#endif

template <bool SPEC>
static __global__ void __launch_bounds__(WARPS_RR6 * RR_RR6 * 32, 1)
af2Flash8_RR6K(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
               const half* bias, int biasStride, half* out,
               int n, int NK, int heads, size_t rows, int sw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  constexpr int WARPS = WARPS_RR6, MT = MT_RR6, D = 32, HEADS = 4, W = HEADS * D;
  constexpr int KT = BK * D, VT = D * BK, BSZ = BQ_RR6 * BK * 2;
  constexpr int STAGE = BSZ + RR_RR6 * (KT + VT);
  static_assert((size_t)2 * STAGE == SMEM_RR6 && (size_t)WARPS * RR_RR6 * 16 * 64 <= SMEM_RR6, "81,920 B SMEM");
  (void)heads;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);

  auto kOff = [](int r, int c) -> uint32_t { return (uint32_t)(r * 32 + ((c ^ ((r >> 2) & 1)) << 4)); };
  auto vOff = [](int r, int c) -> uint32_t { return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4)); };
  auto bSwz = [](int r, int c8) -> uint32_t { return (uint32_t)(r * 128 + ((c8 ^ (r & 7)) << 4)); };
  auto asH2 = [](uint32_t u) -> __half2 { __half2 hh; asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&hh) : "r"(u)); return hh; };
  auto asU32 = [](__half2 hh) -> uint32_t { uint32_t u; asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&hh)); return u; };

  auto decodeBlock = [&](int tidV, int& hOut, int& q0Out, uint32_t& rlOut, bool& liveOut) {
    const uint32_t perHead = (uint32_t)((rows + RR_RR6 - 1) / RR_RR6);
    uint32_t b = blockIdx.y, qt = blockIdx.x;
    if (sw > 0) {
      const uint32_t nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
      const uint32_t r = L % phb, group = r / ((uint32_t)sw * nq), within = r % ((uint32_t)sw * nq);
      const uint32_t left = perHead - group * (uint32_t)sw, gsz = left < (uint32_t)sw ? left : (uint32_t)sw;
      b = (L / phb) * perHead + group * (uint32_t)sw + within % gsz;
      qt = within / gsz;
    }
    hOut = (int)(b / perHead);
    q0Out = (int)qt * BQ_RR6;
    const uint32_t rowIdx = (b % perHead) * (uint32_t)RR_RR6 + (uint32_t)(tidV >> 6);
    liveOut = (size_t)rowIdx < rows;
    rlOut = liveOut ? rowIdx : (uint32_t)(rows - 1);
  };

  auto issue = [&](int j0, uint32_t sOff, bool isTail) {
    uint32_t tidU;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidU));
    const int tidI = (int)tidU, rgI = tidI >> 6, trI = tidI & 63;
    int hI, q0I; uint32_t rlI; bool liveI;
    decodeBlock(tidI, hI, q0I, rlI, liveI);
    (void)liveI;

    const int bQi0 = tidI >> 3, bC8 = tidI & 7;
    const uint32_t bDst0 = sOff + bSwz(bQi0, bC8);
    const bool bCok = !isTail || (j0 + bC8 * 8 < n);
    const bool ok0 = ((q0I + bQi0) < n) && bCok;
    const bool ok1 = ((q0I + bQi0 + 48) < n) && bCok;
    const half* bBase0 = bias + ((size_t)hI * (size_t)n + (size_t)(ok0 ? (q0I + bQi0) : 0)) * (size_t)biasStride + bC8 * 8 + j0;
    const half* bBase1 = bias + ((size_t)hI * (size_t)n + (size_t)(ok1 ? (q0I + bQi0 + 48) : 0)) * (size_t)biasStride + bC8 * 8 + j0;
    cpAsync16u(bDst0,        ok0 ? bBase0 : bias, ok0);
    cpAsync16u(bDst0 + 6144, ok1 ? bBase1 : bias, ok1);
    if (tidI < 256) {
      const bool ok2 = ((q0I + bQi0 + 96) < n) && bCok;
      const half* bBase2 = bias + ((size_t)hI * (size_t)n + (size_t)(ok2 ? (q0I + bQi0 + 96) : 0)) * (size_t)biasStride + bC8 * 8 + j0;
      cpAsync16u(bDst0 + 12288, ok2 ? bBase2 : bias, ok2);
    }

    const int kR0 = trI >> 1;
    const uint32_t kDst0 = sOff + (uint32_t)(BSZ + rgI * (KT + VT)) + kOff(kR0, trI & 1);
    const uint8_t* ks = K8 + (((size_t)rlI * (size_t)n + (size_t)(j0 + kR0)) * (size_t)W) + hI * D + (trI & 1) * 16;
    const bool kOk0 = !isTail || (j0 + kR0 < n);
    const bool kOk1 = !isTail || (j0 + kR0 + 32 < n);
    cpAsync16u(kDst0,        kOk0 ? ks : K8,            kOk0);
    cpAsync16u(kDst0 + 1024, kOk1 ? (ks + 32 * W) : K8, kOk1);

    const uint32_t vDst0 = sOff + (uint32_t)(BSZ + rgI * (KT + VT) + KT) + vOff(trI >> 2, trI & 3);
    const uint8_t* vs = Vt8 + ((((size_t)rlI * HEADS + (size_t)hI) * (size_t)D + (size_t)(trI >> 2)) * (size_t)NK) + j0 + (trI & 3) * 16;
    cpAsync16u(vDst0,        vs,                           true);
    cpAsync16u(vDst0 + 1024, vs + (size_t)16 * (size_t)NK, true);
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  issue(0, smemBase, tiles == 1);

  uint32_t qa[MT][4];
  {
    const int tid0 = (int)threadIdx.x, lane0 = tid0 & 31, wq0 = (tid0 >> 5) & 1, g0 = lane0 >> 2, tig0 = lane0 & 3;
    int h0, q00; uint32_t rl0; bool live0;
    decodeBlock(tid0, h0, q00, rl0, live0);
    (void)live0;
    const uint8_t* qBase = reinterpret_cast<const uint8_t*>(qkvg + ((size_t)rl0 * (size_t)n) * (size_t)(4 * W)) + h0 * D;
    constexpr size_t strideQ = (size_t)(4 * W) * 2;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q00 + (wq0 * MT + mt) * 16 + g0, i1 = i0 + 8;
      qa[mt][0] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * strideQ + 4 * tig0) : 0u;
      qa[mt][1] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * strideQ + 4 * tig0) : 0u;
      qa[mt][2] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * strideQ + 16 + 4 * tig0) : 0u;
      qa[mt][3] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * strideQ + 16 + 4 * tig0) : 0u;
    }
  }

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  uint32_t mxH[MT] = {0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u};

  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    const bool isLast = (tile == tiles - 1);
    cpWait<0>();
    __syncthreads();
    if (!isLast) {
      issue((tile + 1) * BK, smemBase + (uint32_t)((st ^ 1) * STAGE), tile + 2 >= tiles);
    }
    uint32_t tidL;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    const int lnL = (int)(tidL & 31u), rgL = (int)(tidL >> 6), wpL = (int)((tidL >> 5) & 1u);
    const int qm = lnL >> 3, l7 = lnL & 7, tigL = lnL & 3;
    const int bRowL = l7 + ((lnL >> 3) & 1) * 8, bCAdd = lnL >> 4;
    const uint32_t sOff = smemBase + (uint32_t)(st * STAGE);
    const uint32_t bRowBase = sOff + (uint32_t)((wpL * 64 + bRowL) * 128);
    const uint32_t kLdBase  = sOff + (uint32_t)(BSZ + rgL * (KT + VT)) + kOff((qm >> 1) * 8 + l7, qm & 1);
    const uint32_t vLdBase0 = sOff + (uint32_t)(BSZ + rgL * (KT + VT) + KT) + vOff((qm >> 1) * 8 + l7, qm & 1);
    const uint32_t vLdBase1 = sOff + (uint32_t)(BSZ + rgL * (KT + VT) + KT) + vOff((qm >> 1) * 8 + l7, 2 + (qm & 1));

    // Process 1 mt tile at a time (sh[8][2] = 16 regs) -> <=168 regs, 0 B stack / 0 B spills!
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      if (mt > 0) asm volatile("" ::: "memory");
      uint32_t sh[8][2];
      const uint32_t rOff = bRowBase + (uint32_t)(mt * 16 * 128);
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4], kb[4];
        ldsm4u(r4, rOff + (uint32_t)(((nt + bCAdd) ^ l7) << 4));
        ldsm4u(kb, kLdBase + (uint32_t)(nt * 8 * D));
        sh[nt][0] = r4[0]; sh[nt][1] = r4[1]; sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
        mma8h(sh[nt],     qa[mt], kb[0], kb[1]);
        mma8h(sh[nt + 1], qa[mt], kb[2], kb[3]);
      }
      if (__builtin_expect(isLast, 0)) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = tile * BK + nt * 8 + tigL * 2;
          if (jg >= n) {
            sh[nt][0] = (sh[nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[nt][1] = (sh[nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
          if (jg + 1 >= n) {
            sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }

      uint32_t x0 = sh[0][0], x1 = sh[0][1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = hmax2u(x0, sh[nt][0]); x1 = hmax2u(x1, sh[nt][1]); }
      uint32_t bm = asU32(__hmax2(asH2(__byte_perm(x0, x1, 0x5410u)),
                                  asH2(__byte_perm(x0, x1, 0x7632u))));
      bool doFull = true;
      if constexpr (SPEC) {
        const float2 mf0 = __half22float2(asH2(mxH[mt]));
        const uint32_t thr = asU32(__halves2half2(__float2half_rd(mf0.x + 0.5f), __float2half_rd(mf0.y + 0.5f)));
        const bool over = (tile == 0) || (asU32(__hgt2(asH2(bm), asH2(thr))) != 0u);
        doFull = (__any_sync(~0u, over) != 0);
      }
      if (doFull) {
        bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 1))));
        bm = asU32(__hmax2(asH2(bm), asH2(__shfl_xor_sync(~0u, bm, 2))));
        const uint32_t nm = asU32(__hmax2(asH2(mxH[mt]), asH2(bm)));
        const float2 mf = __half22float2(asH2(mxH[mt])), nf = __half22float2(asH2(nm));
        const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
        mxH[mt] = nm;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
        lsum[mt][0] *= c0; lsum[mt][1] *= c1;
      }

      const uint32_t hnPair = asU32(__hsub2(asH2(mxH[mt]), asH2(0x48004800u)));
      const __half2 hn0 = asH2(__byte_perm(hnPair, hnPair, 0x1010u));
      const __half2 hn1 = asH2(__byte_perm(hnPair, hnPair, 0x3232u));
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        auto e = [&](int nt, int hr) {
          __half2 d = __hsub2(asH2(sh[nt][hr]), hr ? hn1 : hn0);
          return e4m3x2(ex2h2(asU32(d)));
        };
        uint32_t pa[4];
        pa[0] = e(4 * t, 0)     | (e(4 * t + 1, 0) << 16);
        pa[1] = e(4 * t, 1)     | (e(4 * t + 1, 1) << 16);
        pa[2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        mma8f_lsum(lsum[mt][0], lsum[mt][1], pa, 0x38383838u, 0x38383838u);
        const uint32_t vBase = (t == 0) ? vLdBase0 : vLdBase1;
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          uint32_t vb[4];
          ldsm4u(vb, vBase + (uint32_t)(et * 8 * BK));
          mma8f(o[mt][et],     pa, vb[0], vb[1]);
          mma8f(o[mt][et + 1], pa, vb[2], vb[3]);
        }
      }
      asm volatile("" : "+f"(lsum[mt][0]), "+f"(o[mt][0][0]), "+f"(o[mt][3][3]) :: "memory");
    }
  }

  __syncthreads();
  const int tidE = (int)threadIdx.x, laneE = tidE & 31, warpE = tidE >> 5;
  const int gE = laneE >> 2, tigE = laneE & 3, wqE = warpE & 1;
  int hE, q0E; uint32_t rlE; bool liveE;
  decodeBlock(tidE, hE, q0E, rlE, liveE);
  if (!liveE) return;
  uint8_t* Os = smem + (size_t)warpE * (16 * 64);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float l0 = lsum[mt][0], l1 = lsum[mt][1];
    const int sw0 = (gE >> 1) & 3, sw1 = ((gE + 8) >> 1) & 3;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const half2 z0 = __floats2half2_rn(o[mt][et][0] / l0, o[mt][et][1] / l0);
      const half2 z1 = __floats2half2_rn(o[mt][et][2] / l1, o[mt][et][3] / l1);
      *reinterpret_cast<uint32_t*>(Os + gE * 64 + ((et ^ sw0) << 4) + tigE * 4)       = *reinterpret_cast<const uint32_t*>(&z0);
      *reinterpret_cast<uint32_t*>(Os + (gE + 8) * 64 + ((et ^ sw1) << 4) + tigE * 4) = *reinterpret_cast<const uint32_t*>(&z1);
    }
    __syncwarp();
#pragma unroll
    for (int u = laneE; u < 64; u += 32) {
      const int r = u >> 2, c = u & 3, i = q0E + (wqE * MT + mt) * 16 + r;
      if (i < n) {
        *reinterpret_cast<uint4*>(out + ((size_t)rlE * (size_t)n + (size_t)i) * (size_t)W + hE * D + c * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
      }
    }
    __syncwarp();
  }
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out;
  (void)n; (void)NK; (void)heads; (void)rows; (void)sw;
#endif
}

bool readyRR6(int cc) {
  if (cc != 120 && cc != 121) return false;
  RelaxedCaptureGuard guard;
  if (!guard.active) return false;
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const int devCc = major * 10 + minor;
  if (devCc != 120 && devCc != 121) return false;
  if ((size_t)maxSmem < SMEM_RR6) return false;
  if constexpr (RR6_AUTO) {
    if (cc != 120 || devCc != 120) return false;
    int sms = 0;
    if (!af2grid12::checked(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)) ||
        (sms != 188 && sms != 170)) return false;
  }
  cudaFuncAttributes attr{};
  if (!af2grid12::checked(cudaFuncGetAttributes(&attr, af2Flash8_RR6ProbeK)) ||
      attr.maxThreadsPerBlock != 32 || (attr.ptxVersion != 120 && attr.ptxVersion != 121)) return false;
  if (cudaFuncSetAttribute(af2Flash8_RR6K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_RR6) != cudaSuccess ||
      cudaFuncSetAttribute(af2Flash8_RR6K<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_RR6) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

void launchRR6(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
               const half* bias, int biasStride, half* out,
               int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) {
  LaunchGrid g{};
  if (!computeGrid(n, heads, rows, BQ_RR6, g, RR_RR6)) return;
  const dim3 grid(g.x, g.y);
  // The optional swizzle flattens the grid into a uint32_t.
  if ((uint64_t)g.x * g.y > UINT32_MAX) sw = 0;
  if (spec) {
    af2Flash8_RR6K<true><<<grid, WARPS_RR6 * RR_RR6 * 32, SMEM_RR6, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw);
  } else {
    af2Flash8_RR6K<false><<<grid, WARPS_RR6 * RR_RR6 * 32, SMEM_RR6, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, sw);
  }
}
#endif

}  // namespace af2flash8
#endif
