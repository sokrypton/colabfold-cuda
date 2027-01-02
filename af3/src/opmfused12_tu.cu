// opmfused12_tu.cu - GeForce Blackwell (sm_120 / sm_120a) Single-Kernel Fused Outer Product Mean (OPM, O=32, C=128).
//   1) opmFusedMx8K (`default` & `--fp8 --approx`): sm_120a kind::mxf8f6f4 (e4m3 + ue8m0/32, native f32 accum), 83.8 KB SMEM
//   2) opmFusedH16K (`--no-fp8 --approx`):          pow2-prescaled HMMA.F16 contraction + f16.f32 out proj, 99.9 KB SMEM
// Eliminates intermediate P[bi][32][n][32] GDDR7 traffic (~7x DRAM reduction) and opm.Pt/Pp/X scratch.
// Guarded strictly by __CUDA_ARCH_FEAT_SM120_ALL / __CUDA_ARCH__ >= 900 so 7-arch builds (sm_75..121) stay 100% clean.
// Zero stack frame / zero register spills / zero CALL.ABS on every kernel.
#include "opmfused12.h"
#if LF_OPM_FUSED_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <type_traits>
#if LF_OPM_FUSED_WIDE_SM12
#include <mutex>
#endif
#include "pair16.h"
#include "tu_common.cuh"

namespace opm12 {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define OPM12_MX8_DEV 1
static __global__ void __launch_bounds__(32) opm12Mx8ProbeK() {}
#else
#define OPM12_MX8_DEV 0
static __global__ void opm12Mx8ProbeK() {}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define OPM12_TMA_DEV 1
static __global__ void __launch_bounds__(32) opm12H16ProbeK() {}
#else
#define OPM12_TMA_DEV 0
static __global__ void opm12H16ProbeK() {}
#endif

__device__ __forceinline__ uint32_t ue8m0OfU(uint32_t u) {
  const int code = (int)((u + 0x1FFFFFu) >> 23) - 8;
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  return ue8m0OfU(__float_as_uint(amax) & 0x7FFFFFFFu);
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23; float f; memcpy(&f, &b, 4); return f;
}
// Exact bijection within each 32-element e-block: physical kp in 0..31 -> logical e in 0..31.
// Matches m16n8k16/m16n8k32 contraction accumulator thread layout so accP writes straight to sP with zero shuffles.
__device__ __forceinline__ int permE(int kp) {
  return ((kp & 6) << 2) + ((kp >> 3) << 1) + (kp & 1);
}

#if OPM12_TMA_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D;\n bra L;\n D:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
#ifndef LF_OPM12_TMA_CTA
#define LF_OPM12_TMA_CTA 1
#endif
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  // The CTA destination needs PTX 8.6. This helper also builds for Hopper.
#if LF_OPM12_TMA_CTA && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
#else
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
#endif
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816_f32(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_f16(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
#if OPM12_MX8_DEV
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
#endif

// =================================================================================================
// 1. Pack L, R [S][n][32] f16 -> transposed TMA layouts (MXFP8 or prescaled f16)
//      Lt [nI*512][Sp]: rL = (ib*4 + cb)*128 + i_loc*8 + c_loc
//      Rt [nJ*128][Sp]: rR = jb*128 + j_loc*32 + e
// =================================================================================================
__global__ void __launch_bounds__(256)
opmPackLRMx8K(const half* __restrict__ L, const half* __restrict__ R,
              uint8_t* __restrict__ Lt8, uint32_t* __restrict__ sfL,
              uint8_t* __restrict__ Rt8, uint32_t* __restrict__ sfR,
              int n, int S, int Sp, int nI, int nJ, unsigned* __restrict__ ovf) {
#if OPM12_MX8_DEV
  __shared__ __align__(16) uint32_t sm[2][128][17]; // 68 B/row = 17 banks (1-way XOR swizzle, 4x u32 stores)
  const int tok = (int)blockIdx.x, kb = (int)blockIdx.y;
  const int s0 = kb * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int side = warp >> 2, wloc = warp & 3;
  const int nLrows = nI * 512, nRrows = nJ * 128;

  if (tok >= n) {
    const int ib = tok >> 4, il = tok & 15;
    const int jb = tok >> 2, jl = tok & 3;
    if (side == 0 && ib < nI) {
      for (int c = wloc; c < 32; c += 4) {
        const size_t rL = (size_t)(ib * 4 + (c >> 3)) * 128 + il * 8 + (c & 7);
        *reinterpret_cast<uint32_t*>(Lt8 + rL * Sp + s0 + lane * 4) = 0u;
        if (lane == 0) sfL[(size_t)kb * nLrows + rL] = 0x7F7F7F7Fu;
      }
    } else if (side == 1 && jb < nJ) {
      for (int e = wloc; e < 32; e += 4) {
        const size_t rR = (size_t)jb * 128 + jl * 32 + e;
        *reinterpret_cast<uint32_t*>(Rt8 + rR * Sp + s0 + lane * 4) = 0u;
        if (lane == 0) sfR[(size_t)kb * nRrows + rR] = 0x7F7F7F7Fu;
      }
    }
    return;
  }

  const int ltid = tid & 127;
  const half* srcBase = (side == 0 ? L : R) + (size_t)tok * 32;
  const size_t sStride = (size_t)n * 32;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = ltid + i * 128;
    const int sr = idx >> 2, c8 = (idx & 3) * 8;
    const int s = s0 + sr;
    const uint4 v = (s < S) ? *reinterpret_cast<const uint4*>(srcBase + (size_t)s * sStride + c8)
                            : make_uint4(0u, 0u, 0u, 0u);
    const int q = (sr >> 5) & 3, cb = c8 >> 1;
    sm[side][sr][(cb + 0) ^ q] = v.x; sm[side][sr][(cb + 1) ^ q] = v.y;
    sm[side][sr][(cb + 2) ^ q] = v.z; sm[side][sr][(cb + 3) ^ q] = v.w;
  }
  __syncthreads();

  const int ib = tok >> 4, il = tok & 15;
  const int jb = tok >> 2, jl = tok & 3;
  bool bad = false;
  const int swq = (lane >> 3) & 3;
#pragma unroll
  for (int ch = wloc; ch < 32; ch += 4) {
    const int col2 = (ch >> 1) ^ swq, sub = ch & 1;
    const float f0 = __half2float(reinterpret_cast<const half*>(&sm[side][lane * 4 + 0][col2])[sub]);
    const float f1 = __half2float(reinterpret_cast<const half*>(&sm[side][lane * 4 + 1][col2])[sub]);
    const float f2 = __half2float(reinterpret_cast<const half*>(&sm[side][lane * 4 + 2][col2])[sub]);
    const float f3 = __half2float(reinterpret_cast<const half*>(&sm[side][lane * 4 + 3][col2])[sub]);
    uint32_t um = max(max(__float_as_uint(f0) & 0x7FFFFFFFu, __float_as_uint(f1) & 0x7FFFFFFFu),
                      max(__float_as_uint(f2) & 0x7FFFFFFFu, __float_as_uint(f3) & 0x7FFFFFFFu));
    bad |= (um >= 0x7F800000u);
    um = max(um, __shfl_xor_sync(~0u, um, 1));
    um = max(um, __shfl_xor_sync(~0u, um, 2));
    um = max(um, __shfl_xor_sync(~0u, um, 4));
    const uint32_t code = ue8m0OfU(um);
    const float inv = ue8m0Inv(code);
    const uint32_t q = e4x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
    const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
    if (side == 0) {
      const size_t rL = (size_t)(ib * 4 + (ch >> 3)) * 128 + il * 8 + (ch & 7);
      *reinterpret_cast<uint32_t*>(Lt8 + rL * Sp + s0 + lane * 4) = q;
      if (lane == 0) sfL[(size_t)kb * nLrows + rL] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    } else {
      const size_t rR = (size_t)jb * 128 + jl * 32 + ch;
      *reinterpret_cast<uint32_t*>(Rt8 + rR * Sp + s0 + lane * 4) = q;
      if (lane == 0) sfR[(size_t)kb * nRrows + rR] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)L; (void)R; (void)Lt8; (void)sfL; (void)Rt8; (void)sfR; (void)n; (void)S; (void)Sp; (void)nI; (void)nJ; (void)ovf;
#endif
}

__global__ void __launch_bounds__(256)
opmPackLRH16K(const half* __restrict__ L, const half* __restrict__ R,
              half* __restrict__ Lt16, half* __restrict__ Rt16,
              int n, int S, int Sp16, int nI, int nJ, float scL, float scR) {
#if OPM12_TMA_DEV
  __shared__ __align__(16) half sm[2][64][40];                                         // 80 B/row = 16B aligned for uint4
  const int tok = (int)blockIdx.x, sb = (int)blockIdx.y;
  const int s0 = sb * 64;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int side = warp >> 2, wloc = warp & 3;
  const int ib = tok >> 4, il = tok & 15;
  const int jb = tok >> 2, jl = tok & 3;
  if (tok >= n) {
    if (side == 0 && ib < nI) {
      for (int c = wloc; c < 32; c += 4) {
        const size_t rL = (size_t)(ib * 4 + (c >> 3)) * 128 + il * 8 + (c & 7);
        if (s0 + lane * 2 < Sp16) *reinterpret_cast<uint32_t*>(Lt16 + rL * Sp16 + s0 + lane * 2) = 0u;
      }
    } else if (side == 1 && jb < nJ) {
      for (int e = wloc; e < 32; e += 4) {
        const size_t rR = (size_t)jb * 128 + jl * 32 + e;
        if (s0 + lane * 2 < Sp16) *reinterpret_cast<uint32_t*>(Rt16 + rR * Sp16 + s0 + lane * 2) = 0u;
      }
    }
    return;
  }
  const int ltid = tid & 127;
  const half* srcBase = (side == 0 ? L : R) + (size_t)tok * 32;
  const size_t sStride = (size_t)n * 32;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = ltid + i * 128;
    const int sr = idx >> 2, c8 = (idx & 3) * 8;
    const int s = s0 + sr;
    const uint4 v = (s < S) ? *reinterpret_cast<const uint4*>(srcBase + (size_t)s * sStride + c8)
                            : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sm[side][sr][c8]) = v;
  }
  __syncthreads();
  const float sc = side == 0 ? scL : scR;
  if (s0 + lane * 2 < Sp16) {
#pragma unroll
    for (int ch = wloc; ch < 32; ch += 4) {
      const __half2 h2 = __floats2half2_rn(__half2float(sm[side][lane * 2][ch]) * sc,
                                           __half2float(sm[side][lane * 2 + 1][ch]) * sc);
      if (side == 0) {
        const size_t rL = (size_t)(ib * 4 + (ch >> 3)) * 128 + il * 8 + (ch & 7);
        *reinterpret_cast<__half2*>(Lt16 + rL * Sp16 + s0 + lane * 2) = h2;
      } else {
        const size_t rR = (size_t)jb * 128 + jl * 32 + ch;
        *reinterpret_cast<__half2*>(Rt16 + rR * Sp16 + s0 + lane * 2) = h2;
      }
    }
  }
#else
  (void)L; (void)R; (void)Lt16; (void)Rt16; (void)n; (void)S; (void)Sp16; (void)nI; (void)nJ; (void)scL; (void)scR;
#endif
}

// One-time W_out [1024][128] f16 -> w8 [128][1024] e4m3 (permuted e-order within each 32-block) + sfW [8][128] uint32.
__global__ void __launch_bounds__(256)
quantOpmOutWMx8K(const half* __restrict__ wOut, uint8_t* __restrict__ w8, uint32_t* __restrict__ sfW, unsigned* __restrict__ ovf) {
#if OPM12_MX8_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 128 * 8) return;
  const int col = idx >> 3, kb = idx & 7;
  uint32_t word = 0u;
  for (int sub = 0; sub < 4; ++sub) {
    const int c = kb * 4 + sub;
    // Unsigned half magnitudes sort Inf/NaN above every finite value, even in cached packs.
    uint32_t peak = 0;
    for (int e = 0; e < 32; ++e)
      peak = max(peak, (uint32_t)__half_as_ushort(wOut[(size_t)(c * 32 + e) * 128 + col]) & 0x7fffu);
    const bool nf = peak >= 0x7c00u;
    if (nf && ovf) atomicExch(ovf, 1u);
    const uint32_t code = nf ? 0xffu : ue8m0Of(__half2float(__ushort_as_half((unsigned short)peak)));
    const float inv = nf ? __uint_as_float(0x7fc00000u) : ue8m0Inv(code);
    for (int kp = 0; kp < 32; ++kp) {
      const int e = permE(kp);
      w8[(size_t)col * 1024 + c * 32 + kp] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(wOut[(size_t)(c * 32 + e) * 128 + col]) * inv,
                                         __NV_SATFINITE, __NV_E4M3);
    }
    word |= code << (8 * sub);
  }
  sfW[(size_t)kb * 128 + col] = word;
#else
  (void)wOut; (void)w8; (void)sfW; (void)ovf;
#endif
}

// One-time W_out [1024][128] f16 -> w16 [128][1024] f16 (permuted e-order within each 32-block).
__global__ void __launch_bounds__(256)
packOpmOutWH16K(const half* __restrict__ wOut, half* __restrict__ w16) {
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= 128 * 1024) return;
  const int col = idx >> 10, k = idx & 1023;
  const int c = k >> 5, kp = k & 31, e = permE(kp);
  w16[idx] = wOut[(size_t)(c * 32 + e) * 128 + col];
}

// =================================================================================================
// 2. Single-Kernel Fused MXFP8 OPM (`opmFusedMx8K`, sm_120a)
//    BI=16, BJ=4 (64 pairs/CTA), BC=8 (cb=0..3), 8 warps (256 threads), 1 CTA/SM.
//    +64 B slab stagger on sP (4160 B/slab) eliminates 100% of sP uint2 store bank conflicts!
//    cb+1 L,R TMA prefetch overlaps with cb Output Projection (disjoint sLR / sP / sW).
// =================================================================================================
// NCB blocks of eight c channels are contracted together: with two, the right operand is read twice a tile instead of four times
// (a quarter fewer bytes for the same products) and the block changes phase half as often.
constexpr int MX_ST_W = 2;
constexpr int MX_LR_B = 128 * 64;
constexpr int MX_SLAB_P = 64 * 64 + 64;                                               //  4,160 B (+64B stagger)
constexpr int MX_W_STG = 128 * 64;                                                    //  8,192 B
template <int NCB> struct MxLay {
  static constexpr int ST_LR = NCB == 2 ? 2 : 3;
  static constexpr int LR_A = NCB * 128 * 64, LR_STG = LR_A + MX_LR_B;                  // 16,384 / 24,576 B
  static constexpr size_t OFF_P    = ST_LR * LR_STG;
  static constexpr size_t OFF_W    = (OFF_P + 4 * NCB * MX_SLAB_P + 511) & ~(size_t)511;   // 512B aligned for TMA SWIZZLE_64B
  static constexpr size_t OFF_SFP  = OFF_W + MX_ST_W * MX_W_STG;
  static constexpr size_t OFF_BIAS = OFF_SFP + 512 * NCB;
  static constexpr size_t OFF_BAR  = OFF_BIAS + 512;
  static constexpr size_t SMEM     = 512 + OFF_BAR + (2 * ST_LR + 2 * MX_ST_W) * 8;     // 84,048 / 100,928 B
};
static_assert(MxLay<1>::SMEM == MX_SMEM && MxLay<2>::SMEM <= 101376, "opmFusedMx8K smem layout");

template <class PT, bool AFTER, int NCB = 1, int GRP = 8>
__global__ void __launch_bounds__(256, 1)
opmFusedMx8K(const __grid_constant__ CUtensorMap tmL, const __grid_constant__ CUtensorMap tmR,
             const __grid_constant__ CUtensorMap tmW,
             const uint32_t* __restrict__ sfL, const uint32_t* __restrict__ sfR, const uint32_t* __restrict__ sfW,
             const float* __restrict__ bias, const float* __restrict__ norm,
             float* __restrict__ pair, float* __restrict__ keep,
             int n, int Sp, int nI, int nJ, unsigned* __restrict__ ovf) {
#if OPM12_MX8_DEV
  extern __shared__ __align__(1024) uint8_t smraw[];
  using Y = MxLay<NCB>;
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sb = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sb + (uint32_t)Y::OFF_BAR;
  const uint32_t lrFull = bars, lrEmpty = bars + 8 * Y::ST_LR;
  const uint32_t wFull = lrEmpty + 8 * Y::ST_LR, wEmpty = wFull + 8 * MX_ST_W;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * nJ;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int iStart = grpId * GRP, iSpan = min(GRP, nI - iStart);
  const int ib = iStart + (grpRem % iSpan), jb = grpRem / iSpan;
  const int i0 = ib * 16, j0 = jb * 4;
  const int nk = Sp >> 6, nk128 = Sp >> 7;
  const int nLrows = nI * 512, nRrows = nJ * 128;

  float* sBias = reinterpret_cast<float*>(sg + Y::OFF_BIAS);
  if (tid < 128) sBias[tid] = bias[tid];
  if (tid == 0) {
    for (int s = 0; s < Y::ST_LR; ++s) { mb_init(lrFull + 8 * s, 1); mb_init(lrEmpty + 8 * s, 8); }
    for (int s = 0; s < MX_ST_W; ++s)  { mb_init(wFull + 8 * s, 1);  mb_init(wEmpty + 8 * s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int wmC = warp >> 1, wnC = warp & 1;                             // 4x2 warps for contraction
  const int wmY = warp >> 2, wnY = warp & 3;                             // 2x4 warps for output projection

  float accY[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) accY[i][j][0] = accY[i][j][1] = accY[i][j][2] = accY[i][j][3] = 0.f;

  auto off64A = [&](int rowBase, int mt, int kk) -> uint32_t {
    const int row = rowBase + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto off64B = [&](int rowBase, int np, int kk) -> uint32_t {
    const int row = rowBase + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  int uLR = 0, uW = 0;
  auto issueLR = [&](int slot, int lRow0, int ks) {
    const uint32_t st = sb + (uint32_t)(slot * Y::LR_STG);
    const uint32_t fb = lrFull + (uint32_t)(8 * slot);
    mb_expect(fb, Y::LR_STG);
    tma2(st, &tmL, fb, ks * 64, lRow0);
    tma2(st + Y::LR_A, &tmR, fb, ks * 64, jb * 128);
  };
  auto issueW = [&](int slot, int kOff) {
    const uint32_t st = sb + (uint32_t)(Y::OFF_W + slot * MX_W_STG);
    const uint32_t fb = wFull + (uint32_t)(8 * slot);
    mb_expect(fb, MX_W_STG);
    tma2(st, &tmW, fb, kOff, 0);
  };

  // Prefetch cb=0 L,R stages before loop; cb=1..3 L,R are overlapped with cb-1 Output Projection!
  if (tid == 0) {
    const int lRow0 = (ib * 4) * 128;
#pragma unroll
    for (int p = 0; p < Y::ST_LR; ++p) {
      if (p < nk) issueLR(p, lRow0, p);
    }
  }

  uint8_t* sP = sg + Y::OFF_P;
  uint8_t* sSfP = sg + Y::OFF_SFP;
  bool bad = false;

  for (int cb = 0; cb < 4; cb += NCB) {
    const int lRow0 = (ib * 4 + cb) * 128;
    uint32_t sA[2 * NCB], sB[8], sA_nxt[2 * NCB], sB_nxt[8];
    const int rA0 = lRow0 + wmC * 32 * NCB + g + ((lane & 1) << 3);
    const int rB0 = jb * 128 + wnC * 64 + g;
    auto loadLRsf = [&](int kb, uint32_t* dA, uint32_t* dB) {
      const uint32_t* pA = sfL + (size_t)kb * nLrows + rA0;
      const uint32_t* pB = sfR + (size_t)kb * nRrows + rB0;

#pragma unroll
      for (int mt = 0; mt < 2 * NCB; ++mt) dA[mt] = __ldg(pA + mt * 16);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) dB[nt] = __ldg(pB + nt * 8);
    };
    loadLRsf(0, sA, sB);
    if (NCB == 1 && 1 < nk128) loadLRsf(1, sA_nxt, sB_nxt);

    float accP[2 * NCB][8][4];
#pragma unroll
    for (int i = 0; i < 2 * NCB; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) accP[i][j][0] = accP[i][j][1] = accP[i][j][2] = accP[i][j][3] = 0.f;

    // 1) Contraction loop over S (128x128xSp MXFP8)
    for (int ks = 0; ks < nk; ++ks) {
      const int idx = uLR + ks, slot = idx % Y::ST_LR;
      if (tid == 0 && ks >= 1 && ks - 1 + Y::ST_LR < nk) {
        const int prevIdx = idx - 1, nxtSlot = prevIdx % Y::ST_LR;
        mb_wait(lrEmpty + 8 * nxtSlot, (uint32_t)((prevIdx / Y::ST_LR) & 1));
        issueLR(nxtSlot, lRow0, ks - 1 + Y::ST_LR);
      }
      __syncwarp();
      mb_wait(lrFull + 8 * slot, (uint32_t)((idx / Y::ST_LR) & 1));
      const uint32_t aT = sb + (uint32_t)(slot * Y::LR_STG), bT = aT + Y::LR_A;

      if constexpr (NCB == 2) {
        // (one k-half's operands at a time: both together are 64 registers, and the kernel spills)
        auto half32 = [&](auto bid, int kk) {
          uint32_t a[4][4], b[8][2];
#pragma unroll
          for (int np = 0; np < 8; np += 2) {
            uint32_t r[4]; ldsm4(r, bT + off64B(wnC * 64, np, kk));
            b[np][0] = r[0]; b[np][1] = r[1]; b[np + 1][0] = r[2]; b[np + 1][1] = r[3];
          }
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) ldsm4(a[mt], aT + off64A(wmC * 64, mt, kk));
#pragma unroll
          for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) mx8<decltype(bid)::value>(accP[mt][nt], a[mt], b[nt][0], b[nt][1], sA[mt], sB[nt]);
        };
        if ((ks & 1) == 0) { half32(std::integral_constant<int, 0>{}, 0); half32(std::integral_constant<int, 1>{}, 1); }
        else               { half32(std::integral_constant<int, 2>{}, 0); half32(std::integral_constant<int, 3>{}, 1); }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) mb_arrive(lrEmpty + 8 * slot);
        if ((ks & 1) == 1 && ks + 1 < nk) loadLRsf((ks + 1) >> 1, sA, sB);
        continue;
      }
      uint32_t aReg[2][2][4], bReg[2][8][2];
#pragma unroll
      for (int np = 0; np < 8; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + off64B(wnC * 64, np, 0));
        bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm4(aReg[0][mt], aT + off64A(wmC * 32, mt, 0));
#pragma unroll
      for (int np = 0; np < 8; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + off64B(wnC * 64, np, 1));
        bReg[1][np][0] = r[0]; bReg[1][np][1] = r[1]; bReg[1][np + 1][0] = r[2]; bReg[1][np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) ldsm4(aReg[1][mt], aT + off64A(wmC * 32, mt, 1));

      if ((ks & 1) == 0) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            mx8<0>(accP[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1], sA[mt], sB[nt]);
            mx8<1>(accP[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1], sA[mt], sB[nt]);
          }
      } else {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            mx8<2>(accP[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1], sA[mt], sB[nt]);
            mx8<3>(accP[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1], sA[mt], sB[nt]);
          }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(lrEmpty + 8 * slot);
      if ((ks & 1) == 1) {
        const int nextKb = (ks >> 1) + 1;
        if (nextKb < nk128) {

#pragma unroll
          for (int mt = 0; mt < 2; ++mt) sA[mt] = sA_nxt[mt];
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) sB[nt] = sB_nxt[nt];
          if (nextKb + 1 < nk128) loadLRsf(nextKb + 1, sA_nxt, sB_nxt);
        }
      }
    }
    uLR += nk;

    // 2) Register-direct MXFP8 quant of accP -> conflict-free staggered sP (4160 B/slab) while prefetching W_out
    if (tid == 0) {
#pragma unroll
      for (int p = 0; p < MX_ST_W; ++p) {
        const int idx = uW + p, slot = idx % MX_ST_W;
        if (idx >= MX_ST_W) mb_wait(wEmpty + 8 * slot, (uint32_t)(((idx / MX_ST_W) - 1) & 1));
        issueW(slot, cb * 256 + p * 64);
      }
    }
    __syncwarp();
    const int slP = g >> 1, k64P = (g & 1) * 32 + t * 8, chP = k64P >> 4, sub8P = k64P & 15;
#pragma unroll
    for (int mt = 0; mt < 2 * NCB; ++mt) {
      const int row16 = wmC * 2 * NCB + mt, cbl = row16 >> 3;            // (rows of 16: eight a c block)
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int iLoc = (row16 & 7) * 2 + sub;
        const bool iOk = (i0 + iLoc) < n;
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          const int jLoc = wnC * 2 + jh;
          const int pairId = iLoc * 4 + jLoc;
          const float v0 = accP[mt][jh * 4 + 0][sub * 2 + 0], v1 = accP[mt][jh * 4 + 0][sub * 2 + 1];
          const float v2 = accP[mt][jh * 4 + 1][sub * 2 + 0], v3 = accP[mt][jh * 4 + 1][sub * 2 + 1];
          const float v4 = accP[mt][jh * 4 + 2][sub * 2 + 0], v5 = accP[mt][jh * 4 + 2][sub * 2 + 1];
          const float v6 = accP[mt][jh * 4 + 3][sub * 2 + 0], v7 = accP[mt][jh * 4 + 3][sub * 2 + 1];
          if (iOk && (j0 + jLoc) < n) {
            bad |= !(isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3) &&
                     isfinite(v4) && isfinite(v5) && isfinite(v6) && isfinite(v7));
          }
          float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                          fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
          const uint32_t code = ue8m0Of(m);
          const float inv = ue8m0Inv(code);
          const uint2 q2 = make_uint2(e4x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv),
                                      e4x4(v4 * inv, v5 * inv, v6 * inv, v7 * inv));
          const int swOff = (cbl * 4 + slP) * MX_SLAB_P + pairId * 64 + ((chP ^ ((pairId >> 1) & 3)) << 4) + sub8P;
          *reinterpret_cast<uint2*>(sP + swOff) = q2;
          if (t == 0) sSfP[(cbl * 64 + pairId) * 8 + g] = (uint8_t)code;
        }
      }
    }
    __syncthreads();

    // Overlap cb+1 L,R TMA prefetch with cb Output Projection (sLR is completely idle during Output Projection)
    if (tid == 0 && cb + NCB < 4) {
      const int nxtLRow0 = (ib * 4 + cb + NCB) * 128;
#pragma unroll
      for (int p = 0; p < Y::ST_LR; ++p) {
        if (p < nk) {
          const int idx = uLR + p, slot = idx % Y::ST_LR;
          if (idx >= Y::ST_LR) mb_wait(lrEmpty + 8 * slot, (uint32_t)(((idx / Y::ST_LR) - 1) & 1));
          issueLR(slot, nxtLRow0, p);
        }
      }
    }

    // 3) Output projection: accY[64x128] += sP[64x256] @ W_out[cb][128x256]^T
    const uint32_t* sSfP32 = reinterpret_cast<const uint32_t*>(sSfP);
    const int pRowBase = wmY * 32 + g + ((lane & 1) << 3);
    const int wColBase = wnY * 32 + g;
    for (int sl = 0; sl < 4 * NCB; ++sl) {
      const int idx = uW + sl, slot = idx % MX_ST_W;
      if (tid == 0 && sl >= 1 && sl - 1 + MX_ST_W < 4 * NCB) {
        const int prevIdx = idx - 1, nxtSlot = prevIdx % MX_ST_W;
        mb_wait(wEmpty + 8 * nxtSlot, (uint32_t)((prevIdx / MX_ST_W) & 1));
        issueW(nxtSlot, cb * 256 + (sl - 1 + MX_ST_W) * 64);
      }
      __syncwarp();
      mb_wait(wFull + 8 * slot, (uint32_t)((idx / MX_ST_W) & 1));
      const uint32_t pT = sb + (uint32_t)(Y::OFF_P + sl * MX_SLAB_P);
      const uint32_t wT = sb + (uint32_t)(Y::OFF_W + slot * MX_W_STG);
      const int kHalf = (sl >> 1) & 1, cbl = sl >> 2;
      const uint32_t sP0 = sSfP32[(cbl * 64 + pRowBase + 0) * 2 + kHalf];
      const uint32_t sP1 = sSfP32[(cbl * 64 + pRowBase + 16) * 2 + kHalf];
      const uint32_t* pSfW = sfW + (size_t)((cb + cbl) * 2 + kHalf) * 128 + wColBase;
      uint32_t sW[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) sW[nt] = __ldg(pSfW + nt * 8);

      uint32_t pReg[2][2][4], wReg[2][4][2];
#pragma unroll
      for (int np = 0; np < 4; np += 2) {
        uint32_t r[4]; ldsm4(r, wT + off64B(wnY * 32, np, 0));
        wReg[0][np][0] = r[0]; wReg[0][np][1] = r[1]; wReg[0][np + 1][0] = r[2]; wReg[0][np + 1][1] = r[3];
      }
      ldsm4(pReg[0][0], pT + off64A(wmY * 32, 0, 0));
      ldsm4(pReg[0][1], pT + off64A(wmY * 32, 1, 0));
#pragma unroll
      for (int np = 0; np < 4; np += 2) {
        uint32_t r[4]; ldsm4(r, wT + off64B(wnY * 32, np, 1));
        wReg[1][np][0] = r[0]; wReg[1][np][1] = r[1]; wReg[1][np + 1][0] = r[2]; wReg[1][np + 1][1] = r[3];
      }
      ldsm4(pReg[1][0], pT + off64A(wmY * 32, 0, 1));
      ldsm4(pReg[1][1], pT + off64A(wmY * 32, 1, 1));

      if ((sl & 1) == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          mx8<0>(accY[0][nt], pReg[0][0], wReg[0][nt][0], wReg[0][nt][1], sP0, sW[nt]);
          mx8<1>(accY[0][nt], pReg[1][0], wReg[1][nt][0], wReg[1][nt][1], sP0, sW[nt]);
          mx8<0>(accY[1][nt], pReg[0][1], wReg[0][nt][0], wReg[0][nt][1], sP1, sW[nt]);
          mx8<1>(accY[1][nt], pReg[1][1], wReg[1][nt][0], wReg[1][nt][1], sP1, sW[nt]);
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          mx8<2>(accY[0][nt], pReg[0][0], wReg[0][nt][0], wReg[0][nt][1], sP0, sW[nt]);
          mx8<3>(accY[0][nt], pReg[1][0], wReg[1][nt][0], wReg[1][nt][1], sP0, sW[nt]);
          mx8<2>(accY[1][nt], pReg[0][1], wReg[0][nt][0], wReg[0][nt][1], sP1, sW[nt]);
          mx8<3>(accY[1][nt], pReg[1][1], wReg[1][nt][0], wReg[1][nt][1], sP1, sW[nt]);
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(wEmpty + 8 * slot);
    }
    uW += 4 * NCB;
    if (cb + NCB < 4) __syncthreads();
  }

  // 4) Epilogue: 0-conflict XOR-swizzled SMEM staging (overlaid on sLR) + norm + bias + optional keep + pair RMW
  __syncthreads();
  constexpr int YLD = 32;
  float* Ys = reinterpret_cast<float*>(sg) + warp * 32 * YLD;
  const int c4 = (lane & 7) * 4;
  const int colBase = wnY * 32 + c4;
  const float4 b4 = *reinterpret_cast<const float4*>(sBias + colBase);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + (mt * 16 + g) * YLD + c)     = make_float2(accY[mt][e8][0], accY[mt][e8][1]);
      *reinterpret_cast<float2*>(Ys + (mt * 16 + g + 8) * YLD + c) = make_float2(accY[mt][e8][2], accY[mt][e8][3]);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rl = i * 4 + (lane >> 3);
    const int pairId = wmY * 32 + rl;
    const int pi = i0 + (pairId >> 2), pj = j0 + (pairId & 3);
    if (pi < n && pj < n) {
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * YLD + clSw);
      const size_t ij = (size_t)pi * n + pj;
      const float nv = __ldg(norm + ij);
      bad |= !isfinite(nv);
      float4 v;
      if constexpr (AFTER) {
        const float d = fmaxf(nv, 1.f);
        v = make_float4(a4.x / d + b4.x, a4.y / d + b4.y, a4.z / d + b4.z, a4.w / d + b4.w);
      } else {
        const float d = 1e-3f + nv;
        v = make_float4((b4.x + a4.x) / d, (b4.y + a4.y) / d, (b4.z + a4.z) / d, (b4.w + a4.w) / d);
      }
      bad |= !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
      const size_t at = ij * 128 + colBase;
      if (keep) *reinterpret_cast<float4*>(keep + at) = v;
      if constexpr (std::is_same_v<PT, float>) {
        float4 p4 = *reinterpret_cast<const float4*>(pair + at);
        p4.x += v.x; p4.y += v.y; p4.z += v.z; p4.w += v.w;
        *reinterpret_cast<float4*>(pair + at) = p4;
        bad |= !(isfinite(p4.x) && isfinite(p4.y) && isfinite(p4.z) && isfinite(p4.w));
      } else {
        uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const P16*>(pair) + at);
        const float2 lo = p2f(*reinterpret_cast<const P162*>(&w.x));
        const float2 hi = p2f(*reinterpret_cast<const P162*>(&w.y));
        const P162 nlo = f2p(lo.x + v.x, lo.y + v.y);
        const P162 nhi = f2p(hi.x + v.z, hi.y + v.w);
        memcpy(&w.x, &nlo, 4); memcpy(&w.y, &nhi, 4);
        *reinterpret_cast<uint2*>(reinterpret_cast<P16*>(pair) + at) = w;
        if constexpr (LF_PAIR_FP16) {
          bad |= (__vcmpeq2(w.x & 0x7C007C00u, 0x7C007C00u) != 0) |
                 (__vcmpeq2(w.y & 0x7C007C00u, 0x7C007C00u) != 0);
        } else {
          bad |= (((((w.x & 0x7f807f80u) + 0x00800080u) | ((w.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u) != 0);
        }
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmL; (void)tmR; (void)tmW; (void)sfL; (void)sfR; (void)sfW; (void)bias; (void)norm; (void)pair; (void)keep;
  (void)n; (void)Sp; (void)nI; (void)nJ; (void)ovf;
#endif
}

// =================================================================================================
// 3. Single-Kernel Fused HMMA.F16 OPM (`opmFusedH16K`, for `--no-fp8 --approx`)
//    Pow2-prescaled HMMA.F16 contraction (0x7C00 trap -> ovf) + exact f16.f32 output proj.
//    +64 B slab stagger on sP (4160 B/slab) eliminates 100% of sP uint4 store bank conflicts!
// =================================================================================================
constexpr int H16_ST_LR = 3, H16_ST_W = 2;
constexpr int H16_LR_A = 128 * 32 * 2, H16_LR_B = 128 * 32 * 2, H16_LR_STG = H16_LR_A + H16_LR_B; // 16,384 B
constexpr int H16_SLAB_P = 64 * 32 * 2 + 64;                                                        //  4,160 B (+64B stagger)
constexpr int H16_W_STG = 128 * 32 * 2;                                                             //  8,192 B
constexpr size_t H16_OFF_LR   = 0;
constexpr size_t H16_OFF_P    = H16_OFF_LR + H16_ST_LR * H16_LR_STG;                                // 49,152 B
constexpr size_t H16_OFF_W    = H16_OFF_P + 8 * H16_SLAB_P;                                         // 82,432 B (512B aligned!)
constexpr size_t H16_OFF_BIAS = H16_OFF_W + H16_ST_W * H16_W_STG;                                   // 98,816 B
constexpr size_t H16_OFF_BAR  = H16_OFF_BIAS + 512;                                                 // 99,328 B
constexpr size_t H16_SMEM_CHK = 512 + H16_OFF_BAR + (2 * H16_ST_LR + 2 * H16_ST_W) * 8;             // 99,920 B
static_assert(H16_SMEM_CHK == H16_SMEM && H16_SMEM <= 101376 && (H16_OFF_LR & 511) == 0 && (H16_OFF_W & 511) == 0,
              "opmFusedH16K smem layout");

template <class PT, bool AFTER, int GRP = 8>
__global__ void __launch_bounds__(256, 1)
opmFusedH16K(const __grid_constant__ CUtensorMap tmL, const __grid_constant__ CUtensorMap tmR,
             const __grid_constant__ CUtensorMap tmW,
             const float* __restrict__ bias, const float* __restrict__ norm,
             float* __restrict__ pair, float* __restrict__ keep,
             int n, int Sp16, int nI, int nJ, float up, unsigned* __restrict__ ovf) {
#if OPM12_TMA_DEV
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sb = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sb + (uint32_t)H16_OFF_BAR;
  const uint32_t lrFull = bars, lrEmpty = bars + 8 * H16_ST_LR;
  const uint32_t wFull = lrEmpty + 8 * H16_ST_LR, wEmpty = wFull + 8 * H16_ST_W;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * nJ;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int iStart = grpId * GRP, iSpan = min(GRP, nI - iStart);
  const int ib = iStart + (grpRem % iSpan), jb = grpRem / iSpan;
  const int i0 = ib * 16, j0 = jb * 4;
  const int nk = Sp16 >> 5;

  float* sBias = reinterpret_cast<float*>(sg + H16_OFF_BIAS);
  if (tid < 128) sBias[tid] = bias[tid];
  if (tid == 0) {
    for (int s = 0; s < H16_ST_LR; ++s) { mb_init(lrFull + 8 * s, 1); mb_init(lrEmpty + 8 * s, 8); }
    for (int s = 0; s < H16_ST_W; ++s)  { mb_init(wFull + 8 * s, 1);  mb_init(wEmpty + 8 * s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int wmC = warp >> 1, wnC = warp & 1;
  const int wmY = warp >> 2, wnY = warp & 3;

  float accY[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) accY[i][j][0] = accY[i][j][1] = accY[i][j][2] = accY[i][j][3] = 0.f;

  auto off64A = [&](int rowBase, int mt, int kk) -> uint32_t {
    const int row = rowBase + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto off64B = [&](int rowBase, int np, int kk) -> uint32_t {
    const int row = rowBase + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  int uLR = 0, uW = 0;
  auto issueLR = [&](int slot, int lRow0, int ks) {
    const uint32_t st = sb + (uint32_t)(H16_OFF_LR + slot * H16_LR_STG);
    const uint32_t fb = lrFull + (uint32_t)(8 * slot);
    mb_expect(fb, H16_LR_STG);
    tma2(st, &tmL, fb, ks * 32, lRow0);
    tma2(st + H16_LR_A, &tmR, fb, ks * 32, jb * 128);
  };
  auto issueW = [&](int slot, int kOff) {
    const uint32_t st = sb + (uint32_t)(H16_OFF_W + slot * H16_W_STG);
    const uint32_t fb = wFull + (uint32_t)(8 * slot);
    mb_expect(fb, H16_W_STG);
    tma2(st, &tmW, fb, kOff, 0);
  };

  if (tid == 0) {
    const int lRow0 = (ib * 4) * 128;
#pragma unroll
    for (int p = 0; p < H16_ST_LR; ++p) {
      if (p < nk) issueLR(p, lRow0, p);
    }
  }

  uint8_t* sP = sg + H16_OFF_P;
  bool bad = false;

  for (int cb = 0; cb < 4; ++cb) {
    const int lRow0 = (ib * 4 + cb) * 128;
    uint32_t accP[2][8][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) accP[i][j][0] = accP[i][j][1] = 0u;

    for (int ks = 0; ks < nk; ++ks) {
      const int idx = uLR + ks, slot = idx % H16_ST_LR;
      if (tid == 0 && ks >= 1 && ks - 1 + H16_ST_LR < nk) {
        const int prevIdx = idx - 1, nxtSlot = prevIdx % H16_ST_LR;
        mb_wait(lrEmpty + 8 * nxtSlot, (uint32_t)((prevIdx / H16_ST_LR) & 1));
        issueLR(nxtSlot, lRow0, ks - 1 + H16_ST_LR);
      }
      __syncwarp();
      mb_wait(lrFull + 8 * slot, (uint32_t)((idx / H16_ST_LR) & 1));
      const uint32_t aT = sb + (uint32_t)(H16_OFF_LR + slot * H16_LR_STG), bT = aT + H16_LR_A;

      uint32_t aReg[2][2][4], bReg[2][8][2];
#pragma unroll
      for (int np = 0; np < 8; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + off64B(wnC * 64, np, 0));
        bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
      }
      ldsm4(aReg[0][0], aT + off64A(wmC * 32, 0, 0));
      ldsm4(aReg[0][1], aT + off64A(wmC * 32, 1, 0));
#pragma unroll
      for (int np = 0; np < 8; np += 2) {
        uint32_t r[4]; ldsm4(r, bT + off64B(wnC * 64, np, 1));
        bReg[1][np][0] = r[0]; bReg[1][np][1] = r[1]; bReg[1][np + 1][0] = r[2]; bReg[1][np + 1][1] = r[3];
      }
      ldsm4(aReg[1][0], aT + off64A(wmC * 32, 0, 1));
      ldsm4(aReg[1][1], aT + off64A(wmC * 32, 1, 1));

#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          mma16816_f16(accP[mt][nt], aReg[0][mt], bReg[0][nt][0], bReg[0][nt][1]);
          mma16816_f16(accP[mt][nt], aReg[1][mt], bReg[1][nt][0], bReg[1][nt][1]);
        }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(lrEmpty + 8 * slot);
    }
    uLR += nk;

    if (tid == 0) {
#pragma unroll
      for (int p = 0; p < H16_ST_W; ++p) {
        const int idx = uW + p, slot = idx % H16_ST_W;
        if (idx >= H16_ST_W) mb_wait(wEmpty + 8 * slot, (uint32_t)(((idx / H16_ST_W) - 1) & 1));
        issueW(slot, cb * 256 + p * 32);
      }
    }
    __syncwarp();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int iLoc = wmC * 4 + mt * 2 + sub;
        const bool iOk = (i0 + iLoc) < n;
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          const int jLoc = wnC * 2 + jh;
          const int pairId = iLoc * 4 + jLoc;
          const uint32_t u0 = accP[mt][jh * 4 + 0][sub];
          const uint32_t u1 = accP[mt][jh * 4 + 1][sub];
          const uint32_t u2 = accP[mt][jh * 4 + 2][sub];
          const uint32_t u3 = accP[mt][jh * 4 + 3][sub];
          if (iOk && (j0 + jLoc) < n) {
            bad |= (__vcmpeq2(u0 & 0x7C007C00u, 0x7C007C00u) != 0) | (__vcmpeq2(u1 & 0x7C007C00u, 0x7C007C00u) != 0) |
                   (__vcmpeq2(u2 & 0x7C007C00u, 0x7C007C00u) != 0) | (__vcmpeq2(u3 & 0x7C007C00u, 0x7C007C00u) != 0);
          }
          const int swOff = g * H16_SLAB_P + pairId * 64 + ((t ^ ((pairId >> 1) & 3)) << 4);
          *reinterpret_cast<uint4*>(sP + swOff) = make_uint4(u0, u1, u2, u3);
        }
      }
    }
    __syncthreads();

    if (tid == 0 && cb < 3) {
      const int nxtLRow0 = (ib * 4 + cb + 1) * 128;
#pragma unroll
      for (int p = 0; p < H16_ST_LR; ++p) {
        if (p < nk) {
          const int idx = uLR + p, slot = idx % H16_ST_LR;
          if (idx >= H16_ST_LR) mb_wait(lrEmpty + 8 * slot, (uint32_t)(((idx / H16_ST_LR) - 1) & 1));
          issueLR(slot, nxtLRow0, p);
        }
      }
    }

    for (int sl = 0; sl < 8; ++sl) {
      const int idx = uW + sl, slot = idx % H16_ST_W;
      if (tid == 0 && sl >= 1 && sl - 1 + H16_ST_W < 8) {
        const int prevIdx = idx - 1, nxtSlot = prevIdx % H16_ST_W;
        mb_wait(wEmpty + 8 * nxtSlot, (uint32_t)((prevIdx / H16_ST_W) & 1));
        issueW(nxtSlot, cb * 256 + (sl - 1 + H16_ST_W) * 32);
      }
      __syncwarp();
      mb_wait(wFull + 8 * slot, (uint32_t)((idx / H16_ST_W) & 1));
      const uint32_t pT = sb + (uint32_t)(H16_OFF_P + sl * H16_SLAB_P);
      const uint32_t wT = sb + (uint32_t)(H16_OFF_W + slot * H16_W_STG);

      uint32_t pReg[2][2][4], wReg[2][4][2];
#pragma unroll
      for (int np = 0; np < 4; np += 2) {
        uint32_t r[4]; ldsm4(r, wT + off64B(wnY * 32, np, 0));
        wReg[0][np][0] = r[0]; wReg[0][np][1] = r[1]; wReg[0][np + 1][0] = r[2]; wReg[0][np + 1][1] = r[3];
      }
      ldsm4(pReg[0][0], pT + off64A(wmY * 32, 0, 0));
      ldsm4(pReg[0][1], pT + off64A(wmY * 32, 1, 0));
#pragma unroll
      for (int np = 0; np < 4; np += 2) {
        uint32_t r[4]; ldsm4(r, wT + off64B(wnY * 32, np, 1));
        wReg[1][np][0] = r[0]; wReg[1][np][1] = r[1]; wReg[1][np + 1][0] = r[2]; wReg[1][np + 1][1] = r[3];
      }
      ldsm4(pReg[1][0], pT + off64A(wmY * 32, 0, 1));
      ldsm4(pReg[1][1], pT + off64A(wmY * 32, 1, 1));

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        mma16816_f32(accY[0][nt], pReg[0][0], wReg[0][nt][0], wReg[0][nt][1]);
        mma16816_f32(accY[0][nt], pReg[1][0], wReg[1][nt][0], wReg[1][nt][1]);
        mma16816_f32(accY[1][nt], pReg[0][1], wReg[0][nt][0], wReg[0][nt][1]);
        mma16816_f32(accY[1][nt], pReg[1][1], wReg[1][nt][0], wReg[1][nt][1]);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(wEmpty + 8 * slot);
    }
    uW += 8;
    if (cb < 3) __syncthreads();
  }

  __syncthreads();
  constexpr int YLD = 32;
  float* Ys = reinterpret_cast<float*>(sg) + warp * 32 * YLD;
  const int c4 = (lane & 7) * 4;
  const int colBase = wnY * 32 + c4;
  const float4 b4 = *reinterpret_cast<const float4*>(sBias + colBase);
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + (mt * 16 + g) * YLD + c)     = make_float2(accY[mt][e8][0], accY[mt][e8][1]);
      *reinterpret_cast<float2*>(Ys + (mt * 16 + g + 8) * YLD + c) = make_float2(accY[mt][e8][2], accY[mt][e8][3]);
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int rl = i * 4 + (lane >> 3);
    const int pairId = wmY * 32 + rl;
    const int pi = i0 + (pairId >> 2), pj = j0 + (pairId & 3);
    if (pi < n && pj < n) {
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * YLD + clSw);
      const size_t ij = (size_t)pi * n + pj;
      const float nv = __ldg(norm + ij);
      bad |= !isfinite(nv);
      float4 v;
      if constexpr (AFTER) {
        const float d = fmaxf(nv, 1.f);
        v = make_float4(up * a4.x / d + b4.x, up * a4.y / d + b4.y, up * a4.z / d + b4.z, up * a4.w / d + b4.w);
      } else {
        const float d = 1e-3f + nv;
        v = make_float4((b4.x + up * a4.x) / d, (b4.y + up * a4.y) / d, (b4.z + up * a4.z) / d, (b4.w + up * a4.w) / d);
      }
      bad |= !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
      const size_t at = ij * 128 + colBase;
      if (keep) *reinterpret_cast<float4*>(keep + at) = v;
      if constexpr (std::is_same_v<PT, float>) {
        float4 p4 = *reinterpret_cast<const float4*>(pair + at);
        p4.x += v.x; p4.y += v.y; p4.z += v.z; p4.w += v.w;
        *reinterpret_cast<float4*>(pair + at) = p4;
        bad |= !(isfinite(p4.x) && isfinite(p4.y) && isfinite(p4.z) && isfinite(p4.w));
      } else {
        uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const P16*>(pair) + at);
        const float2 lo = p2f(*reinterpret_cast<const P162*>(&w.x));
        const float2 hi = p2f(*reinterpret_cast<const P162*>(&w.y));
        const P162 nlo = f2p(lo.x + v.x, lo.y + v.y);
        const P162 nhi = f2p(hi.x + v.z, hi.y + v.w);
        memcpy(&w.x, &nlo, 4); memcpy(&w.y, &nhi, 4);
        *reinterpret_cast<uint2*>(reinterpret_cast<P16*>(pair) + at) = w;
        if constexpr (LF_PAIR_FP16) {
          bad |= (__vcmpeq2(w.x & 0x7C007C00u, 0x7C007C00u) != 0) |
                 (__vcmpeq2(w.y & 0x7C007C00u, 0x7C007C00u) != 0);
        } else {
          bad |= (((((w.x & 0x7f807f80u) + 0x00800080u) | ((w.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u) != 0);
        }
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmL; (void)tmR; (void)tmW; (void)bias; (void)norm; (void)pair; (void)keep;
  (void)n; (void)Sp16; (void)nI; (void)nJ; (void)up; (void)ovf;
#endif
}

// =================================================================================================
// 4. Host entry points
// =================================================================================================
static bool hasTmaEncoder() {
  void* p = nullptr;
  cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
  cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
  cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
  if (e != cudaSuccess) { cudaGetLastError(); return false; }
  return q == cudaDriverEntryPointSuccess && p != nullptr;
}

template <class K>
static bool setDynSmem(K kernel, size_t bytes) {
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

// Per-worker choice matching ensureReady()'s thread-local device binding.
static thread_local int sMxNcb = 1;

// two c blocks at once (RTX PRO 4000, 70 SMs, by its author; RTX PRO 6000, 188 SMs)
static bool mxCb2For(int dev) {
  if (!LF_OPM_CB2_SM12 || dev < 0) return false;
  int v = 0;
  if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return v > 0;
}

bool readyMx8() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, opm12Mx8ProbeK) != cudaSuccess) { cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32 || !hasTmaEncoder()) return false;
  auto all = [](auto ncb) {
    constexpr int N = decltype(ncb)::value;
    return setDynSmem(opmFusedMx8K<P16, false, N>, MxLay<N>::SMEM) && setDynSmem(opmFusedMx8K<P16, true, N>, MxLay<N>::SMEM) &&
           setDynSmem(opmFusedMx8K<float, false, N>, MxLay<N>::SMEM) && setDynSmem(opmFusedMx8K<float, true, N>, MxLay<N>::SMEM);
  };
  if (mxCb2For(dev) && all(std::integral_constant<int, 2>{})) { sMxNcb = 2; return true; }
  if (all(std::integral_constant<int, 1>{})) { sMxNcb = 1; return true; }
  return false;
}

bool readyH16() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, opm12H16ProbeK) != cudaSuccess) { cudaGetLastError(); return false; }
  if (a.maxThreadsPerBlock != 32 || !hasTmaEncoder()) return false;
  return setDynSmem(opmFusedH16K<P16, false>, H16_SMEM) &&
         setDynSmem(opmFusedH16K<P16, true>, H16_SMEM) &&
         setDynSmem(opmFusedH16K<float, false>, H16_SMEM) &&
         setDynSmem(opmFusedH16K<float, true>, H16_SMEM);
}

void packWOutMx8(const half* wOut, uint8_t* w8, uint32_t* sfW, cudaStream_t stream, unsigned* ovf) {
  quantOpmOutWMx8K<<<(128 * 8 + 255) / 256, 256, 0, stream>>>(wOut, w8, sfW, ovf);
}

void packWOutH16(const half* wOut, half* w16, cudaStream_t stream) {
  packOpmOutWH16K<<<(128 * 1024 + 255) / 256, 256, 0, stream>>>(wOut, w16);
}

void runMx8(bool pair16, const half* L, const half* R, uint8_t* lrBuf, uint32_t* sfBuf,
            const uint8_t* w8, const uint32_t* sfW, const float* bias, const float* norm,
            float* pair, float* keep, int n, int S, bool after, unsigned* ovf, cudaStream_t stream) {
  const int nI = (n + 15) / 16, nJ = (n + 3) / 4;
  const int Sp = (S + 127) & ~127;
  const int nLrows = nI * 512, nRrows = nJ * 128;
  uint8_t* Lt8 = lrBuf;
  uint8_t* Rt8 = lrBuf + (size_t)nLrows * Sp;
  uint32_t* sfL = sfBuf;
  uint32_t* sfR = sfBuf + (size_t)(Sp >> 7) * nLrows;

  opmPackLRMx8K<<<dim3(nI * 16, Sp >> 7), 256, 0, stream>>>(L, R, Lt8, sfL, Rt8, sfR, n, S, Sp, nI, nJ, ovf);

  const int mxNcb = sMxNcb;
  CUtensorMap tmL{}, tmR{}, tmW{};
  lf_tu::makeMap2D(&tmL, CU_TENSOR_MAP_DATA_TYPE_UINT8, Lt8, Sp, nLrows, (size_t)Sp, 64, 128 * mxNcb, CU_TENSOR_MAP_SWIZZLE_64B);
  lf_tu::makeMap2D(&tmR, CU_TENSOR_MAP_DATA_TYPE_UINT8, Rt8, Sp, nRrows, (size_t)Sp, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  lf_tu::makeMap2D(&tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, 1024, 128, 1024, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B);

  const dim3 grid((unsigned)(nI * nJ));
  auto go = [&](auto ncb, auto pt) {
    constexpr int N = decltype(ncb)::value; using PT = decltype(pt);
    if (after) opmFusedMx8K<PT, true, N><<<grid, 256, MxLay<N>::SMEM, stream>>>(tmL, tmR, tmW, sfL, sfR, sfW, bias, norm, pair, keep, n, Sp, nI, nJ, ovf);
    else       opmFusedMx8K<PT, false, N><<<grid, 256, MxLay<N>::SMEM, stream>>>(tmL, tmR, tmW, sfL, sfR, sfW, bias, norm, pair, keep, n, Sp, nI, nJ, ovf);
  };
  auto tile = [&](auto ncb) { if (pair16) go(ncb, P16{}); else go(ncb, 0.f); };
  if (mxNcb == 2) tile(std::integral_constant<int, 2>{}); else tile(std::integral_constant<int, 1>{});
}

void runH16(bool pair16, const half* L, const half* R, half* lrBuf, const half* w16,
            const float* bias, const float* norm, float* pair, float* keep,
            int n, int S, float scL, float scR, float up, bool after, unsigned* ovf, cudaStream_t stream) {
  const int nI = (n + 15) / 16, nJ = (n + 3) / 4;
  const int Sp16 = (S + 31) & ~31;
  const int nLrows = nI * 512, nRrows = nJ * 128;
  half* Lt16 = lrBuf;
  half* Rt16 = lrBuf + (size_t)nLrows * Sp16;

  opmPackLRH16K<<<dim3(nI * 16, (Sp16 + 63) / 64), 256, 0, stream>>>(L, R, Lt16, Rt16, n, S, Sp16, nI, nJ, scL, scR);

  CUtensorMap tmL{}, tmR{}, tmW{};
  lf_tu::makeMap2D(&tmL, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Lt16, Sp16, nLrows, (size_t)Sp16 * 2, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  lf_tu::makeMap2D(&tmR, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Rt16, Sp16, nRrows, (size_t)Sp16 * 2, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);
  lf_tu::makeMap2D(&tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w16, 1024, 128, 1024 * 2, 32, 128, CU_TENSOR_MAP_SWIZZLE_64B);

  const dim3 grid((unsigned)(nI * nJ));
  if (pair16) {
    if (after) opmFusedH16K<P16, true><<<grid, 256, H16_SMEM, stream>>>(tmL, tmR, tmW, bias, norm, pair, keep, n, Sp16, nI, nJ, up, ovf);
    else       opmFusedH16K<P16, false><<<grid, 256, H16_SMEM, stream>>>(tmL, tmR, tmW, bias, norm, pair, keep, n, Sp16, nI, nJ, up, ovf);
  } else {
    if (after) opmFusedH16K<float, true><<<grid, 256, H16_SMEM, stream>>>(tmL, tmR, tmW, bias, norm, pair, keep, n, Sp16, nI, nJ, up, ovf);
    else       opmFusedH16K<float, false><<<grid, 256, H16_SMEM, stream>>>(tmL, tmR, tmW, bias, norm, pair, keep, n, Sp16, nI, nJ, up, ovf);
  }
}

#if LF_OPM_FUSED_WIDE_SM12
// =================================================================================================
// 5. Opt-in Wide Single-Kernel Fused MXFP8 OPM (C in {256, 320, 384, 448, 512}, sm_120a / sm_121a)
//    Exact bit-for-bit column parity with C=128 opmFusedMx8K; 0 B stack/spills; 3-stage sW ring.
// =================================================================================================
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define OPM12_WIDE_DEV 1
static __global__ void __launch_bounds__(32) opm12WideMx8ProbeK() {}
#else
#define OPM12_WIDE_DEV 0
static __global__ void opm12WideMx8ProbeK() {}
#endif

#if OPM12_WIDE_DEV
__device__ __forceinline__ uint32_t e4x4W(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ void tma2W(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8W(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
#endif

// Dedicated L/R MXFP8 packer for sm_120a / sm_121a (leaves stock sm_120a opmPackLRMx8K untouched).
static __global__ void __launch_bounds__(256)
opmPackLRWideMx8K(const half* L, const half* R,
                  uint8_t* Lt8, uint32_t* sfL,
                  uint8_t* Rt8, uint32_t* sfR,
                  int n, int S, int Sp, int nI, int nJ, unsigned* ovf) {
#if OPM12_WIDE_DEV
  __shared__ __align__(16) uint32_t sm[2][128][17]; // 68 B/row = 17 banks (1-way XOR swizzle, 4x u32 stores)
  const int tok = (int)blockIdx.x, kb = (int)blockIdx.y;
  const int s0 = kb * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int side = warp >> 2, wloc = warp & 3;
  const int nLrows = nI * 512, nRrows = nJ * 128;

  if (tok >= n) {
    const int ib = tok >> 4, il = tok & 15;
    const int jb = tok >> 2, jl = tok & 3;
    if (side == 0 && ib < nI) {
      for (int c = wloc; c < 32; c += 4) {
        const size_t rL = (size_t)(ib * 4 + (c >> 3)) * 128 + il * 8 + (c & 7);
        *reinterpret_cast<uint32_t*>(Lt8 + rL * Sp + s0 + lane * 4) = 0u;
        if (lane == 0) sfL[(size_t)kb * nLrows + rL] = 0x7F7F7F7Fu;
      }
    } else if (side == 1 && jb < nJ) {
      for (int e = wloc; e < 32; e += 4) {
        const size_t rR = (size_t)jb * 128 + jl * 32 + e;
        *reinterpret_cast<uint32_t*>(Rt8 + rR * Sp + s0 + lane * 4) = 0u;
        if (lane == 0) sfR[(size_t)kb * nRrows + rR] = 0x7F7F7F7Fu;
      }
    }
    return;
  }

  const int ltid = tid & 127;
  const half* srcBase = (side == 0 ? L : R) + (size_t)tok * 32;
  const size_t sStride = (size_t)n * 32;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = ltid + i * 128;
    const int sr = idx >> 2, c8 = (idx & 3) * 8;
    const int s = s0 + sr;
    const uint4 v = (s < S) ? *reinterpret_cast<const uint4*>(srcBase + (size_t)s * sStride + c8)
                            : make_uint4(0u, 0u, 0u, 0u);
    const int q = (sr >> 5) & 3, cb = c8 >> 1;
    sm[side][sr][(cb + 0) ^ q] = v.x; sm[side][sr][(cb + 1) ^ q] = v.y;
    sm[side][sr][(cb + 2) ^ q] = v.z; sm[side][sr][(cb + 3) ^ q] = v.w;
  }
  __syncthreads();

  const int ib = tok >> 4, il = tok & 15;
  const int jb = tok >> 2, jl = tok & 3;
  bool bad = false;
  const int swq = (lane >> 3) & 3;
#pragma unroll
  for (int ch = wloc; ch < 32; ch += 4) {
    const int col2 = (ch >> 1) ^ swq, sub = ch & 1;
    const float f0 = __half2float(reinterpret_cast<const half*>(&sm[side][lane * 4 + 0][col2])[sub]);
    const float f1 = __half2float(reinterpret_cast<const half*>(&sm[side][lane * 4 + 1][col2])[sub]);
    const float f2 = __half2float(reinterpret_cast<const half*>(&sm[side][lane * 4 + 2][col2])[sub]);
    const float f3 = __half2float(reinterpret_cast<const half*>(&sm[side][lane * 4 + 3][col2])[sub]);
    uint32_t um = max(max(__float_as_uint(f0) & 0x7FFFFFFFu, __float_as_uint(f1) & 0x7FFFFFFFu),
                      max(__float_as_uint(f2) & 0x7FFFFFFFu, __float_as_uint(f3) & 0x7FFFFFFFu));
    bad |= (um >= 0x7F800000u);
    um = max(um, __shfl_xor_sync(~0u, um, 1));
    um = max(um, __shfl_xor_sync(~0u, um, 2));
    um = max(um, __shfl_xor_sync(~0u, um, 4));
    const uint32_t code = ue8m0OfU(um);
    const float inv = ue8m0Inv(code);
    const uint32_t q = e4x4W(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
    const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
    if (side == 0) {
      const size_t rL = (size_t)(ib * 4 + (ch >> 3)) * 128 + il * 8 + (ch & 7);
      *reinterpret_cast<uint32_t*>(Lt8 + rL * Sp + s0 + lane * 4) = q;
      if (lane == 0) sfL[(size_t)kb * nLrows + rL] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    } else {
      const size_t rR = (size_t)jb * 128 + jl * 32 + ch;
      *reinterpret_cast<uint32_t*>(Rt8 + rR * Sp + s0 + lane * 4) = q;
      if (lane == 0) sfR[(size_t)kb * nRrows + rR] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)L; (void)R; (void)Lt8; (void)sfL; (void)Rt8; (void)sfR; (void)n; (void)S; (void)Sp; (void)nI; (void)nJ; (void)ovf;
#endif
}

// Wide W_out [1024][C] f16 -> w8 [Cpad][1024] e4m3 (permuted e-order) + sfW [8][Cpad] uint32.
// Padding cols >= C zeroed with neutral UE8M0 scale 0x7F; unsigned-half peak detects Inf/NaN into *ovf.
static __global__ void __launch_bounds__(256)
quantOpmOutWideMx8K(const half* wOut, uint8_t* w8, uint32_t* sfW, int C, int Cpad, unsigned* ovf) {
#if OPM12_WIDE_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Cpad * 8) return;
  const int col = idx >> 3, kb = idx & 7;
  if (col >= C) {
    for (int sub = 0; sub < 4; ++sub) {
      const int c = kb * 4 + sub;
      for (int kp = 0; kp < 32; ++kp) w8[(size_t)col * 1024 + c * 32 + kp] = 0u;
    }
    sfW[(size_t)kb * Cpad + col] = 0x7F7F7F7Fu;
    return;
  }
  uint32_t word = 0u;
  for (int sub = 0; sub < 4; ++sub) {
    const int c = kb * 4 + sub;
    uint32_t peak = 0;
    for (int e = 0; e < 32; ++e)
      peak = max(peak, (uint32_t)__half_as_ushort(wOut[(size_t)(c * 32 + e) * C + col]) & 0x7fffu);
    const bool nf = peak >= 0x7c00u;
    if (nf && ovf) atomicExch(ovf, 1u);
    const uint32_t code = nf ? 0xffu : ue8m0Of(__half2float(__ushort_as_half((unsigned short)peak)));
    const float inv = nf ? __uint_as_float(0x7fc00000u) : ue8m0Inv(code);
#pragma unroll 1
    for (int kp = 0; kp < 32; ++kp) {
      const int e = permE(kp);
      w8[(size_t)col * 1024 + c * 32 + kp] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(wOut[(size_t)(c * 32 + e) * C + col]) * inv,
                                         __NV_SATFINITE, __NV_E4M3);
    }
    word |= code << (8 * sub);
  }
  sfW[(size_t)kb * Cpad + col] = word;
#else
  (void)wOut; (void)w8; (void)sfW; (void)C; (void)Cpad; (void)ovf;
#endif
}

struct WideLay {
  static constexpr int ST_LR = 3;
  static constexpr int ST_W  = 3;
  static constexpr int LR_A  = 128 * 64;
  static constexpr int LR_STG = LR_A + MX_LR_B;
  static constexpr size_t OFF_P   = (size_t)ST_LR * LR_STG;
  static constexpr size_t OFF_W   = (OFF_P + 4u * MX_SLAB_P + 511u) & ~(size_t)511u;
  static constexpr size_t OFF_SFP = OFF_W + (size_t)ST_W * MX_W_STG;
  static constexpr size_t OFF_BAR = (OFF_SFP + 512u + 15u) & ~(size_t)15u;
  static constexpr size_t SMEM    = 512u + OFF_BAR + (size_t)(2 * ST_LR + 2 * ST_W) * 8u;
};
static_assert(WideLay::SMEM == MX_WIDE_SMEM && WideLay::SMEM <= 101376u, "WideLay smem");
static_assert((size_t)WideLay::ST_W * MX_W_STG == 256u * 6u * sizeof(float4), "sW park capacity");

// Wide single-kernel fused MXFP8 OPM (C in {256, 320, 384, 448, 512}):
//   - Compressed live state (ijPack + sb-derived addresses + 2-tile B/W streaming; for GROUPS==4, 24 floats of
//     strip 3 park in sW across contraction with fence.proxy.async.shared::cta + __syncthreads()) keeps every width
//     spill-free (0 B stack/spills) with >= 23 regs headroom on both CUDA 12.9 and 13.5.
//   - No __restrict__ on pointer arguments for strict alias safety.
template <int C, class PT, bool AFTER, int GRP = 8>
static __global__ void __launch_bounds__(256, 1)
opmFusedWideMx8K(const __grid_constant__ CUtensorMap tmL,
                 const __grid_constant__ CUtensorMap tmR,
                 const __grid_constant__ CUtensorMap tmW,
                 const uint32_t* sfL, const uint32_t* sfR, const uint32_t* sfW,
                 const float* bias, const float* norm,
                 float* pair, float* keep,
                 int n, int Sp, int nI, int nJ, unsigned* ovf) {
#if OPM12_WIDE_DEV
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "wide OPM C");
  constexpr int GROUPS = (C + 127) / 128;
  constexpr int REG_GROUPS = GROUPS >= 4 ? 3 : GROUPS;
  constexpr int CPAD = GROUPS * 128;
  using Y = WideLay;
  constexpr int N_SLABS = 4;
  constexpr int TOTAL_W_TILES = N_SLABS * GROUPS;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sb = s0 + pad;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const uint32_t ijPack = [&]() -> uint32_t {
    const int lin = (int)blockIdx.x;
    const int grpTiles = GRP * nJ;
    const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
    const int iStart = grpId * GRP, iSpan = min(GRP, nI - iStart);
    const int ib = iStart + (grpRem % iSpan), jb = grpRem / iSpan;
    return ((uint32_t)ib << 16) | (uint32_t)jb;
  }();
  const int nk = Sp >> 6;

  auto lrFullB  = [&](int s) -> uint32_t { return sb + (uint32_t)(Y::OFF_BAR + 8 * s); };
  auto lrEmptyB = [&](int s) -> uint32_t { return sb + (uint32_t)(Y::OFF_BAR + 8 * (Y::ST_LR + s)); };
  auto wFullB   = [&](int s) -> uint32_t { return sb + (uint32_t)(Y::OFF_BAR + 8 * (2 * Y::ST_LR + s)); };
  auto wEmptyB  = [&](int s) -> uint32_t { return sb + (uint32_t)(Y::OFF_BAR + 8 * (2 * Y::ST_LR + Y::ST_W + s)); };

  if (tid == 0) {
    for (int s = 0; s < Y::ST_LR; ++s) { mb_init(lrFullB(s), 1); mb_init(lrEmptyB(s), 8); }
    for (int s = 0; s < Y::ST_W; ++s)  { mb_init(wFullB(s), 1);  mb_init(wEmptyB(s), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  float accY[REG_GROUPS][2][4][4];
#pragma unroll
  for (int cg = 0; cg < REG_GROUPS; ++cg)
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        accY[cg][i][j][0] = accY[cg][i][j][1] = accY[cg][i][j][2] = accY[cg][i][j][3] = 0.f;

  float accY3Hi[2][4];
  if constexpr (GROUPS >= 4) {
#pragma unroll
    for (int j = 0; j < 2; ++j) accY3Hi[j][0] = accY3Hi[j][1] = accY3Hi[j][2] = accY3Hi[j][3] = 0.f;
  } else {
    (void)accY3Hi;
  }

  auto off64A = [&](int rowBase, int mt, int kk) -> uint32_t {
    const int row = rowBase + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto off64B = [&](int rowBase, int np, int kk) -> uint32_t {
    const int row = rowBase + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  auto issueLR = [&](int slot, int lRow0, int ks) {
    const int jb = (int)(ijPack & 0xFFFFu);
    const uint32_t st = sb + (uint32_t)(slot * Y::LR_STG);
    const uint32_t fb = lrFullB(slot);
    mb_expect(fb, Y::LR_STG);
    tma2W(st, &tmL, fb, ks * 64, lRow0);
    tma2W(st + Y::LR_A, &tmR, fb, ks * 64, jb * 128);
  };
  auto issueW = [&](int slot, int kOff, int cg) {
    const uint32_t st = sb + (uint32_t)(Y::OFF_W + slot * MX_W_STG);
    const uint32_t fb = wFullB(slot);
    mb_expect(fb, MX_W_STG);
    tma2W(st, &tmW, fb, kOff, cg * 128);
  };

  if (tid == 0) {
    const int lRow0 = ((int)(ijPack >> 16) * 4) * 128;
#pragma unroll
    for (int p = 0; p < Y::ST_LR; ++p) {
      if (p < nk) issueLR(p, lRow0, p);
    }
  }

  bool bad = false;

  for (int cb = 0; cb < 4; ++cb) {
    const int uLR = cb * nk;
    const int uW  = cb * TOTAL_W_TILES;
    const int ib = (int)(ijPack >> 16), jb = (int)(ijPack & 0xFFFFu);
    const int wmC = warp >> 1, wnC = warp & 1;
    const int lRow0 = (ib * 4 + cb) * 128;
    const int nLrows = nI * 512, nRrows = nJ * 128;
    const int rA0 = lRow0 + wmC * 32 + g + ((lane & 1) << 3);
    const int rB0 = jb * 128 + wnC * 64 + g;

    float accP[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) accP[i][j][0] = accP[i][j][1] = accP[i][j][2] = accP[i][j][3] = 0.f;

    // 1) Low-reg Contraction loop (streams B in 2-tile pairs + on-the-fly sfR -> 0 B spills on all widths!)
    for (int ks = 0; ks < nk; ++ks) {
      const int idx = uLR + ks, slot = idx % Y::ST_LR;
      if (tid == 0 && ks >= 1 && ks - 1 + Y::ST_LR < nk) {
        const int prevIdx = idx - 1, nxtSlot = prevIdx % Y::ST_LR;
        mb_wait(lrEmptyB(nxtSlot), (uint32_t)((prevIdx / Y::ST_LR) & 1));
        issueLR(nxtSlot, lRow0, ks - 1 + Y::ST_LR);
      }
      __syncwarp();
      mb_wait(lrFullB(slot), (uint32_t)((idx / Y::ST_LR) & 1));
      const uint32_t aT = sb + (uint32_t)(slot * Y::LR_STG), bT = aT + Y::LR_A;
      const int kb = ks >> 1;
      const uint32_t* pSfA = sfL + (size_t)kb * nLrows + rA0;
      const uint32_t* pSfB = sfR + (size_t)kb * nRrows + rB0;
      uint32_t sA[2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) sA[mt] = __ldg(pSfA + mt * 16);

      auto half32 = [&](auto bid, int kk) {
        if constexpr (GROUPS >= 4) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            uint32_t ar[4];
            ldsm4(ar, aT + off64A(wmC * 32, mt, kk));
#pragma unroll
            for (int np = 0; np < 8; np += 2) {
              const uint32_t sb0 = __ldg(pSfB + np * 8);
              const uint32_t sb1 = __ldg(pSfB + (np + 1) * 8);
              uint32_t br[4];
              ldsm4(br, bT + off64B(wnC * 64, np, kk));
              mx8W<decltype(bid)::value>(accP[mt][np],     ar, br[0], br[1], sA[mt], sb0);
              mx8W<decltype(bid)::value>(accP[mt][np + 1], ar, br[2], br[3], sA[mt], sb1);
            }
          }
        } else {
          uint32_t a[2][4];
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) ldsm4(a[mt], aT + off64A(wmC * 32, mt, kk));
#pragma unroll
          for (int np = 0; np < 8; np += 2) {
            const uint32_t sb0 = __ldg(pSfB + np * 8);
            const uint32_t sb1 = __ldg(pSfB + (np + 1) * 8);
            uint32_t br[4];
            ldsm4(br, bT + off64B(wnC * 64, np, kk));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
              mx8W<decltype(bid)::value>(accP[mt][np],     a[mt], br[0], br[1], sA[mt], sb0);
              mx8W<decltype(bid)::value>(accP[mt][np + 1], a[mt], br[2], br[3], sA[mt], sb1);
            }
          }
        }
      };
      if ((ks & 1) == 0) {
        half32(std::integral_constant<int, 0>{}, 0);
        half32(std::integral_constant<int, 1>{}, 1);
      } else {
        half32(std::integral_constant<int, 2>{}, 0);
        half32(std::integral_constant<int, 3>{}, 1);
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(lrEmptyB(slot));
    }

    // 2) Quantize accP -> staggered sP; for GROUPS < 4 prefetch first ST_W tiles of W_out concurrently.
    if constexpr (GROUPS < 4) {
      if (tid == 0) {
#pragma unroll
        for (int p = 0; p < Y::ST_W; ++p) {
          if (p < TOTAL_W_TILES) {
            const int idx = uW + p, slot = idx % Y::ST_W;
            if (idx >= Y::ST_W) mb_wait(wEmptyB(slot), (uint32_t)(((idx / Y::ST_W) - 1) & 1));
            const int sl0 = p / GROUPS, cg0 = p - sl0 * GROUPS;
            issueW(slot, cb * 256 + sl0 * 64, cg0);
          }
        }
      }
      __syncwarp();
    }
    uint8_t* sg = smraw + pad;
    uint8_t* sP = sg + Y::OFF_P;
    uint8_t* sSfP = sg + Y::OFF_SFP;
    const int i0 = ib * 16, j0 = jb * 4;
    const int slP = g >> 1, k64P = (g & 1) * 32 + t * 8, chP = k64P >> 4, sub8P = k64P & 15;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int row16 = wmC * 2 + mt;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int iLoc = (row16 & 7) * 2 + sub;
        const bool iOk = (i0 + iLoc) < n;
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          const int jLoc = wnC * 2 + jh;
          const int pairId = iLoc * 4 + jLoc;
          const float v0 = accP[mt][jh * 4 + 0][sub * 2 + 0], v1 = accP[mt][jh * 4 + 0][sub * 2 + 1];
          const float v2 = accP[mt][jh * 4 + 1][sub * 2 + 0], v3 = accP[mt][jh * 4 + 1][sub * 2 + 1];
          const float v4 = accP[mt][jh * 4 + 2][sub * 2 + 0], v5 = accP[mt][jh * 4 + 2][sub * 2 + 1];
          const float v6 = accP[mt][jh * 4 + 3][sub * 2 + 0], v7 = accP[mt][jh * 4 + 3][sub * 2 + 1];
          if (iOk && (j0 + jLoc) < n) {
            bad |= !(isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3) &&
                     isfinite(v4) && isfinite(v5) && isfinite(v6) && isfinite(v7));
          }
          float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                          fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
          m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
          const uint32_t code = ue8m0Of(m);
          const float inv = ue8m0Inv(code);
          const uint2 q2 = make_uint2(e4x4W(v0 * inv, v1 * inv, v2 * inv, v3 * inv),
                                      e4x4W(v4 * inv, v5 * inv, v6 * inv, v7 * inv));
          const int swOff = slP * MX_SLAB_P + pairId * 64 + ((chP ^ ((pairId >> 1) & 3)) << 4) + sub8P;
          *reinterpret_cast<uint2*>(sP + swOff) = q2;
          if (t == 0) sSfP[pairId * 8 + g] = (uint8_t)code;
        }
      }
    }

    // For GROUPS >= 4, accP is now dead (-64 regs): restore 24 parked strip-3 accumulators from sW,
    // fence generic->async SMEM proxy before __syncthreads(), then issue W_out TMAs into sW.
    float accY3Lo[6][4];
    if constexpr (GROUPS >= 4) {
      if (cb == 0) {
#pragma unroll
        for (int k = 0; k < 6; ++k) accY3Lo[k][0] = accY3Lo[k][1] = accY3Lo[k][2] = accY3Lo[k][3] = 0.f;
      } else {
        const float4* park = reinterpret_cast<const float4*>(sg + Y::OFF_W);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          const float4 v = park[k * 256 + tid];
          accY3Lo[k][0] = v.x; accY3Lo[k][1] = v.y; accY3Lo[k][2] = v.z; accY3Lo[k][3] = v.w;
        }
        fence_async_smem();
      }
    } else {
      (void)accY3Lo;
    }
    __syncthreads();

    if constexpr (GROUPS >= 4) {
      if (tid == 0) {
#pragma unroll
        for (int p = 0; p < Y::ST_W; ++p) {
          if (p < TOTAL_W_TILES) {
            const int idx = uW + p, slot = idx % Y::ST_W;
            if (idx >= Y::ST_W) mb_wait(wEmptyB(slot), (uint32_t)(((idx / Y::ST_W) - 1) & 1));
            const int sl0 = p / GROUPS, cg0 = p - sl0 * GROUPS;
            issueW(slot, cb * 256 + sl0 * 64, cg0);
          }
        }
      }
    }

    // Overlap next cb's L/R prefetch with cb Output Projection (disjoint sLR vs sP/sW)
    if (tid == 0 && cb + 1 < 4) {
      const int nxtLRow0 = (ib * 4 + cb + 1) * 128;
      const int uLRNxt = uLR + nk;
#pragma unroll
      for (int p = 0; p < Y::ST_LR; ++p) {
        if (p < nk) {
          const int idx = uLRNxt + p, slot = idx % Y::ST_LR;
          if (idx >= Y::ST_LR) mb_wait(lrEmptyB(slot), (uint32_t)(((idx / Y::ST_LR) - 1) & 1));
          issueLR(slot, nxtLRow0, p);
        }
      }
    }

    // 3) Output projection: sl outer (reuse pReg across all GROUPS!), cg=0..GROUPS-1 inner!
    const int wmY = warp >> 2, wnY = warp & 3;
    const uint32_t* sSfP32 = reinterpret_cast<const uint32_t*>(sSfP);
    const int pRowBase = wmY * 32 + g + ((lane & 1) << 3);
    const int wColBase = wnY * 32 + g;
    int wt = 0;
    for (int sl = 0; sl < N_SLABS; ++sl) {
      const uint32_t pT = sb + (uint32_t)(Y::OFF_P + sl * MX_SLAB_P);
      const int kHalf = (sl >> 1) & 1;
      const uint32_t sP0 = sSfP32[(pRowBase + 0) * 2 + kHalf];
      const uint32_t sP1 = sSfP32[(pRowBase + 16) * 2 + kHalf];
      uint32_t pReg[2][2][4];
      ldsm4(pReg[0][0], pT + off64A(wmY * 32, 0, 0));
      ldsm4(pReg[0][1], pT + off64A(wmY * 32, 1, 0));
      ldsm4(pReg[1][0], pT + off64A(wmY * 32, 0, 1));
      ldsm4(pReg[1][1], pT + off64A(wmY * 32, 1, 1));

#pragma unroll
      for (int cg = 0; cg < GROUPS; ++cg) {
        const int idx = uW + wt, slot = idx % Y::ST_W;
        if (tid == 0 && wt >= 1 && wt - 1 + Y::ST_W < TOTAL_W_TILES) {
          const int prevIdx = idx - 1, nxtSlot = prevIdx % Y::ST_W;
          mb_wait(wEmptyB(nxtSlot), (uint32_t)((prevIdx / Y::ST_W) & 1));
          const int nWt = wt - 1 + Y::ST_W;
          const int nSl = nWt / GROUPS, nCg = nWt - nSl * GROUPS;
          issueW(nxtSlot, cb * 256 + nSl * 64, nCg);
        }
        __syncwarp();
        mb_wait(wFullB(slot), (uint32_t)((idx / Y::ST_W) & 1));
        const uint32_t wT = sb + (uint32_t)(Y::OFF_W + slot * MX_W_STG);
        const uint32_t* pSfW = sfW + (size_t)(cb * 2 + kHalf) * CPAD + cg * 128 + wColBase;

        auto getAcc = [&](int mt, int np) -> float* {
          if constexpr (GROUPS >= 4) {
            if (cg == 3) {
              if (mt == 0) return accY3Lo[np];
              if (np < 2) return accY3Lo[4 + np];
              return accY3Hi[np - 2];
            }
          }
          return accY[cg < REG_GROUPS ? cg : 0][mt][np];
        };

        auto doW = [&](auto b0, auto b1) {
#pragma unroll
          for (int np = 0; np < 4; np += 2) {
            const uint32_t sw0 = __ldg(pSfW + np * 8);
            const uint32_t sw1 = __ldg(pSfW + (np + 1) * 8);
            {
              uint32_t r0[4];
              ldsm4(r0, wT + off64B(wnY * 32, np, 0));
              mx8W<decltype(b0)::value>(getAcc(0, np),     pReg[0][0], r0[0], r0[1], sP0, sw0);
              mx8W<decltype(b0)::value>(getAcc(0, np + 1), pReg[0][0], r0[2], r0[3], sP0, sw1);
              mx8W<decltype(b0)::value>(getAcc(1, np),     pReg[0][1], r0[0], r0[1], sP1, sw0);
              mx8W<decltype(b0)::value>(getAcc(1, np + 1), pReg[0][1], r0[2], r0[3], sP1, sw1);
            }
            {
              uint32_t r1[4];
              ldsm4(r1, wT + off64B(wnY * 32, np, 1));
              mx8W<decltype(b1)::value>(getAcc(0, np),     pReg[1][0], r1[0], r1[1], sP0, sw0);
              mx8W<decltype(b1)::value>(getAcc(0, np + 1), pReg[1][0], r1[2], r1[3], sP0, sw1);
              mx8W<decltype(b1)::value>(getAcc(1, np),     pReg[1][1], r1[0], r1[1], sP1, sw0);
              mx8W<decltype(b1)::value>(getAcc(1, np + 1), pReg[1][1], r1[2], r1[3], sP1, sw1);
            }
          }
        };
        if ((sl & 1) == 0) {
          doW(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        } else {
          doW(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
        }
        fence_async_smem();
        __syncwarp();
        if (lane == 0) mb_arrive(wEmptyB(slot));
        ++wt;
      }
    }
    __syncthreads();
    if constexpr (GROUPS >= 4) {
      float4* park = reinterpret_cast<float4*>(sg + Y::OFF_W);
#pragma unroll
      for (int k = 0; k < 6; ++k) {
        park[k * 256 + tid] = make_float4(accY3Lo[k][0], accY3Lo[k][1], accY3Lo[k][2], accY3Lo[k][3]);
      }
    }
  }

  // 4) Epilogue: 0-conflict XOR-swizzled SMEM staging (overlaid on sLR, disjoint from sW park) across cg = 0 .. GROUPS-1
  constexpr int YLD = 32;
  const int wmY = warp >> 2, wnY = warp & 3;
  const int i0 = (int)(ijPack >> 16) * 16, j0 = (int)(ijPack & 0xFFFFu) * 4;
  uint8_t* sg = smraw + pad;
  float* Ys = reinterpret_cast<float*>(sg) + warp * 32 * YLD;
  const int c4 = (lane & 7) * 4;
#pragma unroll
  for (int cg = 0; cg < GROUPS; ++cg) {
    const int colBase = cg * 128 + wnY * 32 + c4;
    if (colBase < C) {
      const float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + colBase));
      float accY3Epi[6][4];
      if constexpr (GROUPS >= 4) {
        if (cg == 3) {
          const float4* park = reinterpret_cast<const float4*>(sg + Y::OFF_W);
#pragma unroll
          for (int k = 0; k < 6; ++k) {
            const float4 v = park[k * 256 + tid];
            accY3Epi[k][0] = v.x; accY3Epi[k][1] = v.y; accY3Epi[k][2] = v.z; accY3Epi[k][3] = v.w;
          }
        }
      } else {
        (void)accY3Epi;
      }
      auto getEpi = [&](int mt, int e8) -> const float* {
        if constexpr (GROUPS >= 4) {
          if (cg == 3) {
            if (mt == 0) return accY3Epi[e8];
            if (e8 < 2) return accY3Epi[4 + e8];
            return accY3Hi[e8 - 2];
          }
        }
        return accY[cg < REG_GROUPS ? cg : 0][mt][e8];
      };
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int e8 = 0; e8 < 4; ++e8) {
          const float* a = getEpi(mt, e8);
          const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
          *reinterpret_cast<float2*>(Ys + (mt * 16 + g) * YLD + c)     = make_float2(a[0], a[1]);
          *reinterpret_cast<float2*>(Ys + (mt * 16 + g + 8) * YLD + c) = make_float2(a[2], a[3]);
        }
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rl = i * 4 + (lane >> 3);
        const int pairId = wmY * 32 + rl;
        const int pi = i0 + (pairId >> 2), pj = j0 + (pairId & 3);
        if (pi < n && pj < n) {
          const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * YLD + clSw);
          const size_t ij = (size_t)pi * n + pj;
          const float nv = __ldg(norm + ij);
          bad |= !isfinite(nv);
          float4 v;
          if constexpr (AFTER) {
            const float d = fmaxf(nv, 1.f);
            v = make_float4(a4.x / d + b4.x, a4.y / d + b4.y, a4.z / d + b4.z, a4.w / d + b4.w);
          } else {
            const float d = 1e-3f + nv;
            v = make_float4((b4.x + a4.x) / d, (b4.y + a4.y) / d, (b4.z + a4.z) / d, (b4.w + a4.w) / d);
          }
          bad |= !(isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w));
          const size_t at = ij * (size_t)C + (size_t)colBase;
          if (keep) *reinterpret_cast<float4*>(keep + at) = v;
          if constexpr (std::is_same_v<PT, float>) {
            float4 p4 = *reinterpret_cast<const float4*>(pair + at);
            p4.x += v.x; p4.y += v.y; p4.z += v.z; p4.w += v.w;
            *reinterpret_cast<float4*>(pair + at) = p4;
            bad |= !(isfinite(p4.x) && isfinite(p4.y) && isfinite(p4.z) && isfinite(p4.w));
          } else {
            uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const P16*>(pair) + at);
            const float2 lo = p2f(*reinterpret_cast<const P162*>(&w.x));
            const float2 hi = p2f(*reinterpret_cast<const P162*>(&w.y));
            const P162 nlo = f2p(lo.x + v.x, lo.y + v.y);
            const P162 nhi = f2p(hi.x + v.z, hi.y + v.w);
            memcpy(&w.x, &nlo, 4); memcpy(&w.y, &nhi, 4);
            *reinterpret_cast<uint2*>(reinterpret_cast<P16*>(pair) + at) = w;
            if constexpr (LF_PAIR_FP16) {
              bad |= (__vcmpeq2(w.x & 0x7C007C00u, 0x7C007C00u) != 0) |
                     (__vcmpeq2(w.y & 0x7C007C00u, 0x7C007C00u) != 0);
            } else {
              bad |= (((((w.x & 0x7f807f80u) + 0x00800080u) | ((w.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u) != 0);
            }
          }
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmL; (void)tmR; (void)tmW; (void)sfL; (void)sfR; (void)sfW; (void)bias; (void)norm; (void)pair; (void)keep;
  (void)n; (void)Sp; (void)nI; (void)nJ; (void)ovf;
#endif
}

static lf_tu::TmaEncodeFn resolveWideTmaEncoder() {
  static std::mutex mu;
  static lf_tu::TmaEncodeFn fn = nullptr;
  static bool init = false;
  std::lock_guard<std::mutex> lk(mu);
  if (!init) {
    init = true;
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
    } else if (q == cudaDriverEntryPointSuccess && p != nullptr) {
      fn = reinterpret_cast<lf_tu::TmaEncodeFn>(p);
    }
  }
  return fn;
}

static bool tryMakeWideMap2D(CUtensorMap* m, const void* ptr, int cols, int rows, size_t rowBytes, int boxC, int boxR) {
  auto fn = resolveWideTmaEncoder();
  if (!fn || !m || !ptr || (((uintptr_t)ptr) & 15u) != 0 || cols <= 0 || rows <= 0 || (rowBytes & 15u) != 0)
    return false;
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)rowBytes };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1u, 1u };
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), dims, strides, box, elem,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool readyWideMx8() {
  int dev = 0, maj = 0, minr = 0, maxOpt = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || (minr != 0 && minr != 1)) return false;
  if (!resolveWideTmaEncoder()) return false;
  const int targetBin = maj * 10 + minr;

  cudaFuncAttributes ap{};
  if (cudaFuncGetAttributes(&ap, opm12WideMx8ProbeK) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (ap.binaryVersion != targetBin || ap.ptxVersion < 120 || ap.maxThreadsPerBlock != 32) return false;

  static std::mutex attrMu;
  auto prepAux = [&](const void* fn) -> bool {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return a.binaryVersion == targetBin && a.ptxVersion >= 120 && a.numRegs > 4;
  };
  if (!prepAux(reinterpret_cast<const void*>(opmPackLRWideMx8K)) ||
      !prepAux(reinterpret_cast<const void*>(quantOpmOutWideMx8K))) {
    return false;
  }

  auto prepMain = [&](const void* fn, size_t smem) -> bool {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4) return false;
    if (a.sharedSizeBytes + smem > (size_t)maxOpt) return false;
    {
      std::lock_guard<std::mutex> lk(attrMu);
      if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, smem) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return occ >= 1;
  };
  auto prepWidth = [&](auto cTag) -> bool {
    constexpr int CW = decltype(cTag)::value;
    constexpr size_t SM = WideLay::SMEM;
    return prepMain(reinterpret_cast<const void*>(opmFusedWideMx8K<CW, P16, false>), SM) &&
           prepMain(reinterpret_cast<const void*>(opmFusedWideMx8K<CW, P16, true>), SM) &&
           prepMain(reinterpret_cast<const void*>(opmFusedWideMx8K<CW, float, false>), SM) &&
           prepMain(reinterpret_cast<const void*>(opmFusedWideMx8K<CW, float, true>), SM);
  };
  return prepWidth(std::integral_constant<int, 256>{}) &&
         prepWidth(std::integral_constant<int, 320>{}) &&
         prepWidth(std::integral_constant<int, 384>{}) &&
         prepWidth(std::integral_constant<int, 448>{}) &&
         prepWidth(std::integral_constant<int, 512>{});
}

void packWOutWideMx8(const half* wOut, uint8_t* w8, uint32_t* sfW, int C, cudaStream_t stream, unsigned* ovf) {
  const int Cpad = (C + 127) & ~127;
  quantOpmOutWideMx8K<<<(unsigned)((Cpad * 8 + 255) / 256), 256, 0, stream>>>(wOut, w8, sfW, C, Cpad, ovf);
}

bool runWideMx8(int C, bool pair16, const half* L, const half* R, uint8_t* lrBuf, uint32_t* sfBuf,
                const uint8_t* w8, const uint32_t* sfW, const float* bias, const float* norm,
                float* pair, float* keep, int n, int S, bool after, unsigned* ovf, cudaStream_t stream) {
  if (C != 256 && C != 320 && C != 384 && C != 448 && C != 512) return false;
  if (n < 1 || S < 1 || !L || !R || !lrBuf || !sfBuf || !w8 || !sfW || !bias || !norm || !pair) return false;
  if ((((uintptr_t)L | (uintptr_t)R | (uintptr_t)bias) & 15u) != 0) return false;
  if (((uintptr_t)pair & (pair16 ? 7u : 15u)) != 0) return false;
  if (keep && ((((uintptr_t)keep) & 15u) != 0 || (void*)keep == (void*)pair)) return false;
  const int nI = (n + 15) / 16, nJ = (n + 3) / 4;
  const int Sp = (S + 127) & ~127;
  if (nI > 65535 || nJ > 65535 || (size_t)nI * (size_t)nJ > 0x7FFFFFFFull || (size_t)(Sp >> 7) > 65535u) return false;
  const int nLrows = nI * 512, nRrows = nJ * 128;
  const int Cpad = (C + 127) & ~127;

  uint8_t* Lt8 = lrBuf;
  uint8_t* Rt8 = lrBuf + (size_t)nLrows * (size_t)Sp;
  uint32_t* sfL = sfBuf;
  uint32_t* sfR = sfBuf + (size_t)(Sp >> 7) * (size_t)nLrows;

  CUtensorMap tmL{}, tmR{}, tmW{};
  if (!tryMakeWideMap2D(&tmL, Lt8, Sp, nLrows, (size_t)Sp, 64, 128) ||
      !tryMakeWideMap2D(&tmR, Rt8, Sp, nRrows, (size_t)Sp, 64, 128) ||
      !tryMakeWideMap2D(&tmW, w8, 1024, Cpad, 1024, 64, 128)) {
    return false;
  }

  opmPackLRWideMx8K<<<dim3((unsigned)(nI * 16), (unsigned)(Sp >> 7)), 256, 0, stream>>>(
      L, R, Lt8, sfL, Rt8, sfR, n, S, Sp, nI, nJ, ovf);

  const dim3 grid((unsigned)((size_t)nI * (size_t)nJ));
  auto dispatch = [&](auto cTag) {
    constexpr int CW = decltype(cTag)::value;
    if (pair16) {
      if (after) opmFusedWideMx8K<CW, P16, true><<<grid, 256, MX_WIDE_SMEM, stream>>>(tmL, tmR, tmW, sfL, sfR, sfW, bias, norm, pair, keep, n, Sp, nI, nJ, ovf);
      else       opmFusedWideMx8K<CW, P16, false><<<grid, 256, MX_WIDE_SMEM, stream>>>(tmL, tmR, tmW, sfL, sfR, sfW, bias, norm, pair, keep, n, Sp, nI, nJ, ovf);
    } else {
      if (after) opmFusedWideMx8K<CW, float, true><<<grid, 256, MX_WIDE_SMEM, stream>>>(tmL, tmR, tmW, sfL, sfR, sfW, bias, norm, pair, keep, n, Sp, nI, nJ, ovf);
      else       opmFusedWideMx8K<CW, float, false><<<grid, 256, MX_WIDE_SMEM, stream>>>(tmL, tmR, tmW, sfL, sfR, sfW, bias, norm, pair, keep, n, Sp, nI, nJ, ovf);
    }
  };
  if (C == 256)      dispatch(std::integral_constant<int, 256>{});
  else if (C == 320) dispatch(std::integral_constant<int, 320>{});
  else if (C == 384) dispatch(std::integral_constant<int, 384>{});
  else if (C == 448) dispatch(std::integral_constant<int, 448>{});
  else               dispatch(std::integral_constant<int, 512>{});
  return true;
}
#endif
}  // namespace opm12
#endif
