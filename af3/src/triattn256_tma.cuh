// triattn256_tma.cuh - sm_90+ (Blackwell sm_120+) TMA warp-specialized fused 2-pass C=256 (H=8, D=32) triangle attention:
//   Pass 1 (kvBias256E4m3K):       LN(pair) -> K [n*8, n_pad, 32] (e4m3), V [n*8, n_pad, 32] (e4m3), bias [8, n, stride] (FP16)
//   Pass 2 (fusedTriAttn256TmaK):  2 consumer warpgroups (RR=2 batch slices, 256 threads) + 1 TMA producer warp (32 threads) = 288 threads.
//                                  98432 B (~96.1 KB) SMEM:
//                                    - Phase 1 (Single LN + Q/G -> regs): [0..65536) Y[2,64,256] FP16 | [65536..98304) W[2,32,256] FP16
//                                    - Phase 2 (FlashAttn + Gate):        [0..65536) 8 heads x 8KB ([Q_h 4KB | SG_h 4KB] -> gated O_h 8KB FP16)
//                                                                         [65536..98304) 2-stage TMA (2 x 16KB: B[64,64] 8KB | K[2,64,32] 4KB | V[2,64,32] 4KB)
//                                    - Phase 4 (OutProj + residual add):  [0..65536) gated O[8,2,64,32] FP16 | [65536..81920) WO[2,16,256] FP16 | [81920..86016) out_stg[2,64,16] BF16
//                                  Templated on PairT (bf16 | float) and FP8_MMA (true: e4m3 m16n8k32; false: f16 m16n8k16).
//                                  Opt-out via AF3_TRIATTN256_TMA=0; FP8 opt-out via AF3_TRIATTN256_FP8=0.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <array>
#include <cstdint>
#include <cmath>
#include <map>
#include <type_traits>

namespace triattn256tma {

using bf16 = __nv_bfloat16;

#define TAT256_DEVI __device__ __forceinline__

TAT256_DEVI float sigm_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + __expf(-x)));
  return r;
}

TAT256_DEVI uint32_t ex2_h2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
#else
  return x;
#endif
}

TAT256_DEVI __half2 u2h2(uint32_t x) { return *reinterpret_cast<__half2*>(&x); }
TAT256_DEVI uint32_t h2u(__half2 x)  { return *reinterpret_cast<uint32_t*>(&x); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
TAT256_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
  return r;
}
TAT256_DEVI uint32_t unpack_e4m3x2(uint16_t x) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(x));
  return r;
}
TAT256_DEVI uint32_t pack_e4m3x2_h2(uint32_t h) {
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h));
  return (uint32_t)d;
}
#endif

// 256-col FP16 row swizzle (32 chunks of 8 halves, XOR by row & 7 within each 64-half group)
TAT256_DEVI int swz256(int row, int col8)  { return row * 256 + ((col8 ^ (row & 7)) * 8); }
// TMA 128B swizzle for [64, 64] FP16 (128B/row = 8 chunks of 8 halves, XOR by row & 7)
TAT256_DEVI int swz128B(int row, int col8) { return row * 64  + ((col8 ^ (row & 7)) * 8); }
// 64B swizzle for [64, 32] FP16 (64B/row = 4 chunks of 8 halves, XOR by (row >> 1) & 3)
TAT256_DEVI int swz64B(int row, int col8)  { return row * 32  + ((col8 ^ ((row >> 1) & 3)) * 8); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
TAT256_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TAT256_DEVI void barInit(uint64_t* b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory");
}
TAT256_DEVI void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory");
}
TAT256_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TAT256_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TAT256_DEVI void tma3(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(su(dst)), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TAT256_DEVI void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(su(smem_ptr)), "l"(gmem_ptr) : "memory");
}
TAT256_DEVI void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su(p)));
}
TAT256_DEVI void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(r0), "=r"(r1) : "r"(su(p)));
}
TAT256_DEVI void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su(p)));
}
TAT256_DEVI void mma_f16_k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TAT256_DEVI void mma_f16h_k16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TAT256_DEVI void mma_lsum_k16(float& l0, float& l2, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  constexpr uint32_t ONES_H2 = 0x3c003c00u;
  float d1, d3;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, 0f00000000, %2, 0f00000000};"
      : "+f"(l0), "=f"(d1), "+f"(l2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(ONES_H2), "r"(ONES_H2));
  (void)d1; (void)d3;
}
TAT256_DEVI void mma_e4m3h_k32(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TAT256_DEVI void mma_e4m3f_k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
TAT256_DEVI void mma_lsum_e4m3_k32(float& l0, float& l2, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  constexpr uint32_t ONES_E4M3 = 0x38383838u;  // 4 x e4m3(1.0)
  float d1, d3;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, 0f00000000, %2, 0f00000000};"
      : "+f"(l0), "=f"(d1), "+f"(l2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(ONES_E4M3), "r"(ONES_E4M3));
  (void)d1; (void)d3;
}
TAT256_DEVI void cSync256() {
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
}
#endif

__global__ void transpose256K(const half* __restrict__ src, half* __restrict__ dst) {
  int r = blockIdx.x, c = threadIdx.x;
  dst[c * 256 + r] = src[r * 256 + c];
}

__global__ void packBiasW256K(const half* __restrict__ src, half* __restrict__ dst) {
  int r = blockIdx.x, c = threadIdx.x;
  dst[r * 256 + c] = src[c * 8 + r];
}

struct TmaParams {
  CUtensorMap mk;   // K_in:    [n*8, n_pad, 32]  uint8 e4m3, box {32, 64, 1}, 32B swizzle
  CUtensorMap mv;   // V_in:    [n*8, n_pad, 32]  uint8 e4m3, box {32, 64, 1}, 32B swizzle
  CUtensorMap mb;   // bias_in: [8, n, stride]    f16,        box {64, 64, 1}, 128B swizzle
};

// Pass 1: LN(pair[n*n, 256]) -> K_e4m3 [n*8, n_pad, 32], V_e4m3 [n*8, n_pad, 32], bias_f16 [8, n, stride]
// 256 threads (8 warps, BM=128 rows), 98304 B SMEM (Y[128,256] 64KB + W0[32,256] 16KB + W1[32,256] 16KB).
template <class PairT>
__global__ void __launch_bounds__(256, 1) kvBias256E4m3K(
    const PairT* __restrict__ pair, const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const half* __restrict__ wk, const half* __restrict__ wv_t, const half* __restrict__ wb_t,
    uint8_t* __restrict__ K_out, uint8_t* __restrict__ V_out, half* __restrict__ bias_out,
    int n, int n_pad, int stride, bool tr, bool swapBias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int BM = 128;
  extern __shared__ char smem_raw[];
  half* Y  = reinterpret_cast<half*>(smem_raw);          // 65536 B (128 x 256)
  half* W0 = reinterpret_cast<half*>(smem_raw + 65536);  // 16384 B (32 x 256)
  half* W1 = reinterpret_cast<half*>(smem_raw + 81920);  // 16384 B (32 x 256)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t pairs = (size_t)n * n;
  const size_t p0 = (size_t)blockIdx.x * BM;
  if (p0 >= pairs) return;

  {
    const float4 s_lo = *reinterpret_cast<const float4*>(ln_s + lane * 8);
    const float4 s_hi = *reinterpret_cast<const float4*>(ln_s + lane * 8 + 4);
    const float4 o_lo = *reinterpret_cast<const float4*>(ln_o + lane * 8);
    const float4 o_hi = *reinterpret_cast<const float4*>(ln_o + lane * 8 + 4);
    #pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      int r = warp * 16 + i;
      float f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f6 = 0, f7 = 0;
      if (p0 + r < pairs) {
        if constexpr (std::is_same_v<PairT, bf16>) {
          uint4 v = *reinterpret_cast<const uint4*>(pair + (p0 + r) * 256 + lane * 8);
          float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
          float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
          float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
          float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
          f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
          f4 = c.x; f5 = c.y; f6 = d.x; f7 = d.y;
        } else {
          float4 v0 = *reinterpret_cast<const float4*>(pair + (p0 + r) * 256 + lane * 8);
          float4 v1 = *reinterpret_cast<const float4*>(pair + (p0 + r) * 256 + lane * 8 + 4);
          f0 = v0.x; f1 = v0.y; f2 = v0.z; f3 = v0.w;
          f4 = v1.x; f5 = v1.y; f6 = v1.z; f7 = v1.w;
        }
      }
      float sum = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
      float mean = sum * (1.0f / 256.0f);
      f0 -= mean; f1 -= mean; f2 -= mean; f3 -= mean;
      f4 -= mean; f5 -= mean; f6 -= mean; f7 -= mean;
      float var = ((f0*f0 + f1*f1) + (f2*f2 + f3*f3)) + ((f4*f4 + f5*f5) + (f6*f6 + f7*f7));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffff, var, off);
      float inv = rsqrtf(var * (1.0f / 256.0f) + 1e-5f);
      half2 h0 = __floats2half2_rn(f0 * inv * s_lo.x + o_lo.x, f1 * inv * s_lo.y + o_lo.y);
      half2 h1 = __floats2half2_rn(f2 * inv * s_lo.z + o_lo.z, f3 * inv * s_lo.w + o_lo.w);
      half2 h2 = __floats2half2_rn(f4 * inv * s_hi.x + o_hi.x, f5 * inv * s_hi.y + o_hi.y);
      half2 h3 = __floats2half2_rn(f6 * inv * s_hi.z + o_hi.z, f7 * inv * s_hi.w + o_hi.w);
      *reinterpret_cast<uint4*>(Y + swz256(r, lane)) = {
          *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
          *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3)};
    }
  }

  const int wr0 = tid >> 5, wc8 = tid & 31;  // 8 rows x 32 chunks of 8 halves = 256 cols
  auto load_w32 = [&](half* dst, const half* src) {
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = it * 8 + wr0;
      cp_async_ca_16(dst + swz256(r, wc8), src + r * 256 + wc8 * 8);
    }
    asm volatile("cp.async.commit_group;");
  };
  auto load_wb = [&](half* dst, const half* src) {
    cp_async_ca_16(dst + swz256(wr0, wc8), src + wr0 * 256 + wc8 * 8);
    asm volatile("cp.async.commit_group;");
  };

  const int my_row0 = warp * 16;
  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int g = lane >> 2, t = lane & 3;

  size_t p_lo = p0 + my_row0 + g;
  size_t p_hi = p0 + my_row0 + g + 8;
  int a_lo = (int)(p_lo / n), b_lo = (int)(p_lo % n);
  int a_hi = (int)(p_hi / n), b_hi = (int)(p_hi % n);
  size_t kv_lo = ((size_t)(tr ? b_lo : a_lo) * 8) * n_pad + (tr ? a_lo : b_lo);
  size_t kv_hi = ((size_t)(tr ? b_hi : a_hi) * 8) * n_pad + (tr ? a_hi : b_hi);
  size_t bi_lo = (size_t)(swapBias ? b_lo : a_lo) * stride + (swapBias ? a_lo : b_lo);
  size_t bi_hi = (size_t)(swapBias ? b_hi : a_hi) * stride + (swapBias ? a_hi : b_hi);
  size_t head_kv_stride = (size_t)n_pad * 32;
  size_t head_b_stride  = (size_t)n * stride;

  __syncthreads();
  load_w32(W0, wk);

  #pragma unroll 1
  for (int slab = 0; slab < 16; ++slab) {
    if (slab < 7)       load_w32(W1, wk   + (slab + 1) * 32 * 256);
    else if (slab == 7) load_w32(W1, wv_t);
    else if (slab < 15) load_w32(W1, wv_t + (slab - 7) * 32 * 256);
    else                load_wb(W1, wb_t);
    asm volatile("cp.async.wait_group 1;\n");
    __syncthreads();

    float acc[4][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      int k8 = k * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, Y + swz256(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, W0 + swz256(j * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);
      }
    }

    int h = slab & 7;
    if (slab < 8) {
      if (p_lo < pairs) {
        uint8_t* row_ptr = K_out + kv_lo * 32 + h * head_kv_stride;
        uint32_t w0 = (uint32_t)pack_e4m3x2(acc[0][0], acc[0][1]) | ((uint32_t)pack_e4m3x2(acc[1][0], acc[1][1]) << 16);
        uint32_t w1 = (uint32_t)pack_e4m3x2(acc[2][0], acc[2][1]) | ((uint32_t)pack_e4m3x2(acc[3][0], acc[3][1]) << 16);
        *reinterpret_cast<uint32_t*>(row_ptr + t * 4)      = w0;
        *reinterpret_cast<uint32_t*>(row_ptr + 16 + t * 4) = w1;
      }
      if (p_hi < pairs) {
        uint8_t* row_ptr = K_out + kv_hi * 32 + h * head_kv_stride;
        uint32_t w0 = (uint32_t)pack_e4m3x2(acc[0][2], acc[0][3]) | ((uint32_t)pack_e4m3x2(acc[1][2], acc[1][3]) << 16);
        uint32_t w1 = (uint32_t)pack_e4m3x2(acc[2][2], acc[2][3]) | ((uint32_t)pack_e4m3x2(acc[3][2], acc[3][3]) << 16);
        *reinterpret_cast<uint32_t*>(row_ptr + t * 4)      = w0;
        *reinterpret_cast<uint32_t*>(row_ptr + 16 + t * 4) = w1;
      }
    } else {
      if (p_lo < pairs) {
        uint8_t* row_ptr = V_out + kv_lo * 32 + h * head_kv_stride;
        uint32_t w0 = (uint32_t)pack_e4m3x2(acc[0][0], acc[1][0]) | ((uint32_t)pack_e4m3x2(acc[0][1], acc[1][1]) << 16);
        uint32_t w1 = (uint32_t)pack_e4m3x2(acc[2][0], acc[3][0]) | ((uint32_t)pack_e4m3x2(acc[2][1], acc[3][1]) << 16);
        *reinterpret_cast<uint32_t*>(row_ptr + t * 4)      = w0;
        *reinterpret_cast<uint32_t*>(row_ptr + 16 + t * 4) = w1;
      }
      if (p_hi < pairs) {
        uint8_t* row_ptr = V_out + kv_hi * 32 + h * head_kv_stride;
        uint32_t w0 = (uint32_t)pack_e4m3x2(acc[0][2], acc[1][2]) | ((uint32_t)pack_e4m3x2(acc[0][3], acc[1][3]) << 16);
        uint32_t w1 = (uint32_t)pack_e4m3x2(acc[2][2], acc[3][2]) | ((uint32_t)pack_e4m3x2(acc[2][3], acc[3][3]) << 16);
        *reinterpret_cast<uint32_t*>(row_ptr + t * 4)      = w0;
        *reinterpret_cast<uint32_t*>(row_ptr + 16 + t * 4) = w1;
      }
    }
    __syncthreads();
    half* tmp = W0; W0 = W1; W1 = tmp;
  }

  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();
  float fb[4] = {0, 0, 0, 0};
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    int k8 = k * 2;
    uint32_t a0, a1, a2, a3;
    ldmatrix_x4(a0, a1, a2, a3, Y + swz256(my_row0 + ld_r, k8 + ld_k));
    uint32_t b0, b1;
    ldmatrix_x2(b0, b1, W0 + swz256(wb_r, k8 + wb_k));
    mma_f16_k16(fb[0], fb[1], fb[2], fb[3], a0, a1, a2, a3, b0, b1);
  }
  constexpr float L2E = 1.4426950408889634f;
  int h0 = t * 2, h1 = t * 2 + 1;
  if (p_lo < pairs) {
    bias_out[h0 * head_b_stride + bi_lo] = __float2half(fb[0] * L2E);
    bias_out[h1 * head_b_stride + bi_lo] = __float2half(fb[1] * L2E);
  }
  if (p_hi < pairs) {
    bias_out[h0 * head_b_stride + bi_hi] = __float2half(fb[2] * L2E);
    bias_out[h1 * head_b_stride + bi_hi] = __float2half(fb[3] * L2E);
  }
#else
  (void)pair; (void)ln_s; (void)ln_o; (void)wk; (void)wv_t; (void)wb_t;
  (void)K_out; (void)V_out; (void)bias_out; (void)n; (void)n_pad; (void)stride; (void)tr; (void)swapBias;
  __trap();
#endif
}

// Pass 2 (RR=2, single-pass fused Q+G in regs, double-buffered W, 2-stage TMA):
// Templated on PairT (bf16 | float) and FP8_MMA (true: direct e4m3 m16n8k32; false: 16-bit f16 m16n8k16).
// 288 threads (8 consumer warps = 2 batch slices + 1 TMA producer warp), 98432 B SMEM.
template <class PairT, bool FP8_MMA>
__global__ void __launch_bounds__(288, 1) fusedTriAttn256Tma_rr2K(
    const PairT* __restrict__ pair_in, PairT* __restrict__ pair_out,
    const float* __restrict__ ln_s, const float* __restrict__ ln_o,
    const half* __restrict__ wq, const half* __restrict__ wg, const float* __restrict__ gb,
    const half* __restrict__ wo_t, const float* __restrict__ ob,
    const __grid_constant__ TmaParams tma,
    int n, bool tr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int BQ = 64, BK = 64, RR = 2;
  constexpr int STAGE_BYTES = 16384;  // 8192 (B f16) + 4096 (2x K e4m3) + 4096 (2x V e4m3)
  extern __shared__ __align__(1024) char smem_raw[];

  uint64_t* bars = reinterpret_cast<uint64_t*>(smem_raw + 98304);
  uint64_t* produced  = bars + 0;  // [2]
  uint64_t* consumed  = bars + 2;  // [2]
  uint64_t* q_done    = bars + 4;  // [1]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  constexpr int GRP = 12;
  const int nbg = (n + RR - 1) / RR;
  const int g_id = blockIdx.y;
  const int bg0 = g_id * GRP;
  const int grp_sz = min(GRP, nbg - bg0);
  const int q_blk = blockIdx.x / grp_sz;
  const int bg = bg0 + (blockIdx.x % grp_sz);
  const int q0 = q_blk * BQ;
  const int b0 = bg * RR;
  if (q0 >= n || b0 >= n) return;
  const int b1 = (b0 + 1 < n) ? (b0 + 1) : b0;
  const int nk = (n + BK - 1) / BK;

  if (tid == 0) {
    barInit(&produced[0], 1);
    barInit(&produced[1], 1);
    barInit(&consumed[0], 256);
    barInit(&consumed[1], 256);
    barInit(q_done, 256);
  }
  __syncthreads();

  // ==================== PRODUCER WARP (warp == 8) ====================
  if (warp == 8) {
    if (lane == 0) {
      barWait(q_done, 0);
      uint32_t cons_phase[2] = {0, 0};
      int step = 0;
      for (int h = 0; h < 8; ++h) {
        int bh0 = b0 * 8 + h, bh1 = b1 * 8 + h;
        for (int kb = 0; kb < nk; ++kb) {
          int st = step & 1;
          if (step >= 2) {
            barWait(&consumed[st], cons_phase[st]);
            cons_phase[st] ^= 1;
          }
          char* st_ptr = smem_raw + 65536 + st * STAGE_BYTES;
          int k0 = kb * BK;
          barExpect(&produced[st], STAGE_BYTES);
          tma3(st_ptr +     0, &tma.mb, &produced[st], k0, q0, h);
          tma3(st_ptr +  8192, &tma.mk, &produced[st], 0,  k0, bh0);
          tma3(st_ptr + 10240, &tma.mk, &produced[st], 0,  k0, bh1);
          tma3(st_ptr + 12288, &tma.mv, &produced[st], 0,  k0, bh0);
          tma3(st_ptr + 14336, &tma.mv, &produced[st], 0,  k0, bh1);
          ++step;
        }
      }
    }
    return;
  }

  // ==================== CONSUMER WARPGROUPS (warps 0..7, 256 threads) ====================
  const int slot = warp >> 2;          // 0 or 1
  const int w_in = warp & 3;           // 0..3 within slot
  const int my_row0 = w_in * 16;
  const int b_my = b0 + slot;

  const int ld_r = lane & 15, ld_k = lane >> 4;
  const int wb_r = lane & 7,  wb_k = (lane >> 3) & 1;
  const int qm   = lane >> 3;
  const int g = lane >> 2, t = lane & 3;

  const int wr0 = tid >> 5, wc8 = tid & 31;
  auto load_w32_into = [&](half* dst, const half* src) {
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int r = it * 8 + wr0;
      cp_async_ca_16(dst + swz256(r, wc8), src + r * 256 + wc8 * 8);
    }
    asm volatile("cp.async.commit_group;");
  };
  auto load_w16_into = [&](half* dst, const half* src) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int r = it * 8 + wr0;
      cp_async_ca_16(dst + swz256(r, wc8), src + r * 256 + wc8 * 8);
    }
    asm volatile("cp.async.commit_group;");
  };

  // ==================== Phase 1: Single LN + Q (e4m3 regs) + G (uint8 sigm regs) ====================
  half* Y_my = reinterpret_cast<half*>(smem_raw + slot * 32768);
  half* W0   = reinterpret_cast<half*>(smem_raw + 65536);
  half* W1   = reinterpret_cast<half*>(smem_raw + 81920);

  load_w32_into(W0, wq);
  {
    const float4 s_lo = *reinterpret_cast<const float4*>(ln_s + lane * 8);
    const float4 s_hi = *reinterpret_cast<const float4*>(ln_s + lane * 8 + 4);
    const float4 o_lo = *reinterpret_cast<const float4*>(ln_o + lane * 8);
    const float4 o_hi = *reinterpret_cast<const float4*>(ln_o + lane * 8 + 4);
    #pragma unroll 4
    for (int i = 0; i < 16; ++i) {
      int r = my_row0 + i;
      int qr = q0 + r;
      float f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f6 = 0, f7 = 0;
      if (qr < n && b_my < n) {
        size_t idx = tr ? ((size_t)qr * n + b_my) : ((size_t)b_my * n + qr);
        if constexpr (std::is_same_v<PairT, bf16>) {
          uint4 v = *reinterpret_cast<const uint4*>(pair_in + idx * 256 + lane * 8);
          float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
          float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
          float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
          float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
          f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
          f4 = c.x; f5 = c.y; f6 = d.x; f7 = d.y;
        } else {
          float4 v0 = *reinterpret_cast<const float4*>(pair_in + idx * 256 + lane * 8);
          float4 v1 = *reinterpret_cast<const float4*>(pair_in + idx * 256 + lane * 8 + 4);
          f0 = v0.x; f1 = v0.y; f2 = v0.z; f3 = v0.w;
          f4 = v1.x; f5 = v1.y; f6 = v1.z; f7 = v1.w;
        }
      }
      float sum = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
      float mean = sum * (1.0f / 256.0f);
      f0 -= mean; f1 -= mean; f2 -= mean; f3 -= mean;
      f4 -= mean; f5 -= mean; f6 -= mean; f7 -= mean;
      float var = ((f0*f0 + f1*f1) + (f2*f2 + f3*f3)) + ((f4*f4 + f5*f5) + (f6*f6 + f7*f7));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffff, var, off);
      float inv = rsqrtf(var * (1.0f / 256.0f) + 1e-5f);
      half2 h0 = __floats2half2_rn(f0 * inv * s_lo.x + o_lo.x, f1 * inv * s_lo.y + o_lo.y);
      half2 h1 = __floats2half2_rn(f2 * inv * s_lo.z + o_lo.z, f3 * inv * s_lo.w + o_lo.w);
      half2 h2 = __floats2half2_rn(f4 * inv * s_hi.x + o_hi.x, f5 * inv * s_hi.y + o_hi.y);
      half2 h3 = __floats2half2_rn(f6 * inv * s_hi.z + o_hi.z, f7 * inv * s_hi.w + o_hi.w);
      *reinterpret_cast<uint4*>(Y_my + swz256(r, lane)) = {
          *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
          *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3)};
    }
  }

  constexpr float Q_SCALE_L2E = 0.25503486600153495f;
  uint32_t q_lo[8][2], q_hi[8][2];
  uint32_t sg_lo[8][2], sg_hi[8][2];
  auto pack_u8x4 = [](float a, float b, float c, float d) -> uint32_t {
    return ((uint32_t)__float2uint_rn(a * 255.0f)) |
           ((uint32_t)__float2uint_rn(b * 255.0f) << 8) |
           ((uint32_t)__float2uint_rn(c * 255.0f) << 16) |
           ((uint32_t)__float2uint_rn(d * 255.0f) << 24);
  };

  // 16 slabs: 0..7 = wq (packs Q e4m3 into q_lo/q_hi regs), 8..15 = wg (packs sigm(G) into sg_lo/sg_hi regs)
  #pragma unroll
  for (int slab = 0; slab < 16; ++slab) {
    if (slab < 7)       load_w32_into(W1, wq + (slab + 1) * 32 * 256);
    else if (slab == 7) load_w32_into(W1, wg);
    else if (slab < 15) load_w32_into(W1, wg + (slab - 7) * 32 * 256);
    if (slab < 15) asm volatile("cp.async.wait_group 1;\n");
    else           asm volatile("cp.async.wait_group 0;\n");
    cSync256();

    float acc[4][4] = {{0}};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      int k8 = k * 2;
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, Y_my + swz256(my_row0 + ld_r, k8 + ld_k));
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t b0r, b1r;
        ldmatrix_x2(b0r, b1r, W0 + swz256(j * 8 + wb_r, k8 + wb_k));
        mma_f16_k16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0r, b1r);
      }
    }

    int h = slab & 7;
    if (slab < 8) {
      q_lo[h][0] = (uint32_t)pack_e4m3x2(acc[0][0] * Q_SCALE_L2E, acc[0][1] * Q_SCALE_L2E) |
                   ((uint32_t)pack_e4m3x2(acc[1][0] * Q_SCALE_L2E, acc[1][1] * Q_SCALE_L2E) << 16);
      q_lo[h][1] = (uint32_t)pack_e4m3x2(acc[2][0] * Q_SCALE_L2E, acc[2][1] * Q_SCALE_L2E) |
                   ((uint32_t)pack_e4m3x2(acc[3][0] * Q_SCALE_L2E, acc[3][1] * Q_SCALE_L2E) << 16);
      q_hi[h][0] = (uint32_t)pack_e4m3x2(acc[0][2] * Q_SCALE_L2E, acc[0][3] * Q_SCALE_L2E) |
                   ((uint32_t)pack_e4m3x2(acc[1][2] * Q_SCALE_L2E, acc[1][3] * Q_SCALE_L2E) << 16);
      q_hi[h][1] = (uint32_t)pack_e4m3x2(acc[2][2] * Q_SCALE_L2E, acc[2][3] * Q_SCALE_L2E) |
                   ((uint32_t)pack_e4m3x2(acc[3][2] * Q_SCALE_L2E, acc[3][3] * Q_SCALE_L2E) << 16);
    } else {
      float gb00 = gb ? gb[h * 32 +  0 + t * 2] : 0.0f, gb01 = gb ? gb[h * 32 +  1 + t * 2] : 0.0f;
      float gb10 = gb ? gb[h * 32 +  8 + t * 2] : 0.0f, gb11 = gb ? gb[h * 32 +  9 + t * 2] : 0.0f;
      float gb20 = gb ? gb[h * 32 + 16 + t * 2] : 0.0f, gb21 = gb ? gb[h * 32 + 17 + t * 2] : 0.0f;
      float gb30 = gb ? gb[h * 32 + 24 + t * 2] : 0.0f, gb31 = gb ? gb[h * 32 + 25 + t * 2] : 0.0f;
      sg_lo[h][0] = pack_u8x4(sigm_fast(acc[0][0] + gb00), sigm_fast(acc[0][1] + gb01),
                              sigm_fast(acc[1][0] + gb10), sigm_fast(acc[1][1] + gb11));
      sg_lo[h][1] = pack_u8x4(sigm_fast(acc[2][0] + gb20), sigm_fast(acc[2][1] + gb21),
                              sigm_fast(acc[3][0] + gb30), sigm_fast(acc[3][1] + gb31));
      sg_hi[h][0] = pack_u8x4(sigm_fast(acc[0][2] + gb00), sigm_fast(acc[0][3] + gb01),
                              sigm_fast(acc[1][2] + gb10), sigm_fast(acc[1][3] + gb11));
      sg_hi[h][1] = pack_u8x4(sigm_fast(acc[2][2] + gb20), sigm_fast(acc[2][3] + gb21),
                              sigm_fast(acc[3][2] + gb30), sigm_fast(acc[3][3] + gb31));
    }
    cSync256();
    half* tmp = W0; W0 = W1; W1 = tmp;
  }

  // Spill Q and SG from registers into [0..65536) (overwriting Y_smem, which is no longer needed)
  #pragma unroll
  for (int h = 0; h < 8; ++h) {
    uint8_t* q_dst  = reinterpret_cast<uint8_t*>(smem_raw + h * 8192 + slot * 2048);
    uint8_t* sg_dst = reinterpret_cast<uint8_t*>(smem_raw + h * 8192 + 4096 + slot * 2048);
    *reinterpret_cast<uint32_t*>(q_dst  + (my_row0 + g)     * 32 +      t * 4) = q_lo[h][0];
    *reinterpret_cast<uint32_t*>(q_dst  + (my_row0 + g)     * 32 + 16 + t * 4) = q_lo[h][1];
    *reinterpret_cast<uint32_t*>(q_dst  + (my_row0 + g + 8) * 32 +      t * 4) = q_hi[h][0];
    *reinterpret_cast<uint32_t*>(q_dst  + (my_row0 + g + 8) * 32 + 16 + t * 4) = q_hi[h][1];
    *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g)     * 32 +      t * 4) = sg_lo[h][0];
    *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g)     * 32 + 16 + t * 4) = sg_lo[h][1];
    *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g + 8) * 32 +      t * 4) = sg_hi[h][0];
    *reinterpret_cast<uint32_t*>(sg_dst + (my_row0 + g + 8) * 32 + 16 + t * 4) = sg_hi[h][1];
  }
  cSync256();
  barArrive(q_done);

  // ==================== Phase 2: FlashAttention + Fused Gate Epilogue ====================
  uint32_t prod_phase[2] = {0, 0};
  int step = 0;
  const int b_row = my_row0 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int b_c   = lane >> 4;

  #pragma unroll 1
  for (int h = 0; h < 8; ++h) {
    const uint8_t* q_src = reinterpret_cast<const uint8_t*>(smem_raw + h * 8192 + slot * 2048);
    uint32_t qa0, qa1, qa2, qa3;
    ldmatrix_x4(qa0, qa1, qa2, qa3, q_src + (my_row0 + ld_r) * 32 + ld_k * 16);

    if constexpr (FP8_MMA) {
      float o_acc[4][4] = {{0}};
      float m_lo = -1e30f, m_hi = -1e30f;
      float l_lo = 0.0f,   l_hi = 0.0f;

      for (int kb = 0; kb < nk; ++kb) {
        const int cur_st = step & 1;
        barWait(&produced[cur_st], prod_phase[cur_st]);
        prod_phase[cur_st] ^= 1;
        ++step;

        const char* st_ptr = smem_raw + 65536 + cur_st * STAGE_BYTES;
        const half* B_s  = reinterpret_cast<const half*>(st_ptr + 0);
        const uint8_t* K_my = reinterpret_cast<const uint8_t*>(st_ptr + 8192 + slot * 2048);
        const uint8_t* V_my = reinterpret_cast<const uint8_t*>(st_ptr + 12288 + slot * 2048);

        uint32_t sh[8][2];
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
          ldmatrix_x4(sh[j][0], sh[j][1], sh[j + 1][0], sh[j + 1][1], B_s + swz128B(b_row, j + b_c));
        }

        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
          uint32_t kb0, kb1, kb2, kb3;
          int key = j * 8 + (qm >> 1) * 8 + (lane & 7);
          int c16 = (qm & 1) ^ ((key >> 2) & 1);
          ldmatrix_x4(kb0, kb1, kb2, kb3, K_my + key * 32 + c16 * 16);
          mma_e4m3h_k32(sh[j][0],     sh[j][1],     qa0, qa1, qa2, qa3, kb0, kb1);
          mma_e4m3h_k32(sh[j + 1][0], sh[j + 1][1], qa0, qa1, qa2, qa3, kb2, kb3);
        }

        const int k0 = kb * BK;
        if (k0 + BK > n) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + t * 2;
            if (k0 + col >= n) {
              sh[j][0] = 0xfc00fc00u;
              sh[j][1] = 0xfc00fc00u;
            } else if (k0 + col + 1 >= n) {
              sh[j][0] = (sh[j][0] & 0xFFFFu) | 0xfc000000u;
              sh[j][1] = (sh[j][1] & 0xFFFFu) | 0xfc000000u;
            }
          }
        }

        __half2 mx0 = u2h2(sh[0][0]), mx1 = u2h2(sh[0][1]);
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
          mx0 = __hmax2(mx0, u2h2(sh[j][0]));
          mx1 = __hmax2(mx1, u2h2(sh[j][1]));
        }
        float t0 = fmaxf(__low2float(mx0), __high2float(mx0));
        float t1 = fmaxf(__low2float(mx1), __high2float(mx1));

        __half2 hn0, hn1;
        bool full = (kb == 0) || __any_sync(0xffffffff, (t0 > m_lo + 0.5f) || (t1 > m_hi + 0.5f));
        if (!full) {
          hn0 = __float2half2_rn(m_lo - 8.0f);
          hn1 = __float2half2_rn(m_hi - 8.0f);
        } else {
          t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 2));
          t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 1));
          t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 1));
          if (kb == 0) {
            m_lo = __half2float(__float2half(t0));
            m_hi = __half2float(__float2half(t1));
          } else {
            float n0 = __half2float(__float2half(fmaxf(m_lo, t0)));
            float n1 = __half2float(__float2half(fmaxf(m_hi, t1)));
            float c0 = exp2f(m_lo - n0);
            float c1 = exp2f(m_hi - n1);
            m_lo = n0; m_hi = n1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              o_acc[j][0] *= c0; o_acc[j][1] *= c0;
              o_acc[j][2] *= c1; o_acc[j][3] *= c1;
            }
            l_lo *= c0;
            l_hi *= c1;
          }
          hn0 = __float2half2_rn(m_lo - 8.0f);
          hn1 = __float2half2_rn(m_hi - 8.0f);
        }

        #pragma unroll
        for (int tk = 0; tk < 2; ++tk) {
          auto e = [&](int nt, int hr) -> uint32_t {
            return pack_e4m3x2_h2(ex2_h2(h2u(__hsub2(u2h2(sh[nt][hr]), hr ? hn1 : hn0))));
          };
          uint32_t pa0 = e(4 * tk + 0, 0) | (e(4 * tk + 1, 0) << 16);
          uint32_t pa1 = e(4 * tk + 0, 1) | (e(4 * tk + 1, 1) << 16);
          uint32_t pa2 = e(4 * tk + 2, 0) | (e(4 * tk + 3, 0) << 16);
          uint32_t pa3 = e(4 * tk + 2, 1) | (e(4 * tk + 3, 1) << 16);
          mma_lsum_e4m3_k32(l_lo, l_hi, pa0, pa1, pa2, pa3);

          uint32_t v0, v1, v2, v3, u0, u1, u2, u3;
          int vk0 = tk * 32 + wb_k * 8 + wb_r;
          int vk1 = vk0 + 16;
          int vc0 = (lane >> 4) ^ ((vk0 >> 2) & 1);
          int vc1 = (lane >> 4) ^ ((vk1 >> 2) & 1);
          ldmatrix_x4_trans(v0, v1, v2, v3, V_my + vk0 * 32 + vc0 * 16);
          ldmatrix_x4_trans(u0, u1, u2, u3, V_my + vk1 * 32 + vc1 * 16);
          mma_e4m3f_k32(o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3], pa0, pa1, pa2, pa3,
                        __byte_perm(v0, v1, 0x6420u), __byte_perm(u0, u1, 0x6420u));
          mma_e4m3f_k32(o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3], pa0, pa1, pa2, pa3,
                        __byte_perm(v0, v1, 0x7531u), __byte_perm(u0, u1, 0x7531u));
          mma_e4m3f_k32(o_acc[2][0], o_acc[2][1], o_acc[2][2], o_acc[2][3], pa0, pa1, pa2, pa3,
                        __byte_perm(v2, v3, 0x6420u), __byte_perm(u2, u3, 0x6420u));
          mma_e4m3f_k32(o_acc[3][0], o_acc[3][1], o_acc[3][2], o_acc[3][3], pa0, pa1, pa2, pa3,
                        __byte_perm(v2, v3, 0x7531u), __byte_perm(u2, u3, 0x7531u));
        }

        barArrive(&consumed[cur_st]);
      }

      const uint8_t* sg_src = reinterpret_cast<const uint8_t*>(smem_raw + h * 8192 + 4096 + slot * 2048);
      uint32_t g_lo0 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g)     * 32 +      t * 4);
      uint32_t g_lo1 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g)     * 32 + 16 + t * 4);
      uint32_t g_hi0 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g + 8) * 32 +      t * 4);
      uint32_t g_hi1 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g + 8) * 32 + 16 + t * 4);
      cSync256();

      float inv_l_lo = (l_lo > 0.0f) ? (1.0f / (l_lo * 255.0f)) : 0.0f;
      float inv_l_hi = (l_hi > 0.0f) ? (1.0f / (l_hi * 255.0f)) : 0.0f;
      half* O_h = reinterpret_cast<half*>(smem_raw + h * 8192 + slot * 4096);
      uint32_t gl[2] = { g_lo0, g_lo1 }, gh[2] = { g_hi0, g_hi1 };
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t wl = gl[j >> 1] >> ((j & 1) * 16);
        uint32_t wh = gh[j >> 1] >> ((j & 1) * 16);
        float s0l = (float)(wl & 255u) * inv_l_lo, s1l = (float)((wl >> 8) & 255u) * inv_l_lo;
        float s0h = (float)(wh & 255u) * inv_l_hi, s1h = (float)((wh >> 8) & 255u) * inv_l_hi;
        *reinterpret_cast<__half2*>(O_h + swz64B(my_row0 + g,     j) + t * 2) =
            __floats2half2_rn(o_acc[j][0] * s0l, o_acc[j][1] * s1l);
        *reinterpret_cast<__half2*>(O_h + swz64B(my_row0 + g + 8, j) + t * 2) =
            __floats2half2_rn(o_acc[j][2] * s0h, o_acc[j][3] * s1h);
      }
    } else {
      // 16-bit MMA path (m16n8k16 f16): unpack Q once per head, unpack K/V in loop, FP16 P
      uint32_t q_reg[2][4];
      q_reg[0][0] = unpack_e4m3x2((uint16_t)(qa0 & 0xFFFFu));
      q_reg[0][1] = unpack_e4m3x2((uint16_t)(qa1 & 0xFFFFu));
      q_reg[0][2] = unpack_e4m3x2((uint16_t)(qa0 >> 16));
      q_reg[0][3] = unpack_e4m3x2((uint16_t)(qa1 >> 16));
      q_reg[1][0] = unpack_e4m3x2((uint16_t)(qa2 & 0xFFFFu));
      q_reg[1][1] = unpack_e4m3x2((uint16_t)(qa3 & 0xFFFFu));
      q_reg[1][2] = unpack_e4m3x2((uint16_t)(qa2 >> 16));
      q_reg[1][3] = unpack_e4m3x2((uint16_t)(qa3 >> 16));

      float o_acc[4][4] = {{0}};
      float m_lo = -1e30f, m_hi = -1e30f;
      float l_lo = 0.0f,   l_hi = 0.0f;

      for (int kb = 0; kb < nk; ++kb) {
        const int cur_st = step & 1;
        barWait(&produced[cur_st], prod_phase[cur_st]);
        prod_phase[cur_st] ^= 1;
        ++step;

        const char* st_ptr = smem_raw + 65536 + cur_st * STAGE_BYTES;
        const half* B_s  = reinterpret_cast<const half*>(st_ptr + 0);
        const uint8_t* K_my = reinterpret_cast<const uint8_t*>(st_ptr + 8192 + slot * 2048);
        const uint8_t* V_my = reinterpret_cast<const uint8_t*>(st_ptr + 12288 + slot * 2048);

        uint32_t sh[8][2];
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
          ldmatrix_x4(sh[j][0], sh[j][1], sh[j + 1][0], sh[j + 1][1], B_s + swz128B(b_row, j + b_c));
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t raw0, raw1;
          int key = j * 8 + wb_r;
          int c16 = wb_k ^ ((key >> 2) & 1);
          ldmatrix_x2(raw0, raw1, K_my + key * 32 + c16 * 16);
          uint32_t b0r = unpack_e4m3x2((uint16_t)(raw0 & 0xFFFFu));
          uint32_t b1r = unpack_e4m3x2((uint16_t)(raw0 >> 16));
          uint32_t b2r = unpack_e4m3x2((uint16_t)(raw1 & 0xFFFFu));
          uint32_t b3r = unpack_e4m3x2((uint16_t)(raw1 >> 16));
          mma_f16h_k16(sh[j][0], sh[j][1], q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], b0r, b1r);
          mma_f16h_k16(sh[j][0], sh[j][1], q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], b2r, b3r);
        }

        const int k0 = kb * BK;
        if (k0 + BK > n) {
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + t * 2;
            if (k0 + col >= n) {
              sh[j][0] = 0xfbfffbffu;
              sh[j][1] = 0xfbfffbffu;
            } else if (k0 + col + 1 >= n) {
              __half2 h0 = u2h2(sh[j][0]), h1 = u2h2(sh[j][1]);
              sh[j][0] = h2u(__halves2half2(__low2half(h0), __float2half(-65504.f)));
              sh[j][1] = h2u(__halves2half2(__low2half(h1), __float2half(-65504.f)));
            }
          }
        }

        __half2 mx0 = u2h2(sh[0][0]), mx1 = u2h2(sh[0][1]);
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
          mx0 = __hmax2(mx0, u2h2(sh[j][0]));
          mx1 = __hmax2(mx1, u2h2(sh[j][1]));
        }
        float t0 = fmaxf(__low2float(mx0), __high2float(mx0));
        float t1 = fmaxf(__low2float(mx1), __high2float(mx1));

        __half2 hn0, hn1;
        bool full = (kb == 0) || __any_sync(0xffffffff, (t0 > m_lo + 8.0f) || (t1 > m_hi + 8.0f));
        if (!full) {
          hn0 = __float2half2_rn(m_lo + 8.0f);
          hn1 = __float2half2_rn(m_hi + 8.0f);
        } else {
          t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 2));
          t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 1));
          t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 1));
          if (kb == 0) {
            m_lo = __half2float(__float2half(t0));
            m_hi = __half2float(__float2half(t1));
          } else {
            float n0 = __half2float(__float2half(fmaxf(m_lo, t0)));
            float n1 = __half2float(__float2half(fmaxf(m_hi, t1)));
            float c0 = exp2f(m_lo - n0);
            float c1 = exp2f(m_hi - n1);
            m_lo = n0; m_hi = n1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              o_acc[j][0] *= c0; o_acc[j][1] *= c0;
              o_acc[j][2] *= c1; o_acc[j][3] *= c1;
            }
            l_lo *= c0;
            l_hi *= c1;
          }
          hn0 = __float2half2_rn(m_lo + 8.0f);
          hn1 = __float2half2_rn(m_hi + 8.0f);
        }

        uint32_t p_reg[4][4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          p_reg[p][0] = ex2_h2(h2u(__hsub2(u2h2(sh[p*2+0][0]), hn0)));
          p_reg[p][1] = ex2_h2(h2u(__hsub2(u2h2(sh[p*2+0][1]), hn1)));
          p_reg[p][2] = ex2_h2(h2u(__hsub2(u2h2(sh[p*2+1][0]), hn0)));
          p_reg[p][3] = ex2_h2(h2u(__hsub2(u2h2(sh[p*2+1][1]), hn1)));
          mma_lsum_k16(l_lo, l_hi, p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3]);
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint32_t v0, v1, v2, v3;
          int vk = p * 16 + wb_k * 8 + wb_r;
          int vc = (lane >> 4) ^ ((vk >> 2) & 1);
          ldmatrix_x4_trans(v0, v1, v2, v3, V_my + vk * 32 + vc * 16);
          uint32_t p0 = __byte_perm(v0, v1, 0x6420u);
          uint32_t p1 = __byte_perm(v0, v1, 0x7531u);
          uint32_t p2 = __byte_perm(v2, v3, 0x6420u);
          uint32_t p3 = __byte_perm(v2, v3, 0x7531u);
          mma_f16_k16(o_acc[0][0], o_acc[0][1], o_acc[0][2], o_acc[0][3], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3],
                      unpack_e4m3x2((uint16_t)(p0 & 0xFFFFu)), unpack_e4m3x2((uint16_t)(p0 >> 16)));
          mma_f16_k16(o_acc[1][0], o_acc[1][1], o_acc[1][2], o_acc[1][3], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3],
                      unpack_e4m3x2((uint16_t)(p1 & 0xFFFFu)), unpack_e4m3x2((uint16_t)(p1 >> 16)));
          mma_f16_k16(o_acc[2][0], o_acc[2][1], o_acc[2][2], o_acc[2][3], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3],
                      unpack_e4m3x2((uint16_t)(p2 & 0xFFFFu)), unpack_e4m3x2((uint16_t)(p2 >> 16)));
          mma_f16_k16(o_acc[3][0], o_acc[3][1], o_acc[3][2], o_acc[3][3], p_reg[p][0], p_reg[p][1], p_reg[p][2], p_reg[p][3],
                      unpack_e4m3x2((uint16_t)(p3 & 0xFFFFu)), unpack_e4m3x2((uint16_t)(p3 >> 16)));
        }

        barArrive(&consumed[cur_st]);
      }

      const uint8_t* sg_src = reinterpret_cast<const uint8_t*>(smem_raw + h * 8192 + 4096 + slot * 2048);
      uint32_t g_lo0 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g)     * 32 +      t * 4);
      uint32_t g_lo1 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g)     * 32 + 16 + t * 4);
      uint32_t g_hi0 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g + 8) * 32 +      t * 4);
      uint32_t g_hi1 = *reinterpret_cast<const uint32_t*>(sg_src + (my_row0 + g + 8) * 32 + 16 + t * 4);
      cSync256();

      float inv_l_lo = (l_lo > 0.0f) ? (1.0f / (l_lo * 255.0f)) : 0.0f;
      float inv_l_hi = (l_hi > 0.0f) ? (1.0f / (l_hi * 255.0f)) : 0.0f;
      half* O_h = reinterpret_cast<half*>(smem_raw + h * 8192 + slot * 4096);
      uint32_t gl[2] = { g_lo0, g_lo1 }, gh[2] = { g_hi0, g_hi1 };
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t wl = gl[j >> 1] >> ((j & 1) * 16);
        uint32_t wh = gh[j >> 1] >> ((j & 1) * 16);
        float s0l = (float)(wl & 255u) * inv_l_lo, s1l = (float)((wl >> 8) & 255u) * inv_l_lo;
        float s0h = (float)(wh & 255u) * inv_l_hi, s1h = (float)((wh >> 8) & 255u) * inv_l_hi;
        *reinterpret_cast<__half2*>(O_h + swz64B(my_row0 + g,     j) + t * 2) =
            __floats2half2_rn(o_acc[j][0] * s0l, o_acc[j][1] * s1l);
        *reinterpret_cast<__half2*>(O_h + swz64B(my_row0 + g + 8, j) + t * 2) =
            __floats2half2_rn(o_acc[j][2] * s0h, o_acc[j][3] * s1h);
      }
    }
  }
  cSync256();

  // ==================== Phase 4: Single-pass OutProj (double-buffered WO[16,256]) + coalesced uint4 residual add ====================
  half* WO0 = reinterpret_cast<half*>(smem_raw + 65536);
  half* WO1 = reinterpret_cast<half*>(smem_raw + 73728);
  bf16* out_stg = reinterpret_cast<bf16*>(smem_raw + 81920 + slot * 2048);  // [64, 16] BF16 per slot
  const int r_sub = lane >> 1, c8_sub = lane & 1;

  load_w16_into(WO0, wo_t);
  #pragma unroll 1
  for (int slab = 0; slab < 16; ++slab) {
    if (slab < 15) load_w16_into(WO1, wo_t + (slab + 1) * 16 * 256);
    if (slab < 15) asm volatile("cp.async.wait_group 1;\n");
    else           asm volatile("cp.async.wait_group 0;\n");
    cSync256();

    float fo[2][4] = {{0}};
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
      const half* O_h = reinterpret_cast<const half*>(smem_raw + h * 8192 + slot * 4096);
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        int k8 = h * 4 + kh * 2;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, O_h + swz64B(my_row0 + ld_r, kh * 2 + ld_k));
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          uint32_t b0r, b1r;
          ldmatrix_x2(b0r, b1r, WO0 + swz256(j * 8 + wb_r, k8 + wb_k));
          mma_f16_k16(fo[j][0], fo[j][1], fo[j][2], fo[j][3], a0, a1, a2, a3, b0r, b1r);
        }
      }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int col = slab * 16 + j * 8 + t * 2;
      float ob0 = ob ? ob[col]     : 0.0f;
      float ob1 = ob ? ob[col + 1] : 0.0f;
      *reinterpret_cast<__nv_bfloat162*>(out_stg + (my_row0 + g)     * 16 + j * 8 + t * 2) = __floats2bfloat162_rn(fo[j][0] + ob0, fo[j][1] + ob1);
      *reinterpret_cast<__nv_bfloat162*>(out_stg + (my_row0 + g + 8) * 16 + j * 8 + t * 2) = __floats2bfloat162_rn(fo[j][2] + ob0, fo[j][3] + ob1);
    }
    __syncwarp();
    if (b_my < n) {
      int r = my_row0 + r_sub;
      int qr = q0 + r;
      if (qr < n) {
        size_t idx = tr ? ((size_t)qr * n + b_my) : ((size_t)b_my * n + qr);
        uint4 ov = *reinterpret_cast<const uint4*>(out_stg + r * 16 + c8_sub * 8);
        if constexpr (std::is_same_v<PairT, bf16>) {
          bf16* dst = pair_out + idx * 256 + slab * 16 + c8_sub * 8;
          uint4 dv = *reinterpret_cast<const uint4*>(dst);
          __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
          const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
          #pragma unroll
          for (int u = 0; u < 4; ++u) op[u] = __hadd2(op[u], dp[u]);
          *reinterpret_cast<uint4*>(dst) = ov;
        } else {
          float* dst = pair_out + idx * 256 + slab * 16 + c8_sub * 8;
          const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov);
          float4 d0 = *reinterpret_cast<const float4*>(dst);
          float4 d1 = *reinterpret_cast<const float4*>(dst + 4);
          float2 a0 = __bfloat1622float2(op[0]), a1 = __bfloat1622float2(op[1]);
          float2 a2 = __bfloat1622float2(op[2]), a3 = __bfloat1622float2(op[3]);
          d0.x += a0.x; d0.y += a0.y; d0.z += a1.x; d0.w += a1.y;
          d1.x += a2.x; d1.y += a2.y; d1.z += a3.x; d1.w += a3.y;
          *reinterpret_cast<float4*>(dst)     = d0;
          *reinterpret_cast<float4*>(dst + 4) = d1;
        }
      }
    }
    cSync256();
    half* tmp = WO0; WO0 = WO1; WO1 = tmp;
  }
#else
  (void)pair_in; (void)pair_out; (void)ln_s; (void)ln_o; (void)wq; (void)wg; (void)gb; (void)wo_t; (void)ob;
  (void)tma; (void)n; (void)tr;
  __trap();
#endif
}

inline bool useFp8() {
  static const bool ok = [] {
    if (const char* e = getenv("AF3_TRIATTN256_FP8")) return atoi(e) != 0;
    return true;
  }();
  return ok;
}

inline bool use(int n) {
  if (n <= 0) return false;
  static const bool ok = [] {
    if (const char* e = getenv("AF3_TRIATTN256_TMA")) if (!atoi(e)) return false;
    int dev = 0, ccMaj = 0, maxSmem = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&ccMaj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    return ccMaj >= 9 && maxSmem >= 98432;
  }();
  return ok;
}

struct Packed { half* wv_t = nullptr; half* wb_t = nullptr; half* wo_t = nullptr; };

inline const Packed& getPacked(const half* wq, const half* wv, const half* wb, const half* wo) {
  static std::map<const half*, Packed> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  auto& pk = cache[wq];
  if (!pk.wv_t) {
    pk.wv_t = wpool<half>(256 * 256);
    pk.wb_t = wpool<half>(8 * 256);
    pk.wo_t = wpool<half>(256 * 256);
    transpose256K<<<256, 256, 0, STREAM>>>(wv, pk.wv_t);
    packBiasW256K<<<8, 256, 0, STREAM>>>(wb, pk.wb_t);
    transpose256K<<<256, 256, 0, STREAM>>>(wo, pk.wo_t);
  }
  return pk;
}

template <class PairT>
inline void runT(const PairT* pair_in, PairT* pair_out, const float* ln_s, const float* ln_o,
                 const half* wq, const half* wk, const half* wv, const half* wg, const float* gb,
                 const half* wb, const half* wo, const float* ob,
                 int n, bool tr, bool swapBias, bool use_fp8_mma = false) {
  const auto& pk = getPacked(wq, wv, wb, wo);

  const int n_pad = (n + 63) / 64 * 64;
  const int stride = (n + 63) / 64 * 64;

  static LF_TLS bool attr = false;
  if (!attr) {
    smemAttrNamed(kvBias256E4m3K<bf16>, 98304, "kvBias256E4m3K<bf16>");
    smemAttrNamed(kvBias256E4m3K<float>, 98304, "kvBias256E4m3K<float>");
    smemAttrNamed(fusedTriAttn256Tma_rr2K<bf16, true>, 98432, "fusedTriAttn256Tma_rr2K<bf16, true>");
    smemAttrNamed(fusedTriAttn256Tma_rr2K<bf16, false>, 98432, "fusedTriAttn256Tma_rr2K<bf16, false>");
    smemAttrNamed(fusedTriAttn256Tma_rr2K<float, true>, 98432, "fusedTriAttn256Tma_rr2K<float, true>");
    smemAttrNamed(fusedTriAttn256Tma_rr2K<float, false>, 98432, "fusedTriAttn256Tma_rr2K<float, false>");
    attr = true;
  }

  const size_t pairs = (size_t)n * n;
  half* B_buf    = scratch<half>("ta256.b", (size_t)8 * n * stride);
  uint8_t* K_buf = scratch<uint8_t>("ta256.k8", (size_t)n * 8 * n_pad * 32);
  uint8_t* V_buf = scratch<uint8_t>("ta256.v8", (size_t)n * 8 * n_pad * 32);

  const bool skipKvBias = !tr &&
      pairfuse256::FUSE_KVBIAS.done &&
      pairfuse256::FUSE_KVBIAS.K_out == K_buf &&
      pairfuse256::FUSE_KVBIAS.V_out == V_buf &&
      pairfuse256::FUSE_KVBIAS.B_out == B_buf &&
      pairfuse256::FUSE_KVBIAS.n == n;
  if (skipKvBias) {
    pairfuse256::FUSE_KVBIAS = {};
  } else {
    kvBias256E4m3K<PairT><<<(unsigned)((pairs + 127) / 128), 256, 98304, STREAM>>>(
        pair_in, ln_s, ln_o, wk, pk.wv_t, pk.wb_t, K_buf, V_buf, B_buf, n, n_pad, stride, tr, tr && swapBias);
  }

  TmaParams tp;
  const std::array<uint64_t, 3> kv_dims = { 32, (uint64_t)n, (uint64_t)(n * 8) };
  const std::array<uint64_t, 2> kv_str  = { 32, (uint64_t)n_pad * 32 };
  tp.mk = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, K_buf, kv_dims, kv_str, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  tp.mv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, V_buf, kv_dims, kv_str, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  tp.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, B_buf, { (uint64_t)stride, (uint64_t)n, 8 },
                     { (uint64_t)stride * 2, (uint64_t)n * stride * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);

  constexpr int RR = 2, GRP = 12;
  const int nq = (n + 63) / 64;
  const int nbg = (n + RR - 1) / RR;
  const int n_grp = (nbg + GRP - 1) / GRP;
  dim3 grid((unsigned)(nq * GRP), (unsigned)n_grp);
  if (use_fp8_mma) {
    fusedTriAttn256Tma_rr2K<PairT, true><<<grid, 288, 98432, STREAM>>>(
        pair_in, pair_out, ln_s, ln_o, wq, wg, gb, pk.wo_t, ob, tp, n, tr);
  } else {
    fusedTriAttn256Tma_rr2K<PairT, false><<<grid, 288, 98432, STREAM>>>(
        pair_in, pair_out, ln_s, ln_o, wq, wg, gb, pk.wo_t, ob, tp, n, tr);
  }
}

inline void run(const bf16* pair_in, bf16* pair_out, const float* ln_s, const float* ln_o,
                const half* wq, const half* wk, const half* wv, const half* wg, const float* gb,
                const half* wb, const half* wo, const float* ob,
                int n, bool tr, bool swapBias, bool use_fp8_mma = false) {
  runT<bf16>(pair_in, pair_out, ln_s, ln_o, wq, wk, wv, wg, gb, wb, wo, ob, n, tr, swapBias, use_fp8_mma);
}
inline void run(const float* pair_in, float* pair_out, const float* ln_s, const float* ln_o,
                const half* wq, const half* wk, const half* wv, const half* wg, const float* gb,
                const half* wb, const half* wo, const float* ob,
                int n, bool tr, bool swapBias, bool use_fp8_mma = false) {
  runT<float>(pair_in, pair_out, ln_s, ln_o, wq, wk, wv, wg, gb, wb, wo, ob, n, tr, swapBias, use_fp8_mma);
}

#undef TAT256_DEVI
}  // namespace triattn256tma
