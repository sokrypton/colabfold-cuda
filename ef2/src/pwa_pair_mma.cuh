// Included inside ef2/src/msa16.cuh when LF_EF2_PWA_PAIR_MMA == 1.
// Fuses pairWeightedAveraging's pairNorm (layerNormVK<256, B16, half>) + pairLogits ([P, 256] @ [256, 8]) +
// pwaSoftmaxK + pwaWeightsHK into one persistent Tensor-Core (mma.sync.m16n8k16, sm_80+) kernel.
// Preserves exact layerNormVK<256, B16, half> element/reduction order and exact FP32 softmax -> FP16 weights,
// while eliminating the 192+ MB intermediate buffers (msa.hpln, msa.flat, msa.w) in favor of a small
// L2-resident per-CTA logits buffer.
#pragma once
#include "../../af3/src/kshard.h"
namespace pwa_pair {

constexpr int MMA_W_BYTES = 256 * 8 * sizeof(half);       // 4096 B
constexpr int MMA_Y_WARP_BYTES = 16 * 256 * sizeof(half); // 8192 B per warp
constexpr size_t MMA_MAX_SCRATCH = (size_t)64 << 20;      // cap per-CTA logits scratch at 64 MiB

inline int mmaPitch(int T) { return (T + 31) & ~31; }
inline bool mmaAligned16(const void* p) { return p && ((uintptr_t)p & 15) == 0; }
inline bool mmaAligned4(const void* p) { return p && ((uintptr_t)p & 3) == 0; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint2 mmaLdU2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void mmaLdsm4(uint32_t (&d)[4], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void mmaLdsm2t(uint32_t (&d)[2], const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact layerNormVK<256, B16, half> element and reduction order:
// lane owns channels [lane*4 .. lane*4+3] and [128+lane*4 .. 128+lane*4+3].
__device__ __forceinline__ void mmaNormExactRow(uint2 u0, uint2 u1, float4 s0, float4 s1, float4 o0, float4 o1,
                                                half* dstRow, int lane, int r) {
  const float v0 = __uint_as_float(u0.x << 16), v1 = __uint_as_float(u0.x & 0xffff0000u);
  const float v2 = __uint_as_float(u0.y << 16), v3 = __uint_as_float(u0.y & 0xffff0000u);
  const float v4 = __uint_as_float(u1.x << 16), v5 = __uint_as_float(u1.x & 0xffff0000u);
  const float v6 = __uint_as_float(u1.y << 16), v7 = __uint_as_float(u1.y & 0xffff0000u);
  float sum = 0.f;
  sum += v0; sum += v1; sum += v2; sum += v3;
  sum += v4; sum += v5; sum += v6; sum += v7;
#pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d);
  const float mean = sum / 256.f;
  float q2 = 0.f;
  const float d0 = v0 - mean; q2 += d0 * d0;
  const float d1 = v1 - mean; q2 += d1 * d1;
  const float d2 = v2 - mean; q2 += d2 * d2;
  const float d3 = v3 - mean; q2 += d3 * d3;
  const float d4 = v4 - mean; q2 += d4 * d4;
  const float d5 = v5 - mean; q2 += d5 * d5;
  const float d6 = v6 - mean; q2 += d6 * d6;
  const float d7 = v7 - mean; q2 += d7 * d7;
#pragma unroll
  for (int d = 16; d; d >>= 1) q2 += __shfl_xor_sync(~0u, q2, d);
  const float inv = rsqrtf(q2 / 256.f + 1e-5f);
  const __half2 h0 = __floats2half2_rn(d0 * inv * s0.x + o0.x, d1 * inv * s0.y + o0.y);
  const __half2 h1 = __floats2half2_rn(d2 * inv * s0.z + o0.z, d3 * inv * s0.w + o0.w);
  const __half2 h2 = __floats2half2_rn(d4 * inv * s1.x + o1.x, d5 * inv * s1.y + o1.y);
  const __half2 h3 = __floats2half2_rn(d6 * inv * s1.z + o1.z, d7 * inv * s1.w + o1.w);
  const int c8_0 = (lane >> 1) ^ (r & 7), sub = lane & 1;
  const int c8_1 = (16 + (lane >> 1)) ^ (r & 7);
  *reinterpret_cast<uint2*>(dstRow + c8_0 * 8 + sub * 4) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  *reinterpret_cast<uint2*>(dstRow + c8_1 * 8 + sub * 4) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
}
#endif

template <int NW>
__global__ void __launch_bounds__(NW * 32, NW == 8 ? 3 : 4)
pwaPairMmaK(const B16* __restrict__ pair, const float* __restrict__ scale, const float* __restrict__ offset,
            const half* __restrict__ W, float* __restrict__ logitsScratch, half* __restrict__ wh,
            int T, int pad, int pitch)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(128) uint8_t smem[];
  half* sW = reinterpret_cast<half*>(smem);            // 4096 B: [256 k][8 n] FP16
  half* sY = sW + 256 * 8;                             // NW * 8192 B: [NW][16 rows][256 k] FP16

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  for (int idx = tid; idx < 256; idx += NW * 32) {
    reinterpret_cast<uint4*>(sW)[idx] = __ldg(reinterpret_cast<const uint4*>(W) + idx);
  }
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(scale) + lane);
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(scale) + 32 + lane);
  const float4 o0 = __ldg(reinterpret_cast<const float4*>(offset) + lane);
  const float4 o1 = __ldg(reinterpret_cast<const float4*>(offset) + 32 + lane);
  __syncthreads();

  half* myY = sY + warp * 16 * 256;
  float* myLogits = logitsScratch + (size_t)blockIdx.x * 8 * pitch;
  const int ldm_r = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int ldm_half = (lane >> 4);
  const int ldm_w_r = lane & 15;
  const int nTiles = (T + 15) >> 4;

  for (int i = (int)blockIdx.x; i < T; i += (int)gridDim.x) {
    const B16* pairRow = pair + (size_t)i * T * 256;
    for (int tile = warp; tile < nTiles; tile += NW) {
      const int j0 = tile * 16;
      const int valid = min(16, T - j0);
      if (valid == 16) {
        // 4-row prefetch hides HBM3 read latency with 0 spills.
        for (int r0 = 0; r0 < 16; r0 += 4) {
          uint2 u0[4], u1[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const B16* pr = pairRow + (size_t)(j0 + r0 + p) * 256;
            u0[p] = mmaLdU2(reinterpret_cast<const uint2*>(pr) + lane);
            u1[p] = mmaLdU2(reinterpret_cast<const uint2*>(pr + 128) + lane);
          }
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            mmaNormExactRow(u0[p], u1[p], s0, s1, o0, o1, myY + (r0 + p) * 256, lane, r0 + p);
          }
        }
      } else {
        for (int r = 0; r < valid; ++r) {
          const B16* pr = pairRow + (size_t)(j0 + r) * 256;
          const uint2 u0 = mmaLdU2(reinterpret_cast<const uint2*>(pr) + lane);
          const uint2 u1 = mmaLdU2(reinterpret_cast<const uint2*>(pr + 128) + lane);
          mmaNormExactRow(u0, u1, s0, s1, o0, o1, myY + r * 256, lane, r);
        }
        for (int r = valid; r < 16; ++r) {
          reinterpret_cast<uint4*>(myY + r * 256)[lane ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncwarp();

      float d[4] = {0.f, 0.f, 0.f, 0.f};
      uint32_t a[4], b[2];
#pragma unroll
      for (int kt = 0; kt < 16; ++kt) {
        const int c8 = (kt * 2 + ldm_half) ^ (ldm_r & 7);
        mmaLdsm4(a, myY + ldm_r * 256 + c8 * 8);
        mmaLdsm2t(b, sW + (kt * 16 + ldm_w_r) * 8);
        mma16816(d, a, b[0], b[1]);
      }
      if (j0 + g < T) {
        myLogits[(2 * tig) * pitch + j0 + g]     = d[0];
        myLogits[(2 * tig + 1) * pitch + j0 + g] = d[1];
      }
      if (j0 + g + 8 < T) {
        myLogits[(2 * tig) * pitch + j0 + g + 8]     = d[2];
        myLogits[(2 * tig + 1) * pitch + j0 + g + 8] = d[3];
      }
    }
    __syncthreads();

    for (int h = warp; h < 8; h += NW) {
      float* row = myLogits + h * pitch;
      float mx = -INFINITY;
      for (int j = lane; j < T; j += 32) mx = fmaxf(mx, row[j]);
#pragma unroll
      for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, d));
      float s = 0.f;
      for (int j = lane; j < T; j += 32) {
        const float e = expf(row[j] - mx);
        row[j] = e;
        s += e;
      }
#pragma unroll
      for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(~0u, s, d);
      __syncwarp();  // order lane j's row[j] write before another lane's half2 read
      const float inv = 1.f / s;
      half* out = wh + ((size_t)h * T + i) * pad;
      for (int j = lane * 2; j < pad; j += 64) {
        const float v0 = (j < T) ? row[j] * inv : 0.f;
        const float v1 = (j + 1 < T) ? row[j + 1] * inv : 0.f;
        *reinterpret_cast<__half2*>(out + j) = __floats2half2_rn(v0, v1);
      }
    }
    __syncthreads();
  }
#endif
}
#else
;
#endif

struct MmaDevInfo {
  bool ok4 = false, ok8 = false;
  int sms = 0, cap4 = 0, cap8 = 0;
};

template <int NW>
inline bool probeMmaKernel(int dev, int sms, int limit, int& capOut) {
  constexpr int smem = MMA_W_BYTES + NW * MMA_Y_WARP_BYTES;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, (const void*)pwaPairMmaK<NW>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.binaryVersion < 80 || attr.ptxVersion < 80 ||
      attr.maxThreadsPerBlock < NW * 32 || limit < smem + (int)attr.sharedSizeBytes) {
    return false;
  }
  if (smem > attr.maxDynamicSharedSizeBytes) {
    if (cudaFuncSetAttribute((const void*)pwaPairMmaK<NW>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  int bps = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, (const void*)pwaPairMmaK<NW>, NW * 32, smem) != cudaSuccess || bps <= 0) {
    (void)cudaGetLastError();
    bps = 1;
  }
  capOut = sms * bps;
  return capOut > 0;
}

inline bool lookupMmaDev(MmaDevInfo& out) {
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int dev = 0;
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaStreamIsCapturing(STREAM, &st) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (st == cudaStreamCaptureStatusInvalidated) return false;
  static std::map<int, MmaDevInfo> cache;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(dev);
  if (it != cache.end()) {
    out = it->second;
    return out.ok4 || out.ok8;
  }
  if (st != cudaStreamCaptureStatusNone) return false;
  MmaDevInfo info{};
  int limit = 0;
  if (cudaDeviceGetAttribute(&info.sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
      info.sms > 0) {
    info.ok4 = probeMmaKernel<4>(dev, info.sms, limit, info.cap4);
    info.ok8 = probeMmaKernel<8>(dev, info.sms, limit, info.cap8);
  } else {
    (void)cudaGetLastError();
  }
  it = cache.emplace(dev, info).first;
  out = it->second;
  return out.ok4 || out.ok8;
}

inline half* weights(const B16* pair, int T, int C, int heads, bool hopper, const std::string& Bn) {
  if (!mmaAligned16(pair) || T <= 0 || C != 256 || heads != 8) return nullptr;
  if ((size_t)T > SIZE_MAX / (256 * sizeof(B16)) / (size_t)T) return nullptr;
  const int pad = hopper ? (T + 63) / 64 * 64 : (T + 7) / 8 * 8;
  if (pad < T || (pad & 1) != 0) return nullptr;
  MmaDevInfo info{};
  if (!lookupMmaDev(info)) return nullptr;
  const float *sc = F(Bn + "pairNormScale"), *of = F(Bn + "pairNormOffset");
  const half* W = Fh(Bn + "pairLogits");
  if (!mmaAligned16(sc) || !mmaAligned16(of) || !mmaAligned16(W)) return nullptr;

  const int pitch = mmaPitch(T);
  const size_t rowBytes = (size_t)8 * (size_t)pitch * sizeof(float);
  if (rowBytes == 0 || rowBytes > MMA_MAX_SCRATCH) return nullptr;
  const int maxGridByMem = std::max(1, (int)(MMA_MAX_SCRATCH / rowBytes));
  // Prefer NW=4 in the single-wave band (cap8 < T <= cap4) to avoid 1.5-wave tail imbalance;
  // otherwise use NW=8 for maximum warps per row / HBM3 bandwidth.
  const bool use4 = !info.ok8 || (info.ok4 && T > info.cap8 && T <= info.cap4 && T <= maxGridByMem);
  const int cap = std::min(use4 ? info.cap4 : info.cap8, maxGridByMem);
  const int grid = std::min(T, std::max(1, cap));

  half* wh = scratch<half>("msa.hw", (size_t)heads * (size_t)T * (size_t)pad);
  float* logitsScratch = scratch<float>("msa.pwalog", (size_t)grid * 8 * (size_t)pitch);
  if (!mmaAligned4(wh) || !logitsScratch || cudaPeekAtLastError() != cudaSuccess) return nullptr;

  if (use4) {
    constexpr int smem4 = MMA_W_BYTES + 4 * MMA_Y_WARP_BYTES;
    pwaPairMmaK<4><<<(unsigned)grid, 128, smem4, STREAM>>>(pair, sc, of, W, logitsScratch, wh, T, pad, pitch);
  } else {
    constexpr int smem8 = MMA_W_BYTES + 8 * MMA_Y_WARP_BYTES;
    pwaPairMmaK<8><<<(unsigned)grid, 256, smem8, STREAM>>>(pair, sc, of, W, logitsScratch, wh, T, pad, pitch);
  }
  CK(cudaPeekAtLastError());
  return wh;
}

}  // namespace pwa_pair
