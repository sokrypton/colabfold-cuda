// opmin90_tu.cu - Separate TU for Hopper sm_90a WGMMA fused OPM input kernel (empty when LF_EF2_OPMIN90=0).
#include "opmin90.h"

#if LF_EF2_OPMIN90
#include <algorithm>
#include <climits>
#include <cstddef>
#include <map>
#include <mutex>

namespace opmin90 {

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OPMIN90_DEV 1
#else
#define OPMIN90_DEV 0
#endif

#define E90_DEVI __device__ __forceinline__

#if OPMIN90_DEV
E90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
E90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
E90_DEVI uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
E90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
E90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
E90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
E90_DEVI void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
E90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
E90_DEVI uint32_t pack_h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
E90_DEVI int sw128(int r, int q) { return r * 128 + ((q ^ (r & 7)) << 4); }
E90_DEVI float bflo(uint32_t u) { uint32_t b = u << 16; return __uint_as_float(b); }
E90_DEVI float bfhi(uint32_t u) { uint32_t b = u & 0xffff0000u; return __uint_as_float(b); }

template <int SD>
E90_DEVI void wgmma_ss_n64k16_f16(float (&d)[32], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, 0, 0;\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "l"(da), "l"(db));
  } else {
    asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "l"(da), "l"(db));
  }
}
#endif

__global__ void packOpmW128x64K(const float* __restrict__ W, half* __restrict__ Wsw) {
  const int c = threadIdx.x; // 0..63
  for (int kb = 0; kb < 2; ++kb) {
    half* dst = Wsw + kb * (64 * 64) + c * 64;
    for (int kl = 0; kl < 64; ++kl) {
      int k = kb * 64 + kl;
      int q = kl >> 3, off = kl & 7;
      dst[((q ^ (c & 7)) << 3) + off] = __float2half_rn(W[k * 64 + c]);
    }
  }
}

// Persistent 2-WG CTA with Wproj (16 KB) resident in SMEM.
// FP8 transposes 64 sequences at one token. FP16 keeps original row order (S = S*T, T = 1).
template <typename Out>
__global__ void __launch_bounds__(256, 2)
opmIn90Ef2K(const __nv_bfloat16* __restrict__ m, const float* __restrict__ gamma, const float* __restrict__ beta,
            const float* __restrict__ mask, const half* __restrict__ Wsw,
            Out* __restrict__ a, Out* __restrict__ b, int S, int T, float opmSc) {
#if OPMIN90_DEV
  constexpr bool f16 = sizeof(Out) == 2;
  constexpr int stage = f16 ? 64 * 72 * 2 : 64 * 80;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sW   = sm;
  uint8_t* sX   = sW + 16384;
  uint8_t* sOut = sX + 32768;
  float* sG     = reinterpret_cast<float*>(sOut + 2 * stage);
  float* sB     = sG + 128;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;

  for (int i = tid; i < 16384 / 16; i += 256)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(Wsw)[i];
  if (tid < 128) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX = sX + wg * 16384;
  Out* myOut = reinterpret_cast<Out*>(sOut + wg * stage);
  const uint32_t x0U = smem_u32(myX), x1U = x0U + 8192u;
  const uint32_t w0U = smem_u32(sW),  w1U = w0U + 8192u;

  const int st = (S + 63) >> 6;
  const int totalTiles = T * st;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  // Pair channels 4*col+{0..3} with +64 so layerNormVK's XOR-16 shuffle becomes a local add.
  const int col = lane & 15, lnHalf = lane >> 4;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int c = 4 * col + (e & 3) + (e / 4) * 64;
    gm[e] = sG[c]; bt[e] = sB[c];
  }
  const int r0 = wiw * 16 + g, r1 = r0 + 8;
  const int cOut = ltid >> 2, qOut = ltid & 3;

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int t = tile / st, s0 = (tile % st) * 64;

#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = wiw * 16 + it * 2 + lnHalf;
      const int sAbs = s0 + r;
      const bool ok = sAbs < S;
      float v[8], sum = 0.f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint2 raw = ok ? __ldg(reinterpret_cast<const uint2*>(m + ((size_t)sAbs * T + t) * 128) + col + 16 * h)
                             : make_uint2(0, 0);
        float* u = v + 4 * h;
        u[0] = bflo(raw.x); u[1] = bfhi(raw.x); u[2] = bflo(raw.y); u[3] = bfhi(raw.y);
        sum += u[0] + u[1] + u[2] + u[3];
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
      const float mean = sum * (1.f / 128.f);
      float ss = 0.f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float sq = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float d = v[4 * h + e] - mean;
          sq = fmaf(d, d, sq);
        }
        ss += sq;
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = rsqrtf(ss * (1.f / 128.f) + 1e-5f);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float x[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = 4 * h + e;
          x[e] = ok ? fmaf((v[c] - mean) * inv, gm[c], bt[c]) : 0.f;
        }
        *reinterpret_cast<uint2*>(myX + h * 8192 + sw128(r, col >> 1) + 8 * (col & 1)) =
            make_uint2(pack_h2(x[0], x[1]), pack_h2(x[2], x[3]));
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    float acc[32];
    wgmma_fence();
    wgmma_ss_n64k16_f16<0>(acc, desc_sw128(x0U),      desc_sw128(w0U));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
    wgmma_ss_n64k16_f16<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
    wgmma_commit();

    const bool ok0 = (s0 + r0) < S, ok1 = (s0 + r1) < S;
    const float m0 = ok0 ? __ldg(mask + (size_t)(s0 + r0) * T + t) * opmSc : 0.f;
    const float m1 = ok1 ? __ldg(mask + (size_t)(s0 + r1) * T + t) * opmSc : 0.f;
    wgmma_wait0();
    // Preserve the projection's FP16 rounding before the output split.
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = __half2float(__float2half_rn(acc[i]));

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int c0 = k * 8 + tig * 2;
      if constexpr (f16) {
        *reinterpret_cast<uint32_t*>(myOut + r0 * 72 + c0) = pack_h2(acc[4 * k] * m0, acc[4 * k + 1] * m0);
        *reinterpret_cast<uint32_t*>(myOut + r1 * 72 + c0) = pack_h2(acc[4 * k + 2] * m1, acc[4 * k + 3] * m1);
      } else {
        const uint16_t p0 = pack_e4m3x2(acc[4 * k + 0] * m0, acc[4 * k + 1] * m0);
        const uint16_t p1 = pack_e4m3x2(acc[4 * k + 2] * m1, acc[4 * k + 3] * m1);
        myOut[(c0 + 0) * 80 + r0] = p0 & 0xffu; myOut[(c0 + 1) * 80 + r0] = p0 >> 8;
        myOut[(c0 + 0) * 80 + r1] = p1 & 0xffu; myOut[(c0 + 1) * 80 + r1] = p1 >> 8;
      }
    }
    named_bar_sync(1 + wg, 128);

    if constexpr (f16) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = h * 32 + cOut;
        if (s0 + row < S) {
          const size_t dst = (size_t)(s0 + row) * 32 + qOut * 8;
          const half* src = myOut + row * 72 + qOut * 8;
          *reinterpret_cast<uint4*>(a + dst) = *reinterpret_cast<const uint4*>(src);
          *reinterpret_cast<uint4*>(b + dst) = *reinterpret_cast<const uint4*>(src + 32);
        }
      }
    } else if (s0 + qOut * 16 < S) {
      const size_t dstOff = (size_t)(t * 32 + cOut) * S + s0 + qOut * 16;
      *reinterpret_cast<uint4*>(a + dstOff) = *reinterpret_cast<const uint4*>(myOut + cOut * 80 + qOut * 16);
      *reinterpret_cast<uint4*>(b + dstOff) = *reinterpret_cast<const uint4*>(myOut + (cOut + 32) * 80 + qOut * 16);
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

namespace {
struct DevState {
  int sms = 0;
  bool ok8 = false;
  bool ok16 = false;
};

constexpr int SMEM_E8  = 16384 + 32768 + 2 * 64 * 80 + 1024;
constexpr int SMEM_F16 = 16384 + 32768 + 2 * 64 * 72 * 2 + 1024;

bool probeDev(int dev, DevState& st) {
  int ccMaj = 0, ccMin = 0, sms = 0;
  if (cudaDeviceGetAttribute(&ccMaj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&ccMin, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (ccMaj != 9 || ccMin != 0 || sms <= 0) return false;
  cudaFuncAttributes fa8{}, fa16{};
  st.sms = sms;
  if (cudaFuncGetAttributes(&fa8, opmIn90Ef2K<uint8_t>) == cudaSuccess &&
      fa8.binaryVersion == 90 && fa8.numRegs >= 32 &&
      cudaFuncSetAttribute(opmIn90Ef2K<uint8_t>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_E8) == cudaSuccess) {
    st.ok8 = true;
  } else {
    (void)cudaGetLastError();
  }
  if (cudaFuncGetAttributes(&fa16, opmIn90Ef2K<half>) == cudaSuccess &&
      fa16.binaryVersion == 90 && fa16.numRegs >= 32 &&
      cudaFuncSetAttribute(opmIn90Ef2K<half>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_F16) == cudaSuccess) {
    st.ok16 = true;
  } else {
    (void)cudaGetLastError();
  }
  return st.ok8 || st.ok16;
}

bool getDevState(cudaStream_t stream, DevState& out) {
  int dev = 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  static std::mutex mu;
  static std::map<int, DevState> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dev);
  if (it != cache.end()) {
    out = it->second;
    return true;
  }
  if (cap != cudaStreamCaptureStatusNone) return false;
  DevState st{};
  probeDev(dev, st);
  out = cache.emplace(dev, st).first->second;
  return true;
}
}  // namespace

bool available(cudaStream_t stream) {
  DevState st{};
  return getDevState(stream, st) && (st.ok8 || st.ok16);
}

bool packW(const float* W, half* Wsw, cudaStream_t stream) {
  DevState st{};
  if (!getDevState(stream, st) || (!st.ok8 && !st.ok16)) return false;
  packOpmW128x64K<<<1, 64, 0, stream>>>(W, Wsw);
  return cudaGetLastError() == cudaSuccess;
}

bool launchE8(const __nv_bfloat16* m, const float* gamma, const float* beta, const float* mask,
              const half* Wsw, uint8_t* a, uint8_t* b, int S, int T, float opmSc, cudaStream_t stream) {
  if (S < 32 || (S & 15) != 0 || T < 16) return false;
  DevState st{};
  if (!getDevState(stream, st) || !st.ok8) return false;
  const int totalTiles = T * ((S + 63) >> 6);
  const int grid = std::min((totalTiles + 1) >> 1, st.sms * 2);
  opmIn90Ef2K<uint8_t><<<(unsigned)grid, 256, SMEM_E8, stream>>>(m, gamma, beta, mask, Wsw, a, b, S, T, opmSc);
  return cudaGetLastError() == cudaSuccess;
}

bool launchF16(const __nv_bfloat16* m, const float* gamma, const float* beta, const float* mask,
               const half* Wsw, half* a, half* b, int S, int T, float opmSc, cudaStream_t stream) {
  if (S < 32 || T < 16 || (size_t)S * (size_t)T > (size_t)INT_MAX) return false;
  DevState st{};
  if (!getDevState(stream, st) || !st.ok16) return false;
  const int rows = S * T;
  const int totalTiles = (rows + 63) >> 6;
  const int grid = std::min((totalTiles + 1) >> 1, st.sms * 3);
  opmIn90Ef2K<half><<<(unsigned)grid, 256, SMEM_F16, stream>>>(m, gamma, beta, mask, Wsw, a, b, rows, 1, opmSc);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace opmin90
#undef E90_DEVI
#undef OPMIN90_DEV
#endif
