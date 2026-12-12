// msapwa90.cuh - Hopper (sm_90a) e4m3 MSA pair-weighted averaging stack for AF3 / Boltz-2 / Chai-1 / Protenix-2 / OpenDDE.
// Replaces layerNorm + vg GEMM + scaleRows + msaVToHeads + batched W_h V_h GEMM + msaFromHeads + outputProjection with
// three Hopper wgmma/TMA kernels over compact 1-byte head-major intermediates (3 B/elem vs 10 B/elem -> 3.3x less traffic):
//   1. msaVg8K:  (optional LayerNorm) + V/Gate f16 wgmma (per-channel scale absorbed in W_v, exact 0-clip) ->
//                v8 [8][S*32][n_pad] e4m3 (K-major for TMA) + sig8 [8][S][n][32] uint8 (round(sigmoid*255), contiguous)
//   2. pwa90K:   TMA 2D + e4m3 wgmma (resident V in SMEM for n <= 1024, streaming for n > 1024) + overlapped sig8 load ->
//                out8 [8][S][n][32] e4m3 (contiguous)
//   3. msaOut8K: e4m3 wgmma over out8 against W_out/colScaleV -> residual f32 add into t.msa.
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <map>

namespace mpwa90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_MPWA90 1
#else
#define LF_MPWA90 0
#endif

#define MP90_DEVI __device__ __forceinline__

#if LF_MPWA90
MP90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
MP90_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory"); }
MP90_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
MP90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
MP90_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
MP90_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
}
MP90_DEVI void tma_load_2d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
MP90_DEVI uint64_t desc_sw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
MP90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
MP90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
MP90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
MP90_DEVI void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
MP90_DEVI float tanhf_(float x) { float y; asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
MP90_DEVI float sigm255(float g) { return fmaf(127.5f, tanhf_(0.5f * g), 127.5f); }
MP90_DEVI uint8_t pack_e4m3_1(float a) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(0.f), "f"(a));
  return (uint8_t)(r & 0xffu);
}
MP90_DEVI uint16_t pack_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
MP90_DEVI uint32_t pack_h2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
MP90_DEVI int sw128(int r, int q) { return r * 128 + ((q ^ (r & 7)) << 4); }

MP90_DEVI uint2 xpose4x4_u16(uint32_t lo, uint32_t hi, int tig, uint32_t mask) {
  uint32_t send2 = (tig & 2) ? lo : hi;
  uint32_t recv2 = __shfl_xor_sync(mask, send2, 2);
  uint32_t a0 = (tig & 2) ? recv2 : lo;
  uint32_t a1 = (tig & 2) ? hi    : recv2;
  uint32_t s0 = (tig & 1) ? (a0 & 0xffffu) : (a0 >> 16);
  uint32_t s1 = (tig & 1) ? (a1 & 0xffffu) : (a1 >> 16);
  uint32_t r0 = __shfl_xor_sync(mask, s0, 1);
  uint32_t r1 = __shfl_xor_sync(mask, s1, 1);
  uint32_t k0 = (tig & 1) ? (a0 >> 16) : (a0 & 0xffffu);
  uint32_t k1 = (tig & 1) ? (a1 >> 16) : (a1 & 0xffffu);
  uint32_t out0 = (tig & 1) ? (r0 | (k0 << 16)) : (k0 | (r0 << 16));
  uint32_t out1 = (tig & 1) ? (r1 | (k1 << 16)) : (k1 | (r1 << 16));
  return make_uint2(out0, out1);
}

template <int SD>
MP90_DEVI void wgmma_ss_n128k16_f16(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
MP90_DEVI void wgmma_ss_n64k32_e4m3(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "n"(SD));
}

template <int SD>
MP90_DEVI void wgmma_ss_n128k32_e4m3(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, %66, 1, 1;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(da), "l"(db), "n"(SD));
}
#endif

// Device weight packer: pre-scales W_v columns by colScaleV[c] = 16 / std(gamma * W_v[:,c]) and divides W_out rows by
// colScaleV[c], swizzling W_v / W_g (f16 SW128B) and W_out (e4m3 SW128B) on device with zero host sync.
template <int CM>
__global__ void packMsaWeightsK(const float* __restrict__ Wv, const float* __restrict__ Wg,
                                const float* __restrict__ Wout, const float* __restrict__ gamma,
                                half* __restrict__ WvSw, half* __restrict__ WgSw,
                                uint8_t* __restrict__ WoutSw, float* __restrict__ dInvScale) {
#if LF_MPWA90
  __shared__ float sColScale[256];
  __shared__ float sRed[8];
  const int c = threadIdx.x; // 0..255
  float s2 = 0.f, maxW = 0.f;
  for (int k = 0; k < CM; ++k) {
    float w = Wv[k * 256 + c];
    float gv = gamma[k] * w;
    s2 += gv * gv;
    maxW = fmaxf(maxW, fabsf(w));
  }
  float stdc = sqrtf(s2);
  float scV = (stdc > 1e-4f) ? (16.f / stdc) : 1.f;
  // Cap scV so Wv * scV stays well inside f16 range (<= 64) and Wout / scV keeps tight dynamic range
  scV = fminf(fmaxf(scV, 0.25f), fminf(256.f, 64.f / fmaxf(maxW, 1e-4f)));
  sColScale[c] = scV;
  for (int kb = 0; kb < CM / 64; ++kb) {
    half* dstV = WvSw + kb * (256 * 64) + c * 64;
    half* dstG = WgSw + kb * (256 * 64) + c * 64;
    for (int kl = 0; kl < 64; ++kl) {
      int k = kb * 64 + kl;
      int q = kl >> 3, off = kl & 7;
      int swIdx = ((q ^ (c & 7)) << 3) + off;
      dstV[swIdx] = __float2half_rn(Wv[k * 256 + c] * scV);
      dstG[swIdx] = __float2half_rn(Wg[k * 256 + c]);
    }
  }
  float invSc = 1.f / scV;
  float mx = 0.f;
  for (int o = 0; o < CM; ++o) mx = fmaxf(mx, fabsf(Wout[c * CM + o] * invSc));
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if ((c & 31) == 0) sRed[c >> 5] = mx;
  __syncthreads();
  if (c < 8) {
    float v = sRed[c];
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, off));
    if (c == 0) sRed[0] = v;
  }
  __syncthreads();
  float wMax = sRed[0];
  float wOutScale = (wMax > 1e-8f) ? (448.f / wMax) : 1.f;
  if (c == 0) *dInvScale = 1.f / wOutScale;
  int kh = c >> 7, cl = c & 127;
  int q = cl >> 4, off = cl & 15;
  float mult = wOutScale * invSc;
  for (int o = 0; o < CM; ++o) {
    int swByte = kh * (CM * 128) + o * 128 + ((q ^ (o & 7)) << 4) + off;
    WoutSw[swByte] = pack_e4m3_1(Wout[c * CM + o] * mult);
  }
#endif
}

// Softmax over j into e4m3 [heads][n][n_pad] scaled by 256.f (0 for n <= j < n_pad, n_pad multiple of 32).
__global__ void msaWeights8K(const float* __restrict__ flat, const float* __restrict__ keyMask,
                             float* __restrict__ wScratch, uint8_t* __restrict__ w8,
                             int n, int n_pad, int heads, bool headMajor) {
#if LF_MPWA90
  size_t rowId = blockIdx.x;
  if (blockDim.x == 32 && n <= 256) {
    int lane = threadIdx.x;
    float rv[8];
    float mx = -INFINITY;
    if (headMajor) {
      const float* fl = flat + rowId * n;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) {
          float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    } else {
      int h = (int)(rowId / n), i = (int)(rowId % n);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) {
          float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n) { float e = expf(rv[k] - mx); rv[k] = e; s += e; }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float inv256 = 256.f / s;
    uint8_t* o8 = w8 + rowId * n_pad;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n_pad) o8[j] = j < n ? pack_e4m3_1(rv[k] * inv256) : 0;
    }
    return;
  }
  extern __shared__ float srow[];
  float* out = (n <= 4096) ? srow : wScratch + rowId * n;
  __shared__ float red[8];
  float mx = -INFINITY;
  if (headMajor) {
    const float* fl = flat + rowId * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  } else {
    int h = (int)(rowId / n), i = (int)(rowId % n);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float s = 0.f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) { float e = expf(out[j] - mx); out[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[4 + (threadIdx.x >> 5)] = s;
  __syncthreads();
  float inv256 = 256.f / ((red[4] + red[6]) + (red[5] + red[7]));
  uint8_t* o8 = w8 + rowId * n_pad;
  for (int j = threadIdx.x; j < n_pad; j += blockDim.x)
    o8[j] = j < n ? pack_e4m3_1(out[j] * inv256) : 0;
#endif
}

// Kernel 1: msaVg8K<CM, FROM_LN, HAS_MASK>
// Persistent 2-WG CTA; W_v and W_g stay resident in SMEM.
// Writes v8 [8][S*32][n_pad] e4m3 (masked by msaMask when HAS_MASK) + sig8 [8][S][n][32] uint8.
template <int CM, bool FROM_LN, bool HAS_MASK>
__global__ void __launch_bounds__(256, CM == 64 ? 2 : 1)
msaVg8K(const float* __restrict__ msa, const half* __restrict__ lnIn,
        const float* __restrict__ gamma, const float* __restrict__ beta,
        const float* __restrict__ msaMask,
        const half* __restrict__ WvSw, const half* __restrict__ WgSw,
        uint8_t* __restrict__ v8, uint8_t* __restrict__ sig8,
        int S, int n, int n_pad) {
#if LF_MPWA90
  constexpr int D = 32, KBLKS = CM / 64, WBYTES = KBLKS * 32768, XBYTES = KBLKS * 8192;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sWv = sm;
  uint8_t* sWg = sWv + WBYTES;
  uint8_t* sX  = sWg + WBYTES;                // 2 * XBYTES
  uint8_t* sV  = sX + 2 * XBYTES;             // 2 * 10240 B: [4 h][32 e][80 j] per WG
  float* sG    = reinterpret_cast<float*>(sV + 20480);
  float* sB    = sG + CM;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t gmask = 0xfu << (g * 4);

  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sWv)[i] = reinterpret_cast<const uint4*>(WvSw)[i];
  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sWg)[i] = reinterpret_cast<const uint4*>(WgSw)[i];
  if constexpr (!FROM_LN) {
    if (tid < CM) { sG[tid] = gamma[tid]; sB[tid] = beta[tid]; }
  }
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX = sX + wg * XBYTES;
  uint8_t* myV = sV + wg * 10240;
  const uint32_t xU = smem_u32(myX);
  const uint32_t wvU = smem_u32(sWv), wgU = smem_u32(sWg);
  const int jt = (n + 63) >> 6;
  const int totalTiles = S * jt;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int lnRow = ltid >> 1, lnHalf = ltid & 1;
  const int r0 = wiw * 16 + g, r1 = r0 + 8;
  const int eOut = ltid >> 2, qOut = ltid & 3;

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int s = tile / jt, j0 = (tile % jt) * 64;
    const int jAbs = j0 + lnRow;

    if constexpr (FROM_LN) {
      // Read pre-LayerNormed f16 rows directly into SW128B myX
      if (jAbs < n) {
        const uint4* src = reinterpret_cast<const uint4*>(lnIn + ((size_t)s * n + jAbs) * CM);
#pragma unroll
        for (int kb = 0; kb < KBLKS; ++kb) {
          uint8_t* xDst = myX + kb * 8192;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            int gIdx = lnHalf * 4 + q;
            *reinterpret_cast<uint4*>(xDst + sw128(lnRow, gIdx)) = __ldg(src + kb * 8 + gIdx);
          }
        }
      } else {
        uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int kb = 0; kb < KBLKS; ++kb) {
          uint8_t* xDst = myX + kb * 8192;
#pragma unroll
          for (int q = 0; q < 4; ++q)
            *reinterpret_cast<uint4*>(xDst + sw128(lnRow, lnHalf * 4 + q)) = z;
        }
      }
    } else {
      // Fused LayerNorm directly from f32 t.msa
      constexpr int PER = CM / 2; // 32 or 64 floats per thread
      const int cBase = lnHalf * PER;
      float xv[PER];
      float sum = 0.f, sq = 0.f;
      if (jAbs < n) {
        const float4* src = reinterpret_cast<const float4*>(msa + ((size_t)s * n + jAbs) * CM + cBase);
#pragma unroll
        for (int i = 0; i < PER / 4; ++i) {
          float4 f = __ldg(src + i);
          xv[i*4+0] = f.x; xv[i*4+1] = f.y; xv[i*4+2] = f.z; xv[i*4+3] = f.w;
          sum += f.x + f.y + f.z + f.w;
          sq  += f.x*f.x + f.y*f.y + f.z*f.z + f.w*f.w;
        }
      } else {
#pragma unroll
        for (int i = 0; i < PER; ++i) xv[i] = 0.f;
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sq  += __shfl_xor_sync(0xffffffffu, sq, 1);
      float mean = sum * (1.f / (float)CM);
      float inv = rsqrtf(fmaxf(sq * (1.f / (float)CM) - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int q = 0; q < PER / 8; ++q) {
        int cc = cBase + q * 8;
        int kb = cc >> 6;
        int gIdx = (cc & 63) >> 3;
        uint4 v;
        if (jAbs < n) {
          float* p = xv + q * 8;
          v.x = pack_h2(fmaf((p[0] - mean) * inv, sG[cc+0], sB[cc+0]), fmaf((p[1] - mean) * inv, sG[cc+1], sB[cc+1]));
          v.y = pack_h2(fmaf((p[2] - mean) * inv, sG[cc+2], sB[cc+2]), fmaf((p[3] - mean) * inv, sG[cc+3], sB[cc+3]));
          v.z = pack_h2(fmaf((p[4] - mean) * inv, sG[cc+4], sB[cc+4]), fmaf((p[5] - mean) * inv, sG[cc+5], sB[cc+5]));
          v.w = pack_h2(fmaf((p[6] - mean) * inv, sG[cc+6], sB[cc+6]), fmaf((p[7] - mean) * inv, sG[cc+7], sB[cc+7]));
        } else {
          v = make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(myX + kb * 8192 + sw128(lnRow, gIdx)) = v;
      }
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    const bool ok0 = j0 + r0 < n, ok1 = j0 + r1 < n;
    const bool qValid = (j0 + qOut * 16) < n_pad;
    float m0 = 1.f, m1 = 1.f;
    if constexpr (HAS_MASK) {
      if (ok0) m0 = __ldg(msaMask + (size_t)s * n + j0 + r0);
      if (ok1) m1 = __ldg(msaMask + (size_t)s * n + j0 + r1);
    }

    // 1. V projection -> e4m3 transposed to [8][S*32][n_pad]
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float acc[64];
      const uint32_t w0 = wvU + (uint32_t)(half * 16384);
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(xU),      desc_sw128(w0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 32), desc_sw128(w0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 64), desc_sw128(w0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 96), desc_sw128(w0 + 96));
      if constexpr (CM == 128) {
        const uint32_t w1 = wvU + 32768u + (uint32_t)(half * 16384);
        const uint32_t x1 = xU + 8192u;
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1),      desc_sw128(w1));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 32), desc_sw128(w1 + 32));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 64), desc_sw128(w1 + 64));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 96), desc_sw128(w1 + 96));
      }
      wgmma_commit();
      wgmma_wait0();
#pragma unroll
      for (int lh = 0; lh < 4; ++lh) {
        const int b = lh * 16;
        uint8_t* dst = myV + lh * 2560;
        uint16_t p0, p1, p2, p3, q0, q1, q2, q3;
        if constexpr (HAS_MASK) {
          p0 = ok0 ? pack_e4m3x2(acc[b+0]*m0,  acc[b+1]*m0)  : 0;
          p1 = ok0 ? pack_e4m3x2(acc[b+4]*m0,  acc[b+5]*m0)  : 0;
          p2 = ok0 ? pack_e4m3x2(acc[b+8]*m0,  acc[b+9]*m0)  : 0;
          p3 = ok0 ? pack_e4m3x2(acc[b+12]*m0, acc[b+13]*m0) : 0;
          q0 = ok1 ? pack_e4m3x2(acc[b+2]*m1,  acc[b+3]*m1)  : 0;
          q1 = ok1 ? pack_e4m3x2(acc[b+6]*m1,  acc[b+7]*m1)  : 0;
          q2 = ok1 ? pack_e4m3x2(acc[b+10]*m1, acc[b+11]*m1) : 0;
          q3 = ok1 ? pack_e4m3x2(acc[b+14]*m1, acc[b+15]*m1) : 0;
        } else {
          p0 = ok0 ? pack_e4m3x2(acc[b+0],  acc[b+1])  : 0;
          p1 = ok0 ? pack_e4m3x2(acc[b+4],  acc[b+5])  : 0;
          p2 = ok0 ? pack_e4m3x2(acc[b+8],  acc[b+9])  : 0;
          p3 = ok0 ? pack_e4m3x2(acc[b+12], acc[b+13]) : 0;
          q0 = ok1 ? pack_e4m3x2(acc[b+2],  acc[b+3])  : 0;
          q1 = ok1 ? pack_e4m3x2(acc[b+6],  acc[b+7])  : 0;
          q2 = ok1 ? pack_e4m3x2(acc[b+10], acc[b+11]) : 0;
          q3 = ok1 ? pack_e4m3x2(acc[b+14], acc[b+15]) : 0;
        }
        dst[(tig*2 +  0) * 80 + r0] = p0 & 0xffu; dst[(tig*2 +  1) * 80 + r0] = p0 >> 8;
        dst[(tig*2 +  8) * 80 + r0] = p1 & 0xffu; dst[(tig*2 +  9) * 80 + r0] = p1 >> 8;
        dst[(tig*2 + 16) * 80 + r0] = p2 & 0xffu; dst[(tig*2 + 17) * 80 + r0] = p2 >> 8;
        dst[(tig*2 + 24) * 80 + r0] = p3 & 0xffu; dst[(tig*2 + 25) * 80 + r0] = p3 >> 8;
        dst[(tig*2 +  0) * 80 + r1] = q0 & 0xffu; dst[(tig*2 +  1) * 80 + r1] = q0 >> 8;
        dst[(tig*2 +  8) * 80 + r1] = q1 & 0xffu; dst[(tig*2 +  9) * 80 + r1] = q1 >> 8;
        dst[(tig*2 + 16) * 80 + r1] = q2 & 0xffu; dst[(tig*2 + 17) * 80 + r1] = q2 >> 8;
        dst[(tig*2 + 24) * 80 + r1] = q3 & 0xffu; dst[(tig*2 + 25) * 80 + r1] = q3 >> 8;
      }
      named_bar_sync(1 + wg, 128);
      if (qValid) {
#pragma unroll
        for (int lh = 0; lh < 4; ++lh) {
          uint4 vOut = *reinterpret_cast<const uint4*>(myV + lh * 2560 + eOut * 80 + qOut * 16);
          *reinterpret_cast<uint4*>(v8 + (((size_t)(half * 4 + lh) * S + s) * D + eOut) * n_pad + j0 + qOut * 16) = vOut;
        }
      }
      if (half == 0) named_bar_sync(1 + wg, 128);
    }

    // 2. Gate projection -> sigmoid(gate)*255 -> uint8 [8][S][n][32] (never masked by chaiMask)
    const int iAbs0 = j0 + r0, iAbs1 = j0 + r1;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float acc[64];
      const uint32_t w0 = wgU + (uint32_t)(half * 16384);
      wgmma_fence();
      wgmma_ss_n128k16_f16<0>(acc, desc_sw128(xU),      desc_sw128(w0));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 32), desc_sw128(w0 + 32));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 64), desc_sw128(w0 + 64));
      wgmma_ss_n128k16_f16<1>(acc, desc_sw128(xU + 96), desc_sw128(w0 + 96));
      if constexpr (CM == 128) {
        const uint32_t w1 = wgU + 32768u + (uint32_t)(half * 16384);
        const uint32_t x1 = xU + 8192u;
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1),      desc_sw128(w1));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 32), desc_sw128(w1 + 32));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 64), desc_sw128(w1 + 64));
        wgmma_ss_n128k16_f16<1>(acc, desc_sw128(x1 + 96), desc_sw128(w1 + 96));
      }
      wgmma_commit();
      wgmma_wait0();
#pragma unroll
      for (int lh = 0; lh < 4; ++lh) {
        const int b = lh * 16, h = half * 4 + lh;
        if (ok0) {
          uint32_t s0 = (uint32_t)__float2uint_rn(sigm255(acc[b+0]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+1]))  << 8);
          uint32_t s1 = (uint32_t)__float2uint_rn(sigm255(acc[b+4]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+5]))  << 8);
          uint32_t s2 = (uint32_t)__float2uint_rn(sigm255(acc[b+8]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+9]))  << 8);
          uint32_t s3 = (uint32_t)__float2uint_rn(sigm255(acc[b+12])) | ((uint32_t)__float2uint_rn(sigm255(acc[b+13])) << 8);
          uint2 out = xpose4x4_u16(s0 | (s1 << 16), s2 | (s3 << 16), tig, gmask);
          *reinterpret_cast<uint2*>(sig8 + (((size_t)h * S + s) * n + iAbs0) * D + tig * 8) = out;
        }
        if (ok1) {
          uint32_t s0 = (uint32_t)__float2uint_rn(sigm255(acc[b+2]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+3]))  << 8);
          uint32_t s1 = (uint32_t)__float2uint_rn(sigm255(acc[b+6]))  | ((uint32_t)__float2uint_rn(sigm255(acc[b+7]))  << 8);
          uint32_t s2 = (uint32_t)__float2uint_rn(sigm255(acc[b+10])) | ((uint32_t)__float2uint_rn(sigm255(acc[b+11])) << 8);
          uint32_t s3 = (uint32_t)__float2uint_rn(sigm255(acc[b+14])) | ((uint32_t)__float2uint_rn(sigm255(acc[b+15])) << 8);
          uint2 out = xpose4x4_u16(s0 | (s1 << 16), s2 | (s3 << 16), tig, gmask);
          *reinterpret_cast<uint2*>(sig8 + (((size_t)h * S + s) * n + iAbs1) * D + tig * 8) = out;
        }
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

struct PwaParams {
  CUtensorMap tmW;     // [heads*n][n_pad] e4m3, box {128, 128}
  CUtensorMap tmV;     // [heads*S*32][n_pad] e4m3, box {128, 128}
  const uint8_t* sig8; // [heads][S][n][32] uint8
  uint8_t* out8;       // [heads][S][n][32] e4m3
  int S, n, heads;
  float scale;         // 1 / (256 * 255)
};

// Kernel 2a: pwa90ResV_K (n <= 1024, V stays resident in SMEM across all ti tiles!)
__global__ void __launch_bounds__(256, 2)
pwa90ResV_K(const __grid_constant__ PwaParams p, int chunks) {
#if LF_MPWA90
  constexpr int BM = 128, BN = 128, BK = 128, D = 32, SG = BN / D;
  constexpr int ABYTES = BM * BK, BBYTES = BN * BK;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sA + 2 * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + chunks * BBYTES);
  uint64_t* barV = bars + 2;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t gmask = 0xfu << (g * 4);
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int sg = blockIdx.x / p.heads;
  const int s0 = sg * SG;
  const int vRowBase = (h * p.S + s0) * D;

  if (tid == 0) {
    mbar_init(bars + 0, 1); mbar_init(bars + 1, 1); mbar_init(barV, 1);
    fence_barrier_init();
    mbar_expect(barV, (uint32_t)(chunks * BBYTES));
    for (int c = 0; c < chunks; ++c)
      tma_load_2d(sB + c * BBYTES, &p.tmV, barV, c * BK, vRowBase);
    mbar_expect(bars + 0, ABYTES);
    tma_load_2d(sA, &p.tmW, bars + 0, 0, h * p.n);
  }
  __syncthreads();
  mbar_wait(barV, 0);

  uint32_t aPhase[2] = {0, 0};
  int aSlot = 0;
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK);
  const uint32_t sB_u = smem_u32(sB);

  for (int ti = 0; ti < it; ++ti) {
    const int i0 = ti * BM;
    const int wRowBase = h * p.n + i0;
    const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;

    float acc[64];
    {
      int cur = aSlot & 1;
      mbar_wait(bars + cur, aPhase[cur]);
      aPhase[cur] ^= 1;
      if (tid == 0) {
        int nxt = cur ^ 1;
        if (chunks > 1) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, BK, wRowBase);
        } else if (ti + 1 < it) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, 0, h * p.n + (ti + 1) * BM);
        }
      }
      const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
      const uint32_t b0 = sB_u;
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      aSlot++;
    }
    for (int ch = 1; ch < chunks; ++ch) {
      wgmma_wait0();
      __syncthreads();
      int cur = aSlot & 1;
      mbar_wait(bars + cur, aPhase[cur]);
      aPhase[cur] ^= 1;
      if (tid == 0) {
        int nxt = cur ^ 1;
        if (ch + 1 < chunks) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, (ch + 1) * BK, wRowBase);
        } else if (ti + 1 < it) {
          mbar_expect(bars + nxt, ABYTES);
          tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, 0, h * p.n + (ti + 1) * BM);
        }
      }
      const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
      const uint32_t b0 = sB_u + (uint32_t)(ch * BBYTES);
      wgmma_fence();
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
      wgmma_commit();
      aSlot++;
    }

    uint2 sgR0[SG], sgR1[SG];
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs < p.S && r0 < p.n)
        sgR0[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
      if (sAbs < p.S && r1 < p.n)
        sgR1[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
    }
    wgmma_wait0();
    if (ti + 1 < it) __syncthreads();

    const float sc = p.scale;
#pragma unroll
    for (int ss = 0; ss < SG; ++ss) {
      const int sAbs = s0 + ss;
      if (sAbs >= p.S) continue;
      const int b = ss * 16;
      if (r0 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
        const uint2 sgT = xpose4x4_u16(sgR0[ss].x, sgR0[ss].y, tig, gmask);
        uint32_t g0 = sgT.x, g1 = sgT.y;
        uint16_t p0 = pack_e4m3x2(acc[b + 0]  * sc * (float)(g0 & 0xffu),        acc[b + 1]  * sc * (float)((g0 >> 8) & 0xffu));
        uint16_t p1 = pack_e4m3x2(acc[b + 4]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 5]  * sc * (float)(g0 >> 24));
        uint16_t p2 = pack_e4m3x2(acc[b + 8]  * sc * (float)(g1 & 0xffu),        acc[b + 9]  * sc * (float)((g1 >> 8) & 0xffu));
        uint16_t p3 = pack_e4m3x2(acc[b + 12] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 13] * sc * (float)(g1 >> 24));
        uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
        *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
      }
      if (r1 < p.n) {
        const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
        const uint2 sgT = xpose4x4_u16(sgR1[ss].x, sgR1[ss].y, tig, gmask);
        uint32_t g0 = sgT.x, g1 = sgT.y;
        uint16_t p0 = pack_e4m3x2(acc[b + 2]  * sc * (float)(g0 & 0xffu),        acc[b + 3]  * sc * (float)((g0 >> 8) & 0xffu));
        uint16_t p1 = pack_e4m3x2(acc[b + 6]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 7]  * sc * (float)(g0 >> 24));
        uint16_t p2 = pack_e4m3x2(acc[b + 10] * sc * (float)(g1 & 0xffu),        acc[b + 11] * sc * (float)((g1 >> 8) & 0xffu));
        uint16_t p3 = pack_e4m3x2(acc[b + 14] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 15] * sc * (float)(g1 >> 24));
        uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
        *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
      }
    }
  }
#endif
}

// Kernel 2b: pwa90StreamK (for large n > 1024, 2 ping-pong stages of A + B = 64 KB SMEM)
__global__ void __launch_bounds__(256, 2)
pwa90StreamK(const __grid_constant__ PwaParams p, int chunks) {
#if LF_MPWA90
  constexpr int BM = 128, BN = 128, BK = 128, D = 32, SG = BN / D;
  constexpr int ABYTES = BM * BK, BBYTES = BN * BK, SBYTES = ABYTES + BBYTES;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + 2 * ABYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB + 2 * BBYTES);

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const uint32_t gmask = 0xfu << (g * 4);
  const int it = (p.n + BM - 1) / BM;
  const int h = blockIdx.x % p.heads;
  const int ti = (blockIdx.x / p.heads) % it;
  const int sg = blockIdx.x / (p.heads * it);
  const int i0 = ti * BM, s0 = sg * SG;
  const int wRowBase = h * p.n + i0, vRowBase = (h * p.S + s0) * D;

  if (tid == 0) {
    mbar_init(bars + 0, 1); mbar_init(bars + 1, 1);
    fence_barrier_init();
    mbar_expect(bars + 0, SBYTES);
    tma_load_2d(sA, &p.tmW, bars + 0, 0, wRowBase);
    tma_load_2d(sB, &p.tmV, bars + 0, 0, vRowBase);
  }
  __syncthreads();

  uint32_t phase[2] = {0, 0};
  const uint32_t sA_u = smem_u32(sA) + (uint32_t)(wg * 64 * BK);
  const uint32_t sB_u = smem_u32(sB);
  float acc[64];

  {
    mbar_wait(bars + 0, phase[0]); phase[0] ^= 1;
    if (tid == 0 && chunks > 1) {
      mbar_expect(bars + 1, SBYTES);
      tma_load_2d(sA + ABYTES, &p.tmW, bars + 1, BK, wRowBase);
      tma_load_2d(sB + BBYTES, &p.tmV, bars + 1, BK, vRowBase);
    }
    wgmma_fence();
    wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(sA_u),      desc_sw128(sB_u));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 32), desc_sw128(sB_u + 32));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 64), desc_sw128(sB_u + 64));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(sA_u + 96), desc_sw128(sB_u + 96));
    wgmma_commit();
  }
  for (int ch = 1; ch < chunks; ++ch) {
    wgmma_wait0();
    __syncthreads();
    int cur = ch & 1, nxt = cur ^ 1;
    mbar_wait(bars + cur, phase[cur]); phase[cur] ^= 1;
    if (tid == 0 && ch + 1 < chunks) {
      mbar_expect(bars + nxt, SBYTES);
      tma_load_2d(sA + nxt * ABYTES, &p.tmW, bars + nxt, (ch + 1) * BK, wRowBase);
      tma_load_2d(sB + nxt * BBYTES, &p.tmV, bars + nxt, (ch + 1) * BK, vRowBase);
    }
    const uint32_t a0 = sA_u + (uint32_t)(cur * ABYTES);
    const uint32_t b0 = sB_u + (uint32_t)(cur * BBYTES);
    wgmma_fence();
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0),      desc_sw128(b0));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 32), desc_sw128(b0 + 32));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 64), desc_sw128(b0 + 64));
    wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(a0 + 96), desc_sw128(b0 + 96));
    wgmma_commit();
  }

  const int r0 = i0 + wg * 64 + wiw * 16 + g, r1 = r0 + 8;
  uint2 sgR0[SG], sgR1[SG];
#pragma unroll
  for (int ss = 0; ss < SG; ++ss) {
    const int sAbs = s0 + ss;
    if (sAbs < p.S && r0 < p.n)
      sgR0[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r0) * D + tig * 8));
    if (sAbs < p.S && r1 < p.n)
      sgR1[ss] = __ldg(reinterpret_cast<const uint2*>(p.sig8 + (((size_t)h * p.S + sAbs) * p.n + r1) * D + tig * 8));
  }
  wgmma_wait0();

  const float sc = p.scale;
#pragma unroll
  for (int ss = 0; ss < SG; ++ss) {
    const int sAbs = s0 + ss;
    if (sAbs >= p.S) continue;
    const int b = ss * 16;
    if (r0 < p.n) {
      const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r0) * D;
      const uint2 sgT = xpose4x4_u16(sgR0[ss].x, sgR0[ss].y, tig, gmask);
      uint32_t g0 = sgT.x, g1 = sgT.y;
      uint16_t p0 = pack_e4m3x2(acc[b + 0]  * sc * (float)(g0 & 0xffu),        acc[b + 1]  * sc * (float)((g0 >> 8) & 0xffu));
      uint16_t p1 = pack_e4m3x2(acc[b + 4]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 5]  * sc * (float)(g0 >> 24));
      uint16_t p2 = pack_e4m3x2(acc[b + 8]  * sc * (float)(g1 & 0xffu),        acc[b + 9]  * sc * (float)((g1 >> 8) & 0xffu));
      uint16_t p3 = pack_e4m3x2(acc[b + 12] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 13] * sc * (float)(g1 >> 24));
      uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
      *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
    }
    if (r1 < p.n) {
      const size_t baseOff = (((size_t)h * p.S + sAbs) * p.n + r1) * D;
      const uint2 sgT = xpose4x4_u16(sgR1[ss].x, sgR1[ss].y, tig, gmask);
      uint32_t g0 = sgT.x, g1 = sgT.y;
      uint16_t p0 = pack_e4m3x2(acc[b + 2]  * sc * (float)(g0 & 0xffu),        acc[b + 3]  * sc * (float)((g0 >> 8) & 0xffu));
      uint16_t p1 = pack_e4m3x2(acc[b + 6]  * sc * (float)((g0 >> 16) & 0xffu), acc[b + 7]  * sc * (float)(g0 >> 24));
      uint16_t p2 = pack_e4m3x2(acc[b + 10] * sc * (float)(g1 & 0xffu),        acc[b + 11] * sc * (float)((g1 >> 8) & 0xffu));
      uint16_t p3 = pack_e4m3x2(acc[b + 14] * sc * (float)((g1 >> 16) & 0xffu), acc[b + 15] * sc * (float)(g1 >> 24));
      uint2 out = xpose4x4_u16((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16), tig, gmask);
      *reinterpret_cast<uint2*>(p.out8 + baseOff + tig * 8) = out;
    }
  }
#endif
}

// Kernel 3: msaOut8K<CM>
// Reads contiguous out8 [8][S][n][32] e4m3, multiplies by W_out (e4m3 SW128B in SMEM), residual-adds to t.msa [S][n][CM] f32.
template <int CM>
__global__ void __launch_bounds__(256, CM == 64 ? 3 : 2)
msaOut8K(const uint8_t* __restrict__ out8, const uint8_t* __restrict__ WoutSw,
         float* __restrict__ msa, const float* __restrict__ dInvScale, int S, int n) {
#if LF_MPWA90
  constexpr int D = 32, WBYTES = CM * 256, WHALF = CM * 128;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* sW = sm;              // WBYTES (16 KB for CM=64, 32 KB for CM=128)
  uint8_t* sX = sW + WBYTES;     // 2 * 16 KB (2 halves of [64 M][128 K] e4m3 SW128B per WG)

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127, wiw = ltid >> 5, lane = ltid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const float wScale = *dInvScale;

  for (int i = tid; i < WBYTES / 16; i += 256)
    reinterpret_cast<uint4*>(sW)[i] = reinterpret_cast<const uint4*>(WoutSw)[i];
  fence_proxy_async();
  __syncthreads();

  uint8_t* myX0 = sX + wg * 16384;
  uint8_t* myX1 = myX0 + 8192;
  const uint32_t x0U = smem_u32(myX0), x1U = smem_u32(myX1);
  const uint32_t w0U = smem_u32(sW),   w1U = smem_u32(sW + WHALF);
  const int jt = (n + 63) >> 6;
  const int totalTiles = S * jt;
  const int nWGs = gridDim.x * 2;
  const int wgId = blockIdx.x * 2 + wg;

  const int rLd = ltid >> 1, halfD = ltid & 1;

  for (int tile = wgId; tile < totalTiles; tile += nWGs) {
    const int s = tile / jt, j0 = (tile % jt) * 64;
    const bool okLd = (j0 + rLd) < n;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint4 v = okLd ? __ldg(reinterpret_cast<const uint4*>(out8 + (((size_t)h * S + s) * n + j0 + rLd) * D + halfD * 16))
                     : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(myX0 + sw128(rLd, h * 2 + halfD)) = v;
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint4 v = okLd ? __ldg(reinterpret_cast<const uint4*>(out8 + (((size_t)(h + 4) * S + s) * n + j0 + rLd) * D + halfD * 16))
                     : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(myX1 + sw128(rLd, h * 2 + halfD)) = v;
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);

    float acc[CM / 2];
    wgmma_fence();
    if constexpr (CM == 64) {
      wgmma_ss_n64k32_e4m3<0>(acc, desc_sw128(x0U),      desc_sw128(w0U));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
      wgmma_ss_n64k32_e4m3<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
    } else {
      wgmma_ss_n128k32_e4m3<0>(acc, desc_sw128(x0U),      desc_sw128(w0U));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x0U + 32), desc_sw128(w0U + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x0U + 64), desc_sw128(w0U + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x0U + 96), desc_sw128(w0U + 96));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x1U),      desc_sw128(w1U));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x1U + 32), desc_sw128(w1U + 32));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x1U + 64), desc_sw128(w1U + 64));
      wgmma_ss_n128k32_e4m3<1>(acc, desc_sw128(x1U + 96), desc_sw128(w1U + 96));
    }
    wgmma_commit();
    wgmma_wait0();

    const int r0 = j0 + wiw * 16 + g, r1 = r0 + 8;
    if (r0 < n) {
      float* dst = msa + ((size_t)s * n + r0) * CM;
#pragma unroll
      for (int k = 0; k < CM / 8; ++k) {
        int c = k * 8 + tig * 2;
        float2 cur = *reinterpret_cast<const float2*>(dst + c);
        cur.x = fmaf(acc[k*4 + 0], wScale, cur.x);
        cur.y = fmaf(acc[k*4 + 1], wScale, cur.y);
        *reinterpret_cast<float2*>(dst + c) = cur;
      }
    }
    if (r1 < n) {
      float* dst = msa + ((size_t)s * n + r1) * CM;
#pragma unroll
      for (int k = 0; k < CM / 8; ++k) {
        int c = k * 8 + tig * 2;
        float2 cur = *reinterpret_cast<const float2*>(dst + c);
        cur.x = fmaf(acc[k*4 + 2], wScale, cur.x);
        cur.y = fmaf(acc[k*4 + 3], wScale, cur.y);
        *reinterpret_cast<float2*>(dst + c) = cur;
      }
    }
    named_bar_sync(1 + wg, 128);
  }
#endif
}

struct PackedW {
  half* WvSw = nullptr;
  half* WgSw = nullptr;
  uint8_t* WoutSw = nullptr;
  float* dInvScale = nullptr;
};

inline bool enabled(int S, int n, int Cm, int heads, int d) {
  static const bool on = fp8TriHopper() && !(getenv("AF3_MSAPWA90") && !atoi(getenv("AF3_MSAPWA90")));
  return on && S >= 32 && n >= 16 && (Cm == 64 || Cm == 128) && heads == 8 && d == 32;
}

inline void makeMap2D128(CUtensorMap* m, void* ptr, int rows, int cols, int boxR, int boxC) {
  cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  cuuint64_t strides[1] = { (cuuint64_t)cols };
  cuuint32_t box[2] = { (cuuint32_t)boxC, (cuuint32_t)boxR };
  cuuint32_t elem[2] = { 1, 1 };
  CUresult r = tc5a::encoder()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, dims, strides, box, elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "mpwa90: cuTensorMapEncodeTiled err %d\n", (int)r); lfExit(1); }
}

inline void run(float* msa, const half* lnIn, const float* msaMask, bool chaiMask,
                const float* flat, const float* keyMask, bool headMajor,
                int S, int n, int Cm, int Sc, const std::string& pre) {
  const int heads = 8, D = 32, Wd = 256;
  const int n_pad = (n + 31) & ~31;
  const float* Wv = W(pre + ".vProjection");
  const float* Wg = W(pre + ".gatingQuery");
  const float* Wout = W(pre + ".outputProjection");
  const float* gamma = W(pre + ".actNormScale");
  const float* beta = W(pre + ".actNormOffset");

  static std::map<const float*, PackedW> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  auto& pw = cache[Wv];
  if (!pw.WvSw) {
    const size_t wHalf = (size_t)256 * Cm;
    pw.WvSw = wpool<half>(wHalf);
    pw.WgSw = wpool<half>(wHalf);
    pw.WoutSw = wpool<uint8_t>(wHalf);
    pw.dInvScale = wpool<float>(1);
    if (Cm == 64) packMsaWeightsK<64><<<1, 256, 0, STREAM>>>(Wv, Wg, Wout, gamma, pw.WvSw, pw.WgSw, pw.WoutSw, pw.dInvScale);
    else          packMsaWeightsK<128><<<1, 256, 0, STREAM>>>(Wv, Wg, Wout, gamma, pw.WvSw, pw.WgSw, pw.WoutSw, pw.dInvScale);
  }

  // Softmax weights -> w8 [8][n][n_pad] e4m3 * 256
  float* wScratch = (n > 4096) ? scratch<float>("msaatt.w", (size_t)heads * n * n) : nullptr;
  uint8_t* w8 = scratch<uint8_t>("msaatt.w8", (size_t)heads * n * n_pad);
  msaWeights8K<<<(unsigned)(heads * n), (n <= 256 ? 32 : 128), (n > 256 && n <= 4096 ? n * sizeof(float) : 0), STREAM>>>(
      flat, keyMask, wScratch, w8, n, n_pad, heads, headMajor);

  // Compact 1-byte intermediates (3 B/elem total!)
  uint8_t* v8   = scratch<uint8_t>("msaatt.v8",   (size_t)heads * Sc * D * n_pad);
  uint8_t* sig8 = scratch<uint8_t>("msaatt.sig8", (size_t)Sc * n * Wd);
  uint8_t* out8 = scratch<uint8_t>("msaatt.out8", (size_t)Sc * n * Wd);

  static LF_TLS bool attrSet = false;
  const int smemVg64  = 2 * 32768 + 2 * 8192 + 20480 + 512;
  const int smemVg128 = 2 * 65536 + 2 * 16384 + 20480 + 1024;
  const int smemOut64 = 16384 + 32768, smemOut128 = 32768 + 32768;
  const int smemStream = 2 * (128 * 128 + 128 * 128) + 64;
  if (!attrSet) {
    CK(cudaFuncSetAttribute(msaVg8K<64, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg8K<64, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg8K<64, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg8K<64, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg64));
    CK(cudaFuncSetAttribute(msaVg8K<128, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
    CK(cudaFuncSetAttribute(msaVg8K<128, false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
    CK(cudaFuncSetAttribute(msaVg8K<128, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
    CK(cudaFuncSetAttribute(msaVg8K<128, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemVg128));
    CK(cudaFuncSetAttribute(msaOut8K<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut64));
    CK(cudaFuncSetAttribute(msaOut8K<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemOut128));
    CK(cudaFuncSetAttribute(pwa90ResV_K,   cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 16384 + 8 * 16384 + 64));
    CK(cudaFuncSetAttribute(pwa90StreamK,  cudaFuncAttributeMaxDynamicSharedMemorySize, smemStream));
    attrSet = true;
  }

  const int sm = tri90::smCount();
  const int chunks = (n + 127) / 128;
  const bool useResV = (chunks <= 8);
  const int smemPwa = useResV ? (2 * 16384 + chunks * 16384 + 64) : smemStream;
  const int gridVg = (Cm == 64) ? (sm * 2) : sm;
  const int gridOut = (Cm == 64) ? (sm * 3) : (sm * 2);

  for (int s0 = 0; s0 < S; s0 += Sc) {
    const int sc = std::min(Sc, S - s0);
    float* msaC = msa + (size_t)s0 * n * Cm;
    const half* lnC = lnIn ? (lnIn + (size_t)s0 * n * Cm) : nullptr;
    const float* maskC = chaiMask ? (msaMask + (size_t)s0 * n) : nullptr;
    const bool fromLn = (lnC != nullptr);

    if (Cm == 64) {
      if (!fromLn && !chaiMask) msaVg8K<64, false, false><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else if (!fromLn && chaiMask) msaVg8K<64, false, true><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else if (fromLn && !chaiMask) msaVg8K<64, true, false><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else                          msaVg8K<64, true, true><<<gridVg, 256, smemVg64, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
    } else {
      if (!fromLn && !chaiMask) msaVg8K<128, false, false><<<gridVg, 256, smemVg128, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else if (!fromLn && chaiMask) msaVg8K<128, false, true><<<gridVg, 256, smemVg128, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else if (fromLn && !chaiMask) msaVg8K<128, true, false><<<gridVg, 256, smemVg128, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
      else                          msaVg8K<128, true, true><<<gridVg, 256, smemVg128, STREAM>>>(msaC, lnC, gamma, beta, maskC, pw.WvSw, pw.WgSw, v8, sig8, sc, n, n_pad);
    }

    PwaParams pp{};
    makeMap2D128(&pp.tmW, w8, heads * n, n_pad, 128, 128);
    makeMap2D128(&pp.tmV, v8, heads * sc * D, n_pad, 128, 128);
    pp.sig8 = sig8; pp.out8 = out8; pp.S = sc; pp.n = n; pp.heads = heads;
    pp.scale = 1.f / (256.f * 255.f);
    const int nsg = (sc + 3) / 4;
    if (useResV) {
      pwa90ResV_K<<<(unsigned)(heads * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
    } else {
      const int it = (n + 127) / 128;
      pwa90StreamK<<<(unsigned)(heads * it * nsg), 256, smemPwa, STREAM>>>(pp, chunks);
    }

    if (Cm == 64) msaOut8K<64><<<gridOut, 256, smemOut64, STREAM>>>(out8, pw.WoutSw, msaC, pw.dInvScale, sc, n);
    else          msaOut8K<128><<<gridOut, 256, smemOut128, STREAM>>>(out8, pw.WoutSw, msaC, pw.dInvScale, sc, n);
  }
}

}  // namespace mpwa90
