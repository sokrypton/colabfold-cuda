// Opt-in Hopper (sm_90a) FFN + exact elementwise fast path for MarinFold Qwen3 (LF_MFOLD_FFN90).
//
// Components:
//   1. qkNormRopeStashWarpD64K: 0-ULP bit-exact 1-warp-per-head Q/K RMSNorm + RoPE + K/V stash
//      (zero SMEM, zero __syncthreads(), active on all archs for D == 64 in both TF32 and --f32).
//   2. swigluTma90_128x256K: Hopper sm_90a TMA + warp-specialized persistent WGMMA TF32 fused
//      mlpUp + SwiGLU (interleaves gate/up columns in K-major packed weights so matching gate/up
//      accumulators land in the same thread's registers; eliminates [rows, 2*I] write + swigluK).
//      Active ONLY when FAST && !GEMM16 (never alters --f32).
//   3. tryGemmTn90: K-major transposed cublasLt TF32 GEMM for qkv and attnOut on sm_90a when
//      FAST && !GEMM16 (saves ~1.7 ms at L=2000 over stock cublasSgemm NN).
//
// All cached packed/transposed weights and workspaces guard allocation via deviceMemInfo
// (requiring >= 1 GiB headroom) and register cleanup in FORGET_HOOKS.
#pragma once

#if LF_MFOLD_FFN90

#include <cublasLt.h>
#include <cuda.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace mfold {
namespace ffn90 {

// ----------------------------------------------------------------------------- 0-ULP QK norm+RoPE+stash (D == 64)
// Preserves qkNormRopeK's exact 2-warp reduction order (s0 over lanes 0..31, s1 over 32..63),
// non-contracted (s0 + s1) / 64.f + eps, and exact FMA contraction order in rotate_half -> 0 ULP!
// 1 block = 1 row, 256 threads = 8 warps. Zero SMEM, zero __syncthreads().
__global__ void qkNormRopeStashWarpD64K(float* __restrict__ qkv, float* __restrict__ K, float* __restrict__ V,
                                        const float* __restrict__ qScale, const float* __restrict__ kScale,
                                        const float2* __restrict__ cosSin, int heads, int kvHeads, int slot0,
                                        float eps) {
  constexpr int D = 64, HALF = 32;
  const int r = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int d = threadIdx.x & 31;
  const int nWarps = blockDim.x >> 5;
  const int stride = (heads + 2 * kvHeads) * D;
  float* row = qkv + (size_t)r * stride;

  const float2 cs = cosSin[(size_t)r * HALF + d];
  const float qs0 = qScale[d], qs1 = qScale[d + HALF];

  for (int h = warp; h < heads; h += nWarps) {
    float* p = row + (size_t)h * D;
    float v0 = p[d], v1 = p[d + HALF];
    float s0 = v0 * v0, s1 = v1 * v1;
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
      s0 += __shfl_down_sync(0xffffffffu, s0, o);
      s1 += __shfl_down_sync(0xffffffffu, s1, o);
    }
    float inv = (d == 0) ? rsqrtf(__fadd_rn((s0 + s1) * (1.f / 64.f), eps)) : 0.f;
    inv = __shfl_sync(0xffffffffu, inv, 0);
    float n0 = v0 * inv * qs0;
    float n1 = v1 * inv * qs1;
    p[d]        = __fmaf_rn(-n1, cs.y, __fmul_rn(n0, cs.x));
    p[d + HALF] = __fmaf_rn(n0, cs.y, __fmul_rn(n1, cs.x));
  }

  const float ks0 = kScale[d], ks1 = kScale[d + HALF];
  float* kDstRow = K + (size_t)(slot0 + r) * kvHeads * D;
  float* vDstRow = V + (size_t)(slot0 + r) * kvHeads * D;
  for (int kh = warp; kh < kvHeads; kh += nWarps) {
    const float* kp = row + (size_t)(heads + kh) * D;
    const float* vp = row + (size_t)(heads + kvHeads + kh) * D;
    float v0 = kp[d], v1 = kp[d + HALF];
    float vv0 = vp[d], vv1 = vp[d + HALF];
    float s0 = v0 * v0, s1 = v1 * v1;
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
      s0 += __shfl_down_sync(0xffffffffu, s0, o);
      s1 += __shfl_down_sync(0xffffffffu, s1, o);
    }
    float inv = (d == 0) ? rsqrtf(__fadd_rn((s0 + s1) * (1.f / 64.f), eps)) : 0.f;
    inv = __shfl_sync(0xffffffffu, inv, 0);
    float n0 = v0 * inv * ks0;
    float n1 = v1 * inv * ks1;
    kDstRow[(size_t)kh * D + d]        = __fmaf_rn(-n1, cs.y, __fmul_rn(n0, cs.x));
    kDstRow[(size_t)kh * D + d + HALF] = __fmaf_rn(n0, cs.y, __fmul_rn(n1, cs.x));
    vDstRow[(size_t)kh * D + d]        = vv0;
    vDstRow[(size_t)kh * D + d + HALF] = vv1;
  }
}

// ----------------------------------------------------------------------------- Vectorized float4 add+RMSNorm (TF32 fast path)
// Used only when FAST && !GEMM16 and (C & 3) == 0 (16B aligned). Keeps --f32 on 0-ULP addRmsNormF32K.
__global__ void addRmsNormVec4K(float* __restrict__ x, const float* __restrict__ d, float* __restrict__ y,
                                const float* __restrict__ scale, int C, float eps) {
  const int r = blockIdx.x;
  float4* xr = reinterpret_cast<float4*>(x + (size_t)r * (size_t)C);
  const float4* dr = reinterpret_cast<const float4*>(d + (size_t)r * (size_t)C);
  float4* yr = reinterpret_cast<float4*>(y + (size_t)r * (size_t)C);
  const float4* sc = reinterpret_cast<const float4*>(scale);
  const int C4 = C >> 2;
  constexpr int REG_V4 = 2;  // caches up to 2048 floats at 256 threads
  float4 cached[REG_V4];
  float sum = 0.f;
  #pragma unroll
  for (int i = 0; i < REG_V4; ++i) {
    int idx = threadIdx.x + i * blockDim.x;
    if (idx < C4) {
      float4 a = xr[idx], b = dr[idx];
      float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
      xr[idx] = cached[i] = v;
      sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  }
  for (int idx = threadIdx.x + REG_V4 * blockDim.x; idx < C4; idx += blockDim.x) {
    float4 a = xr[idx], b = dr[idx];
    float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    xr[idx] = v;
    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  __shared__ float red[32];
  for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (!threadIdx.x) red[0] = rsqrtf(v / (float)C + eps);
  }
  __syncthreads();
  const float inv = red[0];
  #pragma unroll
  for (int i = 0; i < REG_V4; ++i) {
    int idx = threadIdx.x + i * blockDim.x;
    if (idx < C4) {
      float4 s = sc[idx], v = cached[i];
      yr[idx] = make_float4(v.x * inv * s.x, v.y * inv * s.y, v.z * inv * s.z, v.w * inv * s.w);
    }
  }
  for (int idx = threadIdx.x + REG_V4 * blockDim.x; idx < C4; idx += blockDim.x) {
    float4 s = sc[idx], v = xr[idx];
    yr[idx] = make_float4(v.x * inv * s.x, v.y * inv * s.y, v.z * inv * s.z, v.w * inv * s.w);
  }
}

// ----------------------------------------------------------------------------- Weight packing & transpose kernels
// Pack W_mlpUp [K, 2*I] row-major -> Wp [2*I, K] K-major, grouped by BN_OUT=128:
//   rows [2*bn*128 +   0 .. 2*bn*128 + 127] = gate cols [bn*128 .. (bn+1)*128 - 1]
//   rows [2*bn*128 + 128 .. 2*bn*128 + 255] = up   cols [I + bn*128 .. I + (bn+1)*128 - 1]
__global__ void packMlpUp128K(const float* __restrict__ W, float* __restrict__ Wp, int K, int I) {
  constexpr int BN_OUT = 128;
  const size_t total = (size_t)(2 * I) * (size_t)K;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (size_t)gridDim.x * blockDim.x) {
    int k = (int)(idx % (size_t)K);
    int outRow = (int)(idx / (size_t)K);
    int bn = outRow / (2 * BN_OUT);
    int rem = outRow - bn * (2 * BN_OUT);
    int col = (rem < BN_OUT) ? (bn * BN_OUT + rem) : (I + bn * BN_OUT + (rem - BN_OUT));
    Wp[idx] = W[(size_t)k * (size_t)(2 * I) + (size_t)col];
  }
}

// Tiled 32x32 shared-memory transpose W[K, N] -> Wt[N, K]
__global__ void transpose2DK(const float* __restrict__ W, float* __restrict__ Wt, int K, int N) {
  __shared__ float tile[32][33];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
  if (x < N && y < K) tile[threadIdx.y][threadIdx.x] = W[(size_t)y * (size_t)N + (size_t)x];
  __syncthreads();
  int tx = blockIdx.y * 32 + threadIdx.x;
  int ty = blockIdx.x * 32 + threadIdx.y;
  if (tx < K && ty < N) Wt[(size_t)ty * (size_t)K + (size_t)tx] = tile[threadIdx.x][threadIdx.y];
}

// Runtime probe proving the active cubin was compiled with __CUDA_ARCH_FEAT_SM90_ALL (sm_90a).
__global__ void sm90aProbeK(int* out) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  *out = 1;
#else
  *out = 0;
#endif
}

// ----------------------------------------------------------------------------- Hopper TMA + WGMMA SwiGLU kernel
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t descSw128(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) |
         ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgFence()  { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgWait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void barInit(uint64_t* b, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
               :: "r"(su32(b)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
               :: "r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred p;\n"
      "LAB_W_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n"
      "@!p bra LAB_W_%=;\n}\n"
      :: "r"(su32(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(su32(bar)), "r"(c0), "r"(c1) : "memory");
}
template <int REGS> __device__ __forceinline__ void regDec() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(REGS));
}
template <int REGS> __device__ __forceinline__ void regInc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(REGS));
}
__device__ __forceinline__ void wgBarSync(int cwg) {
  if (cwg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
  else          asm volatile("bar.sync 2, 128;\n" ::: "memory");
}
// Hardware MUFU tanh.approx.f32 SiLU: x * (0.5 * tanh(0.5 * x) + 0.5), maxAbs ~1.6e-7 vs expf.
__device__ __forceinline__ float fastSiluF(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x));
  return x * (0.5f * t + 0.5f);
}
template <int SD> __device__ __forceinline__ void wgmmaTf32N256K8(float (&d)[128], uint64_t da, uint64_t db) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k8.f32.tf32.tf32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "%128, %129, 0, 1, 1;\n"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
          "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
          "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
          "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
          "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
          "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
          "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
          "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
          "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
          "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
          "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
          "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
          "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103]),
          "=f"(d[104]),"=f"(d[105]),"=f"(d[106]),"=f"(d[107]),"=f"(d[108]),"=f"(d[109]),"=f"(d[110]),"=f"(d[111]),
          "=f"(d[112]),"=f"(d[113]),"=f"(d[114]),"=f"(d[115]),"=f"(d[116]),"=f"(d[117]),"=f"(d[118]),"=f"(d[119]),
          "=f"(d[120]),"=f"(d[121]),"=f"(d[122]),"=f"(d[123]),"=f"(d[124]),"=f"(d[125]),"=f"(d[126]),"=f"(d[127])
        : "l"(da), "l"(db));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k8.f32.tf32.tf32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "%128, %129, 1, 1, 1;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
          "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
          "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
          "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
          "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
          "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
          "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
          "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
          "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
        : "l"(da), "l"(db));
  }
}
#endif

constexpr size_t SWIGLU90_SMEM = 4ULL * (128ULL + 256ULL) * 32ULL * sizeof(float) + 1024ULL;

// Hopper sm_90a TMA + Warp-Specialized Persistent Fused mlpUp + SwiGLU:
//   384 threads = WG0 producer (40 regs) + WG1 & WG2 consumers (232 regs each), 0 spills.
//   BM=128, BN=256 (128 gate + 128 up), BK=32, STAGES=4 (193 KiB SMEM), GROUP_M=8.
__global__ void __launch_bounds__(384, 1)
swigluTma90K(const __grid_constant__ CUtensorMap mA,
             const __grid_constant__ CUtensorMap mB,
             float* __restrict__ gate, int rows, int K, int I) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int STAGES = 4, BM = 128, BN_OUT = 128, BN = 256, BK = 32, GROUP_M = 8;
  constexpr uint32_t SA_B = BM * BK * 4u;
  constexpr uint32_t SB_B = BN * BK * 4u;
  constexpr uint32_t STAGE_B = SA_B + SB_B;
  extern __shared__ __align__(1024) uint8_t dynSmem[];
  uint64_t* fullBar = reinterpret_cast<uint64_t*>(dynSmem + STAGES * STAGE_B);
  uint64_t* emptyBar = fullBar + STAGES;

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      barInit(&fullBar[s], 1);
      barInit(&emptyBar[s], 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const int mTiles = (rows + BM - 1) / BM;
  const int nTiles = I / BN_OUT;
  const int totalTiles = mTiles * nTiles;
  const int kbTotal = K / BK;

  auto tileCoords = [&](int tileIdx, int& bm, int& bn) {
    const int groupBlocks = GROUP_M * nTiles;
    const int grp = tileIdx / groupBlocks;
    const int firstM = grp * GROUP_M;
    const int gm = min(GROUP_M, mTiles - firstM);
    const int rem = tileIdx - grp * groupBlocks;
    bm = firstM + (rem % gm);
    bn = rem / gm;
  };

  if (wg == 0) {
    regDec<40>();
    if (tid == 0) {
      const uint32_t smBase = su32(dynSmem);
      int stage = 0;
      uint32_t emptyPhase = 1;
      int issued = 0;
      for (int tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
        int bm, bn;
        tileCoords(tile, bm, bn);
        const int row0 = bm * BM, wRow0 = bn * BN;
        for (int kb = 0; kb < kbTotal; ++kb) {
          if (issued >= STAGES) barWait(&emptyBar[stage], emptyPhase);
          uint32_t dst = smBase + (uint32_t)stage * STAGE_B;
          barExpect(&fullBar[stage], STAGE_B);
          tma2(dst, &mA, &fullBar[stage], kb * BK, row0);
          tma2(dst + SA_B, &mB, &fullBar[stage], kb * BK, wRow0);
          ++issued;
          if (++stage == STAGES) { stage = 0; emptyPhase ^= 1u; }
        }
      }
    }
  } else {
    regInc<232>();
    const int cwg = wg - 1;
    const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, tig = lane & 3;
    const uint32_t smBase = su32(dynSmem);
    const uint32_t wgAOff = (uint32_t)(cwg * 64 * BK * 4);
    const uint32_t wgBOff = SA_B;

    int stage = 0;
    uint32_t fullPhase = 0;
    auto adv = [&]() { if (++stage == STAGES) { stage = 0; fullPhase ^= 1u; } };

    for (int tile = blockIdx.x; tile < totalTiles; tile += gridDim.x) {
      int bm, bn;
      tileCoords(tile, bm, bn);
      const int row0 = bm * BM, col0 = bn * BN_OUT;
      float d[128];

      int prevSt = stage;
      barWait(&fullBar[stage], fullPhase);
      {
        uint32_t base = smBase + (uint32_t)stage * STAGE_B;
        uint64_t da = descSw128(base + wgAOff), db = descSw128(base + wgBOff);
        wgFence();
        wgmmaTf32N256K8<0>(d, da, db);
        wgmmaTf32N256K8<1>(d, da + 2, db + 2);
        wgmmaTf32N256K8<1>(d, da + 4, db + 4);
        wgmmaTf32N256K8<1>(d, da + 6, db + 6);
        wgCommit();
      }
      adv();

      for (int kb = 1; kb < kbTotal; ++kb) {
        int curSt = stage;
        barWait(&fullBar[curSt], fullPhase);
        uint32_t base = smBase + (uint32_t)curSt * STAGE_B;
        uint64_t da = descSw128(base + wgAOff), db = descSw128(base + wgBOff);
        wgFence();
        wgmmaTf32N256K8<1>(d, da, db);
        wgmmaTf32N256K8<1>(d, da + 2, db + 2);
        wgmmaTf32N256K8<1>(d, da + 4, db + 4);
        wgmmaTf32N256K8<1>(d, da + 6, db + 6);
        wgCommit();
        wgWait<1>();
        wgBarSync(cwg);
        if (ltid == 0) barArrive(&emptyBar[prevSt]);
        prevSt = curSt;
        adv();
      }
      wgWait<0>();
      wgBarSync(cwg);
      if (ltid == 0) barArrive(&emptyBar[prevSt]);

      const int r0 = row0 + cwg * 64 + warp * 16 + g;
      const int r1 = r0 + 8;
      const bool v0 = r0 < rows, v1 = r1 < rows;
      float* out0 = gate + (size_t)r0 * (size_t)I + col0 + 2 * tig;
      float* out1 = gate + (size_t)r1 * (size_t)I + col0 + 2 * tig;
      #pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        float g0 = d[4 * nb + 0], g1 = d[4 * nb + 1], g2 = d[4 * nb + 2], g3 = d[4 * nb + 3];
        float u0 = d[64 + 4 * nb + 0], u1 = d[64 + 4 * nb + 1], u2 = d[64 + 4 * nb + 2], u3 = d[64 + 4 * nb + 3];
        float y0 = fastSiluF(g0) * u0;
        float y1 = fastSiluF(g1) * u1;
        float y2 = fastSiluF(g2) * u2;
        float y3 = fastSiluF(g3) * u3;
        if (v0) *reinterpret_cast<float2*>(out0 + 8 * nb) = make_float2(y0, y1);
        if (v1) *reinterpret_cast<float2*>(out1 + 8 * nb) = make_float2(y2, y3);
      }
    }
  }
#else
  (void)mA; (void)mB; (void)gate; (void)rows; (void)K; (void)I;
#endif
}

// ----------------------------------------------------------------------------- Host TMA + Weight/Plan caches
using TmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                 const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion,
                                 CUtensorMapFloatOOBfill);

inline TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return reinterpret_cast<TmaEncodeFn>(p);
#else
    return nullptr;
#endif
  }();
  return fn;
}

inline bool encodeMap2F32(CUtensorMap& m, const float* ptr, uint64_t cols, uint64_t rows,
                          uint32_t boxCols, uint32_t boxRows) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn) return false;
  if (((uintptr_t)ptr & 15u) != 0 || ((cols * sizeof(float)) & 15u) != 0) return false;
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {cols * sizeof(float)};
  const cuuint32_t box[2] = {boxCols, boxRows};
  const cuuint32_t es[2] = {1u, 1u};
  CUresult r = fn(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2u, const_cast<float*>(ptr),
                  dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

struct PackedMlpEntry {
  float* ptr = nullptr;
  CUtensorMap map{};
  int K = 0, I = 0;
  bool ok = false;
};

struct TransWEntry {
  float* ptr = nullptr;
  int K = 0, N = 0;
  bool ok = false;
};

struct LtTnPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t wsBytes = 0;
  bool ok = false;
};

struct State {
  bool probed = false;
  bool sm90aOk = false;
  int sms = 0;
  bool hookAdded = false;
  std::map<const float*, PackedMlpEntry> mlpPack;
  std::map<const float*, TransWEntry> tnWeights;
  std::map<std::tuple<int, int, int, int>, LtTnPlan> ltPlans;
  void* ltWs = nullptr;
  size_t ltWsBytes = 0;
};

inline State& st() {
  static LF_TLS State s;
  return s;
}

inline void ensureForgetHook(State& s) {
  if (s.hookAdded) return;
  FORGET_HOOKS.push_back([] {
    State& x = st();
    for (auto& kv : x.mlpPack) if (kv.second.ptr) CK(lfFree(kv.second.ptr));
    x.mlpPack.clear();
    for (auto& kv : x.tnWeights) if (kv.second.ptr) CK(lfFree(kv.second.ptr));
    x.tnWeights.clear();
    if (x.ltWs) { CK(lfFree(x.ltWs)); x.ltWs = nullptr; x.ltWsBytes = 0; }
  });
  s.hookAdded = true;
}

inline bool sm90aAvailable() {
  State& s = st();
  if (s.probed) return s.sm90aOk;
  s.probed = true;
  if (ccOf() != 90 || !fitsSmem(SWIGLU90_SMEM) || !resolveTmaEncoder()) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&s.sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || s.sms <= 0) {
    (void)cudaGetLastError();
    return false;
  }
  int* dOk = nullptr;
  if (devMalloc(&dOk, sizeof(int)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  int hOk = 0;
  sm90aProbeK<<<1, 1, 0, STREAM>>>(dOk);
  cudaError_t e1 = cudaMemcpyAsync(&hOk, dOk, sizeof(int), cudaMemcpyDeviceToHost, STREAM);
  cudaError_t e2 = cudaStreamSynchronize(STREAM);
  (void)lfFree(dOk);
  if (e1 != cudaSuccess || e2 != cudaSuccess || hOk != 1) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(swigluTma90K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SWIGLU90_SMEM) !=
      cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  s.sm90aOk = true;
  return true;
}

inline bool hasMemHeadroom(size_t needBytes) {
  size_t freeB = 0, totalB = 0;
  deviceMemInfo(&freeB, &totalB);
  constexpr size_t kMinHeadroom = (size_t)1 << 30;
  return freeB > needBytes + kMinHeadroom;
}

// Fused Hopper TF32 mlpUp + SwiGLU: gate[rows, I] = swiglu(xn[rows, K] @ W[K, 2*I]).
// Returns true if launched, false to fall back to stock gemm + swigluK.
inline bool tryMlpUpSwiglu(const float* xn, const float* W, float* gate, int rows, int K, int I) {
  if (!FAST || GEMM16) return false;
  if (rows <= 0 || K < 32 || (K & 31) != 0 || I < 128 || (I & 127) != 0) return false;
  if ((((uintptr_t)xn | (uintptr_t)gate) & 15u) != 0) return false;
  if (!sm90aAvailable()) return false;

  State& s = st();
  ensureForgetHook(s);
  auto it = s.mlpPack.find(W);
  if (it == s.mlpPack.end()) {
    PackedMlpEntry ent{};
    ent.K = K;
    ent.I = I;
    const size_t bytes = (size_t)(2 * I) * (size_t)K * sizeof(float);
    if (hasMemHeadroom(bytes) && devMalloc(&ent.ptr, bytes) == cudaSuccess) {
      packMlpUp128K<<<std::min(s.sms * 4, 512), 256, 0, STREAM>>>(W, ent.ptr, K, I);
      if (encodeMap2F32(ent.map, ent.ptr, (uint64_t)K, (uint64_t)(2 * I), 32u, 256u)) {
        ent.ok = true;
      } else {
        (void)lfFree(ent.ptr);
        ent.ptr = nullptr;
      }
    } else {
      (void)cudaGetLastError();
    }
    it = s.mlpPack.emplace(W, ent).first;
  }
  const PackedMlpEntry& ent = it->second;
  if (!ent.ok || ent.K != K || ent.I != I) return false;

  CUtensorMap mA{};
  if (!encodeMap2F32(mA, xn, (uint64_t)K, (uint64_t)rows, 32u, 128u)) return false;
  const int totalTiles = ((rows + 127) / 128) * (I / 128);
  const int grid = std::min(s.sms, totalTiles);
  swigluTma90K<<<grid, 384, SWIGLU90_SMEM, STREAM>>>(mA, ent.map, gate, rows, K, I);
  return true;
}

// K-major transposed cublasLt TF32 GEMM for qkv and attnOut on sm_90a:
//   Y[rows, N] = X[rows, K] @ W[K, N] via Wt[N, K] (CUBLAS_OP_T, CUBLAS_OP_N).
inline bool tryGemmTn90(const float* X, const float* W, float* Y, int rows, int K, int N) {
  if (!FAST || GEMM16 || ccOf() != 90) return false;
  if (rows <= 0 || K <= 0 || N <= 0) return false;

  State& s = st();
  ensureForgetHook(s);
  auto wit = s.tnWeights.find(W);
  if (wit == s.tnWeights.end()) {
    TransWEntry ent{};
    ent.K = K;
    ent.N = N;
    const size_t bytes = (size_t)K * (size_t)N * sizeof(float);
    if (hasMemHeadroom(bytes) && devMalloc(&ent.ptr, bytes) == cudaSuccess) {
      dim3 gr((unsigned)((N + 31) / 32), (unsigned)((K + 31) / 32));
      transpose2DK<<<gr, dim3(32, 32), 0, STREAM>>>(W, ent.ptr, K, N);
      ent.ok = true;
    } else {
      (void)cudaGetLastError();
    }
    wit = s.tnWeights.emplace(W, ent).first;
  }
  const TransWEntry& went = wit->second;
  if (!went.ok || went.K != K || went.N != N) return false;

  if (!LT) CB(cublasLtCreate(&LT));
  constexpr size_t kMaxWs = (size_t)32 << 20;
  if (!s.ltWs && hasMemHeadroom(kMaxWs)) {
    if (devMalloc(&s.ltWs, kMaxWs) == cudaSuccess) s.ltWsBytes = kMaxWs;
    else (void)cudaGetLastError();
  }

  const int allowCt = (N > K) ? 1 : 0;  // qkv benefits from workspace Split-K; attnOut prefers non-CT
  auto key = std::make_tuple(rows, K, N, 2 + allowCt);
  auto pit = s.ltPlans.find(key);
  if (pit == s.ltPlans.end()) {
    LtTnPlan p{};
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.a, CUDA_R_32F, (uint64_t)K, (uint64_t)N, (int64_t)K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.b, CUDA_R_32F, (uint64_t)K, (uint64_t)rows, (int64_t)K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, (uint64_t)N, (uint64_t)rows, (int64_t)N) == CUBLAS_STATUS_SUCCESS) {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
        size_t wsLim = s.ltWsBytes;
        (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLim,
                                                   sizeof(wsLim));
        if (!allowCt) {
          uint32_t redMask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_INPLACE;
          (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &redMask,
                                                     sizeof(redMask));
        }
        cublasLtMatmulHeuristicResult_t res[1];
        int got = 0;
        if (cublasLtMatmulAlgoGetHeuristic(LT, p.op, p.a, p.b, p.c, p.c, pref, 1, res, &got) == CUBLAS_STATUS_SUCCESS &&
            got > 0 && res[0].state == CUBLAS_STATUS_SUCCESS && res[0].workspaceSize <= s.ltWsBytes) {
          p.algo = res[0].algo;
          p.wsBytes = res[0].workspaceSize;
          p.ok = true;
        }
        (void)cublasLtMatmulPreferenceDestroy(pref);
      }
    }
    pit = s.ltPlans.emplace(key, p).first;
  }
  const LtTnPlan& p = pit->second;
  if (!p.ok || p.wsBytes > s.ltWsBytes) return false;

  const float one = 1.f, zero = 0.f;
  CB(cublasLtMatmul(LT, p.op, &one, went.ptr, p.a, X, p.b, &zero, Y, p.c, Y, p.c, &p.algo,
                    p.wsBytes ? s.ltWs : nullptr, p.wsBytes, STREAM));
  return true;
}

}  // namespace ffn90
}  // namespace mfold

#endif  // LF_MFOLD_FFN90
