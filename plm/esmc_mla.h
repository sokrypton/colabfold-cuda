// Zero-Training Retrofit PRE-RoPE Multi-Head Latent Attention (MLA) for ESM-C (D=64, qkvg stride 4*C).
// Default OFF (#ifndef LF_ESMC_MLA / #define LF_ESMC_MLA 0) -> zero device/host delta when 0.
//
// Calibrated strictly on 80 disjoint FoldBench chains (17,030 tokens; zero overlap with val8, 5caj,
// 6mrr, cam, kras, 1brs, 1qys, 8oja_A). Compresses K_pre and V on L00..L43 (55% of all KV cache):
//   - r=256: 10.0x KV compression on L00..L43 (2.06x total KV across all 80L)
//   - r=512:  5.0x KV compression on L00..L43 (1.79x total KV across all 80L)
// Atomic single-allocation bundle slab registered in FORGET_HOOKS; non-fatal scratch(..., false);
// refuses missing bundle, --f32, and TOWER_FP8==1; zero host syncs (CUDA-graph safe!).
#pragma once

#ifndef LF_ESMC_MLA
#define LF_ESMC_MLA 0
#endif

#if LF_ESMC_MLA
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace esmc_mla {

struct LayerView {
  const float* mk = nullptr;
  const float* mv = nullptr;
  const __half* Uk = nullptr;
  const __half* Uv = nullptr;
};

struct State {
  bool enabled = false;
  bool hooked = false;
  bool loaded = false;
  std::string path;
  int dev = -1;
  int layers = 0;
  int maxLayer = -1;
  int model = 0;
  int rank = 0;
  void* slab = nullptr;
  size_t slabBytes = 0;
  std::vector<LayerView> views;
  size_t hits = 0;
  size_t rawKvElems = 0;
  size_t compKvElems = 0;
};

inline State& state() {
  static LF_TLS State s;
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] {
      if (s.slab) { CK(lfFree(s.slab)); s.slab = nullptr; s.slabBytes = 0; }
      s.views.clear();
      s.loaded = false;
      s.dev = -1;
      s.hits = 0;
      s.rawKvElems = 0;
      s.compKvElems = 0;
    });
    s.hooked = true;
  }
  return s;
}

inline void resetStats() {
  auto& s = state();
  s.hits = 0; s.rawKvElems = 0; s.compKvElems = 0;
}

inline bool load(const std::string& bundlePath, int expectLayers, int expectModel) {
  auto& s = state();
  if (bundlePath.empty()) return false;
  int curDev = 0;
  if (cudaGetDevice(&curDev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (s.loaded && s.dev == curDev && s.path == bundlePath) {
    return (s.layers == expectLayers && s.model == expectModel);
  }
  if (s.slab) { CK(lfFree(s.slab)); s.slab = nullptr; s.slabBytes = 0; }
  s.views.clear(); s.loaded = false; s.dev = curDev; s.path = bundlePath;

  FILE* f = std::fopen(bundlePath.c_str(), "rb");
  if (!f) { fprintf(stderr, "[MLA] cannot open bundle: %s\n", bundlePath.c_str()); return false; }
  int32_t hdr[6]{};
  if (std::fread(hdr, sizeof(int32_t), 6, f) != 6) {
    std::fclose(f); fprintf(stderr, "[MLA] truncated header in %s\n", bundlePath.c_str()); return false;
  }
  if (hdr[0] != 0x4D4C4131 || hdr[1] != expectLayers || hdr[3] != expectModel ||
      hdr[2] < 0 || hdr[2] >= expectLayers || hdr[4] <= 0 || hdr[4] >= expectModel || hdr[5] != 16) {
    std::fclose(f);
    fprintf(stderr, "[MLA] incompatible bundle %s (magic=0x%x L=%d maxL=%d C=%d r=%d dt=%d; expect L=%d C=%d)\n",
            bundlePath.c_str(), hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], expectLayers, expectModel);
    return false;
  }
  const int nL = hdr[2] + 1, C = hdr[3], r = hdr[4];
  const size_t muBytes = (size_t)C * sizeof(float);
  const size_t uBytes = (size_t)C * (size_t)r * sizeof(__half);
  const size_t layerBytes = 2 * muBytes + 2 * uBytes;
  const size_t totalBytes = (size_t)nL * layerBytes;
  std::vector<char> host(totalBytes);
  if (std::fread(host.data(), 1, totalBytes, f) != totalBytes) {
    std::fclose(f); fprintf(stderr, "[MLA] truncated payload in %s\n", bundlePath.c_str()); return false;
  }
  std::fclose(f);

  void* devPtr = nullptr;
  if (cudaMalloc(&devPtr, totalBytes) != cudaSuccess) {
    cudaGetLastError(); fprintf(stderr, "[MLA] OOM allocating %.1f MB slab\n", totalBytes / 1e6); return false;
  }
  if (cudaMemcpy(devPtr, host.data(), totalBytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaGetLastError(); cudaFree(devPtr); return false;
  }
  s.slab = devPtr; s.slabBytes = totalBytes;
  s.layers = hdr[1]; s.maxLayer = hdr[2]; s.model = C; s.rank = r;
  s.views.resize(nL);
  char* base = static_cast<char*>(devPtr);
  for (int l = 0; l < nL; ++l) {
    char* p = base + (size_t)l * layerBytes;
    s.views[l].mk = reinterpret_cast<const float*>(p);
    s.views[l].mv = reinterpret_cast<const float*>(p + muBytes);
    s.views[l].Uk = reinterpret_cast<const __half*>(p + 2 * muBytes);
    s.views[l].Uv = reinterpret_cast<const __half*>(p + 2 * muBytes + uBytes);
  }
  s.loaded = true;
  return true;
}

// Inverse-RoPE qkvg.K -> centered K_pre[N, C] fp16, center qkvg.V -> V[N, C] fp16.
__global__ void mlaExtractCenteredK(const __half* __restrict__ qkvg,
                                    const float2* __restrict__ cosSin,
                                    const float* __restrict__ mk,
                                    const float* __restrict__ mv,
                                    __half* __restrict__ kPreC,
                                    __half* __restrict__ vC,
                                    int N, int H)
#if LF_OWN(0)
{
  constexpr int D = 64;
  const int r = blockIdx.y, h = blockIdx.x;
  const int lane = threadIdx.x;  // 32 threads per head
  if (r >= N || h >= H || lane >= 32) return;
  const int C = H * D, qkvStride = 4 * C, hOff = h * D;
  const __half* kp = qkvg + (size_t)r * qkvStride + C + hOff;
  const __half* vp = qkvg + (size_t)r * qkvStride + 2 * C + hOff;
  const float2 cs = __ldg(cosSin + (size_t)r * 32 + lane);
  const float kl = __half2float(__ldg(kp + lane));
  const float kh = __half2float(__ldg(kp + lane + 32));
  // Inverse RoPE: matches qkNormRopeK forward rotation (kl*c - kh*s, kl*s + kh*c)
  const float pk0 = kl * cs.x + kh * cs.y;
  const float pk1 = -kl * cs.y + kh * cs.x;
  const float v0 = __half2float(__ldg(vp + lane));
  const float v1 = __half2float(__ldg(vp + lane + 32));
  kPreC[(size_t)r * C + hOff + lane] = __float2half(pk0 - __ldg(mk + hOff + lane));
  kPreC[(size_t)r * C + hOff + lane + 32] = __float2half(pk1 - __ldg(mk + hOff + lane + 32));
  vC[(size_t)r * C + hOff + lane] = __float2half(v0 - __ldg(mv + hOff + lane));
  vC[(size_t)r * C + hOff + lane + 32] = __float2half(v1 - __ldg(mv + hOff + lane + 32));
}
#else
;
#endif

// Reconstruct qkvg.K = RoPE(K_hat + mk), qkvg.V = V_hat + mv.
__global__ void mlaWriteBackK(__half* __restrict__ qkvg,
                              const float2* __restrict__ cosSin,
                              const float* __restrict__ mk,
                              const float* __restrict__ mv,
                              const __half* __restrict__ kHatC,
                              const __half* __restrict__ vHatC,
                              int N, int H)
#if LF_OWN(0)
{
  constexpr int D = 64;
  const int r = blockIdx.y, h = blockIdx.x;
  const int lane = threadIdx.x;
  if (r >= N || h >= H || lane >= 32) return;
  const int C = H * D, qkvStride = 4 * C, hOff = h * D;
  __half* kp = qkvg + (size_t)r * qkvStride + C + hOff;
  __half* vp = qkvg + (size_t)r * qkvStride + 2 * C + hOff;
  const float2 cs = __ldg(cosSin + (size_t)r * 32 + lane);
  const float kl = __half2float(__ldg(kHatC + (size_t)r * C + hOff + lane)) + __ldg(mk + hOff + lane);
  const float kh = __half2float(__ldg(kHatC + (size_t)r * C + hOff + lane + 32)) + __ldg(mk + hOff + lane + 32);
  kp[lane] = __float2half(kl * cs.x - kh * cs.y);
  kp[lane + 32] = __float2half(kl * cs.y + kh * cs.x);
  vp[lane] = __float2half(__half2float(__ldg(vHatC + (size_t)r * C + hOff + lane)) + __ldg(mv + hOff + lane));
  vp[lane + 32] = __float2half(__half2float(__ldg(vHatC + (size_t)r * C + hOff + lane + 32)) + __ldg(mv + hOff + lane + 32));
}
#else
;
#endif

inline bool applyInPlace(cublasHandle_t handle, __half* qkvg, const float2* cosSin,
                         int layer, int N, int H, bool isFp8, cudaStream_t stream) {
  auto& s = state();
  if (!s.enabled || !s.loaded || !FAST || proc().f32 || isFp8 ||
      layer < 0 || layer > s.maxLayer || !qkvg || !cosSin || N <= 0 || H * 64 != s.model) return false;
  const int C = s.model, r = s.rank;
  __half* kBuf = scratch<__half>("mla.kb", (size_t)N * C, false);
  __half* vBuf = scratch<__half>("mla.vb", (size_t)N * C, false);
  __half* cK   = scratch<__half>("mla.ck", (size_t)N * r, false);
  __half* cV   = scratch<__half>("mla.cv", (size_t)N * r, false);
  if (!kBuf || !vBuf || !cK || !cV) return false;

  const auto& lv = s.views[layer];
  const dim3 g((unsigned)H, (unsigned)N);
  mlaExtractCenteredK<<<g, 32, 0, stream>>>(qkvg, cosSin, lv.mk, lv.mv, kBuf, vBuf, N, H);

  const float one = 1.f, zero = 0.f;
  // Row-major: cK[N, r] = kBuf[N, C] @ Uk[C, r]  <=> col-major cK^T[r, N] = Uk^T[r, C] @ kBuf^T[C, N]
  CB(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, r, N, C, &one, lv.Uk, CUDA_R_16F, r, kBuf, CUDA_R_16F, C, &zero, cK, CUDA_R_16F, r, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CB(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, r, N, C, &one, lv.Uv, CUDA_R_16F, r, vBuf, CUDA_R_16F, C, &zero, cV, CUDA_R_16F, r, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  // Row-major: kBuf[N, C] = cK[N, r] @ Uk^T[r, C] <=> col-major kBuf^T[C, N] = Uk[C, r] @ cK^T[r, N]
  CB(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, C, N, r, &one, lv.Uk, CUDA_R_16F, r, cK, CUDA_R_16F, r, &zero, kBuf, CUDA_R_16F, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CB(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, C, N, r, &one, lv.Uv, CUDA_R_16F, r, cV, CUDA_R_16F, r, &zero, vBuf, CUDA_R_16F, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

  mlaWriteBackK<<<g, 32, 0, stream>>>(qkvg, cosSin, lv.mk, lv.mv, kBuf, vBuf, N, H);
  ++s.hits;
  s.rawKvElems += (size_t)2 * N * C;
  s.compKvElems += (size_t)2 * N * r;
  return true;
}

}  // namespace esmc_mla
#endif
