// Opt-in BF16 batched engine for cf-mfold Qwen3 pairwise contact readout.
//
// Keeps mfold/src/qwen3.cuh untouched (preserving mfold/test_qk_launch.py).
// Design:
//   1. Low-spike startup: block linears are registered in M.hostOnly before M.load(weights),
//      then streamed layer-by-layer through 3x 8 MiB pinned host/device ring buffers (pread or
//      memcpy) and converted on GPU into one compact BF16 arena (~2.92 GB).
//   2. Fused BF16 elementwise kernels: embedBf16K, rmsNormBf16K, addRmsNormBf16K,
//      addRmsNormToF32K, qkNormRopeStashBf16K, swigluBf16K.
//   3. Batched B-realisation execution reads each BF16 weight matrix once per B realisations;
//      batch size B is selected deterministically from total memory budget (deviceMemInfo total).
//   4. CTA-uniform flashGqa4TreeBf16K packs 4 query rows x 4 GQA heads = M16 BF16 Tensor-Core
//      tiles on sm_80+. Handles P % 16 != 0 without barrier divergence and handles own = -1 on
//      row P - 1 explicitly.
//   5. FP32 finalNorm -> lmHead -> gatherLogSoftmaxK readout (shared cuBLAS handle allows TF32 on lmHead, matching baseline) avoids BF16 tie quantization.
#pragma once

// 0: original engine. 1: explicit BF16 build. 2: automatic on a
// qualifying sm_90a image with --approx=2, before loading weights.
#ifndef LF_MFOLD_FAST
#define LF_MFOLD_FAST 0
#endif

#ifndef LF_MFOLD_FAST_90
#define LF_MFOLD_FAST_90 (LF_MFOLD_FAST == 2)
#endif
#if LF_MFOLD_FAST_90 != 0 && LF_MFOLD_FAST_90 != 1
#error "LF_MFOLD_FAST_90 must be 0 or 1"
#endif

#ifndef LF_MFOLD_BATCH_MAX
#define LF_MFOLD_BATCH_MAX 8
#endif

#if LF_MFOLD_FAST
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "qwen3.cuh"

namespace mfold_fast {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

}  // namespace mfold_fast

#if LF_MFOLD_FAST_90
#include "qwen3_fast90.cuh"
#endif

namespace mfold_fast {

// ----------------------------------------------------------------------------- M.hostOnly pre-load
inline bool isBlockLinearKey(const std::string& name) {
  static const char* kPref = "f/mfold/blocks/";
  if (name.rfind(kPref, 0) != 0) return false;
  size_t slash = name.find('/', strlen(kPref));
  if (slash == std::string::npos) return false;
  std::string leaf = name.substr(slash + 1);
  return leaf == "qkv" || leaf == "attnOut" || leaf == "mlpUp" || leaf == "mlpDown";
}

// Register block linears in M.hostOnly before M.load(weights) so the FP32 copies are never
// uploaded to the GPU alongside the compact BF16 arena.
inline int registerHostOnly(const std::string& weightsDir) {
  std::ifstream idx(weightsDir + "/model.idx");
  if (!idx) return 0;
  int added = 0;
  std::string line;
  while (std::getline(idx, line)) {
    if (line.empty() || line[0] != 't') continue;
    std::istringstream in(line);
    char kind = 0;
    std::string name;
    if ((in >> kind >> name) && kind == 't' && isBlockLinearKey(name)) {
      M.hostOnly.insert(name);
      ++added;
    }
  }
  return added;
}

// ----------------------------------------------------------------------------- compact BF16 weight arena
struct LayerW {
  const bf16* qkv;      // [C, qkvCols]
  const bf16* attnOut;  // [heads * D, C]
  const bf16* mlpUp;    // [C, 2 * inter]
  const bf16* mlpDown;  // [inter, C]
  const float* attnNorm;
  const float* qNorm;
  const float* kNorm;
  const float* ffnNorm;
};

struct State {
  bool ready = false;
  void* arena = nullptr;
  size_t arenaBytes = 0;
  std::vector<LayerW> layers;
  cublasLtHandle_t lt = nullptr;
  void* ws = nullptr;
  size_t wsBytes = (size_t)32 << 20;
};

inline State& st() {
  static State s;
  return s;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline size_t entryElems(const std::string& key) {
  auto it = M.index.find(key);
  if (it == M.index.end()) {
    fprintf(stderr, "mfold_fast: missing weight %s\n", key.c_str());
    lfExit(1);
  }
  return it->second.length;
}

__global__ void f32ToBf16K(const float* __restrict__ src, bf16* __restrict__ dst, size_t n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) dst[t] = __float2bfloat16_rn(src[t]);
#else
  (void)src; (void)dst; (void)n;
#endif
}

// Stream FP32 weights into the compact BF16 arena using 3x 8 MiB pinned host/device buffers and
// parallel pread/memcpy workers (modeled on common.cuh:copyUp). Avoids pageable mmap H2D stalls
// and cuts transient staging VRAM from ~134 MiB down to 24 MiB.
inline void prepareWeights(const mfold::Config& c) {
  State& s = st();
  if (s.ready) return;
  if (ccOf() < 80 || !bf16Kernels()) return;
  const int L = c.layers;
  s.layers.resize(L);

  std::vector<std::tuple<size_t, std::string, size_t>> slots;  // (offset, key, elems)
  size_t totalBytes = 0;
  auto add = [&](int l, const char* leaf) -> size_t {
    std::string k = "f/mfold/blocks/" + std::to_string(l) + "/" + leaf;
    size_t n = entryElems(k);
    size_t off = totalBytes;
    totalBytes += align256(n * sizeof(bf16));
    slots.emplace_back(off, std::move(k), n);
    return off;
  };
  for (int l = 0; l < L; ++l) {
    (void)add(l, "qkv");
    (void)add(l, "attnOut");
    (void)add(l, "mlpUp");
    (void)add(l, "mlpDown");
  }

  CK(devMalloc(&s.arena, totalBytes));
  s.arenaBytes = totalBytes;
  if (!s.lt) CB(cublasLtCreate(&s.lt));
  if (!s.ws) CK(devMalloc(&s.ws, s.wsBytes));

  constexpr int NB = 3;
  constexpr int THREADS = 3;
  constexpr size_t CH_ELEMS = (size_t)2u << 20;  // 2M floats = 8 MiB per slot
  constexpr size_t CH_BYTES = CH_ELEMS * sizeof(float);

  struct StageGuard {
    float* h[NB] = {};
    float* d[NB] = {};
    cudaEvent_t ev[NB] = {};
    bool active = false;
    ~StageGuard() {
      if (active) (void)cudaStreamSynchronize(STREAM);
      for (int b = 0; b < NB; ++b) {
        if (ev[b]) (void)cudaEventDestroy(ev[b]);
        if (h[b]) (void)cudaFreeHost(h[b]);
        if (d[b]) (void)lfFree(d[b]);
      }
    }
  } sg;

  for (int b = 0; b < NB; ++b) {
    CK(cudaHostAlloc(&sg.h[b], CH_BYTES, cudaHostAllocDefault));
    CK(devMalloc(&sg.d[b], CH_BYTES));
    CK(cudaEventCreateWithFlags(&sg.ev[b], cudaEventDisableTiming));
  }
  sg.active = true;

  size_t chunkIdx = 0;
  size_t idx = 0;
  for (int l = 0; l < L; ++l) {
    const bf16* ptrs[4];
    for (int j = 0; j < 4; ++j, ++idx) {
      const auto& [off, key, n] = slots[idx];
      const Entry& e = M.at(key);
      const Segment& seg = M.segs[e.seg];
      const bool usePread = !seg.bundle && !seg.data;
      const char* memSrc = nullptr;
      if (!usePread) {
        memSrc = reinterpret_cast<const char*>(seg.bundle ? M.f(key) : (seg.data + e.offset));
      }
      const int fd = seg.fd;
      const size_t baseByteOff = e.offset * sizeof(float);
      bf16* dst = reinterpret_cast<bf16*>(static_cast<char*>(s.arena) + off);

      for (size_t elemOff = 0; elemOff < n; elemOff += CH_ELEMS, ++chunkIdx) {
        const int b = (int)(chunkIdx % NB);
        if (chunkIdx >= (size_t)NB) CK(cudaEventSynchronize(sg.ev[b]));
        const size_t chunkElems = std::min(CH_ELEMS, n - elemOff);
        const size_t chunkBytes = chunkElems * sizeof(float);
        const size_t per = (chunkBytes + THREADS - 1) / THREADS;
        char* hBase = reinterpret_cast<char*>(sg.h[b]);
        std::atomic<bool> readOk{true};
        auto fillPart = [usePread, memSrc, fd, baseByteOff, elemOff, hBase, per, chunkBytes, &readOk](int t) noexcept {
          const size_t lo = (size_t)t * per;
          if (lo >= chunkBytes) return;
          const size_t len = std::min(per, chunkBytes - lo);
          if (!usePread) {
            memcpy(hBase + lo, memSrc + elemOff * sizeof(float) + lo, len);
            return;
          }
          const off_t fileBase = (off_t)(baseByteOff + elemOff * sizeof(float) + lo);
          for (size_t got = 0; got < len;) {
            ssize_t r = pread(fd, hBase + lo + got, len - got, fileBase + (off_t)got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { readOk.store(false, std::memory_order_relaxed); return; }
            got += (size_t)r;
          }
        };
        std::thread workers[THREADS - 1];
        int next = 1;
        for (; next < THREADS && (size_t)next * per < chunkBytes; ++next) {
          try { workers[next - 1] = std::thread(fillPart, next); }
          catch (...) { break; }
        }
        fillPart(0);
        for (; next < THREADS; ++next) fillPart(next);
        for (auto& th : workers) if (th.joinable()) th.join();
        if (!readOk.load(std::memory_order_relaxed)) {
          fprintf(stderr, "mfold_fast: failed reading weight %s\n", key.c_str());
          lfExit(1);
        }
        CK(cudaMemcpyAsync(sg.d[b], sg.h[b], chunkBytes, cudaMemcpyHostToDevice, STREAM));
        f32ToBf16K<<<blocks(chunkElems), 256, 0, STREAM>>>(sg.d[b], dst + elemOff, chunkElems);
        CK(cudaEventRecord(sg.ev[b], STREAM));
      }
      ptrs[j] = dst;
    }
    s.layers[l].qkv = ptrs[0];
    s.layers[l].attnOut = ptrs[1];
    s.layers[l].mlpUp = ptrs[2];
    s.layers[l].mlpDown = ptrs[3];
    s.layers[l].attnNorm = mfold::blockW(l, "attnNorm");
    s.layers[l].qNorm = mfold::blockW(l, "qNorm");
    s.layers[l].kNorm = mfold::blockW(l, "kNorm");
    s.layers[l].ffnNorm = mfold::blockW(l, "ffnNorm");
  }
  CK(cudaStreamSynchronize(STREAM));
  sg.active = false;
  s.ready = true;
}

// ----------------------------------------------------------------------------- cuBLASLt BF16 GEMM
struct LtBf16Plan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algo;
};

// Row-major: Y[rows, out] = X[rows, in] * W[in, out]
inline void gemmBf16(const bf16* X, const bf16* W, bf16* Y, size_t rows, int in, int out) {
  State& s = st();
  static std::map<std::tuple<size_t, int, int>, LtBf16Plan> plans;
  auto key = std::make_tuple(rows, in, out);
  auto it = plans.find(key);
  if (it == plans.end()) {
    LtBf16Plan p{};
    CB(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CB(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, out, in, out));
    CB(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, in, (uint64_t)rows, in));
    CB(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, out, (uint64_t)rows, out));
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = s.wsBytes;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    uint32_t noRed = CUBLASLT_REDUCTION_SCHEME_NONE;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &noRed, sizeof(noRed)));
    cublasLtMatmulHeuristicResult_t res[1];
    int got = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(s.lt, p.op, p.a, p.b, p.c, p.c, pref, 1, res, &got);
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (hs != CUBLAS_STATUS_SUCCESS || got == 0) {
      cublasLtMatrixLayoutDestroy(p.c);
      cublasLtMatrixLayoutDestroy(p.b);
      cublasLtMatrixLayoutDestroy(p.a);
      cublasLtMatmulDescDestroy(p.op);
      fprintf(stderr, "mfold_fast: cuBLASLt BF16 heuristic failed (%d, got=%d) for %zu x %d x %d\n",
              (int)hs, got, rows, in, out);
      lfExit(1);
    }
    p.algo = res[0].algo;
    it = plans.emplace(key, p).first;
  }
  const float one = 1.f, zero = 0.f;
  LtBf16Plan& p = it->second;
  CB(cublasLtMatmul(s.lt, p.op, &one, W, p.a, X, p.b, &zero, Y, p.c, Y, p.c, &p.algo, s.ws, s.wsBytes, STREAM));
}

// ----------------------------------------------------------------------------- fused BF16 elementwise kernels
__global__ void embedBf16K(const int* __restrict__ ids, const float* __restrict__ table, bf16* __restrict__ x,
                           int rows, int C) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t tot = (size_t)rows * C;
  if (t >= tot) return;
  int r = (int)(t / C), c = (int)(t - (size_t)r * C);
  x[t] = __float2bfloat16_rn(table[(size_t)ids[r] * C + c]);
#else
  (void)ids; (void)table; (void)x; (void)rows; (void)C;
#endif
}

__global__ void rmsNormBf16K(const bf16* __restrict__ x, bf16* __restrict__ y, const float* __restrict__ scale,
                             int rows, int C, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)rows;
  int r = blockIdx.x;
  const bf16* xr = x + (size_t)r * C;
  bf16* yr = y + (size_t)r * C;
  float sum = 0.f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float v = __bfloat162float(xr[c]);
    sum = fmaf(v, v, sum);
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
  float inv = red[0];
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * scale[c]);
#else
  (void)x; (void)y; (void)scale; (void)rows; (void)C; (void)eps;
#endif
}

// Residual add (x += d) fused with RMSNorm into y.
__global__ void addRmsNormBf16K(bf16* __restrict__ x, const bf16* __restrict__ d, bf16* __restrict__ y,
                                const float* __restrict__ scale, int rows, int C, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)rows;
  int r = blockIdx.x;
  bf16* xr = x + (size_t)r * C;
  const bf16* dr = d + (size_t)r * C;
  bf16* yr = y + (size_t)r * C;
  float sum = 0.f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float v = __bfloat162float(xr[c]) + __bfloat162float(dr[c]);
    bf16 b = __float2bfloat16_rn(v);
    xr[c] = b;
    float bf = __bfloat162float(b);
    sum = fmaf(bf, bf, sum);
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
  float inv = red[0];
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * scale[c]);
#else
  (void)x; (void)d; (void)y; (void)scale; (void)rows; (void)C; (void)eps;
#endif
}

// Final residual add + RMSNorm writing FP32 for FP32-output lmHead GEMM (TF32 permitted on shared handle, matching baseline).
__global__ void addRmsNormToF32K(bf16* __restrict__ x, const bf16* __restrict__ d, float* __restrict__ y,
                                 const float* __restrict__ scale, int rows, int C, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)rows;
  int r = blockIdx.x;
  bf16* xr = x + (size_t)r * C;
  const bf16* dr = d + (size_t)r * C;
  float* yr = y + (size_t)r * C;
  float sum = 0.f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float v = __bfloat162float(xr[c]) + __bfloat162float(dr[c]);
    bf16 b = __float2bfloat16_rn(v);
    xr[c] = b;
    float bf = __bfloat162float(b);
    sum = fmaf(bf, bf, sum);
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
  float inv = red[0];
  for (int c = threadIdx.x; c < C; c += blockDim.x)
    yr[c] = __bfloat162float(xr[c]) * inv * scale[c];
#else
  (void)x; (void)d; (void)y; (void)scale; (void)rows; (void)C; (void)eps;
#endif
}

// BF16 SwiGLU vectorized 4x (FP32 silu(gate) * up, BF16 output).
__global__ void swigluBf16K(const bf16* __restrict__ h, bf16* __restrict__ g, size_t rows, int F) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if ((F & 3) == 0 && (((uintptr_t)h | (uintptr_t)g) & 7) == 0) {
    int f4 = F >> 2;
    size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = rows * (size_t)f4;
    if (t4 >= n4) return;
    size_t r = t4 / (size_t)f4;
    int c4 = (int)(t4 - r * (size_t)f4);
    const uint2* row = reinterpret_cast<const uint2*>(h + r * (size_t)(2 * F));
    uint2 uA = row[c4];
    uint2 uB = row[c4 + f4];
    const bf162* a2 = reinterpret_cast<const bf162*>(&uA);
    const bf162* b2 = reinterpret_cast<const bf162*>(&uB);
    uint2 out;
    bf162* o2 = reinterpret_cast<bf162*>(&out);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      float2 fa = __bfloat1622float2(a2[i]);
      float2 fb = __bfloat1622float2(b2[i]);
      o2[i] = __floats2bfloat162_rn((fa.x / (1.f + __expf(-fa.x))) * fb.x,
                                    (fa.y / (1.f + __expf(-fa.y))) * fb.y);
    }
    reinterpret_cast<uint2*>(g)[t4] = out;
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n = rows * (size_t)F;
  if (t >= n) return;
  size_t r = t / (size_t)F;
  int c = (int)(t - r * (size_t)F);
  const bf16* row = h + r * (size_t)(2 * F);
  float a = __bfloat162float(row[c]);
  float b = __bfloat162float(row[c + F]);
  g[t] = __float2bfloat16_rn((a / (1.f + __expf(-a))) * b);
#else
  (void)h; (void)g; (void)rows; (void)F;
#endif
}

// Fused per-head Q/K RMSNorm + RoPE + KV cache stash (BF16).
// Supports batched B realisations (rowsTotal = B * cacheRows); copies V without norm/rope.
__global__ void qkNormRopeStashBf16K(bf16* __restrict__ qkv, bf16* __restrict__ K, bf16* __restrict__ V,
                                     const float* __restrict__ qScale, const float* __restrict__ kScale,
                                     const float2* __restrict__ cosSin, int rowsTotal, int cacheRows,
                                     int heads, int kvHeads, int D, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  (void)rowsTotal;
  int r = blockIdx.x, h = blockIdx.y;
  int stride = (heads + 2 * kvHeads) * D;
  int kStride = kvHeads * D;
  int posRow = r % cacheRows;
  if (h >= heads + kvHeads) {
    int vh = h - (heads + kvHeads);
    const bf16* src = qkv + (size_t)r * stride + (size_t)h * D;
    bf16* dst = V + (size_t)r * kStride + (size_t)vh * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
    return;
  }
  bool isQ = h < heads;
  const float* scale = isQ ? qScale : kScale;
  bf16* p = qkv + (size_t)r * stride + (size_t)h * D;
  extern __shared__ float s[];
  float v = threadIdx.x < D ? __bfloat162float(p[threadIdx.x]) : 0.f;
  float sum = v * v;
  for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
  __shared__ float red[32];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (!threadIdx.x) {
    float tot = 0.f;
    const int nwarps = (blockDim.x + 31) / 32;
    for (int w = 0; w < nwarps; ++w) tot += red[w];
    red[0] = rsqrtf(tot / (float)D + eps);
  }
  __syncthreads();
  if (threadIdx.x < D) s[threadIdx.x] = v * red[0] * scale[threadIdx.x];
  __syncthreads();
  if (threadIdx.x >= D) return;
  int half = D / 2, i = threadIdx.x < half ? threadIdx.x : threadIdx.x - half;
  float2 cs = cosSin[(size_t)posRow * half + i];
  float outv = threadIdx.x < half ? (s[threadIdx.x] * cs.x - s[threadIdx.x + half] * cs.y)
                                  : (s[threadIdx.x] * cs.x + s[threadIdx.x - half] * cs.y);
  if (isQ) {
    p[threadIdx.x] = __float2bfloat16_rn(outv);
  } else {
    int kh = h - heads;
    K[(size_t)r * kStride + (size_t)kh * D + threadIdx.x] = __float2bfloat16_rn(outv);
  }
#else
  (void)qkv; (void)K; (void)V; (void)qScale; (void)kScale; (void)cosSin;
  (void)rowsTotal; (void)cacheRows; (void)heads; (void)kvHeads; (void)D; (void)eps;
#endif
}

// ----------------------------------------------------------------------------- CTA-uniform 4x4=M16 BF16 TC GQA attention
__device__ __forceinline__ void mma16816_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// Packs 4 query rows x 4 GQA heads = 16 query rows into one mma.m16n8k16 tile (D=64, GROUP=4).
// Uses 4 warps/CTA (16 sequence rows/CTA sharing BK=32 K/V tiles in SMEM), CTA-uniform k0 < maxLim
// to avoid barrier divergence when P % 16 != 0, and handles each candidate row's private `own` key
// after the prefix loop (row P - 1 has own = -1).
__global__ void __launch_bounds__(128, 5)
flashGqa4TreeBf16K(const bf16* __restrict__ qkv, const bf16* __restrict__ K, const bf16* __restrict__ V,
                   bf16* __restrict__ out, int qRowOff, int qRows, int cacheRows, int P,
                   int heads, int kvHeads, int qStride, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 64, GROUP = 4, WARPS = 4, BK = 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kh = blockIdx.y, b = blockIdx.z;
  const int kStride = kvHeads * D;
  const int baseRowQ = blockIdx.x * (WARPS * 4);
  const int warpRowQ = baseRowQ + warp * 4;
  const int ctaRowsEnd = min(qRows, baseRowQ + WARPS * 4);
  const int maxAbs = qRowOff + max(0, ctaRowsEnd - 1);
  const int maxLim = min(P, maxAbs + 1);

  const bf16* Kb = K + (size_t)b * cacheRows * kStride + (size_t)kh * D;
  const bf16* Vb = V + (size_t)b * cacheRows * kStride + (size_t)kh * D;
  const bf16* Qb = qkv + (size_t)b * cacheRows * qStride + (size_t)qRowOff * qStride + (size_t)kh * GROUP * D;
  bf16* Ob = out + (size_t)b * qRows * heads * D + (size_t)kh * GROUP * D;

  __shared__ __align__(16) bf16 sQ[WARPS][16][D];
  __shared__ __align__(16) bf16 sK[BK][D];
  __shared__ __align__(16) bf16 sV[BK][D];
  __shared__ __align__(16) bf16 sP[WARPS][16][BK];

  int myLim[2];
  int myOwn[2];
  const int g0 = lane >> 2;
  const int tig = lane & 3;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int m = g0 + i * 8;
    int rl = warpRowQ + (m >> 2);
    int rAbs = qRowOff + rl;
    myLim[i] = rl < qRows ? (rAbs < P ? rAbs + 1 : P) : 0;
    myOwn[i] = (rl < qRows && rAbs >= P) ? rAbs : -1;
  }
  for (int idx = lane; idx < 16 * (D / 8); idx += 32) {
    int m = idx / (D / 8);
    int d8 = (idx % (D / 8)) * 8;
    int sr = m >> 2, g = m & 3;
    int rl = warpRowQ + sr;
    uint4 z = make_uint4(0, 0, 0, 0);
    if (rl < qRows) z = *reinterpret_cast<const uint4*>(Qb + (size_t)rl * qStride + g * D + d8);
    *reinterpret_cast<uint4*>(&sQ[warp][m][d8]) = z;
  }

  float mRun[2] = {-INFINITY, -INFINITY};
  float lRun[2] = {0.f, 0.f};
  float acc[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

  // CTA-uniform prefix tile loop over [0, maxLim).
  for (int k0 = 0; k0 < maxLim; k0 += BK) {
    int kn = min(BK, maxLim - k0);
    for (int idx = tid; idx < BK * (D / 8); idx += 128) {
      int kr = idx / (D / 8);
      int d8 = (idx % (D / 8)) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (kr < kn) {
        size_t off = (size_t)(k0 + kr) * kStride + d8;
        kv = *reinterpret_cast<const uint4*>(Kb + off);
        vv = *reinterpret_cast<const uint4*>(Vb + off);
      }
      *reinterpret_cast<uint4*>(&sK[kr][d8]) = kv;
      *reinterpret_cast<uint4*>(&sV[kr][d8]) = vv;
    }
    __syncthreads();

    // S[16][32] = Q[16][64] * K[32][64]^T using mma.m16n8k16 bf16->f32
    float sTile[4][4] = {};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      {
        const int r0 = g0, r1 = g0 + 8, c0 = ks * 16 + tig * 2, c1 = c0 + 8;
        a[0] = *reinterpret_cast<const uint32_t*>(&sQ[warp][r0][c0]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sQ[warp][r1][c0]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sQ[warp][r0][c1]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sQ[warp][r1][c1]);
      }
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int nCol = nt * 8 + g0;
        int kOff = ks * 16 + tig * 2;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[nCol][kOff]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[nCol][kOff + 8]);
        mma16816_bf16(sTile[nt], a, b0, b1);
      }
    }
    // Online softmax per row (2 rows per thread across 4 threads/row via __shfl_xor_sync).
    float rowMax[2] = {-INFINITY, -INFINITY};
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int cA = k0 + nt * 8 + tig * 2;
      int cB = cA + 1;
      float v00 = cA < myLim[0] ? sTile[nt][0] * scale : -INFINITY;
      float v01 = cB < myLim[0] ? sTile[nt][1] * scale : -INFINITY;
      float v10 = cA < myLim[1] ? sTile[nt][2] * scale : -INFINITY;
      float v11 = cB < myLim[1] ? sTile[nt][3] * scale : -INFINITY;
      sTile[nt][0] = v00; sTile[nt][1] = v01; sTile[nt][2] = v10; sTile[nt][3] = v11;
      rowMax[0] = fmaxf(rowMax[0], fmaxf(v00, v01));
      rowMax[1] = fmaxf(rowMax[1], fmaxf(v10, v11));
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      rowMax[i] = fmaxf(rowMax[i], __shfl_xor_sync(0xffffffffu, rowMax[i], 1));
      rowMax[i] = fmaxf(rowMax[i], __shfl_xor_sync(0xffffffffu, rowMax[i], 2));
      float mNew = fmaxf(mRun[i], rowMax[i]);
      float corr = (mRun[i] == -INFINITY) ? 0.f : __expf(mRun[i] - mNew);
      if (mNew == -INFINITY) corr = 1.f;
      lRun[i] *= corr;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) { acc[nt][2 * i + 0] *= corr; acc[nt][2 * i + 1] *= corr; }
      float sumE = 0.f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float e0 = (sTile[nt][2 * i + 0] == -INFINITY) ? 0.f : __expf(sTile[nt][2 * i + 0] - mNew);
        float e1 = (sTile[nt][2 * i + 1] == -INFINITY) ? 0.f : __expf(sTile[nt][2 * i + 1] - mNew);
        sumE += e0 + e1;
        sP[warp][g0 + i * 8][nt * 8 + tig * 2] = __float2bfloat16_rn(e0);
        sP[warp][g0 + i * 8][nt * 8 + tig * 2 + 1] = __float2bfloat16_rn(e1);
      }
      sumE += __shfl_xor_sync(0xffffffffu, sumE, 1);
      sumE += __shfl_xor_sync(0xffffffffu, sumE, 2);
      lRun[i] += sumE;
      mRun[i] = mNew;
    }
    __syncwarp();
    // O[16][64] += P[16][32] * V[32][64] using mma.m16n8k16 bf16->f32
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      {
        const int r0 = g0, r1 = g0 + 8, c0 = ks * 16 + tig * 2, c1 = c0 + 8;
        a[0] = *reinterpret_cast<const uint32_t*>(&sP[warp][r0][c0]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sP[warp][r1][c0]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sP[warp][r0][c1]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sP[warp][r1][c1]);
      }
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        int d0 = nt * 8 + g0;
        int kOff = ks * 16 + tig * 2;
        uint32_t b0 = (uint32_t)__bfloat16_as_ushort(sV[kOff][d0]) | ((uint32_t)__bfloat16_as_ushort(sV[kOff + 1][d0]) << 16);
        uint32_t b1 = (uint32_t)__bfloat16_as_ushort(sV[kOff + 8][d0]) | ((uint32_t)__bfloat16_as_ushort(sV[kOff + 9][d0]) << 16);
        mma16816_bf16(acc[nt], a, b0, b1);
      }
    }
    __syncthreads();
  }

  // Private `own` key step (row P - 1 has own = -1).
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int ow = myOwn[i];
    if (ow >= 0) {
      int m = g0 + i * 8;
      float dot = 0.f;
      const bf16* ko = Kb + (size_t)ow * kStride;
      for (int d = tig * 2; d < D; d += 8) {
        dot = fmaf(__bfloat162float(sQ[warp][m][d]), __bfloat162float(ko[d]), dot);
        dot = fmaf(__bfloat162float(sQ[warp][m][d + 1]), __bfloat162float(ko[d + 1]), dot);
      }
      const unsigned mask = 0x0000000fu << ((lane >> 2) * 4);
      dot += __shfl_xor_sync(mask, dot, 1);
      dot += __shfl_xor_sync(mask, dot, 2);
      float sc = dot * scale;
      float mNew = fmaxf(mRun[i], sc);
      float corr = (mRun[i] == -INFINITY) ? 0.f : __expf(mRun[i] - mNew);
      if (mNew == -INFINITY) corr = 1.f;
      float ew = (sc == -INFINITY) ? 0.f : __expf(sc - mNew);
      lRun[i] = lRun[i] * corr + ew;
      mRun[i] = mNew;
      const bf16* vo = Vb + (size_t)ow * kStride;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        int d0 = nt * 8 + tig * 2;
        acc[nt][2 * i + 0] = fmaf(acc[nt][2 * i + 0], corr, ew * __bfloat162float(vo[d0]));
        acc[nt][2 * i + 1] = fmaf(acc[nt][2 * i + 1], corr, ew * __bfloat162float(vo[d0 + 1]));
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int m = g0 + i * 8;
    int sr = m >> 2, g = m & 3;
    int rl = warpRowQ + sr;
    if (rl < qRows) {
      float inv = lRun[i] == 0.f ? 0.f : (1.f / lRun[i]);
      bf16* dst = Ob + (size_t)rl * heads * D + g * D;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        int d0 = nt * 8 + tig * 2;
        dst[d0] = __float2bfloat16_rn(acc[nt][2 * i + 0] * inv);
        dst[d0 + 1] = __float2bfloat16_rn(acc[nt][2 * i + 1] * inv);
      }
    }
  }
#else
  (void)qkv; (void)K; (void)V; (void)out; (void)qRowOff; (void)qRows;
  (void)cacheRows; (void)P; (void)heads; (void)kvHeads; (void)qStride; (void)scale;
#endif
}

// ----------------------------------------------------------------------------- batched joint forward
// Runs B independent realisations (each cacheRows = P + L tokens) through all layers.
// The final layer drops prefix rows [0, P - 2] per batch element and returns FP32 logits
// [B][L + 1][vocab] (lmHead uses the shared cuBLAS handle with TF32 permitted, matching baseline) for FP32 gatherLogSoftmaxK.
inline void forwardBatch(const mfold::Config& c, const int* ids, int B, int P, int L, float* logitsOut) {
  State& s = st();
  const int C = c.hidden, D = c.headDim, qkvCols = (c.heads + 2 * c.kvHeads) * D;
  const int cacheRows = P + L;
  const size_t rowsTot = (size_t)B * cacheRows;

  bf16* x = scratch<bf16>("mf.x", rowsTot * C);
  bf16* xn = scratch<bf16>("mf.xn", rowsTot * C);
  bf16* qkv = scratch<bf16>("mf.qkv", rowsTot * qkvCols);
  bf16* K = scratch<bf16>("mf.K", rowsTot * c.kvHeads * D);
  bf16* V = scratch<bf16>("mf.V", rowsTot * c.kvHeads * D);
  bf16* ctx = scratch<bf16>("mf.ctx", rowsTot * c.heads * D);
  bf16* mlp = scratch<bf16>("mf.mlp", rowsTot * 2 * c.inter);
  bf16* gate = scratch<bf16>("mf.gate", rowsTot * c.inter);
  bf16* proj = scratch<bf16>("mf.proj", rowsTot * C);
  float* xFinal = scratch<float>("mf.xf", (size_t)B * (L + 1) * C);

  embedBf16K<<<blocks(rowsTot * C), 256, 0, STREAM>>>(ids, mfold::Wt(c, "embed"), x, (int)rowsTot, C);

  const int half = D / 2;
  static float* invCached = nullptr;
  static int invHalf = 0;
  if (!invCached || invHalf != half) {
    if (invCached) CK(lfFree(invCached));
    CK(devMalloc(&invCached, half * sizeof(float)));
    std::vector<float> h = mfold::invFreq(c);
    CK(cudaMemcpyAsync(invCached, h.data(), half * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    invHalf = half;
  }
  float* inv = invCached;
  float2* cosSin = scratch<float2>("mf.cosSin", (size_t)cacheRows * half);
  mfold::ropeTableK<<<blocks((size_t)P * half), 256, 0, STREAM>>>(inv, cosSin, P, half, 0, 1);
  mfold::ropeTableK<<<blocks((size_t)L * half), 256, 0, STREAM>>>(inv, cosSin + (size_t)P * half, L, half, P, 0);

  const float scale = 1.f / sqrtf((float)D);
  const unsigned qkThreads = D <= 64 ? 64u : 32u * blocks(D, 32);

  const int nLayers = c.layers;
  for (int l = 0; l < nLayers; ++l) {
    const LayerW& lw = s.layers[l];
    if (l == 0) {
      rmsNormBf16K<<<(unsigned)rowsTot, 256, 0, STREAM>>>(x, xn, lw.attnNorm, (int)rowsTot, C, c.rmsEps);
    } else {
      addRmsNormBf16K<<<(unsigned)rowsTot, 256, 0, STREAM>>>(x, proj, xn, lw.attnNorm, (int)rowsTot, C, c.rmsEps);
    }
    gemmBf16(xn, lw.qkv, qkv, rowsTot, C, qkvCols);
#if LF_MFOLD_FAST_90
    if (!fast90::tryQkNormRopeStash(qkv, K, V, lw.qNorm, lw.kNorm, cosSin, (int)rowsTot, cacheRows,
                                     c.heads, c.kvHeads, D, c.rmsEps)) {
#endif
    dim3 g((unsigned)rowsTot, c.heads + 2 * c.kvHeads);
    qkNormRopeStashBf16K<<<g, qkThreads, D * sizeof(float), STREAM>>>(
        qkv, K, V, lw.qNorm, lw.kNorm, cosSin, (int)rowsTot, cacheRows, c.heads, c.kvHeads, D, c.rmsEps);
#if LF_MFOLD_FAST_90
    }
#endif

    const bool last = (l + 1 == nLayers);
    const int qRowOff = last ? (P - 1) : 0;
    const int qRows = last ? (L + 1) : cacheRows;
    const size_t qTot = (size_t)B * qRows;

#if LF_MFOLD_FAST_90
    if (!fast90::tryAttn(qkv, K, V, ctx, qRowOff, qRows, cacheRows, P, B, c.heads, c.kvHeads, D, qkvCols, scale)) {
#endif
    dim3 ga(blocks(qRows, 16), c.kvHeads, B);
    flashGqa4TreeBf16K<<<ga, 128, 0, STREAM>>>(
        qkv, K, V, ctx, qRowOff, qRows, cacheRows, P, c.heads, c.kvHeads, qkvCols, scale);
#if LF_MFOLD_FAST_90
    }
#endif

    if (last && B > 1) {
      bf16* xTail = scratch<bf16>("mf.xtail", qTot * C);
      for (int bi = 0; bi < B; ++bi) {
        CK(cudaMemcpyAsync(xTail + (size_t)bi * qRows * C,
                           x + ((size_t)bi * cacheRows + qRowOff) * C,
                           (size_t)qRows * C * sizeof(bf16), cudaMemcpyDeviceToDevice, STREAM));
      }
      x = xTail;
    } else if (last) {
      x += (size_t)qRowOff * C;
    }

    gemmBf16(ctx, lw.attnOut, proj, qTot, c.heads * D, C);
    addRmsNormBf16K<<<(unsigned)qTot, 256, 0, STREAM>>>(x, proj, xn, lw.ffnNorm, (int)qTot, C, c.rmsEps);
    gemmBf16(xn, lw.mlpUp, mlp, qTot, C, 2 * c.inter);
    const bool vecSwiglu = ((c.inter & 3) == 0) && ((((uintptr_t)mlp | (uintptr_t)gate) & 7) == 0);
    swigluBf16K<<<(vecSwiglu ? blocks(qTot * (c.inter >> 2)) : blocks(qTot * c.inter)), 256, 0, STREAM>>>(mlp, gate, qTot, c.inter);
    gemmBf16(gate, lw.mlpDown, proj, qTot, c.inter, C);

    if (last) {
      addRmsNormToF32K<<<(unsigned)qTot, 256, 0, STREAM>>>(x, proj, xFinal, mfold::Wt(c, "finalNorm"), (int)qTot, C, c.rmsEps);
      gemm(xFinal, mfold::Wt(c, "lmHead"), logitsOut, qTot, C, c.vocab);
    }
  }
}

}  // namespace mfold_fast
#endif  // LF_MFOLD_FAST
