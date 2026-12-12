// ESMFold2's building blocks, float32: the reference path every stage is held to biohub's own forward
// with (ef2/oracle.py). Shared infrastructure - the exported model file, device weights,
// scratch, cuBLAS - is af3's.
#pragma once
#include <chrono>
#define LF_EF2_BUILD 1      // (af3/src/pairtrack.cuh: this build brings its own weight accessors and pool to ef2/src/pair90.cuh)
#include "../../af3/src/common.cuh"

inline bool FAST = false;
// the GEMMs' f16 tensor-core arm (inputs rounded to f16 inside cuBLAS, f32 accumulation): the sampler
// sets it under --fast, where every other GEMM takes TF32
inline bool GEMM16 = false;

// ---------------------------------------------------------------- weights
// "f/<bundle name>" (the folding bundle) or "c/<bundle name>" (ESM-C); dims from "#k"
inline size_t dimOf(const std::string& key, int k) { return (size_t)M.meta(key + "#" + std::to_string(k)); }
inline const float* F(const std::string& name) { return W("f/" + name); }
inline const half* Fh(const std::string& name) { return Wh("f/" + name); }
// the tower asks for a tensor by an exported bundle's name, blocks/<layer>/<module>/<leaf>; af3-any-model's ESM-C blob
// (lm/esmc.bin.zst, read as published) names it esmc/blocks/<module>/<layer>/<leaf>, and esmc/<name> outside the blocks
inline std::string towerKey(const std::string& name) {
  if (M.has("c/" + name) || !M.has("c/esmc/embed/weights")) return "c/" + name;
  if (!name.rfind("blocks/", 0)) {
    size_t a = name.find('/', 7), b = name.find('/', a + 1);
    return "c/esmc/blocks/" + name.substr(a + 1, b - a - 1) + "/" + name.substr(7, a - 7) + name.substr(b);
  }
  return "c/esmc/" + name;
}
// the shim ("lm/...") is per folding model and the tower is shared: a folding bundle that carries its own
// shim is read first (the full ESMFold2's differs from ESMFold2-Fast's in all twelve tensors)
inline std::string shimKey(const std::string& name) {
  return !name.rfind("lm/", 0) && M.has("f/" + name) ? "f/" + name : towerKey(name);
}
inline const float* Cw(const std::string& name) { return W(shimKey(name)); }

// ---------------------------------------------------------------- GEMM, row-major
// Y[rows, out] = X[rows, in] Wt[in, out] (+ beta Y); f32 accumulate (TF32 only under --fast)
inline void gemm(const float* X, const float* Wt, float* Y, size_t rows, int in, int out, float beta = 0.f,
                 int ldx = 0, int ldy = 0, float alpha = 1.f) {
  const float one = alpha;      // (alpha: ESM-C's residual scale, esmc.cuh towerGemm; 1 everywhere else)
  if (GEMM16) {
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, in, &one, Wt, CUDA_R_32F, out, X, CUDA_R_32F,
                    ldx ? ldx : in, &beta, Y, CUDA_R_32F, ldy ? ldy : out, CUBLAS_COMPUTE_32F_FAST_16F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return;
  }
  CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, in, &one, Wt, out, X, ldx ? ldx : in, &beta, Y,
                 ldy ? ldy : out));
}

// the same with an f16 weight (W's mirror) and f32 X and Y: X narrowed to f16, tensor cores, f32 accumulation
inline cublasLtHandle_t LT = nullptr;
template <class T> T* wpool(size_t n) {
  static char* chunk = nullptr; static size_t used = 0, have = 0;
  size_t bytes = (n * sizeof(T) + 255) / 256 * 256;
  if (used + bytes > have) {
    have = std::max<size_t>(bytes, (size_t)64 << 20);
    CK(devMalloc(&chunk, have)); used = 0;
  }
  T* p = (T*)(chunk + used); used += bytes; return p;
}
struct LtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; bool ok; };
inline std::map<const float*, half*> BIAS_HALF;     // f16 copies of biases (forgotten with the derived weights)
inline const bool BIAS_HALF_HOOK = (FORGET_HOOKS.push_back([] { BIAS_HALF.clear(); }), true);
inline const void* biasFor(const float* bias, int n, bool asHalf) {
  if (!bias || !asHalf) return bias;
  auto& copies = BIAS_HALF;
  auto it = copies.find(bias);
  if (it != copies.end()) return it->second;
  half* h = wpool<half>(n);
  toHalfK<<<blocks(n), 256, 0, STREAM>>>(bias, h, n);
  return copies[bias] = h;
}
inline void ltGemm(const half* X, const half* Wt, void* Y, bool yHalf, size_t rows, int in, int out, const float* biasF,
                   bool relu, float beta, int ldx = 0, int ldy = 0) {
  if (ldx == 0) ldx = in;
  if (ldy == 0) ldy = out;
  if (!LT) CB(cublasLtCreate(&LT));
  const void* bias = biasFor(biasF, out, yHalf);
  static std::map<std::tuple<size_t, int, int, bool, int, bool, int, int>, LtPlan> plans;
  int epi = bias ? (relu ? 2 : 1) : (relu ? 3 : 0);
  auto key = std::make_tuple(rows, in, out, yHalf, epi, beta != 0.f, ldx, ldy);
  auto it = plans.find(key);
  if (it == plans.end()) {
    LtPlan p{};
    CB(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasLtEpilogue_t e = epi == 1 ? CUBLASLT_EPILOGUE_BIAS : epi == 2 ? CUBLASLT_EPILOGUE_RELU_BIAS
                         : epi == 3 ? CUBLASLT_EPILOGUE_RELU : CUBLASLT_EPILOGUE_DEFAULT;
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
    CB(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16F, out, in, out));
    CB(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16F, in, (uint64_t)rows, ldx));
    CB(cublasLtMatrixLayoutCreate(&p.c, yHalf ? CUDA_R_16F : CUDA_R_32F, out, (uint64_t)rows, ldy));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    uint32_t noReduction = CUBLASLT_REDUCTION_SCHEME_NONE;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &noReduction, sizeof(noReduction)));
    cublasLtMatmulHeuristicResult_t res[1]; int got = 0;
    if (bias) CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(LT, p.op, p.a, p.b, p.c, p.c, pref, 1, res, &got);
    if (hs != CUBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "cuBLASLt heuristic %d for %zu x %d x %d, f16 out %d, epilogue %d\n", (int)hs, rows, in, out, yHalf, epi);
      lfExit(1);
    }
    if (got == 0) { fprintf(stderr, "no cuBLASLt algorithm for %zu x %d x %d\n", rows, in, out); lfExit(1); }
    p.algo = res[0].algo; p.ok = true;
    // The heuristic's pick is not always the fastest kernel that takes the shape: on an A100 it offers its 256-row-tile f16 kernel
    // for 768 -> 3,072 only from ~321 rows, though the kernel takes any multiple of 8 and is 12.5 us against 16.3 at 264. So the
    // pick for the next multiple of 128 rows is checked against this shape too and timed against the heuristic's own (a result
    // that is overwritten: beta 0 only); it is kept where it is a tenth faster.
    // ...and a multiple of 128 rows is checked against the NEXT one's pick: at 1,024 rows the heuristic gives 768 -> 3,072 a
    // 192x128-tile kernel at 52 us where 1,152 rows' 256x128 one takes 25 (8% of the sampler there, warm). (The pick two
    // multiples up as a second candidate won nowhere from 128 to 1,500 rows and cost its kernel's load: not kept.)
    if (beta == 0.f && rows >= 64) {
      auto differs = [](cublasLtMatmulAlgo_t& x, cublasLtMatmulAlgo_t& y) {       // (the same kernel: nothing to time)
        for (auto attr : {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID}) {
          int vx = 0, vy = 0; size_t sz = 0;
          CB(cublasLtMatmulAlgoConfigGetAttribute(&x, attr, &vx, sizeof(vx), &sz));
          CB(cublasLtMatmulAlgoConfigGetAttribute(&y, attr, &vy, sizeof(vy), &sz));
          if (vx != vy) return true;
        }
        return false;
      };
      const float one = 1.f, zero = 0.f;
      // (a multiple of 128 rows, where the heuristic is usually right: short repeats, and the other pick must win by 30% -
      // a hot timing flatters some kernels by a tenth or two against the fold, where each call meets cold weights)
      const int reps = rows % 128 ? 4 : 3, calls = rows % 128 ? 8 : 1;
      const double margin = rows % 128 ? 0.9 : 0.7;
      auto timeOf = [&](cublasLtMatmulAlgo_t* al) {
        double best = 1e30;
        for (int rep = 0; rep < reps; ++rep) {           // (the first repeat loads the kernel)
          CK(cudaStreamSynchronize(STREAM));
          const auto t0 = std::chrono::steady_clock::now();
          for (int k = 0; k < calls; ++k) CB(cublasLtMatmul(LT, p.op, &one, Wt, p.a, X, p.b, &zero, Y, p.c, Y, p.c, al, nullptr, 0, STREAM));
          CK(cudaStreamSynchronize(STREAM));
          best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
      };
      const cublasLtMatmulAlgo_t heur = p.algo;
      double tHeur = -1., tBest = 0.;
      {
        cublasLtMatrixLayout_t b2, c2;
        const uint64_t up = (rows / 128 + 1) * 128;
        CB(cublasLtMatrixLayoutCreate(&b2, CUDA_R_16F, in, up, ldx));
        CB(cublasLtMatrixLayoutCreate(&c2, yHalf ? CUDA_R_16F : CUDA_R_32F, out, up, ldy));
        cublasLtMatmulHeuristicResult_t alt[1], chk; int gotAlt = 0;
        cublasLtMatmulAlgo_t h0 = heur;
        if (cublasLtMatmulAlgoGetHeuristic(LT, p.op, p.a, b2, c2, c2, pref, 1, alt, &gotAlt) == CUBLAS_STATUS_SUCCESS && gotAlt &&
            cublasLtMatmulAlgoCheck(LT, p.op, p.a, p.b, p.c, p.c, &alt[0].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize == 0 && differs(h0, alt[0].algo)) {
          if (tHeur < 0.) { tHeur = timeOf(&h0); tBest = margin * tHeur; }
          const double tAlt = timeOf(&alt[0].algo);
          if (tAlt < tBest) { p.algo = alt[0].algo; tBest = tAlt; }
        }
        CB(cublasLtMatrixLayoutDestroy(b2)); CB(cublasLtMatrixLayoutDestroy(c2));
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    it = plans.emplace(key, p).first;
  }
  LtPlan& p = it->second;
  if (bias) CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  const float one = 1.f;
  CB(cublasLtMatmul(LT, p.op, &one, Wt, p.a, X, p.b, &beta, Y, p.c, Y, p.c, &p.algo, nullptr, 0, STREAM));
}
inline void gemmHPre(const half* xh, const half* Wt, float* Y, size_t rows, int in, int out, float beta = 0.f,
                     float alpha = 1.f, int ldx = 0, int ldy = 0) {
  if (alpha == 1.f && (out & 7) == 0 && (in & 7) == 0) {
    ltGemm(xh, Wt, Y, false, rows, in, out, nullptr, false, beta, ldx, ldy);
    return;
  }
  const float one = alpha;
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, in, &one, Wt, CUDA_R_16F, out, xh, CUDA_R_16F,
                  ldx ? ldx : in, &beta, Y, CUDA_R_32F, ldy ? ldy : out, CUBLAS_COMPUTE_32F,
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
inline void gemmH(const float* X, const half* Wt, float* Y, size_t rows, int in, int out, float beta = 0.f,
                  float alpha = 1.f) {
  half* xh = scratch<half>("gemmh.x", rows * in);
  toHalfK<<<blocks(rows * in), 256, 0, STREAM>>>(X, xh, rows * in);
  gemmHPre(xh, Wt, Y, rows, in, out, beta, alpha);
}

// ---------------------------------------------------------------- elementwise
// Exact double-precision range-reduced sin/cos to float32 without Payne-Hanek stack frame (STACK:0).
// Valid for |angle| <= 1e7 rad with 0-ULP float32 error vs (float)sin(angle), (float)cos(angle).
__device__ __forceinline__ void fastSincosD(double angle, float* sOut, float* cOut) {
  constexpr double INV_PIO2 = 0x1.45f306dc9c883p-1;   // 2 / pi
  constexpr double PIO2_HI  = 0x1.921fb54442d18p+0;   // pi / 2 high 53 bits
  constexpr double PIO2_LO  = 0x1.1a62633145c07p-54;  // pi / 2 low 53 bits
  double kf = nearbyint(angle * INV_PIO2);
  long long q = (long long)kf;
  double r = fma(-kf, PIO2_HI, angle) - kf * PIO2_LO;
  double r2 = r * r;
  double s = (((((-0x1.ae64567f544e4p-26 * r2 + 0x1.71de3a556c734p-19) * r2
                 - 0x1.a01a01a01a01ap-13) * r2 + 0x1.1111111111111p-7) * r2
               - 0x1.5555555555555p-3) * r2) * r + r;
  double c = (((((-0x1.27e4fb7789f5cp-22 * r2 + 0x1.a01a01a01a01ap-16) * r2
                 - 0x1.6c16c16c16c17p-10) * r2 + 0x1.5555555555555p-5) * r2
               - 0x1.0000000000000p-1) * r2) + 1.0;
  double sinA = (q & 1) ? c : s;
  double cosA = (q & 1) ? -s : c;
  if (q & 2) { sinA = -sinA; cosA = -cosA; }
  *sOut = (float)sinA;
  *cOut = (float)cosA;
}
__device__ __forceinline__ float fastCosF(float angle) {
  float s, c;
  fastSincosD((double)angle, &s, &c);
  return c;
}

inline void addBias(float* y, const float* b, size_t rows, int C) {
  size_t n = ((C & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0) ? rows * (size_t)(C >> 2) : rows * C;
  addBiasK<<<blocks(n), 256, 0, STREAM>>>(y, b, rows, C);
}
// LayerNorm over the last axis, a warp a row; offset may be null, scale may be null (affine-free)
template <class TY = float>
__global__ void layerNormK(const float* x, TY* y, size_t rows, int C, const float* scale, const float* offset,
                           float eps, int ldx, int ldy) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * ldx;
  float s = 0;
  for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + eps);
  for (int c = lane; c < C; c += 32) {
    float n = (xr[c] - mean) * inv;
    if (scale) n *= scale[c];
    if (offset) n += offset[c];
    if constexpr (std::is_same_v<TY, half>) y[row * ldy + c] = __float2half(n);
    else y[row * ldy + c] = n;
  }
}
template <int MAX_K, bool EXACT, class TY = float>
__global__ void __launch_bounds__(256, (MAX_K <= 16 && EXACT) ? 4 : 2)
layerNormRegK(const float* __restrict__ x, TY* __restrict__ y, size_t rows, int C,
              const float* __restrict__ scale, const float* __restrict__ offset, float eps, int ldx, int ldy) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * ldx;
  TY* yr = y + row * ldy;
  float xv[MAX_K];
  float s = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int c = k * 32 + lane;
    float val = (EXACT || c < C) ? __ldg(xr + c) : 0.f;
    xv[k] = val;
    s += val;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / (EXACT ? (float)(MAX_K * 32) : (float)C), v = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int c = k * 32 + lane;
    float d = (EXACT || c < C) ? (xv[k] - mean) : 0.f;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / (EXACT ? (float)(MAX_K * 32) : (float)C) + eps);
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int c = k * 32 + lane;
    if (EXACT || c < C) {
      float n = (xv[k] - mean) * inv;
      if (scale) n *= __ldg(scale + c);
      if (offset) n += __ldg(offset + c);
      if constexpr (std::is_same_v<TY, half>) yr[c] = __float2half(n);
      else yr[c] = n;
    }
  }
}
template <int MAX_K, class TY2 = float>
__global__ void __launch_bounds__(256, 2)
layerNormDualRegK(const float* __restrict__ x, float* __restrict__ y1, TY2* __restrict__ y2, size_t rows,
                  const float* __restrict__ scale1, const float* __restrict__ offset1,
                  const float* __restrict__ scale2, const float* __restrict__ offset2, float eps) {
  constexpr int C = MAX_K * 32;
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * C;
  float* yr1 = y1 + row * C;
  TY2* yr2 = y2 + row * C;
  float xv[MAX_K];
  float s = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int c = k * 32 + lane;
    float val = __ldg(xr + c);
    xv[k] = val;
    s += val;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / (float)C, v = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / (float)C + eps);
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int c = k * 32 + lane;
    float n = (xv[k] - mean) * inv;
    float n1 = n * __ldg(scale1 + c) + __ldg(offset1 + c);
    float n2 = n * __ldg(scale2 + c) + __ldg(offset2 + c);
    yr1[c] = n1;
    if constexpr (std::is_same_v<TY2, half>) yr2[c] = __float2half(n2);
    else yr2[c] = n2;
  }
}
// A wide row (C = 512 V, past the register kernels' 1,152): a block of 128 threads a row, V float4s a thread held in
// registers, the mean and the variance each reduced across the block. ESM-C 6B's 2,560 took the generic layerNormK
// (8 rows a block, the row read three times from memory): 8.2 ms of a 750-residue fold's 242 calls on a GH200
template <int V>
__device__ __forceinline__ void layerNormWideRow(const float* __restrict__ xr, float (&v)[V][4], float& mean, float& inv,
                                                 float eps, float* red) {
  constexpr int C = V * 512;
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const float4 q = __ldg(reinterpret_cast<const float4*>(xr) + k * 128 + t);
    v[k][0] = q.x; v[k][1] = q.y; v[k][2] = q.z; v[k][3] = q.w;
    s += q.x + q.y + q.z + q.w;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if (!lane) red[w] = s;
  __syncthreads();
  mean = (red[0] + red[1] + red[2] + red[3]) / (float)C;
  float q2 = 0.f;
  #pragma unroll
  for (int k = 0; k < V; ++k)
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const float d = v[k][j] - mean; q2 += d * d; }
  #pragma unroll
  for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(~0u, q2, o);
  if (!lane) red[4 + w] = q2;
  __syncthreads();
  inv = rsqrtf((red[4] + red[5] + red[6] + red[7]) / (float)C + eps);
}
template <class TY>
__device__ __forceinline__ void layerNormWideStore(TY* yr, int c, float a, float b, float c2, float d) {
  if constexpr (std::is_same_v<TY, half>) {
    __half2 lo = __floats2half2_rn(a, b), hi = __floats2half2_rn(c2, d);
    uint2 u; u.x = *reinterpret_cast<unsigned*>(&lo); u.y = *reinterpret_cast<unsigned*>(&hi);
    *reinterpret_cast<uint2*>(yr + c) = u;
  } else *reinterpret_cast<float4*>(yr + c) = make_float4(a, b, c2, d);
}
template <int V, class TY>
__global__ void __launch_bounds__(128) layerNormWideK(const float* __restrict__ x, TY* __restrict__ y, int ldx, int ldy,
                                                      const float* __restrict__ scale, const float* __restrict__ offset, float eps) {
  __shared__ float red[8];
  float v[V][4], mean, inv;
  layerNormWideRow<V>(x + (size_t)blockIdx.x * ldx, v, mean, inv, eps, red);
  TY* yr = y + (size_t)blockIdx.x * ldy;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const int c = (k * 128 + threadIdx.x) * 4;
    float n[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      n[j] = (v[k][j] - mean) * inv;
      if (scale) n[j] *= __ldg(scale + c + j);
      if (offset) n[j] += __ldg(offset + c + j);
    }
    layerNormWideStore(yr, c, n[0], n[1], n[2], n[3]);
  }
}
template <int V, class TY2>
__global__ void __launch_bounds__(128) layerNormDualWideK(const float* __restrict__ x, float* __restrict__ y1, TY2* __restrict__ y2,
                                                          const float* __restrict__ scale1, const float* __restrict__ offset1,
                                                          const float* __restrict__ scale2, const float* __restrict__ offset2, float eps) {
  __shared__ float red[8];
  constexpr int C = V * 512;
  float v[V][4], mean, inv;
  layerNormWideRow<V>(x + (size_t)blockIdx.x * C, v, mean, inv, eps, red);
  float* yr1 = y1 + (size_t)blockIdx.x * C;
  TY2* yr2 = y2 + (size_t)blockIdx.x * C;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const int c = (k * 128 + threadIdx.x) * 4;
    float a[4], b[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float n = (v[k][j] - mean) * inv;
      a[j] = n * __ldg(scale1 + c + j) + __ldg(offset1 + c + j);
      b[j] = n * __ldg(scale2 + c + j) + __ldg(offset2 + c + j);
    }
    layerNormWideStore(yr1, c, a[0], a[1], a[2], a[3]);
    layerNormWideStore(yr2, c, b[0], b[1], b[2], b[3]);
  }
}
// whether layerNormWideK takes a row: C = 512 V for an instantiated V, every row 16-byte aligned
inline int layerNormWideV(int C, const void* x, int lx, const void* y, int ly, size_t ySize) {
  if (C % 512 || ((uintptr_t)x & 15) || ((uintptr_t)y & (ySize == 2 ? 7 : 15)) || (lx & 3) || (ly & 3)) return 0;
  const int v = C / 512;
  return v == 3 || v == 4 || v == 5 || v == 6 || v == 8 || v == 10 ? v : 0;
}
template <int V, class TY>
inline void layerNormWideRun(const float* x, TY* y, size_t rows, int lx, int ly, const float* scale, const float* offset, float eps) {
  for (size_t at = 0; at < rows; at += 2147483647u) {
    const size_t r = std::min<size_t>(rows - at, 2147483647u);
    layerNormWideK<V, TY><<<(unsigned)r, 128, 0, STREAM>>>(x + at * lx, y + at * ly, lx, ly, scale, offset, eps);
  }
}
template <class TY = float>
inline void layerNorm(const float* x, TY* y, size_t rows, int C, const float* scale, const float* offset,
                      float eps = 1e-5f, int ldx = 0, int ldy = 0) {
  unsigned g = (unsigned)((rows + 7) / 8);
  int lx = ldx ? ldx : C, ly = ldy ? ldy : C;
  switch (C) {
    case 128:  layerNormRegK<4,  true, TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly); return;
    case 256:  layerNormRegK<8,  true, TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly); return;
    case 384:  layerNormRegK<12, true, TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly); return;
    case 512:  layerNormRegK<16, true, TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly); return;
    case 768:  layerNormRegK<24, true, TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly); return;
    case 960:  layerNormRegK<30, true, TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly); return;
    case 1152: layerNormRegK<36, true, TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly); return;
    default:
      if (C <= 512) { layerNormRegK<16, false, TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly); return; }
      switch (layerNormWideV(C, x, lx, y, ly, sizeof(TY))) {
        case 3:  layerNormWideRun<3>(x, y, rows, lx, ly, scale, offset, eps); return;
        case 4:  layerNormWideRun<4>(x, y, rows, lx, ly, scale, offset, eps); return;
        case 5:  layerNormWideRun<5>(x, y, rows, lx, ly, scale, offset, eps); return;
        case 6:  layerNormWideRun<6>(x, y, rows, lx, ly, scale, offset, eps); return;
        case 8:  layerNormWideRun<8>(x, y, rows, lx, ly, scale, offset, eps); return;
        case 10: layerNormWideRun<10>(x, y, rows, lx, ly, scale, offset, eps); return;
      }
      layerNormK<TY><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, eps, lx, ly);
  }
}
template <class TY2 = float>
inline void layerNormDual(const float* x, float* y1, TY2* y2, size_t rows, int C,
                          const float* scale1, const float* offset1,
                          const float* scale2, const float* offset2, float eps = 1e-5f) {
  unsigned g = (unsigned)((rows + 7) / 8);
  if (C == 960) {
    layerNormDualRegK<30, TY2><<<g, 256, 0, STREAM>>>(x, y1, y2, rows, scale1, offset1, scale2, offset2, eps);
    return;
  }
  if (C == 1152) {
    layerNormDualRegK<36, TY2><<<g, 256, 0, STREAM>>>(x, y1, y2, rows, scale1, offset1, scale2, offset2, eps);
    return;
  }
  if (rows && rows <= 2147483647u && scale1 && offset1 && scale2 && offset2 &&
      layerNormWideV(C, x, C, y1, C, 4) && layerNormWideV(C, x, C, y2, C, sizeof(TY2))) {
    switch (C / 512) {
      case 3:  layerNormDualWideK<3,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 4:  layerNormDualWideK<4,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 5:  layerNormDualWideK<5,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 6:  layerNormDualWideK<6,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 8:  layerNormDualWideK<8,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 10: layerNormDualWideK<10, TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
    }
  }
  layerNorm<float>(x, y1, rows, C, scale1, offset1, eps);
  layerNorm<TY2>(x, y2, rows, C, scale2, offset2, eps);
}
__device__ __forceinline__ float siluF(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float geluF(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

template <class TY = float>
__global__ void swigluK(const float* __restrict__ h, TY* __restrict__ g, size_t rows, int F) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr uintptr_t gAlign = std::is_same_v<TY, half> ? 7 : 15;
  if ((F & 3) == 0 && ((uintptr_t)h & 15) == 0 && ((uintptr_t)g & gAlign) == 0) {
    int f4 = F >> 2;
    size_t n4 = rows * (size_t)f4;
    if (t >= n4) return;
    size_t r; int c4;
    if ((f4 & (f4 - 1)) == 0) {
      c4 = (int)(t & (size_t)(f4 - 1));
      r = t >> (__ffs(f4) - 1);
    } else if (f4 == 768 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 768u;
      r = q; c4 = (int)(u - q * 768u);
    } else if (f4 == 640 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 640u;
      r = q; c4 = (int)(u - q * 640u);
    } else if (f4 == 480 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 480u;
      r = q; c4 = (int)(u - q * 480u);
    } else if (n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, uf = (unsigned)f4, q = u / uf;
      r = q; c4 = (int)(u - q * uf);
    } else {
      r = t / f4; c4 = (int)(t % f4);
    }
    const float4* hr = reinterpret_cast<const float4*>(h + r * 2 * F);
    float4 a = __ldg(hr + c4), b = __ldg(hr + f4 + c4);
    float o0 = siluF(a.x) * b.x, o1 = siluF(a.y) * b.y, o2 = siluF(a.z) * b.z, o3 = siluF(a.w) * b.w;
    if constexpr (std::is_same_v<TY, half>) {
      __half2 h0 = __floats2half2_rn(o0, o1);
      __half2 h1 = __floats2half2_rn(o2, o3);
      reinterpret_cast<uint2*>(g)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&h0),
                                                  *reinterpret_cast<const unsigned*>(&h1));
    } else {
      reinterpret_cast<float4*>(g)[t] = make_float4(o0, o1, o2, o3);
    }
    return;
  }
  if (t >= rows * F) return;
  size_t r = t / F; int c = (int)(t % F);
  float v = siluF(h[r * 2 * F + c]) * h[r * 2 * F + F + c];
  if constexpr (std::is_same_v<TY, half>) g[t] = __float2half(v);
  else g[t] = v;
}

// SwiGLU of f16 rows - the widening written f16 by its GEMM (ltGemm's yHalf), half the bytes of the f32 rows it was: [rows][2F] -> [rows][F]
// (E8: the result e4m3 at `e8` instead, a byte an element at the element's index - the FP8 down projection's operand)
template <bool E8 = false>
__global__ void swigluRowsHK(const half* __restrict__ h, half* __restrict__ g, size_t rows, int F, float e8 = 0.f) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned f4 = (unsigned)F >> 2;
  if (t >= rows * (size_t)f4) return;
  const size_t r = t / f4; const unsigned c4 = (unsigned)(t - r * f4);
  const uint2* hr = reinterpret_cast<const uint2*>(h + r * 2 * F);
  const uint2 a = __ldg(hr + c4), b = __ldg(hr + f4 + c4);
  const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&a.x)), a1 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
  const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&b.x)), b1 = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
  // (the swish's sigmoid as (1 + tanh(x / 2)) / 2: one special-function instruction where x / (1 + e^-x) is two, its error below
  // the f16 this result is rounded to)
  auto sl = [](float x) { return x * sigmH(x); };
  if constexpr (E8) {
    const __nv_fp8x2_e4m3 q0(make_float2(sl(a0.x) * b0.x * e8, sl(a0.y) * b0.y * e8)), q1(make_float2(sl(a1.x) * b1.x * e8, sl(a1.y) * b1.y * e8));
    reinterpret_cast<uint32_t*>(g)[t] = (uint32_t)(*reinterpret_cast<const uint16_t*>(&q0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&q1)) << 16);
    return;
  }
  const __half2 h0 = __floats2half2_rn(sl(a0.x) * b0.x, sl(a0.y) * b0.y), h1 = __floats2half2_rn(sl(a1.x) * b1.x, sl(a1.y) * b1.y);
  reinterpret_cast<uint2*>(g)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&h0), *reinterpret_cast<const unsigned*>(&h1));
}
// 16-byte vectorised SwiGLU of f16 rows (8 halves/thread, bit-exact with swigluRowsHK): [rows][2F] -> [rows][F], (F & 7) == 0
__global__ void swigluRowsH8K(const half* __restrict__ h, half* __restrict__ g, size_t rows, int F) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned f8 = (unsigned)F >> 3;
  if (t >= rows * (size_t)f8) return;
  const size_t r = t / f8; const unsigned c8 = (unsigned)(t - r * f8);
  const uint4* hr = reinterpret_cast<const uint4*>(h + r * 2 * F);
  const uint4 a = __ldg(hr + c8), b = __ldg(hr + f8 + c8);
  auto pair = [](uint32_t ax, uint32_t bx) -> uint32_t {
    const float2 af = __half22float2(*reinterpret_cast<const __half2*>(&ax));
    const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bx));
    const __half2 o = __floats2half2_rn(af.x * sigmH(af.x) * bf.x, af.y * sigmH(af.y) * bf.y);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  reinterpret_cast<uint4*>(g)[t] = make_uint4(pair(a.x, b.x), pair(a.y, b.y), pair(a.z, b.z), pair(a.w, b.w));
}
// ---------------------------------------------------------------- checks
inline double checkOracle(const char* label, const float* d, size_t n, const std::string& oracle) {
  if (!M.has(oracle)) { printf("  %-30s (no oracle %s)\n", label, oracle.c_str()); return -1; }
  if (M.len(oracle) != n) { printf("  %-30s length %zu against the oracle's %zu\n", label, n, M.len(oracle)); return -1; }
  std::vector<float> h = download(d, n);
  double r = relRms(h.data(), M.f(oracle), n);
  printf("  %-30s relRMS %.3e\n", label, r);
  return r;
}
