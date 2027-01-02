// ESMFold2's building blocks, float32: the reference path every stage is held to biohub's own forward
// with (ef2/oracle.py). Shared infrastructure - the exported model file, device weights,
// scratch, cuBLAS - is af3's.
#pragma once
#include "../../af3/src/kshard.h"
#define LF_EF2_BUILD 1      // (af3/src/pairtrack.cuh: this build brings its own weight accessors and pool to ef2/src/pair90.cuh)
#include "../../af3/src/common.cuh"

inline bool FAST = false;
// the GEMMs' f16 tensor-core arm (inputs rounded to f16 inside cuBLAS, f32 accumulation): the sampler
// sets it under --fast, where every other GEMM takes TF32
inline bool GEMM16 = false;

// ---------------------------------------------------------------- weights
// "f/<walk name>" (the folding network) or "c/<record name>" (ESM-C); dims from "#k"
inline size_t dimOf(const std::string& key, int k) { return (size_t)M.meta(key + "#" + std::to_string(k)); }
inline const float* F(const std::string& name) { return W("f/" + name); }
inline const half* Fh(const std::string& name) { return Wh("f/" + name); }
// the tower asks for a tensor as blocks/<layer>/<module>/<leaf>; af3-any-model's ESM-C blob (lm/esmc*.bin.zst, read as
// published) names it esmc/blocks/<module>/<layer>/<leaf>, and esmc/<name> outside the blocks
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
inline void* wpoolBytes(size_t rawBytes) {
  // The pack caches hold slices. Keep every allocation base until the warm fold's weights are forgotten.
  static LF_TLS std::vector<char*> chunks;
  static LF_TLS char* chunk = nullptr; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (char* p : chunks) CK(lfFree(p));
      chunks.clear(); chunk = nullptr; used = have = 0;
    });
    hooked = true;
  }
  const size_t bytes = (rawBytes + 255) / 256 * 256;
  if (used + bytes > have) {
    const size_t want = std::max<size_t>(bytes, (size_t)64 << 20);
    char* next = nullptr;
    CK(devMalloc(&next, want));
    chunks.push_back(next);
    chunk = next; have = want; used = 0;
  }
  void* p = chunk + used; used += bytes; return p;
}
template <class T> T* wpool(size_t n) { return static_cast<T*>(wpoolBytes(n * sizeof(T))); }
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
// FALSIFY, A100. With cuBLASLt 12.2.5 the zero-workspace heuristic can
// choose just six 256x64 CTAs for a short token output projection. Giving
// the search more room exposes faster plans that still need no workspace.
// Keep this a plan-cache miss only. Different algorithms can round differently.
#ifndef LF_EF2_LT_SHORT80
#define LF_EF2_LT_SHORT80 1
#endif
#if LF_EF2_LT_SHORT80 != 0 && LF_EF2_LT_SHORT80 != 1
#error "LF_EF2_LT_SHORT80 must be 0 or 1"
#endif
#if LF_EF2_LT_SHORT80 && defined(LF_EF2_MAIN_TU)
inline void shortProjection80(const LtPlan& p, cublasLtMatmulPreference_t pref, cublasLtMatmulHeuristicResult_t& best) {
  uint32_t tile = 0;
  size_t n = 0;
  if (cublasLtMatmulAlgoConfigGetAttribute(&best.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &n)
          != CUBLAS_STATUS_SUCCESS || n != sizeof(tile) || tile != CUBLASLT_MATMUL_TILE_256x64) return;
  // The preference is discarded immediately below. Keep the no-reduction mask.
  size_t room = (size_t)32 << 20;
  if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &room, sizeof(room))
          != CUBLAS_STATUS_SUCCESS) return;
  cublasLtMatmulHeuristicResult_t alt[8];
  int count = 0;
  if (cublasLtMatmulAlgoGetHeuristic(LT, p.op, p.a, p.b, p.c, p.c, pref, 8, alt, &count) != CUBLAS_STATUS_SUCCESS) return;
  for (int i = 0; i < count; ++i) {
    if (alt[i].state != CUBLAS_STATUS_SUCCESS || alt[i].workspaceSize != 0) continue;
    uint32_t split = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&alt[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &n)
            != CUBLAS_STATUS_SUCCESS || n != sizeof(tile) || tile == CUBLASLT_MATMUL_TILE_256x64) continue;
    if (cublasLtMatmulAlgoConfigGetAttribute(&alt[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &n)
            != CUBLAS_STATUS_SUCCESS || n != sizeof(split) || split > 1) continue;
    best = alt[i];
    return;
  }
}
#endif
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
#if LF_EF2_LT_SHORT80 && defined(LF_EF2_MAIN_TU)
    // rows includes the current sample batch. Never key this on the unbatched length.
    if (got > 0 && res[0].state == CUBLAS_STATUS_SUCCESS && res[0].workspaceSize == 0 &&
        rows >= 18 && rows < 128 && (rows & 7) && yHalf && !epi && beta == 0.f &&
        out == 768 && (in == 768 || in == 1536) && ldx == in && ldy == out && ccOf() == 80 && gemm16Sms() == 108)
      shortProjection80(p, pref, res[0]);
#endif
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (got <= 0 || res[0].state != CUBLAS_STATUS_SUCCESS || res[0].workspaceSize != 0) {
      fprintf(stderr, "no cuBLASLt algorithm for %zu x %d x %d (cuBLASLt %zu, offers %d, first state %d)\n",
              rows, in, out, cublasLtGetVersion(), got, got > 0 ? (int)res[0].state : -1);
      lfExit(1);
    }
    p.algo = res[0].algo; p.ok = true;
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
                           float eps, int ldx, int ldy)
#if LF_OWN(1)
{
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
    if constexpr (std::is_same_v<TY, half>) { y[row * ldy + c] = __float2half(n); }
    else if constexpr (std::is_same_v<TY, __nv_bfloat16>) { y[row * ldy + c] = __float2bfloat16(n); }
    else { y[row * ldy + c] = n; }
  }
}
#else
;
#endif
template <int MAX_K, bool EXACT, class TY = float>
__global__ void __launch_bounds__(256, (MAX_K <= 16 && EXACT) ? 4 : 2)
layerNormRegK(const float* x, TY* y, size_t rows, int C,
              const float* __restrict__ scale, const float* __restrict__ offset, float eps, int ldx, int ldy)
#if LF_OWN(2)
{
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
    float val = (EXACT || c < C) ? xr[c] : 0.f;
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
      if constexpr (std::is_same_v<TY, half>) { yr[c] = __float2half(n); }
      else if constexpr (std::is_same_v<TY, __nv_bfloat16>) { yr[c] = __float2bfloat16(n); }
      else { yr[c] = n; }
    }
  }
}
#else
;
#endif
template <int MAX_K, class TY2 = float>
__global__ void __launch_bounds__(256, 2)
layerNormDualRegK(const float* __restrict__ x, float* __restrict__ y1, TY2* __restrict__ y2, size_t rows,
                  const float* __restrict__ scale1, const float* __restrict__ offset1,
                  const float* __restrict__ scale2, const float* __restrict__ offset2, float eps)
#if LF_OWN2(0, 7)
{
  constexpr int C = MAX_K * 32;
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * C;
  float* yr1 = y1 ? y1 + row * C : nullptr;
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
    if (yr1) yr1[c] = n * __ldg(scale1 + c) + __ldg(offset1 + c);
    float n2 = n * __ldg(scale2 + c) + __ldg(offset2 + c);
    if constexpr (std::is_same_v<TY2, half>) { yr2[c] = __float2half(n2); }
    else if constexpr (std::is_same_v<TY2, __nv_bfloat16>) { yr2[c] = __float2bfloat16(n2); }
    else { yr2[c] = n2; }
  }
}
#else
;
#endif
// A wide row (C = 512 V, past the register kernels' 1,152): a block of 128 threads a row, V float4s a thread held in
// registers, the mean and the variance each reduced across the block. ESM-C 6B's 2,560 took the generic layerNormK
// (8 rows a block, the row read three times from memory): 8.2 ms of a 750-residue fold's 242 calls on a GH200
template <int V, bool ReadOnly = true>
__device__ __forceinline__ void layerNormWideRow(const float* xr, float (&v)[V][4], float& mean, float& inv,
                                                 float eps, float* red) {
  constexpr int C = V * 512;
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const float4* src = reinterpret_cast<const float4*>(xr) + k * 128 + t;
    const float4 q = ReadOnly ? __ldg(src) : *src;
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
  } else if constexpr (std::is_same_v<TY, __nv_bfloat16>) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(a, b), hi = __floats2bfloat162_rn(c2, d);
    uint2 u; u.x = *reinterpret_cast<unsigned*>(&lo); u.y = *reinterpret_cast<unsigned*>(&hi);
    *reinterpret_cast<uint2*>(yr + c) = u;
  } else {
    *reinterpret_cast<float4*>(yr + c) = make_float4(a, b, c2, d);
  }
}
template <int V, class TY>
__global__ void __launch_bounds__(128) layerNormWideK(const float* x, TY* y, int ldx, int ldy,
                                                      const float* __restrict__ scale, const float* __restrict__ offset, float eps)
#if LF_OWN2(1, 8)
{
  __shared__ float red[8];
  float v[V][4], mean, inv;
  layerNormWideRow<V, !std::is_same_v<TY, float>>(x + (size_t)blockIdx.x * ldx, v, mean, inv, eps, red);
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
#else
;
#endif
template <int V, class TY2>
__global__ void __launch_bounds__(128) layerNormDualWideK(const float* __restrict__ x, float* __restrict__ y1, TY2* __restrict__ y2,
                                                          const float* __restrict__ scale1, const float* __restrict__ offset1,
                                                          const float* __restrict__ scale2, const float* __restrict__ offset2, float eps)
#if LF_OWN(2)
{
  __shared__ float red[8];
  constexpr int C = V * 512;
  float v[V][4], mean, inv;
  layerNormWideRow<V>(x + (size_t)blockIdx.x * C, v, mean, inv, eps, red);
  float* yr1 = y1 ? y1 + (size_t)blockIdx.x * C : nullptr;
  TY2* yr2 = y2 + (size_t)blockIdx.x * C;
  #pragma unroll
  for (int k = 0; k < V; ++k) {
    const int c = (k * 128 + threadIdx.x) * 4;
    float a[4], b[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float n = (v[k][j] - mean) * inv;
      if (yr1) a[j] = n * __ldg(scale1 + c + j) + __ldg(offset1 + c + j);
      b[j] = n * __ldg(scale2 + c + j) + __ldg(offset2 + c + j);
    }
    if (yr1) layerNormWideStore(yr1, c, a[0], a[1], a[2], a[3]);
    layerNormWideStore(yr2, c, b[0], b[1], b[2], b[3]);
  }
}
#else
;
#endif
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
  if (rows && rows <= 2147483647u && scale2 && offset2 && layerNormWideV(C, x, C, y2, C, sizeof(TY2)) &&
      (!y1 || (scale1 && offset1 && layerNormWideV(C, x, C, y1, C, 4)))) {
    switch (C / 512) {
      case 3:  layerNormDualWideK<3,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 4:  layerNormDualWideK<4,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 5:  layerNormDualWideK<5,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 6:  layerNormDualWideK<6,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 8:  layerNormDualWideK<8,  TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
      case 10: layerNormDualWideK<10, TY2><<<(unsigned)rows, 128, 0, STREAM>>>(x, y1, y2, scale1, offset1, scale2, offset2, eps); return;
    }
  }
  if (y1) layerNorm<float>(x, y1, rows, C, scale1, offset1, eps);
  layerNorm<TY2>(x, y2, rows, C, scale2, offset2, eps);
}
__device__ __forceinline__ float siluF(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float geluF(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

template <class TY = float>
__global__ void swigluK(const float* __restrict__ h, TY* __restrict__ g, size_t rows, int F)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  constexpr uintptr_t gAlign = sizeof(TY) == 2 ? 7 : 15;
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
    } else if constexpr (std::is_same_v<TY, __nv_bfloat16>) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
      reinterpret_cast<uint2*>(g)[t] = make_uint2(*reinterpret_cast<const unsigned*>(&b0),
                                                  *reinterpret_cast<const unsigned*>(&b1));
    } else {
      reinterpret_cast<float4*>(g)[t] = make_float4(o0, o1, o2, o3);
    }
    return;
  }
  const size_t n = rows * (size_t)F;
  const size_t stride = (size_t)gridDim.x * blockDim.x;     // (a quarter of the grid where F is a multiple of four)
  for (size_t i = t; i < n; i += stride) {
    size_t r = i / (size_t)F; int c = (int)(i % (size_t)F);
    float v = siluF(h[r * 2 * (size_t)F + c]) * h[r * 2 * (size_t)F + (size_t)F + c];
    if constexpr (std::is_same_v<TY, half>) { g[i] = __float2half(v); }
    else if constexpr (std::is_same_v<TY, __nv_bfloat16>) { g[i] = __float2bfloat16(v); }
    else { g[i] = v; }
  }
}
#else
;
#endif

// 16-byte vectorised SwiGLU of f16 rows (8 halves/thread): [rows][2F] -> [rows][F], (F & 7) == 0
// (the sigmoid as sigmH: one special-function instruction, its error below the f16 this is rounded to)
__global__ void swigluRowsH8K(const half* __restrict__ h, half* __restrict__ g, size_t rows, int F)
#if LF_OWN(0)
{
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
#else
;
#endif

// ---------------------------------------------------------------- checks
inline double checkOracle(const char* label, const float* d, size_t n, const std::string& oracle) {
  if (!M.has(oracle)) { printf("  %-30s (no oracle %s)\n", label, oracle.c_str()); return -1; }
  if (M.len(oracle) != n) { printf("  %-30s length %zu against the oracle's %zu\n", label, n, M.len(oracle)); return -1; }
  std::vector<float> h = download(d, n);
  double r = relRms(h.data(), M.f(oracle), n);
  printf("  %-30s relRMS %.3e\n", label, r);
  return r;
}
