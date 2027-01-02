// BioEmu2's building blocks: the weights read straight out of af3-any-model's blob (one scope,
// diffuser/~/bioemu2, the vendor's PyTorch names and (out, in) layouts - converters/bioemu2.py is a rename), and
// the kernels every stage shares. float32 throughout on the --f32 reference path (bioemu2/oracle_input.py); the default
// fast path takes TF32 in cuBLAS. Shared infrastructure - the model file, scratch, cuBLAS - is af3's, and the
// LayerNorm and SwiGLU kernels are ef2's.
#pragma once
#include "glu90.h"
#include "../../af3/src/kshard.h"
#include "../../ef2/src/ops.cuh"
#include "../../af3/src/flash.cuh"     // (ldsm4, mma16816: s2qAtomSwigluK)
#include "../../af3/src/glu80.cuh"     // (upPlainW: transitionHalf on an Ampere card)
#include "s2q70.h"
#include "s2q80.h"
#if LF_BE2_S2Q_SM89 != 0 && LF_BE2_S2Q_SM89 != 1
#error "LF_BE2_S2Q_SM89 must be 0 or 1"
#endif
#if LF_BE2_S2Q_BM32 != 0 && LF_BE2_S2Q_BM32 != 1
#error "LF_BE2_S2Q_BM32 must be 0 or 1"
#endif
#if LF_BE2_S2Q_SM89 && !LF_BE2_S2Q_SM80
#error "LF_BE2_S2Q_SM89=1 requires LF_BE2_S2Q_SM80=1"
#endif
#include "s2q90.h"

namespace be2 {

constexpr int WQ = 32, WK = 128, CTX = (WK - WQ) / 2;   // atom query / key windows; keys centred on queries
constexpr float SIGMA_DATA = 16.f;
constexpr float NEG_INF = -1e6f;                         // the vendor's -INF (1e6): a masked logit, not -inf

#ifndef LF_BE2_SAMPLER_GRAPH
#define LF_BE2_SAMPLER_GRAPH 1
#define LF_BE2_SAMPLER_GRAPH_AUTO 1
#else
#define LF_BE2_SAMPLER_GRAPH_AUTO 0
#endif
#if LF_BE2_SAMPLER_GRAPH != 0 && LF_BE2_SAMPLER_GRAPH != 1
#error "LF_BE2_SAMPLER_GRAPH must be 0 or 1"
#endif

#if LF_BE2_SAMPLER_GRAPH
inline bool samplerGraphAutoAllowed() {
#if LF_BE2_SAMPLER_GRAPH_AUTO
  static std::atomic<int> cache[64]{};
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
    (void)cudaGetLastError();
    return false;
  }
  const int cached = cache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0;
  int maj = 0, minr = 0, sms = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const bool ok = (maj == 12 && minr == 0 && sms == 188);
  cache[dev].store(ok ? 1 : -1, std::memory_order_release);
  return ok;
#else
  return true;
#endif
}
#endif

// Device-side per-step scalars and conditioning indices for CUDA-graph-captured EDM steps.
// Flat POD (no inheritance) so GCC 11 and nvcc agree on parameter layout.
struct StepParamsDev {
  double f;
  float cIn, skip, cout;
  int stepIdx, stepBatch;
};
static_assert(std::is_standard_layout_v<StepParamsDev> && std::is_trivially_copyable_v<StepParamsDev>,
              "StepParamsDev must remain flat POD");

// ---------------------------------------------------------------- weights
inline const std::string SCOPE = "w/diffuser/~/bioemu2/";
inline bool hasP(const std::string& n) { return M.has(SCOPE + n); }
inline const float* P(const std::string& n) { return W(SCOPE + n); }
inline int dimP(const std::string& n, int k) { return (int)M.meta(SCOPE + n + "#" + std::to_string(k)); }
inline size_t lenP(const std::string& n) { return M.len(SCOPE + n); }
// layer l of a stacked tensor ([layers, ...])
inline const float* PL(const std::string& n, int l) {
  return P(n) + (size_t)l * (lenP(n) / (size_t)dimP(n, 0));
}
inline const float* PLopt(const std::string& n, int l) { return hasP(n) ? PL(n, l) : nullptr; }
inline const float* Popt(const std::string& n) { return hasP(n) ? P(n) : nullptr; }

// ---------------------------------------------------------------- GEMM, row-major, torch weights
// Y[rows, out] = alpha X[rows, in] W[out, in]^T + beta Y   (ldx/ldy: row strides, for a slice of a wider row)
// GEMM_HALF (the sampler under --fast): X rounded to f16 and the weight read from its f16 mirror, f32 accumulation
// and output - the tensor cores' f16 rate, twice TF32's. Every input it takes is a normalised activation (LN or adaLN)
// or an attention/SwiGLU product of them, far inside f16's range.
// 🔴 EXCEPT A SwiGLU PRODUCT, WHICH IS UNBOUNDED: silu(fc1 x) fc2 x reaches 87,750 in the atom stream's transition at
// 6MRR (f16 stops at 65,504, and the fold came back NaN), so fc3 takes bf16 - f32's range, 8 bits of mantissa
// (`wide`).
inline bool GEMM_HALF = false;
struct WPoolState { char* chunk = nullptr; size_t used = 0, have = 0; };
inline WPoolState& wpoolStateShared() { static WPoolState st; return st; }
template <class T = void> inline WPoolState& wpoolState() { return wpoolStateShared(); }
inline void* wpoolBytes(size_t rawBytes) {
  if (rawBytes > SIZE_MAX - 255) lfFailJob("BioEmu2: weight pool allocation size overflow");
  auto& st = wpoolStateShared();
  const size_t bytes = (rawBytes + 255) / 256 * 256;
  if (st.used > st.have || bytes > st.have - st.used) {
    const size_t want = std::max<size_t>(bytes, (size_t)256 << 20);
    char* next = nullptr;
    const cudaError_t err = devMalloc(&next, want);
    if (err != cudaSuccess) {
      if (err == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        lfFailJob("BioEmu2: out of device memory allocating weight pool (" + std::to_string(want >> 20) + " MiB)");
      }
      CK(err);
    }
    st.chunk = next;
    st.have = want;
    st.used = 0;
  }
  void* p = st.chunk + st.used; st.used += bytes; return p;
}
template <class T> inline T* wpool(size_t n) {
  if (n > (SIZE_MAX - 255) / sizeof(T)) lfFailJob("BioEmu2: weight pool allocation size overflow");
  return static_cast<T*>(wpoolBytes(n * sizeof(T)));
}
inline size_t wpoolAllocBytesRaw(std::initializer_list<size_t> rawSizes) {
  const auto& st = wpoolStateShared();
  size_t used = st.used, have = st.have, alloc = 0;
  for (size_t raw : rawSizes) {
    if (raw == 0) continue;
    if (raw > SIZE_MAX - 255) return SIZE_MAX;
    const size_t bytes = ((raw + 255) / 256) * 256;
    if (used > have || bytes > have - used) {
      have = std::max<size_t>(bytes, (size_t)256 << 20);
      alloc = alloc > SIZE_MAX - have ? SIZE_MAX : alloc + have;
      used = 0;
    }
    used += bytes;
  }
  return alloc;
}
template <class T> inline size_t wpoolAllocBytes(std::initializer_list<size_t> counts) {
  const auto& st = wpoolStateShared();
  size_t used = st.used, have = st.have, alloc = 0;
  for (size_t n : counts) {
    if (n == 0) continue;
    if (n > (SIZE_MAX - 255) / sizeof(T)) return SIZE_MAX;
    const size_t bytes = ((n * sizeof(T) + 255) / 256) * 256;
    if (used > have || bytes > have - used) {
      have = std::max<size_t>(bytes, (size_t)256 << 20);
      alloc = alloc > SIZE_MAX - have ? SIZE_MAX : alloc + have;
      used = 0;
    }
    used += bytes;
  }
  return alloc;
}
template <class TH> inline std::map<const float*, TH*>& mirrors() { static std::map<const float*, TH*> m; return m; }
__global__ void be2ToHalfK(const float* __restrict__ x, half* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)y & 7) == 0)) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(x) + t);
      __half2 h0 = __floats2half2_rn(v.x, v.y);
      __half2 h1 = __floats2half2_rn(v.z, v.w);
      uint2 out;
      out.x = *reinterpret_cast<const unsigned*>(&h0);
      out.y = *reinterpret_cast<const unsigned*>(&h1);
      reinterpret_cast<uint2*>(y)[t] = out;
    }
    return;
  }
  if (t < n) y[t] = __float2half(x[t]);
}
#else
;
#endif
__global__ void toBf16K(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)y & 7) == 0)) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(x) + t);
      __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      uint2 out;
      out.x = *reinterpret_cast<const unsigned*>(&b0);
      out.y = *reinterpret_cast<const unsigned*>(&b1);
      reinterpret_cast<uint2*>(y)[t] = out;
    }
    return;
  }
  if (t < n) y[t] = __float2bfloat16(x[t]);
}
#else
;
#endif
template <class TH> inline const TH* halfMirror(const float* w, size_t n) {
  auto& m = mirrors<TH>();
  auto it = m.find(w);
  if (it != m.end()) return it->second;
  TH* h = wpool<TH>(n);
  size_t nt = ((n & 3) == 0 && (((uintptr_t)w & 15) == 0) && (((uintptr_t)h & 7) == 0)) ? (n >> 2) : n;
  if constexpr (std::is_same_v<TH, half>) be2ToHalfK<<<blocks(nt), 256, 0, STREAM>>>(w, h, n);
  else toBf16K<<<blocks(nt), 256, 0, STREAM>>>(w, h, n);
  return m[w] = h;
}
// Rule-1 NaN-safe helpers: IEEE-754 fmaxf/fminf return the finite operand on NaN.
__device__ __forceinline__ float clampHalf(float a) {
  return a < -65504.f ? -65504.f : (a > 65504.f ? 65504.f : a);
}
__device__ __forceinline__ float reluNan(float a) {
  return a <= 0.f ? 0.f : a;
}
template <class TH> __global__ void toHalfRowsK(const float* __restrict__ x, TH* __restrict__ y, size_t rows, int in, int ldx)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((in & 3) == 0 && (ldx & 3) == 0 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)y & 7) == 0)) {
    int in4 = in >> 2, ldx4 = ldx >> 2;
    size_t n4 = rows * (size_t)in4;
    if (t >= n4) return;
    size_t r; int c4;
    if ((in4 & (in4 - 1)) == 0) {
      c4 = (int)(t & (size_t)(in4 - 1));
      r = t >> (__ffs(in4) - 1);
    } else if (in4 == 192 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 192u; r = q; c4 = (int)(u - q * 192u);
    } else if (in4 == 224 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 224u; r = q; c4 = (int)(u - q * 224u);
    } else if (in4 == 96 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 96u; r = q; c4 = (int)(u - q * 96u);
    } else if (n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, ui = (unsigned)in4, q = u / ui; r = q; c4 = (int)(u - q * ui);
    } else {
      r = t / in4; c4 = (int)(t % in4);
    }
    float4 v = __ldg(reinterpret_cast<const float4*>(x) + r * ldx4 + c4);
    uint2 out;
    if constexpr (std::is_same_v<TH, half>) {
      __half2 h0 = __floats2half2_rn(clampHalf(v.x), clampHalf(v.y));
      __half2 h1 = __floats2half2_rn(clampHalf(v.z), clampHalf(v.w));
      out.x = *reinterpret_cast<const unsigned*>(&h0);
      out.y = *reinterpret_cast<const unsigned*>(&h1);
    } else {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      out.x = *reinterpret_cast<const unsigned*>(&b0);
      out.y = *reinterpret_cast<const unsigned*>(&b1);
    }
    reinterpret_cast<uint2*>(y)[t] = out;
    return;
  }
  if (t >= rows * in) return;
  const float v = x[(t / in) * ldx + t % in];
  // (saturated: a padding atom's state, which nothing reads, grows past f16 and would be inf)
  if constexpr (std::is_same_v<TH, half>) y[t] = __float2half(clampHalf(v)); else y[t] = __float2bfloat16(v);
}
#else
;
#endif
template <class TH> inline void toHalfRows(const float* X, TH* xh, size_t rows, int in, int ldx) {
  int lx = ldx ? ldx : in;
  size_t nt = ((in & 3) == 0 && (lx & 3) == 0 && (((uintptr_t)X & 15) == 0) && (((uintptr_t)xh & 7) == 0))
              ? rows * (size_t)(in >> 2) : rows * in;
  toHalfRowsK<TH><<<blocks(nt), 256, 0, STREAM>>>(X, xh, rows, in, lx);
}
// Y [rows][out] (ld ldy) = alpha X W^T + beta Y, X [rows][in] and W [out][in] in f16 / bf16, f32 accumulation, through
// cuBLASLt's own first pick for the shape: on the A100 cublasGemmEx's default is 1.11-1.23x slower on the sampler's
// f16-output GEMMs (3,072 x 1,305 x 768 44.2 against 38.0 us; 3,584 x 1,829 x 768 60.0 against 48.6) and level elsewhere.
// No timing, so the choice - and a seed's fold - is the same in every process. The plan is keyed on the operands'
// alignment too: the heuristic is told it, so a row-offset pointer never gets a kernel that wants 16 bytes.
inline void gemmTN(const void* Wh, const void* Xh, cudaDataType t, void* Y, cudaDataType ty, size_t rows, int in, int out,
                   float alpha, float beta, int ldy, int lda = 0, int ldb = 0) {
  if (!lda) lda = in;
  if (!ldb) ldb = in;
  if (!LT) CB(cublasLtCreate(&LT));
  auto al = [](const void* q) { const uintptr_t a = (uintptr_t)q; return (uint32_t)(a & 15 ? (a & 7 ? (a & 3 ? (a & 1 ? 1 : 2) : 4) : 8) : 16); };
  const uint32_t aA = al(Wh), aB = al(Xh), aC = al(Y);
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; };
  static std::map<std::tuple<size_t, int, int, int, int, int, int, int, uint32_t, uint32_t, uint32_t>, Plan> plans;
  auto key = std::make_tuple(rows, in, out, (int)t, (int)ty, ldy, lda, ldb, aA, aB, aC);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan p{};
    CB(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatrixLayoutCreate(&p.a, t, in, out, lda));
    CB(cublasLtMatrixLayoutCreate(&p.b, t, in, (uint64_t)rows, ldb));
    CB(cublasLtMatrixLayoutCreate(&p.c, ty, out, (uint64_t)rows, ldy));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aA, sizeof(aA)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &aB, sizeof(aB)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &aC, sizeof(aC)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &aC, sizeof(aC)));
    cublasLtMatmulHeuristicResult_t res[1]; int got = 0;
    CB(cublasLtMatmulAlgoGetHeuristic(LT, p.op, p.a, p.b, p.c, p.c, pref, 1, res, &got));
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (got == 0) { fprintf(stderr, "no cuBLASLt algorithm for %zu x %d x %d\n", rows, in, out); lfExit(1); }
    p.algo = res[0].algo;
    it = plans.emplace(key, p).first;
  }
  Plan& p = it->second;
  CB(cublasLtMatmul(LT, p.op, &alpha, Wh, p.a, Xh, p.b, &beta, Y, p.c, Y, p.c, &p.algo, nullptr, 0, STREAM));
}
template <class TH> inline void linearHalf(const float* X, const float* Wt, float* Y, size_t rows, int in, int out,
                                           float beta, int ldx, int ldy, float alpha) {
  const TH* wh = halfMirror<TH>(Wt, (size_t)in * out);
  TH* xh = scratch<TH>(std::is_same_v<TH, half> ? "be2.gemm.xh" : "be2.gemm.xb", rows * in);
  toHalfRows<TH>(X, xh, rows, in, ldx);
  const cudaDataType t = std::is_same_v<TH, half> ? CUDA_R_16F : CUDA_R_16BF;
  gemmTN(wh, xh, t, Y, CUDA_R_32F, rows, in, out, alpha, beta, ldy ? ldy : out);
}
inline void linear(const float* X, const float* Wt, float* Y, size_t rows, int in, int out, float beta = 0.f,
                   int ldx = 0, int ldy = 0, float alpha = 1.f, bool wide = false) {
  if (GEMM_HALF && in >= 16 && out >= 16) {
    if (wide && ccMajor() >= 8) linearHalf<__nv_bfloat16>(X, Wt, Y, rows, in, out, beta, ldx, ldy, alpha);
    else if (!wide) linearHalf<half>(X, Wt, Y, rows, in, out, beta, ldx, ldy, alpha);
    else CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)rows, in, &alpha, Wt, in, X, ldx ? ldx : in, &beta, Y, ldy ? ldy : out));
    return;
  }
  CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)rows, in, &alpha, Wt, in, X, ldx ? ldx : in, &beta, Y,
                 ldy ? ldy : out));
}
// ...from an input already in f16 / bf16 (written so by the kernel that made it: lnTo, adaLn, sigmoidMulToK,
// swigluInterleaved8K / swigluToK), so no conversion pass runs between
template <class TH, class TY = float>
inline void linearPre(const TH* Xh, const TH* Wh, TY* Y, size_t rows, int in, int out,
                      float beta = 0.f, int ldy = 0, float alpha = 1.f) {
  const cudaDataType t = std::is_same_v<TH, half> ? CUDA_R_16F : CUDA_R_16BF;
  const cudaDataType ty = std::is_same_v<TY, float> ? CUDA_R_32F : (std::is_same_v<TY, half> ? CUDA_R_16F : CUDA_R_16BF);
  gemmTN(Wh, Xh, t, Y, ty, rows, in, out, alpha, beta, ldy ? ldy : out);
}
template <class TH>
inline void linearBatchPre(const TH* Xh, long long strideX, const TH* Wh, long long strideW,
                           float* Y, long long strideY, size_t rows, int in, int out, int batch) {
  const float alpha = 1.f, beta = 0.f;
  const cudaDataType t = std::is_same_v<TH, half> ? CUDA_R_16F : CUDA_R_16BF;
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)rows, in, &alpha,
                                Wh, t, in, strideW, Xh, t, in, strideX,
                                &beta, Y, CUDA_R_32F, out, strideY, batch,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#ifndef LF_BE2_COND_BIAS_FUSE
#define LF_BE2_COND_BIAS_FUSE 0
#endif
#if LF_BE2_COND_BIAS_FUSE != 0 && LF_BE2_COND_BIAS_FUSE != 1
#error "LF_BE2_COND_BIAS_FUSE must be 0 or 1"
#endif
// Strided-batched FP16/BF16 GEMM into FP32 with fused per-batch FP32 bias epilogue (cuBLASLt).
// Eliminates the separate biasBatchRowsK read+write pass over condA/condT/cqc/csc (~101 GB HBM traffic at T=400).
template <class TH>
inline bool linearBatchPreBias(const TH* Xh, long long strideX, const TH* Wh, long long strideW,
                               const float* bias, float* Y, long long strideY,
                               size_t rows, int in, int out, int batch) {
#if LF_BE2_COND_BIAS_FUSE && (!defined(CUDART_VERSION) || CUDART_VERSION >= 11050)
  if (!bias || batch <= 0 || rows == 0 || in <= 0 || out <= 0) return false;
  if (!LT) CB(cublasLtCreate(&LT));
  auto al = [](const void* q) {
    const uintptr_t a = (uintptr_t)q;
    return (uint32_t)(a & 15 ? (a & 7 ? (a & 3 ? (a & 1 ? 1 : 2) : 4) : 8) : 16);
  };
  const cudaDataType t = std::is_same_v<TH, half> ? CUDA_R_16F : CUDA_R_16BF;
  const uint32_t aA = al(Wh), aB = al(Xh), aC = al(Y), aBias = al(bias);
  struct Plan {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulAlgo_t algo;
    bool ok;
  };
  static std::map<std::tuple<size_t, int, int, int, int, long long, long long, long long,
                             uint32_t, uint32_t, uint32_t, uint32_t>, Plan> plans;
  const auto key = std::make_tuple(rows, in, out, (int)t, batch, strideX, strideW, strideY, aA, aB, aC, aBias);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan p{};
    CB(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
    const cudaDataType bt = CUDA_R_32F;
    const int64_t bStride = (int64_t)out;
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE, &bStride, sizeof(bStride)));
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    CB(cublasLtMatrixLayoutCreate(&p.a, t, in, out, in));
    CB(cublasLtMatrixLayoutCreate(&p.b, t, in, (uint64_t)rows, in));
    CB(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, out, (uint64_t)rows, out));
    const int32_t bc = batch;
    const int64_t sa = (int64_t)strideW, sb = (int64_t)strideX, sc = (int64_t)strideY;
    CB(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
    CB(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
    CB(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
    CB(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa)));
    CB(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)));
    CB(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)));
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;
    uint32_t noRed = CUBLASLT_REDUCTION_SCHEME_NONE;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &noRed, sizeof(noRed)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &aA, sizeof(aA)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &aB, sizeof(aB)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &aC, sizeof(aC)));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &aC, sizeof(aC)));
    cublasLtMatmulHeuristicResult_t res[1];
    int got = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(LT, p.op, p.a, p.b, p.c, p.c, pref, 1, res, &got);
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (hs == CUBLAS_STATUS_SUCCESS && got > 0) {
      p.algo = res[0].algo;
      p.ok = true;
    } else {
      CB(cublasLtMatrixLayoutDestroy(p.a));
      CB(cublasLtMatrixLayoutDestroy(p.b));
      CB(cublasLtMatrixLayoutDestroy(p.c));
      CB(cublasLtMatmulDescDestroy(p.op));
      p = {};
    }
    it = plans.emplace(key, p).first;
  }
  Plan& p = it->second;
  if (!p.ok) return false;
  CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  const float alpha = 1.f, beta = 0.f;
  CB(cublasLtMatmul(LT, p.op, &alpha, Wh, p.a, Xh, p.b, &beta, Y, p.c, Y, p.c, &p.algo, nullptr, 0, STREAM));
  return true;
#else
  (void)Xh; (void)strideX; (void)Wh; (void)strideW; (void)bias; (void)Y; (void)strideY;
  (void)rows; (void)in; (void)out; (void)batch;
  return false;
#endif
}
inline void linearBatch(const float* X, long long strideX, const float* Wt, long long strideW,
                        float* Y, long long strideY, size_t rows, int in, int out, int batch) {
  const float alpha = 1.f, beta = 0.f;
  CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)rows, in, &alpha,
                               Wt, in, strideW, X, in, strideX, &beta, Y, out, strideY, batch));
}
// two torch-layout weights stacked as one: [W1; W2] (rows), its mirror - fc1|fc2 or proj_qkv|proj_g as one GEMM
template <class TH> inline std::map<const float*, TH*>& stackedMirrors2() { static std::map<const float*, TH*> m; return m; }
template <class TH> inline const TH* stackedMirror2(const float* w1, size_t n1, const float* w2, size_t n2) {
  auto& m = stackedMirrors2<TH>();
  auto it = m.find(w1);
  if (it != m.end()) return it->second;
  TH* h = wpool<TH>(n1 + n2);
  if constexpr (std::is_same_v<TH, float>) {
    CK(cudaMemcpyAsync(h, w1, n1 * 4, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(h + n1, w2, n2 * 4, cudaMemcpyDeviceToDevice, STREAM));
  } else {
    size_t nt1 = ((n1 & 3) == 0 && (((uintptr_t)w1 & 15) == 0) && (((uintptr_t)h & 7) == 0)) ? (n1 >> 2) : n1;
    size_t nt2 = ((n2 & 3) == 0 && (((uintptr_t)w2 & 15) == 0) && (((uintptr_t)(h + n1) & 7) == 0)) ? (n2 >> 2) : n2;
    if constexpr (std::is_same_v<TH, half>) { be2ToHalfK<<<blocks(nt1), 256, 0, STREAM>>>(w1, h, n1); be2ToHalfK<<<blocks(nt2), 256, 0, STREAM>>>(w2, h + n1, n2); }
    else { toBf16K<<<blocks(nt1), 256, 0, STREAM>>>(w1, h, n1); toBf16K<<<blocks(nt2), 256, 0, STREAM>>>(w2, h + n1, n2); }
  }
  return m[w1] = h;
}
template <class TH> inline const TH* stackedMirror(const float* w1, const float* w2, size_t n) {
  return stackedMirror2<TH>(w1, n, w2, n);
}
template <class TH> __device__ __forceinline__ TH toH(float v) {
  if constexpr (std::is_same_v<TH, half>) return __float2half(clampHalf(v));
  else return __float2bfloat16(v);
}
template <class TY> __device__ __forceinline__ void storeVec4(TY* dst, size_t c4, float o0, float o1, float o2, float o3) {
  if constexpr (std::is_same_v<TY, float>) {
    reinterpret_cast<float4*>(dst)[c4] = make_float4(o0, o1, o2, o3);
  } else if constexpr (std::is_same_v<TY, half>) {
    __half2 h0 = __floats2half2_rn(clampHalf(o0), clampHalf(o1));
    __half2 h1 = __floats2half2_rn(clampHalf(o2), clampHalf(o3));
    uint2 u;
    u.x = *reinterpret_cast<const unsigned*>(&h0);
    u.y = *reinterpret_cast<const unsigned*>(&h1);
    reinterpret_cast<uint2*>(dst)[c4] = u;
  } else {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(o0, o1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(o2, o3);
    uint2 u;
    u.x = *reinterpret_cast<const unsigned*>(&b0);
    u.y = *reinterpret_cast<const unsigned*>(&b1);
    reinterpret_cast<uint2*>(dst)[c4] = u;
  }
}

// ---------------------------------------------------------------- elementwise
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float fastSigm(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  return sigm(x);      // (Volta: no tanh.approx)
#else
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * t + 0.5f;
#endif
}
__device__ __forceinline__ float fastSiluF(float x) { return x * fastSigm(x); }
// LayerNorm into f16/f32 (scale/offset may be null), with optional fused SiLU, a warp a row
template <class TH, bool APPLY_SILU = false>
__global__ void lnToK(const float* __restrict__ x, TH* __restrict__ y, size_t rows, int C,
                      const float* __restrict__ scale, const float* __restrict__ offset, int ldx)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * ldx;
  float s = 0; for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) {
    float n = (xr[c] - mean) * inv;
    if (scale) n *= scale[c];
    if (offset) n += offset[c];
    if constexpr (APPLY_SILU) n = siluF(n);
    if constexpr (std::is_same_v<TH, float>) y[row * C + c] = n;
    else y[row * C + c] = toH<TH>(n);
  }
}
#else
;
#endif
template <class TH, int K, bool APPLY_SILU = false>
__global__ void __launch_bounds__(256, (K <= 16 ? 4 : 2))
lnToRegK(const float* __restrict__ x, TH* __restrict__ y, size_t rows,
         const float* __restrict__ scale, const float* __restrict__ offset, int ldx)
#if LF_OWN(2)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  constexpr int C = K * 32;
  const float* xr = x + row * ldx;
  float xv[K];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    float v = __ldg(xr + k * 32 + lane);
    xv[k] = v;
    s += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, var = 0.f;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    float d = xv[k] - mean;
    var += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  float inv = rsqrtf(var / C + 1e-5f);
  TH* yr = y + row * C;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    int c = k * 32 + lane;
    float n = (xv[k] - mean) * inv;
    if (scale) n *= __ldg(scale + c);
    if (offset) n += __ldg(offset + c);
    if constexpr (APPLY_SILU) n = siluF(n);
    if constexpr (std::is_same_v<TH, float>) yr[c] = n;
    else yr[c] = toH<TH>(n);
  }
}
#else
;
#endif
// Across all layers l = 0..layers-1 for one conditioning stream (atom, tok, q_coup, or s_coup), C = 768:
// writes SiLU(LN(cnd)) into a single-stream buffer (4x smaller than holding all 4 streams at once; bit-exact).
template <class TH>
__global__ void __launch_bounds__(256, 2)
lnToCond1K(const float* __restrict__ cnd, TH* __restrict__ y, int T, int rows,
           const float* __restrict__ scale, const float* __restrict__ offset, bool skipPad)
#if LF_OWN(0)
{
  int row = (int)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  int l = (int)blockIdx.y;
  if (row >= rows) return;
  if (skipPad && (row % (T + 1)) >= T) return;
  constexpr int K4 = 6, C = 768;
  const float4* xr4 = reinterpret_cast<const float4*>(cnd + (size_t)row * C);
  float4 xv[K4];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    float4 v = __ldg(xr4 + k * 32 + lane);
    xv[k] = v;
    s += (v.x + v.y) + (v.z + v.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, var = 0.f;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    float dx = xv[k].x - mean, dy = xv[k].y - mean, dz = xv[k].z - mean, dw = xv[k].w - mean;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  float inv = rsqrtf(var / C + 1e-5f);
  const float4* sc4 = reinterpret_cast<const float4*>(scale + (size_t)l * C);
  const float4* of4 = offset ? reinterpret_cast<const float4*>(offset + (size_t)l * C) : nullptr;
  TH* yr = y + ((size_t)l * (size_t)rows + (size_t)row) * C;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    float4 nv = make_float4((xv[k].x - mean) * inv, (xv[k].y - mean) * inv,
                            (xv[k].z - mean) * inv, (xv[k].w - mean) * inv);
    int c4 = k * 32 + lane;
    float4 sv = __ldg(sc4 + c4);
    float4 ov = of4 ? __ldg(of4 + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
    storeVec4<TH>(yr, c4,
                  siluF(nv.x * sv.x + ov.x),
                  siluF(nv.y * sv.y + ov.y),
                  siluF(nv.z * sv.z + ov.z),
                  siluF(nv.w * sv.w + ov.w));
  }
}
#else
;
#endif
template <class TH, bool APPLY_SILU = false>
inline void lnTo(const float* x, TH* y, size_t rows, int C, const float* scale, const float* offset, int ldx = 0) {
  int lx = ldx ? ldx : C;
  unsigned g = (unsigned)((rows + 7) / 8);
  if (C == 128) { lnToRegK<TH, 4, APPLY_SILU><<<g, 256, 0, STREAM>>>(x, y, rows, scale, offset, lx); return; }
  if (C == 256) { lnToRegK<TH, 8, APPLY_SILU><<<g, 256, 0, STREAM>>>(x, y, rows, scale, offset, lx); return; }
  if (C == 384) { lnToRegK<TH, 12, APPLY_SILU><<<g, 256, 0, STREAM>>>(x, y, rows, scale, offset, lx); return; }
  if (C == 512) { lnToRegK<TH, 16, APPLY_SILU><<<g, 256, 0, STREAM>>>(x, y, rows, scale, offset, lx); return; }
  if (C == 768) { lnToRegK<TH, 24, APPLY_SILU><<<g, 256, 0, STREAM>>>(x, y, rows, scale, offset, lx); return; }
  if (C == 896) { lnToRegK<TH, 28, APPLY_SILU><<<g, 256, 0, STREAM>>>(x, y, rows, scale, offset, lx); return; }
  lnToK<TH, APPLY_SILU><<<g, 256, 0, STREAM>>>(x, y, rows, C, scale, offset, lx);
}
// the SwiGLU's product from fc1|fc2's [rows, 2I] f16 output, into fc3's f16 (/64) or bf16 input.
// When fc1 and fc2 rows are interleaved in groups of 4 rows in w12 (interleavedSwigluMirror),
// each pair of uint4s (16 halfs) in h12 holds [a0..a3, b0..b3, a4..a7, b4..b7], so swigluInterleaved8K
// is a flat 1D stream kernel with zero row/col division or modulo.
__global__ void interleave4ToHalfK(const float* __restrict__ w1, const float* __restrict__ w2,
                                   half* __restrict__ out, size_t groups, int C)
#if LF_OWN(0)
{
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = groups * 2 * (size_t)C;
  if (idx >= total) return;
  size_t g2 = idx / (size_t)C;
  int c4 = (int)(idx - g2 * (size_t)C);
  size_t g = g2 >> 1;
  const float* src = (g2 & 1) ? w2 : w1;
  float4 v = __ldg(reinterpret_cast<const float4*>(src) + g * (size_t)C + c4);
  __half2 h0 = __floats2half2_rn(v.x, v.y);
  __half2 h1 = __floats2half2_rn(v.z, v.w);
  uint2 u;
  u.x = *reinterpret_cast<const unsigned*>(&h0);
  u.y = *reinterpret_cast<const unsigned*>(&h1);
  reinterpret_cast<uint2*>(out)[idx] = u;
}
#else
;
#endif
inline std::map<const float*, half*>& interleavedSwigluMirrors() { static std::map<const float*, half*> m; return m; }
inline const half* interleavedSwigluMirror(const float* w1, const float* w2, int I, int C) {
  auto& m = interleavedSwigluMirrors();
  auto it = m.find(w1);
  if (it != m.end()) return it->second;
  size_t n = (size_t)I * C;
  half* h = wpool<half>(2 * n);
  size_t groups = (size_t)(I >> 2);
  size_t totalVec4 = groups * 2 * (size_t)C;
  interleave4ToHalfK<<<blocks(totalVec4), 256, 0, STREAM>>>(w1, w2, h, groups, C);
  return m[w1] = h;
}
__global__ void swigluInterleaved8K(const uint4* __restrict__ h12, uint4* __restrict__ g, size_t n8)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n8) return;
  constexpr float invS = 1.f / 64.f;
  uint4 u0 = __ldg(h12 + 2 * t);
  uint4 u1 = __ldg(h12 + 2 * t + 1);
  float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
  float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
  float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
  float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
  float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
  float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
  float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
  float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
  __half2 o0 = __floats2half2_rn(fastSiluF(a0.x) * (b0.x * invS), fastSiluF(a0.y) * (b0.y * invS));
  __half2 o1 = __floats2half2_rn(fastSiluF(a1.x) * (b1.x * invS), fastSiluF(a1.y) * (b1.y * invS));
  __half2 o2 = __floats2half2_rn(fastSiluF(a2.x) * (b2.x * invS), fastSiluF(a2.y) * (b2.y * invS));
  __half2 o3 = __floats2half2_rn(fastSiluF(a3.x) * (b3.x * invS), fastSiluF(a3.y) * (b3.y * invS));
  uint4 out;
  out.x = *reinterpret_cast<const unsigned*>(&o0);
  out.y = *reinterpret_cast<const unsigned*>(&o1);
  out.z = *reinterpret_cast<const unsigned*>(&o2);
  out.w = *reinterpret_cast<const unsigned*>(&o3);
  g[t] = out;
}
#else
;
#endif
__global__ void swigluToK(const half* __restrict__ h12, __nv_bfloat16* __restrict__ g, size_t rows, int I)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((I & 7) == 0 && (((uintptr_t)h12 | (uintptr_t)g) & 15) == 0) {
    int i8 = I >> 3;
    size_t n8 = rows * (size_t)i8;
    if (t >= n8) return;
    size_t r; int c8;
    if ((i8 & (i8 - 1)) == 0) {
      c8 = (int)(t & (size_t)(i8 - 1));
      r = t >> (__ffs(i8) - 1);
    } else if (i8 == 384 && n8 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 384u; r = q; c8 = (int)(u - q * 384u);
    } else if (i8 == 336 && n8 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 336u; r = q; c8 = (int)(u - q * 336u);
    } else if (i8 == 192 && n8 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 192u; r = q; c8 = (int)(u - q * 192u);
    } else if (n8 <= UINT32_MAX) {
      unsigned u = (unsigned)t, ui = (unsigned)i8, q = u / ui; r = q; c8 = (int)(u - q * ui);
    } else {
      r = t / i8; c8 = (int)(t % i8);
    }
    const uint4* hr = reinterpret_cast<const uint4*>(h12 + r * 2 * I);
    uint4 a4 = __ldg(hr + c8), b4 = __ldg(hr + i8 + c8);
    float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&a4.x));
    float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&a4.y));
    float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&a4.z));
    float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&a4.w));
    float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&b4.x));
    float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&b4.y));
    float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&b4.z));
    float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&b4.w));
    __nv_bfloat162 o0 = __floats2bfloat162_rn(siluF(a0.x) * b0.x, siluF(a0.y) * b0.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(siluF(a1.x) * b1.x, siluF(a1.y) * b1.y);
    __nv_bfloat162 o2 = __floats2bfloat162_rn(siluF(a2.x) * b2.x, siluF(a2.y) * b2.y);
    __nv_bfloat162 o3 = __floats2bfloat162_rn(siluF(a3.x) * b3.x, siluF(a3.y) * b3.y);
    uint4 out;
    out.x = *reinterpret_cast<const unsigned*>(&o0);
    out.y = *reinterpret_cast<const unsigned*>(&o1);
    out.z = *reinterpret_cast<const unsigned*>(&o2);
    out.w = *reinterpret_cast<const unsigned*>(&o3);
    reinterpret_cast<uint4*>(g)[t] = out;
    return;
  }
  if ((I & 3) == 0 && (((uintptr_t)h12 | (uintptr_t)g) & 7) == 0) {
    int i4 = I >> 2;
    size_t n4 = rows * (size_t)i4;
    if (t >= n4) return;
    size_t r; int c4;
    if ((i4 & (i4 - 1)) == 0) {
      c4 = (int)(t & (size_t)(i4 - 1));
      r = t >> (__ffs(i4) - 1);
    } else if (i4 == 768 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 768u; r = q; c4 = (int)(u - q * 768u);
    } else if (i4 == 672 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 672u; r = q; c4 = (int)(u - q * 672u);
    } else if (i4 == 384 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 384u; r = q; c4 = (int)(u - q * 384u);
    } else if (n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, ui = (unsigned)i4, q = u / ui; r = q; c4 = (int)(u - q * ui);
    } else {
      r = t / i4; c4 = (int)(t % i4);
    }
    const uint2* hr = reinterpret_cast<const uint2*>(h12 + r * 2 * I);
    uint2 a2 = __ldg(hr + c4), b2 = __ldg(hr + i4 + c4);
    float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&a2.x));
    float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&a2.y));
    float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&b2.x));
    float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&b2.y));
    __nv_bfloat162 o0 = __floats2bfloat162_rn(siluF(a0.x) * b0.x, siluF(a0.y) * b0.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(siluF(a1.x) * b1.x, siluF(a1.y) * b1.y);
    uint2 out;
    out.x = *reinterpret_cast<const unsigned*>(&o0);
    out.y = *reinterpret_cast<const unsigned*>(&o1);
    reinterpret_cast<uint2*>(g)[t] = out;
    return;
  }
  if (t >= rows * I) return;
  size_t r = t / I; int c = (int)(t % I);
  g[t] = __float2bfloat16(siluF(__half2float(h12[r * 2 * I + c])) * __half2float(h12[r * 2 * I + I + c]));
}
#else
;
#endif
// y = h sigmoid(g), into f16
__global__ void sigmoidMulToK(const float* __restrict__ h, const float* __restrict__ g, half* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)h | (uintptr_t)g) & 15) == 0 && (((uintptr_t)y & 7) == 0)) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 hv = __ldg(reinterpret_cast<const float4*>(h) + t);
      float4 gv = __ldg(reinterpret_cast<const float4*>(g) + t);
      storeVec4<half>(y, t,
                      hv.x / (1.f + expf(-gv.x)), hv.y / (1.f + expf(-gv.y)),
                      hv.z / (1.f + expf(-gv.z)), hv.w / (1.f + expf(-gv.w)));
    }
    return;
  }
  if (t < n) y[t] = toH<half>(h[t] / (1.f + expf(-g[t])));
}
#else
;
#endif
__global__ void biasRowsK(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C, int ld)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ld & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0) {
    int c4 = C >> 2, ld4 = ld >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t >= n4) return;
    size_t r; int col4;
    if ((c4 & (c4 - 1)) == 0) {
      col4 = (int)(t & (size_t)(c4 - 1));
      r = t >> (__ffs(c4) - 1);
    } else if (c4 == 192 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 192u; r = q; col4 = (int)(u - q * 192u);
    } else if (c4 == 1152 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 1152u; r = q; col4 = (int)(u - q * 1152u);
    } else if (c4 == 480 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 480u; r = q; col4 = (int)(u - q * 480u);
    } else if (c4 == 640 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 640u; r = q; col4 = (int)(u - q * 640u);
    } else if (n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, uc = (unsigned)c4, q = u / uc; r = q; col4 = (int)(u - q * uc);
    } else {
      r = t / c4; col4 = (int)(t % c4);
    }
    float4* yp = reinterpret_cast<float4*>(y) + r * ld4 + col4;
    float4 yv = *yp, bv = __ldg(reinterpret_cast<const float4*>(b) + col4);
    *yp = make_float4(yv.x + bv.x, yv.y + bv.y, yv.z + bv.z, yv.w + bv.w);
    return;
  }
  if (t >= rows * C) return;
  y[(t / C) * ld + t % C] += b[t % C];
}
#else
;
#endif
inline void addBiasRows(float* y, const float* b, size_t rows, int C, int ld = 0) {
  int l = ld ? ld : C;
  size_t nt = ((C & 3) == 0 && (l & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0)
              ? rows * (size_t)(C >> 2) : rows * C;
  biasRowsK<<<blocks(nt), 256, 0, STREAM>>>(y, b, rows, C, l);
}
__global__ void biasBatchRowsK(float* __restrict__ y, const float* __restrict__ b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int l = (int)blockIdx.y;
  if ((C & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t >= n4) return;
    int col4;
    if (c4 == 192 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t; col4 = (int)(u - (u / 192u) * 192u);
    } else if (c4 == 1152 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t; col4 = (int)(u - (u / 1152u) * 1152u);
    } else if (c4 == 480 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t; col4 = (int)(u - (u / 480u) * 480u);
    } else if (c4 == 640 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t; col4 = (int)(u - (u / 640u) * 640u);
    } else {
      col4 = (int)(t % (size_t)c4);
    }
    float4* yp = reinterpret_cast<float4*>(y) + (size_t)l * n4 + t;
    float4 yv = *yp;
    float4 bv = __ldg(reinterpret_cast<const float4*>(b) + (size_t)l * c4 + col4);
    *yp = make_float4(yv.x + bv.x, yv.y + bv.y, yv.z + bv.z, yv.w + bv.w);
    return;
  }
  if (t >= rows * C) return;
  y[((size_t)l * rows + t / C) * C + (t % C)] += b[(size_t)l * C + (t % C)];
}
#else
;
#endif
inline void addBiasBatchRows(float* y, const float* b, size_t rows, int C, int layers) {
  if (!b) return;
  size_t nt = ((C & 3) == 0 && (((uintptr_t)y | (uintptr_t)b) & 15) == 0) ? rows * (size_t)(C >> 2) : rows * C;
  biasBatchRowsK<<<dim3(blocks(nt), (unsigned)layers), 256, 0, STREAM>>>(y, b, rows, C);
}
__global__ void siluK(const float* __restrict__ x, float* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)x | (uintptr_t)y) & 15) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = reinterpret_cast<const float4*>(x)[t];
      reinterpret_cast<float4*>(y)[t] = make_float4(siluF(v.x), siluF(v.y), siluF(v.z), siluF(v.w));
    }
    return;
  }
  if (t < n) y[t] = siluF(x[t]);
}
#else
;
#endif
__global__ void reluK(const float* __restrict__ x, float* __restrict__ y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)x | (uintptr_t)y) & 15) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 v = reinterpret_cast<const float4*>(x)[t];
      reinterpret_cast<float4*>(y)[t] = make_float4(reluNan(v.x), reluNan(v.y), reluNan(v.z), reluNan(v.w));
    }
    return;
  }
  if (t < n) y[t] = reluNan(x[t]);
}
#else
;
#endif
// g = silu(h1) * h2 (two separate projections, fc1 and fc2)
// g may replace h1. The second projection has its own storage.
__global__ void siluMulK(const float* h1, const float* __restrict__ h2, float* g, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)h1 | (uintptr_t)h2 | (uintptr_t)g) & 15) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 a = reinterpret_cast<const float4*>(h1)[t];
      float4 b = __ldg(reinterpret_cast<const float4*>(h2) + t);
      reinterpret_cast<float4*>(g)[t] = make_float4(siluF(a.x) * b.x, siluF(a.y) * b.y, siluF(a.z) * b.z, siluF(a.w) * b.w);
    }
    return;
  }
  if (t < n) g[t] = siluF(h1[t]) * h2[t];
}
#else
;
#endif
// x[r, c] += gate[map(r) * ldg + c] * h[r, c]   (map null: the identity)
__global__ void gatedAddK(float* __restrict__ x, const float* __restrict__ h, const float* __restrict__ gate,
                          size_t rows, int C, int ldg, const int* __restrict__ map = nullptr)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ldg & 3) == 0 && (((uintptr_t)x | (uintptr_t)h | (uintptr_t)gate) & 15) == 0) {
    int c4 = C >> 2, ldg4 = ldg >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t >= n4) return;
    size_t r; int col4;
    if ((c4 & (c4 - 1)) == 0) {
      col4 = (int)(t & (size_t)(c4 - 1));
      r = t >> (__ffs(c4) - 1);
    } else if (c4 == 192 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 192u; r = q; col4 = (int)(u - q * 192u);
    } else if (n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, uc = (unsigned)c4, q = u / uc; r = q; col4 = (int)(u - q * uc);
    } else {
      r = t / c4; col4 = (int)(t % c4);
    }
    size_t gr = map ? (size_t)__ldg(map + r) : r;
    float4 xv = reinterpret_cast<const float4*>(x)[t];
    float4 hv = __ldg(reinterpret_cast<const float4*>(h) + t);
    float4 gv = __ldg(reinterpret_cast<const float4*>(gate) + gr * ldg4 + col4);
    reinterpret_cast<float4*>(x)[t] = make_float4(xv.x + gv.x * hv.x, xv.y + gv.y * hv.y, xv.z + gv.z * hv.z, xv.w + gv.w * hv.w);
    return;
  }
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C);
  size_t g = map ? (size_t)map[r] : r;
  x[t] += gate[g * ldg + c] * h[t];
}
#else
;
#endif
inline void gatedAdd(float* x, const float* h, const float* gate, size_t rows, int C, int ldg, const int* map) {
  size_t nt = ((C & 3) == 0 && (ldg & 3) == 0 && (((uintptr_t)x | (uintptr_t)h | (uintptr_t)gate) & 15) == 0)
              ? rows * (size_t)(C >> 2) : rows * C;
  gatedAddK<<<blocks(nt), 256, 0, STREAM>>>(x, h, gate, rows, C, ldg, map);
}
// y = h * sigmoid(g), elementwise
// The trunk and the float token attention both use y == h.
__global__ void sigmoidMulK(const float* h, const float* __restrict__ g, float* y, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (((uintptr_t)h | (uintptr_t)g | (uintptr_t)y) & 15) == 0) {
    size_t n4 = n >> 2;
    if (t < n4) {
      float4 hv = reinterpret_cast<const float4*>(h)[t];
      float4 gv = __ldg(reinterpret_cast<const float4*>(g) + t);
      reinterpret_cast<float4*>(y)[t] = make_float4(hv.x * sigm(gv.x), hv.y * sigm(gv.y), hv.z * sigm(gv.z), hv.w * sigm(gv.w));
    }
    return;
  }
  if (t < n) y[t] = h[t] * sigm(g[t]);
}
#else
;
#endif
// adaLN: y = LN(x) (1 + alpha) + beta, alpha and beta rows of a wider conditioning tensor (stride ldc), x's own
// stride ldx; a warp a row
template <class TY>
__global__ void adaLnK(const float* x, TY* y, size_t rows, int C, int ldx, const float* alpha, const float* beta,
                       int ldc, float scale, const int* map)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + row * ldx;
  float s = 0; for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  const size_t cr = map ? (size_t)map[row] : row;
  for (int c = lane; c < C; c += 32) {
    const float v2 = scale * ((xr[c] - mean) * inv * (1.f + alpha[cr * ldc + c]) + beta[cr * ldc + c]);
    if constexpr (std::is_same_v<TY, float>) y[row * C + c] = v2; else y[row * C + c] = toH<TY>(v2);
  }
}
#else
;
#endif
template <class TY, int K, bool GATED = false>
__global__ void __launch_bounds__(128, (K <= 16 ? 8 : 4))
adaLnRegK(float* __restrict__ x, TY* __restrict__ y, size_t rows, int ldx,
          const float* __restrict__ alpha, const float* __restrict__ beta, int ldc,
          float scale, const int* __restrict__ map,
          const float* __restrict__ h = nullptr, const float* __restrict__ gate = nullptr, int ldg = 0,
          const StepParamsDev* __restrict__ stepP = nullptr, int stepLayer = 0,
          size_t condStride = 0, size_t gateStride = 0)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
#if LF_BE2_SAMPLER_GRAPH
  if (stepP) {
    const size_t lb = (size_t)stepLayer * (size_t)stepP->stepBatch + (size_t)stepP->stepIdx;
    alpha += lb * condStride;
    beta  += lb * condStride;
    if constexpr (GATED) {
      if (gateStride) {
        const size_t lbPrev = (size_t)(stepLayer - 1) * (size_t)stepP->stepBatch + (size_t)stepP->stepIdx;
        gate += lbPrev * gateStride;
      } else {
        gate += lb * condStride;
      }
    }
  }
#else
  (void)stepP; (void)stepLayer; (void)condStride; (void)gateStride;
#endif
  constexpr int C = K * 32, K4 = K / 4;
  const size_t cr = map ? (size_t)__ldg(map + row) : row;
  float4* xr4 = reinterpret_cast<float4*>(x + row * ldx);
  const float4* hr4 = GATED ? reinterpret_cast<const float4*>(h + row * C) : nullptr;
  const float4* gr4 = GATED ? reinterpret_cast<const float4*>(gate + cr * (ldg ? ldg : ldc)) : nullptr;
  float4 xv[K4];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    int c4 = k * 32 + lane;
    float4 v = GATED ? xr4[c4] : __ldg(xr4 + c4);
    if constexpr (GATED) {
      float4 gv = __ldg(gr4 + c4);
      float4 hv = __ldg(hr4 + c4);
      v.x += gv.x * hv.x;
      v.y += gv.y * hv.y;
      v.z += gv.z * hv.z;
      v.w += gv.w * hv.w;
      xr4[c4] = v;
    }
    xv[k] = v;
    s += (v.x + v.y) + (v.z + v.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, var = 0.f;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    float dx = xv[k].x - mean, dy = xv[k].y - mean, dz = xv[k].z - mean, dw = xv[k].w - mean;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  float inv = rsqrtf(var / C + 1e-5f);
  const float4* ar4 = reinterpret_cast<const float4*>(alpha + cr * ldc);
  const float4* br4 = reinterpret_cast<const float4*>(beta + cr * ldc);
  TY* yr = y + row * C;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    int c4 = k * 32 + lane;
    float4 av = __ldg(ar4 + c4);
    float4 bv = __ldg(br4 + c4);
    storeVec4<TY>(yr, c4,
                  scale * ((xv[k].x - mean) * inv * (1.f + av.x) + bv.x),
                  scale * ((xv[k].y - mean) * inv * (1.f + av.y) + bv.y),
                  scale * ((xv[k].z - mean) * inv * (1.f + av.z) + bv.z),
                  scale * ((xv[k].w - mean) * inv * (1.f + av.w) + bv.w));
  }
}
#else
;
#endif
template <class TY = float>
inline void adaLn(const float* x, TY* y, size_t rows, int C, const float* alpha, const float* beta, int ldc,
                  int ldx = 0, float scale = 1.f, const int* map = nullptr) {
  int lx = ldx ? ldx : C;
  unsigned g4 = (unsigned)((rows + 3) / 4);
  float* xm = const_cast<float*>(x);
  if (C == 128) { adaLnRegK<TY, 4><<<g4, 128, 0, STREAM>>>(xm, y, rows, lx, alpha, beta, ldc, scale, map); return; }
  if (C == 768) { adaLnRegK<TY, 24><<<g4, 128, 0, STREAM>>>(xm, y, rows, lx, alpha, beta, ldc, scale, map); return; }
  if (C == 896) { adaLnRegK<TY, 28><<<g4, 128, 0, STREAM>>>(xm, y, rows, lx, alpha, beta, ldc, scale, map); return; }
  unsigned g8 = (unsigned)((rows + 7) / 8);
  adaLnK<TY><<<g8, 256, 0, STREAM>>>(x, y, rows, C, lx, alpha, beta, ldc, scale, map);
}
template <class TY = float>
inline void adaLnGatedAdd(float* x, const float* h, const float* gate, TY* y, size_t rows, int C,
                          const float* alpha, const float* beta, int ldc, const int* map = nullptr, int ldg = 0,
                          const StepParamsDev* stepP = nullptr, int stepLayer = 0,
                          size_t condStride = 0, size_t gateStride = 0) {
  int lg = ldg ? ldg : ldc;
  unsigned g4 = (unsigned)((rows + 3) / 4);
  if (C == 128) { adaLnRegK<TY, 4, true><<<g4, 128, 0, STREAM>>>(x, y, rows, C, alpha, beta, ldc, 1.f, map, h, gate, lg, stepP, stepLayer, condStride, gateStride); return; }
  if (C == 768) { adaLnRegK<TY, 24, true><<<g4, 128, 0, STREAM>>>(x, y, rows, C, alpha, beta, ldc, 1.f, map, h, gate, lg, stepP, stepLayer, condStride, gateStride); return; }
  gatedAdd(x, h, gate, rows, C, lg, map);
  adaLn<TY>(x, y, rows, C, alpha, beta, ldc, 0, 1.f, map);
}
// Fused q += gateA * tAtom (in place) + [tokensToAtoms(a) | q] (768 + 128 = 896) + adaLN directly into y (f32 or f16)
__device__ __forceinline__ void divModRow(size_t r, int d, size_t& q, size_t& rem) {
  if (r <= UINT32_MAX) {
    unsigned ur = (unsigned)r, ud = (unsigned)d;
    unsigned uq = ur / ud;
    q = uq;
    rem = ur - uq * ud;
  } else {
    q = r / (size_t)d;
    rem = r - q * (size_t)d;
  }
}
template <class TY>
__global__ void __launch_bounds__(128, 4)
adaLnS2QK(const float* __restrict__ a, float* __restrict__ q,
          const float* __restrict__ tAtom, const float* __restrict__ gateA, int ldgA,
          const int* __restrict__ atomTok, const int* __restrict__ atomPad,
          TY* __restrict__ y, size_t rows, int N, int T,
          const float* __restrict__ alpha, const float* __restrict__ beta, int ldc,
          const int* __restrict__ map,
          const StepParamsDev* __restrict__ stepP = nullptr, int stepLayer = 0,
          size_t condAStride = 0, size_t cqcStride = 0)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
#if LF_BE2_SAMPLER_GRAPH
  if (stepP) {
    const size_t lb = (size_t)stepLayer * (size_t)stepP->stepBatch + (size_t)stepP->stepIdx;
    gateA += lb * condAStride;
    alpha += lb * cqcStride;
    beta  += lb * cqcStride;
  }
#else
  (void)stepP; (void)stepLayer; (void)condAStride; (void)cqcStride;
#endif
  constexpr int K4 = 7, C = 896;
  size_t s, al;
  divModRow(row, N, s, al);
  int pad = __ldg(atomPad + al);
  int tokIdx = pad ? __ldg(atomTok + al) : 0;
  const size_t cr = map ? (size_t)__ldg(map + row) : row;
  const float4* ar4 = reinterpret_cast<const float4*>(a + ((size_t)s * T + tokIdx) * 768);
  float4* qr4 = reinterpret_cast<float4*>(q + row * 128);
  const float4* tar4 = reinterpret_cast<const float4*>(tAtom + row * 128);
  const float4* gar4 = reinterpret_cast<const float4*>(gateA + cr * ldgA);
  float4 xv[K4];
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < 6; ++k) {
    float4 v = pad ? __ldg(ar4 + k * 32 + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
    xv[k] = v;
    sum += (v.x + v.y) + (v.z + v.w);
  }
  {
    float4 qv = qr4[lane], tav = __ldg(tar4 + lane), gav = __ldg(gar4 + lane);
    float4 v = make_float4(qv.x + gav.x * tav.x, qv.y + gav.y * tav.y,
                           qv.z + gav.z * tav.z, qv.w + gav.w * tav.w);
    qr4[lane] = v;
    xv[6] = v;
    sum += (v.x + v.y) + (v.z + v.w);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float mean = sum / C, var = 0.f;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    float dx = xv[k].x - mean, dy = xv[k].y - mean, dz = xv[k].z - mean, dw = xv[k].w - mean;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  float inv = rsqrtf(var / C + 1e-5f);
  const float4* alr4 = reinterpret_cast<const float4*>(alpha + cr * ldc);
  const float4* ber4 = reinterpret_cast<const float4*>(beta + cr * ldc);
  TY* yr = y + row * C;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    int c4 = k * 32 + lane;
    float4 av = __ldg(alr4 + c4);
    float4 bv = __ldg(ber4 + c4);
    storeVec4<TY>(yr, c4,
                  (xv[k].x - mean) * inv * (1.f + av.x) + bv.x,
                  (xv[k].y - mean) * inv * (1.f + av.y) + bv.y,
                  (xv[k].z - mean) * inv * (1.f + av.z) + bv.z,
                  (xv[k].w - mean) * inv * (1.f + av.w) + bv.w);
  }
}
#else
;
#endif
// Fused a += gateT * tTok (in place) + [(q + gateA * tAtom) at each token's centre atom | a] (128 + 768 = 896) + adaLN directly into y (f32 or f16)
template <class TY>
__global__ void __launch_bounds__(128, 4)
adaLnQ2SK(const float* __restrict__ q, const float* __restrict__ tAtom,
          const float* __restrict__ gateA, int ldgA, const int* __restrict__ atomTok,
          float* __restrict__ a, const float* __restrict__ tTok,
          const float* __restrict__ gateT, int ldgT,
          const int* __restrict__ centre,
          TY* __restrict__ y, size_t rows, int N, int T,
          const float* __restrict__ alpha, const float* __restrict__ beta, int ldc,
          const int* __restrict__ map,
          half* __restrict__ uvb = nullptr, float4* __restrict__ tokStats = nullptr,
          const float* __restrict__ s2qAlpha = nullptr, const float* __restrict__ s2qBeta = nullptr, int ldcS2Q = 0,
          const StepParamsDev* __restrict__ stepP = nullptr, int stepLayer = 0,
          size_t condAStride = 0, size_t condTStride = 0, size_t cscStride = 0, size_t cqcStride = 0)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  size_t t1 = (size_t)T + 1;
  size_t rMax = uvb ? (rows + 2 * t1) : rows;
  if (row >= rMax) return;
#if LF_BE2_SAMPLER_GRAPH
  if (stepP) {
    const size_t lb = (size_t)stepLayer * (size_t)stepP->stepBatch + (size_t)stepP->stepIdx;
    gateA += lb * condAStride;
    gateT += lb * condTStride;
    alpha += lb * cscStride;
    beta  += lb * cscStride;
    if (s2qAlpha) s2qAlpha += lb * cqcStride;
    if (s2qBeta)  s2qBeta  += lb * cqcStride;
  }
#else
  (void)stepP; (void)stepLayer; (void)condAStride; (void)condTStride; (void)cscStride; (void)cqcStride;
#endif
  if (uvb && row >= rows) {
    half* yr = uvb + row * 768;
    size_t extra = row - rows;
    if (extra < t1) {
      const float4* alr4 = reinterpret_cast<const float4*>(s2qAlpha + extra * (size_t)ldcS2Q);
      #pragma unroll
      for (int k = 0; k < 6; ++k) {
        int c4 = k * 32 + lane;
        float4 av = __ldg(alr4 + c4);
        storeVec4<half>(yr, c4, 1.f + av.x, 1.f + av.y, 1.f + av.z, 1.f + av.w);
      }
    } else {
      size_t cr = extra - t1;
      const float4* ber4 = reinterpret_cast<const float4*>(s2qBeta + cr * (size_t)ldcS2Q);
      #pragma unroll
      for (int k = 0; k < 6; ++k) {
        int c4 = k * 32 + lane;
        float4 bv = __ldg(ber4 + c4);
        storeVec4<half>(yr, c4, bv.x, bv.y, bv.z, bv.w);
      }
    }
    return;
  }
  constexpr int K4 = 7, C = 896;
  size_t s, il;
  divModRow(row, T, s, il);
  int caIdx = __ldg(centre + il);
  size_t caRow = (size_t)s * N + caIdx;
  int caTok = __ldg(atomTok + caIdx);
  size_t caCr = (caTok >= 0 && caTok < T) ? (size_t)caTok : (size_t)T;
  const size_t cr = map ? (size_t)__ldg(map + row) : row;
  const float4* qr4 = reinterpret_cast<const float4*>(q + caRow * 128);
  const float4* tar4 = reinterpret_cast<const float4*>(tAtom + caRow * 128);
  const float4* gar4 = reinterpret_cast<const float4*>(gateA + caCr * ldgA);
  float4* ar4 = reinterpret_cast<float4*>(a + row * 768);
  const float4* ttr4 = reinterpret_cast<const float4*>(tTok + row * 768);
  const float4* gtr4 = reinterpret_cast<const float4*>(gateT + cr * ldgT);
  float4 xv[K4];
  float sumQ = 0.f;
  {
    float4 qv = __ldg(qr4 + lane), tav = __ldg(tar4 + lane), gav = __ldg(gar4 + lane);
    float4 v = make_float4(qv.x + gav.x * tav.x, qv.y + gav.y * tav.y,
                           qv.z + gav.z * tav.z, qv.w + gav.w * tav.w);
    xv[0] = v;
    sumQ = (v.x + v.y) + (v.z + v.w);
  }
  float sumA = 0.f;
  #pragma unroll
  for (int k = 0; k < 6; ++k) {
    int c4 = k * 32 + lane;
    float4 av = ar4[c4], ttv = __ldg(ttr4 + c4), gtv = __ldg(gtr4 + c4);
    float4 v = make_float4(av.x + gtv.x * ttv.x, av.y + gtv.y * ttv.y,
                           av.z + gtv.z * ttv.z, av.w + gtv.w * ttv.w);
    ar4[c4] = v;
    xv[1 + k] = v;
    sumA += (v.x + v.y) + (v.z + v.w);
  }
  float sum = sumQ + sumA;
  #pragma unroll
  for (int o = 16; o; o >>= 1) {
    sum += __shfl_xor_sync(~0u, sum, o);
    if (uvb) sumA += __shfl_xor_sync(~0u, sumA, o);
  }
  if (uvb) {
    float meanA = sumA * (1.f / 768.f), varA = 0.f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
      float dx = xv[1 + k].x - meanA, dy = xv[1 + k].y - meanA, dz = xv[1 + k].z - meanA, dw = xv[1 + k].w - meanA;
      varA += (dx * dx + dy * dy) + (dz * dz + dw * dw);
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) varA += __shfl_xor_sync(~0u, varA, o);
    float invA = rsqrtf(varA * (1.f / 896.f) + 1e-5f);
    if (lane == 0) tokStats[row] = make_float4(meanA, varA, invA, 0.f);
    const float4* alr4 = reinterpret_cast<const float4*>(s2qAlpha + (size_t)il * ldcS2Q);
    half* uvbR = uvb + row * 768;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
      int c4 = k * 32 + lane;
      float4 av = __ldg(alr4 + c4);
      storeVec4<half>(uvbR, c4,
                      (xv[1 + k].x - meanA) * invA * (1.f + av.x),
                      (xv[1 + k].y - meanA) * invA * (1.f + av.y),
                      (xv[1 + k].z - meanA) * invA * (1.f + av.z),
                      (xv[1 + k].w - meanA) * invA * (1.f + av.w));
    }
  }
  float mean = sum / C, var = 0.f;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    float dx = xv[k].x - mean, dy = xv[k].y - mean, dz = xv[k].z - mean, dw = xv[k].w - mean;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  float inv = rsqrtf(var / C + 1e-5f);
  const float4* alr4 = reinterpret_cast<const float4*>(alpha + cr * ldc);
  const float4* ber4 = reinterpret_cast<const float4*>(beta + cr * ldc);
  TY* yr = y + row * C;
  #pragma unroll
  for (int k = 0; k < K4; ++k) {
    int c4 = k * 32 + lane;
    float4 av = __ldg(alr4 + c4);
    float4 bv = __ldg(ber4 + c4);
    storeVec4<TY>(yr, c4,
                  (xv[k].x - mean) * inv * (1.f + av.x) + bv.x,
                  (xv[k].y - mean) * inv * (1.f + av.y) + bv.y,
                  (xv[k].z - mean) * inv * (1.f + av.z) + bv.z,
                  (xv[k].w - mean) * inv * (1.f + av.w) + bv.w);
  }
}
#else
;
#endif
// rows of a token tensor broadcast to atoms (zero on padding atoms),
// optionally accumulating with beta into out
// (several samples stacked: `samples` blocks of N atoms and of T tokens)
__global__ void tokensToAtomsK(const float* __restrict__ tok, const int* __restrict__ atomTok,
                               const int* __restrict__ atomPad, float* __restrict__ out,
                               size_t N, int T, int C, int ldo, float beta, int samples)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ldo & 3) == 0 && (((uintptr_t)tok | (uintptr_t)out) & 15) == 0) {
    int c4 = C >> 2, ldo4 = ldo >> 2;
    size_t n4 = (size_t)samples * N * c4;
    if (t >= n4) return;
    size_t a; int col4;
    if ((c4 & (c4 - 1)) == 0) {
      col4 = (int)(t & (size_t)(c4 - 1));
      a = t >> (__ffs(c4) - 1);
    } else if (c4 == 192 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 192u; a = q; col4 = (int)(u - q * 192u);
    } else if (c4 == 96 && n4 <= UINT32_MAX) {
      unsigned u = (unsigned)t, q = u / 96u; a = q; col4 = (int)(u - q * 96u);
    } else {
      a = t / c4; col4 = (int)(t % c4);
    }
    size_t s = a / N, al = a - s * N;
    float4 v = __ldg(atomPad + al)
               ? __ldg(reinterpret_cast<const float4*>(tok) + (s * T + __ldg(atomTok + al)) * c4 + col4)
               : make_float4(0.f, 0.f, 0.f, 0.f);
    float4* op = reinterpret_cast<float4*>(out) + a * ldo4 + col4;
    if (beta == 0.f) *op = v;
    else {
      float4 ov = *op;
      *op = make_float4(beta * ov.x + v.x, beta * ov.y + v.y, beta * ov.z + v.z, beta * ov.w + v.w);
    }
    return;
  }
  if (t >= (size_t)samples * N * C) return;
  size_t a = t / C, s = a / N, al = a % N; int c = (int)(t % C);
  float v = atomPad[al] ? tok[(s * T + atomTok[al]) * C + c] : 0.f;
  out[a * ldo + c] = beta == 0.f ? v : beta * out[a * ldo + c] + v;
}
#else
;
#endif
inline void tokensToAtoms(const float* tok, float* out, size_t N, int C, int ldo = 0, float beta = 0.f, int samples = 1,
                          int T = 0) {
  int l = ldo ? ldo : C;
  size_t nt = ((C & 3) == 0 && (l & 3) == 0 && (((uintptr_t)tok | (uintptr_t)out) & 15) == 0)
              ? (size_t)samples * N * (C >> 2) : (size_t)samples * N * C;
  tokensToAtomsK<<<blocks(nt), 256, 0, STREAM>>>(tok, Idev("token_idx_at_atom"),
      Idev("atom_pad_mask"), out, N, T, C, l, beta, samples);
}

// ---------------------------------------------------------------- the SwiGLU transition
// out = fc3(silu(fc1 x') * fc2 x'), x' = LN(x) when the module has a norm; with `residual` the output is added to
// `out` (beta 1). A chunk of rows at a time: the widened rows are 2I a row.
// GEMM_HALF: the input in f16 (from the caller's kernel, `xh`, or normed/converted here), fc1 | fc2 fused or as ONE GEMM,
// the SwiGLU into fc3's f16 (/64, recovered by alpha=64) or fallback bf16 input
// fc1 | fc2 (torch [I][C] f32 each) as glu80's PLAIN weight, [2I][C] f16 in its column order: column n is tile n / BN, warp
// column (n % BN) / 64, then 32 of fc1's rows and the matching 32 of fc2's
__global__ void be2PlainPackK(const float* __restrict__ w1, const float* __restrict__ w2, int C, int I, half* __restrict__ wt)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)2 * I * C) return;
  const int n = (int)(t / C), k = (int)(t % C);
  const int tile = n / glu80::BN, wcol = (n % glu80::BN) / 64, r = n % 64;
  const int h = tile * (glu80::BN / 2) + wcol * 32 + (r % 32);
  wt[t] = __float2half_rn((r < 32 ? w1 : w2)[(size_t)h * C + k]);
}
#else
;
#endif
inline std::map<const float*, half*>& be2PlainWeights() {
  static LF_TLS std::map<const float*, half*> m;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    hooked = true;
    FORGET_HOOKS.push_back([] { be2PlainWeights().clear(); });
  }
  return m;
}
inline const half* be2PlainWeight(const float* w1, const float* w2, int C, int I) {
  auto& m = be2PlainWeights();
  auto it = m.find(w1);
  if (it != m.end()) return it->second;
  half* h = wpool<half>((size_t)2 * I * C);
  be2PlainPackK<<<blocks((size_t)2 * I * C), 256, 0, STREAM>>>(w1, w2, C, I, h);
  return m[w1] = h;
}
inline void transitionHalf(const float* x, const half* xh, float* out, size_t rows, int C, const std::string& p, int layer,
                           bool residual, bool norm, int ldx) {
  auto w = [&](const std::string& n) { return layer < 0 ? P(p + n) : PL(p + n, layer); };
  const int I = layer < 0 ? dimP(p + "fc1/weight", 0) : dimP(p + "fc1/weight", 1);
  const int Co = layer < 0 ? dimP(p + "fc3/weight", 0) : dimP(p + "fc3/weight", 1);
  const bool useInterleaved8 = ((I & 7) == 0 && (C & 3) == 0);
  // (from 16,384 rows, as AF3's pair track takes it: on the sampler's 1,305- and 10,560-row transitions it lost to cuBLAS
  // and the SwiGLU, 2,752 -> 2,795 ms of 5 samples of 5CAJ; on the MSA transition's 1.07 M rows it won, 745 -> 707 ms of trunk)
  const bool plain = rows >= 16384 && glu80::usePlain(C, I);
  const half* w12 = plain ? nullptr : useInterleaved8 ? interleavedSwigluMirror(w("fc1/weight"), w("fc2/weight"), I, C)
                                    : stackedMirror<half>(w("fc1/weight"), w("fc2/weight"), (size_t)I * C);
  // (a chunk sized for the L2 - 16 MB of widened rows - measured 8% SLOWER at 494 tokens than this: the GEMMs lose more
  // to their smaller M than the SwiGLU gains from the cache)
  size_t chunk = std::max<size_t>(1, ((size_t)128 << 20) / (4 * (size_t)I * 2));
  half* c = xh ? nullptr : scratch<half>("be2.tr.xh", std::min(rows, chunk) * C);
  int lx = ldx ? ldx : C;
  // (fc1 | fc2's output in f16: the SwiGLU reads it once and it is the widest tensor of the layer - written f32 it was
  // 9 ms of an 82 ms step at 494 tokens)
#if LF_BE2_GLU_SM90
  const bool tryGlu90 = !plain && useInterleaved8 && hopperKernels() &&
                        be2_glu90::isAligned16Ptr(w12) && (!xh || be2_glu90::isAligned16Ptr(xh)) &&
                        be2_glu90::canDispatch(std::min(rows, chunk), C, I) &&
                        be2_glu90::ready(capturingNow());
  half* h12 = (plain || tryGlu90) ? nullptr : scratch<half>("be2.tr.h12", std::min(rows, chunk) * 2 * I);
#else
  half* h12 = plain ? nullptr : scratch<half>("be2.tr.h12", std::min(rows, chunk) * 2 * I);
#endif
  __nv_bfloat16* g = scratch<__nv_bfloat16>("be2.tr.g", std::min(rows, chunk) * I);
  for (size_t r0 = 0; r0 < rows; r0 += chunk) {
    size_t r = std::min(chunk, rows - r0);
    const half* xChunk = xh ? (xh + r0 * C) : c;
    if (!xh) {
      if (norm) lnTo<half>(x + r0 * lx, c, r, C, w("norm/weight"), w("norm/bias"), ldx);
      else toHalfRows<half>(x + r0 * lx, c, r, C, ldx);
    }
    if (plain) {
      // (on an Ampere card the widening and the SwiGLU in one kernel, glu80's PLAIN form: fc1 | fc2's [r, 2I] output is never
      // stored, the gated rows written / 64 as swigluInterleaved8K writes them)
      glu80::upPlainW<half, true>(xChunk, r, C, I, be2PlainWeight(w("fc1/weight"), w("fc2/weight"), C, I), reinterpret_cast<half*>(g));
      const half* w3h = halfMirror<half>(w("fc3/weight"), (size_t)Co * I);
      linearPre<half>(reinterpret_cast<const half*>(g), w3h, out + r0 * Co, r, I, Co, residual ? 1.f : 0.f, 0, 64.f);
      continue;
    }
#if LF_BE2_GLU_SM90
    if (tryGlu90 && be2_glu90::launch(xChunk, w12, reinterpret_cast<half*>(g), r, C, I, capturingNow(), STREAM)) {
      const half* w3h = halfMirror<half>(w("fc3/weight"), (size_t)Co * I);
      linearPre<half>(reinterpret_cast<const half*>(g), w3h, out + r0 * Co, r, I, Co, residual ? 1.f : 0.f, 0, 64.f);
      continue;
    }
    // A final partial chunk may be the only one below the fused kernel’s 64-row floor.
    // Every following chunk is at most this large.
    if (!h12) h12 = scratch<half>("be2.tr.h12", r * 2 * I);
#endif
    {
      const float one = 1.f, zero = 0.f;
      gemmTN(w12, xChunk, CUDA_R_16F, h12, CUDA_R_16F, r, C, 2 * I, one, zero, 2 * I);
    }
    if (useInterleaved8 && (((uintptr_t)h12 | (uintptr_t)g) & 15) == 0) {
      size_t n8 = r * (size_t)(I >> 3);
      swigluInterleaved8K<<<blocks(n8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(h12),
                                                          reinterpret_cast<uint4*>(g), n8);
      const half* w3h = halfMirror<half>(w("fc3/weight"), (size_t)Co * I);
      linearPre<half>(reinterpret_cast<const half*>(g), w3h, out + r0 * Co, r, I, Co, residual ? 1.f : 0.f, 0, 64.f);
    } else {
      size_t nSw = ((I & 7) == 0 && (((uintptr_t)h12 | (uintptr_t)g) & 15) == 0) ? r * (size_t)(I >> 3)
                 : ((I & 3) == 0 && (((uintptr_t)h12 | (uintptr_t)g) & 7) == 0) ? r * (size_t)(I >> 2) : r * I;
      swigluToK<<<blocks(nSw), 256, 0, STREAM>>>(h12, g, r, I);
      const __nv_bfloat16* w3 = halfMirror<__nv_bfloat16>(w("fc3/weight"), (size_t)Co * I);
      linearPre<__nv_bfloat16>(g, w3, out + r0 * Co, r, I, Co, residual ? 1.f : 0.f);
    }
  }
}
// Factored s_to_q_mixer on GEMM_HALF: decomposes sqh [RN, 896] = [tokensToAtoms(a) (768) | q (128)] so the 768 token
// columns are projected once per token row [RT + 2*(T+1), 768] instead of once per atom row [RN, 768] (6x fewer rows),
// while the 128 atom columns are projected on [RN, 128], and combined in swigluS2QInterleaved8K.
__global__ void __launch_bounds__(128, 4)
prepS2QTokK(const float* __restrict__ a, half* __restrict__ uvb, float4* __restrict__ tokStats,
            size_t RT, int T, const float* __restrict__ alpha, const float* __restrict__ beta, int ldc,
            const StepParamsDev* __restrict__ stepP = nullptr, int stepLayer = 0, size_t cqcStride = 0)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  size_t t1 = (size_t)T + 1;
  size_t Rtok = RT + 2 * t1;
  if (row >= Rtok) return;
#if LF_BE2_SAMPLER_GRAPH
  if (stepP) {
    const size_t lb = (size_t)stepLayer * (size_t)stepP->stepBatch + (size_t)stepP->stepIdx;
    alpha += lb * cqcStride;
    beta  += lb * cqcStride;
  }
#else
  (void)stepP; (void)stepLayer; (void)cqcStride;
#endif
  constexpr int K4 = 6, C = 768;
  half* yr = uvb + row * C;
  if (row < RT) {
    size_t s, t;
    divModRow(row, T, s, t);
    const float4* ar4 = reinterpret_cast<const float4*>(a + row * C);
    float4 xv[K4];
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
      float4 v = __ldg(ar4 + k * 32 + lane);
      xv[k] = v;
      sum += (v.x + v.y) + (v.z + v.w);
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    float mean = sum * (1.f / 768.f), var = 0.f;
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
      float dx = xv[k].x - mean, dy = xv[k].y - mean, dz = xv[k].z - mean, dw = xv[k].w - mean;
      var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
    float inv = rsqrtf(var * (1.f / 896.f) + 1e-5f);
    if (lane == 0) tokStats[row] = make_float4(mean, var, inv, 0.f);
    const float4* alr4 = reinterpret_cast<const float4*>(alpha + t * (size_t)ldc);
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
      int c4 = k * 32 + lane;
      float4 av = __ldg(alr4 + c4);
      storeVec4<half>(yr, c4,
                      (xv[k].x - mean) * inv * (1.f + av.x),
                      (xv[k].y - mean) * inv * (1.f + av.y),
                      (xv[k].z - mean) * inv * (1.f + av.z),
                      (xv[k].w - mean) * inv * (1.f + av.w));
    }
  } else if (row < RT + t1) {
    size_t cr = row - RT;
    const float4* alr4 = reinterpret_cast<const float4*>(alpha + cr * (size_t)ldc);
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
      int c4 = k * 32 + lane;
      float4 av = __ldg(alr4 + c4);
      storeVec4<half>(yr, c4, 1.f + av.x, 1.f + av.y, 1.f + av.z, 1.f + av.w);
    }
  } else {
    size_t cr = row - (RT + t1);
    const float4* ber4 = reinterpret_cast<const float4*>(beta + cr * (size_t)ldc);
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
      int c4 = k * 32 + lane;
      float4 bv = __ldg(ber4 + c4);
      storeVec4<half>(yr, c4, bv.x, bv.y, bv.z, bv.w);
    }
  }
}
#else
;
#endif
__global__ void __launch_bounds__(128, 4)
prepS2QAtomK(float* __restrict__ q, const float* __restrict__ tAtom, const float* __restrict__ gateA, int ldgA,
             const int* __restrict__ atomTok, const int* __restrict__ atomPad,
             const float4* __restrict__ tokStats, half* __restrict__ sqhAtom, float2* __restrict__ atomScale,
             size_t rows, int N, int T, const float* __restrict__ alpha, const float* __restrict__ beta, int ldc,
             const int* __restrict__ map,
             const StepParamsDev* __restrict__ stepP = nullptr, int stepLayer = 0,
             size_t condAStride = 0, size_t cqcStride = 0)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
#if LF_BE2_SAMPLER_GRAPH
  if (stepP) {
    const size_t lb = (size_t)stepLayer * (size_t)stepP->stepBatch + (size_t)stepP->stepIdx;
    gateA += lb * condAStride;
    alpha += lb * cqcStride;
    beta  += lb * cqcStride;
  }
#else
  (void)stepP; (void)stepLayer; (void)condAStride; (void)cqcStride;
#endif
  size_t s, al;
  divModRow(row, N, s, al);
  int pad = __ldg(atomPad + al);
  int tokIdx = pad ? __ldg(atomTok + al) : 0;
  const size_t cr = map ? (size_t)__ldg(map + row) : row;
  float4* qr4 = reinterpret_cast<float4*>(q + row * 128);
  const float4* tar4 = reinterpret_cast<const float4*>(tAtom + row * 128);
  const float4* gar4 = reinterpret_cast<const float4*>(gateA + cr * ldgA);
  float4 qv = qr4[lane], tav = __ldg(tar4 + lane), gav = __ldg(gar4 + lane);
  float4 v = make_float4(qv.x + gav.x * tav.x, qv.y + gav.y * tav.y,
                         qv.z + gav.z * tav.z, qv.w + gav.w * tav.w);
  qr4[lane] = v;
  float s_q = (v.x + v.y) + (v.z + v.w);
  #pragma unroll
  for (int o = 16; o; o >>= 1) s_q += __shfl_xor_sync(~0u, s_q, o);
  float4 st = pad ? __ldg(tokStats + (size_t)s * T + tokIdx) : make_float4(0.f, 0.f, 1.f, 0.f);
  float mu_a = st.x, V_a = st.y, inv_a = st.z;
  float mean = (s_q + (pad ? 768.f * mu_a : 0.f)) * (1.f / 896.f);
  float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
  float v_q = (dx * dx + dy * dy) + (dz * dz + dw * dw);
  #pragma unroll
  for (int o = 16; o; o >>= 1) v_q += __shfl_xor_sync(~0u, v_q, o);
  float dmu = mu_a - mean;
  float var = v_q + (pad ? (V_a + 768.f * dmu * dmu) : (768.f * mean * mean));
  float inv = rsqrtf(var * (1.f / 896.f) + 1e-5f);
  if (lane == 0) atomScale[row] = make_float2(pad ? (inv / inv_a) : 0.f, (pad ? dmu : -mean) * inv);
  const float4* alr4 = reinterpret_cast<const float4*>(alpha + cr * ldc + 768);
  const float4* ber4 = reinterpret_cast<const float4*>(beta + cr * ldc + 768);
  float4 av = __ldg(alr4 + lane);
  float4 bv = __ldg(ber4 + lane);
  storeVec4<half>(sqhAtom + row * 128, lane,
                  dx * inv * (1.f + av.x) + bv.x,
                  dy * inv * (1.f + av.y) + bv.y,
                  dz * inv * (1.f + av.z) + bv.z,
                  dw * inv * (1.f + av.w) + bv.w);
}
#else
;
#endif
__global__ void __launch_bounds__(256, 3)
swigluS2QInterleaved8K(const uint4* __restrict__ h12Atom, const uint4* __restrict__ h12U,
                       const uint4* __restrict__ h12Vb,
                       const float2* __restrict__ atomScale, const int* __restrict__ atomTok,
                       const int* __restrict__ atomPad, uint4* __restrict__ g,
                       int s0, int sc, int al0, int alCount, int N, int T, int i8)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t nBase = (size_t)alCount * (size_t)i8;
  if (t >= nBase) return;
  unsigned alRel, c8;
  if (i8 == 448 && nBase <= UINT32_MAX) {
    unsigned ut = (unsigned)t;
    alRel = ut / 448u;
    c8 = ut - alRel * 448u;
  } else {
    size_t q = t / (size_t)i8;
    alRel = (unsigned)q;
    c8 = (unsigned)(t - q * (size_t)i8);
  }
  unsigned al = (unsigned)al0 + alRel;
  int pad = __ldg(atomPad + al);
  int tokIdx = pad ? __ldg(atomTok + al) : 0;
  int cr = pad ? tokIdx : T;
  size_t vOff = (size_t)cr * (size_t)i8 + c8;
  size_t bOff = (((size_t)T + 1) + (size_t)cr) * (size_t)i8 + c8;
  uint4 v0 = __ldg(h12Vb + 2 * vOff), v1 = __ldg(h12Vb + 2 * vOff + 1);
  uint4 b0 = __ldg(h12Vb + 2 * bOff), b1 = __ldg(h12Vb + 2 * bOff + 1);
  auto h2f = [](unsigned x) -> float2 { return __half22float2(*reinterpret_cast<const __half2*>(&x)); };
  float2 vf0 = h2f(v0.x), vf1 = h2f(v0.y), vf2 = h2f(v0.z), vf3 = h2f(v0.w);
  float2 vf4 = h2f(v1.x), vf5 = h2f(v1.y), vf6 = h2f(v1.z), vf7 = h2f(v1.w);
  float2 bf0 = h2f(b0.x), bf1 = h2f(b0.y), bf2 = h2f(b0.z), bf3 = h2f(b0.w);
  float2 bf4 = h2f(b1.x), bf5 = h2f(b1.y), bf6 = h2f(b1.z), bf7 = h2f(b1.w);
  for (int ds = 0; ds < sc; ++ds) {
    int s = s0 + ds;
    size_t r = (size_t)s * (size_t)N + al;
    size_t idx = ((size_t)ds * (size_t)alCount + alRel) * (size_t)i8 + c8;
    float2 k12 = __ldg(atomScale + r);
    float k1 = k12.x, k2 = k12.y;
    uint4 a0 = __ldg(h12Atom + 2 * idx);
    uint4 a1 = __ldg(h12Atom + 2 * idx + 1);
    uint4 u0 = make_uint4(0, 0, 0, 0), u1 = make_uint4(0, 0, 0, 0);
    if (pad) {
      size_t uOff = ((size_t)ds * (size_t)T + (size_t)tokIdx) * (size_t)i8 + c8;
      u0 = __ldg(h12U + 2 * uOff);
      u1 = __ldg(h12U + 2 * uOff + 1);
    }
    auto comb = [&](unsigned ax, unsigned ux, float2 vf, float2 bf) -> float2 {
      float2 af = h2f(ax), uf = h2f(ux);
      return make_float2(af.x + k1 * uf.x + k2 * vf.x + bf.x,
                         af.y + k1 * uf.y + k2 * vf.y + bf.y);
    };
    float2 x0 = comb(a0.x, u0.x, vf0, bf0), x1 = comb(a0.y, u0.y, vf1, bf1);
    float2 y0 = comb(a0.z, u0.z, vf2, bf2), y1 = comb(a0.w, u0.w, vf3, bf3);
    float2 x2 = comb(a1.x, u1.x, vf4, bf4), x3 = comb(a1.y, u1.y, vf5, bf5);
    float2 y2 = comb(a1.z, u1.z, vf6, bf6), y3 = comb(a1.w, u1.w, vf7, bf7);
    constexpr float invS = 1.f / 64.f;
    __half2 o0 = __floats2half2_rn(fastSiluF(x0.x) * (y0.x * invS), fastSiluF(x0.y) * (y0.y * invS));
    __half2 o1 = __floats2half2_rn(fastSiluF(x1.x) * (y1.x * invS), fastSiluF(x1.y) * (y1.y * invS));
    __half2 o2 = __floats2half2_rn(fastSiluF(x2.x) * (y2.x * invS), fastSiluF(x2.y) * (y2.y * invS));
    __half2 o3 = __floats2half2_rn(fastSiluF(x3.x) * (y3.x * invS), fastSiluF(x3.y) * (y3.y * invS));
    uint4 out;
    out.x = *reinterpret_cast<const unsigned*>(&o0);
    out.y = *reinterpret_cast<const unsigned*>(&o1);
    out.z = *reinterpret_cast<const unsigned*>(&o2);
    out.w = *reinterpret_cast<const unsigned*>(&o3);
    g[idx] = out;
  }
}
#else
;
#endif
// The factored s_to_q mixer's atom half and its SwiGLU in one kernel. The 128 atom columns' product stays in
// registers. The token terms use the original [a0..a3, b0..b3] order and g goes straight to the down projection.
#ifndef LF_BE2_S2Q_PACKED
#define LF_BE2_S2Q_PACKED 1
#endif
constexpr int S2Q_LDS = 128 + 8;
constexpr size_t S2Q_SMEM = (size_t)2 * 128 * S2Q_LDS * 2;
__global__ void __launch_bounds__(256, 2)
s2qAtomSwigluK(const half* __restrict__ xa, const half* __restrict__ w12,
               const half* __restrict__ h12U, const half* __restrict__ h12Vb,
               const float2* __restrict__ atomScale, const int* __restrict__ atomTok, const int* __restrict__ atomPad,
               half* __restrict__ g, size_t rBase, int rCount, int sBase, int N, int T, int I)
#if LF_OWN(0)
{
  extern __shared__ __align__(16) unsigned char s2qSmem[];
  half* As = reinterpret_cast<half*>(s2qSmem);
  half* Ws = As + 128 * S2Q_LDS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.y * 128, n0 = blockIdx.x * 128;
  // Each row has eight unused halves. Share the gather indices and scales across both column warps
  // and all four lanes of a quad, using the same barrier as the two input tiles.
#if LF_BE2_S2Q_PACKED
  struct alignas(16) Row { float2 scale; int u, cr; };
  static_assert(sizeof(Row) == (S2Q_LDS - 128) * sizeof(half));
  auto meta = [&](int i) { return reinterpret_cast<Row*>(As + i * S2Q_LDS + 128); };
  if (tid < 128 && r0 + tid < rCount) {
    const size_t r = rBase + (size_t)(r0 + tid);
    size_t s, al;
    divModRow(r, N, s, al);
    const bool live = __ldg(atomPad + al) != 0;
    const int cr = live ? __ldg(atomTok + al) : T;
    const int uIdx = live ? (int)((s - (size_t)sBase) * (size_t)T + (size_t)cr) : -1;
    *meta(tid) = Row{__ldg(atomScale + r), uIdx, cr};
  }
#endif
  for (int p = tid; p < 128 * 16; p += 256) {
    const int row = p >> 4, c = (p & 15) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r0 + row < rCount) v = *reinterpret_cast<const uint4*>(xa + (size_t)(r0 + row) * 128 + c);
    *reinterpret_cast<uint4*>(As + row * S2Q_LDS + c) = v;
    // Swap the two-bit lane and column-pair fields within each 32 columns of W. Four n8 fragments
    // now give one lane all eight entries of a gate/value group, in order. K is unchanged.
#if LF_BE2_S2Q_PACKED
    const int wr = (row & ~30) | ((row & 6) << 2) | ((row & 24) >> 2);
#else
    const int wr = row;
#endif
    *reinterpret_cast<uint4*>(Ws + row * S2Q_LDS + c) = *reinterpret_cast<const uint4*>(w12 + (size_t)(n0 + wr) * 896 + 768 + c);
  }
  __syncthreads();
  const int wm = warp & 3, wn = warp >> 2;          // 4 x 2 warps, a warp 32 rows x 64 columns
  float acc[2][8][4] = {};
#pragma unroll
  for (int k0 = 0; k0 < 128; k0 += 16) {
    uint32_t a[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) ldsm4(a[mt], As + (wm * 32 + mt * 16 + (lane & 15)) * S2Q_LDS + k0 + (lane >> 4) * 8);
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      uint32_t b[4];
      ldsm4(b, Ws + (wn * 64 + nb * 16 + (lane & 7) + ((lane >> 4) << 3)) * S2Q_LDS + k0 + ((lane >> 3) & 1) * 8);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) { mma16816(acc[mt][2 * nb], a[mt], b[0], b[1]); mma16816(acc[mt][2 * nb + 1], a[mt], b[2], b[3]); }
    }
  }
  const int gq = lane >> 2, tig = lane & 3;
  const size_t W2 = (size_t)2 * (size_t)I;
  constexpr float invS = 1.f / 64.f;
#if LF_BE2_S2Q_PACKED
  // Adjacent lanes of a quad read four contiguous uint4s and write four contiguous uint2s.
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int i = wm * 32 + mt * 16 + gq + 8 * h, rl = r0 + i;
      if (rl >= rCount) continue;
      const Row m = *meta(i);
#pragma unroll
      for (int j = 0; j < 8; j += 4) {
        const int col = n0 + wn * 64 + j * 8 + tig * 8;
        const uint4 u = m.u >= 0 ? __ldg(reinterpret_cast<const uint4*>(h12U + (size_t)m.u * W2 + col)) : make_uint4(0, 0, 0, 0);
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)m.cr * W2 + col));
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)m.cr) * W2 + col));
        auto mix = [&](int k, unsigned ub, unsigned vb, unsigned bb) {
          const float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&ub));
          const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vb));
          const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bb));
          return make_float2(acc[mt][k][2 * h] + m.scale.x * uf.x + m.scale.y * vf.x + bf.x,
                             acc[mt][k][2 * h + 1] + m.scale.x * uf.y + m.scale.y * vf.y + bf.y);
        };
        auto gate = [&](float2 a, float2 b) {
          const __half2 y = __floats2half2_rn(fastSiluF(a.x) * (b.x * invS), fastSiluF(a.y) * (b.y * invS));
          return *reinterpret_cast<const unsigned*>(&y);
        };
        const unsigned lo = gate(mix(j, u.x, v.x, b.x), mix(j + 2, u.z, v.z, b.z));
        const unsigned hi = gate(mix(j + 1, u.y, v.y, b.y), mix(j + 3, u.w, v.w, b.w));
        *reinterpret_cast<uint2*>(g + (size_t)rl * (size_t)I + col / 2) = make_uint2(lo, hi);
      }
    }
  }
#else
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    // the two rows this thread holds: g and g + 8 of the m16 tile
    int row[2]; float k1[2], k2[2]; const half* U[2]; const half* V[2]; const half* B[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      row[h] = r0 + wm * 32 + mt * 16 + gq + 8 * h;
      const int rl = row[h] < rCount ? row[h] : rCount - 1;
      const size_t r = rBase + (size_t)rl;
      size_t s, al;
      divModRow(r, N, s, al);
      const int pad = __ldg(atomPad + al), tok = pad ? __ldg(atomTok + al) : 0, cr = pad ? tok : T;
      const float2 kk = __ldg(atomScale + r);
      k1[h] = kk.x; k2[h] = kk.y;
      U[h] = pad ? h12U + ((s - (size_t)sBase) * (size_t)T + (size_t)tok) * W2 : nullptr;
      V[h] = h12Vb + (size_t)cr * W2;
      B[h] = h12Vb + (((size_t)T + 1) + (size_t)cr) * W2;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = n0 + wn * 64 + j * 8 + 2 * tig;
      float2 x[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(V[h] + col));
        const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(B[h] + col));
        const float2 uf = U[h] ? __half22float2(*reinterpret_cast<const __half2*>(U[h] + col)) : make_float2(0.f, 0.f);
        x[h] = make_float2(acc[mt][j][2 * h] + k1[h] * uf.x + k2[h] * vf.x + bf.x,
                           acc[mt][j][2 * h + 1] + k1[h] * uf.y + k2[h] * vf.y + bf.y);
      }
      // lanes 0-1 keep row g (their a; the b from lane + 2), lanes 2-3 row g + 8 (their b; the a from lane - 2)
      const bool lo = tig < 2;
      const float2 send = lo ? x[1] : x[0];
      const float2 recv = make_float2(__shfl_xor_sync(~0u, send.x, 2), __shfl_xor_sync(~0u, send.y, 2));
      const float2 av = lo ? x[0] : recv, bv = lo ? recv : x[1];
      const int rr = lo ? row[0] : row[1];
      if (rr < rCount) {
        const int hid = (n0 + wn * 64 + j * 8) / 2 + 2 * (tig & 1);
        *reinterpret_cast<__half2*>(g + (size_t)rr * (size_t)I + hid) =
            __floats2half2_rn(fastSiluF(av.x) * (bv.x * invS), fastSiluF(av.y) * (bv.y * invS));
      }
    }
  }
#endif
}
#else
;
#endif
// Read an integer scalar metadata entry safely without UB or process-fatal lfExit on missing/malformed entries.
inline int metaIntSafe(const std::string& key, const char* ctx) {
  auto it = M.index.find(key);
  if (it == M.index.end() || it->second.kind != 'm')
    lfFailJob(std::string(ctx) + ": missing or non-scalar metadata " + key);
  const double v = it->second.value;
  if (!std::isfinite(v) || v != std::trunc(v) || v < (double)INT_MIN || v > (double)INT_MAX)
    lfFailJob(std::string(ctx) + ": invalid integer metadata " + key + "=" + std::to_string(v));
  return (int)v;
}

// Validate s2qMixerHalf weight tensors (rank 2 when expectedLayers==0, rank 3 with matching layer counts otherwise).
// Fails the job cleanly via lfFailJob so --serve stays alive on malformed checkpoints.
inline int validateS2QMixerWeights(const std::string& p, int expectedLayers, int layer = -1) {
  constexpr int C = 896, CoExpected = 128;
  if (layer < -1) lfFailJob("s2qMixerHalf: invalid layer " + std::to_string(layer));
  const bool stacked = (expectedLayers != 0) || (layer >= 0);
  const int expectRank = stacked ? 3 : 2;
  for (const char* leaf : {"fc1/weight", "fc2/weight", "fc3/weight"}) {
    auto it = M.index.find(SCOPE + p + leaf);
    if (it == M.index.end() || it->second.kind != 't')
      lfFailJob("s2qMixerHalf: missing or non-tensor weight " + p + leaf);
  }
  const int r1 = metaIntSafe(SCOPE + p + "fc1/weight#r", "s2qMixerHalf");
  const int r2 = metaIntSafe(SCOPE + p + "fc2/weight#r", "s2qMixerHalf");
  const int r3 = metaIntSafe(SCOPE + p + "fc3/weight#r", "s2qMixerHalf");
  if (r1 != expectRank || r2 != expectRank || r3 != expectRank) {
    lfFailJob("s2qMixerHalf: invalid weight rank (expected " + std::to_string(expectRank) +
              ", got fc1=" + std::to_string(r1) + " fc2=" + std::to_string(r2) + " fc3=" + std::to_string(r3) + ")");
  }
  auto dimSafe = [&](const char* leaf, int axis) {
    return metaIntSafe(SCOPE + p + leaf + "#" + std::to_string(axis), "s2qMixerHalf");
  };
  int nL1 = 1, nL2 = 1, nL3 = 1;
  if (stacked) {
    nL1 = dimSafe("fc1/weight", 0);
    nL2 = dimSafe("fc2/weight", 0);
    nL3 = dimSafe("fc3/weight", 0);
    if (nL1 <= 0 || nL1 != nL2 || nL2 != nL3) {
      lfFailJob("s2qMixerHalf: inconsistent stacked layer counts (fc1=" + std::to_string(nL1) +
                " fc2=" + std::to_string(nL2) + " fc3=" + std::to_string(nL3) + ")");
    }
    if (expectedLayers > 0 && nL1 != expectedLayers) {
      lfFailJob("s2qMixerHalf: stacked layer count " + std::to_string(nL1) +
                " disagrees with denoiser layers " + std::to_string(expectedLayers));
    }
    if (layer >= 0 && layer >= nL1) {
      lfFailJob("s2qMixerHalf: layer " + std::to_string(layer) + " out of range [0, " + std::to_string(nL1) + ")");
    }
  }
  const int wRow = stacked ? 1 : 0, wCol = stacked ? 2 : 1;
  const int I  = dimSafe("fc1/weight", wRow);
  const int C1 = dimSafe("fc1/weight", wCol);
  const int I2 = dimSafe("fc2/weight", wRow);
  const int C2 = dimSafe("fc2/weight", wCol);
  const int Co = dimSafe("fc3/weight", wRow);
  const int I3 = dimSafe("fc3/weight", wCol);
  if (I <= 0 || Co != CoExpected || I > INT_MAX / 2 || C1 != C || C2 != C || I2 != I || I3 != I) {
    lfFailJob("s2qMixerHalf: invalid weight dimensions (fc1=" + std::to_string(I) + "x" + std::to_string(C1) +
              " fc2=" + std::to_string(I2) + "x" + std::to_string(C2) +
              " fc3=" + std::to_string(Co) + "x" + std::to_string(I3) + ")");
  }
  const size_t layer12 = (size_t)I * (size_t)C, layer3 = (size_t)Co * (size_t)I;
  if ((size_t)nL1 > SIZE_MAX / layer12 || (size_t)nL3 > SIZE_MAX / layer3) {
    lfFailJob("s2qMixerHalf: weight element count overflow");
  }
  const size_t exp1 = (size_t)nL1 * layer12;
  const size_t exp2 = (size_t)nL2 * layer12;
  const size_t exp3 = (size_t)nL3 * layer3;
  if (lenP(p + "fc1/weight") != exp1 || lenP(p + "fc2/weight") != exp2 || lenP(p + "fc3/weight") != exp3) {
    lfFailJob("s2qMixerHalf: weight storage mismatch (fc1=" + std::to_string(lenP(p + "fc1/weight")) + "/" + std::to_string(exp1) +
              " fc2=" + std::to_string(lenP(p + "fc2/weight")) + "/" + std::to_string(exp2) +
              " fc3=" + std::to_string(lenP(p + "fc3/weight")) + "/" + std::to_string(exp3) + ")");
  }
  return I;
}

#if LF_BE2_S2Q_SM80
// Contiguous heldPool() slab holding pre-packed FP16 atom-side w12Atom[2*I, 128] weights for all
// denoiser layers (~28 MiB for 16 layers, I=3584). Primed once at staticContext() prep time so
// s2qMixerHalf() never allocates or probes inside CUDA Graph capture; falls back to bit-exact stock
// s2qAtomSwigluK on OOM or non-Ampere / incompatible PTX builds.
using S2Q80Key = std::tuple<const float*, const float*, int>;
struct S2Q80SlabCache {
  wide_ada_slab::HeldSlab storage{};
  uint8_t* slab = nullptr;
  be2_s2q80::Ready readyState{};
  bool hooked = false;
  bool declined = false;
  std::map<S2Q80Key, const half*> entries;

  void evict() {
    wide_ada_slab::freeHeldSlabOne(storage);
    slab = nullptr;
    readyState = {};
    declined = false;
    entries.clear();
  }

  void decline() {
    evict();
    declined = true;
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS S2Q80SlabCache S2Q80_SLAB;

inline bool prepareS2Q80Slab(const std::string& p, int layers, int I) {
  // During capture use only the already-published lookup. In particular a
  // miss must not probe a device, evict a live slab or install a hook.
  if (capturingNow()) return false;
  auto& cache = S2Q80_SLAB;
  cache.ensureHook();
  if (cache.declined) return false;
  if (layers <= 0 || I <= 0 || (I & 7) != 0 || (2 * I) % 128 != 0 || (2 * I) / 128 > 65535) return false;
  const int cc = ccOf();
  if (!be2_s2q80::acceptsDevice(cc)) { cache.decline(); return false; }

  struct LayerSpec { const float* w1; const float* w2; const half** slot; };
  std::vector<LayerSpec> uniq;
  uniq.reserve((size_t)layers);
  decltype(cache.entries) entries;
  const size_t layerBytes = wide_ada_slab::alignUp256(be2_s2q80::packedBytes(I));
  size_t totalBytes = 0;
  for (int l = 0; l < layers; ++l) {
    const float* w1 = PL(p + "fc1/weight", l);
    const float* w2 = PL(p + "fc2/weight", l);
    auto [it, inserted] = entries.emplace(S2Q80Key(w1, w2, I), nullptr);
    if (inserted) {
      if (totalBytes > SIZE_MAX - layerBytes) { cache.decline(); return false; }
      totalBytes += layerBytes;
      uniq.push_back({w1, w2, &it->second});
    }
  }
  if (uniq.empty()) return true;

  // Reuse the current slab when every requested pair is present.
  if (cache.slab != nullptr && (cache.readyState.v1 || cache.readyState.v5 || cache.readyState.v5_32)) {
    bool allPresent = true;
    for (const auto& kv : entries) {
      if (!cache.entries.count(kv.first)) { allPresent = false; break; }
    }
    if (allPresent) return true;
  }

  const be2_s2q80::Ready r = be2_s2q80::ready();
  if (!r.v1 && !r.v5 && !r.v5_32) { cache.decline(); return false; }

  // Evict any prior slab BEFORE allocating replacement (peak-VRAM bound).
  cache.evict();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    cache.decline();
    return false;
  }

  size_t off = 0;
  for (const auto& u : uniq) {
    half* dst = reinterpret_cast<half*>(guard.slab.ptr + off);
    off += layerBytes;
    be2_s2q80::packFromF32(u.w1, u.w2, dst, I, STREAM);
    CK(cudaGetLastError());
    *u.slot = dst;
  }
  cache.entries.swap(entries);
  cache.storage = guard.release();
  cache.slab = cache.storage.ptr;
  cache.readyState = r;
  return true;
}

inline const half* lookupS2Q80(const float* w1, const float* w2, int I) {
  const auto& cache = S2Q80_SLAB;
  if (cache.declined || !cache.slab) return nullptr;
  auto it = cache.entries.find(S2Q80Key(w1, w2, I));
  return (it != cache.entries.end()) ? it->second : nullptr;
}
#endif

#if LF_BE2_S2Q_SM70 && !(defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70)
// Contiguous heldPool() slab holding pre-packed FP16 atom-side w12Atom[2*I, 128] weights for all
// denoiser layers (~14 MiB for 16 layers, I=1792). Primed once at staticContext() prep time so
// s2qMixerHalf() never allocates or probes inside CUDA Graph capture; falls back to the bit-exact
// stock V100 factored path (gemmTN + swigluS2QInterleaved8K) on OOM, opt-out, or non-V100 / newer PTX builds.
using S2Q70Key = std::tuple<const float*, const float*, int>;
struct S2Q70SlabCache {
  wide_ada_slab::HeldSlab storage{};
  uint8_t* slab = nullptr;
  be2_s2q70::Ready readyState{};
  bool hooked = false;
  bool declined = false;
  std::map<S2Q70Key, const half*> entries;

  void evict() {
    wide_ada_slab::freeHeldSlabOne(storage);
    slab = nullptr;
    readyState = {};
    declined = false;
    entries.clear();
  }

  void decline() {
    evict();
    declined = true;
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS S2Q70SlabCache S2Q70_SLAB;

inline bool prepareS2Q70Slab(const std::string& p, int layers, int I) {
  if (capturingNow()) return false;
  auto& cache = S2Q70_SLAB;
  cache.ensureHook();
  if (cache.declined) return false;
  if (layers <= 0 || I <= 0 || (I & 63) != 0 || I / 64 > 65535) return false;
  if (ccOf() != 70) { cache.decline(); return false; }

  struct LayerSpec { const float* w1; const float* w2; const half** slot; };
  std::vector<LayerSpec> uniq;
  uniq.reserve((size_t)layers);
  decltype(cache.entries) entries;
  const size_t layerBytes = wide_ada_slab::alignUp256(be2_s2q70::packedBytes(I));
  size_t totalBytes = 0;
  for (int l = 0; l < layers; ++l) {
    const float* w1 = PL(p + "fc1/weight", l);
    const float* w2 = PL(p + "fc2/weight", l);
    auto [it, inserted] = entries.emplace(S2Q70Key(w1, w2, I), nullptr);
    if (inserted) {
      if (totalBytes > SIZE_MAX - layerBytes) { cache.decline(); return false; }
      totalBytes += layerBytes;
      uniq.push_back({w1, w2, &it->second});
    }
  }
  if (uniq.empty()) return true;

  if (cache.slab != nullptr && cache.readyState.fused) {
    bool allPresent = true;
    for (const auto& kv : entries) {
      if (!cache.entries.count(kv.first)) { allPresent = false; break; }
    }
    if (allPresent) return true;
  }

  CK(cudaGetLastError());  // A pending producer failure is not a reason to decline the optional slab.
  const be2_s2q70::Ready r = be2_s2q70::ready();
  if (!r.fused) { cache.decline(); return false; }

  cache.evict();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    cache.decline();
    return false;
  }

  size_t off = 0;
  for (const auto& u : uniq) {
    half* dst = reinterpret_cast<half*>(guard.slab.ptr + off);
    off += layerBytes;
    be2_s2q70::packFromF32(u.w1, u.w2, dst, I, STREAM);
    CK(cudaGetLastError());
    *u.slot = dst;
  }
  cache.entries.swap(entries);
  cache.storage = guard.release();
  cache.slab = cache.storage.ptr;
  cache.readyState = r;
  return true;
}

inline const half* lookupS2Q70(const float* w1, const float* w2, int I) {
  const auto& cache = S2Q70_SLAB;
  if (cache.declined || !cache.slab || !cache.readyState.fused) return nullptr;
  auto it = cache.entries.find(S2Q70Key(w1, w2, I));
  return (it != cache.entries.end()) ? it->second : nullptr;
}
#endif

#if LF_BE2_S2Q_SM90
// Contiguous heldPool() slab holding pre-packed FP16 atom-side w12Atom[2*I, 128] weights for all
// denoiser layers (~14 MiB for 16 layers, I=1792). Primed once at staticContext() prep time so
// s2qMixerHalf() never allocates or probes inside CUDA Graph capture; falls back to stock
// s2qAtomSwigluK on OOM, BE2_S2Q_SM90=0 opt-out, or non-Hopper / incompatible PTX builds.
using S2Q90Key = std::tuple<const float*, const float*, int>;
struct S2Q90SlabCache {
  wide_ada_slab::HeldSlab storage{};
  uint8_t* slab = nullptr;
  bool ready = false;
  bool hooked = false;
  bool declined = false;
  std::map<S2Q90Key, const half*> entries;

  void evict() {
    wide_ada_slab::freeHeldSlabOne(storage);
    slab = nullptr;
    ready = false;
    declined = false;
    entries.clear();
  }

  void decline() {
    evict();
    declined = true;
  }

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] { evict(); });
    hooked = true;
  }
};
inline LF_TLS S2Q90SlabCache S2Q90_SLAB;

inline bool prepareS2Q90Slab(const std::string& p, int layers, int I) {
  if (capturingNow()) return false;
  auto& cache = S2Q90_SLAB;
  cache.ensureHook();
  if (cache.declined) return false;
  if (!hopperKernels()) { cache.decline(); return false; }
  if (layers <= 0 || I <= 0 || (I & 7) != 0 || (2 * I) % 128 != 0 || (2 * I) / 128 > 65535) return false;

  struct LayerSpec { const float* w1; const float* w2; const half** slot; };
  std::vector<LayerSpec> uniq;
  uniq.reserve((size_t)layers);
  decltype(cache.entries) entries;
  const size_t layerBytes = wide_ada_slab::alignUp256(be2_s2q90::packedBytes(I));
  size_t totalBytes = 0;
  for (int l = 0; l < layers; ++l) {
    const float* w1 = PL(p + "fc1/weight", l);
    const float* w2 = PL(p + "fc2/weight", l);
    auto [it, inserted] = entries.emplace(S2Q90Key(w1, w2, I), nullptr);
    if (inserted) {
      if (totalBytes > SIZE_MAX - layerBytes) { cache.decline(); return false; }
      totalBytes += layerBytes;
      uniq.push_back({w1, w2, &it->second});
    }
  }
  if (uniq.empty()) return true;

  if (cache.slab != nullptr && cache.ready) {
    bool allPresent = true;
    for (const auto& kv : entries) {
      if (!cache.entries.count(kv.first)) { allPresent = false; break; }
    }
    if (allPresent) return true;
  }

  if (!be2_s2q90::ready(false)) { cache.decline(); return false; }

  cache.evict();
  wide_ada_slab::HeldSlabGuard guard;
  if (!wide_ada_slab::allocHeldSlab(guard.slab, totalBytes)) {
    cache.decline();
    return false;
  }

  size_t off = 0;
  for (const auto& u : uniq) {
    half* dst = reinterpret_cast<half*>(guard.slab.ptr + off);
    off += layerBytes;
    be2_s2q90::packFromF32(u.w1, u.w2, dst, I, STREAM);
    CK(cudaGetLastError());
    *u.slot = dst;
  }
  cache.entries.swap(entries);
  cache.storage = guard.release();
  cache.slab = cache.storage.ptr;
  cache.ready = true;
  return true;
}

inline const half* lookupS2Q90(const float* w1, const float* w2, int I) {
  const auto& cache = S2Q90_SLAB;
  if (cache.declined || !cache.slab || !cache.ready) return nullptr;
  auto it = cache.entries.find(S2Q90Key(w1, w2, I));
  return (it != cache.entries.end()) ? it->second : nullptr;
}
#endif

template <class T> inline T* s2qScratch(const char* name, size_t n) {
  T* ptr = scratch<T>(name, n, false);
  if (!ptr) {
    lfFailJob(std::string("s2qMixerHalf: out of device memory allocating ") + name +
              " (" + std::to_string((n * sizeof(T)) >> 20) + " MiB)");
  }
  return ptr;
}

inline void s2qMixerHalf(const float* a, float* q, const float* tAtom, const float* gateA, int ldgA,
                         const int* atomTok, const int* atomPad, float* dq, size_t RN, int N, int T, size_t RT,
                         const float* alpha, const float* beta, int ldc, const int* map,
                         const std::string& p, int layer,
                         const half* preUvb = nullptr, const float4* preTokStats = nullptr,
                         bool canonicalMap = false,
                         const StepParamsDev* stepP = nullptr, size_t condAStride = 0, size_t cqcStride = 0) {
  if (RN == 0 && RT == 0) return;
  if (RN == 0 || N <= 0 || T <= 0 || RN % (size_t)N != 0 || RN / (size_t)N > (size_t)INT_MAX ||
      (RN / (size_t)N) * (size_t)T != RT || (RN + 3) / 4 > (size_t)INT_MAX) {
    lfFailJob("s2qMixerHalf: invalid batch geometry (RN=" + std::to_string(RN) + " N=" + std::to_string(N) +
              " RT=" + std::to_string(RT) + " T=" + std::to_string(T) + ")");
  }
  constexpr int C = 896, Co = 128;
  const int I = validateS2QMixerWeights(p, layer >= 0 ? -1 : 0, layer);
  auto w = [&](const std::string& n) { return layer < 0 ? P(p + n) : PL(p + n, layer); };
  const float* w1Ptr = w("fc1/weight");
  const float* w3Ptr = w("fc3/weight");
  constexpr size_t FUSED_MAX_ROWS = (size_t)65535 * 128;
  const size_t chunk = std::min(FUSED_MAX_ROWS, std::max<size_t>(1, ((size_t)128 << 20) / (4 * (size_t)I * 2)));
  const size_t tokCap = 2 * chunk;
  const int S = (int)(RN / (size_t)N);
  const size_t vbRows = 2 * ((size_t)T + 1);
  const size_t Rtok = RT + vbRows;
  // (the atom half and the SwiGLU in one kernel where its 68 KB of shared memory fit - not a T4's 64 - and 2I tiles by 128)
  // (sm_80 on: mma16816 is empty below it, and a V100 has the shared memory - its fitsSmem alone would run it)
  const bool useFused = (2 * I) % 128 == 0 && ccMajor() >= 8 && fitsSmem(S2Q_SMEM);
  const bool needTokPrep = !preUvb || !preTokStats;
  const size_t sqhAtomBytes = RN * 128 * sizeof(half);
  const size_t asclBytes = RN * sizeof(float2);
  const size_t uvbBytes = needTokPrep ? Rtok * 768 * sizeof(half) : 0;
  const size_t tstatBytes = needTokPrep ? RT * sizeof(float4) : 0;
  auto addSat = [](size_t x, size_t y) -> size_t { return x > SIZE_MAX - y ? SIZE_MAX : x + y; };
  // Account for any cold weight-mirror wpool allocation alongside scratch growth so resident-reuse and
  // fallback monotonicity reflect true incremental device allocation.
  const size_t facW12Need = interleavedSwigluMirrors().count(w1Ptr) ? 0 : (size_t)2 * (size_t)I * (size_t)C;
  const size_t facW3Need  = mirrors<half>().count(w3Ptr) ? 0 : (size_t)Co * (size_t)I;
  const size_t facMirrorExtra = wpoolAllocBytes<half>({facW12Need, facW3Need});
  const bool fbPlain = RN >= 16384 && glu80::usePlain(C, I);
  const bool fbInterleaved8 = (I & 7) == 0;
  const size_t fbW12Need = fbPlain
      ? (be2PlainWeights().count(w1Ptr) ? 0 : (size_t)2 * (size_t)I * (size_t)C)
      : (fbInterleaved8 ? (interleavedSwigluMirrors().count(w1Ptr) ? 0 : (size_t)2 * (size_t)I * (size_t)C)
                        : (stackedMirrors2<half>().count(w1Ptr) ? 0 : (size_t)2 * (size_t)I * (size_t)C));
  const bool fbUseHalfW3 = fbPlain || fbInterleaved8;
  const size_t fbW3HalfNeed = fbUseHalfW3 && !mirrors<half>().count(w3Ptr) ? (size_t)Co * (size_t)I : 0;
  const size_t fbW3Bf16Need = !fbUseHalfW3 && !mirrors<__nv_bfloat16>().count(w3Ptr) ? (size_t)Co * (size_t)I : 0;
  const size_t fbMirrorExtra = (fbW12Need > (SIZE_MAX - 255) / sizeof(half) ||
                                fbW3HalfNeed > (SIZE_MAX - 255) / sizeof(half) ||
                                fbW3Bf16Need > (SIZE_MAX - 255) / sizeof(__nv_bfloat16))
      ? SIZE_MAX
      : wpoolAllocBytesRaw({fbW12Need * sizeof(half), fbW3HalfNeed * sizeof(half),
                            fbW3Bf16Need * sizeof(__nv_bfloat16)});
  auto extraFor = [](const char* name, size_t bytes) -> size_t {
    if (bytes == 0) return 0;
    auto it = SCRATCH.find(heldAs(name));
    const size_t held = (it != SCRATCH.end() && it->second.first != nullptr) ? it->second.second : 0;
    return bytes > held ? bytes - held : 0;
  };
#if LF_BE2_S2Q_SM70 && !(defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70)
  const half* w12Atom70 = useFused ? nullptr : lookupS2Q70(w1Ptr, w("fc2/weight"), I);
#endif
  // The V100 cache and grid bound determine whether an atom chunk
  // needs h12. Size each candidate chunk as we will actually launch it.
  auto fusedAtom = [&](size_t rows) {
#if LF_BE2_S2Q_SM70 && !(defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70)
    return useFused || (w12Atom70 && rows <= (size_t)65535 * 64);
#else
    (void)rows;
    return useFused;
#endif
  };
  auto factoredExtra = [&](size_t tokRows, size_t atomRows, size_t& extraOut) -> bool {
    const size_t rowB = (size_t)I * sizeof(half);
    if (tokRows > (SIZE_MAX / 8) / (2 * rowB) || atomRows > (SIZE_MAX / 8) / (3 * rowB)) return false;
    const size_t tokB = tokRows * 2 * rowB;
    const size_t gB = atomRows * rowB;
    const size_t h12B = fusedAtom(atomRows) ? 0 : atomRows * 2 * rowB;
    size_t ex = extraFor("be2.s2q.h12t", tokB);
    ex = addSat(ex, extraFor("be2.tr.g", gB));
    if (h12B) ex = addSat(ex, extraFor("be2.tr.h12", h12B));
    ex = addSat(ex, extraFor("be2.s2q.sqha", sqhAtomBytes));
    ex = addSat(ex, extraFor("be2.s2q.ascl", asclBytes));
    ex = addSat(ex, extraFor("be2.s2q.uvb", uvbBytes));
    ex = addSat(ex, extraFor("be2.s2q.tstat", tstatBytes));
    ex = addSat(ex, facMirrorExtra);
    if (ex == SIZE_MAX) return false;
    extraOut = ex;
    return true;
  };
  // Use bounded ScratchUse entries so oversized unrelated scratch buffers cannot credit growth in another buffer,
  // and allow a zero-allocation bypass only when both required scratch AND weight mirrors are already resident.
  auto factoredFits = [&](size_t tokRows, size_t atomRows) -> bool {
    size_t extra = 0;
    if (!factoredExtra(tokRows, atomRows, extra)) return false;
    if (extra == 0) return true;
    const size_t rowB = (size_t)I * sizeof(half);
    const size_t tokB = tokRows * 2 * rowB;
    const size_t gB = atomRows * rowB;
    const size_t h12B = fusedAtom(atomRows) ? 0 : atomRows * 2 * rowB;
    size_t total = addSat(addSat(tokB, gB), h12B);
    total = addSat(total, addSat(sqhAtomBytes, asclBytes));
    total = addSat(total, addSat(uvbBytes, tstatBytes));
    total = addSat(total, facMirrorExtra);
    if (total == SIZE_MAX) return false;
    if (!h12B) {
      return roomFor(total, {
        { "be2.s2q.h12t", tokB }, { "be2.tr.g", gB },
        { "be2.s2q.sqha", sqhAtomBytes }, { "be2.s2q.ascl", asclBytes },
        { "be2.s2q.uvb", uvbBytes }, { "be2.s2q.tstat", tstatBytes }
      });
    }
    return roomFor(total, {
      { "be2.s2q.h12t", tokB }, { "be2.tr.g", gB }, { "be2.tr.h12", h12B },
      { "be2.s2q.sqha", sqhAtomBytes }, { "be2.s2q.ascl", asclBytes },
      { "be2.s2q.uvb", uvbBytes }, { "be2.s2q.tstat", tstatBytes }
    });
  };
  const size_t fbChunk = std::min(RN, std::max<size_t>(1, ((size_t)128 << 20) / (4 * (size_t)I * 2)));
  const size_t sqhBytes = (RN <= SIZE_MAX / ((size_t)C * sizeof(half))) ? RN * (size_t)C * sizeof(half) : SIZE_MAX;
  size_t extraFallback = (sqhBytes == SIZE_MAX) ? SIZE_MAX : extraFor("be2.dn.sqh", sqhBytes);
  extraFallback = addSat(extraFallback, extraFor("be2.tr.g", fbChunk * (size_t)I * sizeof(half)));
  if (!fbPlain) extraFallback = addSat(extraFallback, extraFor("be2.tr.h12", fbChunk * 2 * (size_t)I * sizeof(half)));
  extraFallback = addSat(extraFallback, fbMirrorExtra);
  // Select the widest factored execution mode that fits in device memory (whole -> unsplit chunked -> split chunked,
  // shrinking sample chunks and then single-sample atom chunks before abandoning factored execution), preserving the
  // same factored numerics across VRAM budgets; fall back to unfactored only when canonical mapping is absent, I is
  // unaligned, or unfactored fallback requires strictly less incremental memory than the smallest viable factored plan.
  enum { MODE_FALLBACK = 0, MODE_WHOLE = 1, MODE_CHUNK_UNSPLIT = 2, MODE_CHUNK_SPLIT = 3 };
  int mode = MODE_FALLBACK;
  int sChunk = 1, maxAl = N;
  if (map != nullptr && canonicalMap && (I & 7) == 0 && (Rtok + 3) / 4 <= (size_t)INT_MAX) {
    const bool wholeLaunchOk = useFused ? (RN <= FUSED_MAX_ROWS) : (((size_t)N * (size_t)(I >> 3) + 255) / 256 <= (size_t)INT_MAX);
    if (RN <= (size_t)INT_MAX && Rtok <= (size_t)INT_MAX && wholeLaunchOk && factoredFits(Rtok, RN)) {
      mode = MODE_WHOLE;
      sChunk = S;
      maxAl = N;
    } else {
      const int sChunkAtom = (size_t)N <= chunk ? std::min(S, std::max(1, (int)(chunk / (size_t)N))) : 1;
      const int maxAlChunk = (size_t)N <= chunk ? N : (int)chunk;
      const int minAl = std::min(maxAlChunk, 128);
      auto tryAlShrink = [&](size_t tokRows, int alStart, int& outAl) -> bool {
        for (int al = alStart; ; ) {
          if (factoredFits(tokRows, std::min(RN, (size_t)al))) { outAl = al; return true; }
          if (al <= minAl) return false;
          int nextAl = std::max(minAl, (al / 2) & ~127);
          if (nextAl >= al) nextAl = minAl;
          al = nextAl;
        }
      };
      const bool unsplitValid = (Rtok <= (size_t)INT_MAX);
      const bool splitValid = (vbRows <= (size_t)INT_MAX && (size_t)T <= (size_t)INT_MAX - vbRows);
      const size_t minSplitTokRows = splitValid ? (vbRows + (size_t)T) : 0;
      const bool unsplitTokRes = unsplitValid && (extraFor("be2.s2q.h12t", Rtok * 2 * (size_t)I * sizeof(half)) == 0);
      if (unsplitValid && (Rtok <= tokCap || unsplitTokRes)) {
        for (int sc = sChunkAtom; sc >= 1; ) {
          if (sc > 1) {
            if (factoredFits(Rtok, std::min(RN, (size_t)sc * (size_t)maxAlChunk))) {
              mode = MODE_CHUNK_UNSPLIT; sChunk = sc; maxAl = maxAlChunk; break;
            }
            sc = std::max(1, sc / 2);
          } else {
            if (tryAlShrink(Rtok, maxAlChunk, maxAl)) { mode = MODE_CHUNK_UNSPLIT; sChunk = 1; }
            break;
          }
        }
      }
      if (mode == MODE_FALLBACK && splitValid &&
          (minSplitTokRows <= tokCap || extraFor("be2.s2q.h12t", minSplitTokRows * 2 * (size_t)I * sizeof(half)) == 0)) {
        const int sChunkSplitMax = minSplitTokRows <= tokCap
            ? std::min(sChunkAtom, std::max(1, (int)((tokCap - vbRows) / (size_t)T)))
            : 1;
        for (int sc = sChunkSplitMax; sc >= 1; ) {
          const size_t tokRowsSplit = vbRows + (size_t)sc * (size_t)T;
          if (sc > 1) {
            if (factoredFits(tokRowsSplit, std::min(RN, (size_t)sc * (size_t)maxAlChunk))) {
              mode = MODE_CHUNK_SPLIT; sChunk = sc; maxAl = maxAlChunk; break;
            }
            sc = std::max(1, sc / 2);
          } else {
            if (tryAlShrink(tokRowsSplit, maxAlChunk, maxAl)) { mode = MODE_CHUNK_SPLIT; sChunk = 1; }
            break;
          }
        }
      }
      // Beyond nominal tokCap or under tight VRAM inside roomFor's reserve: try fitting the minimum-token factored
      // plan directly, and never switch to an unfactored fallback that requires MORE incremental memory.
      if (mode == MODE_FALLBACK && (splitValid || unsplitValid)) {
        const bool useSplitMin = splitValid && (!unsplitValid || minSplitTokRows < Rtok);
        const size_t minTokRows = useSplitMin ? minSplitTokRows : Rtok;
        if (minTokRows > tokCap && tryAlShrink(minTokRows, maxAlChunk, maxAl)) {
          mode = useSplitMin ? MODE_CHUNK_SPLIT : MODE_CHUNK_UNSPLIT;
          sChunk = 1;
        } else {
          size_t extraMinFac = 0;
          if (factoredExtra(minTokRows, std::min(RN, (size_t)minAl), extraMinFac) && extraMinFac <= extraFallback) {
            mode = useSplitMin ? MODE_CHUNK_SPLIT : MODE_CHUNK_UNSPLIT;
            sChunk = 1;
            maxAl = minAl;
          }
        }
      }
    }
  }
  const bool splitTok = (mode == MODE_CHUNK_SPLIT);
  const size_t maxAtomRows = (mode == MODE_WHOLE) ? RN : std::min(RN, (size_t)sChunk * (size_t)maxAl);
  const size_t tokBufRows = splitTok ? (vbRows + (size_t)sChunk * (size_t)T) : Rtok;
  // Pre-check raw free VRAM (after trimming idle pool/pages if tight) so extreme OOM fails the job cleanly
  // via lfFailJob before mutating scratch or activations, keeping --serve alive.
  size_t extraNeeded = 0;
  if (mode == MODE_FALLBACK) {
    extraNeeded = extraFallback;
  } else if (!factoredExtra(tokBufRows, maxAtomRows, extraNeeded)) {
    lfFailJob("s2qMixerHalf: scratch size overflow");
  }
  if (extraNeeded > 0) {
    size_t freeB = 0, totalB = 0;
    deviceMemInfo(&freeB, &totalB);
    if (extraNeeded > freeB && !capturingNow()) {
      trimPool();
      pages::trim();
      deviceMemInfo(&freeB, &totalB);
    }
    if (extraNeeded > freeB) {
      lfFailJob("s2qMixerHalf: out of device memory (need " + std::to_string(extraNeeded >> 20) +
                " MiB, free " + std::to_string(freeB >> 20) + " MiB)");
    }
  }
  if (mode == MODE_FALLBACK) {
    half* sqh = s2qScratch<half>("be2.dn.sqh", RN * C);
    (void)s2qScratch<__nv_bfloat16>("be2.tr.g", fbChunk * (size_t)I);
    if (!fbPlain) (void)s2qScratch<half>("be2.tr.h12", fbChunk * 2 * (size_t)I);
    if (fbPlain) {
      (void)be2PlainWeight(w("fc1/weight"), w("fc2/weight"), C, I);
      (void)halfMirror<half>(w("fc3/weight"), (size_t)Co * I);
    } else if (fbInterleaved8) {
      (void)interleavedSwigluMirror(w("fc1/weight"), w("fc2/weight"), I, C);
      (void)halfMirror<half>(w("fc3/weight"), (size_t)Co * I);
    } else {
      (void)stackedMirror<half>(w("fc1/weight"), w("fc2/weight"), (size_t)I * C);
      (void)halfMirror<__nv_bfloat16>(w("fc3/weight"), (size_t)Co * I);
    }
    adaLnS2QK<half><<<(unsigned)((RN + 3) / 4), 128, 0, STREAM>>>(a, q, tAtom, gateA, ldgA, atomTok, atomPad,
                                                                  sqh, RN, N, T, alpha, beta, ldc, map,
                                                                  stepP, layer, condAStride, cqcStride);
    transitionHalf(nullptr, sqh, dq, RN, C, p, layer, false, false, 0);
    return;
  }
  const half* w12 = interleavedSwigluMirror(w("fc1/weight"), w("fc2/weight"), I, C);
  const half* w3 = halfMirror<half>(w("fc3/weight"), (size_t)Co * I);
  half* uvbBuf = needTokPrep ? s2qScratch<half>("be2.s2q.uvb", Rtok * 768) : nullptr;
  float4* tsBuf = needTokPrep ? s2qScratch<float4>("be2.s2q.tstat", RT) : nullptr;
  half* sqhAtom = s2qScratch<half>("be2.s2q.sqha", RN * 128);
  float2* atomScale = s2qScratch<float2>("be2.s2q.ascl", RN);
  // Single token scratch buffer: [U | V | B] unsplit or [V | B | U_chunk] (<= 128 MiB) when split.
  half* h12Tok = s2qScratch<half>("be2.s2q.h12t", tokBufRows * 2 * (size_t)I);
  half* g = s2qScratch<half>("be2.tr.g", maxAtomRows * (size_t)I);
  half* h12Atom = fusedAtom(maxAtomRows) ? nullptr : s2qScratch<half>("be2.tr.h12", maxAtomRows * 2 * (size_t)I);
  const half* uvb = preUvb;
  const float4* tokStats = preTokStats;
  if (needTokPrep) {
    prepS2QTokK<<<(unsigned)((Rtok + 3) / 4), 128, 0, STREAM>>>(a, uvbBuf, tsBuf, RT, T, alpha, beta, ldc,
                                                                stepP, layer, cqcStride);
    uvb = uvbBuf;
    tokStats = tsBuf;
  }
  prepS2QAtomK<<<(unsigned)((RN + 3) / 4), 128, 0, STREAM>>>(q, tAtom, gateA, ldgA, atomTok, atomPad,
                                                             tokStats, sqhAtom, atomScale, RN, N, T, alpha, beta, ldc, map,
                                                             stepP, layer, condAStride, cqcStride);
  half* h12Vb = splitTok ? h12Tok : (h12Tok + RT * 2 * (size_t)I);
  half* h12UBuf = splitTok ? (h12Tok + vbRows * 2 * (size_t)I) : nullptr;
  const float one = 1.f, zero = 0.f;
  if (!splitTok) {
    gemmTN(w12, uvb, CUDA_R_16F, h12Tok, CUDA_R_16F, Rtok, 768, 2 * I, one, zero, 2 * I, C, 768);
  } else {
    gemmTN(w12, uvb + RT * 768, CUDA_R_16F, h12Vb, CUDA_R_16F, vbRows, 768, 2 * I, one, zero, 2 * I, C, 768);
  }
  if (useFused) {
    static bool attr = false;
    if (!attr) { smemAttr(s2qAtomSwigluK, S2Q_SMEM); attr = true; }
  }
#if LF_BE2_S2Q_SM80
  const half* w12Atom80 = useFused && be2_s2q80::acceptsDevice(ccOf()) ? lookupS2Q80(w1Ptr, w("fc2/weight"), I) : nullptr;
  const be2_s2q80::Ready s2q80R = w12Atom80 ? S2Q80_SLAB.readyState : be2_s2q80::Ready{};
#endif
#if LF_BE2_S2Q_SM90
  const half* w12Atom90 = (useFused && hopperKernels()) ? lookupS2Q90(w1Ptr, w("fc2/weight"), I) : nullptr;
#endif
  for (int s0 = 0; s0 < S; ) {
    const int sc = std::min(sChunk, S - s0);
    const size_t scT = (size_t)sc * (size_t)T;
    const half* h12U = splitTok ? h12UBuf : (h12Tok + (size_t)s0 * (size_t)T * 2 * (size_t)I);
    if (splitTok) {
      gemmTN(w12, uvb + (size_t)s0 * (size_t)T * 768, CUDA_R_16F, h12UBuf, CUDA_R_16F, scT, 768, 2 * I, one, zero, 2 * I, C, 768);
    }
    for (int al0 = 0; al0 < N; ) {
      const int alCount = std::min(maxAl, N - al0);
      const size_t r0 = (size_t)s0 * (size_t)N + (size_t)al0;
      const size_t r = (size_t)sc * (size_t)alCount;
      if (useFused) {
#if LF_BE2_S2Q_SM80
        const bool useV5 = w12Atom80 && s2q80R.v5 && al0 == 0 && alCount == N && sc >= 4 && N > 1024 &&
                           ((size_t)N + 63) / 64 <= 65535;
#if LF_BE2_S2Q_BM32
        const bool useV5_32 = w12Atom80 && s2q80R.v5_32 && al0 == 0 && alCount == N &&
                              sc >= 4 && N > 1024 && ((size_t)N + 31) / 32 <= 65535;
        if (useV5_32) {
          be2_s2q80::launchV5BM32(sqhAtom + r0 * 128, w12Atom80, h12U, h12Vb, atomScale + r0,
                                  atomTok, atomPad, g, sc, N, T, I, STREAM);
        } else
#endif
        if (useV5) {
          be2_s2q80::launchV5(sqhAtom + r0 * 128, w12Atom80, h12U, h12Vb, atomScale + r0,
                              atomTok, atomPad, g, sc, N, T, I, STREAM);
        } else if (w12Atom80 && s2q80R.v1 && (r + 127) / 128 <= 65535) {
          be2_s2q80::launchV1(sqhAtom + r0 * 128, w12Atom80, h12U, h12Vb, atomScale,
                              atomTok, atomPad, g, r0, (int)r, s0, N, T, I, STREAM);
        } else
#endif
#if LF_BE2_S2Q_SM90
        if (w12Atom90 && be2_s2q90::launch(sqhAtom + r0 * 128, w12Atom90, h12U, h12Vb, atomScale,
                                           atomTok, atomPad, g, r0, (int)r, s0, N, T, I,
                                           capturingNow(), STREAM)) {
        } else
#endif
        {
          s2qAtomSwigluK<<<dim3((unsigned)(2 * I / 128), (unsigned)((r + 127) / 128)), 256, S2Q_SMEM, STREAM>>>(
              sqhAtom + r0 * 128, w12, h12U, h12Vb, atomScale, atomTok, atomPad, g, r0, (int)r, s0, N, T, I);
        }
      } else {
#if LF_BE2_S2Q_SM70 && !(defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70)
        if (fusedAtom(maxAtomRows)) {
          // A launch error can also belong to an earlier producer. The
          // stock path needs its output too, so it cannot recover here.
          CK(cudaGetLastError());
          CK(be2_s2q70::launchChecked(sqhAtom + r0 * 128, w12Atom70, h12U, h12Vb, atomScale,
                                      atomTok, atomPad, g, r0, (int)r, s0, N, T, I, STREAM));
        } else
#endif
        {
          gemmTN(w12 + 768, sqhAtom + r0 * 128, CUDA_R_16F, h12Atom, CUDA_R_16F, r, 128, 2 * I, one, zero, 2 * I, C, 128);
          const size_t nBase = (size_t)alCount * (size_t)(I >> 3);
          swigluS2QInterleaved8K<<<blocks(nBase), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(h12Atom),
                                                                    reinterpret_cast<const uint4*>(h12U),
                                                                    reinterpret_cast<const uint4*>(h12Vb),
                                                                    atomScale, atomTok, atomPad,
                                                                    reinterpret_cast<uint4*>(g),
                                                                    s0, sc, al0, alCount, N, T, I >> 3);
        }
      }
      linearPre<half>(g, w3, dq + r0 * (size_t)Co, r, I, Co, 0.f, 0, 64.f);
      al0 += alCount;
    }
    s0 += sc;
  }
}
inline void transition(const float* x, float* out, size_t rows, int C, const std::string& p, int layer = -1,
                       bool residual = true, bool norm = true, int ldx = 0) {
  if (GEMM_HALF) { transitionHalf(x, nullptr, out, rows, C, p, layer, residual, norm, ldx); return; }
  auto w = [&](const std::string& n) { return layer < 0 ? P(p + n) : PL(p + n, layer); };
  const int I = layer < 0 ? dimP(p + "fc1/weight", 0) : dimP(p + "fc1/weight", 1);
  const int Co = layer < 0 ? dimP(p + "fc3/weight", 0) : dimP(p + "fc3/weight", 1);   // (a mixer narrows: 896 -> 128)
  int ld = ldx ? ldx : C;
  size_t chunk = std::max<size_t>(1, ((size_t)96 << 20) / (4 * (size_t)I * 3));
  float* xn = norm ? scratch<float>("be2.tr.xn", std::min(rows, chunk) * C) : nullptr;
  float* h1 = scratch<float>("be2.tr.h1", std::min(rows, chunk) * I);
  float* h2 = scratch<float>("be2.tr.h2", std::min(rows, chunk) * I);
  for (size_t r0 = 0; r0 < rows; r0 += chunk) {
    size_t r = std::min(chunk, rows - r0);
    const float* xin = x + r0 * ld;
    int ldi = ld;
    if (norm) {
      layerNorm(xin, xn, r, C, w("norm/weight"), w("norm/bias"), 1e-5f, ld, C);
      xin = xn; ldi = C;
    }
    linear(xin, w("fc1/weight"), h1, r, C, I, 0.f, ldi);
    linear(xin, w("fc2/weight"), h2, r, C, I, 0.f, ldi);
    size_t nSm = ((r * I & 3) == 0 && (((uintptr_t)h1 | (uintptr_t)h2) & 15) == 0) ? (r * I) >> 2 : r * I;
    siluMulK<<<blocks(nSm), 256, 0, STREAM>>>(h1, h2, h1, r * I);
    linear(h1, w("fc3/weight"), out + r0 * Co, r, I, Co, residual ? 1.f : 0.f, 0, 0, 1.f, true);
  }
}

// ---------------------------------------------------------------- the relative position encoding
// FusedRelativePositionEncoder over the token index (arange), into `out` (+= when add)
// (cyc: each token's cyclic chain period, the featuriser's cyclic_period - null for a job with no cyclic chain)
struct RelTables { const float *pos, *tok, *ent, *chain; const int* cyc = nullptr; };
inline RelTables relTables(const std::string& p) {
  if (M.has("cyclic_period") && M.len("cyclic_period") != M.len("residue_index"))
    lfFailJob("BioEmu2: cyclic_period needs one entry per token");
  return {P(p + "embed_rel_pos/weight"), P(p + "embed_rel_token/weight"), P(p + "embed_same_entity/weight"),
          P(p + "embed_rel_chain/weight"), M.has("cyclic_period") ? Idev("cyclic_period") : nullptr};
}
// the residue offset of tokens i and j, a head-to-tail cyclic chain's wrapped at its period (colabfold-jax bioemu2._relpos:
// d - p * round(d / p) in float32, round half to even, p of token j)
__device__ __forceinline__ int relResOffset(const RelTables& w, const int* res, int i, int j) {
  int d = res[i] - res[j];
  const int p = w.cyc ? w.cyc[j] : 0;
  if (p <= 0) return d;
  return (int)((float)d - (float)p * rintf(__fdiv_rn((float)d, (float)p)));
}
__global__ void relPosK(RelTables w, const int* __restrict__ asym, const int* __restrict__ ent,
                        const int* __restrict__ res, const int* __restrict__ sym, float* __restrict__ out,
                        int T, int C, bool add, int ldo)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int rmax = 32, smax = 2;
  auto clip = [](int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; };
  if ((C & 3) == 0 && (ldo & 3) == 0 && (((uintptr_t)out & 15) == 0)) {
    int c4 = C >> 2, ldo4 = ldo >> 2;
    size_t n4 = (size_t)T * T * c4;
    if (t >= n4) return;
    int col4 = (int)(t % c4); size_t ij = t / c4; int i = (int)(ij / T), j = (int)(ij % T);
    bool sameChain = asym[i] == asym[j], sameRes = res[i] == res[j], sameEnt = ent[i] == ent[j];
    int dRes = sameChain ? clip(relResOffset(w, res, i, j) + rmax, 0, 2 * rmax) : 2 * rmax + 1;
    int dTok = sameChain && sameRes ? clip(i - j + rmax, 0, 2 * rmax) : 2 * rmax + 1;
    int dChain = sameEnt ? clip(sym[i] - sym[j] + smax, 0, 2 * smax) : 2 * smax + 1;
    float4 pv = __ldg(reinterpret_cast<const float4*>(w.pos) + (size_t)dRes * c4 + col4);
    float4 tv = __ldg(reinterpret_cast<const float4*>(w.tok) + (size_t)dTok * c4 + col4);
    float4 ev = sameEnt ? __ldg(reinterpret_cast<const float4*>(w.ent) + col4) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 cv = __ldg(reinterpret_cast<const float4*>(w.chain) + (size_t)dChain * c4 + col4);
    float4 v = make_float4(pv.x + tv.x + ev.x + cv.x, pv.y + tv.y + ev.y + cv.y,
                           pv.z + tv.z + ev.z + cv.z, pv.w + tv.w + ev.w + cv.w);
    float4* op = reinterpret_cast<float4*>(out) + ij * ldo4 + col4;
    if (add) { float4 ov = *op; *op = make_float4(ov.x + v.x, ov.y + v.y, ov.z + v.z, ov.w + v.w); }
    else *op = v;
    return;
  }
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / T), j = (int)(ij % T);
  bool sameChain = asym[i] == asym[j], sameRes = res[i] == res[j], sameEnt = ent[i] == ent[j];
  int dRes = sameChain ? clip(relResOffset(w, res, i, j) + rmax, 0, 2 * rmax) : 2 * rmax + 1;
  int dTok = sameChain && sameRes ? clip(i - j + rmax, 0, 2 * rmax) : 2 * rmax + 1;
  int dChain = sameEnt ? clip(sym[i] - sym[j] + smax, 0, 2 * smax) : 2 * smax + 1;
  float v = w.pos[(size_t)dRes * C + c] + w.tok[(size_t)dTok * C + c] + (sameEnt ? w.ent[c] : 0.f)
            + w.chain[(size_t)dChain * C + c];
  float* o = out + ij * ldo + c;
  *o = add ? *o + v : v;
}
#else
;
#endif
inline void relPos(const std::string& p, float* out, int T, int C, bool add, int ldo = 0) {
  int l = ldo ? ldo : C;
  size_t nt = ((C & 3) == 0 && (l & 3) == 0 && (((uintptr_t)out & 15) == 0))
              ? (size_t)T * T * (C >> 2) : (size_t)T * T * C;
  relPosK<<<blocks(nt), 256, 0, STREAM>>>(relTables(p), Idev("asym_id"), Idev("entity_id"),
      Idev("residue_index"), Idev("sym_id"), out, T, C, add, l);
}

}  // namespace be2
