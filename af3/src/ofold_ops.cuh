// OFold's building blocks (cf-af3 --model=ofold): the weights read straight out of af3-any-model's blob (one scope,
// diffuser/~/ofold, OTeam's PyTorch names and (out, in) layouts - colabfold-jax's converters/ofold.py is a rename),
// and the kernels every stage shares. float32 on the reference path (--f32); the default holds the weights in f16 on the
// card, runs the GEMMs and the experts on f16 tensor cores (float32 accumulation; the router float32 throughout) and
// keeps the pair in bf16 (the element types below).
// A transcription of colabfold-jax's network/ofold.py (held to genuine OFold, docs/parity_log.md there).
#pragma once
#include "common.cuh"
#include <cstdint>
#include <type_traits>

namespace ofo {
// a fold's own device allocations (its trunk, its denoiser's context), freed together when the fold ends - a resident
// server's next job starts from nothing of this one's
inline LF_TLS std::vector<void*> FOLD_OWNED;
template <class T> T* odallocT(size_t n) { T* p = dallocT<T>(n); FOLD_OWNED.push_back((void*)p); return p; }
inline float* odalloc(size_t n) { return odallocT<float>(n); }
inline void freeOwned(void* p) {   // one of them early, once nothing after reads it
  if (!p) return;
  for (auto it = FOLD_OWNED.begin(); it != FOLD_OWNED.end(); ++it) if (*it == p) { FOLD_OWNED.erase(it); CK(cudaStreamSynchronize(STREAM)); CK(cudaFree(p)); return; }
}
inline void freeFoldOwned() { CK(cudaDeviceSynchronize()); for (void* p : FOLD_OWNED) CK(cudaFree(p)); FOLD_OWNED.clear(); }


// ---------------------------------------------------------------- weights
inline const std::string SCOPE = "w/diffuser/~/ofold/";
inline bool hasP(const std::string& n) { return M.has(SCOPE + n); }
// a weight as the network reads it: its float32 copy (`f`, null once dropped from the card) and, on the default path,
// its f16 mirror (`h`, what the GEMMs read). Read as a float pointer (a LayerNorm's weight, a table a kernel indexes) it
// must still have its float32 copy: a dropped one is refused by name rather than read
struct Wp {
  const float* f = nullptr; const half* h = nullptr; const std::string* name = nullptr;
  Wp() = default;
  Wp(std::nullptr_t) {}
  Wp(const float* f_, const half* h_, const std::string* n_) : f(f_), h(h_), name(n_) {}
  operator const float*() const {
    if (!f && h) { fprintf(stderr, "ofold: %s is held in f16 alone and was read as float32\n", name ? name->c_str() : "a weight"); lfExit(1); }
    return f;
  }
  template <class I> Wp operator+(I o) const { return {f ? f + o : nullptr, h ? h + o : nullptr, name}; }
};
// the f16 mirrors (default path): every float tensor of the blob, built once at load, and the names whose float32 copy
// was then dropped (WEIGHTS_F16 in ofold.cuh)
inline LF_TLS std::map<std::string, const half*> HALF;
inline LF_TLS std::set<std::string> F32_DROPPED;
inline Wp P_(const std::string& n) {
  const std::string k = SCOPE + n;
  auto h = HALF.find(k);
  if (h == HALF.end()) return {W(k), nullptr, nullptr};
  return {F32_DROPPED.count(k) ? nullptr : W(k), h->second, &h->first};
}
inline int dimP(const std::string& n, int k) { return (int)M.meta(SCOPE + n + "#" + std::to_string(k)); }
inline size_t lenP(const std::string& n) { return M.len(SCOPE + n); }
// layer l of a stacked tensor ([layers, ...])
inline Wp PL(const std::string& n, int l) { return P_(n) + (size_t)l * (lenP(n) / (size_t)dimP(n, 0)); }
// a layer's view: a name under prefix p, of layer l (l < 0: unstacked)
struct L {
  std::string p; int l = -1;
  L sub(const std::string& s) const { return {p + s + "/", l}; }
  Wp operator()(const std::string& n) const { return l < 0 ? P_(p + n) : PL(p + n, l); }
  bool has(const std::string& n) const { return hasP(p + n); }
  int dim(const std::string& n, int k) const { return dimP(p + n, l < 0 ? k : k + 1); }
  Wp opt(const std::string& n) const { return has(n) ? (*this)(n) : Wp(); }
};

// ---------------------------------------------------------------- temporaries (stream-ordered)
template <class T> inline T* tmp(size_t n) {
  T* p = nullptr;
  if (cudaMallocAsync(&p, std::max<size_t>(n, 1) * sizeof(T), STREAM) != cudaSuccess) {
    fprintf(stderr, "ofold: out of device memory (%.2f GB more wanted)\n", n * sizeof(T) / 1e9); lfExit(1);
  }
  return p;
}
inline float* tmpf(size_t n) { return tmp<float>(n); }
template <class T> inline void fr(T*& p) { if (p) CK(cudaFreeAsync(p, STREAM)); p = nullptr; }
inline void zero(void* p, size_t bytes) { CK(cudaMemsetAsync(p, 0, bytes, STREAM)); }
inline void copyD(float* d, const float* s, size_t n) { CK(cudaMemcpyAsync(d, s, n * 4, cudaMemcpyDeviceToDevice, STREAM)); }
template <class T> inline void copyT(T* d, const T* s, size_t n) { CK(cudaMemcpyAsync(d, s, n * sizeof(T), cudaMemcpyDeviceToDevice, STREAM)); }

// ---------------------------------------------------------------- element types
// The default path keeps the trunk's pair (and the recycled pair, the conditioner's pair, the confidence head's) in bf16,
// AlphaFold 3's activation precision, and hands a GEMM its LayerNorm's output in f16; --f32 keeps both in float32. A
// pair stage is written once over PT (float or bf16) with XT, its GEMM input, float or half alongside
using bf16 = __nv_bfloat16;
__device__ __forceinline__ float ldf(float v) { return v; }
__device__ __forceinline__ float ldf(half v) { return __half2float(v); }
__device__ __forceinline__ float ldf(bf16 v) { return __bfloat162float(v); }
template <class T> __device__ __forceinline__ T stf(float v);
template <> __device__ __forceinline__ float stf<float>(float v) { return v; }
template <> __device__ __forceinline__ half stf<half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ bf16 stf<bf16>(float v) { return __float2bfloat16_rn(v); }
template <class P> struct XOf { using T = half; };
template <> struct XOf<float> { using T = float; };

// ---------------------------------------------------------------- GEMM, row-major, torch weights
// Y[rows, out] = X[rows, in] W[out, in]^T (+ bias) + beta Y; TF32 unless EXACT (the activations' own products - attention,
// the triangle's contraction, the outer product - on the default path; a weight's GEMM takes the f16 one below)
inline bool EXACT = false;
inline void gemm(const float* X, const float* Wt, float* Y, size_t rows, int in, int out, const float* bias = nullptr,
                 float beta = 0.f, int ldx = 0, int ldy = 0, int ldw = 0);
__global__ void addBiasK(float* y, const float* b, size_t rows, int C, int ld) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  y[(t / C) * ld + t % C] += b[t % C];
}
inline void gemm(const float* X, const float* Wt, float* Y, size_t rows, int in, int out, const float* bias, float beta,
                 int ldx, int ldy, int ldw) {
  if (!rows || !out) return;
  const float one = 1.f;
  ldx = ldx ? ldx : in; ldy = ldy ? ldy : out; ldw = ldw ? ldw : in;
  const size_t step = (size_t)1 << 30;   // (cuBLAS takes an int row count)
  for (size_t r0 = 0; r0 < rows; r0 += step) {
    const int n = (int)std::min(step, rows - r0);
    if (EXACT)
      CB(cublasSgemm(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, Wt, ldw, X + r0 * ldx, ldx, &beta, Y + r0 * ldy, ldy));
    else
      CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, Wt, CUDA_R_32F, ldw, X + r0 * ldx, CUDA_R_32F, ldx,
                      &beta, Y + r0 * ldy, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  if (bias) addBiasK<<<blocks(rows * out), 256, 0, STREAM>>>(Y, bias, rows, out, ldy);
}
// the default path's GEMM: the weight's f16 mirror, X in f16 (a LayerNorm's output written so) or converted a page at a
// time from float or bf16, float32 accumulation and output. --f32 takes the float32 weight and a float X alone
template <class TX>
__global__ void toHalfRowsK(const TX* __restrict__ x, half* __restrict__ y, size_t rows, int in, int ldx) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)in) return;
  y[t] = __float2half_rn(ldf(x[(t / in) * ldx + t % in]));
}
template <class TX>
inline void gemm(const TX* X, const Wp& w, float* Y, size_t rows, int in, int out, const float* bias = nullptr,
                 float beta = 0.f, int ldx = 0, int ldy = 0, int ldw = 0) {
  if constexpr (std::is_same_v<TX, float>) {
    if (EXACT || !w.h) { gemm(X, (const float*)w, Y, rows, in, out, bias, beta, ldx, ldy, ldw); return; }
  } else {
    if (EXACT || !w.h) { fprintf(stderr, "ofold: a narrow GEMM input on the float32 path (%s)\n", w.name ? w.name->c_str() : "?"); lfExit(1); }
  }
  if (!rows || !out) return;
  const float one = 1.f;
  ldx = ldx ? ldx : in; ldy = ldy ? ldy : out; ldw = ldw ? ldw : in;
  if constexpr (std::is_same_v<TX, half>) {
    const size_t step = (size_t)1 << 30;
    for (size_t r0 = 0; r0 < rows; r0 += step) {
      const int n = (int)std::min(step, rows - r0);
      CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, w.h, CUDA_R_16F, ldw, X + r0 * ldx, CUDA_R_16F, ldx, &beta,
                      Y + r0 * ldy, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  } else {
    const size_t page = std::max<size_t>(1, std::min<size_t>(rows, ((size_t)64 << 20) / in));   // (the f16 copy of X, ~128 MB)
    half* xh = tmp<half>(page * in);
    for (size_t r0 = 0; r0 < rows; r0 += page) {
      const size_t n = std::min(page, rows - r0);
      toHalfRowsK<<<blocks(n * in), 256, 0, STREAM>>>(X + r0 * ldx, xh, n, in, ldx);
      CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)n, in, &one, w.h, CUDA_R_16F, ldw, xh, CUDA_R_16F, in, &beta,
                      Y + r0 * ldy, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    fr(xh);
  }
  if (bias) addBiasK<<<blocks(rows * out), 256, 0, STREAM>>>(Y, bias, rows, out, ldy);
}
// the router's logits: float32 on every path (routing near-ties are what a narrower product would move)
inline void gemmF32(const float* X, const float* Wt, float* Y, size_t rows, int in, int out) {
  if (!rows || !out) return;
  const float one = 1.f, zero_ = 0.f;
  CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)rows, in, &one, Wt, CUDA_R_32F, in, X, CUDA_R_32F, in, &zero_, Y,
                  CUDA_R_32F, out, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}
// C[b] (m x n, row-major, ldc) = A[b] (m x k, lda) B[b] (k x n, ldb) (transB: B[b] is n x k) - strided batch
inline void bgemm(const float* A, const float* B, float* C, int m, int n, int k, int batch, long long sA, long long sB,
                  long long sC, bool transB, int lda = 0, int ldb = 0, int ldc = 0, float beta = 0.f) {
  const float one = 1.f;
  lda = lda ? lda : k; ldb = ldb ? ldb : (transB ? k : n); ldc = ldc ? ldc : n;
  // row-major C = A B  <=>  column-major C^T = B^T A^T
  if (EXACT)
    CB(cublasSgemmStridedBatched(H, transB ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, ldb, sB, A, lda, sA,
                                 &beta, C, ldc, sC, batch));
  else
    CB(cublasGemmStridedBatchedEx(H, transB ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, B, CUDA_R_32F, ldb, sB,
                                  A, CUDA_R_32F, lda, sA, &beta, C, CUDA_R_32F, ldc, sC, batch,
                                  CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// row-major C (m x n) = A^T B with A (k x m), B (k x n)
inline void gemmTN(const float* A, const float* B, float* C, int m, int n, int k, int lda, int ldb, int ldc) {
  const float one = 1.f, zero_ = 0.f;
  if (EXACT) CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &one, B, ldb, A, lda, &zero_, C, ldc));
  else CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n, m, k, &one, B, CUDA_R_32F, ldb, A, CUDA_R_32F, lda, &zero_, C,
                       CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// ---------------------------------------------------------------- LayerNorm (torch: biased variance, eps 1e-5)
// y = (x - mean) rsqrt(var + eps) (* w) (+ b); a warp a row (some calls are in place: x and y may be one array)
template <class TI, class TO>
__global__ void lnK(const TI* x, TO* y, size_t rows, int C, int ldx, int ldy,
                    const float* __restrict__ w, const float* __restrict__ b, float eps) {
  size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const TI* xr = x + r * ldx;
  float s = 0.f;
  for (int c = lane; c < C; c += 32) s += ldf(xr[c]);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mu = s / C;
  float v = 0.f;
  for (int c = lane; c < C; c += 32) { float d = ldf(xr[c]) - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float inv = rsqrtf(v / C + eps);
  TO* yr = y + r * ldy;
  for (int c = lane; c < C; c += 32) {
    float t = (ldf(xr[c]) - mu) * inv;
    if (w) t *= w[c];
    if (b) t += b[c];
    yr[c] = stf<TO>(t);
  }
}
template <class TI, class TO>
inline void ln(const TI* x, TO* y, size_t rows, int C, const float* w = nullptr, const float* b = nullptr,
               int ldx = 0, int ldy = 0, float eps = 1e-5f) {
  if (!rows) return;
  lnK<<<blocks(rows * 32), 256, 0, STREAM>>>(x, y, rows, C, ldx ? ldx : C, ldy ? ldy : C, w, b, eps);
}

// ---------------------------------------------------------------- elementwise
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
// y = act(a) * b (act 0 sigmoid, 1 silu, 2 none); with optional per-row mask
__global__ void gateK(float* y, const float* a, const float* b, size_t n, int act, const float* rowMask, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  float g = act == 0 ? sigm(a[t]) : act == 1 ? silu(a[t]) : a[t];
  float v = g * b[t];
  if (rowMask) v *= rowMask[t / C];
  y[t] = v;
}
inline void gate(float* y, const float* a, const float* b, size_t n, int act, const float* rowMask = nullptr, int C = 1) {
  if (n) gateK<<<blocks(n), 256, 0, STREAM>>>(y, a, b, n, act, rowMask, C);
}
// y[r, c] (+)= x[r, c] * s[r] (s may be null: 1)
__global__ void scaleRowsK(float* y, const float* x, const float* s, size_t rows, int C, int accumulate) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  float v = x[t] * (s ? s[t / C] : 1.f);
  y[t] = accumulate ? y[t] + v : v;
}
inline void scaleRows(float* y, const float* x, const float* s, size_t rows, int C, bool acc = false) {
  if (rows) scaleRowsK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, s, rows, C, acc ? 1 : 0);
}
template <class TY, class TX>
__global__ void addK(TY* y, const TX* x, size_t n, float a) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = stf<TY>(ldf(y[t]) + a * ldf(x[t]));
}
template <class TY, class TX>
inline void add(TY* y, const TX* x, size_t n, float a = 1.f) { if (n) addK<<<blocks(n), 256, 0, STREAM>>>(y, x, n, a); }
__global__ void reluK(float* y, const float* x, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = fmaxf(x[t], 0.f);
}
inline void relu(float* y, const float* x, size_t n) { if (n) reluK<<<blocks(n), 256, 0, STREAM>>>(y, x, n); }
// y = x * sigmoid(g + gb) elementwise over rows x C, g with leading dim ldg
__global__ void mulSigK(float* y, const float* g, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] *= sigm(g[t]);
}
inline void mulSig(float* y, const float* g, size_t n) { if (n) mulSigK<<<blocks(n), 256, 0, STREAM>>>(y, g, n); }
// a strided copy: dst (contiguous over d0 x d1 x d2) [i0, i1, i2] = src[i0 s0 + i1 s1 + i2 s2]
template <class TD, class TS>
__global__ void permK(TD* dst, const TS* src, long long d1, long long d2, long long s0, long long s1, long long s2,
                      size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  long long i2 = t % d2, r = t / d2, i1 = r % d1, i0 = r / d1;
  dst[t] = stf<TD>(ldf(src[i0 * s0 + i1 * s1 + i2 * s2]));
}
template <class TD, class TS>
inline void perm(TD* dst, const TS* src, long long d0, long long d1, long long d2, long long s0, long long s1,
                 long long s2) {
  size_t n = (size_t)(d0 * d1 * d2);
  if (n) permK<<<blocks(n), 256, 0, STREAM>>>(dst, src, d1, d2, s0, s1, s2, n);
}
// rows gathered: y[r] = x[idx[r]] (idx < 0: zeros); width C
__global__ void gatherRowsK(float* y, const float* x, const int* idx, size_t rows, int C, int ldx) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  size_t r = t / C; int c = (int)(t % C);
  int s = idx[r];
  y[t] = s < 0 ? 0.f : x[(size_t)s * ldx + c];
}
inline void gatherRows(float* y, const float* x, const int* idx, size_t rows, int C, int ldx = 0) {
  if (rows) gatherRowsK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, idx, rows, C, ldx ? ldx : C);
}
// y[r] += x[idx[r]] (idx < 0: nothing)
__global__ void addGatherK(float* y, const float* x, const int* idx, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)C) return;
  int s = idx[t / C];
  if (s >= 0) y[t] += x[(size_t)s * C + t % C];
}
inline void addGather(float* y, const float* x, const int* idx, size_t rows, int C) {
  if (rows) addGatherK<<<blocks(rows * C), 256, 0, STREAM>>>(y, x, idx, rows, C);
}

// ---------------------------------------------------------------- attention
// o[b, i, h, :] = softmax_j(q[b,i,h,:].k[b,j,h,:] / sqrt(D) + bias[b % bP, h, i, j], key mask) v[b, j, h, :]
// masked keys are -inf; a row with no unmasked key gives zero (OFold's multihead_attention). A warp a (b, h, i).
struct AttnP {
  const float *q, *k, *v; float* o;
  int B, Lq, Lk, H, D;
  long long ldq, ldk, ldv, ldo;            // per position (row) strides; head h at +h*D
  const float* bias; int bP; long long bB, bH, bQ, bK;
  const half* biasH;                       // (or the bias in f16: the token refiner's, on the default path)
  const float* mask; int mP; long long mB, mQ, mK;   // 1 keep, 0 masked
};
__global__ void __launch_bounds__(128) attnK(AttnP p) {
  size_t w = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (w >= (size_t)p.B * p.H * p.Lq) return;
  const int i = (int)(w % p.Lq); const size_t bh = w / p.Lq;
  const int h = (int)(bh % p.H), b = (int)(bh / p.H);
  const float scale = rsqrtf((float)p.D);
  const float* qr = p.q + ((size_t)b * p.Lq + i) * p.ldq + (size_t)h * p.D;
  float q0 = lane < p.D ? qr[lane] : 0.f, q1 = lane + 32 < p.D ? qr[lane + 32] : 0.f;
  const float* kb = p.k + (size_t)b * p.Lk * p.ldk + (size_t)h * p.D;
  const float* vb = p.v + (size_t)b * p.Lk * p.ldv + (size_t)h * p.D;
  const long long bo = (long long)(b % p.bP) * p.bB + h * p.bH + (long long)i * p.bQ;
  const float* biasRow = p.bias ? p.bias + bo : nullptr;
  const half* biasRowH = p.biasH ? p.biasH + bo : nullptr;
  const float* maskRow = p.mask ? p.mask + (long long)(b % p.mP) * p.mB + (long long)i * p.mQ : nullptr;
  float m = -1e30f, l = 0.f, o0 = 0.f, o1 = 0.f;
  for (int j0 = 0; j0 < p.Lk; j0 += 32) {
    const int j = j0 + lane;
    const int jj = min(j, p.Lk - 1);
    const bool valid = j < p.Lk && (!maskRow || maskRow[(long long)jj * p.mK] != 0.f);
    const float* kr = kb + (size_t)jj * p.ldk;
    float acc = 0.f;
    for (int d = 0; d < p.D; ++d) {
      float qd = __shfl_sync(0xffffffffu, d < 32 ? q0 : q1, d & 31);
      acc += qd * kr[d];
    }
    const float s = valid ? acc * scale + (biasRow ? biasRow[(long long)jj * p.bK] : biasRowH ? __half2float(biasRowH[(long long)jj * p.bK]) : 0.f) : -INFINITY;
    float mx = s;
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float mNew = fmaxf(m, mx);
    const float pj = s == -INFINITY ? 0.f : expf(s - mNew);
    const float alpha = expf(m - mNew);
    float ps = pj;
    for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
    l = l * alpha + ps; o0 *= alpha; o1 *= alpha; m = mNew;
    const int n = min(32, p.Lk - j0);
    for (int t = 0; t < n; ++t) {
      float pt = __shfl_sync(0xffffffffu, pj, t);
      if (pt != 0.f) {
        const float* vr = vb + (size_t)(j0 + t) * p.ldv;
        if (lane < p.D) o0 += pt * vr[lane];
        if (lane + 32 < p.D) o1 += pt * vr[lane + 32];
      }
    }
  }
  const float inv = l > 0.f ? 1.f / l : 0.f;
  float* orow = p.o + ((size_t)b * p.Lq + i) * p.ldo + (size_t)h * p.D;
  if (lane < p.D) orow[lane] = o0 * inv;
  if (lane + 32 < p.D) orow[lane + 32] = o1 * inv;
}
// the same attention a block of AQ query rows at a time (two a warp), each key tile staged once in shared memory for all
// of them: a lane scores one key of the tile against a query, the warp then accumulates the tile's values over the
// head's dimensions. DP: the head width rounded up to 32 (32 or 64)
constexpr int AQ = 16, AK = 32;
template <int DP>
__global__ void __launch_bounds__(256) attnTileK(AttnP p) {
  __shared__ float Qs[AQ][DP];
  __shared__ float Ks[AK][DP + 1];
  __shared__ float Vs[AK][DP + 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.y, b = blockIdx.z, i0 = blockIdx.x * AQ;
  const int D = p.D;
  const float scale = rsqrtf((float)D);
  for (int q = threadIdx.x; q < AQ * DP; q += 256) {
    const int r = q / DP, d = q % DP, i = min(i0 + r, p.Lq - 1);
    Qs[r][d] = d < D ? p.q[((size_t)b * p.Lq + i) * p.ldq + (size_t)h * D + d] * scale : 0.f;
  }
  const float* kb = p.k + (size_t)b * p.Lk * p.ldk + (size_t)h * D;
  const float* vb = p.v + (size_t)b * p.Lk * p.ldv + (size_t)h * D;
  float m[2], l[2], o[2][DP / 32];
  const float* biasRow[2]; const half* biasRowH[2]; const float* maskRow[2];
  for (int r = 0; r < 2; ++r) {
    const int i = min(i0 + warp * 2 + r, p.Lq - 1);
    m[r] = -1e30f; l[r] = 0.f;
    for (int c = 0; c < DP / 32; ++c) o[r][c] = 0.f;
    const long long bo = (long long)(b % p.bP) * p.bB + h * p.bH + (long long)i * p.bQ;
    biasRow[r] = p.bias ? p.bias + bo : nullptr;
    biasRowH[r] = p.biasH ? p.biasH + bo : nullptr;
    maskRow[r] = p.mask ? p.mask + (long long)(b % p.mP) * p.mB + (long long)i * p.mQ : nullptr;
  }
  for (int j0 = 0; j0 < p.Lk; j0 += AK) {
    __syncthreads();
    for (int q = threadIdx.x; q < AK * DP; q += 256) {
      const int r = q / DP, d = q % DP, j = min(j0 + r, p.Lk - 1);
      Ks[r][d] = d < D ? kb[(size_t)j * p.ldk + d] : 0.f;
      Vs[r][d] = d < D ? vb[(size_t)j * p.ldv + d] : 0.f;
    }
    __syncthreads();
    const int j = j0 + lane, jj = min(j, p.Lk - 1);
    const int n = min(AK, p.Lk - j0);
    for (int r = 0; r < 2; ++r) {
      const int qr = warp * 2 + r;
      float acc = 0.f;
#pragma unroll
      for (int d = 0; d < DP; ++d) acc += Qs[qr][d] * Ks[lane][d];
      const bool valid = j < p.Lk && (!maskRow[r] || maskRow[r][(long long)jj * p.mK] != 0.f);
      const float sc = valid ? acc + (biasRow[r] ? biasRow[r][(long long)jj * p.bK] : biasRowH[r] ? __half2float(biasRowH[r][(long long)jj * p.bK]) : 0.f) : -INFINITY;
      float mx = sc;
      for (int w = 16; w; w >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w));
      const float mNew = fmaxf(m[r], mx);
      const float pj = sc == -INFINITY ? 0.f : expf(sc - mNew);
      const float alpha = expf(m[r] - mNew);
      float ps = pj;
      for (int w = 16; w; w >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, w);
      l[r] = l[r] * alpha + ps; m[r] = mNew;
#pragma unroll
      for (int c = 0; c < DP / 32; ++c) o[r][c] *= alpha;
      for (int t = 0; t < n; ++t) {
        const float pt = __shfl_sync(0xffffffffu, pj, t);
#pragma unroll
        for (int c = 0; c < DP / 32; ++c) o[r][c] += pt * Vs[t][lane + 32 * c];
      }
    }
  }
  for (int r = 0; r < 2; ++r) {
    const int i = i0 + warp * 2 + r;
    if (i >= p.Lq) continue;
    const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
    float* orow = p.o + ((size_t)b * p.Lq + i) * p.ldo + (size_t)h * D;
#pragma unroll
    for (int c = 0; c < DP / 32; ++c) {
      if (lane + 32 * c < D) orow[lane + 32 * c] = o[r][c] * inv;
    }
  }
}
inline void attention(const AttnP& p) {
  if (p.D > 64) { fprintf(stderr, "ofold attention: head width %d > 64\n", p.D); lfExit(1); }
  if (!p.B || !p.Lq || !p.H) return;
  if (p.B > 65535 || p.H > 65535) {
    size_t warps = (size_t)p.B * p.H * p.Lq;
    attnK<<<blocks(warps * 32, 128), 128, 0, STREAM>>>(p);
    return;
  }
  dim3 grid((p.Lq + AQ - 1) / AQ, p.H, p.B);
  if (p.D <= 32) attnTileK<32><<<grid, 256, 0, STREAM>>>(p);
  else attnTileK<64><<<grid, 256, 0, STREAM>>>(p);
}

// softmax over the last axis, in place: rows x n; mask (rows broadcast by period, n) replaces a masked logit with `fill`
__global__ void softmaxRowsK(float* x, size_t rows, int n, const float* mask, size_t maskPeriod, float fill) {
  size_t r = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (r >= rows) return;
  float* xr = x + r * n;
  const float* mr = mask ? mask + (r % maskPeriod) * n : nullptr;
  float mx = -INFINITY;
  for (int c = lane; c < n; c += 32) { float v = mr && mr[c] == 0.f ? fill : xr[c]; xr[c] = v; mx = fmaxf(mx, v); }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float s = 0.f;
  for (int c = lane; c < n; c += 32) { float e = expf(xr[c] - mx); xr[c] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  for (int c = lane; c < n; c += 32) xr[c] /= s;
}
inline void softmaxRows(float* x, size_t rows, int n, const float* mask = nullptr, size_t maskPeriod = 1, float fill = 0.f) {
  if (rows) softmaxRowsK<<<blocks(rows * 32), 256, 0, STREAM>>>(x, rows, n, mask, maskPeriod, fill);
}

// ---------------------------------------------------------------- host helpers
inline std::vector<float> down(const float* d, size_t n) {
  std::vector<float> h(n); if (n) CK(cudaMemcpyAsync(h.data(), d, n * 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM)); return h;
}
template <class T> inline T* up(const std::vector<T>& h) {   // (synchronous: h may be a temporary)
  T* d = tmp<T>(h.size());
  if (!h.empty()) { CK(cudaStreamSynchronize(STREAM)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
  return d;
}

}  // namespace ofo
