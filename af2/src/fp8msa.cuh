// The MSA16 stack's four GEMMs on the FP8 tensor cores, where the card has them (fp8Tensor: compute capability 8.9 on):
// the row and column attention's q/k/v/gate projections, and the MSA transition's two layers. The LayerNorm'd rows are
// written e4m3 as they are (an LN's output sits within e4m3's range: 2^-6 .. 448 at 3 bits of mantissa), the weights
// once at a power-of-two scale that fills the range (undone by alpha), the transition's ReLU'd intermediate e4m3 at
// MID_SCALE (the bias and alpha carry it, so no cuBLASLt output scale is relied on), and each GEMM's output what the
// next kernel reads: f16 q/k/v/gate for the flash kernel, bf16 into the MSA for the transition's second layer (beta 1,
// its bias in the epilogue). cuBLASLt's TN form, as the outer product mean's and the triangle's FP8 contractions.
//
// Emulated on an A100 first (LF_FP8_EMULATE, a build switch: the e4m3 operands widened to 16 bits for the f16 GEMMs,
// an e4m3 output rounded from f16) - the same roundings, without the speed. The earlier emulation (README, "Emulated and
// not taken") measured 5CAJ and 1TIM with their alignments 0.015-0.025 A from the f16 build, which this takes.
#pragma once
#include "fast.cuh"
#include "../../af3/src/tricontract.cuh"

#ifndef LF_FP8_EMULATE
#define LF_FP8_EMULATE 0
#endif
namespace f8m {
using F8 = __nv_fp8_e4m3;
// the activations' power-of-two scales into e4m3 (normal from 2^-6, 448 at most): a LayerNorm'd row on 5CAJ's alignment is
// 0.04-0.2 typical and 6.7 at most with 1% of it under 0.003, so x16; the transition's ReLU'd intermediate reaches 22, so x8.
// Each is undone by the next GEMM's alpha (an f16 or bf16 output) or carried by the bias (an e4m3 one)
constexpr float XN_SCALE = 16.f, MID_SCALE = 8.f;
inline bool on() {
  static const bool v = (fp8Tensor() || LF_FP8_EMULATE) && !proc().noFp8 && !proc().f32;     // (--no-fp8 and --f32: the emulated forms too)
  return v;
}
__global__ void absMaxHalfK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));     // (non-negative floats order as their bits)
}
// w [in][out] (f16) -> wt [out][in] (e4m3, scaled by s): the K-contiguous operand cuBLASLt's FP8 GEMM takes
__global__ void toF8TK(const half* __restrict__ w, F8* __restrict__ wt, int in, int out, float s) {
  __shared__ float tile[32][33];
  const int i0 = blockIdx.y * 32, o0 = blockIdx.x * 32;
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int i = i0 + y, o = o0 + threadIdx.x;
    tile[y][threadIdx.x] = i < in && o < out ? __half2float(w[(size_t)i * out + o]) * s : 0.f;
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8) {
    const int o = o0 + y, i = i0 + threadIdx.x;
    if (o < out && i < in) wt[(size_t)o * in + i] = F8(tile[threadIdx.x][y]);
  }
}
// (emulation: an e4m3 [out][in] weight back to a 16-bit [in][out] one, the scale undone - the rounding kept)
template <class T> __global__ void f8TBackK(const F8* __restrict__ wt, T* __restrict__ w, int in, int out, float inv) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)in * out) return;
  const int i = (int)(t / out), o = (int)(t % out);
  const float v = (float)wt[(size_t)o * in + i] * inv;
  if constexpr (std::is_same_v<T, half>) w[t] = __float2half(v); else w[t] = __float2bfloat16(v);
}
template <class T> __global__ void f8ToK(const F8* __restrict__ x, T* __restrict__ y, size_t n, float s) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  if constexpr (std::is_same_v<T, half>) y[t] = __float2half((float)x[t] * s); else y[t] = __float2bfloat16((float)x[t] * s);
}
__global__ void halfToF8K(const half* __restrict__ x, F8* __restrict__ y, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = F8(__half2float(x[t]));
}
__global__ void bf16ToF8K(const __nv_bfloat16* __restrict__ x, F8* __restrict__ y, size_t n) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = F8(__bfloat162float(x[t]));
}
__global__ void scaleBiasK(const float* __restrict__ b, float* __restrict__ out, int n, float s) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = b[t] * s;
}
struct W { const F8* wt = nullptr; float inv = 1.f; const half* w16h = nullptr; const __nv_bfloat16* w16b = nullptr; };
// a weight [in][out] (f16, the --fast re-laid one) as e4m3 [out][in] at a power-of-two scale, once a weight for the
// process - keyed by NAME: a served process rebuilds its derived f16 weights (PH) each job, so their pointers change
inline const W& weight(const std::string& key, const half* w, int in, int out) {
  static LF_TLS std::map<std::string, W> cache;
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  unsigned* dm = scratch<unsigned>("f8.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  absMaxHalfK<<<256, 256, 0, STREAM>>>(w, (size_t)in * out, dm);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));         // (once a weight, in the warm-up or the first pass - never inside a capture)
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= 448.f) ++k; while (mx * ldexpf(1.f, k) > 448.f) --k; }
  W r; r.inv = ldexpf(1.f, -k);
  F8* wt = wpool<F8>((size_t)in * out);
  dim3 g((out + 31) / 32, (in + 31) / 32), b(32, 8);
  toF8TK<<<g, b, 0, STREAM>>>(w, wt, in, out, ldexpf(1.f, k));
  r.wt = wt;
  if (LF_FP8_EMULATE || !fp8Tensor()) {
    half* wh = wpool<half>((size_t)in * out); __nv_bfloat16* wb = wpool<__nv_bfloat16>((size_t)in * out);
    f8TBackK<half><<<blocks((size_t)in * out), 256, 0, STREAM>>>(wt, wh, in, out, r.inv);
    f8TBackK<__nv_bfloat16><<<blocks((size_t)in * out), 256, 0, STREAM>>>(wt, wb, in, out, r.inv);
    r.w16h = wh; r.w16b = wb;
  }
  return cache[key] = r;
}
inline const float* scaledBias(const float* b, int n, float s) {
  if (s == 1.f) return b;
  static LF_TLS std::map<std::pair<const float*, float>, float*> cache;
  auto it = cache.find({b, s});
  if (it != cache.end()) return it->second;
  float* out = wpool<float>(n);
  scaleBiasK<<<blocks(n), 256, 0, STREAM>>>(b, out, n, s);
  return cache[{b, s}] = out;
}
// Y[rows, out] (f16, bf16 or e4m3) = alpha X8[rows, in] W^T (+ bias) (ReLU) (+ beta Y); alpha the X's scale undone
// (the weight's is undone here)
inline void gemm(const F8* X, const W& w, void* Y, cudaDataType yt, size_t rows, int in, int out, const float* biasF,
                 bool relu, float beta, float alpha = 1.f) {
  if (LF_FP8_EMULATE || !fp8Tensor()) {     // (the 16-bit GEMM on the e4m3-rounded operands, X's scale undone as it widens;
                                           // the widened weight already carries its own scale undone)
    if (yt == CUDA_R_16BF) {
      __nv_bfloat16* xb = scratch<__nv_bfloat16>("f8.emx", rows * in);
      f8ToK<__nv_bfloat16><<<blocks(rows * in), 256, 0, STREAM>>>(X, xb, rows * in, alpha);
      ltGemm(xb, w.w16b, Y, false, rows, in, out, biasF, relu, beta, 0, 0, true);
      return;
    }
    half* xh = scratch<half>("f8.emx", rows * in);
    f8ToK<half><<<blocks(rows * in), 256, 0, STREAM>>>(X, xh, rows * in, alpha);
    if (yt == CUDA_R_16F) { ltGemm(xh, w.w16h, Y, true, rows, in, out, biasF, relu, beta, 0, 0, false); return; }
    half* yh = scratch<half>("f8.emy", rows * out);
    ltGemm(xh, w.w16h, yh, true, rows, in, out, biasF, relu, 0.f, 0, 0, false);
    halfToF8K<<<blocks(rows * out), 256, 0, STREAM>>>(yh, (F8*)Y, rows * out);
    return;
  }
  static LF_TLS bool noF8Out = false;
  if (yt == CUDA_R_8F_E4M3 && noF8Out) {
    __nv_bfloat16* y16 = scratch<__nv_bfloat16>("f8.y16", rows * out);
    gemm(X, w, y16, CUDA_R_16BF, rows, in, out, biasF, relu, 0.f, alpha);
    bf16ToF8K<<<blocks(rows * out), 256, 0, STREAM>>>(y16, (F8*)Y, rows * out);
    return;
  }
  alpha *= w.inv;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<size_t, int, int, int, int, bool>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  const int epi = biasF ? (relu ? 2 : 1) : (relu ? 3 : 0);
  const cudaDataType bt = yt == CUDA_R_16F ? CUDA_R_16F : CUDA_R_16BF;
  const void* bias = !biasF ? nullptr : yt == CUDA_R_16F ? biasFor(biasF, out, true) : biasForBf16(biasF, out);
  auto key = std::make_tuple(rows, in, out, (int)yt, epi, beta != 0.f);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    const int8_t fast = 1;      // (Hopper's fast accumulation; elsewhere ignored)
    cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast));
    cublasLtEpilogue_t e = epi == 1 ? CUBLASLT_EPILOGUE_BIAS : epi == 2 ? CUBLASLT_EPILOGUE_RELU_BIAS
                         : epi == 3 ? CUBLASLT_EPILOGUE_RELU : CUBLASLT_EPILOGUE_DEFAULT;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
    if (bias) {
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
      CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    // col-major: C^T (out x rows) = W^T (out x in) X^T (in x rows); A stored (in x out) K-contiguous = wt [out][in]
    CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, in, out, in));
    CB(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, in, (uint64_t)rows, in));
    // (an e4m3 output: C is a 16-bit layout over the same memory - never read at beta 0 - and D the e4m3 one)
    CB(cublasLtMatrixLayoutCreate(&pl.lc, yt == CUDA_R_8F_E4M3 ? CUDA_R_16BF : yt, out, (uint64_t)rows, out));
    CB(cublasLtMatrixLayoutCreate(&pl.ld, yt, out, (uint64_t)rows, out));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[4]; int got = 0;
    for (size_t ws : { (size_t)0, (size_t)32 << 20 }) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 4, res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        pl.algo = res[0].algo; pl.ws = res[0].workspaceSize; break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) {
      if (yt == CUDA_R_8F_E4M3) {      // (this cuBLASLt has no such form: bf16 out, converted - a pass more, said once)
        static LF_TLS bool said = false;
        if (!said) { fprintf(stderr, "af2: cuBLASLt has no FP8 GEMM with an e4m3 output here; its bf16 output converted\n"); said = true; }
        __nv_bfloat16* y16 = scratch<__nv_bfloat16>("f8.y16", rows * out);
        gemm(X, w, y16, CUDA_R_16BF, rows, in, out, biasF, relu, 0.f, alpha / w.inv);   // (alpha carries w.inv here)
        bf16ToF8K<<<blocks(rows * out), 256, 0, STREAM>>>(y16, (F8*)Y, rows * out);
        cublasLtMatmulDescDestroy(pl.op); cublasLtMatrixLayoutDestroy(pl.la); cublasLtMatrixLayoutDestroy(pl.lb);
        cublasLtMatrixLayoutDestroy(pl.lc); cublasLtMatrixLayoutDestroy(pl.ld);
        return;
      }
      fprintf(stderr, "no cuBLASLt FP8 algorithm for the MSA GEMM %zu x %d x %d (output type %d, epilogue %d, beta %g)\n",
              rows, in, out, (int)yt, epi, beta);
      lfExit(1);
    }
    it = plans.emplace(key, pl).first;
  }
  const Plan& pl = it->second;
  if (bias) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  void* ws = pl.ws ? scratch<unsigned char>("f8.ws", pl.ws) : nullptr;
  // (C is not read at beta 0, and with an e4m3 output its layout (bf16) is not D's: CUDA 13.4's cuBLASLt refuses C = Y there
  // - CUBLAS_STATUS_INVALID_VALUE, every call then on the bf16 route below - where a null C is accepted by every version)
  if (cublasStatus_t st = cublasLtMatmul(lt, pl.op, &alpha, w.wt, pl.la, X, pl.lb, &beta, beta == 0.f ? nullptr : Y, pl.lc, Y, pl.ld, &pl.algo, ws, pl.ws, STREAM);
      st != CUBLAS_STATUS_SUCCESS) {
    if (yt == CUDA_R_8F_E4M3) {      // (offered by the heuristic and refused by the matmul - an RTX PRO 6000, status 7: the bf16 route)
      static LF_TLS bool said = false;
      if (!said) { fprintf(stderr, "af2: cuBLASLt refused the FP8 GEMM with an e4m3 output (%d); its bf16 output converted\n", (int)st); said = true; }
      noF8Out = true;
      __nv_bfloat16* y16 = scratch<__nv_bfloat16>("f8.y16", rows * out);
      gemm(X, w, y16, CUDA_R_16BF, rows, in, out, biasF, relu, 0.f, alpha / w.inv);
      bf16ToF8K<<<blocks(rows * out), 256, 0, STREAM>>>(y16, (F8*)Y, rows * out);
      return;
    }
    fprintf(stderr, "cuBLASLt FP8 %d: the MSA GEMM %zu x %d x %d (output type %d, epilogue %d, beta %g)\n", (int)st, rows, in, out, (int)yt, epi, beta);
    lfExit(1);
  }
}

// ---- the MSA transition in one kernel on e4m3 MMAs (sm_89 on; measured on a Colab RTX PRO 6000): fusedTransitionSplitK's
// form - a pair of warps shares 16 rows and splits a 32-column chunk of the intermediate, then takes the whole chunk
// against its half of W2 - with the LayerNorm'd rows e4m3 at XN_SCALE (taken as emitted, or normalised here), the
// weights e4m3 at their power-of-two scales (W1 [I][C] n-major, W2 [C][I]: both k-contiguous, so every fragment is a
// plain ldmatrix over 16-byte pieces - there is no 8-bit ldmatrix.trans), the ReLU'd intermediate e4m3 at MID_SCALE, the
// second layer accumulated in f32 (in f16 it overflowed: the operands carry their scales, up to 448 each, over 1,024 terms).
// Half the f16 kernel's shared memory (48 KB a block against 99) and half its MMAs.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && LF_FP8_ATTN
#define LF_T8_DEVICE 1
#else
#define LF_T8_DEVICE 0
#endif
constexpr int T8_NC = 32;
template <int C, int WM> __host__ __device__ constexpr size_t t8Smem() {
  constexpr size_t xs = (size_t)16 * WM * C, hs = (size_t)2 * 16 * WM * T8_NC;
  return (xs > hs ? xs : hs) + 2 * ((size_t)T8_NC * C + (size_t)C * T8_NC);
}
template <int C, int WM>
__global__ void __launch_bounds__(WM * 64, 1) transition8K(float* __restrict__ xf, const F8* __restrict__ xn8,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ W1t, const F8* __restrict__ W2t,
    size_t rows, int I, const float* __restrict__ b1, const float* __restrict__ b2, float s1, float s2) {
#if LF_T8_DEVICE
  constexpr int NC = T8_NC, WARPS = 2 * WM, NTH = 32 * WARPS, R = 16 * WM, KS = C / 32, NTO = C / 16;
  static_assert(C == 256, "the MSA's width: a warp's row is 8 channels a lane");
  constexpr size_t XS = (size_t)R * C > (size_t)2 * R * NC ? (size_t)R * C : (size_t)2 * R * NC;
  constexpr size_t STAGE = (size_t)NC * C + (size_t)C * NC;
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* x = reinterpret_cast<__nv_bfloat16*>(xf);
  unsigned char* Xs = smem;                    // [R][C] bytes (16-byte chunks ^ row & 7), then the intermediate [2][R][NC]
  unsigned char* stages = smem + XS;
  auto W1s = [&](int s) { return stages + s * STAGE; };              // [NC n][C k], chunk ^ (n & 7)
  auto W2s = [&](int s) { return stages + s * STAGE + NC * C; };     // [C n][NC k], chunk ^ ((n >> 2) & 1)
  auto swX = [](int r, int c) { return r * C + ((((c >> 4) ^ r) & 15) << 4) + (c & 15); };
  auto swH = [](int r, int c) { return r * NC + ((((c >> 4) ^ (r >> 2)) & 1) << 4) + (c & 15); };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I / NC;
  constexpr int IT1 = NC * (C / 16) / NTH, IT2 = C * (NC / 16) / NTH;
  static_assert(NC * (C / 16) % NTH == 0 && C * (NC / 16) % NTH == 0, "whole stage loads");
  auto issue = [&](int j, int st) {
    unsigned char *a = W1s(st), *w2 = W2s(st);
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int t = it * NTH + (int)threadIdx.x, n = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(a + swX(n, c), W1t + ((size_t)j * NC + n) * C + c, true);
    }
#pragma unroll
    for (int it = 0; it < IT2; ++it) {
      const int t = it * NTH + (int)threadIdx.x, n = t / (NC / 16), c = (t % (NC / 16)) * 16;
      cpAsync16(w2 + swH(n, c), W2t + (size_t)n * I + (size_t)j * NC + c, true);
    }
    cpCommit();
  };
  issue(0, 0);
  // the LN'd rows, e4m3 at XN_SCALE: a warp a row, 8 channels a lane
  for (int r = warp; r < R; r += WARPS) {
    const size_t row = row0 + r;
    const int c = lane * 8;
    if (xn8) {
      const uint2 v = row < rows ? *reinterpret_cast<const uint2*>(xn8 + row * C + c) : make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(Xs + swX(r, c)) = v;
      continue;
    }
    float v[8];
    if (row < rows) {
      const uint4 u = *reinterpret_cast<const uint4*>(x + row * C + c);
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(p[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = 0.f;
    }
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) s += v[e];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s / C;
    float q = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    const float inv = rsqrtf(q / C + 1e-5f);
    float sc[8], of[8];
    *reinterpret_cast<float4*>(sc) = __ldg(reinterpret_cast<const float4*>(lnScale + c));
    *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(lnScale + c + 4));
    *reinterpret_cast<float4*>(of) = __ldg(reinterpret_cast<const float4*>(lnOffset + c));
    *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(lnOffset + c + 4));
    uint2 o2;
    unsigned short* op = reinterpret_cast<unsigned short*>(&o2);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a = ((v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e]) * XN_SCALE;
      const float b = ((v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]) * XN_SCALE;
      op[e] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint2*>(Xs + swX(r, c)) = o2;
  }
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + swX(wm * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
  float acc[NTO][4] = {};
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();                 // chunk j's weights landed; every warp done with chunk j - 1's stage and j - 2's intermediate
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char *a = W1s(st), *w2 = W2s(st);
    unsigned char* Hs = Xs + st * R * NC;
    float ha[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {            // this warp's 16 of the chunk's 32 columns
      uint32_t fb[4];
      ldsm4(fb, a + swX(wn * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 32 + ((lane >> 3) & 1) * 16));
      mma8f(ha[0], xa[ks], fb[0], fb[1]); mma8f(ha[1], xa[ks], fb[2], fb[3]);
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c = wn * 16 + nt * 8 + tig * 2;
      const float bb0 = b1[j * NC + c], bb1 = b1[j * NC + c + 1];
      const float2 lo = make_float2(fmaxf(ha[nt][0] * s1 + bb0, 0.f) * MID_SCALE, fmaxf(ha[nt][1] * s1 + bb1, 0.f) * MID_SCALE);
      const float2 hi = make_float2(fmaxf(ha[nt][2] * s1 + bb0, 0.f) * MID_SCALE, fmaxf(ha[nt][3] * s1 + bb1, 0.f) * MID_SCALE);
      *reinterpret_cast<unsigned short*>(Hs + swH(wm * 16 + g, c)) = __nv_cvt_float2_to_fp8x2(lo, __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<unsigned short*>(Hs + swH(wm * 16 + g + 8, c)) = __nv_cvt_float2_to_fp8x2(hi, __NV_SATFINITE, __NV_E4M3);
    }
    asm volatile("barrier.cta.sync %0, 64;" ::"r"(1 + wm) : "memory");     // the pair's two halves
    uint32_t pa[4];
    ldsm4(pa, Hs + swH(wm * 16 + (lane & 15), (lane >> 4) * 16));
#pragma unroll
    for (int et = 0; et < NTO; et += 2) {
      uint32_t vb[4];
      ldsm4(vb, w2 + swH(wn * (C / 2) + et * 8 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) * 16));
      mma8f(acc[et], pa, vb[0], vb[1]); mma8f(acc[et + 1], pa, vb[2], vb[3]);
    }
  }
  // the residual, 64 columns a pass through the shared memory (free once every warp is past its last chunk)
  __syncthreads();
  constexpr int LDY = 64 + 4;
  float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * LDY;
  static_assert((size_t)WARPS * 16 * LDY * 4 <= XS + 2 * STAGE, "the staging fits");
#pragma unroll
  for (int q = 0; q < C / 128; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < 8; ++e8) {
      const int c = e8 * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[q * 8 + e8][0], acc[q * 8 + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[q * 8 + e8][2], acc[q * 8 + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rl = i * 2 + (lane >> 4), cl = (lane & 15) * 4, c = wn * (C / 2) + q * 64 + cl;
      const size_t row = row0 + wm * 16 + rl;
      if (row >= rows) continue;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl);
      float4 v = pairLd4<__nv_bfloat16>(xf, row * C + c);
      v.x += a4.x * s2 + b2[c]; v.y += a4.y * s2 + b2[c + 1]; v.z += a4.z * s2 + b2[c + 2]; v.w += a4.w * s2 + b2[c + 3];
      pairSt4<__nv_bfloat16>(xf, row * C + c, v);
    }
    __syncwarp();
  }
#endif
}
// x (bf16 rows) += ReLU(LN(x) W1 + b1) W2 + b2 at C 256 through transition8K, where the card has the FP8 tensor cores
// (fp8Tensor; this kernel is not emulated); xn8 the LN'd rows as the column attention emitted them, or null
inline bool transition256(const std::string& key, float* x, const F8* xn8, size_t rows, int I, const float* lnS, const float* lnO,
                          const half* W1, const half* W2, const float* b1, const float* b2) {
  constexpr int C = 256, WM = 4, R = 16 * WM;
  if (!LF_FP8_ATTN || !on() || LF_FP8_EMULATE || !fp8Tensor() || I % T8_NC) return false;   // (before CUDA 12.8 the kernel is empty)
  constexpr size_t smem = t8Smem<C, WM>();
  if (!fitsSmem(smem)) return false;
  const W& w1 = weight(key + "/w1", W1, C, I);      // [I][C] e4m3: a chunk's 32 rows contiguous
  const W& w2 = weight(key + "/w2", W2, I, C);      // [C][I] e4m3: a chunk 32 bytes of each row
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((transition8K<C, WM>), (int)smem); attr = true; }
  transition8K<C, WM><<<(unsigned)((rows + R - 1) / R), 64 * WM, smem, STREAM>>>(x, xn8, lnS, lnO, w1.wt, w2.wt, rows, I, b1, b2,
                                                                               w1.inv / XN_SCALE, w2.inv / MID_SCALE);
  return true;
}
}  // namespace f8m
