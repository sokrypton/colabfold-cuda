// Included inside namespace esm2. The four products are unscaled TN GEMMs.
// The scale vectors stay separate until the first consumer of each product.
#pragma once
#include "../af3/src/kshard.h"

inline Tower tower();
inline std::string blockName(int layer, const std::string& module, const std::string& leaf);
using E4 = __nv_fp8_e4m3;

inline void fp8Check() {
  if (cudaPeekAtLastError() != cudaSuccess)
    lfFailJob(std::string("ESM2 FP8 launch: ") + cudaGetErrorString(cudaGetLastError()));
}

// Positive IEEE bit patterns order the magnitudes and put every NaN above infinity.
// Keep subnormal products and ratios even in the AF3 fast-math translation unit.
__device__ __forceinline__ unsigned magnitude(float x) { return __float_as_uint(x) & 0x7fffffffu; }
__device__ __forceinline__ float ratio(float x, float s) {
  float q;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(q) : "f"(x), "f"(s));
  return q;
}
__device__ __forceinline__ float fp8Scale(unsigned a) {
  if (a >= 0x7f800000u) return __uint_as_float(0x7fc00000u);
  if (!a) return 1.f;
  // The smallest positive scale when a nonzero amax / 448 rounds to zero.
  return __uint_as_float(max(1u, __float_as_uint(ratio(__uint_as_float(a), 448.f))));
}

struct Fp8Source {
  const signed char* codes;
  const float *scales, *dense;
  int group;
  __device__ __forceinline__ float get(int i, int j, int out) const {
    const size_t k = (size_t)i * out + j;
    if (dense) return dense[k];
    float v;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(v) : "f"((float)codes[k]), "f"(scales[(i / group) * out + j]));
    return v;
  }
};

inline Fp8Source fp8Source(const std::string& key, int in, int out) {
  if (in <= 0 || out <= 0 || !M.has(key) || M.len(key) != (size_t)in * out ||
      M.meta(key + "#r", 2) != 2 || M.meta(key + "#0", in) != in || M.meta(key + "#1", out) != out)
    lfFailJob(key + ": ESM2 projection shape mismatch");
  if (!M.isResident(key)) return {nullptr, nullptr, M.dev(key), 0};
  auto r = M.residentInt8(key);
  if (!r.codes || !r.scales32 || r.rows != (size_t)in || r.block != out || r.elements != (size_t)in * out ||
      r.rowBlocks <= 0 || r.rowBlocks > in) lfFailJob(key + ": ESM2 scale layout mismatch");
  return {r.codes, r.scales32, nullptr, 1 + (in - 1) / r.rowBlocks};
}

// The stock expander takes only resident codes. A dense or mixed bundle also
// needs a half path when a plan or allocation is declined.
__global__ void esm2ExpandHalfK(Fp8Source src, half* w, int out, int ld)
#if LF_OWN(0)
{
  int j = 256 * blockIdx.x + threadIdx.x, i = blockIdx.y;
  if (j < out) w[(size_t)i * ld + j] = __float2half(src.get(i, j, out));
}
#else
;
#endif
inline bool expandDenseParts(const std::vector<std::string>& names, int in, int out, half* w) {
  bool dense = false;
  for (const auto& name : names) dense |= !M.isResident("e/" + name);
  if (!dense) return false;
  if (out % names.size()) lfFailJob("ESM2 projection widths disagree");
  int width = out / names.size(), j = 0;
  for (const auto& name : names) {
    auto src = fp8Source("e/" + name, in, width);
    esm2ExpandHalfK<<<dim3(blocks(width), in), 256, 0, STREAM>>>(src, w + j, width, out);
    fp8Check();
    j += width;
  }
  return true;
}

__global__ void esm2ColScaleK(Fp8Source src, float* sw, int in, int out)
#if LF_OWN(0)
{
  __shared__ unsigned a[8][32];
  const int x = threadIdx.x, y = threadIdx.y, j = blockIdx.x * 32 + x;
  unsigned m = 0;
  if (j < out) for (int i = y; i < in; i += 8) m = max(m, magnitude(src.get(i, j, out)));
  a[y][x] = m;
  __syncthreads();
  if (!y && j < out) {
    #pragma unroll
    for (int i = 1; i < 8; ++i) m = max(m, a[i][x]);
    sw[j] = fp8Scale(m);
  }
}
#else
;
#endif

// Each warp traverses 32 consecutive words on write and 32 * 33-stride
// words on read. Both map one lane to each bank, also in a partial tile.
__global__ void esm2WeightFp8K(Fp8Source src, const float* sw, E4* w, int in, int out)
#if LF_OWN(0)
{
  __shared__ float tile[32][33];
  const int x = threadIdx.x, i0 = blockIdx.y * 32, j0 = blockIdx.x * 32;
  #pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8)
    if (i0 + y < in && j0 + x < out) tile[y][x] = src.get(i0 + y, j0 + x, out);
  __syncthreads();
  #pragma unroll
  for (int y = threadIdx.y; y < 32; y += 8)
    if (i0 + x < in && j0 + y < out)
      w[(size_t)(j0 + y) * in + i0 + x] = E4(ratio(tile[x][y], sw[j0 + y]));
}
#else
;
#endif

// One block per row. A distinct set of warp partials for each reduction
// lets every warp finish its broadcasts before the storage is used again.
template<class T> __device__ __forceinline__ T fp8Reduce(T v, T* partial) {
  #pragma unroll
  for (int d = 16; d; d >>= 1) {
    T b = __shfl_xor_sync(~0u, v, d);
    if constexpr (std::is_same_v<T, float>) v += b;
    else v = max(v, b);
  }
  if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = v;
  __syncthreads();
  v = partial[0];
  #pragma unroll
  for (int i = 1; i < 8; ++i) {
    if constexpr (std::is_same_v<T, float>) v += partial[i];
    else v = max(v, partial[i]);
  }
  return v;
}

// LN and the attention context share the same row quantizer. Flash writes
// half context. The ordinary attention path can feed its float rows directly.
template<class T, bool LN>
__global__ void __launch_bounds__(256)
esm2LnFp8K(const T* x, E4* x8, float* sx, int C, const float* scale, const float* offset)
#if LF_OWN(0)
{
  __shared__ float sums[2][8];
  __shared__ unsigned peak[8];
  const size_t row = blockIdx.x, start = row * C;
  float v[10], sum = 0.f;
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    int c = k * 256 + threadIdx.x;
    v[k] = c < C ? (float)x[start + c] : 0.f;
    sum += v[k];
  }
  if constexpr (LN) {
    // Match layerNormWideK in both entries, including the fast-math build.
    const float mean = __fdividef(fp8Reduce(sum, sums[0]), (float)C);
    float var = 0.f;
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
      if (k * 256 + threadIdx.x < (unsigned)C) {
        v[k] -= mean;
        var += v[k] * v[k];
      }
    }
    const float inv = rsqrtf(__fdividef(fp8Reduce(var, sums[1]), (float)C) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
      int c = k * 256 + threadIdx.x;
      if (c < C) v[k] = v[k] * inv * scale[c] + offset[c];
    }
  }
  unsigned m = 0;
  #pragma unroll
  for (int k = 0; k < 10; ++k) m = max(m, magnitude(v[k]));
  float s = fp8Scale(fp8Reduce(m, peak));
  if (!threadIdx.x) sx[row] = s;
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    int c = k * 256 + threadIdx.x;
    if (c < C) x8[start + c] = E4(ratio(v[k], s));
  }
}
#else
;
#endif

struct Fp8Projection { E4* w; float* sw; const float* bias; };
struct Fp8Layer {
  Fp8Projection qkv, out, fc1, fc2;
  const float *kb, *vb, *aScale, *aOffset, *fScale, *fOffset;
};

__global__ void esm2QkvFp8BiasRopeK(float* qkv, const float* sx, const float* sw,
                                    const float* bq, const float* bk, const float* bv,
                                    const float2* cs, half* packed, int C)
#if LF_OWN(0)
{
  const int row = blockIdx.x, pair = blockIdx.y * 256 + threadIdx.x;
  if (pair >= C / 2) return;
  const int d = pair & 31, col = (pair >> 5) * 64 + d;
  const float2 z = cs[(size_t)row * 32 + d];
  qkv += (size_t)row * 3 * C;
  auto get = [&](int j, const float* bias, int c) {
    return qkv[j * C + c] * (sx[row] * sw[j * C + c]) + bias[c];
  };
  auto put = [&](int c, float v) {
    if (packed) packed[(size_t)row * 4 * C + c] = __float2half_rn(isfinite(v) ? fminf(65504.f, fmaxf(-65504.f, v)) : v);
    else qkv[c] = v;
  };
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float* b = j ? bk : bq;
    float a = get(j, b, col), h = get(j, b, col + 32);
    put(j * C + col, a * z.x - h * z.y);
    put(j * C + col + 32, a * z.y + h * z.x);
  }
  put(2 * C + col, get(2, bv, col));
  put(2 * C + col + 32, get(2, bv, col + 32));
  if (packed) { put(3 * C + col, 65504.f); put(3 * C + col + 32, 65504.f); }
}
#else
;
#endif

__device__ __forceinline__ void fp8Residual(const float* x, const float* raw, float* y,
                                             const float* sx, const float* sw, const float* b, int C) {
  const int c = blockIdx.y * 256 + threadIdx.x;
  const size_t row = blockIdx.x, i = row * C + c;
  if (c < C) y[i] = (x[i] + raw[i] * (sx[row] * sw[c])) + b[c];
}
__global__ void esm2OutFp8ResidK(const float* x, const float* raw, float* y, const float* sx, const float* sw,
                                 const float* b, int C)
#if LF_OWN(0)
{ fp8Residual(x, raw, y, sx, sw, b, C); }
#else
;
#endif
__global__ void esm2Fc2Fp8ResidK(const float* x, const float* raw, float* y, const float* sx, const float* sw,
                                 const float* b, int C)
#if LF_OWN(0)
{ fp8Residual(x, raw, y, sx, sw, b, C); }
#else
;
#endif

// A single contiguous shared row avoids keeping 40 erff results per thread.
// Each lane only rereads its own elements, in the same order.
__global__ void esm2BiasGeluFp8K(const float* h, const float* sx, const float* sw, const float* b,
                                 E4* x8, float* sy, int F)
#if LF_OWN(0)
{
  extern __shared__ float gelu[];
  __shared__ unsigned peak[8];
  const size_t row = blockIdx.x, start = row * F;
  unsigned m = 0;
  for (int c = threadIdx.x; c < F; c += 256) {
    float v = h[start + c] * (sx[row] * sw[c]) + b[c];
    float y = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
    gelu[c] = y;
    m = max(m, magnitude(y));
  }
  float s = fp8Scale(fp8Reduce(m, peak));
  if (!threadIdx.x) sy[row] = s;
  for (int c = threadIdx.x; c < F; c += 256) x8[start + c] = E4(ratio(gelu[c], s));
}
#else
;
#endif

constexpr size_t fp8MaxWorkspace = size_t(32) << 20;
inline size_t fp8PackBytes(int layers, int C, int F) {
  return layers * ((size_t)C * (4 * C + 2 * F) + sizeof(float) * (5 * C + F));
}

struct Fp8Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t ws = 0;
  int input = 0, output = 0;

  void reset() {
    if (d) cublasLtMatrixLayoutDestroy(d);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
    *this = {};
  }
  bool init(cublasLtHandle_t lt, cublasLtMatmulPreference_t pref, int rows, int in, int out) {
    input = in; output = out;
    cublasOperation_t ta = CUBLAS_OP_T;
    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, in, out, in) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, in, rows, in) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&d, CUDA_R_32F, out, rows, out) != CUBLAS_STATUS_SUCCESS) return false;
    for (size_t limit : {size_t(0), fp8MaxWorkspace}) {
      if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof limit)
          != CUBLAS_STATUS_SUCCESS) return false;
      int got = 0;
      cublasLtMatmulHeuristicResult_t result{};
      if (cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, d, d, pref, 1, &result, &got) == CUBLAS_STATUS_SUCCESS &&
          got == 1 && result.state == CUBLAS_STATUS_SUCCESS && result.workspaceSize <= limit) {
        algo = result.algo;
        ws = result.workspaceSize;
        return true;
      }
    }
    return false;
  }
};

inline bool fp8Aligned(const void* p) { return p && !((uintptr_t)p & 15); }

inline bool fp8Alloc(void** p, size_t bytes) {
  auto err = devMalloc(p, bytes);
  if (err == cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
  if (err != cudaSuccess) lfFailJob(std::string("ESM2 FP8 allocation: ") + cudaGetErrorString(err));
  return true;
}

inline void releaseHalfStorage(bool preserveAdmit = false);

// One set of plans for the last row count, one arena for the requested prefix
// of blocks. The cache owns every descriptor, including partially built plans.
struct Fp8Tower {
  int device, C, F, allocLayers = 0, rows = 0, chainRows = 0;
  cudaStream_t stream = STREAM;
  cublasLtHandle_t lt = nullptr;
  Fp8Plan plan[4];
  void *arena = nullptr, *workspace = nullptr;
  size_t capacity = 0;
  bool resident = true;
  std::vector<Fp8Layer> weights;

  Fp8Tower(int dev, int width, int ffn) : device(dev), C(width), F(ffn) {}
  Fp8Tower(const Fp8Tower&) = delete;
  Fp8Tower& operator=(const Fp8Tower&) = delete;
  ~Fp8Tower() {
    int prev = device;
    cudaGetDevice(&prev);
    if (prev != device) cudaSetDevice(device);
    // Both buffers came from lfMalloc. Its synchronous free also retires
    // outstanding reads before the descriptors and the handle are released.
    if (arena) { lfFree(arena); ++MEM_GEN; }
    if (workspace) { lfFree(workspace); ++MEM_GEN; }
    for (auto& p : plan) p.reset();
    if (lt) cublasLtDestroy(lt);
    if (prev != device) cudaSetDevice(prev);
  }

  bool matches(const Tower& t) const {
    return C == t.C && F == t.ffn && allocLayers <= t.layers && stream == STREAM;
  }

  bool makePlans(int R) {
    if (!lt && cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    for (auto& p : plan) p.reset();
    uint32_t align = 16;
    bool ok = true;
    for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
      ok &= cublasLtMatmulPreferenceSetAttribute(pref, attr, &align, sizeof align) == CUBLAS_STATUS_SUCCESS;
    ok = ok && plan[0].init(lt, pref, R, C, 3 * C) && plan[1].init(lt, pref, R, C, C) &&
         plan[2].init(lt, pref, R, C, F) && plan[3].init(lt, pref, R, F, C);
    cublasLtMatmulPreferenceDestroy(pref);
    return ok;
  }

  bool prepare(int totalRows, int chains, int run, int fullLayers) {
    rows = totalRows;
    const int R = rows / chains;
    if (chainRows != R && !makePlans(R)) return false;
    chainRows = R;

    // Even a plan hit must admit the entire model. A shorter export saves
    // conversion and storage, but cannot change any shared state's precision.
    const size_t missing = fp8PackBytes(fullLayers - allocLayers, C, F);
    const size_t need = std::max({plan[0].ws, plan[1].ws, plan[2].ws, plan[3].ws});
    if (workspace && (capacity < need || (capacity > need && !roomFor(missing)))) {
      if (lfFree(workspace) != cudaSuccess) lfFailJob("ESM2 FP8 workspace release failed");
      workspace = nullptr;
      capacity = 0;
      ++MEM_GEN;
    }
    const size_t extra = missing + (capacity ? 0 : need);
    if (!roomFor(extra)) {
      releaseHalfStorage(true);
      if (!roomFor(extra)) return false;
    }
    if (need > capacity) {
      if (!fp8Alloc(&workspace, need)) return false;
      capacity = need;
    }
    if (allocLayers >= run) return true;
    // Replace a shorter contiguous pack without holding two copies at once.
    if (arena) {
      if (lfFree(arena) != cudaSuccess) lfFailJob("ESM2 FP8 arena release failed");
      arena = nullptr;
      ++MEM_GEN;
    }
    if (!fp8Alloc(&arena, fp8PackBytes(run, C, F))) return false;
    allocLayers = run;
    weights.resize(run);
    auto next = static_cast<E4*>(arena);
    for (int l = 0; l < run; ++l) {
      Fp8Layer& b = weights[l];
      auto get = [&](const char* module, const char* leaf, int width) {
        auto key = "e/" + blockName(l, module, leaf);
        if (!M.has(key) || M.len(key) != (size_t)width) lfFailJob(key + ": ESM2 vector shape mismatch");
        return M.dev(key);
      };
      b.aScale = get("attn_norm", "scale", C); b.aOffset = get("attn_norm", "offset", C);
      b.fScale = get("ffn_norm", "scale", C); b.fOffset = get("ffn_norm", "offset", C);
      b.kb = get("k", "bias", C); b.vb = get("v", "bias", C);
      if (!fp8Aligned(b.aScale) || !fp8Aligned(b.aOffset) || !fp8Aligned(b.fScale) || !fp8Aligned(b.fOffset) ||
          !fp8Aligned(b.kb) || !fp8Aligned(b.vb)) return false;
      auto project = [&](Fp8Projection& p, int in, int out, std::initializer_list<const char*> parts) {
        p.w = next;
        p.sw = reinterpret_cast<float*>(next + (size_t)in * out);
        next = reinterpret_cast<E4*>(p.sw + out);
        int width = out / parts.size(), col = 0;
        p.bias = get(*parts.begin(), "bias", width);
        if (!fp8Aligned(p.bias) || !fp8Aligned(p.w) || !fp8Aligned(p.sw)) return false;
        for (auto name : parts) {
          auto src = fp8Source("e/" + blockName(l, name, "weights"), in, width);
          if (src.dense) {
            resident = false;
            if (!fp8Aligned(src.dense)) return false;
          } else if (!fp8Aligned(src.codes) || !fp8Aligned(src.scales)) return false;
          esm2ColScaleK<<<blocks(width, 32), dim3(32, 8), 0, STREAM>>>(src, p.sw + col, in, width);
          fp8Check();
          esm2WeightFp8K<<<dim3(blocks(width, 32), blocks(in, 32)), dim3(32, 8), 0, STREAM>>>(
              src, p.sw + col, p.w + (size_t)col * in, in, width);
          fp8Check();
          col += width;
        }
        return true;
      };
      if (!project(b.qkv, C, 3 * C, {"q", "k", "v"}) || !project(b.out, C, C, {"attn_out"}) ||
          !project(b.fc1, C, F, {"fc1"}) || !project(b.fc2, F, C, {"fc2"})) return false;
    }
    return true;
  }

  bool gemm(int index, const Fp8Projection& p, const E4* x8, float* raw) const {
    const auto& pl = plan[index];
    const float one = 1.f, zero = 0.f;
    // As in gemmPre, equal-length FASTA records share weights, but keep
    // the matrix dimensions (and algorithm choice) of one chain.
    for (size_t r = 0; r < (size_t)rows; r += chainRows) {
      float* dst = raw + r * pl.output;
      auto status = cublasLtMatmul(lt, pl.op, &one, p.w, pl.a, x8 + r * pl.input, pl.b, &zero, dst, pl.d,
                                   dst, pl.d, &pl.algo, workspace, pl.ws, STREAM);
      if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ALLOC_FAILED) {
        if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) cudaGetLastError();
        fp8Check();
        return false;
      }
      if (status != CUBLAS_STATUS_SUCCESS) lfFailJob("ESM2 FP8 matmul status " + std::to_string((int)status));
      fp8Check();
    }
    return true;
  }

  template<class Attend>
  bool block(int l, float* x, float* qkv, float* ctx, float* h, half* xh, bool flash, Attend attend) const {
    const auto& b = weights[l];
    const size_t rc = (size_t)rows * C;
    // xh has 2*R*F bytes. Reserve 2*R*C for Flash output, then R*F
    // bytes of E4M3 and two aligned R-float scale vectors (F = 4*C).
    auto x8 = reinterpret_cast<E4*>(xh + rc);
    auto sx = reinterpret_cast<float*>(x8 + (size_t)rows * F);
    float* sy = sx + ((size_t)rows + 3) / 4 * 4;
    esm2LnFp8K<float, true><<<rows, 256, 0, STREAM>>>(x, x8, sx, C, b.aScale, b.aOffset);
    fp8Check();
    if (!gemm(0, b.qkv, x8, qkv)) return false;
    attend(&b, sx);
    fp8Check();
    if (flash) esm2LnFp8K<half, false><<<rows, 256, 0, STREAM>>>(xh, x8, sx, C, nullptr, nullptr);
    else esm2LnFp8K<float, false><<<rows, 256, 0, STREAM>>>(ctx, x8, sx, C, nullptr, nullptr);
    fp8Check();
    if (!gemm(1, b.out, x8, qkv)) return false;

    // Keep x intact until the fourth product succeeds. The first two
    // thirds of the spent QKV buffer hold raw products and the residual.
    float* mid = qkv + rc;
    dim3 grid(rows, blocks(C));
    esm2OutFp8ResidK<<<grid, 256, 0, STREAM>>>(x, qkv, mid, sx, b.out.sw, b.out.bias, C);
    fp8Check();
    esm2LnFp8K<float, true><<<rows, 256, 0, STREAM>>>(mid, x8, sx, C, b.fScale, b.fOffset);
    fp8Check();
    if (!gemm(2, b.fc1, x8, h)) return false;
    esm2BiasGeluFp8K<<<rows, 256, F * sizeof(float), STREAM>>>(h, sx, b.fc1.sw, b.fc1.bias, x8, sy, F);
    fp8Check();
    if (!gemm(3, b.fc2, x8, qkv)) return false;
    esm2Fc2Fp8ResidK<<<grid, 256, 0, STREAM>>>(mid, qkv, x, sy, b.fc2.sw, b.fc2.bias, C);
    fp8Check();
    return true;
  }
};

// Only PersistW16Scope grants a lifetime beyond embedChain. Its two forget
// hooks clear these entries before a resident name can be reused. AF3 and
// dense bundles release the arena and plans on return, including early exits.
inline auto& fp8Cache() {
  static LF_TLS std::map<int, std::shared_ptr<Fp8Tower>> cache;
  return cache;
}

inline bool& fp8PersistScoped() {
  static LF_TLS bool active = false;
  return active;
}

struct PersistFp8Scope {
  bool active;
  explicit PersistFp8Scope(bool enable = true) : active(enable && !fp8PersistScoped()) {
    if (!active) return;
    static LF_TLS const bool hooked = [] {
      FORGET_HOOKS.push_back([] { fp8Cache().clear(); });
      M.residentForgetHooks.push_back([] { fp8Cache().clear(); });
      return true;
    }();
    (void)hooked;
    fp8PersistScoped() = true;
  }
  ~PersistFp8Scope() {
    if (active) {
      fp8Cache().clear();
      fp8PersistScoped() = false;
    }
  }
  PersistFp8Scope(const PersistFp8Scope&) = delete;
  PersistFp8Scope& operator=(const PersistFp8Scope&) = delete;
};

inline bool esm2Fp8On(const Tower& t, int device) {
#if defined(LF_EF2_BUILD)
  const bool fast = FAST;
  const bool hopperOk = proc().fp8Asked || (LF_HOPPER_FP8_DEFAULT != 0);
#elif defined(LF_AF3_MAIN_TU)
  // Match AF3 process precision across both sm_90 and sm_90a fatbins.
  const bool fast = ATOM_HALF;
  const bool hopperOk = proc().fp8Asked || proc().hopper8;
#else
  const bool fast = false;
  const bool hopperOk = false;
#endif
  if (!fast || proc().noFp8 || proc().f32 || capturingNow() || !M.pending.empty() ||
      t.C <= 0 || t.C > 2560 || (t.C & 15) || (t.ffn & 15) || t.ffn != 4 * t.C ||
      t.C % 64 || t.heads != t.C / 64) return false;
  // ccOf and loadedArch cache the process's first device; check the loaded image
  // and physical compute capability on the current device directly.
  cudaFuncAttributes attr;
  if (cudaFuncGetAttributes(&attr, m8ProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.ptxVersion < 89) return false;
  int major, minor;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int cc = 10 * major + minor;
  if (cc < 89) return false;
  return cc == 90 ? hopperOk : true;
}

// Before selecting plans reserve the largest workspace, crediting only the
// part of the model and workspace already held on this device and stream.
inline size_t fp8Headroom(const Tower& t, int device) {
  auto& cache = fp8Cache();
  auto it = cache.find(device);
  if (it != cache.end()) {
    const auto& p = *it->second;
    if (p.matches(t)) return fp8PackBytes(t.layers - p.allocLayers, t.C, t.ffn) + fp8MaxWorkspace - p.capacity;
    cache.erase(it);
  }
  return fp8PackBytes(t.layers, t.C, t.ffn) + fp8MaxWorkspace;
}

inline std::shared_ptr<Fp8Tower> prepareFp8(const Tower& t, int run, int rows, int chains, bool persist,
                                            std::initializer_list<const void*> buffers) {
  int device;
  if (run <= 0 || run > t.layers || rows <= 0 || chains <= 0 || rows % chains ||
      cudaGetDevice(&device) != cudaSuccess || !esm2Fp8On(t, device)) return {};
  for (auto p : buffers) if (!fp8Aligned(p)) return {};
  fp8Check();
  auto& cache = fp8Cache();
  auto it = cache.find(device);
  std::shared_ptr<Fp8Tower> tower;
  if (it != cache.end()) {
    tower = std::move(it->second);
    cache.erase(it);
    if (!tower->matches(t)) tower.reset();
  }
  if (!tower) tower = std::make_shared<Fp8Tower>(device, t.C, t.ffn);
  if (!tower->prepare(rows, chains, run, t.layers)) {
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) cudaGetLastError();
    fp8Check();
    return {};
  }
  if (persist && tower->resident) cache.emplace(device, tower);
  return tower;
}
