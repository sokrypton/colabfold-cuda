// Qwen3, the decoder MarinFold speaks contacts-v1 with: 24 blocks of
//
//   h       = RMSNorm(x; attnNorm) @ qkv            -> [q | k | v], 32 query heads over 8 key/value heads, head 64
//   q, k    = RMSNorm(q; qNorm), RMSNorm(k; kNorm)  PER HEAD, over the 64 of one head, BEFORE the rotation
//   q, k    = RoPE(q, k)                            llama3-scaled, theta from the checkpoint (500000 here)
//   x       = x + attn(q, k, v) @ attnOut           causal
//   x       = x + swiglu(RMSNorm(x; ffnNorm) @ mlpUp) @ mlpDown
//
// then RMSNorm(x; finalNorm) @ lmHead. The weights are dev/tools/export_mfold.py's (see its header for the layouts:
// every linear input-major, q|k|v and gate|up side by side).
//
// 🔴 THE TWO THINGS THAT ARE SILENT IF THEY ARE WRONG are the per-head q/k norm (Llama has none, so a port written
// from a Llama reading drops it) and the llama3 rotation (a checkpoint read with the plain theta-10000 one loads,
// runs, and is 0.77 nats/token worse - marinfold/inference/_config.py measured it). Both come out of the
// checkpoint's own metadata below, never a default.
//
// Attention is written out rather than taken from af3/src/flash.cuh: this port's longest sequence is 2L + 9 tokens
// (a 300-residue protein is 609), so the whole score matrix is a few MB and a plain kernel is exact, obvious and
// fast enough. The shape it needs is not flash's either - see attnK's `own`.
#pragma once
#include "../../ef2/src/ops.cuh"

namespace mfold {

struct Config {
  int layers, hidden, heads, kvHeads, headDim, inter, vocab, ctx;
  float rmsEps, ropeTheta, ropeFactor, ropeLowFreq, ropeHighFreq, ropeOrigMax;
  int tokContactsV1, tokBeginSequence, tokBeginStatements, tokContact, tokEnd, tokNTerm, tokCTerm, tokUnk;
  int tokPos0, tokPosCount, tokAa[20];
};

// the vocabulary's own order for the 20 amino acids (ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO
// SER THR TRP TYR VAL), so tokAa[] is indexed by this string's offset
inline const char* AA_ORDER = "ARNDCQEGHILKMFPSTWYV";

inline Config readConfig() {
  Config c{};
  c.layers = (int)M.meta("meta/layers");
  c.hidden = (int)M.meta("meta/hidden");
  c.heads = (int)M.meta("meta/heads");
  c.kvHeads = (int)M.meta("meta/kvHeads");
  // With TILE = 64, attnK needs 4 * (65 * D + 128) bytes of dynamic shared memory.
  // 186 is the largest even D that fits in 48 KiB without opt-in.
  const double headDim = M.meta("meta/headDim");
  if (!(headDim >= 2 && headDim <= 186) || headDim != (int)headDim) {
    fprintf(stderr, "Error: expected an even headDim in [2, 186], got %g\n", headDim);
    lfExit(1);
  }
  c.headDim = (int)headDim;
  c.inter = (int)M.meta("meta/inter");
  c.vocab = (int)M.meta("meta/vocab");
  c.ctx = (int)M.meta("meta/ctx");
  c.rmsEps = (float)M.meta("meta/rmsEps");
  c.ropeTheta = (float)M.meta("meta/ropeTheta");
  c.ropeFactor = (float)M.meta("meta/ropeFactor");
  c.ropeLowFreq = (float)M.meta("meta/ropeLowFreq");
  c.ropeHighFreq = (float)M.meta("meta/ropeHighFreq");
  c.ropeOrigMax = (float)M.meta("meta/ropeOrigMax");
  c.tokContactsV1 = (int)M.meta("meta/tok/contactsV1");
  c.tokBeginSequence = (int)M.meta("meta/tok/beginSequence");
  c.tokBeginStatements = (int)M.meta("meta/tok/beginStatements");
  c.tokContact = (int)M.meta("meta/tok/contact");
  c.tokEnd = (int)M.meta("meta/tok/end");
  c.tokNTerm = (int)M.meta("meta/tok/nTerm");
  c.tokCTerm = (int)M.meta("meta/tok/cTerm");
  c.tokUnk = (int)M.meta("meta/tok/unk");
  c.tokPos0 = (int)M.meta("meta/tok/pos0");
  c.tokPosCount = (int)M.meta("meta/tok/posCount");
  for (int i = 0; i < 20; ++i) c.tokAa[i] = (int)M.meta(std::string("meta/tok/aa/") + AA_ORDER[i]);
  if (c.heads % c.kvHeads) {
    fprintf(stderr, "Error: %d query heads is not a multiple of %d key/value heads\n", c.heads, c.kvHeads);
    lfExit(1);
  }
  if (c.headDim & 1) {
    fprintf(stderr, "Error: head %d is odd: the rotation pairs d with d + head/2\n", c.headDim);
    lfExit(1);
  }
  return c;
}

// --------------------------------------------------------------------------------------------- the rotation table
// inv_freq[i] = theta^(-2i/D), then llama3's piecewise rescale by wavelength (HF _compute_llama3_parameters):
// a wave longer than origMax/lowFreq is divided by the factor, one shorter than origMax/highFreq is left alone,
// and between them the two are mixed. factor == 1 leaves the table plain.
inline std::vector<float> invFreq(const Config& c) {
  int half = c.headDim / 2;
  std::vector<float> f(half);
  for (int i = 0; i < half; ++i) f[i] = 1.f / powf(c.ropeTheta, (float)(2 * i) / (float)c.headDim);
  if (c.ropeFactor <= 1.f) return f;
  float lowWave = c.ropeOrigMax / c.ropeLowFreq, highWave = c.ropeOrigMax / c.ropeHighFreq;
  for (int i = 0; i < half; ++i) {
    float wave = 2.f * (float)M_PI / f[i];
    if (wave > lowWave) f[i] /= c.ropeFactor;
    else if (wave >= highWave) {      // (between the two: smooth from divided to plain)
      float s = (c.ropeOrigMax / wave - c.ropeLowFreq) / (c.ropeHighFreq - c.ropeLowFreq);
      f[i] = (1.f - s) * f[i] / c.ropeFactor + s * f[i];
    }
  }
  return f;
}

// cosSin[pos * half + i] = (cos, sin) of pos * invFreq[i]
// 🔴 posStride is 1 for a prefix (row r is at position pos0 + r) and 0 for the one-token step, whose rows are L
// DIFFERENT candidates for the SAME position - their cache slots differ, their positions do not. Rotating them by
// their slot instead is silent: every score still comes out, ranked almost at chance.
__global__ void ropeTableK(const float* __restrict__ inv, float2* __restrict__ cosSin, int rows, int half, int pos0,
                           int posStride) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * half) return;
  int r = t / half, i = t - r * half;
  float a = (float)(pos0 + r * posStride) * inv[i];
  cosSin[t] = make_float2(__cosf(a), __sinf(a));
}

// --------------------------------------------------------------------------------------------------------- kernels
__global__ void embedK(const int* __restrict__ ids, const float* __restrict__ table, float* __restrict__ x,
                       int rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * C) return;
  int r = (int)(t / C), c = (int)(t - (size_t)r * C);
  x[t] = table[(size_t)ids[r] * C + c];
}

// y = x / rms(x) * scale, one block a row
__global__ void rmsNormK(const float* __restrict__ x, float* __restrict__ y, const float* __restrict__ scale,
                         int rows, int C, float eps) {
  int r = blockIdx.x;
  const float* xr = x + (size_t)r * C;
  float* yr = y + (size_t)r * C;
  float sum = 0.f;
  for (int c = threadIdx.x; c < C; c += blockDim.x) { float v = xr[c]; sum += v * v; }
  __shared__ float red[32];
  for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x + 31) / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    if (!threadIdx.x) red[0] = rsqrtf(v / (float)C + eps);
  }
  __syncthreads();
  float inv = red[0];
  for (int c = threadIdx.x; c < C; c += blockDim.x) yr[c] = xr[c] * inv * scale[c];
}

__global__ void addK(float* __restrict__ x, const float* __restrict__ d, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] += d[t];
}

// Per-head RMSNorm of q and k over headDim, then the rotation. qkv is [rows][(heads + 2 kvHeads) * headDim];
// q and k are normalised and rotated IN PLACE, v is left alone.
// One block a (row, head) of q and of k: blockIdx.y < heads is a query head, beyond it a key head.
__global__ void qkNormRopeK(float* __restrict__ qkv, const float* __restrict__ qScale, const float* __restrict__ kScale,
                            const float2* __restrict__ cosSin, int rows, int heads, int kvHeads, int D, float eps) {
  int r = blockIdx.x, h = blockIdx.y;
  bool query = h < heads;
  const float* scale = query ? qScale : kScale;
  int stride = (heads + 2 * kvHeads) * D;
  float* p = qkv + (size_t)r * stride + (size_t)h * D;      // (q heads then k heads: the same linear index)
  extern __shared__ float s[];
  float v = threadIdx.x < D ? p[threadIdx.x] : 0.f;
  float sum = v * v;
  for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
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
  float2 cs = cosSin[(size_t)r * half + i];
  // rotate_half: the first half pairs with the second, (x1, x2) -> (x1 c - x2 s, x2 c + x1 s)
  p[threadIdx.x] = threadIdx.x < half ? s[threadIdx.x] * cs.x - s[threadIdx.x + half] * cs.y
                                      : s[threadIdx.x] * cs.x + s[threadIdx.x - half] * cs.y;
}

// Attention over an explicit key set: row r attends to every key < limit[r], and to key own[r] if it is not -1.
//   prefill  limit[r] = r + 1, own[r] = -1                  (causal over one sequence)
//   one step limit[r] = P,     own[r] = P + r               (every row shares the prefix, then its own token)
//
// One block a (row, head), blockDim.x == D, thread d owning output dimension d. The softmax is online (a running
// maximum and denominator, the output rescaled as the maximum moves), so K and V are each read ONCE and the output
// accumulates in a register - no second pass and no shared-memory atomics.
//
// 🔴 THE FIRST VERSION OF THIS KERNEL WAS 97.7% OF THE WHOLE PORT'S GPU TIME. It recomputed every dot product in a
// second pass and accumulated the output with 64 shared-memory atomicAdds a key a thread; at 400 residues that is
// 670 M contended atomics a call. The arithmetic was never the cost.
template <int TILE>
__global__ void attnK(const float* __restrict__ qkv, const float* __restrict__ K, const float* __restrict__ V,
                      float* __restrict__ out, const int* __restrict__ limit, const int* __restrict__ own,
                      int heads, int kvHeads, int D, int qStride, int kStride, float scale) {
  int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  int kh = h / (heads / kvHeads);
  extern __shared__ float sh[];
  float* qs = sh;                                   // [D]
  float* Ks = sh + D;                               // [TILE][D + 1] - the pad keeps the dot free of bank conflicts
  float* sc = Ks + (size_t)TILE * (D + 1);          // [TILE] the tile's scores, then its weights
  qs[d] = qkv[(size_t)r * qStride + (size_t)h * D + d];
  float acc = 0.f, m = -INFINITY, l = 0.f;
  __syncthreads();
  int lim = limit[r], mine = own ? own[r] : -1;

  for (int k0 = 0; k0 < lim; k0 += TILE) {
    int n = min(TILE, lim - k0);
    for (int idx = d; idx < n * D; idx += D)        // (coalesced: a whole key's row across the D threads)
      Ks[(idx / D) * (D + 1) + idx % D] = K[(size_t)(k0 + idx / D) * kStride + (size_t)kh * D + idx % D];
    __syncthreads();
    for (int j = d; j < n; j += D) {
      float dot = 0.f;
      for (int t = 0; t < D; ++t) dot += qs[t] * Ks[j * (D + 1) + t];
      sc[j] = dot * scale;
    }
    __syncthreads();
    float tm = -INFINITY;                           // (every thread scans the tile: a broadcast read, no reduction)
    for (int i = 0; i < n; ++i) tm = fmaxf(tm, sc[i]);
    float mNew = fmaxf(m, tm);
    __syncthreads();                                // (every thread has read sc before it becomes the weights)
    for (int j = d; j < n; j += D) sc[j] = __expf(sc[j] - mNew);
    __syncthreads();
    float corr = __expf(m - mNew);
    acc *= corr; l *= corr; m = mNew;
    for (int i = 0; i < n; ++i) { l += sc[i]; acc += sc[i] * V[(size_t)(k0 + i) * kStride + (size_t)kh * D + d]; }
    __syncthreads();
  }
  if (mine >= 0) {      // the row's own token, its one slot past the shared prefix
    const float* kp = K + (size_t)mine * kStride + (size_t)kh * D;
    float dot = 0.f;
    for (int t = 0; t < D; ++t) dot += qs[t] * kp[t];
    float s2 = dot * scale, mNew = fmaxf(m, s2), corr = __expf(m - mNew);
    acc *= corr; l *= corr; m = mNew;
    float w = __expf(s2 - m);
    l += w;
    acc += w * V[(size_t)mine * kStride + (size_t)kh * D + d];
  }
  out[(size_t)r * heads * D + (size_t)h * D + d] = acc / l;
}

// the key and value halves of one block's qkv, copied into the cache at [slot0 ...]
__global__ void stashKvK(const float* __restrict__ qkv, float* __restrict__ K, float* __restrict__ V,
                         int rows, int heads, int kvHeads, int D, int slot0) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t n = (size_t)rows * kvHeads * D;
  if (t >= n) return;
  int r = (int)(t / ((size_t)kvHeads * D));
  int rest = (int)(t - (size_t)r * kvHeads * D);
  int stride = (heads + 2 * kvHeads) * D;
  const float* row = qkv + (size_t)r * stride;
  size_t dst = (size_t)(slot0 + r) * kvHeads * D + rest;
  K[dst] = row[heads * D + rest];
  V[dst] = row[(heads + kvHeads) * D + rest];
}

// -------------------------------------------------------------------------------------------------------- weights
inline const float* Wt(const Config&, const std::string& name) { return F("mfold/" + name); }
inline const float* blockW(int l, const std::string& name) {
  return F("mfold/blocks/" + std::to_string(l) + "/" + name);
}

// ------------------------------------------------------------------------------------------------------- the pass
// One forward over `rows` tokens. The key/value cache K and V hold `cacheRows` slots; this call writes its own
// tokens at [slot0, slot0 + rows) and attends by `limit` and `own` (see attnK). `logits`, if given, receives
// [rows][vocab]; pass nullptr to run the blocks and keep only the cache (a prefix pass whose logits are read by
// the caller through the row it asks for).
inline void forward(const Config& c, const int* ids, int rows, float* K, float* V, int cacheRows, int slot0,
                    const int* limit, const int* own, int pos0, int posStride, float* logits) {
  int C = c.hidden, D = c.headDim, qkvCols = (c.heads + 2 * c.kvHeads) * D;
  float* x = scratch<float>("mfold.x", (size_t)rows * C);
  float* xn = scratch<float>("mfold.xn", (size_t)rows * C);
  float* qkv = scratch<float>("mfold.qkv", (size_t)rows * qkvCols);
  float* ctx = scratch<float>("mfold.ctx", (size_t)rows * c.heads * D);
  float* mlp = scratch<float>("mfold.mlp", (size_t)rows * 2 * c.inter);
  float* gate = scratch<float>("mfold.gate", (size_t)rows * c.inter);
  float* proj = scratch<float>("mfold.proj", (size_t)rows * C);

  embedK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(ids, Wt(c, "embed"), x, rows, C);

  int half = D / 2;
  float* inv = scratch<float>("mfold.inv", half);
  { std::vector<float> h = invFreq(c); CK(cudaMemcpyAsync(inv, h.data(), half * sizeof(float),
                                                          cudaMemcpyHostToDevice, STREAM)); }
  float2* cosSin = scratch<float2>("mfold.cosSin", (size_t)rows * half);
  ropeTableK<<<blocks((size_t)rows * half), 256, 0, STREAM>>>(inv, cosSin, rows, half, pos0, posStride);

  float scale = 1.f / sqrtf((float)D);
  // One thread per component and full warps for the shuffle. Keep the original two warps for D <= 64.
  const unsigned qkThreads = D <= 64 ? 64u : 32u * blocks(D, 32);
  for (int l = 0; l < c.layers; ++l) {
    rmsNormK<<<rows, 256, 0, STREAM>>>(x, xn, blockW(l, "attnNorm"), rows, C, c.rmsEps);
    gemm(xn, blockW(l, "qkv"), qkv, rows, C, qkvCols);
    dim3 g(rows, c.heads + c.kvHeads);
    qkNormRopeK<<<g, qkThreads, D * sizeof(float), STREAM>>>(qkv, blockW(l, "qNorm"), blockW(l, "kNorm"), cosSin, rows,
                                                             c.heads, c.kvHeads, D, c.rmsEps);
    float* Kl = K + (size_t)l * cacheRows * c.kvHeads * D;
    float* Vl = V + (size_t)l * cacheRows * c.kvHeads * D;
    stashKvK<<<blocks((size_t)rows * c.kvHeads * D), 256, 0, STREAM>>>(qkv, Kl, Vl, rows, c.heads, c.kvHeads, D,
                                                                       slot0);
    dim3 ga(rows, c.heads);
    constexpr int TILE = 64;
    size_t shared = ((size_t)D + (size_t)TILE * (D + 1) + TILE) * sizeof(float);
    attnK<TILE><<<ga, D, shared, STREAM>>>(qkv, Kl, Vl, ctx, limit, own, c.heads, c.kvHeads, D, qkvCols,
                                           c.kvHeads * D, scale);
    gemm(ctx, blockW(l, "attnOut"), proj, rows, c.heads * D, C);
    addK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(x, proj, (size_t)rows * C);

    rmsNormK<<<rows, 256, 0, STREAM>>>(x, xn, blockW(l, "ffnNorm"), rows, C, c.rmsEps);
    gemm(xn, blockW(l, "mlpUp"), mlp, rows, C, 2 * c.inter);
    swigluK<float><<<blocks((size_t)rows * c.inter), 256, 0, STREAM>>>(mlp, gate, rows, c.inter);
    gemm(gate, blockW(l, "mlpDown"), proj, rows, c.inter, C);
    addK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(x, proj, (size_t)rows * C);
  }
  if (logits) {
    rmsNormK<<<rows, 256, 0, STREAM>>>(x, xn, Wt(c, "finalNorm"), rows, C, c.rmsEps);
    gemm(xn, Wt(c, "lmHead"), logits, rows, C, c.vocab);
  }
}

}      // namespace mfold
