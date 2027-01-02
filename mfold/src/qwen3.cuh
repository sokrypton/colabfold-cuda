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

#ifndef LF_MFOLD_FUSE_F32
#define LF_MFOLD_FUSE_F32 0
#endif
#if LF_MFOLD_FUSE_F32 != 0 && LF_MFOLD_FUSE_F32 != 1
#error "LF_MFOLD_FUSE_F32 must be 0 or 1"
#endif

#ifndef LF_MFOLD_GQA_16R
#define LF_MFOLD_GQA_16R 0
#endif
#if LF_MFOLD_GQA_16R != 0 && LF_MFOLD_GQA_16R != 1
#error "LF_MFOLD_GQA_16R must be 0 or 1"
#endif

#ifndef LF_MFOLD_GQA_8R
#define LF_MFOLD_GQA_8R LF_MFOLD_GQA_16R
#endif
#if LF_MFOLD_GQA_8R != 0 && LF_MFOLD_GQA_8R != 1
#error "LF_MFOLD_GQA_8R must be 0 or 1"
#endif

#ifndef LF_MFOLD_FFN90
#define LF_MFOLD_FFN90 0
#endif
#if LF_MFOLD_FFN90 != 0 && LF_MFOLD_FFN90 != 1
#error "LF_MFOLD_FFN90 must be 0 or 1"
#endif

#if LF_MFOLD_FFN90
#include "ffn90.cuh"
#endif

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
  if (c.vocab <= 0) {
    fprintf(stderr, "Error: expected vocab > 0, got %d\n", c.vocab);
    lfExit(1);
  }
  auto checkTok = [&](const char* name, int id) {
    if (id < 0 || id >= c.vocab) {
      fprintf(stderr, "Error: %s=%d is outside vocab [0, %d)\n", name, id, c.vocab);
      lfExit(1);
    }
  };
  checkTok("meta/tok/contactsV1", c.tokContactsV1);
  checkTok("meta/tok/beginSequence", c.tokBeginSequence);
  checkTok("meta/tok/beginStatements", c.tokBeginStatements);
  checkTok("meta/tok/contact", c.tokContact);
  checkTok("meta/tok/end", c.tokEnd);
  checkTok("meta/tok/nTerm", c.tokNTerm);
  checkTok("meta/tok/cTerm", c.tokCTerm);
  checkTok("meta/tok/unk", c.tokUnk);
  for (int i = 0; i < 20; ++i) checkTok("meta/tok/aa", c.tokAa[i]);
  if (c.tokPos0 < 0 || c.tokPosCount <= 0 || (long long)c.tokPos0 + c.tokPosCount > c.vocab) {
    fprintf(stderr, "Error: position tokens [%d, %lld) are outside vocab [0, %d)\n",
            c.tokPos0, (long long)c.tokPos0 + c.tokPosCount, c.vocab);
    lfExit(1);
  }
  if (c.kvHeads <= 0 || c.heads <= 0 || c.heads % c.kvHeads) {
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
  if (!(c.ropeFactor > 1.f) || !(c.ropeLowFreq > 0.f && c.ropeHighFreq > c.ropeLowFreq)) return f;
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
    for (int j = d; j < n; j += D) sc[j] = sc[j] == -INFINITY ? 0.f : __expf(sc[j] - mNew);
    __syncthreads();
    float corr = mNew == -INFINITY ? 1.f : __expf(m - mNew);
    acc *= corr; l *= corr; m = mNew;
    for (int i = 0; i < n; ++i) { l += sc[i]; acc += sc[i] * V[(size_t)(k0 + i) * kStride + (size_t)kh * D + d]; }
    __syncthreads();
  }
  if (mine >= 0) {      // the row's own token, its one slot past the shared prefix
    const float* kp = K + (size_t)mine * kStride + (size_t)kh * D;
    float dot = 0.f;
    for (int t = 0; t < D; ++t) dot += qs[t] * kp[t];
    float s2 = dot * scale, mNew = fmaxf(m, s2), corr = mNew == -INFINITY ? 1.f : __expf(m - mNew);
    acc *= corr; l *= corr; m = mNew;
    float w = s2 == -INFINITY ? 0.f : __expf(s2 - m);
    l += w;
    acc += w * V[(size_t)mine * kStride + (size_t)kh * D + d];
  }
  out[(size_t)r * heads * D + (size_t)h * D + d] = l == 0.f ? 0.f : acc / l;
}

// Four query heads share one KV head. A (64, 4) block loads each K and V row once, with two warps
// per query head. Keep attnK's 64-key softmax tiles and its order of accumulation within a tile.
__global__ void attnGqa4K(const float* __restrict__ qkv, const float* __restrict__ K, const float* __restrict__ V,
                          float* __restrict__ out, const int* __restrict__ limit, const int* __restrict__ own,
                          int heads, int qStride, int kStride, float scale) {
  constexpr int D = 64, GROUP = 4;
  int r = blockIdx.x, kh = blockIdx.y, g = threadIdx.y, d = threadIdx.x;
  int h = kh * GROUP + g;
  size_t col = (size_t)kh * D + d;
  __shared__ float qs[GROUP][D], tile[D][D + 1], weights[GROUP][D], warpMax[GROUP][2];
  qs[g][d] = qkv[(size_t)r * qStride + (size_t)h * D + d];
  float acc = 0.f, m = -INFINITY, l = 0.f;
  int lim = limit[r], mine = own ? own[r] : -1;
  int tiles = (lim + D - 1) / D;
  for (int t = 0; t < tiles + (mine >= 0); ++t) {
    // The step's own key is a separate update even when the final prefix tile has room.
    int k0 = t == tiles ? mine : t * D;
    int n = t == tiles ? 1 : min(D, lim - k0);
    for (int i = g; i < n; i += GROUP) tile[i][d] = K[(size_t)(k0 + i) * kStride + col];
    __syncthreads();

    float score = -INFINITY;
    if (d < n) {
      float dot = 0.f;
      for (int i = 0; i < D; ++i) dot += qs[g][i] * tile[d][i];
      score = dot * scale;
    }
    float mx = score;
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, o));
    if ((d & 31) == 0) warpMax[g][d >> 5] = mx;
    __syncthreads();      // both maxima ready, all four heads done reading K

    float mNew = fmaxf(m, fmaxf(warpMax[g][0], warpMax[g][1]));
    if (d < n) weights[g][d] = score == -INFINITY ? 0.f : __expf(score - mNew);
    for (int i = g; i < n; i += GROUP) tile[i][d] = V[(size_t)(k0 + i) * kStride + col];
    __syncthreads();
    float corr = mNew == -INFINITY ? 1.f : __expf(m - mNew);
    acc *= corr; l *= corr; m = mNew;
    for (int i = 0; i < n; ++i) { l += weights[g][i]; acc += weights[g][i] * tile[i][d]; }
    __syncthreads();      // V must survive until all heads have consumed it
  }
  out[((size_t)r * heads + h) * D + d] = l == 0.f ? 0.f : acc / l;
}

#ifndef LF_MFOLD_GQA_2R
#define LF_MFOLD_GQA_2R 1
#endif

#if LF_MFOLD_GQA_2R
// Two rows share the prefix tile. One warp per (row, query head), two output columns per lane.
__global__ void attnGqa4TwoRowsK(const float* __restrict__ qkv, const float* __restrict__ K, const float* __restrict__ V,
                                 float* __restrict__ out, const int* __restrict__ limit, const int* __restrict__ own,
                                 int rows, int heads, int qStride, int kStride, float scale) {
  constexpr int D = 64, GROUP = 4, WARPS = 2 * GROUP;
  int d = threadIdx.x, w = threadIdx.y, row = w / GROUP, g = w % GROUP;
  int first = 2 * blockIdx.x, r = first + row, kh = blockIdx.y, h = kh * GROUP + g;
  int lim0 = limit[first], lim1 = first + 1 < rows ? limit[first + 1] : 0;
  int lim = row ? lim1 : lim0, end = max(lim0, lim1);
  int mine = own && r < rows ? own[r] : -1;
  size_t col = (size_t)kh * D + d;
  __shared__ float qs[WARPS][D], tile[D][D + 1], weights[WARPS][D];
  if (r < rows) {
    const float* q = qkv + (size_t)r * qStride + h * D;
    qs[w][d] = q[d];
    qs[w][d + 32] = q[d + 32];
  }

  float acc0 = 0.f, acc1 = 0.f, m = -INFINITY, l = 0.f;
  int tiles = (end + D - 1) / D;
  for (int t = 0; t < tiles + (own != nullptr); ++t) {
    // The whole block stages the longer prefix. The final update has a private slot per row.
    bool self = t == tiles;
    int k0 = self ? mine : t * D, offset = self ? row : 0;
    int count = self ? (mine >= 0) : min(D, end - k0);
    int n = self ? count : min(D, lim - k0);
    int start = self ? g : w;
    auto stage = [&](const float* cache) {
      #pragma unroll 4
      for (int j = 0; j < D; j += WARPS) {
        int i = start + j;
        if (i < count) {
          size_t src = (size_t)(k0 + i) * kStride + col;
          tile[offset + i][d] = cache[src];
          tile[offset + i][d + 32] = cache[src + 32];
        }
      }
    };
    stage(K);
    __syncthreads();

    float dot0 = 0.f, dot1 = 0.f;
    if (d < n) {
      #pragma unroll
      for (int i = 0; i < D; ++i) {
        dot0 += qs[w][i] * tile[offset + d][i];
        if (d + 32 < n) dot1 += qs[w][i] * tile[d + 32][i];
      }
    }
    float s0 = d < n ? dot0 * scale : -INFINITY, s1 = d + 32 < n ? dot1 * scale : -INFINITY;
    // Keep the two 32-key reductions and combine their maxima in the same order as attnGqa4K.
    float mx0 = s0, mx1 = s1;
    for (int o = 16; o; o >>= 1) {
      mx0 = fmaxf(mx0, __shfl_down_sync(0xffffffff, mx0, o));
      mx1 = fmaxf(mx1, __shfl_down_sync(0xffffffff, mx1, o));
    }
    float mNew = fmaxf(m, __shfl_sync(0xffffffff, fmaxf(mx0, mx1), 0));
    if (d < n) weights[w][d] = s0 == -INFINITY ? 0.f : __expf(s0 - mNew);
    if (d + 32 < n) weights[w][d + 32] = s1 == -INFINITY ? 0.f : __expf(s1 - mNew);
    __syncthreads();      // all warps have finished reading K
    stage(V);
    __syncthreads();
    if (n > 0) {
      float corr = mNew == -INFINITY ? 1.f : __expf(m - mNew);
      acc0 *= corr; acc1 *= corr; l *= corr; m = mNew;
      for (int i = 0; i < n; ++i) {
        float a = weights[w][i];
        l += a;
        acc0 += a * tile[offset + i][d];
        acc1 += a * tile[offset + i][d + 32];
      }
    }
    __syncthreads();      // even an unpaired last row needs all eight warps to stage the next tile
  }
  if (r < rows) {
    float* dst = out + ((size_t)r * heads + h) * D;
    dst[d] = l == 0.f ? 0.f : acc0 / l;
    dst[d + 32] = l == 0.f ? 0.f : acc1 / l;
  }
}
#endif

#if LF_MFOLD_GQA_16R || LF_MFOLD_GQA_8R
__device__ __forceinline__ void gqaCpAsyncCg16(void* smemPtr, const void* globPtr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(globPtr));
#else
  *reinterpret_cast<float4*>(smemPtr) = *reinterpret_cast<const float4*>(globPtr);
#endif
}
__device__ __forceinline__ void gqaCpAsyncCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n");
#endif
}
__device__ __forceinline__ void gqaCpAsyncWait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n");
#endif
}
#endif

#if LF_MFOLD_GQA_8R
// 8 rows x 4 GQA heads share each 64-key K/V tile (49 KiB dynamic smem, 0 static smem; fits on >=64 KiB GPUs).
// 128 threads = 8 half-warps of 16 lanes; each half-warp owns 1 row x 4 GQA heads (RM=4) x 4 keys/dims (RN=4).
// Grid is (kvHeads, blocks(rows, 8)) with reversed y so longest-prefix CTAs launch first across all KV heads.
// Preserves attnGqa4K's 64-key tile maxima, sequential FMA order, and exact FP32 division (0-ULP bit-exact).
inline constexpr size_t ATTN_GQA8_SMEM = (64 * 68 + 64 * 64 + 8 * 64 * 4 + 8 * 64 * 4) * sizeof(float);

__global__ void __launch_bounds__(128, 4)
attnGqa4EightRowsK(const float* __restrict__ qkv, const float* __restrict__ K, const float* __restrict__ V,
                   float* __restrict__ out, const int* __restrict__ limit, const int* __restrict__ own,
                   int rows, int heads, int qStride, int kStride, float scale) {
  constexpr int D = 64, GROUP = 4, KSTR = 68, ROWS_CTA = 8, KR_STEP = 8;
  const int tid = threadIdx.x, hw = tid >> 4, t = tid & 15, hwLane0 = tid & 16;
  // Swapped LPT grid: kh on x, longest prefix first on y across all KV heads.
  const int bx = gridDim.y - 1 - blockIdx.y, firstRow = bx * ROWS_CTA, kh = blockIdx.x;
  const int r = firstRow + hw;
  const int lim = r < rows ? limit[r] : 0;
  const int mine = (own && r < rows) ? own[r] : -1;
  // Ignore out-of-bounds tail rows in warpMinLim so live rows in the final CTA keep the fast path.
  const int limEff = r < rows ? lim : 0x7fffffff;
  const int warpMinLim = min(limEff, __shfl_xor_sync(0xffffffffu, limEff, 16));

  extern __shared__ float smem[];
  float* sK = smem;
  float* sV = sK + D * KSTR;
  float* sQ = sV + D * D;
  float* sW = sQ + ROWS_CTA * D * 4;
  int* shMaxLim = reinterpret_cast<int*>(sW);
  if (tid == 0) *shMaxLim = 0;
  __syncthreads();
  if (tid < ROWS_CTA && firstRow + tid < rows) atomicMax(shMaxLim, limit[firstRow + tid]);

  float* sQhw = sQ + hw * (D * 4);
  float* sWhw = sW + hw * (D * 4);
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    float4 q4 = r < rows ? *reinterpret_cast<const float4*>(qkv + (size_t)r * qStride + (size_t)(kh * GROUP + g) * D + t * 4)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
    sQhw[(t * 4 + 0) * 4 + g] = q4.x;
    sQhw[(t * 4 + 1) * 4 + g] = q4.y;
    sQhw[(t * 4 + 2) * 4 + g] = q4.z;
    sQhw[(t * 4 + 3) * 4 + g] = q4.w;
  }
  __syncthreads();

  const int maxLim = *shMaxLim, tiles = (maxLim + D - 1) / D;
  const size_t khOff = (size_t)kh * D;
  const int kr0 = tid >> 4, d4 = (tid & 15) << 2;
  const size_t gRowStep = (size_t)KR_STEP * (size_t)kStride;
  const size_t tileGStep = (size_t)D * (size_t)kStride;

  auto issueFull = [&](const float* baseSrc, float* baseDst, int dstStride) {
    const float* gp = baseSrc;
    float* sp = baseDst;
    const int sStep = KR_STEP * dstStride;
    #pragma unroll
    for (int s = 0; s < D / KR_STEP; ++s) { gqaCpAsyncCg16(sp, gp); gp += gRowStep; sp += sStep; }
    gqaCpAsyncCommit();
  };
  auto issuePartial = [&](const float* baseSrc, float* baseDst, int dstStride, int count) {
    const float* gp = baseSrc;
    float* sp = baseDst;
    const int sStep = KR_STEP * dstStride;
    #pragma unroll
    for (int s = 0; s < D / KR_STEP; ++s) {
      if (kr0 + s * KR_STEP < count) gqaCpAsyncCg16(sp, gp);
      gp += gRowStep;
      sp += sStep;
    }
    gqaCpAsyncCommit();
  };

  const float* Kbase = K + khOff + (size_t)kr0 * kStride + d4;
  const float* Vbase = V + khOff + (size_t)kr0 * kStride + d4;
  float* sKdst = sK + kr0 * KSTR + d4;
  float* sVdst = sV + kr0 * D + d4;

  if (tiles > 0) {
    if (maxLim >= D) issueFull(Kbase, sKdst, KSTR);
    else issuePartial(Kbase, sKdst, KSTR, maxLim);
  }

  float acc[4][4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) { acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.f; }
  float mRun[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float lRun[4] = {0.f, 0.f, 0.f, 0.f};

  for (int tile = 0; tile < tiles; ++tile) {
    const int k0 = tile * D;
    const size_t tileOff = (size_t)tile * tileGStep;
    const bool tileFullCta = (k0 + D <= maxLim);
    gqaCpAsyncWait0();
    __syncthreads();

    if (tileFullCta) issueFull(Vbase + tileOff, sVdst, D);
    else issuePartial(Vbase + tileOff, sVdst, D, maxLim - k0);

    const bool warpFull = tileFullCta && (warpMinLim >= k0 + D);
    const int n = max(0, min(D, lim - k0));

    if (warpFull) {
      float dot[4][4];
      #pragma unroll
      for (int g = 0; g < 4; ++g) { dot[g][0] = dot[g][1] = dot[g][2] = dot[g][3] = 0.f; }
      #pragma unroll 2
      for (int i = 0; i < D; i += 4) {
        float4 k0v = *reinterpret_cast<const float4*>(sK + (t + 0) * KSTR + i);
        float4 k1v = *reinterpret_cast<const float4*>(sK + (t + 16) * KSTR + i);
        float4 k2v = *reinterpret_cast<const float4*>(sK + (t + 32) * KSTR + i);
        float4 k3v = *reinterpret_cast<const float4*>(sK + (t + 48) * KSTR + i);
        auto step4 = [&](int u, float kv0, float kv1, float kv2, float kv3) {
          float4 qa = *reinterpret_cast<const float4*>(sQhw + (i + u) * 4);
          dot[0][0] += qa.x * kv0; dot[0][1] += qa.x * kv1; dot[0][2] += qa.x * kv2; dot[0][3] += qa.x * kv3;
          dot[1][0] += qa.y * kv0; dot[1][1] += qa.y * kv1; dot[1][2] += qa.y * kv2; dot[1][3] += qa.y * kv3;
          dot[2][0] += qa.z * kv0; dot[2][1] += qa.z * kv1; dot[2][2] += qa.z * kv2; dot[2][3] += qa.z * kv3;
          dot[3][0] += qa.w * kv0; dot[3][1] += qa.w * kv1; dot[3][2] += qa.w * kv2; dot[3][3] += qa.w * kv3;
        };
        step4(0, k0v.x, k1v.x, k2v.x, k3v.x);
        step4(1, k0v.y, k1v.y, k2v.y, k3v.y);
        step4(2, k0v.z, k1v.z, k2v.z, k3v.z);
        step4(3, k0v.w, k1v.w, k2v.w, k3v.w);
      }
      float mx[4];
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        dot[g][0] *= scale; dot[g][1] *= scale; dot[g][2] *= scale; dot[g][3] *= scale;
        mx[g] = fmaxf(fmaxf(dot[g][0], dot[g][1]), fmaxf(dot[g][2], dot[g][3]));
      }
      #pragma unroll
      for (int o = 8; o; o >>= 1) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) mx[g] = fmaxf(mx[g], __shfl_xor_sync(0xffffffffu, mx[g], o));
      }
      int changed = 0;
      #pragma unroll
      for (int g = 0; g < 4; ++g) changed |= (mx[g] > mRun[g]);
      if (__any_sync(0xffffffffu, changed)) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
          float mNew = fmaxf(mRun[g], mx[g]);
          if (mNew != mRun[g]) {
            float corr = (mNew == -INFINITY) ? 1.f : __expf(mRun[g] - mNew);
            acc[g][0] *= corr; acc[g][1] *= corr; acc[g][2] *= corr; acc[g][3] *= corr;
            lRun[g] *= corr;
            mRun[g] = mNew;
          }
        }
      }
      int allFin = (mRun[0] != -INFINITY) & (mRun[1] != -INFINITY) & (mRun[2] != -INFINITY) & (mRun[3] != -INFINITY);
      if (__all_sync(0xffffffffu, allFin)) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          *reinterpret_cast<float4*>(sWhw + (t + k * 16) * 4) = make_float4(
              __expf(dot[0][k] - mRun[0]), __expf(dot[1][k] - mRun[1]),
              __expf(dot[2][k] - mRun[2]), __expf(dot[3][k] - mRun[3]));
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          *reinterpret_cast<float4*>(sWhw + (t + k * 16) * 4) = make_float4(
              mRun[0] == -INFINITY ? 0.f : __expf(dot[0][k] - mRun[0]),
              mRun[1] == -INFINITY ? 0.f : __expf(dot[1][k] - mRun[1]),
              mRun[2] == -INFINITY ? 0.f : __expf(dot[2][k] - mRun[2]),
              mRun[3] == -INFINITY ? 0.f : __expf(dot[3][k] - mRun[3]));
        }
      }
    } else {
      float dot[4][4];
      #pragma unroll
      for (int g = 0; g < 4; ++g) { dot[g][0] = dot[g][1] = dot[g][2] = dot[g][3] = 0.f; }
      const bool v0 = (t + 0) < n, v1 = (t + 16) < n, v2 = (t + 32) < n, v3 = (t + 48) < n;
      if (n > 0) {
        for (int i = 0; i < D; i += 4) {
          float4 k0v = v0 ? *reinterpret_cast<const float4*>(sK + (t + 0) * KSTR + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          float4 k1v = v1 ? *reinterpret_cast<const float4*>(sK + (t + 16) * KSTR + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          float4 k2v = v2 ? *reinterpret_cast<const float4*>(sK + (t + 32) * KSTR + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          float4 k3v = v3 ? *reinterpret_cast<const float4*>(sK + (t + 48) * KSTR + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          auto step4 = [&](int u, float kv0, float kv1, float kv2, float kv3) {
            float4 qa = *reinterpret_cast<const float4*>(sQhw + (i + u) * 4);
            dot[0][0] += qa.x * kv0; dot[0][1] += qa.x * kv1; dot[0][2] += qa.x * kv2; dot[0][3] += qa.x * kv3;
            dot[1][0] += qa.y * kv0; dot[1][1] += qa.y * kv1; dot[1][2] += qa.y * kv2; dot[1][3] += qa.y * kv3;
            dot[2][0] += qa.z * kv0; dot[2][1] += qa.z * kv1; dot[2][2] += qa.z * kv2; dot[2][3] += qa.z * kv3;
            dot[3][0] += qa.w * kv0; dot[3][1] += qa.w * kv1; dot[3][2] += qa.w * kv2; dot[3][3] += qa.w * kv3;
          };
          step4(0, k0v.x, k1v.x, k2v.x, k3v.x);
          step4(1, k0v.y, k1v.y, k2v.y, k3v.y);
          step4(2, k0v.z, k1v.z, k2v.z, k3v.z);
          step4(3, k0v.w, k1v.w, k2v.w, k3v.w);
        }
      }
      float wOut[4][4];
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        float s0 = v0 ? dot[g][0] * scale : -INFINITY;
        float s1 = v1 ? dot[g][1] * scale : -INFINITY;
        float s2 = v2 ? dot[g][2] * scale : -INFINITY;
        float s3 = v3 ? dot[g][3] * scale : -INFINITY;
        float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        #pragma unroll
        for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float mNew = fmaxf(mRun[g], mx);
        if (n > 0 && mNew != mRun[g]) {
          float corr = mNew == -INFINITY ? 1.f : __expf(mRun[g] - mNew);
          acc[g][0] *= corr; acc[g][1] *= corr; acc[g][2] *= corr; acc[g][3] *= corr;
          lRun[g] *= corr;
          mRun[g] = mNew;
        }
        wOut[0][g] = (n > 0 && s0 != -INFINITY) ? __expf(s0 - mNew) : 0.f;
        wOut[1][g] = (n > 0 && s1 != -INFINITY) ? __expf(s1 - mNew) : 0.f;
        wOut[2][g] = (n > 0 && s2 != -INFINITY) ? __expf(s2 - mNew) : 0.f;
        wOut[3][g] = (n > 0 && s3 != -INFINITY) ? __expf(s3 - mNew) : 0.f;
      }
      #pragma unroll
      for (int k = 0; k < 4; ++k)
        *reinterpret_cast<float4*>(sWhw + (t + k * 16) * 4) = make_float4(wOut[k][0], wOut[k][1], wOut[k][2], wOut[k][3]);
    }

    gqaCpAsyncWait0();
    __syncthreads();

    if (tile + 1 < tiles) {
      int kNext = (tile + 1) * D;
      size_t nextOff = (size_t)(tile + 1) * tileGStep;
      if (kNext + D <= maxLim) issueFull(Kbase + nextOff, sKdst, KSTR);
      else issuePartial(Kbase + nextOff, sKdst, KSTR, maxLim - kNext);
    }

    if (warpFull) {
      float4 vCur = *reinterpret_cast<const float4*>(sV + 0 * D + t * 4);
      float4 wCur = *reinterpret_cast<const float4*>(sWhw + 0 * 4);
      #pragma unroll 4
      for (int i = 0; i < D; ++i) {
        float4 vNxt, wNxt;
        if (i + 1 < D) {
          vNxt = *reinterpret_cast<const float4*>(sV + (i + 1) * D + t * 4);
          wNxt = *reinterpret_cast<const float4*>(sWhw + (i + 1) * 4);
        }
        lRun[0] += wCur.x; lRun[1] += wCur.y; lRun[2] += wCur.z; lRun[3] += wCur.w;
        acc[0][0] += wCur.x * vCur.x; acc[0][1] += wCur.x * vCur.y; acc[0][2] += wCur.x * vCur.z; acc[0][3] += wCur.x * vCur.w;
        acc[1][0] += wCur.y * vCur.x; acc[1][1] += wCur.y * vCur.y; acc[1][2] += wCur.y * vCur.z; acc[1][3] += wCur.y * vCur.w;
        acc[2][0] += wCur.z * vCur.x; acc[2][1] += wCur.z * vCur.y; acc[2][2] += wCur.z * vCur.z; acc[2][3] += wCur.z * vCur.w;
        acc[3][0] += wCur.w * vCur.x; acc[3][1] += wCur.w * vCur.y; acc[3][2] += wCur.w * vCur.z; acc[3][3] += wCur.w * vCur.w;
        vCur = vNxt; wCur = wNxt;
      }
    } else if (n > 0) {
      for (int i = 0; i < n; ++i) {
        float4 vv = *reinterpret_cast<const float4*>(sV + i * D + t * 4);
        float4 wv = *reinterpret_cast<const float4*>(sWhw + i * 4);
        lRun[0] += wv.x; lRun[1] += wv.y; lRun[2] += wv.z; lRun[3] += wv.w;
        acc[0][0] += wv.x * vv.x; acc[0][1] += wv.x * vv.y; acc[0][2] += wv.x * vv.z; acc[0][3] += wv.x * vv.w;
        acc[1][0] += wv.y * vv.x; acc[1][1] += wv.y * vv.y; acc[1][2] += wv.y * vv.z; acc[1][3] += wv.y * vv.w;
        acc[2][0] += wv.z * vv.x; acc[2][1] += wv.z * vv.y; acc[2][2] += wv.z * vv.z; acc[2][3] += wv.z * vv.w;
        acc[3][0] += wv.w * vv.x; acc[3][1] += wv.w * vv.y; acc[3][2] += wv.w * vv.z; acc[3][3] += wv.w * vv.w;
      }
    }
  }

  if (own != nullptr) {
    float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
    float myDot = 0.f;
    if (mine >= 0) {
      const float* kp = K + (size_t)mine * kStride + khOff;
      const float* vp = V + (size_t)mine * kStride + khOff;
      vv = *reinterpret_cast<const float4*>(vp + t * 4);
      if (t < 4) {
        float d0 = 0.f;
        for (int i = 0; i < D; ++i) d0 += sQhw[i * 4 + t] * kp[i];
        myDot = d0;
      }
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      float dotG = __shfl_sync(0xffffffffu, myDot, hwLane0 + g);
      if (mine >= 0) {
        float s = dotG * scale;
        float mNew = fmaxf(mRun[g], s);
        float corr = mNew == -INFINITY ? 1.f : __expf(mRun[g] - mNew);
        float w = s == -INFINITY ? 0.f : __expf(s - mNew);
        acc[g][0] = __fmaf_rn(w, vv.x, __fmul_rn(acc[g][0], corr));
        acc[g][1] = __fmaf_rn(w, vv.y, __fmul_rn(acc[g][1], corr));
        acc[g][2] = __fmaf_rn(w, vv.z, __fmul_rn(acc[g][2], corr));
        acc[g][3] = __fmaf_rn(w, vv.w, __fmul_rn(acc[g][3], corr));
        lRun[g] = __fadd_rn(__fmul_rn(lRun[g], corr), w);
        mRun[g] = mNew;
      }
    }
  }

  if (r < rows) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      float lm = lRun[g];
      float4 o4 = (lm == 0.f) ? make_float4(0.f, 0.f, 0.f, 0.f)
                              : make_float4(acc[g][0] / lm, acc[g][1] / lm, acc[g][2] / lm, acc[g][3] / lm);
      *reinterpret_cast<float4*>(out + ((size_t)r * heads + kh * GROUP + g) * D + t * 4) = o4;
    }
  }
}
#endif

#if LF_MFOLD_GQA_16R
// 16 rows x 4 GQA heads share each 64-key K/V tile (65 KiB dynamic smem, 0 static smem).
// 128 threads = 8 half-warps of 16 lanes; each lane owns 2 rows x 4 GQA heads (RM=8) x 4 keys/dims (RN=4).
// Grid is (kvHeads, blocks(rows, 16)) with reversed y so longest-prefix CTAs launch first across all KV heads.
// Preserves attnGqa4K's 64-key tile maxima, sequential FMA order, and exact FP32 division (0-ULP bit-exact).
inline constexpr size_t ATTN_GQA16_SMEM = (64 * 68 + 64 * 64 + 16 * 64 * 4 + 16 * 64 * 4) * sizeof(float);

__global__ void __launch_bounds__(128, 3)
attnGqa4SixteenRowsK(const float* __restrict__ qkv, const float* __restrict__ K, const float* __restrict__ V,
                     float* __restrict__ out, const int* __restrict__ limit, const int* __restrict__ own,
                     int rows, int heads, int qStride, int kStride, float scale) {
  constexpr int D = 64, GROUP = 4, KSTR = 68, NHW = 8, ROWS_CTA = 16, KR_STEP = 8;
  const int tid = threadIdx.x, hw = tid >> 4, t = tid & 15, hwLane0 = tid & 16;
  // Swapped LPT grid: kh on x, longest prefix first on y across all KV heads.
  const int bx = gridDim.y - 1 - blockIdx.y, firstRow = bx * ROWS_CTA, kh = blockIdx.x;
  const int r0 = firstRow + hw * 2, r1 = r0 + 1;
  const int lim0 = r0 < rows ? limit[r0] : 0, lim1 = r1 < rows ? limit[r1] : 0;
  const int own0 = (own && r0 < rows) ? own[r0] : -1, own1 = (own && r1 < rows) ? own[r1] : -1;
  // Ignore out-of-bounds tail rows in warpMinLim so live rows in the final CTA keep the fast path.
  const int hwMinLim = min(r0 < rows ? lim0 : 0x7fffffff, r1 < rows ? lim1 : 0x7fffffff);
  const int warpMinLim = min(hwMinLim, __shfl_xor_sync(0xffffffffu, hwMinLim, 16));

  extern __shared__ float smem[];
  float* sK = smem;
  float* sV = sK + D * KSTR;
  float* sQ = sV + D * D;
  float* sW = sQ + NHW * D * 8;
  int* shMaxLim = reinterpret_cast<int*>(sW);
  if (tid == 0) *shMaxLim = 0;
  __syncthreads();
  if (tid < ROWS_CTA && firstRow + tid < rows) atomicMax(shMaxLim, limit[firstRow + tid]);

  float* sQhw = sQ + hw * (D * 8);
  float* sWhw = sW + hw * (D * 8);
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    int r = (m < 4) ? r0 : r1, g = m & 3;
    float4 q4 = r < rows ? *reinterpret_cast<const float4*>(qkv + (size_t)r * qStride + (size_t)(kh * GROUP + g) * D + t * 4)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
    sQhw[(t * 4 + 0) * 8 + m] = q4.x;
    sQhw[(t * 4 + 1) * 8 + m] = q4.y;
    sQhw[(t * 4 + 2) * 8 + m] = q4.z;
    sQhw[(t * 4 + 3) * 8 + m] = q4.w;
  }
  __syncthreads();

  const int maxLim = *shMaxLim, tiles = (maxLim + D - 1) / D;
  const size_t khOff = (size_t)kh * D;
  const int kr0 = tid >> 4, d4 = (tid & 15) << 2;
  const size_t gRowStep = (size_t)KR_STEP * (size_t)kStride;
  const size_t tileGStep = (size_t)D * (size_t)kStride;

  auto issueFull = [&](const float* baseSrc, float* baseDst, int dstStride) {
    const float* gp = baseSrc;
    float* sp = baseDst;
    const int sStep = KR_STEP * dstStride;
    #pragma unroll
    for (int s = 0; s < D / KR_STEP; ++s) { gqaCpAsyncCg16(sp, gp); gp += gRowStep; sp += sStep; }
    gqaCpAsyncCommit();
  };
  auto issuePartial = [&](const float* baseSrc, float* baseDst, int dstStride, int count) {
    const float* gp = baseSrc;
    float* sp = baseDst;
    const int sStep = KR_STEP * dstStride;
    #pragma unroll
    for (int s = 0; s < D / KR_STEP; ++s) {
      if (kr0 + s * KR_STEP < count) gqaCpAsyncCg16(sp, gp);
      gp += gRowStep;
      sp += sStep;
    }
    gqaCpAsyncCommit();
  };

  const float* Kbase = K + khOff + (size_t)kr0 * kStride + d4;
  const float* Vbase = V + khOff + (size_t)kr0 * kStride + d4;
  float* sKdst = sK + kr0 * KSTR + d4;
  float* sVdst = sV + kr0 * D + d4;

  if (tiles > 0) {
    if (maxLim >= D) issueFull(Kbase, sKdst, KSTR);
    else issuePartial(Kbase, sKdst, KSTR, maxLim);
  }

  float acc[8][4];
  #pragma unroll
  for (int m = 0; m < 8; ++m) { acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f; }
  float mRun[8];
  #pragma unroll
  for (int m = 0; m < 8; ++m) mRun[m] = -INFINITY;
  float lMine = 0.f;

  for (int tile = 0; tile < tiles; ++tile) {
    const int k0 = tile * D;
    const size_t tileOff = (size_t)tile * tileGStep;
    const bool tileFullCta = (k0 + D <= maxLim);
    gqaCpAsyncWait0();
    __syncthreads();

    if (tileFullCta) issueFull(Vbase + tileOff, sVdst, D);
    else issuePartial(Vbase + tileOff, sVdst, D, maxLim - k0);

    // Compare warpMinLim directly against k0 + D (avoid testing clamped n == D, which hits a ptxas 12.6
    // sm_90a VIMNMX.RELU predicate-aliasing miscompile). Also require tileFullCta for all-OOB tail warps.
    const bool warpFull = tileFullCta && (warpMinLim >= k0 + D);
    const int n0 = max(0, min(D, lim0 - k0));
    const int n1 = max(0, min(D, lim1 - k0));
    const int nMax = max(n0, n1);

    if (warpFull) {
      float dot[8][4];
      #pragma unroll
      for (int m = 0; m < 8; ++m) { dot[m][0] = dot[m][1] = dot[m][2] = dot[m][3] = 0.f; }
      #pragma unroll 2
      for (int i = 0; i < D; i += 4) {
        float4 k0v = *reinterpret_cast<const float4*>(sK + (t + 0) * KSTR + i);
        float4 k1v = *reinterpret_cast<const float4*>(sK + (t + 16) * KSTR + i);
        float4 k2v = *reinterpret_cast<const float4*>(sK + (t + 32) * KSTR + i);
        float4 k3v = *reinterpret_cast<const float4*>(sK + (t + 48) * KSTR + i);
        auto step4 = [&](int u, float kv0, float kv1, float kv2, float kv3) {
          float4 qa = *reinterpret_cast<const float4*>(sQhw + (i + u) * 8 + 0);
          float4 qb = *reinterpret_cast<const float4*>(sQhw + (i + u) * 8 + 4);
          dot[0][0] += qa.x * kv0; dot[0][1] += qa.x * kv1; dot[0][2] += qa.x * kv2; dot[0][3] += qa.x * kv3;
          dot[1][0] += qa.y * kv0; dot[1][1] += qa.y * kv1; dot[1][2] += qa.y * kv2; dot[1][3] += qa.y * kv3;
          dot[2][0] += qa.z * kv0; dot[2][1] += qa.z * kv1; dot[2][2] += qa.z * kv2; dot[2][3] += qa.z * kv3;
          dot[3][0] += qa.w * kv0; dot[3][1] += qa.w * kv1; dot[3][2] += qa.w * kv2; dot[3][3] += qa.w * kv3;
          dot[4][0] += qb.x * kv0; dot[4][1] += qb.x * kv1; dot[4][2] += qb.x * kv2; dot[4][3] += qb.x * kv3;
          dot[5][0] += qb.y * kv0; dot[5][1] += qb.y * kv1; dot[5][2] += qb.y * kv2; dot[5][3] += qb.y * kv3;
          dot[6][0] += qb.z * kv0; dot[6][1] += qb.z * kv1; dot[6][2] += qb.z * kv2; dot[6][3] += qb.z * kv3;
          dot[7][0] += qb.w * kv0; dot[7][1] += qb.w * kv1; dot[7][2] += qb.w * kv2; dot[7][3] += qb.w * kv3;
        };
        step4(0, k0v.x, k1v.x, k2v.x, k3v.x);
        step4(1, k0v.y, k1v.y, k2v.y, k3v.y);
        step4(2, k0v.z, k1v.z, k2v.z, k3v.z);
        step4(3, k0v.w, k1v.w, k2v.w, k3v.w);
      }
      float mx[8];
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        dot[m][0] *= scale; dot[m][1] *= scale; dot[m][2] *= scale; dot[m][3] *= scale;
        mx[m] = fmaxf(fmaxf(dot[m][0], dot[m][1]), fmaxf(dot[m][2], dot[m][3]));
      }
      #pragma unroll
      for (int o = 8; o; o >>= 1) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) mx[m] = fmaxf(mx[m], __shfl_xor_sync(0xffffffffu, mx[m], o));
      }
      int changed = 0;
      #pragma unroll
      for (int m = 0; m < 8; ++m) changed |= (mx[m] > mRun[m]);
      if (__any_sync(0xffffffffu, changed)) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          float mNew = fmaxf(mRun[m], mx[m]);
          if (mNew != mRun[m]) {
            float corr = (mNew == -INFINITY) ? 1.f : __expf(mRun[m] - mNew);
            acc[m][0] *= corr; acc[m][1] *= corr; acc[m][2] *= corr; acc[m][3] *= corr;
            if (t == m) lMine *= corr;
            mRun[m] = mNew;
          }
        }
      }
      int allFin = 1;
      #pragma unroll
      for (int m = 0; m < 8; ++m) allFin &= (mRun[m] != -INFINITY);
      if (__all_sync(0xffffffffu, allFin)) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          float4 wa = make_float4(__expf(dot[0][r] - mRun[0]), __expf(dot[1][r] - mRun[1]),
                                  __expf(dot[2][r] - mRun[2]), __expf(dot[3][r] - mRun[3]));
          float4 wb = make_float4(__expf(dot[4][r] - mRun[4]), __expf(dot[5][r] - mRun[5]),
                                  __expf(dot[6][r] - mRun[6]), __expf(dot[7][r] - mRun[7]));
          *reinterpret_cast<float4*>(sWhw + (t + r * 16) * 8 + 0) = wa;
          *reinterpret_cast<float4*>(sWhw + (t + r * 16) * 8 + 4) = wb;
        }
      } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          float4 wa = make_float4(
              mRun[0] == -INFINITY ? 0.f : __expf(dot[0][r] - mRun[0]),
              mRun[1] == -INFINITY ? 0.f : __expf(dot[1][r] - mRun[1]),
              mRun[2] == -INFINITY ? 0.f : __expf(dot[2][r] - mRun[2]),
              mRun[3] == -INFINITY ? 0.f : __expf(dot[3][r] - mRun[3]));
          float4 wb = make_float4(
              mRun[4] == -INFINITY ? 0.f : __expf(dot[4][r] - mRun[4]),
              mRun[5] == -INFINITY ? 0.f : __expf(dot[5][r] - mRun[5]),
              mRun[6] == -INFINITY ? 0.f : __expf(dot[6][r] - mRun[6]),
              mRun[7] == -INFINITY ? 0.f : __expf(dot[7][r] - mRun[7]));
          *reinterpret_cast<float4*>(sWhw + (t + r * 16) * 8 + 0) = wa;
          *reinterpret_cast<float4*>(sWhw + (t + r * 16) * 8 + 4) = wb;
        }
      }
    } else {
      float dot[8][4];
      #pragma unroll
      for (int m = 0; m < 8; ++m) { dot[m][0] = dot[m][1] = dot[m][2] = dot[m][3] = 0.f; }
      const bool v0 = (t + 0) < nMax, v1 = (t + 16) < nMax, v2 = (t + 32) < nMax, v3 = (t + 48) < nMax;
      if (nMax > 0) {
        for (int i = 0; i < D; i += 4) {
          float4 k0v = v0 ? *reinterpret_cast<const float4*>(sK + (t + 0) * KSTR + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          float4 k1v = v1 ? *reinterpret_cast<const float4*>(sK + (t + 16) * KSTR + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          float4 k2v = v2 ? *reinterpret_cast<const float4*>(sK + (t + 32) * KSTR + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          float4 k3v = v3 ? *reinterpret_cast<const float4*>(sK + (t + 48) * KSTR + i) : make_float4(0.f, 0.f, 0.f, 0.f);
          auto step4 = [&](int u, float kv0, float kv1, float kv2, float kv3) {
            float4 qa = *reinterpret_cast<const float4*>(sQhw + (i + u) * 8 + 0);
            float4 qb = *reinterpret_cast<const float4*>(sQhw + (i + u) * 8 + 4);
            dot[0][0] += qa.x * kv0; dot[0][1] += qa.x * kv1; dot[0][2] += qa.x * kv2; dot[0][3] += qa.x * kv3;
            dot[1][0] += qa.y * kv0; dot[1][1] += qa.y * kv1; dot[1][2] += qa.y * kv2; dot[1][3] += qa.y * kv3;
            dot[2][0] += qa.z * kv0; dot[2][1] += qa.z * kv1; dot[2][2] += qa.z * kv2; dot[2][3] += qa.z * kv3;
            dot[3][0] += qa.w * kv0; dot[3][1] += qa.w * kv1; dot[3][2] += qa.w * kv2; dot[3][3] += qa.w * kv3;
            dot[4][0] += qb.x * kv0; dot[4][1] += qb.x * kv1; dot[4][2] += qb.x * kv2; dot[4][3] += qb.x * kv3;
            dot[5][0] += qb.y * kv0; dot[5][1] += qb.y * kv1; dot[5][2] += qb.y * kv2; dot[5][3] += qb.y * kv3;
            dot[6][0] += qb.z * kv0; dot[6][1] += qb.z * kv1; dot[6][2] += qb.z * kv2; dot[6][3] += qb.z * kv3;
            dot[7][0] += qb.w * kv0; dot[7][1] += qb.w * kv1; dot[7][2] += qb.w * kv2; dot[7][3] += qb.w * kv3;
          };
          step4(0, k0v.x, k1v.x, k2v.x, k3v.x);
          step4(1, k0v.y, k1v.y, k2v.y, k3v.y);
          step4(2, k0v.z, k1v.z, k2v.z, k3v.z);
          step4(3, k0v.w, k1v.w, k2v.w, k3v.w);
        }
      }
      float wOut[4][4];
      #pragma unroll
      for (int grp = 0; grp < 2; ++grp) {
        int nm = grp ? n1 : n0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
          int m = grp * 4 + g;
          float s0 = (t + 0) < nm ? dot[m][0] * scale : -INFINITY;
          float s1 = (t + 16) < nm ? dot[m][1] * scale : -INFINITY;
          float s2 = (t + 32) < nm ? dot[m][2] * scale : -INFINITY;
          float s3 = (t + 48) < nm ? dot[m][3] * scale : -INFINITY;
          float mx = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
          #pragma unroll
          for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
          float mNew = fmaxf(mRun[m], mx);
          if (nm > 0 && mNew != mRun[m]) {
            float corr = mNew == -INFINITY ? 1.f : __expf(mRun[m] - mNew);
            acc[m][0] *= corr; acc[m][1] *= corr; acc[m][2] *= corr; acc[m][3] *= corr;
            if (t == m) lMine *= corr;
            mRun[m] = mNew;
          }
          wOut[0][g] = (nm > 0 && s0 != -INFINITY) ? __expf(s0 - mNew) : 0.f;
          wOut[1][g] = (nm > 0 && s1 != -INFINITY) ? __expf(s1 - mNew) : 0.f;
          wOut[2][g] = (nm > 0 && s2 != -INFINITY) ? __expf(s2 - mNew) : 0.f;
          wOut[3][g] = (nm > 0 && s3 != -INFINITY) ? __expf(s3 - mNew) : 0.f;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r)
          *reinterpret_cast<float4*>(sWhw + (t + r * 16) * 8 + grp * 4) =
              make_float4(wOut[r][0], wOut[r][1], wOut[r][2], wOut[r][3]);
      }
    }

    gqaCpAsyncWait0();
    __syncthreads();

    if (tile + 1 < tiles) {
      int kNext = (tile + 1) * D;
      size_t nextOff = (size_t)(tile + 1) * tileGStep;
      if (kNext + D <= maxLim) issueFull(Kbase + nextOff, sKdst, KSTR);
      else issuePartial(Kbase + nextOff, sKdst, KSTR, maxLim - kNext);
    }

    if (warpFull) {
      float4 vCur = *reinterpret_cast<const float4*>(sV + 0 * D + t * 4);
      float4 waCur = *reinterpret_cast<const float4*>(sWhw + 0 * 8 + 0);
      float4 wbCur = *reinterpret_cast<const float4*>(sWhw + 0 * 8 + 4);
      #pragma unroll 4
      for (int i = 0; i < D; ++i) {
        float4 vNxt, waNxt, wbNxt;
        if (i + 1 < D) {
          vNxt = *reinterpret_cast<const float4*>(sV + (i + 1) * D + t * 4);
          waNxt = *reinterpret_cast<const float4*>(sWhw + (i + 1) * 8 + 0);
          wbNxt = *reinterpret_cast<const float4*>(sWhw + (i + 1) * 8 + 4);
        }
        if (t < 8) lMine += sWhw[i * 8 + t];
        acc[0][0] += waCur.x * vCur.x; acc[0][1] += waCur.x * vCur.y; acc[0][2] += waCur.x * vCur.z; acc[0][3] += waCur.x * vCur.w;
        acc[1][0] += waCur.y * vCur.x; acc[1][1] += waCur.y * vCur.y; acc[1][2] += waCur.y * vCur.z; acc[1][3] += waCur.y * vCur.w;
        acc[2][0] += waCur.z * vCur.x; acc[2][1] += waCur.z * vCur.y; acc[2][2] += waCur.z * vCur.z; acc[2][3] += waCur.z * vCur.w;
        acc[3][0] += waCur.w * vCur.x; acc[3][1] += waCur.w * vCur.y; acc[3][2] += waCur.w * vCur.z; acc[3][3] += waCur.w * vCur.w;
        acc[4][0] += wbCur.x * vCur.x; acc[4][1] += wbCur.x * vCur.y; acc[4][2] += wbCur.x * vCur.z; acc[4][3] += wbCur.x * vCur.w;
        acc[5][0] += wbCur.y * vCur.x; acc[5][1] += wbCur.y * vCur.y; acc[5][2] += wbCur.y * vCur.z; acc[5][3] += wbCur.y * vCur.w;
        acc[6][0] += wbCur.z * vCur.x; acc[6][1] += wbCur.z * vCur.y; acc[6][2] += wbCur.z * vCur.z; acc[6][3] += wbCur.z * vCur.w;
        acc[7][0] += wbCur.w * vCur.x; acc[7][1] += wbCur.w * vCur.y; acc[7][2] += wbCur.w * vCur.z; acc[7][3] += wbCur.w * vCur.w;
        vCur = vNxt; waCur = waNxt; wbCur = wbNxt;
      }
    } else if (nMax > 0) {
      for (int i = 0; i < nMax; ++i) {
        float4 vv = *reinterpret_cast<const float4*>(sV + i * D + t * 4);
        if (i < n0) {
          float4 wa = *reinterpret_cast<const float4*>(sWhw + i * 8 + 0);
          if (t < 4) lMine += sWhw[i * 8 + t];
          acc[0][0] += wa.x * vv.x; acc[0][1] += wa.x * vv.y; acc[0][2] += wa.x * vv.z; acc[0][3] += wa.x * vv.w;
          acc[1][0] += wa.y * vv.x; acc[1][1] += wa.y * vv.y; acc[1][2] += wa.y * vv.z; acc[1][3] += wa.y * vv.w;
          acc[2][0] += wa.z * vv.x; acc[2][1] += wa.z * vv.y; acc[2][2] += wa.z * vv.z; acc[2][3] += wa.z * vv.w;
          acc[3][0] += wa.w * vv.x; acc[3][1] += wa.w * vv.y; acc[3][2] += wa.w * vv.z; acc[3][3] += wa.w * vv.w;
        }
        if (i < n1) {
          float4 wb = *reinterpret_cast<const float4*>(sWhw + i * 8 + 4);
          if (t >= 4 && t < 8) lMine += sWhw[i * 8 + t];
          acc[4][0] += wb.x * vv.x; acc[4][1] += wb.x * vv.y; acc[4][2] += wb.x * vv.z; acc[4][3] += wb.x * vv.w;
          acc[5][0] += wb.y * vv.x; acc[5][1] += wb.y * vv.y; acc[5][2] += wb.y * vv.z; acc[5][3] += wb.y * vv.w;
          acc[6][0] += wb.z * vv.x; acc[6][1] += wb.z * vv.y; acc[6][2] += wb.z * vv.z; acc[6][3] += wb.z * vv.w;
          acc[7][0] += wb.w * vv.x; acc[7][1] += wb.w * vv.y; acc[7][2] += wb.w * vv.z; acc[7][3] += wb.w * vv.w;
        }
      }
    }
  }

  if (own != nullptr) {
    // Keep __shfl_sync(0xffffffffu, ...) outside per-row own >= 0 guards so all 32 lanes converge.
    {
      float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
      float myDot = 0.f;
      if (own0 >= 0) {
        const float* kp = K + (size_t)own0 * kStride + khOff;
        const float* vp = V + (size_t)own0 * kStride + khOff;
        vv = *reinterpret_cast<const float4*>(vp + t * 4);
        if (t < 4) {
          float d0 = 0.f;
          for (int i = 0; i < D; ++i) d0 += sQhw[i * 8 + t] * kp[i];
          myDot = d0;
        }
      }
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        float dotG = __shfl_sync(0xffffffffu, myDot, hwLane0 + g);
        if (own0 >= 0) {
          float s = dotG * scale;
          float mNew = fmaxf(mRun[g], s);
          float corr = mNew == -INFINITY ? 1.f : __expf(mRun[g] - mNew);
          float w = s == -INFINITY ? 0.f : __expf(s - mNew);
          acc[g][0] = __fmaf_rn(w, vv.x, __fmul_rn(acc[g][0], corr));
          acc[g][1] = __fmaf_rn(w, vv.y, __fmul_rn(acc[g][1], corr));
          acc[g][2] = __fmaf_rn(w, vv.z, __fmul_rn(acc[g][2], corr));
          acc[g][3] = __fmaf_rn(w, vv.w, __fmul_rn(acc[g][3], corr));
          if (t == g) lMine = __fadd_rn(__fmul_rn(lMine, corr), w);
          mRun[g] = mNew;
        }
      }
    }
    {
      float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
      float myDot = 0.f;
      if (own1 >= 0) {
        const float* kp = K + (size_t)own1 * kStride + khOff;
        const float* vp = V + (size_t)own1 * kStride + khOff;
        vv = *reinterpret_cast<const float4*>(vp + t * 4);
        if (t < 4) {
          float d0 = 0.f;
          for (int i = 0; i < D; ++i) d0 += sQhw[i * 8 + 4 + t] * kp[i];
          myDot = d0;
        }
      }
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        int m = 4 + g;
        float dotG = __shfl_sync(0xffffffffu, myDot, hwLane0 + g);
        if (own1 >= 0) {
          float s = dotG * scale;
          float mNew = fmaxf(mRun[m], s);
          float corr = mNew == -INFINITY ? 1.f : __expf(mRun[m] - mNew);
          float w = s == -INFINITY ? 0.f : __expf(s - mNew);
          acc[m][0] = __fmaf_rn(w, vv.x, __fmul_rn(acc[m][0], corr));
          acc[m][1] = __fmaf_rn(w, vv.y, __fmul_rn(acc[m][1], corr));
          acc[m][2] = __fmaf_rn(w, vv.z, __fmul_rn(acc[m][2], corr));
          acc[m][3] = __fmaf_rn(w, vv.w, __fmul_rn(acc[m][3], corr));
          if (t == m) lMine = __fadd_rn(__fmul_rn(lMine, corr), w);
          mRun[m] = mNew;
        }
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    float lm = __shfl_sync(0xffffffffu, lMine, hwLane0 + m);
    int r = (m < 4) ? r0 : r1, g = m & 3;
    if (r < rows) {
      float4 o4 = (lm == 0.f) ? make_float4(0.f, 0.f, 0.f, 0.f)
                              : make_float4(acc[m][0] / lm, acc[m][1] / lm, acc[m][2] / lm, acc[m][3] / lm);
      *reinterpret_cast<float4*>(out + ((size_t)r * heads + kh * GROUP + g) * D + t * 4) = o4;
    }
  }
}
#endif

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

#if LF_MFOLD_FUSE_F32 || LF_MFOLD_FFN90
// Preserve rmsNormK's per-thread sum order. Cache up to 2048 columns at 256 threads,
// then reload only the remaining columns from the updated residual.
__global__ void addRmsNormF32K(float* __restrict__ x, const float* __restrict__ d, float* __restrict__ y,
                               const float* __restrict__ scale, int C, float eps) {
  int r = blockIdx.x;
  float* xr = x + (size_t)r * C;
  const float* dr = d + (size_t)r * C;
  float* yr = y + (size_t)r * C;
  constexpr int REG_C = 8;
  float cached[REG_C];
  float sum = 0.f;
  #pragma unroll
  for (int i = 0; i < REG_C; ++i) {
    int c = threadIdx.x + i * blockDim.x;
    if (c < C) {
      float v = xr[c] + dr[c];
      xr[c] = cached[i] = v;
      sum += v * v;
    }
  }
  for (int c = threadIdx.x + REG_C * blockDim.x; c < C; c += blockDim.x) {
    float v = xr[c] + dr[c];
    xr[c] = v;
    sum += v * v;
  }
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
  #pragma unroll
  for (int i = 0; i < REG_C; ++i) {
    int c = threadIdx.x + i * blockDim.x;
    if (c < C) yr[c] = cached[i] * inv * scale[c];
  }
  for (int c = threadIdx.x + REG_C * blockDim.x; c < C; c += blockDim.x) yr[c] = xr[c] * inv * scale[c];
}
#endif

#if LF_MFOLD_FUSE_F32
// Attention reads only Q from qkv. Each K block owns the corresponding cache slot for both K and V.
__global__ void qkNormRopeStashF32K(float* __restrict__ qkv, float* __restrict__ K, float* __restrict__ V,
                                    const float* __restrict__ qScale, const float* __restrict__ kScale,
                                    const float2* __restrict__ cosSin, int heads, int kvHeads, int D, int slot0,
                                    float eps) {
  int r = blockIdx.x, h = blockIdx.y;
  bool query = h < heads;
  const float* scale = query ? qScale : kScale;
  int stride = (heads + 2 * kvHeads) * D;
  float* p = qkv + (size_t)r * stride + (size_t)h * D;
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
  float rotated = threadIdx.x < half ? s[threadIdx.x] * cs.x - s[threadIdx.x + half] * cs.y
                                     : s[threadIdx.x] * cs.x + s[threadIdx.x - half] * cs.y;
  if (query) {
    p[threadIdx.x] = rotated;
  } else {
    int kh = h - heads;
    size_t dst = (size_t)(slot0 + r) * kvHeads * D + (size_t)kh * D + threadIdx.x;
    K[dst] = rotated;
    V[dst] = qkv[(size_t)r * stride + (size_t)(heads + kvHeads + kh) * D + threadIdx.x];
  }
}
#endif

// -------------------------------------------------------------------------------------------------------- weights
inline const float* Wt(const Config&, const std::string& name) { return F("mfold/" + name); }
inline const float* blockW(int l, const std::string& name) {
  return F("mfold/blocks/" + std::to_string(l) + "/" + name);
}

// ------------------------------------------------------------------------------------------------------- the pass
// A separate pass writes slots [slot0, slot0 + rows) in each layer and returns [rows][vocab] if requested.
// With prefix > 0 the rows are the full prefix followed by independent candidates at the same position.
// They share one layer of K/V and return logits only from the last prefix row onward.
inline void forward(const Config& c, const int* ids, int rows, float* K, float* V, int cacheRows, int slot0,
                    const int* limit, const int* own, int pos0, int posStride, float* logits, int prefix = 0) {
  int C = c.hidden, D = c.headDim, qkvCols = (c.heads + 2 * c.kvHeads) * D;
  float* x = scratch<float>("mfold.x", (size_t)rows * C);
  float* xn = scratch<float>("mfold.xn", (size_t)rows * C);
  float* qkv = scratch<float>("mfold.qkv", (size_t)rows * qkvCols);
  float* ctx = scratch<float>("mfold.ctx", (size_t)rows * c.heads * D);
#if !LF_MFOLD_FFN90
  float* mlp = scratch<float>("mfold.mlp", (size_t)rows * 2 * c.inter);
#endif
  float* gate = scratch<float>("mfold.gate", (size_t)rows * c.inter);
  float* proj = scratch<float>("mfold.proj", (size_t)rows * C);

  embedK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(ids, Wt(c, "embed"), x, rows, C);

  int half = D / 2;
  float* inv = scratch<float>("mfold.inv", half);
  { std::vector<float> h = invFreq(c); CK(cudaMemcpyAsync(inv, h.data(), half * sizeof(float),
                                                          cudaMemcpyHostToDevice, STREAM)); }
  float2* cosSin = scratch<float2>("mfold.cosSin", (size_t)rows * half);
  int first = prefix ? prefix : rows;
  ropeTableK<<<blocks((size_t)first * half), 256, 0, STREAM>>>(inv, cosSin, first, half, pos0, posStride);
  if (prefix)
    ropeTableK<<<blocks((size_t)(rows - prefix) * half), 256, 0, STREAM>>>(
        inv, cosSin + (size_t)prefix * half, rows - prefix, half, prefix, 0);

  // All readers of this layer's K/V finish on the same stream before the next layer overwrites them.
  size_t layerStride = prefix ? 0 : (size_t)cacheRows * c.kvHeads * D;
  float scale = 1.f / sqrtf((float)D);
  // One thread per component and full warps for the shuffle. Keep the original two warps for D <= 64.
  const unsigned qkThreads = D <= 64 ? 64u : 32u * blocks(D, 32);
  for (int l = 0; l < c.layers; ++l) {
#if LF_MFOLD_FUSE_F32 || LF_MFOLD_FFN90
    if (l == 0) rmsNormK<<<rows, 256, 0, STREAM>>>(x, xn, blockW(l, "attnNorm"), rows, C, c.rmsEps);
#else
    rmsNormK<<<rows, 256, 0, STREAM>>>(x, xn, blockW(l, "attnNorm"), rows, C, c.rmsEps);
#endif
#if LF_MFOLD_FFN90
    if (!ffn90::tryGemmTn90(xn, blockW(l, "qkv"), qkv, rows, C, qkvCols))
      gemm(xn, blockW(l, "qkv"), qkv, rows, C, qkvCols);
#else
    gemm(xn, blockW(l, "qkv"), qkv, rows, C, qkvCols);
#endif
    dim3 g(rows, c.heads + c.kvHeads);
#if LF_MFOLD_FFN90
    float* Kl = K + l * layerStride;
    float* Vl = V + l * layerStride;
    if (D == 64) {
      ffn90::qkNormRopeStashWarpD64K<<<rows, 256, 0, STREAM>>>(
          qkv, Kl, Vl, blockW(l, "qNorm"), blockW(l, "kNorm"), cosSin, c.heads, c.kvHeads, slot0, c.rmsEps);
    } else {
      qkNormRopeK<<<g, qkThreads, D * sizeof(float), STREAM>>>(qkv, blockW(l, "qNorm"), blockW(l, "kNorm"), cosSin,
                                                               rows, c.heads, c.kvHeads, D, c.rmsEps);
      stashKvK<<<blocks((size_t)rows * c.kvHeads * D), 256, 0, STREAM>>>(qkv, Kl, Vl, rows, c.heads, c.kvHeads, D,
                                                                         slot0);
    }
#elif LF_MFOLD_FUSE_F32
    float* Kl = K + l * layerStride;
    float* Vl = V + l * layerStride;
    qkNormRopeStashF32K<<<g, qkThreads, D * sizeof(float), STREAM>>>(
        qkv, Kl, Vl, blockW(l, "qNorm"), blockW(l, "kNorm"), cosSin, c.heads, c.kvHeads, D, slot0, c.rmsEps);
#else
    qkNormRopeK<<<g, qkThreads, D * sizeof(float), STREAM>>>(qkv, blockW(l, "qNorm"), blockW(l, "kNorm"), cosSin, rows,
                                                             c.heads, c.kvHeads, D, c.rmsEps);
    float* Kl = K + l * layerStride;
    float* Vl = V + l * layerStride;
    stashKvK<<<blocks((size_t)rows * c.kvHeads * D), 256, 0, STREAM>>>(qkv, Kl, Vl, rows, c.heads, c.kvHeads, D,
                                                                       slot0);
#endif
    if (prefix && l + 1 == c.layers) {
      // All keys are still visible. Only the contact row and the candidates need queries and residuals.
      // Keep absolute cache indices and write ctx, the MLP temporaries and logits densely from row zero.
      int skip = prefix - 1;
      x += (size_t)skip * C;
      qkv += (size_t)skip * qkvCols;
      limit += skip;
      own += skip;
      rows -= skip;
    }
    if (D == 64 && c.heads == 4 * c.kvHeads) {
#if LF_MFOLD_GQA_16R || LF_MFOLD_GQA_8R
      const size_t rowHeads = (size_t)rows * c.kvHeads;
      const bool aligned16 = ((qkvCols | (c.kvHeads * D)) & 3) == 0 &&
                             (((uintptr_t)qkv | (uintptr_t)Kl | (uintptr_t)Vl | (uintptr_t)ctx) & 15) == 0;
#endif
#if LF_MFOLD_GQA_16R
      const size_t minRowHeads16 = LF_MFOLD_GQA_8R ? 6656u : 1024u;
      if (rowHeads >= minRowHeads16 && aligned16 && fitsSmem(ATTN_GQA16_SMEM)) {
        static std::once_flag gqa16SmemOnce;
        std::call_once(gqa16SmemOnce, [] { smemAttr(attnGqa4SixteenRowsK, ATTN_GQA16_SMEM); });
        attnGqa4SixteenRowsK<<<dim3(c.kvHeads, blocks(rows, 16)), 128, ATTN_GQA16_SMEM, STREAM>>>(
            qkv, Kl, Vl, ctx, limit, own, rows, c.heads, qkvCols, c.kvHeads * D, scale);
      } else
#endif
#if LF_MFOLD_GQA_8R
      if (rowHeads >= 512u && aligned16 && fitsSmem(ATTN_GQA8_SMEM)) {
        static std::once_flag gqa8SmemOnce;
        std::call_once(gqa8SmemOnce, [] { smemAttr(attnGqa4EightRowsK, ATTN_GQA8_SMEM); });
        attnGqa4EightRowsK<<<dim3(c.kvHeads, blocks(rows, 8)), 128, ATTN_GQA8_SMEM, STREAM>>>(
            qkv, Kl, Vl, ctx, limit, own, rows, c.heads, qkvCols, c.kvHeads * D, scale);
      } else
#endif
#if LF_MFOLD_GQA_2R
      // Keep the single-row grid for small jobs. Pair only if at least 512 blocks remain.
      if ((size_t)rows * c.kvHeads >= 1024) {
        attnGqa4TwoRowsK<<<dim3(blocks(rows, 2), c.kvHeads), dim3(32, 8), 0, STREAM>>>(
            qkv, Kl, Vl, ctx, limit, own, rows, c.heads, qkvCols, c.kvHeads * D, scale);
      } else
#endif
      {
        attnGqa4K<<<dim3(rows, c.kvHeads), dim3(64, 4), 0, STREAM>>>(qkv, Kl, Vl, ctx, limit, own, c.heads,
                                                                     qkvCols, c.kvHeads * D, scale);
      }
    } else {
      dim3 ga(rows, c.heads);
      constexpr int TILE = 64;
      size_t shared = ((size_t)D + (size_t)TILE * (D + 1) + TILE) * sizeof(float);
      attnK<TILE><<<ga, D, shared, STREAM>>>(qkv, Kl, Vl, ctx, limit, own, c.heads, c.kvHeads, D, qkvCols,
                                             c.kvHeads * D, scale);
    }
#if LF_MFOLD_FFN90
    if (!ffn90::tryGemmTn90(ctx, blockW(l, "attnOut"), proj, rows, c.heads * D, C))
      gemm(ctx, blockW(l, "attnOut"), proj, rows, c.heads * D, C);
#else
    gemm(ctx, blockW(l, "attnOut"), proj, rows, c.heads * D, C);
#endif
#if LF_MFOLD_FFN90
    if (FAST && !GEMM16 && (C & 3) == 0 &&
        (((uintptr_t)x | (uintptr_t)proj | (uintptr_t)xn | (uintptr_t)blockW(l, "ffnNorm")) & 15u) == 0)
      ffn90::addRmsNormVec4K<<<rows, 256, 0, STREAM>>>(x, proj, xn, blockW(l, "ffnNorm"), C, c.rmsEps);
    else
      addRmsNormF32K<<<rows, 256, 0, STREAM>>>(x, proj, xn, blockW(l, "ffnNorm"), C, c.rmsEps);
#elif LF_MFOLD_FUSE_F32
    addRmsNormF32K<<<rows, 256, 0, STREAM>>>(x, proj, xn, blockW(l, "ffnNorm"), C, c.rmsEps);
#else
    addK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(x, proj, (size_t)rows * C);

    rmsNormK<<<rows, 256, 0, STREAM>>>(x, xn, blockW(l, "ffnNorm"), rows, C, c.rmsEps);
#endif
#if LF_MFOLD_FFN90
    if (!ffn90::tryMlpUpSwiglu(xn, blockW(l, "mlpUp"), gate, rows, C, c.inter)) {
      float* mlp = scratch<float>("mfold.mlp", (size_t)rows * 2 * c.inter);
      gemm(xn, blockW(l, "mlpUp"), mlp, rows, C, 2 * c.inter);
      swigluK<float><<<blocks((size_t)rows * c.inter), 256, 0, STREAM>>>(mlp, gate, rows, c.inter);
    }
#else
    gemm(xn, blockW(l, "mlpUp"), mlp, rows, C, 2 * c.inter);
#if LF_MFOLD_FUSE_F32
    // Four outputs per vector thread. The scalar fallback uses a grid-stride loop.
    int cols = (c.inter & 3) == 0 ? c.inter / 4 : c.inter;
    swigluK<float><<<blocks((size_t)rows * cols), 256, 0, STREAM>>>(mlp, gate, rows, c.inter);
#else
    swigluK<float><<<blocks((size_t)rows * c.inter), 256, 0, STREAM>>>(mlp, gate, rows, c.inter);
#endif
#endif
    gemm(gate, blockW(l, "mlpDown"), proj, rows, c.inter, C);
#if LF_MFOLD_FFN90
    if (l + 1 < c.layers || logits) {
      const float* norm = l + 1 < c.layers ? blockW(l + 1, "attnNorm") : Wt(c, "finalNorm");
      if (FAST && !GEMM16 && (C & 3) == 0 &&
          (((uintptr_t)x | (uintptr_t)proj | (uintptr_t)xn | (uintptr_t)norm) & 15u) == 0)
        ffn90::addRmsNormVec4K<<<rows, 256, 0, STREAM>>>(x, proj, xn, norm, C, c.rmsEps);
      else
        addRmsNormF32K<<<rows, 256, 0, STREAM>>>(x, proj, xn, norm, C, c.rmsEps);
    } else {
      addK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(x, proj, (size_t)rows * C);
    }
#elif LF_MFOLD_FUSE_F32
    // The next layer still needs all rows until its K/V cache has been written.
    if (l + 1 < c.layers || logits) {
      const float* norm = l + 1 < c.layers ? blockW(l + 1, "attnNorm") : Wt(c, "finalNorm");
      addRmsNormF32K<<<rows, 256, 0, STREAM>>>(x, proj, xn, norm, C, c.rmsEps);
    } else {
      addK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(x, proj, (size_t)rows * C);
    }
#else
    addK<<<blocks((size_t)rows * C), 256, 0, STREAM>>>(x, proj, (size_t)rows * C);
#endif
  }
  if (logits) {
#if LF_MFOLD_FUSE_F32 || LF_MFOLD_FFN90
    if (c.layers == 0) rmsNormK<<<rows, 256, 0, STREAM>>>(x, xn, Wt(c, "finalNorm"), rows, C, c.rmsEps);
#else
    rmsNormK<<<rows, 256, 0, STREAM>>>(x, xn, Wt(c, "finalNorm"), rows, C, c.rmsEps);
#endif
    gemm(xn, Wt(c, "lmHead"), logits, rows, C, c.vocab);
  }
}

}      // namespace mfold
