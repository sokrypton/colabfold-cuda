// The diffusion head - conditioning, the atom encoder, the 24-block conditioned transformer,
// the atom decoder - and the sampler. Transcribed from cpu/af3/diffusion/diffusion.js
// and diffusion-sampler.js.
#pragma once
#include <cuda/annotated_ptr>
#include "atom.cuh"
#include "sharded.cuh"
#include "upswiglu90.cuh"
#include "denoisegemm90.cuh"
#include "diffi8.cuh"

constexpr float SIGMA_DATA = 16.f;

// features2d = [trunk pair (Cz) | relative one-hot (139)] per pair; one-hot built in place
// (pair rows p0 .. p0 + rows; out holds just those rows)
__global__ void pairFeaturesK(const float* trunkPair, const int* residueIndex, const int* tokenIndex,
                              const int* asymId, const int* entityId, const int* symId, float* out, int n,
                              int Cz, int maxIdx, int maxChain, size_t p0, size_t rows, bool residueGate = false) {
  int rel = (2 * maxIdx + 2) * 2 + 1 + (2 * maxChain + 2), width = Cz + rel;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * width) return;
  int c = (int)(t % width); size_t ij = p0 + t / width; int i = (int)(ij / n), j = (int)(ij % n);
  if (c < Cz) { out[t] = trunkPair[ij * Cz + c]; return; }
  int k = c - Cz, positionBins = 2 * maxIdx + 2;
  auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
  bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
  // (helixfold3, relposSameResidue: the position block gated on an equal residue index in ANY chain - trunk.cuh's)
  int c0 = (residueGate ? residueIndex[i] == residueIndex[j] : sameChain) ? clamp(residueIndex[i] - residueIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1;
  bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
  int c1 = positionBins + (sameResidue ? clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1);
  int c2 = positionBins * 2;
  int c3 = positionBins * 2 + 1 + (sameEntity ? clamp(symId[i] - symId[j] + maxChain, 2 * maxChain) : 2 * maxChain + 1);
  out[t] = (k == c0 || k == c1 || k == c3 || (k == c2 && sameEntity)) ? 1.f : 0.f;
}
__global__ void concatK(const float* a, int wa, const float* b, int wb, float* out, int rows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int w = wa + wb;
  if (t >= (size_t)rows * w) return;
  int r = (int)(t / w), c = (int)(t % w);
  out[t] = c < wa ? a[(size_t)r * wa + c] : b[(size_t)r * wb + (c - wa)];
}
// out[r] = [a[r] | b[r]] with zero columns at p0 and p1 (-1: none) of the padded row
// [a | b] with a column inserted at p0 and at p1 (-1: none): zero, or with `tail` (2) b's last two columns, which then
// take no place of their own
__global__ void concatPadK(const float* a, int wa, const float* b, int wb, float* out, int rows, int p0, int p1, int tail = 0) {
  int w = wa + wb + (p0 >= 0) + (p1 >= 0) - tail;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)rows * w) return;
  int r = (int)(t / w), c = (int)(t % w);
  if (c == p0 || c == p1) { out[t] = tail ? b[(size_t)r * wb + wb - tail + (c == p1)] : 0.f; return; }
  int src = c - (p0 >= 0 && c > p0) - (p1 >= 0 && c > p1);
  out[t] = src < wa ? a[(size_t)r * wa + src] : b[(size_t)r * wb + (src - wa)];
}
__global__ void addVectorK(float* x, const float* v, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (t < rows * C) x[t] += v[t % C];
}

// The plain gated transition used by the conditioning: LN (scale, offset), SwiGLU, project.
// (in row chunks: at 2088 tokens the pair's wide intermediate alone was 8.9 GB)
inline void plainTransition(float* x, size_t rows, int C, int factor, const std::string& P) {
  int I = C * factor;
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / (2 * I)));
  float* xn = scratch<float>("pt.xn", per * C);
  float* wide = scratch<float>("pt.wide", per * 2 * I);
  float* gated = scratch<float>("pt.gated", per * I);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0);
    layerNormSlow(x + r0 * C, xn, r, C, W(P + ".ffwLayerNormScale"), Wopt(P + ".ffwLayerNormOffset"));
    linear<float, float>(xn, wide, r, C, 2 * I, P + ".ffwTransition1");
    swiglu<float>(wide, gated, r, I);
    linear<float, float>(gated, x + r0 * C, r, I, C, P + ".ffwTransition2", false, 1.f);
  }
}

inline LF_TLS bool DIFF_HALF = false;     // the denoiser's transformer in f16 (set by --fast)
struct Conditioning { float *single, *pair; };
// Everything in the conditioning but the noise term is the same at every step; the pair is
// computed once and the single's noise-free part kept, so a step adds one projection.
struct DiffusionCache { bool ready = false; float *pair, *singleBase; };
inline LF_TLS DiffusionCache DCACHE;

// The step's noise level lives in device memory, so a captured step reads the current one.
inline LF_TLS float* noiseParams = nullptr;
__global__ void fourierK(const float* params, const float* w, const float* b, float* out, int nc) {
  int k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= nc) return;
  float tr = 0.25f * logf(params[0] / 16.f);
  out[k] = cosf(6.283185307179586f * (tr * w[k] + b[k]));
}
__global__ void fourierBatchK(const float* levels, const float* w, const float* b, float* out, int nc, int S) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (t >= (size_t)S * nc) return;
  int k = (int)(t % nc), s = (int)(t / nc);
  float tr = 0.25f * logf(levels[s] / 16.f);
  out[t] = cosf(6.283185307179586f * (tr * w[k] + b[k]));
}
// out[s][i][c] = base[i][c] + v[s][c]
__global__ void baseplusK(const float* __restrict__ base, const float* __restrict__ v, float* __restrict__ out, int S, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)base | (uintptr_t)v | (uintptr_t)out) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)S * n * c4;
    if (t >= n4) return;
    size_t si = t / (size_t)c4;
    int col4 = (int)(t - si * (size_t)c4);
    int s = (int)(si / (size_t)n), i = (int)(si - (size_t)s * n);
    float4 bv = __ldg(reinterpret_cast<const float4*>(base) + (size_t)i * c4 + col4);
    float4 vv = __ldg(reinterpret_cast<const float4*>(v) + (size_t)s * c4 + col4);
    reinterpret_cast<float4*>(out)[t] = make_float4(bv.x + vv.x, bv.y + vv.y, bv.z + vv.z, bv.w + vv.w);
    return;
  }
  if (t >= (size_t)S * n * C) return;
  int c = (int)(t % C); size_t si = t / C; int s = (int)(si / n), i = (int)(si % n);
  out[t] = base[(size_t)i * C + c] + v[(size_t)s * C + c];
}
inline void setNoise(float noiseLevel) {
  static LF_TLS float* pinned = nullptr;
  if (!noiseParams) { noiseParams = dalloc(4); CK(cudaMallocHost(&pinned, 16)); }
  pinned[0] = noiseLevel;
  CK(cudaMemcpyAsync(noiseParams, pinned, 4, cudaMemcpyHostToDevice, STREAM));
}
// Set by a streamed preparation (prepareDiffusion, a card short of room): the conditioning pair is not
// kept - each chunk of its rows, once transitioned, is handed here and dropped.
inline std::function<void(const float*, size_t, size_t)> PAIR_CHUNK_SINK;
// chai-1's diffusion pair input beside the trunk pair, rows [p0, p0 + r): its STRUCTURE token-pair features
// (chai-lab chai1.py, token_pair_structure_input_feats), the 163 generator columns through the structure half of
// its projection - docking (class 5: none), relative chain (the dense sym-id rank, 2 +- 2, or 5 across entities),
// relative entity (the dense entity rank, 1 +- 1), the residue and token separations (as the trunk's), the two
// restraints at their masked column - plus a bond term from the declared-bond matrix (declaredBondMatrix)
__global__ void chaiStructurePairK(const float* __restrict__ trunkPair, int Czt, const int* __restrict__ residueIndex,
                                   const int* __restrict__ cyclicPeriod,
                                   const int* __restrict__ tokenIndex, const int* __restrict__ asymId,
                                   const int* __restrict__ entityRank, const int* __restrict__ symRank,
                                   const float* __restrict__ Wp, const float* __restrict__ bias,
                                   const float* __restrict__ bonds, const float* __restrict__ Wb,
                                   float* __restrict__ out, int n, int Cz, size_t p0, size_t r) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int width = Czt + Cz;
  auto clip = [](int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); };
  if ((Czt & 3) == 0 && (Cz & 3) == 0) {
    size_t width4 = (size_t)(width >> 2);
    if (t >= r * width4) return;
    int c = (int)(t % width4) << 2; size_t row = t / width4; size_t ij = p0 + row;
    if (c < Czt) {
      *(float4*)(out + (t << 2)) = __ldg(reinterpret_cast<const float4*>(trunkPair + ij * Czt + c));
      return;
    }
    c -= Czt;
    int i = (int)(ij / n), j = (int)(ij % n);
    int ai = __ldg(asymId + i), aj = __ldg(asymId + j);
    int ri = __ldg(residueIndex + i), rj = __ldg(residueIndex + j);
    bool sameChain = ai == aj;
    int rss = lf::chaiSequenceSeparationClass(ri, rj, sameChain,
      cyclicPeriod ? __ldg(cyclicPeriod + i) : 0, cyclicPeriod ? __ldg(cyclicPeriod + j) : 0);
    int rts = sameChain && ri == rj ? clip(__ldg(tokenIndex + i) - __ldg(tokenIndex + j) + 32, 0, 65) : 66;
    int relEntity = __ldg(entityRank + i) - __ldg(entityRank + j);
    int rchain = relEntity != 0 ? 5 : clip(__ldg(symRank + i) - __ldg(symRank + j) + 2, 0, 4);
    int rent = clip(relEntity + 1, 0, 2);
    float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
    float4 w5 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)5 * Cz + c));
    float4 w155 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)155 * Cz + c));
    float4 w162 = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)162 * Cz + c));
    float4 wc = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(6 + rchain) * Cz + c));
    float4 we = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(12 + rent) * Cz + c));
    float4 wrs = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(15 + rss) * Cz + c));
    float4 wrt = __ldg(reinterpret_cast<const float4*>(Wp + (size_t)(82 + rts) * Cz + c));
    float4 v = make_float4(b4.x + w5.x + w155.x + w162.x + wc.x + we.x + wrs.x + wrt.x,
                           b4.y + w5.y + w155.y + w162.y + wc.y + we.y + wrs.y + wrt.y,
                           b4.z + w5.z + w155.z + w162.z + wc.z + we.z + wrs.z + wrt.z,
                           b4.w + w5.w + w155.w + w162.w + wc.w + we.w + wrs.w + wrt.w);
    if (bonds) {
      float bnd = __ldg(bonds + ij);
      float4 wb4 = __ldg(reinterpret_cast<const float4*>(Wb + c));
      v.x += bnd * wb4.x; v.y += bnd * wb4.y; v.z += bnd * wb4.z; v.w += bnd * wb4.w;
    }
    *(float4*)(out + (t << 2)) = v;
    return;
  }
  if (t >= r * width) return;
  int c = (int)(t % width); size_t row = t / width; size_t ij = p0 + row;
  if (c < Czt) { out[t] = trunkPair[ij * Czt + c]; return; }
  c -= Czt;
  int i = (int)(ij / n), j = (int)(ij % n);
  bool sameChain = asymId[i] == asymId[j];
  int rss = lf::chaiSequenceSeparationClass(residueIndex[i], residueIndex[j], sameChain,
    cyclicPeriod ? cyclicPeriod[i] : 0, cyclicPeriod ? cyclicPeriod[j] : 0);
  int rts = sameChain && residueIndex[i] == residueIndex[j] ? clip(tokenIndex[i] - tokenIndex[j] + 32, 0, 65) : 66;
  int relEntity = entityRank[i] - entityRank[j];
  int rchain = relEntity != 0 ? 5 : clip(symRank[i] - symRank[j] + 2, 0, 4);
  int rent = clip(relEntity + 1, 0, 2);
  float v = bias[c] + Wp[(size_t)5 * Cz + c] + Wp[(size_t)155 * Cz + c] + Wp[(size_t)162 * Cz + c]
          + Wp[(size_t)(6 + rchain) * Cz + c] + Wp[(size_t)(12 + rent) * Cz + c] + Wp[(size_t)(15 + rss) * Cz + c]
          + Wp[(size_t)(82 + rts) * Cz + c];
  if (bonds) v += bonds[ij] * Wb[c];
  out[t] = v;
}
// a dense rank of a per-token id (torch.unique(..., return_inverse=True)), uploaded once per input
inline const int* denseRank(const std::string& key) {
  static LF_TLS std::map<std::string, std::pair<int, int*>> cache;
  const int* host = M.i(key); size_t n = M.len(key); const int seg = M.at(key).seg;
  auto it = cache.find(key);
  if (it != cache.end() && it->second.first == seg) return it->second.second;
  std::vector<int> sorted(host, host + n); std::sort(sorted.begin(), sorted.end());
  sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
  std::vector<int> rank(n);
  for (size_t k = 0; k < n; ++k) rank[k] = (int)(std::lower_bound(sorted.begin(), sorted.end(), host[k]) - sorted.begin());
  int* d = (int*)upload((const float*)rank.data(), n);
  if (it != cache.end()) CK(cudaFree(it->second.second));
  cache[key] = { seg, d };
  return d;
}
// chai-1 closes both conditioning tracks with an affine LayerNorm (af3-any-model diffusion_head.py), and has no
// LayerNorm before the single conditioning's projection into the token transformer (it would undo that one)
inline void pairFinalNorm(float* x, size_t rows) {
  const std::string P = "diffusion.conditioning";
  int Cz = (int)M.meta(P + ".pairChannels");
  layerNormSlow(x, x, rows, Cz, W(P + ".pairCondFinalNormScale"), W(P + ".pairCondFinalNormOffset"));
}
inline void singleFinalNorm(float* x, size_t rows) {
  const std::string P = "diffusion.conditioning";
  if (!hasW(P + ".singleCondFinalNormScale")) return;
  int Cs = (int)M.meta(P + ".seqChannels");
  layerNormSlow(x, x, rows, Cs, W(P + ".singleCondFinalNormScale"), W(P + ".singleCondFinalNormOffset"));
}
inline void singleCondEmbeddingNorm(const float* in, float* out, size_t rows, int Cs) {
  if (!hasW("diffusion.singleCondEmbeddingNormScale")) {     // chai
    CK(cudaMemcpyAsync(out, in, rows * Cs * 4, cudaMemcpyDeviceToDevice, STREAM)); return;
  }
  layerNormSlow(in, out, rows, Cs, W("diffusion.singleCondEmbeddingNormScale"), Wopt("diffusion.singleCondEmbeddingNormOffset"));
}
// Bit-exact fusion of pairRowsF32K(bf16->f32) + pairFeaturesK(rel=139) + layerNormSlowK<0>(width=267):
// reads bf16 trunkPair directly (1 warp/pair) and writes normalized f2n[rows, 267], eliminating trunkRows + f2 round-trips.
__global__ void __launch_bounds__(256, 6)
pairCondLnFusedK(const P16* __restrict__ trunkPair16,
                 const int* __restrict__ residueIndex, const int* __restrict__ tokenIndex,
                 const int* __restrict__ asymId, const int* __restrict__ entityId, const int* __restrict__ symId,
                 const float* __restrict__ scale, const float* __restrict__ offset,
                 float* __restrict__ out, int n, int width, size_t p0, size_t rows) {
  constexpr int Cz = 128, maxIdx = 32, maxChain = 2, posBins = 66;
  const int lane = threadIdx.x & 31;
  const size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const size_t ij = p0 + row;
  int c0 = 0, c1 = 0, c2 = 0, c3 = 0, se0 = 0;
  if (lane == 0) {
    int i = (int)(ij / n), j = (int)(ij - (size_t)i * n);
    auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
    bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
    se0 = sameEntity ? 1 : 0;
    c0 = sameChain ? clamp(residueIndex[i] - residueIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1;
    bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
    c1 = posBins + (sameResidue ? clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx) : 2 * maxIdx + 1);
    c2 = posBins * 2;
    c3 = posBins * 2 + 1 + (sameEntity ? clamp(symId[i] - symId[j] + maxChain, 2 * maxChain) : 2 * maxChain + 1);
  }
  c0 = __shfl_sync(~0u, c0, 0); c1 = __shfl_sync(~0u, c1, 0);
  c2 = __shfl_sync(~0u, c2, 0); c3 = __shfl_sync(~0u, c3, 0);
  int se = __shfl_sync(~0u, se0, 0);
  const P16* src = trunkPair16 + ij * Cz;
  float xv[4], s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) { xv[k] = p1f(__ldg(src + lane + k * 32)); s += xv[k]; }
#pragma unroll
  for (int c = 128 + lane; c < width; c += 32) {
    int kk = c - 128;
    if (kk == c0 || kk == c1 || kk == c3 || (kk == c2 && se)) s += 1.f;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s / width;
  float v = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) { float d = xv[k] - mean; v += d * d; }
#pragma unroll
  for (int c = 128 + lane; c < width; c += 32) {
    int kk = c - 128;
    float x = (kk == c0 || kk == c1 || kk == c3 || (kk == c2 && se)) ? 1.f : 0.f;
    float d = x - mean; v += d * d;
  }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const float inv = rsqrtf(v / width + 1e-5f);
  float* y = out + row * width;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int c = lane + k * 32;
    y[c] = (xv[k] - mean) * inv * (scale ? __ldg(scale + c) : 1.f) + (offset ? __ldg(offset + c) : 0.f);
  }
#pragma unroll
  for (int c = 128 + lane; c < width; c += 32) {
    int kk = c - 128;
    float x = (kk == c0 || kk == c1 || kk == c3 || (kk == c2 && se)) ? 1.f : 0.f;
    y[c] = (x - mean) * inv * (scale ? __ldg(scale + c) : 1.f) + (offset ? __ldg(offset + c) : 0.f);
  }
}
inline LF_TLS bool PAIR_MEGA_SKIP = false;
inline Conditioning diffusionConditioning(const float* trunkSingle, const float* trunkPair,
                                          const float* targetFeat, float noiseLevel, int n) {
  const std::string P = "diffusion.conditioning";
  int Cz = (int)M.meta(P + ".pairChannels"), Cs = (int)M.meta(P + ".seqChannels");
  int Czt = (int)M.meta(P + ".trunkPairChannels"), Cst = (int)M.meta(P + ".trunkSingleChannels");
  int F = (int)M.meta(P + ".targetFeatWidth"), rel = (int)M.meta(P + ".relativeWidth");
  size_t pairs = (size_t)n * n;
  if (!DCACHE.ready) {
    if (PAIR_MEGA_SKIP) {
      DCACHE.pair = nullptr;
    } else {
    // [trunk pair | relative one-hot] under AF3; the relative encoding projected to the pair width
    // first under some (relpeProjection); and the trunk pair LayerNormed and projected too, both
    // halves Cz wide (zTrunkProjection - OpenDDE, protenix2): three ways into one LayerNorm
    bool split = hasW(P + ".zTrunkProjection"), relpe = !split && hasW(P + ".relpeProjection");
    const bool chai = M.flag("trunk.dialect.chaiDiffusionConditioning");
    int width = chai ? Czt + Cz : split ? 2 * Cz : relpe ? Czt + Cz : Czt + rel;
    // the pair features, normalised and projected in row chunks (whole, they were 9.3 GB at 2088)
    size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / std::max(width, rel + Czt)));
    float* f2n = scratch<float>("dc.f2n", per * width);
    const bool streamed = (bool)PAIR_CHUNK_SINK;
    DCACHE.pair = streamed ? nullptr : scratch<float>("dc.pair", pairs * Cz);
    float* chunk = streamed ? scratch<float>("dc.pairChunk", per * Cz) : nullptr;
    // a trunk pair parked in host memory (af3.cu, a card short of room) is read a chunk of rows at a time:
    // each chunk copied up, and `trunkPair` a base the chunk's own row offsets land inside
    const bool fromHost = streamed && !trunkPair;
    if (fromHost && !PARK_HOST) { fprintf(stderr, "the conditioning has no trunk pair\n"); lfExit(1); }
    // ...and a bf16 one (DIFF_PAIR16: the trunk's, or OpenDDE's structural pair), parked or on the device, is widened a
    // chunk of rows at a time
    if (DIFF_PAIR16 && !streamed) { fprintf(stderr, "the conditioning reads a bf16 trunk pair only streamed\n"); lfExit(1); }
    const bool rows16 = streamed && DIFF_PAIR16;
    const P16* dev16 = rows16 && trunkPair ? reinterpret_cast<const P16*>(trunkPair) : nullptr;
    static const bool pairCondFused = true;
    const bool fusedCond = pairCondFused && !M.flag("trunk.dialect.relposSameResidue") && rows16 && dev16 && !chai && !split && !relpe && Czt == 128 && rel == 139 && width == 267;
    float* f2 = fusedCond ? nullptr : scratch<float>("dc.f2", per * width);
    float* trunkRows = (!fusedCond && (fromHost || rows16)) ? scratch<float>("dc.trunkRows", per * Czt) : nullptr;
    P16* stage16 = rows16 && fromHost ? scratch<P16>("dc.trunkRows16", per * Czt) : nullptr;
    // (several GPUs on a sharded pair: this rank's rows only, sh::DLO..; streamed, off the bf16 slab's base)
    const size_t pBeg = sh::DLO >= 0 ? (size_t)sh::DLO * n : 0, pEnd = sh::DLO >= 0 ? pBeg + (size_t)sh::DROWS * n : pairs;
    if (sh::DLO >= 0 && !rows16) { fprintf(stderr, "a sharded pair's conditioning is streamed off its bf16 rows\n"); lfExit(1); }
    const size_t hostBase = sh::DLO >= 0 ? pBeg : 0;   // (a sharded rank parks its own rows alone, from its first)
    for (size_t p0 = pBeg; p0 < pEnd; p0 += per) {
      size_t r = std::min(per, pEnd - p0);
      if (fusedCond) {
        pairCondLnFusedK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
          dev16, Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"),
          Idev("batch.features.asymId"), Idev("batch.features.entityId"), Idev("batch.features.symId"),
          W(P + ".pairCondInitialNormScale"), Wopt(P + ".pairCondInitialNormOffset"),
          f2n, n, width, p0, r);
      } else {
        if (rows16) {
          const P16* src = dev16 ? dev16 + p0 * Czt : stage16;
          if (!dev16) CK(cudaMemcpyAsync(stage16, reinterpret_cast<const __nv_bfloat16*>(PARK_HOST) + (p0 - hostBase) * Czt, r * Czt * 2,
                                         cudaMemcpyHostToDevice, STREAM));
          pairRowsF32K<<<blocks(r * Czt), 256, 0, STREAM>>>(src, trunkRows, r * Czt);
          trunkPair = trunkRows - p0 * Czt;
        } else if (fromHost) {
          CK(cudaMemcpyAsync(trunkRows, PARK_HOST + (p0 - hostBase) * Czt, r * Czt * 4, cudaMemcpyHostToDevice, STREAM));
          trunkPair = trunkRows - p0 * Czt;
        }
        auto features = [&](float* outRows, int trunkWidth) {
          pairFeaturesK<<<blocks(r * (trunkWidth + rel)), 256, 0, STREAM>>>(trunkPair, Idev("batch.features.residueIndex"),
            Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"), Idev("batch.features.entityId"),
            Idev("batch.features.symId"), outRows, n, trunkWidth, 32, 2, p0, r, M.flag("trunk.dialect.relposSameResidue"));
        };
        if (chai) {
          chaiStructurePairK<<<blocks(((Czt & 3) == 0 && (Cz & 3) == 0) ? (r * (width >> 2)) : (r * width)), 256, 0, STREAM>>>(trunkPair, Czt, Idev("batch.features.residueIndex"),
            M.has("batch.features.cyclicPeriod") ? Idev("batch.features.cyclicPeriod") : nullptr,
            Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"), denseRank("batch.features.entityId"),
            denseRank("batch.features.symId"), W(P + ".structurePairWeights"), W(P + ".structurePairBias"),
            M.has("batch.declaredBondMatrix") ? Fdev("batch.declaredBondMatrix") : nullptr, W(P + ".structureBondWeights"), f2, n, Cz, p0, r);
          // ...and a job's pocket and contact constraints, through the structure half's restraint rows 149..162
          ConstraintTable ct = chai1ConstraintTable("chai.structure", P + ".structurePairWeights", 149, Cz);
          if (ct.table != nullptr)
            addConstraintRowsK<<<blocks(r * Cz), 256, 0, STREAM>>>(f2, ct.index, ct.table, p0, r, width, Czt, Cz);
        } else if (!split && !relpe) features(f2, Czt);
        else {
          float* relRows = scratch<float>("dc.rel", per * rel);
          features(relRows, 0);                              // the one-hot alone
          float* relProj = scratch<float>("dc.relProj", per * Cz);
          linear<float, float>(relRows, relProj, r, rel, Cz, P + ".relpeProjection");
          const float* first = trunkPair + p0 * Czt; int firstWidth = Czt;
          if (split) {
            float* tln = scratch<float>("dc.tln", per * Czt);
            layerNormSlow(trunkPair + p0 * Czt, tln, r, Czt, W(P + ".zTrunkNormScale"), Wopt(P + ".zTrunkNormOffset"));
            float* tproj = scratch<float>("dc.tproj", per * Cz);
            linear<float, float>(tln, tproj, r, Czt, Cz, P + ".zTrunkProjection");
            first = tproj; firstWidth = Cz;
          }
          concatK<<<blocks(r * width), 256, 0, STREAM>>>(first, firstWidth, relProj, Cz, f2, (int)r);
        }
        layerNormSlow(f2, f2n, r, width, W(P + ".pairCondInitialNormScale"), Wopt(P + ".pairCondInitialNormOffset"));
      }
      linear<float, float>(f2n, streamed ? chunk : DCACHE.pair + p0 * Cz, r, width, Cz, P + ".pairCondInitialProjection");
      if (!streamed) continue;
      // (the transitions are row-wise, so a chunk's rows are final once they have run)
      for (int k = 0; k < 2; ++k) plainTransition(chunk, r, Cz, 2, P + ".pairTransitions." + std::to_string(k));
      if (chai) pairFinalNorm(chunk, r);
      PAIR_CHUNK_SINK(chunk, p0, r);
    }
    if (!streamed) {
      for (int k = 0; k < 2; ++k) plainTransition(DCACHE.pair, pairs, Cz, 2, P + ".pairTransitions." + std::to_string(k));
      if (chai) pairFinalNorm(DCACHE.pair, pairs);
    }
    } // !PAIR_MEGA_SKIP
    // [trunk single | target_feat]; the openfold3 lineage pads two always-zero columns (unknown DNA,
    // after the restype and the profile blocks) - free before a linear, not before this LayerNorm. Under
    // targetDnClass target_feat carries those two itself, at its end (columns 447, 448), and they fill the pads
    bool pad = M.flag("trunk.dialect.padSingleCondUnknownDna"), dn = M.flag("trunk.dialect.targetDnClass");
    if (dn && (!pad || F != 449)) { fprintf(stderr, "single conditioning: a DNA-unknown target_feat is 449 wide into two padded columns, not %d%s\n", F, pad ? "" : " unpadded"); lfExit(1); }
    int sw = Cst + F + (pad && !dn ? 2 : 0);
    if (lenW(P + ".singleCondInitialNormScale") != (size_t)sw) {
      fprintf(stderr, "single conditioning: the LayerNorm is %zu wide, the features %d\n", lenW(P + ".singleCondInitialNormScale"), sw); lfExit(1);
    }
    float* f1 = scratch<float>("dc.f1", (size_t)n * sw);
    concatPadK<<<blocks((size_t)n * sw), 256, 0, STREAM>>>(trunkSingle, Cst, targetFeat, F, f1, n,
                                                          pad ? Cst + 31 : -1, pad ? Cst + 63 : -1, dn ? 2 : 0);
    float* f1n = scratch<float>("dc.f1n", (size_t)n * sw);
    layerNormSlow(f1, f1n, n, sw, W(P + ".singleCondInitialNormScale"), Wopt(P + ".singleCondInitialNormOffset"));
    DCACHE.singleBase = scratch<float>("dc.singleBase", (size_t)n * Cs);
    linear<float, float>(f1n, DCACHE.singleBase, n, sw, Cs, P + ".singleCondInitialProjection");
    if (hasW(P + ".singleCondInitialProjectionBias"))
      addVectorK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(DCACHE.singleBase, W(P + ".singleCondInitialProjectionBias"), n, Cs);
    DCACHE.ready = true;
  }
  // the Fourier noise embedding, on the device off the step's noise level (a graph replays it)
  size_t nc = lenW(P + ".fourierWeight");
  float* e = scratch<float>("dc.emb", nc);
  fourierK<<<blocks(nc), 256, 0, STREAM>>>(noiseParams, W(P + ".fourierWeight"), W(P + ".fourierBias"), e, (int)nc);
  float* en = scratch<float>("dc.embn", nc);
  layerNormSlow(e, en, 1, (int)nc, W(P + ".noiseEmbeddingInitialNormScale"), Wopt(P + ".noiseEmbeddingInitialNormOffset"));
  float* proj = scratch<float>("dc.noiseproj", Cs);
  linear<float, float>(en, proj, 1, (int)nc, Cs, P + ".noiseEmbeddingInitialProjection");
  float* single = scratch<float>("dc.single", (size_t)n * Cs);
  baseplusK<<<blocks((size_t)n * Cs), 256, 0, STREAM>>>(DCACHE.singleBase, proj, single, 1, n, Cs);
  for (int k = 0; k < 2; ++k) plainTransition(single, n, Cs, 2, P + ".singleTransitions." + std::to_string(k));
  singleFinalNorm(single, n);
  return { single, DCACHE.pair };
}

// ---------------------------------------------------------------- the transformer

// LN without affine, two-pass variance, to T
template <class TO>
__global__ void __launch_bounds__(256, 8)
layerNormPlainK(const float* __restrict__ in, TO* __restrict__ out, size_t rows, int C) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  float s = 0;
  for (int c = lane; c < C; c += 32) s += x[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = x[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) out[row * C + c] = fromF<TO>((x[c] - mean) * inv);
}
// [LN0(x) | 1] and [x | 1], rows of C+1: the inputs of the two conditioning GEMMs
// cuBLAS's kernel choice moves with the ROW count, not just the shape: 68 rows computed as 80 run the
// N = 768 projections 6.7 -> 5.1 us, 261 as 272 the N = 3072 ones 14.6 -> 12.1, and a multiple of 16
// was neutral at every other size measured (150, 522, 1044) - so the transformer's GEMMs run on the
// row count rounded up to 16 (a fixed rule, not a timed one: the kernel picked must not depend on a
// run's timing, or neither would the output). The padding rows compute values nobody reads.
inline size_t padRows16(size_t M) { return (M + 15) / 16 * 16; }
// a scratch buffer's padding rows zeroed when first seen (finite values in, finite out). Seen means seen
// since its address was last handed out: scratchFree forgets one address, and any give-back of scratch -
// every phase of every fold ends in one - forgets them all, since a buffer not freed through scratchFree
// (a shared slot, a stage's own) may come back at a remembered address holding another stage's data.
inline void zeroOnce(void* p, size_t bytes) {
  static LF_TLS uint64_t gen = 0;
  if (gen != SCRATCH_RELEASES) { ZEROED.clear(); gen = SCRATCH_RELEASES; }
  auto it = ZEROED.find(p);
  if (it != ZEROED.end() && it->second >= bytes) return;
  CK(cudaMemsetAsync(p, 0, bytes, STREAM)); ZEROED[p] = bytes;
}
template <class TO>
__global__ void __launch_bounds__(256, 6)
layerNormPlainOnesK(const float* __restrict__ in, TO* __restrict__ outNorm, TO* __restrict__ outRaw, size_t rows, int C, int Ca) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  size_t base = row * Ca;
  if (C == 384) {
    float xv[12], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < 12; ++k) { xv[k] = x[lane + k * 32]; s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / 384;
#pragma unroll
    for (int k = 0; k < 12; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / 384 + 1e-5f);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      int c = lane + k * 32;
      outNorm[base + c] = fromF<TO>((xv[k] - mean) * inv);
      outRaw[base + c] = fromF<TO>(xv[k]);
    }
    for (int c = 384 + lane; c < Ca; c += 32) {
      float one = c == 384 ? 1.f : 0.f;
      outNorm[base + c] = fromF<TO>(one); outRaw[base + c] = fromF<TO>(one);
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += x[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = x[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) { outNorm[base + c] = fromF<TO>((x[c] - mean) * inv); outRaw[base + c] = fromF<TO>(x[c]); }
  for (int c = C + lane; c < Ca; c += 32) {
    float one = c == C ? 1.f : 0.f;
    outNorm[base + c] = fromF<TO>(one); outRaw[base + c] = fromF<TO>(one);
  }
}
template <class T>
__global__ void addQBiasTK(T* qkvg, const float* b, int n, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t k = (t / Wd) * 4 * Wd + (t % Wd);
  qkvg[k] = fromF<T>(toF(qkvg[k]) + b[t % Wd]);
}
// helixfold3's rotary embedding (colabfold-jax SEQ_INDEX_ROPE): q (its bias added first) and k of row r rotated by
// position pos(r) - theta_i = 10000^(-2i/D) and angle pos * theta_i in float32, channel i paired with i + D/2 (the
// converter permuted HelixFold3's interleaved pairs into halves). pos(r) = r % n for the token transformer (each
// sample's token index); the atom transformer's (slots) come from posOf. The cosine in double: --use_fast_math's
// cosf is an approximation that drifts at the angles a long chain reaches
// (ropeTheta: atom.cuh)
template <class T>
__global__ void ropeQkK(T* qkvg, const float* qBias, size_t rows, int n, int Wd, int D, int ld) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int half = D / 2;
  if (t >= rows * (size_t)(Wd / 2)) return;
  size_t r = t / (Wd / 2); int hi = (int)(t % (Wd / 2)), h = hi / half, i = hi % half;
  float angle = (float)(int)(r % n) * ropeTheta(i, D);
  float c = (float)cos((double)angle), s = (float)sin((double)angle);
  int a = h * D + i, b = a + half;
  T* q = qkvg + r * ld; T* k = q + Wd;
  float qa = toF(q[a]) + (qBias ? qBias[a] : 0.f), qb = toF(q[b]) + (qBias ? qBias[b] : 0.f);
  float ka = toF(k[a]), kb = toF(k[b]);
  q[a] = fromF<T>(qa * c - qb * s); q[b] = fromF<T>(qb * c + qa * s);
  k[a] = fromF<T>(ka * c - kb * s); k[b] = fromF<T>(kb * c + ka * s);
}
template <class T>
__global__ void tokenSoftmaxTK(const float* logits, const float* pairLogits, const float* mask, T* P, int n, float scale) {
  size_t rowId = blockIdx.x;
  const float* L = logits + rowId * n; const float* B = pairLogits + rowId * n;
  __shared__ float red[32];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j]);
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = mx;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads(); mx = red[0]; __syncthreads();
  float s = 0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) s += expf(L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j] - mx);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) { float v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (threadIdx.x == 0) red[0] = v; }
  __syncthreads();
  float inv = 1.f / red[0];
  for (int j = threadIdx.x; j < n; j += blockDim.x)
    P[rowId * n + j] = fromF<T>(expf(L[j] * scale + 1e9f * (mask[j] - 1.f) + B[j] - mx) * inv);
}
template <class T>
__global__ void gateTK(T* o, const T* qkvg, int n, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t i = t / Wd; int c = (int)(t % Wd);
  o[t] = fromF<T>(toF(o[t]) * sigm(toF(qkvg[i * 4 * Wd + 3 * Wd + c])));
}
// One row a block: act += y * sigmoid(gate) (if y), then out = sigmoid(scale) * LN(act) + shift,
// scale/shift/gate read at their row strides. Fuses a residual add with the next adaptive LN.
template <class TO, bool RAW = false>
__global__ void gatedAddAdaLnK(float* act, const float* y, const float* gate, int ldg, const float* scale,
                               const float* shift, int lds, TO* out, int C, int period, bool noRes = false,
                               const float* scale2 = nullptr, const float* shift2 = nullptr, TO* out2 = nullptr,
                               const float* y2 = nullptr, const float* gate2 = nullptr) {
  extern __shared__ float row[];
  __shared__ float red[32];
  size_t r = blockIdx.x, pr = r % period;
  float* a = act + r * C;
  float s = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float v = a[c];
    if (y) {
      float u = v + y[r * C + c] * sigm(gate[pr * ldg + c]);
      if (y2) u += y2[r * C + c] * sigm(gate2[pr * ldg + c]);
      a[c] = u;
      if (!noRes) v = u;
    }
    row[c] = v; s += v;
  }
  auto blockSum = [&](float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = v;
    __syncthreads();
    float t = 0;
    for (int w = 0; w < (int)(blockDim.x / 32); ++w) t += red[w];
    return t;
  };
  float mean = blockSum(s) / C, v = 0;
  for (int c = threadIdx.x; c < C; c += blockDim.x) { float d = row[c] - mean; v += d * d; }
  float inv = rsqrtf(blockSum(v) / C + ADA_EPS);
  if (!out) return;
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float n = (row[c] - mean) * inv;
    out[r * C + c] = fromF<TO>(ADA(scale[pr * lds + c]) * n + shift[pr * lds + c]);
    if (out2) out2[r * C + c] = fromF<TO>(ADA(scale2[pr * lds + c]) * n + shift2[pr * lds + c]);
  }
}
// A block a row, one float4 a thread (C/4 threads), the row held in registers. TI: y, gate,
// scale and shift (f16 on the fast path - half the bytes of a kernel that is all bytes).
// (E8: the 768-wide f16 form's e4m3 `out` - a template parameter, not a runtime test)
// (E8B: the SECOND output e4m3 at `e8` instead - the transition's operand where a block's transition reads the block's input)
// EVERY STEP'S TRANSFORMER CONDITIONING PRECOMPUTED (opus-55-opt-h100): the token transformer's two conditioning products (every
// block's adaptive-LN scale/shift and gates, 384 -> 73,728 and 36,864 columns) read only the step's noise level, never the
// coordinates - so they are made for all the schedule's levels in one batch before sampling (precomputeNow), the same products
// in the same precision, and a step's kernels read their slice at these element offsets, which the step's pre-copy writes
// ([0]: into gNorm - scale / shift; [1]: into gRaw - gates). Zero unless that path runs. AF3_PRE_G=0: the per-step GEMMs.
__device__ __align__(16) unsigned long long LF_DT_OFF[2];
struct DtLastRes { const half* y; const half* g; int ld; int period; bool pending; const __nv_bfloat16* actBf; };
inline LF_TLS DtLastRes DT_LAST_RES{};
inline LF_TLS bool DT_DEFER_LAST = false;
inline LF_TLS bool DT_PRE_ON = false;
inline LF_TLS half *DT_PRE_GN = nullptr, *DT_PRE_GR = nullptr;
inline bool dtAct16On() {
  static const int env = -1;
  if (env >= 0) return env != 0;
  return bf16Kernels() && lfmath::allowApprox();
}
inline void dtCondOffZero() {
  static const unsigned long long z[2] = {0, 0};
  CK(cudaMemcpyToSymbolAsync(LF_DT_OFF, z, sizeof z, 0, cudaMemcpyHostToDevice, STREAM));
}
#ifndef LF_RF3_DIFF_TOK
#define LF_RF3_DIFF_TOK 1
#endif
#if LF_RF3_DIFF_TOK
// Token-grouped 5-sample dual-output AdaLN for parallel-attention/FFN blocks with FP8 e4m3 second output
// (e.g., RF3, where act accumulates y and y2 from the previous block, noRes == false):
// loads conditioning vectors once per token across all 5 samples and overlaps via PDL.
template <bool RAW, bool DUAL8>
__global__ void __launch_bounds__(96)
gatedAddAdaLnTokDualK(float* __restrict__ act, const half* __restrict__ y, const half* __restrict__ gate, int ldg,
                      const half* __restrict__ scale, const half* __restrict__ shift, int lds, half* __restrict__ out,
                      int period, const half* __restrict__ scale2, const half* __restrict__ shift2, half* __restrict__ out2,
                      const half* __restrict__ y2, const half* __restrict__ gate2, float e8b,
                      uint8_t* __restrict__ dual8, float* __restrict__ dualSc) {
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; scale2 += oN; shift2 += oN; if (gate) gate += oR; if (gate2) gate2 += oR; } }
  constexpr int NS = 5;
  const int token = (int)blockIdx.x, tx = (int)threadIdx.x, c = tx * 8, warp = tx >> 5, lane = tx & 31;
  auto adaH = [](float v) { return RAW ? v : sigmH(v); };
  const uint4 sc8  = __ldg(reinterpret_cast<const uint4*>(scale  + (size_t)token * lds + c));
  const uint4 sh8  = __ldg(reinterpret_cast<const uint4*>(shift  + (size_t)token * lds + c));
  const uint4 sc8b = __ldg(reinterpret_cast<const uint4*>(scale2 + (size_t)token * lds + c));
  const uint4 sh8b = __ldg(reinterpret_cast<const uint4*>(shift2 + (size_t)token * lds + c));
  float g1f[8] = {}, g2f[8] = {};
  if (y) {
    const uint4 g8 = __ldg(reinterpret_cast<const uint4*>(gate + (size_t)token * ldg + c));
    const half2* gh = reinterpret_cast<const half2*>(&g8);
#pragma unroll
    for (int j = 0; j < 4; ++j) { float2 v = __half22float2(gh[j]); g1f[2*j] = sigm(v.x); g1f[2*j+1] = sigm(v.y); }
    if (y2) {
      const uint4 g8b = __ldg(reinterpret_cast<const uint4*>(gate2 + (size_t)token * ldg + c));
      const half2* ghb = reinterpret_cast<const half2*>(&g8b);
#pragma unroll
      for (int j = 0; j < 4; ++j) { float2 v = __half22float2(ghb[j]); g2f[2*j] = sigm(v.x); g2f[2*j+1] = sigm(v.y); }
    }
  }
  float sc1[8], sh1[8], sc2f[8], sh2f[8];
  const half2* psc1 = reinterpret_cast<const half2*>(&sc8);  const half2* psh1 = reinterpret_cast<const half2*>(&sh8);
  const half2* psc2 = reinterpret_cast<const half2*>(&sc8b); const half2* psh2 = reinterpret_cast<const half2*>(&sh8b);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float2 a = __half22float2(psc1[j]), b = __half22float2(psh1[j]);
    sc1[2*j] = adaH(a.x); sc1[2*j+1] = adaH(a.y); sh1[2*j] = b.x; sh1[2*j+1] = b.y;
    float2 a2 = __half22float2(psc2[j]), b2 = __half22float2(psh2[j]);
    sc2f[2*j] = adaH(a2.x); sc2f[2*j+1] = adaH(a2.y); sh2f[2*j] = b2.x; sh2f[2*j+1] = b2.y;
  }
  // Double-buffered reductions avoid a trailing __syncthreads() per sample.
  __shared__ float2 red3[2][3];
  __shared__ float rmx3[2][3];
  PDL_WAIT();
  PDL_TRIGGER();
#pragma unroll 1
  for (int sm = 0; sm < NS; ++sm) {
    const int sb = sm & 1;
    const size_t r = (size_t)sm * period + token;
    const size_t base = r * 768 + c;
    float4 x0 = *reinterpret_cast<const float4*>(act + base);
    float4 x1 = *reinterpret_cast<const float4*>(act + base + 4);
    if (y) {
      const uint4 yy8 = __ldg(reinterpret_cast<const uint4*>(y + base));
      const half2* yh = reinterpret_cast<const half2*>(&yy8);
      float2 y0 = __half22float2(yh[0]), y1_ = __half22float2(yh[1]), y2_ = __half22float2(yh[2]), y3 = __half22float2(yh[3]);
      x0 = make_float4(x0.x + y0.x * g1f[0], x0.y + y0.y * g1f[1], x0.z + y1_.x * g1f[2], x0.w + y1_.y * g1f[3]);
      x1 = make_float4(x1.x + y2_.x * g1f[4], x1.y + y2_.y * g1f[5], x1.z + y3.x * g1f[6], x1.w + y3.y * g1f[7]);
      if (y2) {
        const uint4 yy8b = __ldg(reinterpret_cast<const uint4*>(y2 + base));
        const half2* yhb = reinterpret_cast<const half2*>(&yy8b);
        float2 yb0 = __half22float2(yhb[0]), yb1 = __half22float2(yhb[1]), yb2 = __half22float2(yhb[2]), yb3 = __half22float2(yhb[3]);
        x0.x += yb0.x * g2f[0]; x0.y += yb0.y * g2f[1]; x0.z += yb1.x * g2f[2]; x0.w += yb1.y * g2f[3];
        x1.x += yb2.x * g2f[4]; x1.y += yb2.y * g2f[5]; x1.z += yb3.x * g2f[6]; x1.w += yb3.y * g2f[7];
      }
      *reinterpret_cast<float4*>(act + base) = x0;
      *reinterpret_cast<float4*>(act + base + 4) = x1;
    }
    float s  = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    float ss = (x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w) +
               (x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if (!lane) red3[sb][warp] = make_float2(s, ss);
    __syncthreads();
    const float invC = 1.f / 768.f;
    const float mean = (red3[sb][0].x + red3[sb][1].x + red3[sb][2].x) * invC;
    const float inv  = rsqrtf(fmaxf((red3[sb][0].y + red3[sb][1].y + red3[sb][2].y) * invC - mean * mean, 0.f) + ADA_EPS);
    const float n0 = (x0.x - mean) * inv, n1 = (x0.y - mean) * inv, n2 = (x0.z - mean) * inv, n3 = (x0.w - mean) * inv;
    const float n4 = (x1.x - mean) * inv, n5 = (x1.y - mean) * inv, n6 = (x1.z - mean) * inv, n7 = (x1.w - mean) * inv;
    const float v0 = sc1[0]*n0+sh1[0], v1 = sc1[1]*n1+sh1[1], v2 = sc1[2]*n2+sh1[2], v3 = sc1[3]*n3+sh1[3];
    const float v4 = sc1[4]*n4+sh1[4], v5 = sc1[5]*n5+sh1[5], v6 = sc1[6]*n6+sh1[6], v7 = sc1[7]*n7+sh1[7];
    if (out) {
      uint4 o8; half2* o2 = reinterpret_cast<half2*>(&o8);
      o2[0] = __floats2half2_rn(v0, v1); o2[1] = __floats2half2_rn(v2, v3);
      o2[2] = __floats2half2_rn(v4, v5); o2[3] = __floats2half2_rn(v6, v7);
      *reinterpret_cast<uint4*>(out + base) = o8;
    }
    if constexpr (DUAL8) {
      float mx = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
      if (!lane) rmx3[sb][warp] = mx;
      __syncthreads();
      const float rowMax = fmaxf(fmaxf(rmx3[sb][0], rmx3[sb][1]), rmx3[sb][2]);
      const float sc = (rowMax > 1e-6f) ? (416.f / rowMax) : 1.f;
      if (tx == 0) dualSc[r] = 1.f / sc;
      auto q2d = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * sc, b * sc)); return (uint32_t)*reinterpret_cast<const uint16_t*>(&e); };
      *reinterpret_cast<uint2*>(dual8 + base) = make_uint2(q2d(v0, v1) | (q2d(v2, v3) << 16), q2d(v4, v5) | (q2d(v6, v7) << 16));
    }
    {
      auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * e8b, b * e8b)); return (uint32_t)*reinterpret_cast<const uint16_t*>(&e); };
      const uint32_t lo = q2(sc2f[0]*n0+sh2f[0], sc2f[1]*n1+sh2f[1]) | (q2(sc2f[2]*n2+sh2f[2], sc2f[3]*n3+sh2f[3]) << 16);
      const uint32_t hi = q2(sc2f[4]*n4+sh2f[4], sc2f[5]*n5+sh2f[5]) | (q2(sc2f[6]*n6+sh2f[6], sc2f[7]*n7+sh2f[7]) << 16);
      *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out2) + base) = make_uint2(lo, hi);
    }
  }
}
#endif
// sm_120 under 114 SMs, default mode: the adaptive LayerNorm before the MXFP8 transition (mx8diff12.h) writes that kernel's input - e4m3
// and a UE8M0 scale a 32 channels - in place of the f16 rows, which nothing else reads. quantF16K's bytes from the same finite f16 values;
// a NaN or Inf raises the same flag.
// An RTX PRO 4000, a block's adaLN + transition: 200 tokens -4.4%, 400 -5.2%, 600 / 1,000 / 1,400 (chains of 3 and 2) -5.1 / -3.9 / -5.4%.
// --define=LF_ADA_MX12=0: f16 rows, then quantF16K
#ifndef LF_ADA_MX12
#define LF_ADA_MX12 1
#endif
#include <cuda_fp8.h>
#include "mx8diff12.h"
#if (LF_MXFP8_DIFF_SM12 & 1) && LF_ADA_MX12
#define LF_ADA_MX12_ON 1
#else
#define LF_ADA_MX12_ON 0
#endif
// A thread's eight f16 of row r from channel c on (a warp: 256 channels); sf is [C / 128][Mp]
__device__ __forceinline__ void adaMxPut(uint4 v, uint8_t* q8, uint32_t* sf, size_t r, int c, int Mp, unsigned* ovf) {
#if LF_ADA_MX12_ON
  const int lane = threadIdx.x & 31;
  const __half2* h = reinterpret_cast<const __half2*>(&v);
  float2 f[4]; float m = 0.f; bool bad = false;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    f[k] = __half22float2(h[k]);
    bad |= !(isfinite(f[k].x) && isfinite(f[k].y));
    m = fmaxf(m, fmaxf(fabsf(f[k].x), fabsf(f[k].y)));
  }
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
  if (bad) atomicExch(ovf, 1u);
  const uint32_t code = mx8df12::ue8m0Of(m);
  const float inv = mx8df12::ue8m0Inv(code);
  uint32_t q[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) q[k] = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f[k].x * inv, f[k].y * inv), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint2*>(q8 + r * 768 + c) = make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16));
  uint32_t w = code << (8 * ((lane >> 2) & 3));
  w |= __shfl_xor_sync(~0u, w, 4);
  w |= __shfl_xor_sync(~0u, w, 8);
  if ((lane & 15) == 0) sf[(size_t)(c >> 7) * Mp + r] = w;
#endif
}
// (block 0: the scales of the rows that pad the last tile)
__device__ __forceinline__ void adaMxPad(uint32_t* sf, int rows, int Mp) {
  if (blockIdx.x == 0) for (int i = threadIdx.x; i < (Mp - rows) * 6; i += blockDim.x) sf[(size_t)(i % 6) * Mp + rows + i / 6] = 0x7F7F7F7Fu;
}
template <class TO, class TI, bool RAW = false, int NW = 0, bool E8 = false, bool E8B = false, bool DUAL8 = false, bool ACT16 = false>
__global__ void __launch_bounds__((NW == 6 && std::is_same_v<TO, half> && std::is_same_v<TI, half>) ? 96 : (NW ? NW * 32 : 1024),
                                  (NW == 6 || NW == 3) ? 8 : 1)
gatedAddAdaLnVecK(float* __restrict__ act, const TI* __restrict__ y, const TI* __restrict__ gate, int ldg,
                  const TI* __restrict__ scale, const TI* __restrict__ shift, int lds, TO* __restrict__ out,
                  int C, int period, bool noRes = false,
                  const TI* __restrict__ scale2 = nullptr, const TI* __restrict__ shift2 = nullptr, TO* __restrict__ out2 = nullptr,
                  const TI* __restrict__ y2 = nullptr, const TI* __restrict__ gate2 = nullptr, float e8 = 0.f, float e8b = 0.f,
                  uint8_t* __restrict__ dual8 = nullptr, float* __restrict__ dualSc = nullptr,
                  __nv_bfloat16* __restrict__ actBfInit = nullptr) {
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; if (scale2) { scale2 += oN; shift2 += oN; } if (gate) gate += oR; if (gate2) gate2 += oR; } }
  if constexpr (NW == 6 && std::is_same_v<TO, half> && std::is_same_v<TI, half>) {
    __shared__ float2 red3[3];
    unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period;
    int c = threadIdx.x * 8;
    float4 x0, x1;
    if constexpr (ACT16) {
      const uint4 xb = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(act) + (size_t)r * 768 + c);
      x0 = make_float4(__uint_as_float(xb.x << 16), __uint_as_float(xb.x & 0xffff0000u),
                       __uint_as_float(xb.y << 16), __uint_as_float(xb.y & 0xffff0000u));
      x1 = make_float4(__uint_as_float(xb.z << 16), __uint_as_float(xb.z & 0xffff0000u),
                       __uint_as_float(xb.w << 16), __uint_as_float(xb.w & 0xffff0000u));
    } else {
      x0 = *(const float4*)(act + (size_t)r * 768 + c);
      x1 = *(const float4*)(act + (size_t)r * 768 + c + 4);
    }
    uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(scale + (size_t)pr * lds + c));
    uint4 sh8 = __ldg(reinterpret_cast<const uint4*>(shift + (size_t)pr * lds + c));
    if (y) {
      uint4 yy8 = __ldg(reinterpret_cast<const uint4*>(y + (size_t)r * 768 + c));
      uint4 g8 = __ldg(reinterpret_cast<const uint4*>(gate + (size_t)pr * ldg + c));
      const half2* yh = (const half2*)&yy8; const half2* gh = (const half2*)&g8;
      float2 y0 = __half22float2(yh[0]), y1 = __half22float2(yh[1]), y2_ = __half22float2(yh[2]), y3 = __half22float2(yh[3]);
      float2 g0 = __half22float2(gh[0]), g1 = __half22float2(gh[1]), g2_ = __half22float2(gh[2]), g3 = __half22float2(gh[3]);
      float4 u0 = make_float4(x0.x + y0.x * sigm(g0.x), x0.y + y0.y * sigm(g0.y), x0.z + y1.x * sigm(g1.x), x0.w + y1.y * sigm(g1.y));
      float4 u1 = make_float4(x1.x + y2_.x * sigm(g2_.x), x1.y + y2_.y * sigm(g2_.y), x1.z + y3.x * sigm(g3.x), x1.w + y3.y * sigm(g3.y));
      if (y2) {
        uint4 yy8b = __ldg(reinterpret_cast<const uint4*>(y2 + (size_t)r * 768 + c));
        uint4 g8b = __ldg(reinterpret_cast<const uint4*>(gate2 + (size_t)pr * ldg + c));
        const half2* yhb = (const half2*)&yy8b; const half2* ghb = (const half2*)&g8b;
        float2 yb0 = __half22float2(yhb[0]), yb1 = __half22float2(yhb[1]), yb2 = __half22float2(yhb[2]), yb3 = __half22float2(yhb[3]);
        float2 gb0 = __half22float2(ghb[0]), gb1 = __half22float2(ghb[1]), gb2 = __half22float2(ghb[2]), gb3 = __half22float2(ghb[3]);
        u0.x += yb0.x * sigm(gb0.x); u0.y += yb0.y * sigm(gb0.y); u0.z += yb1.x * sigm(gb1.x); u0.w += yb1.y * sigm(gb1.y);
        u1.x += yb2.x * sigm(gb2.x); u1.y += yb2.y * sigm(gb2.y); u1.z += yb3.x * sigm(gb3.x); u1.w += yb3.y * sigm(gb3.y);
      }
      if constexpr (ACT16) {
        uint4 ub;
        ub.x = cvtBf16x2(u0.y, u0.x);
        ub.y = cvtBf16x2(u0.w, u0.z);
        ub.z = cvtBf16x2(u1.y, u1.x);
        ub.w = cvtBf16x2(u1.w, u1.z);
        *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(act) + (size_t)r * 768 + c) = ub;
      } else {
        *(float4*)(act + (size_t)r * 768 + c) = u0;
        *(float4*)(act + (size_t)r * 768 + c + 4) = u1;
      }
      if (!noRes) { x0 = u0; x1 = u1; }
    } else if constexpr (!ACT16) {
      if (actBfInit) {
        uint4 ub;
        ub.x = cvtBf16x2(x0.y, x0.x);
        ub.y = cvtBf16x2(x0.w, x0.z);
        ub.z = cvtBf16x2(x1.y, x1.x);
        ub.w = cvtBf16x2(x1.w, x1.z);
        *reinterpret_cast<uint4*>(actBfInit + (size_t)r * 768 + c) = ub;
      }
    }
    float s = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    float ss = (x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w) +
               (x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if ((threadIdx.x & 31) == 0) red3[threadIdx.x >> 5] = make_float2(s, ss);
    const half2* sc2 = (const half2*)&sc8; const half2* sh2 = (const half2*)&sh8;
    float2 sc0 = __half22float2(sc2[0]), sc1 = __half22float2(sc2[1]), sc2_ = __half22float2(sc2[2]), sc3 = __half22float2(sc2[3]);
    float2 sh0 = __half22float2(sh2[0]), sh1 = __half22float2(sh2[1]), sh2_ = __half22float2(sh2[2]), sh3 = __half22float2(sh2[3]);
    auto adaH = [](float v) { return RAW ? v : sigmH(v); };
    sc0 = make_float2(adaH(sc0.x), adaH(sc0.y)); sc1 = make_float2(adaH(sc1.x), adaH(sc1.y));
    sc2_ = make_float2(adaH(sc2_.x), adaH(sc2_.y)); sc3 = make_float2(adaH(sc3.x), adaH(sc3.y));
    __syncthreads();
    float2 r0 = red3[0], r1 = red3[1], r2 = red3[2];
    float invC = 1.f / 768.f, mean = (r0.x + r1.x + r2.x) * invC;
    float inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * invC - mean * mean, 0.f) + ADA_EPS);
    float n0x = (x0.x - mean) * inv, n0y = (x0.y - mean) * inv, n0z = (x0.z - mean) * inv, n0w = (x0.w - mean) * inv;
    float n1x = (x1.x - mean) * inv, n1y = (x1.y - mean) * inv, n1z = (x1.z - mean) * inv, n1w = (x1.w - mean) * inv;
    uint4 o8; half2* o2 = (half2*)&o8;
    o2[0] = __floats2half2_rn(sc0.x * n0x + sh0.x, sc0.y * n0y + sh0.y);
    o2[1] = __floats2half2_rn(sc1.x * n0z + sh1.x, sc1.y * n0w + sh1.y);
    o2[2] = __floats2half2_rn(sc2_.x * n1x + sh2_.x, sc2_.y * n1y + sh2_.y);
    o2[3] = __floats2half2_rn(sc3.x * n1z + sh3.x, sc3.y * n1w + sh3.y);
    if constexpr (E8) {    // (the output e4m3 at that scale, a byte an element at the element's index: the FP8 up projection's operand)
      auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * e8, b * e8)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
      const uint32_t lo = q2(sc0.x * n0x + sh0.x, sc0.y * n0y + sh0.y) | (q2(sc1.x * n0z + sh1.x, sc1.y * n0w + sh1.y) << 16);
      const uint32_t hi = q2(sc2_.x * n1x + sh2_.x, sc2_.y * n1y + sh2_.y) | (q2(sc3.x * n1z + sh3.x, sc3.y * n1w + sh3.y) << 16);
      *(uint2*)((uint8_t*)out + (size_t)r * 768 + c) = make_uint2(lo, hi);
    } else {
      if (out) *(uint4*)(out + (size_t)r * 768 + c) = o8;
      if constexpr (DUAL8) {
        const float y0 = sc0.x * n0x + sh0.x, y1 = sc0.y * n0y + sh0.y, y2v = sc1.x * n0z + sh1.x, y3 = sc1.y * n0w + sh1.y;
        const float y4 = sc2_.x * n1x + sh2_.x, y5 = sc2_.y * n1y + sh2_.y, y6 = sc3.x * n1z + sh3.x, y7 = sc3.y * n1w + sh3.y;
        float mx = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2v), fabsf(y3))),
                         fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
        for (int o = 16; o; o >>= 1) { mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o)); }
        __shared__ float rmx3[3];
        if ((threadIdx.x & 31) == 0) rmx3[threadIdx.x >> 5] = mx;
        __syncthreads();
        const float rowMax = fmaxf(fmaxf(rmx3[0], rmx3[1]), rmx3[2]);
        const float sc = (rowMax > 1e-6f) ? (416.f / rowMax) : 1.f;
        if (threadIdx.x == 0) dualSc[r] = 1.f / sc;
        auto q2d = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * sc, b * sc)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
        const uint32_t lo = q2d(y0, y1) | (q2d(y2v, y3) << 16);
        const uint32_t hi = q2d(y4, y5) | (q2d(y6, y7) << 16);
        *(uint2*)(dual8 + (size_t)r * 768 + c) = make_uint2(lo, hi);
      }
    }
    if (out2) {
      uint4 sc8b = __ldg(reinterpret_cast<const uint4*>(scale2 + (size_t)pr * lds + c));
      uint4 sh8b = __ldg(reinterpret_cast<const uint4*>(shift2 + (size_t)pr * lds + c));
      const half2* sc2b = (const half2*)&sc8b; const half2* sh2b = (const half2*)&sh8b;
      float2 sb0 = __half22float2(sc2b[0]), sb1 = __half22float2(sc2b[1]), sb2 = __half22float2(sc2b[2]), sb3 = __half22float2(sc2b[3]);
      float2 hb0 = __half22float2(sh2b[0]), hb1 = __half22float2(sh2b[1]), hb2 = __half22float2(sh2b[2]), hb3 = __half22float2(sh2b[3]);
      sb0 = make_float2(adaH(sb0.x), adaH(sb0.y)); sb1 = make_float2(adaH(sb1.x), adaH(sb1.y));
      sb2 = make_float2(adaH(sb2.x), adaH(sb2.y)); sb3 = make_float2(adaH(sb3.x), adaH(sb3.y));
      uint4 o8b; half2* o2b = (half2*)&o8b;
      o2b[0] = __floats2half2_rn(sb0.x * n0x + hb0.x, sb0.y * n0y + hb0.y);
      o2b[1] = __floats2half2_rn(sb1.x * n0z + hb1.x, sb1.y * n0w + hb1.y);
      o2b[2] = __floats2half2_rn(sb2.x * n1x + hb2.x, sb2.y * n1y + hb2.y);
      o2b[3] = __floats2half2_rn(sb3.x * n1z + hb3.x, sb3.y * n1w + hb3.y);
      if constexpr (E8B) {
        const float sb = e8b > 0.f ? e8b : e8;
        auto q2 = [&](float a, float b) { const __nv_fp8x2_e4m3 e(make_float2(a * sb, b * sb)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
        const uint32_t lo = q2(sb0.x * n0x + hb0.x, sb0.y * n0y + hb0.y) | (q2(sb1.x * n0z + hb1.x, sb1.y * n0w + hb1.y) << 16);
        const uint32_t hi = q2(sb2.x * n1x + hb2.x, sb2.y * n1y + hb2.y) | (q2(sb3.x * n1z + hb3.x, sb3.y * n1w + hb3.y) << 16);
        *(uint2*)((uint8_t*)out2 + (size_t)r * 768 + c) = make_uint2(lo, hi);
      } else {
        *(uint4*)(out2 + (size_t)r * 768 + c) = o8b;
      }
    }
    return;
  }
  __shared__ float2 red[NW ? NW : 32];
  unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period;
  int c = threadIdx.x * 4, nw = NW ? NW : (int)(blockDim.x >> 5), CC = NW ? NW * 128 : C;
  float4 x = *(const float4*)(act + (size_t)r * CC + c);
  float4 sc, sh;
  if (out) { sc = load4(scale + (size_t)pr * lds + c); sh = load4(shift + (size_t)pr * lds + c); }
  if (y) {
    float4 yy = load4(y + (size_t)r * CC + c), g = load4(gate + (size_t)pr * ldg + c);
    float4 u = make_float4(x.x + yy.x * sigm(g.x), x.y + yy.y * sigm(g.y), x.z + yy.z * sigm(g.z), x.w + yy.w * sigm(g.w));
    if (y2) {
      float4 yy2 = load4(y2 + (size_t)r * CC + c), g2 = load4(gate2 + (size_t)pr * ldg + c);
      u.x += yy2.x * sigm(g2.x); u.y += yy2.y * sigm(g2.y); u.z += yy2.z * sigm(g2.z); u.w += yy2.w * sigm(g2.w);
    }
    *(float4*)(act + (size_t)r * CC + c) = u;
    if (!noRes) x = u;
  }
  if (!out) return;
  float s = x.x + x.y + x.z + x.w;
  float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = make_float2(s, ss);
  sc = make_float4(ADA(sc.x), ADA(sc.y), ADA(sc.z), ADA(sc.w));
  __syncthreads();
  float ts = 0.f, tss = 0.f;
#pragma unroll
  for (int w = 0; w < nw; ++w) { float2 rv = red[w]; ts += rv.x; tss += rv.y; }
  float invC = 1.f / CC, mean = ts * invC;
  float inv = rsqrtf(fmaxf(tss * invC - mean * mean, 0.f) + ADA_EPS);
  float nx = (x.x - mean) * inv, ny = (x.y - mean) * inv, nz = (x.z - mean) * inv, nw_ = (x.w - mean) * inv;
  store4(out + (size_t)r * CC + c, sc.x * nx + sh.x, sc.y * ny + sh.y, sc.z * nz + sh.z, sc.w * nw_ + sh.w);
  if (out2) {
    float4 sc2 = load4(scale2 + (size_t)pr * lds + c), sh2 = load4(shift2 + (size_t)pr * lds + c);
    sc2 = make_float4(ADA(sc2.x), ADA(sc2.y), ADA(sc2.z), ADA(sc2.w));
    store4(out2 + (size_t)r * CC + c, sc2.x * nx + sh2.x, sc2.y * ny + sh2.y, sc2.z * nz + sh2.z, sc2.w * nw_ + sh2.w);
  }
}
// two f16 arrays [rows][K] to e4m3 at `sc` with their rows padded to Kp (zeros), eight elements a thread: the conditioning
// products' operands (cuBLASLt's FP8 GEMM has no algorithm for a K of 392)
__global__ void condE8K(const half* __restrict__ a, const half* __restrict__ b, uint8_t* __restrict__ a8, uint8_t* __restrict__ b8, size_t rows, int K, int Kp, float sc) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned g8 = (unsigned)(Kp >> 3);
  if (t >= rows * g8) return;
  const size_t r = t / g8; const int c = (int)(t - r * g8) * 8;
  auto cv = [&](const half* src, uint8_t* dst) {
    uint2 o = make_uint2(0u, 0u);
    if (c < K) {
      const uint4 x = __ldg(reinterpret_cast<const uint4*>(src + r * K + c));
      const half2* h = reinterpret_cast<const half2*>(&x);
      uint16_t* o16 = reinterpret_cast<uint16_t*>(&o);
#pragma unroll
      for (int k = 0; k < 4; ++k) { const float2 f = __half22float2(h[k]); const __nv_fp8x2_e4m3 e(make_float2(f.x * sc, f.y * sc)); o16[k] = *reinterpret_cast<const uint16_t*>(&e); }
    }
    *reinterpret_cast<uint2*>(dst + r * Kp + c) = o;
  };
  cv(a, a8); cv(b, b8);
}
// A denoiser weight's e4m3 copy, [N][K] from the checkpoint's [K][N], at the largest power of two that keeps it in range. `perm`: its
// rows in the order zy8out90.cuh's tiles write their columns (row n of the copy is the weight's srcRow(n))
__global__ void denW8PermK(const half* __restrict__ km, uint8_t* __restrict__ out, float scale, int K, int N) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)K * N) return;
  const unsigned n = (unsigned)(e / K), k = (unsigned)(e - (size_t)n * K);
  const unsigned src = (n & ~31u) | ((n & 6u) << 2) | (((n >> 3) & 3u) << 1) | (n & 1u);
  const __nv_fp8_e4m3 v(__half2float(km[(size_t)src * K + k]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
// an e4m3 weight [N][K] with its rows in that order (its scales a row stay in the output's order)
__global__ void rowsPerm8K(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int K, int N) {
  const size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
  if (e >= (size_t)K * N) return;
  const unsigned n = (unsigned)(e / K), k = (unsigned)(e - (size_t)n * K);
  const unsigned src = (n & ~31u) | ((n & 6u) << 2) | (((n >> 3) & 3u) << 1) | (n & 1u);
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(in + (size_t)src * K + k);
}
inline std::pair<const uint8_t*, float> denW8(const half* w, int K, int N, bool perm) {
  static std::map<std::pair<const half*, bool>, std::pair<uint8_t*, float>> made;      // (by the weight, as ptc::kMajor's: forgotten with it)
  static const bool hook = (FORGET_HOOKS.push_back([] { made.clear(); }), true);
  (void)hook;
  auto& w8 = made[{w, perm}];
  if (!w8.first) {
    const half* km = ptc::kMajor(w, K, N);
    const size_t e = (size_t)K * N;
    const float mx = tri90::absMaxH(km, e);
    w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
    w8.first = tri90_wpool8(e);
    if (perm) denW8PermK<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(km, w8.first, w8.second, K, N);
    else      tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(km, w8.first, w8.second, e);
    pdlMarkPack();
  }
  return w8;
}
// a K-major f16 weight [N][K] to e4m3 at `scale`, its rows padded to Kp
__global__ void condW8K(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, size_t N, int K, int Kp) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= N * Kp) return;
  const size_t n = e / Kp; const int k = (int)(e - n * Kp);
  const __nv_fp8_e4m3 v(k < K ? __half2float(w[n * K + k]) * scale : 0.f);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
// [K, N] row-major f16 -> [N, K] row-major e4m3 at `scale` (OPUS c17d331: once per process for preG wRaw)
__global__ void condW8TransK(const half* __restrict__ w, uint8_t* __restrict__ out, float scale, int K, int N) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)K * N;
  if (e >= tot) return;
  const int k = (int)(e / N); const int n = (int)(e - (size_t)k * N);
  const __nv_fp8_e4m3 v(__half2float(w[e]) * scale);
  out[(size_t)n * K + k] = *reinterpret_cast<const uint8_t*>(&v);
}
// Plain LayerNorm [rows, C] f32 -> half + global absmax(|in|) in dMaxBits (zero host sync)
__global__ void __launch_bounds__(256, 6)
preCondLnMaxK(const float* __restrict__ in, half* __restrict__ outNorm, uint32_t* __restrict__ dMaxBits, size_t rows, int C,
              half* __restrict__ outRaw = nullptr, uint32_t* __restrict__ dNormBits = nullptr, uint32_t* __restrict__ dRawBits = nullptr) {
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  float mx = 0.f, nMx = 0.f, rMx = 0.f;
  int nBad = 0, rBad = 0;
  auto trackH = [](half h, float& m, int& bad) {
    const uint16_t u = __half_as_ushort(h);
    if ((u & 0x7c00u) == 0x7c00u) bad = 1;
    else m = fmaxf(m, fabsf(__half2float(h)));
  };
  if (row < rows) {
    const float* x = in + row * C;
    half* y = outNorm + row * C;
    half* yr = outRaw ? outRaw + row * C : nullptr;
    if (C == 384) {
      float xv[12], s = 0.f, v = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { const float a = x[lane + k * 32]; xv[k] = a; s += a; mx = fmaxf(mx, fabsf(a)); }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / 384.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { const float d = xv[k] - mean; v += d * d; }
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      const float inv = rsqrtf(v / 384.f + 1e-5f);
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        const half hn = __float2half_rn((xv[k] - mean) * inv);
        y[lane + k * 32] = hn;
        if (dNormBits) trackH(hn, nMx, nBad);
        if (yr) {
          const half hr = __float2half_rn(xv[k]);
          yr[lane + k * 32] = hr;
          if (dRawBits) trackH(hr, rMx, rBad);
        }
      }
    } else {
      float s = 0.f, v = 0.f;
      for (int c = lane; c < C; c += 32) { const float a = x[c]; s += a; mx = fmaxf(mx, fabsf(a)); }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C;
      for (int c = lane; c < C; c += 32) { const float d = x[c] - mean; v += d * d; }
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      const float inv = rsqrtf(v / C + 1e-5f);
      for (int c = lane; c < C; c += 32) {
        const half hn = __float2half_rn((x[c] - mean) * inv);
        y[c] = hn;
        if (dNormBits) trackH(hn, nMx, nBad);
        if (yr) {
          const half hr = __float2half_rn(x[c]);
          yr[c] = hr;
          if (dRawBits) trackH(hr, rMx, rBad);
        }
      }
    }
  }
  if (dMaxBits) {
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    if (lane == 0 && mx > 0.f) atomicMax(dMaxBits, __float_as_uint(mx));
  }
  if (dNormBits) {
    for (int o = 16; o; o >>= 1) nMx = fmaxf(nMx, __shfl_xor_sync(~0u, nMx, o));
    const int anyBad = __any_sync(~0u, nBad);
    if (lane == 0 && (anyBad || nMx > 0.f)) atomicMax(dNormBits, anyBad ? 0x7fc00000u : __float_as_uint(nMx));
  }
  if (dRawBits) {
    for (int o = 16; o; o >>= 1) rMx = fmaxf(rMx, __shfl_xor_sync(~0u, rMx, o));
    const int anyBad = __any_sync(~0u, rBad);
    if (lane == 0 && (anyBad || rMx > 0.f)) atomicMax(dRawBits, anyBad ? 0x7fc00000u : __float_as_uint(rMx));
  }
}
// One-time weight L1 row-norm + bias absmax + nonfinite bound for preGLtGemm 16F safety proof (OPUS C108).
// W is column-major [M, K] (W[k * M + m]), bias is [M].
__global__ void preGWeightBoundK(const half* __restrict__ W, const half* __restrict__ bias, int M, int K, uint32_t* __restrict__ dOut) {
  const int m = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
  float l1f = 0.f, bmf = 0.f;
  int bad = 0;
  if (m < M) {
    double l1 = 0.0;
    for (int k = 0; k < K; ++k) {
      const uint16_t u = __half_as_ushort(W[(size_t)k * M + m]);
      if ((u & 0x7c00u) == 0x7c00u) bad = 1;
      else l1 += (double)fabsf(__half2float(__ushort_as_half(u)));
    }
    const uint16_t bu = __half_as_ushort(bias[m]);
    if ((bu & 0x7c00u) == 0x7c00u) bad = 1;
    else bmf = fabsf(__half2float(__ushort_as_half(bu)));
    l1f = (float)(l1 * 1.0001);
  }
  for (int o = 16; o; o >>= 1) {
    l1f = fmaxf(l1f, __shfl_xor_sync(~0u, l1f, o));
    bmf = fmaxf(bmf, __shfl_xor_sync(~0u, bmf, o));
  }
  const int anyBad = __any_sync(~0u, bad);
  if ((threadIdx.x & 31) == 0) {
    if (l1f > 0.f) atomicMax(dOut + 0, __float_as_uint(l1f));
    if (bmf > 0.f) atomicMax(dOut + 1, __float_as_uint(bmf));
    if (anyBad) atomicOr(dOut + 2, 1u);
  }
}
// Device-side f32 -> e4m3 quantization using absmax in *dMaxBits, writing 1/scale to *dInvScale (zero host sync)
__global__ void __launch_bounds__(256)
preCondQuant8K(const float* __restrict__ in, uint8_t* __restrict__ out8,
               const uint32_t* __restrict__ dMaxBits, float* __restrict__ dInvScale, size_t elems4) {
  const float mx = __uint_as_float(*dMaxBits);
  const float sc = mx > 0.f ? (416.f / mx) : 1.f;
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) *dInvScale = 1.f / sc;
  if (i >= elems4) return;
  const float4 f = reinterpret_cast<const float4*>(in)[i];
  const __nv_fp8x2_e4m3 e0(make_float2(f.x * sc, f.y * sc));
  const __nv_fp8x2_e4m3 e1(make_float2(f.z * sc, f.w * sc));
  const uint32_t packed = (uint32_t)*reinterpret_cast<const uint16_t*>(&e0) |
                          ((uint32_t)*reinterpret_cast<const uint16_t*>(&e1) << 16);
  reinterpret_cast<uint32_t*>(out8)[i] = packed;
}
// Adjacent CTAs process the same token across samples, reusing its conditioning in cache.
// Each warp covers 256 channels. Each load spans 128 consecutive channels so the FP32
// residual uses full sectors on both reads and writes.
template <bool RAW, bool Dual, bool PRE_COND = false, bool E8 = false, bool PRE_ACT = false, bool DUAL_Q8 = false, bool ACT16 = false>
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__global__ void __launch_bounds__(96, (!RAW && !Dual && PRE_COND && !PRE_ACT && !DUAL_Q8) ? 20 : 0)
#else
__global__ void __launch_bounds__(96)
#endif
gatedAddAdaLnSamplesK(float* __restrict__ act, const half* y, const half* gate, int ldg,
                      const half* scale, const half* shift, int lds, half* out, int period,
                      const half* scale2, const half* shift2, half* out2, const half* y2, const half* gate2,
                      float e8 = 0.f, uint8_t* __restrict__ dual8 = nullptr, float* __restrict__ dualSc = nullptr,
                      uint64_t aProp = 0) {
  constexpr int B = Dual ? 2 : 1;
  if (!PRE_COND) { PDL_WAIT(); PDL_TRIGGER(); }
  auto ldAct4 = [&](size_t off) -> float4 {
    if constexpr (ACT16) {
      const uint2* ptr = reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(act) + off);
      uint2 u;
      asm volatile("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(u.x), "=r"(u.y) : "l"(ptr) : "memory");
      return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                         __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    } else {
      const float* ptr = act + off;
      float4 r;
      asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr) : "memory");
      return r;
    }
  };
  auto stAct4 = [&](size_t off, float4 r) {
    uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
    if constexpr (ACT16) {
      uint2 u;
      u.x = cvtBf16x2(r.y, r.x);
      u.y = cvtBf16x2(r.w, r.z);
      uint2* ptr = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(act) + off);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;\n"
                   :: "l"(ptr), "r"(u.x), "r"(u.y), "l"(aPol) : "memory");
#else
      *ptr = u;
#endif
    } else {
      float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<float4*>(ptr) = r;
#endif
    }
  };
  // (opus-55-opt-h100) hoist step-invariant conditioning (gate, scale, shift) and both FP32 residual reads
  // before PDL_WAIT so they hide under the preceding GEMM's tail. Avoid precomputing sigmH before PDL_WAIT
  // so ptxas does not sink 12 MUFU.TANH ahead of the critical post-PDL y LDGs.
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y;
    if constexpr (Dual) { scale2 += dtOff.x; shift2 += dtOff.x; gate2 += dtOff.y; } }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned c = (unsigned)(warp * 256 + lane * 4);
  const size_t token = blockIdx.y;
  const unsigned base = (blockIdx.x * (unsigned)period + (unsigned)blockIdx.y) * 768u + c;
  constexpr bool PRE_ACT0 = !PRE_ACT && PRE_COND && !RAW && !Dual && !DUAL_Q8;
  float4 v[2];
  uint2 update[B][2], cond[B][3][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (PRE_ACT || PRE_ACT0) { v[h] = ldAct4((size_t)base + h * 128); }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      cond[b][0][h] = __ldca(reinterpret_cast<const uint2*>((b ? gate2 : gate) + token * (unsigned)ldg + c + h * 128));
      cond[b][1][h] = __ldca(reinterpret_cast<const uint2*>((b ? scale2 : scale) + token * (unsigned)lds + c + h * 128));
      cond[b][2][h] = __ldca(reinterpret_cast<const uint2*>((b ? shift2 : shift) + token * (unsigned)lds + c + h * 128));
    }
  }
  if (PRE_COND) { PDL_WAIT(); PDL_TRIGGER(); }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (!PRE_ACT && !PRE_ACT0) { v[h] = ldAct4((size_t)base + h * 128); }
#pragma unroll
    for (int b = 0; b < B; ++b) update[b][h] = *reinterpret_cast<const uint2*>((b ? y2 : y) + base + h * 128);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float sgv = RAW ? sigm(__half2float(reinterpret_cast<const half*>(&cond[b][0][h])[j]))
                              : sigmH(__half2float(reinterpret_cast<const half*>(&cond[b][0][h])[j]));
        reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&update[b][h])[j]) * sgv;
      }
    }
    stAct4((size_t)base + h * 128, v[h]);
  }
  // Reconstruct the original groups of eight before combining halves (old XOR 16).
  // Adjacent lanes now hold identical partials, so the remaining XORs stop at 2.
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s = adjacent(sum(v[0])) + adjacent(sum(v[1]));
  float ss = adjacent(sq(v[0])) + adjacent(sq(v[1]));
  for (int o = 16; o > 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  __shared__ float2 red[3];
  if (!lane) red[warp] = make_float2(s, ss);
  __syncthreads();
  float mean = (red[0].x + red[1].x + red[2].x) * (1.f / 768.f);
  float inv = rsqrtf(fmaxf((red[0].y + red[1].y + red[2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
  if constexpr (DUAL_Q8 && !Dual && !E8) {
    float ov[2][4];
    uint32_t mxU = 0u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        const float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[0][1][h])[j])
                              : sigmH(__half2float(reinterpret_cast<const half*>(&cond[0][1][h])[j]));
        const float sh = __half2float(reinterpret_cast<const half*>(&cond[0][2][h])[j]);
        const float val = scv * norm + sh;
        ov[h][j] = val;
        mxU = max(mxU, __float_as_uint(val) & 0x7fffffffu);
      }
      if (out) {
        uint2 packed;
#pragma unroll
        for (int j = 0; j < 4; ++j) reinterpret_cast<half*>(&packed)[j] = __float2half(ov[h][j]);
        *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mxU = __reduce_max_sync(~0u, mxU);
#else
#pragma unroll
    for (int o = 16; o; o >>= 1) { mxU = max(mxU, __shfl_xor_sync(~0u, mxU, o)); }
#endif
    __shared__ uint32_t rmx[3];
    if (!lane) rmx[warp] = mxU;
    __syncthreads();
    const uint32_t peak = max(max(rmx[0], rmx[1]), rmx[2]);
    const float rowMax = __uint_as_float(peak);
    const float sc = (peak >= 0x7f800000u) ? NAN : ((rowMax > 1e-6f) ? (416.f / rowMax) : 1.f);
    if (threadIdx.x == 0) dualSc[blockIdx.x * (size_t)period + token] = 1.f / sc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_fp8x2_e4m3 e0(make_float2(ov[h][0] * sc, ov[h][1] * sc));
      const __nv_fp8x2_e4m3 e1(make_float2(ov[h][2] * sc, ov[h][3] * sc));
      const uint32_t w4 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      *reinterpret_cast<uint32_t*>(dual8 + base + h * 128) = w4;
    }
    return;
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if constexpr (E8) {
        if (b == 0) {
          float yv[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
            float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j])
                            : sigmH(__half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j]));
            float sh = __half2float(reinterpret_cast<const half*>(&cond[b][2][h])[j]);
            yv[j] = (scv * norm + sh) * e8;
          }
          const __nv_fp8x2_e4m3 e0(make_float2(yv[0], yv[1])), e1(make_float2(yv[2], yv[3]));
          const uint32_t w4 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
          *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) = w4;
          continue;
        }
      }
      uint2 packed;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j])
                        : sigmH(__half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j]));
        float sh = __half2float(reinterpret_cast<const half*>(&cond[b][2][h])[j]);
        reinterpret_cast<half*>(&packed)[j] = __float2half(scv * norm + sh);
      }
      *reinterpret_cast<uint2*>((b ? out2 : out) + base + h * 128) = packed;
    }
  }
}


// (OPUS c1d5bbc4: bundle K_TOK x 5 independent 96-thread sample groups in one 480- or 960-thread CTA so
// GigaThread dispatches 5x-10x fewer CTAs while preserving per-sample barrier.cta.sync (grp+1), 96 and 5x L1 reuse.)
static __device__ __forceinline__ uint32_t gaaSigmH2(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const __half2 half_ = __float2half2_rn(0.5f);
  const __half2 x = __hmul2(*reinterpret_cast<const __half2*>(&u), half_);
  uint32_t xu = *reinterpret_cast<const uint32_t*>(&x), tu;
  asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tu) : "r"(xu));
  const __half2 r = __hfma2(*reinterpret_cast<const __half2*>(&tu), half_, half_);
  return *reinterpret_cast<const uint32_t*>(&r);
#else
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
  float t0, t1;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t0) : "f"(0.5f * f.x));
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t1) : "f"(0.5f * f.y));
  const __half2 r = __floats2half2_rn(fmaf(0.5f, t0, 0.5f), fmaf(0.5f, t1, 0.5f));
  return *reinterpret_cast<const uint32_t*>(&r);
#endif
}
static __device__ __forceinline__ uint32_t gaaMulH2(uint32_t a, __half2 b) {
  const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), b);
  return *reinterpret_cast<const uint32_t*>(&r);
}
static __device__ __forceinline__ uint32_t gaaAdaH2(uint32_t vu, __half2 negMean, __half2 inv, uint32_t sc, uint32_t sh) {
  const __half2 d = __hadd2(*reinterpret_cast<const __half2*>(&vu), negMean);
  const __half2 a = __hmul2(*reinterpret_cast<const __half2*>(&sc), inv);
  const __half2 r = __hfma2(d, a, *reinterpret_cast<const __half2*>(&sh));
  return *reinterpret_cast<const uint32_t*>(&r);
}
static __device__ __forceinline__ uint16_t gaaPackE8H2(uint32_t h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(h2));
  return e;
#else
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_fp8x2_e4m3 e(f);
  return *reinterpret_cast<const uint16_t*>(&e);
#endif
}
static __device__ __forceinline__ uint32_t gaaAbsMaxH2(uint32_t a, uint32_t b) {
  const uint32_t aa = a & 0x7fff7fffu, bb = b & 0x7fff7fffu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t r;
  asm("max.NaN.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(aa), "r"(bb));
  return r;
#else
  const __half2 r = __hmax2(*reinterpret_cast<const __half2*>(&aa), *reinterpret_cast<const __half2*>(&bb));
  return *reinterpret_cast<const uint32_t*>(&r);
#endif
}
static inline bool gaaA2On() {
  static const int v = 1;
  return v != 0;
}

template <bool RAW, int K_TOK, bool PRE_COND = true, bool E8 = false, bool PRE_ACT = false, bool ACT16 = false>
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__global__ void __launch_bounds__(K_TOK * 480, (!RAW && PRE_COND && !PRE_ACT) ? (4 / K_TOK) : 0)
#else
__global__ void __launch_bounds__(K_TOK * 480)
#endif
gatedAddAdaLnBundledK(float* __restrict__ act, const half* y, const half* gate, int ldg,
                      const half* scale, const half* shift, int lds, half* out, int period,
                      float e8 = 0.f, uint64_t aProp = 0) {
  constexpr int NGRP = K_TOK * 5;
  if (!PRE_COND) { PDL_WAIT(); PDL_TRIGGER(); }
  auto ldAct4 = [&](size_t off) -> float4 {
    if constexpr (ACT16) {
      const uint2* ptr = reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(act) + off);
      uint2 u;
      asm volatile("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(u.x), "=r"(u.y) : "l"(ptr) : "memory");
      return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                         __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    } else {
      const float* ptr = act + off;
      float4 r;
      asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr) : "memory");
      return r;
    }
  };
  auto stAct4 = [&](size_t off, float4 r) {
    uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
    if constexpr (ACT16) {
      uint2 u;
      u.x = cvtBf16x2(r.y, r.x);
      u.y = cvtBf16x2(r.w, r.z);
      uint2* ptr = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(act) + off);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;\n"
                   :: "l"(ptr), "r"(u.x), "r"(u.y), "l"(aPol) : "memory");
#else
      *ptr = u;
#endif
    } else {
      float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<float4*>(ptr) = r;
#endif
    }
  };
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
  const int wAll = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int grp = wAll / 3, warp = wAll - grp * 3;
  const int tokOff = (K_TOK == 1) ? 0 : (grp >= 5 ? 1 : 0);
  const int sample = (K_TOK == 1) ? grp : (grp - tokOff * 5);
  const size_t token = (size_t)blockIdx.x * (size_t)K_TOK + (size_t)tokOff;
  const bool inBounds = (K_TOK == 1) || (token < (size_t)period);
  const unsigned c = (unsigned)(warp * 256 + lane * 4);
  const unsigned base = ((unsigned)sample * (unsigned)period + (unsigned)token) * 768u + c;
  constexpr bool PRE_ACT0 = !PRE_ACT && PRE_COND && !RAW;
  float4 v[2];
  uint2 update[2], cond[3][2];
  if (inBounds) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if constexpr (PRE_ACT || PRE_ACT0) v[h] = ldAct4((size_t)base + h * 128);
      cond[0][h] = __ldca(reinterpret_cast<const uint2*>(gate  + token * (unsigned)ldg + c + h * 128));
      cond[1][h] = __ldca(reinterpret_cast<const uint2*>(scale + token * (unsigned)lds + c + h * 128));
      cond[2][h] = __ldca(reinterpret_cast<const uint2*>(shift + token * (unsigned)lds + c + h * 128));
    }
  }
  if (PRE_COND) { PDL_WAIT(); PDL_TRIGGER(); }
  if (!inBounds) return;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (!PRE_ACT && !PRE_ACT0) v[h] = ldAct4((size_t)base + h * 128);
    update[h] = *reinterpret_cast<const uint2*>(y + base + h * 128);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sgv = RAW ? sigm(__half2float(reinterpret_cast<const half*>(&cond[0][h])[j]))
                            : sigmH(__half2float(reinterpret_cast<const half*>(&cond[0][h])[j]));
      reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&update[h])[j]) * sgv;
    }
    stAct4((size_t)base + h * 128, v[h]);
  }
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s = adjacent(sum(v[0])) + adjacent(sum(v[1]));
  float ss = adjacent(sq(v[0])) + adjacent(sq(v[1]));
  for (int o = 16; o > 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  __shared__ float2 red[NGRP][3];
  if (!lane) red[grp][warp] = make_float2(s, ss);
  __syncwarp();
  asm volatile("barrier.cta.sync %0, 96;\n" :: "r"(grp + 1) : "memory");
  float mean = (red[grp][0].x + red[grp][1].x + red[grp][2].x) * (1.f / 768.f);
  float inv = rsqrtf(fmaxf((red[grp][0].y + red[grp][1].y + red[grp][2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if constexpr (E8) {
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[1][h])[j])
                        : sigmH(__half2float(reinterpret_cast<const half*>(&cond[1][h])[j]));
        float sh = __half2float(reinterpret_cast<const half*>(&cond[2][h])[j]);
        ov[j] = (scv * norm + sh) * e8;
      }
      const __nv_fp8x2_e4m3 e0(make_float2(ov[0], ov[1])), e1(make_float2(ov[2], ov[3]));
      const uint32_t packed4 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) |
                               ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) = packed4;
    } else {
      uint2 packed;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        float scv = RAW ? __half2float(reinterpret_cast<const half*>(&cond[1][h])[j])
                        : sigmH(__half2float(reinterpret_cast<const half*>(&cond[1][h])[j]));
        float sh = __half2float(reinterpret_cast<const half*>(&cond[2][h])[j]);
        reinterpret_cast<half*>(&packed)[j] = __float2half(scv * norm + sh);
      }
      *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
    }
  }
}

// 1-warp-per-sample (32 thr = 24 elems/lane, 0 B SMEM, 0 CTA barriers) byte-exact bundled GAA (OPUS ec865ecc):
// Uses 3 virtual warps (j=0..2 over v[2j], v[2j+1]) + level-by-level XOR 16,8,4,2 to match
// gatedAddAdaLnBundledK bit-for-bit, with all 6 scale/shift loads hoisted before PDL_WAIT.
template <bool RAW, int K_TOK, bool E8 = false, bool PRE_ALL = true, bool ACT16 = false, int ADROP = 0>
__global__ void __launch_bounds__(K_TOK * 160, (K_TOK == 2) ? 2 : 4)
gatedAddAdaLnW32K(float* __restrict__ act, const half* y, const half* gate, int ldg,
                  const half* scale, const half* shift, int lds, half* out, int period,
                  float e8 = 0.f, uint64_t aProp = 0) {
  auto ldActBf = [&](size_t off) -> uint2 {
    const uint2* ptr = reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(act) + off);
    uint2 u;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(u.x), "=r"(u.y) : "l"(ptr) : "memory");
    return u;
  };
  auto ldActF4 = [&](size_t off) -> float4 {
    const float* ptr = act + off;
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr) : "memory");
    return r;
  };
  auto stAct4 = [&](size_t off, float4 r) {
    uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
    if constexpr (ACT16) {
      uint2 u;
      u.x = cvtBf16x2(r.y, r.x);
      u.y = cvtBf16x2(r.w, r.z);
      uint2* ptr = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(act) + off);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;\n"
                   :: "l"(ptr), "r"(u.x), "r"(u.y), "l"(aPol) : "memory");
#else
      *ptr = u;
#endif
    } else {
      float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<float4*>(ptr) = r;
#endif
    }
  };
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tokOff = (K_TOK == 1) ? 0 : (warp >= 5 ? 1 : 0);
  const int sample = (K_TOK == 1) ? warp : (warp - tokOff * 5);
  const size_t token = (size_t)blockIdx.x * (size_t)K_TOK + (size_t)tokOff;
  const bool inBounds = (K_TOK == 1) || (token < (size_t)period);
  const unsigned c0 = (unsigned)(lane * 4);
  const unsigned base = ((unsigned)sample * (unsigned)period + (unsigned)token) * 768u + c0;
  float4 v[ACT16 ? 1 : 6];
  uint2 vRaw[ACT16 ? 6 : 1];
  uint2 gCond[6], scCond[6], shCond[6];
  if (inBounds) {
#pragma unroll
    for (int h = 0; h < 6; ++h) {
      if constexpr (ACT16) vRaw[h] = ldActBf((size_t)base + h * 128);
      else                 v[h]    = ldActF4((size_t)base + h * 128);
      gCond[h] = __ldca(reinterpret_cast<const uint2*>(gate + token * (unsigned)ldg + c0 + h * 128));
      if constexpr (PRE_ALL) {
        scCond[h] = __ldca(reinterpret_cast<const uint2*>(scale + token * (unsigned)lds + c0 + h * 128));
        shCond[h] = __ldca(reinterpret_cast<const uint2*>(shift + token * (unsigned)lds + c0 + h * 128));
      }
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (!inBounds) return;
  uint2 upd[6];
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    upd[h] = *reinterpret_cast<const uint2*>(y + base + h * 128);
    if constexpr (!PRE_ALL) {
      scCond[h] = __ldca(reinterpret_cast<const uint2*>(scale + token * (unsigned)lds + c0 + h * 128));
      shCond[h] = __ldca(reinterpret_cast<const uint2*>(shift + token * (unsigned)lds + c0 + h * 128));
    }
  }
  float4 vu[6];
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    float4 cur = ACT16 ? affn90::bf2f4(vRaw[h]) : v[ACT16 ? 0 : h];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sgv = RAW ? sigm(__half2float(reinterpret_cast<const half*>(&gCond[h])[j]))
                            : sigmH(__half2float(reinterpret_cast<const half*>(&gCond[h])[j]));
      reinterpret_cast<float*>(&cur)[j] += __half2float(reinterpret_cast<const half*>(&upd[h])[j]) * sgv;
    }
    stAct4((size_t)base + h * 128, cur);
    vu[h] = cur;
  }
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum4 = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq4 = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s[3], ss[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    s[j]  = adjacent(sum4(vu[2 * j])) + adjacent(sum4(vu[2 * j + 1]));
    ss[j] = adjacent(sq4(vu[2 * j]))  + adjacent(sq4(vu[2 * j + 1]));
  }
#pragma unroll
  for (int o = 16; o > 1; o >>= 1) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      s[j]  += __shfl_xor_sync(~0u, s[j], o);
      ss[j] += __shfl_xor_sync(~0u, ss[j], o);
    }
  }
  const float mean = ((s[0] + s[1]) + s[2]) * (1.f / 768.f);
  const float inv = rsqrtf(fmaxf(((ss[0] + ss[1]) + ss[2]) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
  for (int h = 0; h < 6; ++h) {
    if constexpr (E8) {
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float norm = (reinterpret_cast<float*>(&vu[h])[j] - mean) * inv;
        const float scv = RAW ? __half2float(reinterpret_cast<const half*>(&scCond[h])[j])
                              : sigmH(__half2float(reinterpret_cast<const half*>(&scCond[h])[j]));
        const float sh = __half2float(reinterpret_cast<const half*>(&shCond[h])[j]);
        ov[j] = (scv * norm + sh) * e8;
      }
      const __nv_fp8x2_e4m3 e0(make_float2(ov[0], ov[1])), e1(make_float2(ov[2], ov[3]));
      const uint32_t packed4 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) |
                               ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) = packed4;
    } else {
      uint2 packed;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float norm = (reinterpret_cast<float*>(&vu[h])[j] - mean) * inv;
        const float scv = RAW ? __half2float(reinterpret_cast<const half*>(&scCond[h])[j])
                              : sigmH(__half2float(reinterpret_cast<const half*>(&scCond[h])[j]));
        const float sh = __half2float(reinterpret_cast<const half*>(&shCond[h])[j]);
        reinterpret_cast<half*>(&packed)[j] = __float2half(scv * norm + sh);
      }
      if constexpr (ADROP > 0) {
        constexpr uint32_t kHalf = ((1u << (ADROP - 1)) - 1u) * 0x00010001u;
        constexpr uint32_t kMask = (~((1u << ADROP) - 1u) & 0xffffu) * 0x00010001u;
        const __half2 lim = __float2half2_rn(64512.f);
        auto r2 = [&](uint32_t u) -> uint32_t {
          const __half2 hv = *reinterpret_cast<const __half2*>(&u);
          const uint32_t r = (u + kHalf + ((u >> ADROP) & 0x00010001u)) & kMask;
          return __hblt2(__habs2(hv), lim) ? r : u;
        };
        packed.x = r2(packed.x); packed.y = r2(packed.y);
      }
      *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
    }
  }
}

// gatedAddAdaLnVecK's bytes (the gate by sigm) with a token's five samples in one block, a warp each (the shape of WARP's gatedAddAdaLnW32K V8 on
// opus-55-opt-h100): a lane has eight neighbouring channels of three groups, and everything an earlier kernel wrote is read before
// the wait, so only the projection's output is left to load after it. MODE 0: f16 out. 1: e4m3 at e8. 2: e4m3 at a scale a row.
template <int MODE>
__global__ void __launch_bounds__(160, 5)
gatedAddAdaLnW8K(__nv_bfloat16* __restrict__ act, const half* y, const half* gate, int ldg, const half* scale, const half* shift, int lds,
                 half* out, int period, float e8, uint64_t aProp, uint8_t* __restrict__ dual8, float* __restrict__ dualSc) {
  constexpr bool RAW = false;                      // (ADA_EPS)
  uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
  { const ulonglong2 dtOff = *reinterpret_cast<const ulonglong2*>(LF_DT_OFF);
    scale += dtOff.x; shift += dtOff.x; gate += dtOff.y; }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t token = blockIdx.x;
  const unsigned c0 = (unsigned)(lane * 8), row = (unsigned)warp * (unsigned)period + (unsigned)token, base = row * 768u + c0;
  uint4 aRaw[3], gC[3], scC[3], shC[3], upd[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
    const uint4* ap = reinterpret_cast<const uint4*>(act + base + h * 256);
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(aRaw[h].x), "=r"(aRaw[h].y), "=r"(aRaw[h].z), "=r"(aRaw[h].w) : "l"(ap) : "memory");
    gC[h]  = __ldca(reinterpret_cast<const uint4*>(gate + token * (unsigned)ldg + c0 + h * 256));
    scC[h] = __ldca(reinterpret_cast<const uint4*>(scale + token * (unsigned)lds + c0 + h * 256));
    shC[h] = __ldca(reinterpret_cast<const uint4*>(shift + token * (unsigned)lds + c0 + h * 256));
  }
  PDL_WAIT();
  PDL_TRIGGER();
#pragma unroll
  for (int h = 0; h < 3; ++h) upd[h] = *reinterpret_cast<const uint4*>(y + base + h * 256);
  auto hf = [](const uint4& u, int j) -> float { return __half2float(reinterpret_cast<const half*>(&u)[j]); };
  float v[3][8], s[3], ss[3];
#pragma unroll
  for (int h = 0; h < 3; ++h) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[h][j] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&aRaw[h])[j]);
      const float sgv = sigm(hf(gC[h], j));
      v[h][j] += hf(upd[h], j) * sgv;
    }
    uint4 st;
    st.x = cvtBf16x2(v[h][1], v[h][0]); st.y = cvtBf16x2(v[h][3], v[h][2]);
    st.z = cvtBf16x2(v[h][5], v[h][4]); st.w = cvtBf16x2(v[h][7], v[h][6]);
    uint4* ap = reinterpret_cast<uint4*>(act + base + h * 256);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n" :: "l"(ap), "r"(st.x), "r"(st.y), "r"(st.z), "r"(st.w), "l"(aPol) : "memory");
#else
    *ap = st;
#endif
    const float* q = v[h];
    s[h] = (q[0] + q[1] + q[2] + q[3]) + (q[4] + q[5] + q[6] + q[7]);
    ss[h] = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) + (q[4] * q[4] + q[5] * q[5] + q[6] * q[6] + q[7] * q[7]);
  }
  // (the sums in SamplesK's order: its lane pairs hold eight channels, its two halves of a warp's 256 are lanes 16 apart here)
#pragma unroll
  for (int o = 16; o; o >>= 1) {
#pragma unroll
    for (int h = 0; h < 3; ++h) { s[h] += __shfl_xor_sync(~0u, s[h], o); ss[h] += __shfl_xor_sync(~0u, ss[h], o); }
  }
  const float mean = (s[0] + s[1] + s[2]) * (1.f / 768.f);
  const float inv = rsqrtf(fmaxf((ss[0] + ss[1] + ss[2]) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
  uint32_t mxU = 0u;
#pragma unroll
  for (int h = 0; h < 3; ++h) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float norm = (v[h][j] - mean) * inv, scv = sigmH(hf(scC[h], j)), sh = hf(shC[h], j);
      if constexpr (MODE == 1) v[h][j] = (scv * norm + sh) * e8;
      else                     v[h][j] = scv * norm + sh;
      if constexpr (MODE == 2) mxU = max(mxU, __float_as_uint(v[h][j]) & 0x7fffffffu);
    }
    if (MODE == 0 || (MODE == 2 && out)) {
      uint4 pk;
#pragma unroll
      for (int j = 0; j < 8; ++j) reinterpret_cast<half*>(&pk)[j] = __float2half(v[h][j]);
      *reinterpret_cast<uint4*>(out + base + h * 256) = pk;
    }
  }
  if constexpr (MODE == 1 || MODE == 2) {
    float sc = 1.f;
    if constexpr (MODE == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      mxU = __reduce_max_sync(~0u, mxU);
#endif
      const float rowMax = __uint_as_float(mxU);
      sc = (mxU >= 0x7f800000u) ? NAN : ((rowMax > 1e-6f) ? (416.f / rowMax) : 1.f);
      if (lane == 0) dualSc[row] = 1.f / sc;
    }
    uint8_t* o8 = MODE == 2 ? dual8 : reinterpret_cast<uint8_t*>(out);
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      uint2 w;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float* f = v[h] + 4 * q;
        const __nv_fp8x2_e4m3 e0(MODE == 2 ? make_float2(f[0] * sc, f[1] * sc) : make_float2(f[0], f[1]));
        const __nv_fp8x2_e4m3 e1(MODE == 2 ? make_float2(f[2] * sc, f[3] * sc) : make_float2(f[2], f[3]));
        (q ? w.y : w.x) = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      }
      *reinterpret_cast<uint2*>(o8 + base + h * 256) = w;
    }
  }
}

// Token-grid form of gatedAddAdaLnSamplesK (OPUS 691a3e5; AF3_GAA_TOK=0/1/2/3, AF3_GAA_CARVE=0/1):
// One 96-thread CTA per token handles all 5 samples, halving register footprint so downstream GEMM fits beside it under PDL.
template <bool RAW, bool E8, bool ACT16 = false, bool DUAL_Q8 = false, bool A2 = false>
__global__ void __launch_bounds__(96)
gatedAddAdaLnTokK(float* __restrict__ act, const half* y, const half* gate, int ldg,
                  const half* scale, const half* shift, int lds, half* out, int period, float e8, uint64_t aProp = 0,
                  uint8_t* __restrict__ dual8 = nullptr, float* __restrict__ dualSc = nullptr) {
  constexpr int NS = 5;
  auto ldActBf = [&](size_t off) -> uint2 {
    const uint2* ptr = reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(act) + off);
    uint2 u;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];\n" : "=r"(u.x), "=r"(u.y) : "l"(ptr) : "memory");
    return u;
  };
  auto ldActF4 = [&](size_t off) -> float4 {
    const float* ptr = act + off;
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr) : "memory");
    return r;
  };
  auto stAct4 = [&](size_t off, float4 r) {
    uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
    if constexpr (ACT16) {
      uint2 u;
      u.x = cvtBf16x2(r.y, r.x);
      u.y = cvtBf16x2(r.w, r.z);
      uint2* ptr = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(act) + off);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;\n"
                   :: "l"(ptr), "r"(u.x), "r"(u.y), "l"(aPol) : "memory");
#else
      *ptr = u;
#endif
    } else {
      float* ptr = act + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<float4*>(ptr) = r;
#endif
    }
  };
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; if (gate) gate += oR; } }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c = warp * 256 + lane * 4;
  const size_t token = blockIdx.x;
  float4 v[ACT16 ? 1 : NS][ACT16 ? 1 : 2];
  uint2 vRaw[ACT16 ? NS : 1][ACT16 ? 2 : 1];
  uint2 gRaw[2], scRaw[2], shRaw[2];
  const __half2 e8h2 = (A2 && E8) ? __float2half2_rn(e8) : __float2half2_rn(1.f);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = c + h * 128;
    gRaw[h]  = __ldg(reinterpret_cast<const uint2*>(gate  + token * ldg + col));
    scRaw[h] = __ldg(reinterpret_cast<const uint2*>(scale + token * lds + col));
    shRaw[h] = __ldg(reinterpret_cast<const uint2*>(shift + token * lds + col));
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const size_t off = ((size_t)sm * period + token) * 768 + c + h * 128;
      if constexpr (ACT16) vRaw[sm][h] = ldActBf(off);
      else                 v[sm][h]    = ldActF4(off);
    }
    if constexpr (A2 && !RAW) {
      gRaw[h].x  = gaaSigmH2(gRaw[h].x);  gRaw[h].y  = gaaSigmH2(gRaw[h].y);
      scRaw[h].x = gaaSigmH2(scRaw[h].x); scRaw[h].y = gaaSigmH2(scRaw[h].y);
      if constexpr (E8) {
        scRaw[h].x = gaaMulH2(scRaw[h].x, e8h2); scRaw[h].y = gaaMulH2(scRaw[h].y, e8h2);
        shRaw[h].x = gaaMulH2(shRaw[h].x, e8h2); shRaw[h].y = gaaMulH2(shRaw[h].y, e8h2);
      }
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  uint2 upd[NS][2];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
#pragma unroll
    for (int h = 0; h < 2; ++h) { upd[sm][h] = *reinterpret_cast<const uint2*>(y + ((size_t)sm * period + token) * 768 + c + h * 128); }
  }
  if constexpr (A2 && !RAW) {
    uint2 vuH2[NS][2];
    float s[NS], ss[NS];
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      s[sm] = 0.f; ss[sm] = 0.f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float4 cur = ACT16 ? affn90::bf2f4(vRaw[sm][h]) : v[ACT16 ? 0 : sm][ACT16 ? 0 : h];
        const float2 d0 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&upd[sm][h].x), *reinterpret_cast<const __half2*>(&gRaw[h].x)));
        const float2 d1 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&upd[sm][h].y), *reinterpret_cast<const __half2*>(&gRaw[h].y)));
        cur.x += d0.x; cur.y += d0.y; cur.z += d1.x; cur.w += d1.y;
        stAct4(((size_t)sm * period + token) * 768 + c + h * 128, cur);
        const __half2 p0 = __floats2half2_rn(cur.x, cur.y), p1 = __floats2half2_rn(cur.z, cur.w);
        vuH2[sm][h] = make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));
        float hs = cur.x + cur.y + cur.z + cur.w, hq = cur.x * cur.x + cur.y * cur.y + cur.z * cur.z + cur.w * cur.w;
        s[sm] += hs + __shfl_xor_sync(~0u, hs, 1); ss[sm] += hq + __shfl_xor_sync(~0u, hq, 1);
      }
    }
    __shared__ float2 redA2[3][NS];
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      for (int o = 16; o > 1; o >>= 1) { s[sm] += __shfl_xor_sync(~0u, s[sm], o); ss[sm] += __shfl_xor_sync(~0u, ss[sm], o); }
      if (!lane) { redA2[warp][sm] = make_float2(s[sm], ss[sm]); }
    }
    __syncthreads();
    if constexpr (DUAL_Q8 && !E8) {
      __shared__ uint32_t rmxA2[3][NS];
#pragma unroll
      for (int sm = 0; sm < NS; ++sm) {
        const float mean = (redA2[0][sm].x + redA2[1][sm].x + redA2[2][sm].x) * (1.f / 768.f);
        const float inv = rsqrtf(fmaxf((redA2[0][sm].y + redA2[1][sm].y + redA2[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
        const __half2 negMean = __float2half2_rn(-mean), invH2 = __float2half2_rn(inv);
        const size_t base = ((size_t)sm * period + token) * 768 + c;
        uint32_t mxH = 0u;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t o0 = gaaAdaH2(vuH2[sm][h].x, negMean, invH2, scRaw[h].x, shRaw[h].x);
          const uint32_t o1 = gaaAdaH2(vuH2[sm][h].y, negMean, invH2, scRaw[h].y, shRaw[h].y);
          if (out) { *reinterpret_cast<uint2*>(out + base + h * 128) = make_uint2(o0, o1); }
          vuH2[sm][h] = make_uint2(o0, o1);
          mxH = gaaAbsMaxH2(mxH, gaaAbsMaxH2(o0, o1));
        }
        const uint32_t lo = mxH & 0xffffu, hi = mxH >> 16;
        uint32_t mx16 = lo > hi ? lo : hi;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        mx16 = __reduce_max_sync(~0u, mx16);
#else
#pragma unroll
        for (int o = 16; o; o >>= 1) { mx16 = max(mx16, __shfl_xor_sync(~0u, mx16, o)); }
#endif
        if (!lane) rmxA2[warp][sm] = mx16;
      }
      __syncthreads();
#pragma unroll
      for (int sm = 0; sm < NS; ++sm) {
        const uint32_t peak16 = max(max(rmxA2[0][sm], rmxA2[1][sm]), rmxA2[2][sm]);
        const uint16_t p16 = (uint16_t)peak16;
        const float rowMax = __half2float(*reinterpret_cast<const half*>(&p16));
        const float sc = (peak16 >= 0x7c00u) ? NAN : ((rowMax > 1e-6f) ? (416.f / rowMax) : 1.f);
        if (threadIdx.x == 0) dualSc[(size_t)sm * period + token] = 1.f / sc;
        const __half2 scH2 = __float2half2_rn(sc);
        const size_t base = ((size_t)sm * period + token) * 768 + c;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t q0 = gaaMulH2(vuH2[sm][h].x, scH2);
          const uint32_t q1 = gaaMulH2(vuH2[sm][h].y, scH2);
          *reinterpret_cast<uint32_t*>(dual8 + base + h * 128) =
              (uint32_t)gaaPackE8H2(q0) | ((uint32_t)gaaPackE8H2(q1) << 16);
        }
      }
      return;
    }
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const float mean = (redA2[0][sm].x + redA2[1][sm].x + redA2[2][sm].x) * (1.f / 768.f);
      const float inv = rsqrtf(fmaxf((redA2[0][sm].y + redA2[1][sm].y + redA2[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
      const __half2 negMean = __float2half2_rn(-mean), invH2 = __float2half2_rn(inv);
      const size_t base = ((size_t)sm * period + token) * 768 + c;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t o0 = gaaAdaH2(vuH2[sm][h].x, negMean, invH2, scRaw[h].x, shRaw[h].x);
        const uint32_t o1 = gaaAdaH2(vuH2[sm][h].y, negMean, invH2, scRaw[h].y, shRaw[h].y);
        if constexpr (E8) {
          *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) =
              (uint32_t)gaaPackE8H2(o0) | ((uint32_t)gaaPackE8H2(o1) << 16);
        } else {
          *reinterpret_cast<uint2*>(out + base + h * 128) = make_uint2(o0, o1);
        }
      }
    }
    return;
  }
  float preG[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float gv = __half2float(reinterpret_cast<const half*>(&gRaw[h])[j]);
      preG[h][j] = RAW ? sigm(gv) : sigmH(gv);
    }
  }
  float4 vu[NS][2];
  float s[NS], ss[NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    s[sm] = 0.f; ss[sm] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float4 cur = ACT16 ? affn90::bf2f4(vRaw[sm][h]) : v[ACT16 ? 0 : sm][ACT16 ? 0 : h];
      float* vv = reinterpret_cast<float*>(&cur);
#pragma unroll
      for (int j = 0; j < 4; ++j) { vv[j] += __half2float(reinterpret_cast<const half*>(&upd[sm][h])[j]) * preG[h][j]; }
      stAct4(((size_t)sm * period + token) * 768 + c + h * 128, cur);
      vu[sm][h] = cur;
      float hs = vv[0] + vv[1] + vv[2] + vv[3], hq = vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3];
      s[sm] += hs + __shfl_xor_sync(~0u, hs, 1); ss[sm] += hq + __shfl_xor_sync(~0u, hq, 1);
    }
  }
  __shared__ float2 red[3][NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    for (int o = 16; o > 1; o >>= 1) { s[sm] += __shfl_xor_sync(~0u, s[sm], o); ss[sm] += __shfl_xor_sync(~0u, ss[sm], o); }
    if (!lane) { red[warp][sm] = make_float2(s[sm], ss[sm]); }
  }
  __syncthreads();
  float preSc[2][4], preSh[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sv = __half2float(reinterpret_cast<const half*>(&scRaw[h])[j]);
      preSc[h][j] = RAW ? sv : sigmH(sv);
      preSh[h][j] = __half2float(reinterpret_cast<const half*>(&shRaw[h])[j]);
    }
  }
  if constexpr (DUAL_Q8 && !E8) {
    __shared__ uint32_t rmx[3][NS];
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
      const float inv = rsqrtf(fmaxf((red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
      const size_t base = ((size_t)sm * period + token) * 768 + c;
      uint32_t mxU = 0u;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float* vv = reinterpret_cast<const float*>(&vu[sm][h]);
        float ov[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float val = preSc[h][j] * ((vv[j] - mean) * inv) + preSh[h][j];
          ov[j] = val;
          mxU = max(mxU, __float_as_uint(val) & 0x7fffffffu);
        }
        if (out) {
          uint2 packed;
#pragma unroll
          for (int j = 0; j < 4; ++j) reinterpret_cast<half*>(&packed)[j] = __float2half(ov[j]);
          *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
        }
        vu[sm][h] = make_float4(ov[0], ov[1], ov[2], ov[3]);
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      mxU = __reduce_max_sync(~0u, mxU);
#else
#pragma unroll
      for (int o = 16; o; o >>= 1) { mxU = max(mxU, __shfl_xor_sync(~0u, mxU, o)); }
#endif
      if (!lane) rmx[warp][sm] = mxU;
    }
    __syncthreads();
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const uint32_t peak = max(max(rmx[0][sm], rmx[1][sm]), rmx[2][sm]);
      const float rowMax = __uint_as_float(peak);
      const float sc = (peak >= 0x7f800000u) ? NAN : ((rowMax > 1e-6f) ? (416.f / rowMax) : 1.f);
      if (threadIdx.x == 0) dualSc[(size_t)sm * period + token] = 1.f / sc;
      const size_t base = ((size_t)sm * period + token) * 768 + c;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float* vv = reinterpret_cast<const float*>(&vu[sm][h]);
        const __nv_fp8x2_e4m3 e0(make_float2(vv[0] * sc, vv[1] * sc));
        const __nv_fp8x2_e4m3 e1(make_float2(vv[2] * sc, vv[3] * sc));
        *reinterpret_cast<uint32_t*>(dual8 + base + h * 128) =
            (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      }
    }
    return;
  }
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
    const float inv = rsqrtf(fmaxf((red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
    const size_t base = ((size_t)sm * period + token) * 768 + c;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* vv = reinterpret_cast<const float*>(&vu[sm][h]);
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) { ov[j] = preSc[h][j] * ((vv[j] - mean) * inv) + preSh[h][j]; }
      if constexpr (E8) {
        const __nv_fp8x2_e4m3 e0(make_float2(ov[0] * e8, ov[1] * e8)), e1(make_float2(ov[2] * e8, ov[3] * e8));
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) =
            (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      } else {
        uint2 packed;
#pragma unroll
        for (int j = 0; j < 4; ++j) { reinterpret_cast<half*>(&packed)[j] = __float2half(ov[j]); }
        *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
      }
    }
  }
}

#ifndef LF_TOK_SM
#define LF_TOK_SM 1
#endif
// SMEM-staged FP32-act token-grid form of gatedAddAdaLnTokK (ACT16=false):
// Stages 5*2 float4 act tiles (15 KB) + 4 uint2 cond tiles (3 KB) in SMEM (0 bank conflicts, 128-bit STS/LDS)
// to drop REG:96 (6 CTAs/SM) -> REG:64 (10 CTAs/SM) behind persistent GEMMs at L>=1000 (16-bit) / L>=1200 (8-bit).
// 100% SHA-256 bit-exact to gatedAddAdaLnTokK.
template <bool RAW, bool E8, bool DUAL_Q8 = false>
__global__ void __launch_bounds__(96, 10)
gatedAddAdaLnTokSmK(float* __restrict__ act, const half* y, const half* gate, int ldg,
                    const half* scale, const half* shift, int lds, half* out, int period, float e8, uint64_t aProp = 0,
                    uint8_t* __restrict__ dual8 = nullptr, float* __restrict__ dualSc = nullptr) {
  constexpr int NS = 5;
  __shared__ float4 sAct[NS][2][96];
  __shared__ uint2  sCond[4][96];
  __shared__ float2 red[3][NS];
  uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(aProp));
#endif
  auto ldActF4 = [&](size_t off) -> float4 {
    const float* ptr = act + off;
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr) : "memory");
    return r;
  };
  auto stAct4 = [&](size_t off, float4 r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float* ptr = act + off;
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                 :: "l"(ptr), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w), "l"(aPol) : "memory");
#else
    *reinterpret_cast<float4*>(act + off) = r;
#endif
  };
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; if (gate) gate += oR; } }
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c = warp * 256 + lane * 4;
  const size_t token = blockIdx.x;
  float preG[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = c + h * 128;
    const uint2 gRaw = __ldg(reinterpret_cast<const uint2*>(gate + token * ldg + col));
    sCond[h][tid]     = __ldg(reinterpret_cast<const uint2*>(scale + token * lds + col));
    sCond[2 + h][tid] = __ldg(reinterpret_cast<const uint2*>(shift + token * lds + col));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float gv = __half2float(reinterpret_cast<const half*>(&gRaw)[j]);
      preG[h][j] = RAW ? sigm(gv) : sigmH(gv);
    }
  }
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const size_t base = ((size_t)sm * period + token) * 768 + c;
    const float4 a0 = ldActF4(base);
    const float4 a1 = ldActF4(base + 128);
    sAct[sm][0][tid] = a0;
    sAct[sm][1][tid] = a1;
  }
  PDL_WAIT(); PDL_TRIGGER();
  uint2 upd[NS][2];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const size_t base = ((size_t)sm * period + token) * 768 + c;
    upd[sm][0] = *reinterpret_cast<const uint2*>(y + base);
    upd[sm][1] = *reinterpret_cast<const uint2*>(y + base + 128);
  }
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const size_t base = ((size_t)sm * period + token) * 768 + c;
    const uint2 u0 = upd[sm][0], u1 = upd[sm][1];
    float s = 0.f, ss = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint2 u = h ? u1 : u0;
      float4 cur = sAct[sm][h][tid];
      float* vv = reinterpret_cast<float*>(&cur);
#pragma unroll
      for (int j = 0; j < 4; ++j) { vv[j] += __half2float(reinterpret_cast<const half*>(&u)[j]) * preG[h][j]; }
      stAct4(base + h * 128, cur);
      sAct[sm][h][tid] = cur;
      const float hs = vv[0] + vv[1] + vv[2] + vv[3];
      const float hq = vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3];
      s += hs + __shfl_xor_sync(~0u, hs, 1);
      ss += hq + __shfl_xor_sync(~0u, hq, 1);
    }
#pragma unroll
    for (int o = 16; o > 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if (!lane) red[warp][sm] = make_float2(s, ss);
  }
  __syncthreads();
  float preSc[2][4], preSh[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint2 scR = sCond[h][tid], shR = sCond[2 + h][tid];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sv = __half2float(reinterpret_cast<const half*>(&scR)[j]);
      preSc[h][j] = RAW ? sv : sigmH(sv);
      preSh[h][j] = __half2float(reinterpret_cast<const half*>(&shR)[j]);
    }
  }
  if constexpr (DUAL_Q8 && !E8) {
    __shared__ uint32_t rmx[3][NS];
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
      const float inv = rsqrtf(fmaxf((red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
      const size_t base = ((size_t)sm * period + token) * 768 + c;
      uint32_t mxU = 0u;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float4 cur = sAct[sm][h][tid];
        const float* vv = reinterpret_cast<const float*>(&cur);
        float ov[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float val = preSc[h][j] * ((vv[j] - mean) * inv) + preSh[h][j];
          ov[j] = val;
          mxU = max(mxU, __float_as_uint(val) & 0x7fffffffu);
        }
        if (out) {
          uint2 packed;
#pragma unroll
          for (int j = 0; j < 4; ++j) reinterpret_cast<half*>(&packed)[j] = __float2half(ov[j]);
          *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
        }
        sAct[sm][h][tid] = make_float4(ov[0], ov[1], ov[2], ov[3]);
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      mxU = __reduce_max_sync(~0u, mxU);
#else
#pragma unroll
      for (int o = 16; o; o >>= 1) { mxU = max(mxU, __shfl_xor_sync(~0u, mxU, o)); }
#endif
      if (!lane) rmx[warp][sm] = mxU;
    }
    __syncthreads();
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const uint32_t peak = max(max(rmx[0][sm], rmx[1][sm]), rmx[2][sm]);
      const float rowMax = __uint_as_float(peak);
      const float sc = (peak >= 0x7f800000u) ? NAN : ((rowMax > 1e-6f) ? (416.f / rowMax) : 1.f);
      if (tid == 0) dualSc[(size_t)sm * period + token] = 1.f / sc;
      const size_t base = ((size_t)sm * period + token) * 768 + c;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float4 cur = sAct[sm][h][tid];
        const float* vv = reinterpret_cast<const float*>(&cur);
        const __nv_fp8x2_e4m3 e0(make_float2(vv[0] * sc, vv[1] * sc));
        const __nv_fp8x2_e4m3 e1(make_float2(vv[2] * sc, vv[3] * sc));
        *reinterpret_cast<uint32_t*>(dual8 + base + h * 128) =
            (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      }
    }
    return;
  }
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
    const float inv = rsqrtf(fmaxf((red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
    const size_t base = ((size_t)sm * period + token) * 768 + c;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float4 cur = sAct[sm][h][tid];
      const float* vv = reinterpret_cast<const float*>(&cur);
      float ov[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) { ov[j] = preSc[h][j] * ((vv[j] - mean) * inv) + preSh[h][j]; }
      if constexpr (E8) {
        const __nv_fp8x2_e4m3 e0(make_float2(ov[0] * e8, ov[1] * e8)), e1(make_float2(ov[2] * e8, ov[3] * e8));
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + base + h * 128) =
            (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      } else {
        uint2 packed;
#pragma unroll
        for (int j = 0; j < 4; ++j) { reinterpret_cast<half*>(&packed)[j] = __float2half(ov[j]); }
        *reinterpret_cast<uint2*>(out + base + h * 128) = packed;
      }
    }
  }
}

// 8-adjacent-channel token-grid form of gatedAddAdaLnTokK (uint4 half/BF16 loads+stores, uint2 E4M3 stores).
// (SIG: the gate by sigm, as gatedAddAdaLnVecK has it, so its bytes are that kernel's)
// (MX: dual8 and dualSc are mx8diff12's e4m3 and its scales, aProp the overflow flag's address; `out` is not written)
template <bool RAW, bool E8, bool ACT16 = false, bool DUAL_Q8 = false, int ADROP = 0, bool A2 = false, bool SIG = false, int NSV = 5, bool MX = false>
__global__ void __launch_bounds__(96)
gatedAddAdaLnTokW8K(float* __restrict__ act, const half* y, const half* gate, int ldg,
                    const half* scale, const half* shift, int lds, half* out, int period, float e8, uint64_t aProp = 0,
                    uint8_t* __restrict__ dual8 = nullptr, float* __restrict__ dualSc = nullptr) {
  constexpr int NS = NSV;
  auto ldActBf8 = [&](size_t off) -> uint4 {
    const uint4* ptr = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(act) + off);
    uint4 u;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(ptr) : "memory");
    return u;
  };
  auto ldActF4 = [&](size_t off) -> float4 {
    const float* ptr = act + off;
    float4 r;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(ptr) : "memory");
    return r;
  };
  auto stAct8 = [&](size_t off, float4 r0, float4 r1) {
    uint64_t aPol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("createpolicy.cvt.L2.b64 %0, %1;\n" : "=l"(aPol) : "l"(MX ? (uint64_t)0 : aProp));
#endif
    if constexpr (ACT16) {
      uint4 u;
      u.x = cvtBf16x2(r0.y, r0.x);
      u.y = cvtBf16x2(r0.w, r0.z);
      u.z = cvtBf16x2(r1.y, r1.x);
      u.w = cvtBf16x2(r1.w, r1.z);
      uint4* ptr = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(act) + off);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(ptr), "r"(u.x), "r"(u.y), "r"(u.z), "r"(u.w), "l"(aPol) : "memory");
#else
      *ptr = u;
#endif
    } else {
      float* p0 = act + off;
      float* p1 = act + off + 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(p0), "f"(r0.x), "f"(r0.y), "f"(r0.z), "f"(r0.w), "l"(aPol) : "memory");
      asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                   :: "l"(p1), "f"(r1.x), "f"(r1.y), "f"(r1.z), "f"(r1.w), "l"(aPol) : "memory");
#else
      *reinterpret_cast<float4*>(p0) = r0;
      *reinterpret_cast<float4*>(p1) = r1;
#endif
    }
  };
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) { scale += oN; shift += oN; if (gate) gate += oR; } }
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c = warp * 256 + lane * 8;
  const size_t token = blockIdx.x;
  float4 v[ACT16 ? 1 : NS][ACT16 ? 1 : 2];
  uint4 vRaw[ACT16 ? NS : 1];
  uint4 gRaw  = __ldg(reinterpret_cast<const uint4*>(gate  + token * ldg + c));
  uint4 scRaw = __ldg(reinterpret_cast<const uint4*>(scale + token * lds + c));
  uint4 shRaw = __ldg(reinterpret_cast<const uint4*>(shift + token * lds + c));
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const size_t off = ((size_t)sm * period + token) * 768 + c;
    if constexpr (ACT16) vRaw[sm] = ldActBf8(off);
    else { v[sm][0] = ldActF4(off); v[sm][1] = ldActF4(off + 4); }
  }
  if constexpr (A2 && !RAW) {
    gRaw.x  = gaaSigmH2(gRaw.x);  gRaw.y  = gaaSigmH2(gRaw.y);  gRaw.z  = gaaSigmH2(gRaw.z);  gRaw.w  = gaaSigmH2(gRaw.w);
    scRaw.x = gaaSigmH2(scRaw.x); scRaw.y = gaaSigmH2(scRaw.y); scRaw.z = gaaSigmH2(scRaw.z); scRaw.w = gaaSigmH2(scRaw.w);
    if constexpr (E8) {
      const __half2 e8h2 = __float2half2_rn(e8);
      scRaw.x = gaaMulH2(scRaw.x, e8h2); scRaw.y = gaaMulH2(scRaw.y, e8h2); scRaw.z = gaaMulH2(scRaw.z, e8h2); scRaw.w = gaaMulH2(scRaw.w, e8h2);
      shRaw.x = gaaMulH2(shRaw.x, e8h2); shRaw.y = gaaMulH2(shRaw.y, e8h2); shRaw.z = gaaMulH2(shRaw.z, e8h2); shRaw.w = gaaMulH2(shRaw.w, e8h2);
    }
  }
  PDL_WAIT(); PDL_TRIGGER();
  uint4 upd[NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    upd[sm] = *reinterpret_cast<const uint4*>(y + ((size_t)sm * period + token) * 768 + c);
  }
  if constexpr (A2 && !RAW) {
    uint4 vuH2[NS];
    float s[NS], ss[NS];
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      float4 c0 = ACT16 ? affn90::bf2f4(make_uint2(vRaw[sm].x, vRaw[sm].y)) : v[ACT16 ? 0 : sm][0];
      float4 c1 = ACT16 ? affn90::bf2f4(make_uint2(vRaw[sm].z, vRaw[sm].w)) : v[ACT16 ? 0 : sm][1];
      const float2 d0 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&upd[sm].x), *reinterpret_cast<const __half2*>(&gRaw.x)));
      const float2 d1 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&upd[sm].y), *reinterpret_cast<const __half2*>(&gRaw.y)));
      const float2 d2 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&upd[sm].z), *reinterpret_cast<const __half2*>(&gRaw.z)));
      const float2 d3 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&upd[sm].w), *reinterpret_cast<const __half2*>(&gRaw.w)));
      c0.x += d0.x; c0.y += d0.y; c0.z += d1.x; c0.w += d1.y;
      c1.x += d2.x; c1.y += d2.y; c1.z += d3.x; c1.w += d3.y;
      stAct8(((size_t)sm * period + token) * 768 + c, c0, c1);
      const __half2 p0 = __floats2half2_rn(c0.x, c0.y), p1 = __floats2half2_rn(c0.z, c0.w);
      const __half2 p2 = __floats2half2_rn(c1.x, c1.y), p3 = __floats2half2_rn(c1.z, c1.w);
      vuH2[sm] = make_uint4(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                            *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
      s[sm]  = (c0.x + c0.y + c0.z + c0.w) + (c1.x + c1.y + c1.z + c1.w);
      ss[sm] = (c0.x*c0.x + c0.y*c0.y + c0.z*c0.z + c0.w*c0.w) +
               (c1.x*c1.x + c1.y*c1.y + c1.z*c1.z + c1.w*c1.w);
    }
    __shared__ float2 redW[3][NS];
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
#pragma unroll
      for (int o = 16; o >= 1; o >>= 1) { s[sm] += __shfl_xor_sync(~0u, s[sm], o); ss[sm] += __shfl_xor_sync(~0u, ss[sm], o); }
      if (!lane) redW[warp][sm] = make_float2(s[sm], ss[sm]);
    }
    __syncthreads();
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const float mean = (redW[0][sm].x + redW[1][sm].x + redW[2][sm].x) * (1.f / 768.f);
      const float inv = rsqrtf(fmaxf((redW[0][sm].y + redW[1][sm].y + redW[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
      const __half2 negMean = __float2half2_rn(-mean), invH2 = __float2half2_rn(inv);
      const size_t base = ((size_t)sm * period + token) * 768 + c;
      uint4 packed;
      packed.x = gaaAdaH2(vuH2[sm].x, negMean, invH2, scRaw.x, shRaw.x);
      packed.y = gaaAdaH2(vuH2[sm].y, negMean, invH2, scRaw.y, shRaw.y);
      packed.z = gaaAdaH2(vuH2[sm].z, negMean, invH2, scRaw.z, shRaw.z);
      packed.w = gaaAdaH2(vuH2[sm].w, negMean, invH2, scRaw.w, shRaw.w);
      if constexpr (E8) {
        uint2 w8;
        w8.x = (uint32_t)gaaPackE8H2(packed.x) | ((uint32_t)gaaPackE8H2(packed.y) << 16);
        w8.y = (uint32_t)gaaPackE8H2(packed.z) | ((uint32_t)gaaPackE8H2(packed.w) << 16);
        *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base) = w8;
      } else {
        if constexpr (ADROP > 0) {
          constexpr uint32_t kHalf = ((1u << (ADROP - 1)) - 1u) * 0x00010001u;
          constexpr uint32_t kMask = (~((1u << ADROP) - 1u) & 0xffffu) * 0x00010001u;
          const __half2 lim = __float2half2_rn(64512.f);
          auto r2 = [&](uint32_t u) -> uint32_t {
            const __half2 h = *reinterpret_cast<const __half2*>(&u);
            const uint32_t r = (u + kHalf + ((u >> ADROP) & 0x00010001u)) & kMask;
            return __hblt2(__habs2(h), lim) ? r : u;
          };
          packed.x = r2(packed.x); packed.y = r2(packed.y); packed.z = r2(packed.z); packed.w = r2(packed.w);
        }
        *reinterpret_cast<uint4*>(out + base) = packed;
      }
    }
    return;
  }
  float preG[8];
  const half* gh = reinterpret_cast<const half*>(&gRaw);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float gv = __half2float(gh[j]);
    preG[j] = RAW || SIG ? sigm(gv) : sigmH(gv);
  }
  float4 vu[NS][2];
  float s[NS], ss[NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    float4 c0 = ACT16 ? affn90::bf2f4(make_uint2(vRaw[sm].x, vRaw[sm].y)) : v[ACT16 ? 0 : sm][0];
    float4 c1 = ACT16 ? affn90::bf2f4(make_uint2(vRaw[sm].z, vRaw[sm].w)) : v[ACT16 ? 0 : sm][1];
    const half* uh = reinterpret_cast<const half*>(&upd[sm]);
    float* p0 = reinterpret_cast<float*>(&c0);
    float* p1 = reinterpret_cast<float*>(&c1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p0[j] += __half2float(uh[j]) * preG[j];
      p1[j] += __half2float(uh[j + 4]) * preG[j + 4];
    }
    stAct8(((size_t)sm * period + token) * 768 + c, c0, c1);
    vu[sm][0] = c0; vu[sm][1] = c1;
    s[sm]  = (p0[0] + p0[1] + p0[2] + p0[3]) + (p1[0] + p1[1] + p1[2] + p1[3]);
    ss[sm] = (p0[0]*p0[0] + p0[1]*p0[1] + p0[2]*p0[2] + p0[3]*p0[3]) +
             (p1[0]*p1[0] + p1[1]*p1[1] + p1[2]*p1[2] + p1[3]*p1[3]);
  }
  __shared__ float2 red[3][NS];
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) { s[sm] += __shfl_xor_sync(~0u, s[sm], o); ss[sm] += __shfl_xor_sync(~0u, ss[sm], o); }
    if (!lane) red[warp][sm] = make_float2(s[sm], ss[sm]);
  }
  __syncthreads();
  float preSc[8], preSh[8];
  const half* sch = reinterpret_cast<const half*>(&scRaw);
  const half* shh = reinterpret_cast<const half*>(&shRaw);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float sv = __half2float(sch[j]);
    preSc[j] = RAW ? sv : sigmH(sv);
    preSh[j] = __half2float(shh[j]);
  }
  if constexpr (DUAL_Q8 && !E8) {
    __shared__ float rmx[3][NS];
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
      const float inv = rsqrtf(fmaxf((red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
      const size_t base = ((size_t)sm * period + token) * 768 + c;
      const float* v0 = reinterpret_cast<const float*>(&vu[sm][0]);
      const float* v1 = reinterpret_cast<const float*>(&vu[sm][1]);
      float o0[4], o1[4];
      float mx = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        o0[j] = preSc[j]     * ((v0[j] - mean) * inv) + preSh[j];
        o1[j] = preSc[j + 4] * ((v1[j] - mean) * inv) + preSh[j + 4];
        mx = fmaxf(mx, fmaxf(fabsf(o0[j]), fabsf(o1[j])));
      }
      if (out) {
        uint4 packed;
        half* ph = reinterpret_cast<half*>(&packed);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ph[j]     = __float2half(o0[j]);
          ph[j + 4] = __float2half(o1[j]);
        }
        *reinterpret_cast<uint4*>(out + base) = packed;
      }
      vu[sm][0] = make_float4(o0[0], o0[1], o0[2], o0[3]);
      vu[sm][1] = make_float4(o1[0], o1[1], o1[2], o1[3]);
#pragma unroll
      for (int o = 16; o >= 1; o >>= 1) { mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o)); }
      if (!lane) rmx[warp][sm] = mx;
    }
    __syncthreads();
#pragma unroll
    for (int sm = 0; sm < NS; ++sm) {
      const float rowMax = fmaxf(fmaxf(rmx[0][sm], rmx[1][sm]), rmx[2][sm]);
      const float sc = (rowMax > 1e-6f) ? (416.f / rowMax) : 1.f;
      if (threadIdx.x == 0) dualSc[(size_t)sm * period + token] = 1.f / sc;
      const size_t base = ((size_t)sm * period + token) * 768 + c;
      const float* v0 = reinterpret_cast<const float*>(&vu[sm][0]);
      const float* v1 = reinterpret_cast<const float*>(&vu[sm][1]);
      const __nv_fp8x2_e4m3 e0(make_float2(v0[0] * sc, v0[1] * sc));
      const __nv_fp8x2_e4m3 e1(make_float2(v0[2] * sc, v0[3] * sc));
      const __nv_fp8x2_e4m3 e2(make_float2(v1[0] * sc, v1[1] * sc));
      const __nv_fp8x2_e4m3 e3(make_float2(v1[2] * sc, v1[3] * sc));
      uint2 w8;
      w8.x = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      w8.y = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e3)) << 16);
      *reinterpret_cast<uint2*>(dual8 + base) = w8;
    }
    return;
  }
#pragma unroll
  for (int sm = 0; sm < NS; ++sm) {
    const float mean = (red[0][sm].x + red[1][sm].x + red[2][sm].x) * (1.f / 768.f);
    const float inv = rsqrtf(fmaxf((red[0][sm].y + red[1][sm].y + red[2][sm].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
    const size_t base = ((size_t)sm * period + token) * 768 + c;
    const float* v0 = reinterpret_cast<const float*>(&vu[sm][0]);
    const float* v1 = reinterpret_cast<const float*>(&vu[sm][1]);
    float o0[4], o1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      o0[j] = preSc[j]     * ((v0[j] - mean) * inv) + preSh[j];
      o1[j] = preSc[j + 4] * ((v1[j] - mean) * inv) + preSh[j + 4];
    }
    if constexpr (E8) {
      const __nv_fp8x2_e4m3 e0(make_float2(o0[0] * e8, o0[1] * e8));
      const __nv_fp8x2_e4m3 e1(make_float2(o0[2] * e8, o0[3] * e8));
      const __nv_fp8x2_e4m3 e2(make_float2(o1[0] * e8, o1[1] * e8));
      const __nv_fp8x2_e4m3 e3(make_float2(o1[2] * e8, o1[3] * e8));
      uint2 w8;
      w8.x = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e1)) << 16);
      w8.y = (uint32_t)(*reinterpret_cast<const uint16_t*>(&e2)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&e3)) << 16);
      *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + base) = w8;
    } else {
      uint4 packed;
      half* ph = reinterpret_cast<half*>(&packed);
#pragma unroll
      for (int j = 0; j < 4; ++j) { ph[j] = __float2half(o0[j]); ph[j + 4] = __float2half(o1[j]); }
      if constexpr (ADROP > 0) {
        constexpr uint32_t kHalf = ((1u << (ADROP - 1)) - 1u) * 0x00010001u;
        constexpr uint32_t kMask = (~((1u << ADROP) - 1u) & 0xffffu) * 0x00010001u;
        const __half2 lim = __float2half2_rn(64512.f);
        auto r2 = [&](uint32_t u) -> uint32_t {
          const __half2 h = *reinterpret_cast<const __half2*>(&u);
          const uint32_t r = (u + kHalf + ((u >> ADROP) & 0x00010001u)) & kMask;
          return __hblt2(__habs2(h), lim) ? r : u;
        };
        packed.x = r2(packed.x); packed.y = r2(packed.y); packed.z = r2(packed.z); packed.w = r2(packed.w);
      }
      if constexpr (MX) adaMxPut(packed, dual8, reinterpret_cast<uint32_t*>(dualSc), (size_t)sm * period + token, c, (NS * period + 127) & ~127, reinterpret_cast<unsigned*>(aProp));
      else *reinterpret_cast<uint4*>(out + base) = packed;
    }
  }
  if constexpr (MX) adaMxPad(reinterpret_cast<uint32_t*>(dualSc), NS * period, (NS * period + 127) & ~127);
}

#include "pairmega90.cuh"
inline LF_TLS float ADALN_E8B = 0.f;       // (set around a call: the 768-wide f16 form writes `out2` e4m3 at this scale)
inline LF_TLS float ADALN_E8 = 0.f;        // (set around a call: the 768-wide f16 form writes `out` e4m3 at this scale)
inline LF_TLS uint8_t* ADALN_DUAL8 = nullptr; // (set around a call: also writes per-row scaled e4m3 copy of `out` + row scales)
inline LF_TLS float* ADALN_DUALSC = nullptr;
inline LF_TLS bool ADALN_DUAL_DONE = false;
struct AdaMx { uint8_t* q8 = nullptr; uint32_t* sf = nullptr; unsigned* ovf = nullptr; bool done = false; };
inline LF_TLS AdaMx ADALN_MX;              // (set around a call: MXFP8 in place of `out`; done: the call wrote it, and `out` holds nothing)
inline LF_TLS __nv_bfloat16* ADALN_ACT_BF = nullptr;      // (set around a call: read/write BF16 evolving residual act)
inline LF_TLS __nv_bfloat16* ADALN_ACT_BF_INIT = nullptr; // (set on b==0 y==nullptr: seed BF16 residual act from FP32 act)
// Adjacent CTAs process the same token across samples, reusing its conditioning in cache.
// Each warp covers 256 channels. Each load spans 128 consecutive channels so the FP32
// residual uses full sectors on both reads and writes.
template <bool RAW, bool Dual>
__global__ void __launch_bounds__(96)
gatedAddAdaLnSamples80K(float* __restrict__ act, const half* y, const half* gate, int ldg,
                      const half* scale, const half* shift, int lds, half* out, int period,
                      const half* scale2, const half* shift2, half* out2, const half* y2, const half* gate2) {
  // (this step's rows of the conditioning precomputed for every level, as gatedAddAdaLnVecK takes them)
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    scale += oN; shift += oN; gate += oR;
    if constexpr (Dual) { scale2 += oN; shift2 += oN; gate2 += oR; } }
  constexpr int B = Dual ? 2 : 1;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c = warp * 256 + lane * 4;
  const size_t token = blockIdx.y, base = (blockIdx.x * (size_t)period + token) * 768 + c;
  float4 v[2];
  uint2 update[B][2], cond[B][3][2];
  // (the residual stream marked evict-last in L2: 5 x tokens x 768 f32, 8 MB at 522 tokens, read and written once a block
  // between the denoiser's GEMMs, whose weights would otherwise push it out - AlphaFold 3's diffusion -0.9% at 261 tokens
  // and 522 on an A100, byte-identical; the H100 branches' e3d485e9. sm_80 instructions: a T4 takes plain accesses.)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t keep;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(keep));
#endif
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v[h].x), "=f"(v[h].y), "=f"(v[h].z), "=f"(v[h].w) : "l"(act + base + h * 128), "l"(keep));
#else
    v[h] = *reinterpret_cast<const float4*>(act + base + h * 128);
#endif
#pragma unroll
    for (int b = 0; b < B; ++b) {
      update[b][h] = *reinterpret_cast<const uint2*>((b ? y2 : y) + base + h * 128);
      const int col = c + h * 128;
      cond[b][0][h] = *reinterpret_cast<const uint2*>((b ? gate2 : gate) + token * ldg + col);
      cond[b][1][h] = *reinterpret_cast<const uint2*>((b ? scale2 : scale) + token * lds + col);
      cond[b][2][h] = *reinterpret_cast<const uint2*>((b ? shift2 : shift) + token * lds + col);
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float g = __half2float(reinterpret_cast<const half*>(&cond[b][0][h])[j]);
        reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&update[b][h])[j]) * sigm(g);
      }
    }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(act + base + h * 128), "f"(v[h].x), "f"(v[h].y), "f"(v[h].z), "f"(v[h].w), "l"(keep) : "memory");
#else
    *reinterpret_cast<float4*>(act + base + h * 128) = v[h];
#endif
  }
  // Reconstruct the original groups of eight before combining halves (old XOR 16).
  // Adjacent lanes now hold identical partials, so the remaining XORs stop at 2.
  auto adjacent = [](float x) { return x + __shfl_xor_sync(~0u, x, 1); };
  auto sum = [](float4 x) { return x.x + x.y + x.z + x.w; };
  auto sq = [](float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; };
  float s = adjacent(sum(v[0])) + adjacent(sum(v[1]));
  float ss = adjacent(sq(v[0])) + adjacent(sq(v[1]));
  for (int o = 16; o > 1; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  __shared__ float2 red[3];
  if (!lane) red[warp] = make_float2(s, ss);
  __syncthreads();
  float mean = (red[0].x + red[1].x + red[2].x) * (1.f / 768.f);
  float inv = rsqrtf(fmaxf((red[0].y + red[1].y + red[2].y) * (1.f / 768.f) - mean * mean, 0.f) + ADA_EPS);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      uint2 packed;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        float sc = __half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j]);
        float sh = __half2float(reinterpret_cast<const half*>(&cond[b][2][h])[j]);
        reinterpret_cast<half*>(&packed)[j] = __float2half((RAW ? sc : sigmH(sc)) * norm + sh);
      }
      *reinterpret_cast<uint2*>((b ? out2 : out) + base + h * 128) = packed;
    }
  }
}

inline LF_TLS int8_t *ADALN_I8_OUT = nullptr, *ADALN_I8_OUT2 = nullptr;
inline LF_TLS float  *ADALN_I8_SC  = nullptr, *ADALN_I8_SC2  = nullptr;
inline LF_TLS bool    ADALN_I8_DONE = false;
inline LF_TLS bool    ADALN_I8_DUAL_OUT = false;

// Ampere INT8 twin of gatedAddAdaLnSamples80K: preserves exact FP32 act residual (evict_last) and two-pass
// centered-variance LN reduction with exact C=768 division, then fuses per-row dynamic int8 quantization
// (127 / row_absmax) directly into the store (half the write bytes, zero extra quantization launch for QKVg
// b=1..23 and SwiGLU Up). When DUAL_OUT=true (Boltz-2 Hybrid QKVg), writes both half out16 (for exact FP16
// Q,K) and int8 out8/outSc (for INT8 V,G) in one pass.
template <bool RAW, bool Dual, bool DUAL_OUT = false>
__global__ void __launch_bounds__(96)
gatedAddAdaLnSamples80I8K(float* __restrict__ act, const half* y, const half* gate, int ldg,
                          const half* scale, const half* shift, int lds, int8_t* out8, float* outSc, int period,
                          const half* scale2, const half* shift2, int8_t* out8_2, float* outSc_2,
                          const half* y2, const half* gate2, half* out16 = nullptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    scale += oN; shift += oN; gate += oR;
    if constexpr (Dual) { scale2 += oN; shift2 += oN; gate2 += oR; } }
  constexpr int B = Dual ? 2 : 1;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int c = warp * 256 + lane * 4;
  const size_t token = blockIdx.y, row = blockIdx.x * (size_t)period + token, base = row * 768 + c;
  float4 v[2];
  uint2 update[B][2], cond[B][3][2];
  uint64_t keep;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(keep));
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v[h].x), "=f"(v[h].y), "=f"(v[h].z), "=f"(v[h].w) : "l"(act + base + h * 128), "l"(keep));
#pragma unroll
    for (int b = 0; b < B; ++b) {
      update[b][h] = *reinterpret_cast<const uint2*>((b ? y2 : y) + base + h * 128);
      const int col = c + h * 128;
      cond[b][0][h] = *reinterpret_cast<const uint2*>((b ? gate2 : gate) + token * ldg + col);
      cond[b][1][h] = *reinterpret_cast<const uint2*>((b ? scale2 : scale) + token * lds + col);
      cond[b][2][h] = *reinterpret_cast<const uint2*>((b ? shift2 : shift) + token * lds + col);
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float g = __half2float(reinterpret_cast<const half*>(&cond[b][0][h])[j]);
        reinterpret_cast<float*>(&v[h])[j] += __half2float(reinterpret_cast<const half*>(&update[b][h])[j]) * sigm(g);
      }
    }
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(act + base + h * 128), "f"(v[h].x), "f"(v[h].y), "f"(v[h].z), "f"(v[h].w), "l"(keep) : "memory");
  }
  auto sum4 = [](float4 x) { return (x.x + x.y) + (x.z + x.w); };
  float s = sum4(v[0]) + sum4(v[1]);
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float redMean[3], redVar[3];
  __shared__ float redMx[B][3];
  if (!lane) redMean[warp] = s;
  __syncthreads();
  const float mean = __fdiv_rn(redMean[0] + redMean[1] + redMean[2], 768.f);
  auto sqD4 = [mean](float4 x) {
    const float d0 = x.x - mean, d1 = x.y - mean, d2 = x.z - mean, d3 = x.w - mean;
    return (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
  };
  float ss = sqD4(v[0]) + sqD4(v[1]);
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (!lane) redVar[warp] = ss;
  __syncthreads();
  const float varSum = redVar[0] + redVar[1] + redVar[2];
  float inv;
  if (isfinite(varSum)) {
    inv = rsqrtf(__fdiv_rn(varSum, 768.f) + ADA_EPS);
  } else {
    constexpr float S = 0x1p-72f;
    auto sqS4 = [mean](float4 x) {
      const float d0 = (x.x - mean) * S, d1 = (x.y - mean) * S, d2 = (x.z - mean) * S, d3 = (x.w - mean) * S;
      return (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
    };
    float ss2 = sqS4(v[0]) + sqS4(v[1]);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
    if (!lane) redVar[warp] = ss2;
    __syncthreads();
    inv = rsqrtf(__fdiv_rn(redVar[0] + redVar[1] + redVar[2], 768.f)) * S;
  }
  float o[B][2][4];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    float mx = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float norm = (reinterpret_cast<float*>(&v[h])[j] - mean) * inv;
        float sc = __half2float(reinterpret_cast<const half*>(&cond[b][1][h])[j]);
        float sh = __half2float(reinterpret_cast<const half*>(&cond[b][2][h])[j]);
        float val = (RAW ? sc : sigmH(sc)) * norm + sh;
        o[b][h][j] = val;
        mx = fmaxf(mx, fabsf(val));
      }
      if constexpr (DUAL_OUT) {
        if (b == 0 && out16) {
          uint2 packed16;
          packed16.x = diffi8::packH2(o[b][h][0], o[b][h][1]);
          packed16.y = diffi8::packH2(o[b][h][2], o[b][h][3]);
          *reinterpret_cast<uint2*>(out16 + base + h * 128) = packed16;
        }
      }
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (!lane) redMx[b][warp] = mx;
  }
  __syncthreads();
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float rmx = fmaxf(redMx[b][0], fmaxf(redMx[b][1], redMx[b][2]));
    const bool ok = (rmx > 1e-30f && isfinite(rmx));
    const float qSc = ok ? (127.f / rmx) : 0.f;
    if (threadIdx.x == 0) (b ? outSc_2 : outSc)[row] = ok ? (rmx * (1.f / 127.f)) : 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      *reinterpret_cast<uint32_t*>((b ? out8_2 : out8) + base + h * 128) =
          ok ? diffi8::q4f(o[b][h][0], o[b][h][1], o[b][h][2], o[b][h][3], qSc) : 0u;
    }
  }
#else
  (void)act; (void)y; (void)gate; (void)ldg; (void)scale; (void)shift; (void)lds; (void)out8; (void)outSc; (void)period;
  (void)scale2; (void)shift2; (void)out8_2; (void)outSc_2; (void)y2; (void)gate2; (void)out16; __trap();
#endif
}

#if LF_DIFF_I8_SM80 && LF_DIFF_I8_V2
// Universal Ampere fused AdaLN + per-row INT8 quantizer for C=768 covering S=1, b=0 (y==nullptr), and period<195.
// Uses two-pass centered variance + exact C=768 division + ADA_EPS + cold 0x1p-72f retry for extreme finite rows.
// Eliminates quantRowI8K<768> launches and cuts AdaLN output write traffic in half across all sample counts & lengths.
template <bool RAW, bool Dual, bool DUAL_OUT = false>
__global__ void __launch_bounds__(96, 8)
gatedAddAdaLnVec80I8K(float* __restrict__ act, const half* y, const half* gate, int ldg,
                      const half* scale, const half* shift, int lds, int8_t* out8, float* outSc, int period,
                      const half* scale2, const half* shift2, int8_t* out8_2, float* outSc_2,
                      const half* y2, const half* gate2, half* out16 = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  { const unsigned long long oN = LF_DT_OFF[0], oR = LF_DT_OFF[1];
    if (oN | oR) {
      scale += oN; shift += oN; if (gate) gate += oR;
      if constexpr (Dual) { scale2 += oN; shift2 += oN; if (gate2) gate2 += oR; }
    } }
  __shared__ float redMean[3], redVar[3];
  __shared__ float rmx3[Dual ? 2 : 1][3];
  const unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period;
  const int c = threadIdx.x * 8, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float4 x0 = *reinterpret_cast<const float4*>(act + (size_t)r * 768 + c);
  float4 x1 = *reinterpret_cast<const float4*>(act + (size_t)r * 768 + c + 4);
  const uint4 sc8 = __ldg(reinterpret_cast<const uint4*>(scale + (size_t)pr * lds + c));
  const uint4 sh8 = __ldg(reinterpret_cast<const uint4*>(shift + (size_t)pr * lds + c));
  if (y) {
    const uint4 yy8 = __ldg(reinterpret_cast<const uint4*>(y + (size_t)r * 768 + c));
    const uint4 g8  = __ldg(reinterpret_cast<const uint4*>(gate + (size_t)pr * ldg + c));
    const half2* yh = reinterpret_cast<const half2*>(&yy8); const half2* gh = reinterpret_cast<const half2*>(&g8);
    float2 y0 = __half22float2(yh[0]), y1 = __half22float2(yh[1]), y2_ = __half22float2(yh[2]), y3 = __half22float2(yh[3]);
    float2 g0 = __half22float2(gh[0]), g1 = __half22float2(gh[1]), g2_ = __half22float2(gh[2]), g3 = __half22float2(gh[3]);
    x0 = make_float4(x0.x + y0.x * sigm(g0.x), x0.y + y0.y * sigm(g0.y), x0.z + y1.x * sigm(g1.x), x0.w + y1.y * sigm(g1.y));
    x1 = make_float4(x1.x + y2_.x * sigm(g2_.x), x1.y + y2_.y * sigm(g2_.y), x1.z + y3.x * sigm(g3.x), x1.w + y3.y * sigm(g3.y));
    if constexpr (Dual) {
      if (y2) {
        const uint4 yy8b = __ldg(reinterpret_cast<const uint4*>(y2 + (size_t)r * 768 + c));
        const uint4 g8b  = __ldg(reinterpret_cast<const uint4*>(gate2 + (size_t)pr * ldg + c));
        const half2* yhb = reinterpret_cast<const half2*>(&yy8b); const half2* ghb = reinterpret_cast<const half2*>(&g8b);
        float2 yb0 = __half22float2(yhb[0]), yb1 = __half22float2(yhb[1]), yb2 = __half22float2(yhb[2]), yb3 = __half22float2(yhb[3]);
        float2 gb0 = __half22float2(ghb[0]), gb1 = __half22float2(ghb[1]), gb2 = __half22float2(ghb[2]), gb3 = __half22float2(ghb[3]);
        x0.x += yb0.x * sigm(gb0.x); x0.y += yb0.y * sigm(gb0.y); x0.z += yb1.x * sigm(gb1.x); x0.w += yb1.y * sigm(gb1.y);
        x1.x += yb2.x * sigm(gb2.x); x1.y += yb2.y * sigm(gb2.y); x1.z += yb3.x * sigm(gb3.x); x1.w += yb3.y * sigm(gb3.y);
      }
    }
    *reinterpret_cast<float4*>(act + (size_t)r * 768 + c) = x0;
    *reinterpret_cast<float4*>(act + (size_t)r * 768 + c + 4) = x1;
  }
  float s = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (!lane) redMean[warp] = s;
  const half2* sc2 = reinterpret_cast<const half2*>(&sc8); const half2* sh2 = reinterpret_cast<const half2*>(&sh8);
  float2 sc0 = __half22float2(sc2[0]), sc1 = __half22float2(sc2[1]), sc2_ = __half22float2(sc2[2]), sc3 = __half22float2(sc2[3]);
  float2 sh0 = __half22float2(sh2[0]), sh1 = __half22float2(sh2[1]), sh2_ = __half22float2(sh2[2]), sh3 = __half22float2(sh2[3]);
  auto adaH = [](float v) { return RAW ? v : sigmH(v); };
  sc0 = make_float2(adaH(sc0.x), adaH(sc0.y)); sc1 = make_float2(adaH(sc1.x), adaH(sc1.y));
  sc2_ = make_float2(adaH(sc2_.x), adaH(sc2_.y)); sc3 = make_float2(adaH(sc3.x), adaH(sc3.y));
  __syncthreads();
  const float mean = __fdiv_rn(redMean[0] + redMean[1] + redMean[2], 768.f);
  const float d0 = x0.x - mean, d1 = x0.y - mean, d2 = x0.z - mean, d3 = x0.w - mean;
  const float d4 = x1.x - mean, d5 = x1.y - mean, d6 = x1.z - mean, d7 = x1.w - mean;
  float ss = ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) + ((d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7));
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (!lane) redVar[warp] = ss;
  __syncthreads();
  const float varSum = redVar[0] + redVar[1] + redVar[2];
  float inv;
  if (isfinite(varSum)) {
    inv = rsqrtf(__fdiv_rn(varSum, 768.f) + ADA_EPS);
  } else {
    constexpr float S = 0x1p-72f;
    const float e0 = d0 * S, e1 = d1 * S, e2 = d2 * S, e3 = d3 * S;
    const float e4 = d4 * S, e5 = d5 * S, e6 = d6 * S, e7 = d7 * S;
    float ss2 = ((e0 * e0 + e1 * e1) + (e2 * e2 + e3 * e3)) + ((e4 * e4 + e5 * e5) + (e6 * e6 + e7 * e7));
#pragma unroll
    for (int o = 16; o; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
    if (!lane) redVar[warp] = ss2;
    __syncthreads();
    inv = rsqrtf(__fdiv_rn(redVar[0] + redVar[1] + redVar[2], 768.f)) * S;
  }
  const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
  const float n4 = d4 * inv, n5 = d5 * inv, n6 = d6 * inv, n7 = d7 * inv;
  const float v0 = sc0.x * n0 + sh0.x, v1 = sc0.y * n1 + sh0.y, v2 = sc1.x * n2 + sh1.x, v3 = sc1.y * n3 + sh1.y;
  const float v4 = sc2_.x * n4 + sh2_.x, v5 = sc2_.y * n5 + sh2_.y, v6 = sc3.x * n6 + sh3.x, v7 = sc3.y * n7 + sh3.y;
  if constexpr (DUAL_OUT) {
    if (out16) {
      uint4 o8; half2* o2 = reinterpret_cast<half2*>(&o8);
      o2[0] = __floats2half2_rn(v0, v1); o2[1] = __floats2half2_rn(v2, v3);
      o2[2] = __floats2half2_rn(v4, v5); o2[3] = __floats2half2_rn(v6, v7);
      *reinterpret_cast<uint4*>(out16 + (size_t)r * 768 + c) = o8;
    }
  }
  float mx0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                    fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
#pragma unroll
  for (int o = 16; o; o >>= 1) mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
  if (!lane) rmx3[0][warp] = mx0;
  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f, u4 = 0.f, u5 = 0.f, u6 = 0.f, u7 = 0.f;
  if constexpr (Dual) {
    const uint4 sc8b = __ldg(reinterpret_cast<const uint4*>(scale2 + (size_t)pr * lds + c));
    const uint4 sh8b = __ldg(reinterpret_cast<const uint4*>(shift2 + (size_t)pr * lds + c));
    const half2* sc2b = reinterpret_cast<const half2*>(&sc8b); const half2* sh2b = reinterpret_cast<const half2*>(&sh8b);
    float2 sb0 = __half22float2(sc2b[0]), sb1 = __half22float2(sc2b[1]), sb2 = __half22float2(sc2b[2]), sb3 = __half22float2(sc2b[3]);
    float2 hb0 = __half22float2(sh2b[0]), hb1 = __half22float2(sh2b[1]), hb2 = __half22float2(sh2b[2]), hb3 = __half22float2(sh2b[3]);
    u0 = adaH(sb0.x) * n0 + hb0.x; u1 = adaH(sb0.y) * n1 + hb0.y; u2 = adaH(sb1.x) * n2 + hb1.x; u3 = adaH(sb1.y) * n3 + hb1.y;
    u4 = adaH(sb2.x) * n4 + hb2.x; u5 = adaH(sb2.y) * n5 + hb2.y; u6 = adaH(sb3.x) * n6 + hb3.x; u7 = adaH(sb3.y) * n7 + hb3.y;
    float mx1 = fmaxf(fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))),
                      fmaxf(fmaxf(fabsf(u4), fabsf(u5)), fmaxf(fabsf(u6), fabsf(u7))));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
    if (!lane) rmx3[1][warp] = mx1;
  }
  __syncthreads();
  {
    const float rmx = fmaxf(rmx3[0][0], fmaxf(rmx3[0][1], rmx3[0][2]));
    const bool ok = (rmx > 1e-30f && isfinite(rmx));
    const float qSc = ok ? (127.f / rmx) : 0.f;
    if (threadIdx.x == 0) outSc[r] = ok ? (rmx * (1.f / 127.f)) : 0.f;
    *reinterpret_cast<uint2*>(out8 + (size_t)r * 768 + c) =
        ok ? make_uint2(diffi8::q4f(v0, v1, v2, v3, qSc), diffi8::q4f(v4, v5, v6, v7, qSc)) : make_uint2(0u, 0u);
  }
  if constexpr (Dual) {
    const float rmx = fmaxf(rmx3[1][0], fmaxf(rmx3[1][1], rmx3[1][2]));
    const bool ok = (rmx > 1e-30f && isfinite(rmx));
    const float qSc = ok ? (127.f / rmx) : 0.f;
    if (threadIdx.x == 0) outSc_2[r] = ok ? (rmx * (1.f / 127.f)) : 0.f;
    *reinterpret_cast<uint2*>(out8_2 + (size_t)r * 768 + c) =
        ok ? make_uint2(diffi8::q4f(u0, u1, u2, u3, qSc), diffi8::q4f(u4, u5, u6, u7, qSc)) : make_uint2(0u, 0u);
  }
#else
  (void)act; (void)y; (void)gate; (void)ldg; (void)scale; (void)shift; (void)lds; (void)out8; (void)outSc; (void)period;
  (void)scale2; (void)shift2; (void)out8_2; (void)outSc_2; (void)y2; (void)gate2; (void)out16; __trap();
#endif
}
#endif

// (the five samples of a token in one block, written for Hopper with nothing of Hopper's in it: Blackwell too - a B200's diffusion -10 ms of 420 at 400 tokens -
// and Ada where the residual is bf16, which the Ampere form above does not read; with an f32 one that form is 7 to 19 ms a fold ahead there.
// --define=LF_ADA_TOKGRID=0: Hopper alone; 1: not Ada)
#ifndef LF_ADA_TOKGRID
#define LF_ADA_TOKGRID 2
#endif
// sm_121 (GB10, 48 SMs): unlock 5-sample token-grouped gatedAddAdaLn kernels (gatedAddAdaLnW32K / BundledK / TokK /
// SamplesK) that were gated out only by smCount() >= 114. --define=LF_ADA_GB10=0 restores baseline.
#ifndef LF_ADA_GB10
#define LF_ADA_GB10 1
#endif
// sm_120 with fewer than 114 SMs: a token's five samples in one block too, the conditioning read and put through its sigmoids once
// for the five, with gatedAddAdaLnVecK's bytes. --define=LF_ADA_TOK12=0: a row a block
#ifndef LF_ADA_TOK12
#define LF_ADA_TOK12 1
#endif
// Cards that start a kernel early, the residual kept in BF16, fewer than 195 tokens with five samples: gatedAddAdaLnW8K (an A100: level). --define=LF_ADALN_W8=0: a row a block
#ifndef LF_ADALN_W8
#define LF_ADALN_W8 1
#endif
// Two or three samples, as each chain of LF_DT_SPLIT holds: the same kernel on those, so the conditioning is still read once a chain
// and not once a row. Same bytes. RTX PRO 4000, --approx, five samples, the diffusion: 600 tokens -1.9%, 640 -3.4%, 800 to 1,400 level;
// the default mode's f16 output is slower with it. --define=LF_ADA_SPLIT12=0: five samples only
#ifndef LF_ADA_SPLIT12
#define LF_ADA_SPLIT12 1
#endif
inline int adaTokNs(int rows, int period) {
  if (rows == 5 * period) return 5;
  if (!LF_ADA_SPLIT12 || !(ADALN_E8 > 0.f) || period >= 768) return 0;
  return rows == 3 * period ? 3 : rows == 2 * period ? 2 : 0;
}
inline bool adaTokGrid(bool a16) {
  static const int cc = ccOf();
  return hopperKernels() || (LF_ADA_TOKGRID && cc >= 100) || (LF_ADA_TOKGRID > 1 && a16 && cc == 89);
}
// (--approx on an FP8 card that is not a Hopper: the denoiser's query/key/value/gate, up and down projections e4m3 through cuBLASLt, as --fp8 has them
// on a Hopper. L40S, 5,000 rows, us a call: 108 -> 54, 108 -> 54, 60 -> 29. --define=LF_DIFF_E8=0: f16)
#ifndef LF_DIFF_E8
#define LF_DIFF_E8 1
#endif
inline bool diffE8Lt() { return LF_DIFF_E8 && fp8Tensor() && !hopperKernels() && lfmath::allowApprox(); }
// (gate, scale and shift shared by the samples: row r reads row r % period)
template <class TO, class TI>
void gatedAddAdaLn(float* act, const TI* y, const TI* gate, int ldg, const TI* scale, const TI* shift,
                   int lds, TO* out, int rows, int C, int period, bool noRes = false,
                   const TI* scale2 = nullptr, const TI* shift2 = nullptr, TO* out2 = nullptr,
                   const TI* y2 = nullptr, const TI* gate2 = nullptr) {
  if (C % 128 == 0 && C / 4 <= 1024 && ldg % 4 == 0 && lds % 4 == 0) {
    auto launch = [&](auto rawTag, auto act16Tag) {
      constexpr bool R = decltype(rawTag)::value;
      constexpr bool A16 = decltype(act16Tag)::value;
      float* actPtr = A16 ? reinterpret_cast<float*>(ADALN_ACT_BF) : act;
      __nv_bfloat16* bfInit = A16 ? nullptr : ADALN_ACT_BF_INIT;
      if (C == 768) {
        constexpr unsigned th = (std::is_same_v<TO, half> && std::is_same_v<TI, half>) ? 96u : 192u;
        if constexpr (std::is_same_v<TO, half> && std::is_same_v<TI, half>) {
          // (five samples a token on Ampere: the H100A agent's b2da581 as the A100 branch's 6bde9c03 opened it - adjacent blocks
          // the same token's samples, its conditioning read once in cache; 7.34 -> 6.41 us a call, byte-identical)
          if constexpr (!A16)
            if (y && !noRes && (out2 != nullptr) == (y2 != nullptr) && period >= 195 && period <= 65535 && rows == 5 * period && ccMajor() == 8 && !(ADALN_E8 > 0.f)) {
#if LF_DIFF_I8_SM80
              if (ccOf() < 89 && ADALN_I8_OUT && ADALN_I8_SC && (!out2 || (ADALN_I8_OUT2 && ADALN_I8_SC2 && !ADALN_I8_DUAL_OUT))) {
                if (out2)
                  gatedAddAdaLnSamples80I8K<R, true, false><<<dim3(5, period), th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds,
                      ADALN_I8_OUT, ADALN_I8_SC, period, scale2, shift2, ADALN_I8_OUT2, ADALN_I8_SC2, y2, gate2, nullptr);
                else if (LF_DIFF_I8_V2 && ADALN_I8_DUAL_OUT)
                  gatedAddAdaLnSamples80I8K<R, false, true><<<dim3(5, period), th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds,
                      ADALN_I8_OUT, ADALN_I8_SC, period, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out);
                else
                  gatedAddAdaLnSamples80I8K<R, false, false><<<dim3(5, period), th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds,
                      ADALN_I8_OUT, ADALN_I8_SC, period, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
                ADALN_I8_DONE = true;
                return;
              }
#endif
              auto kernel = out2 ? gatedAddAdaLnSamples80K<R, true> : gatedAddAdaLnSamples80K<R, false>;
              kernel<<<dim3(5, period), th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, period,
                                                         scale2, shift2, out2, y2, gate2);
              return;
            }
#if LF_DIFF_I8_SM80 && LF_DIFF_I8_V2
          if constexpr (!A16)
            if (ADALN_I8_OUT && ADALN_I8_SC && !noRes && ccOf() >= 80 && ccOf() < 89 && !(ADALN_E8 > 0.f) &&
                (!y || gate != nullptr) && (!y2 || (y != nullptr && gate2 != nullptr)) && ((ldg | lds) & 7) == 0 &&
                (!out2 || (ADALN_I8_OUT2 && ADALN_I8_SC2 && !ADALN_I8_DUAL_OUT))) {
              const uintptr_t alignBits =
                  reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(scale) | reinterpret_cast<uintptr_t>(shift) |
                  reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(gate) |
                  (out2 ? (reinterpret_cast<uintptr_t>(scale2) | reinterpret_cast<uintptr_t>(shift2) |
                           reinterpret_cast<uintptr_t>(y2) | reinterpret_cast<uintptr_t>(gate2)) : 0u) |
                  (ADALN_I8_DUAL_OUT ? reinterpret_cast<uintptr_t>(out) : 0u);
              const uintptr_t out8Bits = reinterpret_cast<uintptr_t>(ADALN_I8_OUT) | (out2 ? reinterpret_cast<uintptr_t>(ADALN_I8_OUT2) : 0u);
              if ((alignBits & 15u) == 0u && (out8Bits & 7u) == 0u) {
                if (out2)
                  gatedAddAdaLnVec80I8K<R, true, false><<<(unsigned)rows, th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds,
                      ADALN_I8_OUT, ADALN_I8_SC, period, scale2, shift2, ADALN_I8_OUT2, ADALN_I8_SC2, y2, gate2, nullptr);
                else if (ADALN_I8_DUAL_OUT)
                  gatedAddAdaLnVec80I8K<R, false, true><<<(unsigned)rows, th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds,
                      ADALN_I8_OUT, ADALN_I8_SC, period, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out);
                else
                  gatedAddAdaLnVec80I8K<R, false, false><<<(unsigned)rows, th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds,
                      ADALN_I8_OUT, ADALN_I8_SC, period, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
                ADALN_I8_DONE = true;
                return;
              }
            }
#endif
#if LF_ADA_MX12_ON
          // (5 samples, or a chain's 3 or 2: any other count keeps the f16 rows)
          if constexpr (!R && !A16)
            if (ADALN_MX.q8 && y && out && !noRes && !out2 && period >= 128 && period <= 65535 && ccOf() == 120 && tri90::smCount() < 114 &&
                (rows == 5 * period || rows == 3 * period || rows == 2 * period)) {
              auto kernel = rows == 5 * period ? gatedAddAdaLnTokW8K<false, false, false, false, 0, false, true, 5, true>
                          : rows == 3 * period ? gatedAddAdaLnTokW8K<false, false, false, false, 0, false, true, 3, true>
                                               : gatedAddAdaLnTokW8K<false, false, false, false, 0, false, true, 2, true>;
              kernel<<<period, th, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, nullptr, period, 0.f, (uint64_t)ADALN_MX.ovf, ADALN_MX.q8, reinterpret_cast<float*>(ADALN_MX.sf));
              ADALN_MX.done = true;
              return;
            }
#endif
          if constexpr (!R)
            if (LF_ADA_TOK12 && y && out && !noRes && !out2 && period >= 128 && period <= 65535 && adaTokNs(rows, period) && ccOf() == 120 &&
                tri90::smCount() < 114 && !ADALN_DUAL8 && !(ADALN_E8B > 0.f)) {
              const int nsv = adaTokNs(rows, period);
              auto kernel = ADALN_E8 > 0.f ? (nsv == 3 ? gatedAddAdaLnTokW8K<false, true, A16, false, 0, false, true, 3>
                                            : nsv == 2 ? gatedAddAdaLnTokW8K<false, true, A16, false, 0, false, true, 2>
                                                       : gatedAddAdaLnTokW8K<false, true, A16, false, 0, false, true>)
                                           : gatedAddAdaLnTokW8K<false, false, A16, false, 0, false, true>;
              kernel<<<period, th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, 0, nullptr, nullptr);
              return;
            }
          if constexpr (A16 && !R)
            if (LF_ADALN_W8 && ccOf() >= 90 && y && gate && !noRes && !out2 && !y2 && period < 195 && rows == 5 * period &&
                !(ADALN_E8B > 0.f) && ((ldg | lds) & 7) == 0 &&
                ((reinterpret_cast<uintptr_t>(actPtr) | reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(scale) |
                  reinterpret_cast<uintptr_t>(shift) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) {
              using A = cuda::access_property;
              const uint64_t aProp = static_cast<uint64_t>(rows > 1536 ? A{A::persisting{}} : A{});
              auto* bf = reinterpret_cast<__nv_bfloat16*>(actPtr);
              const dim3 g((unsigned)period), b(160);
              if (ADALN_E8 > 0.f) pdlLaunch(gatedAddAdaLnW8K<1>, g, b, 0, bf, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp, (uint8_t*)nullptr, (float*)nullptr);
              else if (ADALN_DUAL8) {
                ADALN_DUAL_DONE = true;
                pdlLaunch(gatedAddAdaLnW8K<2>, g, b, 0, bf, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, ADALN_DUAL8, ADALN_DUALSC);
              } else pdlLaunch(gatedAddAdaLnW8K<0>, g, b, 0, bf, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
              return;
            }
          static const bool adalnS8 = true;
          static const bool pdl8 = true;
          const bool sampleGridOk = y && !noRes && (out2 != nullptr) == (y2 != nullptr) && period >= 195 && period <= 65535 &&
                                    rows == 5 * period && adaTokGrid(A16) &&
                                    (tri90::smCount() >= 114 || (LF_ADA_GB10 && ccOf() == 121));
          if constexpr (!A16) {
            if (ADALN_E8 > 0.f && ADALN_E8B > 0.f && out2) { gatedAddAdaLnVecK<TO, TI, R, 6, true, true><<<rows, th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8, ADALN_E8B); return; }
          }
          if (ADALN_E8 > 0.f) {
            static const bool preCond = true;
            if (sampleGridOk && !out2 && adalnS8 && (!A16 || preCond)) {
              static const int preActEnv = -1;
              const bool preAct = preActEnv >= 0 ? (preActEnv != 0) : ((int)rows <= 64 * tri90::smCount());
              static const int gaaTokEnv = -1;
              const int gaaTok = gaaTokEnv >= 0 ? gaaTokEnv : (period > 448 ? 1 : 0);
              static const int gaaL2 = -1;
              using A = cuda::access_property;
              const uint64_t aProp = static_cast<uint64_t>((gaaL2 > 0 || (gaaL2 < 0 && rows > 1536)) ? A{A::persisting{}} : A{});
              if ((gaaTok & 1) && preCond && preAct && pdl8) {
                if constexpr (A16 && !R) {
                  if (lfmath::allowApprox() && gaaA2On()) {
                    static const bool carve8A2 = [] {
                      if (true)
                        cudaFuncSetAttribute((gatedAddAdaLnTokK<false, true, true, false, true>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                      return true;
                    }();
                    (void)carve8A2;
                    pdlLaunch(gatedAddAdaLnTokK<false, true, true, false, true>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp, (uint8_t*)nullptr, (float*)nullptr);
                    return;
                  }
                }
                if constexpr (!A16) {
                  if (LF_TOK_SM && hopperKernels() && period > 1024) {
                    static const bool carve8Sm = [] {
                      cudaFuncSetAttribute((gatedAddAdaLnTokSmK<R, true, false>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                      return true;
                    }();
                    (void)carve8Sm;
                    pdlLaunch(gatedAddAdaLnTokSmK<R, true, false>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp, (uint8_t*)nullptr, (float*)nullptr);
                    return;
                  }
                }
                static const bool carve8 = [] {
                  if (true)
                    cudaFuncSetAttribute(gatedAddAdaLnTokK<R, true, A16>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                  return true;
                }();
                (void)carve8;
                pdlLaunch(gatedAddAdaLnTokK<R, true, A16>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp, (uint8_t*)nullptr, (float*)nullptr);
                return;
              }
              static const int gaaW32Env = -1;
              const bool gaaW32 = gaaW32Env >= 0 ? (gaaW32Env != 0) : (period >= 384 && period > 2 * tri90::smCount());
              if (gaaW32 && preCond) {
                if (pdl8) pdlLaunch(gatedAddAdaLnW32K<R, 1, true, true, A16>, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                else gatedAddAdaLnW32K<R, 1, true, true, A16><<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                return;
              }
              static const int gaa480Env = -1;
              const int gaa480 = gaa480Env >= 0 ? gaa480Env
                  : ((rows > 1536 && ((period + 1) / 2 <= 2 * tri90::smCount() || period >= 1000)) ? 2
                     : (period <= 300 ? 1 : 0));
              if (gaa480 > 0 && preCond) {
                if (gaa480 >= 2) {
                  auto k960 = preAct ? gatedAddAdaLnBundledK<R, 2, true, true, true, A16> : gatedAddAdaLnBundledK<R, 2, true, true, false, A16>;
                  if (pdl8) pdlLaunch(k960, dim3((unsigned)((period + 1) / 2)), dim3(960), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                  else k960<<<(unsigned)((period + 1) / 2), 960, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                } else {
                  auto k480 = preAct ? gatedAddAdaLnBundledK<R, 1, true, true, true, A16> : gatedAddAdaLnBundledK<R, 1, true, true, false, A16>;
                  if (pdl8) pdlLaunch(k480, dim3((unsigned)period), dim3(480), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                  else k480<<<(unsigned)period, 480, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, ADALN_E8, aProp);
                }
                return;
              }
              if constexpr (A16) {
                auto kernel = preAct ? gatedAddAdaLnSamplesK<R, false, true, true, true, false, true>
                                     : gatedAddAdaLnSamplesK<R, false, true, true, false, false, true>;
                if (pdl8) pdlLaunch(kernel, dim3(5, period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                    scale2, shift2, out2, y2, gate2, ADALN_E8, (uint8_t*)nullptr, (float*)nullptr, aProp);
                else kernel<<<dim3(5, period), th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                    scale2, shift2, out2, y2, gate2, ADALN_E8, (uint8_t*)nullptr, (float*)nullptr, aProp);
              } else {
                auto kernel = preCond ? (preAct ? gatedAddAdaLnSamplesK<R, false, true, true, true>
                                                : gatedAddAdaLnSamplesK<R, false, true, true, false>)
                                      : gatedAddAdaLnSamplesK<R, false, false, true, false>;
                if (pdl8) pdlLaunch(kernel, dim3(5, period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                    scale2, shift2, out2, y2, gate2, ADALN_E8, (uint8_t*)nullptr, (float*)nullptr, aProp);
                else kernel<<<dim3(5, period), th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                    scale2, shift2, out2, y2, gate2, ADALN_E8, (uint8_t*)nullptr, (float*)nullptr, aProp);
              }
              return;
            }
            gatedAddAdaLnVecK<TO, TI, R, 6, true, false, false, A16><<<rows, th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8, 0.f, nullptr, nullptr, bfInit); return;
          }
          if constexpr (!A16) {
            if (ADALN_E8B > 0.f && out2) {
#if LF_RF3_DIFF_TOK
              // Inside half/half branch; sampleGridOk enforces y && y2 && !noRes && rows == 5 * period.
              if (sampleGridOk && !noRes && gate && gate2 && (lds % 8) == 0 && (ldg % 8) == 0) {
                if (ADALN_DUAL8) {
                  ADALN_DUAL_DONE = true;
                  pdlLaunch(gatedAddAdaLnTokDualK<R, true>, dim3((unsigned)period), dim3(96), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, scale2, shift2, out2, y2, gate2, ADALN_E8B, ADALN_DUAL8, ADALN_DUALSC);
                } else {
                  pdlLaunch(gatedAddAdaLnTokDualK<R, false>, dim3((unsigned)period), dim3(96), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, scale2, shift2, out2, y2, gate2, ADALN_E8B, (uint8_t*)nullptr, (float*)nullptr);
                }
                return;
              }
#endif
              if (ADALN_DUAL8) {
                ADALN_DUAL_DONE = true;
                gatedAddAdaLnVecK<TO, TI, R, 6, false, true, true><<<rows, th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8B, 0.f, ADALN_DUAL8, ADALN_DUALSC);
              } else {
                gatedAddAdaLnVecK<TO, TI, R, 6, false, true, false><<<rows, th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, ADALN_E8B, 0.f, nullptr, nullptr);
              }
              return;
            }
          }
          static const bool preCond2 = true;
          if (sampleGridOk && (!fp8Denoiser() || adalnS8) && (!A16 || (preCond2 && !out2)) && (!ADALN_DUAL8 || (!out2 && preCond2))) {
            const bool preCond = preCond2;
            static const int preActEnv = -1;
            const bool preAct = preActEnv >= 0 ? (preActEnv != 0) : ((int)rows <= 64 * tri90::smCount());
            static const int gaaL2 = -1;
            using A = cuda::access_property;
            const uint64_t aProp = static_cast<uint64_t>((gaaL2 > 0 || (gaaL2 < 0 && rows > 1536)) ? A{A::persisting{}} : A{});
            if (ADALN_DUAL8 && !out2 && preCond) {
              ADALN_DUAL_DONE = true;
              static const int dualTok = 1;
              if (dualTok && period >= 384 && (!fp8Denoiser() || pdl8)) {
                if constexpr (A16 && !R) {
                  if (period > 448 && lfmath::allowApprox() && gaaA2On()) {
                    static const bool carveDA2 = [] {
                      if (true)
                        cudaFuncSetAttribute((gatedAddAdaLnTokK<false, false, true, true, true>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                      return true;
                    }();
                    (void)carveDA2;
                    pdlLaunch(gatedAddAdaLnTokK<false, false, true, true, true>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, ADALN_DUAL8, ADALN_DUALSC);
                    return;
                  }
                }
                if constexpr (!A16) {
                  if (LF_TOK_SM && hopperKernels() && period > 1024) {
                    static const bool carveDSm = [] {
                      cudaFuncSetAttribute((gatedAddAdaLnTokSmK<R, false, true>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                      return true;
                    }();
                    (void)carveDSm;
                    pdlLaunch(gatedAddAdaLnTokSmK<R, false, true>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, ADALN_DUAL8, ADALN_DUALSC);
                    return;
                  }
                }
                static const bool carveD = [] {
                  if (true)
                    cudaFuncSetAttribute(gatedAddAdaLnTokK<R, false, A16, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                  return true;
                }();
                (void)carveD;
                pdlLaunch(gatedAddAdaLnTokK<R, false, A16, true>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, ADALN_DUAL8, ADALN_DUALSC);
                return;
              }
              auto kernel = preAct ? gatedAddAdaLnSamplesK<R, false, true, false, true, true, A16>
                                   : gatedAddAdaLnSamplesK<R, false, true, false, false, true, A16>;
              if (pdl8) pdlLaunch(kernel, dim3(5, period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                  scale2, shift2, out2, y2, gate2, 0.f, ADALN_DUAL8, ADALN_DUALSC, aProp);
              else kernel<<<dim3(5, period), th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                  scale2, shift2, out2, y2, gate2, 0.f, ADALN_DUAL8, ADALN_DUALSC, aProp);
              return;
            }
            static const int gaaTokEnv = -1;
            const int gaaTok = gaaTokEnv >= 0 ? gaaTokEnv : (period > 448 ? 2 : 0);
            if ((gaaTok & 2) && preCond && preAct && !out2 && (!fp8Denoiser() || pdl8)) {
              static const int tokW8 = 1;
              if constexpr (A16) {
                if (tokW8) {
                  static const int adEnv = 3;
                  const int ad = (lfmath::allowApprox() && !fp8Denoiser() && !fp8Tensor() && !fl90::PV_HACC_HOLD && !fl90::PV_HACC_OFF) ? adEnv : 0;
                  if constexpr (!R) {
                    if (lfmath::allowApprox() && gaaA2On()) {
                      static const bool carveWA2 = [] {
                        if (true) {
                          cudaFuncSetAttribute((gatedAddAdaLnTokW8K<false, false, true, false, 0, true>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                          cudaFuncSetAttribute((gatedAddAdaLnTokW8K<false, false, true, false, 3, true>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                          cudaFuncSetAttribute((gatedAddAdaLnTokW8K<false, false, true, false, 4, true>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                        }
                        return true;
                      }();
                      (void)carveWA2;
                      if (ad == 4)      pdlLaunch(gatedAddAdaLnTokW8K<false, false, true, false, 4, true>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
                      else if (ad == 3) pdlLaunch(gatedAddAdaLnTokW8K<false, false, true, false, 3, true>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
                      else              pdlLaunch(gatedAddAdaLnTokW8K<false, false, true, false, 0, true>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
                      return;
                    }
                  }
                  static const bool carveW = [] {
                    if (true) {
                      cudaFuncSetAttribute((gatedAddAdaLnTokW8K<R, false, true, false, 0>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                      cudaFuncSetAttribute((gatedAddAdaLnTokW8K<R, false, true, false, 3>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                      cudaFuncSetAttribute((gatedAddAdaLnTokW8K<R, false, true, false, 4>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    }
                    return true;
                  }();
                  (void)carveW;
                  if (ad == 4)      pdlLaunch(gatedAddAdaLnTokW8K<R, false, true, false, 4>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
                  else if (ad == 3) pdlLaunch(gatedAddAdaLnTokW8K<R, false, true, false, 3>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
                  else              pdlLaunch(gatedAddAdaLnTokW8K<R, false, true, false, 0>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
                  return;
                }
              }
              if constexpr (A16 && !R) {
                if (lfmath::allowApprox() && gaaA2On()) {
                  static const bool carveA2 = [] {
                    if (true)
                      cudaFuncSetAttribute((gatedAddAdaLnTokK<false, false, true, false, true>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    return true;
                  }();
                  (void)carveA2;
                  pdlLaunch(gatedAddAdaLnTokK<false, false, true, false, true>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
                  return;
                }
              }
              if constexpr (!A16) {
                if (LF_TOK_SM && hopperKernels() && period > (tri90::smCount() >= 128 ? 1024 : 960)) {
                  static const bool carveSm = [] {
                    cudaFuncSetAttribute((gatedAddAdaLnTokSmK<R, false, false>), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    return true;
                  }();
                  (void)carveSm;
                  pdlLaunch(gatedAddAdaLnTokSmK<R, false, false>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
                  return;
                }
              }
              static const bool carve = [] {
                if (true)
                  cudaFuncSetAttribute(gatedAddAdaLnTokK<R, false, A16>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                return true;
              }();
              (void)carve;
              pdlLaunch(gatedAddAdaLnTokK<R, false, A16>, dim3(period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp, (uint8_t*)nullptr, (float*)nullptr);
              return;
            }
            static const int gaaW32Env = -1;
            const bool gaaW32 = gaaW32Env >= 0 ? (gaaW32Env != 0) : (period >= 384 && period > 2 * tri90::smCount());
            if (gaaW32 && preCond && !out2) {
              static const int adSmEnv = 3;
              const int adSm = (lfmath::allowApprox() && !fp8Denoiser() && !fp8Tensor() && !fl90::PV_HACC_HOLD && !fl90::PV_HACC_OFF) ? adSmEnv : 0;
              if (adSm == 4 && (!fp8Denoiser() || pdl8))      pdlLaunch(gatedAddAdaLnW32K<R, 1, false, true, A16, 4>, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
              else if (adSm == 3 && (!fp8Denoiser() || pdl8)) pdlLaunch(gatedAddAdaLnW32K<R, 1, false, true, A16, 3>, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
              else if (!fp8Denoiser() || pdl8) pdlLaunch(gatedAddAdaLnW32K<R, 1, false, true, A16, 0>, dim3((unsigned)period), dim3(160), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
              else gatedAddAdaLnW32K<R, 1, false, true, A16, 0><<<(unsigned)period, 160, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
              return;
            }
            static const int gaa480Env = -1;
            const int gaa480 = gaa480Env >= 0 ? gaa480Env
                : ((rows > 1536 && ((period + 1) / 2 <= 2 * tri90::smCount() || period >= 1000)) ? 2
                   : (period <= 300 ? 1 : 0));
            if (gaa480 > 0 && preCond && !out2) {
              if (gaa480 >= 2) {
                auto k960 = preAct ? gatedAddAdaLnBundledK<R, 2, true, false, true, A16> : gatedAddAdaLnBundledK<R, 2, true, false, false, A16>;
                if (!fp8Denoiser() || pdl8) pdlLaunch(k960, dim3((unsigned)((period + 1) / 2)), dim3(960), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
                else k960<<<(unsigned)((period + 1) / 2), 960, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
              } else {
                auto k480 = preAct ? gatedAddAdaLnBundledK<R, 1, true, false, true, A16> : gatedAddAdaLnBundledK<R, 1, true, false, false, A16>;
                if (!fp8Denoiser() || pdl8) pdlLaunch(k480, dim3((unsigned)period), dim3(480), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
                else k480<<<(unsigned)period, 480, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period, 0.f, aProp);
              }
              return;
            }
            if constexpr (A16) {
              auto kernel = preAct ? gatedAddAdaLnSamplesK<R, false, true, false, true, false, true>
                                   : gatedAddAdaLnSamplesK<R, false, true, false, false, false, true>;
              if (!fp8Denoiser() || pdl8)
                pdlLaunch(kernel, dim3(5, period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period,
                          scale2, shift2, out2, y2, gate2, 0.f, (uint8_t*)nullptr, (float*)nullptr, aProp);
              else kernel<<<dim3(5, period), th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                                              scale2, shift2, out2, y2, gate2, 0.f, (uint8_t*)nullptr, (float*)nullptr, aProp);
            } else {
              auto kernel = preCond ? (out2 ? gatedAddAdaLnSamplesK<R, true, true, false, false>
                                            : (preAct ? gatedAddAdaLnSamplesK<R, false, true, false, true>
                                                      : gatedAddAdaLnSamplesK<R, false, true, false, false>))
                                    : (out2 ? gatedAddAdaLnSamplesK<R, true, false, false, false>
                                            : gatedAddAdaLnSamplesK<R, false, false, false, false>);
              if (!fp8Denoiser() || pdl8)
                pdlLaunch(kernel, dim3(5, period), dim3(th), 0, actPtr, y, gate, ldg, scale, shift, lds, out, period,
                          scale2, shift2, out2, y2, gate2, 0.f, (uint8_t*)nullptr, (float*)nullptr, aProp);
              else kernel<<<dim3(5, period), th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, period,
                                                              scale2, shift2, out2, y2, gate2, 0.f, (uint8_t*)nullptr, (float*)nullptr, aProp);
            }
            return;
          }
          if (ADALN_DUAL8) {
            ADALN_DUAL_DONE = true;
            gatedAddAdaLnVecK<TO, TI, R, 6, false, false, true, A16><<<rows, th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, 0.f, 0.f, ADALN_DUAL8, ADALN_DUALSC, bfInit);
            return;
          }
        }
        gatedAddAdaLnVecK<TO, TI, R, 6, false, false, false, A16><<<rows, th, 0, STREAM>>>(actPtr, y, gate, ldg, scale, shift, lds, out, 768, period, noRes, scale2, shift2, out2, y2, gate2, 0.f, 0.f, nullptr, nullptr, bfInit);
      } else if constexpr (!A16) {
        if (C == 384) gatedAddAdaLnVecK<TO, TI, R, 3><<<rows, 96, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, 384, period, noRes, scale2, shift2, out2, y2, gate2);
        else gatedAddAdaLnVecK<TO, TI, R, 0><<<rows, C / 4, 0, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2);
      }
    };
    if (ADA_RAW) launch(std::true_type{}, std::false_type{});
    else if (ADALN_ACT_BF && C == 768 && std::is_same_v<TO, half> && std::is_same_v<TI, half>) launch(std::false_type{}, std::true_type{});
    else launch(std::false_type{}, std::false_type{});
  } else if constexpr (std::is_same_v<TI, float>) {
    if (ADA_RAW) gatedAddAdaLnK<TO, true><<<rows, 256, C * 4, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2);
    else gatedAddAdaLnK<TO><<<rows, 256, C * 4, STREAM>>>(act, y, gate, ldg, scale, shift, lds, out, C, period, noRes, scale2, shift2, out2, y2, gate2);
  } else { fprintf(stderr, "gatedAddAdaLn: no f16-input kernel for %d channels\n", C); lfExit(1); }
}
// x += y * sigmoid(gate) with the gate read at a row stride, row r % period
template <class TI>
__global__ void addGatedStridedK(float* x, const TI* y, const TI* gate, int ld, size_t rows, int C, int period,
                                 const TI* y2 = nullptr, const TI* gate2 = nullptr) {
  { const unsigned long long oR = LF_DT_OFF[1]; if (oR) { gate += oR; if (gate2) gate2 += oR; } }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ld & 3) == 0 && rows * C < (1ull << 32)) {
    unsigned c4 = (unsigned)(C >> 2), u = (unsigned)t;
    if (u >= (unsigned)rows * c4) return;
    unsigned r = u / c4, c = (u - r * c4) * 4;
    unsigned pr = r < (unsigned)period ? r : r % (unsigned)period;
    float4 xv = *(const float4*)(x + (size_t)u * 4);
    float4 yv = load4(y + (size_t)u * 4), gv = load4(gate + (size_t)pr * ld + c);
    xv.x += yv.x * sigm(gv.x); xv.y += yv.y * sigm(gv.y); xv.z += yv.z * sigm(gv.z); xv.w += yv.w * sigm(gv.w);
    if (y2) {
      float4 yv2 = load4(y2 + (size_t)u * 4), gv2 = load4(gate2 + (size_t)pr * ld + c);
      xv.x += yv2.x * sigm(gv2.x); xv.y += yv2.y * sigm(gv2.y); xv.z += yv2.z * sigm(gv2.z); xv.w += yv2.w * sigm(gv2.w);
    }
    *(float4*)(x + (size_t)u * 4) = xv;
    return;
  }
  if (t >= rows * C) return;
  unsigned r; int c;
  if (rows * C < (1ull << 32)) {
    unsigned u = (unsigned)t, cu = (unsigned)C; r = u / cu; c = (int)(u - r * cu);
  } else { r = (unsigned)(t / C); c = (int)(t % C); }
  unsigned pr = r < (unsigned)period ? r : r % (unsigned)period;
  float v = x[t] + toF(y[t]) * sigm(toF(gate[(size_t)pr * ld + c]));
  if (y2) v += toF(y2[t]) * sigm(toF(gate2[(size_t)pr * ld + c]));
  x[t] = v;
}
// out[k * n + i] = src[k * n + i] + v[i] (fused copy + broadcast add)
__global__ void copyAddBroadcastK(const float* __restrict__ src, const float* __restrict__ v,
                                  float* __restrict__ out, size_t n, size_t total) {
  if ((n & 3) == 0 && (total & 3) == 0) {
    size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n4 = n >> 2, tot4 = total >> 2;
    if (t4 >= tot4) return;
    size_t i4 = t4 < n4 ? t4 : (tot4 < (1ull << 32) ? (unsigned)t4 % (unsigned)n4 : t4 % n4);
    float4 a = reinterpret_cast<const float4*>(src)[t4], b = reinterpret_cast<const float4*>(v)[i4];
    reinterpret_cast<float4*>(out)[t4] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < total) out[t] = src[t] + v[t < n ? t : t % n];
}

// Every block's conditioning projections as two matrices, built once on the host:
//   cond' = LN0(cond) (no affine) -> [attn scale | attn shift | ffw scale | ffw shift] per block,
//   the per-block LayerNorm scale folded into the weights (LN_s(x) W = LN0(x) diag(s) W);
//   cond -> [attn zero gate | ffw zero gate] per block.
// out[k][c] = scale[k] * W[k][c] and out[k][C + c] = scale[k] * Wshift[k][c], rows ld apart
__global__ void foldCondK(float* out, size_t ld, const float* scale, const float* w, const float* wshift, int Cc, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)Cc * C) return;
  int k = (int)(t / C), c = (int)(t % C);
  out[k * ld + c] = scale[k] * w[t];
  out[k * ld + C + c] = scale[k] * wshift[t];
}
// flat [(i, j)][blocks * heads] -> block b's [h][i][stride] f16, log2(e)-scaled, zeros past n
__global__ void flatToBiasHalfK(const float* flat, half* out, int block, int nblocks, int heads, int n, int stride) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * n * stride) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n), h = (int)(rest / n);
  out[t] = __float2half(j < n ? flat[((size_t)i * n + j) * nblocks * heads + block * heads + h] * LOG2E : 0.f);
}
// every block of a super block at once over rows [i0, i0 + ri): the flat chunk's (i, j) rows (ps * heads floats, all its
// blocks' heads) read whole through a 32-row tile, each block's [h][i][stride] written 32 columns a warp - where a thread
// an output read one float of a 256-byte row, a launch a block (173 of a step's ~213 ms at 2,964 tokens streamed)
struct SuperBias {
  half* p[8];
  __device__ __forceinline__ half* at(int b) const {
    return b < 4 ? (b < 2 ? (b ? p[1] : p[0]) : (b == 2 ? p[2] : p[3]))
                 : (b < 6 ? (b == 4 ? p[4] : p[5]) : (b == 6 ? p[6] : p[7]));
  }
};
__global__ void flatToBiasSuperK(const float* __restrict__ flat, SuperBias out, int ps, int heads, int n, int stride, int i0,
                                 int planeRows = 0) {
  // planeRows: the rows a head's plane holds (0: n) - a sharded pair's held query rows
  extern __shared__ float tileS[];                  // [32][ps * heads + 1]
  const int PH = ps * heads, LD = PH + 1, ii = blockIdx.y, j0 = blockIdx.x * 32;
  for (int t = threadIdx.x; t < 32 * PH; t += blockDim.x) {
    int jj = t / PH, c = t % PH, j = j0 + jj;
    tileS[jj * LD + c] = j < n ? flat[((size_t)ii * n + j) * PH + c] : 0.f;
  }
  __syncthreads();
  for (int t = threadIdx.x; t < 32 * PH; t += blockDim.x) {
    int c = t / 32, jj = t % 32, j = j0 + jj;
    if (j >= stride) continue;
    int b = c / heads, h = c % heads;
    half* dst = out.at(b);
    if (!dst) continue;
    dst[((size_t)h * (planeRows ? planeRows : n) + i0 + ii) * stride + j] = __float2half(tileS[jj * LD + c] * LOG2E);
  }
}
static __device__ __forceinline__ uint16_t diffF16x2ToE4m3x2(uint32_t h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(h2));
  return e;
#else
  (void)h2; return 0u;
#endif
}
// the projection and the layout in one kernel (CZ input channels, O = ps * heads outputs): 64 consecutive pairs of row
// i0 + ii a block, their f16 LayerNorm'd rows and the weight staged, a warp's 16 pairs x O outputs on the tensor cores,
// then each block's [h][i][stride] written 64 columns at a time - the f32 flat chunk never written or read (the
// projection and flatToBiasSuperK moved 42.7 GB a super block at 6,916 tokens, this 18.3)
template <int CZ, int O, bool BIAS_E8 = false>
__global__ void __launch_bounds__(128) pairBiasSuperK(const half* __restrict__ pn, const half* __restrict__ Wt, SuperBias out,
                                                      int heads, int n, int stride, int i0, int planeRows = 0, int ldw = O) {
  constexpr int LDA = CZ + 8, LDW = O + 8, LDO = 64 + 8, KS = CZ / 16, NT = O / 8;
  static_assert(CZ % 16 == 0 && O % 16 == 0, "whole MMA tiles");
  extern __shared__ __align__(16) unsigned char smem[];
  half* As = (half*)smem; half* Ws = As + 64 * LDA; half* Os = (half*)smem;          // Os takes As once it is fragments
  const int ii = blockIdx.y, j0 = blockIdx.x * 64, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  for (int t = threadIdx.x; t < 64 * (CZ / 8); t += 128) {
    int r = t / (CZ / 8), c = (t % (CZ / 8)) * 8, j = j0 + r;
    cpAsync16(As + r * LDA + c, pn + ((size_t)ii * n + (j < n ? j : 0)) * CZ + c, j < n);
  }
  for (int t = threadIdx.x; t < CZ * (O / 8); t += 128) {
    int k = t / (O / 8), c = (t % (O / 8)) * 8;
    cpAsync16(Ws + k * LDW + c, Wt + (size_t)k * ldw + c, true);
  }
  cpCommit(); cpWait<0>(); __syncthreads();
  float acc[NT][4] = {};
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    uint32_t xa[4];
    ldsm4(xa, As + (warp * 16 + (lane & 15)) * LDA + ks * 16 + (lane >> 4) * 8);
#pragma unroll
    for (int n2 = 0; n2 < O / 16; ++n2) {
      uint32_t fb[4];
      ldsm4t(fb, Ws + (ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDW + n2 * 16 + (lane >> 4) * 8);
      mma16816(acc[2 * n2], xa, fb[0], fb[1]);
      mma16816(acc[2 * n2 + 1], xa, fb[2], fb[3]);
    }
  }
  __syncthreads();                                   // every warp's fragments are taken: As becomes the output stage
  const int r0 = warp * 16 + g, r1 = r0 + 8;
  const bool l0 = j0 + r0 < n, l1 = j0 + r1 < n;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    int o = nt * 8 + tig * 2;
    Os[o * LDO + r0] = __float2half(l0 ? acc[nt][0] * LOG2E : 0.f); Os[(o + 1) * LDO + r0] = __float2half(l0 ? acc[nt][1] * LOG2E : 0.f);
    Os[o * LDO + r1] = __float2half(l1 ? acc[nt][2] * LOG2E : 0.f); Os[(o + 1) * LDO + r1] = __float2half(l1 ? acc[nt][3] * LOG2E : 0.f);
  }
  __syncthreads();
  if constexpr (BIAS_E8) {
    for (int t = threadIdx.x; t < O * 4; t += 128) {
      int o = t / 4, c = (t % 4) * 16, j = j0 + c;
      int b = o / heads, h = o % heads;
      uint8_t* dst = reinterpret_cast<uint8_t*>(out.at(b));
      if (j >= stride || !dst) continue;
      const uint32_t* src = reinterpret_cast<const uint32_t*>(Os + o * LDO + c);
      uint4 u;
      u.x = (uint32_t)diffF16x2ToE4m3x2(src[0]) | ((uint32_t)diffF16x2ToE4m3x2(src[4]) << 16);
      u.y = (uint32_t)diffF16x2ToE4m3x2(src[1]) | ((uint32_t)diffF16x2ToE4m3x2(src[5]) << 16);
      u.z = (uint32_t)diffF16x2ToE4m3x2(src[2]) | ((uint32_t)diffF16x2ToE4m3x2(src[6]) << 16);
      u.w = (uint32_t)diffF16x2ToE4m3x2(src[3]) | ((uint32_t)diffF16x2ToE4m3x2(src[7]) << 16);
      *reinterpret_cast<uint4*>(dst + ((size_t)h * (planeRows ? planeRows : n) + i0 + ii) * stride + j) = u;
    }
  } else {
    for (int t = threadIdx.x; t < O * 8; t += 128) {
      int o = t / 8, c = (t % 8) * 8, j = j0 + c;
      int b = o / heads, h = o % heads;
      half* dst = out.at(b);
      if (j >= stride || !dst) continue;
      *reinterpret_cast<uint4*>(dst + ((size_t)h * (planeRows ? planeRows : n) + i0 + ii) * stride + j) =
        *reinterpret_cast<const uint4*>(Os + o * LDO + c);
    }
  }
}
// Bit-exact all-6-superblocks-in-1-pass pair bias projection on Hopper (AF3_PAIR_BIAS_ALL6):
// reads pn16 ONCE (6x fewer HBM reads) and keeps all 6 super blocks' weights (108 KiB) resident in SMEM across tiles.
struct PairBiasW6 { const half* w[6]; };
struct PairBiasOut24 { half* p[24]; };
template <bool BIAS_E8 = false>
__global__ void __launch_bounds__(512, 1) pairBiasAll6K(const half* __restrict__ pn, PairBiasW6 W, PairBiasOut24 out,
                                                        int heads, int n, int stride, int rowsB) {
  constexpr int CZ = 128, O = 64, LDA = CZ + 8, LDW = O + 8, LDO = 64 + 8, KS = 8, NT = 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* WsAll = (half*)smem;
  half* AsAll = WsAll + 6 * CZ * LDW;
  half* OsAll = AsAll + 4 * 64 * LDA;
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int warp = ltid >> 5, lane = ltid & 31, g = lane >> 2, tig = lane & 3;
  for (int sb = 0; sb < 6; ++sb) {
    half* Ws = WsAll + sb * CZ * LDW;
    const half* Wt = W.w[sb];
    for (int t = tid; t < CZ * (O / 8); t += 512) {
      int k = t / (O / 8), c = (t % (O / 8)) * 8;
      cpAsync16(Ws + k * LDW + c, Wt + (size_t)k * O + c, true);
    }
  }
  cpCommit(); cpWait<0>(); __syncthreads();
  const int nJ = (stride + 63) / 64, total = nJ * rowsB;
  half* As = AsAll + wg * 64 * LDA;
  half* Os = OsAll + wg * 64 * LDO;
  for (int tile = (int)blockIdx.x * 4 + wg; tile < total; tile += (int)gridDim.x * 4) {
    const int ii = tile / nJ, j0 = (tile - ii * nJ) * 64;
    for (int t = ltid; t < 64 * (CZ / 8); t += 128) {
      int r = t / (CZ / 8), c = (t % (CZ / 8)) * 8, j = j0 + r;
      cpAsync16(As + r * LDA + c, pn + ((size_t)ii * n + (j < n ? j : 0)) * CZ + c, j < n);
    }
    cpCommit(); cpWait<0>();
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    uint32_t xa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
      ldsm4(xa[ks], As + (warp * 16 + (lane & 15)) * LDA + ks * 16 + (lane >> 4) * 8);
    const int r0 = warp * 16 + g, r1 = r0 + 8;
    const bool l0 = j0 + r0 < n, l1 = j0 + r1 < n;
    for (int sb = 0; sb < 6; ++sb) {
      const half* Ws = WsAll + sb * CZ * LDW;
      float acc[NT][4] = {};
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < O / 16; ++n2) {
          uint32_t fb[4];
          ldsm4t(fb, Ws + (ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDW + n2 * 16 + (lane >> 4) * 8);
          mma16816(acc[2 * n2], xa[ks], fb[0], fb[1]);
          mma16816(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int o = nt * 8 + tig * 2;
        Os[o * LDO + r0] = __float2half(l0 ? acc[nt][0] * LOG2E : 0.f); Os[(o + 1) * LDO + r0] = __float2half(l0 ? acc[nt][1] * LOG2E : 0.f);
        Os[o * LDO + r1] = __float2half(l1 ? acc[nt][2] * LOG2E : 0.f); Os[(o + 1) * LDO + r1] = __float2half(l1 ? acc[nt][3] * LOG2E : 0.f);
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
      if constexpr (BIAS_E8) {
        for (int t = ltid; t < O * 4; t += 128) {
          int o = t / 4, c = (t % 4) * 16, j = j0 + c;
          int b = sb * 4 + (o / heads), h = o % heads;
          uint8_t* dst = reinterpret_cast<uint8_t*>(out.p[b]);
          if (j >= stride || !dst) continue;
          const uint32_t* src = reinterpret_cast<const uint32_t*>(Os + o * LDO + c);
          uint4 u;
          u.x = (uint32_t)diffF16x2ToE4m3x2(src[0]) | ((uint32_t)diffF16x2ToE4m3x2(src[4]) << 16);
          u.y = (uint32_t)diffF16x2ToE4m3x2(src[1]) | ((uint32_t)diffF16x2ToE4m3x2(src[5]) << 16);
          u.z = (uint32_t)diffF16x2ToE4m3x2(src[2]) | ((uint32_t)diffF16x2ToE4m3x2(src[6]) << 16);
          u.w = (uint32_t)diffF16x2ToE4m3x2(src[3]) | ((uint32_t)diffF16x2ToE4m3x2(src[7]) << 16);
          *reinterpret_cast<uint4*>(dst + ((size_t)h * rowsB + ii) * stride + j) = u;
        }
      } else {
        for (int t = ltid; t < O * 8; t += 128) {
          int o = t / 8, c = (t % 8) * 8, j = j0 + c;
          int b = sb * 4 + (o / heads), h = o % heads;
          half* dst = out.p[b];
          if (j >= stride || !dst) continue;
          *reinterpret_cast<uint4*>(dst + ((size_t)h * rowsB + ii) * stride + j) =
            *reinterpret_cast<const uint4*>(Os + o * LDO + c);
        }
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg + 1) : "memory");
    }
  }
}
// layerNormSlowK into f16 (optional offset): the two-pass variance, the module's convention
__global__ void __launch_bounds__(256, 8)
layerNormSlowHalfK(const float* __restrict__ in, half* __restrict__ out, size_t rows, int C,
                   const float* __restrict__ scale, const float* __restrict__ offset = nullptr) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = in + row * C;
  if (C == 128) {
    float xv[4], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xv[k] = __ldg(x + lane + k * 32); s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / 128;
#pragma unroll
    for (int k = 0; k < 4; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / 128 + 1e-5f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = lane + k * 32;
      float y = (xv[k] - mean) * inv * __ldg(scale + c);
      if (offset) y += __ldg(offset + c);
      out[row * 128 + c] = __float2half(y);
    }
    return;
  }
  if (C == 384) {
    float xv[12], s = 0, v = 0;
#pragma unroll
    for (int k = 0; k < 12; ++k) { xv[k] = __ldg(x + lane + k * 32); s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / 384;
#pragma unroll
    for (int k = 0; k < 12; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v / 384 + 1e-5f);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      int c = lane + k * 32;
      float y = (xv[k] - mean) * inv * __ldg(scale + c);
      if (offset) y += __ldg(offset + c);
      out[row * 384 + c] = __float2half(y);
    }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += __ldg(x + c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = __ldg(x + c) - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  for (int c = lane; c < C; c += 32) {
    float y = (__ldg(x + c) - mean) * inv * __ldg(scale + c);
    if (offset) y += __ldg(offset + c);
    out[row * C + c] = __float2half(y);
  }
}
inline LF_TLS half* PN16_GIVEN = nullptr;     // a streamed preparation's LayerNorm'd pair (prepareTransformer)
// OpenDDE's structural-token attention bias [i][j] (the expander's, structural.cuh), added to every head's pair logits in
// every diffusion transformer block, as genuine OpenDDE's DiffusionTransformer takes extra_attn_bias and af3-any-model's
// extra_pair_bias; null for every other model. Set by the fold before the conditioning is prepared.
// 🔴 MISSING UNTIL 2026-12-04: the expander built it and only the refiner and the confidence head read it - against
// genuine on CASP17 30zr (fp32, identical inputs) the denoiser's last-steps correction was 17% off (0.27% with it)
inline LF_TLS const float* DIFF_EXTRA_BIAS = nullptr;
__global__ void addExtraBiasK(float* L, const float* B, size_t pairs, int heads) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * heads) return;
  L[t] += B[t % pairs];
}
// the f16 form: [h][i][stride], log2(e)-scaled, rows [0, rows) of n, columns past n left zero
__global__ void addExtraBiasHalfK(half* out, const float* B, int heads, int n, int rows, int stride) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * rows * stride) return;
  int j = (int)(t % stride), i = (int)((t / stride) % rows);
  if (j >= n) return;
  out[t] = __float2half(__half2float(out[t]) + B[(size_t)i * n + j] * LOG2E);
}
inline void addExtraBiasHalf(half* out, int heads, int n, int stride) {
  if (DIFF_EXTRA_BIAS && out) addExtraBiasHalfK<<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(out, DIFF_EXTRA_BIAS, heads, n, n, stride);
}
inline void refreshSuperBlockBias(int sb, int n);
inline void refreshBlockBias(int b, int n);
struct TransformerCache {
  bool ready = false; int n = 0, nblocks = 0;
  // on a card short of room the biases are not kept for all blocks: the LayerNorm'd pair is, in f16, and
  // each super block's biases are made from it as the step reaches it (refreshSuperBlockBias)
  half* pn16 = nullptr; int perSuper = 0, heads = 0, Cz = 0;
  int kept = 0;                        // super blocks [0, kept) keep their own biases; the rest share one set, refreshed
  bool oneBlock = false;               // ...or, at the card's limit, one block's biases, refreshed block by block
  std::vector<float*> pairLogits;      // [h][i][j] per block
  std::vector<half*> biasHalf;         // the same, f16, log2(e)-scaled, rows padded: the flash kernel's
  std::vector<uint8_t*> biasE8;        // single-copy e4m3 (perm16) pair bias under --fp8 --approx
  bool biasIsE8 = false;
  int stride = 0;
  std::string wNorm, wRaw;             // synthetic weight names
  float *bNorm, *bRaw;                 // the matching biases (zero where none)
};
inline LF_TLS TransformerCache TCACHE;

#ifndef LF_DIFF_BIAS_E8
#define LF_DIFF_BIAS_E8 1
#endif
inline LF_TLS bool DIFF_BIAS_E8_ROWS5 = false;
inline bool diffBiasE8On(int n, int heads, int perSuper, int nblocks, int Cz) {
#ifdef LF_EF2_BUILD
  (void)n; (void)heads; (void)perSuper; (void)nblocks; (void)Cz; return false;
#else
  return LF_DIFF_BIAS_E8 && DIFF_HALF && hopperKernels() && fp8Denoiser() && lfmath::allowApprox() &&
         DIFF_BIAS_E8_ROWS5 && !ADA_RAW && tri90::smCount() >= 114 &&
         !DIFF_EXTRA_BIAS && !M.flag("trunk.dialect.structuralTokens") &&
         mg::WORLD == 1 && sh::DLO < 0 && MASK_ALL_ONES &&
         n >= 577 && heads == 16 && perSuper == 4 && nblocks == 24 && Cz == 128 &&
         (int)M.meta("diffusion.transformer.channels") == 768 &&
         (int)M.meta("diffusion.transformer.dimension") == 48 && tk90::use(n, 5);
#endif
}
// E4M3 perm16 bias rows are padded to 64 bytes (matching 64-key TMA tiles and avoiding perm16 cross-row bleed at odd n>1400).
inline int diffusionBiasStrideE8(int n) { return ((n + 63) / 64) * 64; }

// H100A 8775d0ed: align cached diffusion bias rows to 64 bytes (32 halfs) so TMA 64-half rows never split 32B sectors.
inline int diffusionBiasStride(int n, int heads) {
  static const int mode = 1;
  const bool aligned = hopperKernels() && heads == 16 && (mode == 1 ? (n <= 1400) : (mode == 2 ? (n > 576 && n <= 1400) : false));
  return aligned ? ((n + 31) / 32 * 32) : ((n + 7) / 8 * 8);
}

inline void prepareTransformer(const float* pairCond, int n, bool* megaBiasSetup = nullptr) {
  const std::string T = "diffusion.transformer";
  int C = (int)M.meta(T + ".channels"), Cc = (int)M.meta(T + ".condChannels"), Cz = (int)M.meta(T + ".pairChannels");
  int heads = (int)M.meta(T + ".heads"), perSuper = (int)M.meta(T + ".blocksPerSuperBlock");
  // a per-block pair LayerNorm (OpenDDE, protenix2) arrives folded into AF3's layout - its scales
  // inside the per-block projections, the shared scale all ones - so it needs nothing here

  TransformerCache& tc = TCACHE;
  size_t pairs = (size_t)n * n;
  std::vector<std::string> names;
  for (int sb = 0; hasW(T + ".superBlocks." + std::to_string(sb) + ".pairLogitsProjection"); ++sb)
    for (int k = 0; k < perSuper; ++k) names.push_back(T + ".superBlocks." + std::to_string(sb) + ".blocks." + std::to_string(k));
  tc.nblocks = (int)names.size();
  if (tc.wNorm.empty() || (!DIFF_HALF && !WF.count(tc.wNorm)) || (DIFF_HALF && !WH.count(tc.wNorm) && !WF.count(tc.wNorm))) {
    static LF_TLS bool hooked = false;
    if (!hooked) { FORGET_HOOKS.push_back([] { TCACHE.wNorm.clear(); TCACHE.wRaw.clear(); }); hooked = true; }
    // the folded weights, once per process, built on the device from its copy of the weights (on
    // the host this was 250 ms of every first fold): rows are the conditioning's Cc channels, then
    // the biases (the GEMM's input carries a column of ones - the add after it was 60 us a step at
    // 261 tokens), then zero rows up to a multiple of 8 so the f16 GEMM's leading dimension stays
    // aligned (K = 385 put cuBLAS on a slow kernel and the whole step got slower)
    int Ca = (Cc + 1 + 7) / 8 * 8;
    size_t ldn = (size_t)tc.nblocks * 4 * C, ldr = (size_t)tc.nblocks * 2 * C;
    float* wn = poolAlloc((size_t)Ca * ldn); float* wr = poolAlloc((size_t)Ca * ldr);
    CONCAT_POOL.insert(wn); CONCAT_POOL.insert(wr);
    CK(cudaMemsetAsync(wn, 0, (size_t)Ca * ldn * 4, STREAM)); CK(cudaMemsetAsync(wr, 0, (size_t)Ca * ldr * 4, STREAM));
    for (int b = 0; b < tc.nblocks; ++b) {
      const std::string& B = names[b];
      for (int slot = 0; slot < 2; ++slot) {
        std::string pre = B + (slot ? ".ffw" : ".");
        // [scale | shift] for this block's (slot 0) attention or (slot 1) transition LN, the LN
        // scale folded in; the scale's bias in the bias row
        // (chai's adaLN: the conditioning not normalised - a scale of ones folded - and the scale's +1 as its bias)
        foldCondK<<<blocks((size_t)Cc * C), 256, 0, STREAM>>>(wn + (size_t)b * 4 * C + slot * 2 * C, ldn,
          ADA_RAW ? ones(Cc) : W(pre + "SingleCondLayerNormScale"), W(pre + "SingleCondScaleWeights"), W(pre + "SingleCondBias"),
          Cc, C);
        CK(cudaMemcpyAsync(wn + (size_t)Cc * ldn + (size_t)b * 4 * C + slot * 2 * C, ADA_RAW ? ones(C) : W(pre + "SingleCondScaleBias"),
                           C * 4, cudaMemcpyDeviceToDevice, STREAM));
        // ...and the shift's bias beside it, where a model has one (helico: its norm_s bias's shift half, a constant)
        if (hasW(pre + "SingleCondShift"))
          CK(cudaMemcpyAsync(wn + (size_t)Cc * ldn + (size_t)b * 4 * C + slot * 2 * C + C, W(pre + "SingleCondShift"),
                             C * 4, cudaMemcpyDeviceToDevice, STREAM));
        // the zero-init gate: raw weights and its bias
        CK(cudaMemcpy2DAsync(wr + (size_t)b * 2 * C + slot * C, ldr * 4, W(pre + "AdaptiveZeroCondWeights"), C * 4,
                             C * 4, Cc, cudaMemcpyDeviceToDevice, STREAM));
        CK(cudaMemcpyAsync(wr + (size_t)Cc * ldr + (size_t)b * 2 * C + slot * C, W(pre + "AdaptiveZeroCondBias"),
                           C * 4, cudaMemcpyDeviceToDevice, STREAM));
      }
    }
    tc.wNorm = T + ".condNorm~"; tc.wRaw = T + ".condRaw~";
    deviceWeight(tc.wNorm, wn, (size_t)Ca * ldn); deviceWeight(tc.wRaw, wr, (size_t)Ca * ldr);
    if (DIFF_HALF) {
      Wh(tc.wNorm); Wh(tc.wRaw);
      CONCAT_POOL.erase(wn); CONCAT_POOL.erase(wr);
      CK(cudaFreeAsync(wn, STREAM)); CK(cudaFreeAsync(wr, STREAM));
      WF.erase(tc.wNorm); WF.erase(tc.wRaw);
    }
  }
  // the pair logits of every block, from the (fold-constant) pair conditioning
  const bool useBiasE8 = diffBiasE8On(n, heads, perSuper, tc.nblocks, Cz);
  tc.biasIsE8 = false; tc.biasE8.clear();
  tc.stride = useBiasE8 ? diffusionBiasStrideE8(n) : diffusionBiasStride(n, heads);
  tc.pn16 = nullptr; tc.kept = 0; tc.oneBlock = false;      // (an earlier fold's, in a resident process)
  // (recomputing costs a step time - 2.3 s of a 2096-token fold - so only where every block's biases would
  // not fit with room to spare)
  // a streamed preparation hands the LayerNorm'd pair in f16 (pairCond null): the biases are made from it,
  // every block's now where they fit with room to spare, else a super block at a time in the step
  const bool given = pairCond == nullptr;
  if (megaBiasSetup) {
    *megaBiasSetup = false;
    const int nSB = (tc.nblocks + perSuper - 1) / perSuper;
    if (DIFF_HALF && tc.nblocks == 24 && perSuper == 4 && heads == 16 && Cz == 128 &&
        tc.stride % 8 == 0 && sh::DLO < 0 && nSB == 6) {
      size_t held = 0;
      for (auto& [k, v] : SCRATCH) if (!k.compare(0, 5, "dt.bh")) held += v.second;
      const size_t elemB = useBiasE8 ? 1 : 2;
      const size_t need = (size_t)tc.nblocks * heads * n * tc.stride * elemB;
      // (asked before the encoder's pair projection, 16 channels in f32, and the encoder's and decoder's own buffers exist, which the
      // streamed preparation makes first - 1.8 GB beside it at 2,560 tokens, by the atom: 4,096 tokens in 24 GB took every block's biases
      // and ran out in the decoder. Without the room for all of it the streamed preparation asks again, of what is left)
      const size_t after = pairs * 16 * 4 + (size_t)n * 720000;
      if (roomFor((need > held ? need - held : 0) + after) && lever("diff.biasesHeld", need > held ? need - held : 0)) {
        tc.perSuper = perSuper; tc.heads = heads; tc.Cz = Cz;
        tc.pairLogits.assign(tc.nblocks, nullptr);
        tc.biasHalf.assign(tc.nblocks, nullptr);
        tc.biasIsE8 = useBiasE8;
        if (useBiasE8) {
          tc.biasE8.assign(tc.nblocks, nullptr);
          for (int b = 0; b < tc.nblocks; ++b)
            tc.biasE8[b] = scratch<uint8_t>("dt.bh" + std::to_string(b), (size_t)heads * n * tc.stride);
        } else {
          for (int b = 0; b < tc.nblocks; ++b)
            tc.biasHalf[b] = scratch<half>("dt.bh" + std::to_string(b), (size_t)heads * n * tc.stride);
        }
        tc.n = n; tc.ready = true; tc.kept = 6;
        *megaBiasSetup = true;
      }
    }
    return;
  }
  if (given && !(DIFF_HALF && PN16_GIVEN)) { fprintf(stderr, "a streamed preparation needs the f16 path\n"); lfExit(1); }
  if (DIFF_HALF && (given || shortPair(pairs, Cz) || useBiasE8)) {
    // as many super blocks' biases kept as the card has room for (what an earlier fold's bias and f16-pair buffers
    // hold counted), the rest made in the step - all or nothing it was: at 4,000 tokens the 12.3 GB of every
    // block's biases did not fit, so all six super blocks were remade at every step (diffusion 4.2 s at 3,000
    // tokens, 75.6 s at 4,000)
    const int nSB = (tc.nblocks + perSuper - 1) / perSuper;
    const int heldRows = sh::DLO >= 0 ? sh::DROWS : n;
    const size_t elemB = useBiasE8 ? 1 : 2;
    const size_t sbBytes = (size_t)perSuper * heads * heldRows * tc.stride * elemB, pnBytes = given ? 0 : pairs * Cz * 2;
    size_t held = 0;
    // (what is held counts toward what is needed only for what the need includes: a streamed preparation's pn16 is
    // handed in, not part of the need, and counting it admitted 12.2 GB of biases that did not fit at 6,916 tokens)
    for (auto& [k, v] : SCRATCH) if (!k.compare(0, 5, "dt.bh") || (!given && k == "dt.pn16")) held += v.second;
    // (each count its own lever: a lever declined stays declined for the fold, and under one name the first "no", to all of them, answered
    // for every smaller count: none was kept where most fitted - CZ)
    auto fits = [&](size_t need, const char* tier) {
      return lever((std::string("diff.biasesHeld") + tier).c_str(), need > held ? need - held : 0); };
    int kept = fits((size_t)tc.nblocks * heads * heldRows * tc.stride * elemB + (useBiasE8 ? pnBytes : 0), "") ? nSB : 0;
    if (kept < nSB) while (kept + 1 < nSB && fits((size_t)(kept + 2) * sbBytes + pnBytes, std::to_string(kept + 2).c_str())) ++kept;   // kept + the shared set
    bool lazy = kept < nSB;
    // at the card's limit even one super block's set does not fit beside the f16 pair: one block's set, made as the step
    // reaches each block - the f16 pair read four times a super block where it was read once, so only there (AF3's
    // fused shape: 128 channels, 4 blocks of 16 heads)
    tc.oneBlock = lazy && kept == 0 && Cz == 128 && perSuper * heads == 64 && tc.stride % 8 == 0 && !fits(sbBytes + pnBytes, "1");
    if (given || lazy || useBiasE8) {
      // the LayerNorm'd pair kept in f16 (half the f32 pair it is made from); with `lazy`, biases for one
      // super block at a time, made as the step reaches it - 24 blocks' biases held were 768 bytes a pair,
      // 3.4 GB at 2096 tokens, the diffusion's largest tensor
      tc.pn16 = given ? PN16_GIVEN : scratch<half>("dt.pn16", pairs * Cz);
      if (!given) {
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / Cz));
        for (size_t r0 = 0; r0 < pairs; r0 += per) {
          size_t r = std::min(per, pairs - r0);
          layerNormSlowHalfK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(pairCond + r0 * Cz, tc.pn16 + r0 * Cz, r, Cz,
                                                                          W(T + ".pairInputLayerNormScale"));
        }
      }
      tc.perSuper = perSuper; tc.heads = heads; tc.Cz = Cz;
      tc.pairLogits.assign(tc.nblocks, nullptr);
      tc.biasHalf.assign(tc.nblocks, nullptr);
      tc.biasIsE8 = useBiasE8;
      const int rowsB = sh::DLO >= 0 ? sh::DROWS : n;            // (a sharded pair: this rank's query rows)
      if (useBiasE8) {
        tc.biasE8.assign(tc.nblocks, nullptr);
        for (int b = 0; b < tc.nblocks; ++b)
          tc.biasE8[b] = scratch<uint8_t>(b / perSuper < kept ? "dt.bh" + std::to_string(b) : "dt.bhL" + std::to_string(tc.oneBlock ? 0 : b % perSuper),
                                          (size_t)heads * std::max(rowsB, 1) * tc.stride);
      } else {
        for (int b = 0; b < tc.nblocks; ++b)
          tc.biasHalf[b] = scratch<half>(b / perSuper < kept ? "dt.bh" + std::to_string(b) : "dt.bhL" + std::to_string(tc.oneBlock ? 0 : b % perSuper),
                                         (size_t)heads * std::max(rowsB, 1) * tc.stride);
      }
      tc.n = n; tc.ready = true; tc.kept = kept;
      static const bool pairBiasAll6 = true;
      if (pairBiasAll6 && kept == 6 && tc.nblocks == 24 && perSuper == 4 && heads == 16 && Cz == 128 &&
          tc.stride % 8 == 0 && rowsB > 0 && hopperKernels()) {
        PairBiasW6 pw{}; PairBiasOut24 po{};
        for (int sb = 0; sb < 6; ++sb) pw.w[sb] = Wh(T + ".superBlocks." + std::to_string(sb) + ".pairLogitsProjection");
        for (int b = 0; b < 24; ++b) po.p[b] = tc.biasIsE8 ? reinterpret_cast<half*>(tc.biasE8[b]) : tc.biasHalf[b];
        constexpr int smemAll6 = (6 * 128 * 72 + 4 * 64 * 136 + 4 * 64 * 72) * 2;
        static LF_TLS bool all6Attr[2] = { false, false };
        static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
        const int nJ = (tc.stride + 63) / 64, total = nJ * rowsB;
        const unsigned grid = (unsigned)std::min(sms, (total + 3) / 4);
        if (tc.biasIsE8) {
          if (!all6Attr[1]) { smemAttr(pairBiasAll6K<true>, smemAll6); all6Attr[1] = true; }
          pairBiasAll6K<true><<<grid, 512, smemAll6, STREAM>>>(tc.pn16, pw, po, heads, n, tc.stride, rowsB);
        } else {
          if (!all6Attr[0]) { smemAttr(pairBiasAll6K<false>, smemAll6); all6Attr[0] = true; }
          pairBiasAll6K<false><<<grid, 512, smemAll6, STREAM>>>(tc.pn16, pw, po, heads, n, tc.stride, rowsB);
          for (int b = 0; b < 24; ++b) addExtraBiasHalf(tc.biasHalf[b], heads, n, tc.stride);
        }
      } else {
        for (int sb = 0; sb < kept; ++sb) refreshSuperBlockBias(sb, n);    // the kept super blocks' biases now
      }
      if (!lazy) {
        static const bool streamAll = false;
        if (streamAll && mg::WORLD == 1 && sh::DLO < 0) releaseScratchStream({ "dt.pn16" });
        else releaseScratch({ "dt.pn16" });
        tc.pn16 = nullptr;
      }  // every one kept: the f16 pair given back
      return;
    }
  }
  if (given) { fprintf(stderr, "a streamed preparation reached the whole-pair path\n"); lfExit(1); }
  float* pn = scratch<float>("dt.pn", pairs * Cz);
  layerNormSlow(pairCond, pn, pairs, Cz, W(T + ".pairInputLayerNormScale"), nullptr);
  float* flat = scratch<float>("dt.flat", pairs * perSuper * heads);
  // per block: the f32 [h][i][j] logits for the precise path, or (f16 path) only the flash
  // kernel's form - f16, scaled by log2(e), rows padded to 8 - which is half the bytes and all the
  // f16 path reads (the f32 set was 6.7 GB at 2088 tokens)
  if (n <= 192) tc.stride = (n + 31) / 32 * 32;
  tc.pairLogits.assign(tc.nblocks, nullptr);
  tc.biasHalf.assign(tc.nblocks, nullptr);
  for (int b = 0; b < tc.nblocks; ++b) {
    if (b % perSuper == 0)
      linear<float, float>(pn, flat, pairs, Cz, perSuper * heads,
                           T + ".superBlocks." + std::to_string(b / perSuper) + ".pairLogitsProjection");
    if (DIFF_HALF) {
      tc.biasHalf[b] = scratch<half>("dt.bh" + std::to_string(b), (size_t)heads * n * tc.stride);
      if (perSuper <= 8) {
        if ((b + 1) % perSuper == 0 || b + 1 == tc.nblocks) {
          int sb = b / perSuper;
          SuperBias sp{};
          for (int k = 0; k < perSuper; ++k) sp.p[k] = sb * perSuper + k < tc.nblocks ? tc.biasHalf[sb * perSuper + k] : nullptr;
          const int smem = 32 * (perSuper * heads + 1) * 4;
          static LF_TLS int granted = 0;
          if (smem > 48 * 1024 && smem > granted) { smemAttr(flatToBiasSuperK, smem); granted = smem; }
          flatToBiasSuperK<<<dim3((unsigned)((tc.stride + 31) / 32), (unsigned)n), 256, smem, STREAM>>>(flat, sp, perSuper, heads, n, tc.stride, 0);
          for (int k = 0; k < perSuper; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
        }
      } else {
        flatToBiasHalfK<<<blocks((size_t)heads * n * tc.stride), 256, 0, STREAM>>>(flat, tc.biasHalf[b], b % perSuper,
                                                                                perSuper, heads, n, tc.stride);
        addExtraBiasHalf(tc.biasHalf[b], heads, n, tc.stride);
      }
    } else {
      tc.pairLogits[b] = scratch<float>("dt.pl" + std::to_string(b), (size_t)heads * pairs);
      atomLogitsLayoutK<<<blocks((size_t)heads * pairs), 256, 0, STREAM>>>(flat, tc.pairLogits[b], b % perSuper, perSuper, 1, heads, n, n);
      if (DIFF_EXTRA_BIAS) addExtraBiasK<<<blocks((size_t)heads * pairs), 256, 0, STREAM>>>(tc.pairLogits[b], DIFF_EXTRA_BIAS, pairs, heads);
    }
  }
  tc.n = n; tc.ready = true;
}

// One-time weight scaling helpers for tok90 --approx 2-op ex2h2Tok05f5 (V/512 paired with *512 epilogue inverse).
__global__ void scaleColScV512K(const float* __restrict__ src, float* __restrict__ dst, int nvg, int wd) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nvg) dst[i] = (i < wd) ? (src[i] * (1.f / 512.f)) : src[i];
}
__global__ void scaleColScMulK(const float* __restrict__ src, float* __restrict__ dst, int nvg, int wd, float mul) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nvg) dst[i] = (i < wd) ? (src[i] * mul) : src[i];
}
__global__ void scaleColScRangeK(const float* __restrict__ src, float* __restrict__ dst, int n, int lo, int hi, float mul) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = (i >= lo && i < hi) ? (src[i] * mul) : src[i];
}
__global__ void scaleColScQkVtK(const float* __restrict__ src, float* __restrict__ dst, int n, int wd, float qkMul, float vtMul) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = (i < 2 * wd) ? (src[i] * qkMul) : ((i < 3 * wd) ? (src[i] * vtMul) : src[i]);
}
__global__ void scaleVecF32K(const float* __restrict__ src, float* __restrict__ dst, int n, float mul) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i] * mul;
}
__global__ void scaleQkvgV512K(const half* __restrict__ src, half* __restrict__ dst, int C, int wd) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)C * 4 * wd;
  if (idx >= total) return;
  const int col = (int)(idx % (size_t)(4 * wd));
  half v = src[idx];
  if (col >= 2 * wd && col < 3 * wd) v = __float2half(__half2float(v) * (1.f / 512.f));
  dst[idx] = v;
}
inline std::string qkvgWeightV512(const std::string& pre, int C, int Wd) {
  std::string key = pre + ".qkvg_v512~";
  if (!WH.count(key)) {
    std::string base = qkvgWeight(pre, C, Wd, false);
    const half* src = Wh(base);
    const size_t total = (size_t)C * 4 * Wd;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    half* d = cap == cudaStreamCaptureStatusNone ? poolAllocT<half>(total) : dallocT<half>(total);
    if (cap == cudaStreamCaptureStatusNone) WH_POOL.insert(d);
    scaleQkvgV512K<<<blocks(total), 256, 0, STREAM>>>(src, d, C, Wd);
    WLEN[key] = total;
    WH[key] = d;
  }
  return key;
}

// q and k LayerNormed over each token's whole heads x dimension row, two-pass, scale and offset
// (rf3's kq_norm: after the projection and its bias, before the key_dim scaling); a block per row.
// At Wd 768 in f16 (NW 6), 96 threads (3 warps) read/write 8 halves (uint4, 16 bytes) a lane with float4 __ldg
// scale/offset/qBias, halving the shared-memory reduction from 6 warps to 3 (rosettafold3 diffusion 470.5 -> 457.2 ms on 5CAJ)
#if LF_RF3_DIFF_TOK
// Token-grouped multi-sample kq_norm for Wd=768 in f16: loads scale/offset/qBias once per token across NS samples and overlaps via PDL.
__global__ void __launch_bounds__(96)
kqNormTok768K(half* __restrict__ qkvg, const float* __restrict__ qBias, const float* __restrict__ qs,
              const float* __restrict__ qo, const float* __restrict__ ks, const float* __restrict__ ko,
              int period, int ns) {
  __shared__ float2 red3[2][3];
  const int token = (int)blockIdx.x, side = (int)blockIdx.y, tx = (int)threadIdx.x, c = tx * 8;
  const int warp = tx >> 5, lane = tx & 31;
  const float* sc = side ? ks : qs;
  const float* of = side ? ko : qo;
  const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c));
  const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
  const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
  const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
  float4 qb0{}, qb1{};
  const bool doBias = !side && qBias;
  if (doBias) {
    qb0 = __ldg(reinterpret_cast<const float4*>(qBias + c));
    qb1 = __ldg(reinterpret_cast<const float4*>(qBias + c + 4));
  }
  PDL_WAIT();
  PDL_TRIGGER();
  for (int sm = 0; sm < ns; ++sm) {
    const int sb = sm & 1;
    const size_t r = (size_t)sm * period + token;
    half* row = qkvg + (r * 4 + side) * 768;
    const uint4 x8 = *reinterpret_cast<const uint4*>(row + c);
    const half2* xh = reinterpret_cast<const half2*>(&x8);
    float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]), x2 = __half22float2(xh[2]), x3 = __half22float2(xh[3]);
    if (doBias) {
      x0 = __half22float2(__floats2half2_rn(x0.x + qb0.x, x0.y + qb0.y));
      x1 = __half22float2(__floats2half2_rn(x1.x + qb0.z, x1.y + qb0.w));
      x2 = __half22float2(__floats2half2_rn(x2.x + qb1.x, x2.y + qb1.y));
      x3 = __half22float2(__floats2half2_rn(x3.x + qb1.z, x3.y + qb1.w));
    }
    float s = (x0.x + x0.y + x1.x + x1.y) + (x2.x + x2.y + x3.x + x3.y);
    float ss = (x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y) +
               (x2.x * x2.x + x2.y * x2.y + x3.x * x3.x + x3.y * x3.y);
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if (!lane) red3[sb][warp] = make_float2(s, ss);
    __syncthreads();
    const float invW = 1.f / 768.f, m = (red3[sb][0].x + red3[sb][1].x + red3[sb][2].x) * invW;
    const float inv = rsqrtf(fmaxf((red3[sb][0].y + red3[sb][1].y + red3[sb][2].y) * invW - m * m, 0.f) + 1e-5f);
    uint4 o8; half2* oh = reinterpret_cast<half2*>(&o8);
    oh[0] = __floats2half2_rn((x0.x - m) * inv * s0.x + o0.x, (x0.y - m) * inv * s0.y + o0.y);
    oh[1] = __floats2half2_rn((x1.x - m) * inv * s0.z + o0.z, (x1.y - m) * inv * s0.w + o0.w);
    oh[2] = __floats2half2_rn((x2.x - m) * inv * s1.x + o1.x, (x2.y - m) * inv * s1.y + o1.y);
    oh[3] = __floats2half2_rn((x3.x - m) * inv * s1.z + o1.z, (x3.y - m) * inv * s1.w + o1.w);
    *reinterpret_cast<uint4*>(row + c) = o8;
  }
}
#endif
template <class T, int NW = 0>
__global__ void __launch_bounds__((NW == 6 && std::is_same_v<T, half>) ? 96 : (NW ? NW * 32 : 1024), NW == 6 ? 8 : 1)
kqNormVecK(T* __restrict__ qkvg, const float* __restrict__ qBias, const float* __restrict__ qs,
           const float* __restrict__ qo, const float* __restrict__ ks, const float* __restrict__ ko, int Wd) {
  if constexpr (NW == 6 && std::is_same_v<T, half>) {
    __shared__ float2 red3[3];
    int side = blockIdx.y, tx = threadIdx.x, c = tx * 8;
    half* row = qkvg + ((size_t)blockIdx.x * 4 + side) * 768;
    const float* sc = side ? ks : qs;
    const float* of = side ? ko : qo;
    uint4 x8 = *reinterpret_cast<const uint4*>(row + c);
    float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c)), s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
    float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c)), o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
    const half2* xh = reinterpret_cast<const half2*>(&x8);
    float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]), x2 = __half22float2(xh[2]), x3 = __half22float2(xh[3]);
    if (!side && qBias) {
      float4 qb0 = __ldg(reinterpret_cast<const float4*>(qBias + c)), qb1 = __ldg(reinterpret_cast<const float4*>(qBias + c + 4));
      x0 = __half22float2(__floats2half2_rn(x0.x + qb0.x, x0.y + qb0.y));
      x1 = __half22float2(__floats2half2_rn(x1.x + qb0.z, x1.y + qb0.w));
      x2 = __half22float2(__floats2half2_rn(x2.x + qb1.x, x2.y + qb1.y));
      x3 = __half22float2(__floats2half2_rn(x3.x + qb1.z, x3.y + qb1.w));
    }
    float s = (x0.x + x0.y + x1.x + x1.y) + (x2.x + x2.y + x3.x + x3.y);
    float ss = (x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y) +
               (x2.x * x2.x + x2.y * x2.y + x3.x * x3.x + x3.y * x3.y);
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    if ((tx & 31) == 0) red3[tx >> 5] = make_float2(s, ss);
    __syncthreads();
    float2 r0 = red3[0], r1 = red3[1], r2 = red3[2];
    float invW = 1.f / 768.f, m = (r0.x + r1.x + r2.x) * invW;
    float inv = rsqrtf(fmaxf((r0.y + r1.y + r2.y) * invW - m * m, 0.f) + 1e-5f);
    uint4 o8; half2* oh = reinterpret_cast<half2*>(&o8);
    oh[0] = __floats2half2_rn((x0.x - m) * inv * s0.x + o0.x, (x0.y - m) * inv * s0.y + o0.y);
    oh[1] = __floats2half2_rn((x1.x - m) * inv * s0.z + o0.z, (x1.y - m) * inv * s0.w + o0.w);
    oh[2] = __floats2half2_rn((x2.x - m) * inv * s1.x + o1.x, (x2.y - m) * inv * s1.y + o1.y);
    oh[3] = __floats2half2_rn((x3.x - m) * inv * s1.z + o1.z, (x3.y - m) * inv * s1.w + o1.w);
    *reinterpret_cast<uint4*>(row + c) = o8;
    return;
  }
  __shared__ float2 red[NW ? NW : 32];
  int side = blockIdx.y, tx = threadIdx.x, c = tx * 4, nw = NW ? NW : (int)(blockDim.x >> 5), WW = NW ? NW * 128 : Wd;
  T* row = qkvg + ((size_t)blockIdx.x * 4 + side) * WW;
  const float* sc = side ? ks : qs;
  const float* of = side ? ko : qo;
  float4 x = load4(row + c), s4 = *(const float4*)(sc + c), o4 = *(const float4*)(of + c);
  if (!side && qBias) {
    float4 qb = *(const float4*)(qBias + c);
    x.x = toF(fromF<T>(x.x + qb.x)); x.y = toF(fromF<T>(x.y + qb.y));
    x.z = toF(fromF<T>(x.z + qb.z)); x.w = toF(fromF<T>(x.w + qb.w));
  }
  float s = x.x + x.y + x.z + x.w;
  float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  if ((tx & 31) == 0) red[tx >> 5] = make_float2(s, ss);
  __syncthreads();
  float ts = 0.f, tss = 0.f;
#pragma unroll
  for (int w = 0; w < nw; ++w) { float2 rv = red[w]; ts += rv.x; tss += rv.y; }
  float invW = 1.f / WW, m = ts * invW;
  float inv = rsqrtf(fmaxf(tss * invW - m * m, 0.f) + 1e-5f);
  store4(row + c, (x.x - m) * inv * s4.x + o4.x, (x.y - m) * inv * s4.y + o4.y,
         (x.z - m) * inv * s4.z + o4.z, (x.w - m) * inv * s4.w + o4.w);
}
template <class T>
__global__ void __launch_bounds__(256) kqNormK(T* qkvg, const float* qBias, const float* qs, const float* qo,
                                               const float* ks, const float* ko, int Wd) {
  __shared__ float redM[8], redV[8];
  int side = blockIdx.y, tx = threadIdx.x;
  T* x = qkvg + ((size_t)blockIdx.x * 4 + side) * Wd;
  const float* sc = side ? ks : qs;
  const float* of = side ? ko : qo;
  const float* qb = side ? nullptr : qBias;
  auto blockSum = [&](float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if ((tx & 31) == 0) red[tx >> 5] = v;
    __syncthreads();
    float t = 0; for (int w = 0; w < 8; ++w) t += red[w];
    return t;
  };
  float s = 0;
  for (int c = tx; c < Wd; c += 256) {
    float v = toF(x[c]);
    if (qb) { v = toF(fromF<T>(v + qb[c])); x[c] = fromF<T>(v); }
    s += v;
  }
  float mean = blockSum(s, redM) / Wd, q = 0;
  for (int c = tx; c < Wd; c += 256) { float d = toF(x[c]) - mean; q += d * d; }
  float inv = rsqrtf(blockSum(q, redV) / Wd + 1e-5f);
  for (int c = tx; c < Wd; c += 256) x[c] = fromF<T>((toF(x[c]) - mean) * inv * sc[c] + of[c]);
}
// super block sb's biases from the f16 LayerNorm'd pair, into the buffers its blocks share with every other
// super block's (see TransformerCache::pn16): row chunks of the projection, laid out as the flash kernel reads
inline void refreshSuperBlockBias(int sb, int n) {
  TransformerCache& tc = TCACHE;
  int ps = tc.perSuper, heads = tc.heads, Cz = tc.Cz;
  int ri = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * std::max(Cz, ps * heads))));
  std::string w = "diffusion.transformer.superBlocks." + std::to_string(sb) + ".pairLogitsProjection";
  SuperBias sp{};
  if (ps > 8) { fprintf(stderr, "a super block of %d blocks (8 at most)\n", ps); lfExit(1); }
  for (int b = sb * ps; b < (sb + 1) * ps; ++b)
    sp.p[b % ps] = b < tc.nblocks ? (tc.biasIsE8 ? reinterpret_cast<half*>(tc.biasE8[b]) : tc.biasHalf[b]) : nullptr;
  // (several GPUs on a sharded pair: this rank's query rows, pn16 holding them from 0, each plane rowsB high)
  const int rowsB = sh::DLO >= 0 ? sh::DROWS : n;
  if (Cz == 128 && ps * heads == 64 && tc.stride % 8 == 0) {   // (AF3's: 128 channels, 4 blocks of 16 heads)
    constexpr int smem = (64 * (128 + 8) + 128 * (64 + 8)) * 2;
    if (rowsB) {
      if (tc.biasIsE8) pairBiasSuperK<128, 64, true><<<dim3((unsigned)((tc.stride + 63) / 64), (unsigned)rowsB), 128, smem, STREAM>>>(
                         tc.pn16, Wh(w), sp, heads, n, tc.stride, 0, rowsB);
      else             pairBiasSuperK<128, 64, false><<<dim3((unsigned)((tc.stride + 63) / 64), (unsigned)rowsB), 128, smem, STREAM>>>(
                         tc.pn16, Wh(w), sp, heads, n, tc.stride, 0, rowsB);
    }
    if (!tc.biasIsE8) for (int k = 0; k < ps; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
    return;
  }
  float* flatc = scratch<float>("dt.flat", (size_t)ri * n * ps * heads);
  for (int i0 = 0; i0 < rowsB; i0 += ri) {
    int r = std::min(ri, rowsB - i0); size_t rows = (size_t)r * n;
    linear<half, float>(tc.pn16 + (size_t)i0 * n * Cz, flatc, rows, Cz, ps * heads, w);
    // (a last super block short of ps blocks: its missing blocks' heads are computed and not stored)
    const int smem = 32 * (ps * heads + 1) * 4;
    static LF_TLS int granted = 0;
    if (smem > 48 * 1024 && smem > granted) { smemAttr(flatToBiasSuperK, smem); granted = smem; }
    flatToBiasSuperK<<<dim3((unsigned)((tc.stride + 31) / 32), (unsigned)r), 256, smem, STREAM>>>(flatc, sp, ps, heads, n, tc.stride, i0,
                                                                                               rowsB);
  }
  for (int k = 0; k < ps; ++k) addExtraBiasHalf(sp.p[k], heads, n, tc.stride);
}
// block b's biases alone (TransformerCache::oneBlock): its 16 heads' columns of the super block's projection
inline void refreshBlockBias(int b, int n) {
  TransformerCache& tc = TCACHE;
  const int ps = tc.perSuper, heads = tc.heads, rowsB = sh::DLO >= 0 ? sh::DROWS : n;
  const std::string w = "diffusion.transformer.superBlocks." + std::to_string(b / ps) + ".pairLogitsProjection";
  SuperBias sp{}; sp.p[0] = tc.biasIsE8 ? reinterpret_cast<half*>(tc.biasE8[b]) : tc.biasHalf[b];
  constexpr int smem = (64 * (128 + 8) + 128 * (16 + 8)) * 2;
  if (rowsB) {
    if (tc.biasIsE8) pairBiasSuperK<128, 16, true><<<dim3((unsigned)((tc.stride + 63) / 64), (unsigned)rowsB), 128, smem, STREAM>>>(
                       tc.pn16, Wh(w) + (size_t)(b % ps) * heads, sp, heads, n, tc.stride, 0, rowsB, ps * heads);
    else             pairBiasSuperK<128, 16, false><<<dim3((unsigned)((tc.stride + 63) / 64), (unsigned)rowsB), 128, smem, STREAM>>>(
                       tc.pn16, Wh(w) + (size_t)(b % ps) * heads, sp, heads, n, tc.stride, 0, rowsB, ps * heads);
  }
  if (!tc.biasIsE8) addExtraBiasHalf(tc.biasHalf[b], heads, n, tc.stride);
}
// several GPUs, the tokens split (one sample): this rank's rows [lo, hi) of k and v (qkvg's columns [Wd, 3Wd)) written into
// every other rank's inbox - PUSHED, as every exchange here (a read of another GPU's memory through a PCIe host bridge ran
// at a thirtieth of a write: sharded.cuh's triangle)
struct PushRows { void* p[mg::MAX_RANKS]; int world, rank, lo, hi; };
inline PushRows pushRows(const mg::Shared& s, int n) {
  PushRows pr{}; pr.world = mg::WORLD; pr.rank = mg::RANK;
  for (int r = 0; r < mg::WORLD; ++r) pr.p[r] = s.peer[r];
  sh::rowsOf(n, mg::RANK, pr.lo, pr.hi); pr.hi = std::min(pr.hi, n);
  return pr;
}
__global__ void pushKvK(PushRows pr, const half* __restrict__ qkvg, int Wd) {
  const int per = 2 * Wd / 8, rows = pr.hi - pr.lo;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (rows <= 0 || t >= (size_t)rows * per * (pr.world - 1)) return;
  const int v = (int)(t % per), row = pr.lo + (int)(t / per % rows), k = 1 + (int)(t / per / rows);
  *(uint4*)((half*)pr.p[(pr.rank + k) % pr.world] + (size_t)row * 2 * Wd + (size_t)v * 8) =
    *(const uint4*)(qkvg + (size_t)row * 4 * Wd + Wd + (size_t)v * 8);
}
// the other ranks' k and v from this rank's inbox ([n][2 Wd]) into its qkvg (columns [Wd, 3Wd)), every row but its own
__global__ void inboxKvK(const half* __restrict__ inbox, half* __restrict__ qkvg, int n, int Wd, int lo, int hi) {
  const int per = 2 * Wd / 8;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * per) return;
  const int row = (int)(t / per), v = (int)(t % per);
  if (row >= lo && row < hi) return;
  *(uint4*)(qkvg + (size_t)row * 4 * Wd + Wd + (size_t)v * 8) = *(const uint4*)(inbox + (size_t)row * 2 * Wd + (size_t)v * 8);
}
// ...and this rank's rows of a row-major f32 tensor (`width` floats a row) into every other rank's
__global__ void pushRowsF32K(PushRows pr, const float* __restrict__ x, size_t width) {
  const size_t rowsF = (size_t)(pr.hi - pr.lo) * width;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (pr.hi <= pr.lo || t >= rowsF * (pr.world - 1)) return;
  const size_t at = (size_t)pr.lo * width + t % rowsF;
  ((float*)pr.p[(pr.rank + 1 + (int)(t / rowsF)) % pr.world])[at] = x[at];
}
// ...and every other rank's rows of the transformer's output (f32 [n][C]), for the decoder
struct PeerAct { const float* p[mg::MAX_RANKS]; int lo[mg::MAX_RANKS]; int world, rank; };
__global__ void gatherActK(PeerAct pa, float* __restrict__ act, int n, int C) {
  const int per = C / 4;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * per) return;
  const int row = (int)((t / per + pa.lo[pa.rank]) % n), v = (int)(t % per);     // (from this rank's own rows)
  int r = 0;
  while (r + 1 < pa.world && row >= pa.lo[r + 1]) ++r;
  if (r == pa.rank) return;
  *(float4*)(act + (size_t)row * C + v * 4) = *(const float4*)(pa.p[r] + (size_t)row * C + v * 4);
}
// several GPUs on a sharded pair: the diffusion's tokens split over the ranks (diffusionTransformer, denoiseCore) - one
// sample, the f16 path, and not rf3's block wiring (its transition reads the block's input; the queries alone split there)
inline bool splitTokens() {
  return sh::DLO >= 0 && NS == 1 && DIFF_HALF && mg::WORLD > 1 && !M.flag("diffusion.transformer.noResidual");
}
// the split-token diffusion's shared buffers, made before the preparation sizes what it keeps by the room left (the
// per-block biases it holds took the last of a 10,127-token rank's 40 GB, and the buffers asked for in the first step
// found none)
inline void diffusionSharedBuffers(int n) {
  const std::string Tn = "diffusion.transformer";
  const int C = (int)M.meta(Tn + ".channels"), Wd = (int)M.meta(Tn + ".heads") * (int)M.meta(Tn + ".dimension");
  for (int k = 0; k < 2; ++k) mg::shared("sh.dt.qkvg" + std::to_string(k), (padRows16((size_t)n) + 128) * 4 * Wd * sizeof(half));
  for (int k = 0; k < 2; ++k) mg::shared("sh.dt.kv" + std::to_string(k), (size_t)n * 2 * Wd * sizeof(half));
  mg::shared("sh.dt.act", (size_t)n * C * 4);
  mg::shared("sh.dn.upd", (size_t)n * (int)M.meta("batch.dense") * 3 * 4);
}
// DT_PHASE 1: the conditioning's projections alone (gNorm, gRaw - what the step can make on a second stream beside the atom
// encoder, which reads neither); 2: everything after them; 0: both
inline LF_TLS int DT_PHASE = 0;
// The e4m3 scales (x16 AdaLN, x0.25 Chai-1 / x4 other gated per H100A 9f03227 ATP audit).
inline float adaln8Scale() { static const float s = 16.f; return s; }
inline float down8Scale() {
  return ADA_RAW ? 0.25f : 4.f;
}
// DT_FORK: a block whose transition reads the block's INPUT (noResidual: Chai-1, RoseTTAFold 3) runs it on the second
// stream beside its attention
inline LF_TLS bool DT_FORK = false;
// GeForce / Workstation Blackwell (12.0), --approx only: the token transformer's four projections (query/key/value/gate, attention output, up, down) with
// their sums held in f16 (CUBLAS_COMPUTE_16F: twice the f32-sum tensor rate on sm_120; skipped on 273 GB/s sm_121 UMA where the scan costs +95 ms) in place of linear<>'s f32 ones. Their products are
// scanned for an f16 Inf or NaN (exponent bits 0x7C00) as each GEMM ends - NOT left to the residual stream to carry: a sigmoid, a softmax weight
// or a SwiGLU can swallow an Inf - and one is flagged into fl90::pvOvfDev(), so af3.cu runs the group again with f32 sums (PV_HACC_OFF).
// -DLF_DIFF_BLK16_SM12=0 leaves every projection as it was.
#ifndef LF_DIFF_BLK16_SM12
#define LF_DIFF_BLK16_SM12 1
#endif
#ifndef LF_DIFF_BLK16_SM89
#define LF_DIFF_BLK16_SM89 0
#endif
#include "mx8diff12.h"
#if LF_MXFP8_DIFF_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include "mx8diff12host.cuh"
#endif
inline bool diffBlk16Active() {     // (not cached: PV_HACC_OFF is set by the redo)
#if (LF_DIFF_BLK16_SM12 || LF_DIFF_BLK16_SM89) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
  const int cc = ccOf();
  return haccAllowed() && lfmath::allowApprox() && ((LF_DIFF_BLK16_SM12 && cc == 120) || (LF_DIFF_BLK16_SM89 && cc == 89)) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
  return false;
#endif
}
#if LF_DIFF_BLK16_SM12 || LF_DIFF_BLK16_SM89
// one flag a launch: any f16 in y[0, n) with an all-ones exponent (Inf, NaN) sets *flag
__global__ void __launch_bounds__(256) nonFiniteH16K(const half* y, size_t n, unsigned* flag) {
  const size_t t = (size_t)blockIdx.x * 256 + threadIdx.x, stride = (size_t)gridDim.x * 256;
  bool bad = false;
  if ((reinterpret_cast<uintptr_t>(y) & 15) == 0 && (n & 7) == 0) {
    const uint4* v = reinterpret_cast<const uint4*>(y);
    for (size_t i = t; i < n / 8; i += stride) {
      const uint4 u = v[i];
      bad |= __vcmpeq2(u.x & 0x7C007C00u, 0x7C007C00u) != 0 || __vcmpeq2(u.y & 0x7C007C00u, 0x7C007C00u) != 0 ||
             __vcmpeq2(u.z & 0x7C007C00u, 0x7C007C00u) != 0 || __vcmpeq2(u.w & 0x7C007C00u, 0x7C007C00u) != 0;
    }
  } else {
    const unsigned short* v = reinterpret_cast<const unsigned short*>(y);
    for (size_t i = t; i < n; i += stride) bad |= (v[i] & 0x7C00u) == 0x7C00u;
  }
  if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0) atomicExch(flag, 1u);
}
#endif
// linear<T, T> for the token transformer's projections. `on`: diffBlk16Active() at a transformer of 768 channels, not sharded. Anything the
// 16-bit form cannot take (a plan cuBLAS refuses, a first call inside a graph capture before the flag exists) is linear<>'s.
template <class T>
inline void diffLinear16F(bool on, const T* X, T* Y, size_t rows, int in, int out, const std::string& w,
                          bool transposed = false, float beta = 0.f, float alpha = 1.f) {
#if LF_DIFF_BLK16_SM12 || LF_DIFF_BLK16_SM89
  if constexpr (std::is_same_v<T, half>) {
    static LF_TLS unsigned* ovf = nullptr;
    if (on && rows && beta == 0.f && lenW(w) == (size_t)in * out && !(!ovf && capturingNow())) {
      if (!ovf) ovf = fl90::pvOvfDev();
      const __half a = __float2half(alpha), b = __float2half(beta);
      const cublasStatus_t st = cublasGemmEx(H, transposed ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, in, &a,
                                             Wh(w), CUDA_R_16F, transposed ? in : out, X, CUDA_R_16F, in, &b,
                                             Y, CUDA_R_16F, out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st == CUBLAS_STATUS_SUCCESS) {
        const size_t n = rows * (size_t)out;
        nonFiniteH16K<<<(unsigned)std::min<size_t>((n / 8 + 255) / 256, 1024), 256, 0, STREAM>>>(Y, n, ovf);
        fl90::PV_HACC_USED = true;
        return;
      }
    }
  }
#else
  (void)on;
#endif
  linear<T, T>(X, Y, rows, in, out, w, transposed, beta, alpha);
}
#include "diffglu80.cuh"
template <class T>
void diffusionTransformer(float* act, const float* cond, const float* mask, int n) {
  const std::string Tn = "diffusion.transformer";
  TransformerCache& tc = TCACHE;
  int C = (int)M.meta(Tn + ".channels"), Cc = (int)M.meta(Tn + ".condChannels");
  int heads = (int)M.meta(Tn + ".heads"), D = (int)M.meta(Tn + ".dimension"), Wd = heads * D;
  int perSuper = (int)M.meta(Tn + ".blocksPerSuperBlock"), factor = (int)M.meta(Tn + ".transitionFactor");
  size_t pairs = (size_t)n * n;
  int ldn = tc.nblocks * 4 * C, ldr = tc.nblocks * 2 * C;
  size_t rows = (size_t)n * NS;                    // every sample's tokens; the conditioning is shared
  // every block's conditioning, two GEMMs over [x | 1] (the biases are the weights' last row)
  int Ca = (Cc + 1 + 7) / 8 * 8;
  // several GPUs on a sharded pair, one sample: the TOKENS split - each rank runs every per-token step (the adaptive
  // norms, the projections, the transitions, the conditioning's GEMMs) on its own rows [lo, lo + held) and its query
  // rows of the attention, gathering only every other rank's k and v a block; the output's rows gathered at the end.
  // (Before: only the attention's queries split, and the per-token GEMMs - as much time again - ran whole on every
  // rank: the transformer 1.6x faster on eight.) lo is a multiple of 16; the GEMMs take the padded share.
  const bool tok = std::is_same_v<T, half> && splitTokens();
  int tlo = 0, thi = n; if (tok) sh::rowsOf(n, mg::RANK, tlo, thi);
  const int held = tok ? sh::DROWS : n;              // this rank's real rows
  auto at = [&](auto* p, size_t ld) { return tok ? p + (size_t)tlo * ld : p; };
  bool preG = false;
  if constexpr (std::is_same_v<T, half>) preG = DT_PRE_ON && DT_PRE_GN && !tok;
  T* gNorm = nullptr; T* gRaw = nullptr;
  if constexpr (std::is_same_v<T, half>) {
    gNorm = preG ? DT_PRE_GN : scratch<T>("dt.gNorm", (size_t)n * ldn);
    gRaw = preG ? DT_PRE_GR : scratch<T>("dt.gRaw", (size_t)n * ldr);
  } else {
    gNorm = scratch<T>("dt.gNorm", (size_t)n * ldn);
    gRaw = scratch<T>("dt.gRaw", (size_t)n * ldr);
  }
  if (held && DT_PHASE != 2 && !preG) {
    T* cn = scratch<T>("dt.cn", (size_t)n * Ca);
    T* condT = scratch<T>("dt.condT", (size_t)n * Ca);
    layerNormPlainOnesK<T><<<(unsigned)((held + 7) / 8), 256, 0, STREAM>>>(at(cond, Cc), at(cn, Ca), at(condT, Ca), held, Cc, Ca);
    // (a Hopper card's FP8 forms: the step's two conditioning products - every block's adaptive-LayerNorm scale, shift and gates
    // from the tokens' conditioning, 384 -> 73,728 and 36,864 columns - as e4m3 GEMMs: both inputs converted by one kernel at x4,
    // the weights e4m3. cuBLASLt is 33.4 -> 24.1 and 16.7 -> 12.2 us a call at 256 tokens, 54.8 -> 39.3 and 29.2 -> 21.9 at 512.
    // Emulated at x2 and x8: 5CAJ 0.03 A from the fold beside it; x32 clips and loses 8 pLDDT)
    bool cond8 = false;
    if constexpr (std::is_same_v<T, half>) {
      // (OFF unless AF3_COND8=1: AlphaFold 3 itself is 0.03-0.04 A from its fold with it and its gate cases hold, but the
      // family's do not all - boltz2-5caj-template 0.285 -> 0.370 A, three 6mrr cases 0.05-0.12 A - for 1-2% of the diffusion)
      // (an RTX Blackwell card, AlphaFold 3 ITSELF: on - one product of the two, below. There the two products are 9% of the diffusion in f16 - 72 us each at
      // 384 tokens - and AlphaFold 3 does not move with them e4m3: 5CAJ with its alignment 0.034-0.043 A from the exact fold
      // over six seeds where it was 0.024-0.038, its kitchen-sink case pLDDT 80.9 / 81.2 / 77.4 over eight seeds (as shipped /
      // with them / exact). Protenix-2, Boltz-2 and Chai-1 move 0.1-0.7 A, and five other dialects' 6mrr cases cross their
      // tolerance, so only the model with no dialect flag but translateConformers - a bundle that gains one falls back to f16.)
      static int af3Own = -1;
      static const bool ownHook = (FORGET_HOOKS.push_back([] { af3Own = -1; }), true);
      (void)ownHook;
      if (af3Own < 0) {
        af3Own = 1;
        for (auto& kv : M.index)
          if (kv.first.rfind("trunk.dialect.", 0) == 0 && kv.second.value != 0 && kv.first != "trunk.dialect.translateConformers") { af3Own = 0; break; }
      }
      static const int c8env = -1;
      static const bool blackwell8 = fp8Tensor() && ccMajor() == 12;
      // (...and on a Hopper card, AlphaFold 3 itself, the same way - and, since the RTX PRO 6000 agent's retraction below, the
      // same HALF: the gates' product alone)
      const bool on = c8env >= 0 ? c8env != 0 && (fp8Denoiser() || blackwell8) : (blackwell8 || fp8Denoiser()) && af3Own == 1;
      // 🔴 ...and by default only the SECOND product (the gates' and biases', wRaw: bit 2), the scale-and-shift product (wNorm:
      // bit 1) staying f16. With wNorm e4m3, AlphaFold 3's kitchen-sink case kept its pLDDT and its CA trace and lost LIGAND
      // BOND GEOMETRY: mean deviation over eight seeds 0.0478 A in f16, 0.0532 with both products e4m3 (worse on 6 of 8),
      // 0.0539 with wNorm alone, 0.0476 with wRaw alone (the exact path: 0.0469). A pLDDT and a CA RMSD do not see it - bonds.py
      // does. AF3_COND8=1 is both products, as it was (and all a Hopper card is offered); =2 this form; =0 neither.
      const int part = c8env == 1 ? 3 : 2;
      if (on && !tok && held >= 64 && (Ca & 7) == 0) {
        const int Kp = (Ca + 31) / 32 * 32;
        static std::map<const half*, std::pair<uint8_t*, float>> packed8;      // (by the weight, as ptc::kMajor's: forgotten with it)
        static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
        (void)hook;
        auto pack = [&](const std::string& wn, int N) -> std::pair<uint8_t*, float>& {
          const half* w = Wh(wn);
          auto& w8 = packed8[w];
          if (!w8.first) {                                 // [N (n)][Ca (k)] e4m3 at a power of two
            const half* km = ptc::kMajor(w, Ca, N);
            const size_t e = (size_t)N * Ca, ep = (size_t)N * Kp;
            const float mx = tri90::absMaxH(km, e);
            w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            w8.first = tri90_wpool8(ep);
            condW8K<<<blocks(ep), 256, 0, STREAM>>>(km, w8.first, w8.second, (size_t)N, Ca, Kp);
          }
          return w8;
        };
        auto& wn8 = pack(tc.wNorm, ldn); auto& wr8 = pack(tc.wRaw, ldr);
        const size_t ne = (size_t)held * Kp;
        uint8_t* c8 = scratch<uint8_t>("dt.cond8", 2 * ne);
        // (the operands' scale from their own range, measured at the model's first eager step with a factor of four to spare:
        // AlphaFold 3's conditioning fits x4, Boltz-2's does not - at a fixed x4 its 6mrr lost 3.7 pLDDT)
        static std::map<const half*, float> scales;
        static const bool hook2 = (FORGET_HOOKS.push_back([] { scales.clear(); }), true);
        (void)hook2;
        float& sc = scales[Wh(tc.wNorm)];
        if (sc == 0.f) {
          cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
          CK(cudaStreamIsCapturing(STREAM, &cap));
          if (cap == cudaStreamCaptureStatusNone) {
            const float mx = std::max(tri90::absMaxH(ADA_RAW ? condT : cn, (size_t)held * Ca), tri90::absMaxH(condT, (size_t)held * Ca));
            sc = mx > 0 ? exp2f(floorf(log2f(112.f / mx))) : 1.f;
          }
        }
        if (sc > 0.f) {
        condE8K<<<blocks(ne / 8), 256, 0, STREAM>>>(ADA_RAW ? condT : cn, condT, c8, c8 + ne, (size_t)held, Ca, Kp, sc);
        if (part & 1) fp8GemmTN(ldn, (int)held, Kp, 1.f / (sc * wn8.second), wn8.first, Kp, 0, c8, Kp, 0, gNorm, ldn, 0, 1, CUDA_R_16F);
        else linear<T, T>(ADA_RAW ? at(condT, Ca) : at(cn, Ca), at(gNorm, ldn), held, Ca, ldn, tc.wNorm);
        if (part & 2) fp8GemmTN(ldr, (int)held, Kp, 1.f / (sc * wr8.second), wr8.first, Kp, 0, c8 + ne, Kp, 0, gRaw, ldr, 0, 1, CUDA_R_16F);
        else linear<T, T>(at(condT, Ca), at(gRaw, ldr), held, Ca, ldr, tc.wRaw);
        }
        cond8 = sc > 0.f;
      }
    }
    if (!cond8) {
    linear<T, T>(ADA_RAW ? at(condT, Ca) : at(cn, Ca), at(gNorm, ldn), held, Ca, ldn, tc.wNorm);      // (chai: the raw conditioning)
    linear<T, T>(at(condT, Ca), at(gRaw, ldr), held, Ca, ldr, tc.wRaw);
    }
  }
  if (DT_PHASE == 1) return;
  // the key mask once per sample (the flash kernel reads it per row of its batch)
  const float* maskRows = mask;
  // (read only by the f16 flash path, and only when some token is masked: otherwise 5 copies a step never read)
  if (NS > 1 && !(std::is_same_v<T, half> && MASK_ALL_ONES)) {
    float* mr = scratch<float>("dt.maskRows", rows);
    for (int k = 0; k < NS; ++k) CK(cudaMemcpyAsync(mr + (size_t)k * n, mask, n * 4, cudaMemcpyDeviceToDevice, STREAM));
    maskRows = mr;
  }
  size_t prows = std::is_same_v<T, half> ? padRows16(rows) : rows;   // the fast path's GEMM rows
  const size_t grows = tok ? (size_t)(thi - tlo) : prows;              // ...this rank's
  const int krows = tok ? held : (int)rows;                            // the row-wise kernels' rows
  T* x = scratch<T>("dt.x", prows * C);
  // (split tokens: two shared qkvg buffers, block b's in b % 2 - a peer still reading block b's k and v when this rank
  // writes block b + 1's touches the other, and block b + 2's waits behind block b + 1's fence)
  mg::Shared* qS[2] = { nullptr, nullptr };
  if (tok) for (int k = 0; k < 2; ++k) qS[k] = &mg::shared("sh.dt.qkvg" + std::to_string(k), (prows + 128) * 4 * Wd * sizeof(T));
  // (and two inboxes, [n][2 Wd] k and v, that only the other ranks' pushes write and this rank's copy after the fence
  // reads: pushed straight into the peers' qkvg the k and v came out differently run to run - the fold 0.2-0.33 A apart)
  mg::Shared* kvS[2] = {};
  if (tok) for (int k = 0; k < 2; ++k) kvS[k] = &mg::shared("sh.dt.kv" + std::to_string(k), (size_t)n * 2 * Wd * sizeof(T));
  T* qkvg = tok ? (T*)qS[0]->local : scratch<T>("dt.qkvg", (prows + 128) * 4 * Wd);
  // (the precise path's alone: the f16 path's flash kernel holds no [heads, n, n] logits)
  float* logits = std::is_same_v<T, half> ? nullptr : scratch<float>("dt.logits", (size_t)heads * pairs);
  T* P = std::is_same_v<T, half> ? nullptr : scratch<T>("dt.P", (size_t)heads * pairs);
  // (several GPUs on a sharded pair: o shared, each rank's query rows all-gathered - sized for ten samples, the batch's most)
  const bool shardedQ = sh::DLO >= 0;
  if (shardedQ && (NS > 10 || !std::is_same_v<T, half>)) { fprintf(stderr, "a sharded pair's token attention: the f16 path, ten samples at most\n"); lfExit(1); }
  mg::Shared* oS = shardedQ && !tok ? &mg::shared("sh.dt.o", (std::is_same_v<T, half> ? padRows16((size_t)n * 10) : (size_t)n * 10) * Wd * sizeof(T)) : nullptr;
  T* o = oS ? (T*)oS->local : scratch<T>("dt.o", prows * Wd);
  T* att = scratch<T>("dt.att", prows * C);
  // rf3's block wiring: the transition reads the block's INPUT (both still add to act)
  bool noResidual = M.flag(Tn + ".noResidual");
  T* tn = noResidual ? scratch<T>("dt.tn", prows * C) : x;
  int I = C * factor;
  bool anyUp = hasW(Tn + ".superBlocks.0.blocks.0.ffwAToB");
  T* wide = scratch<T>("dt.wide", prows * (anyUp ? 3 : 2) * I);
  T* gated = scratch<T>("dt.gated", prows * I);
  T* proj = scratch<T>("dt.proj", prows * C);
  zeroOnce(x, prows * C * sizeof(T)); zeroOnce(o, prows * Wd * sizeof(T));
  if (noResidual) zeroOnce(tn, prows * C * sizeof(T));
  zeroOnce(gated, prows * I * sizeof(T));
  if (tok) for (int k = 0; k < 2; ++k) zeroOnce(qS[k]->local, (prows + 128) * 4 * Wd * sizeof(T));

  const bool useAct16 = std::is_same_v<T, half> && DT_DEFER_LAST && !tok && !noResidual && !ADA_RAW && C == 768 && dtAct16On();
  __nv_bfloat16* actBf = useAct16 ? scratch<__nv_bfloat16>("dt.actBf", rows * C) : nullptr;
  const bool useDiffI8 = std::is_same_v<T, half> && !tok && !shardedQ && krows >= 64 && diffi8::active();
  int8_t* i8Q   = useDiffI8 ? scratch<int8_t>("dt.i8q", prows * C) : nullptr;
  float*  i8QSc = useDiffI8 ? scratch<float>("dt.i8qsc", prows + 16) : nullptr;
  int8_t* i8O   = useDiffI8 ? scratch<int8_t>("dt.i8o", prows * Wd) : nullptr;
  float*  i8OSc = useDiffI8 ? scratch<float>("dt.i8osc", prows + 16) : nullptr;
  int8_t* i8T   = useDiffI8 ? scratch<int8_t>("dt.i8t", prows * C) : nullptr;
  float*  i8TSc = useDiffI8 ? scratch<float>("dt.i8tsc", prows + 16) : nullptr;
  int8_t* i8G   = useDiffI8 ? scratch<int8_t>("dt.i8g", prows * I) : nullptr;
  float*  i8GSc = useDiffI8 ? scratch<float>("dt.i8gsc", prows + 16) : nullptr;
  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  uint8_t* o8 = nullptr;       // (the attention's output e4m3, where the FP8 output projection takes it)
  for (int b = 0; b < tc.nblocks; ++b) {
    std::string B = Tn + ".superBlocks." + std::to_string(b / perSuper) + ".blocks." + std::to_string(b % perSuper);
    const T* g = gNorm + (size_t)b * 4 * C; const T* z = gRaw + (size_t)b * 2 * C;
    // the previous block's transition residual, fused with this block's first adaptive LN
    const T* zPrevAtt = b > 0 ? gRaw + (size_t)(b - 1) * 2 * C : nullptr;
    const T* zPrev = b > 0 ? gRaw + (size_t)(b - 1) * 2 * C + C : nullptr;
    if (tok) qkvg = (T*)qS[b % 2]->local;
    // (a block whose transition reads the block's INPUT - Chai-1, RoseTTAFold 3 - on a Hopper card: that second output written
    // e4m3 at x16 for upSwiglu90K, the fused FP8 widening + SwiGLU. AF3_NR8=0 for the f16 path)
    // (AF3_QKV_HYB=1 [default on Hopper 8-bit]: single-launch hybrid QKVg — Q+K exact FP16, V+G per-row/per-channel FP8,
    //  with x8+xSc fused into gatedAddAdaLnSamplesK/VecK; AF3_DT_QKV8=1 global-scale e4m3 diagnostic)
    bool nr8 = false, qkv8 = false, qkvHyb = false, qkvAllE8 = false; uint8_t *nrTn8 = nullptr, *x8 = nullptr; float* xSc = nullptr;
    const float qkv8Sc = []() { static const float s = 16.f; return s; }();
    bool kqNorm = hasW(B + ".queryLayerNormScale");
    // helixfold3 rotates q (its bias in) and k by the token's index (colabfold-jax SEQ_INDEX_ROPE), in the f16 [q | k | v | g] rows
    const bool rope = M.flag("trunk.dialect.seqIndexRope");
    const bool blk16 = std::is_same_v<T, half> && !tok && !shardedQ && C == 768 && diffBlk16Active();
    bool useO8 = false, useO8Lt = false, qkvOnly = false;
    if constexpr (std::is_same_v<T, half>) {
      static const bool on = fp8Denoiser() && true && true
                             && true;
      static const bool o8on = fp8Denoiser();
      static const int hybMode = 2;
      static const bool hybChai = true;
      static const int q8m = 0;
#ifndef LF_DIFF_OUT_E8
#define LF_DIFF_OUT_E8 1
#endif
      const bool tokenAttention = !tok && !shardedQ && MASK_ALL_ONES && D == 48 && tc.stride % 8 == 0 && !FLASH_QHI && tk90::use(n, NS) && krows >= 64;
      useO8Lt = LF_DIFF_OUT_E8 && diffE8Lt() && (ccOf() == 120 || (LF_TOK2R_SM89 && ccOf() == 89)) && !tc.biasIsE8 && !tok && !shardedQ && MASK_ALL_ONES &&
                D == 48 && C == 768 && Wd == 768 && tc.stride % 8 == 0 && !FLASH_QHI && (n < 1280 || flashGrid2ROut8For(n, NS)) &&
                krows >= 64 && NS <= (size_t)(65535 / heads) && fitsSmem(2 * faStage<48, 4, 48>()) &&
                flashGridHalfOut8Ready() && !(NS == 1 && n <= 192 && heads * ((n + 63) / 64) < 4 * 108);
      useO8 = (o8on && tokenAttention) || useO8Lt;
      // Chai-1's loader synthesizes a zero gatingQuery. Keep sigmoid(0) in tok90
      // and project just the three live matrices into contiguous rows.
      qkvOnly = tokenAttention && ADA_RAW && !kqNorm && !rope && grows > 1024 && tri90::smCount() == 114;
      nr8 = on && noResidual && !tok && !shardedQ && C == 768 && I == 1536 && krows >= 64 && (ldr % 4) == 0 && (ldn % 4) == 0
            && !hasW(B + ".ffwAToB") && upsw90::use((int)krows, C, I);
      if (nr8) { nrTn8 = scratch<uint8_t>("dt.tn8", prows * C); zeroOnce(nrTn8, prows * C); }
      qkv8 = (q8m == 1 || (diffE8Lt() && !anyUp)) && !tok && !shardedQ && C == 768 && krows >= 64 && grows > 0 && (ldr % 4) == 0 && (ldn % 4) == 0;
      // Hybrid FP16 Q/K + per-row/col E4M3 V/G via 144x192 warp-specialized persistent kernel (M > 1344)
      // and token-grid 8-channel dual AdaLN writer beats full-FP16 persistent QKV across L=400..1400.
      const bool hybSz = (hybMode >= 2) || (hybMode == 1 && krows <= 1500);
      qkvHyb = !qkv8 && fp8Denoiser() && hybSz && !tok && !shardedQ && C == 768 && Wd == 768 && krows >= 192 && grows >= 192
               && (ldr % 4) == 0 && (ldn % 4) == 0 && (!qkvOnly || hybChai);
      // ...and Q and K e4m3 with them, but on Boltz-2 (the up-gated transition's model), which keeps them f16: its pLDDT fell by
      // 0.6 - 1.3 at 400 - 1,400 tokens and comes back to within 0.3 of the 16-bit mode's from 600 (0.1 - 0.5 under at 400) for 1% of a fold
      // (H100, 8 seeds a length; VBIO's and WARP's finding). RoseTTAFold3, Chai-1, OpenDDE, Protenix-2, IntelliFold-2: no difference
      qkvAllE8 = qkvHyb && !anyUp;
      if (qkv8 || qkvHyb) { x8 = scratch<uint8_t>("dt.x8", prows * C); zeroOnce(x8, prows * C); }
      if (qkvHyb) { xSc = scratch<float>("dt.x8sc", prows + 16); zeroOnce(xSc, (prows + 16) * sizeof(float)); }
    }
    bool dualDone = false, qkvI8Ready = false, nrTnI8Ready = false, nrUpI8Fused3 = false;
    const diffi8::PackedW *wQkvI8 = nullptr, *wQkvVgI8 = nullptr, *wNrUpI8 = nullptr;
    if constexpr (std::is_same_v<T, half>) {
      if (useDiffI8 && !blk16 && !qkv8 && !qkvHyb && !qkvOnly && !anyUp && grows) {
        std::string wqI8 = qkvgWeight(B, C, Wd, false);
        wQkvI8 = diffi8::prepareLinear(Wh(wqI8), krows, C, 4 * Wd, at(x, C), i8Q, at(qkvg, 4 * Wd));
      }
      if (LF_DIFF_I8_V2 && useDiffI8 && !blk16 && !qkv8 && !qkvHyb && !qkvOnly && anyUp && !noResidual &&
          grows && krows >= 512 && (Wd & 63) == 0) {
        std::string wqI8 = qkvgWeight(B, C, Wd, false);
        wQkvVgI8 = diffi8::prepareLinearSlice(Wh(wqI8), krows, C, 4 * Wd, 2 * Wd, 2 * Wd, at(x, C), i8Q, at(qkvg, 4 * Wd) + 2 * Wd);
      }
      if (useDiffI8 && noResidual && !blk16 && !nr8 && grows) {
        bool upNr = false;
        std::string w1Nr = upGatedTransition1(B, C, I, upNr);
        if (upNr) {
          wNrUpI8 = diffi8::prepareUpSwiglu3(Wh(w1Nr), krows, C, I, at(tn, C), i8T, at(gated, I));
          if (wNrUpI8) nrUpI8Fused3 = true;
          else wNrUpI8 = diffi8::prepareLinear(Wh(w1Nr), krows, C, 3 * I, at(tn, C), i8T, at(wide, (size_t)3 * I));
        } else {
          wNrUpI8 = diffi8::prepareUpSwiglu(Wh(w1Nr), krows, C, I, at(tn, C), i8T, at(gated, I));
        }
      }
    }
    if (krows) {
      if (noResidual) {
        if (qkv8) ADALN_E8 = qkv8Sc;
        if (nr8) ADALN_E8B = adaln8Scale();
        if (qkvHyb) { ADALN_DUAL8 = x8; ADALN_DUALSC = xSc; ADALN_DUAL_DONE = false; }
        if (wQkvI8 && wNrUpI8 && !qkv8 && !nr8 && !qkvHyb) {
          ADALN_I8_OUT = i8Q; ADALN_I8_SC = i8QSc;
          ADALN_I8_OUT2 = i8T; ADALN_I8_SC2 = i8TSc;
          ADALN_I8_DUAL_OUT = false; ADALN_I8_DONE = false;
        }
        gatedAddAdaLn<T>(at(act, C), b > 0 ? at(att, C) : nullptr, zPrevAtt ? at(zPrevAtt, ldr) : nullptr, ldr,
                         at(g, ldn), at(g + C, ldn), ldn, qkv8 ? reinterpret_cast<T*>(x8) : (qkvAllE8 ? nullptr : at(x, C)), krows, C, n, false,
                         at(g + 2 * C, ldn), at(g + 3 * C, ldn), nr8 ? reinterpret_cast<T*>(nrTn8) : at(tn, C),
                         b > 0 ? at(proj, C) : nullptr, zPrev ? at(zPrev, ldr) : nullptr);
        dualDone = ADALN_DUAL_DONE;
        qkvI8Ready = nrTnI8Ready = ADALN_I8_DONE;
        ADALN_E8 = 0.f; ADALN_E8B = 0.f; ADALN_DUAL8 = nullptr; ADALN_DUALSC = nullptr; ADALN_DUAL_DONE = false;
        ADALN_I8_OUT = ADALN_I8_OUT2 = nullptr; ADALN_I8_SC = ADALN_I8_SC2 = nullptr; ADALN_I8_DUAL_OUT = false; ADALN_I8_DONE = false;
        if (qkv8) e8Sat("denoiser: QKV AdaLN (qkv8Sc)", x8, (size_t)krows * C);
        if (nr8) e8Sat("denoiser: transition AdaLN (adaln8Scale, input-fed)", nrTn8, (size_t)krows * C);
      } else {
        if (qkv8) ADALN_E8 = qkv8Sc;
        if (qkvHyb) { ADALN_DUAL8 = x8; ADALN_DUALSC = xSc; ADALN_DUAL_DONE = false; }
        if ((wQkvI8 || wQkvVgI8) && !qkv8 && !qkvHyb && !useAct16) {
          ADALN_I8_OUT = i8Q; ADALN_I8_SC = i8QSc;
          ADALN_I8_DUAL_OUT = (wQkvVgI8 != nullptr);
          ADALN_I8_DONE = false;
        }
        if (useAct16) {
          if (b == 0) ADALN_ACT_BF_INIT = actBf;
          else        ADALN_ACT_BF = actBf;
        }
        gatedAddAdaLn<T>(at(act, C), b > 0 ? at(proj, C) : nullptr, zPrev ? at(zPrev, ldr) : nullptr, ldr,
                         at(g, ldn), at(g + C, ldn), ldn, qkv8 ? reinterpret_cast<T*>(x8) : (qkvAllE8 ? nullptr : at(x, C)), krows, C, n);
        dualDone = ADALN_DUAL_DONE;
        qkvI8Ready = ADALN_I8_DONE;
        ADALN_E8 = 0.f; ADALN_DUAL8 = nullptr; ADALN_DUALSC = nullptr; ADALN_DUAL_DONE = false;
        ADALN_I8_OUT = ADALN_I8_OUT2 = nullptr; ADALN_I8_SC = ADALN_I8_SC2 = nullptr; ADALN_I8_DUAL_OUT = false; ADALN_I8_DONE = false;
        ADALN_ACT_BF = nullptr; ADALN_ACT_BF_INIT = nullptr;
        if (qkv8) e8Sat("denoiser: QKV AdaLN (qkv8Sc)", x8, (size_t)krows * C);
      }
    }
    const bool bfork = DT_FORK && noResidual && !tok && krows && grows;
    if (bfork) CK(cudaEventRecord(sideStream().ev[2], STREAM));
    bool qkvEarly = false;
#ifndef LF_TOK_V512_KQNORM
#define LF_TOK_V512_KQNORM 1
#endif
    const bool useTokV512 = std::is_same_v<T, half> && !qkvOnly && !shardedQ && !tok && (LF_TOK_V512_KQNORM || !kqNorm) && !rope && !qkv8 &&
                            MASK_ALL_ONES && (tc.stride % 8 == 0) && tk90::use(n, NS) && tk90::wantV512(n, heads, D, NS);
    // (off: token attention's e4m3 V^T, --fp8 --approx at five samples. Its kernels hold a row's peak at -2048, under which
    //  Boltz-2's first step sums no weight at all, so every fold ran twice; at -8192 none does, and pLDDT is still 0.9-2.4 below
    //  the f16 V's on Boltz-2 and 0.05-0.35 on OpenBind-0 (12 seeds, 400-1,400 tokens) for 0.5-2% of a fold)
    static const int tokPv8tEnv = 0;
    static const int tokPv8tB0 = 1;
    static const int vt8K = 2;
    static const int tokQk8Env = 1;
    const bool useTokPv8t = std::is_same_v<T, half> && tokPv8tEnv && (b > 0 || tokPv8tB0) && qkvHyb && useTokV512 &&
                            !tc.biasIsE8 && !qkvOnly && (int)krows == n * NS && tk90::vt8Takes(n, NS, heads);
    const bool useTokQk8 = std::is_same_v<T, half> && tokQk8Env && useTokPv8t && qkvAllE8 && useO8 && !kqNorm;
    uint8_t* vtBlk = nullptr;
    uint8_t* qk8Buf = nullptr;
    const float vtBlkScale = useTokPv8t ? exp2f(8.f - (float)vt8K) : 0.f;
    if (qkvAllE8) {
      if constexpr (std::is_same_v<T, half>) {
        std::string wq = qkvOnly ? concatColumns(B + ".qkv~", C, {{B + ".qProjection", Wd, false}, {B + ".kProjection", Wd, false},
                                                                  {B + ".vProjection", Wd, false}})
                                 : qkvgWeight(B, C, Wd, false);
        const int NQ = qkvOnly ? 3 * Wd : 4 * Wd;
        struct QkvAllE8Entry { uint8_t *w8 = nullptr, *w8p = nullptr; float* sc = nullptr; float* scV512 = nullptr; float* scVt = nullptr; float* scVtQk8 = nullptr; float* qBiasSc = nullptr; };
        static LF_TLS std::map<const half*, QkvAllE8Entry> qkvAllW8;
        static LF_TLS const bool hookA = (FORGET_HOOKS.push_back([] {
          for (auto& [k, v] : qkvAllW8) {
            if (v.sc) CK(cudaFree(v.sc));
            if (v.scV512) CK(cudaFree(v.scV512));
            if (v.scVt) CK(cudaFree(v.scVt));
            if (v.scVtQk8) CK(cudaFree(v.scVtQk8));
            if (v.qBiasSc) CK(cudaFree(v.qBiasSc));
          }
          qkvAllW8.clear();
        }), true);
        (void)hookA;
        const half* wPtr = Wh(wq);
        const half* km = ptc::kMajor(wPtr, C, NQ);
        auto& w8 = qkvAllW8[wPtr];
        const bool zy8q = !vtBlk && !useTokPv8t && dgemm90::zy8QkvTakes((int)grows, C, NQ, at(qkvg, NQ));
        if (zy8q ? !w8.w8p : !w8.w8) {
          uint8_t*& to = zy8q ? w8.w8p : w8.w8;
          to = tri90_wpool8((size_t)NQ * C);
          if (!w8.sc) CK(keptMalloc(&w8.sc, (size_t)NQ * sizeof(float)));
          uint8_t* plain = zy8q ? scratch<uint8_t>("dt.qkvW8", (size_t)NQ * C) : to;
          dgemm90::launchPackColW8(km, plain, w8.sc, NQ, C);
          if (zy8q) { rowsPerm8K<<<(unsigned)(((size_t)NQ * C / 16 + 255) / 256), 256, 0, STREAM>>>(plain, to, C, NQ); pdlMarkPack(); }
        }
        if (useTokQk8) {
          const float qkScale = sqrtf(rsqrtf((float)D) * LOG2E);
          if (!w8.scVtQk8) {
            CK(keptMalloc(&w8.scVtQk8, (size_t)NQ * sizeof(float)));
            scaleColScQkVtK<<<blocks(NQ), 256, 0, STREAM>>>(w8.sc, w8.scVtQk8, NQ, Wd, qkScale, exp2f((float)vt8K - 8.f));
          }
          if (!w8.qBiasSc && hasW(B + ".qBias")) {
            CK(keptMalloc(&w8.qBiasSc, (size_t)Wd * sizeof(float)));
            scaleVecF32K<<<blocks(Wd), 256, 0, STREAM>>>(W(B + ".qBias"), w8.qBiasSc, Wd, qkScale);
          }
          const int nT64 = (n + 63) / 64;
          const size_t vtBytes = (size_t)NS * heads * nT64 * 3072 + 4096;
          vtBlk = scratch<uint8_t>("dt.vt8", vtBytes);
          static LF_TLS std::map<uint8_t*, std::tuple<uint64_t, int, int, int>> vtShape;
          auto& was = vtShape[vtBlk];
          const auto now = std::make_tuple(SCRATCH_RELEASES + 1, n, NS, heads);
          if (was != now) { CK(cudaMemsetAsync(vtBlk, 0, vtBytes, STREAM)); was = now; }
          qk8Buf = scratch<uint8_t>("dt.qk8", prows * 2048);
          zeroOnce(qk8Buf, prows * 2048);
        } else if (useTokPv8t) {
          if (!w8.scVt) {
            CK(keptMalloc(&w8.scVt, (size_t)NQ * sizeof(float)));
            scaleColScRangeK<<<blocks(NQ), 256, 0, STREAM>>>(w8.sc, w8.scVt, NQ, 2 * Wd, 3 * Wd, exp2f((float)vt8K - 8.f));
            pdlMarkPack();
          }
          const int nT64 = (n + 63) / 64;
          const size_t vtBytes = (size_t)NS * heads * nT64 * 3072 + 4096;
          vtBlk = scratch<uint8_t>("dt.vt8", vtBytes);
          static LF_TLS std::map<uint8_t*, std::tuple<uint64_t, int, int, int>> vtShape;
          auto& was = vtShape[vtBlk];
          const auto now = std::make_tuple(SCRATCH_RELEASES + 1, n, NS, heads);
          if (was != now) { CK(cudaMemsetAsync(vtBlk, 0, vtBytes, STREAM)); was = now; }
        } else if (useTokV512 && !w8.scV512) {
          CK(keptMalloc(&w8.scV512, (size_t)NQ * sizeof(float)));
          scaleColScRangeK<<<blocks(NQ), 256, 0, STREAM>>>(w8.sc, w8.scV512, NQ, 2 * Wd, 3 * Wd, 1.f / 512.f);
          pdlMarkPack();
        }
        if (!dualDone) { fprintf(stderr, "diffusion: qkvAllE8 expected fused dual AdaLN\n"); lfExit(1); }
        e8Sat("denoiser: QKV All-E8 AdaLN (per-row)", x8, (size_t)krows * C);
        const float* useWSc = useTokQk8 ? w8.scVtQk8 : (useTokPv8t ? w8.scVt : (useTokV512 ? w8.scV512 : w8.sc));
        if (zy8q) dgemm90::runZy8Qkv(x8, w8.w8p, xSc, useWSc, at(qkvg, NQ), (int)grows);
        else
        dgemm90::launchQkvAllE8(x8, w8.w8, xSc, useWSc, at(qkvg, NQ), (int)grows, NQ, vtBlk, useTokPv8t ? n : 0, qk8Buf, useTokQk8 ? w8.qBiasSc : nullptr);
        qkvEarly = true;
      }
    } else if (qkvHyb) {
      if constexpr (std::is_same_v<T, half>) {
        std::string wq = qkvOnly ? concatColumns(B + ".qkv~", C, {{B + ".qProjection", Wd, false}, {B + ".kProjection", Wd, false},
                                                                  {B + ".vProjection", Wd, false}})
                                 : qkvgWeight(B, C, Wd, false);
        const int NQ = qkvOnly ? 3 * Wd : 4 * Wd;
        const int NVG = NQ - 2 * Wd;
        struct QkvHybEntry { uint8_t* w8 = nullptr; float* sc = nullptr; float* scV512 = nullptr; float* scVt = nullptr; };
        static LF_TLS std::map<const half*, QkvHybEntry> qkvHybW8;
        static LF_TLS const bool hookH = (FORGET_HOOKS.push_back([] {
          for (auto& [k, v] : qkvHybW8) {
            if (v.sc) CK(cudaFree(v.sc));
            if (v.scV512) CK(cudaFree(v.scV512));
            if (v.scVt) CK(cudaFree(v.scVt));
          }
          qkvHybW8.clear();
        }), true);
        (void)hookH;
        const half* wPtr = Wh(wq);
        const half* km = ptc::kMajor(wPtr, C, NQ);
        auto& w8 = qkvHybW8[wPtr];
        if (!w8.w8) {
          w8.w8 = tri90_wpool8((size_t)NVG * C);
          CK(keptMalloc(&w8.sc, (size_t)NVG * sizeof(float)));
          dgemm90::launchPackColW8(km + (size_t)(2 * Wd) * C, w8.w8, w8.sc, NVG, C);
        }
        if (useTokPv8t) {
          if (!w8.scVt) {
            CK(keptMalloc(&w8.scVt, (size_t)NVG * sizeof(float)));
            scaleColScMulK<<<blocks(NVG), 256, 0, STREAM>>>(w8.sc, w8.scVt, NVG, Wd, exp2f((float)vt8K - 8.f));
          }
          const int nT64 = (n + 63) / 64;
          const size_t vtBytes = (size_t)NS * heads * nT64 * 3072 + 4096;
          vtBlk = scratch<uint8_t>("dt.vt8", vtBytes);
          static LF_TLS std::map<uint8_t*, std::tuple<uint64_t, int, int, int>> vtShape;
          auto& was = vtShape[vtBlk];
          const auto now = std::make_tuple(SCRATCH_RELEASES + 1, n, NS, heads);
          if (was != now) { CK(cudaMemsetAsync(vtBlk, 0, vtBytes, STREAM)); was = now; }
        } else if (useTokV512 && !w8.scV512) {
          CK(keptMalloc(&w8.scV512, (size_t)NVG * sizeof(float)));
          scaleColScV512K<<<blocks(NVG), 256, 0, STREAM>>>(w8.sc, w8.scV512, NVG, Wd);
          pdlMarkPack();
        }
        if (!dualDone)
          dgemm90::launchQuantRowE4(at(x, C), x8, xSc, (int)grows, C);
        e8Sat("denoiser: QKV V+G AdaLN (per-row)", x8, (size_t)krows * C);
        const float* useWSc = useTokPv8t ? w8.scVt : (useTokV512 ? w8.scV512 : w8.sc);
        dgemm90::launchQkvHybrid(at(x, C), km, x8, w8.w8, xSc, useWSc, at(qkvg, NQ), (int)grows, NQ, vtBlk, useTokPv8t ? n : 0);
        qkvEarly = true;
      }
    } else if (qkv8) {
      if constexpr (std::is_same_v<T, half>) {
        std::string wq = qkvOnly ? concatColumns(B + ".qkv~", C, {{B + ".qProjection", Wd, false}, {B + ".kProjection", Wd, false},
                                                                  {B + ".vProjection", Wd, false}})
                                 : qkvgWeight(B, C, Wd, false);
        const int NQ = qkvOnly ? 3 * Wd : 4 * Wd;
        static std::map<const half*, std::pair<uint8_t*, float>> qkvPacked8;
        static const bool hook = (FORGET_HOOKS.push_back([] { qkvPacked8.clear(); }), true);
        (void)hook;
        const half* wPtr = Wh(wq);
        auto& w8 = qkvPacked8[wPtr];
        if (!w8.first) {
          const half* km = ptc::kMajor(wPtr, C, NQ);
          const size_t e = (size_t)NQ * C;
          const float mx = tri90::absMaxH(km, e);
          w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
          w8.first = tri90_wpool8(e);
          tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(km, w8.first, w8.second, e);
          pdlMarkPack();
        }
        fp8GemmTN(NQ, (int)grows, C, 1.f / (qkv8Sc * w8.second), w8.first, C, 0, x8, C, 0, qkvg, NQ, 0, 1, CUDA_R_16F);
      }
    } else if (qkvOnly) {
      auto wq = concatColumns(B + ".qkv~", C, {{B + ".qProjection", Wd, false}, {B + ".kProjection", Wd, false},
                                                {B + ".vProjection", Wd, false}});
      bool qDone = false;
      if constexpr (std::is_same_v<T, half>) {
        if (!tok && dgemm90::useF16QkvChai((int)grows, C, 3 * Wd)) {
          dgemm90::runF16QkvChai(at(x, C), ptc::kMajor(Wh(wq), C, 3 * Wd), at(qkvg, 3 * Wd), (int)grows);
          qDone = qkvEarly = true;
        }
      }
      if (!qDone) diffLinear16F<T>(blk16, x, qkvg, grows, C, 3 * Wd, wq);
    } else {
      std::string wq = useTokV512 ? qkvgWeightV512(B, C, Wd) : qkvgWeight(B, C, Wd, false);
      if (grows) {
        bool qDone = false;
        if constexpr (std::is_same_v<T, half>) {
          if (!tok && dgemm90::qkv16Takes((int)grows, C, 4 * Wd, at(qkvg, 4 * Wd))) {
            dgemm90::runQkv16(at(x, C), ptc::kMajor<true>(Wh(wq), C, 4 * Wd), at(qkvg, 4 * Wd), (int)grows);
            qDone = qkvEarly = true;
          }
          if (!qDone && dgemm90::useF16Qkv((int)grows, C, 4 * Wd)) {
            dgemm90::runF16Qkv(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd), at(qkvg, 4 * Wd), (int)grows);
            qDone = qkvEarly = true;
          }
          // (opus-55-opt-h100: one wave on the hand kernel - AF3_QKV_HAND=3: 192-wide weight tiles x 192 rows, 16 x 7 = 112
          // CTAs; 4: 256 x 152, 12 x 9 = 108; 0: cuBLAS's 192x192, 84 tiles)
          static const int qkvHand = 3;
          static const bool qkvZy = true;
          static const bool qkvZy522 = true;
          if (!qDone && qkvHand && !tok && hopperKernels() && grows > 1216 &&
              (grows <= 1368 || (qkvZy522 && qkvHand == 3 && qkvZy && (((uintptr_t)at(qkvg, 4 * Wd) & 15) == 0))) &&
              C == 768 && Wd == 768) {
            if (qkvHand == 3 && qkvZy && (((uintptr_t)at(qkvg, 4 * Wd) & 15) == 0)) {
              if (dgemm90::useF16Qkv224((int)grows, C, 4 * Wd))
                dgemm90::launchF16Ct<4, 224, 3, 1, false, 768>(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd), at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C, 1.f, true);
              else
                dgemm90::launchF16ZeroY192(at(x, C), ptc::kMajor<true>(Wh(wq), C, 4 * Wd), at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C);
            }
            else if (qkvHand == 3)
              dgemm90::launchF16Ct<3, 192, 4, 1>(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd), at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C);
            else dgemm90::launchF16Ct<4, 152, 4, 1>(at(x, C), ptc::kMajor(Wh(wq), C, 4 * Wd), at(qkvg, 4 * Wd), (int)grows, 4 * Wd, C);
            qDone = qkvEarly = true;
          }
        }
#if (LF_MXFP8_DIFF_SM12 & 4) && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
        if constexpr (std::is_same_v<T, half>)
          if (!qDone && !blk16 && !tok && mx8df12::runQkvHybrid(at(x, C), at(qkvg, 4 * Wd), krows, C, Wd, wq)) qDone = true;
#endif
        if constexpr (std::is_same_v<T, half>) {
          if (!qDone && wQkvI8) {
            diffi8::launchLinear(wQkvI8, at(x, C), i8Q, i8QSc, qkvI8Ready, at(qkvg, 4 * Wd), krows, C, 4 * Wd, 1.f);
            qDone = true;
          } else if (!qDone && wQkvVgI8 && !useTokV512) {
            // Boltz-2 Hybrid QKVg: exact FP16 for Q,K [0..2*Wd) + INT8 IMMA for V,G [2*Wd..4*Wd), zero extra scratch.
            CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, 2 * Wd, (int)grows, C, &one, Wh(wq), CUDA_R_16F, 4 * Wd,
                            at(x, C), CUDA_R_16F, C, &zero, at(qkvg, 4 * Wd), CUDA_R_16F, 4 * Wd,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            diffi8::launchLinear(wQkvVgI8, at(x, C), i8Q, i8QSc, qkvI8Ready, at(qkvg, 4 * Wd) + 2 * Wd, krows, C, 2 * Wd, 1.f, 4 * Wd);
            qDone = true;
          }
        }
#if LF_MXFP8_DIFF_SM12 && LF_DT_QKV12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
        if constexpr (std::is_same_v<T, half>)
          if (!qDone && !blk16 && !tok && grows && mx8df12::runQkv16(at(x, C), at(qkvg, 4 * Wd), grows, C, 4 * Wd, wq)) qDone = true;
#endif
        if (!qDone) diffLinear16F<T>(blk16, at(x, C), at(qkvg, 4 * Wd), grows, C, 4 * Wd, wq);
      }
    }
    if (kqNorm && krows) {
      if (Wd == 768) {
        if constexpr (std::is_same_v<T, half>) {
#if LF_RF3_DIFF_TOK
          if (!shardedQ && !tok && !qkvOnly && (size_t)krows == (size_t)NS * n && NS > 1 && n >= 64 && adaTokGrid(false))
            pdlLaunch(kqNormTok768K, dim3((unsigned)n, 2), dim3(96), 0, at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
              W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), n, NS);
          else
#endif
            kqNormVecK<T, 6><<<dim3((unsigned)krows, 2), 96u, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
              W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), 768);
        } else {
          kqNormVecK<T, 6><<<dim3((unsigned)krows, 2), 192u, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
            W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), 768);
        }
      }
      else if (Wd == 384)
        kqNormVecK<T, 3><<<dim3((unsigned)krows, 2), 96, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), 384);
      else if (Wd % 128 == 0 && Wd / 4 <= 1024)
        kqNormVecK<T, 0><<<dim3((unsigned)krows, 2), Wd / 4, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), Wd);
      else
        kqNormK<T><<<dim3((unsigned)krows, 2), 256, 0, STREAM>>>(at(qkvg, 4 * Wd), W(B + ".qBias"), W(B + ".queryLayerNormScale"),
          W(B + ".queryLayerNormOffset"), W(B + ".keyLayerNormScale"), W(B + ".keyLayerNormOffset"), Wd);
    }
    if (rope) {
      if (kqNorm || tok) { fprintf(stderr, "the token transformer's rotary embedding: no q/k LayerNorm, one GPU\n"); lfExit(1); }
      ropeQkK<T><<<blocks(rows * (Wd / 2)), 256, 0, STREAM>>>(qkvg, W(B + ".qBias"), rows, n, Wd, D, 4 * Wd);
    }
    if (tok) {                  // this rank's k and v of this block into every other rank's, theirs into this one's
      if constexpr (std::is_same_v<T, half>)
        pushKvK<<<blocks((size_t)std::max(held, 1) * (2 * Wd / 8) * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(*kvS[b % 2], n), qkvg, Wd);
      mg::fence();
      if constexpr (std::is_same_v<T, half>)
        inboxKvK<<<blocks((size_t)n * (2 * Wd / 8)), 256, 0, STREAM>>>((const half*)kvS[b % 2]->local, qkvg, n, Wd, tlo, std::min(thi, n));
    }
    if constexpr (std::is_same_v<T, half>) {
      // one fused kernel: the query bias, QK^T, pair bias, mask, online softmax, PV and the gate;
      // the samples are its batch rows, the pair bias shared
      if (tc.pn16 && tc.oneBlock) refreshBlockBias(b, n);
      else if (tc.pn16 && b % perSuper == 0 && b / perSuper >= tc.kept) refreshSuperBlockBias(b / perSuper, n);
      if (shardedQ) { FLASH_QLO = sh::DLO; FLASH_QHI = sh::DLO + sh::DROWS; FLASH_BIAS_ROWS = sh::DROWS; }
      // (a Hopper card's FP8 forms: the attention's output e4m3 at x2 straight out of tok90 - its own instantiation - for an FP8
      // output projection below. 5CAJ is 0.02 A from the exact fold with it; emulated at x0.5 to x8 the same; x16 clips and
      // loses 4.5 pLDDT. AF3_OUT8=0 for the f16 projection)
      o8 = nullptr;
      const half* biasPtr = tc.biasIsE8 ? reinterpret_cast<const half*>(tc.biasE8[b]) : tc.biasHalf[b];
      if (useO8Lt) {
        o8 = scratch<uint8_t>("dt.o8", prows * Wd);
        zeroOnce(o8, prows * Wd);
        flashGridHalfOut8(qkvg, tc.biasHalf[b], tc.stride, o8, n, heads, NS, 1.f / sqrtf((float)D), kqNorm || rope ? nullptr : W(B + ".qBias"));
      } else if (useO8) {
        o8 = scratch<uint8_t>("dt.o8", prows * Wd);
        zeroOnce(o8, prows * Wd);
        tk90::TOK90_E8 = 2.f; tk90::TOK90_RAN = false; tk90::TOK90_V512 = useTokV512;
        tk90::TOK90_VT8 = vtBlk; tk90::TOK90_VT8_SCALE = vtBlkScale; tk90::TOK90_VT8_RAN = false;
        tk90::TOK90_QK8 = qk8Buf;
        tk90::TOK90_BIAS_E8 = tc.biasIsE8;
        tk90::TOK90_BIASPRE = qkvEarly && !shardedQ && !(tc.pn16 && (tc.oneBlock || b / perSuper >= tc.kept));
        if (qkvOnly) tk90::run<true>(qkvg, biasPtr, tc.stride, reinterpret_cast<half*>(o8), n, heads, NS, 1.f / sqrtf((float)D), W(B + ".qBias"));
        else flashGrid<half>(qkvg, biasPtr, tc.stride, nullptr, reinterpret_cast<half*>(o8), n, heads, D, 0, NS, false,
                        1.f / sqrtf((float)D), kqNorm || rope ? nullptr : W(B + ".qBias"));
        tk90::TOK90_E8 = 0.f; tk90::TOK90_BIASPRE = false; tk90::TOK90_V512 = false;
        tk90::TOK90_VT8 = nullptr; tk90::TOK90_VT8_SCALE = 0.f; tk90::TOK90_QK8 = nullptr; tk90::TOK90_BIAS_E8 = false;
        if (!tk90::TOK90_RAN) { fprintf(stderr, "diffusion: tok90 did not take the attention it was asked to write e4m3\n"); lfExit(1); }
        if (vtBlk && !tk90::TOK90_VT8_RAN) { fprintf(stderr, "diffusion: tok90 did not consume TOK90_VT8\n"); lfExit(1); }
      } else if (qkvOnly) {
        tk90::TOK90_RAN = false; tk90::TOK90_BIAS_E8 = tc.biasIsE8;
        tk90::TOK90_BIASPRE = qkvEarly && !(tc.pn16 && (tc.oneBlock || b / perSuper >= tc.kept));
        tk90::run<true>(qkvg, biasPtr, tc.stride, o, n, heads, NS, 1.f / sqrtf((float)D), W(B + ".qBias"));
        tk90::TOK90_BIASPRE = false; tk90::TOK90_BIAS_E8 = false;
        if (tc.biasIsE8 && !tk90::TOK90_RAN) { fprintf(stderr, "diffusion: tok90 did not consume E4M3 bias\n"); lfExit(1); }
      } else if (!shardedQ || sh::DROWS) {
        tk90::TOK90_RAN = false; tk90::TOK90_BIAS_E8 = tc.biasIsE8;
        tk90::TOK90_BIASPRE = qkvEarly && !shardedQ && !(tc.pn16 && (tc.oneBlock || b / perSuper >= tc.kept));
        tk90::TOK90_V512 = useTokV512;
        tk90::TOK90_VT8 = vtBlk; tk90::TOK90_VT8_SCALE = vtBlkScale; tk90::TOK90_VT8_RAN = false;
        flashGrid<half>(qkvg, biasPtr, tc.stride, MASK_ALL_ONES ? nullptr : maskRows, o, n, heads, D, 0, NS, false,
                        1.f / sqrtf((float)D), kqNorm || rope ? nullptr : W(B + ".qBias"));
        tk90::TOK90_BIASPRE = false; tk90::TOK90_V512 = false; tk90::TOK90_BIAS_E8 = false;
        tk90::TOK90_VT8 = nullptr; tk90::TOK90_VT8_SCALE = 0.f;
        if (tc.biasIsE8 && !tk90::TOK90_RAN) { fprintf(stderr, "diffusion: tok90 did not consume E4M3 bias\n"); lfExit(1); }
        if (vtBlk && !tk90::TOK90_VT8_RAN) { fprintf(stderr, "diffusion: tok90 did not consume TOK90_VT8\n"); lfExit(1); }
      }
      FLASH_QLO = FLASH_QHI = FLASH_BIAS_ROWS = 0;
      if (shardedQ && !tok) {   // every rank's query rows of o, each sample's
        mg::fence();
        for (int k = 1; k < mg::WORLD; ++k) {     // (from the next rank on: every rank reading one peer at once was 3.6x slower)
          const int r = (mg::RANK + k) % mg::WORLD;
          int rlo, rhi; sh::rowsOf(n, r, rlo, rhi); const int rn = sh::storedRows(n, r);
          if (!rn) continue;
          CK(cudaMemcpy2DAsync(o + (size_t)rlo * Wd, (size_t)n * Wd * sizeof(T), (const T*)oS->peer[r] + (size_t)rlo * Wd,
                               (size_t)n * Wd * sizeof(T), (size_t)rn * Wd * sizeof(T), NS, cudaMemcpyDefault, STREAM));
        }
        mg::fence();
      }
    } else {
      if (!kqNorm && !rope) addQBiasTK<T><<<blocks(rows * Wd), 256, 0, STREAM>>>(qkvg, W(B + ".qBias"), (int)rows, Wd);
      for (int k = 0; k < NS; ++k) {               // the precise path one sample at a time
        T* qk = qkvg + (size_t)k * n * 4 * Wd; T* ok = o + (size_t)k * n * Wd;
        CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, n, n, D, &one, qk + Wd, cudaType<T>(), 4 * Wd, D,
           qk, cudaType<T>(), 4 * Wd, D, &zero, logits, CUDA_R_32F, n, pairs, heads, CUBLAS_COMPUTE_32F, algo));
        tokenSoftmaxTK<T><<<(unsigned)(heads * n), 128, 0, STREAM>>>(logits, tc.pairLogits[b], mask, P, n, 1.f / sqrtf((float)D));
        CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, D, n, n, &one, qk + 2 * Wd, cudaType<T>(), 4 * Wd, D,
           P, cudaType<T>(), n, pairs, &zero, ok, cudaType<T>(), Wd, D, heads, CUBLAS_COMPUTE_32F, algo));
      }
      gateTK<T><<<blocks(rows * Wd), 256, 0, STREAM>>>(o, qkvg, (int)rows, Wd);
    }
    // (chai has no gating query: its zero weights gate by exactly 0.5, undone here)
    if (grows && o8) {
      if constexpr (std::is_same_v<T, half>) {
        const bool zy8 = dgemm90::zy8Takes((int)grows, Wd, C, att);
        const auto w8 = denW8(Wh(B + ".Transition2"), Wd, C, zy8);
        e8Sat("denoiser: attention output x2", o8, (size_t)krows * Wd);
        const float outAlpha = (ADA_RAW ? 2.f : 1.f) / (2.f * w8.second);
        if (zy8)
          dgemm90::runZy8(o8, w8.first, att, (int)grows, Wd, outAlpha);
        else if (dgemm90::useFp8Out((int)grows, Wd, C))
          dgemm90::runFp8Out(o8, w8.first, att, (int)grows, outAlpha, !qkvOnly);
        else
          fp8GemmTN(C, (int)grows, Wd, outAlpha, w8.first, Wd, 0, o8, Wd, 0, att, C, 0, 1, CUDA_R_16F);
      }
    } else if (grows) {
      bool oDone = false;
      if constexpr (std::is_same_v<T, half>) {
        if (!tok && dgemm90::useF16Out((int)grows, Wd, C, ADA_RAW)) {
          dgemm90::runF16Out(at(o, Wd), ptc::kMajor(Wh(B + ".Transition2"), Wd, C), at(att, C), (int)grows, ADA_RAW ? 2.f : 1.f);
          oDone = true;
        }
        // (an RTX PRO 4000: the tile that fills one wave, glu80.cuh)
        if (!oDone && !tok && !blk16 && glu80::gemm12(at(o, Wd), grows, Wd, C, Wh(B + ".Transition2"), at(att, C), ADA_RAW ? 2.f : 1.f)) oDone = true;
      }
#if (LF_MXFP8_DIFF_SM12 & 2) && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
      if constexpr (std::is_same_v<T, half>)
        if (!oDone && !blk16 && !tok && mx8df12::runLinear(at(o, Wd), at(att, C), krows, Wd, C, B + ".Transition2", ADA_RAW ? 2.f : 1.f)) oDone = true;
#endif
      if constexpr (std::is_same_v<T, half>) {
        if (!oDone && useDiffI8 && !blk16 &&
            diffi8::runLinear(at(o, Wd), i8O, i8OSc, false, Wh(B + ".Transition2"), at(att, C), krows, Wd, C, ADA_RAW ? 2.f : 1.f))
          oDone = true;
      }
      if (!oDone) diffLinear16F<T>(blk16, at(o, Wd), at(att, C), grows, Wd, C, B + ".Transition2", false, 0.f, ADA_RAW ? 2.f : 1.f);
    }
    bool up; std::string w1 = upGatedTransition1(B, C, I, up);
    const float downScale = down8Scale();
    // (a Hopper card's FP8 forms: the up projection an e4m3 GEMM too - the adaptive LayerNorm writes its output e4m3 at adaln8Scale())
    bool up8 = false, upSw90Done = false, tnMx = false;      // (tnMx: the transition's input is mx8diff12's, tn holds nothing)
    if constexpr (std::is_same_v<T, half>) {
      static const bool on = fp8Denoiser();
      static const bool dOn = fp8Denoiser();
      static const bool fuseOn = true;
      if ((on || diffE8Lt()) && !tok && !noResidual && C == 768 && krows >= 64 && (ldr % 4) == 0 && (ldn % 4) == 0) {
        uint8_t* tn8 = scratch<uint8_t>("dt.tn8", prows * C);
        zeroOnce(tn8, prows * C);
        ADALN_E8 = adaln8Scale();
        if (useAct16) ADALN_ACT_BF = actBf;
        gatedAddAdaLn<T>(act, att, z, ldr, g + 2 * C, g + 3 * C, ldn, reinterpret_cast<T*>(tn8), krows, C, n, false);
        ADALN_E8 = 0.f;
        ADALN_ACT_BF = nullptr;
        e8Sat("denoiser: transition AdaLN (adaln8Scale)", tn8, (size_t)krows * C);
        if (!up && dOn && fuseOn && I == 1536 && upsw90::useE8_128x256((int)krows, C, I)) {
          auto wUp = upsw90::packUpW8_256(Wh(w1), C, I);
          upsw90::runE8_128x256(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale);
          upSw90Done = true;
        } else if (!up && dOn && fuseOn && I == 1536 && upsw90::useE8_192x256((int)krows, C, I)) {
          auto wUp = upsw90::packUpW8_256(Wh(w1), C, I);
          upsw90::runE8_192x256(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale);
          upSw90Done = true;
        } else if (!up && dOn && fuseOn && I == 1536 && upsw90::useCtE8((int)krows, C, I)) {
          auto wUp = upsw90::packUpW8Ct(Wh(w1), C, I);
          upsw90::runCtE8(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale);
          upSw90Done = true;
        } else if (!up && dOn && fuseOn && I == 1536 && upsw90::use((int)krows, C, I)) {
          auto wUp = upsw90::packUpW8(Wh(w1), C, I);
          upsw90::run(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale);
          upSw90Done = true;
        } else if (up && dOn && fuseOn && I == 1536 && upsw90::use((int)krows, C, I) && true) {
          auto wUp = upsw90::packUpW8(Wh(w1), C, I, 3);
          upsw90::run3(tn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale);
          upSw90Done = true;
        } else {
          const int N = up ? 3 * I : 2 * I;
          static std::map<const half*, std::pair<uint8_t*, float>> packed8;      // (by the weight, as ptc::kMajor's: forgotten with it)
          static const bool hook = (FORGET_HOOKS.push_back([] { packed8.clear(); }), true);
          (void)hook;
          const half* wu = Wh(w1);
          auto& w8 = packed8[wu];
          if (!w8.first) {                                   // [N (n)][C (k)] e4m3 at a power of two
            const half* km = ptc::kMajor(wu, C, N);
            const size_t e = (size_t)N * C;
            const float mx = tri90::absMaxH(km, e);
            w8.second = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            w8.first = tri90_wpool8(e);
            tri90::transW1e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(km, w8.first, w8.second, e);
            pdlMarkPack();
          }
          fp8GemmTN(N, (int)grows, C, 1.f / (adaln8Scale() * w8.second), w8.first, C, 0, tn8, C, 0, wide, N, 0, 1, CUDA_R_16F);
        }
        up8 = true;
      }
    }
    const diffi8::PackedW *wUpI8 = noResidual ? wNrUpI8 : nullptr, *wDownI8 = nullptr;
    bool tnI8Ready = noResidual ? nrTnI8Ready : false;
    bool upI8Fused3 = noResidual ? nrUpI8Fused3 : false;
    if constexpr (std::is_same_v<T, half>) {
      if (useDiffI8 && !blk16 && !up8 && grows) {
        if (!noResidual) {
          if (up) {
            wUpI8 = diffi8::prepareUpSwiglu3(Wh(w1), krows, C, I, at(tn, C), i8T, at(gated, I));
            if (wUpI8) upI8Fused3 = true;
            else wUpI8 = diffi8::prepareLinear(Wh(w1), krows, C, 3 * I, at(tn, C), i8T, at(wide, (size_t)3 * I));
          } else {
            wUpI8 = diffi8::prepareUpSwiglu(Wh(w1), krows, C, I, at(tn, C), i8T, at(gated, I));
          }
        }
        wDownI8 = diffi8::prepareLinear(Wh(B + ".ffwTransition2"), krows, I, C, at(gated, I), i8G, at(proj, C));
      }
    }
    if (krows && !noResidual && !up8) {
      if (wUpI8 && !useAct16) { ADALN_I8_OUT = i8T; ADALN_I8_SC = i8TSc; ADALN_I8_DUAL_OUT = false; ADALN_I8_DONE = false; }
      if (useAct16) ADALN_ACT_BF = actBf;
#if LF_ADA_MX12_ON && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
      if constexpr (std::is_same_v<T, half>) {
        mx8df12::FfwPlan p;
        if (!useAct16 && !blk16 && !tok && !up && !wUpI8 && C == 768 && grows &&
            mx8df12::planFfw(p, at(tn, C), at(proj, C), krows, C, I, w1, B + ".ffwTransition2")) ADALN_MX = {p.x8, p.sfX, p.ovf, false};
      }
#endif
      gatedAddAdaLn<T>(at(act, C), at(att, C), at(z, ldr), ldr, at(g + 2 * C, ldn), at(g + 3 * C, ldn), ldn, at(tn, C), krows, C, n, false);
      tnI8Ready = ADALN_I8_DONE;
      ADALN_I8_OUT = ADALN_I8_OUT2 = nullptr; ADALN_I8_SC = ADALN_I8_SC2 = nullptr; ADALN_I8_DUAL_OUT = false; ADALN_I8_DONE = false;
      tnMx = ADALN_MX.done; ADALN_MX = {};
      ADALN_ACT_BF = nullptr;
    }
    Side side = bfork ? Side(sideStream().ev[2], sideStream().ev[3]) : Side();      // (joined at the end of the block)
    if (grows) {
      bool upSwF16Done = false;
      bool upI8WideDone = false;
      bool sp24Done = false;
      if constexpr (std::is_same_v<T, half>) {
        if (!up8 && wUpI8) {
          if (!up) {
            diffi8::launchUpSwiglu(wUpI8, at(tn, C), i8T, i8TSc, tnI8Ready, at(gated, I), krows, C, I);
            upSwF16Done = true;
#if LF_DIFF_I8_V2
          } else if (upI8Fused3) {
            diffi8::launchUpSwiglu3(wUpI8, at(tn, C), i8T, i8TSc, tnI8Ready, at(gated, I), krows, C, I);
            upSwF16Done = true;
#endif
          } else {
            (void)upI8Fused3;
            diffi8::launchLinear(wUpI8, at(tn, C), i8T, i8TSc, tnI8Ready, at(wide, (size_t)3 * I), krows, C, 3 * I, 1.f);
            upI8WideDone = true;
          }
        }
      }
#if (LF_MXFP8_DIFF_SM12 & 1) && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
      if constexpr (std::is_same_v<T, half>) {
        if (!up8 && !upSwF16Done && !upI8WideDone && !blk16 && !tok && !up && !noResidual &&
            mx8df12::runFusedFfw(at(tn, C), at(proj, C), krows, C, I, w1, B + ".ffwTransition2", tnMx)) {
          upSwF16Done = sp24Done = true;
        }
      }
#endif
      if (!upSwF16Done && !upI8WideDone)
      if constexpr (std::is_same_v<T, half>) {
        static const bool diffSp24 = false;
        static const int up192x256Env = !haccAllowed() ? 0
                                      : (1);
        static const int up128x256Env = !haccAllowed() ? 0
                                      : (1);
        static const int upSms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
        const int upMt = ((int)grows + 191) / 192;
        const int upMt128 = ((int)grows + 127) / 128;
        const int upW128 = (upMt128 * 12 + upSms - 1) / upSms;
        const int upW192_256 = (upMt * 12 + upSms - 1) / upSms;
        const int upW192_192 = (upMt * 16 + upSms - 1) / upSms;
        const bool up128x256On = up128x256Env >= 2 || (up128x256Env == 1 && 8 * upW128 < 9 * upW192_192 && 8 * upW128 < 12 * upW192_256);
        const bool up192x256On = up192x256Env >= 2 || (up192x256Env == 1 && 4 * upW192_256 <= 3 * upW192_192);
        const bool down8Off = !(fp8Denoiser() && true);
        if (nr8) {
#if LF_RF3_DIFF_TOK
          if (upsw90::useE8_128x256((int)krows, C, I)) {
            auto wUp = upsw90::packUpW8_256(Wh(w1), C, I);
            upsw90::runE8_128x256(nrTn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale, !bfork);
          } else if (upsw90::useE8_192x256((int)krows, C, I)) {
            auto wUp = upsw90::packUpW8_256(Wh(w1), C, I);
            upsw90::runE8_192x256(nrTn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale, !bfork);
          } else
#endif
          if (upsw90::useCtE8((int)krows, C, I)) {
            auto wUp = upsw90::packUpW8Ct(Wh(w1), C, I);
            upsw90::runCtE8(nrTn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale, !bfork);
          } else {
            auto wUp = upsw90::packUpW8(Wh(w1), C, I);
            upsw90::run(nrTn8, wUp.first, reinterpret_cast<uint8_t*>(gated), (int)krows, C, I, 1.f / (adaln8Scale() * wUp.second), downScale, !bfork);
          }
          up8 = upSw90Done = true;
        } else if (diffSp24 && !up8 && down8Off && !tok && !up && C == 768 && I == 1536 &&
                   hopperKernels() && grows >= 64 && upsw90::ctF16ZyOn() &&
                   (((uintptr_t)at(gated, I) & 15) == 0) && (((uintptr_t)at(proj, C) & 15) == 0)) {
          half* hComp = at(gated, I);
          uint32_t* hMeta = reinterpret_cast<uint32_t*>(hComp + ((size_t)grows * (I / 2) + 7) / 8 * 8);
          if (upsw90::useCtF16((int)grows, C, I) || grows <= 2496) {
            const half* wUp = upsw90::packUpW16Ct(Wh(w1), C, I);
            upsw90::runCtF16Sp24(at(tn, C), wUp, hComp, hMeta, (int)grows, C, I, !bfork);
          } else {
            const half* wUp = upsw90::packUpW16(Wh(w1), C, I, 2);
            upsw90::runF16Sp24(at(tn, C), wUp, hComp, hMeta, (int)grows, C, I);
          }
          const bool dh = (dgemm90::dgemm16HaccMask() & 4) != 0;
          dgemm90::launchF16SpDown(hComp, hMeta, ptc::kMajor(Wh(B + ".ffwTransition2"), I, C), at(proj, C), (int)grows, C, I, dh);
          upSwF16Done = sp24Done = true;
        } else if (!up8 && !tok && C == 768 && I == 1536 && down8Off && !up && hopperKernels() && upsw90::oneWaveF16((int)grows, C, I) &&
                   (((uintptr_t)at(gated, I) & 15) == 0)) {
          upsw90::runCtF16(at(tn, C), upsw90::packUpW16Ct(Wh(w1), C, I), at(gated, I), (int)grows, C, I, !bfork);
          upSwF16Done = true;
        } else if (!up8 && !tok && C == 768 && I == 1536 &&
                   down8Off &&
                   !up && upsw90::useExactCtF16((int)grows, C, I)) {
          const half* wUp = upsw90::packUpW16CtPlain(Wh(w1), C, I);
          upsw90::runExactCtF16(at(tn, C), wUp, at(gated, I), (int)grows, C, I, !bfork);
          upSwF16Done = true;
        } else if (!up8 && !tok && C == 768 && I == 1536 &&
                   down8Off &&
                   !up && hopperKernels() && grows > 1536 && up128x256On &&
                   (((uintptr_t)at(gated, I) & 15) == 0)) {
          const half* wUp = upsw90::packUpW16(Wh(w1), C, I, 2, true);
          upsw90::runF16_128x256(at(tn, C), wUp, at(gated, I), (int)grows, C, I);
          upSwF16Done = true;
        } else if (!up8 && !tok && C == 768 && I == 1536 &&
                   down8Off &&
                   !up && hopperKernels() && grows > 1536 && up192x256On &&
                   (((uintptr_t)at(gated, I) & 15) == 0)) {
          const half* wUp = upsw90::packUpW16(Wh(w1), C, I, 2, true);
          upsw90::runF16_192x256(at(tn, C), wUp, at(gated, I), (int)grows, C, I);
          upSwF16Done = true;
        } else if (!up8 && !tok && C == 768 && I == 1536 &&
                   down8Off &&
                   !up && upsw90::useCtF16((int)grows, C, I)) {
          const half* wUp = upsw90::packUpW16Ct(Wh(w1), C, I);
          upsw90::runCtF16(at(tn, C), wUp, at(gated, I), (int)grows, C, I, !bfork);
          upSwF16Done = true;
        } else if (!up8 && !tok && C == 768 && I == 1536 &&
                   down8Off &&
                   upsw90::useF16((int)grows, C, I)) {
          const half* wUp = upsw90::packUpW16(Wh(w1), C, I, up ? 3 : 2);
          if (up) upsw90::runF16_3(at(tn, C), wUp, at(gated, I), (int)grows, C, I);
          else    upsw90::runF16(at(tn, C), wUp, at(gated, I), (int)grows, C, I);
          upSwF16Done = true;
        } else if (!up8 && !tok && !up && down8Off && !diffE8Lt() && !blk16 && krows > 0 &&
                   diffglu80::runUpSwiglu(at(tn, C), Wh(w1), at(gated, I), krows, C, I)) {
          upSwF16Done = true;
        } else if (!up8 && !upI8WideDone && !tok && !up && down8Off && !diffE8Lt() && krows > 0 &&
                   !SCRATCH_DIRECT &&      // (its weights are a second copy, 0.11 GB: Protenix-2 at 600 tokens in 8 GB ran out)
                   ccOf() == 80 && glu80::usePlain(C, I) && smHolds(2, glu80::SMEM) &&
                   (((uintptr_t)at(tn, C) & 15) == 0) && (((uintptr_t)at(gated, I) & 15) == 0)) {
          glu80::upPlainW<half>(at(tn, C), (size_t)krows, C, I, glu80::plainWeightW(Wh(w1), C, I), at(gated, I));
          upSwF16Done = true;
        } else if (!up8 && !tok && !up && down8Off && !diffE8Lt() && !blk16 && krows > 0 &&
                   !SCRATCH_DIRECT && glu80::useExact12(C, I, (size_t)krows) && ptc::f16WeightDropBits(3) == 0 &&
                   ((((uintptr_t)at(tn, C) | (uintptr_t)at(gated, I)) & 15) == 0)) {
          glu80::upExact12(at(tn, C), (size_t)krows, C, I, ptc::kMajor(Wh(w1), C, 2 * I), at(gated, I));
          upSwF16Done = true;
        }
      }
#if (LF_MXFP8_DIFF_SM12 & 1) && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
      bool upMx8Done = false;
      if constexpr (std::is_same_v<T, half>)
        if (!up8 && !upSwF16Done && !upI8WideDone && !blk16 && !tok && up && !noResidual &&
            mx8df12::runLinear(at(tn, C), at(wide, (size_t)3 * I), krows, C, 3 * I, w1)) upMx8Done = true;
      if (!up8 && !upSwF16Done && !upI8WideDone && !upMx8Done) diffLinear16F<T>(blk16, at(tn, C), at(wide, (size_t)(up ? 3 : 2) * I), grows, C, up ? 3 * I : 2 * I, w1);
#else
      if (!up8 && !upSwF16Done && !upI8WideDone) diffLinear16F<T>(blk16, at(tn, C), at(wide, (size_t)(up ? 3 : 2) * I), grows, C, up ? 3 * I : 2 * I, w1);
#endif
      // (a Hopper card's FP8 forms: the down projection an e4m3 GEMM - the gated activation written e4m3 by the SwiGLU, the
      // weight e4m3. Emulated, both are free in the fold - 5CAJ 0.00-0.02 A from the exact one at the same seed, dev/af3.md - and
      // cuBLASLt's FP8 GEMM is ~1 us a call ahead of the f16 one at these shapes)
      bool down8 = sp24Done;
      if constexpr (std::is_same_v<T, half>) {
        static const bool on = fp8Denoiser();
        if ((on || diffE8Lt()) && !tok && I == 1536 && krows >= 64) {      // (the padded rows past krows: bytes nobody reads the products of)
          const bool zy8 = dgemm90::zy8Takes((int)grows, I, C, proj);
          const auto w8 = denW8(Wh(B + ".ffwTransition2"), I, C, zy8);
          if (!upSw90Done) {
            SWIGLU_E8 = downScale;
            swiglu<T>(wide, gated, krows, I, up);
            SWIGLU_E8 = 0.f;
          }
          e8Sat("denoiser: transition gated (down8Scale)", gated, (size_t)krows * I);
          const float downAlpha = 1.f / (downScale * w8.second);
          if (zy8)
            dgemm90::runZy8(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, I, downAlpha);
          else if (dgemm90::useFp8Down((int)grows, I, C))
            dgemm90::runFp8Down(reinterpret_cast<const uint8_t*>(gated), w8.first, proj, (int)grows, downAlpha);
          else
            fp8GemmTN(C, (int)grows, I, downAlpha, w8.first, I, 0, gated, I, 0, proj, C, 0, 1, CUDA_R_16F);
          down8 = true;
        }
      }
      if (!down8) {
        if (!upSwF16Done) swiglu<T>(at(wide, (size_t)(up ? 3 : 2) * I), at(gated, I), krows, I, up);
        bool dDone = false;
        if constexpr (std::is_same_v<T, half>) {
          // (opus-55-opt-h100) the down projection on the hand f16 kernel at 152-row tiles: 9 x 12 = 108 CTAs, one wave
          // (cuBLAS's 128x80 tiles: 11 x 10 = 110). AF3_DOWN152=0: cuBLAS
          static const int down152 = 8;
          const bool dh = (dgemm90::dgemm16HaccMask() & 4) != 0;
          if (down152 && !tok && hopperKernels() && grows > 1216 && grows <= 1368 && C == 768 && I % 64 == 0) {
            if (down152 == 8 && I == 1536) dgemm90::launchF16Ct<1, 152, 8, 1, false, 1536>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C), at(proj, C), (int)grows, C, I, 1.f, dh);
            else if (down152 == 8) dgemm90::launchF16Ct<1, 152, 8, 1>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C), at(proj, C), (int)grows, C, I, 1.f, dh);
            else if (down152 == 6) dgemm90::launchF16Ct<1, 152, 6, 1>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C), at(proj, C), (int)grows, C, I, 1.f, dh);
            else dgemm90::launchF16Ct<1, 152, 5, 1>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C), at(proj, C), (int)grows, C, I, 1.f, dh);
            dDone = true;
          } else if (((dgemm90::dgemmLongOn((int)grows) && grows > 2736) ||
                      (dgemm90::out1w400On() && grows > 1536 && grows <= 2160) ||
                      (true && grows >= 64 && grows <= 1216)) &&
                     !tok && hopperKernels() && C == 768 && I % 64 == 0 && (((uintptr_t)at(proj, C) & 15) == 0)) {
            dgemm90::launchF16ZeroY192Out(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C), at(proj, C), (int)grows, C, I, 1.f, dh);
            dDone = true;
          } else if (dgemm90::f16Exact144() && !tok && hopperKernels() && grows > 2160 && grows <= 2736 && C == 768 && I % 64 == 0) {
            // 6 x 19 = 114 CTAs = exact 1.000 wave on 114 SMs, ST=6, K=1536 unrolled, full PDL!
            if (I == 1536) dgemm90::launchF16Ct<2, 144, 6, 1, false, 1536>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C), at(proj, C), (int)grows, C, I, 1.f, dh);
            else dgemm90::launchF16Ct<2, 144, 6, 1>(at(gated, I), ptc::kMajor(Wh(B + ".ffwTransition2"), I, C), at(proj, C), (int)grows, C, I, 1.f, dh);
            dDone = true;
          }
          if (!dDone && !tok && !blk16 && glu80::gemm12(at(gated, I), grows, I, C, Wh(B + ".ffwTransition2"), at(proj, C))) dDone = true;
        }
#if (LF_MXFP8_DIFF_SM12 & 1) && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
        if constexpr (std::is_same_v<T, half>)
          if (!dDone && !blk16 && !tok && !noResidual && mx8df12::runLinear(at(gated, I), at(proj, C), krows, I, C, B + ".ffwTransition2")) dDone = true;
#endif
        if constexpr (std::is_same_v<T, half>) {
          if (!dDone && wDownI8) {
            diffi8::launchLinear(wDownI8, at(gated, I), i8G, i8GSc, false, at(proj, C), krows, I, C, 1.f);
            dDone = true;
          }
        }
        if (!dDone) diffLinear16F<T>(blk16, at(gated, I), at(proj, C), grows, I, C, B + ".ffwTransition2");
      }
    }
  }
  // the last block's transition residual
  if (krows) {
    const T* zLastAtt = gRaw + (size_t)(tc.nblocks - 1) * 2 * C;
    const T* zLast = zLastAtt + C;
    size_t gw = (C & 3) == 0 && (ldr & 3) == 0 && (size_t)krows * C < (1ull << 32) ? ((size_t)krows * C) >> 2 : (size_t)krows * C;
    if (noResidual)
      addGatedStridedK<T><<<blocks(gw), 256, 0, STREAM>>>(at(act, C), at(att, C), at(zLastAtt, ldr),
                                                          ldr, krows, C, n, at(proj, C), at(zLast, ldr));
    else if (std::is_same_v<T, half> && DT_DEFER_LAST && !tok && C == 768)
      DT_LAST_RES = { reinterpret_cast<const half*>(proj), reinterpret_cast<const half*>(zLast), (int)ldr, n, true, useAct16 ? actBf : nullptr };
    else
      addGatedStridedK<T><<<blocks(gw), 256, 0, STREAM>>>(at(act, C), at(proj, C), at(zLast, ldr),
                                                          ldr, krows, C, n);
  }
  if (tok) {                    // every rank's rows of the output, for the decoder
    mg::Shared& aS = mg::shared("sh.dt.act", (size_t)n * C * 4);
    // (this rank's rows pushed into every other rank's buffer, then every other rank's read from this one's own)
    if (held) pushRowsF32K<<<blocks((size_t)held * C * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(aS, n), act, (size_t)C);
    mg::fence();
    PeerAct pa{}; pa.world = mg::WORLD; pa.rank = mg::RANK;
    for (int r = 0; r < mg::WORLD; ++r) { int a, e; sh::rowsOf(n, r, a, e); pa.lo[r] = a; pa.p[r] = (const float*)aS.local; }
    gatherActK<<<blocks((size_t)n * (C / 4)), 256, 0, STREAM>>>(pa, act, n, C);
    mg::fence();                // (no rank rewrites its rows before every other has read them)
  }
}

// (opus-55-opt-h100 5e44dd0) decoder entry in f16: defer the transformer's last transition residual into
// one pass with the output LayerNorm writing f16, then f16 token projection instead of TF32. AF3_DEC16=0: off.
inline bool dec16On() { static const bool on = true; return on; }
template <bool ADD, bool ACT16 = false>
__global__ void __launch_bounds__(256) addLnHalf768K(const float* __restrict__ x, const half* __restrict__ y, const half* gate, int ld,
                                                     int period, size_t rows, const float* __restrict__ scale,
                                                     const float* __restrict__ offset, half* __restrict__ out) {
  if (ADD) { const unsigned long long oR = LF_DT_OFF[1]; if (oR) gate += oR; }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  size_t r, pr;
  if constexpr (ADD) {
    pr = (size_t)blockIdx.y * 8 + warp;
    if (pr >= (size_t)period) return;
    r = (size_t)blockIdx.x * (size_t)period + pr;
    if (r >= rows) return;
  } else {
    r = (size_t)blockIdx.x * 8 + warp;
    if (r >= rows) return;
    pr = 0;
  }
  float4 v[6];
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int c = i * 128 + lane * 4;
    if constexpr (ACT16) {
      const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(x) + r * 768 + c);
      v[i] = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                         __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    } else {
      v[i] = *reinterpret_cast<const float4*>(x + r * 768 + c);
    }
    if (ADD) {
      const float4 yv = load4(y + r * 768 + c), gv = load4(gate + pr * ld + c);
      v[i].x += yv.x * sigmH(gv.x); v[i].y += yv.y * sigmH(gv.y); v[i].z += yv.z * sigmH(gv.z); v[i].w += yv.w * sigmH(gv.w);
    }
    s += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s * (1.f / 768.f);
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    v[i].x -= mean; v[i].y -= mean; v[i].z -= mean; v[i].w -= mean;
    q += (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
  const float inv = rsqrtf(q * (1.f / 768.f) + 1e-5f);
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int c = i * 128 + lane * 4;
    const float4 sc = *reinterpret_cast<const float4*>(scale + c);
    const float4 of = offset ? *reinterpret_cast<const float4*>(offset + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    __half2 h0 = __floats2half2_rn(v[i].x * inv * sc.x + of.x, v[i].y * inv * sc.y + of.y);
    __half2 h1 = __floats2half2_rn(v[i].z * inv * sc.z + of.z, v[i].w * inv * sc.w + of.w);
    uint2 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(out + r * 768 + c) = u;
  }
}
// The five samples' token transformer as TWO chains side by side on two streams (common.cuh's Side): DT_SPLIT samples on the main
// stream, the rest beside them. The samples share only what they read, and a kernel whose last wave leaves SMs idle no longer
// holds up the next. An RTX PRO 4000 Blackwell's whole diffusion, 3 | 2 against one chain with mx8diff12.h's 8-bit transition: 600
// tokens -3.9%, 640 -4.2%, 1,000 -1.3%, 1,400 -0.6%, byte-identical. At 400 it loses 5.6% of the blocks and at 200 8.3%
// (the smaller launches cost more than the tails; and two samples under 1,000 rows take another cuBLAS kernel, so other bytes):
// from LF_DT_SPLIT_MIN tokens. Not measured elsewhere.
// The eager step runs the two in turn: it makes the GEMM plans of both row counts. --define=LF_DT_SPLIT=0: one chain.
#ifndef LF_DT_SPLIT
#define LF_DT_SPLIT 3
#endif
#ifndef LF_DT_SPLIT_MIN
#define LF_DT_SPLIT_MIN 600
#endif
inline LF_TLS int DT_SPLIT = LF_DT_SPLIT;
struct DtParts { int cut; DtLastRes r[2]; };             // samples before the cut; each part's deferred last residual
inline DtParts tokenTransformer(float* act, const float* cond, const float* mask, int n, bool dec16, bool sideOk, bool may, size_t levels) {
  DtParts p{};
  const int all = NS;
  struct Back { int ns = NS; ~Back() { NS = ns; SCRATCH_NS = nullptr; DT_DEFER_LAST = false; } } back;       // (a throw's way out too: --serve goes on)
  auto part = [&](int k, int first, int count) {
    NS = count; DT_LAST_RES = {}; DT_DEFER_LAST = dec16;
    if (DIFF_HALF) diffusionTransformer<half>(act + (size_t)first * n * 768, cond, mask, n);
    else diffusionTransformer<float>(act, cond, mask, n);
    p.r[k] = DT_LAST_RES; DT_LAST_RES = {}; DT_DEFER_LAST = false; NS = all;
  };
  const bool split = DT_SPLIT > 0 && DT_SPLIT < all && may && dec16 && all == 5 && n >= LF_DT_SPLIT_MIN && ccOf() == 120 && tri90::smCount() < 114 &&
                     MASK_ALL_ONES && !M.flag("diffusion.transformer.noResidual") && !shortPair((size_t)n * n, 128) &&
                     // the chains share only what neither writes: every block's bias held (pn16 set: some are rebuilt during the step)
                     !TCACHE.pn16 && !(!fp8Tensor() && lfmath::allowApprox() && n >= 1000) &&
                     // and room for both chains' scratch, each with gates of its own as the first step makes them, beside what the fold asks for
                     // next (precomputeNow: every level's conditioning, pre.sn's rows counted twice as lever() does, one level's gates).
                     // Declined those, both chains make their gates in every step, and one chain is faster. The answer is the first
                     // step's for the whole fold (roomFor keeps it)
                     roomFor(n * (768 * (size_t)(all * 48 + 2 * 24 * 6 * 2) + 24 * 6 * 768 * 2 + 392 * 4 + levels * (3 * 384 + 768 + 392) * 4));
  if (!split) { p.cut = all; part(0, 0, all); return p; }
  p.cut = DT_SPLIT;
  DT_FORK = false;      // (a noResidual block's own fork, none here: set, mx8diff12's 8-bit transition would refuse the side stream)
  SideStream& x = sideStream();
  if (sideOk) CK(cudaEventRecord(x.ev[2], STREAM));
  {
    Side side = sideOk ? Side(x.ev[2], x.ev[3]) : Side();
    SCRATCH_NS = "@side"; part(1, p.cut, all - p.cut); SCRATCH_NS = nullptr;
    side.join(false);
  }
  part(0, 0, p.cut);
  if (sideOk) CK(cudaStreamWaitEvent(STREAM, x.ev[3], 0));
  return p;
}
// the output norm, with each part's deferred residual
inline void decoderNorm(const DtParts& p, const float* act, half* actH, int n, size_t rows) {
  const float* sc = W("diffusion.outputNormScale"); const float* of = Wopt("diffusion.outputNormOffset");
  for (int k = 0; k < 2; ++k) {
    const size_t r0 = k ? (size_t)p.cut * n : 0, r = k ? rows - r0 : std::min(rows, (size_t)p.cut * n);
    if (!r) continue;
    const DtLastRes& lr = p.r[k]; const float* a = act + r0 * 768; half* o = actH + r0 * 768;
    const dim3 grid((unsigned)((r + lr.period - 1) / std::max(lr.period, 1)), (unsigned)((lr.period + 7) / 8));
    if (lr.pending && lr.actBf) addLnHalf768K<true, true><<<grid, 256, 0, STREAM>>>(reinterpret_cast<const float*>(lr.actBf), lr.y, lr.g, lr.ld, lr.period, r, sc, of, o);
    else if (lr.pending) addLnHalf768K<true, false><<<grid, 256, 0, STREAM>>>(a, lr.y, lr.g, lr.ld, lr.period, r, sc, of, o);
    else addLnHalf768K<false><<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(a, nullptr, nullptr, 0, 1, r, sc, of, o);
  }
}

// ---------------------------------------------------------------- the decoder

// act[q] = (t2q.mask[q] ? proj[token of t2q.idx[q]] : 0) + skip[q], times the query's mask - what
// broadcastTokensK, convert(t2q, ...) and addSkipMaskK computed in three passes
// Sample-swizzled 2D PDL fast path for AF3 broadcastSkip (C=128, !RAW, xq/xk pre-norm, !chained):
// grid=(NS, (q1+7)/8) shares s1/h1/s2/h2/idx/gmask/qMask across all NS samples in L2, preloads step-invariant inputs +
// encoder skip before PDL_WAIT(), fires PDL_TRIGGER() for downstream atomQkv90LnTK TMA weight loads, and uses 1-pass LN.
template <class TO, bool C16 = false>
__global__ void __launch_bounds__(256, 6)
broadcastSkip2DK(const float* __restrict__ proj, const int* __restrict__ idx, const float* __restrict__ gmask,
                 const float* __restrict__ skip, const float* __restrict__ qMask, float* __restrict__ act,
                 size_t q1, int tokens, int dense,
                 const float* __restrict__ s1, const float* __restrict__ h1,
                 const float* __restrict__ s2, const float* __restrict__ h2,
                 TO* __restrict__ xq, TO* __restrict__ xk,
                 const half* __restrict__ s1_16 = nullptr, const __nv_bfloat16* __restrict__ h1_16 = nullptr,
                 const half* __restrict__ s2_16 = nullptr, const __nv_bfloat16* __restrict__ h2_16 = nullptr,
                 __nv_bfloat16* __restrict__ actBf16 = nullptr) {
  const size_t k = (size_t)blockIdx.x;
  const size_t gq = (size_t)blockIdx.y * 8 + (size_t)(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, c = lane << 2;
  const bool ok = gq < q1;
  float gm = 0.f, qm = 0.f;
  unsigned tok = 0u;
  float4 sk = make_float4(0.f, 0.f, 0.f, 0.f), a = sk, b = sk, c2 = sk, d = sk;
  uint2 aH = make_uint2(0u, 0u), bB = aH, c2H = aH, dB = aH;
  const size_t outOff = (k * q1 + gq) * 128 + c;
  if (ok) {
    gm = __ldg(gmask + gq);
    if (gm != 0.f) {
      const unsigned raw = (unsigned)__ldg(idx + gq);
      tok = dense == 24 ? (raw / 24u) : (raw / (unsigned)dense);
    }
    sk = __ldg(reinterpret_cast<const float4*>(skip + outOff));
    qm = __ldg(qMask + gq);
    const size_t kb = gq * 128 + c;
    if constexpr (C16) {
      aH  = __ldg(reinterpret_cast<const uint2*>(s1_16 + kb));
      bB  = __ldg(reinterpret_cast<const uint2*>(h1_16 + kb));
      c2H = __ldg(reinterpret_cast<const uint2*>(s2_16 + kb));
      dB  = __ldg(reinterpret_cast<const uint2*>(h2_16 + kb));
    } else {
      a  = __ldg(reinterpret_cast<const float4*>(s1 + kb));
      b  = __ldg(reinterpret_cast<const float4*>(h1 + kb));
      c2 = __ldg(reinterpret_cast<const float4*>(s2 + kb));
      d  = __ldg(reinterpret_cast<const float4*>(h2 + kb));
    }
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (!ok) return;
  const float4 v = (gm != 0.f)
      ? __ldg(reinterpret_cast<const float4*>(proj + ((size_t)tok + k * (size_t)tokens) * 128 + c))
      : make_float4(0.f, 0.f, 0.f, 0.f);
  const float4 act4 = make_float4((v.x + sk.x) * qm, (v.y + sk.y) * qm, (v.z + sk.z) * qm, (v.w + sk.w) * qm);
  if constexpr (C16) {
    if (actBf16) *reinterpret_cast<uint2*>(actBf16 + outOff) = affn90::f42bf2(act4);
    else         *reinterpret_cast<float4*>(act + outOff) = act4;
  } else {
    *reinterpret_cast<float4*>(act + outOff) = act4;
  }
  float sum = (act4.x + act4.y) + (act4.z + act4.w);
  float ss  = fmaf(act4.x, act4.x, fmaf(act4.y, act4.y, fmaf(act4.z, act4.z, act4.w * act4.w)));
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, o);
    ss  += __shfl_xor_sync(0xffffffffu, ss,  o);
  }
  const float mean = sum * (1.f / 128.f);
  const float inv = rsqrtf(fmaxf(fmaf(-mean, mean, ss * (1.f / 128.f)), 0.f) + 1e-5f);
  const float mi = -mean * inv;
  const float n0 = fmaf(act4.x, inv, mi), n1 = fmaf(act4.y, inv, mi), n2 = fmaf(act4.z, inv, mi), n3 = fmaf(act4.w, inv, mi);
  if constexpr (C16) {
    a = affn90::h2f4(aH); b = affn90::bf2f4(bB); c2 = affn90::h2f4(c2H); d = affn90::bf2f4(dB);
  }
  store4(xq + outOff, fmaf(a.x, n0, b.x),  fmaf(a.y, n1, b.y),  fmaf(a.z, n2, b.z),  fmaf(a.w, n3, b.w));
  store4(xk + outOff, fmaf(c2.x, n0, d.x), fmaf(c2.y, n1, d.y), fmaf(c2.z, n2, d.z), fmaf(c2.w, n3, d.w));
}

template <class TO = float, bool RAW = false>
__global__ void broadcastSkipK(const float* __restrict__ proj, const int* __restrict__ idx, const float* __restrict__ gmask,
                               const float* __restrict__ skip, const float* __restrict__ qMask, float* __restrict__ act,
                               size_t rows, int C, size_t q1, int tokens, int dense,
                               const float* __restrict__ s1 = nullptr, const float* __restrict__ h1 = nullptr,
                               const float* __restrict__ s2 = nullptr, const float* __restrict__ h2 = nullptr,
                               TO* __restrict__ xq = nullptr, TO* __restrict__ xk = nullptr, bool chained = false,
                               const float* __restrict__ s3 = nullptr, const float* __restrict__ h3 = nullptr, TO* __restrict__ tn = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2);
    if (t >= rows * c4) return;
    size_t q; int c;
    if (C == 128) { q = t >> 5; c = (int)(t & 31) << 2; }
    else if (rows * c4 < (1ull << 32)) {
      unsigned u = (unsigned)t, cu = (unsigned)c4, qu = u / cu;
      q = qu; c = (int)((u - qu * cu) << 2);
    } else { q = t / c4; c = (int)(t % c4) << 2; }
    size_t gq = rows <= q1 ? q : (q < (1ull << 32) ? (unsigned)q % (unsigned)q1 : q % q1);
    size_t k = rows <= q1 ? 0 : (q < (1ull << 32) ? (unsigned)q / (unsigned)q1 : q / q1);
    const unsigned tok = dense == 24 ? ((unsigned)__ldg(idx + gq) / 24u) : ((unsigned)__ldg(idx + gq) / (unsigned)dense);
    float4 v = __ldg(gmask + gq) != 0 ? __ldg(reinterpret_cast<const float4*>(proj + ((size_t)tok + k * tokens) * C + c))
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sk = __ldg(reinterpret_cast<const float4*>(skip + (t << 2)));
    float qm = __ldg(qMask + gq);
    float4 act4 = make_float4((v.x + sk.x) * qm, (v.y + sk.y) * qm, (v.z + sk.z) * qm, (v.w + sk.w) * qm);
    *(float4*)(act + (t << 2)) = act4;
    if (C == 128 && xq) {
      size_t kb = gq * 128 + c;
      float4 a = __ldg(reinterpret_cast<const float4*>(s1 + kb)), b = __ldg(reinterpret_cast<const float4*>(h1 + kb));
      float4 c2 = __ldg(reinterpret_cast<const float4*>(s2 + kb)), d = __ldg(reinterpret_cast<const float4*>(h2 + kb));
      float sum = act4.x + act4.y + act4.z + act4.w;
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      float mean = sum * (1.f / 128.f), qv = (act4.x - mean) * (act4.x - mean) + (act4.y - mean) * (act4.y - mean) + (act4.z - mean) * (act4.z - mean) + (act4.w - mean) * (act4.w - mean);
      for (int o = 16; o; o >>= 1) qv += __shfl_xor_sync(~0u, qv, o);
      float inv = rsqrtf(qv * (1.f / 128.f) + ADA_EPS);
      float n0 = (act4.x - mean) * inv, n1 = (act4.y - mean) * inv, n2 = (act4.z - mean) * inv, n3 = (act4.w - mean) * inv;
      float q0 = a.x * n0 + b.x, q1v = a.y * n1 + b.y, q2 = a.z * n2 + b.z, q3 = a.w * n3 + b.w;
      store4(xq + (t << 2), q0, q1v, q2, q3);
      if (chained) {
        float sq = q0 + q1v + q2 + q3;
        for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
        float mean2 = sq * (1.f / 128.f), v2 = (q0 - mean2) * (q0 - mean2) + (q1v - mean2) * (q1v - mean2) + (q2 - mean2) * (q2 - mean2) + (q3 - mean2) * (q3 - mean2);
        for (int o = 16; o; o >>= 1) v2 += __shfl_xor_sync(~0u, v2, o);
        float inv2 = rsqrtf(v2 * (1.f / 128.f) + ADA_EPS);
        store4(xk + (t << 2), c2.x * ((q0 - mean2) * inv2) + d.x, c2.y * ((q1v - mean2) * inv2) + d.y,
               c2.z * ((q2 - mean2) * inv2) + d.z, c2.w * ((q3 - mean2) * inv2) + d.w);
      } else {
        store4(xk + (t << 2), c2.x * n0 + d.x, c2.y * n1 + d.y, c2.z * n2 + d.z, c2.w * n3 + d.w);
      }
      if (tn) {
        float4 e3 = __ldg(reinterpret_cast<const float4*>(s3 + kb)), f3 = __ldg(reinterpret_cast<const float4*>(h3 + kb));
        store4(tn + (t << 2), e3.x * n0 + f3.x, e3.y * n1 + f3.y, e3.z * n2 + f3.z, e3.w * n3 + f3.w);
      }
    }
    return;
  }
  if (t >= rows * C) return;
  size_t q; int c;
  if (rows * C < (1ull << 32)) {
    unsigned u = (unsigned)t, cu = (unsigned)C, qu = u / cu;
    q = qu; c = (int)(u - qu * cu);
  } else { q = t / C; c = (int)(t % C); }
  size_t gq = rows <= q1 ? q : (q < (1ull << 32) ? (unsigned)q % (unsigned)q1 : q % q1);
  size_t k = rows <= q1 ? 0 : (q < (1ull << 32) ? (unsigned)q / (unsigned)q1 : q / q1);
  float v = gmask[gq] != 0 ? proj[((size_t)((unsigned)idx[gq] / (unsigned)dense) + k * tokens) * C + c] : 0.f;
  act[t] = (v + skip[t]) * qMask[gq];
}
// upd[row] = LN(act[row] * qMask) W, W (C, 3): scaleByRowK, layerNormSlowK and linear in one pass
template <class TY = float>
__global__ void __launch_bounds__(128, 12)
maskLnProject3K(const float* __restrict__ act, const float* __restrict__ qMask, size_t q1, size_t rows, int C,
                const float* __restrict__ scale, const float* __restrict__ offset, const float* __restrict__ Wp,
                float* __restrict__ upd, const TY* __restrict__ prevY = nullptr, const float* __restrict__ prevGate = nullptr,
                const TY* __restrict__ prevAtt = nullptr, const float* __restrict__ prevAttGate = nullptr) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* x = act + row * C;
  size_t pr = row < q1 ? row : (row <= UINT32_MAX ? (unsigned)row % (unsigned)q1 : row % q1);
  float m = __ldg(qMask + pr);
  auto val = [&](int c) {
    float v = __ldg(x + c);
    if (prevAtt) v += toF(prevAtt[row * C + c]) * __ldg(prevAttGate + pr * C + c);
    if (prevY) v += toF(prevY[row * C + c]) * __ldg(prevGate + pr * C + c);
    return v * m;
  };
  if (C == 128) {
    float xv[4], s = 0, v = 0, y0 = 0, y1 = 0, y2 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xv[k] = val(lane + 32 * k); s += xv[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s * (1.f / 128.f);
#pragma unroll
    for (int k = 0; k < 4; ++k) { float d = xv[k] - mean; v += d * d; }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    float inv = rsqrtf(v * (1.f / 128.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int c = lane + 32 * k;
      float l = (xv[k] - mean) * inv * __ldg(scale + c) + (offset ? __ldg(offset + c) : 0.f);
      y0 += l * __ldg(Wp + c * 3); y1 += l * __ldg(Wp + c * 3 + 1); y2 += l * __ldg(Wp + c * 3 + 2);
    }
    for (int o = 16; o; o >>= 1) {
      y0 += __shfl_xor_sync(~0u, y0, o); y1 += __shfl_xor_sync(~0u, y1, o); y2 += __shfl_xor_sync(~0u, y2, o);
    }
    if (lane == 0) { upd[row * 3] = y0; upd[row * 3 + 1] = y1; upd[row * 3 + 2] = y2; }
    return;
  }
  float s = 0;
  for (int c = lane; c < C; c += 32) s += val(c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = val(c) - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + 1e-5f);
  float y0 = 0, y1 = 0, y2 = 0;
  for (int c = lane; c < C; c += 32) {
    float l = (val(c) - mean) * inv * scale[c] + (offset ? offset[c] : 0.f);
    y0 += l * Wp[c * 3]; y1 += l * Wp[c * 3 + 1]; y2 += l * Wp[c * 3 + 2];
  }
  for (int o = 16; o; o >>= 1) {
    y0 += __shfl_xor_sync(~0u, y0, o); y1 += __shfl_xor_sync(~0u, y1, o); y2 += __shfl_xor_sync(~0u, y2, o);
  }
  if (lane == 0) { upd[row * 3] = y0; upd[row * 3 + 1] = y1; upd[row * 3 + 2] = y2; }
}
struct DecoderCache { std::vector<AtomBlockCache> blocks; int C, heads, D, perToken; };
inline DecoderCache prepareDecoder(const EncoderOut& enc) {
  const std::string Dd = "diffusion.decoder";
  AtomShape sh = atomShape();
  DecoderCache d;
  d.C = (int)M.meta(Dd + ".channels"); int Cp = (int)M.meta(Dd + ".pairChannels");
  d.heads = (int)M.meta(Dd + ".heads"); d.D = (int)M.meta(Dd + ".dimension");
  d.perToken = (int)M.meta(Dd + ".perTokenChannels");
  size_t qRows = (size_t)sh.subsets * sh.queries;
  int nblocks = 0; while (M.has(Dd + ".blocks." + std::to_string(nblocks) + ".qProjection")) ++nblocks;
  std::vector<float*> logits = atomPairLogits(Dd, enc.pair, qRows * sh.keys, Cp, nblocks, d.heads, sh);
  const float* cond = enc.qCond;
  if (M.flag("trunk.dialect.chaiAtomStack")) {
    // chai conditions its decoder on a second, affine LayerNorm of the encoder's conditioning, and restricts its
    // attention to one reference space as the encoder does
    float* c2 = scratch<float>("dec.cond", qRows * d.C);
    layerNormSlow(enc.qCond, c2, qRows, d.C, W(Dd + ".postAtomCondLayerNormScale"), W(Dd + ".postAtomCondLayerNormOffset"));
    cond = c2;
    Gather tq = gatherOf("batch.tokensToQueries"), tk = gatherOf("batch.tokensToKeys");
    size_t per = (size_t)sh.subsets * d.heads * sh.queries * sh.keys;
    for (float* pl : logits)
      sameRefSpaceMaskK<<<blocks(per), 256, 0, STREAM>>>(pl, enc.qUid, tq.mask, enc.kUid, tk.mask, sh.subsets, d.heads,
                                                         sh.queries, sh.keys);
  }
  // (not for helixfold3's slot-rotated stacks: crossAttentionBlockT takes the plain kernel there, which reads the logits
  // unpacked - packed, every half-precision fold read a scrambled pair bias, denoise 7.7e-2 against the oracle)
  if (!enc.slotRope)
    packAtomPairLogitsMMA(logits, enc.qMask, enc.kMask, sh.subsets, d.heads, d.D, sh.queries, sh.keys,
                          M.flag(Dd + ".blocks.0.keyMaskedAtomAttention"));
  for (int b = 0; b < nblocks; ++b)
    d.blocks.push_back(prepareAtomBlock(Dd + ".blocks." + std::to_string(b), cond, qRows, d.C, logits[b]));
  return d;
}
// Step-boundary fusion hooks (AF3_STEP_FUSE=1): let sampler.cuh's while-loop fuse scalePositionsK into
// augmentAndPreCopyStepK and fuse convertK + denoiseOutK into multi-CTA eulerConvertDenoiseStepK.
inline LF_TLS float* DN_SCALED_GIVEN = nullptr;
inline LF_TLS bool DEC_RAW_UPD = false;
struct DecFuseLnInfo {
  bool request = false;
  bool fused = false;
  const float* qMask = nullptr;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const float* Wp = nullptr;
};
inline LF_TLS DecFuseLnInfo DEC_FUSE_LN{};

inline float* atomDecoder(const float* tokenAct, const EncoderOut& enc, const DecoderCache& d, const half* tokenActH = nullptr) {
  const std::string Dd = "diffusion.decoder";
  AtomShape sh = atomShape();
  int C = d.C;
  size_t atoms = (size_t)sh.tokens * sh.dense, q1 = (size_t)sh.subsets * sh.queries, qRows = q1 * NS;
  Gather t2q = gatherOf("batch.tokenAtomsToQueries"), q2t = gatherOf("batch.queriesToTokenAtoms");
  float* proj = scratch<float>("dec.proj", (size_t)sh.tokens * NS * C);
  if (tokenActH) linear<half, float>(tokenActH, proj, (size_t)sh.tokens * NS, d.perToken, C, Dd + ".projectTokenFeaturesForBroadcast");
  else linear<float, float>(tokenAct, proj, (size_t)sh.tokens * NS, d.perToken, C, Dd + ".projectTokenFeaturesForBroadcast");
  // broadcast to token atoms, gather to queries, add the skip and mask: one pass, nothing between
  float* act = scratch<float>("dec.act", qRows * C);
  // (the diffusion's tokens split: this rank's subsets and their halo only - ATOM_S0/S1)
  const bool part = ATOM_S1 > ATOM_S0 && NS == 1;
  const size_t r0 = part ? (size_t)ATOM_S0 * sh.queries : 0, R = part ? (size_t)(ATOM_S1 - ATOM_S0) * sh.queries : qRows;
  AtomStep st{ gatherOf("batch.queriesToKeys"), enc.qMask, enc.kMask, M.flag(Dd + ".blocks.0.keyMaskedAtomAttention"),
               M.flag(Dd + ".blocks.0.diffusionNoResidual"), enc.slotRope };
  bool preNorm0 = C == 128 && !d.blocks.empty();
  const int c16m = atomC16Mode(q1);
  bool decUp0 = false;
  if (!d.blocks.empty()) { int i0 = C * 2; upGatedTransition1(Dd + ".blocks.0", C, i0, decUp0); }
  const bool decC16 = preNorm0 && atomC16Capable(qRows, q1, C, d.heads * d.D, decUp0, st.noResidual,
                                                 d.blocks[0].chained, d.blocks[0].qScale16 != nullptr,
                                                 false, part, R);
  const bool decAct16 = decC16 && c16m >= 2;
  __nv_bfloat16* actBf16 = decAct16 ? scratch<__nv_bfloat16>("ab.act16", qRows * C) : nullptr;
  auto launchSkip = [&](auto typeTag) {
    using T = decltype(typeTag);
    const float *s1 = nullptr, *h1 = nullptr, *s2 = nullptr, *h2 = nullptr, *s3 = nullptr, *h3 = nullptr;
    T *xq = nullptr, *xk = nullptr, *tn = nullptr;
    bool chained = false;
    if (preNorm0) {
      const AtomBlockCache& bc0 = d.blocks[0];
      auto at = [](const float* p, size_t k) { return p ? p + k : p; };
      s1 = at(bc0.qScale, r0 * C); h1 = at(bc0.qShift, r0 * C);
      s2 = at(bc0.kScale, r0 * C); h2 = at(bc0.kShift, r0 * C);
      T* xqBase = scratch<T>("ab.xqk", 2 * qRows * C);
      xq = xqBase + r0 * C;
      xk = xqBase + qRows * C + r0 * C;
      chained = bc0.chained;
      if (st.noResidual && !chained) {
        s3 = at(bc0.ffwScale, r0 * C); h3 = at(bc0.ffwShift, r0 * C);
        tn = scratch<T>("ab.tn", qRows * C) + r0 * C;
      }
    }
    static const bool diffBndOn = true;
    if (diffBndOn && !ADA_RAW && C == 128 && xq && !chained && !tn && !part && R == (size_t)NS * q1) {
      if (decC16) {
        const AtomBlockCache& bc0 = d.blocks[0];
        pdlLaunch(broadcastSkip2DK<T, true>, dim3((unsigned)NS, (unsigned)((q1 + 7) / 8)), dim3(256), 0,
          proj, t2q.idx, t2q.mask, enc.skip, enc.qMask, act, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk,
          bc0.qScale16, bc0.qShift16, bc0.kScale16, bc0.kShift16, actBf16);
      } else {
        pdlLaunch(broadcastSkip2DK<T, false>, dim3((unsigned)NS, (unsigned)((q1 + 7) / 8)), dim3(256), 0,
          proj, t2q.idx, t2q.mask, enc.skip, enc.qMask, act, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk,
          (const half*)nullptr, (const __nv_bfloat16*)nullptr, (const half*)nullptr, (const __nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr);
      }
    } else if (ADA_RAW)
      broadcastSkipK<T, true><<<blocks((C & 3) == 0 ? (R * (C >> 2)) : (R * C)), 256, 0, STREAM>>>(
        proj, t2q.idx + r0, t2q.mask + r0, enc.skip + r0 * C, enc.qMask + r0,
        act + r0 * C, R, C, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk, chained, s3, h3, tn);
    else
      broadcastSkipK<T, false><<<blocks((C & 3) == 0 ? (R * (C >> 2)) : (R * C)), 256, 0, STREAM>>>(
        proj, t2q.idx + r0, t2q.mask + r0, enc.skip + r0 * C, enc.qMask + r0,
        act + r0 * C, R, C, q1, sh.tokens, sh.dense, s1, h1, s2, h2, xq, xk, chained, s3, h3, tn);
  };
#if defined(LF_AF3_MAIN_TU)
  const bool fqOn = preNorm0 && atomFqOn(Dd, d.blocks, q1, C, d.heads * d.D, st.noResidual, false, part);
#else
  const bool fqOn = false;
#endif
  if (fqOn) {
#if defined(LF_AF3_MAIN_TU)
    actBf16 = scratch<__nv_bfloat16>("ab.act16", qRows * C);
    atomFqStart(1, Dd + ".blocks.0", d.blocks[0], q1, enc.skip, proj, t2q.idx, t2q.mask, enc.qMask, nullptr, (size_t)sh.tokens, sh.dense, actBf16);
#endif
  } else if (ATOM_HALF) launchSkip(half{}); else launchSkip(0.f);
  bool maskPerBlock = M.flag(Dd + ".blocks.0.maskAtomActPerBlock");
  bool prevFolded = false;
  for (size_t b = 0; b < d.blocks.size(); ++b) {
    const bool last = b + 1 == d.blocks.size();
    const float* prevGate = (b > 0 && !prevFolded) ? d.blocks[b - 1].tg : nullptr;
    const float* prevAttGate = (b > 0 && st.noResidual) ? d.blocks[b - 1].zg : nullptr;
    const float* prevMask = (b > 0 && !prevFolded && maskPerBlock) ? enc.qMask : nullptr;
    bool folded = false;
    const AtomFq* fq = nullptr;
#if defined(LF_AF3_MAIN_TU)
    const AtomFq fqStep{ last ? nullptr : &d.blocks[b + 1], Dd + ".blocks." + std::to_string(b + 1), actBf16 };
    if (fqOn) fq = &fqStep;
#endif
    crossAttentionBlock(act, st, d.blocks[b], sh, C, d.heads, d.D, Dd + ".blocks." + std::to_string(b),
                        prevGate, prevMask, true, nullptr,
                        prevAttGate, b == 0 && preNorm0,
                        maskPerBlock ? enc.qMask : nullptr, &folded,
                        nullptr, nullptr,
                        actBf16, decC16, decAct16, decAct16 && !last, fq);
    prevFolded = folded;
  }
  if (lenW(Dd + ".atomFeaturesToPositionUpdate") != (size_t)C * 3) { fprintf(stderr, "decoder: position update is not C x 3\n"); lfExit(1); }
  if (DEC_RAW_UPD && DEC_FUSE_LN.request && ATOM_HALF && C == 128 && !part && !st.noResidual && prevFolded) {
    DEC_FUSE_LN.fused = true;
    DEC_FUSE_LN.qMask = enc.qMask;
    DEC_FUSE_LN.lnScale = W(Dd + ".atomFeaturesLayerNormScale");
    DEC_FUSE_LN.lnOffset = Wopt(Dd + ".atomFeaturesLayerNormOffset");
    DEC_FUSE_LN.Wp = W(Dd + ".atomFeaturesToPositionUpdate");
    return act;
  }
  float* upd = scratch<float>("dec.upd", qRows * 3);
  const bool hasTr2Last = !d.blocks.empty() && hasW(Dd + ".blocks." + std::to_string(d.blocks.size() - 1) + ".Transition2");
  const float* prevGate = (d.blocks.empty() || prevFolded) ? nullptr : d.blocks.back().tg + r0 * C;
  const float* prevAttGate = (!d.blocks.empty() && st.noResidual) ? d.blocks.back().zg + r0 * C : nullptr;
  int Wd = d.heads * d.D;
  if (ATOM_HALF) {
    const half* prevProj = (d.blocks.empty() || prevFolded) ? nullptr : scratch<half>("ab.projected", qRows * C) + r0 * C;
    const half* prevAtt = prevAttGate ? (hasTr2Last ? scratch<half>("ab.attention", qRows * C) + r0 * C : scratch<half>("ab.gathered", qRows * Wd) + r0 * Wd) : nullptr;
    maskLnProject3K<half><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act + r0 * C, enc.qMask + r0, q1, R, C,
      W(Dd + ".atomFeaturesLayerNormScale"), Wopt(Dd + ".atomFeaturesLayerNormOffset"), W(Dd + ".atomFeaturesToPositionUpdate"), upd + r0 * 3,
      prevProj, prevGate, prevAtt, prevAttGate);
  } else {
    const float* prevProj = d.blocks.empty() ? nullptr : scratch<float>("ab.projected", qRows * C) + r0 * C;
    const float* prevAtt = prevAttGate ? (hasTr2Last ? scratch<float>("ab.attention", qRows * C) + r0 * C : scratch<float>("ab.gathered", qRows * Wd) + r0 * Wd) : nullptr;
    maskLnProject3K<float><<<(unsigned)((R + 3) / 4), 128, 0, STREAM>>>(act + r0 * C, enc.qMask + r0, q1, R, C,
      W(Dd + ".atomFeaturesLayerNormScale"), Wopt(Dd + ".atomFeaturesLayerNormOffset"), W(Dd + ".atomFeaturesToPositionUpdate"), upd + r0 * 3,
      prevProj, prevGate, prevAtt, prevAttGate);
  }
  if (DEC_RAW_UPD) return upd;
  float* out = scratch<float>("dec.out", atoms * NS * 3);
  convert(q2t, upd, out, 3, q1, NS);
  return out;
}

// ---------------------------------------------------------------- one denoiser call
// EDM's scalings off the device noise level: skip, out and input
__device__ inline void scalings(const float* params, float& skip, float& out, float& in) {
  float s = params[0], d = s * s + 256.f;
  skip = 256.f / d; out = s * 16.f * rsqrtf(d); in = rsqrtf(d);
}
// (over every sample's atoms: `total` atoms, the mask one sample's, `atoms` long)
__global__ void scalePositionsK(const float* __restrict__ x, const float* __restrict__ mask, float* __restrict__ y,
                                size_t total, size_t atoms, const float* __restrict__ params) {
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  float skip, out, in; scalings(params, skip, out, in);
  size_t ma = a < atoms ? a : (total < (1ull << 32) ? (unsigned)a % (unsigned)atoms : a % atoms);
  float m = mask[ma], s0 = x[a * 3] * m * in, s1 = x[a * 3 + 1] * m * in, s2 = x[a * 3 + 2] * m * in;
  y[a * 3] = s0; y[a * 3 + 1] = s1; y[a * 3 + 2] = s2;
}
__global__ void denoiseOutK(const float* __restrict__ x, const float* __restrict__ upd, const float* __restrict__ mask,
                            float* __restrict__ o, size_t total, size_t atoms, const float* __restrict__ params) {
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  float skip, out, in; scalings(params, skip, out, in);
  size_t ma = a < atoms ? a : (total < (1ull << 32) ? (unsigned)a % (unsigned)atoms : a % atoms);
  float m = mask[ma];
  size_t i = a * 3;
  o[i]     = (skip * x[i]     + out * upd[i])     * m;
  o[i + 1] = (skip * x[i + 1] + out * upd[i + 1]) * m;
  o[i + 2] = (skip * x[i + 2] + out * upd[i + 2]) * m;
}

// Everything the denoiser computes once per fold.
struct DiffusionFold {
  const float *trunkSingle, *trunkPair, *targetFeat, *seqMask;
  int n;
  EncoderOut enc; DecoderCache dec;
  cudaGraphExec_t graph = nullptr; const float* graphInput = nullptr; int calls = 0, graphNs = 0;
  const float* eagerInput = nullptr; int eagerNs = 0;   // the shape the last eager (allocating) call ran at
  // every step's single conditioning and its embedding projection, computed in one batch before
  // sampling (precomputeConditioning) - a step only copies its slices in
  std::vector<float> preLevels; float *preSingle = nullptr, *preSnProj = nullptr; bool usePre = false;
  size_t preAsked = 0;              // (how many levels preWanted held: it is emptied before the captured step, which must ask alike)
  std::vector<float> preWanted;     // (asked for before the first step: made before the second - precomputeConditioning)
  bool preG = false; int preLdn = 0, preLdr = 0;     // (every level's transformer conditioning precomputed: LF_DT_OFF)
  // preWin > 0: pre.gN / pre.gR hold only preWin levels, refilled from the compact per-level inputs (preGFill) - the same
  // GEMMs on the same rows as the whole table's, a body of the sampler's loop (or a host-driven step) at a time
  int preWin = 0, preCc = 0, preS = 0;
  int preWinWant = 0;      // (the sampler's loop: the steps one of its bodies takes)
  const half *preWn = nullptr, *preBn = nullptr, *preWr = nullptr, *preBr = nullptr;
  const half *preCn = nullptr, *preCondT = nullptr; const uint8_t* preCond8 = nullptr;
  half *preCnWin = nullptr, *preCondTWin = nullptr; uint8_t* preCond8Win = nullptr;
  const uint8_t* preW8 = nullptr; const float *preDInvSc = nullptr, *preDInvScX = nullptr;
  bool preNorm16Safe = false, preRaw16Safe = false;
};
inline LF_TLS bool GRAPHS = true;
// the denoiser's seams against a stage oracle (oracle.stages.stages.<name>), when one was exported
inline void dtap(const char* name, const float* d, size_t n) {
  if (!d) return;                 // (a tensor given back: the conditioning pair of a large fold)
  std::string k = std::string("oracle.stages.stages.") + name;
  cudaStreamCaptureStatus capturing;
  CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing != cudaStreamCaptureStatusNone) return;
  if (M.has(k) && M.len(k) == n) check((std::string("  ") + name).c_str(), d, n, k);
}
// projection, and the one super block of biases a lazy transformer keeps (a step remakes the rest)
// `lazyBiases`: the preparation's own bias set, one super block of it, made as each step reaches a block
// (dt.bhL0..perSuper-1, prepareTransformer). It does not exist when every super block is held instead: there
// every block takes a dt.bh of its own, which is what diffusionBiasBytes counts, so a caller that is about to
// ask for the whole held set must pass false or it asks for one super block twice
inline size_t diffusionPrepBytes(size_t pairs, int n, bool lazyBiases = true) {
  const std::string T = "diffusion.transformer";
  size_t Cz = (size_t)M.meta("diffusion.conditioning.pairChannels"), Cp = (size_t)M.meta("diffusion.encoder.pairChannels");
  size_t heads = (size_t)M.meta(T + ".heads"), perSuper = (size_t)M.meta(T + ".blocksPerSuperBlock"), nSB = 0;
  while (hasW(T + ".superBlocks." + std::to_string(nSB) + ".pairLogitsProjection")) ++nSB;
  const bool e8 = diffBiasE8On(n, (int)heads, (int)perSuper, (int)(nSB * perSuper), (int)Cz);
  const size_t sbRowB = e8 ? (size_t)diffusionBiasStrideE8(n) : (size_t)diffusionBiasStride(n, (int)heads) * 2;
  return pairs * (Cz * 2 + Cp * 4) + (lazyBiases ? perSuper * heads * (size_t)n * sbRowB : 0);
}
// every block's pair logits held whole (what diff.biasesHeld asks): f16 (or e4m3 under --fp8 --approx), `heads` per block, including row padding
inline size_t diffusionBiasBytes(size_t n) {
  const std::string T = "diffusion.transformer";
  size_t Cz = (size_t)M.meta(T + ".pairChannels");
  size_t heads = (size_t)M.meta(T + ".heads"), perSuper = (size_t)M.meta(T + ".blocksPerSuperBlock"), nSB = 0;
  while (hasW(T + ".superBlocks." + std::to_string(nSB) + ".pairLogitsProjection")) ++nSB;
  const bool e8 = diffBiasE8On((int)n, (int)heads, (int)perSuper, (int)(nSB * perSuper), (int)Cz);
  const size_t rowB = e8 ? (size_t)diffusionBiasStrideE8((int)n) : (size_t)diffusionBiasStride((int)n, (int)heads) * 2;
  return nSB * perSuper * heads * n * rowB;
}
inline DiffusionFold prepareDiffusion(const float* trunkSingle, const float* trunkPair, const float* targetFeat,
                                      const float* seqMask, int n, bool pair16 = TRUNK_PAIR16) {
  DIFF_PAIR16 = pair16;     // (the pair's storage, for the conditioning: diffusionConditioning)
  DiffusionFold f{ trunkSingle, trunkPair, targetFeat, seqMask, n, {}, {} };
  DCACHE.ready = false;
  setNoise(SIGMA_DATA);
  const std::string Pc = "diffusion.conditioning", E = "diffusion.encoder", T = "diffusion.transformer";
  int Cz = (int)M.meta(Pc + ".pairChannels");
  size_t pairs = (size_t)n * n;
  const bool shardedPair = sh::DLO >= 0;
  if (shardedPair && !(DIFF_HALF && hasW(E + ".embedTrunkPairCond"))) {
    fprintf(stderr, "a sharded pair's diffusion streams its conditioning (the f16 path, an encoder taking the pair)\n"); lfExit(1);
  }
  // (and always for a bf16 pair - pair16 - which the conditioning reads only streamed)
  static const bool pairMegaOn = true;
  if (pairMegaOn && n >= 512 && DIFF_HALF && pair16 && !shardedPair && trunkPair && !DIFF_EXTRA_BIAS &&
      hasW(E + ".embedTrunkPairCond") && !hasW(Pc + ".zTrunkProjection") && !hasW(Pc + ".relpeProjection") &&
      !M.flag("trunk.dialect.chaiDiffusionConditioning") &&
      (int)M.meta(Pc + ".trunkPairChannels") == 128 && (int)M.meta(Pc + ".relativeWidth") == 139 &&
      Cz == 128 && (int)M.meta(E + ".pairChannels") == 16 && hopperKernels()) {
    bool megaOk = false;
    prepareTransformer(nullptr, n, &megaOk);
    if (megaOk) {
      float* tp = scratch<float>("enc.tp", pairs * 16);
      if (TCACHE.biasIsE8)
        pairmega::runE8(reinterpret_cast<const __nv_bfloat16*>(trunkPair), tp, TCACHE.biasE8.data(), n, TCACHE.stride);
      else
        pairmega::run(reinterpret_cast<const __nv_bfloat16*>(trunkPair), tp, TCACHE.biasHalf.data(), n, TCACHE.stride);
      PAIR_MEGA_SKIP = true;
      diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n);
      PAIR_MEGA_SKIP = false;
      ENC_TP_GIVEN = tp;
      f.enc = prepareEncoder(E, "atomReference", trunkSingle, nullptr);
      ENC_TP_GIVEN = nullptr; ENC_TP_ROWS = TokenPairRows{};
      f.dec = prepareDecoder(f.enc);
      return f;
    }
  }
  if (DIFF_HALF && (shortPair(pairs, Cz) || shardedPair || pair16) && hasW(E + ".embedTrunkPairCond")) {
    // a card short of room: the conditioning pair streamed - each chunk of rows straight into the
    // encoder's pair projection and the transformer's f16 LayerNorm'd pair, never the f32 pair whole
    // (9 GB at 4192 tokens, beside the trunk's)
    int Cp = (int)M.meta(E + ".pairChannels");
    // (several GPUs on a sharded pair: tp's rows and pn16's this rank's own - the encoder's atom pairs read the other
    // ranks' rows of tp straight from them, ENC_TP_ROWS; its query rows' biases are made from pn16)
    mg::Shared* tpS = shardedPair ? &mg::shared("sh.enc.tp", std::max<size_t>((size_t)sh::maxStored(n) * n, 1) * Cp * 4) : nullptr;
    float* tp = shardedPair ? (float*)tpS->local - (size_t)sh::DLO * n * Cp : scratch<float>("enc.tp", pairs * Cp);  // (by global pair)
    const size_t pnFirst = shardedPair ? (size_t)sh::DLO * n : 0;
    half* pn16 = scratch<half>("dt.pn16", (shardedPair ? std::max<size_t>((size_t)sh::DROWS * n, 1) : pairs) * Cz);
    PAIR_CHUNK_SINK = [&](const float* chunk, size_t p0, size_t r) {
      float* ln = scratch<float>("enc.tpln", r * Cz);
      layerNormSlow(chunk, ln, r, Cz, W(E + ".lnormTrunkPairCondScale"), Wopt(E + ".lnormTrunkPairCondOffset"));
      linear<float, float>(ln, tp + p0 * Cp, r, Cz, Cp, E + ".embedTrunkPairCond");
      layerNormSlowHalfK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(chunk, pn16 + (p0 - pnFirst) * Cz, r, Cz,
                                                                      W(T + ".pairInputLayerNormScale"));
    };
    diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n);
    PAIR_CHUNK_SINK = nullptr;
    if (shardedPair) {          // every rank's rows of tp, where the encoder reads them
      mg::fence();
      ENC_TP_ROWS.world = mg::WORLD;
      for (int r = 0; r < mg::WORLD; ++r) { int a, b; sh::rowsOf(n, r, a, b); ENC_TP_ROWS.lo[r] = a; ENC_TP_ROWS.p[r] = (const float*)tpS->peer[r]; }
    }
    // the chunk loop's working rows given back before the encoder and decoder prepare beside tp and pn16
    // (0.9 GB at 1530 tokens, which is what they ran out of)
    static const bool streamAll = false;
    if (streamAll && mg::WORLD == 1 && !shardedPair)
      releaseScratchStream({ "dc.f2", "dc.f2n", "dc.pairChunk", "dc.trunkRows", "dc.trunkRows16", "dc.rel", "dc.relProj", "dc.tln", "dc.tproj",
                             "enc.tpln", "pt." });
    else
      releaseScratch({ "dc.f2", "dc.f2n", "dc.pairChunk", "dc.trunkRows", "dc.trunkRows16", "dc.rel", "dc.relProj", "dc.tln", "dc.tproj",
                       "enc.tpln", "pt." });
    ENC_TP_GIVEN = tp;
    f.enc = prepareEncoder(E, "atomReference", trunkSingle, nullptr);
    ENC_TP_GIVEN = nullptr; ENC_TP_ROWS = TokenPairRows{};
    if (shardedPair) mg::release({ "sh.enc.tp" });   // (read by the encoder's preparation alone, folded into its atom pairs)
    f.dec = prepareDecoder(f.enc);
    PN16_GIVEN = pn16;
    prepareTransformer(nullptr, n);
    PN16_GIVEN = nullptr;
    return f;
  }
  Conditioning cond = diffusionConditioning(trunkSingle, trunkPair, targetFeat, SIGMA_DATA, n);  // builds the pair
  f.enc = prepareEncoder(E, "atomReference", trunkSingle, cond.pair);
  f.dec = prepareDecoder(f.enc);
  prepareTransformer(cond.pair, n);
  return f;
}
// The conditioning of every step at once: it depends on the step only through its noise level,
// and the sampler knows all of them before it starts - so the Fourier embedding, its projection,
// both transitions and the single-conditioning projection run as a few large GEMMs over
// steps x tokens rows instead of ~15 small kernels a step (68 tokens: ~0.1 ms of a 1.9 ms step)
inline void precomputeNow(DiffusionFold& f, const std::vector<float>& levels);
// 🔴 asked before the sampler's first step, made before its second: the lever (diff.precompute) is then asked of what
// is left beside the step's own buffers, which the first step has made - asked before them, 1,536 tokens with 9.8 GiB
// of an A100 took 1.9 GB of it and the first step ran out at its 0.05 GB attention buffer. (The second step is the one
// a graph captures, so the replayed steps all take the precomputed rows.)
inline void precomputeConditioning(DiffusionFold& f, const std::vector<float>& levels) {
  if (f.calls == 0) { f.preWanted = levels; f.preAsked = levels.size(); f.usePre = false; return; }
  precomputeNow(f, levels);
}
struct PreGWBound { float l1 = 0.f, bMax = 0.f; bool bad = true; };
inline PreGWBound preGWeightBound(const half* W, const half* bias, int M, int K) {
  static LF_TLS std::map<std::tuple<const half*, const half*, int, int>, PreGWBound> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { cache.clear(); }), true);
  (void)hook;
  const auto key = std::make_tuple(W, bias, M, K);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  uint32_t* dOut = scratch<uint32_t>("pre.wb", 3);
  CK(cudaMemsetAsync(dOut, 0, 3 * sizeof(uint32_t), STREAM));
  preGWeightBoundK<<<blocks((size_t)M), 256, 0, STREAM>>>(W, bias, M, K, dOut);
  uint32_t hOut[3] = { 0, 0, 0 };
  CK(cudaMemcpyAsync(hOut, dOut, 3 * sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  PreGWBound b;
  memcpy(&b.l1, &hOut[0], sizeof(float));
  memcpy(&b.bMax, &hOut[1], sizeof(float));
  b.bad = (hOut[2] != 0u) || !std::isfinite(b.l1) || !std::isfinite(b.bMax);
  cache[key] = b;
  return b;
}
inline bool preGF16Active() {      // (sums held in f16: --approx alone, as every other GEMM's)
#if defined(LF_FL90) && !defined(LF_EF2_BUILD)
  return haccAllowed() && hopperKernels() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#else
  return false;
#endif
}
// Pre-diffusion conditioning GEMM via cuBLASLt with exact K=Cc (no bias-column padding) + fused BIAS epilogue (OPUS c17d331).
// Supports FP16 NN (100% exact FP16 for wNorm and --no-fp8 wRaw) and FP8 e4m3 TN with device scales (for 8-bit wRaw).
inline void preGLtGemm(const void* A, const void* B, half* C, const half* bias,
                       int M, int N, int K, bool fp8, const float* dScaleA = nullptr, const float* dScaleB = nullptr,
                       bool planOnly = false, bool forceF32 = false) {      // (planOnly: the shape's algorithm and the workspace, no product)
  static LF_TLS cublasLtHandle_t lt = nullptr;
  if (!lt) CB(cublasLtCreate(&lt));
  const bool useF16Acc = !fp8 && !forceF32 && preGF16Active();
  const size_t wsSize = 4ull << 20;
  void* ws = scratch<uint8_t>("pre.ltws", wsSize);
  cublasLtMatmulDesc_t op;
  CB(cublasLtMatmulDescCreate(&op, useF16Acc ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F, useF16Acc ? CUDA_R_16F : CUDA_R_32F));
  const cublasOperation_t ta = fp8 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (fp8) {
    const int8_t fast = 1;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScaleA, sizeof(dScaleA)));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScaleB, sizeof(dScaleB)));
  }
  const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
  const void* bp = bias;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)));
  const cudaDataType_t dt = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16F;
  cublasLtMatrixLayout_t la, lb, lc;
  CB(cublasLtMatrixLayoutCreate(&la, dt, fp8 ? K : M, fp8 ? M : K, fp8 ? K : M));
  CB(cublasLtMatrixLayoutCreate(&lb, dt, K, N, K));
  CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, M, N, M));
  struct AlgoKey { int M, N, K; bool fp8, f16; bool operator<(const AlgoKey& o) const { return std::tie(M, N, K, fp8, f16) < std::tie(o.M, o.N, o.K, o.fp8, o.f16); } };
  // state: 0 = unprobed, 1 = algo cached, -1 = unsupported (fallback to F32)
  static LF_TLS std::map<AlgoKey, std::pair<cublasLtMatmulAlgo_t, int>> algoCache;
  auto& entry = algoCache[{ M, N, K, fp8, useF16Acc }];
  if (entry.second == 0) {
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
    cublasLtMatmulHeuristicResult_t res[16]; int got = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 16, res, &got);
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (useF16Acc && hst == CUBLAS_STATUS_NOT_SUPPORTED) { got = 0; }
    else CB(hst);
    int pick = -1, pickAlt = -1, pickAlt2 = -1;
    // Prefer Hopper's large WGMMA tiles (421 for 73k FP16, 419 for 36k FP16, 423 for FP8) when offered by heuristic,
    // falling back to tile 20 for chunked 16-bit N=14400 (where 421/419 are absent and default 209 loses ~1.3 ms; byte-exact).
    const int wantTile = fp8 ? 423 : (useF16Acc ? 0 : (M >= 65536 ? 421 : 419));
    const int altTile = (!fp8 && !useF16Acc && M >= 36864 && N >= 12000) ? 20 : 0;
    const bool winTiles = !fp8 && !useF16Acc && M >= 36864 && N < 12000;
    for (int i = 0; i < got; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsSize) continue;
      if (pick < 0) pick = i;
      int tile = 0; size_t sz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) == CUBLAS_STATUS_SUCCESS) {
        if (wantTile && tile == wantTile) { pick = i; pickAlt = pickAlt2 = -1; break; }
        if (altTile && pickAlt < 0 && tile == altTile) pickAlt = i;
        if (winTiles && pickAlt < 0 && tile == 20) pickAlt = i;
        if (winTiles && pickAlt2 < 0 && tile == 29) pickAlt2 = i;
      }
    }
    if (pickAlt >= 0) pick = pickAlt;
    else if (pickAlt2 >= 0) pick = pickAlt2;
    if (pick >= 0) { entry.first = res[pick].algo; entry.second = 1; }
    else if (useF16Acc) { entry.second = -1; }
  }
  if (useF16Acc && entry.second < 0) {
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(op);
    preGLtGemm(A, B, C, bias, M, N, K, fp8, dScaleA, dScaleB, planOnly, true);
    return;
  }
  const float one = 1.f, zero = 0.f;
  const __half hOne = __float2half(1.f), hZero = __float2half(0.f);
  const void* pA = useF16Acc ? (const void*)&hOne : (const void*)&one;
  const void* pB = useF16Acc ? (const void*)&hZero : (const void*)&zero;
  if (!planOnly) {
    const cublasStatus_t mst = cublasLtMatmul(lt, op, pA, A, la, B, lb, pB, C, lc, C, lc, entry.second > 0 ? &entry.first : nullptr, ws, wsSize, STREAM);
    if (useF16Acc && mst == CUBLAS_STATUS_NOT_SUPPORTED && !capturingNow()) {
      entry.second = -1;
      cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
      cublasLtMatmulDescDestroy(op);
      preGLtGemm(A, B, C, bias, M, N, K, fp8, dScaleA, dScaleB, planOnly, true);
      return;
    }
    CB(mst);
  }
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
  cublasLtMatmulDescDestroy(op);
}
// the window's inputs: `levels` levels' rows of the compact tables from level s on (s read from the sampler's loop state when
// that is given - a loop body's first kernel, launched without early start, so the step index is the one the body before left)
__global__ void preGWinCopyK(const int* __restrict__ dStepIdx, int sHost, size_t wordsH, size_t words8, int levels, int S,
                             const uint64_t* __restrict__ cn, uint64_t* __restrict__ cnWin,
                             const uint64_t* __restrict__ condT, uint64_t* __restrict__ condTWin,
                             const uint64_t* __restrict__ cond8, uint64_t* __restrict__ cond8Win) {
  const int s = dStepIdx ? dStepIdx[0] : sHost;
  const size_t w = (size_t)blockIdx.x * blockDim.x + threadIdx.x;      // (an 8-byte word of the window)
  if (w < wordsH * levels) {
    size_t level = (size_t)s + w / wordsH; if (level > (size_t)S - 1) level = (size_t)S - 1;     // (past the schedule: its last level, unread)
    const size_t src = level * wordsH + w % wordsH;
    cnWin[w] = cn[src];
    if (condT) condTWin[w] = condT[src];
  }
  if (cond8 && w < words8 * levels) {
    size_t level = (size_t)s + w / words8; if (level > (size_t)S - 1) level = (size_t)S - 1;
    cond8Win[w] = cond8[level * words8 + w % words8];
  }
}
inline void preGFill(DiffusionFold& f, const int* dStepIdx, int s, int levels, bool planOnly = false) {
  if (levels > f.preWin) { fprintf(stderr, "conditioning window of %d levels asked for %d\n", f.preWin, levels); lfExit(1); }
  const size_t perLevel = (size_t)f.n * f.preCc, wordsH = perLevel >> 2, words8 = perLevel >> 3;
  if (!planOnly)
  preGWinCopyK<<<blocks(wordsH * levels), 256, 0, STREAM>>>(dStepIdx, s, wordsH, words8, levels, f.preS,
      reinterpret_cast<const uint64_t*>(f.preCn), reinterpret_cast<uint64_t*>(f.preCnWin),
      reinterpret_cast<const uint64_t*>(f.preCondT), reinterpret_cast<uint64_t*>(f.preCondTWin),
      reinterpret_cast<const uint64_t*>(f.preCond8), reinterpret_cast<uint64_t*>(f.preCond8Win));
  // (a product stays under 2^30 elements, as the whole table's chunks do: whole levels a call)
  const size_t rows = (size_t)levels * f.n, n = (size_t)f.n, Cc = (size_t)f.preCc;
  const size_t perN = std::max(n, ((size_t)1 << 30) / (size_t)f.preLdn / n * n), perR = std::max(n, ((size_t)1 << 30) / (size_t)f.preLdr / n * n);
  for (size_t r0 = 0; r0 < rows; r0 += perN)
    preGLtGemm(f.preWn, f.preCnWin + r0 * Cc, DT_PRE_GN + r0 * f.preLdn, f.preBn, f.preLdn, (int)std::min(perN, rows - r0), f.preCc, false,
               nullptr, nullptr, planOnly, !f.preNorm16Safe);
  for (size_t r0 = 0; r0 < rows; r0 += perR) {
    const int r = (int)std::min(perR, rows - r0);
    if (f.preCond8) preGLtGemm(f.preW8, f.preCond8Win + r0 * Cc, DT_PRE_GR + r0 * f.preLdr, f.preBr, f.preLdr, r, f.preCc, true,
                               f.preDInvSc, f.preDInvScX, planOnly);
    else preGLtGemm(f.preWr, f.preCondTWin + r0 * Cc, DT_PRE_GR + r0 * f.preLdr, f.preBr, f.preLdr, r, f.preCc, false,
                    nullptr, nullptr, planOnly, !f.preRaw16Safe);
  }
}
inline std::pair<bool, bool> preDialectAllow() {
  static LF_TLS int af3Own = -1, af3OrOb0 = -1;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] { af3Own = -1; af3OrOb0 = -1; }), true);
  (void)hook;
  if (af3Own < 0) {
    static const char* const allow[] = {
      "trunk.dialect.translateConformers", "trunk.dialect.perAtomHeadsByRank", "trunk.dialect.centreRefConformers",
      "trunk.dialect.templateGapWhereNoAtoms", "trunk.dialect.ccdUnknownResidue", "trunk.dialect.declaredBondLeavingAtoms",
      "trunk.dialect.keepLigandLeavingAtoms", "trunk.dialect.dnaGapMsa", "trunk.dialect.modifiedLeavingAtEnds",
      "trunk.dialect.mainMsaCap", "trunk.dialect.symmetriseBonds", "trunk.dialect.maskPaddedKeys",
      "trunk.dialect.keysUidFromQueriesLayout", "trunk.dialect.padSingleCondUnknownDna", "trunk.dialect.dropTerminalAtoms"
    };
    af3Own = 1; af3OrOb0 = 1;
    for (auto& kv : M.index) {
      if (kv.first.rfind("trunk.dialect.", 0) == 0 && kv.second.value != 0) {
        if (kv.first != "trunk.dialect.translateConformers") af3Own = 0;
        bool ok = false;
        for (const char* a : allow) if (kv.first == a) { ok = true; break; }
        if (!ok) af3OrOb0 = 0;
      }
    }
  }
  return { af3Own == 1, af3OrOb0 == 1 };
}
inline void precomputeNow(DiffusionFold& f, const std::vector<float>& levels) {
  const std::string P = "diffusion.conditioning";
  int S = (int)levels.size(), n = f.n;
  int Cs = (int)M.meta(P + ".seqChannels"), Cse = (int)M.meta("diffusion.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
  if (Cs != Cse) { fprintf(stderr, "conditioning width %d against %d\n", Cs, Cse); lfExit(1); }
  if (!DCACHE.ready) diffusionConditioning(f.trunkSingle, f.trunkPair, f.targetFeat, SIGMA_DATA, n);   // the base
  // every step's at once is steps x tokens rows - 1.8 GB at 100 steps and 2900 tokens - so where that does
  // not fit with room to spare each step makes its own (denoiseCore's !usePre path; a few small kernels)
  f.preSingle = f.preSnProj = nullptr;
  if (!lever("diff.precompute", (size_t)S * n * (2 * Cs + perToken) * 4, { "pre.single", "pre.snProj", "pre.sn" })) {
    releaseScratch({ "pre." }); f.usePre = false; return;
  }
  size_t nc = lenW(P + ".fourierWeight");
  float* lv = scratch<float>("pre.lv", S);
  CK(cudaMemcpyAsync(lv, levels.data(), S * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* e = scratch<float>("pre.e", (size_t)S * nc);
  float* en = scratch<float>("pre.en", (size_t)S * nc);
  float* proj = scratch<float>("pre.proj", (size_t)S * Cs);
  fourierBatchK<<<blocks((size_t)S * nc), 256, 0, STREAM>>>(lv, W(P + ".fourierWeight"), W(P + ".fourierBias"), e, (int)nc, S);
  layerNormSlow(e, en, S, (int)nc, W(P + ".noiseEmbeddingInitialNormScale"), Wopt(P + ".noiseEmbeddingInitialNormOffset"));
  linear<float, float>(en, proj, S, (int)nc, Cs, P + ".noiseEmbeddingInitialProjection");
  size_t rows = (size_t)S * n;
  f.preSingle = scratch<float>("pre.single", rows * Cs);
  f.preSnProj = scratch<float>("pre.snProj", rows * perToken);
  baseplusK<<<blocks(rows * Cs), 256, 0, STREAM>>>(DCACHE.singleBase, proj, f.preSingle, S, n, Cs);
  const auto [af3OwnPre, af3OrOb0Pre] = preDialectAllow();
  (void)af3OwnPre;
  static const int preCondF16Env = -1;
  const bool preCondF16 = preCondF16Env >= 0 ? (preCondF16Env != 0) : af3OrOb0Pre;
  if (DIFF_HALF && preCondF16) {
    auto plainTransitionHalf = [&](float* x, size_t rTot, int C, int factor, const std::string& tp) {
      int I = C * factor;
      size_t per = std::max<size_t>(1, std::min(rTot, CHUNK / (2 * I)));
      half* xn = scratch<half>("pt.xn16", per * C);
      half* wide = scratch<half>("pt.wide16", per * 2 * I);
      half* gated = scratch<half>("pt.gated16", per * I);
      for (size_t r0 = 0; r0 < rTot; r0 += per) {
        size_t r = std::min(per, rTot - r0);
        layerNormSlowHalfK<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
            x + r0 * C, xn, r, C, W(tp + ".ffwLayerNormScale"), Wopt(tp + ".ffwLayerNormOffset"));
        linear<half, half>(xn, wide, r, C, 2 * I, tp + ".ffwTransition1");
        swiglu<half>(wide, gated, r, I);
        linear<half, float>(gated, x + r0 * C, r, I, C, tp + ".ffwTransition2", false, 1.f);
      }
    };
    for (int k = 0; k < 2; ++k) plainTransitionHalf(f.preSingle, rows, Cs, 2, P + ".singleTransitions." + std::to_string(k));
    singleFinalNorm(f.preSingle, rows);
    half* sn16 = scratch<half>("pre.sn16", rows * Cs);
    if (hasW("diffusion.singleCondEmbeddingNormScale"))
      layerNormSlowHalfK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(
          f.preSingle, sn16, rows, Cs, W("diffusion.singleCondEmbeddingNormScale"), Wopt("diffusion.singleCondEmbeddingNormOffset"));
    else
      toHalfK<<<blocks(rows * Cs), 256, 0, STREAM>>>(f.preSingle, sn16, rows * Cs);
    linear<half, float>(sn16, f.preSnProj, rows, Cs, perToken, "diffusion.singleCondEmbeddingProjection");
  } else {
    for (int k = 0; k < 2; ++k) plainTransition(f.preSingle, rows, Cs, 2, P + ".singleTransitions." + std::to_string(k));
    singleFinalNorm(f.preSingle, rows);
    float* sn = scratch<float>("pre.sn", rows * Cs);
    singleCondEmbeddingNorm(f.preSingle, sn, rows, Cs);
    linear<float, float>(sn, f.preSnProj, rows, Cs, perToken, "diffusion.singleCondEmbeddingProjection");
  }
  if (mg::WORLD == 1 && sh::DLO < 0)
    releaseScratchStream({ "pre.lv", "pre.e", "pre.en", "pre.proj", "pre.sn", "pre.sn16", "pt.xn16", "pt.wide16", "pt.gated16" });
  else
    releaseScratch({ "pre.lv", "pre.e", "pre.en", "pre.proj", "pre.sn", "pre.sn16", "pt.xn16", "pt.wide16", "pt.gated16" });
  scratch<float>("dc.single", (size_t)n * Cs); scratch<float>("dn.snProj", (size_t)n * perToken);   // a step's slices land here
  f.preLevels = levels; f.usePre = true;
  // ...and every level's token-transformer conditioning products (LF_DT_OFF): one batch of the schedule's rows, in chunks of
  // levels so each GEMM stays a few thousand rows wide
  if (diffBlk16Active() && !capturingNow()) (void)fl90::pvOvfDev();     // (its first call allocates: not inside a graph's capture)
  f.preG = false; f.preWin = 0; DT_PRE_GN = DT_PRE_GR = nullptr;
  static const bool preGOn = true;
  static const bool preGLtOn = true;
  TransformerCache& tc = TCACHE;
  const std::string Tn = "diffusion.transformer";
  if (preGOn && DIFF_HALF && tc.ready && !splitTokens() && sh::DLO < 0 && !ADA_RAW) {
    const int C = (int)M.meta(Tn + ".channels"), Cc = (int)M.meta(Tn + ".condChannels");
    const int ldn = tc.nblocks * 4 * C, ldr = tc.nblocks * 2 * C, Ca = (Cc + 1 + 7) / 8 * 8;
    const size_t bytes = rows * (size_t)(ldn + ldr) * 2 + rows * (size_t)Ca * 4;
    // The products of every level at once are rows x 221 KB - 8.2 / 24.7 / 57.7 GiB at 200 / 600 / 1,400 tokens and 200
    // levels. Where that does not fit they are made a few levels at a time instead (a window: preGFill) - a body of the
    // sampler's loop, or one step of a host-driven sampler - by the same GEMMs on the same rows (the fold's bytes
    // are the whole table's on an A100; an H100's cuBLAS can pick another kernel for the shorter rows, and the last bits then move), in 0.17 / 0.49 / 1.15 GiB at four steps a body. The whole table stays the choice where an eighth
    // of the card holds it (its few wide GEMMs cost less than the window's two hundred narrow ones); a larger one filled the card
    // for that little (41 GB in use at 800 tokens on a 46 GB L40S - MAIZE; the byte count KITE's).
    const bool ltForm = preGLtOn && (Cc & 31) == 0 && (ldn & 15) == 0 && (ldr & 15) == 0;
    const bool winForm = ltForm && Cc == Cs;
    const int winLevels = std::min(S, std::max(1, f.preWinWant));
#ifndef LF_PREG_CAP
#define LF_PREG_CAP 8
#endif
    int win = winForm && winLevels < S && LF_PREG_CAP && bytes > cardBytes() / LF_PREG_CAP ? winLevels : 0;
    // (the window's bytes, as the table's, on the padded width: the staging rows and the compact per-level inputs)
    auto winBytes = [&](int w) { return (size_t)w * n * (size_t)(ldn + ldr + 2 * Ca) * 2 + rows * (size_t)Ca * 4; };
    bool take = false;
    if (Cc == Cs) {
      if (!win) take = lever("diff.preG", bytes, { "pre.gN", "pre.gR", "pre.cn", "pre.condT" });
      if (!win && !take && winForm) win = winLevels;
      if (win) take = lever("diff.preGWin", winBytes(win), { "pre.gN", "pre.gR", "pre.cn", "pre.condT" });
    }
    const size_t gRows = win ? (size_t)win * n : rows;
    if (take) {
      DT_PRE_GN = scratch<half>("pre.gN", gRows * ldn);
      DT_PRE_GR = scratch<half>("pre.gR", gRows * ldr);
      if (ltForm) {
        // Exact same precision contract as diffusionTransformer:
        // wNorm stays 100% FP16 (ligand bond geometry), wRaw uses e4m3 FP8 on Hopper AF3/OB0 in 8-bit mode.
        static const int raw8Env = -1;
        const bool useRaw8 = raw8Env >= 0 ? (raw8Env != 0 && fp8Denoiser()) : (fp8Denoiser() && af3OrOb0Pre);
        const half* wn = Wh(tc.wNorm);
        const half* bn = wn + (size_t)Cc * ldn;
        const half* wr = Wh(tc.wRaw);
        const half* br = wr + (size_t)Cc * ldr;
        half* cn = scratch<half>("pre.cn", rows * Cc);
        const size_t maxSafeN = std::max<size_t>(n, (size_t)((1ull << 30) / std::max(ldn, 1)) / n * n);
        const size_t maxSafeR = std::max<size_t>(n, (size_t)((1ull << 30) / std::max(ldr, 1)) / n * n);
        static const int preGChunkEnv = 16384;
        const size_t wantN = preGChunkEnv <= 0 ? maxSafeN : std::min(maxSafeN, (size_t)std::max(1, preGChunkEnv / n) * n);
        const size_t perN = std::max<size_t>(n, wantN);
        const size_t perR = std::max<size_t>(n, maxSafeR);
        const bool wantF16Pre = preGF16Active();
        PreGWBound wnB{}, wrB{};
        if (wantF16Pre) {
          wnB = preGWeightBound(wn, bn, ldn, Cc);
          if (!useRaw8) wrB = preGWeightBound(wr, br, ldr, Cc);
        }
        bool norm16Safe = false, raw16Safe = false;
        if (useRaw8) {
          struct PackedW8 { uint8_t* w = nullptr; float* dInvSc = nullptr; };
          static LF_TLS std::map<const half*, PackedW8> packedRaw8;
          static LF_TLS const bool raw8Hook = (FORGET_HOOKS.push_back([] {
            for (auto& kv : packedRaw8) if (kv.second.dInvSc) CK(cudaFreeAsync(kv.second.dInvSc, STREAM));
            packedRaw8.clear();
          }), true);
          (void)raw8Hook;
          auto& pw = packedRaw8[wr];
          if (!pw.w) {
            const size_t ne = (size_t)Cc * ldr;
            const float mx = tri90::absMaxH(wr, ne);
            const float sc = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            const float invSc = 1.f / sc;
            pw.w = tri90_wpool8(ne);
            CK(keptMalloc(&pw.dInvSc, sizeof(float)));
            CK(cudaMemcpyAsync(pw.dInvSc, &invSc, sizeof(float), cudaMemcpyHostToDevice, STREAM));
            condW8TransK<<<blocks(ne), 256, 0, STREAM>>>(wr, pw.w, sc, Cc, ldr);
          }
          uint32_t* dMaxBits = scratch<uint32_t>("pre.rawMax", 8);
          float* dInvScX = reinterpret_cast<float*>(dMaxBits + 4);     // (cuBLASLt 13.0 refuses a scale pointer off 16 bytes beside a bias)
          uint32_t* dNormBits = dMaxBits + 2;
          uint8_t* cond8 = scratch<uint8_t>("pre.cond8", rows * Cc);
          CK(cudaMemsetAsync(dMaxBits, 0, 4 * sizeof(uint32_t), STREAM));
          preCondLnMaxK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(f.preSingle, cn, dMaxBits, rows, Cc, nullptr, wantF16Pre ? dNormBits : nullptr, nullptr);
          const size_t elems4 = (rows * Cc) >> 2;
          preCondQuant8K<<<blocks(elems4), 256, 0, STREAM>>>(f.preSingle, cond8, dMaxBits, dInvScX, elems4);
          e8Sat("denoiser: preG cond8", cond8, rows * Cc);
          if (wantF16Pre && !wnB.bad) {
            uint32_t hNB = 0;
            CK(cudaMemcpyAsync(&hNB, dNormBits, sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
            CK(cudaStreamSynchronize(STREAM));
            const bool nBad = (hNB & 0x7f800000u) == 0x7f800000u;
            float nMx = 0.f; memcpy(&nMx, &hNB, sizeof(float));
            norm16Safe = !nBad && ((double)nMx * (double)wnB.l1 + (double)wnB.bMax < 32768.0);
          }
          if (win) {
            f.preCond8 = cond8; f.preCond8Win = scratch<uint8_t>("pre.cond8Win", gRows * Cc);
            f.preW8 = pw.w; f.preDInvSc = pw.dInvSc; f.preDInvScX = dInvScX; f.preCondT = nullptr; f.preCondTWin = nullptr;
          }
          for (size_t r0 = 0; !win && r0 < rows; r0 += perN) {
            const size_t r = std::min(perN, rows - r0);
            preGLtGemm(wn, cn + r0 * Cc, DT_PRE_GN + r0 * ldn, bn, ldn, (int)r, Cc, false, nullptr, nullptr, false, !norm16Safe);
          }
          for (size_t r0 = 0; !win && r0 < rows; r0 += perR) {
            const size_t r = std::min(perR, rows - r0);
            preGLtGemm(pw.w, cond8 + r0 * Cc, DT_PRE_GR + r0 * ldr, br, ldr, (int)r, Cc, true, pw.dInvSc, dInvScX);
          }
        } else {
          half* condT = scratch<half>("pre.condT", rows * Cc);
          if (wantF16Pre) {
            uint32_t* dBounds = scratch<uint32_t>("pre.rawMax", 8);
            CK(cudaMemsetAsync(dBounds, 0, 4 * sizeof(uint32_t), STREAM));
            preCondLnMaxK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(f.preSingle, cn, nullptr, rows, Cc, condT, dBounds + 2, dBounds + 3);
            uint32_t hB[2] = { 0, 0 };
            CK(cudaMemcpyAsync(hB, dBounds + 2, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
            CK(cudaStreamSynchronize(STREAM));
            const bool nBad = (hB[0] & 0x7f800000u) == 0x7f800000u, rBad = (hB[1] & 0x7f800000u) == 0x7f800000u;
            float nMx = 0.f, rMx = 0.f; memcpy(&nMx, &hB[0], sizeof(float)); memcpy(&rMx, &hB[1], sizeof(float));
            norm16Safe = !nBad && !wnB.bad && ((double)nMx * (double)wnB.l1 + (double)wnB.bMax < 32768.0);
            raw16Safe  = !rBad && !wrB.bad && ((double)rMx * (double)wrB.l1 + (double)wrB.bMax < 32768.0);
          } else {
            layerNormPlainOnesK<half><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(f.preSingle, cn, condT, rows, Cc, Cc);
          }
          if (win) {
            f.preCondT = condT; f.preCondTWin = scratch<half>("pre.condTWin", gRows * Cc);
            f.preCond8 = nullptr; f.preCond8Win = nullptr; f.preW8 = nullptr; f.preDInvSc = f.preDInvScX = nullptr;
          }
          for (size_t r0 = 0; !win && r0 < rows; r0 += perN) {
            const size_t r = std::min(perN, rows - r0);
            preGLtGemm(wn, cn + r0 * Cc, DT_PRE_GN + r0 * ldn, bn, ldn, (int)r, Cc, false, nullptr, nullptr, false, !norm16Safe);
          }
          for (size_t r0 = 0; !win && r0 < rows; r0 += perR) {
            const size_t r = std::min(perR, rows - r0);
            preGLtGemm(wr, condT + r0 * Cc, DT_PRE_GR + r0 * ldr, br, ldr, (int)r, Cc, false, nullptr, nullptr, false, !raw16Safe);
          }
        }
        f.preNorm16Safe = norm16Safe; f.preRaw16Safe = raw16Safe;
        if (win) {
          f.preWin = win; f.preCc = Cc; f.preS = S; f.preLdn = ldn; f.preLdr = ldr;
          f.preWn = wn; f.preBn = bn; f.preWr = wr; f.preBr = br;
          f.preCn = cn; f.preCnWin = scratch<half>("pre.cnWin", gRows * Cc);
          // (a loop body's GEMMs are captured: their plans and the workspace are made here, outside a capture, and a row
          // count's first products of the process run eagerly once)
          static LF_TLS std::set<std::tuple<int, int, int, int, bool, bool, bool>> ranEager;      // (rows, the two widths, K, e4m3, f16N, f16R)
          const bool f16n = f.preNorm16Safe && preGF16Active();
          const bool f16r = !f.preCond8 && f.preRaw16Safe && preGF16Active();
          for (int lv : { 1, std::max(1, std::min(f.preWinWant, win)), win })
            preGFill(f, nullptr, 1, lv, !ranEager.insert({ lv * n, ldn, ldr, Cc, f.preCond8 != nullptr, f16n, f16r }).second);
        } else {
          releaseScratchStream({ "pre.cn", "pre.condT", "pre.rawMax", "pre.cond8", "pre.ltws" });
        }
      } else {
        half* cn = scratch<half>("pre.cn", rows * Ca);
        half* condT = scratch<half>("pre.condT", rows * Ca);
        layerNormPlainOnesK<half><<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(f.preSingle, cn, condT, rows, Cc, Ca);
        static const int preGChunkEnv = 16384;
        const size_t maxSafe = std::max<size_t>(n, (size_t)((1ull << 30) / std::max(ldn, 1)) / n * n);
        const size_t wantPer = preGChunkEnv <= 0 ? maxSafe : std::min(maxSafe, (size_t)std::max(1, preGChunkEnv / n) * n);
        const size_t per = std::max<size_t>(n, wantPer);
        for (size_t r0 = 0; r0 < rows; r0 += per) {
          const size_t r = std::min(per, rows - r0);
          linear<half, half>(cn + r0 * Ca, DT_PRE_GN + r0 * ldn, r, Ca, ldn, tc.wNorm);
          linear<half, half>(condT + r0 * Ca, DT_PRE_GR + r0 * ldr, r, Ca, ldr, tc.wRaw);
        }
        releaseScratchStream({ "pre.cn", "pre.condT" });
      }
      f.preG = true; f.preLdn = ldn; f.preLdr = ldr;
    }
  }
  // 🔴 NOT the transformer's two conditioning GEMMs over every step too: held for the schedule they
  // were rows x 24 blocks x 6C halves - 3.0 GB at 68 tokens x 200 steps, 2.3 at 525 x 25 - for 2% of
  // the diffusion at 68 x 200 (308.8 against 315.6 ms), 1% at 68 x 25, and a LOSS at 262 and 525
  // (71.5 against 69.9 ms, 101.3 against 98.1), interleaved on an A100.
}
// D(x; sigma): positions [NS][tokens*dense][3] in, the denoised positions out.
// several GPUs, the diffusion's tokens split: the atom subsets holding this rank's tokens' atoms ([s0, s1)), and the
// reach of one atom block's key window in subsets (a subset's keys are query rows of its neighbours) - so a rank runs
// its encoder and decoder blocks on its own subsets and a halo of `reach` a block, with nothing exchanged inside them
struct AtomRange { int s0, s1, reach; };
inline AtomRange atomRangeFor(int tlo, int thi) {
  AtomShape sh = atomShape();
  const int* t2q = M.i("batch.tokenAtomsToQueries.indices"); const float* t2qm = M.f("batch.tokenAtomsToQueries.mask");
  const size_t q1 = (size_t)sh.subsets * sh.queries;
  long qmin = -1, qmax = -1;
  for (size_t q = 0; q < q1; ++q)
    if (t2qm[q] != 0 && t2q[q] >= tlo * sh.dense && t2q[q] < thi * sh.dense) { if (qmin < 0) qmin = (long)q; qmax = (long)q; }
  static LF_TLS int reach = -1;
  if (reach < 0) {
    const int* q2k = M.i("batch.queriesToKeys.indices"); const float* q2km = M.f("batch.queriesToKeys.mask");
    reach = 0;
    for (int s = 0; s < sh.subsets; ++s)
      for (int k = 0; k < sh.keys; ++k) {
        const size_t i = (size_t)s * sh.keys + k;
        if (q2km[i] != 0) reach = std::max(reach, std::abs(q2k[i] / sh.queries - s));
      }
  }
  if (qmin < 0) return { 0, 1, reach };       // (no atoms here: one subset, computed and unread)
  return { (int)(qmin / sh.queries), (int)(qmax / sh.queries) + 1, reach };
}
// every other rank's tokens' rows of a per-atom tensor ([tokens * dense][3] f32), read straight from it
__global__ void gatherAtomRowsK(PeerAct pa, float* __restrict__ x, int n, int dense) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * dense * 3) return;
  const int token = (int)((t / ((size_t)dense * 3) + pa.lo[pa.rank]) % n);       // (from this rank's own tokens)
  int r = 0;
  while (r + 1 < pa.world && token >= pa.lo[r + 1]) ++r;
  if (r == pa.rank) return;
  const size_t at = (size_t)token * dense * 3 + t % ((size_t)dense * 3);
  x[at] = pa.p[r][at];
}
inline float* denoiseCore(DiffusionFold& f, const float* positionsNoisy, float noiseLevel) {
  int n = f.n, dense = (int)M.meta("batch.dense");
  size_t atoms = (size_t)n * dense, total = atoms * NS;
  stage(nullptr);
  Conditioning cond;
  if (f.usePre) cond = { scratch<float>("dc.single", (size_t)n * (int)M.meta("diffusion.conditioning.seqChannels")), DCACHE.pair };
  else cond = diffusionConditioning(f.trunkSingle, f.trunkPair, f.targetFeat, noiseLevel, n);
  stage("d.conditioning");
  dtap("conditioning.single", cond.single, (size_t)n * (int)M.meta("diffusion.conditioning.seqChannels"));
  dtap("conditioning.pair", cond.pair, (size_t)n * n * (int)M.meta("diffusion.conditioning.pairChannels"));
  const float* atomMask = Fdev("batch.predDenseAtomMask");
  float* scaled = DN_SCALED_GIVEN;
  if (!scaled) {
    scaled = scratch<float>("dn.scaled", total * 3);
    scalePositionsK<<<blocks(total), 256, 0, STREAM>>>(positionsNoisy, atomMask, scaled, total, atoms, noiseParams);
  }
  // (the tokens split: the atom blocks on this rank's subsets and their halo - the encoder's wide enough that the
  // decoder's halo is right after it, the decoder's that this rank's own subsets are)
  const bool tok = splitTokens();
  AtomRange ar{};
  if (tok) {
    int tlo, thi; sh::rowsOf(n, mg::RANK, tlo, thi); thi = std::min(thi, n);
    ar = atomRangeFor(tlo, thi);
    const int halo = ar.reach * (int)(f.enc.blocks.size() + f.dec.blocks.size()), subsets = atomShape().subsets;
    ATOM_S0 = std::max(0, ar.s0 - halo); ATOM_S1 = std::min(subsets, ar.s1 + halo);
  }
  int Cs = (int)M.meta("diffusion.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
  float* snProj = scratch<float>("dn.snProj", (size_t)n * perToken);
  if (!f.usePre) {
    float* sn = scratch<float>("dn.sn", (size_t)n * Cs);
    singleCondEmbeddingNorm(cond.single, sn, n, Cs);
    linear<float, float>(sn, snProj, n, Cs, perToken, "diffusion.singleCondEmbeddingProjection");
  }
  const bool needTap = M.has("oracle.stages.stages.encoder.tokenAct") || M.has("oracle.stages.stages.transformer.out");
  // The step on TWO STREAMS (common.cuh's Side) where its work is independent - the same kernels on the same numbers, so the
  // fold is byte-identical (checked on the family's eleven models):
  // 1: the token transformer's conditioning projections beside the atom encoder, which reads neither of them;
  // 2: in a block whose transition reads the block's INPUT (noResidual: Chai-1, RoseTTAFold 3), the transition beside the
  //    attention - the two halves of the block were a chain of eight launches, each bound by its latency, not by the card.
  // On an RTX PRO 6000 (188 SMs, most of them idle under any one of these kernels), the diffusion: Chai-1 158.7 -> 128.0 ms
  // at 128 tokens, 203.3 -> 172.4 at 256, 239.0 -> 198.2 at 384, 306.3 -> 250.8 at 512, 542.1 -> 446.8 at 1,024;
  // RoseTTAFold 3 232.3 -> 199.8, 296.1 -> 236.6, 342.4 -> 284.0, 439.1 -> 348.1, 766.3 -> 607.5; Boltz-2 1.5-2% and
  // Protenix-2 ~1% (the first form alone); AlphaFold 3 level (its conditioning is e4m3 and short there).
  // (a test build's LF_AF3_FORK=0/1/2 chooses the forms: build.sh --define=LF_AF3_FORK=0 is the one-stream control)
// Measured (2026-12-21, diffusion ms, 3 rounds, every fold byte-identical): form 2 Chai-1 -7 to -12% on an A100, -9 to
// -11% on a B200, -6 to -10% on an L40S, level on an H100 (its own fused kernels); RoseTTAFold 3 -9 to -14%, -3 to -10%,
// -5 to -14%, -4 to -8%. Form 1 (the conditioning) gained nothing on any card and cost Boltz-2, Protenix-2 and
// OpenBind-0 up to 1.2% on a B200 and 0.6% on an L40S: off by default.
#ifndef LF_AF3_FORK
#define LF_AF3_FORK 2
#endif
  // (...and form 1 on a Hopper card, beside its fused kernels: a GH200's diffusion for Chai-1 152.9 -> 129.7 ms at 256 tokens
  // and 200.7 -> 177.9 at 512 with both; Boltz-2 and Protenix-2 -0.5%; AlphaFold 3 level; folds byte-identical)
  const int forkOn = LF_AF3_FORK == 2 && hopperKernels() ? 3 : LF_AF3_FORK;
  // (only in the captured step: the eager first one times its GEMM kernels, alone on the card)
  const bool sideOk = sideForCapture(forkOn != 0 && DIFF_HALF && !tok && !needTap && sh::DLO < 0);
  const bool fork = (forkOn & 1) && sideOk;
  DT_FORK = (forkOn & 2) && sideOk;
  if (fork) {
    CK(cudaEventRecord(sideStream().ev[0], STREAM));
    Side side(sideStream().ev[0], sideStream().ev[1]);
    DT_PHASE = 1;
    diffusionTransformer<half>(nullptr, cond.single, f.seqMask, n);
    DT_PHASE = 0;
    side.join(false);
  }
  encoderStep("diffusion.encoder", f.enc, scaled, needTap ? nullptr : snProj); stage("d.encoder");
  if (fork) { CK(cudaStreamWaitEvent(STREAM, sideStream().ev[1], 0)); DT_PHASE = 2; }
  ATOM_S0 = ATOM_S1 = 0;
  size_t rows = (size_t)n * NS, np = (size_t)n * perToken, rp = rows * perToken;
  float* act = needTap ? scratch<float>("dn.act", rp) : f.enc.tokenAct;
  if (needTap) {
    dtap("encoder.tokenAct", f.enc.tokenAct, rp);
    copyAddBroadcastK<<<blocks((np & 3) == 0 ? (rp >> 2) : rp), 256, 0, STREAM>>>(f.enc.tokenAct, snProj, act, np, rp);
  }
  dtap("transformer.act", act, rp);
  const bool dec16 = DIFF_HALF && !needTap && !tok && perToken == 768 && dec16On();
  const DtParts parts = tokenTransformer(act, cond.single, f.seqMask, n, dec16, sideOk, GRAPHS && !STAGES && forkOn != 0 && !(forkOn & 1) && !tok && !needTap && sh::DLO < 0,
                                          f.preAsked);
  DT_PHASE = 0; DT_FORK = false;
  stage("d.transformer");
  dtap("transformer.out", act, rows * perToken);
  float* actn = needTap ? scratch<float>("dn.actn", rows * perToken) : act;
  half* actH = nullptr;
  if (dec16) {
    actH = scratch<half>("dn.actH", rows * perToken);
    decoderNorm(parts, act, actH, n, rows);
  } else
    layerNormSlow(act, actn, rows, perToken, W("diffusion.outputNormScale"), Wopt("diffusion.outputNormOffset"));
  if (tok) {
    const int halo = ar.reach * (int)f.dec.blocks.size(), subsets = atomShape().subsets;
    ATOM_S0 = std::max(0, ar.s0 - halo); ATOM_S1 = std::min(subsets, ar.s1 + halo);
  }
  float* upd = atomDecoder(actn, f.enc, f.dec, actH);
  ATOM_S0 = ATOM_S1 = 0;
  if (tok) {                     // every rank's tokens' atoms' updates
    mg::Shared& uS = mg::shared("sh.dn.upd", atoms * 3 * 4);
    int tlo, thi; sh::rowsOf(n, mg::RANK, tlo, thi); thi = std::min(thi, n);
    if (thi > tlo) pushRowsF32K<<<blocks((size_t)(thi - tlo) * dense * 3 * (mg::WORLD - 1)), 256, 0, STREAM>>>(pushRows(uS, n), upd,
                                                                                                         (size_t)dense * 3);
    mg::fence();
    PeerAct pa{}; pa.world = mg::WORLD; pa.rank = mg::RANK;
    for (int r = 0; r < mg::WORLD; ++r) { int a, e; sh::rowsOf(n, r, a, e); pa.lo[r] = a; pa.p[r] = (const float*)uS.local; }
    gatherAtomRowsK<<<blocks(atoms * 3), 256, 0, STREAM>>>(pa, upd, n, dense);
    mg::fence();
  }
  stage("d.decoder");
  if (DEC_RAW_UPD) return upd;
  dtap("decoder.update", upd, total * 3);
  float* out = scratch<float>("dn.out", total * 3);
  denoiseOutK<<<blocks(total), 256, 0, STREAM>>>(positionsNoisy, upd, atomMask, out, total, atoms, noiseParams);
  return out;
}
__global__ void stepPreCopyK(float* __restrict__ dstNoise, const float* __restrict__ srcNoise,
                             float4* __restrict__ dstSingle, const float4* __restrict__ srcSingle, size_t nSingle4,
                             float4* __restrict__ dstSnProj, const float4* __restrict__ srcSnProj, size_t nSnProj4,
                             unsigned long long offN, unsigned long long offR) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t == 0 && srcNoise) *dstNoise = *srcNoise;
  if (t == 0) { LF_DT_OFF[0] = offN; LF_DT_OFF[1] = offR; }
  if (t < nSingle4) dstSingle[t] = srcSingle[t];
  if (t < nSnProj4) dstSnProj[t] = srcSnProj[t];
}
// One denoiser call. After a first (allocating) call the step is captured as a CUDA graph and
// replayed: about 300 small launches become one.
// With `deviceLevel`, the noise level is read from device memory, so a caller can enqueue steps
// without waiting on the host.
inline float* denoiseStep(DiffusionFold& f, const float* positionsNoisy, float noiseLevel,
                          const float* deviceLevel = nullptr) {
  if (!f.preWanted.empty() && f.calls >= 1) { std::vector<float> l; l.swap(f.preWanted); precomputeNow(f, l); }
  if (f.usePre) {           // this step's precomputed conditioning, into the buffers the step reads
    auto at = std::find(f.preLevels.begin(), f.preLevels.end(), noiseLevel);
    if (at == f.preLevels.end()) { fprintf(stderr, "noise level %g was not precomputed\n", noiseLevel); lfExit(1); }
    size_t s = at - f.preLevels.begin(), n = f.n;
    const size_t gSlot = f.preWin ? 0 : s;          // (a window: this step's level made now, into its first slot)
    if (f.preWin && f.preG) preGFill(f, nullptr, (int)s, 1);
    int Cs = (int)M.meta("diffusion.conditioning.seqChannels"), perToken = (int)M.meta("diffusion.perTokenChannels");
    size_t nSingle = n * Cs, nSnProj = n * perToken;
    float* dcSingle = scratch<float>("dc.single", nSingle);
    float* dnSnProj = scratch<float>("dn.snProj", nSnProj);
    if (deviceLevel && ((nSingle | nSnProj) & 3) == 0) {
      if (!noiseParams) setNoise(noiseLevel);
      size_t nS4 = nSingle >> 2, nP4 = nSnProj >> 2, mx4 = std::max(nS4, nP4);
      stepPreCopyK<<<blocks(mx4), 256, 0, STREAM>>>(
        noiseParams, deviceLevel,
        reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(f.preSingle + s * nSingle), nS4,
        reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(f.preSnProj + s * nSnProj), nP4,
        f.preG ? (unsigned long long)gSlot * n * f.preLdn : 0ull, f.preG ? (unsigned long long)gSlot * n * f.preLdr : 0ull);
    } else {
      { const unsigned long long o[2] = { f.preG ? (unsigned long long)gSlot * n * f.preLdn : 0ull, f.preG ? (unsigned long long)gSlot * n * f.preLdr : 0ull };
        CK(cudaMemcpyToSymbolAsync(LF_DT_OFF, o, sizeof o, 0, cudaMemcpyHostToDevice, STREAM)); }
      if (deviceLevel) {
        if (!noiseParams) setNoise(noiseLevel);
        CK(cudaMemcpyAsync(noiseParams, deviceLevel, 4, cudaMemcpyDeviceToDevice, STREAM));
      } else setNoise(noiseLevel);
      CK(cudaMemcpyAsync(dcSingle, f.preSingle + s * nSingle, nSingle * 4, cudaMemcpyDeviceToDevice, STREAM));
      CK(cudaMemcpyAsync(dnSnProj, f.preSnProj + s * nSnProj, nSnProj * 4, cudaMemcpyDeviceToDevice, STREAM));
    }
  } else if (deviceLevel) {
    if (!noiseParams) setNoise(noiseLevel);
    CK(cudaMemcpyAsync(noiseParams, deviceLevel, 4, cudaMemcpyDeviceToDevice, STREAM));
    dtCondOffZero();
  } else { setNoise(noiseLevel); dtCondOffZero(); }
  DT_PRE_ON = f.usePre && f.preG;
  // A shape's first call runs eagerly and allocates; only a shape that has run so is captured, since a capture can
  // neither grow a buffer nor make one (12 samples over three seeds came as batches of two sizes, and the second
  // size's capture died asking for dn.scaled)
  const bool newShape = positionsNoisy != f.eagerInput || NS != f.eagerNs;
  if (!GRAPHS || STAGES || f.calls++ == 0 || (newShape && (!f.graph || positionsNoisy != f.graphInput || NS != f.graphNs))) {
    f.eagerInput = positionsNoisy; f.eagerNs = NS;
    return denoiseCore(f, positionsNoisy, noiseLevel);
  }
  if (!f.graph || positionsNoisy != f.graphInput || NS != f.graphNs) {     // (a batch of another size: its own graph)
    if (f.graph) CK(cudaGraphExecDestroy(f.graph));
    cudaGraph_t g;
    pdlClearPack();
    CK(cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal));
    denoiseCore(f, positionsNoisy, noiseLevel);
    CK(cudaStreamEndCapture(STREAM, &g));
    CK(cudaGraphInstantiate(&f.graph, g, 0));
    CK(cudaGraphDestroy(g));
    f.graphInput = positionsNoisy; f.graphNs = NS;
  }
  CK(cudaGraphLaunch(f.graph, STREAM));
  return scratch<float>("dn.out", (size_t)f.n * (int)M.meta("batch.dense") * 3 * NS);
}
inline float* denoise(const float* trunkSingle, const float* trunkPair, const float* targetFeat,
                      const float* seqMask, const float* positionsNoisy, float noiseLevel) {
  DiffusionFold f = prepareDiffusion(trunkSingle, trunkPair, targetFeat, seqMask, (int)M.meta("batch.tokens"));
  return denoiseStep(f, positionsNoisy, noiseLevel);
}
