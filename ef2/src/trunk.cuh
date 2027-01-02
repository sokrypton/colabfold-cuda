// z_init, the recycle and the 24-block pair trunk, and the distogram (webgpu/esmfold2/fold.js and
// cpu/esmfold2/pair-features.js are the reading):
//
//   z_init = z_init_1(s)[i] + z_init_2(s)[j] + rel_pos + token_bonds + lm_z
//   z = 0;  num_loops + 1 times:  z = z_init + Linear(LN(z));  z = trunk(z)
//   trunk block: z += triangle out(z); z += triangle in(z); z += transition(z)      (no biases anywhere)
//   distogram = (z + z^T) @ W + b
// The trunk is AF3's pairformer block with its grid attentions and single track removed, and the
// bundle carries it in AF3's shapes: a triangle's projection and gate interleave a and b per channel,
// the transition's widening is [gate | value].
#pragma once
#include "../../af3/src/kshard.h"
#include "host_once.h"
#ifndef LF_EF2_BONDS_ONLY
#include "fused256.cuh"
#include <functional>
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#ifndef LF_EF2_BONDS_ONLY
// relative position bins (residue 66, token 66, same entity 1, chain 6 = 139), one-hot rows summed;
// computed where it is read (z_init, the diffusion's conditioning, the confidence head), never stored
struct RelIdx { const int *ri, *asym, *sym, *ent, *ti; const float* Wt; const int* cyc = nullptr; };
#endif
// token_bonds as each row's bonded columns: the input's [T, T] is nearly all zeros and stays on the host (Model::hostOnly)
// - 1.1 GB a GPU at 16,549 tokens. Built per fold (buildBonds), read through bondAt
struct Bonds { const int* start; const int* col; const float* val; };
inline Bonds BONDS{};
#ifndef LF_EF2_BONDS_ONLY
__device__ __forceinline__ float bondAt(const Bonds& b, int i, int j) {
  for (int k = b.start[i]; k < b.start[i + 1]; ++k) if (b.col[k] == j) return b.val[k];
  return 0.f;
}
#endif
inline void buildBonds(int T) {
  static int* start = nullptr; static int* col = nullptr; static float* val = nullptr;
  if (T < 0) lfFailJob("token_bonds: negative token count");
  const size_t t = (size_t)T;
  if (t > 0 && t > std::numeric_limits<size_t>::max() / t)
    lfFailJob("token_bonds: token count overflow");
  const size_t need = t * t;
  if (!M.has("token_bonds")) lfFailJob("model has no token_bonds");
  const size_t have = M.len("token_bonds");
  if (have < need)
    lfFailJob("token_bonds: length " + std::to_string(have) + " is smaller than " +
              std::to_string(T) + "x" + std::to_string(T));
  const float* d = M.f("token_bonds");
  std::vector<int> s(t + 1, 0), c; std::vector<float> v;
  for (int i = 0; i < T; ++i) {
    for (int j = 0; j < T; ++j) if (d[(size_t)i * T + j] != 0.f) { c.push_back(j); v.push_back(d[(size_t)i * T + j]); }
    if (c.size() > (size_t)std::numeric_limits<int>::max()) lfFailJob("token_bonds: too many non-zero entries");
    s[i + 1] = (int)c.size();
  }
  for (void* p : { (void*)start, (void*)col, (void*)val }) if (p) CK(cudaFree(p));
  start = nullptr; col = nullptr; val = nullptr; BONDS = {};
  int* ns = nullptr; int* nc = nullptr; float* nv = nullptr;
  const size_t sBytes = s.size() * 4;
  const size_t cBytes = std::max<size_t>(c.size(), 1) * 4;
  const size_t vBytes = std::max<size_t>(v.size(), 1) * 4;
  if (keptMalloc(&ns, sBytes) != cudaSuccess ||
      keptMalloc(&nc, cBytes) != cudaSuccess ||
      keptMalloc(&nv, vBytes) != cudaSuccess) {
    (void)cudaGetLastError();
    if (ns) (void)cudaFree(ns);
    if (nc) (void)cudaFree(nc);
    if (nv) (void)cudaFree(nv);
    scratchReportOOM("ef2.bonds", sBytes + cBytes + vBytes);
    lfFailJob("token_bonds: out of device memory");
  }
  start = ns; col = nc; val = nv;
  CK(cudaMemcpy(start, s.data(), sBytes, cudaMemcpyHostToDevice));
  if (!c.empty()) {
    CK(cudaMemcpy(col, c.data(), c.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(val, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  }
  BONDS = { start, col, val };
}
#ifndef LF_EF2_BONDS_ONLY
inline RelIdx relIdx() {
  if (M.has("cyclic_period") && M.len("cyclic_period") != M.len("residue_index"))
    lfFailJob("ESMFold2: cyclic_period needs one entry per token");
  return {Idev("residue_index"), Idev("asym_id"), Idev("sym_id"), Idev("entity_id"), Idev("token_index"), F("featuriser/relPos"),
          M.has("cyclic_period") ? Idev("cyclic_period") : nullptr};
}
// a head-to-tail cyclic chain's residue offset, wrapped at its period (colabfold-jax featurization.create_relative_encoding:
// d - p * round(d / p) in float32, round half to even, p of token j)
__device__ __forceinline__ int wrapCyclic(int d, int p) {
  if (p <= 0) return d;
  const float q = __fdiv_rn((float)d, (float)p);
  return (int)((float)d - (float)p * rintf(q));
}
__device__ __forceinline__ int relResOffset(const RelIdx& rel, int ri, int rj, int j) {
  const int d = ri - rj;
  return rel.cyc ? wrapCyclic(d, rel.cyc[j]) : d;
}
__device__ __forceinline__ float relPosAt(const RelIdx& r, int i, int j, int c, int C) {
  const int rb = 32, cb = 2;
  auto clip = [](int v, int hi) { return v < 0 ? 0 : v > hi ? hi : v; };
  bool sameChain = r.asym[i] == r.asym[j], sameRes = r.ri[i] == r.ri[j];
  int b0 = sameChain ? clip(relResOffset(r, r.ri[i], r.ri[j], j) + rb, 2 * rb) : 2 * rb + 1;
  int b1 = sameChain && sameRes ? clip(r.ti[i] - r.ti[j] + rb, 2 * rb) : 2 * rb + 1;
  int b3 = sameChain ? 2 * cb + 1 : clip(r.sym[i] - r.sym[j] + cb, 2 * cb);
  const int w = 2 * rb + 2;
  float v = r.Wt[(size_t)b0 * C + c] + r.Wt[(size_t)(w + b1) * C + c] + r.Wt[(size_t)(2 * w + 1 + b3) * C + c];
  if (r.ent[i] == r.ent[j]) v += r.Wt[(size_t)(2 * w) * C + c];
  return v;
}
__global__ void relPosK(RelIdx r, float* out, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   // one thread per (pair, channel)
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C;
  out[t] = relPosAt(r, (int)(ij / T), (int)(ij % T), c, C);
}
#else
;
#endif
// z_init = rows[i] + cols[j] + relpos + bonds * w_bond + lm_z
template <class TZ = float>
__global__ void zInitK(const float* rows, const float* cols, RelIdx rel, Bonds bonds, const float* wBond,
                       const float* lmZ, TZ* z, int T, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / T), j = (int)(ij % T);
  z[t] = (TZ)(rows[(size_t)i * C + c] + cols[(size_t)j * C + c] + relPosAt(rel, i, j, c, C) + bondAt(bonds, i, j) * wBond[c] + (lmZ ? lmZ[t] : 0.f));
}
#else
;
#endif

// a STREAMED z_init (a card short of room): neither it nor the language model's pair is kept - each loop
// makes its rows a block at a time from the per-token states and adds them in (zInitK's sum, in its order)
struct ZInitStream { const float* rows; const float* cols; const float* s; int P; };
inline ZInitStream ZINIT_STREAM{};
template <class TZ>
__global__ void zInitAddRowsK(TZ* z, const float* rows, const float* cols, RelIdx rel, Bonds bonds, const float* wBond,
                              const float* lm, int T, int C, size_t r0, size_t cnt)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = r0 + t / C; int i = (int)(ij / T), j = (int)(ij % T);
  // (lm null: z_init without the language model's term - the released models' recycle, which injects that pair itself)
  const float add = rows[(size_t)i * C + c] + cols[(size_t)j * C + c] + relPosAt(rel, i, j, c, C) + bondAt(bonds, i, j) * wBond[c] + (lm ? lm[t] : 0.f);
  if constexpr (std::is_same_v<TZ, float>) z[r0 * C + t] += add;
  else z[r0 * C + t] = __float2bfloat16(__bfloat162float(z[r0 * C + t]) + add);
}
#else
;
#endif
// the trunk's pair held in bf16 from the recycle on (a card short of room, where every block takes the fused bf16
// forms): half the bytes of the f32 z the trunk and every reader after it held - 25 GB at 4,940 tokens, where ESMFold2
// ran out in the trunk's triangle. The recycle's arithmetic stays f32 a chunk of rows at a time; set by ef2.cu
inline bool EF2_Z16 = false;
// the experimental models' language-model dropout, when --lm-dropout asks for one: EsmFold2ExperimentalModel drops out
// lm_z ONCE, before adding it to z_init (experimental.py) - so one mask a fold, the same every pass. Their stock is 0:
// these checkpoints are Synthyra's (ESMFold2-600/-300), whose config has lm_dropout 0.0 and
// force_lm_dropout_during_inference false and whose FastPLMs fold() takes no lm_dropout (biohub's esm fold() would
// force 0.3, but it is not these checkpoints' pipeline). p 0 (the default there, an oracle check, the released models
// - whose recycle drops out its own injection) leaves lm as it is.
// Drawn by the element's place in the whole pair, so the whole, streamed and sharded z_init drop the same elements
inline float ZINIT_LM_DROPOUT = 0.f;
inline uint64_t ZINIT_LM_SEED = 0;
inline void zInitLmDropout(float* lm, size_t n, size_t off);   // (after dropoutK, below)
inline void zInitAddStreamed(float* z, int T, int C) {
  const ZInitStream& zs = ZINIT_STREAM;
  int bi = lmPairBlock(T, zs.P);
  float* lm = scratch<float>("zi.lmRows", (size_t)bi * T * zs.P);
  for (int i0 = 0; i0 < T; i0 += bi) {
    int b = std::min(bi, T - i0); size_t cells = (size_t)b * T;
    lmPairRows(zs.s, T, zs.P, i0, b, lm);
    zInitLmDropout(lm, cells * zs.P, (size_t)i0 * T * zs.P);
    if (EF2_Z16) zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(reinterpret_cast<__nv_bfloat16*>(z), zs.rows, zs.cols, relIdx(),
                   BONDS, F("featuriser/tokenBonds"), lm, T, C, (size_t)i0 * T, cells);
    else zInitAddRowsK<<<blocks(cells * C), 256, 0, STREAM>>>(z, zs.rows, zs.cols, relIdx(), BONDS, F("featuriser/tokenBonds"),
                                                              lm, T, C, (size_t)i0 * T, cells);
  }
}
template <class TZ>
inline void zInit(int T, int C, const float* sInputs, int Si, const float* lmZ, TZ* z, bool check) {
  size_t P = (size_t)T * T;
  float* rows = scratch<float>("zi.rows", (size_t)T * C); float* cols = scratch<float>("zi.cols", (size_t)T * C);
  gemm(sInputs, F("featuriser/zInit1"), rows, T, Si, C);
  gemm(sInputs, F("featuriser/zInit2"), cols, T, Si, C);
  if (check) {
    checkOracle("z_init_1", rows, (size_t)T * C, "o/z_init_1");
    checkOracle("z_init_2", cols, (size_t)T * C, "o/z_init_2");
    float* rel = scratch<float>("zi.rel", P * C);
    relPosK<<<blocks(P * C), 256, 0, STREAM>>>(relIdx(), rel, T, C);
    checkOracle("rel_pos", rel, P * C, "o/rel_pos");
  }
  zInitK<<<blocks(P * C), 256, 0, STREAM>>>(rows, cols, relIdx(), BONDS, F("featuriser/tokenBonds"), lmZ, z, T, C);
}

// ---------------------------------------------------------------- the trunk, float32
__global__ void triSplitInterleavedK(const float* __restrict__ proj, const float* __restrict__ gate,
                                     const float* __restrict__ mask, float* __restrict__ a, float* __restrict__ b,
                                     size_t pairs, int C)
#if LF_OWN(0)
{
  __shared__ float tileA[32][33], tileB[32][33];
  size_t r0 = (size_t)blockIdx.x * 32;
  int c0 = (int)blockIdx.y * 32;
  int tx = threadIdx.x, ty = threadIdx.y;
  int cLoad = c0 + tx;
  #pragma unroll
  for (int ry = ty; ry < 32; ry += 8) {
    size_t r = r0 + ry;
    float va = 0.f, vb = 0.f;
    if (r < pairs && cLoad < C) {
      float m = __ldg(mask + r);
      float2 pr = __ldg(reinterpret_cast<const float2*>(proj + r * 2 * C) + cLoad);
      float2 gt = __ldg(reinterpret_cast<const float2*>(gate + r * 2 * C) + cLoad);
      va = pr.x * m / (1.f + expf(-gt.x));
      vb = pr.y * m / (1.f + expf(-gt.y));
    }
    tileA[ry][tx] = va;
    tileB[ry][tx] = vb;
  }
  __syncthreads();
  size_t rStore = r0 + tx;
  if (rStore < pairs) {
    #pragma unroll
    for (int cy = ty; cy < 32; cy += 8) {
      int c = c0 + cy;
      if (c < C) {
        size_t at = (size_t)c * pairs + rStore;
        a[at] = tileA[tx][cy];
        b[at] = tileB[tx][cy];
      }
    }
  }
}
#else
;
#endif
__global__ void fillK(float* out, float v, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) out[t] = v;
}
#else
;
#endif

LF_ONCE_EF2T void triangle(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing)
#if LF_BODY_EF2T
{
  size_t P = (size_t)L * L;
  float* xn = scratch<float>("tri.xn", P * C);
  layerNorm(pair, xn, P, C, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"));
  float* proj = scratch<float>("tri.proj", P * 2 * C); float* gate = scratch<float>("tri.gate", P * 2 * C);
  gemm(xn, F(Tn + "projection"), proj, P, C, 2 * C);
  gemm(xn, F(Tn + "gate"), gate, P, C, 2 * C);
  float* a = scratch<float>("tri.a", P * C); float* b = scratch<float>("tri.b", P * C);
  triSplitInterleavedK<<<dim3((unsigned)((P + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
      proj, gate, mask, a, b, P, C);
  float* prod = scratch<float>("tri.prod", P * C);
  const float one = 1.f, zero = 0.f;
  // per channel (row-major [i][k] planes): outgoing out[i,j] = sum_k a[i,k] b[j,k]; incoming sum_k a[k,j] b[k,i]
  if (outgoing)
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, L, L, L, &one, b, L, P, a, L, P, &zero, prod, L, P, C));
  else
    CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_T, L, L, L, &one, a, L, P, b, L, P, &zero, prod, L, P, C));
  float* rowsP = scratch<float>("tri.rows", P * C);
  if ((C == 256 || C == 128) && (size_t)C * 33 * 4 <= 48 * 1024) {
    centerNormHK<float><<<(unsigned)((P + 31) / 32), 256, (size_t)C * 33 * 4, STREAM>>>(
        prod, rowsP, P, C, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), L, L);
  } else {
    channelMajorToRowsTileK<<<dim3((unsigned)((P + 31) / 32), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
        prod, rowsP, P, C);
    layerNorm(rowsP, rowsP, P, C, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"));
  }
  float* out = scratch<float>("tri.out", P * C);
  gemm(rowsP, F(Tn + "outputProjection"), out, P, C, C);
  float* g = scratch<float>("tri.g", P * C);
  gemm(xn, F(Tn + "gatingLinear"), g, P, C, C);
  gateMulAddK<<<blocks((C & 3) == 0 ? P * (size_t)(C >> 2) : P * C), 256, 0, STREAM>>>(pair, out, g, P * C);
}
#else
;
#endif
// the SwiGLU transition over any rows (the MSA encoder's MSA track too), residual added
inline void rowsTransition(float* x, size_t P, int C, const std::string& Tn) {
  if (FAST) { transitionFast(x, P, C, Tn); return; }
  float* pair = x; int I = (int)dimOf("f/" + Tn + "transition2", 0);
  float* xn = scratch<float>("tr.xn", P * C);
  layerNorm(pair, xn, P, C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"));
  // a chunk of rows at a time: the widened rows are 2I per pair
  size_t chunk = std::max<size_t>(1, ((size_t)64 << 20) / (2 * (size_t)I));
  float* h = scratch<float>("tr.h", std::min(P, chunk) * 2 * I); float* g = scratch<float>("tr.g", std::min(P, chunk) * I);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    gemm(xn + r0 * C, F(Tn + "transition1"), h, r, C, 2 * I);
    swigluK<<<blocks((I & 3) == 0 ? r * (size_t)(I >> 2) : r * I), 256, 0, STREAM>>>(h, g, r, I);
    gemm(g, F(Tn + "transition2"), pair + r0 * C, r, I, C, 1.f);
  }
}
inline void pairTransition(float* pair, int L, int C, const std::string& Tn) { rowsTransition(pair, (size_t)L * L, C, Tn); }
#if defined(LF_EF2_MAIN_TU) && !defined(LF_EF2_TEST_COUNTERS)
#include "tc5ef2msa.cuh"
#endif
// the MSA encoder's 128-channel MSA transition (ESMFold2.1's: 128 -> 512 -> 128 over S x T f32 rows) in af3's one kernel - the LN,
// the widening, SwiGLU and the narrowing with the residual, f16 operands and f32 sums, the [rows, 2I] widening and [rows, I] gated
// rows never written (~7.4 GB of a 5CAJ fold with its alignment; the GH200 branch's 1dc76fb5: the MSA encoder 14.8 -> 10.1 ms
// with its OPM change, trunk 137 -> 121 ms). Elsewhere, and in --f32, rowsTransition
template <class TM>            // (TM: f32 rows, or bf16 - msa16.cuh - which have no form but these kernels)
inline void msaTransition(TM* m, size_t R, int Cm, const std::string& Tn) {
#if LF_NO_C128_FUSED
  (void)m; (void)Tn;
  fprintf(stderr, "msaTransition: unavailable with LF_NO_C128_FUSED=1 (Cm=%d, R=%zu). Rebuild with --define=LF_NO_C128_FUSED=0\n", Cm, R);
  lfExit(1);
#else
  constexpr bool B16 = std::is_same_v<TM, __nv_bfloat16>;
  const int I = (int)dimOf("f/" + Tn + "transition2", 0);
#if LF_TC5_EF2_MSA_TRANS && defined(LF_EF2_MAIN_TU) && !defined(LF_EF2_TEST_COUNTERS)
  if constexpr (B16) {
    if (tc5ef2msa::run(m, R, Cm, I, Tn)) return;
  }
#endif
  if constexpr (B16) if (tr90::run(true, reinterpret_cast<float*>(m), R, Cm, I, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"),
                                   Fh(Tn + "transition1"), Fh(Tn + "transition2"))) return;      // (Hopper)
  if (FAST && Cm == 128 && I % 16 == 0) {
    constexpr int WARPS = 4, NC = 16, NST = 2;
    constexpr int R2 = 16 * WARPS * 2, R1 = 16 * WARPS;
    const size_t sm2 = (size_t)R2 * (128 + 8) * 2 + NST * ftStage<128, NC, false>();
    const size_t sm1 = (size_t)R1 * (128 + 8) * 2 + NST * ftStage<128, NC, false>();
    auto run = [&](auto mt, size_t smem) {
      constexpr int MT = decltype(mt)::value, RB = 16 * WARPS * MT;
      constexpr auto kern = fusedTransitionK<128, WARPS, false, MT, NC, TM, NST>;
      const half* w1t = transitionW1Tiles<false>(Fh(Tn + "transition1"), 128, I, NC);
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr(kern, (int)smem); attr = true; }
      kern<<<(unsigned)((R + RB - 1) / RB), 32 * WARPS, smem, STREAM>>>(reinterpret_cast<float*>(m), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"),
                                                                     w1t, Fh(Tn + "transition2"), R, I, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    };
    if ((R + R2 - 1) / R2 >= MIN_BLOCKS && fitsSmem(sm2)) { run(std::integral_constant<int, 2>{}, sm2); return; }
    if (fitsSmem(sm1)) { run(std::integral_constant<int, 1>{}, sm1); return; }
  }
  if constexpr (B16) { fprintf(stderr, "ef2: no bf16 MSA transition for %d -> %d channels here\n", Cm, I); lfExit(1); }
  else rowsTransition(m, R, Cm, Tn);
#endif  // !LF_NO_C128_FUSED
}
// the 256-channel block on the fused kernels (fused256.cuh): triInK -> the f16 contraction -> triangleOutK,
// and transitionUpK -> the second GEMM (cuBLASLt, the residual as beta)
#include "../../af3/src/tricontract.cuh"
#include "ef2mx8.h"
#include "ef2trans12_bm128host.cuh"
#include "ef2trans12host.cuh"
#include "ef2trans89pchost.cuh"
#include "ef2triout89host.cuh"
#include "fp8tri.cuh"
#include "ef2triprod8h.h"
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
struct Ef2TriProd8hW {
  const __nv_fp8_e4m3* wt = nullptr;
  float inv = 1.f;
  const float* epi = nullptr;
};
inline bool ef2TriProd8hOn(int C) {
  if (ef2tr12::OVF_OFF || !PAIR16 || C != 256 || !fp8Tensor() || !approxAllowed(2) || ccOf() != 89 ||
      !fitsSmem(ef2triprod8h::SMEM_PROD)) return false;
  static LF_TLS int stDev = -1, stOk = -1;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (stDev != dev || stOk < 0) {
    if (capturingNow()) return false;
    stOk = ef2triprod8h::ready() ? 1 : 0;
    stDev = dev;
  }
  return stOk == 1;
}
#if LF_EF2_TRIPROD8H_PROD8_SM89
inline bool ef2TriProd8hProd8On() {
  static LF_TLS int stDev = -1, stOk = -1;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (stDev != dev || stOk < 0) {
    if (capturingNow()) return false;
    stOk = ef2triprod8h::ready8() ? 1 : 0;
    stDev = dev;
  }
  return stOk == 1;
}
#endif
inline bool ef2TriProd8hUse(int L, int C) {
  return ef2TriProd8hOn(C) && f8t::applies(C) && ((L + 15) / 16 * 16) >= ef2triprod8h::MIN_NP && L <= 32768;
}
LF_ONCE_EF2T const Ef2TriProd8hW* ef2TriProd8hTiles(const std::string& Tn, int C)
#if LF_BODY_EF2T
{
  static LF_TLS std::map<std::string, Ef2TriProd8hW> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto it = cache.find(Tn);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;
  const std::string pg = concatColumns("f/" + Tn + "projectionGate~", C,
                                       {{"f/" + Tn + "projection", 2 * C, false},
                                        {"f/" + Tn + "gate", 2 * C, false}});
  half* wt = scratch<half>("f8t.wt16", triInTileHalves(C));
  tileTriIn(Wh(pg), Fh(Tn + "gatingLinear"), C, 16, wt);
  const size_t n = (size_t)5 * C * C;
  unsigned* dm = scratch<unsigned>("f8t.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  f8t::launchAbsMaxHalf(wt, n, dm, STREAM);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx; memcpy(&mx, &hm, 4);
  if (!std::isfinite(mx)) return nullptr;
  int k = 0;
  if (mx > 0.f) { while (mx * ldexpf(1.f, k + 1) <= 448.f) ++k; while (mx * ldexpf(1.f, k) > 448.f) --k; }
  float* sc = wpool<float>((size_t)3 * C);
  int* sh = scratch<int>("ef2tp8.sh", (size_t)2 * C);
  ef2triprod8h::computeScales(F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"),
                              Fh(Tn + "projection"), C, sc, sh, STREAM);
  __nv_fp8_e4m3* o = wpool<__nv_fp8_e4m3>(n);
  ef2triprod8h::packTiles8Sc(wt, sc, o, C, ldexpf(1.f, k), STREAM);
  CK(cudaGetLastError());
  Ef2TriProd8hW r{o, ldexpf(1.f, -k), sc + 2 * C};
  return &cache.emplace(Tn, r).first->second;
}
#else
;
#endif
#endif
#include "triout8.cuh"
// (the 128-unit steps of the live hidden units are cf-af3's alone, for Protenix-2: no extra kernels in the programs of this trunk)
#ifndef LF_LIVE_UNITS_256_GRAN
#define LF_LIVE_UNITS_256_GRAN 0
#endif
#include "pair90.cuh"      // (Hopper: the triangle's input and output kernels and the pair transition on wgmma and TMA)
#if defined(LF_EF2_MAIN_TU)
#include "tc5ef2trihost.cuh"
#endif
// --fp8 on a Hopper card (fp8TriHopper): the triangle's planes e4m3 and, where the output kernel takes it (outputMode 3: 256 tokens and
// up), its product too - the kernels the AF3 port and the Hopper branches share (pair90.cuh, triin90.cuh; NEON's neon-opt-h100 form)
// H100 SXM (cuBLASLt 13): a wider contraction square where cuBLASLt's e4m3 plan runs faster. The extra rows and columns are zeros (triIn
// zeroes the planes once and skips the pad tiles), and every offer gives the same bytes at one split, so the output does not change.
// {Lp, 1 when L == Lp (rows of Lp, so the pad widens them too), the square to use}. Every offer timed at 256 planes for each Lp from 208 to
// 2,048 in 16s, on rows of Lp and of the padded stride: a pad is here when the tile the tables pick there is 1.5% faster on the same row
// stride, or 6% on a wider one (the planes' extra bytes: 800 on rows of 800 -> 832 was 3.3% faster and level end to end), on cuBLASLt
// 13.0.2, and faster on 13.3.0 and 13.8.2 too (272, 304, 1,872 and 1,952 were not, so they are left out). --fp8 trunk, byte-exact, H100
// SXM: ESMFold2 1,000 tokens -0.8%, 1,200 -2.1%; ESMFold2-Fast 368 -1.7%, 457 -1.3%, 624 -2.5%, 880 -1.1%, 1,000 -0.8%, 1,104 -2.3%,
// 1,113 -2.0%, 1,200 -1.9%, 1,232 -2.9%, 1,392 -4.8%, 1,584 -2.9% (+128 MiB peak). Off: --define=LF_EF2_LPPAD=0
#ifndef LF_EF2_LPPAD
#define LF_EF2_LPPAD 1
#endif
#if LF_EF2_LPPAD != 0 && LF_EF2_LPPAD != 1
#error "LF_EF2_LPPAD must be 0 or 1"
#endif
inline int tri8PadLp(int L, int Lp) {
  static const bool on = [] {
    const size_t v = cublasLtGetVersion();
    return LF_EF2_LPPAD && ccOf() == 90 && tri90::smCount() >= 128 && v >= 130000 && v < 140000;
  }();
  if (!on) return Lp;
  static const short P[][3] = {
      {368, 0, 384}, {368, 1, 384}, {400, 0, 416}, {432, 0, 448}, {432, 1, 448}, {464, 0, 480}, {496, 1, 512},
      {528, 0, 544}, {528, 1, 544}, {560, 1, 576}, {592, 0, 608}, {592, 1, 608}, {624, 1, 640}, {656, 1, 672}, {688, 0, 704}, {688, 1, 704},
      {720, 1, 736}, {752, 0, 768}, {752, 1, 768}, {784, 0, 832}, {784, 1, 832}, {800, 0, 832}, {816, 1, 832}, {848, 1, 864}, {880, 0, 896},
      {880, 1, 896}, {912, 1, 928}, {944, 1, 960}, {976, 1, 992}, {1008, 0, 1024}, {1008, 1, 1024}, {1040, 1, 1056}, {1072, 0, 1088},
      {1072, 1, 1104}, {1104, 1, 1152}, {1120, 0, 1152}, {1136, 0, 1152}, {1136, 1, 1152}, {1168, 1, 1216}, {1200, 1, 1216}, {1232, 1, 1280},
      {1248, 0, 1280}, {1264, 0, 1280}, {1264, 1, 1280}, {1296, 1, 1328}, {1328, 1, 1344}, {1360, 1, 1408}, {1392, 1, 1408}, {1424, 0, 1440},
      {1552, 1, 1568}, {1584, 1, 1616}, {1616, 1, 1648}, {1744, 1, 1760}, {1808, 1, 1840}, {1904, 1, 1920},
      {2000, 0, 2016}, {2000, 1, 2016},
  };
  const int sq = Lp == L && L % 8 == 0;
  for (const auto& e : P) if (e[0] == Lp && e[1] == sq) return e[2];
  return Lp;
}
#ifndef LF_EF2_LPPAD_SM12
#define LF_EF2_LPPAD_SM12 1
#endif
#if LF_EF2_LPPAD_SM12 != 0 && LF_EF2_LPPAD_SM12 != 1
#error "LF_EF2_LPPAD_SM12 must be 0 or 1"
#endif
// One pitch for the memory estimate, both input planes, the gate and the product.
// On cuBLASLt 13 the longer 32 mod 64 cases lost time when rounded up (#2385).
inline int tri8Pad120(int lp16) {
#if LF_EF2_LPPAD_SM12 && !LF_EF2_PROD8_SM12
  if (lp16 < 800 || lp16 > 2048) return lp16;
  static const bool on = [] {
    const size_t v = cublasLtGetVersion();
    return ccOf() == 120 && tri90::smCount() >= 188 && v >= 130000 && v < 140000;
  }();
  if (!on) return lp16;
  if (lp16 <= 1408) return (lp16 + 31) & ~31;
  if ((lp16 & 63) != 32) return (lp16 + 63) & ~63;
#endif
  return lp16;
}
struct Tri8 {
  int Lp = 0, ld = 0; size_t plane = 0; float scale = 1.f;     // the contraction's square, the planes' row stride, a plane's bytes
  int Lp0 = 0;                                                  // (the square before tri8PadLp: the BF16 calibration product keeps it)
  explicit Tri8(int L) {
    Lp = Lp0 = (L + 15) / 16 * 16;
    if (tri90::outputMode(L) == 3) Lp = tri8PadLp(L, Lp);
    // (every row on a sector of its own - the 64-byte swizzle's from 512 - without widening the contraction)
    ld = Lp == L && L % 8 == 0 ? Lp : Lp < 512 ? (Lp + 31) & ~31 : (Lp + 63) & ~63;
    if (tri90::outputMode(L) != 3) ld = Lp;                     // (a bf16 product: the planes as wide as it)
    plane = (size_t)Lp * ld;
    // (the product grows with the length: a power of two under 1 / (2 L), which neither clips it nor rounds the small ones to zero)
    int64_t span = 256; while (L > span + span / 8) span *= 2;
    scale = 1.f / (2.f * (float)span);
  }
};
__global__ void bf16AbsMaxK(const __nv_bfloat16* __restrict__ p, size_t n, float* __restrict__ out)
#if LF_OWN(0)
{
  uint32_t umx = 0u;
  const size_t n8 = n >> 3;
  const uint4* p4 = reinterpret_cast<const uint4*>(p);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = p4[i];
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t a = w[k] & 0x7fff7fffu;
      umx = max(umx, max(a & 0xffffu, a >> 16));
    }
  }
  for (size_t i = (n8 << 3) + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t u = (uint32_t)reinterpret_cast<const uint16_t*>(p)[i] & 0x7fffu;
    umx = max(umx, u);
  }
  for (int o = 16; o > 0; o >>= 1) umx = max(umx, __shfl_xor_sync(0xffffffffu, umx, o));
  __shared__ uint32_t sm[8];
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = umx;
  __syncthreads();
  if (threadIdx.x < 8) {
    uint32_t v = sm[threadIdx.x];
    for (int o = 4; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffu, v, o));
    if (threadIdx.x == 0 && v) {
      const uint32_t bits = v > 0x7f80u ? 0x7fc00000u : (v << 16);
      atomicMax(reinterpret_cast<unsigned*>(out), bits);
    }
  }
}
#else
;
#endif

// Per-fold dynamic E4M3 triangle-product scaling for full ESMFold2 under --fp8:
// Pass 0 (and 1-pass coda) runs exact BF16 prod + records per-block absmax; passes 1..N (and confidence samples 1..N-1)
// run E4M3 prod8 at power-of-2 scale 2^floor(log2(224 / max(amax, 1e-3))) clamped to [2^-20, 2^20].
struct ProdCalState {
  static constexpr int MAX_T = 512;
  float* dAmax = nullptr;
  bool hooked = false;
  std::map<std::string, int> idx;
  std::vector<float> scale;
  int resolvedN = 0;
  void reset() { idx.clear(); scale.clear(); resolvedN = 0; }
  void ensureBuf() {
    if (!hooked) {
      FORGET_HOOKS.push_back([this] {
        if (dAmax) { CK(lfFree(dAmax)); dAmax = nullptr; }
        reset();
      });
      hooked = true;
    }
    if (!dAmax) CK(keptMalloc(&dAmax, MAX_T * sizeof(float)));
  }
  bool needsCal(const std::string& key) const {
    return tri90::fullProdCal() && idx.find(key) == idx.end();
  }
  void resolvePending() {
    int n = (int)scale.size();
    if (n <= resolvedN) return;
    std::vector<uint32_t> h(n - resolvedN, 0u);
    CK(cudaMemcpyAsync(h.data(), dAmax + resolvedN, (n - resolvedN) * sizeof(uint32_t), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    for (int i = resolvedN; i < n; ++i) {
      const uint32_t bits = h[i - resolvedN];
      if (bits >= 0x7f800000u) {
        scale[i] = std::numeric_limits<float>::quiet_NaN();
        continue;
      }
      float raw = 0.f;
      memcpy(&raw, &bits, sizeof(float));
      float amax = fmaxf(raw, 1e-3f);
      float sc = exp2f(floorf(log2f(224.f / amax)));
      scale[i] = fminf(fmaxf(sc, exp2f(-20.f)), exp2f(20.f));
    }
    resolvedN = n;
  }
  std::tuple<bool, float, float*> pick(const std::string& key, float defaultScale, bool forceCal = false) {
    if (!forceCal && !tri90::fullProdCal()) return {false, defaultScale, nullptr};
    ensureBuf();
    auto it = idx.find(key);
    if (it == idx.end()) {
      int id = (int)scale.size();
      if (id >= MAX_T) return {true, 1.f, nullptr};
      idx[key] = id; scale.push_back(0.f);
      CK(cudaMemsetAsync(dAmax + id, 0, sizeof(float), STREAM));
      return {true, 1.f, dAmax + id};
    }
    if (scale[it->second] == 0.f) resolvePending();
    return {false, scale[it->second], nullptr};
  }
};
inline ProdCalState& prodCalState() { static LF_TLS ProdCalState s; return s; }
inline float ef2CnScale() { return tri90::fullProdCal() ? 4.f : 16.f; }
inline float ef2SwScale(const std::string& Tn) {
  if (!tri90::fullProdCal()) return 4.f;
  if (!Tn.compare(0, 11, "msaEncoder/") || !Tn.compare(0, 11, "confidence/")) return 0.125f;
  return 0.5f;
}

inline bool tri8On(int L, int C) { return C == tri90::CZ && PAIR16 && fp8TriHopper() && !fp8Tensor() && tri90::use(L); }
// one triangle of it. fuse: the pair transition that follows; true where the output kernel ran that too
LF_ONCE_EF2T bool triangle8(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing, const std::string& fuse)
#if LF_BODY_EF2T
{
  const Tri8 t(L);
  const bool wantP8 = (tri90::outputMode(L) == 3);
  const float cns = ef2CnScale(), sws = fuse.empty() ? 4.f : ef2SwScale(fuse);
  auto [useBf16Cal, sc, amaxP] = wantP8 ? prodCalState().pick(Tn, t.scale) : std::make_tuple(true, 1.f, (float*)nullptr);
  if (wantP8 && !useBf16Cal) {
    uint8_t* a = scratch<uint8_t>("ftri.ab90f8", 2 * t.plane * C); uint8_t* b = a + t.plane * C;
    tri90::triIn(pair, mask == tri90::ONES_MASK ? nullptr : mask, Tn, a, nullptr, L, t.Lp, !outgoing, true, t.ld);
    const uint8_t *x = outgoing ? a : b, *y = outgoing ? b : a;
    uint8_t* prod = scratch<uint8_t>("ftri.prod8", t.plane * C);
    triContractTN8(t.Lp, t.ld, t.plane, C, sc, x, y, prod);
    if (!fuse.empty() && tri90::triOutTrans8(prod, pair, L, t.Lp, Tn, fuse, sc, t.ld, cns, sws)) return true;
    tri90::triOutGated8(prod, pair, L, t.Lp, Tn, sc, t.ld, cns);
    return false;
  }
  const int lp = t.Lp0;                                         // (the unpadded square: tri8PadLp widens the e4m3 arm only)
  const size_t plane16 = (size_t)lp * lp;
  uint8_t* a = scratch<uint8_t>("ftri.ab90f8", 2 * plane16 * C); uint8_t* b = a + plane16 * C;
  tri90::triIn(pair, mask == tri90::ONES_MASK ? nullptr : mask, Tn, a, nullptr, L, lp, !outgoing, true, lp);
  const uint8_t *x = outgoing ? a : b, *y = outgoing ? b : a;
  __nv_bfloat16* prod = scratch<__nv_bfloat16>("ftri.prod", plane16 * C);
  triContractTN(lp, plane16, C, 1.f, x, y, prod, true);
  if (!fuse.empty() && tri90::triOutTrans(prod, pair, L, lp, Tn, fuse, cns, sws, amaxP)) return true;
  tri90::triOutGated(prod, pair, L, lp, Tn, nullptr, nullptr, cns, amaxP);
  return false;
}
#else
;
#endif
template <class TA, class TP>
inline bool triangle256As(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing,
                          cudaDataType ta, cudaDataType tp, const std::string& fuse, bool keepLp16) {      // (true: the output kernel ran transition `fuse` too)
  // from 640 tokens a multiple of 16 for a bf16 contraction, as af3's (pairtrack.cuh): on the A100 the contraction is slower on an
  // odd multiple of 8. Below, the wider plane costs the fused kernels as much or more (A100, ESMFold2-Fast's trunk: 684 ms
  // against 630 at 200 tokens, 861 against 819 at 232, within 1% at most others)
  int Lp = std::is_same_v<TA, __nv_bfloat16> && triPlane16(L) ? (L + 15) / 16 * 16 : (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
  // the Hopper path's planes padded to 16 tokens: cuBLAS's contraction is up to 5% faster on rows of a multiple of 32 bytes (a GH200 at
  // 1,410 MHz: 3,000 tokens 21.64 ms a call on 3,000-wide planes, 20.50 on 3,008; 2,500: 12.43 on 2,504, 12.19 on 2,512)
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
    // (...and to 64 or not at all where the product is the faster for it: tricontract.cuh, tri16Ld)
    if (C == tri90::CZ && tri90::use(L) && !fp8Tensor()) { Lp = PAIR16 ? tri16Ld(L, (L + 15) / 16 * 16) : (L + 15) / 16 * 16; plane = (size_t)Lp * Lp; }
  }
  // (the Hopper path on a bf16 pair computes the output gate in its output kernel: no t2)
  const bool hopGated = std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16> && C == tri90::CZ && tri90::use(L) && PAIR16 && !fp8Tensor();
  // (...and the FP8 path below has a gate of its own, e4m3: it returns on every route and read no t2, 512 bytes a pair of tokens held for
  // nothing - KITE's find)
  const bool f8Gated = std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16> && fp8Tensor();
#if defined(LF_EF2_MAIN_TU) && LF_TC5_EF2_TRI && LF_TC5_EF2_GATE_LOCAL
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
    // Only the whole-plane path. Blocked triangles and row shards have different owners.
    if (!EF2_SPLIT && !tri90::use(L) &&
        tc5ef2tri::runLocalPair(f8Gated, outgoing, Tn, pair, mask == tri90::ONES_MASK ? nullptr : mask,
                                L, f8Gated ? (L + 15) / 16 * 16 : Lp, C))
      return false;  // the transition is still separate
  }
#endif
  half* t2 = hopGated || f8Gated ? nullptr : scratch<half>("ftri.t2", plane * C);
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
    // FP8 operands where the card has FP8 tensor instructions (fp8Tensor): both directions in the outgoing layout - the
    // incoming one's input kernel reading the pair transposed (RectMap's T) - through an e4m3 GEMM into the bf16 product
    if (fp8Tensor()) {
      using F8 = __nv_fp8_e4m3;
      // (an FP8 GEMM's leading dimensions are whole multiples of 16 elements: the padded plane to 16, not 8;
      // on GeForce RTX 5090 from 640 tokens, pad to 64 for mx8Tri12K unless LF_EF2_PROD8_SM12 bypasses it)
      const int lp16 = (L + 15) / 16 * 16;
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
      unsigned* tpOvf = ef2TriProd8hUse(L, C) ? ef2tr12::ovfDev() : nullptr;
      const Ef2TriProd8hW* tpW = tpOvf ? ef2TriProd8hTiles(Tn, C) : nullptr;
#endif
#if LF_EF2_MX8_SM12 && defined(LF_EF2_MAIN_TU)
#if LF_EF2_PROD8_SM12
      const bool prod8Bypass = PAIR16 && C == 256 && ccOf() == 120 && lfmath::allowApprox() &&
                               (!Tn.compare(0, 7, "blocks/") || !Tn.compare(0, 17, "lmEncoder/blocks/")) &&
                               to8sm12::ready(lp16);
#else
      const bool prod8Bypass = false;
#endif
      Lp = (C == 256 && !prod8Bypass) ? ef2mx8::triPadLp(L, STREAM) : lp16;
#else
      Lp = (C == 256 && !keepLp16) ? tri8Pad120(lp16) : lp16;
#endif
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
#if LF_EF2_LD_PAD32_SM89
      const bool useLdPad32 = tpW && f8t::form() == f8t::TILES4 && PAIR16 &&
                              lp16 >= ef2triprod8h::MIN_NP && lp16 <= 32768 && !(lp16 & 15);
      const int ld89 = tpW ? ef2triprod8h::triPadLp(L) : Lp;
      if (tpW && !useLdPad32) Lp = ld89;
      else if (useLdPad32) Lp = lp16;
      const int ldAB = useLdPad32 ? ld89 : Lp;
#else
      if (tpW) Lp = ef2triprod8h::triPadLp(L);
      const int ldAB = Lp;
#endif
      plane = (size_t)Lp * Lp;
      const size_t planeA = (size_t)Lp * ldAB;
      F8* a = scratch<F8>("ftri.a8", planeA * C);
      F8* b = scratch<F8>("ftri.b8", planeA * C);
#else
      plane = (size_t)Lp * Lp;
      F8* a = scratch<F8>("ftri.a8", plane * C);
      F8* b = scratch<F8>("ftri.b8", plane * C);
#endif
      RectMap rm; rm.T = !outgoing;
      // ...and the output gate t2 e4m3 as well (an approximation: the sigmoid's argument to 3 mantissa bits; half the
      // bytes of the [rows, C] gate the input kernel writes and the output kernel reads)
      F8* t2q = scratch<F8>("ftri.t28", plane * C);
      TP* prod = scratch<TP>("ftri.prod", plane * C);
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
      const bool useTp8h = tpW && Lp >= ef2triprod8h::MIN_NP && Lp <= 32768 &&
                           !(Lp & 15) && !(ldAB & 15) && ldAB >= Lp && !(plane & 15) && !(planeA & 15) &&
                           !(((uintptr_t)a | (uintptr_t)b | (uintptr_t)prod) & 15);
      if (useTp8h) {
        f8t::Rect r;
        r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
        unsigned* ovfTriIn = nullptr;
#if LF_EF2_TRIIN8_H16 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
        if (f8t::form() == f8t::TILES4) ovfTriIn = ef2tr12::halfSumsOvf();
#endif
        CK(f8t::launchTriIn8_256(f8t::form(), PAIR16, ovfTriIn, pair, mask,
                                 F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"),
                                 tpW->wt, tpW->inv, a, b, t2q, L, Lp, planeA, r, STREAM
#if LF_EF2_LD_PAD32_SM89
                                 , ldAB
#endif
                                 ));
      } else {
#if LF_EF2_LD_PAD32_SM89
        if (ldAB != Lp) { fprintf(stderr, "ef2: split ldAB refused outside useTp8h\n"); lfExit(1); }
#endif
#endif
      // ...and the input kernel itself on e4m3 MMAs where the card has them (fp8tri.cuh: triIn256K's form, half its
      // fragments and stage bytes), the f16-MMA kernel where that form does not apply
#if defined(LF_EF2_MAIN_TU) && LF_TC5_EF2_TRI
      if (tc5ef2tri::runTriIn(true, Tn, pair, mask == tri90::ONES_MASK ? nullptr : mask,
                              F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"),
                              a, b, t2q, L, Lp, plane, rm.T, C)) {
        // handled by tc5ef2tri
      } else
#endif
      {
#if LF_EF2_MX8_SM12 && defined(LF_EF2_MAIN_TU)
        bool triInDone = false;
#if LF_EF2_TRIIN8_H16 && LF_EF2_TRANS12 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#if LF_EF2_MMA8H_SM89
        const bool haccTriIn = !ef2tr12::OVF_OFF && (ccOf() == 120 || ef2tr12::mma8hSm89Ok()) && lfmath::allowApprox();
#else
        const bool haccTriIn = !ef2tr12::OVF_OFF && ccOf() == 120 && lfmath::allowApprox();
#endif
#else
        const bool haccTriIn = false;
#endif
        if (!haccTriIn && f8t::applies(C) && f8t::form() == f8t::TILES4) {
          const auto& w = f8t::tiles8(Tn, C);
          triInDone = ef2mx8::launchTriIn8_256(PAIR16, pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"),
                                               w.wt, w.inv / f8t::XN_SCALE, a, b, t2q, L, Lp, plane,
                                               rm.i0, rm.J, rm.j0, rm.size, rm.T, rm.ab0, rm.ab1, STREAM);
          if (triInDone) CK(cudaGetLastError());
        }
        if (!triInDone && !f8t::triIn(Tn, pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), a, b, t2q, L, Lp, plane, rm, C))
          triIn256<F8, F8>(pair, mask, Tn, a, b, t2q, L, Lp, plane, rm);
#else
        if (!f8t::triIn(Tn, pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), a, b, t2q, L, Lp, plane, rm, C))
          triIn256<F8, F8>(pair, mask, Tn, a, b, t2q, L, Lp, plane, rm);
#endif
      }
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
      }
#endif
#if LF_EF2_PROD8_SM12 || LF_EF2_PROD8_SM89
      // sm_120 (and opt-in sm_89): recycled trunk/lmEncoder blocks only so 1-pass stages pay no calibration cost.
      // Reuses the mutually exclusive ftri.prod slot (2*plane*C >= plane*C bytes) to preserve roomFor OOM budgeting.
      const bool recycles = (!Tn.compare(0, 7, "blocks/") || !Tn.compare(0, 17, "lmEncoder/blocks/"));
      if (PAIR16 && C == 256 &&
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
          !useTp8h &&
#endif
          ((LF_EF2_PROD8_SM12 && ccOf() == 120 && lfmath::allowApprox()) ||
           (LF_EF2_PROD8_SM89 && ccOf() == 89 && approxAllowed(2))) &&
          recycles && to8sm12::ready(Lp)) {
        auto [useBf16Cal, sc, amaxP] = prodCalState().pick(Tn, 1.f, true);
        if (!useBf16Cal) {
          uint8_t* prod8 = reinterpret_cast<uint8_t*>(prod);
          if (outgoing) triContractTN8(Lp, plane, C, sc, a, b, prod8);
          else triContractTN8(Lp, plane, C, sc, b, a, prod8);
          to8sm12::run(prod8, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp, sc);
          return false;
        }
        if (outgoing) triContractTN(Lp, plane, C, 1.f, a, b, prod, true);
        else triContractTN(Lp, plane, C, 1.f, b, a, prod, true);
        if (amaxP) bf16AbsMaxK<<<256, 256, 0, STREAM>>>(prod, plane * C, amaxP);
        triangleOut<4, TP, F8, 32>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp);
        return false;
      }
#endif
      // (incoming P[i][j] = sum_k a[k][j] b[k][i]: with a', b' the transposed operands, sum_k b'[i][k] a'[j][k])
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
      bool triProd8hDone = false;
      if (useTp8h) {
#if LF_EF2_TRIPROD8H_PROD8_SM89
        const bool recyclesTp = (!Tn.compare(0, 7, "blocks/") || !Tn.compare(0, 17, "lmEncoder/blocks/"));
        if (recyclesTp && ef2TriProd8hProd8On() && to8sm12::ready(Lp)) {
          auto [useBf16Cal, sc, amaxP] = prodCalState().pick(Tn, 1.f, true);
          if (!useBf16Cal) {
            uint8_t* prod8 = reinterpret_cast<uint8_t*>(prod);
            if (!ef2triprod8h::launchProd8(outgoing ? a : b, outgoing ? b : a, prod8,
                                           Lp, ldAB, planeA, Lp, plane, C, sc, tpW->epi, tpOvf, STREAM)) {
              fprintf(stderr, "ef2: triProd8hSm89K<true> refused a lockstep pair\n"); lfExit(1);
            }
            ef2tr12::OVF_USED = true;
            CK(cudaGetLastError());
            to8sm12::run(prod8, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp, sc);
            return false;
          }
          if (!ef2triprod8h::launchProd(outgoing ? a : b, outgoing ? b : a, prod,
                                        Lp, ldAB, planeA, Lp, plane, C, 1.f, tpW->epi, tpOvf, STREAM)) {
            fprintf(stderr, "ef2: triProd8hSm89K refused a lockstep pair\n"); lfExit(1);
          }
          ef2tr12::OVF_USED = true;
          CK(cudaGetLastError());
          if (amaxP) bf16AbsMaxK<<<256, 256, 0, STREAM>>>(prod, plane * C, amaxP);
          triangleOut<4, TP, F8>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp);
          return false;
        }
#endif
        triProd8hDone = ef2triprod8h::launchProd(outgoing ? a : b, outgoing ? b : a, prod,
                                                 Lp, ldAB, planeA, Lp, plane, C, 1.f, tpW->epi, tpOvf, STREAM);
        if (!triProd8hDone) { fprintf(stderr, "ef2: triProd8hSm89K refused a lockstep pair\n"); lfExit(1); }
        ef2tr12::OVF_USED = true;
        CK(cudaGetLastError());
      }
      if (!triProd8hDone) {
#endif
#if LF_EF2_MX8_SM12 && defined(LF_EF2_MAIN_TU)
      if (ef2mx8::launchTriContract(Lp, Lp, plane, Lp, plane, C, 1.f, outgoing ? a : b, outgoing ? b : a, prod, STREAM)) {
        CK(cudaGetLastError());
      } else
#endif
      if (outgoing) triContractTN(Lp, plane, C, 1.f, a, b, prod, true);
      else triContractTN(Lp, plane, C, 1.f, b, a, prod, true);
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
      }
#endif
      // (the output kernel's weight stages 32 columns wide on sm_12x - half the stage barriers for twice the stage bytes,
      // two 44 KB blocks an SM where the 16-column form's 37 KB fit two as well: on a Colab RTX PRO 6000 the kernel 159 ->
      // 152 ms of a 783-token fold, the fold 684 -> 674; 8-warp blocks lost, 167. dev/ef2.md)
#if LF_EF2_TRIOUT89 && defined(LF_EF2_MAIN_TU)
      if (ef2triout89::run(Tn, prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), t2q, pair, L, Lp, C))
        return false;
#endif
#if defined(LF_EF2_MAIN_TU) && LF_TC5_EF2_TRI
      if (tc5ef2tri::runTriOut(true, Tn, prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp, C))
        return false;
#endif
      if (ccMajor() == 12) triangleOut<4, TP, F8, 32>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp);
      else triangleOut<4, TP, F8>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2q, pair, L, Lp);
      return false;
    }
  }
  TA *a, *b;
  bool done = false, transposed = false;
  if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
    // an H100/H200 from 64 tokens: the input and output kernels on wgmma, a and b in one allocation (triin90.cuh, pair90.cuh)
    if (C == tri90::CZ && tri90::use(L)) {
      a = scratch<TA>("ftri.ab90", 2 * plane * C); b = a + plane * C;
      // (a bf16 pair: the gate in the output kernel, no t2 - and on padded planes the incoming direction read transposed, so both directions
      //  contract in cuBLAS's faster form: 3,000 tokens at 1,410 MHz 2,406 -> 2,367 ms of incoming contractions)
      transposed = PAIR16 && Lp != L && !outgoing;
      tri90::triIn(pair, mask == tri90::ONES_MASK ? nullptr : mask, Tn, a, PAIR16 ? nullptr : t2, L, Lp, transposed, false, 0, 16.f, PAIR16 ? (L + 7) / 8 * 8 : 0);
      done = true;
    }
  }
  if (!done) {
    a = scratch<TA>("ftri.a", plane * C); b = scratch<TA>("ftri.b", plane * C);
#if defined(LF_EF2_MAIN_TU) && LF_TC5_EF2_TRI
    if constexpr (std::is_same_v<TA, __nv_bfloat16> && std::is_same_v<TP, __nv_bfloat16>) {
      if (!tc5ef2tri::runTriIn(false, Tn, pair, mask == tri90::ONES_MASK ? nullptr : mask,
                               F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"),
                               a, b, t2, L, Lp, plane, false, C))
        triIn256<TA>(pair, mask, Tn, a, b, t2, L, Lp, plane);
    } else
#endif
    triIn256<TA>(pair, mask, Tn, a, b, t2, L, Lp, plane);
  }
  TP* prod = scratch<TP>("ftri.prod", plane * C);
  if constexpr (std::is_same_v<TA, __nv_bfloat16>) {   // af3's contraction, a cached plan at every size
    // (our incoming product is P[i][j] = sum_k b[k][i] a[k][j]: on transposed planes that is the outgoing form with a and b exchanged)
    if (done && Lp != L) {
      // the Hopper path's padded planes: the product over the tokens alone (m = n = k = L to 8: cuBLAS's Hopper kernels want 8-element
      // multiples; the rows still Lp apart, so aligned) - the padded rows and columns of the product are left as they were, and the output
      // kernel reads them for tokens it does not store. 3,000 tokens at 1,410 MHz: 4,747 -> 4,709 ms of a fold's contractions
      const TA *A = transposed ? b : a, *B = transposed ? a : b;
      const int Le = (L + 7) / 8 * 8;
      if (outgoing || transposed) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, Le, Le, Le, 1.f, B, Lp, plane, A, Lp, plane, prod, Lp, plane, C);
      else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, Le, Le, Le, 1.f, A, Lp, plane, B, Lp, plane, prod, Lp, plane, C);
    } else {
      triContractBf16(outgoing, Lp, plane, C, 1.f, a, b, prod, true);
    }
  } else {
  const float one = 1.f, zero = 0.f;
  if (outgoing)
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, Lp, Lp, Lp, &one, b, ta, Lp, plane, a, ta, Lp,
                                  plane, &zero, prod, tp, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  else
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, Lp, Lp, Lp, &one, a, ta, Lp, plane, b, ta, Lp,
                                  plane, &zero, prod, tp, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  if constexpr (std::is_same_v<TP, __nv_bfloat16>) {
    if (done) {
      if (PAIR16) {
        if (!fuse.empty() && tri90::triOutTrans16(prod, pair, L, Lp, Tn, fuse)) return true;
        tri90::triOutGated(prod, pair, L, Lp, Tn);
      }
      else tri90::triOut(prod, t2, pair, L, Lp, Tn);
      return false;
    }
  }
#if defined(LF_EF2_MAIN_TU) && LF_TC5_EF2_TRI
  if constexpr (std::is_same_v<TP, __nv_bfloat16>) {
    if (tc5ef2tri::runTriOut(false, Tn, prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp, C))
      return false;
  }
#endif
  triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp);
  return false;
}
inline bool bf16Mma() {          // bf16 MMA: Ampere on (a T4's contraction stays f16 into f32)
  static int major = ccMajor();
  return major >= 8;
}
LF_ONCE_EF2T bool triangle256(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing,
                        const std::string& fuse, bool keepLp16)
#if LF_BODY_EF2T
{
  if (bf16Mma()) return triangle256As<__nv_bfloat16, __nv_bfloat16>(pair, mask, L, C, Tn, outgoing, CUDA_R_16BF, CUDA_R_16BF, fuse, keepLp16);
  return triangle256As<half, float>(pair, mask, L, C, Tn, outgoing, CUDA_R_16F, CUDA_R_32F, fuse, keepLp16);
}
#else
;
#endif
#include "transf8.cuh"
// pair (bf16) += x (f32), four elements a thread: a T4's down projection, f32 a chunk of rows, into its 16-bit pair
__global__ void addIntoBf16K(const float4* __restrict__ x, uint2* __restrict__ pair, size_t n4)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v = x[i];
  uint2 u = pair[i];
  __nv_bfloat162* h0 = reinterpret_cast<__nv_bfloat162*>(&u.x); __nv_bfloat162* h1 = reinterpret_cast<__nv_bfloat162*>(&u.y);
  const float2 a = __bfloat1622float2(*h0), b = __bfloat1622float2(*h1);
  *h0 = __floats2bfloat162_rn(a.x + v.x, a.y + v.y);
  *h1 = __floats2bfloat162_rn(b.x + v.z, b.y + v.w);
  pair[i] = u;
}
#else
;
#endif
#ifndef LF_EF2_UP2
#define LF_EF2_UP2 1      // (build.sh ef2 --define=LF_EF2_UP2=0: the 8-warp widening on an A100 too)
#endif

#if LF_EF2_UP2
// Four lanes each hold two values from each of four tiles. Transpose the
// four words so each lane can write eight consecutive BF16 values.
__device__ __forceinline__ void ef2Transpose4(uint32_t (&w)[4], int lane) {
  const bool o1 = lane & 1, o2 = lane & 2;
  uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}

// Specialize transitionUpK for the SM80 BF16 trunk. Two tiles per warp
// reuse the weight fragments and keep the original 128 rows per block.
__global__ void __launch_bounds__(128, 2)
ef2TransitionUp2K(const float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, __nv_bfloat16* __restrict__ gated, size_t rows, int I)
#if LF_OWN(0)
{
  constexpr int C = 256, WARPS = 4, MT = 2, NC = 32, KS = C / 16, LDX = C + 8;
  constexpr int RW = 16 * MT, R = RW * WARPS, STAGE = 2 * C * NC * sizeof(half);
  constexpr int NTH = WARPS * 32;
  auto sw = [](int k, int c) { return stageSw<NC>(k, c); };
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;
  unsigned char* stages = smem;
  auto Wa = [&](int s) { return (half*)(stages + s * STAGE); };
  auto Wb = [&](int s) { return Wa(s) + C * NC; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  int chunks = I / NC;
  constexpr int ITER = (C * (NC / 8) + NTH - 1) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0_ = ((int)threadIdx.x % (NC / 8)) * 8, sw0 = sw(k0, c0_);
  auto stage = [&](int j, int st, auto&& op) {
    half *a = Wa(st) + sw0, *b = Wb(st) + sw0;
    const half* base = W1t + ((size_t)(j * NC / 32) * C + k0) * 32 + (j * NC) % 32 + c0_;   // (32-column tiles)
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      const half* src = base + (size_t)it * (NTH / (NC / 8)) * 32;
      int off = it * (NTH / (NC / 8)) * NC;
      op(2 * it, a + off, src);
      op(2 * it + 1, b + off, src + (size_t)C * I);
    }
  };
  auto issue = [&](int j, int st) { stage(j, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
  uint32_t xa[MT][KS][4];
  lnRowsToShared<C, R, WARPS, __nv_bfloat16>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[m][ks], Xs + (warp * RW + m * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  __syncthreads();                    // every warp has its fragments: the stages may overwrite the rows
  issue(0, 0);
  for (int j = 0; j < chunks; ++j) {
    int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const half *a = Wa(st), *b = Wb(st);
    float ha[MT][NC / 8][4] = {}, hb[MT][NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        uint32_t fa[4], fb[4];
        int k = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), c = n2 * 16 + (lane >> 4) * 8;
        ldsm4t(fa, a + sw(k, c));
        ldsm4t(fb, b + sw(k, c));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma16816(ha[m][2 * n2], xa[m][ks], fa[0], fa[1]); mma16816(ha[m][2 * n2 + 1], xa[m][ks], fa[2], fa[3]);
          mma16816(hb[m][2 * n2], xa[m][ks], fb[0], fb[1]); mma16816(hb[m][2 * n2 + 1], xa[m][ks], fb[2], fb[3]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      size_t r0 = row0 + warp * RW + m * 16 + g, r1 = r0 + 8;
      uint32_t w0[4], w1[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        auto gate = [&](int e) { float v = ha[m][nt][e]; return v * sigmH(v) * hb[m][nt][e]; };
        __nv_bfloat162 p = __floats2bfloat162_rn(gate(0), gate(1)), q = __floats2bfloat162_rn(gate(2), gate(3));
        w0[nt] = *reinterpret_cast<uint32_t*>(&p); w1[nt] = *reinterpret_cast<uint32_t*>(&q);
      }
      ef2Transpose4(w0, lane); ef2Transpose4(w1, lane);
      int c = j * NC + tig * 8;
      if (r0 < rows) *reinterpret_cast<uint4*>(gated + r0 * I + c) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
      if (r1 < rows) *reinterpret_cast<uint4*>(gated + r1 * I + c) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
    }
  }
}
#else
;
#endif
#endif
#include "transi8.cuh"
#if defined(LF_EF2_MAIN_TU) && (!defined(LF_TC5_EF2_TRANS) || LF_TC5_EF2_TRANS)
#include "tc5ef2trhost.cuh"
#endif
#ifndef LF_EF2_GLU256_80
#define LF_EF2_GLU256_80 1
#endif
#if LF_EF2_GLU256_80 && defined(LF_EF2_MAIN_TU) && !LF_PAIR_FP16
#include "../../af3/src/glu256_80.h"
#if LF_GLU256_80
namespace ef2Glu256 {
#ifdef LF_EF2_TEST_COUNTERS
inline LF_TLS size_t gGluLaunchCount = 0;
inline LF_TLS size_t gGluPackAllocCount = 0;
inline LF_TLS size_t gTransMidLastChunkM = 0;
inline LF_TLS bool gGluForceOom = false;
#endif
inline bool ensureReady() {
  static LF_TLS int cachedDev = -1, state = -1;
  // A100 keeps its ef2TransitionUp2K + cuBLAS path (faster on 164 KB SMEM).
  if (ccOf() == 80) return false;
  int dev = -1;
  CK(cudaGetDevice(&dev));
  if (dev != cachedDev || state < 0) {
    if (capturingNow()) return false;
    CK(cudaGetLastError());  // never let glu256_80::ready() consume an earlier launch error
    state = glu256_80::ready() ? 1 : 0;
    cachedDev = dev;
  }
  return state > 0;
}

struct Entry {
  uint16_t* pk = nullptr;
  const half* w1 = nullptr;
  const glu256_80::OutW* w2 = nullptr;
  int I = 0;
};

inline const uint16_t* packed(const std::string& Tn, int I) {
  static LF_TLS std::map<std::string, Entry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.pk) CK(lfFree(kv.second.pk));
      }
      cache.clear();
    });
    hooked = true;
  }
  if (capturingNow()) {
    auto it = cache.find(Tn);
    return (it != cache.end() && it->second.I == I) ? it->second.pk : nullptr;
  }
  const half* w1 = Fh(Tn + "transition1");
  const glu256_80::OutW* w2 = Wbf("f/" + Tn + "transition2");
  if (!w1 || !w2) return nullptr;
  auto it = cache.find(Tn);
  if (it != cache.end() && it->second.w1 == w1 && it->second.w2 == w2 && it->second.I == I)
    return it->second.pk;
  if (it != cache.end()) {
    if (it->second.pk) CK(lfFree(it->second.pk));
    cache.erase(it);
  }
  CK(cudaGetLastError());  // surface any earlier launch error before optional OOM-tolerant allocation
  uint16_t* pk = nullptr;
#ifdef LF_EF2_TEST_COUNTERS
  ++gGluPackAllocCount;
  const cudaError_t err = gGluForceOom ? cudaErrorMemoryAllocation : keptMalloc(&pk, glu256_80::packedBytes(I));
#else
  const cudaError_t err = keptMalloc(&pk, glu256_80::packedBytes(I));
#endif
  if (err == cudaErrorMemoryAllocation) {
    // Only clear a sticky OOM produced by keptMalloc; never discard an unrelated error.
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
    // Cache OOM as a persistent miss until FORGET_HOOKS so passes do not flip arithmetic mid-fold.
    cache[Tn] = Entry{nullptr, w1, w2, I};
    return nullptr;
  }
  CK(err);
  glu256_80::pack(w1, w2, pk, I, STREAM);
  CK(cudaGetLastError());
  cache[Tn] = Entry{pk, w1, w2, I};
  return pk;
}

inline bool run(float* pair, size_t P, int C, int I, const std::string& Tn) {
  if (!FAST || !PAIR16 || fp8Tensor() || hopperKernels() || !bf16Kernels()) return false;
  if (C != 256 || I < 16 || (I & 15) != 0 || P < 1024u || !pair || ((uintptr_t)pair & 15u) != 0) return false;
  if (!ensureReady()) return false;
  const std::string n1 = "f/" + Tn + "transition1", n2 = "f/" + Tn + "transition2";
  const std::string ns = "f/" + Tn + "inputLayerNormScale", no = "f/" + Tn + "inputLayerNormOffset";
  if (!hasW(n1) || !hasW(n2) || !hasW(ns) || !hasW(no)) return false;
  if (lenW(n1) != (size_t)512u * (size_t)I || lenW(n2) != (size_t)I * 256u ||
      lenW(ns) != 256u || lenW(no) != 256u) return false;
  const float* sc = F(Tn + "inputLayerNormScale");
  const float* of = F(Tn + "inputLayerNormOffset");
  if (!sc || !of || (((uintptr_t)sc | (uintptr_t)of) & 15u) != 0) return false;
  const uint16_t* pk = packed(Tn, I);
  if (!pk) return false;
  if (!glu256_80::launch(pair, pair, sc, of, pk, P, I, STREAM)) return false;
  CK(cudaGetLastError());
#ifdef LF_EF2_TEST_COUNTERS
  ++gGluLaunchCount;
#endif
  return true;
}
}  // namespace ef2Glu256
#endif
#endif
#ifndef LF_EF2_TF8_H16
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define LF_EF2_TF8_H16 1
#else
#define LF_EF2_TF8_H16 0
#endif
#endif
// GPU-side absmax and FP8 weight quantization/packing for transition256 (mid && fp8Tensor()):
// eliminates per-block synchronous D2H/CPU/H2D weight quantization stalls while remaining bit-exact.
// Requires blockDim.x to be a positive multiple of 32 (up to 1024).
__global__ void ef2AbsMaxF32K(const float* __restrict__ x, size_t n, unsigned* __restrict__ out)
#if LF_OWN(0)
{
  unsigned mx = 0u;
  const size_t tid0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  if ((n & 3) == 0 && (((uintptr_t)x & 15) == 0)) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const size_t n4 = n >> 2;
    for (size_t i = tid0; i < n4; i += stride) {
      uint4 v = __ldg(x4 + i);
      mx = max(mx, v.x & 0x7fffffffu);
      mx = max(mx, v.y & 0x7fffffffu);
      mx = max(mx, v.z & 0x7fffffffu);
      mx = max(mx, v.w & 0x7fffffffu);
    }
  } else {
    for (size_t i = tid0; i < n; i += stride) {
      mx = max(mx, __float_as_uint(__ldg(x + i)) & 0x7fffffffu);
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nWarps = blockDim.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ unsigned sm[32];
  if (lane == 0) sm[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    unsigned v = lane < nWarps ? sm[lane] : 0u;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0 && v != 0u) atomicMax(out, v);
  }
}
#else
;
#endif

// Requires blockDim.x to be a positive multiple of 32 (up to 1024).
__global__ void ef2AbsMaxHalfK(const half* __restrict__ x, size_t n, unsigned* __restrict__ out)
#if LF_OWN(0)
{
  unsigned mx = 0u;
  const size_t tid0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  if ((n & 7) == 0 && (((uintptr_t)x & 15) == 0)) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const size_t n8 = n >> 3;
    for (size_t i = tid0; i < n8; i += stride) {
      uint4 u = __ldg(x8 + i);
      unsigned w[4] = {u.x, u.y, u.z, u.w};
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        mx = max(mx, w[k] & 0x7fffu);
        mx = max(mx, (w[k] >> 16) & 0x7fffu);
      }
    }
  } else {
    for (size_t i = tid0; i < n; i += stride) {
      mx = max(mx, (unsigned)(__half_as_ushort(__ldg(x + i)) & 0x7fffu));
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nWarps = blockDim.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ unsigned sm[32];
  if (lane == 0) sm[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    unsigned v = lane < nWarps ? sm[lane] : 0u;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0 && v != 0u) {
      const unsigned fbits = (v >= 0x7c00u)
          ? (v == 0x7c00u ? 0x7f800000u : 0x7fc00000u)
          : __float_as_uint(__half2float(__ushort_as_half((unsigned short)v)));
      atomicMax(out, fbits);
    }
  }
}
#else
;
#endif

// NAEV95 (colabfold-agents#54#issuecomment-8222362722): 448.f / amax overflows to +Inf for
// 0 < amax <= 0x1.cp-120f (448 * 2^-128), turning 0 * (+Inf) into NaN (0x7f) and nonzero
// weights into +/-Inf (saturated by __nv_fp8_e4m3 SATFINITE to finite +/-448, with invS=0).
// Avoid the division in that tiny range by returning FLT_MAX (|w * FLT_MAX| <= 448.f,
// invS = 1.f / FLT_MAX finite). Propagate non-finite amax (NaN, +/-Inf, or finite W1
// overflowing half to +/-Inf) as qNaN so both packed E4M3 weights (0x7f) and invS (1.f / sc)
// become NaN instead of saturating to finite +/-448 with a finite scale.
inline float ef2QuantScale(float amax) {
  if (!std::isfinite(amax)) return std::numeric_limits<float>::quiet_NaN();
  if (!(amax > 0.f)) return 1.f;
  if (amax <= 0x1.cp-120f) return std::numeric_limits<float>::max();
  return 448.f / amax;
}

// Coalesced 32x32 SMEM transpose + FP8 e4m3 quantize: w2[I][C] (f32) -> t[C][I] (e4m3).
// Requires blockDim == dim3(32, 8).
__global__ void __launch_bounds__(256)
ef2QuantTransposeF32ToF8K(const float* __restrict__ w2, __nv_fp8_e4m3* __restrict__ t,
                          int I, int C, float sc)
#if LF_OWN(0)
{
  __shared__ unsigned char tile[32][33];
  const int c0 = blockIdx.x * 32, i0 = blockIdx.y * 32;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int cIn = c0 + tx;
  #pragma unroll
  for (int dy = ty; dy < 32; dy += 8) {
    const int i = i0 + dy;
    unsigned char b = 0;
    if (i < I && cIn < C) b = __nv_fp8_e4m3(__ldg(w2 + (size_t)i * C + cIn) * sc).__x;
    tile[dy][tx] = b;
  }
  __syncthreads();
  const int iOut = i0 + tx;
  #pragma unroll
  for (int dy = ty; dy < 32; dy += 8) {
    const int c = c0 + dy;
    if (c < C && iOut < I) t[(size_t)c * I + iOut].__x = tile[tx][dy];
  }
}
#else
;
#endif

// Coalesced 32x32 SMEM transpose + FP8 e4m3 quantize for tf8::transitionUpF8K:
// w1h[C][2*I] (f16) -> q[I/NC][2][NC][C] (e4m3), matching the exact chunk layout (NC == 32).
// Requires blockDim == dim3(32, 8) and I % tf8::NC == 0.
__global__ void __launch_bounds__(256)
ef2QuantPackW1ToF8K(const half* __restrict__ w1h, __nv_fp8_e4m3* __restrict__ q,
                    int C, int I, float sc)
#if LF_OWN(0)
{
  static_assert(tf8::NC == 32, "ef2QuantPackW1ToF8K tiles by NC == 32");
  __shared__ unsigned char tile[32][33];
  const int jh = blockIdx.x, j = jh >> 1, h = jh & 1;
  const int k0 = blockIdx.y * 32;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const size_t colBase = (size_t)h * I + (size_t)j * tf8::NC + tx;
  #pragma unroll
  for (int dk = ty; dk < 32; dk += 8) {
    const int k = k0 + dk;
    unsigned char b = 0;
    if (k < C) b = __nv_fp8_e4m3(__half2float(__ldg(w1h + (size_t)k * 2 * I + colBase)) * sc).__x;
    tile[dk][tx] = b;
  }
  __syncthreads();
  const int kOut = k0 + tx;
  if (kOut < C) {
    const size_t dstBase = (size_t)jh * tf8::NC * C + kOut;
    #pragma unroll
    for (int dn = ty; dn < 32; dn += 8) {
      q[dstBase + (size_t)dn * C].__x = tile[tx][dn];
    }
  }
}
#else
;
#endif

LF_ONCE_EF2T void transition256(float* pair, size_t P, int C, const std::string& Tn)
#if LF_BODY_EF2T
{
  CK(cudaGetLastError());  // surface any pending launch error before optional readiness probes
  int I = (int)dimOf("f/" + Tn + "transition2", 0);
  // an H100/H200 from 64 x 64 rows: the whole transition in one kernel, its hidden rows never written (pair90.cuh)
  if (C == tri90::CZ && tri90::useTrans(P, I)) { tri90::transition(pair, P, Tn, true, nullptr, tri90::TI, ef2SwScale(Tn)); return; }
#if LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
  if (ef2tr12::run(pair, P, C, I, Tn)) return;
#endif
#if LF_EF2_TRANS89_PC && defined(LF_EF2_MAIN_TU)
  if (ef2tr89pc::run(pair, P, C, I, Tn)) return;
#endif
#if LF_TC5_EF2_TRANS && defined(LF_EF2_MAIN_TU)
  if (tc5ef2tr::run(pair, P, C, I, Tn)) return;
#endif
  // whole waves of transitionUpK within ~64 MB of widened rows (see transitionUpWaveRows) - or 1 GB where the card
  // has the room: fewer, larger down-projection GEMMs, which cuBLAS runs on a faster kernel past ~100k rows. The
  // trunk at 988 tokens 2556 -> 2485 ms (-2.8%), at 494 601 -> 598, at 261 194 -> 193, byte-identical on all three
  const size_t budget = roomFor((size_t)1 << 30, {"ftr.g", "ftr.gbf"}) ? (size_t)1 << 30 : (size_t)64 << 20;
  // tf8 and ti8f consume their own W1 packs. Prepare the half tiles only for a path that reads them,
  // once before its row loop even when they live in scratch.
  auto tiledW1 = [&]() -> const half* {
    static std::map<std::string, half*> w1tCache;
    static const bool w1tHook = (FORGET_HOOKS.push_back([] { w1tCache.clear(); }), true);
    (void)w1tHook;
    auto it = w1tCache.find(Tn);
    if (it != w1tCache.end()) return it->second;
    const bool keep = roomFor((size_t)512 << 20);
    const size_t count = (size_t)2 * C * I;
    half* tiles = keep ? wpool<half>(count) : scratch<half>("ftr.w1t", count);
    tileTransitionUp(Fh(Tn + "transition1"), C, I, tiles);
    if (keep) w1tCache[Tn] = tiles;
    return tiles;
  };
  if (!fused256Big()) {            // a T4: the 16-warp form, its rows normed in rounds (byte-identical)
    const half* w1t = tiledW1();
    constexpr int WU = 16, R = 16 * WU;
    constexpr size_t smem = transitionUpSmem<256, WU, 16, 8>();
    size_t chunk = transitionUpChunkRows<256, WU, 16, 8>(smem, budget / (2 * (size_t)I));
    half* g = scratch<half>("ftr.g", std::min(P, chunk) * I);
    if (PAIR16) {
      // (the pair bf16 on a card with no bf16 tensor instructions: the up kernel reads it as such, the down
      //  projection is f16 into an f32 chunk of rows, added into the pair - one rounding to bf16, as the bf16 GEMM's)
      using B16 = __nv_bfloat16;
      float* o = scratch<float>("ftr.o32", std::min(P, chunk) * C);
      static bool attr16 = false;
      if (!attr16) { smemAttr((transitionUpK<256, WU, 16, 8, B16>), (int)smem); attr16 = true; }
      for (size_t r0 = 0; r0 < P; r0 += chunk) {
        size_t r = std::min(chunk, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        transitionUpK<256, WU, 16, 8, B16><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
        ltGemm(g, Fh(Tn + "transition2"), o, false, r, I, C, nullptr, false, 0.f);
        addIntoBf16K<<<blocks(r * C / 4), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(o), reinterpret_cast<uint2*>(rows), r * C / 4);
      }
      return;
    }
    static bool attr = false;
    if (!attr) { smemAttr((transitionUpK<256, WU, 16, 8>), (int)smem); attr = true; }
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      transitionUpK<256, WU, 16, 8><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
        pair + r0 * C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
      ltGemm(g, Fh(Tn + "transition2"), pair + r0 * C, false, r, I, C, nullptr, false, 1.f);
    }
    return;
  }
  size_t chunk = transitionUpChunkRows<256, 8>(transitionUpSmem<256, 8>(), budget / (2 * (size_t)I));
  if (PAIR16) {
    // a bf16 pair: the gated rows in bf16 and the second GEMM bf16 throughout, accumulating straight into the pair
    using B16 = __nv_bfloat16;
    constexpr int WU = 8, R = 16 * WU;
    constexpr size_t smem = transitionUpSmem<256, WU>();
    // A card whose multiprocessor holds ONE block of the 8-warp form (67.6 KB: a GB10's ~99 KB an SM, where an A100's
    // 164 KB holds two) takes the mid form - the same 8 warps with 16-column stages and the rows normed in four
    // rounds, 33 KB held to 128 registers so two blocks an SM run. Every form sums in the same order (byte-identical).
    static const bool mid = [] {
      int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      return (size_t)perSm < 2 * (transitionUpSmem<256, 8>() + 1024);
    }();
    // ...and on a card with FP8 tensor instructions (fp8Tensor: a GB10) the gated rows written e4m3 and the second GEMM in
    // FP8 (fp8GemmTN, accumulating into the bf16 pair): half the bytes of the [rows, I] rows both ways - the GEMM and the
    // widening are memory-bound there. W2 is held e4m3 transposed (the TN layout an FP8 GEMM takes) at a per-tensor scale
    // (448 / max|W2|: its ~0.04 weights would otherwise sit in e4m3's subnormals), undone by alpha; the gated rows unscaled,
    // as the triangle's FP8 operands are.
    if (mid && fp8Tensor()) {
      using F8 = __nv_fp8_e4m3;
      const bool useTF8 = tf8::BUILT && C == tf8::C && I % tf8::NC == 0;
      const half* w1t = useTF8 ? nullptr : tiledW1();
      struct W8 { const F8* w; float alpha; };
      static LF_TLS std::map<std::string, W8> w8Cache;
      static LF_TLS bool w8Hooked = false;
      if (!w8Hooked) { FORGET_HOOKS.push_back([] { w8Cache.clear(); }); w8Hooked = true; }
      struct W1q { const F8* w; float invS; };
      static LF_TLS std::map<std::string, W1q> w1qCache;
      static LF_TLS bool w1qHooked = false;
      if (!w1qHooked) { FORGET_HOOKS.push_back([] { w1qCache.clear(); }); w1qHooked = true; }
      auto wit = w8Cache.find(Tn);
      auto qit = useTF8 ? w1qCache.find(Tn) : w1qCache.end();
      const bool needW8 = (wit == w8Cache.end());
      const bool needW1q = useTF8 && (qit == w1qCache.end());
      if (needW8 || needW1q) {
        const float* w2Dev = needW8 ? F(Tn + "transition2") : nullptr;
        const half* w1hDev = needW1q ? Fh(Tn + "transition1") : nullptr;
        unsigned* dAmax = scratch<unsigned>("ftr.wamax", 2);
        CK(cudaMemsetAsync(dAmax, 0, 2 * sizeof(unsigned), STREAM));
        if (needW8 && I > 0 && C > 0) {
          const size_t n2 = (size_t)I * C;
          const size_t nt = ((n2 & 3) == 0 && (((uintptr_t)w2Dev & 15) == 0)) ? (n2 >> 2) : n2;
          ef2AbsMaxF32K<<<std::max(1u, std::min<unsigned>(blocks(nt), 1024u)), 256, 0, STREAM>>>(w2Dev, n2, dAmax);
        }
        if (needW1q && I > 0 && C > 0) {
          const size_t n1 = (size_t)C * 2 * I;
          const size_t nt = ((n1 & 7) == 0 && (((uintptr_t)w1hDev & 15) == 0)) ? (n1 >> 3) : n1;
          ef2AbsMaxHalfK<<<std::max(1u, std::min<unsigned>(blocks(nt), 1024u)), 256, 0, STREAM>>>(w1hDev, n1, dAmax + 1);
        }
        unsigned hBits[2] = {0, 0};
        CK(cudaMemcpyAsync(hBits, dAmax, 2 * sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
        CK(cudaStreamSynchronize(STREAM));
        if (needW8) {
          float amax = 0.f; memcpy(&amax, &hBits[0], 4);
          const float sc = ef2QuantScale(amax);
          F8* d = wpool<F8>((size_t)C * I);
          if (I > 0 && C > 0) {
            ef2QuantTransposeF32ToF8K<<<dim3((unsigned)((C + 31) / 32), (unsigned)((I + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
                w2Dev, d, I, C, sc);
          }
          wit = w8Cache.emplace(Tn, W8{d, 1.f / sc}).first;
        }
        if (needW1q) {
          float amax = 0.f; memcpy(&amax, &hBits[1], 4);
          const float sc = ef2QuantScale(amax);
          F8* d = wpool<F8>((size_t)C * 2 * I);
          if (I > 0 && C > 0) {
            ef2QuantPackW1ToF8K<<<dim3((unsigned)((I / tf8::NC) * 2), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
                w1hDev, d, C, I, sc);
          }
          qit = w1qCache.emplace(Tn, W1q{d, 1.f / sc}).first;
        }
      }
#if LF_EF2_TRANS12_BM128 && defined(LF_EF2_MAIN_TU)
      bool bm128H16 = false;
#if LF_EF2_TF8_H16 && LF_EF2_TRANS12 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
      bm128H16 = (!ef2tr12::OVF_OFF && lfmath::allowApprox() && (ccOf() == 120 || ef2tr12::mma8hSm89Ok()));
#endif
      if (useTF8 && !bm128H16 &&
          ef2tr12bm128::runExact(pair, P, C, I, Tn, qit->second.w, qit->second.invS, wit->second.w, wit->second.alpha)) {
        return;
      }
#endif
      constexpr size_t smemM = transitionUpSmem<256, WU, 16, 4>();
      size_t chunkM = transitionUpChunkRows<256, WU, 16, 4>(smemM, budget / (2 * (size_t)I));
      F8* gm = scratch<F8>("ftr.g8", std::min(P, chunkM) * I);
      static bool attrF = false;
      if (!attrF) { smemAttr((transitionUpK<256, WU, 16, 4, B16, F8, 2>), (int)smemM); attrF = true; }
      W1q w1q = useTF8 ? qit->second : W1q{nullptr, 1.f};
      for (size_t r0 = 0; r0 < P; r0 += chunkM) {
        size_t r = std::min(chunkM, P - r0);
        B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
        if (useTF8) {
#if LF_EF2_TF8_H16 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
          if (unsigned* ovf = ef2tr12::halfSumsOvf())
            tf8::transitionUpF8HalfK<B16><<<(unsigned)((r + tf8::R - 1) / tf8::R), 32 * tf8::WARPS, tf8::smem(), STREAM>>>(
              reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1q.w, w1q.invS / tf8::XN_SCALE_H, gm, r, I, ovf);
          else
#endif
#if LF_EF2_MX8_SM12 && defined(LF_EF2_MAIN_TU)
          if (ef2mx8::launchTransitionUpF8(reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"),
                                           w1q.w, w1q.invS, gm, r, I, STREAM)) {
            CK(cudaGetLastError());
          } else
#endif
            tf8::transitionUpF8K<B16, false><<<(unsigned)((r + tf8::R - 1) / tf8::R), 32 * tf8::WARPS, tf8::smem(), STREAM>>>(
              reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1q.w, w1q.invS, gm, r, I);
        }
        else
        transitionUpK<256, WU, 16, 4, B16, F8, 2><<<(unsigned)((r + R - 1) / R), 32 * WU, smemM, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, gm, r, I);
        fp8GemmTN(C, (int)r, I, wit->second.alpha, wit->second.w, I, 0, gm, I, 0, rows, C, 0, 1, CUDA_R_16BF, 1.f);
      }
      return;
    }
    if (mid) {
#if LF_GLU256_80 && LF_EF2_GLU256_80 && defined(LF_EF2_MAIN_TU) && !LF_PAIR_FP16
      if (ef2Glu256::run(pair, P, C, I, Tn)) return;
#endif
      const half* w1t = tiledW1();
      constexpr size_t smemM = transitionUpSmem<256, WU, 16, 4>();
      size_t chunkM = transitionUpChunkRows<256, WU, 16, 4>(smemM, budget / (2 * (size_t)I));
#if defined(LF_EF2_TEST_COUNTERS) && LF_GLU256_80 && LF_EF2_GLU256_80 && defined(LF_EF2_MAIN_TU) && !LF_PAIR_FP16
      ef2Glu256::gTransMidLastChunkM = chunkM;
#endif
      B16* gm = scratch<B16>("ftr.gbf", std::min(P, chunkM) * I);
      static bool attrM = false;
      if (!attrM) { smemAttr((transitionUpK<256, WU, 16, 4, B16, B16, 2>), (int)smemM); attrM = true; }
      const float* scM = F(Tn + "inputLayerNormScale");
      const float* ofM = F(Tn + "inputLayerNormOffset");
      const bool pairMis = (((uintptr_t)pair) & 15u) != 0;
      const bool scMis = (((uintptr_t)scM) & 15u) != 0;
      const bool ofMis = (((uintptr_t)ofM) & 15u) != 0;
      if (scMis) {
        float* tmp = scratch<float>("ftr.asc", C);
        CK(cudaMemcpyAsync(tmp, scM, (size_t)C * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
        scM = tmp;
      }
      if (ofMis) {
        float* tmp = scratch<float>("ftr.aof", C);
        CK(cudaMemcpyAsync(tmp, ofM, (size_t)C * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
        ofM = tmp;
      }
      B16* alignedRows = pairMis ? scratch<B16>("ftr.ap", std::min(P, chunkM) * C) : nullptr;
      const float oneM = 1.f;
      for (size_t r0 = 0; r0 < P; r0 += chunkM) {
        size_t r = std::min(chunkM, P - r0);
        B16* dstRows = reinterpret_cast<B16*>(pair) + r0 * C;
        B16* rows = dstRows;
        if (pairMis) {
          CK(cudaMemcpyAsync(alignedRows, dstRows, r * C * sizeof(B16), cudaMemcpyDeviceToDevice, STREAM));
          rows = alignedRows;
        }
        transitionUpK<256, WU, 16, 4, B16, B16, 2><<<(unsigned)((r + R - 1) / R), 32 * WU, smemM, STREAM>>>(
          reinterpret_cast<float*>(rows), scM, ofM, w1t, gm, r, I);
        const __nv_bfloat16* w2 = Wbf("f/" + Tn + "transition2");
        CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)r, I, &oneM, w2, CUDA_R_16BF, C, gm,
                        CUDA_R_16BF, I, &oneM, rows, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (pairMis) {
          CK(cudaMemcpyAsync(dstRows, alignedRows, r * C * sizeof(B16), cudaMemcpyDeviceToDevice, STREAM));
        }
      }
      return;
    }
    // --fp8 on an Ampere card (int8Fast): the whole transition in one kernel on the INT8 tensor cores (transi8.cuh's ti8f) - the
    // widened rows never written, so no scratch and no chunks of rows either
    // (where an SM holds three of its blocks - an A100's 164 KB; an sm_86 card's 100 KB keeps the two-kernel form below)
    static const bool fusedI8 = [] {
      int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      return (size_t)perSm >= 3 * (ti8f::smem() + 1024);
    }();
    if (int8Fast() && fusedI8 && C == ti8::C && I % ti8f::NC == 0 && fitsSmem(ti8f::smem())) {
      static std::map<std::string, const unsigned char*> wqCache;
      static const bool wqHook = (FORGET_HOOKS.push_back([] { wqCache.clear(); }), true);
      (void)wqHook;
      auto qit = wqCache.find(Tn);
      if (qit == wqCache.end()) {
        unsigned char* d = wpool<unsigned char>(ti8f::packedBytes(I));
        ti8f::pack(Fh(Tn + "transition1"), Fh(Tn + "transition2"), d, I);
        qit = wqCache.emplace(Tn, d).first;
      }
      ti8f::run<B16>(pair, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), qit->second, P, I);
      return;
    }
    const half* w1t = tiledW1();
    B16* g = scratch<B16>("ftr.gbf", std::min(P, chunk) * I);
    static bool attr = false;
    if (!attr) { smemAttr((transitionUpK<256, WU, 32, 1, B16, B16>), (int)smem); attr = true; }
    const float one = 1.f;
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      B16* rows = reinterpret_cast<B16*>(pair) + r0 * C;
      // a small pair, every 64-row block an SM to itself (to 83 tokens): the kernel in two warp sets (transitionUpSK,
      // af3's fused256.cuh) - the trunk at 68 / 80 tokens 25.2 -> 22.9, 26.0 -> 24.7 ms. (Four sets 22.8 / 24.7; 128-row
      // blocks of two sets at 96 / 112 tokens 34.2 / 37.7 against 34.4 / 36.8.)
      static const int smsU = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
      const size_t smemU = transitionUpSSmem<256, 4, 2>();
      if (smallSetsCard() && (I % 32) == 0 && (r + 63) / 64 <= (size_t)smsU && fitsSmem(smemU)) {
        static bool attrU = false;
        if (!attrU) { smemAttr((transitionUpSK<256, 4, 2, B16, B16>), (int)smemU); attrU = true; }
        transitionUpSK<256, 4, 2, B16, B16><<<(unsigned)((r + 63) / 64), 256, smemU, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
#if LF_EF2_UP2
      } else if (ccOf() == 80 && bf16Kernels() && I % 32 == 0) {
        static bool attr2 = false;
        if (!attr2) { smemAttr((ef2TransitionUp2K), (int)smem); attr2 = true; }
        ef2TransitionUp2K<<<(unsigned)((r + R - 1) / R), 32 * 4, smem, STREAM>>>(
          reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
#endif
      } else
      transitionUpK<256, WU, 32, 1, B16, B16><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
        reinterpret_cast<float*>(rows), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
      const __nv_bfloat16* w2 = Wbf("f/" + Tn + "transition2");
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)r, I, &one, w2, CUDA_R_16BF, C, g,
                      CUDA_R_16BF, I, &one, rows, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    return;
  }
  const half* w1t = tiledW1();
  half* g = scratch<half>("ftr.g", std::min(P, chunk) * I);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    transitionUp<8>(pair + r0 * C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, r, I);
    ltGemm(g, Fh(Tn + "transition2"), pair + r0 * C, false, r, I, C, nullptr, false, 1.f);
  }
}
#else
;
#endif
#include "../../af3/src/triblocked.cuh"
// one operand's [projection | gate] (C, 2C) f16 from the interleaved projection and gate (column 2ch is a's
// channel ch, 2ch + 1 b's), side 0 = a
__global__ void operandInterleavedK(const float* proj, const float* gate, half* w, int C, int side)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C));
  w[t] = __float2half(o < C ? proj[(size_t)k * 2 * C + 2 * o + side] : gate[(size_t)k * 2 * C + 2 * (o - C) + side]);
}
#else
;
#endif
// the blocked triangle's [projection | gate] operand (C, 2C) f16 for one side; one cache shared by the f32-pair
// triangleBlockedEf2 and the bf16-pair triangleBlockedBf16, so mixed requests build each derived weight once
LF_ONCE_EF2T const half* blockedOperand(const std::string& Tn, int C, int side)
#if LF_BODY_EF2T
{
  static LF_TLS std::map<std::pair<std::string, int>, half*> ops;     // (a derived weight: forgotten with the others)
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, p] : ops) CK(cudaFree(p)); ops.clear(); }); hooked = true; }
  auto key = std::make_pair(Tn, side);
  auto it = ops.find(key);
  if (it != ops.end()) return it->second;
  half* w = dallocT<half>((size_t)C * 2 * C);
  operandInterleavedK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(F(Tn + "projection"), F(Tn + "gate"), w, C, side);
  return ops[key] = w;
}
#else
;
#endif
// the triangle multiplication in output blocks (af3/src/triblocked.cuh), for a card short of room
LF_ONCE_EF2T void triangleBlockedEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing)
#if LF_BODY_EF2T
{
  TriBlockedW w{ F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"),
                 blockedOperand(Tn, C, 0), blockedOperand(Tn, C, 1), nullptr, nullptr,
                 F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), nullptr,
                 Fh(Tn + "gatingLinear"), nullptr };
  triangleBlockedHalf(pair, mask, L, C, w, outgoing, (size_t)64 << 20);
}
#else
;
#endif
// the blocks on the whole form's streaming kernels (af3's triangleBlockedFused): the input kernel over the whole
// plane for b alone, then over each block's rectangle for a and its gating rows, a bf16 contraction, and the output
// kernel over the rectangle - where triangleBlockedHalf ran an LN, a GEMM and a transposing gate a chunk and five passes
// on the way out. 2,470 tokens forced big: the fold's GPU time 43.3 -> 24.3 s (the whole form 20.3); 5CAJ forced big
// 0.023 A from the whole form (the old blocks 0.025)
// ...in FP8 where the card has FP8 tensor instructions, both directions in the outgoing GEMM's layout (as af3's
// triangleBlockedTN: the incoming operands read transposed, the plane and blocks padded to 16)
LF_ONCE_EF2T void triangleBlockedTNEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing)
#if LF_BODY_EF2T
{
  using B16 = __nv_bfloat16;
  using TQ = __nv_fp8_e4m3;
  const int Lp = (L + 15) / 16 * 16; const size_t plane = (size_t)Lp * Lp;
  TQ* b = scratch<TQ>("trib.bq", plane * C);
  int width = (int)std::max<size_t>(16, std::min<size_t>(Lp, ((size_t)64 << 20) / C / Lp / 16 * 16));
  {
    size_t f, t; deviceMemInfo(&f, &t);
    size_t perRow = (size_t)Lp * C * (sizeof(TQ) + 4), spare = f > t / 16 ? f - t / 16 : 0;
    width = (int)std::max<size_t>(width, std::min<size_t>(Lp, std::min<size_t>(spare / perRow, 1024) / 16 * 16));
  }
  TQ* a = scratch<TQ>("trib.aq", (size_t)width * Lp * C);
  B16* prod = scratch<B16>("trib.pbf", (size_t)width * Lp * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * Lp * C);
  auto gemm = [&](int m, int nn, const TQ* A, int lda, long long sA, const TQ* B, long long sB, int ldc, long long sC) {
    fp8GemmTN(m, nn, Lp, 1.f, A, lda, sA, B, Lp, sB, prod, ldc, sC, C);
  };
  RectMap whole; whole.T = !outgoing;
  triIn256<TQ>(pair, mask, Tn, nullptr, b, nullptr, L, Lp, plane, whole);
  for (int k0 = 0; k0 < L; k0 += width) {
    int w = std::min(width, Lp - k0);
    const size_t rs = (size_t)w * Lp;
    RectMap rin{k0, Lp, 0, rs}; rin.T = !outgoing;
    triIn256<TQ>(pair, mask, Tn, a, nullptr, t2, L, Lp, plane, rin);
    if (outgoing) gemm(Lp, w, b, Lp, (long long)plane, a, (long long)rs, Lp, (long long)rs);
    else gemm(w, Lp, a, Lp, (long long)rs, b, (long long)plane, w, (long long)rs);
    triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp,
                   outgoing ? rin : RectMap{0, w, k0, rs});
  }
  releaseScratch({ "trib." });
}
#else
;
#endif
__global__ void ef2ToBf16K(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n);     // (below)
// TA, TP: the operands' and the product's types - bf16 into bf16 where the card has bf16 tensor instructions, and on
// one that has not (a T4, sm_75) f16 operands into an f32 product a block at a time. The PAIR's type is neither: the
// input and output kernels read and write it bf16 under PAIR16 whatever they are handed as operands, which is what
// lets a T4 hold its pair in 16 bits (ef2.cu's EF2_Z16).
template <class TA, class TP>
inline void triangleBlockedFusedAs(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  constexpr bool BF = std::is_same_v<TA, __nv_bfloat16>;
  const int Lp = (L + 7) / 8 * 8; const size_t plane = (size_t)Lp * Lp;
  TA* b = scratch<TA>("trib.bbf", plane * C);
  int width = (int)std::max<size_t>(8, std::min<size_t>(Lp, ((size_t)64 << 20) / C / Lp / 8 * 8));
  {
    size_t f, t; deviceMemInfo(&f, &t);
    // a, its gating rows, the product (bf16: 6 bytes a channel; an f32 product and its bf16 copy: 10)
    size_t perRow = (size_t)Lp * C * (BF ? 6 : 10), spare = f > t / 16 ? f - t / 16 : 0;
    width = (int)std::max<size_t>(width, std::min<size_t>(Lp, std::min<size_t>(spare / perRow, 1024) / 8 * 8));
  }
  TA* a = scratch<TA>("trib.abf", (size_t)width * Lp * C);
  TP* prod = scratch<TP>(BF ? "trib.pbf" : "trib.p32", (size_t)width * Lp * C);
  half* t2 = scratch<half>("trib.t2", (size_t)width * Lp * C);
  auto gemms = [&](cublasOperation_t oa, cublasOperation_t ob, int m, int nn, const TA* A, int lda, long long sA, const TA* B,
                   int ldb, long long sB, int ldc, long long sC) {
    if constexpr (BF) bf16Gemms(oa, ob, m, nn, Lp, 1.f, A, lda, sA, B, ldb, sB, prod, ldc, sC, C);
    else {
      const float one = 1.f, zero = 0.f;
      CB(cublasGemmStridedBatchedEx(H, oa, ob, m, nn, Lp, &one, A, CUDA_R_16F, lda, sA, B, CUDA_R_16F, ldb, sB, &zero, prod,
                                    CUDA_R_32F, ldc, sC, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  };
  triIn256<TA>(pair, mask, Tn, nullptr, b, nullptr, L, Lp, plane);
  for (int k0 = 0; k0 < L; k0 += width) {
    int w = std::min(width, Lp - k0);
    RectMap rm = outgoing ? RectMap{k0, Lp, 0, (size_t)w * Lp} : RectMap{0, w, k0, (size_t)Lp * w};
    triIn256<TA>(pair, mask, Tn, a, nullptr, t2, L, Lp, plane, rm);
    if (outgoing) gemms(CUBLAS_OP_T, CUBLAS_OP_N, Lp, w, b, Lp, (long long)plane, a, Lp, (long long)rm.size, Lp, (long long)rm.size);
    else gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, Lp, a, w, (long long)rm.size, b, Lp, (long long)plane, w, (long long)rm.size);
    if constexpr (BF) {
      triangleOut<4>(prod, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp, rm);
    } else {
      // (the output kernel's rectangle form reads a 16-bit product: the block's f32 one narrowed to bf16 first - the
      //  same rounding the bf16 contraction makes where the card has one)
      const size_t ne = rm.size * (size_t)C;
      __nv_bfloat16* p16 = scratch<__nv_bfloat16>("trib.pbf", (size_t)width * Lp * C);
      ef2ToBf16K<<<blocks((ne & 3) == 0 ? (ne >> 2) : ne), 256, 0, STREAM>>>(reinterpret_cast<const float*>(prod), p16, ne);
      triangleOut<4>(p16, F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), t2, pair, L, Lp, rm);
    }
  }
  releaseScratch({ "trib." });
}
LF_ONCE_EF2T void triangleBlockedFusedEf2(float* pair, const float* mask, int L, int C, const std::string& Tn, bool outgoing)
#if LF_BODY_EF2T
{
  if (fp8Tensor()) { triangleBlockedTNEf2(pair, mask, L, C, Tn, outgoing); return; }
  if (bf16Mma()) triangleBlockedFusedAs<__nv_bfloat16, __nv_bfloat16>(pair, mask, L, C, Tn, outgoing);
  else triangleBlockedFusedAs<half, float>(pair, mask, L, C, Tn, outgoing);
}
#else
;
#endif
// Blocks [from, to) of an all-ones-mask pair with the product e4m3, each kernel doing one triangle's output and the next step's input on
// the tile it holds: outgoing output + incoming input (triOutIn8), incoming output + transition (triOutTrans8). NEON's third, that
// and the next block's outgoing input as one, is left out: 1% at 800 tokens, none at 1,000. False: not here
LF_ONCE_EF2T bool blocks8(float* pair, const float* mask, int L, int C, const std::string& prefix, int from, int to)
#if LF_BODY_EF2T
{
  if (!(tri8On(L, C) && tri90::outputMode(L) == 3 && mask == tri90::ONES_MASK)) return false;
  auto B = [&](int b) { return prefix + "/" + std::to_string(b) + "/"; };
  if (prodCalState().needsCal(B(from) + "triangleMultiplicationOutgoing/")) return false;
  const Tri8 t(L);
  const float cns = ef2CnScale();
  uint8_t* a = scratch<uint8_t>("ftri.ab90f8", 2 * t.plane * C); uint8_t* b8 = a + t.plane * C;
  uint8_t* prod = scratch<uint8_t>("ftri.prod8", t.plane * C);
  auto in = [&](int b) { tri90::triIn(pair, nullptr, B(b) + "triangleMultiplicationOutgoing/", a, nullptr, L, t.Lp, false, true, t.ld); };
  in(from);
  for (int b = from; b < to; ++b) {
    const std::string tOut = B(b) + "triangleMultiplicationOutgoing/", tIn = B(b) + "triangleMultiplicationIncoming/", tTr = B(b) + "pairTransition/";
    auto [calO, scO, amaxO] = prodCalState().pick(tOut, t.scale);
    (void)calO; (void)amaxO;
    triContractTN8(t.Lp, t.ld, t.plane, C, scO, b8, a, prod);       // (b, a swapped: the outgoing product transposed, as triOutIn8 reads it)
    if (!tri90::triOutIn8(prod, pair, a, L, t.Lp, tOut, tIn, scO, t.ld, cns)) { fprintf(stderr, "ef2: triOutIn8 refused a pair blocks8 took\n"); lfExit(1); }
    auto [calI, scI, amaxI] = prodCalState().pick(tIn, t.scale);
    (void)calI; (void)amaxI;
    triContractTN8(t.Lp, t.ld, t.plane, C, scI, b8, a, prod);
    if (!tri90::triOutTrans8(prod, pair, L, t.Lp, tIn, tTr, scI, t.ld, cns, ef2SwScale(tTr))) {
      tri90::triOutGated8(prod, pair, L, t.Lp, tIn, scI, t.ld, cns);
      transition256(pair, (size_t)L * L, C, tTr);
    }
    if (b + 1 < to) in(b + 1);
  }
  return true;
}
#else
;
#endif
// 16-bit twin of blocks8 on Hopper (--no-fp8): fuses outgoing output + incoming input (triOutIn16) and incoming output +
// transition (triOutTrans16) on an all-ones-mask BF16 pair, keeping f32 sums (bit-exact with triangle256).
LF_ONCE_EF2T bool blocks16Hopper(float* pair, const float* mask, int L, int C, const std::string& prefix, int from, int to)
#if LF_BODY_EF2T
{
#if LF_EF2_OUTIN16 && defined(LF_EF2_MAIN_TU)
  // fp8Tensor() excludes Hopper. When blocks8 declines the first --fp8 pass, leave it
  // to trunkBlock's triangle8 to collect the product scales for subsequent passes.
  if (!(PAIR16 && bf16Mma() && !fp8TriHopper() && C == tri90::CZ && tri90::use(L) &&
        tri90::smCount() >= 114 && L >= LF_EF2_OUTIN16_MINL && mask == tri90::ONES_MASK)) return false;
  auto B = [&](int b) { return prefix + "/" + std::to_string(b) + "/"; };
  const int Lp = tri16Ld(L, (L + 15) / 16 * 16);
  const int Le = (L + 7) / 8 * 8;
  const size_t plane = (size_t)Lp * Lp;
  using B16 = __nv_bfloat16;
  B16* a = scratch<B16>("ftri.ab90", 2 * plane * C); B16* b16 = a + plane * C;
  B16* prod = scratch<B16>("ftri.prod", plane * C);
  const bool flat = (Lp == L && (L & 7) == 0);
  tri90::zeroPlane16(a, L, Lp);
  auto contractT = [&](const B16* x, const B16* y) {
    if (Lp != L) {
      bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, Le, Le, Le, 1.f, x, Lp, plane, y, Lp, plane, prod, Lp, plane, C);
    } else {
      triContractBf16(true, Lp, plane, C, 1.f, y, x, prod, true);
    }
  };
  tri90::triIn(pair, nullptr, B(from) + "triangleMultiplicationOutgoing/", a, nullptr, L, Lp, false, false, 0, 16.f, Le);
  for (int b = from; b < to; ++b) {
    const std::string tOut = B(b) + "triangleMultiplicationOutgoing/", tIn = B(b) + "triangleMultiplicationIncoming/", tTr = B(b) + "pairTransition/";
    if (flat) triContractBf16(true, Lp, plane, C, 1.f, a, b16, prod, true);
    else contractT(a, b16);                                 // swapped (a, b): transposed outgoing Q[c][j][i] = P_out[c][i][j]
    if (!tri90::triOutIn16(prod, pair, a, L, Lp, tOut, tIn)) { fprintf(stderr, "ef2: triOutIn16 refused a pair blocks16 took\n"); lfExit(1); }
    if (flat) triContractBf16(false, Lp, plane, C, 1.f, a, b16, prod, true);
    else contractT(a, b16);                                 // transposed incoming a, b -> P_in[c][i][j] = sum_k b_in[k][i] a_in[k][j]
    if (!tri90::triOutTrans16(prod, pair, L, Lp, tIn, tTr)) {
      tri90::triOutGated(prod, pair, L, Lp, tIn);
      transition256(pair, (size_t)L * L, C, tTr);
    }
    if (b + 1 < to) tri90::triIn(pair, nullptr, B(b + 1) + "triangleMultiplicationOutgoing/", a, nullptr, L, Lp, false, false, 0, 16.f, Le);
  }
  return true;
#else
  (void)pair; (void)mask; (void)L; (void)C; (void)prefix; (void)from; (void)to;
  return false;
#endif
}
#else
;
#endif
// ---- the unfused pair block on a bf16-stored pair (PAIR16: EF2_Z16's bf16 pair, the confidence z16 stack) ----
// gateMulAddHK's arithmetic on a bf16 pair: pair += out * sigmoid(gate) (gate half, row stride ld; each sum rounded
// to bf16 once, as the fused pair kernels round when they write the pair)
__global__ void gateMulAddHBfK(__nv_bfloat16* __restrict__ pair, const float* __restrict__ out, const half* __restrict__ gate,
                               size_t pairs, int C, int ld)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (ld & 3) == 0 && ((uintptr_t)pair & 7) == 0 && ((uintptr_t)out & 15) == 0 && ((uintptr_t)gate & 7) == 0) {
    int c4 = C >> 2, ld4 = ld >> 2;
    size_t n4 = pairs * (size_t)c4;
    if (t >= n4) return;
    size_t r; int c;
    if ((c4 & (c4 - 1)) == 0) { c = (int)(t & (size_t)(c4 - 1)); r = t >> (__ffs(c4) - 1); }
    else if (n4 <= UINT32_MAX) { unsigned u = (unsigned)t, uc = (unsigned)c4, q = u / uc; r = q; c = (int)(u - q * uc); }
    else { r = t / c4; c = (int)(t % c4); }
    uint2 p2 = reinterpret_cast<const uint2*>(pair)[t];
    float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p2.x));
    float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p2.y));
    float4 o = __ldg(reinterpret_cast<const float4*>(out) + t);
    uint2 g2 = __ldg(reinterpret_cast<const uint2*>(gate) + r * (size_t)ld4 + c);
    float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&g2.x));
    float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&g2.y));
    p0.x += o.x / (1.f + __expf(-g0.x)); p0.y += o.y / (1.f + __expf(-g0.y));
    p1.x += o.z / (1.f + __expf(-g1.x)); p1.y += o.w / (1.f + __expf(-g1.y));
    __nv_bfloat162 b0 = __floats2bfloat162_rn(p0.x, p0.y), b1 = __floats2bfloat162_rn(p1.x, p1.y);
    uint2 res; res.x = *reinterpret_cast<uint32_t*>(&b0); res.y = *reinterpret_cast<uint32_t*>(&b1);
    reinterpret_cast<uint2*>(pair)[t] = res;
    return;
  }
  const size_t n = pairs * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    size_t r = i / (size_t)C; int c = (int)(i % (size_t)C);
    float v = __bfloat162float(pair[i]) + out[i] / (1.f + __expf(-__half2float(gate[r * (size_t)ld + c])));
    pair[i] = __float2bfloat16(v);
  }
}
#else
;
#endif
// triangleFast's arithmetic on a bf16-stored pair: bf16 pair -> half xn (layerNormVK), the same native f16 cuBLASLt /
// batched f16 GEMMs, half planes, f32 product, then gateMulAddHBfK back into the bf16 pair. Same scratch and geometry.
// C is 256 only (the layerNormVK<256, ...> width is fixed here, as triangleFast's layerNormH fixes it): the caller
// guards C == 256.
inline void triangleFastBf16(float* pairF, const float* mask, int L, int C, const std::string& Tn, bool outgoing) {
  using B16 = __nv_bfloat16;
  B16* pair = reinterpret_cast<B16*>(pairF);
  size_t P = (size_t)L * L;
  half* xn = scratch<half>("ftri.xn", P * C);
  layerNormVK<256, B16, half><<<(P + 7) / 8, 256, 0, STREAM>>>(pair, xn, P, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"));
  half* pg = scratch<half>("ftri.pg", P * 5 * C);
  std::string pgg = concatColumns("f/" + Tn + "projGateGating~", C,
                                  {{"f/" + Tn + "projection", 2 * C, false},
                                   {"f/" + Tn + "gate", 2 * C, false},
                                   {"f/" + Tn + "gatingLinear", C, false}});
  ltGemm(xn, Wh(pgg), pg, true, P, C, 5 * C, nullptr, false, 0.f);
  int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
  half* a = scratch<half>("ftri.a", plane * C); half* b = scratch<half>("ftri.b", plane * C);
  triSplitHK<<<dim3((unsigned)((plane + 31) / 32), C / 32), dim3(32, 8), 0, STREAM>>>(pg, mask, a, b, plane, C, L, Lp);
  float* prod = scratch<float>("ftri.prod", plane * C);
  const float one = 1.f, zero = 0.f;
  if (outgoing)
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, Lp, Lp, Lp, &one, b, CUDA_R_16F, Lp, plane, a, CUDA_R_16F, Lp,
                                  plane, &zero, prod, CUDA_R_32F, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  else
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, Lp, Lp, Lp, &one, a, CUDA_R_16F, Lp, plane, b, CUDA_R_16F, Lp,
                                  plane, &zero, prod, CUDA_R_32F, Lp, plane, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  half* cn = scratch<half>("ftri.cn", P * C);
  centerNormHK<<<(unsigned)((P + 31) / 32), 256, (size_t)C * 33 * 4, STREAM>>>(prod, cn, P, C, F(Tn + "centerNormScale"),
                                                                              F(Tn + "centerNormOffset"), L, Lp);
  float* out = scratch<float>("ftri.out", P * C);
  ltGemm(cn, Fh(Tn + "outputProjection"), out, false, P, C, C, nullptr, false, 0.f);
  gateMulAddHBfK<<<blocks((C & 3) == 0 ? P * (size_t)(C >> 2) : P * C), 256, 0, STREAM>>>(pair, out, pg + 4 * C, P, C, 5 * C);
}
// transitionFast's arithmetic on a bf16 pair, a chunk of rows at a time: bf16 rows -> half xn -> native f16 GEMM
// (f16 hidden) -> swiglu -> native f16 down projection into an f32 chunk -> added into the bf16 pair (addIntoBf16K).
// C is 256 only (layerNormVK<256, ...> fixed here): the caller guards C == 256. The f32 chunk is ftr.o32, the name
// and size transition256's T4/low-memory PAIR16 branch already uses (min(P, chunk) * C floats).
inline void transitionFastBf16(float* pairF, size_t P, int C, const std::string& Tn) {
  using B16 = __nv_bfloat16;
  B16* pb = reinterpret_cast<B16*>(pairF);
  int I = (int)dimOf("f/" + Tn + "transition2", 0);
  size_t chunk = std::max<size_t>(1, ((size_t)128 << 20) / (3 * (size_t)I));
  bool chunked = shortPair(P, C);
  half* xn = scratch<half>("ftr.xn", (chunked ? std::min(P, chunk) : P) * C);
  if (!chunked) layerNormVK<256, B16, half><<<(P + 7) / 8, 256, 0, STREAM>>>(pb, xn, P, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"));
  half* h = scratch<half>("ftr.h", std::min(P, chunk) * 2 * I); half* g = scratch<half>("ftr.g", std::min(P, chunk) * I);
  float* o = scratch<float>("ftr.o32", std::min(P, chunk) * C);
  for (size_t r0 = 0; r0 < P; r0 += chunk) {
    size_t r = std::min(chunk, P - r0);
    if (chunked) layerNormVK<256, B16, half><<<(r + 7) / 8, 256, 0, STREAM>>>(pb + r0 * C, xn, r, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"));
    ltGemm(xn + (chunked ? 0 : r0 * C), Fh(Tn + "transition1"), h, true, r, C, 2 * I, nullptr, false, 0.f);
    swigluH(h, g, r, I);
    ltGemm(g, Fh(Tn + "transition2"), o, false, r, I, C, nullptr, false, 0.f);
    addIntoBf16K<<<blocks(r * C / 4), 256, 0, STREAM>>>(reinterpret_cast<const float4*>(o), reinterpret_cast<uint2*>(pb + r0 * C), r * C / 4);
  }
}
// ---- the V100 bf16-pair blocked-unfused fallback (PAIR16 when the whole unfused form's roomFor declines) ----
// rect2LayerNormK and rect2GatedAddK (af3/src/triblocked.cuh) read and write an f32 pair; these two are the same
// passes on a bf16 pair, so triangleBlockedBf16 can drive the existing blocked scheme (rect2GateK, rect2CenterNormK,
// TriBlockedW, ltGemm, the f16 batched contraction) with the pair kept 16-bit.
__global__ void rect2LayerNormBf16K(const __nv_bfloat16* pair, const float* mask, half* out, float* m, TriRect2 r, size_t q0,
                                    size_t cnt, int n, int C, const float* scale, const float* offset)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= cnt) return;
  size_t p = rect2Pair(r, q0 + row, n);
  const __nv_bfloat16* x = p != SIZE_MAX ? pair + p * C : nullptr;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = x ? __bfloat162float(x[c]) : 0.f; s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32) out[row * C + c] = __float2half(((x ? __bfloat162float(x[c]) : 0.f) - mean) * inv * scale[c] + offset[c]);
  if (lane == 0 && m) m[row] = p != SIZE_MAX ? (mask ? mask[p] : 1.f) : 0.f;
}
#else
;
#endif
__global__ void rect2GatedAddBf16K(__nv_bfloat16* pair, const float* t1, const half* t2, TriRect2 r, size_t q0, size_t cnt, int n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  size_t row = t / C; int c = (int)(t % C);
  size_t p = rect2Pair(r, q0 + row, n);
  if (p != SIZE_MAX) {
    __nv_bfloat16& v = pair[p * C + c];
    v = __float2bfloat16_rn(__bfloat162float(v) + t1[t] / (1.f + __expf(-__half2float(t2[t]))));
  }
}
#else
;
#endif
// triangleBlockedHalf's scheme (triblocked.cuh) on a bf16-stored pair: the same operands, contraction blocks and
// scratch names; the pair is read by rect2LayerNormBf16K and updated by rect2GatedAddBf16K (gateMulAddHBfK's rounding).
LF_ONCE_EF2T void triangleBlockedBf16(float* pairF, const float* mask, int L, int C, const std::string& Tn, bool outgoing)
#if LF_BODY_EF2T
{
  using B16 = __nv_bfloat16;
  B16* pair = reinterpret_cast<B16*>(pairF);
  TriBlockedW w{ F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"),
                 blockedOperand(Tn, C, 0), blockedOperand(Tn, C, 1), nullptr, nullptr,
                 F(Tn + "centerNormScale"), F(Tn + "centerNormOffset"), Fh(Tn + "outputProjection"), nullptr,
                 Fh(Tn + "gatingLinear"), nullptr };
  int np = (L + 7) / 8 * 8; size_t cs = (size_t)np * np;
  const float one = 1.f, zero = 0.f;
  const size_t chunk = (size_t)64 << 20;
  const size_t per = std::max<size_t>(32, std::min(cs, chunk / (4 * C)));
  float* m = scratch<float>("trib.mask", per);
  half* ln = scratch<half>("trib.ln", per * C); half* pgOut = scratch<half>("trib.pg", per * 2 * C);
  auto operands = [&](const TriRect2& r, half* out, const half* wt, const float* bias) {
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      rect2LayerNormBf16K<<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, m, r, q0, cnt, L, C, w.lnScale, w.lnOffset);
      ltGemm(ln, wt, pgOut, true, cnt, C, 2 * C, bias, false, 0.f);
      rect2GateK<<<dim3((unsigned)((cnt + 31) / 32), (C + 31) / 32), dim3(32, 8), 0, STREAM>>>(pgOut, m, out, q0, cnt, C, r.size());
    }
  };
  half* b = scratch<half>("trib.b", cs * C);
  operands({0, np, 0, np}, b, w.wB, w.bB);
  int width = (int)std::max<size_t>(8, std::min<size_t>(np, (chunk / C) / np / 8 * 8));
  half* a = scratch<half>("trib.a", (size_t)width * np * C);
  float* prod = scratch<float>("trib.prod", (size_t)width * np * C);
  float* t1 = scratch<float>("trib.t1", per * C); half* t2 = scratch<half>("trib.t2", per * C);
  for (int k0 = 0; k0 < L; k0 += width) {
    int wd = std::min(width, np - k0);
    TriRect2 r = outgoing ? TriRect2{k0, wd, 0, np} : TriRect2{0, np, k0, wd};
    operands(r, a, w.wA, w.bA);
    if (outgoing)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, np, wd, np, &one, b, CUDA_R_16F, np, cs, a, CUDA_R_16F, np,
                                    r.size(), &zero, prod, CUDA_R_32F, np, r.size(), C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    else
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, wd, np, np, &one, a, CUDA_R_16F, wd, r.size(), b, CUDA_R_16F, np,
                                    cs, &zero, prod, CUDA_R_32F, wd, r.size(), C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      rect2CenterNormK<<<(unsigned)((cnt + 31) / 32), dim3(32, 8), 0, STREAM>>>(prod, ln, q0, cnt, C, r.size(), w.cnScale, w.cnOffset);
      ltGemm(ln, w.wOut, t1, false, cnt, C, C, w.bOut, false, 0.f);
      rect2LayerNormBf16K<<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, nullptr, r, q0, cnt, L, C, w.lnScale, w.lnOffset);
      ltGemm(ln, w.wGate, t2, true, cnt, C, C, w.bGate, false, 0.f);
      rect2GatedAddBf16K<<<blocks(cnt * C), 256, 0, STREAM>>>(pair, t1, t2, r, q0, cnt, L, C);
    }
  }
  releaseScratch({ "trib." });
}
#else
;
#endif
LF_ONCE_EF2T void trunkBlock(float* pair, const float* mask, int L, int C, const std::string& prefix, int b)
#if LF_BODY_EF2T
{
  std::string B = prefix + "/" + std::to_string(b) + "/";
  bool keepLp16 = false;
  // V100 (sm_70, m8Runnable()): the C=256 fused256 forms issue mma16816, which below sm_75 is emulated in software
  // (af3/src/flash.cuh, mma1688Emu); with a bf16-stored pair their transition also sends its bf16 GEMM to cuBLAS's
  // fp32 emulation (measured 90% + 7% of the trunk's GPU time at 1,290 tokens). So at these lengths run the unfused
  // cuBLASLt path the L<80 folds take. An f32 pair takes triangleFast / transitionFast (or triangleBlockedEf2 when
  // roomFor declines). PAIR16 marks a bf16-stored pair (EF2_Z16's bf16 pair, the confidence z16 stack): it takes
  // triangleFastBf16 / transitionFastBf16 above, which keep the pair bf16 and read/write it through the existing
  // layerNormVK<256, __nv_bfloat16, half> and addIntoBf16K with the same native f16 GEMMs; when roomFor declines it
  // first tries the blocked unfused form on the bf16 pair (triangleBlockedBf16, if its own roomFor budget fits) and
  // only otherwise falls through to the existing shortPair / blocked / fused paths below, unchanged. gateMulAddHBfK is
  // gateMulAddHK's arithmetic on a bf16 pair; no new weights or parameters. Their sums may round differently from the
  // fused forms. Every image whose loaded code is sm_75 or newer (m8Runnable() false) and every L < 80 keeps its
  // existing path. The budget is triangleFast's seven ftri buffers; transitionFast's and transitionFastBf16's
  // chunk-capped ftr buffers (for the bf16 helper including ftr.o32, at most min(P, chunk) * C floats, ~45 MB at
  // C=256) fit the same slots within roomFor's spare.
  if (FAST && C == 256 && L >= fused256MinTokens() && fused256Fits() && m8Runnable()) {
    const int Lp = (L + 7) / 8 * 8;
    const size_t h = (size_t)L * L * C * sizeof(half);
    const size_t hp = (size_t)Lp * Lp * C * sizeof(half);
    const bool fits = roomFor(4 * hp + 9 * h, {
      {"ftri.a", hp}, {"ftri.b", hp}, {"ftri.prod", 2 * hp}, {"ftri.xn", h},
      {"ftri.pg", 5 * h}, {"ftri.cn", h}, {"ftri.out", 2 * h}
    });
    if (PAIR16) {                     // a bf16-stored pair: the same unfused arithmetic, native f16 GEMMs (helpers above)
      if (fits) {
        triangleFastBf16(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleFastBf16(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
        transitionFastBf16(pair, (size_t)L * L, C, B + "pairTransition/");
        return;
      }
      // no room for the whole form: take the blocked unfused form on the bf16 pair when its scratch fits (the same
      // trib.* names and sizes as triangleBlockedHalf); otherwise fall through to the existing paths below
      const size_t chunk = (size_t)64 << 20;
      const int np = (L + 7) / 8 * 8; const size_t cs = (size_t)np * np;
      const size_t per = std::max<size_t>(32, std::min(cs, chunk / (4 * C)));
      const int width = (int)std::max<size_t>(8, std::min<size_t>(np, (chunk / C) / np / 8 * 8));
      const size_t bm = per * 4, bln = per * (size_t)C * 2, bpg = per * (size_t)2 * C * 2, bb2 = cs * (size_t)C * 2,
                   ba = (size_t)width * np * C * 2, bprod = (size_t)width * np * C * 4, bt1 = per * (size_t)C * 4, bt2 = per * (size_t)C * 2;
      if (m8Runnable() && roomFor(bm + bln + bpg + bb2 + ba + bprod + bt1 + bt2,
                                  {{"trib.mask", bm}, {"trib.ln", bln}, {"trib.pg", bpg}, {"trib.b", bb2},
                                   {"trib.a", ba}, {"trib.prod", bprod}, {"trib.t1", bt1}, {"trib.t2", bt2}})) {
        triangleBlockedBf16(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleBlockedBf16(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
        transitionFastBf16(pair, (size_t)L * L, C, B + "pairTransition/");
        return;
      }
    } else {
      if (fits) {
        triangleFast(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleFast(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
      } else {
        releaseScratch({ "ftri." });
        triangleBlockedEf2(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleBlockedEf2(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
      }
      transitionFast(pair, (size_t)L * L, C, B + "pairTransition/");
      return;
    }
  }
  // on a card short of room, the triangles in output blocks where the whole forms would not fit with room
  // to spare (the transitions already go a chunk of rows at a time)
  if (FAST && shortPair((size_t)L * L, C)) {
    int Lp = (L + 7) / 8 * 8; size_t plane = (size_t)Lp * Lp;
    // (Hopper's kernels on a bf16 pair hold the a/b planes and the product alone - three plane-sized bf16 buffers, on planes padded to 16)
    const bool hop = C == tri90::CZ && tri90::use(L) && PAIR16 && bf16Mma() && !fp8Tensor();
    const size_t plane16 = (size_t)((L + 15) / 16 * 16) * ((L + 15) / 16 * 16);
    // (the FP8 path: a, b and the gate a byte each, the product two)
    const bool f8 = C == 256 && bf16Mma() && fp8Tensor() && L >= fused256MinTokens() && fused256Fits();
#if LF_EF2_MX8_SM12 && defined(LF_EF2_MAIN_TU)
#if LF_EF2_PROD8_SM12
    const bool prod8Bypass = PAIR16 && C == 256 && ccOf() == 120 && lfmath::allowApprox() &&
                             (prefix == "blocks" || prefix == "lmEncoder/blocks") &&
                             to8sm12::ready((L + 15) / 16 * 16);
#else
    const bool prod8Bypass = false;
#endif
    const int lpF8 = (f8 && !prod8Bypass) ? ef2mx8::triPadLp(L, STREAM) : (L + 15) / 16 * 16;
    size_t planeF8 = (size_t)lpF8 * lpF8;
#else
    const int lpF8 = f8 ? tri8Pad120((L + 15) / 16 * 16) : (L + 15) / 16 * 16;
    size_t planeF8 = (size_t)lpF8 * lpF8;
#endif
#if LF_EF2_TRIPROD8H_SM89 && LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)
    if (f8 && ef2TriProd8hUse(L, C)) {
      const int lp89 = ef2triprod8h::triPadLp(L);
      planeF8 = (size_t)lp89 * lp89;
    }
#endif
    auto fitsF8 = [&]() {
      auto fits = [&](size_t elems) { return roomFor(5 * elems * C, { "ftri.a8", "ftri.b8", "ftri.t28", "ftri.prod" }); };
      if (fits(planeF8)) return true;
#if LF_EF2_LPPAD_SM12 && !LF_EF2_PROD8_SM12 && !(LF_EF2_MX8_SM12 && defined(LF_EF2_MAIN_TU))
      // Extra alignment alone need not force a blocked triangle. If only the
      // original square fits, keep that pitch for both directions in this block.
      if (planeF8 > plane16 && ccOf() == 120 && fits(plane16)) {
        keepLp16 = true;
        return true;
      }
#endif
      return false;
    };
    if (hop ? !roomFor(3 * plane16 * C * 2, { "ftri.ab90", "ftri.ab90f8", "ftri.prod", "ftri.prod8" })
        : f8 ? !fitsF8()
            : !roomFor(5 * plane * C * 2, { "ftri.a", "ftri.b", "ftri.t2", "ftri.prod", "ftri.xn", "ftri.pg", "ftri.cn", "ftri.out" })) {
      releaseScratch({ "ftri." });
      if (C == 256 && L >= fused256MinTokens() && fused256Fits() &&
          (bf16Mma() || PAIR16)) {      // (a T4: the fused blocks where its pair is 16-bit - ef2.cu, EF2_Z16)
        triangleBlockedFusedEf2(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleBlockedFusedEf2(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
      } else {
        triangleBlockedEf2(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
        triangleBlockedEf2(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
      }
      if (C == 256 && L >= fused256MinTokens() && fused256Fits()) transition256(pair, (size_t)L * L, C, B + "pairTransition/");
      else transitionFast(pair, (size_t)L * L, C, B + "pairTransition/");
      return;
    }
  }
  // the fused kernels' 64-128-pair tiles leave a small pair track's device idle: measured, warm, trunk of
  // 4 passes - 68 tokens 43.2 ms unfused against 52.7 fused; 92: 71.5 / 58.3; 195: 201 / 190;
  // 261: 368 / 320; 476: 1131 / 953
  if (FAST && C == 256 && L >= fused256MinTokens() && fused256Fits()) {
    if (tri8On(L, C)) {
      if (blocks8(pair, mask, L, C, prefix, b, b + 1)) return;
      triangle8(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true, "");
      if (!triangle8(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false, B + "pairTransition/"))
        transition256(pair, (size_t)L * L, C, B + "pairTransition/");
      return;
    }
    if (blocks16Hopper(pair, mask, L, C, prefix, b, b + 1)) return;
    triangle256(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true, "", keepLp16);
    if (!triangle256(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false, B + "pairTransition/", keepLp16))
      transition256(pair, (size_t)L * L, C, B + "pairTransition/");
    return;
  }
  if (FAST) {
    triangleFast(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
    triangleFast(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
    transitionFast(pair, (size_t)L * L, C, B + "pairTransition/");
    return;
  }
  triangle(pair, mask, L, C, B + "triangleMultiplicationOutgoing/", true);
  triangle(pair, mask, L, C, B + "triangleMultiplicationIncoming/", false);
  pairTransition(pair, L, C, B + "pairTransition/");
}
#else
;
#endif

// the recycle loop: z (out) = the trunk's last pass
// ---------------------------------------------------------------- the released models' recycle (parcae)
// counter-based randoms: a uniform in [0, 1) from (seed, stream, index), splitmix64 twice - so a fold is the
// same fold for the same seed, whatever the launch shape
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__device__ __forceinline__ float uniform01(uint64_t seed, uint64_t stream, uint64_t i) {
  return (float)(mix64(seed ^ mix64(stream * 0x100000001B3ull + i)) >> 40) * (1.f / 16777216.f);
}
// the initial pair state: a normal of std sqrt(2 / (5 C)) truncated at 3 std (biohub's _init_pair_state -
// trunc_normal_, which redraws past the bounds; here a Box-Muller draw redrawn the same way)
// (off: the element's place in the whole pair - a sharded rank's rows draw what one GPU's draw there; TZ bf16 for its share)
template <class TZ = float>
__global__ void truncNormalK(TZ* z, size_t n, float std, uint64_t seed, size_t off = 0)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const size_t g = off + t;
  float v = 0.f;
  for (int k = 0; k < 64; ++k) {
    float u1 = fmaxf(uniform01(seed, 2 * k, g), 1e-7f), u2 = uniform01(seed, 2 * k + 1, g);
    v = sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
    if (fabsf(v) <= 3.f) break;
  }
  z[t] = (TZ)(fminf(fmaxf(v, -3.f), 3.f) * std);
}
#else
;
#endif
// out = dropout(in, p): zeroed with probability p, else scaled by 1 / (1 - p) (F.dropout, training=True)
template <class TO = float>
__global__ void dropoutK(const float* in, TO* out, size_t n, float p, uint64_t seed, uint64_t stream, size_t off = 0)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  out[t] = (TO)(uniform01(seed, stream, off + t) < p ? 0.f : in[t] / (1.f - p));
}
#else
;
#endif
inline void zInitLmDropout(float* lm, size_t n, size_t off) {
  if (ZINIT_LM_DROPOUT > 0.f && n)
    dropoutK<<<blocks(n), 256, 0, STREAM>>>(lm, lm, n, ZINIT_LM_DROPOUT, ZINIT_LM_SEED, 0x4c5a, off);   // ("LZ": its own stream)
}
// z = a * z + y, a per channel, z bf16 (a sharded rank's share)
__global__ void decayUpdate16K(__nv_bfloat16* z, const float* y, const float* a, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  z[t] = __float2bfloat16(a[t % C] * __bfloat162float(z[t]) + y[t]);
}
#else
;
#endif
// z = a * z + y, a per channel (optionally writing a bf16 copy z16Out for the following trunkBlocks)
__global__ void decayUpdateK(float* __restrict__ z, const float* __restrict__ y, const float* __restrict__ a,
                             size_t rows, int C, __nv_bfloat16* __restrict__ z16Out = nullptr)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)z | (uintptr_t)y | (uintptr_t)a) & 15) == 0 && ((uintptr_t)z16Out & 7) == 0) {
    int c4 = C >> 2;
    size_t n4 = rows * (size_t)c4;
    if (t >= n4) return;
    int c = ((c4 & (c4 - 1)) == 0) ? (int)(t & (size_t)(c4 - 1)) : (int)(t % c4);
    float4 zv = reinterpret_cast<const float4*>(z)[t];
    float4 yv = __ldg(reinterpret_cast<const float4*>(y) + t);
    float4 av = __ldg(reinterpret_cast<const float4*>(a) + c);
    float4 out = make_float4(av.x * zv.x + yv.x, av.y * zv.y + yv.y, av.z * zv.z + yv.z, av.w * zv.w + yv.w);
    reinterpret_cast<float4*>(z)[t] = out;
    if (z16Out) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(out.x, out.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(out.z, out.w);
      reinterpret_cast<uint2*>(z16Out)[t] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
    return;
  }
  const size_t n = rows * (size_t)C, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) {
    float v = a[i % (size_t)C] * z[i] + y[i];
    z[i] = v;
    if (z16Out) z16Out[i] = __float2bfloat16(v);
  }
}
#else
;
#endif
// Fused bf16->f32 + add(zInit) + LayerNorm(recycle/norm) for C == 256, a warp per row, the normed rows f16
template <class TI>
__global__ void __launch_bounds__(256, 4)
recycleNormBf16K(const __nv_bfloat16* __restrict__ p16, const TI* __restrict__ zInit,
                 half* __restrict__ out, size_t rows,
                 const float* __restrict__ scale, const float* __restrict__ offset)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
  if (row >= rows) return;
  int lane = threadIdx.x & 31;
  const __nv_bfloat16* pr = p16 + row * 256;
  const TI* zr = zInit + row * 256;
  float xv[8];
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    float v = __bfloat162float(__ldg(pr + c)) + (float)__ldg(zr + c);
    xv[k] = v;
    s += v;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / 256.f, v = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / 256.f + 1e-5f);
  half* yr = out + row * 256;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int c = k * 32 + lane;
    yr[c] = (half)((xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
  }
}
#else
;
#endif
inline bool parcaeRecycle() { return M.has("f/recycle/decay"); }
// ---------------------------------------------------------------- the pair in bf16 through the blocks (EF2_P16)
// Where every block takes the fused 256-channel path on Ampere or later (and the card has room), a run of blocks
// works on a bf16 copy of the pair - the triangle's input and output kernels and the transition read and write
// half the bytes, the transition's second GEMM accumulating into it in bf16 - converted in before the run and out
// after it (the recycle's own arithmetic on z stays f32).

// These kernels handle four elements per lane when aligned. Their scalar
// fallbacks stride over the grid, including offsets that break alignment.
#ifndef LF_EF2_VEC4_GRID
#define LF_EF2_VEC4_GRID 1
#endif
inline unsigned ef2Vec4Blocks(size_t n) {
  return blocks(LF_EF2_VEC4_GRID && (n & 3) == 0 ? n >> 2 : n);
}

__global__ void ef2ToBf16K(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)in & 15) == 0 && ((uintptr_t)out & 7) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(in) + i);
      __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
      reinterpret_cast<uint2*>(out)[i] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = i; idx < n; idx += stride) out[idx] = __float2bfloat16(in[idx]);
}
#else
;
#endif
__global__ void ef2FromBf16K(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)in & 7) == 0 && ((uintptr_t)out & 15) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      uint2 u = __ldg(reinterpret_cast<const uint2*>(in) + i);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      reinterpret_cast<float4*>(out)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = i; idx < n; idx += stride) out[idx] = __bfloat162float(in[idx]);
}
#else
;
#endif
__global__ void ef2AddBf16K(float* __restrict__ y, const __nv_bfloat16* __restrict__ x, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && ((uintptr_t)y & 15) == 0 && ((uintptr_t)x & 7) == 0) {
    size_t n4 = n >> 2;
    if (i < n4) {
      float4 yv = reinterpret_cast<const float4*>(y)[i];
      uint2 u = __ldg(reinterpret_cast<const uint2*>(x) + i);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      reinterpret_cast<float4*>(y)[i] = make_float4(yv.x + f0.x, yv.y + f0.y, yv.z + f1.x, yv.w + f1.y);
    }
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = i; idx < n; idx += stride) y[idx] += __bfloat162float(x[idx]);
}
#else
;
#endif
// Whether the room takes the f32 pair `times` over (shortPair's own measure of the room, at another multiple)
inline bool pairFitsTimes(size_t pairs, int C, double times) {
  const double was = SHORT_PAIR_TIMES;
  SHORT_PAIR_TIMES = times;
  const bool short_ = shortPair(pairs, C);
  SHORT_PAIR_TIMES = was;
  return !short_;
}
// The trunk's pair held bf16. On Hopper (its pair-stack kernels: triin90.cuh, pair90.cuh) by the bf16 trunk's own footprint, 6x the f32
// pair (5.5-6.2x measured beside the weights at 3,000-3,500 tokens; 8x sent a warm server's 3,000-token job, and every 3,500-token one, down the f32 paths): measured on a GH200 with the pair f32 and bf16 alike, 45.2 GB at 2,500 tokens and 61.3 at 3,000 (6.7x a 9.2 GB pair, weights
// included - the f32 pair is held either way), where the 18x of the short-of-room paths (ef2.cu) kept 2,500 tokens and up f32 and off
// those kernels: the trunk 9.54 -> 8.24 s at 2,500, 14.43 -> 12.48 s at 3,000, pLDDT 24.75 / 24.74, 25.54 / 25.52 (2026-12-06)
// On the other cards by 8x (K, KangchengHou: the 18x of the short-of-room paths, which are af3's, sent a 40 GB A100 down the row-split form
// from 1,317 tokens with a third of the card free). The peak of a 5-sample fold with 7,907 rows there, weights and context included: 21.4 GB at
// 1,340 tokens, 30.8 at 1,800, 34.5 at 1,950, of a room of 31.9 GB beside the weights; the trunk -34% at each. LF_EF2_ROOM=18 is the old line.
#ifndef LF_EF2_ROOM
#define LF_EF2_ROOM 8
#endif
inline bool ef2Pair16(int L, int C) {
  if (!(FAST && C == 256 && L >= fused256MinTokens() && fused256Big() && bf16Mma())) return false;
  static const bool hopper = hopperKernels();
  return pairFitsTimes((size_t)L * L, C, hopper ? 6 : LF_EF2_ROOM);
}
LF_ONCE_EF2T void trunkBlocks(float* pair, const float* mask, int L, int C, const std::string& prefix, int from, int to,
                        bool p16In = false, bool p16Out = true, const char* buf = "ef2.p16")
#if LF_BODY_EF2T
{
  if (from >= to) return;
  tri90::invalidateZeroPlane();         // (the 8-bit planes' padding is zeroed once: whatever used their scratch since wrote over it)
  auto blocks16 = [&](float* p) {
    if (FAST && L >= fused256MinTokens() && fused256Fits() && !shortPair((size_t)L * L, C)) {
      if (blocks8(p, mask, L, C, prefix, from, to)) return;
      if (blocks16Hopper(p, mask, L, C, prefix, from, to)) return;
    }
    for (int b = from; b < to; ++b) trunkBlock(p, mask, L, C, prefix, b);
  };
  if (EF2_Z16) {                 // (the pair already bf16: the blocks in place)
    PAIR16 = true;
    blocks16(pair);
    PAIR16 = false;
    return;
  }
  if (!ef2Pair16(L, C)) { for (int b = from; b < to; ++b) trunkBlock(pair, mask, L, C, prefix, b); return; }
  size_t n = (size_t)L * L * C;
  __nv_bfloat16* p16 = scratch<__nv_bfloat16>(buf, n);
  if (!p16In) ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(pair, p16, n);
  PAIR16 = true;
  blocks16(reinterpret_cast<float*>(p16));
  PAIR16 = false;
  if (p16Out) ef2FromBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(p16, pair, n);
}
#else
;
#endif

// the language model's per-pass dropout on the released models: biohub's own ESMFold2Processor.fold (esm 3.4.1 and
// 3.5.0) sets lm_dropout 0.3 (processor.py _lm_dropout_context): lm_encoder.lm_dropout, a fresh mask each pass, over the
// checkpoints' 0.25 (meta/lmDropout), which only a bare model.forward reads. This port folds as that fold() does
// (2026-12-03). NOT the experimental tier's default: ef2-fast-600m/300m are Synthyra's checkpoints, folded by FastPLMs
// with its config's lm_dropout 0.0 (inference.cuh resolvedLmDropout reads meta/lmDropout there); --lm-dropout=P still
// asks for one mask a fold over z_init's language-model term (zInitLmDropout)
constexpr float EF2_FOLD_LM_DROPOUT = 0.3f;
// a pass's own z_init where the full ESMFold2's MSA encoder draws a fresh subsample every pass (ef2.cu sets it when
// the alignment is deeper than msaMaxDepth): (re)builds z_init into its argument and encodes that pass's rows over it
inline std::function<void(float*, int)> EF2_PASS_MSA;
// Hopper's kernels for the work around the blocks, once a pass (pass90_tu.cu): the pair-weighted averaging (msa16.cuh), and the recycle's
// dropout, LayerNorm, projection and decay (foldingTrunk). Off: --define=LF_EF2_PWA90=0, --define=LF_EF2_REC90=0
#ifndef LF_EF2_PWA90
#define LF_EF2_PWA90 1
#endif
#ifndef LF_EF2_REC90
#define LF_EF2_REC90 1
#endif
#ifndef LF_EF2_RECYCLE80
#define LF_EF2_RECYCLE80 0
#endif
#if LF_EF2_RECYCLE80 && defined(LF_EF2_MAIN_TU)
#include "recycle80.cuh"
#endif
#if defined(LF_EF2_MAIN_TU)                      // (the unit is cf-ef2's: msap and bioemu2, on these headers, do not link it)
#include "pass90.h"
#define LF_EF2_PWA90_HERE LF_EF2_PWA90
#define LF_EF2_REC90_HERE LF_EF2_REC90
#else
#define LF_EF2_PWA90_HERE 0
#define LF_EF2_REC90_HERE 0
#endif
#if LF_EF2_REC90_HERE
inline const half* recycleProjection90() {
  static std::map<const half*, half*> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  const half* w = Fh("recycle/projection");
  auto it = packed.find(w);
  if (it == packed.end()) { half* p = wpool<half>(256 * 256); pass90::packProjection(w, p, STREAM); it = packed.emplace(w, p).first; }
  return it->second;
}
#endif
// the full ESMFold2's z_init as the encoder leaves it, bf16 (ef2.cu, LF_EF2_ZI16): the recycle reads it as it is, where it was widened
// into zInitP and read back from there. Null: zInitP
inline const __nv_bfloat16* EF2_ZI16 = nullptr;
// deterministic: no random draw (grad/test_ef2trunk.cu's comparison against af3-any-model; a fold never sets it)
LF_ONCE_EF2T void foldingTrunk(int T, int C, const float* zInitP, float* z, int loops, bool check,
                         const float* lmZ = nullptr, uint64_t seed = 0, const float* lmHost = nullptr,
                         bool deterministic = false, float lmDropout = EF2_FOLD_LM_DROPOUT)
#if LF_BODY_EF2T
{
#if LF_EF2_MX8_SM12 && defined(LF_EF2_MAIN_TU)
  ef2mx8::warm(STREAM);
#endif
  size_t P = (size_t)T * T;
  float* mask = scratch<float>("trunk.mask", P);
  fillK<<<blocks(P), 256, 0, STREAM>>>(mask, 1.f, P);      // every token is real (the token mask is all ones)
  tri90::ONES_MASK = mask;                                 // (the Hopper input kernel then reads no mask: times 1 is exact)
  if (parcaeRecycle()) {
    // the released models (ESMFold2, ESMFold2-Fast): z starts as noise; each pass refines a dropped-out copy of
    // the language model's pair through its own pair-only blocks, injects z_init plus that, LayerNorm'd and
    // projected, into a per-channel decay of z, and runs the trunk; after the last pass the readout and the
    // coda (biohub's modeling_esmfold2.py _run_one_loop and forward)
    if (!zInitP || (!lmZ && !lmHost)) { fprintf(stderr, "the parcae recycle needs z_init and the language model's pair whole\n"); lfExit(1); }
    // deterministic: no dropout and a zero initial state - af3-any-model's reading (its recycle starts from zeros),
    // and with its LM_PAIR_DROPOUT set to 0 a fold the two can compare tensor for tensor
    const float p = deterministic ? 0.f : lmDropout;
    const int blocksN = (int)M.meta("meta/blocks"), lmBlocks = (int)M.meta("meta/lmEncoderBlocks"),
              codaBlocks = (int)M.meta("meta/codaBlocks");
    if (deterministic) CK(cudaMemsetAsync(z, 0, P * C * 4, STREAM));
    else truncNormalK<<<blocks(P * C), 256, 0, STREAM>>>(z, P * C, sqrtf(2.f / (5.f * C)), seed ^ 0x5eedull);
    const bool p16 = ef2Pair16(T, C);
    const bool p16Lm = p16 && lmBlocks > 0 && !lmHost && C == 256;
    if (EF2_ZI16 && !p16Lm) { fprintf(stderr, "a bf16 z_init is the 16-bit recycle's\n"); lfExit(1); }
    // z between passes as the bf16 pair alone: from the second pass on, z (f32) was always just widened from the blocks'
    // bf16 pair, so the decay reading that pair (decayUpdate16K) computes the same bits - and the widening after each
    // pass's blocks and the decay's f32 traffic go. The language-model encoder then takes a bf16 buffer of its own
    // ("ef2.p16lm"), since z now lives in "ef2.p16" across its pass. The first pass's decay reads the f32 noise as before;
    // the last pass widens for the readout. Byte-identical.
    const bool zLoop = p16Lm && blocksN > 0 && roomFor(P * C * 2, {"ef2.p16lm"});
    const char* lmBuf = zLoop ? "ef2.p16lm" : "ef2.p16";
    __nv_bfloat16* p16Buf = p16 ? scratch<__nv_bfloat16>("ef2.p16", P * C) : nullptr;
    __nv_bfloat16* lmBuf16 = zLoop ? scratch<__nv_bfloat16>(lmBuf, P * C) : p16Buf;
    float* inject = p16Lm ? nullptr : scratch<float>("trunk.inject", P * C);
#if LF_EF2_REC90_HERE
    // the language model's pair with the dropout's 1 / (1 - p) in it, bf16: each pass then only drops values, and reads half the bytes
    const bool rec90 = zLoop && hopperKernels();
    __nv_bfloat16* lmScaled = rec90 && p > 0.f && loops > 1 && roomFor(P * C * 2, {"ef2.lmdrop"}) ? scratch<__nv_bfloat16>("ef2.lmdrop", P * C) : nullptr;
    if (lmScaled) pass90::dropoutScaled(lmZ, lmScaled, P * C, p, STREAM);
#endif
    size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));
    float* xn = scratch<float>("trunk.xn", chunk * C); float* y = scratch<float>("trunk.y", chunk * C);
    for (int loop = 0; loop < loops; ++loop) {
      if (loop > 0 && EF2_PASS_MSA) EF2_PASS_MSA(const_cast<float*>(zInitP), loop);   // (pass 0's: before the trunk)
      if (p16Lm) {
        size_t n = P * C;
        // (without dropout every pass gives the encoder the same input: its output, in a buffer of its own, stands from the first)
        if (loop == 0 || p > 0.f || !zLoop) {
#if LF_EF2_REC90_HERE
          if (lmScaled) pass90::dropout(lmScaled, lmBuf16, n, p, seed, 1000 + loop, STREAM);
          else
#endif
          if (p > 0.f) dropoutK<__nv_bfloat16><<<blocks(n), 256, 0, STREAM>>>(lmZ, lmBuf16, n, p, seed, 1000 + loop);
          else ef2ToBf16K<<<blocks((n & 3) == 0 ? (n >> 2) : n), 256, 0, STREAM>>>(lmZ, lmBuf16, n);
          trunkBlocks(nullptr, mask, T, C, "lmEncoder/blocks", 0, lmBlocks, true, false, lmBuf);
        }
      } else {
        if (lmHost) {                                 // (parked in host memory: copied in, then dropped out in place)
          CK(cudaMemcpyAsync(inject, lmHost, P * C * 4, cudaMemcpyHostToDevice, STREAM));
          if (p > 0.f) dropoutK<<<blocks(P * C), 256, 0, STREAM>>>(inject, inject, P * C, p, seed, 1000 + loop);
        } else if (p > 0.f) dropoutK<<<blocks(P * C), 256, 0, STREAM>>>(lmZ, inject, P * C, p, seed, 1000 + loop);
        else CK(cudaMemcpyAsync(inject, lmZ, P * C * 4, cudaMemcpyDeviceToDevice, STREAM));
        trunkBlocks(inject, mask, T, C, "lmEncoder/blocks", 0, lmBlocks);
        if (check) {                       // (the released model's seams: ef2/oracle_full.py, biohub's model.py)
          const std::string k = "o/loop" + std::to_string(loop);
          checkOracle(("pass " + std::to_string(loop) + " lm encoder").c_str(), inject, P * C, k + "/lmenc");
          checkOracle(("pass " + std::to_string(loop) + " msa encoder").c_str(), zInitP, P * C, k + "/msa");
        }
        addK<<<ef2Vec4Blocks(P * C), 256, 0, STREAM>>>(inject, zInitP, P * C);
        if (check) checkOracle(("pass " + std::to_string(loop) + " inject").c_str(), inject, P * C, "o/loop" + std::to_string(loop) + "/inject");
      }
      size_t from = 0;
#if LF_EF2_REC90_HERE
      if (rec90 && loop > 0) {
        const float *sc = F("recycle/norm/scale"), *of = F("recycle/norm/offset"), *decay = F("recycle/decay");
        const half* W = recycleProjection90();
        if (EF2_ZI16) pass90::recycle(lmBuf16, EF2_ZI16, sc, of, W, decay, p16Buf, P, STREAM);
        else pass90::recycle(lmBuf16, zInitP, sc, of, W, decay, p16Buf, P, STREAM);
        from = P;
      }
#endif
#if LF_EF2_RECYCLE80 && defined(LF_EF2_MAIN_TU)
      // Hopper has first refusal. Pass zero still decays the original float noise.
      if (from == 0 && zLoop && loop > 0 && C == 256 && lmBuf16 != p16Buf) {
        if (EF2_ZI16 ? recycle80::run(lmBuf16, EF2_ZI16, p16Buf, P)
                     : recycle80::run(lmBuf16, zInitP, p16Buf, P)) from = P;
      }
#endif
      for (size_t r0 = from; r0 < P; r0 += chunk) {
        size_t r = std::min(chunk, P - r0);
        // (--fast, the language model's pair bf16: the normed rows f16 into the projection on the f16 tensor cores, where
        // they were f32 rows on TF32 - an approximation at the trunk's own activation precision)
        if (p16Lm) {
          half* xnh = reinterpret_cast<half*>(xn);
          if (EF2_ZI16) recycleNormBf16K<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
              lmBuf16 + r0 * C, EF2_ZI16 + r0 * C, xnh, r, F("recycle/norm/scale"), F("recycle/norm/offset"));
          else recycleNormBf16K<<<(unsigned)((r + 7) / 8), 256, 0, STREAM>>>(
              lmBuf16 + r0 * C, zInitP + r0 * C, xnh, r, F("recycle/norm/scale"), F("recycle/norm/offset"));
          gemmHPre(xnh, Fh("recycle/projection"), y, r, C, C);
        } else {
          layerNorm(inject + r0 * C, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
          gemm(xn, F("recycle/projection"), y, r, C, C);
        }
        size_t rc = r * C;
        if (zLoop && loop > 0)
          decayUpdate16K<<<blocks(rc), 256, 0, STREAM>>>(p16Buf + r0 * C, y, F("recycle/decay"), r, C);
        else
          decayUpdateK<<<blocks((C & 3) == 0 ? (rc >> 2) : rc), 256, 0, STREAM>>>(
              z + r0 * C, y, F("recycle/decay"), r, C, (p16 && blocksN > 0) ? p16Buf + r0 * C : nullptr);
      }
      if (check) checkOracle(("pass " + std::to_string(loop) + " trunk in").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/in");
      trunkBlocks(z, mask, T, C, "blocks", 0, blocksN, p16 && blocksN > 0, !zLoop || loop == loops - 1);
      if (check) checkOracle(("pass " + std::to_string(loop) + " trunk out").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/out");
    }
    const bool p16Coda = p16 && codaBlocks > 0;
    for (size_t r0 = 0; r0 < P; r0 += chunk) {          // the readout, a chunk of rows at a time, in place
      size_t r = std::min(chunk, P - r0);
      gemm(z + r0 * C, F("readout"), y, r, C, C);
      if (p16Coda) {
        size_t rc = r * C;
        ef2ToBf16K<<<blocks((rc & 3) == 0 ? (rc >> 2) : rc), 256, 0, STREAM>>>(y, p16Buf + r0 * C, rc);
      } else {
        CK(cudaMemcpyAsync(z + r0 * C, y, r * C * 4, cudaMemcpyDeviceToDevice, STREAM));
      }
    }
    trunkBlocks(z, mask, T, C, "coda/blocks", 0, codaBlocks, p16Coda, true);
    return;
  }
  CK(cudaMemsetAsync(z, 0, P * C * (EF2_Z16 ? 2 : 4), STREAM));
  size_t chunk = std::min<size_t>(P, ((size_t)64 << 20) / (4 * (size_t)C));   // the recycle row by row, 64 MB at a time
  float* xn = scratch<float>("trunk.xn", chunk * C);
  float* zc = EF2_Z16 ? scratch<float>("trunk.zc", chunk * C) : nullptr;      // (a bf16 z's rows, widened)
  __nv_bfloat16* z16 = reinterpret_cast<__nv_bfloat16*>(z);
  int blocksN = (int)M.meta("meta/blocks");
  for (int loop = 0; loop < loops; ++loop) {
    for (size_t r0 = 0; r0 < P; r0 += chunk) {
      size_t r = std::min(chunk, P - r0);
      if (EF2_Z16) {
        ef2FromBf16K<<<ef2Vec4Blocks(r * C), 256, 0, STREAM>>>(z16 + r0 * C, zc, r * C);
        layerNorm(zc, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemm(xn, F("recycle/projection"), zc, r, C, C);
        ef2ToBf16K<<<ef2Vec4Blocks(r * C), 256, 0, STREAM>>>(zc, z16 + r0 * C, r * C);
        continue;
      }
      if (FAST && !check) {
        half* xnh = reinterpret_cast<half*>(xn);
        layerNorm<half>(z + r0 * C, xnh, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemmHPre(xnh, Fh("recycle/projection"), z + r0 * C, r, C, C);
      } else {
        layerNorm(z + r0 * C, xn, r, C, F("recycle/norm/scale"), F("recycle/norm/offset"));
        gemm(xn, F("recycle/projection"), z + r0 * C, r, C, C);
      }
    }
    if (zInitP && EF2_Z16) { fprintf(stderr, "a bf16 trunk pair takes the streamed z_init\n"); lfExit(1); }
    if (zInitP) addK<<<ef2Vec4Blocks(P * C), 256, 0, STREAM>>>(z, zInitP, P * C);
    else zInitAddStreamed(z, T, C);
    if (check) checkOracle(("trunk pass " + std::to_string(loop) + " in").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/in");
    // (a CUDA graph of the 24 blocks, replayed for passes after the first, measured no faster: 453
    // against 455 ms of trunk at 261 tokens; the GPU is busy, the launches are not the cost)
    if (check) for (int b = 0; b < blocksN; ++b) trunkBlock(z, mask, T, C, "blocks", b);   // (an oracle reads f32)
    else trunkBlocks(z, mask, T, C, "blocks", 0, blocksN);
    if (check) checkOracle(("trunk pass " + std::to_string(loop) + " out").c_str(), z, P * C, "o/loop" + std::to_string(loop) + "/out");
  }
}
#else
;
#endif

// the distogram's bias on (z + z^T) W: the export's, or af3-any-model's half_logits bias (f/distogram/halfBias), which
// AF3 adds to each side of half + half^T - so twice - doubled once here (a derived weight, forgotten with the others)
inline const float* distogramBias() {
  if (!M.has("f/distogram/halfBias") || M.meta("f/distogram/halfBias") == 0) return F("distogram/bias");
  static float* doubled = nullptr;
  static const bool hook = (FORGET_HOOKS.push_back([] { if (doubled) CK(cudaFree(doubled)); doubled = nullptr; }), true);
  (void)hook;
  if (!doubled) {
    const int n = (int)dimOf("f/distogram/bias", 0);
    CK(keptMalloc(&doubled, n * sizeof(float)));
    CK(cudaMemcpyAsync(doubled, F("distogram/bias"), n * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    const float two = 2.f;
    CB(cublasSscal(H, n, &two, doubled, 1));
  }
  return doubled;
}
inline void distogram(const float* z, int T, int C, float* logits) {
  size_t P = (size_t)T * T; int Bn = (int)dimOf("f/distogram/weights", 1);
  float* zs = scratch<float>("dg.sym", P * C);
  symmetriseK<<<blocks(P * C), 256, 0, STREAM>>>(z, zs, T, C);
  gemm(zs, F("distogram/weights"), logits, P, C, Bn);
  addBias(logits, distogramBias(), P, Bn);
}
#endif  // LF_EF2_BONDS_ONLY
