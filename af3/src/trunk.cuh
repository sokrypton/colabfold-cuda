// The trunk: embedder, template stack, MSA stack, pairformer, distogram.
// Transcribed from src/af3/trunk/{embedder,template,msa,pairformer,trunk}-reference.js.
#pragma once
#include "kshard.h"
#include <optional>
#include "pairtrack.cuh"
#include "tmpl90.cuh"
#include "emb12.cuh"
#define TMPL64_AF3_HOST
#include "tmpl64.cuh"
#include "upswiglu90.cuh"
#include "msapwa90.cuh"
#include "st90.cuh"
#include "sharded.cuh"
#include "constraints.cuh"
#include "opmhad64_i8.cuh"
#include "opm_rhad64_i4.cuh"
#include "../../cpp/featurise/msa_draw.h"
#include "deep_msa_plan.h"
#include "../../cpp/featurise/chai_cyclic.h"
#include "cyclic_period.cuh"

// which rows a trunk pass reads (cpp/featurise/msa_draw.h, shared/af3/msa-draw.js): "slot", every fold's default -
// AF3's fresh draw every pass (chai-1: its prefix), each chain's gaps in a drawn row then filled from that chain's own
// undrawn rows; "pass" is AlphaFold 3's own draw (--msa-draw=pass); "prefix", the first rows, is set by grad/'s
// template and embedder tests and its trainer, whose oracles keep them. Protenix keeps its own (msaNativeRows)
inline std::string MSA_DRAW = "slot";

// acc += work - base (an update run on a copy of its input, added as a difference: chai-1's parallel blocks)
template <class T>
__global__ void scaleRowsK(T* x, const float* mask, size_t rows, int C, T* y = nullptr)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (std::is_same_v<T, half>) {
    if ((C & 7) == 0 && rows * (C >> 3) < (1ull << 32)) {
      unsigned c8 = (unsigned)(C >> 3), u = (unsigned)t;
      if (u >= (unsigned)rows * c8) return;
      float m = mask[u / c8];
      // (a row whose mask is 1 is left as it is - x * 1 - without reading or writing it: chai-1's alignment values, 1 GB a
      // block at 7,841 rows x 261 tokens, of which the masked rows are a fraction)
      if (m == 1.f) return;
      half2 mh = __float2half2_rn(m);
      auto scale8 = [&](half* p) {
        uint4 v = reinterpret_cast<const uint4*>(p)[u];
        half2* h = reinterpret_cast<half2*>(&v);
        h[0] = __hmul2(h[0], mh); h[1] = __hmul2(h[1], mh); h[2] = __hmul2(h[2], mh); h[3] = __hmul2(h[3], mh);
        reinterpret_cast<uint4*>(p)[u] = v;
      };
      scale8(x);
      if (y) scale8(y);
      return;
    }
  }
  if (t < rows * C) {
    float m = mask[t / C];
    x[t] = fromF<T>(toF(x[t]) * m);
    if (y) y[t] = fromF<T>(toF(y[t]) * m);
  }
}
#else
;
#endif
template <class T>
inline void scaleRows(T* x, const float* mask, size_t rows, int C, T* y = nullptr) {
  size_t gw = std::is_same_v<T, half> && (C & 7) == 0 && rows * (C >> 3) < (1ull << 32) ? rows * (C >> 3) : rows * C;
  scaleRowsK<T><<<blocks(gw), 256, 0, STREAM>>>(x, mask, rows, C, y);
}
// chai-1's PARALLEL pair track (af3-any-model modules.py, PairFormerIteration under chai): every update reads the
// stage's input z0 and they are summed, z = z0 + f1(z0) + f2(z0) + ..., where AlphaFold 3 applies them one after
// another. Each update after the first reads a copy of z0 and adds its residual into the pair (pairtrack.cuh's
// RESIDUAL_INTO): one copy a block and no difference taken - trunk 910 -> 714 ms on 5CAJ against a copy of z0
// and a difference per update. The ending-node triangle attention's output is NOT transposed back under chai
// (its fused attention concatenates [dir0(i,j), dir1(j,i)] before one output projection), so its residual goes
// in untransposed: AlphaFold 3's ending-node update at (j, i) is chai's at (i, j).
#ifndef LF_CHAI1_PARFAST
#define LF_CHAI1_PARFAST 0
#endif
#ifndef LF_CHAI1_CONF_FAST           // the confidence head's pairformer
#define LF_CHAI1_CONF_FAST 1
#endif
#ifndef LF_CHAI1_PARFAST_MSA         // the pair updates of the MSA stack
#define LF_CHAI1_PARFAST_MSA LF_CHAI1_PARFAST
#endif
#ifndef LF_CHAI1_PARFAST_FORK        // the single track's logits on their own stream
#define LF_CHAI1_PARFAST_FORK LF_CHAI1_PARFAST
#endif
enum class PairUpdate { TriOut, TriIn, GridRow, GridCol, Transition };
template <class T>
LF_ONCE_T void runPairUpdate(PairUpdate u, float* pair, const float* mask, int n, int C, const std::string& pre, bool swap,
                   bool divide, int transitionFactor)
#if LF_BODY_T
{
  int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
  if (u != PairUpdate::TriOut && tin90::LNH.want) tin90::lnhStandalone();
  switch (u) {
    case PairUpdate::TriOut: triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationOutgoing", true, divide); break;
    case PairUpdate::TriIn: triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationIncoming", false, divide); break;
    case PairUpdate::GridRow: gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention1", false, swap); break;
    case PairUpdate::GridCol: gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention2", true, swap); break;
    case PairUpdate::Transition: transition<T>(pair, (size_t)n * n, C, transitionFactor, pre + ".pairTransition"); break;
  }
}
#else
;
#endif
template <class T>
void parallelPairUpdates(float* pair, const float* mask, int n, int C, const std::string& pre, bool swap, bool divide,
                         int transitionFactor, std::initializer_list<PairUpdate> updates) {
  // (the block's input at the pair's own width: bf16 under PAIR16)
  size_t pc = (size_t)n * n * C, e = PAIR16 ? 2 : 4;
  float* base = scratch<float>("par.base", (pc * e + 3) / 4);
  CK(cudaMemcpyAsync(base, pair, pc * e, cudaMemcpyDeviceToDevice, STREAM));
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
  mx8go12::ChaiJoinGuard chaiJoinGuard;
  if constexpr (std::is_same_v<T, half>) {
    bool hasRow = false, hasCol = false;
    for (PairUpdate u : updates) {
      if (u == PairUpdate::GridRow) hasRow = true;
      if (u == PairUpdate::GridCol) hasCol = true;
    }
    if (hasRow && hasCol) chaiJoinGuard.arm(pair, n, C, pre + ".pairAttention1", pre + ".pairAttention2");
  }
#endif
  bool first = true;
  for (PairUpdate u : updates) {
    if (first && u != PairUpdate::GridCol) {     // the first runs on the pair itself
      runPairUpdate<T>(u, pair, mask, n, C, pre, swap, divide, transitionFactor);
      first = false; continue;
    }
    first = false;
    // reading the block's input, adding into the pair (into()); the ending-node attention untransposed
    RESIDUAL_INTO = pair; RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
    runPairUpdate<T>(u, base, mask, n, C, pre, swap, divide, transitionFactor);
    RESIDUAL_INTO = nullptr; RESIDUAL_UNTRANSPOSED = false;
  }
}

// (Y: the pair's 16-bit storage, or bf16 where a kernel set holds a pair of its own in it - tmpl64.cuh)
template <class Y>
__global__ void toBf16K(const float* x, Y* y, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = fromF<Y>(x[i]);
}
#else
;
#endif
template <class X>
__global__ void fromBf16K(const X* x, float* y, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) reinterpret_cast<float4*>(y)[i] = pairLd4<X>(reinterpret_cast<const float*>(x), i << 2);
    return;
  }
  if (i < n) y[i] = toF(x[i]);
}
#else
;
#endif
// ---------------------------------------------------------------- embedder
// pair[i][j] = left[i] + right[j] (+ optional constant row prev0[c] on pass 0)
template <class PT = float>
__global__ void outerSumK(const float* left, const float* right, float* pair, int n, int C, const float* prev0 = nullptr)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2);
    if (t >= (size_t)n * n * c4) return;
    int c = (int)(t % c4) << 2; size_t ij = t / c4; int i = (int)(ij / n), j = (int)(ij % n);
    float4 l = *(const float4*)(left + (size_t)i * C + c);
    float4 r = *(const float4*)(right + (size_t)j * C + c);
    float4 s = make_float4(l.x + r.x, l.y + r.y, l.z + r.z, l.w + r.w);
    if (prev0) {
      float4 p0 = __ldg(reinterpret_cast<const float4*>(prev0 + c));
      if constexpr (!std::is_same_v<PT, float>) {
        s.x = toF(fromF<PT>(s.x)) + p0.x;
        s.y = toF(fromF<PT>(s.y)) + p0.y;
        s.z = toF(fromF<PT>(s.z)) + p0.z;
        s.w = toF(fromF<PT>(s.w)) + p0.w;
      } else {
        s.x += p0.x; s.y += p0.y; s.z += p0.z; s.w += p0.w;
      }
    }
    pairSt4<PT>(pair, t << 2, s);
    return;
  }
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  float s = left[(size_t)i * C + c] + right[(size_t)j * C + c];
  if (prev0) {
    if constexpr (!std::is_same_v<PT, float>) s = toF(fromF<PT>(s)) + prev0[c];
    else s += prev0[c];
  }
  pairSt<PT>(pair, t, s);
}
#else
;
#endif
// rows [r0, r0 + cnt) of the pair (as pair rows i*n+j) = left[i] + right[j] + add[row]
template <class PT = float>
__global__ void outerSumRowsK(const float* left, const float* right, const float* add, float* pair, size_t r0, size_t cnt,
                              int n, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2);
    if (t >= cnt * c4) return;
    int c = (int)(t % c4) << 2; size_t ij = r0 + t / c4; size_t i = ij / n, j = ij % n;
    float4 l = *(const float4*)(left + i * C + c);
    float4 r = *(const float4*)(right + j * C + c);
    float4 a = *(const float4*)(add + (t << 2));
    pairSt4<PT>(pair, r0 * C + (t << 2), make_float4(l.x + r.x + a.x, l.y + r.y + a.y, l.z + r.z + a.z, l.w + r.w + a.w));
    return;
  }
  if (t >= cnt * C) return;
  int c = (int)(t % C); size_t ij = r0 + t / C; size_t i = ij / n, j = ij % n;
  pairSt<PT>(pair, r0 * C + t, left[i * C + c] + right[j * C + c] + add[t]);
}
#else
;
#endif
// AF3's relative encoding, 139 one-hot columns, folded straight into its projection: each
// pair adds the four or five weight rows its one-hot selects.
template <class PT = float>
__global__ void relativeEncodingK(const int* residueIndex, const int* tokenIndex, const int* asymId,
                                  const int* entityId, const int* symId, const float* Wpos, float* pair,
                                  int n, int C, int maxIdx, int maxChain, size_t t0 = 0, size_t tEnd = 0,
                                  bool residueGate = false, const float* cyclicPeriod = nullptr)
#if LF_OWN(0)
{
  // [t0, tEnd): the elements this launch covers (a sharded pair's held rows); tEnd 0, all of them
  size_t end = tEnd ? tEnd : (size_t)n * n * C;
  if ((C & 3) == 0 && (t0 & 3) == 0 && (end & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (end >> 2)) return;
    size_t c4 = (size_t)(C >> 2), ij = t4 / c4;
    int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    int positionBins = 2 * maxIdx + 2;
    auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
    bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
    int dRes = residueIndex[i] - residueIndex[j];
    if (sameChain && cyclicPeriod) dRes = wrapBoltz2Cyclic(dRes, cyclicPeriod[j]);
    int offset = clamp(dRes + maxIdx, 2 * maxIdx);
    // (helixfold3, relposSameResidue: the position block gated on an equal residue index in ANY chain)
    int c0 = (residueGate ? residueIndex[i] == residueIndex[j] : sameChain) ? offset : 2 * maxIdx + 1;
    bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
    int tokenOffset = clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx);
    int c1 = positionBins + (sameResidue ? tokenOffset : 2 * maxIdx + 1);
    int relChain = clamp(symId[i] - symId[j] + maxChain, 2 * maxChain);
    int c3 = positionBins * 2 + 1 + (sameEntity ? relChain : 2 * maxChain + 1);
    float4 w0 = *(const float4*)(Wpos + (size_t)c0 * C + c);
    float4 w1 = *(const float4*)(Wpos + (size_t)c1 * C + c);
    float4 w3 = *(const float4*)(Wpos + (size_t)c3 * C + c);
    float4 v = make_float4(w0.x + w1.x + w3.x, w0.y + w1.y + w3.y, w0.z + w1.z + w3.z, w0.w + w1.w + w3.w);
    if (sameEntity) {
      float4 we = *(const float4*)(Wpos + (size_t)(positionBins * 2) * C + c);
      v.x += we.x; v.y += we.y; v.z += we.z; v.w += we.w;
    }
    float4 p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= end) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  int positionBins = 2 * maxIdx + 2;
  auto clamp = [](int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); };
  bool sameChain = asymId[i] == asymId[j], sameEntity = entityId[i] == entityId[j];
  int dRes = residueIndex[i] - residueIndex[j];
  if (sameChain && cyclicPeriod) dRes = wrapBoltz2Cyclic(dRes, cyclicPeriod[j]);
  int offset = clamp(dRes + maxIdx, 2 * maxIdx);
  int c0 = (residueGate ? residueIndex[i] == residueIndex[j] : sameChain) ? offset : 2 * maxIdx + 1;
  bool sameResidue = sameChain && residueIndex[i] == residueIndex[j];
  int tokenOffset = clamp(tokenIndex[i] - tokenIndex[j] + maxIdx, 2 * maxIdx);
  int c1 = positionBins + (sameResidue ? tokenOffset : 2 * maxIdx + 1);
  int relChain = clamp(symId[i] - symId[j] + maxChain, 2 * maxChain);
  int c3 = positionBins * 2 + 1 + (sameEntity ? relChain : 2 * maxChain + 1);
  float v = Wpos[(size_t)c0 * C + c] + Wpos[(size_t)c1 * C + c] + Wpos[(size_t)c3 * C + c];
  if (sameEntity) v += Wpos[(size_t)(positionBins * 2) * C + c];
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + v);
}
#else
;
#endif
// chai-1's relative encoding (af3-any-model evoformer.py): two 67-class one-hots, the residue separation (same
// chain: clip(ri_i - ri_j + 33, 0, 65), else 66) and the token separation (same residue of the same chain:
// clip(ti_i - ti_j + 32, 0, 65), else 66), through a BIASED linear - its frozen single-chain token-pair columns
// are in the bias. Blob revision 3 adds what that bias holds only at its single-chain classes: RelativeChain and
// RelativeEntity, rows ce[rchain] + ce[6 + rent] of a [9, C] table (rel_e = entity_i - entity_j; rchain 5 across
// entities, else clip(sym_i - sym_j + 2, 0, 4); rent clip(rel_e + 1, 0, 2)) - and the trunk half of the declared-bond
// projection, bond[i][j] * Wbond (chai1_bond_trunk). Either absent (revision 2, or no bond declared) adds nothing.
template <class PT = float>
__global__ void chaiRelativeEncodingK(const int* __restrict__ residueIndex, const int* __restrict__ tokenIndex,
                                      const int* __restrict__ cyclicPeriod,
                                      const int* __restrict__ asymId, const int* __restrict__ entityId,
                                      const int* __restrict__ symId, const float* __restrict__ Wpos,
                                      const float* __restrict__ bias, const float* __restrict__ ce,
                                      const float* __restrict__ bond, const float* __restrict__ Wbond,
                                      float* __restrict__ pair, int n, int C)
#if LF_OWN(0)
{
  auto clip = [](int v) { return v < 0 ? 0 : (v > 65 ? 65 : v); };
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (size_t)n * n * c4) return;
    int c = (int)(t4 % c4) << 2; size_t ij = t4 / c4; int i = (int)(ij / n), j = (int)(ij % n);
    int ai = __ldg(asymId + i), aj = __ldg(asymId + j);
    int ri = __ldg(residueIndex + i), rj = __ldg(residueIndex + j);
    bool sameChain = ai == aj;
    int rss = lf::chaiSequenceSeparationClass(ri, rj, sameChain,
      cyclicPeriod ? __ldg(cyclicPeriod + i) : 0, cyclicPeriod ? __ldg(cyclicPeriod + j) : 0);
    int rts = sameChain && ri == rj ? clip(__ldg(tokenIndex + i) - __ldg(tokenIndex + j) + 32) : 66;
    float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
    float4 w0 = __ldg(reinterpret_cast<const float4*>(Wpos + (size_t)rss * C + c));
    float4 w1 = __ldg(reinterpret_cast<const float4*>(Wpos + (size_t)(67 + rts) * C + c));
    float4 v = make_float4(b4.x + w0.x + w1.x, b4.y + w0.y + w1.y, b4.z + w0.z + w1.z, b4.w + w0.w + w1.w);
    if (ce) {
      int relE = __ldg(entityId + i) - __ldg(entityId + j), relS = __ldg(symId + i) - __ldg(symId + j) + 2;
      int rchain = relE != 0 ? 5 : (relS < 0 ? 0 : relS > 4 ? 4 : relS);
      int rent = relE + 1 < 0 ? 0 : relE + 1 > 2 ? 2 : relE + 1;
      float4 ce0 = __ldg(reinterpret_cast<const float4*>(ce + (size_t)rchain * C + c));
      float4 ce1 = __ldg(reinterpret_cast<const float4*>(ce + (size_t)(6 + rent) * C + c));
      v.x += ce0.x + ce1.x; v.y += ce0.y + ce1.y; v.z += ce0.z + ce1.z; v.w += ce0.w + ce1.w;
    }
    if (bond && Wbond) {
      float bnd = __ldg(bond + ij);
      float4 wb = __ldg(reinterpret_cast<const float4*>(Wbond + c));
      v.x += bnd * wb.x; v.y += bnd * wb.y; v.z += bnd * wb.z; v.w += bnd * wb.w;
    }
    float4 p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  bool sameChain = asymId[i] == asymId[j];
  int rss = lf::chaiSequenceSeparationClass(residueIndex[i], residueIndex[j], sameChain,
    cyclicPeriod ? cyclicPeriod[i] : 0, cyclicPeriod ? cyclicPeriod[j] : 0);
  int rts = sameChain && residueIndex[i] == residueIndex[j] ? clip(tokenIndex[i] - tokenIndex[j] + 32) : 66;
  float v = bias[c] + Wpos[(size_t)rss * C + c] + Wpos[(size_t)(67 + rts) * C + c];
  if (ce) {
    int relE = entityId[i] - entityId[j], relS = symId[i] - symId[j] + 2;
    int rchain = relE != 0 ? 5 : (relS < 0 ? 0 : relS > 4 ? 4 : relS);
    int rent = relE + 1 < 0 ? 0 : relE + 1 > 2 ? 2 : relE + 1;
    v += ce[(size_t)rchain * C + c] + ce[(size_t)(6 + rent) * C + c];
  }
  if (bond && Wbond) v += bond[ij] * Wbond[c];
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + v);
}
#else
;
#endif
// chai-1's MSA features (af3-any-model featurization.py create_msa_feat, chai1): 41 columns per row and token,
// [is_paired | source one-hot (6; row 0 class 4, else 2) | deletion value | has deletion | one_hot(msa, 32)],
// through a BIASED linear, plus the recycled single's projection. is_paired (af3-any-model 7cc3165): a homolog row of
// the PAIRED block (0 < s < pairedRows), on a live token whose chain has a hit in that row (a live non-gap entry) and
// whose row's first token's chain has one too - `chainHit` below; "covers more than one chain" marked every row of a
// complex, since AF3 lays the unpaired rows side by side.
__global__ void chaiChainHitK(const int* rows, const float* msaMask, const int* asymId, int* chainHit, size_t count, int n,
                              int chains)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count) return;
  size_t s = t / n; int k = (int)(t % n);
  if (msaMask[t] != 0 && rows[t] != 21) chainHit[s * chains + asymId[k]] = 1;
}
#else
;
#endif
template <class MT = float>
__global__ void chaiMsaEmbedK(const int* __restrict__ rows, const float* __restrict__ deletion,
                              const float* __restrict__ msaMask, const int* __restrict__ asymId,
                              const int* __restrict__ chainHit, int chains, int pairedRows,
                              const int* __restrict__ isLigand, const float* __restrict__ Wmsa,
                              const float* __restrict__ bias, const float* __restrict__ fromSingle,
                              float* __restrict__ msa, size_t count, int n, int C,
                              const int* __restrict__ source = nullptr, const int* __restrict__ pairedCell = nullptr)
#if LF_OWN(0)
{
  if constexpr (std::is_same_v<MT, __nv_bfloat16> && LF_NEVER_INT8) LF_TRAP      // (msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= count * c4) return;
    int c = (int)(t4 % c4) << 2; size_t row = t4 / c4; int token = (int)(row % n); size_t s = row / n;
    bool paired = pairedCell ? __ldg(pairedCell + row) != 0
               : s > 0 && s < (size_t)pairedRows && __ldg(msaMask + row) != 0
               && __ldg(chainHit + s * chains + __ldg(asymId + token)) && __ldg(chainHit + s * chains + __ldg(asymId));
    float d = __ldg(deletion + row);
    int code = __ldg(rows + row);
    if (isLigand && __ldg(isLigand + token)) code = s == 0 ? 20 : 31;
    int srcIdx = pairedCell ? __ldg(source + row) : s == 0 ? 4 : source ? __ldg(source + s) : 2;
    float ad = atanf(d / 3.f) * (2.f / 3.14159265358979f);
    float cd = fminf(fmaxf(d, 0.f), 1.f);
    float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + c));
    float4 wp = paired ? __ldg(reinterpret_cast<const float4*>(Wmsa + c)) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 ws = __ldg(reinterpret_cast<const float4*>(Wmsa + (size_t)(1 + srcIdx) * C + c));
    float4 w7 = __ldg(reinterpret_cast<const float4*>(Wmsa + (size_t)7 * C + c));
    float4 w8 = __ldg(reinterpret_cast<const float4*>(Wmsa + (size_t)8 * C + c));
    float4 wc = (code >= 0 && code < 32) ? __ldg(reinterpret_cast<const float4*>(Wmsa + (size_t)(9 + code) * C + c))
                                         : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 fs = __ldg(reinterpret_cast<const float4*>(fromSingle + (size_t)token * C + c));
    msaStore4<MT>(msa, t4, make_float4(
      (b4.x + wp.x + ws.x + ad * w7.x + cd * w8.x + wc.x) + fs.x,
      (b4.y + wp.y + ws.y + ad * w7.y + cd * w8.y + wc.y) + fs.y,
      (b4.z + wp.z + ws.z + ad * w7.z + cd * w8.z + wc.z) + fs.z,
      (b4.w + wp.w + ws.w + ad * w7.w + cd * w8.w + wc.w) + fs.w));
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  int c = (int)(t % C); size_t row = t / C; int token = (int)(row % n); size_t s = row / n;
  bool paired = pairedCell ? pairedCell[row] != 0
             : s > 0 && s < (size_t)pairedRows && msaMask[row] != 0
             && chainHit[s * chains + asymId[token]] && chainHit[s * chains + asymId[0]];
  float d = deletion[row];
  int code = rows[row];
  // a non-polymer token: chai's query row carries the unknown residue (20) and every other row its mask class
  // (31), where AlphaFold 3 puts the gap on all of them (featurization.py create_msa_feat, chai1)
  if (isLigand && isLigand[token]) code = s == 0 ? 20 : 31;
  // (each cell's database and IsPairedMSA as chai-lab gives them - batch.msaSource, batch.msaPaired, chai_pool.h -
  // else each row's: the query 4, the featuriser's per-row UNIREF90 2 / BFD_UNICLUST 0)
  float v = bias[c] + (paired ? Wmsa[c] : 0.f) + Wmsa[(size_t)(1 + (pairedCell ? source[row] : s == 0 ? 4 : source ? source[s] : 2)) * C + c]
          + atanf(d / 3.f) * (2.f / 3.14159265358979f) * Wmsa[(size_t)7 * C + c]
          + fminf(fmaxf(d, 0.f), 1.f) * Wmsa[(size_t)8 * C + c]
          + (code >= 0 && code < 32 ? Wmsa[(size_t)(9 + code) * C + c] : 0.f);
  msaStore1<MT>(msa, t, v + fromSingle[(size_t)token * C + c]);
}
#else
;
#endif
// msa = one_hot(32) + clip(deletion) + atan(deletion/3)*2/pi, projected, plus the target
// feature's projection broadcast over rows.
// (width 35: an is_paired column, set on the query row (row < n) only where `pairedQuery` - boltz2
// says yes, rosettafold3 carries the column and leaves it zero - and only on a pass whose draw kept the query
// (`queryDrawn`, read on the device: a recycle pass replays as a captured graph, which would bake an argument)
template <class MT = float>
__global__ void msaEmbedK(const int* rows, const float* deletion, const float* Wmsa, const float* fromTarget,
                          float* msa, size_t count, int n, int C, int width, bool pairedQuery,
                          const float* dnMsa = nullptr, const int* isDna = nullptr, const int* queryDrawn = nullptr,
                          const int* pairedCell = nullptr)
#if LF_OWN(0)
{
  if constexpr (std::is_same_v<MT, __nv_bfloat16> && LF_NEVER_INT8) LF_TRAP      // (msa16Eligible(): bf16Kernels() && (cc == 80 || cc == 86))
  if (queryDrawn && !*queryDrawn) pairedQuery = false;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= count * c4) return;
    int c = (int)(t4 % c4) << 2; size_t row = t4 / c4; int token = (int)(row % n);
    int code = rows[row]; float d = deletion[row];
    float4 v = (code >= 0 && code < 32) ? *reinterpret_cast<const float4*>(Wmsa + (size_t)code * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    float cd = fminf(fmaxf(d, 0.f), 1.f);
    float ad = atanf(d / 3.f) * (2.f / 3.14159265358979f);
    float4 w32 = *reinterpret_cast<const float4*>(Wmsa + (size_t)32 * C + c);
    float4 w33 = *reinterpret_cast<const float4*>(Wmsa + (size_t)33 * C + c);
    float4 ft = *reinterpret_cast<const float4*>(fromTarget + (size_t)token * C + c);
    v.x += cd * w32.x + ad * w33.x + ft.x;
    v.y += cd * w32.y + ad * w33.y + ft.y;
    v.z += cd * w32.z + ad * w33.z + ft.z;
    v.w += cd * w32.w + ad * w33.w + ft.w;
    if (width > 34 && (pairedCell ? pairedCell[row] != 0 : pairedQuery && row < (size_t)n)) {
      float4 w34 = *reinterpret_cast<const float4*>(Wmsa + (size_t)34 * C + c);
      v.x += w34.x; v.y += w34.y; v.z += w34.z; v.w += w34.w;
    }
    if (dnMsa && isDna && code == 30 && isDna[token]) {
      float4 dn = *reinterpret_cast<const float4*>(dnMsa + c);
      v.x += dn.x; v.y += dn.y; v.z += dn.z; v.w += dn.w;
    }
    msaStore4<MT>(msa, t4, v);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * C) return;
  int c = (int)(t % C); size_t row = t / C; int token = (int)(row % n);
  int code = rows[row]; float d = deletion[row];
  float v = (code >= 0 && code < 32) ? Wmsa[(size_t)code * C + c] : 0.f;
  v += fminf(fmaxf(d, 0.f), 1.f) * Wmsa[(size_t)32 * C + c];
  v += atanf(d / 3.f) * (2.f / 3.14159265358979f) * Wmsa[(size_t)33 * C + c];
  if (width > 34 && (pairedCell ? pairedCell[row] != 0 : pairedQuery && row < (size_t)n)) v += Wmsa[(size_t)34 * C + c];
  // boltz2's DN row: Boltz's DNA unknown, where a DNA column reads class 30 (af3-any-model's boltz2_dn_msa)
  if (dnMsa && isDna && code == 30 && isDna[token]) v += dnMsa[c];
  msaStore1<MT>(msa, t, v + fromTarget[(size_t)token * C + c]);
}
#else
;
#endif
#if defined(LF_KSHARD_EXPLICIT) && LF_KSHARD_EXPLICIT && LF_OWN(0) && LF_KSHARD_HALF1 && LF_MSA_BF16
template __global__ void chaiMsaEmbedK<__nv_bfloat16>(const int*, const float*, const float*, const int*, const int*, int, int, const int*, const float*, const float*, const float*, float*, size_t, int, int, const int*, const int*);
template __global__ void msaEmbedK<__nv_bfloat16>(const int*, const float*, const float*, const float*, float*, size_t, int, int, int, bool, const float*, const int*, const int*, const int*);
#endif

#ifndef LF_MOL1_MSA_NARROW
#define LF_MOL1_MSA_NARROW 0
#endif
// Mol-1, tight pairs. Stage each adapter chunk as usual, reusing the pair for its output.
#ifndef LF_MOL1_NARROW_INPLACE
#define LF_MOL1_NARROW_INPLACE 0
#endif

// Reuse only the two projections of the fixed target. Every recycle still updates the pair.
#ifndef LF_EMBED_LR_REUSE
#define LF_EMBED_LR_REUSE 0
#endif
#if LF_EMBED_LR_REUSE != 0 && LF_EMBED_LR_REUSE != 1
#error "LF_EMBED_LR_REUSE must be 0 or 1"
#endif

#ifndef LF_EMBED_SINGLE_ONCE
#define LF_EMBED_SINGLE_ONCE 0
#endif
#if LF_EMBED_SINGLE_ONCE != 0 && LF_EMBED_SINGLE_ONCE != 1
#error "LF_EMBED_SINGLE_ONCE must be 0 or 1"
#endif

// CHAI_MSA_DEPTH is defined in deep_msa_plan.h.
struct Trunk {
  int n, S;                 // tokens, MSA rows used
  int C, Cs, Cm, F;         // pair, single, msa channels, target-feature width
  float *pair, *single, *msa, *targetFeat, *pairMask, *seqMask, *msaMask;
  float *prevPair, *prevSingle;
#if LF_EMBED_LR_REUSE && !defined(LF_SCRATCH_PROOF)
  const float* embedLR = nullptr;
  uint64_t embedLRRelease = 0;
#endif
  bool inPlaceRecycle = false;         // the recycled pair is t.pair (makeTrunk)
  bool prevRow = false;                // t.prevPair is one zero row (prevPairOneRow)
  bool p16 = false;                    // t.pair and t.prevPair hold bf16 (usePair16): AF3's own activation precision
  bool m16 = false;                    // t.msa holds bf16 (LF_MSA_BF16 opt-in): halves MSA activation VRAM & HBM traffic
#if LF_MOL1_MSA_NARROW
  bool allowMsaNarrow = false;
#endif
#if LF_MOL1_NARROW_INPLACE
  bool allowInPlaceNarrow = false;
#endif
  int* msaRows; float* deletion;
  // the per-pass MSA draw (drawMsa, shared/af3/msa-draw.js): each pass's S rows from the featuriser's P-row pool
  // are widened into msaRows/deletion/msaMask, which the trunk owns
  int P = 0; bool drawn = false; std::string drawMode; uint64_t drawSeed = 0;
  // the most rows a pass can read (S after the draw rules: the whole pool for protenix's count, chai-1's up to 16,384) -
  // every MSA-side memory choice is made against it, once: decided on a pass's own S, protenix's count (1 to P afresh each
  // pass) let a small early pass take a whole-rows lever whose room a later, larger one then lacked (Mol-1 on a GH200)
  int Smax = 0;
#if LF_B2_VG16_REUSE
  mpwa90::B2Vg16 vg0;
#endif
#if LF_B2_VG8_REUSE
  mpwa90::B2Vg8 vg8;
#endif
  // the outer product mean's count, sum_s mask[s][i] mask[s][j]: the same in every MSA block of a pass (the pass's rows and
  // mask are drawn before its stack), so made by the first block's and kept - where opm.norm is private (no shared slot);
  // cleared at each stack's start (merge review R66)
  bool slot = false, slotShuffle = true; int slotChains = 0; std::vector<int> slotChain; std::vector<uint8_t> slotOcc;
  // protenix's (msaNativeSample): a pass reads a row COUNT drawn from [1, P] - S changes pass to pass, the buffers hold
  // the whole pool - and its MC dropout on the recycled pair's projection (mcOn: decided once a seed, the fold sets it)
  bool native = false, mcOn = false; uint32_t mcThreshold = 0; float mcScale = 1.f;
  // block 0's outer product update, kept from an eager pass and re-added on later passes when no MSA row is redrawn
  // (opm0U: f32 addend [n][n][C], opm0Ln: attention LayerNorm of the same rows, named trunk scratch).
  float* opm0U = nullptr; void* opm0Ln = nullptr; unsigned* opm0Ovf = nullptr;
  uint64_t opm0Rel = 0; uint32_t opm0Sig = 0; int opm0Mode = -1;
  bool opm0Have = false, opm0LnHave = false, opm0Flag = false, opm0NoRoom = false, opm0Later = false;
  int* queryDrawn = nullptr;                     // (device: 1 when this pass's row 0 is the pool's query)
  int* hostRows = nullptr; float* hostDeletion = nullptr; float* hostMask = nullptr; int* hostQuery = nullptr;
  // Boltz-2's msa_paired a cell (batch.msaPairedBits: bit 17 of each pool cell, boltz_pool.h), widened with the rows a
  // pass reads - a slot-filled chain's cells 0, as Boltz-2 marks a paired row's filled chain; null where the input has none
  int* msaPairedRows = nullptr; int* hostPaired = nullptr;
  int opmNormPass = -1, keyMaskPass = -1;
  cudaEvent_t drawDone = nullptr;
  size_t drawUsed = 0;        // words in hostRows still reserved for queued transfers
  bool swap, divide;
  int pass = 0;              // the recycle pass embed() is building (chai-1 seeds the first from z_init/s_init)
  // several GPUs on a sharded pair (sharded.cuh): `pair` is this rank's slab, rows [shardLo, shardLo + shardRows); zS
  // and zTS the shared buffers it and z^T live in. shardLo -1: the whole pair
  int shardLo = -1, shardRows = 0;
  mg::Shared *zS = nullptr, *zTS = nullptr;
};
inline bool sharded(const Trunk& t) { return t.shardLo >= 0; }
#ifndef LF_RECYCLE_FROM_PAIR
#define LF_RECYCLE_FROM_PAIR 1
#endif
// (opus, warp 8832b630) a recycle pass's LayerNorm of the last pass's pair read from the pair itself, before the pass's outer
// sum overwrites it - the same values the copy into prevPair made before every recycle pass. Where the whole pair's LN fits
// (not short of room), no MC dropout (its own branch), not in place, not sharded. --define=LF_RECYCLE_FROM_PAIR=0: the copy
inline bool recycleFromPair(const Trunk& t) {
  return LF_RECYCLE_FROM_PAIR && !t.inPlaceRecycle && !t.mcOn && !sharded(t) && !shortPair((size_t)t.n * t.n, t.C);
}
// (claude #581) ...and then prevPair's only reader is pass 0's zero row, so it is allocated as that one row: (n x n - 1) x C
// elements less a fold, 0.50 GB at 1,400 tokens in bf16. Not with MC dropout (a model with a rate: its passes read every row)
// nor the trunk oracle's z_before_prev stage; a path that would read a whole prevPair stops loudly (prevRowWhole)
inline bool prevPairOneRow(const Trunk& t) {
  return t.mcThreshold == 0 && recycleFromPair(t) && !M.has("oracle.trunk.stages.z_before_prev");
}
inline void prevRowWhole(const Trunk& t, const char* where) {
  if (!t.prevRow) return;
  fprintf(stderr, "internal: %s needs the whole recycled pair, which was allocated as one row (--define=LF_RECYCLE_FROM_PAIR=0)\n", where);
  lfExit(1);
}
// several GPUs on a sharded pair, short of room: this rank's share of the pair parked in host memory (PARK_HOST) and
// its shared buffer given back - collective, every rank alike (the choice is the agreed room's) - and brought home
inline LF_TLS size_t SHARE_PARKED = 0;          // (the shared buffer's bytes, while parked)
inline void parkShare(Trunk& t) {
  const size_t used = (size_t)t.shardRows * t.n * t.C * 2;
  if (PARK_HAVE < used) {
    if (PARK_HOST) { void* old = PARK_HOST; PARK_HOST = nullptr; PARK_HAVE = 0; CK(cudaFreeHost(old)); }
    if (cudaMallocHost(&PARK_HOST, used) != cudaSuccess) {
      fprintf(stderr, "cannot pin %.2f GB of host memory to park this GPU's share of the pair: this input needs more host RAM\n", used / 1e9);
      lfExit(1);
    }
    PARK_HAVE = used;
  }
  CK(cudaMemcpyAsync(PARK_HOST, t.zS->local, used, cudaMemcpyDeviceToHost, STREAM));
  SHARE_PARKED = t.zS->bytes;
  mg::release({ "sh.z" }, mg::FREE);
  t.zS = nullptr; t.pair = nullptr;
}
inline void unparkShare(Trunk& t) {
  trimPool();                            // (the caller's scratch given back first, and the idle pages here: 24 GB of
                                         //  the sampler's a rank at 11,856 tokens on 4)
  t.zS = &mg::shared("sh.z", SHARE_PARKED);
  CK(cudaMemcpyAsync(t.zS->local, PARK_HOST, (size_t)t.shardRows * t.n * t.C * 2, cudaMemcpyHostToDevice, STREAM));
  t.pair = (float*)t.zS->local; SHARE_PARKED = 0;
}
// the pairs this rank holds, and the first of them (as a global pair index i*n + j)
inline size_t heldPairs(const Trunk& t) { return sharded(t) ? (size_t)t.shardRows * t.n : (size_t)t.n * t.n; }
inline size_t heldFirst(const Trunk& t) { return sharded(t) ? (size_t)t.shardLo * t.n : 0; }
// the pair indexed by global pair index (a kernel that reads or writes only held pairs)
inline float* pairBase(const Trunk& t) {
  return sharded(t) ? (float*)((char*)t.pair - heldFirst(t) * t.C * (t.p16 ? 2 : 4)) : t.pair;
}

// Whether an input fits the card, asked before the trunk allocates anything, so a fold past it is refused at once
// with the longest this card takes rather than running out partway (folding past the card - the pair in host
// memory, 10761 tokens on 40 GB in 2.7 h - is kept on branch tier2-host-pair). Beside its pair the trunk's
// scratch measured 0.63x the pair (11.6 GB beside an 18.4 GB pair at 6000 tokens on 40 GB), and more on a card
// short of shared memory, whose unfused kernels hold more: 1.8x the pair and a 20th of the card spare admit
// 6000 tokens on 40 GB, and 3200 but not 3500 on a simulated T4 - as measured. Scratch held counts as free.
// stays16: the pair stays bf16 past the trunk (af3.cu's pairStays16) - the f32 pair and its widening never exist, and
// the fold's floor is the trunk's bf16 pair beside the blocked triangle's f16 operand: PAIR16_FIT_TIMES of the f32
// pair, measured (below)
constexpr double PAIR16_FIT_TIMES = 1.15;
// ...and where the blocked triangle runs fused in bf16 (triangleBlockedFused - not the FP8 TN form of an Ada or Blackwell
// card, nor the unfused one of a T4), with the template stack's pair parked before its activation and the diffusion's
// biases a block at a time: the floor is the triangle's - the bf16 pair beside its whole b - 1.06 of the f32 pair,
// measured on a 40 GB A100 (8,600 tokens ran out there by 50 MB). b cannot be made in bands of k: a block's output is
// added into the pair before the next block's b is read from it (4632f67 did, and folded the wrong model)
constexpr double PAIR16_FUSED_FIT_TIMES = 1.06;
// 🔴 ...AND BESIDE THE PAIR, WHAT GROWS WITH THE ALIGNMENT: the MSA stack's rows and their features, ~460 bytes a token a
// row read a pass, measured. The rule above was the pair's alone, so with OpenFold3's 1,024 rows the check promised
// ~8,415 tokens on a 40 GB A100 and 8,128 ran out in the trunk's triangle by 20 MB (the trunk built at 22.68 GB with a
// 16.9 GB pair; 47.21 with 39.5 at 12,416 tokens on a GH200: ~2 GB of weights, already held when this is asked, and
// 0.47 MB a token at 1,024 rows - 2026-12-01). The per-row figure is rounded up
constexpr double MSA_FIT_BYTES = 480;
// 🔴 ...AND THE CONFIDENCE HEAD, NOT THE TRUNK, IS THE FOLD'S FLOOR: its own bf16 pair and its triangle's whole bf16 b
// (one f32 pair's bytes together, the trunk's pair parked meanwhile) and its smaller pair-sized tensors (conf.ln,
// .ln2, .own, .symT, .logits and the TM terms, ~96 bytes a pair): 1.19 of the f32 pair against the trunk's 1.06. The
// check was the trunk's alone, and three folds just under its line ran out - 7,936 tokens on a 40 GB A100 and 12,416
// on a GH200 in the head, 4,224 under --memory=16 in the head and 5,504 under --memory=24 in cuBLAS's workspace
// beside the trunk's triangle (2026-12-01)
constexpr double CONF_FIT_TIMES = 1.19;
// (af3.cu: a confidence call before the last, short of room, works in the pair as it comes back from the host and
// holds no second pair. Off; build.sh --define=LF_CONF_VIA_HOST=1 turns it on. Measured on an H100 only)
#ifndef LF_CONF_VIA_HOST
#define LF_CONF_VIA_HOST 0
#endif
// ...and a Hopper card in 8 bits, whose blocked triangle holds b e4m3 in the trunk and the head (trib8Hopper): half of
// b's bytes off both floors. Measured on an H100 80 GB, OpenBind-0, no alignment, one sample: with the other kernels
// 16-bit, 13,739 tokens folded (0.777 of the f32 pair), 14,182 ran out in the DIFFUSION's dt.bhL0 beside the 16-bit
// pair by 0.45 GB and 14,625 in b itself (faster @ 8a055246) - so the floor past this is the sampler's, not the
// triangle's; at 6e9ecc08 under --fp8 13,532 (25 under this line) folded. Held to the families whose rule is the
// plain one.
// ...and a fold of several seeds or samples holds the scores of the samples before beside that (~21 bytes a pair
// each run kept: 0.04 of the f32 pair at five). Its confidence calls before the last work in the pair as it comes back
// from the host (af3.cu), so they hold no second pair: 13,143 tokens x 5 samples with an alignment's 1,024 rows folded
// at 6e9ecc08, 25 under its line. Without LF_CONF_VIA_HOST several samples keep the old line
constexpr double TRIB8_HOPPER_FIT_TIMES = 0.80, TRIB8_HOPPER_RUNS_FIT_TIMES = 0.85;
#ifndef LF_TMPL64_LONG
#define LF_TMPL64_LONG 0
#endif
#if LF_TMPL64_LONG
inline LF_TLS bool TMPL64_LONG_JOB = false;
#endif
inline LF_TLS bool FIT_ONE_RUN = false;      // (af3.cu, before the check: the fold is one seed x one sample)
// 🔴 ...AND FOUR FAMILIES HOLD MORE THAN THAT RULE, EACH IN A MODULE OF ITS OWN: measured by folding each at fractions of
// the line the rule above draws (whole 40 GB A100, OpenFold3's settings: 1,024 rows, 4 passes, 5 x 200), the line
// moved to the largest that folded. AlphaFold 3, OpenBind-0, RoseTTAFold3 and IntelliFold-2 fold at 97% of it and take
// no factor (2026-12-01):
//   Boltz-2 (msaDoubleAddPair)       its pre-MSA pair beside the MSA stack's outer-product and transition rows,
//                                    the copy parked in host memory where they do not fit beside it
//   Chai-1 (groupedOuterProduct)     the same copy and its parallel block's par.base, a second pair
//   Protenix-2 (protenixScores)      its template stack's 108 f32 features a pair over every slot, empty ones too
//                                    (templateMeanOverAllSlots), with the stack's 64-channel f32 rows beside them
//   Mol-1 (pairMixer)                its confidence head's pair, wider than the trunk's
// Each factor multiplies everything the check counts that grows with the input: (stated line / largest folded)^2.
// (40 GB A100, stated -> largest folded: Boltz-2 7,476 -> 6,464 with its copy parked, Chai-1 5,233 -> 3,712 parked,
// Protenix-2 5,385 -> 4,352, Mol-1 3,326 -> 2,368). (Protenix-2 at 4,160, 96% of its 4,317, once failed "CUDA unknown
// error before stage single": the scratch pages had taken the card's last free memory, not this line - common.cuh,
// CARD_FREE_KEPT - and it folds since, in 558 s at OpenFold3's settings)
constexpr double BOLTZ2_FIT_TIMES = 1.34, CHAI1_FIT_TIMES = 1.99, PROTENIX2_FIT_TIMES = 1.53, MOL1_FIT_TIMES = 1.97;
#ifndef LF_TMPL_FEAT_CHUNK
#define LF_TMPL_FEAT_CHUNK 1
#endif
#ifndef LF_FOLD_FITS_V2
#define LF_FOLD_FITS_V2 1
#endif
#if LF_FOLD_FITS_V2
// Under stays16 with LF_TMPL_FEAT_CHUNK=1, tmpl.features is capped at <=64 MiB instead of 432 B/pair,
// and un-uploaded input model.bin (including template.<k>.*) is added via M.pendingInputBytes().
// Keep !stays16 (--f32), non-chunked, and unfused paths on the conservative stock constants above.
constexpr double PROTENIX2_STAY16_FIT_TIMES = 1.22, MOL1_STAY16_FIT_TIMES = 1.25;
// Measured with the 448-channel 16-bit pair on A100 and H100. The short-of-room Hopper
// transition bounds both its 448-channel input and its narrower output (pairtrack.cuh).
constexpr double MOL1_AH16_FIT_TIMES = 1.22;
#endif
// 🔴 ...AND THE WEIGHT CACHES THE FOLD MAKES AFTER IT IS ASKED: the modules build their half, bf16 and fused copies of
// the weights on first use, so they are not yet held when the check measures free memory - the same bytes at every
// length, by family. Measured on a 40 GB A100, from the trunk built to the fold's end at 512 and 1,024 tokens alike
// (IntelliFold-2 1.29 / 1.31 GB, Boltz-2 0.67 / 0.67; OpenDDE's trunk 0.60 / 0.58, its structural stage being its own
// check's): AlphaFold 3, OpenBind-0 and RoseTTAFold3 0.37 GB, Boltz-2 0.67, Chai-1 0.44, Protenix-2 0.54, Mol-1 0.49,
// IntelliFold-2 1.31, OpenDDE 0.60, each kept back with a quarter more. On a 40 GB card they hid in the spare; under a
// T4's 15 GB, Boltz-2, Chai-1 and IntelliFold-2 ran out at 97% of the line in the trunk's triangle by 0.07-0.18 GB, and
// OpenDDE at 512 tokens took the ordinary paths it then had no room for (2026-12-01). (An FP8 card's caches are smaller)
inline size_t familyCacheBytes() {
  double gb = 0.37;
  if (M.flag("trunk.dialect.groupedOuterProduct")) gb = 0.44;
  else if (M.flag("trunk.dialect.msaDoubleAddPair")) gb = 0.67;
  else if (M.flag("trunk.dialect.pairMixer")) gb = 0.49;
  else if (M.flag("trunk.dialect.protenixScores")) gb = 0.54;
  else if (M.flag("trunk.dialect.if2ProfileMsa")) gb = 1.31;
  else if (M.flag("trunk.dialect.structuralTokens")) gb = 0.60;
  return (size_t)(gb * 1.25 * 1e9);
}
inline double familyFitTimes() {
  if (M.flag("trunk.dialect.groupedOuterProduct")) return CHAI1_FIT_TIMES;
  if (M.flag("trunk.dialect.msaDoubleAddPair")) return BOLTZ2_FIT_TIMES;
  if (M.flag("trunk.dialect.pairMixer")) return MOL1_FIT_TIMES;
  if (M.flag("trunk.dialect.protenixScores")) return PROTENIX2_FIT_TIMES;
  return 1.0;
}
LF_ONCE_T bool foldFits(int n, int C, bool stays16 = false, bool quiet = false, int64_t extraFree = 0)
#if LF_BODY_T
{
  size_t f, t; deviceMemInfo(&f, &t);
  for (auto& [name, slot] : SCRATCH) f += slot.second;
  f = addSignedSaturating(f, extraFree);
  const bool fusedTri = blockedFused(n, C) && !(C <= 256 && fp8Tensor());
#if LF_FOLD_FITS_V2
  const bool tmplChunked = (LF_TMPL_FEAT_CHUNK != 0);
  const bool mixer = M.flag("trunk.dialect.pairMixer");      // (Mol-1 sets protenixScores too: the mixer is asked first)
  const bool protenix16 = stays16 && tmplChunked && M.flag("trunk.dialect.protenixScores") && !mixer;
  const bool mol116 = stays16 && tmplChunked && mixer && blockedFused(n, C);
  const bool mol1AH16 = mol116 && C == 448 && (ccOf() == 80 || (hopperKernels() && !fp8Asked90()));
  const double famPair = protenix16 ? PROTENIX2_STAY16_FIT_TIMES
                       : mol1AH16 ? MOL1_AH16_FIT_TIMES
                       : mol116 ? MOL1_STAY16_FIT_TIMES
                       : familyFitTimes();
  const double famTok = (protenix16 || mol116) ? 1.0 : famPair;
  double perPair = famPair * C * 4 * std::max(stays16 ? (fusedTri ? PAIR16_FUSED_FIT_TIMES : PAIR16_FIT_TIMES) : 1.8,
                                              M.has("confidence.pairChannels") ? CONF_FIT_TIMES : 0.0);
  if (stays16 && famPair == 1.0 && blockedFused(n, C) && trib8Hopper(C) && M.has("confidence.pairChannels") &&
      (int)M.meta("confidence.pairChannels") == C && (FIT_ONE_RUN || LF_CONF_VIA_HOST))
    perPair = famPair * C * 4 * (FIT_ONE_RUN ? TRIB8_HOPPER_FIT_TIMES : TRIB8_HOPPER_RUNS_FIT_TIMES);
  // (batch.numMsa is a cap, boltz2's 16,384: past the 1,024 rows the factors were measured at, only the rows there are)
  const double msaRows = M.has("batch.numMsa") ? std::min<double>(M.meta("batch.numMsa"), std::max<double>(1024, M.meta("batch.sequences"))) : 1;
  const double perToken = famTok * MSA_FIT_BYTES * msaRows;
  const size_t tmplChunkBuf = (protenix16 || mol116) && M.flag("trunk.template.fused") ? (size_t(64) << 20) : 0;
  const size_t keep = spareKept(t, 20) + pendingCacheBytes() + M.pendingInputBytes() + tmplChunkBuf;
#else
  const double fam = familyFitTimes();
  double perPair = fam * C * 4 * std::max(stays16 ? (fusedTri ? PAIR16_FUSED_FIT_TIMES : PAIR16_FIT_TIMES) : 1.8,
                                          M.has("confidence.pairChannels") ? CONF_FIT_TIMES : 0.0);
  if (stays16 && fam == 1.0 && blockedFused(n, C) && trib8Hopper(C) && M.has("confidence.pairChannels") &&
      (int)M.meta("confidence.pairChannels") == C && (FIT_ONE_RUN || LF_CONF_VIA_HOST))
    perPair = fam * C * 4 * (FIT_ONE_RUN ? TRIB8_HOPPER_FIT_TIMES : TRIB8_HOPPER_RUNS_FIT_TIMES);
  // (batch.numMsa is a cap, boltz2's 16,384: past the 1,024 rows the factors were measured at, only the rows there are)
  const double msaRows = M.has("batch.numMsa") ? std::min<double>(M.meta("batch.numMsa"), std::max<double>(1024, M.meta("batch.sequences"))) : 1;
  const double perToken = fam * MSA_FIT_BYTES * msaRows;
  const size_t keep = spareKept(t, 20) + pendingCacheBytes();
#endif
  size_t need = (size_t)((double)n * n * perPair + n * perToken) + keep;
  if (need <= f) return true;
  // (the longest n with perPair n^2 + perToken n within what is free)
  const double room = f > keep ? (double)(f - keep) : 0;
  int most = (int)((std::sqrt(perToken * perToken + 4 * perPair * room) - perToken) / (2 * perPair));
  if (quiet) return false;
  fprintf(stderr, "%d tokens do not fit this card: the fold needs ~%.1f GB of it and %.1f GB is free - it folds up to "
          "~%d tokens\n", n, need / 1e9, f / 1e9, most);
  return false;
}
#else
;
#endif
// Chai-1, Protenix-2 and Mol-1 read their whole alignment (makeTrunk), where foldFits counts 1,024 rows and shortPair
// none: Mol-1's 16,384 rows at 762 tokens hold 9.7 GB to the fold's end, nine times its f32 pair. Beside the rows and the
// outer product's two operands, the ordinary paths need this many times the f32 pair - more for Mol-1, whose
// width has no fused triangle (measured on an H100)
// DEEP_MSA_TIMES and MOL1_DEEP_MSA_TIMES are defined in deep_msa_plan.h.
inline LF_TLS size_t DEEP_MSA_FLOOR = 0;     // (what the MSA's whole forms, asked for first, leave for that: msaBlock)
#ifndef LF_CHAI_GOPM_FIT
#define LF_CHAI_GOPM_FIT 0
#endif
#if LF_CHAI_GOPM_FIT
namespace gopm { inline bool has(int Cm, int o, int k); }  // gopmin.cuh below
#endif
struct Pair16Scope {
  bool saved;
  explicit Pair16Scope(bool next) : saved(PAIR16) { PAIR16 = next; }
  ~Pair16Scope() { PAIR16 = saved; }
};
inline bool msa16Eligible(bool fast, int Cm, bool isSharded) {
#if LF_MSA_BF16 && !LF_PAIR_FP16
  const int cc = ccOf();
  return fast && !isSharded && !hopperKernels() && bf16Kernels() && (cc == 80 || cc == 86) &&
         Cm >= 8 && (Cm & 7) == 0 && (LF_MSA_BF16 >= 2 || lfmath::allowApprox());
#else
  (void)fast; (void)Cm; (void)isSharded; return false;
#endif
}
inline bool deepMsaFits(int n, int C, bool fast, const std::vector<uint64_t>& seeds = {}, int lastPass = 0, bool pair16 = false, int64_t extraFree = 0, bool quiet = false, bool* clampedOut = nullptr
#if LF_PARK_ESM2 == 2
                        , size_t* deepFloorOut = nullptr, size_t* clampRemOut = nullptr
#endif
                        ) {
  if (clampedOut) *clampedOut = false;
#if LF_PARK_ESM2 == 2
  if (deepFloorOut) *deepFloorOut = 0;
  if (clampRemOut) *clampRemOut = 0;
#endif
  if (!quiet) DEEP_MSA_FLOOR = 0;
  const bool chai = M.flag("trunk.dialect.chaiMsaFeatures");
  const bool native = !chai && M.flag("trunk.dialect.msaNativeSample") && MSA_DRAW != "prefix";
  const int rawRows = (int)M.meta("batch.sequences");
  const int numMsa = (int)M.meta("batch.numMsa", 0);
  const int rows = chai ? std::min(rawRows, CHAI_MSA_DEPTH) : rawRows;
  if (!(chai || native) || numMsa < 1024 || rows <= 1024) return true;
  size_t f, t; deviceMemInfo(&f, &t);
  for (auto& [name, slot] : SCRATCH) f += slot.second;
  f = addSignedSaturating(f, extraFree);
  DeepMsaInputs in;
  in.n = n; in.C = C;
  in.Cm = (int)M.meta("trunk.embedder.msaChannels");
  in.hasMsaBlocks = !M.flag("trunk.dialect.msaFree") && M.has("trunk.msaBlocks.0.pairChannels");
  in.outerCh = in.hasMsaBlocks ? (int)M.meta("trunk.msaBlocks.0.outerProductMean.outerChannels") : 0;
  in.rawRows = rawRows; in.numMsa = numMsa;
  in.chai = chai; in.native = native; in.pairMixer = M.flag("trunk.dialect.pairMixer");
  in.msaPairedBits = M.meta("batch.msaPairedBits", 0) > 0;
  in.fast = fast; in.pair16 = pair16; in.msa16 = msa16Eligible(fast, in.Cm, false);
  in.hasProjBias = in.hasMsaBlocks && (hasW("trunk.msaBlocks.0.outerProductMean.leftProjectionBias") ||
                                       hasW("trunk.msaBlocks.0.outerProductMean.rightProjectionBias"));
  in.ccMajor = ccMajor(); in.cc = ccOf();
  in.hopperKernels = hopperKernels(); in.fp8TriHopper = fp8TriHopper();
  in.fp8Tensor = fp8Tensor(); in.allowApprox = lfmath::allowApprox();
  in.fitsOpmOut80Smem = fitsSmem(OPM_OUT80_SMEM);
#if LF_OPM_FUSED_SM12 && defined(LF_AF3_MAIN_TU)
  if (in.hasMsaBlocks && in.cc == 120 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      lenW("trunk.msaBlocks.0.outerProductMean.outputW") == (size_t)32 * 32 * 128 &&
      lenW("trunk.msaBlocks.0.outerProductMean.outputB") == 128) {
    in.opm12Mx8 = MXFP8_MODEL && in.fp8Tensor && (LF_OPM_FUSED_SM12 == 1 || in.allowApprox) && fitsSmem(OPM12_MX_SMEM);
    in.opm12H16 = LF_OPM_H16_SM12 && !in.fp8Tensor && in.allowApprox && fitsSmem(OPM12_H16_SMEM);
  }
#if LF_OPM_FUSED_WIDE_SM12
  if (in.hasMsaBlocks && (in.cc == 120 || in.cc == 121) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      (C == 256 || C == 320 || C == 384 || C == 448 || C == 512) &&
      lenW("trunk.msaBlocks.0.outerProductMean.outputW") == (size_t)32 * 32 * (size_t)C &&
      lenW("trunk.msaBlocks.0.outerProductMean.outputB") == (size_t)C) {
    in.opm12Mx8 = (MXFP8_WIDE_MODEL || LF_OPM_FUSED_WIDE_SM12 == 2) && in.fp8Tensor &&
                  (LF_OPM_FUSED_SM12 == 1 || in.allowApprox) && fitsSmem(OPM12_MX_WIDE_SMEM);
  }
#endif
#endif
#if LF_CHAI_GOPM_FIT && LF_FOLD_FITS_V2
  // Mirror runTrunk and groupedOuterProduct. Check the half fallback even
  // if FP8 was requested, since a retry may disable the byte path.
  if (chai && fast && in.hasMsaBlocks && M.flag("trunk.dialect.groupedOuterProduct") &&
      !M.flag("trunk.dialect.msaNativeSample") && !SHORT_PAIR_ROOM && SHORT_PAIR_TIMES > 0 &&
      gopm::has(in.Cm, in.outerCh, 8)) {
    in.chaiGroupedHalf = true;
    for (int i = 0; ; ++i) {
      const std::string block = "trunk.msaBlocks." + std::to_string(i);
      if (!M.has(block + ".pairChannels")) break;
      if (M.meta(block + ".outerProductMean.outerChannels", 0) != 64 ||
          M.meta(block + ".outerProductMean.groups", 0) != 8) {
        in.chaiGroupedHalf = false;
        break;
      }
    }
  }
#endif
  in.chunkElems = CHUNK;
  in.lastPass = lastPass; in.seeds = seeds;
  // This check runs only before buildTargetFeat uploads the input. Those same bytes stay
  // live alongside the full alignment. Subtract as double so a shortfall stays negative.
  in.pendingBytes = LF_FOLD_FITS_V2 ? (double)M.pendingInputBytes() : 0;
  in.freeBytes = (double)f; in.spareKeptBytes = (double)spareKept(t, 20);
  in.shortPairRoom = (double)shortPairRoomHere(extraFree); in.pendingCache = (double)pendingCacheBytes();
  const DeepMsaPlan plan = computeDeepMsaPlan(in);
  if (!plan.fits) {
    if (!quiet)
      fprintf(stderr, "%d tokens with %d MSA rows do not fit this card: the fold needs over %.1f GB of it and %.1f GB is free - "
              "give it a shallower alignment, or a --max-msa below 1024\n", n, plan.rows, plan.needBytes / 1e9, f / 1e9);
    return false;
  }
  if (clampedOut) *clampedOut = plan.clampShortPair;
#if LF_PARK_ESM2 == 2
  if (deepFloorOut) *deepFloorOut = plan.clampShortPair ? 0 : plan.deepMsaFloor;
  if (clampRemOut && plan.clampShortPair) *clampRemOut = plan.clampRem;
#endif
  if (!quiet) {
    if (plan.clampShortPair) {
      SHORT_PAIR_OWN = SHORT_PAIR_OWN ? std::min(SHORT_PAIR_OWN, plan.clampRem) : plan.clampRem;
      if (proc().mem)
        fprintf(stderr, "  deep MSA leaves %.2f GB for the pair track (< %.2f GB ordinary); short-of-room paths\n",
                std::max(0.0, plan.leftBytes) / 1e9, plan.ordinaryBytes / 1e9);
    } else {
      DEEP_MSA_FLOOR = plan.deepMsaFloor;
    }
  }
  return true;
}
// ---------------------------------------------------------------- the fold's pair in bf16
// Whether every stack this trunk runs can hold its pair in bf16: the pairformer's and the MSA stack's updates
// all have bf16 forms (pairBf16Ok), and nothing takes Chai-1's parallel block or a big-input path.
inline bool pair16Eligible(const Trunk& t) {
  if (!pairBf16Ok(t.n, t.C, "trunk.pairformerBlocks.0")) return false;
  if (M.has("trunk.msaBlocks.0.pairChannels") && !pairBf16Ok(t.n, t.C, "trunk.msaBlocks.0")) return false;
  return true;
}
// t.pair and t.prevPair (re)allocated in the precision a fold asks for, zeroed - the recycled state of a fresh fold
inline void usePair16(Trunk& t, bool on) {
  size_t pc = (size_t)t.n * t.n * t.C, e = on ? 2 : 4;
  if ((on != t.p16 || !t.pair) && sharded(t)) { fprintf(stderr, "a sharded pair stays bf16\n"); lfExit(1); }
  if (on != t.p16 || !t.pair) {
    const bool shared = mg::splitting(t.pair);     // (several GPUs: the shared pair has f32's room, and is kept)
    if (t.pair && !shared) freeEither(t.pair);
    if (t.prevPair) { CK(cudaFreeAsync(t.prevPair, STREAM)); ++MEM_GEN; t.prevPair = nullptr; }
    if (!shared) t.pair = on ? reinterpret_cast<float*>(dallocT<__nv_bfloat16>(pc)) : dalloc(pc);
    t.p16 = on;
  }
  // (made here whenever it is missing: a pair kept bf16 past the trunk - TRUNK_PAIR16 - gives prevPair back at the
  // trunk's end, and memset on the null pointer was "CUDA invalid argument" on every fold after the first)
  if (!t.prevPair && !t.inPlaceRecycle) {
    t.prevRow = !sharded(t) && prevPairOneRow(t);
    const size_t pe = t.prevRow ? (size_t)t.C : pc;
    t.prevPair = on ? reinterpret_cast<float*>(poolAllocT<__nv_bfloat16>(pe)) : poolAlloc(pe);
  }
  CK(cudaMemsetAsync(t.inPlaceRecycle ? t.pair : t.prevPair, 0,
                     (!t.inPlaceRecycle && t.prevRow ? (size_t)t.C : sharded(t) ? heldPairs(t) * t.C : pc) * e, STREAM));
}
// ...and back to f32 when the trunk is done: the heads, the diffusion and the confidence head read an f32 pair, and
// the recycled pair is not needed again this fold
inline void pairToF32(Trunk& t) {
  if (!t.p16) return;
  size_t pc = (size_t)t.n * t.n * t.C;
  if (shortPair((size_t)t.n * t.n, t.C)) releaseScratch();   // (near the card's limit: the trunk's scratch first)
  if (t.prevPair) { CK(cudaFreeAsync(t.prevPair, STREAM)); t.prevPair = nullptr; ++MEM_GEN; }
  float* f = poolAlloc(pc);
  fromBf16K<<<blocks((pc & 3) == 0 ? (pc >> 2) : pc), 256, 0, STREAM>>>(reinterpret_cast<const P16*>(t.pair), f, pc);
  CK(cudaFreeAsync(t.pair, STREAM)); t.pair = f; ++MEM_GEN;
  t.p16 = false;
}
__global__ void outerMaskK(const float* __restrict__ seq, float* __restrict__ pm, int n)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij < (size_t)n * n) pm[ij] = seq[ij / (unsigned)n] * seq[ij % (unsigned)n];
}
#else
;
#endif
// The MSA stack's activations, Smax x n x Cm in f32 (Smax: a native draw's S changes pass to pass): each pass embeds them afresh (embed) and nothing after the trunk reads them, so they
// come from the pool and go back when the passes are done. Held to the fold's end they were its largest tensor where a model reads its
// whole alignment: Mol-1 at 2,199 tokens with 15,569 rows, 26.3 GB beside a confidence head that was then refused 2.2 on a 48 GB L40S
inline void trunkMsa(Trunk& t) {
  if (!t.msa) {
    const size_t elems = (size_t)t.Smax * t.n * t.Cm;
    t.msa = t.m16 ? reinterpret_cast<float*>(poolAllocT<__nv_bfloat16>(elems)) : poolAlloc(elems);
  }
}
// (freeEither waits for the free: one still queued is "used" when the next decision asks what is free, and that answer is kept)
inline void releaseTrunkMsa(Trunk& t) { if (t.msa) { freeEither(t.msa); t.msa = nullptr; } }
// wantPair16: the fold will hold its pair in bf16 where every stack takes it (af3.cu's want16) - allocated so here, never
// as an f32 pair first: that pair was 24.5 GB at 6,916 tokens, a transient peak, and 51 GB at 10,000 does not allocate
LF_ONCE_T void fillMsaRows(Trunk& t, const std::vector<int>& chosen, const std::vector<int>* slotSrc = nullptr);
LF_ONCE_T Trunk makeTrunk(const float* targetFeatHost, int msaCap, bool wantPair16 = false, const float* targetFeatDev = nullptr,
                       bool skipTrunk = false, bool wantMsa16 = false)
#if LF_BODY_T
{
  Trunk t{};
  t.n = (int)M.meta("batch.tokens");
  t.C = (int)M.meta("trunk.embedder.pairChannels");
  t.Cs = (int)M.meta("trunk.embedder.singleChannels");
  t.Cm = (int)M.meta("trunk.embedder.msaChannels");
  t.F = (int)M.meta("trunk.embedder.targetFeatWidth");
  // S of the pool's P rows a pass: msaCap (af3.cu's), and the featuriser's own batch.numMsa (AF3's num_msa, the page's depth)
  t.P = (int)M.meta("batch.sequences");
  t.S = std::min(t.P, msaCap);
  if (M.has("batch.numMsa")) t.S = std::min(t.S, (int)M.meta("batch.numMsa"));
  // 🔴 A FRESH DRAW OF THOSE S EVERY PASS (AF3's shuffle_msa in each pass, shared/af3/msa-draw.js) - but not for
  // chai-1, which does not shuffle, nor a batch read from an AF3 dump (no batch.numMsa), whose oracle was taken with
  // AF3_DETERMINISTIC_MSA's prefix: both keep the first S rows, as this port always did
  // 🔴 AND THE SLOT DRAW OVER IT (msa_draw.h msaSlotSources), every fold's default: a deep pool's rows still drawn as
  // above - chai-1's still its prefix, in file order - and each chain's gaps in them filled from that chain's own rows
  t.drawMode = MSA_DRAW;
  const bool chaiRows = M.flag("trunk.dialect.chaiMsaFeatures");
  // 🔴 CHAI-1 READS ITS WHOLE ALIGNMENT EVERY RECYCLE (chai-lab 0.6.1 chai1.py: recycle_msa_subsample=0, the MSA up
  // to FULL_DEPTH 16,384 rows, its chains stacked row for row by merge_main_msas_by_chain) - this port read AF3's 1,024
  // until 2026-12-03, and on CASP17 9zcl (a TCR on peptide-MHC) that lost the TCR's docking: TM 0.82 and the four
  // TCR-pMHC interfaces' DockQ ~0.2, against genuine Chai-1's 0.93 and ~0.6 on the identical alignments (0.93 / ~0.6
  // here with the rows). And its rows are chai-lab's own (cpp/featurise/chai_pool.h: the quota, numpy's quicksort,
  // the pairing and the joined dedup - at most 16,384), never drawn or slot-filled. A --max-msa below the
  // featuriser's default 1,024 still sets fewer, the first of them
  if (chaiRows && M.has("batch.numMsa")) {
    const int asked = (int)M.meta("batch.numMsa");
    t.S = std::min(t.P, asked < 1024 ? asked : CHAI_MSA_DEPTH);
  }
  t.slot = t.drawMode == "slot";
  // (chai-1 never: chai-lab reads its joined rows as they are, and batch.msaSource / msaPaired are per POOL cell)
  t.drawn = t.P > t.S && M.has("batch.numMsa") && !chaiRows && t.drawMode != "prefix";
  // ...and protenix's own: a random COUNT of the whole pool every pass, with no num_msa cap (shared/af3/msa-draw.js) -
  // drawn however shallow the alignment, so its buffers are sized for every row. A --max-msa below 1,024 caps the count
  t.native = M.flag("trunk.dialect.msaNativeSample") && M.has("batch.numMsa") && t.drawMode != "prefix";
  if (t.native) { if (M.meta("batch.numMsa") >= 1024) t.S = t.P; t.drawn = t.P > 1; }
  t.slot = !skipTrunk && t.slot && t.drawn && !t.native;
  t.Smax = t.S;
  if (t.slot) {
    lf::MsaPoolView pool;
    if (M.has("batch.msaPacked")) pool.packed = M.i("batch.msaPacked");
    else { pool.codes = M.i("batch.msa"); pool.deletion = M.f("batch.deletionMatrix"); pool.mask = M.f("batch.msaMask"); }
    t.slotChains = lf::msaChainIndex(M.i("batch.asymId"), (size_t)t.n, t.slotChain);
    if (pool.packed) {
      // (opus-55-opt-h100: scan packed cells directly with per-row early exit; bit-identical to lf::msaChainOccupancy)
      t.slotOcc.assign((size_t)t.P * t.slotChains, 0);
      const size_t nn = (size_t)t.n;
      for (int r = 0; r < t.P; ++r) {
        const int32_t* p = pool.packed + (size_t)r * nn;
        uint8_t* o = t.slotOcc.data() + (size_t)r * t.slotChains;
        if (t.slotChains == 1) {
          for (size_t k = 0; k < nn; ++k) {
            const int32_t v = p[k];
            if (v & 0x10000) { const int c = (int8_t)(v & 0xff); if (c != 21 && c != 31) { o[0] = 1; break; } }
          }
        } else {
          int found = 0;
          for (size_t k = 0; k < nn; ++k) {
            const int32_t v = p[k];
            if (v & 0x10000) {
              const int c = (int8_t)(v & 0xff);
              if (c != 21 && c != 31) {
                const int ch = t.slotChain[k];
                if (!o[ch]) { o[ch] = 1; if (++found == t.slotChains) break; }
              }
            }
          }
        }
      }
    } else {
      t.slotOcc = lf::msaChainOccupancy(pool, t.P, (size_t)t.n, t.slotChain, t.slotChains);
    }
    t.slotShuffle = !chaiRows;
  }
  if (M.meta("trunk.dialect.recycleMcDropout", 0) > 0) {
    const double rate = M.meta("trunk.dialect.recycleMcDropout");
    t.mcThreshold = lf::mcDropoutThreshold(rate); t.mcScale = (float)(1.0 / (1.0 - rate));
  }
  t.swap = M.flag("trunk.dialect.swapTransposedBias");
  t.divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  size_t pairs = (size_t)t.n * t.n;
  t.p16 = wantPair16 && pair16Eligible(t);
  t.m16 = !skipTrunk && !(mg::WORLD > 1 && sh::ON) && msa16Eligible(wantMsa16, t.Cm, false);
  const size_t e = t.p16 ? 2 : 4;
  auto pairAlloc = [&] { return t.p16 ? reinterpret_cast<float*>(dallocT<__nv_bfloat16>(pairs * t.C)) : dalloc(pairs * t.C); };
  if (mg::WORLD > 1 && sh::ON) {
    // several GPUs on a sharded pair: this rank's slab and its z^T twin (shared), the MSA shared for its all-gathers,
    // the recycled pair the pair itself
    if (!t.p16) { fprintf(stderr, "a sharded pair is bf16: fold with --fast\n"); lfExit(1); }
    // every rank at least one 16-row share (each holding real rows): a rank with none would launch empty grids
    if (mg::WORLD > (t.n + 15) / 16) {
      fprintf(stderr, "%d tokens fold on at most %d GPUs (a GPU takes rows 16 at a time)\n", t.n, (t.n + 15) / 16); lfExit(1);
    }
    int lo, hi; sh::rowsOf(t.n, mg::RANK, lo, hi);
    const size_t slab = (size_t)sh::maxStored(t.n) * t.n * t.C * e;
    t.zS = &mg::shared("sh.z", slab); t.zTS = nullptr;     // (z^T made where a form wants it: sh::pairUpdates)
    t.pair = (float*)t.zS->local; t.shardLo = lo; t.shardRows = sh::storedRows(t.n, mg::RANK);
    t.msa = (float*)mg::shared("trunk.msa", std::max<size_t>(1, (size_t)t.S * t.n * t.Cm * 4)).local;
    t.single = dalloc((size_t)t.n * t.Cs);
    t.inPlaceRecycle = true; t.prevPair = nullptr; t.prevSingle = dalloc((size_t)t.n * t.Cs);
    CK(cudaMemsetAsync(t.pair, 0, slab, STREAM));
  } else if (skipTrunk) {
  t.pair = pairAlloc(); t.single = dalloc((size_t)t.n * t.Cs);
  t.inPlaceRecycle = true; t.prevPair = nullptr; t.prevSingle = nullptr;
  } else {
  t.pair = pairAlloc(); t.single = dalloc((size_t)t.n * t.Cs);
  trunkMsa(t);
  // on a card short of room the recycled pair is the pair itself, re-embedded in place (embed): no second
  // pair-sized tensor - 9 GB at 4192 tokens - and the first pass starts from a zeroed pair
  t.inPlaceRecycle = shortPair(pairs, t.C);
  t.prevRow = !t.inPlaceRecycle && prevPairOneRow(t);
  const size_t prevElems = t.prevRow ? (size_t)t.C : pairs * t.C;
  t.prevPair = t.inPlaceRecycle ? nullptr : t.p16 ? reinterpret_cast<float*>(poolAllocT<__nv_bfloat16>(prevElems)) : poolAlloc(prevElems);
  t.prevSingle = dalloc((size_t)t.n * t.Cs);
  CK(cudaMemsetAsync(t.inPlaceRecycle ? t.pair : t.prevPair, 0, (t.inPlaceRecycle ? pairs * t.C : prevElems) * e, STREAM));
  }
  if (t.prevSingle) CK(cudaMemsetAsync(t.prevSingle, 0, (size_t)t.n * t.Cs * 4, STREAM));
  if (targetFeatDev) {
    t.targetFeat = dalloc((size_t)t.n * t.F);
    CK(cudaMemcpyAsync(t.targetFeat, targetFeatDev, (size_t)t.n * t.F * 4, cudaMemcpyDeviceToDevice, STREAM));
  } else {
    t.targetFeat = upload(targetFeatHost, (size_t)t.n * t.F);
  }
  t.seqMask = const_cast<float*>(Fdev("batch.seqMask"));
  t.pairMask = dalloc(pairs);
  outerMaskK<<<blocks(pairs), 256, 0, STREAM>>>(t.seqMask, t.pairMask, t.n);
  if (skipTrunk) return t;
  // The trunk's own S rows, widened from the pool (batch.msaPacked, msa_draw.h) - the first S here, and a pass's own
  // draw from drawMsa where the rows are drawn. Never allocate a separate device copy of the pool.
  // A packed pool (batch.msaPacked, every featuriser's) is staged as its packed cells, one int a cell, and widened on the
  // device (fillMsaRows): the deletion, mask and pairing staging only for a pool of three entries (an AF3 dump's batch)
  const size_t rows = (size_t)t.S * t.n;
  const bool packed = M.has("batch.msaPacked");
  t.msaRows = dallocT<int>(rows); t.deletion = dalloc(rows); t.msaMask = dalloc(rows);
  t.queryDrawn = dallocT<int>(1);
  CK(cudaMallocHost(&t.hostRows, rows * 4)); CK(cudaMallocHost(&t.hostQuery, 4));
  if (!packed) { CK(cudaMallocHost(&t.hostDeletion, rows * 4)); CK(cudaMallocHost(&t.hostMask, rows * 4)); }
  if (M.meta("batch.msaPairedBits", 0) > 0) {
    t.msaPairedRows = dallocT<int>(rows);
    if (!packed) CK(cudaMallocHost(&t.hostPaired, rows * 4));
  }
  CK(cudaEventCreateWithFlags(&t.drawDone, cudaEventDisableTiming));
  CK(cudaEventRecord(t.drawDone, STREAM));
  if (!t.drawn) {
    std::vector<int> first(t.S);
    for (int k = 0; k < t.S; ++k) first[k] = k;
    fillMsaRows(t, first);
  }
  return t;
}
#else
;
#endif

// a packed cell (msa_draw.h unpackMsaRow: the code a signed byte, then the deletion count, the mask bit, the paired
// bit) into the trunk's four arrays, in place over the codes it was copied into: the same values unpackMsaRow writes
__global__ void expandMsaCellsK(int* codes, float* deletion, float* mask, int* paired, size_t count)
#if LF_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int32_t v = codes[i];
  codes[i] = (int8_t)(v & 0xff);
  deletion[i] = (float)((v >> 8) & 0xff);
  mask[i] = (float)((v >> 16) & 1);
  if (paired) paired[i] = (v >> 17) & 1;
}
#else
;
#endif

// As in WARP's unpackMsaPoolK, read just the selected cells of the input's own device copy.
// The draw holds S original row ids, optionally followed by S x chains donor ids and the token-to-chain map.
__global__ void gatherMsaCellsK(const int32_t* pool, const int* draw, int chains, int n,
                                int* codes, float* deletion, float* mask, int* paired, int* query)
#if LF_OWN(0)
{
  const unsigned j = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
  if (j >= (unsigned)n) return;
  const int own = draw[s];
  if (s == 0 && j == 0) *query = own == 0;
  int row = own;
  if (chains) {
    const int* src = draw + gridDim.y;
    const int* chainOf = src + (size_t)gridDim.y * chains;
    row = src[(size_t)s * chains + chainOf[j]];
  }
  const int32_t v = pool[(size_t)row * n + j];
  const size_t i = (size_t)s * n + j;
  codes[i] = (int8_t)(v & 0xff);
  deletion[i] = (float)((v >> 8) & 0xff);
  mask[i] = (float)((v >> 16) & 1);
  if (paired) paired[i] = row == own ? (v >> 17) & 1 : 0;
}
#else
;
#endif

#ifndef LF_MSA_DEVICE_DRAW
#define LF_MSA_DEVICE_DRAW 1
#endif
LF_ONCE_T bool drawPackedOnDevice(Trunk& t, const std::vector<int>& chosen, const std::vector<int>* slotSrc)
#if LF_BODY_T
{
  if (!LF_MSA_DEVICE_DRAW || !t.drawn || sharded(t) || !t.msa || t.Cm < (t.m16 ? 2 : 1) || t.S <= 0 || t.S > 65535) return false;
  const Entry& e = M.at("batch.msaPacked");
  const size_t n = (size_t)t.n;
  if ((e.kind != 'i' && e.kind != 't') || e.devOffset == Model::DROPPED || e.length < (size_t)t.P * n ||
      !M.segs[e.seg].device || M.pending.count(e.seg)) return false;
  const int chains = slotSrc && !(t.slotChains == 1 && *slotSrc == chosen) ? t.slotChains : 0;
  const size_t words = chosen.size() + (chains ? slotSrc->size() + n : 0);
  const size_t capacity = (size_t)t.Smax * n;
  if (words >= chosen.size() * n) return false;

  // The pinned staging fits many draws. Wait for the last transfer only when wrapping, even across seeds.
  if (words > capacity - t.drawUsed) { CK(cudaEventSynchronize(t.drawDone)); t.drawUsed = 0; }
  int* h = t.hostRows + t.drawUsed;
  t.drawUsed += words;
  std::memcpy(h, chosen.data(), chosen.size() * sizeof(int));
  if (chains) {
    std::memcpy(h + chosen.size(), slotSrc->data(), slotSrc->size() * sizeof(int));
    std::memcpy(h + chosen.size() + slotSrc->size(), t.slotChain.data(), n * sizeof(int));
  }
  // The previous pass's MSA is dead. Borrow its first words on the same stream until embed replaces it.
  int* d = reinterpret_cast<int*>(t.msa);
  CK(cudaMemcpyAsync(d, h, words * sizeof(int), cudaMemcpyHostToDevice, STREAM));
  CK(cudaEventRecord(t.drawDone, STREAM));
  gatherMsaCellsK<<<dim3((unsigned)((n + 255) / 256), t.S), 256, 0, STREAM>>>(
      reinterpret_cast<const int32_t*>(M.dev("batch.msaPacked")), d, chains, t.n,
      t.msaRows, t.deletion, t.msaMask, t.msaPairedRows, t.queryDrawn);
  return true;
}
#else
;
#endif

// the S rows' packed cells from a packed pool: each drawn row whole, or - the slot draw - each run of one chain's tokens
// from the pool row slotSrc names for that chain, a donor's paired bit cleared (unpackSlotRow: a filled part is never a
// pairing). One pass over the row's cells, where unpacking a donor row whole for each chain was chains x n a row.
inline void gatherPackedRows(const Trunk& t, const int32_t* pool, const std::vector<int>& chosen,
                             const std::vector<int>* slotSrc, int* dst) {
  const size_t n = (size_t)t.n;
  for (size_t k = 0; k < chosen.size(); ++k) {
    int* row = dst + k * n;
    const int32_t* own = pool + (size_t)chosen[k] * n;
    if (!slotSrc) { std::memcpy(row, own, n * 4); continue; }
    const int* src = slotSrc->data() + k * t.slotChains;
    for (size_t i = 0, j; i < n; i = j) {
      const int c = t.slotChain[i];
      for (j = i + 1; j < n && t.slotChain[j] == c; ++j) {}
      if (src[c] == chosen[k]) { std::memcpy(row + i, own + i, (j - i) * 4); continue; }
      const int32_t* from = pool + (size_t)src[c] * n;
      for (size_t x = i; x < j; ++x) row[x] = from[x] & ~(1 << 17);
    }
  }
}
// the trunk's S rows from these pool rows, through the pinned staging (refilled only once the last copies have run)
// (slotSrc: msaSlotSources' per-chain rows, the slot draw)
LF_ONCE_T void fillMsaRows(Trunk& t, const std::vector<int>& chosen, const std::vector<int>* slotSrc)
#if LF_BODY_T
{
  lf::MsaPoolView pool;
  if (M.has("batch.msaPacked")) pool.packed = M.i("batch.msaPacked");
  else { pool.codes = M.i("batch.msa"); pool.deletion = M.f("batch.deletionMatrix"); pool.mask = M.f("batch.msaMask"); }
  const size_t n = (size_t)t.n;
  t.S = (int)chosen.size();          // (protenix's count changes pass to pass; every other draw is S rows)
  t.opmNormPass = -1; t.keyMaskPass = -1;
  if (pool.packed && drawPackedOnDevice(t, chosen, slotSrc)) return;
  // The host path owns all of hostRows until its transfer finishes, including on a switch back to device draws.
  CK(cudaEventSynchronize(t.drawDone));
  t.drawUsed = (size_t)t.Smax * n;
  if (pool.packed) {                 // (a quarter of the bytes across, widened on the device)
    gatherPackedRows(t, pool.packed, chosen, slotSrc, t.hostRows);
    *t.hostQuery = chosen[0] == 0;
    const size_t count = (size_t)t.S * n;
    CK(cudaMemcpyAsync(t.msaRows, t.hostRows, count * 4, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(t.queryDrawn, t.hostQuery, 4, cudaMemcpyHostToDevice, STREAM));
    CK(cudaEventRecord(t.drawDone, STREAM));
    if (count) expandMsaCellsK<<<blocks(count), 256, 0, STREAM>>>(t.msaRows, t.deletion, t.msaMask, t.msaPairedRows, count);
    return;
  }
  if (slotSrc) {
    std::vector<int> tc(n); std::vector<float> td(n), tm(n);
    for (int k = 0; k < t.S; ++k)
      lf::unpackSlotRow(pool, chosen[k], slotSrc->data() + (size_t)k * t.slotChains, t.slotChain, t.slotChains, n,
                        t.hostRows + k * n, t.hostDeletion + k * n, t.hostMask + k * n, tc.data(), td.data(), tm.data(),
                        t.hostPaired ? t.hostPaired + k * n : nullptr);
  } else {
    for (int k = 0; k < t.S; ++k)
      lf::unpackMsaRow(pool, (size_t)chosen[k], n, t.hostRows + k * n, t.hostDeletion + k * n, t.hostMask + k * n,
                       t.hostPaired ? t.hostPaired + k * n : nullptr);
  }
  *t.hostQuery = chosen[0] == 0;
  const size_t bytes = (size_t)t.S * n * 4;
  CK(cudaMemcpyAsync(t.msaRows, t.hostRows, bytes, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(t.deletion, t.hostDeletion, bytes, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(t.msaMask, t.hostMask, bytes, cudaMemcpyHostToDevice, STREAM));
  if (t.msaPairedRows) CK(cudaMemcpyAsync(t.msaPairedRows, t.hostPaired, bytes, cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(t.queryDrawn, t.hostQuery, 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaEventRecord(t.drawDone, STREAM));
}
#else
;
#endif

// The rows pass `t.pass` reads (msa_draw.h), into the trunk's MSA buffers. Called by the fold before each pass and
// OUTSIDE a graph capture - a recycle pass replays as one captured graph, and a captured copy would replay one pass's
// rows for ever.
inline void drawMsa(Trunk& t) {
  if (!t.drawn) return;
  if (t.slot) {
    const std::vector<int> chosen = lf::msaDrawRows(t.slotShuffle ? "pass" : "prefix", t.drawSeed, t.pass, t.P, t.S);
    const std::vector<int> src = lf::msaSlotSources(chosen, t.slotOcc, t.P, t.slotChains, t.drawSeed, t.pass, t.slotShuffle);
    fillMsaRows(t, chosen, &src);
    return;
  }
  fillMsaRows(t, t.native ? lf::msaNativeRows(t.drawSeed, t.pass, t.P, t.Smax)
                          : lf::msaDrawRows(t.drawMode, t.drawSeed, t.pass, t.P, t.S));
}

// protenix's MC dropout (shared/af3/msa-draw.js mcDropoutKeep): element (pair row, channel) of a block of `rows`
// projected rows from pair row `row0` kept where its hash reaches the threshold, scaled by 1 / (1 - rate)
__device__ __forceinline__ uint32_t lfMix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
__global__ void mcDropoutK(float* x, size_t rows, int C, size_t row0, uint32_t key, uint32_t threshold, float scale)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const uint32_t row = (uint32_t)(row0 + t / C), c = (uint32_t)(t % C);
  x[t] = lfMix32(lfMix32(key ^ row) + c) >= threshold ? x[t] * scale : 0.f;
}
#else
;
#endif
inline void mcDropout(const Trunk& t, float* x, size_t rows, int C, size_t row0) {
  if (!t.mcOn) return;
  mcDropoutK<<<blocks(rows * C), 256, 0, STREAM>>>(x, rows, C, row0, lf::mcDropoutKey(t.drawSeed, t.pass), t.mcThreshold, t.mcScale);
}

inline void freeTrunk(Trunk& t) {
  if (t.prevPair) { CK(cudaFreeAsync(t.prevPair, STREAM)); ++MEM_GEN; }
  if (t.drawDone) {     // (the trunk's own MSA rows and their staging: makeTrunk)
    CK(cudaEventSynchronize(t.drawDone)); CK(cudaEventDestroy(t.drawDone));
    for (void* p : {(void*)t.msaRows, (void*)t.deletion, (void*)t.msaMask, (void*)t.queryDrawn}) { CK(cudaFree(p)); ++MEM_GEN; }
    if (t.msaPairedRows) { CK(cudaFree(t.msaPairedRows)); t.msaPairedRows = nullptr; ++MEM_GEN; }
    for (void* p : {(void*)t.hostRows, (void*)t.hostDeletion, (void*)t.hostMask, (void*)t.hostQuery}) if (p) CK(cudaFreeHost(p));
    if (t.hostPaired) { CK(cudaFreeHost(t.hostPaired)); t.hostPaired = nullptr; }
  }
  releaseTrunkMsa(t);
  for (void* p : {(void*)t.pair, (void*)t.single, (void*)t.targetFeat, (void*)t.pairMask,
                  (void*)t.prevSingle})
    if (p) freeEither(p);
  t = Trunk{};
}

template <class T> void rnaTemplateEmbedding(Trunk& t);
template <class T> void templateEmbedding(Trunk& t, float* pairOut);     // adds its output into pairOut
__global__ void onehotK(const int* idx, float* out, int n, int classes)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * classes) return;
  int c = (int)(t % classes); int v = idx[t / classes];
  out[t] = v == c ? 1.f : 0.f;
}
#else
;
#endif
template <class PT = float>
__global__ void bondEmbedK(float* pair, const float* bonds, const float* w, size_t pairs, int C, size_t t0 = 0)
#if LF_OWN(0)
{
  if ((C & 3) == 0 && (t0 & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x, c4 = (size_t)(C >> 2);
    if (t4 >= pairs * c4) return;
    float b = bonds[t4 / c4];
    float4 w4 = *(const float4*)(w + ((t4 % c4) << 2)), p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + b * w4.x, p.y + b * w4.y, p.z + b * w4.z, p.w + b * w4.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < pairs * C) pairSt<PT>(pair, t, pairLd<PT>(pair, t) + bonds[t / C] * w[t % C]);
}
#else
;
#endif

// boltz2's two extra z-init terms: token_bonds_type_embed[bond order] (row 0 on an unbonded pair,
// trained non-zero) plus the contact conditioning's unspecified-restraint constant
// Boltz-2's bond-type embedding index from this port's bond code (1 single, 2 double, 3 triple, 4 aromatic, 5 covalent;
// 0 none): genuine Boltz-2 feeds bond_type_ids + 1 (boltz/data/tokenize/boltz2.py: "bond['type'] + 1" over const.py's
// OTHER, SINGLE, DOUBLE, TRIPLE, AROMATIC, COVALENT), so a single bond is 2 and an aromatic one 5. The code went in as
// it is until 2026-12-03 - a single bond read as OTHER and an aromatic ring as TRIPLE: 9yv2's A1CZA placed in 4 of 25
// samples against genuine Boltz-2's 23, its bonds stretched to 1.85 A
__host__ __device__ inline int boltzBondType(int code) { return code > 0 && code < 6 ? code + 1 : 0; }
template <class PT = float>
__global__ void bondTypeEmbedK(float* pair, const float* orders, const float* table, const float* unspecified,
                               size_t pairs, int C, size_t t0 = 0)
#if LF_OWN(0)
{
  if ((C & 3) == 0 && (t0 & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x, c4 = (size_t)(C >> 2);
    if (t4 >= pairs * c4) return;
    int o = orders ? boltzBondType((int)orders[t4 / c4]) : 0;
    if (o < 0 || o >= 7) o = 0;
    int c = (int)(t4 % c4) << 2;
    float4 tb = *(const float4*)(table + o * C + c), un = *(const float4*)(unspecified + c), p = pairLd4<PT>(pair, t4 << 2);
    pairSt4<PT>(pair, t4 << 2, make_float4(p.x + tb.x + un.x, p.y + tb.y + un.y, p.z + tb.z + un.z, p.w + tb.w + un.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * C) return;
  int o = orders ? boltzBondType((int)orders[t / C]) : 0;
  if (o < 0 || o >= 7) o = 0;
  pairSt<PT>(pair, t, pairLd<PT>(pair, t) + table[o * C + t % C] + unspecified[t % C]);
}
#else
;
#endif
inline void bondTypeEmbed(float* pair, size_t pairs, int C, const std::string& pre, bool p16 = false, size_t first = 0) {
  // (first: the first pair this launch covers - a sharded pair's held rows - with `pairs` the end)
  if (!hasW(pre + "tokenBondsTypeEmbed")) return;
  size_t elems = (pairs - first) * C;
  WITH_PT(p16, bondTypeEmbedK<PT><<<blocks((C & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(pair, M.has("batch.bondOrderMatrix") ? Fdev("batch.bondOrderMatrix") : nullptr,
    W(pre + "tokenBondsTypeEmbed"), W(pre + "contactEncodingUnspecified"), pairs, C, first * C));
  // ...and a job's pocket and contact constraints: each pair's term less the unspecified constant just added
  ConstraintTable ct = boltz2ConstraintTable(pre, C);
  WITH_PT(p16, addConstraintTable<PT>(pair, ct, first, pairs, C));
}
// helico's contact map into z_init: pair[i][j] += contact_conditioning[state[i][j]], state 0 unknown, 1 no contact,
// 2 contact (Helico's model/helico.py: `z_init + self.linear_contact(one_hot(contact_state, 3))`, a bias-free 3 -> C_z
// linear, so a row lookup). With no map nothing is added, as Helico's fold(contacts=None) adds nothing - not row 0
// everywhere. The batch's own device copy is the index: no table cached across jobs (a resident server's next job)
inline void helicoContacts(float* pair, size_t pairs, int C, const std::string& pre, bool p16, size_t first) {
  const bool table = hasW(pre + "helicoContact");
  if (table && !M.flag("trunk.dialect.msaFree")) {
    fprintf(stderr, "these weights are Helico's (contact_conditioning) and the input was featurised for another model: "
                    "fold them as --model=helico\n");
    lfExit(1);
  }
  if (!M.has("batch.contactState")) return;
  if (!table || lenW(pre + "helicoContact") != (size_t)3 * C) {
    fprintf(stderr, "the input carries a contact map and these weights have no 3 x %d contact table (Helico's)\n", C); lfExit(1);
  }
  ConstraintTable ct{Fdev("batch.contactState"), W(pre + "helicoContact"), 3};
  WITH_PT(p16, addConstraintTable<PT>(pair, ct, first, pairs, C));
}
// ---------------------------------------------------------------- the trunk's pair in bf16 (t.p16)
// Outside the pair-track updates (which read PAIR16) the trunk's own reads and writes of its pair go through
// these, given the flag: a LayerNorm of pair rows, and a GEMM's output added into them (cuBLAS takes no bf16
// output from f16 or f32 inputs, so in bf16 the product goes to a chunk and one pass adds it)
// (row offsets are given apart from the pointer: a bf16 pair's rows are C halves, not C floats)
template <class TO>
inline void layerNormPairRows(const float* pair, bool p16, size_t r0, TO* out, size_t rows, int C, const std::string& scale,
                              const std::string& offset) {
  if (p16) layerNorm2<P16, TO>(reinterpret_cast<const P16*>(pair) + r0 * C, out, rows, C, scale, offset);
  else layerNorm2<float, TO>(pair + r0 * C, out, rows, C, scale, offset);
}
template <class PT, class TX>
__global__ void pairAddK(float* pair, const TX* x, size_t n, const float* bias = nullptr, int C = 0)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0 && (!bias || (C & 3) == 0)) {
    if (i >= (n >> 2)) return;
    float4 p = pairLd4<PT>(pair, i << 2), v = pairLd4<TX>(reinterpret_cast<const float*>(x), i << 2);
    if (bias) {
      int c4 = C >> 2;
      float4 b = __ldg(reinterpret_cast<const float4*>(bias) + (i % c4));
      v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
    }
    pairSt4<PT>(pair, i << 2, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
    return;
  }
  if (i < n) pairSt<PT>(pair, i, pairLd<PT>(pair, i) + (bias ? toF(x[i]) + bias[i % C] : toF(x[i])));
}
#else
;
#endif
// pair rows [r0, r0 + rows) += X W (X [rows, in] of T), chunked through a scratch product in bf16
template <class T>
inline void linearIntoPair(const T* X, float* pair, bool p16, size_t r0, size_t rows, int in, int C, const std::string& w) {
  if (!p16) { linear<T, float>(X, pair + r0 * C, rows, in, C, w, false, 1.f); return; }
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / C));
  float* tmp = scratch<float>("p16.tmp", per * C);
  P16* base = reinterpret_cast<P16*>(pair) + r0 * C;
  for (size_t a = 0; a < rows; a += per) {
    size_t r = std::min(per, rows - a), elems = r * C;
    linear<T, float>(X + a * in, tmp, r, in, C, w);
    pairAddK<P16, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(reinterpret_cast<float*>(base + a * C), tmp, elems);
  }
}

// The embedder up to and including the template term. `onSeam` sees the pair after each.
template <class T>
void embed(Trunk& t, const std::function<void(const char*, const float*, size_t)>& onSeam)
#if LF_BODY_T
{
  int n = t.n, C = t.C; size_t pairs = (size_t)n * n;
  const std::string E = "trunk.embedder.";
  float* lr = scratch<float>("emb.lr", 2 * (size_t)n * C);
  float* left = lr;
  float* right = lr + (size_t)n * C;
#if LF_EMBED_LR_REUSE && !defined(LF_SCRATCH_PROOF)
  // Only pass zero can furnish the data. A capture can consume it, never establish it.
  // A returned allocation can come back at the very same address. Shared slots can be
  // overwritten without any release. Neither can carry these planes across recycles.
  const bool ownLR = !SCRATCH_NS && !SCRATCH_TALLY && !SCRATCH_DIRECT && !sharded(t) &&
      !shortPair(pairs, C) && !sharedFamily("emb.lr", 2 * (size_t)n * C * sizeof(float));
  if (t.pass == 0) t.embedLR = nullptr;
  const bool haveLR = ownLR && t.pass > 0 && t.embedLR == lr && t.embedLRRelease == SCRATCH_RELEASES;
#else
  constexpr bool haveLR = false;
#endif
  // Only a pass that makes its pair from s_init has this projection early. The
  // template stack uses the pair, leaving t.single available until buildSingle.
  bool singleReady = false;
  if (!haveLR) {
    // the pair from target_feat (AF3), or from s_init = target_feat's single projection (OpenDDE)
    const float* pairSource = t.targetFeat; int sourceWidth = t.F;
    if (M.flag("trunk.dialect.pairInitFromSingle")) {
      singleReady = LF_EMBED_SINGLE_ONCE;
      float* sInit = singleReady ? t.single : scratch<float>("emb.sInit", (size_t)n * t.Cs);
      linear<float, float>(t.targetFeat, sInit, n, t.F, t.Cs, E + "singleActivations");
      pairSource = sInit; sourceWidth = t.Cs;
    }
    linear<float, float>(pairSource, left, n, sourceWidth, C, E + "leftSingle");
    linear<float, float>(pairSource, right, n, sourceWidth, C, E + "rightSingle");
#if LF_EMBED_LR_REUSE && !defined(LF_SCRATCH_PROOF)
    if (ownLR && t.pass == 0 && !capturingNow()) {
      t.embedLR = lr;
      t.embedLRRelease = SCRATCH_RELEASES;
    }
#endif
  }
  const bool chai = M.flag("trunk.dialect.recycleFromInit");
  const size_t hp = heldPairs(t), hf = heldFirst(t);      // (the whole pair, or a sharded pair's held rows)
  float* base = pairBase(t);
  if (sharded(t) && (chai || !t.inPlaceRecycle)) { fprintf(stderr, "a sharded pair recycles in place, and not chai-1\n"); lfExit(1); }
  auto chaiRelEnc = [&]() {
    WITH_PT(t.p16, chaiRelativeEncodingK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(Idev("batch.features.residueIndex"),
      Idev("batch.features.tokenIndex"), M.has("batch.features.cyclicPeriod") ? Idev("batch.features.cyclicPeriod") : nullptr,
      Idev("batch.features.asymId"), Idev("batch.features.entityId"),
      Idev("batch.features.symId"), W(E + "positionActivations"), W(E + "positionActivationsBias"),
      hasW(E + "chaiChainEntity") ? W(E + "chaiChainEntity") : nullptr,
      M.has("batch.declaredBondMatrix") ? Fdev("batch.declaredBondMatrix") ? Fdev("batch.declaredBondMatrix") : nullptr : nullptr,
      hasW(E + "chaiBondTrunk") ? W(E + "chaiBondTrunk") : nullptr, t.pair, n, C));
    // ...and a job's pocket and contact constraints, through the trunk half of chai's restraint columns
    ConstraintTable ct = chai1ConstraintTable("chai.trunk", E + "chaiRestraintTrunk", 0, C);
    WITH_PT(t.p16, addConstraintTable<PT>(t.pair, ct, 0, pairs, C));
  };
  bool recycle12 = false, relDone = false;      // (emb12.cuh)
  if constexpr (std::is_same_v<T, half>) recycle12 = !chai && emb12::on(t.p16, C, n) && lenW(E + "prevEmbedding") == (size_t)C * C;
  if (chai && t.pass == 0) {
    // chai's first pass recycles z_init itself (chai1.py seeds the carry with the initial representation):
    // z = z_init + prev_embedding(LN(z_init)), z_init = left + right + the relative encoding - row by row in place
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    chaiRelEnc();
    onSeam("chai_z_init", t.pair, pairs * C);    // (af3-any-model's tap of the same name: z_init before its recycle)
    size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
    // (sized for the recycle passes, which take the branch below - whole where the card has the room: the trunk graph
    // is captured on the first of them, and a buffer growing inside a capture killed Chai-1 at 988 tokens)
    T* ln = scratch<T>("emb.prevln", (t.inPlaceRecycle || shortPair(pairs, C) ? per : pairs) * C);
    float* prev = scratch<float>("emb.prevproj", per * C);
    // (and linearIntoPair's bf16 staging, which those passes' projection into the pair takes - an empty template stack
    // sized it here by chance until it stopped running when no slot counts)
    if (t.p16 && !t.inPlaceRecycle) scratch<float>("p16.tmp", per * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0), elems = r * C;
      layerNormPairRows<T>(t.pair, t.p16, r0, ln, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linear<T, float>(ln, prev, r, C, C, E + "prevEmbedding");
      WITH_PT(t.p16, pairAddK<PT, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(
        reinterpret_cast<float*>(reinterpret_cast<PT*>(t.pair) + r0 * C), prev, elems));
    }
  } else if (t.inPlaceRecycle) {
    // in place, a chunk of rows at a time: each row's new value reads only the same row of the last pass's
    // pair, so the projection of the old rows is taken first and the rows are then overwritten with
    // left + right + it
    size_t per = std::max<size_t>(1, std::min(hp, CHUNK / C));
    T* ln = scratch<T>("emb.prevln", per * C);
    float* prev = scratch<float>("emb.prevproj", per * C);
    for (size_t r0 = 0; r0 < hp; r0 += per) {
      size_t r = std::min(per, hp - r0);
      layerNormPairRows<T>(t.pair, t.p16, r0, ln, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linear<T, float>(ln, prev, r, C, C, E + "prevEmbedding");
      mcDropout(t, prev, r, C, hf + r0);       // (protenix: its recycled term dropped - mcOn)
      WITH_PT(t.p16, outerSumRowsK<PT><<<blocks((C & 3) == 0 ? (r * (C >> 2)) : (r * C)), 256, 0, STREAM>>>(left, right, prev, base, hf + r0, r, n, C));
    }
  } else {
  // the recycled pair: LayerNorm then projection, which is NOT zero on the first pass - on a card short
  // of room in row chunks
  bool tight = shortPair(pairs, C);
  size_t per = tight ? std::max<size_t>(1, std::min(pairs, CHUNK / C)) : pairs;
  // With a single zero carry, only pass 0 reads ln. Each later pass, including capture, goes through recycleK.
  // MC dropout uses its own chunk buffers below.
  const bool fuseCarry = recycle12 && !tight && recycleFromPair(t);
  const bool oneRow = fuseCarry && t.prevRow;
  T* ln = t.mcOn ? nullptr : scratch<T>("emb.prevln", (oneRow ? 1 : per) * C);
  if (t.p16 && !tight && !oneRow && !t.mcOn) scratch<float>("p16.tmp", std::max<size_t>(1, std::min(per, CHUNK / C)) * C);
  if (t.mcOn) {
    // protenix's MC dropout masks the projected term element by element, so it is projected into its own rows,
    // dropped, then added - not the first pass's broadcast row, nor projected straight into the pair
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    prevRowWhole(t, "the MC-dropout recycle term");
    const size_t rowsPer = std::max<size_t>(1, std::min(pairs, CHUNK / C));
    float* prev = scratch<float>("emb.prevproj", rowsPer * C);
    T* lnc = scratch<T>("emb.prevlnc", rowsPer * C);
    for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
      size_t r = std::min(rowsPer, pairs - r0), elems = r * C;
      layerNormPairRows<T>(t.prevPair, t.p16, r0, lnc, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linear<T, float>(lnc, prev, r, C, C, E + "prevEmbedding");
      mcDropout(t, prev, r, C, r0);
      WITH_PT(t.p16, pairAddK<PT, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(
        reinterpret_cast<float*>(reinterpret_cast<PT*>(t.pair) + r0 * C), prev, elems));
    }
  } else if (t.pass > 0 && fuseCarry) {      // (emb12.cuh, the relative encoding with it)
    emb12::recycle(t.pair, W(E + "prevEmbeddingNormScale"), W(E + "prevEmbeddingNormOffset"), Wh(E + "prevEmbedding"), left, right,
                   Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
                   Idev("batch.features.entityId"), Idev("batch.features.symId"), W(E + "positionActivations"), n,
                   M.flag("trunk.dialect.relposSameResidue"), tokenCyclicPeriod());
    relDone = true;
  } else if (t.pass > 0 && !tight && recycleFromPair(t)) {
    // (the last pass's pair is t.pair until the outer sum below: its LN first, then the sum, then the projection added)
    layerNormPairRows<T>(t.pair, t.p16, 0, ln, pairs, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    onSeam("z_before_prev", t.pair, pairs * C);
    linearIntoPair<T>(ln, t.pair, t.p16, 0, pairs, C, C, E + "prevEmbedding");
  } else if (t.pass == 0 && !M.has("oracle.trunk.stages.z_before_prev")) {
    float* prev0 = scratch<float>("emb.prev0", C);
    layerNormPairRows<T>(t.prevPair, t.p16, 0, ln, 1, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
    linear<T, float>(ln, prev0, 1, C, C, E + "prevEmbedding");
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C, prev0));
  } else if (t.pass > 0 && !tight && recycleFromPair(t)) {
    layerNormPairRows<T>(t.pair, t.p16, 0, ln, pairs, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    onSeam("z_before_prev", t.pair, pairs * C);
    linearIntoPair<T>(ln, t.pair, t.p16, 0, pairs, C, C, E + "prevEmbedding");
  } else {
    prevRowWhole(t, "the copied recycle term");
    WITH_PT(t.p16, outerSumK<PT><<<blocks((C & 3) == 0 ? (pairs * (C >> 2)) : (pairs * C)), 256, 0, STREAM>>>(left, right, t.pair, n, C));
    onSeam("z_before_prev", t.pair, pairs * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      layerNormPairRows<T>(t.prevPair, t.p16, r0, ln, r, C, E + "prevEmbeddingNormScale", E + "prevEmbeddingNormOffset");
      linearIntoPair<T>(ln, t.pair, t.p16, r0, r, C, C, E + "prevEmbedding");
    }
    if (tight) releaseScratch({ "p16." });     // (its chunk is not held into the template stack, which binds there)
  }
  }
  onSeam("z_after_prev", t.pair, pairs * C);
  if (chai) { if (t.pass > 0) chaiRelEnc(); }      // (the first pass added it before the recycle term)
  else if (!relDone) WITH_PT(t.p16, relativeEncodingK<PT><<<blocks((C & 3) == 0 ? (hp * (C >> 2)) : (hp * C)), 256, 0, STREAM>>>(
    Idev("batch.features.residueIndex"), Idev("batch.features.tokenIndex"), Idev("batch.features.asymId"),
    Idev("batch.features.entityId"), Idev("batch.features.symId"), W(E + "positionActivations"),
    base, n, C, 32, 2, hf * C, (hf + hp) * C, M.flag("trunk.dialect.relposSameResidue"), tokenCyclicPeriod()));
  if (M.has("batch.bondMatrix")) {
    // bond_embedding: bias-free, one input column (the token-pair contact); zero for a polymer
    // without links
    if (lenW(E + "bondEmbedding") != (size_t)C) { fprintf(stderr, "bondEmbedding is not 1 x %d\n", C); lfExit(1); }
    WITH_PT(t.p16, bondEmbedK<PT><<<blocks((C & 3) == 0 ? (hp * (C >> 2)) : (hp * C)), 256, 0, STREAM>>>(base, Fdev("batch.bondMatrix"), W(E + "bondEmbedding"), hf + hp, C, hf * C));
  }
  bondTypeEmbed(base, hf + hp, C, E, t.p16, hf);
  helicoContacts(base, hf + hp, C, E, t.p16, hf);
  onSeam("z_init_generic", t.pair, pairs * C);
  if (shortPair(pairs, C)) releaseScratch({ "emb.prevln", "emb.prevproj", "p16." });   // (not held into the template stack)
  templateEmbedding<T>(t, t.pair);     // its projection accumulated into the pair (it reads the pair first)
  if (M.has("batch.rnaTemplates")) rnaTemplateEmbedding<T>(t);
  onSeam("z_after_template", t.pair, pairs * C);
  // msa and single
  auto buildSingle = [&]() {
    if (!singleReady) linear<float, float>(t.targetFeat, t.single, n, t.F, t.Cs, E + "singleActivations");
    T* sln = scratch<T>("emb.prevsln", (size_t)n * t.Cs);
    // (chai's first pass recycles s_init, which t.single holds at this point)
    layerNorm2<float, T>(chai && t.pass == 0 ? t.single : t.prevSingle, sln, n, t.Cs, E + "prevSingleEmbeddingNormScale",
                         E + "prevSingleEmbeddingNormOffset");
    linear<T, float>(sln, t.single, n, t.Cs, t.Cs, E + "prevSingleEmbedding", false, 1.f);
  };
  if (M.flag("trunk.dialect.chaiMsaFeatures")) {
    buildSingle();
    float* fromSingle = scratch<float>("emb.fromTarget", (size_t)n * t.Cm);
    linear<float, float>(t.single, fromSingle, n, t.Cs, t.Cm, E + "extraMsaTargetFeat");
    size_t rows = (size_t)t.S * n;
    if (lenW(E + "msaActivations") != (size_t)41 * t.Cm) { fprintf(stderr, "chai's msa features are not 41 wide\n"); lfExit(1); }
    // (the paired block's row count: a batch without it - a dump's - has none, as af3-any-model's num_paired None)
    const int pairedRows = M.has("batch.pairedRows") ? (int)M.meta("batch.pairedRows") : 0;
    const bool perCell = M.has("batch.msaPaired") && M.has("batch.msaSource");
    int chains = 1; int* chainHit = nullptr;
    if (!perCell && pairedRows > 1) {     // (read only where the batch does not give each cell's pairing itself)
      const int* asym = M.i("batch.features.asymId"); for (int k = 0; k < n; ++k) chains = std::max(chains, asym[k] + 1);
      chainHit = scratch<int>("emb.chainHit", (size_t)t.S * chains);
      CK(cudaMemsetAsync(chainHit, 0, (size_t)t.S * chains * sizeof(int), STREAM));
      chaiChainHitK<<<blocks(rows), 256, 0, STREAM>>>(t.msaRows, t.msaMask, Idev("batch.features.asymId"), chainHit, rows, n, chains);
    }
#if LF_MSA_BF16
    if (t.m16) {
      chaiMsaEmbedK<__nv_bfloat16><<<blocks((t.Cm & 3) == 0 ? (rows * (t.Cm >> 2)) : (rows * t.Cm)), 256, 0, STREAM>>>(t.msaRows, t.deletion, t.msaMask, Idev("batch.features.asymId"),
        chainHit, chains, pairedRows, M.has("batch.isLigand") ? Idev("batch.isLigand") : nullptr, W(E + "msaActivations"),
        W(E + "msaActivationsBias"), fromSingle, t.msa, rows, n, t.Cm,
        M.has("batch.msaSource") ? Idev("batch.msaSource") : nullptr, perCell ? Idev("batch.msaPaired") : nullptr);
    } else
#endif
    chaiMsaEmbedK<float><<<blocks((t.Cm & 3) == 0 ? (rows * (t.Cm >> 2)) : (rows * t.Cm)), 256, 0, STREAM>>>(t.msaRows, t.deletion, t.msaMask, Idev("batch.features.asymId"),
      chainHit, chains, pairedRows, M.has("batch.isLigand") ? Idev("batch.isLigand") : nullptr, W(E + "msaActivations"),
      W(E + "msaActivationsBias"), fromSingle, t.msa, rows, n, t.Cm,
      M.has("batch.msaSource") ? Idev("batch.msaSource") : nullptr, perCell ? Idev("batch.msaPaired") : nullptr);
    ++t.pass;
    return;
  }
  float* fromTarget = scratch<float>("emb.fromTarget", (size_t)n * t.Cm);
  linear<float, float>(t.targetFeat, fromTarget, n, t.F, t.Cm, E + "extraMsaTargetFeat");
  size_t rows = (size_t)t.S * n;
  int msaWidth = (int)(lenW(E + "msaActivations") / t.Cm);
  if (msaWidth != 34 && msaWidth != 35) { fprintf(stderr, "msa feature width %d\n", msaWidth); lfExit(1); }
#if LF_MSA_BF16
  if (t.m16) {
    msaEmbedK<__nv_bfloat16><<<blocks((t.Cm & 3) == 0 ? (rows * (t.Cm >> 2)) : (rows * t.Cm)), 256, 0, STREAM>>>(t.msaRows, t.deletion, W(E + "msaActivations"),
                                                       fromTarget, t.msa, rows, n, t.Cm, msaWidth,
                                                       M.flag("trunk.dialect.msaPairedQueryRow")
                                                         || (M.flag("trunk.dialect.msaPairedQueryRowAligned") && t.S > 1),
                                                       hasW(E + "boltz2DnMsa") ? W(E + "boltz2DnMsa") : nullptr,
                                                       M.has("batch.isDna") ? Idev("batch.isDna") : nullptr, t.queryDrawn,
                                                       t.msaPairedRows);
  } else
#endif
  msaEmbedK<float><<<blocks((t.Cm & 3) == 0 ? (rows * (t.Cm >> 2)) : (rows * t.Cm)), 256, 0, STREAM>>>(t.msaRows, t.deletion, W(E + "msaActivations"),
                                                     fromTarget, t.msa, rows, n, t.Cm, msaWidth,
                                                     M.flag("trunk.dialect.msaPairedQueryRow")
                                                       || (M.flag("trunk.dialect.msaPairedQueryRowAligned") && t.S > 1),
                                                     hasW(E + "boltz2DnMsa") ? W(E + "boltz2DnMsa") : nullptr,
                                                     M.has("batch.isDna") ? Idev("batch.isDna") : nullptr, t.queryDrawn,
                                                     t.msaPairedRows);
  buildSingle();
  ++t.pass;
}
#else
;
#endif

// ---------------------------------------------------------------- template stack
// act[i][j] += row[j] + column[i]   (aatype one-hot projections, per axis)
__global__ void addRowColumnK(float* act, const float* row, const float* col, int n, int C, size_t t0 = 0, size_t tEnd = 0)
#if LF_OWN(0)
{
  size_t end = tEnd ? tEnd : (size_t)n * n * C;
  if ((C & 3) == 0 && (t0 & 3) == 0 && (end & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (end >> 2)) return;
    size_t c4 = (size_t)(C >> 2), ij = t4 / c4;
    int c = (int)(t4 % c4) << 2, i = (int)(ij / n), j = (int)(ij % n);
    float4 a = *(const float4*)(act + (t4 << 2));
    float4 r = *(const float4*)(row + (size_t)j * C + c);
    float4 cl = *(const float4*)(col + (size_t)i * C + c);
    *(float4*)(act + (t4 << 2)) = make_float4(a.x + (r.x + cl.x), a.y + (r.y + cl.y), a.z + (r.z + cl.z), a.w + (r.w + cl.w));
    return;
  }
  size_t t = t0 + (size_t)blockIdx.x * blockDim.x + threadIdx.x;     // ([t0, tEnd): a sharded pair's held rows)
  if (t >= end) return;
  int c = (int)(t % C); size_t ij = t / C; int i = (int)(ij / n), j = (int)(ij % n);
  act[t] += row[(size_t)j * C + c] + col[(size_t)i * C + c];
}
#else
;
#endif
__global__ void reluScaleK(float* x, float s, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) {
      float4 v = reinterpret_cast<const float4*>(x)[i];
      reinterpret_cast<float4*>(x)[i] = make_float4(fmaxf(0.f, v.x * s), fmaxf(0.f, v.y * s), fmaxf(0.f, v.z * s), fmaxf(0.f, v.w * s));
    }
    return;
  }
  if (i < n) x[i] = fmaxf(0.f, x[i] * s);
}
#else
;
#endif
// act += the geometry features of a real template slot: the distogram (one-hot bins) projected,
// and five scalar features each times a per-channel weight (AF3's num_input_dims=0).
// dense[r][idx[r][k]] = val[r][k] for every row's K (column, value) pairs, -1 a padding column
__global__ void scatterRowsK(const int* idx, const float* val, float* dense, size_t rows, int K, int width)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * K) return;
  int c = idx[t];
  if (c >= 0) dense[(t / K) * width + c] = val[t];
}
#else
;
#endif
// (the distogram as each pair's one-hot bin, -1 for none: its row of W0, the one term the one-hot's sum had)
__global__ void templateGeometryK(float* act, const int* bin, const float* pb, const float* uv, const float* bb,
                                  const float* W0, const float* W1, const float* W4, const float* W5,
                                  const float* W6, const float* W7, size_t pairs, int C, size_t t0 = 0)
#if LF_OWN(0)
{
  if ((C & 3) == 0 && (t0 & 3) == 0) {
    size_t t4 = (t0 >> 2) + (size_t)blockIdx.x * blockDim.x + threadIdx.x, c4 = (size_t)(C >> 2);
    if (t4 >= pairs * c4) return;
    int c = (int)(t4 % c4) << 2; size_t p = t4 / c4;
    int b = bin[p];
    float4 v = b >= 0 ? *(const float4*)(W0 + (size_t)b * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    float pbp = pb[p], u0 = uv[p * 3], u1 = uv[p * 3 + 1], u2 = uv[p * 3 + 2], bbp = bb[p];
    float4 w1 = *(const float4*)(W1 + c), w4 = *(const float4*)(W4 + c);
    float4 w5 = *(const float4*)(W5 + c), w6 = *(const float4*)(W6 + c), w7 = *(const float4*)(W7 + c);
    v.x += pbp * w1.x + u0 * w4.x + u1 * w5.x + u2 * w6.x + bbp * w7.x;
    v.y += pbp * w1.y + u0 * w4.y + u1 * w5.y + u2 * w6.y + bbp * w7.y;
    v.z += pbp * w1.z + u0 * w4.z + u1 * w5.z + u2 * w6.z + bbp * w7.z;
    v.w += pbp * w1.w + u0 * w4.w + u1 * w5.w + u2 * w6.w + bbp * w7.w;
    float4 a = *(const float4*)(act + (t4 << 2));
    *(float4*)(act + (t4 << 2)) = make_float4(a.x + v.x, a.y + v.y, a.z + v.z, a.w + v.w);
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  t += t0;                        // (a sharded pair's held rows: pairs is their end)
  if (t >= pairs * C) return;
  int c = (int)(t % C); size_t p = t / C;
  float v = 0.f;
  int b = bin[p];
  if (b >= 0) v += 1.f * W0[(size_t)b * C + c];
  v += pb[p] * W1[c] + uv[p * 3] * W4[c] + uv[p * 3 + 1] * W5[c] + uv[p * 3 + 2] * W6[c] + bb[p] * W7[c];
  act[t] += v;
}
#else
;
#endif
// The template embedding, over the exporter's passes (built as the page's trunk builds them):
// each pass's input is the query term plus - nine-projection embedder - its aatype one-hot
// projected along each axis and, for a real template, its geometry, or - the fused embedder
// (protenix2, boltz2, rf3) - its feature columns projected; then the stack's blocks (wrapped in a
// residual under boltz2), the output LayerNorm, summed with the pass's repeat weight; the sum
// divided by every slot, relu, projected.
__global__ void tmplToHalfK(const float* x, half* y, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) {
      float4 v = reinterpret_cast<const float4*>(x)[i];
      half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
      uint2 w; w.x = *reinterpret_cast<uint32_t*>(&a); w.y = *reinterpret_cast<uint32_t*>(&b);
      reinterpret_cast<uint2*>(y)[i] = w;
    }
    return;
  }
  if (i < n) y[i] = __float2half(x[i]);
}
#else
;
#endif
__global__ void scaleK(float* x, float s, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) {
      float4 v = reinterpret_cast<const float4*>(x)[i];
      reinterpret_cast<float4*>(x)[i] = make_float4(s * v.x, s * v.y, s * v.z, s * v.w);
    }
    return;
  }
  if (i < n) x[i] = s * x[i];
}
#else
;
#endif
__global__ void addScaledK(float* y, const float* x, float s, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3) == 0) {
    if (i < (n >> 2)) {
      float4 yv = reinterpret_cast<const float4*>(y)[i], xv = reinterpret_cast<const float4*>(x)[i];
      reinterpret_cast<float4*>(y)[i] = make_float4(yv.x + s * xv.x, yv.y + s * xv.y, yv.z + s * xv.z, yv.w + s * xv.w);
    }
    return;
  }
  if (i < n) y[i] += s * x[i];
}
#else
;
#endif
// the pair mask times same-chain (helixfold3's template stack, colabfold-jax TEMPLATE_STACK_MULTICHAIN_MASK)
__global__ void sameChainMaskK(const float* __restrict__ pairMask, const int* __restrict__ asymId, float* out, int n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n) return;
  int i = (int)(t / n), j = (int)(t % n);
  out[t] = asymId[i] == asymId[j] ? pairMask[t] : 0.f;
}
#else
;
#endif
__global__ void dup64To128Bf16K(const float* __restrict__ src, P16* __restrict__ dst, size_t pairs)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * 16) return;
  size_t r = t >> 4;
  int c4 = (int)(t & 15);
  float4 v = reinterpret_cast<const float4*>(src + r * 64)[c4];
  P162 a = f2p(v.x, v.y), b = f2p(v.z, v.w);
  uint2 o = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
  reinterpret_cast<uint2*>(dst + r * 128)[c4] = o;
  reinterpret_cast<uint2*>(dst + r * 128 + 64)[c4] = o;
}
#else
;
#endif
__global__ void extract128Bf16To64F32K(const P16* __restrict__ src, float* __restrict__ dst, size_t pairs)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * 16) return;
  size_t r = t >> 4;
  int c4 = (int)(t & 15);
  uint2 in2 = reinterpret_cast<const uint2*>(src + r * 128)[c4];
  float2 a = p2f(*reinterpret_cast<const P162*>(&in2.x));
  float2 b = p2f(*reinterpret_cast<const P162*>(&in2.y));
  reinterpret_cast<float4*>(dst + r * 64)[c4] = make_float4(a.x, a.y, b.x, b.y);
}
#else
;
#endif
// Fused template entry: addRowColumnK + (BF16 convert or 64->128 BF16 duplicate), byte-exact.
template <bool Pad>
__global__ void __launch_bounds__(256, 8) templateEntry64K(
    const float* __restrict__ query, const float* __restrict__ row, const float* __restrict__ col,
    P16* __restrict__ out, int n)
#if LF_OWN(0)
{
  const size_t p = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const size_t total = (size_t)n * n;
  if (p >= total) return;
  const int lane = threadIdx.x & 31;
  const int i = (int)(p / (size_t)n), j = (int)(p - (size_t)i * (size_t)n);
  const float2 a = reinterpret_cast<const float2*>(query)[p * 32 + lane];
  const float2 r = reinterpret_cast<const float2*>(row)[(size_t)j * 32 + lane];
  const float2 c = reinterpret_cast<const float2*>(col)[(size_t)i * 32 + lane];
  const P162 h = f2p(a.x + (r.x + c.x), a.y + (r.y + c.y));
  auto dst = reinterpret_cast<P162*>(out) + p * (Pad ? 64 : 32);
  dst[lane] = h;
  if constexpr (Pad) dst[lane + 32] = h;
}
#else
;
#endif
// Fused single-live-template exit: optional BF16/stride-128 read + 64-ch LayerNorm + repeat + ReLU(divisor), byte-exact.
template <class T, int Stride = 64>
__global__ void __launch_bounds__(256, 8) templateExit64K(
    const T* in, float* out, size_t rows,
    const float* __restrict__ scale, const float* __restrict__ offset, float repeat, float divisor)
#if LF_OWN(0)
{
  const size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int lane = threadIdx.x & 31;
  float x[2], sum = 0.f, sq = 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    x[k] = toF(in[row * Stride + lane + 32 * k]);
    sum += x[k];
    sq += x[k] * x[k];
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    sum += __shfl_xor_sync(~0u, sum, o);
    sq += __shfl_xor_sync(~0u, sq, o);
  }
  const float mean = sum / 64.f, v = sq / 64.f - mean * mean + 1e-5f, inv = rsqrtf(v <= 0.f ? 1e-5f : v);
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int c = lane + 32 * k;
    const float v = (x[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
    out[row * 64 + c] = fmaxf(0.f, (repeat * v) * divisor);
  }
}
#else
;
#endif
__global__ void tmplDupVec64K(const float* src, float* dst, float s)
#if LF_OWN(0)
{
  int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 128) dst[i] = s * src[i & 63];
}
#else
;
#endif
__global__ void tmplBlockDiag64K(const float* src, float* dst)
#if LF_OWN(0)
{
  int t = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 128 * 128) return;
  int r = t >> 7, c = t & 127;
  dst[t] = ((r < 64) == (c < 64)) ? src[(r & 63) * 64 + (c & 63)] : 0.f;
}
#else
;
#endif
__global__ void tmplTriInterleaved64K(const float* src, float* dst)
#if LF_OWN(0)
{
  int t = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 128 * 256) return;
  int r = t >> 8, col = t & 255, c = col >> 1, ab = col & 1;
  dst[t] = ((r < 64) == (c < 64)) ? src[(r & 63) * 128 + ((c & 63) << 1) + ab] : 0.f;
}
#else
;
#endif
__global__ void tmplHeadTrans64K(const float* src, float* dst, float s)
#if LF_OWN(0)
{
  int t = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 128 * 128) return;
  int row = t >> 7, c = t & 127, h = row >> 5, d = row & 31;
  dst[t] = ((d < 16) == (c < 64)) ? (s * src[(h * 16 + (d & 15)) * 64 + (c & 63)]) : 0.f;
}
#else
;
#endif
__global__ void tmplVProj64K(const float* src, float* dst)
#if LF_OWN(0)
{
  int t = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 128 * 128) return;
  int c = t >> 7, col = t & 127, h = col >> 5, d = col & 31;
  dst[t] = ((c < 64) == (d < 16)) ? src[(c & 63) * 64 + h * 16 + (d & 15)] : 0.f;
}
#else
;
#endif
__global__ void tmplBias64K(const float* src, float* dst)
#if LF_OWN(0)
{
  int t = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 128 * 4) return;
  int c = t >> 2, h = t & 3;
  dst[t] = 0.5f * src[(c & 63) * 4 + h];
}
#else
;
#endif
__global__ void tmplTrans1_64K(const float* src, float* dst)
#if LF_OWN(0)
{
  int t = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 128 * 1024) return;
  int c = t >> 10, col = t & 1023, gv = col >> 9, i = col & 511;
  float v = 0.f;
  if (c < 64 && i < 128) v = src[c * 256 + gv * 128 + i];
  else if (c >= 64 && i >= 128 && i < 256) v = src[(c - 64) * 256 + gv * 128 + (i - 128)];
  dst[t] = v;
}
#else
;
#endif
__global__ void tmplTrans2_64K(const float* src, float* dst)
#if LF_OWN(0)
{
  int t = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 512 * 128) return;
  int i = t >> 7, c = t & 127;
  float v = 0.f;
  if (i < 128 && c < 64) v = src[i * 64 + c];
  else if (i >= 128 && i < 256 && c >= 64) v = src[(i - 128) * 64 + (c - 64)];
  dst[t] = v;
}
#else
;
#endif
inline bool ensureTemplateC128Weights(const std::string& P, int nb) {
  static LF_TLS std::set<std::string> built;
  static LF_TLS std::vector<float*> allocs;
  static LF_TLS std::vector<std::string> wKeys, mKeys;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (float* p : allocs) if (p) CK(cudaFreeAsync(p, STREAM));
      for (const auto& k : wKeys) { WF.erase(k); WLEN.erase(k); }
      for (const auto& k : mKeys) M.index.erase(k);
      allocs.clear(); wKeys.clear(); mKeys.clear(); built.clear();
    });
    hooked = true;
  }
  if (built.count(P)) return true;
  if (capturingNow()) return false;
  auto allocReg = [&](const std::string& k, size_t n) -> float* {
    float* p = poolAllocT<float>(n);
    allocs.push_back(p);
    wKeys.push_back(k);
    deviceWeight(k, p, n);
    return p;
  };
  const float invSqrt2 = 0.7071067811865475244f;
  for (int b = 0; b < nb; ++b) {
    const std::string B = P + "blocks." + std::to_string(b);
    const std::string B128 = B + "~c128";
    for (const char* tri : { ".triangleMultiplicationOutgoing", ".triangleMultiplicationIncoming" }) {
      const std::string srcP = B + tri, dstP = B128 + tri;
      for (const char* v : { ".leftNormInputScale", ".leftNormInputOffset", ".centerNormScale", ".centerNormOffset" }) {
        float* d = allocReg(dstP + v, 128);
        tmplDupVec64K<<<1, 128, 0, STREAM>>>(W(srcP + v), d, 1.f);
      }
      for (const char* w : { ".projection", ".gate" }) {
        float* d = allocReg(dstP + w, 128 * 256);
        tmplTriInterleaved64K<<<blocks(128 * 256), 256, 0, STREAM>>>(W(srcP + w), d);
      }
      for (const char* w : { ".outputProjection", ".gatingLinear" }) {
        float* d = allocReg(dstP + w, 128 * 128);
        tmplBlockDiag64K<<<blocks(128 * 128), 256, 0, STREAM>>>(W(srcP + w), d);
      }
    }
    for (const char* att : { ".pairAttention1", ".pairAttention2" }) {
      const std::string srcP = B + att, dstP = B128 + att;
      for (const char* v : { ".actNormScale", ".actNormOffset" }) {
        float* d = allocReg(dstP + v, 128);
        tmplDupVec64K<<<1, 128, 0, STREAM>>>(W(srcP + v), d, 1.f);
      }
      { float* d = allocReg(dstP + ".qProjection", 128 * 128); tmplHeadTrans64K<<<blocks(128 * 128), 256, 0, STREAM>>>(W(srcP + ".qProjection"), d, invSqrt2); }
      { float* d = allocReg(dstP + ".kProjection", 128 * 128); tmplHeadTrans64K<<<blocks(128 * 128), 256, 0, STREAM>>>(W(srcP + ".kProjection"), d, 1.f); }
      { float* d = allocReg(dstP + ".gatingQuery", 128 * 128); tmplHeadTrans64K<<<blocks(128 * 128), 256, 0, STREAM>>>(W(srcP + ".gatingQuery"), d, 1.f); }
      { float* d = allocReg(dstP + ".vProjection", 128 * 128); tmplVProj64K<<<blocks(128 * 128), 256, 0, STREAM>>>(W(srcP + ".vProjection"), d); }
      { float* d = allocReg(dstP + ".pairBiasProjection", 128 * 4); tmplBias64K<<<blocks(128 * 4), 256, 0, STREAM>>>(W(srcP + ".pairBiasProjection"), d); }
      { float* d = allocReg(dstP + ".outputProjection", 128 * 128); tmplHeadTrans64K<<<blocks(128 * 128), 256, 0, STREAM>>>(W(srcP + ".outputProjection"), d, 1.f); }
    }
    {
      const std::string hk = B128 + ".pairAttention1.heads", dk = B128 + ".pairAttention1.dimension";
      M.index[hk] = Entry{'m', 0, 0, 4.0, -1, 0, -1};
      M.index[dk] = Entry{'m', 0, 0, 32.0, -1, 0, -1};
      mKeys.push_back(hk); mKeys.push_back(dk);
    }
    {
      const std::string srcP = B + ".pairTransition", dstP = B128 + ".pairTransition";
      for (const char* v : { ".inputLayerNormScale", ".inputLayerNormOffset" }) {
        float* d = allocReg(dstP + v, 128);
        tmplDupVec64K<<<1, 128, 0, STREAM>>>(W(srcP + v), d, 1.f);
      }
      { float* d = allocReg(dstP + ".transition1", 128 * 1024); tmplTrans1_64K<<<blocks(128 * 1024), 256, 0, STREAM>>>(W(srcP + ".transition1"), d); }
      { float* d = allocReg(dstP + ".transition2", 512 * 128); tmplTrans2_64K<<<blocks(512 * 128), 256, 0, STREAM>>>(W(srcP + ".transition2"), d); }
    }
  }
  pdlMarkPack();
  built.insert(P);
  return true;
}
template <class T>
void templateEmbedding(Trunk& t, float* out)
#if LF_BODY_T
{
  int n = t.n, Cq = t.C;
  // no slot that counts (boltz2's empty ones weigh zero): the stack would add outputLinear(relu(0)) - nothing, the
  // projection has no bias - so none of its pair-sized buffers is made (8.8 GB a rank at 16,549 tokens on 8 x 40 GB,
  // past the card, for a stack that skips every pass)
  if (M.has("template.passes")) {
    int counted = 0;
    for (int k = 0; k < (int)M.meta("template.passes"); ++k) counted += M.meta("template." + std::to_string(k) + ".repeat") != 0.;
    if (!counted) return;
  }
  // (sharded: the previous pass's triangle and attention exchange buffers given back here, and this stack's own at its
  // end - kept for the next stack's (sizes alike: the 64-channel slabs and the 128-channel triangle planes) or freed
  // where a rank is short; held from the template stack to the trunk's end they were 9 GB of a 10,127-token rank's
  // 37.4 GB peak, in the MSA stack)
  // (a card short of room alone: its passes run eagerly, where a captured pass holds its buffers for its replays)
  const bool giveBack = sharded(t) && shortPair((size_t)n * n, Cq);
  // (and the trunk's z^T slab, which nothing reads in this stack: its 64-channel f32 slabs are the 128-channel bf16 one's
  // size, so the stack takes it from the pool and gives it back at its end - a slab a rank, 4.7 GB at 13,091 tokens on 8)
  const size_t zTBytes = giveBack && t.zTS ? t.zTS->bytes : 0;
  if (giveBack) { mg::release({ "sh.ta", "sh.tb", "sh.tp", "sh.bias", "sh.zT" }); t.zTS = nullptr; }
  // (a sharded pair: every pair-sized tensor here is this rank's rows, `pairs` of them from global pair hf)
  const size_t pairs = heldPairs(t), hf = heldFirst(t), allPairs = (size_t)n * n;
  const std::string P = "trunk.template.";
  int Ct = (int)M.meta(P + "channels");
  bool fused = M.flag(P + "fused");
  if (!M.has("template.passes")) {
    fprintf(stderr, "this input was exported before template passes: featurise it again with cpp/featurise/af3-featurise\n"); lfExit(1);
  }
  int passes = (int)M.meta("template.passes"), templates = (int)M.meta("template.templates");
  int width = (int)M.meta("template.featureWidth");
  bool outer = M.flag("template.outerResidual");
  if (fused && lenW(P + "aProjection") != (size_t)width * Ct) {
    fprintf(stderr, "template features are %d wide, the projection takes %zu\n", width, lenW(P + "aProjection") / Ct); lfExit(1);
  }
  // The query term, LN(pair) projected - the same for every pass. On a card short of room it is not
  // kept: each pass recomputes it into its activation in row chunks (the normalised pair is read once,
  // by the projection), which is a pair-sized tensor fewer for a LayerNorm and a narrow GEMM a pass.
  // (asked of the WHOLE pair: shortPair takes a rank's share itself - asked of the held rows, a sharded rank's stack was
  // never short of room and kept its query and LayerNorm whole, 12.4 GB of a simulated rank of 8's 13,832 tokens)
  bool tight = shortPair(allPairs, Cq);
  size_t per = tight ? std::max<size_t>(1, std::min(pairs, CHUNK / Cq)) : pairs;
  // one pass that counts (no templates, or one): its normalised activation IS the sum, scaled in place by
  // its repeat - the same products in the same order as adding it to a zeroed sum, without the sum
  int live = 0; for (int k = 0; k < passes; ++k) live += M.meta("template." + std::to_string(k) + ".repeat") != 0.;
  // (opus, warp 8832b630: one pass that counts - the query projected straight into its activation in the loop, never kept
  // and copied; pairs x Ct f32 less and a copy a pass. Several: kept and copied into each. --define=LF_TMPL_QDIRECT=0: kept)
#ifndef LF_TMPL_QDIRECT
#define LF_TMPL_QDIRECT 1
#endif
  const bool queryDirect = LF_TMPL_QDIRECT && !tight && live == 1 && !sharded(t);
  // A direct query may fuse its LayerNorm. Keep the original reservation before parking on the tight path.
  T* ln = queryDirect ? nullptr : scratch<T>("tmpl.ln", per * Cq);
  // with one pass the trunk's pair is read before the stack (the query) and after it (the output) and not in between: on
  // a card short of room it waits in host memory while the stack runs - parked BEFORE the activation is made, the query
  // read from the parked copy (pinned, a kernel reads it over the bus, once): made beside the pair, the f32 activation
  // was the card's limit (9,200 tokens on 40 GB: 21.7 GB of it beside the 21.7 GB pair)
  const bool parked = live == 1 && tight && out == t.pair && !sharded(t) && parkWorthIt("tmpl.pairOnCard", pairs * (size_t)(Cq + Ct) * 4);
  if (parked) { parkToHost(t.pair, pairs * Cq * (t.p16 ? 2 : 4)); out = nullptr; }
  const float* pairSrc = parked ? PARK_HOST : t.pair;
  auto queryInto = [&](float* dst) {
    if (!ln) ln = scratch<T>("tmpl.ln", per * Cq);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      layerNormPairRows<T>(pairSrc, t.p16, r0, ln, r, Cq, P + "queryEmbeddingNormScale", P + "queryEmbeddingNormOffset");
      linear<T, float>(ln, dst + r0 * Ct, r, Cq, Ct, P + (fused ? "zProjection" : "templatePairEmbedding8"));
    }
  };
  float* query = tight || queryDirect ? nullptr : scratch<float>("tmpl.query", pairs * Ct);
  if (!tight && !queryDirect) queryInto(query);
  // (sharded: act and its z^T twin in shared buffers, for the stack's transposes)
  mg::Shared *actS = nullptr, *actTS = nullptr;
  if (sharded(t)) {
    const size_t slab = (size_t)sh::maxStored(n) * n * Ct * 4;
    actS = &mg::shared("sh.tz" + std::to_string(Ct), slab); actTS = &mg::shared("sh.tzT" + std::to_string(Ct), slab);
  }
  float* act = sharded(t) ? (float*)actS->local : scratch<float>("tmpl.act", pairs * Ct);
  float* actBase = act - hf * Ct;                 // (indexed by global pair)
  float* before = outer ? scratch<float>("tmpl.before", pairs * Ct) : nullptr;
  float* summed = live == 1 ? act : scratch<float>("tmpl.summed", pairs * Ct);
  half* summed16 = nullptr;          // (parked: the sum in f16, made before the pair comes home)
  if (live != 1) CK(cudaMemsetAsync(summed, 0, pairs * Ct * 4, STREAM));
  float* oh = scratch<float>("tmpl.onehot", (size_t)n * 31);
  float* rc = scratch<float>("tmpl.rc", 2 * (size_t)n * Ct); float* row = rc, *col = rc + (size_t)n * Ct;
  int nb = 0; while (M.has(P + "blocks." + std::to_string(nb) + ".pairTransition.transition1")) ++nb;
  // helixfold3 masks its template pairformer by same chain as well as padding (its TemplateEmbedder's multichain_mask):
  // nothing to do on one chain; on several the stack runs under that mask, which is never all ones
  const float* stackMask = t.pairMask;
  const bool allOnes = MASK_ALL_ONES;
  if (M.flag("trunk.dialect.templateMultichainMask")) {
    const int* asym = M.i("batch.features.asymId");
    bool chains = false;
    for (int i = 1; i < n && !chains; ++i) chains = asym[i] != asym[0];
    if (chains) {
      if (sharded(t)) { fprintf(stderr, "a same-chain template mask runs on one GPU only\n"); lfExit(1); }
      float* m = scratch<float>("tmpl.chainMask", allPairs);
      sameChainMaskK<<<blocks(allPairs), 256, 0, STREAM>>>(t.pairMask, Idev("batch.features.asymId"), m, n);
      stackMask = m; MASK_ALL_ONES = false;
    }
  }
  bool anyRealTmpl = fused;
  for (int kp = 0; kp < passes && !anyRealTmpl; ++kp) {
    std::string Sp = "template." + std::to_string(kp) + ".";
    if (M.meta(Sp + "repeat") != 0. && M.has(Sp + "distogramBin")) anyRealTmpl = true;
  }
  static const bool tmplFuseIo = true;
  static const bool tmplProjEntry = true;
  static const bool tmplProjExit = true;
  bool canUseC128 = false, canUseTmpl64 = false;
  if constexpr (std::is_same_v<T, half>) {
    auto tmpl64ShapesOk = [&]() -> bool {
      for (int b = 0; b < nb; ++b) {
        const std::string B = P + "blocks." + std::to_string(b);
        const bool ok = M.has(B + ".pairAttention1.heads") && (int)M.meta(B + ".pairAttention1.heads") == 4 &&
                        (int)M.meta(B + ".pairAttention1.dimension") == 16 &&
                        hasW(B + ".pairTransition.transition1") && lenW(B + ".pairTransition.transition1") == (size_t)2 * 64 * 128 &&
                        lenW(B + ".triangleMultiplicationOutgoing.projection") == (size_t)2 * 64 * 64 &&
                        lenW(B + ".triangleMultiplicationIncoming.projection") == (size_t)2 * 64 * 64 &&
                        !hasW(B + ".pairAttention1.gatingQueryBias") && !hasW(B + ".pairAttention1.outputProjectionBias") &&
                        !hasW(B + ".pairAttention2.gatingQueryBias") && !hasW(B + ".pairAttention2.outputProjectionBias") &&
                        !isDeadTriangle(B + ".triangleMultiplicationOutgoing") && !isDeadTriangle(B + ".triangleMultiplicationIncoming") &&
                        !isDeadGridAttention(B + ".pairAttention1") && !isDeadGridAttention(B + ".pairAttention2") &&
                        !isDeadTransition(B + ".pairTransition") && !triangleBiased(B + ".triangleMultiplicationOutgoing");
        if (!ok) return false;
      }
      return nb > 0;
    };
    const bool shapes64Ok = (Ct == 64 && nb > 0 && hopperKernels() && bf16Tensor() && !M.flag("trunk.dialect.bf16TriAttBias")) ? tmpl64ShapesOk() : false;
    static const int tmplC128Mask = 1;
    const bool modeOk = fp8TriHopper() ? ((tmplC128Mask & 1) != 0) : ((tmplC128Mask & 2) != 0);
    if (lfmath::allowApprox() && modeOk && !anyRealTmpl && shapes64Ok &&
        !tight && !sharded(t) && !M.flag("trunk.dialect.parallelPairformer") &&
        n >= h90Min() && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS && !shortPair(pairs, 128)) {
      if (ensureTemplateC128Weights(P, nb)) canUseC128 = true;
    }
    static const int tmpl64Env = 1;
    static constexpr int tmpl64Limit = 1408;
#if LF_TMPL64_LONG
    const int tmpl64MaxN = TMPL64_LONG_JOB ? 2048 : tmpl64Limit;
#else
    constexpr int tmpl64MaxN = tmpl64Limit;
#endif
    if (tmpl64Env > 0 && !canUseC128 && lfmath::allowApprox() && shapes64Ok &&
        Cq == 128 && t.p16 && !PAIR16 && !tight && !outer && !sharded(t) &&
        n >= 128 && n <= tmpl64MaxN && MASK_ALL_ONES && !M.flag("trunk.dialect.parallelPairformer") &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && !flashRegStaged() && !FLASH_QHI && fl90::use(n, (size_t)n)) {
      canUseTmpl64 = true;
#if LF_TMPL64_LONG
      if (n > tmpl64Limit) {
        // C447, dense OpenBind-0 only. Preserve C128 priority and
        // fall back to the original padded path if space is tight.
        const int lp64 = trianglePlaneSize(n, 64);
        const size_t plane = (size_t)lp64 * lp64;
        const size_t pairBytes = pairs * 64 * sizeof(__nv_bfloat16);
        const size_t biasBytes = (size_t)4 * n * gridBiasStride(n) * sizeof(half);
        const size_t abBytes = std::max<size_t>(128 * plane, 256 * pairs) * sizeof(uint16_t);
        const size_t pgBytes = std::max<size_t>(plane, pairs) * 64 * sizeof(uint16_t);
        canUseTmpl64 = leverForScratch("tmpl.t64.long", {
            {"tmpl.t64.pair", pairBytes}, {"tmpl.t64.bias", biasBytes},
            {"tmpl.t64.ab", abBytes}, {"tmpl.t64.pg", pgBytes}});
      }
#endif
    }
  }
  bool fusedExit = false, fusedExitProj = false;
  for (int k = 0; k < passes; ++k) {
    std::string S = "template." + std::to_string(k) + ".";
    float repeat = (float)M.meta(S + "repeat");
    if (repeat == 0.f) continue;                // a slot weighed zero (boltz2's empty ones)
    const bool simpleEntryBase = !fused && !M.has(S + "distogramBin") && !hasW(P + "templateFeatureBias") && !outer && hf == 0;
    const bool doProjEntry = std::is_same_v<T, half> && tmplProjEntry && hopperKernels() && t.p16 && !parked &&
                             queryDirect && Cq == 128 && Ct == 64 && simpleEntryBase &&
                             lenW(P + "templatePairEmbedding8") == (size_t)Cq * Ct;
    const bool simpleEntry = !doProjEntry && tmplFuseIo && canUseC128 && simpleEntryBase;
    bool entry12 = false;      // (emb12.cuh: the query, its LayerNorm and the aatype terms in one kernel)
    if constexpr (std::is_same_v<T, half>)
      entry12 = !doProjEntry && !simpleEntry && !fused && !parked && queryDirect && emb12::on(t.p16, Cq, n) && Ct == 64 &&
                lenW(P + "templatePairEmbedding8") == (size_t)Cq * Ct;
    if (!doProjEntry && !entry12) {
      if (tight || queryDirect) queryInto(act);
      else CK(cudaMemcpyAsync(act, query, pairs * Ct * 4, cudaMemcpyDeviceToDevice, STREAM));
    }
    if (fused) {
      // the exporter's sparse rows scattered back into the dense [pairs, width] matrix, then the same projection
      int K = (int)M.meta(S + "featuresK");
      if (M.len(S + "featuresIdx") != allPairs * K) { fprintf(stderr, "%sfeatures: %zu entries, not %zu x %d\n", S.c_str(), M.len(S + "featuresIdx"), allPairs, K); lfExit(1); }
#ifndef LF_TMPL_FEAT_CHUNK
#define LF_TMPL_FEAT_CHUNK 1
#endif
#if LF_TMPL_FEAT_CHUNK
      const size_t maxRows = (size_t(16) << 20) / (size_t)width;
      const size_t perF = std::max<size_t>(1, std::min(pairs, maxRows >= 256 ? (maxRows & ~size_t(255)) : maxRows));
      float* dense = scratch<float>("tmpl.features", perF * width);
      for (size_t r0 = 0; r0 < pairs; r0 += perF) {
        const size_t cur = std::min(perF, pairs - r0);
        CK(cudaMemsetAsync(dense, 0, cur * width * 4, STREAM));
        scatterRowsK<<<blocks(cur * K), 256, 0, STREAM>>>(Idev(S + "featuresIdx") + (hf + r0) * K,
                                                          Fdev(S + "featuresVal") + (hf + r0) * K,
                                                          dense, cur, K, width);
        linear<float, float>(dense, act + r0 * Ct, cur, width, Ct, P + "aProjection", false, 1.f);
      }
#else
      float* dense = scratch<float>("tmpl.features", pairs * width);
      CK(cudaMemsetAsync(dense, 0, pairs * width * 4, STREAM));
      scatterRowsK<<<blocks(pairs * K), 256, 0, STREAM>>>(Idev(S + "featuresIdx") + hf * K, Fdev(S + "featuresVal") + hf * K, dense,
                                                         pairs, K, width);
      linear<float, float>(dense, act, pairs, width, Ct, P + "aProjection", false, 1.f);
#endif
    } else {
      onehotK<<<blocks((size_t)n * 31), 256, 0, STREAM>>>(Idev(S + "aatype"), oh, n, 31);   // on the device: capturable
      linear<float, float>(oh, row, n, 31, Ct, P + "templatePairEmbedding2");
      linear<float, float>(oh, col, n, 31, Ct, P + "templatePairEmbedding3");
      if (!doProjEntry && !simpleEntry) {
        if (entry12) emb12::query(pairSrc, W(P + "queryEmbeddingNormScale"), W(P + "queryEmbeddingNormOffset"), Wh(P + "templatePairEmbedding8"), row, col, act, n);
        else addRowColumnK<<<blocks((Ct & 3) == 0 ? (pairs * (Ct >> 2)) : (pairs * Ct)), 256, 0, STREAM>>>(actBase, row, col, n, Ct, hf * Ct, (hf + pairs) * Ct);
        if (M.has(S + "distogramBin")) {
          int bins = (int)(lenW(P + "templatePairEmbedding0") / Ct);
          if (M.len(S + "distogramBin") != allPairs || (int)M.meta(S + "distogramBins") != bins) {
            fprintf(stderr, "%sdistogram: %zu pairs of %d bins, not %zu of %d\n", S.c_str(), M.len(S + "distogramBin"),
                    (int)M.meta(S + "distogramBins"), allPairs, bins); lfExit(1);
          }
          templateGeometryK<<<blocks((Ct & 3) == 0 ? (pairs * (Ct >> 2)) : (pairs * Ct)), 256, 0, STREAM>>>(actBase, Idev(S + "distogramBin"), Fdev(S + "pseudoBetaMask2d"),
            Fdev(S + "unitVector"), Fdev(S + "backboneMask2d"), W(P + "templatePairEmbedding0"), W(P + "templatePairEmbedding1"),
            W(P + "templatePairEmbedding4"), W(P + "templatePairEmbedding5"), W(P + "templatePairEmbedding6"),
            W(P + "templatePairEmbedding7"), hf + pairs, Ct, hf * Ct);
        }
      }
    }
    // chai-1's fused projection's bias, once on the stack's input (af3-any-model FUSED_TEMPLATE_FEATURE_BIAS)
    if (hasW(P + "templateFeatureBias")) launchAddBiasK(act, W(P + "templateFeatureBias"), pairs, Ct);
    if (outer) CK(cudaMemcpyAsync(before, act, pairs * Ct * 4, cudaMemcpyDeviceToDevice, STREAM));
    // (and a sharded rank's share: the stack holds three 64-channel f32 shares and the triangle's operand share beside
    // it - 12,350 tokens on 4 ran out here)
    const bool shareParked = live == 1 && tight && out == t.pair && sharded(t);
    if (shareParked) { parkShare(t); out = nullptr; }
    const bool chaiMask = M.flag("trunk.dialect.chaiTemplates") && (M.has(S + "coverageMask2d") || M.has(S + "pseudoBetaMask2d"));
    const bool canFuseExit = tmplFuseIo && Ct == 64 && live == 1 && !outer && !parked && !shareParked && !chaiMask;
    const bool doProjExit = std::is_same_v<T, half> && lfmath::allowApprox() && tmplProjExit && hopperKernels() &&
                            t.p16 && out == t.pair && Cq == 128 && canFuseExit &&
                            lenW(P + "outputLinear") == (size_t)Ct * Cq;
    const float divisor = 1.f / (1e-7f + templates);
    bool usedC128 = false, usedTmpl64 = false;
    P16* act128 = nullptr;
    __nv_bfloat16* p64 = nullptr;
    if constexpr (std::is_same_v<T, half>) {
      if (canUseC128) {
        act128 = scratch<P16>("tmpl.act128", pairs * 128);
        if (doProjEntry) tmpl90::launchEntryProj64<1>(
            reinterpret_cast<const __nv_bfloat16*>(pairSrc), W(P + "queryEmbeddingNormScale"), W(P + "queryEmbeddingNormOffset"),
            Wh(P + (fused ? "zProjection" : "templatePairEmbedding8")), row, col, act128, n);
        else if (simpleEntry) templateEntry64K<true><<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(act, row, col, act128, n);
        else dup64To128Bf16K<<<blocks(pairs * 16), 256, 0, STREAM>>>(act, act128, pairs);
        const bool was16 = PAIR16;
        PAIR16 = true;
        for (int b = 0; b < nb; ++b) {
          std::string B128 = P + "blocks." + std::to_string(b) + "~c128";
          pairUpdates<T>(reinterpret_cast<float*>(act128), stackMask, n, 128, B128, t.swap, t.divide, 4, false);
        }
        PAIR16 = was16;
        if (!canFuseExit) extract128Bf16To64F32K<<<blocks(pairs * 16), 256, 0, STREAM>>>(act128, act, pairs);
        usedC128 = true;
      } else if (canUseTmpl64) {
        using B16 = __nv_bfloat16;
        p64 = scratch<B16>("tmpl.t64.pair", pairs * 64);
        if (doProjEntry) tmpl90::launchEntryProj64<2>(
            reinterpret_cast<const B16*>(pairSrc), W(P + "queryEmbeddingNormScale"), W(P + "queryEmbeddingNormOffset"),
            Wh(P + (fused ? "zProjection" : "templatePairEmbedding8")), row, col, p64, n);
        else toBf16K<<<blocks(pairs * 64), 256, 0, STREAM>>>(act, p64, pairs * 64);
        const int Lp = trianglePlaneSize(n, 64);
        const size_t cs = (size_t)Lp * Lp;
        const int mC = triangleContractM(n) < Lp ? triangleContractM(n) : Lp;
        const float alpha = t.divide ? 1.f / n : 1.f;
        const int stride = gridBiasStride(n);
        half* bias = scratch<half>("tmpl.t64.bias", (size_t)4 * n * stride);
        uint16_t* r1 = scratch<uint16_t>("tmpl.t64.ab", std::max<size_t>(2 * 64 * cs, 256 * pairs));
        uint16_t* r2 = scratch<uint16_t>("tmpl.t64.pg", std::max<size_t>(cs, pairs) * 64);
        B16* a = reinterpret_cast<B16*>(r1);
        B16* b = a + cs * 64;
        half* qkvg = reinterpret_cast<half*>(r1);
        B16* pr = reinterpret_cast<B16*>(r2);
        half* gath = reinterpret_cast<half*>(r2);
        for (int blk = 0; blk < nb; ++blk) {
          const std::string B = P + "blocks." + std::to_string(blk);
          const std::string TO = B + ".triangleMultiplicationOutgoing", TI = B + ".triangleMultiplicationIncoming";
          const std::string A1 = B + ".pairAttention1", A2 = B + ".pairAttention2", TR = B + ".pairTransition";
          tmpl64::launchTin64(p64, Wh(TO + ".projection"), Wh(TO + ".gate"), W(TO + ".leftNormInputScale"), W(TO + ".leftNormInputOffset"),
                              a, b, n, Lp, false);
          triContractTN(mC, Lp, cs, Lp, cs, 64, alpha, b, a, pr, false);
          tmpl64::launchToutgTin64(pr, p64, W(TO + ".centerNormScale"), W(TO + ".centerNormOffset"), Wh(TO + ".outputProjection"),
                                   W(TO + ".leftNormInputScale"), W(TO + ".leftNormInputOffset"), Wh(TO + ".gatingLinear"),
                                   Wh(TI + ".projection"), Wh(TI + ".gate"), W(TI + ".leftNormInputScale"), W(TI + ".leftNormInputOffset"),
                                   a, b, n, Lp);
          triContractTN(mC, Lp, cs, Lp, cs, 64, alpha, b, a, pr, false);
          tmpl64::launchToutGin64(pr, p64, W(TI + ".centerNormScale"), W(TI + ".centerNormOffset"), Wh(TI + ".outputProjection"),
                                  W(TI + ".leftNormInputScale"), W(TI + ".leftNormInputOffset"), Wh(TI + ".gatingLinear"),
                                  W(A1 + ".actNormScale"), W(A1 + ".actNormOffset"),
                                  Wh(A1 + ".qProjection"), Wh(A1 + ".kProjection"), Wh(A1 + ".vProjection"), Wh(A1 + ".gatingQuery"),
                                  Wh(A1 + ".pairBiasProjection"), qkvg, bias, n, Lp, stride);
          if (!flashGrid2RDirect<half>(qkvg, bias, stride, nullptr, gath, n, 4, 16, (size_t)n, 0.25f, false)) {
            fprintf(stderr, "tmpl64: no D16 attention for %d tokens\n", n); lfExit(1);
          }
          tmpl64::launchGoutgGin64(gath, p64, Wh(A1 + ".outputProjection"), W(A2 + ".actNormScale"), W(A2 + ".actNormOffset"),
                                   Wh(A2 + ".qProjection"), Wh(A2 + ".kProjection"), Wh(A2 + ".vProjection"), Wh(A2 + ".gatingQuery"),
                                   Wh(A2 + ".pairBiasProjection"), qkvg, bias, n, stride, t.swap);
          if (!flashGrid2RDirect<half>(qkvg, bias, stride, nullptr, gath, n, 4, 16, (size_t)n, 0.25f, false)) {
            fprintf(stderr, "tmpl64: no D16 attention for %d tokens\n", n); lfExit(1);
          }
          tmpl64::launchGoutTrans64(gath, p64, Wh(A2 + ".outputProjection"), W(TR + ".inputLayerNormScale"), W(TR + ".inputLayerNormOffset"),
                                    Wh(TR + ".transition1"), Wh(TR + ".transition2"), n, true);
        }
        if (!canFuseExit) pairRowsF32K<<<blocks((pairs * 64) >> 2), 256, 0, STREAM>>>(p64, act, pairs * 64);
        usedTmpl64 = true;
      } else if (doProjEntry) {
        tmpl90::launchEntryProj64<0>(
            reinterpret_cast<const __nv_bfloat16*>(pairSrc), W(P + "queryEmbeddingNormScale"), W(P + "queryEmbeddingNormOffset"),
            Wh(P + (fused ? "zProjection" : "templatePairEmbedding8")), row, col, act, n);
      }
    }
    if (!usedC128 && !usedTmpl64) {
      for (int b = 0; b < nb; ++b) {
        std::string B = P + "blocks." + std::to_string(b);
        int factor = (int)(lenW(B + ".pairTransition.transition1") / ((size_t)Ct * Ct * 2));
        if (M.flag("trunk.dialect.parallelPairformer"))        // chai: its parallel pair-only iteration
          parallelPairUpdates<T>(act, t.pairMask, n, Ct, B, t.swap, t.divide, factor, { PairUpdate::TriOut, PairUpdate::TriIn,
            PairUpdate::GridRow, PairUpdate::GridCol, PairUpdate::Transition });
        else if (sharded(t)) sh::pairUpdates<T>(*actS, actTS, "sh.tzT" + std::to_string(Ct), t.pairMask, n, Ct, B, t.swap, t.divide, factor);
        else { TIGHT_STACK = tight; pairUpdates<T>(act, stackMask, n, Ct, B, t.swap, t.divide, factor, tight); TIGHT_STACK = false; }
      }
    }
    if (doProjExit) {
      if (usedC128) tmpl90::launchExitProj64<__nv_bfloat16, 128>(
          reinterpret_cast<const __nv_bfloat16*>(act128), W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"),
          Wh(P + "outputLinear"), reinterpret_cast<__nv_bfloat16*>(out), pairs, repeat, divisor);
      else if (usedTmpl64) tmpl90::launchExitProj64<__nv_bfloat16, 64>(
          p64, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"),
          Wh(P + "outputLinear"), reinterpret_cast<__nv_bfloat16*>(out), pairs, repeat, divisor);
      else tmpl90::launchExitProj64<float, 64>(
          act, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"),
          Wh(P + "outputLinear"), reinterpret_cast<__nv_bfloat16*>(out), pairs, repeat, divisor);
      fusedExitProj = true;
      fusedExit = true;
      continue;
    }
    if (LF_EMB12_EXIT && std::is_same_v<T, half> && canFuseExit && !usedC128 && !usedTmpl64 && F32_TF32 && out == t.pair && emb12::on(t.p16, Cq, n) &&
        lenW(P + "outputLinear") == (size_t)Ct * Cq) {
      emb12::exit(act, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"), W(P + "outputLinear"), out, pairs, repeat, divisor);      // (a sharded pair: the rows this card holds)
      fusedExitProj = fusedExit = true;
      continue;
    }
    if (canFuseExit) {
      if (usedC128) templateExit64K<P16, 128><<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(
          act128, act, pairs, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"), repeat, divisor);
      else if (usedTmpl64) templateExit64K<__nv_bfloat16, 64><<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(
          p64, act, pairs, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"), repeat, divisor);
      else templateExit64K<float, 64><<<(unsigned)((pairs + 7) / 8), 256, 0, STREAM>>>(
          act, act, pairs, W(P + "outputLayerNormScale"), W(P + "outputLayerNormOffset"), repeat, divisor);
      fusedExit = true;
      continue;
    }
    if (outer) launchAddK(act, before, pairs * Ct);
    // in place: act is the pass's own and is written afresh by the next (one warp a row, each lane
    // reading an element before writing it)
    layerNorm2<float, float>(act, act, pairs, Ct, P + "outputLayerNormScale", P + "outputLayerNormOffset");
    // chai masks each template's output by template_mask_i & template_mask_j: a resolved, aligned residue both ends, the
    // CB or not and across chains (its trunk ANDs template_input_masks with token_pair_mask only) - coverageMask2d from
    // the featuriser; an export from before it carries only the pseudo-beta mask (CB both ends, same chain)
    if (chaiMask) {
      const std::string mask = S + (M.has(S + "coverageMask2d") ? "coverageMask2d" : "pseudoBetaMask2d");
      scaleRowsK<float><<<blocks(pairs * Ct), 256, 0, STREAM>>>(act, Fdev(mask) + hf, pairs, Ct);
    }
    const size_t pc4 = ((pairs * Ct) & 3) == 0 ? ((pairs * Ct) >> 2) : (pairs * Ct);
    if (live == 1) scaleK<<<blocks(pc4), 256, 0, STREAM>>>(act, repeat, pairs * Ct);
    else addScaledK<<<blocks(pc4), 256, 0, STREAM>>>(summed, act, repeat, pairs * Ct);
    if (parked) {
      releaseScratch({ "tri.", "trib.", "grid.", "mpfa.", "ri.", "tr.", "st." });
#if defined(LF_TRIATTN_CROSSQK_SM80) && LF_TRIATTN_CROSSQK_SM80
      releaseScratch({ "crossqk." });
#endif
      // the activation (one pass: the sum itself) relu'd, divided and taken to f16 before the pair comes home - beside the
      // pair the f32 activation was the card's limit (512 bytes a pair at 7,800 tokens), the f16 one 384
      reluScaleK<<<blocks(pc4), 256, 0, STREAM>>>(summed, 1.f / (1e-7f + templates), pairs * Ct);
      summed16 = scratch<half>("tmpl.sum16", pairs * Ct);
      tmplToHalfK<<<blocks(pc4), 256, 0, STREAM>>>(summed, summed16, pairs * Ct);
      releaseScratch({ "tmpl.act" }); act = summed = nullptr;
      unparkFromHost(t.pair, pairs * Cq * (t.p16 ? 2 : 4)); out = t.pair;
    }
    if (shareParked) {    // (the stack's z^T and triangle shares first - only its activation is read from here: 16 GB of
                          //  them beside the share coming home was 0.1 GB too many a rank at 12,350 tokens on 4)
      releaseScratch({ "tri.", "trib.", "grid.", "mpfa.", "ri.", "tr.", "st." });
#if defined(LF_TRIATTN_CROSSQK_SM80) && LF_TRIATTN_CROSSQK_SM80
      releaseScratch({ "crossqk." });
#endif
      mg::release({ "sh.tzT", "sh.bg", "sh.biasg" }, mg::FREE); actTS = nullptr;
      unparkShare(t); out = t.pair;
    }
  }
  MASK_ALL_ONES = allOnes;
  // divided by every slot (not the real ones), relu, projected (parked: already, and from f16)
  if (fusedExitProj) {
    // outputLinear residual already added directly into out
  } else if (summed16) linearIntoPair<half>(summed16, out, t.p16 && out == t.pair, 0, pairs, Ct, Cq, P + "outputLinear");
  else {
    if (!fusedExit) reluScaleK<<<blocks(((pairs * Ct) & 3) == 0 ? ((pairs * Ct) >> 2) : (pairs * Ct)), 256, 0, STREAM>>>(summed, 1.f / (1e-7f + templates), pairs * Ct);
    linearIntoPair<float>(summed, out, t.p16 && out == t.pair, 0, pairs, Ct, Cq, P + "outputLinear");
  }
  if (tight) releaseScratch({ "p16." });     // (not held into the next pass's template stack, which binds there)
  if (giveBack) { mg::release({ "sh.tz", "sh.bg", "sh.biasg" }); if (zTBytes) t.zTS = &mg::shared("sh.zT", zTBytes); }
}
#else
;
#endif

#include "nucleo_templates.cuh"

// ---------------------------------------------------------------- MSA stack
template <class T>
__global__ void biasRowsK(T* x, const float* b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) x[t] = fromF<T>(toF(x[t]) + b[t % C]);
}
#else
;
#endif
// lt [s][i][c] -> [i][c][s], the left operand of the shallow form's contraction (af2 has its twin)
__global__ void opmLeftToICS(const half* lt, half* out, int S, int L, int O)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * L * O) return;
  int s = (int)(t % S); size_t r = t / S; int c = (int)(r % O); int i = (int)(r / O);
  out[t] = lt[((size_t)s * L + i) * O + c];
}
#else
;
#endif
__global__ void opmOutW8K(const half* km, uint8_t* out, float sc, size_t n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) {
    __nv_fp8_e4m3 e(__half2float(km[t]) * sc);
    out[t] = *reinterpret_cast<const uint8_t*>(&e);
  }
}
#else
;
#endif
// OPM_SHALLOW is defined in deep_msa_plan.h.
// T: the projections and the contraction's inputs (f16 on the fast path, tensor cores, f32
// accumulation); the contraction's output, the mask normaliser and the residual stay f32.
#include "gopmin.cuh"
#include "gopmin90.cuh"
#include "opmin.cuh"
#include "msaatt8.cuh"
#include "msaatt8cm.cuh"
#include "msa192.cuh"
#include "msapwal.cuh"
#include "opmfused90.cuh"
#include "msa80.cuh"
#ifndef LF_OPM0_HOIST
#define LF_OPM0_HOIST 1
#endif
template <class PT>
__global__ void opm0ReplayK(float* pair, const float* __restrict__ u, size_t total4, unsigned* ovf)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total4) return;
  const size_t at = t << 2;
  const float4 v = *reinterpret_cast<const float4*>(u + at);
  if constexpr (std::is_same_v<PT, float>) {
    const float4 p4 = *reinterpret_cast<const float4*>(pair + at);
    *reinterpret_cast<float4*>(pair + at) = make_float4(p4.x + v.x, p4.y + v.y, p4.z + v.z, p4.w + v.w);
  } else if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + at);
    const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
    const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(q0.x + v.x, q0.y + v.y);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(q1.x + v.z, q1.y + v.w);
    const uint2 r = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(pair) + at) = r;
    if (ovf && ((((r.x & 0x7f807f80u) + 0x00800080u) | ((r.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u))
      atomicExch(ovf, 1u);
  } else {
    const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + at);
    const float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&u2.x));
    const float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&u2.y));
    const half2 o0 = __floats2half2_rn(q0.x + v.x, q0.y + v.y);
    const half2 o1 = __floats2half2_rn(q1.x + v.z, q1.y + v.w);
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(pair) + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
  }
}
#else
;
#endif
namespace opm0 {
inline bool usable(const Trunk& t) {
  return LF_OPM0_HOIST && !t.drawn && !t.native && !t.mcOn && !sharded(t) && mg::WORLD == 1 && (t.C & 3) == 0 && !t.opm0NoRoom
         && !shortPair((size_t)t.n * t.n, t.C) && !M.flag("trunk.dialect.chaiMsaFeatures")
         && !M.flag("trunk.dialect.groupedOuterProduct");
}
template <class T> inline uint32_t sig(const Trunk& t) {
  return 1u | (std::is_same_v<T, half> ? 2u : 0u) | (t.p16 ? 4u : 0u) | (fl90::PV_HACC_OFF ? 8u : 0u)
         | (fl90::PV_HACC_HOLD ? 16u : 0u) | (lfmath::allowApprox() ? 32u : 0u) | (fp8TriHopper() ? 64u : 0u);
}
struct Plan { bool replay = false, keep = false; uint32_t sig = 0; };
template <class T> inline Plan plan(const Trunk& t, int k, bool updateFirst) {
  Plan p;
  if (k != 0 || updateFirst || !usable(t)) return p;
  p.sig = sig<T>(t);
  if (t.opm0Have && t.opm0Sig == p.sig && t.opm0Rel == SCRATCH_RELEASES) { p.replay = true; return p; }
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  p.keep = capturing == cudaStreamCaptureStatusNone && t.opm0Later;
  return p;
}
inline void begin(Trunk& t) { t.opm0Have = false; t.opm0Mode = -1; }
inline void drop(Trunk& t) {
  cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
  if (capturing == cudaStreamCaptureStatusNone) {
    releaseScratch({ "keep894." });
    SCRATCH_ASKED.erase("keep894.u");
    SCRATCH_ASKED.erase("keep894.ln");
  }
  t.opm0U = nullptr; t.opm0Ln = nullptr;
  t.opm0Have = false; t.opm0LnHave = false; t.opm0NoRoom = true;
}
inline float* plane(Trunk& t) {
  const size_t bytes = (size_t)t.n * t.n * t.C * sizeof(float);
  if (roomFor(16 * bytes, {"keep894.u"})) t.opm0U = scratchNamed<float>("keep894.u", (size_t)t.n * t.n * t.C, false);
  else t.opm0U = nullptr;
  if (!t.opm0U) drop(t);
  return t.opm0U;
}
inline void kept(Trunk& t, bool flag) {
  t.opm0Mode = 0; t.opm0Flag = flag;
  if (flag && !t.opm0Ovf) t.opm0Ovf = fl90::pvOvfDev();
}
template <class T> inline void done(Trunk& t, uint32_t sg, const T* lnAtt) {
  if (t.opm0Mode < 0) { if (t.opm0U) drop(t); return; }
  t.opm0LnHave = false;
  if (lnAtt) {
    const size_t count = (size_t)t.S * t.n * t.Cm;
    T* ln = scratchNamed<T>("keep894.ln", count, false);
    if (!ln) { drop(t); return; }
    CK(cudaMemcpyAsync(ln, lnAtt, count * sizeof(T), cudaMemcpyDeviceToDevice, STREAM));
    t.opm0Ln = ln; t.opm0LnHave = true;
  }
  t.opm0Sig = sg; t.opm0Rel = SCRATCH_RELEASES; t.opm0Have = true;
}
inline void replay(Trunk& t) {
  const size_t total4 = (size_t)t.n * t.n * (size_t)(t.C >> 2);
  if (t.opm0Flag) fl90::PV_HACC_USED = true;
  WITH_PT(t.p16, opm0ReplayK<PT><<<blocks(total4), 256, 0, STREAM>>>(pairBase(t), t.opm0U, total4, t.opm0Flag ? t.opm0Ovf : nullptr));
}
inline void reset(Trunk& t) { t.opm0Have = false; t.opm0NoRoom = false; }
inline void pass(Trunk& t, int pass, int lastPass) { if (pass == 0) reset(t); t.opm0Later = pass < lastPass; }
}  // namespace opm0
#include "opmfused12.h"
#if LF_OPM_FUSED_SM12 && defined(LF_AF3_MAIN_TU)
#include "opmfused12host.cuh"
#endif

// Hopper fused outerProductMean with left/right projection biases (RoseTTAFold3):
// 0 = off, 1 = FP16 fused OPM (default), 2 = FP16 + FP8 fused OPM (opt-in).
#ifndef LF_OPM90_BIAS
#define LF_OPM90_BIAS 1
#endif

#ifndef LF_OPM_REUSE_MSA_LN
#define LF_OPM_REUSE_MSA_LN 1
#endif

template <class T>
void outerProductMean(Trunk& t, const std::string& pre, T* lnGiven = nullptr,
                      T* lnAttOut = nullptr, const std::string& attLnScale = "", const std::string& attLnOffset = "",
                      bool keep0 = false, bool msaLnFree = false, uint8_t* projectedLR = nullptr)
#if LF_BODY_T
{
  int n = t.n, S = t.S, Cm = t.Cm, C = t.C;
  const int qlo = sharded(t) ? t.shardLo : 0, qhi = sharded(t) ? t.shardLo + t.shardRows : n;   // (the rows written)
  int O = (int)M.meta(pre + ".outerChannels");
  size_t rows = (size_t)S * n;
  // the LayerNorm and the two projections a block of rows at a time where the whole LayerNorm would not fit beside the
  // rest at the most rows a pass reads (Mol-1: 16,383 rows x 1,456 tokens x 192 channels, 9 GB) - each row's own
  // arithmetic, the same values either way; L and R stay whole, the contraction over the rows needs them
  // (asked with the contraction's own buffers below counted too: taken whole while they still had to come, Mol-1's 8.1 GB
  // LayerNorm left its 3.8 GB opm.Pt short on a 40 GB A100)
  const size_t perPlan = (size_t)n * O * O;
  const size_t biPlan = std::max<size_t>(1, std::min<size_t>((size_t)n, (size_t)CHUNK / perPlan));
  size_t contractBytes = 2 * biPlan * perPlan * sizeof(T) + biPlan * (size_t)n * C * sizeof(float);
#if LF_OPM_FUSED_SM12 && LF_OPM_FUSED_WIDE_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    if (opm12::wideCandidate(t, O))
      contractBytes = std::max(contractBytes, wideOpmScratch(n, S).bytes());
  }
#endif
  const bool lnBlocked = !lnGiven && !projectedLR && !roomFor((size_t)t.Smax * n * Cm * sizeof(T) + 2 * (size_t)t.Smax * n * O * sizeof(T)
                                              + contractBytes, {"opm.ln", "opm.lr", "opm.Pt", "opm.Pp", "opm.X"});
  const size_t brows = lnBlocked ? std::max<size_t>(n, std::min(rows, (size_t)CHUNK / Cm / n * n)) : rows;
  // (Hopper FP8 e4m3 OPM: gopm8::inK8 fuses LN + L/R proj + mask + transpose + e4m3 quant directly into
  // [n*O][Sp] for fp8GemmTN; AF3_OPM8=0 keeps the f16 path)
  const bool hasBiasL = hasW(pre + ".leftProjectionBias");
  const bool hasBiasR = hasW(pre + ".rightProjectionBias");
  const bool hasProjBias = hasBiasL || hasBiasR;
  const bool allowBias16 = LF_OPM90_BIAS >= 1;
  const bool allowBias8 = LF_OPM90_BIAS >= 2;
  const float* bL = hasBiasL ? W(pre + ".leftProjectionBias") : nullptr;
  const float* bR = hasBiasR ? W(pre + ".rightProjectionBias") : nullptr;
  bool opm8 = false, opm8Fused = false, opm8_3Wg = false;
  int Sp8 = 0, np8 = 0;
  static const int opmP8Env = 1;
  constexpr float opmP8Sc = 0.125f;
  if constexpr (std::is_same_v<T, half>) {
    const bool opm8On = fp8TriHopper() || (LF_OPM8_SM89 && ccOf() == 89 && fp8Tensor() && lfmath::allowApprox());
    const bool opm8Base = opm8On && S > OPM_SHALLOW && gopm8::hasPlain8(Cm, O, lnGiven || projectedLR);
    opm8 = opm8Base && !hasProjBias;
    static const bool opm8FusedOn = true;
    if (opm8Base && opm8FusedOn && hopperKernels()
        && opmFused90::canRunShape(t.p16, n, S, Cm, O, C, hasProjBias && !allowBias8, sharded(t))
#if LF_OPM_FUSED90_WIDE
        && (C == 128 || (!hasProjBias && fitsSmem(opmFused90::wideSmem(C, true))))
#endif
        && (lnGiven || Cm == 64)) {
      Sp8 = (S + 127) & ~127;
      opm8_3Wg = C == 128 && LF_OPM8_3WG && S > 1024 && opmP8Env > 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD
                 && opmFused90::canRun3Wg(lfmath::allowApprox(), n);
      np8 = opm8_3Wg ? std::max(((n + 23) / 24) * 24, (n + 15) & ~15) : ((n + 15) & ~15);
      const size_t lr8Bytes = (size_t)2 * np8 * O * Sp8;
      if (roomFor(lr8Bytes, {"opm.lr8", "opm.lr", "opm.Pt", "opm.Pp", "opm.X"})) {
        opm8Fused = true;
        opm8 = true;
      } else {
        opm8_3Wg = false;
      }
    }
    if (opm8 && !opm8Fused) {
      // (pad contracted MSA length to 64: avoids cuBLASLt FP8 kernel drop on non-64-multiple k, RTXPRO6000 d21e53f; AF3_OPM8_PAD=16 off)
      static const int pad8 = [] { const int v = 64; return (v > 0 && v % 16 == 0) ? v : 64; }();
      Sp8 = (S + pad8 - 1) / pad8 * pad8;
    }
  }
  // (Hopper 16-bit 128-pair / 192-pair fused OPM: contraction + output projection + bf16 pair update in one kernel)
  bool opm16Fused = false, opm16_3Wg = false;
  int Sp16 = 0, np16 = 0;
  if constexpr (std::is_same_v<T, half>) {
    if (!opm8 && hopperKernels()
        && opmFused90::canRun(t.p16, n, S, Cm, O, C, hasProjBias && !allowBias16, sharded(t))
#if LF_OPM_FUSED90_WIDE
        && (C == 128 || (!hasProjBias && fitsSmem(opmFused90::wideSmem(C, false))))
#endif
        && (lnGiven || Cm == 64)) {
      Sp16 = (S + 63) & ~63;
      opm16_3Wg = C == 128 && opmFused90::canRun3Wg(lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD, n);
      np16 = opm16_3Wg ? (((n + 23) / 24) * 24) : ((n + 15) & ~15);
      const size_t lr16Bytes = (size_t)2 * np16 * O * Sp16 * sizeof(half);
      if (roomFor(lr16Bytes, {"opm.lr16", "opm.lr", "opm.Pt", "opm.Pp", "opm.X"}))
        opm16Fused = true;
    }
  }
  // (f16, 64 channels to 32 + 32, unbiased, the LayerNorm not given: the LayerNorm, both projections and the mask in one
  // kernel - opmin.cuh, merge review R45; gopmin90.cuh's where the attention's LayerNorm is made on the way - and no
  // normalised copy of the MSA at all)
  bool fusedIn = false;
  if constexpr (std::is_same_v<T, half>)
    fusedIn = !opm8 && !opm16Fused && !lnGiven && opmin::applies(Cm, O) && !hasProjBias;
  bool fusedInWide = false;
  if constexpr (std::is_same_v<T, half>)
    fusedInWide = !opm8 && !opm16Fused && !fusedIn && !lnGiven && msa80::canOpmInWide(Cm, O) && !hasProjBias;
  T* ln = (lnGiven || fusedIn || fusedInWide || opm8 || opm16Fused) ? lnGiven : scratch<T>("opm.ln", brows * Cm);
  uint8_t* Lt8 = nullptr; uint8_t* Rt8 = nullptr;
  half* Lt16 = nullptr; half* Rt16 = nullptr;
  constexpr float opm8Sc = 4.f;
  const float opm8ScUse = (opm8Fused && opm8_3Wg) ? (S > 4096 ? 0.25f : 0.5f) : opm8Sc;
  // Boltz-2 finishes the attention and transition before this projection. Reacquire
  // the same full-sized scratch by name. Keep msaatt./opm. nested for every other
  // allocation, in particular for the OPM-first path with a live attention input.
  const bool reuseLn = LF_OPM_REUSE_MSA_LN && msaLnFree && fusedIn && !lnAttOut && !keep0 &&
                       S > 1024 && Cm == 2 * O && opmin::on8(Cm, O) && M.flag("trunk.dialect.msaDoubleAddPair");
  T* lr = (opm8 || opm16Fused) ? nullptr : scratch<T>(reuseLn ? "msaatt.ln" : "opm.lr", 2 * rows * O);
  T* L = lr; T* R = lr ? lr + rows * O : nullptr;
  if (opm8Fused) {
    if constexpr (std::is_same_v<T, half>) {
      releaseScratch({"opm.lr", "opm.Pt", "opm.Pp", "opm.X"});
      uint8_t* lr8 = scratch<uint8_t>("opm.lr8", (size_t)2 * np8 * O * Sp8);
      Lt8 = lr8; Rt8 = lr8 + (size_t)np8 * O * Sp8;
      std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                           {pre + ".rightProjection", Cm * O, false}});
      opmFused90::tu_runIn8(t.msa, lnGiven,
                            lnGiven ? nullptr : W(pre + ".layerNormInputScale"),
                            lnGiven ? nullptr : W(pre + ".layerNormInputOffset"),
                            Wh(w), Wh(w) + (size_t)Cm * O, t.msaMask, Lt8, Rt8, S, Sp8, n, Cm, opm8ScUse,
                            lnGiven ? nullptr : lnAttOut, (lnAttOut && !lnGiven) ? W(attLnScale) : nullptr,
                            (lnAttOut && !lnGiven) ? W(attLnOffset) : nullptr, STREAM, pdlUse(), np8, bL, bR);
      e8Sat("trunk: outer product operands (opm8Sc)", lr8, (size_t)2 * np8 * O * Sp8);
    }
  } else if (opm8) {
    if constexpr (std::is_same_v<T, half>) {
      uint8_t* lr8 = projectedLR ? projectedLR : scratch<uint8_t>("opm.lr8", (size_t)2 * n * O * Sp8);
      Lt8 = lr8; Rt8 = lr8 + (size_t)n * O * Sp8;
      if (!projectedLR) {
        std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                             {pre + ".rightProjection", Cm * O, false}});
        gopm8::runPlain8(t.msa, lnGiven,
                        lnGiven ? nullptr : W(pre + ".layerNormInputScale"),
                        lnGiven ? nullptr : W(pre + ".layerNormInputOffset"),
                        Wh(w), Wh(w) + (size_t)Cm * O, t.msaMask, Lt8, Rt8, S, Sp8, n, Cm, opm8Sc,
                        lnGiven ? nullptr : lnAttOut, (lnAttOut && !lnGiven) ? W(attLnScale) : nullptr,
                        (lnAttOut && !lnGiven) ? W(attLnOffset) : nullptr);
      }
      e8Sat("trunk: outer product operands (opm8Sc)", lr8, (size_t)2 * n * O * Sp8);
    }
  } else if (opm16Fused) {
    if constexpr (std::is_same_v<T, half>) {
      releaseScratch({"opm.lr", "opm.Pt", "opm.Pp", "opm.X"});
      half* lr16 = scratch<half>("opm.lr16", (size_t)2 * np16 * O * Sp16);
      Lt16 = lr16; Rt16 = lr16 + (size_t)np16 * O * Sp16;
      std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                           {pre + ".rightProjection", Cm * O, false}});
      float scL = 1.f, scR = 1.f;
      if (opm16_3Wg) {
        const int shift = (S > 32) ? (int)std::ceil(std::log2((double)S / 32)) : 0;
        const int shL = shift / 2, shR = shift - shL;
        scL = std::ldexp(1.f, -shL); scR = std::ldexp(1.f, -shR);
      }
      opmFused90::tu_runIn(t.msa, lnGiven,
                           lnGiven ? nullptr : W(pre + ".layerNormInputScale"),
                           lnGiven ? nullptr : W(pre + ".layerNormInputOffset"),
                           Wh(w), Wh(w) + (size_t)Cm * O, t.msaMask, Lt16, Rt16, S, Sp16, n, Cm,
                           lnGiven ? nullptr : lnAttOut, (lnAttOut && !lnGiven) ? W(attLnScale) : nullptr,
                           (lnAttOut && !lnGiven) ? W(attLnOffset) : nullptr, STREAM, pdlUse(),
                           np16, scL, scR, bL, bR);
    }
  } else if (fusedIn) {
    if constexpr (std::is_same_v<T, half>) {
      std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                           {pre + ".rightProjection", Cm * O, false}});
      const half* wp = Wh(w);
      if (opmin::on8(Cm, O))
        opmin::run8(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"), lnAttOut, lnAttOut ? W(attLnScale) : nullptr,
                    lnAttOut ? W(attLnOffset) : nullptr, wp, wp + (size_t)Cm * O, t.msaMask, L, R, rows, t.m16);
      else if (lnAttOut)
        gopm8::runPlainDual(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"),
                            lnAttOut, W(attLnScale), W(attLnOffset), wp, wp + (size_t)Cm * O, t.msaMask, L, R, rows);
      else
        opmin::run(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"), wp, wp + (size_t)Cm * O,
                   t.msaMask, L, R, rows, t.m16);
    }
  } else if (fusedInWide) {
    if constexpr (std::is_same_v<T, half>) {
      std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                           {pre + ".rightProjection", Cm * O, false}});
      const half* wp = Wh(w);
      msa80::runOpmInWide(Cm, t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"),
                          lnAttOut, lnAttOut ? W(attLnScale) : nullptr, lnAttOut ? W(attLnOffset) : nullptr,
                          wp, wp + (size_t)Cm * O, t.msaMask, L, R, rows, t.m16);
    }
  } else {
    std::string w = concatColumns(pre + ".lr~stack", 1, {{pre + ".leftProjection", Cm * O, false},
                                                         {pre + ".rightProjection", Cm * O, false}});
    const void* Wp; if constexpr (std::is_same_v<T, float>) Wp = W(w); else Wp = Wh(w);
    const float one = 1.f, zero = 0.f;
    for (size_t r0 = 0; r0 < rows; r0 += brows) {
      const size_t cr = std::min(brows, rows - r0);
      const T* lnc = lnGiven ? lnGiven + r0 * Cm : ln;
      if (!lnGiven) {
        if (lnAttOut) {
          bool doneDual = false;
#if LF_MSA_BF16
          if constexpr (std::is_same_v<T, half>) {
            if (t.m16) {
              layerNormDual2<__nv_bfloat16, half>(reinterpret_cast<const __nv_bfloat16*>(msaRowPtr(t.msa, r0 * Cm, true)), ln, lnAttOut + r0 * Cm, cr, Cm,
                                                  pre + ".layerNormInputScale", pre + ".layerNormInputOffset", attLnScale, attLnOffset);
              doneDual = true;
            }
          }
#endif
          if (!doneDual)
            layerNormDual2<float, T>(t.msa + r0 * Cm, ln, lnAttOut + r0 * Cm, cr, Cm,
                                     pre + ".layerNormInputScale", pre + ".layerNormInputOffset", attLnScale, attLnOffset);
        } else {
#if LF_MSA_BF16
          if (t.m16)
            layerNorm2<__nv_bfloat16, T>(reinterpret_cast<const __nv_bfloat16*>(msaRowPtr(t.msa, r0 * Cm, true)), ln, cr, Cm,
                                         pre + ".layerNormInputScale", pre + ".layerNormInputOffset");
          else
#endif
          layerNorm2<float, T>(t.msa + r0 * Cm, ln, cr, Cm, pre + ".layerNormInputScale", pre + ".layerNormInputOffset");
        }
      }
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, O, (int)cr, Cm, &one, Wp, cudaType<T>(), O,
         (long long)Cm * O, lnc, cudaType<T>(), Cm, 0, &zero, lr + r0 * O, cudaType<T>(), O, (long long)rows * O, 2,
         CUBLAS_COMPUTE_32F, std::is_same_v<T, float> && !F32_TF32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
  }
  if (!opm8 && !opm16Fused && hasProjBias) {      // rosettafold3's biased projections, before the mask
    if (hasBiasL) biasRowsK<T><<<blocks(rows * O), 256, 0, STREAM>>>(L, bL, rows, O);
    if (hasBiasR) biasRowsK<T><<<blocks(rows * O), 256, 0, STREAM>>>(R, bR, rows, O);
  }
  if (!opm8 && !opm16Fused && !fusedIn && !fusedInWide) scaleRows<T>(L, t.msaMask, rows, O, R);
  // norm[i][j] = sum_s mask[s][i] mask[s][j]
  // msaMask is binary (0/1) and unchanged across MSA blocks within a pass:
  // TF32 Tensor Cores accumulate in f32 (exact for integer sums <= 2^24) and per-pass CSE reuses norm across the pass's MSA blocks.
  float* norm = scratch<float>("opm.norm", (size_t)n * n);
  const float one = 1.f, zero = 0.f;
  const bool reuseNorm = !sharded(t) && !shortPair((size_t)n * n, C) && !sharedFamily("opm.norm", (size_t)n * n * sizeof(float));
  if (!reuseNorm || t.opmNormPass != t.pass) {
    if (ccMajor() >= 8) {
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n, n, S, &one, t.msaMask, CUDA_R_32F, n,
                      t.msaMask, CUDA_R_32F, n, &zero, norm, CUDA_R_32F, n,
                      CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
      CB(cublasSgemm(H, CUBLAS_OP_N, CUBLAS_OP_T, n, n, S, &one, t.msaMask, n, t.msaMask, n, &zero, norm, n));
    }
    if (reuseNorm) t.opmNormPass = t.pass;
  }
  bool after = M.flag("trunk.dialect.opmBiasAfterNorm");
  auto getOpmW8 = [&](const half* weight, const uint8_t*& w8Ptr, float& w8Sc) -> bool {
    static std::map<const half*, std::pair<uint8_t*, float>> opmW8Cache;
    static const bool hook = (FORGET_HOOKS.push_back([] { opmW8Cache.clear(); }), true);
    (void)hook;
    auto itW = opmW8Cache.find(weight);
    if (itW != opmW8Cache.end()) {
      w8Ptr = itW->second.first; w8Sc = itW->second.second; return w8Ptr != nullptr;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    if (cap != cudaStreamCaptureStatusNone) return false;
    const half* km = ptc::kMajor(weight, O * O, C);
    const size_t nw = (size_t)C * O * O;
    const float mx = tri90::absMaxH(km, nw);
    const float sc = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
    uint8_t* w8 = tri90_wpool8(nw);
    opmOutW8K<<<blocks(nw), 256, 0, STREAM>>>(km, w8, sc, nw);
    opmW8Cache[weight] = { w8, sc };
    w8Ptr = w8; w8Sc = sc; return true;
  };
  if constexpr (std::is_same_v<T, half>) {
    if (opm8Fused) {
      const int shift = (S > 32) ? (int)std::ceil(std::log2((double)S / 32)) : 0;
      const half* weight = Wh(pre + ".outputW");
      const uint8_t* w8Ptr = nullptr; float w8Sc = 1.f;
      if (opmP8Env > 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && getOpmW8(weight, w8Ptr, w8Sc)) {
        const float downP8 = (std::ldexp(1.f, -shift) * opmP8Sc) / (opm8ScUse * opm8ScUse);
        const float upP8 = std::ldexp(1.f, shift) / (opmP8Sc * w8Sc);
        fl90::PV_HACC_USED = true;
        float* keep = keep0 ? opm0::plane(t) : nullptr;
#if LF_OPM_FUSED90_WIDE
        if (C != 128)
          opmFused90::tu_runFused8P8Wide(Lt8, Rt8, w8Ptr, W(pre + ".outputB"), norm, pairBase(t), n, Sp8, C,
                                        downP8, upP8, after, STREAM, pdlUse(), fl90::pvOvfDev(), keep);
        else
#endif
        opmFused90::tu_runFused8P8(Lt8, Rt8, w8Ptr, W(pre + ".outputB"), norm, pairBase(t), n, Sp8,
                                   downP8, upP8, after, STREAM, pdlUse(), fl90::pvOvfDev(), keep, opm8_3Wg);
        if (keep) opm0::kept(t, true);
      } else {
        const float down = std::ldexp(1.f, -shift) / (opm8ScUse * opm8ScUse), up = std::ldexp(1.f, shift);
        float* keep = keep0 ? opm0::plane(t) : nullptr;
#if LF_OPM_FUSED90_WIDE
        if (C != 128)
          opmFused90::tu_runFused8Wide(Lt8, Rt8, ptc::kMajor(weight, O * O, C),
                                      W(pre + ".outputB"), norm, pairBase(t), n, Sp8, C, down, up, after,
                                      STREAM, pdlUse(), keep);
        else
#endif
        opmFused90::tu_runFused8(Lt8, Rt8, ptc::kMajor(weight, O * O, C),
                                 W(pre + ".outputB"), norm, pairBase(t), n, Sp8, down, up, after,
                                 STREAM, pdlUse(), keep);
        if (keep) opm0::kept(t, false);
      }
      return;
    }
    if (opm16Fused) {
      const int shift = (S > 32) ? (int)std::ceil(std::log2((double)S / 32)) : 0;
      const float down = std::ldexp(1.f, -shift), up = std::ldexp(1.f, shift);
      unsigned* ovf = nullptr;
      if (opm16_3Wg) { ovf = fl90::pvOvfDev(); fl90::PV_HACC_USED = true; }
      float* keep = keep0 ? opm0::plane(t) : nullptr;
#if LF_OPM_FUSED90_WIDE
      if (C != 128)
        opmFused90::tu_runFusedWide(Lt16, Rt16, ptc::kMajor(Wh(pre + ".outputW"), O * O, C),
                                    W(pre + ".outputB"), norm, pairBase(t), n, Sp16, C, down, up, after,
                                    STREAM, pdlUse(), keep);
      else
#endif
      opmFused90::tu_runFused(Lt16, Rt16, ptc::kMajor(Wh(pre + ".outputW"), O * O, C),
                              W(pre + ".outputB"), norm, pairBase(t), n, Sp16, down, up, after,
                              STREAM, pdlUse(), opm16_3Wg, ovf, keep);
      if (keep) opm0::kept(t, opm16_3Wg);
      return;
    }
  }
  // a shallow alignment (a single sequence, a few rows): the output projection folded into the right operand
  // first, then one contraction with K = O x S - af2's outerProductMean has the measurement (whole AF2
  // fold at 500 residues 18% faster on one row, the forms crossing between 128 and 256 rows)
  if constexpr (std::is_same_v<T, half>) {
    if (S <= OPM_SHALLOW) {
      const half* Wo = Wh(pre + ".outputW");            // [O*O][C]: a c's rows contiguous
      half* Tc = scratch<half>("opm.T", (size_t)O * rows * C);
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)rows, O, &one, Wo, CUDA_R_16F, C, (long long)O * C,
                                    R, CUDA_R_16F, O, 0, &zero, Tc, CUDA_R_16F, C, (long long)rows * C, O,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const half* Lt = L;
      if (S > 1) {
        half* LtBuf = scratch<half>("opm.Lt", rows * O);
        opmLeftToICS<<<blocks(rows * O), 256, 0, STREAM>>>(L, LtBuf, S, n, O);
        Lt = LtBuf;
      }
      int K = O * S;
      int Bi = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * C)));
      float* X = scratch<float>("opm.X", (size_t)Bi * n * C);
      float* keep = keep0 ? opm0::plane(t) : nullptr;
      for (int i0 = qlo; i0 < qhi; i0 += Bi) {                 // (a sharded pair: its held rows)
        int bi = std::min(Bi, qhi - i0);
        CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, n * C, bi, K, &one, Tc, CUDA_R_16F, n * C, Lt + (size_t)i0 * K,
                        CUDA_R_16F, K, &zero, X, CUDA_R_32F, n * C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        WITH_PT(t.p16, opmAddK<PT><<<blocks((C & 3) == 0 ? ((size_t)bi * n * (C >> 2)) : ((size_t)bi * n * C)), 256, 0, STREAM>>>(pairBase(t), X, W(pre + ".outputB"), norm, i0, bi, n, C, after, 1.f, 0.f, keep));
      }
      if (keep) opm0::kept(t, false);
      return;
    }
  }
  // in blocks of query rows i: P[(i,c),(j,e)] = sum_s L[s,i,c] R[s,j,e]
#if LF_OPM_FUSED_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    if (opm12::run(t, pre, L, R, norm, after, keep0, O)) return;
  }
#endif
  size_t per = (size_t)n * O * O;
  bool fusedOut90 = false;
  bool fusedOut80 = false;
  bool opmP8 = false;
  const uint8_t* opmW8Ptr = nullptr;
  float opmW8Sc = 1.f;
  if constexpr (std::is_same_v<T, half>) {
    fusedOut90 = !sharded(t) && opmOut90::canRun(t.p16, n, O, C);
    fusedOut80 = !fusedOut90 && !sharded(t) && msa80::canOpmOut(n, O, C);
    if (fusedOut90 && opm8 && opmP8Env > 0 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)
      opmP8 = getOpmW8(Wh(pre + ".outputW"), opmW8Ptr, opmW8Sc);
  }
  const int rowsN = qhi - qlo;
  // 🔴 THE SUM OVER ROWS IS HELD IN T BEFORE THE NORMALISER DIVIDES IT, and in f16 past ~4,700 rows of protenix2's
  // 128-channel MSA it passed 65504: one token's sums went inf, its pair row NaN, and every row's attention to it NaN in
  // the next block (8S83, 5,000 rows). openbind0's last MSA block gets there at 1024 rows. So the contraction is
  // scaled down by the power of two that holds it at 32 rows' magnitude, and its f32 projection back up.
  const int shift = (std::is_same_v<T, half> && S > 32) ? (int)std::ceil(std::log2((double)S / 32)) : 0;
  const float down = std::ldexp(1.f, -shift), up = std::ldexp(1.f, shift);
  opmhad64_i8::Plan opmI8{};
#if LF_OPM_HAD64_I8 && LF_OPM_HAD64_FUSED_OUT
  const bool tryI32 = fusedOut80 && !opm8 && !opmP8 && (C == 128 || C == 256);
  if constexpr (std::is_same_v<T, half>) {
    if (tryI32) {
      opmI8 = opmhad64_i8::prepare(L, R, n, O, S, qlo, qhi, sharded(t));
      if (opmI8.active) {
        // Consume the whole range in 32-row tiles. No opm.Pt or outer chunk boundaries.
        const half* Wt = msa80::packOpmWOut(Wh(pre + ".outputW"), C);
        const float* bias = W(pre + ".outputB");
        float* keep = keep0 ? opm0::plane(t) : nullptr;
        opmhad64_i8::runTiles(opmI8, qlo, rowsN, [&](int j0, int sub, int skip) {
          const int r = qlo + j0;
          msa80::runOpmOutI32(t.p16, C, opmI8.Pi32 + (size_t)skip * O * opmI8.Mp,
                              opmI8.SL + (size_t)r * O, opmI8.SR, Wt, bias, norm,
                              pairBase(t), keep, r, sub, n, opmI8.Mp, down, up, after, opmI8.ovf);
        });
        if (keep) opm0::kept(t, true);
        return;
      }
    }
  }
#else
  constexpr bool tryI32 = false;
#endif
  int Bi = 1;
  if (opmP8) {
    auto balBi = [&](int cap) -> int {
      if (cap >= rowsN) return rowsN;
      const int nCh = (rowsN + cap - 1) / cap;
      const int even = (rowsN + nCh - 1) / nCh;
      const int a4 = (even + 3) & ~3;
      if (a4 <= cap && (rowsN + a4 - 1) / a4 == nCh) return a4;
      const int c4 = cap & ~3;
      return (c4 >= 4 && (rowsN + c4 - 1) / c4 == nCh) ? c4 : cap;
    };
    const int capHi = (int)std::max<size_t>(1, std::min<size_t>((size_t)rowsN, ((size_t)CHUNK * 2 * sizeof(half)) / per));
    const int capLo = (int)std::max<size_t>(1, std::min<size_t>((size_t)rowsN, ((size_t)CHUNK * sizeof(half)) / per));
    Bi = balBi(capHi);
    if (Bi > capLo && !roomFor((size_t)Bi * per, {"opm.Pt"})) Bi = balBi(capLo);
  } else {
    size_t chunkLim = (fusedOut90 || fusedOut80) ? (size_t)CHUNK * 2 : (size_t)CHUNK;
    Bi = (int)std::max<size_t>(1, std::min<size_t>((size_t)rowsN, chunkLim / per));
    if ((fusedOut90 || fusedOut80) && Bi > (int)std::max<size_t>(1, (size_t)CHUNK / per) && !roomFor((size_t)Bi * per * sizeof(T), {"opm.Pt"}))
      Bi = (int)std::max<size_t>(1, std::min<size_t>((size_t)rowsN, (size_t)CHUNK / per));
    if (fusedOut90 && opm8 && Bi < rowsN) {
      const int Bi4 = Bi & ~3;
      if (Bi4 >= 4 && (rowsN + Bi4 - 1) / Bi4 == (rowsN + Bi - 1) / Bi) Bi = Bi4;
    }
  }
  uint8_t* P8 = opmP8 ? scratch<uint8_t>("opm.Pt", (size_t)Bi * per) : nullptr;
  T* P = opmP8 ? nullptr : scratch<T>("opm.Pt", (size_t)Bi * per);     // in T: the permute rounded it to T anyway
  T* Pp = (fusedOut90 || fusedOut80) ? nullptr : scratch<T>("opm.Pp", (size_t)Bi * per);
  float* X = (fusedOut90 || fusedOut80) ? nullptr : scratch<float>("opm.X", (size_t)Bi * n * C);
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  float* opmAmaxD = nullptr;
  unsigned* opmOvf = nullptr;
  if (opmP8) {
    static LF_TLS float* dAmax = nullptr;
    static LF_TLS bool hooked = false;
    if (!hooked) { FORGET_HOOKS.push_back([] { if (dAmax) { CK(lfFree(dAmax)); dAmax = nullptr; } }); hooked = true; }
    if (!dAmax) { CK(keptMalloc(&dAmax, sizeof(float))); CK(cudaMemsetAsync(dAmax, 0, sizeof(float), STREAM)); }
    opmAmaxD = dAmax;
    opmOvf = fl90::pvOvfDev();
    fl90::PV_HACC_USED = true;
  }
  float* keepFallback = (keep0 && !opmP8 && !fusedOut90 && !fusedOut80) ? opm0::plane(t) : nullptr;
  float* keep80 = (keep0 && fusedOut80) ? opm0::plane(t) : nullptr;
  if constexpr (std::is_same_v<T, half>) {
    if (!opmP8 && !opm8 && !tryI32) {
      opmI8 = opmhad64_i8::prepare(L, R, n, O, S, qlo, qhi, sharded(t));
    }
  }
  bool opmI4RPacked = false;
#if LF_OPM_RHAD64_I4
  unsigned char* opmI4Buf = nullptr;
  unsigned* opmI4Ovf = nullptr;
  if constexpr (std::is_same_v<T, half>) {
    if (!opmP8 && !opm8 && !opmI8.active && qlo < qhi) {
      const int maxBi = std::min(Bi, qhi - qlo);
      if (opm_rhad64_i4::eligible(ccOf(), n * O, maxBi * O, S) && lfmath::allowApprox() && int8Asked() &&
          !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && opm_rhad64_i4::ready()) {
        if (!capturingNow()) (void)fl90::pvOvfDev();
        unsigned* ovf = fl90::pvOvfSlot();
        if (ovf) {
          const size_t i4Bytes = opm_rhad64_i4::scratchBytes(n * O, maxBi * O, S);
          if (unsigned char* buf = opm_rhad64_i4::workspace(i4Bytes)) {
            opmI4Buf = buf;
            opmI4Ovf = ovf;
          }
        }
      }
    }
  }
#endif
  for (int i0 = qlo, bi = 0; i0 < qhi; i0 += bi) {
    bi = std::min(Bi, qhi - i0);
#if LF_OPM_HAD64_I8
    // Each started group of 32 costs a full INT8 GEMM. Move this chunk's
    // remainder into the final chunk when it fits, keeping the output launch
    // count and the allocated capacity. At n=1334, cap 98, 54 GEMMs become 42.
    if (opmI8.active && fusedOut80 && qhi - i0 > Bi) {
      const int whole = Bi - Bi % opmhad64_i8::OPM_BISUB;
      const int tail = (qhi - i0) % Bi;
      if (tail && tail <= whole) bi = whole;
    }
#endif
    // row-major P (bi*O x n*O) = L_blk^T R where L_blk is [S][bi*O] with row stride n*O.
    // col-major: P^T (n*O x bi*O) = R^T(op N on R as (n*O x S), ld n*O) * L_blk (op T)
    if (opmP8) {
      fp8GemmTN(n * O, bi * O, Sp8, (down * opmP8Sc) / (opm8Sc * opm8Sc), Rt8, Sp8, 0, Lt8 + (size_t)i0 * O * Sp8, Sp8, 0, P8, n * O, 0, 1, CUDA_R_8F_E4M3, 0.f, true, opmAmaxD);
      e8Sat("trunk: opm P8", P8, (size_t)bi * per);
    } else if (opm8) {
      fp8GemmTN(n * O, bi * O, Sp8, down / (opm8Sc * opm8Sc), Rt8, Sp8, 0, Lt8 + (size_t)i0 * O * Sp8, Sp8, 0, P, n * O, 0, 1, CUDA_R_16F, 0.f, true);
    } else if (opmI8.active) {
      if constexpr (std::is_same_v<T, half>) {
        opmhad64_i8::runChunk(opmI8, i0, bi, down, P);
      }
    } else {
      bool done = false;
#if LF_OPM_RHAD64_I4
      if constexpr (std::is_same_v<T, half>) {
        // Keep the per-chunk cutoff. With n=1201 and O=32, a cap of 109
        // leaves 2 rows (FP16), while a cap of 54 leaves 13 (INT4).
        if (!done && opmI4Buf && opm_rhad64_i4::eligible(ccOf(), n * O, bi * O, S)) {
          fl90::PV_HACC_USED = true;
          opm_rhad64_i4::run(STREAM, n * O, bi * O, S, down, R, n * O, L + (size_t)i0 * O, n * O,
                             P, n * O, opmI4Buf, !opmI4RPacked, opmI4Ovf);
          opmI4RPacked = true;
          done = true;
        }
      }
#endif
      if constexpr (std::is_same_v<T, half>) { if (!done) { done = bi * O >= 1000 && gemm16Lt(true, n * O, bi * O, S, down, R, n * O, L + (size_t)i0 * O, n * O, P, n * O, 24); } }
      if (!done) { CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n * O, bi * O, S, &down, R, cudaType<T>(), n * O,
                                    L + (size_t)i0 * O, cudaType<T>(), n * O, &zero, P, cudaType<T>(), n * O, CUBLAS_COMPUTE_32F, algo)); }
    }
    if constexpr (std::is_same_v<T, half>) {
      if (opmP8) {
        const float* bias = W(pre + ".outputB");
        const float up8 = up / (opmP8Sc * opmW8Sc);
        if (C == 512)      opmOut90::run8<512>(P8, opmW8Ptr, bias, norm, pairBase(t), i0, bi, n, up8, after, opmAmaxD, opmOvf);
        else if (C == 448) opmOut90::run8<448>(P8, opmW8Ptr, bias, norm, pairBase(t), i0, bi, n, up8, after, opmAmaxD, opmOvf);
        else if (C == 384) opmOut90::run8<384>(P8, opmW8Ptr, bias, norm, pairBase(t), i0, bi, n, up8, after, opmAmaxD, opmOvf);
        else if (C == 320) opmOut90::run8<320>(P8, opmW8Ptr, bias, norm, pairBase(t), i0, bi, n, up8, after, opmAmaxD, opmOvf);
        else if (C == 256) opmOut90::run8<256>(P8, opmW8Ptr, bias, norm, pairBase(t), i0, bi, n, up8, after, opmAmaxD, opmOvf);
        else               opmOut90::run8<128>(P8, opmW8Ptr, bias, norm, pairBase(t), i0, bi, n, up8, after, opmAmaxD, opmOvf);
        continue;
      }
      if (fusedOut90) {
        const half* weight = Wh(pre + ".outputW");
        const float* bias = W(pre + ".outputB");
        if (C == 512)      opmOut90::run<512>(P, weight, bias, norm, pairBase(t), i0, bi, n, up, after);
        else if (C == 448) opmOut90::run<448>(P, weight, bias, norm, pairBase(t), i0, bi, n, up, after);
        else if (C == 384) opmOut90::run<384>(P, weight, bias, norm, pairBase(t), i0, bi, n, up, after);
        else if (C == 320) opmOut90::run<320>(P, weight, bias, norm, pairBase(t), i0, bi, n, up, after);
        else if (C == 256) opmOut90::run<256>(P, weight, bias, norm, pairBase(t), i0, bi, n, up, after);
        else               opmOut90::run<128>(P, weight, bias, norm, pairBase(t), i0, bi, n, up, after);
        continue;
      }
      if (fusedOut80) {
        msa80::runOpmOut(t.p16, C, P, Wh(pre + ".outputW"), W(pre + ".outputB"), norm,
                         pairBase(t), keep80, i0, bi, n, up, after);
        continue;
      }
    }
    // (16 bytes a thread where the type and width allow: af2's opmPermuteHK)
    if constexpr (std::is_same_v<T, half>) {
      if (O % 8 == 0) opmPermuteHK<<<blocks((size_t)bi * per / 8), 256, 0, STREAM>>>(P, Pp, bi, n, O);
      else opmPermuteK<T><<<blocks((size_t)bi * per), 256, 0, STREAM>>>(P, Pp, bi, n, O);
    } else {
      opmPermuteK<T><<<blocks((O & 3) == 0 ? (size_t)bi * per / 4 : (size_t)bi * per), 256, 0, STREAM>>>(P, Pp, bi, n, O);
    }
    linear<T, float>(Pp, X, (size_t)bi * n, O * O, C, pre + ".outputW");
    if (shift) scaleK<<<blocks((((size_t)bi * n * C) & 3) == 0 ? ((size_t)bi * n * C) >> 2 : (size_t)bi * n * C), 256, 0, STREAM>>>(X, up, (size_t)bi * n * C);
    WITH_PT(t.p16, opmAddK<PT><<<blocks((C & 3) == 0 ? ((size_t)bi * n * (C >> 2)) : ((size_t)bi * n * C)), 256, 0, STREAM>>>(pairBase(t), X, W(pre + ".outputB"), norm, i0, bi, n,
                                                           C, after, 1.f, 0.f, keepFallback));
  }
  // Replay adds the saved update to a different pair. Check BF16 overflow if
  // any chunk used INT4, even when the last short chunk used the FP16 fallback.
  if (keepFallback || keep80) opm0::kept(t, opmI8.active || opmI4RPacked);
}
#else
;
#endif
// chai-1's GROUPED outer product (af3-any-model modules.py): x = LN(m); L, R = x Wl, x Wr reshaped
// [S][n][G][K], times the MSA mask; P[i,j,g,k,l] = sum_s L[s,i,g,k] R[s,j,g,l] - NOT divided by any count;
// P = LN(P; eps 0.1, scale, offset) over its G*K*K; pair += P Wout + b. f32 throughout: the sum grows with
// the alignment's depth before the norm.
// A half warp reads one row of eight groups, two float4s per group.
__global__ void groupMajor8K(const float4* L, const float4* R, const float* mask, float4* Lg, float4* Rg, size_t chunkRows, size_t rows)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t row = t / 16;
  if (row >= chunkRows) return;
  size_t dst = ((t / 2 % 8) * rows + row) * 2 + t % 2;
  float4 l = L[t], r = R[t];
  float m = mask[row];
  Lg[dst] = make_float4(l.x * m, l.y * m, l.z * m, l.w * m);
  Rg[dst] = make_float4(r.x * m, r.y * m, r.z * m, r.w * m);
}
#else
;
#endif
// [S][n][G*K] * msaMask[S][n] -> [G][S][n][K] for both L and R in one pass
__global__ void groupMajorDualK(const float* __restrict__ L, const float* __restrict__ R, const float* __restrict__ mask,
                                float* __restrict__ Lg, float* __restrict__ Rg, int S, int n, int G, int K)
#if LF_OWN(0)
{
  if ((K & 3) == 0) {
    int K4 = K >> 2;
    size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t4 >= (size_t)S * n * G * K4) return;
    int k4 = (int)(t4 % K4); size_t r = t4 / K4;
    int i = (int)(r % n); r /= n;
    int s = (int)(r % S); int g = (int)(r / S);
    size_t sn = (size_t)s * n + i;
    float m = mask[sn];
    size_t srcIdx4 = (sn * G + g) * K4 + k4;
    float4 lv = reinterpret_cast<const float4*>(L)[srcIdx4];
    float4 rv = reinterpret_cast<const float4*>(R)[srcIdx4];
    lv.x *= m; lv.y *= m; lv.z *= m; lv.w *= m;
    rv.x *= m; rv.y *= m; rv.z *= m; rv.w *= m;
    reinterpret_cast<float4*>(Lg)[t4] = lv;
    reinterpret_cast<float4*>(Rg)[t4] = rv;
    return;
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * G * K) return;
  int k = (int)(t % K); size_t r = t / K; int i = (int)(r % n); r /= n; int s = (int)(r % S); int g = (int)(r / S);
  size_t sn = (size_t)s * n + i;
  float m = mask[sn];
  size_t srcIdx = (sn * G + g) * K + k;
  Lg[t] = L[srcIdx] * m;
  Rg[t] = R[srcIdx] * m;
}
#else
;
#endif
// Pg [G][(i,k)][(j,l)] (bi query rows) -> out [(i,j)][(g,k,l)]
__global__ void groupedPermuteK(const float* P, float* out, int bi, int n, int G, int K)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((K & 3) == 0) {
    int K4 = K >> 2;
    size_t per4 = (size_t)G * K * K4;
    if (t >= (size_t)bi * n * per4) return;
    int l4 = (int)(t % K4); size_t r = t / K4; int k = (int)(r % K); r /= K; int g = (int)(r % G); r /= G;
    int j = (int)(r % n); int i = (int)(r / n);
    reinterpret_cast<float4*>(out)[t] = reinterpret_cast<const float4*>(P)[(size_t)g * ((size_t)bi * K * n * K4) + (((size_t)i * K + k) * n + j) * K4 + l4];
    return;
  }
  size_t per = (size_t)G * K * K;
  if (t >= (size_t)bi * n * per) return;
  int l = (int)(t % K); size_t r = t / K; int k = (int)(r % K); r /= K; int g = (int)(r % G); r /= G;
  int j = (int)(r % n); int i = (int)(r / n);
  out[t] = P[(size_t)g * ((size_t)bi * K * n * K) + (((size_t)i * K + k) * n + j) * K + l];
}
#else
;
#endif
// Fused permute + LayerNorm for G in {8, 16}, K=8 (per = G*64): one warp per (i, j) pair row, M = G/2 float4s per lane
template <int G, class OutT = float>
__global__ void __launch_bounds__(256, G == 8 ? 6 : 4)
groupedPermuteNormK(const float* __restrict__ P, OutT* __restrict__ out, int bi, int n,
                    const float* __restrict__ scale, const float* __restrict__ offset, float eps)
#if LF_OWN(0)
{
  constexpr int M = G >> 1, PER = G * 64, PER4 = PER >> 2;
  constexpr float INV_N = 1.f / (float)PER;
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= (size_t)bi * n) return;
  int lane = threadIdx.x & 31;
  int i = (int)(row / (unsigned)n), j = (int)(row - (size_t)i * n);
  size_t gStride = (size_t)bi * 64 * n;
  size_t ijBase = ((size_t)i * 8 * n + j) * 8;
  float4 v[M];
  float s = 0.f;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    int c4 = lane + m * 32;
    int g = c4 >> 4, k = (c4 >> 1) & 7, l = (c4 & 1) << 2;
    float4 x = *reinterpret_cast<const float4*>(P + (size_t)g * gStride + ijBase + (size_t)k * n * 8 + l);
    v[m] = x;
    s += (x.x + x.y) + (x.z + x.w);
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s * INV_N, var = 0.f;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float dx = v[m].x - mean, dy = v[m].y - mean, dz = v[m].z - mean, dw = v[m].w - mean;
    var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
  }
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  float inv = rsqrtf(var * INV_N + eps);
  const float4* sc4 = reinterpret_cast<const float4*>(scale);
  const float4* of4 = reinterpret_cast<const float4*>(offset);
  if constexpr (std::is_same_v<OutT, half>) {
    struct H4 { half2 a, b; };
    H4* out4 = reinterpret_cast<H4*>(out) + row * PER4;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      int c4 = lane + m * 32;
      float4 sc = sc4[c4], of = of4[c4];
      out4[c4] = H4{
        __floats2half2_rn((v[m].x - mean) * inv * sc.x + of.x, (v[m].y - mean) * inv * sc.y + of.y),
        __floats2half2_rn((v[m].z - mean) * inv * sc.z + of.z, (v[m].w - mean) * inv * sc.w + of.w)};
    }
  } else {
    float4* out4 = reinterpret_cast<float4*>(out) + row * PER4;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      int c4 = lane + m * 32;
      float4 sc = sc4[c4], of = of4[c4];
      out4[c4] = make_float4((v[m].x - mean) * inv * sc.x + of.x,
                             (v[m].y - mean) * inv * sc.y + of.y,
                             (v[m].z - mean) * inv * sc.z + of.z,
                             (v[m].w - mean) * inv * sc.w + of.w);
    }
  }
}
#else
;
#endif
// LayerNorm over rows of width C with a given epsilon, affine (a warp a row)
__global__ void layerNormEpsK(float* x, int rows, int C, const float* scale, const float* offset, float eps)
#if LF_OWN(0)
{
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= (size_t)rows) return;
  float* xr = x + row * C;
  float s = 0; for (int c = lane; c < C; c += 32) s += xr[c];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { float d = xr[c] - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v / C + eps);
  for (int c = lane; c < C; c += 32) xr[c] = (xr[c] - mean) * inv * scale[c] + offset[c];
}
#else
;
#endif
// groupMajorDualK for rows [s0, s0 + sc) of an S-row alignment: L, R hold just those rows, Lg, Rg the whole group-major
// [g][s][i][k] (groupedOuterProduct's blocked form)
__global__ void groupMajorDualRowsK(const float* __restrict__ L, const float* __restrict__ R, const float* __restrict__ mask,
                                    float* __restrict__ Lg, float* __restrict__ Rg, int s0, int sc, int S, int n, int G, int K)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)sc * n * G * K) return;
  int k = (int)(t % K); size_t r = t / K;
  int g = (int)(r % G); r /= G;
  int i = (int)(r % n); int s = (int)(r / n);
  size_t sn = (size_t)(s0 + s) * n + i;
  float m = mask[sn];
  size_t dst = (((size_t)g * S + s0 + s) * n + i) * K + k;
  Lg[dst] = L[t] * m; Rg[dst] = R[t] * m;
}
#else
;
#endif
// Even a deep MSA can end in a short chunk that favors the original kernels.
inline bool deepMsaChunk(int msaDepth, size_t chunkPositions) {
  return msaDepth >= 1024 && chunkPositions >= (1u << 17);
}
// fast16 (the fast path, not --f32): where gopmin.cuh takes the shape (sm_80+, chai-1's 64 -> 8 x 8), the front end in one
// kernel at f32 accuracy and the contraction over f16 L, R into an f32 P on the tensor cores (Lg, Rg f16, half the bytes);
// else, and under --f32, the f32 form below (its projections strict f32 - merge review R47 - and its contraction TF32 on
// the fast path)
inline void groupedOuterProduct(Trunk& t, const std::string& pre, bool fast16) {
  int n = t.n, S = t.S, Cm = t.Cm, C = t.C;
  int O = (int)M.meta(pre + ".outerChannels"), G = (int)M.meta(pre + ".groups"), K = O / G, per = G * K * K;
  size_t rows = (size_t)S * n;
  // (a Hopper card's e4m3 operands, the 8-bit mode's: the front end writes them - gopmin90.cuh)
  static const bool gopm8On = fp8Asked90();
  const bool in8 = fast16 && gopm8On && S > 32 && gopm8::hasGrouped8(Cm, O, K);
  const int Sp8 = (S + 63) / 64 * 64;
  constexpr float opm8Sc = 4.f;
  uint8_t* Lt8 = nullptr; uint8_t* Rt8 = nullptr;
  const bool in16 = fast16 && !in8 && gopm::has(Cm, O, K);
  // (its two whole group-major buffers a lever, so the MSA transition's whole-rows lever - decided after it in the first
  // block - leaves them their room: near the card's limit they are given back after each block, and on a 40 GB A100
  // chai-1's 9oeg (1,456 tokens, 10,000 rows) had the transition's 22 GB taken where the next block's gopm.rg wanted 3.73)
  if (in8) lever("gopm.whole", 2 * (size_t)(t.Smax + 64) * n * O, {"gopm.lr8"});
  else if (in16) lever("gopm.whole", 2 * (size_t)t.Smax * n * O * sizeof(half), {"gopm.lg16", "gopm.rg16"});
  else lever("gopm.whole", 2 * (size_t)t.Smax * n * O * sizeof(float), {"gopm.lg", "gopm.rg"});
  float* Lg = nullptr; float* Rg = nullptr; half* Lh = nullptr; half* Rh = nullptr;
  if (in8) {
    for (const char* w : {".leftProjection", ".rightProjection"})
      if (lenW(pre + w) != (size_t)Cm * O) { fprintf(stderr, "%s%s is not %d x %d\n", pre.c_str(), w, Cm, O); lfExit(1); }
    Lt8 = scratch<uint8_t>("gopm.lr8", (size_t)2 * n * O * Sp8); Rt8 = Lt8 + (size_t)n * O * Sp8;
    gopm8::runGrouped8(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"),
                       Wh(pre + ".leftProjection"), Wh(pre + ".rightProjection"), t.msaMask, Lt8, Rt8, S, Sp8, n, opm8Sc);
    e8Sat("trunk: grouped outer product operands (opm8Sc)", Lt8, (size_t)2 * n * O * Sp8);
  } else if (in16) {
    Lh = scratch<half>("gopm.lg16", rows * O); Rh = scratch<half>("gopm.rg16", rows * O);
    for (const char* w : {".leftProjection", ".rightProjection"})
      if (lenW(pre + w) != (size_t)Cm * O) { fprintf(stderr, "%s%s is not %d x %d\n", pre.c_str(), w, Cm, O); lfExit(1); }
    gopm::run(t.msa, W(pre + ".layerNormInputScale"), W(pre + ".layerNormInputOffset"), W(pre + ".leftProjection"),
              W(pre + ".rightProjection"), t.msaMask, Lh, Rh, rows, t.m16);
  } else {
  Lg = scratch<float>("gopm.lg", rows * O); Rg = scratch<float>("gopm.rg", rows * O);
  // the LayerNorm and the two projections a block of rows at a time where the whole alignment's would not fit (chai-1
  // reads every row: at 11,431 rows and 839 tokens they were 7.4 GB beside the 4.9 GB the products need) - each row's own
  // arithmetic, so the same values either way
  const bool blocked = !roomFor((size_t)t.Smax * n * ((size_t)Cm + 2 * (size_t)O) * sizeof(float), {"gopm.ln", "gopm.left", "gopm.right"});
  const int Sb = blocked ? (int)std::max<size_t>(1, std::min<size_t>(S, CHUNK / ((size_t)n * (Cm + 2 * (size_t)O)))) : S;
  const size_t brows = (size_t)Sb * n;
  float* ln = scratch<float>("gopm.ln", brows * Cm);
  float* L = scratch<float>("gopm.left", brows * O); float* R = scratch<float>("gopm.right", brows * O);
  for (int s0 = 0; s0 < S; s0 += Sb) {
    const int sc = std::min(Sb, S - s0); const size_t cr = (size_t)sc * n;
#if LF_MSA_BF16
    if (t.m16)
      layerNorm2<__nv_bfloat16, float>(reinterpret_cast<const __nv_bfloat16*>(msaRowPtr(t.msa, (size_t)s0 * n * Cm, true)), ln, cr, Cm,
                                       pre + ".layerNormInputScale", pre + ".layerNormInputOffset");
    else
#endif
    layerNorm2<float, float>(t.msa + (size_t)s0 * n * Cm, ln, cr, Cm, pre + ".layerNormInputScale", pre + ".layerNormInputOffset");
    // 🔴 THE PROJECTIONS IN FULL F32, NOT TF32: a weight's rounding is the same in every alignment row, so it adds up
    // coherently over the rows the contraction sums (thousands) and the product's LayerNorm then amplifies it - in TF32
    // they alone put chai-1's pair 24% off the --f32 fold's after one pass on 8OIJ (merge review R47)
    { const bool tf32 = F32_TF32; F32_TF32 = false;
      linear<float, float>(ln, L, cr, Cm, O, pre + ".leftProjection");
      linear<float, float>(ln, R, cr, Cm, O, pre + ".rightProjection");
      F32_TF32 = tf32; }
    if (G == 8 && O == 64 && deepMsaChunk(S, cr)) {
      // L and R are chunk-local. The output group stride spans all S rows.
      size_t offset = (size_t)s0 * n;
      groupMajor8K<<<blocks(cr * 16), 256, 0, STREAM>>>((const float4*)L, (const float4*)R, t.msaMask + offset,
                                                       (float4*)(Lg + offset * K), (float4*)(Rg + offset * K), cr, rows);
    } else if (!blocked) groupMajorDualK<<<blocks((K & 3) == 0 ? (rows * O >> 2) : rows * O), 256, 0, STREAM>>>(L, R, t.msaMask, Lg, Rg, S, n, G, K);
    else groupMajorDualRowsK<<<blocks(cr * O), 256, 0, STREAM>>>(L, R, t.msaMask, Lg, Rg, s0, sc, S, n, G, K);
  }
  }
  // (Hopper: the normed products in f16, for the output projection's tensor cores)
  const bool halfOut = fast16 && hopperKernels() && (G == 8 || G == 16) && K == 8;
  const size_t ppFloats = halfOut ? (size_t)n * (per / 2) : (size_t)n * per;
  int Bi = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * per + ppFloats + (size_t)n * C)));
  if (halfOut && Bi < n) { int chunks = (n + Bi - 1) / Bi; Bi = (n + chunks - 1) / chunks; }
  float* P = scratch<float>("gopm.P", (size_t)Bi * n * per);
  float* Pp = halfOut ? nullptr : scratch<float>("gopm.Pp", (size_t)Bi * n * per);
  half* Pp16 = halfOut ? scratch<half>("gopm.Pp16", (size_t)Bi * n * per) : nullptr;
  float* X = scratch<float>("gopm.X", (size_t)Bi * n * C);
  const float one = 1.f, zero = 0.f;
  const long long sG8 = (long long)n * K * Sp8;
  for (int i0 = 0; i0 < n; i0 += Bi) {
    int bi = std::min(Bi, n - i0);
    // per group, row-major P_g [(i,k)][(j,l)] = sum_s L_g[s,i,k] R_g[s,j,l]: col-major P^T = R_g (n*K x S) L_blk^T
    // (f16 L, R: on the tensor cores, the sum over the alignment and P in f32 - in plain f32 this contraction was 38% of
    // chai-1's trunk at 7,907 rows on an A100; the f32 form's TF32 on the fast path, f32 under --f32)
    if (in8)
      fp8GemmTN(n * K, bi * K, Sp8, 1.f / (opm8Sc * opm8Sc), Rt8, Sp8, sG8, Lt8 + (size_t)i0 * K * Sp8, Sp8, sG8,
                P, n * K, (long long)bi * K * n * K, G, CUDA_R_32F, 0.f, false);
    else if (in16)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n * K, bi * K, S, &one, Rh, CUDA_R_16F, n * K,
                                    (long long)S * n * K, Lh + (size_t)i0 * K, CUDA_R_16F, n * K, (long long)S * n * K, &zero,
                                    P, CUDA_R_32F, n * K, (long long)bi * K * n * K, G, CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    else if (F32_TF32)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, n * K, bi * K, S, &one, Rg, CUDA_R_32F, n * K,
                                    (long long)S * n * K, Lg + (size_t)i0 * K, CUDA_R_32F, n * K, (long long)S * n * K, &zero,
                                    P, CUDA_R_32F, n * K, (long long)bi * K * n * K, G, CUBLAS_COMPUTE_32F_FAST_TF32,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    else
      CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_T, n * K, bi * K, S, &one, Rg, n * K, (long long)S * n * K,
                                   Lg + (size_t)i0 * K, n * K, (long long)S * n * K, &zero, P, n * K,
                                   (long long)bi * K * n * K, G));
    if (halfOut) {
      if (G == 8) {
        groupedPermuteNormK<8, half><<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(
          P, Pp16, bi, n, W(pre + ".productNormScale"), W(pre + ".productNormOffset"), 0.1f);
      } else {
        groupedPermuteNormK<16, half><<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(
          P, Pp16, bi, n, W(pre + ".productNormScale"), W(pre + ".productNormOffset"), 0.1f);
      }
      linear<half, float>(Pp16, X, (size_t)bi * n, per, C, pre + ".outputW");
    } else {
      if (G == 8 && K == 8) {
        groupedPermuteNormK<8, float><<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(
          P, Pp, bi, n, W(pre + ".productNormScale"), W(pre + ".productNormOffset"), 0.1f);
      } else if (G == 16 && K == 8) {
        groupedPermuteNormK<16, float><<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(
          P, Pp, bi, n, W(pre + ".productNormScale"), W(pre + ".productNormOffset"), 0.1f);
      } else {
        groupedPermuteK<<<blocks((K & 3) == 0 ? ((size_t)bi * n * (per >> 2)) : ((size_t)bi * n * per)), 256, 0, STREAM>>>(P, Pp, bi, n, G, K);
        layerNormEpsK<<<(unsigned)(((size_t)bi * n + 7) / 8), 256, 0, STREAM>>>(Pp, bi * n, per, W(pre + ".productNormScale"),
                                                                               W(pre + ".productNormOffset"), 0.1f);
      }
      linear<float, float>(Pp, X, (size_t)bi * n, per, C, pre + ".outputW");
    }
    size_t elems = (size_t)bi * n * C;
    WITH_PT(t.p16, pairAddK<PT, float><<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(
      reinterpret_cast<float*>(reinterpret_cast<PT*>(t.pair) + (size_t)i0 * n * C), X, elems, W(pre + ".outputB"), C));
  }
}
// logits[h][i][j] from [ij][h] (or head-major [h][i][j] when headMajor), key mask, softmax over j, in place
template <class T = float>
__global__ void msaWeightsK(const float* flat, const float* keyMask, float* w, int n, int heads, int rows = 0,
                            bool headMajor = false, T* outT = nullptr, int ldw = 0)
#if LF_OWN(0)
{
  // rows: the query rows flat holds (a sharded pair's held rows; 0, all n)
  size_t rowId = blockIdx.x;
  if (blockDim.x == 32 && n <= 256) {
    int lane = threadIdx.x;
    float rv[8];
    float mx = -INFINITY;
    if (headMajor) {
      const float* fl = flat + rowId * n;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) {
          float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    } else {
      const int R = rows ? rows : n;
      int h = (int)(rowId / R), i = (int)(rowId % R);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) {
          float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
          rv[k] = v; mx = fmaxf(mx, v);
        }
      }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int j = lane + k * 32;
      if (j < n) { float e = expf(rv[k] - mx); rv[k] = e; s += e; }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float inv = 1.f / s;
    if (outT) {
      T* oT = outT + rowId * ldw;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < ldw) oT[j] = j < n ? fromF<T>(rv[k] * inv) : fromF<T>(0.f);
      }
    } else {
      float* out = w + rowId * n;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int j = lane + k * 32;
        if (j < n) out[j] = rv[k] * inv;
      }
    }
    return;
  }
  extern __shared__ float srow[];
  float* out = (outT && n <= 4096) ? srow : w + rowId * n;
  __shared__ float red[8];
  float mx = -INFINITY;
  if (headMajor) {
    const float* fl = flat + rowId * n;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      float v = fl[j] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  } else {
    const int R = rows ? rows : n;
    int h = (int)(rowId / R), i = (int)(rowId % R);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
      float v = flat[((size_t)i * n + j) * heads + h] + 1e9f * (keyMask[j] - 1.f);
      out[j] = v; mx = fmaxf(mx, v);
    }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float s = 0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) { float e = expf(out[j] - mx); out[j] = e; s += e; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[4 + (threadIdx.x >> 5)] = s;
  __syncthreads();
  float inv = 1.f / ((red[4] + red[6]) + (red[5] + red[7]));
  if (outT) {
    T* oT = outT + rowId * ldw;
    for (int j = threadIdx.x; j < ldw; j += blockDim.x)
      oT[j] = j < n ? fromF<T>(out[j] * inv) : fromF<T>(0.f);
  } else {
    for (int j = threadIdx.x; j < n; j += blockDim.x) out[j] *= inv;
  }
}
#else
;
#endif
// ORBIT's eight-value row for the generic 16-bit MSA weights. The 32-thread
// path, float output, and the separate Hopper PWA kernels stay as they were.
#ifndef LF_MSA_WEIGHTS_REG8
#define LF_MSA_WEIGHTS_REG8 0
#endif
#if LF_MSA_WEIGHTS_REG8 != 0 && LF_MSA_WEIGHTS_REG8 != 1
#error "LF_MSA_WEIGHTS_REG8 must be 0 or 1"
#endif
#if LF_MSA_WEIGHTS_REG8
// Same four-warp reduction as msaWeightsK. Each thread keeps at most eight logits, then their exponentials.
__global__ void msaWeightsReg8K(const float* flat, const float* keyMask, int n, int heads, int rows,
                               bool headMajor, half* outT, int ldw)
#if LF_OWN(0)
{
  const size_t rowId = blockIdx.x;
  const int R = rows ? rows : n;
  const int h = (int)(rowId / R), i = (int)(rowId % R);
  const float* fl = flat + (headMajor ? rowId * n : (size_t)i * n * heads + h);
  const int stride = headMajor ? 1 : heads;
  __shared__ float red[8];
  float mx = -INFINITY, rv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int j = threadIdx.x + k * 128;
    if (j < n) {
      float v = fl[(size_t)j * stride] + 1e9f * (keyMask[j] - 1.f);
      rv[k] = v; mx = fmaxf(mx, v);
    }
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float s = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int j = threadIdx.x + k * 128;
    if (j < n) { float e = expf(rv[k] - mx); rv[k] = e; s += e; }
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  if ((threadIdx.x & 31) == 0) red[4 + (threadIdx.x >> 5)] = s;
  __syncthreads();
  float inv = 1.f / ((red[4] + red[6]) + (red[5] + red[7]));
  half* oT = outT + rowId * ldw;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int j = threadIdx.x + k * 128;
    if (j < ldw) oT[j] = j < n ? fromF<half>(rv[k] * inv) : fromF<half>(0.f);
  }
}
#else
;
#endif
#endif
template <class T>
inline void launchMsaWeightsOut(const float* flat, const float* keyMask, float* w, int n, int heads,
                                int rows, bool headMajor, T* outT, int ldw) {
  const unsigned grid = (unsigned)((size_t)heads * (rows ? rows : n));
#if LF_MSA_WEIGHTS_REG8
  if constexpr (std::is_same_v<T, half>) {
    if (n > 256 && n <= ldw && ldw <= 128 * 8) {
      msaWeightsReg8K<<<grid, 128, 0, STREAM>>>(flat, keyMask, n, heads, rows, headMajor, outT, ldw);
      return;
    }
  }
#endif
  const size_t dyn = n > 256 && n <= 4096 ? n * sizeof(float) : 0;
  msaWeightsK<T><<<grid, (n <= 256 ? 32 : 128), dyn, STREAM>>>(flat, keyMask, w, n, heads, rows, headMajor, outT, ldw);
}
// (a WARP a token, a lane every 32nd row: a thread a token walked the S rows one dependent load after another - 0.26 ms a
// call with 7,721 rows, 4.2 ms of a Boltz-2 fold for n floats. The same maximum, so the same bits)
__global__ void keyMaskK(const float* msaMask, float* keyMask, int S, int n)
#if LF_OWN(0)
{
  const int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31; if (j >= n) return;
  float m = 0; for (int s = lane; s < S; s += 32) m = fmaxf(m, msaMask[(size_t)s * n + j]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if (lane == 0) keyMask[j] = m;
}
#else
;
#endif
// One warp masks and packs eight 32-wide heads for one (sequence, token).
__global__ void msaMaskedHeads8K(const uint4* v, const float* mask, uint4* out, int S, int n, int np)
#if LF_OWN(0)
{
  int j = blockIdx.x * 8 + threadIdx.x / 32, s = blockIdx.y, c = threadIdx.x % 32;
  uint4 val = make_uint4(0, 0, 0, 0);
  if (j < n) {
    size_t row = (size_t)s * n + j;
    val = msa8::maskValues8(v[row * 32 + c], mask[row]);
  }
  out[(((size_t)(c / 4) * np + j) * S + s) * 4 + c % 4] = val;
}
#else
;
#endif
template <class T>
__global__ void msaVToHeadsK(const T* v, T* out, int S, int n, int heads, int d, int np)
#if LF_OWN(0)
{
  // (np >= n positions a head, the rows past n zero: the GEMM's K padded with the weights' rows)
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * np * heads * d) return;
  int e = (int)(t % d); size_t rest = t / d; int s = (int)(rest % S); rest /= S;
  int j = (int)(rest % np); int h = (int)(rest / np);
  out[t] = j < n ? v[((size_t)s * n + j) * heads * d + h * d + e] : fromF<T>(0.f);
}
#else
;
#endif
// ...16 bytes a thread (d a multiple of 8, 16-bit T): a thread a head's 8 elements, the index decomposed once in 32 bits
// (the element-wise form's 64-bit divides, several an element, held a T4 at ~4 ms a call where an A100 took 0.1): Colab
// T4, boltz2 5CAJ with a 1,024-row alignment, the pair 34.6 -> 15.2 per thousand of the untouched kernels' time, the fold
// -1.8%, byte-identical
template <class T>
__global__ void msaVToHeadsV(const T* v, T* out, int S, int n, int heads, int d, int np)
#if LF_OWN(0)
{
  const unsigned d8 = (unsigned)d / 8, groups = (unsigned)S * np * heads * d8;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= groups) return;
  // (the threads in the SOURCE's order - a position, a row, then the row's heads - so a warp reads whole 128-byte lines
  // of v and writes a run of rows to each head's plane. In the destination's order each thread took 16 bytes of a line
  // that seven other blocks came back for: 0.77 ms a call on a GH200 with 7,721 rows where the bytes are 0.16 ms' worth)
  const unsigned Wd8 = (unsigned)heads * d8;
  unsigned c8 = t % Wd8, rest = t / Wd8, s = rest % S, j = rest / S, h = c8 / d8, e8 = c8 % d8;
  uint4 val = make_uint4(0, 0, 0, 0);
  if (j < (unsigned)n) val = *reinterpret_cast<const uint4*>(v + ((size_t)s * n + j) * heads * d + h * d + e8 * 8);
  *reinterpret_cast<uint4*>(out + (((size_t)h * np + j) * S + s) * d + e8 * 8) = val;
}
#else
;
#endif
// o [h][i][s][e] -> [s][i][h*d+e], times sigmoid(gate)
template <class T>
__global__ void msaFromHeadsV(const T* o, const T* gate, T* out, int S, int n, int heads, int d)
#if LF_OWN(0)
{
  const unsigned Wd8 = (unsigned)heads * d / 8, d8 = (unsigned)d / 8;
  const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (unsigned)S * n * Wd8) return;
  // (the threads a position, a row, then the row's heads - as msaVToHeadsV: runs of rows from each head's plane)
  unsigned c8 = t % Wd8, si = t / Wd8, s = si % S, i = si / S, h = c8 / d8, e8 = c8 % d8;
  const size_t at = (((size_t)s * n + i) * Wd8 + c8) * 8;
  const uint4 ov = *reinterpret_cast<const uint4*>(o + (((size_t)h * n + i) * S + s) * d + e8 * 8);
  const uint4 gv = *reinterpret_cast<const uint4*>(gate + at);
  uint4 r;
  if constexpr (std::is_same_v<T, half>) {
    const half2* op2 = reinterpret_cast<const half2*>(&ov);
    const half2* gp2 = reinterpret_cast<const half2*>(&gv);
    half2* rp2 = reinterpret_cast<half2*>(&r);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 of = __half22float2(op2[k]), gf = __half22float2(gp2[k]);
      rp2[k] = __floats2half2_rn(of.x * sigmH(gf.x), of.y * sigmH(gf.y));
    }
  } else {
    const T* op = reinterpret_cast<const T*>(&ov); const T* gp = reinterpret_cast<const T*>(&gv);
    T* rp = reinterpret_cast<T*>(&r);
#pragma unroll
    for (int k = 0; k < 8; ++k) rp[k] = fromF<T>(toF(op[k]) * (1.f / (1.f + expf(-toF(gp[k])))));
  }
  *reinterpret_cast<uint4*>(out + at) = r;
}
#else
;
#endif
// o [h][i][s][e] -> [s][i][h*d+e], times sigmoid(gate)
template <class T>
__global__ void msaFromHeadsK(const T* o, const T* gate, T* out, int S, int n, int heads, int d)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * n * heads * d) return;
  int c = (int)(t % (heads * d)); size_t si = t / (heads * d); int i = (int)(si % n), s = (int)(si / n);
  int h = c / d, e = c % d;
  out[t] = fromF<T>(toF(o[(((size_t)h * n + i) * S + s) * d + e]) * (1.f / (1.f + expf(-toF(gate[t])))));
}
#else
;
#endif

// the two above where they apply (16-bit, d a multiple of 8, a count 32 bits hold), else the element-wise forms
template <class T>
inline void msaVToHeads(const T* v, T* out, int S, int n, int heads, int d, int np) {
  const size_t elems = (size_t)S * np * heads * d;
  if (sizeof(T) == 2 && d % 8 == 0 && elems / 8 < (1ull << 31))
    msaVToHeadsV<T><<<(unsigned)((elems / 8 + 255) / 256), 256, 0, STREAM>>>(v, out, S, n, heads, d, np);
  else msaVToHeadsK<T><<<blocks(elems), 256, 0, STREAM>>>(v, out, S, n, heads, d, np);
}
template <class T>
inline void msaFromHeads(const T* o, const T* gate, T* out, int S, int n, int heads, int d) {
  const size_t elems = (size_t)S * n * heads * d;
  if (sizeof(T) == 2 && d % 8 == 0 && elems / 8 < (1ull << 31))
    msaFromHeadsV<T><<<(unsigned)((elems / 8 + 255) / 256), 256, 0, STREAM>>>(o, gate, out, S, n, heads, d);
  else msaFromHeadsK<T><<<blocks(elems), 256, 0, STREAM>>>(o, gate, out, S, n, heads, d);
}
// several GPUs on a sharded pair: the weighted sums for this rank's tokens i (its rows of the weights), the MSA's
// columns for them updated, then every rank's columns all-gathered (the MSA is replicated)
// o [h][ii][s][e] (ni tokens from i0) -> [s][ii][h*d+e], times sigmoid(gate[s][i0 + ii])
template <class T>
__global__ void msaFromHeadsRowsK(const T* o, const T* gate, T* out, int S, int n, int i0, int ni, int heads, int d)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int Wd = heads * d;
  if (t >= (size_t)S * ni * Wd) return;
  int c = (int)(t % Wd); size_t si = t / Wd; int ii = (int)(si % ni), s = (int)(si / ni);
  int h = c / d, e = c % d;
  out[t] = fromF<T>(toF(o[(((size_t)h * ni + ii) * S + s) * d + e]) *
                    (1.f / (1.f + expf(-toF(gate[((size_t)s * n + i0 + ii) * Wd + c])))));
}
#else
;
#endif
// msa[s][i0 + ii] += x[s][ii]
__global__ void addMsaColsK(float* msa, const float* x, int S, int n, int i0, int ni, int Cm)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * ni * Cm) return;
  int c = (int)(t % Cm); size_t si = t / Cm; int ii = (int)(si % ni), s = (int)(si / ni);
  msa[((size_t)s * n + i0 + ii) * Cm + c] += x[t];
}
#else
;
#endif
#ifndef LF_PWAL
#define LF_PWAL 1
#endif
#ifndef LF_CHAI_PWA
#define LF_CHAI_PWA 1
#endif
template <class T>
void msaAttentionSharded(Trunk& t, const std::string& pre) {
  int n = t.n, S = t.S, Cm = t.Cm, C = t.C;
  int heads = (int)M.meta(pre + ".heads"), d = (int)M.meta(pre + ".dimension"), Wd = heads * d;
  const int i0 = t.shardLo, ni = t.shardRows;
  const size_t rows = (size_t)S * n, hp = heldPairs(t);
  T* ln = scratch<T>("msaatt.ln", rows * Cm);
  layerNorm2<float, T>(t.msa, ln, rows, Cm, pre + ".actNormScale", pre + ".actNormOffset");
  float* flat = scratch<float>("msaatt.flat", std::max<size_t>(hp, 1) * heads);
  bool headMajor = false;
  if constexpr (std::is_same_v<T, half>) {
    if (hp && !shortPair(hp, C)) {
      PAIR16 = t.p16;
      headMajor = lnNormHeads(t.pair, nullptr, flat, hp, C, heads, pre + ".pairNormScale",
                              pre + ".pairNormOffset", pre + ".pairLogits");
      PAIR16 = false;
    }
  }
  if (!headMajor) {
    size_t per = std::max<size_t>(1, std::min(std::max<size_t>(hp, 1), CHUNK / C));
    T* pln = scratch<T>("msaatt.pln", per * C);
    for (size_t r0 = 0; r0 < hp; r0 += per) {
      size_t r = std::min(per, hp - r0);
      layerNormPairRows<T>(t.pair, t.p16, r0, pln, r, C, pre + ".pairNormScale", pre + ".pairNormOffset");
      linear<T, float>(pln, flat + r0 * heads, r, C, heads, pre + ".pairLogits");
    }
  }
  float* keyMask = scratch<float>("msaatt.keymask", n);
  if (M.flag("trunk.dialect.chaiMsaFeatures")) { fprintf(stderr, "a sharded pair: not chai-1's MSA features\n"); lfExit(1); }
  keyMaskK<<<blocks((size_t)n * 32, 128), 128, 0, STREAM>>>(t.msaMask, keyMask, S, n);
  const int ldw = std::is_same_v<T, float> ? n : (n + 7) / 8 * 8;
  float* w = (std::is_same_v<T, float> || n > 4096) ? scratch<float>("msaatt.w", (size_t)heads * std::max(ni, 1) * n) : nullptr;
  T* wT = std::is_same_v<T, float> ? reinterpret_cast<T*>(w) : scratch<T>("msaatt.wh", (size_t)heads * std::max(ni, 1) * ldw);
  if (ni) {
    if constexpr (std::is_same_v<T, float>)
      msaWeightsK<<<(unsigned)(heads * ni), (n <= 256 ? 32 : 128), 0, STREAM>>>(flat, keyMask, w, n, heads, ni, headMajor);
    else
      launchMsaWeightsOut(flat, keyMask, w, n, heads, ni, headMajor, wT, ldw);
  }
  int Sc = (int)std::max<size_t>(1, std::min<size_t>(S, CHUNK / ((size_t)n * Wd)));
  T* vg = scratch<T>("msaatt.vg", 2 * (size_t)Sc * n * Wd);
  T* v = vg;
  T* gate = vg + (size_t)Sc * n * Wd;
  T* vh = scratch<T>("msaatt.vh", (size_t)Sc * ldw * Wd);
  T* oh = scratch<T>("msaatt.oh", (size_t)Sc * std::max(ni, 1) * Wd);
  T* gated = scratch<T>("msaatt.gated", (size_t)Sc * std::max(ni, 1) * Wd);
  float* x = scratch<float>("msaatt.x", (size_t)Sc * std::max(ni, 1) * Cm);
  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  std::string wvg = concatColumns(pre + ".vg~stack", 1, {{pre + ".vProjection", Cm * Wd, false},
                                                         {pre + ".gatingQuery", Cm * Wd, false}});
  const void* Wvg; if constexpr (std::is_same_v<T, float>) Wvg = W(wvg); else Wvg = Wh(wvg);
  for (int s0 = 0; s0 < S && ni; s0 += Sc) {
    int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * n;
    const T* lnc = ln + (size_t)s0 * n * Cm;
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, Wd, (int)cr, Cm, &one, Wvg, cudaType<T>(), Wd,
       (long long)Cm * Wd, lnc, cudaType<T>(), Cm, 0, &zero, vg, cudaType<T>(), Wd, (long long)Sc * n * Wd, 2,
       CUBLAS_COMPUTE_32F, std::is_same_v<T, float> && !F32_TF32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    msaVToHeads<T>(v, vh, sc, n, heads, d, ldw);
    // per head: O_h (ni x sc*d) = W_h (ni x n) V_h (n x sc*d); col-major O^T = V^T W^T
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, ni, ldw, &one, vh, cudaType<T>(), sc * d,
       (size_t)ldw * sc * d, wT, cudaType<T>(), ldw, (size_t)ni * ldw, &zero, oh, cudaType<T>(), sc * d, (size_t)ni * sc * d, heads,
       CUBLAS_COMPUTE_32F, algo));
    msaFromHeadsRowsK<T><<<blocks((size_t)sc * ni * Wd), 256, 0, STREAM>>>(oh, gate, gated, sc, n, i0, ni, heads, d);
    linear<T, float>(gated, x, (size_t)sc * ni, Wd, Cm, pre + ".outputProjection");
    addMsaColsK<<<blocks((size_t)sc * ni * Cm), 256, 0, STREAM>>>(t.msa + (size_t)s0 * n * Cm, x, sc, n, i0, ni, Cm);
  }
  // every rank's columns of the MSA
  mg::fence();
  for (int k = 1; k < mg::WORLD; ++k) {          // (from the next rank on: sharded.cuh's rot)
    const int r = (mg::RANK + k) % mg::WORLD;
    int rlo, rhi; sh::rowsOf(n, r, rlo, rhi); const int rn = sh::storedRows(n, r);
    if (!rn) continue;
    CK(cudaMemcpy2DAsync(t.msa + (size_t)rlo * Cm, (size_t)n * Cm * 4,
                         (const char*)mg::sharedBuffers().at("trunk.msa").peer[r] + (size_t)rlo * Cm * 4, (size_t)n * Cm * 4,
                         (size_t)rn * Cm * 4, S, cudaMemcpyDefault, STREAM));
  }
  mg::fence();
}
// T: the activations and the weighted sum's inputs (f16 on the fast path); the softmax in f32.
// `parallelTransition`: chai-1's MSA transition, which reads the same MSA as the weighted averaging (chai-lab's
// msa + transition(msa) + pwa(msa); af3-any-model 7cc3165) - run in place once the whole MSA's LayerNorm is taken,
// before any of the averaging is added
#ifndef LF_PWA_LT
#define LF_PWA_LT 1
#endif
// the MSA's per-head weighted sum, O_h^T (sd x n) = V_h^T (sd x ldw) W_h^T (ldw x n), on Ampere (sm_80, sm_86) with 32-wide heads
// (Boltz-2, RoseTTAFold3, Chai-1) to 640 tokens: cuBLASLt's 256x64 candidate, where cuBLAS's own pick was its 64x64 kernel -
// measured on its shapes, 536 tokens x 489 rows a chunk 1.05 -> 0.50 ms a call, 261: 0.52 -> 0.34, 130: 0.43 -> 0.31; past
// ~1,000 tokens and at 8-wide heads level or slower, so not taken there. On sm_86 (an A10G) wider: 130 tokens 1.13 -> 0.62,
// 261: 1.61 -> 0.74, 536: 1.82 -> 1.11, 1,033: 2.46 -> 1.86 - to 1,100 tokens there. Ada (an L40S) level, Hopper not taken. f16 operands, f32 sums as before, in another
// order (not byte-identical: the accuracy tier). The pick is the heuristic's first 256x64, split-K-1 candidate - fixed for a
// card and a cuBLAS, no timing - and no workspace, so the call is captured in the trunk's graph as it is. Elsewhere, and on
// a cuBLAS that offers no such candidate, the call it was. Off: --define=LF_PWA_LT=0
inline bool pwaWeightedSum(const half* vh, const half* wT, half* oh, int sd, int n, int ldw, int heads, int d) {
  const int cc = ccOf();
  if (!LF_PWA_LT || d != 32 || !((cc == 80 && n <= 640) || (cc == 86 && n <= 1100))) return false;
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; bool ok; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int>, Plan> plans;
  if (!lt) CB(cublasLtCreate(&lt));
  auto it = plans.find({sd, n, ldw, heads});
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CB(cublasLtMatrixLayoutCreate(&pl.a, CUDA_R_16F, sd, ldw, sd));
    CB(cublasLtMatrixLayoutCreate(&pl.b, CUDA_R_16F, ldw, n, ldw));
    CB(cublasLtMatrixLayoutCreate(&pl.c, CUDA_R_16F, sd, n, sd));
    auto batch = [&](cublasLtMatrixLayout_t l, long long stride) {
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &heads, sizeof(heads)));
      CB(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)));
    };
    batch(pl.a, (long long)ldw * sd); batch(pl.b, (long long)n * ldw); batch(pl.c, (long long)n * sd);
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = 0;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[32]; int got = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.a, pl.b, pl.c, pl.c, pref, 32, res, &got) != CUBLAS_STATUS_SUCCESS) got = 0;
    CB(cublasLtMatmulPreferenceDestroy(pref));
    for (int i = 0; i < got && !pl.ok; ++i) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize != 0) continue;
      int tile = 0, splitk = 1; size_t sz;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz) != CUBLAS_STATUS_SUCCESS ||
          cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz) != CUBLAS_STATUS_SUCCESS) continue;
      if (splitk <= 1 && tile == CUBLASLT_MATMUL_TILE_256x64) { pl.algo = res[i].algo; pl.ok = true; }
    }
    if (!pl.ok) {
      CB(cublasLtMatrixLayoutDestroy(pl.a)); CB(cublasLtMatrixLayoutDestroy(pl.b)); CB(cublasLtMatrixLayoutDestroy(pl.c));
      CB(cublasLtMatmulDescDestroy(pl.op));
      pl.a = pl.b = pl.c = nullptr; pl.op = nullptr;
    }
    it = plans.emplace(std::make_tuple(sd, n, ldw, heads), pl).first;
  }
  if (!it->second.ok) return false;
  const Plan& pl = it->second; const float one = 1.f, zero = 0.f;
  CB(cublasLtMatmul(lt, pl.op, &one, vh, pl.a, wT, pl.b, &zero, oh, pl.c, oh, pl.c, &pl.algo, nullptr, 0, STREAM));
  return true;
}
// (msaBlock -> msaAttention: the block's MSA transition prefix where the attention's output kernel may take it too, and whether it did)
inline LF_TLS std::string MSA_OT_PRE;
inline LF_TLS bool MSA_OT_DONE = false;
// True if this call allocated the full msaatt.ln and has finished reading it.
template <class T>
bool msaAttention(Trunk& t, const std::string& pre, const std::string& parallelTransition = "", T* lnGiven = nullptr,
                  const msa192::Projected* projected = nullptr)
#if LF_BODY_T
{
  if (sharded(t)) {
    if (!parallelTransition.empty()) { fprintf(stderr, "a sharded pair: not chai-1's MSA update\n"); lfExit(1); }
    msaAttentionSharded<T>(t, pre); return false;
  }
  int n = t.n, S = t.S, Cm = t.Cm, C = t.C;
  int heads = (int)M.meta(pre + ".heads"), d = (int)M.meta(pre + ".dimension"), Wd = heads * d;
  size_t rows = (size_t)S * n, pairs = (size_t)n * n;
  // the values, the per-head weighted sums, the gate and the output are each MSA row's own, so where the whole alignment's
  // would not fit beside the rest they run in blocks of rows (a 1024-row alignment at 10761 tokens held five 5.6 GB tensors
  // whole; chai-1's 11,431 rows at 839 tokens wanted 9.8 GB for msaatt.vg alone) - decided against the most rows a pass
  // reads (t.Smax), and then the LayerNorm too is taken a block at a time (Mol-1's 16,383 x 1,456 x 192 is 9 GB), except
  // under chai-1's parallel transition, which reads the normalised MSA whole
  const bool use90_8  = std::is_same_v<T, half> && mpwa90::enabled(S, n, Cm, heads, d);
  const bool use90_16 = std::is_same_v<T, half> && !use90_8 && mpwa90::enabled16(S, n, Cm, heads, d);
  const bool use90    = use90_8 || use90_16;
  const size_t ldwPlan = std::is_same_v<T, float> ? (size_t)n : (size_t)(n + 7) / 8 * 8;
  // the 64-channel MSA (f16, 8 heads of 8 - AF3, OpenBind-0 - or of 32 - Boltz-2, RoseTTAFold3, Chai-1): the
  // values and the gate made straight into the head layout, and the gate, the output projection and the residual on the way
  // out (msaatt8.cuh) - the v and gated tensors of Sc x n x Wd never written and read back (on Boltz-2's 8,213 x 536 MSA the
  // two layout passes were 2.8% of a fold's kernels).
  // Decided before the plan: the fused form holds only the gate, vh and oh (2n + ldw a row of Wd), the GEMMs' v and gate,
  // vh, oh and gated (4n + ldw) - priced and allocated alike, so the fused form neither asks nor holds the two it never
  // touches (WARP's review: 256 MiB a 1,024-row chunk at 1,024 tokens, 4.2 GiB of Boltz-2's 8,213 x 536 whole)
  const bool chaiMask = M.flag("trunk.dialect.chaiMsaFeatures");
  // (a Hopper card's 8 x 8 heads over 64 or 192 channels - AlphaFold 3's shape and Mol-1's: msaatt8cm.cuh, at 192 with
  // the LayerNorm in the kernel too, so its rows never written)
  const bool cm8 = std::is_same_v<T, half> && !use90 && !chaiMask && heads == 8 && d == 8 &&
                   ((hopperKernels() && (Cm == 64 || Cm == 192)) ||
                    (LF_MSA80 && ccMajor() >= 8 && Cm == 192 && !hasW(pre + ".outputProjectionBias") &&
                     fitsSmem(msa8cm::smemOut<192>()) &&
                     ((!lnGiven && parallelTransition.empty()) ? fitsSmem(msa8cm::smemVg<192, true>())
                                                               : fitsSmem(msa8cm::smemVg<192, false>()))));
  const bool cm8Ln = cm8 && Cm == 192 && !lnGiven && parallelTransition.empty();
  // Chai-1's masked value projection on deep alignments. Decide before sizing scratch,
  // including the last partial chunk. Keep the short-input plan (pwal through 512).
  const bool chaiPwa = LF_CHAI_PWA && chaiMask && std::is_same_v<T, half> && Cm == 64 && heads == 8 && d == 32 &&
                       n > 512 && S >= 1024 && ccMajor() >= 8 && !hasW(pre + ".outputProjectionBias") &&
                       lenW(pre + ".outputProjection") == (size_t)Wd * Cm;
  bool fused = false;
  if constexpr (std::is_same_v<T, half>)
    fused = chaiMask ? chaiPwa && !use90 && msa8::fits(d)
                     : !cm8 && Cm == 64 && heads == 8 && (d == 8 || d == 32) && msa8::fits(d) && !hasW(pre + ".outputProjectionBias");
  bool fused128 = false;
  if constexpr (std::is_same_v<T, half>)
    fused128 = !cm8 && !fused && !use90 && !chaiMask && msa80::canAtt128(Cm, heads, d) && !hasW(pre + ".outputProjectionBias");
  const size_t wholeBytes = (size_t)t.Smax * ((size_t)(fused || fused128 || cm8 ? 2 : 4) * n + ldwPlan) * Wd * sizeof(T);
  // (held to the trunk's end, so the weight caches that the later blocks make must fit beside it) - and with them the
  // LayerNorm of the whole alignment, which an unblocked attention takes whole too: priced without it, Boltz-2's
  // affinity pass on a 16 GB T4 (227 tokens) was granted 9.8 GB of 11.0 free, its 2 GB LayerNorm then took the rest,
  // and the next pool allocation found 0.07 GB (an A100 under --memory=15 had answered no, by 0.2 GB)
  const size_t lnWholeBytes = lnGiven ? 0 : (size_t)t.Smax * n * Cm * sizeof(T);
  // (the fused form always in blocks of rows: whole, the per-head weighted sum is one GEMM of Smax x d columns, and
  // cuBLAS's kernel for it was 2.6x slower than for the blocks' - Boltz-2 8ivx, 1,033 tokens, A100: 1,191 against 464 ms)
  const bool blocked = !projected && (fused || fused128 || shortPair(pairs, C) || !roomFor(wholeBytes + lnWholeBytes + pendingCacheBytes(), {"msaatt.vg", "msaatt.ln"}));
  // Chai-1's parallel branches share the original MSA. When the value projection fits in one chunk (msapwa90.cuh's), consume
  // it before updating the MSA in place, avoiding the full normalized half copy.
  const size_t elem90 = use90_16 ? 2u : 1u;
  const size_t np90 = use90_16 ? (size_t)((n + 63) & ~63) : (size_t)((n + 31) & ~31);
  const size_t row90 = (np90 + (size_t)2 * n) * Wd * elem90, whole90 = (size_t)t.Smax * row90;
  // (at most a fifth of the card in one block of rows, each row its own: whole, a deep alignment of a long input took what the block's
  // other steps need - Boltz-2's 8oqr, 16,350 rows x 2,455 tokens, held 62 GB of an H100 and its outer product had no 5)
  const size_t cap90 = std::max<size_t>(64, cardBytes() / 5 / row90 & ~(size_t)63), most90 = std::min<size_t>(t.Smax, cap90) * row90;
  // On larger Hopper parts take the in-kernel Chai LayerNorm only within the usual one-chunk cap.
  // The transition updates the whole MSA, so all original rows must have been consumed first.
  const bool defer = use90 && !lnGiven && !parallelTransition.empty() && Cm == 64 && chaiMask &&
                     (tri90::smCount() == 114 || (chaiPwa && tri90::smCount() >= 128 && (size_t)t.Smax <= cap90)) &&
                     !blocked && whole90 <= cardBytes() / 3 && roomFor(whole90 + pendingCacheBytes(), {use90_16 ? "msaatt.v16" : "msaatt.v8"});
  const bool lnBlocked = ((use90 || cm8Ln) && !lnGiven && parallelTransition.empty())
                         || (blocked && !lnGiven && parallelTransition.empty()
                             && !roomFor((size_t)t.Smax * n * Cm * sizeof(T), {"msaatt.ln"}));
  T* ln = lnGiven;
  if (!lnGiven && !lnBlocked && !defer) {
    ln = scratch<T>("msaatt.ln", rows * Cm);
#if LF_MSA_BF16
    if (t.m16)
      layerNorm2<__nv_bfloat16, T>(reinterpret_cast<const __nv_bfloat16*>(t.msa), ln, rows, Cm, pre + ".actNormScale", pre + ".actNormOffset");
    else
#endif
    layerNorm2<float, T>(t.msa, ln, rows, Cm, pre + ".actNormScale", pre + ".actNormOffset");
  }
  // (a deep read - more than 1,024 rows, protenix's count or chai-1's whole alignment - always takes its MSA transition in
  // chunks: at 64M-element chunks each GEMM is still ~43,000 rows, so the whole-rows form buys it nothing, and taken on
  // whatever was free it held 62 GB that Mol-1's outer product then lacked - 12er, 947 tokens x 15,989 rows, GH200)
  auto update = [&] {
    Pair16Scope p16Scope(t.m16);
    transition<T>(t.msa, rows, Cm, 4, parallelTransition, nullptr, t.Smax > 1024 ? NEVER_WHOLE : (size_t)t.Smax * n);
  };
  if (!parallelTransition.empty() && !defer) update();
  float* flat = scratch<float>("msaatt.flat", pairs * heads);
  bool headMajor = false;
  if constexpr (std::is_same_v<T, half>) {
    if (!shortPair(pairs, C)) {
      PAIR16 = t.p16;
      headMajor = lnNormHeads(t.pair, nullptr, flat, pairs, C, heads, pre + ".pairNormScale",
                              pre + ".pairNormOffset", pre + ".pairLogits");
      PAIR16 = false;
    }
  }
  if (!headMajor) {
    // the pair's LayerNorm feeds only the bias projection: on a card short of room it is taken in row chunks
    size_t per = shortPair(pairs, C) ? std::max<size_t>(1, std::min(pairs, CHUNK / C)) : pairs;
    T* pln = scratch<T>("msaatt.pln", per * C);
    for (size_t r0 = 0; r0 < pairs; r0 += per) {
      size_t r = std::min(per, pairs - r0);
      layerNormPairRows<T>(t.pair, t.p16, r0, pln, r, C, pre + ".pairNormScale", pre + ".pairNormOffset");
      linear<T, float>(pln, flat + r0 * heads, r, C, heads, pre + ".pairLogits");
    }
  }
  // chai: the logits masked by the TOKEN pair mask, not by the alignment's coverage; the values zeroed instead
  const float* keyMask = chaiMask ? t.seqMask : scratch<float>("msaatt.keymask", n);
  const bool reuseKm = !chaiMask && !sharded(t) && !shortPair(pairs, C) && !sharedFamily("msaatt.keymask", (size_t)n * sizeof(float));
  if (!chaiMask && (!reuseKm || t.keyMaskPass != t.pass)) {
    keyMaskK<<<blocks((size_t)n * 32, 128), 128, 0, STREAM>>>(t.msaMask, const_cast<float*>(keyMask), S, n);
    if (reuseKm) t.keyMaskPass = t.pass;
  }
  if constexpr (std::is_same_v<T, half>) {
    if (use90) {
      const bool blk90 = !defer && (shortPair(pairs, C) || !roomFor(most90 + pendingCacheBytes(), {use90_16 ? "msaatt.v16" : "msaatt.v8"}));
      int Sc90 = blk90 ? (int)std::max<size_t>(1, std::min<size_t>(S, CHUNK / (np90 * Wd * elem90))) : defer ? S : (int)std::min<size_t>(S, cap90);
#if LF_MPWA_OUT_TRANS64
      // Keep the short-row fallback of tr90::run64. The transition normally sees all S rows.
      const bool otShape = Cm == 64 && (size_t)S * n >= (size_t)h90Min() * h90Min();
      const std::string otPre = (otShape && !defer && !PAIR16 && !RESIDUAL_INTO && !MSA_OT_PRE.empty() &&
                                 !isDeadTransition(MSA_OT_PRE)) ? MSA_OT_PRE : std::string();
#endif
      if (use90_16) mpwa90::runF16(t.msa, ln, t.msaMask, chaiMask, flat, keyMask, headMajor, S, n, Cm, Sc90, pre, defer, update
#if LF_MPWA_OUT_TRANS64
                                   , otPre, &MSA_OT_DONE
#endif
#if LF_B2_VG16_REUSE
                                   , blk90 || SCRATCH_NS || projected ? mpwa90::B2Vg16::Use{} : t.vg0.select(pre, t.pass)
#endif
                                   );
      else          mpwa90::run(t.msa, ln, t.msaMask, chaiMask, flat, keyMask, headMajor, S, n, Cm, Sc90, pre, defer, update
#if LF_MPWA_OUT_TRANS64
                                , otPre, &MSA_OT_DONE
#endif
#if LF_B2_VG8_REUSE
                                , blk90 || SCRATCH_NS || projected ? mpwa90::B2Vg8::Use{} : t.vg8.select(pre, t.pass)
#endif
                                );
      if (shortPair(pairs, C)) releaseScratch({ "msaatt." });
      return false;
    }
  }
  float* w = (std::is_same_v<T, float> || n > 4096) ? scratch<float>("msaatt.w", (size_t)heads * pairs) : nullptr;
  const T* wT; int ldw = n;
  if constexpr (std::is_same_v<T, float>) {
    msaWeightsK<<<(unsigned)(heads * n), (n <= 256 ? 32 : 128), 0, STREAM>>>(flat, keyMask, w, n, heads, 0, headMajor);
    wT = w;
  } else {
    // rows padded to a multiple of 8 halves, and the GEMM's K with them: at a token count that is not one, cuBLAS
    // could only take the GEMM below on its align-1 kernels (261 tokens: 0.27 ms a call, sm75's own kernel)
    ldw = (n + 7) / 8 * 8;
    T* wh = scratch<T>("msaatt.wh", (size_t)heads * n * ldw);
    launchMsaWeightsOut(flat, keyMask, w, n, heads, 0, headMajor, wh, ldw);
    wT = wh;
  }
  int Sc = blocked ? (int)std::max<size_t>(1, std::min<size_t>(S, CHUNK / ((size_t)n * std::max(Wd, Cm)))) : S;
  T* lnBlock = lnBlocked && !cm8Ln ? scratch<T>("msaatt.ln", (size_t)Sc * n * Cm) : nullptr;
  // (the whole step in one kernel - the sum taken on the normed rows, no projected values, gate or gated sums ever written -
  // where the card and the head shape have it: msapwal.cuh, fable-a100 62f3d2f1 / d15b1293)
  const bool fusedAll = LF_PWAL && !cm8 && std::is_same_v<T, half> && !hasW(pre + ".outputProjectionBias") && pwal::has(Cm, heads, d, n);
  // (fused: the gate alone at msaatt.vg's base, no gated; the GEMMs: v then gate in msaatt.vg, and gated)
  T* vg = projected ? reinterpret_cast<T*>(projected->gate) : fusedAll ? nullptr : scratch<T>("msaatt.vg", (size_t)(fused || fused128 || cm8 ? 1 : 2) * Sc * n * Wd);
  T* v = fused || fused128 || cm8 ? nullptr : vg;
  T* gate = fusedAll ? nullptr : fused || fused128 || cm8 ? vg : vg + (size_t)Sc * n * Wd;
  T* vh = projected ? reinterpret_cast<T*>(projected->vh) : fusedAll ? nullptr : scratch<T>("msaatt.vh", (size_t)Sc * ldw * Wd);
  T* oh = projected ? reinterpret_cast<T*>(projected->oh) : fusedAll ? nullptr : scratch<T>("msaatt.oh", (size_t)Sc * n * Wd);
  T* gated = fused || fused128 || cm8 || fusedAll ? nullptr : scratch<T>("msaatt.gated", (size_t)Sc * n * Wd);
  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  std::string wvg = concatColumns(pre + ".vg~stack", 1, {{pre + ".vProjection", Cm * Wd, false},
                                                         {pre + ".gatingQuery", Cm * Wd, false}});
  const void* Wvg; if constexpr (std::is_same_v<T, float>) Wvg = W(wvg); else Wvg = Wh(wvg);
  for (int s0 = 0; s0 < S; s0 += Sc) {
    int sc = std::min(Sc, S - s0); size_t cr = (size_t)sc * n;
    const T* lnc = cm8Ln ? nullptr : lnBlocked ? lnBlock : ln + (size_t)s0 * n * Cm;
    if (lnBlocked && !cm8Ln) {
#if LF_MSA_BF16
      if (t.m16)
        layerNorm2<__nv_bfloat16, T>(reinterpret_cast<const __nv_bfloat16*>(msaRowPtr(t.msa, (size_t)s0 * n * Cm, true)), lnBlock, cr, Cm,
                                     pre + ".actNormScale", pre + ".actNormOffset");
      else
#endif
      layerNorm2<float, T>(t.msa + (size_t)s0 * n * Cm, lnBlock, cr, Cm, pre + ".actNormScale", pre + ".actNormOffset");
    }
    if (fusedAll) {
      if constexpr (std::is_same_v<T, half>) {
        const std::string wo = pre + ".outputProjection";
        if (lenW(wo) != (size_t)Wd * Cm) { fprintf(stderr, "%s has %zu elements, not %d x %d\n", wo.c_str(), lenW(wo), Wd, Cm); lfExit(1); }
        const half* wvg = static_cast<const half*>(Wvg);
        pwal::run(lnc, wT, wvg, wvg + (size_t)Cm * Wd, Wh(wo), msaRowPtr(t.msa, (size_t)s0 * n * Cm, t.m16), sc, n, ldw, d,
                  chaiMask ? t.msaMask + (size_t)s0 * n : nullptr, t.m16);     // (chai-1's values zeroed by the alignment's mask)
      }
      continue;
    }
    if (cm8) {
      if constexpr (std::is_same_v<T, half>) if (!projected) {
        const half* wv = static_cast<const half*>(Wvg);
        if (cm8Ln) msa8cm::runVgToHeadsLn192(msaRowPtr(t.msa, (size_t)s0 * n * Cm, t.m16), W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                             wv, wv + (size_t)Cm * Wd, vh, gate, sc, n, ldw, t.m16);
        else msa8cm::runVgToHeads(lnc, wv, wv + (size_t)Cm * Wd, vh, gate, sc, n, ldw, Cm);
      }
    } else if (fused) {
      if constexpr (std::is_same_v<T, half>) {
        const half* wv = static_cast<const half*>(Wvg);
        if (d == 8) msa8::runVgToHeads<8>(lnc, wv, wv + (size_t)Cm * Wd, vh, gate, sc, n, ldw);
        else if (chaiMask) msa8::runVgToHeads<32, true>(lnc, wv, wv + (size_t)Cm * Wd, vh, gate, sc, n, ldw,
                                                       t.msaMask + (size_t)s0 * n);
        else msa8::runVgToHeads<32>(lnc, wv, wv + (size_t)Cm * Wd, vh, gate, sc, n, ldw);
      }
    } else if (fused128) {
      if constexpr (std::is_same_v<T, half>) {
        const half* wv = static_cast<const half*>(Wvg);
        msa80::runVgToHeads128(lnc, wv, wv + (size_t)Cm * Wd, vh, gate, sc, n, ldw);
      }
    } else {
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, Wd, (int)cr, Cm, &one, Wvg, cudaType<T>(), Wd,
         (long long)Cm * Wd, lnc, cudaType<T>(), Cm, 0, &zero, vg, cudaType<T>(), Wd, (long long)Sc * n * Wd, 2,
         CUBLAS_COMPUTE_32F, std::is_same_v<T, float> && !F32_TF32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      if (chaiMask && std::is_same_v<T, half> && heads == 8 && d == 32 && sc <= 65535 && deepMsaChunk(S, cr)) {
        msaMaskedHeads8K<<<dim3(ldw / 8, sc), 256, 0, STREAM>>>((const uint4*)v, t.msaMask + (size_t)s0 * n,
                                                              (uint4*)vh, sc, n, ldw);
      } else {
        if (chaiMask) scaleRows<T>(v, t.msaMask + (size_t)s0 * n, cr, Wd);
        msaVToHeads<T>(v, vh, sc, n, heads, d, ldw);
      }
    }
    // per head: O_h (n x sc*d) = W_h (n x n) V_h (n x sc*d); col-major O^T = V^T W^T
    // (K = ldw: the weights' padded columns and the values' padded rows are zero)
    bool lt = false;
    if constexpr (std::is_same_v<T, half>) lt = pwaWeightedSum(vh, wT, oh, sc * d, n, ldw, heads, d);
    if (!lt)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, sc * d, n, ldw, &one, vh, cudaType<T>(), sc * d,
         (size_t)ldw * sc * d, wT, cudaType<T>(), ldw, (size_t)n * ldw, &zero, oh, cudaType<T>(), sc * d, (size_t)n * sc * d, heads,
         CUBLAS_COMPUTE_32F, algo));
    if (cm8) {
      if constexpr (std::is_same_v<T, half>) {
        // (one chunk and the transition next: both in one kernel, the f32 rows between them kept on chip - msaBlock skips its call)
        const std::string tp = MSA_OT_PRE;
#if LF_MSA_OUT_GLU90 && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT
        if (Cm == 192) {
          if (tp.empty()) glu90::msaRoute192(n, S, sc, "no-transition");
          else if (sc != S) glu90::msaRoute192(n, S, sc, "chunked");
          else if (hasW(pre + ".outputProjectionBias")) glu90::msaRoute192(n, S, sc, "output-bias");
          else if (glu90::tryMsaOut192(oh, gate, Wh(pre + ".outputProjection"), t.msa, n, S, tp)) {
            MSA_OT_DONE = true;
            continue;
          }
        }
#endif
        if (Cm == 64 && hopperKernels() && !tp.empty() && sc == S && hasW(tp + ".transition1") &&
            tr90::runMsaOutTrans64(oh, gate, Wh(pre + ".outputProjection"), t.msa, S, n, W(tp + ".inputLayerNormScale"),
                                   W(tp + ".inputLayerNormOffset"), Wh(tp + ".transition1"), Wh(tp + ".transition2")))
          MSA_OT_DONE = true;
        else
          msa8cm::runFromHeadsOut(oh, gate, Wh(pre + ".outputProjection"), msaRowPtr(t.msa, (size_t)s0 * n * Cm, t.m16), sc, n, Cm, t.m16);
      }
      continue;
    }
    if (fused) {
      if constexpr (std::is_same_v<T, half>) {
        if (d == 8) msa8::runFromHeadsOut<8>(oh, gate, Wh(pre + ".outputProjection"), msaRowPtr(t.msa, (size_t)s0 * n * Cm, t.m16), sc, n, t.m16);
        else msa8::runFromHeadsOut<32>(oh, gate, Wh(pre + ".outputProjection"), msaRowPtr(t.msa, (size_t)s0 * n * Cm, t.m16), sc, n, t.m16);
      }
      continue;
    }
    if (fused128) {
      if constexpr (std::is_same_v<T, half>) {
        msa80::runFromHeadsOut128(oh, gate, Wh(pre + ".outputProjection"), msaRowPtr(t.msa, (size_t)s0 * n * Cm, t.m16), sc, n, t.m16);
      }
      continue;
    }
    msaFromHeads<T>(oh, gate, gated, sc, n, heads, d);
#if LF_MSA_BF16
    if (t.m16) {
      Pair16Scope p16Scope(true);
      linearIntoPairRows<T>(gated, t.msa, (size_t)s0 * n, cr, Wd, Cm, pre + ".outputProjection", "msaatt.outtmp");
    } else
#endif
    linear<T, float>(gated, t.msa + (size_t)s0 * n * Cm, cr, Wd, Cm, pre + ".outputProjection", false, 1.f);
  }
  // (on a card short of room its pair-sized buffers go now, before the block's pair track allocates)
  if (shortPair(pairs, C)) { releaseScratch({ "msaatt." }); return false; }
  return !lnGiven && !lnBlocked && !defer;
}
#else
;
#endif

// Precompute opm.ln on update-first wide-MSA blocks (Cm=128/192, e.g. OpenDDE) so outerProductMean
// reaches Hopper FP8 gopm8::runPlain8 + opmP8 (instead of falling back to FP16 cuBLAS + opmOut90K<C,false>).
#ifndef LF_OPM8_UPDFIRST
#define LF_OPM8_UPDFIRST 1
#endif

template <class T>
void msaBlock(Trunk& t, int k, bool last) {
  std::string B = "trunk.msaBlocks." + std::to_string(k);
  const size_t pairRoom = shortPair((size_t)t.n * t.n, t.C) ? 0 : DEEP_MSA_FLOOR;
  LEVER_FLOOR += pairRoom;     // (until the pair's updates)
  if (M.flag("trunk.dialect.groupedOuterProduct")) {
    // chai-1 (modules.py): z += grouped OPM(m); m += attention(m, z) + transition(m), both off the same m; then the pair track in two
    // parallel stages - z += triOut(z) + triIn(z) + transition(z), then z += attnStart(z) + attnEnd(z)
    if (shortPair((size_t)t.n * t.n, t.C)) releaseScratch({ "tri.", "grid.", "mpfa.", "ri.", "tr." });     // (the last block's: its levers took this room)
#if defined(LF_TRIATTN_CROSSQK_SM80) && LF_TRIATTN_CROSSQK_SM80
    if (shortPair((size_t)t.n * t.n, t.C)) releaseScratch({ "crossqk." });
#endif
    groupedOuterProduct(t, B + ".outerProductMean", std::is_same_v<T, half>); stage("msa.opm");
    // (short of room, each module's scratch given back once it is done, as the other stacks' are: held, the grouped
    // outer product's five 0.42 GB rows sat beside the pair updates' and chai-1 ran out in its triangle at 1,600 tokens
    // under a T4's 15 GB, 97% of its line - 2026-12-01)
    const bool shortHere = shortPair((size_t)t.n * t.n, t.C);
    if (shortHere) releaseScratch({ "gopm." });
    // (the last block's MSA update is read by nothing: the stack returns the pair, and the next pass embeds a fresh MSA -
    // the H100A agent's 455ab5b)
    if (!last) { msaAttention<T>(t, B + ".msaAttention1", B + ".msaTransition"); stage("msa.attention+transition"); }
    if (shortHere) releaseScratch({ "msaatt." });
    LEVER_FLOOR -= pairRoom;
    PAIR16 = t.p16;
    bool didFastMsa = false;
#if LF_CHAI1_PARFAST_MSA
    if constexpr (std::is_same_v<T, half>) {
      const size_t pairs = (size_t)t.n * t.n;
      if (M.flag("trunk.dialect.parallelPairformer") && !(t.divide && fp8TriHopper()) && !sharded(t) && PAIR16 && t.C == tri90::CZ && !TIGHT_STACK && !shortPair(pairs, t.C) &&
          t.n >= FUSED_WIDE_MIN_TOKENS && (fp8TriHopper() || hopperTriangle16(t.n)) &&
          tri90::use(t.n) && fitsSmem(wideTriFitsSmem(t.C)) && tri90::smCount() >= 114) {
        float* dst = scratch<float>("par.base", pairs * t.C / 2);
        const int np = (fp8TriHopper() || t.n > 320) ? trianglePlaneSize(t.n, t.C) : ((t.n + 15) & ~15);
        const std::string trPre = B + ".pairTransition";
        bool didDualTriTrans = false;
        if (fp8TriHopper()) {
          const bool canFuseTr = t.n >= h90Min() && lenW(trPre + ".transition1") == (size_t)2 * 512 * t.C &&
                                 !lastTrunkTransition(trPre);
          didDualTriTrans = triangle256Dual(t.pair, t.pairMask, t.n, np, B + ".triangleMultiplicationOutgoing",
                                            B + ".triangleMultiplicationIncoming", dst, canFuseTr ? trPre : "");
        } else {
          const bool canFuseTr = t.n >= h90Min() && lenW(trPre + ".transition1") == (size_t)2 * 512 * t.C;
          didDualTriTrans = triangle256DualBf16(t.pair, t.pairMask, t.n, np, B + ".triangleMultiplicationOutgoing",
                                                B + ".triangleMultiplicationIncoming", t.divide ? 1.f / t.n : 1.f,
                                                dst, canFuseTr ? trPre : "");
        }
        if (!didDualTriTrans) {
          RESIDUAL_INTO = dst;
          RESIDUAL_UNTRANSPOSED = false;
          runPairUpdate<T>(PairUpdate::Transition, t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
          RESIDUAL_INTO = nullptr;
        }
        CK(cudaMemcpyAsync(t.pair, dst, pairs * t.C * 2, cudaMemcpyDeviceToDevice, STREAM));
        RESIDUAL_INTO = t.pair;
        if (!gridAttentionJoined256(dst, t.pair, t.pairMask, t.n, t.C, B + ".pairAttention1", B + ".pairAttention2", t.swap)) {
          for (auto u : {PairUpdate::GridRow, PairUpdate::GridCol}) {
            RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
            runPairUpdate<T>(u, dst, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
          }
        }
        RESIDUAL_UNTRANSPOSED = false;
        RESIDUAL_INTO = nullptr;
        didFastMsa = true;
      }
    }
#endif
    if (!didFastMsa) {
      parallelPairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4,
                             { PairUpdate::TriOut, PairUpdate::TriIn, PairUpdate::Transition });
      parallelPairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4, { PairUpdate::GridRow, PairUpdate::GridCol });
    }
    PAIR16 = false;
    return;
  }
  // the outer product off the pre-update MSA (AF3), or off the updated one (OpenDDE, boltz2)
  bool updateFirst = M.flag("trunk.dialect.msaUpdateBeforeOuterProduct");
  T *lnOpm = nullptr, *lnAtt = nullptr, *lnAttFuse = nullptr;
  msa192::Projected projected{};
  // (the outer product's and the attention's LayerNorms in one pass where both fit whole, at the most rows a pass reads;
  // on the last MSA block msaAttention does not run, so skip computing lnAtt: in FP8 let gopm8::inK8 fuse LN in-register,
  // in 16-bit fuse msa -> (lnAtt [if !last], L, R) in gopm8::inK16Dual, eliminating the lnOpm HBM round-trip.)
  static const int msaLastLnOpt = 1;
  const opm0::Plan hoist = opm0::plan<T>(t, k, updateFirst);
  if (hoist.replay) {
    opm0::replay(t); stage("msa.opm");
    lnAtt = t.opm0LnHave ? reinterpret_cast<T*>(t.opm0Ln) : nullptr;
  }
  if (!hoist.replay && !updateFirst && !sharded(t) && !shortPair((size_t)t.n * t.n, t.C)
      && roomFor(2 * (size_t)t.Smax * t.n * t.Cm * sizeof(T), {"opm.ln", "msaatt.ln"})) {
    size_t rows = (size_t)t.S * t.n;
    bool opm8FuseLast = false;
    bool opm16Fuse = false, opm8Dual = false, opm8NoDual = false;
    bool opm16WideDual = false, opm16WideSingle = false;
    if constexpr (std::is_same_v<T, half>) {
      const bool opm8On = fp8TriHopper() || (LF_OPM8_SM89 && ccOf() == 89 && fp8Tensor() && lfmath::allowApprox());
      static const bool opm16FuseOn = true;
      const int Oopm = (int)M.meta(B + ".outerProductMean.outerChannels", 32);
      const bool hasProjBias = hasW(B + ".outerProductMean.leftProjectionBias")
                            || hasW(B + ".outerProductMean.rightProjectionBias");
      const bool noBias = !hasProjBias;
      const bool biasFusedShape = hasProjBias && hopperKernels() && t.Cm == 64
#if LF_OPM_FUSED90_WIDE
                               && t.C == 128  // The wide experiment does not take biased inputs.
#endif
                               && opmFused90::canRunShape(t.p16, t.n, t.S, t.Cm, Oopm, t.C, false, sharded(t));
      const bool biasFused8 = biasFusedShape && (LF_OPM90_BIAS >= 2);
      const bool biasFused16 = biasFusedShape && (LF_OPM90_BIAS >= 1);
      const bool willOpm8 = opm8On && t.S > OPM_SHALLOW && (noBias || biasFused8) && gopm8::hasPlain8(t.Cm, Oopm, false);
      opm8FuseLast = last && msaLastLnOpt && willOpm8;
      opm16Fuse = (hopperKernels() || opmin::on8(t.Cm, Oopm)) && (!t.m16 || opmin::on8(t.Cm, Oopm)) && opm16FuseOn && !willOpm8 && (noBias || biasFused16) && gopm8::hasPlain(t.Cm, Oopm);
      opm8Dual = !last && willOpm8 && gopm8::hasDual8(t.Cm, 128);
      static const int msa8Env = 3;
      const bool willMsa8Ln = !last && t.Cm == 192 && !M.flag("trunk.dialect.chaiMsaFeatures") && ccMajor() >= 8 &&
                              (msa8Env & 2) != 0 && (int)M.meta(B + ".msaAttention1.heads", 0) == 8 &&
                              (int)M.meta(B + ".msaAttention1.dimension", 0) == 8;
      opm8NoDual = willOpm8 && !opm8Dual && willMsa8Ln;
      // (not where the 8-bit product runs on the normalised rows it is given: 128 and 192 channels with FP8, Protenix-2 and Mol-1)
      const bool given8 = opm8On && t.S > OPM_SHALLOW && noBias && gopm8::hasPlain8(t.Cm, Oopm, true);
      const bool opm16Wide = !willOpm8 && !given8 && !opm16Fuse && noBias &&
                             msa80::canOpmInWide(t.Cm, Oopm);
      const bool wideMsa8Ln = willMsa8Ln && !hasW(B + ".msaAttention1.outputProjectionBias") &&
                              fitsSmem(msa8cm::smemVg<192, true>()) && fitsSmem(msa8cm::smemOut<192>());
      opm16WideDual = opm16Wide && !last && !wideMsa8Ln;
      opm16WideSingle = opm16Wide && (last || wideMsa8Ln);
    }
    if (opm16Fuse || opm8Dual || opm16WideDual) {
      if (!last) {
        lnAtt = scratch<T>("msaatt.ln", rows * t.Cm);
        lnAttFuse = lnAtt;
      }
#if LF_MSA_OPM_VG90 && defined(LF_AF3_MAIN_TU) && !LF_E8_SAT
    } else if (std::is_same_v<T, half> && !last && !hoist.keep && msa192::project(t, B, projected)) {
      // All four projections are ready. Neither normalized plane is needed.
#endif
    } else if (!opm8FuseLast && !opm8NoDual && !opm16WideSingle) {
      lnOpm = scratch<T>("opm.ln", rows * t.Cm);
      if (last && msaLastLnOpt) {
#if LF_MSA_BF16
        if (t.m16)
          layerNorm2<__nv_bfloat16, T>(reinterpret_cast<const __nv_bfloat16*>(t.msa), lnOpm, rows, t.Cm,
                                       B + ".outerProductMean.layerNormInputScale", B + ".outerProductMean.layerNormInputOffset");
        else
#endif
        layerNorm2<float, T>(t.msa, lnOpm, rows, t.Cm,
                             B + ".outerProductMean.layerNormInputScale", B + ".outerProductMean.layerNormInputOffset");
      } else {
        lnAtt = scratch<T>("msaatt.ln", rows * t.Cm);
        bool doneDual = false;
#if LF_MSA_BF16
        if constexpr (std::is_same_v<T, half>) {
          if (t.m16) {
            layerNormDual2<__nv_bfloat16, half>(reinterpret_cast<const __nv_bfloat16*>(t.msa), lnOpm, lnAtt, rows, t.Cm,
                                                B + ".outerProductMean.layerNormInputScale", B + ".outerProductMean.layerNormInputOffset",
                                                B + ".msaAttention1.actNormScale", B + ".msaAttention1.actNormOffset");
            doneDual = true;
          }
        }
#endif
        if (!doneDual)
        layerNormDual2<float, T>(t.msa, lnOpm, lnAtt, rows, t.Cm,
                                 B + ".outerProductMean.layerNormInputScale", B + ".outerProductMean.layerNormInputOffset",
                                 B + ".msaAttention1.actNormScale", B + ".msaAttention1.actNormOffset");
      }
    }
  }
  if (!updateFirst && !hoist.replay) {
    if (hoist.keep) opm0::begin(t);
    outerProductMean<T>(t, B + ".outerProductMean", lnOpm, lnAttFuse,
                        lnAttFuse ? (B + ".msaAttention1.actNormScale") : "",
                        lnAttFuse ? (B + ".msaAttention1.actNormOffset") : "", hoist.keep, false, projected.lr8);
    if (hoist.keep) opm0::done<T>(t, hoist.sig, last ? nullptr : lnAtt);
    if (shortPair((size_t)t.n * t.n, t.C) && (sharded(t) || t.Smax > 1024)) {
      releaseScratch({ "opm."
#if LF_OPM_HAD64_I8
                       , opmhad64_i8::workKey
#endif
                     });
      t.opmNormPass = -1;
    }
    stage("msa.opm");
  }
  // Preserve the outer product's input and normalization path. In
  // update-first models the last outer product still reads the update.
  bool msaLnFree = false;
  if (!last || updateFirst) {
    MSA_OT_PRE = ((t.Cm == 64 || (LF_MSA_OUT_GLU90 && t.Cm == 192)) && !sharded(t)) ? B + ".msaTransition" : std::string(); MSA_OT_DONE = false;
    msaLnFree = msaAttention<T>(t, B + ".msaAttention1", "", lnAtt, projected.lr8 ? &projected : nullptr); stage("msa.attention");
    MSA_OT_PRE.clear();
    if (!MSA_OT_DONE) {
      Pair16Scope p16Scope(t.m16);
      transition<T>(t.msa, (size_t)t.S * t.n, t.Cm, 4, B + ".msaTransition", nullptr,
                    t.Smax > 1024 ? NEVER_WHOLE : (size_t)t.Smax * t.n);
    } stage("msa.transition");   // (deep: chunks, msaAttention)
    MSA_OT_DONE = false;
  }
  if (updateFirst) {
    T* lnUpd = nullptr;
    if constexpr (std::is_same_v<T, half>) {
      if (LF_OPM8_UPDFIRST && !sharded(t) && !shortPair((size_t)t.n * t.n, t.C)
          && (t.Cm == 128 || t.Cm == 192) && t.S > OPM_SHALLOW) {
        const std::string opmPre = B + ".outerProductMean";
        const int Oopm = (int)M.meta(opmPre + ".outerChannels", 32);
        const bool opm8On = fp8TriHopper() || (LF_OPM8_SM89 && ccOf() == 89 && fp8Tensor() && lfmath::allowApprox());
        const bool noBias = !hasW(opmPre + ".leftProjectionBias") && !hasW(opmPre + ".rightProjectionBias");
        const int Sp8Max = (t.Smax + 63) & ~63;
        const size_t perPlan = (size_t)t.n * Oopm * Oopm;
        const size_t biPlan = std::max<size_t>(1, std::min<size_t>((size_t)t.n, (size_t)CHUNK / perPlan));
        const size_t contractBytes = 2 * biPlan * perPlan * sizeof(T) + biPlan * (size_t)t.n * t.C * sizeof(float);
        const size_t need = (size_t)t.Smax * t.n * t.Cm * sizeof(T) + (size_t)2 * t.n * Oopm * Sp8Max + contractBytes;
        if (opm8On && noBias && gopm8::hasPlain8(t.Cm, Oopm, true)
            && roomFor(need, {"opm.ln", "opm.lr8", "opm.Pt"})) {
          const size_t rows = (size_t)t.S * t.n;
          lnUpd = scratch<T>("opm.ln", rows * t.Cm);
#if LF_MSA_BF16
          if (t.m16)
            layerNorm2<__nv_bfloat16, T>(reinterpret_cast<const __nv_bfloat16*>(t.msa), lnUpd, rows, t.Cm,
                                         opmPre + ".layerNormInputScale", opmPre + ".layerNormInputOffset");
          else
#endif
          layerNorm2<float, T>(t.msa, lnUpd, rows, t.Cm,
                               opmPre + ".layerNormInputScale", opmPre + ".layerNormInputOffset");
        }
      }
    }
    outerProductMean<T>(t, B + ".outerProductMean", lnUpd, nullptr, "", "", false, msaLnFree);
    stage("msa.opm");
  }
  LEVER_FLOOR -= pairRoom;
  PAIR16 = t.p16;
  // (short of room, sharded or deep single-GPU MSA: the MSA side's scratch given back before the pair's updates - held
  // into the triangle it was 3.7 GB of a simulated rank of 4's out-of-memory at 12,350 tokens; narrow to Smax > 1024 on
  // single GPU so shallow short-of-room folds pay no extra sync)
  if (shortPair((size_t)t.n * t.n, t.C) && (sharded(t) || t.Smax > 1024)) {
    releaseScratch({ "msaatt.", "opm."
#if LF_OPM_HAD64_I8
                     , opmhad64_i8::workKey
#endif
                   });
    t.opmNormPass = -1;
  }
  if (sharded(t)) sh::pairUpdates<T>(*t.zS, t.zTS, "sh.zT", t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
  else pairUpdates<T>(t.pair, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4, shortPair((size_t)t.n * t.n, t.C));
  PAIR16 = false;
}

// ---------------------------------------------------------------- pairformer single track
__global__ void logitsLayoutK(const float* flat, float* out, size_t pairs, int heads)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < pairs * heads) out[t] = flat[(t % pairs) * heads + t / pairs];
}
#else
;
#endif

template <class T, int MAX_K = 8>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__global__ void __launch_bounds__(256, MAX_K <= 4 ? 8 : MAX_K <= 8 ? 6 : 3)
#else
__global__ void __launch_bounds__(256, MAX_K <= 4 ? 8 : MAX_K <= 8 ? 6 : 4)
#endif
singleSoftmaxWarpK(const float* __restrict__ logits, const float* __restrict__ pairLogits,
                   const float* __restrict__ seqMask, T* __restrict__ P,
                   size_t totalRows, int n, float scale, int ld = 0, size_t plStride = 0)
#if LF_OWN(3)
{
  if (!ld) ld = n;
  size_t rowId = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (rowId >= totalRows) return;
  int lane = threadIdx.x & 31;
  const float* L = logits + rowId * ld;
  const float* B = plStride ? (pairLogits + (rowId / n) * plStride + (rowId % n) * n) : (pairLogits + rowId * n);
  float rv[MAX_K];
  float mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    float v = j < n ? __ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f) : -INFINITY;
    rv[k] = v;
    mx = fmaxf(mx, v);
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    float e = j < n ? expf(rv[k] - mx) : 0.f;
    rv[k] = e;
    sum += e;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float inv = 1.f / sum;
  T* Pr = P + rowId * ld;
#pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    if (j < ld) Pr[j] = fromF<T>(rv[k] * inv);
  }
}
#else
;
#endif

template <class T, int K = 0>
__global__ void __launch_bounds__(128, 16)
singleSoftmaxK(const float* __restrict__ logits, const float* __restrict__ pairLogits,
               const float* __restrict__ seqMask, T* __restrict__ P,
               int n, float scale, int ld = 0, size_t plStride = 0)
#if LF_OWN(3)
{
  // ld: the logits' and P's row stride (0: n), P's columns from n to ld written zero
  if (!ld) ld = n;
  size_t rowId = blockIdx.x;
  const float* L = logits + rowId * ld;
  const float* B = plStride ? (pairLogits + (rowId / n) * plStride + (rowId % n) * n) : (pairLogits + rowId * n);
  extern __shared__ float srow[];
  __shared__ float red[8];
  int tx = threadIdx.x;
  // For bounded rows, keep the full softmax in registers across the
  // two CTA reductions. Preserve the 128-lane reduction tree.
  if constexpr (K) {
    float rv[K];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int j = tx + k * 128;
      if (k < K - 1 || j < n) {
        float v = __ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f);
        rv[k] = v;
        mx = fmaxf(mx, v);
      }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    if ((tx & 31) == 0) red[tx >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int j = tx + k * 128;
      if (k < K - 1 || j < n) {
        float e = expf(rv[k] - mx);
        rv[k] = e;
        sum += e;
      }
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    if ((tx & 31) == 0) red[4 + (tx >> 5)] = sum;
    __syncthreads();
    float inv = 1.f / ((red[4] + red[6]) + (red[5] + red[7]));
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int j = tx + k * 128;
      if (k < K - 1 || j < ld) P[rowId * ld + j] = (k < K - 1 || j < n) ? fromF<T>(rv[k] * inv) : fromF<T>(0.f);
    }
    return;
  }
  float mx = -INFINITY;
  if (n <= 4096) {
    for (int j = tx; j < n; j += 128) {
      float v = __ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f);
      srow[j] = v;
      mx = fmaxf(mx, v);
    }
  } else {
    for (int j = tx; j < n; j += 128) mx = fmaxf(mx, __ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f));
  }
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  if ((tx & 31) == 0) red[tx >> 5] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(red[0], red[2]), fmaxf(red[1], red[3]));
  float sum = 0;
  if (n <= 4096) {
    for (int j = tx; j < n; j += 128) {
      float e = expf(srow[j] - mx);
      srow[j] = e;
      sum += e;
    }
  } else {
    for (int j = tx; j < n; j += 128) sum += expf(__ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f) - mx);
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  if ((tx & 31) == 0) red[4 + (tx >> 5)] = sum;
  __syncthreads();
  float inv = 1.f / ((red[4] + red[6]) + (red[5] + red[7]));
  if (n <= 4096) {
    for (int j = tx; j < ld; j += 128)
      P[rowId * ld + j] = j < n ? fromF<T>(srow[j] * inv) : fromF<T>(0.f);
  } else {
    for (int j = tx; j < ld; j += 128)
      P[rowId * ld + j] = j < n ? fromF<T>(expf(__ldg(L + j) * scale + __ldg(B + j) + 1e9f * (__ldg(seqMask + j) - 1.f) - mx) * inv) : fromF<T>(0.f);
  }
}
#else
;
#endif
template <class T>
inline void launchSingleSoftmax(const float* logits, const float* pairLogits, const float* seqMask, T* P,
                                size_t totalRows, int n, float scale, int ld = 0, size_t plStride = 0) {
  int maxCol = ld ? ld : n;
  unsigned g = (unsigned)((totalRows + 7) / 8);
  if (maxCol <= 96)
    singleSoftmaxWarpK<T, 3><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (maxCol <= 128)
    singleSoftmaxWarpK<T, 4><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (maxCol <= 256)
    singleSoftmaxWarpK<T, 8><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (maxCol <= 384)
    singleSoftmaxWarpK<T, 12><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (maxCol <= 512)
    singleSoftmaxWarpK<T, 16><<<g, 256, 0, STREAM>>>(logits, pairLogits, seqMask, P, totalRows, n, scale, ld, plStride);
  else if (n > 512 && maxCol <= 1408 && (n - 1) / 128 == (maxCol - 1) / 128) {
    auto launch = [&](auto width) {
      singleSoftmaxK<T, decltype(width)::value><<<(unsigned)totalRows, 128, 0, STREAM>>>(logits, pairLogits, seqMask, P, n, scale, ld, plStride);
    };
    switch ((n - 1) / 128) {
      case 4: launch(std::integral_constant<int, 5>{}); break;
      case 5: launch(std::integral_constant<int, 6>{}); break;
      case 6: launch(std::integral_constant<int, 7>{}); break;
      case 7: launch(std::integral_constant<int, 8>{}); break;
      case 8: launch(std::integral_constant<int, 9>{}); break;
      case 9: launch(std::integral_constant<int, 10>{}); break;
      case 10: launch(std::integral_constant<int, 11>{}); break;
    }
  } else
    singleSoftmaxK<T><<<(unsigned)totalRows, 128, (n <= 4096 ? n * sizeof(float) : 0), STREAM>>>(logits, pairLogits, seqMask, P, n, scale, ld, plStride);
}
template <class T>
__global__ void addQBiasK(T* qkvg, const float* b, int n, int Wd, int ldn = 0)
#if LF_OWN(0)
{
  if constexpr (std::is_same_v<T, half>) {
    if ((Wd & 7) == 0) {
      const unsigned Wd8 = (unsigned)Wd >> 3, nq = (unsigned)n * Wd8;
      const unsigned pad8 = ldn > n ? (unsigned)(ldn - n) * 4 * Wd8 : 0;
      const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
      if (idx >= nq) {
        if (idx < nq + pad8) *reinterpret_cast<uint4*>(qkvg + (size_t)n * 4 * Wd + ((size_t)(idx - nq) << 3)) = make_uint4(0, 0, 0, 0);
        return;
      }
      const unsigned i = idx / Wd8, c = (idx - i * Wd8) << 3;
      uint4 qv = *reinterpret_cast<const uint4*>(qkvg + ((size_t)i * 4 * Wd + c));
      float4 b0 = *reinterpret_cast<const float4*>(b + c), b1 = *reinterpret_cast<const float4*>(b + c + 4);
      half2* q2 = reinterpret_cast<half2*>(&qv);
      float2 x0 = __half22float2(q2[0]), x1 = __half22float2(q2[1]), x2 = __half22float2(q2[2]), x3 = __half22float2(q2[3]);
      q2[0] = __floats2half2_rn(x0.x + b0.x, x0.y + b0.y);
      q2[1] = __floats2half2_rn(x1.x + b0.z, x1.y + b0.w);
      q2[2] = __floats2half2_rn(x2.x + b1.x, x2.y + b1.y);
      q2[3] = __floats2half2_rn(x3.x + b1.z, x3.y + b1.w);
      *reinterpret_cast<uint4*>(qkvg + ((size_t)i * 4 * Wd + c)) = qv;
      return;
    }
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t i = t / Wd; int c = (int)(t % Wd);
  qkvg[i * 4 * Wd + c] = fromF<T>(toF(qkvg[i * 4 * Wd + c]) + b[c]);
}
#else
;
#endif
#include "stattn.cuh"
template <class T>
__global__ void gateK(T* o, const T* qkvg, int n, int Wd, float gateBias = 0.f)
#if LF_OWN(0)
{
  if constexpr (std::is_same_v<T, half>) {
    if ((Wd & 7) == 0) {
      const unsigned Wd8 = (unsigned)Wd >> 3, idx = blockIdx.x * blockDim.x + threadIdx.x;
      if (idx >= (unsigned)n * Wd8) return;
      const unsigned i = idx / Wd8, c = (idx - i * Wd8) << 3;
      uint4 ov = reinterpret_cast<const uint4*>(o)[idx];
      uint4 gv = *reinterpret_cast<const uint4*>(qkvg + ((size_t)i * 4 * Wd + 3 * Wd + c));
      half2* o2 = reinterpret_cast<half2*>(&ov);
      const half2* g2 = reinterpret_cast<const half2*>(&gv);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = __half22float2(o2[k]), g = __half22float2(g2[k]);
        o2[k] = __floats2half2_rn(x.x * sigmH(g.x + gateBias), x.y * sigmH(g.y + gateBias));
      }
      reinterpret_cast<uint4*>(o)[idx] = ov;
      return;
    }
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * Wd) return;
  size_t i = t / Wd; int c = (int)(t % Wd);
  o[t] = fromF<T>(toF(o[t]) * sigm(toF(qkvg[i * 4 * Wd + 3 * Wd + c]) + gateBias));
}
#else
;
#endif
// (opus 9c2805c: the single track's attention in one kernel - query bias, Q K^T, pair logits + mask, online softmax, P V and gate.
// A block is one head's 16 queries; warps split 64-key tiles with K/V resident in SMEM, ldmatrix.x2.trans for V, SMEM warp merge. AF3_ST_FUSED=0 off)
__device__ __forceinline__ void stMma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void stLdsmT2(uint32_t& b0, uint32_t& b1, const half* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ uint32_t stPack(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}
template <int D, bool STREAM_KV = false>
__global__ void __launch_bounds__(STREAM_KV ? 128 : 256, STREAM_KV ? 5 : 1) singleAttnFusedK(const half* __restrict__ qkvg, const float* __restrict__ qBias,
    const float* __restrict__ pl, size_t plHead, const float* __restrict__ seqMask, half* __restrict__ o,
    int n, int heads, float scale, float gateBias)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int KS = D;
  const int Wd = heads * D, ld = 4 * Wd, h = blockIdx.y, NW = blockDim.x >> 5;
  const int NP = (n + 63) & ~63;
  extern __shared__ __align__(16) uint8_t stSm[];
  const int span = STREAM_KV ? 64 : NP;
  half* Ks = reinterpret_cast<half*>(stSm) + (STREAM_KV ? (size_t)(threadIdx.x >> 5) * 128 * KS : 0);
  half* Vs = Ks + (size_t)span * KS;
  float* Mw = reinterpret_cast<float*>(stSm + (size_t)(STREAM_KV ? NW * 64 : NP) * 2 * KS * sizeof(half));
  float* Lw = Mw + NW * 16;
  float* Aw = Lw + NW * 16;
  auto loadTile = [&](int start, int idx) {
    const int row = idx / (D / 8), j = start + row, c = (idx % (D / 8)) * 8;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < n) {
      kv = *reinterpret_cast<const uint4*>(qkvg + (size_t)j * ld + Wd + h * D + c);
      vv = *reinterpret_cast<const uint4*>(qkvg + (size_t)j * ld + 2 * Wd + h * D + c);
    }
    *reinterpret_cast<uint4*>(Ks + (size_t)row * KS + c) = kv;
    *reinterpret_cast<uint4*>(Vs + (size_t)row * KS + c) = vv;
  };
  if constexpr (!STREAM_KV) {
    for (int idx = threadIdx.x; idx < NP * (D / 8); idx += blockDim.x) loadTile(0, idx);
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int i0 = blockIdx.x * 16, r0 = i0 + g, r1 = i0 + g + 8;
  auto qp = [&](int r, int c) -> uint32_t {
    if (r >= n || c >= D) return 0u;
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(qkvg + (size_t)r * ld + h * D + c));
    return stPack(f.x + __ldg(qBias + h * D + c), f.y + __ldg(qBias + h * D + c + 1));
  };
  uint32_t qa[2][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int c = ks * 16 + 2 * t;
    qa[ks][0] = qp(r0, c); qa[ks][1] = qp(r1, c); qa[ks][2] = qp(r0, c + 8); qa[ks][3] = qp(r1, c + 8);
  }
  const float* pl0 = pl + (size_t)h * plHead + (size_t)min(r0, n - 1) * n;
  const float* pl1 = pl + (size_t)h * plHead + (size_t)min(r1, n - 1) * n;
  if constexpr (!STREAM_KV) __syncthreads();
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float acc[D / 8][4];
#pragma unroll
  for (int dt = 0; dt < D / 8; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.f;
  for (int kt = warp * 64; kt < NP; kt += NW * 64) {
    if constexpr (STREAM_KV) {
      __syncwarp();
      for (int idx = lane; idx < 64 * (D / 8); idx += 32) loadTile(kt, idx);
      __syncwarp();
    }
    const int base = STREAM_KV ? 0 : kt;
    float bz[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kt + nt * 8 + 2 * t + e;
        if (j < n) {
          const float mk = seqMask ? 1e9f * (__ldg(seqMask + j) - 1.f) : 0.f;
          bz[nt][e] = __ldg(pl0 + j) + mk; bz[nt][2 + e] = __ldg(pl1 + j) + mk;
        } else {
          bz[nt][e] = bz[nt][2 + e] = -INFINITY;
        }
      }
    }
    float S[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.f;
      const half* kr = Ks + (size_t)(base + nt * 8 + g) * KS;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c = ks * 16 + 2 * t;
        if (ks * 16 >= D) { continue; }
        const uint32_t b0 = c < D ? *reinterpret_cast<const uint32_t*>(kr + c) : 0u;
        const uint32_t b1 = c + 8 < D ? *reinterpret_cast<const uint32_t*>(kr + c + 8) : 0u;
        stMma(S[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
      }
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        S[nt][e] = bz[nt][e] == -INFINITY ? -INFINITY : S[nt][e] * scale + bz[nt][e];
        S[nt][2 + e] = bz[nt][2 + e] == -INFINITY ? -INFINITY : S[nt][2 + e] * scale + bz[nt][2 + e];
        mx0 = fmaxf(mx0, S[nt][e]); mx1 = fmaxf(mx1, S[nt][2 + e]);
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
    const float c0 = expf(m0 - mx0), c1 = expf(m1 - mx1);
    m0 = mx0; m1 = mx1; l0 *= c0; l1 *= c1;
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) { acc[dt][0] *= c0; acc[dt][1] *= c0; acc[dt][2] *= c1; acc[dt][3] *= c1; }
    uint32_t pa[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float e0 = expf(S[nt][0] - m0), e1 = expf(S[nt][1] - m0), e2 = expf(S[nt][2] - m1), e3 = expf(S[nt][3] - m1);
      l0 += e0 + e1; l1 += e2 + e3;
      pa[nt][0] = stPack(e0, e1); pa[nt][1] = stPack(e2, e3);
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) {
        uint32_t b0, b1;
        stLdsmT2(b0, b1, Vs + (size_t)(base + kk * 16 + (lane & 15)) * KS + dt * 8);
        stMma(acc[dt], pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0, b1);
      }
    }
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  if (t == 0) { Mw[warp * 16 + g] = m0; Mw[warp * 16 + g + 8] = m1; Lw[warp * 16 + g] = l0; Lw[warp * 16 + g + 8] = l1; }
#pragma unroll
  for (int dt = 0; dt < D / 8; ++dt) {
    const int c = dt * 8 + 2 * t;
    Aw[(warp * 16 + g) * D + c] = acc[dt][0]; Aw[(warp * 16 + g) * D + c + 1] = acc[dt][1];
    Aw[(warp * 16 + g + 8) * D + c] = acc[dt][2]; Aw[(warp * 16 + g + 8) * D + c + 1] = acc[dt][3];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 16 * (D / 2); idx += blockDim.x) {
    const int rr = idx / (D / 2), c = (idx % (D / 2)) * 2, r = i0 + rr;
    if (r >= n) continue;
    float M = -INFINITY;
    for (int w = 0; w < NW; ++w) M = fmaxf(M, Mw[w * 16 + rr]);
    float L = 0.f, a0 = 0.f, a1 = 0.f;
    for (int w = 0; w < NW; ++w) {
      const float f = Mw[w * 16 + rr] == -INFINITY ? 0.f : expf(Mw[w * 16 + rr] - M);
      L += Lw[w * 16 + rr] * f; a0 += Aw[(w * 16 + rr) * D + c] * f; a1 += Aw[(w * 16 + rr) * D + c + 1] * f;
    }
    const float inv = 1.f / L;
    const float2 ov = __half22float2(__floats2half2_rn(a0 * inv, a1 * inv));
    const float2 gv = __half22float2(*reinterpret_cast<const __half2*>(qkvg + (size_t)r * ld + 3 * Wd + h * D + c));
    *reinterpret_cast<__half2*>(o + (size_t)r * Wd + h * D + c) = __floats2half2_rn(ov.x * sigmH(gv.x + gateBias), ov.y * sigmH(gv.y + gateBias));
  }
#endif
}
#else
;
#endif
// Persistent QG=3/4 (4 warps/group) + cp.async K/V + optional cp.async BPF single-track attention
// (WARP C113 + ASTRA 4-warp/group QG3/4, 100% byte-exact with streamKV's 4-warp reduction order!):
// Keeps each CTA on a contiguous head run (112 CTAs on 114 SMs = 7 CTAs/head, zero cross-head K/V refills),
// staging 16x64 f32 pair-logit tiles one ahead via cp.async. AF3_ST_PERS=0 / AF3_ST_BPF=0 off.
template <int D, int QG = 4, bool BPF = true>
__global__ void __launch_bounds__(128 * QG) singleAttnFusedPersK(const half* __restrict__ qkvg, const float* __restrict__ qBias,
    const float* __restrict__ pl, size_t plHead, const float* __restrict__ seqMask, half* __restrict__ o,
    int n, int heads, float scale, float gateBias)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int KS = D, NWK = 4, NW = NWK * QG;
  const int Wd = heads * D, ld = 4 * Wd;
  const int nGroups = (n + 16 * QG - 1) / (16 * QG), items = heads * nGroups;
  const int itBeg = (int)((long long)blockIdx.x * items / gridDim.x);
  const int itEnd = (int)((long long)(blockIdx.x + 1) * items / gridDim.x);
  const int NP = (n + 63) & ~63;
  extern __shared__ __align__(16) uint8_t stSm[];
  half* Ks = reinterpret_cast<half*>(stSm);
  half* Vs = Ks + (size_t)NP * KS;
  float* Mw = reinterpret_cast<float*>(Vs + (size_t)NP * KS);
  float* Lw = Mw + NW * 16;
  float* Aw = Lw + NW * 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float* Bw = Aw + NW * 16 * D + warp * 16 * 64;
  const int wq = warp >> 2;
  const int wk = warp & 3;
  const bool bv16 = ((n & 3) == 0) && ((plHead & 3) == 0) && ((reinterpret_cast<uintptr_t>(pl) & 15) == 0);
  int hPrev = -1;
  for (int it = itBeg; it < itEnd; ++it) {
    const int h = it / nGroups, qgx = it % nGroups;
    const bool doFill = (h != hPrev);
    if (doFill && hPrev >= 0) __syncthreads();
    hPrev = h;
    if (doFill) {
      for (int idx = threadIdx.x; idx < NP * (D / 8); idx += blockDim.x) {
        const int j = idx / (D / 8), c = (idx % (D / 8)) * 8;
        const int src = j < n ? 16 : 0;
        const half* kg = qkvg + (size_t)(j < n ? j : 0) * ld + Wd + h * D + c;
        const uint32_t ks = (uint32_t)__cvta_generic_to_shared(Ks + (size_t)j * KS + c);
        const uint32_t vs = (uint32_t)__cvta_generic_to_shared(Vs + (size_t)j * KS + c);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(ks), "l"(kg), "r"(src) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(vs), "l"(kg + Wd), "r"(src) : "memory");
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    const int i0 = qgx * 16 * QG + wq * 16, r0 = i0 + g, r1 = i0 + g + 8;
    auto qp = [&](int r, int c) -> uint32_t {
      if (r >= n || c >= D) return 0u;
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(qkvg + (size_t)r * ld + h * D + c));
      return stPack(f.x + __ldg(qBias + h * D + c), f.y + __ldg(qBias + h * D + c + 1));
    };
    uint32_t qa[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int c = ks * 16 + 2 * t;
      qa[ks][0] = qp(r0, c); qa[ks][1] = qp(r1, c); qa[ks][2] = qp(r0, c + 8); qa[ks][3] = qp(r1, c + 8);
    }
    const float* pl0 = pl + (size_t)h * plHead + (size_t)min(r0, n - 1) * n;
    const float* pl1 = pl + (size_t)h * plHead + (size_t)min(r1, n - 1) * n;
    auto bIssue = [&](int kt) {
      if constexpr (BPF) {
        const uint32_t base = (uint32_t)__cvta_generic_to_shared(Bw);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int idx = lane + 32 * k, row = idx >> 4, ch = idx & 15;
          const int gr = min(i0 + row, n - 1);
          const size_t off = (size_t)h * plHead + (size_t)gr * n + kt + ch * 4;
          const uint32_t dst = base + (uint32_t)(row * 256 + ((ch ^ ((row & 7) << 1)) << 4));
          if (bv16) {
            const int left = n - (kt + ch * 4), bytes = left >= 4 ? 16 : (left > 0 ? left * 4 : 0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(pl + (bytes ? off : 0)), "r"(bytes) : "memory");
          } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int j = kt + ch * 4 + e, bytes = j < n ? 4 : 0;
              asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst + 4 * e), "l"(pl + (bytes ? off + e : 0)), "r"(bytes) : "memory");
            }
          }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      }
    };
    if constexpr (BPF) { if (wk * 64 < NP) bIssue(wk * 64); }
    if (doFill || BPF) asm volatile("cp.async.wait_all;\n" ::: "memory");
    if (doFill) __syncthreads();
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float acc[D / 8][4];
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.f;
    for (int kt = wk * 64; kt < NP; kt += NWK * 64) {
      float bz[8][4];
      if constexpr (BPF) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int cc = nt * 8 + 2 * t, ch = cc >> 2, w = cc & 3;
          const float2 v0 = *reinterpret_cast<const float2*>(Bw + g * 64 + ((ch ^ ((g & 7) << 1)) << 2) + w);
          const float2 v1 = *reinterpret_cast<const float2*>(Bw + (g + 8) * 64 + ((ch ^ (((g + 8) & 7) << 1)) << 2) + w);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int j = kt + nt * 8 + 2 * t + e;
            if (j < n) {
              const float mk = seqMask ? 1e9f * (__ldg(seqMask + j) - 1.f) : 0.f;
              bz[nt][e] = (e ? v0.y : v0.x) + mk; bz[nt][2 + e] = (e ? v1.y : v1.x) + mk;
            } else {
              bz[nt][e] = bz[nt][2 + e] = -INFINITY;
            }
          }
        }
        __syncwarp();
        if (kt + NWK * 64 < NP) bIssue(kt + NWK * 64);
      } else {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int j = kt + nt * 8 + 2 * t + e;
            if (j < n) {
              const float mk = seqMask ? 1e9f * (__ldg(seqMask + j) - 1.f) : 0.f;
              bz[nt][e] = __ldg(pl0 + j) + mk; bz[nt][2 + e] = __ldg(pl1 + j) + mk;
            } else {
              bz[nt][e] = bz[nt][2 + e] = -INFINITY;
            }
          }
        }
      }
      float S[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.f;
        const half* kr = Ks + (size_t)(kt + nt * 8 + g) * KS;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int c = ks * 16 + 2 * t;
          if (ks * 16 >= D) { continue; }
          const uint32_t b0 = c < D ? *reinterpret_cast<const uint32_t*>(kr + c) : 0u;
          const uint32_t b1 = c + 8 < D ? *reinterpret_cast<const uint32_t*>(kr + c + 8) : 0u;
          stMma(S[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
        }
      }
      float mx0 = m0, mx1 = m1;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          S[nt][e] = bz[nt][e] == -INFINITY ? -INFINITY : S[nt][e] * scale + bz[nt][e];
          S[nt][2 + e] = bz[nt][2 + e] == -INFINITY ? -INFINITY : S[nt][2 + e] * scale + bz[nt][2 + e];
          mx0 = fmaxf(mx0, S[nt][e]); mx1 = fmaxf(mx1, S[nt][2 + e]);
        }
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
      const float c0 = expf(m0 - mx0), c1 = expf(m1 - mx1);
      m0 = mx0; m1 = mx1; l0 *= c0; l1 *= c1;
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) { acc[dt][0] *= c0; acc[dt][1] *= c0; acc[dt][2] *= c1; acc[dt][3] *= c1; }
      uint32_t pa[8][2];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const float e0 = expf(S[nt][0] - m0), e1 = expf(S[nt][1] - m0), e2 = expf(S[nt][2] - m1), e3 = expf(S[nt][3] - m1);
        l0 += e0 + e1; l1 += e2 + e3;
        pa[nt][0] = stPack(e0, e1); pa[nt][1] = stPack(e2, e3);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int dt = 0; dt < D / 8; ++dt) {
          uint32_t b0, b1;
          stLdsmT2(b0, b1, Vs + (size_t)(kt + kk * 16 + (lane & 15)) * KS + dt * 8);
          stMma(acc[dt], pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0, b1);
        }
      }
      if constexpr (BPF) { asm volatile("cp.async.wait_all;\n" ::: "memory"); __syncwarp(); }
    }
    l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
    l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
    if (t == 0) { Mw[warp * 16 + g] = m0; Mw[warp * 16 + g + 8] = m1; Lw[warp * 16 + g] = l0; Lw[warp * 16 + g + 8] = l1; }
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) {
      const int c = dt * 8 + 2 * t;
      Aw[(warp * 16 + g) * D + c] = acc[dt][0]; Aw[(warp * 16 + g) * D + c + 1] = acc[dt][1];
      Aw[(warp * 16 + g + 8) * D + c] = acc[dt][2]; Aw[(warp * 16 + g + 8) * D + c + 1] = acc[dt][3];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 16 * QG * (D / 2); idx += blockDim.x) {
      const int rq = idx / (D / 2), c = (idx % (D / 2)) * 2;
      const int r = qgx * 16 * QG + rq;
      const int rr = rq & 15, w0 = (rq >> 4) * NWK;
      if (r >= n) continue;
      float M = -INFINITY;
      for (int w = w0; w < w0 + NWK; ++w) M = fmaxf(M, Mw[w * 16 + rr]);
      float L = 0.f, a0 = 0.f, a1 = 0.f;
      for (int w = w0; w < w0 + NWK; ++w) {
        const float f = Mw[w * 16 + rr] == -INFINITY ? 0.f : expf(Mw[w * 16 + rr] - M);
        L += Lw[w * 16 + rr] * f; a0 += Aw[(w * 16 + rr) * D + c] * f; a1 += Aw[(w * 16 + rr) * D + c + 1] * f;
      }
      const float inv = 1.f / L;
      const float2 ov = __half22float2(__floats2half2_rn(a0 * inv, a1 * inv));
      const float2 gv = __half22float2(*reinterpret_cast<const __half2*>(qkvg + (size_t)r * ld + 3 * Wd + h * D + c));
      *reinterpret_cast<__half2*>(o + (size_t)r * Wd + h * D + c) = __floats2half2_rn(ov.x * sigmH(gv.x + gateBias), ov.y * sigmH(gv.y + gateBias));
    }
    __syncthreads();
  }
#endif
}
#else
;
#endif
// OpenDDE's refiner and confidence blocks add one precomputed [i][j] bias to every head's logits
__global__ void addBiasHeadsK(float* pl, const float* bias, size_t pairs, int heads)
#if LF_OWN(0)
{
  size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((pairs & 3) == 0) {
    size_t p4 = pairs >> 2;
    if (p >= p4) return;
    float4 b = reinterpret_cast<const float4*>(bias)[p];
    for (int h = 0; h < heads; ++h) {
      float4* dst = reinterpret_cast<float4*>(pl + (size_t)h * pairs) + p;
      float4 v = *dst;
      v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
      *dst = v;
    }
    return;
  }
  if (p < pairs) {
    float b = bias[p];
    for (int h = 0; h < heads; ++h) pl[(size_t)h * pairs + p] += b;
  }
}
#else
;
#endif
inline bool st90Eligible(bool pair16, int n, int C, int heads, int d, const float* seqMask) {
  static const int env = 1;
  static const bool lnhOn = true;
  return env > 0 && lnhOn && hopperKernels() && pair16 && C == 128 && heads == 16 && d == 24 &&
         (!seqMask || MASK_ALL_ONES) && ((n & 7) == 0 || (LF_ST90_RAGGED && approxAllowed(2))) &&
         n >= std::max(64, h90Min()) && n <= 4096;
}
// phase 1: only the pair logits (the one read of the pair), returned; phase 2: the rest, from `plGiven` - the whole-pair
// form's two halves, for the trunk's second stream (pairformerBlockAt)
template <class T>
float* singleTrack(float* single, const float* pair, const float* seqMask, int n, int C, int Cs,
                 const std::string& B, const float* extraBias = nullptr, int shardLo = -1, int phase = 0, float* plGiven = nullptr)
#if LF_BODY_T
{
  // shardLo >= 0: several GPUs on a sharded pair (sharded.cuh) - `pair` is this rank's slab, rows from shardLo; the
  // query-row blocks are this rank's rows, their outputs all-gathered
  // a bf16 pair (PAIR16) is read here only for the pair logits; everything else is the f32 single
  const bool pair16 = PAIR16;
  struct F32Scope { bool was; F32Scope() : was(PAIR16) { PAIR16 = false; } ~F32Scope() { PAIR16 = was; } } f32Scope;
  const bool deadAtt = isDeadSingleAttention(B);
  const bool deadTr = isDeadTransition(B + ".singleTransition");
  if (deadAtt && deadTr) return nullptr;
  // chai-1's parallel block: the gate is sigmoid(g + 1) (its gating linear's bias, a constant) and the
  // transition reads the block's INPUT single, s = s0 + attention(s0) + transition(s0)
  const bool parallel = M.flag("trunk.dialect.parallelPairformer");
  if (deadAtt && !parallel && (phase == 1 || phase == 3)) return nullptr;
  const float gateBias = parallel ? 1.f : 0.f;
  T* trn = (parallel && !deadTr) ? scratch<T>("st.trn", (size_t)n * Cs) : nullptr;
  auto singleTransition = [&]() {
    if (deadTr) return;
    // (Mol-1's single outgrows f16 - 3e5 on 6MRR - and its transition's f16 widening overflows: dialect.js)
    if (!trn && M.flag("trunk.dialect.singleTransitionF32")) { transition<float>(single, n, Cs, 4, B + ".singleTransition"); return; }
    if constexpr (std::is_same_v<T, half>) {
      static const bool stUpSw = true;
      const std::string pre = B + ".singleTransition";
      const size_t w1 = lenW(pre + ".transition1");
      const int I = (int)(w1 / (2 * (size_t)Cs));
      if (!trn && stUpSw && !RESIDUAL_INTO && n <= 448 && Cs == 384 && I == 1536 && w1 == (size_t)2 * I * Cs &&
          upsw90::useF16(n, Cs, I)) {
        T* xn = scratch<T>("tr.x", (size_t)n * Cs);
        T* gated = scratch<T>("tr.gated", (size_t)n * I);
        lnPairRows<T>(single, 0, xn, n, Cs, pre + ".inputLayerNormScale", pre + ".inputLayerNormOffset");
        upsw90::launchPersF16<128, 4>(xn, upsw90::packUpW16(Wh(pre + ".transition1"), Cs, I), gated, n, Cs, I);
        linearIntoPairRows<T>(gated, single, 0, n, I, Cs, pre + ".transition2", "tr.x");
        return;
      }
    }
    transition<T>(single, n, Cs, 4, B + ".singleTransition", trn);
  };
  // an attention whose output projection is all zero adds nothing (common.cuh, isDeadSingleAttention): the transition
  // alone - which skips itself when its transition2 is all zero. (Not in Chai-1's parallel block, whose transition
  // reads the LayerNorm the attention's dual LayerNorm makes: none of its modules is zero, and its bytes stay its own)
  // The transition by singleTransition() as after a live attention, so in the same kernel: its FP16 form on a Hopper card to 448
  // tokens was left out here, and OpenDDE's folds moved at 200 and 400 tokens
  if (deadAtt && !parallel) { singleTransition(); return nullptr; }
  size_t pairs = (size_t)n * n;
  std::string A = B + ".singleAttention";
  int heads = (int)M.meta(A + ".heads"), d = (int)M.meta(A + ".dimension"), Wd = heads * d;
  // On a card short of room, in blocks of query rows: each block's pair logits from its own pair rows, its
  // scores, softmax and values - the [heads, n, n] logits, probabilities and pair logits never whole
  // (6.9 GB at 6000 tokens). The softmax is a row's alone and the projection is per pair position.
  const bool sharded = shardLo >= 0;
  if (sharded && extraBias) { fprintf(stderr, "sharded pair: no extra single-attention bias\n"); lfExit(1); }
  // (not where the pair transition writes this block's pair logits: it asks for their buffer - phase 3 - and leaves them whole)
  if ((shortPair(pairs, C) && !extraBias && phase != 3 && !TRANS_HEADS.made) || sharded) {
    int R = (int)std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)heads * n)));
    const int qlo = sharded ? shardLo : 0, qhi = sharded ? shardLo + sh::storedRows(n, mg::RANK) : n;
    float* pl = scratch<float>("st.pl", (size_t)heads * R * n);
    float* logits = scratch<float>("st.logits", (size_t)heads * R * n);
    T* P = scratch<T>("st.P", (size_t)heads * R * n);
    T* nrm = scratch<T>("st.nrm", (size_t)n * Cs);
    T* qkvg = scratch<T>("st.qkvg", (size_t)n * 4 * Wd);
    mg::Shared* oS = sharded ? &mg::shared("sh.st.o", (size_t)n * Wd * sizeof(T)) : nullptr;
    T* o = sharded ? (T*)oS->local : scratch<T>("st.o", (size_t)n * Wd);
    if (trn)
      layerNormDual2<float, T>(single, nrm, trn, n, Cs, A + ".layerNormScale", A + ".layerNormOffset",
                               B + ".singleTransition.inputLayerNormScale", B + ".singleTransition.inputLayerNormOffset");
    else
      layerNorm2<float, T>(single, nrm, n, Cs, A + ".layerNormScale", A + ".layerNormOffset");
    linear<T, T>(nrm, qkvg, n, Cs, 4 * Wd, qkvgWeight(A, Cs, Wd, false));
    const size_t qbElems = (std::is_same_v<T, half> && (Wd & 7) == 0) ? (size_t)n * (Wd >> 3) : (size_t)n * Wd;
    addQBiasK<T><<<blocks(qbElems), 256, 0, STREAM>>>(qkvg, W(A + ".qBias"), n, Wd);
    const float one = 1.f, zero = 0.f;
    auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    float* flat = nullptr; T* ln = nullptr;
    for (int i0 = qlo; i0 < qhi; i0 += R) {
      int r = std::min(R, qhi - i0); size_t rows = (size_t)r * n;
      const size_t pr = (size_t)(i0 - qlo) * n * C;                  // (the slab's rows from qlo)
      const float* prow = pair16 ? reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(pair) + pr)
                                 : pair + pr;                        // (a bf16 pair's rows are C halves)
      bool fusedHeads = false;
      if constexpr (std::is_same_v<T, half>) {
        if (C == 128 && heads == 16) {
          PAIR16 = pair16;
          lnHeads128<16>(prow, B + ".singlePairLogitsNormScale", B + ".singlePairLogitsNormOffset",
                         B + ".singlePairLogitsProjection", pl, rows);
          PAIR16 = false;
          fusedHeads = true;
        } else {
          PAIR16 = pair16;
          fusedHeads = lnNormHeads(prow, nullptr, pl, rows, C, heads, B + ".singlePairLogitsNormScale",
                                   B + ".singlePairLogitsNormOffset", B + ".singlePairLogitsProjection");
          PAIR16 = false;
        }
      }
      if (!fusedHeads) {
        if (!flat) { flat = scratch<float>("st.flat", (size_t)heads * R * n); ln = scratch<T>("st.ln", (size_t)R * n * C); }
        if (pair16)        // (a bf16 pair's rows, normed by the kernel that reads them)
          layerNorm2<P16, T>(reinterpret_cast<const P16*>(prow), ln, rows, C, B + ".singlePairLogitsNormScale",
                                       B + ".singlePairLogitsNormOffset");
        else layerNorm2<float, T>(prow, ln, rows, C, B + ".singlePairLogitsNormScale", B + ".singlePairLogitsNormOffset");
        linear<T, float>(ln, flat, rows, C, heads, B + ".singlePairLogitsProjection");
        logitsLayoutK<<<blocks(rows * heads), 256, 0, STREAM>>>(flat, pl, rows, heads);
      }
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, n, r, d, &one,
         qkvg + Wd, cudaType<T>(), 4 * Wd, d, qkvg + (size_t)i0 * 4 * Wd, cudaType<T>(), 4 * Wd, d, &zero, logits, CUDA_R_32F, n,
         rows, heads, CUBLAS_COMPUTE_32F, algo));
      launchSingleSoftmax<T>(logits, pl, seqMask, P, (size_t)heads * r, n, 1.f / sqrtf((float)d));
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, d, r, n, &one,
         qkvg + 2 * Wd, cudaType<T>(), 4 * Wd, d, P, cudaType<T>(), n, rows, &zero, o + (size_t)i0 * Wd, cudaType<T>(),
         Wd, d, heads, CUBLAS_COMPUTE_32F, algo));
    }
    if (sharded)       // every rank's rows of o
      mg::allGather(*oS, (size_t)qlo * Wd * sizeof(T), (size_t)(qhi - qlo) * Wd * sizeof(T));
    gateK<T><<<blocks(qbElems), 256, 0, STREAM>>>(o, qkvg, n, Wd, gateBias);
    linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
    singleTransition();
    return nullptr;
  }
  static LF_TLS size_t stPlStride = 0;
  static LF_TLS bool stPl16 = false;
  const bool useSt90 = std::is_same_v<T, half> && st90Eligible(pair16, n, C, heads, d, seqMask);
  const size_t plStride = useSt90 ? ((pairs + 7) & ~size_t(7)) : ((pairs + 3) & ~size_t(3));
  const size_t plElemsF32 = useSt90 ? ((plStride * heads + 1) >> 1) : (plStride * heads);
  static const bool stForkLong = true;
  const bool ownLogits = stForkLong && (phase == 1 || phase == 3) && sharedFamily("st.pl", plElemsF32 * sizeof(float));
  const bool made12 = TRANS_HEADS.made && phase < 2;      // (this block's transition wrote them, in a buffer phase 3 chose)
  float* pl = phase == 2 ? plGiven : made12 ? TRANS_HEADS.out : ownLogits ? scratchNamed<float>("st.pl.side", plElemsF32)
                                               : scratch<float>("st.pl", plElemsF32);
  if (phase == 3) {
    stPlStride = plStride == pairs ? 0 : plStride;
    stPl16 = useSt90;
    return pl;
  }
  bool fused = false, extraFused = false;
  if (phase != 2) {
  stPlStride = 0;
  stPl16 = false;
  if constexpr (std::is_same_v<T, half>) {
    if (C == 128 && heads == 16) {     // one kernel: LN, the projection, the head-major layout
      if (useSt90) {
        if (!lnh90::run16(pair16, pair, W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"),
                          Wh(B + ".singlePairLogitsProjection"), reinterpret_cast<half*>(pl), pairs, extraBias, plStride)) {
          fprintf(stderr, "st90: lnh90::run16 refused eligible single-track block (n=%d)\n", n); lfExit(1);
        }
        stPlStride = plStride == pairs ? 0 : plStride;
        stPl16 = true;
      } else if (lnh90::run(pair16, pair, W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"),
                            Wh(B + ".singlePairLogitsProjection"), pl, pairs, extraBias, plStride)) {
        stPlStride = plStride == pairs ? 0 : plStride;
      } else {
        PAIR16 = pair16;
        if (made12) TRANS_HEADS.made = false;
        else lnHeadsRaw<16, 128>(pair, W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"),
                            Wh(B + ".singlePairLogitsProjection"), pl, pairs, nullptr, 0, 0, 0, false, 0, nullptr, extraBias);
        PAIR16 = false;
      }
      fused = extraFused = true;
    } else {
      PAIR16 = pair16;
      if (made12) { TRANS_HEADS.made = false; fused = true; }
#if LF_STRUCTURAL_FAST
      else {
        fused = lnNormHeads(pair, nullptr, pl, pairs, C, heads, B + ".singlePairLogitsNormScale",
                            B + ".singlePairLogitsNormOffset", B + ".singlePairLogitsProjection",
                            0, nullptr, 0, 0, false, 1.f, extraBias);
        extraFused = fused;
      }
#else
      else fused = lnNormHeads(pair, nullptr, pl, pairs, C, heads, B + ".singlePairLogitsNormScale",
                          B + ".singlePairLogitsNormOffset", B + ".singlePairLogitsProjection");
#endif
      PAIR16 = false;
    }
  }
  if (!fused) {
    float* flat = scratch<float>("st.flat", pairs * heads);
    size_t rowsPer = std::max<size_t>(1, CHUNK / C);
    T* ln = scratch<T>("st.ln", std::min(rowsPer, pairs) * C);
    for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
      size_t r = std::min(rowsPer, pairs - r0);
      PAIR16 = pair16;               // (the pair read in its own element type; the rest of the track is f32)
      lnPairRows<T>(pair, r0, ln, r, C, B + ".singlePairLogitsNormScale", B + ".singlePairLogitsNormOffset");
      PAIR16 = false;
      linear<T, float>(ln, flat + r0 * heads, r, C, heads, B + ".singlePairLogitsProjection");
    }
    logitsLayoutK<<<blocks(pairs * heads), 256, 0, STREAM>>>(flat, pl, pairs, heads);
  }
  if (extraBias && !extraFused) addBiasHeadsK<<<blocks((pairs & 3) == 0 ? (pairs >> 2) : pairs), 256, 0, STREAM>>>(pl, extraBias, pairs, heads);
  }
  if (phase == 1) return pl;
  // the scores' and probabilities' rows padded to a multiple of 8 in f16, and P V's K with them (P's padded columns
  // and qkvg's padded rows zero): at a token count that is not one, cuBLAS took both GEMMs on its align-1 kernels
  const int ldn = std::is_same_v<T, half> ? (n + 7) / 8 * 8 : n;
  T* nrm = scratch<T>("st.nrm", (size_t)n * Cs);
  T* qkvg = scratch<T>("st.qkvg", (size_t)ldn * 4 * Wd);
  const bool vecQ = std::is_same_v<T, half> && (Wd & 7) == 0;
  if (ldn != n && !vecQ) CK(cudaMemsetAsync(qkvg + (size_t)n * 4 * Wd, 0, (size_t)(ldn - n) * 4 * Wd * sizeof(T), STREAM));
  if (trn)
    layerNormDual2<float, T>(single, nrm, trn, n, Cs, A + ".layerNormScale", A + ".layerNormOffset",
                             B + ".singleTransition.inputLayerNormScale", B + ".singleTransition.inputLayerNormOffset");
  else
    layerNorm2<float, T>(single, nrm, n, Cs, A + ".layerNormScale", A + ".layerNormOffset");
  linear<T, T>(nrm, qkvg, n, Cs, 4 * Wd, qkvgWeight(A, Cs, Wd, false));
  if constexpr (std::is_same_v<T, half>) {
    // (f16, 24-wide heads, K and V whole in shared memory: the bias, scores, softmax, P V and gate in one kernel - stattn.cuh,
    // merge review R50 - and no [heads][n][n] scores or probabilities)
    if (!stPl16 && !stPlStride && stattn::applies(n, d)) {     // (pl whole and in f32: not lnh90's strided or f16 one)
      T* o = scratch<T>("st.o", (size_t)n * Wd);
      stattn::run(qkvg, W(A + ".qBias"), pl, seqMask, o, n, heads, d, gateBias);
      linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
      singleTransition();
      return nullptr;
    }
  }
  const size_t qbElems = vecQ ? (size_t)n * (Wd >> 3) : (size_t)n * Wd;
  if constexpr (std::is_same_v<T, half>) {
    if (stPl16) {
      if (!useSt90) { fprintf(stderr, "st90: half pair logits reached ineligible consumer (n=%d)\n", n); lfExit(1); }
      stPl16 = false;
      T* o = scratch<T>("st.o", (size_t)n * Wd);
      half* stPad = nullptr;
#if LF_ST90_RAGGED == 3
      // (odd n: TMA-aligned copy of the logits; declined scratch -> the direct kernel)
      if (n & 1) stPad = scratch<half>("st.pad", (size_t)heads * n * (((size_t)n + 7) & ~size_t(7)), false);
#endif
      if (!st90::run(qkvg, W(A + ".qBias"), reinterpret_cast<const half*>(pl), stPlStride ? stPlStride : pairs, o,
                     n, heads, 1.f / sqrtf((float)d), gateBias, stPad)) {
        fprintf(stderr, "st90: tu_run refused half pair logits (n=%d)\n", n); lfExit(1);
      }
      linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
      singleTransition();
      return nullptr;
    }
    static const bool stFused = true;
    static const bool stStream = true;
    static const bool stPersOn = true;
    static const bool stBpfOn = true;
    static const int stPersMin = 513;
    const int NP = (n + 63) & ~63;
    if (stFused && stPersOn && hopperKernels() && d == 24 && n >= stPersMin && n <= 1408) {
      static const int stQgEnv = 0;
      auto persGrid = [&](int qg) -> std::pair<long long, long long> {
        const long long gx = (n + 16 * qg - 1) / (16 * qg);
        const long long items = gx * heads, G = std::min<long long>(items, tri90::smCount());
        const long long Ga = (G / heads) * heads;
        const long long gPers = (Ga > 0 && (items + Ga - 1) / Ga == (items + G - 1) / G) ? Ga : G;
        return { gPers, (items + gPers - 1) / gPers };
      };
      auto [g3, r3] = persGrid(3);
      auto [g4, r4] = persGrid(4);
      const int pickQg = (stQgEnv == 3 || stQgEnv == 4) ? stQgEnv : (r3 <= r4 ? 3 : 4);
      const size_t smBpf = (size_t)2 * NP * d * sizeof(half) + (size_t)(4 * pickQg) * 16 * (2 + d + 64) * sizeof(float);
      const size_t smNo  = (size_t)2 * NP * d * sizeof(half) + (size_t)(4 * pickQg) * 16 * (2 + d) * sizeof(float);
      const bool useBpf = stBpfOn && fitsSmem(smBpf);
      const size_t smP = useBpf ? smBpf : smNo;
      if (fitsSmem(smP)) {
        T* o = scratch<T>("st.o", (size_t)n * Wd);
        static LF_TLS size_t grantedP[4] = {};
        const unsigned gPers = (unsigned)(pickQg == 3 ? g3 : g4);
        auto launchP = [&](auto qgTag, auto bpfTag, int idx, const char* nm) {
          constexpr int Q = decltype(qgTag)::value;
          constexpr bool B = decltype(bpfTag)::value;
          if (smP > 48 * 1024 && smP > grantedP[idx]) { smemAttrNamed((singleAttnFusedPersK<24, Q, B>), smP, nm); grantedP[idx] = smP; }
          singleAttnFusedPersK<24, Q, B><<<gPers, 128 * Q, smP, STREAM>>>(
              qkvg, W(A + ".qBias"), pl, stPlStride ? stPlStride : pairs, seqMask, o, n, heads, 1.f / sqrtf((float)d), gateBias);
        };
        if (pickQg == 3) {
          if (useBpf) launchP(std::integral_constant<int, 3>{}, std::true_type{},  1, "singleAttnFusedPersK<24,3,bpf>");
          else        launchP(std::integral_constant<int, 3>{}, std::false_type{}, 0, "singleAttnFusedPersK<24,3>");
        } else {
          if (useBpf) launchP(std::integral_constant<int, 4>{}, std::true_type{},  3, "singleAttnFusedPersK<24,4,bpf>");
          else        launchP(std::integral_constant<int, 4>{}, std::false_type{}, 2, "singleAttnFusedPersK<24,4>");
        }
        linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
        singleTransition();
        return nullptr;
      }
    }
    const bool streamKV = stStream && n > 320;
    const int NW = streamKV ? 4 : std::min(8, NP / 64);
    const size_t smem = (size_t)2 * (streamKV ? NW * 64 : NP) * d * sizeof(half) + (size_t)NW * 16 * (2 + d) * sizeof(float);
    if (stFused && d == 24 && (streamKV ? (n <= 4096) : (n <= 1024)) && ccMajor() >= 8 && fitsSmem(smem)) {
      T* o = scratch<T>("st.o", (size_t)n * Wd);
      if (streamKV) {
        singleAttnFusedK<24, true><<<dim3((unsigned)((n + 15) / 16), (unsigned)heads), 32 * NW, smem, STREAM>>>(
            qkvg, W(A + ".qBias"), pl, stPlStride ? stPlStride : pairs, seqMask, o, n, heads, 1.f / sqrtf((float)d), gateBias);
      } else {
        static LF_TLS size_t granted = 0;
        if (smem > 48 * 1024 && smem > granted) { smemAttrNamed((singleAttnFusedK<24, false>), smem, "singleAttnFusedK<24>"); granted = smem; }
        singleAttnFusedK<24, false><<<dim3((unsigned)((n + 15) / 16), (unsigned)heads), 32 * NW, smem, STREAM>>>(
            qkvg, W(A + ".qBias"), pl, stPlStride ? stPlStride : pairs, seqMask, o, n, heads, 1.f / sqrtf((float)d), gateBias);
      }
      linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
      singleTransition();
      return nullptr;
    }
  }
  const size_t qbPadElems = vecQ ? (size_t)(n + (ldn - n) * 4) * (Wd >> 3) : qbElems;
  addQBiasK<T><<<blocks(qbPadElems), 256, 0, STREAM>>>(qkvg, W(A + ".qBias"), n, Wd, ldn);
  float* logits = scratch<float>("st.logits", (size_t)heads * n * ldn);
  T* P = scratch<T>("st.P", (size_t)heads * n * ldn);
  T* o = scratch<T>("st.o", (size_t)n * Wd);
  const float one = 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, ldn, n, d, &one,
     qkvg + Wd, cudaType<T>(), 4 * Wd, d, qkvg, cudaType<T>(), 4 * Wd, d, &zero, logits, CUDA_R_32F, ldn,
     (size_t)n * ldn, heads, CUBLAS_COMPUTE_32F, algo));
  launchSingleSoftmax<T>(logits, pl, seqMask, P, (size_t)heads * n, n, 1.f / sqrtf((float)d), ldn, stPlStride);
  CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_N, d, n, ldn, &one,
     qkvg + 2 * Wd, cudaType<T>(), 4 * Wd, d, P, cudaType<T>(), ldn, (size_t)n * ldn, &zero, o, cudaType<T>(),
     Wd, d, heads, CUBLAS_COMPUTE_32F, algo));
  gateK<T><<<blocks(qbElems), 256, 0, STREAM>>>(o, qkvg, n, Wd, gateBias);
  linear<T, float>(o, single, n, Wd, Cs, A + ".outputProjection", false, 1.f);
  singleTransition();
  return nullptr;
}
#else
;
#endif

// The trunk's single track on a SECOND STREAM (set around the trunk's own block loop, joined after it): a block's pair
// updates do not read the single, so block b's single track - after its one read of the pair, the pair logits, on the
// main stream - runs beside block b + 1's pair updates. The same kernels on the same numbers. Taken while the track's
// buffers are under the shared-scratch floor (no slot of theirs is another family's), which is also where it pays:
// the pair kernels of a long fold fill the card by themselves.
inline LF_TLS bool ST_FORK = false, ST_PENDING = false;
inline LF_TLS bool ST_EAGER_LOOP = false;
inline cudaEvent_t stEvent(int k) {
  static LF_TLS cudaEvent_t ev[2] = {};
  if (!ev[k]) CK(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming));
  return ev[k];
}
inline bool lnhTinWanted(int C, const float* extraBias, const std::string& B) {
  static const bool on = hopperKernels();
  return on && C == 128 && !extraBias && PAIR16 && M.meta(B + ".singleAttention.heads") == 16 &&
         !M.flag("trunk.dialect.parallelPairformer") && !isDeadSingleAttention(B);
}
inline void singleTrackJoin() {
  tin90::lnhFlushDeferred();
  if (ST_PENDING) CK(cudaStreamWaitEvent(STREAM, stEvent(1), 0));
  ST_PENDING = false;
}
template <class T>
LF_ONCE_T void scheduleSingleTrack(float* pair, float* single, const float* seqMask, int n, int C, int Cs,
                         const std::string& B, const float* extraBias)
#if LF_BODY_T
{
  if (isDeadSingleAttention(B) && isDeadTransition(B + ".singleTransition")) return;
  static const int stEagerEnv = -1;
  const bool stCaptureOnly = hopperKernels() && (stEagerEnv >= 0 ? !stEagerEnv : !ST_EAGER_LOOP);
  static const bool stForkLong = true;
  auto canForkLogits = [&]() {
    const size_t plBytes = (size_t)n * (n + 8) * (size_t)M.meta(B + ".singleAttention.heads") * 4;
    if (plBytes < SHARED_MIN) return true;
#if LF_STRUCTURAL_FAST
    // Private st.pl.side buffer for OpenDDE's refiner (extraBias != nullptr): allows overlapping singleTrack
    // on the side stream behind the next block's triangle mul while staying disjoint from SHARED_SLOT.
    // Guarded to d == 24, n <= 4096, cc >= 8 so phase 2 always stays in fused singleAttnFusedK (no @sidest.logits/P).
    if (stForkLong && std::is_same_v<T, half> && extraBias && !TIGHT_STACK &&
        ccMajor() >= 8 && !hopperKernels() && n <= 4096 && M.meta(B + ".singleAttention.dimension") == 24 &&
        plBytes <= cardBytes() / 16)
      return true;
#endif
#if LF_CHAI1_PARFAST_FORK
    if (stForkLong && std::is_same_v<T, half> && M.flag("trunk.dialect.parallelPairformer") &&
        !extraBias && !TIGHT_STACK && ccMajor() >= 8 && n <= 4096 &&
        M.meta(B + ".singleAttention.dimension") == 24 && plBytes <= cardBytes() / 16)
      return true;
#endif
#if LF_CHAI_PING_SM12
    if (stForkLong && std::is_same_v<T, half> && M.flag("trunk.dialect.parallelPairformer") &&
        !extraBias && !TIGHT_STACK && (ccOf() == 120 || ccOf() == 121) && n <= 4096 &&
        M.meta(B + ".singleAttention.dimension") == 24 && plBytes <= cardBytes() / 16)
      return true;
#endif
#ifndef LF_ST_FORK_LONG_SM89
#define LF_ST_FORK_LONG_SM89 0
#endif
#if LF_ST_FORK_LONG_SM89 != 0 && LF_ST_FORK_LONG_SM89 != 1
#error "LF_ST_FORK_LONG_SM89 must be 0 or 1"
#endif
#if LF_ST_FORK_LONG_SM89
    if (stForkLong && std::is_same_v<T, half> && !extraBias && !TIGHT_STACK &&
        ccOf() == 89 && n <= 4096 &&
        M.meta(B + ".singleAttention.dimension") == 24 && plBytes <= cardBytes() / 16)
      return true;
#endif
    return stForkLong && std::is_same_v<T, half> && !TIGHT_STACK && lnhTinWanted(C, extraBias, B) &&
           M.meta(B + ".singleAttention.dimension") == 24;
  };
  if (ST_FORK && stCaptureOnly && !capturingNow() && !shortPair((size_t)n * n, C) && !STAGES &&
      canForkLogits()) {
    sideStream();
    if (std::is_same_v<T, half> && lnhTinWanted(C, extraBias, B))
      tin90::lnhPacked(Wh(B + ".singlePairLogitsProjection"), W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"));
    float* pl = singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 1);
    SCRATCH_NS = "@side";
    singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 2, pl);
    SCRATCH_NS = nullptr;
    return;
  }
  if (ST_FORK && (!stCaptureOnly || capturingNow()) && !shortPair((size_t)n * n, C) && !STAGES &&
      canForkLogits()) {
    if (tin90::LNH.want) { fprintf(stderr, "LNH: a block's pair logits were armed and not taken\n"); lfExit(1); }
    singleTrackJoin();
    auto forkRest = [=](float* pl) {
      CK(cudaEventRecord(stEvent(0), STREAM));
      {
        Side side(stEvent(0), stEvent(1));
        SCRATCH_NS = "@side";
        singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 2, pl);
        SCRATCH_NS = nullptr;
        side.join(false);
      }
      ST_PENDING = true;
    };
    if constexpr (std::is_same_v<T, half>) {
      if (lnhTinWanted(C, extraBias, B)) {
        float* pl = singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 3);
        const size_t pairs = (size_t)n * n;
        const bool useSt90Tin = st90Eligible(PAIR16, n, C, (int)M.meta(B + ".singleAttention.heads"),
                                             (int)M.meta(B + ".singleAttention.dimension"), seqMask);
        tin90::LNH.want = true;
        tin90::LNH.W = Wh(B + ".singlePairLogitsProjection");
        tin90::LNH.g = W(B + ".singlePairLogitsNormScale"); tin90::LNH.b = W(B + ".singlePairLogitsNormOffset");
        tin90::LNH.out = useSt90Tin ? nullptr : pl;
        tin90::LNH.out16 = useSt90Tin ? reinterpret_cast<half*>(pl) : nullptr;
        tin90::LNH.stride = useSt90Tin ? ((pairs + 7) & ~size_t(7)) : ((pairs + 3) & ~size_t(3));
        tin90::LNH.fork = [=]() { forkRest(pl); };
        tin90::LNH.standalone = [=]() { forkRest(singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 1)); };
        return;
      }
    }
    forkRest(singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 1));
    return;
  }
  singleTrackJoin();      // (a block before may have forked where this one, its attention dead or its logits larger, does not - CODEX's finding)
  singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias); stage("single");
}
#else
;
#endif
// (ada384.cuh's block ends with the single track's pair logits too)
inline bool ada384On(int C) {
#if LF_ADA384_ON
  return C == ada384::C && ada384::MODEL_ON;
#else
  (void)C; return false;
#endif
}
#if LF_CHAI1_CONF_FAST
template <class T>
int parallelPairformerFastLoop(float* pair, float* single, const float* pairMask, const float* seqMask,
                               int n, int C, int Cs, int blocks, const std::string& blockPrefix,
                               bool swap, bool divide, bool isSharded = false) {
  int k = 0;
  if constexpr (std::is_same_v<T, half>) {
    const size_t pairs = (size_t)n * n;
    if (blocks >= 2 && M.flag("trunk.dialect.parallelPairformer") && !(divide && fp8TriHopper()) && !isSharded && PAIR16 &&
        C == tri90::CZ && !TIGHT_STACK && !shortPair(pairs, C) && n >= FUSED_WIDE_MIN_TOKENS &&
        (fp8TriHopper() || hopperTriangle16(n)) && tri90::use(n) && fitsSmem(wideTriFitsSmem(C))) {
      float* src = pair;
      float* dst = scratch<float>("par.base", pairs * C / 2);
      const int np = (fp8TriHopper() || n > 320) ? trianglePlaneSize(n, C) : ((n + 15) & ~15);
      static const bool triDualOn = true;
      static const bool triDualTransOn = true;
      for (; k < (blocks & ~1); ++k) {
        const std::string B = blockPrefix + std::to_string(k);
        scheduleSingleTrack<T>(src, single, seqMask, n, C, Cs, B, nullptr);
        const bool didDualTri = triDualOn && tri90::smCount() >= 114;
        bool didDualTriTrans = false;
        if (didDualTri) {
          if (fp8TriHopper()) {
            const std::string trPre = B + ".pairTransition";
            const bool canFuseTr = triDualTransOn && n >= h90Min() && lenW(trPre + ".transition1") == (size_t)2 * 512 * C &&
                                   !lastTrunkTransition(trPre);
            didDualTriTrans = triangle256Dual(src, pairMask, n, np, B + ".triangleMultiplicationOutgoing",
                                              B + ".triangleMultiplicationIncoming", dst, canFuseTr ? trPre : "");
          } else {
            const std::string trPre = B + ".pairTransition";
            const bool canFuseTr = triDualTransOn && n >= h90Min() && lenW(trPre + ".transition1") == (size_t)2 * 512 * C;
            didDualTriTrans = triangle256DualBf16(src, pairMask, n, np, B + ".triangleMultiplicationOutgoing",
                                                  B + ".triangleMultiplicationIncoming", divide ? 1.f / n : 1.f,
                                                  dst, canFuseTr ? trPre : "");
          }
        } else if (fp8TriHopper()) {
          auto* prod = scratch<__nv_bfloat16>("tri.pbf", (size_t)np * np * C);
          triangle256(src, pairMask, n, np, B + ".triangleMultiplicationOutgoing", true, prod, src, dst);
        } else {
          triangle256Bf16(src, pairMask, n, np, B + ".triangleMultiplicationOutgoing", true,
                          divide ? 1.f / n : 1.f, src, dst);
        }
        RESIDUAL_INTO = dst;
        if (!didDualTri) {
          RESIDUAL_UNTRANSPOSED = false;
          runPairUpdate<T>(PairUpdate::TriIn, src, pairMask, n, C, B, swap, divide, 4);
        }
        if (!gridAttentionJoined256(src, dst, pairMask, n, C, B + ".pairAttention1", B + ".pairAttention2", swap)) {
          for (auto u : {PairUpdate::GridRow, PairUpdate::GridCol}) {
            RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
            runPairUpdate<T>(u, src, pairMask, n, C, B, swap, divide, 4);
          }
        }
        RESIDUAL_UNTRANSPOSED = false;
        if (!didDualTriTrans) {
          runPairUpdate<T>(PairUpdate::Transition, src, pairMask, n, C, B, swap, divide, 4);
        }
        RESIDUAL_INTO = nullptr;
        std::swap(src, dst);
      }
      singleTrackJoin();
    }
  }
  return k;
}
#endif
template <class T>
LF_ONCE_T void pairformerBlockAt(float* pair, float* single, const float* pairMask, const float* seqMask, int n, int C,
                       int Cs, const std::string& B, bool swap, bool divide, const float* extraBias = nullptr
#if LF_GT3_TIN8 || LF_ROWCOL8
                       , const std::string& nextB = ""
#endif
                       )
#if LF_BODY_T
{
  if (M.flag("trunk.dialect.parallelPairformer")) {
    // the single track reads the pair ENTERING the block: kept in par.base by the pair updates
    parallelPairUpdates<T>(pair, pairMask, n, C, B, swap, divide, 4, { PairUpdate::TriOut, PairUpdate::TriIn,
      PairUpdate::GridRow, PairUpdate::GridCol, PairUpdate::Transition });
    // (par.base at the size parallelPairUpdates made it - the pair's own width - or it is reallocated, and lost)
    singleTrack<T>(single, scratch<float>("par.base", ((size_t)n * n * C * (PAIR16 ? 2 : 4) + 3) / 4), seqMask, n, C, Cs, B,
                   extraBias); stage("single");
    return;
  }
  // (sm_120, sm_89, and Ampere sm_80..sm_87, @Poko18 #549: the transition / goutTrans80 kernel makes the single track's
  // pair logits off the rows it writes. Their buffer is the previous block's until its single track, on the second stream,
  // is done with it: joined before the kernel, not after)
  const int cc = ccOf();
  const bool goutWide256Heads =
#if LF_MXFP8_GOUT_SM12 && LF_MXFP8_WIDE_SM12 && LF_MXFP8_WIDE256_SM12 && LF_GOUT_MX8WIDE_SM12 && LF_GOUT_MX8WIDE_HEADS_SM12 && defined(LF_AF3_MAIN_TU)
      C == 256 && (cc == 120 || cc == 121) && MXFP8_GOUT_MODEL && MXFP8_WIDE_MODEL && fp8Tensor() &&
      (size_t)n * (size_t)n >= mx8w12::MIN_ROWS_GOUT_WIDE;
#else
      false;
#endif
  const bool heads12 = LF_TRANS_HEADS && std::is_same_v<T, half> && PAIR16 && (C == 128 || ada384On(C) || goutWide256Heads) && !extraBias && !STAGES && (ada384On(C) || !shortPair((size_t)n * n, C)) &&
                       (cc == 120 || (goutWide256Heads && cc == 121) || (LF_TRANS_HEADS_SM89 && cc == 89) || (LF_TRANS_HEADS_SM80 && cc >= 80 && cc < 89 && bf16Kernels())) &&
                       !isDeadSingleAttention(B) && M.meta(B + ".singleAttention.heads") == 16;
  TRANS_HEADS.made = false; TRANS_HEADS.arm = nullptr;      // (a served job that threw in a block may have left them)
  if (heads12) {
    TRANS_HEADS.rows = (size_t)n * n;
    TRANS_HEADS.arm = [=] {
      singleTrackJoin();
      TRANS_HEADS.scale = W(B + ".singlePairLogitsNormScale"); TRANS_HEADS.offset = W(B + ".singlePairLogitsNormOffset");
      TRANS_HEADS.w = Wh(B + ".singlePairLogitsProjection");
      TRANS_HEADS.out = singleTrack<T>(single, pair, seqMask, n, C, Cs, B, nullptr, -1, 3);
    };
  }
#if LF_GT3_TIN8 || LF_ROWCOL8
  std::string nextOutPre = nextB.empty() ? std::string() : (nextB + ".triangleMultiplicationOutgoing");
  float* preLnhPl = nullptr;
  std::function<void(gout90::FuseTin8&)> armLnh;
  if constexpr (std::is_same_v<T, half>) {
    if (!nextOutPre.empty() && !isDeadSingleAttention(B)) {
      static const int stEagerEnv = -1;
      const bool stCaptureOnly = hopperKernels() && (stEagerEnv >= 0 ? !stEagerEnv : !ST_EAGER_LOOP);
      const size_t plBytes = (size_t)n * (n + 8) * (size_t)M.meta(B + ".singleAttention.heads") * 4;
      const bool canFork = (plBytes < SHARED_MIN) ||
                           (!TIGHT_STACK && lnhTinWanted(C, extraBias, B) && M.meta(B + ".singleAttention.dimension") == 24);
      if (ST_FORK && (!stCaptureOnly || capturingNow()) && !shortPair((size_t)n * n, C) && !STAGES &&
          canFork && lnhTinWanted(C, extraBias, B)) {
        armLnh = [&, B](gout90::FuseTin8& ft) {
          const uint4* w = tin90::lnhPacked(Wh(B + ".singlePairLogitsProjection"), W(B + ".singlePairLogitsNormScale"), W(B + ".singlePairLogitsNormOffset"));
          if (!w) return;
          tin90::lnhFlushDeferred();
          float* pl = singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 3);
          const size_t pairs = (size_t)n * n;
          const bool useSt90Tin = st90Eligible(PAIR16, n, C, (int)M.meta(B + ".singleAttention.heads"),
                                               (int)M.meta(B + ".singleAttention.dimension"), seqMask);
          ft.lnhW = w;
          ft.lnhOut = useSt90Tin ? nullptr : pl;
          ft.lnhOut16 = useSt90Tin ? reinterpret_cast<half*>(pl) : nullptr;
          ft.lnhStride = (long long)(useSt90Tin ? ((pairs + 7) & ~size_t(7)) : ((pairs + 3) & ~size_t(3)));
          ft.beforeLaunch = []() { tin90::lnhFlushDeferred(); singleTrackJoin(); };
          preLnhPl = pl;
        };
      }
    }
  }
  pairUpdates<T>(pair, pairMask, n, C, B, swap, divide, 4, shortPair((size_t)n * n, C), nextOutPre, armLnh);
  if (heads12) TRANS_HEADS.arm = nullptr;
  if (gout90::FUSE_TIN8.lnhDone && preLnhPl) {
    gout90::FUSE_TIN8.lnhDone = false;
    auto forkRest = [=](float* pl) {
      CK(cudaEventRecord(stEvent(0), STREAM));
      {
        Side side(stEvent(0), stEvent(1));
        SCRATCH_NS = "@side";
        singleTrack<T>(single, pair, seqMask, n, C, Cs, B, extraBias, -1, 2, pl);
        SCRATCH_NS = nullptr;
        side.join(false);
      }
      ST_PENDING = true;
    };
    const int dMode = tin90::stDeferMode(true, n);
    if (dMode > 0) {
      tin90::LNH.deferredFork = [=]() { forkRest(preLnhPl); };
      tin90::LNH.deferMode = dMode;
    } else {
      forkRest(preLnhPl);
    }
    return;
  }
#else
  pairUpdates<T>(pair, pairMask, n, C, B, swap, divide, 4, shortPair((size_t)n * n, C));
  if (heads12) TRANS_HEADS.arm = nullptr;
#endif
  scheduleSingleTrack<T>(pair, single, seqMask, n, C, Cs, B, extraBias);
  if (heads12 && TRANS_HEADS.made) { fprintf(stderr, "a transition's pair logits were made and not read\n"); lfExit(1); }
}
#else
;
#endif
template <class T>
void pairformerBlock(Trunk& t, int k
#if LF_GT3_TIN8 || LF_ROWCOL8
                     , const std::string& nextB = ""
#endif
                     )
#if LF_BODY_T
{
  if (sharded(t)) {        // several GPUs: this rank's slab
    const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
    sh::pairUpdates<T>(*t.zS, t.zTS, "sh.zT", t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
    singleTrack<T>(t.single, t.pair, t.seqMask, t.n, t.C, t.Cs, B, nullptr, t.shardLo); stage("single");
    return;
  }
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
  pair_mla::beginBlock(t.pass - 1, k);
#endif
  pairformerBlockAt<T>(t.pair, t.single, t.pairMask, t.seqMask, t.n, t.C, t.Cs,
                       "trunk.pairformerBlocks." + std::to_string(k), t.swap, t.divide
#if LF_GT3_TIN8 || LF_ROWCOL8
                       , nullptr, nextB
#endif
                       );
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
  pair_mla::endBlock();
#endif
}
#else
;
#endif

// Mol-1's width adapters (PairformerWidthAdapter): pair rows through a bias-free linear into a pair of another width
// - not added, the output IS the new pair - in row chunks, at the pair's storage (bf16 under t.p16) on both sides
template <class PT, class T>
__global__ void pairRowsToK(const float* pair, size_t at, T* out, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = fromF<T>(pairLd<PT>(pair, at + i));
}
#else
;
#endif
template <class PT>
__global__ void pairRowsFromK(const float* x, float* pair, size_t at, size_t n)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pairSt<PT>(pair, at + i, x[i]);
}
#else
;
#endif
template <class T>
inline void pairWidthLinear(const float* src, float* dst, bool p16, size_t rows, int in, int out, const std::string& w) {
  if constexpr (std::is_same_v<T, float>) if (!p16) { linear<float, float>(src, dst, rows, in, out, w); return; }
  const size_t per = std::max<size_t>(1, std::min(rows, CHUNK / std::max(in, out)));
  T* x = scratch<T>("pw.x", per * in);
  float* y = scratch<float>("pw.y", per * out);
  // ToK consumes the entire source chunk into x before FromK writes any of it back.
  // In place, shrinking ends before the next unread row. Growing starts above the
  // unread prefix when we visit the same chunks in reverse, partial tail first.
  const bool reverse = LF_MOL1_NARROW_INPLACE && src == dst && out > in;
  for (size_t offset = 0; offset < rows; offset += per) {
    const size_t a = reverse ? (rows - 1) / per * per - offset : offset;
    const size_t r = std::min(per, rows - a);
    WITH_PT(p16, pairRowsToK<PT, T><<<blocks(r * in), 256, 0, STREAM>>>(src, a * in, x, r * in));
    linear<T, float>(x, y, r, in, out, w);
    WITH_PT(p16, pairRowsFromK<PT><<<blocks(r * out), 256, 0, STREAM>>>(y, dst, a * out, r * out));
  }
}

// ---------------------------------------------------------------- distogram
// the half logits of `rows` pair rows: one linear (+ a trained bias: OpenDDE, boltz2, ...), or chai-1's MLP head
// (LN, gelu(z W1 + b1), then W2 + b2; sokrypton/chai-lab@dgram), in row chunks
__global__ void biasGeluRowsK(float* y, const float* b, size_t rows, int C)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) { float v = y[t] + b[t % C]; y[t] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); }
}
#else
;
#endif
inline void distogramHalf(const float* pair, float* half_, size_t rows, int C, int bins) {
  const std::string D = "trunk.distogram.";
  if (hasW(D + "hidden")) {
    int Hd = (int)(lenW(D + "hiddenBias"));
    size_t per = std::max<size_t>(1, std::min(rows, CHUNK / std::max(C, Hd)));
    float* ln = scratch<float>("disto.ln", per * C); float* h = scratch<float>("disto.hidden", per * Hd);
    for (size_t r0 = 0; r0 < rows; r0 += per) {
      size_t r = std::min(per, rows - r0);
      layerNorm2<float, float>(pair + r0 * C, ln, r, C, D + "inputLayerNormScale", D + "inputLayerNormOffset");
      linear<float, float>(ln, h, r, C, Hd, D + "hidden");
      biasGeluRowsK<<<blocks(r * Hd), 256, 0, STREAM>>>(h, W(D + "hiddenBias"), r, Hd);
      linear<float, float>(h, half_ + r0 * bins, r, Hd, bins, D + "halfLogits");
    }
  } else {
    linear<float, float>(pair, half_, rows, C, bins, D + "halfLogits");
  }
  // (a bias is in each half, so twice in the symmetrised logit - what those checkpoints were trained with)
  if (hasW(D + "halfLogitsBias")) launchAddBiasK(half_, W(D + "halfLogitsBias"), rows, bins);
}
// ...from a bf16 pair (t.p16): its rows converted a chunk at a time
inline void distogramHalfP(const float* pair, bool p16, float* half_, size_t rows, int C, int bins) {
  if (!p16) { distogramHalf(pair, half_, rows, C, bins); return; }
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / C));
  float* f = scratch<float>("disto.f32", per * C);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0), elems = r * C;
    pairRowsF32K<<<blocks((elems & 3) == 0 ? (elems >> 2) : elems), 256, 0, STREAM>>>(reinterpret_cast<const P16*>(pair) + r0 * C, f, elems);
    distogramHalf(f, half_ + r0 * bins, r, C, bins);
  }
}
// chai-1 symmetrises by the MEAN: (half + half^T) / 2
inline float distogramSymScale() { return M.flag("trunk.dialect.mlpDistogram") ? 0.5f : 1.f; }
// logits[i][j] = half[i][j] + half[j][i] (symmetriseK, elementwise.cuh)
inline void distogram(Trunk& t, float* logits) {
  int bins = (int)M.meta("trunk.distogram.bins");
  size_t pairs = (size_t)t.n * t.n;
  float* half_ = scratch<float>("disto.half", pairs * bins);
  distogramHalfP(t.pair, t.p16, half_, pairs, t.C, bins);
  symmetriseK<<<blocks(pairs * bins), 256, 0, STREAM>>>(half_, logits, t.n, bins);
  if (distogramSymScale() != 1.f) scaleK<<<blocks(pairs * bins), 256, 0, STREAM>>>(logits, distogramSymScale(), pairs * bins);
}
// P(distance under the pair's contact threshold): the softmax mass of the first contactBins[ij]
// bins (shared/af3/featurise/contact-classes.js), masked
__global__ void contactProbsK(const float* logits, const int* contactBins, const float* pairMask, float* out,
                              size_t pairs, int bins)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= pairs) return;
  const float* l = logits + ij * bins;
  float mx = -INFINITY;
  for (int b = 0; b < bins; ++b) mx = fmaxf(mx, l[b]);
  float total = 0.f, contact = 0.f;
  for (int b = 0; b < bins; ++b) { float p = expf(l[b] - mx); total += p; if (b < contactBins[ij]) contact += p; }
  out[ij] = pairMask[ij] * contact / total;
}
#else
;
#endif
// --recycle-tolerance: the RMS change of the distance each pair's distogram predicts, the page's criterion
// (shared/af3/feature-convergence.js, expectedDistances and distanceChange): the expectation over the bin centres - the
// open first and last bins at their breaks - written over `prev`, the squared change summed into acc
__global__ void distogramChangeK(const float* logits, float* prev, double* acc, unsigned long long* nonFinite,
                                 size_t pairs, int bins, bool first)
#if LF_OWN(0)
{
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  float sq = 0.f;
  bool bad = false;
  if (ij < pairs) {
    const float* l = logits + ij * (size_t)bins;
    const bool dde = bins == 96;   // OpenDDE (v1 and v2): 96 bins over [2.25, 25.75] A
    const float fb = dde ? 2.25f : 2.3125f, lb = dde ? 25.75f : 21.6875f;
    float mx = -INFINITY;
    for (int b = 0; b < bins; ++b) {
      float v = l[b];
      if (!isfinite(v)) bad = true;
      else mx = fmaxf(mx, v);
    }
    float d = NAN;
    if (!bad && isfinite(mx)) {
      float total = 0.f, weighted = 0.f;
      for (int b = 0; b < bins; ++b) {
        float centre = b == 0 ? fb : b == bins - 1 ? lb : fb + (lb - fb) * (b - 0.5f) / (bins - 2);
        float p = expf(l[b] - mx);
        if (!isfinite(p)) { bad = true; break; }
        total += p; weighted += p * centre;
      }
      if (!bad && isfinite(total) && total > 0.f && isfinite(weighted)) {
        float q = weighted / total;
        if (isfinite(q)) d = q;
        else bad = true;
      } else {
        bad = true;
      }
    } else {
      bad = true;
    }
    if (!first) {
      float pv = prev[ij];
      if (!isfinite(pv) || bad) {
        bad = true;
      } else {
        float dd = d - pv;
        float dd2 = dd * dd;
        if (isfinite(dd2)) sq = dd2;
        else bad = true;
      }
    }
    prev[ij] = d;
  }
  const unsigned int badMask = __ballot_sync(~0u, bad);
  if ((threadIdx.x & 31) == 0 && badMask) atomicAdd(nonFinite, (unsigned long long)__popc(badMask));
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
  if ((threadIdx.x & 31) == 0 && sq > 0.f) atomicAdd(acc, (double)sq);
}
#else
;
#endif
// this pass's change in angstroms (pass 0: none, -1; INFINITY on non-finite or invalid geometry)
LF_ONCE_T double distogramChange(Trunk& t, int pass)
#if LF_BODY_T
{
  int bins = (int)M.meta("trunk.distogram.bins");
  if (t.n <= 0 || bins <= 2) return INFINITY;
  if ((size_t)t.n > SIZE_MAX / (size_t)t.n) return INFINITY;
  size_t pairs = (size_t)t.n * (size_t)t.n;
  if (pairs == 0 || pairs > SIZE_MAX / (size_t)bins) return INFINITY;
  float* logits = scratch<float>("disto.logits", pairs * (size_t)bins);
  distogram(t, logits);
  float* prev = scratch<float>("disto.expected", pairs);
  double* acc = scratch<double>("disto.change", 1);
  unsigned long long* nonFinite = scratch<unsigned long long>("disto.nonfinite", 1);
  CK(cudaMemsetAsync(acc, 0, sizeof(double), STREAM));
  CK(cudaMemsetAsync(nonFinite, 0, sizeof(unsigned long long), STREAM));
  distogramChangeK<<<blocks(pairs), 256, 0, STREAM>>>(logits, prev, acc, nonFinite, pairs, bins, pass == 0);
  double sum = 0.0;
  unsigned long long badPairs = 0ull;
  CK(cudaMemcpyAsync(&sum, acc, sizeof(double), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(&badPairs, nonFinite, sizeof(unsigned long long), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  // A bad pair invalidates this comparison silently. Two later finite changes
  // below tolerance can still stop recycling. Inspect badPairs when diagnosing this.
  if (badPairs != 0ull || !std::isfinite(sum) || sum < 0.0) return INFINITY;
  if (pass == 0) return -1.0;
  const double rms = std::sqrt(sum / (double)pairs);
  return std::isfinite(rms) ? rms : INFINITY;
}
#else
;
#endif
// 🔴 THE CONTACT THRESHOLDS, CUT AGAINST THIS MODEL'S OWN DISTOGRAM. The exporter sends each token's contact
// class (shared/af3/featurise/contact-classes.js) and the bins are counted here, by the page's rule
// (shared/heads/contact-threshold.js contactBinsByPair, af3ContactBins) over THIS bundle's bin count - which
// differs by family (64; rosettafold3 65; OpenDDE 96). It used to be counted in the exporter against
// AlphaFold 3's float32 bundle whatever folded, so OpenDDE's and rf3's contact maps were cut on a 64-bin grid.
constexpr int CONTACT_CLASSES = 23;          // nucleic, ligand, the 20 amino acids in AF3 order, other protein
inline float contactAngstroms(int a, int b) {
  static const float LIGAND_PROTEIN[20] = {5, 8, 7, 7, 6, 7, 7, 5, 8, 6, 7, 7, 8, 8, 6, 6, 6, 7, 8, 6};
  auto kind = [](int c) { return c == 0 ? 0 : c == 1 ? 1 : 2; };       // nucleic, ligand, protein
  int ka = kind(a), kb = kind(b);
  if (ka == 1 && kb == 2 && b >= 2 && b < 22) return LIGAND_PROTEIN[b - 2];
  if (kb == 1 && ka == 2 && a >= 2 && a < 22) return LIGAND_PROTEIN[a - 2];
  static const float BY_KIND[3][3] = {{9, 7, 10}, {7, 5, 7}, {10, 7, 8}};   // [nucleic, ligand, protein]^2
  return BY_KIND[ka][kb];
}
__global__ void contactBinsK(const int* classes, const int* table, int* out, int n)
#if LF_OWN(0)
{
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n) return;
  out[t] = table[classes[t / n] * CONTACT_CLASSES + classes[t % n]];
}
#else
;
#endif
inline const int* contactBinsDevice(int n, int bins) {
  // AF3's distogram breaks (shared/af3/trunk/distogram-bins.js binEdges), as float32, for `bins` bins
  // (OpenDDE's run from 2.25 to 25.75 A: opendde/config/model_base.py)
  const bool dde = M.flag("trunk.dialect.structuralTokens");
  const double first = dde ? 2.25 : 2.3125, last = dde ? 25.75 : 21.6875;
  std::vector<float> breaks(bins - 1);
  for (int i = 0; i < bins - 1; ++i) breaks[i] = (float)(first + (last - first) * i / (double)(bins - 2));
  double spacing = (double)breaks[bins - 2] - (double)breaks[bins - 3];
  auto top = [&](int bin) { return bin < bins - 1 ? (double)breaks[bin] : (double)breaks[bins - 2] + spacing; };
  int table[CONTACT_CLASSES * CONTACT_CLASSES];
  for (int a = 0; a < CONTACT_CLASSES; ++a)
    for (int b = 0; b < CONTACT_CLASSES; ++b) {
      double angstroms = contactAngstroms(a, b);
      int count = 0;
      while (count <= bins - 1 && top(count) <= angstroms + 1e-3) ++count;
      table[a * CONTACT_CLASSES + b] = count;
    }
  int* tableDev = scratch<int>("contact.table", CONTACT_CLASSES * CONTACT_CLASSES);
  CK(cudaMemcpyAsync(tableDev, table, sizeof(table), cudaMemcpyHostToDevice, STREAM));
  int* out = scratch<int>("contact.bins", (size_t)n * n);
  contactBinsK<<<blocks((size_t)n * n), 256, 0, STREAM>>>(Idev("batch.contactClasses"), tableDev, out, n);
  return out;
}
// Suggested by AHMED (Ahmed Selim Üzüm), adapted from WARP's opus-55-opt-h100 at 3dd787d6.
// Only for the output contact map. Symmetrising before the TF32 projection changes rounding.
// Recycle convergence, saved distograms and frames still compute the full logits.
#ifndef LF_DISTO_CONTACT_FUSED
#define LF_DISTO_CONTACT_FUSED 0
#endif
#if LF_DISTO_CONTACT_FUSED
template <class PT>
__global__ void __launch_bounds__(128, 2)
distogramContactFused64K(const float* __restrict__ pair,
                         const float* __restrict__ W,        // [128, 64] row-major FP32
                         const float* __restrict__ bias,     // [64] or nullptr
                         float symScale,
                         const int* __restrict__ contactBins,
                         const float* __restrict__ pairMask,
                         float* __restrict__ out,
                         int n)
#if LF_OWN(0)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int W_STRIDE = 132;
  constexpr int X_STRIDE = 36;
  __shared__ uint32_t sW[64][W_STRIDE];
  __shared__ uint32_t sX[4][16][X_STRIDE];
  __shared__ float sBias[64];

  auto cvtTf32 = [](float v) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
  };

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tig = lane & 3;

  if (tid < 64) sBias[tid] = bias ? (2.f * bias[tid]) : 0.f;
  for (int idx = tid; idx < 128 * 64; idx += 128) {
    sW[idx & 63][idx >> 6] = cvtTf32(W[idx]);
  }
  __syncthreads();

  const int nb = (n + 15) >> 4;
  const int totalBlks = (nb * (nb + 1)) >> 1;

  for (int blk = (int)blockIdx.x; blk < totalBlks; blk += (int)gridDim.x) {
    const int rev = totalBlks - 1 - blk;
    int t = (int)(0.5f * (sqrtf(8.f * (float)rev + 1.f) - 1.f));
    while (((t + 1) * (t + 2)) / 2 <= rev) ++t;
    while ((t * (t + 1)) / 2 > rev) --t;
    const int bi = nb - 1 - t;
    const int bj = nb - 1 - (rev - ((t * (t + 1)) >> 1));
    const int iBase = bi << 4;
    const int jBase = bj << 4;

    for (int rr = warp; rr < 16; rr += 4) {
      const int i = iBase + rr;
      if (i >= n) continue;

      float d[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f; }

      for (int kBase = 0; kBase < 128; kBase += 32) {
        // Each group of four lanes fills two rows of 32 channels. pairLd4 indexes
        // elements of PT and supports both 16-bit residuals and float storage.
#pragma unroll
        for (int step = 0; step < 2; ++step) {
          const int c = (step << 3) + groupID;
          const int j = jBase + c;
#pragma unroll
          for (int k = 0; k < 32; k += 16) {
            const int off = k + (tig << 2);
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
            if (j < n) {
              a = pairLd4<PT>(pair, ((size_t)i * n + j) * 128 + kBase + off);
              b = pairLd4<PT>(pair, ((size_t)j * n + i) * 128 + kBase + off);
            }
            sX[warp][c][off    ] = cvtTf32(a.x + b.x);
            sX[warp][c][off + 1] = cvtTf32(a.y + b.y);
            sX[warp][c][off + 2] = cvtTf32(a.z + b.z);
            sX[warp][c][off + 3] = cvtTf32(a.w + b.w);
          }
        }
        __syncwarp();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          const uint32_t a0 = sX[warp][groupID    ][kk + tig];
          const uint32_t a1 = sX[warp][groupID + 8][kk + tig];
          const uint32_t a2 = sX[warp][groupID    ][kk + tig + 4];
          const uint32_t a3 = sX[warp][groupID + 8][kk + tig + 4];
          const int kg = kBase + kk;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int nIdx = (nt << 3) + groupID;
            const uint32_t b0 = sW[nIdx][kg + tig];
            const uint32_t b1 = sW[nIdx][kg + tig + 4];
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
          }
        }
        __syncwarp();  // Finish reading this tile before any lane refills sX.
      }

      auto finishPair = [&](int c, int hi) {
        const int j = jBase + c;
        const bool valid = (j < n && j >= i);
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int col0 = (nt << 3) + (tig << 1);
          float v0 = (d[nt][hi]     + sBias[col0])     * symScale;
          float v1 = (d[nt][hi + 1] + sBias[col0 + 1]) * symScale;
          d[nt][hi]     = v0;
          d[nt][hi + 1] = v1;
          mx = fmaxf(mx, v0);
          mx = fmaxf(mx, v1);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

        const size_t ij = valid ? ((size_t)i * n + j) : 0;
        const size_t ji = valid ? ((size_t)j * n + i) : 0;
        const int cbIJ = valid ? contactBins[ij] : 0;
        const int cbJI = valid ? ((i == j) ? cbIJ : contactBins[ji]) : 0;
        float total = 0.f, cIJ = 0.f, cJI = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int col0 = (nt << 3) + (tig << 1);
          const float p0 = expf(d[nt][hi]     - mx);
          const float p1 = expf(d[nt][hi + 1] - mx);
          total += p0 + p1;
          if (col0     < cbIJ) cIJ += p0;
          if (col0 + 1 < cbIJ) cIJ += p1;
          if (col0     < cbJI) cJI += p0;
          if (col0 + 1 < cbJI) cJI += p1;
        }
        total += __shfl_xor_sync(0xffffffffu, total, 1); total += __shfl_xor_sync(0xffffffffu, total, 2);
        cIJ   += __shfl_xor_sync(0xffffffffu, cIJ,   1); cIJ   += __shfl_xor_sync(0xffffffffu, cIJ,   2);
        cJI   += __shfl_xor_sync(0xffffffffu, cJI,   1); cJI   += __shfl_xor_sync(0xffffffffu, cJI,   2);
        if (valid && tig == 0) {
          const float inv = 1.f / total;
          out[ij] = pairMask[ij] * cIJ * inv;
          if (i != j) out[ji] = pairMask[ji] * cJI * inv;
        }
      };
      finishPair(groupID,     0);
      finishPair(groupID + 8, 2);
    }
  }
#else
  (void)pair; (void)W; (void)bias; (void)symScale; (void)contactBins; (void)pairMask; (void)out; (void)n;
#endif
}
#else
;
#endif
template <class PT>
inline bool launchContact64(const Trunk& t, const float* w, const float* bias, const int* contactBins,
                            float* out, int tiles) {
  // The program selects a device before each rank starts. No device allocations or attributes
  // are set during capture. Each resident block reuses its weight tile for several pair tiles.
  static const int gridCap = [] {
    int perSm = 0;
    CK(cudaFuncSetAttribute(distogramContactFused64K<PT>, cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, distogramContactFused64K<PT>, 128, 0));
    return gemm16Sms() * std::min(perSm, 4);
  }();
  if (gridCap <= 0) return false;
  distogramContactFused64K<PT><<<std::min(tiles, gridCap), 128, 0, STREAM>>>(
      t.pair, w, bias, distogramSymScale(), contactBins, t.pairMask, out, t.n);
  return true;
}
inline bool launchDistogramContactFused64(const Trunk& t, const int* contactBins, float* out, int bins) {
  if (t.n <= 0 || t.C != 128 || bins != 64 || sharded(t) || !F32_TF32 || capturingNow() ||
      !t.pair || ((uintptr_t)t.pair & 15) || ccOf() < 80 || loadedArch() < 80) return false;
  const std::string D = "trunk.distogram.";
  if (hasW(D + "hidden") || lenW(D + "halfLogits") != 128u * 64u) return false;
  const bool hasBias = hasW(D + "halfLogitsBias");
  if (hasBias && lenW(D + "halfLogitsBias") != 64) return false;
  const size_t nb = ((size_t)t.n + 15) / 16;
  if ((nb + 1) * (nb + 2) > INT_MAX) return false;  // signed triangular indexing in the kernel
  const int tiles = (int)(nb * (nb + 1) / 2);
  const float* w = W(D + "halfLogits");
  const float* bias = hasBias ? W(D + "halfLogitsBias") : nullptr;
  return t.p16 ? launchContact64<P16>(t, w, bias, contactBins, out, tiles)
               : launchContact64<float>(t, w, bias, contactBins, out, tiles);
}
#endif
// Shared by immediate download and the pinned, event-backed copy.
LF_ONCE_T float* contactProbabilitiesDevice(Trunk& t, size_t pairs)
#if LF_BODY_T
{
  int bins = (int)M.meta("trunk.distogram.bins");
  const int* contactBins = contactBinsDevice(t.n, bins);
  float* out = scratch<float>("disto.contact", pairs);
  const bool chunked = shortPair(pairs, t.C);
#if LF_DISTO_CONTACT_FUSED
  if (launchDistogramContactFused64(t, contactBins, out, bins)) return out;
#endif
  if (chunked) {
    // on a card short of room in blocks of rows: a row's symmetrised logit is its own half-logit plus the
    // transposed pair's, so each block projects its rows and the column entries gathered from the pair -
    // never the [pairs, bins] logits whole (9.2 GB at 6000 tokens, twice)
    int n = t.n, C = t.C;
    size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * std::max(C, bins))));
    float* rowsT = scratch<float>("disto.rowsT", (R * n * C * (t.p16 ? 2 : 4) + 3) / 4);   // (bf16 under p16)
    float* a = scratch<float>("disto.half", R * n * bins); float* b = scratch<float>("disto.halfT", R * n * bins);
    for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
      size_t r = std::min(R, (size_t)n - r0), rows = r * n;
      const int e = t.p16 ? 2 : 4;
      const float* own = t.p16 ? reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(t.pair) + r0 * n * C)
                               : t.pair + r0 * n * C;
      distogramHalfP(own, t.p16, a, rows, C, bins);
      gatherTransposedK<<<blocks(rows * C * e / 16), 256, 0, STREAM>>>(t.pair, rowsT, n, C, r0, r, e);
      distogramHalfP(rowsT, t.p16, b, rows, C, bins);
      launchAddK(a, b, rows * bins);
      if (distogramSymScale() != 1.f) scaleK<<<blocks(rows * bins), 256, 0, STREAM>>>(a, distogramSymScale(), rows * bins);
      contactProbsK<<<blocks(rows), 256, 0, STREAM>>>(a, contactBins + r0 * n, t.pairMask + r0 * n,
                                                      out + r0 * n, rows, bins);
    }
    return out;
  }
  float* logits = scratch<float>("disto.logits", pairs * bins);
  distogram(t, logits);
  contactProbsK<<<blocks(pairs), 256, 0, STREAM>>>(logits, contactBins, t.pairMask, out, pairs, bins);
  return out;
}
#else
;
#endif
inline std::vector<float> contactProbabilities(Trunk& t) {
  if (!M.has("batch.contactClasses")) return {};
  const size_t pairs = (size_t)t.n * t.n;
  return download(contactProbabilitiesDevice(t, pairs), pairs);
}
// Async contact probabilities: enqueue the device result, pinned D2H and event without
// blocking the host thread so prepareDiffusion can start immediately and host JSON rendering runs behind diffusion.
// Output contacts only (AHMED). 1 overlaps the side stream with preparation.
// 2 submits the same work on the same stream, but inserts a wait for comparison.
#ifndef LF_CONTACT_OVERLAP
#define LF_CONTACT_OVERLAP 0
#endif
#if LF_CONTACT_OVERLAP < 0 || LF_CONTACT_OVERLAP > 2
#error "LF_CONTACT_OVERLAP must be 0, 1 or 2"
#endif
struct ContactAsyncBuf {
  float* pin = nullptr;
  size_t cap = 0;
  cudaEvent_t ev = nullptr;
  bool recorded = false;
};
inline bool contactProbabilitiesAsync(Trunk& t, ContactAsyncBuf& buf, size_t& outPairs, bool pinFirst = false) {
  outPairs = 0;
  if (!M.has("batch.contactClasses")) return false;
  const size_t pairs = (size_t)t.n * t.n;
  float* out = pinFirst ? nullptr : contactProbabilitiesDevice(t, pairs);
  if (buf.recorded && buf.ev) CK(cudaEventSynchronize(buf.ev));
  if (buf.cap < pairs) {
    if (buf.pin) { float* old = buf.pin; buf.pin = nullptr; buf.cap = 0; CK(cudaFreeHost(old)); }
    CK(cudaMallocHost(&buf.pin, pairs * sizeof(float)));
    buf.cap = pairs;
  }
  if (!buf.ev) CK(cudaEventCreateWithFlags(&buf.ev, cudaEventDisableTiming));
  // On the side stream allocate the pinned destination before queuing the projection.
  if (pinFirst) out = contactProbabilitiesDevice(t, pairs);
  CK(cudaMemcpyAsync(buf.pin, out, pairs * sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaEventRecord(buf.ev, STREAM));
  buf.recorded = true;
  outPairs = pairs;
  return true;
}

// ...on a sharded pair (several GPUs): this rank's rows, their transposed rows the same rows of z^T (one all-to-all
// transpose of the trunk's slab), every rank's probabilities read onto rank 0. Collective; rank 0's result
LF_ONCE_T std::vector<float> contactProbabilitiesSharded(Trunk& t)
#if LF_BODY_T
{
  if (!M.has("batch.contactClasses")) return {};
  const int n = t.n, C = t.C, bins = (int)M.meta("trunk.distogram.bins");
  const int* contactBins = contactBinsDevice(n, bins);
  const size_t slab = (size_t)sh::maxStored(n) * n * C * 2, hp = heldPairs(t), hf = heldFirst(t);
  mg::Shared& zT = mg::shared("sh.ct.zT", slab);
  mg::Shared& outS = mg::shared("sh.ct.out", std::max<size_t>((size_t)sh::maxStored(n) * n, 1) * 4);
  const bool was16 = PAIR16;
  PAIR16 = true;
  sh::transpose(*t.zS, zT, n, C);
  PAIR16 = was16;
  size_t R = std::max<size_t>(1, std::min<size_t>(std::max(t.shardRows, 1), CHUNK / ((size_t)n * std::max(C, bins))));
  float* a = scratch<float>("disto.half", R * n * bins); float* b = scratch<float>("disto.halfT", R * n * bins);
  for (size_t r0 = 0; r0 < (size_t)t.shardRows; r0 += R) {
    size_t r = std::min(R, (size_t)t.shardRows - r0), rows = r * n;
    distogramHalfP(reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(t.pair) + r0 * n * C), true, a, rows, C, bins);
    distogramHalfP(reinterpret_cast<const float*>(reinterpret_cast<const __nv_bfloat16*>(zT.local) + r0 * n * C), true, b, rows, C, bins);
    launchAddK(a, b, rows * bins);
    if (distogramSymScale() != 1.f) scaleK<<<blocks(rows * bins), 256, 0, STREAM>>>(a, distogramSymScale(), rows * bins);
    contactProbsK<<<blocks(rows), 256, 0, STREAM>>>(a, contactBins + hf + r0 * n, t.pairMask + hf + r0 * n,
                                                    (float*)outS.local + r0 * n, rows, bins);
  }
  (void)hp;
  std::vector<float> out;
  mg::fence(); mg::hostFence();
  if (mg::RANK == 0) {
    out.resize((size_t)n * n);
    for (int r = 0; r < mg::WORLD; ++r) {
      int rlo, rhi; sh::rowsOf(n, r, rlo, rhi); const size_t cnt = (size_t)sh::storedRows(n, r) * n;
      if (cnt) CK(cudaMemcpy(out.data() + (size_t)rlo * n, outS.peer[r], cnt * 4, cudaMemcpyDefault));
    }
  }
  mg::release({ "sh.ct." });
  return out;
}
#else
;
#endif

// Mol-1 draws a different number of MSA rows on each pass. Capture only the
// fixed-width part between the two adapters. Keep the draw, MSA and mixer eager.
#ifndef LF_MOL1_NARROW_GRAPH
#define LF_MOL1_NARROW_GRAPH 1
#endif
#if LF_MOL1_NARROW_GRAPH
struct Mol1NarrowGraph {
  cudaGraphExec_t exec = nullptr;
  bool refused = false;
  int launches = 0, recaptures = 0;
#if LF_MOL1_NARROW_GRAPH_SM80 && defined(LF_AF3_MAIN_TU)
  NarrowGridRows80 gridRows80;
#endif
  std::map<std::string, size_t> warm;
  std::map<std::string, std::pair<void*, size_t>> held;
  std::set<int> prevSlots;
  uint64_t releases = 0;
  const float *input = nullptr, *single = nullptr, *pairMask = nullptr, *seqMask = nullptr;

  Mol1NarrowGraph() = default;
  Mol1NarrowGraph(const Mol1NarrowGraph&) = delete;
  Mol1NarrowGraph& operator=(const Mol1NarrowGraph&) = delete;
  ~Mol1NarrowGraph() noexcept { if (exec) cudaGraphExecDestroy(exec); }

  void drop() {
    if (!exec) return;
    CK(cudaGraphExecDestroy(exec));
    exec = nullptr;
    SLOT_CAPTURED.swap(prevSlots);
    if (proc().mem) fprintf(stderr, "  narrow graph: %d launches\n", launches);
  }

  bool valid(const Trunk& t, const float* in) const {
    if (in != input || t.single != single || t.pairMask != pairMask || t.seqMask != seqMask ||
        SCRATCH_RELEASES != releases) return false;
    // A larger intervening MSA can grow a shared scratch slot without
    // incrementing SCRATCH_RELEASES. Check both its address and capacity.
    for (const auto& [name, saved] : held) {
      auto it = SCRATCH.find(name);
      if (it == SCRATCH.end() || it->second != saved) return false;
    }
    return true;
  }

  template<class Body> void run(const Trunk& t, const float* in, Body body) {
    if (exec && !valid(t, in)) {
      // (a drawn MSA can grow a shared scratch slot on a later pass; scratch only grows, so warm and capture
      // again, a few times at most. Without this Protenix-2's graph replayed twice and then ran eagerly.)
      drop();
      if (++recaptures > 4) {
        if (proc().mem) fprintf(stderr, "  narrow graph: changed storage, continuing eagerly\n");
        refused = true;
      } else {
        if (proc().mem) fprintf(stderr, "  narrow graph: changed storage, capturing again (%d)\n", recaptures);
        warm.clear(); held.clear();
      }
    }
    if (refused) { body(); return; }
    // Complete any outstanding single-track work from the eager mixer
    // outside capture. Its inputs are different on every pass.
    if (tin90::LNH.want) tin90::lnhStandalone();
    singleTrackJoin();
    if (!exec) {
#if LF_MOL1_NARROW_GRAPH_SM80 && defined(LF_AF3_MAIN_TU)
      // The owner's warm map below still checks actual slot allocation before capture.
      // A recapture after storage changes must record a fresh set of row counts.
      struct RestoreGridRows {
        NarrowGridRows80* previous = NARROW_GRID_ROWS80;
        ~RestoreGridRows() { NARROW_GRID_ROWS80 = previous; }
      } restoreRows;
      if (warm.empty()) gridRows80.clear();
      NARROW_GRID_ROWS80 = ccOf() == 80 ? &gridRows80 : nullptr;
#endif
      // Collect the actual names (including slot.* and @side) used by this
      // section alone. Preserve the outer pass's accounting as well.
      std::map<std::string, size_t> prefix;
      prefix.swap(SCRATCH_ASKED);
      auto restore = [&] {
        for (const auto& [key, bytes] : prefix) {
          auto& most = SCRATCH_ASKED[key];
          most = std::max(most, bytes);
        }
      };
      if (warm.empty()) {
        body();
        warm = SCRATCH_ASKED;
        restore();
        return;
      }
      // Never grow a buffer during capture. Decline if even an optional
      // request of the eager narrow pass no longer fits.
      for (const auto& [name, bytes] : warm) {
        auto it = SCRATCH.find(name);
        if (it == SCRATCH.end() || !it->second.first || it->second.second < bytes) {
          if (proc().mem) fprintf(stderr, "  narrow graph: scratch %s no longer fits\n", name.c_str());
          refused = true;
          restore();
          body();
          return;
        }
      }
      const bool fork = ST_FORK;
      prevSlots = SLOT_CAPTURED;
      pdlClearPack();
      cudaGraph_t graph = lfCaptureJobGraph(STREAM, body);
      if (!lfInstantiateGraphOrRefuse(&exec, graph, STREAM, true)) {
        if (proc().mem) fprintf(stderr, "  narrow graph: insufficient graph memory\n");
        SLOT_CAPTURED.swap(prevSlots);
        ++SCRATCH_RELEASES;
        refused = true;
        ST_FORK = fork;
        restore();
        body();
        return;
      }
      input = in; single = t.single; pairMask = t.pairMask; seqMask = t.seqMask;
      releases = SCRATCH_RELEASES;
      for (const auto& req : SCRATCH_ASKED) held.emplace(req.first, SCRATCH.at(req.first));
      restore();
    }
    pdlClearPack();
    CK(cudaGraphLaunch(exec, STREAM));
    ++launches;
    ST_FORK = false;   // the graph includes the last block's join
  }
};
#endif

// The whole trunk pass. `onSeam(name, ptr, n)` sees the oracle's seams.
template <class T>
void runTrunk(Trunk& t, const std::function<void(const char*, const float*, size_t)>& onSeam
#if LF_MOL1_NARROW_GRAPH
              , Mol1NarrowGraph* narrowGraph = nullptr
#endif
              )
#if LF_BODY_T
{
  embed<T>(t, onSeam); stage("embed"); memReport("  trunk: embedded");
  size_t pairs = (size_t)t.n * t.n;
  // on a card short of room, the embedder's and template stack's scratch given back before the MSA
  // stack, and the MSA stack's before the pairformer (see shortPair)
  bool tight = shortPair(pairs, t.C);
  // ...and the template stack's own triangle buffers: it runs 64 channels through the unfused path,
  // whose names the 128-channel pairformer never asks for again (4.9 GB at 2620 tokens)
  // (and the target_feat atom encoder's: its pair conditioning and working rows, ~0.5 GB at 1530 tokens, which
  // nothing reads once target_feat is built - the diffusion's encoder allocates its own)
  if (tight) releaseScratch({ "targetFeat.encoder.", "enc.", "apl.", "emb.", "tmpl.", "trib.", "grid.", "mpfa.", "ri.", "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.pg", "tri.centred",
                              "tri.t1", "tri.t2" });
  int msaBlocks = 0; while (M.has("trunk.msaBlocks." + std::to_string(msaBlocks) + ".pairChannels")) ++msaBlocks;
  // helico (msaFree) was trained with no MSA module at all - its blob carries the module's untrained initialisation,
  // which no pass may run (Helico's model/helico.py: `if self.config.use_msa: z = self.msa_module(...)`)
  if (M.flag("trunk.dialect.msaFree")) msaBlocks = 0;
  // boltz2 adds the pre-MSA pair back: its MSA module returns the updated z and the caller adds z
  // (sized at the pair's own width - it was f32 for a bf16 pair, 17.6 GB a rank at 16,549 tokens on 8 - and kept in pinned
  // host memory through the MSA stack where the card is short of room: 8.8 GB of a rank's 6.5 free there)
  void* zIn = nullptr; bool zHost = false;
  const size_t zElems = heldPairs(t) * t.C, zBytes = zElems * (t.p16 ? 2 : 4);
  if (M.flag("trunk.dialect.msaDoubleAddPair")) {
    // (sharded: room for it beside the triangle's whole form, which the MSA stack's blocks make next - asked of the free
    // memory before them, the copy alone fitted and left the triangle 1 GB short)
    // ...and on one GPU, beside the triangle's whole b (bf16) and a parallel block's copy of the pair (chai-1's MSA
    // blocks): asked of the copy alone, chai-1 at 4,080 tokens kept its 8.5 GB here and the MSA stack's triangle then
    // found 6.7 GB free beside it and par.base
    // ...and beside the MSA stack's own working scratch, which the blocks hold while their triangle makes b: the outer
    // product's and the pair transition's rows, 2.25 bytes a channel a pair for boltz2 (10.6 GB at 6,080 tokens) and
    // 4.4 with chai-1's grouped outer product (7.8 GB at 3,712). Asked without them, boltz2 kept its 9.5 GB copy on a
    // 40 GB A100 at 6,080 tokens and the triangle found 6.6 GB free beside it (2026-12-01)
    const bool grouped = M.flag("trunk.dialect.groupedOuterProduct");
    const size_t beside = sharded(t) ? sh::wholeFormBytes(t.n, t.C, t.p16 ? 2 : 4)
      : (size_t)((double)t.n * t.n * t.C * (2 + (grouped ? 4.5 : 2.3))) + (grouped ? zBytes : 0);
    zHost = !lever("msa.prePairOnCard", zBytes + beside);
    if (zHost) {
      static LF_TLS void* host = nullptr; static LF_TLS size_t have = 0;
      if (have < zBytes) {
        if (host) { void* old = host; host = nullptr; have = 0; CK(cudaFreeHost(old)); }
        if (cudaMallocHost(&host, zBytes) != cudaSuccess) {
          fprintf(stderr, "cannot pin %.2f GB of host memory for boltz2's pre-MSA pair\n", zBytes / 1e9); lfExit(1);
        }
        have = zBytes;
      }
      zIn = host;
    } else zIn = scratch<char>("trunk.zBeforeMsa", zBytes);
    CK(cudaMemcpyAsync(zIn, t.pair, zBytes, cudaMemcpyDefault, STREAM));
  }
  t.opmNormPass = -1; t.keyMaskPass = -1;
  for (int k = 0; k < msaBlocks; ++k) msaBlock<T>(t, k, k + 1 == msaBlocks);
  if (zIn && !zHost) WITH_PT(t.p16, pairAddK<PT, PT><<<blocks((zElems & 3) == 0 ? (zElems >> 2) : zElems), 256, 0, STREAM>>>(t.pair, reinterpret_cast<const PT*>(zIn), zElems));
  else if (zIn) WITH_PT(t.p16, {
    const size_t per = std::min(zElems, CHUNK);
    PT* back = scratch<PT>("trunk.zBack", per);
    for (size_t e0 = 0; e0 < zElems; e0 += per) {
      const size_t e = std::min(per, zElems - e0);
      CK(cudaMemcpyAsync(back, reinterpret_cast<const PT*>(zIn) + e0, e * sizeof(PT), cudaMemcpyHostToDevice, STREAM));
      pairAddK<PT, PT><<<blocks((e & 3) == 0 ? (e >> 2) : e), 256, 0, STREAM>>>(reinterpret_cast<float*>(reinterpret_cast<PT*>(t.pair) + e0), back, e);
    }
    releaseScratch({ "trunk.zBack" });
  });
  memReport("  trunk: MSA stack");
  if (tight) releaseScratch({ "msaatt.", "opm.",
#if LF_OPM_HAD64_I8
                              opmhad64_i8::workKey,
#endif
                              "gopm.", "trunk.zBeforeMsa", "trib." });
  onSeam("z_after_msa", t.pair, pairs * t.C);
  int blocks_ = 0; while (M.has("trunk.pairformerBlocks." + std::to_string(blocks_) + ".singleChannels")) ++blocks_;
  int mixer = 0; while (M.has("trunk.pairMixerBlocks." + std::to_string(mixer) + ".singleChannels")) ++mixer;
  if (!mixer) onSeam("trunk_in_single", t.single, (size_t)t.n * t.Cs);    // (Mol-1's is after its PairMixer, as the reference taps it)
  PAIR16 = t.p16;                // (the pair's storage is bf16 for the whole fold: t.p16)
  // (...and a Hopper card, measured on a GH200 - AF3_ST_FORK=0/1 on any card)
  static const int stForkEnv = -1;
  // (on Hopper it forks only inside a captured pass - singleTrack's caller: an eager launch on the second stream cost the
  // diffusion 17 ms a fold there. Whole folds on a GH200, off / on: AlphaFold 3 337.6 / 335.7 ms at 261 tokens, 640.7 / 639.4 at
  // 512; Boltz-2 401.7 / 398.0 and 783.8 / 782.2; nothing below 200 tokens, where the pass is not captured)
  ST_FORK = !sharded(t) && (stForkEnv >= 0 ? stForkEnv != 0 : (ccMajor() == 8 || ccMajor() == 12 || hopperKernels()));
  if (mixer) {
    // Mol-1: eight PairMixer blocks at the pair's width, then the pairformer at its own narrower one between two
    // bias-free adapters. The full pair is discarded on the way in and rewritten on the way out.
    if (sharded(t)) { fprintf(stderr, "Mol-1's split trunk has no several-GPU form yet\n"); lfExit(1); }
    for (int k = 0; k < mixer; ++k)
      pairformerBlockAt<T>(t.pair, t.single, t.pairMask, t.seqMask, t.n, t.C, t.Cs,
                           "trunk.pairMixerBlocks." + std::to_string(k), t.swap, t.divide);
    memReport("  trunk: PairMixer");
    const int Cn = (int)M.meta("trunk.trunkPairChannels");
    const size_t narrowWords = (pairs * Cn * (t.p16 ? 2 : 4) + 3) / 4;
    float* narrow = nullptr;
#if LF_MOL1_MSA_NARROW
    // The MSA stack has finished. trunkPairOut consumes narrow on STREAM before
    // the next draw or embed overwrites t.msa. Keep ownership with trunkMsa.
    // Capacity follows the complete allocation, independent of this pass's draw.
    if (t.allowMsaNarrow && tight && Cn == 320 && t.msa && t.Smax > 0 && t.Cm == 192 &&
        narrowWords <= (size_t)t.Smax * t.n * t.Cm / (t.m16 ? 2 : 1) && !capturingNow()) {
      narrow = t.msa;
      if (proc().mem) fprintf(stderr, "  Mol-1 narrow pair in MSA: %zu bytes\n", narrowWords * sizeof(float));
    }
#endif
#if LF_MOL1_NARROW_INPLACE
    if constexpr (std::is_same_v<T, half>) {
      if (!narrow && t.allowInPlaceNarrow && tight && t.p16 && t.C == 448 && Cn == 320 && !capturingNow()) {
        singleTrackJoin();  // No PairMixer reader may outlive its wide input.
        narrow = t.pair;
        if (proc().mem) fprintf(stderr, "  Mol-1 narrow pair in place: %zu bytes\n", narrowWords * sizeof(float));
      }
    }
#endif
    if (!narrow) narrow = scratch<float>("trunk.narrowPair", narrowWords);
    pairWidthLinear<T>(t.pair, narrow, t.p16, pairs, t.C, Cn, "trunk.trunkPairIn");
    onSeam("trunk_in_pair", narrow, pairs * Cn);
    onSeam("trunk_in_single", t.single, (size_t)t.n * t.Cs);
#if LF_MOL1_NARROW_GRAPH
    auto narrowBlocks = [&] {
#endif
    for (int k = 0; k < blocks_; ++k)
      pairformerBlockAt<T>(narrow, t.single, t.pairMask, t.seqMask, t.n, Cn, t.Cs,
                           "trunk.pairformerBlocks." + std::to_string(k), t.swap, t.divide);
    // (the last block's single track may still be on the second stream: joined here, as the other models' is below)
    if (tin90::LNH.want) tin90::lnhStandalone();
    ST_FORK = false; singleTrackJoin();
#if LF_MOL1_NARROW_GRAPH
    };
    if (narrowGraph && Cn == 320 && blocks_ == 40 && !tight && !TIGHT_STACK && !capturingNow())
      narrowGraph->run(t, narrow, narrowBlocks);
    else narrowBlocks();
#endif
    onSeam("trunk_out_pair", narrow, pairs * Cn);
    pairWidthLinear<T>(narrow, t.pair, t.p16, pairs, Cn, t.C, "trunk.trunkPairOut");
    PAIR16 = false;
    memReport("  trunk: pairformer");
    // (given back only where a pass gives its stages' scratch back: a recycle pass may be a captured graph)
    if (tight) releaseScratch({ "trunk.narrowPair", "pw.", "tri.", "trib.", "grid.", "mpfa.", "ri.", "tr.", "st." });
    onSeam("pair", t.pair, pairs * t.C);
    onSeam("single", t.single, (size_t)t.n * t.Cs);
    return;
  }
  int k = 0;
  if constexpr (std::is_same_v<T, half>) {
#if LF_CHAI_PING_SM89 && LF_TRIOUT_VST12 && !LF_REG_STAGES && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && !LF_TRI_WIDE_ADA && !LF_TRI8_WIDE_SM89 && !(LF_TRIOUT80_F16_EXT & 1)
    // The full-width outgoing triangle from triangle<half>, with distinct input and output.
    if (blocks_ >= 2 && ccOf() == 89 && tri90::smCount() == 142 && M.flag("trunk.dialect.parallelPairformer") &&
        t.C == 256 && PAIR16 && fp8Tensor() && !sharded(t) && !TIGHT_STACK && !shortPair(pairs, t.C) &&
        t.n >= FUSED_WIDE_MIN_TOKENS && fitsSmem(wideTriFitsSmem(t.C)) && wideTriInWarps(t.C) == TRIIN_ROUNDED) {
      constexpr int C = 256, WI = TRIIN_ROUNDED;
      using F8 = __nv_fp8_e4m3;
      constexpr auto in = triIn256For<C, WI, F8, P16>();
      constexpr auto out = triangleOutK<C, 4, P16, 32, P16, false, P16, 2, half, true, false>;
      constexpr size_t si = wideTriInSmemW(C, WI), so = triangleOutSmem<C, 4, P16, 16, P16>();
      static LF_TLS bool ready = false;
      if (!ready && !capturingNow()) {
        cudaFuncAttributes a{};
        CK(cudaFuncGetAttributes(&a, out));
        if (a.ptxVersion == 89 && fitsSmem(so)) {
          smemAttr(in, (int)si); smemAttr(out, (int)so); ready = true;
        }
      }
      const int n = t.n, np = trianglePlaneSize(n, C);
      const size_t cs = (size_t)np * np;
      float* src = t.pair;
      float* dst = scratch<float>("par.base", pairs * C / 2);
      for (; ready && k < (blocks_ & ~1); ++k) {
        const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
        const std::string pre = B + ".triangleMultiplicationOutgoing";
#if LF_PAIR_MLA
        pair_mla::beginBlock(t.pass - 1, k);
#endif
        if (isDeadTriangle(pre) || triangleBiased(pre) || lenW(pre + ".projection") != 2 * C * C || live::planes(pre, C) != C) {
          CK(cudaMemcpyAsync(dst, src, pairs * C * sizeof(P16), cudaMemcpyDeviceToDevice, STREAM));
          triangle<T>(dst, t.pairMask, n, C, pre, true, t.divide);
        } else {
          auto* p = scratch<P16>("tri.pbf", cs * C);
          auto* a = scratch<F8>("tri.a8", cs * C);
          auto* b = scratch<F8>("tri.b8", cs * C);
          auto* g = scratch<half>("tri.t2whole", cs * C);
          const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
          in<<<(unsigned)((cs + 255) / 256), 32 * WI, si, STREAM>>>(
            src, MASK_ALL_ONES ? nullptr : t.pairMask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
            wt, a, b, g, n, np, cs, nullptr, RectMap{}, false LF_TRIIN_NO_OVF);
          triContractTN(np, cs, C, t.divide ? 1.f / n : 1.f, a, b, p, true, 0, C);
          out<<<(unsigned)((cs + 63) / 64), 128, so, STREAM>>>(
            p, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), triangleOutTiles(Wh(pre + ".outputProjection"), C, 32),
            g, dst, n, np, src, RectMap{}, C, false);
        }
        RESIDUAL_INTO = dst;
        RESIDUAL_UNTRANSPOSED = false;
        runPairUpdate<T>(PairUpdate::TriIn, src, t.pairMask, n, C, B, t.swap, t.divide, 4);
        {
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
          mx8go12::ChaiJoinGuard chaiJoinGuard;
          chaiJoinGuard.arm(dst, n, C, B + ".pairAttention1", B + ".pairAttention2");
#endif
          for (auto u : {PairUpdate::GridRow, PairUpdate::GridCol}) {
            RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
            runPairUpdate<T>(u, src, t.pairMask, n, C, B, t.swap, t.divide, 4);
          }
        }
        RESIDUAL_UNTRANSPOSED = false;
        runPairUpdate<T>(PairUpdate::Transition, src, t.pairMask, n, C, B, t.swap, t.divide, 4);
        RESIDUAL_INTO = nullptr;
        singleTrack<T>(t.single, src, t.seqMask, n, C, t.Cs, B, nullptr); stage("single");
#if LF_PAIR_MLA
        pair_mla::endBlock();
#endif
        std::swap(src, dst);
      }
    }
#endif
#if LF_CHAI_DUAL_TRI_SM12 && LF_MXFP8_TRIIN_SM12 && !LF_REG_STAGES && LF_MXFP8_TRIIN_1P256_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
    // Check the entire simultaneous working set before taking par.base. A sized entry
    // credits only the part of a held slot this operation can actually use.
    auto dualRoom12 = [&]() {
      if (t.n > 65535) return false;
      const int np = trianglePlaneSize(t.n, 256);
      if (np < t.n || np > 65535 || (np & 15)) return false;
      const size_t plane = (size_t)np * np * 256;
      const size_t ab = plane * sizeof(__nv_fp8_e4m3), pb = plane * sizeof(__nv_bfloat16);
      const size_t gate = plane * sizeof(half), base = pairs * 256 * sizeof(__nv_bfloat16);
      return roomFor(2 * ab + 2 * pb + gate + base + TRI_FP8_WS_LIMIT,
                     { {"tri.pbf2", pb}, {"tri.pbf", pb}, {"tri.a8", ab}, {"tri.b8", ab},
                       {"tri.t2whole", gate}, {"par.base", base}, {"tri.fp8ws", TRI_FP8_WS_LIMIT} });
    };
    // Blackwell (sm_120a / sm_121a): 0-ULP Chai-1 parallelPairformer ping-pong + side-stream singleTrack +
    // dual TriOut/TriIn output fusion with shared-gate t2 skip (eliminates D2D copy, dst RMW, TriIn t2 write/read,
    // 20% of TriIn MMA tiles, and 50% of Wout traffic).
    if (k == 0 && blocks_ >= 2 && (ccOf() == 120 || ccOf() == 121) && M.flag("trunk.dialect.parallelPairformer") &&
        t.C == 256 && PAIR16 && fp8Tensor() && bf16Tensor() && !sharded(t) && !TIGHT_STACK && !shortPair(pairs, t.C) &&
        t.n >= FUSED_WIDE_MIN_TOKENS && fitsSmem(wideTriFitsSmem(t.C)) &&
        fitsSmem(triangleOutSmem<256, 4, __nv_bfloat16, 16, __nv_bfloat16>()) && chai_dt12::readyCached() && dualRoom12()) {
      const int n = t.n;
      constexpr int C = 256;
      const int np8 = trianglePlaneSize(n, C);
      const size_t cs8 = (size_t)np8 * (size_t)np8;
      const size_t abElems8 = triPlaneElements<__nv_fp8_e4m3>(cs8, C, C);
      const size_t pbElems8 = triPlaneElements<__nv_bfloat16>(cs8, C, C);
      const float alpha = t.divide ? 1.f / n : 1.f;
      const float* maskIn = MASK_ALL_ONES ? nullptr : t.pairMask;
      float* src = t.pair;
      float* dst = scratch<float>("par.base", pairs * C / 2);
      struct DualPingGuard {
        ~DualPingGuard() { RESIDUAL_INTO = nullptr; RESIDUAL_UNTRANSPOSED = false; }
      } dualPingGuard;
      for (; k < (blocks_ & ~1); ++k) {
        const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
        const std::string preOut = B + ".triangleMultiplicationOutgoing";
        const std::string preIn  = B + ".triangleMultiplicationIncoming";
#if LF_PAIR_MLA
        pair_mla::beginBlock(t.pass - 1, k);
#endif
        scheduleSingleTrack<T>(src, t.single, t.seqMask, n, C, t.Cs, B, nullptr);
        bool didDual = false;
        if (!fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
            !isDeadTriangle(preOut) && !isDeadTriangle(preIn) &&
            !triangleBiased(preOut) && !triangleBiased(preIn) &&
            lenW(preOut + ".projection") == (size_t)2 * C * C &&
            lenW(preIn  + ".projection") == (size_t)2 * C * C &&
            live::planes(preOut, C) == C && live::planes(preIn, C) == C &&
            chai_dt12::sharedWeightsOk(preOut, preIn)) {
          auto* pb1 = scratch<__nv_bfloat16>("tri.pbf",  pbElems8);
          auto* pb2 = scratch<__nv_bfloat16>("tri.pbf2", pbElems8);
          auto* a8  = scratch<__nv_fp8_e4m3>("tri.a8",   abElems8);
          auto* b8  = scratch<__nv_fp8_e4m3>("tri.b8",   abElems8);
          auto* t2  = scratch<half>("tri.t2whole", cs8 * C);
          if (mx8ti12::run(preOut, src, maskIn, W(preOut + ".leftNormInputScale"), W(preOut + ".leftNormInputOffset"),
                           Wh(preOut + ".projection"), Wh(preOut + ".gate"), Wh(preOut + ".gatingLinear"),
                           a8, b8, t2, n, np8, cs8, C, C, /*tr=*/false, C)) {
            triContractTN(np8, cs8, C, alpha, a8, b8, pb1, true, 0, C);
            if (mx8ti12::run(preIn, src, maskIn, W(preIn + ".leftNormInputScale"), W(preIn + ".leftNormInputOffset"),
                             Wh(preIn + ".projection"), Wh(preIn + ".gate"), Wh(preIn + ".gatingLinear"),
                             a8, b8, /*t2=*/nullptr, n, np8, cs8, C, C, /*tr=*/true, C)) {
              triContractTN(np8, cs8, C, alpha, b8, a8, pb2, true, 0, C);
              const half* wout = triangleOutTiles(Wh(preOut + ".outputProjection"), C, 32);
              didDual = chai_dt12::launchDual256(
                  pb1, pb2, W(preOut + ".centerNormScale"), W(preOut + ".centerNormOffset"),
                  wout, t2, reinterpret_cast<const __nv_bfloat16*>(src),
                  reinterpret_cast<__nv_bfloat16*>(dst), n, np8, STREAM);
              if (didDual) CK(cudaGetLastError());
            }
          }
        }
        RESIDUAL_INTO = dst;
        if (!didDual) {
          CK(cudaMemcpyAsync(dst, src, pairs * C * sizeof(P16), cudaMemcpyDeviceToDevice, STREAM));
          RESIDUAL_UNTRANSPOSED = false;
          triangle<T>(src, t.pairMask, n, C, preOut, true, t.divide);
          runPairUpdate<T>(PairUpdate::TriIn, src, t.pairMask, n, C, B, t.swap, t.divide, 4);
        }
        {
#if LF_MXFP8_GOUT_SM12 && LF_CHAI_JOIN_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
          mx8go12::ChaiJoinGuard chaiJoinGuard;
          chaiJoinGuard.arm(dst, n, C, B + ".pairAttention1", B + ".pairAttention2");
#endif
          for (auto u : {PairUpdate::GridRow, PairUpdate::GridCol}) {
            RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
            runPairUpdate<T>(u, src, t.pairMask, n, C, B, t.swap, t.divide, 4);
          }
        }
        RESIDUAL_UNTRANSPOSED = false;
        runPairUpdate<T>(PairUpdate::Transition, src, t.pairMask, n, C, B, t.swap, t.divide, 4);
        RESIDUAL_INTO = nullptr;
        RESIDUAL_UNTRANSPOSED = false;
#if LF_PAIR_MLA
        pair_mla::endBlock();
#endif
        std::swap(src, dst);
      }
      singleTrackJoin();
    }
#endif
#if LF_CHAI_PING_SM12 && LF_TRIOUT_VST12 && !LF_REG_STAGES && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16 && (!(LF_TRIOUT80_F16_EXT & 2) || LF_TRIOUT80_F16_EXT_AUTO)
    // Blackwell (sm_120a / sm_121a): 0-ULP ping-pong + side-stream singleTrack overlap for Chai-1 parallel pairformer.
    if (k == 0 && blocks_ >= 2 && (ccOf() == 120 || ccOf() == 121) && M.flag("trunk.dialect.parallelPairformer") &&
        t.C == 256 && PAIR16 && fp8Tensor() && !sharded(t) && !TIGHT_STACK && !shortPair(pairs, t.C) &&
        t.n >= FUSED_WIDE_MIN_TOKENS && fitsSmem(wideTriFitsSmem(t.C)) &&
        fitsSmem(triangleOutSmem<256, 4, __nv_bfloat16, 16, __nv_bfloat16>()) && chaiPingSm12Ready()) {
      const int n = t.n;
      constexpr int C = 256;
      float* src = t.pair;
      float* dst = scratch<float>("par.base", pairs * C / 2);
      struct PingGuard {
        ~PingGuard() { TRI_RESIDUAL_FROM_SM12 = nullptr; RESIDUAL_INTO = nullptr; RESIDUAL_UNTRANSPOSED = false; }
      } pingGuard;
      for (; k < (blocks_ & ~1); ++k) {
        const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
        const std::string pre = B + ".triangleMultiplicationOutgoing";
#if LF_PAIR_MLA
        pair_mla::beginBlock(t.pass - 1, k);
#endif
        scheduleSingleTrack<T>(src, t.single, t.seqMask, n, C, t.Cs, B, nullptr);
        if (isDeadTriangle(pre) || triangleBiased(pre) || lenW(pre + ".projection") != (size_t)2 * C * C || live::planes(pre, C) != C) {
          CK(cudaMemcpyAsync(dst, src, pairs * C * sizeof(P16), cudaMemcpyDeviceToDevice, STREAM));
          triangle<T>(dst, t.pairMask, n, C, pre, true, t.divide);
        } else {
          RESIDUAL_INTO = dst;
          RESIDUAL_UNTRANSPOSED = false;
          TRI_RESIDUAL_FROM_SM12 = src;
          triangle<T>(src, t.pairMask, n, C, pre, true, t.divide);
          if (TRI_RESIDUAL_FROM_SM12) {
            TRI_RESIDUAL_FROM_SM12 = nullptr;
            RESIDUAL_INTO = nullptr;
            lfFailJob("LF_CHAI_PING_SM12: triangleOutK<VST> did not consume TRI_RESIDUAL_FROM_SM12");
          }
        }
        RESIDUAL_INTO = dst;
        for (auto u : {PairUpdate::TriIn, PairUpdate::GridRow, PairUpdate::GridCol, PairUpdate::Transition}) {
          RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
          runPairUpdate<T>(u, src, t.pairMask, n, C, B, t.swap, t.divide, 4);
        }
        RESIDUAL_INTO = nullptr;
        RESIDUAL_UNTRANSPOSED = false;
#if LF_PAIR_MLA
        pair_mla::endBlock();
#endif
        std::swap(src, dst);
      }
      singleTrackJoin();
    }
#endif
    // Chai-1 reads the block input five times. Preserve it until singleTrack
    // finishes and accumulate into the other buffer. An even number of blocks
    // puts the result back in t.pair without any full-pair copies. (H100A 1c27657)
    if (blocks_ >= 2 && M.flag("trunk.dialect.parallelPairformer") && !sharded(t) && PAIR16 &&
        t.C == tri90::CZ && !TIGHT_STACK && !shortPair(pairs, t.C) && t.n >= FUSED_WIDE_MIN_TOKENS &&
        (fp8TriHopper() || hopperTriangle16(t.n)) && tri90::use(t.n) && fitsSmem(wideTriFitsSmem(t.C))) {
      float* src = t.pair;
      float* dst = scratch<float>("par.base", pairs * t.C / 2);
      const int np = (fp8TriHopper() || t.n > 320) ? trianglePlaneSize(t.n, t.C) : ((t.n + 15) & ~15);
      static const bool triDualOn = true;
      static const bool triDualTransOn = true;
      for (; k < (blocks_ & ~1); ++k) {
        const std::string B = "trunk.pairformerBlocks." + std::to_string(k);
        scheduleSingleTrack<T>(src, t.single, t.seqMask, t.n, t.C, t.Cs, B, nullptr);
        const bool didDualTri = triDualOn && tri90::smCount() >= 114;
        bool didDualTriTrans = false;
        if (didDualTri) {
          if (fp8TriHopper()) {
            const std::string trPre = B + ".pairTransition";
            const bool canFuseTr = triDualTransOn && t.n >= h90Min() && lenW(trPre + ".transition1") == (size_t)2 * 512 * t.C &&
                                   !lastTrunkTransition(trPre);
            didDualTriTrans = triangle256Dual(src, t.pairMask, t.n, np, B + ".triangleMultiplicationOutgoing",
                                              B + ".triangleMultiplicationIncoming", dst, canFuseTr ? trPre : "");
          } else {
            const std::string trPre = B + ".pairTransition";
            const bool canFuseTr = triDualTransOn && t.n >= h90Min() && lenW(trPre + ".transition1") == (size_t)2 * 512 * t.C;
            didDualTriTrans = triangle256DualBf16(src, t.pairMask, t.n, np, B + ".triangleMultiplicationOutgoing",
                                                  B + ".triangleMultiplicationIncoming", t.divide ? 1.f / t.n : 1.f,
                                                  dst, canFuseTr ? trPre : "");
          }
        } else if (fp8TriHopper()) {
          auto* prod = scratch<__nv_bfloat16>("tri.pbf", (size_t)np * np * t.C);
          triangle256(src, t.pairMask, t.n, np, B + ".triangleMultiplicationOutgoing", true, prod, src, dst);
        } else {
          triangle256Bf16(src, t.pairMask, t.n, np, B + ".triangleMultiplicationOutgoing", true,
                          t.divide ? 1.f / t.n : 1.f, src, dst);
        }
        RESIDUAL_INTO = dst;
        if (!didDualTri) {
          RESIDUAL_UNTRANSPOSED = false;
          runPairUpdate<T>(PairUpdate::TriIn, src, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
        }
        if (!gridAttentionJoined256(src, dst, t.pairMask, t.n, t.C, B + ".pairAttention1", B + ".pairAttention2", t.swap)) {
          for (auto u : {PairUpdate::GridRow, PairUpdate::GridCol}) {
            RESIDUAL_UNTRANSPOSED = u == PairUpdate::GridCol;
            runPairUpdate<T>(u, src, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
          }
        }
        RESIDUAL_UNTRANSPOSED = false;   // (also where the triangles took the transition with them: a later column attention reads it)
        if (!didDualTriTrans) {
          runPairUpdate<T>(PairUpdate::Transition, src, t.pairMask, t.n, t.C, B, t.swap, t.divide, 4);
        }
        RESIDUAL_INTO = nullptr;
        std::swap(src, dst);
      }
      singleTrackJoin();
    }
  }
#if LF_MOL1_NARROW_GRAPH
  // (Protenix-2: the drawn MSA and MC dropout keep its full pass out of a graph, but every pairformer block has
  // fixed shapes, so the 48 blocks replay as one graph, as Mol-1's narrow blocks do above)
  auto pfBlocks = [&, first = k] {
  // If instantiation fails, the same body must start over for the eager pass.
  int k = first;
#endif
#if LF_ADA384_ON
  ada384::loopStart();
  for (; k < blocks_; ++k) {
#if LF_Q8O8_16_FULL
    struct LastBlkGuard { bool prev; ~LastBlkGuard() { bytes16::LAST_BLOCK = prev; } } lastBlk{bytes16::LAST_BLOCK};
    bytes16::LAST_BLOCK = (k + 1 == blocks_);
#endif
    const std::string nextB = (k + 1 < blocks_ && !sharded(t)) ? ("trunk.pairformerBlocks." + std::to_string(k + 1)) : std::string();
    if (!nextB.empty()) ada384::NEXT_B = nextB;
#if LF_GT3_TIN8 || LF_ROWCOL8
    pairformerBlock<T>(t, k, nextB);
#else
    pairformerBlock<T>(t, k);
#endif
  }
  ada384::loopStart();
#else
  for (; k < blocks_; ++k) {
#if LF_Q8O8_16_FULL
    struct LastBlkGuard { bool prev; ~LastBlkGuard() { bytes16::LAST_BLOCK = prev; } } lastBlk{bytes16::LAST_BLOCK};
    bytes16::LAST_BLOCK = (k + 1 == blocks_);
#endif
#if LF_GT3_TIN8 || LF_ROWCOL8
    const std::string nextB = (k + 1 < blocks_ && !sharded(t)) ? ("trunk.pairformerBlocks." + std::to_string(k + 1)) : std::string();
    pairformerBlock<T>(t, k, nextB);
#else
    pairformerBlock<T>(t, k);
#endif
  }
#endif
#if LF_GT3_TIN8 || LF_ROWCOL8
  gout90::FUSE_TIN8 = {};
#endif
#if LF_ROWCOL8
  gout90::ROWCOL8 = {};
#endif
#if LF_ROWCOL16
  gout90::ROWCOL16 = {};
#endif
  if (tin90::LNH.want) tin90::lnhStandalone();
  ST_FORK = false; singleTrackJoin();
#if LF_MOL1_NARROW_GRAPH
  };
  if (narrowGraph && k == 0 && !tight && !TIGHT_STACK && !capturingNow()) narrowGraph->run(t, t.pair, pfBlocks);
  else pfBlocks();
#endif
  PAIR16 = false;
  memReport("  trunk: pairformer");
  // ...and the pair track's own, before the next pass's template stack allocates beside it: held, they
  // put a recycle pass's peak at its embedding (17.71 against 12.88 GB at 1572 tokens)
  if (tight) {
#if LF_GT3_TIN8 || LF_ROWCOL8 || LF_ROWCOL16
    releaseScratch({ "tri.", "trib.", "grid.", "mpfa.", "ri.", "gridrow.", "gridrow16.", "tg.", "attn.vt8", "tr.", "st.", "ada384.", "gt." });
#else
    releaseScratch({ "tri.", "trib.", "grid.", "mpfa.", "ri.", "tg.", "attn.vt8", "tr.", "st.", "ada384." });
#endif
  }
  onSeam("trunk_out_pair", t.pair, pairs * t.C);
  onSeam("single", t.single, (size_t)t.n * t.Cs);
}
#else
;
#endif
