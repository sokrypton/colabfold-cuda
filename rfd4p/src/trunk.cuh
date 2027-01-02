// RFD4-Proteina's trunk (`local_latents_transformer`) on CUDA, held to `cpu/rfd4p/reference.js`.
//
// Per cycle, over `nlayers` layers:
//   s = s + adaScale(PairBiasAttention(adaLN(s, c)), c)         `MultiheadAttnAndTransition`
//   s = s + adaScale(SwiGLU(adaLN(s, c)), c)
//   every `update_pair_repr_every_n` layers, and never on the last:
//   z = PairReprUpdate(s, z)   = hadamard write, triangle out, triangle in, pair transition
//
// 🔴 EVERY NORM HERE IS RMSNorm EXCEPT THE PAIR TRACK'S, WHICH ARE LayerNorm. The trunk's `norm_type`
// is `rmsnorm_torch` and that is what the single track, the conditioning, the QK norm and z_init use;
// the triangle's `layer_norm_in`/`layer_norm_out` and the pair transition's `layer_norm` are genuine
// mean-and-variance LayerNorms with a bias. Mixing them up changes nothing structural and every number.
//
// 🔴 ATTENTION USES `flashGrid<half>` ON THE DEFAULT PATH AND `flashGrid<float>` UNDER `--f32`.
// `flashGrid<float>` is the precise reference path (one thread a query, no log2 domain, no f16 rounding)
// for `--f32` or unsupported head dims; the default f16 kernels pre-multiply the bias by LOG2E and land
// ~1e-3 from the CPU reference (see `pairBiasAttention`).
#pragma once
#include "../../af3/src/kshard.h"
#include "ops.cuh"
#include "fp8.cuh"
#include "pairtrans_i8_80_host.cuh"
#include "lt16.cuh"
#include "../../af3/src/flash.cuh"
#include "pairbias.cuh"
#include "triin.cuh"
#include "triout.cuh"
#include "contr_fp8_sm89.cuh"
#include "contr_fp8_sm12.cuh"

#ifndef LF_RFD4P_PAIR_RECYCLE
#define LF_RFD4P_PAIR_RECYCLE 1
#endif
#ifndef LF_RFD4P_ZCYCLE_TF32
#define LF_RFD4P_ZCYCLE_TF32 0
#endif
#if LF_RFD4P_ZCYCLE_TF32 && LF_RFD4P_PAIR_RECYCLE && LF_RFD4P_FUSE_RECYCLE_INIT
#include "zcycle_tf32.cuh"
#endif

namespace rfd4p {
// (the triangle's padded grid: odd token counts from this many)
#ifndef RFD4P_GRID_FROM
#define RFD4P_GRID_FROM 127
#endif

struct Dims {
  int n = 0, D = 0, P = 0, C = 0, PC = 0, TRI = 0, H = 0, nlayers = 0, everyN = 2;
  int seqF = 0, condF = 0, pairF = 0, pairCondF = 0, classes = 147, latent = 32;
  int nTokenTypes = 7;
  int recycleCondDim = 1;  // nn.recycle.conditioning_dim (1 => canonical 2-state fast path)
  int recycleCondOff = -1; // optional column offset of recycle_remaining in condF
  int normType = 0;     // 0: rmsnorm, 1: layernorm
  int triMultGate = 0;  // 0: sigmoid, 1: silu
  int pairWrite = 0;    // 0: hadamard, 1: outer sum
  bool useTriMult = true, updatePairRepr = true, useQkln = true;
  bool hasSeqReadout = true, hasInsertion = false, hasRecycle = true;
  bool pairOverlay = true;
  std::vector<uint8_t> hasPairUpdate;    // optional per-layer override; empty => everyN schedule
  std::vector<uint8_t> hasPairToSingle;  // optional per-layer override; empty => P > 0
  // Precomputed per-layer triangle bias bits: 0=out in-bias, 1=out g-bias, 2=in in-bias, 3=in g-bias.
  std::vector<uint8_t> triInBiasMask;
  size_t pairs() const { return (size_t)n * n; }
  int dimHead() const { return H > 0 ? D / H : 0; }
  bool layerUpdatesPair(int i) const {
    if (P <= 0) return false;
    if ((size_t)i < hasPairUpdate.size()) return hasPairUpdate[i] != 0;
    return updatePairRepr && i < nlayers - 1 && everyN > 0 && i % everyN == 0;
  }
  bool layerHasPairBias(int i) const {
    if (P <= 0) return false;
    if ((size_t)i < hasPairToSingle.size()) return hasPairToSingle[i] != 0;
    return true;
  }
};

struct Trunk {
  Dims d;
  const float* mask = nullptr;      // [n]
  const float* pairMask = nullptr;  // [n * n]
  // The finished trunk.
  float* bbCa = nullptr;            // [n, 3]
  float* localLatents = nullptr;    // [n, latent]
  float* logits = nullptr;          // [n, classes]
  float* insertion = nullptr;       // [n, n], only when asked
  float* s = nullptr;               // [n, D]
  void* z = nullptr;                // [n * n, P], f32 or half (see `forward`)
};

struct PairWorkspace {
  float* bankA = nullptr;   // rfd4p.cy.norm: >= max(n*D, R*P)*4 bytes
  float* bankB = nullptr;   // rfd4p.cy.delta: >= max(n*D, R*P)*4 bytes
  size_t bankBytes = 0;
  bool valid() const { return bankA && bankB && bankBytes > 0; }
};

inline std::string wn(const std::string& name) { return "w/" + name; }
// A weight the checkpoint may not carry: the triangle's LayerNorms have no bias at all under this
// config (`tri_mult_bias: false`), and the reference reads them with `getOptionalTensorData`.
inline const float* optW(const std::string& name) { return hasW(name) ? W(name) : nullptr; }
inline void addOptBias(float* y, const std::string& name, size_t rows, int C) {
  if (const float* b = optW(name)) addBias(y, b, rows, C);
}
template <class TY = float>
inline void normSingle(const float* x, TY* y, size_t rows, int C, const float* w, const float* b,
                       int normType, float eps = 1e-5f, int ldx = 0, int ldy = 0) {
  if (normType == 1) layerNorm<TY>(x, y, rows, C, w, b, eps, ldx, ldy);
  else rmsNorm<TY>(x, y, rows, C, w, eps, ldx, ldy);
}
template <class TI, class TO>
inline void normSingleIn(const TI* x, TO* y, size_t rows, int C, const float* w, const float* b,
                         int normType, float eps = 1e-5f) {
  if (normType == 1) layerNormIn<TI, TO>(x, y, rows, C, w, b, eps);
  else rmsNormIn<TI, TO>(x, y, rows, C, w, nullptr, eps);
}

// Several `[out, in]` weights stacked along `out`, built once and cached under `key`. A row-major
// `[out, in]` matrix stacks by plain concatenation, so this is a copy and not a layout change - which
// is the whole reason the exporter leaves the checkpoint's orientation alone.
inline std::string stacked(const std::string& key, const std::vector<std::string>& parts) {
  static LF_TLS std::set<std::string> built;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { built.clear(); });
    hooked = true;
  }
  if (!built.count(key)) {
    size_t total = 0;
    for (const auto& part : parts) total += lenW(part);
    float* w = dalloc(total);
    size_t at = 0;
    for (const auto& part : parts) {
      CK(cudaMemcpyAsync(w + at, W(part), lenW(part) * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      at += lenW(part);
    }
    CK(cudaStreamSynchronize(STREAM));
    deviceWeight(key, w, total);
    built.insert(key);
  }
  return key;
}

// ---------------------------------------------------------------- the two conditioned wrappers
//
#ifndef LF_RFD4P_PAIR_INIT
#define LF_RFD4P_PAIR_INIT 1
#endif

#if LF_RFD4P_PAIR_INIT
// One channel per thread to stage the broadcast conditioning, then one pair per warp.
// Keep both RMS reductions in rmsNormRegK<12, true>'s order, including the f32 scale
// between them. Only a stage tap needs the result before the final half rounding.
__global__ void __launch_bounds__(384)
pairInitK(const float* __restrict__ raw, const float* __restrict__ weight,
          const float* __restrict__ gamma, const float* __restrict__ gammaBias,
          const float* __restrict__ beta, const float* __restrict__ mask,
          half* __restrict__ z, float* __restrict__ tap, size_t rows)
#if LF_OWN(0)
{
  constexpr int C = 384, K = C / 32;
  __shared__ float w[C], gate[C], shift[C];
  const int t = threadIdx.x, lane = t & 31;
  w[t] = weight ? weight[t] : 1.f;
  gate[t] = 1.f / (1.f + __expf(-(gamma[t] + (gammaBias ? gammaBias[t] : 0.f))));
  shift[t] = beta[t];
  __syncthreads();

  const size_t row = (size_t)blockIdx.x * (C / 32) + t / 32;
  if (row >= rows) return;
  const size_t base = row * C + lane;
  const bool live = !mask || mask[row] != 0.f;
  float v[K];
  if (live) {
    #pragma unroll
    for (int k = 0; k < K; ++k) v[k] = raw[base + k * 32];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      float sq = 0.f;
      #pragma unroll
      for (int k = 0; k < K; ++k) sq += v[k] * v[k];
      #pragma unroll
      for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
      const float inv = rsqrtf(sq / (float)C + 1e-5f);
      #pragma unroll
      for (int k = 0; k < K; ++k) {
        const int c = k * 32 + lane;
        const float x = v[k] * inv;
        v[k] = pass == 0 ? x * w[c] : fmaf(x, gate[c], shift[c]);
      }
    }
  }
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    const float y = live ? v[k] : 0.f;
    z[base + k * 32] = __float2half(y);
    if (tap) tap[base + k * 32] = y;
  }
}
#else
;
#endif
#endif

struct AdaCond { const float* gamma; const float* gammaBias; const float* beta; };

inline AdaCond projectAdaCond(const float* cond, size_t condRows, int condC, int C,
                              const std::string& pre, int normType) {
  float* normedC = scratch<float>("rfd4p.ada.c", condRows * condC);
  float* gamma = scratch<float>("rfd4p.ada.g", condRows * C);
  float* beta = scratch<float>("rfd4p.ada.b", condRows * C);
  normSingle(cond, normedC, condRows, condC, optW(wn(pre + ".norm_cond.weight")),
             optW(wn(pre + ".norm_cond.bias")), normType);
  linear<float, float>(normedC, gamma, condRows, condC, C, wn(pre + ".to_gamma.0.weight"), true);
  linear<float, float>(normedC, beta, condRows, condC, C, wn(pre + ".to_beta.weight"), true);
  addOptBias(beta, wn(pre + ".to_beta.bias"), condRows, C);
  return {gamma, optW(wn(pre + ".to_gamma.0.bias")), beta};
}

// `out = Norm(x) * sigmoid(gamma) + beta`, gamma and beta two linears of `Norm(cond; norm_cond)`.
// `condRows` is `n` for the token track and 1 for the pair track's single broadcast row.
inline void adaLn(const float* x, const float* cond, float* out, size_t rows, int C, size_t condRows,
                  int condC, const float* rowMask, const std::string& pre, int normType = 0) {
  float* normedX = scratch<float>("rfd4p.ada.x", rows * C);
  normSingle(x, normedX, rows, C, nullptr, nullptr, normType);
  const AdaCond a = projectAdaCond(cond, condRows, condC, C, pre, normType);
  adaLnApplyK<<<blocks(rows * C), 256, 0, STREAM>>>(normedX, a.gamma, a.gammaBias, a.beta,
                                                    rowMask, out, rows, C, condRows == 1);
}

// `out = x * sigmoid(cond W + b)` - the residual's gate, zero-initialised at training time.
// ---------------------------------------------------------------- the conditioning, hoisted
//
// 🔴 EVERY ONE OF THESE PROJECTIONS IS A FUNCTION OF `c` ALONE, AND `c` DOES NOT CHANGE INSIDE THE
// RECYCLE LOOP. Cycle 0 uses c0 and every later cycle uses c1, so at six cycles the per-layer gammas
// and betas were being recomputed six times to the same numbers - 504 GEMMs a pass where 168 will do.
// They are computed once per conditioning and read by every cycle.
//
// Six tensors a layer: the two adaLNs' gamma and beta, and the two output scales' gamma. The adaLNs
// project a NORMED c (each site has its own `norm_cond.weight`); the output scales project c raw.
struct CondPack {
  float* buf = nullptr;
  size_t n = 0;
  int D = 0;
  float* at(int layer, int slot) const { return buf + ((size_t)layer * 6 + slot) * n * D; }
};

template <class TC>
inline void buildCondPackT(const float* c, const Dims& d, const char* slot, CondPack& pack) {
  const size_t n = d.n;
  const int D = d.D, C = d.C;
  pack.n = n;
  pack.D = D;
  pack.buf = scratch<float>(slot, (size_t)d.nlayers * 6 * n * D);
  TC* normedC = scratch<TC>("rfd4p.cp.nc", n * C);
  // The output scales read `c` itself rather than a normed copy, so it is narrowed once here.
  const TC* cIn;
  if constexpr (std::is_same_v<TC, float>) {
    cIn = c;
  } else {
    TC* ch = scratch<TC>("rfd4p.cp.c", n * C);
    narrowK<TC><<<blocks(n * C), 256, 0, STREAM>>>(c, ch, n * C);
    cIn = ch;
  }
  for (int i = 0; i < d.nlayers; ++i) {
    const std::string L = "nn.transformer_layers." + std::to_string(i);
    const char* adalns[2] = {".mhba.adaln", ".transition.adaln"};
    for (int k = 0; k < 2; ++k) {
      const std::string pre = L + adalns[k];
      normSingle<TC>(c, normedC, n, C, optW(wn(pre + ".norm_cond.weight")),
                     optW(wn(pre + ".norm_cond.bias")), d.normType);
      linear<TC, float>(normedC, pack.at(i, 2 * k), n, C, D, wn(pre + ".to_gamma.0.weight"), true);
      linear<TC, float>(normedC, pack.at(i, 2 * k + 1), n, C, D, wn(pre + ".to_beta.weight"), true);
      addOptBias(pack.at(i, 2 * k + 1), wn(pre + ".to_beta.bias"), n, D);
    }
    const char* scales[2] = {".mhba.scale_output", ".transition.scale_output"};
    for (int k = 0; k < 2; ++k) {
      linear<TC, float>(cIn, pack.at(i, 4 + k), n, C, D,
                        wn(L + scales[k] + ".to_adaln_zero_gamma.0.weight"), true);
    }
  }
}

// 🔴 SIX PROJECTIONS A LAYER, REBUILT EVERY STEP - 84 a forward and 5,040 a generation, which is
// why they are worth narrowing even though each is only [n, 256] x [256, 768]. The gammas and betas
// stay f32: they are read by `adaLnApplyK` and by the residual's gate, and they are small.
inline void buildCondPack(const float* c, const Dims& d, const char* slot, CondPack& pack) {
  if (F32_TF32) buildCondPackT<half>(c, d, slot, pack);
  else buildCondPackT<float>(c, d, slot, pack);
}

// adaLN with its gamma and beta already projected.
inline void adaLnPacked(const float* x, const float* gamma, const float* beta, const float* gammaBias,
                        float* out, size_t rows, int C, const float* rowMask, int normType = 0) {
  float* normedX = scratch<float>("rfd4p.ada.x", rows * C);
  normSingle(x, normedX, rows, C, nullptr, nullptr, normType);
  adaLnApplyK<<<blocks(rows * C), 256, 0, STREAM>>>(normedX, gamma, gammaBias, beta, rowMask, out,
                                                    rows, C, false);
}

// `silu(gates) * xPart` through `[dim -> 2 * inner]` and back, the masked rows zeroed. Replaces its
// input (the conditioning's two transitions) or feeds a residual (the token transition) - the caller
// decides; this writes `out` and adds nothing.
// 🔴 THE WIDENED INTERMEDIATE IS half UNDER --fast, AND IT IS THE TOKEN TRACK'S BIGGEST GEMM PAIR.
// Everything else in this port narrowed long ago; the token track stayed on `linear<float, float>`,
// which under --fast means TF32 - half this card's f16 rate - and `[n, 768] -> [n, 6144] -> [n, 768]`
// twice a layer is most of what that costs. The input is narrowed on the way in rather than the
// adaLN writing half, so the residual stream `s` stays f32 across 14 layers and 6 recycles.
template <class TC>
inline void swiGluTransitionT(const float* x, float* out, size_t rows, int dim, int expansion,
                              const float* rowMask, const std::string& pre) {
  const std::string w0 = wn(pre + ".swish_linear.0.weight");
  const int inner = (int)(lenW(w0) / (size_t)(2 * dim));
  (void)expansion;
  TC* wide = scratch<TC>("rfd4p.sw.wide", rows * (size_t)inner * 2);
  TC* gated = scratch<TC>("rfd4p.sw.gated", rows * (size_t)inner);
  const TC* in;
  if constexpr (std::is_same_v<TC, float>) {
    in = x;
  } else {
    TC* xh = scratch<TC>("rfd4p.sw.x", rows * (size_t)dim);
    narrowK<TC><<<blocks(rows * dim), 256, 0, STREAM>>>(x, xh, rows * dim);
    in = xh;
  }
  if (hasW(wn(pre + ".swish_linear.0.bias"))) {
    float* wide32 = scratch<float>("rfd4p.sw.wide32", rows * (size_t)inner * 2);
    linear<TC, float>(in, wide32, rows, dim, inner * 2, w0, true);
    addBias(wide32, W(wn(pre + ".swish_linear.0.bias")), rows, inner * 2);
    if constexpr (std::is_same_v<TC, float>) {
      swiGluSecondK<float><<<blocks(rows * inner), 256, 0, STREAM>>>(wide32, gated, rows, inner);
    } else {
      narrowK<TC><<<blocks(rows * (size_t)inner * 2), 256, 0, STREAM>>>(wide32, wide, rows * (size_t)inner * 2);
      swiGluSecondK<TC><<<blocks(rows * inner), 256, 0, STREAM>>>(wide, gated, rows, inner);
    }
  } else {
    linear<TC, TC>(in, wide, rows, dim, inner * 2, w0, true);
    swiGluSecondK<TC><<<blocks(rows * inner), 256, 0, STREAM>>>(wide, gated, rows, inner);
  }
  linear<TC, float>(gated, out, rows, inner, dim, wn(pre + ".linear_out.weight"), true);
  addOptBias(out, wn(pre + ".linear_out.bias"), rows, dim);
  if (rowMask) maskRowsK<<<blocks(rows * dim), 256, 0, STREAM>>>(out, rowMask, rows, dim);
}

inline void swiGluTransition(const float* x, float* out, size_t rows, int dim, int expansion,
                             const float* rowMask, const std::string& pre) {
  if (F32_TF32) swiGluTransitionT<half>(x, out, rows, dim, expansion, rowMask, pre);
  else swiGluTransitionT<float>(x, out, rows, dim, expansion, rowMask, pre);
}

// ---------------------------------------------------------------- pair-biased attention
//
// 🔴 THE QK NORM IS OVER THE WHOLE 768, NOT PER HEAD. `pair_bias_attn.py` norms the concatenated
// projection before it is split into twelve heads of 64, so a per-head RMSNorm - the obvious reading,
// and what most ports do - is a different function.
template <class TZ>
inline void pairBiasAttention(const float* nodes, const TZ* pair, const float* pairMask,
                              const float* tokenMask, float* out, const Dims& d,
                              const std::string& pre, bool usePairBias = true,
                              half** carry = nullptr, const std::string* nextPre = nullptr) {
  // (carry: this layer's pair bias if the layer before made it beside its own - pairbias.cuh; nextPre: the next
  //  layer's attention, when it will read the same pair tensor)
  const size_t n = d.n;
  const int W_ = d.D;
  // 🔴 THE NORMED NODES GO IN AS half SO THE PROJECTION RUNS ON THE f16 TENSOR CORES. Only the
  // GEMM's INPUT narrows - its output stays f32, so the QK norms and the pack below are untouched.
  // TF32 is half this card's f16 rate and the token track was still on it.
  float* normed32 = nullptr;
  half* normed16 = nullptr;
  const float* nnW = optW(wn(pre + ".node_norm.weight"));
  const float* nnB = optW(wn(pre + ".node_norm.bias"));
  if (F32_TF32) {
    normed16 = scratch<half>("rfd4p.at.norm16", n * W_);
    normSingle<half>(nodes, normed16, n, W_, nnW, nnB, d.normType);
  } else {
    normed32 = scratch<float>("rfd4p.at.norm", n * W_);
    normSingle<float>(nodes, normed32, n, W_, nnW, nnB, d.normType);
  }

  // q, k, v and the gate are four projections of one normed input, so they are one [4W, W] GEMM and
  // one bias - and the result is already [q | k | v | g] per token, which is flash's own layout.
  const std::string qkvgW = stacked(wn(pre + ".qkvg~"),
                                     {wn(pre + ".to_qkv.weight"), wn(pre + ".to_g.weight")});
  float* qkv = scratch<float>("rfd4p.at.qkv", n * (size_t)W_ * 4);
  if (F32_TF32) linear<half, float>(normed16, qkv, n, W_, W_ * 4, qkvgW, true);
  else linear<float, float>(normed32, qkv, n, W_, W_ * 4, qkvgW, true);
  const bool hasQkvB = hasW(wn(pre + ".to_qkv.bias"));
  const bool hasGB = hasW(wn(pre + ".to_g.bias"));
  if (hasQkvB && hasGB) {
    const std::string qkvgB = stacked(wn(pre + ".qkvgb~"),
                                       {wn(pre + ".to_qkv.bias"), wn(pre + ".to_g.bias")});
    addBias(qkv, W(qkvgB), n, W_ * 4);
  } else if (hasQkvB || hasGB) {
    // Separate bias when only one of to_qkv or to_g carries a bias.
    const float* qb = hasQkvB ? W(wn(pre + ".to_qkv.bias")) : nullptr;
    const float* gb = hasGB ? W(wn(pre + ".to_g.bias")) : nullptr;
    for (size_t r = 0; r < n; ++r) {
      if (qb) addBias(qkv + r * 4 * W_, qb, 1, 3 * W_);
      if (gb) addBias(qkv + r * 4 * W_ + 3 * W_, gb, 1, W_);
    }
  }

  // The pair bias: Norm, project to `heads`, and lay out for flash, in one kernel.
  const int stride = (d.n + 7) / 8 * 8;
  const bool doQk = d.useQkln && hasW(wn(pre + ".q_layer_norm.weight")) && hasW(wn(pre + ".k_layer_norm.weight"));
  const bool doPair = usePairBias && pair != nullptr && d.P > 0 && hasW(wn(pre + ".to_bias.weight"));
  const float* pNormB = optW(wn(pre + ".pair_norm.bias"));
  const float* pBiasB = optW(wn(pre + ".to_bias.bias"));
  const bool fastPairOk = (d.normType == 0 && pNormB == nullptr && pBiasB == nullptr);

  const size_t biasFloats = (size_t)d.H * d.n * stride;
  const size_t packed = n * (size_t)W_ * 4;
  if (F32_TF32 && flashGridHalfSupported(d.dimHead(), tokenMask)) {
    half* qkvg = scratch<half>("rfd4p.at.qkvg16", packed);
    half* bias = scratch<half>("rfd4p.at.bias16", biasFloats);
    bool biasDone = false;
    if (doPair && carry && *carry) { bias = *carry; *carry = nullptr; biasDone = true; }
    half* attn = scratch<half>("rfd4p.at.out16", n * W_);
    if (doQk) {
      normSingle<half>(qkv, qkvg, n, W_, W(wn(pre + ".q_layer_norm.weight")),
                       optW(wn(pre + ".q_layer_norm.bias")), d.normType, 1e-5f, W_ * 4, W_ * 4);
      normSingle<half>(qkv + W_, qkvg + W_, n, W_, W(wn(pre + ".k_layer_norm.weight")),
                       optW(wn(pre + ".k_layer_norm.bias")), d.normType, 1e-5f, W_ * 4, W_ * 4);
    } else {
      packQKK<half><<<blocks(n * W_), 256, 0, STREAM>>>(qkv, qkvg, n, W_);
    }
    packVGK<half><<<blocks(n * W_), 256, 0, STREAM>>>(qkv, qkvg, n, W_);
    if (doPair) {
      bool onCores = biasDone;      // (pairbias.cuh: the norm folded into the projection, on the tensor cores)
      if constexpr (std::is_same_v<TZ, half>) {
        if (!onCores && fastPairOk && carry && nextPre && hasW(wn(*nextPre + ".to_bias.weight")) &&
            !hasW(wn(*nextPre + ".pair_norm.bias")) && !hasW(wn(*nextPre + ".to_bias.bias"))) {
          half* next = scratch<half>("rfd4p.at.bias16b", biasFloats);
          onCores = pairBiasMma2(pair, wn(pre + ".pair_norm.weight"), wn(pre + ".to_bias.weight"),
                                 wn(*nextPre + ".pair_norm.weight"), wn(*nextPre + ".to_bias.weight"), pairMask, bias, next,
                                 d.n, stride, d.H, d.P, LOG2E);
          if (onCores) *carry = next;
        }
      }
      if constexpr (std::is_same_v<TZ, half>) {
        if (!onCores && fastPairOk)
          onCores = pairBiasMma(pair, wn(pre + ".pair_norm.weight"), wn(pre + ".to_bias.weight"), pairMask, bias, d.n,
                                stride, d.H, d.P, LOG2E);
      }
      if (!onCores)
        pairBias<TZ, half>(pair, wn(pre + ".pair_norm.weight"), wn(pre + ".to_bias.weight"), pairMask,
                           bias, d.n, stride, d.H, d.P, LOG2E, d.normType, pNormB, pBiasB);
    } else {
      CK(cudaMemsetAsync(bias, 0, biasFloats * sizeof(half), STREAM));
    }
    flashGrid<half>(qkvg, bias, stride, tokenMask, attn, d.n, d.H, d.dimHead(), 0, 1, false,
                    1.f / sqrtf((float)d.dimHead()), nullptr);
    linear<half, float>(attn, out, n, W_, W_, wn(pre + ".to_out_node.weight"), true);
  } else {
    float* qkvg = scratch<float>("rfd4p.at.qkvg", packed);
    float* bias = scratch<float>("rfd4p.at.bias", biasFloats);
    float* attn = scratch<float>("rfd4p.at.out", n * W_);
    if (doQk) {
      normSingle<float>(qkv, qkvg, n, W_, W(wn(pre + ".q_layer_norm.weight")),
                        optW(wn(pre + ".q_layer_norm.bias")), d.normType, 1e-5f, W_ * 4, W_ * 4);
      normSingle<float>(qkv + W_, qkvg + W_, n, W_, W(wn(pre + ".k_layer_norm.weight")),
                        optW(wn(pre + ".k_layer_norm.bias")), d.normType, 1e-5f, W_ * 4, W_ * 4);
    } else {
      packQKK<float><<<blocks(n * W_), 256, 0, STREAM>>>(qkv, qkvg, n, W_);
    }
    packVGK<float><<<blocks(n * W_), 256, 0, STREAM>>>(qkv, qkvg, n, W_);
    if (doPair) {
      pairBias<TZ, float>(pair, wn(pre + ".pair_norm.weight"), wn(pre + ".to_bias.weight"), pairMask,
                          bias, d.n, stride, d.H, d.P, 1.f, d.normType, pNormB, pBiasB);
    } else {
      CK(cudaMemsetAsync(bias, 0, biasFloats * sizeof(float), STREAM));
    }
    flashGrid<float>(qkvg, bias, stride, tokenMask, attn, d.n, d.H, d.dimHead(), 0, 1, false,
                     1.f / sqrtf((float)d.dimHead()), nullptr);
    linear<float, float>(attn, out, n, W_, W_, wn(pre + ".to_out_node.weight"), true);
  }
  addOptBias(out, wn(pre + ".to_out_node.bias"), n, W_);
}

// ---------------------------------------------------------------- the triangle
//
// 🔴 ITS HIDDEN WIDTH IS NOT THE PAIR WIDTH, WHICH IS WHY NEITHER ef2's NOR af3's TRIANGLE FITS.
// Both assume `projection` is `(C, 2C)` and contract at the pair width; RFD4 projects 384 down to 256
// and comes back up, so the contraction is at 256 and the gate at 384.
//
// The contraction without materialising O(n^3): one `nc x nc` GEMM a channel (`nc = gnp ? gnp : n`),
// the channel axis being the batch. `aT` and `bT` are already channel-major planes `[cH][ps]` (written
// directly by `triIn` or `linearPlanes`), so each channel's matrix has `ld = nc` and batch stride `ps`.
// Outgoing is `x[i][j] = sum_k a[i][k] b[j][k]`, incoming `sum_k a[k][i] b[k][j]`, and the only
// difference is which operand is transposed.
// 🔴 THE PLANES ARE HALF UNDER --fast, AND THEY ARE THE BIGGEST INTERMEDIATE IN THE PORT: five
// projections of [pairs, 384] at n = 100 is 1408 x 10,000 floats, 56 MB written and read back once a
// triangle. The GEMMs around them are at 144 TFLOP/s against this card's 156 TF32 ceiling, so what is
// left to win is bytes, not arithmetic. The contraction still accumulates in f32 - a sum over n of
// products is where half overflows, which is the one place AF3's pair track keeps f32 too.
// (TN: the type of the norm left behind for the next stage - e4m3 where the FP8 pair transition reads it)
inline uint8_t triBiasBits(const std::string& pre) {
  uint8_t m = 0;
  if (hasW(wn(pre + ".linear_a_p.bias")) || hasW(wn(pre + ".linear_a_g.bias")) ||
      hasW(wn(pre + ".linear_b_p.bias")) || hasW(wn(pre + ".linear_b_g.bias"))) m |= 1;
  if (hasW(wn(pre + ".linear_g.bias"))) m |= 2;
  return m;
}
inline bool triHasInBias(const std::string& pre) { return triBiasBits(pre) != 0; }

template <class TZ, class TP, bool LONG, class TN = TP>
inline void triangleT(TZ* z, const TP* zNormIn, const float* pairMask, const Dims& d, bool outgoing,
                      const std::string& pre, TN* nextNorm, const float* nextW, const float* nextB,
                      const float2* zStats = nullptr, float2* nextStats = nullptr,
                      bool hasInBias = false, bool hasGBias = false,
                      PairWorkspace* ws = nullptr) {
  // (zStats: z's layer_norm_in as two scalars a pair, for triin.cuh's raw form - then `zNormIn` is not made at all;
  //  nextStats: the same, left behind for the next triangle)
  // On a long chain the contraction's output is narrowed too, and the gate is produced row-major
  // rather than read strided from the fused planes. Both invert with length - see the table below.
  // (the long form under --fast fuses the triangle output in triout.cuh on Ampere+ for 256 -> 384, falling back to
  //  lt16.cuh's folded output norm otherwise)
  constexpr bool FOLD = LONG && std::is_same_v<TP, half> && std::is_same_v<TZ, half>;
  using TX = std::conditional_t<LONG, TP, float>;
  const size_t rows = d.pairs();
  const int cZ = d.P, cH = d.TRI, n = d.n;
  // A null `zNorm` means "norm z yourself"; a null `nextNorm` means "do not leave one behind".
  // The fused form pays on a long chain and costs on a short one - see `longForm`.
  const TP* zNorm = zNormIn;
  if (zNorm == nullptr && zStats == nullptr) {
    TP* own = scratch<TP>("rfd4p.tri.zn", (rows + 16) * cZ);     // (+16 rows: the GEMMs read a padded count)
    layerNormIn<TZ, TP>(z, own, rows, cZ, W(wn(pre + ".layer_norm_in.weight")),
                        optW(wn(pre + ".layer_norm_in.bias")));
    if (rows % 16 != 0) CK(cudaMemsetAsync(own + rows * cZ, 0, 16 * (size_t)cZ * sizeof(TP), STREAM));
    zNorm = own;
  }

  // 🔴 ONE PROJECTION, NOT FOUR, AND IT LANDS IN THE LAYOUT THE CONTRACTION WANTS. a_p, a_g, b_p and
  // b_g all read the same `zNorm`, so their weights stack into one `[4 * cH, cZ]` matrix - a plain
  // concatenation, because `[out, in]` row-major stacks along `out`. `linearPlanes` then writes the
  // result channel-major, which is what `toPlanesK` used to produce: that transpose was the largest
  // single kernel in the profile at 14.8%, and it is now nothing at all.
  // a_p, a_g, b_p, b_g AND the output gate all read this same zNorm, so all five stack into one
  // [4 * cH + cZ, cZ] projection - one GEMM a triangle instead of five.
  // 🔴 THE OUTPUT GATE JOINS THE FUSED PROJECTION ONLY ON A SHORT CHAIN. Channel-major it costs a
  // strided read, and dodging that costs a transpose; on a long chain both are dearer than simply
  // projecting it row-major on its own, which is also 384 fewer channels for the fused GEMM to
  // write. Short: one GEMM, strided read. Long: two GEMMs, dense read, no transpose.
  const int fusedOut = LONG ? 4 * cH : 4 * cH + cZ;
  const std::string fused =
      LONG ? stacked(wn(pre + ".abpg~"),
                     {wn(pre + ".linear_a_p.weight"), wn(pre + ".linear_a_g.weight"),
                      wn(pre + ".linear_b_p.weight"), wn(pre + ".linear_b_g.weight")})
           : stacked(wn(pre + ".abpgz~"),
                     {wn(pre + ".linear_a_p.weight"), wn(pre + ".linear_a_g.weight"),
                      wn(pre + ".linear_b_p.weight"), wn(pre + ".linear_b_g.weight"),
                      wn(pre + ".linear_g.weight")});
  // 🔴 A HALF PLANE IS PADDED TO A MULTIPLE OF 16 PAIRS, and `ps` is its stride and the row count the pair-row GEMMs
  // run over. The pair count is n^2, and for one that does not divide by 8 cuBLAS falls to its `align1` kernels -
  // the fused projection 213 us where it is ~55 - so a 127-token generation was 1.85 s on an A100 beside 128
  // tokens' 1.38 (now 1.34 and 1.27). The norms that feed those GEMMs are allocated 16 rows long, the gating and
  // the contraction follow the stride, and what lands in the pad rows is never read. (cuBLASLt's FP8 GEMMs refuse
  // such a row count outright - "no algorithm" - which is how this was found: dev/rfd4p-fp8-handoff.md.) An odd token count
  // still pays ~4% in the contraction, whose n x n planes have an odd leading dimension.
  // 🔴 AND AN ODD TOKEN COUNT LAYS ITS PLANES OUT ON A PADDED GRID (from RFD4P_GRID_FROM tokens, where both fused
  // kernels run): np = n + 1, a plane an np x np matrix with pair (i, j) at i * np + j and zeros in the padding, so the
  // contraction is np x np x np - the padding adds nothing to a sum. For an odd count cuBLAS hands the contraction a
  // Volta `align1` kernel: 370 us a call at 257 tokens where 258's is 230, and an aligned leading dimension alone does
  // not change its pick. The kernels walk the grid's np * np places and read or write pair i * n + j where both are
  // under n (triInK, triOutK); `prow` is that count and `ps` its stride. The input kernel pays 10% for the mapping
  // (measured with a grid of no padding at all: 250 registers a thread leave it no room), which under 127 tokens
  // is what the `align1` contraction costs. A100, 60 steps: 151 tokens 1.66 -> 1.59 s, 191 2.19 -> 2.08, 257 3.96 -> 3.76,
  // 301 5.08 -> 4.80, 383 7.51 -> 6.76, 511 12.55 -> 11.49; 241..251 level.
  size_t ps = rows, prow = rows;
  unsigned gn = 0, gnp = 0;
  const bool anyInBias = hasInBias || hasGBias;
  const bool useFold = FOLD && !anyInBias && d.triMultGate == 0 && (cZ == 384 || cZ == 256);
  bool useContrFp8 = false;
  [[maybe_unused]] bool contrFp8Sm12 = false;
  [[maybe_unused]] bool nvf4PlanOk = false;
  if constexpr (FOLD && LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89) {
    if (useFold && cZ == 384 && cH == 256 && n >= contr_fp8_sm89::CONTR_FP8_MIN_N &&
        contr_fp8_sm89::enabled() && triInI8_80Available(cZ, cH) &&
        triOutAvailable<TZ, TN>(nextNorm != nullptr, nextStats != nullptr, cZ, cH)) {
      const int ncPad = (n + 15) / 16 * 16;
      const size_t prowPad = (size_t)ncPad * (size_t)ncPad;
      const size_t psPad = (prowPad + 63) / 64 * 64;
      if (contr_fp8_sm89::prepare(ncPad, psPad, cH, LF_RFD4P_CONTR_FP8_SM89 == 2)) {
        useContrFp8 = true;
        if (ncPad != n || !outgoing) {
          gn = (unsigned)n;
          gnp = (unsigned)ncPad;
          prow = prowPad;
        }
        ps = psPad;
      }
    }
  }
#if LF_RFD4P_CONTR_FP8_SM12 && LF_RFD4P_TRIIN8
  if constexpr (FOLD) {
    if (!useContrFp8 && useFold && cZ == 384 && cH == 256 && n >= contr_fp8_sm12::CONTR_FP8_MIN_N &&
        contr_fp8_sm12::enabled() && triIn8_12Enabled() &&
        triOutAvailable<TZ, TN>(nextNorm != nullptr, nextStats != nullptr, cZ, cH)) {
      const int ncPad = (n + 15) / 16 * 16;
      const size_t prowPad = (size_t)ncPad * (size_t)ncPad;
      const size_t psPad = (prowPad + 63) / 64 * 64;
      if (contr_fp8_sm12::prepare(ncPad, psPad, cH, LF_RFD4P_CONTR_FP8_SM12 == 2)) {
        useContrFp8 = true;
        contrFp8Sm12 = true;
#if LF_RFD4P_TRIIN8_NVF4_SM12 && defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13)
        nvf4PlanOk = contr_fp8_sm12::prepareNvf4(ncPad, (ncPad + 63) & ~63, cH, nullptr);
#endif
        if (ncPad != n || !outgoing) {
          gn = (unsigned)n;
          gnp = (unsigned)ncPad;
          prow = prowPad;
        }
        ps = psPad;
      }
    }
  }
#endif
  if (useFold && !useContrFp8) {
    if (n % 2 != 0 && n >= RFD4P_GRID_FROM && triInAvailable(cZ, cH) && triOutAvailable<TZ, TN>(nextNorm != nullptr, nextStats != nullptr, cZ, cH)) {
      gn = (unsigned)n; gnp = (unsigned)(n + 1); prow = (size_t)gnp * gnp;
    }
    ps = gnp ? (prow + 63) / 64 * 64 : (rows + 15) / 16 * 16;
  }
  bool useGateU8 = false;
#if LF_RFD4P_GATE_U8_SM89 && LF_RFD4P_TRIIN8_SM89
  if constexpr (FOLD) {
    if (useFold && !contrFp8Sm12 && cZ == 384 && cH == 256 && n >= tri_i8_80::TRI_IN_MIN_N &&
        prow >= tri_i8_80::TRI_IN_MIN_PAIRS &&
        triInI8_80Available(cZ, cH) &&
        triOutU8Available<TZ, TN>(nextNorm != nullptr, nextStats != nullptr, cZ, cH)) {
#if LF_RFD4P_CONTR_FP8_SM89
      useGateU8 = useContrFp8 ? tri_i8_80::triInF8GateU8KernelReady() : tri_i8_80::triInGateU8KernelReady();
#else
      useGateU8 = tri_i8_80::triInGateU8KernelReady();
#endif
    }
  }
#endif
  const size_t xtBytes = (size_t)cH * ps * sizeof(TX);
  bool wsActive = false;
  bool useT2U8 = false;
#if LF_RFD4P_T2_U8_SM12 && LF_RFD4P_TRIIN8 && LF_RFD4P_TRIOUT8_SM12
  if constexpr (FOLD) {
    useT2U8 = useFold && useContrFp8 && contrFp8Sm12 && cZ == 384 && cH == 256 && std::is_same_v<TZ, half> &&
              (ps != rows || rows % 16 == 0) && triIn8_12Enabled() && triOut8_12Enabled() &&
              triout8_12::ready(capturingNow());
  }
#endif
  const size_t gateBytes = (useT2U8 || useGateU8) ? ((size_t)cZ * ps) : ((size_t)cZ * ps * sizeof(half));
  size_t xtOff = useGateU8 ? ((gateBytes + 255u) & ~size_t(255u)) : ((gateBytes + 15u) & ~size_t(15u));
  if constexpr (FOLD) {
    const size_t abBytes = useContrFp8 ? ((size_t)2 * (size_t)cH * ps) : ((size_t)2 * (size_t)cH * ps * sizeof(TP));
    wsActive = ws && ws->valid() && (zNormIn == nullptr) && (zStats != nullptr) &&
               useFold && (ps != rows || rows % 16 == 0) &&
               triInAvailable(cZ, cH) &&
               triOutAvailable<TZ, TN>(nextNorm != nullptr, nextStats != nullptr, cZ, cH) &&
               (abBytes <= ws->bankBytes) &&
               ((xtOff + xtBytes) <= ws->bankBytes);
  }
  TP* planes = nullptr;
  TP* aPtr = nullptr;
  TP* bPtr = nullptr;
  uint8_t* a8Ptr = nullptr;
  uint8_t* b8Ptr = nullptr;
  uint8_t* gateU8 = nullptr;
  bool fusedIn = false;
  bool fusedInF8 = false;
  bool fusedT2U8 = false;
  [[maybe_unused]] bool fusedNvf4 = false;
  [[maybe_unused]] uint8_t* sfAPtr = nullptr;
  [[maybe_unused]] uint8_t* sfBPtr = nullptr;
  [[maybe_unused]] int nvf4Nc = 0;
  [[maybe_unused]] int nvf4KPad = 0;
  half* gateIn = nullptr;
  uint8_t* gateInU8 = nullptr;
  if constexpr (FOLD) {
    if (wsActive) {
      if (useT2U8) gateU8 = reinterpret_cast<uint8_t*>(ws->bankB);
      else if (useGateU8) gateInU8 = reinterpret_cast<uint8_t*>(ws->bankB);
      else gateIn = reinterpret_cast<half*>(ws->bankB);
      if (useContrFp8) {
        a8Ptr = reinterpret_cast<uint8_t*>(ws->bankA);
        b8Ptr = a8Ptr + ps * (size_t)cH;
        if (!contrFp8Sm12) {
#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89
#if LF_RFD4P_GATE_U8_SM89
          if (useGateU8) {
            fusedInF8 = triInI8_80RunF8GateU8(z, pairMask, pre, a8Ptr, b8Ptr, gateInU8, prow, ps, zStats, gn, gnp,
                                              contr_fp8_sm89::CONTR_FP8_SCALE, !outgoing);
          } else
#endif
          {
            fusedInF8 = triInI8_80RunF8(z, pairMask, pre, a8Ptr, b8Ptr, gateIn, prow, ps, zStats, gn, gnp,
                                        contr_fp8_sm89::CONTR_FP8_SCALE, !outgoing);
          }
          fusedIn = fusedInF8;
#endif
        } else {
#if LF_RFD4P_CONTR_FP8_SM12 && LF_RFD4P_TRIIN8
#if LF_RFD4P_T2_U8_SM12 && LF_RFD4P_TRIOUT8_SM12
          if (useT2U8) {
#if LF_RFD4P_TRIIN8_NVF4_SM12 && defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13)
            const int ncCand = gnp ? (int)gnp : n;
            if (nvf4PlanOk && ncCand >= contr_fp8_sm12::CONTR_FP8_MIN_N &&
                (ncCand & 15) == 0 && (size_t)ncCand * (size_t)ncCand == ps) {
              const int kPadCand = (ncCand + 63) & ~63;
              const size_t abOne = ((size_t)cH * (size_t)ncCand * (size_t)(kPadCand >> 1) + 255u) & ~(size_t)255;
              const size_t sfOne = ((size_t)cH * contr_fp8_sm12::sfSize128x4(ncCand, kPadCand >> 4) + 255u) & ~(size_t)255;
              if (2u * (abOne + sfOne) <= ws->bankBytes) {
                uint8_t* a4 = reinterpret_cast<uint8_t*>(ws->bankA);
                uint8_t* b4 = a4 + abOne;
                uint8_t* sA = b4 + abOne;
                uint8_t* sB = sA + sfOne;
                if (triIn8_12RunNvf4U8(z, pairMask, pre, a4, sA, b4, sB, gateU8, prow, ps, cZ, cH, zStats, gn, gnp,
                                       ncCand, kPadCand, contr_fp8_sm12::CONTR_FP8_SCALE, !outgoing)) {
                  a8Ptr = a4; b8Ptr = b4; sfAPtr = sA; sfBPtr = sB;
                  nvf4Nc = ncCand; nvf4KPad = kPadCand;
                  fusedNvf4 = true; fusedT2U8 = true; fusedInF8 = true;
                }
              }
            }
#endif
            if (!fusedInF8) {
              fusedT2U8 = triIn8_12RunF8U8(z, pairMask, pre, a8Ptr, b8Ptr, gateU8, prow, ps, cZ, cH, zStats, gn, gnp,
                                           contr_fp8_sm12::CONTR_FP8_SCALE, !outgoing);
              fusedInF8 = fusedT2U8;
            }
          }
#endif
          if (!fusedInF8) {
            if (useT2U8) { useT2U8 = false; gateU8 = nullptr; gateIn = reinterpret_cast<half*>(ws->bankB); }
            if (((size_t)cZ * ps * sizeof(half) + (size_t)cH * ps * sizeof(TX)) <= ws->bankBytes) {
              fusedInF8 = triIn8_12RunF8(z, pairMask, pre, a8Ptr, b8Ptr, gateIn, prow, ps, cZ, cH, zStats, gn, gnp,
                                          contr_fp8_sm12::CONTR_FP8_SCALE, !outgoing);
            }
          }
          fusedIn = fusedInF8;
#endif
        }
      }
      if (!fusedInF8) {
        // Note: gn/gnp/prow/ps intentionally remain (n, ncPad, prowPad, psPad) because triInK/triOutK accept arbitrary gnp >= gn.
        if (useContrFp8) { useContrFp8 = false; contrFp8Sm12 = false; a8Ptr = nullptr; b8Ptr = nullptr; }
        if (useT2U8) { useT2U8 = false; gateU8 = nullptr; gateIn = reinterpret_cast<half*>(ws->bankB); }
        aPtr = reinterpret_cast<TP*>(ws->bankA);
        bPtr = aPtr + ps * (size_t)cH;
        if ((size_t)2 * (size_t)cH * ps * sizeof(TP) <= ws->bankBytes) {
#if LF_RFD4P_GATE_U8_SM89 && LF_RFD4P_TRIIN8_SM89
          if (useGateU8) {
            fusedIn = triInI8_80RunGateU8(zStats ? z : zNorm, pairMask, pre, aPtr, bPtr, gateInU8, prow, ps, zStats, gn, gnp);
          }
#endif
          if (!fusedIn) {
            if (useGateU8) {
              useGateU8 = false;
              gateInU8 = nullptr;
              xtOff = (((size_t)cZ * ps * sizeof(half)) + 15u) & ~size_t(15u);
              if ((xtOff + xtBytes) <= ws->bankBytes) gateIn = reinterpret_cast<half*>(ws->bankB);
              else wsActive = false;
            }
            if (wsActive && gateIn != nullptr &&
                (((size_t)cZ * ps * sizeof(half) + (size_t)cH * ps * sizeof(TX)) <= ws->bankBytes)) {
              fusedIn = zStats ? triIn(z, pairMask, pre, aPtr, bPtr, gateIn, prow, ps, cZ, cH, zStats, gn, gnp, anyInBias)
                               : triIn(zNorm, pairMask, pre, aPtr, bPtr, gateIn, prow, ps, cZ, cH, nullptr, gn, gnp, anyInBias);
            }
          }
        }
      }
      if (!fusedIn) { wsActive = false; useT2U8 = false; fusedT2U8 = false; useGateU8 = false; aPtr = nullptr; bPtr = nullptr; a8Ptr = nullptr; b8Ptr = nullptr; gateIn = nullptr; gateU8 = nullptr; gateInU8 = nullptr; }
    }
  }
  if (!wsActive) {
#if (LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89) || (LF_RFD4P_CONTR_FP8_SM12 && LF_RFD4P_TRIIN8)
    if constexpr (FOLD) {
      if (useContrFp8) {
        uint8_t* ab8 = scratch<uint8_t>("rfd4p.tri.ab8", (size_t)2 * (size_t)cH * ps);
        a8Ptr = ab8;
        b8Ptr = ab8 + ps * (size_t)cH;
        if (!contrFp8Sm12) {
#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89
#if LF_RFD4P_GATE_U8_SM89
          if (useGateU8) {
            gateInU8 = scratch<uint8_t>("rfd4p.tri.gateu8", ps * cZ);
            fusedInF8 = triInI8_80RunF8GateU8(zStats ? z : zNorm, pairMask, pre, a8Ptr, b8Ptr, gateInU8, prow, ps,
                                              zStats, gn, gnp, contr_fp8_sm89::CONTR_FP8_SCALE, !outgoing);
          } else
#endif
          {
            gateIn = scratch<half>("rfd4p.tri.gate", ps * cZ);
            fusedInF8 = triInI8_80RunF8(zStats ? z : zNorm, pairMask, pre, a8Ptr, b8Ptr, gateIn, prow, ps,
                                        zStats, gn, gnp, contr_fp8_sm89::CONTR_FP8_SCALE, !outgoing);
          }
          fusedIn = fusedInF8;
#endif
        } else {
#if LF_RFD4P_CONTR_FP8_SM12 && LF_RFD4P_TRIIN8
          gateIn = scratch<half>("rfd4p.tri.gate", ps * cZ);
          fusedInF8 = triIn8_12RunF8(zStats ? z : zNorm, pairMask, pre, a8Ptr, b8Ptr, gateIn, prow, ps, cZ, cH,
                                      zStats, gn, gnp, contr_fp8_sm12::CONTR_FP8_SCALE, !outgoing);
          fusedIn = fusedInF8;
#endif
        }
        if (!fusedInF8) { useContrFp8 = false; contrFp8Sm12 = false; a8Ptr = nullptr; b8Ptr = nullptr; useGateU8 = false; gateInU8 = nullptr; }
      }
    }
#endif
    if (!fusedInF8) {
      planes = scratch<TP>("rfd4p.tri.planes", (size_t)fusedOut * ps);
      aPtr = planes;
      bPtr = planes + 2 * ps * (size_t)cH;
      // (triin.cuh: the projection, its gating and linear_g in one kernel - `gate` then arrives with a and b)
      if constexpr (FOLD) {
        if (useFold && (ps != rows || rows % 16 == 0)) {
#if LF_RFD4P_GATE_U8_SM89 && LF_RFD4P_TRIIN8_SM89
          if (useGateU8) {
            if (!gateInU8) gateInU8 = scratch<uint8_t>("rfd4p.tri.gateu8", ps * cZ);
            fusedIn = triInI8_80RunGateU8(zStats ? z : zNorm, pairMask, pre, aPtr, bPtr, gateInU8, prow, ps, zStats, gn, gnp);
          }
#endif
          if (!fusedIn) {
            useGateU8 = false; gateInU8 = nullptr;
            if (!gateIn) gateIn = scratch<half>("rfd4p.tri.gate", ps * cZ);
            fusedIn = zStats ? triIn(z, pairMask, pre, aPtr, bPtr, gateIn, prow, ps, cZ, cH, zStats, gn, gnp, anyInBias)
                             : triIn(zNorm, pairMask, pre, aPtr, bPtr, gateIn, prow, ps, cZ, cH, nullptr, gn, gnp, anyInBias);
          }
        }
      }
    }
  }
  if (gnp && !fusedIn) { fprintf(stderr, "rfd4p: the triangle's padded grid has no fused input\n"); lfExit(1); }
  if (zStats && !fusedIn) { fprintf(stderr, "rfd4p: the triangle was handed norm statistics and has no fused input\n"); lfExit(1); }
  if (!fusedIn) {
    linearPlanes<TP>(zNorm, planes, ps, cZ, fusedOut, fused);
    if (hasInBias) {
      if (const float* b = optW(wn(pre + ".linear_a_p.bias"))) addPlaneBias<TP>(planes, b, rows, ps, cH);
      if (const float* b = optW(wn(pre + ".linear_a_g.bias"))) addPlaneBias<TP>(planes + ps * (size_t)cH, b, rows, ps, cH);
      if (const float* b = optW(wn(pre + ".linear_b_p.bias"))) addPlaneBias<TP>(planes + 2 * ps * (size_t)cH, b, rows, ps, cH);
      if (const float* b = optW(wn(pre + ".linear_b_g.bias"))) addPlaneBias<TP>(planes + 3 * ps * (size_t)cH, b, rows, ps, cH);
    }
    if constexpr (!LONG) {
      if (hasGBias) {
        if (const float* b = optW(wn(pre + ".linear_g.bias"))) addPlaneBias<TP>(planes + 4 * ps * (size_t)cH, b, rows, ps, cZ);
      }
    }
    if (d.triMultGate == 1) gatePlanes<TP, true>(planes, pairMask, rows, cH, ps);
    else gatePlanes<TP, false>(planes, pairMask, rows, cH, ps);
  }
  const TP* aT = aPtr;
  const TP* bT = bPtr;
  const TP* gPlanes = LONG ? nullptr : planes + 4 * ps * (size_t)cH;

  // One n x n plane a channel, contracted as a batch of GEMMs, then back. Outgoing and incoming
  // differ only in which operand is transposed.
  TX* xT = wsActive ? reinterpret_cast<TX*>(reinterpret_cast<uint8_t*>(ws->bankB) + ((fusedT2U8 || (useGateU8 && fusedIn)) ? xtOff : ((size_t)cZ * ps * sizeof(half))))
                    : scratch<TX>("rfd4p.tri.xt", ps * cH);
  if (ps > prow)
    CK(cudaMemset2DAsync(xT + prow, ps * sizeof(TX), 0, (ps - prow) * sizeof(TX), cH, STREAM));
  const float one = 1.f, zero = 0.f;
  const int nc = gnp ? (int)gnp : n;        // (the contraction's size: the padded grid's)
  constexpr cudaDataType_t TPT = std::is_same_v<TP, half> ? CUDA_R_16F : CUDA_R_32F;
  constexpr cudaDataType_t TXT = std::is_same_v<TX, half> ? CUDA_R_16F : CUDA_R_32F;
  bool contrDone = false;
#if (LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89) || (LF_RFD4P_CONTR_FP8_SM12 && LF_RFD4P_TRIIN8)
  if constexpr (FOLD) {
    if (useContrFp8 && fusedInF8) {
      if (!contrFp8Sm12) {
#if LF_RFD4P_CONTR_FP8_SM89 && LF_RFD4P_TRIIN8_SM89
        contrDone = contr_fp8_sm89::run(b8Ptr, a8Ptr, xT, nc, ps, cH, contr_fp8_sm89::CONTR_FP8_INV_SCALE2);
        if (!contrDone) { fprintf(stderr, "rfd4p: FP8 triangle contraction failed after fused e4m3 input\n"); lfExit(1); }
#endif
      } else {
#if LF_RFD4P_CONTR_FP8_SM12 && LF_RFD4P_TRIIN8
#if LF_RFD4P_TRIIN8_NVF4_SM12 && defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13)
        if (fusedNvf4 && nc == nvf4Nc) {
          contrDone = contr_fp8_sm12::runNvf4(b8Ptr, sfBPtr, a8Ptr, sfAPtr, xT, nvf4Nc, nvf4KPad, cH, contr_fp8_sm12::CONTR_FP8_INV_SCALE2);
          if (!contrDone) { fprintf(stderr, "rfd4p: NVFP4 triangle contraction failed after fused nvfp4 input\n"); lfExit(1); }
        }
#endif
        if (!contrDone) {
          contrDone = contr_fp8_sm12::run(b8Ptr, a8Ptr, xT, nc, ps, cH, contr_fp8_sm12::CONTR_FP8_INV_SCALE2);
          if (!contrDone) { fprintf(stderr, "rfd4p: FP8 triangle contraction failed after fused e4m3 input\n"); lfExit(1); }
        }
#endif
      }
    }
  }
#endif
  if (!contrDone) {
    CB(cublasGemmStridedBatchedEx(
        H, outgoing ? CUBLAS_OP_T : CUBLAS_OP_N, outgoing ? CUBLAS_OP_N : CUBLAS_OP_T, nc, nc, nc, &one,
        bT, TPT, nc, (long long)ps, aT, TPT, nc, (long long)ps, &zero,
        xT, TXT, nc, (long long)ps, cH,
        std::is_same_v<TP, half> ? CUBLAS_COMPUTE_32F : computeType(), CUBLAS_GEMM_DEFAULT));
  }
  if constexpr (FOLD) {
    if (useFold) {      // (triout.cuh fused output on Ampere+; lt16.cuh fallback)
#if LF_RFD4P_T2_U8_SM12 && LF_RFD4P_TRIOUT8_SM12
      if (fusedT2U8 && gateU8) {
        if constexpr (std::is_same_v<TZ, half>) {
          if (triOut8_12Run(xT, W(wn(pre + ".layer_norm_out.weight")), optW(wn(pre + ".layer_norm_out.bias")),
                            wn(pre + ".linear_z.weight"), optW(wn(pre + ".linear_z.bias")),
                            nullptr, pairMask, z, nextNorm, nextW, nextB, nextStats, prow, ps, cZ, cH, gn, gnp, gateU8)) {
            return;
          }
        }
        fprintf(stderr, "rfd4p: triOut8_12 failed after fused t2_u8 input\n"); lfExit(1);
      }
#endif
#if LF_RFD4P_GATE_U8_SM89
      if (useGateU8 && fusedIn) {
        if (!triOutU8<TZ, TN>(xT, W(wn(pre + ".layer_norm_out.weight")), optW(wn(pre + ".layer_norm_out.bias")),
                              wn(pre + ".linear_z.weight"), optW(wn(pre + ".linear_z.bias")),
                              gateInU8, pairMask, z, nextNorm, nextW, nextB, nextStats, prow, ps, cZ, cH, gn, gnp)) {
          fprintf(stderr, "rfd4p: UNORM8 triangle output failed after preflight\n");
          lfExit(1);
        }
        return;
      }
#endif
      half* gate = gateIn ? gateIn : scratch<half>("rfd4p.tri.gate", ps * cZ);
      if (!fusedIn) linear<TP, TP>(zNorm, gate, ps, cZ, cZ, wn(pre + ".linear_g.weight"), true);
      if (triOut<TZ, TN>(xT, W(wn(pre + ".layer_norm_out.weight")), optW(wn(pre + ".layer_norm_out.bias")),
                         wn(pre + ".linear_z.weight"), optW(wn(pre + ".linear_z.bias")),
                         gate, pairMask, z, nextNorm, nextW, nextB, nextStats, prow, ps, cZ, cH, gn, gnp)) {
        return;
      }
      if (gnp) { fprintf(stderr, "rfd4p: the triangle's padded grid has no fused output\n"); lfExit(1); }
      const FoldedZ f = foldedZ(wn(pre + ".linear_z.weight"), W(wn(pre + ".layer_norm_out.weight")),
                                optW(wn(pre + ".layer_norm_out.bias")), optW(wn(pre + ".linear_z.bias")), cZ, cH);
      float2* stats = scratch<float2>("rfd4p.tri.stats", rows);
      planeStatsK<TX><<<blocks(rows), 256, 0, STREAM>>>(xT, stats, rows, cH, ps);
      half* y0 = scratch<half>("rfd4p.tri.xp16", ps * cZ);
      CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_T, cZ, (int)ps, cH, &one, f.w, CUDA_R_16F, cH, xT, CUDA_R_16F,
                      (int)ps, &zero, y0, CUDA_R_16F, cZ, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      const unsigned g = blocks(rows * 32, 256);
      if (cZ == 384) foldGateAddThenLnK<TZ, TN, 12><<<g, 256, 0, STREAM>>>(y0, stats, f.u, f.v, gate, pairMask, z, nextNorm, nextW, nextB, rows, cZ, nextStats);
      else foldGateAddThenLnK<TZ, TN, 8><<<g, 256, 0, STREAM>>>(y0, stats, f.u, f.v, gate, pairMask, z, nextNorm, nextW, nextB, rows, cZ, nextStats);
      return;
    }
  }
  // The contraction's output stays in TX all the way to its norm: `layerNormIn` takes a half input
  // where ef2's `layerNorm` cannot, which is what forced a widening transpose here before.
  TX* x = scratch<TX>("rfd4p.tri.x", rows * cH);
  fromPlanes<TX, TX>(xT, x, rows, cH);
  TP* xNorm = scratch<TP>("rfd4p.tri.xn", rows * cH);
  layerNormIn<TX, TP>(x, xNorm, rows, cH, W(wn(pre + ".layer_norm_out.weight")),
                      optW(wn(pre + ".layer_norm_out.bias")));
  // 🔴 `xProj` IS THE BIGGEST THING THE GATED ADD READS - f32 it is 245 MB at n=400 against the
  // gate's 123 and z's 123 - so it is narrowed too where the projection has no bias to add. This
  // checkpoint's `linear_z` has none; one that does keeps the f32 path rather than growing a
  // half-precision bias add nothing has measured.
  const bool zBias = hasW(wn(pre + ".linear_z.bias"));
  float* xProj32 = zBias ? scratch<float>("rfd4p.tri.xp", rows * cZ) : nullptr;
  TP* xProj16 = zBias ? nullptr : scratch<TP>("rfd4p.tri.xp16", rows * cZ);
  if (zBias) {
    linear<TP, float>(xNorm, xProj32, rows, cH, cZ, wn(pre + ".linear_z.weight"), true);
    addBias(xProj32, W(wn(pre + ".linear_z.bias")), rows, cZ);
  } else {
    linear<TP, TP>(xNorm, xProj16, rows, cH, cZ, wn(pre + ".linear_z.weight"), true);
  }
  if constexpr (LONG) {
    TP* gate = scratch<TP>("rfd4p.tri.gate", rows * cZ);
    linear<TP, TP>(zNorm, gate, rows, cZ, cZ, wn(pre + ".linear_g.weight"), true);
    if (hasGBias) {
      if (const float* gb = optW(wn(pre + ".linear_g.bias"))) addBiasT<TP>(gate, gb, rows, cZ);
    }
    if (d.triMultGate == 1) {
      if (zBias) gateAddThenLn<float, TP, TZ, TN, false, true>(xProj32, gate, pairMask, z, nextNorm, nextW, nextB, rows, cZ);
      else gateAddThenLn<TP, TP, TZ, TN, false, true>(xProj16, gate, pairMask, z, nextNorm, nextW, nextB, rows, cZ);
    } else {
      if (zBias) gateAddThenLn<float, TP, TZ, TN, false, false>(xProj32, gate, pairMask, z, nextNorm, nextW, nextB, rows, cZ);
      else gateAddThenLn<TP, TP, TZ, TN, false, false>(xProj16, gate, pairMask, z, nextNorm, nextW, nextB, rows, cZ);
    }
  } else if (d.triMultGate == 1) {
    if (zBias) mulSigmoidAddPlaneGate<float, TP, TZ, true>(xProj32, gPlanes, pairMask, z, rows, cZ);
    else mulSigmoidAddPlaneGate<TP, TP, TZ, true>(xProj16, gPlanes, pairMask, z, rows, cZ);
  } else if (zBias) {
    mulSigmoidAddPlaneGate<float, TP, TZ, false>(xProj32, gPlanes, pairMask, z, rows, cZ);
  } else {
    mulSigmoidAddPlaneGate<TP, TP, TZ, false>(xProj16, gPlanes, pairMask, z, rows, cZ);
  }
}

// 🔴 TWO CHOICES IN THE TRIANGLE INVERT WITH LENGTH, AND THE SHORT ANSWER WAS RECORDED FIRST. The
// gate's strided read and the contraction's f32 output are both cheaper on a short chain and dearer
// on a long one. Measured `--fast`, 6 recycles:
//
//                 n=100     n=200     n=400
//   short form     49.9     149.2     555.9
//   long form      51.2     148.0     507.6
//
// The crossover is about 40,000 pairs. 🔴 AND THE LONG FORM IS UNREACHABLE BY THE ORACLE, whose only
// case is 54 tokens - so `--big` forced it at any size (removed in 6809482), exactly as af3's big-input
// paths were checked. An untested branch that only runs on inputs nobody gates is how a port grows a
// second, wrong implementation.
// 🔴 AND UNDER --fast THE LONG FORM IS NOW THE ONLY FORM (2026-11-14). The table above was measured before the pair
// transition's passes went into its GEMMs and the output norm was folded (lt16.cuh); after them the long form wins at
// every length on an A100 - a 60-step generation 0.79 -> 0.76 s at 54 tokens, 1.16 -> 1.10 at 100, 1.44 -> 1.37 at
// 128, 2.59 -> 2.44 at 192 - so `halfPair` (the f16 pair tensor, which is --fast) takes it always. The exact f32 arm
// keeps the 40,000-pair rule it was measured with.
inline bool longForm(size_t rows, bool halfPair) {
  return halfPair || rows >= 40000;
}

template <class TZ, class TP, class TN = TP>
inline void triangle(TZ* z, const TP* zNormIn, const float* pairMask, const Dims& d, bool outgoing,
                     const std::string& pre, TN* nextNorm, const float* nextW, const float* nextB,
                     const float2* zStats = nullptr, float2* nextStats = nullptr,
                     bool hasInBias = false, bool hasGBias = false, PairWorkspace* ws = nullptr) {
  if (longForm(d.pairs(), std::is_same_v<TZ, half>))
    triangleT<TZ, TP, true, TN>(z, zNormIn, pairMask, d, outgoing, pre, nextNorm, nextW, nextB, zStats, nextStats,
                                hasInBias, hasGBias, ws);
  else triangleT<TZ, TP, false, TN>(z, zNormIn, pairMask, d, outgoing, pre, nextNorm, nextW, nextB, nullptr, nullptr,
                                    hasInBias, hasGBias, nullptr);
}

// ---------------------------------------------------------------- the pair update
//
// 🔴 THE TWO HALVES OF `linear_x` ARE INDEXED BY DIFFERENT TOKENS, AND THE OBVIOUS READING IS WRONG.
// `pair_update.py` writes `pi[:, None, :, :] * pj[:, :, None, :]`: the FIRST half is broadcast along
// the i axis, so it is indexed by **j**, and the second half by **i**. Swapping them transposes the
// write and still produces a plausible pair tensor.
template <class TZ>
__global__ void hadamardWriteK(const float* __restrict__ pij, const float* __restrict__ pairMask,
                               TZ* __restrict__ z, int n, int P)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n * n * P) return;
  size_t pair = i / P;
  int c = (int)(i - pair * P);
  if (pairMask && pairMask[pair] == 0.f) return;
  int row = (int)(pair / n), col = (int)(pair % n);
  z[i] = (TZ)((float)z[i] + pij[(size_t)col * 2 * P + c] * pij[(size_t)row * 2 * P + P + c]);
}
#else
;
#endif
__global__ void hadamardWrite4K(const float4* __restrict__ pij, const float* __restrict__ pairMask,
                                float4* __restrict__ z, int n, int P4)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n * n * P4) return;
  size_t pair = i / P4;
  int c = (int)(i - pair * P4);
  if (pairMask && pairMask[pair] == 0.f) return;
  int row = (int)(pair / n), col = (int)(pair % n);
  const float4 pi = pij[(size_t)col * 2 * P4 + c];
  const float4 pj = pij[(size_t)row * 2 * P4 + P4 + c];
  float4 zz = z[i];
  zz.x += pi.x * pj.x; zz.y += pi.y * pj.y; zz.z += pi.z * pj.z; zz.w += pi.w * pj.w;
  z[i] = zz;
}
#else
;
#endif
__global__ void hadamardWrite4HK(const float4* __restrict__ pij, const float* __restrict__ pairMask,
                                 __half2* __restrict__ z, int n, int P4)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n * n * P4) return;
  const size_t pair = i / P4;
  const int c = (int)(i - pair * P4);
  if (pairMask && pairMask[pair] == 0.f) return;
  const int row = (int)(pair / n), col = (int)(pair % n);
  const float4 pi = pij[(size_t)col * 2 * P4 + c];
  const float4 pj = pij[(size_t)row * 2 * P4 + P4 + c];
  float2 lo = __half22float2(z[2 * i]), hi = __half22float2(z[2 * i + 1]);
  lo.x += pi.x * pj.x; lo.y += pi.y * pj.y; hi.x += pi.z * pj.z; hi.y += pi.w * pj.w;
  z[2 * i] = __floats2half2_rn(lo.x, lo.y);
  z[2 * i + 1] = __floats2half2_rn(hi.x, hi.y);
}
#else
;
#endif

template <class TZ>
inline void hadamardWrite(const float* pij, const float* pairMask, TZ* z, int n, int P) {
  if constexpr (std::is_same_v<TZ, half>) {
    if ((P & 3) == 0 && ((uintptr_t)pij & 15) == 0 && ((uintptr_t)z & 7) == 0) {
      hadamardWrite4HK<<<blocks((size_t)n * n * (P >> 2)), 256, 0, STREAM>>>(
          (const float4*)pij, pairMask, (__half2*)z, n, P >> 2);
      return;
    }
  }
  if constexpr (std::is_same_v<TZ, float>) {
    if ((P & 3) == 0 && ((((uintptr_t)pij | (uintptr_t)z) & 15) == 0)) {
      hadamardWrite4K<<<blocks((size_t)n * n * (P >> 2)), 256, 0, STREAM>>>(
          (const float4*)pij, pairMask, (float4*)z, n, P >> 2);
      return;
    }
  }
  hadamardWriteK<TZ><<<blocks((size_t)n * n * P), 256, 0, STREAM>>>(pij, pairMask, z, n, P);
}

template <class TZ>
inline void pairReprUpdate(const float* s, TZ* z, const float* mask, const float* pairMask,
                           const Dims& d, const std::string& pre, int layerIdx = -1, PairWorkspace* ws = nullptr) {
  (void)mask;
  const size_t rows = d.pairs();
  const int n = d.n, P = d.P, D = d.D;
  float* xNorm = scratch<float>("rfd4p.pu.xn", (size_t)n * D);
  layerNorm(s, xNorm, n, D, W(wn(pre + ".layer_norm_in.weight")), optW(wn(pre + ".layer_norm_in.bias")));
  float* pij = scratch<float>("rfd4p.pu.pij", (size_t)n * P * 2);
  linear<float, float>(xNorm, pij, n, D, P * 2, wn(pre + ".linear_x.weight"), true);
  addOptBias(pij, wn(pre + ".linear_x.bias"), n, P * 2);
  // 🔴 EACH STAGE LEAVES BEHIND THE NORM THE NEXT ONE WANTS. The hadamard write and both triangles'
  // gated adds each write z and were each followed by a pass that read it straight back to norm it
  // (for the next triangle or the pair transition); fused, z is read once a stage instead of twice.
  using TP = std::conditional_t<std::is_same_v<TZ, half>, half, float>;
  const std::string tr = pre + ".transition_out";
  const bool doTri = d.useTriMult && hasW(wn(pre + ".tri_mult_out.linear_a_p.weight"));
  const std::string firstNorm = doTri ? pre + ".tri_mult_out.layer_norm_in" : tr + ".layer_norm";
  auto allocNorm = [&]() {
    TP* p = scratch<TP>("rfd4p.pu.norm", (rows + 16) * P);  // the triangle GEMMs read a padded count
    if (rows % 16 != 0) CK(cudaMemsetAsync(p + rows * P, 0, 16 * (size_t)P * sizeof(TP), STREAM));
    return p;
  };

  const bool fuse = longForm(rows, std::is_same_v<TZ, half>);
  // Infer transition hidden width from weight shape so bias-free pair transitions work too.
  const int hidden = (int)(lenW(wn(tr + ".linear_1.weight")) / (size_t)P);
  bool tr8 = false;
  if constexpr (std::is_same_v<TP, half>)
    tr8 = transitionFp8() && P % 16 == 0 && hidden % 16 == 0 && (doTri || !fuse);
  bool trI8 = false;
  if constexpr (std::is_same_v<TZ, half>)
    trI8 = (!tr8 || (LF_RFD4P_TRANS8_SM89 && ccOf() == 89)) && transitionI8_80() && n >= trans_i8_80::PT_MIN_N &&
           P == trans_i8_80::PT_P && hidden == trans_i8_80::PT_H;
#if LF_RFD4P_TRANS8_SM89
  if (trI8) tr8 = false;
#endif
  // 🔴 THE TRIANGLES' INPUT NORMS ARE NEVER WRITTEN where the fused input kernel runs (triin.cuh's raw form): the
  // kernel that writes z leaves (mean, 1/std) a pair instead of the normed row, and the triangle's GEMM reads z.
  const uint8_t triBm = (layerIdx >= 0 && (size_t)layerIdx < d.triInBiasMask.size())
                            ? d.triInBiasMask[(size_t)layerIdx]
                            : (doTri ? (uint8_t)(triBiasBits(pre + ".tri_mult_out") |
                                                 (triBiasBits(pre + ".tri_mult_in") << 2))
                                     : (uint8_t)0);
  const bool outInBias = (triBm & 1) != 0, outGBias = (triBm & 2) != 0;
  const bool inInBias = (triBm & 4) != 0, inGBias = (triBm & 8) != 0;
  const bool triBiased = doTri && (triBm != 0);
  bool raw = false;
  if constexpr (std::is_same_v<TZ, half>) {
    raw = fuse && doTri && !triBiased && d.triMultGate == 0 && triInAvailable(P, d.TRI);
  }
  const bool wsOk = ws && ws->valid() && std::is_same_v<TZ, half> && P == 384 && d.TRI == 256 &&
                    hidden == 768 && (rows + 16) * (size_t)P * sizeof(half) <= ws->bankBytes &&
                    rows * (size_t)hidden * sizeof(half) <= ws->bankBytes;
  // A raw or unfused INT8 transition (or raw FP8 transition with fused tri_mult_in -> norm8) never reads norm.
  const bool skipNorm = (trI8 && (raw || !fuse)) || (tr8 && raw && fuse);
  TP* norm = skipNorm ? nullptr : (wsOk ? reinterpret_cast<TP*>(ws->bankA) : allocNorm());
  if (norm && wsOk && !raw && doTri && rows % 16 != 0) CK(cudaMemsetAsync(norm + rows * P, 0, 16 * (size_t)P * sizeof(TP), STREAM));
  F8* norm8 = tr8 ? (wsOk ? reinterpret_cast<F8*>(ws->bankA) : scratch<F8>("rfd4p.pu.norm8", rows * P)) : nullptr;
  float2* st1 = raw ? scratch<float2>("rfd4p.pu.st1", rows) : nullptr;
  float2* st2 = raw ? scratch<float2>("rfd4p.pu.st2", rows) : nullptr;
  // On STREAM the outgoing triangle finishes reading st1 before the incoming one writes st3.
  float2* st3 = trI8 ? st1 : nullptr;
  if (raw) {
    if (d.pairWrite == 1) hadamardThenLn<TZ, TP, true>(pij, pairMask, z, (TP*)nullptr, nullptr, nullptr, n, P, st1);
    else hadamardThenLn<TZ, TP, false>(pij, pairMask, z, (TP*)nullptr, nullptr, nullptr, n, P, st1);
  } else if (fuse) {
    if (d.pairWrite == 1)
      hadamardThenLn<TZ, TP, true>(pij, pairMask, z, norm, W(wn(firstNorm + ".weight")),
                                   optW(wn(firstNorm + ".bias")), n, P);
    else
      hadamardThenLn<TZ, TP, false>(pij, pairMask, z, norm, W(wn(firstNorm + ".weight")),
                                    optW(wn(firstNorm + ".bias")), n, P);
  } else {
    if (d.pairWrite == 1)
      pairWriteGenericK<TZ, true><<<blocks((size_t)n * n * P), 256, 0, STREAM>>>(pij, pairMask, z, n, P);
    else
      hadamardWrite<TZ>(pij, pairMask, z, n, P);
  }

  const float* trLnW = W(wn(tr + ".layer_norm.weight"));
#if LF_RFD4P_PAIRTR_3C_SM12 == 2 && LF_RFD4P_TRIIN8
  float2* st3Pt = nullptr;
#endif
  const float* trLnB = optW(wn(tr + ".layer_norm.bias"));
  if (doTri) {
    const std::string second = pre + ".tri_mult_in.layer_norm_in";
    TP* norm2 = fuse && !raw ? scratch<TP>("rfd4p.pu.norm2", (rows + 16) * P) : nullptr;
    if (norm2 && rows % 16 != 0) CK(cudaMemsetAsync(norm2 + rows * P, 0, 16 * (size_t)P * sizeof(TP), STREAM));
    PairWorkspace* pws = wsOk ? ws : nullptr;
    if (raw)
      triangle<TZ, TP>(z, (const TP*)nullptr, pairMask, d, true, pre + ".tri_mult_out", (TP*)nullptr, nullptr, nullptr,
                       st1, st2, outInBias, outGBias, pws);
    else
      triangle<TZ, TP>(z, fuse ? norm : nullptr, pairMask, d, true, pre + ".tri_mult_out", norm2,
                       fuse ? W(wn(second + ".weight")) : nullptr,
                       fuse ? optW(wn(second + ".bias")) : nullptr, nullptr, nullptr, outInBias, outGBias, pws);
#if LF_RFD4P_PAIRTR_3C_SM12 == 2 && LF_RFD4P_TRIIN8
    if (tr8 && raw && fuse) {
      st3Pt = st1;
      triangle<TZ, TP>(z, norm2, pairMask, d, false, pre + ".tri_mult_in", (TP*)nullptr,
                       nullptr, nullptr, st2, st3Pt, inInBias, inGBias, pws);
    } else
#endif
    if (tr8 && fuse)
      triangle<TZ, TP, F8>(z, norm2, pairMask, d, false, pre + ".tri_mult_in", norm8,
                           trLnW, trLnB, raw ? st2 : nullptr, nullptr, inInBias, inGBias, pws);
    else if (st3)
      triangle<TZ, TP>(z, norm2, pairMask, d, false, pre + ".tri_mult_in", (TP*)nullptr,
                       nullptr, nullptr, st2, st3, inInBias, inGBias, pws);
    else
      triangle<TZ, TP>(z, norm2, pairMask, d, false, pre + ".tri_mult_in", fuse ? norm : nullptr,
                       fuse ? trLnW : nullptr, fuse ? trLnB : nullptr, raw ? st2 : nullptr, nullptr,
                       inInBias, inGBias, pws);
  }
  if (!fuse) {
    if (tr8)
      layerNormIn<TZ, F8>(z, norm8, rows, P, trLnW, trLnB);
    else if (!trI8)
      layerNormIn<TZ, TP>(z, norm, rows, P, trLnW, trLnB);
  }
  if (tr8) {
    if constexpr (std::is_same_v<TZ, half>) {
#if LF_RFD4P_PAIRTR_3C_SM12 == 2 && LF_RFD4P_TRIIN8
      if (fuse && raw && doTri && st3Pt &&
          transitionFp8Inline3CRun(z, st3Pt, trLnW, trLnB, pairMask, rows, P, hidden,
                                   wn(tr + ".linear_1.weight"), wn(tr + ".linear_1.bias"),
                                   wn(tr + ".linear_2.weight"), wn(tr + ".linear_2.bias"))) {
        return;
      }
      if (fuse && raw && doTri) layerNormIn<TZ, F8>(z, norm8, rows, P, trLnW, trLnB);
#endif
      transitionFp8Run(norm8, z, pairMask, rows, P, hidden, tr, wn(tr + ".linear_1.weight"), wn(tr + ".linear_1.bias"),
                       wn(tr + ".linear_2.weight"), wn(tr + ".linear_2.bias"),
                       wsOk ? reinterpret_cast<F8*>(ws->bankB) : nullptr,
                       wsOk ? reinterpret_cast<half*>(ws->bankA) : nullptr);
    }
    return;
  }
#if LF_RFD4P_I8_TRANS_ANY
  if (trI8) {
    if constexpr (std::is_same_v<TZ, half>) {
      if (transitionI8_80Run(z, st3, trLnW, trLnB, pairMask, rows, P, hidden,
                             wn(tr + ".linear_1.weight"), wn(tr + ".linear_1.bias"),
                             wn(tr + ".linear_2.weight"), wn(tr + ".linear_2.bias"))) {
        return;
      }
      if (!norm) {
        // A declined INT8 launch leaves z intact. Reuse bank A for the exact rows
        // read by the up projection. Its output uses bank B on the same stream.
        norm = wsOk ? reinterpret_cast<TP*>(ws->bankA) : allocNorm();
        layerNormIn<TZ, TP>(z, norm, rows, P, trLnW, trLnB);
      }
    }
  }
#endif

  // PairTransition: up, ReLU, down, residual - its LayerNorm was done by whatever wrote z last.
  if constexpr (std::is_same_v<TZ, half>) {
    if (P % 8 == 0 && hidden % 8 == 0) {      // (lt16.cuh: the bias, the ReLU and the residual in the GEMMs)
      half* h = wsOk ? reinterpret_cast<half*>(ws->bankB) : scratch<half>("rfd4p.pu.h", rows * (size_t)hidden);
      const half* b1 = biasAs<half>(wn(tr + ".linear_1.bias"));
      ltH(hidden, (int)rows, P, Wh(wn(tr + ".linear_1.weight")), norm, 0.f, h,
          b1 ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU, b1);
      const half* b2 = biasAs<half>(wn(tr + ".linear_2.bias"));
      const cublasLtEpilogue_t epi2 = b2 ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
      if (PAIRS_ALL_LIVE) {
        ltH(P, (int)rows, hidden, Wh(wn(tr + ".linear_2.weight")), h, 1.f, z, epi2, b2);
      } else {
        half* o = wsOk ? reinterpret_cast<half*>(ws->bankA) : scratch<half>("rfd4p.pu.o16", rows * (size_t)P);
        ltH(P, (int)rows, hidden, Wh(wn(tr + ".linear_2.weight")), h, 0.f, o, epi2, b2);
        maskedAddHK<<<blocks(rows * (size_t)(P >> 1)), 256, 0, STREAM>>>((const __half2*)o, pairMask, (__half2*)z, rows, P >> 1);
      }
      return;
    }
  }
  float* o = scratch<float>("rfd4p.pu.o", rows * P);
  TP* h = scratch<TP>("rfd4p.pu.h", rows * (size_t)hidden);
  linear<TP, TP>(norm, h, rows, P, hidden, wn(tr + ".linear_1.weight"), true);
  biasRelu<TP>(h, optW(wn(tr + ".linear_1.bias")), rows, hidden);
  linear<TP, float>(h, o, rows, hidden, P, wn(tr + ".linear_2.weight"), true);
  biasAdd<TZ>(o, optW(wn(tr + ".linear_2.bias")), pairMask, z, rows, P);
}

// ---------------------------------------------------------------- one token layer
template <class TZ>
inline void tokenLayer(float* s, const TZ* z, const CondPack& cond, int layer, const float* mask,
                       const float* pairMask, const Dims& d, const std::string& pre,
                       bool usePairBias = true, half** carry = nullptr,
                       const std::string* nextPre = nullptr) {
  const size_t n = d.n;
  const int D = d.D;
  float* ada = scratch<float>("rfd4p.l.ada", n * D);
  float* attn = scratch<float>("rfd4p.l.attn", n * D);

  adaLnPacked(s, cond.at(layer, 0), cond.at(layer, 1),
              optW(wn(pre + ".mhba.adaln.to_gamma.0.bias")), ada, n, D, mask, d.normType);
  pairBiasAttention<TZ>(ada, z, pairMask, mask, attn, d, pre + ".mhba.mha", usePairBias, carry, nextPre);
  adaScaleAddK<<<blocks(n * D), 256, 0, STREAM>>>(
      attn, cond.at(layer, 4), optW(wn(pre + ".mhba.scale_output.to_adaln_zero_gamma.0.bias")), mask, s,
      n, D);

  adaLnPacked(s, cond.at(layer, 2), cond.at(layer, 3),
              optW(wn(pre + ".transition.adaln.to_gamma.0.bias")), ada, n, D, mask, d.normType);
  swiGluTransition(ada, attn, n, D, 4, mask, pre + ".transition.transition");
  adaScaleAddK<<<blocks(n * D), 256, 0, STREAM>>>(
      attn, cond.at(layer, 5),
      optW(wn(pre + ".transition.scale_output.to_adaln_zero_gamma.0.bias")), mask, s, n, D);
}

// ---------------------------------------------------------------- the whole trunk
//
// `tap` is given every named stage as it is produced, which is what the --oracle arm reads; it is null
// in a fold.
// 🔴 THE PAIR TENSOR IS half UNDER --fast, AND IT IS THE MODEL'S STATE, NOT AN INTERMEDIATE. About a
// third of the pass reads or writes z, so its width sets the floor for `layerNormIn`, `pairBiasK`,
// the hadamard write, the transition's residual and both triangles' gated adds - every one of which
// is at its bandwidth already. The f32 arm keeps f32, the oracle compares in f32 either way, and the
// recycle projection and the heads are unchanged: only the storage narrows.
// Synthesize `recycle_remaining = bucket` one-hot slice from `base` (`recycle_remaining = None`).
__global__ void setRecycleBucketK(const float* __restrict__ base, const float* __restrict__ mask,
                                  float* __restrict__ out, int n, int condF, int off, int rdim,
                                  int bucket)
#if LF_OWN(0)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n * (size_t)condF) return;
  const int tok = (int)(i / condF), col = (int)(i - (size_t)tok * condF);
  float v = base[i];
  if (col >= off && col < off + rdim) {
    v = (mask[tok] != 0.f && (col - off) == bucket) ? 1.f : 0.f;
  }
  out[i] = v;
}
#else
;
#endif

#if LF_RFD4P_PAIR_RECYCLE && LF_RFD4P_FUSE_RECYCLE_INIT
// The first RMSNorm sees only +0. Its inverse is finite, so each normalized
// value is 0 * scale. Keep the multiplies for nonfinite inputs and project
// one row, one warp per output channel, into the existing delta buffer.
__global__ void pairRecycleZeroK(const float* __restrict__ scale, const float* __restrict__ weight,
                                 const float* __restrict__ bias, float* __restrict__ delta)
#if LF_OWN(0)
{
  const int h = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < 12; ++k) {
    const int c = k * 32 + lane;
    const float x = scale ? 0.f * scale[c] : 0.f;
    sum = fmaf(x, weight[h * 384 + c], sum);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(~0u, sum, o);
  if (lane == 0) delta[h] = bias ? __fadd_rn(sum, bias[h]) : sum;
}
#else
;
#endif

// Each block spans exactly two 384-channel rows. Even a zero delta must
// be added to the rounded initial value in float (-0 plus +0 gives +0).
__global__ void pairRecycleBroadcastK(const uint2* __restrict__ init, const float4* __restrict__ delta,
                                      uint2* __restrict__ z, size_t count4)
#if LF_OWN(0)
{
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count4) return;
  const uint2 a = init[i];
  const float4 v = quad4(reinterpret_cast<const half*>(&a));
  const float4 x = delta[threadIdx.x % (384 / 4)];
  uint2 out;
  store4(reinterpret_cast<half*>(&out), make_float4(__fadd_rn(v.x, x.x), __fadd_rn(v.y, x.y),
                                                    __fadd_rn(v.z, x.z), __fadd_rn(v.w, x.w)));
  z[i] = out;
}
#else
;
#endif
#endif

template <class TZ>
inline void forwardT(Trunk& t, const float* seq, const float* cond0, const float* cond1,
                     const float* pairF, const float* pairCondF, int nRecycle, bool wantInsertion,
                     const std::function<void(const char*, const float*, size_t)>& tap = nullptr,
                     const std::vector<const float*>* condBuckets = nullptr) {
  const Dims& d = t.d;
  const size_t n = d.n, pairs = d.pairs();
  const int D = d.D, P = d.P, C = d.C, PC = d.PC;
  const float* mask = t.mask;
  const float* pairMask = t.pairMask;
  TZ* z = (TZ*)t.z;
  // A stage comparison is always in f32; a half pair tensor is widened into this on the way out.
  auto emit = [&](const char* name, const float* p, size_t count) { if (tap) tap(name, p, count); };
  auto emitPair = [&](const std::string& name, const TZ* p, size_t count) {
    if (!tap) return;
    if constexpr (std::is_same_v<TZ, float>) {
      tap(name.c_str(), (const float*)p, count);
    } else {
      float* wide = scratch<float>("rfd4p.emit.z", count);
      widenK<<<blocks(count), 256, 0, STREAM>>>(p, wide, count);
      tap(name.c_str(), wide, count);
    }
  };

  const bool hasSCycle = d.hasRecycle && hasW(wn("nn.s_cycle_proj.weight"));
  const int cycles = hasSCycle ? std::max(1, nRecycle) : 1;

  // c = two SwiGLU transitions of the conditioning features, with no residual between them.
  auto buildCond = [&](const float* feats, const char* slot) {
    float* c = scratch<float>(slot, n * C);
    float* tmp = scratch<float>("rfd4p.c.tmp", n * C);
    linear<float, float>(feats, c, n, d.condF, C, wn("nn.cond_factory.linear_out.weight"), true);
    addOptBias(c, wn("nn.cond_factory.linear_out.bias"), n, C);
    swiGluTransition(c, tmp, n, C, 2, mask, "nn.transition_c_1");
    swiGluTransition(tmp, c, n, C, 2, mask, "nn.transition_c_2");
    return c;
  };
  const int rdim = std::max(std::max(1, d.recycleCondDim), condBuckets ? (int)condBuckets->size() : 1);
  const bool multiRecycle = cycles > 1 && rdim > 1;
  CondPack pack0, pack1;
  std::vector<CondPack> bucketPacks;
  // Pass 0 is always unconditioned (`recycle_remaining = None`, i.e. `cond0`); subsequent passes
  // (`cycle = 1..cycles-1`) receive `recycle_remaining = cycles - cycle - 1` clamped to `[0, rdim - 1]`.
  const float* c0 = buildCond(cond0, "rfd4p.c0");
  emit("o/c", c0, n * C);
  buildCondPack(c0, d, "rfd4p.pack0", pack0);
  if (multiRecycle) {
    const int nBuckets = std::min(cycles - 1, rdim);
    bucketPacks.resize((size_t)nBuckets);
    float* syn = (d.recycleCondOff >= 0 && d.recycleCondOff + rdim <= d.condF)
                     ? scratch<float>("rfd4p.cond.syn", n * (size_t)d.condF)
                     : nullptr;
    for (int b = 0; b < nBuckets; ++b) {
      const float* cb = nullptr;
      if (condBuckets && (size_t)b < condBuckets->size() && (*condBuckets)[(size_t)b] != nullptr) {
        cb = (*condBuckets)[(size_t)b];
      } else if (syn) {
        setRecycleBucketK<<<blocks(n * (size_t)d.condF), 256, 0, STREAM>>>(
            cond0, mask, syn, d.n, d.condF, d.recycleCondOff, rdim, b);
        cb = syn;
      } else {
        fprintf(stderr,
                "rfd4p: recycle_remaining conditioning_dim=%d (cycles=%d) requires explicit condRem0..%d "
                "buckets or valid meta/recycleCondOff (got off=%d, condF=%d)\n",
                rdim, cycles, nBuckets - 1, d.recycleCondOff, d.condF);
        lfExit(1);
      }
      const float* cB = buildCond(cb, "rfd4p.c1");
      buildCondPack(cB, d, ("rfd4p.packb." + std::to_string(b)).c_str(), bucketPacks[(size_t)b]);
    }
  } else if (cycles > 1) {
    const float* cb = (condBuckets && !condBuckets->empty() && (*condBuckets)[0]) ? (*condBuckets)[0] : cond1;
    const float* c1 = buildCond(cb, "rfd4p.c1");
    buildCondPack(c1, d, "rfd4p.pack1", pack1);
  }

  float* sInit = scratch<float>("rfd4p.sInit", n * D);
  linear<float, float>(seq, sInit, n, d.seqF, D, wn("nn.init_repr_factory.linear_out.weight"), true);
  addOptBias(sInit, wn("nn.init_repr_factory.linear_out.bias"), n, D);
  maskRowsK<<<blocks(n * D), 256, 0, STREAM>>>(sInit, mask, n, D);
  emit("o/sInit", sInit, n * D);

  const bool hasPairTrack = (P > 0 && z != nullptr && hasW(wn("nn.pair_repr_builder.init_repr_factory.linear_out.weight")));
  PairWorkspace pairWs;
  const size_t bankElems = std::max(n * D, hasPairTrack ? pairs * P : (size_t)1);
  if (d.pairOverlay && hasPairTrack && hasSCycle && std::is_same_v<TZ, half> && P == 384 && d.TRI == 256) {
    pairWs.bankA = scratch<float>("rfd4p.cy.norm", bankElems);
    pairWs.bankB = scratch<float>("rfd4p.cy.delta", bankElems);
    pairWs.bankBytes = bankElems * sizeof(float);
  }
  float* zInit = nullptr;
  TZ* zInitZ = nullptr;
  if (hasPairTrack) {
    const bool conditioned = hasW(wn("nn.pair_repr_builder.cond_factory.linear_out.weight"));
    const bool fuseInit = LF_RFD4P_PAIR_INIT && std::is_same_v<TZ, half> && P == 384 && d.normType == 0 && conditioned;
    if (!fuseInit || tap) zInit = scratch<float>("rfd4p.zInit", pairs * P);
    float* raw = pairWs.valid() ? pairWs.bankA : scratch<float>("rfd4p.zi.raw", pairs * P);
    linear<float, float>(pairF, raw, pairs, d.pairF, P,
                         wn("nn.pair_repr_builder.init_repr_factory.linear_out.weight"), true);
    addOptBias(raw, wn("nn.pair_repr_builder.init_repr_factory.linear_out.bias"), pairs, P);
    const float* initW = optW(wn("nn.pair_repr_builder.init_repr_factory.ln_out.weight"));
    if (!fuseInit) {
      normSingle(raw, zInit, pairs, P, initW,
                 optW(wn("nn.pair_repr_builder.init_repr_factory.ln_out.bias")), d.normType);
      maskRowsK<<<blocks(pairs * P), 256, 0, STREAM>>>(zInit, pairMask, pairs, P);
    }
    if (conditioned) {
      float* zCondRaw = scratch<float>("rfd4p.zi.craw", PC);
      float* zCond = scratch<float>("rfd4p.zi.cond", PC);
      linear<float, float>(pairCondF, zCondRaw, 1, d.pairCondF, PC,
                           wn("nn.pair_repr_builder.cond_factory.linear_out.weight"), true);
      addOptBias(zCondRaw, wn("nn.pair_repr_builder.cond_factory.linear_out.bias"), 1, PC);
      normSingle(zCondRaw, zCond, 1, PC, optW(wn("nn.pair_repr_builder.cond_factory.ln_out.weight")),
                 optW(wn("nn.pair_repr_builder.cond_factory.ln_out.bias")), d.normType);
#if LF_RFD4P_PAIR_INIT
      if (fuseInit) {
        const AdaCond a = projectAdaCond(zCond, 1, PC, P, "nn.pair_repr_builder.adaln", d.normType);
        half* dst = scratch<half>("rfd4p.zInit16", pairs * P);
        pairInitK<<<blocks(pairs * 32, 384), 384, 0, STREAM>>>(
            raw, initW, a.gamma, a.gammaBias, a.beta, pairMask, dst, zInit, pairs);
        zInitZ = (TZ*)dst;
      } else
#endif
      {
        float* adaOut = scratch<float>("rfd4p.zi.ada", pairs * P);
        adaLn(zInit, zCond, adaOut, pairs, P, 1, PC, pairMask, "nn.pair_repr_builder.adaln", d.normType);
        CK(cudaMemcpyAsync(zInit, adaOut, pairs * P * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      }
    }
    emit("o/zInit", zInit, pairs * P);
    if (!fuseInit) {
      zInitZ = (TZ*)zInit;
      if constexpr (std::is_same_v<TZ, half>) {
        zInitZ = scratch<half>("rfd4p.zInit16", pairs * P);
        toHalfK<<<blocks(pairs * P), 256, 0, STREAM>>>(zInit, zInitZ, pairs * P);
      }
    }
  } else {
    emit("o/zInit", nullptr, 0);
  }

  CK(cudaMemsetAsync(t.s, 0, n * D * sizeof(float), STREAM));
  const bool hasZCycle = hasPairTrack && d.hasRecycle && hasW(wn("nn.z_cycle_proj.weight"));
  const bool deferZero = LF_RFD4P_PAIR_RECYCLE && LF_RFD4P_FUSE_RECYCLE_INIT && hasSCycle && hasZCycle &&
                         std::is_same_v<TZ, half> && P == 384 && d.normType == 0 && pairs > 0 &&
                         (((uintptr_t)z | (uintptr_t)zInitZ) & 7) == 0 &&
                         lenW(wn("nn.z_cycle_proj.weight")) == 384 * 384;
  size_t cySize = std::max(n * D, hasPairTrack ? pairs * P : (size_t)1);
#if LF_RFD4P_ZCYCLE_TF32 && LF_RFD4P_PAIR_RECYCLE && LF_RFD4P_FUSE_RECYCLE_INIT
  // deferZero also checks half storage, RMSNorm, width, both tracks and the projection size.
  // A single cycle needs the broadcast row even on a cold thread. The dense
  // fallback below still grows both slots if delta is not aligned.
  const float *zcWeight = nullptr, *zcScale = nullptr, *zcBias = nullptr;
  const bool zcEligible = deferZero && F32_TF32 && pairs <= INT32_MAX;
  if (zcEligible && cycles > 1 && zcycle::ready()) {
    const float* weight = W(wn("nn.z_cycle_proj.weight"));
    zcScale = optW(wn("nn.z_cycle_norm.weight"));
    zcBias = optW(wn("nn.z_cycle_proj.bias"));
    if ((((uintptr_t)z | (uintptr_t)zInitZ | (uintptr_t)weight |
          (uintptr_t)zcScale | (uintptr_t)zcBias) & 15) == 0)
      zcWeight = weight;
  }
  if (zcEligible && (cycles == 1 || zcWeight))
    cySize = std::max(n * D, (size_t)384);
#endif
  if (hasPairTrack && !deferZero) CK(cudaMemsetAsync(z, 0, pairs * P * sizeof(TZ), STREAM));
  for (int cycle = 0; cycle < cycles; ++cycle) {
    // s = s_init + Lin(Norm(s)), z = z_init + Lin(Norm(z)); both are zero on the first cycle.
    if (hasSCycle) {
      float* norm = scratch<float>("rfd4p.cy.norm", cySize);
      normSingle(t.s, norm, n, D, optW(wn("nn.s_cycle_norm.weight")), optW(wn("nn.s_cycle_norm.bias")), d.normType);
      float* delta = scratch<float>("rfd4p.cy.delta", cySize);
      linear<float, float>(norm, delta, n, D, D, wn("nn.s_cycle_proj.weight"), true);
      addOptBias(delta, wn("nn.s_cycle_proj.bias"), n, D);
      CK(cudaMemcpyAsync(t.s, sInit, n * D * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      addIntoK<<<blocks(n * D), 256, 0, STREAM>>>(t.s, delta, n * D);

#if LF_RFD4P_PAIR_RECYCLE && LF_RFD4P_FUSE_RECYCLE_INIT
      // The single residual has consumed delta. Only cycle zero can share a row.
      if (deferZero && cycle == 0 && ((uintptr_t)delta & 15) == 0) {
        pairRecycleZeroK<<<384 / 8, 256, 0, STREAM>>>(optW(wn("nn.z_cycle_norm.weight")),
                                                     W(wn("nn.z_cycle_proj.weight")),
                                                     optW(wn("nn.z_cycle_proj.bias")), delta);
        const size_t count4 = pairs * (384 / 4);
        constexpr int nth = 2 * (384 / 4);
        pairRecycleBroadcastK<<<blocks(count4, nth), nth, 0, STREAM>>>(
            reinterpret_cast<const uint2*>(zInitZ), reinterpret_cast<const float4*>(delta),
            reinterpret_cast<uint2*>(z), count4);
      } else
#if LF_RFD4P_ZCYCLE_TF32
      if (cycle > 0 && zcWeight) {
        zcycle::projectK<<<blocks(pairs, 64), 256, zcycle::Bytes, STREAM>>>(
            (half*)z, (const half*)zInitZ, zcWeight, zcScale, zcBias, pairs);
      } else
#endif
#endif
      if (hasZCycle) {
        // An unaligned delta needs the original clear before the first dense norm.
        if (deferZero && cycle == 0) CK(cudaMemsetAsync(z, 0, pairs * P * sizeof(TZ), STREAM));
#if LF_RFD4P_ZCYCLE_TF32 && LF_RFD4P_PAIR_RECYCLE && LF_RFD4P_FUSE_RECYCLE_INIT
        if (cySize < pairs * P) {
          norm = scratch<float>("rfd4p.cy.norm", pairs * P);
          delta = scratch<float>("rfd4p.cy.delta", pairs * P);
        }
#endif
        normSingleIn<TZ, float>(z, norm, pairs, P, optW(wn("nn.z_cycle_norm.weight")),
                                optW(wn("nn.z_cycle_norm.bias")), d.normType);
        linear<float, float>(norm, delta, pairs, P, P, wn("nn.z_cycle_proj.weight"), true);
#if LF_RFD4P_FUSE_RECYCLE_INIT
        recycleInit(zInitZ, delta, optW(wn("nn.z_cycle_proj.bias")), z, pairs * P, P);
#else
        addOptBias(delta, wn("nn.z_cycle_proj.bias"), pairs, P);
        CK(cudaMemcpyAsync(z, zInitZ, pairs * P * sizeof(TZ), cudaMemcpyDeviceToDevice, STREAM));
        addIntoTK<TZ><<<blocks(pairs * P), 256, 0, STREAM>>>(z, delta, pairs * P);
#endif
      } else if (hasPairTrack) {
        CK(cudaMemcpyAsync(z, zInitZ, pairs * P * sizeof(TZ), cudaMemcpyDeviceToDevice, STREAM));
      }
    } else {
      CK(cudaMemcpyAsync(t.s, sInit, n * D * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      if (hasPairTrack) CK(cudaMemcpyAsync(z, zInitZ, pairs * P * sizeof(TZ), cudaMemcpyDeviceToDevice, STREAM));
    }

    const CondPack& pack =
        cycle == 0
            ? pack0
            : (multiRecycle
                   ? bucketPacks[(size_t)std::min(cycles - cycle - 1, (int)bucketPacks.size() - 1)]
                   : pack1);
    const bool last = cycle == cycles - 1;
    half* carry = nullptr;
    for (int i = 0; i < d.nlayers; ++i) {
      const bool updates = hasPairTrack && d.layerUpdatesPair(i);
      const bool layerBias = hasPairTrack && d.layerHasPairBias(i);
      const bool nextBias = hasPairTrack && (i + 1 < d.nlayers) && d.layerHasPairBias(i + 1);
      const std::string nextPre = "nn.transformer_layers." + std::to_string(i + 1) + ".mhba.mha";
      tokenLayer<TZ>(t.s, z, pack, i, mask, pairMask, d,
                     "nn.transformer_layers." + std::to_string(i), layerBias, &carry,
                     (!updates && layerBias && nextBias) ? &nextPre : nullptr);
      if (updates) {
        pairReprUpdate<TZ>(t.s, z, mask, pairMask, d,
                           "nn.pair_update_layers." + std::to_string(i), i, pairWs.valid() ? &pairWs : nullptr);
      }
      if (last) {
        emit(("o/s" + std::to_string(i)).c_str(), t.s, n * D);
        if (hasPairTrack) emitPair("o/z" + std::to_string(i), z, pairs * P);
        else emit(("o/z" + std::to_string(i)).c_str(), nullptr, 0);
      }
    }
  }

  // The heads, each a norm and a projection off the finished single track.
  float* normed = scratch<float>("rfd4p.head.n", n * D);
  normSingle(t.s, normed, n, D, optW(wn("nn.ca_linear.0.weight")), optW(wn("nn.ca_linear.0.bias")), d.normType);
  linear<float, float>(normed, t.bbCa, n, D, 3, wn("nn.ca_linear.1.weight"), true);
  addOptBias(t.bbCa, wn("nn.ca_linear.1.bias"), n, 3);
  normSingle(t.s, normed, n, D, optW(wn("nn.local_latents_linear.0.weight")),
             optW(wn("nn.local_latents_linear.0.bias")), d.normType);
  linear<float, float>(normed, t.localLatents, n, D, d.latent, wn("nn.local_latents_linear.1.weight"), true);
  addOptBias(t.localLatents, wn("nn.local_latents_linear.1.bias"), n, d.latent);
  if (d.hasSeqReadout && t.logits && hasW(wn("nn.sequence_readout.1.weight"))) {
    normSingle(t.s, normed, n, D, optW(wn("nn.sequence_readout.0.weight")),
               optW(wn("nn.sequence_readout.0.bias")), d.normType);
    linear<float, float>(normed, t.logits, n, D, d.classes, wn("nn.sequence_readout.1.weight"), true);
    addOptBias(t.logits, wn("nn.sequence_readout.1.bias"), n, d.classes);
  }

  if (hasPairTrack) emitPair("o/z", z, pairs * P);
  else emit("o/z", nullptr, 0);

  // The insertion head: plain projections of s, no norm, logits q k^T / sqrt(D).
  if (wantInsertion && t.insertion && hasW(wn("nn.insertion_q_proj.weight")) && hasW(wn("nn.insertion_k_proj.weight"))) {
    float* q = scratch<float>("rfd4p.ins.q", n * D);
    float* k = scratch<float>("rfd4p.ins.k", n * D);
    linear<float, float>(t.s, q, n, D, D, wn("nn.insertion_q_proj.weight"), true);
    addOptBias(q, wn("nn.insertion_q_proj.bias"), n, D);
    linear<float, float>(t.s, k, n, D, D, wn("nn.insertion_k_proj.weight"), true);
    addOptBias(k, wn("nn.insertion_k_proj.bias"), n, D);
    const float alpha = 1.f / sqrtf((float)D), beta = 0.f;
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)n, (int)n, D, &alpha, k, CUDA_R_32F, D,
                    q, CUDA_R_32F, D, &beta, t.insertion, CUDA_R_32F, (int)n,
                    computeType(), CUBLAS_GEMM_DEFAULT));
  }
}

inline void forward(Trunk& t, const float* seq, const float* cond0, const float* cond1,
                    const float* pairF, const float* pairCondF, int nRecycle, bool wantInsertion,
                    const std::function<void(const char*, const float*, size_t)>& tap = nullptr,
                    const std::vector<const float*>* condBuckets = nullptr) {
  if (F32_TF32) {
    forwardT<half>(t, seq, cond0, cond1, pairF, pairCondF, nRecycle, wantInsertion, tap, condBuckets);
  } else {
    forwardT<float>(t, seq, cond0, cond1, pairF, pairCondF, nRecycle, wantInsertion, tap, condBuckets);
  }
}

}  // namespace rfd4p
