// Boltz-2's affinity head (boltz/model/modules/affinity.py, AffinityModule + AffinityHeadsTransformer; boltz2.py's
// ensemble of affinity_module1 and affinity_module2). First written by Tianyue Sun for colabfold-cuda; restructured
// here so the caller states the two token sets and every stage can be held to Boltz-2's own tensors.
//
// Each ensemble, on the trunk pair z and the affinity pass's s_inputs:
//   z  = z_linear(z_norm(z * cross))  +  s_to_z_prod_in1(s)[i]  +  s_to_z_prod_in2(s)[j]
//   z += conditioner(cat[z, embed(distogram of the representative atoms)])   (LN 2C, 2C -> C, two transitions)
//   z  = pair-only pairformer(z, mask = cross)                               (the trunk's own pair blocks)
//   g  = masked mean of z over cross without its diagonal -> out_mlp -> pred_value, pred_score -> logits_binary
// cross is binder x receptor + receptor x binder + binder x binder: the binder is Boltz's affinity_token_mask (the chain
// a job names as the binder), the receptor its mol_type == 0 tokens - PROTEIN only, so a nucleic chain or a second
// ligand is in neither set. The two ensembles' pred_value and sigmoid(logits) are averaged.
#pragma once
#include "pairtrack.cuh"

struct AffinityOut { float value = 0, logit = 0, prob = 0; };
struct AffinityResult { AffinityOut m1, m2; float value = 0, prob = 0; };

// how many of the edges a pair's distance is past: torch's (d.unsqueeze(-1) > boundaries).sum(-1)
__global__ void affinityBinK(const float* xyz, int n, const float* edges, int ne, int* bins) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int i = (int)(ij / n), j = (int)(ij % n);
  float sq = 0;
  for (int k = 0; k < 3; ++k) { float d = xyz[i * 3 + k] - xyz[j * 3 + k]; sq += d * d; }
  float d = sqrtf(sq);
  int b = 0;
  for (int e = 0; e < ne; ++e) b += d > edges[e];
  bins[ij] = b;
}

__global__ void affinityEmbedK(const int* bins, const float* table, float* out, size_t pairs, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= pairs * C) return;
  out[t] = table[(size_t)bins[t / C] * C + t % C];
}

// z[i][j] += row[i] + col[j]
__global__ void affinityBroadcastK(float* z, const float* row, const float* col, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)n * n * C) return;
  size_t ij = t / C; int c = (int)(t % C);
  z[t] += row[(ij / n) * C + c] + col[(ij % n) * C + c];
}

// a pair plane widened to f32 (the trunk's may be bf16) and multiplied by the cross mask
template <class SRC>
__global__ void affinitySelectK(const float* src, const float* m, float* dst, size_t pairs, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < pairs * C) dst[t] = pairLd<SRC>(src, t) * m[t / C];
}

__global__ void affinityConcatK(const float* z, const float* e, float* out, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 2 * C) return;
  size_t r = t / (2 * C); int c = (int)(t % (2 * C));
  out[t] = c < C ? z[r * C + c] : e[r * C + c - C];
}

__global__ void affinityMaskK(const float* binder, const float* receptor, float* m, int n, bool diagonal) {
  size_t ij = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= (size_t)n * n) return;
  int i = (int)(ij / n), j = (int)(ij % n);
  float v = binder[i] * receptor[j] + receptor[i] * binder[j] + binder[i] * binder[j];
  m[ij] = (!diagonal && i == j) ? 0.f : v;
}

// sum(z * m) / (sum(m) + 1e-7) per channel
__global__ void affinityMeanK(const float* z, const float* m, float* out, int n, int C) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  double acc = 0, den = 0;
  for (size_t ij = 0; ij < (size_t)n * n; ++ij) { acc += (double)z[ij * C + c] * m[ij]; den += m[ij]; }
  out[c] = (float)(acc / (den + 1e-7));
}

__global__ void affinityAddK(float* a, const float* b, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i];
}
// y = relu?(y + bias), a vector
__global__ void affinityBiasK(float* y, const float* b, int n, bool relu) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  float v = y[c] + b[c];
  y[c] = relu && v < 0.f ? 0.f : v;
}

using AffinityTap = std::function<void(const std::string&, const float*, size_t)>;

inline void affinityRequire(const std::string& P) {
  auto need = [](const std::string& k) { if (!hasW(k)) { fprintf(stderr, "affinity: missing weight %s\n", k.c_str()); lfExit(1); } };
  for (auto n : { "boundaries", "distBinEmbed", "sToZIn1", "sToZIn2", "zLinear", "zNormScale", "zNormOffset",
                  "condNormScale", "condNormOffset", "condProj", "outMlp0", "outMlp0Bias", "outMlp1", "outMlp1Bias",
                  "logitsBinary", "logitsBinaryBias" }) need(P + "." + n);
  for (int k = 0; k < 3; ++k)
    for (auto h : { ".predValue", ".predScore" }) { need(P + h + std::to_string(k)); need(P + h + std::to_string(k) + "Bias"); }
  for (int t = 0; t < 2; ++t)
    for (auto s : { ".inputLayerNormScale", ".inputLayerNormOffset", ".transition1", ".transition2" })
      need(P + ".cond" + std::to_string(t) + s);
  int nb = (int)M.meta(P + ".blocks");
  for (int i = 0; i < nb; ++i) {
    std::string q = P + ".pf." + std::to_string(i);
    for (auto d : { ".triangleMultiplicationOutgoing", ".triangleMultiplicationIncoming" })
      for (auto s : { ".leftNormInputScale", ".leftNormInputOffset", ".projection", ".gate", ".centerNormScale",
                      ".centerNormOffset", ".outputProjection", ".gatingLinear" }) need(q + d + s);
    for (auto a : { ".pairAttention1", ".pairAttention2" })
      if (!M.has(q + a + ".heads")) { fprintf(stderr, "affinity: missing %s%s.heads\n", q.c_str(), a); lfExit(1); }
    for (auto s : { ".inputLayerNormScale", ".inputLayerNormOffset", ".transition1", ".transition2" }) need(q + ".pairTransition" + s);
  }
}

// One ensemble. trunkPair: n x n x C, bf16 when TRUNK_PAIR16; sInputs: n x Cs; rep: n x 3 (the representative atom of
// each token, Boltz's token_to_rep_atom); binder, receptor: n, 0/1, already zero on padding. All on the device.
inline AffinityOut affinityModule(const float* trunkPair, const float* sInputs, const float* rep, const float* binder,
                                  const float* receptor, int n, const std::string& P, const AffinityTap& tap = {}) {
  const int C = (int)M.meta(P + ".pairChannels"), Cs = (int)M.meta(P + ".singleChannels"), nb = (int)M.meta(P + ".blocks");
  const size_t pairs = (size_t)n * n;
  const bool swap = M.flag("trunk.dialect.swapTransposedBias"), divide = M.flag("trunk.dialect.triangleMulDivideByLength");
  auto show = [&](const char* name, const float* d, size_t len) { if (tap) tap(P + "." + name, d, len); };
  float* mask = scratch<float>("aff.mask", pairs);
  affinityMaskK<<<blocks(pairs), 256, 0, STREAM>>>(binder, receptor, mask, n, true);

  float* base = scratch<float>("aff.z", pairs * C);
  if (TRUNK_PAIR16) affinitySelectK<__nv_bfloat16><<<blocks(pairs * C), 256, 0, STREAM>>>(trunkPair, mask, base, pairs, C);
  else affinitySelectK<float><<<blocks(pairs * C), 256, 0, STREAM>>>(trunkPair, mask, base, pairs, C);
  float* zn = scratch<float>("aff.zn", pairs * C);
  layerNorm2<float, float>(base, zn, pairs, C, P + ".zNormScale", P + ".zNormOffset");
  float* z = scratch<float>("aff.zl", pairs * C);
  linear<float, float>(zn, z, pairs, C, C, P + ".zLinear");
  float* proj = scratch<float>("aff.proj", 2 * (size_t)n * C);
  float* row = proj, *col = proj + (size_t)n * C;
  linear<float, float>(sInputs, row, n, Cs, C, P + ".sToZIn1");     // [:, :, None, :]: indexed by i
  linear<float, float>(sInputs, col, n, Cs, C, P + ".sToZIn2");     // [:, None, :, :]: indexed by j
  affinityBroadcastK<<<blocks(pairs * C), 256, 0, STREAM>>>(z, row, col, n, C);
  show("zIn", z, pairs * C);

  const int ne = (int)lenW(P + ".boundaries");
  if (lenW(P + ".distBinEmbed") != (size_t)(ne + 1) * C) {
    fprintf(stderr, "%s: %d bin edges against a %zu-row embedding\n", P.c_str(), ne, lenW(P + ".distBinEmbed") / C); lfExit(1);
  }
  int* bins = scratch<int>("aff.bins", pairs);
  affinityBinK<<<blocks(pairs), 256, 0, STREAM>>>(rep, n, W(P + ".boundaries"), ne, bins);
  float* embed = scratch<float>("aff.embed", pairs * C);
  affinityEmbedK<<<blocks(pairs * C), 256, 0, STREAM>>>(bins, W(P + ".distBinEmbed"), embed, pairs, C);
  float* cat = scratch<float>("aff.cat", pairs * 2 * C);
  affinityConcatK<<<blocks(pairs * 2 * C), 256, 0, STREAM>>>(z, embed, cat, pairs, C);
  float* ln = scratch<float>("aff.ln", pairs * 2 * C);
  layerNorm2<float, float>(cat, ln, pairs, 2 * C, P + ".condNormScale", P + ".condNormOffset");
  float* cond = scratch<float>("aff.cond", pairs * C);
  linear<float, float>(ln, cond, pairs, 2 * C, C, P + ".condProj");
  transition<float>(cond, pairs, C, 2, P + ".cond0");
  transition<float>(cond, pairs, C, 2, P + ".cond1");
  affinityAddK<<<blocks(pairs * C), 256, 0, STREAM>>>(z, cond, pairs * C);
  show("zCond", z, pairs * C);
  // the conditioner's planes back before the stack, whose own buffers are the shared tri./grid./tr. families
  releaseScratch({ "aff.z", "aff.zn", "aff.embed", "aff.cat", "aff.ln", "aff.cond", "aff.bins" });

  const bool allOnes = MASK_ALL_ONES;
  MASK_ALL_ONES = false;          // (the fold's real-tokens shortcut: this mask is the cross set, never all ones)
  for (int k = 0; k < nb; ++k) pairUpdates<float>(z, mask, n, C, P + ".pf." + std::to_string(k), swap, divide, 4, true);
  MASK_ALL_ONES = allOnes;
  show("zStack", z, pairs * C);

  float* readMask = scratch<float>("aff.readMask", pairs);
  affinityMaskK<<<blocks(pairs), 256, 0, STREAM>>>(binder, receptor, readMask, n, false);
  const int S = (int)(lenW(P + ".outMlp1") / C);
  float* g = scratch<float>("aff.g", 2 * (size_t)C + 3 * (size_t)S + 2);
  float* g2 = g + C, *h = g2 + C, *a = h + S, *b = a + S, *o = b + S;
  affinityMeanK<<<blocks(C), 256, 0, STREAM>>>(z, readMask, g, n, C);
  show("g", g, C);
  linear<float, float>(g, g2, 1, C, C, P + ".outMlp0");
  affinityBiasK<<<blocks(C), 256, 0, STREAM>>>(g2, W(P + ".outMlp0Bias"), C, true);
  linear<float, float>(g2, h, 1, C, S, P + ".outMlp1");
  affinityBiasK<<<blocks(S), 256, 0, STREAM>>>(h, W(P + ".outMlp1Bias"), S, true);
  for (int w = 0; w < 2; ++w) {                     // pred_value, pred_score off the same readout: S -> S -> S -> 1
    const std::string pre = P + (w == 0 ? ".predValue" : ".predScore");
    linear<float, float>(h, a, 1, S, S, pre + "0");
    affinityBiasK<<<blocks(S), 256, 0, STREAM>>>(a, W(pre + "0Bias"), S, true);
    linear<float, float>(a, b, 1, S, S, pre + "1");
    affinityBiasK<<<blocks(S), 256, 0, STREAM>>>(b, W(pre + "1Bias"), S, true);
    linear<float, float>(b, o + w, 1, S, 1, pre + "2");
    affinityBiasK<<<1, 32, 0, STREAM>>>(o + w, W(pre + "2Bias"), 1, false);
  }
  std::vector<float> res = download(o, 2), lw = download(W(P + ".logitsBinary"), 1), lb = download(W(P + ".logitsBinaryBias"), 1);
  AffinityOut out;
  out.value = res[0];
  out.logit = res[1] * lw[0] + lb[0];
  out.prob = 1.f / (1.f + expf(-out.logit));
  releaseScratch({ "aff." });
  return out;
}

// The head's s_inputs: Boltz's input embedder with affinity=True (trunkv2.py InputEmbedder), which differs from the
// trunk's only in its profile term - msa_profile_encoding([profile_affinity, deletion_mean_affinity]), a bias-free
// projection - so it is the trunk's s_inputs (s, n x C, in place) less the profile that read plus the head's (atom.cuh
// targetFeatSumK's terms: the 31 profile rows, the deletion mean's, and Boltz's DN rows on a DNA token)
__global__ void affinityInputsK(float* s, const float* profile, const float* delMean, const float* affProfile,
                                const int* isDna, const float* wProf, const float* dnProf, int n, int C) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n * C) return;
  const int t = (int)(i / C), c = (int)(i % C);
  float v = 0;
  for (int k = 0; k < 31; ++k) v += (affProfile[t * 31 + k] - profile[t * 31 + k]) * wProf[k * C + c];
  v -= delMean[t] * wProf[31 * C + c];            // (the head's deletion mean is zero)
  if (dnProf && isDna && isDna[t]) v += (affProfile[t * 31 + 30] - profile[t * 31 + 30]) * dnProf[c];
  s[i] += v;
}

// Both ensembles, averaged as boltz2.py averages them (pred_value, and the probabilities - not the logits).
inline AffinityResult affinityHead(const float* trunkPair, const float* sInputs, const float* rep, const float* binder,
                                   const float* receptor, int n, const AffinityTap& tap = {}) {
  if (M.flag("affinity.absent")) {
    fprintf(stderr, "this boltz2 blob carries no affinity head: convert one with colabfold-jax's\n"
                    "  converters.convert --model boltz2 --affinity-checkpoint boltz2_aff.ckpt\n");
    lfExit(1);
  }
  affinityRequire("affinity.m1"); affinityRequire("affinity.m2");
  AffinityResult r;
  r.m1 = affinityModule(trunkPair, sInputs, rep, binder, receptor, n, "affinity.m1", tap);
  r.m2 = affinityModule(trunkPair, sInputs, rep, binder, receptor, n, "affinity.m2", tap);
  r.value = 0.5f * (r.m1.value + r.m2.value);
  r.prob = 0.5f * (r.m1.prob + r.m2.prob);
  pages::trim();
  return r;
}
