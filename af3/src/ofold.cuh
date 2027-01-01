// OFold (OTeam-AI4S/OFold, checkpoint ofold-high) in CUDA: cf-af3 --family=ofold. Its own network (ofold_net*.cuh),
// not a branch of the AF3 trunk, read from af3-any-model's ofold blob as published; its input is cpp/featurise's
// OFold feature dict (ofold.* in model.idx). Held to colabfold-jax's network/ofold.py and genuine OFold: an input with
// an oracle (--oracle=<dir>, dev/tools/af3/ofold_oracle/) is checked seam by seam.
#pragma once
#include "ofold_net3.cuh"
#include "../../cpp/featurise/ptm.h"
#include "../../cpp/featurise/run_defaults.h"
#include "../../cpp/featurise/run_flags.h"
#include "../../cpp/featurise/standalone_api.h"
#include "../../cpp/af3/src/scores.cuh"

namespace ofo {

struct Host {
  int T, A, S, NT, FA, FT;
  std::vector<int> tokMask, resIdx, chain, entity, sym, tokIdx, atomTok, atomMask, space, atomSlot, rep, refMask, isPoly;
  std::vector<int> msaTok, msaDel, tRt;
  std::vector<int> cyc;      // each token's cyclic chain period (ofold.cyclic_period); empty with no cyclic chain
  std::vector<float> atomFeat, pos, tokFeat, charge, bonds, tDist, tPb, tUv, tFr;
};
inline std::vector<int> ints(const std::string& k, size_t n) {
  if (!M.has(k) || M.len(k) != n) lfFailJob("ofold: the input has no " + k + " of " + std::to_string(n) + " (re-featurise it)");
  const int* p = M.i(k); return std::vector<int>(p, p + n);
}
inline std::vector<float> floats(const std::string& k, size_t n) {
  if (!M.has(k) || M.len(k) != n) lfFailJob("ofold: the input has no " + k + " of " + std::to_string(n) + " (re-featurise it)");
  const float* p = M.f(k); return std::vector<float>(p, p + n);
}
inline Host readInput() {
  Host h;
  h.T = (int)M.meta("ofold.tokens"); h.A = (int)M.meta("ofold.atoms"); h.S = (int)M.meta("ofold.msaRows");
  h.FA = (int)M.meta("ofold.atomFeatureWidth"); h.FT = (int)M.meta("ofold.tokenFeatureWidth");
  h.NT = (int)M.meta("ofold.templateSlots", 0);
  const size_t T = h.T, A = h.A;
  const std::string F = "ofold.";
  h.tokMask = ints(F + "token_mask", T); h.resIdx = ints(F + "residue_index", T); h.chain = ints(F + "chain_index", T);
  if (M.has(F + "cyclic_period")) h.cyc = ints(F + "cyclic_period", T);
  h.entity = ints(F + "entity_index", T); h.sym = ints(F + "symmetry_index", T); h.tokIdx = ints(F + "token_index", T);
  h.atomFeat = floats(F + "atom_features", A * h.FA); h.atomTok = ints(F + "atom_to_token", A);
  h.atomMask = ints(F + "atom_mask", A); h.pos = floats(F + "reference_positions", A * 3);
  h.space = ints(F + "reference_space_id", A); h.atomSlot = ints(F + "atom_token_index", A);
  h.rep = ints(F + "token_representative_atom_index", T); h.tokFeat = floats(F + "token_features", T * h.FT);
  h.refMask = ints(F + "reference_mask", A); h.charge = floats(F + "reference_charges", A);
  h.bonds = floats(F + "token_bonds", T * T); h.isPoly = ints(F + "atom_is_polymer", A);
  h.msaTok = ints(F + "msa_tokens", (size_t)h.S * T); h.msaDel = ints(F + "msa_deletion_counts", (size_t)h.S * T);
  if (h.NT) {
    const size_t P = T * T, n = h.NT;
    h.tDist = floats(F + "template.distogram", n * P * 39); h.tPb = floats(F + "template.pseudo_beta_mask", n * P);
    h.tRt = ints(F + "template.residue_type_ids", n * T); h.tUv = floats(F + "template.unit_vector", n * P * 3);
    h.tFr = floats(F + "template.backbone_frame_mask", n * P);
  }
  return h;
}
// the featuriser's reference positions are its conformers' own frames; OFold's processor moves each reference space by
// a uniform translation in [-1, 1]^3 and then a uniform rotation (Shoemake), pos' = R (pos + t) - done here, from the seed
inline void augmentReferences(Host& h, uint64_t seed) {
  std::mt19937_64 g(seed * 0x9e3779b97f4a7c15ull + 0x0f01d);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::map<int, std::array<double, 12>> by;
  for (int a = 0; a < h.A; ++a) {
    auto it = by.find(h.space[a]);
    if (it == by.end()) {
      std::array<double, 12> r{};
      double t[3]; for (double& v : t) v = 2 * u(g) - 1;
      const double u1 = u(g), u2 = u(g), u3 = u(g);
      const double q[4] = {std::sqrt(1 - u1) * std::sin(2 * M_PI * u2), std::sqrt(1 - u1) * std::cos(2 * M_PI * u2),
                           std::sqrt(u1) * std::sin(2 * M_PI * u3), std::sqrt(u1) * std::cos(2 * M_PI * u3)};
      const double x = q[0], y = q[1], z = q[2], w = q[3];
      const double R[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                           2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                           2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
      for (int k = 0; k < 9; ++k) r[k] = R[k];
      for (int k = 0; k < 3; ++k) r[9 + k] = t[k];
      it = by.emplace(h.space[a], r).first;
    }
    const auto& r = it->second;
    const double p[3] = {h.pos[a * 3] + r[9], h.pos[a * 3 + 1] + r[10], h.pos[a * 3 + 2] + r[11]};
    for (int d = 0; d < 3; ++d) h.pos[a * 3 + d] = (float)(r[d * 3] * p[0] + r[d * 3 + 1] * p[1] + r[d * 3 + 2] * p[2]);
  }
}

constexpr int CLASS_MONOMER[NTOK] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                      2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
                                      3, 3, 3, 0, 0, 0, 0, 0, 0};
constexpr int INTER_PAIR[4][4] = {{4, 5, 6, 7}, {5, 8, 9, 10}, {6, 9, 11, 12}, {7, 10, 12, 13}};

template <class V> inline auto put(const V& h) {
  using T = typename V::value_type;
  T* d = nullptr; CK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)));
  if (!h.empty()) CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
inline Ctx buildCtx(const Host& h, std::vector<void*>& owned) {
  Ctx c;
  auto keep = [&](auto* p) { owned.push_back((void*)p); return p; };
  const int T = h.T, A = h.A;
  c.T = T; c.A = A; c.NW = (A + WQ - 1) / WQ; c.AP = c.NW * WQ; c.S = h.S; c.NT = h.NT; c.FA = h.FA; c.FT = h.FT;
  const int AP = c.AP, NW = c.NW;
  std::vector<float> atomMask(AP, 0), refMask(AP, 0), pos((size_t)AP * 3, 0), charge(AP, 0), feat((size_t)AP * h.FA, 0);
  std::vector<int> atomTok(AP, 0), atomTokNeg(AP, -1), slot(AP, 0);
  for (int a = 0; a < A; ++a) {
    atomMask[a] = h.atomMask[a] ? 1.f : 0.f; refMask[a] = h.refMask[a] ? 1.f : 0.f;
    const bool avail = h.atomMask[a] && h.refMask[a];
    for (int d = 0; d < 3; ++d) pos[a * 3 + d] = avail ? h.pos[a * 3 + d] : 0.f;
    charge[a] = h.charge[a];
    std::copy(h.atomFeat.begin() + (size_t)a * h.FA, h.atomFeat.begin() + (size_t)(a + 1) * h.FA, feat.begin() + (size_t)a * h.FA);
    atomTok[a] = atomTokNeg[a] = h.atomTok[a]; slot[a] = h.atomSlot[a];
  }
  c.atomMask = keep(put(atomMask)); c.refMask = keep(put(refMask)); c.refPos = keep(put(pos)); c.charge = keep(put(charge));
  c.atomFeat = keep(put(feat)); c.atomTok = keep(put(atomTok)); c.atomTokNeg = keep(put(atomTokNeg)); c.atomSlot = keep(put(slot));
  // tokens
  std::vector<int> mod(T), ids(T);
  for (int t = 0; t < T; ++t) {
    const float* f = &h.tokFeat[(size_t)t * h.FT];
    int best = 0; for (int k = 1; k < NTOK; ++k) if (f[k] > f[best]) best = k;
    ids[t] = best;
    const int cat = CLASS_MONOMER[best];
    mod[t] = cat == 1 ? 0 : cat == 3 ? 1 : cat == 2 ? 2 : 3;
  }
  std::vector<float> tokMask(T), tokFeat((size_t)T * h.FT, 0), pairMask((size_t)T * T), sameChain((size_t)T * T);
  std::vector<int> pairGroup((size_t)T * T), modSafe(T);
  for (int t = 0; t < T; ++t) {
    tokMask[t] = h.tokMask[t] ? 1.f : 0.f; modSafe[t] = h.tokMask[t] ? mod[t] : 0;
    if (h.tokMask[t]) std::copy(h.tokFeat.begin() + (size_t)t * h.FT, h.tokFeat.begin() + (size_t)(t + 1) * h.FT, tokFeat.begin() + (size_t)t * h.FT);
  }
  for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j) {
    const size_t q = (size_t)i * T + j;
    pairMask[q] = tokMask[i] * tokMask[j];
    const bool same = h.chain[i] == h.chain[j];
    sameChain[q] = same ? pairMask[q] : 0.f;
    pairGroup[q] = same ? modSafe[i] : INTER_PAIR[modSafe[i]][modSafe[j]];
  }
  c.tokMask = keep(put(tokMask)); c.tokFeat = keep(put(tokFeat)); c.pairMask = keep(put(pairMask));
  c.sameChainMask = keep(put(sameChain)); c.pairGroup = keep(put(pairGroup)); c.tokGroup = keep(put(mod));
  c.queryTok = keep(put(ids)); c.bonds = keep(put(h.bonds)); c.repAtom = keep(put(h.rep));
  // the polymer mask: token mask and no live non-polymer atom
  std::vector<int> nonPoly(T, 0);
  for (int a = 0; a < A; ++a) if (!h.isPoly[a] && h.atomMask[a]) nonPoly[h.atomTok[a]]++;
  std::vector<float> poly(T);
  for (int t = 0; t < T; ++t) { poly[t] = h.tokMask[t] && !nonPoly[t] ? 1.f : 0.f; c.anyPolymer |= poly[t] != 0.f; }
  c.polyMask = keep(put(poly));
  // atoms of each token (CSR, ascending)
  std::vector<int> start(T + 1, 0), list;
  for (int a = 0; a < A; ++a) start[h.atomTok[a] + 1]++;
  for (int t = 0; t < T; ++t) start[t + 1] += start[t];
  list.resize(A); { std::vector<int> cur(start.begin(), start.end() - 1); for (int a = 0; a < A; ++a) list[cur[h.atomTok[a]]++] = a; }
  c.tokStart = keep(put(start)); c.tokList = keep(put(list));
  // relative position buckets
  std::vector<int> bk((size_t)4 * T * T);
  const size_t P = (size_t)T * T;
  for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j) {
    const size_t q = (size_t)i * T + j;
    const bool sc = h.chain[i] == h.chain[j], sr = h.resIdx[i] == h.resIdx[j], se = h.entity[i] == h.entity[j];
    // a cyclic chain's residue offset wraps at its period, as colabfold-jax ofold.relative_buckets wraps it:
    // d - p * round(d / p) in float32, round half to even (nearbyintf), p of token j
    int d = h.resIdx[i] - h.resIdx[j];
    if (!h.cyc.empty() && h.cyc[j] > 0) { const float p = (float)h.cyc[j]; d = (int)((float)d - p * std::nearbyintf((float)d / p)); }
    const int r = std::clamp(d + 32, 0, 64), tt = std::clamp(h.tokIdx[i] - h.tokIdx[j] + 32, 0, 64);
    const int cc = std::clamp(h.sym[i] - h.sym[j] + 2, 0, 4);
    bk[q] = sc ? r : 65; bk[P + q] = sc && sr ? tt : 65; bk[2 * P + q] = se ? 1 : 0; bk[3 * P + q] = se ? cc : 5;
  }
  c.buckets = keep(put(bk));
  // windows: routing, key indices, local geometry
  std::vector<int> atype(A), achain(A); std::vector<char> avalid(A), avail(A);
  for (int a = 0; a < A; ++a) {
    const int t = h.atomTok[a];
    atype[a] = h.tokMask[t] ? mod[t] : 0; achain[a] = h.chain[t];
    avalid[a] = h.atomMask[a] && h.tokMask[t]; avail[a] = h.atomMask[a] && h.refMask[a];
  }
  std::vector<int> kIdx((size_t)NW * WK), atomGroup(AP, 0), apGroup((size_t)NW * WQ * WK);
  std::vector<float> keyValid((size_t)NW * WK), qValid(AP, 0), apValid((size_t)NW * WQ * WK);
  std::vector<float> dvec((size_t)NW * WQ * WK * 3, 0), dmask((size_t)NW * WQ * WK, 0);
  for (int w = 0; w < NW; ++w) for (int j = 0; j < WK; ++j) {
    int k = w * WQ - (WK - WQ) / 2 + j;
    if (k < 0 || k >= A) k = -1;
    kIdx[(size_t)w * WK + j] = k; keyValid[(size_t)w * WK + j] = k >= 0 && h.atomMask[k] ? 1.f : 0.f;
  }
  for (int a = 0; a < A; ++a) { atomGroup[a] = atype[a]; qValid[a] = avalid[a] ? 1.f : 0.f; }
  for (int w = 0; w < NW; ++w) for (int i = 0; i < WQ; ++i) for (int j = 0; j < WK; ++j) {
    const int qa = w * WQ + i, ka = kIdx[(size_t)w * WK + j];
    const bool qin = qa < A, kin = ka >= 0;
    const int qt = qin ? atype[qa] : 0, kt = kin ? atype[ka] : 0, qc = qin ? achain[qa] : 0, kc = kin ? achain[ka] : 0;
    const size_t s = ((size_t)w * WQ + i) * WK + j;
    apGroup[s] = qc == kc ? qt : INTER_PAIR[qt][kt];
    apValid[s] = (qin && avalid[qa]) && (kin && avalid[ka]) ? 1.f : 0.f;
    const int sq = qin ? h.space[qa] : 0, sk = kin ? h.space[ka] : 0;
    const bool dm = sq == sk && qin && kin && h.atomMask[qa] && h.atomMask[ka] && avail[qa] && avail[ka];
    if (dm) { dmask[s] = 1.f; for (int d = 0; d < 3; ++d) dvec[s * 3 + d] = pos[qa * 3 + d] - pos[ka * 3 + d]; }
  }
  c.kIdx = keep(put(kIdx)); c.keyValid = keep(put(keyValid)); c.atomGroup = keep(put(atomGroup)); c.atomQValid = keep(put(qValid));
  c.atomPairGroup = keep(put(apGroup)); c.atomPairValid = keep(put(apValid)); c.dvec = keep(put(dvec)); c.dmask = keep(put(dmask));
  if (h.NT) {
    c.tDist = keep(put(h.tDist)); c.tPb = keep(put(h.tPb)); c.tUv = keep(put(h.tUv)); c.tFr = keep(put(h.tFr)); c.tRt = keep(put(h.tRt));
  }
  return c;
}
// the pass's MSA: the rows `rows` of the pool, their routing tiled
inline MsaPass msaPass(const Ctx& c, const Host& h, const std::vector<int>& rows, std::vector<void*>& owned) {
  MsaPass mp; mp.S = (int)rows.size();
  const size_t T = c.T;
  std::vector<int> tok(mp.S * T), del(mp.S * T), g(mp.S * T); std::vector<float> v(mp.S * T);
  std::vector<int> mod = [&] { std::vector<int> m(T); CK(cudaMemcpy(m.data(), c.tokGroup, T * 4, cudaMemcpyDeviceToHost)); return m; }();
  for (int s = 0; s < mp.S; ++s) for (size_t t = 0; t < T; ++t) {
    tok[s * T + t] = h.msaTok[(size_t)rows[s] * T + t]; del[s * T + t] = h.msaDel[(size_t)rows[s] * T + t];
    g[s * T + t] = mod[t]; v[s * T + t] = h.tokMask[t] ? 1.f : 0.f;
  }
  mp.tok = put(tok); mp.del = put(del); mp.groups = put(g); mp.valid = put(v);
  owned.push_back(mp.tok); owned.push_back(mp.del); owned.push_back(mp.groups); owned.push_back(mp.valid);
  return mp;
}
// OFold's _sample_msa_indices: a depth uniform in 1..rows (at most 16384), a random permutation's prefix
inline std::vector<std::vector<int>> drawRows(int rows, int passes, uint64_t seed) {
  std::mt19937_64 g(seed * 0xd1342543de82ef95ull + 0x5eed);
  std::vector<std::vector<int>> out;
  for (int p = 0; p < passes; ++p) {
    const int depth = std::min<int>(std::uniform_int_distribution<int>(1, rows)(g), 16384);
    std::vector<int> perm(rows); std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), g);
    perm.resize(depth); out.push_back(perm);
  }
  return out;
}

// ---------------------------------------------------------------- the oracle's seams
inline double relRms(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
  return std::sqrt(num / std::max(den, 1e-30));
}
inline int ORACLE_BAD = 0;
inline double ORACLE_BAR = 1e-3;
inline void seam(const std::string& name, const std::vector<float>& ours, const std::string& key) {
  const std::string k = "oracle/" + key;
  if (!M.has(k)) return;
  if (M.len(k) != ours.size()) { printf("  %-34s length %zu, oracle %zu\n", name.c_str(), ours.size(), (size_t)M.len(k)); ++ORACLE_BAD; return; }
  const double r = relRms(ours.data(), M.f(k), ours.size());
  const bool bad = !(r <= ORACLE_BAR);
  ORACLE_BAD += bad;
  printf("  %-34s relRMS %.3e%s\n", name.c_str(), r, bad ? "  <- off" : "");
}
// the MoE seams: the oracle's own input through our routing and experts; the selected sets compared where not tied
inline void moeSeam(const std::string& tap, const L& ff) {
  const std::string K = "oracle/moe/" + tap + "/";
  if (!M.has(K + "hidden")) return;
  const size_t P = M.len(K + "groups");
  const int C = (int)(M.len(K + "hidden") / P);
  float* x = up(std::vector<float>(M.f(K + "hidden"), M.f(K + "hidden") + P * C));
  std::vector<int> g(P); std::vector<float> v(P);
  for (size_t p = 0; p < P; ++p) { g[p] = (int)(M.has(K + "groups") ? M.i(K + "groups")[p] : 0); v[p] = M.i(K + "mask")[p] ? 1.f : 0.f; }
  int* dg = up(g); float* dv = up(v); float* out = tmpf(P * C);
  // routing: compare the selected sets on positions whose 7th/8th key gap is not a tie
  if (ff.has("gate_weight")) {
    float* lg = tmpf(P * NE); int* sel = tmp<int>(P * TOPK); float* ws = tmpf(P * TOPK); int* cnt = tmp<int>(NE);
    zero(cnt, NE * 4);
    gemmF32(x, ff("router/weight"), lg, P, C, NE);
    routeK<<<blocks(P, 128), 128, 0, STREAM>>>(lg, dg, dv, ff("routing_bias"), ff("global_routing_bias"), sel, ws, cnt, P);
    std::vector<int> hs(P * TOPK); CK(cudaMemcpy(hs.data(), sel, hs.size() * 4, cudaMemcpyDeviceToHost));
    const int* os = M.i(K + "selected"); const float* gap = M.f(K + "gap");
    size_t compared = 0, differ = 0;
    for (size_t p = 0; p < P; ++p) {
      if (!v[p] || gap[p] < 1e-5f) continue;
      ++compared;
      std::set<int> a(hs.begin() + p * TOPK, hs.begin() + (p + 1) * TOPK), b(os + p * TOPK, os + (p + 1) * TOPK);
      differ += a != b;
    }
    printf("  %-34s %zu of %zu untied positions choose other experts\n", ("moe " + tap + " routing").c_str(), differ, compared);
    ORACLE_BAD += differ != 0;
    fr(lg); fr(sel); fr(ws); fr(cnt);
    moeSwiglu(ff, x, out, P, C, dg, dv);
  } else {
    moeRelu(ff, x, out, P, C, dg, dv);
  }
  seam("moe " + tap + " output", down(out, P * C), "moe/" + tap + "/output");
  fr(x); fr(dg); fr(dv); fr(out);
}

// ---------------------------------------------------------------- the fold
struct Opts {
  std::string dir, out = "fold.pdb", oracle;
  uint64_t seed = 42; int samples = 1, steps = 200, recycles = 3; bool recyclesGiven = false, samplesGiven = false, stepsGiven = false;
  DiffusionOptions diff;
};
inline std::vector<float> plddtOf(const std::vector<float>& logits, int A, int bins) {   // expected value, bins over [0, 100]
  std::vector<float> out(A);
  for (int a = 0; a < A; ++a) {
    const float* l = &logits[(size_t)a * bins];
    float mx = -INFINITY; for (int b = 0; b < bins; ++b) mx = std::max(mx, l[b]);
    double s = 0, e = 0;
    for (int b = 0; b < bins; ++b) { double p = std::exp(l[b] - mx); s += p; e += p * (b + 0.5) * (100.0 / bins); }
    out[a] = (float)(e / s);
  }
  return out;
}
inline void writeOfoldPdb(const std::string& tmpl, const std::string& out, const float* x, const std::vector<float>& plddt) {
  std::ifstream in(tmpl);
  if (!in) lfFailJob("no " + tmpl + " (cpp/featurise writes it with the OFold input)");
  FILE* f = openOut(out, "w");
  std::string line;
  while (std::getline(in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      const int atom = (int)lround(atof(line.substr(30, 8).c_str())) * 1000 + (int)lround(atof(line.substr(38, 8).c_str()));
      char buf[96];
      snprintf(buf, sizeof buf, "%8.3f%8.3f%8.3f%6.2f%6.2f", x[atom * 3], x[atom * 3 + 1], x[atom * 3 + 2], 1.0, plddt[atom]);
      line = line.substr(0, 30) + buf + line.substr(66);
    }
    fprintf(f, "%s\n", line.c_str());
  }
  closeOut(f, out);
}

inline std::string stemOf(const std::string& out) {
  const size_t dot = out.rfind('.'), slash = out.rfind('/');
  return dot != std::string::npos && (slash == std::string::npos || dot > slash) ? out.substr(0, dot) : out;
}

// A sample's confidences, AlphaFold 3's files and scores as the JAX port reports them (colabfold-jax model.py
// _opendde_confidence: OFold's bins are OpenDDE's - pLDDT 50 over [0, 100], PAE and PDE 64 over [0, 32]): pTM and ipTM off
// the global TM term anchored on the tokens with frames, the chain-level ones off the interface term
// (cpp/featurise/ptm.h, every port's definition), the ranking score AF3's with its clash and disorder terms (scores.cuh)
struct OfoldScores { std::vector<float> plddt, pae, term; double ptm = NAN, iptm = NAN, meanPlddt = 0, ranking = 0; StructureScores ss{}; };
struct OfoldOut {
  Json ref; std::vector<ScoreAtom> atoms; std::vector<ScoreChain> chains;
  std::vector<int> isLigand; std::vector<char> frame; std::vector<float> live, contact; ptm::Layout L;
};

// For CIF use confidence.template.json directly. The PDB template has already
// shortened chain IDs, CCD codes and atom names and wrapped the serials.
struct OfoldWriter {
  std::string stem, tmpl;
  bool cif;
  const std::vector<ScoreAtom>& atoms;
  std::vector<std::pair<size_t, size_t>> links;

  OfoldWriter(const Opts& o, OfoldOut& oo)
      : stem(stemOf(o.out)), tmpl(o.dir + "/pdb.template"), cif(cifPath(o.out)), atoms(oo.atoms) {
    if (!cif) return;
    // The exporter left-pads nucleotide names for PDB. Keep res (used
    // for scoring) intact. Only comp goes into the CIF categories.
    for (auto& a : oo.atoms) {
      if (a.slot >= atoms.size()) lfFailJob("ofold: bad atom slot in confidence.template.json");
      a.comp.erase(0, a.comp.find_first_not_of(' '));
    }
    const Json* bonds = oo.ref.get("bonds");
    if (!bonds || bonds->arr.empty()) return;
    // Bonds name dense slots, whereas writeCif takes atom row indices.
    std::vector<size_t> row(atoms.size(), atoms.size());
    for (size_t i = 0; i < atoms.size(); ++i) row[atoms[i].slot] = i;
    auto endpoint = [&](const Json& v) {
      if (v.t != Json::NUM || !(v.num >= 0 && v.num < row.size()) || v.num != (size_t)v.num ||
          row[(size_t)v.num] == atoms.size()) lfFailJob("ofold: bad bond atom in confidence.template.json");
      return row[(size_t)v.num];
    };
    for (const auto& b : bonds->arr) {
      if (b.arr.size() != 2) lfFailJob("ofold: bad bond in confidence.template.json");
      links.emplace_back(endpoint(b.arr[0]), endpoint(b.arr[1]));
    }
  }

  std::string samplePath(int s) const {
    return stem + "_sample" + std::to_string(s) + (cif ? ".cif" : ".pdb");
  }

  void write(const std::string& path, const float* xs, const std::vector<float>& plddt) const {
    if (!cif) return writeOfoldPdb(tmpl, path, xs, plddt);
    try {
      // xs points into one padded sample. Only the real atom slots are needed.
      writeCif(path, std::vector<float>(xs, xs + 3 * atoms.size()), plddt.data(), atoms, links);
    } catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
  }

  void writeRanking(uint64_t seed, const std::vector<double>& scores) const {
    if (scores.size() < 2) return;
    const std::string path = stem + "_ranking_scores.csv";
    FILE* f = openOut(path, "w");
    fprintf(f, "seed,sample,ranking_score\n");
    for (size_t s = 0; s < scores.size(); ++s)
      fprintf(f, "%llu,%zu,%.17g\n", (unsigned long long)seed, s, scores[s]);
    closeOut(f, path);
  }
};

inline OfoldOut ofoldOutputs(const Host& h, const std::string& dir, const std::vector<float>& dist) {
  OfoldOut o; const int T = h.T;
  std::ifstream in(dir + "/confidence.template.json");
  if (!in) lfFailJob("no " + dir + "/confidence.template.json (cpp/featurise writes it with the OFold input)");
  o.ref = Json::parse(std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
  for (const char* name : {"tokens", "token_chain_ids", "token_res_ids"}) {
    const Json* col = o.ref.get(name);
    if (!col || (int)col->arr.size() != T)
      lfFailJob("confidence.template.json needs " + std::to_string(T) + " entries for " + name);
  }
  const Json* atoms = o.ref.get("atoms");
  if (!atoms || (int)atoms->arr.size() != h.A)
    lfFailJob("confidence.template.json needs " + std::to_string(h.A) + " atom rows");
  for (auto& row : atoms->arr) {
    const auto& v = row.arr; ScoreAtom a;
    a.slot = (size_t)v[0].num; a.chain = v[1].str; a.seq = (int)v[2].num; a.res = a.comp = v[3].str; a.name = v[4].str;
    a.element = v[5].str; a.molecule = (int)v[6].num; a.het = v[7].num != 0; a.icode = ' ';
    o.atoms.push_back(a);
  }
  o.chains = scoreChains(o.atoms);
  o.isLigand.resize(T); o.live.resize(T);
  std::vector<float> rp((size_t)T * 3); std::vector<char> rl(T);
  for (int t = 0; t < T; ++t) {
    const float* f = &h.tokFeat[(size_t)t * h.FT];
    int best = 0; for (int k = 1; k < NTOK; ++k) if (f[k] > f[best]) best = k;
    o.isLigand[t] = CLASS_MONOMER[best] == 0;        // (CLASS_MONOMER 0: not a polymer monomer)
    o.live[t] = h.tokMask[t] ? 1.f : 0.f;
    const int a = h.rep[t];
    rl[t] = a >= 0 && a < h.A && h.refMask[a];
    for (int d = 0; d < 3; ++d) rp[(size_t)t * 3 + d] = rl[t] ? h.pos[(size_t)a * 3 + d] : 0.f;
  }
  o.frame = ptm::frameMask(T, o.isLigand.data(), h.chain.data(), h.resIdx.data(), rp.data(), rl.data());
  for (int t = 0; t < T; ++t) if (!h.tokMask[t]) o.frame[t] = 0;
  o.L = ptm::layout(h.chain.data(), o.live.data(), T);
  // the contact map: P(d < 8 A), the distogram bins whose centre lies below 8 A (ofold.contact_probability)
  const int B = (int)(dist.size() / ((size_t)T * T));
  o.contact.assign((size_t)T * T, 0.f);
  for (size_t q = 0; q < (size_t)T * T; ++q) {
    const float* l = &dist[q * B]; float mx = -INFINITY; for (int b = 0; b < B; ++b) mx = std::max(mx, l[b]);
    double tot = 0, c = 0;
    for (int b = 0; b < B; ++b) { const double e = std::exp(l[b] - mx); tot += e; if (2.3125 + (21.6875 - 2.3125) / B * (b + 0.5) < 8.0) c += e; }
    o.contact[q] = o.live[q / T] * o.live[q % T] ? (float)(c / tot) : 0.f;
  }
  return o;
}
inline OfoldScores ofoldScores(const Host& h, const OfoldOut& o, const Confidence& cf, const float* x) {
  OfoldScores r; const int T = h.T, A = h.A;
  r.plddt = plddtOf(cf.plddt, A, (int)(cf.plddt.size() / A));
  int na = 0; for (auto& a : o.atoms) { r.meanPlddt += r.plddt[a.slot]; ++na; } r.meanPlddt /= std::max(na, 1);
  const int B = (int)(cf.pae.size() / ((size_t)T * T));
  std::vector<float> centres(B); for (int b = 0; b < B; ++b) centres[b] = 32.f / B * (b + 0.5f);
  int live = 0; for (int t = 0; t < T; ++t) live += h.tokMask[t] != 0;
  const double d0 = ptm::d0(live);
  r.pae.assign((size_t)T * T, 0.f);
  std::vector<double> gterm((size_t)T * T, 0.0);
  for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j) {
    if (!h.tokMask[i] || !h.tokMask[j]) continue;
    const float* l = &cf.pae[((size_t)i * T + j) * B];
    float mx = -INFINITY; for (int b = 0; b < B; ++b) mx = std::max(mx, l[b]);
    double tot = 0, e = 0, tm = 0;
    for (int b = 0; b < B; ++b) { const double p = std::exp(l[b] - mx); tot += p; e += p * centres[b]; tm += p / (1 + centres[b] * centres[b] / (d0 * d0)); }
    r.pae[(size_t)i * T + j] = (float)(e / tot); gterm[(size_t)i * T + j] = tm / tot;
  }
  // pTM: the best anchor's mean over every token; ipTM: over the tokens of other chains (AF3 confidences.py)
  double bp = -INFINITY, bi = -INFINITY; bool multi = o.L.nc() > 1;
  for (int i = 0; i < T; ++i) {
    if (!o.frame[i]) continue;
    double sa = 0, si = 0; int na2 = 0, ni = 0;
    for (int j = 0; j < T; ++j) {
      if (!h.tokMask[j]) continue;
      sa += gterm[(size_t)i * T + j]; ++na2;
      if (h.chain[j] != h.chain[i]) { si += gterm[(size_t)i * T + j]; ++ni; }
    }
    if (na2) bp = std::max(bp, sa / na2);
    if (ni) bi = std::max(bi, si / ni);
  }
  r.ptm = std::isfinite(bp) ? bp : NAN; r.iptm = multi && std::isfinite(bi) ? bi : NAN;
  r.term = ptm::interfaceTerm(cf.pae.data(), T, B, o.L, ptm::tables(o.L, centres.data(), B));
  r.ss = { hasClash(o.atoms, o.chains, x), fractionDisordered(o.atoms, o.chains, x) };
  r.ranking = rankingScore(r.ptm, r.iptm, r.ss);
  return r;
}
// <stem>_confidences.json and <stem>_summary_confidences.json, the layout the af3 port writes (sampler.cuh writeConfidences)
inline void writeOfoldConfidences(const std::string& pdbPath, const Host& h, const OfoldOut& o, const OfoldScores& r) {
  const std::string stem = stemOf(pdbPath);
  const int T = h.T;
  std::vector<int> order; for (auto& v : o.ref.get("tokens")->arr) order.push_back((int)v.num);
  auto& ids = o.ref.get("token_chain_ids")->arr; auto& res = o.ref.get("token_res_ids")->arr;
  auto reorder = [&](const std::vector<float>& m) {
    std::vector<float> out((size_t)T * T);
    for (int i = 0; i < T; ++i) for (int k = 0; k < T; ++k) out[(size_t)i * T + k] = m[(size_t)order[i] * T + order[k]];
    return out;
  };
  std::string j = "{\"atom_chain_ids\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) { if (k) j += ", "; j += "\"" + o.atoms[k].chain + "\""; }
  j += "],\n \"atom_plddts\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) {
    if (k) j += ", ";
    char b[64]; auto e = std::to_chars(b, b + sizeof b, r.plddt[o.atoms[k].slot], std::chars_format::fixed, 2); j.append(b, e.ptr);
  }
  j += "],\n \"contact_probs\": "; appendMatrix2(j, reorder(o.contact).data(), T);
  j += ",\n \"pae\": "; appendMatrix2(j, reorder(r.pae).data(), T);
  j += ",\n \"token_chain_ids\": [";
  for (int i = 0; i < T; ++i) { if (i) j += ", "; j += "\"" + ids[i].str + "\""; }
  j += "],\n \"token_res_ids\": [";
  for (int i = 0; i < T; ++i) { if (i) j += ", "; j += std::to_string((int)res[i].num); }
  j += "]}\n";
  FILE* f = openOut(stem + "_confidences.json", "w");
  fwrite(j.data(), 1, j.size(), f);
  closeOut(f, stem + "_confidences.json");
  // the chain-level scores, in the chains' order (by chain index), named by the job's ids
  const int nc = o.L.nc();
  std::vector<std::string> cid(nc);
  for (int t = 0; t < T; ++t) if (o.L.of[order[t]] >= 0) cid[o.L.of[order[t]]] = ids[t].str;
  const ptm::Chains cs = ptm::chainScores(r.term.data(), T, o.L, o.frame.data());
  auto num = [](double v) { char b[32]; if (std::isfinite(v)) snprintf(b, sizeof b, "%.2f", v); else snprintf(b, sizeof b, "null"); return std::string(b); };
  auto list = [&](const std::vector<double>& v) { std::string s = "["; for (size_t a = 0; a < v.size(); ++a) s += (a ? ", " : "") + num(v[a]); return s + "]"; };
  auto mat = [&](const std::vector<double>& v) {
    std::string s = "[";
    for (int a = 0; a < nc; ++a) { s += a ? ", [" : "["; for (int b = 0; b < nc; ++b) s += (b ? ", " : "") + num(v[(size_t)a * nc + b]); s += "]"; }
    return s + "]";
  };
  std::vector<double> chainPl(nc, 0), cnt(nc, 0), paeMin((size_t)nc * nc, INFINITY), maxContact((size_t)nc * nc, NAN);
  for (auto& a : o.atoms) { const int t = h.atomTok[a.slot], k = o.L.of[t]; if (k >= 0) { chainPl[k] += r.plddt[a.slot]; cnt[k] += 1; } }
  for (int k = 0; k < nc; ++k) chainPl[k] = cnt[k] ? chainPl[k] / cnt[k] : NAN;
  for (int i = 0; i < T; ++i) for (int k = 0; k < T; ++k) {
    const int a = o.L.of[i], b = o.L.of[k];
    if (a < 0 || b < 0) continue;
    if (o.frame[i]) paeMin[(size_t)a * nc + b] = std::min(paeMin[(size_t)a * nc + b], (double)r.pae[(size_t)i * T + k]);
    if (k > i && !(a == b && std::abs(h.resIdx[i] - h.resIdx[k]) <= 6)) {
      double& m = maxContact[(size_t)a * nc + b]; const double v = o.contact[(size_t)i * T + k];
      if (!(m >= v)) { m = v; maxContact[(size_t)b * nc + a] = v; }
    }
  }
  std::string s = "{\n  \"chain_ids\": [";
  for (int a = 0; a < nc; ++a) s += (a ? ", \"" : "\"") + cid[a] + "\"";
  s += "],\n  \"chain_pair_iptm\": " + mat(cs.pair) + ",\n  \"chain_pair_max_contact\": " + mat(maxContact) +
       ",\n  \"chain_plddt\": " + list(chainPl) + ",\n  \"chain_ptm\": " + list(cs.ptm) + ",\n";
  if (nc > 1) s += "  \"chain_iptm\": " + list(cs.iptm) + ",\n";
  s += "  \"chain_pair_pae_min\": " + mat(paeMin) + ",\n";
  if (std::isfinite(r.iptm)) s += "  \"iptm\": " + num(r.iptm) + ",\n";
  char tail[256];
  snprintf(tail, sizeof tail, "  \"ptm\": %.2f,\n  \"ranking_score\": %.2f,\n  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
           r.ptm, r.ranking, r.ss.disordered, r.ss.clash ? 1.0 : 0.0, r.meanPlddt);
  s += tail;
  f = openOut(stem + "_summary_confidences.json", "w");
  fwrite(s.data(), 1, s.size(), f);
  closeOut(f, stem + "_summary_confidences.json");
}

inline int foldOne(const Opts& o) {
  const auto tStart = std::chrono::steady_clock::now();
  const bool oracle = M.has("oracle/tap/token_embedding");
  if (oracle) ORACLE_BAD = 0;
  Host h = readInput();
  if (!oracle) augmentReferences(h, o.seed);
  // The context uploads, the current MSA pass and both retained tmpf
  // results also need owners on oracle returns and failed served jobs.
  struct FoldStorage {
    std::vector<void*> owned, pass;
    Trunk t{};
    DenoiseCtx d{};
    ~FoldStorage() {
      fr(t.emb);
      fr(d.atomCond);
      CK(cudaStreamSynchronize(STREAM));
      for (void* q : pass) CK(cudaFree(q));
      for (void* q : owned) CK(cudaFree(q));
      freeFoldOwned();
    }
  } storage;
  Ctx c = buildCtx(h, storage.owned);
  printf("OFold: %d tokens, %d atoms, %d MSA rows, %d template slots%s\n", c.T, c.A, c.S, c.NT, oracle ? " (oracle)" : "");
  auto t0 = std::chrono::steady_clock::now();
  if (oracle) {
    moeSeam("ie_atom_pair", L{"input_embeddings/atom_pair_encoder/feed_forward/feed_forward/"});
    moeSeam("pf0_pair", L{"pairformer_stack/blocks/pair_update/transition/feed_forward/", 0});
    moeSeam("pf0_single", L{"pairformer_stack/blocks/single_transition/feed_forward/", 0});
  }
  Trunk& t = storage.t;
  trunkInit(c, t);
  if (oracle) {
    seam("token embedding", down(t.emb, (size_t)c.T * t.Ce), "tap/token_embedding");
    seam("single init", down(t.sInit, (size_t)c.T * t.Cs), "tap/single_init");
  }
  std::vector<std::vector<int>> rows;
  if (oracle) for (int k = 0; M.has("oracle/msa_index/" + std::to_string(k)); ++k) {
    const std::string key = "oracle/msa_index/" + std::to_string(k);
    rows.push_back(std::vector<int>(M.i(key), M.i(key) + M.len(key)));
  } else rows = drawRows(c.S, o.recycles + 1, o.seed);
  std::map<std::string, std::vector<float>> taps;
  for (size_t p = 0; p < rows.size(); ++p) {
    auto& passOwned = storage.pass;
    MsaPass mp = msaPass(c, h, rows[p], passOwned);
    trunkPass(c, t, mp, c.pairMask, oracle ? &taps : nullptr, (int)p);
    CK(cudaStreamSynchronize(STREAM));
    for (void* q : passOwned) CK(cudaFree(q));
    passOwned.clear();
    if (oracle)
      for (const char* k : {"msa_pair_", "single_", "pair_"}) {
        const std::string n = k + std::to_string(p);
        seam("pass " + std::to_string(p) + " " + k, taps[n], "tap/" + n);
      }
    // teacher forcing: the next pass (and everything after the trunk) starts from the oracle's own state, so each
    // seam is a stage on the reference's input - MoE routing near-ties make free-running passes diverge in the
    // reference's own reruns (colabfold-jax docs/parity_log.md, OFold section 2)
    if (oracle) {
      const std::string sk = "oracle/tap/single_" + std::to_string(p), zk = "oracle/tap/pair_" + std::to_string(p);
      if (M.has(sk) && M.has(zk)) {
        CK(cudaMemcpy(t.s, M.f(sk), M.len(sk) * 4, cudaMemcpyHostToDevice));
        upPair(t.z, t.z16, M.f(zk), M.len(zk));
      }
    }
    taps.clear();
  }
  CK(cudaStreamSynchronize(STREAM));
  const double trunkS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("trunk: %zu passes in %.2f s\n", rows.size(), trunkS);
  if (oracle) {
    seam("final single", down(t.s, (size_t)c.T * t.Cs), "tap/final_single");
    seam("final pair", downPair(t.z, t.z16, (size_t)c.T * c.T * t.Cz), "tap/final_pair");
  }
  std::vector<float> dist = distogram(c, t);
  if (oracle) seam("distogram", dist, "conf/distogram_logits");
  auto t1 = std::chrono::steady_clock::now();
  if (oracle) {   // the heads and the denoiser's context on the oracle's final trunk state
    CK(cudaMemcpy(t.s, M.f("oracle/tap/final_single"), M.len("oracle/tap/final_single") * 4, cudaMemcpyHostToDevice));
    upPair(t.z, t.z16, M.f("oracle/tap/final_pair"), M.len("oracle/tap/final_pair"));
    dist = distogram(c, t);
    seam("distogram (oracle trunk)", dist, "conf/distogram_logits");
  }
  DenoiseCtx& d = storage.d;
  d = denoiseContext(c, t);
  const size_t Q = (size_t)c.NW * WQ * WK;
  if (oracle) {
    seam("denoiser single", down(d.single, (size_t)c.T * d.Cs), "ctx/single");
    seam("denoiser pair", downPair(d.pair, d.z16, (size_t)c.T * c.T * d.Cz), "ctx/pair");
    std::vector<float> ac = down(d.atomCond, (size_t)c.A * d.Ca);
    seam("atom conditioning", ac, "ctx/atom_conditioning");
    for (int which = 0; which < 2; ++which) {   // [W, 32, 128, nb*H] block-major against ours [nb][W*32*128][H]
      const int nb = 3;
      std::vector<float> b = down(which ? d.decBias : d.encBias, nb * Q * d.Hatom), packed(Q * nb * d.Hatom);
      for (size_t q = 0; q < Q; ++q) for (int k = 0; k < nb; ++k) for (int hh = 0; hh < d.Hatom; ++hh)
        packed[(q * nb + k) * d.Hatom + hh] = b[((size_t)k * Q + q) * d.Hatom + hh];
      seam(which ? "atom decoder bias" : "atom encoder bias", packed, which ? "ctx/atom_decoder_packed_bias" : "ctx/atom_encoder_packed_bias");
    }
    {   // the denoiser on the oracle's own context
      auto load = [&](float* dst, const std::string& k) { CK(cudaMemcpy(dst, M.f("oracle/" + k), M.len("oracle/" + k) * 4, cudaMemcpyHostToDevice)); };
      load(d.single, "ctx/single"); upPair(d.pair, d.z16, M.f("oracle/ctx/pair"), M.len("oracle/ctx/pair"));
      std::vector<float> ac((size_t)c.AP * d.Ca, 0.f);
      std::copy(M.f("oracle/ctx/atom_conditioning"), M.f("oracle/ctx/atom_conditioning") + (size_t)c.A * d.Ca, ac.begin());
      CK(cudaMemcpy(d.atomCond, ac.data(), ac.size() * 4, cudaMemcpyHostToDevice));
      for (int which = 0; which < 2; ++which) {
        const int nb = 3;
        const float* pk = M.f(which ? "oracle/ctx/atom_decoder_packed_bias" : "oracle/ctx/atom_encoder_packed_bias");
        std::vector<float> b(nb * Q * d.Hatom);
        for (size_t q = 0; q < Q; ++q) for (int k = 0; k < nb; ++k) for (int hh = 0; hh < d.Hatom; ++hh)
          b[((size_t)k * Q + q) * d.Hatom + hh] = pk[(q * nb + k) * d.Hatom + hh];
        CK(cudaMemcpy(which ? d.decBias : d.encBias, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
      }
      tokenBiases(c, d);
    }
    for (const char* sg : {"120.0", "5.0", "0.05"}) {
      const std::string K = std::string("den/") + sg + "/";
      if (!M.has("oracle/" + K + "x")) continue;
      const int ns = (int)M.meta("oracle/" + K + "x#0");
      std::vector<float> x((size_t)ns * c.AP * 3, 0.f);
      for (int s = 0; s < ns; ++s) std::copy(M.f("oracle/" + K + "x") + (size_t)s * c.A * 3, M.f("oracle/" + K + "x") + (size_t)(s + 1) * c.A * 3, x.begin() + (size_t)s * c.AP * 3);
      float* dx = up(x); float* dout = tmpf(x.size());
      denoise(c, d, dx, (float)atof(sg), dout, ns);
      std::vector<float> got = down(dout, x.size()), real((size_t)ns * c.A * 3);
      for (int s = 0; s < ns; ++s) std::copy(got.begin() + (size_t)s * c.AP * 3, got.begin() + (size_t)s * c.AP * 3 + (size_t)c.A * 3, real.begin() + (size_t)s * c.A * 3);
      seam(std::string("denoise sigma ") + sg, real, K + "out");
      fr(dx); fr(dout);
    }
    if (M.has("oracle/conf/coords")) {
      const int ns = (int)M.meta("oracle/conf/coords#0");
      std::vector<float> pl, pae, pde, res;
      for (int s = 0; s < ns; ++s) {
        std::vector<float> x((size_t)c.AP * 3, 0.f);
        std::copy(M.f("oracle/conf/coords") + (size_t)s * c.A * 3, M.f("oracle/conf/coords") + (size_t)(s + 1) * c.A * 3, x.begin());
        float* dx = up(x);
        Confidence cf = confidence(c, t, dx, c.pairMask);
        fr(dx);
        pl.insert(pl.end(), cf.plddt.begin(), cf.plddt.end()); pae.insert(pae.end(), cf.pae.begin(), cf.pae.end());
        pde.insert(pde.end(), cf.pde.begin(), cf.pde.end()); res.insert(res.end(), cf.resolved.begin(), cf.resolved.end());
      }
      seam("confidence pLDDT", pl, "conf/plddt_logits");
      seam("confidence PAE", pae, "conf/pae_logits");
      seam("confidence PDE", pde, "conf/pde_logits");
      seam("confidence resolved", res, "conf/resolved_logits");
    }
    printf("oracle: %s (%d seam%s off at relRMS %.0e)\n", ORACLE_BAD ? "FAILED" : "ok", ORACLE_BAD, ORACLE_BAD == 1 ? "" : "s", ORACLE_BAR);
    return ORACLE_BAD ? 1 : 0;
  }
  // the samples
  std::vector<float> mask(c.AP, 0.f);
  for (int a = 0; a < c.A; ++a) mask[a] = h.atomMask[a] ? 1.f : 0.f;
  std::vector<uint64_t> seeds;
  for (int k = 0; k < o.samples; ++k) seeds.push_back(sampleSeed(o.seed, k));
  float* den = odalloc((size_t)o.samples * c.AP * 3);
  std::vector<float> x = sample(o.steps, seeds, mask, [&](const float* noisy, float tHat, const float*) -> const float* {
    denoise(c, d, noisy, tHat, den, o.samples);
    return den;
  }, 0.8, 1.0, 1.003, 1.5, {}, o.diff);
  CK(cudaStreamSynchronize(STREAM));
  const double sampleS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  printf("diffusion: %d samples x %d steps in %.2f s\n", o.samples, o.steps, sampleS);
  // the denoiser's context and the trunk's input pair are done with: the confidence head (a pairformer of its own) gets
  // their bytes
  for (void* q : {(void*)d.pair, (void*)d.tokBias, (void*)d.tokBiasH, (void*)d.encBias, (void*)d.decBias, t.zInit}) freeOwned(q);
  d.pair = nullptr; d.tokBias = nullptr; d.tokBiasH = nullptr; d.encBias = d.decBias = nullptr; t.zInit = nullptr;
  // confidence, per sample; the best by AF3's ranking score written as the fold, every sample beside it
  OfoldOut oo = ofoldOutputs(h, o.dir, dist);
  const OfoldWriter writer(o, oo);
  std::vector<double> ranking;
  int best = 0; double bestScore = -INFINITY; OfoldScores bestR;
  for (int s = 0; s < o.samples; ++s) {
    const float* xs = x.data() + (size_t)s * c.AP * 3;
    float* dx = up(std::vector<float>(xs, xs + (size_t)c.AP * 3));
    Confidence cf = confidence(c, t, dx, c.pairMask);
    fr(dx);
    OfoldScores r = ofoldScores(h, oo, cf, xs);
    printf("sample %d: pLDDT %.2f pTM %.3f%s ranking %.3f\n", s, r.meanPlddt, r.ptm,
           std::isfinite(r.iptm) ? (" ipTM " + std::to_string(r.iptm).substr(0, 5)).c_str() : "", r.ranking);
    if (r.ranking > bestScore) { bestScore = r.ranking; best = s; bestR = r; }
    if (o.samples > 1 && o.out != "/dev/null") {
      ranking.push_back(r.ranking);
      const std::string outPath = writer.samplePath(s);
      writer.write(outPath, xs, r.plddt);
      writeOfoldConfidences(outPath, h, oo, r);
    }
  }
  if (!std::isfinite(bestScore)) lfFailJob("ofold: no sample has a finite ranking score (the fold is not finite)");
  if (o.out != "/dev/null") {
    writer.write(o.out, x.data() + (size_t)best * c.AP * 3, bestR.plddt);
    writeOfoldConfidences(o.out, h, oo, bestR);
  }
  writer.writeRanking(o.seed, ranking);
  {
    char ip[32] = ""; if (std::isfinite(bestR.iptm)) snprintf(ip, sizeof ip, "  ipTM %.4f", bestR.iptm);
    if (o.samples > 1) printf("  best: sample %d\n", best);
    printf("mean pLDDT %.2f  pTM %.4f%s  -> %s\n", bestR.meanPlddt, bestR.ptm, ip, o.out.c_str());
    const auto now = std::chrono::steady_clock::now();
    printf("fold 1: trunk %.1f ms (%zu passes), diffusion %.1f ms (%d steps x %d), total %.1f ms\n", trunkS * 1e3, rows.size(),
           sampleS * 1e3, o.steps, o.samples, std::chrono::duration<double, std::milli>(now - tStart).count());
  }
  return 0;
}

// a fold's own settings, from its flags over `o` (a cold fold's command, or a served job's over the server's): 1 taken,
// 0 not one of them, -1 refused (said)
inline int foldFlag(const std::string& a, Opts& o, bool& seedGiven, bool& defaults, bool& af3Defaults) {
  if (!a.compare(0, 6, "--out=")) o.out = a.substr(6);
  else if (!a.compare(0, 9, "--oracle=")) o.oracle = a.substr(9);
  else if (!a.compare(0, 7, "--seed=")) { if (!lf::seedFlag(a.c_str() + 7, o.seed)) return -1; seedGiven = true; }
  else if (!a.compare(0, 10, "--samples=")) { if (!lf::samplesFlag(a.c_str() + 10, o.samples)) return -1; o.samplesGiven = true; }
  else if (!a.compare(0, 8, "--steps=")) { if (!lf::intFlag("--steps", a.c_str() + 8, o.steps)) return -1; o.stepsGiven = true; }
  else if (!a.compare(0, 11, "--recycles=")) { if (!lf::intFlag("--recycles", a.c_str() + 11, o.recycles)) return -1; o.recyclesGiven = true; }
  else if (!a.compare(0, 13, "--oracle-bar=")) { if (!lf::numberFlag("--oracle-bar", a.c_str() + 13, ORACLE_BAR)) return -1; }
  else if (a == "--defaults") defaults = true;
  else if (a == "--af3-defaults") af3Defaults = true;
  else if (a == "--fold") {}
  else if (int r = diffusionFlag(a.c_str(), o.diff)) { if (r < 0) return -1; }
  else return 0;
  return 1;
}
// the run settings once the flags are read: --defaults OFold's own package's (cpp/featurise/run_defaults.h), --af3-defaults
// AlphaFold 3's, else the page's (3 recycles, 1 sample, 200 steps) - as every family of this port
inline bool settle(Opts& o, bool defaults, bool af3Defaults) {
  if (defaults && af3Defaults) { fprintf(stderr, "--af3-defaults and --defaults are two settings: give one\n"); return false; }
  if (defaults) {
    lf::RunDefaults d;
    if (!lf::nativeRunSettings("ofold", d)) { fprintf(stderr, "--defaults: no row for ofold\n"); return false; }
    if (!o.recyclesGiven) o.recycles = d.recycles;
    if (!o.samplesGiven) o.samples = d.samples;
    if (!o.stepsGiven) o.steps = d.steps;
  }
  if (af3Defaults) { if (!o.recyclesGiven) o.recycles = 10; if (!o.samplesGiven) o.samples = 5; }
  if (o.samples < 1 || o.steps < 1 || o.recycles < 0) { fprintf(stderr, "--samples, --steps >= 1 and --recycles >= 0\n"); return false; }
  return true;
}

// cf-af3 <input dir> --family=ofold --weights=<dir> ..., `cf-af3 --job=... --model=ofold` (the standalone path hands
// its featurised directory here with --wait-input=0), and `cf-af3 - --family=ofold --serve=<dir>` (resident)
// the default path's weights: every float tensor's f16 mirror (what the GEMMs and the experts read), and the float32
// copy dropped wherever a GEMM is its only reader - the experts, the larger projections (not the router: its logits
// stay float32). 9.2 GB of float32 on the card becomes ~4.9 GB of f16
// and ~0.1 GB of float32; --f32 keeps the float32 copy alone
inline bool dropF32(const std::string& k) {
  auto ends = [&](const char* s) { size_t n = strlen(s); return k.size() >= n && !k.compare(k.size() - n, n, s); };
  auto dir = k.substr(0, k.rfind('/') + 1);
  if (ends("/router/weight")) return false;
  if (ends("/gate_weight") || ends("/value_weight") || ends("/output_weight")) return M.has(dir + "gate_weight");   // (the SwiGLU experts, not the atom-pair ReLU MoE)
  if (k.find("/shared_expert/") != std::string::npos) {
    std::string ff = k.substr(0, k.find("/shared_expert/") + 1);
    if (!M.has(ff + "gate_weight")) return false;
  }
  // (a projection a kernel reads as a table - the relative-position and bond columns, the noise and distance embeddings,
  // the reference-feature projections - is small: below 2^17 floats every one keeps its float32 copy)
  return (ends("projection/weight") || ends("projections/weight")) && M.len(k) >= ((size_t)1 << 17);
}
inline void weightsF16() {
  const std::string pre = "w/";
  int seg = -1;
  for (auto& [name, e] : M.index) {
    if (e.kind != 't' || name.compare(0, pre.size(), pre)) continue;
    HALF[name] = segmentHalf(name);
    seg = e.seg;
  }
  if (seg < 0) return;
  for (auto& [name, h] : HALF) if (dropF32(name)) F32_DROPPED.insert(name);
  const size_t freed = compactWeights(seg, [](const std::string& k) { return F32_DROPPED.count(k) > 0; });
  size_t halves = 0;
  for (auto& [name, h] : HALF) halves += (M.len(name) + 7) / 8 * 8;
  printf("weights in f16: %.2f GB (and %.2f GB of float32 kept, %.2f GB dropped)\n", halves * 2 / 1e9,
         M.segs[seg].deviceBytes / 1e9, freed / 1e9);
}
inline int ofoldMain(int argc, char** argv) {
  Opts o; std::string weights, serveDir;
  bool f32 = false, seedGiven = false, defaults = false, af3Defaults = false, waitInput = false, waitForever = false, detach = false;
  if (argc < 2 || (!strncmp(argv[1], "--", 2))) {
    fprintf(stderr, "usage: cf-af3 <input dir> --family=ofold --weights=<dir> [--out=fold.pdb] [--seed=N] [--samples=N] "
                    "[--steps=N] [--recycles=N] [--defaults] [--f32] [--serve=<dir>]\n");
    return 1;
  }
  o.dir = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (!a.compare(0, 10, "--weights=")) weights = a.substr(10);
    else if (a == "--family=ofold") {}
    else if (a == "--f32") f32 = true;
    else if (!a.compare(0, 8, "--serve=")) serveDir = a.substr(8);
    else if (a == "--wait-input") waitInput = true;
    else if (a == "--wait-input=0") waitInput = waitForever = true;
    else if (a == "--detach-output") detach = true;
    else if (int r = foldFlag(a, o, seedGiven, defaults, af3Defaults)) { if (r < 0) return 1; }
    else { fprintf(stderr, "Error: %s is not a flag OFold takes\n", argv[i]); return 1; }
  }
  if (weights.empty()) { fprintf(stderr, "--weights=<dir holding ofold*.bin.zst>\n"); return 1; }
  if (!settle(o, defaults, af3Defaults)) return 1;
  EXACT = f32;
  auto ts = std::chrono::steady_clock::now();
  M.loadBundle(weights, "w");
  for (int s = 0; s < (int)M.segs.size(); ++s) M.upload(s);
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  CB(cublasSetMathMode(H, f32 ? CUBLAS_PEDANTIC_MATH : CUBLAS_TF32_TENSOR_OP_MATH));
  if (!hasP("pairformer_stack/blocks/pair_attention/hidden_norm/weight")) {
    fprintf(stderr, "%s is not OFold's blob (no diffuser/~/ofold/pairformer_stack)\n", weights.c_str()); return 1;
  }
  if (!f32) weightsF16();
  printf("weights up in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
  // one input: read (once its featuriser has written it, with --wait-input), folded, and forgotten
  auto run = [&](Opts& job, bool jobSeed, bool wait, bool forever) -> int {
    if (wait) {
      const std::string idx = job.dir + "/model.idx", failed = job.dir + "/model.failed";
      for (int k = 0;; ++k) {
        const bool ended = forever && lf::standalone::inputMade();
        if (access(idx.c_str(), R_OK) == 0) break;
        if (access(failed.c_str(), F_OK) == 0) { fprintf(stderr, "af3: the input's export failed\n"); return 1; }
        if (ended) { fprintf(stderr, "af3: the input %s was removed before it was read\n", idx.c_str()); return 1; }
        if (k > 600000 && !forever) { fprintf(stderr, "no %s after ten minutes\n", idx.c_str()); return 1; }
        usleep(1000);
      }
    }
    const int seg = (int)M.segs.size();
    struct JobInputs {
      int first;
      ~JobInputs() {
        CK(cudaDeviceSynchronize());
        // Drop the optional oracle as well, including on single-segment loaders.
        for (int s = (int)M.segs.size() - 1; s >= first; --s)
          forgetEntries(M.unload(s));
      }
    } inputs{seg};
    std::string err;
    if (!M.tryLoad(job.dir, err)) lfFailJob(err);
    if (!job.oracle.empty() && !M.tryLoad(job.oracle, err)) lfFailJob(err);
    for (int s = seg; s < (int)M.segs.size(); ++s) M.upload(s);
    int code;
    if (!M.flag("ofold")) { fprintf(stderr, "%s is not an OFold input (featurise it with --model=ofold)\n", job.dir.c_str()); code = 1; }
    else {
      // an explicit --seed wins over the job's modelSeeds (the featuriser's ofold.seed), as every family's
      if (!jobSeed && M.has("ofold.seed")) job.seed = (uint64_t)M.meta("ofold.seed");
      code = foldOne(job);
    }
    return code;
  };
  if (!serveDir.empty()) {
    const Opts server = o; const bool seed0 = seedGiven;
    serveJobs(serveDir, "af3", [&](const std::string& input, const std::vector<std::string>& flags) {
      Opts job = server; job.dir = input; job.out = "fold.pdb";
      // Keep explicit server counts. Job flags override them and presets fill only unset fields.
      bool jobSeed = false, jd = false, ja = false;
      for (auto& f : flags) {
        if (int r = foldFlag(f, job, jobSeed, jd, ja)) { if (r < 0) return 1; }
        else if (int p = jobPrecisionFlag(f, f32)) { if (p < 0) return 1; }
        else { fprintf(stderr, "%s: not a flag a served OFold fold takes (--out, --samples, --steps, --recycles, --seed, "
                               "the sampler's, --defaults, --af3-defaults); the rest are the server's\n", f.c_str()); return 1; }
      }
      if (!settle(job, jd, ja)) return 1;
      return run(job, jobSeed || seed0, false, false);
    }, lf::standalone::OWN_QUEUE == serveDir);
    return 0;
  }
  const int code = run(o, seedGiven, waitInput, waitForever);
  if (detach && !code) { printf("af3: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  return code;
}

}  // namespace ofo
