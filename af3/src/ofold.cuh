// OFold (OTeam-AI4S/OFold, checkpoint ofold-high) in CUDA: cf-af3 --family=ofold. Its own network (ofold_net*.cuh),
// not a branch of the AF3 trunk, read from af3-any-model's ofold blob as published; its input is cpp/featurise's
// OFold feature dict (ofold.* in model.idx). Held to colabfold-jax's network/ofold.py and genuine OFold: an input with
// an oracle (--oracle=<dir>, dev/tools/af3/ofold_oracle/) is checked seam by seam.
#pragma once
#include "sample_batches.h"
#include "pdb_template_index.h"
#include "ofold_net3.cuh"
#include "../../cpp/featurise/json.h"      // (lf::parseJson: the confidence template's check, below and in ofold_graph80.cuh)
#include "../../cpp/featurise/ptm.h"
#include "../../cpp/featurise/run_defaults.h"
#include "../../cpp/featurise/run_flags.h"
#include "../../cpp/featurise/standalone_api.h"
#include "sampler_pdb.cuh"
#include "../../cpp/af3/src/scores.cuh"
#include "ofold_host.cuh"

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
#if LF_OFOLD_GRAPH
  T* d = directAlloc<T>(h.size(), true);
#else
  T* d = nullptr; CK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)));
#endif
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
#if LF_OFOLD_FAST_HOST
  std::vector<float> tokMask(T), tokFeat((size_t)T * h.FT, 0);
  std::vector<int> modSafe(T);
#else
  std::vector<float> tokMask(T), tokFeat((size_t)T * h.FT, 0), pairMask((size_t)T * T), sameChain((size_t)T * T);
  std::vector<int> pairGroup((size_t)T * T), modSafe(T);
#endif
  for (int t = 0; t < T; ++t) {
    tokMask[t] = h.tokMask[t] ? 1.f : 0.f; modSafe[t] = h.tokMask[t] ? mod[t] : 0;
    if (h.tokMask[t]) std::copy(h.tokFeat.begin() + (size_t)t * h.FT, h.tokFeat.begin() + (size_t)(t + 1) * h.FT, tokFeat.begin() + (size_t)t * h.FT);
  }
#if defined(LF_OFOLD_SPATT) && (LF_OFOLD_SPATT < 0 || LF_OFOLD_SPATT > 1)
#error "LF_OFOLD_SPATT must be 0 or 1"
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
#if !LF_OFOLD_FLASH90
  bool allLive = (T > 0);
  for (int t = 0; t < T; ++t) {
    if (!h.tokMask[t]) { allLive = false; break; }
  }
  c.allTokLive = allLive;
#endif
  c.chainFloorMask = spatt::computeChainFloorMask(h.chain.data(), T);
#endif
#if LF_OFOLD_FAST_HOST
  const size_t P = (size_t)T * (size_t)T;
  c.tokMask = keep(put(tokMask)); c.tokFeat = keep(put(tokFeat));
  {
    host::PodBuf<float> fplane(P);
    host::fillPairMask(tokMask.data(), T, fplane.data());
    c.pairMask = keep(put(fplane));
#if LF_OFOLD_FLASH90
    c.allTokLive = ofo::flash90_policy::computeAllTokLive(h.tokMask.data(), T);
#endif
    host::fillSameChainMask(tokMask.data(), h.chain.data(), T, fplane.data());
    c.sameChainMask = keep(put(fplane));
  }
  host::PodBuf<int> bk((size_t)4 * P);
  host::fillPairGroup(modSafe.data(), h.chain.data(), T, bk.data());
  c.pairGroup = keep(put(bk.prefix(P)));
  c.tokGroup = keep(put(mod));
#else
  for (int i = 0; i < T; ++i) for (int j = 0; j < T; ++j) {
    const size_t q = (size_t)i * T + j;
    pairMask[q] = tokMask[i] * tokMask[j];
    const bool same = h.chain[i] == h.chain[j];
    sameChain[q] = same ? pairMask[q] : 0.f;
    pairGroup[q] = same ? modSafe[i] : INTER_PAIR[modSafe[i]][modSafe[j]];
  }
  c.tokMask = keep(put(tokMask)); c.tokFeat = keep(put(tokFeat)); c.pairMask = keep(put(pairMask));
#if LF_OFOLD_FLASH90
  c.allTokLive = ofo::flash90_policy::computeAllTokLive(h.tokMask.data(), T);
#endif
  c.sameChainMask = keep(put(sameChain)); c.pairGroup = keep(put(pairGroup)); c.tokGroup = keep(put(mod));
#endif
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
#if LF_OFOLD_FAST_HOST
  host::fillRelativeBuckets(h.chain.data(), h.resIdx.data(), h.entity.data(), h.tokIdx.data(), h.sym.data(),
                            h.cyc.empty() ? nullptr : h.cyc.data(), h.cyc.size(), T, bk.data());
  c.buckets = keep(put(bk));
  bk.reset();
#else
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
#endif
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
  // A later upload can fail while the earlier ones still need releasing.
  owned.reserve(owned.size() + 4);
  mp.tok = put(tok); owned.push_back(mp.tok);
  mp.del = put(del); owned.push_back(mp.del);
  mp.groups = put(g); owned.push_back(mp.groups);
  mp.valid = put(v); owned.push_back(mp.valid);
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
struct OfoldPdbTemplate {
  struct Slot { size_t offset; int atom; };
  std::string text;
  std::vector<Slot> slots;
  bool loaded = false;
};
// A record's atom index is read here (a number, and one an int holds) and bounded in writeOfoldPdb, against the pLDDT
// it indexes. One outside the fold - a template copied from another input, a corrupt one - fails the job by name, where
// writeOfoldPdb read past the sample and the pLDDT (a far index ended a --serve process; a near one wrote whatever
// lay there as coordinates and reported success)
inline OfoldPdbTemplate loadOfoldPdbTemplate(const std::string& tmpl) {
  std::ifstream in(tmpl);
  if (!in) lfFailJob("no " + tmpl + " (cpp/featurise writes it with the OFold input)");
  OfoldPdbTemplate t;
  std::string line;
  while (std::getline(in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      int64_t atom;
      if (!lfpdb::templateAtomIndex(line, atom))
        lfFailJob("ofold: bad atom index in pdb.template");
      if (atom < 0 || atom != (int64_t)(int)atom) lfFailJob("ofold: bad atom index " + std::to_string(atom) + " in pdb.template");
      t.slots.push_back({t.text.size() + 30, (int)atom});
    }
    t.text.append(line);
    t.text.push_back('\n');
  }
  t.loaded = true;
  return t;
}
// Fast printf-exact fixed-width formatter (%8.3f or %6.2f): falls back to snprintf near half-way ties,
// for non-finite values, or when the formatted width exceeds `width`.
inline bool formatOfoldFixedInPlace(char* dst, double v, int width, int digits, double scale, double maxAbs) noexcept {
  if (!std::isfinite(v)) return false;
  const bool neg = std::signbit(v);
  const double a = std::fabs(v);
  if (a >= maxAbs) return false;
  const double scaled = a * scale;
  const double fl = std::floor(scaled);
  const double rem = scaled - fl;
  if (std::fabs(rem - 0.5) <= 1e-5) return false;
  int64_t val = (int64_t)fl + (rem >= 0.5 ? 1 : 0);
  char tmp[16];
  int n = 0;
  for (int d = 0; d < digits; ++d) {
    tmp[n++] = (char)('0' + (val % 10));
    val /= 10;
  }
  tmp[n++] = '.';
  do {
    tmp[n++] = (char)('0' + (val % 10));
    val /= 10;
  } while (val > 0);
  if (neg) tmp[n++] = '-';
  if (n > width) return false;
  const int pad = width - n;
  for (int i = 0; i < pad; ++i) dst[i] = ' ';
  for (int i = 0; i < n; ++i) dst[pad + i] = tmp[n - 1 - i];
  return true;
}
inline void writeOfoldPdb(const std::string& tmpl, const std::string& out, const float* x, const std::vector<float>& plddt,
                          const OfoldPdbTemplate* cached = nullptr) {
  OfoldPdbTemplate owned;
  const OfoldPdbTemplate& tpl = cached ? *cached : (owned = loadOfoldPdbTemplate(tmpl));
  std::string body = tpl.text;
  char* base = body.data();
  bool needWide = false;
  for (const auto& s : tpl.slots) {
    char* p = base + s.offset;
    const int atom = s.atom;
    if ((size_t)atom >= plddt.size())   // (never negative: loadOfoldPdbTemplate)
      lfFailJob("ofold: bad atom index " + std::to_string(atom) + " in pdb.template (the fold has " + std::to_string(plddt.size()) + " atoms)");
    const double x0 = x[atom * 3], x1 = x[atom * 3 + 1], x2 = x[atom * 3 + 2], pl = plddt[atom];
    if (formatOfoldFixedInPlace(p,      x0, 8, 3, 1000.0, 9999.0) &&
        formatOfoldFixedInPlace(p + 8,  x1, 8, 3, 1000.0, 9999.0) &&
        formatOfoldFixedInPlace(p + 16, x2, 8, 3, 1000.0, 9999.0) &&
        formatOfoldFixedInPlace(p + 30, pl, 6, 2,  100.0,  999.0)) {
      std::memcpy(p + 24, "  1.00", 6);
    } else {
      char buf[256];
      const int n = snprintf(buf, sizeof buf, "%8.3f%8.3f%8.3f%6.2f%6.2f", x0, x1, x2, 1.0, pl);
      if (n < 0 || static_cast<size_t>(n) >= sizeof buf)
        lfFailJob("ofold: PDB coordinate formatting failed");
      if (n == 36) {
        std::memcpy(p, buf, 36);
      } else {
        needWide = true;
        break;
      }
    }
  }
  if (needWide) {
    body.clear();
    body.reserve(tpl.text.size() + 256);
    size_t pos = 0;
    for (const auto& s : tpl.slots) {
      body.append(tpl.text, pos, s.offset - pos);
      const int atom = s.atom;
      char buf[256];
      const int n = snprintf(buf, sizeof buf, "%8.3f%8.3f%8.3f%6.2f%6.2f",
                             x[atom * 3], x[atom * 3 + 1], x[atom * 3 + 2], 1.0, plddt[atom]);
      if (n < 0 || static_cast<size_t>(n) >= sizeof buf)
        lfFailJob("ofold: PDB coordinate formatting failed");
      body.append(buf, static_cast<size_t>(n));
      pos = s.offset + 36;
    }
    body.append(tpl.text, pos, tpl.text.size() - pos);
  }
  FILE* f = openOut(out, "w");
  if (!body.empty()) fwrite(body.data(), 1, body.size(), f);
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
  OfoldPdbTemplate pdbCache;
  const std::vector<ScoreAtom>& atoms;
  std::vector<std::pair<size_t, size_t>> links;

  OfoldWriter(const Opts& o, OfoldOut& oo)
      : stem(stemOf(o.out)), tmpl(o.dir + "/pdb.template"), cif(cifPath(o.out)), atoms(oo.atoms) {
    if (!cif) {
      if (o.out != "/dev/null") pdbCache = loadOfoldPdbTemplate(tmpl);
      return;
    }
    // The exporter left-pads nucleotide names for PDB. Keep res (used
    // for scoring) intact. Only comp goes into the CIF categories.
    // (slots are range-checked against h.A where the rows are read, ofoldOutputs / ofoldOutputsFromContact; this one
    // is `row`'s own bound, below: the same number only while both readers hold atoms.size() == h.A)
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
  // Both confidence files are independent of their name. Reuse a completed
  // sample only after its writer has joined. A CIF embeds its own output name.
  bool copyBestConfidences(int best) const {
    const std::string src = stemOf(samplePath(best));
    return copyWhole(src + "_summary_confidences.json", stem + "_summary_confidences.json") &&
           copyWhole(src + "_confidences.json", stem + "_confidences.json");
  }

  void write(const std::string& path, const float* xs, const std::vector<float>& plddt) const {
    if (!cif) return writeOfoldPdb(tmpl, path, xs, plddt, pdbCache.loaded ? &pdbCache : nullptr);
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
  // Json::parse ends the PROCESS on a short file (Json::value: lfExit), after the fold is paid for and with a server's
  // other jobs waiting. The featuriser's reader throws instead, so it goes first and a bad template fails this job alone.
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  try { (void)lf::parseJson(text); }
  catch (const std::runtime_error& e) { lfFailJob("ofold: bad JSON in confidence.template.json (" + std::string(e.what()) + ")"); }
  o.ref = Json::parse(text);
  for (const char* name : {"tokens", "token_chain_ids", "token_res_ids"}) {
    const Json* col = o.ref.get(name);
    if (!col || (int)col->arr.size() != T)
      lfFailJob("confidence.template.json needs " + std::to_string(T) + " entries for " + name);
  }
  const Json* atoms = o.ref.get("atoms");
  if (!atoms || (int)atoms->arr.size() != h.A)
    lfFailJob("confidence.template.json needs " + std::to_string(h.A) + " atom rows");
  for (auto& row : atoms->arr) {
    // [slot, chain, residue, component, atom, element, molecule, hetero] (cpp/featurise/ofold_features.h); a row of
    // another shape was read past its end, and a number no int holds is undefined when it is cast to one
    const auto& v = row.arr;
    const auto isInt = [](const Json& j) { return j.t == Json::NUM && std::fabs(j.num) <= 2e9; };
    if (row.t != Json::ARR || v.size() < 8 || v[0].t != Json::NUM || v[1].t != Json::STR || !isInt(v[2]) || v[3].t != Json::STR ||
        v[4].t != Json::STR || v[5].t != Json::STR || !isInt(v[6]) || (v[7].t != Json::NUM && v[7].t != Json::BOOL))
      lfFailJob("ofold: bad atom row in confidence.template.json");
    // Every output path indexes plddt and atomTok by slot (not only the CIF writer). The test is on the
    // double, so NaN, negatives and fractions fail it too.
    if (!(v[0].num >= 0 && v[0].num < (double)h.A) || v[0].num != std::floor(v[0].num))
      lfFailJob("ofold: bad atom slot in confidence.template.json");
    ScoreAtom a;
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
// The OFold exporter writes tokens in order. Avoid an entire T x T copy
// before formatting each contact or PAE matrix. Older bundles may permute
// both axes, in which case each worker gathers one row at a time.
inline std::vector<std::string> ofoldMatrixText(const std::vector<float>& m, const std::vector<int>& order) {
  const int n = (int)order.size();
  int i = 0;
  while (i < n && order[i] == i) ++i;
  if (i == n) return matrixText2(m.data(), n);
  const int parts = n >= 128 ? (int)std::min<unsigned>(8, std::max<unsigned>(1, std::thread::hardware_concurrency())) : 1;
  std::vector<std::string> pieces(parts);
  matrixjson::forRanges(n, parts, [&](int k, int first, int end) {
    auto& text = pieces[k];
    text.reserve((size_t)(end - first) * n * 7 + 16);
    std::vector<float> row(n);
    if (first == 0) text += '[';
    for (int r = first; r < end; ++r) {
      const float* src = m.data() + (size_t)order[r] * n;
      for (int c = 0; c < n; ++c) row[c] = src[order[c]];
      text += r ? ",\n  [" : "[";
      matrixjson::appendRow(text, row.data(), n);
      text += ']';
    }
    if (end == n) text += ']';
  });
  return pieces;
}

// <stem>_confidences.json and <stem>_summary_confidences.json, the layout the af3 port writes (sampler.cuh writeConfidences)
inline void writeOfoldConfidences(const std::string& pdbPath, const Host& h, const OfoldOut& o, const OfoldScores& r) {
  const std::string stem = stemOf(pdbPath);
#if LF_OFOLD_FAST_HOST
  host::writeOfoldConfidencesFast(
      stem, h, o, r,
      [](const std::vector<float>& m, const std::vector<int>& ord) { return ofoldMatrixText(m, ord); },
      [](const std::string& p) { return openOut(p, "w"); },
      [](FILE* f, const std::string& p) { closeOut(f, p); });
#else
  const int T = h.T;
  std::vector<int> order; for (auto& v : o.ref.get("tokens")->arr) order.push_back((int)v.num);
  auto& ids = o.ref.get("token_chain_ids")->arr; auto& res = o.ref.get("token_res_ids")->arr;

  std::string j = "{\"atom_chain_ids\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) { if (k) j += ", "; j += "\"" + o.atoms[k].chain + "\""; }
  j += "],\n \"atom_plddts\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) {
    if (k) j += ", ";
    char b[64]; auto e = std::to_chars(b, b + sizeof b, r.plddt[o.atoms[k].slot], std::chars_format::fixed, 2); j.append(b, e.ptr);
  }
  j += "],\n \"contact_probs\": "; for (const auto& piece : ofoldMatrixText(o.contact, order)) j += piece;
  j += ",\n \"pae\": "; for (const auto& piece : ofoldMatrixText(r.pae, order)) j += piece;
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
#endif
}

}  // namespace ofo
#include "ofold_graph80.cuh"
namespace ofo {

inline int foldOne(const Opts& o) {
#if LF_OFOLD_FLASH90
  ofo::flash90::TraceScope flash90Trace;
#endif
#if LF_OFOLD_GRAPH_V2
  graph80::FoldGuardV2 graphGuardV2;
  const bool allowGraphV2 = graphsEnabled() && !STAGES && !::prof::on;
#endif
#if LF_OFOLD_GRAPH
  struct OfoldGraphGuard {
    ~OfoldGraphGuard() { resetGraphAndArena(); }
  } graphGuard;
#endif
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
#if LF_OFOLD_FLASH90
  flash90Trace.arm(c.T, c.allTokLive);
#endif
  printf("OFold: %d tokens, %d atoms, %d MSA rows, %d template slots%s\n", c.T, c.A, c.S, c.NT, oracle ? " (oracle)" : "");
  auto t0 = std::chrono::steady_clock::now();
  if (oracle) {
    moeSeam("ie_atom_pair", L{"input_embeddings/atom_pair_encoder/feed_forward/feed_forward/"});
    moeSeam("pf0_pair", L{"pairformer_stack/blocks/pair_update/transition/feed_forward/", 0});
    moeSeam("pf0_single", L{"pairformer_stack/blocks/single_transition/feed_forward/", 0});
  }
#if LF_OFOLD_LIN80 || LF_OFOLD_LIN80_I8 || LF_OFOLD_LIN80_I8_V2 || LF_OFOLD_LIN80_I8_V3 || LF_OFOLD_TRIMULT80_I8 || LF_OFOLD_RUNTIME_FP8
  lin80::ready80();
  lin80::state().ensureLt();
#endif
#if LF_OFOLD_PAIRFUSE80 && LF_OFOLD_PAIRFUSE80_V3
  pairfuse80::ready80();
#if LF_OFOLD_MOE_LP
  if (OFOLD_CARVEOUT) pairfuse80::applyCarveout89();
#endif
#endif
#if LF_OFOLD_GRAPH_V2
  graph80::primeAllReady();
#endif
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
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  spatt::FoldGuard spattGuard;
  if (!oracle) spatt::beginFold(c.T, c.allTokLive, c.chainFloorMask, EXACT, (int)rows.size());
#endif
#if LF_OFOLD_GRAPH_V2
  if (!oracle) {
    graph80::MsaStagingV2 msaStage;
    msaStage.init(c, h, rows);
    graph80::MsaWorkV2 msaWork;
    const int msaCm = dimP("msa_trunk/msa_projection/weight", 0);
    msaWork.init(c.T, msaStage.maxS, msaCm);
    for (size_t p = 0; p < rows.size(); ++p) {
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
      spatt::setPass((int)p, (int)rows.size());
#endif
      MsaPass mp = msaStage.preparePass(p, h, rows[p]);
      graph80::trunkPassV2(c, t, mp, c.pairMask, msaWork, allowGraphV2, nullptr, (int)p, p + 1 < rows.size());
      msaStage.markPassQueued(p);
    }
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
    if (spatt::state().jobActive) {
      CK(cudaStreamSynchronize(STREAM));
      if (spatt::checkAndConsumeOverflow()) {
        graph80::state().destroyTrunkGraphs();
        const size_t pb = t.z16 ? 2u : 4u;
        zero(t.s, (size_t)c.T * (size_t)t.Cs * sizeof(float));
        zero(t.z, (size_t)c.T * (size_t)c.T * (size_t)t.Cz * pb);
        for (size_t p = 0; p < rows.size(); ++p) {
          spatt::setPass((int)p, (int)rows.size());
          MsaPass mp = msaStage.preparePass(p, h, rows[p]);
          graph80::trunkPassV2(c, t, mp, c.pairMask, msaWork, allowGraphV2, nullptr, (int)p, p + 1 < rows.size());
          msaStage.markPassQueued(p);
        }
      }
    }
#endif
    msaStage.release();
    msaWork.release();
  } else
#endif
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  {
    auto runLegacyTrunk = [&] {
      for (size_t p = 0; p < rows.size(); ++p) {
        if (!oracle) spatt::setPass((int)p, (int)rows.size());
        auto& passOwned = storage.pass;
        MsaPass mp = msaPass(c, h, rows[p], passOwned);
        trunkPass(c, t, mp, c.pairMask, oracle ? &taps : nullptr, (int)p, p + 1 < rows.size());
        CK(cudaStreamSynchronize(STREAM));
        for (void* q : passOwned) CK(cudaFree(q));
        passOwned.clear();
        if (oracle)
          for (const char* k : {"msa_pair_", "single_", "pair_"}) {
            const std::string n = k + std::to_string(p);
            seam("pass " + std::to_string(p) + " " + k, taps[n], "tap/" + n);
          }
        if (oracle) {
          const std::string sk = "oracle/tap/single_" + std::to_string(p), zk = "oracle/tap/pair_" + std::to_string(p);
          if (M.has(sk) && M.has(zk)) {
            CK(cudaMemcpy(t.s, M.f(sk), M.len(sk) * 4, cudaMemcpyHostToDevice));
            upPair(t.z, t.z16, M.f(zk), M.len(zk));
          }
        }
        taps.clear();
      }
    };
    runLegacyTrunk();
    if (!oracle && spatt::state().jobActive && spatt::checkAndConsumeOverflow()) {
#if LF_OFOLD_GRAPH
      destroyTrunkGraph();
#endif
      const size_t pb = t.z16 ? 2u : 4u;
      zero(t.s, (size_t)c.T * (size_t)t.Cs * sizeof(float));
      zero(t.z, (size_t)c.T * (size_t)c.T * (size_t)t.Cz * pb);
      runLegacyTrunk();
    }
  }
#else
  for (size_t p = 0; p < rows.size(); ++p) {
    auto& passOwned = storage.pass;
    MsaPass mp = msaPass(c, h, rows[p], passOwned);
    trunkPass(c, t, mp, c.pairMask, oracle ? &taps : nullptr, (int)p, p + 1 < rows.size());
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
#endif
  CK(cudaStreamSynchronize(STREAM));
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
  if (!oracle) spatt::logTraceIfEnabled();
#endif
#if LF_OFOLD_GRAPH_V2
  graph80::state().destroyTrunkGraphs();
#endif
#if LF_OFOLD_GRAPH
  destroyTrunkGraph();
  tempArena().releaseIdle();
#endif
  // The stream has drained and both trunk graph caches have been destroyed.
  // No later stage reads the template inputs. Keep their owner until this point
  // so an earlier failed fold still cleans up the uploads.
  auto dropTemplate = [&](auto*& p) {
    if (!p) return;
    auto it = std::find(storage.owned.begin(), storage.owned.end(), (void*)p);
    if (it == storage.owned.end()) lfFailJob("ofold: missing template allocation");
    storage.owned.erase(it);
    CK(lfFree(p));
    p = nullptr;
  };
  dropTemplate(c.tDist); dropTemplate(c.tPb); dropTemplate(c.tUv);
  dropTemplate(c.tFr); dropTemplate(c.tRt); dropTemplate(c.sameChainMask);
  const double trunkS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("trunk: %zu passes in %.2f s\n", rows.size(), trunkS);
  if (oracle) {
    seam("final single", down(t.s, (size_t)c.T * t.Cs), "tap/final_single");
    seam("final pair", downPair(t.z, t.z16, (size_t)c.T * c.T * t.Cz), "tap/final_pair");
  }
  // The last recycle has read both initial states. Later stages read t.s and t.z.
#if LF_OFOLD_GRAPH_V2
  graph80::freeOwnedBatch({t.sInit, t.zInit});
  t.sInit = nullptr; t.zInit = nullptr;
#else
  freeOwned(t.zInit); t.zInit = nullptr;
#endif
#if LF_OFOLD_GRAPH_V2
  std::vector<float> dist;
  std::vector<float> gpuContact;
  if (oracle) dist = distogram(c, t);
  else gpuContact = graph80::distogramContactV2(c, t);
#else
  std::vector<float> dist = distogram(c, t);
#endif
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
  // The pair projections have produced all token and atom biases. Only
  // the oracle path above reads d.pair again.
  freeOwned(d.pair); d.pair = nullptr;
  // the samples
  std::vector<float> mask(c.AP, 0.f);
  for (int a = 0; a < c.A; ++a) mask[a] = h.atomMask[a] ? 1.f : 0.f;
  std::vector<uint64_t> seeds;
  for (int k = 0; k < o.samples; ++k) seeds.push_back(sampleSeed(o.seed, k));
  const size_t width = o.diff.maxParallelSamples > 0 ?
      std::min(seeds.size(), (size_t)o.diff.maxParallelSamples) : seeds.size();
  float* den = odalloc(width * c.AP * 3);
  std::vector<float> x = sampleBatches(seeds, o.diff.maxParallelSamples, (size_t)c.AP * 3,
      [&](const std::vector<uint64_t>& batchSeeds, size_t) {
#if LF_OFOLD_GRAPH_V2
    return graph80::sampleOfoldV2(c, d, den, o.steps, batchSeeds, mask, o.diff, allowGraphV2);
#else
    return runSampler(o.steps, batchSeeds, mask, [&](const float* noisy, float tHat, const float*) -> const float* {
      denoise(c, d, noisy, tHat, den, (int)batchSeeds.size());
      return den;
    }, 0.8, 1.0, 1.003, 1.5, {}, o.diff);
#endif
  });
  if (x.empty()) return 1;
  CK(cudaStreamSynchronize(STREAM));
#if LF_OFOLD_GRAPH_V2
  graph80::state().destroyDiffGraphs();
#endif
#if LF_OFOLD_GRAPH
  destroyDenoiseGraphs();
#endif
#if LF_OFOLD_GRAPH_V2
  fr(d.atomCond);  // remove its live range before the arena releases idle slabs
#endif
#if LF_OFOLD_GRAPH
  tempArena().releaseIdle();
#endif
  const double sampleS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  printf("diffusion: %d samples x %d steps in %.2f s\n", o.samples, o.steps, sampleS);
  // Release the denoiser's buffers before the confidence head.
#if LF_OFOLD_GRAPH_V2
  graph80::freeOwnedBatch({den, d.single, d.groupsNS, d.validNS, d.tokGroupsNS, d.tokValidNS, d.kGatherNS,
#if defined(LF_OFOLD_FLASH80_V2) && LF_OFOLD_FLASH80_V2
                           d.encBiasH, d.decBiasH,
#endif
                           d.tokBias, d.tokBiasH, d.encBias, d.decBias});
  d = DenoiseCtx{};
#else
  for (void* q : {(void*)d.tokBias, (void*)d.tokBiasH, (void*)d.encBias, (void*)d.decBias}) freeOwned(q);
  d.tokBias = nullptr; d.tokBiasH = nullptr; d.encBias = d.decBias = nullptr;
#if LF_OFOLD_FLASH80_V2
  for (void* q : {(void*)d.encBiasH, (void*)d.decBiasH}) freeOwned(q);
  d.encBiasH = d.decBiasH = nullptr; d.tokBiasStride = 0;
#endif
#endif
  // confidence, per sample; the best by AF3's ranking score written as the fold, every sample beside it
#if LF_OFOLD_GRAPH_V2
  OfoldOut oo = graph80::ofoldOutputsFromContact(h, o.dir, std::move(gpuContact));
#else
  OfoldOut oo = ofoldOutputs(h, o.dir, dist);
#endif
  const OfoldWriter writer(o, oo);
  std::vector<double> ranking;
  int best = 0; double bestScore = -INFINITY; OfoldScores bestR;
#if LF_OFOLD_GRAPH_V2
  {
    int liveTok = 0;
    for (int ti = 0; ti < h.T; ++ti) liveTok += h.tokMask[ti] != 0;
    graph80::ConfV2Workspace confWs;
    confWs.init(c, oo.L, liveTok);
    graph80::ConfTextCache textCache;
    if (o.out != "/dev/null") textCache.build(h, oo);

    // Transfer the score vectors through the writer instead of duplicating
    // them and keeping a second, formatted PAE matrix for the best sample.
    matrixjson::Task<OfoldScores> bgWriter;
    int bgSampleIdx = -1;
    auto drainWriter = [&] {
      if (bgWriter.valid()) {
        auto written = bgWriter.get();
        if (bgSampleIdx == best) bestR = std::move(written);
        bgSampleIdx = -1;
      }
    };

    for (int s = 0; s < o.samples; ++s) {
      const float* xs = x.data() + (size_t)s * c.AP * 3;
      graph80::ConfSampleGpuOut gpuOut = graph80::runConfidenceSampleV2(
          c, t, xs, c.pairMask, confWs, allowGraphV2, s + 1 < o.samples);
      OfoldScores r = graph80::ofoldScoresFromGpu(h, oo, std::move(gpuOut), xs);
      printf("sample %d: pLDDT %.2f pTM %.3f%s ranking %.3f\n", s, r.meanPlddt, r.ptm,
             std::isfinite(r.iptm) ? (" ipTM " + std::to_string(r.iptm).substr(0, 5)).c_str() : "", r.ranking);
      const bool isNewBest = (r.ranking > bestScore);
      const bool writePerSample = (o.samples > 1 && o.out != "/dev/null");
      if (writePerSample) drainWriter();
      if (isNewBest) {
        bestScore = r.ranking;
        best = s;
        bestR = writePerSample ? OfoldScores{} : std::move(r);
      }
      if (writePerSample) {
        ranking.push_back(r.ranking);
        const std::string outPath = writer.samplePath(s);
        bgSampleIdx = s;
        bgWriter = matrixjson::spawn([&, outPath, xs, isNewBest, scores = std::move(r), failThrows = lfdone::failThrows]() mutable {
          struct Set { bool prev; ~Set() { lfdone::failThrows = prev; } } set{lfdone::failThrows};
          lfdone::failThrows = failThrows;
          writer.write(outPath, xs, scores.plddt);
          graph80::writeOfoldConfidencesCached(outPath, h, oo, scores, textCache);
          if (!isNewBest) scores = OfoldScores{};
          return std::move(scores);
        });
      }
    }
    drainWriter();
    confWs.release();
    if (!std::isfinite(bestScore)) lfFailJob("ofold: no sample has a finite ranking score (the fold is not finite)");
    if (o.out != "/dev/null") {
      writer.write(o.out, x.data() + (size_t)best * c.AP * 3, bestR.plddt);
      if (o.samples == 1 || !writer.copyBestConfidences(best))
        graph80::writeOfoldConfidencesCached(o.out, h, oo, bestR, textCache);
    }
  }
#else
  for (int s = 0; s < o.samples; ++s) {
    const float* xs = x.data() + (size_t)s * c.AP * 3;
    float* dx = up(std::vector<float>(xs, xs + (size_t)c.AP * 3));
    Confidence cf = confidence(c, t, dx, c.pairMask);
    fr(dx);
    OfoldScores r = ofoldScores(h, oo, cf, xs);
    printf("sample %d: pLDDT %.2f pTM %.3f%s ranking %.3f\n", s, r.meanPlddt, r.ptm,
           std::isfinite(r.iptm) ? (" ipTM " + std::to_string(r.iptm).substr(0, 5)).c_str() : "", r.ranking);
    if (o.samples > 1 && o.out != "/dev/null") {
      ranking.push_back(r.ranking);
      const std::string outPath = writer.samplePath(s);
      writer.write(outPath, xs, r.plddt);
      writeOfoldConfidences(outPath, h, oo, r);
    }
    if (r.ranking > bestScore) { bestScore = r.ranking; best = s; bestR = std::move(r); }
  }
  if (!std::isfinite(bestScore)) lfFailJob("ofold: no sample has a finite ranking score (the fold is not finite)");
  if (o.out != "/dev/null") {
    writer.write(o.out, x.data() + (size_t)best * c.AP * 3, bestR.plddt);
    if (o.samples == 1 || !writer.copyBestConfidences(best))
      writeOfoldConfidences(o.out, h, oo, bestR);
  }
#endif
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
  if (!a.compare(0, 6, "--out=")) {
    if (a.size() == 6) { fprintf(stderr, "--out requires a path\n"); return -1; }
    o.out = a.substr(6);
  }
  else if (!a.compare(0, 9, "--oracle=")) o.oracle = a.substr(9);
  else if (!a.compare(0, 7, "--seed=")) { if (!lf::seedFlag(a.c_str() + 7, o.seed)) return -1; seedGiven = true; }
  else if (!a.compare(0, 10, "--samples=")) { if (!lf::samplesFlag(a.c_str() + 10, o.samples)) return -1; o.samplesGiven = true; }
  else if (!a.compare(0, 8, "--steps=")) { if (!lf::intFlag("--steps", a.c_str() + 8, o.steps, 1, 100000)) return -1; o.stepsGiven = true; }
  else if (!a.compare(0, 11, "--recycles=")) { if (!lf::intFlag("--recycles", a.c_str() + 11, o.recycles, 0, 1000)) return -1; o.recyclesGiven = true; }
  else if (!a.compare(0, 13, "--oracle-bar=")) { if (!lf::doubleFlag("--oracle-bar", a.c_str() + 13, ORACLE_BAR, 0)) return -1; }
#if LF_OFOLD_MOE_LP
  else if (!a.compare(0, 11, "--ofold-lp=")) {
    int m = -1;
    if (!lf::intFlag("--ofold-lp", a.c_str() + 11, m, 0, 2)) return -1;
    OFOLD_LP_MODE = m;
  }
  else if (a == "--ofold-w6-attn") OFOLD_W6_ATTN = true;
  else if (a == "--ofold-trunk-i8") OFOLD_TRUNK_ONLY_I8 = true;
#endif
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
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
  std::set<std::string> packedKeys;
  if (OFOLD_LP_MODE == 1) moe80::collectAndPackMoeI8FromF32(packedKeys);
  auto skipPacked = [&](const std::string& n) { return OFOLD_COMPACT && packedKeys.count(n) > 0; };
#endif
  for (auto& [name, e] : M.index) {
    if (e.kind != 't' || name.compare(0, pre.size(), pre)) continue;
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
    if (skipPacked(name)) { seg = e.seg; continue; }
    HALF[name] = segmentHalf(name, skipPacked);
#else
    HALF[name] = segmentHalf(name);
#endif
    seg = e.seg;
  }
  if (seg < 0) return;
  for (auto& [name, h] : HALF) if (dropF32(name)) F32_DROPPED.insert(name);
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
  if (OFOLD_COMPACT) {
    for (const auto& name : packedKeys) F32_DROPPED.insert(name);
  }
#endif
  const size_t freed = compactWeights(seg, [](const std::string& k) { return F32_DROPPED.count(k) > 0; });
  size_t halves = 0;
  for (auto& [name, h] : HALF) halves += (M.len(name) + 7) / 8 * 8;
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
  if (OFOLD_COMPACT && !packedKeys.empty()) {
    printf("weights in f16: %.2f GB + packed MoE: %.2f GB (and %.2f GB of float32 kept, %.2f GB dropped)\n",
           halves * 2 / 1e9, moe80::packedMoeRegistry().slabBytes / 1e9,
           M.segs[seg].deviceBytes / 1e9, freed / 1e9);
  } else
#endif
  printf("weights in f16: %.2f GB (and %.2f GB of float32 kept, %.2f GB dropped)\n", halves * 2 / 1e9,
         M.segs[seg].deviceBytes / 1e9, freed / 1e9);
}
#if LF_OFOLD_RUNTIME_FP8
inline bool ofoldRuntimeFp8Supported() {
  const int cc = ofo::currentDeviceCc();
  const bool devOk = (cc == 80 || cc == 86 || cc == 87 || (LF_OFOLD_MOE80_W6 == 1 && cc == 89));
  if (!devOk) return false;
#if !LF_OFOLD_MOE80_ANY || !LF_OFOLD_MOE80_W6 || !LF_OFOLD_FLASH80_V2 || \
    !LF_OFOLD_PAIRFUSE80 || !LF_OFOLD_PAIRFUSE80_V3 || !LF_OFOLD_LIN80
  return false;
#else
  return moe80::ready80() && lin80::ready80() && pairfuse80::ready80() && ofoldFlash80::readyV2();
#endif
}

inline void resolveOfoldRuntimeFp8(bool f32) {
  auto& s = processSettingsHeld();
  const bool requested = s.fp8Asked && !s.noFp8 && !f32 && !s.f32;
  if (!requested) {
    OFOLD_RT_FP8_ACTIVE = false;
    s.fp8Asked = false;
    s.noFp8 = true;
    s.hopper8 = false;
    return;
  }
  if (!ofoldRuntimeFp8Supported()) {
#if defined(LF_OFOLD_MOE120_MX8) && LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (ofo::currentDeviceCc() == 120)
      fprintf(stderr, "OFold sm_120 expert kernels require --fp8 --approx=2 and a supported build. Keeping the standard path\n");
    else
#endif
      fprintf(stderr, "OFold --fp8 requires an Ampere GPU (sm_80/86/87) or Ada (sm_89 with LF_OFOLD_MOE80_W6=1) with sm_80 kernels loaded; keeping the 16-bit path\n");
    OFOLD_RT_FP8_ACTIVE = false;
    s.fp8Asked = false;
    s.noFp8 = true;
    s.hopper8 = false;
    return;
  }
  OFOLD_RT_FP8_ACTIVE = true;
  s.fp8Asked = true;
  s.noFp8 = false;
  s.hopper8 = false;
  printf("OFold: %s --fp8 active (pruned INT8+RHad64)\n", ofo::currentDeviceCc() == 89 ? "Ada" : "Ampere");
}
#endif

inline int ofoldMainImpl(int argc, char** argv) {
  Opts o; std::string weights, serveDir;
  bool f32 = false, seedGiven = false, defaults = false, af3Defaults = false, waitInput = false, waitForever = false, detach = false;
  bool doProfile = false;
  std::string profileTrace;
  if (argc < 2 || (!strncmp(argv[1], "--", 2))) {
    fprintf(stderr, "usage: cf-af3 <input dir> --family=ofold --weights=<dir> [--out=fold.pdb] [--seed=N] [--samples=N] "
                    "[--steps=N] [--recycles=N] [--defaults] [--f32] [--profile] [--profile-trace=<path>] [--serve=<dir>]\n");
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
    else if (a == "--profile") doProfile = true;
    else if (!a.compare(0, 16, "--profile-trace=")) {
      if (a.size() == 16) { fprintf(stderr, "--profile-trace requires a path\n"); return 1; }
      doProfile = true;
      profileTrace = a.substr(16);
    }
#if LF_OFOLD_MOE_LP
    else if (a == "--ofold-compact") OFOLD_COMPACT = true;
    else if (a == "--ofold-carveout") OFOLD_CARVEOUT = true;
#endif
    else if (int r = foldFlag(a, o, seedGiven, defaults, af3Defaults)) { if (r < 0) return 1; }
    else { fprintf(stderr, "Error: %s is not a flag OFold takes\n", argv[i]); return 1; }
  }
  if (weights.empty()) { fprintf(stderr, "--weights=<dir holding ofold*.bin.zst>\n"); return 1; }
  if (!settle(o, defaults, af3Defaults)) return 1;
#if LF_OFOLD_MOE_LP
  if (OFOLD_COMPACT && (f32 || OFOLD_LP_MODE != 1)) {
    fprintf(stderr, "Error: --ofold-compact requires --ofold-lp=1 and cannot be used with --f32\n");
    return 1;
  }
#endif
  if (doProfile) {
    if (!profileTrace.empty()) ::prof::tracePath = profileTrace.c_str();
    ::prof::init();
  }
  EXACT = f32;
  auto ts = std::chrono::steady_clock::now();
  M.loadBundle(weights, "w");
  // On a 12 GB card the f16 mirror fits, but not alongside its full f32 source.
  // Let only that temporary source spill. compactWeights replaces it with a device allocation.
  for (int i = 0; i < (int)M.segs.size(); ++i) {
    auto& s = M.segs[i];
    // (256 MiB more: the FP32 weights that stay are copied while both are live, and the copies are padded)
    size_t extraLp = 0;
#if LF_OFOLD_MOE_LP && LF_OFOLD_MOE80_W6
    if (OFOLD_LP_MODE == 1 && !OFOLD_COMPACT) extraLp = s.deviceBytes / 4 + ((size_t)256 << 20);
#endif
    if (!f32 && pages::cardFree() < s.deviceBytes + s.deviceBytes / 2 + extraLp + ((size_t)256 << 20)) {
      int dev, concurrent;
      CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, dev));
      if (concurrent && !unifiedAvailable()) {
        {
          std::lock_guard<std::recursive_mutex> lock(CAPTURE_MU);
          CK(cudaMallocManaged(&s.device, s.deviceBytes));
        }
        if (!M.copyUp(s)) lfFailJob("ofold: cannot upload the weights");
        continue;
      }
    }
    M.upload(i);
  }
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  CB(cublasSetMathMode(H, f32 ? CUBLAS_PEDANTIC_MATH : CUBLAS_TF32_TENSOR_OP_MATH));
  if (!hasP("pairformer_stack/blocks/pair_attention/hidden_norm/weight")) {
    fprintf(stderr, "%s is not OFold's blob (no diffuser/~/ofold/pairformer_stack)\n", weights.c_str()); return 1;
  }
  if (!f32) weightsF16();
#if LF_OFOLD_MOE_LP && LF_OFOLD_PAIRFUSE80_V3
  if (!f32 && OFOLD_CARVEOUT) pairfuse80::applyCarveout89();
#endif
#if LF_OFOLD_FLASH80
  ofoldFlash80::ready();
#elif LF_OFOLD_FLASH80_V2
  ofoldFlash80::readyV2();
#endif
#if LF_OFOLD_FLASH90
  ofo::flash90::prime();
#endif
#if defined(LF_OFOLD_MOE120_MX8) && LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  // Probe on the selected device, outside capture. Keep the process-wide
  // FP8 and approximation flags at their normal OFold values for other layers.
  const bool moe120Active = !f32 && moe120::enabled() && moe120::st().ready();
  moe120::enabled() = moe120Active;
  if (moe120Active) {
    processSettingsHeld().fp8Asked = false;
    printf("OFold: --fp8 --approx=2 enables experimental sm_120 expert kernels"
#if defined(LF_OFOLD_MOE120_NV4_MODE) && LF_OFOLD_MOE120_NV4_MODE > 0 && LF_OFOLD_MOE120_MX8_USE_MX8
           " (including NVFP4 where supported)"
#endif
           "\n");
  }
#endif
#if LF_OFOLD_RUNTIME_FP8
  resolveOfoldRuntimeFp8(f32);
#endif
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
    // readInput and the oracle read host tensors. buildCtx and MSA staging upload
    // the device inputs they use. A second copy of model.bin can cost several GB.
    int code;
    if (!M.flag("ofold")) { fprintf(stderr, "%s is not an OFold input (featurise it with --model=ofold)\n", job.dir.c_str()); code = 1; }
    else {
      // an explicit --seed wins over the job's modelSeeds (the featuriser's ofold.seed), as every family's
      if (!jobSeed && M.has("ofold.seed")) job.seed = (uint64_t)M.meta("ofold.seed");
      if (doProfile) {
        ::prof::Window trace;
        trace.start();
        code = foldOne(job);
        trace.stop(40);
      } else {
        code = foldOne(job);
      }
    }
    return code;
  };
  if (!serveDir.empty()) {
    const Opts server = o; const bool seed0 = seedGiven;
#if LF_OFOLD_MOE_LP
    const int lp0 = OFOLD_LP_MODE;
    const bool w6Attn0 = OFOLD_W6_ATTN;
    const bool trunkI80 = OFOLD_TRUNK_ONLY_I8;
#endif
    serveJobs(serveDir, "af3", [&](const std::string& input, const std::vector<std::string>& flags) {
      Opts job = server; job.dir = input; job.out = "fold.pdb";
#if LF_OFOLD_MOE_LP
      OFOLD_LP_MODE = lp0;
      OFOLD_W6_ATTN = w6Attn0;
      OFOLD_TRUNK_ONLY_I8 = trunkI80;
#endif
      // Keep explicit server counts. Job flags override them and presets fill only unset fields.
      bool jobSeed = false, jd = false, ja = false;
      for (auto& f : flags) {
#if LF_OFOLD_MX8_LT && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
        if (f == "--no-fp8" && !f32 && !ofo::mx8lt::userNoFp8() && ofo::mx8lt::st().ready()) {
          fprintf(stderr, "--no-fp8: this OFold server runs with MXFP8 enabled (LF_OFOLD_MX8_LT=1) - start one with --no-fp8 for this fold\n");
          return 1;
        }
#endif
#if LF_OFOLD_DENSE_MX8 && defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 120800
        if (f == "--no-fp8" && !f32 && !ofo::dmx8::userNoFp8() && ofo::dmx8::st().ready()) {
          fprintf(stderr, "--no-fp8: this OFold server runs with dense MXFP8 enabled (LF_OFOLD_DENSE_MX8=1) - start one with --no-fp8 for this fold\n");
          return 1;
        }
#endif
#if defined(LF_OFOLD_MOE120_MX8) && LF_OFOLD_MOE120_MX8 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        if (moe120Active) {
          if (f == "--fp8" || f == "--approx=2") continue;
          if (f == "--no-fp8" || isApproxFlag(f.c_str())) {
            fprintf(stderr, "%s: this OFold server uses --fp8 --approx=2 for sm_120 experts. Start a server with the requested precision\n", f.c_str());
            return 1;
          }
        }
#endif
        if (int r = foldFlag(f, job, jobSeed, jd, ja)) { if (r < 0) return 1; }
        else if (int p = jobPrecisionFlag(f, f32)) { if (p < 0) return 1; }
        else { fprintf(stderr, "%s: not a flag a served OFold fold takes (--out, --samples, --steps, --recycles, --seed, "
                               "the sampler's, --defaults, --af3-defaults); the rest are the server's\n", f.c_str()); return 1; }
      }
      if (!settle(job, jd, ja)) return 1;
#if LF_OFOLD_MOE_LP
      if (lp0 != 1 && OFOLD_LP_MODE == 1) {
        fprintf(stderr, "Error: server started with --ofold-lp=%d cannot switch a served job to --ofold-lp=1 (MoE weights were not packed at startup)\n", lp0);
        return 1;
      }
      if (OFOLD_COMPACT && (f32 || OFOLD_LP_MODE != 1)) {
        fprintf(stderr, "Error: --ofold-compact server requires --ofold-lp=1 and cannot switch to --ofold-lp=%d or --f32\n", OFOLD_LP_MODE);
        return 1;
      }
#endif
      int code = 1;
      try {
        code = run(job, jobSeed || seed0, false, false);
      } catch (const JobFailure& e) { fprintf(stderr, "%s\n", e.what()); code = e.code; }
      catch (const std::exception& e) { fprintf(stderr, "Error: %s\n", e.what()); code = 1; }
      CK(cudaStreamSynchronize(STREAM));
#if defined(LF_OFOLD_SPATT) && LF_OFOLD_SPATT
      if (code) {
        releaseScratch();   // (a job that failed: a finished one's buffers are kept warm for the next)
        spatt::releaseResources(true);
      }
#else
      if (code) releaseScratch();   // (a job that failed: a finished one's buffers are kept warm for the next)
#endif
      return code;
    }, lf::standalone::OWN_QUEUE == serveDir);
    return 0;
  }
  const int code = run(o, seedGiven, waitInput, waitForever);
  if (detach && !code) { printf("af3: done\n"); fflush(stdout); fflush(stderr); fclose(stdout); }
  return code;
}

#if !defined(LF_OFOLD_SHARD) || LF_OFOLD_SHARD == 0
int ofoldMain(int argc, char** argv) { return ofoldMainImpl(argc, argv); }
#else
[[maybe_unused]] static int ofoldPartMain(int argc, char** argv) { return ofoldMainImpl(argc, argv); }
#endif

}  // namespace ofo
