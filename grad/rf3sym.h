// RoseTTAFold3's truth symmetry resolution on a rollout sample (foundry models/rf3/src/rf3/loss/af3_losses.py), run by
// its confidence stage only (RF3TrainerWithConfidence.training_step: subunit, then residue):
//   subunits   SubunitSymmetryResolution - the molecule instance with the most atoms in the crop is the source; its
//              prediction is Kabsch-aligned (SVD) onto each equivalent truth instance (more than 3 resolved atoms), each
//              alignment a candidate transform; every instance pair's centres - the truth's (instance i's atoms where
//              j is in the crop and i is resolved) moved by the transform, the prediction's (j's in the crop where i is
//              resolved) - give distances; per transform the instances are matched greedily within each entity (the
//              entities in rising order of their modelled atoms, the pair of least distance first, its row and column
//              then struck, each match costed by the distance times the k-th instance's modelled count - as written);
//              the cheapest transform's matching is the truth's relabelling
//   residues   ResidueSymmetryResolution - each automorphism group in turn: of its permutations the one whose
//              distances from the group's atoms to every other atom best match the prediction's (squared difference,
//              unresolved pairs 0, clamped at 15, meaned over every pair) relabels the truth, later groups seeing it
// A molecule is a chain here (asym; RF3 joins covalently bonded chains), its entity the chain's; the instances of one
// entity have the same atoms in the same order (the dense layout, as RF3 assumes its atom arrays are); the automorphisms
// are the example's perms (RDKit's symmetry classes - RF3's are networkx's graph automorphisms, the same here).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include "of3perm.h"

namespace rf3sym {

// a 3x3 SVD by scale-normalized one-sided Jacobi on C (C = U S V^T)
inline void svd3(const double input[3][3], double U[3][3], double S[3], double V[3][3]) {
  double scale = 0;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    if (!std::isfinite(input[i][j])) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      for (int a = 0; a < 3; ++a) { S[a] = nan; for (int b = 0; b < 3; ++b) U[a][b] = V[a][b] = nan; }
      return;
    }
    scale = std::max(scale, std::fabs(input[i][j]));
  }
  if (scale == 0.0) {
    for (int i = 0; i < 3; ++i) { S[i] = 0; for (int j = 0; j < 3; ++j) U[i][j] = V[i][j] = i == j ? 1.0 : 0.0; }
    return;
  }
  double W[3][3];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { W[i][j] = input[i][j] / scale; V[i][j] = i == j ? 1.0 : 0.0; }
  for (int sweep = 0; sweep < 60; ++sweep) {
    bool rotated = false;
    for (int p = 0; p < 3; ++p) for (int q = p + 1; q < 3; ++q) {
      double a = 0, b = 0, g = 0;
      for (int i = 0; i < 3; ++i) { a += W[i][p] * W[i][p]; b += W[i][q] * W[i][q]; g += W[i][p] * W[i][q]; }
      if (g * g <= 1e-30 * a * b) continue;
      rotated = true;
      const double th = (b - a) / (2 * g);
      const double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::hypot(th, 1.0));
      const double c = 1 / std::hypot(t, 1.0), s = t * c;
      for (int i = 0; i < 3; ++i) { const double wp = W[i][p], wq = W[i][q]; W[i][p] = c * wp - s * wq; W[i][q] = s * wp + c * wq; }
      for (int i = 0; i < 3; ++i) { const double vp = V[i][p], vq = V[i][q]; V[i][p] = c * vp - s * vq; V[i][q] = s * vp + c * vq; }
    }
    if (!rotated) break;
  }
  double colNorm2[3] = {0, 0, 0};
  for (int k = 0; k < 3; ++k) for (int i = 0; i < 3; ++i) colNorm2[k] += W[i][k] * W[i][k];
  int o[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 3; ++j) if (colNorm2[o[j]] > colNorm2[o[i]]) std::swap(o[i], o[j]);
  double Ws[3][3], Vs[3][3];
  for (int k = 0; k < 3; ++k) for (int i = 0; i < 3; ++i) { Ws[i][k] = W[i][o[k]]; Vs[i][k] = V[i][o[k]]; }
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { V[i][k] = Vs[i][k]; U[i][k] = 0; }
  for (int k = 0; k < 3; ++k) {
    double u[3] = {Ws[0][k], Ws[1][k], Ws[2][k]};
    for (int pass = 0; pass < 2; ++pass) {
      for (int j = 0; j < k; ++j) {
        double dot = 0; for (int i = 0; i < 3; ++i) dot += u[i] * U[i][j];
        for (int i = 0; i < 3; ++i) u[i] -= dot * U[i][j];
      }
    }
    double nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (nu < 1e-14) {   // (a degenerate direction: complete an orthonormal basis from earlier columns)
      S[k] = 0;
      if (k == 0) {
        u[0] = 1; u[1] = 0; u[2] = 0; nu = 1;
      } else if (k == 1) {
        const double e[3] = {std::fabs(U[0][0]) < 0.9 ? 1.0 : 0.0, std::fabs(U[0][0]) < 0.9 ? 0.0 : 1.0, 0.0};
        u[0] = U[1][0] * e[2] - U[2][0] * e[1];
        u[1] = U[2][0] * e[0] - U[0][0] * e[2];
        u[2] = U[0][0] * e[1] - U[1][0] * e[0];
        nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      } else {
        u[0] = U[1][0] * U[2][1] - U[2][0] * U[1][1];
        u[1] = U[2][0] * U[0][1] - U[0][0] * U[2][1];
        u[2] = U[0][0] * U[1][1] - U[1][0] * U[0][1];
        nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      }
    } else {
      S[k] = nu * scale;
    }
    for (int i = 0; i < 3; ++i) U[i][k] = u[i] / nu;
  }
}

// _rms_align(fixed, moving): the moving's mean, R (row vectors times R: x' = (x - mean_moving) R + mean_fixed), the fixed's mean
inline void rmsAlign(const std::vector<std::array<double, 3>>& fixed, const std::vector<std::array<double, 3>>& moving,
                     double mm[3], double R[3][3], double mf[3]) {
  const size_t n = fixed.size();
  for (int q = 0; q < 3; ++q) { mm[q] = 0; mf[q] = 0; }
  if (n == 0) {
    for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) R[i][k] = i == k ? 1.0 : 0.0;
    return;
  }
  for (size_t i = 0; i < n; ++i) for (int q = 0; q < 3; ++q) { mm[q] += moving[i][q] / n; mf[q] += fixed[i][q] / n; }
  double C[3][3] = {{0}};
  for (size_t a = 0; a < n; ++a) for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) C[i][k] += (moving[a][i] - mm[i]) * (fixed[a][k] - mf[k]);
  double U[3][3], S[3], V[3][3];
  svd3(C, U, S, V);
  // (torch's svd returns Vh: R = U Vh = U V^T, its sign fixed by det)
  double Rr[3][3];
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { Rr[i][k] = 0; for (int j = 0; j < 3; ++j) Rr[i][k] += U[i][j] * V[k][j]; }
  const double det = Rr[0][0] * (Rr[1][1] * Rr[2][2] - Rr[1][2] * Rr[2][1]) - Rr[0][1] * (Rr[1][0] * Rr[2][2] - Rr[1][2] * Rr[2][0]) +
                     Rr[0][2] * (Rr[1][0] * Rr[2][1] - Rr[1][1] * Rr[2][0]);
  const double f = det > 0 ? 1 : det < 0 ? -1 : 0;
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) R[i][k] = U[i][0] * V[k][0] + U[i][1] * V[k][1] + f * U[i][2] * V[k][2];
}

// the whole entry (P: its tokens' asym and entity, truth, mask and atom names), the crop (keep: whole-entry tokens),
// one sample's prediction over the crop's dense slots (x); writes the crop's truth and mask (xt, gm)
inline void subunits(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& x, std::vector<double>& xt,
                     std::vector<double>& gm, std::map<int, int>* assigned = nullptr) {
  if (assigned) assigned->clear();
  const int D = P.dense;
  // each instance's atoms in order (token, slot), and where each sits in the crop (-1 out)
  std::vector<int> cropAt((size_t)P.n * D, -1);
  for (size_t a = 0; a < keep.size(); ++a) for (int k = 0; k < D; ++k) cropAt[(size_t)keep[a] * D + k] = (int)(a * D + k);
  std::map<int, std::vector<size_t>> atomsOf; std::map<int, int> entOf;
  for (int t = 0; t < P.n; ++t) {
    if (!entOf.count(P.asym[t])) entOf[P.asym[t]] = P.ent[t];   // (a molecule's entity its first token's)
    for (int k = 0; k < D; ++k) if (!P.name[(size_t)t * D + k].empty()) atomsOf[P.asym[t]].push_back((size_t)t * D + k);
  }
  // (an entity's instances must have the same atoms, as RF3's atom arrays do: one keyed by its first token's entity and
  // its atom count, so a chain whose atoms differ - a featuriser's chain id over two molecules - is its own)
  { std::map<std::pair<int, size_t>, int> key; for (auto& [i, v] : atomsOf) { auto k = std::make_pair(entOf[i], v.size()); if (!key.count(k)) key[k] = (int)key.size(); entOf[i] = key[k]; } }
  std::vector<int> iids; for (auto& [i, v] : atomsOf) iids.push_back(i);
  std::map<int, std::vector<int>> byEnt; for (int i : iids) byEnt[entOf[i]].push_back(i);
  std::map<int, int> idx; for (size_t u = 0; u < iids.size(); ++u) idx[iids[u]] = (int)u;
  const int N = (int)iids.size();
  auto inCrop = [&](int i, size_t p) { return cropAt[atomsOf[i][p]] >= 0; };
  auto resolved = [&](int i, size_t p) { return P.gm[atomsOf[i][p]] > 0; };
  std::map<int, double> nmod;
  for (int i : iids) { double c = 0; for (size_t p = 0; p < atomsOf[i].size(); ++p) c += inCrop(i, p); nmod[i] = c; }
  if (iids.empty()) return;   // no source to align, as for an empty transform list
  int src = iids[0]; for (int i : iids) if (nmod[i] > nmod[src]) src = i;
  auto T = [&](int i, size_t p) { std::array<double, 3> v; for (int q = 0; q < 3; ++q) v[q] = P.xt[atomsOf[i][p] * 3 + q]; return v; };
  auto X = [&](int i, size_t p) { std::array<double, 3> v; for (int q = 0; q < 3; ++q) v[q] = x[(size_t)cropAt[atomsOf[i][p]] * 3 + q]; return v; };
  // the transforms: the source's prediction onto each equivalent truth instance
  struct Xf { double mm[3], R[3][3], mf[3]; };
  std::vector<Xf> xf;
  auto finite3 = [](const std::array<double, 3>& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
  };
  auto finiteXf = [](const Xf& f) {
    for (int q = 0; q < 3; ++q) {
      if (!std::isfinite(f.mm[q]) || !std::isfinite(f.mf[q])) return false;
      for (int c = 0; c < 3; ++c) if (!std::isfinite(f.R[q][c])) return false;
    }
    return true;
  };
  for (int nn : byEnt[entOf[src]]) {
    std::vector<std::array<double, 3>> fixed, moving;
    for (size_t p = 0; p < atomsOf[src].size(); ++p) {
      if (!inCrop(src, p) || p >= atomsOf[nn].size() || !resolved(nn, p)) continue;
      const auto xv = X(src, p), tv = T(nn, p);
      if (!finite3(xv) || !finite3(tv)) continue;
      fixed.push_back(xv); moving.push_back(tv);
    }
    if (fixed.size() > 3) { Xf f; rmsAlign(fixed, moving, f.mm, f.R, f.mf); if (finiteXf(f)) xf.push_back(f); }
  }
  if (xf.empty()) return;   // (nothing to align: the truth as it is)
  const double NaN = std::nan("");
  std::vector<std::array<double, 3>> natC((size_t)N * N, {NaN, NaN, NaN}), predC((size_t)N * N, {NaN, NaN, NaN});
  for (int i : iids) for (int j : byEnt[entOf[i]]) {
    double sn[3] = {0, 0, 0}, sp[3] = {0, 0, 0}; double cn = 0, cp = 0;
    for (size_t p = 0; p < atomsOf[i].size() && p < atomsOf[j].size(); ++p) {
      if (!inCrop(j, p) || !resolved(i, p)) continue;
      const auto t = T(i, p), y = X(j, p);
      for (int q = 0; q < 3; ++q) { sn[q] += t[q]; sp[q] += y[q]; }
      cn += 1; cp += 1;
    }
    if (cn > 0) for (int q = 0; q < 3; ++q) natC[(size_t)idx[i] * N + idx[j]][q] = sn[q] / cn;
    if (cp > 0) for (int q = 0; q < 3; ++q) predC[(size_t)idx[i] * N + idx[j]][q] = sp[q] / cp;
  }
  // dist[t][i][j] (NaN where either centre is)
  const int nT = (int)xf.size();
  std::vector<double> dist((size_t)nT * N * N);
  for (int t = 0; t < nT; ++t) for (int a = 0; a < N * N; ++a) {
    double m[3];
    for (int q = 0; q < 3; ++q) { m[q] = xf[t].mf[q]; for (int c = 0; c < 3; ++c) m[q] += (natC[a][c] - xf[t].mm[c]) * xf[t].R[c][q]; }
    double d2 = 0; for (int q = 0; q < 3; ++q) { const double e = predC[a][q] - m[q]; d2 += e * e; }
    dist[(size_t)t * N * N + a] = std::sqrt(d2);
  }
  // the greedy matching (_greedy_resolve_mapping)
  std::vector<int> toAssign; for (int i : iids) if (nmod[i] > 0) toAssign.push_back(i);
  std::map<int, double> byEquiv; for (auto& [e_, v] : byEnt) byEquiv[e_] = 0;
  for (int i : toAssign) byEquiv[entOf[i]] += nmod[i];
  std::vector<int> order; for (auto& [e_, v] : byEquiv) order.push_back(e_);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return byEquiv[a] < byEquiv[b]; });
  bool haveBest = false;
  double bestCost = std::numeric_limits<double>::infinity();
  std::map<int, int> best;
  for (int t = 0; t < nT; ++t) {
    double cost = 0; std::map<int, int> asg;
    for (int e_ : order) {
      const auto& in = byEnt[e_];
      const int nI = (int)in.size();
      int nRes = 0; for (int i : in) nRes += nmod[i] > 0;
      if (!nRes) continue;
      const double unavailable = std::numeric_limits<double>::infinity();
      std::vector<double> w((size_t)nI * nI);
      for (int a = 0; a < nI; ++a) for (int b = 0; b < nI; ++b) {
        const double v = dist[(size_t)t * N * N + (size_t)idx[in[a]] * N + idx[in[b]]];
        w[(size_t)a * nI + b] = std::isfinite(v) ? v : unavailable;
      }
      // Swap sources in a full permutation. If comparable centres run out,
      // an unmatched copy cannot keep a source already claimed by a match.
      std::vector<int> source = in;
      for (int k = 0; k < nRes; ++k) {
        size_t pn = 0; for (size_t u = 1; u < w.size(); ++u) if (w[u] < w[pn]) pn = u;
        if (w[pn] == unavailable) break;
        cost += w[pn] * nmod[in[k]];
        const int iNat = (int)(pn / nI), iPred = (int)(pn % nI);
        auto owner = std::find(source.begin(), source.end(), in[iNat]);
        std::swap(source[iPred], *owner);
        for (int b = 0; b < nI; ++b) w[(size_t)iNat * nI + b] = unavailable;
        for (int a = 0; a < nI; ++a) w[(size_t)a * nI + iPred] = unavailable;
      }
      for (int b = 0; b < nI; ++b) if (nmod[in[b]] > 0) asg[in[b]] = source[b];
    }
    if (!haveBest || cost < bestCost) { haveBest = true; bestCost = cost; best = asg; }      // (the cost alone, as RF3 does)
  }
  if (assigned) *assigned = best;
  // the relabelled truth over the crop
  std::fill(xt.begin(), xt.end(), 0.0); std::fill(gm.begin(), gm.end(), 0.0);
  for (auto& [i, si] : best)
    for (size_t p = 0; p < atomsOf[i].size(); ++p) {
      if (!inCrop(i, p)) continue;
      const size_t c = cropAt[atomsOf[i][p]], s = atomsOf[si][p];
      gm[c] = P.gm[s] > 0;
      for (int q = 0; q < 3; ++q) xt[c * 3 + q] = gm[c] > 0 ? P.xt[s * 3 + q] : 0.0;
    }
}

// the automorphism groups of the crop (each a list of permutations, each the crop slots in the identity's order), from
// P.perms by (asym, residue index): a component instance's atoms by name within its tokens of the crop.
// When `assigned` is provided (from subunits(), mapping predicted asym -> matched truth asym), P.perms is looked up
// under the matched truth copy's file chain (keyAsym when sized to P.n, else asym).
inline std::vector<std::vector<std::vector<int>>> groups(const of3::PermInput& P, const std::vector<int>& keep,
                                                         const std::map<int, int>* assigned = nullptr) {
  const int D = P.dense;
  if (D <= 0 || P.n <= 0) return {};
  std::map<int, std::vector<size_t>> atomsOf;
  std::vector<size_t> posInChain;
  if (assigned && !assigned->empty()) {
    posInChain.assign((size_t)P.n * D, 0);
    for (int t = 0; t < P.n; ++t)
      for (int k = 0; k < D; ++k) {
        const size_t s = (size_t)t * D + k;
        if (!P.name[s].empty()) {
          auto& v = atomsOf[P.asym[t]];
          posInChain[s] = v.size();
          v.push_back(s);
        }
      }
  }
  auto matchedSlot = [&](size_t s) -> size_t {
    if (!assigned || assigned->empty()) return s;
    const int pa = P.asym[s / D];
    auto it = assigned->find(pa);
    if (it == assigned->end() || it->second == pa) return s;
    auto gt = atomsOf.find(it->second);
    if (gt == atomsOf.end() || posInChain[s] >= gt->second.size()) return s;
    return gt->second[posInChain[s]];
  };
  std::map<std::pair<int, int>, std::vector<int>> toks;
  const auto& ka = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  for (size_t a = 0; a < keep.size(); ++a) toks[{ka[keep[a]], P.ri[keep[a]]}].push_back((int)a);
  std::vector<std::vector<std::vector<int>>> out;
  for (auto& [key, ts] : toks) {
    std::map<std::string, int> slot;
    int gtTok = -1;
    for (int a : ts)
      for (int k = 0; k < D; ++k) {
        const size_t orig = (size_t)keep[a] * D + k;
        if (P.name[orig].empty()) continue;
        const size_t src = matchedSlot(orig);
        if (gtTok < 0) gtTok = (int)(src / D);
        slot[P.name[src]] = a * D + k;
      }
    if (gtTok < 0) continue;
    auto it = P.perms.find({ka[gtTok], P.ri[gtTok]});
    if (it == P.perms.end() || it->second.size() < 2) continue;
    // Validate full-row bijectivity on the component naming before projecting onto crop slots.
    const auto& base = it->second.front();
    std::map<std::string, size_t> seen;
    for (const auto& nm : base) seen.emplace(nm, 0);
    if (seen.size() != base.size()) continue;
    std::vector<size_t> cols;
    std::vector<std::vector<int>> g(1);
    for (size_t q = 0; q < base.size(); ++q) {
      auto s = slot.find(base[q]);
      if (s == slot.end()) continue;
      cols.push_back(q); g[0].push_back(s->second);
    }
    const std::set<int> members(g[0].begin(), g[0].end());
    if (members.empty() || members.size() != cols.size()) continue;
    for (size_t j = 1; j < it->second.size(); ++j) {
      const auto& naming = it->second[j];
      if (naming.size() != base.size()) continue;
      bool bijective = true;
      for (size_t q = 0; q < base.size(); ++q) {
        auto target = seen.find(naming[q]);
        if (target == seen.end() || target->second == j) { bijective = false; break; }
        target->second = j;
      }
      if (!bijective) continue;
      auto remaining = members;
      std::vector<int> row;
      for (size_t q : cols) {
        auto s = slot.find(naming[q]);
        if (s == slot.end() || !remaining.erase(s->second)) break;
        row.push_back(s->second);
      }
      if (remaining.empty()) g.push_back(std::move(row));
    }
    if (g.size() > 1) out.push_back(g);
  }
  return out;
}

// ResidueSymmetryResolution on the crop's truth (xt, gm over dense slots; exists the crop's real atoms)
inline void residues(const std::vector<std::vector<std::vector<int>>>& gs, const std::vector<char>& exists, const std::vector<double>& x,
                     std::vector<double>& xt, std::vector<double>& gm) {
  std::vector<size_t> all; for (size_t i = 0; i < exists.size(); ++i) if (exists[i]) all.push_back(i);
  for (const auto& g : gs) {
    const auto& id = g[0];
    std::set<int> in(id.begin(), id.end());
    std::vector<size_t> rest; for (size_t i : all) if (!in.count((int)i)) rest.push_back(i);
    auto dist = [&](const std::vector<double>& c, size_t a, size_t b) {
      double d2 = 0; for (int q = 0; q < 3; ++q) { const double e = c[a * 3 + q] - c[b * 3 + q]; d2 += e * e; } return std::sqrt(d2);
    };
    size_t bestJ = 0; double bestRms = 0;
    for (size_t j = 0; j < g.size(); ++j) {
      double s = 0;
      for (size_t u = 0; u < id.size(); ++u) {
        const size_t src = g[j][u];
        for (size_t m : rest) {
          if (!(gm[src] > 0 && gm[m] > 0)) continue;   // (a NaN pair: 0 after nan_to_num)
          const double dp = dist(x, id[u], m);
          double dn = 0; for (int q = 0; q < 3; ++q) { const double e = xt[src * 3 + q] - xt[m * 3 + q]; dn += e * e; }
          double v = (dp - std::sqrt(dn)) * (dp - std::sqrt(dn));
          s += v > 15 ? 15 : v;
        }
      }
      const double rms = s / std::max<size_t>(1, id.size() * rest.size());
      if (j == 0 || rms < bestRms) { bestRms = rms; bestJ = j; }
    }
    if (bestJ == 0) continue;
    std::vector<double> nx(id.size() * 3), ng(id.size());
    for (size_t u = 0; u < id.size(); ++u) { const size_t s = g[bestJ][u]; ng[u] = gm[s]; for (int q = 0; q < 3; ++q) nx[u * 3 + q] = xt[s * 3 + q]; }
    for (size_t u = 0; u < id.size(); ++u) { gm[id[u]] = ng[u]; for (int q = 0; q < 3; ++q) xt[(size_t)id[u] * 3 + q] = nx[u * 3 + q]; }
  }
}

}  // namespace rf3sym
