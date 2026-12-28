// Protenix's training-time truth permutation (bytedance/Protenix: protenix/utils/permutation/permutation.py,
// SymmetricPermutation.permute_label_to_match_mini_rollout, with configs_base.py's perm_configs) - the ground truth
// renamed to match the mini-rollout's prediction before every loss of the step. On the host, in float64 (Protenix
// aligns and scores in float32). Two stages, as there:
//
//   chains (chain_permutation/heuristic.py, MultiChainPermutation; use_center_rmsd, find_gt_anchor_first and
//   accept_it_as_it_is all off; max_num_chains -1 from chain_permutation.run, so no cap)
//     the label       the whole entry restricted as get_gt_full_complex_features restricts it: the atoms of every
//                     crop entity at the positions the crop holds in ANY of its copies, and - for a spatial crop
//                     (get_cropped_asym_only) - only the molecules the crop holds
//     no symmetry     as many label entities as molecules: the truth as it is
//     the anchor      the predicted molecule (at least 4 centre tokens) of an entity some label copy of which has at
//                     least 4 resolved centres at those positions; polymer entities first (the crop's tokens of it
//                     at least 12, at most half ligand), then the fewest label copies, then the longest, a random one
//                     among those left (random.choice: `choice`)
//     candidates      each label copy of the anchor's entity aligned onto the predicted anchor (its resolved centres
//                     at the anchor's positions; skipped when none); then every other predicted molecule, longest
//                     first, to the unused label copy of its entity whose resolved centres' centroid is nearest the
//                     prediction's over the same tokens (the first copy when none is resolved); the candidate with the
//                     smallest mean per-molecule centre RMSD (no re-alignment) wins
//     revert          unless the winner's all-atom aligned RMSD (self_aligned_rmsd, eps 1e-8) beats the identity's by
//                     1e-12, the identity; on any failure (no anchor, no candidate) the identity too, as
//                     chain_permutation.run's except clause leaves the cropped label as it was
//   atoms (atom_permutation.py, AtomPermutation; global_align_wo_symmetric_atom off)
//     the prediction aligned onto the chain-permuted truth over its resolved atoms; then within each component (a
//     reference space: (asym, residue)) with at least 3 resolved atoms, the identity and every distinct naming that
//     moves a resolved atom, the one with the smallest RMSD (sqrt(mean + 1e-8), the permuted truth's mask) - the first
//     on a tie, the namings in torch.unique's (lexicographic) order
//
// Score by chain (asym), but require the match to preserve whole covalently linked components. Pin externally
// bonded atoms in the naming step too, including for old perms.txt files and partners lost to the token crop.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "of3perm.h"

namespace pxperm {

using V3 = std::array<double, 3>;

// R, t minimising sum w |R a_i + t - b_i|^2, a proper rotation (align_pred_to_true without reflection: a, the pose
// moved; b, the target) - Horn's quaternion, no epsilon in the centroids
struct Rigid { double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, t[3] = {0, 0, 0}; };
inline Rigid kabsch(const std::vector<V3>& a, const std::vector<V3>& b, const std::vector<double>& w) {
  Rigid r;
  double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0}, sw = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(w[i] > 0)) continue;
    sw += w[i]; for (int c = 0; c < 3; ++c) { ca[c] += w[i] * a[i][c]; cb[c] += w[i] * b[i][c]; }
  }
  if (!(sw > 0)) return r;
  for (int c = 0; c < 3; ++c) { ca[c] /= sw; cb[c] /= sw; }
  double S[3][3] = {{0}};
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(w[i] > 0)) continue;
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) S[p][q] += w[i] * (a[i][p] - ca[p]) * (b[i][q] - cb[q]);
  }
  double A[4][4] = {{S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
                    {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
                    {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
                    {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}}, V[4][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) V[i][j] = i == j;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0; for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) off += A[i][j] * A[i][j];
    if (off < 1e-300) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(A[p][q]) < 1e-300) continue;
      const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const double tt = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(tt * tt + 1), s = tt * c;
      for (int k = 0; k < 4; ++k) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y; A[k][q] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y; A[q][k] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
    }
  }
  int best = 0; for (int i = 1; i < 4; ++i) if (A[i][i] > A[best][best]) best = i;
  const double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
  const double Rm[3][3] = {{q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)},
                           {2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)},
                           {2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3}};
  for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) r.R[p][q] = Rm[p][q];
  for (int p = 0; p < 3; ++p) { r.t[p] = cb[p]; for (int q = 0; q < 3; ++q) r.t[p] -= r.R[p][q] * ca[q]; }
  return r;
}
inline V3 applyRigid(const Rigid& r, const V3& p) {
  V3 o; for (int q = 0; q < 3; ++q) { o[q] = r.t[q]; for (int c = 0; c < 3; ++c) o[q] += r.R[q][c] * p[c]; } return o;
}
inline double d2(const V3& a, const V3& b) { double s = 0; for (int q = 0; q < 3; ++q) s += (a[q] - b[q]) * (a[q] - b[q]); return s; }

// self_aligned_rmsd: the prediction aligned onto the truth over the mask, sqrt(sum mask |.|^2 / sum mask + eps)
inline double alignedRmsd(const std::vector<V3>& pd, const std::vector<V3>& gt, const std::vector<double>& mask, double eps) {
  double sw = 0; for (double v : mask) sw += v;
  if (!(sw > 0)) return std::numeric_limits<double>::quiet_NaN();
  const Rigid r = kabsch(pd, gt, mask);
  double s = 0; for (size_t i = 0; i < pd.size(); ++i) if (mask[i] > 0) s += mask[i] * d2(applyRigid(r, pd[i]), gt[i]);
  return std::sqrt(s / sw + eps);
}

// Chain matching copies slot s at position molTok. Both ends must agree at those exact slots, including the
// residue and atom names, even for masked atoms or positions outside the crop. Chain ids themselves can change.
struct BondGraph {
  using Site = std::tuple<int, int, int, int, std::string>;  // entity, position, residue, slot, name
  using Links = std::set<std::pair<Site, Site>>;            // all directed links to one partner
  std::map<int, std::map<int, Links>> adj;
  std::map<int, std::multiset<Links>> signature;
  std::set<int> pinned;

  explicit BondGraph(const of3::PermInput& P) {
    auto site = [&](int i) {
      const int t = i / P.dense;
      return Site{P.ent[t], P.molTok[t], P.ri[t], i % P.dense, P.name[i]};
    };
    for (auto [i, j] : P.bonds) {
      if (P.dense <= 0 || i < 0 || j < 0 || (size_t)i >= P.name.size() || (size_t)j >= P.name.size() ||
          P.name[i].empty() || P.name[j].empty()) throw std::invalid_argument("invalid covalent bond endpoint");
      pinned.insert(i); pinned.insert(j);
      const int a = P.asym[i / P.dense], b = P.asym[j / P.dense];
      adj[a][b].insert({site(i), site(j)});
      adj[b][a].insert({site(j), site(i)});
    }
    for (const auto& [a, neighbours] : adj)
      for (const auto& edge : neighbours) signature[a].insert(edge.second);
  }

  // Compare unassigned partners by their sites, assigned partners also by their actual chain mapping.
  bool compatible(int a, int g, const std::map<int, int>& matched) const {
    const auto src = adj.find(a), dst = adj.find(g);
    if (src == adj.end()) return dst == adj.end();
    if (dst == adj.end() || signature.at(a) != signature.at(g)) return false;
    auto sameLinks = [&](int b, int h) {
      const auto x = src->second.find(b), y = dst->second.find(h);
      if (x == src->second.end()) return y == dst->second.end();
      return y != dst->second.end() && x->second == y->second;
    };
    if (!sameLinks(a, g)) return false;
    for (const auto& [b, h] : matched) if (!sameLinks(b, h)) return false;
    return true;
  }

  // Complete only the touched components, including chains missing from the crop. An injective mapping
  // preserving every edge and degree maps whole components onto whole components. A greedy dead end rejects
  // just this anchor candidate; hidden partners are never scored or copied into the crop.
  bool preserves(std::map<int, int> matched) const {
    std::set<int> used;
    std::vector<int> todo;
    for (auto [a, g] : matched) {
      if (!used.insert(g).second || !compatible(a, g, matched)) return false;
      if (adj.count(a)) todo.push_back(a);
    }
    for (size_t i = 0; i < todo.size(); ++i) {
      const int a = todo[i], g = matched.at(a);
      for (const auto& [b, links] : adj.at(a)) {
        if (matched.count(b)) continue;
        for (const auto& [h, other] : adj.at(g)) {
          if (used.count(h) || links != other || !compatible(b, h, matched)) continue;
          matched[b] = h; used.insert(h); todo.push_back(b); break;
        }
        if (!matched.count(b)) return false;
      }
    }
    return true;
  }
};

struct Report {
  bool symmetric = false, failed = false, permuted = false, reverted = false;
  int anchorPred = -1;                 // the predicted anchor molecule (asym)
  std::vector<int> anchorCandidates;   // the molecules random.choice chose among, in Protenix's order
  std::map<int, int> match;            // predicted asym -> truth asym (as applied)
  double permutedRmsd = NAN, unpermutedRmsd = NAN;
  int residuesWithSymmetry = 0, residuesPermuted = 0;
  std::string text;
};

// The permuted truth for a prediction over tokens `keep` (indices into the whole entry P, ascending) at positions xp
// (the crop's dense layout, [keep.size() * dense * 3]): xtOut/gmOut in that layout. `spatial`: the crop was spatial
// (Protenix's "spatial" in crop_method - SpatialCropping or SpatialInterfaceCropping), so the truth holds only the
// crop's molecules. `choice(n)` is random.choice's index in [0, n).
inline Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                           std::vector<double>& xtOut, std::vector<double>& gmOut, const std::function<int(int)>& choice,
                           bool spatial, std::string* reportText = nullptr) {
  Report R;
  const BondGraph bonds(P);
  const int m = (int)keep.size(), D = P.dense;
  // ---- the crop's atoms (crop slot), each with its truth token's slot offset; tokens by centre
  auto gtAt = [&](int t, int s) { const size_t i = (size_t)t * D + s; return V3{P.xt[i * 3], P.xt[i * 3 + 1], P.xt[i * 3 + 2]}; };
  auto pdAt = [&](int k, int s) { const size_t i = (size_t)k * D + s; return V3{xp[i * 3], xp[i * 3 + 1], xp[i * 3 + 2]}; };
  auto hasCentre = [&](int t) {
    return D > 0 && t >= 0 && (size_t)t < P.centre.size() && P.centre[t] >= 0 &&
           P.centre[t] / D == t && (size_t)P.centre[t] < P.gm.size() &&
           (size_t)P.centre[t] < P.xt.size() / 3;
  };
  auto centreSlot = [&](int t) { return hasCentre(t) ? P.centre[t] - t * D : -1; };
  auto gtResolved = [&](int t) { return hasCentre(t) && P.gm[P.centre[t]] > 0; };
  // truthOf copies by slot. Require the same token positions and atom names
  // (including padding), but let the resolved masks differ between copies.
  std::vector<int> ent(P.n);
  {
    using Tokens = std::vector<int>;
    std::map<std::pair<int, int>, Tokens> copies;
    for (int t = 0; t < P.n; ++t) copies[{P.ent[t], P.asym[t]}].push_back(t);
    const size_t namedTokens = D > 0 ? P.name.size() / D : 0;
    auto tokenLess = [&](int t, int u) {
      const auto a = std::tie(P.ent[t], P.molTok[t], P.ri[t]);
      const auto b = std::tie(P.ent[u], P.molTok[u], P.ri[u]);
      if (a != b) return a < b;
      // An out-of-crop token without a complete row cannot establish a match.
      if ((size_t)std::max(t, u) >= namedTokens) return t < u;
      const auto x = P.name.begin() + (size_t)t * D, y = P.name.begin() + (size_t)u * D;
      return std::lexicographical_compare(x, x + D, y, y + D);
    };
    auto copyLess = [&](const Tokens& a, const Tokens& b) {
      return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), tokenLess);
    };
    std::map<Tokens, int, decltype(copyLess)> kinds(copyLess);
    for (const auto& [copy, toks] : copies) {
      const int kind = kinds.try_emplace(toks, (int)kinds.size() + 1).first->second;
      for (int t : toks) ent[t] = kind;
    }
  }
  // ---- the label (get_gt_full_complex_features): the crop's entities at the positions any copy holds
  std::set<int> cropAsym;
  std::map<int, std::set<int>> posOf;   // entity -> positions (molTok) the crop holds
  for (int k = 0; k < m; ++k) { const int t = keep[k]; cropAsym.insert(P.asym[t]); posOf[ent[t]].insert(P.molTok[t]); }
  std::vector<char> inLabel(P.n, 0);
  for (int t = 0; t < P.n; ++t) {
    auto it = posOf.find(ent[t]);
    if (it == posOf.end() || !it->second.count(P.molTok[t])) continue;
    if (spatial && !cropAsym.count(P.asym[t])) continue;
    inLabel[t] = 1;
  }
  std::map<int, int> entOfAsym;                         // label molecules
  std::map<int, std::vector<int>> labelEntAsyms;        // label entity -> its molecules, ascending
  for (int t = 0; t < P.n; ++t) if (inLabel[t]) entOfAsym[P.asym[t]] = ent[t];
  for (auto& [a, e] : entOfAsym) labelEntAsyms[e].push_back(a);
  // (asym, position) -> the label token
  std::map<std::pair<int, int>, int> labelTok;
  for (int t = 0; t < P.n; ++t) if (inLabel[t]) labelTok[{P.asym[t], P.molTok[t]}] = t;
  // the predicted molecules: their centre tokens in order
  std::map<int, std::vector<int>> pdRep;                // asym -> crop tokens with a centre
  std::map<int, int> pdEntOf;
  std::map<int, std::vector<int>> pdEntAsyms;
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    pdEntOf[P.asym[t]] = ent[t];
    const int cs = centreSlot(t);
    if (cs >= 0 && (size_t)k * D + cs < xp.size() / 3) pdRep[P.asym[t]].push_back(k);
  }
  for (auto& [a, e] : pdEntOf) pdEntAsyms[e].push_back(a);
  std::map<int, int> identity; for (auto& [a, e] : pdEntOf) identity[a] = a;
  std::map<int, int> best = identity;
  R.symmetric = labelEntAsyms.size() != entOfAsym.size();
  if (R.symmetric) {
    // the label tokens of molecule g at the predicted molecule a's centre positions (both ascending)
    auto sel = [&](int g, int a) {
      std::vector<int> out;
      for (int k : pdRep[a]) out.push_back(labelTok.at({g, P.molTok[keep[k]]}));
      return out;
    };
    try {
      // ---- the anchor (find_anchor_asym_chain_in_predictions)
      std::set<int> validAsym; for (auto& [a, ks] : pdRep) if (ks.size() >= 4) validAsym.insert(a);
      std::vector<int> validEnt;
      for (auto& [e, gs] : labelEntAsyms) {
        bool ok = false;
        for (int g : gs) {
          int r = 0; for (int t = 0; t < P.n; ++t) if (inLabel[t] && P.asym[t] == g && gtResolved(t)) ++r;
          if (r >= 4) ok = true;
        }
        if (ok) validEnt.push_back(e);
      }
      std::vector<std::pair<int, int>> validEA;
      for (int e : validEnt) for (int a : pdEntAsyms.at(e)) if (validAsym.count(a)) validEA.push_back({e, a});
      std::set<int> candEnt; for (auto& [e, a] : validEA) candEnt.insert(e);
      std::set<int> poly;
      for (int e : candEnt) {
        int cnt = 0, lig = 0;
        for (auto& [a, ks] : pdRep) if (pdEntOf[a] == e) for (int k : ks) { ++cnt; lig += P.ligand[keep[k]] != 0; }
        if (lig <= cnt / 2.0 && cnt >= 12) poly.insert(e);
      }
      if (!poly.empty()) candEnt = poly;
      if (candEnt.empty()) throw std::runtime_error("no anchor");   // (min() of an empty sequence)
      size_t minCount = std::numeric_limits<size_t>::max();
      for (int e : candEnt) minCount = std::min(minCount, labelEntAsyms.at(e).size());
      std::vector<int> candAsym;
      for (auto& [e, a] : validEA) if (candEnt.count(e) && labelEntAsyms.at(e).size() == minCount) candAsym.push_back(a);
      size_t maxLen = 0; for (int a : candAsym) maxLen = std::max(maxLen, pdRep[a].size());
      std::vector<int> longest; for (int a : candAsym) if (pdRep[a].size() == maxLen) longest.push_back(a);
      R.anchorCandidates = longest;
      const int pa = longest[choice((int)longest.size())];
      R.anchorPred = pa;
      const int anchorEnt = pdEntOf[pa];
      // ---- every label copy of the anchor's entity (compute_best_match_heuristic)
      double bestRmsd = std::numeric_limits<double>::infinity(); bool have = false;
      std::map<int, V3> aligned;   // label token -> aligned centre
      for (int ga : labelEntAsyms.at(anchorEnt)) {
        if (!bonds.compatible(pa, ga, {})) continue;
        const auto gt = sel(ga, pa);
        std::vector<V3> a, b; std::vector<double> w;
        for (size_t i = 0; i < gt.size(); ++i) if (gtResolved(gt[i])) {
          a.push_back(gtAt(gt[i], centreSlot(gt[i]))); b.push_back(pdAt(pdRep[pa][i], centreSlot(keep[pdRep[pa][i]]))); w.push_back(1);
        }
        if (a.empty()) continue;
        const Rigid T = kabsch(a, b, w);
        aligned.clear();
        for (int t = 0; t < P.n; ++t) if (inLabel[t] && hasCentre(t)) aligned[t] = applyRigid(T, gtAt(t, centreSlot(t)));
        std::map<int, int> matched{{pa, ga}};
        std::vector<int> todo; for (auto& [a2, e] : pdEntOf) if (a2 != pa) todo.push_back(a2);
        std::stable_sort(todo.begin(), todo.end(), [&](int x, int y) { return pdRep[x].size() > pdRep[y].size(); });
        std::vector<int> free; for (auto& [g, e] : entOfAsym) if (g != ga) free.push_back(g);
        for (int a2 : todo) {
          std::vector<int> cands;
          for (int g : labelEntAsyms.at(pdEntOf[a2]))
            if (std::count(free.begin(), free.end(), g) && bonds.compatible(a2, g, matched)) cands.push_back(g);
          if (cands.empty()) break;
          double bestErr = std::numeric_limits<double>::infinity(); int bg = -1;
          for (int g : cands) {
            const auto gt = sel(g, a2);
            double gc[3] = {0, 0, 0}, pc[3] = {0, 0, 0}; int c = 0;
            for (size_t i = 0; i < gt.size(); ++i) if (gtResolved(gt[i])) {
              const V3 x = aligned.at(gt[i]), y = pdAt(pdRep[a2][i], centreSlot(keep[pdRep[a2][i]]));
              for (int q = 0; q < 3; ++q) { gc[q] += x[q]; pc[q] += y[q]; }
              ++c;
            }
            if (c == 0) continue;
            double s = 0; for (int q = 0; q < 3; ++q) { const double v = gc[q] / c - pc[q] / c; s += v * v; }
            const double delta = std::sqrt(s);
            if (delta < bestErr) { bestErr = delta; bg = g; }
          }
          if (bg < 0) bg = cands[0];
          matched[a2] = bg; free.erase(std::find(free.begin(), free.end(), bg));
        }
        if (matched.size() != pdEntOf.size() || (!P.bonds.empty() && !bonds.preserves(matched))) continue;
        bool tokensCovered = true;
        for (int k = 0; k < m && tokensCovered; ++k) {
          const int t = keep[k], g = matched.at(P.asym[t]);
          if (g != P.asym[t] && !labelTok.count({g, P.molTok[t]})) tokensCovered = false;
        }
        if (!tokensCovered) continue;
        double total = 0;
        for (auto& [a2, g] : matched) {
          const auto gt = sel(g, a2);
          double s = 0; int c = 0;
          for (size_t i = 0; i < gt.size(); ++i) if (gtResolved(gt[i])) { s += d2(pdAt(pdRep[a2][i], centreSlot(keep[pdRep[a2][i]])), aligned.at(gt[i])); ++c; }
          total += c ? std::sqrt(s / c) : 0.0;
        }
        total /= matched.size();
        if (total < bestRmsd) { bestRmsd = total; best = matched; have = true; }
      }
      if (!have) throw std::runtime_error("no candidate");
    } catch (const std::exception&) { R.failed = true; best = identity; }
  }
  // ---- the crop's atoms in the matched copies
  struct Atom { int k, s; };
  std::vector<Atom> atoms;
  for (int k = 0; k < m; ++k) for (int s = 0; s < D; ++s) if (!P.name[(size_t)keep[k] * D + s].empty()) atoms.push_back({k, s});
  const size_t A = atoms.size();
  auto truthOf = [&](const std::map<int, int>& mt, std::vector<V3>& x, std::vector<double>& g) {
    x.resize(A); g.resize(A);
    for (size_t i = 0; i < A; ++i) {
      const int t = keep[atoms[i].k];
      const int u = mt.at(P.asym[t]) == P.asym[t] ? t : labelTok.at({mt.at(P.asym[t]), P.molTok[t]});
      x[i] = gtAt(u, atoms[i].s); g[i] = P.gm[(size_t)u * D + atoms[i].s];
    }
  };
  std::vector<V3> pd(A); for (size_t i = 0; i < A; ++i) pd[i] = pdAt(atoms[i].k, atoms[i].s);
  std::vector<V3> xt; std::vector<double> gm;
  truthOf(best, xt, gm);
  if (best != identity) {
    std::vector<V3> xu; std::vector<double> gu; truthOf(identity, xu, gu);
    R.permutedRmsd = alignedRmsd(pd, xt, gm, 1e-8); R.unpermutedRmsd = alignedRmsd(pd, xu, gu, 1e-8);
    if (!(R.unpermutedRmsd - R.permutedRmsd >= 1e-12)) { R.reverted = true; best = identity; xt = xu; gm = gu; }
    else R.permuted = true;
  }
  R.match = best;
  // ---- the atoms (AtomPermutation): residues by reference space, in the crop's order
  // The featuriser can move a residue to another chain. Truth atoms and perms.txt use its original chain.
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };
  auto matchedTok = [&](int t) {
    const int g = best.at(P.asym[t]);
    return g == P.asym[t] ? t : labelTok.at({g, P.molTok[t]});
  };
  std::vector<std::pair<size_t, size_t>> res;
  for (size_t i = 0; i < A; ++i) {
    const int t = keep[atoms[i].k];
    if (i == 0 || component(t) != component(keep[atoms[i - 1].k])) res.push_back({i, i + 1});
    else res.back().second = i + 1;
  }
  struct Sym { size_t lo, hi; std::vector<std::vector<int>> perms; };   // perms[0] the identity
  std::vector<Sym> syms;
  for (auto [lo, hi] : res) {
    const int n = (int)(hi - lo);
    int resolved = 0; for (size_t i = lo; i < hi; ++i) resolved += gm[i] > 0;
    if (resolved < 3) continue;
    const int t0 = matchedTok(keep[atoms[lo].k]);
    auto pit = P.perms.find(component(t0));
    if (pit == P.perms.end() || pit->second.empty()) continue;
    std::map<std::string, int> idx;
    for (size_t i = lo; i < hi; ++i) idx[P.name[(size_t)keep[atoms[i].k] * D + atoms[i].s]] = (int)(i - lo);
    std::set<std::vector<int>> uniq;
    const auto& base = pit->second[0];
    // Validate full-row bijectivity on the component naming before projecting onto crop slots.
    std::map<std::string, size_t> seen;
    for (const auto& name : base) seen.emplace(name, 0);
    if (seen.size() == base.size()) {
      for (size_t row = 1; row < pit->second.size(); ++row) {
        const auto& nm = pit->second[row];
        if (nm.size() != base.size()) continue;
        std::vector<int> p(n); for (int i = 0; i < n; ++i) p[i] = i;
        bool ok = true;
        for (size_t q = 0; q < base.size() && ok; ++q) {
          auto target = seen.find(nm[q]);
          if (target == seen.end() || target->second == row) { ok = false; break; }
          target->second = row;
          auto a = idx.find(base[q]);
          if (a == idx.end()) continue;
          auto b = idx.find(nm[q]);
          if (b == idx.end()) { ok = false; break; }
          const Atom& atom = atoms[lo + a->second];
          if (a->second != b->second && bonds.pinned.count(matchedTok(keep[atom.k]) * D + atom.s)) { ok = false; break; }
          p[a->second] = b->second;
        }
        if (!ok) continue;
        std::vector<char> hit(n, 0); for (int v : p) hit[v] = 1;
        if (std::count(hit.begin(), hit.end(), 1) != n) continue;
        uniq.insert(p);
      }
    }
    Sym S{lo, hi, {}};
    std::vector<int> id(n); for (int i = 0; i < n; ++i) id[i] = i;
    S.perms.push_back(id);
    for (const auto& p : uniq) {   // (lexicographic, as torch.unique sorts; one moving a resolved atom)
      bool valid = false; for (int i = 0; i < n; ++i) if (p[i] != i && gm[lo + i] > 0) valid = true;
      if (valid) S.perms.push_back(p);
    }
    if (S.perms.size() > 1) syms.push_back(S);
  }
  R.residuesWithSymmetry = (int)syms.size();
  double sw = 0; for (double v : gm) sw += v;
  std::vector<V3> xo = xt; std::vector<double> go = gm;
  if (!syms.empty() && sw >= 3) {
    const Rigid T = kabsch(pd, xt, gm);
    for (const Sym& S : syms) {
      const int n = (int)(S.hi - S.lo);
      size_t pick = 0; double bestR = std::numeric_limits<double>::infinity();
      for (size_t q = 0; q < S.perms.size(); ++q) {
        double s = 0, c = 0;
        for (int i = 0; i < n; ++i) {
          const size_t j = S.lo + S.perms[q][i];
          if (!(gm[j] > 0)) continue;
          s += d2(applyRigid(T, pd[S.lo + i]), xt[j]) * gm[j]; c += gm[j];
        }
        const double r = std::sqrt(s / c + 1e-8);
        if (r < bestR) { bestR = r; pick = q; }
      }
      if (pick > 0) ++R.residuesPermuted;
      for (int i = 0; i < n; ++i) { const size_t j = S.lo + S.perms[pick][i]; xo[S.lo + i] = xt[j]; go[S.lo + i] = gm[j]; }
    }
  }
  xtOut.assign((size_t)m * D * 3, 0); gmOut.assign((size_t)m * D, 0);
  for (size_t i = 0; i < A; ++i) {
    const size_t o = (size_t)atoms[i].k * D + atoms[i].s;
    for (int q = 0; q < 3; ++q) xtOut[o * 3 + q] = xo[i][q];
    gmOut[o] = go[i];
  }
  // ---- the report
  std::string& s = R.text;
  if (!R.symmetric) s = "chains: no symmetric copies";
  else if (R.failed) s = "chains: no anchor or candidate, the truth as cropped";
  else {
    s = "chains: anchor " + std::to_string(R.anchorPred) + " of " + std::to_string(R.anchorCandidates.size());
    for (auto& [a, g] : R.match) if (a != g) s += " " + std::to_string(a) + "->" + std::to_string(g);
    if (R.reverted) s += " (reverted: aligned RMSD " + std::to_string(R.permutedRmsd) + " not below " + std::to_string(R.unpermutedRmsd) + ")";
    else if (!R.permuted) s += " (the identity)";
  }
  s += "; atoms: " + std::to_string(R.residuesPermuted) + " of " + std::to_string(R.residuesWithSymmetry) + " symmetric components renamed";
  if (reportText) *reportText = s;
  return R;
}

// the trainer's form: random.choice from the step's generator
inline Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                           std::vector<double>& xtOut, std::vector<double>& gmOut, std::mt19937_64& gen, bool spatial,
                           std::string* reportText = nullptr) {
  return permuteTruth(P, keep, xp, xtOut, gmOut, [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(gen); },
                      spatial, reportText);
}

}  // namespace pxperm
