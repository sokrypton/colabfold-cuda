// Protenix's own where its losses are not OpenFold3's: the bond loss over the structure's covalent ligand-polymer
// bonds, and the PAE loss over its token frames.
//
// The bonds: make_of3_example.py's bonds.txt, one line a bond, `chain residue name chain residue name` in the truth
// file's keys (the job's chain, residueIndex and the atom's own name) - the entry's struct_conn covalent bonds
// (covale*, disulf, modres; no metalc) between a ligand that is not an ion and a polymer, the asymmetric ones gone
// (protenix/data/utils.py get_ligand_polymer_bond_mask, filter.py remove_asymmetric_polymer_ligand_bonds). Resolved
// to atom slots of the featurised layout; a bond that names no slot refuses. Optional "#perm " lines in the same
// keys constrain symmetry only. Older readers skip them, and ordinary rows still serve both purposes.
//
// The loss (protenix/model/loss.py BondLoss.sparse_forward): per sample the mean, over the bonds whose two atoms are
// resolved, of (|x_i - x_j| - |x^_i - x^_j|)^2, weighted by the noise level's (t^2 + sd^2) / (t sd)^2; no bond, 0.
// ProtenixLoss weighs it alpha_diffusion * alpha_bond (4 x 1 in its fine-tuning stages 1 and 2) and means the samples.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include "of3loss.h"

namespace px {

using Bonds = std::vector<std::array<int, 2>>;   // (atom slot, atom slot): token * dense + slot

// names: the batch's refAtomNameChars (four chars a slot, 32 subtracted, 0 none); exists: predDenseAtomMask
template <class F, class I>
inline Bonds resolve(const std::string& path, int n, int dense, const F* exists, const I* names, const I* asym, const I* ri,
                     Bonds* permutation = nullptr) {
  std::map<std::tuple<int, int, std::string>, int> slot;
  for (int t = 0; t < n; ++t)
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * dense + k;
      if (!(exists[i] > 0)) continue;
      std::string nm; for (int q = 0; q < 4; ++q) { const int ch = (int)names[i * 4 + q]; if (ch > 0) nm += (char)(ch + 32); }
      slot[{(int)asym[t], (int)ri[t], nm}] = (int)i;
    }
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  Bonds out;
  if (permutation) permutation->clear();
  for (std::string line; std::getline(f, line);) {
    std::istringstream ls(line);
    ls >> std::ws;
    const bool permOnly = ls.peek() == '#';
    if (permOnly) {
      std::string tag;
      if (!permutation || !(ls >> tag) || tag != "#perm") continue;
    }
    int c1, r1, c2, r2; std::string a1, a2;
    if (!(ls >> c1 >> r1 >> a1 >> c2 >> r2 >> a2)) {
      if (!permOnly) continue;
      fprintf(stderr, "%s: malformed permutation bond: %s\n", path.c_str(), line.c_str());
      exit(1);
    }
    const auto p = slot.find({c1, r1, a1}), q = slot.find({c2, r2, a2});
    if (p == slot.end() || q == slot.end()) {
      fprintf(stderr, "%s: the bond %d %d %s - %d %d %s names an atom the featurised input does not have\n", path.c_str(), c1, r1,
              a1.c_str(), c2, r2, a2.c_str());
      exit(1);
    }
    if (permutation) permutation->push_back({p->second, q->second});
    if (!permOnly) out.push_back({p->second, q->second});
  }
  return out;
}

// a crop's: the bonds whose two tokens it keeps, at their new places
inline Bonds subset(const Bonds& b, int n, int dense, const std::vector<int>& keep) {
  std::vector<int> at(n, -1);
  for (size_t a = 0; a < keep.size(); ++a) at[keep[a]] = (int)a;
  Bonds out;
  for (const auto& p : b) {
    const int ti = p[0] / dense, tj = p[1] / dense;
    if (at[ti] < 0 || at[tj] < 0) continue;
    out.push_back({at[ti] * dense + p[0] % dense, at[tj] * dense + p[1] % dense});
  }
  return out;
}

struct Value { double mean = 0, weighted = 0; };   // (the mean squared error, and it times the noise weight)

// x the prediction, xt the truth, gm the resolved mask, [atoms * 3] / [atoms]; dx += scale * d(weighted)/dx
inline Value loss(const Bonds& b, const std::vector<double>& x, const std::vector<double>& xt, const std::vector<double>& gm,
                  double t, double sd, double scale, std::vector<double>* dx) {
  Value v;
  int live = 0;
  for (const auto& p : b) live += gm[p[0]] > 0 && gm[p[1]] > 0;
  if (!live) return v;
  const double wt = (t * t + sd * sd) / ((t * sd) * (t * sd));
  for (const auto& p : b) {
    const int i = p[0], j = p[1];
    if (!(gm[i] > 0 && gm[j] > 0)) continue;
    double d[3], dp = 0, dt = 0;
    for (int q = 0; q < 3; ++q) {
      d[q] = x[i * 3 + q] - x[j * 3 + q]; dp += d[q] * d[q];
      const double e = xt[i * 3 + q] - xt[j * 3 + q]; dt += e * e;
    }
    dp = sqrt(dp); dt = sqrt(dt);
    const double e = dp - dt;
    v.mean += e * e / live;
    if (dx && dp > 0)
      for (int q = 0; q < 3; ++q) {
        const double g = scale * wt * 2 * e / live * d[q] / dp;
        (*dx)[i * 3 + q] += g; (*dx)[j * 3 + q] -= g;
      }
  }
  v.weighted = wt * v.mean;
  return v;
}

// ---- the PAE (loss.py PAELoss, its frames featurizer.py get_token_frame): each token's frame FIXED by the input - a
// standard residue's (N, CA, C) or (C1', C3', C4'); an atomised token's its atom with the two nearest of its residue's
// or component's atoms (one reference space) in the reference conformer, none under three atoms, a masked one or an
// angle within 25 degrees of a line - the same three atoms in the prediction and the truth (OpenFold3 chooses an
// atomised token's per structure, and orders a nucleotide's C3', C1', C4'). A pair (frame i, token j) counts when the
// truth's three frame atoms and j's centre atom (CA, C1', the atomised token's own) are resolved; its bin the number of
// squared boundaries linspace(0, 32, 65)^2 the squared error exceeds, clamped to 1..64, less one
struct Frames { std::vector<std::array<int, 3>> f; std::vector<char> has; std::vector<int> centre; };
inline Frames frames(const of3::Layout& L, const int* names, const float* refPos, const float* refMask, const int* uid) {
  const int n = L.n, D = L.dense;
  Frames F; F.f.assign(n, {-1, -1, -1}); F.has.assign(n, 0); F.centre.assign(n, -1);
  std::map<int, std::vector<int>> space;
  for (size_t i = 0; i < L.atoms(); ++i) if (L.exists[i]) space[uid[i]].push_back((int)i);
  for (int t = 0; t < n; ++t) {
    if (!L.atomized[t]) {
      auto slot = [&](const char* want) {
        for (int k = 0; k < D; ++k) {
          const size_t i = (size_t)t * D + k;
          if (!L.exists[i]) continue;
          std::string nm; for (int q = 0; q < 4; ++q) { const int ch = names[i * 4 + q]; if (ch > 0) nm += (char)(ch + 32); }
          if (nm == want) return (int)i;
        }
        return -1;
      };
      const bool prot = L.protein[t];
      F.centre[t] = slot(prot ? "CA" : "C1'");
      const std::array<int, 3> fr = prot ? std::array<int, 3>{slot("N"), slot("CA"), slot("C")} : std::array<int, 3>{slot("C1'"), slot("C3'"), slot("C4'")};
      if (fr[0] >= 0 && fr[1] >= 0 && fr[2] >= 0) { F.f[t] = fr; F.has[t] = 1; }
      continue;
    }
    const int b = L.start[t]; F.centre[t] = b;
    if (b < 0) continue;
    const auto& g = space[uid[b]];
    F.f[t] = {-1, b, -1};
    // Keep NaNs out of the distance ordering. A finite masked neighbour still vetoes the frame below.
    auto finitePos = [&](size_t i) {
      const float* p = refPos + i * 3;
      return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
    };
    if (g.size() < 3 || !finitePos(b)) continue;
    // (the KD-tree's three nearest to b's reference position: b itself first)
    std::vector<std::pair<double, int>> d;
    for (int i : g) {
      if (!finitePos(i)) continue;
      double s2 = 0;
      for (int q = 0; q < 3; ++q) { const double e = (double)refPos[i * 3 + q] - refPos[b * 3 + q]; s2 += e * e; }
      d.push_back({s2, i});
    }
    if (d.size() < 3) continue;
    std::partial_sort(d.begin(), d.begin() + 3, d.end());
    const std::array<int, 3> fr = {d[1].second, b, d[2].second};
    F.f[t] = fr;
    if (!(refMask[fr[0]] > 0 && refMask[fr[1]] > 0 && refMask[fr[2]] > 0)) continue;
    double u[3], v[3], uu = 0, vv = 0, uv = 0;
    for (int q = 0; q < 3; ++q) {
      u[q] = (double)refPos[fr[1] * 3 + q] - refPos[fr[0] * 3 + q]; v[q] = (double)refPos[fr[2] * 3 + q] - refPos[fr[1] * 3 + q];
      uu += u[q] * u[q]; vv += v[q] * v[q]; uv += u[q] * v[q];
    }
    if (std::sqrt(uu) < 1e-8 || std::sqrt(vv) < 1e-8) continue;   // (np.isclose(norm, 0))
    const double th = std::acos(std::max(-1.0, std::min(1.0, uv / (std::sqrt(uu) * std::sqrt(vv))))) * 180 / M_PI;
    if (th <= 25 || th >= 155) continue;
    F.has[t] = 1;
  }
  return F;
}

// logits [n * n * K], i the frame token; g += scale * d(loss)/d(logits)
template <class R> inline double paeLoss(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (n <= 0 || K <= 0 || !logits) return 0.0;
  auto finiteXYZ = [](const std::vector<double>& xyz, size_t atom) {
    if (atom >= xyz.size() / 3) return false;
    const size_t i = atom * 3;
    return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
  };
  auto usable = [&](int atom) {
    return atom >= 0 && (size_t)atom < gm.size() && gm[(size_t)atom] > 0 &&
           finiteXYZ(xt, (size_t)atom) && finiteXYZ(x, (size_t)atom);
  };
  std::vector<char> fi(n, 0), tj(n, 0);
  // Exclude unusable frames and targets before counting pairs. A NaN error would land in bin zero.
  for (int t = 0; t < n; ++t) {
    fi[t] = (size_t)t < F.has.size() && (size_t)t < F.f.size() && F.has[t] &&
            usable(F.f[t][0]) && usable(F.f[t][1]) && usable(F.f[t][2]);
    tj[t] = (size_t)t < F.centre.size() && usable(F.centre[t]);
  }
  double cnt = 0;
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += fi[i] && tj[j];
  const double den = 1e-6 + cnt;
  std::vector<double> bound2(K + 1);
  for (int k = 0; k <= K; ++k) { const double b = 32.0 * k / K; bound2[k] = b * b; }
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    if (!fi[i]) continue;
    for (int j = 0; j < n; ++j) {
      if (!tj[j]) continue;
      double a[3], b[3];
      of3::inFrame(x, F.f[i], &x[(size_t)F.centre[j] * 3], a); of3::inFrame(xt, F.f[i], &xt[(size_t)F.centre[j] * 3], b);
      const double e2 = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
      int bin = 0; for (int k = 0; k <= K; ++k) bin += e2 > bound2[k];
      bin = std::min(std::max(bin, 1), K) - 1;
      const size_t ij = (size_t)i * n + j;
      sum += of3::crossEntropy(logits + ij * K, K, bin, scale / den, g ? g + ij * K : nullptr);
    }
  }
  return sum / den;
}

}  // namespace px
