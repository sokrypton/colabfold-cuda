// RoseTTAFold3's own where its losses are not OpenFold3's (RosettaCommons foundry, models/rf3/src/rf3/loss/):
//   distogram     af3_losses.py distogram_loss: 65 classes, a distance's the number of boundaries linspace(2, 22, 64)
//                 below it (torch.bucketize), over the representative atoms (CB, CA for glycine, C4 / C2, an atomised
//                 token's own - AF3's) both resolved, the cross entropy summed over the mask and divided by its sum
//                 + 1e-4. OpenFold3 bins by the nearest of 64 centres over 2-22.
//   smooth LDDT   in of3loss.h behind DiffusionWeights::rf3Lddt / of3dev::lddtPair (a token's own pairs out, the
//                 lower token's type for the cutoff, |d - d^ + 1e-6|); the mse is OpenFold3's as it stands (aligned
//                 with the type weights, over the resolved count), as is w(sigma) and the x4
// Held to RF3's own functions by rf3_loss_reference.py on test-rf3loss's case.
#pragma once
#include <array>
#include <cmath>
#include <algorithm>
#include <limits>
#include <map>
#include <string>
#include "of3loss.h"

namespace rf3 {

template <class R> inline double distogramLoss(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                               const R* logits, int K, double scale, double* g) {
  if (K != 65) { fprintf(stderr, "rf3::distogramLoss: RF3's head has 65 bins, this one %d\n", K); exit(1); }
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  double cnt = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) cnt += ok[i] && ok[j];
  const double den = cnt + 1e-4;
  double sum = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) {
    if (!ok[i] || !ok[j]) continue;
    double d2 = 0; for (int p = 0; p < 3; ++p) { const double e = xt[ri[i] * 3 + p] - xt[ri[j] * 3 + p]; d2 += e * e; }
    const double d = std::sqrt(d2);
    int bin = 0; for (int k = 0; k < 64; ++k) bin += 2.0 + 20.0 * k / 63 < d;
    const size_t ij = (size_t)i * L.n + j;
    sum += of3::crossEntropy(logits + ij * K, K, bin, scale / den, g ? g + ij * K : nullptr);
  }
  return sum / den;
}

// the start the noise is added to (atomworks' featurize_unresolved_residues.py, RF3's pipeline): an unresolved atom of
// a polymer token placed on its token's representative atom - its centre atom (CA, C1') where that is unresolved too;
// then every atom of a token with none resolved on the representative of its chain's nearest resolved token in
// sequence, a tie to the left; a chain with none resolved at 0, as the NaN it had. The resolved atoms are the truth.
inline std::vector<double> noiseStart(const of3::Layout& L, const std::vector<int>& asym, const std::vector<double>& xt,
                                      const std::vector<double>& gm) {
  const size_t A = L.atoms();
  std::vector<double> rf3Start;
  const double NaN = std::nan("");
  rf3Start.assign(A * 3, NaN);
  for (size_t i = 0; i < A; ++i) if (gm[i] > 0) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = xt[i * 3 + q];
  for (int t = 0; t < L.n; ++t) {
    if (L.atomized[t]) continue;
    bool any = false;
    for (int k = 0; k < L.dense; ++k) { const size_t i = (size_t)t * L.dense + k; any = any || (L.exists[i] && !(gm[i] > 0)); }
    if (!any) continue;
    const int rep = L.rep[t], cen = L.lddtRep[t];
    const int at = rep >= 0 && gm[rep] > 0 ? rep : cen;
    for (int k = 0; k < L.dense; ++k) {
      const size_t i = (size_t)t * L.dense + k;
      if (L.exists[i] && !(gm[i] > 0)) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = at >= 0 ? rf3Start[(size_t)at * 3 + q] : NaN;
    }
  }
  std::map<int, std::vector<int>> chains;
  for (int t = 0; t < L.n; ++t) chains[asym[t]].push_back(t);
  for (auto& [c, toks] : chains) {
    std::vector<char> res(toks.size(), 0);
    for (size_t u = 0; u < toks.size(); ++u)
      for (int k = 0; k < L.dense; ++k) { const size_t i = (size_t)toks[u] * L.dense + k; res[u] = res[u] || (L.exists[i] && gm[i] > 0); }
    std::vector<size_t> yes; for (size_t u = 0; u < toks.size(); ++u) if (res[u]) yes.push_back(u);
    if (yes.size() == toks.size() || yes.empty()) continue;
    for (size_t u = 0; u < toks.size(); ++u) {
      if (res[u]) continue;
      size_t best = yes[0];
      for (size_t y : yes) if ((y > u ? y - u : u - y) < (best > u ? best - u : u - best)) best = y;
      const int src = L.rep[toks[best]];
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)toks[u] * L.dense + k;
        if (L.exists[i]) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = src >= 0 ? rf3Start[(size_t)src * 3 + q] : NaN;
      }
    }
  }
  for (double& v : rf3Start) if (std::isnan(v)) v = 0;
  return rf3Start;
}

// ---- the confidence losses (af3_confidence_loss.py ConfidenceLoss, its config confidence_loss.yaml: each weight 1,
// pLDDT 50 bins to 1, PAE and PDE 64 bins to 32, resolved 2), on one rollout sample - RF3 pools its D samples' sums
// over their counts, which is each sample's mean averaged while the counts agree (the truth's masks: the same every
// sample), and divides the resolved term by D once more, which is each sample's mean averaged too. bin_values:
// torch.bucketize(v, linspace(w, max - w, n - 1), right=True), w = max / n - the boundaries at or below v
// (pLDDT's in float32, as RF3 computes it - its lDDT a fraction of quarter-counts that lands on its bins' edges, so the
// float rounding decides the bin: torch.linspace's float32 edges exactly - the step in float, (end - start) / (n - 1),
// each edge start + step k (end - step (n - 1 - k) past halfway) in double, then float; all 49 of torch's reproduced)
inline int binOfF(float v, double maxValue, int n) {
  if (n <= 1) return 0;
  const double w = maxValue / n;
  const float a = (float)w, b = (float)(maxValue - w);
  if (n == 2) return a <= v ? 1 : 0;
  const int m = n - 1;
  const float step = (b - a) / (float)(m - 1);
  int bin = 0;
  for (int k = 0; k < m; ++k) {
    const float e = k < m / 2 ? (float)((double)a + (double)step * k) : (float)((double)b - (double)step * (m - 1 - k));
    bin += e <= v;
  }
  return bin;
}
inline int binOf(double v, double maxValue, int n) {
  if (n <= 1) return 0;
  const double w = maxValue / n;
  if (n == 2) return w <= v ? 1 : 0;
  int b = 0; for (int k = 0; k < n - 1; ++k) b += w + (maxValue - 2 * w) * k / (n - 2) <= v;
  return b;
}

namespace detail {
inline bool finiteXYZ(const std::vector<double>& xyz, size_t atom) {
  if (atom >= xyz.size() / 3) return false;
  const size_t i = atom * 3;
  return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
}
inline bool resolvedXYZ(int atom, const std::vector<double>& gm, const std::vector<double>& xt) {
  return atom >= 0 && (size_t)atom < gm.size() && gm[atom] > 0 && finiteXYZ(xt, atom);
}
}  // namespace detail

// RF3's crop cap (atomworks crop.py resize_crop_info_if_too_many_atoms, max_atoms_in_crop 5000), after either crop and
// with none: past maxAtoms atoms, the tokens nearest the crop's centre atom - a spatial crop's (its centre token's centre
// atom), else the mean of the kept tokens' centres - while their atoms fit. A token's centre its centre atom (CA, C1',
// an atomised token's own); an unresolved one's distance is NaN, which numpy's argsort puts last in an order of its own
// (unstable, by size and platform): here last in crop order - and so, a mean taken over one, every token in crop order.
// keep ascending; atomsIn (optional) the crop's atoms before
inline std::vector<int> capAtoms(const of3::Layout& L, const std::vector<int>& keep, int centre, const std::vector<double>& xt,
                                 const std::vector<double>& gm, int maxAtoms, int* atomsIn = nullptr) {
  const int D = L.dense;
  auto count = [&](int t) { int k = 0; for (int q = 0; q < D; ++q) k += L.exists[(size_t)t * D + q]; return k; };
  int atoms = 0; for (int t : keep) atoms += count(t);
  if (atomsIn) *atomsIn = atoms;
  if (atoms <= maxAtoms) return keep;
  auto cAtom = [&](int t) { return L.atomized[t] ? L.start[t] : L.lddtRep[t]; };
  // Keep missing and non-finite centres on the unresolved path. NaN is not a valid sort key.
  auto resolved = [&](int t) { return detail::resolvedXYZ(cAtom(t), gm, xt); };
  double c[3] = {0, 0, 0}; bool cOk = true;
  if (centre >= 0) {
    if (centre >= L.n || !resolved(centre)) cOk = false;
    else for (int q = 0; q < 3; ++q) c[q] = xt[(size_t)cAtom(centre) * 3 + q];
  }
  else for (int t : keep) { if (!resolved(t)) { cOk = false; break; } for (int q = 0; q < 3; ++q) c[q] += xt[(size_t)cAtom(t) * 3 + q] / keep.size(); }
  std::vector<std::pair<double, size_t>> by;
  for (size_t k = 0; k < keep.size(); ++k) {
    double d = std::numeric_limits<double>::infinity();
    if (cOk && resolved(keep[k])) {
      const size_t i = (size_t)cAtom(keep[k]) * 3;
      const double dx = xt[i] - c[0], dy = xt[i + 1] - c[1], dz = xt[i + 2] - c[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      // Keep the usual rounding, but avoid false ties with zero or infinity when squaring loses range.
      d = std::isnormal(d2) ? std::sqrt(d2) : std::hypot(std::hypot(dx, dy), dz);
    }
    by.push_back({d, k});
  }
  std::stable_sort(by.begin(), by.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<char> in(keep.size(), 0); int used = 0;
  for (const auto& [d, k] : by) {
    const int na = count(keep[k]);
    if (used + na > maxAtoms) break;
    used += na; in[k] = 1;
  }
  std::vector<int> out; for (size_t k = 0; k < keep.size(); ++k) if (in[k]) out.push_back(keep[k]);
  return out;
}

// RF2AA's atom frames (atomworks atom_frames.py AddAtomFrames / get_rf2aa_atom_frames), for the atomised tokens: each
// chain's atomised tokens one molecule, its graph their token bonds, nodes and edges in token order; every path of
// three bonded atoms, each oriented first < last, made unique by a Python set - and the set's order is the tie-break
// among equal priorities (sorted() is stable over it), so CPython 3.12's is reproduced here: the tuple's xxHash-style
// hash and the set's open-addressed table (LINEAR_PROBES 9, PERTURB_SHIFT 5, resized at fill*5 >= mask*3 to used*4).
// An atom's frame the first by its two other atoms' element priorities (sorted, FRAME_PRIORITY_TO_ATOM, ATM for an
// element RF2AA does not code) among the paths through it as their centre, else among those it ends; none when it is
// in none. Returns (token, a, b, c) - the tokens of the frame's atoms - for each framed atomised token. Held to
// atomworks' own function (rf3_frames.py) by test-of3loss --frames=.
namespace py312 {
inline uint64_t tupleHash(const std::array<int, 3>& t) {
  const uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P5 = 2870177450012600261ull;
  uint64_t acc = P5;
  for (int v : t) {
    uint64_t lane = (uint64_t)(int64_t)(v == -1 ? -2 : v);
    acc += lane * P2; acc = (acc << 31) | (acc >> 33); acc *= P1;
  }
  acc += (uint64_t)3 ^ (P5 ^ 3527539ull);
  if (acc == ~0ull) return 1546275796ull;
  return acc;
}
// set(list): the distinct items in the set's iteration order
inline std::vector<std::array<int, 3>> setOrder(const std::vector<std::array<int, 3>>& items) {
  struct E { bool used = false; uint64_t h = 0; std::array<int, 3> k{}; };
  std::vector<E> table(8); size_t fill = 0;
  auto insertClean = [](std::vector<E>& tb, const E& e) {
    const size_t mask = tb.size() - 1; size_t perturb = e.h, i = e.h & mask;
    while (true) {
      if (!tb[i].used) { tb[i] = e; return; }
      if (i + 9 <= mask) for (size_t j = 1; j <= 9; ++j) if (!tb[i + j].used) { tb[i + j] = e; return; }
      perturb >>= 5; i = (i * 5 + 1 + perturb) & mask;
    }
  };
  for (const auto& k : items) {
    const uint64_t h = tupleHash(k);
    const size_t mask = table.size() - 1; size_t perturb = h, i = h & mask;
    bool present = false, placed = false;
    while (!present && !placed) {
      const size_t probes = i + 9 <= mask ? 9 : 0;
      for (size_t j = 0; j <= probes; ++j) {
        E& e = table[i + j];
        if (!e.used) { e.used = true; e.h = h; e.k = k; placed = true; break; }
        if (e.h == h && e.k == k) { present = true; break; }
      }
      if (present || placed) break;
      perturb >>= 5; i = (i * 5 + 1 + perturb) & mask;
    }
    if (present) continue;
    if (++fill * 5 < mask * 3) continue;
    size_t size = 8; while (size <= fill * 4) size <<= 1;
    std::vector<E> nt(size);
    for (const auto& e : table) if (e.used) insertClean(nt, e);
    table.swap(nt);
  }
  std::vector<std::array<int, 3>> out;
  for (const auto& e : table) if (e.used) out.push_back(e.k);
  return out;
}
}  // namespace py312

// the element's frame priority (z the atomic number, the input's refElement)
inline int framePriority(int z) {
  static const char* SYM[] = {"H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc",
    "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr",
    "Ra", "Ac", "Th", "Pa", "U"};
  static const std::vector<std::string> PRIORITY = {"F", "Cl", "Br", "I", "O", "S", "Se", "Te", "N", "P", "As", "Sb", "C", "Si", "Sn",
    "Pb", "B", "Al", "Zn", "Hg", "Cu", "Au", "Ni", "Pd", "Pt", "Co", "Rh", "Ir", "Pr", "Fe", "Ru", "Os", "Mn", "Re", "Cr", "Mo", "W", "V",
    "U", "Tb", "Y", "Be", "Mg", "Ca", "Li", "K", "ATM"};
  const std::string s = z >= 1 && z <= 92 ? SYM[z - 1] : "ATM";
  for (size_t k = 0; k < PRIORITY.size(); ++k) if (PRIORITY[k] == s) return (int)k;
  return (int)PRIORITY.size() - 1;
}

// tokens' atomised flags (a ligand's or a modified residue's: one atom a token), asym, element, bond matrix [n * n]
inline std::vector<std::array<int, 4>> atomFrames(int n, int dense, const float* predMask, const int* element, const int* asym,
                                                  const int* isLigand, const int* isMod, const float* bonds) {
  std::vector<std::array<int, 4>> out;
  std::vector<int> chains;
  for (int t = 0; t < n; ++t) if (isLigand[t] || isMod[t]) chains.push_back(asym[t]);
  std::sort(chains.begin(), chains.end()); chains.erase(std::unique(chains.begin(), chains.end()), chains.end());
  for (int c : chains) {
    std::vector<int> toks; for (int t = 0; t < n; ++t) if (asym[t] == c && (isLigand[t] || isMod[t])) toks.push_back(t);
    const int m = (int)toks.size();
    std::vector<int> pri(m);
    for (int a = 0; a < m; ++a) {
      int live = -1, count = 0;
      for (int k = 0; k < dense; ++k) if (predMask[(size_t)toks[a] * dense + k] > 0) { live = k; ++count; }
      if (count != 1) { fprintf(stderr, "rf3::atomFrames: token %d, an atomised token of %d atoms\n", toks[a], count); exit(1); }
      pri[a] = framePriority(element[(size_t)toks[a] * dense + live]);
    }
    // (networkx: nodes in the order an edge first names them, each node's neighbours in edge order)
    std::vector<int> nodes; std::vector<std::vector<int>> adj(m); std::vector<char> seen(m, 0);
    for (int a = 0; a < m; ++a) for (int b = a + 1; b < m; ++b) {
      if (!bonds || !(bonds[(size_t)toks[a] * n + toks[b]] > 0)) continue;
      if (!seen[a]) { seen[a] = 1; nodes.push_back(a); }
      if (!seen[b]) { seen[b] = 1; nodes.push_back(b); }
      adj[a].push_back(b); adj[b].push_back(a);
    }
    std::vector<std::array<int, 3>> paths;
    for (int u : nodes) for (int v : adj[u]) for (int w : adj[v]) {
      if (w == u) continue;
      paths.push_back(u < w ? std::array<int, 3>{u, v, w} : std::array<int, 3>{w, v, u});
    }
    const auto frames = py312::setOrder(paths);
    for (int a = 0; a < m; ++a) {
      std::vector<std::array<int, 3>> with;
      for (const auto& f : frames) if (f[1] == a) with.push_back(f);
      if (with.empty()) for (const auto& f : frames) if (f[0] == a || f[1] == a || f[2] == a) with.push_back(f);
      if (with.empty()) continue;
      std::vector<std::vector<int>> key;
      for (const auto& f : with) {
        std::vector<int> p; for (int x : f) if (x != a) p.push_back(pri[x]);
        std::sort(p.begin(), p.end()); key.push_back(p);
      }
      std::vector<size_t> order(with.size()); for (size_t i = 0; i < order.size(); ++i) order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return key[x] < key[y]; });
      const auto& f = with[order[0]];
      out.push_back({toks[a], toks[f[0]], toks[f[1]], toks[f[2]]});
    }
  }
  return out;
}

// each token's frame (atom_frames.py AddPolymerFrameIndices / AddAtomFrames, frames.py get_frames): three atom slots
// - (N, CA, C), (O4', C1', C2'), or an atomised token's chosen bonded triple (has false where it has none) - and the
// atom every frame expresses (CA, C1', the atomised token's own: the faux atom-36's slot 1)
struct Frames { std::vector<std::array<int, 3>> f; std::vector<char> has; std::vector<int> ca; };

// a cropped example's frames: a polymer token's by atom name ((N, CA, C), (O4', C1', C2')), an atomised token's from
// rf3_frames.py's (token a b c, the crop's token indices - each token's one atom), none otherwise
inline Frames frames(const of3::Layout& L, const int* names, const std::vector<std::array<int, 4>>& lig) {
  const int n = L.n, D = L.dense;
  Frames F; F.f.assign(n, {-1, -1, -1}); F.has.assign(n, 0); F.ca.assign(n, -1);
  for (int t = 0; t < n; ++t) {
    if (L.atomized[t]) { F.ca[t] = L.start[t]; continue; }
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
    F.ca[t] = slot(prot ? "CA" : "C1'");
    const std::array<int, 3> fr = prot ? std::array<int, 3>{slot("N"), slot("CA"), slot("C")} : std::array<int, 3>{slot("O4'"), slot("C1'"), slot("C2'")};
    if (fr[0] >= 0 && fr[1] >= 0 && fr[2] >= 0) { F.f[t] = fr; F.has[t] = 1; }
  }
  for (const auto& q : lig) {
    if (q[0] < 0 || q[0] >= n || q[1] < 0 || q[1] >= n || q[2] < 0 || q[2] >= n || q[3] < 0 || q[3] >= n) continue;
    const std::array<int, 3> fr = {L.start[q[1]], L.start[q[2]], L.start[q[3]]};
    if (fr[0] >= 0 && fr[1] >= 0 && fr[2] >= 0) { F.f[q[0]] = fr; F.has[q[0]] = 1; }
  }
  return F;
}

// pLDDT: logits [atoms * 50] (by headRow); per atom l, its lDDT over the resolved atoms m of other tokens within 15 A
// in the truth (every type: no 30 A case), thresholds 0.5 / 1 / 2 / 4 as hard steps; over the resolved atoms
template <class R> inline double plddtLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                           const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const size_t A = L.atoms();
  std::vector<size_t> live; for (size_t i = 0; i < A; ++i) if (L.exists[i] && gm[i] > 0) live.push_back(i);
  const double den = (double)live.size() + 1e-6;
  return of3::rowsInParallel(live.size(), [&](size_t a0, size_t a1) {
    double part = 0;
    for (size_t a = a0; a < a1; ++a) {
      const size_t l = live[a];
      double num = 0, cnt = 0;
      // (in float32 throughout, as RF3 runs it - its cdist and its thresholds - since its quarter-count fractions sit on
      // the bins' edges and a distance's last bit can move an atom a bin: 1 atom of 672 did on the kitchen sink in double)
      for (size_t m : live) {
        if (l / L.dense == m / L.dense) continue;
        float g2 = 0, p2 = 0;
        for (int q = 0; q < 3; ++q) {
          const float e = (float)xt[l * 3 + q] - (float)xt[m * 3 + q], f = (float)x[l * 3 + q] - (float)x[m * 3 + q];
          g2 += e * e; p2 += f * f;
        }
        const float dg = std::sqrt(g2);
        if (!(dg < 15.0f)) continue;
        const float del = std::fabs(dg - std::sqrt(p2));
        num += 0.25 * ((del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f)); cnt += 1;
      }
      const int bin = binOfF((float)num / ((float)cnt + 1e-6f), 1.0, K);
      part += of3::crossEntropy(logits + L.headRow(l) * K, K, bin, scale / den, g ? g + L.headRow(l) * K : nullptr);
    }
    return part;
  }) / den;
}
// experimentally resolved: logits [atoms * 2] over every real atom
template <class R> inline double resolvedLoss(const of3::Layout& L, const std::vector<double>& gm, const R* logits, double scale, double* g) {
  double cnt = 0; for (size_t i = 0; i < L.atoms(); ++i) cnt += L.exists[i];
  const double den = cnt + 1e-6;
  double sum = 0;
  for (size_t i = 0; i < L.atoms(); ++i)
    if (L.exists[i]) sum += of3::crossEntropy(logits + L.headRow(i) * 2, 2, gm[i] > 0, scale / den, g ? g + L.headRow(i) * 2 : nullptr);
  return sum / den;
}
// PDE: logits [n * n * K] over the representative atoms both resolved, the diagonal too
template <class R> inline double pdeLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  double cnt = 0; for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) cnt += ok[i] && ok[j];
  const double den = cnt + 1e-6;
  double sum = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) {
    if (!ok[i] || !ok[j]) continue;
    double g2 = 0, p2 = 0;
    for (int q = 0; q < 3; ++q) { const double e = xt[ri[i] * 3 + q] - xt[ri[j] * 3 + q], f = x[ri[i] * 3 + q] - x[ri[j] * 3 + q]; g2 += e * e; p2 += f * f; }
    const size_t ij = (size_t)i * L.n + j;
    sum += of3::crossEntropy(logits + ij * K, K, binOf(std::fabs(std::sqrt(g2) - std::sqrt(p2)), 32.0, K), scale / den, g ? g + ij * K : nullptr);
  }
  return sum / den;
}
// frames.py rigid_from_3_points (RF2's: Gram-Schmidt on C - CA and N - CA, then a turn about e3 that puts the N-CA-C
// angle at its ideal, cos -0.3616 - the protein's, for every frame, as the PAE calls it without is_na), eps 1e-4
inline void rigidFrom3(const double* N, const double* Ca, const double* C, double Rm[3][3]) {
  const double eps = 1e-4;
  double v1[3], v2[3], n1 = 0, n2 = 0;
  for (int q = 0; q < 3; ++q) { v1[q] = C[q] - Ca[q]; v2[q] = N[q] - Ca[q]; n1 += v1[q] * v1[q]; n2 += v2[q] * v2[q]; }
  n1 = std::sqrt(n1); n2 = std::sqrt(n2);
  double e1[3], u2[3], e2[3], e3[3], d = 0, nu = 0;
  for (int q = 0; q < 3; ++q) e1[q] = v1[q] / (n1 + eps);
  for (int q = 0; q < 3; ++q) d += e1[q] * v2[q];
  for (int q = 0; q < 3; ++q) { u2[q] = v2[q] - d * e1[q]; nu += u2[q] * u2[q]; }
  nu = std::sqrt(nu);
  for (int q = 0; q < 3; ++q) e2[q] = u2[q] / (nu + eps);
  e3[0] = e1[1] * e2[2] - e1[2] * e2[1]; e3[1] = e1[2] * e2[0] - e1[0] * e2[2]; e3[2] = e1[0] * e2[1] - e1[1] * e2[0];
  double cosref = 0; for (int q = 0; q < 3; ++q) cosref += e1[q] * v2[q] / (n2 + eps);
  const double costgt = -0.3616;
  const double cos2del = std::min(1.0, std::max(-1.0, cosref * costgt + std::sqrt((1 - cosref * cosref) * (1 - costgt * costgt) + eps)));
  const double cosdel = std::sqrt(0.5 * (1 + cos2del) + eps);
  const double sg = costgt - cosref > 0 ? 1.0 : costgt - cosref < 0 ? -1.0 : 0.0;
  const double sindel = sg * std::sqrt(1 - 0.5 * (1 + cos2del) + eps);
  const double B[3][3] = {{e1[0], e2[0], e3[0]}, {e1[1], e2[1], e3[1]}, {e1[2], e2[2], e3[2]}};
  const double P[3][3] = {{cosdel, -sindel, 0}, {sindel, cosdel, 0}, {0, 0, 1}};
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { Rm[i][k] = 0; for (int j = 0; j < 3; ++j) Rm[i][k] += B[i][j] * P[j][k]; }
}
// PAE: logits [n * n * K], i the frame token; token j's frame-slot-1 atom in frame i, R^T (x_j - x_mid), the error
// sqrt(|e|^2 + 1e-4) between the prediction's and the truth's; a pair counts where i's three frame atoms and j's atom
// are resolved
template <class R> inline double paeLoss(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  std::vector<char> fi(n, 0), tj(n, 0);
  // Exclude unusable frames and targets before counting pairs. A NaN error would land in bin zero.
  auto usable = [&](int a) { return detail::resolvedXYZ(a, gm, xt) && detail::finiteXYZ(x, a); };
  for (int t = 0; t < n; ++t) {
    fi[t] = F.has[t] && usable(F.f[t][0]) && usable(F.f[t][1]) && usable(F.f[t][2]);
    tj[t] = usable(F.ca[t]);
  }
  double cnt = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += fi[i] && tj[j];
  const double den = cnt + 1e-6;
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    if (!fi[i]) continue;
    double Rp[3][3], Rt[3][3];
    rigidFrom3(&x[(size_t)F.f[i][0] * 3], &x[(size_t)F.f[i][1] * 3], &x[(size_t)F.f[i][2] * 3], Rp);
    rigidFrom3(&xt[(size_t)F.f[i][0] * 3], &xt[(size_t)F.f[i][1] * 3], &xt[(size_t)F.f[i][2] * 3], Rt);
    const size_t o = (size_t)F.f[i][1] * 3;
    for (int j = 0; j < n; ++j) {
      if (!tj[j]) continue;
      const size_t c = (size_t)F.ca[j] * 3;
      double e2 = 0;
      for (int k = 0; k < 3; ++k) {
        double a = 0, b = 0;
        for (int q = 0; q < 3; ++q) { a += Rp[q][k] * (x[c + q] - x[o + q]); b += Rt[q][k] * (xt[c + q] - xt[o + q]); }
        e2 += (a - b) * (a - b);
      }
      const size_t ij = (size_t)i * n + j;
      sum += of3::crossEntropy(logits + ij * K, K, binOf(std::sqrt(e2 + 1e-4), 32.0, K), scale / den, g ? g + ij * K : nullptr);
    }
  }
  return sum / den;
}

}  // namespace rf3
