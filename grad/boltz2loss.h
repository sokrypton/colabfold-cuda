// Boltz-2's training losses (jwohlwend/boltz 2.2.1, boltz/model/loss: diffusionv2.py, distogramv2.py, confidencev2.py,
// bfactor.py; the atoms and frames they read from data/tokenize/boltz2.py and data/feature/featurizerv2.py), on the
// host in float64 as of3loss.h has OpenFold3's: each value and its gradient - into the denoised positions for the
// diffusion terms (the alignment and every target detached, as there), into the logits for the cross entropies. The
// layout is the trainer's dense one ([tokens][dense] slots, of3::Layout), and the weights are the checkpoint's
// training_args (diffusion 4, distogram 0.03, confidence 0.3, B-factor 0.001).
//
// Where Boltz-2 differs from OpenFold3 (of3loss.h), by function:
//   mse                 the truth weighted-rigid-aligned onto the prediction (weights 1 + 5 DNA/RNA + 10 NONPOLYMER),
//                       sum w |x - x_gt|^2 over the resolved atoms / (3 sum w + 1e-5) - a WEIGHTED mean, where
//                       OpenFold3 divides by the atom count; no bond term (add_bond_loss false)
//   smooth_lddt_loss    the same pairs and cutoffs; the predicted distance F.pairwise_distance's (1e-6 added to each
//                       difference), the count + 1e-5
//   distogram           63 edges linspace(2, 22) - bin = how many a distance exceeds - not 64 nearest centres; the
//                       diagonal out; the distogram atom (token_to_rep_atom: CB, CA for glycine, C4 a purine, C2 a
//                       pyrimidine, C1' an unknown base, a ligand's own atom, a modified residue's FIRST atom)
//   plddt (per token)   the token's distogram atom against the R set - the CENTRE atoms (CA, C1'; a modified residue's
//                       first) of resolved polymer tokens, no ligand - cutoff by the R atom's type (15, 30 nucleotide),
//                       l != m; floor(lddt * 50) bins, the lDDT in float32 as Boltz-2 has it; a token with no pair is out
//   pde                 |d - d_gt| of the distogram atoms, both resolved, the diagonal in; floor(e * 64 / 32) bins
//   pae                 Boltz's own frames: (N, CA, C) a standard protein residue, (C1', C3', C4') a nucleotide - its
//                       centre C3', not C1' - none for UNK or a modified amino acid (its "b" its first atom), a ligand
//                       atom (its nearest resolved same-chain atom, itself, the next) in chains of >= 3 atoms; the
//                       point is each token's frame centre b; valid where the truth's frame is resolved and both
//                       structures' are not collinear (|cos| < 0.9063, both arms > 0.01 A)
//   resolved (per token) its distogram atom resolved: class 0 resolved, 1 not - the opposite of OpenFold3's order
//   bfactor             64 bins a token on its distogram atom's B-factor, 63 edges linspace(0, 100), B > 1e-5 only
// Every confidence term is a mean over its own mask (+ 1e-7), and Boltz-2's confidence is the four summed
// (alpha_pae 1). The per-token heads are read and written at slot 0 of the port's per-slot logits: the bundle tiles
// Boltz-2's one token head across the 24 slots (af3-any-model converters/boltz2.py, put_tiled), so a slot's gradient
// is the head's, and train-of3 --source sums the slots back into Boltz-2's own tensor.
#pragma once
#include "of3loss.h"

namespace b2 {

using of3::crossEntropy;
using of3::rowsInParallel;

// the Boltz-2 token selections over of3::Layout (from the batch's slot names, aatype - AF3's alphabet, UNK 20, an
// unknown base 30 - and its modified flags)
struct Layout {
  const of3::Layout* L = nullptr;
  int n = 0, dense = 0;
  std::vector<int> rep, center;                 // [n]: the distogram atom and the centre atom, slots
  std::vector<char> polymer;                    // [n]: not NONPOLYMER (an R-set token, where its centre is resolved)
  std::vector<std::array<int, 3>> frame;        // [n]: a polymer token's (a, b, c); with no frame, its first atom x3
  std::vector<char> hasFrame;                   // [n]: the featuriser found one (a ligand's: per structure, below)
  std::vector<int> ligandChain;                 // [n]: a ligand token's chain in `chains` (>= 3 atoms), -1 none
  std::vector<std::vector<int>> chains;         // each such chain's atom slots, in order
  bool nucleotide(int t) const { return L->nucleotide(t); }
};

inline Layout makeLayout(const of3::Layout& L, const int* names, const int* aatype, const int* isModified) {
  Layout B; B.L = &L; B.n = L.n; B.dense = L.dense;
  const int n = L.n;
  B.rep.assign(n, -1); B.center.assign(n, -1); B.polymer.assign(n, 0); B.hasFrame.assign(n, 0);
  B.frame.assign(n, {-1, -1, -1}); B.ligandChain.assign(n, -1);
  std::vector<std::pair<int, std::vector<int>>> byAsym;   // ligand chains: asym -> atoms
  for (int t = 0; t < n; ++t) {
    const int first = L.start[t];
    auto slot = [&](const char* want) {
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)t * L.dense + k;
        if (!L.exists[i]) continue;
        std::string nm; for (int c = 0; c < 4; ++c) { int ch = names[i * 4 + c]; if (ch > 0) nm += (char)(ch + 32); }
        if (nm == want) return (int)i;
      }
      return -1;
    };
    B.frame[t] = {first, first, first};
    if (L.ligand[t]) {                                   // NONPOLYMER: tokenised by atom
      B.rep[t] = B.center[t] = first;
      size_t c = 0; while (c < byAsym.size() && byAsym[c].first != L.asym[t]) ++c;
      if (c == byAsym.size()) byAsym.push_back({L.asym[t], {}});
      if (first >= 0) byAsym[c].second.push_back(first);
      continue;
    }
    B.polymer[t] = 1;
    const bool modified = isModified && isModified[t] > 0;
    const int aa = aatype ? aatype[t] : -1;
    if (L.protein[t]) {
      if (modified) { B.rep[t] = B.center[t] = first; continue; }   // (atom_center = atom_disto = 0; res_type UNK: no frame)
      const int ca = slot("CA"), cb = slot("CB");
      B.center[t] = ca;
      B.rep[t] = aa == 7 ? ca : cb >= 0 ? cb : ca;      // (res_to_disto_atom: GLY CA, else CB)
      const int nn = slot("N"), cc = slot("C");
      if (aa != 20 && nn >= 0 && ca >= 0 && cc >= 0) { B.frame[t] = {nn, ca, cc}; B.hasFrame[t] = 1; }
    } else {
      const int c1 = slot("C1'"), c3 = slot("C3'"), c4p = slot("C4'");
      if (modified) B.rep[t] = B.center[t] = first;
      else {
        B.center[t] = c1;
        const bool purine = aa == 22 || aa == 23 || aa == 26 || aa == 27;   // (A G DA DG: C4; C U DC DT: C2; N: C1')
        B.rep[t] = aa == 30 ? c1 : purine ? slot("C4") : slot("C2");
      }
      if (c1 >= 0 && c3 >= 0 && c4p >= 0) { B.frame[t] = {c1, c3, c4p}; B.hasFrame[t] = 1; }
    }
  }
  for (auto& [asym, atoms] : byAsym) {
    if (atoms.size() < 3) continue;
    const int c = (int)B.chains.size();
    B.chains.push_back(atoms);
    for (int a : atoms) B.ligandChain[a / L.dense] = c;
  }
  return B;
}

inline double dist(const std::vector<double>& x, size_t a, size_t b) {     // torch.cdist's: no eps
  double d2 = 0; for (int p = 0; p < 3; ++p) { double e = x[a * 3 + p] - x[b * 3 + p]; d2 += e * e; } return std::sqrt(d2);
}

// ---------------------------------------------------------------- diffusion (AtomDiffusion.compute_loss)
struct Diffusion { double mse = 0, lddt = 0, total = 0; };
struct DiffusionWeights { double dna = 5, rna = 5, ligand = 10, sigmaData = 16, mse = 1; };   // (mse: 1, Boltz's; 0 for train-boltz2 --check-step)

// one diffusion sample: x the denoised positions, xt/gm the truth and its resolved mask, sigma its noise level;
// total = (sigma^2 + sd^2) / (sigma sd)^2 mse + (1 - smooth lddt), and dx += d total / d x * scale. `smoothLddt` (null:
// Boltz-2's own below) computes 1 - lddt and adds its scaled gradient - of3dev::SmoothLddt on the device, whose eps
// are OpenFold3's (test-boltz2loss says by how much that moves it)
inline Diffusion diffusionLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                               const std::vector<double>& gm, double sigma, const DiffusionWeights& W,
                               std::vector<double>* dx, double scale = 1,
                               const std::function<double(double, std::vector<double>*)>& smoothLddt = {}) {
  const of3::Layout& L = *B.L;
  Diffusion D;
  const size_t A = L.atoms();
  const double lw = (sigma * sigma + W.sigmaData * W.sigmaData) / ((sigma * W.sigmaData) * (sigma * W.sigmaData));
  std::vector<double> wa(A, 0);
  std::vector<size_t> live;
  double sw = 0;
  for (size_t i = 0; i < A; ++i) {
    if (!L.exists[i] || !(gm[i] > 0)) continue;
    const int tk = (int)(i / L.dense);
    wa[i] = 1 + W.dna * L.dna[tk] + W.rna * L.rna[tk] + W.ligand * L.ligand[tk];
    sw += wa[i];
    live.push_back(i);
  }
  {
    double R[3][3], tr[3];
    of3::weightedAlign(xt, x, wa, R, tr);
    const double den = 3 * sw + 1e-5;
    for (size_t i : live)
      for (int p = 0; p < 3; ++p) {
        double al = tr[p]; for (int c = 0; c < 3; ++c) al += R[p][c] * xt[i * 3 + c];
        const double e = x[i * 3 + p] - al;
        D.mse += wa[i] * e * e / den;
        if (dx) (*dx)[i * 3 + p] += scale * W.mse * lw * 2 * wa[i] * e / den;
      }
  }
  if (smoothLddt) D.lddt = smoothLddt(scale, dx);
  else {
    struct T { size_t l, m; double g, v[3], dp; };
    std::vector<T> terms;
    double num = 0, cnt = 0;
    for (size_t l : live) {
      const bool nuc = L.nucleotide((int)(l / L.dense));
      for (size_t m : live) {
        if (l == m) continue;
        const double dg = dist(xt, l, m);
        if (!(dg < (nuc ? 30 : 15))) continue;
        T t_{l, m, 0, {0, 0, 0}, 0};
        double d2 = 0;
        for (int p = 0; p < 3; ++p) { t_.v[p] = x[l * 3 + p] - x[m * 3 + p] + 1e-6; d2 += t_.v[p] * t_.v[p]; }
        t_.dp = std::sqrt(d2);
        const double del = std::fabs(dg - t_.dp);
        double e = 0, de = 0;
        for (double c : {0.5, 1.0, 2.0, 4.0}) { const double s = 1 / (1 + std::exp(-(c - del))); e += s / 4; de -= s * (1 - s) / 4; }
        num += e; cnt += 1;
        // Count the pair, but take the zero subgradient of the shifted norm or absolute error at zero.
        if (t_.dp == 0 || t_.dp == dg) continue;
        t_.g = de * (t_.dp > dg ? 1 : -1);    // d e / d dp
        terms.push_back(t_);
      }
    }
    D.lddt = 1 - num / (cnt + 1e-5);
    if (dx) for (auto& t_ : terms)
      for (int p = 0; p < 3; ++p) {
        const double g = -scale * t_.g * t_.v[p] / t_.dp / (cnt + 1e-5);
        (*dx)[t_.l * 3 + p] += g; (*dx)[t_.m * 3 + p] -= g;
      }
  }
  D.total = W.mse * lw * D.mse + D.lddt;
  return D;
}

// ---------------------------------------------------------------- distogram (distogram_loss, one conformer)
inline int edgeBin(double v, double lo, double hi, int K) {      // (v > linspace(lo, hi, K - 1)).sum()
  if (K <= 1) return 0;
  if (K == 2) return v > lo ? 1 : 0;
  int b = 0; for (int k = 0; k < K - 1; ++k) b += v > lo + (hi - lo) * k / (K - 2);
  return b;
}
template <class R> inline double distogramLoss(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                                                const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<char> ok(n); for (int t = 0; t < n; ++t) ok[t] = B.rep[t] >= 0 && gm[B.rep[t]] > 0;
  double cnt = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += i != j && ok[i] && ok[j];
  const double den = 1e-5 + cnt;
  const double sum = rowsInParallel(n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) for (int j = 0; j < n; ++j) {
      if (i == j || !ok[i] || !ok[j]) continue;
      const size_t ij = (size_t)i * n + j;
      part += crossEntropy(logits + ij * K, K, edgeBin(dist(xt, B.rep[i], B.rep[j]), 2, 22, K), scale / den, g ? g + ij * K : nullptr);
    }
    return part;
  });
  return sum / den;
}

// ---------------------------------------------------------------- confidence (confidence_loss, token level)
// pLDDT: logits at [n * stride] (the token's at t * stride, K bins)
template <class R> inline double plddtLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                            const std::vector<double>& gm, const R* logits, int K, size_t stride,
                                            double scale, double* g) {
  const of3::Layout& L = *B.L;
  const int n = B.n;
  std::vector<std::pair<int, bool>> rset;          // the centre atoms of resolved polymer tokens; nucleotide?
  for (int t = 0; t < n; ++t) if (B.polymer[t] && B.center[t] >= 0 && gm[B.center[t]] > 0) rset.push_back({B.center[t], L.nucleotide(t)});
  std::vector<int> bin(n, -1);
  double cnt = 0;
  for (int t = 0; t < n; ++t) {
    const int l = B.rep[t];
    if (l < 0 || !(gm[l] > 0)) continue;
    double s = 0, c = 0;
    for (auto [m, nuc] : rset) {
      if (m == l) continue;
      const double dg = dist(xt, l, m);
      if (!(dg < (nuc ? 30 : 15))) continue;
      const double d = std::fabs(dg - dist(x, l, m));
      s += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); c += 1;
    }
    if (c == 0) continue;                            // (mask_no_match)
    // (in float32, as lddt_dist computes it: an lDDT on a bin edge - a quarter-sum over a small count often is -
    // lands in the bin below where float64 would put it)
    const float norm = 1.0f / (1e-10f + (float)c), lddt = norm * (1e-10f + (float)s);
    bin[t] = std::min(K - 1, (int)std::floor(lddt * (float)K));
    cnt += 1;
  }
  const double den = 1e-7 + cnt;
  double sum = 0;
  for (int t = 0; t < n; ++t)
    if (bin[t] >= 0) sum += crossEntropy(logits + t * stride, K, bin[t], scale / den, g ? g + t * stride : nullptr);
  return sum / den;
}

inline int errBin(double e, int K) {
  if (K <= 1) return 0;
  if (!(e >= 0)) return K - 1;
  const double scaled = e * K / 32.0;
  if (!std::isfinite(scaled) || scaled >= K - 1) return K - 1;
  return std::max(0, (int)std::floor(scaled));
}

// PDE: logits [n * n * K]
template <class R> inline double pdeLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<char> ok(n); for (int t = 0; t < n; ++t) ok[t] = B.rep[t] >= 0 && gm[B.rep[t]] > 0;
  double cnt = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += ok[i] && ok[j];
  const double den = 1e-7 + cnt;
  const double sum = rowsInParallel(n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) for (int j = 0; j < n; ++j) {
      if (!ok[i] || !ok[j]) continue;
      const double e = std::fabs(dist(xt, B.rep[i], B.rep[j]) - dist(x, B.rep[i], B.rep[j]));
      const size_t ij = (size_t)i * n + j;
      part += crossEntropy(logits + ij * K, K, errBin(e, K), scale / den, g ? g + ij * K : nullptr);
    }
    return part;
  });
  return sum / den;
}

// compute_collinear_mask: the arms b - a and b - c
inline bool notCollinear(const std::vector<double>& x, const std::array<int, 3>& f) {
  if (f[0] < 0 || f[1] < 0 || f[2] < 0) return false;
  double v1[3], v2[3], n1 = 0, n2 = 0;
  for (int p = 0; p < 3; ++p) { v1[p] = x[f[1] * 3 + p] - x[f[0] * 3 + p]; v2[p] = x[f[1] * 3 + p] - x[f[2] * 3 + p]; n1 += v1[p] * v1[p]; n2 += v2[p] * v2[p]; }
  n1 = std::sqrt(n1); n2 = std::sqrt(n2);
  double c = 0; for (int p = 0; p < 3; ++p) c += v1[p] / (n1 + 1e-6) * v2[p] / (n2 + 1e-6);
  return std::fabs(c) < 0.9063 && n1 > 1e-2 && n2 > 1e-2;
}
// a structure's frames (compute_frame_pred): the polymer frames as found, each ligand atom's from its chain - its
// nearest atom, itself, the next, the distances +inf where either atom is unresolved in the truth (`gm`), ties in order.
// 🔴 AN UNRESOLVED LIGAND ATOM HAS NO FRAME HERE AND IS ITS OWN CENTRE. In Boltz-2 its row is all +inf, so its
// "nearest" atoms - and its centre b, which other tokens' PAE is measured to - are whatever order an argsort of equal
// values returns (numpy's in the featuriser, torch's in the loss), and can be three resolved atoms elsewhere in the
// chain: a frame for an atom that is not there. Its own unresolved atom as b masks it out as a point too, which is
// what every other unresolved token gets.
inline void frames(const Layout& B, const std::vector<double>& x, const std::vector<double>& gm,
                   std::vector<std::array<int, 3>>& f, std::vector<char>& collinearOk) {
  const int n = B.n;
  f = B.frame;
  auto finiteXYZ = [&](int a) {
    return std::isfinite(x[(size_t)a * 3]) && std::isfinite(x[(size_t)a * 3 + 1]) && std::isfinite(x[(size_t)a * 3 + 2]);
  };
  for (const auto& atoms : B.chains) {
    const size_t k = atoms.size();
    for (size_t r = 0; r < k; ++r) {
      if (!(gm[atoms[r]] > 0) || !finiteXYZ(atoms[r])) {
        f[atoms[r] / B.dense] = {atoms[r], atoms[r], atoms[r]};
        continue;
      }
      std::vector<std::pair<double, int>> d(k);
      for (size_t s = 0; s < k; ++s) {
        double ds = INFINITY;
        if (s == r) {
          ds = 0.0;
        } else if (gm[atoms[s]] > 0 && finiteXYZ(atoms[s])) {
          const double v = dist(x, atoms[r], atoms[s]);
          if (std::isfinite(v)) ds = v;
        }
        d[s] = {ds, (int)s};
      }
      std::stable_sort(d.begin(), d.end(), [](auto& a, auto& b) { return a.first < b.first; });
      f[atoms[r] / B.dense] = {atoms[d[1].second], atoms[d[0].second], atoms[d[2].second]};
    }
  }
  collinearOk.assign(n, 0);
  for (int t = 0; t < n; ++t) collinearOk[t] = notCollinear(x, f[t]);
}
// express_coordinate_in_frame: b_j - b_i in frame i's basis
inline void inFrame(const std::vector<double>& x, const std::array<int, 3>& fi, int bj, double out[3]) {
  double w1[3], w2[3], n1 = 0, n2 = 0;
  for (int p = 0; p < 3; ++p) { w1[p] = x[fi[0] * 3 + p] - x[fi[1] * 3 + p]; w2[p] = x[fi[2] * 3 + p] - x[fi[1] * 3 + p]; n1 += w1[p] * w1[p]; n2 += w2[p] * w2[p]; }
  n1 = std::sqrt(n1) + 1e-5; n2 = std::sqrt(n2) + 1e-5;
  double e1[3], e2[3], a = 0, b = 0;
  for (int p = 0; p < 3; ++p) { w1[p] /= n1; w2[p] /= n2; e1[p] = w1[p] + w2[p]; e2[p] = w2[p] - w1[p]; a += e1[p] * e1[p]; b += e2[p] * e2[p]; }
  a = std::sqrt(a) + 1e-5; b = std::sqrt(b) + 1e-5;
  for (int p = 0; p < 3; ++p) { e1[p] /= a; e2[p] /= b; }
  const double e3[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
  double d[3]; for (int p = 0; p < 3; ++p) d[p] = x[(size_t)bj * 3 + p] - x[(size_t)fi[1] * 3 + p];
  out[0] = e1[0] * d[0] + e1[1] * d[1] + e1[2] * d[2];
  out[1] = e2[0] * d[0] + e2[1] * d[1] + e2[2] * d[2];
  out[2] = e3[0] * d[0] + e3[1] * d[1] + e3[2] * d[2];
}
// PAE: logits [n * n * K], i the frame token
template <class R> inline double paeLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  std::vector<std::array<int, 3>> fp, fg; std::vector<char> cp, cg;
  frames(B, x, gm, fp, cp); frames(B, xt, gm, fg, cg);
  // the featuriser's frame_resolved_mask: a frame found (a ligand's: in a chain of >= 3), its atoms resolved, not
  // collinear in the truth
  std::vector<char> frameOk(n, 0);
  for (int t = 0; t < n; ++t) {
    const bool found = B.L->ligand[t] ? B.ligandChain[t] >= 0 : B.hasFrame[t];
    const bool valid = fg[t][0] >= 0 && fg[t][1] >= 0 && fg[t][2] >= 0 && fp[t][0] >= 0 && fp[t][1] >= 0 && fp[t][2] >= 0;
    frameOk[t] = found && valid && gm[fg[t][0]] > 0 && gm[fg[t][1]] > 0 && gm[fg[t][2]] > 0 && cg[t];
  }
  std::vector<char> rowOk(n);
  for (int i = 0; i < n; ++i) rowOk[i] = frameOk[i] && cg[i] && cp[i];
  auto targetOk = [&](int j) { return fg[j][1] >= 0 && fp[j][1] >= 0 && gm[fg[j][1]] > 0; };
  double cnt = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += rowOk[i] && targetOk(j);
  const double den = 1e-7 + cnt;
  const double sum = rowsInParallel(n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!rowOk[i]) continue;
      for (int j = 0; j < n; ++j) {
        if (!targetOk(j)) continue;
        double a[3], b[3];
        inFrame(xt, fg[i], fg[j][1], a); inFrame(x, fp[i], fp[j][1], b);
        const double e = std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]) + 1e-8);
        const size_t ij = (size_t)i * n + j;
        part += crossEntropy(logits + ij * K, K, errBin(e, K), scale / den, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den;
}

// resolved: logits at [n * stride] (2 a token), class 0 where its distogram atom is resolved
template <class R> inline double resolvedLoss(const Layout& B, const std::vector<double>& gm, const R* logits, size_t stride,
                                               double scale, double* g) {
  const double den = 1e-7 + B.n;
  double sum = 0;
  for (int t = 0; t < B.n; ++t) {
    const bool res = B.rep[t] >= 0 && gm[B.rep[t]] > 0;
    sum += crossEntropy(logits + t * stride, 2, res ? 0 : 1, scale / den, g ? g + t * stride : nullptr);
  }
  return sum / den;
}

// ---------------------------------------------------------------- B-factor (bfactor_loss_fn)
// logits [n * K]; bf the per-slot B-factors
template <class R> inline double bfactorLoss(const Layout& B, const std::vector<double>& bf, const R* logits, int K, double scale,
                                              double* g) {
  double cnt = 0;
  for (int t = 0; t < B.n; ++t) cnt += B.rep[t] >= 0 && bf[B.rep[t]] > 1e-5;
  const double den = 1e-5 + cnt;
  double sum = 0;
  for (int t = 0; t < B.n; ++t) {
    if (!(B.rep[t] >= 0 && bf[B.rep[t]] > 1e-5)) continue;
    sum += crossEntropy(logits + (size_t)t * K, K, edgeBin(bf[B.rep[t]], 0, 100, K), scale / den, g ? g + (size_t)t * K : nullptr);
  }
  return sum / den;
}

}  // namespace b2
