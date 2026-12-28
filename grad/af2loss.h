// AlphaFold 2's training losses, on the host in float64, with their gradients into what the model outputs - a line by
// line transcription of DeepMind's own (alphafold/model/folding.py: backbone_loss, sidechain_loss,
// supervised_chi_loss, structural_violation_loss and find_structural_violations; all_atom.py: frame_aligned_point_error,
// find_optimal_renaming, the violation terms, atom37_to_frames, atom37_to_torsion_angles, get_alt_atom14; modules.py:
// the masked-MSA, pLDDT, PAE, experimentally-resolved and distogram heads' losses; lddt.py), held to it by
// grad/af2_loss_oracle.py, which runs that code itself under jax.grad.
//
// The truth (makeTruth) is derived from a structure's atom37 coordinates as AlphaFold 2's input pipeline derives it
// (tf/data_transforms.py: make_atom14_masks, make_atom14_positions, atom37_to_frames, atom37_to_torsion_angles,
// make_pseudo_beta); the backbone frame is rigid group 0 (the pipeline round-trips it through a quaternion, which
// changes nothing past rounding).
//
// Layouts: a rigid is 12 numbers, the rotation row-major then the translation, in angstroms; residue types in AF2's
// order (20 = unknown); angles are (sin, cos) pairs, AF2's seven torsions per residue (pre-omega, phi, psi, chi1-4).
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <thread>
#include <vector>

namespace grad {
namespace af2loss {

#include "af2train_tables.inc"

constexpr int GLY = 7;

// --------------------------------------------------------------------------------------------------- small helpers
inline void parallelFor(int n, const std::function<void(int, int, int)>& f) {     // f(begin, end, worker)
  int T = std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), 32));
  T = std::min(T, std::max(1, n));
  std::vector<std::thread> ts;
  for (int w = 0; w < T; ++w) ts.emplace_back([&, w] { f((int)((long)n * w / T), (int)((long)n * (w + 1) / T), w); });
  for (auto& t : ts) t.join();
}
inline int workers(int n) { return std::min(std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), 32)), std::max(1, n)); }

// r3.rigids_from_3_points: Gram-Schmidt, x along origin - negX, the rotation's columns e0, e1, e2
inline void frameFrom3(const double* negX, const double* origin, const double* xy, double* r) {
  double e0[3], e1[3], e2[3];
  for (int k = 0; k < 3; ++k) e0[k] = origin[k] - negX[k];
  double n0 = std::sqrt(e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2] + 1e-8);
  for (int k = 0; k < 3; ++k) e0[k] /= n0;
  for (int k = 0; k < 3; ++k) e1[k] = xy[k] - origin[k];
  double c = e1[0] * e0[0] + e1[1] * e0[1] + e1[2] * e0[2];
  for (int k = 0; k < 3; ++k) e1[k] -= c * e0[k];
  double n1 = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2] + 1e-8);
  for (int k = 0; k < 3; ++k) e1[k] /= n1;
  e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
  for (int i = 0; i < 3; ++i) { r[i * 3] = e0[i]; r[i * 3 + 1] = e1[i]; r[i * 3 + 2] = e2[i]; }
  for (int k = 0; k < 3; ++k) r[9 + k] = origin[k];
}
// R <- R @ diag(d)
inline void rotDiag(double* r, double d0, double d1, double d2) {
  for (int i = 0; i < 3; ++i) { r[i * 3] *= d0; r[i * 3 + 1] *= d1; r[i * 3 + 2] *= d2; }
}
// local = R^T (x - t)
inline void toLocal(const double* r, const double* x, double* o) {
  double v[3] = {x[0] - r[9], x[1] - r[10], x[2] - r[11]};
  for (int j = 0; j < 3; ++j) o[j] = r[j] * v[0] + r[3 + j] * v[1] + r[6 + j] * v[2];
}
inline double dist(const double* a, const double* b, double eps) {
  double s = eps;
  for (int k = 0; k < 3; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
  return std::sqrt(s);
}

// --------------------------------------------------------------------------------------------------- the truth
struct Truth {
  int L = 0;
  std::vector<int> aatype;
  std::vector<double> residueIndex, seqMask, pos37, mask37;      // [L], [L], [L,37,3], [L,37]
  double resolution = 0;                                         // 0: NMR or distillation (the heads that filter skip it)
  double useClampedFape = 1;                                     // 1 clamped, 0 unclamped (AF2 draws 0.9 / 0.1)
  // derived
  std::vector<double> gtFrames, altFrames, frameExists;          // [L,8,12] x2, [L,8]
  std::vector<double> pos14, altPos14, exists14, altExists14;    // the truth in atom14, and renamed
  std::vector<double> atomExists14, ambiguous14, atomExists37;   // what the residue type has
  std::vector<double> chi, chiMask;                              // [L,4,2] (sin, cos), [L,4]
  std::vector<double> pseudoBeta, pseudoBetaMask;                // [L,3], [L]
};

inline int clampAa(int a) { return a < 0 || a > 20 ? 20 : a; }

inline Truth makeTruth(int L, const std::vector<int>& aatype, const std::vector<double>& residueIndex,
                       const std::vector<double>& pos37, const std::vector<double>& mask37, double resolution) {
  Truth T;
  T.L = L; T.aatype = aatype; T.residueIndex = residueIndex; T.pos37 = pos37; T.mask37 = mask37; T.resolution = resolution;
  T.seqMask.assign(L, 1);
  T.gtFrames.assign((size_t)L * 96, 0); T.altFrames.assign((size_t)L * 96, 0); T.frameExists.assign((size_t)L * 8, 0);
  T.pos14.assign((size_t)L * 42, 0); T.altPos14.assign((size_t)L * 42, 0); T.exists14.assign((size_t)L * 14, 0);
  T.altExists14.assign((size_t)L * 14, 0); T.atomExists14.assign((size_t)L * 14, 0); T.ambiguous14.assign((size_t)L * 14, 0);
  T.atomExists37.assign((size_t)L * 37, 0);
  T.chi.assign((size_t)L * 8, 0); T.chiMask.assign((size_t)L * 4, 0);
  T.pseudoBeta.assign((size_t)L * 3, 0); T.pseudoBetaMask.assign(L, 0);
  for (int i = 0; i < L; ++i) {
    const int a = clampAa(aatype[i]);
    const double* p = &pos37[(size_t)i * 111];
    const double* m = &mask37[(size_t)i * 37];
    // atom14 (make_atom14_masks / make_atom14_positions / get_alt_atom14)
    for (int k = 0; k < 14; ++k) {
      const double ex = AF2T_ATOM14_MASK[a * 14 + k];
      const int at = AF2T_ATOM14_TO_37[a * 14 + k];
      T.atomExists14[i * 14 + k] = ex;
      T.ambiguous14[i * 14 + k] = AF2T_AMBIGUOUS14[a * 14 + k];
      T.exists14[i * 14 + k] = ex * m[at];
      for (int c = 0; c < 3; ++c) T.pos14[(size_t)i * 42 + k * 3 + c] = T.exists14[i * 14 + k] != 0 ? p[at * 3 + c] * T.exists14[i * 14 + k] : 0.0;
    }
    for (int k = 0; k < 14; ++k) {                    // the renaming is a permutation: alt[k] = gt[swap[k]]
      const int s = AF2T_SWAP14[a * 14 + k];
      T.altExists14[i * 14 + k] = T.exists14[i * 14 + s];
      for (int c = 0; c < 3; ++c) T.altPos14[(size_t)i * 42 + k * 3 + c] = T.pos14[(size_t)i * 42 + s * 3 + c];
    }
    for (int k = 0; k < 37; ++k) T.atomExists37[i * 37 + k] = AF2T_ATOM37_MASK[a * 37 + k];
    // the rigid groups (atom37_to_frames)
    for (int g = 0; g < 8; ++g) {
      const int* b = &AF2T_GROUP_BASE37[(a * 8 + g) * 3];
      T.frameExists[i * 8 + g] = std::min(m[b[0]], std::min(m[b[1]], m[b[2]])) * AF2T_GROUP_MASK[a * 8 + g];
      // (a masked group keeps the frame DeepMind's atom37_to_frames gives it; only non-finite positions leave it zero)
      bool finite = true;
      for (int k = 0; k < 3; ++k) for (int c = 0; c < 3; ++c) finite &= std::isfinite(p[b[k] * 3 + c]);
      if (T.frameExists[i * 8 + g] == 0 && !finite) continue;
      double* r = &T.gtFrames[(size_t)i * 96 + g * 12];
      frameFrom3(p + b[0] * 3, p + b[1] * 3, p + b[2] * 3, r);
      if (g == 0) rotDiag(r, -1, 1, -1);
      double* q = &T.altFrames[(size_t)i * 96 + g * 12];
      std::copy(r, r + 12, q);
      if (AF2T_GROUP_AMBIGUOUS[a * 8 + g] > 0) rotDiag(q, 1, -1, -1);
    }
    // the chi angles (atom37_to_torsion_angles' last four; the pipeline keeps them as angles, so a unit (sin, cos))
    for (int c = 0; c < 4; ++c) {
      const int* at = &AF2T_CHI_ATOMS37[(a * 4 + c) * 4];
      T.chiMask[i * 4 + c] = AF2T_CHI_MASK[a * 4 + c] * m[at[0]] * m[at[1]] * m[at[2]] * m[at[3]];
      if (T.chiMask[i * 4 + c] == 0) { T.chi[(size_t)i * 8 + c * 2] = 0; T.chi[(size_t)i * 8 + c * 2 + 1] = 1; continue; }
      double r[12], f[3];
      frameFrom3(p + at[1] * 3, p + at[2] * 3, p + at[0] * 3, r);
      toLocal(r, p + at[3] * 3, f);
      const double n = std::sqrt(f[2] * f[2] + f[1] * f[1]);
      T.chi[(size_t)i * 8 + c * 2] = n > 0 ? f[2] / n : 0;
      T.chi[(size_t)i * 8 + c * 2 + 1] = n > 0 ? f[1] / n : 1;
    }
    // the pseudo-beta (make_pseudo_beta): CA for glycine, CB otherwise
    const int pb = aatype[i] == GLY ? 1 : 3;
    for (int c = 0; c < 3; ++c) T.pseudoBeta[i * 3 + c] = p[pb * 3 + c];
    T.pseudoBetaMask[i] = m[pb];
  }
  return T;
}

// --------------------------------------------------------------------------------------------------- what the model outputs
struct Pred {
  int L = 0, layers = 8, msaRows = 0;
  const double* traj = nullptr;        // [layers, L, 12]  the backbone rigid of every structure-module iteration
  const double* scFrames = nullptr;    // [L, 8, 12]       the last iteration's eight global group frames
  const double* pos14 = nullptr;       // [L, 14, 3]       the last iteration's atoms
  const double* angles = nullptr;      // [layers, L, 7, 2]
  const double* unnormAngles = nullptr;// [layers, L, 7, 2]
  const double* distogram = nullptr;   // [L, L, 64]
  const double* maskedMsa = nullptr;   // [msaRows, L, 23]
  const int* trueMsa = nullptr;        // [msaRows, L]
  const double* bertMask = nullptr;    // [msaRows, L]
  const double* plddt = nullptr;       // [L, 50]
  const double* resolved = nullptr;    // [L, 37]
  const double* pae = nullptr;         // [L, L, 64]
};
struct Grads {   // d total / d each output (sized by af2Loss)
  std::vector<double> traj, scFrames, pos14, angles, unnormAngles, distogram, maskedMsa, plddt, resolved, pae;
};
// AlphaFold 2's config (model/config.py), heads and structure module; violation 1 and experimentally resolved 0.01 are
// its fine-tuning values (OpenFold's initial training has both 0), PAE 0 the monomer's (0.1 to fine-tune a pTM model)
struct Weights {
  double structure = 1, sidechainFrac = 0.5, chi = 0.5, angleNorm = 0.01, violation = 1;
  double distogram = 0.3, maskedMsa = 2, plddt = 0.01, resolved = 0.01, pae = 0;
  double fapeClamp = 10, fapeScale = 10, scClamp = 10, scScale = 10;
  double minResolution = 0.1, maxResolution = 3;
};
struct Terms {
  double bbFape = 0, bbFapeLast = 0, scFape = 0, chi = 0, angleNorm = 0, violation = 0;
  double bondCN = 0, angleCACN = 0, angleCNCA = 0, clash = 0, within = 0;   // the violation's parts (sums per atom)
  double distogram = 0, maskedMsa = 0, plddt = 0, resolved = 0, pae = 0;
  double structure = 0, total = 0;
  std::vector<double> altNamingIsBetter, lddtCa;
};

// all_atom.frame_aligned_point_error, with its gradient (times `scale`) into the predicted frames and points
inline double fape(int nF, const double* F, const double* Ft, const double* fm, int nP, const double* X, const double* Xt,
                   const double* pm, double lengthScale, double clamp, double scale, double* dF, double* dX,
                   double eps = 1e-4) {
  double sf = 0, sp = 0;
  for (int f = 0; f < nF; ++f) sf += fm[f];
  for (int p = 0; p < nP; ++p) sp += pm[p];
  const double Z = eps + sf * sp;
  std::vector<int> live;
  for (int p = 0; p < nP; ++p) if (pm[p] != 0) live.push_back(p);
  const int W = workers(nF);
  std::vector<double> part(W, 0);
  std::vector<std::vector<double>> dXw(dX ? W : 0, std::vector<double>(dX ? (size_t)nP * 3 : 0, 0));
  parallelFor(nF, [&](int f0, int f1, int w) {
    double s = 0;
    for (int f = f0; f < f1; ++f) {
      if (fm[f] == 0) continue;
      const double* r = F + (size_t)f * 12; const double* rt = Ft + (size_t)f * 12;
      double dR[12] = {0};
      for (int p : live) {
        double lp[3], lt[3];
        toLocal(r, X + (size_t)p * 3, lp); toLocal(rt, Xt + (size_t)p * 3, lt);
        double d[3] = {lp[0] - lt[0], lp[1] - lt[1], lp[2] - lt[2]};
        double e = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps);
        const double wgt = fm[f] * pm[p] / lengthScale;
        bool cl = clamp > 0 && e > clamp;
        s += wgt * (cl ? clamp : e);
        if (cl || (!dF && !dX)) continue;
        const double g0 = scale * wgt / (Z * e);
        double g[3] = {g0 * d[0], g0 * d[1], g0 * d[2]};          // d / d lp
        double v[3] = {X[p * 3] - r[9], X[p * 3 + 1] - r[10], X[p * 3 + 2] - r[11]};
        double dv[3];                                             // lp = R^T v: dv = R g, dR[i][j] = v_i g_j
        for (int i = 0; i < 3; ++i) {
          dv[i] = r[i * 3] * g[0] + r[i * 3 + 1] * g[1] + r[i * 3 + 2] * g[2];
          for (int j = 0; j < 3; ++j) dR[i * 3 + j] += v[i] * g[j];
        }
        if (dX) for (int c = 0; c < 3; ++c) dXw[w][(size_t)p * 3 + c] += dv[c];
        for (int c = 0; c < 3; ++c) dR[9 + c] -= dv[c];
      }
      if (dF) for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR[k];
    }
    part[w] = s;
  });
  if (dX) for (auto& b : dXw) for (size_t k = 0; k < b.size(); ++k) dX[k] += b[k];
  double s = 0;
  for (double v : part) s += v;
  return s / Z;
}

// the softmax cross-entropy of one row, its gradient (softmax - one hot, times `scale`) into g
inline double softmaxXent(const double* logits, int K, int label, double scale, double* g) {
  int peak = 0;
  for (int k = 1; k < K; ++k) if (logits[k] > logits[peak]) peak = k;
  // Stay in shifted coordinates and keep the peak's unit mass separate from small tails.
  const double mx = logits[peak];
  double tail = 0;
  for (int k = 0; k < K; ++k) if (k != peak) tail += std::exp(logits[k] - mx);
  const double logZ = std::log1p(tail);
  if (g) for (int k = 0; k < K; ++k) {
    const double logp = (logits[k] - mx) - logZ;
    g[k] += scale * (k == label ? std::expm1(logp) : std::exp(logp));
  }
  return (mx - logits[label]) + logZ;
}
inline bool resolutionOk(const Truth& T, const Weights& W) { return T.resolution >= W.minResolution && T.resolution <= W.maxResolution; }

// d(v / sqrt(eps + |v|^2)) applied to g: g / n - v (v . g) / n^3
inline void unitBack(const double* v, double n, const double* g, double* out) {
  const double vg = v[0] * g[0] + v[1] * g[1] + v[2] * g[2];
  for (int k = 0; k < 3; ++k) out[k] = g[k] / n - v[k] * vg / (n * n * n);
}

// --------------------------------------------------------------------------------------------------- violations
// find_structural_violations + structural_violation_loss on the predicted atom14 positions: the loss, and its
// gradient (times scale) into dpos
inline double violationLoss(const Truth& T, const double* x, double scale, double* dx, Terms& out) {
  const int L = T.L;
  const double* ex = T.atomExists14.data();
  auto P = [&](int i, int k) { return x + (size_t)i * 42 + k * 3; };
  auto D = [&](int i, int k) { return dx + (size_t)i * 42 + k * 3; };
  double numAtoms = 0;
  for (int k = 0; k < L * 14; ++k) numAtoms += ex[k];
  // between_residue_bond_loss: the three means
  double sCN = 0, mCN = 0, sCACN = 0, mCACN = 0, sCNCA = 0, mCNCA = 0;
  struct Pep { double gCN, gCACN, gCNCA; };       // per pair: d loss / d loss_i (the mask; the mean's denominator later)
  std::vector<double> lenCN(L), lenCAC(L), lenNCA(L), errCN(L), errCACN(L), errCNCA(L), cos1(L), cos2(L), gtL(L), sdL(L);
  std::vector<double> mkCN(L, 0), mkCACN(L, 0), mkCNCA(L, 0);
  const double tol = 12;
  for (int i = 0; i + 1 < L; ++i) {
    const double gap = (T.residueIndex[i + 1] - T.residueIndex[i]) == 1.0 ? 1 : 0;
    mkCN[i] = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    mkCACN[i] = ex[i * 14 + 1] * ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    mkCNCA[i] = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * ex[(i + 1) * 14 + 1] * gap;
    if (mkCN[i] == 0 && mkCACN[i] == 0 && mkCNCA[i] == 0) continue;
    const bool pro = T.aatype[i + 1] == AF2T_PRO;
    const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
    lenCN[i] = dist(c, n, 1e-6);
    double u2[3];
    for (int k = 0; k < 3; ++k) u2[k] = (n[k] - c[k]) / lenCN[i];
    if (mkCN[i] > 0) {
      gtL[i] = pro ? AF2T_CN_LENGTH[1] : AF2T_CN_LENGTH[0]; sdL[i] = pro ? AF2T_CN_STDDEV[1] : AF2T_CN_STDDEV[0];
      errCN[i] = std::sqrt(1e-6 + (lenCN[i] - gtL[i]) * (lenCN[i] - gtL[i]));
      sCN += mkCN[i] * std::max(0.0, errCN[i] - tol * sdL[i]); mCN += mkCN[i];
    }
    if (mkCACN[i] > 0) {
      lenCAC[i] = dist(ca, c, 1e-6);
      double u1[3];
      for (int k = 0; k < 3; ++k) u1[k] = (ca[k] - c[k]) / lenCAC[i];
      cos1[i] = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
      errCACN[i] = std::sqrt(1e-6 + (cos1[i] - AF2T_COS_CA_C_N[0]) * (cos1[i] - AF2T_COS_CA_C_N[0]));
      sCACN += mkCACN[i] * std::max(0.0, errCACN[i] - tol * AF2T_CN_STDDEV[0]); mCACN += mkCACN[i];   // (AF2's stddev, as written)
    }
    if (mkCNCA[i] > 0) {
      lenNCA[i] = dist(n, ca2, 1e-6);
      double u3[3];
      for (int k = 0; k < 3; ++k) u3[k] = (ca2[k] - n[k]) / lenNCA[i];
      cos2[i] = -(u2[0] * u3[0] + u2[1] * u3[1] + u2[2] * u3[2]);
      errCNCA[i] = std::sqrt(1e-6 + (cos2[i] - AF2T_COS_C_N_CA[0]) * (cos2[i] - AF2T_COS_C_N_CA[0]));
      sCNCA += mkCNCA[i] * std::max(0.0, errCNCA[i] - tol * AF2T_COS_C_N_CA[1]); mCNCA += mkCNCA[i];
    }
  }
  out.bondCN = sCN / (mCN + 1e-6); out.angleCACN = sCACN / (mCACN + 1e-6); out.angleCNCA = sCNCA / (mCNCA + 1e-6);
  if (dx) {
    for (int i = 0; i + 1 < L; ++i) {
      if (mkCN[i] == 0 && mkCACN[i] == 0 && mkCNCA[i] == 0) continue;
      const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
      double vCN[3], vCAC[3] = {0, 0, 0}, vNCA[3] = {0, 0, 0};
      for (int k = 0; k < 3; ++k) vCN[k] = n[k] - c[k];
      double gLenCN = 0;                                    // d / d lenCN, then the unit vectors' cotangents
      double gU1[3] = {0, 0, 0}, gU2[3] = {0, 0, 0}, gU3[3] = {0, 0, 0};
      bool hasU1 = false, hasU2 = false, hasU3 = false;
      if (mkCN[i] > 0 && errCN[i] - tol * sdL[i] > 0) gLenCN += scale * mkCN[i] / (mCN + 1e-6) * (lenCN[i] - gtL[i]) / errCN[i];
      if (mkCACN[i] > 0 && errCACN[i] - tol * AF2T_CN_STDDEV[0] > 0) {
        const double g = scale * mkCACN[i] / (mCACN + 1e-6) * (cos1[i] - AF2T_COS_CA_C_N[0]) / errCACN[i];
        for (int k = 0; k < 3; ++k) { vCAC[k] = ca[k] - c[k]; gU1[k] += g * vCN[k] / lenCN[i]; gU2[k] += g * vCAC[k] / lenCAC[i]; }
        hasU1 = hasU2 = true;
      }
      if (mkCNCA[i] > 0 && errCNCA[i] - tol * AF2T_COS_C_N_CA[1] > 0) {
        const double g = scale * mkCNCA[i] / (mCNCA + 1e-6) * (cos2[i] - AF2T_COS_C_N_CA[0]) / errCNCA[i];
        for (int k = 0; k < 3; ++k) { vNCA[k] = ca2[k] - n[k]; gU2[k] -= g * vNCA[k] / lenNCA[i]; gU3[k] -= g * vCN[k] / lenCN[i]; }
        hasU2 = hasU3 = true;
      }
      if (gLenCN != 0 || hasU2) {
        double b[3] = {0, 0, 0};
        if (hasU2) unitBack(vCN, lenCN[i], gU2, b);
        for (int k = 0; k < 3; ++k) {
          const double gCN = (gLenCN != 0 ? gLenCN * vCN[k] / lenCN[i] : 0.0) + b[k];        // d / d vCN
          D(i + 1, 0)[k] += gCN; D(i, 2)[k] -= gCN;
        }
      }
      if (hasU1) {
        double a[3]; unitBack(vCAC, lenCAC[i], gU1, a);
        for (int k = 0; k < 3; ++k) { D(i, 1)[k] += a[k]; D(i, 2)[k] -= a[k]; }
      }
      if (hasU3) {
        double cc[3]; unitBack(vNCA, lenNCA[i], gU3, cc);
        for (int k = 0; k < 3; ++k) { D(i + 1, 1)[k] += cc[k]; D(i + 1, 0)[k] -= cc[k]; }
      }
    }
  }
  // between_residue_clash_loss (per-atom sums count each clashing pair twice) and within_residue_violations
  std::vector<double> radius((size_t)L * 14);
  for (int i = 0; i < L; ++i)
    for (int k = 0; k < 14; ++k) radius[i * 14 + k] = ex[i * 14 + k] * AF2T_VDW37[AF2T_ATOM14_TO_37[clampAa(T.aatype[i]) * 14 + k]];
  const double clashScale = 2 / (1e-6 + numAtoms);
  const int W = workers(L);
  std::vector<double> part(W, 0);
  std::vector<std::vector<double>> dxw(dx ? W : 0, std::vector<double>(dx ? (size_t)L * 42 : 0, 0));
  parallelFor(L, [&](int i0, int i1, int w) {
    double s = 0;
    for (int i = i0; i < i1; ++i)
      for (int j = 0; j < L; ++j) {
        if (!(T.residueIndex[i] < T.residueIndex[j])) continue;
        const bool next = T.residueIndex[i] + 1 == T.residueIndex[j];
        for (int a = 0; a < 14; ++a) {
          if (ex[i * 14 + a] == 0) continue;
          for (int b = 0; b < 14; ++b) {
            if (ex[j * 14 + b] == 0) continue;
            if (next && a == 2 && b == 0) continue;
            if (a == AF2T_CYS_SG14 && b == AF2T_CYS_SG14) continue;
            const double* p = P(i, a); const double* q = P(j, b);
            const double d = dist(p, q, 1e-10);
            const double e = radius[i * 14 + a] + radius[j * 14 + b] - 1.5 - d;
            if (e <= 0) continue;
            s += e;
            if (dx) {
              const double g = -scale * clashScale / d;
              for (int k = 0; k < 3; ++k) { dxw[w][(size_t)i * 42 + a * 3 + k] += g * (p[k] - q[k]); dxw[w][(size_t)j * 42 + b * 3 + k] -= g * (p[k] - q[k]); }
            }
          }
        }
      }
    part[w] = s;
  });
  double clash = 0;
  for (double v : part) clash += v;
  if (dx) for (auto& b : dxw) for (size_t k = 0; k < b.size(); ++k) dx[k] += b[k];
  double within = 0;
  for (int i = 0; i < L; ++i) {
    const int t = clampAa(T.aatype[i]);
    for (int a = 0; a < 14; ++a)
      for (int b = 0; b < 14; ++b) {
        if (a == b || ex[i * 14 + a] == 0 || ex[i * 14 + b] == 0) continue;
        const double* p = P(i, a); const double* q = P(i, b);
        const double d = dist(p, q, 1e-10);
        const double lo = AF2T_BOUND_LO[(t * 14 + a) * 14 + b], hi = AF2T_BOUND_HI[(t * 14 + a) * 14 + b];
        double l = 0, gd = 0;
        if (lo - d > 0) { l += lo - d; gd -= 1; }
        if (d - hi > 0) { l += d - hi; gd += 1; }
        within += l;
        if (dx && gd != 0) {
          const double g = scale * clashScale * gd / d;
          for (int k = 0; k < 3; ++k) { D(i, a)[k] += g * (p[k] - q[k]); D(i, b)[k] -= g * (p[k] - q[k]); }
        }
      }
  }
  out.clash = 2 * clash; out.within = 2 * within;
  out.violation = out.bondCN + out.angleCACN + out.angleCNCA + (out.clash + out.within) / (1e-6 + numAtoms);
  return out.violation;
}

// all_atom.find_optimal_renaming: 1 where the alternative naming is closer to the prediction (no gradient)
inline std::vector<double> optimalRenaming(const Truth& T, const double* x) {
  const int L = T.L;
  std::vector<double> alt(L, 0);
  std::vector<int> amb;
  for (int i = 0; i < L; ++i) for (int a = 0; a < 14; ++a) if (T.ambiguous14[i * 14 + a] > 0 && T.exists14[i * 14 + a] > 0) { amb.push_back(i); break; }
  parallelFor((int)amb.size(), [&](int u0, int u1, int) {
    for (int u = u0; u < u1; ++u) {
      const int i = amb[u];
      double s = 0, sa = 0;
      for (int a = 0; a < 14; ++a) {
        if (!(T.ambiguous14[i * 14 + a] > 0 && T.exists14[i * 14 + a] > 0)) continue;
        for (int j = 0; j < L; ++j)
          for (int b = 0; b < 14; ++b) {
            if (!(T.exists14[j * 14 + b] > 0 && T.ambiguous14[j * 14 + b] == 0)) continue;
            const double dp = dist(x + (size_t)i * 42 + a * 3, x + (size_t)j * 42 + b * 3, 1e-10);
            const double dg = dist(&T.pos14[(size_t)i * 42 + a * 3], &T.pos14[(size_t)j * 42 + b * 3], 1e-10);
            const double da = dist(&T.altPos14[(size_t)i * 42 + a * 3], &T.altPos14[(size_t)j * 42 + b * 3], 1e-10);
            s += std::sqrt(1e-10 + (dp - dg) * (dp - dg)); sa += std::sqrt(1e-10 + (dp - da) * (dp - da));
          }
      }
      alt[i] = sa < s ? 1 : 0;
    }
  });
  return alt;
}

// lddt.lddt, per residue, on CA
inline std::vector<double> lddtCa(const Truth& T, const double* x14) {
  const int L = T.L;
  std::vector<double> out(L);
  for (int i = 0; i < L; ++i) {
    double num = 0, den = 0;
    const double mi = T.mask37[(size_t)i * 37 + 1];
    double pi[3], ti[3];
    for (int k = 0; k < 3; ++k) { pi[k] = x14[(size_t)i * 42 + 3 + k] * AF2T_ATOM37_MASK[clampAa(T.aatype[i]) * 37 + 1]; ti[k] = T.pos37[(size_t)i * 111 + 3 + k]; }
    for (int j = 0; j < L; ++j) {
      if (j == i) continue;
      double pj[3], tj[3];
      for (int k = 0; k < 3; ++k) { pj[k] = x14[(size_t)j * 42 + 3 + k] * AF2T_ATOM37_MASK[clampAa(T.aatype[j]) * 37 + 1]; tj[k] = T.pos37[(size_t)j * 111 + 3 + k]; }
      const double dt = dist(ti, tj, 1e-10), dp = dist(pi, pj, 1e-10);
      const double w = (dt < 15 ? 1 : 0) * mi * T.mask37[(size_t)j * 37 + 1];
      const double l1 = std::fabs(dt - dp);
      num += w * 0.25 * ((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
      den += w;
    }
    out[i] = (1e-10 + num) / (1e-10 + den);
  }
  return out;
}

// --------------------------------------------------------------------------------------------------- the whole loss
inline Terms af2Loss(const Truth& T, const Pred& P, const Weights& W, Grads& G) {
  const int L = T.L, NL = P.layers;
  const size_t nLayers = NL > 0 ? (size_t)NL : 0;
  Terms out;
  auto zeros = [](std::vector<double>& v, size_t n) { v.assign(n, 0); };
  zeros(G.traj, nLayers * L * 12); zeros(G.scFrames, (size_t)L * 96); zeros(G.pos14, (size_t)L * 42);
  zeros(G.angles, nLayers * L * 14); zeros(G.unnormAngles, nLayers * L * 14);
  // the structure module: backbone FAPE over every iteration (clamped or not, by the example), averaged
  std::vector<double> bbMask(L), gtBb((size_t)L * 12);
  for (int i = 0; i < L; ++i) { bbMask[i] = T.frameExists[i * 8]; std::copy(&T.gtFrames[(size_t)i * 96], &T.gtFrames[(size_t)i * 96] + 12, &gtBb[(size_t)i * 12]); }
  std::vector<double> gtT((size_t)L * 3);
  for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) gtT[i * 3 + c] = gtBb[(size_t)i * 12 + 9 + c];
  if (NL > 0) {
    const double wBb = W.structure * (1 - W.sidechainFrac) / NL;
    for (int l = 0; l < NL; ++l) {
      const double* F = P.traj + (size_t)l * L * 12;
      std::vector<double> X((size_t)L * 3), dX((size_t)L * 3, 0);
      for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) X[i * 3 + c] = F[(size_t)i * 12 + 9 + c];
      double* dF = &G.traj[(size_t)l * L * 12];
      const double u = T.useClampedFape;
      double v = 0;
      if (u != 0) v += u * fape(L, F, gtBb.data(), bbMask.data(), L, X.data(), gtT.data(), bbMask.data(), W.fapeScale, W.fapeClamp, wBb * u, dF, dX.data());
      if (u != 1) v += (1 - u) * fape(L, F, gtBb.data(), bbMask.data(), L, X.data(), gtT.data(), bbMask.data(), W.fapeScale, 0, wBb * (1 - u), dF, dX.data());
      for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) dF[(size_t)i * 12 + 9 + c] += dX[i * 3 + c];
      out.bbFape += v / NL;
      if (l == NL - 1) out.bbFapeLast = v;
    }
  }
  // the side chains: all-atom FAPE on the last iteration against the renamed truth
  out.altNamingIsBetter = optimalRenaming(T, P.pos14);
  {
    std::vector<double> gtF((size_t)L * 96), gtX((size_t)L * 42), gtM((size_t)L * 14);
    for (int i = 0; i < L; ++i) {
      const bool alt = out.altNamingIsBetter[i] > 0.5;
      for (int k = 0; k < 96; ++k) gtF[(size_t)i * 96 + k] = alt ? T.altFrames[(size_t)i * 96 + k] : T.gtFrames[(size_t)i * 96 + k];
      for (int k = 0; k < 42; ++k) gtX[(size_t)i * 42 + k] = alt ? T.altPos14[(size_t)i * 42 + k] : T.pos14[(size_t)i * 42 + k];
      for (int k = 0; k < 14; ++k) gtM[(size_t)i * 14 + k] = alt ? T.altExists14[i * 14 + k] : T.exists14[i * 14 + k];
    }
    out.scFape = fape(L * 8, P.scFrames, gtF.data(), T.frameExists.data(), L * 14, P.pos14, gtX.data(), gtM.data(),
                      W.scScale, W.scClamp, W.structure * W.sidechainFrac, G.scFrames.data(), G.pos14.data());
  }
  // supervised chi and the angle norm, every iteration
  if (NL > 0) {
    double chiDen = 0, seqDen = 0;
    for (int i = 0; i < L; ++i) { for (int c = 0; c < 4; ++c) chiDen += T.chiMask[i * 4 + c]; seqDen += T.seqMask[i]; }
    chiDen = chiDen * NL + 1e-10; seqDen = seqDen * NL * 7 + 1e-10;
    double chi = 0, nrm = 0;
    for (int l = 0; l < NL; ++l)
      for (int i = 0; i < L; ++i) {
        const int a = clampAa(T.aatype[i]);
        for (int c = 0; c < 4; ++c) {
          const double m = T.chiMask[i * 4 + c];
          if (m == 0) continue;
          const size_t o = ((size_t)l * L + i) * 14 + (3 + c) * 2;
          const double* p = P.angles + o;
          const double ts = T.chi[(size_t)i * 8 + c * 2], tc = T.chi[(size_t)i * 8 + c * 2 + 1];
          const double sh = 1 - 2 * AF2T_CHI_PI_PERIODIC[a * 4 + c];
          const double e1 = (ts - p[0]) * (ts - p[0]) + (tc - p[1]) * (tc - p[1]);
          const double e2 = (sh * ts - p[0]) * (sh * ts - p[0]) + (sh * tc - p[1]) * (sh * tc - p[1]);
          const double f = e1 <= e2 ? 1 : sh;
          chi += m * std::min(e1, e2);
          const double g = W.structure * W.chi * m / chiDen * 2;
          G.angles[o] += g * (p[0] - f * ts); G.angles[o + 1] += g * (p[1] - f * tc);
        }
        for (int k = 0; k < 7; ++k) {
          const size_t o = ((size_t)l * L + i) * 14 + k * 2;
          const double* u = P.unnormAngles + o;
          const double n = std::sqrt(u[0] * u[0] + u[1] * u[1] + 1e-6);
          nrm += T.seqMask[i] * std::fabs(n - 1);
          const double g = W.structure * W.angleNorm * T.seqMask[i] / seqDen * (n > 1 ? 1 : n < 1 ? -1 : 0) / n;
          G.unnormAngles[o] += g * u[0]; G.unnormAngles[o + 1] += g * u[1];
        }
      }
    out.chi = chi / chiDen; out.angleNorm = nrm / seqDen;
  }
  if (W.violation != 0) violationLoss(T, P.pos14, W.structure * W.violation, G.pos14.data(), out);
  else violationLoss(T, P.pos14, 0, nullptr, out);
  out.structure = (1 - W.sidechainFrac) * out.bbFape + W.sidechainFrac * out.scFape + W.chi * out.chi +
                  W.angleNorm * out.angleNorm + W.violation * out.violation;
  out.total = W.structure * out.structure;
  // Clear missing heads on reuse. Resolution-filtered heads keep their full gradient shape.
  // the distogram: the pseudo-beta's distance in 64 bins (63 breaks from 2.3125 to 21.6875 A)
  zeros(G.distogram, P.distogram ? (size_t)L * L * 64 : 0);
  if (!G.distogram.empty()) {
    double den = 1e-6, s = 0;
    for (int i = 0; i < L; ++i) for (int j = 0; j < L; ++j) den += T.pseudoBetaMask[i] * T.pseudoBetaMask[j];
    for (int i = 0; i < L; ++i)
      for (int j = 0; j < L; ++j) {
        const double m = T.pseudoBetaMask[i] * T.pseudoBetaMask[j];
        if (m == 0) continue;
        double d2 = 0;
        for (int c = 0; c < 3; ++c) d2 += (T.pseudoBeta[i * 3 + c] - T.pseudoBeta[j * 3 + c]) * (T.pseudoBeta[i * 3 + c] - T.pseudoBeta[j * 3 + c]);
        int bin = 0;
        for (int b = 0; b < 63; ++b) { const double br = 2.3125 + (21.6875 - 2.3125) * b / 62; if (d2 > br * br) ++bin; }
        const size_t o = ((size_t)i * L + j) * 64;
        s += m * softmaxXent(P.distogram + o, 64, bin, W.distogram * m / den, &G.distogram[o]);
      }
    out.distogram = s / den; out.total += W.distogram * out.distogram;
  }
  // the masked MSA: 23 classes, on the BERT-masked positions
  const size_t R = P.maskedMsa ? (size_t)P.msaRows * L : 0;
  zeros(G.maskedMsa, R * 23);
  if (R > 0) {
    double den = 1e-8, s = 0;
    for (size_t r = 0; r < R; ++r) den += P.bertMask[r];
    for (size_t r = 0; r < R; ++r) {
      const double m = P.bertMask[r];
      if (m == 0) continue;
      s += m * softmaxXent(P.maskedMsa + r * 23, 23, P.trueMsa[r], W.maskedMsa * m / den, &G.maskedMsa[r * 23]);
    }
    out.maskedMsa = s / den; out.total += W.maskedMsa * out.maskedMsa;
  }
  const bool resOk = resolutionOk(T, W);
  // pLDDT: the per-residue CA lDDT of the final structure (no gradient), in 50 bins
  out.lddtCa = lddtCa(T, P.pos14);
  zeros(G.plddt, P.plddt ? (size_t)L * 50 : 0);
  if (resOk && !G.plddt.empty()) {
    double den = 1e-8, s = 0;
    for (int i = 0; i < L; ++i) den += T.mask37[(size_t)i * 37 + 1];
    for (int i = 0; i < L; ++i) {
      const double m = T.mask37[(size_t)i * 37 + 1];
      if (m == 0) continue;
      const int bin = std::min((int)std::floor(out.lddtCa[i] * 50), 49);
      s += m * softmaxXent(P.plddt + (size_t)i * 50, 50, bin, W.plddt * m / den, &G.plddt[(size_t)i * 50]);
    }
    out.plddt = s / den; out.total += W.plddt * out.plddt;
  }
  // experimentally resolved: per atom37 slot the residue type has, a sigmoid cross-entropy against the truth's mask
  zeros(G.resolved, P.resolved ? (size_t)L * 37 : 0);
  if (resOk && !G.resolved.empty()) {
    double den = 1e-8, s = 0;
    for (int k = 0; k < L * 37; ++k) den += T.atomExists37[k];
    for (int k = 0; k < L * 37; ++k) {
      const double e = T.atomExists37[k];
      if (e == 0) continue;
      const double z = P.resolved[k], y = T.mask37[k];
      // Evaluate the smaller sigmoid directly to retain the gradient at large margins.
      const double t = std::exp(-std::fabs(z)), tail = t / (1 + t);
      s += e * (std::log1p(t) + (z >= 0 ? (1 - y) * z : -y * z));
      G.resolved[k] += W.resolved * e / den * (z >= 0 ? (1 - y) - tail : tail - y);
    }
    out.resolved = s / den; out.total += W.resolved * out.resolved;
  }
  // PAE: the final backbone's aligned error (no gradient), in 64 bins (63 breaks from 0 to 31 A)
  zeros(G.pae, P.pae && NL > 0 ? (size_t)L * L * 64 : 0);
  if (resOk && !G.pae.empty()) {
    const double* F = P.traj + (size_t)(NL - 1) * L * 12;
    double den = 1e-8, s = 0;
    for (int i = 0; i < L; ++i) for (int j = 0; j < L; ++j) den += bbMask[i] * bbMask[j];
    for (int i = 0; i < L; ++i)
      for (int j = 0; j < L; ++j) {
        const double m = bbMask[i] * bbMask[j];
        if (m == 0) continue;
        double a[3], b[3];
        toLocal(F + (size_t)i * 12, F + (size_t)j * 12 + 9, a); toLocal(&gtBb[(size_t)i * 12], &gtBb[(size_t)j * 12 + 9], b);
        const double e2 = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
        int bin = 0;
        for (int k = 0; k < 63; ++k) { const double br = 31.0 * k / 62; if (e2 > br * br) ++bin; }
        const size_t o = ((size_t)i * L + j) * 64;
        s += m * softmaxXent(P.pae + o, 64, bin, W.pae * m / den, &G.pae[o]);
      }
    out.pae = s / den; out.total += W.pae * out.pae;
  }
  return out;
}

}  // namespace af2loss
}  // namespace grad
