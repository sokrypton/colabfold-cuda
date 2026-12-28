// protenix2's constraint projection: the half of its guidance that is not a gradient step.
//
// Protenix applies ChiralAtomPotential and PairwiseDistancePotential by projection rather than by
// gradient, and the shipped preset gives chirality weight 0 with enable_projection true - so the
// term is enforced here and nowhere else. Transcribed from protenix/tfg/potentials.py
// (_dihedral_value_and_grad, _solve_constraint_projection) and engine.py (_project).
//
//     dx = -J^T (J J^T + eps I)^-1 v        eps 1e-8
//
// v is each violated constraint's signed violation, J = dv/dx its Jacobian. Protenix builds J
// densely as [m, N*3] and calls torch.linalg.solve. Each row touches only its 4 atoms, so J J^T is
// assembled here from the shared atoms instead: entry (a,b) is the dot of the two rows over the
// atoms they have in common. Same matrix, without the N*3 columns of zeros.
//
// For the same quadruple both angle conventions agree in sign away from zero.
// Protenix uses atan2, an explicit zero sign on a flat triple product, and
// regularised derivatives. The Protenix stereo and projection terms share this code.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstddef>
#include <vector>

namespace lf {
namespace pxproject {

struct Dihedral {
  double phi;
  double g[4][3];  // d phi / d x, for atoms i, j, k, l
};

// potentials.py _dihedral_value_and_grad, for one quadruple.
inline Dihedral dihedralPx(const double* xi, const double* xj, const double* xk, const double* xl) {
  auto cross = [](const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
  };
  auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };

  double r_ij[3], r_kj[3], r_kl[3];
  for (int c = 0; c < 3; ++c) {
    r_ij[c] = xj[c] - xi[c];   // NOT x_i - x_j: see the note above
    r_kj[c] = xj[c] - xk[c];
    r_kl[c] = xl[c] - xk[c];
  }

  double m[3], n[3], w[3];
  cross(r_ij, r_kj, m);
  cross(r_kj, r_kl, n);
  cross(m, n, w);

  const double wlen = std::sqrt(dot(w, w));
  const double s = dot(m, n) + 1e-8;
  double phi = std::atan2(wlen, s);
  const double ipr = dot(r_ij, n);
  // torch.sign gives 0 at 0, which zeroes phi; keep that rather than branching to +1.
  const double sgn = (ipr > 0.0) - (ipr < 0.0);
  phi = -phi * sgn;

  Dihedral out{};
  out.phi = phi;

  const double iprm = dot(m, m) + 1e-8;
  const double iprn = dot(n, n) + 1e-8;
  const double nrkj2 = dot(r_kj, r_kj);
  const double nrkj_1 = 1.0 / std::sqrt(nrkj2 + 1e-8);
  const double nrkj_2 = nrkj_1 * nrkj_1;
  const double nrkj = nrkj2 * nrkj_1;

  const double a = -nrkj / iprm;
  const double b = nrkj / iprn;
  double f_i[3], f_l[3];
  for (int c = 0; c < 3; ++c) {
    f_i[c] = -a * m[c];
    f_l[c] = -b * n[c];
  }

  const double p = dot(r_ij, r_kj) * nrkj_2;
  const double q = dot(r_kl, r_kj) * nrkj_2;
  double f_j[3], f_k[3];
  for (int c = 0; c < 3; ++c) {
    const double svec = p * f_i[c] - q * f_l[c];
    f_j[c] = f_i[c] - svec;
    f_k[c] = f_l[c] + svec;
  }

  for (int c = 0; c < 3; ++c) {
    out.g[0][c] = f_i[c];
    out.g[1][c] = -f_j[c];   // the stack is (f_i, -f_j, -f_k, f_l)
    out.g[2][c] = -f_k[c];
    out.g[3][c] = f_l[c];
  }
  return out;
}

// (J J^T + eps I) lam = v, solved by Gaussian elimination with partial pivoting. Protenix calls
// torch.linalg.solve. The matrix uses m squared doubles for m active constraints.
inline bool solveDense(std::vector<double>& A, std::vector<double>& v, int m) {
  for (double x : A) if (!std::isfinite(x)) return false;
  for (double x : v) if (!std::isfinite(x)) return false;
  for (int col = 0; col < m; ++col) {
    int piv = col;
    double best = std::fabs(A[(size_t)col * m + col]);
    for (int r = col + 1; r < m; ++r) {
      const double cand = std::fabs(A[(size_t)r * m + col]);
      if (cand > best) { best = cand; piv = r; }
    }
    if (!std::isfinite(best) || best < 1e-300) return false;
    if (piv != col) {
      for (int c = 0; c < m; ++c) std::swap(A[(size_t)col * m + c], A[(size_t)piv * m + c]);
      std::swap(v[(size_t)col], v[(size_t)piv]);
    }
    const double d = A[(size_t)col * m + col];
    for (int r = col + 1; r < m; ++r) {
      const double f = A[(size_t)r * m + col] / d;
      if (f == 0.0) continue;
      for (int c = col; c < m; ++c) A[(size_t)r * m + c] -= f * A[(size_t)col * m + c];
      v[(size_t)r] -= f * v[(size_t)col];
    }
  }
  for (int r = m - 1; r >= 0; --r) {
    double acc = v[(size_t)r];
    for (int c = r + 1; c < m; ++c) acc -= A[(size_t)r * m + c] * v[(size_t)c];
    v[(size_t)r] = acc / A[(size_t)r * m + r];
    if (!std::isfinite(v[(size_t)r])) return false;
  }
  return true;
}

// One projection pass over the violated chiral centres. `quad` is 4 atom indices per centre,
// `orient` its reference handedness, `buffer` the model's tolerance (0.6155 for protenix2).
// Adds the step into `delta`, which is 3 doubles an atom, as Protenix's _project returns delta_x.
// Return the active count or -1 on failure. The caller discards a failed step.
inline int projectChirality(const double* coords, size_t atoms,
                            const int* quad, const double* orient, size_t centres,
                            double buffer, double* delta, double eps = 1e-8) {
  std::vector<Dihedral> d(centres);
  std::vector<int> live;
  live.reserve(centres);
  for (size_t c = 0; c < centres; ++c) {
    const int* q = quad + c * 4;
    for (int a = 0; a < 4; ++a) if ((size_t)q[a] >= atoms) return -1;
    d[c] = dihedralPx(coords + (size_t)q[0] * 3, coords + (size_t)q[1] * 3,
                      coords + (size_t)q[2] * 3, coords + (size_t)q[3] * 3);
    // value = phi * orientation - buffer, active where it is negative
    const double value = d[c].phi * orient[c] - buffer;
    if (!std::isfinite(value)) return -1;
    if (value < 0.0) live.push_back((int)c);
  }
  const int m = (int)live.size();
  if (m == 0) return 0;

  // J J^T over shared atoms, and v
  std::vector<double> A((size_t)m * m, 0.0), v((size_t)m, 0.0);
  for (int a = 0; a < m; ++a) {
    const int ca = live[(size_t)a];
    v[(size_t)a] = d[ca].phi * orient[ca] - buffer;
    // the gradient carries the orientation, as grad_value = grad * orient
    for (int b = 0; b < m; ++b) {
      const int cb = live[(size_t)b];
      double acc = 0.0;
      for (int ia = 0; ia < 4; ++ia)
        for (int ib = 0; ib < 4; ++ib)
          if (quad[(size_t)ca * 4 + ia] == quad[(size_t)cb * 4 + ib])
            for (int c = 0; c < 3; ++c)
              acc += d[ca].g[ia][c] * orient[ca] * d[cb].g[ib][c] * orient[cb];
      A[(size_t)a * m + b] = acc;
    }
    A[(size_t)a * m + a] += eps;
  }

  if (!solveDense(A, v, m)) return -1;           // v now holds lambda

  // dx = -J^T lambda, scattered back onto the atoms
  for (int a = 0; a < m; ++a) {
    const int ca = live[(size_t)a];
    const double lam = v[(size_t)a];
    for (int ia = 0; ia < 4; ++ia) {
      const int atom = quad[(size_t)ca * 4 + ia];
      for (int c = 0; c < 3; ++c)
        delta[(size_t)atom * 3 + c] -= d[ca].g[ia][c] * orient[ca] * lam;
    }
  }
  return m;
}


// ChiralAtomPotential._project's tail (scale_x, default true): after the solve, each chain's
// affected atoms are put back on their ORIGINAL centre and radius of gyration, so a correction
// cannot quietly inflate or shrink a chain. It runs inside every pass, not once at the end, and it
// covers every centre's atoms - including centres that were not violated, which therefore move.
inline void rescaleChains(const double* coords, size_t atoms, const int* quad, size_t centres,
                          const int* chainOf, double* delta) {
  std::vector<char> touched(atoms, 0);
  int chains = 0;
  for (size_t c = 0; c < centres * 4; ++c) {
    const int a = quad[c];
    if (a < 0 || (size_t)a >= atoms) continue;
    touched[(size_t)a] = 1;
    chains = std::max(chains, chainOf[(size_t)a] + 1);
  }
  if (chains <= 0) return;

  std::vector<double> count((size_t)chains, 0.0);
  std::vector<double> csum((size_t)chains * 3, 0.0), nsum((size_t)chains * 3, 0.0);
  for (size_t a = 0; a < atoms; ++a) {
    if (!touched[a]) continue;
    const size_t ch = (size_t)chainOf[a];
    count[ch] += 1.0;
    for (int c = 0; c < 3; ++c) {
      csum[ch * 3 + c] += coords[a * 3 + c];
      nsum[ch * 3 + c] += coords[a * 3 + c] + delta[a * 3 + c];
    }
  }
  std::vector<double> centre((size_t)chains * 3), nCentre((size_t)chains * 3);
  for (int ch = 0; ch < chains; ++ch) {
    const double n = std::max(count[(size_t)ch], 1.0);
    for (int c = 0; c < 3; ++c) {
      centre[(size_t)ch * 3 + c] = csum[(size_t)ch * 3 + c] / n;
      nCentre[(size_t)ch * 3 + c] = nsum[(size_t)ch * 3 + c] / n;
    }
  }

  std::vector<double> rg((size_t)chains, 0.0), nRg((size_t)chains, 0.0);
  for (size_t a = 0; a < atoms; ++a) {
    if (!touched[a]) continue;
    const size_t ch = (size_t)chainOf[a];
    double d0 = 0.0, d1 = 0.0;
    for (int c = 0; c < 3; ++c) {
      const double u = coords[a * 3 + c] - centre[ch * 3 + c];
      const double v = coords[a * 3 + c] + delta[a * 3 + c] - nCentre[ch * 3 + c];
      d0 += u * u;
      d1 += v * v;
    }
    rg[ch] += d0;
    nRg[ch] += d1;
  }
  for (int ch = 0; ch < chains; ++ch) {
    const double n = std::max(count[(size_t)ch], 1.0);
    rg[(size_t)ch] /= n;
    nRg[(size_t)ch] = std::fmax(nRg[(size_t)ch] / n, 1e-12);   // clamp_min(1e-12)
  }

  for (size_t a = 0; a < atoms; ++a) {
    if (!touched[a]) continue;
    const size_t ch = (size_t)chainOf[a];
    const double scale = std::sqrt(rg[ch] / nRg[ch]);
    for (int c = 0; c < 3; ++c) {
      const double nx = (coords[a * 3 + c] + delta[a * 3 + c] - nCentre[ch * 3 + c]) * scale
                      + centre[ch * 3 + c];
      delta[a * 3 + c] = nx - coords[a * 3 + c];
    }
  }
}

// How many centres are violated at these coordinates. For reporting only: projectChiralityPasses
// returns the count at the START of its last pass, which is not what is left when it finishes.
inline int countViolated(const double* coords, const int* quad, const double* orient,
                         size_t centres, double buffer) {
  int n = 0;
  for (size_t c = 0; c < centres; ++c) {
    const int* q = quad + c * 4;
    const Dihedral d = dihedralPx(coords + (size_t)q[0] * 3, coords + (size_t)q[1] * 3,
                                  coords + (size_t)q[2] * 3, coords + (size_t)q[3] * 3);
    if (d.phi * orient[c] - buffer < 0.0) ++n;
  }
  return n;
}

// engine.py _project: outer x inner passes, each re-derived at coords + delta, the correction
// accumulated. Protenix ships 2 x 10. The passes are not one step repeated - every call re-reads
// the dihedrals at the moved coordinates, which is why they converge rather than overshoot.
inline int projectChiralityPasses(const double* coords, size_t atoms,
                                  const int* quad, const double* orient, size_t centres,
                                  const int* chainOf, double buffer, double* delta,
                                  int outer = 2, int inner = 10, bool scaleX = true) {
  if (outer <= 0 || inner <= 0 || centres == 0) return 0;
  std::vector<double> at(atoms * 3), step(atoms * 3);
  int lastLive = 0;
  for (int o = 0; o < outer; ++o) {
    for (int i = 0; i < inner; ++i) {
      for (size_t k = 0; k < atoms * 3; ++k) at[k] = coords[k] + delta[k];
      std::fill(step.begin(), step.end(), 0.0);
      lastLive = projectChirality(at.data(), atoms, quad, orient, centres, buffer, step.data());
      // With only this term projected, a zero step leaves the next pass identical.
      if (lastLive <= 0) return lastLive;
      if (scaleX && chainOf) rescaleChains(at.data(), atoms, quad, centres, chainOf, step.data());
      for (size_t k = 0; k < atoms * 3; ++k) {
        delta[k] += step[k];
        if (!std::isfinite(delta[k])) return -1;
      }
    }
  }
  return lastLive;
}

// ---------------------------------------------------------------- PairwiseDistancePotential
// protenix2's other projected term. potentials.py _get_distance_bounds / _project_masked /
// _project. Three things that reading the formula does not make obvious:
//
//   - the buffers are RELATIVE factors, not distances: lower = lb * (1 - l[state]) and
//     upper = ub * (1 + u[state]). The class default is 0.05; the shipped preset sets 0.00
//   - a clash pair (state 0) has NO upper bound, and the VDW limit RAISES its lower bound. A bond
//     pair gets that same limit as a CEILING on its upper bound instead
//   - clash pairs are never projected. Only angle pairs and then bond pairs are, and the second
//     stage runs at the coordinates the first stage moved. A clash pair can therefore come out of
//     a projection WORSE than it went in, which is Protenix's behaviour and not a mistake here
struct PairBounds {
  std::vector<double> lower, upper;    // upper is INFINITY for a clash pair
  std::vector<int> state;              // 0 clash, 1 bond, 2 angle, 3 both
};

inline PairBounds pairBounds(const int* idx, size_t pairs, const double* lbBase, const double* ubBase,
                             const int* isBond, const int* isAngle, const double* radius,
                             double bBuf, double aBuf, double cBuf) {
  PairBounds out;
  out.lower.resize(pairs);
  out.upper.resize(pairs);
  out.state.resize(pairs);
  const double minBA = std::min(bBuf, aBuf);
  const double lTable[4] = {cBuf, bBuf, aBuf, minBA};
  const double uTable[4] = {0.0,  bBuf, aBuf, minBA};
  for (size_t m = 0; m < pairs; ++m) {
    const int st = (isBond[m] ? 1 : 0) + (isAngle[m] ? 2 : 0);
    out.state[m] = st;
    const int i = idx[m], j = idx[pairs + m];        // index is [2, M], row-major
    const double vdwLimit = 0.35 + 0.5 * (radius[i] + radius[j]);
    double lo = lbBase[m] * (1.0 - lTable[st]);
    double up = (st == 0) ? INFINITY : ubBase[m] * (1.0 + uTable[st]);
    if (st & 1) up = std::min(up, vdwLimit);         // bond: the limit is a ceiling
    else        lo = std::max(lo, vdwLimit);         // otherwise it is a floor
    out.lower[m] = lo;
    out.upper[m] = up;
  }
  return out;
}

// _project_masked: one class of pairs, only those outside their interval.
inline int projectPairsMasked(const double* coords, size_t atoms, const int* idx, size_t pairs,
                              const PairBounds& b, const int* select, double* delta,
                              double eps = 1e-8) {
  std::vector<int> live;
  std::vector<double> v;
  for (size_t m = 0; m < pairs; ++m) {
    if (!select[m]) continue;
    const int i = idx[m], j = idx[pairs + m];
    double r[3];
    double n2 = 0.0;
    for (int c = 0; c < 3; ++c) { r[c] = coords[(size_t)i * 3 + c] - coords[(size_t)j * 3 + c]; n2 += r[c] * r[c]; }
    const double len = std::max(std::sqrt(n2), 1e-8);          // clamp_min(1e-8)
    if (len < b.lower[m])      { live.push_back((int)m); v.push_back(len - b.lower[m]); }
    else if (len > b.upper[m]) { live.push_back((int)m); v.push_back(len - b.upper[m]); }
  }
  const int m = (int)live.size();
  if (m == 0) return 0;

  // the unit vector along each violated pair: grad is (r_hat, -r_hat) on (i, j)
  std::vector<double> hat((size_t)m * 3);
  for (int a = 0; a < m; ++a) {
    const size_t p = (size_t)live[(size_t)a];
    const int i = idx[p], j = idx[pairs + p];
    double n2 = 0.0, r[3];
    for (int c = 0; c < 3; ++c) { r[c] = coords[(size_t)i * 3 + c] - coords[(size_t)j * 3 + c]; n2 += r[c] * r[c]; }
    const double len = std::max(std::sqrt(n2), 1e-8);
    for (int c = 0; c < 3; ++c) hat[(size_t)a * 3 + c] = r[c] / len;
  }

  // J J^T from the atoms two pairs share. A pair's row is +r_hat on i and -r_hat on j, so a shared
  // atom contributes with the sign of the slot it occupies in each.
  std::vector<double> A((size_t)m * m, 0.0), rhs(v.begin(), v.end());
  for (int a = 0; a < m; ++a) {
    const size_t pa = (size_t)live[(size_t)a];
    const int ia = idx[pa], ja = idx[pairs + pa];
    for (int bb = 0; bb < m; ++bb) {
      const size_t pb = (size_t)live[(size_t)bb];
      const int ib = idx[pb], jb = idx[pairs + pb];
      double acc = 0.0;
      for (int c = 0; c < 3; ++c) {
        const double ha = hat[(size_t)a * 3 + c], hb = hat[(size_t)bb * 3 + c];
        if (ia == ib) acc += ha * hb;
        if (ia == jb) acc -= ha * hb;
        if (ja == ib) acc -= ha * hb;
        if (ja == jb) acc += ha * hb;
      }
      A[(size_t)a * m + bb] = acc;
    }
    A[(size_t)a * m + a] += eps;
  }

  if (!solveDense(A, rhs, m)) return 0;              // rhs now holds lambda

  for (int a = 0; a < m; ++a) {
    const size_t p = (size_t)live[(size_t)a];
    const int i = idx[p], j = idx[pairs + p];
    const double lam = rhs[(size_t)a];
    for (int c = 0; c < 3; ++c) {
      const double h = hat[(size_t)a * 3 + c];
      if ((size_t)i < atoms) delta[(size_t)i * 3 + c] -= h * lam;
      if ((size_t)j < atoms) delta[(size_t)j * 3 + c] += h * lam;
    }
  }
  return m;
}

// _project: angle pairs, then bond pairs AT the moved coordinates, the two deltas summed.
inline int projectPairs(const double* coords, size_t atoms, const int* idx, size_t pairs,
                        const PairBounds& b, const int* isBond, const int* isAngle, double* delta) {
  std::vector<double> dAngle(atoms * 3, 0.0);
  const int nA = projectPairsMasked(coords, atoms, idx, pairs, b, isAngle, dAngle.data());

  std::vector<double> moved(atoms * 3);
  for (size_t k = 0; k < atoms * 3; ++k) moved[k] = coords[k] + dAngle[k];
  std::vector<double> dBond(atoms * 3, 0.0);
  const int nB = projectPairsMasked(moved.data(), atoms, idx, pairs, b, isBond, dBond.data());

  for (size_t k = 0; k < atoms * 3; ++k) delta[k] += dAngle[k] + dBond[k];
  return nA + nB;
}



// engine.py _project in full: outer { each term in turn { inner passes } }, chirality before
// pairwise distances (its sort key is 0 against 1), every pass re-derived at coords + delta.
//
// The order is not cosmetic. Chirality's ten passes run first and move atoms; the pairwise passes
// then start from those positions, and on the second outer pass chirality sees what pairwise did.
// Running each term's twenty passes separately would be a different computation.
struct PairTables {
  const int* idx = nullptr;            // [2, M]: every i, then every j
  size_t pairs = 0;
  const int* isBond = nullptr;
  const int* isAngle = nullptr;
  bool any() const { return idx && pairs > 0 && isBond && isAngle; }
};

inline int projectAll(const double* coords, size_t atoms,
                      const int* quad, const double* orient, size_t centres, const int* chainOf,
                      double chiralBuffer, const PairTables& pt, const PairBounds* pb,
                      double* delta, int outer = 2, int inner = 10, bool scaleX = true) {
  if (outer <= 0 || inner <= 0) return 0;
  std::vector<double> at(atoms * 3), step(atoms * 3);
  int live = 0;
  for (int o = 0; o < outer; ++o) {
    if (centres > 0)
      for (int i = 0; i < inner; ++i) {
        for (size_t k = 0; k < atoms * 3; ++k) at[k] = coords[k] + delta[k];
        std::fill(step.begin(), step.end(), 0.0);
        const int n = projectChirality(at.data(), atoms, quad, orient, centres, chiralBuffer, step.data());
        if (!n) continue;
        live = n;
        if (scaleX && chainOf) rescaleChains(at.data(), atoms, quad, centres, chainOf, step.data());
        for (size_t k = 0; k < atoms * 3; ++k) delta[k] += step[k];
      }
    if (pt.any() && pb)
      for (int i = 0; i < inner; ++i) {
        for (size_t k = 0; k < atoms * 3; ++k) at[k] = coords[k] + delta[k];
        std::fill(step.begin(), step.end(), 0.0);
        if (!projectPairs(at.data(), atoms, pt.idx, pt.pairs, *pb, pt.isBond, pt.isAngle, step.data())) continue;
        for (size_t k = 0; k < atoms * 3; ++k) delta[k] += step[k];
      }
  }
  return live;
}

// One layout per input table. Keep all named atoms, even those in satisfied rows.
// Dense-slot order preserves the original order of the per-chain reductions.
struct Layout {
  std::vector<int> slot, quad, chain;
  // protenix2's other projected term shares this compacted space: its pairs are the same atoms
  // numbered the same way, so one slot set serves both and the two can be interleaved as its
  // engine interleaves them. pairIdx is [2, M] in dense slots on the way in, compacted indices
  // after init.
  std::vector<int> pairIdx, pairIsBond, pairIsAngle;
  PairBounds pairBounds;
  bool pairs = false;

  bool init(const std::vector<int>& keys, int dense, const int* asym, size_t tokens) {
    return init(keys, std::vector<int>(), dense, asym, tokens);
  }

  bool init(const std::vector<int>& keys, const std::vector<int>& pairSlots, int dense,
            const int* asym, size_t tokens) {
    if (!asym || dense <= 0 || keys.size() % 4) return false;
    if (pairSlots.size() % 2) return false;
    slot = keys;
    // the pair atoms belong in the slot set too, or a pair could name an atom the projection does
    // not carry and the compaction would place it nowhere
    slot.insert(slot.end(), pairSlots.begin(), pairSlots.end());
    std::sort(slot.begin(), slot.end());
    slot.erase(std::unique(slot.begin(), slot.end()), slot.end());
    chain.resize(slot.size());
    for (size_t i = 0; i < slot.size(); ++i) {
      const size_t t = (size_t)slot[i] / (size_t)dense;
      if (slot[i] < 0 || t >= tokens || asym[t] < 0) return false;
      chain[i] = asym[t];
    }
    quad.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i)
      quad[i] = (int)(std::lower_bound(slot.begin(), slot.end(), keys[i]) - slot.begin());
    pairIdx.resize(pairSlots.size());
    for (size_t i = 0; i < pairSlots.size(); ++i)
      pairIdx[i] = (int)(std::lower_bound(slot.begin(), slot.end(), pairSlots[i]) - slot.begin());
    pairs = !pairIdx.empty();
    return true;
  }

  // Reuse the two buffers across samples. Commit only a complete, finite projection.
  bool apply(float* x, const std::vector<double>& sign, double buffer,
             std::vector<double>& coords, std::vector<double>& delta) const {
    if (sign.size() * 4 != quad.size()) return false;
    coords.resize(slot.size() * 3);
    for (size_t i = 0; i < slot.size(); ++i)
      for (size_t c = 0; c < 3; ++c) coords[3 * i + c] = x[3 * (size_t)slot[i] + c];
    delta.assign(coords.size(), 0.0);
    if (pairs) {
      // engine.py _project: outer { chirality's inner passes, then the pairwise ones }, so each
      // term starts from where the other left the atoms. Running the two separately would differ.
      PairTables pt;
      pt.idx = pairIdx.data();
      pt.pairs = pairIdx.size() / 2;
      pt.isBond = pairIsBond.data();
      pt.isAngle = pairIsAngle.data();
      if (projectAll(coords.data(), slot.size(), quad.data(), sign.data(), sign.size(),
                     chain.data(), buffer, pt, &pairBounds, delta.data()) < 0) return false;
    } else if (projectChiralityPasses(coords.data(), slot.size(), quad.data(), sign.data(),
                                      sign.size(), chain.data(), buffer, delta.data()) < 0) {
      return false;
    }
    for (size_t k = 0; k < coords.size(); ++k) {
      coords[k] += delta[k];
      if (!std::isfinite(coords[k]) || std::fabs(coords[k]) > std::numeric_limits<float>::max()) return false;
    }
    for (size_t i = 0; i < slot.size(); ++i)
      for (size_t c = 0; c < 3; ++c) x[3 * (size_t)slot[i] + c] = (float)coords[3 * i + c];
    return true;
  }
};

}  // namespace pxproject
}  // namespace lf
