// boltz2's `force`: the sampler steered toward a forced contact, transcribed from genuine Boltz-2 2.2.1
// (boltz/model/modules/diffusionv2.py AtomDiffusion.sample and boltz/model/potentials/potentials.py
// Potential.compute_gradient / FlatBottomPotential / ContactPotentital / schedules.py). Included from sampler.cuh
// inside the LF_SAMPLER_OPTIONS_ONLY guard: it uses M, scratch, STREAM and CK.
//
// Each step, after the denoiser and before the Euler update, Boltz runs num_gd_steps (20) plain gradient-descent
// iterations on the DENOISED estimate, taking a potential's term only on every guidance_interval-th iteration (the
// contact term's interval is 4, so 5 of the 20), then adds the accumulated update to the estimate:
//
//   update = 0
//   repeat 20:  if (it % 4 == 0) g = weight * dEnergy/dx, measured at (estimate + update);  update -= g
//   estimate += update
//
// Boltz skips the whole update on the final step (step_idx < num_sampling_steps - 1).
//
// One constraint row is the cartesian product of the two tokens' atoms in ONE union group (constraints.h
// boltz2ForcePairs), and the group is weighed by a softmax, so the force is shared across the product rather than
// applied to any one atom pair. For a 9-atom and a 6-atom residue that is 54 pairs, and with union_lambda 0 at the
// first step each carries a fifty-fourth - which is why Boltz's forced contact is a nudge of about 0.12 Angstrom an
// iteration, not a Angstrom. Reproducing that is the point of this file.
//
// Per group g, exactly as Potential.compute_gradient has it:
//   negExp_p   = exp(-union_lambda * E_p)
//   Z_g        = sum of negExp over the group
//   softmax_p  = negExp_p / Z_g          (0 where Z_g is 0, as Boltz guards it)
//   f_g        = sum of E_p * softmax_p over the group
//   dSoftmax_p = dEnergy_p * softmax_p * (1 + union_lambda * (E_p - f_g))
// and dSoftmax_p is scattered onto the pair's two atoms along +/- the unit vector between them.
//
// E and dEnergy are FlatBottomPotential's, including its negation branch: a NEGATED pair keeps (-inf, threshold], so
// it is penalised above the threshold and pulled together; a non-negated one has its bound swapped into [threshold,
// +inf), so it is penalised below and pushed apart. Boltz sets contact_negation_mask true on every forced pair, so a
// job's maxDistance is the negated case, however the name reads. Both branches are here because Boltz has both.
//
// Schedules over steering_t = 1 - step_idx / num_sampling_steps (linear in step index, NOT in sigma):
//   guidance_weight  PiecewiseStepFunction([0.25, 0.75], [0, 0.5, 1.0])  - 1.0, then 0.5, then 0 over the last quarter
//   union_lambda     ExponentialInterpolation(8 -> 0, alpha -2)          - 0 at the first step, 8 at the last
#pragma once
#include "pxproject.cuh"
#include <chrono>

namespace lf::force {

constexpr int GD_STEPS = 20;          // steering_args["num_gd_steps"]
constexpr int GUIDANCE_INTERVAL = 4;  // ContactPotentital's guidance_interval

struct Pairs {
  std::vector<int> a, b;              // atom slots
  std::vector<float> bound;
  std::vector<int> group;             // contiguous from 0
  std::vector<char> negated;
  int groups = 0;
  bool any = false;
};

// Is a forced constraint present? Read before the sampler builds anything, to keep the captured-graph loop off
// (sampler.cuh's loopPath), since the update runs on the host.
// A batch may come from a featuriser built with different switches. Each
// reader must honor its own opt-in even when the other one enabled this file.
inline bool active() { return LF_BOLTZ2_FORCE && M.has("batch.forcePairs") && M.len("batch.forcePairs") >= 2; }

// The forced pairs, built once a job (known by its segment's own id, as in constraints.cuh: a served job reuses the slot).
inline const Pairs& pairs() {
  static const Pairs NONE;
  if (!active()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS Pairs held;
  const long id = M.segs[M.at("batch.forcePairs").seg].id;
  if (seen == id) return held;
  seen = -1;          // (a job refused below leaves no half-read table behind)
  held = Pairs{};

  const float* pr = M.f("batch.forcePairs");
  const float* th = M.f("batch.forcePairThreshold");
  const float* gr = M.f("batch.forcePairGroup");
  const float* ng = M.f("batch.forcePairNegation");
  const size_t n = M.len("batch.forcePairThreshold");
  if (M.len("batch.forcePairs") != 2 * n || M.len("batch.forcePairGroup") != n ||
      M.len("batch.forcePairNegation") != n) {
    lfFailJob("boltz2 force: the forced-constraint tables disagree on their length");
  }
  const size_t slots = (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense");
  for (size_t k = 0; k < n; ++k) {
    const long long ia = (long long)pr[2 * k], ib = (long long)pr[2 * k + 1], g = (long long)gr[k];
    if (ia < 0 || ib < 0 || (size_t)ia >= slots || (size_t)ib >= slots || g < 0 || (size_t)g >= n) {
      lfFailJob("boltz2 force: pair " + std::to_string(k) + " names atom slots " + std::to_string(ia) + " and " + std::to_string(ib) +
                " of " + std::to_string(slots) + ", group " + std::to_string(g));
    }
    held.a.push_back((int)ia);
    held.b.push_back((int)ib);
    held.bound.push_back(th[k]);
    held.group.push_back((int)g);
    held.negated.push_back(ng[k] != 0.f ? 1 : 0);
    held.groups = std::max(held.groups, (int)g + 1);
  }
  held.any = !held.a.empty();
  seen = id;
  printf("boltz2 force: %zu forced atom pair(s) in %d group(s) steered on the denoised estimate (num_gd_steps %d,"
         " interval %d, weight 1.0/0.5/0 and union_lambda 0->8 across the schedule)\n",
         held.a.size(), held.groups, GD_STEPS, GUIDANCE_INTERVAL);
  return held;
}

// PiecewiseStepFunction(thresholds=[0.25, 0.75], values=[0.0, 0.5, 1.0]) - the first threshold t does not exceed
inline double guidanceWeight(double t) { return t > 0.75 ? 1.0 : t > 0.25 ? 0.5 : 0.0; }
// ExponentialInterpolation(start=8, end=0, alpha=-2): start + (end - start) * (exp(alpha t) - 1) / (exp(alpha) - 1)
inline double unionLambda(double t) {
  const double a = -2.0;
  return 8.0 + (0.0 - 8.0) * (std::exp(a * t) - 1.0) / (std::exp(a) - 1.0);
}
inline double steeringT(int step, int steps) { return 1.0 - (double)(step - 1) / (double)steps; }

// 2.0 A is both models' own buffer; --define=LF_PHYS_GUIDE_BUFFER=<A> moves it, for a test that
// needs the term to actually bite on a pair the network already places correctly.
#ifndef LF_PHYS_GUIDE_BUFFER
#define LF_PHYS_GUIDE_BUFFER 2.0
#endif

// ---------------------------------------------------------------- the two models' constants
// Boltz-2's are get_potentials (boltz/model/potentials/potentials.py); Protenix-2's are its
// shipped preset, model_configs["sample_diffusion"]["guidance"] in configs/configs_base.py.
//
// 🔴 PROTENIX'S CLASS DEFAULTS ARE NOT WHAT IT RUNS. potentials.py gives ChiralAtomPotential a
// buffer of 0.34906; the preset overrides it to 0.6155 and sets its weight to 0, so Protenix
// ships chirality switched off. Read the preset, not the class.
//
// 🔴 AND ITS WHOLE GUIDANCE SHIPS DISABLED: that preset has enable=False, so Protenix-2 steers
// nothing unless a caller turns it on.
struct ModelGuidance {
  double connWeight, connBuffer;
  double chiralWeight, chiralBuffer;
  double stereoWeight, stereoBuffer;
  double vdwWeight, vdwBuffer;
  int connInterval, chiralInterval, stereoInterval, vdwInterval;
  bool vdwVina;        // Protenix's Vina energy rather than Boltz's flat bottom
  bool vdwScheduled;   // Boltz's steric weight falls to 0 past t = 0.4; Protenix's is constant
  bool chiralProject;  // chirality enforced by projection (protenix2) rather than by gradient
  // Add new fields HERE, at the end, and at the end of both initialisers below. Adding this one in
  // the middle while appending its value swapped vdwScheduled and chiralProject in both rows: Boltz
  // silently ran the projection and lost its steric schedule, and only a print of what the
  // projection did caught it.
};

//                  conn w/buf          chiral w/buf     stereo w/buf     vdw w/buf  intervals    vina  sched  project
inline constexpr ModelGuidance BOLTZ2_GUIDANCE = {
    0.15, LF_PHYS_GUIDE_BUFFER, 0.10, 0.52360, 0.05, 0.52360, 0.125, 0.225, 1, 1, 1, 5, false, true,  false};
inline constexpr ModelGuidance PROTENIX2_GUIDANCE = {
    0.15, 2.0,                  0.00, 0.6155,  0.25, 0.52360, 0.1,   0.225, 1, 1, 1, 1, true,  false, true};

// Which model's column to use. The batch says so, because one program folds for either and a
// build switch would have made it use one model's constants for the other.
inline const ModelGuidance& guide() {
  if (M.has("batch.guidanceModel") && M.len("batch.guidanceModel") >= 1 && M.f("batch.guidanceModel")[0] >= 0.5f)
    return PROTENIX2_GUIDANCE;
  return BOLTZ2_GUIDANCE;
}

// ---------------------------------------------------------------- inter-chain covalent bonds
// boltz/model/potentials/potentials.py ConnectionsPotential and protenix/tfg/potentials.py
// InterchainBondPotential, which agree:
//
//   E = k * max(0, d - BUFFER),  k = 1,  BUFFER = 2.0 A,  weight 0.15, every iteration
//
// No union grouping and no negation, so a pair's gradient is its own: unit vector along the
// pair, scaled by 1 where it is too far apart and 0 where it is not. Boltz keeps only bonds
// across two chains (the featuriser applies that filter; constraints.h interchainBondPairs).

struct Conns { std::vector<int> a, b; bool any = false; };

// ---------------------------------------------------------------- stereocentres
// boltz/model/potentials/potentials.py ChiralAtomPotential and protenix/tfg/potentials.py's of
// the same name. Four atoms a centre and the sign its reference conformer takes; the dihedral is
// held on the side of that sign, no nearer zero than the buffer.
//
//   buffer 0.52360 rad (30 degrees; an ideal centre measures 0.6155), weight 0.10, every iteration
//
// The featuriser measures the sign on refPos with the same quadruple ordering used here, so the
// constraint means "keep the reference handedness" whatever the ordering convention. Boltz indexes
// from RDKit's chiral tags instead, so this is an equivalent constraint, not the same table.
// Protenix ships this term at gradient weight 0 and enforces it by projection (pxproject.cuh), so
// its jobs do carry the table - PLUMB's merged note said they carry none, which was true until the
// projection existed.

struct Chirals { std::vector<int> q; std::vector<float> sign; bool any = false; };

// ---------------------------------------------------------------- stereo double bonds
// boltz/model/potentials/potentials.py StereoBondPotential and protenix/tfg/potentials.py's of the
// same name, on the ABSOLUTE dihedral across a double bond:
//
//   reference trans -> |phi| held in [pi - buffer, +inf)
//   reference cis   -> |phi| held in (-inf, buffer]
//
// k = 1, buffer 0.52360 rad, Boltz-2's weight 0.05. (Protenix takes the same bound at weight 0.25: not applied here.)
//
// AbsDihedralPotential takes |phi| and flips the gradient where phi was negative, which is the only
// difference from the signed form the chirality term uses.

struct Stereos { std::vector<int> q; std::vector<float> trans; bool any = false; };

// ---------------------------------------------------------------- steric overlap
// boltz/model/potentials/potentials.py VDWOverlapPotential. Protenix's steric term is a different
// function (VinaStericPotential, two Gaussians and a quadratic), so this is Boltz-2's alone.
// Protenix-2's own steric term, VinaStericPotential (protenix/tfg/potentials.py), on the SAME
// pairs and the same threshold as Boltz's: cross-chain, chains a bond joins excluded whole, single-
// atom chains dropped, a pair evaluated only where d < (r_a + r_b) * (1 - buffer). Only the energy
// differs, and it is AutoDock Vina's, on the surface distance s = d - (r_a + r_b):
//
//   g1  = -0.0356 * exp(-(s / 0.5)^2)
//   g2  = -0.00516 * exp(-((s - 3) / 2)^2)
//   rep =  0.840 * s^2   where s < 0
//
// The batch says which model it is (batch.guidanceModel), so one program folds for either; a
// build switch would have made it use Protenix's energy for Boltz-2 as well (PLUMB, 8147025358).
//
// 🔴 ITS ENERGY IS DISCONTINUOUS AT THE THRESHOLD, and faithfully so: g1 and g2 are non-zero for
// s > 0, but a pair beyond the threshold is not evaluated at all, so the energy steps there. That
// is Protenix's own behaviour, not a transcription slip.

// (conns() is defined below: the steric term reads it to leave covalently joined chains alone)
inline const Conns& conns();

struct Vdw {
  std::vector<float> radius;          // a dense slot's radius, 0 where it holds no atom
  std::vector<int> chain;             // ...and its chain, -1 where none
  std::vector<char> chainBig;         // a chain holding more than one atom (Boltz drops single ions)
  std::vector<char> joined;           // chain pairs a covalent bond joins, flattened
  std::vector<int> live;              // the slots that hold an atom
  int chains = 0;
  double cell = 5.0;                  // the grid's cell, at least the largest bound
  bool any = false;
};

inline bool vdwActive() { return LF_PHYS_GUIDE && M.has("batch.vdwRadius") && M.len("batch.vdwRadius") > 0; }

inline const Vdw& vdw() {
  static const Vdw NONE;
  if (!vdwActive()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS Vdw held;
  const long id = M.segs[M.at("batch.vdwRadius").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Vdw{};

  const float* r = M.f("batch.vdwRadius");
  const size_t slots = M.len("batch.vdwRadius");
  const int dense = (int)M.meta("batch.dense"), tokens = (int)M.meta("batch.tokens");
  if (dense <= 0 || tokens <= 0 || slots != (size_t)tokens * (size_t)dense) lfFailJob("steric overlap: the radii do not match the batch's atom slots");
  const int* asym = M.i("batch.asymId");

  held.radius.assign(r, r + slots);
  held.chain.assign(slots, -1);
  double biggest = 0;
  for (size_t sl = 0; sl < slots; ++sl) {
    if (!(held.radius[sl] > 0)) continue;
    held.chain[sl] = asym[sl / (size_t)dense];
    held.chains = std::max(held.chains, held.chain[sl] + 1);
    held.live.push_back((int)sl);
    biggest = std::max(biggest, (double)held.radius[sl]);
  }
  if (held.live.empty() || held.chains <= 1) { seen = id; return held; }   // (one chain: no cross-chain pair)

  held.chainBig.assign((size_t)held.chains, 0);
  int occupied = 0;
  {
    std::vector<int> count((size_t)held.chains, 0);
    for (int sl : held.live) count[(size_t)held.chain[sl]] += 1;
    for (int c = 0; c < held.chains; ++c)
      if (count[(size_t)c] > 1) { held.chainBig[(size_t)c] = 1; ++occupied; }
  }
  // The exported IDs can start at 1, so a single eligible chain may occupy two slots.
  if (occupied < 2) { seen = id; return held; }

  // chains a covalent bond joins are left alone, as Boltz leaves them
  held.joined.assign((size_t)held.chains * (size_t)held.chains, 0);
  size_t eligible = (size_t)occupied * (occupied - 1) / 2;
  const Conns& c = conns();
  for (size_t k = 0; k < c.a.size(); ++k) {
    const int ca = (size_t)c.a[k] < slots ? held.chain[(size_t)c.a[k]] : -1;
    const int cb = (size_t)c.b[k] < slots ? held.chain[(size_t)c.b[k]] : -1;
    if (ca < 0 || cb < 0 || ca == cb || !held.chainBig[(size_t)ca] || !held.chainBig[(size_t)cb]) continue;
    if (!held.joined[(size_t)ca * held.chains + cb]) --eligible;
    held.joined[(size_t)ca * held.chains + cb] = 1;
    held.joined[(size_t)cb * held.chains + ca] = 1;
  }
  if (!eligible) { seen = id; return held; }

  held.cell = std::max(2.0 * biggest * (1.0 - guide().vdwBuffer), 1.0);
  held.any = true;
  seen = id;
  printf("steric overlap: %zu atom(s) across %d chains checked for clashes, %s (buffer %.3f, weight %.3f, every %d iterations)\n",
         held.live.size(), occupied, guide().vdwVina ? "protenix2's Vina terms" : "boltz2's flat bottom",
         guide().vdwBuffer, guide().vdwWeight, guide().vdwInterval);
  return held;
}

// PiecewiseStepFunction(thresholds=[0.4], values=[0.125, 0.0]): values[0] holds while t <= 0.4,
// because Boltz advances only on t > threshold (schedules.py:35). My first version tested t < 0.4
// and so was wrong at exactly 0.4; PLUMB's merge corrected it and that boundary is kept here.
inline double vdwWeight(double t) {
  const auto& g = guide();
  return (!g.vdwScheduled || !(t > 0.4)) ? g.vdwWeight : 0.0;
}

inline bool stereoActive() { return LF_PHYS_GUIDE && M.has("batch.stereoIndex") && M.len("batch.stereoIndex") >= 4; }

inline const Stereos& stereos() {
  static const Stereos NONE;
  if (!stereoActive()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS Stereos held;
  const long id = M.segs[M.at("batch.stereoIndex").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Stereos{};
  const float* ix = M.f("batch.stereoIndex");
  const float* tr = M.f("batch.stereoOrient");
  const size_t n = M.len("batch.stereoOrient");
  if (M.len("batch.stereoIndex") != 4 * n) lfFailJob("stereo bonds: the index and the orientations disagree on their length");
  const size_t slots = (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense");
  for (size_t k = 0; k < n; ++k) {
    for (int c = 0; c < 4; ++c) {
      const long long a = (long long)ix[4 * k + c];
      if (a < 0 || (size_t)a >= slots)
        lfFailJob("stereo bonds: bond " + std::to_string(k) + " names atom slot " + std::to_string(a) +
                  " of " + std::to_string(slots));
      held.q.push_back((int)a);
    }
    held.trans.push_back(tr[k] >= 0.5f ? 1.f : 0.f);
  }
  held.any = !held.trans.empty();
  seen = id;
  printf("stereo bonds: %zu double bond(s) held to their reference geometry (buffer %.5f rad, weight %.2f)\n",
         held.trans.size(), guide().stereoBuffer, guide().stereoWeight);
  return held;
}

// Boltz runs every one of these under its `physical_guidance_update` steering argument, and
// --physical-guidance is that argument here. The featuriser exports a guidance table only when the
// fold asks (af3_export.h), so there is nothing to gate on this side: a job that did not ask
// carries no table, and a job that did carries its own. That is also what keeps an asked job and an
// unasked one byte-identical in a batch or on a server - no state of ours crosses between them.
// protenix2's pairwise distance bounds, as the featuriser exported them.
inline bool pairActive() {
  return LF_PHYS_GUIDE && M.has("batch.pairwiseIndex") && M.len("batch.pairwiseIndex") >= 2 &&
         M.has("batch.pairwiseLower") && M.has("batch.pairwiseUpper") &&
         M.has("batch.pairwiseIsBond") && M.has("batch.pairwiseIsAngle");
}

struct Pairs2 {
  std::vector<int> idx, isBond, isAngle;
  lf::pxproject::PairBounds b;
  bool any = false;
};

inline const Pairs2& pairs2() {
  static Pairs2 held;
  static const void* seen = nullptr;
  const void* id = pairActive() ? (const void*)M.f("batch.pairwiseIndex") : nullptr;
  if (id == seen) return held;
  held = Pairs2();
  seen = id;
  if (!id) return held;
  const size_t two = (size_t)M.len("batch.pairwiseIndex");
  const size_t m = two / 2;
  if (m == 0 || M.len("batch.pairwiseLower") < (int)m) return held;
  const float* ix = M.f("batch.pairwiseIndex");
  const float* lo = M.f("batch.pairwiseLower");
  const float* up = M.f("batch.pairwiseUpper");
  const float* ib = M.f("batch.pairwiseIsBond");
  const float* ia = M.f("batch.pairwiseIsAngle");
  held.idx.resize(two);
  for (size_t k = 0; k < two; ++k) held.idx[k] = (int)ix[k];
  held.isBond.resize(m);
  held.isAngle.resize(m);
  // the bounds come already resolved from the featuriser: it applied the buffers and the vdw
  // limits with the component in hand, which is where that knowledge is
  held.b.lower.resize(m);
  held.b.upper.resize(m);
  held.b.state.resize(m);
  for (size_t k = 0; k < m; ++k) {
    held.isBond[k] = ib[k] > 0.5f;
    held.isAngle[k] = ia[k] > 0.5f;
    held.b.lower[k] = (double)lo[k];
    held.b.upper[k] = ib[k] > 0.5f || ia[k] > 0.5f ? (double)up[k] : INFINITY;   // a clash pair has no ceiling
    held.b.state[k] = (held.isBond[k] ? 1 : 0) + (held.isAngle[k] ? 2 : 0);
  }
  held.any = true;
  printf("pairwise distances: %zu pair(s) held to their component's bounds (protenix2's projection)\n", m);
  return held;
}

inline bool chiralActive() { return LF_PHYS_GUIDE && M.has("batch.chiralIndex") && M.len("batch.chiralIndex") >= 4; }

inline const Chirals& chirals() {
  static const Chirals NONE;
  if (!chiralActive()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS Chirals held;
  const long id = M.segs[M.at("batch.chiralIndex").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Chirals{};

  const float* ix = M.f("batch.chiralIndex");
  const float* sg = M.f("batch.chiralOrient");
  const size_t n = M.len("batch.chiralOrient");
  if (M.len("batch.chiralIndex") != 4 * n) lfFailJob("chirality: the index and the signs disagree on their length");
  const size_t slots = (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense");
  for (size_t k = 0; k < n; ++k) {
    for (int c = 0; c < 4; ++c) {
      const long long a = (long long)ix[4 * k + c];
      if (a < 0 || (size_t)a >= slots)
        lfFailJob("chirality: centre " + std::to_string(k) + " names atom slot " + std::to_string(a) +
                  " of " + std::to_string(slots));
      held.q.push_back((int)a);
    }
    held.sign.push_back(sg[k] >= 0 ? 1.f : -1.f);
  }
  held.any = !held.sign.empty();
  // the family's own tolerance; the batch names it, so a served job cannot take the other's
  seen = id;
  printf("chirality: %zu stereocentre(s) held to their reference handedness (buffer %.5f rad, weight %.2f)\n",
         held.sign.size(), guide().chiralBuffer, guide().chiralWeight);
  // 🔴 A WEIGHT OF 0 DOES NOT MEAN THE MODEL LEAVES CHIRALITY ALONE. Protenix applies this term by
  // projection, not by gradient: ChiralAtomPotential._project (potentials.py:897) solves
  // dx = -J^T (J J^T + eps I)^-1 v over the violated centres, 20 times a step, before the gradient
  // terms, and `weight` scales only the gradient half. pxproject.cuh implements that, and the
  // sampler runs it for this model, so the centres ARE held - just not by anything here.
  if (guide().chiralWeight == 0.0)
    std::fprintf(stderr, "[guide] chirality: gradient weight 0 for this model; the centres are held by the projection instead\n");
  return held;
}

// phi and dphi/dx for one quadruple, as DihedralPotential has them. g is four xyz triples.
inline double dihedral(const double* xi, const double* xj, const double* xk, const double* xl, double* g) {
  double rij[3], rkj[3], rkl[3];
  for (int c = 0; c < 3; ++c) { rij[c] = xi[c] - xj[c]; rkj[c] = xk[c] - xj[c]; rkl[c] = xk[c] - xl[c]; }
  auto cross = [](const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
  };
  auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  double nijk[3], njkl[3], cr[3];
  cross(rij, rkj, nijk); cross(rkj, rkl, njkl); cross(nijk, njkl, cr);
  const double na2 = dot(nijk, nijk), nb2 = dot(njkl, njkl), nkj = std::sqrt(dot(rkj, rkj));
  if (!(na2 > 0) || !(nb2 > 0) || !(nkj > 0)) { for (int c = 0; c < 12; ++c) g[c] = 0; return 0.0; }
  double cosine = dot(nijk, njkl) / std::sqrt(na2 * nb2);
  cosine = cosine < -1.0 + 1e-8 ? -1.0 + 1e-8 : (cosine > 1.0 - 1e-8 ? 1.0 - 1e-8 : cosine);
  const double phi = (dot(rkj, cr) < 0 ? -1.0 : 1.0) * std::acos(cosine);

  const double a = dot(rij, rkj) / (nkj * nkj), b = dot(rkl, rkj) / (nkj * nkj);
  double gi[3], gl[3];
  for (int c = 0; c < 3; ++c) { gi[c] = nijk[c] * (nkj / na2); gl[c] = -njkl[c] * (nkj / nb2); }
  for (int c = 0; c < 3; ++c) {
    g[c] = gi[c];                                   // i
    g[3 + c] = (a - 1.0) * gi[c] - b * gl[c];       // j
    g[6 + c] = (b - 1.0) * gl[c] - a * gi[c];       // k
    g[9 + c] = gl[c];                               // l
  }
  return phi;
}

inline bool connActive() { return LF_PHYS_GUIDE && M.has("batch.connectedPairs") && M.len("batch.connectedPairs") >= 2; }

// Built once a job, known by its segment's own id, as pairs() above is.
inline const Conns& conns() {
  static const Conns NONE;
  if (!connActive()) return NONE;
  static LF_TLS long seen = -1;
  static LF_TLS Conns held;
  const long id = M.segs[M.at("batch.connectedPairs").seg].id;
  if (seen == id) return held;
  seen = -1;
  held = Conns{};

  const float* pr = M.f("batch.connectedPairs");
  const size_t n = M.len("batch.connectedPairs") / 2;
  const size_t slots = (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense");
  for (size_t k = 0; k < n; ++k) {
    const long long ia = (long long)pr[2 * k], ib = (long long)pr[2 * k + 1];
    if (ia < 0 || ib < 0 || (size_t)ia >= slots || (size_t)ib >= slots)
      lfFailJob("physical guidance: bond " + std::to_string(k) + " names atom slots " + std::to_string(ia) +
                " and " + std::to_string(ib) + " of " + std::to_string(slots));
    held.a.push_back((int)ia);
    held.b.push_back((int)ib);
  }
  held.any = !held.a.empty();
  seen = id;
  printf("physical guidance: %zu inter-chain bond(s) held under %.1f A while sampling (weight %.2f, every iteration)\n",
         held.a.size(), guide().connBuffer, guide().connWeight);
  return held;
}

// (whether the job has anything for guideContacts to do: the sampler's captured loop cannot stop for it)
inline bool guided() { return active() || connActive() || chiralActive() || stereoActive() || vdwActive(); }

// The denoised estimate with the forced contacts stepped toward their bound. A copy in scratch - `d` is the
// denoiser's - or `d` itself where there is nothing to do.
inline const float* guideContacts(const float* d, size_t atoms, int step, int steps, int ns) {
  const Pairs& p = pairs();
  const Conns& c = conns();
  const Chirals& ch = chirals();
  const Stereos& st = stereos();
  const Vdw& vd = vdw();
  if (step >= steps) return d;                    // (Boltz: step_idx < num_sampling_steps - 1)
  const double t = steeringT(step, steps), w = guidanceWeight(t), lambda = unionLambda(t);
  // the contacts fall silent over the last quarter of the schedule; the bonds and centres do not
  const bool doContacts = p.any && w > 0;
  const double wVdw = vdwWeight(t);
  const bool doVdw = vd.any && wVdw > 0;
  if (!doContacts && !c.any && !ch.any && !st.any && !doVdw) return d;
  for (size_t k = 0; k < ch.q.size(); ++k)
    if ((size_t)ch.q[k] >= atoms) lfFailJob("chirality: a centre lies outside the sampler's atoms");
  for (size_t k = 0; k < st.q.size(); ++k)
    if ((size_t)st.q[k] >= atoms) lfFailJob("stereo bonds: a bond lies outside the sampler's atoms");
  for (size_t k = 0; k < p.a.size(); ++k)
    if ((size_t)p.a[k] >= atoms || (size_t)p.b[k] >= atoms) lfFailJob("boltz2 force: a pair lies outside the sampler's atoms");
  for (size_t k = 0; k < c.a.size(); ++k)
    if ((size_t)c.a[k] >= atoms || (size_t)c.b[k] >= atoms) lfFailJob("physical guidance: a bond lies outside the sampler's atoms");

  const size_t n3 = atoms * 3, all3 = n3 * (size_t)ns, np = p.a.size();
  const auto tg0 = std::chrono::steady_clock::now();
  float* g = scratch<float>("sample.guided", all3);
  std::vector<float> host(all3);
  CK(cudaMemcpyAsync(host.data(), d, all3 * 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));

  std::vector<double> upd(n3), grad(n3), E(np), dE(np), negExp(np), soft(np), unit(np * 3), Z, F;

  // protenix2 enforces chirality by projection, not by gradient, and its preset gives the gradient
  // weight 0 - so for that model this IS the term, and without it the centres are not held at all.
  // engine.py projects x0 BEFORE the gradient refinement, so this runs outside the iteration loop.
  std::vector<int> chainOf;
  std::vector<double> pOrient, px, pdelta;
  if (guide().chiralProject && ch.any) {
    const int dense = (int)M.meta("batch.dense");
    const int* asym = M.has("batch.asymId") ? M.i("batch.asymId") : nullptr;
    if (asym && dense > 0) {
      chainOf.assign(atoms, 0);
      for (size_t a = 0; a < atoms; ++a) chainOf[a] = asym[a / (size_t)dense];
      pOrient.assign(ch.sign.begin(), ch.sign.end());
      px.assign(n3, 0.0);
      pdelta.assign(n3, 0.0);
    }
  }

  for (int s = 0; s < ns; ++s) {
    float* x = host.data() + (size_t)s * n3;
    std::fill(upd.begin(), upd.end(), 0.0);

    if (!chainOf.empty()) {
      double spentThisCall = 0.0;
      for (size_t k = 0; k < n3; ++k) px[k] = (double)x[k];
      std::fill(pdelta.begin(), pdelta.end(), 0.0);
      const int before = lf::pxproject::countViolated(px.data(), ch.q.data(), pOrient.data(),
                                                      pOrient.size(), guide().chiralBuffer);
      const auto t0 = std::chrono::steady_clock::now();
      // engine.py's own order: outer { chirality's inner passes, then the pairwise ones }, so each
      // term starts from where the other left the atoms. Two separate loops would differ.
      const Pairs2& p2 = pairs2();
      lf::pxproject::PairTables pt;
      if (p2.any) {
        pt.idx = p2.idx.data();
        pt.pairs = p2.isBond.size();
        pt.isBond = p2.isBond.data();
        pt.isAngle = p2.isAngle.data();
      }
      lf::pxproject::projectAll(px.data(), atoms, ch.q.data(), pOrient.data(), pOrient.size(),
                                chainOf.data(), guide().chiralBuffer, pt, p2.any ? &p2.b : nullptr,
                                pdelta.data());
      spentThisCall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double moved = 0.0;
      for (size_t k = 0; k < n3; ++k) moved = std::fmax(moved, std::fabs(pdelta[k]));
      for (size_t k = 0; k < n3; ++k) px[k] += pdelta[k];
      // Count again at the moved coordinates. The solver's own return is the count at the START of
      // its last pass, before that pass corrected anything, so reporting it overstates what is left.
      const int after = lf::pxproject::countViolated(px.data(), ch.q.data(), pOrient.data(),
                                                     pOrient.size(), guide().chiralBuffer);
      for (size_t k = 0; k < n3; ++k) x[k] = (float)px[k];
      // How often this runs decides whether the cost is believable: one call is 20 dense solves of
      // (violated x violated), so a fold that looks cheap may simply not be doing the work.
      static int calls = 0, saidFirst = 0;
      static double spent = 0.0;
      ++calls;
      spent += spentThisCall;
      if (!saidFirst) {
        saidFirst = 1;
        std::fprintf(stderr,
                     "[guide] chirality projection: %zu centre(s), %d violated before and %d after "
                     "%d passes, largest atom move %.4f A\n",
                     pOrient.size(), before, after, 2 * 10, moved);
      }
      // Every 100th call only (a fold makes about 150): the cost is worth seeing, but not once a diffusion step.
      if (calls % 100 == 0)
        std::fprintf(stderr, "[guide] chirality projection: %d call(s), %.2f s in the solver\n",
                     calls, spent);
    }

    for (int it = 0; it < GD_STEPS; ++it) {
      const bool contactIt = doContacts && (it % GUIDANCE_INTERVAL) == 0;
      const bool connIt = c.any && (it % guide().connInterval) == 0;
      const bool chiralIt = ch.any && (it % guide().chiralInterval) == 0;
      const bool stereoIt = st.any && (it % guide().stereoInterval) == 0;
      const bool vdwIt = doVdw && (it % guide().vdwInterval) == 0;
      if (!contactIt && !connIt && !chiralIt && !stereoIt && !vdwIt) continue;   // (nothing of ours)
      std::fill(grad.begin(), grad.end(), 0.0);
      // the inter-chain bonds first: each pair on its own, no grouping, weight applied here
      if (connIt)
        for (size_t k = 0; k < c.a.size(); ++k) {
          const size_t ia = (size_t)c.a[k] * 3, ib = (size_t)c.b[k] * 3;
          double r[3], len = 0;
          for (int q = 0; q < 3; ++q) {
            r[q] = ((double)x[ia + q] + upd[ia + q]) - ((double)x[ib + q] + upd[ib + q]);
            len += r[q] * r[q];
          }
          len = std::sqrt(len);
          if (!(len > guide().connBuffer) || len <= 0) continue;    // (inside the bound: no energy, no gradient)
          for (int q = 0; q < 3; ++q) {
            const double g1 = guide().connWeight * r[q] / len;      // dE/dd = 1 above the bound
            grad[ia + q] += g1;
            grad[ib + q] -= g1;
          }
        }
      // the stereocentres: a flat bottom on the signed dihedral, weight applied here
      if (chiralIt)
        for (size_t k = 0; k < ch.sign.size(); ++k) {
          const int* q = &ch.q[k * 4];
          double xs[4][3], g[12];
          for (int v = 0; v < 4; ++v)
            for (int cc = 0; cc < 3; ++cc) xs[v][cc] = (double)x[(size_t)q[v] * 3 + cc] + upd[(size_t)q[v] * 3 + cc];
          const double phi = dihedral(xs[0], xs[1], xs[2], xs[3], g);
          const double lo = ch.sign[k] > 0 ? guide().chiralBuffer : -INFINITY;
          const double hi = ch.sign[k] > 0 ? INFINITY : -guide().chiralBuffer;
          const double dE = phi < lo ? -1.0 : (phi > hi ? 1.0 : 0.0);
          if (dE == 0.0) continue;
          for (int v = 0; v < 4; ++v)
            for (int cc = 0; cc < 3; ++cc) grad[(size_t)q[v] * 3 + cc] += guide().chiralWeight * dE * g[v * 3 + cc];
        }
      // the stereo double bonds: a flat bottom on |phi|, the gradient flipped where phi was negative
      if (stereoIt)
        for (size_t k = 0; k < st.trans.size(); ++k) {
          const int* q = &st.q[k * 4];
          double xs[4][3], g[12];
          for (int v = 0; v < 4; ++v)
            for (int cc = 0; cc < 3; ++cc) xs[v][cc] = (double)x[(size_t)q[v] * 3 + cc] + upd[(size_t)q[v] * 3 + cc];
          const double phi = dihedral(xs[0], xs[1], xs[2], xs[3], g);
          const double a = phi < 0 ? -phi : phi;         // (AbsDihedralPotential's variable)
          const double flip = phi < 0 ? -1.0 : 1.0;      // (...and its gradient, flipped below zero)
          const double lo = st.trans[k] > 0 ? 3.14159265358979323846 - guide().stereoBuffer : -INFINITY;
          const double hi = st.trans[k] > 0 ? INFINITY : guide().stereoBuffer;
          const double dE = a < lo ? -1.0 : (a > hi ? 1.0 : 0.0);
          if (dE == 0.0) continue;
          for (int v = 0; v < 4; ++v)
            for (int cc = 0; cc < 3; ++cc)
              grad[(size_t)q[v] * 3 + cc] += guide().stereoWeight * dE * flip * g[v * 3 + cc];
        }
      // steric overlap: every cross-chain pair that is too close, found on a uniform grid
      //
      // Timed because the measurements point here, not at the projection I expected. protenix2's
      // whole guidance costs 1.6-1.9x at 400 to 800 residues and the projection is about 5 points
      // of that; this term runs every iteration for protenix2 where Boltz runs it every fifth, over
      // every pair the cell grid holds. PLUMB asked for the host-to-card move before any new term,
      // and this is the term that move is for.
      const auto tv0 = std::chrono::steady_clock::now();
      if (vdwIt) {
        const size_t nl = vd.live.size();
        double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
        for (size_t u = 0; u < nl; ++u) {
          const size_t sl = (size_t)vd.live[u] * 3;
          for (int cc = 0; cc < 3; ++cc) {
            const double v = (double)x[sl + cc] + upd[sl + cc];
            lo[cc] = std::min(lo[cc], v); hi[cc] = std::max(hi[cc], v);
          }
        }
        // A stray atom stretches the box, so the cells grow until there are at most eight an atom (KITE): a wider cell
        // still holds every candidate in its 27, with more distances to check. Coordinates that are not finite have no
        // cell - min and max step over a NaN - so the term sits that iteration out and the sampler reports them itself.
        double cs = vd.cell, sum = 0;
        for (size_t u = 0; u < nl; ++u)
          for (int cc = 0; cc < 3; ++cc) sum += (double)x[(size_t)vd.live[u] * 3 + cc] + upd[(size_t)vd.live[u] * 3 + cc];
        const bool finite = std::isfinite(sum);
        double want[3] = {1, 1, 1};
        while (finite) {
          for (int cc = 0; cc < 3; ++cc) want[cc] = std::floor((hi[cc] - lo[cc]) / cs) + 1.0;
          if (want[0] * want[1] * want[2] <= std::max(4096.0, 8.0 * (double)nl)) break;
          cs *= 1.25;
        }
        const int dim[3] = {(int)want[0], (int)want[1], (int)want[2]};
        const size_t cells = finite ? (size_t)dim[0] * dim[1] * dim[2] : 0;
        std::vector<int> head(cells, -1), next(nl, -1);
        auto cellOf = [&](size_t u) {
          const size_t sl = (size_t)vd.live[u] * 3;
          int ix[3];
          for (int cc = 0; cc < 3; ++cc) {
            const double v = (double)x[sl + cc] + upd[sl + cc];
            ix[cc] = std::min(dim[cc] - 1, std::max(0, (int)((v - lo[cc]) / cs)));
          }
          return ((size_t)ix[0] * dim[1] + ix[1]) * dim[2] + ix[2];
        };
        for (size_t u = 0; u < nl && finite; ++u) { const size_t cidx = cellOf(u); next[u] = head[cidx]; head[cidx] = (int)u; }
        for (size_t u = 0; u < nl && finite; ++u) {
          const int sa = vd.live[u];
          const int ca = vd.chain[(size_t)sa];
          if (!vd.chainBig[(size_t)ca]) continue;
          int ix[3];
          {
            const size_t sl = (size_t)sa * 3;
            for (int cc = 0; cc < 3; ++cc) {
              const double v = (double)x[sl + cc] + upd[sl + cc];
              ix[cc] = std::min(dim[cc] - 1, std::max(0, (int)((v - lo[cc]) / cs)));
            }
          }
          for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) for (int dz = -1; dz <= 1; ++dz) {
            const int jx = ix[0] + dx, jy = ix[1] + dy, jz = ix[2] + dz;
            if (jx < 0 || jy < 0 || jz < 0 || jx >= dim[0] || jy >= dim[1] || jz >= dim[2]) continue;
            for (int v2 = head[((size_t)jx * dim[1] + jy) * dim[2] + jz]; v2 >= 0; v2 = next[(size_t)v2]) {
              if ((size_t)v2 <= u) continue;                       // (each pair once)
              const int sb = vd.live[(size_t)v2];
              const int cb = vd.chain[(size_t)sb];
              if (ca == cb) continue;                              // (same chain: not Boltz's business here)
              if (!vd.chainBig[(size_t)cb]) continue;
              if (vd.joined[(size_t)ca * vd.chains + cb]) continue;   // (chains a bond joins)
              const double bound = ((double)vd.radius[(size_t)sa] + (double)vd.radius[(size_t)sb]) * (1.0 - guide().vdwBuffer);
              const size_t ia = (size_t)sa * 3, ib = (size_t)sb * 3;
              double r3[3], len = 0;
              for (int cc = 0; cc < 3; ++cc) {
                r3[cc] = ((double)x[ia + cc] + upd[ia + cc]) - ((double)x[ib + cc] + upd[ib + cc]);
                len += r3[cc] * r3[cc];
              }
              len = std::sqrt(len);
              if (!(len < bound) || !(len > 0)) continue;          // (beyond the threshold: not evaluated)
              double dEdd = -1.0;                                  // (Boltz: dE/dd = -1 below the bound)
              if (guide().vdwVina) {
                // Protenix's Vina terms on the surface distance, and their derivatives
                const double sumR = (double)vd.radius[(size_t)sa] + (double)vd.radius[(size_t)sb];
                const double sd = len - sumR;
                const double e1 = -0.0356 * std::exp(-(sd / 0.5) * (sd / 0.5));
                const double e2 = -0.00516 * std::exp(-((sd - 3.0) / 2.0) * ((sd - 3.0) / 2.0));
                dEdd = -2.0 * e1 * (sd / 0.5) * (1.0 / 0.5)
                     + -0.5 * e2 * (sd - 3.0)
                     + (sd < 0 ? 0.840 * 2.0 * sd : 0.0);
              }
              for (int cc = 0; cc < 3; ++cc) {
                const double g1 = wVdw * dEdd * r3[cc] / len;
                grad[ia + cc] += g1;
                grad[ib + cc] -= g1;
              }
            }
          }
        }
      }
      {
        static double stericSpent = 0.0;
        static long stericCalls = 0;
        if (vdwIt) {
          stericSpent += std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
          if (++stericCalls % 200 == 0)
            std::fprintf(stderr, "[guide] steric: %ld pass(es), %.2f s, %zu live atom(s)\n",
                         stericCalls, stericSpent, vd.live.size());
        }
      }
      if (!contactIt) {
        for (size_t i = 0; i < n3; ++i) upd[i] -= grad[i];
        continue;
      }
      // FlatBottomPotential on each pair's distance, measured at the estimate plus the update so far
      for (size_t k = 0; k < np; ++k) {
        const size_t ia = (size_t)p.a[k] * 3, ib = (size_t)p.b[k] * 3;
        double r[3], len = 0;
        for (int c = 0; c < 3; ++c) {
          r[c] = ((double)x[ia + c] + upd[ia + c]) - ((double)x[ib + c] + upd[ib + c]);
          len += r[c] * r[c];
        }
        len = std::sqrt(len);
        for (int c = 0; c < 3; ++c) unit[k * 3 + c] = len > 0 ? r[c] / len : 0.0;
        const double bound = (double)p.bound[k];
        if (p.negated[k]) {           // (-inf, bound]: penalised above it, k = 1
          E[k] = len > bound ? len - bound : 0.0;
          dE[k] = len > bound ? 1.0 : 0.0;
        } else {                      // the bound swapped to [bound, +inf): penalised below it
          E[k] = len < bound ? bound - len : 0.0;
          dE[k] = len < bound ? -1.0 : 0.0;
        }
      }
      // the union softmax over each group, as Potential.compute_gradient has it
      Z.assign((size_t)p.groups, 0.0);
      F.assign((size_t)p.groups, 0.0);
      for (size_t k = 0; k < np; ++k) { negExp[k] = std::exp(-lambda * E[k]); Z[(size_t)p.group[k]] += negExp[k]; }
      for (size_t k = 0; k < np; ++k) {
        const double z = Z[(size_t)p.group[k]];
        soft[k] = z == 0.0 ? 0.0 : negExp[k] / z;     // (Boltz zeroes the group where Z underflows to 0)
        F[(size_t)p.group[k]] += E[k] * soft[k];
      }
      for (size_t k = 0; k < np; ++k) {
        const double dSoftmax = w * dE[k] * soft[k] * (1.0 + lambda * (E[k] - F[(size_t)p.group[k]]));
        if (dSoftmax == 0.0) continue;
        const size_t ia = (size_t)p.a[k] * 3, ib = (size_t)p.b[k] * 3;
        for (int c = 0; c < 3; ++c) {
          grad[ia + c] += dSoftmax * unit[k * 3 + c];
          grad[ib + c] -= dSoftmax * unit[k * 3 + c];
        }
      }
      for (size_t i = 0; i < n3; ++i) upd[i] -= grad[i];   // (each term already weighted above)
    }
#if LF_FORCE_TRACE
    // (--define=LF_FORCE_TRACE=1: the closest pair of each group before and after this step's update, first sample)
    if (s == 0) {
      auto closest = [&](bool withUpdate) {
        double best = 1e30;
        for (size_t k = 0; k < np; ++k) {
          const size_t ia = (size_t)p.a[k] * 3, ib = (size_t)p.b[k] * 3;
          double len = 0;
          for (int c = 0; c < 3; ++c) {
            const double u = withUpdate ? upd[ia + c] - upd[ib + c] : 0.0;
            const double v = (double)x[ia + c] - (double)x[ib + c] + u;
            len += v * v;
          }
          best = std::min(best, std::sqrt(len));
        }
        return best;
      };
      printf("force trace: step %3d/%d t %.3f w %.2f lambda %.3f closest %.3f -> %.3f A\n",
             step, steps, t, w, lambda, closest(false), closest(true));
    }
#endif
    for (size_t i = 0; i < n3; ++i) x[i] = (float)((double)x[i] + upd[i]);
  }

  CK(cudaMemcpyAsync(g, host.data(), all3 * 4, cudaMemcpyHostToDevice, STREAM));
  {
    static double spent = 0.0; static long calls = 0;
    spent += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
    if (++calls % 100 == 0)
      std::fprintf(stderr, "[guide] whole guidance step: %ld call(s), %.2f s total\n", calls, spent);
  }
  CK(cudaStreamSynchronize(STREAM));
  return g;
}

}  // namespace lf::force
