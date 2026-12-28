// Boltz-2's training-time pocket and contact conditioning: which constraints an example is conditioned on, decided per
// example after the crop (process_token_features in src/boltz/data/feature/featurizerv2_train.py of jwohlwend/boltz's cp
// branch, the "Pocket conditioned feature" and "Contact conditioning feature" blocks), and what the featuriser makes of
// it - contact_conditioning, a class per token pair (const.contact_conditioning_info: UNSPECIFIED 0, UNSELECTED 1,
// POCKET>BINDER 2, BINDER>POCKET 3, CONTACT 4), and contact_threshold, the pocket's cutoff on its pairs.
//
// Pocket (while random() < pocketProp): a binder chain drawn without replacement from the crop's ligand chains (all its
// chains if it has none, unless onlyLigandBinderPocket), a cutoff from 1/d on [cutoffMin, cutoffMax], and the pocket the
// resolved polymer tokens of other chains with a present atom within the cutoff of a present binder atom (float32
// distances, as numpy's norm on Boltz's float32 coordinates) - a geometric (p, at least 2) subset of it when
// geometricP > 0. Binder x pocket pairs BINDER>POCKET, pocket x binder POCKET>BINDER, both at the cutoff.
// Contact (while random() < contactProp): a cutoff, then with two or more chains (protein chains, if onlyPPContact) one
// chain, one other chain that touches it within the cutoff, and one token pair of the two that does (scipy's cdist:
// float64); with one chain (and not onlyPPContact) a pair within it more than 8 residues apart. CONTACT both ways - and
// Boltz sets NO threshold on a contact pair: it keeps 0 (or a pocket's cutoff it overwrote).
// Nothing chosen: every pair UNSPECIFIED (what the trunk embedder adds today). Held to the cp branch's own function by
// test-boltz2contact + boltz2_contact_oracle.py, which replays its random draws.
//
// Defaults are scripts/train/configs/structurev2.yaml's (train and val 0.15 / 0.15, cutoffs 4-20, geometric p 0.3; the
// validation set sets onlyLigandBinderPocket and onlyPPContact). No padding: a padded pair (Boltz's pad_dim, a one-hot of
// zeros) is class -1 in the module (boltz2contact.cuh) should a caller pad.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

namespace b2contact {

enum { UNSPECIFIED = 0, UNSELECTED = 1, POCKET_BINDER = 2, BINDER_POCKET = 3, CONTACT = 4, CLASSES = 5 };
enum { PROTEIN = 0, DNA = 1, RNA = 2, NONPOLYMER = 3 };   // const.chain_type_ids

// a token as the featuriser reads it: chain, residue index, molecule type, resolved (its centre atom present), and its
// PRESENT atoms' coordinates in float32 (Boltz's atoms["coords"][is_present])
struct Token { int asym, res, mol; bool resolved; std::vector<std::array<float, 3>> atoms; };

// the trainer's layout (as boltz2crop.h's entry): [n] chain, residue index and molecule type, each token's centre slot
// (-1 none) and its existing slots, the truth [n*dense*3] and its resolved mask by slot
inline std::vector<Token> tokens(int n, int dense, const int* asym, const int* res, const int* mol, const std::vector<int>& center,
                                 const std::vector<char>& exists, const std::vector<double>& xt, const std::vector<double>& gm) {
  std::vector<Token> T(n);
  for (int t = 0; t < n; ++t) {
    Token& k = T[t];
    k.asym = asym[t]; k.res = res[t]; k.mol = mol[t];
    k.resolved = center[t] >= 0 && gm[center[t]] > 0;
    for (int s = 0; s < dense; ++s) {
      const size_t i = (size_t)t * dense + s;
      if (exists[i] && gm[i] > 0) k.atoms.push_back({(float)xt[i * 3], (float)xt[i * 3 + 1], (float)xt[i * 3 + 2]});
    }
  }
  return T;
}

struct Options {
  double pocketProp = 0.15, contactProp = 0.15, cutoffMin = 4.0, cutoffMax = 20.0, geometricP = 0.3;
  bool onlyLigandBinderPocket = false, onlyPPContact = false;
};

// The draws, as numpy's RandomState makes them (trainingv2.py hands the featuriser np.random):
struct Rng {
  std::function<double()> random;                           // random.random(), and sample_d's random.random(1)[0]
  std::function<int(int)> pick;                             // random.choice(a) of a length-n array, random.randint(n)
  std::function<long(double)> geometric;                    // random.geometric(p): trials to the first success, >= 1
  std::function<std::vector<int>(int, int)> sample;         // random.choice(n-array, size=k, replace=False): k indices
};
// the same draws from a C++ engine, for the trainer (not numpy's stream: only its distributions)
inline Rng engineRng(std::mt19937_64& g) {
  Rng r;
  r.random = [&g] { return std::uniform_real_distribution<double>(0, 1)(g); };
  r.pick = [&g](int n) { return std::uniform_int_distribution<int>(0, n - 1)(g); };
  r.geometric = [&g](double p) { return p == 1.0 ? 1L : (long)std::geometric_distribution<long>(p)(g) + 1; };
  r.sample = [&g](int n, int k) {
    std::vector<int> a(n); for (int i = 0; i < n; ++i) a[i] = i;
    for (int i = 0; i < k; ++i) std::swap(a[i], a[std::uniform_int_distribution<int>(i, n - 1)(g)]);
    a.resize(k); return a;
  };
  return r;
}

struct Conditioning {
  int n = 0;
  std::vector<int> cls;      // [n*n] the class, row-major (i, j)
  std::vector<float> thr;    // [n*n] contact_threshold, Angstrom (float32, as the featuriser's .float())
  bool conditioned() const { for (int c : cls) if (c != UNSPECIFIED) return true; return false; }
};

// numpy's float32 norm: the difference, squares and their sum ((a + b) + c) in float32, then a float32 sqrt
inline float dist32(const std::array<float, 3>& p, const std::array<float, 3>& q) {
  const float a = p[0] - q[0], b = p[1] - q[1], c = p[2] - q[2];
  const float aa = a * a, bb = b * b, cc = c * c;
  const float s = (aa + bb) + cc;
  return std::sqrt(s);
}
// scipy's cdist: float64
inline double dist64(const std::array<float, 3>& p, const std::array<float, 3>& q) {
  double s = 0; for (int k = 0; k < 3; ++k) { const double d = (double)p[k] - (double)q[k]; s += d * d; }
  return std::sqrt(s);
}
// np.min(cdist(A, B)) < cutoff; an empty side is np.min of a zero-size array, which raises
inline bool within64(const std::vector<std::array<float, 3>>& A, const std::vector<std::array<float, 3>>& B, double cutoff) {
  if (A.empty() || B.empty()) throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");
  double m = INFINITY;
  for (const auto& a : A) for (const auto& b : B) {
    const double d = dist64(a, b);
    if (std::isnan(d)) return false;
    if (d < m) m = d;
  }
  return m < cutoff;
}

inline std::vector<int> uniqueAsym(const std::vector<Token>& T, int mol = -1) {
  std::vector<int> u; for (const auto& t : T) if (mol < 0 || t.mol == mol) u.push_back(t.asym);
  std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end()); return u;
}
inline std::vector<std::array<float, 3>> chainAtoms(const std::vector<Token>& T, int asym) {
  std::vector<std::array<float, 3>> x;
  for (const auto& t : T) if (t.asym == asym) x.insert(x.end(), t.atoms.begin(), t.atoms.end());
  return x;
}

// The conditioning for one (cropped) example. Throws where Boltz raises.
inline Conditioning sample(const std::vector<Token>& T, const Options& o, const Rng& r) {
  const int n = (int)T.size();
  if (o.contactProp >= 1.0) throw std::invalid_argument("b2contact::sample: contactProp must be below 1");
  Conditioning C; C.n = n;
  C.cls.assign((size_t)n * n, UNSELECTED);
  std::vector<double> thr((size_t)n * n, 0.0);
  auto sampleD = [&] { return o.cutoffMin * std::pow(o.cutoffMax / o.cutoffMin, r.random()); };
  if (o.pocketProp > 0) {
    std::vector<int> binders = uniqueAsym(T, NONPOLYMER);
    if (binders.empty() && !o.onlyLigandBinderPocket) binders = uniqueAsym(T);
    while (r.random() < o.pocketProp) {
      if (binders.empty()) break;
      const int pocketAsym = binders[r.pick((int)binders.size())];
      binders.erase(std::find(binders.begin(), binders.end(), pocketAsym));
      const double cutoff = sampleD();
      const auto bx = chainAtoms(T, pocketAsym);
      std::vector<char> pocket(n, 0);
      int count = 0;
      for (int i = 0; i < n; ++i) {
        const Token& t = T[i];
        if (t.mol == NONPOLYMER || t.asym == pocketAsym || !t.resolved) continue;
        if (t.atoms.empty() || bx.empty()) throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");
        float m = INFINITY;
        bool hasNan = false;
        for (const auto& a : t.atoms) for (const auto& b : bx) {
          const float d = dist32(a, b);
          hasNan |= std::isnan(d);
          if (d < m) m = d;
        }
        if (!hasNan && (double)m < cutoff) { pocket[i] = 1; ++count; }
      }
      if (!count) continue;
      if (o.geometricP > 0) {    // select_subset_from_mask
        const long v = r.geometric(o.geometricP) + 1;
        const int k = (int)std::min<long>(v, count);
        std::vector<int> trueIdx; for (int i = 0; i < n; ++i) if (pocket[i]) trueIdx.push_back(i);
        const std::vector<int> pickd = r.sample(count, k);
        std::fill(pocket.begin(), pocket.end(), 0);
        for (int s : pickd) pocket[trueIdx[s]] = 1;
      }
      for (int i = 0; i < n; ++i) if (T[i].asym == pocketAsym) for (int j = 0; j < n; ++j) if (pocket[j]) {
        C.cls[(size_t)i * n + j] = BINDER_POCKET; thr[(size_t)i * n + j] = cutoff; }
      for (int i = 0; i < n; ++i) if (pocket[i]) for (int j = 0; j < n; ++j) if (T[j].asym == pocketAsym) {
        C.cls[(size_t)i * n + j] = POCKET_BINDER; thr[(size_t)i * n + j] = cutoff; }
    }
  }
  auto setContact = [&](int a, int b) { C.cls[(size_t)a * n + b] = CONTACT; C.cls[(size_t)b * n + a] = CONTACT; };
  if (o.contactProp > 0) {
    while (r.random() < o.contactProp) {
      const double cutoff = sampleD();
      const std::vector<int> chains = o.onlyPPContact ? uniqueAsym(T, PROTEIN) : uniqueAsym(T);
      if (chains.size() > 1) {
        const int chain = chains[r.pick((int)chains.size())];
        const auto cx = chainAtoms(T, chain);
        std::vector<int> others;
        for (int other : chains) {
          if (other == chain) continue;
          for (const auto& t : T) {
            if (t.asym != other || t.atoms.empty()) continue;
            if (within64(cx, t.atoms, cutoff)) { others.push_back(other); break; }
          }
        }
        if (others.empty()) continue;
        const int other = others[r.pick((int)others.size())];
        std::vector<std::pair<int, int>> pairs;
        for (int a = 0; a < n; ++a) {
          if (T[a].asym != chain || T[a].atoms.empty()) continue;
          for (int b = 0; b < n; ++b)
            if (T[b].asym == other && !T[b].atoms.empty() && within64(T[a].atoms, T[b].atoms, cutoff)) pairs.push_back({a, b});
        }
        if (pairs.empty()) throw std::runtime_error("assert len(pairs) > 0");
        const auto p = pairs[r.pick((int)pairs.size())];
        setContact(p.first, p.second);
      } else if (!o.onlyPPContact) {
        std::vector<std::pair<int, int>> pairs;
        for (int a = 0; a < n; ++a) {
          if (T[a].atoms.empty()) continue;
          for (int b = 0; b < n; ++b) {
            if (std::abs(T[a].res - T[b].res) <= 8 || T[b].atoms.empty()) continue;
            if (within64(T[a].atoms, T[b].atoms, cutoff)) pairs.push_back({a, b});
          }
        }
        if (!pairs.empty()) { const auto p = pairs[r.pick((int)pairs.size())]; setContact(p.first, p.second); }
      }
    }
  }
  bool any = false; for (int c : C.cls) any = any || c != UNSELECTED;
  if (!any) std::fill(C.cls.begin(), C.cls.end(), (int)UNSPECIFIED);
  C.thr.resize(thr.size());
  for (size_t k = 0; k < thr.size(); ++k) C.thr[k] = (float)thr[k];
  return C;
}

}  // namespace b2contact
