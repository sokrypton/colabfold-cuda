// Protenix's training crop (protenix/utils/cropping.py, bytedance/Protenix: CropData.get_crop_indices) with the options
// its training dataset passes (dataset.py's crop: contiguous_crop_complete_lig, spatial_crop_complete_lig, drop_last,
// remove_metal all on): one of ContiguousCropping, SpatialCropping, SpatialInterfaceCropping by method_weights
// (0.2 / 0.4 / 0.4) -
//   contiguous   AF-Multimer's Algorithm 1: the chains in a random order, each a random-length run at a random start,
//                its ends moved off the middle of a ligand or non-standard residue (one reference space), the last
//                fragment dropped rather than cut, a metal ion (a one-token chain of one atom) left out
//   spatial      a random resolved token of the reference chains (the sampled chain or interface), then the crop's
//                nearest tokens to it by centre-atom distance - float32, with 1e-3 x the token index added to break
//                ties - the unresolved at infinity, and a molecule the crop would cut dropped whole
//   interface    the same, the reference token one of the reference chains' within 15 A of another chain
// Held to Protenix's own by test-protenixcrop + protenix_crop_oracle.py, which replays its random draws.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace pxcrop {

// a token: its chain (Protenix's asym_id_int, numbered from 0 in order), its centre atom's position (float32, as the
// AtomArray holds it) and whether that atom is resolved, its reference space (ref_space_uid: a residue or molecule),
// its atom count
struct Token { int chain; std::array<float, 3> c; bool resolved; int uid, atoms; };

// the random draws, as Protenix makes them: random.choices(k=1, weights) (an index), torch.randint(lo, hi) ([lo, hi)),
// torch.randperm(n)
struct Draws {
  std::function<int(const std::vector<double>&)> choice;
  std::function<int(int, int)> randint;
  std::function<std::vector<int>(int)> randperm;
};

struct Crop { std::vector<int> keep; std::string method; int reference = -1; };

// the tokens from the trainer's layout: [n] chains (any labels: numbered from 0 here in order of appearance), each
// token's centre slot (CA, C1', an atomised token's atom; -1 none), its existing slots, the reference spaces and the
// truth by slot
inline std::vector<Token> tokens(int n, int dense, const int* asym, const std::vector<int>& centre, const std::vector<char>& exists,
                                 const int* uid, const std::vector<double>& xt, const std::vector<double>& gm) {
  std::map<int, int> chainOf; std::vector<Token> out;
  for (int t = 0; t < n; ++t) {
    if (!chainOf.count(asym[t])) { const int k = (int)chainOf.size(); chainOf[asym[t]] = k; }
    Token k{chainOf[asym[t]], {0, 0, 0}, false, -1, 0};
    const int c = centre[t];
    if (c >= 0) { for (int q = 0; q < 3; ++q) k.c[q] = (float)xt[(size_t)c * 3 + q]; k.resolved = gm[c] > 0; k.uid = uid[c]; }
    for (int s = 0; s < dense; ++s) if (exists[(size_t)t * dense + s]) { ++k.atoms; if (k.uid < 0) k.uid = uid[(size_t)t * dense + s]; }
    out.push_back(k);
  }
  return out;
}

inline Crop crop(const std::vector<Token>& tok, int cropSize, const std::vector<int>& refChains, Draws& D,
                 const std::vector<double>& weights = {0.2, 0.4, 0.4}) {
  const int n = (int)tok.size();
  static const char* names[3] = {"ContiguousCropping", "SpatialCropping", "SpatialInterfaceCropping"};
  Crop out; const int method = D.choice(weights); out.method = names[method];
  // atom_sums: each token's reference space's atom count
  std::map<int, int> uidAtoms; for (const auto& t : tok) uidAtoms[t.uid] += t.atoms;
  if (method == 0) {
    if (tok.empty()) throw std::runtime_error("No tokens to crop");
    std::vector<int> chains;
    for (const auto& t : tok) {
      if (t.chain < 0) throw std::runtime_error("Negative chain index");
      chains.push_back(t.chain);
    }
    std::vector<int> uniq(chains); std::sort(uniq.begin(), uniq.end()); uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::map<int, int> len; for (int c : chains) ++len[c];      // (torch.bincount)
    std::vector<int> offset; for (int c : uniq) offset.push_back((int)(std::find(chains.begin(), chains.end(), c) - chains.begin()));
    // identify_mol_type: each reference space's first and last token; a metal: its space one token, its chain one
    // token, one atom
    std::map<int, std::pair<int, int>> span; std::map<int, int> count;
    for (int t = 0; t < n; ++t) if (tok[t].uid >= 0) {
      auto it = span.find(tok[t].uid); if (it == span.end()) span[tok[t].uid] = {t, t}; else it->second.second = t; ++count[tok[t].uid];
    }
    std::vector<int> first(n), last(n); std::vector<char> metal(n, 0);
    for (int t = 0; t < n; ++t) {
      if (tok[t].uid >= 0) {
        first[t] = span[tok[t].uid].first; last[t] = span[tok[t].uid].second;
        if (count[tok[t].uid] == 1 && len[tok[t].chain] == 1) metal[t] = uidAtoms[tok[t].uid] == 1;
      } else {
        first[t] = t; last[t] = t;
      }
    }
    auto qualify = [&](int size, int minSize, int added) { return size >= minSize && size + added <= cropSize; };
    // _determine_start_end_point: a run's ends off the middle of a reference space (drop_last on)
    auto ends = [&](int s, int e, int minSize, int added) -> std::pair<int, int> {
      if (s == e) return {s, e};
      int ls = s, rs = s; bool sm = false;
      if (first[s] != s) { sm = true; ls = first[s]; rs = last[s] + 1; }
      int le = e, re = e; bool em = false;
      if (e > 0 && last[e - 1] != e - 1) { em = true; le = first[e - 1]; re = last[e - 1] + 1; }
      if (!sm && !em) return {s, e};
      if (sm && em) { sm = false; s = ls; }
      if (!sm && em) {
        const bool lok = qualify(le - s, minSize, added), rok = qualify(re - s, minSize, added);
        if (lok && rok) return {s, D.randint(0, 2) == 0 ? le : re};
        if (lok) return {s, le};
        if (rok) return {s, re};
        int ep = le;
        while (ep - s + added > cropSize) { if (ep > s) ep = first[ep - 1]; else break; }
        return {s, ep};
      }
      const bool lok = qualify(e - ls, minSize, added), rok = qualify(e - rs, minSize, added);
      if (lok && rok) return {D.randint(0, 2) == 0 ? ls : rs, e};
      if (lok) return {ls, e};
      if (rok) return {rs, e};
      return {rs, e};
    };
    const std::vector<int> order = D.randperm((int)uniq.size());
    int added = 0, remaining = n; for (int t = 0; t < n; ++t) remaining -= metal[t];
    std::vector<int> keep;
    for (int i : order) {
      if (added >= cropSize) break;
      if (metal[offset[i]]) continue;
      const int L = len[uniq[i]];
      remaining -= L;
      const int lo = std::min(L, std::max(0, cropSize - (added + remaining))), hi = std::min(cropSize - added, L);
      const int size0 = D.randint(lo, hi + 1);
      const int start0 = D.randint(0, L - size0 + 1);
      auto [s, e] = ends(offset[i] + start0, offset[i] + start0 + size0, lo, added);
      if (e < s) throw std::runtime_error("invalid crop indices");
      for (int t = s; t < e; ++t) keep.push_back(t);
      added += e - s;
    }
    std::sort(keep.begin(), keep.end());
    if ((int)keep.size() > cropSize) throw std::runtime_error("contiguous crop past its size");
    out.keep = keep; return out;
  }
  // spatial: the reference chains' tokens, their centre distances to every token (scipy's cdist in double, then a
  // float32 tensor)
  std::vector<int> ref;
  for (int t = 0; t < n; ++t) {
    // Every resolved centre can enter the distance sort. NaN keys break its strict weak ordering.
    if (tok[t].resolved) {
      for (float x : tok[t].c) if (!std::isfinite(x)) throw std::runtime_error("Non-finite resolved crop centre");
    }
    if (std::count(refChains.begin(), refChains.end(), tok[t].chain)) ref.push_back(t);
  }
  auto distance = [&](int a, int b) {
    double v = 0; for (int k = 0; k < 3; ++k) { const double e = (double)tok[a].c[k] - (double)tok[b].c[k]; v += e * e; }
    return (float)std::sqrt(v);
  };
  std::vector<int> rows;   // (indices into ref)
  if (method == 2) {
    for (int r = 0; r < (int)ref.size(); ++r) {
      const int a = ref[r]; bool hit = false;
      if (tok[a].resolved) for (int b = 0; b < n && !hit; ++b) hit = tok[b].resolved && tok[b].chain != tok[a].chain && distance(a, b) < 15.0f;
      if (hit) rows.push_back(r);
    }
    if (rows.empty() && refChains.size() == 1) for (int r = 0; r < (int)ref.size(); ++r) if (tok[ref[r]].resolved) rows.push_back(r);
  } else
    for (int r = 0; r < (int)ref.size(); ++r) if (tok[ref[r]].resolved) rows.push_back(r);
  if (rows.empty()) throw std::runtime_error("No resolved atoms in reference tokens!");
  const int row = rows[D.randint(0, (int)rows.size())], a = ref[row];
  out.reference = a;
  std::vector<std::pair<float, int>> by(n);
  for (int b = 0; b < n; ++b) {
    const float d = tok[b].resolved ? distance(a, b) : std::numeric_limits<float>::infinity();
    by[b] = {d + (float)b * 1e-3f, b};
  }
  const int k = std::min(cropSize, n);
  std::stable_sort(by.begin(), by.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
  std::vector<int> keep; for (int i = 0; i < k; ++i) keep.push_back(by[i].second);
  std::sort(keep.begin(), keep.end());
  // drop_uncompleted_mol: a reference space the crop cuts, dropped whole
  std::vector<char> in(n, 0); for (int t : keep) in[t] = 1;
  std::set<int> outside; for (int t = 0; t < n; ++t) if (!in[t] && tok[t].uid >= 0) outside.insert(tok[t].uid);
  std::vector<int> kept; for (int t : keep) if (tok[t].uid < 0 || !outside.count(tok[t].uid)) kept.push_back(t);
  out.keep = kept; return out;
}

}  // namespace pxcrop
