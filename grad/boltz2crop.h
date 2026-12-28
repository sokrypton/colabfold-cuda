// Boltz-2's training crop (BoltzCropper, src/boltz/data/crop/boltz.py in jwohlwend/boltz - the cp branch's copy, which
// fixes the v2 branch's neighbourhood loop): a query token - from the sampled interface, the sampled chain, or a random
// interface or chain of the entry - then every resolved token in order of its distance from it, each bringing the
// residues within a neighbourhood of it along its chain (0-40 tokens a crop, drawn in steps of 2: 0 the residue alone,
// larger a contiguous run - "interpolate between contiguous and spatial crops"), until the next would pass max_tokens
// or max_atoms. Held to cp's own crop by test-boltz2crop + boltz2_crop_oracle.py, which replays its random draws.
//
// A token's fields, as Boltz-2's tokenizer has them: its chain (asym), its residue index (res_idx: every token of a
// residue - a ligand's atoms - shares it), its centre atom's position (CA, C1', a ligand's atom) and whether that atom is
// resolved, its atom count. The entry's interfaces are its chain pairs with resolved atoms within 5 A
// (scripts/process/mmcif.py compute_interfaces); every chain is valid (Boltz's structure.mask). The DNA double-helix
// option is off in Boltz-2's configs and not ported.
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
#include <unordered_map>
#include <vector>

namespace b2crop {

struct Token { int asym, res; std::array<double, 3> c; bool resolved; int atoms; };

namespace detail {
// Keep ordinary squared distances unchanged. At either end of the range, shift by a
// power of two before squaring, leaving room to sum three squared components.
inline int distanceExponent(double length) {
  if (length >= std::sqrt(std::numeric_limits<double>::min()) &&
      length <= std::sqrt(std::numeric_limits<double>::max()) / 2) return 0;
  int e = 0;
  if (length > 0 && std::isfinite(length)) std::frexp(length, &e);
  return e;
}
inline double squaredDistance(const std::array<double, 3>& p, const std::array<double, 3>& q, int e) {
  double d2 = 0;
  for (int k = 0; k < 3; ++k) {
    double d = p[k] - q[k];
    if (e) d = std::ldexp(d, -e);
    d2 += d * d;
  }
  return d2;
}
}  // namespace detail

// the chain pairs (low, high) with present atoms within `cutoff` of each other - a 5 A grid
inline std::vector<std::pair<int, int>> interfaces(const std::vector<std::array<double, 3>>& x, const std::vector<int>& chain,
                                                   double cutoff = 5.0) {
  if (!(cutoff > 0.0) || !std::isfinite(cutoff)) return {};
  const int e = detail::distanceExponent(cutoff);
  const double radius = e ? std::ldexp(cutoff, -e) : cutoff;
  auto finitePt = [&](const std::array<double, 3>& p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
           std::fabs(p[0] / cutoff) < 1e15 && std::fabs(p[1] / cutoff) < 1e15 && std::fabs(p[2] / cutoff) < 1e15;
  };
  auto cell = [&](double v) { return (int64_t)std::floor(v / cutoff); };
  auto key = [](int64_t a, int64_t b, int64_t c) { return (a & 0x1fffff) | (b & 0x1fffff) << 21 | (c & 0x1fffff) << 42; };
  std::unordered_map<int64_t, std::vector<int>> grid;
  const size_t n = std::min(x.size(), chain.size());
  for (size_t i = 0; i < n; ++i) if (finitePt(x[i])) grid[key(cell(x[i][0]), cell(x[i][1]), cell(x[i][2]))].push_back((int)i);
  std::set<std::pair<int, int>> out;
  for (size_t i = 0; i < n; ++i) {
    if (!finitePt(x[i])) continue;
    const int64_t a = cell(x[i][0]), b = cell(x[i][1]), c = cell(x[i][2]);
    for (int64_t da = -1; da <= 1; ++da) for (int64_t db = -1; db <= 1; ++db) for (int64_t dc = -1; dc <= 1; ++dc) {
      auto it = grid.find(key(a + da, b + db, c + dc));
      if (it == grid.end()) continue;
      for (int j : it->second) {
        if (chain[j] == chain[i]) continue;
        const double d2 = detail::squaredDistance(x[i], x[j], e);
        if (d2 <= radius * radius) out.insert({std::min(chain[i], chain[j]), std::max(chain[i], chain[j])});   // (query_radius: <=)
      }
    }
  }
  return std::vector<std::pair<int, int>>(out.begin(), out.end());
}

// an entry's tokens and interfaces from the trainer's layout: [n] chains and residue indices, each token's centre slot
// (b2::Layout's, -1 for none) and its existing slots, the truth and its resolved mask by slot
struct Entry { std::vector<Token> tok; std::vector<int> chains; std::vector<std::pair<int, int>> ifaces; };
inline Entry entry(int n, int dense, const int* asym, const int* res, const std::vector<int>& center, const std::vector<char>& exists,
                   const std::vector<double>& xt, const std::vector<double>& gm) {
  Entry E;
  std::vector<std::array<double, 3>> x; std::vector<int> ch;
  for (int t = 0; t < n; ++t) {
    Token k{asym[t], res[t], {0, 0, 0}, false, 0};
    const int c = center[t];
    if (c >= 0) { k.c = {xt[c * 3], xt[c * 3 + 1], xt[c * 3 + 2]}; k.resolved = gm[c] > 0; }
    for (int s = 0; s < dense; ++s) {
      const size_t i = (size_t)t * dense + s;
      if (!exists[i]) continue;
      ++k.atoms;
      if (gm[i] > 0) { x.push_back({xt[i * 3], xt[i * 3 + 1], xt[i * 3 + 2]}); ch.push_back(asym[t]); }
    }
    E.tok.push_back(k);
    if (E.chains.empty() || std::find(E.chains.begin(), E.chains.end(), asym[t]) == E.chains.end()) E.chains.push_back(asym[t]);
  }
  E.ifaces = interfaces(x, ch);
  return E;
}

inline double dist(const std::array<double, 3>& p, const std::array<double, 3>& q) {
  double largest = 0;
  for (int k = 0; k < 3; ++k) largest = std::max(largest, std::fabs(p[k] - q[k]));
  const int e = detail::distanceExponent(largest);
  const double d = std::sqrt(detail::squaredDistance(p, q, e));
  return e ? std::ldexp(d, e) : d;
}

// the crop: the kept tokens' indices, ascending. `draw(n)` is a uniform draw in [0, n) - numpy's randint(n), and
// choice(list) as list[randint(len)]; `chain` / `iface` the sampler's chain or interface (-1 / {-1, -1}: none).
// Throws where Boltz raises.
inline std::vector<int> crop(const Entry& E,
                             int maxTokens, int maxAtoms, const std::function<int(int)>& draw, int chain = -1,
                             std::pair<int, int> iface = {-1, -1}, int minNeighbourhood = 0, int maxNeighbourhood = 40) {
  const auto& tok = E.tok; const auto& chains = E.chains; const auto& ifaces = E.ifaces;
  std::vector<int> sizes; for (int s = minNeighbourhood; s <= maxNeighbourhood; s += 2) sizes.push_back(s);
  if (sizes.empty()) throw std::invalid_argument("Empty neighbourhood size range");
  const int neighbourhood = sizes[draw((int)sizes.size())];
  std::vector<int> valid; for (int t = 0; t < (int)tok.size(); ++t) if (tok[t].resolved) valid.push_back(t);
  if (valid.empty()) throw std::runtime_error("No valid tokens in structure");
  auto pickFrom = [&](const std::vector<int>& from) { return from[draw((int)from.size())]; };
  auto ofChain = [&](int c) { std::vector<int> o; for (int t : valid) if (tok[t].asym == c) o.push_back(t); return o; };
  auto pickChain = [&](int c) { auto o = ofChain(c); return pickFrom(o.empty() ? valid : o); };
  auto pickInterface = [&](std::pair<int, int> f) {
    auto a = ofChain(f.first), b = ofChain(f.second);
    if (!a.empty() && b.empty()) return pickFrom(a);
    if (a.empty() && !b.empty()) return pickFrom(b);
    if (a.empty() && b.empty()) return pickFrom(valid);
    // (const.interface_cutoff 15 A; in rare cases nothing is that close, and 20 A is used)
    double cut = 15.0;
    bool any = false; for (int s : a) for (int t : b) any = any || dist(tok[s].c, tok[t].c) < cut;
    if (!any) cut = 20.0;
    std::vector<int> cand;
    for (int s : a) { bool hit = false; for (int t : b) hit = hit || dist(tok[s].c, tok[t].c) < cut; if (hit) cand.push_back(s); }
    for (int t : b) { bool hit = false; for (int s : a) hit = hit || dist(tok[s].c, tok[t].c) < cut; if (hit) cand.push_back(t); }
    // The atoms establishing the interface need not be the resolved centres.
    if (cand.empty()) {
      double nearest = dist(tok[a.front()].c, tok[b.front()].c);
      for (int s : a) for (int t : b) nearest = std::min(nearest, dist(tok[s].c, tok[t].c));
      throw std::runtime_error("No centre pair < 20 A for interface " + std::to_string(f.first) + "-" + std::to_string(f.second)
                               + " (resolved centres " + std::to_string(a.size()) + "/" + std::to_string(b.size())
                               + ", nearest " + std::to_string(nearest) + " A)");
    }
    return pickFrom(cand);
  };
  int query;
  if (chain >= 0) query = pickChain(chain);
  else if (iface.first >= 0) query = pickInterface(iface);
  else if (!ifaces.empty()) query = pickInterface(ifaces[draw((int)ifaces.size())]);
  else if (!chains.empty()) query = pickChain(chains[draw((int)chains.size())]);
  else query = pickFrom(valid);
  // the resolved tokens by their distance from the query (numpy's argsort: stable here, which agrees but on exact ties)
  std::vector<std::pair<double, int>> order;
  for (int t : valid) {
    const double d = dist(tok[t].c, tok[query].c);
    if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
    order.push_back({d, t});
  }
  std::stable_sort(order.begin(), order.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
  std::map<int, std::vector<int>> byChain; for (int t = 0; t < (int)tok.size(); ++t) byChain[tok[t].asym].push_back(t);
  std::set<int> cropped; long atoms = 0;
  for (const auto& [d, t] : order) {
    (void)d;
    const std::vector<int>& ct = byChain[tok[t].asym];   // (every token of the chain, resolved or not)
    std::vector<int> fresh;
    if ((int)ct.size() <= neighbourhood) fresh = ct;
    else {
      const int r = tok[t].res;
      std::vector<int> window; for (int u : ct) if (tok[u].res >= r - neighbourhood && tok[u].res <= r + neighbourhood) window.push_back(u);
      // (residue by residue outwards until the run holds the neighbourhood - or the whole window: cp's fix of v2's loop)
      const int target = std::min(neighbourhood, (int)window.size());
      int lo = r, hi = r;
      auto within = [&] { std::vector<int> o; for (int u : window) if (tok[u].res >= lo && tok[u].res <= hi) o.push_back(u); return o; };
      fresh = within();
      while ((int)fresh.size() < target) { --lo; ++hi; fresh = within(); }
    }
    std::vector<int> add; for (int u : fresh) if (!cropped.count(u)) add.push_back(u);
    long more = 0; for (int u : add) more += tok[u].atoms;
    if ((int)add.size() > maxTokens - (int)cropped.size() || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
    cropped.insert(add.begin(), add.end()); atoms += more;
  }
  return std::vector<int>(cropped.begin(), cropped.end());
}

}  // namespace b2crop
