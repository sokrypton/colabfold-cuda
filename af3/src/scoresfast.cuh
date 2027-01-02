// the ranking score's clash and disorder terms (cpp/af3/src/scores.cuh's, their answers) with the surface's test points in
// vectors, a flat hash of cells, and the file's three decimals rounded without printing them
#pragma once
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include "matrixjson.cuh"

#ifndef LF_SCAN_POOL
#define LF_SCAN_POOL 1
#endif

#ifndef LF_SCORESFAST_SOA
#define LF_SCORESFAST_SOA 1              // (0: the linked cells, an atom at a time)
#endif

#if defined(__x86_64__)
#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13 && !defined(_AMXTILEINTRIN_H_INCLUDED)
#define _AMXTILEINTRIN_H_INCLUDED 1      // (nvcc 12.4 does not know the builtins of GCC 13.4's AMX header; nothing here uses AMX)
#endif
#include <immintrin.h>
#elif defined(__aarch64__) && !(defined(__CUDACC__) && defined(__GNUC__) && __GNUC__ >= 13)
#define LF_SCORES_NEON 1                 // (nvcc does not take GCC 13's arm_neon.h, a DGX Spark's: the scalar loop there)
#include <arm_neon.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define AF3_HOST_O3 __attribute__((optimize("O3")))
#else
#define AF3_HOST_O3
#endif

#if LF_SCORESFAST_SOA && defined(__x86_64__) && !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
#define LF_SCORES_SOA_AVX2 1
#else
#define LF_SCORES_SOA_AVX2 0
#endif

// A product and its sum are rounded one after the other, as the reference's are, whatever -m flags the unit has. (In macros:
// dev/host_cut.py keeps a function whole that has an attribute written out in its head.)
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && !defined(__CUDA_ARCH__)
#define AF3_SCORES_NOFMA __attribute__((optimize("O3", "fp-contract=off")))
#define AF3_SCORES_AVX2_NOFMA __attribute__((optimize("O3", "fp-contract=off"), target("avx2"), noinline))
#elif defined(__x86_64__) && defined(__clang__) && !defined(__CUDA_ARCH__)
#define AF3_SCORES_NOFMA
#define AF3_SCORES_AVX2_NOFMA __attribute__((target("avx2"), noinline))
#else
#define AF3_SCORES_NOFMA AF3_HOST_O3
#define AF3_SCORES_AVX2_NOFMA
#endif

// Stop Clang's -ffp-contract=fast backend from fusing a product into a later add (#pragma clang fp contract(off) alone
// is overridden by -ffp-contract=fast, and <immintrin.h> intrinsics are defined outside the pragma's scope). Zero cost on GCC.
#if defined(__clang__) && !defined(__CUDA_ARCH__) && (defined(__x86_64__) || defined(__i386__))
#define AF3_SCORES_NO_CONTRACT(v) __asm__("" : "+x"(v))
#elif defined(__clang__) && !defined(__CUDA_ARCH__) && defined(__aarch64__)
#define AF3_SCORES_NO_CONTRACT(v) __asm__("" : "+w"(v))
#elif defined(__clang__) && !defined(__CUDA_ARCH__)
#define AF3_SCORES_NO_CONTRACT(v) do { volatile auto _af3_nc = (v); (v) = _af3_nc; } while (0)
#else
#define AF3_SCORES_NO_CONTRACT(v) ((void)0)
#endif

namespace scoresfast {

inline float pdbRoundFast(float v) {
  return (float)(std::nearbyint((double)v * 1000.0) / 1000.0);
}

inline int64_t cellCoord(float v, float w) {
  constexpr double kMaxCell = 1e15;
  const double q = std::floor((double)v / (double)w);
  if (q >= kMaxCell) return (int64_t)kMaxCell;
  if (q <= -kMaxCell) return -(int64_t)kMaxCell;
  return (int64_t)q;
}

inline uint64_t cellKey64(int64_t a, int64_t b, int64_t c) {
  return (((uint64_t)a & 0x1FFFFFULL) << 42) | (((uint64_t)b & 0x1FFFFFULL) << 21) | ((uint64_t)c & 0x1FFFFFULL);
}

inline uint32_t hashKey64(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  return (uint32_t)k;
}

// The finite points by cell: an open-addressed hash of the cells' keys, and the points of one cell side by side.
struct CellBins {
  std::vector<uint64_t> key;             // slot -> the cell's key, ~0 where the slot is empty
  std::vector<int> slotBin;              // slot -> the cell's bin
  uint32_t mask = 0;
  std::vector<uint64_t> seen;            // eight bits a slot, by the key's hash: where one is 0 no cell has that key
  std::vector<uint64_t> binKey;         // bin -> the cell's key
  std::vector<int> off;                  // bin -> its first place, and the end of the last
  std::vector<int> order;                // place -> point
};

struct DsspAtom { float x, y, z, r; int res; };
struct DsspCand { float x, y, z, r2, d; };
struct CellSpan { int beg, end; };

#if LF_SCORES_SOA_AVX2
#if !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2")
#endif
// roundCells' whole groups of four (to nearest only); returns how many values it did
AF3_SCORES_AVX2_NOFMA inline size_t roundCellsAvx2(float* v, int64_t* cell, size_t n, float w) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d k1000 = _mm256_set1_pd(1000.0), vw = _mm256_set1_pd((double)w);
  const __m256d sign = _mm256_set1_pd(-0.0), lim = _mm256_set1_pd(2147483648.0);
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256d t = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(v + i)), k1000);
    const __m256d r = _mm256_div_pd(_mm256_round_pd(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), k1000);
    const __m128 f = _mm256_cvtpd_ps(r);
    _mm_storeu_ps(v + i, f);
    const __m256d q = _mm256_floor_pd(_mm256_div_pd(_mm256_cvtps_pd(f), vw));
    if (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign, q), lim, _CMP_LT_OQ)) == 15) {
      _mm256_storeu_si256((__m256i*)(cell + i), _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(q)));
    } else {
      for (size_t k = i; k < i + 4; ++k) cell[k] = std::isfinite(v[k]) ? cellCoord(v[k], w) : 0;
    }
  }
  return i;
}

// Goes on from q by whole fours of [q, end) to the first four with a point within R2 of point p: their bits, and the place
// after them. Never reads at or past end.
AF3_SCORES_AVX2_NOFMA inline int clashScreenAvx2(const double* bx, const double* by, const double* bz, int p, int q, int end,
                                                 double R2, int* bits) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d px = _mm256_set1_pd(bx[p]), py = _mm256_set1_pd(by[p]), pz = _mm256_set1_pd(bz[p]), vR2 = _mm256_set1_pd(R2);
  *bits = 0;
  while (q + 4 <= end) {
    const __m256d ex = _mm256_sub_pd(px, _mm256_loadu_pd(bx + q));
    const __m256d ey = _mm256_sub_pd(py, _mm256_loadu_pd(by + q));
    const __m256d ez = _mm256_sub_pd(pz, _mm256_loadu_pd(bz + q));
    __m256d xx = _mm256_mul_pd(ex, ex), yy = _mm256_mul_pd(ey, ey), zz = _mm256_mul_pd(ez, ez);
    AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
    const __m256d d2 = _mm256_add_pd(_mm256_add_pd(xx, yy), zz);
    q += 4;
    *bits = _mm256_movemask_pd(_mm256_cmp_pd(d2, vR2, _CMP_LE_OQ));
    if (*bits) break;
  }
  return q;
}

// dsspScreen, eight atoms at a time
AF3_SCORES_AVX2_NOFMA inline int dsspScreenAvx2(const float* bx, const float* by, const float* bz, const float* br,
                                                const CellSpan* span, int spans, const DsspAtom& a, DsspCand* out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const float kWater = 1.4f, kNear = 0.0001f, ar = a.r + kWater;
  const __m256 ax = _mm256_set1_ps(a.x), ay = _mm256_set1_ps(a.y), az = _mm256_set1_ps(a.z);
  const __m256 var = _mm256_set1_ps(ar), water = _mm256_set1_ps(kWater), vnear = _mm256_set1_ps(kNear);
  alignas(32) float sx[8], sy[8], sz[8], sd[8], sr[8];
  int nc = 0;
  for (int s = 0; s < spans; ++s) {
    int q = span[s].beg;
    const int end = span[s].end;
    for (; q + 8 <= end; q += 8) {
      const __m256 ex = _mm256_sub_ps(_mm256_loadu_ps(bx + q), ax);
      const __m256 ey = _mm256_sub_ps(_mm256_loadu_ps(by + q), ay);
      const __m256 ez = _mm256_sub_ps(_mm256_loadu_ps(bz + q), az);
      __m256 xx = _mm256_mul_ps(ex, ex), yy = _mm256_mul_ps(ey, ey), zz = _mm256_mul_ps(ez, ez);
      AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
      const __m256 d2 = _mm256_add_ps(_mm256_add_ps(xx, yy), zz);
      const __m256 rw = _mm256_add_ps(_mm256_loadu_ps(br + q), water);
      const __m256 test = _mm256_add_ps(var, rw);
      const __m256 in = _mm256_and_ps(_mm256_cmp_ps(d2, _mm256_mul_ps(test, test), _CMP_LT_OQ), _mm256_cmp_ps(d2, vnear, _CMP_GT_OQ));
      unsigned bits = (unsigned)_mm256_movemask_ps(in);
      if (!bits) continue;
      _mm256_store_ps(sx, ex);
      _mm256_store_ps(sy, ey);
      _mm256_store_ps(sz, ez);
      _mm256_store_ps(sd, d2);
      _mm256_store_ps(sr, _mm256_mul_ps(rw, rw));
      for (; bits; bits &= bits - 1) {
        const int k = __builtin_ctz(bits);
        out[nc++] = { sx[k], sy[k], sz[k], sr[k], sd[k] };
      }
    }
    for (; q < end; ++q) {
      const float ex = bx[q] - a.x, ey = by[q] - a.y, ez = bz[q] - a.z;
      float xx = ex * ex, yy = ey * ey, zz = ez * ez;
      AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
      const float d2 = xx + yy + zz, rw = br[q] + kWater;
      float test = ar + rw;
      test *= test;
      if (d2 < test && d2 > kNear) out[nc++] = { ex, ey, ez, rw * rw, d2 };
    }
  }
  return nc;
}
#if !defined(__clang__)
#pragma GCC pop_options
#endif
#endif

inline bool scoresAvx2() {
#if LF_SCORES_SOA_AVX2
  static const bool has = __builtin_cpu_supports("avx2");
  return has;
#else
  return false;
#endif
}

// Coordinates to the file's three decimals, in place, and the cell of each (0 where it is not finite: such a point has none)
AF3_SCORES_NOFMA inline void roundCells(float* v, int64_t* cell, size_t n, float w) {
  size_t i = 0;
#if LF_SCORES_SOA_AVX2
  if (scoresAvx2() && std::fegetround() == FE_TONEAREST) i = roundCellsAvx2(v, cell, n, w);
#endif
  for (; i < n; ++i) {
    v[i] = pdbRoundFast(v[i]);
    cell[i] = std::isfinite(v[i]) ? cellCoord(v[i], w) : 0;
  }
}

AF3_HOST_O3 inline void binCells(const float* xyz, const int64_t* cell, int n, CellBins& B) {
  size_t hSize = 1;
  while (hSize < (size_t)n * 2) hSize <<= 1;
  B.mask = (uint32_t)(hSize - 1);
  B.key.assign(hSize, ~0ULL);
  B.slotBin.assign(hSize, -1);
  B.seen.assign(hSize / 8 + 1, 0);
  const uint32_t seenMask = (uint32_t)(hSize * 8 - 1);
  B.binKey.clear();
  std::vector<int> bin(n, -1), count;
  int finite = 0;
  for (int i = 0; i < n; ++i) {
    const float* p = xyz + (size_t)i * 3;
    if (!(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]))) continue;
    const int64_t* c = cell + (size_t)i * 3;
    const uint64_t k = cellKey64(c[0], c[1], c[2]);
    const uint32_t hk = hashKey64(k), bit = hk & seenMask;
    uint32_t h = hk & B.mask;
    while (B.key[h] != ~0ULL && B.key[h] != k) h = (h + 1) & B.mask;
    if (B.key[h] == ~0ULL) {
      B.key[h] = k;
      B.seen[bit >> 6] |= 1ULL << (bit & 63);
      B.slotBin[h] = (int)B.binKey.size();
      B.binKey.push_back(k);
      count.push_back(0);
    }
    bin[i] = B.slotBin[h];
    ++count[bin[i]];
    ++finite;
  }
  const size_t nb = B.binKey.size();
  B.off.assign(nb + 1, 0);
  for (size_t b = 0; b < nb; ++b) B.off[b + 1] = B.off[b] + count[b];
  B.order.resize(finite);
  std::vector<int> at(B.off.begin(), B.off.end() - 1);
  for (int i = 0; i < n; ++i) if (bin[i] >= 0) B.order[at[bin[i]]++] = i;
}

// To nearest only: there a - b is exactly -(b - a), so a pair is looked at once, from the one of its two cells that has the
// other ahead of it. A chain's count only grows, so the answer is known at its 101st clash.
AF3_SCORES_NOFMA inline bool hasClashBins(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                          const float* x) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  std::vector<float> xyz;
  std::vector<int> chain, seq;
  xyz.reserve(atoms.size() * 3);
  chain.reserve(atoms.size());
  seq.reserve(atoms.size());
  std::vector<size_t> chainTot(chains.size(), 0), chainClash(chains.size(), 0);
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (auto& r : chains[c].residues) for (size_t i : r.atoms) {
      const ScoreAtom& a = atoms[i];
      const float* p = x + a.slot * 3;
      xyz.insert(xyz.end(), p, p + 3);
      chain.push_back((int)c);
      seq.push_back(a.seq);
      ++chainTot[c];
    }
  }
  const int n = (int)chain.size();
  if (!n) return false;
  const float R = 1.1f;
  const double R2 = (double)R * R;
  std::vector<int64_t> cell(xyz.size());
  roundCells(xyz.data(), cell.data(), xyz.size(), R);
  CellBins B;
  binCells(xyz.data(), cell.data(), n, B);
  const int m = (int)B.order.size();
  std::vector<double> bx(m), by(m), bz(m);
  std::vector<int> bchain(m), bseq(m);
  for (int p = 0; p < m; ++p) {
    const size_t i = (size_t)B.order[p];
    bx[p] = xyz[i * 3];
    by[p] = xyz[i * 3 + 1];
    bz[p] = xyz[i * 3 + 2];
    bchain[p] = chain[i];
    bseq[p] = seq[i];
  }
  std::vector<char> clash(m, 0);           // (by place: only the counts by chain are read)
  auto one = [&](int p) {
    if (clash[p]) return false;
    clash[p] = 1;
    return ++chainClash[bchain[p]] > 100;
  };
  auto pair = [&](int p, int q) {          // two points within R; true once a chain has its 101st
    if (!(std::abs((int64_t)bseq[p] - (int64_t)bseq[q]) > 1 || bchain[p] != bchain[q])) return false;
    const bool a = one(p), b = one(q);
    return a || b;
  };
#if LF_SCORES_SOA_AVX2
  const bool avx2 = scoresAvx2();
#endif
  const int nb = (int)B.binKey.size();
  const uint64_t* seen = B.seen.data();
  const uint32_t seenMask = (uint32_t)(B.key.size() * 8 - 1);
  for (int u = 0; u < nb; ++u) {
    const uint64_t uk = B.binKey[u];
    const int64_t ux = (int64_t)(uk >> 42), uy = (int64_t)((uk >> 21) & 0x1FFFFF), uz = (int64_t)(uk & 0x1FFFFF);
    const int beg = B.off[u], end = B.off[u + 1];
    CellSpan span[14];
    int spans = 1;                         // (span[0]: the rest of the cell itself)
    for (int d = 14; d < 27; ++d) {        // of the 27 in the order of three loops from -1, those after (0, 0, 0)
      const uint64_t k = cellKey64(ux + d / 9 - 1, uy + d / 3 % 3 - 1, uz + d % 3 - 1);
      const uint32_t hk = hashKey64(k), bit = hk & seenMask;
      if (!((seen[bit >> 6] >> (bit & 63)) & 1)) continue;      // (most of them: a cell of 1.1 A has a tenth of an atom)
      uint32_t h = hk & B.mask;
      while (B.key[h] != ~0ULL && B.key[h] != k) h = (h + 1) & B.mask;
      if (B.key[h] == ~0ULL) continue;
      const int v = B.slotBin[h];
      span[spans++] = { B.off[v], B.off[v + 1] };
    }
    for (int p = beg; p < end; ++p) {
      span[0] = { p + 1, end };
      for (int s = 0; s < spans; ++s) {
        int q = span[s].beg;
        const int qe = span[s].end;
#if LF_SCORES_SOA_AVX2
        while (avx2 && q + 4 <= qe) {
          int bits = 0;
          q = clashScreenAvx2(bx.data(), by.data(), bz.data(), p, q, qe, R2, &bits);
          for (; bits; bits &= bits - 1) if (pair(p, q - 4 + __builtin_ctz((unsigned)bits))) return true;
        }
#endif
        for (; q < qe; ++q) {
          const double ex = bx[p] - bx[q], ey = by[p] - by[q], ez = bz[p] - bz[q];
          double xx = ex * ex, yy = ey * ey, zz = ez * ez;
          AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
          if (xx + yy + zz <= R2 && pair(p, q)) return true;
        }
      }
    }
  }
  for (size_t c = 0; c < chains.size(); ++c)
    if (chainTot[c] && (double)chainClash[c] / chainTot[c] > 0.5) return true;
  return false;
}

// every atom against its 27 cells: any rounding mode
AF3_SCORES_NOFMA inline bool hasClashCells(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                           const float* x) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  struct P { float x, y, z; int chain, seq; };
  std::vector<P> pts;
  pts.reserve(atoms.size());
  for (size_t c = 0; c < chains.size(); ++c) {
    if (!chains[c].polymer) continue;
    for (auto& r : chains[c].residues) for (size_t i : r.atoms) {
      const ScoreAtom& a = atoms[i];
      pts.push_back({ pdbRoundFast(x[a.slot * 3]), pdbRoundFast(x[a.slot * 3 + 1]), pdbRoundFast(x[a.slot * 3 + 2]),
                      (int)c, a.seq });
    }
  }
  const int n = (int)pts.size();
  if (!n) return false;
  const float R = 1.1f;
  const double R2 = (double)R * R;
  auto finitePt = [](const P& p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); };
  auto cell = [&](float v) { return cellCoord(v, R); };
  int hSize = 1;
  while (hSize < n * 2) hSize <<= 1;
  const uint32_t hMask = (uint32_t)(hSize - 1);
  std::vector<uint64_t> cellKey(hSize, ~0ULL);
  std::vector<int> head(hSize, -1), next(n, -1);
  for (int i = 0; i < n; ++i) {
    if (!finitePt(pts[i])) continue;
    const uint64_t k = cellKey64(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z));
    uint32_t h = hashKey64(k) & hMask;
    while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
    if (cellKey[h] == ~0ULL) cellKey[h] = k;
    next[i] = head[h];
    head[h] = i;
  }
  std::vector<char> clash(n, 0);
  for (int i = 0; i < n; ++i) {
    const P& pi = pts[i];
    if (!finitePt(pi)) continue;
    const int64_t cx = cell(pi.x), cy = cell(pi.y), cz = cell(pi.z);
    for (int64_t dx = -1; dx <= 1 && !clash[i]; ++dx)
      for (int64_t dy = -1; dy <= 1 && !clash[i]; ++dy)
        for (int64_t dz = -1; dz <= 1 && !clash[i]; ++dz) {
          const uint64_t k = cellKey64(cx + dx, cy + dy, cz + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          for (int j = head[h]; j != -1; j = next[j]) {
            const P& pj = pts[j];
            const double ex = (double)pi.x - pj.x, ey = (double)pi.y - pj.y, ez = (double)pi.z - pj.z;
            double xx = ex * ex, yy = ey * ey, zz = ez * ez;
            AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
            const double d2 = (xx + yy) + zz;
            if (!(d2 <= R2)) continue;
            if (std::abs((int64_t)pi.seq - (int64_t)pj.seq) > 1 || pi.chain != pj.chain) { clash[i] = 1; break; }
          }
        }
  }
  std::map<int, std::pair<size_t, size_t>> perChain;
  for (int i = 0; i < n; ++i) { auto& v = perChain[pts[i].chain]; v.first++; v.second += clash[i]; }
  for (auto& [c, v] : perChain)
    if (v.second > 100 || (double)v.second / v.first > 0.5) return true;
  return false;
}

inline bool hasClashFast(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains, const float* x) {
#if LF_SCORESFAST_SOA
  if (std::fegetround() == FE_TONEAREST) return hasClashBins(atoms, chains, x);
#endif
  return hasClashCells(atoms, chains, x);
}

struct DotsTable {
  alignas(64) float x[416], y[416], z[416];
  float wSum[402];
  DotsTable() {
    const int N = 200, P = 2 * N + 1;
    const float golden = (1 + std::sqrt(5.0f)) / 2;
    const float kPI = 3.141592653589793238462643383279502884f;
    for (int i = -N; i <= N; ++i) {
      int idx = i + N;
      float lat = std::asin((2.0f * i) / P);
      float lon = static_cast<float>(std::fmod(i, golden) * 2 * kPI / golden);
      x[idx] = std::sin(lon) * std::cos(lat);
      y[idx] = std::cos(lon) * std::cos(lat);
      z[idx] = std::sin(lat);
    }
    for (int idx = 401; idx < 416; ++idx) x[idx] = y[idx] = z[idx] = 0.f;
    const float weight = (4 * kPI) / 401;
    wSum[0] = 0.f;
    for (int k = 1; k <= 401; ++k) wSum[k] = wSum[k - 1] + weight;
  }
};

// the cells of a chain's atoms, for dsspRange
struct DsspGrid {
  const uint64_t* cellKey;
  uint32_t hMask;
#if LF_SCORESFAST_SOA
  const int *slotBin, *off;              // slot -> bin -> places
  const int64_t* cell;                   // atom -> its cell, three each
  const float *bx, *by, *bz, *br;        // by place
#else
  const int *head, *next;
  float cellW;
#endif
};

// The atoms of the spans that reach atom a's water sphere, a itself not (out has room for all); returns how many
AF3_SCORES_NOFMA inline int dsspScreen(const float* bx, const float* by, const float* bz, const float* br,
                                       const CellSpan* span, int spans, const DsspAtom& a, DsspCand* out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const float kWater = 1.4f;
  int nc = 0;
  for (int s = 0; s < spans; ++s)
    for (int q = span[s].beg; q < span[s].end; ++q) {
      const float ex = bx[q] - a.x, ey = by[q] - a.y, ez = bz[q] - a.z;
      float xx = ex * ex, yy = ey * ey, zz = ez * ez;
      AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
      const float d2 = xx + yy + zz;
      float test = (a.r + kWater) + (br[q] + kWater);
      test *= test;
      if (d2 < test && d2 > 0.0001f) out[nc++] = { ex, ey, ez, (br[q] + kWater) * (br[q] + kWater), d2 };
    }
  return nc;
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f")
__attribute__((target("avx512f"), optimize("O3"), noinline))
inline int dsspFreeAvx512(const DotsTable& D, const DsspCand* cands, int nc, float radius) {
  int freeCnt = 0;
  const __m512 vrad = _mm512_set1_ps(radius);
  for (int k = 0; k < 400; k += 16) {
    const __m512 px = _mm512_mul_ps(_mm512_load_ps(D.x + k), vrad);
    const __m512 py = _mm512_mul_ps(_mm512_load_ps(D.y + k), vrad);
    const __m512 pz = _mm512_mul_ps(_mm512_load_ps(D.z + k), vrad);
    __mmask16 alive = 0xFFFFu;
    for (int c = 0; c < nc; ++c) {
      const __m512 ex = _mm512_sub_ps(px, _mm512_set1_ps(cands[c].x));
      const __m512 ey = _mm512_sub_ps(py, _mm512_set1_ps(cands[c].y));
      const __m512 ez = _mm512_sub_ps(pz, _mm512_set1_ps(cands[c].z));
      const __m512 d2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
      alive = _mm512_mask_cmp_ps_mask(alive, _mm512_set1_ps(cands[c].r2), d2, _CMP_LT_OQ);
      if (!alive) break;
    }
    freeCnt += __builtin_popcount((unsigned)alive);
  }
  const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
  int ok = 1;
  for (int c = 0; c < nc; ++c) {
    const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
    if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
  }
  return freeCnt + ok;
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx2")
__attribute__((target("avx2"), optimize("O3"), noinline))
inline int dsspFreeAvx2(const DotsTable& D, const DsspCand* cands, int nc, float radius) {
  int freeCnt = 0;
  const __m256 vrad = _mm256_set1_ps(radius);
  for (int k = 0; k < 400; k += 8) {
    const __m256 px = _mm256_mul_ps(_mm256_load_ps(D.x + k), vrad);
    const __m256 py = _mm256_mul_ps(_mm256_load_ps(D.y + k), vrad);
    const __m256 pz = _mm256_mul_ps(_mm256_load_ps(D.z + k), vrad);
    int alive = 0xff;
    for (int c = 0; c < nc; ++c) {
      const __m256 ex = _mm256_sub_ps(px, _mm256_set1_ps(cands[c].x));
      const __m256 ey = _mm256_sub_ps(py, _mm256_set1_ps(cands[c].y));
      const __m256 ez = _mm256_sub_ps(pz, _mm256_set1_ps(cands[c].z));
      const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
      alive &= _mm256_movemask_ps(_mm256_cmp_ps(_mm256_set1_ps(cands[c].r2), d2, _CMP_LT_OQ));
      if (!alive) break;
    }
    freeCnt += __builtin_popcount(alive);
  }
  const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
  int ok = 1;
  for (int c = 0; c < nc; ++c) {
    const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
    if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
  }
  return freeCnt + ok;
}
#pragma GCC pop_options
#endif

AF3_HOST_O3 inline void dsspRange(const DsspAtom* pts, const DsspGrid& G, int lo, int hi, float* surface) {
  static const DotsTable D;
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
  static const int simdMode = [] {
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
  }();
#endif
  const float kWater = 1.4f;
  auto finiteAtom = [](const DsspAtom& a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); };
  const uint64_t* cellKey = G.cellKey;
  const uint32_t hMask = G.hMask;
  std::vector<DsspCand> cands;
#if LF_SCORES_SOA_AVX2
  const bool avx2 = scoresAvx2();
#endif
#if !LF_SCORESFAST_SOA
  auto cell = [&](float v) { return cellCoord(v, G.cellW); };
  cands.reserve(64);
#endif
  for (int i = lo; i < hi; ++i) {
    const DsspAtom& a = pts[i];
    if (!finiteAtom(a)) {
      surface[i] = 0.f;
      continue;
    }
#if LF_SCORESFAST_SOA
    const int64_t* c = G.cell + (size_t)i * 3;
    CellSpan span[27];
    int spans = 0, nc = 0;
    size_t room = 0;
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const uint64_t k = cellKey64(c[0] + dx, c[1] + dy, c[2] + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          const int b = G.slotBin[h];
          span[spans++] = { G.off[b], G.off[b + 1] };
          room += (size_t)(G.off[b + 1] - G.off[b]);
        }
    if (cands.size() < room) cands.resize(room);
#if LF_SCORES_SOA_AVX2
    if (avx2) {
      nc = dsspScreenAvx2(G.bx, G.by, G.bz, G.br, span, spans, a, cands.data());
    } else
#endif
    {
      nc = dsspScreen(G.bx, G.by, G.bz, G.br, span, spans, a, cands.data());
    }
#else
    cands.clear();
    const int64_t cx = cell(a.x), cy = cell(a.y), cz = cell(a.z);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const uint64_t k = cellKey64(cx + dx, cy + dy, cz + dz);
          uint32_t h = hashKey64(k) & hMask;
          while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
          if (cellKey[h] == ~0ULL) continue;
          for (int j = G.head[h]; j != -1; j = G.next[j]) {
            const DsspAtom& b = pts[j];
            const float ex = b.x - a.x, ey = b.y - a.y, ez = b.z - a.z;
            float xx = ex * ex, yy = ey * ey, zz = ez * ez;
            AF3_SCORES_NO_CONTRACT(xx); AF3_SCORES_NO_CONTRACT(yy); AF3_SCORES_NO_CONTRACT(zz);
            const float d2 = (xx + yy) + zz;
            float test = (a.r + kWater) + (b.r + kWater);
            test *= test;
            if (d2 < test && d2 > 0.0001f)
              cands.push_back({ ex, ey, ez, (b.r + kWater) * (b.r + kWater), d2 });
          }
        }
    const int nc = (int)cands.size();
#endif
    std::sort(cands.begin(), cands.begin() + nc, [](const DsspCand& p, const DsspCand& q) { return p.d < q.d; });
    const float radius = a.r + kWater;
    int freeCnt = 0;
    if (nc == 0) {
      freeCnt = 401;
    } else {
#if defined(__x86_64__)
#if defined(__GNUC__) && !defined(__clang__)
      if (simdMode == 2) {
        freeCnt = dsspFreeAvx512(D, cands.data(), nc, radius);
      } else if (simdMode == 1) {
        freeCnt = dsspFreeAvx2(D, cands.data(), nc, radius);
      } else
#endif
      {
      const __m128 vrad = _mm_set1_ps(radius);
      for (int k = 0; k < 400; k += 4) {
        const __m128 px = _mm_mul_ps(_mm_load_ps(D.x + k), vrad);
        const __m128 py = _mm_mul_ps(_mm_load_ps(D.y + k), vrad);
        const __m128 pz = _mm_mul_ps(_mm_load_ps(D.z + k), vrad);
        int alive = 0xf;
        for (int c = 0; c < nc; ++c) {
          const __m128 ex = _mm_sub_ps(px, _mm_set1_ps(cands[c].x));
          const __m128 ey = _mm_sub_ps(py, _mm_set1_ps(cands[c].y));
          const __m128 ez = _mm_sub_ps(pz, _mm_set1_ps(cands[c].z));
          const __m128 d2 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(ex, ex), _mm_mul_ps(ey, ey)), _mm_mul_ps(ez, ez));
          alive &= _mm_movemask_ps(_mm_cmplt_ps(_mm_set1_ps(cands[c].r2), d2));
          if (!alive) break;
        }
        freeCnt += __builtin_popcount(alive);
      }
      {
        const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
        int ok = 1;
        for (int c = 0; c < nc; ++c) {
          const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
        }
        freeCnt += ok;
      }
      }
#elif defined(LF_SCORES_NEON)
      const float32x4_t vrad = vdupq_n_f32(radius);
      for (int k = 0; k < 400; k += 4) {
        const float32x4_t px = vmulq_f32(vld1q_f32(D.x + k), vrad);
        const float32x4_t py = vmulq_f32(vld1q_f32(D.y + k), vrad);
        const float32x4_t pz = vmulq_f32(vld1q_f32(D.z + k), vrad);
        uint32x4_t alive = vdupq_n_u32(0xffffffffu);
        for (int c = 0; c < nc; ++c) {
          const float32x4_t ex = vsubq_f32(px, vdupq_n_f32(cands[c].x));
          const float32x4_t ey = vsubq_f32(py, vdupq_n_f32(cands[c].y));
          const float32x4_t ez = vsubq_f32(pz, vdupq_n_f32(cands[c].z));
          const float32x4_t d2 = vaddq_f32(vaddq_f32(vmulq_f32(ex, ex), vmulq_f32(ey, ey)), vmulq_f32(ez, ez));
          alive = vandq_u32(alive, vcltq_f32(vdupq_n_f32(cands[c].r2), d2));
          if (vmaxvq_u32(alive) == 0) break;
        }
        freeCnt += (int)(vaddvq_u32(vshrq_n_u32(alive, 31)));
      }
      {
        const float px = D.x[400] * radius, py = D.y[400] * radius, pz = D.z[400] * radius;
        int ok = 1;
        for (int c = 0; c < nc; ++c) {
          const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
        }
        freeCnt += ok;
      }
#else
      for (int k = 0; k < 401; ++k) {
        const float px = D.x[k] * radius, py = D.y[k] * radius, pz = D.z[k] * radius;
        int ok = 1;
        for (int c = 0; c < nc; ++c) {
          const float ex = px - cands[c].x, ey = py - cands[c].y, ez = pz - cands[c].z;
          if (!(cands[c].r2 < ex * ex + ey * ey + ez * ez)) { ok = 0; break; }
        }
        freeCnt += ok;
      }
#endif
    }
    surface[i] = D.wSum[freeCnt] * radius * radius;
  }
}

AF3_HOST_O3 inline std::vector<int> dsspAccessibilityFast(const std::vector<ScoreAtom>& atoms, const ScoreChain& chain,
                                                          const float* x, int maxThreads) {
  const float kWater = 1.4f;
  std::vector<DsspAtom> pts;
  pts.reserve(chain.residues.size() * 9);
#if LF_SCORESFAST_SOA
  std::vector<float> xyz;
  xyz.reserve(chain.residues.size() * 27);
#endif
  for (size_t ri = 0; ri < chain.residues.size(); ++ri)
    for (size_t i : chain.residues[ri].atoms) {
      const ScoreAtom& a = atoms[i];
      if (a.element == "H" || a.element == "D") continue;
      float r = a.name == "N" ? 1.65f : a.name == "CA" ? 1.87f : a.name == "C" ? 1.76f : a.name == "O" ? 1.4f : 1.8f;
#if LF_SCORESFAST_SOA
      const float* p = x + a.slot * 3;
      xyz.insert(xyz.end(), p, p + 3);
      pts.push_back({ 0.f, 0.f, 0.f, r, (int)ri });      // (its place once they are rounded, all together)
#else
      pts.push_back({ pdbRoundFast(x[a.slot * 3]), pdbRoundFast(x[a.slot * 3 + 1]), pdbRoundFast(x[a.slot * 3 + 2]),
                      r, (int)ri });
#endif
    }
  const int n = (int)pts.size();
  const float cellW = 2 * (1.87f + kWater);
#if LF_SCORESFAST_SOA
  std::vector<int64_t> cell(xyz.size());
  roundCells(xyz.data(), cell.data(), xyz.size(), cellW);
  for (size_t i = 0; i < pts.size(); ++i) {
    pts[i].x = xyz[i * 3];
    pts[i].y = xyz[i * 3 + 1];
    pts[i].z = xyz[i * 3 + 2];
  }
  CellBins B;
  binCells(xyz.data(), cell.data(), n, B);
  const size_t m = B.order.size();
  std::vector<float> bx(m), by(m), bz(m), br(m);
  for (size_t q = 0; q < m; ++q) {
    const DsspAtom& a = pts[B.order[q]];
    bx[q] = a.x;
    by[q] = a.y;
    bz[q] = a.z;
    br[q] = a.r;
  }
  const DsspGrid G = { B.key.data(), B.mask, B.slotBin.data(), B.off.data(), cell.data(), bx.data(), by.data(), bz.data(), br.data() };
#else
  auto finiteAtom = [](const DsspAtom& a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); };
  auto cell = [&](float v) { return cellCoord(v, cellW); };
  int hSize = 1;
  while (hSize < n * 2) hSize <<= 1;
  const uint32_t hMask = (uint32_t)(hSize - 1);
  std::vector<uint64_t> cellKey(hSize, ~0ULL);
  std::vector<int> head(hSize, -1), next(n, -1);
  for (int i = 0; i < n; ++i) {
    if (!finiteAtom(pts[i])) continue;
    const uint64_t k = cellKey64(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z));
    uint32_t h = hashKey64(k) & hMask;
    while (cellKey[h] != ~0ULL && cellKey[h] != k) h = (h + 1) & hMask;
    if (cellKey[h] == ~0ULL) cellKey[h] = k;
    next[i] = head[h];
    head[h] = i;
  }
  const DsspGrid G = { cellKey.data(), hMask, head.data(), next.data(), cellW };
#endif
  std::vector<float> surface(n, 0.f);
  int nt = std::max(1, std::min(maxThreads, n / 256 + 1));
  if (nt <= 1 || n < 512) {
    dsspRange(pts.data(), G, 0, n, surface.data());
  } else {
#if LF_SCAN_POOL
    matrixjson::forRanges(n, nt, [&](int, int lo, int hi) {
      dsspRange(pts.data(), G, lo, hi, surface.data());
    });
#else
    std::vector<std::thread> th;
    th.reserve(nt - 1);
    for (int t = 1; t < nt; ++t)
      th.emplace_back(dsspRange, pts.data(), std::cref(G), n * t / nt, n * (t + 1) / nt, surface.data());
    dsspRange(pts.data(), G, 0, n / nt, surface.data());
    for (auto& t : th) t.join();
#endif
  }
  std::vector<float> acc(chain.residues.size(), 0.f);
  for (int i = 0; i < n; ++i) acc[pts[i].res] += surface[i];
  std::vector<int> out(acc.size());
  for (size_t r = 0; r < acc.size(); ++r) out[r] = (int)std::floor(acc[r] + 0.5f);
  return out;
}

inline double fractionDisorderedFast(const std::vector<ScoreAtom>& atoms, const std::vector<ScoreChain>& chains,
                                     const float* x, int maxThreads) {
  std::vector<double> all;
  std::map<std::string, std::vector<double>> bySequence;
  for (auto& c : chains) {
    if (!c.protein) continue;
    std::string seq;
    seq.reserve(c.residues.size());
    for (auto& r : c.residues) seq += r.aa;
    auto it = bySequence.find(seq);
    if (it == bySequence.end())
      it = bySequence.emplace(seq, windowedRasa(dsspAccessibilityFast(atoms, c, x, maxThreads), c)).first;
    all.insert(all.end(), it->second.begin(), it->second.end());
  }
  if (all.empty()) return 0.0;
  size_t over = 0;
  for (double v : all) over += v > 0.581;
  return (double)over / all.size();
}

// (samples: what a seed draws together, RoseTTAFold3's clash rule reads it; parallelSamples: how many are scored at once)
inline StructureScores structureScoresFast(const std::vector<float>& x, const FoldAtoms& fa, int samples, int parallelSamples) {
  const int hw = std::max(1, (int)std::thread::hardware_concurrency());
  static const int perSmpCap = 6;
  const int nt = std::max(1, std::min(parallelSamples > 1 ? perSmpCap : hw, hw / std::max(1, parallelSamples)));
  const bool clash = rf3Scores() ? hasClashChainPairs(fa.atoms, fa.chains, x.data(), false, std::max(1, samples))
                   : chaiScores() ? hasClashChainPairs(fa.atoms, fa.chains, x.data(), true)
                   : protenixScores() || hf3Scores() ? hasClashChainPairs(fa.atoms, fa.chains, x.data())
                   : hasClashFast(fa.atoms, fa.chains, x.data());
  return { clash, fractionDisorderedFast(fa.atoms, fa.chains, x.data(), nt) };
}

}  // namespace scoresfast
