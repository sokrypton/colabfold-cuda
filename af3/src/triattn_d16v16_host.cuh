// triattn_d16v16_host.cuh - Load-time weight-absorbed D_qk=16, D_v=16 preparation
// for TriAttn-D16V16 (CuBeans2). Included inside pairtrack.cuh ONLY when
// LF_TRIATTN_D16V16 && defined(LF_AF3_MAIN_TU).
//
// Invariants:
//   - Zero runtime basis, zero external data, zero calibration, zero cuSOLVER/libcuda deps.
//   - Exact thin-QR identity: W_q = Q_q R_q, W_k = Q_k R_k => W_q^T W_k = Q_q (R_q R_k^T) Q_k^T,
//     solved via deterministic 32x32 Jacobi SVD (FP64) on CPU once per layer (<6 ms total).
//   - Atomic single HeldSlab per layer (registered in FORGET_HOOKS); OOM falls back to stock.
//   - Never mutates stock weights: --approx off / retry (PV_HACC_OFF/HOLD) stay 0-byte exact.
#pragma once
#include "triattn_d16v16.h"

#if LF_TRIATTN_D16V16 && defined(LF_AF3_MAIN_TU)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace triattn_d16v16_host {

inline LF_TLS bool MODEL_OK = false;

struct Entry {
  wide_ada_slab::HeldSlab slab{};
  const half* qkvg = nullptr;   // [128, 512] FP16 (Q_r, K_r, V_r in lanes 0..15; G exact 0..31)
  const half* uv   = nullptr;   // [4, 16, 32] FP16
  bool valid = false;
};

struct State {
  bool hooked = false;
  bool declined = false;
  std::unordered_map<std::string, Entry> cache;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache(bool trimPoolAfter = false) {
  State& s = state();
  s.declined = false;
  wide_ada_slab::freeHeldSlabs([&](auto&& fn) {
    for (auto& kv : s.cache) fn(kv.second.slab);
  }, trimPoolAfter);
  s.cache.clear();
}

// Deterministic FP64 symmetric Jacobi eigendecomposition of M[32][32] -> V[32][32] cols, evals[32] desc.
inline void jacobiSym32(double M[32][32], double V[32][32], double evals[32]) {
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j)
      V[i][j] = (i == j) ? 1.0 : 0.0;

  for (int sweep = 0; sweep < 20; ++sweep) {
    double maxOff = 0.0;
    for (int p = 0; p < 31; ++p) {
      for (int q = p + 1; q < 32; ++q) {
        const double apq = M[p][q];
        const double aabs = fabs(apq);
        if (aabs > maxOff) maxOff = aabs;
        if (aabs <= 1e-15) continue;
        const double app = M[p][p], aqq = M[q][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
        const double c = 1.0 / sqrt(1.0 + t * t);
        const double s = t * c;
        M[p][p] = app - t * apq;
        M[q][q] = aqq + t * apq;
        M[p][q] = M[q][p] = 0.0;
        for (int k = 0; k < 32; ++k) {
          if (k == p || k == q) continue;
          const double mkp = M[k][p], mkq = M[k][q];
          M[k][p] = M[p][k] = c * mkp - s * mkq;
          M[k][q] = M[q][k] = s * mkp + c * mkq;
        }
        for (int k = 0; k < 32; ++k) {
          const double vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
    if (maxOff <= 1e-13) break;
  }

  int ord[32];
  for (int i = 0; i < 32; ++i) ord[i] = i;
  std::sort(ord, ord + 32, [&](int a, int b) {
    if (M[a][a] != M[b][b]) return M[a][a] > M[b][b];
    return a < b;
  });
  double Vs[32][32];
  for (int j = 0; j < 32; ++j) {
    evals[j] = M[ord[j]][ord[j]];
    for (int i = 0; i < 32; ++i) Vs[i][j] = V[i][ord[j]];
  }
  memcpy(V, Vs, sizeof(Vs));
}

// Modified Gram-Schmidt thin QR of W[128][32] -> Q[128][32], R[32][32].
inline void thinQR128x32(const double W[128][32], double Q[128][32], double R[32][32]) {
  memset(R, 0, sizeof(double) * 32 * 32);
  for (int i = 0; i < 128; ++i)
    for (int j = 0; j < 32; ++j)
      Q[i][j] = W[i][j];

  for (int j = 0; j < 32; ++j) {
    // Re-orthogonalize twice for FP64 stability.
    for (int pass = 0; pass < 2; ++pass) {
      for (int i = 0; i < j; ++i) {
        double dot = 0.0;
        for (int r = 0; r < 128; ++r) dot += Q[r][i] * Q[r][j];
        R[i][j] += dot;
        for (int r = 0; r < 128; ++r) Q[r][j] -= dot * Q[r][i];
      }
    }
    double nrm = 0.0;
    for (int r = 0; r < 128; ++r) nrm += Q[r][j] * Q[r][j];
    nrm = sqrt(nrm);
    R[j][j] = nrm;
    if (nrm > 1e-15) {
      const double inv = 1.0 / nrm;
      for (int r = 0; r < 128; ++r) Q[r][j] *= inv;
    } else {
      for (int r = 0; r < 128; ++r) Q[r][j] = 0.0;
    }
  }
}

// Deterministic one-sided Jacobi SVD of M[32][32] = U[32][32] diag(S[32]) V[32][32]^T.
inline void svd32(const double M[32][32], double U[32][32], double S[32], double V[32][32]) {
  double G[32][32];
  for (int i = 0; i < 32; ++i) {
    for (int j = i; j < 32; ++j) {
      double s = 0.0;
      for (int k = 0; k < 32; ++k) s += M[k][i] * M[k][j];
      G[i][j] = G[j][i] = s;
    }
  }
  double ev[32];
  jacobiSym32(G, V, ev);
  for (int j = 0; j < 32; ++j) {
    S[j] = (ev[j] > 0.0) ? sqrt(ev[j]) : 0.0;
    if (S[j] > 1e-14) {
      const double inv = 1.0 / S[j];
      for (int i = 0; i < 32; ++i) {
        double acc = 0.0;
        for (int k = 0; k < 32; ++k) acc += M[i][k] * V[k][j];
        U[i][j] = acc * inv;
      }
    } else {
      for (int i = 0; i < 32; ++i) U[i][j] = 0.0;
    }
  }
}

// Prepare (or look up) cached D16V16 weights for one pairAttention layer.
// Returns nullptr if ineligible, unavailable, capturing, or OOM (caller falls back to stock).
inline const Entry* getOrBuild(const std::string& pre, const half* dOrigQkvg,
                               int C, int Wd, int heads, int D) {
  if (!MODEL_OK || C != 128 || Wd != 128 || heads != 4 || D != 32) return nullptr;
  if (ccOf() != 70 || !triattn_d16v16::ready()) return nullptr;
  if (!approxAllowed(2) || !lfmath::allowApprox()) return nullptr;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  if (pre.rfind("trunk.pairformerBlocks.", 0) != 0) return nullptr;

  State& st = state();
  if (!st.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    st.hooked = true;
  }
  auto it = st.cache.find(pre);
  if (it != st.cache.end()) return it->second.valid ? &it->second : nullptr;

  if (st.declined) return nullptr;

  // Never allocate or sync during CUDA graph capture.
  if (capturingNow() || !dOrigQkvg) return nullptr;

  const size_t qkvgElems = 128u * 512u;
  const size_t uvElems   = 4u * 16u * 32u;
  const size_t totalBytes = (qkvgElems + uvElems) * sizeof(half);

  Entry ent{};
  if (!wide_ada_slab::allocHeldSlab(ent.slab, totalBytes)) {
    st.declined = true;
    return nullptr;
  }

  std::vector<half> hOrig(qkvgElems);
  if (cudaMemcpyAsync(hOrig.data(), dOrigQkvg, qkvgElems * sizeof(half), cudaMemcpyDeviceToHost, STREAM) != cudaSuccess ||
      cudaStreamSynchronize(STREAM) != cudaSuccess) {
    (void)cudaGetLastError();
    wide_ada_slab::freeHeldSlabOne(ent.slab);
    st.declined = true;
    return nullptr;
  }

  std::vector<half> hNew(hOrig);
  std::vector<half> hUv(uvElems, __float2half(0.f));

  for (int h = 0; h < 4; ++h) {
    const int cQ = 0 * 128 + h * 32;
    const int cK = 1 * 128 + h * 32;
    const int cV = 2 * 128 + h * 32;

    double Wq[128][32], Wk[128][32], Wv[128][32];
    for (int i = 0; i < 128; ++i) {
      for (int j = 0; j < 32; ++j) {
        Wq[i][j] = (double)__half2float(hOrig[(size_t)i * 512u + (size_t)(cQ + j)]);
        Wk[i][j] = (double)__half2float(hOrig[(size_t)i * 512u + (size_t)(cK + j)]);
        Wv[i][j] = (double)__half2float(hOrig[(size_t)i * 512u + (size_t)(cV + j)]);
      }
    }

    // 1. Exact Q/K bilinear rank-16 SVD via thin QR: Wq^T Wk = Qq (Rq Rk^T) Qk^T
    double Qq[128][32], Rq[32][32], Qk[128][32], Rk[32][32];
    thinQR128x32(Wq, Qq, Rq);
    thinQR128x32(Wk, Qk, Rk);
    double M32[32][32];
    for (int i = 0; i < 32; ++i) {
      for (int j = 0; j < 32; ++j) {
        double s = 0.0;
        for (int k = 0; k < 32; ++k) s += Rq[i][k] * Rk[j][k];
        M32[i][j] = s;
      }
    }
    double U32[32][32], S32[32], V32[32][32];
    svd32(M32, U32, S32, V32);
    // Reject non-finite values cleanly (fallback to stock).
    for (int r = 0; r < 16; ++r) {
      if (!std::isfinite(S32[r])) {
        wide_ada_slab::freeHeldSlabOne(ent.slab);
        ent.valid = false;
        st.cache[pre] = ent;
        return nullptr;
      }
    }
    for (int i = 0; i < 128; ++i) {
      for (int r = 0; r < 16; ++r) {
        const double sr = sqrt(S32[r]);
        double qv = 0.0, kv = 0.0;
        for (int k = 0; k < 32; ++k) {
          qv += Qq[i][k] * U32[k][r];
          kv += Qk[i][k] * V32[k][r];
        }
        hNew[(size_t)i * 512u + (size_t)(cQ + r)] = __float2half((float)(qv * sr));
        hNew[(size_t)i * 512u + (size_t)(cK + r)] = __float2half((float)(kv * sr));
      }
      for (int r = 16; r < 32; ++r) {
        hNew[(size_t)i * 512u + (size_t)(cQ + r)] = __float2half(0.f);
        hNew[(size_t)i * 512u + (size_t)(cK + r)] = __float2half(0.f);
      }
    }

    // 2. Exact V rank-16 SVD via 32x32 Gram eigendecomp: Wv' = Wv @ Vw[:, :16], Uv = Vw[:, :16]^T
    double Gv[32][32];
    for (int i = 0; i < 32; ++i) {
      for (int j = i; j < 32; ++j) {
        double s = 0.0;
        for (int k = 0; k < 128; ++k) s += Wv[k][i] * Wv[k][j];
        Gv[i][j] = Gv[j][i] = s;
      }
    }
    double Vw[32][32], ev[32];
    jacobiSym32(Gv, Vw, ev);
    for (int i = 0; i < 128; ++i) {
      for (int r = 0; r < 16; ++r) {
        double vv = 0.0;
        for (int k = 0; k < 32; ++k) vv += Wv[i][k] * Vw[k][r];
        hNew[(size_t)i * 512u + (size_t)(cV + r)] = __float2half((float)vv);
      }
      for (int r = 16; r < 32; ++r) {
        hNew[(size_t)i * 512u + (size_t)(cV + r)] = __float2half(0.f);
      }
    }
    for (int r = 0; r < 16; ++r) {
      for (int d = 0; d < 32; ++d) {
        hUv[((size_t)h * 16u + (size_t)r) * 32u + (size_t)d] = __float2half((float)Vw[d][r]);
      }
    }
  }

  half* dNew = reinterpret_cast<half*>(ent.slab.ptr);
  half* dUv  = dNew + qkvgElems;
  if (cudaMemcpyAsync(dNew, hNew.data(), qkvgElems * sizeof(half), cudaMemcpyHostToDevice, STREAM) != cudaSuccess ||
      cudaMemcpyAsync(dUv, hUv.data(), uvElems * sizeof(half), cudaMemcpyHostToDevice, STREAM) != cudaSuccess ||
      cudaStreamSynchronize(STREAM) != cudaSuccess) {
    (void)cudaGetLastError();
    wide_ada_slab::freeHeldSlabOne(ent.slab);
    st.declined = true;
    return nullptr;
  }

  ent.qkvg = dNew;
  ent.uv   = dUv;
  ent.valid = true;
  auto [ins, ok] = st.cache.emplace(pre, ent);
  (void)ok;
  return &ins->second;
}

}  // namespace triattn_d16v16_host

#endif  // LF_TRIATTN_D16V16 && defined(LF_AF3_MAIN_TU)
