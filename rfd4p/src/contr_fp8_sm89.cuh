// Default-OFF Ada (sm_89) cuBLASLt FP8 (e4m3 -> f16, FP32 accumulate) batched triangle contraction.
// Requires LF_RFD4P_TRIIN8_SM89=1 for fused e4m3 output + incoming transpose in triInI8F8K.
#pragma once
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <map>
#include <tuple>
#include <vector>
#include "tri_i8_80.h"

namespace rfd4p {
namespace contr_fp8_sm89 {

inline constexpr float CONTR_FP8_SCALE = 16.f;
inline constexpr float CONTR_FP8_INV_SCALE2 = 1.f / (CONTR_FP8_SCALE * CONTR_FP8_SCALE);
inline constexpr int CONTR_FP8_MIN_N = 256;

#if LF_RFD4P_CONTR_FP8_SM89

struct Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr;
  cublasLtMatrixLayout_t lb = nullptr;
  cublasLtMatrixLayout_t lc = nullptr;
  cublasLtMatmulAlgo_t algos[8]{};
  size_t wsSizes[8]{};
  int numAlgos = 0;
  int bestIdx = 0;
  bool tuned = false;
};

struct State {
  cublasLtHandle_t lt = nullptr;
  void* ws = nullptr;
  size_t wsBytes = 0;
  std::map<std::tuple<int, size_t, int, int>, Plan> plans;
  int boundDev = -1;
  bool hooked = false;
  bool disabled = false;

  void reset() {
    for (auto& [k, pl] : plans) {
      if (pl.op) cublasLtMatmulDescDestroy(pl.op);
      if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
      if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
      if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
    }
    plans.clear();
    if (ws) {
      CK(lfFree(ws));
      ws = nullptr;
      wsBytes = 0;
      ++MEM_GEN;
    }
    if (lt) {
      cublasLtDestroy(lt);
      lt = nullptr;
    }
    boundDev = -1;
    disabled = false;
  }
};

inline State& state() {
  static LF_TLS State st;
  if (!st.hooked) {
    FORGET_HOOKS.push_back([] { state().reset(); });
    st.hooked = true;
  }
  return st;
}

inline bool enabled() {
  return ccOf() == 89 && loadedArch() == 89 && fp8Tensor() && !proc().noFp8 && !proc().f32;
}

inline bool prepare(int nc, size_t ps, int cH, bool fastAccum, Plan** outPlan = nullptr) {
  if (!enabled() || cH != tri_i8_80::TRI_H || nc < CONTR_FP8_MIN_N || (nc & 15) != 0 ||
      ps < (size_t)nc * (size_t)nc || (ps & 15u) != 0) {
    return false;
  }
  State& st = state();
  int curDev = -1;
  if (cudaGetDevice(&curDev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (st.boundDev >= 0 && st.boundDev != curDev) {
    if (capturingNow()) return false;
    st.reset();
  }
  if (st.boundDev < 0) st.boundDev = curDev;
  if (st.disabled) return false;
  const int fa = fastAccum ? 1 : 0;
  const auto key = std::make_tuple(nc, ps, cH, fa);
  auto it = st.plans.find(key);
  if (it != st.plans.end()) {
    if (outPlan) *outPlan = &it->second;
    return true;
  }
  if (capturingNow()) return false;

  if (!st.lt) {
    if (cublasLtCreate(&st.lt) != CUBLAS_STATUS_SUCCESS) {
      st.disabled = true;
      return false;
    }
  }
  constexpr size_t WS_BYTES = (size_t)32 << 20;
  if (!st.ws) {
    if (keptMalloc(&st.ws, WS_BYTES) != cudaSuccess || !st.ws) {
      cudaGetLastError();
      st.ws = nullptr;
      st.disabled = true;
      return false;
    }
    st.wsBytes = WS_BYTES;
    ++MEM_GEN;
  }

  Plan pl{};
  cublasStatus_t s = cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  if (s != CUBLAS_STATUS_SUCCESS) return false;
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  int8_t faByte = (int8_t)fa;
  const int64_t stride = (int64_t)ps;
  cublasLtMatmulPreference_t pref = nullptr;
  auto fail = [&]() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (pl.op) cublasLtMatmulDescDestroy(pl.op);
    if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
    if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
    if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
    return false;
  };
  if (cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &faByte, sizeof faByte) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, nc, nc, nc) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, nc, nc, nc) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16F, nc, nc, nc) != CUBLAS_STATUS_SUCCESS) {
    return fail();
  }
  for (auto l : {pl.la, pl.lb, pl.lc}) {
    if (cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cH, sizeof cH) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof stride) != CUBLAS_STATUS_SUCCESS) {
      return fail();
    }
  }
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &st.wsBytes, sizeof st.wsBytes) != CUBLAS_STATUS_SUCCESS) {
    return fail();
  }
  cublasLtMatmulHeuristicResult_t res[8]{};
  int got = 0;
  s = cublasLtMatmulAlgoGetHeuristic(st.lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 8, res, &got);
  cublasLtMatmulPreferenceDestroy(pref);
  pref = nullptr;
  if (s != CUBLAS_STATUS_SUCCESS || got <= 0) return fail();
  pl.numAlgos = 0;
  const int lim = got > 8 ? 8 : got;
  for (int i = 0; i < lim; ++i) {
    if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= st.wsBytes) {
      pl.algos[pl.numAlgos] = res[i].algo;
      pl.wsSizes[pl.numAlgos] = res[i].workspaceSize;
      ++pl.numAlgos;
    }
  }
  if (pl.numAlgos == 0) return fail();
  pl.bestIdx = 0;
  // On sm_89, cuBLASLt heuristic res[0] is within 0.53% of best for fastAccum=1 (n=272..1008),
  // avoiding ~108 ms of one-time autotuning inside single-design sampling; std (fastAccum=0)
  // can be 15-37% off on res[0] and keeps the eager-only autotune.
  pl.tuned = fastAccum || (pl.numAlgos <= 1);
  auto ins = st.plans.emplace(key, pl).first;
  if (outPlan) *outPlan = &ins->second;
  return true;
}

inline bool run(const uint8_t* b8, const uint8_t* a8, half* xT, int nc, size_t ps, int cH, float alpha) {
  constexpr bool fastAccum = (LF_RFD4P_CONTR_FP8_SM89 == 2);
  Plan* pl = nullptr;
  if (!prepare(nc, ps, cH, fastAccum, &pl) || !pl) return false;
  State& st = state();
  const float beta = 0.f;
  if (!pl->tuned && !capturingNow()) {
    float bestMs = 1e30f;
    int bestIdx = 0;
    bool anyOk = false;
    bool evReady = false;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
      evReady = true;
      const int reps = nc >= 768 ? 1 : 2;
      for (int k = 0; k < pl->numAlgos; ++k) {
        if (pl->wsSizes[k] > st.wsBytes) continue;
        if (cublasLtMatmul(st.lt, pl->op, &alpha, b8, pl->la, a8, pl->lb, &beta, xT, pl->lc, xT, pl->lc,
                           &pl->algos[k], st.ws, pl->wsSizes[k], STREAM) != CUBLAS_STATUS_SUCCESS) {
          (void)cudaGetLastError();
          continue;
        }
        if (cudaEventRecord(ev0, STREAM) != cudaSuccess) {
          (void)cudaGetLastError();
          continue;
        }
        bool ok = true;
        for (int r = 0; r < reps; ++r) {
          if (cublasLtMatmul(st.lt, pl->op, &alpha, b8, pl->la, a8, pl->lb, &beta, xT, pl->lc, xT, pl->lc,
                             &pl->algos[k], st.ws, pl->wsSizes[k], STREAM) != CUBLAS_STATUS_SUCCESS) {
            (void)cudaGetLastError();
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        if (cudaEventRecord(ev1, STREAM) != cudaSuccess ||
            cudaEventSynchronize(ev1) != cudaSuccess) {
          (void)cudaGetLastError();
          continue;
        }
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
          (void)cudaGetLastError();
          continue;
        }
        if (!anyOk || ms < bestMs) {
          bestMs = ms;
          bestIdx = k;
          anyOk = true;
        }
      }
    } else {
      (void)cudaGetLastError();
    }
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (evReady && !anyOk) return false;
    if (evReady) { pl->bestIdx = bestIdx; pl->tuned = true; }
  }
  const int idx = pl->bestIdx;
  if (idx < 0 || idx >= pl->numAlgos || pl->wsSizes[idx] > st.wsBytes) return false;
  CB(cublasLtMatmul(st.lt, pl->op, &alpha, b8, pl->la, a8, pl->lb, &beta, xT, pl->lc, xT, pl->lc,
                    &pl->algos[idx], st.ws, pl->wsSizes[idx], STREAM));
  return true;
}

#else

inline bool enabled() { return false; }
inline bool prepare(int, size_t, int, bool) { return false; }
inline bool run(const uint8_t*, const uint8_t*, half*, int, size_t, int, float) { return false; }

#endif

}  // namespace contr_fp8_sm89
}  // namespace rfd4p
