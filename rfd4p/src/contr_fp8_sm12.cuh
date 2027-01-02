// contr_fp8_sm12.cuh - Opt-in default-OFF Blackwell (sm_120a) cuBLASLt FP8 (e4m3 -> f16, FP32 accum)
// batched triangle contraction. Requires LF_RFD4P_TRIIN8=1 for fused e4m3 output + incoming transpose.
#pragma once
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <map>
#include <tuple>
#include "triin8_12.h"

#ifndef LF_RFD4P_CONTR_FP8_SM12
#define LF_RFD4P_CONTR_FP8_SM12 0
#endif
#if LF_RFD4P_CONTR_FP8_SM12 < 0 || LF_RFD4P_CONTR_FP8_SM12 > 2
#error "LF_RFD4P_CONTR_FP8_SM12 must be 0, 1 (std accum), or 2 (fastAccum)"
#endif
#if LF_RFD4P_CONTR_FP8_SM12 && !LF_RFD4P_TRIIN8
#error "LF_RFD4P_CONTR_FP8_SM12 requires LF_RFD4P_TRIIN8=1"
#endif

namespace rfd4p {
namespace contr_fp8_sm12 {

inline constexpr float CONTR_FP8_SCALE = 16.f;
inline constexpr float CONTR_FP8_INV_SCALE2 = 1.f / (CONTR_FP8_SCALE * CONTR_FP8_SCALE);
inline constexpr int CONTR_FP8_MIN_N = 256;

#if LF_RFD4P_CONTR_FP8_SM12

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
    disabled = false;
  }
};

inline State& stateFor(int dev) {
  static LF_TLS std::map<int, State> stByDev;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : stByDev) kv.second.reset();
      stByDev.clear();
    });
    hooked = true;
  }
  return stByDev[dev];
}

inline State& state() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); dev = 0; }
  return stateFor(dev);
}

inline bool enabled() {
  // Intentionally sm_120 only (Blackwell server/consumer desktop; sm_121 Spark untested).
  return ccOf() == 120 && loadedArch() == 120 && fp8Tensor() && !proc().noFp8 && !proc().f32;
}

inline bool prepare(int nc, size_t ps, int cH, bool fastAccum, Plan** outPlan = nullptr) {
  if (!enabled() || cH != triin8_12::H_DIM || nc < CONTR_FP8_MIN_N || (nc & 15) != 0 ||
      ps < (size_t)nc * (size_t)nc || (ps & 15u) != 0) {
    return false;
  }
  State& st = state();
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
      (void)cudaGetLastError();
      st.ws = nullptr;
      st.disabled = true;
      return false;
    }
    st.wsBytes = WS_BYTES;
    ++MEM_GEN;
  }

  Plan pl{};
  if (cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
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
  cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(st.lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 8, res, &got);
  cublasLtMatmulPreferenceDestroy(pref);
  pref = nullptr;
  if (s != CUBLAS_STATUS_SUCCESS || got <= 0) return fail();
  pl.numAlgos = 0;
  const int lim = got > 8 ? 8 : got;
  for (int i = 0; i < lim; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > st.wsBytes) continue;
    pl.algos[pl.numAlgos] = res[i].algo;
    pl.wsSizes[pl.numAlgos] = res[i].workspaceSize;
    ++pl.numAlgos;
  }
  if (pl.numAlgos <= 0) return fail();
  pl.bestIdx = 0;
  pl.tuned = fastAccum || (pl.numAlgos <= 1);
  auto ins = st.plans.emplace(key, pl).first;
  if (outPlan) *outPlan = &ins->second;
  return true;
}

#if LF_RFD4P_TRIIN8_NVF4_SM12 && defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13)
inline size_t sfSize128x4(int m, int kSf) {
  return (size_t)((m + 127) / 128) * (size_t)((kSf + 3) / 4) * 512u;
}

inline bool prepareNvf4(int nc, int kPad, int cH, Plan** outPlan = nullptr) {
  // Enforce (kPad & 63) == 0 so kSf = kPad/16 is a multiple of 4 (required by sm_120 block-scaled 128x128x256).
  if (!enabled() || cH != triin8_12::H_DIM || nc < CONTR_FP8_MIN_N || (nc & 15) != 0 ||
      (kPad & 63) != 0 || kPad < nc) {
    return false;
  }
  State& st = state();
  if (st.disabled) return false;
  const auto key = std::make_tuple(nc, (size_t)kPad, cH, 99);
  auto it = st.plans.find(key);
  if (it != st.plans.end()) {
    if (outPlan) *outPlan = &it->second;
    return true;
  }
  if (capturingNow()) return false;
  if (!st.lt) {
    if (cublasLtCreate(&st.lt) != CUBLAS_STATUS_SUCCESS) { st.disabled = true; return false; }
  }
  constexpr size_t WS_BYTES = (size_t)32 << 20;
  if (!st.ws) {
    if (keptMalloc(&st.ws, WS_BYTES) != cudaSuccess || !st.ws) {
      (void)cudaGetLastError(); st.ws = nullptr; st.disabled = true; return false;
    }
    st.wsBytes = WS_BYTES; ++MEM_GEN;
  }
  Plan pl{};
  cublasLtMatrixLayout_t lc = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  auto fail = [&]() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (pl.op) cublasLtMatmulDescDestroy(pl.op);
    if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
    if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
    if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    (void)cudaGetLastError();
    return false;
  };
  if (cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return fail();
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  const int32_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  // cuBLASLt heuristic query requires non-null A/B_SCALE_POINTER; runNvf4 overwrites them before matmul.
  if (cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof scaleMode) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof scaleMode) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &st.ws, sizeof st.ws) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &st.ws, sizeof st.ws) != CUBLAS_STATUS_SUCCESS) {
    return fail();
  }
  if (cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_4F_E2M1, kPad, nc, kPad) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_4F_E2M1, kPad, nc, kPad) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, nc, nc, nc) != CUBLAS_STATUS_SUCCESS) {
    return fail();
  }
  const int64_t strAB = (int64_t)nc * (int64_t)kPad;
  const int64_t strCD = (int64_t)nc * (int64_t)nc;
  for (auto l : {pl.la, pl.lb}) {
    if (cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cH, sizeof cH) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strAB, sizeof strAB) != CUBLAS_STATUS_SUCCESS) {
      return fail();
    }
  }
  if (cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cH, sizeof cH) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strCD, sizeof strCD) != CUBLAS_STATUS_SUCCESS) {
    return fail();
  }
  pl.lc = lc; lc = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &st.wsBytes, sizeof st.wsBytes) != CUBLAS_STATUS_SUCCESS) {
    return fail();
  }
  cublasLtMatmulHeuristicResult_t res[8]{};
  int got = 0;
  const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(st.lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 8, res, &got);
  cublasLtMatmulPreferenceDestroy(pref); pref = nullptr;
  if (hs != CUBLAS_STATUS_SUCCESS || got <= 0) return fail();
  pl.numAlgos = 0;
  const int lim = got > 8 ? 8 : got;
  for (int i = 0; i < lim; ++i) {
    if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > st.wsBytes) continue;
    pl.algos[pl.numAlgos] = res[i].algo;
    pl.wsSizes[pl.numAlgos] = res[i].workspaceSize;
    ++pl.numAlgos;
  }
  if (pl.numAlgos <= 0) return fail();
  pl.bestIdx = 0;
  pl.tuned = (pl.numAlgos <= 1);
  auto ins = st.plans.emplace(key, pl).first;
  if (outPlan) *outPlan = &ins->second;
  return true;
}

inline bool runNvf4(const uint8_t* b4, const uint8_t* sfB, const uint8_t* a4, const uint8_t* sfA,
                    half* xT, int nc, int kPad, int cH, float alpha) {
  Plan* pl = nullptr;
  if (!prepareNvf4(nc, kPad, cH, &pl) || !pl) return false;
  State& st = state();
  const float beta = 0.f;
  // A_SCALE_POINTER matches operand 1 (b4), B_SCALE_POINTER matches operand 2 (a4).
  if (cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sfB, sizeof sfB) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(pl->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sfA, sizeof sfA) != CUBLAS_STATUS_SUCCESS) {
    (void)cudaGetLastError(); return false;
  }
  if (!pl->tuned && !capturingNow()) {
    float bestMs = 1e30f;
    int bestIdx = 0;
    bool anyOk = false;
    bool evReady = false;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
      evReady = true;
      for (int k = 0; k < pl->numAlgos; ++k) {
        if (pl->wsSizes[k] > st.wsBytes) continue;
        if (cublasLtMatmul(st.lt, pl->op, &alpha, b4, pl->la, a4, pl->lb, &beta, xT, pl->lc, xT, pl->lc,
                           &pl->algos[k], st.ws, pl->wsSizes[k], STREAM) != CUBLAS_STATUS_SUCCESS) {
          (void)cudaGetLastError(); continue;
        }
        if (cudaEventRecord(ev0, STREAM) != cudaSuccess) {
          (void)cudaGetLastError(); continue;
        }
        if (cublasLtMatmul(st.lt, pl->op, &alpha, b4, pl->la, a4, pl->lb, &beta, xT, pl->lc, xT, pl->lc,
                           &pl->algos[k], st.ws, pl->wsSizes[k], STREAM) != CUBLAS_STATUS_SUCCESS) {
          (void)cudaGetLastError(); continue;
        }
        if (cudaEventRecord(ev1, STREAM) != cudaSuccess) {
          (void)cudaGetLastError(); continue;
        }
        if (cudaEventSynchronize(ev1) == cudaSuccess) {
          float ms = 0.f;
          if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess) {
            if (!anyOk || ms < bestMs) { bestMs = ms; bestIdx = k; anyOk = true; }
          } else {
            (void)cudaGetLastError();
          }
        } else {
          (void)cudaGetLastError();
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
  if (cublasLtMatmul(st.lt, pl->op, &alpha, b4, pl->la, a4, pl->lb, &beta, xT, pl->lc, xT, pl->lc,
                     &pl->algos[idx], st.ws, pl->wsSizes[idx], STREAM) != CUBLAS_STATUS_SUCCESS) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}
#else
inline size_t sfSize128x4(int, int) { return 0u; }
inline bool prepareNvf4(int, int, int, Plan** = nullptr) { return false; }
inline bool runNvf4(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, half*, int, int, int, float) { return false; }
#endif

inline bool run(const uint8_t* b8, const uint8_t* a8, half* xT, int nc, size_t ps, int cH, float alpha) {
  constexpr bool fastAccum = (LF_RFD4P_CONTR_FP8_SM12 == 2);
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
        cudaEventRecord(ev0, STREAM);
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
        cudaEventRecord(ev1, STREAM);
        cudaEventSynchronize(ev1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (!anyOk || ms < bestMs) { bestMs = ms; bestIdx = k; anyOk = true; }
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
  CB(cublasLtMatmul(st.lt, pl->op, &alpha, b8, pl->la, a8, pl->lb, &beta, xT, pl->lc, xT, pl->lc,
                    &pl->algos[idx], st.ws, pl->wsSizes[idx], STREAM));
  return true;
}

#else
inline bool enabled() { return false; }
inline bool prepare(int, size_t, int, bool) { return false; }
inline bool run(const uint8_t*, const uint8_t*, half*, int, size_t, int, float) { return false; }
inline size_t sfSize128x4(int, int) { return 0u; }
inline bool prepareNvf4(int, int, int) { return false; }
inline bool runNvf4(const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, half*, int, int, int, float) { return false; }
#endif

}  // namespace contr_fp8_sm12
}  // namespace rfd4p
