// Zero-sync sampling support + per-(depth, wantInsertion) CUDA Graph capture for rfd4p::forward.
//
// Guarded by LF_RFD4P_GRAPH80 (default 1). Captures the entire multi-cycle trunk forward pass on
// fixed device staging buffers after an eager warm-up pass primes all lazy weight caches, scratch
// slots, smem attributes, and cuBLAS / cuBLASLt plans. Cross-arch (sm_75..sm_120a), bit-exact vs
// eager, and gracefully falls back to eager on OOM or capture failure without terminating --serve.
#pragma once

#ifndef LF_RFD4P_GRAPH80
#define LF_RFD4P_GRAPH80 1
#endif

#if LF_RFD4P_GRAPH80
#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace rfd4p {
namespace graph80 {

// Persistent 32 MiB cuBLAS workspace so cublasGemmEx / cublasGemmStridedBatchedEx never allocate
// internally during CUDA stream capture. Bound once before the first eager pass so eager and
// captured passes select identical cuBLAS algorithms.
inline bool ensureCublasWorkspace() {
  static LF_TLS void* ws = nullptr;
  static LF_TLS cublasHandle_t boundH = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (ws) {
        cudaStreamSynchronize(STREAM);
        if (H && boundH == H) cublasSetWorkspace(H, nullptr, 0);
        lfFree(ws);
        ws = nullptr;
        ++MEM_GEN;
      }
      boundH = nullptr;
    });
    hooked = true;
  }
  if (!H) return false;
  if (ws && boundH == H) return true;
  constexpr size_t WS_BYTES = (size_t)32 << 20;
  if (!ws) {
    if (keptMalloc(&ws, WS_BYTES) != cudaSuccess || !ws) {
      cudaGetLastError();
      ws = nullptr;
      return false;
    }
  }
  cudaStreamSynchronize(STREAM);
  if (cublasSetWorkspace(H, ws, WS_BYTES) != CUBLAS_STATUS_SUCCESS) {
    lfFree(ws);
    (void)cudaGetLastError();
    ws = nullptr;
    boundH = nullptr;
    ++MEM_GEN;
    return false;
  }
  boundH = H;
  return true;
}

struct TrunkGraphCache {
  struct Key {
    int depth = 0;
    bool wantInsertion = false;
    bool operator<(const Key& o) const {
      if (depth != o.depth) return depth < o.depth;
      return wantInsertion < o.wantInsertion;
    }
  };

  // Fixed device staging buffers so every captured graph reads constant device addresses.
  // Allocated strictly via non-fatal devMalloc and freed immediately on partial failure,
  // graph refusal, reset(), or destruction so tight VRAM never terminates --serve.
  float* cond0Buf = nullptr;
  float* cond1Buf = nullptr;
  float* pairCondBuf = nullptr;
  std::vector<float*> bucketBufs;
  std::vector<const float*> bucketPtrs;
  size_t condFloats = 0;
  size_t pairCondFloats = 0;

  std::map<Key, cudaGraphExec_t> execs;
  uint64_t capturedMemGen = 0;
  int primedMaxDepth = 0;
  bool primedInsertion = false;
  bool graphRefused = false;
  bool wsReady = false;
  bool stagingReady = false;

  TrunkGraphCache() = default;
  TrunkGraphCache(const TrunkGraphCache&) = delete;
  TrunkGraphCache& operator=(const TrunkGraphCache&) = delete;

  bool ready() const { return wsReady && stagingReady && !graphRefused; }

  void destroyExecs() {
    if (!execs.empty()) {
      cudaStreamSynchronize(STREAM);
      for (auto& kv : execs) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
      }
      execs.clear();
      SLOT_CAPTURED.clear();
    }
    capturedMemGen = 0;
  }

  void destroyAll() {
    destroyExecs();
    primedMaxDepth = 0;
    primedInsertion = false;
  }

  void freeStaging() {
    bool any = (cond0Buf != nullptr) || (cond1Buf != nullptr) || (pairCondBuf != nullptr);
    for (float* p : bucketBufs) any = any || (p != nullptr);
    if (any) {
      cudaStreamSynchronize(STREAM);
      if (cond0Buf) { lfFree(cond0Buf); cond0Buf = nullptr; }
      if (cond1Buf) { lfFree(cond1Buf); cond1Buf = nullptr; }
      if (pairCondBuf) { lfFree(pairCondBuf); pairCondBuf = nullptr; }
      for (float*& p : bucketBufs) {
        if (p) { lfFree(p); p = nullptr; }
      }
      ++MEM_GEN;
    }
    bucketBufs.clear();
    bucketPtrs.clear();
    condFloats = 0;
    pairCondFloats = 0;
    stagingReady = false;
  }

  void reset() {
    destroyAll();
    freeStaging();
    wsReady = false;
    graphRefused = false;
  }

  void refuseGraph() {
    graphRefused = true;
    destroyAll();
    freeStaging();
  }

  ~TrunkGraphCache() { reset(); }

  static bool allocOptionalFloatBuf(float** out, size_t count) {
    *out = nullptr;
    if (count == 0) return true;
    float* p = nullptr;
    if (devMalloc(&p, count * sizeof(float)) != cudaSuccess || !p) {
      cudaGetLastError();
      return false;
    }
    *out = p;
    return true;
  }

  bool init(int n, int condDim, int pairCondF, int recycleCondDim, bool hasPair,
            const std::vector<uint8_t>& hasBucket, bool allowGraph = true) {
    reset();
    if (!allowGraph) return false;
    wsReady = ensureCublasWorkspace();
    if (!wsReady) return false;

    const size_t wantCond = (n > 0 && condDim > 0) ? (size_t)n * (size_t)condDim : 0;
    const size_t wantPairCond = (hasPair && pairCondF > 0) ? (size_t)pairCondF : 0;
    const int nBuckets = std::max(0, recycleCondDim);
    bucketBufs.assign((size_t)nBuckets, nullptr);
    bucketPtrs.assign((size_t)nBuckets, nullptr);

    auto failInit = [&]() -> bool {
      cudaGetLastError();
      freeStaging();
      return false;
    };

    if (wantCond > 0) {
      if (!allocOptionalFloatBuf(&cond0Buf, wantCond)) return failInit();
      if (!allocOptionalFloatBuf(&cond1Buf, wantCond)) return failInit();
    }
    if (wantPairCond > 0) {
      if (!allocOptionalFloatBuf(&pairCondBuf, wantPairCond)) return failInit();
    }
    for (int b = 0; b < nBuckets; ++b) {
      if ((size_t)b < hasBucket.size() && hasBucket[(size_t)b] && wantCond > 0) {
        if (!allocOptionalFloatBuf(&bucketBufs[(size_t)b], wantCond)) return failInit();
        bucketPtrs[(size_t)b] = bucketBufs[(size_t)b];
      }
    }
    condFloats = wantCond;
    pairCondFloats = wantPairCond;
    stagingReady = true;
    return true;
  }

  void stageInputs(const float* cond0Src, const float* cond1Src, const float* pairCondSrc,
                   const std::vector<const float*>* stepBuckets) const {
    if (!stagingReady) return;
    if (condFloats > 0 && cond0Src && cond0Buf) {
      CK(cudaMemcpyAsync(cond0Buf, cond0Src, condFloats * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    }
    if (condFloats > 0 && cond1Src && cond1Buf) {
      CK(cudaMemcpyAsync(cond1Buf, cond1Src, condFloats * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    }
    if (pairCondFloats > 0 && pairCondSrc && pairCondBuf) {
      CK(cudaMemcpyAsync(pairCondBuf, pairCondSrc, pairCondFloats * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    }
    if (stepBuckets && condFloats > 0) {
      const size_t nb = std::min(stepBuckets->size(), bucketBufs.size());
      for (size_t b = 0; b < nb; ++b) {
        if ((*stepBuckets)[b] && bucketBufs[b]) {
          CK(cudaMemcpyAsync(bucketBufs[b], (*stepBuckets)[b], condFloats * sizeof(float),
                             cudaMemcpyDeviceToDevice, STREAM));
        }
      }
    }
  }

  template <class Fn>
  void run(int depth, bool wantInsertion, int remainingUses, bool allowGraph,
           const float* cond0Src, const float* cond1Src, const float* pairCondSrc,
           const std::vector<const float*>* stepBuckets, Fn&& fn) {
    if (capturedMemGen != 0 && MEM_GEN != capturedMemGen) {
      destroyAll();
    }
    if (!allowGraph || !ready()) {
      fn(cond0Src, cond1Src, pairCondSrc, stepBuckets);
      return;
    }
    const Key key{depth, wantInsertion};
    {
      auto it = execs.find(key);
      if (it != execs.end()) {
        stageInputs(cond0Src, cond1Src, pairCondSrc, stepBuckets);
        CK(cudaGraphLaunch(it->second, STREAM));
        return;
      }
    }

    const bool primed = (depth <= primedMaxDepth) && (!wantInsertion || primedInsertion);
    if (!primed || remainingUses < 2) {
      SCRATCH_ASKED.clear();
      fn(cond0Src, cond1Src, pairCondSrc, stepBuckets);
      if (depth > primedMaxDepth) primedMaxDepth = depth;
      if (wantInsertion) primedInsertion = true;
      return;
    }

    // Attempt capture under CAPTURE_MU; any failure releases staging and falls back cleanly to eager.
    std::unique_lock<std::recursive_mutex> lk(CAPTURE_MU);
    if (!sizeScratchForCapture()) {
      refuseGraph();
      lk.unlock();
      fn(cond0Src, cond1Src, pairCondSrc, stepBuckets);
      return;
    }
    if (capturedMemGen != 0 && MEM_GEN != capturedMemGen) {
      destroyExecs();
    }
    stageInputs(cond0Src, cond1Src, pairCondSrc, stepBuckets);
    const auto prevCaptured = SLOT_CAPTURED;
    const uint64_t startMemGen = MEM_GEN;
    const cudaError_t beginErr = cudaStreamBeginCapture(STREAM, cudaStreamCaptureModeThreadLocal);
    if (beginErr != cudaSuccess) {
      cudaGetLastError();
      SLOT_CAPTURED = prevCaptured;
      refuseGraph();
      lk.unlock();
      fn(cond0Src, cond1Src, pairCondSrc, stepBuckets);
      return;
    }
    const float* capPairCond = pairCondSrc ? pairCondBuf : nullptr;
    const std::vector<const float*>* capBuckets = stepBuckets ? &bucketPtrs : nullptr;
    try {
      fn(cond0Buf, cond1Buf, capPairCond, capBuckets);
    } catch (...) {
      cudaGraph_t g = nullptr;
      cudaStreamEndCapture(STREAM, &g);
      if (g) cudaGraphDestroy(g);
      cudaGetLastError();
      SLOT_CAPTURED = prevCaptured;
      refuseGraph();
      throw;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t endErr = cudaStreamEndCapture(STREAM, &graph);
    if (endErr != cudaSuccess || !graph) {
      if (graph) cudaGraphDestroy(graph);
      cudaGetLastError();
      SLOT_CAPTURED = prevCaptured;
      refuseGraph();
      lk.unlock();
      fn(cond0Src, cond1Src, pairCondSrc, stepBuckets);
      return;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t instErr = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (instErr != cudaSuccess || !exec) {
      if (exec) cudaGraphExecDestroy(exec);
      cudaGetLastError();
      SLOT_CAPTURED = prevCaptured;
      refuseGraph();
      lk.unlock();
      fn(cond0Src, cond1Src, pairCondSrc, stepBuckets);
      return;
    }
    if (MEM_GEN != startMemGen) {
      // A scratch allocation/release changed MEM_GEN mid-capture; discard exec rather than
      // clearing SLOT_CAPTURED after exec recorded pointers into those slots.
      cudaGraphExecDestroy(exec);
      SLOT_CAPTURED = prevCaptured;
      refuseGraph();
      lk.unlock();
      fn(cond0Src, cond1Src, pairCondSrc, stepBuckets);
      return;
    }
    capturedMemGen = startMemGen;
    execs[key] = exec;
    CK(cudaGraphLaunch(exec, STREAM));
  }
};

}  // namespace graph80
}  // namespace rfd4p
#endif
