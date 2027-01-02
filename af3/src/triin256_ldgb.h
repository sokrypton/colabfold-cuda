// Standalone sm_80+ zero-barrier L2-hot triIn256K (C=256) kernel.
// Self-contained header: safe to include from omitted architectures (sm_75, sm_90a, sm_100a).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#ifndef LF_TRIIN256_LDGB
#define LF_TRIIN256_LDGB 0
#endif
#if LF_TRIIN256_LDGB != 0 && LF_TRIIN256_LDGB != 1
#error "LF_TRIIN256_LDGB must be 0 or 1"
#endif

namespace triin256_ldgb {

struct Rect256 {
  int i0 = 0;
  int J = 0;
  int j0 = 0;
  size_t size = 0;
  bool T = false;
  int ab0 = 0;
  int ab1 = -1;
};

constexpr int C = 256;
constexpr int NC = 16;
constexpr int CH = 8;
constexpr int KS = 16;
constexpr size_t WFRAG_UINT4 = (size_t)40 * 2 * KS * 32;  // 40,960 uint4 = 655,360 B
constexpr size_t SMEM_BYTES = (size_t)64 * 264 * sizeof(half);  // 33,792 B

#if LF_TRIIN256_LDGB && !defined(LF_BUILD_NO_SM8X_120)
void launchPackTriIn256LdgB(const half* wt, uint4* out, cudaStream_t stream);
bool probeReady(bool taE4m3, bool pairBf16, bool allowVec);
cudaError_t launchTriIn256LdgB(bool taE4m3, bool pairBf16, bool allowVec,
                                const float* pair, const float* mask,
                                const float* lnScale, const float* lnOffset,
                                const uint4* wf, void* a, void* b, half* t2,
                                int n, int np, size_t cs, Rect256 rm,
                                cudaStream_t stream);
#else
inline void launchPackTriIn256LdgB(const half*, uint4*, cudaStream_t) {}
inline bool probeReady(bool, bool, bool) { return false; }
inline cudaError_t launchTriIn256LdgB(bool, bool, bool, const float*, const float*,
                                       const float*, const float*, const uint4*,
                                       void*, void*, half*, int, int, size_t,
                                       Rect256, cudaStream_t) {
  return cudaErrorNotSupported;
}
#endif

}  // namespace triin256_ldgb
