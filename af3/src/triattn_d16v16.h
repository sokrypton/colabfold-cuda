// Weight-absorbed D_qk=16, D_v=16 Triangle Attention (TriAttn-D16V16, CuBeans2).
// Pure 16-bit dense: all N keys participate, zero runtime basis, zero external data,
// S=1 == S=5 bit-exact, 0-byte repeat deterministic, default OFF.
// See af3/src/bean/triattn_wqkv.bean for the formal OnlineSoftmax-Monoid spec.
#pragma once

#ifndef LF_TRIATTN_D16V16
#define LF_TRIATTN_D16V16 0
#endif

#if LF_TRIATTN_D16V16

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace triattn_d16v16 {

static constexpr int D_FULL = 32;
static constexpr int D_QK   = 16;
static constexpr int D_V    = 16;
static constexpr int QB     = 64;
static constexpr int QW     = 32;
static constexpr int BK     = 16;
static constexpr int RR     = 2;

#if defined(LF_BUILD_NO_SM70) && LF_BUILD_NO_SM70
inline bool ready() { return false; }
inline bool launch(const half*, const half*, int, const half*, half*,
                   int, int, size_t, float, const float*, cudaStream_t) { return false; }
#else
// Per-device TLS check: confirms cc == 70, native sm_70 cubin (rejecting lower-PTX stubs),
// and static SMEM allocated. Capture-safe (read-only queries).
bool ready();

// Launch D_qk=16, D_v=16 gated attention on contiguous [rows, n, 4*heads*32] qkvg
// (only lanes 0..15 of Q, K, V are read; G is full 0..31), [heads, n, stride] log2-scaled bias,
// and [heads, 16, 32] FP16 basis Uv -> [rows, n, heads*32] out.
// Returns false without launching on unsupported arch/alignment/args (caller falls back to stock).
bool launch(const half* qkvg, const half* bias, int stride, const half* uv,
            half* out, int n, int heads, size_t rows, float scale,
            const float* qBias, cudaStream_t stream);
#endif

}  // namespace triattn_d16v16

#endif  // LF_TRIATTN_D16V16
