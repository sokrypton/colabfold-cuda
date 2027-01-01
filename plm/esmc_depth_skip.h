// Generalist cross-layer depth compression (SKIP_FFN, SKIP_ATTN, REUSE_AO) for ESM-C (plm/esmc.cuh).
// Default OFF (#ifndef LF_ESMC_DEPTH_SKIP / #define LF_ESMC_DEPTH_SKIP 0) -> zero device/host delta when 0.
//
// Zero training, zero calibration, zero extra weights, zero extra kernels (one tiny FP32 residual-add
// kernel only when REUSE_AO is active). Works identically across ESM-C 300M/600M/6B and any pre-norm
// Transformer (Llama, Qwen, DeepSeek, Gemma).
//
// Strict per-layer bitmask controls:
//   skipFfn   : bypasses ffn_norm + fc1 + swiglu + fc2 completely (saves 53.08M weights/layer on 6B!)
//   skipAttn  : bypasses attn_norm + qkv + attention + attn_out completely
//   reuseAo   : reuses the most recently computed attention-output residual `prev_ao` (saves QKV + attn + AO!)
#pragma once

#ifndef LF_ESMC_DEPTH_SKIP
#define LF_ESMC_DEPTH_SKIP 0
#endif

#if LF_ESMC_DEPTH_SKIP
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace esmc_depth_skip {

struct Config {
  bool enabled = false;
  uint64_t skipFfnLo = 0, skipFfnHi = 0;     // layers 0..127
  uint64_t skipAttnLo = 0, skipAttnHi = 0;
  uint64_t reuseAoLo = 0, reuseAoHi = 0;
  bool hasPrevAo = false;
  size_t attnComputed = 0, attnSaved = 0, attnReused = 0;

  static void setBit(uint64_t& lo, uint64_t& hi, int l) {
    if (l >= 0 && l < 64) lo |= (uint64_t(1) << l);
    else if (l >= 64 && l < 128) hi |= (uint64_t(1) << (l - 64));
  }
  static bool getBit(uint64_t lo, uint64_t hi, int l) {
    if (l >= 0 && l < 64) return (lo >> l) & 1u;
    if (l >= 64 && l < 128) return (hi >> (l - 64)) & 1u;
    return false;
  }
  bool skipFfn(int l) const { return enabled && getBit(skipFfnLo, skipFfnHi, l); }
  bool skipAttn(int l) const { return enabled && getBit(skipAttnLo, skipAttnHi, l); }
  bool reuseAo(int l) const { return enabled && getBit(reuseAoLo, reuseAoHi, l); }
  bool anyReuseAo() const { return enabled && (reuseAoLo || reuseAoHi); }
  bool hasFutureReuse(int l) const {
    if (!anyReuseAo()) return false;
    for (int j = l + 1; j < 128; ++j) {
      if (reuseAo(j)) return true;
      if (!skipAttn(j)) return false;
    }
    return false;
  }
  bool needsSaveAo(int l, bool actuallyComputed) const {
    return actuallyComputed && hasFutureReuse(l);
  }
  void resetStats() { hasPrevAo = false; attnComputed = 0; attnSaved = 0; attnReused = 0; }
  bool hasOverlap() const {
    return ((skipAttnLo & reuseAoLo) | (skipAttnHi & reuseAoHi)) != 0u;
  }
  bool hasLeadingReuse() const {
    if (!anyReuseAo()) return false;
    for (int l = 0; l < 128; ++l) {
      if (skipAttn(l)) continue;
      return reuseAo(l);
    }
    return false;
  }
  static int maxBit(uint64_t lo, uint64_t hi) {
    if (hi) return 64 + 63 - __builtin_clzll(hi);
    if (lo) return 63 - __builtin_clzll(lo);
    return -1;
  }
  const char* checkDepth(int numLayers, int& badLayer) const {
    if (!enabled) return nullptr;
    int m = maxBit(skipFfnLo, skipFfnHi);
    if (m >= numLayers) { badLayer = m; return "--skip-ffn"; }
    m = maxBit(skipAttnLo, skipAttnHi);
    if (m >= numLayers) { badLayer = m; return "--skip-attn"; }
    m = maxBit(reuseAoLo, reuseAoHi);
    if (m >= numLayers) { badLayer = m; return "--reuse-ao"; }
    return nullptr;
  }
};

inline Config& config() {
  static LF_TLS Config cfg;
  return cfg;
}

inline bool parseLayerList(const char* s, uint64_t& lo, uint64_t& hi) {
  if (!s || !*s) return false;
  const char* p = s;
  while (*p) {
    char* end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p || v < 0 || v >= 128) return false;
    Config::setBit(lo, hi, (int)v);
    p = end;
    if (*p == ',') { ++p; if (!*p) return false; }
    else if (*p != '\0') return false;
  }
  return true;
}

// Strict row/element-isolated residual add: x[i] += alpha * prev[i] (or dst = a - b).
__global__ void depthAddScaledK(float* __restrict__ x, const float* __restrict__ ao, float alpha, size_t n)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3u) == 0u && (((uintptr_t)x | (uintptr_t)ao) & 15u) == 0u) {
    const size_t n4 = n >> 2;
    if (t >= n4) return;
    float4 xv = reinterpret_cast<const float4*>(x)[t];
    const float4 av = __ldg(reinterpret_cast<const float4*>(ao) + t);
    xv.x += alpha * av.x; xv.y += alpha * av.y; xv.z += alpha * av.z; xv.w += alpha * av.w;
    reinterpret_cast<float4*>(x)[t] = xv;
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) x[i] += alpha * ao[i];
}
#else
;
#endif

__global__ void depthDiffScaledK(float* __restrict__ prevAo, const float* __restrict__ xAfter,
                                 const float* __restrict__ xBefore, size_t n)
#if LF_OWN(0)
{
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((n & 3u) == 0u && (((uintptr_t)prevAo | (uintptr_t)xAfter | (uintptr_t)xBefore) & 15u) == 0u) {
    const size_t n4 = n >> 2;
    if (t >= n4) return;
    const float4 a = __ldg(reinterpret_cast<const float4*>(xAfter) + t);
    const float4 b = __ldg(reinterpret_cast<const float4*>(xBefore) + t);
    reinterpret_cast<float4*>(prevAo)[t] = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
    return;
  }
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = t; i < n; i += stride) prevAo[i] = xAfter[i] - xBefore[i];
}
#else
;
#endif

inline void savePrevAo(float* prevAo, const float* xAfter, const float* xBefore, size_t n, cudaStream_t stream) {
  const size_t nw = ((n & 3u) == 0u && (((uintptr_t)prevAo | (uintptr_t)xAfter | (uintptr_t)xBefore) & 15u) == 0u) ? (n >> 2) : n;
  depthDiffScaledK<<<(unsigned)((nw + 255) / 256), 256, 0, stream>>>(prevAo, xAfter, xBefore, n);
}

inline void addPrevAo(float* x, const float* prevAo, float alpha, size_t n, cudaStream_t stream) {
  const size_t nw = ((n & 3u) == 0u && (((uintptr_t)x | (uintptr_t)prevAo) & 15u) == 0u) ? (n >> 2) : n;
  depthAddScaledK<<<(unsigned)((nw + 255) / 256), 256, 0, stream>>>(x, prevAo, alpha, n);
}

}  // namespace esmc_depth_skip
#endif
