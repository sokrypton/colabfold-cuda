// ESM-C's tower (cpu/esmc/tower.js is the reading) - the protein language model ESMFold2 reads, here so that any
// model can (plm: the language models, apart from the folding networks that read them):
//
//   h    = LN(x; attn_norm) @ qkv -> [q | k | v]
//   q, k = LN(q; q_norm), LN(k; k_norm)      over the FULL width, no offset, before the heads exist
//   q, k = RoPE(q, k)                         head 64, base 10000, split halves, position = row
//   x    = x + attn(q, k, v) @ attn_out       (attention within one chain: sequence ids)
//   x    = x + swiglu(LN(x; ffn_norm) @ fc1) @ fc2
//
// esmcTower hands every hidden state to its caller - the embedding, each block's, and the last one after the final
// LayerNorm - which is what ESMFold2's shim mixes (ef2/src/shim.cuh). Weights under "c/" (the ESM-C
// bundle, or ESM-C 6B's resident int8 codes: an export's, or af3-any-model's lm/esmc.bin.zst under its own names,
// towerKey); its float32 building blocks are ef2's ops.cuh.
#pragma once
#include "../ef2/src/ops.cuh"
#include "../af3/src/flash.cuh"   // (the attention on --fast, one chain)

__global__ void embedK(const int* __restrict__ ids, const float* __restrict__ table, float* __restrict__ x, int rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0 && (((uintptr_t)table | (uintptr_t)x) & 15) == 0) {
    int c4 = C >> 2;
    size_t n4 = (size_t)rows * c4;
    if (t < n4) {
      int r = (int)(t / (size_t)c4), c = (int)(t % (size_t)c4);
      reinterpret_cast<float4*>(x)[t] = __ldg(reinterpret_cast<const float4*>(table + (size_t)ids[r] * C) + c);
    }
    return;
  }
  if (t < (size_t)rows * C) x[t] = table[(size_t)ids[t / C] * C + t % C];
}
// Precomputed exact pow(10000.0, -(2*d)/64.0) for d = 0..31 (avoids libdevice pow(double, double) in ropeK).
__device__ __constant__ double ESMC_INV_FREQ[32] = {
  0x1.0000000000000p+0,  0x1.7ff2224115d9ap-1,  0x1.1feb33c1c381ep-1,  0x1.afd1354c40d50p-2,
  0x1.43d136248490fp-2,  0x1.e5a84719edcd2p-3,  0x1.6c310e3769f3fp-3,  0x1.111aedafb9a9dp-3,
  0x1.999999999999ap-4,  0x1.33281b6744ae1p-4,  0x1.ccab8602d2697p-5,  0x1.59742aa36710dp-5,
  0x1.030dc4ea03a72p-5,  0x1.84869f47f170fp-6,  0x1.235a71c5ee5ccp-6,  0x1.b4f7e2b2c2a95p-7,
  0x1.47ae147ae147bp-7,  0x1.eb735f0ba1168p-8,  0x1.7089380241edfp-8,  0x1.145ceee91f40bp-8,
  0x1.9e7c6e43390b7p-9,  0x1.36d219065ac0cp-9,  0x1.d22a4fa316facp-10, 0x1.5d931bc235544p-10,
  0x1.0624dd2f1a9fcp-10, 0x1.892918d61a787p-11, 0x1.26d42cce9b24cp-11, 0x1.ba2e4b0e98677p-12,
  0x1.4b96be9c2da2cp-12, 0x1.f150280a2ace0p-13, 0x1.74eea61c12623p-13, 0x1.17a8e301c4436p-13
};
// rotary, split halves: channel d with d + 32 of each 64-wide head, position = row
__global__ void ropeK(float* x, int rows, int heads, int ld) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * heads * 32) return;
  int d = t & 31, h = (t >> 5) % heads, row = t / (32 * heads);
  float s, c;
  fastSincosD((double)row * ESMC_INV_FREQ[d], &s, &c);
  float* p = x + (size_t)row * ld + h * 64 + d;
  float a = p[0], b = p[32];
  p[0] = a * c - b * s;
  p[32] = a * s + b * c;
}
__global__ void esmcRopeTableK(float2* __restrict__ cosSin, int rows) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 32) return;
  int d = t & 31, row = t >> 5;
  float s, c;
  fastSincosD((double)row * ESMC_INV_FREQ[d], &s, &c);
  cosSin[t] = make_float2(c, s);
}
// Fused LayerNorm(q; q_norm) + LayerNorm(k; k_norm) + RoPE(q, k) over C = heads * 64 (MAX_K = 2 * heads).
// Lane d = 0..31 owns both h * 64 + d (step 2*h) and h * 64 + 32 + d (step 2*h + 1), so RoPE pairs stay in-lane.
// PACK: flash's f16 row [q | k | v | gate] of 4C a position instead (packed, as esmcPackQkvgK would make it): a third
// slice of the grid (blockIdx.y 2) copies v beside q and k and sets the gate
template <int MAX_K, bool PACK = false>
__global__ void __launch_bounds__(256, 2)
qkNormRopeK(const float* __restrict__ qkv, float* __restrict__ qOut, float* __restrict__ kOut,
            size_t rows, const float* __restrict__ qScale, const float* __restrict__ kScale,
            const float2* __restrict__ cosSin, float eps, half* __restrict__ packed = nullptr) {
  constexpr int C = MAX_K * 32, HEADS = MAX_K / 2;
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  int isK = blockIdx.y;
  if constexpr (PACK) {
    if (isK == 2) {
      const float* vr = qkv + row * (3 * C) + 2 * C;
      half* pr = packed + row * (4 * (size_t)C);
      #pragma unroll 4
      for (int c = lane; c < C; c += 32) { pr[2 * C + c] = __float2half(__ldg(vr + c)); pr[3 * C + c] = __float2half(65504.f); }
      return;
    }
  }
  const float* xr = qkv + row * (3 * C) + isK * C;
  float* yr = PACK ? nullptr : (isK ? kOut : qOut) + row * C;
  const float* scale = isK ? kScale : qScale;
  float xv[MAX_K];
  float s = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    float val = __ldg(xr + k * 32 + lane);
    xv[k] = val;
    s += val;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s * (1.f / (float)C), v = 0;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    float d = xv[k] - mean;
    v += d * d;
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  float inv = rsqrtf(v * (1.f / (float)C) + eps);
  float2 cs = __ldg(cosSin + row * 32 + lane);
  #pragma unroll
  for (int h = 0; h < HEADS; ++h) {
    int c0 = h * 64 + lane, c1 = c0 + 32;
    float a = (xv[2 * h] - mean) * inv * __ldg(scale + c0);
    float b = (xv[2 * h + 1] - mean) * inv * __ldg(scale + c1);
    if constexpr (PACK) {
      half* pr = packed + row * (4 * (size_t)C) + isK * C;
      pr[c0] = __float2half(a * cs.x - b * cs.y);
      pr[c1] = __float2half(a * cs.y + b * cs.x);
    } else {
      yr[c0] = a * cs.x - b * cs.y;
      yr[c1] = a * cs.y + b * cs.x;
    }
  }
}
// softmax over a score row, keys of another chain (sequence id) excluded; one warp (32 lanes) per (head, query) row
template <int MAX_K>
__global__ void __launch_bounds__(128, 4)
softmaxSeqRegK(float* __restrict__ S, const int* __restrict__ seq, int rows, int totalRows, float scale) {
  size_t row = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= (size_t)totalRows) return;
  int lane = threadIdx.x & 31;
  int q = (int)(row % (size_t)rows);
  int sq = __ldg(seq + q);
  float* s = S + row * rows;
  float sv[MAX_K];
  float m = -INFINITY;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    if (j < rows) {
      float v = __ldg(seq + j) == sq ? s[j] * scale : -INFINITY;
      sv[k] = v;
      m = fmaxf(m, v);
    }
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    if (j < rows) {
      float e = expf(sv[k] - m);
      sv[k] = e;
      sum += e;
    }
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float inv = 1.f / sum;
  #pragma unroll
  for (int k = 0; k < MAX_K; ++k) {
    int j = lane + k * 32;
    if (j < rows) s[j] = sv[k] * inv;
  }
}
__global__ void softmaxSeqK(float* __restrict__ S, const int* __restrict__ seq, int rows, int totalRows, float scale) {
  size_t row = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= (size_t)totalRows) return;
  int lane = threadIdx.x & 31;
  int q = (int)(row % (size_t)rows);
  int sq = __ldg(seq + q);
  float* s = S + row * rows;
  float m = -INFINITY;
  for (int j = lane; j < rows; j += 32) {
    float v = __ldg(seq + j) == sq ? s[j] * scale : -INFINITY;
    s[j] = v; m = fmaxf(m, v);
  }
  #pragma unroll
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  float sum = 0.f;
  for (int j = lane; j < rows; j += 32) { float e = expf(s[j] - m); s[j] = e; sum += e; }
  #pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  float inv = 1.f / sum;
  for (int j = lane; j < rows; j += 32) s[j] *= inv;
}
inline void softmaxSeq(float* S, const int* seq, int rows, int totalRows, float scale) {
  unsigned g4 = (unsigned)((totalRows + 3) / 4);
  if (rows <= 128) softmaxSeqRegK<4><<<g4, 128, 0, STREAM>>>(S, seq, rows, totalRows, scale);
  else if (rows <= 256) softmaxSeqRegK<8><<<g4, 128, 0, STREAM>>>(S, seq, rows, totalRows, scale);
  else if (rows <= 512) softmaxSeqRegK<16><<<g4, 128, 0, STREAM>>>(S, seq, rows, totalRows, scale);
  else softmaxSeqK<<<(unsigned)((totalRows + 7) / 8), 256, 0, STREAM>>>(S, seq, rows, totalRows, scale);
}

struct Esmc { int rows, model, heads, ffn, layers, pair; float residualScale = 1.f; };

// --fast: the tower's four matrices a block run on their f16 mirror, and their f32 copy is dropped from
// the device (compactTowerWeights): 2.2 GB of the 2.9 GB of weights, never read again in f32
inline bool towerHalf(const std::string& name) {
  if (name.rfind("c/blocks/", 0)) return false;
  for (const char* m : {"/qkv/weights", "/attn_out/weights", "/fc1/weights", "/fc2/weights"})
    if (name.size() > strlen(m) && !name.compare(name.size() - strlen(m), strlen(m), m)) return true;
  return false;
}
// a RESIDENT int8 matrix (ESM-C 6B, tools/export_esmc6b.py): [out, in] codes with a float16 scale a row, expanded
// to float16 in scratch for one GEMM - the tower is 6.4 GB as codes and 12.7 GB as float16, which no T4 holds
__global__ void expandRowsInt8K(const signed char* __restrict__ q, const __half* __restrict__ scale,
                                __half* __restrict__ w, int block) {
  int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (col < block) {
    size_t idx = (size_t)row * block + col;
    w[idx] = __float2half(__half2float(__ldg(scale + row)) * (float)__ldg(q + idx));
  }
}
// ...and af3-any-model's (its lm/esmc.bin.zst as published): [in, out] codes with a float32 scale a column of `out`
// (and a block of rows), expanded the same way into [in, out]
__global__ void expandColumnsInt8K(const signed char* __restrict__ q, const float* __restrict__ scale, __half* __restrict__ w,
                                   int out, int g) {
  int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (col < out) {
    size_t idx = (size_t)row * out + col;
    w[idx] = __float2half(__ldg(scale + (size_t)(row / g) * out + col) * (float)__ldg(q + idx));
  }
}
// ...sixteen columns a thread (out a multiple of 16, the codes and w 16-byte aligned): a 16-byte read of codes, the
// scales as four float4, two 16-byte stores - the same numbers as expandColumnsInt8K, at the card's memory speed
__global__ void expandColumnsInt8V16K(const signed char* __restrict__ q, const float* __restrict__ scale, __half* __restrict__ w,
                                      int out, int g, size_t groups) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= groups) return;
  const int o16 = out >> 4;
  const size_t row = t / o16; const int col = (int)(t - row * o16) << 4;
  const size_t idx = row * out + col;
  const uint4 c = __ldg(reinterpret_cast<const uint4*>(q + idx));
  const float4* sc = reinterpret_cast<const float4*>(scale + (row / g) * out + col);
  const unsigned cw[4] = { c.x, c.y, c.z, c.w };
  __half2 h[8];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 s4 = __ldg(sc + i);
    const unsigned u = cw[i];
    h[2 * i] = __floats2half2_rn(s4.x * (float)(signed char)(u & 255), s4.y * (float)(signed char)((u >> 8) & 255));
    h[2 * i + 1] = __floats2half2_rn(s4.z * (float)(signed char)((u >> 16) & 255), s4.w * (float)(signed char)(u >> 24));
  }
  uint4* dst = reinterpret_cast<uint4*>(w + idx);
  dst[0] = *reinterpret_cast<const uint4*>(&h[0]);
  dst[1] = *reinterpret_cast<const uint4*>(&h[4]);
}
// (the launch: the sixteen-column form where the shapes and addresses allow it)
inline void expandColumnsInt8(const signed char* q, const float* scale, __half* w, int in, int out, int g) {
  if ((out & 15) == 0 && (((uintptr_t)q | (uintptr_t)scale | (uintptr_t)w) & 15) == 0) {
    const size_t groups = (size_t)in * (out >> 4);
    expandColumnsInt8V16K<<<blocks(groups), 256, 0, STREAM>>>(q, scale, w, out, g, groups);
    return;
  }
  expandColumnsInt8K<<<dim3((unsigned)((out + 255) / 256), (unsigned)in), 256, 0, STREAM>>>(q, scale, w, out, g);
}
// a block matrix the device holds as int8 codes, an export's ([out, in], "<name>T") or the blob's ([in, out])
inline bool towerResident(const std::string& w) { return M.isResident("c/" + w + "T") || M.isResident(towerKey(w)); }
// --fast on a card with FP8 tensor instructions (Ada, Hopper, Blackwell: cuBLASLt's e4m3 GEMMs, wgmma on Hopper): the
// tower's four GEMMs a block in e4m3, f32 accumulation, as biohub's esm runs ESM-C (esmfold2/fp8.py): each weight held
// e4m3 [out][in] (the TN layout an FP8 GEMM takes) with a scale an OUTPUT row (max|W| over the row / 448), made once on
// the device from what the tower already holds; each GEMM's f16 input quantised a ROW at a time the same way (ESM-C 6B's
// states carry a few large channels, so one scale a tensor leaves an ordinary row a handful of levels). cuBLASLt before
// 12.9 has no row-wise scales, so the GEMM runs unscaled into f32 and towerFp8EpilogueK applies both scales on the way
// into the output (and the residual add). An approximation, measured against the f16 tower in docs.
// The copy is 1 byte a weight beside the tower's own (6.4 GB for ESM-C 6B), so it is made only where the card has room
// for all of it, decided once a model for the whole tower (towerFp8Decide) - a fold never mixes the two forms.
inline bool towerFp8Possible() {
  return FAST && !proc().noFp8 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204 && ccOf() >= 89;
}
inline int TOWER_FP8 = -1;                      // -1 undecided, 0 the f16 tower, 1 the e4m3 copy
// sw[o] = max_i |w(o, i)| / 448, w f16 [in][out] (a column a thread: coalesced across the warp)
__global__ void towerColAmaxK(const half* __restrict__ w, float* __restrict__ sw, int in, int out) {
  int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= out) return;
  float m = 0.f;
  for (int i = 0; i < in; ++i) m = fmaxf(m, fabsf(__half2float(w[(size_t)i * out + o])));
  sw[o] = m > 0.f ? m / 448.f : 1.f;
}
// w8[o][i] = e4m3(w[i][o] / sw[o]), a 32 x 32 tile transposed through shared memory
__global__ void towerQuantTK(const half* __restrict__ w, const float* __restrict__ sw, __nv_fp8_e4m3* __restrict__ w8,
                             int in, int out) {
  __shared__ float tile[32][33];
  int o0 = blockIdx.x * 32, i0 = blockIdx.y * 32;
  for (int y = threadIdx.y; y < 32; y += 8) {
    int i = i0 + y, o = o0 + threadIdx.x;
    tile[y][threadIdx.x] = i < in && o < out ? __half2float(w[(size_t)i * out + o]) : 0.f;
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += 8) {
    int o = o0 + y, i = i0 + threadIdx.x;
    if (o < out && i < in) w8[(size_t)o * in + i] = __nv_fp8_e4m3(tile[threadIdx.x][y] / sw[o]);
  }
}
// ...and from [out][in] (an export's resident "<name>T", expanded): a row a warp
__global__ void towerRowAmaxK(const half* __restrict__ w, float* __restrict__ sw, int in, int out) {
  int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (o >= out) return;
  float m = 0.f;
  for (int i = lane; i < in; i += 32) m = fmaxf(m, fabsf(__half2float(w[(size_t)o * in + i])));
  for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
  if (!lane) sw[o] = m > 0.f ? m / 448.f : 1.f;
}
__global__ void towerQuantRowsK(const half* __restrict__ w, const float* __restrict__ sw, __nv_fp8_e4m3* __restrict__ w8,
                                int in, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) w8[t] = __nv_fp8_e4m3(__half2float(w[t]) / sw[t / in]);
}
// x8[r][:] = e4m3(x[r][:] / sx[r]), sx[r] = max|x[r][:]| / 448: a block a row
__global__ void __launch_bounds__(256) towerQuantXK(const half* __restrict__ x, __nv_fp8_e4m3* __restrict__ x8,
                                                    float* __restrict__ sx, int in) {
  __shared__ float red[8];
  const half* xr = x + (size_t)blockIdx.x * in;
  float m = 0.f;
  for (int i = threadIdx.x; i < in; i += 256) m = fmaxf(m, fabsf(__half2float(xr[i])));
  for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = red[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) m = fmaxf(m, red[k]);
  const float s = m > 0.f ? m / 448.f : 1.f, inv = 1.f / s;
  if (threadIdx.x == 0) sx[blockIdx.x] = s;
  __nv_fp8_e4m3* yr = x8 + (size_t)blockIdx.x * in;
  for (int i = threadIdx.x; i < in; i += 256) yr[i] = __nv_fp8_e4m3(__half2float(xr[i]) * inv);
}
// Y[r][o] = beta Y[r][o] + alpha sx[r] sw[o] D[r][o]
__global__ void towerFp8EpilogueK(const float* __restrict__ D, float* __restrict__ Y, const float* __restrict__ sx,
                                  const float* __restrict__ sw, size_t rows, int out, float alpha, float beta) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((out & 3) == 0) {
    const int o4 = out >> 2;
    if (t >= rows * o4) return;
    const size_t r = t / o4; const int o = (int)(t - r * o4) * 4;
    const float4 d = reinterpret_cast<const float4*>(D)[t];
    const float4 w = *reinterpret_cast<const float4*>(sw + o);
    const float a = alpha * sx[r];
    float4 y = make_float4(a * w.x * d.x, a * w.y * d.y, a * w.z * d.z, a * w.w * d.w);
    if (beta != 0.f) { const float4 p = reinterpret_cast<const float4*>(Y)[t];
      y.x += beta * p.x; y.y += beta * p.y; y.z += beta * p.z; y.w += beta * p.w; }
    reinterpret_cast<float4*>(Y)[t] = y;
    return;
  }
  if (t >= rows * (size_t)out) return;
  const size_t r = t / out; const int o = (int)(t - r * out);
  const float y = alpha * sx[r] * sw[o] * D[t];
  Y[t] = beta != 0.f ? beta * Y[t] + y : y;
}
struct TowerW8 { const __nv_fp8_e4m3* w; const float* sw; };
inline std::vector<void*> TOWER_W8_MEM;           // (the copies' own allocations, freed when the model is forgotten)
inline std::map<std::string, TowerW8>& towerW8Cache() {
  static std::map<std::string, TowerW8> cache;
  static const bool hook = (FORGET_HOOKS.push_back([] {
    for (void* p : TOWER_W8_MEM) CK(cudaFree(p));
    TOWER_W8_MEM.clear(); cache.clear(); TOWER_FP8 = -1;
  }), true);
  (void)hook;
  return cache;
}
// one matrix's e4m3 copy, from the form the tower holds it in (kept until the model is forgotten)
inline TowerW8 towerW8(const std::string& w, int in, int out) {
  auto& cache = towerW8Cache();
  auto it = cache.find(w);
  if (it != cache.end()) return it->second;
  __nv_fp8_e4m3* w8; float* sw;
  CK(devMalloc(&w8, (size_t)in * out)); TOWER_W8_MEM.push_back(w8);
  CK(devMalloc(&sw, (size_t)out * sizeof(float))); TOWER_W8_MEM.push_back(sw);
  if (M.isResident("c/" + w + "T")) {                  // [out, in] codes, a scale a row
    ResidentInt8 r = M.residentInt8("c/" + w + "T");
    if (r.scales32 || r.elements != (size_t)in * out || r.block != in) { fprintf(stderr, "c/%sT is not [%d, %d] a row a scale\n", w.c_str(), out, in); lfExit(1); }
    __half* w16 = scratch<__half>("tower.w16", r.elements);
    expandRowsInt8K<<<dim3((unsigned)((in + 255) / 256), (unsigned)out), 256, 0, STREAM>>>(r.codes, r.scales, w16, in);
    towerRowAmaxK<<<(unsigned)((out + 7) / 8), 256, 0, STREAM>>>(w16, sw, in, out);
    towerQuantRowsK<<<blocks((size_t)in * out), 256, 0, STREAM>>>(w16, sw, w8, in, (size_t)in * out);
  } else {
    const half* w16;
    if (const std::string k = towerKey(w); M.isResident(k)) {   // [in, out] codes, a float32 scale a column
      ResidentInt8 r = M.residentInt8(k);
      if (!r.scales32 || r.rows != (size_t)in || r.block != out || r.elements != (size_t)in * out) {
        fprintf(stderr, "%s is not a [%d, %d] int8 matrix with a float32 scale a column\n", k.c_str(), in, out); lfExit(1);
      }
      __half* e = scratch<__half>("tower.w16", r.elements);
      const int g = (int)((r.rows + r.rowBlocks - 1) / r.rowBlocks);
      expandColumnsInt8(r.codes, r.scales32, e, in, out, g);
      w16 = e;
    } else w16 = Wh(towerKey(w));                        // the f16 mirror, [in, out]
    towerColAmaxK<<<(unsigned)((out + 255) / 256), 256, 0, STREAM>>>(w16, sw, in, out);
    towerQuantTK<<<dim3((out + 31) / 32, (in + 31) / 32), dim3(32, 8), 0, STREAM>>>(w16, sw, w8, in, out);
  }
  return cache[w] = TowerW8{w8, sw};
}
// whether this model's tower runs in e4m3: once a model, for every layer - where the card has room for every copy
inline bool towerFp8Decide(int layers, int C, int ffn) {
  towerW8Cache();
  if (TOWER_FP8 < 0) {
    const size_t bytes = (size_t)layers * ((size_t)C * (4 * (size_t)C + 3 * (size_t)ffn) + 4 * (6 * (size_t)C + 2 * (size_t)ffn));
    // an int8-resident tower (ESM-C 6B's blob, an export's codes): e4m3 on every FP8 card, in place of expanding each
    // matrix to f16 before every GEMM (22 ms of a 750-residue fold on a GH200) - one 8-bit form for another, crystal RMSDs
    // unchanged. An f16 mirror (600M, 300M): where the port's FP8 forms run (fp8Tensor) - on a GH200 e4m3 moved 600M's
    // pLDDT 1.5-1.9 on two gate cases for no time, its GEMMs being a sliver of the fold
    const bool int8 = towerResident("blocks/0/qkv/weights");
    TOWER_FP8 = towerFp8Possible() && (int8 || fp8Tensor()) && (C & 15) == 0 && (ffn & 15) == 0 && roomFor(bytes) ? 1 : 0;
  }
  return TOWER_FP8 == 1;
}
// Y [rows][out] (f32) = alpha * X [rows][in] W [in][out] + beta * Y, through e4m3
inline void towerGemmFp8(const half* xh, const std::string& w, float* Y, size_t rows, int in, int out, float beta, float alpha) {
  TowerW8 W8 = towerW8(w, in, out);
  __nv_fp8_e4m3* x8 = scratch<__nv_fp8_e4m3>("esmc.x8", rows * in);
  float* sx = scratch<float>("esmc.x8scale", rows);
  float* D = scratch<float>("esmc.fp8out", rows * out);
  towerQuantXK<<<(unsigned)rows, 256, 0, STREAM>>>(xh, x8, sx, in);
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; size_t ws; };
  static cublasLtHandle_t lt = nullptr;
  if (!lt) CB(cublasLtCreate(&lt));
  static std::map<std::tuple<size_t, int, int>, Plan> plans;
  auto key = std::make_tuple(rows, in, out);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    CB(cublasLtMatrixLayoutCreate(&pl.a, CUDA_R_8F_E4M3, in, out, in));
    CB(cublasLtMatrixLayoutCreate(&pl.b, CUDA_R_8F_E4M3, in, (uint64_t)rows, in));
    CB(cublasLtMatrixLayoutCreate(&pl.c, CUDA_R_32F, out, (uint64_t)rows, out));
    cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res; int got = 0;
    for (size_t wsb : {(size_t)0, (size_t)32 << 20}) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof wsb));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.a, pl.b, pl.c, pl.c, pref, 1, &res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        pl.algo = res.algo; pl.ws = res.workspaceSize; break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { fprintf(stderr, "no cuBLASLt FP8 algorithm for the tower's %zu x %d x %d\n", rows, in, out); lfExit(1); }
    it = plans.emplace(key, pl).first;
  }
  Plan& pl = it->second;
  const float one = 1.f, zero = 0.f;
  void* ws = pl.ws ? scratch<unsigned char>("esmc.fp8ws", pl.ws) : nullptr;
  CB(cublasLtMatmul(lt, pl.op, &one, W8.w, pl.a, x8, pl.b, &zero, D, pl.c, D, pl.c, &pl.algo, ws, pl.ws, STREAM));
  towerFp8EpilogueK<<<blocks((out & 3) == 0 ? rows * (size_t)(out >> 2) : rows * out), 256, 0, STREAM>>>(D, Y, sx, W8.sw, rows, out, alpha, beta);
}
inline void towerGemmPre(const half* xh, const std::string& w, float* Y, size_t rows, int in, int out, float beta = 0.f,
                         float alpha = 1.f) {
  if (TOWER_FP8 == 1) { towerGemmFp8(xh, w, Y, rows, in, out, beta, alpha); return; }
  if (M.isResident("c/" + w + "T")) {
    ResidentInt8 r = M.residentInt8("c/" + w + "T");
    if (r.scales32) { fprintf(stderr, "c/%sT: the resident ESM-C tower reads int8 codes, a scale a row\n", w.c_str()); exit(1); }
    if (r.elements != (size_t)in * out || r.block != in) { fprintf(stderr, "c/%sT is not [%d, %d] a row a scale\n", w.c_str(), out, in); exit(1); }
    __half* w16 = scratch<__half>("tower.w16", r.elements);
    expandRowsInt8K<<<dim3((unsigned)((in + 255) / 256), (unsigned)out), 256, 0, STREAM>>>(r.codes, r.scales, w16, in);
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)rows, in, &alpha, w16, CUDA_R_16F, in, xh, CUDA_R_16F, in, &beta,
                    Y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return;
  }
  if (const std::string k = towerKey(w); M.isResident(k)) {
    ResidentInt8 r = M.residentInt8(k);
    if (!r.scales32 || r.rows != (size_t)in || r.block != out || r.elements != (size_t)in * out) {
      fprintf(stderr, "%s is not a [%d, %d] int8 matrix with a float32 scale a column\n", k.c_str(), in, out); exit(1);
    }
    __half* w16 = scratch<__half>("tower.w16", r.elements);
    const int g = (int)((r.rows + r.rowBlocks - 1) / r.rowBlocks);
    expandColumnsInt8(r.codes, r.scales32, w16, in, out, g);
    CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, out, (int)rows, in, &alpha, w16, CUDA_R_16F, out, xh, CUDA_R_16F, in, &beta,
                    Y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return;
  }
  gemmHPre(xh, Wh(towerKey(w)), Y, rows, in, out, beta, alpha);
}
inline void towerGemm(const float* X, const std::string& w, float* Y, size_t rows, int in, int out, float beta = 0.f,
                      float alpha = 1.f) {
  if (towerResident(w)) {
    __half* xh = scratch<__half>("gemmh.x", rows * in);
    toHalfK<<<blocks(rows * in), 256, 0, STREAM>>>(X, xh, rows * in);
    towerGemmPre(xh, w, Y, rows, in, out, beta, alpha);
    return;
  }
  // (alpha: the residual scale, on every path - it was the resident one's alone, and 300M's 0.9129 then exited here)
  if (FAST) gemmH(X, Wh(towerKey(w)), Y, rows, in, out, beta, alpha);
  else gemm(X, Cw(w), Y, rows, in, out, beta, 0, 0, alpha);
}

// --fast and ONE chain (every query attends every key): the attention as af3's flash kernel - f16 operands, f32
// accumulation, the scores never written - where it was two f32 SGEMMs round a softmax of [heads, R, R] f32 scores in
// memory (ESM-C 6B at 1,026 rows: 168 MB of scores a layer, moved four times, in 80 layers). flashGrid reads a
// [q | k | v | gate] row of 4C a position and a bias: the gate at f16's largest (sigmoid of it is 1.0 in f32) and a
// single zero bias row read at stride 0 by every head and query. Not byte-identical to the f32 path: biohub's own
// model runs ESM-C in bf16 on CUDA. Several chains (keys of another chain excluded) keep the f32 path.
inline LF_TLS bool ESMC_ONE_CHAIN = false;
__global__ void esmcPackQkvgK(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ qkv,
                              half* __restrict__ qkvg, size_t R, int C) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= R * (size_t)C) return;
  size_t pos = i / C; int c = (int)(i - pos * C);
  half* row = qkvg + pos * 4 * (size_t)C;
  row[c] = __float2half(q[i]);
  row[C + c] = __float2half(k[i]);
  row[2 * C + c] = __float2half(qkv[pos * 3 * (size_t)C + 2 * C + c]);
  row[3 * C + c] = __float2half(65504.f);
}
inline void esmcBlock(const Esmc& e, float* x, const int* seq, int layer, const float2* cosSin = nullptr,
                      bool preAttnNorm = false) {
  std::string B = "blocks/" + std::to_string(layer) + "/";
  size_t R = e.rows; int C = e.model;
  bool useHalf = FAST || towerResident(B + "qkv/weights");
  float* qkv = scratch<float>("esmc.qkv", R * 3 * C);
  if (useHalf) {
    half* xnh = scratch<half>("esmc.xnh", R * C);
    if (!preAttnNorm) layerNorm<half>(x, xnh, R, C, Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
    towerGemmPre(xnh, B + "qkv/weights", qkv, R, C, 3 * C);
  } else {
    float* xn = scratch<float>("esmc.xn", R * C);
    if (!preAttnNorm) layerNorm<float>(x, xn, R, C, Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
    towerGemm(xn, B + "qkv/weights", qkv, R, C, 3 * C);
  }
  float* q = scratch<float>("esmc.q", R * C); float* k = scratch<float>("esmc.k", R * C);
  const float* qScale = Cw(B + "q_norm/scale");
  const float* kScale = Cw(B + "k_norm/scale");
  const bool flashHere = useHalf && ESMC_ONE_CHAIN && C == e.heads * 64;
  bool packedQkvg = false;
  if (flashHere && cosSin && (C == 960 || C == 1152 || C == 2560)) {
    half* qkvg = scratch<half>("esmc.qkvg", R * 4 * C);
    dim3 g((unsigned)((R + 7) / 8), 3);
    if (C == 960) qkNormRopeK<30, true><<<g, 256, 0, STREAM>>>(qkv, nullptr, nullptr, R, qScale, kScale, cosSin, 1e-5f, qkvg);
    else if (C == 1152) qkNormRopeK<36, true><<<g, 256, 0, STREAM>>>(qkv, nullptr, nullptr, R, qScale, kScale, cosSin, 1e-5f, qkvg);
    else qkNormRopeK<80, true><<<g, 256, 0, STREAM>>>(qkv, nullptr, nullptr, R, qScale, kScale, cosSin, 1e-5f, qkvg);
    packedQkvg = true;
  } else if (cosSin && C == 960 && e.heads == 15) {
    qkNormRopeK<30><<<dim3((unsigned)((R + 7) / 8), 2), 256, 0, STREAM>>>(qkv, q, k, R, qScale, kScale, cosSin, 1e-5f);
  } else if (cosSin && C == 1152 && e.heads == 18) {
    qkNormRopeK<36><<<dim3((unsigned)((R + 7) / 8), 2), 256, 0, STREAM>>>(qkv, q, k, R, qScale, kScale, cosSin, 1e-5f);
  } else {
    layerNorm(qkv, q, R, C, qScale, nullptr, 1e-5f, 3 * C, C);
    layerNorm(qkv + C, k, R, C, kScale, nullptr, 1e-5f, 3 * C, C);
    ropeK<<<blocks((size_t)R * e.heads * 32), 256, 0, STREAM>>>(q, (int)R, e.heads, C);
    ropeK<<<blocks((size_t)R * e.heads * 32), 256, 0, STREAM>>>(k, (int)R, e.heads, C);
  }
  if (flashHere) {
    half* qkvg = scratch<half>("esmc.qkvg", R * 4 * C);
    if (!packedQkvg) esmcPackQkvgK<<<blocks(R * C), 256, 0, STREAM>>>(q, k, qkv, qkvg, R, C);
    half* ctxh = scratch<half>("esmc.ctxh", R * C);
    // flashGrid2R's 64-wide form with no bias tile (NB) where cp.async staging fits: one chain's [R x R] attention a head,
    // 64 queries a block. flashGrid's general kernel (a zero bias row read every key tile) took 14.0 ms of a 750-residue
    // fold's ESM-C 6B on a GH200 (80 layers, 40 heads) against cuDNN's 2.5 in biohub's esm
    if (!flashRegStaged() && fitsSmem(2 * fa2Stage<64, 4, 48, 1, 1>())) {
      flashGrid2RRun<64, 4, 48, 1, 1, true>(qkvg, nullptr, 0, ctxh, (int)R, e.heads, 1, 0.125f, nullptr);
    } else {
      half* zeroBias = scratch<half>("esmc.zerobias", R + 256);
      CK(cudaMemsetAsync(zeroBias, 0, (R + 256) * sizeof(half), STREAM));
      flashGrid<half>(qkvg, zeroBias, 0, nullptr, ctxh, (int)R, e.heads, 64, 0, 1, false, 0.125f);
    }
    towerGemmPre(ctxh, B + "attn_out/weights", x, R, C, C, 1.f, 1.f / e.residualScale);
  } else {
  float* ctx = scratch<float>("esmc.ctx", R * C);
  // v stays in the packed buffer (row stride 3C); q and k were normalised out to stride C
  {
    // the heads a group at a time where every head's scores would not fit with room to spare - each head its own, so the
    // same arithmetic (ESM-C 6B's 40 heads at 16,683 rows were 44.5 GB of scores at once)
    int hg = e.heads;
    while (hg > 1 && !roomFor((size_t)hg * R * R * 4, { "esmc.scores" })) hg = (hg + 1) / 2;
    float* S = scratch<float>("esmc.scores", (size_t)hg * R * R);
    const float one = 1.f, zero = 0.f;
    for (int h0 = 0; h0 < e.heads; h0 += hg) {
      const int g = std::min(hg, e.heads - h0);
      CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)R, (int)R, 64, &one, k + h0 * 64, C, 64, q + h0 * 64, C, 64, &zero,
                                   S, (int)R, (long long)R * R, g));
      softmaxSeq(S, seq, (int)R, (int)(g * R), 0.125f);
      CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 64, (int)R, (int)R, &one, qkv + 2 * C + h0 * 64, 3 * C, 64, S,
                                   (int)R, (long long)R * R, &zero, ctx + h0 * 64, C, 64, g));
    }
  }
  towerGemm(ctx, B + "attn_out/weights", x, R, C, C, 1.f, 1.f / e.residualScale);   // x + f(x) / sqrt(layers / 36)
  }
  float* h = scratch<float>("esmc.h", R * 2 * e.ffn);
  if (useHalf) {
    half* xnh = scratch<half>("esmc.xnh", R * C);
    layerNorm<half>(x, xnh, R, C, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"));
    towerGemmPre(xnh, B + "fc1/weights", h, R, C, 2 * e.ffn);
    half* gh = scratch<half>("esmc.gh", R * e.ffn);
    swigluK<half><<<blocks((e.ffn & 3) == 0 ? R * (size_t)(e.ffn >> 2) : R * e.ffn), 256, 0, STREAM>>>(h, gh, R, e.ffn);
    towerGemmPre(gh, B + "fc2/weights", x, R, e.ffn, C, 1.f, 1.f / e.residualScale);
  } else {
    float* xn = scratch<float>("esmc.xn", R * C);
    float* g = scratch<float>("esmc.g", R * e.ffn);
    layerNorm<float>(x, xn, R, C, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"));
    towerGemm(xn, B + "fc1/weights", h, R, C, 2 * e.ffn);
    swigluK<float><<<blocks((e.ffn & 3) == 0 ? R * (size_t)(e.ffn >> 2) : R * e.ffn), 256, 0, STREAM>>>(h, g, R, e.ffn);
    towerGemm(g, B + "fc2/weights", x, R, e.ffn, C, 1.f, 1.f / e.residualScale);
  }
}

// the tower over ids [rows] (seq: each row's chain, attention stays within one): every hidden state handed to
// onState(k, x) - k 0 the embedding, k 1..layers-1 the blocks', k layers the last block's after final_norm
inline void esmcTower(const Esmc& e, const int* ids, const int* seq, const std::function<void(int, const float*)>& onState,
                      float* shimXn = nullptr, const float* shimScale = nullptr, const float* shimOffset = nullptr) {
  size_t R = e.rows; int C = e.model;
  ESMC_ONE_CHAIN = false;
  {
    cudaStreamCaptureStatus capturing; CK(cudaStreamIsCapturing(STREAM, &capturing));
    if (capturing == cudaStreamCaptureStatusNone && R > 0) {
      std::vector<int> h(R);
      CK(cudaMemcpyAsync(h.data(), seq, R * sizeof(int), cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      ESMC_ONE_CHAIN = std::all_of(h.begin(), h.end(), [&](int v) { return v == h[0]; });
    }
  }
  float* x = scratch<float>("esmc.x", R * C);
  embedK<<<blocks((C & 3) == 0 ? R * (size_t)(C >> 2) : R * C), 256, 0, STREAM>>>(ids, W(towerKey("embed/weights")), x, (int)R, C);
  bool useHalf = FAST || towerResident("blocks/0/qkv/weights");
  towerFp8Decide(e.layers, C, e.ffn);
  float2* cosSin = reinterpret_cast<float2*>(scratch<float>("esmc.rope", R * 64));
  esmcRopeTableK<<<blocks(R * 32), 256, 0, STREAM>>>(cosSin, (int)R);
  float* last = scratch<float>("esmc.last", R * C);
  for (int l = 0; l < e.layers; ++l) {
    if (shimXn) {
      std::string B = "blocks/" + std::to_string(l) + "/";
      if (useHalf) {
        half* xnh = scratch<half>("esmc.xnh", R * C);
        layerNormDual<half>(x, shimXn, xnh, R, C, shimScale, shimOffset,
                            Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
      } else {
        float* xn = scratch<float>("esmc.xn", R * C);
        layerNormDual<float>(x, shimXn, xn, R, C, shimScale, shimOffset,
                             Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
      }
    }
    onState(l, x);
    esmcBlock(e, x, seq, l, cosSin, shimXn != nullptr);
  }
  layerNorm(x, last, R, C, W(towerKey("final_norm/scale")), nullptr);
  onState(e.layers, last);
}
