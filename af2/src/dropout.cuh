// Monomer eval_dropout (alphafold-colabfold 2.3.6, modules.py: dropout_wrapper).
// The mask covers just residue x channel. Only ending-node attention shares
// over axis 1; the other updates share over axis 0 (including template MSA rows).
#pragma once

namespace af2drop {

enum Site { Outgoing, Incoming, Starting, Ending, MsaRow };
enum Stack { Extra, Main, Template };

// JAX's weak scalar is converted to the update dtype. XLA GPU folds
// division by this constant into multiplication by a same-dtype reciprocal.
// In particular, BF16(1 / BF16(.85)) is 1.171875, not the FP32 reciprocal.
template<class T> inline float scale(Site site) {
  T keep = T(site == MsaRow ? .85f : .75f);
  return float(T(1.f / float(keep)));
}

// Philox4x32-10, as in omm/openmm-opt/src/integrate.cuh. No global generator or mutable
// cursor: skip an empty MSA, warm up, or change another stack's size and the
// same logical site still draws the same mask.
__global__ void drawK(unsigned char* masks, unsigned seed, int pass, Stack stack, int L, int pairC, int msaC) {
  unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  unsigned stride = L * (4 * pairC + msaC);
  if (i >= stride) return;
  unsigned site = min(i / (L * pairC), (unsigned)MsaRow);
  uint4 ctr = make_uint4((i - site * L * pairC) / 4, site, blockIdx.y, pass);
  uint2 key = make_uint2(seed, 0xaf200000u + stack);
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    unsigned long long p0 = 0xD2511F53ull * ctr.x, p1 = 0xCD9E8D57ull * ctr.z;
    ctr = make_uint4((unsigned)(p1 >> 32) ^ ctr.y ^ key.x, (unsigned)p1,
                     (unsigned)(p0 >> 32) ^ ctr.w ^ key.y, (unsigned)p0);
    key.x += 0x9E3779B9u; key.y += 0xBB67AE85u;
  }
  unsigned cut = site == MsaRow ? 0x26666666u : 0x40000000u;    // drop 15% or 25%
  *reinterpret_cast<uchar4*>(masks + (size_t)blockIdx.y * stride + i) =
    make_uchar4(ctr.x >= cut, ctr.y >= cut, ctr.z >= cut, ctr.w >= cut);
}

struct Masks {
  unsigned char* data = nullptr;
  int L = 0, pairC = 0, msaC = 0, count = 0;
  size_t stride() const { return (size_t)L * (4 * pairC + msaC); }
  void reserve(const char* name, int l, int pair, int msa, int blocks) {
    L = l; pairC = pair; msaC = msa; count = blocks;
    if (count) data = scratch<unsigned char>(name, count * stride());
  }
  const unsigned char* block(int b) const { return data ? data + b * stride() : nullptr; }
  void draw(unsigned seed, int pass, Stack stack) const {
    if (data) drawK<<<dim3(blocks(stride() / 4), count), 256, 0, STREAM>>>(data, seed, pass, stack, L, pairC, msaC);
  }
};

// Vectorise the extra residual read/write, including the fast path's 16-bit tensors.
template<class T> struct alignas(4 * sizeof(T)) Four { T v[4]; };

template<class T>
__global__ void addK(T* x, const T* update, const unsigned char* keep, size_t n, int L, int C, bool ending, float scale, bool fast) {
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  size_t k = ending ? i / (L * C) * C + i % C : i % (L * C);
  auto a = *reinterpret_cast<const Four<T>*>(x + i);
  auto u = *reinterpret_cast<const Four<T>*>(update + i);
  auto m = *reinterpret_cast<const Four<unsigned char>*>(keep + k);
#pragma unroll
  for (int j = 0; j < 4; ++j) if (m.v[j]) {
    // Match XLA's separate multiply and add in --exact. Keep the fused
    // accumulation on the fast path. Half rounds the scaled update too.
    if constexpr (std::is_same_v<T, half>) {
      a.v[j] = __hadd(a.v[j], __hmul_rn(u.v[j], half(scale)));
    } else {
      float x0 = float(a.v[j]), v = float(u.v[j]);
      a.v[j] = T(fast ? fmaf(scale, v, x0) : x0 + __fmul_rn(scale, v));
    }
  }
  *reinterpret_cast<Four<T>*>(x + i) = a;
}

// The fused projections (including biases and gates) normally accumulate
// directly into x. With dropout, accumulate into zero, then add only the
// retained, rescaled update. Never reconstruct it by subtracting two rounded
// residuals. Every affected tensor has a multiple of four channels.
template<class F>
inline void residual(float* x, int rows, int L, int C, const unsigned char* mask, Site site,
                     bool bf16, bool fp16, F project) {
  if (!mask) { project(x); return; }
  size_t n = (size_t)rows * L * C;
  size_t bytes = n * (bf16 || fp16 ? 2 : 4);
  float* update = scratch<float>("dropout.update", bytes / 4);
  CK(cudaMemsetAsync(update, 0, bytes, STREAM));
  project(update);
  auto add = [&](auto tag) {
    using T = decltype(tag);
    addK<<<blocks(n / 4), 256, 0, STREAM>>>(reinterpret_cast<T*>(x), reinterpret_cast<T*>(update), mask,
                                          n, L, C, site == Ending, scale<T>(site), FAST);
  };
  if (bf16) add(__nv_bfloat16{});
  else if (fp16) add(half{});
  else add(float{});
}

}  // namespace af2drop
