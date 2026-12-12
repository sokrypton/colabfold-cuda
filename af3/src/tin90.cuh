// tin90.cuh - the triangle multiplication's input kernel on Hopper (sm_90a), triIn256K's contract (fused256.cuh) at 128 channels for a
// bf16 pair, e4m3 planes and an f16 gate: with x = LN(pair row), a[ch] = (x Wp[:, 2 ch]) sigmoid(x Wgate[:, 2 ch]) mask and b[ch]
// likewise from column 2 ch + 1, channel-major over the padded plane, and t2 = x Wg, [Lp Lp][C] - or, T, the pair and the mask read
// transposed and t2 written at the transposed row (the incoming direction in the outgoing layout).
// Persistent blocks of two warpgroups, each streaming 64-position tiles of one padded row through two stages of its own: the pair
// tile by TMA (a 3-d map: T's 64 pair rows are one box), into registers by ldmatrix as the A fragments, the LayerNorm taken there;
// the 640-column weight resident (K-major, 160 KB); five m64n128k16 products a tile - the projection and its gate twice, then the
// gating linear - the planes packed e4m3 and laid channel-major by stmatrix.trans, two tokens an element (the planes' tokens
// thereby permuted within each sixteen, a and b alike: the axis the contraction sums over), the gate staged f16, all three stored
// by TMA out of the stage the tile came in.
#pragma once
#include "gin90.cuh"
#include <cuda_fp8.h>

namespace tin90 {
constexpr int C = 128, KS = C / 16, R = 2, NTHR = R * 128, STG = 16384;
template <bool GATE = true, int NST = 2> struct Lay {
  static constexpr int NB = GATE ? 5 : 4, WCH = NB * 128 * 128;      // (a 64-channel k-chunk of the weight: 80 KB with gate, 64 KB without)
  static constexpr int W_O = R * NST * STG, GB_O = W_O + 2 * WCH, BAR_O = GB_O + 2 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8 + 1024;
};
static_assert(Lay<true, 2>::SMEM <= 232448 && Lay<false, 2>::SMEM <= 232448 && Lay<false, 3>::SMEM <= 232448, "tin90 shared memory");

struct Params {
  CUtensorMap mp;            // the pair bf16 [L][L][C]: dims {C, L, L}, box {64, 64, 1} (T: {64, 1, 64}), 128B swizzle
  CUtensorMap ma, mb;        // the planes e4m3 [C][Lp][Lp]: dims {Lp, Lp, C}, box {64, 1, 64}
  CUtensorMap mt;            // the gate f16 [Lp][Lp][C]: dims {C, Lp, Lp}, box {64, 64, 1} (T: {64, 1, 64}), 128B swizzle (unused when !GATE)
  CUtensorMap mw;            // the weights K-major f16 [640 or 512 (n)][C (k)]: dims {C, 640|512, 1}, box {64, 128, 1}, 128B swizzle
  const float* gamma; const float* beta; const float* mask;
  const float* bias;         // (AlphaFold 2's: the projection's [2 C], the gate's [2 C], the gating linear's [C], in the weights' column order; or null)
  int L, Lp, tilesRow, tiles; bool T;
};

#if LF_GIN90
// one m64n128 product of the fragments against weight rows 128 G .. (k-chunks WCH bytes apart)
template <int G, int WCH>
__device__ __forceinline__ void prod(float (&acc)[64], const uint32_t (&fa)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS;
  mmaRS<G * 16384>(acc, fa[0], lo, hi); mmaRS<G * 16384 + 32>(acc, fa[1], lo, hi); mmaRS<G * 16384 + 64>(acc, fa[2], lo, hi); mmaRS<G * 16384 + 96>(acc, fa[3], lo, hi);
  mmaRS<WCH + G * 16384>(acc, fa[4], lo, hi); mmaRS<WCH + G * 16384 + 32>(acc, fa[5], lo, hi);
  mmaRS<WCH + G * 16384 + 64>(acc, fa[6], lo, hi); mmaRS<WCH + G * 16384 + 96>(acc, fa[7], lo, hi);
}
#endif

template <bool GATE = true, int NST = 2>
__global__ void __launch_bounds__(NTHR, 1) tin90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using LY = Lay<GATE, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sW = smem + LY::W_O;
  float* sG = reinterpret_cast<float*>(smem + LY::GB_O);
  float* sB = sG + tin90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tin90::C; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 2 * LY::WCH);
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int b = 0; b < LY::NB; ++b) tma3(su(sW) + kc * LY::WCH + b * 16384, &p.mw, wBar, 64 * kc, 128 * b);
    }
  }
  __syncthreads();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.T ? i : j0), "r"(p.T ? j0 : i) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n" :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    uint8_t* stp = smem + s * STG;
    // this thread's two positions and their masks (a position past the chain: 0)
    const int jA = j0 + 16 * wiw + g, jB = jA + 8;
    float mA = 0.f, mB = 0.f;
    if (i < p.L) {
      if (jA < p.L) mA = p.mask ? p.mask[p.T ? (size_t)jA * p.L + i : (size_t)i * p.L + jA] : 1.f;
      if (jB < p.L) mB = p.mask ? p.mask[p.T ? (size_t)jB * p.L + i : (size_t)i * p.L + jB] : 1.f;
    }
    float accP[64], accG[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) { accP[e] = 0.f; accG[e] = 0.f; }
    fenceF(accP); fenceF(accG);
    barWait(full + s, (k / NST) & 1);
    // ---- the pair tile ([64 positions][64 channels] twice, swizzled) into the A fragments, then the LayerNorm in registers
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(st + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float meanA = sa * (1.f / tin90::C), meanB = sb * (1.f / tin90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - meanA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - meanA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - meanA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - meanA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - meanB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - meanB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - meanB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - meanB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tin90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tin90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - meanA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - meanA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - meanB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - meanB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - meanA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - meanA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - meanB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - meanB) * rB, g1.y, c1.y));
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // ---- the planes, 64 channels of a and of b a pass: the projection's 128 columns and their gates'
    auto planes = [&](int blk) {
      fenceF(accP); fenceF(accG);
      uint8_t* sA = stp + blk * 8192;      // [64 channels][64 positions] a, then b
      // a 16-bit element is one channel's two tokens (rows g and g + 8), so stmatrix.trans lays the warp's 16 tokens of a channel
      // down at once, in the order (0, 8, 1, 9, ...): the planes' token axis is the one the contraction sums over and a and b take
      // the same order, so the product is what it was. A matrix is one 8-column block - four a channels and their four b's - and
      // each of its rows goes where this lane says: row 2 t the a plane's channel, row 2 t + 1 the b plane's
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
#pragma unroll
      for (int n4 = 0; n4 < 16; n4 += 4) {
        uint32_t pk[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int nb = n4 + m;
          float2 bp = make_float2(0.f, 0.f), bg = bp;      // (this thread's two columns of the block: a's channel and b's)
          if (p.bias) { bp = __ldg(reinterpret_cast<const float2*>(p.bias + blk * 128 + 8 * nb + 2 * q)); bg = __ldg(reinterpret_cast<const float2*>(p.bias + 256 + blk * 128 + 8 * nb + 2 * q)); }
          const __nv_fp8x2_e4m3 ea(make_float2((accP[4 * nb] + bp.x) * sg(accG[4 * nb] + bg.x) * mA, (accP[4 * nb + 2] + bp.x) * sg(accG[4 * nb + 2] + bg.x) * mB));
          const __nv_fp8x2_e4m3 eb(make_float2((accP[4 * nb + 1] + bp.y) * sg(accG[4 * nb + 1] + bg.y) * mA, (accP[4 * nb + 3] + bp.y) * sg(accG[4 * nb + 3] + bg.y) * mB));
          pk[m] = (uint32_t)(*reinterpret_cast<const uint16_t*>(&ea)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&eb)) << 16);
        }
        const uint32_t ch = 4u * (uint32_t)(n4 + (lane >> 3)) + mch;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(su(sA) + ((mrow & 1) ? 4096u : 0u) + ch * 64u + 16u * wiw), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
        store3(&p.ma, su(sA), j0, i, 64 * blk); store3(&p.mb, su(sA) + 4096, j0, i, 64 * blk);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
    };
    wgFence();
    prod<0, LY::WCH>(accP, fa, wlo, whi); prod<2, LY::WCH>(accG, fa, wlo, whi);
    wgCommit();
    wgWait0();
    planes(0);
#pragma unroll
    for (int e = 0; e < 64; ++e) { accP[e] = 0.f; accG[e] = 0.f; }
    fenceF(accP); fenceF(accG);
    wgFence();
    prod<1, LY::WCH>(accP, fa, wlo, whi); prod<3, LY::WCH>(accG, fa, wlo, whi);
    wgCommit();
    wgWait0();
    planes(1);
    if constexpr (GATE) {
      // ---- the gating linear, raw (the output kernel takes its sigmoid), staged f16 in the stage once the planes' stores have read it
#pragma unroll
      for (int e = 0; e < 64; ++e) accP[e] = 0.f;
      fenceF(accP);
      wgFence();
      prod<4, LY::WCH>(accP, fa, wlo, whi);
      wgCommit();
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      wgWait0();
      fenceF(accP);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      barSync(1 + wg);
      {
        const uint32_t rl = 16 * wiw + g;
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
          float2 bl = make_float2(0.f, 0.f);
          if (p.bias) bl = __ldg(reinterpret_cast<const float2*>(p.bias + 512 + 8 * nb + 2 * q));
          *reinterpret_cast<uint32_t*>(stp + off) = packH(accP[4 * nb] + bl.x, accP[4 * nb + 1] + bl.y);
          *reinterpret_cast<uint32_t*>(stp + off + 1024) = packH(accP[4 * nb + 2] + bl.x, accP[4 * nb + 3] + bl.y);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
      if (issuer) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) store3(&p.mt, st + sl * 8192, 64 * sl, p.T ? i : j0, p.T ? j0 : i);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (k + NST < nIter) {                 // (the stage's next tile once the gate's store has read it)
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issue(k + NST);
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
      if (issuer && k + NST < nIter) {         // (the stage's next tile once the planes' stores have read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// the three weights K-major in one buffer, [640][C]: the projection's 2 C columns, the gate's, the gating linear's C - made once
inline const half* packed(const half* Wp, const half* Wgate, const half* Wg) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wp);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)640 * C * 2));
  CK(cudaMemcpyAsync(d, ptc::kMajor(Wp, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(d + (size_t)256 * C, ptc::kMajor(Wgate, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(d + (size_t)512 * C, ptc::kMajor(Wg, C, C), (size_t)128 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  return made[Wp] = d;
}
// ...the projection and gate alone, [512][C] K-major (when the output kernel computes the gate: tout90::runGated)
inline const half* packed4(const half* Wp, const half* Wgate) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(Wp);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)512 * C * 2));
  CK(cudaMemcpyAsync(d, ptc::kMajor(Wp, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(d + (size_t)256 * C, ptc::kMajor(Wgate, C, 2 * C), (size_t)256 * C * 2, cudaMemcpyDeviceToDevice, STREAM));
  return made[Wp] = d;
}
// ...from AlphaFold 2's layout: the projection and the gate as ONE [C][4 C] (a and b interleaved already: af2/src/fast.cuh's
// interleaveTriK) and the gating linear's [C][C]
__global__ void packConcatK(const half* __restrict__ wpg, const half* __restrict__ Wg, half* __restrict__ out) {
  const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 640u * C) return;
  const unsigned n = e / C, k = e - n * C;
  out[e] = n < 512u ? wpg[(size_t)k * 512 + n] : Wg[(size_t)k * C + (n - 512u)];
}
inline const half* packedConcat(const half* wpg, const half* Wg) {
  static LF_TLS std::map<const half*, half*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(wpg);
  if (it != made.end()) return it->second;
  half* d; CK(cudaMalloc(&d, (size_t)640 * C * 2));
  packConcatK<<<(640 * C + 255) / 256, 256, 0, STREAM>>>(wpg, Wg, d);
  return made[wpg] = d;
}
// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, planes padded to 16 (the FP8 contraction's)
// (t2 == nullptr skips the gating linear so tout90::runGated computes it; packedW: [640][C] if t2 else [512][C]; bias: Params' bias)
inline bool run(bool pair16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wp, const half* Wgate,
                const half* Wg, uint8_t* a, uint8_t* b, half* t2, int L, int Lp, bool T, const half* packedW = nullptr, const float* bias = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 16) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  Params p;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, a, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, b, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.gamma = lnScale; p.beta = lnOffset; p.mask = mask; p.bias = bias; p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = Lp * p.tilesRow; p.T = T;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (t2) {
    p.mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, (uint64_t)Lp, (uint64_t)Lp }, { (uint64_t)C * 2, (uint64_t)Lp * C * 2 },
                      T ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, packedW ? packedW : packed(Wp, Wgate, Wg), { (uint64_t)C, 640, 1 }, { (uint64_t)C * 2, (uint64_t)640 * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    static LF_TLS bool attr = false;
    constexpr int SM = Lay<true, 2>::SMEM;
    if (!attr) { smemAttrNamed((tin90K<true, 2>), (size_t)SM, "tin90::tin90K"); attr = true; }
    tin90K<true, 2><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SM, STREAM>>>(p);
  } else {
    p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, packedW ? packedW : packed4(Wp, Wgate), { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                      { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    static LF_TLS bool attr = false;
    constexpr int SM = Lay<false, 3>::SMEM;
    if (!attr) { smemAttrNamed((tin90K<false, 3>), (size_t)SM, "tin90::tin90K<false,3>"); attr = true; }
    // (the planes' padding ROWS are not tiles, as in ESMFold2's triIn90W8K: a job's first call zeroes a and b and the tiles of
    // rows past L are not run - at 261 tokens 1,360 tiles are 1,305, six waves of two a block over the SMs are five.
    // AF3_TIN_ROWS=0 runs them as before)
    static const bool skipRows = !(getenv("AF3_TIN_ROWS") && !atoi(getenv("AF3_TIN_ROWS")));
    if (skipRows && L < Lp) {
      static std::set<std::tuple<const void*, const void*, int, int>> zeroed;
      static const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
      (void)hookZ;
      if (zeroed.insert(std::make_tuple((const void*)a, (const void*)b, L, Lp)).second) {
        CK(cudaMemsetAsync(a, 0, plane * C, STREAM)); CK(cudaMemsetAsync(b, 0, plane * C, STREAM));
      }
      p.tiles = L * p.tilesRow;
    }
    tin90K<false, 3><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SM, STREAM>>>(p);
  }
  return true;
}
}  // namespace tin90
