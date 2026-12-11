// tout90.cuh - the triangle multiplication's output kernel on Hopper (sm_90a), triangleOutK's contract (fused256.cuh) at 128 channels
// for a bf16 product, an f16 gate and a bf16 pair: pair[(i, j)] += (LN_c(prod[:, i Lp + j]) Wout) * sigmoid(t2[i Lp + j]).
// Persistent blocks of R warpgroups, each streaming 64-position tiles of one pair row through stages of its own: the product tile
// (channel-major, a 3-d box), the gate tile and the pair tile it updates, all by TMA; the product goes into registers by
// ldmatrix.trans as the A fragments, the centre norm is taken there (a row's 128 channels lie in a quad), eight m64n128k16
// products against the resident weight, the gate and the residual formed in the pair tile and stored by TMA.
// (The form is ESMFold2's triOut90K, ef2/src/pair90.cuh, at this model's width and with the gate read rather than recomputed.)
#pragma once
#include "gin90.cuh"

namespace tout90 {
constexpr int C = 128, KS = C / 16, STG = 49152;                    // a stage: the product tile 16 KB, the gate tile 16 KB, the pair tile 16 KB
template <int R, int NST> struct Lay {
  static constexpr int W_O = R * NST * STG, GB_O = W_O + 32768, BAR_O = GB_O + 2 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8 + 1024, NTHR = R * 128;
};
static_assert(Lay<4, 1>::SMEM <= 232448 && Lay<2, 2>::SMEM <= 232448, "tout90 shared memory");

struct Params {
  CUtensorMap mprod;         // the product bf16 [C][Lp][Lp]: dims {Lp, Lp, C}, box {64, 1, 128}, 128B swizzle
  CUtensorMap mt2;           // the gate f16 [Lp Lp][C]: dims {C, Lp Lp, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [L][L][C]: dims {C, L, L}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* gamma; const float* beta;
  const float* ob;           // (the output projection's bias, AlphaFold 2's; or null)
  int L, Lp, tilesRow, tiles;
};

template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) tout90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  using LY = Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sW = smem + LY::W_O;
  float* sG = reinterpret_cast<float*>(smem + LY::GB_O);
  float* sB = sG + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tout90::C; i += LY::NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
    load3(st, &p.mprod, full + s, j0, i, 0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      load3(st + 16384 + sl * 8192, &p.mt2, full + s, 64 * sl, i * p.Lp + j0, 0);
      load3(st + 32768 + sl * 8192, &p.mp, full + s, 64 * sl, j0, i);
    }
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STG;
    float acc[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
    barWait(full + s, (k / NST) & 1);
    // ---- the product tile ([128 channels][64 positions], a channel a 128-byte row) into the A fragments by ldmatrix.trans: matrix
    //      m = lane >> 3 is channels 16 ks + 8 (m >> 1) .., positions 16 wiw + 8 (m & 1) ..; then the centre norm in registers
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3]) : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sG + k0), c0 = *reinterpret_cast<const float2*>(sB + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sG + k0 + 8), c1 = *reinterpret_cast<const float2*>(sB + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    mmaRS<0>(acc, fa[0], wlo, whi); mmaRS<32>(acc, fa[1], wlo, whi); mmaRS<64>(acc, fa[2], wlo, whi); mmaRS<96>(acc, fa[3], wlo, whi);
    mmaRS<16384>(acc, fa[4], wlo, whi); mmaRS<16384 + 32>(acc, fa[5], wlo, whi); mmaRS<16384 + 64>(acc, fa[6], wlo, whi); mmaRS<16384 + 96>(acc, fa[7], wlo, whi);
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // ---- the gate and the residual in the pair tile (this thread rows g and g + 8 of the warp's 16, columns 8 nb + 2 q and one more)
    const uint8_t* sT = smem + s * STG + 16384;
    uint8_t* sP = smem + s * STG + 32768;
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(sT + off)), gb = __half22float2(*reinterpret_cast<const __half2*>(sT + off + 1024));
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
      float2 bo = make_float2(0.f, 0.f);
      if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
      *r0 = packB(bflo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), bfhi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), bfhi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(j0), "r"(i) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {                // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, at least 64 positions a row, no output bias, enough
// tiles to fill the persistent blocks
template <int R = 2, int NST = 2>
inline bool run(bool pair16, const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout, const half* t2, float* pair, int L, int Lp,
                const float* ob = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  using LY = Lay<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  Params p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mt2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, plane, 1 }, { (uint64_t)C * 2, plane * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = sc; p.beta = of; p.ob = ob; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((tout90K<R, NST>), (size_t)LY::SMEM, "tout90::tout90K"); attr = true; }
  tout90K<R, NST><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), LY::NTHR, LY::SMEM, STREAM>>>(p);
  return true;
}

// ---- gated output kernel: computes sigmoid(LN_in(pair) Wg + gb) from the pair tile already loaded for the residual,
// eliminating tin90's t2 write & read (134 MB/call at 512 tokens, 536 MB/call at 1,024). Each of R warpgroups streams
// 64-position tiles through NST private 32 KB stages (prod 16 KB + pair 16 KB); Wout (32 KB) and Wg (32 KB) stay resident.
constexpr int STGG = 32768;
template <int R, int NST> struct LayG {
  static constexpr int WO_O = R * NST * STGG, WG_O = WO_O + 32768, F_O = WG_O + 32768;
  static constexpr int BAR_O = F_O + 4 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8, NTHR = R * 128;
};
static_assert(LayG<2, 2>::SMEM <= 232448, "toutg90 shared memory");

struct ParamsG {
  CUtensorMap mprod, mp, mwo, mwg;
  const float *gc, *bc, *gi, *bi, *ob, *gb;
  int L, Lp, tilesRow, tiles;
};

template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) toutg90K(const __grid_constant__ ParamsG p) {
#if LF_GIN90
  using namespace tr90;
  using LY = LayG<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LY::WO_O;
  uint8_t* sWg = smem + LY::WG_O;
  float* sGc = reinterpret_cast<float*>(smem + LY::F_O);
  float* sBc = sGc + tout90::C; float* sGi = sBc + tout90::C; float* sBi = sGi + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tout90::C; i += LY::NTHR) { sGc[i] = p.gc[i]; sBc[i] = p.bc[i]; sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; }
  if (tid == 0) {
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sWo), &p.mwo, wBar, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 0);
  }
  __syncthreads();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STGG;
    barExpect(full + s, STGG);
    load3(st, &p.mprod, full + s, j0, i, 0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) load3(st + 16384 + sl * 8192, &p.mp, full + s, 64 * sl, j0, i);
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST), i = t / p.tilesRow, j0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * STGG;
    uint8_t* sP = smem + s * STGG + 16384;
    barWait(full + s, (k / NST) & 1);
    // 1) LN_in(pair) from sP into af[8][4], then issue Wg WGMMA
    uint32_t af[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                     : "r"(st + 16384 + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(af[ks][0]) + bfhi(af[ks][0])) + (bflo(af[ks][2]) + bfhi(af[ks][2]));
        sb += (bflo(af[ks][1]) + bfhi(af[ks][1])) + (bflo(af[ks][3]) + bfhi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(af[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(af[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(af[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(af[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(af[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGi + k0), c0 = *reinterpret_cast<const float2*>(sBi + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGi + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBi + k0 + 8);
        af[ks][0] = packH(fmaf((bflo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(af[ks][0]) - mA) * rA, g0.y, c0.y));
        af[ks][1] = packH(fmaf((bflo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(af[ks][1]) - mB) * rB, g0.y, c0.y));
        af[ks][2] = packH(fmaf((bflo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(af[ks][2]) - mA) * rA, g1.y, c1.y));
        af[ks][3] = packH(fmaf((bflo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(af[ks][3]) - mB) * rB, g1.y, c1.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    wgFence();
    mmaRS<0>(acc, af[0], wglo, wghi); mmaRS<32>(acc, af[1], wglo, wghi); mmaRS<64>(acc, af[2], wglo, wghi); mmaRS<96>(acc, af[3], wglo, wghi);
    mmaRS<16384>(acc, af[4], wglo, wghi); mmaRS<16384 + 32>(acc, af[5], wglo, wghi); mmaRS<16384 + 64>(acc, af[6], wglo, wghi); mmaRS<16384 + 96>(acc, af[7], wglo, wghi);
    wgCommit();
    // 2) while Wg WGMMA runs, load sProd and run LN_c(prod) into fa[8][4]
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                     : "r"(st + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      float va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        float d;
        d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
        d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
        d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
      }
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGc + k0), c0 = *reinterpret_cast<const float2*>(sBc + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGc + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBc + k0 + 8);
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      }
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    uint32_t g16[32];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      float2 bg = make_float2(0.f, 0.f);
      if (p.gb) bg = __ldg(reinterpret_cast<const float2*>(p.gb + 8 * nb + 2 * q));
      g16[2 * nb] = packH(acc[4 * nb] + bg.x, acc[4 * nb + 1] + bg.y);
      g16[2 * nb + 1] = packH(acc[4 * nb + 2] + bg.x, acc[4 * nb + 3] + bg.y);
    }
    // 3) Wout WGMMA
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    mmaRS<0>(acc, fa[0], wolo, wohi); mmaRS<32>(acc, fa[1], wolo, wohi); mmaRS<64>(acc, fa[2], wolo, wohi); mmaRS<96>(acc, fa[3], wolo, wohi);
    mmaRS<16384>(acc, fa[4], wolo, wohi); mmaRS<16384 + 32>(acc, fa[5], wolo, wohi); mmaRS<16384 + 64>(acc, fa[6], wolo, wohi); mmaRS<16384 + 96>(acc, fa[7], wolo, wohi);
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // 4) residual in sP, then TMA store
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb]));
      const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb + 1]));
      float2 bo = make_float2(0.f, 0.f);
      if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
      *r0 = packB(bflo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), bfhi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), bfhi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(j0), "r"(i) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

template <int R = 2, int NST = 2>
inline bool runGated(bool pair16, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                     const half* Wout, const half* Wg, float* pair, int L, int Lp, const float* ob = nullptr, const float* gb = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  using LY = LayG<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  ParamsG p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gc = gc; p.bc = bc; p.gi = gi; p.bi = bi; p.ob = ob; p.gb = gb; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutg90K<R, NST>), (size_t)LY::SMEM, "tout90::toutg90K"); attr = true; }
  toutg90K<R, NST><<<(unsigned)std::min(p.tiles, sms), LY::NTHR, LY::SMEM, STREAM>>>(p);
  return true;
}
}  // namespace tout90
