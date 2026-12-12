// gout90.cuh - the grid attention's output projection and residual on Hopper (sm_90a), gridOutK's contract (fusedtriangle.cuh) at
// 128 channels for a bf16 pair: pair[(a, b)] (rows) or pair[(b, a)] (columns) += gathered[(a, b)] Wout (+ ob), whole grid rows.
// Persistent blocks of three warpgroups, each streaming tiles of 64 positions of one grid row through a ring of two stages of its
// own: the gathered tile (f16, the K-major A operand as TMA lays it) and the pair tile it updates (a 3-d map, so the column
// direction's 64 pair rows come and go as one box), the weight resident (K-major, 32 KB), one m64n128 product a tile, the residual
// formed in the pair tile in shared memory and stored by TMA.
#pragma once
#include "gin90.cuh"

namespace gout90 {
constexpr int C = 128, R = 3, NTHR = R * 128, TILE = 32768;           // a stage: the gathered tile (2 slabs of 8 KB), the pair tile likewise
constexpr int W_O = R * 2 * TILE, OB_O = W_O + 32768, BAR_O = OB_O + C * 4, SMEM = BAR_O + (R * 2 + 1) * 8 + 1024;
static_assert(SMEM <= 232448, "gout90 shared memory");

struct Params {
  CUtensorMap mx;            // gathered f16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mp;            // the pair bf16 [n][n][C]: dims {C, n, n}, box {64, 64, 1} (rows) or {64, 1, 64} (columns), 128B swizzle
  CUtensorMap mw;            // Wout K-major f16 [C (n)][C (k)]: dims {C, C, 1}, box {64, 128, 1}, 128B swizzle
  const float* ob;
  int n, a0, tilesRow, tiles; bool tr;
};

__global__ void __launch_bounds__(NTHR, 1) gout90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sW = smem + W_O;
  float* sOb = reinterpret_cast<float*>(smem + OB_O);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);       // [warpgroup][stage]
  uint64_t* wBar = full + R * 2;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < gout90::C; i += NTHR) sOb[i] = p.ob ? p.ob[i] : 0.f;
  if (tid == 0) {
    for (int s = 0; s < R * 2; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 32768);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  // this warpgroup's tiles: (blockIdx.x R + wg), + gridDim.x R, ...; tile t is grid row a0 + t / tilesRow, positions 64 (t % tilesRow) ..
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1), ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    float acc[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
    barWait(full + s, (k >> 1) & 1);
    wgFence();
    {
      const uint64_t dx = desc(st);
      const uint32_t alo = (uint32_t)dx, ahi = (uint32_t)(dx >> 32), blo = (uint32_t)dw, bhi = (uint32_t)(dw >> 32);
      gin90::mmaSS<0, 0>(acc, alo, ahi, blo, bhi); gin90::mmaSS<32, 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<64, 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<96, 96>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192, 16384>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 32, 16384 + 32>(acc, alo, ahi, blo, bhi);
      gin90::mmaSS<8192 + 64, 16384 + 64>(acc, alo, ahi, blo, bhi); gin90::mmaSS<8192 + 96, 16384 + 96>(acc, alo, ahi, blo, bhi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
    // the residual in the pair tile (this thread rows g and g + 8 of the warp's 16, columns 8 nb + 2 q and one more)
    uint8_t* sP = smem + s * TILE + 16384;
    const uint32_t rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + 2 < nIter) {                 // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + 2);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// The gated form (fl90::GATE_OUT): `gathered` comes UNGATED and the gate is made here, gate = sigmoid(LN(pair) Wg + qb) at the very
// positions of the pair tile this kernel loads for the residual - LayerNormed in registers (a thread's two rows are a quad's: sums by
// two shuffles) into the A fragments of a product with the gate's weight (resident beside Wout), the gathered tile then gated in
// place in shared memory ahead of the output product. gin90 writes a quarter less and flash90 reads a quarter less for it.
// RG warpgroups share ONE ring of NS stages: the block's tiles in turn, tile j in stage j % NS and warpgroup j % RG's - so the tiles in
// flight are what the shared memory holds beside the two weights (five), not a whole number a warpgroup.
template <int RG, int NS> struct LayG {
  static constexpr int W_O = NS * TILE, WG_O = W_O + 32768, F_O = WG_O + 32768, BAR_O = F_O + 4 * C * 4;
  static constexpr int ISS_O = BAR_O + (NS + 1) * 8, SMEM = ISS_O + NS * 4, NTHR = RG * 128;      // (no slack: the kernel's only shared memory, aligned by its declaration)
};
struct ParamsG {
  CUtensorMap mx, mp, mw;    // as Params
  CUtensorMap mwg;           // the attention's input weight K-major f16 [512 (n)][C (k)]: the gate's 128 columns from row 384
  const float* ob; const float* qb; const float* gamma; const float* beta;
  int n, a0, tilesRow, tiles; bool tr;
};
template <int RG, int NS>
__global__ void __launch_bounds__(RG * 128, 1) goutg90K(const __grid_constant__ ParamsG p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayG<RG, NS>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sW = smem + L::W_O;
  uint8_t* sWg = smem + L::WG_O;
  float* sOb = reinterpret_cast<float*>(smem + L::F_O);
  float* sQb = sOb + gout90::C; float* sGm = sQb + gout90::C; float* sBt = sGm + gout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::BAR_O);       // [stage]
  uint64_t* wBar = full + NS;
  volatile int* issued = reinterpret_cast<volatile int*>(smem + L::ISS_O);     // [stage]: the tile whose loads are in it (see the wait)
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if (tid < NS) issued[tid] = -1;
  for (int i = tid; i < gout90::C; i += L::NTHR) {
    sOb[i] = p.ob ? p.ob[i] : 0.f; sQb[i] = p.qb ? p.qb[384 + i] : 0.f; sGm[i] = p.gamma[i]; sBt[i] = p.beta[i];
  }
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 16384, &p.mw, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 384);
  }
  __syncthreads();
  // the block's tiles: blockIdx.x, + gridDim.x, ...; tile j of them in stage j % NS, worked by warpgroup j % RG
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    barExpect(full + s, TILE);
    tma3(st, &p.mx, full + s, 0, ar * p.n + b0); tma3(st + 8192, &p.mx, full + s, 64, ar * p.n + b0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(st + 16384 + sl * 8192), "l"(&p.mp), "r"(su(full + s)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
    issued[s] = k;
  };
  if (tid == 0) { for (int k = 0; k < NS && k < nIter; ++k) issue(k); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW)), dwg = desc(su(sWg));
  const uint32_t rl = 16 * wiw + g;
  for (int k = wg; k < nIter; k += RG) {
    const int t = first + k * stride, s = k % NS, ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
    const uint32_t st = su(smem) + s * TILE;
    uint8_t* sX = smem + s * TILE;
    uint8_t* sP = sX + 16384;
    // 🔴 a stage's phases belong to DIFFERENT warpgroups here, and an mbarrier wait knows a phase by its parity alone: a warpgroup
    // that arrives before the tile one phase back has even landed would read that phase's parity as 'done'. So it first waits
    // until its own tile's loads have been issued into the stage - from then the parity is this phase's.
    while (issued[s] != k) {}
    barWait(full + s, (k / NS) & 1);
    // ---- LN of this thread's two pair rows (rl and rl + 8: columns 8 nb + 2 q and one more), into the gate product's A fragments
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + 1e-5f), i1 = rsqrtf(v1 * (1.f / gout90::C) + 1e-5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGm + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBt + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    // ---- the gathered tile gated directly into af[8][4] registers (no sX write-back, fence or barSync), then mmaRS with Wout
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = *reinterpret_cast<const float2*>(sQb + 8 * nb + 2 * q);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sX + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 b = *reinterpret_cast<const float2*>(sOb + 8 * nb + 2 * q);
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NS < nIter) {                // (the stage's next tile once this one's store has read it)
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NS);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}
template <int RG, int NS>
inline void runGate(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  using L = LayG<RG, NS>;
  static_assert(L::SMEM <= 232448, "gout90 (gated) shared memory");
  const fl90::GateOut& go = fl90::GATE_OUT;
  ParamsG p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                     { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.qb = go.qb; p.gamma = go.gamma; p.beta = go.beta;
  p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((goutg90K<RG, NS>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::SMEM)); attr = true; }
  goutg90K<RG, NS><<<(unsigned)std::min(p.tiles, sms), L::NTHR, L::SMEM, STREAM>>>(p);
}

// ---------------------------------------------------------------- fused column goutg90K + pairTransition (goutTrans90K)
// Eliminates the full bf16 pair write + read between column triangle attention and pair transition (128 ch, hidden 512):
//   Phase 1: ping-pong 2*sP (64 KB), sX gathered (32 KB), resident Wout (32 KB) + Wg (32 KB); register-gated mmaRS -> updates sP
//   Phase 2: quad-lane LN2 straight from updated pair registers into af[8][4] -> mmaRS64 against 4-slot W1/W2 ring (64 KB) -> TMA store sP.
//   0 spills, 168 regs, SMEM 231,560 <= 232,448. RELU=false: AF3 SwiGLU; RELU=true: AF2 ReLU + biases.
struct FuseTrans {
  bool want = false, active = false, relu = false;
  size_t doneRows = 0;
  const float *gmT = nullptr, *btT = nullptr, *b1 = nullptr, *b2 = nullptr;
  const half *W1 = nullptr, *W2 = nullptr;
};
inline LF_TLS FuseTrans FUSE_TRANS;

struct LayT {
  static constexpr int NCWG = 2, NTHR = (1 + NCWG) * 128, HTILE = 16384, NSLOT = 4;
  static constexpr int X_O = 0, P_O = NCWG * HTILE, WOUT_O = P_O + 2 * NCWG * HTILE, WG_O = WOUT_O + 32768;
  static constexpr int WR_O = WG_O + 32768, F_O = WR_O + NSLOT * 16384, BAR_O = F_O + 4 * C * 4;
  static constexpr int SMEM = BAR_O + (2 + 4 + 2 * NSLOT + 1) * 8 + 16;
  static_assert(SMEM <= 232448, "goutTrans90K shared memory");
};
struct ParamsT {
  CUtensorMap mx, mp, mw, mwg, m1, m2;
  const float *ob, *qb, *gmG, *btG, *gmT, *btT, *b1, *b2;
  int n, a0, tilesRow, tiles, pairs;
  float eps;
  bool tr;
};

#if LF_GIN90
template <int OFFB>
TR90_DEVI void mmaRS64(float (&d)[32], const uint32_t (&a)[4], uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 lb;\n.reg .b64 db;\nadd.u32 lb, %36, %38;\nmov.b64 db, {lb, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, db, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo), "r"(bhi), "n"(OFFB >> 4));
}
TR90_DEVI void chainRS64(float (&acc)[32], const uint32_t (&af)[8][4], uint64_t db) {
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaRS64<0>(acc, af[0], blo, bhi);         mmaRS64<32>(acc, af[1], blo, bhi);
  mmaRS64<64>(acc, af[2], blo, bhi);        mmaRS64<96>(acc, af[3], blo, bhi);
  mmaRS64<8192>(acc, af[4], blo, bhi);      mmaRS64<8192 + 32>(acc, af[5], blo, bhi);
  mmaRS64<8192 + 64>(acc, af[6], blo, bhi); mmaRS64<8192 + 96>(acc, af[7], blo, bhi);
}
#endif

template <bool RELU>
__global__ void __launch_bounds__(LayT::NTHR, 1) goutTrans90K(const __grid_constant__ ParamsT p) {
#if LF_GIN90
  using namespace tr90;
  using L = LayT;
  constexpr int NHC = tr90::I / tr90::BH, PER = RELU ? 2 : 3;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem + L::X_O;
  uint8_t* sP = smem + L::P_O;
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg = smem + L::WG_O;
  uint8_t* sW = smem + L::WR_O;
  float* sGmG = reinterpret_cast<float*>(smem + L::F_O);
  float* sBtG = sGmG + gout90::C;
  float* sGmT = sBtG + gout90::C;
  float* sBtT = sGmT + gout90::C;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *xFull = bars, *xEmpty = bars + 1;
  uint64_t *pFull = bars + 2, *pEmpty = bars + 4;
  uint64_t *wFull = bars + 6, *wEmpty = bars + 6 + L::NSLOT;
  uint64_t *wRes = bars + 6 + 2 * L::NSLOT;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int stride = (int)gridDim.x, first = (int)blockIdx.x;
  const int nIter = first < p.pairs ? (p.pairs - first + stride - 1) / stride : 0;

  for (int i = tid; i < gout90::C; i += L::NTHR) {
    sGmG[i] = p.gmG[i]; sBtG[i] = p.btG[i]; sGmT[i] = p.gmT[i]; sBtT[i] = p.btT[i];
  }
  if (tid == 0) {
    barInit(xFull, 1); barInit(xEmpty, 4 * L::NCWG);
    for (int s = 0; s < 2; ++s) { barInit(pFull + s, 1); barInit(pEmpty + s, L::NCWG); }
    for (int s = 0; s < L::NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * L::NCWG); }
    barInit(wRes, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wRes, 65536);
    tma3(su(sWout), &p.mw, wRes, 0, 0); tma3(su(sWout) + 16384, &p.mw, wRes, 64, 0);
    tma3(su(sWg), &p.mwg, wRes, 0, 384); tma3(su(sWg) + 16384, &p.mwg, wRes, 64, 384);
  }
  __syncthreads();

  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int ps = it & 1;
        if (it >= 2) barWait(pEmpty + ps, ((it - 2) >> 1) & 1);
        const int pr = first + it * stride;
        barExpect(pFull + ps, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
          const uint32_t dst = su(sP) + (uint32_t)((ps * L::NCWG + c) * L::HTILE);
#pragma unroll
          for (int sl = 0; sl < 2; ++sl)
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                         :: "r"(dst + sl * 8192), "l"(&p.mp), "r"(su(pFull + ps)), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
        }
      }
    } else if (warp == 1 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) barWait(xEmpty, (it - 1) & 1);
        const int pr = first + it * stride;
        barExpect(xFull, L::NCWG * L::HTILE);
#pragma unroll
        for (int c = 0; c < L::NCWG; ++c) {
          const int t = min(2 * pr + c, p.tiles - 1);
          const int ar = t / p.tilesRow, b0 = (t % p.tilesRow) * 64;
          const uint32_t dst = su(sX) + (uint32_t)(c * L::HTILE);
          tma3(dst, &p.mx, xFull, 0, ar * p.n + b0);
          tma3(dst + 8192, &p.mx, xFull, 64, ar * p.n + b0);
        }
      }
    } else if (warp == 2 && lane == 0) {
      const uint32_t total = (uint32_t)nIter * NHC * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % L::NSLOT; const uint32_t u = w / L::NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        const int j = (w / PER) % NHC, h = w % PER;
        barExpect(wFull + s, 16384);
        const uint32_t dst = su(sW) + s * 16384;
        if (h < PER - 1) {
          tma3(dst, &p.m1, wFull + s, 0, h * tr90::I + tr90::BH * j);
          tma3(dst + 8192, &p.m1, wFull + s, 64, h * tr90::I + tr90::BH * j);
        } else {
          tma3(dst, &p.m2, wFull + s, tr90::BH * j, 0);
        }
      }
    }
    __syncwarp();
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t rl = 16 * wiw + g;
  uint8_t* sXw = sX + cw * L::HTILE;
  const uint64_t dw = desc(su(sWout)), dwg = desc(su(sWg));
  const uint32_t sWu = su(sW);
  const bool elect = wiw == 0 && lane == 0;

  barWait(wRes, 0);
  uint32_t w = 0;
  for (int it = 0; it < nIter; ++it) {
    const int ps = it & 1, pr = first + it * stride, tIdx = 2 * pr + cw;
    const bool valid = tIdx < p.tiles;
    const int tUse = valid ? tIdx : (p.tiles - 1);
    const int ar = tUse / p.tilesRow, b0 = (tUse % p.tilesRow) * 64;
    uint8_t* sPw = sP + (ps * L::NCWG + cw) * L::HTILE;

    barWait(pFull + ps, (it >> 1) & 1);
    if (it > 0 && elect) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      barArrive(pEmpty + (ps ^ 1));
    }

    // ---- Phase 1a: LN(pair) -> gate = LN(pair) @ Wg
    uint32_t af[8][4];
    {
      uint32_t x0[16], x1[16];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += bflo(x0[nb]) + bfhi(x0[nb]); s1 += bflo(x1[nb]) + bfhi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(x0[nb]) - m0, b = bfhi(x0[nb]) - m0, c = bflo(x1[nb]) - m1, d = bfhi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }
    float acc[64];
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dwg, hi = (uint32_t)(dwg >> 32);
      mmaRS<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // ---- Phase 1b: gate sX into af[8][4], release xEmpty immediately, mmaRS with Wout
    barWait(xFull, it & 1);
    auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 qb = p.qb ? __ldg(reinterpret_cast<const float2*>(p.qb + 384 + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sXw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(r0));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(r0 + 8 * 128 / 4));
      af[nb >> 1][(nb & 1) * 2] = packH(a.x * sg(acc[4 * nb] + qb.x), a.y * sg(acc[4 * nb + 1] + qb.y));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(acc[4 * nb + 2] + qb.x), b.y * sg(acc[4 * nb + 3] + qb.y));
    }
    __syncwarp();
    if (lane == 0) barArrive(xEmpty);
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    {
      const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
      mmaRS<0>(acc, af[0], lo, hi); mmaRS<32>(acc, af[1], lo, hi); mmaRS<64>(acc, af[2], lo, hi); mmaRS<96>(acc, af[3], lo, hi);
      mmaRS<16384>(acc, af[4], lo, hi); mmaRS<16384 + 32>(acc, af[5], lo, hi); mmaRS<16384 + 64>(acc, af[6], lo, hi); mmaRS<16384 + 96>(acc, af[7], lo, hi);
    }
    wgCommit();
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);

    // ---- Fused residual into sP + quad-lane LN2 straight into af[8][4] registers (zero sX writes, zero barSync!)
    {
      uint32_t y0[16], y1[16];
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 b = p.ob ? __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q)) : make_float2(0.f, 0.f);
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        const uint32_t v0 = packB(bflo(x0) + (acc[4 * nb] + b.x), bfhi(x0) + (acc[4 * nb + 1] + b.y));
        const uint32_t v1 = packB(bflo(x1) + (acc[4 * nb + 2] + b.x), bfhi(x1) + (acc[4 * nb + 3] + b.y));
        *r0 = v0; *r1 = v1;
        y0[nb] = v0; y1[nb] = v1;
        s0 += bflo(v0) + bfhi(v0); s1 += bflo(v1) + bfhi(v1);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / gout90::C), m1 = s1 * (1.f / gout90::C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = bflo(y0[nb]) - m0, b = bfhi(y0[nb]) - m0, c = bflo(y1[nb]) - m1, d = bfhi(y1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / gout90::C) + p.eps), i1 = rsqrtf(v1 * (1.f / gout90::C) + p.eps);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = *reinterpret_cast<const float2*>(sGmT + 8 * nb + 2 * q), bt = *reinterpret_cast<const float2*>(sBtT + 8 * nb + 2 * q);
        af[nb >> 1][(nb & 1) * 2] = packH(fmaf((bflo(y0[nb]) - m0) * i0, gm.x, bt.x), fmaf((bfhi(y0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((bflo(y1[nb]) - m1) * i1, gm.x, bt.x), fmaf((bfhi(y1[nb]) - m1) * i1, gm.y, bt.y));
      }
    }

    // ---- Phase 2: pairTransition off register A (af[8][4])
    float a[32], b[32];
#pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    if constexpr (RELU) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT;
#pragma unroll
        for (int e = 0; e < 32; ++e) a[e] = 0.f;
        fenceF(a);
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        wgWait0();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c0 + 2 * q));
          const float2 u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + tr90::BH * j + 8 * c1 + 2 * q));
          hf[s][0] = packH(fmaxf(a[4 * c0 + 0] + u0.x, 0.f), fmaxf(a[4 * c0 + 1] + u0.y, 0.f));
          hf[s][1] = packH(fmaxf(a[4 * c0 + 2] + u0.x, 0.f), fmaxf(a[4 * c0 + 3] + u0.y, 0.f));
          hf[s][2] = packH(fmaxf(a[4 * c1 + 0] + u1.x, 0.f), fmaxf(a[4 * c1 + 1] + u1.y, 0.f));
          hf[s][3] = packH(fmaxf(a[4 * c1 + 2] + u1.x, 0.f), fmaxf(a[4 * c1 + 3] + u1.y, 0.f));
        }
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s2 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          mmaRS<0>(acc, hf[0], lo, hi); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 3) {
        const int s1 = w % L::NSLOT, s2 = (w + 1) % L::NSLOT, s3 = (w + 2) % L::NSLOT;
#pragma unroll
        for (int e = 0; e < 32; ++e) { a[e] = 0.f; b[e] = 0.f; }
        fenceF(a); fenceF(b);
        barWait(wFull + s1, (w / L::NSLOT) & 1);
        wgFence();
        chainRS64(a, af, desc(sWu + s1 * 16384));
        wgCommit();
        barWait(wFull + s2, ((w + 1) / L::NSLOT) & 1);
        wgFence();
        chainRS64(b, af, desc(sWu + s2 * 16384));
        wgCommit();
        wgWait1();
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % L::NSLOT); }
        float sl[32];
#pragma unroll
        for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
        wgWait0();
        fenceF(b);
        __syncwarp();
        if (lane == 0) barArrive(wEmpty + s2);
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          hf[s][0] = packH(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
          hf[s][1] = packH(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
          hf[s][2] = packH(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
          hf[s][3] = packH(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
        }
        barWait(wFull + s3, ((w + 2) / L::NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s3 * 16384);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          mmaRS<0>(acc, hf[0], lo, hi); mmaRS<32>(acc, hf[1], lo, hi); mmaRS<64>(acc, hf[2], lo, hi); mmaRS<96>(acc, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % L::NSLOT);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sPw + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      float2 b2 = make_float2(0.f, 0.f);
      if constexpr (RELU) b2 = __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * q));
      *r0 = packB(bflo(x0) + (acc[4 * nb] + b2.x), bfhi(x0) + (acc[4 * nb + 1] + b2.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + b2.x), bfhi(x1) + (acc[4 * nb + 3] + b2.y));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (elect && valid) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sPw) + sl * 8192), "r"(64 * sl), "r"(p.tr ? p.a0 + ar : b0), "r"(p.tr ? b0 : p.a0 + ar) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (elect) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#else
  if (threadIdx.x == 0) __trap();
#endif
}

inline bool runGateTrans(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool enabled = !getenv("AF3_FUSE_GOUT_TRANS") || atoi(getenv("AF3_FUSE_GOUT_TRANS")) != 0;
  if (!enabled) return false;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const int tilesRow = (n + 63) / 64, tiles = (int)(rows / n) * tilesRow, pairs = (tiles + 1) / 2;
  if (q0 == 0) {
    const size_t chunkR = rows / n, remR = (size_t)n % chunkR;
    if (remR != 0 && (remR < 64 || remR * (size_t)n < (size_t)h90Min() * h90Min())) return false;
    const int fullPairs = (n * tilesRow + 1) / 2;
    const int transTiles = (int)(((size_t)n * n + tr90::BM - 1) / tr90::BM);
    const int fWaves = (fullPairs + sms - 1) / sms, tWaves = (transTiles + sms - 1) / sms;
    // SM-count-aware wave ratio: only fuse when 2D column-tile padding doesn't push us into >10% more waves than linear trans90
    if (fWaves * 100 > tWaves * 110) return false;
    FUSE_TRANS.active = true;
  } else if (!FUSE_TRANS.active) return false;
  const fl90::GateOut& go = fl90::GATE_OUT;
  const FuseTrans& ft = FUSE_TRANS;
  ParamsT p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(go.Wq, C, gin90::NQ), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                     { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const int n1 = ft.relu ? tr90::I : 2 * tr90::I;
  p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W1, C, n1), { (uint64_t)C, (uint64_t)n1, 1 },
                    { (uint64_t)C * 2, (uint64_t)n1 * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(ft.W2, tr90::I, C), { (uint64_t)tr90::I, (uint64_t)C, 1 },
                    { (uint64_t)tr90::I * 2, (uint64_t)C * tr90::I * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.qb = go.qb; p.gmG = go.gamma; p.btG = go.beta;
  p.gmT = ft.gmT; p.btT = ft.btT; p.b1 = ft.b1; p.b2 = ft.b2;
  p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = tilesRow; p.tiles = tiles; p.pairs = pairs; p.eps = 1e-5f; p.tr = tr;
  auto launch = [&](auto kern, bool& attr) {
    if (!attr) { smemAttrNamed(kern, (size_t)LayT::SMEM, "gout90::goutTrans90K"); attr = true; }
    kern<<<(unsigned)std::min(pairs, sms), LayT::NTHR, LayT::SMEM, STREAM>>>(p);
  };
  static LF_TLS bool attrS = false, attrR = false;
  if (ft.relu) launch(goutTrans90K<true>, attrR); else launch(goutTrans90K<false>, attrS);
  FUSE_TRANS.doneRows += rows;
  return true;
}

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, whole grid rows of at least 64 positions, enough of
// them to fill the persistent blocks. (A tile's positions past the row's end are the next row's in `gathered` and outside the pair's
// map: computed, never stored.)
inline bool run(bool pair16, const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || n < 64 || q0 % n || rows % n || rows < (size_t)h90Min() * h90Min()) return false;
  if (fl90::GATE_OUT.att) {            // (the gathered rows came ungated: the gate is made here)
    if (FUSE_TRANS.want && runGateTrans(gathered, Wout, ob, pair, n, q0, rows, tr)) {
      fl90::GATE_OUT.out = true;
      return true;
    }
    runGate<3, 5>(gathered, Wout, ob, pair, n, q0, rows, tr);
    fl90::GATE_OUT.out = true;
    return true;
  }
  Params p;
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gathered, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                    tr ? std::array<uint32_t, 3>{ 64, 1, 64 } : std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ob = ob; p.n = n; p.a0 = (int)(q0 / n); p.tilesRow = (n + 63) / 64; p.tiles = (int)(rows / n) * p.tilesRow; p.tr = tr;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(gout90K, (size_t)SMEM, "gout90::gout90K"); attr = true; }
  gout90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, STREAM>>>(p);
  return true;
}
}  // namespace gout90
