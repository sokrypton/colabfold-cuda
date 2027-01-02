// tout90.cuh - the triangle multiplication's output kernel on Hopper (sm_90a), triangleOutK's contract (fused256.cuh) at 128 channels
// for a bf16 product, an f16 gate and a bf16 pair: pair[(i, j)] += (LN_c(prod[:, i Lp + j]) Wout) * sigmoid(t2[i Lp + j]).
// Persistent blocks of R warpgroups, each streaming 64-position tiles of one pair row through stages of its own: the product tile
// (channel-major, a 3-d box), the gate tile and the pair tile it updates, all by TMA; the product goes into registers by
// ldmatrix.trans as the A fragments, the centre norm is taken there (a row's 128 channels lie in a quad), eight m64n128k16
// products against the resident weight, the gate and the residual formed in the pair tile and stored by TMA.
// (The form is ESMFold2's triOut90K, ef2/src/pair90.cuh, at this model's width and with the gate read rather than recomputed.)
#pragma once
#include "h90_api.h"
#include "kshard.h"
#ifndef LF_QK_BALANCE
#define LF_QK_BALANCE 0
#endif
// Share the unpacked, edge-capable form with full rows. Packed rows stay specialised.
// 2: share only K136 with 8-bit inputs or 32-bit sums. Keep the plain and 16-bit-sum schedules.
#ifndef LF_TOUTGIN_EDGE
#define LF_TOUTGIN_EDGE 2
#endif
// Also share the packed and unpacked layouts of the ordinary two-warpgroup forms.
#ifndef LF_TOUTGIN_PACK
#define LF_TOUTGIN_PACK 0
#endif
#ifndef LF_TOUTGIN16_NOEDGE
#define LF_TOUTGIN16_NOEDGE 1
#endif
#ifndef LF_AF2_TT16_HACC
#define LF_AF2_TT16_HACC 0
#endif
#ifndef LF_AF2_TOUT_TIN8_E8
#define LF_AF2_TOUT_TIN8_E8 1
#endif
#include "tu_common.cuh"
#include "trim16.h"
#include "q16bytes.h"
#if LF_Q16_ROW_HI
#include <cstring>
#endif
#if defined(LF_TOUT90_AF2)
#include "tout90_af2.h"
#else
// A global --define in a joint build must not change the af3 parameter or shared-memory layout.
#undef LF_AF2_TIN_PROD8
#define LF_AF2_TIN_PROD8 0
#endif
#include "flash90_vscale.cuh"
#include "seer_meta.cuh"
#if !defined(LF_TOUT90_TU)
#include "gin90.cuh"
#endif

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

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
template <int R, int NST>
__global__ void __launch_bounds__(R * 128, 1) tout90K(const __grid_constant__ Params p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  using LY = Lay<R, NST>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sW = smem + LY::W_O;
  float* sG = reinterpret_cast<float*>(smem + LY::GB_O);
  float* sB = sG + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < tout90::C; i += LY::NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mprod), "l"(&p.mt2), "l"(&p.mp), "l"(&p.mw));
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
    mmaRS0<0>(acc, fa[0], wlo, whi); mmaRS<32>(acc, fa[1], wlo, whi); mmaRS<64>(acc, fa[2], wlo, whi); mmaRS<96>(acc, fa[3], wlo, whi);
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
#else
;
#endif
#else
LF_H90_LAUNCH(void tu_launchTout(int R, int NST, const Params& p, int sms, cudaStream_t stream));
#endif

#if !defined(LF_TOUT90_TU)
// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, at least 64 positions a row, no output bias, enough
// tiles to fill the persistent blocks
template <int R = 2, int NST = 2>
bool run(bool pair16, const __nv_bfloat16* prod, const float* sc, const float* of, const half* Wout, const half* t2, float* pair, int L, int Lp,
                const float* ob = nullptr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  using LY = Lay<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  Params p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mt2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, plane, 1 }, { (uint64_t)C * 2, plane * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = sc; p.beta = of; p.ob = ob; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  tu_launchTout(R, NST, p, sms, STREAM);
#else
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((tout90K<R, NST>), (size_t)LY::SMEM, "tout90::tout90K"); attr = true; }
  tout90K<R, NST><<<(unsigned)std::min((p.tiles + R - 1) / R, sms), LY::NTHR, LY::SMEM, STREAM>>>(p);
#endif
  return true;
}
#if defined(LF_HOST_UNIT)
#if LF_BODY_T
template bool run<2, 2>(bool, const __nv_bfloat16*, const float*, const float*, const half*, const half*, float*, int, int, const float*);
#else
extern template bool run<2, 2>(bool, const __nv_bfloat16*, const float*, const float*, const half*, const half*, float*, int, int, const float*);
#endif
#endif
#endif

// ---- gated output kernel: computes sigmoid(LN_in(pair) Wg + gb) from the pair tile already loaded for the residual,
// eliminating tin90's t2 write & read (134 MB/call at 512 tokens, 536 MB/call at 1,024). Each of R warpgroups streams
// 64-position tiles through NST private 32 KB stages (prod 16 KB + pair 16 KB); Wout (32 KB) and Wg (32 KB) stay resident.
constexpr int STGG = 32768;
template <int R, int NST> struct LayG {
  static constexpr int WO_O = R * NST * STGG, WG_O = WO_O + 32768, F_O = WG_O + 32768;
  static constexpr int BAR_O = F_O + 4 * C * 4, SMEM = BAR_O + (R * NST + 1) * 8, NTHR = R * 128;
};
static_assert(LayG<2, 2>::SMEM <= 232448, "toutg90 shared memory");

#if !defined(LF_TOUT90_TU)
// LN(x) W = n(x) (diag(g) W) + (b W): a LayerNorm's scale folded into the weight after it, its offset into a bias (f32), so
// the kernel normalises with one FMA an element and no scale/offset loads. (AF3_TOUT_FOLD=0: the scale and offset in the kernel)
__global__ void foldLnK(const half* __restrict__ w, const float* __restrict__ g, const float* __restrict__ b, const float* __restrict__ bias0,
                        half* __restrict__ t, float* __restrict__ bias, int dropBits = 0)
#if LF_OWN(0)
{
  const int n = blockIdx.x, k = threadIdx.x;                         // a block an output column, a thread an input channel
  const float wk = __half2float(w[(size_t)k * C + n]);
  t[(size_t)n * C + k] = ptc::roundF16Drop(__float2half_rn(g[k] * wk), dropBits);                  // K-major: [n][k]
  float v = b[k] * wk;
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  __shared__ float part[C / 32];
  if ((k & 31) == 0) part[k >> 5] = v;
  __syncthreads();
  if (k == 0) bias[n] = part[0] + part[1] + part[2] + part[3] + (bias0 ? bias0[n] : 0.f);
}
#else
;
#endif
struct Folded { const half* w; const float* bias; };
// made once a (weight, scale) pair and forgotten with the other derived weights (the weights are the model's, never a job's)
inline Folded foldLn(const half* w, const float* g, const float* b, const float* bias0) {
  struct Key { const half* w; const float* g; const float* b; const float* z; int drop; bool operator<(const Key& o) const {
    return std::tie(w, g, b, z, drop) < std::tie(o.w, o.g, o.b, o.z, o.drop); } };
  static LF_TLS std::map<Key, std::pair<half*, float*>> made;       // (one allocation a pair: the weight, then its bias)
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second.first, STREAM)); made.clear(); });
    hooked = true;
  }
  const int drop = ptc::f16WeightDropBits(2);
  const Key key{ w, g, b, bias0, drop };
  auto it = made.find(key);
  if (it != made.end()) return { it->second.first, it->second.second };
  half* t;
  CK(keptMalloc(&t, (size_t)C * C * 2 + (size_t)C * 4));
  float* bias = reinterpret_cast<float*>(t + C * C);
  // (outside a capture on the fold's stream, else on a stream of its own, waited for: ptc::kMajor's rule)
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) { foldLnK<<<C, C, 0, STREAM>>>(w, g, b, bias0, t, bias, drop); pdlMarkPack(); }
  else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    foldLnK<<<C, C, 0, side>>>(w, g, b, bias0, t, bias, drop);
    CK(cudaStreamSynchronize(side));
  }
  made[key] = { t, bias };
  return { t, bias };
}
#endif

struct ParamsG {
  CUtensorMap mprod, mp, mwo, mwg;
  const float *gc, *bc, *gi, *bi, *ob, *gb;
  int L, Lp, tilesRow, tiles;
  CUtensorMap mprodT, mpT;
  int tailRows;
};

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
template <int R, int NST, bool FOLD = false>
__global__ void __launch_bounds__(R * 128, 1) toutg90K(const __grid_constant__ ParamsG p)
#if LF_OWN(0)
{
#if LF_GIN90
  using namespace tr90;
  using LY = LayG<R, NST>;
#if (!defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST) && (!defined(AF3_TOUT_RSM) || AF3_TOUT_RSM) && (!defined(AF3_TOUT_BFG) || AF3_TOUT_BFG)
  constexpr bool BFG = FOLD;     // the gate in bf16x2 and the residual one fma.rn.bf16x2 a pair (folded form only)
#else
  constexpr bool BFG = false;
#endif
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LY::WO_O;
  uint8_t* sWg = smem + LY::WG_O;
  float* sGc = reinterpret_cast<float*>(smem + LY::F_O);
  float* sBc = sGc + tout90::C; float* sGi = sBc + tout90::C; float* sBi = sGi + tout90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* wBar = full + R * NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  if constexpr (FOLD) {
    for (int i = tid; i < tout90::C; i += LY::NTHR) { sGc[i] = p.ob[i]; sGi[i] = p.gb[i]; }   // (the folded biases)
    if constexpr (BFG)                                                                         // (sBc: 0.5 x the gate's, bf16x2)
      for (int i = tid; i < tout90::C / 2; i += LY::NTHR) reinterpret_cast<uint32_t*>(sBc)[i] = packB(0.5f * p.gb[2 * i], 0.5f * p.gb[2 * i + 1]);
  } else {
    for (int i = tid; i < tout90::C; i += LY::NTHR) { sGc[i] = p.gc[i]; sBc[i] = p.bc[i]; sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; }
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n"
                 :: "l"(&p.mprod), "l"(&p.mp), "l"(&p.mwo), "l"(&p.mwg));
    if (p.tailRows) {
      asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.mprodT), "l"(&p.mpT));
    }
    for (int s = 0; s < R * NST; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 65536);
    tma3(su(sWo), &p.mwo, wBar, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBar, 64, 0);
    tma3(su(sWg), &p.mwg, wBar, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, 0);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  const int fullTiles = p.L * p.tilesRow;
  auto where = [&](int t, int& i, int& j0) {
    if (t < fullTiles) { i = t / p.tilesRow; j0 = (t % p.tilesRow) * 64; return false; }
    i = (t - fullTiles) * p.tailRows; j0 = p.tilesRow * 64; return true;
  };
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * NST + (k % NST);
    int i, j0; const bool tl = where(t, i, j0);
    const uint32_t st = su(smem) + s * STGG;
    barExpect(full + s, STGG);
    load3(st, tl ? &p.mprodT : &p.mprod, full + s, j0, i, 0);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl) load3(st + 16384 + sl * 8192, tl ? &p.mpT : &p.mp, full + s, 64 * sl, j0, i);
  };
  if (issuer) for (int k = 0; k < NST && k < nIter; ++k) issue(k);
  barWait(wBar, 0);
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * NST + (k % NST);
    int i, j0; const bool tl = where(t, i, j0);
    const uint32_t st = su(smem) + s * STGG;
    uint8_t* sP = smem + s * STGG + 16384;
    const uint32_t pswz = tl ? 0u : 7u;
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
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
        const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3);
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (FOLD) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = packH(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
          af[ks][1] = packH(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
          af[ks][2] = packH(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
          af[ks][3] = packH(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = *reinterpret_cast<const float2*>(sGi + k0), c0 = *reinterpret_cast<const float2*>(sBi + k0);
          const float2 g1 = *reinterpret_cast<const float2*>(sGi + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBi + k0 + 8);
          af[ks][0] = packH(fmaf(fmaf(bflo(af[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(af[ks][0]), rA, mArA), g0.y, c0.y));
          af[ks][1] = packH(fmaf(fmaf(bflo(af[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(af[ks][1]), rB, mBrB), g0.y, c0.y));
          af[ks][2] = packH(fmaf(fmaf(bflo(af[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(af[ks][2]), rA, mArA), g1.y, c1.y));
          af[ks][3] = packH(fmaf(fmaf(bflo(af[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(af[ks][3]), rB, mBrB), g1.y, c1.y));
        }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(af[ks][0]) + bfhi(af[ks][0])) + (bflo(af[ks][2]) + bfhi(af[ks][2]));
        sb += (bflo(af[ks][1]) + bfhi(af[ks][1])) + (bflo(af[ks][3]) + bfhi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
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
#endif
    }
    float acc[64];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    wgFence();
    mmaRS0<0>(acc, af[0], wglo, wghi); mmaRS<32>(acc, af[1], wglo, wghi); mmaRS<64>(acc, af[2], wglo, wghi); mmaRS<96>(acc, af[3], wglo, wghi);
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
                     : "r"(st + ch * 128 + ((chunk ^ (ch & pswz)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
        const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
        sa += (a0 + a1) + (a2 + a3);
        va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3);
        vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (FOLD) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = packH(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
          fa[ks][1] = packH(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
          fa[ks][2] = packH(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
          fa[ks][3] = packH(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = *reinterpret_cast<const float2*>(sGc + k0), c0 = *reinterpret_cast<const float2*>(sBc + k0);
          const float2 g1 = *reinterpret_cast<const float2*>(sGc + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBc + k0 + 8);
          fa[ks][0] = packH(fmaf(fmaf(bflo(fa[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][0]), rA, mArA), g0.y, c0.y));
          fa[ks][1] = packH(fmaf(fmaf(bflo(fa[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][1]), rB, mBrB), g0.y, c0.y));
          fa[ks][2] = packH(fmaf(fmaf(bflo(fa[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][2]), rA, mArA), g1.y, c1.y));
          fa[ks][3] = packH(fmaf(fmaf(bflo(fa[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][3]), rB, mBrB), g1.y, c1.y));
        }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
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
#endif
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    uint32_t g16[32];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      if constexpr (BFG) {                                               // (the bias joins in the sigmoid's first fma)
        g16[2 * nb] = packB(acc[4 * nb], acc[4 * nb + 1]);
        g16[2 * nb + 1] = packB(acc[4 * nb + 2], acc[4 * nb + 3]);
      } else {
        float2 bg = make_float2(0.f, 0.f);
        if constexpr (FOLD) bg = *reinterpret_cast<const float2*>(sGi + 8 * nb + 2 * q);
        else if (p.gb) bg = __ldg(reinterpret_cast<const float2*>(p.gb + 8 * nb + 2 * q));
        g16[2 * nb] = packH(acc[4 * nb] + bg.x, acc[4 * nb + 1] + bg.y);
        g16[2 * nb + 1] = packH(acc[4 * nb + 2] + bg.x, acc[4 * nb + 3] + bg.y);
      }
    }
    // 3) Wout WGMMA (overlap sigmoid(g16) in f16x2/bf16x2 while Wout runs on Tensor Cores!)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    wgFence();
    mmaRS0<0>(acc, fa[0], wolo, wohi); mmaRS<32>(acc, fa[1], wolo, wohi); mmaRS<64>(acc, fa[2], wolo, wohi); mmaRS<96>(acc, fa[3], wolo, wohi);
    mmaRS<16384>(acc, fa[4], wolo, wohi); mmaRS<16384 + 32>(acc, fa[5], wolo, wohi); mmaRS<16384 + 64>(acc, fa[6], wolo, wohi); mmaRS<16384 + 96>(acc, fa[7], wolo, wohi);
    wgCommit();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
    for (int gi = 0; gi < 32; ++gi) {
      uint32_t h, t;
      if constexpr (BFG) {                                               // sigmoid(v + b) = 0.5 tanh(0.5 v + 0.5 b) + 0.5, bf16x2
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x3F003F00u), "r"(reinterpret_cast<const uint32_t*>(sBc)[4 * (gi >> 1) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x3F003F00u));
      } else {
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x38003800u));
      }
    }
#endif
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    // 4) residual in sP, then TMA store
#if (!defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST) && (!defined(AF3_TOUT_RSM) || AF3_TOUT_RSM)
#pragma unroll
    for (int np = 0; np < 8; ++np) {
      const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * np + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
      const uint32_t addr = su(sP) + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
      uint32_t x[4], y[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(addr) : "memory");
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int nb = 2 * np + h;
        if constexpr (BFG) {                                             // x + bf16(acc + bo) g: one bf16x2 fma a pair
          const float2 bo = *reinterpret_cast<const float2*>(sGc + 8 * nb + 2 * q);
          const uint32_t u0 = packB(acc[4 * nb] + bo.x, acc[4 * nb + 1] + bo.y), u1 = packB(acc[4 * nb + 2] + bo.x, acc[4 * nb + 3] + bo.y);
          asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h]) : "r"(u0), "r"(g16[2 * nb]), "r"(x[2 * h]));
          asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(y[2 * h + 1]) : "r"(u1), "r"(g16[2 * nb + 1]), "r"(x[2 * h + 1]));
          continue;
        }
        const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb]));
        const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb + 1]));
        float2 bo = make_float2(0.f, 0.f);
        if constexpr (FOLD) bo = *reinterpret_cast<const float2*>(sGc + 8 * nb + 2 * q);
        else if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
        y[2 * h] = packB(fmaf(acc[4 * nb] + bo.x, ga.x, bflo(x[2 * h])), fmaf(acc[4 * nb + 1] + bo.y, ga.y, bfhi(x[2 * h])));
        y[2 * h + 1] = packB(fmaf(acc[4 * nb + 2] + bo.x, gb.x, bflo(x[2 * h + 1])), fmaf(acc[4 * nb + 3] + bo.y, gb.y, bfhi(x[2 * h + 1])));
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(addr), "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
    }
#else
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t off = (uint32_t)(nb >> 3) * 8192u + swz(rl, (uint32_t)((nb & 7) * 16)) + 4u * q;
      uint32_t* r0 = reinterpret_cast<uint32_t*>(sP + off);
      uint32_t* r1 = r0 + 8 * 128 / 4;
      const uint32_t x0 = *r0, x1 = *r1;
      const float2 ga = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb]));
      const float2 gb = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb + 1]));
      float2 bo = make_float2(0.f, 0.f);
      if constexpr (FOLD) bo = *reinterpret_cast<const float2*>(sGc + 8 * nb + 2 * q);
      else if (p.ob) bo = __ldg(reinterpret_cast<const float2*>(p.ob + 8 * nb + 2 * q));
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      *r0 = packB(fmaf(acc[4 * nb] + bo.x, ga.x, bflo(x0)), fmaf(acc[4 * nb + 1] + bo.y, ga.y, bfhi(x0)));
      *r1 = packB(fmaf(acc[4 * nb + 2] + bo.x, gb.x, bflo(x1)), fmaf(acc[4 * nb + 3] + bo.y, gb.y, bfhi(x1)));
#else
      *r0 = packB(bflo(x0) + (acc[4 * nb] + bo.x) * sg(ga.x), bfhi(x0) + (acc[4 * nb + 1] + bo.y) * sg(ga.y));
      *r1 = packB(bflo(x1) + (acc[4 * nb + 2] + bo.x) * sg(gb.x), bfhi(x1) + (acc[4 * nb + 3] + bo.y) * sg(gb.y));
#endif
    }
#endif
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(tl ? &p.mpT : &p.mp), "r"(su(sP) + sl * 8192), "r"(64 * sl), "r"(j0), "r"(i) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (k + NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issue(k + NST);
      }
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
#else
;
#endif
#else
LF_H90_LAUNCH(void tu_launchToutG(int R, int NST, bool fold, const ParamsG& p, int sms, cudaStream_t stream, bool usePdl));
#endif

#if !defined(LF_TOUT90_TU)
template <int R = 2, int NST = 2>
inline bool runGated(bool pair16, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                     const half* Wout, const half* Wg, float* pair, int L, int Lp, const float* ob = nullptr, const float* gb = nullptr,
                     bool prodE8 = false, float* prodScalePtr = nullptr);
#endif

// ---- fused toutg90K(in) + gin90K(row) (128-ch pairformer, 8-bit K8+Q8 & 16-bit --no-fp8):
// computes pair_new = pair + (LN_c(prod) Wo) * sigmoid(LN_in(pair) Wg), stores pair_new via TMA,
// then LayerNorms rounded bf16 pair_new directly in registers (exact mmaRS A-fragment layout, zero SMEM sX),
// runs Wq, Wk, Wv (m64n128k16 RS) and 4-head Wb (m64n8k16 RS, 2 KB resident), stages Q/K/V in the dead
// sProd buffer (16 KB/WG), and hides next-tile sP/sProd TMA loads behind Wk/Wv/Wb and LN_in+Wg.
// Packs 4x16 right-edge tiles when 1 <= L % 64 <= 16 (261, 522, 783, ...).
struct FuseGin {
  bool want = false, done = false, k8 = false, q8 = false, q16Pre = false;
  const float *g_gin = nullptr, *b_gin = nullptr;
  const half *Wq = nullptr, *Wb = nullptr;
  half *out = nullptr, *bias = nullptr;
  int heads = 0, stride = 0;
  float qs = 0.f;
  float vScale = 1.f;
#if LF_FL_SP_SEER != 0
  bool sparseOk = false;
#endif
};
inline LF_TLS FuseGin FUSE_GIN;

struct LayTG {
  static constexpr int R = 2, STG = 32768;          // per WG: 16 KB sProd/sY + 16 KB sP
  static constexpr int WO_O = R * STG;              // 65,536
  static constexpr int WG_O = WO_O + 32768;         // 98,304
  static constexpr int WQKV_O = WG_O + 32768;       // 131,072 (96 KB = 2 k-chunks x 3 x 16 KB)
  static constexpr int WB_O = WQKV_O + 98304;       // 229,376 (2 KB = 2 k-chunks x 1 KB, m64n8k16)
  static constexpr int BAR_O = WB_O + 2048;         // 231,424
  static constexpr int FB_O = BAR_O + 64;           // folded biases: output f32 [128] + gate 0.5*bias f16x2 [64]
  static constexpr int SMEM = FB_O + 768;           // 232,256 <= 232,448
  static constexpr int NTHR = R * 128;
};
static_assert(LayTG::SMEM <= 232448, "toutGin90 shared memory");

struct LayTGE8 {
  static constexpr int R = 2;
  static constexpr int SY_O = 0;                    // 32,768 (R * 16 KB sProd/sY)
  static constexpr int SP_O = 32768;                // 65,536 (R * 2 * 16 KB double-buffered sP)
  static constexpr int WO_O = 98304;                // 16,384 (resident e4m3 Wout)
  static constexpr int WG_O = 114688;               // 16,384 (resident e4m3 Wg)
  static constexpr int WQKV_O = 131072;             // matches LayTG::WQKV_O for LayTG136
  static constexpr int WB_O = 229376;               // matches LayTG::WB_O
  static constexpr int BAR_O = 231424;              // matches LayTG::BAR_O (9 * 8 = 72 <= 80 B)
  static constexpr int FB_O = BAR_O + 80;           // 231,504
  static constexpr int SMEM = FB_O + 768;           // 232,272 <= 232,448
  static constexpr int NTHR = R * 128;
};
static_assert(LayTGE8::WQKV_O == LayTG::WQKV_O && LayTGE8::BAR_O == LayTG::BAR_O && LayTGE8::SMEM <= 232448, "toutGin90 GO_E8 shared memory");

struct LayTGQ8 {
  static constexpr int R = 2;
  static constexpr int SY_O   = 0;                  // 65,536 (R * 2 * 16 KB double-buffered sProd/sY)
  static constexpr int SP_O   = 65536;              // 65,536 (R * 2 * 16 KB double-buffered sP)
  static constexpr int WO_O   = 131072;             // 16,384 (resident e4m3 Wout)
  static constexpr int WG_O   = 147456;             // 16,384 (resident e4m3 Wg)
  static constexpr int WQKV_O = 163840;             // 16,384 (resident e4m3 Wq)
  static constexpr int WQ_O   = 163840;
  static constexpr int WV_O   = 180224;             // 16,384 (resident e4m3 Wv)
  static constexpr int WK_O   = 196608;             // 17,408 (resident e4m3 Wk 16 KB + Wb 1 KB)
  static constexpr int WB_O   = 214016;             // unused (Wb folded into sWk)
  static constexpr int BAR_O    = 214016;             // 11 * 8 = 88 <= 128 B
  static constexpr int FB_O     = BAR_O + 128;        // 214,144
  static constexpr int QKV_SB_O = FB_O + 768;         // 214,912 (3 * 64 * 16 = 3,072 B interleaved float4{sc0,sc1,bi0,bi1})
#if LF_AF2_TIN_PROD8
  static constexpr int ROW_M_O  = QKV_SB_O + 3072;    // 217,984 (64 quads * 8 B float2{rmA,rmB} = 512 B)
  static constexpr int WB_SB_O  = ROW_M_O + 512;      // 218,496 (4 * 8 B float2{wbSc,wbBi} = 32 B)
  static constexpr int PEPS_O   = WB_SB_O + 32;       // 218,528 (4 B prodEps, padded to 16 B)
  static constexpr int GO8_SP_O = PEPS_O;             // unused for R=2
  static constexpr int SMEM     = PEPS_O + 16;        // 218,544 <= 232,448
#else
  static constexpr int SMEM     = QKV_SB_O + 3072;    // 217,984 <= 232,448
#endif
  static constexpr int NTHR     = R * 128;
};
static_assert(LayTGQ8::SMEM <= 232448, "toutGin90 QKV_E8 shared memory");

struct LayTGQ8R3 {
  static constexpr int R = 3;
  static constexpr int SPROD_O  = 0;                // 24,576 (3 * 8 KB dedicated PROD_E8 sProd)
  static constexpr int SY_O     = 24576;            // 49,152 (3 * 16 KB dedicated sY for Q/K/V staging)
  static constexpr int SP_O     = 73728;            // 49,152 (3 * 16 KB sP)
  static constexpr int WO_O     = 122880;           // 16,384 (resident e4m3 Wout)
  static constexpr int WG_O     = 139264;           // 16,384 (resident e4m3 Wg)
  static constexpr int WQKV_O   = 155648;           // 16,384 (resident e4m3 Wq)
  static constexpr int WQ_O     = 155648;
  static constexpr int WV_O     = 172032;           // 16,384 (resident e4m3 Wv)
  static constexpr int WK_O     = 188416;           // 17,408 (resident e4m3 Wk 16 KB + Wb 1 KB)
  static constexpr int WB_O     = 205824;           // unused (Wb folded into sWk)
  static constexpr int BAR_O    = 205824;           // (3 + 3 + 3) * 8 = 72 <= 128 B
  static constexpr int FB_O     = BAR_O + 128;      // 205,952
  static constexpr int QKV_SB_O = FB_O + 768;       // 206,720 (3 * 64 * 16 = 3,072 B)
#if LF_AF2_TIN_PROD8
  static constexpr int ROW_M_O  = QKV_SB_O + 3072;  // 209,792 (96 quads * 8 B float2{rmA,rmB} = 768 B)
  static constexpr int WB_SB_O  = ROW_M_O + 768;    // 210,560 (4 * 8 B float2{wbSc,wbBi} = 32 B)
  static constexpr int PEPS_O   = WB_SB_O + 32;     // 210,592 (4 B prodEps, padded to 16 B)
  static constexpr int GO8_SP_O = PEPS_O + 16;      // 210,608 (384 * 32 B = 12,288 B spill for R=3 go8[2..3])
  static constexpr int SMEM     = GO8_SP_O + 12288; // 222,896 <= 232,448
#else
  static constexpr int SMEM     = QKV_SB_O + 3072;  // 209,792 <= 232,448
#endif
  static constexpr int NTHR     = R * 128;
};
static_assert(LayTGQ8R3::SMEM <= 232448, "toutGin90 QKV_E8 R=3 shared memory");

struct LayTG136 {
  static constexpr int WQ_O = LayTG::WQKV_O;        // 131,072 (32 KB)
  static constexpr int WV_O = WQ_O + 32768;         // 163,840 (32 KB)
  static constexpr int WK_O = WV_O + 32768;         // 196,608 (2 * 17,408 = 34,816 B -> 231,424 = LayTG::BAR_O)
  static constexpr int WK_SL = 17408;               // 136 * 128 B per K-slice
};
static_assert(LayTG136::WK_O + 2 * LayTG136::WK_SL == LayTG::BAR_O, "toutGin90 K136 layout");

// Tag the host-to-dispatch symbol by layout. An old or wrong-port object must fail to link.
#if LF_AF2_TIN_PROD8
inline namespace incoming_prod8 {
#endif
struct ParamsTG {
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwqkv, mwb, mo, moE, mo8, mo8E;
  const float *gc, *bc, *gi, *bi, *g_gin, *b_gin;
  const half* wbKm = nullptr;
  half* bias;
  int L, Lp, bodyCols, bodyTiles, edgeTiles, tiles, heads, stride;
  float q8s;
  float q16s = 0.f;
  float vs = 1.f;
  int pf = 0;
  bool edgeFirst = false;
  CUtensorMap mv8t;
  bool v8t = false, v8tOnly = false, qPk = false;
  bytes16::QueryBytes q16b = false;  // packed byte layout through mo8
  uint32_t v8sc = 0x3c003c00u;
  uint8_t* kvPack = nullptr;
  int kvT = 0;
  float e8hg = 0.f, e8io = 0.f;
  const uint8_t* wb8Km = nullptr;
  const float *e8Sc = nullptr, *e8Bi = nullptr, *wb8Sc = nullptr, *wb8Bi = nullptr;
  float* scalePtr = nullptr;
#if LF_AF2_TIN_PROD8
  int scBase = 260;
  bool dynQkv8 = false;
#endif
#if LF_FL_SP_SEER != 0
  half* seerQ = nullptr;
  uint16_t* seerK = nullptr;
  int seerT = 0;
#if LF_FL8_SP_SEER_4K != 0
  bool seerMean8 = false;
#endif
#endif
};
#if LF_AF2_TIN_PROD8
}  // namespace incoming_prod8
#endif

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
#if LF_GIN90
template <int OFF, int SD = 1>
__device__ __forceinline__ void mmaRS8(float (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int BLK, int WS>
__device__ __forceinline__ void chainRS(float (&acc)[64], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  using tr90::mmaRS;
  using tr90::mmaRS0;
  mmaRS0<BLK * 16384>(acc, ax[0], lo, hi);
  mmaRS<BLK * 16384 + 32>(acc, ax[1], lo, hi);
  mmaRS<BLK * 16384 + 64>(acc, ax[2], lo, hi);
  mmaRS<BLK * 16384 + 96>(acc, ax[3], lo, hi);
  mmaRS<WS + BLK * 16384>(acc, ax[4], lo, hi);
  mmaRS<WS + BLK * 16384 + 32>(acc, ax[5], lo, hi);
  mmaRS<WS + BLK * 16384 + 64>(acc, ax[6], lo, hi);
  mmaRS<WS + BLK * 16384 + 96>(acc, ax[7], lo, hi);
}
__device__ __forceinline__ void chainRS8(float (&ab)[4], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS8<0, 0>(ab, ax[0], lo, hi);
  mmaRS8<32>(ab, ax[1], lo, hi);
  mmaRS8<64>(ab, ax[2], lo, hi);
  mmaRS8<96>(ab, ax[3], lo, hi);
  mmaRS8<1024>(ab, ax[4], lo, hi);
  mmaRS8<1024 + 32>(ab, ax[5], lo, hi);
  mmaRS8<1024 + 64>(ab, ax[6], lo, hi);
  mmaRS8<1024 + 96>(ab, ax[7], lo, hi);
}
__device__ __forceinline__ void chainRS128H(uint32_t (&acc)[32], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  tr90::mmaRSH0<0>(acc, ax[0], lo, hi);         tr90::mmaRSH<32>(acc, ax[1], lo, hi);
  tr90::mmaRSH<64>(acc, ax[2], lo, hi);         tr90::mmaRSH<96>(acc, ax[3], lo, hi);
  tr90::mmaRSH<16384>(acc, ax[4], lo, hi);      tr90::mmaRSH<16384 + 32>(acc, ax[5], lo, hi);
  tr90::mmaRSH<16384 + 64>(acc, ax[6], lo, hi); tr90::mmaRSH<16384 + 96>(acc, ax[7], lo, hi);
}
template <int BLK, int WS>
__device__ __forceinline__ void chainRS128H_off(uint32_t (&acc)[32], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  tr90::mmaRSH0<BLK * 16384>(acc, ax[0], lo, hi);         tr90::mmaRSH<BLK * 16384 + 32>(acc, ax[1], lo, hi);
  tr90::mmaRSH<BLK * 16384 + 64>(acc, ax[2], lo, hi);     tr90::mmaRSH<BLK * 16384 + 96>(acc, ax[3], lo, hi);
  tr90::mmaRSH<WS + BLK * 16384>(acc, ax[4], lo, hi);     tr90::mmaRSH<WS + BLK * 16384 + 32>(acc, ax[5], lo, hi);
  tr90::mmaRSH<WS + BLK * 16384 + 64>(acc, ax[6], lo, hi); tr90::mmaRSH<WS + BLK * 16384 + 96>(acc, ax[7], lo, hi);
}
template <int OFF, int SD>
__device__ __forceinline__ void mmaRS136H_tg(uint32_t (&d)[34], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),"=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),"=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),"=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),"=r"(d[32]),"=r"(d[33])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),"+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),"+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),"+r"(d[32]),"+r"(d[33])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(lo),"r"(hi),"n"(OFF >> 4));
  }
}
__device__ __forceinline__ void chainRS136H_tg(uint32_t (&acc)[34], const uint32_t (&ax)[KS][4], uint32_t lo, uint32_t hi) {
  mmaRS136H_tg<0, 0>(acc, ax[0], lo, hi);                    mmaRS136H_tg<32, 1>(acc, ax[1], lo, hi);
  mmaRS136H_tg<64, 1>(acc, ax[2], lo, hi);                   mmaRS136H_tg<96, 1>(acc, ax[3], lo, hi);
  mmaRS136H_tg<LayTG136::WK_SL, 1>(acc, ax[4], lo, hi);      mmaRS136H_tg<LayTG136::WK_SL + 32, 1>(acc, ax[5], lo, hi);
  mmaRS136H_tg<LayTG136::WK_SL + 64, 1>(acc, ax[6], lo, hi); mmaRS136H_tg<LayTG136::WK_SL + 96, 1>(acc, ax[7], lo, hi);
}
__device__ __forceinline__ uint32_t tt8E8x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi));
  return (uint32_t)r;
}
__device__ __forceinline__ void chainRS128e8H_tt(uint32_t (&acc)[32], const uint32_t (&af)[4][4], uint32_t lo, uint32_t hi) {
  gout90::mma128e8hz<0>(acc, af[0], lo, hi);
  gout90::mma128e8h<32>(acc, af[1], lo, hi);
  gout90::mma128e8h<64>(acc, af[2], lo, hi);
  gout90::mma128e8h<96>(acc, af[3], lo, hi);
}
__device__ __forceinline__ void chainRS128e8_tt(float (&acc)[64], const uint32_t (&af)[4][4], uint32_t lo, uint32_t hi) {
  gout90::mma128e8<0, 0>(acc, af[0], lo, hi);
  gout90::mma128e8<32, 1>(acc, af[1], lo, hi);
  gout90::mma128e8<64, 1>(acc, af[2], lo, hi);
  gout90::mma128e8<96, 1>(acc, af[3], lo, hi);
}
__device__ __forceinline__ void chainRS136e8_tt(float (&acc)[68], const uint32_t (&af)[4][4], uint32_t lo, uint32_t hi) {
  gout90::mma136e8<0, 0>(acc, af[0], lo, hi);
  gout90::mma136e8<32, 1>(acc, af[1], lo, hi);
  gout90::mma136e8<64, 1>(acc, af[2], lo, hi);
  gout90::mma136e8<96, 1>(acc, af[3], lo, hi);
}
__device__ __forceinline__ void loadProdE8Local(uint32_t (&raw)[4][4], uint32_t stBase, int wiw, int lane) {
  const uint32_t m0 = (lane >= 16) ? 0x7531u : 0x6420u;
  const uint32_t m1 = (lane >= 16) ? 0x6420u : 0x7531u;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const uint32_t ch = (uint32_t)(32 * st + lane);
    const uint32_t addr = stBase + ch * 64u + (((uint32_t)wiw ^ ((ch >> 1) & 3u)) << 4);
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
    raw[st][0] = __byte_perm(r0, r1, m0);
    raw[st][1] = __byte_perm(r0, r1, m1);
    raw[st][2] = __byte_perm(r2, r3, m0);
    raw[st][3] = __byte_perm(r2, r3, m1);
  }
}
__device__ __forceinline__ uint32_t normH2ToE8x2(uint32_t xH2, uint32_t neg4M2, uint32_t r4_2) {
  uint32_t d, sc;
  uint16_t e;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(xH2), "r"(0x44004400u), "r"(neg4M2));
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(sc) : "r"(d), "r"(r4_2));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(sc));
  return (uint32_t)e;
}
template <int XSC = 32>
__device__ __forceinline__ void lnProdE8LocalToQ8(uint32_t (&q8)[4][4], const uint32_t (&raw)[4][4], float prodEps) {
  float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      uint32_t h0, h2, h1, h3;
      const uint32_t uA = raw[st][2 * hh], uB = raw[st][2 * hh + 1];
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h2) : "r"(uA));
      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h1), "=r"(h3) : "r"(uB));
#else
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0) : "h"((uint16_t)(uA & 0xffffu)));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)(uA >> 16)));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1) : "h"((uint16_t)(uB & 0xffffu)));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h3) : "h"((uint16_t)(uB >> 16)));
#endif
      const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
      const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
      const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
      sa += (p0.x + p0.y) + (p2.x + p2.y); va = fmaf(p0.x, p0.x, fmaf(p0.y, p0.y, fmaf(p2.x, p2.x, fmaf(p2.y, p2.y, va))));
      sb += (p1.x + p1.y) + (p3.x + p3.y); vb = fmaf(p1.x, p1.x, fmaf(p1.y, p1.y, fmaf(p3.x, p3.x, fmaf(p3.y, p3.y, vb))));
    }
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
  vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
  const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
  const float rA = (float)XSC * rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + prodEps);
  const float rB = (float)XSC * rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + prodEps);
  const uint32_t negMA2 = tr90::packH(-4.f * mA, -4.f * mA);
  const uint32_t negMB2 = tr90::packH(-4.f * mB, -4.f * mB);
  const uint32_t rA2 = tr90::packH(fminf(0.25f * rA, 65504.f), fminf(0.25f * rA, 65504.f));
  const uint32_t rB2 = tr90::packH(fminf(0.25f * rB, 65504.f), fminf(0.25f * rB, 65504.f));
#pragma unroll
  for (int st = 0; st < 4; ++st) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      uint32_t h0, h2, h1, h3;
      const uint32_t uA = raw[st][2 * hh], uB = raw[st][2 * hh + 1];
#if !defined(LF_E8_UNPACK_MOV) || LF_E8_UNPACK_MOV
      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h0), "=r"(h2) : "r"(uA));
      asm("{\n\t.reg .b16 a, b;\n\tmov.b32 {a, b}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, a;\n\tcvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(h1), "=r"(h3) : "r"(uB));
#else
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h0) : "h"((uint16_t)(uA & 0xffffu)));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"((uint16_t)(uA >> 16)));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h1) : "h"((uint16_t)(uB & 0xffffu)));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h3) : "h"((uint16_t)(uB >> 16)));
#endif
      q8[st][2 * hh]     = normH2ToE8x2(h0, negMA2, rA2) | (normH2ToE8x2(h2, negMA2, rA2) << 16);
      q8[st][2 * hh + 1] = normH2ToE8x2(h1, negMB2, rB2) | (normH2ToE8x2(h3, negMB2, rB2) << 16);
    }
  }
}
__device__ __forceinline__ void shflQ8ToGo8(uint32_t (&goOut)[4][4], const uint32_t (&q8)[4][4], int g, int q) {
  const int src0 = (((g >> 1) + ((g & 1) << 2)) << 2) | q;
  const int src1 = src0 ^ 16;
  const bool isOdd = (g & 1) != 0;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const uint32_t v0A = __shfl_sync(~0u, q8[st][0], src0), v0B = __shfl_sync(~0u, q8[st][1], src1);
    const uint32_t v1A = __shfl_sync(~0u, q8[st][2], src0), v1B = __shfl_sync(~0u, q8[st][3], src1);
    goOut[st][0] = isOdd ? v0B : v0A;
    goOut[st][1] = isOdd ? v0A : v0B;
    goOut[st][2] = isOdd ? v1B : v1A;
    goOut[st][3] = isOdd ? v1A : v1B;
    tr90::fenceR4(goOut[st]);
  }
}
__device__ __forceinline__ void updateProdPeak(uint32_t& peak, const uint32_t (&fa)[KS][4]) {
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    asm("max.NaN.xorsign.abs.bf16x2 %0, %0, %1;\n" : "+r"(peak) : "r"(fa[ks][0]));
    asm("max.NaN.xorsign.abs.bf16x2 %0, %0, %1;\n" : "+r"(peak) : "r"(fa[ks][1]));
    asm("max.NaN.xorsign.abs.bf16x2 %0, %0, %1;\n" : "+r"(peak) : "r"(fa[ks][2]));
    asm("max.NaN.xorsign.abs.bf16x2 %0, %0, %1;\n" : "+r"(peak) : "r"(fa[ks][3]));
  }
}
__device__ __forceinline__ void commitProdPeak(float* scalePtr, uint32_t peak, int lane, int scBase = 260) {
  uint32_t mag = max(peak & 0x7fffu, (peak >> 16) & 0x7fffu);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mag = max(mag, __shfl_xor_sync(~0u, mag, off));
  if (lane == 0) {
    const int exp = (mag >= 0x7f80u) ? 255 : (int)((mag + 127u) >> 7);
    int scExp = scBase - exp;
    if (scExp < 80) scExp = 80;
    if (scExp > 144) scExp = 144;
    atomicMin(reinterpret_cast<int*>(scalePtr), scExp << 23);
  }
}
#endif

// Branchless NaN/overflow-safe half2 RNE mantissa rounding (drop DROP fraction bits, safe for DROP <= 6)
template <int DROP>
__device__ __forceinline__ uint32_t roundH2Rne(uint32_t u) {
  if constexpr (DROP <= 0) return u;
  constexpr uint32_t kHalf = ((1u << (DROP - 1)) - 1u) * 0x00010001u;
  constexpr uint32_t kMask = (~((1u << DROP) - 1u) & 0xffffu) * 0x00010001u;
  const __half2 h = *reinterpret_cast<const __half2*>(&u);
  const __half2 lim = __float2half2_rn(64512.f);
  const uint32_t r = (u + kHalf + ((u >> DROP) & 0x00010001u)) & kMask;
  return __hblt2(__habs2(h), lim) ? r : u;
}

// toutGin90K's gate and output sums in f16 (--fp8 --approx, weights e4m3), as WARP's. Off until scored.
#ifndef LF_TOUTGIN_HSUM
#define LF_TOUTGIN_HSUM 0
#endif
template <bool K8, bool Q8, int LM = 0, bool K136 = false, int PACK_M = 0, bool HACC = false, bool GO_E8 = false, bool QKV_E8 = false, bool KV_RND = false, bool PROD_E8 = false, int R_ = 2, bool GO_H = false, bool RF3_TRIM = false, bool SEER = false>
__global__ void __launch_bounds__(R_ * 128, 1) toutGin90K(const __grid_constant__ ParamsTG p)
#if LF_OWN(3)
{
#if LF_GIN90
  using Round = bytes16::RoundBits<RF3_TRIM>;
#if LF_FL16_SP_SEER != 0
  static_assert(!SEER || (((K8 && Q8) || (LF_FL16_SP_SEER && !K8 && !Q8)) && PACK_M == 2), "SEER requires packed rows");
#else
  static_assert(!SEER || (K8 && Q8 && PACK_M == 2), "SEER requires packed 8-bit rows");
#endif
  static_assert(R_ == 2 || (R_ == 3 && PROD_E8), "toutGin90K R=3 requires PROD_E8");
  static_assert(!GO_E8 || (LM >= 2 && (HACC || QKV_E8)), "toutGin90K GO_E8 requires LM>=2 and HACC or QKV_E8");
  static_assert(!QKV_E8 || (GO_E8 && K8 && Q8 && LM == 3 && !HACC && K136), "toutGin90K QKV_E8 constraints");
  static_assert(!PROD_E8 || (QKV_E8 && PACK_M >= 1), "toutGin90K PROD_E8 constraints");
  // GO_H: the gate's and the output's sums in f16. The rows stay at scale 1 (32 with f32 sums): a normalised row of 128 is at most
  // sqrt(128) long (1/16 more once in e4m3) and a weight at most 448, so a sum stays below 1.0625 * 128 * 448 = 60,928: no overflow.
  static_assert(!GO_H || QKV_E8, "toutGin90K GO_H requires QKV_E8");
  constexpr float XS = GO_H ? 1.f : 32.f;
  using namespace tr90;
  using LQ = std::conditional_t<R_ == 3, LayTGQ8R3, LayTGQ8>;
  using LY = std::conditional_t<QKV_E8, LQ, std::conditional_t<GO_E8, LayTGE8, LayTG>>;
  // Mode 3 follows the exact pm == 2 test from launchToutGinImpl. The choice is
  // uniform across all warps. PROD_E8 only accepts full tiles, even in this mode.
  constexpr bool NO_EDGE = PACK_M == 3 ? PROD_E8 : (PACK_M >= 1);
  const bool PACKED = PACK_M == 2 || (PACK_M == 3 && p.kvPack && p.edgeTiles == 0);
  constexpr bool SEP_PROD = (R_ == 3 && PROD_E8);
  constexpr int R = R_, P_NST = (R == 2 && GO_E8) ? 2 : 1, Y_NST = (R == 2 && QKV_E8) ? 2 : 1, WS = 3 * 16384;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo = smem + LY::WO_O;
  uint8_t* sWg = smem + LY::WG_O;
  uint8_t* sWqkv = smem + LY::WQKV_O;
  uint8_t* sWb = smem + LY::WB_O;
  uint64_t* fullP = reinterpret_cast<uint64_t*>(smem + LY::BAR_O);
  uint64_t* fullProd = fullP + R * P_NST;
  uint64_t* wBarG = fullProd + R * Y_NST;
  uint64_t* wBarO = wBarG + 1;
  uint64_t* wBarQ = wBarO + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  float* sOb = reinterpret_cast<float*>(smem + LY::FB_O);
  uint32_t* sGb = reinterpret_cast<uint32_t*>(smem + LY::FB_O + 512);
#if (!defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST) && (!defined(AF3_TOUTGIN_BFG) || AF3_TOUTGIN_BFG)
  constexpr bool BFG = (LM >= 2) && !HACC && !GO_E8;
#else
  constexpr bool BFG = false;
#endif
  if constexpr (LM >= 2) {
    if (tid < tout90::C) sOb[tid] = p.bc[tid];
    else if (tid < tout90::C + 64) {
      const int c = 2 * (tid - tout90::C);
      sGb[c / 2] = BFG ? packB(0.5f * p.bi[c], 0.5f * p.bi[c + 1]) : packH(0.5f * p.bi[c], 0.5f * p.bi[c + 1]);
    }
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n prefetch.tensormap [%5];\n"
                 :: "l"(&p.mprod), "l"(&p.mp), "l"(&p.mwo), "l"(&p.mwg), "l"(&p.mwqkv), "l"(&p.mo));
    for (int s = 0; s < R * P_NST; ++s) barInit(fullP + s, 1);
    for (int s = 0; s < R * Y_NST; ++s) barInit(fullProd + s, 1);
    barInit(wBarG, 1); barInit(wBarO, 1); barInit(wBarQ, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (GO_E8) {
      barExpect(wBarG, 16384);
      tma3(su(sWg), &p.mwg, wBarG, 0, 0);
      barExpect(wBarO, 16384);
      tma3(su(sWo), &p.mwo, wBarO, 0, 0);
    } else {
      barExpect(wBarG, 32768);
      tma3(su(sWg), &p.mwg, wBarG, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBarG, 64, 0);
      barExpect(wBarO, 32768);
      tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
    }
    if constexpr (QKV_E8) {
      barExpect(wBarQ, 3 * 16384);
      tma3(su(smem + LQ::WQ_O), &p.mwqkv, wBarQ, 0, 0);
      tma3(su(smem + LQ::WK_O), &p.mwqkv, wBarQ, 0, 128);
      tma3(su(smem + LQ::WV_O), &p.mwqkv, wBarQ, 0, 256);
    } else if constexpr (K136) {
      barExpect(wBarQ, 98304);
      tma3(su(smem + LayTG136::WQ_O), &p.mwqkv, wBarQ, 0, 0);   tma3(su(smem + LayTG136::WQ_O) + 16384, &p.mwqkv, wBarQ, 64, 0);
      tma3(su(smem + LayTG136::WV_O), &p.mwqkv, wBarQ, 0, 256); tma3(su(smem + LayTG136::WV_O) + 16384, &p.mwqkv, wBarQ, 64, 256);
      tma3(su(smem + LayTG136::WK_O), &p.mwqkv, wBarQ, 0, 128); tma3(su(smem + LayTG136::WK_O) + LayTG136::WK_SL, &p.mwqkv, wBarQ, 64, 128);
    } else {
      barExpect(wBarQ, 98304 + 2048);
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
        for (int b = 0; b < 3; ++b) tma3(su(sWqkv) + kc * WS + b * 16384, &p.mwqkv, wBarQ, 64 * kc, 128 * b);
        tma3(su(sWb) + kc * 1024, &p.mwb, wBarQ, 64 * kc, 0);
      }
    }
  }
  float4* sQkvSB = reinterpret_cast<float4*>(smem + LQ::QKV_SB_O);
  if constexpr (QKV_E8) {
    if (tid < 32) {
      const int h = tid >> 3, c16 = tid & 7;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.wb8Km) + tid);
      uint8_t* dst = smem + LQ::WK_O + 16384;
      const uint32_t r0 = (uint32_t)(2 * h), r1 = r0 + 1u;
      *reinterpret_cast<uint4*>(dst + swz(r0, (uint32_t)(c16 * 16))) = v;
      *reinterpret_cast<uint4*>(dst + swz(r1, (uint32_t)(c16 * 16))) = v;
    }
    if (tid < 64) {
      constexpr float km = (LF_QK_BALANCE && Q8) ? 0.5f : 4.f;
      const float qm = p.q8s, vm = (p.v8t && p.v8tOnly) ? fl90::v8tVScale(p.L) : p.vs;
      const float2 qs = __ldg(reinterpret_cast<const float2*>(p.e8Sc) + tid);
      const float2 qb = __ldg(reinterpret_cast<const float2*>(p.e8Bi) + tid);
      sQkvSB[tid] = make_float4(qs.x * qm, qs.y * qm, qb.x * qm, qb.y * qm);
      const float2 ks = __ldg(reinterpret_cast<const float2*>(p.e8Sc + 128) + tid);
      const float2 kb = __ldg(reinterpret_cast<const float2*>(p.e8Bi + 128) + tid);
      sQkvSB[64 + tid] = make_float4(ks.x * km, ks.y * km, kb.x * km, kb.y * km);
      const float2 vs = __ldg(reinterpret_cast<const float2*>(p.e8Sc + 256) + tid);
      const float2 vb = __ldg(reinterpret_cast<const float2*>(p.e8Bi + 256) + tid);
      sQkvSB[128 + tid] = make_float4(vs.x * vm, vs.y * vm, vb.x * vm, vb.y * vm);
    }
#if LF_AF2_TIN_PROD8
    if (tid < 4) {
      const float wbs = __ldg(p.wb8Sc + tid) * LOG2E, wbb = __ldg(p.wb8Bi + tid) * LOG2E;
      asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" :: "r"(su(smem) + LQ::WB_SB_O + 8u * (uint32_t)tid), "f"(wbs), "f"(wbb) : "memory");
    }
    if constexpr (PROD_E8) {
      if (tid == 0) {
        const float psc = __ldg(p.scalePtr), pe = 1e-5f * psc * psc;
        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(su(smem) + LQ::PEPS_O), "f"(pe) : "memory");
      }
    }
#endif
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  } else if constexpr (K136) {
    if (tid < 64) {
      const int h = tid >> 4, chunk = tid & 15, sl = chunk >> 3, c16 = chunk & 7;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + h * 16 + chunk);
      uint8_t* dst = smem + LayTG136::WK_O + sl * LayTG136::WK_SL + 16384;
      const uint32_t r0 = (uint32_t)(2 * h), r1 = r0 + 1u;
      *reinterpret_cast<uint4*>(dst + swz(r0, (uint32_t)(c16 * 16))) = v;
      *reinterpret_cast<uint4*>(dst + swz(r1, (uint32_t)(c16 * 16))) = v;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
#if LF_AF2_TIN_PROD8
  const float wbSc = QKV_E8 ? 0.f : LOG2E;
  const float wbBi = 0.f;
#else
  const float wbSc = QKV_E8 ? (__ldg(p.wb8Sc + q) * LOG2E) : LOG2E;
  const float wbBi = QKV_E8 ? (__ldg(p.wb8Bi + q) * LOG2E) : 0.f;
#endif
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  auto tileOf = [&](int k) {
    const int t = first + k * stride;
    if constexpr (NO_EDGE) return t;
    // The 114-SM hint can be set even with no edge. P1 always took forward order.
    constexpr bool shareEdge = LF_TOUTGIN_EDGE == 1 || (LF_TOUTGIN_EDGE == 2 && K136 && (K8 || !HACC));
    if constexpr ((shareEdge || PACK_M == 3) && LM == 3) if (!p.edgeTiles) return t;
    return p.edgeFirst ? (p.tiles - 1 - t) : t;
  };
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* sY0 = smem + (SEP_PROD ? (LayTGQ8R3::SY_O + wg * 16384) : (Y_NST == 2 ? (wg * 32768) : (GO_E8 ? (wg * 16384) : (wg * LayTG::STG))));
  const uint32_t st0 = su(sY0);
  const uint32_t sProdSep = SEP_PROD ? su(smem + LayTGQ8R3::SPROD_O + wg * 8192) : 0u;
  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = tileOf(k);
    const int pb = (P_NST == 2) ? (wg * 2 + (k & 1)) : wg;
    const uint32_t dstP = QKV_E8 ? su(smem + LQ::SP_O + pb * 16384) : (GO_E8 ? su(smem + LayTGE8::SP_O + pb * 16384) : (st0 + 16384u));
    barExpect(fullP + pb, 16384);
    if constexpr (!NO_EDGE) {
      if (t >= p.bodyTiles) {
        const int i0 = (t - p.bodyTiles) * 4, j0 = p.bodyCols * 64;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          load3(dstP + w * 2048, &p.mpE, fullP + pb, 0, j0, i0 + w);
          load3(dstP + 8192 + w * 2048, &p.mpE, fullP + pb, 64, j0, i0 + w);
        }
        return;
      }
    }
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    load3(dstP, &p.mp, fullP + pb, 0, j0, i);
    load3(dstP + 8192, &p.mp, fullP + pb, 64, j0, i);
  };
  auto issueProd = [&](int k) {
    const int t = tileOf(k);
    const int yb = (Y_NST == 2) ? (wg * 2 + (k & 1)) : wg;
    const uint32_t dstY = SEP_PROD ? sProdSep : (st0 + (Y_NST == 2 ? ((uint32_t)(k & 1) * 16384u) : 0u));
    barExpect(fullProd + yb, PROD_E8 ? 8192 : 16384);
    if constexpr (!NO_EDGE) {
      if (t >= p.bodyTiles) {
        const int i0 = (t - p.bodyTiles) * 4, j0 = p.bodyCols * 64;
#pragma unroll
        for (int w = 0; w < 4; ++w) load3(dstY + w * 4096, &p.mprodE, fullProd + yb, j0, i0 + w, 0);
        return;
      }
    }
    const int i = t / p.bodyCols, j0 = (t % p.bodyCols) * 64;
    load3(dstY, &p.mprod, fullProd + yb, j0, i, 0);
  };
  if (issuer && nIter > 0) {
    issueP(0); issueProd(0);
    if constexpr (P_NST == 2) { if (nIter > 1) issueP(1); }
    if constexpr (Y_NST == 2) { if (nIter > 1) issueProd(1); }
  }
#if LF_AF2_TIN_PROD8
  const uint64_t dwo = QKV_E8 ? 0ull : desc(su(sWo)), dwg = QKV_E8 ? 0ull : desc(su(sWg));
  const uint64_t dwq = QKV_E8 ? 0ull : desc(su(sWqkv)), dwb = desc(su(sWb));
  const uint64_t dwv136 = QKV_E8 ? 0ull : desc(su(smem + LayTG136::WV_O));
  const uint64_t dwk136 = QKV_E8 ? 0ull : desc(su(smem + LayTG136::WK_O));
  constexpr uint32_t DHI_Q8 = (uint32_t)(((uint64_t)(1024 >> 4) | ((uint64_t)1 << 30)));
  const uint32_t wolo = (uint32_t)dwo, wohi = QKV_E8 ? DHI_Q8 : (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = QKV_E8 ? DHI_Q8 : (uint32_t)(dwg >> 32);
  const uint32_t wqlo = (uint32_t)dwq, wqhi = QKV_E8 ? DHI_Q8 : (uint32_t)(dwq >> 32);
  const uint32_t wblo = (uint32_t)dwb, wbhi = (uint32_t)(dwb >> 32);
  const uint32_t wvlo = (uint32_t)dwv136, wvhi = QKV_E8 ? DHI_Q8 : (uint32_t)(dwv136 >> 32);
  const uint32_t wklo = (uint32_t)dwk136, wkhi = QKV_E8 ? DHI_Q8 : (uint32_t)(dwk136 >> 32);
  auto descLoQ8 = [&](uint32_t off) -> uint32_t {
    uint32_t a = su(smem) + off;
    asm volatile("" : "+r"(a));
    return (uint32_t)desc(a);
  };
#else
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWg)), dwq = desc(su(sWqkv)), dwb = desc(su(sWb));
  const uint64_t dwv136 = desc(su(smem + (QKV_E8 ? LQ::WV_O : LayTG136::WV_O)));
  const uint64_t dwk136 = desc(su(smem + (QKV_E8 ? LQ::WK_O : LayTG136::WK_O)));
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t wqlo = (uint32_t)dwq, wqhi = (uint32_t)(dwq >> 32);
  const uint32_t wblo = (uint32_t)dwb, wbhi = (uint32_t)(dwb >> 32);
  const uint32_t wvlo = (uint32_t)dwv136, wvhi = (uint32_t)(dwv136 >> 32);
  const uint32_t wklo = (uint32_t)dwk136, wkhi = (uint32_t)(dwk136 >> 32);
#endif
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  uint32_t fa[PROD_E8 ? 1 : KS][4];
  uint32_t rawP8[PROD_E8 ? 4 : 1][4];
  auto loadFaFrom = [&](uint32_t stBase, bool edge) {
    if constexpr (PROD_E8) {
      loadProdE8Local(rawP8, stBase, wiw, lane);
      return;
    }
    const int m = lane >> 3, r8 = lane & 7;
    if constexpr (!NO_EDGE) {
      if (edge) {
        const uint32_t baseE = stBase + wiw * 4096u + ((uint32_t)(m & 1) << 4);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                       : "r"(baseE + ch * 32u) : "memory");
        }
        return;
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                   : "r"(stBase + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
    }
  };
  const bool pf = !QKV_E8 && (p.pf != 0);
#if LF_AF2_TIN_PROD8
  const float prodSc = (!QKV_E8 && PROD_E8) ? __ldg(p.scalePtr) : 1.f;
  const float prodEps = (!QKV_E8 && PROD_E8) ? (1e-5f * prodSc * prodSc) : 1e-5f;
#else
  const float prodSc = PROD_E8 ? __ldg(p.scalePtr) : 1.f;
  const float prodEps = PROD_E8 ? (1e-5f * prodSc * prodSc) : 1e-5f;
#endif
  const bool doProdCal = !PROD_E8 && QKV_E8 && (p.scalePtr != nullptr);
  uint32_t prodPeak = 0u;

  for (int k = 0; k < nIter; ++k) {
    const int t = tileOf(k);
    const bool isEdge = !NO_EDGE && (t >= p.bodyTiles);
    const int i = isEdge ? ((t - p.bodyTiles) * 4) : (t / p.bodyCols);
    const int j0 = isEdge ? (p.bodyCols * 64) : ((t % p.bodyCols) * 64);
    const int pb = (P_NST == 2) ? (wg * 2 + (k & 1)) : wg;
    const int yb = (Y_NST == 2) ? (wg * 2 + (k & 1)) : wg;
    uint8_t* sY = sY0 + (Y_NST == 2 ? ((k & 1) * 16384) : 0);
    const uint32_t st = SEP_PROD ? sProdSep : su(sY);
    auto loadFa = [&](bool edge) { loadFaFrom(st, edge); };
    uint8_t* sP = QKV_E8 ? (smem + LQ::SP_O + pb * 16384) : (GO_E8 ? (smem + LayTGE8::SP_O + pb * 16384) : (sY + 16384));
    const uint32_t sPu = su(sP);
    // 1) Wait sP, run LN_in(sP) -> af / go8, issue Wg WGMMA
    barWait(fullP + pb, (P_NST == 2) ? ((k >> 1) & 1) : (k & 1));
    uint32_t af[GO_E8 ? 1 : KS][4];
    uint32_t go8[GO_E8 ? 4 : 1][4];
    {
      uint32_t raw[KS][4];
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(raw[ks][0]), "=r"(raw[ks][1]), "=r"(raw[ks][2]), "=r"(raw[ks][3])
                     : "r"(sPu + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      if constexpr (LM >= 2) {
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(raw[ks][0]), a1 = bfhi(raw[ks][0]), a2 = bflo(raw[ks][2]), a3 = bfhi(raw[ks][2]);
          const float b0 = bflo(raw[ks][1]), b1 = bfhi(raw[ks][1]), b2 = bflo(raw[ks][3]), b3 = bfhi(raw[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = (GO_E8 ? XS : 1.f) * rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float rB = (GO_E8 ? XS : 1.f) * rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
        const float mArA = -mA * rA, mBrB = -mB * rB;
        if constexpr (GO_E8) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int ks = 2 * s + hh;
              const uint32_t ea0 = tt8E8x2(fmaf(bflo(raw[ks][0]), rA, mArA), fmaf(bfhi(raw[ks][0]), rA, mArA));
              const uint32_t ea1 = tt8E8x2(fmaf(bflo(raw[ks][2]), rA, mArA), fmaf(bfhi(raw[ks][2]), rA, mArA));
              const uint32_t eb0 = tt8E8x2(fmaf(bflo(raw[ks][1]), rB, mBrB), fmaf(bfhi(raw[ks][1]), rB, mBrB));
              const uint32_t eb1 = tt8E8x2(fmaf(bflo(raw[ks][3]), rB, mBrB), fmaf(bfhi(raw[ks][3]), rB, mBrB));
              go8[s][2 * hh]     = ea0 | (ea1 << 16);
              go8[s][2 * hh + 1] = eb0 | (eb1 << 16);
            }
            fenceR4(go8[s]);
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            af[ks][0] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(raw[ks][0]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA)), fmaf(bfhi(raw[ks][0]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA))));
            af[ks][1] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(raw[ks][1]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB)), fmaf(bfhi(raw[ks][1]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB))));
            af[ks][2] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(raw[ks][2]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA)), fmaf(bfhi(raw[ks][2]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA))));
            af[ks][3] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(raw[ks][3]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB)), fmaf(bfhi(raw[ks][3]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB))));
          }
        }
      } else {
        float sa = 0.f, sb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          sa += (bflo(raw[ks][0]) + bfhi(raw[ks][0])) + (bflo(raw[ks][2]) + bfhi(raw[ks][2]));
          sb += (bflo(raw[ks][1]) + bfhi(raw[ks][1])) + (bflo(raw[ks][3]) + bfhi(raw[ks][3]));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        float va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          float d;
          d = bflo(raw[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(raw[ks][0]) - mA; va = fmaf(d, d, va);
          d = bflo(raw[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(raw[ks][2]) - mA; va = fmaf(d, d, va);
          d = bflo(raw[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(raw[ks][1]) - mB; vb = fmaf(d, d, vb);
          d = bflo(raw[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(raw[ks][3]) - mB; vb = fmaf(d, d, vb);
        }
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
          const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
          af[ks][0] = packH(fmaf((bflo(raw[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(raw[ks][0]) - mA) * rA, g0.y, c0.y));
          af[ks][1] = packH(fmaf((bflo(raw[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(raw[ks][1]) - mB) * rB, g0.y, c0.y));
          af[ks][2] = packH(fmaf((bflo(raw[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(raw[ks][2]) - mA) * rA, g1.y, c1.y));
          af[ks][3] = packH(fmaf((bflo(raw[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(raw[ks][3]) - mB) * rB, g1.y, c1.y));
        }
      }
    }
    float accA[(HACC && !GO_E8) ? 1 : 64];
    uint32_t accAH[(HACC || GO_H) ? 32 : 1];
    if (k == 0) barWait(wBarG, 0);
    if constexpr (!GO_E8) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    }
    wgFence();
    if constexpr (GO_H) {
#if LF_AF2_TIN_PROD8
      chainRS128e8H_tt(accAH, go8, QKV_E8 ? descLoQ8(LQ::WG_O) : wglo, wghi);
#else
      chainRS128e8H_tt(accAH, go8, wglo, wghi);
#endif
    } else if constexpr (GO_E8) {
#if LF_AF2_TIN_PROD8
      chainRS128e8_tt(accA, go8, QKV_E8 ? descLoQ8(LQ::WG_O) : wglo, wghi);
#else
      chainRS128e8_tt(accA, go8, wglo, wghi);
#endif
    } else if constexpr (HACC) {
      chainRS128H(accAH, af, wglo, wghi);
    } else {
      mmaRS0<0>(accA, af[0], wglo, wghi); mmaRS<32>(accA, af[1], wglo, wghi); mmaRS<64>(accA, af[2], wglo, wghi); mmaRS<96>(accA, af[3], wglo, wghi);
      mmaRS<16384>(accA, af[4], wglo, wghi); mmaRS<16384 + 32>(accA, af[5], wglo, wghi); mmaRS<16384 + 64>(accA, af[6], wglo, wghi); mmaRS<16384 + 96>(accA, af[7], wglo, wghi);
    }
    wgCommit();
    // 2) Wait sProd (overlapped with LN_in + Wg!), load sProd -> LN_c(prod) -> fa / go8o
    if (!pf || k == 0) {
      barWait(fullProd + yb, (Y_NST == 2) ? ((k >> 1) & 1) : (k & 1));
      loadFa(isEdge);
      if constexpr (SEP_PROD) {
        if (k + 1 < nIter) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) issueProd(k + 1);
        }
      }
    }
    if (pf && k + 1 < nIter) {
      if (k == 0) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
      }
      if (issuer) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueProd(k + 1);
      }
    }
    uint32_t go8o[GO_E8 ? 4 : 1][4];
    {
      if constexpr (PROD_E8) {
        uint32_t q8[4][4];
#if LF_AF2_TIN_PROD8
        float peLocal = prodEps;
        if constexpr (QKV_E8) asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(peLocal) : "r"(su(smem) + LQ::PEPS_O));
        lnProdE8LocalToQ8<GO_H ? 1 : 32>(q8, rawP8, peLocal);
#else
        lnProdE8LocalToQ8<GO_H ? 1 : 32>(q8, rawP8, prodEps);
#endif
        shflQ8ToGo8(go8o, q8, g, q);
      } else if constexpr (LM >= 2) {
        if constexpr (!PROD_E8 && QKV_E8) {
          if (doProdCal) updateProdPeak(prodPeak, fa);
        }
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
          const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = (GO_E8 ? XS : 1.f) * rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + prodEps);
        const float rB = (GO_E8 ? XS : 1.f) * rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + prodEps);
        const float mArA = -mA * rA, mBrB = -mB * rB;
        if constexpr (GO_E8) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int ks = 2 * s + hh;
              const uint32_t ea0 = tt8E8x2(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
              const uint32_t ea1 = tt8E8x2(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
              const uint32_t eb0 = tt8E8x2(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
              const uint32_t eb1 = tt8E8x2(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
              go8o[s][2 * hh]     = ea0 | (ea1 << 16);
              go8o[s][2 * hh + 1] = eb0 | (eb1 << 16);
            }
            fenceR4(go8o[s]);
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            fa[ks][0] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(fa[ks][0]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA)), fmaf(bfhi(fa[ks][0]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA))));
            fa[ks][1] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(fa[ks][1]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB)), fmaf(bfhi(fa[ks][1]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB))));
            fa[ks][2] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(fa[ks][2]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA)), fmaf(bfhi(fa[ks][2]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA))));
            fa[ks][3] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(fa[ks][3]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB)), fmaf(bfhi(fa[ks][3]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB))));
          }
        }
      } else {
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
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gc + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bc + k0));
          const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gc + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bc + k0 + 8));
          fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
          fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
          fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
          fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
        }
      }
    }
    // 3) Finish Wg -> g16; run Wo WGMMA
    wgWait0();
    if constexpr ((HACC && !GO_E8) || GO_H) fenceU(accAH); else fenceF(accA);
    if constexpr (GO_E8) {
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(go8[s]);
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
    }
    uint32_t g16[32];
    const uint32_t hgH = GO_H ? packH(p.e8hg * 32.f, p.e8hg * 32.f) : 0u;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      if constexpr (GO_H) {
        g16[2 * nb] = accAH[2 * nb]; g16[2 * nb + 1] = accAH[2 * nb + 1];
      } else if constexpr (GO_E8) {
        const float hg = p.e8hg;
        g16[2 * nb]     = packH(accA[4 * nb] * hg,     accA[4 * nb + 1] * hg);
        g16[2 * nb + 1] = packH(accA[4 * nb + 2] * hg, accA[4 * nb + 3] * hg);
      } else if constexpr (HACC) {
        g16[2 * nb] = accAH[2 * nb];
        g16[2 * nb + 1] = accAH[2 * nb + 1];
      } else if constexpr (BFG) {
        g16[2 * nb] = packB(accA[4 * nb], accA[4 * nb + 1]);
        g16[2 * nb + 1] = packB(accA[4 * nb + 2], accA[4 * nb + 3]);
      } else {
        g16[2 * nb] = packH(accA[4 * nb], accA[4 * nb + 1]);
        g16[2 * nb + 1] = packH(accA[4 * nb + 2], accA[4 * nb + 3]);
      }
    }
    if (k == 0) barWait(wBarO, 0);
    if constexpr (!GO_E8) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    }
    wgFence();
    if constexpr (GO_H) {
#if LF_AF2_TIN_PROD8
      chainRS128e8H_tt(accAH, go8o, QKV_E8 ? descLoQ8(LQ::WO_O) : wolo, wohi);
#else
      chainRS128e8H_tt(accAH, go8o, wolo, wohi);
#endif
    } else if constexpr (GO_E8) {
#if LF_AF2_TIN_PROD8
      chainRS128e8_tt(accA, go8o, QKV_E8 ? descLoQ8(LQ::WO_O) : wolo, wohi);
#else
      chainRS128e8_tt(accA, go8o, wolo, wohi);
#endif
    } else if constexpr (HACC) {
      chainRS128H(accAH, fa, wolo, wohi);
    } else {
      mmaRS0<0>(accA, fa[0], wolo, wohi); mmaRS<32>(accA, fa[1], wolo, wohi); mmaRS<64>(accA, fa[2], wolo, wohi); mmaRS<96>(accA, fa[3], wolo, wohi);
      mmaRS<16384>(accA, fa[4], wolo, wohi); mmaRS<16384 + 32>(accA, fa[5], wolo, wohi); mmaRS<16384 + 64>(accA, fa[6], wolo, wohi); mmaRS<16384 + 96>(accA, fa[7], wolo, wohi);
    }
    wgCommit();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
    for (int gi = 0; gi < 32; ++gi) {
      uint32_t h, t;
      if constexpr (BFG) {
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x3F003F00u), "r"(sGb[4 * (gi >> 1) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x3F003F00u));
      } else {
        if constexpr (GO_H) asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(hgH), "r"(sGb[4 * (gi >> 1) + q]));
        else if constexpr (GO_E8) asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g16[gi]), "r"(sGb[4 * (gi >> 1) + q]));
        else if constexpr (LM >= 2) asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u), "r"(sGb[4 * (gi >> 1) + q]));
        else asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x38003800u));
      }
    }
#endif
    wgWait0();
    if constexpr ((HACC && !GO_E8) || GO_H) fenceU(accAH); else fenceF(accA);
    if constexpr (GO_E8) {
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(go8o[s]);
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    }
    // 4) Residual into sP via ldmatrix/stmatrix x4 AND keep rounded bf16 pair_new directly in ax[KS][4] for LN_gin
    uint32_t ax[KS][4];
    float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = nb0 + 1;
      const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * ks + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
      const uint32_t addr = sPu + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
      uint32_t x0a, x0b, x1a, x1b;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x0a), "=r"(x0b), "=r"(x1a), "=r"(x1b) : "r"(addr) : "memory");
      uint32_t n0, n1, n2, n3;
      if constexpr (BFG) {
        const float2 o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q), o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q);
        const uint32_t u0 = packB(accA[4 * nb0] + o0.x, accA[4 * nb0 + 1] + o0.y), u1 = packB(accA[4 * nb0 + 2] + o0.x, accA[4 * nb0 + 3] + o0.y);
        const uint32_t u2 = packB(accA[4 * nb1] + o1.x, accA[4 * nb1 + 1] + o1.y), u3 = packB(accA[4 * nb1 + 2] + o1.x, accA[4 * nb1 + 3] + o1.y);
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n0) : "r"(u0), "r"(g16[2 * nb0]), "r"(x0a));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n1) : "r"(u1), "r"(g16[2 * nb0 + 1]), "r"(x0b));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n2) : "r"(u2), "r"(g16[2 * nb1]), "r"(x1a));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n3) : "r"(u3), "r"(g16[2 * nb1 + 1]), "r"(x1b));
      } else {
        const float2 g0a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0]));
        const float2 g0b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0 + 1]));
        const float2 g1a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1]));
        const float2 g1b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1 + 1]));
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
        float2 o0 = make_float2(0.f, 0.f), o1 = o0;
        if constexpr (LM >= 2) { o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q); o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q); }
        if constexpr (GO_H) {
          const float io = p.e8io * 32.f;
          const float2 a0a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0]));
          const float2 a0b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0 + 1]));
          const float2 a1a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1]));
          const float2 a1b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1 + 1]));
          n0 = packB(fmaf(fmaf(a0a.x, io, o0.x), g0a.x, bflo(x0a)), fmaf(fmaf(a0a.y, io, o0.y), g0a.y, bfhi(x0a)));
          n1 = packB(fmaf(fmaf(a0b.x, io, o0.x), g0b.x, bflo(x0b)), fmaf(fmaf(a0b.y, io, o0.y), g0b.y, bfhi(x0b)));
          n2 = packB(fmaf(fmaf(a1a.x, io, o1.x), g1a.x, bflo(x1a)), fmaf(fmaf(a1a.y, io, o1.y), g1a.y, bfhi(x1a)));
          n3 = packB(fmaf(fmaf(a1b.x, io, o1.x), g1b.x, bflo(x1b)), fmaf(fmaf(a1b.y, io, o1.y), g1b.y, bfhi(x1b)));
        } else if constexpr (GO_E8) {
          const float io = p.e8io;
          n0 = packB(fmaf(fmaf(accA[4 * nb0], io, o0.x), g0a.x, bflo(x0a)), fmaf(fmaf(accA[4 * nb0 + 1], io, o0.y), g0a.y, bfhi(x0a)));
          n1 = packB(fmaf(fmaf(accA[4 * nb0 + 2], io, o0.x), g0b.x, bflo(x0b)), fmaf(fmaf(accA[4 * nb0 + 3], io, o0.y), g0b.y, bfhi(x0b)));
          n2 = packB(fmaf(fmaf(accA[4 * nb1], io, o1.x), g1a.x, bflo(x1a)), fmaf(fmaf(accA[4 * nb1 + 1], io, o1.y), g1a.y, bfhi(x1a)));
          n3 = packB(fmaf(fmaf(accA[4 * nb1 + 2], io, o1.x), g1b.x, bflo(x1b)), fmaf(fmaf(accA[4 * nb1 + 3], io, o1.y), g1b.y, bfhi(x1b)));
        } else if constexpr (HACC) {
          const float2 a0a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0]));
          const float2 a0b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0 + 1]));
          const float2 a1a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1]));
          const float2 a1b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1 + 1]));
          n0 = packB(fmaf(a0a.x + o0.x, g0a.x, bflo(x0a)), fmaf(a0a.y + o0.y, g0a.y, bfhi(x0a)));
          n1 = packB(fmaf(a0b.x + o0.x, g0b.x, bflo(x0b)), fmaf(a0b.y + o0.y, g0b.y, bfhi(x0b)));
          n2 = packB(fmaf(a1a.x + o1.x, g1a.x, bflo(x1a)), fmaf(a1a.y + o1.y, g1a.y, bfhi(x1a)));
          n3 = packB(fmaf(a1b.x + o1.x, g1b.x, bflo(x1b)), fmaf(a1b.y + o1.y, g1b.y, bfhi(x1b)));
        } else {
          n0 = packB(fmaf(accA[4 * nb0] + o0.x, g0a.x, bflo(x0a)), fmaf(accA[4 * nb0 + 1] + o0.y, g0a.y, bfhi(x0a)));
          n1 = packB(fmaf(accA[4 * nb0 + 2] + o0.x, g0b.x, bflo(x0b)), fmaf(accA[4 * nb0 + 3] + o0.y, g0b.y, bfhi(x0b)));
          n2 = packB(fmaf(accA[4 * nb1] + o1.x, g1a.x, bflo(x1a)), fmaf(accA[4 * nb1 + 1] + o1.y, g1a.y, bfhi(x1a)));
          n3 = packB(fmaf(accA[4 * nb1 + 2] + o1.x, g1b.x, bflo(x1b)), fmaf(accA[4 * nb1 + 3] + o1.y, g1b.y, bfhi(x1b)));
        }
#else
        n0 = packB(bflo(x0a) + accA[4 * nb0] * sg(g0a.x), bfhi(x0a) + accA[4 * nb0 + 1] * sg(g0a.y));
        n1 = packB(bflo(x0b) + accA[4 * nb0 + 2] * sg(g0b.x), bfhi(x0b) + accA[4 * nb0 + 3] * sg(g0b.y));
        n2 = packB(bflo(x1a) + accA[4 * nb1] * sg(g1a.x), bfhi(x1a) + accA[4 * nb1 + 1] * sg(g1a.y));
        n3 = packB(bflo(x1b) + accA[4 * nb1 + 2] * sg(g1b.x), bfhi(x1b) + accA[4 * nb1 + 3] * sg(g1b.y));
#endif
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(addr), "r"(n0), "r"(n1), "r"(n2), "r"(n3) : "memory");
      ax[ks][0] = n0; ax[ks][1] = n1; ax[ks][2] = n2; ax[ks][3] = n3;
      const float a0 = bflo(n0), a1 = bfhi(n0), a2 = bflo(n2), a3 = bfhi(n2);
      const float b0 = bflo(n1), b1 = bfhi(n1), b2 = bflo(n3), b3 = bfhi(n3);
      sa += (a0 + a1) + (a2 + a3);
      sb += (b0 + b1) + (b2 + b3);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
      vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
#endif
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      if (isEdge) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpE), "r"(su(sP) + w * 2048u), "r"(0), "r"(j0), "r"(i + w) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mpE), "r"(su(sP) + 8192u + w * 2048u), "r"(64), "r"(j0), "r"(i + w) : "memory");
        }
      } else {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP)), "r"(0), "r"(j0), "r"(i) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mp), "r"(su(sP) + 8192u), "r"(64), "r"(j0), "r"(i) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    // 5) In-register LN_gin(pair_new) -> ax[KS][4] f16 (exact mmaRS A-fragment layout)
    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
    const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
    if constexpr (QKV_E8) {
#if LF_AF2_TIN_PROD8
      float kA = 32.f, kB = 32.f;
      if (p.dynQkv8) {
        float mxA = 0.f, mxB = 0.f;
        const float mArA0 = -mA * rA, mBrB0 = -mB * rB;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          mxA = fmaxf(mxA, fmaxf(fmaxf(fabsf(fmaf(bflo(ax[ks][0]), rA, mArA0)), fabsf(fmaf(bfhi(ax[ks][0]), rA, mArA0))),
                                 fmaxf(fabsf(fmaf(bflo(ax[ks][2]), rA, mArA0)), fabsf(fmaf(bfhi(ax[ks][2]), rA, mArA0)))));
          mxB = fmaxf(mxB, fmaxf(fmaxf(fabsf(fmaf(bflo(ax[ks][1]), rB, mBrB0)), fabsf(fmaf(bfhi(ax[ks][1]), rB, mBrB0))),
                                 fmaxf(fabsf(fmaf(bflo(ax[ks][3]), rB, mBrB0)), fabsf(fmaf(bfhi(ax[ks][3]), rB, mBrB0)))));
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(~0u, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(~0u, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(~0u, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(~0u, mxB, 2));
        kA = mxA > 1e-6f ? fminf(448.f / mxA, 65504.f) : 32.f;
        kB = mxB > 1e-6f ? fminf(448.f / mxB, 65504.f) : 32.f;
      }
      if (q == 0) {
        const float rmx = p.dynQkv8 ? (32.f / kA) : 1.f, rmy = p.dynQkv8 ? (32.f / kB) : 1.f;
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n"
                     :: "r"(su(smem) + LQ::ROW_M_O + 8u * (uint32_t)(tid >> 2)), "f"(rmx), "f"(rmy) : "memory");
      }
      __syncwarp();
      const float rAs = kA * rA, rBs = kB * rB;
#else
      const float rAs = 32.f * rA, rBs = 32.f * rB;
#endif
      const float mArAs = -mA * rAs, mBrBs = -mB * rBs;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int ks = 2 * s + hh;
          const uint32_t ea0 = tt8E8x2(fmaf(bflo(ax[ks][0]), rAs, mArAs), fmaf(bfhi(ax[ks][0]), rAs, mArAs));
          const uint32_t ea1 = tt8E8x2(fmaf(bflo(ax[ks][2]), rAs, mArAs), fmaf(bfhi(ax[ks][2]), rAs, mArAs));
          const uint32_t eb0 = tt8E8x2(fmaf(bflo(ax[ks][1]), rBs, mBrBs), fmaf(bfhi(ax[ks][1]), rBs, mBrBs));
          const uint32_t eb1 = tt8E8x2(fmaf(bflo(ax[ks][3]), rBs, mBrBs), fmaf(bfhi(ax[ks][3]), rBs, mBrBs));
          go8[s][2 * hh]     = ea0 | (ea1 << 16);
          go8[s][2 * hh + 1] = eb0 | (eb1 << 16);
        }
        fenceR4(go8[s]);
      }
#if LF_AF2_TIN_PROD8
      if constexpr (R == 3) {
        const uint32_t gsp = su(smem) + LQ::GO8_SP_O + 32u * (uint32_t)tid;
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(gsp), "r"(go8[2][0]), "r"(go8[2][1]), "r"(go8[2][2]), "r"(go8[2][3]) : "memory");
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(gsp + 16u), "r"(go8[3][0]), "r"(go8[3][1]), "r"(go8[3][2]), "r"(go8[3][3]) : "memory");
      }
#endif
    } else if constexpr (LM == 3) {
      const float mArA = fmaf(-mA, rA, 0.25f), mBrB = fmaf(-mB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        ax[ks][0] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(ax[ks][0]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA)), fmaf(bfhi(ax[ks][0]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA))));
        ax[ks][1] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(ax[ks][1]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB)), fmaf(bfhi(ax[ks][1]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB))));
        ax[ks][2] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(ax[ks][2]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA)), fmaf(bfhi(ax[ks][2]), rA, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mArA))));
        ax[ks][3] = trim16::row<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(packH(fmaf(bflo(ax[ks][3]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB)), fmaf(bfhi(ax[ks][3]), rB, trim16::off<KV_RND && !K8 && !QKV_E8, RF3_TRIM>(mBrB))));
        fenceR4(ax[ks]);
      }
    } else {
      const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0 + 8));
        ax[ks][0] = packH(fmaf(fmaf(bflo(ax[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(ax[ks][0]), rA, mArA), g0.y, c0.y));
        ax[ks][1] = packH(fmaf(fmaf(bflo(ax[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(ax[ks][1]), rB, mBrB), g0.y, c0.y));
        ax[ks][2] = packH(fmaf(fmaf(bflo(ax[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(ax[ks][2]), rA, mArA), g1.y, c1.y));
        ax[ks][3] = packH(fmaf(fmaf(bflo(ax[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(ax[ks][3]), rB, mBrB), g1.y, c1.y));
        fenceR4(ax[ks]);
      }
    }
#else
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      float d;
      d = bflo(ax[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(ax[ks][0]) - mA; va = fmaf(d, d, va);
      d = bflo(ax[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(ax[ks][2]) - mA; va = fmaf(d, d, va);
      d = bflo(ax[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(ax[ks][1]) - mB; vb = fmaf(d, d, vb);
      d = bflo(ax[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(ax[ks][3]) - mB; vb = fmaf(d, d, vb);
    }
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(va * (1.f / tout90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / tout90::C) + 1e-5f);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = 16 * ks + 2 * q;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.g_gin + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.b_gin + k0 + 8));
      ax[ks][0] = packH(fmaf((bflo(ax[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(ax[ks][0]) - mA) * rA, g0.y, c0.y));
      ax[ks][1] = packH(fmaf((bflo(ax[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(ax[ks][1]) - mB) * rB, g0.y, c0.y));
      ax[ks][2] = packH(fmaf((bflo(ax[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(ax[ks][2]) - mA) * rA, g1.y, c1.y));
      ax[ks][3] = packH(fmaf((bflo(ax[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(ax[ks][3]) - mB) * rB, g1.y, c1.y));
      fenceR4(ax[ks]);
    }
#endif
    // 6) Pipelined Q, K, V, bias WGMMAs (sY = dead sProd 16 KB!), prefetching next tile's sP during K/V
    constexpr bool EPI_H = !QKV_E8 && (K136 || HACC);
#if LF_FL_SP_SEER != 0
    constexpr bool DEFER_SEER = LF_FL_SP_SEER_V3 && LF_FL_SP_SEER_V3_DEFER && QKV_E8 && K8 && Q8 && PACK_M == 2;
#endif
    auto epi = [&](int blk, auto& acc, bool needWaitRead) {
      if constexpr (EPI_H) { fenceU(acc); } else { fenceF(acc); }
      uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sY + 8192) : sY;
      if (needWaitRead) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      if constexpr (LF_Q16_BYTES && !K8 && EPI_H && HACC) {
        if (PACKED && blk == 0 && p.q16b) {
          const __half2 scH2 = __float2half2_rn(p.q16s);
          const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(&scH2);
          const uint32_t swB = ((uint32_t)rl >> 2) & 1u;
#if LF_Q16_ROW_HI
          if (RF3_TRIM && KV_RND && !QKV_E8 && p.q16b == bytes16::ROW_HI) {
            // Same swizzle, two adjacent halves per store. The scaled
            // finite values are all below 0.256 * 65504, so round<8>
            // always clears the low byte, including for subnormals.
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const uint32_t off = (uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swB) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
              const uint32_t s0 = bytes16::splitQuery16(acc[2 * nb]);
              const uint32_t s1 = bytes16::splitQuery16(acc[2 * nb + 1]);
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * 32u + off)       = __byte_perm(s0, 0u, 0x4431);
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * 32u + off) = __byte_perm(s1, 0u, 0x4431);
            }
          } else
#endif
          {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const uint32_t off = (uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swB) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
              uint32_t s0, s1; uint16_t e0, e1;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s0) : "r"(acc[2 * nb]),     "r"(sc2));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s1) : "r"(acc[2 * nb + 1]), "r"(sc2));
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(s0));
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(s1));
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * 32u + off)       = e0;
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * 32u + off) = e1;
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
#if LF_FL_SP_SEER != 0 && LF_FL_SEER_MEAN64
          if constexpr (SEER) {
            seer::emitQ8Hot<K8 && Q8 && LM == 3 && K136 && PACK_M == 2 && !HACC && GO_E8 && QKV_E8 && !KV_RND && !GO_H && !RF3_TRIM && SEER && ((R_ == 3 && PROD_E8) || (R_ == 2 && !PROD_E8))>(Ys, p.seerQ, i, j0, p.L, p.seerT, tid & 127, true);
            barSync(1 + wg);
          }
#endif
          return;
        }
      }
#if LF_Q8O8_16_FULL
      if constexpr (!K8 && LM == 3 && EPI_H && HACC) {
        if (!PACKED && blk == 0 && p.q16b) {
          const __half2 scH2 = __float2half2_rn(p.q16s);
          const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(&scH2);
          const uint32_t sw = (uint32_t)(rl & 7);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
            uint32_t s0, s1; uint16_t e0, e1;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s0) : "r"(acc[2 * nb]),     "r"(sc2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s1) : "r"(acc[2 * nb + 1]), "r"(sc2));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(s0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(s1));
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * 128u + off)       = e0;
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * 128u + off) = e1;
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + wg);
          if (issuer) {
            if constexpr (!NO_EDGE) {
              if (isEdge) {
#pragma unroll
                for (int w = 0; w < 4; ++w)
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mo8E), "r"(su(Ys) + w * 2048u), "r"(0), "r"(j0), "r"(i + w) : "memory");
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                return;
              }
            }
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          return;
        }
      }
#endif
      if (K8 && (blk == 1 || (Q8 && blk == 0))) {
        if (PACKED) {
          if (blk == 1) {
            const uint32_t sw = (uint32_t)((rl >> 2) & 1);
            if constexpr (QKV_E8) {
              const float4* sbB = sQkvSB + 64;
#if LF_AF2_TIN_PROD8
              float rmx, rmy;
              asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(rmx), "=f"(rmy) : "r"(su(smem) + LQ::ROW_M_O + 8u * (uint32_t)(tid >> 2)));
#endif
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float4 sb = sbB[4 * nb + q];
                uint16_t e0, e1;
#if LF_AF2_TIN_PROD8
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e0) : "f"(fmaf(acc[4 * nb] * rmx,     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1] * rmx, sb.y, sb.w)));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e1) : "f"(fmaf(acc[4 * nb + 2] * rmy, sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3] * rmy, sb.y, sb.w)));
#else
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e0) : "f"(fmaf(acc[4 * nb],     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1], sb.y, sb.w)));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e1) : "f"(fmaf(acc[4 * nb + 2], sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3], sb.y, sb.w)));
#endif
                const uint32_t hh = (uint32_t)(nb >> 2);
                const uint32_t off = ((((uint32_t)((nb >> 1) & 1)) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + off) = e1;
              }
            } else if constexpr (EPI_H) {
              const __half2 scH2 = __float2half2_rn((LF_QK_BALANCE && Q8) ? 0.5f : 4.f);
              const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(&scH2);
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                uint32_t s0, s1; uint16_t e0, e1;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s0) : "r"(acc[2 * nb]),     "r"(sc2));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s1) : "r"(acc[2 * nb + 1]), "r"(sc2));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(s0));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(s1));
                const uint32_t hh = (uint32_t)(nb >> 2);
                const uint32_t off = ((((uint32_t)((nb >> 1) & 1)) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + off) = e1;
              }
            } else {
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                constexpr float k8s = (LF_QK_BALANCE && Q8) ? 0.5f : 4.f;
                const __nv_fp8x2_e4m3 e0(make_float2(k8s * acc[4 * nb], k8s * acc[4 * nb + 1])), e1(make_float2(k8s * acc[4 * nb + 2], k8s * acc[4 * nb + 3]));
                const uint32_t hh = (uint32_t)(nb >> 2);
                const uint32_t off = ((((uint32_t)((nb >> 1) & 1)) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + rl * 32u + off)       = *reinterpret_cast<const uint16_t*>(&e0);
                *reinterpret_cast<uint16_t*>(Ys + hh * 2048u + (rl + 8) * 32u + off) = *reinterpret_cast<const uint16_t*>(&e1);
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) {
              const size_t slotB = p.v8t ? 16384u : 24576u;
              const uint64_t gBase = (uint64_t)(p.kvPack + (((size_t)(i >> 2) * (size_t)p.kvT + (size_t)(j0 >> 6)) * 4u) * slotB + (uint32_t)(i & 3) * 2048u);
#pragma unroll
              for (int hh = 0; hh < 4; ++hh)
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 2048;\n"
                             :: "l"(gBase + (uint64_t)hh * (uint64_t)slotB), "r"(su(Ys) + (uint32_t)hh * 2048u) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
#if LF_FL_SP_SEER != 0
            if constexpr (SEER) {
#if LF_FL8_SP_SEER_4K != 0
              if (p.seerMean8) {
                seer::emitK8Mean(Ys, p.seerK, i, j0, p.L, p.seerT, tid & 127);
                barSync(1 + wg);
              } else
#endif
              if constexpr (!DEFER_SEER) {
                seer::emitK8Hot<K8 && Q8 && LM == 3 && K136 && PACK_M == 2 && !HACC && GO_E8 && QKV_E8 && !KV_RND && !GO_H && !RF3_TRIM && SEER && ((R_ == 3 && PROD_E8) || (R_ == 2 && !PROD_E8))>(Ys, p.seerK, i, j0, p.L, p.seerT, tid & 127);
              }
            }
#endif
            return;
          }
        }
        const uint32_t sw = (uint32_t)(rl & 7);
        const bool pkQ = PACKED && (blk == 0) && p.qPk;
        const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
        if constexpr (QKV_E8) {
          const float4* sbB = sQkvSB + blk * 64;
#if LF_AF2_TIN_PROD8
          float rmx, rmy;
          asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(rmx), "=f"(rmy) : "r"(su(smem) + LQ::ROW_M_O + 8u * (uint32_t)(tid >> 2)));
#endif
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const float4 sb = sbB[4 * nb + q];
            uint16_t e0, e1;
#if LF_AF2_TIN_PROD8
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e0) : "f"(fmaf(acc[4 * nb] * rmx,     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1] * rmx, sb.y, sb.w)));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e1) : "f"(fmaf(acc[4 * nb + 2] * rmy, sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3] * rmy, sb.y, sb.w)));
#else
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e0) : "f"(fmaf(acc[4 * nb],     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1], sb.y, sb.w)));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e1) : "f"(fmaf(acc[4 * nb + 2], sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3], sb.y, sb.w)));
#endif
            const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
          }
        } else if constexpr (EPI_H) {
          const float sc8 = blk ? ((LF_QK_BALANCE && Q8) ? 0.5f : 4.f) : p.q8s;
          const __half2 scH2 = __float2half2_rn(sc8);
          const uint32_t sc2 = *reinterpret_cast<const uint32_t*>(&scH2);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
            uint32_t s0, s1; uint16_t e0, e1;
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s0) : "r"(acc[2 * nb]),     "r"(sc2));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(s1) : "r"(acc[2 * nb + 1]), "r"(sc2));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(s0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(s1));
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
          }
        } else {
          const float sc8 = blk ? ((LF_QK_BALANCE && Q8) ? 0.5f : 4.f) : p.q8s;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
            const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb], sc8 * acc[4 * nb + 1])), e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off) = *reinterpret_cast<const uint16_t*>(&e0);
            *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = *reinterpret_cast<const uint16_t*>(&e1);
          }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          if constexpr (!NO_EDGE) {
            if (isEdge) {
#pragma unroll
              for (int w = 0; w < 4; ++w)
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mo8E), "r"(su(Ys) + w * 2048u), "r"(256 * blk), "r"(j0), "r"(i + w) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              return;
            }
          }
          if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                                :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
          else     asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                                :: "l"(&p.mo8), "r"(su(Ys)), "r"(256 * blk), "r"(j0), "r"(i) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
#if LF_FL_SP_SEER != 0
        if constexpr (SEER) {
          if (blk == 0) seer::emitQ8Selected<K8 && Q8 && LM == 3 && K136 && PACK_M == 2 && !HACC && GO_E8 && QKV_E8 && !KV_RND && !GO_H && !RF3_TRIM && SEER && ((R_ == 3 && PROD_E8) || (R_ == 2 && !PROD_E8)), DEFER_SEER>(Ys, p, i, j0, p.L, p.seerT, tid & 127, pkQ);
        }
#endif
        return;
      }
      if constexpr (K8 && Q8) {
        if (blk == 2 && p.v8t && !isEdge && p.v8tOnly) {
        const uint32_t ysA = su(Ys);
        const uint32_t kOff = (uint32_t)(16 * wiw + 4 * (g >> 1));
        const uint32_t sel1 = (g & 1) ? 0x7351u : 0x6240u;
#if LF_AF2_TIN_PROD8
        float rmxV = 1.f, rmyV = 1.f;
        if constexpr (QKV_E8) asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(rmxV), "=f"(rmyV) : "r"(su(smem) + LQ::ROW_M_O + 8u * (uint32_t)(tid >> 2)));
#endif
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint16_t eA, eB;
          if constexpr (QKV_E8) {
            const float4 sb = sQkvSB[128 + 4 * nb + q];
#if LF_AF2_TIN_PROD8
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(eA) : "f"(fmaf(acc[4 * nb] * rmxV,     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1] * rmxV, sb.y, sb.w)));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(eB) : "f"(fmaf(acc[4 * nb + 2] * rmyV, sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3] * rmyV, sb.y, sb.w)));
#else
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(eA) : "f"(fmaf(acc[4 * nb],     sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 1], sb.y, sb.w)));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(eB) : "f"(fmaf(acc[4 * nb + 2], sb.x, sb.z)), "f"(fmaf(acc[4 * nb + 3], sb.y, sb.w)));
#endif
          } else {
            const float vs = p.vs;
            const uint32_t v8sc = p.v8sc;
            uint32_t hA, hB;
            if constexpr (EPI_H) {
              const __half2 vsh = __float2half2_rn(vs);
              const uint32_t vshU = *reinterpret_cast<const uint32_t*>(&vsh);
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hA) : "r"(acc[2 * nb]),     "r"(vshU));
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hB) : "r"(acc[2 * nb + 1]), "r"(vshU));
            } else {
              hA = packH(vs * acc[4 * nb],     vs * acc[4 * nb + 1]);
              hB = packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3]);
            }
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hA) : "r"(hA), "r"(v8sc));
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hB) : "r"(hB), "r"(v8sc));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(eA) : "r"(hA));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(eB) : "r"(hB));
          }
          const uint32_t z = (uint32_t)eA | ((uint32_t)eB << 16);
          const uint32_t o1 = __shfl_xor_sync(~0u, z, 4);
          const uint32_t u = (g & 1) ? __byte_perm(o1, z, sel1) : __byte_perm(z, o1, sel1);
          const int c = 8 * nb + 2 * q + (g & 1);
          const uint32_t addr = ysA + (uint32_t)c * 64u + (kOff ^ (((uint32_t)(c >> 1) & 3u) << 4));
          asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(addr), "r"(u) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          if (PACKED) {
            const int slot0 = ((i >> 2) * p.kvT + (j0 >> 6)) * 4;
            const int c0 = (i & 3) * 128;
#pragma unroll
            for (int hh = 0; hh < 4; ++hh)
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mv8t), "r"(ysA + (uint32_t)hh * 2048u), "r"(c0), "r"(0), "r"(slot0 + hh) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * j0), "r"(i) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        return;
        }
      }
      if (blk == 0 && p.q16s != 0.f) {
        const float q16s = p.q16s;
        const bool pkQ16 = PACKED && !K8 && p.qPk;
        const uint32_t row = 16u * wiw + ((uint32_t)lane & 15u);
        const uint32_t n0 = (uint32_t)lane >> 4;
        const uint32_t qA = pkQ16
            ? (row * 64u + ((n0 ^ ((row >> 1) & 3u)) << 4))
            : (row * 128u + ((n0 ^ (row & 7u)) << 4));
        const uint32_t qB = qA ^ (pkQ16 ? 4096u : 64u);
        const uint32_t ysu = su(Ys);
        if (!bytes16::storeSplitQ16<EPI_H && KV_RND && !K8 && !QKV_E8 && Round::q == 8>(acc, q16s, ysu, qA, qB)) {
#pragma unroll
          for (int np = 0; np < 8; ++np) {
            const uint32_t addr = ysu + ((((np & 2) ? qB : qA) ^ ((np & 1) ? 32u : 0u)) + ((np & 4) ? 8192u : 0u));
            uint32_t r0, r1, r2, r3;
            if constexpr (EPI_H) {
              auto scH2 = [&](uint32_t w) -> uint32_t {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
                return packH(f.x * q16s, f.y * q16s);
              };
              r0 = scH2(acc[4 * np]);     r1 = scH2(acc[4 * np + 1]);
              r2 = scH2(acc[4 * np + 2]); r3 = scH2(acc[4 * np + 3]);
            } else {
              const int nb0 = 2 * np, nb1 = nb0 + 1;
              const float2 f0 = __half22float2(__floats2half2_rn(acc[4 * nb0],     acc[4 * nb0 + 1]));
              const float2 f1 = __half22float2(__floats2half2_rn(acc[4 * nb0 + 2], acc[4 * nb0 + 3]));
              const float2 f2 = __half22float2(__floats2half2_rn(acc[4 * nb1],     acc[4 * nb1 + 1]));
              const float2 f3 = __half22float2(__floats2half2_rn(acc[4 * nb1 + 2], acc[4 * nb1 + 3]));
              r0 = packH(f0.x * q16s, f0.y * q16s); r1 = packH(f1.x * q16s, f1.y * q16s);
              r2 = packH(f2.x * q16s, f2.y * q16s); r3 = packH(f3.x * q16s, f3.y * q16s);
            }
            // Prescaled Q bypasses the ordinary store below. The byte path already returned.
            if constexpr (KV_RND && !K8 && !QKV_E8 && Round::q > 0) {
              r0 = bytes16::roundKV16x2<Round::q>(r0); r1 = bytes16::roundKV16x2<Round::q>(r1);
              r2 = bytes16::roundKV16x2<Round::q>(r2); r3 = bytes16::roundKV16x2<Round::q>(r3);
            }
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                         :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
          }
        }
      } else {
        const bool pack16 = PACKED && (K8 ? (!p.v8t && blk == 2) : (blk != 0 || p.qPk));
        const uint32_t row = 16u * wiw + ((uint32_t)lane & 15u);
        const uint32_t n0 = (uint32_t)lane >> 4;
        const uint32_t qA = pack16
            ? (row * 64u + ((n0 ^ ((row >> 1) & 3u)) << 4))
            : (row * 128u + ((n0 ^ (row & 7u)) << 4));
        const uint32_t qB = qA ^ (pack16 ? 4096u : 64u);
        const uint32_t ysu = su(Ys);
#if LF_AF2_TIN_PROD8
        float rmxH = 1.f, rmyH = 1.f;
        if constexpr (QKV_E8) asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(rmxH), "=f"(rmyH) : "r"(su(smem) + LQ::ROW_M_O + 8u * (uint32_t)(tid >> 2)));
#endif
#pragma unroll
        for (int np = 0; np < 8; ++np) {
          const uint32_t addr = ysu + ((((np & 2) ? qB : qA) ^ ((np & 1) ? 32u : 0u)) + ((np & 4) ? 8192u : 0u));
          uint32_t r0, r1, r2, r3;
          if constexpr (QKV_E8) {
            const int nb0 = 2 * np, nb1 = nb0 + 1;
            const float4 sb0 = sQkvSB[blk * 64 + 4 * nb0 + q];
            const float4 sb1 = sQkvSB[blk * 64 + 4 * nb1 + q];
#if LF_AF2_TIN_PROD8
            r0 = packH(fmaf(acc[4 * nb0] * rmxH, sb0.x, sb0.z), fmaf(acc[4 * nb0 + 1] * rmxH, sb0.y, sb0.w));
            r1 = packH(fmaf(acc[4 * nb0 + 2] * rmyH, sb0.x, sb0.z), fmaf(acc[4 * nb0 + 3] * rmyH, sb0.y, sb0.w));
            r2 = packH(fmaf(acc[4 * nb1] * rmxH, sb1.x, sb1.z), fmaf(acc[4 * nb1 + 1] * rmxH, sb1.y, sb1.w));
            r3 = packH(fmaf(acc[4 * nb1 + 2] * rmyH, sb1.x, sb1.z), fmaf(acc[4 * nb1 + 3] * rmyH, sb1.y, sb1.w));
#else
            r0 = packH(fmaf(acc[4 * nb0], sb0.x, sb0.z), fmaf(acc[4 * nb0 + 1], sb0.y, sb0.w));
            r1 = packH(fmaf(acc[4 * nb0 + 2], sb0.x, sb0.z), fmaf(acc[4 * nb0 + 3], sb0.y, sb0.w));
            r2 = packH(fmaf(acc[4 * nb1], sb1.x, sb1.z), fmaf(acc[4 * nb1 + 1], sb1.y, sb1.w));
            r3 = packH(fmaf(acc[4 * nb1 + 2], sb1.x, sb1.z), fmaf(acc[4 * nb1 + 3], sb1.y, sb1.w));
#endif
          } else if constexpr (EPI_H) {
            const float vs = blk == 2 ? p.vs : 1.f;
            if (blk == 2) {
              const __half2 vsh = __float2half2_rn(vs);
              const uint32_t vshU = *reinterpret_cast<const uint32_t*>(&vsh);
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(acc[4 * np]),     "r"(vshU));
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(acc[4 * np + 1]), "r"(vshU));
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r2) : "r"(acc[4 * np + 2]), "r"(vshU));
              asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r3) : "r"(acc[4 * np + 3]), "r"(vshU));
            } else {
              r0 = acc[4 * np]; r1 = acc[4 * np + 1]; r2 = acc[4 * np + 2]; r3 = acc[4 * np + 3];
            }
          } else {
            const float vs = blk == 2 ? p.vs : 1.f;
            const int nb0 = 2 * np, nb1 = nb0 + 1;
            r0 = packH(vs * acc[4 * nb0], vs * acc[4 * nb0 + 1]);
            r1 = packH(vs * acc[4 * nb0 + 2], vs * acc[4 * nb0 + 3]);
            r2 = packH(vs * acc[4 * nb1], vs * acc[4 * nb1 + 1]);
            r3 = packH(vs * acc[4 * nb1 + 2], vs * acc[4 * nb1 + 3]);
          }
          if constexpr (KV_RND && !K8 && !QKV_E8) {
            if (blk == 1) {
              r0 = bytes16::roundKV16x2<Round::k>(r0); r1 = bytes16::roundKV16x2<Round::k>(r1);
              r2 = bytes16::roundKV16x2<Round::k>(r2); r3 = bytes16::roundKV16x2<Round::k>(r3);
            } else if (blk == 2) {
              r0 = bytes16::roundKV16x2<Round::v>(r0); r1 = bytes16::roundKV16x2<Round::v>(r1);
              r2 = bytes16::roundKV16x2<Round::v>(r2); r3 = bytes16::roundKV16x2<Round::v>(r3);
            }
            if constexpr (Round::q > 0) if (blk == 0) {
              r0 = bytes16::roundKV16x2<Round::q>(r0); r1 = bytes16::roundKV16x2<Round::q>(r1);
              r2 = bytes16::roundKV16x2<Round::q>(r2); r3 = bytes16::roundKV16x2<Round::q>(r3);
            }
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      barSync(1 + wg);
#if LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0
      // All producer warps must finish reading K before the issuer can return.
      if constexpr (SEER && !K8) {
        if (blk == 1) {
          seer::emitK16(Ys, p.seerK, i, j0, p.L, p.seerT, tid & 127, true);
          barSync(1 + wg);
        }
      }
#endif
      if (issuer) {
        if (PACKED) {
          if constexpr (!K8) {
            if (blk != 0) {
              const uint64_t gBase = (uint64_t)(p.kvPack + (((size_t)(i >> 2) * (size_t)p.kvT + (size_t)(j0 >> 6)) * 4u) * 32768u
                                                + (uint32_t)(i & 3) * 8192u + (blk == 2 ? 4096u : 0u));
#pragma unroll
              for (int hh = 0; hh < 4; ++hh)
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 4096;\n"
                             :: "l"(gBase + (uint64_t)hh * 32768u), "r"(su(Ys) + (uint32_t)hh * 4096u) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              return;
            }
          } else if (blk == 2 && !p.v8t) {
            const uint64_t gBase = (uint64_t)(p.kvPack + (((size_t)(i >> 2) * (size_t)p.kvT + (size_t)(j0 >> 6)) * 4u) * 24576u
                                              + 8192u + (uint32_t)(i & 3) * 4096u);
#pragma unroll
            for (int hh = 0; hh < 4; ++hh)
              asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 4096;\n"
                           :: "l"(gBase + (uint64_t)hh * 24576u), "r"(su(Ys) + (uint32_t)hh * 4096u) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            return;
          }
        }
        bool doneMo = false;
        if constexpr (!NO_EDGE) {
          if (isEdge) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.moE), "r"(su(Ys) + w * 2048u), "r"(blk * 128), "r"(j0), "r"(i + w) : "memory");
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.moE), "r"(su(Ys) + 8192u + w * 2048u), "r"(blk * 128 + 64), "r"(j0), "r"(i + w) : "memory");
            }
            doneMo = true;
          }
        }
        if (!doneMo) {
          if (PACKED && !K8 && blk == 0 && p.qPk) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys)), "r"(0), "r"(j0), "r"(i), "r"(0) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys)), "r"(blk * 128), "r"(j0), "r"(i) : "memory");
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys) + 8192u), "r"(blk * 128 + 64), "r"(j0), "r"(i) : "memory");
          }
        }
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
#if LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0
      if constexpr (SEER && !K8) {
        if (blk == 0) {
          seer::emitQ16(Ys, p.seerQ, i, j0, p.L, p.seerT, tid & 127, PACKED && p.qPk, p.q16s != 0.f ? 1.f : 0.25503981f);
          barSync(1 + wg);
        }
      }
#endif
      if constexpr (K8 && Q8) {
        if (blk == 2 && p.v8t && !isEdge) {
        uint32_t vr[32];
        const uint32_t ysA = su(Ys);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int pos = 8 * (4 * j + (lane >> 3)) + (lane & 7);
            const uint32_t cc = (uint32_t)((wiw & 1) * 4 + dg);
            const uint32_t a = ysA + (uint32_t)(wiw >> 1) * 8192u + (uint32_t)pos * 128u + ((cc ^ (uint32_t)(pos & 7)) << 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(vr[8 * dg + 4 * j]), "=r"(vr[8 * dg + 4 * j + 1]), "=r"(vr[8 * dg + 4 * j + 2]), "=r"(vr[8 * dg + 4 * j + 3])
                         : "r"(a) : "memory");
          }
        }
        barSync(1 + wg);
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
          uint32_t e[8];
#pragma unroll
          for (int kb = 0; kb < 8; ++kb) {
            uint32_t h; uint16_t e16;
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(vr[8 * dg + kb]), "r"(p.v8sc));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e16) : "r"(h));
            e[kb] = e16;
          }
          const int c = 32 * wiw + 8 * dg + g;
          const uint32_t swz = (uint32_t)((c >> 1) & 3) << 4;
#pragma unroll
          for (int qq = 0; qq < 4; ++qq)
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(ysA + (uint32_t)c * 64u + ((uint32_t)(16 * qq + 4 * q) ^ swz)), "r"(e[2 * qq] | (e[2 * qq + 1] << 16)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          if (PACKED) {
            const int slot0 = ((i >> 2) * p.kvT + (j0 >> 6)) * 4;
            const int c0 = (i & 3) * 128;
#pragma unroll
            for (int hh = 0; hh < 4; ++hh)
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mv8t), "r"(ysA + (uint32_t)hh * 2048u), "r"(c0), "r"(0), "r"(slot0 + hh) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * j0), "r"(i) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        }
      }
    };
    if (k == 0) barWait(wBarQ, 0);
    if constexpr (QKV_E8) {
      if constexpr (R == 3) {
        // Single-accumulator sequential WGMMA for R=3 (3 WGs overlap across warpgroups; cuts 64 regs -> STACK:0, C7512=0).
        wgFence();
#if LF_AF2_TIN_PROD8
        chainRS128e8_tt(accA, go8, descLoQ8(LQ::WQ_O), wqhi); wgCommit();
#else
        chainRS128e8_tt(accA, go8, wqlo, wqhi); wgCommit();
#endif
        wgWait0();
        epi(0, accA, SEP_PROD && k > 0);
        if (issuer && k + P_NST < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          issueP(k + P_NST);
        }
        {
          float accB[68];
          wgFence();
#if LF_AF2_TIN_PROD8
          chainRS136e8_tt(accB, go8, descLoQ8(LQ::WK_O), wkhi); wgCommit();
#else
          chainRS136e8_tt(accB, go8, wklo, wkhi); wgCommit();
#endif
#if LF_FL_SP_SEER != 0 && LF_FL_SP_SEER_V3 != 0
          if constexpr (SEER && DEFER_SEER) {
            if (seer::useBox8(p)) seer::emitQ8(sY, reinterpret_cast<uint16_t*>(p.seerQ), i, j0, p.L, p.seerT, tid & 127, p.qPk);
          }
#endif
          wgWait0();
          fenceF(accB);
          {
            const float myA = accB[64], myB = accB[66];
            const int row_i = isEdge ? (i + wiw) : i;
            const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
#if LF_AF2_TIN_PROD8
            float rmx, rmy, wbScL, wbBiL;
            asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(rmx), "=f"(rmy) : "r"(su(smem) + LQ::ROW_M_O + 8u * (uint32_t)(tid >> 2)));
            asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(wbScL), "=f"(wbBiL) : "r"(su(smem) + LQ::WB_SB_O + 8u * (uint32_t)q));
            if (row_i < p.L) {
              if (jA < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jA] = __float2half((jA < p.L) ? fmaf(myA * rmx, wbScL, wbBiL) : 0.f);
              if (jB < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jB] = __float2half((jB < p.L) ? fmaf(myB * rmy, wbScL, wbBiL) : 0.f);
            }
#else
            if (row_i < p.L) {
              if (jA < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jA] = __float2half((jA < p.L) ? fmaf(myA, wbSc, wbBi) : 0.f);
              if (jB < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jB] = __float2half((jB < p.L) ? fmaf(myB, wbSc, wbBi) : 0.f);
            }
#endif
          }
          epi(1, accB, false);
        }
#if LF_AF2_TIN_PROD8
        {
          const uint32_t gsp = su(smem) + LQ::GO8_SP_O + 32u * (uint32_t)tid;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(go8[2][0]), "=r"(go8[2][1]), "=r"(go8[2][2]), "=r"(go8[2][3]) : "r"(gsp));
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(go8[3][0]), "=r"(go8[3][1]), "=r"(go8[3][2]), "=r"(go8[3][3]) : "r"(gsp + 16u));
        }
#endif
        wgFence();
#if LF_AF2_TIN_PROD8
        chainRS128e8_tt(accA, go8, descLoQ8(LQ::WV_O), wvhi); wgCommit();
#else
        chainRS128e8_tt(accA, go8, wvlo, wvhi); wgCommit();
#endif
#if LF_FL_SP_SEER != 0 && LF_FL_SP_SEER_V3 != 0
        if constexpr (SEER && DEFER_SEER) {
          if (seer::useBox8(p)) seer::emitK8(sY + 8192, p.seerK, i, j0, p.L, p.seerT, tid & 127);
        }
#endif
        wgWait0();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(go8[s]);
        epi(2, accA, true);
      } else {
        float accB[68];
        wgFence();
#if LF_AF2_TIN_PROD8
        chainRS128e8_tt(accA, go8, descLoQ8(LQ::WQ_O), wqhi); wgCommit();
        chainRS136e8_tt(accB, go8, descLoQ8(LQ::WK_O), wkhi); wgCommit();
#else
        chainRS128e8_tt(accA, go8, wqlo, wqhi); wgCommit();
        chainRS136e8_tt(accB, go8, wklo, wkhi); wgCommit();
#endif
        wgWait1();
        epi(0, accA, false);
        if (issuer && k + P_NST < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          issueP(k + P_NST);
        }
        wgFence();
#if LF_AF2_TIN_PROD8
        chainRS128e8_tt(accA, go8, descLoQ8(LQ::WV_O), wvhi); wgCommit();
#else
        chainRS128e8_tt(accA, go8, wvlo, wvhi); wgCommit();
#endif
#if LF_FL_SP_SEER != 0 && LF_FL_SP_SEER_V3 != 0
        if constexpr (SEER && DEFER_SEER) {
          if (seer::useBox8(p)) seer::emitQ8(sY, reinterpret_cast<uint16_t*>(p.seerQ), i, j0, p.L, p.seerT, tid & 127, p.qPk);
        }
#endif
        wgWait1();
        fenceF(accB);
        {
          const float myA = accB[64], myB = accB[66];
          const int row_i = isEdge ? (i + wiw) : i;
          const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
#if LF_AF2_TIN_PROD8
          float rmx, rmy, wbScL, wbBiL;
          asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(rmx), "=f"(rmy) : "r"(su(smem) + LQ::ROW_M_O + 8u * (uint32_t)(tid >> 2)));
          asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(wbScL), "=f"(wbBiL) : "r"(su(smem) + LQ::WB_SB_O + 8u * (uint32_t)q));
          if (row_i < p.L) {
            if (jA < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jA] = __float2half((jA < p.L) ? fmaf(myA * rmx, wbScL, wbBiL) : 0.f);
            if (jB < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jB] = __float2half((jB < p.L) ? fmaf(myB * rmy, wbScL, wbBiL) : 0.f);
          }
#else
          if (row_i < p.L) {
            if (jA < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jA] = __float2half((jA < p.L) ? fmaf(myA, wbSc, wbBi) : 0.f);
            if (jB < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jB] = __float2half((jB < p.L) ? fmaf(myB, wbSc, wbBi) : 0.f);
          }
#endif
        }
        epi(1, accB, false);
#if LF_FL_SP_SEER != 0 && LF_FL_SP_SEER_V3 != 0
        if constexpr (SEER && DEFER_SEER) {
          if (seer::useBox8(p)) seer::emitK8(sY + 8192, p.seerK, i, j0, p.L, p.seerT, tid & 127);
        }
#endif
        wgWait0();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(go8[s]);
        epi(2, accA, true);
      }
    } else if constexpr (K136) {
      uint32_t accQ[32], accBH[34];
      wgFence();
      chainRS128H(accQ, ax, wqlo, wqhi); wgCommit();
      chainRS136H_tg(accBH, ax, wklo, wkhi); wgCommit();
      if (pf && k + 1 < nIter) {
        barWait(fullProd + wg, (k + 1) & 1);
        loadFa(!NO_EDGE && tileOf(k + 1) >= p.bodyTiles);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
        barSync(1 + wg);
      }
      wgWait1();
      epi(0, accQ, pf && k > 0 && k + 1 == nIter);
      if (issuer && k + P_NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        issueP(k + P_NST);
      }
      wgFence();
      chainRS128H(accQ, ax, wvlo, wvhi); wgCommit();
      wgWait1();
      fenceU(accBH);
      {
        const float myA = __low2float(*reinterpret_cast<const __half2*>(&accBH[32]));
        const float myB = __low2float(*reinterpret_cast<const __half2*>(&accBH[33]));
        const int row_i = isEdge ? (i + wiw) : i;
        const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
        if (row_i < p.L) {
          if (jA < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jA] = __float2half((jA < p.L) ? (LOG2E * myA) : 0.f);
          if (jB < p.stride) p.bias[((size_t)q * p.L + row_i) * p.stride + jB] = __float2half((jB < p.L) ? (LOG2E * myB) : 0.f);
        }
      }
      epi(1, accBH, !(K8 && Q8));
      wgWait0();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
      epi(2, accQ, true);
    } else if constexpr (HACC) {
      uint32_t accBH[32];
      float ab[4];
      wgFence();
      chainRS128H_off<0, WS>(accAH, ax, wqlo, wqhi); wgCommit();
      chainRS128H_off<1, WS>(accBH, ax, wqlo, wqhi); wgCommit();
      if (pf && k + 1 < nIter) {
        barWait(fullProd + wg, (k + 1) & 1);
        loadFa(!NO_EDGE && tileOf(k + 1) >= p.bodyTiles);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
        barSync(1 + wg);
      }
      wgWait1();
      epi(0, accAH, pf && k > 0 && k + 1 == nIter);
      if (issuer && k + P_NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        issueP(k + P_NST);
      }
      wgFence();
      chainRS128H_off<2, WS>(accAH, ax, wqlo, wqhi); wgCommit();
      wgWait1();
      epi(1, accBH, !(K8 && Q8));
      wgFence();
      chainRS8(ab, ax, wblo, wbhi); wgCommit();
      wgWait1();
      epi(2, accAH, true);
      wgWait0();
      fenceF(ab);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
      if (q < 2) {
        const int row_i = isEdge ? (i + wiw) : i;
        const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
        if (row_i < p.L) {
          if (jA < p.stride) {
            const float s0 = (jA < p.L) ? (LOG2E * ab[0]) : 0.f;
            const float s1 = (jA < p.L) ? (LOG2E * ab[1]) : 0.f;
            p.bias[((size_t)(2 * q) * p.L + row_i) * p.stride + jA] = __float2half(s0);
            p.bias[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jA] = __float2half(s1);
          }
          if (jB < p.stride) {
            const float s2 = (jB < p.L) ? (LOG2E * ab[2]) : 0.f;
            const float s3 = (jB < p.L) ? (LOG2E * ab[3]) : 0.f;
            p.bias[((size_t)(2 * q) * p.L + row_i) * p.stride + jB] = __float2half(s2);
            p.bias[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jB] = __float2half(s3);
          }
        }
      }
    } else {
      float accB[64], ab[4];
      wgFence();
      chainRS<0, WS>(accA, ax, wqlo, wqhi); wgCommit();
      chainRS<1, WS>(accB, ax, wqlo, wqhi); wgCommit();
      if (pf && k + 1 < nIter) {
        barWait(fullProd + wg, (k + 1) & 1);
        loadFa(!NO_EDGE && tileOf(k + 1) >= p.bodyTiles);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
        barSync(1 + wg);
      }
      wgWait1();
      epi(0, accA, pf && k > 0 && k + 1 == nIter);
      if (issuer && k + P_NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        issueP(k + P_NST);
      }
      wgFence();
      chainRS<2, WS>(accA, ax, wqlo, wqhi); wgCommit();
      wgWait1();
      epi(1, accB, !(K8 && Q8));
      wgFence();
      chainRS8(ab, ax, wblo, wbhi); wgCommit();
      wgWait1();
      epi(2, accA, true);
      wgWait0();
      fenceF(ab);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(ax[ks]);
      // Direct bias store + inline zero-padding to p.stride (no cudaMemsetAsync needed!)
      if (q < 2) {
        const int row_i = isEdge ? (i + wiw) : i;
        const int jA = j0 + (isEdge ? g : (16 * wiw + g)), jB = jA + 8;
        if (row_i < p.L) {
          if (jA < p.stride) {
            const float s0 = (jA < p.L) ? (LOG2E * ab[0]) : 0.f;
            const float s1 = (jA < p.L) ? (LOG2E * ab[1]) : 0.f;
            p.bias[((size_t)(2 * q) * p.L + row_i) * p.stride + jA] = __float2half(s0);
            p.bias[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jA] = __float2half(s1);
          }
          if (jB < p.stride) {
            const float s2 = (jB < p.L) ? (LOG2E * ab[2]) : 0.f;
            const float s3 = (jB < p.L) ? (LOG2E * ab[3]) : 0.f;
            p.bias[((size_t)(2 * q) * p.L + row_i) * p.stride + jB] = __float2half(s2);
            p.bias[((size_t)(2 * q + 1) * p.L + row_i) * p.stride + jB] = __float2half(s3);
          }
        }
      }
    }
    if constexpr (!SEP_PROD) {
      if (!pf && issuer && k + Y_NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueProd(k + Y_NST);
      }
    }
  }
  if constexpr (!PROD_E8 && QKV_E8) {
#if LF_AF2_TIN_PROD8
    if (doProdCal && nIter > 0) commitProdPeak(p.scalePtr, prodPeak, lane, p.scBase);
#else
    if (doProdCal && nIter > 0) commitProdPeak(p.scalePtr, prodPeak, lane);
#endif
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
#else
;
#endif
#else
LF_H90_LAUNCH(void tu_launchToutGin(bool k8q8, bool tgHacc, int lm, bool k136, bool goE8, bool qkvE8, const ParamsTG& p, unsigned grid, cudaStream_t stream, bool usePdl, bool prodE8 = false));
#endif

#if !defined(LF_TOUT90_TU)
LF_ONCE_P bool runGatedGin(const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                        const half* Wout, const half* Wg, float* pair, int L, int Lp, bool prodE8 = false, float* prodScalePtr = nullptr,
                        const float* ob = nullptr, const float* gb = nullptr)
#if LF_BODY_P
{
  static const bool hopper = hopperKernels();
  if (!hopper || !FUSE_GIN.want || L < h90TriMin() || Lp % 8 || FUSE_GIN.heads != 4) return false;
  if (FUSE_GIN.k8 && !FUSE_GIN.q8) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  ParamsTG p{};
  if (prodE8) {
    p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                         { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B);
  } else {
    p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                         { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                          { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  }
  p.scalePtr = prodScalePtr;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mpE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                     { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  // AF3_TOUTGIN_LM: 0 two-pass LN (bit-exact fallback), 2 one-pass LN + folded scale/offset, 3 (default) also zero-sum gin LN
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const int lmRaw = 3;
  static const int lm = (lmRaw == 0 || lmRaw == 2 || lmRaw == 3) ? lmRaw : 0;
#else
  constexpr int lm = 0;
#endif
  if (lm < 2 && (ob || gb)) return false;
  // Without --approx the reader takes V8T only with the correction from a folded, packed projection.
  const int pv8 = fl90::pv8Level();
  const bool canDeferV = lm == 3 && pv8 >= 6;
  const bool wantRowV8t = pv8 >= 3 && FUSE_GIN.k8 && FUSE_GIN.q8 && (fl90::pv8ApproxOn() || canDeferV) &&
                          fl90::pv8tWillConsume(L, FUSE_GIN.heads, 32);
  const bool edge16Ok = !LF_TOUTGIN16_NOEDGE || FUSE_GIN.k8 || L <= 208;
#if LF_FL_SP_SEER != 0 && LF_FL16_SP_SEER != 0
  const bool wantSeer16Whole = lm == 3 && !FUSE_GIN.k8 && !FUSE_GIN.q8 && fl90::SPARSE_PASS &&
      FUSE_GIN.sparseOk && FUSE_GIN.heads == 4 && approxAllowed(2) && !fp8Asked90() &&
      L >= LF_FL16_SEER_MIN_N && L <= seer::MAX_N16 && fl90::kv16PackWillConsume(L, FUSE_GIN.heads, 32);
#else
  constexpr bool wantSeer16Whole = false;
#endif
#if LF_AF2_SEER8_ON
  const bool wantSeer8Whole = lm == 3 && FUSE_GIN.k8 && FUSE_GIN.q8 && fl90::SPARSE_PASS &&
      FUSE_GIN.sparseOk && FUSE_GIN.heads == 4 && seer::af2V16(fl90::PV8T_REFUSED) &&
      fl90::kv816PackWillConsume(L, FUSE_GIN.heads, 32);
#else
  constexpr bool wantSeer8Whole = false;
#endif
  const bool useEdge = !(wantRowV8t && pv8 >= 6) && !wantSeer16Whole && !wantSeer8Whole &&
                       edge16Ok && ((L % 64) >= 1 && (L % 64) <= 16);
  Folded fo{ nullptr, nullptr }, fg{ nullptr, nullptr };
  if (lm >= 2) { fo = foldLn(Wout, gc, bc, ob); fg = foldLn(Wg, gi, bi, gb); }
  static const int tgE8Env = 1;
  static const int tgQkvE8Env = 1;
  const bool tgHaccHost = FUSE_GIN.k8 && FUSE_GIN.q8 ? haccAllowed() : fl90::trunkHacc16();
#if LF_AF2_TIN_PROD8 && !defined(LF_AF3_MAIN_TU)
  const bool af2TgE8 = FUSE_GIN.k8 && FUSE_GIN.q8 && (prodE8 || prodScalePtr != nullptr) &&
                       approxAllowed(2) && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
  if (af2TgE8) {
    p.scBase = 261;
    p.dynQkv8 = true;
  }
#else
  constexpr bool af2TgE8 = false;
#endif
  bool goE8 = false, qkvE8 = false;
  if (FUSE_GIN.k8 && FUSE_GIN.q8 && lm == 3 && (tgHaccHost || af2TgE8) && tgE8Env != 0) {
    auto wo8 = gout90::packGoE8(fo.w);
    auto wg8 = gout90::packGoE8(fg.w);
    if (wo8.first && wg8.first) {
      p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C },
                         { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C },
                         { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.e8hg = 0.5f / (32.f * wg8.second);
      p.e8io = 1.f / (32.f * wo8.second);
      goE8 = true;
    }
  }
  if (!goE8) {
    p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lm >= 2 ? fo.w : ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, lm >= 2 ? fg.w : ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  const bool wantRowV8tPack = wantRowV8t && canDeferV;
  const bool wantRowKv16Pack = lm == 3 && !FUSE_GIN.k8 && !useEdge && fl90::kv16PackWillConsume(L, FUSE_GIN.heads, 32);
  const float vShift16 = (wantRowKv16Pack && lm == 3) ? gout90::pairVShift(L, FUSE_GIN.heads, 32) : 0.f;
  const float vShift8  = wantRowV8tPack ? gout90::pairVShift8(L, FUSE_GIN.heads, 32) : 0.f;
  const bool deferV8 = wantRowV8tPack && fl90::vsmoothV8tOn();
  const bool deferK8 = (LF_KSMOOTH != 0) && FUSE_GIN.k8 && FUSE_GIN.q8;
  const float* vCorr8 = nullptr;
  if (lm == 3) {
    if (goE8 && (tgQkvE8Env > 0 ? (tgQkvE8Env >= 2 || L >= 384) : false)) {
      auto qkv8 = gout90::packQkvE8Pr(FUSE_GIN.Wq, gin90::NQ, 0, 384, FUSE_GIN.g_gin, FUSE_GIN.b_gin, gout90::pairKShift(), vShift8, deferV8, deferK8);
      if (deferV8) vCorr8 = qkv8.vCorr;
      auto wb8  = gout90::packQkvE8Pr(FUSE_GIN.Wb, 16, 0, 4, FUSE_GIN.g_gin, FUSE_GIN.b_gin);
      if (qkv8.w && wb8.w) {
        p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, qkv8.w,
                             { (uint64_t)C, 384, 1 }, { (uint64_t)C, (uint64_t)384 * C }, { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
        p.wb8Km = wb8.w;
        p.e8Sc = qkv8.invSc; p.e8Bi = qkv8.bi;
        p.wb8Sc = wb8.invSc; p.wb8Bi = wb8.bi;
        qkvE8 = true;
      }
    }
    if (!qkvE8) {
      const half* wqF = gout90::foldZeroSumRows(FUSE_GIN.Wq, gin90::NQ, 0, 384, FUSE_GIN.g_gin, FUSE_GIN.b_gin, FUSE_GIN.k8 ? gout90::pairKShift() : gout90::pairKShift16(L), FUSE_GIN.k8 ? vShift8 : vShift16, deferV8, deferV8 ? &vCorr8 : nullptr, deferK8);
      p.wbKm = gout90::foldZeroSumRows(FUSE_GIN.Wb, 16, 0, 8, FUSE_GIN.g_gin, FUSE_GIN.b_gin);
      p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wqF,
                           { (uint64_t)C, 384, 1 }, { (uint64_t)C * 2, (uint64_t)384 * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, p.wbKm,
                         { (uint64_t)C, 8, 1 }, { (uint64_t)C * 2, (uint64_t)8 * C * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    }
  } else {
    p.mwqkv = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.Wq, C, gin90::NQ), { (uint64_t)C, (uint64_t)gin90::NQ, 1 },
                         { (uint64_t)C * 2, (uint64_t)gin90::NQ * C * 2 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(FUSE_GIN.Wb, C, 16), { (uint64_t)C, 8, 1 },
                       { (uint64_t)C * 2, (uint64_t)8 * C * 2 }, { 64, 8, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)L, (uint64_t)L },
                    { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.moE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { (uint64_t)gin90::NQ, (uint64_t)L, (uint64_t)L },
                     { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (FUSE_GIN.k8) {
    p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                       { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mo8E = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                        { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.gc = gc; p.bc = lm >= 2 ? fo.bias : bc; p.gi = gi; p.bi = lm >= 2 ? fg.bias : bi; p.g_gin = FUSE_GIN.g_gin; p.b_gin = FUSE_GIN.b_gin;
  p.bias = FUSE_GIN.bias; p.L = L; p.Lp = Lp;
  p.bodyCols = useEdge ? (L / 64) : ((L + 63) / 64);
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  p.heads = FUSE_GIN.heads; p.stride = FUSE_GIN.stride;
  p.q8s = (LF_QK_BALANCE ? 2.0f : 0.25f) * FUSE_GIN.qs;
  const bool q16Short = LF_Q8O8_16_FULL && LF_Q16_BYTES && !FUSE_GIN.k8 && lm == 3 && !ob && !gb && tgHaccHost && lfmath::allowApprox() && !fp8TriHopper() &&
                        fl90::q16ShortWillConsume(L, FUSE_GIN.heads, 32);
  const bool q16Pre = !FUSE_GIN.k8 && FUSE_GIN.qs > 0.f && (fl90::q16PreWant(L, FUSE_GIN.heads, 32, false) || q16Short);
  FUSE_GIN.q16Pre = q16Pre;
  p.q16s = q16Pre ? FUSE_GIN.qs : 0.f;
  FUSE_GIN.vScale = fl90::pvHaccVScale(L, FUSE_GIN.heads, 32, FUSE_GIN.k8, FUSE_GIN.q8);
  p.vs = FUSE_GIN.vScale;
  {
    fl90::V8T_BUF = nullptr; fl90::V8T_PACK = false; fl90::KV16_BUF = nullptr; fl90::BIAS_T = false; fl90::V_SHIFT = 0.f; fl90::V_CORR = nullptr; fl90::Q_PACKED = false; fl90::Q_BYTES = false;
    if (wantRowV8t && !useEdge) {
      const int T = (L + 63) / 64;
      const bool pack = wantRowV8tPack;
      const int rg4 = (L + 3) >> 2;
      const size_t qBytes = ((size_t)L * L * 128u + 1023u) & ~size_t(1023);
      uint8_t* buf = pack ? (reinterpret_cast<uint8_t*>(FUSE_GIN.out) + qBytes) : fl90::v8tScratch((size_t)L * T * 8192u);
      if (buf) {
        if (pack) {
          if (fl90::qPackedOn(L)) {
            p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                               { 32, (uint64_t)L * 32, (uint64_t)L * L * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
            p.qPk = true; fl90::Q_PACKED = true;
          } else {
            p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                               { 128, (uint64_t)L * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
          }
          p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT32, buf + 8192, { 512, 4, (uint64_t)rg4 * T * 4 },
                              { 2048, 16384 }, { 128, 4, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
          p.kvPack = buf; p.kvT = T;
        } else {
          p.mv8t = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, buf, { 64, (uint64_t)T * 128, (uint64_t)L },
                              { 64, (uint64_t)T * 8192 }, { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
        }
        const __half2 sc = __float2half2_rn(fl90::v8tVScale(L) / p.vs);
        p.v8sc = *reinterpret_cast<const uint32_t*>(&sc);
        p.v8t = true;
        p.v8tOnly = (pv8 >= 5);
        fl90::V8T_BUF = buf; fl90::V8T_L = L; fl90::V8T_T = T; fl90::V8T_PACK = pack;
        fl90::V_SHIFT = pack ? vShift8 : 0.f;
        fl90::V_CORR = pack ? vCorr8 : nullptr;
      }
    } else if (lm == 3 && FUSE_GIN.k8 && FUSE_GIN.q8 && !useEdge && fl90::kv816PackWillConsume(L, FUSE_GIN.heads, 32)) {
      const int T = (L + 63) / 64;
      const size_t qBytes = ((size_t)L * L * 128u + 1023u) & ~size_t(1023);
      uint8_t* buf = reinterpret_cast<uint8_t*>(FUSE_GIN.out) + qBytes;
      if (fl90::qPackedOn(L)) {
        p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                           { 32, (uint64_t)L * 32, (uint64_t)L * L * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
        p.qPk = true; fl90::Q_PACKED = true;
      } else {
        p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                           { 128, (uint64_t)L * 128 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      p.kvPack = buf; p.kvT = T;
      fl90::KV16_BUF = buf; fl90::KV16_L = L; fl90::KV16_T = T;
    } else if (wantRowKv16Pack) {
      const int T = (L + 63) / 64;
      const size_t qBytes = ((size_t)L * L * 256u + 1023u) & ~size_t(1023);
      uint8_t* buf = reinterpret_cast<uint8_t*>(FUSE_GIN.out) + qBytes;
      // Only the row producer can use this format. Keep the saved row
      // output and the column reduction in their ordinary 16-bit layout.
      bytes16::QueryBytes format = bytes16::active();
#if LF_Q16_ROW_HI && LF_Q16_BYTES == 1 && LF_Q16_SPLIT && LF_ROWCOL16 && !LF_Q8O8_16_FULL && defined(LF_AF3_MAIN_TU)
      uint32_t scaleBits;
      std::memcpy(&scaleBits, &p.q16s, sizeof(scaleBits));
      // ROWCOL16.want is selected after this row projection finishes.
      // The per-job model flag is already live here.
      if (!format && trim16::rf3 && gout90::ROWCOL16_MODEL && tgHaccHost &&
          approxAllowed(2) && !sparseAllowed() && !fp8Asked90() &&
          !FUSE_GIN.q8 && !goE8 && !qkvE8 && !ob && !gb &&
          L >= 961 && L <= 2048 && L > LF_FL16_4X2_MAX_N &&
          fl90::approxExpAllowed() && FUSE_GIN.heads == 4 &&
          (scaleBits & ~31u) == 0x3e8293e0u)
        format = bytes16::ROW_HI;
#endif
      if (LF_Q16_BYTES && format && q16Pre && lfmath::allowApprox()) {
        p.mo8 = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                           { 32, (uint64_t)L * 32, (uint64_t)L * L * 32 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_32B);
        p.q16b = format; fl90::Q_BYTES = format;
      } else if (fl90::q16PackedOn(L)) {
        p.mo = tc5a::map4(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 32, (uint64_t)L, (uint64_t)L, 4 },
                          { 64, (uint64_t)L * 64, (uint64_t)L * L * 64 }, { 32, 64, 1, 4 }, CU_TENSOR_MAP_SWIZZLE_64B);
        p.qPk = true; fl90::Q_PACKED = true;
      } else {
        p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_GIN.out, { 128, (uint64_t)L, (uint64_t)L },
                          { 256, (uint64_t)L * 256 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      p.kvPack = buf; p.kvT = T;
      fl90::KV16_BUF = buf; fl90::KV16_L = L; fl90::KV16_T = T; fl90::V_SHIFT = vShift16;
#if LF_Q8O8_16_FULL
    } else if (q16Short && q16Pre) {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                         { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      if (useEdge) {
        p.mo8E = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_GIN.out, { (uint64_t)gin90::NQ * 2, (uint64_t)L, (uint64_t)L },
                            { (uint64_t)gin90::NQ * 2, (uint64_t)L * gin90::NQ * 2 }, { 128, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      p.q16b = true; fl90::Q_BYTES = true;
#endif
    }
  }
  static const int tgK136Env = -1;
  const bool tgK136 = lfmath::allowApprox() && lm == 3 && (tgK136Env != 0);
#if LF_FL_SP_SEER != 0
  fl90::SEER_READY = false;
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  // Only the packed TU launches write both pieces of metadata.
#if LF_FL8_SP_SEER_4K != 0
  const bool mean8 = seer::metaDev16().spBuf64 != nullptr;
  const bool seer8Size = mean8 ? (L >= seer::mean8MinN(L) && L <= seer::MAX_N16)
                              : (L >= LF_FL_SP_MIN_N && L <= seer::MAX_N);
#else
  const bool seer8Size = L >= LF_FL_SP_MIN_N && L <= seer::MAX_N;
#endif
  if (tgK136 && fl90::SPARSE_PASS && FUSE_GIN.sparseOk &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      FUSE_GIN.heads == 4 && seer8Size && !useEdge &&
      p.kvPack != nullptr && FUSE_GIN.k8 && FUSE_GIN.q8 && (p.v8t || (LF_AF2_SEER8_ON && seer::af2V16(fl90::PV8T_REFUSED)))) {
#if LF_FL8_SP_SEER_4K != 0
    if (mean8) {
      auto& sm = seer::metaDev16();
      p.seerQ = sm.qMean;
      p.seerK = reinterpret_cast<uint16_t*>(sm.kMean);
      p.seerMean8 = true;
    } else
#endif
    {
      auto& sm = seer::metaDev();
#if LF_FL_SP_SEER_V3
      p.seerQ = reinterpret_cast<half*>(sm.qBox);
#else
      p.seerQ = sm.qMean;
#endif
      p.seerK = sm.kBox;
    }
    p.seerT = (L + 63) / 64;
    fl90::SEER_READY = p.seerQ != nullptr;
  }
#if LF_FL16_SP_SEER != 0
  else if (tgK136 && fl90::SPARSE_PASS && FUSE_GIN.sparseOk && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
           FUSE_GIN.heads == 4 && !useEdge && p.kvPack && approxAllowed(2) && !fp8Asked90() &&
#if LF_AF2_SEER16 != 0 && !defined(LF_AF3_MAIN_TU)
           L >= LF_FL16_SEER_MIN_N && L <= seer::MAX_N16 && !FUSE_GIN.k8 && !FUSE_GIN.q8 &&
#else
           L >= LF_FL16_SEER_MIN_N && L <= seer::MAX_N16 && !FUSE_GIN.k8 && !FUSE_GIN.q8 && tgHaccHost &&
#endif
           (LF_FL16_SEER_BYTES != 0 || !p.q16b)) {
    auto& sm = seer::metaDev16();
    p.seerQ = sm.qMean;
    p.seerK = reinterpret_cast<uint16_t*>(sm.kMean);
    p.seerT = (L + 63) / 64;
    fl90::SEER_READY = sm.qMean != nullptr;
  }
#endif
#endif
#endif
  { static const int pf = 1; p.pf = pf; }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  { static const int ef = -1;
    p.edgeFirst = ef >= 0 ? (ef != 0) : (sms == 114 && L >= 257 && L <= 272); }
  const unsigned grid = (unsigned)std::min((p.tiles + LayTG::R - 1) / LayTG::R, sms);
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  static_assert(LF_STREAM_PACK_MIN >= 385, "toutGin90K has no 8-bit form for packed values under 385 tokens");
  if (prodE8 && !(FUSE_GIN.k8 && FUSE_GIN.q8 && lm == 3 && goE8 && qkvE8 && !useEdge)) {
    fprintf(stderr, "tout90::runGatedGin: prodE8 armed without QKV_E8/no-edge path\n"); lfExit(1);
  }
  tu_launchToutGin(FUSE_GIN.k8 && FUSE_GIN.q8, tgHaccHost, lm, tgK136, goE8, qkvE8, p, grid, STREAM, ((trunkPdlMask() & 2) != 0) && pdlUse(), prodE8);
#else
  if (FUSE_GIN.k8 && FUSE_GIN.q8) {
    if (tgK136) {
      static LF_TLS bool a = false;
      if (!a) { smemAttrNamed((toutGin90K<true, true, 3, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K8<3,K136>"); a = true; }
      trunkPdlLaunch<1>(toutGin90K<true, true, 3, true>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    } else {
      static LF_TLS bool attr8 = false;
      if (!attr8) { smemAttrNamed((toutGin90K<true, true, 0>), (size_t)LayTG::SMEM, "tout90::toutGin90K8");
                    smemAttrNamed((toutGin90K<true, true, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90K8");
                    smemAttrNamed((toutGin90K<true, true, 3>), (size_t)LayTG::SMEM, "tout90::toutGin90K8"); attr8 = true; }
      if (lm == 3)      trunkPdlLaunch<1>(toutGin90K<true, true, 3>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      else if (lm == 2) trunkPdlLaunch<1>(toutGin90K<true, true, 2>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      else              trunkPdlLaunch<1>(toutGin90K<true, true, 0>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    }
  } else {
    if (tgK136) {
      static LF_TLS bool a = false;
      if (!a) { smemAttrNamed((toutGin90K<false, false, 3, true>), (size_t)LayTG::SMEM, "tout90::toutGin90K16<3,K136>"); a = true; }
      trunkPdlLaunch<1>(toutGin90K<false, false, 3, true>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    } else {
      static LF_TLS bool attr16 = false;
      if (!attr16) { smemAttrNamed((toutGin90K<false, false, 0>), (size_t)LayTG::SMEM, "tout90::toutGin90K16");
                     smemAttrNamed((toutGin90K<false, false, 2>), (size_t)LayTG::SMEM, "tout90::toutGin90K16");
                     smemAttrNamed((toutGin90K<false, false, 3>), (size_t)LayTG::SMEM, "tout90::toutGin90K16"); attr16 = true; }
      if (lm == 3)      trunkPdlLaunch<1>(toutGin90K<false, false, 3>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      else if (lm == 2) trunkPdlLaunch<1>(toutGin90K<false, false, 2>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
      else              trunkPdlLaunch<1>(toutGin90K<false, false, 0>, dim3(grid), dim3(LayTG::NTHR), (size_t)LayTG::SMEM, p);
    }
  }
#endif
  FUSE_GIN.done = true;
  return true;
}
#else
;
#endif
#endif

// ---- fused toutg90K(out, prod_T = triContractTN(b, a)) + tin90K(in, T=true, bf16 planes) for 16-bit --no-fp8 (AF3_TOUT_TIN16=0 off):
// Eliminates the full pair_new HBM read (70 MB/call at 522 tokens) between triangleOutgoing and triangleIncoming!
// Uses full 64 KB stages (sP[2] 32 KB + sProd/sY[2] 32 KB) + 160 KB resident sWo+sWin = 224 KB <= 227 KB,
// streaming only sWg (32 KB shared by both WGs = 16 KB/tile from L2) into sWgAll during LN_in(sP). 0 spills, bit-identical!
struct FuseTin16 {
  bool want = false, done = false;
  const float *g_in = nullptr, *b_in = nullptr, *mask = nullptr;
  const half *packedWin = nullptr;
  __nv_bfloat16 *a16 = nullptr, *b16 = nullptr;
  int L = 0, Lp = 0;
  bool out8 = false;
  uint8_t *a8 = nullptr, *b8 = nullptr;
  bool use3wg = false;           // (packedWin holds packed4iFolded64's order, for toutgtin3wg.cuh)
};
inline LF_TLS FuseTin16 FUSE_TIN16;

struct LayTT16 {
  static constexpr int R = 2, NST = 2, WSLOT = 32768;
  static constexpr int SPROD_O = 0;            // 65,536 (R=2 * NST=2 * 16 KB double-buffered sProd/sOut)
  static constexpr int SP_O    = 65536;        // 32,768 (WG0: 64K..80K, WG1: 80K..96K)
  static constexpr int WG_O    = 98304;        // 32,768 (resident Wg — zero per-iter reload!)
  static constexpr int WO_O    = 131072;       // 32,768 (resident Wo)
  static constexpr int WIN_O   = 163840;       // 65,536 (2-slot 32 KB streaming ring for Win)
  static constexpr int BAR_O   = 229376;       // 12 barriers (96 B, padded to 128 B)
  static constexpr int AF_O    = BAR_O + 128;  // 229,504: sOb (512) + sGb (256) + sGin (512) + sBin (512) = 1,792 B
  static constexpr int SMEM    = AF_O + 1792;  // 231,296 <= 232,448
  static constexpr int NTHR    = R * 128;
};
static_assert(LayTT16::SMEM <= 232448, "toutgTin90K16 shared memory");

struct ParamsTT16 {
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwin, ma, mb, maE, mbE;
  const float *gc, *bc, *gi, *bi, *g_in, *b_in, *mask;
  const uint8_t* prodPtr;
  uint16_t *a, *b;
  int L, Lp, bodyCols, bodyTiles, edgeTiles, tiles;
  uint32_t bfMask = 0xffffffffu;
};

// the same on three consumer warpgroups (toutgtin3wg.cuh), 132 SMs or more. OpenBind-0 trunk, H100: --no-fp8 -1.0 to -2.0% at 512 to
// 1,400 tokens; --no-fp8 --approx level at 512, -0.4 to -0.9% from 600; -1.2% at 400 when LF_TT16_3WG_MIN=384
#ifndef LF_TT16_3WG
#define LF_TT16_3WG 1
#endif
#ifndef LF_TT16_3WG_MIN
#define LF_TT16_3WG_MIN 384
#endif
struct LayTT16_3 {
  static constexpr int R = 3;
  static constexpr int F_O    = 229376;            // 1,024 (128 f32 sOb + 64 u32 sGb; slabs/weights/Win ring offsets at kernel top)
  static constexpr int BAR_O  = 230400;            // 15 mbarriers = 120 B (<= 160 B before SMEM)
  static constexpr int SMEM   = 230560;            // <= 232,448
  static constexpr int NTHR   = (R + 1) * 128;
};
static_assert(LayTT16_3::SMEM <= 232448, "toutgTin90K16_3WG shared memory");

struct ParamsTT16_3 {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *ob, *gb, *mask;
  int L, Lp, tilesRow, tiles;
  uint32_t bfMask = 0xffffffffu;   // (--approx: as ParamsTT16)
};

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
template <bool EDGE, bool FOLD = false, bool HACC = false, bool OUT8 = false>
__global__ void __launch_bounds__(256, 1) toutgTin90K16(const __grid_constant__ ParamsTT16 p)
#if LF_OWN(4)
{
#if LF_GIN90
  using namespace tr90;
  constexpr int R = LayTT16::R, NST = LayTT16::NST;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWgAll = smem + LayTT16::WG_O;
  uint8_t* sWo    = smem + LayTT16::WO_O;
  uint8_t* sWin   = smem + LayTT16::WIN_O;
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + LayTT16::BAR_O);
  uint64_t* fullProd = fullP + R;              // R * NST = 4
  uint64_t* wBarG    = fullProd + R * NST;     // 1
  uint64_t* wBarO    = wBarG + 1;              // 1
  uint64_t* wInFull  = wBarO + 1;              // 2
  uint32_t* wDone    = reinterpret_cast<uint32_t*>(wInFull + 2); // 2 (8 B)
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  float* sOb   = reinterpret_cast<float*>(smem + LayTT16::AF_O);
  uint32_t* sGb = reinterpret_cast<uint32_t*>(smem + LayTT16::AF_O + 512);
  float* sGin  = reinterpret_cast<float*>(smem + LayTT16::AF_O + 768);
  float* sBin  = sGin + tout90::C;
#if (!defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST) && (!defined(AF3_TOUTG_BFG) || AF3_TOUTG_BFG)
  constexpr bool BFG = FOLD && !HACC;
#else
  constexpr bool BFG = false;
#endif
  if (tid < tout90::C) {
    if constexpr (!FOLD) { sGin[tid] = p.g_in[tid]; sBin[tid] = p.b_in[tid]; }
    else sOb[tid] = p.bc[tid];
  } else if constexpr (FOLD) {
    if (tid < tout90::C + 64) {
      const int c = 2 * (tid - tout90::C);
      sGb[c / 2] = BFG ? packB(0.5f * p.bi[c], 0.5f * p.bi[c + 1]) : packH(0.5f * p.bi[c], 0.5f * p.bi[c + 1]);
    }
  }
  const int stride = (int)gridDim.x * R, first0 = (int)blockIdx.x, first = first0 + wg * (int)gridDim.x;
  const int maxIter = first0 < p.tiles ? (p.tiles - first0 + stride - 1) / stride : 0;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  uint64_t polFirst, polLast;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(polFirst));
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(polLast));
  auto tma3Hint = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
  };
  auto store3Hint = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
  };
  auto issueWin = [&](int pc, int sl) {
    const uint32_t dst = su(sWin) + (uint32_t)sl * LayTT16::WSLOT;
    barExpect(wInFull + sl, 32768);
    tma3Hint(dst,         &p.mwin, wInFull + sl, 0,  128 * pc, 0, polLast);
    tma3Hint(dst + 16384, &p.mwin, wInFull + sl, 64, 128 * pc, 0, polLast);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n prefetch.tensormap [%2];\n prefetch.tensormap [%3];\n prefetch.tensormap [%4];\n prefetch.tensormap [%5];\n prefetch.tensormap [%6];\n"
                 :: "l"(&p.mprod), "l"(&p.mprodE), "l"(&p.mp), "l"(&p.mpE), "l"(&p.mwo), "l"(&p.mwg), "l"(&p.mwin));
    for (int s = 0; s < R; ++s) barInit(fullP + s, 1);
    for (int s = 0; s < R * NST; ++s) barInit(fullProd + s, 1);
    barInit(wBarG, 1); barInit(wBarO, 1);
    for (int s = 0; s < 2; ++s) { barInit(wInFull + s, 1); wDone[s] = 0u; }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBarG, 32768);
    tma3(su(sWgAll), &p.mwg, wBarG, 0, 0); tma3(su(sWgAll) + 16384, &p.mwg, wBarG, 64, 0);
    barExpect(wBarO, 32768);
    tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
    if (maxIter > 0) {
      issueWin(0, 0);
      issueWin(1, 1);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if constexpr (EDGE) {
    const int pad = p.bodyCols * 64 + 16;
    if (pad < p.Lp) {
      if constexpr (OUT8) {
        uint8_t* a8 = reinterpret_cast<uint8_t*>(p.a);
        uint8_t* b8 = reinterpret_cast<uint8_t*>(p.b);
        for (int k = blockIdx.x * 256 + tid; k < tout90::C * p.L; k += gridDim.x * 256) {
          const size_t offset = ((size_t)(k / tout90::C) + (size_t)(k % tout90::C) * p.Lp) * p.Lp + pad;
          *reinterpret_cast<uint4*>(a8 + offset) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(b8 + offset) = make_uint4(0, 0, 0, 0);
        }
      } else {
        for (int k = blockIdx.x * 256 + tid; k < tout90::C * p.L; k += gridDim.x * 256) {
          const size_t offset = ((size_t)(k / tout90::C) + (size_t)(k % tout90::C) * p.Lp) * p.Lp + pad;
          *reinterpret_cast<uint4*>(p.a + offset) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(p.a + offset + 8) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(p.b + offset) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(p.b + offset + 8) = make_uint4(0, 0, 0, 0);
        }
      }
    }
  }
  const bool issuer = wiw == 0 && lane == 0;
  uint8_t* sP = smem + LayTT16::SP_O + wg * 16384;
  const uint32_t sPu = su(sP);

  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto issueP = [&](int k) {
    const int t = first + k * stride;
    barExpect(fullP + wg, 16384);
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        const int j = (t - p.bodyTiles) * 4, i0 = p.bodyCols * 64;
        load3(sPu, &p.mpE, fullP + wg, 0, i0, j);
        load3(sPu + 8192u, &p.mpE, fullP + wg, 64, i0, j);
        return;
      }
    }
    const int j = t / p.bodyCols, i0 = (t % p.bodyCols) * 64;
    load3(sPu, &p.mp, fullP + wg, 0, j, i0);
    load3(sPu + 8192u, &p.mp, fullP + wg, 64, j, i0);
  };
  auto issueProd = [&](int k) {
    const int t = first + k * stride;
    const int ps = k & 1;
    const int bidx = wg * NST + ps;
    const uint32_t dst = su(smem + LayTT16::SPROD_O + bidx * 16384);
    barExpect(fullProd + bidx, 16384);
    if constexpr (EDGE) {
      if (t >= p.bodyTiles) {
        const int j = (t - p.bodyTiles) * 4, i0 = p.bodyCols * 64;
#pragma unroll
        for (int w = 0; w < 4; ++w) { tma3Hint(dst + w * 4096u, &p.mprodE, fullProd + bidx, i0, j + w, 0, polFirst); }
        return;
      }
    }
    const int j = t / p.bodyCols, i0 = (t % p.bodyCols) * 64;
    tma3Hint(dst, &p.mprod, fullProd + bidx, i0, j, 0, polFirst);
  };

  if (issuer && nIter > 0) {
    issueP(0);
    issueProd(0);
  }
  const uint64_t dwo = desc(su(sWo)), dwg = desc(su(sWgAll));
  const uint64_t dwin0 = desc(su(sWin)), dwin1 = desc(su(sWin) + LayTT16::WSLOT);
  const uint32_t wolo = (uint32_t)dwo, wohi = (uint32_t)(dwo >> 32);
  const uint32_t wglo = (uint32_t)dwg, wghi = (uint32_t)(dwg >> 32);
  const uint32_t winlo0 = (uint32_t)dwin0, winhi0 = (uint32_t)(dwin0 >> 32);
  const uint32_t winlo1 = (uint32_t)dwin1, winhi1 = (uint32_t)(dwin1 >> 32);
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  const uint32_t totWinSteps = (uint32_t)(4 * maxIter);
  auto releaseAndRefill = [&](uint32_t step) {
    const int sl = (int)(step & 1u);
    barSync(1 + wg);
    if (issuer) {
      uint32_t prev;
      asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;\n" : "=r"(prev) : "r"(su(wDone + sl)) : "memory");
      if ((prev & 1u) == 1u && step + 2u < totWinSteps) {
        issueWin((int)((step + 2u) & 3u), sl);
      }
    }
  };

  for (int k = 0; k < maxIter; ++k) {
    const bool active = (k < nIter);
    const int ps = k & 1;
    const int bidx = wg * NST + ps;
    const uint32_t sYu = su(smem + LayTT16::SPROD_O + bidx * 16384);
    const int t = first + k * stride;
    const bool isEdge = EDGE && (t >= p.bodyTiles);
    const int j = isEdge ? ((t - p.bodyTiles) * 4) : (t / p.bodyCols);
    const int i0 = isEdge ? (p.bodyCols * 64) : ((t % p.bodyCols) * 64);

    if (!active) {
      const uint32_t st0 = (uint32_t)(4 * k);
#pragma unroll
      for (uint32_t d = 0; d < 4; ++d) {
        const uint32_t st = st0 + d;
        const int sl = (int)(st & 1u);
        barWait(wInFull + sl, (st >> 1) & 1u);
        releaseAndRefill(st);
      }
      continue;
    }

    uint32_t g16[32];
    float accA[HACC ? 1 : 64];
    uint32_t accAH[HACC ? 32 : 1];
    barWait(fullP + wg, k & 1);
    uint32_t af[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[ks][0]), "=r"(af[ks][1]), "=r"(af[ks][2]), "=r"(af[ks][3])
                     : "r"(sPu + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(af[ks][0]), a1 = bfhi(af[ks][0]), a2 = bflo(af[ks][2]), a3 = bfhi(af[ks][2]);
        const float b0 = bflo(af[ks][1]), b1 = bfhi(af[ks][1]), b2 = bflo(af[ks][3]), b3 = bfhi(af[ks][3]);
        sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (FOLD) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = packH(fmaf(bflo(af[ks][0]), rA, mArA), fmaf(bfhi(af[ks][0]), rA, mArA));
          af[ks][1] = packH(fmaf(bflo(af[ks][1]), rB, mBrB), fmaf(bfhi(af[ks][1]), rB, mBrB));
          af[ks][2] = packH(fmaf(bflo(af[ks][2]), rA, mArA), fmaf(bfhi(af[ks][2]), rA, mArA));
          af[ks][3] = packH(fmaf(bflo(af[ks][3]), rB, mBrB), fmaf(bfhi(af[ks][3]), rB, mBrB));
          fenceR4(af[ks]);
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
          const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
          af[ks][0] = packH(fmaf(fmaf(bflo(af[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(af[ks][0]), rA, mArA), g0.y, c0.y));
          af[ks][1] = packH(fmaf(fmaf(bflo(af[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(af[ks][1]), rB, mBrB), g0.y, c0.y));
          af[ks][2] = packH(fmaf(fmaf(bflo(af[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(af[ks][2]), rA, mArA), g1.y, c1.y));
          af[ks][3] = packH(fmaf(fmaf(bflo(af[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(af[ks][3]), rB, mBrB), g1.y, c1.y));
          fenceR4(af[ks]);
        }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(af[ks][0]) + bfhi(af[ks][0])) + (bflo(af[ks][2]) + bfhi(af[ks][2]));
        sb += (bflo(af[ks][1]) + bfhi(af[ks][1])) + (bflo(af[ks][3]) + bfhi(af[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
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
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gi + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bi + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gi + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bi + k0 + 8));
        af[ks][0] = packH(fmaf((bflo(af[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(af[ks][0]) - mA) * rA, g0.y, c0.y));
        af[ks][1] = packH(fmaf((bflo(af[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(af[ks][1]) - mB) * rB, g0.y, c0.y));
        af[ks][2] = packH(fmaf((bflo(af[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(af[ks][2]) - mA) * rA, g1.y, c1.y));
        af[ks][3] = packH(fmaf((bflo(af[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(af[ks][3]) - mB) * rB, g1.y, c1.y));
        fenceR4(af[ks]);
      }
#endif
    }
    if (k == 0) barWait(wBarG, 0);
    wgFence();
    if constexpr (HACC) chainRS128H(accAH, af, wglo, wghi);
    else chainRS<0, 16384>(accA, af, wglo, wghi);
    wgCommit();

    barWait(fullProd + bidx, (k >> 1) & 1);
    uint32_t fa[KS][4];
    {
      const int m = lane >> 3, r8 = lane & 7;
      if (isEdge) {
        const uint32_t baseE = sYu + wiw * 4096u + ((uint32_t)(m & 1) << 4);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                       : "r"(baseE + ch * 32u) : "memory");
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                       : "r"(sYu + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
        }
      }
      if (issuer && k + 1 < nIter) {
        if (k > 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueProd(k + 1);
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
        const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
        sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (FOLD) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          fa[ks][0] = packH(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
          fa[ks][1] = packH(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
          fa[ks][2] = packH(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
          fa[ks][3] = packH(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
          fenceR4(fa[ks]);
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int k0 = 16 * ks + 2 * q;
          const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gc + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bc + k0));
          const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gc + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bc + k0 + 8));
          fa[ks][0] = packH(fmaf(fmaf(bflo(fa[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][0]), rA, mArA), g0.y, c0.y));
          fa[ks][1] = packH(fmaf(fmaf(bflo(fa[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][1]), rB, mBrB), g0.y, c0.y));
          fa[ks][2] = packH(fmaf(fmaf(bflo(fa[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][2]), rA, mArA), g1.y, c1.y));
          fa[ks][3] = packH(fmaf(fmaf(bflo(fa[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][3]), rB, mBrB), g1.y, c1.y));
          fenceR4(fa[ks]);
        }
      }
#else
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
        sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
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
        const float2 g0 = __ldg(reinterpret_cast<const float2*>(p.gc + k0)), c0 = __ldg(reinterpret_cast<const float2*>(p.bc + k0));
        const float2 g1 = __ldg(reinterpret_cast<const float2*>(p.gc + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(p.bc + k0 + 8));
        fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
        fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
        fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
        fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
        fenceR4(fa[ks]);
      }
#endif
    }
    wgWait0();
    if constexpr (HACC) fenceU(accAH); else fenceF(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      if constexpr (HACC) {
        g16[2 * nb] = accAH[2 * nb];
        g16[2 * nb + 1] = accAH[2 * nb + 1];
      } else if constexpr (BFG) {
        g16[2 * nb] = packB(accA[4 * nb], accA[4 * nb + 1]);
        g16[2 * nb + 1] = packB(accA[4 * nb + 2], accA[4 * nb + 3]);
      } else {
        g16[2 * nb] = packH(accA[4 * nb], accA[4 * nb + 1]);
        g16[2 * nb + 1] = packH(accA[4 * nb + 2], accA[4 * nb + 3]);
      }
    }
    if (k == 0) barWait(wBarO, 0);
    wgFence();
    if constexpr (HACC) chainRS128H(accAH, fa, wolo, wohi);
    else chainRS<0, 16384>(accA, fa, wolo, wohi);
    wgCommit();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
#pragma unroll
    for (int gi = 0; gi < 32; ++gi) {
      uint32_t h, t;
      if constexpr (BFG) {
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x3F003F00u), "r"(sGb[4 * (gi >> 1) + q]));
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x3F003F00u));
      } else {
        if constexpr (FOLD) asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u), "r"(sGb[4 * (gi >> 1) + q]));
        else asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
        asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(t), "r"(0x38003800u));
      }
    }
#endif
    wgWait0();
    if constexpr (HACC) fenceU(accAH); else fenceF(accA);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);

    float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = nb0 + 1;
      const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * ks + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
      const uint32_t addr = sPu + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
      uint32_t x0a, x0b, x1a, x1b;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x0a), "=r"(x0b), "=r"(x1a), "=r"(x1b) : "r"(addr) : "memory");
      uint32_t n0, n1, n2, n3;
      if constexpr (BFG) {
        const float2 o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q), o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q);
        const uint32_t u0 = packB(accA[4 * nb0] + o0.x, accA[4 * nb0 + 1] + o0.y), u1 = packB(accA[4 * nb0 + 2] + o0.x, accA[4 * nb0 + 3] + o0.y);
        const uint32_t u2 = packB(accA[4 * nb1] + o1.x, accA[4 * nb1 + 1] + o1.y), u3 = packB(accA[4 * nb1 + 2] + o1.x, accA[4 * nb1 + 3] + o1.y);
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n0) : "r"(u0), "r"(g16[2 * nb0]), "r"(x0a));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n1) : "r"(u1), "r"(g16[2 * nb0 + 1]), "r"(x0b));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n2) : "r"(u2), "r"(g16[2 * nb1]), "r"(x1a));
        asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n3) : "r"(u3), "r"(g16[2 * nb1 + 1]), "r"(x1b));
      } else {
        const float2 g0a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0]));
        const float2 g0b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb0 + 1]));
        const float2 g1a = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1]));
        const float2 g1b = __half22float2(*reinterpret_cast<const __half2*>(&g16[2 * nb1 + 1]));
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
        float2 o0 = make_float2(0.f, 0.f), o1 = o0;
        if constexpr (FOLD) { o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q); o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q); }
        if constexpr (HACC) {
          const float2 a0a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0]));
          const float2 a0b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0 + 1]));
          const float2 a1a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1]));
          const float2 a1b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1 + 1]));
          n0 = packB(fmaf(a0a.x + o0.x, g0a.x, bflo(x0a)), fmaf(a0a.y + o0.y, g0a.y, bfhi(x0a)));
          n1 = packB(fmaf(a0b.x + o0.x, g0b.x, bflo(x0b)), fmaf(a0b.y + o0.y, g0b.y, bfhi(x0b)));
          n2 = packB(fmaf(a1a.x + o1.x, g1a.x, bflo(x1a)), fmaf(a1a.y + o1.y, g1a.y, bfhi(x1a)));
          n3 = packB(fmaf(a1b.x + o1.x, g1b.x, bflo(x1b)), fmaf(a1b.y + o1.y, g1b.y, bfhi(x1b)));
        } else {
          n0 = packB(fmaf(accA[4 * nb0] + o0.x, g0a.x, bflo(x0a)), fmaf(accA[4 * nb0 + 1] + o0.y, g0a.y, bfhi(x0a)));
          n1 = packB(fmaf(accA[4 * nb0 + 2] + o0.x, g0b.x, bflo(x0b)), fmaf(accA[4 * nb0 + 3] + o0.y, g0b.y, bfhi(x0b)));
          n2 = packB(fmaf(accA[4 * nb1] + o1.x, g1a.x, bflo(x1a)), fmaf(accA[4 * nb1 + 1] + o1.y, g1a.y, bfhi(x1a)));
          n3 = packB(fmaf(accA[4 * nb1 + 2] + o1.x, g1b.x, bflo(x1b)), fmaf(accA[4 * nb1 + 3] + o1.y, g1b.y, bfhi(x1b)));
        }
#else
        n0 = packB(bflo(x0a) + accA[4 * nb0] * sg(g0a.x), bfhi(x0a) + accA[4 * nb0 + 1] * sg(g0a.y));
        n1 = packB(bflo(x0b) + accA[4 * nb0 + 2] * sg(g0b.x), bfhi(x0b) + accA[4 * nb0 + 3] * sg(g0b.y));
        n2 = packB(bflo(x1a) + accA[4 * nb1] * sg(g1a.x), bfhi(x1a) + accA[4 * nb1 + 1] * sg(g1a.y));
        n3 = packB(bflo(x1b) + accA[4 * nb1 + 2] * sg(g1b.x), bfhi(x1b) + accA[4 * nb1 + 3] * sg(g1b.y));
#endif
      }
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(addr), "r"(n0), "r"(n1), "r"(n2), "r"(n3) : "memory");
      fa[ks][0] = n0; fa[ks][1] = n1; fa[ks][2] = n2; fa[ks][3] = n3;
      const float a0 = bflo(n0), a1 = bfhi(n0), a2 = bflo(n2), a3 = bfhi(n2);
      const float b0 = bflo(n1), b1 = bfhi(n1), b2 = bflo(n3), b3 = bfhi(n3);
      sa += (a0 + a1) + (a2 + a3);
      sb += (b0 + b1) + (b2 + b3);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
      va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
      vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
#endif
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      if (isEdge) { store3Hint(&p.mpE, sPu, 0, i0, j, polFirst); store3Hint(&p.mpE, sPu + 8192u, 64, i0, j, polFirst); }
      else        { store3Hint(&p.mp,  sPu, 0, j, i0, polFirst); store3Hint(&p.mp,  sPu + 8192u, 64, j, i0, polFirst); }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
    const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
    if constexpr (FOLD) {
      const float mArA = fmaf(-mA, rA, 0.25f), mBrB = fmaf(-mB, rB, 0.25f);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        fa[ks][0] = packH(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
        fa[ks][1] = packH(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
        fa[ks][2] = packH(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
        fa[ks][3] = packH(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
        fenceR4(fa[ks]);
      }
    } else {
      const float mArA = -mA * rA, mBrB = -mB * rB;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int k0 = 16 * ks + 2 * q;
        const float2 g0 = *reinterpret_cast<const float2*>(sGin + k0), c0 = *reinterpret_cast<const float2*>(sBin + k0);
        const float2 g1 = *reinterpret_cast<const float2*>(sGin + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBin + k0 + 8);
        fa[ks][0] = packH(fmaf(fmaf(bflo(fa[ks][0]), rA, mArA), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][0]), rA, mArA), g0.y, c0.y));
        fa[ks][1] = packH(fmaf(fmaf(bflo(fa[ks][1]), rB, mBrB), g0.x, c0.x), fmaf(fmaf(bfhi(fa[ks][1]), rB, mBrB), g0.y, c0.y));
        fa[ks][2] = packH(fmaf(fmaf(bflo(fa[ks][2]), rA, mArA), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][2]), rA, mArA), g1.y, c1.y));
        fa[ks][3] = packH(fmaf(fmaf(bflo(fa[ks][3]), rB, mBrB), g1.x, c1.x), fmaf(fmaf(bfhi(fa[ks][3]), rB, mBrB), g1.y, c1.y));
        fenceR4(fa[ks]);
      }
    }
#else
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
      const float2 g0 = *reinterpret_cast<const float2*>(sGin + k0), c0 = *reinterpret_cast<const float2*>(sBin + k0);
      const float2 g1 = *reinterpret_cast<const float2*>(sGin + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBin + k0 + 8);
      fa[ks][0] = packH(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
      fa[ks][1] = packH(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
      fa[ks][2] = packH(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
      fa[ks][3] = packH(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
      fenceR4(fa[ks]);
    }
#endif
    const int colJ = j + (isEdge ? wiw : 0);
    const int iA = i0 + (isEdge ? 0 : 16 * wiw) + g, iB = iA + 8;
    float mkA = 0.f, mkB = 0.f;
    if (colJ < p.L) {
      if (iA < p.L) mkA = p.mask ? p.mask[(size_t)iA * p.L + colJ] : 1.f;
      if (iB < p.L) mkB = p.mask ? p.mask[(size_t)iB * p.L + colJ] : 1.f;
    }

    const uint32_t st0 = (uint32_t)(4 * k);
    auto packPiece = [&](auto tag, auto& acc) {
      constexpr int piece = decltype(tag)::value;
      constexpr int blk = piece / 2, off = (piece & 1) * 8;
      constexpr bool doStore = (piece & 1);
      if constexpr (HACC) fenceU(acc); else fenceF(acc);
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
      if constexpr (piece == 0) {
        if (issuer && k + 1 < nIter) {
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          issueP(k + 1);
        }
      }
      if constexpr (!OUT8 && piece == 2) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + wg);
      }
      if constexpr (OUT8) {
        const float* gates = acc + 32;
        const uint32_t hmAB = packH(0.5f * mkA, 0.5f * mkB);
        // Mask post-pack in 32-bit (NOT pre-pack uint16_t): ptxas 12.8 drops the low-half LOP3 during PRMT fusion!
        const uint32_t keep32 = (mkA != 0.f ? 0x00FF00FFu : 0u) | (mkB != 0.f ? 0xFF00FF00u : 0u);
        const uint32_t sA = sYu + (uint32_t)(blk * 8192);
#pragma unroll
        for (int n4 = 0; n4 < 8; n4 += 4) {
          uint32_t pk[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m, nbb = nb ^ 1;
            auto gateE8 = [](float p0, float p1, float g0, float g1, uint32_t hm) -> uint16_t {
              uint32_t h, t, r;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(packH(g0, g1)), "r"(0x38003800u));
              asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
              asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packH(p0, p1)), "r"(t));
              uint16_t e;
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
              return e;
            };
            const uint16_t ea = gateE8(acc[4 * nb],      acc[4 * nb + 2],      gates[4 * nb],      gates[4 * nb + 2],      hmAB);
            const uint16_t eb = gateE8(acc[4 * nbb + 1], acc[4 * nbb + 3],     gates[4 * nbb + 1], gates[4 * nbb + 3],     hmAB);
            pk[m] = ((uint32_t)ea | ((uint32_t)eb << 16)) & keep32;
          }
          const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
          const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (isEdge ? 0u : ((ch >> 1) & 3u)));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sA + at + 256u * (uint32_t)(off + n4)), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
        }
      } else if constexpr (HACC) {
        const uint32_t* gatesH = acc + 16;
        const uint32_t hmA = packH(0.5f * mkA, 0.5f * mkA), hmB = packH(0.5f * mkB, 0.5f * mkB);
        auto gate2h = [](uint32_t v, uint32_t gg, uint32_t hm) {
          uint32_t t, r;
          asm("{\n .reg .b32 h;\n mul.rn.f16x2 h, %1, %2;\n tanh.approx.f16x2 %0, h;\n}\n" : "=r"(t) : "r"(gg), "r"(0x38003800u));
          asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(v), "r"(t));
          return r;
        };
#pragma unroll
        for (int n4 = 0; n4 < 8; n4 += 4) {
          uint32_t hA[4], hB[4], pA[4], pB[4], nan = 0;   // (nan: a NaN is 0x7fff here and rounds to -0, the one value whose sign the rounding flips: put back below)
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m;
            hA[m] = (mkA != 0.f) ? gate2h(acc[2 * nb],     gatesH[2 * nb],     hmA) : 0u;
            hB[m] = (mkB != 0.f) ? gate2h(acc[2 * nb + 1], gatesH[2 * nb + 1], hmB) : 0u;
          }
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            uint32_t a16, b16;
            asm("prmt.b32 %0, %1, %2, 0x7610;" : "=r"(a16) : "r"(hA[m]), "r"(hA[m ^ 1]));
            asm("prmt.b32 %0, %1, %2, 0x7610;" : "=r"(b16) : "r"(hB[m]), "r"(hB[m ^ 1]));
            const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&a16));
            const float2 fb2 = __half22float2(*reinterpret_cast<const __half2*>(&b16));
            auto maskBf2 = [&](uint32_t u) -> uint32_t {
              if (p.bfMask == 0xffffffffu) return u;
              const uint32_t r = (u + 0x00010001u + ((u >> 2) & 0x00010001u)) & p.bfMask; nan |= r ^ u; return r;
            };
            pA[m] = maskBf2(packB(fa2.x, fa2.y));
            pB[m] = maskBf2(packB(fb2.x, fb2.y));
          }
          if (nan & 0x80008000u) pA[0] = 0x7fff7fffu;
          const uint32_t chLoc = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
          const uint32_t ch = 4u * (uint32_t)(off + n4) + chLoc;
          const uint32_t rowBase = sYu + ((mrow & 1) ? 8192u : 0u) + ch * 128u;
          const uint32_t colA = (2u * wiw) ^ (isEdge ? 0u : (chLoc & 7u));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * colA), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * (colA ^ 1u)), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
        }
      } else {
        const float* gates = acc + 32;
        const uint32_t hmA = packB(0.5f * mkA, 0.5f * mkA), hmB = packB(0.5f * mkB, 0.5f * mkB);
#pragma unroll
        for (int n4 = 0; n4 < 8; n4 += 4) {
          uint32_t pA[4], pB[4], nan = 0;   // (nan: as below: the rounding flips a sign only on a NaN)
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int nb = n4 + m, nbb = nb ^ 1;
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
            auto gate2 = [](float p0, float p1, float g0, float g1, uint32_t hm) {
              uint32_t t, r;
              asm("{\n .reg .b32 h;\n mul.rn.bf16x2 h, %1, %2;\n tanh.approx.bf16x2 %0, h;\n}\n" : "=r"(t) : "r"(packB(g0, g1)), "r"(0x3F003F00u));
              asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(t) : "r"(t), "r"(hm));
              asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packB(p0, p1)), "r"(t));
              return r;
            };
            auto maskBf2 = [&](uint32_t u) -> uint32_t {
              if (p.bfMask == 0xffffffffu) return u;
              const uint32_t r = (u + 0x00010001u + ((u >> 2) & 0x00010001u)) & p.bfMask; nan |= r ^ u; return r;
            };
            pA[m] = (mkA != 0.f) ? maskBf2(gate2(acc[4 * nb], acc[4 * nbb + 1], gates[4 * nb], gates[4 * nbb + 1], hmA)) : 0u;
            pB[m] = (mkB != 0.f) ? maskBf2(gate2(acc[4 * nb + 2], acc[4 * nbb + 3], gates[4 * nb + 2], gates[4 * nbb + 3], hmB)) : 0u;
#else
            pA[m] = (mkA != 0.f) ? packB(acc[4 * nb] * sg(gates[4 * nb]) * mkA, acc[4 * nbb + 1] * sg(gates[4 * nbb + 1]) * mkA) : 0u;
            pB[m] = (mkB != 0.f) ? packB(acc[4 * nb + 2] * sg(gates[4 * nb + 2]) * mkB, acc[4 * nbb + 3] * sg(gates[4 * nbb + 3]) * mkB) : 0u;
#endif
          }
          if (nan & 0x80008000u) pA[0] = 0x7fff7fffu;
          const uint32_t chLoc = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
          const uint32_t ch = 4u * (uint32_t)(off + n4) + chLoc;
          const uint32_t rowBase = sYu + ((mrow & 1) ? 8192u : 0u) + ch * 128u;
          const uint32_t colA = (2u * wiw) ^ (isEdge ? 0u : (chLoc & 7u));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * colA), "r"(pA[0]), "r"(pA[1]), "r"(pA[2]), "r"(pA[3]) : "memory");
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(rowBase + 16u * (colA ^ 1u)), "r"(pB[0]), "r"(pB[1]), "r"(pB[2]), "r"(pB[3]) : "memory");
        }
      }
      if constexpr (doStore) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          if constexpr (OUT8) {
            const uint32_t sA = sYu + (uint32_t)(blk * 8192);
            store3(isEdge ? &p.maE : &p.ma, sA,         i0, j, 64 * blk);
            store3(isEdge ? &p.mbE : &p.mb, sA + 4096u, i0, j, 64 * blk);
          } else {
            store3(isEdge ? &p.maE : &p.ma, sYu, i0, j, 64 * blk);
            store3(isEdge ? &p.mbE : &p.mb, sYu + 8192u, i0, j, 64 * blk);
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    };

    if constexpr (HACC) {
      uint32_t accBH[32];
      barWait(wInFull + 0, (st0 >> 1) & 1u);
      wgFence();
      chainRS128H(accAH, fa, winlo0, winhi0); wgCommit();
      barWait(wInFull + 1, ((st0 + 1u) >> 1) & 1u);
      wgFence();
      chainRS128H(accBH, fa, winlo1, winhi1); wgCommit();
      wgWait1();
      releaseAndRefill(st0 + 0u);
      packPiece(std::integral_constant<int, 0>{}, accAH);
      barWait(wInFull + 0, ((st0 + 2u) >> 1) & 1u);
      wgFence();
      chainRS128H(accAH, fa, winlo0, winhi0); wgCommit();
      wgWait1();
      releaseAndRefill(st0 + 1u);
      packPiece(std::integral_constant<int, 1>{}, accBH);
      barWait(wInFull + 1, ((st0 + 3u) >> 1) & 1u);
      wgFence();
      chainRS128H(accBH, fa, winlo1, winhi1); wgCommit();
      wgWait1();
      releaseAndRefill(st0 + 2u);
      packPiece(std::integral_constant<int, 2>{}, accAH);
      wgWait0();
      releaseAndRefill(st0 + 3u);
      packPiece(std::integral_constant<int, 3>{}, accBH);
    } else {
      float accB[64];
      barWait(wInFull + 0, (st0 >> 1) & 1u);
      wgFence();
      chainRS<0, 16384>(accA, fa, winlo0, winhi0); wgCommit();
      barWait(wInFull + 1, ((st0 + 1u) >> 1) & 1u);
      wgFence();
      chainRS<0, 16384>(accB, fa, winlo1, winhi1); wgCommit();
      wgWait1();
      releaseAndRefill(st0 + 0u);
      packPiece(std::integral_constant<int, 0>{}, accA);
      barWait(wInFull + 0, ((st0 + 2u) >> 1) & 1u);
      wgFence();
      chainRS<0, 16384>(accA, fa, winlo0, winhi0); wgCommit();
      wgWait1();
      releaseAndRefill(st0 + 1u);
      packPiece(std::integral_constant<int, 1>{}, accB);
      barWait(wInFull + 1, ((st0 + 3u) >> 1) & 1u);
      wgFence();
      chainRS<0, 16384>(accB, fa, winlo1, winhi1); wgCommit();
      wgWait1();
      releaseAndRefill(st0 + 2u);
      packPiece(std::integral_constant<int, 2>{}, accA);
      wgWait0();
      releaseAndRefill(st0 + 3u);
      packPiece(std::integral_constant<int, 3>{}, accB);
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
#else
;
#endif
#else
LF_H90_LAUNCH(void tu_launchToutTin16(bool useEdge, bool fold, bool ttHacc, const ParamsTT16& p, unsigned grid, cudaStream_t stream, bool usePdl, bool out8 = false));
LF_H90_LAUNCH(void tu_launchToutTin16_3(const ParamsTT16_3& p, bool hacc, unsigned grid, cudaStream_t stream, bool usePdl));
#endif

#if !defined(LF_TOUT90_TU)
// the three-warpgroup form takes whole 64-column tiles: a narrow last column (1 to 16) keeps the edge tiles when LF_TT16_3WG_MIN >= 512
inline bool tt16ThreeWg(int L, int Lp) {
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  return LF_TT16_3WG && sms >= 132 && L >= LF_TT16_3WG_MIN &&
         (LF_TT16_3WG_MIN < 512 || !((L % 64) >= 1 && (L % 64) <= 16)) &&
         (L + 63) / 64 == (Lp + 63) / 64;
}
inline bool canFuseTin16(int L, int Lp) {
  static const bool hopper = hopperKernels();
  return hopper && FUSE_TIN16.want && FUSE_TIN16.L == L && FUSE_TIN16.Lp == Lp && L >= h90TriMin() && (Lp % 16) == 0;
}

LF_ONCE_P bool runGatedTin16(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                          const half* Wout, const half* Wg, float* pair, int L, int Lp,
                          const float* ob = nullptr, const float* gb = nullptr)
#if LF_BODY_P
{
  const bool out8 = FUSE_TIN16.out8;
  if (!canFuseTin16(L, Lp)) return false;
  if (out8 ? (!FUSE_TIN16.a8 || !FUSE_TIN16.b8) : (!FUSE_TIN16.a16 || !FUSE_TIN16.b16)) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  if (FUSE_TIN16.use3wg) {
    const Folded fo = foldLn(Wout, gc, bc, ob), fg = foldLn(Wg, gi, bi, gb);
    static LF_TLS std::tuple<const void*, const void*, int, int, uint64_t> lastZero{};
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { lastZero = {}; }), true);
    (void)hookZ;
    const auto curZ = std::make_tuple((const void*)FUSE_TIN16.a16, (const void*)FUSE_TIN16.b16, L, Lp, SCRATCH_RELEASES);
    if (curZ != lastZero) {
      if (L < Lp) {
        CK(cudaMemsetAsync(FUSE_TIN16.a16, 0, plane * C * 2, STREAM));
        CK(cudaMemsetAsync(FUSE_TIN16.b16, 0, plane * C * 2, STREAM));
      }
      lastZero = curZ;
    }
    ParamsTT16_3 p{};
    p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                         { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mp    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                         { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    auto weight = [&](const half* w, int rows) {
      return tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, { (uint64_t)C, (uint64_t)rows, 1 }, { (uint64_t)C * 2, (uint64_t)rows * C * 2 },
                        { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    };
    p.mwo = weight(fo.w, C); p.mwg = weight(fg.w, C); p.mwin = weight(FUSE_TIN16.packedWin, 512);
    p.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                      { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                      { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.ob = fo.bias; p.gb = fg.bias; p.mask = FUSE_TIN16.mask;
    p.L = L; p.Lp = Lp; p.tilesRow = (Lp + 63) / 64; p.tiles = L * p.tilesRow;
    p.bfMask = lfmath::allowApprox() ? 0xfffcfffcu : 0xffffffffu;
    static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
    tu_launchToutTin16_3(p, fl90::trunkHacc16(), (unsigned)std::min((p.tiles + LayTT16_3::R - 1) / LayTT16_3::R, sms), STREAM, ((trunkPdlMask() & 2) != 0) && pdlUse());
    FUSE_TIN16.done = true;
    return true;
  }
#endif
  const bool useEdge = (L % 64) >= 1 && (L % 64) <= 16;
  ParamsTT16 p{};
  p.mprod  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                        { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mp     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const uint64_t fast = C * 2, slow = fast * (uint64_t)L;
  p.mpE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { slow, fast },
                        { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  constexpr bool fold = true;
#else
  constexpr bool fold = false;
#endif
  if (!fold && (ob || gb || out8)) return false;
  Folded fo{ nullptr, nullptr }, fg{ nullptr, nullptr };
  if (fold) { fo = foldLn(Wout, gc, bc, ob); fg = foldLn(Wg, gi, bi, gb); }
  p.mwo    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fold ? fo.w : ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fold ? fg.w : ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwin   = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, FUSE_TIN16.packedWin, { (uint64_t)C, 512, 1 }, { (uint64_t)C * 2, (uint64_t)512 * C * 2 },
                        { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (out8) {
    if (L < Lp) {
      static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed8;
      static LF_TLS const bool hookZ8 = (FORGET_HOOKS.push_back([] { zeroed8.clear(); }), true);
      (void)hookZ8;
      if (zeroed8.insert(std::make_tuple((const void*)FUSE_TIN16.a8, (const void*)FUSE_TIN16.b8, L, Lp)).second) {
        CK(cudaMemsetAsync(FUSE_TIN16.a8, 0, plane * C, STREAM));
        CK(cudaMemsetAsync(FUSE_TIN16.b8, 0, plane * C, STREAM));
      }
    }
    p.ma  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN16.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
    p.mb  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN16.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
    p.maE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN16.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                       { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mbE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN16.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                       { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.a = reinterpret_cast<uint16_t*>(FUSE_TIN16.a8); p.b = reinterpret_cast<uint16_t*>(FUSE_TIN16.b8);
  } else {
    p.ma  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mb  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.maE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.a16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mbE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, FUSE_TIN16.b16, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                       { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.a = reinterpret_cast<uint16_t*>(FUSE_TIN16.a16); p.b = reinterpret_cast<uint16_t*>(FUSE_TIN16.b16);
  }
  p.gc = gc; p.bc = fold ? fo.bias : bc; p.gi = gi; p.bi = fold ? fg.bias : bi; p.g_in = FUSE_TIN16.g_in; p.b_in = FUSE_TIN16.b_in; p.mask = FUSE_TIN16.mask;
  p.prodPtr = reinterpret_cast<const uint8_t*>(prodT);
  p.L = L; p.Lp = Lp;
  static const bool tt8Lcols = true;
  p.bodyCols = useEdge ? (L / 64) : (tt8Lcols ? ((L + 63) / 64) : ((Lp + 63) / 64));
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  static const int triBfMask = 1;
  p.bfMask = (lfmath::allowApprox() && triBfMask > 0) ? 0xfffcfffcu : 0xffffffffu;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned grid = (unsigned)std::min((p.tiles + LayTT16::R - 1) / LayTT16::R, sms);
#if LF_AF2_TT16_HACC && !defined(LF_AF3_MAIN_TU)
  const bool tt16Hacc = fl90::trunkHacc16() || (!out8 && approxAllowed(2) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD);
#else
  const bool tt16Hacc = fl90::trunkHacc16();
#endif
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  tu_launchToutTin16(useEdge, fold, tt16Hacc, p, grid, STREAM, ((trunkPdlMask() & 2) != 0) && pdlUse(), out8);
#else
  if (out8) {
    if (useEdge) {
      static LF_TLS bool a = false;
      if (!a) { smemAttrNamed((toutgTin90K16<true, true, false, true>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F,O8>"); a = true; }
      trunkPdlLaunch<1>(toutgTin90K16<true, true, false, true>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
    } else {
      static LF_TLS bool a = false;
      if (!a) { smemAttrNamed((toutgTin90K16<false, true, false, true>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F,O8>"); a = true; }
      trunkPdlLaunch<1>(toutgTin90K16<false, true, false, true>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
    }
  } else if (useEdge) {
#if LF_AF2_TT16_HACC && !defined(LF_AF3_MAIN_TU)
    if (fold && tt16Hacc) {
      static LF_TLS bool attrEH = false;
      if (!attrEH) { smemAttrNamed((toutgTin90K16<true, true, true>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F,H>"); attrEH = true; }
      trunkPdlLaunch<1>(toutgTin90K16<true, true, true>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
    } else
#endif
    {
      static LF_TLS bool attrE = false;
      if (!attrE) { smemAttrNamed((toutgTin90K16<true, false>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E>");
                    smemAttrNamed((toutgTin90K16<true, true>),  (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<E,F>"); attrE = true; }
      if (fold) trunkPdlLaunch<1>(toutgTin90K16<true, true>,  dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
      else      trunkPdlLaunch<1>(toutgTin90K16<true, false>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
    }
  } else {
#if LF_AF2_TT16_HACC && !defined(LF_AF3_MAIN_TU)
    if (fold && tt16Hacc) {
      static LF_TLS bool attrH = false;
      if (!attrH) { smemAttrNamed((toutgTin90K16<false, true, true>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F,H>"); attrH = true; }
      trunkPdlLaunch<1>(toutgTin90K16<false, true, true>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
    } else
#endif
    {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((toutgTin90K16<false, false>), (size_t)LayTT16::SMEM, "tout90::toutgTin90K16");
                   smemAttrNamed((toutgTin90K16<false, true>),  (size_t)LayTT16::SMEM, "tout90::toutgTin90K16<F>"); attr = true; }
      if (fold) trunkPdlLaunch<1>(toutgTin90K16<false, true>,  dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
      else      trunkPdlLaunch<1>(toutgTin90K16<false, false>, dim3(grid), dim3(LayTT16::NTHR), (size_t)LayTT16::SMEM, p);
    }
  }
#endif
  FUSE_TIN16.done = true;
  return true;
}
#else
;
#endif
#endif

// ---- fused toutg90K(out, prod_T = triContractTN(b, a)) + tin90K(in, T=true, e4m3 planes) for 8-bit path (AF3_TOUT_TIN8=0 off):
// Eliminates the full pair_new HBM read (70 MB/call at 522 tokens) between triangleOutgoing and triangleIncoming!
// Stores sWin8 in FP8 (64 KB, K-axis permuted for mma128e8 with separate power-of-2 scales scP/scG and UNFOLDED LN gamma/beta
// to preserve ligand accuracy), leaving 226 KB <= 227 KB with ALL weights resident (sWo 32 KB + sWg 32 KB + sWin8 64 KB) AND
// double-buffered sProd[2][2] (64 KB) + sP[2] (32 KB): zero weight reloads, zero per-tile __syncthreads, zero blk0->blk1 wait!
struct FuseTin8 {
  bool want = false, done = false;
  const float *g_in = nullptr, *b_in = nullptr, *mask = nullptr;
  const half *Wp = nullptr, *Wgate = nullptr;
  uint8_t *a8 = nullptr, *b8 = nullptr;
  int L = 0, Lp = 0;
  const uint8_t* win8 = nullptr;      // (tinE8Weight's, where toutgTin90K8H runs)
#if LF_AF2_TOUT_TIN8_E8
  const half* wpg = nullptr;
  const float* inBias = nullptr;
#endif
};
inline LF_TLS FuseTin8 FUSE_TIN8;

struct LayTT8 {
  static constexpr int R = 2, NST = 2;
  static constexpr int SPROD_O = 0;                         // R * NST * 16 KB = 64 KB
  static constexpr int SP_O    = R * NST * 16384;           // R * 16 KB = 32 KB
  static constexpr int WO_O    = SP_O + R * 16384;          // 32 KB (resident)
  static constexpr int WG_O    = WO_O + 32768;              // 32 KB (resident)
  static constexpr int WIN8_O  = WG_O + 32768;              // 64 KB (resident FP8 [512][128])
  static constexpr int BAR_O   = WIN8_O + 65536;            // (R + R*NST + 3) * 8 <= 128 B
  static constexpr int AF_O    = BAR_O + 128;               // sOb (512) + sGb (256) + sGin (512) + sBin (512) = 1792 B
  static constexpr int SMEM    = AF_O + 1792;               // 231,296 <= 232,448
  static constexpr int NTHR    = R * 128;
};
static_assert(LayTT8::SMEM <= 232448, "toutgTin90K8 shared memory");

struct LayTT8E8 {
  static constexpr int R = 2, NST = 2;
  static constexpr int SPROD_O = 0;                         // R * NST * 16 KB = 64 KB
  static constexpr int SP_O    = R * NST * 16384;           // R * NST * 16 KB = 64 KB (double-buffered sP)
  static constexpr int WO_O    = SP_O + R * NST * 16384;    // 16 KB (resident e4m3 Wout)
  static constexpr int WG_O    = WO_O + 16384;              // 16 KB (resident e4m3 Wg)
  static constexpr int WIN8_O  = WG_O + 16384;              // 64 KB (resident FP8 [512][128])
  static constexpr int BAR_O   = WIN8_O + 65536;            // (R*NST + R*NST + 3) * 8 = 88 <= 128 B
  static constexpr int AF_O    = BAR_O + 128;               // sOb (512) + sGb (256) + sGin (512) + sBin (512) = 1792 B
  static constexpr int SMEM    = AF_O + 1792;               // 231,296 <= 232,448
  static constexpr int NTHR    = R * 128;
};
static_assert(LayTT8E8::SMEM <= 232448, "toutgTin90K8 GO_E8 shared memory");

struct LayTT8E8R3 {
  static constexpr int R = 3, NST = 1;
  static constexpr int SPROD_O = 0;                         // 3 * 8 KB = 24 KB dedicated PROD_E8 sProd
  static constexpr int SOUT_O  = 24576;                     // 3 * 16 KB = 48 KB dedicated sOut for ma/mb
  static constexpr int SP_O    = 73728;                     // 3 * 16 KB = 48 KB sP
  static constexpr int WO_O    = 122880;                    // 16 KB (resident e4m3 Wout)
  static constexpr int WG_O    = 139264;                    // 16 KB (resident e4m3 Wg)
  static constexpr int WIN8_O  = 155648;                    // 64 KB (resident FP8 [512][128])
  static constexpr int BAR_O   = 221184;                    // (3 + 3 + 3) * 8 = 72 <= 128 B
  static constexpr int AF_O    = BAR_O + 128;               // 1792 B
  static constexpr int SMEM    = AF_O + 1792;               // 223,104 <= 232,448
  static constexpr int NTHR    = R * 128;
};
static_assert(LayTT8E8R3::SMEM <= 232448, "toutgTin90K8 GO_E8 R=3 shared memory");

struct ParamsTT8 {
  CUtensorMap mprod, mprodE, mp, mpE, mwo, mwg, mwin8, ma, mb, maE, mbE;
  const float *ob, *gb, *g_in, *b_in, *mask;
  const float4* scales;
  uint8_t *a, *b;
  int L, Lp, bodyCols, bodyTiles, edgeTiles, tiles;
  float e8hg = 0.f, e8io = 0.f;
  float* scalePtr = nullptr;
#if LF_AF2_TOUT_TIN8_E8
  const float4* inBias = nullptr;
  int scBase = 260;
#endif
};

// toutgTin90K8 with f16 sums, under --approx (touttin90h.cuh): three warpgroups, each with its own 16 KB of pair, 16 of product and 8 of planes
#ifndef LF_TT8H
#define LF_TT8H 1      // (build.sh af3 --define=LF_TT8H=0: f32 sums under --approx too)
#endif
// (the shortest input it takes, f16 sums and all. At 200 tokens 800 tiles are three waves of three a block over 132 SMs, as many waves
// as the edge kernel's 650 of two: warm, R10: -3% of OpenBind-0's trunk
// there, distances from --f32 level. --define=LF_TT8H_MIN=384: only from 384 tokens)
#ifndef LF_TT8H_MIN
#define LF_TT8H_MIN 193
#endif
template <bool DZ> struct LayTT8HImpl {
  static constexpr int R = DZ ? 2 : 3;
  static constexpr int P1_O = 40960;  // pair 16 KiB, product 16 KiB and output 8 KiB
  static constexpr int WG_SZ = P1_O + (DZ ? 16384 : 0);
  static constexpr int WO_O  = R * WG_SZ;        // e4m3, 16 KB
  static constexpr int WG_O  = WO_O + 16384;     // 16 KB
  static constexpr int WIN_O = WG_O + 16384;     // 64 KB
  static constexpr int F_O   = WIN_O + 65536;    // the two bias vectors, f16
  static constexpr int BAR_O = F_O + 1024;
  static constexpr int SMEM  = BAR_O + ((DZ ? 3 : 2) * R + 2) * 8 + 16;
  static constexpr int NTHR  = R * 128;
};
using LayTT8H = LayTT8HImpl<false>;
static_assert(LayTT8HImpl<true>::SMEM <= 232448, "toutgTin90K8H double-buffered pair shared memory");
static_assert(LayTT8H::SMEM <= 232448, "toutgTin90K8H shared memory");
struct ParamsTT8H {
  CUtensorMap mprod, mp, mwo, mwg, mwin, ma, mb;
  const float *ob, *gb, *mask;
  float* scalePtr;
  int L, Lp, tilesRow, tiles;
  float e8hg, e8io;
};

#if !defined(LF_TOUT90_TU)
__global__ void packWin8ColK(const half* __restrict__ wp, const half* __restrict__ wg, uint8_t* __restrict__ out, float* __restrict__ scalesF)
#if LF_OWN(0)
{
  // 512 blocks x 128 threads: one block per output row of [512][128], exact per-column 448/colMax e4m3 scale.
  const int row = blockIdx.x, k = threadIdx.x;
  const int piece = row >> 7, r128 = row & 127;
  const bool isGate = r128 >= 64;
  const int r64 = r128 & 63, col = piece * 64 + r64;
  const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  const float v = __half2float((isGate ? wg : wp)[(size_t)ch * 256 + col]);
  float mx = fabsf(v);
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  __shared__ float pm[4];
  if ((k & 31) == 0) pm[k >> 5] = mx;
  __syncthreads();
  const float colMax = fmaxf(fmaxf(pm[0], pm[1]), fmaxf(pm[2], pm[3]));
  const float sc = colMax > 0.f ? (448.f / colMax) : 1.f;
  const __nv_fp8_e4m3 e(v * sc);
  out[(size_t)row * 128 + k] = *reinterpret_cast<const uint8_t*>(&e);
  if (k == 0) {
    const int nbRaw = r64 >> 3, qVal = (r64 & 7) >> 1, isOdd = r64 & 1;
    const int nbSlot = isOdd ? (nbRaw ^ 1) : nbRaw;
    const int idx = (piece * 8 + nbSlot) * 4 + qVal;
    scalesF[idx * 4 + (isOdd ? 2 : 0) + (isGate ? 1 : 0)] = isGate ? (0.5f / sc) : (1.f / sc);
  }
}
#else
;
#endif

struct Win8 { uint8_t* w = nullptr; const float4* scales = nullptr; };
inline Win8 packedWin8(const half* Wp, const half* Wgate) {
  static LF_TLS std::map<std::pair<const half*, const half*>, Win8> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) { if (e.second.w) CK(cudaFreeAsync(e.second.w, STREAM)); } made.clear(); });
    hooked = true;
  }
  const auto key = std::make_pair(Wp, Wgate);
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  uint8_t* buf = nullptr;
  CK(keptMalloc(&buf, (size_t)512 * C + (size_t)512 * sizeof(float)));
  float* scalesF = reinterpret_cast<float*>(buf + (size_t)512 * C);
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packWin8ColK<<<512, C, 0, STREAM>>>(Wp, Wgate, buf, scalesF);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWin8ColK<<<512, C, 0, side>>>(Wp, Wgate, buf, scalesF);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = Win8{ buf, reinterpret_cast<const float4*>(scalesF) };
}
#if LF_AF2_TOUT_TIN8_E8 && !defined(LF_AF3_MAIN_TU)
__global__ void packWin8ColBiasedK(const half* __restrict__ wpg, const float* __restrict__ g_in,
                                   const float* __restrict__ b_in, const float* __restrict__ inBias,
                                   uint8_t* __restrict__ out, float* __restrict__ scalesF, float* __restrict__ biasF)
#if LF_OWN(3)
{
  const int row = blockIdx.x, k = threadIdx.x;
  const int piece = row >> 7, r128 = row & 127;
  const bool isGate = r128 >= 64;
  const int r64 = r128 & 63, col = piece * 64 + r64;
  const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  const float wRaw = __half2float(wpg[(size_t)ch * 512 + (isGate ? 256 : 0) + col]);
  const float v = wRaw * (g_in ? g_in[ch] : 1.f);
  float bTerm = wRaw * (b_in ? b_in[ch] : 0.f);
  float mx = fabsf(v);
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
    bTerm += __shfl_xor_sync(~0u, bTerm, o);
  }
  __shared__ float pm[4], pb[4];
  if ((k & 31) == 0) { pm[k >> 5] = mx; pb[k >> 5] = bTerm; }
  __syncthreads();
  const float colMax = fmaxf(fmaxf(pm[0], pm[1]), fmaxf(pm[2], pm[3]));
  const float bFold = pb[0] + pb[1] + pb[2] + pb[3];
  const float sc = colMax > 0.f ? (448.f / colMax) : 1.f;
  const __nv_fp8_e4m3 e(v * sc);
  out[(size_t)row * 128 + k] = *reinterpret_cast<const uint8_t*>(&e);
  if (k == 0) {
    const int nbRaw = r64 >> 3, qVal = (r64 & 7) >> 1, isOdd = r64 & 1;
    const int nbSlot = isOdd ? (nbRaw ^ 1) : nbRaw;
    const int idx = (piece * 8 + nbSlot) * 4 + qVal;
    const int slot = idx * 4 + (isOdd ? 2 : 0) + (isGate ? 1 : 0);
    scalesF[slot] = isGate ? (0.5f / sc) : (1.f / sc);
    const float b = (inBias ? inBias[(isGate ? 256 : 0) + col] : 0.f) + bFold;
    biasF[slot] = isGate ? (0.5f * b) : b;
  }
}
#else
;
#endif
struct Win8Biased { uint8_t* w = nullptr; const float4* scales = nullptr; const float4* bias = nullptr; };
inline Win8Biased packedWin8Biased(const half* wpg, const float* g_in, const float* b_in, const float* inBias) {
  using Key = std::tuple<const half*, const float*, const float*, const float*>;
  static LF_TLS std::map<Key, Win8Biased> made;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (auto& e : made) { if (e.second.w) CK(cudaFreeAsync(e.second.w, STREAM)); } made.clear(); });
    hooked = true;
  }
  const Key key{ wpg, g_in, b_in, inBias };
  auto it = made.find(key);
  if (it != made.end()) return it->second;
  uint8_t* buf = nullptr;
  CK(keptMalloc(&buf, (size_t)512 * C + (size_t)1024 * sizeof(float)));
  float* scalesF = reinterpret_cast<float*>(buf + (size_t)512 * C);
  float* biasF = scalesF + 512;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packWin8ColBiasedK<<<512, C, 0, STREAM>>>(wpg, g_in, b_in, inBias, buf, scalesF, biasF);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWin8ColBiasedK<<<512, C, 0, side>>>(wpg, g_in, b_in, inBias, buf, scalesF, biasF);
    CK(cudaStreamSynchronize(side));
  }
  return made[key] = Win8Biased{ buf, reinterpret_cast<const float4*>(scalesF), reinterpret_cast<const float4*>(biasF) };
}
#endif
// The incoming weight for touttin90h.cuh: packed4iFolded64<true>'s [512][128] f16 in e4m3 at scale 1, its K in packE8K's order. The kernel's
// operand is z + 1/4 with z a normed row (mean 0, |z|^2 near 128), so a row's rounding errors d add z.d + sum(d) / 4, and the second
// term is the same at every position. So from round-to-nearest each row steps to the neighbouring code that most lowers
// (128 / 127) |d|^2 + (1/16 - 1/127) (sum d)^2, until none does. A warp a row. (opus-55-opt-h100's tinPackE8CompWK)
// (an e4m3 value's index in increasing order, -126..126)
__host__ __device__ __forceinline__ int tinE8Idx(__nv_fp8_e4m3 e) { const int c = (int)e.__x; return (c & 0x80) ? -(c & 0x7F) : (c & 0x7F); }
__host__ __device__ __forceinline__ double tinE8Val(int i) {
  const int m = i < 0 ? -i : i, ex = m >> 3, f = m & 7;
  const double v = ex ? ldexp(1.0 + f * 0.125, ex - 7) : f * 0.001953125;
  return i < 0 ? -v : v;
}
__host__ __device__ __forceinline__ uint8_t tinE8Code(int i) { return (uint8_t)(i < 0 ? (0x80 | -i) : i); }
__global__ void __launch_bounds__(256) tinPackE8CompWK(const half* __restrict__ w, uint8_t* __restrict__ out)
#if LF_OWN(0)
{
  const int lane = threadIdx.x & 31, n = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const double kD = 128.0 / 127.0, kS = 1.0 / 16 - 1.0 / 127;
  int ti[4]; double wv[4], dl[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    wv[j] = __half2float(w[(size_t)n * 128 + lane + 32 * j]);
    ti[j] = tinE8Idx(__nv_fp8_e4m3((float)wv[j])); dl[j] = tinE8Val(ti[j]) - wv[j];
  }
  double S = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    for (int l = 0; l < 32; ++l) S += __shfl_sync(0xffffffffu, dl[j], l);
  for (int it = 0; it < 4 * 128; ++it) {
    const int dir = S > 0 ? -1 : 1;
    double best = 0; int bk = 1 << 30;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t2 = ti[j] + dir;
      if (t2 < -126 || t2 > 126) continue;
      const double d2 = tinE8Val(t2) - wv[j];
      const double dJ = kD * (d2 * d2 - dl[j] * dl[j]) + kS * ((S - dl[j] + d2) * (S - dl[j] + d2) - S * S);
      if (dJ < best) { best = dJ; bk = lane + 32 * j; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const double ob = __shfl_xor_sync(0xffffffffu, best, o); const int ok = __shfl_xor_sync(0xffffffffu, bk, o);
      if (ob < best || (ob == best && ok < bk)) { best = ob; bk = ok; }
    }
    if (bk == (1 << 30)) break;
    double nS = 0;
    if ((bk & 31) == lane) {
      const int j = bk >> 5;
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) if (jj == j) {
        const int bt = ti[jj] + dir; const double d2 = tinE8Val(bt) - wv[jj];
        nS = S + (d2 - dl[jj]); dl[jj] = d2; ti[jj] = bt;
      }
    }
    S = __shfl_sync(0xffffffffu, nS, bk & 31);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int k = lane + 32 * j, ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
    const int v0 = __shfl_sync(0xffffffffu, ti[0], ch & 31), v1 = __shfl_sync(0xffffffffu, ti[1], ch & 31);
    const int v2 = __shfl_sync(0xffffffffu, ti[2], ch & 31), v3 = __shfl_sync(0xffffffffu, ti[3], ch & 31);
    const int t = (ch >> 5) == 0 ? v0 : (ch >> 5) == 1 ? v1 : (ch >> 5) == 2 ? v2 : v3;
    out[(size_t)n * 128 + k] = tinE8Code(t);
  }
}
#else
;
#endif
inline const uint8_t* tinE8Weight(const half* w) {
  static LF_TLS std::map<const half*, uint8_t*> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& e : made) CK(cudaFreeAsync(e.second, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(w);
  if (it != made.end()) return it->second;
  uint8_t* d = nullptr;
  CK(keptMalloc(&d, (size_t)512 * C));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    tinPackE8CompWK<<<512 / 8, 256, 0, STREAM>>>(w, d);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    tinPackE8CompWK<<<512 / 8, 256, 0, side>>>(w, d);
    CK(cudaStreamSynchronize(side));
  }
  return made[w] = d;
}
#endif

#if !defined(LF_AF3_MAIN_TU) && !defined(LF_PAIR90_TU_SPLIT)
template <bool EDGE, bool HACC = false, bool GO_E8 = false, bool PROD_E8 = false, int R_ = 2>
__global__ void __launch_bounds__(R_ * 128, 1) toutgTin90K8(const __grid_constant__ ParamsTT8 p)
#if LF_OWN(4)
{
#if LF_GIN90
  static_assert(R_ == 2 || (R_ == 3 && PROD_E8), "toutgTin90K8 R=3 requires PROD_E8");
  static_assert(!PROD_E8 || (GO_E8 && !EDGE), "toutgTin90K8 PROD_E8 constraints");
  using namespace tr90;
  using L = std::conditional_t<GO_E8, std::conditional_t<R_ == 3, LayTT8E8R3, LayTT8E8>, LayTT8>;
  constexpr bool SEP_PROD = (R_ == 3 && PROD_E8);
  constexpr int R = L::R, NST = L::NST, P_NST = (R == 2 && GO_E8) ? NST : 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWo   = smem + L::WO_O;
  uint8_t* sWg   = smem + L::WG_O;
  uint8_t* sWin8 = smem + L::WIN8_O;
  uint64_t* fullP    = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t* fullProd = fullP + R * P_NST;
  uint64_t* wBarG    = fullProd + R * NST;
  uint64_t* wBarO    = wBarG + 1;
  uint64_t* wBarIn   = wBarO + 1;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  float* sOb    = reinterpret_cast<float*>(smem + L::AF_O);
  uint32_t* sGb = reinterpret_cast<uint32_t*>(smem + L::AF_O + 512);
  float* sGin   = reinterpret_cast<float*>(smem + L::AF_O + 768);
  float* sBin   = sGin + tout90::C;

  if (tid < tout90::C) {
    sOb[tid]  = p.ob[tid];
#if LF_AF2_TOUT_TIN8_E8
    sGin[tid] = p.g_in ? p.g_in[tid] : 1.f;
    sBin[tid] = p.b_in ? p.b_in[tid] : 0.f;
#else
    sGin[tid] = p.g_in[tid];
    sBin[tid] = p.b_in[tid];
#endif
  } else if (tid < tout90::C + 64) {
    const int c = 2 * (tid - tout90::C);
    sGb[c / 2] = packB(0.5f * p.gb[c], 0.5f * p.gb[c + 1]);
  }
  if (tid == 128) {
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mwg));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mwo));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mwin8));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mp));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mprod));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.ma));
    asm volatile("prefetch.tensormap [%0];\n" :: "l"(&p.mb));
    for (int s = 0; s < R * P_NST; ++s) barInit(fullP + s, 1);
    for (int s = 0; s < R * NST; ++s) barInit(fullProd + s, 1);
    barInit(wBarG, 1); barInit(wBarO, 1); barInit(wBarIn, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (GO_E8) {
      barExpect(wBarG, 16384);
      tma3(su(sWg), &p.mwg, wBarG, 0, 0);
      barExpect(wBarO, 16384);
      tma3(su(sWo), &p.mwo, wBarO, 0, 0);
    } else {
      barExpect(wBarG, 32768);
      tma3(su(sWg), &p.mwg, wBarG, 0, 0); tma3(su(sWg) + 16384, &p.mwg, wBarG, 64, 0);
      barExpect(wBarO, 32768);
      tma3(su(sWo), &p.mwo, wBarO, 0, 0); tma3(su(sWo) + 16384, &p.mwo, wBarO, 64, 0);
    }
    barExpect(wBarIn, 65536);
#pragma unroll
    for (int pc = 0; pc < 4; ++pc) { tma3(su(sWin8) + pc * 16384, &p.mwin8, wBarIn, 0, pc * 128); }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  if constexpr (EDGE) {
    const int pad = p.bodyCols * 64 + 16;
    if (pad < p.Lp) {
      for (int k = blockIdx.x * L::NTHR + tid; k < tout90::C * p.L; k += gridDim.x * L::NTHR) {
        const size_t base = ((size_t)(k / tout90::C) + (size_t)(k % tout90::C) * p.Lp) * p.Lp;
        for (int c = pad; c < p.Lp; c += 16) {
          *reinterpret_cast<uint4*>(p.a + base + c) = make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(p.b + base + c) = make_uint4(0, 0, 0, 0);
        }
      }
    }
  }
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x + wg * (int)gridDim.x;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;

  auto load3 = [&](uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                 :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  auto store3 = [&](const CUtensorMap* m, uint32_t src, int c0, int c1, int c2) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                 :: "l"(m), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
  };
  // Edge tiles run first (t < p.edgeTiles) so they never sit in the tail wave.
  auto tileCoords = [&](int t, int& j, int& i0, bool& isEdge) {
    if constexpr (EDGE) {
      if (t < p.edgeTiles) {
        isEdge = true; j = t * 4; i0 = p.bodyCols * 64;
        return;
      }
      const int bt = t - p.edgeTiles;
      isEdge = false; j = bt / p.bodyCols; i0 = (bt % p.bodyCols) * 64;
    } else {
      isEdge = false; j = t / p.bodyCols; i0 = (t % p.bodyCols) * 64;
    }
  };
  auto issueP = [&](int k) {
    int j, i0; bool isEdge;
    tileCoords(first + k * stride, j, i0, isEdge);
    const int pb = (P_NST == 2) ? (wg * NST + (k & 1)) : wg;
    const uint32_t dstP = su(smem + L::SP_O + pb * 16384);
    barExpect(fullP + pb, 16384);
    if constexpr (EDGE) {
      if (isEdge) {
        load3(dstP, &p.mpE, fullP + pb, 0, i0, j);
        load3(dstP + 8192u, &p.mpE, fullP + pb, 64, i0, j);
        return;
      }
    }
    load3(dstP, &p.mp, fullP + pb, 0, j, i0);
    load3(dstP + 8192u, &p.mp, fullP + pb, 64, j, i0);
  };
  auto issueProd = [&](int k) {
    int j, i0; bool isEdge;
    tileCoords(first + k * stride, j, i0, isEdge);
    const int ps = (NST == 2) ? (k & 1) : 0;
    const int bidx = wg * NST + ps;
    const uint32_t dst = su(smem + L::SPROD_O + bidx * (SEP_PROD ? 8192 : 16384));
    barExpect(fullProd + bidx, PROD_E8 ? 8192 : 16384);
    if constexpr (EDGE) {
      if (isEdge) {
#pragma unroll
        for (int w = 0; w < 4; ++w) { load3(dst + w * 4096u, &p.mprodE, fullProd + bidx, i0, j + w, 0); }
        return;
      }
    }
    load3(dst, &p.mprod, fullProd + bidx, i0, j, 0);
  };

  if (issuer && nIter > 0) {
    issueP(0);
    issueProd(0);
    if (nIter > 1) {
      if constexpr (P_NST == 2) issueP(1);
      if constexpr (NST == 2) issueProd(1);
    }
  }
  const uint32_t smu = su(smem);
  auto mkDesc = [&](uint32_t off) { return desc(smu + off); };
  const uint32_t wohi = (uint32_t)(mkDesc(L::WO_O) >> 32);
  const float prodSc = PROD_E8 ? __ldg(p.scalePtr) : 1.f;
  const float prodEps = PROD_E8 ? (1e-5f * prodSc * prodSc) : 1e-5f;
  const bool doProdCal = !PROD_E8 && GO_E8 && (p.scalePtr != nullptr);
  uint32_t prodPeak = 0u;

  for (int k = 0; k < nIter; ++k) {
    int j, i0; bool isEdge;
    tileCoords(first + k * stride, j, i0, isEdge);
    const int ps = (NST == 2) ? (k & 1) : 0;
    const int bidx = wg * NST + ps;
    const int pb = (P_NST == 2) ? bidx : wg;
    const uint32_t sPu = su(smem + L::SP_O + pb * 16384);
    const uint32_t sProdU = su(smem + L::SPROD_O + bidx * (SEP_PROD ? 8192 : 16384));
    const uint32_t sYu = SEP_PROD ? su(smem + LayTT8E8R3::SOUT_O + wg * 16384) : sProdU;

    // 1) LN_in(sP) -> Wg WGMMA
    barWait(fullP + pb, (P_NST == 2) ? ((k >> 1) & 1) : (k & 1));
    uint32_t af[GO_E8 ? 1 : KS][4];
    uint32_t go8[GO_E8 ? 4 : 1][4];
    {
      uint32_t raw[KS][4];
      const int m = lane >> 3, r8 = lane & 7;
      const uint32_t row = 16 * wiw + 8 * (m & 1) + r8;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t chunk = 2 * (ks & 3) + (m >> 1);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(raw[ks][0]), "=r"(raw[ks][1]), "=r"(raw[ks][2]), "=r"(raw[ks][3])
                     : "r"(sPu + (ks >> 2) * 8192 + row * 128 + ((chunk ^ (row & 7)) << 4)) : "memory");
      }
      float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const float a0 = bflo(raw[ks][0]), a1 = bfhi(raw[ks][0]), a2 = bflo(raw[ks][2]), a3 = bfhi(raw[ks][2]);
        const float b0 = bflo(raw[ks][1]), b1 = bfhi(raw[ks][1]), b2 = bflo(raw[ks][3]), b3 = bfhi(raw[ks][3]);
        sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
        sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
      }
      sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
      sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
      va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
      vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
      const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
      const float rA = (GO_E8 ? 32.f : 1.f) * rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float rB = (GO_E8 ? 32.f : 1.f) * rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
      const float mArA = -mA * rA, mBrB = -mB * rB;
      if constexpr (GO_E8) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int ks = 2 * st + hh;
            const uint32_t ea0 = tt8E8x2(fmaf(bflo(raw[ks][0]), rA, mArA), fmaf(bfhi(raw[ks][0]), rA, mArA));
            const uint32_t ea1 = tt8E8x2(fmaf(bflo(raw[ks][2]), rA, mArA), fmaf(bfhi(raw[ks][2]), rA, mArA));
            const uint32_t eb0 = tt8E8x2(fmaf(bflo(raw[ks][1]), rB, mBrB), fmaf(bfhi(raw[ks][1]), rB, mBrB));
            const uint32_t eb1 = tt8E8x2(fmaf(bflo(raw[ks][3]), rB, mBrB), fmaf(bfhi(raw[ks][3]), rB, mBrB));
            go8[st][2 * hh]     = ea0 | (ea1 << 16);
            go8[st][2 * hh + 1] = eb0 | (eb1 << 16);
          }
          fenceR4(go8[st]);
        }
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          af[ks][0] = packH(fmaf(bflo(raw[ks][0]), rA, mArA), fmaf(bfhi(raw[ks][0]), rA, mArA));
          af[ks][1] = packH(fmaf(bflo(raw[ks][1]), rB, mBrB), fmaf(bfhi(raw[ks][1]), rB, mBrB));
          af[ks][2] = packH(fmaf(bflo(raw[ks][2]), rA, mArA), fmaf(bfhi(raw[ks][2]), rA, mArA));
          af[ks][3] = packH(fmaf(bflo(raw[ks][3]), rB, mBrB), fmaf(bfhi(raw[ks][3]), rB, mBrB));
          fenceR4(af[ks]);
        }
      }
    }
    float accA[(HACC && !GO_E8) ? 1 : 64];
    uint32_t accAH[(HACC && !GO_E8) ? 32 : 1];
    if (k == 0) barWait(wBarG, 0);
    wgFence();
    if constexpr (GO_E8) chainRS128e8_tt(accA, go8, (uint32_t)mkDesc(L::WG_O), wohi);
    else if constexpr (HACC) chainRS128H(accAH, af, (uint32_t)mkDesc(L::WG_O), wohi);
    else chainRS<0, 16384>(accA, af, (uint32_t)mkDesc(L::WG_O), wohi);
    wgCommit();

    // 2) While Wg runs, wait sProd[ps], load & LN_c(prod) -> fa / go8o
    barWait(fullProd + bidx, (NST == 2) ? ((k >> 1) & 1) : (k & 1));
    uint32_t fa[KS][4];
    uint32_t go8o[(GO_E8 && R != 3) ? 4 : 1][4];
    uint32_t g16[32];
    {
      if constexpr (PROD_E8) {
        uint32_t rawP8[4][4], q8[4][4];
        loadProdE8Local(rawP8, sProdU, wiw, lane);
        if constexpr (SEP_PROD) {
          if (k + 1 < nIter) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + wg);
            if (issuer) issueProd(k + 1);
          }
        }
        lnProdE8LocalToQ8(q8, rawP8, prodEps);
        if constexpr (R == 3 && GO_E8) {
          wgWait0();
          fenceF(accA);
#pragma unroll
          for (int st = 0; st < 4; ++st) fenceR4(go8[st]);
          const float hg = p.e8hg;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            uint32_t h0, h1, t0, t1;
            const uint32_t g0 = packB(accA[4 * nb] * hg,     accA[4 * nb + 1] * hg);
            const uint32_t g1 = packB(accA[4 * nb + 2] * hg, accA[4 * nb + 3] * hg);
            const uint32_t gb = sGb[4 * nb + q];
            asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(g0), "r"(gb));
            asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(g1), "r"(gb));
            asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t0) : "r"(h0));
            asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(t1) : "r"(h1));
            asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[2 * nb])     : "r"(t0), "r"(0x3F003F00u));
            asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[2 * nb + 1]) : "r"(t1), "r"(0x3F003F00u));
          }
          asm volatile("" : "+r"(g16[0]),"+r"(g16[1]),"+r"(g16[2]),"+r"(g16[3]),"+r"(g16[4]),"+r"(g16[5]),"+r"(g16[6]),"+r"(g16[7]),
                            "+r"(g16[8]),"+r"(g16[9]),"+r"(g16[10]),"+r"(g16[11]),"+r"(g16[12]),"+r"(g16[13]),"+r"(g16[14]),"+r"(g16[15]),
                            "+r"(g16[16]),"+r"(g16[17]),"+r"(g16[18]),"+r"(g16[19]),"+r"(g16[20]),"+r"(g16[21]),"+r"(g16[22]),"+r"(g16[23]),
                            "+r"(g16[24]),"+r"(g16[25]),"+r"(g16[26]),"+r"(g16[27]),"+r"(g16[28]),"+r"(g16[29]),"+r"(g16[30]),"+r"(g16[31]) :: "memory");
        }
        if constexpr (R == 3) shflQ8ToGo8(go8, q8, g, q);
        else                  shflQ8ToGo8(go8o, q8, g, q);
      } else {
        const int m = lane >> 3, r8 = lane & 7;
        if (isEdge) {
          const uint32_t baseE = sYu + wiw * 4096u + ((uint32_t)(m & 1) << 4);
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                         : "r"(baseE + ch * 32u) : "memory");
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t ch = 16 * ks + 8 * (m >> 1) + r8, chunk = 2 * wiw + (m & 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(fa[ks][0]), "=r"(fa[ks][1]), "=r"(fa[ks][2]), "=r"(fa[ks][3])
                         : "r"(sYu + ch * 128 + ((chunk ^ (ch & 7)) << 4)) : "memory");
          }
        }
        if constexpr (GO_E8) {
          if (doProdCal) updateProdPeak(prodPeak, fa);
        }
        float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const float a0 = bflo(fa[ks][0]), a1 = bfhi(fa[ks][0]), a2 = bflo(fa[ks][2]), a3 = bfhi(fa[ks][2]);
          const float b0 = bflo(fa[ks][1]), b1 = bfhi(fa[ks][1]), b2 = bflo(fa[ks][3]), b3 = bfhi(fa[ks][3]);
          sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
          sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
        }
        sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
        sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
        va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
        vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
        const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
        const float rA = (GO_E8 ? 32.f : 1.f) * rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + prodEps);
        const float rB = (GO_E8 ? 32.f : 1.f) * rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + prodEps);
        const float mArA = -mA * rA, mBrB = -mB * rB;
        if constexpr (GO_E8) {
#pragma unroll
          for (int st = 0; st < 4; ++st) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int ks = 2 * st + hh;
              const uint32_t ea0 = tt8E8x2(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
              const uint32_t ea1 = tt8E8x2(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
              const uint32_t eb0 = tt8E8x2(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
              const uint32_t eb1 = tt8E8x2(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
              go8o[st][2 * hh]     = ea0 | (ea1 << 16);
              go8o[st][2 * hh + 1] = eb0 | (eb1 << 16);
            }
            fenceR4(go8o[st]);
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            fa[ks][0] = packH(fmaf(bflo(fa[ks][0]), rA, mArA), fmaf(bfhi(fa[ks][0]), rA, mArA));
            fa[ks][1] = packH(fmaf(bflo(fa[ks][1]), rB, mBrB), fmaf(bfhi(fa[ks][1]), rB, mBrB));
            fa[ks][2] = packH(fmaf(bflo(fa[ks][2]), rA, mArA), fmaf(bfhi(fa[ks][2]), rA, mArA));
            fa[ks][3] = packH(fmaf(bflo(fa[ks][3]), rB, mBrB), fmaf(bfhi(fa[ks][3]), rB, mBrB));
            fenceR4(fa[ks]);
          }
        }
      }
    }
    if constexpr (!(R == 3 && GO_E8)) {
      wgWait0();
      if constexpr (HACC && !GO_E8) fenceU(accAH); else fenceF(accA);
      if constexpr (GO_E8) {
#pragma unroll
        for (int st = 0; st < 4; ++st) fenceR4(go8[st]);
      } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) fenceR4(af[ks]);
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        if constexpr (GO_E8) {
          const float hg = p.e8hg;
          g16[2 * nb]     = packB(accA[4 * nb] * hg,     accA[4 * nb + 1] * hg);
          g16[2 * nb + 1] = packB(accA[4 * nb + 2] * hg, accA[4 * nb + 3] * hg);
        } else if constexpr (HACC) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb]));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb + 1]));
          g16[2 * nb]     = packB(f0.x, f0.y);
          g16[2 * nb + 1] = packB(f1.x, f1.y);
        } else {
          g16[2 * nb]     = packB(accA[4 * nb],     accA[4 * nb + 1]);
          g16[2 * nb + 1] = packB(accA[4 * nb + 2], accA[4 * nb + 3]);
        }
      }
    }
    if (k == 0) barWait(wBarO, 0);
    wgFence();
    if constexpr (GO_E8) {
      if constexpr (R == 3) chainRS128e8_tt(accA, go8, (uint32_t)mkDesc(L::WO_O), wohi);
      else chainRS128e8_tt(accA, go8o, (uint32_t)mkDesc(L::WO_O), wohi);
    }
    else if constexpr (HACC) chainRS128H(accAH, fa, (uint32_t)mkDesc(L::WO_O), wohi);
    else chainRS<0, 16384>(accA, fa, (uint32_t)mkDesc(L::WO_O), wohi);
    wgCommit();
    if constexpr (!(R == 3 && GO_E8)) {
#pragma unroll
      for (int gi = 0; gi < 32; ++gi) {
        uint32_t h, tt;
        if constexpr (GO_E8) {
          asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(h) : "r"(g16[gi]), "r"(sGb[4 * (gi >> 1) + q]));
        } else {
          asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(h) : "r"(g16[gi]), "r"(0x3F003F00u), "r"(sGb[4 * (gi >> 1) + q]));
        }
        asm("tanh.approx.bf16x2 %0, %1;\n" : "=r"(tt) : "r"(h));
        asm("fma.rn.bf16x2 %0, %1, %2, %2;\n" : "=r"(g16[gi]) : "r"(tt), "r"(0x3F003F00u));
      }
    }
    wgWait0();
    if constexpr (HACC && !GO_E8) fenceU(accAH); else fenceF(accA);
    if constexpr (GO_E8) {
#pragma unroll
      for (int st = 0; st < 4; ++st) { if constexpr (R == 3) fenceR4(go8[st]); else fenceR4(go8o[st]); }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    }

    // 3) Residual in sP + TMA store mp + in-register LN_in_tin -> e4m3 af8[4][4]
    float sa = 0.f, sb = 0.f, va = 0.f, vb = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int nb0 = 2 * ks, nb1 = nb0 + 1;
      const uint32_t mm = (uint32_t)lane >> 3, nbm = 2u * ks + (mm >> 1), row = 16u * wiw + 8u * (mm & 1u) + (lane & 7u);
      const uint32_t addr = sPu + (nbm >> 3) * 8192u + row * 128u + (((nbm & 7u) ^ (row & 7u)) << 4);
      uint32_t x0a, x0b, x1a, x1b;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(x0a), "=r"(x0b), "=r"(x1a), "=r"(x1b) : "r"(addr) : "memory");
      const float2 o0 = *reinterpret_cast<const float2*>(sOb + 8 * nb0 + 2 * q), o1 = *reinterpret_cast<const float2*>(sOb + 8 * nb1 + 2 * q);
      uint32_t u0, u1, u2, u3;
      if constexpr (GO_E8) {
        const float io = p.e8io;
        u0 = packB(fmaf(accA[4 * nb0], io, o0.x), fmaf(accA[4 * nb0 + 1], io, o0.y));
        u1 = packB(fmaf(accA[4 * nb0 + 2], io, o0.x), fmaf(accA[4 * nb0 + 3], io, o0.y));
        u2 = packB(fmaf(accA[4 * nb1], io, o1.x), fmaf(accA[4 * nb1 + 1], io, o1.y));
        u3 = packB(fmaf(accA[4 * nb1 + 2], io, o1.x), fmaf(accA[4 * nb1 + 3], io, o1.y));
      } else if constexpr (HACC) {
        const float2 a0a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0]));
        const float2 a0b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb0 + 1]));
        const float2 a1a = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1]));
        const float2 a1b = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb1 + 1]));
        u0 = packB(a0a.x + o0.x, a0a.y + o0.y); u1 = packB(a0b.x + o0.x, a0b.y + o0.y);
        u2 = packB(a1a.x + o1.x, a1a.y + o1.y); u3 = packB(a1b.x + o1.x, a1b.y + o1.y);
      } else {
        u0 = packB(accA[4 * nb0] + o0.x, accA[4 * nb0 + 1] + o0.y); u1 = packB(accA[4 * nb0 + 2] + o0.x, accA[4 * nb0 + 3] + o0.y);
        u2 = packB(accA[4 * nb1] + o1.x, accA[4 * nb1 + 1] + o1.y); u3 = packB(accA[4 * nb1 + 2] + o1.x, accA[4 * nb1 + 3] + o1.y);
      }
      uint32_t n0, n1, n2, n3;
      asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n0) : "r"(u0), "r"(g16[2 * nb0]),     "r"(x0a));
      asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n1) : "r"(u1), "r"(g16[2 * nb0 + 1]), "r"(x0b));
      asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n2) : "r"(u2), "r"(g16[2 * nb1]),     "r"(x1a));
      asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(n3) : "r"(u3), "r"(g16[2 * nb1 + 1]), "r"(x1b));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                   :: "r"(addr), "r"(n0), "r"(n1), "r"(n2), "r"(n3) : "memory");
      fa[ks][0] = n0; fa[ks][1] = n1; fa[ks][2] = n2; fa[ks][3] = n3;
      const float a0 = bflo(n0), a1 = bfhi(n0), a2 = bflo(n2), a3 = bfhi(n2);
      const float b0 = bflo(n1), b1 = bfhi(n1), b2 = bflo(n3), b3 = bfhi(n3);
      sa += (a0 + a1) + (a2 + a3); va = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, va))));
      sb += (b0 + b1) + (b2 + b3); vb = fmaf(b0, b0, fmaf(b1, b1, fmaf(b2, b2, fmaf(b3, b3, vb))));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      if (isEdge) { store3(&p.mpE, sPu, 0, i0, j); store3(&p.mpE, sPu + 8192u, 64, i0, j); }
      else        { store3(&p.mp,  sPu, 0, j, i0); store3(&p.mp,  sPu + 8192u, 64, j, i0); }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
    sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
    va += __shfl_xor_sync(~0u, va, 1); va += __shfl_xor_sync(~0u, va, 2);
    vb += __shfl_xor_sync(~0u, vb, 1); vb += __shfl_xor_sync(~0u, vb, 2);
    const float mA = sa * (1.f / tout90::C), mB = sb * (1.f / tout90::C);
    const float rA = rsqrtf(fmaxf(fmaf(-mA, mA, va * (1.f / tout90::C)), 0.f) + 1e-5f);
    const float rB = rsqrtf(fmaxf(fmaf(-mB, mB, vb * (1.f / tout90::C)), 0.f) + 1e-5f);
    const float mArA = -mA * rA, mBrB = -mB * rB;
    float mxA = 0.f, mxB = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = 16 * ks + 2 * q;
      const float2 g0 = *reinterpret_cast<const float2*>(sGin + k0),     c0 = *reinterpret_cast<const float2*>(sBin + k0);
      const float2 g1 = *reinterpret_cast<const float2*>(sGin + k0 + 8), c1 = *reinterpret_cast<const float2*>(sBin + k0 + 8);
      const float a0 = fmaf(fmaf(bflo(fa[ks][0]), rA, mArA), g0.x, c0.x), a1 = fmaf(fmaf(bfhi(fa[ks][0]), rA, mArA), g0.y, c0.y);
      const float a2 = fmaf(fmaf(bflo(fa[ks][2]), rA, mArA), g1.x, c1.x), a3 = fmaf(fmaf(bfhi(fa[ks][2]), rA, mArA), g1.y, c1.y);
      const float b0 = fmaf(fmaf(bflo(fa[ks][1]), rB, mBrB), g0.x, c0.x), b1 = fmaf(fmaf(bfhi(fa[ks][1]), rB, mBrB), g0.y, c0.y);
      const float b2 = fmaf(fmaf(bflo(fa[ks][3]), rB, mBrB), g1.x, c1.x), b3 = fmaf(fmaf(bfhi(fa[ks][3]), rB, mBrB), g1.y, c1.y);
      fa[ks][0] = packH(a0, a1); fa[ks][2] = packH(a2, a3);
      fa[ks][1] = packH(b0, b1); fa[ks][3] = packH(b2, b3);
      mxA = fmaxf(mxA, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
      mxB = fmaxf(mxB, fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
    }
    mxA = fmaxf(mxA, __shfl_xor_sync(~0u, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(~0u, mxA, 2));
    mxB = fmaxf(mxB, __shfl_xor_sync(~0u, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(~0u, mxB, 2));
    // (held to f16's largest: the products below are f16, and an Inf scale makes a small row's channels +-448 and its zeros NaN)
    const float scA = mxA > 1e-6f ? fminf(448.f / mxA, 65504.f) : 1.f;
    const float scB = mxB > 1e-6f ? fminf(448.f / mxB, 65504.f) : 1.f;
    const float invA = 1.f / scA, invB = 1.f / scB;
    const uint32_t scA2 = packH(scA, scA), scB2 = packH(scB, scB);
    uint32_t af8[4][4];
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int ks = 2 * st + hh;
        uint32_t u0, u1, v0, v1;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(u0) : "r"(fa[ks][0]), "r"(scA2));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(u1) : "r"(fa[ks][2]), "r"(scA2));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v0) : "r"(fa[ks][1]), "r"(scB2));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(v1) : "r"(fa[ks][3]), "r"(scB2));
        uint16_t ea0, ea1, eb0, eb1;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(ea0) : "r"(u0));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(ea1) : "r"(u1));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eb0) : "r"(v0));
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eb1) : "r"(v1));
        af8[st][2 * hh]     = (uint32_t)ea0 | ((uint32_t)ea1 << 16);
        af8[st][2 * hh + 1] = (uint32_t)eb0 | ((uint32_t)eb1 << 16);
      }
      fenceR4(af8[st]);
    }

    const int colJ = j + (isEdge ? wiw : 0);
    const int iA = i0 + (isEdge ? 0 : 16 * wiw) + g, iB = iA + 8;
    float mkA = 0.f, mkB = 0.f;
    if (colJ < p.L) {
      if (iA < p.L) mkA = p.mask ? p.mask[(size_t)iA * p.L + colJ] : 1.f;
      if (iB < p.L) mkB = p.mask ? p.mask[(size_t)iB * p.L + colJ] : 1.f;
    }
    const uint32_t hmAB = packH(0.5f * mkA, 0.5f * mkB);
    // Mask post-pack in 32-bit (NOT pre-pack uint16_t): ptxas 12.8 drops the low-half LOP3 during PRMT fusion!
    const uint32_t keep32 = (mkA != 0.f ? 0x00FF00FFu : 0u) | (mkB != 0.f ? 0xFF00FF00u : 0u);

    if (k == 0) barWait(wBarIn, 0);
    auto chainE8 = [&](int pc, float (&acc)[64]) {
      const uint32_t lo = (uint32_t)mkDesc(L::WIN8_O) + (uint32_t)(pc * 1024);
      gout90::mma128e8<0, 0>(acc, af8[0], lo, wohi);
      gout90::mma128e8<32>(acc, af8[1], lo, wohi);
      gout90::mma128e8<64>(acc, af8[2], lo, wohi);
      gout90::mma128e8<96>(acc, af8[3], lo, wohi);
    };
    auto packPiece8 = [&](auto tag, float (&acc)[64]) {
      constexpr int piece = decltype(tag)::value;
      constexpr int blk = piece / 2, off = (piece & 1) * 8;
      constexpr bool doStore = (piece & 1);
      fenceF(acc);
      const float* gates = acc + 32;
      if constexpr (piece == 0) {
        if constexpr (SEP_PROD) {
          if (issuer) {
            if (k > 0 || k + P_NST < nIter) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            if (k + P_NST < nIter) issueP(k + P_NST);
          }
          if (k > 0) barSync(1 + wg);
        } else {
          if (issuer && k + P_NST < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            issueP(k + P_NST);
          }
        }
      }
      const uint32_t sA = sYu + (uint32_t)(blk * 8192);
      const uint32_t mrow = lane & 7, mch = mrow >> 1;
#pragma unroll
      for (int n4 = 0; n4 < 8; n4 += 4) {
        uint32_t pk[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const int nb = n4 + m, nbb = nb ^ 1;
          const float4 sc4 = __ldg(p.scales + (piece * 8 + nb) * 4 + q);
#if LF_AF2_TOUT_TIN8_E8
          const float4 bi4 = p.inBias ? __ldg(p.inBias + (piece * 8 + nb) * 4 + q) : make_float4(0.f, 0.f, 0.f, 0.f);
          auto gateE8 = [&](float p0, float p1, float g0, float g1, float ip, float hig, float bp, float hbg) -> uint16_t {
            uint32_t tt, r;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tt) : "r"(packH(fmaf(g0, invA * hig, hbg), fmaf(g1, invB * hig, hbg))));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tt) : "r"(tt), "r"(hmAB));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packH(fmaf(p0, invA * ip, bp), fmaf(p1, invB * ip, bp))), "r"(tt));
            uint16_t e;
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
            return e;
          };
          const uint16_t ea = gateE8(acc[4 * nb],      acc[4 * nb + 2],      gates[4 * nb],      gates[4 * nb + 2],      sc4.x, sc4.y, bi4.x, bi4.y);
          const uint16_t eb = gateE8(acc[4 * nbb + 1], acc[4 * nbb + 3],     gates[4 * nbb + 1], gates[4 * nbb + 3],     sc4.z, sc4.w, bi4.z, bi4.w);
#else
          auto gateE8 = [&](float p0, float p1, float g0, float g1, float ip, float hig) -> uint16_t {
            uint32_t tt, r;
            asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tt) : "r"(packH(g0 * (invA * hig), g1 * (invB * hig))));
            asm("fma.rn.f16x2 %0, %1, %2, %2;\n" : "=r"(tt) : "r"(tt), "r"(hmAB));
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(packH(p0 * (invA * ip), p1 * (invB * ip))), "r"(tt));
            uint16_t e;
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(r));
            return e;
          };
          const uint16_t ea = gateE8(acc[4 * nb],      acc[4 * nb + 2],      gates[4 * nb],      gates[4 * nb + 2],      sc4.x, sc4.y);
          const uint16_t eb = gateE8(acc[4 * nbb + 1], acc[4 * nbb + 3],     gates[4 * nbb + 1], gates[4 * nbb + 3],     sc4.z, sc4.w);
#endif
          pk[m] = ((uint32_t)ea | ((uint32_t)eb << 16)) & keep32;
        }
        const uint32_t ch = (4u * (uint32_t)(lane >> 3) + mch) ^ (4u * (mrow & 1));
        const uint32_t at = ((mrow & 1) ? 4096u : 0u) + 64u * ch + 16u * (wiw ^ (isEdge ? 0u : ((ch >> 1) & 3u)));
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(sA + at + 256u * (uint32_t)(off + n4)), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
      }
      if constexpr (doStore) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + wg);
        if (issuer) {
          store3(isEdge ? &p.maE : &p.ma, sA,         i0, j, 64 * blk);
          store3(isEdge ? &p.mbE : &p.mb, sA + 4096u, i0, j, 64 * blk);
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      }
    };

    if constexpr (R == 3) {
      wgFence(); chainE8(0, accA); wgCommit(); wgWait0(); packPiece8(std::integral_constant<int, 0>{}, accA);
      wgFence(); chainE8(1, accA); wgCommit(); wgWait0(); packPiece8(std::integral_constant<int, 1>{}, accA);
      wgFence(); chainE8(2, accA); wgCommit(); wgWait0(); packPiece8(std::integral_constant<int, 2>{}, accA);
      wgFence(); chainE8(3, accA); wgCommit(); wgWait0(); packPiece8(std::integral_constant<int, 3>{}, accA);
    } else {
      float accE0[64], accB[64];
      wgFence();
      chainE8(0, accE0); wgCommit();
      chainE8(1, accB); wgCommit();
      wgWait1();
      packPiece8(std::integral_constant<int, 0>{}, accE0);
      wgFence();
      chainE8(2, accE0); wgCommit();
      wgWait1();
      packPiece8(std::integral_constant<int, 1>{}, accB);
      wgFence();
      chainE8(3, accB); wgCommit();
      wgWait1();
      packPiece8(std::integral_constant<int, 2>{}, accE0);
      wgWait0();
      packPiece8(std::integral_constant<int, 3>{}, accB);
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) fenceR4(af8[st]);
    if constexpr (!SEP_PROD) {
      if (issuer && k + NST < nIter) {
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        issueProd(k + NST);
      }
    }
  }
  if constexpr (!PROD_E8 && GO_E8) {
#if LF_AF2_TOUT_TIN8_E8
    if (doProdCal && nIter > 0) commitProdPeak(p.scalePtr, prodPeak, lane, p.scBase);
#else
    if (doProdCal && nIter > 0) commitProdPeak(p.scalePtr, prodPeak, lane);
#endif
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
#else
;
#endif
#else
LF_H90_LAUNCH(void tu_launchToutTin8(bool useEdge, bool goE8, const ParamsTT8& p, unsigned grid, cudaStream_t stream, bool usePdl, bool prodE8 = false));
LF_H90_LAUNCH(void tu_launchToutTin8H(int prodMode, const ParamsTT8H& p, int sms, cudaStream_t stream, bool usePdl));
#endif

#if !defined(LF_TOUT90_TU)
inline bool canFuseTin8(int L, int Lp) {
  static const bool hopper = hopperKernels();
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  constexpr bool fold = true;
#else
  constexpr bool fold = false;
#endif
  return hopper && fold && FUSE_TIN8.want && FUSE_TIN8.L == L && FUSE_TIN8.Lp == Lp && L >= h90TriMin() && (Lp % 16) == 0;
}

inline bool canConsumeProdE8(int L, int Lp, bool outgoing) {
  static const bool hopper = hopperKernels();
  if (!hopper || L < h90TriMin() || (Lp % 16) != 0) return false;
  // (a last column of 1 to 16: only where both consumers run it as a whole tile - toutgTin90K8H, and toutGin90K with packed values)
  if ((L % 64) >= 1 && (L % 64) <= 16 &&
      !(outgoing ? FUSE_TIN8.win8 != nullptr : fl90::pv8Level() >= 6 && FUSE_GIN.k8 && FUSE_GIN.q8 && fl90::pv8tWillConsume(L, FUSE_GIN.heads, 32))) return false;
  if (outgoing) {
    static const int tt8E8Env = 1;
    return tt8E8Env != 0 && canFuseTin8(L, Lp);
  }
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  static const int lmRaw = 3;
  static const int lm = (lmRaw == 0 || lmRaw == 2 || lmRaw == 3) ? lmRaw : 0;
#else
  constexpr int lm = 0;
#endif
  static const int tgE8Env = 1;
  static const int tgQkvE8Env = 1;
  static const bool tgHaccHost = haccAllowed();
  const bool qkvE8 = tgQkvE8Env > 0 && (tgQkvE8Env >= 2 || L >= 384);
#if LF_AF2_TIN_PROD8 && !defined(LF_AF3_MAIN_TU)
  const bool tgE8Ok = tgHaccHost || (approxAllowed(2) && lfmath::allowApprox() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD);
#else
  const bool tgE8Ok = tgHaccHost;
#endif
  return FUSE_GIN.want && FUSE_GIN.heads == 4 && FUSE_GIN.k8 && FUSE_GIN.q8 && lm == 3 && tgE8Ok && tgE8Env != 0 && qkvE8;
}

LF_ONCE_P bool runGatedTin8(const __nv_bfloat16* prodT, const float* gc, const float* bc, const float* gi, const float* bi,
                         const half* Wout, const half* Wg, float* pair, int L, int Lp, bool prodE8 = false, float* prodScalePtr = nullptr
#if LF_AF2_TOUT_TIN8_E8 && !defined(LF_AF3_MAIN_TU)
                         , const float* ob = nullptr, const float* gb = nullptr
#endif
)
#if LF_BODY_P
{
  if (!canFuseTin8(L, Lp) || !FUSE_TIN8.a8 || !FUSE_TIN8.b8) return false;
  const uint64_t plane = (uint64_t)Lp * Lp;
  if (L < Lp) {
    static LF_TLS std::set<std::tuple<const void*, const void*, int, int>> zeroed;
    static LF_TLS const bool hookZ = (FORGET_HOOKS.push_back([] { zeroed.clear(); }), true);
    (void)hookZ;
    if (zeroed.insert(std::make_tuple((const void*)FUSE_TIN8.a8, (const void*)FUSE_TIN8.b8, L, Lp)).second) {
      CK(cudaMemsetAsync(FUSE_TIN8.a8, 0, plane * C, STREAM));
      CK(cudaMemsetAsync(FUSE_TIN8.b8, 0, plane * C, STREAM));
    }
  }
  const bool useEdge = !FUSE_TIN8.win8 && (L % 64) >= 1 && (L % 64) <= 16;   // (toutgTin90K8H has no edge kernel: the last column a whole tile)
#if LF_AF2_TOUT_TIN8_E8 && !defined(LF_AF3_MAIN_TU)
  const Folded fo = foldLn(Wout, gc, bc, ob), fg = foldLn(Wg, gi, bi, gb);
  const Win8Biased wb = FUSE_TIN8.wpg ? packedWin8Biased(FUSE_TIN8.wpg, FUSE_TIN8.g_in, FUSE_TIN8.b_in, FUSE_TIN8.inBias) : Win8Biased{};
  const Win8 w8 = FUSE_TIN8.wpg ? Win8{ wb.w, wb.scales } : packedWin8(FUSE_TIN8.Wp, FUSE_TIN8.Wgate);
#else
  const Folded fo = foldLn(Wout, gc, bc, nullptr), fg = foldLn(Wg, gi, bi, nullptr);
  const Win8 w8 = packedWin8(FUSE_TIN8.Wp, FUSE_TIN8.Wgate);
#endif
  ParamsTT8 p{};
  if (prodE8) {
    p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp, plane },
                         { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_64B);
  } else {
    p.mprod  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                          { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mprodE = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prodT, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                          { 16, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  }
  p.scalePtr = prodScalePtr;
  p.mp     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const uint64_t fast = C * 2, slow = fast * (uint64_t)L;
  p.mpE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { slow, fast },
                        { 64, 16, 4 }, CU_TENSOR_MAP_SWIZZLE_128B);
  static const int tt8E8Env = 1;
  bool goE8 = false;
  if (tt8E8Env != 0) {
    auto wo8 = gout90::packGoE8(fo.w);
    auto wg8 = gout90::packGoE8(fg.w);
    if (wo8.first && wg8.first) {
      p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wo8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C },
                         { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, wg8.first, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C, (uint64_t)C * C },
                         { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      p.e8hg = 0.5f / (32.f * wg8.second);
      p.e8io = 1.f / (32.f * wo8.second);
      goE8 = true;
    }
  }
  if (!goE8) {
    p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fo.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fg.w, { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                       { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.mwin8  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.w, { (uint64_t)C, 512, 1 }, { (uint64_t)C, (uint64_t)512 * C },
                        { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.ma     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.mb     = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                        { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_64B);
  p.maE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.a8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                        { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mbE    = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.b8, { (uint64_t)Lp, (uint64_t)Lp, (uint64_t)C }, { (uint64_t)Lp, plane },
                        { 16, 4, 64 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.ob = fo.bias; p.gb = fg.bias; p.g_in = FUSE_TIN8.g_in; p.b_in = FUSE_TIN8.b_in; p.mask = FUSE_TIN8.mask;
  p.scales = w8.scales;
#if LF_AF2_TOUT_TIN8_E8 && !defined(LF_AF3_MAIN_TU)
  if (FUSE_TIN8.wpg) {
    p.g_in = nullptr;
    p.b_in = nullptr;
    p.scBase = 261;
  }
  p.inBias = wb.bias;
#endif
  p.a = FUSE_TIN8.a8; p.b = FUSE_TIN8.b8;
  p.L = L; p.Lp = Lp;
  static const bool tt8Lcols = true;
  p.bodyCols = useEdge ? (L / 64) : (tt8Lcols ? ((L + 63) / 64) : ((Lp + 63) / 64));
  p.bodyTiles = L * p.bodyCols;
  p.edgeTiles = useEdge ? ((L + 3) / 4) : 0;
  p.tiles = p.bodyTiles + p.edgeTiles;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned grid = (unsigned)std::min((p.tiles + LayTT8::R - 1) / LayTT8::R, sms);
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  const bool usePdl = ((trunkPdlMask() & 2) != 0) && pdlUse();
  if (FUSE_TIN8.win8 && goE8 && !useEdge) {
    ParamsTT8H h{};
    h.mprod = p.mprod; h.mp = p.mp; h.mwo = p.mwo; h.mwg = p.mwg; h.ma = p.ma; h.mb = p.mb;
    h.mwin = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, FUSE_TIN8.win8, { (uint64_t)C, 512, 1 }, { (uint64_t)C, (uint64_t)512 * C }, { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    h.ob = p.ob; h.gb = p.gb; h.mask = p.mask; h.scalePtr = p.scalePtr;
    h.L = L; h.Lp = Lp; h.tilesRow = p.bodyCols; h.tiles = p.tiles;
    h.e8hg = p.e8hg * 32.f; h.e8io = p.e8io * 32.f;      // (the rows at scale 1 here, 32 there)
    tu_launchToutTin8H(prodE8 ? 2 : p.scalePtr ? 1 : 0, h, sms, STREAM, usePdl);
    FUSE_TIN8.done = true;
    return true;
  }
  if (prodE8 && !(goE8 && !useEdge)) {
    fprintf(stderr, "tout90::runGatedTin8: prodE8 armed without GO_E8/no-edge path\n"); lfExit(1);
  }
  tu_launchToutTin8(useEdge, goE8, p, grid, STREAM, usePdl, prodE8);
#else
  if (useEdge) {
    if (goE8) {
      static LF_TLS bool a = false;
      if (!a) { smemAttrNamed((toutgTin90K8<true, false, true>), (size_t)LayTT8E8::SMEM, "tout90::toutgTin90K8<E,E8>"); a = true; }
      trunkPdlLaunch<1>(toutgTin90K8<true, false, true>, dim3(grid), dim3(LayTT8E8::NTHR), (size_t)LayTT8E8::SMEM, p);
    } else {
      static LF_TLS bool attrE = false;
      if (!attrE) { smemAttrNamed((toutgTin90K8<true>), (size_t)LayTT8::SMEM, "tout90::toutgTin90K8<E>"); attrE = true; }
      trunkPdlLaunch<1>(toutgTin90K8<true>, dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
    }
  } else {
    if (goE8) {
      static LF_TLS bool a = false;
      if (!a) { smemAttrNamed((toutgTin90K8<false, false, true>), (size_t)LayTT8E8::SMEM, "tout90::toutgTin90K8<E8>"); a = true; }
      trunkPdlLaunch<1>(toutgTin90K8<false, false, true>, dim3(grid), dim3(LayTT8E8::NTHR), (size_t)LayTT8E8::SMEM, p);
    } else {
      static LF_TLS bool attr = false;
      if (!attr) { smemAttrNamed((toutgTin90K8<false>), (size_t)LayTT8::SMEM, "tout90::toutgTin90K8"); attr = true; }
      trunkPdlLaunch<1>(toutgTin90K8<false>, dim3(grid), dim3(LayTT8::NTHR), (size_t)LayTT8::SMEM, p);
    }
  }
#endif
  FUSE_TIN8.done = true;
  return true;
}
#else
;
#endif

template <int R, int NST>
inline bool runGated(bool pair16, const __nv_bfloat16* prod, const float* gc, const float* bc, const float* gi, const float* bi,
                     const half* Wout, const half* Wg, float* pair, int L, int Lp, const float* ob, const float* gb,
                     bool prodE8, float* prodScalePtr) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || L < h90TriMin() || Lp % 8) return false;
  if (FUSE_TIN16.want && runGatedTin16(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp, ob, gb)) return true;
#if LF_AF2_TOUT_TIN8_E8 && !defined(LF_AF3_MAIN_TU)
  if (FUSE_TIN8.want && (FUSE_TIN8.wpg != nullptr || (!ob && !gb)) && runGatedTin8(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp, prodE8, prodScalePtr, ob, gb)) return true;
#else
  if (FUSE_TIN8.want && !ob && !gb && runGatedTin8(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp, prodE8, prodScalePtr)) return true;
#endif
  if (FUSE_GIN.want && runGatedGin(prod, gc, bc, gi, bi, Wout, Wg, pair, L, Lp, prodE8, prodScalePtr, ob, gb)) return true;
  if (prodE8) { fprintf(stderr, "tout90::runGated: prodE8 fell through to BF16 toutg90K\n"); lfExit(1); }
  using LY = LayG<R, NST>;
  const uint64_t plane = (uint64_t)Lp * Lp;
  ParamsG p;
  p.mprod = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 }, { 64, 1, 128 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
  constexpr bool fold = true;
#else
  constexpr bool fold = false;
#endif
  Folded fo{ nullptr, nullptr }, fg{ nullptr, nullptr };
  if (fold) { fo = foldLn(Wout, gc, bc, ob); fg = foldLn(Wg, gi, bi, gb); }
  p.mwo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fold ? fo.w : ptc::kMajor(Wout, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mwg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, fold ? fg.w : ptc::kMajor(Wg, C, C), { (uint64_t)C, (uint64_t)C, 1 }, { (uint64_t)C * 2, (uint64_t)C * C * 2 },
                     { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gc = gc; p.bc = bc; p.gi = gi; p.bi = bi; p.ob = fold ? fo.bias : ob; p.gb = fold ? fg.bias : gb; p.L = L; p.Lp = Lp; p.tilesRow = (L + 63) / 64; p.tiles = L * p.tilesRow;
  p.tailRows = 0;
  static const bool tailOn = true;
  if (const int w = L % 64; tailOn && w > 0 && w <= 8) {
    const int wp = 8, rows = 64 / wp;
    p.mprodT = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, { (uint64_t)L, (uint64_t)L, (uint64_t)C }, { (uint64_t)Lp * 2, plane * 2 },
                          { (uint32_t)wp, (uint32_t)rows, 128 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.mpT = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, (uint64_t)L, (uint64_t)L }, { (uint64_t)C * 2, (uint64_t)L * C * 2 },
                       { 64, (uint32_t)wp, (uint32_t)rows }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tilesRow = L / 64; p.tailRows = rows; p.tiles = L * p.tilesRow + (L + rows - 1) / rows;
  }
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
#if defined(LF_AF3_MAIN_TU) || defined(LF_PAIR90_TU_SPLIT)
  tu_launchToutG(R, NST, fold, p, sms, STREAM, ((trunkPdlMask() & 2) != 0) && pdlUse());
#else
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((toutg90K<R, NST, false>), (size_t)LY::SMEM, "tout90::toutg90K"); smemAttrNamed((toutg90K<R, NST, true>), (size_t)LY::SMEM, "tout90::toutg90K"); attr = true; }
  if (fold) trunkPdlLaunch<1>(toutg90K<R, NST, true>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
  else trunkPdlLaunch<1>(toutg90K<R, NST, false>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LY::NTHR), (size_t)LY::SMEM, p);
#endif
  return true;
}
#endif
}  // namespace tout90
