// lnh90.cuh - the single track's pair logits on Hopper (sm_90a), lnHeadsK's contract (fusedtriangle.cuh) at 128 channels and 16 heads
// for a bf16 pair: out[h][row] = (LN(pair row) W)[h] (+ rowBias[row]), f32, head-major. Persistent blocks of four warpgroups, each
// streaming 64-row tiles through two stages of its own (TMA), the rows into registers by ldmatrix as the A fragments, the LayerNorm
// there, one m64n16 product against the resident weight, the tile's [16 heads][64 rows] staged and stored by TMA.
#pragma once
#include "gin90.cuh"

namespace lnh90 {
constexpr int C = 128, N = 16, KS = C / 16, R = 4, NTHR = R * 128, STG = 16384, YS = 4096;
constexpr int Y_O = R * 2 * STG, W_O = Y_O + R * YS, GB_O = W_O + 4096, BAR_O = GB_O + 2 * C * 4, SMEM = BAR_O + (R * 2 + 1) * 8 + 1024;

struct Params {
  CUtensorMap mp;            // the pair bf16 [rows][C]: dims {C, rows, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap mo;            // out f32 [N][rows]: dims {rows, N, 1}, box {64, 16, 1}
  CUtensorMap mw;            // W K-major f16 [N (n)][C (k)]: dims {C, N, 1}, box {64, 16, 1}, 128B swizzle
  const float* gamma; const float* beta; const float* rowBias;
  long long rows; int tiles;
};

__global__ void __launch_bounds__(NTHR, 1) lnh90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  uint8_t* sW = smem + W_O;
  float* sG = reinterpret_cast<float*>(smem + GB_O);
  float* sB = sG + lnh90::C;
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + BAR_O);
  uint64_t* wBar = full + R * 2;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  for (int i = tid; i < lnh90::C; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    for (int s = 0; s < R * 2; ++s) barInit(full + s, 1);
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 4096);
    tma3(su(sW), &p.mw, wBar, 0, 0); tma3(su(sW) + 2048, &p.mw, wBar, 64, 0);
  }
  __syncthreads();
  const int stride = (int)gridDim.x * R, first = (int)blockIdx.x * R + wg;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;
  const bool issuer = wiw == 0 && lane == 0;
  auto issue = [&](int k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1);
    const uint32_t st = su(smem) + s * STG;
    barExpect(full + s, STG);
    tma3(st, &p.mp, full + s, 0, t * 64); tma3(st + 8192, &p.mp, full + s, 64, t * 64);
  };
  if (issuer) { if (nIter > 0) issue(0); if (nIter > 1) issue(1); }
  barWait(wBar, 0);
  const uint64_t dw = desc(su(sW));
  const uint32_t wlo = (uint32_t)dw, whi = (uint32_t)(dw >> 32);
  float* Ys = reinterpret_cast<float*>(smem + Y_O + wg * YS);      // [16 heads][64 rows]
  for (int k = 0; k < nIter; ++k) {
    const int t = first + k * stride, s = wg * 2 + (k & 1);
    const uint32_t st = su(smem) + s * STG;
    const long long rA = (long long)t * 64 + 16 * wiw + g, rB = rA + 8;
    const float bA = p.rowBias && rA < p.rows ? p.rowBias[rA] : 0.f, bB = p.rowBias && rB < p.rows ? p.rowBias[rB] : 0.f;
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.f;
    fenceF(acc);
    barWait(full + s, (k >> 1) & 1);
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
      const float meanA = sa * (1.f / lnh90::C), meanB = sb * (1.f / lnh90::C);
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
      const float rA = rsqrtf(va * (1.f / lnh90::C) + 1e-5f), rB = rsqrtf(vb * (1.f / lnh90::C) + 1e-5f);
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
    wgFence();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const uint32_t off = (uint32_t)((ks >> 2) * 2048 + (ks & 3) * 32) >> 4;
      asm volatile("{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %12, %14;\nmov.b64 ds, {l, %13};\n"
                   "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, ds, 1, 1, 1, 0;\n}\n"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7])
                   : "r"(fa[ks][0]), "r"(fa[ks][1]), "r"(fa[ks][2]), "r"(fa[ks][3]), "r"(wlo), "r"(whi), "r"(off));
    }
    wgCommit();
    if (issuer) {                          // (this tile's loads are in registers: the stage's next tile; and the last store has read Ys)
      if (k + 2 < nIter) issue(k + 2);
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
    }
    wgWait0();
    fenceF(acc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fenceR4(fa[ks]);
    barSync(1 + wg);
    const int rl = 16 * wiw + g;
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const int h = 8 * nb + 2 * q;
      Ys[h * 64 + rl] = acc[4 * nb] + bA; Ys[(h + 1) * 64 + rl] = acc[4 * nb + 1] + bA;
      Ys[h * 64 + rl + 8] = acc[4 * nb + 2] + bB; Ys[(h + 1) * 64 + rl + 8] = acc[4 * nb + 3] + bB;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + wg);
    if (issuer) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mo), "r"(su(Ys)), "r"(t * 64), "r"(0), "r"(0) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
#endif
}

// where it runs: a Hopper card in a build that holds the kernel, a bf16 pair, enough rows to fill the persistent blocks
inline bool run(bool pair16, const float* x, const float* scale, const float* offset, const half* W, float* out, size_t rows, const float* rowBias) {
  static const bool hopper = hopperKernels();
  if (!hopper || !pair16 || rows < (size_t)h90Min() * h90Min() || rows % 16 || (rows >> 31)) return false;
  Params p;
  p.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, out, { rows, (uint64_t)N, 1 }, { rows * 4, rows * N * 4 }, { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W, C, N), { (uint64_t)C, (uint64_t)N, 1 }, { (uint64_t)C * 2, (uint64_t)N * C * 2 },
                    { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.gamma = scale; p.beta = offset; p.rowBias = rowBias; p.rows = (long long)rows; p.tiles = (int)((rows + 63) / 64);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(lnh90K, (size_t)SMEM, "lnh90::lnh90K"); attr = true; }
  lnh90K<<<(unsigned)std::min((p.tiles + R - 1) / R, sms), NTHR, SMEM, STREAM>>>(p);
  return true;
}
}  // namespace lnh90
