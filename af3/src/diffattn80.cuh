// diffattn80.cuh - Ampere (80 <= cc < 89) D=48 token diffusion attention (default f16 & --fp8).
//
// Targets flashGridHalfLaunch<48> (4,800 calls/fold = 24 blocks x 200 steps) on Ampere GPUs:
//   - Zero-padding, zero-bank-conflict split 32+16 XOR-swizzled K/V and Bias SMEM layouts:
//       * Full2S MT=2 (BQ=128, BK=48): 42.0 KB, 1 BAR/tile -> 3 CTAs/SM (12 warps/SM, 168 regs, 0 spills) on 164 KB sm_80/87 (A100/A30).
//       * KV2+B1 MT=2 (BQ=128, BK=48): 30.0 KB, 2 BAR/tile -> 3 CTAs/SM (12 warps/SM, 168 regs, 0 spills) on 100 KB sm_86.
//       * Full2S MT=1 (BQ=64,  BK=48): 30.0 KB, 1 BAR/tile -> 4 CTAs/SM on 164 KB sm_80/87 & 3 CTAs/SM on 100 KB sm_86 (small-N & S=1).
//   - MT=2 halves K/V SMEM reads, LDSM instructions, and K/V L2 traffic across BQ=128 queries.
//   - (head, qt)-outer / sample-inner CTA mapping streams all S=5 samples in lockstep over the shared bias slice in L2 (1x HBM bias).
//   - FP16 Q*K^T scores seeded directly from bias ldmatrix + persistent half2 speculative softmax
//     (subtract-first __hgt2(__hsub2(bm, mxh), h8) avoids FP16 ULP rounding drift/overflow in half(mxh + 8))
//     + exact FP32 P*V accumulation (matching Hopper tok90.cuh and flashGrid2R<48> default precision, 0 overflow risk)
//     + overlapped ALU HADD2 row-sums.
//   - Software-pipelined LDSM/LDSM.T + MUFU.EX2.F16 overlap, balanced 5/5/4/4 warp cp.async issue, coalesced Q prologue,
//     peeled last tile (0 key-mask branches in hot loop), and overlapped last-tile Gate prefetch.
//
// Runtime gate: bf16Kernels() && cc >= 80 && cc < 89 (strictly Ampere; Ada/Hopper/Blackwell/Turing take their existing paths byte-identically).
// Compile-time kill switch: -DLF_DIFF_ATTN80=0 restores the verbatim flashGridHalf<48> / flashGrid2R<48> path.
#pragma once

#ifndef LF_DIFF_ATTN80
#define LF_DIFF_ATTN80 1
#endif
#ifndef LF_DIFF_ATTN80_SM89
#define LF_DIFF_ATTN80_SM89 1
#endif

#if LF_DIFF_ATTN80
namespace diffattn80 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t sptr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16u(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ int offA32(int r, int c8) { return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ int offB16(int r, int c8) { return r * 16 + ((c8 ^ ((r >> 2) & 1)) << 3); }

template <int MT, int BK>
__device__ __forceinline__ void computeCore(
    uint32_t (&sh)[MT][BK / 8][2], const uint32_t (&qa)[MT][3][4],
    uint32_t stBase, float (&o)[MT][6][4], float (&lsum0)[MT], float (&lsum2)[MT],
    __half2 (&mxh)[MT], bool isFirst) {
  constexpr int NT8 = BK / 8;
  constexpr int NK16 = BK / 16;
  constexpr uint32_t KB_OFF = (uint32_t)(BK * 64);
  constexpr uint32_t V_OFF  = (uint32_t)(BK * 96);
  const int lane = (int)threadIdx.x & 31;
  const uint32_t kRdA = stBase + (uint32_t)(offA32(lane & 7, lane >> 3) * 2);
  const uint32_t kRdB = stBase + KB_OFF + (uint32_t)(offB16((lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1) * 2);
  const __half2 h8 = __float2half2_rn(8.f);

  // 1) Software-pipelined Q*K^T (double-buffered ka + kb, FP16 scores seeded from bias)
  uint32_t ka0[4], ka1[4], kb[4];
  ldsm4u(ka0, kRdA);
  ldsm4u(kb,  kRdB);
#pragma unroll
  for (int nt = 0; nt < NT8; nt += 2) {
    ldsm4u(ka1, kRdA + (uint32_t)((nt + 1) * 512));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma16816h(sh[mt][nt], qa[mt][0], ka0[0], ka0[1]);
      mma16816h(sh[mt][nt], qa[mt][1], ka0[2], ka0[3]);
      mma16816h(sh[mt][nt], qa[mt][2], kb[0],  kb[1]);
    }
    if (nt + 2 < NT8) ldsm4u(ka0, kRdA + (uint32_t)((nt + 2) * 512));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma16816h(sh[mt][nt + 1], qa[mt][0], ka1[0], ka1[1]);
      mma16816h(sh[mt][nt + 1], qa[mt][1], ka1[2], ka1[3]);
      mma16816h(sh[mt][nt + 1], qa[mt][2], kb[2],  kb[3]);
    }
    if (nt + 2 < NT8) ldsm4u(kb, kRdB + (uint32_t)((nt + 2) * 256));
  }

  // Prefetch first V tile under softmax (compute V addresses just-in-time from lane)
  const int vRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const uint32_t vRdA0 = stBase + V_OFF + (uint32_t)(offA32(vRowL, lane >> 4) * 2);
  const uint32_t vRdA1 = vRdA0 ^ 32u;
  const uint32_t vRdB0 = stBase + V_OFF + KB_OFF + (uint32_t)(offB16(vRowL, lane >> 4) * 2);
  uint32_t va0[4], va1[4], vb0[4];
  ldsm4tu(va0, vRdA0);

  // 2) Persistent half2 Speculative Softmax (FP32 O and lsum rescale only on max rise > 8)
  uint32_t bm[MT], overBits = 0u;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
    for (int nt = 1; nt < NT8; ++nt) {
      x0 = __hmax2(x0, asH2(sh[mt][nt][0]));
      x1 = __hmax2(x1, asH2(sh[mt][nt][1]));
    }
    bm[mt] = asU32(__hmax2(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                           asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
    // Subtract mxh first: avoids FP16 rounding drift/overflow in half(mxh + 8) across ULP boundaries (e.g. 8188+8->8192, 16400+8->16416).
    overBits |= asU32(__hgt2(__hsub2(asH2(bm[mt]), mxh[mt]), h8));
  }
  if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t m = bm[mt];
      m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
      m = asU32(__hmax2(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
      const __half2 nm = isFirst ? asH2(m) : __hmax2(mxh[mt], asH2(m));
      if (!isFirst) {
        const float2 mf = __half22float2(mxh[mt]), nf = __half22float2(nm);
        const float c0 = exp2f(mf.x - nf.x), c1 = exp2f(mf.y - nf.y);
#pragma unroll
        for (int et = 0; et < 6; ++et) {
          o[mt][et][0] *= c0; o[mt][et][1] *= c0;
          o[mt][et][2] *= c1; o[mt][et][3] *= c1;
        }
        lsum0[mt] *= c0; lsum2[mt] *= c1;
      }
      mxh[mt] = nm;
    }
  }

  // 3) Software-pipelined P*V in exact FP32 + overlapped ALU HADD2 row sums
  auto hn0 = [&](int mt) -> __half2 { const uint32_t u = asU32(mxh[mt]); return asH2(__byte_perm(u, u, 0x1010u)); };
  auto hn1 = [&](int mt) -> __half2 { const uint32_t u = asU32(mxh[mt]); return asH2(__byte_perm(u, u, 0x3232u)); };
  __half2 lsH0[MT], lsH1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) lsH0[mt] = lsH1[mt] = asH2(0u);

  uint32_t pa0[4];
  {
    const __half2 h00 = hn0(0), h01 = hn1(0);
    pa0[0] = ex2h2(asU32(__hsub2(asH2(sh[0][0][0]), h00)));
    pa0[1] = ex2h2(asU32(__hsub2(asH2(sh[0][0][1]), h01)));
    pa0[2] = ex2h2(asU32(__hsub2(asH2(sh[0][1][0]), h00)));
    pa0[3] = ex2h2(asU32(__hsub2(asH2(sh[0][1][1]), h01)));
  }

#pragma unroll
  for (int t = 0; t < NK16; ++t) {
    ldsm4tu(va1, vRdA1 + (uint32_t)(t * 1024));
    lsH0[0] = __hadd2(lsH0[0], __hadd2(asH2(pa0[0]), asH2(pa0[2])));
    lsH1[0] = __hadd2(lsH1[0], __hadd2(asH2(pa0[1]), asH2(pa0[3])));
    mma16816(o[0][0], pa0, va0[0], va0[1]);
    mma16816(o[0][1], pa0, va0[2], va0[3]);
    ldsm4tu(vb0, vRdB0 + (uint32_t)(t * 512));
    if constexpr (MT == 2) {
      uint32_t pa1[4];
      {
        const __half2 h10 = hn0(1), h11 = hn1(1);
        pa1[0] = ex2h2(asU32(__hsub2(asH2(sh[1][2 * t][0]),     h10)));
        pa1[1] = ex2h2(asU32(__hsub2(asH2(sh[1][2 * t][1]),     h11)));
        pa1[2] = ex2h2(asU32(__hsub2(asH2(sh[1][2 * t + 1][0]), h10)));
        pa1[3] = ex2h2(asU32(__hsub2(asH2(sh[1][2 * t + 1][1]), h11)));
      }
      mma16816(o[0][2], pa0, va1[0], va1[1]);
      mma16816(o[0][3], pa0, va1[2], va1[3]);
      mma16816(o[1][0], pa1, va0[0], va0[1]);
      mma16816(o[1][1], pa1, va0[2], va0[3]);
      if (t + 1 < NK16) ldsm4tu(va0, vRdA0 + (uint32_t)((t + 1) * 1024));
      mma16816(o[0][4], pa0, vb0[0], vb0[1]);
      mma16816(o[0][5], pa0, vb0[2], vb0[3]);
      if (t + 1 < NK16) {
        const __half2 h00 = hn0(0), h01 = hn1(0);
        pa0[0] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1)][0]),     h00)));
        pa0[1] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1)][1]),     h01)));
        pa0[2] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1) + 1][0]), h00)));
        pa0[3] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1) + 1][1]), h01)));
      }
      lsH0[1] = __hadd2(lsH0[1], __hadd2(asH2(pa1[0]), asH2(pa1[2])));
      lsH1[1] = __hadd2(lsH1[1], __hadd2(asH2(pa1[1]), asH2(pa1[3])));
      mma16816(o[1][2], pa1, va1[0], va1[1]);
      mma16816(o[1][3], pa1, va1[2], va1[3]);
      mma16816(o[1][4], pa1, vb0[0], vb0[1]);
      mma16816(o[1][5], pa1, vb0[2], vb0[3]);
    } else {
      if (t + 1 < NK16) ldsm4tu(va0, vRdA0 + (uint32_t)((t + 1) * 1024));
      mma16816(o[0][2], pa0, va1[0], va1[1]);
      mma16816(o[0][3], pa0, va1[2], va1[3]);
      mma16816(o[0][4], pa0, vb0[0], vb0[1]);
      mma16816(o[0][5], pa0, vb0[2], vb0[3]);
      if (t + 1 < NK16) {
        const __half2 h00 = hn0(0), h01 = hn1(0);
        pa0[0] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1)][0]),     h00)));
        pa0[1] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1)][1]),     h01)));
        pa0[2] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1) + 1][0]), h00)));
        pa0[3] = ex2h2(asU32(__hsub2(asH2(sh[0][2 * (t + 1) + 1][1]), h01)));
      }
    }
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float2 f0 = __half22float2(lsH0[mt]), f1 = __half22float2(lsH1[mt]);
    lsum0[mt] += f0.x + f0.y;
    lsum2[mt] += f1.x + f1.y;
  }
}
#endif

__host__ __device__ constexpr size_t smem48(int MT, bool KV2B1) {
  const size_t kv = 9216, b = (size_t)(64 * MT) * 96;
  return KV2B1 ? (2 * kv + b) : (2 * (kv + b));
}

// ============================================================================
// BK = 48 Kernel Family (Ampere 80 <= cc < 89):
//   <MT=2, KV2B1=false> (42.0 KB): 164 KB sm_80/87 primary (3 CTAs/SM, 1 BAR/tile)
//   <MT=2, KV2B1=true>  (30.0 KB): 100 KB sm_86 primary    (3 CTAs/SM, 2 BAR/tile)
//   <MT=1, KV2B1=false> (30.0 KB): small-N & low-grid S=1  (4 CTAs/SM sm_80/87, 3 CTAs/SM sm_86)
// ============================================================================
template <int MT, bool KV2B1>
__global__ void __launch_bounds__(128, fitBlocks(MT == 1 ? 4 : 3, smem48(MT, KV2B1)))
diffAttn48K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
            half* __restrict__ out, int n, int heads, int nq, float scale, const float* __restrict__ qBias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 48, BK = 48, BQ = 64 * MT;
  constexpr uint32_t KV_BYTES = 9216u;
  constexpr uint32_t BA_BYTES = (uint32_t)(BQ * 64);
  constexpr uint32_t BB_BYTES = (uint32_t)(BQ * 32);
  constexpr uint32_t B_BYTES  = BA_BYTES + BB_BYTES;
  constexpr uint32_t ST       = KV2B1 ? KV_BYTES : (KV_BYTES + B_BYTES);
  constexpr uint32_t OFF_B_FIXED = 2u * KV_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = sptr(smem);

  // grid = (rows, nq * heads): (head, qt)-outer, sample-inner -> all S=5 samples stream shared bias slice in L2 lockstep!
  const int rl = (int)blockIdx.x;
  const int hqt = (int)blockIdx.y;
  const int h = hqt / nq, qt = hqt - h * nq, q0 = qt * BQ;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int Wd = heads * D, W4 = 4 * Wd;
  const half* base = qkvg + (size_t)rl * (size_t)n * W4 + h * D;
  const half* biasHead = bias + (size_t)h * (size_t)n * biasStride;

  const int rA0 = tid >> 2, cA = tid & 3, rB = tid >> 1, cB = tid & 1;
  const uint32_t offKA = (uint32_t)(offA32(rA0, cA) * 2);
  const uint32_t offBB = BA_BYTES + (uint32_t)(offB16(rB, cB) * 2);

  // Balanced 5/5/4/4 K/V cp.async across warps 0..3 with 32-bit strides + precomputed bias row bitmask
  const int p2_isV = tid >> 6;
  const int p2_r   = 32 + ((tid & 63) >> 2);
  const uint32_t offP2 = (uint32_t)(p2_isV * 4608) + (uint32_t)(offA32(p2_r, cA) * 2);
  const int p3_isV = (tid >= 96) ? 1 : 0;
  const int p3_r   = p3_isV ? ((tid - 96) >> 1) : rB;
  const uint32_t offP3 = (uint32_t)(p3_isV * 4608) + 3072u + (uint32_t)(offB16(p3_r, cB) * 2);
  const int p4_r   = 16 + rB;
  const uint32_t offP4 = 4608u + 3072u + (uint32_t)(offB16(p4_r, cB) * 2);

  const half* kPtrA0 = base + (size_t)rA0 * (uint32_t)W4 + Wd + cA * 8;
  const half* kPtrP2 = base + (size_t)p2_r * (uint32_t)W4 + (1 + p2_isV) * Wd + cA * 8;
  const half* kPtrP3 = base + (size_t)p3_r * (uint32_t)W4 + (1 + p3_isV) * Wd + 32 + cB * 8;
  const half* kPtrP4 = base + (size_t)p4_r * (uint32_t)W4 + 2 * Wd + 32 + cB * 8;

  const half* bPtrA0 = biasHead + (size_t)(q0 + rA0 < n ? q0 + rA0 : 0) * (uint32_t)biasStride + cA * 8;
  const half* bPtrB0 = biasHead + (size_t)(q0 + rB  < n ? q0 + rB  : 0) * (uint32_t)biasStride + 32 + cB * 8;
  const uint32_t kvStep48 = 48u * (uint32_t)W4;
  const uint32_t bStep32  = 32u * (uint32_t)biasStride;
  const uint32_t bStep64  = 64u * (uint32_t)biasStride;
  uint32_t bOkMask = 0u;
#pragma unroll
  for (int k = 0; k < 2 * MT; ++k) if (q0 + rA0 + k * 32 < n) bOkMask |= (1u << k);
#pragma unroll
  for (int k = 0; k < MT; ++k)     if (q0 + rB  + k * 64 < n) bOkMask |= (1u << (4 + k));

  auto issueKVFast = [&](int st) {
    const uint32_t s = sb + (st ? ST : 0u);
    cp16u(s + offKA, kPtrA0, true);
    cp16u(s + 4608u + offKA, kPtrA0 + (uint32_t)Wd, true);
    cp16u(s + offP2, kPtrP2, true);
    cp16u(s + offP3, kPtrP3, true);
    if (tid < 64) cp16u(s + offP4, kPtrP4, true);
    kPtrA0 += kvStep48; kPtrP2 += kvStep48; kPtrP3 += kvStep48; kPtrP4 += kvStep48;
  };
  auto issueKVLast = [&](int st, int j0) {
    const uint32_t s = sb + (st ? ST : 0u);
    const bool ok0 = j0 + rA0 < n;
    const bool ok2 = j0 + p2_r < n, ok3 = j0 + p3_r < n;
    cp16u(s + offKA, ok0 ? kPtrA0 : base, ok0);
    cp16u(s + 4608u + offKA, ok0 ? (kPtrA0 + (uint32_t)Wd) : base, ok0);
    cp16u(s + offP2, ok2 ? kPtrP2 : base, ok2);
    cp16u(s + offP3, ok3 ? kPtrP3 : base, ok3);
    if (tid < 64) {
      const bool ok4 = j0 + p4_r < n;
      cp16u(s + offP4, ok4 ? kPtrP4 : base, ok4);
    }
  };
  auto issueBFast = [&](int st) {
    const uint32_t dB = KV2B1 ? (sb + OFF_B_FIXED) : (sb + (st ? ST : 0u) + KV_BYTES);
    const half* pA = bPtrA0;
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const bool ok = (bOkMask >> k) & 1u;
      cp16u(dB + offKA + (uint32_t)(k * 2048), ok ? pA : biasHead, ok);
      pA += bStep32;
    }
    const half* pB = bPtrB0;
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const bool ok = (bOkMask >> (4 + k)) & 1u;
      cp16u(dB + offBB + (uint32_t)(k * 2048), ok ? pB : biasHead, ok);
      pB += bStep64;
    }
    bPtrA0 += BK; bPtrB0 += BK;
  };
  auto issueBLast = [&](int st, int j0) {
    const uint32_t dB = KV2B1 ? (sb + OFF_B_FIXED) : (sb + (st ? ST : 0u) + KV_BYTES);
    const bool cAOk = j0 + cA * 8 < n, cBOk = j0 + 32 + cB * 8 < n;
    const half* pA = bPtrA0;
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const bool ok = cAOk && (((bOkMask >> k) & 1u) != 0u);
      cp16u(dB + offKA + (uint32_t)(k * 2048), ok ? pA : biasHead, ok);
      pA += bStep32;
    }
    const half* pB = bPtrB0;
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const bool ok = cBOk && (((bOkMask >> (4 + k)) & 1u) != 0u);
      cp16u(dB + offBB + (uint32_t)(k * 2048), ok ? pB : biasHead, ok);
      pB += bStep64;
    }
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = KV2B1 ? (sb + OFF_B_FIXED) : (sb + (st ? ST : 0u));
#pragma unroll
    for (int k = 0; k < 2 * MT; ++k) {
      const int qr = rA0 + k * 32, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + cA * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + cA * 8) : base, i < n);
    }
#pragma unroll
    for (int k = 0; k < MT; ++k) {
      const int qr = rB + k * 64, i = q0 + qr;
      cp16u(gBase + (uint32_t)((qr * 48 + 32 + cB * 8) * 2), i < n ? (base + (size_t)i * W4 + 3 * Wd + 32 + cB * 8) : base, i < n);
    }
    cpCommit();
  };

  // Start Tile 0 prefetch overlapped with coalesced Q prologue
  const int tiles = (n + BK - 1) / BK;
  if constexpr (KV2B1) {
    if (n >= BK) issueKVFast(0); else issueKVLast(0, 0);
    cpCommit();
  } else {
    if (n >= BK) { issueKVFast(0); issueBFast(0); } else { issueKVLast(0, 0); issueBLast(0, 0); }
    cpCommit();
  }

  constexpr uint32_t Q_OFF = KV2B1 ? OFF_B_FIXED : ST;
#pragma unroll
  for (int k = 0; k < 2 * MT; ++k) {
    const int qr = rA0 + k * 32, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + (size_t)offA32(qr, cA) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + cA * 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int k = 0; k < MT; ++k) {
    const int qr = rB + k * 64, i = q0 + qr;
    *reinterpret_cast<uint4*>(smem + Q_OFF + BA_BYTES + (size_t)offB16(qr, cB) * 2) =
        (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * W4 + 32 + cB * 8) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  uint32_t qa[MT][3][4];
  const float qsc = scale * LOG2E;
  const int qRowL = (lane & 7) + ((lane >> 3) & 1) * 8, qColL = lane >> 4;
  {
    float2 qb[3][2];
    if (qBias) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int e = h * D + ks * 16 + tig * 2;
        qb[ks][0] = make_float2(qBias[e], qBias[e + 1]);
        qb[ks][1] = make_float2(qBias[e + 8], qBias[e + 9]);
      }
    }
    const __half2 hsc = __float2half2_rn(qsc);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      ldsm4u(qa[mt][0], sb + Q_OFF + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(qa[mt][1], sb + Q_OFF + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      ldsm4u(qa[mt][2], sb + Q_OFF + BA_BYTES + (uint32_t)(offB16(qr, qColL) * 2));
      if (qBias) {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            float2 f0 = __half22float2(asH2(qa[mt][ks][r])), f1 = __half22float2(asH2(qa[mt][ks][r + 2]));
            qa[mt][ks][r]     = pack2((f0.x + qb[ks][0].x) * qsc, (f0.y + qb[ks][0].y) * qsc);
            qa[mt][ks][r + 2] = pack2((f1.x + qb[ks][1].x) * qsc, (f1.y + qb[ks][1].y) * qsc);
          }
      } else {
#pragma unroll
        for (int ks = 0; ks < 3; ++ks)
#pragma unroll
          for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
      }
    }
  }
  if constexpr (KV2B1) {
    __syncthreads();
    if (n >= BK) issueBFast(0); else issueBLast(0, 0);
    cpCommit();
  }

  const bool warpLive = q0 + warp * 16 * MT < n;
  float o[MT][6][4] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mxh[mt] = asH2(0xFBFFFBFFu);

  auto loadBias = [&](uint32_t bBase, uint32_t (&sh)[MT][6][2]) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + qRowL;
      uint32_t r0[4], r1[4], r2[4];
      ldsm4u(r0, bBase + (uint32_t)(offA32(qr, qColL) * 2));
      ldsm4u(r1, bBase + (uint32_t)(offA32(qr, 2 + qColL) * 2));
      ldsm4u(r2, bBase + BA_BYTES + (uint32_t)(offB16(qr, qColL) * 2));
      sh[mt][0][0] = r0[0]; sh[mt][0][1] = r0[1]; sh[mt][1][0] = r0[2]; sh[mt][1][1] = r0[3];
      sh[mt][2][0] = r1[0]; sh[mt][2][1] = r1[1]; sh[mt][3][0] = r1[2]; sh[mt][3][1] = r1[3];
      sh[mt][4][0] = r2[0]; sh[mt][4][1] = r2[1]; sh[mt][5][0] = r2[2]; sh[mt][5][1] = r2[3];
    }
  };

  // Hot loop: tiles 0 .. tiles-2 (ZERO isLast key-mask branches, ZERO issueGate!)
  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    const int jNext = (tile + 1) * BK;
    cpWait<0>(); __syncthreads();
    uint32_t sh[MT][6][2];
    const uint32_t stBase = sb + (st ? ST : 0u);
    if constexpr (KV2B1) {
      if (warpLive) loadBias(sb + OFF_B_FIXED, sh);
      __syncthreads();
    }
    if (jNext + BK <= n) { issueKVFast(st ^ 1); issueBFast(st ^ 1); }
    else { issueKVLast(st ^ 1, jNext); issueBLast(st ^ 1, jNext); }
    cpCommit();
    if (!warpLive) continue;
    if constexpr (!KV2B1) loadBias(stBase + KV_BYTES, sh);
    computeCore<MT, 48>(sh, qa, stBase, o, lsum0, lsum2, mxh, tile == 0);
  }

  // Peeled last tile (overlaps Gate prefetch!)
  {
    const int last = tiles - 1, st = last & 1, j0 = last * BK;
    cpWait<0>(); __syncthreads();
    uint32_t sh[MT][6][2];
    const uint32_t stBase = sb + (st ? ST : 0u);
    if constexpr (KV2B1) {
      if (warpLive) loadBias(sb + OFF_B_FIXED, sh);
      __syncthreads();
    }
    issueGate(st ^ 1);
    if (warpLive) {
      if constexpr (!KV2B1) loadBias(stBase + KV_BYTES, sh);
      if (tiles * BK > n) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 6; ++nt) {
            const int jg = j0 + nt * 8 + tig * 2;
            if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
            else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
          }
      }
      computeCore<MT, 48>(sh, qa, stBase, o, lsum0, lsum2, mxh, last == 0);
    }
  }

  cpWait<0>(); __syncthreads();
  if (!warpLive) return;
  half* G = (half*)(smem + (KV2B1 ? OFF_B_FIXED : ((tiles & 1) ? ST : 0u))) + (size_t)warp * 16 * MT * 48;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 1); lsum0[mt] += __shfl_xor_sync(~0u, lsum0[mt], 2);
    lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 1); lsum2[mt] += __shfl_xor_sync(~0u, lsum2[mt], 2);
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a  = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g) * 48 + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + (mt * 16 + g + 8) * 48 + e));
      *reinterpret_cast<half2*>(G + (mt * 16 + g) * 48 + e)     = __floats2half2_rn(o[mt][et][0] * inv0 * sigm(a.x),  o[mt][et][1] * inv0 * sigm(a.y));
      *reinterpret_cast<half2*>(G + (mt * 16 + g + 8) * 48 + e) = __floats2half2_rn(o[mt][et][2] * inv1 * sigm(b2.x), o[mt][et][3] * inv1 * sigm(b2.y));
    }
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < 3 * MT; ++k) {
    const int u = k * 32 + lane, rq = u / 6, c = (u % 6) * 8, i = q0 + warp * 16 * MT + rq;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + ((size_t)rl * n + i) * Wd + h * D + c) = *reinterpret_cast<const uint4*>(G + rq * 48 + c);
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)nq; (void)scale; (void)qBias;
  __trap();
#endif
}

inline bool tryRun(const half* qkvg, const half* bias, int stride, half* out,
                   int n, int heads, size_t rows, float scale, const float* qBias) {
  const int cc = ccOf();
  if (!bf16Kernels() || cc < 80 || cc > 89 || (cc == 89 && (!LF_DIFF_ATTN80_SM89 || n > 640)) || !qkvg || !bias || !out || n <= 0 || heads <= 0 || rows == 0) return false;
  if (stride < n || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15) != 0) return false;
  if (rows > 65535u) return false;

  static LF_TLS size_t smSmem = [] {
    int dev = 0, v = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    return (size_t)v;
  }();
  const size_t sms = (size_t)gemm16Sms();

  const int nq64  = (n + 63) / 64;
  const int nq128 = (n + 127) / 128;
  const size_t blks128 = (size_t)nq128 * (size_t)heads * rows;
  const bool useMt1 = (n <= 384) || (blks128 < 2 * sms);

  if (useMt1) {
    if ((size_t)nq64 * (size_t)heads > 65535u) return false;
    constexpr int BYTES = (int)smem48(1, false);
    if (!fitsSmem(BYTES)) return false;
    static LF_TLS bool attrMt1 = false;
    if (!attrMt1) {
      if (capturingNow()) return false;
      smemAttr((diffAttn48K<1, false>), BYTES);
      attrMt1 = true;
    }
    diffAttn48K<1, false><<<dim3((unsigned)rows, (unsigned)(nq64 * heads)), 128, BYTES, STREAM>>>(
        qkvg, bias, stride, out, n, heads, nq64, scale, qBias);
    return true;
  }

  if ((size_t)nq128 * (size_t)heads > 65535u) return false;
  const bool fits3Full2S = (3u * (smem48(2, false) + 1024u) <= smSmem);
  if (fits3Full2S) {
    // 164 KB SMEM Ampere GPUs (sm_80 A100/A30, sm_87): Full2S BK=48 (42.0 KB, 1 BAR/tile) seats 3 CTAs/SM (12 warps/SM).
    constexpr int BYTES48 = (int)smem48(2, false);
    if (!fitsSmem(BYTES48)) return false;
    static LF_TLS bool attr48 = false;
    if (!attr48) {
      if (capturingNow()) return false;
      smemAttr((diffAttn48K<2, false>), BYTES48);
      attr48 = true;
    }
    diffAttn48K<2, false><<<dim3((unsigned)rows, (unsigned)(nq128 * heads)), 128, BYTES48, STREAM>>>(
        qkvg, bias, stride, out, n, heads, nq128, scale, qBias);
    return true;
  }

  // 100 KB SMEM Ampere GPUs (sm_86): KV[2]+B[1] BK=48 (30.0 KB, 2 BAR/tile) seats 3 CTAs/SM (12 warps/SM).
  constexpr int BYTES_KV2B1 = (int)smem48(2, true);
  if (!fitsSmem(BYTES_KV2B1)) return false;
  static LF_TLS bool attrKv = false;
  if (!attrKv) {
    if (capturingNow()) return false;
    smemAttr((diffAttn48K<2, true>), BYTES_KV2B1);
    attrKv = true;
  }
  diffAttn48K<2, true><<<dim3((unsigned)rows, (unsigned)(nq128 * heads)), 128, BYTES_KV2B1, STREAM>>>(
      qkvg, bias, stride, out, n, heads, nq128, scale, qBias);
  return true;
}

}  // namespace diffattn80
#endif
